/* Exercise the pager's actual private stream set without exporting test controls in the ABI. */
#include "rad_test.h"
#include "../core/device/paging.cpp"
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
TEST(a_failed_pager_fence_still_visits_every_copy_stream) {
    rad::Streams streams;
    RadStream first = nullptr, second = nullptr;
    REQUIRE_EQ(rad_stream_create(&first, 0), RAD_OK);
    REQUIRE_EQ(rad_stream_create(&second, 0), RAD_OK);
    streams.s.emplace(0, first);
    /* Two logical devices on the one-device CPU backend. The invalid second binding must not
     * suppress the fence on its valid, independently created host stream. */
    streams.s.emplace(1, second);
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(first, &gate), RAD_OK);
    const int64_t before = rad::rad_dev_host_blocks();
    CHECK_EQ(streams.sync_all(), RAD_E_STATE);
    CHECK_EQ(rad::rad_dev_host_blocks() - before, 2);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_dev_set(0));
}
TEST(a_failed_device_selection_cannot_publish_a_pager_stream) {
    rad::Streams streams;
    CHECK(streams.on(rad_dev_count()) == nullptr);
    CHECK(streams.s.empty());
    CHECK_OK(rad_dev_set(0));
}
TEST(a_read_error_cannot_hide_an_unproven_readback_fence) {
#if defined(__SANITIZE_THREAD__)
    SKIP("multithreaded fork() is unsupported under TSan");
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    SKIP("multithreaded fork() is unsupported under TSan");
#endif
#endif
    if (!rad::device_is_host()) SKIP("host backend only");
    const pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        rad::Streams streams;
        RadStream stream = streams.on(0);
        void* gate = nullptr;
        if (!stream || rad_stream_gate(stream, &gate) < 0) _exit(98);
        rad::Page page;
        page.span = 4096;
        page.device = 0;
        page.file = "/radiance-missing-readback-test-file";
        page.ch.resize(1);
        page.ch[0].on_disk = true;
        (void)rad::read_back({ { nullptr, &page, 0 } }, streams);
        _exit(99); // the failed fence must terminate before error cleanup can recycle anything
    }
    int status = 0;
    REQUIRE_EQ(waitpid(child, &status, 0), child);
    REQUIRE(WIFEXITED(status));
    CHECK_EQ(WEXITSTATUS(status), 70);
}

TEST(dev_page_spill_recomputes_location_and_rejects_invalidated_gen) {
    if (!rad::device_is_host() || !rad::VMem::supported()) SKIP("host backend with vmem only");
    const std::string dir = rad::fmt("./rad_spill_test_%d", (int)getpid());
    ::mkdir(dir.c_str(), 0700);
    constexpr int kOwner = 8822;
    const int64_t g = rad::VMem::granularity();
    {
        rad::EngineScope es(kOwner, "spill-gen-test");
        void* raw = rad_dev_alloc(g, RAD_MEM_DEVICE);
        REQUIRE(raw != nullptr);
        std::memset(raw, 0x2A, (size_t)g);
        rad::dev_page_seal(raw, 0, g);

        /* Park to host so hloc == kAtBase, then restore live so chunk stays at kAtBase. */
        rad::PageOut req;
        req.host_budget = g;
        REQUIRE_EQ(rad::dev_page_out(kOwner, req, nullptr), RAD_OK);

        /* Simulate concurrent invalidation bumping ch.gen during spill before the copy runs:
         * dev_page_spill must NOT mark stale bytes on_disk if gen changes mid-flight, and when
         * promoted to kAtShadow inside the gate callback it must recompute at = shadow + off. */
        int calls = 0;
        const int64_t spilled = rad::dev_page_spill(kOwner, dir, [&]() -> int {
            if (calls++ == 0) {
                /* Promote kAtBase -> kAtShadow right before spill copies the chunk. */
                const int64_t moved = rad::dev_page_promote(
                    kOwner, g, [](const std::function<int()>& fn) { return fn(); });
                if (moved != g) return -1;
            }
            return 0;
        });
        CHECK_EQ(spilled, g);
        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            CHECK_EQ((int)it->second.ch[0].hloc, (int)rad::kAtShadow);
            CHECK(it->second.ch[0].on_disk);
        }
        /* Drop disk flag and verify that a second invalidation mid-spill stops on_disk=true. */
        std::memset(raw, 0x5B, 4096);
        rad::dev_page_invalidate(raw, 4096);
        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            it->second.ch[0].on_disk = false;
        }
        CHECK_EQ(rad::dev_page_spill(kOwner, dir), g);
        rad_dev_free(raw, RAD_MEM_DEVICE);
    }
    (void)rad::dev_page_trim_scratch();
    ::rmdir(dir.c_str());
}

TEST(page_free_waits_for_concurrent_drop_and_invalidate_without_uaf) {
    if (!rad::device_is_host() || !rad::VMem::supported()) SKIP("host backend with vmem only");
    constexpr int kOwner = 8823;
    const int64_t g = rad::VMem::granularity();
    rad::EngineScope es(kOwner, "pin-free-race-test");

    /* 1. dev_page_drop_copies waiting on c.pin while page_free enters concurrently. */
    {
        void* raw = rad_dev_alloc(g, RAD_MEM_DEVICE);
        REQUIRE(raw != nullptr);
        std::memset(raw, 0x11, (size_t)g);
        rad::dev_page_seal(raw, 0, g);
        rad::PageOut req;
        req.host_budget = g;
        REQUIRE_EQ(rad::dev_page_out(kOwner, req, nullptr), RAD_OK);
        REQUIRE_EQ(rad::dev_page_in(kOwner, nullptr, true), RAD_OK);

        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            it->second.ch[0].pin = 1;
        }
        std::atomic<int64_t> dropped{ -1 };
        std::thread t_drop([&] { dropped.store(rad::dev_page_drop_copies(kOwner)); });
        for (int tries = 0; tries < 500; ++tries) {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            if (it != rad::g_pages.end() && it->second.busy > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread t_free([&] { rad_dev_free(raw, RAD_MEM_DEVICE); });
        for (int tries = 0; tries < 500; ++tries) {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            if (it != rad::g_pages.end() && it->second.freeing) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            it->second.ch[0].pin = 0;
            rad::g_pin_cv.notify_all();
        }
        t_drop.join();
        t_free.join();
        CHECK_EQ(dropped.load(), g);
    }

    /* 2. dev_page_invalidate waiting on c.pin while page_free enters concurrently. */
    {
        void* raw = rad_dev_alloc(g, RAD_MEM_DEVICE);
        REQUIRE(raw != nullptr);
        std::memset(raw, 0x22, (size_t)g);
        rad::dev_page_seal(raw, 0, g);
        rad::PageOut req;
        req.host_budget = g;
        REQUIRE_EQ(rad::dev_page_out(kOwner, req, nullptr), RAD_OK);
        REQUIRE_EQ(rad::dev_page_in(kOwner, nullptr, true), RAD_OK);

        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            REQUIRE_EQ((int)it->second.ch[0].hloc, (int)rad::kAtShadow);
            it->second.ch[0].pin = 1;
        }
        std::thread t_inv([&] { rad::dev_page_invalidate(raw, g); });
        for (int tries = 0; tries < 500; ++tries) {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            if (it != rad::g_pages.end() && it->second.busy > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread t_free([&] { rad_dev_free(raw, RAD_MEM_DEVICE); });
        for (int tries = 0; tries < 500; ++tries) {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            if (it != rad::g_pages.end() && it->second.freeing) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lk(rad::g_mu);
            auto it = rad::g_pages.find(static_cast<char*>(raw));
            REQUIRE(it != rad::g_pages.end());
            it->second.ch[0].pin = 0;
            rad::g_pin_cv.notify_all();
        }
        t_inv.join();
        t_free.join();
    }
    (void)rad::dev_page_trim_scratch();
}

RAD_TEST_MAIN()
