// SPDX-License-Identifier: Apache-2.0
#include "gen/restoration_driver.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "rad_test.h"

#include <algorithm>
#include <array>
#include <cmath>

using namespace rad::gen;

struct Stream {
    RadStream value = nullptr;
    ~Stream() { if (value) rad_stream_destroy(value); }
};

/* `count` frames of `w` x `h`, frame f all f * step. */
struct Frames final : rad::mm::FrameSource {
    int step, at = 0;
    Frames(int count, int w, int h, int step) : step(step) { width = w; height = h; frames = count; }
    int next(rad::mm::Frame* out, std::string* why) override {
        if (at == frames) { *why = "past the end"; return RAD_E_INVAL; }
        *out = {width, height, std::vector<uint8_t>(size_t(width) * height * 3, uint8_t(at++ * step))};
        return RAD_OK;
    }
    int rewind(std::string*) override { at = 0; return RAD_OK; }
};

/* Appends the frames a ticket has ready to `rgb`, which holds those before them. */
static void take_frames(VideoTicket& ticket, std::vector<uint8_t>* rgb) {
    const size_t frame = size_t(3) * ticket.width * ticket.height;
    for (VideoEvent event; ticket.next(&event, 0, nullptr);) {
        if (event.kind != VideoEvent::FRAMES) continue;
        CHECK_EQ(event.first * frame, rgb->size());
        CHECK_EQ(event.n * frame, event.rgb.size());
        rgb->insert(rgb->end(), event.rgb.begin(), event.rgb.end());
    }
}

static std::unique_ptr<FilterRequest> request(int w, int h, uint8_t value, int scale = 0) {
    auto r = std::make_unique<FilterRequest>();
    r->picture.w = w;
    r->picture.h = h;
    r->picture.rgba.assign(size_t(w) * h * 4, value);
    for (size_t i = 3; i < r->picture.rgba.size(); i += 4) r->picture.rgba[i] = 255;
    r->scale = scale;
    r->ticket = std::make_shared<FilterTicket>();
    return r;
}

TEST(restoration_executes_each_pass_and_rounds_after_stitching) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    CHECK_EQ(driver.info().scale, 4);
    CHECK(driver.info().serves(2) && !driver.info().serves(8));
    auto r = request(12, 7, 64, 2);
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(r), &why), RAD_OK);
    CHECK_EQ(ticket->tiles, 2);
    CHECK_EQ(driver.queued(), 1);
    for (int tile = 0; tile < 2; ++tile) {
        const std::array passes{RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE, RAD_GEN_PASS_DECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(tile);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->plugin_words_h[0], 2);
            if (pass == RAD_GEN_PASS_COND) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                const auto* pixels = static_cast<const uint16_t*>(batch->gen_b->px);
                CHECK_EQ(pixels[0], rad_f32_to_bf16(2.0f * 64 / 255 - 1));
            }
            if (pass == RAD_GEN_PASS_DECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                const auto& output = driver.readbacks().front();
                auto* pixels = static_cast<uint16_t*>(output.host);
                std::fill_n(pixels, output.bytes / sizeof(uint16_t), rad_f32_to_bf16(tile ? 1.0f : -1.0f));
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
        }
    }
    REQUIRE(ticket->finished());
    CHECK_EQ(ticket->status(), RAD_OK);
    int64_t done = 0, total = 0;
    ticket->progress_of(&done, &total);
    CHECK_EQ(done, 2);
    const rad::mm::FrameRGBA result = ticket->take_picture();
    CHECK_EQ(result.w, 24);
    CHECK_EQ(result.h, 14);
    CHECK_EQ(result.rgba.front(), 0);
    CHECK_EQ(result.rgba[12 * 4], 128);
    CHECK_EQ(result.rgba[result.rgba.size() - 2], 255);
    CHECK_EQ(result.rgba.back(), 255);
    CHECK_EQ(driver.running(), 0);
}

TEST(restoration_queues_requests_and_refuses_what_it_cannot_serve) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    std::string why;
    CHECK_EQ(driver.submit(request(4, 4, 0, 8), &why), RAD_E_INVAL);
    auto bad = request(4, 4, 0);
    bad->level = 1;
    CHECK_EQ(driver.submit(std::move(bad), &why), RAD_E_INVAL);
    auto first = request(4, 4, 0), second = request(4, 4, 0);
    first->outscale = 1.5;
    auto t1 = first->ticket, t2 = second->ticket;
    REQUIRE_EQ(driver.submit(std::move(first), &why), RAD_OK);
    REQUIRE_EQ(driver.submit(std::move(second), &why), RAD_OK);
    CHECK_EQ(driver.queued(), 2);
    for (int pass = 0; pass < 3; ++pass) {
        REQUIRE(driver.next(pass));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    REQUIRE(t1->finished());
    CHECK_EQ(t1->take_picture().w, 6);
    CHECK(!t2->finished());
    CHECK_EQ(driver.queued(), 1);
    driver.shutdown("stopping", RAD_E_STATE);
    CHECK_EQ(t2->status(), RAD_E_STATE);
}

TEST(restoration_cancellation_releases_the_request_at_a_pass_boundary) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    auto r = request(1, 1, 0, 1);
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(r), &why), RAD_OK);
    REQUIRE(driver.next(0));
    ticket->cancel.store(true);
    REQUIRE_EQ(driver.done(), RAD_OK);
    CHECK_EQ(ticket->status(), RAD_E_CANCELLED);
    CHECK_EQ(driver.running(), 0);
    CHECK(driver.next(1) == nullptr);
}

int64_t clip_geometry(int32_t, const int64_t* in, int32_t* out, int64_t cap) {
    if (out) {
        std::fill_n(out, cap, 0);
        out[0] = in[0];
        out[1] = in[1] / 8;
        out[2] = in[2] / 8;
        out[23] = 1 + 4 * ((in[0] + 2) / 4);
        out[24] = 1 + (out[23] - 1) / 4;
    }
    return 25;
}

TEST(restoration_clip_runs_in_overlapping_windows_that_cross_fade) {
    rad::Program program;
    program.restoration = {16, 8, 1, 5, 2};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, clip_geometry), RAD_OK);
    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(12, 8, 8, 10);
    request.factor = 2;
    request.fps = 24;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    CHECK_EQ(ticket->frames.load(), 12);
    CHECK_EQ(ticket->steps.load(), 12);
    // Twelve frames in windows of five start at 0, 2, 4 and 7.
    const std::array starts{0, 2, 4, 7};
    int steps = 0;
    std::vector<uint8_t> rgb;
    for (int window = 0; window < 4; ++window) {
        const std::array passes{RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(0);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->vgen_b->n_frames_out, 5);
            if (pass == RAD_GEN_PASS_VENCODE) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                CHECK_EQ(batch->vgen_b->enc_pixels[0], starts[window] * 10.0f);
            }
            if (pass == RAD_GEN_PASS_VDECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                const auto& output = driver.readbacks().front();
                std::fill_n(static_cast<uint8_t*>(output.host), output.bytes, 80 * window);
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
            VideoEvent step;
            REQUIRE(ticket->next(&step, 0, nullptr));
            CHECK_EQ(step.kind, VideoEvent::STEP);
            CHECK_EQ(step.steps_done, ++steps);
        }
        // Each window hands back the frames the next does not share.
        take_frames(*ticket, &rgb);
        CHECK_EQ(rgb.size(), size_t(window < 3 ? starts[window + 1] : 12) * 16 * 16 * 3);
    }
    REQUIRE_EQ(rgb.size(), size_t(12 * 16 * 16 * 3));
    const std::array expected{0, 0, 12, 40, 81, 120, 148, 180, 220, 240, 240, 240};
    for (int f = 0; f < 12; ++f) CHECK_EQ(int(rgb[f * 16 * 16 * 3]), expected[f]);
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(driver.running(), 0);
}

int64_t stream_geometry(int32_t, const int64_t* in, int32_t* out, int64_t cap) {
    if (out) {
        std::fill_n(out, cap, 0);
        out[0] = in[0];
        out[1] = in[1] / 8;
        out[2] = in[2] / 8;
        out[23] = in[0] + 3;
        out[24] = in[0] / 4;
    }
    return 25;
}

TEST(restoration_clip_streams_in_consecutive_windows) {
    rad::Program program;
    program.restoration = {16, 8, 1, 4, 2, 2, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, stream_geometry), RAD_OK);
    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(6, 16, 16, 10);
    request.factor = 1;
    request.fps = 24;
    request.seed = 5;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    // Six frames and a delay of one in windows of four: two windows, each staging seven frames
    // from two before its first.
    CHECK_EQ(ticket->steps.load(), 6);
    const std::array<std::array<int, 7>, 2> staged{{{0, 0, 0, 1, 2, 3, 4}, {2, 3, 4, 5, 5, 5, 5}}};
    for (int window = 0; window < 2; ++window) {
        const std::array passes{RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(0);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->vgen_b->chunk, window);
            CHECK_EQ(batch->vgen_b->n_chunks, 2);
            CHECK_EQ(batch->vgen_b->n_frames_out, 4);
            if (pass == RAD_GEN_PASS_VENCODE) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                const float* pixels = batch->vgen_b->enc_pixels;
                for (int i = 0; i < 7; ++i) CHECK_EQ(pixels[i * 16 * 16 * 3], staged[window][i] * 10.0f);
                CHECK_EQ(batch->vgen_b->seed[0], uint32_t(5 + window));
            }
            if (pass == RAD_GEN_PASS_VDECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                auto* out = static_cast<uint8_t*>(driver.readbacks().front().host);
                for (int i = 0; i < 4; ++i) std::fill_n(out + i * 16 * 16 * 3, 16 * 16 * 3, 100 * window + i);
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
        }
    }
    std::vector<uint8_t> rgb;
    take_frames(*ticket, &rgb);
    REQUIRE_EQ(rgb.size(), size_t(6 * 16 * 16 * 3));
    const std::array expected{1, 2, 3, 100, 101, 102};
    for (int f = 0; f < 6; ++f) CHECK_EQ(int(rgb[f * 16 * 16 * 3]), expected[f]);
    CHECK_EQ(ticket->status(), RAD_OK);
}

// A clip twice the tile's width runs in three tiles, every tile of a window before the next window,
// each window cross-fading alike in every tile: frames the windows give one value keep it in every
// pixel, with no seam where the tiles meet.
TEST(restoration_clip_larger_than_a_tile_runs_window_by_window_without_seams) {
    rad::Program program;
    program.restoration = {16, 8, 1, 5, 2};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, clip_geometry), RAD_OK);
    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(12, 16, 8, 10);
    request.factor = 2;
    request.fps = 24;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    CHECK_EQ(ticket->width.load(), 32);
    CHECK_EQ(ticket->steps.load(), 3 * 4 * 3);
    const std::array starts{0, 2, 4, 7};
    std::vector<uint8_t> rgb;
    for (int window = 0; window < 4; ++window) {
        for (int tile = 0; tile < 3; ++tile) {
            const std::array passes{RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE};
            for (const int pass : passes) {
                const RadBatch* batch = driver.next(0);
                REQUIRE(batch);
                CHECK_EQ(batch->gen, pass);
                CHECK_EQ(batch->vgen_b->chunk, window);
                CHECK_EQ(batch->vgen_b->enc_width, 16);
                CHECK_EQ(batch->vgen_b->enc_height, 16);
                if (pass == RAD_GEN_PASS_VENCODE) {
                    REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                    CHECK_EQ(batch->vgen_b->enc_pixels[0], starts[window] * 10.0f);
                }
                if (pass == RAD_GEN_PASS_VDECODE) {
                    const auto& output = driver.readbacks().front();
                    std::fill_n(static_cast<uint8_t*>(output.host), output.bytes, 80 * window);
                }
                REQUIRE_EQ(driver.done(), RAD_OK);
            }
        }
        take_frames(*ticket, &rgb);
    }
    REQUIRE_EQ(rgb.size(), size_t(12 * 32 * 16 * 3));
    const std::array expected{0, 0, 12, 40, 81, 120, 148, 180, 220, 240, 240, 240};
    for (int f = 0; f < 12; ++f) {
        bool same = true;
        for (int i = 0; i < 32 * 16 * 3; ++i) same &= rgb[f * 32 * 16 * 3 + i] == expected[f];
        CHECK(same);
    }
    CHECK_EQ(ticket->status(), RAD_OK);
}

// Below full strength the resized source is blended back in, once where windows and tiles overlap.
TEST(restoration_strength_blends_the_source_into_a_still_and_a_clip) {
    rad::Program program;
    program.restoration = {16, 8, 1, 5, 2};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, clip_geometry), RAD_OK);
    std::string why;
    auto still = request(12, 7, 100, 2);
    still->strength = 0.25;
    auto picture = still->ticket;
    REQUIRE_EQ(driver.submit(std::move(still), &why), RAD_OK);
    while (driver.next(0)) {
        for (const auto& output : driver.readbacks())
            std::fill_n(static_cast<uint16_t*>(output.host), output.bytes / 2, rad_f32_to_bf16(1.0f));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    REQUIRE_EQ(picture->status(), RAD_OK);
    const auto result = picture->take_picture();
    for (size_t i = 0; i < result.rgba.size(); i += 4) CHECK_EQ(int(result.rgba[i]), 139);   // 100 + 155 / 4

    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(12, 16, 8, 10);
    request.factor = 2;
    request.fps = 24;
    request.strength = 0.25;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    std::vector<uint8_t> rgb;
    while (driver.next(0)) {
        for (const auto& output : driver.readbacks())
            std::fill_n(static_cast<uint8_t*>(output.host), output.bytes, 200);
        REQUIRE_EQ(driver.done(), RAD_OK);
        take_frames(*ticket, &rgb);
    }
    REQUIRE_EQ(rgb.size(), size_t(12 * 32 * 16 * 3));
    for (int f = 0; f < 12; ++f) {
        const double want = 0.75 * f * 10 + 0.25 * 200;
        bool near = true;
        for (int i = 0; i < 32 * 16 * 3; ++i) near &= std::abs(rgb[f * 32 * 16 * 3 + i] - want) <= 1;
        CHECK(near);
    }
    CHECK_EQ(ticket->status(), RAD_OK);
}

// A clip whose frames the caller has not taken waits, holding two windows' at most.
TEST(restoration_clip_waits_for_its_frames_to_be_taken) {
    rad::Program program;
    program.restoration = {16, 8, 1, 5, 2};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, clip_geometry), RAD_OK);
    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(12, 8, 8, 10);
    request.factor = 2;
    request.fps = 24;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    const auto run = [&] {
        int passes = 0;
        for (; driver.next(0); ++passes) CHECK_EQ(driver.done(), RAD_OK);
        return passes;
    };
    CHECK_EQ(run(), 2 * 3);
    CHECK_EQ(driver.running(), 1);
    std::vector<uint8_t> rgb;
    take_frames(*ticket, &rgb);
    CHECK_EQ(run(), 2 * 3);
    take_frames(*ticket, &rgb);
    CHECK_EQ(rgb.size(), size_t(12 * 16 * 16 * 3));
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(driver.running(), 0);
}

// A streaming model's tiles each run their windows from chunk 0; a pixel only one tile reaches is
// that tile's, and two tiles meet half and half where their windows cross.
TEST(restoration_streamed_clip_restarts_its_windows_in_each_tile) {
    rad::Program program;
    program.restoration = {16, 8, 1, 4, 2, 2, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, stream_geometry), RAD_OK);
    ClipRestorationRequest request;
    request.source = std::make_unique<Frames>(6, 32, 16, 0);
    request.factor = 1;
    request.fps = 24;
    request.seed = 5;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    // Tiles at x 0, 8 and 16, two windows each.
    CHECK_EQ(ticket->steps.load(), 3 * 2 * 3);
    for (int tile = 0; tile < 3; ++tile) {
        for (int window = 0; window < 2; ++window) {
            const std::array passes{RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE};
            for (const int pass : passes) {
                const RadBatch* batch = driver.next(0);
                REQUIRE(batch);
                CHECK_EQ(batch->vgen_b->chunk, window);
                CHECK_EQ(batch->vgen_b->n_chunks, 2);
                if (pass == RAD_GEN_PASS_VENCODE) {
                    REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                    CHECK_EQ(batch->vgen_b->seed[0], uint32_t(5 + window));
                }
                if (pass == RAD_GEN_PASS_VDECODE) {
                    const auto& output = driver.readbacks().front();
                    std::fill_n(static_cast<uint8_t*>(output.host), output.bytes, 100 * tile);
                }
                REQUIRE_EQ(driver.done(), RAD_OK);
            }
        }
    }
    std::vector<uint8_t> rgb;
    take_frames(*ticket, &rgb);
    REQUIRE_EQ(rgb.size(), size_t(6 * 32 * 16 * 3));
    for (int f = 0; f < 6; ++f) {
        const uint8_t* frame = rgb.data() + f * 32 * 16 * 3;
        CHECK_EQ(int(frame[(5 * 32 + 3) * 3]), 0);
        CHECK_EQ(int(frame[(5 * 32 + 12) * 3]), 50);
        CHECK_EQ(int(frame[(5 * 32 + 28) * 3]), 200);
    }
    CHECK_EQ(ticket->status(), RAD_OK);
}

TEST(restoration_driver_handles_odd_tile_side_alignment_reinit_and_shutdown) {
    rad::Program program;
    program.restoration = {15, 3, 1};   /* odd tile_side -> 1350 bytes, not 4-byte aligned */
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    /* Re-init must clean up previous allocations cleanly. */
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    auto r = request(5, 5, 128, 1);
    auto tk = r->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(r), &why), RAD_OK);
    for (int pass = 0; pass < 3; ++pass) {
        const RadBatch* batch = driver.next(pass);
        REQUIRE(batch != nullptr);
        CHECK_EQ(reinterpret_cast<uintptr_t>(batch->cu_seqlens) % 16u, uintptr_t(0));
        if (pass == 2) {
            auto* out = static_cast<uint16_t*>(driver.readbacks().front().host);
            std::fill_n(out, driver.readbacks().front().bytes / sizeof(uint16_t),
                        rad_f32_to_bf16(0.5f));
        }
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    REQUIRE(tk->finished());
    CHECK_EQ(tk->status(), RAD_OK);

    auto q = request(5, 5, 64, 1);
    auto qtk = q->ticket;
    REQUIRE_OK(driver.submit(std::move(q), &why));
    REQUIRE(driver.next(3) != nullptr);
    driver.shutdown("stop", RAD_E_STATE);
    CHECK_EQ(qtk->status(), RAD_E_STATE);
    CHECK_EQ(driver.running(), 0);
    CHECK_EQ(driver.queued(), 0);
}

RAD_TEST_MAIN()
