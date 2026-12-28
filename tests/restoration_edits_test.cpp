// SPDX-License-Identifier: Apache-2.0
#include "server_fakes.h"
#include "gen/restoration_driver.h"
#include "mm/media.h"
#include "mm/mp4.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <future>

namespace {

struct Bridge final : IImageFilter {
    gen::RestorationDriver& drv;
    explicit Bridge(gen::RestorationDriver& d) : drv(d) {}
    const gen::FilterInfo& info() const override { return drv.info(); }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
        return drv.submit(std::move(r), why);
    }
    int64_t queued() const override { return drv.queued(); }
    int64_t running() const override { return drv.running(); }
};

}  /* namespace */

TEST(images_edits_upscales_through_a_restoration_model) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    struct Stream {
        RadStream value = nullptr;
        ~Stream() { if (value) rad_stream_destroy(value); }
    } device;
    REQUIRE_EQ(rad_stream_create(&device.value, 0), RAD_OK);
    Program program;
    program.restoration = {16, 4, 1};
    gen::RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, device.value), RAD_OK);
    Bridge bridge(driver);
    Fixture fixture(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &bridge;
    }});
    const json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_upscale", false));
    CHECK(caps["upscale_scales"] == json::array({1, 2, 4}));
    CHECK_EQ(caps.value("upscale_scale", 0), 4);
    CHECK_EQ(caps.value("upscale_levels", -1), 0);
    CHECK(caps.value("upscale_strength", false));

    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    HttpRequest edit;
    edit.method = "POST";
    edit.path = "/v1/images/edits";
    edit.form = {{"model", "", "", "test-model"}, {"prompt", "", "", "ignored"},
                 {"creativity", "", "", "3"},
                 {"image", "a.png", "image/png", std::string(png.begin(), png.end())}};
    const auto refused = fixture.srv->router().dispatch(edit);
    CHECK_EQ(refused.status, 400);
    edit.form[2] = {"strength", "", "", "1.5"};
    CHECK_EQ(fixture.srv->router().dispatch(edit).status, 400);

    edit.form[2] = {"scale", "", "", "2"};
    auto reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int pass = 0; pass < 6; ++pass) {
        REQUIRE(driver.next(pass));
        if (pass % 3 == 2) {
            const auto& output = driver.readbacks().front();
            std::fill_n(static_cast<uint16_t*>(output.host), output.bytes / 2, 0);
        }
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    const auto done = reply.get();
    REQUIRE_EQ(done.status, 200);
    const json body = json::parse(done.body);
    CHECK_EQ(body["size"], "24x14");
    CHECK_EQ(body["scale"], 2);
    CHECK_EQ(body["strength"], 1.0);
    CHECK_EQ(body["model"], "test-model");
    CHECK_EQ(body["usage"]["tiles"], 2);
    std::vector<uint8_t> file;
    REQUIRE(base64_decode(body["data"][0]["b64_json"].get<std::string>(), &file));
    mm::Frame frame;
    REQUIRE_EQ(mm::decode_image(file.data(), file.size(), 1 << 20, &frame, &why), RAD_OK);
    CHECK_EQ(frame.w, 24);
    CHECK_EQ(frame.h, 14);

    /* A target and no scale run the smallest scale reaching it: two tiles at 2. */
    edit.form[2] = {"outscale", "", "", "1.5"};
    reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    int passes = 0;
    for (; (driver.queued() || driver.running()) && passes < 100; ++passes) {
        REQUIRE(driver.next(passes));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    CHECK_EQ(passes, 6);
    const auto smaller = reply.get();
    REQUIRE_EQ(smaller.status, 200);
    CHECK_EQ(json::parse(smaller.body)["size"], "18x11");
    CHECK_EQ(json::parse(smaller.body)["scale"], 2);
}

/* A model that restores clips states video_upscale, their frame count, the upscaled frame's side
 * bound (past its tile, which larger clips run in) and grid; one that restores stills only (no clip
 * deps) or a build that cannot encode H.264 states none. */
TEST(a_clip_restoration_card_states_its_frame_side_and_multiple) {
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest, std::string*) override { return RAD_E_STATE; }
    } clips;
    clips.decl.tile_side = 1024;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 21;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) { d.restoration = &clips; }});
    json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK_EQ(caps.value("video_upscale", false), mm::h264_roundtrip_available());
    if (mm::h264_roundtrip_available()) {
        CHECK_EQ(caps.value("upscale_max_frames", 0), 3600);
        CHECK_EQ(caps.value("upscale_max_clip_side", 0), 3072);
        CHECK_EQ(caps.value("upscale_clip_size_multiple", 0), 16);
    } else {
        CHECK(!caps.contains("upscale_max_clip_side"));
    }
    Fixture stills(Fixture::Tweak{[&](ServerOptions&, Deps&) {}});
    caps = json::parse(stills.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(!caps.value("video_upscale", true));
    CHECK(!caps.contains("upscale_max_frames"));
    CHECK(!caps.contains("upscale_max_clip_side"));
    CHECK(!caps.contains("upscale_clip_size_multiple"));
}
/* A clip job reports the engine's passes as its progress while it runs. */
TEST(a_clip_job_reports_progress_as_passes_finish) {
    if (!mm::h264_roundtrip_available()) SKIP("H.264 unavailable");
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        std::shared_ptr<gen::VideoTicket> ticket;
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest r, std::string*) override {
            r.ticket->steps = 6;
            r.ticket->frames = r.source->frames;
            r.ticket->width = r.source->width * r.factor;
            r.ticket->height = r.source->height * r.factor;
            ticket = r.ticket;
            return RAD_OK;
        }
    } clips;
    clips.decl.tile_side = 64;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 5;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) { d.restoration = &clips; }});
    std::vector<uint8_t> rgb(3 * 32 * 32 * 3, 100);
    std::string mp4, why;
    mm::Mp4Writer writer;
    REQUIRE(writer.open(32, 32, 24, 1, 0, 0, &why) >= 0);
    REQUIRE(writer.add_frames(rgb.data(), 3, &why) >= 0);
    REQUIRE(writer.finish(&mp4, &why) >= 0);
    HttpRequest create;
    create.method = "POST";
    create.path = "/v1/videos";
    create.form = {{"model", "", "", "test-model"}, {"scale", "", "", "2"},
                   {"input_reference", "clip.mp4", "video/mp4", mp4}};
    const auto created = fixture.srv->router().dispatch(create);
    REQUIRE_EQ(created.status, 200);
    REQUIRE(clips.ticket);
    const std::string path = "/v1/videos/" + json::parse(created.body)["id"].get<std::string>();
    gen::VideoEvent step;
    step.kind = gen::VideoEvent::STEP;
    step.steps_done = 3;
    clips.ticket->push(std::move(step));
    json job;
    for (int i = 0; i < 200; ++i) {
        job = json::parse(fixture.get(path.c_str()).body);
        if (job.value("progress", 0)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_EQ(job.value("progress", 0), 45);
    CHECK_EQ(job.value("steps_done", 0), 3);
    CHECK_EQ(job.value("steps_total", 0), 6);
    CHECK_EQ(job.value("phase", ""), std::string("sampling"));
    /* After the last step the clip is being decoded. */
    step = {};
    step.kind = gen::VideoEvent::STEP;
    step.steps_done = 6;
    clips.ticket->push(std::move(step));
    for (int i = 0; i < 200; ++i) {
        job = json::parse(fixture.get(path.c_str()).body);
        if (job.value("steps_done", 0) == 6) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_EQ(job.value("phase", ""), std::string("decoding"));
    clips.ticket->finish(RAD_E_CANCELLED, "the test is over");

    /* Invalid UTF-8 multipart prompt and non-finite/huge seeds are refused cleanly without
     * poisoning GET /v1/videos. */
    HttpRequest bad_utf8;
    bad_utf8.method = "POST";
    bad_utf8.path = "/v1/videos";
    bad_utf8.form = {{"model", "", "", "test-model"},
                     {"prompt", "", "", std::string("\xff\xfe", 2)},
                     {"input_reference", "clip.mp4", "video/mp4", mp4}};
    CHECK_EQ(fixture.srv->router().dispatch(bad_utf8).status, 400);
    CHECK_EQ(fixture.get("/v1/videos").status, 200);

    for (const char* bad_seed : {"inf", "-inf", "nan", "1e30"}) {
        HttpRequest bad_s;
        bad_s.method = "POST";
        bad_s.path = "/v1/videos";
        bad_s.form = {{"model", "", "", "test-model"},
                      {"seed", "", "", bad_seed},
                      {"input_reference", "clip.mp4", "video/mp4", mp4}};
        CHECK_EQ(fixture.srv->router().dispatch(bad_s).status, 400);
    }
}

TEST(restoration_video_validates_fields_handles_zero_steps_and_holds_lease) {
    if (!mm::h264_roundtrip_available()) SKIP("H.264 unavailable");
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        std::shared_ptr<gen::VideoTicket> ticket;
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest r, std::string*) override {
            r.ticket->steps = 0;   /* exercise zero steps_total guard */
            r.ticket->frames = r.source->frames;
            r.ticket->width = r.source->width * r.factor;
            r.ticket->height = r.source->height * r.factor;
            ticket = r.ticket;
            return RAD_OK;
        }
    } clips;
    clips.decl.tile_side = 64;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 5;
    std::atomic<int64_t> bg{ 0 };
    Fixture fixture(Fixture::Tweak{ [&](ServerOptions&, Deps& d) {
        d.restoration = &clips;
        d.background = &bg;
    } });

    std::vector<uint8_t> rgb(3 * 32 * 32 * 3, 100);
    std::string mp4, why;
    mm::Mp4Writer writer;
    REQUIRE(writer.open(32, 32, 24, 1, 0, 0, &why) >= 0);
    REQUIRE(writer.add_frames(rgb.data(), 3, &why) >= 0);
    REQUIRE(writer.finish(&mp4, &why) >= 0);
    const std::string data_mp4 = "data:video/mp4;base64," + base64_encode(mp4.data(), mp4.size());

    /* Unknown field and non-string prompt are refused before admitting a job. */
    CHECK_EQ(fixture.post("/v1/videos", json({
        { "input_reference", data_mp4 }, { "bogus", 1 }
    }).dump()).status, 400);
    CHECK_EQ(fixture.post("/v1/videos", json({
        { "input_reference", data_mp4 }, { "prompt", 123 }
    }).dump()).status, 400);
    CHECK_EQ(fixture.srv->in_flight(), (int64_t)0);

    const HttpResponse created = fixture.post("/v1/videos", json({
        { "input_reference", data_mp4 }, { "scale", 2 }
    }).dump());
    REQUIRE_EQ(created.status, 200);
    REQUIRE(clips.ticket);
    const std::string id = str_at(json::parse(created.body), "id");

    /* STEP event with steps_total == 0 must not divide by zero. */
    gen::VideoEvent step;
    step.kind = gen::VideoEvent::STEP;
    step.steps_done = 1;
    clips.ticket->push(std::move(step));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_EQ(fixture.get(("/v1/videos/" + id).c_str()).status, 200);

    /* Cancelling via DELETE keeps background lease held until the driver finishes the ticket. */
    CHECK_EQ(fixture.srv->router().call("DELETE", "/v1/videos/" + id).status, 200);
    CHECK(eventually([&] { return clips.ticket->cancel.load(); }, 2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    CHECK_EQ(bg.load(), (int64_t)1);
    CHECK_EQ(fixture.srv->in_flight(), (int64_t)1);

    clips.ticket->finish(RAD_E_CANCELLED, "driver drained");
    CHECK(eventually([&] { return bg.load() == 0 && fixture.srv->in_flight() == 0; }, 3000));
}

/* A clip handed back a window at a time is encoded as it comes, into one file of all its frames. */
TEST(a_clip_job_encodes_its_frames_as_they_arrive) {
    if (!mm::h264_roundtrip_available()) SKIP("H.264 unavailable");
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        std::shared_ptr<gen::VideoTicket> ticket;
        double strength = 0;
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest r, std::string*) override {
            r.ticket->steps = 6;
            r.ticket->frames = r.source->frames;
            r.ticket->width = r.source->width * r.factor;
            r.ticket->height = r.source->height * r.factor;
            ticket = r.ticket;
            strength = r.strength;
            return RAD_OK;
        }
    } clips;
    clips.decl.tile_side = 64;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 5;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) { d.restoration = &clips; }});
    const std::vector<uint8_t> rgb(6 * 32 * 32 * 3, 100);
    std::string mp4, why;
    mm::Mp4Writer writer;
    REQUIRE(writer.open(32, 32, 24, 1, 0, 0, &why) >= 0);
    REQUIRE(writer.add_frames(rgb.data(), 6, &why) >= 0);
    REQUIRE(writer.finish(&mp4, &why) >= 0);
    HttpRequest create;
    create.method = "POST";
    create.path = "/v1/videos";
    create.form = {{"model", "", "", "test-model"}, {"scale", "", "", "2"}, {"strength", "", "", "-0.1"},
                   {"input_reference", "clip.mp4", "video/mp4", mp4}};
    CHECK_EQ(fixture.srv->router().dispatch(create).status, 400);
    create.form[2] = {"strength", "", "", "0.65"};
    for (const int sent : {6, 4}) {   /* a clip cut short fails the job */
        const auto created = fixture.srv->router().dispatch(create);
        REQUIRE_EQ(created.status, 200);
        CHECK_EQ(clips.strength, 0.65);
        const std::string path = "/v1/videos/" + json::parse(created.body)["id"].get<std::string>();
        for (int first = 0; first < sent; first += 2) {
            gen::VideoEvent frames;
            frames.kind = gen::VideoEvent::FRAMES;
            frames.first = first;
            frames.n = 2;
            frames.rgb.assign(2 * 64 * 64 * 3, 100);
            clips.ticket->push(std::move(frames));
        }
        clips.ticket->finish(RAD_OK);
        json job;
        for (int i = 0; i < 1000; ++i) {
            job = json::parse(fixture.get(path.c_str()).body);
            if (job.value("status", "") != "in_progress") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK_EQ(job.value("status", ""), std::string(sent == 6 ? "completed" : "failed"));
        if (sent != 6) continue;
        const auto file = fixture.get((path + "/content").c_str());
        REQUIRE_EQ(file.status, 200);
        std::unique_ptr<mm::FrameSource> source;
        int num = 0, den = 0;
        REQUIRE_EQ(mm::open_restoration_clip({file.body.begin(), file.body.end()}, 64, 64, 1 << 20, &source, &num,
                                             &den, &why), RAD_OK);
        CHECK_EQ(source->frames, 6);
        CHECK_EQ(source->width, 64);
    }
}

/* A generated clip can be restored: its soundtrack, at any rate a video model writes, is copied. */
TEST(a_generated_clips_soundtrack_is_copied) {
    if (!mm::h264_roundtrip_available()) SKIP("H.264 unavailable");
    for (const int rate : {32000, 44100, 48000}) {
        const std::vector<uint8_t> rgb(12 * 32 * 32 * 3, 100);
        const std::vector<float> sound(size_t(rate), 0.1f);
        std::string mp4, why;
        mm::Mp4Writer writer;
        REQUIRE(writer.open(32, 32, 24, 1, rate, 2, &why) >= 0);
        REQUIRE(writer.add_frames(rgb.data(), 12, &why) >= 0);
        REQUIRE(writer.add_audio(sound.data(), rate / 2, &why) >= 0);
        REQUIRE(writer.finish(&mp4, &why) >= 0);
        std::unique_ptr<mm::FrameSource> source;
        std::shared_ptr<mm::AacTrack> audio;
        int num = 0, den = 0;
        const auto read = [&](const std::string& clip) {
            why.clear();
            return mm::open_restoration_clip({clip.begin(), clip.end()}, 64, 64, 1 << 20, &source, &num, &den, &why,
                                             &audio);
        };
        CHECK_EQ(read(mp4), RAD_OK);
        CHECK_EQ(why, std::string());
        REQUIRE(audio != nullptr);
        /* Every frame reads back, and again after a rewind. */
        REQUIRE_EQ(source->frames, 12);
        for (int pass = 0; pass < 2; ++pass) {
            mm::Frame frame;
            for (int f = 0; f < 12; ++f) REQUIRE_EQ(source->next(&frame, &why), RAD_OK);
            CHECK_EQ(frame.w, 32);
            CHECK_NEAR(double(frame.rgb[0]), 100.0, 3.0);
            CHECK(source->next(&frame, &why) < 0);
            REQUIRE_EQ(source->rewind(&why), RAD_OK);
        }
        mm::Mp4Writer copy(audio);
        std::string copied;
        REQUIRE(copy.open(32, 32, num, den, 0, 0, &why) >= 0);
        REQUIRE(copy.add_frames(rgb.data(), 12, &why) >= 0);
        REQUIRE(copy.finish(&copied, &why) >= 0);
        audio.reset();
        CHECK_EQ(read(copied), RAD_OK);
        CHECK(audio != nullptr);
    }
}

RAD_TEST_MAIN()
