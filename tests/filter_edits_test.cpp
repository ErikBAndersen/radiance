/* /v1/images/edits over an image filter (core/server/filter.cpp): the scale a target picks, the
 * size field and the model the answer names. The fake filter answers at once with a picture of
 * the size the request asks for. Then /v1/images/mask over a mask filter: the mask or the cut-out,
 * and the card that says which endpoint the model serves. */
#include "server_fakes.h"
#include "gen/filter.h"
#include "gen/shape.h"
#include "mm/media.h"

namespace {

struct FakeFilter final : IImageFilter {
    gen::FilterInfo inf;
    int32_t scale = -1, width = -1, height = -1;
    FakeFilter() {
        inf.name = "fake-upscaler";
        inf.scale = 4;
        inf.scales = (1u << 1) | (1u << 2) | (1u << 4);
        inf.tile = 64;
        inf.max_pixels = 1 << 20;
    }
    const gen::FilterInfo& info() const override { return inf; }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string*) override {
        scale = r->scale ? r->scale : inf.scale;
        width = r->width;
        height = r->height;
        mm::FrameRGBA pic;
        gen::filter_out_size(*r, scale, &pic.w, &pic.h);
        pic.rgba.assign((size_t)pic.w * pic.h * 4, 255);
        r->ticket->set_picture(std::move(pic));
        r->ticket->finish(RAD_OK);
        return RAD_OK;
    }
    int64_t queued() const override { return 0; }
    int64_t running() const override { return 0; }
};

/* A mask model's: the mask is pixel i's index modulo 256, as a grey picture of the input's size. */
struct FakeMask final : IImageFilter {
    gen::FilterInfo inf;
    FakeMask() {
        inf.name = "fake-mask";
        inf.scale = 1;
        inf.scales = 1u << 1;
        inf.tile = 32;
        inf.max_pixels = 1 << 20;
        inf.output = RAD_FILTER_OUTPUT_MASK_STRETCH;
    }
    const gen::FilterInfo& info() const override { return inf; }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string*) override {
        mm::FrameRGBA pic;
        pic.w = r->picture.w;
        pic.h = r->picture.h;
        pic.rgba.assign((size_t)pic.w * pic.h * 4, 255);
        for (size_t i = 0; i < (size_t)pic.w * pic.h; ++i)
            for (int c = 0; c < 3; ++c) pic.rgba[4 * i + c] = (uint8_t)i;
        r->ticket->set_picture(std::move(pic));
        r->ticket->finish(RAD_OK);
        return RAD_OK;
    }
    int64_t queued() const override { return 0; }
    int64_t running() const override { return 0; }
};

HttpRequest edit(const std::vector<uint8_t>& png, const char* field, const char* value,
                 const char* path = "/v1/images/edits") {
    HttpRequest q;
    q.method = "POST";
    q.path = path;
    q.form = { { "model", "", "", "pool-member" },
               { "image", "a.png", "image/png", std::string(png.begin(), png.end()) } };
    if (field) q.form.push_back({ field, "", "", value });
    return q;
}

}  /* namespace */

TEST(an_upscale_runs_the_smallest_scale_that_reaches_its_target) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    FakeFilter filter;
    Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &filter;
    } });
    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);

    auto answer = fixture.srv->router().dispatch(edit(png, nullptr, nullptr));
    REQUIRE_EQ(answer.status, 200);
    json body = json::parse(answer.body);
    CHECK_EQ(filter.scale, 4);
    CHECK_EQ(body["size"], "48x28");
    CHECK_EQ(body["model"], "pool-member");

    answer = fixture.srv->router().dispatch(edit(png, "outscale", "1.5"));
    REQUIRE_EQ(answer.status, 200);
    body = json::parse(answer.body);
    CHECK_EQ(filter.scale, 2);
    CHECK_EQ(body["scale"], 2);
    CHECK_EQ(body["size"], "18x11");

    answer = fixture.srv->router().dispatch(edit(png, "size", "24x14"));
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 2);
    CHECK_EQ(filter.width, 24);
    CHECK_EQ(json::parse(answer.body)["size"], "24x14");

    /* Past every scale served, the largest runs and the result is resized up. */
    answer = fixture.srv->router().dispatch(edit(png, "outscale", "6"));
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 4);
    CHECK_EQ(json::parse(answer.body)["size"], "72x42");

    /* A named scale stands. */
    auto q = edit(png, "outscale", "1.5");
    q.form.push_back({ "scale", "", "", "4" });
    answer = fixture.srv->router().dispatch(q);
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 4);

    answer = fixture.srv->router().dispatch(edit(png, "size", "30x10"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "size");
    answer = fixture.srv->router().dispatch(edit(png, "size", "wide"));
    CHECK_EQ(answer.status, 400);
    answer = fixture.srv->router().dispatch(edit(png, "size", "240x140"));
    CHECK_EQ(answer.status, 400);
    /* Explicit outscale=0 and int64-overflowing sizes are refused cleanly without UB. */
    answer = fixture.srv->router().dispatch(edit(png, "outscale", "0"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "outscale");
    answer = fixture.srv->router().dispatch(edit(png, "size", "9223372036854775807x1"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "size");
}

TEST(a_mask_model_answers_the_mask_or_the_cut_out) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    FakeMask filter;
    Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &filter;
    } });
    const json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_mask", false));
    CHECK(!caps.value("image_upscale", true));
    CHECK(!caps.contains("upscale_scales"));

    std::vector<uint8_t> pixels(12 * 7 * 3), png;
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = (uint8_t)(i * 37);
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    /* The answer's picture, and its PNG colour type: 0 grey, 6 RGBA. */
    auto picture = [](const HttpResponse& a, mm::FrameRGBA* out) -> int {
        std::vector<uint8_t> bytes;
        std::string why;
        if (!base64_decode(json::parse(a.body)["data"][0]["b64_json"].get<std::string>(),
                           &bytes) ||
            bytes.size() < 26 ||
            mm::decode_image_rgba(bytes.data(), bytes.size(), 1 << 20, out, &why) < 0)
            return -1;
        return bytes[25];
    };

    auto answer = fixture.srv->router().dispatch(edit(png, nullptr, nullptr, "/v1/images/mask"));
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(json::parse(answer.body)["size"], "12x7");
    CHECK_EQ(json::parse(answer.body)["model"], "pool-member");
    mm::FrameRGBA mask;
    CHECK_EQ(picture(answer, &mask), 0);
    REQUIRE_EQ(mask.w, 12);
    CHECK_EQ(mask.rgba[4 * 5], 5);
    CHECK_EQ(mask.rgba[4 * 83 + 3], 255);

    answer = fixture.srv->router().dispatch(edit(png, "background", "transparent",
                                                 "/v1/images/mask"));
    REQUIRE_EQ(answer.status, 200);
    mm::FrameRGBA cut;
    CHECK_EQ(picture(answer, &cut), 6);
    REQUIRE_EQ(cut.h, 7);
    for (int c = 0; c < 3; ++c) CHECK_EQ(cut.rgba[4 * 9 + c], pixels[3 * 9 + c]);
    CHECK_EQ(cut.rgba[4 * 9 + 3], 9);

    auto q = edit(png, "background", "transparent", "/v1/images/mask");
    q.form.push_back({ "output_format", "", "", "jpeg" });
    CHECK_EQ(fixture.srv->router().dispatch(q).status, 400);
    CHECK_EQ(fixture.srv->router().dispatch(edit(png, "background", "white",
                                                 "/v1/images/mask")).status, 400);
    CHECK_EQ(fixture.srv->router().dispatch(edit(png, "response_format", "url",
                                                 "/v1/images/mask")).status, 400);
    /* The upscale endpoint points at the mask one, and the other way round. */
    CHECK_EQ(fixture.srv->router().dispatch(edit(png, nullptr, nullptr)).status, 501);
    FakeFilter up;
    Fixture upscaler(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &up;
    } });
    CHECK_EQ(upscaler.srv->router().dispatch(edit(png, nullptr, nullptr, "/v1/images/mask")).status,
             501);
}

TEST(filter_and_mask_reject_explicit_out_of_range_and_wrong_typed_fields) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    const std::string url = "data:image/png;base64," + base64_encode(png.data(), png.size());

    {
        FakeFilter filter;
        filter.inf.levels = 4;
        Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
            o.filter_model = true;
            d.filter = &filter;
        } });
        const std::pair<json, const char*> bad[] = {
            { { { "image", url }, { "scale", 0 } }, "scale" },
            { { { "image", url }, { "creativity", -1 } }, "creativity" },
            { { { "image", url }, { "level", -1 } }, "level" },
            { { { "image", url }, { "output_compression", 85.9 } }, "output_compression" },
            { { { "image", url }, { "output_format", 123 } }, "output_format" },
            { { { "image", url }, { "size", 123 } }, "size" },
        };
        for (const auto& [body, param] : bad) {
            const HttpResponse r = fixture.post("/v1/images/edits", body.dump());
            CHECK_EQ(r.status, 400);
            CHECK_EQ(str_at(json::parse(r.body, nullptr, false)["error"], "param"),
                     std::string(param));
        }
    }

    {
        FakeMask mask;
        Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
            o.filter_model = true;
            d.filter = &mask;
        } });
        const std::pair<json, const char*> bad[] = {
            { { { "image", url }, { "background", 123 } }, "background" },
            { { { "image", url }, { "output_format", true } }, "output_format" },
            { { { "image", url }, { "output_compression", 90.5 } }, "output_compression" },
        };
        for (const auto& [body, param] : bad) {
            const HttpResponse r = fixture.post("/v1/images/mask", body.dump());
            CHECK_EQ(r.status, 400);
            CHECK_EQ(str_at(json::parse(r.body, nullptr, false)["error"], "param"),
                     std::string(param));
        }
    }
}

namespace {

struct FakeShape final : IShapeGen {
    gen::ShapeGenInfo inf;
    FakeShape() {
        RadShapeGenDecl d{};
        d.canvas = 32;
        d.border_ratio = 0.15;
        d.enc_size = 28;
        d.enc_patch = 14;
        for (int c = 0; c < 3; ++c) { d.pix_mean[c] = 0.5; d.pix_std[c] = 0.25; }
        d.default_steps = 8;
        d.max_steps = 32;
        d.default_guidance = 5.0;
        d.bounds = 1.01;
        d.level = 0.0;
        d.default_resolution = 8;
        d.min_resolution = 8;
        d.max_resolution = 16;
        d.max_lanes = 2;
        inf = gen::shape_info(d, "fake-shape");
    }
    const gen::ShapeGenInfo& info() const override { return inf; }
    int submit(std::unique_ptr<gen::ShapeRequest> r, std::string*) override {
        const int32_t res = r->resolution > 0 ? r->resolution : (int32_t)inf.default_resolution;
        gen::ShapeTicket& t = *r->ticket;
        t.steps = (r->steps > 0 ? r->steps : 8) - 1;
        t.resolution = res;
        const std::vector<float> ax = gen::shape_axis(inf.bounds, res);
        const int64_t n = (int64_t)res + 1;
        std::vector<float> f((size_t)(n * n * n));
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                for (int64_t k = 0; k < n; ++k) {
                    const float x = ax[(size_t)i], y = ax[(size_t)j], z = ax[(size_t)k];
                    f[(size_t)((i * n + j) * n + k)] = 0.5f - std::sqrt(x * x + y * y + z * z);
                }
        t.set_field(std::move(f), res);
        t.finish(RAD_OK);
        return RAD_OK;
    }
    int64_t queued() const override { return 0; }
    int64_t running() const override { return 0; }
};

}  /* namespace */

TEST(shapes_reject_non_boolean_texture_and_cache_and_expire_status) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    std::vector<uint8_t> rgba(16 * 16 * 4, 255), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(rgba.data(), 16, 16, 4, "png", 0, &png, &why), RAD_OK);
    const std::string b64 = base64_encode(png.data(), png.size());

    {
        FakeShape shape;
        Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
            o.shape_model = true;
            d.shapes = &shape;
        } });
        for (const json& bad_tex : { json("false"), json(1), json::array() }) {
            const HttpResponse r = fixture.post("/generate", json({
                { "image", b64 }, { "texture", bad_tex }
            }).dump());
            CHECK_EQ(r.status, 400);
            CHECK_EQ(str_at(json::parse(r.body, nullptr, false)["error"], "param"),
                     std::string("texture"));
        }
        CHECK_EQ(fixture.post("/generate", json({ { "image", b64 }, { "texture", false } }).dump()).status,
                 200);

        /* /send caches completed status JSON and base64 across repeated /status polls. */
        const HttpResponse sent = fixture.post("/send", json({ { "image", b64 } }).dump());
        REQUIRE_EQ(sent.status, 200);
        const std::string uid = str_at(json::parse(sent.body), "uid");
        REQUIRE(!uid.empty());
        HttpResponse st1;
        for (int i = 0; i < 200; ++i) {
            st1 = fixture.get(("/status/" + uid).c_str());
            if (st1.status == 200 && str_at(json::parse(st1.body), "status") == "completed") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE_EQ(st1.status, 200);
        CHECK_EQ(str_at(json::parse(st1.body), "status"), std::string("completed"));
        CHECK(!str_at(json::parse(st1.body), "model_base64").empty());
        const HttpResponse st2 = fixture.get(("/status/" + uid).c_str());
        CHECK_EQ(st2.status, 200);
        CHECK_EQ(st2.body, st1.body);
    }

    /* Expired shape job is swept outside the lock and reported absent by holds_shape and /status. */
    {
        FakeShape shape;
        Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
            o.shape_model = true;
            o.video_ttl_s = -1;
            d.shapes = &shape;
        } });
        const HttpResponse sent = fixture.post("/send", json({ { "image", b64 } }).dump());
        REQUIRE_EQ(sent.status, 200);
        const std::string uid = str_at(json::parse(sent.body), "uid");
        REQUIRE(!uid.empty());
        CHECK(eventually([&] { return !fixture.srv->holds_shape(uid); }, 3000));
        CHECK_EQ(fixture.get(("/status/" + uid).c_str()).status, 404);
    }
}

RAD_TEST_MAIN()
