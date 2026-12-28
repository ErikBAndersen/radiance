// SPDX-License-Identifier: Apache-2.0
#include "gen/restoration_tiles.h"
#include "mm/imaging.h"
#include "rad_plugin.h"
#include "rad_test.h"

#include <array>
#include <cmath>
#include <utility>
#include <vector>

using rad::gen::ClipTiles;
using rad::gen::RestorationTiles;

TEST(bicubic_preparation_uses_replicated_edges_per_channel) {
    RestorationTiles tiles(1, 3, 2, 8);
    const std::array<uint8_t, 9> source{0, 64, 128, 128, 64, 64, 255, 64, 0};
    REQUIRE_EQ(tiles.tile_count(), 1u);
    const auto prepared = tiles.prepare(source, 0);
    REQUIRE_EQ(prepared.size(), 8u * 8 * 3);
    for (int x = 0; x < 8; ++x) {
        CHECK_EQ(prepared[3 * x], 0.0f);
        CHECK_NEAR(prepared[3 * x + 1], 64.0f / 255, 1e-6);
        CHECK_EQ(prepared[(7 * 8 + x) * 3], 1.0f);
        CHECK_EQ(prepared[(7 * 8 + x) * 3 + 2], 0.0f);
    }
}

TEST(stitching_blends_floats_across_the_join_and_crops_the_pad) {
    RestorationTiles tiles(6, 3, 1, 4);
    REQUIRE_EQ(tiles.tile_count(), 2u);
    const auto left = std::vector<float>(4 * 4 * 3, 0.2f);
    const auto right = std::vector<float>(4 * 4 * 3, 0.7f);
    tiles.blend(left);
    tiles.blend(right);
    const auto output = std::move(tiles).finish();
    REQUIRE_EQ(output.size(), 6u * 3 * 3);
    const std::array<float, 6> row{0.2f, 0.2f, 0.2f, 0.45f, 0.7f, 0.7f};
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 6; ++x)
            for (int c = 0; c < 3; ++c)
                CHECK_NEAR(output[(y * 6 + x) * 3 + c], row[x], 1e-6);
}

TEST(side_one_window_is_nonzero_and_blend_bf16_matches_blend_float) {
    /* tile_side == 1 must use unit weight rather than 0.5 - 0.5*cos(0) == 0. */
    {
        RestorationTiles tiles(2, 2, 1, 1);
        REQUIRE_EQ(tiles.tile_count(), 4u);
        for (size_t i = 0; i < 4; ++i) {
            const std::array<float, 3> px{ 0.25f * (float)(i + 1), 0.5f, 0.75f };
            tiles.blend(px);
        }
        const auto out = std::move(tiles).finish();
        REQUIRE_EQ(out.size(), 12u);
        for (size_t i = 0; i < 4; ++i) {
            CHECK_NEAR(out[3 * i], 0.25f * (float)(i + 1), 1e-6);
            CHECK_NEAR(out[3 * i + 1], 0.5f, 1e-6);
            CHECK_NEAR(out[3 * i + 2], 0.75f, 1e-6);
        }
    }

    /* Fused blend_bf16 must match float conversion + blend bit-for-bit. */
    {
        RestorationTiles t_f32(6, 3, 1, 4);
        RestorationTiles t_bf16(6, 3, 1, 4);
        REQUIRE_EQ(t_f32.tile_count(), 2u);
        for (int tile = 0; tile < 2; ++tile) {
            std::vector<uint16_t> raw(4 * 4 * 3);
            std::vector<float> flt(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                const float x = -1.4f + 2.8f * (float)((i + tile * 17) % 29) / 28.0f;
                raw[i] = rad_f32_to_bf16(x);
                flt[i] = std::clamp(rad_bf16_to_f32(raw[i]) * 0.5f + 0.5f, 0.0f, 1.0f);
            }
            t_f32.blend(flt);
            t_bf16.blend_bf16(raw);
        }
        const auto a = std::move(t_f32).finish();
        const auto b = std::move(t_bf16).finish();
        REQUIRE_EQ(a.size(), b.size());
        for (size_t i = 0; i < a.size(); ++i) CHECK_EQ(a[i], b[i]);
    }
}

TEST(clip_tiles_overlap_by_a_quarter_at_the_multiple_and_share_their_sides) {
    // 1344 x 768 at 2x in FlashVSR+'s 1024 tiles.
    const ClipTiles tiles(2688, 1536, 1024, 8);
    const std::array<std::array<int, 2>, 8> places{{{0, 0}, {768, 0}, {1536, 0}, {1664, 0},
                                                    {0, 512}, {768, 512}, {1536, 512}, {1664, 512}}};
    REQUIRE_EQ(tiles.tiles().size(), places.size());
    for (size_t i = 0; i < places.size(); ++i) {
        CHECK_EQ(tiles.tiles()[i].x, places[i][0]);
        CHECK_EQ(tiles.tiles()[i].y, places[i][1]);
        CHECK_EQ(tiles.tiles()[i].width, 1024);
        CHECK_EQ(tiles.tiles()[i].height, 1024);
    }
    const ClipTiles fits(512, 288, 1024, 16);
    REQUIRE_EQ(fits.tiles().size(), 1u);
    CHECK_EQ(fits.tiles()[0].width, 512);
    CHECK_EQ(fits.tiles()[0].height, 288);
    for (const float share : fits.shares(0)) CHECK_EQ(share, 1.0f);
    // The layout is the geometry's alone: built again, as for another window, it is the same.
    const ClipTiles again(2688, 1536, 1024, 8);
    for (size_t i = 0; i < places.size(); ++i) CHECK(again.shares(i) == tiles.shares(i));
}

// Blended in order, each tile's shares leave every pixel the tiles' Hann-weighted mean: the
// weights each tile ends with sum to 1, the first tile to reach a pixel overwrites it, and two
// tiles meet half and half where their windows cross.
TEST(clip_tile_shares_leave_weights_that_sum_to_one) {
    const ClipTiles tiles(40, 24, 16, 4);
    REQUIRE_EQ(tiles.tiles().size(), 3u * 2);
    const int width = 40, height = 24, count = int(tiles.tiles().size());
    // weights[p][k]: tile k's weight at pixel p so far; k == count stands for what was there.
    std::vector<std::vector<double>> weights(width * height, std::vector<double>(count + 1, 0.0));
    for (auto& w : weights) w[count] = 1;
    for (int k = 0; k < count; ++k) {
        const auto& tile = tiles.tiles()[k];
        const auto shares = tiles.shares(k);
        for (int y = 0; y < tile.height; ++y) {
            for (int x = 0; x < tile.width; ++x) {
                const double s = shares[y * tile.width + x];
                CHECK(s >= 0 && s <= 1);
                auto& w = weights[(tile.y + y) * width + tile.x + x];
                for (double& v : w) v *= 1 - s;
                w[k] += s;
            }
        }
    }
    for (const auto& w : weights) {
        CHECK_EQ(w[count], 0.0);
        double sum = 0;
        for (const double v : w) sum += v;
        CHECK_NEAR(sum, 1.0, 1e-6);
    }
    // Columns start at 0, 12 and 24, rows at 0 and 8; at x = 14 the first two tiles' windows
    // give 0.5 each.
    CHECK_EQ(tiles.tiles()[1].x, 12);
    CHECK_EQ(tiles.tiles()[2].x, 24);
    CHECK_EQ(tiles.tiles()[3].y, 8);
    const auto& middle = weights[2 * width + 14];
    CHECK_NEAR(middle[0], 0.5, 1e-6);
    CHECK_NEAR(middle[1], 0.5, 1e-6);
}

TEST(a_clip_tile_stages_as_the_whole_frame_resizes) {
    rad::mm::Frame source{37, 23, {}};
    for (size_t i = 0; i < size_t(37 * 23 * 3); ++i) source.rgb.push_back(uint8_t((i * 7919) % 251));
    for (const int factor : {1, 2, 4}) {
        rad::mm::Frame whole;
        if (factor > 1) rad::mm::resize_lanczos_rgb(source, 37 * factor, 23 * factor, &whole);
        else whole = source;
        const std::array<ClipTiles::Tile, 4> tiles{{{0, 0, 8 * factor, 8 * factor},
                                                     {12 * factor, 4 * factor, 16 * factor, 12 * factor},
                                                     {28 * factor, 15 * factor, 9 * factor, 8 * factor},
                                                     {0, 0, 37 * factor, 23 * factor}}};
        for (const auto& tile : tiles) {
            std::vector<float> staged(size_t(tile.width) * tile.height * 3);
            ClipTiles::stage(source.rgb, source.w, source.h, factor, tile, staged.data());
            bool same = true;
            for (int y = 0; y < tile.height; ++y)
                for (int x = 0; x < tile.width * 3; ++x)
                    same &= staged[size_t(y) * tile.width * 3 + x] ==
                            whole.rgb[size_t(tile.y + y) * whole.w * 3 + tile.x * 3 + x];
            CHECK(same);
        }
    }
}

RAD_TEST_MAIN()
