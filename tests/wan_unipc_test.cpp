#include "rad_test.h"
#include "../core/gen/wan_unipc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

// Scalar latents from the pinned Wan FlowUniPCMultistepScheduler (1ea34ff4),
// using PyTorch float32 and applying the same input-dependent velocity at every step.
TEST(shift_five_predictor_and_corrector_match_wan) {
    const auto steps = wan::unipc_plan(4, 5.0);
    REQUIRE_EQ(steps.size(), 4u);
    const std::array<int, 4> timesteps{ 999, 937, 833, 624 };
    const std::array<float, 4> sigmas{ .999799848f, .937265456f, .833055377f, .624687374f };
    const std::array<float, 4> expected{ .320561081f, .320648879f, .294746846f, .201659024f };
    wan::UniPCState state;
    float sample = .3125f;
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(steps[i].timestep, timesteps[i]);
        CHECK_EQ(steps[i].sigma, sigmas[i]);
        const float velocity = sample * .1875f + (i - 2) * .09375f;
        sample = wan::unipc_update(steps[i], state, sample, velocity);
        CHECK(std::abs(sample - expected[i]) < 2e-7f);
    }
}

TEST(a_single_evaluation_returns_the_clean_prediction) {
    const auto steps = wan::unipc_plan(1, 5.0);
    REQUIRE_EQ(steps.size(), 1u);
    wan::UniPCState state;
    const float sample = wan::unipc_update(steps[0], state, .3125f, -.12890625f);
    CHECK(std::abs(sample - .441380441f) < 1e-7f);
}

TEST(the_grid_rejects_unsupported_or_unrepresentable_requests) {
    CHECK(wan::unipc_plan(0, 5.0).empty());
    CHECK(wan::unipc_plan(1001, 5.0).empty());
    CHECK(wan::unipc_plan(50, 0.0).empty());
    CHECK(wan::unipc_plan(50, 101.0).empty());
    CHECK(wan::unipc_plan(50, std::numeric_limits<double>::quiet_NaN()).empty());
    CHECK(wan::unipc_plan(50, std::numeric_limits<double>::min()).empty());
}

TEST(equal_integer_timesteps_keep_both_sigma_steps) {
    const auto steps = wan::unipc_plan(1000, 5.0);
    REQUIRE_EQ(steps.size(), 1000u);
    CHECK_EQ(steps[0].timestep, 999);
    CHECK_EQ(steps[1].timestep, 999);
    CHECK(steps[0].sigma > steps[1].sigma);
    CHECK_EQ(steps[0].correct_sample, 0.0f);
    CHECK(steps[1].correct_sample > 0.0f);
}

TEST(dense_grid_order_two_corrector_stays_accurate_without_cancellation) {
    for (double shift : { 5.0, 50.0 }) {
        const auto steps = wan::unipc_plan(1000, shift);
        REQUIRE_EQ(steps.size(), 1000u);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const auto& s = steps[i];
            CHECK(std::isfinite(s.correct_sample));
            CHECK(std::isfinite(s.correct_clean));
            CHECK(std::isfinite(s.correct_previous_delta));
            CHECK(std::isfinite(s.correct_current_delta));
            CHECK(std::isfinite(s.predict_sample));
            CHECK(std::isfinite(s.predict_clean));
            CHECK(std::isfinite(s.predict_delta));
            if (i >= 2) {
                /* Verify against a long-double reference that order-2 coefficients stay accurate
                 * even when consecutive log-SNR steps are tiny (|hh| < 1e-3). */
                const auto log_snr = [](float sig) -> long double {
                    const long double x = static_cast<long double>(sig);
                    return std::log1p(-x) - std::log(x);
                };
                const long double l0 = log_snr(steps[i - 2].sigma);
                const long double l1 = log_snr(steps[i - 1].sigma);
                const long double l2 = log_snr(steps[i].sigma);
                const long double hh = l1 - l2;
                const long double bh = std::expm1(hh);
                const long double clean = -(1.0L - static_cast<long double>(steps[i].sigma)) * bh;
                const long double rk = (l0 - l1) / -hh;
                const long double phi2 = bh / hh - 1.0L;
                const long double b0 = phi2 / bh;
                const long double b1 = (phi2 / hh - 0.5L) * 2.0L / bh;
                const long double rho = (b0 - b1) / (1.0L - rk);
                const float want_prev = static_cast<float>(clean * rho / rk);
                const float want_cur = static_cast<float>(clean * (b0 - rho));
                const float tol = 1e-4f * std::max(1.0f, std::abs(want_prev) + std::abs(want_cur));
                CHECK(std::abs(s.correct_previous_delta - want_prev) <= tol);
                CHECK(std::abs(s.correct_current_delta - want_cur) <= tol);
            }
        }
    }
}

RAD_TEST_MAIN()
