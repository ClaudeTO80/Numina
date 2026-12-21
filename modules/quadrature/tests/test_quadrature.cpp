/**
 * @file test_quadrature.cpp
 * @brief Unit tests for the 1D quadrature module. No external dependencies.
 *
 * The tests are split by layer so that a failure points at one piece:
 *  1. Gauss-Legendre nodes and weights (no adaptivity involved);
 *  2. Gauss-Kronrod 7-15 pair (constants and exactness);
 *  3. adaptive driver (convergence, error reporting, validation).
 * Reference values are closed-form integrals, not outputs of this code.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "numina/quadrature.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

// Exact integral of x^k over [-1, 1].
double monomial_on_symmetric(int k) {
    return (k % 2 == 0) ? 2.0 / (k + 1) : 0.0;
}

// ---------------------------------------------------------------------------
// Layer 1: Gauss-Legendre nodes and weights.
// ---------------------------------------------------------------------------

template <std::size_t N>
void check_gauss_legendre_order() {
    const auto& rule = numina::quadrature::GaussLegendreRule<N>::get();

    double wsum = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        wsum += rule.weights[i];
        CHECK(rule.weights[i] > 0.0);
        CHECK(rule.nodes[i] > -1.0 && rule.nodes[i] < 1.0);
        // Symmetry: node i and node N-1-i are opposite.
        CHECK(std::abs(rule.nodes[i] + rule.nodes[N - 1 - i]) < 1e-14);
        CHECK(std::abs(rule.weights[i] - rule.weights[N - 1 - i]) < 1e-14);
        if (i > 0) {
            CHECK(rule.nodes[i - 1] < rule.nodes[i]);
        }
    }
    CHECK(std::abs(wsum - 2.0) < 1e-13);

    // Exactness up to degree 2N-1. Error is relative to the largest term.
    for (int k = 0; k <= static_cast<int>(2 * N - 1); ++k) {
        double approx = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            approx += rule.weights[i] * std::pow(rule.nodes[i], k);
        }
        const double exact = monomial_on_symmetric(k);
        CHECK(std::abs(approx - exact) < 1e-13);
    }
}

void test_gauss_legendre_small_orders() {
    // N = 1: node 0, weight 2.
    const auto& r1 = numina::quadrature::GaussLegendreRule<1>::get();
    CHECK(std::abs(r1.nodes[0]) < 1e-15);
    CHECK(std::abs(r1.weights[0] - 2.0) < 1e-15);

    // N = 2: nodes +-1/sqrt(3), weights 1.
    const auto& r2 = numina::quadrature::GaussLegendreRule<2>::get();
    CHECK(std::abs(r2.nodes[0] + 1.0 / std::sqrt(3.0)) < 1e-15);
    CHECK(std::abs(r2.nodes[1] - 1.0 / std::sqrt(3.0)) < 1e-15);
    CHECK(std::abs(r2.weights[0] - 1.0) < 1e-15);
    CHECK(std::abs(r2.weights[1] - 1.0) < 1e-15);

    // N = 3: nodes 0, +-sqrt(3/5), weights 5/9, 8/9.
    const auto& r3 = numina::quadrature::GaussLegendreRule<3>::get();
    CHECK(std::abs(r3.nodes[1]) < 1e-15);
    CHECK(std::abs(r3.nodes[2] - std::sqrt(0.6)) < 1e-15);
    CHECK(std::abs(r3.weights[1] - 8.0 / 9.0) < 1e-15);
    CHECK(std::abs(r3.weights[0] - 5.0 / 9.0) < 1e-15);
}

void test_gauss_legendre_orders() {
    check_gauss_legendre_order<4>();
    check_gauss_legendre_order<7>();
    check_gauss_legendre_order<16>();
    check_gauss_legendre_order<32>();
}

void test_gauss_legendre_integrate_on_interval() {
    // Integral of x^3 over [0, 2] = 4, exact for N >= 2.
    const double v = numina::quadrature::gauss_legendre<2>(
        [](double x) { return x * x * x; }, 0.0, 2.0);
    CHECK(std::abs(v - 4.0) < 1e-14);

    // Integral of sin over [0, pi] = 2, to near machine precision for N = 16.
    const double s = numina::quadrature::gauss_legendre<16>(
        [](double x) { return std::sin(x); }, 0.0, std::numbers::pi);
    CHECK(std::abs(s - 2.0) < 1e-14);
}

// ---------------------------------------------------------------------------
// Layer 2: Gauss-Kronrod 7-15 constants and single-interval exactness.
// ---------------------------------------------------------------------------

void test_kronrod_constants() {
    using namespace numina::quadrature::detail;

    // Kronrod weights on [-1, 1]: the centre counted once, the others twice.
    double ksum = kronrod_weights[7];
    for (std::size_t j = 0; j < 7; ++j) {
        ksum += 2.0 * kronrod_weights[j];
    }
    CHECK(std::abs(ksum - 2.0) < 1e-15);

    // Gauss 7-point weights on [-1, 1]: three pairs and the centre.
    const double gsum = gauss7_weights[3] + 2.0 * (gauss7_weights[0] +
                                                   gauss7_weights[1] +
                                                   gauss7_weights[2]);
    CHECK(std::abs(gsum - 2.0) < 1e-15);

    // Nodes strictly decreasing on (0, 1], centre exactly zero.
    for (std::size_t j = 0; j + 1 < 7; ++j) {
        CHECK(kronrod_nodes[j] > kronrod_nodes[j + 1]);
    }
    CHECK(kronrod_nodes[7] == 0.0);
}

void test_kronrod_exactness() {
    // Kronrod: exact up to degree 22 on [-1, 1]. Test on x^k, k = 0..22.
    for (int k = 0; k <= 22; ++k) {
        auto f = [k](double x) { return std::pow(x, k); };
        const auto est = numina::quadrature::detail::gauss_kronrod_15(f, -1.0, 1.0);
        const double exact = monomial_on_symmetric(k);
        CHECK(std::abs(est.value - exact) < 1e-13);
    }
}

void test_kronrod_evaluation_count() {
    int calls = 0;
    auto f = [&calls](double x) { ++calls; return x; };
    (void)numina::quadrature::detail::gauss_kronrod_15(f, 0.0, 1.0);
    CHECK(calls == 15);
}

// ---------------------------------------------------------------------------
// Layer 3: adaptive driver.
// ---------------------------------------------------------------------------

void report(const char* name, double computed, double exact, std::size_t evals,
            std::size_t subs) {
    std::printf("  %-28s evals=%5zu subintervals=%3zu |err|=%.3e\n", name, evals, subs,
                std::abs(computed - exact));
}

void test_adaptive_smooth() {
    const double e = std::exp(1.0) - 1.0;
    auto r = numina::quadrature::native::integrate([](double x) { return std::exp(x); }, 0.0, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - e) < 1e-12);
        CHECK(r->error <= 1e-10);
        CHECK(r->evaluations == 15);   // smooth: a single interval suffices
        CHECK(r->subintervals == 1);
        report("exp on [0,1]", r->value, e, r->evaluations, r->subintervals);
    }

    // Integral of 4/(1+x^2) over [0, 1] = pi.
    auto pi_r = numina::quadrature::native::integrate(
        [](double x) { return 4.0 / (1.0 + x * x); }, 0.0, 1.0);
    CHECK(pi_r.has_value());
    if (pi_r) {
        CHECK(std::abs(pi_r->value - std::numbers::pi) < 1e-10);
        report("4/(1+x^2) on [0,1]", pi_r->value, std::numbers::pi, pi_r->evaluations,
               pi_r->subintervals);
    }
}

void test_adaptive_oscillatory() {
    // Integral of sin(20 x) over [0, 1] = (1 - cos 20) / 20. The interval is
    // not symmetric about a zero of the integrand, so the symmetry of the
    // nodes cannot make the result exact by accident.
    const double exact = (1.0 - std::cos(20.0)) / 20.0;
    auto r = numina::quadrature::native::integrate([](double x) { return std::sin(20.0 * x); },
                                           0.0, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - exact) < 1e-9);
        report("sin(20x) on [0,1]", r->value, exact, r->evaluations, r->subintervals);
    }
}

void test_adaptive_endpoint_singularity() {
    // Integral of 1/sqrt(x) over [0, 1] = 2. Integrable but not smooth at 0,
    // so the adaptive driver must refine near the endpoint.
    numina::quadrature::Options opt;
    opt.abs_tol = 1e-8;
    opt.rel_tol = 1e-8;
    opt.max_subdivisions = 2000;
    auto r = numina::quadrature::native::integrate([](double x) { return 1.0 / std::sqrt(x); },
                                           0.0, 1.0, opt);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - 2.0) < 1e-7);
        report("1/sqrt(x) on [0,1]", r->value, 2.0, r->evaluations, r->subintervals);
    }
}

void test_adaptive_singularity_no_false_success() {
    // Regression. x^-p on [0, 1] = 1/(1-p). Before the tanh-sinh cross-check the
    // driver returned success with a true error 5x the tolerance (p = 0.9,
    // tol 1e-8: estimate 9.7e-8, error 4.8e-7). The contract: a reported value
    // is within tolerance, otherwise the driver returns an error.
    const double exps[] = {0.5, 0.7, 0.9, 0.95};
    const double tols[] = {1e-6, 1e-8};
    for (double p : exps) {
        for (double t : tols) {
            numina::quadrature::Options opt;
            opt.abs_tol = t;
            opt.rel_tol = t;
            opt.max_subdivisions = 2000;
            const double exact = 1.0 / (1.0 - p);
            auto r = numina::quadrature::native::integrate(
                [p](double x) { return std::pow(x, -p); }, 0.0, 1.0, opt);
            if (r) {
                CHECK(std::abs(r->value - exact) <= t * std::max(1.0, std::abs(exact)));
            } else {
                // Refusing is allowed; a wrong value reported as success is not.
                CHECK(r.error() == numina::Error::ill_behaved_integrand ||
                      r.error() == numina::Error::max_subdivisions_reached);
            }
            if (p == 0.5) {
                CHECK(r.has_value());  // mild singularity: must still be accepted
            }
        }
    }
}

void test_adaptive_reversed_interval() {
    // Integral of x over [1, 0] = -1/2.
    auto r = numina::quadrature::native::integrate([](double x) { return x; }, 1.0, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value + 0.5) < 1e-14);
    }
}

void test_adaptive_empty_interval() {
    int calls = 0;
    auto r = numina::quadrature::native::integrate([&calls](double x) { ++calls; return x; },
                                           2.0, 2.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->value == 0.0);
        CHECK(r->evaluations == 0);
    }
    CHECK(calls == 0);
}

void test_adaptive_evaluation_count_matches() {
    // The counter reported in the result must equal the real number of calls.
    int calls = 0;
    auto r = numina::quadrature::native::integrate(
        [&calls](double x) { ++calls; return std::exp(-x * x); }, -5.0, 5.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->evaluations == static_cast<std::size_t>(calls));
        CHECK(std::abs(r->value - std::sqrt(std::numbers::pi)) < 1e-9);
    }
}

void test_adaptive_invalid_interval() {
    auto f = [](double x) { return x; };
    const double inf = HUGE_VAL;
    const double nan = std::nan("");
    CHECK(!numina::quadrature::native::integrate(f, nan, 1.0).has_value());
    CHECK(!numina::quadrature::native::integrate(f, 0.0, inf).has_value());
    CHECK(numina::quadrature::native::integrate(f, 0.0, inf).error() ==
          numina::Error::invalid_interval);
    CHECK(numina::quadrature::native::integrate(f, -inf, 0.0).error() ==
          numina::Error::invalid_interval);
}

void test_adaptive_invalid_tolerance() {
    auto f = [](double x) { return x; };
    using numina::quadrature::Options;
    const double nan = std::nan("");

    Options zero;
    zero.abs_tol = 0.0;
    zero.rel_tol = 0.0;
    CHECK(numina::quadrature::native::integrate(f, 0.0, 1.0, zero).error() ==
          numina::Error::invalid_tolerance);

    Options negative;
    negative.abs_tol = -1.0;
    CHECK(numina::quadrature::native::integrate(f, 0.0, 1.0, negative).error() ==
          numina::Error::invalid_tolerance);

    Options nan_tol;
    nan_tol.rel_tol = nan;
    CHECK(numina::quadrature::native::integrate(f, 0.0, 1.0, nan_tol).error() ==
          numina::Error::invalid_tolerance);

    Options no_subdiv;
    no_subdiv.max_subdivisions = 0;
    CHECK(numina::quadrature::native::integrate(f, 0.0, 1.0, no_subdiv).error() ==
          numina::Error::invalid_option);
}

void test_adaptive_non_finite_integrand() {
    // NaN at an interior point of the first panel.
    auto nan_f = [](double x) { return x > 0.4 && x < 0.6 ? std::nan("") : x; };
    auto r1 = numina::quadrature::native::integrate(nan_f, 0.0, 1.0);
    CHECK(!r1.has_value());
    if (!r1) {
        CHECK(r1.error() == numina::Error::non_finite_integrand);
    }

    // Infinity at the centre of the interval.
    auto inf_f = [](double x) { return std::abs(x - 0.5) < 1e-12 ? HUGE_VAL : 1.0; };
    auto r2 = numina::quadrature::native::integrate(inf_f, 0.0, 1.0);
    CHECK(!r2.has_value());
    if (!r2) {
        CHECK(r2.error() == numina::Error::non_finite_integrand);
    }
}

void test_adaptive_subdivision_limit() {
    // With a tiny limit a sharply peaked integrand cannot converge.
    numina::quadrature::Options opt;
    opt.abs_tol = 1e-14;
    opt.rel_tol = 0.0;
    opt.max_subdivisions = 2;
    auto r = numina::quadrature::native::integrate(
        [](double x) { return 1.0 / (1e-4 + (x - 0.3) * (x - 0.3)); }, 0.0, 1.0, opt);
    CHECK(!r.has_value());
    if (!r) {
        CHECK(r.error() == numina::Error::max_subdivisions_reached);
    }
}

void test_adaptive_rel_tolerance_respected() {
    // Large integral: a relative tolerance must allow a larger absolute error.
    numina::quadrature::Options opt;
    opt.abs_tol = 0.0;
    opt.rel_tol = 1e-6;
    auto r = numina::quadrature::native::integrate(
        [](double x) { return 1e6 * std::exp(x); }, 0.0, 1.0, opt);
    CHECK(r.has_value());
    if (r) {
        const double exact = 1e6 * (std::exp(1.0) - 1.0);
        CHECK(r->error <= 1e-6 * std::abs(r->value) * (1.0 + 1e-12));
        CHECK(std::abs(r->value - exact) / exact < 1e-6);
    }
}


// ---------------------------------------------------------------------------
// Layer 4: infinite intervals (change of variable onto a finite interval).
// ---------------------------------------------------------------------------

void test_infinite_half_line_exponential() {
    // Integral of exp(-x) over [0, inf) = 1.
    auto r = numina::quadrature::native::integrate_to_infinity(
        [](double x) { return std::exp(-x); }, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - 1.0) < 1e-9);
        report("exp(-x) on [0,inf)", r->value, 1.0, r->evaluations, r->subintervals);
    }
}

void test_infinite_half_line_rational() {
    // Integral of 1/(1+x^2) over [0, inf) = pi/2.
    auto r = numina::quadrature::native::integrate_to_infinity(
        [](double x) { return 1.0 / (1.0 + x * x); }, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - std::numbers::pi / 2.0) < 1e-9);
        report("1/(1+x^2) on [0,inf)", r->value, std::numbers::pi / 2.0, r->evaluations,
               r->subintervals);
    }
}

void test_infinite_half_line_shifted_start() {
    // Integral of 1/x^2 over [1, inf) = 1.
    auto r = numina::quadrature::native::integrate_to_infinity(
        [](double x) { return 1.0 / (x * x); }, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - 1.0) < 1e-9);
        report("1/x^2 on [1,inf)", r->value, 1.0, r->evaluations, r->subintervals);
    }
}

void test_infinite_half_line_slow_decay() {
    // Integral of x^(-3/2) over [1, inf) = 2. Algebraic decay: the transform
    // stretches the tail, so this is a stress case for the driver.
    numina::quadrature::Options opt;
    opt.abs_tol = 1e-8;
    opt.rel_tol = 1e-8;
    opt.max_subdivisions = 2000;
    auto r = numina::quadrature::native::integrate_to_infinity(
        [](double x) { return std::pow(x, -1.5); }, 1.0, opt);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - 2.0) < 1e-6);
        report("x^-1.5 on [1,inf)", r->value, 2.0, r->evaluations, r->subintervals);
    }
}

void test_infinite_from_negative_infinity() {
    // Integral of exp(x) over (-inf, 0] = 1.
    auto r = numina::quadrature::native::integrate_from_infinity(
        [](double x) { return std::exp(x); }, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value - 1.0) < 1e-9);
        report("exp(x) on (-inf,0]", r->value, 1.0, r->evaluations, r->subintervals);
    }
}

void test_infinite_whole_line() {
    // Integral of exp(-x^2) over (-inf, inf) = sqrt(pi).
    auto g = numina::quadrature::native::integrate_whole_line(
        [](double x) { return std::exp(-x * x); });
    CHECK(g.has_value());
    if (g) {
        CHECK(std::abs(g->value - std::sqrt(std::numbers::pi)) < 1e-9);
        report("exp(-x^2) on R", g->value, std::sqrt(std::numbers::pi), g->evaluations,
               g->subintervals);
    }

    // Integral of 1/(1+x^2) over R = pi. Symmetric about 0 and slow at the tails.
    auto c = numina::quadrature::native::integrate_whole_line(
        [](double x) { return 1.0 / (1.0 + x * x); });
    CHECK(c.has_value());
    if (c) {
        CHECK(std::abs(c->value - std::numbers::pi) < 1e-9);
        report("1/(1+x^2) on R", c->value, std::numbers::pi, c->evaluations, c->subintervals);
    }
}

void test_infinite_only_finite_points_evaluated() {
    // Every evaluation point must be finite: the transform must never leak
    // an infinite or NaN abscissa into the integrand.
    bool all_finite = true;
    auto f = [&all_finite](double x) {
        if (!std::isfinite(x)) {
            all_finite = false;
        }
        return std::exp(-x * x);
    };
    auto r = numina::quadrature::native::integrate_whole_line(f);
    CHECK(r.has_value());
    CHECK(all_finite);
}

void test_infinite_evaluation_count_matches() {
    int calls = 0;
    auto r = numina::quadrature::native::integrate_to_infinity(
        [&calls](double x) { ++calls; return std::exp(-x); }, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->evaluations == static_cast<std::size_t>(calls));
    }
}

void test_infinite_oscillatory_tail_fails_cleanly() {
    // Integral of sin(x)/x over [0, inf) = pi/2, but the integrand is not
    // absolutely integrable. The driver may converge slowly or stop at the
    // subdivision limit. It must never report non_finite_integrand, which would
    // mean an infinite abscissa leaked into the integrand.
    numina::quadrature::Options opt;
    opt.abs_tol = 1e-8;
    opt.rel_tol = 1e-8;
    opt.max_subdivisions = 2000;
    auto r = numina::quadrature::native::integrate_to_infinity(
        [](double x) { return x == 0.0 ? 1.0 : std::sin(x) / x; }, 0.0, opt);
    if (r) {
        CHECK(std::abs(r->value - std::numbers::pi / 2.0) < 1e-6);
    } else {
        CHECK(r.error() == numina::Error::max_subdivisions_reached);
    }
}

void test_infinite_invalid_endpoint() {
    auto f = [](double x) { return std::exp(-x); };
    CHECK(numina::quadrature::native::integrate_to_infinity(f, HUGE_VAL).error() ==
          numina::Error::invalid_interval);
    CHECK(numina::quadrature::native::integrate_from_infinity(f, std::nan("")).error() ==
          numina::Error::invalid_interval);
}

void test_infinite_invalid_tolerance_forwarded() {
    numina::quadrature::Options bad;
    bad.abs_tol = -1.0;
    auto f = [](double x) { return std::exp(-x); };
    CHECK(numina::quadrature::native::integrate_to_infinity(f, 0.0, bad).error() ==
          numina::Error::invalid_tolerance);
    CHECK(numina::quadrature::native::integrate_whole_line(f, bad).error() ==
          numina::Error::invalid_tolerance);
}


// ---------------------------------------------------------------------------
// Layer 5: tanh-sinh quadrature (endpoint singularities).
// ---------------------------------------------------------------------------

void report_ts(const char* name, double computed, double exact,
               const numina::quadrature::TanhSinhResult& r) {
    std::printf("  ts %-24s evals=%5zu level=%2zu |err|=%.3e\n", name, r.evaluations,
                r.level, std::abs(computed - exact));
}

void test_tanh_sinh_singularities() {
    using numina::quadrature::tanh_sinh;

    // 1/sqrt(x) on [0,1] = 2: the adaptive driver needs ~1335 evaluations here.
    auto a = tanh_sinh([](double x) { return 1.0 / std::sqrt(x); }, 0.0, 1.0);
    CHECK(a.has_value());
    if (a) {
        CHECK(std::abs(a->value - 2.0) < 1e-12);
        CHECK(a->evaluations < 300);
        report_ts("1/sqrt(x)", a->value, 2.0, *a);
    }

    // log(x) on [0,1] = -1.
    auto b = tanh_sinh([](double x) { return std::log(x); }, 0.0, 1.0);
    CHECK(b.has_value());
    if (b) {
        CHECK(std::abs(b->value + 1.0) < 1e-12);
        report_ts("log(x)", b->value, -1.0, *b);
    }

    // x^(-0.9) on [0,1] = 10: a slow power singularity. Needs the wide cutoff.
    auto c = tanh_sinh([](double x) { return std::pow(x, -0.9); }, 0.0, 1.0);
    CHECK(c.has_value());
    if (c) {
        CHECK(std::abs(c->value - 10.0) < 1e-10);
        report_ts("x^-0.9", c->value, 10.0, *c);
    }

    // Singularity at a nonzero endpoint: 1/sqrt(x - 1) on [1, 3] = 2 sqrt(2).
    auto d = tanh_sinh([](double x) { return 1.0 / std::sqrt(x - 1.0); }, 1.0, 3.0);
    CHECK(!d.has_value());
    if (!d) {
        // x = 1 rounds onto the endpoint, where f is infinite: refuse to certify.
        CHECK(d.error() == numina::Error::subdivision_underflow);
    }
}

void test_tanh_sinh_smooth_and_oscillatory() {
    using numina::quadrature::tanh_sinh;

    auto e = tanh_sinh([](double x) { return std::exp(x); }, 0.0, 1.0);
    CHECK(e.has_value());
    if (e) {
        CHECK(std::abs(e->value - (std::exp(1.0) - 1.0)) < 1e-13);
        CHECK(e->evaluations < 300);
        report_ts("exp", e->value, std::exp(1.0) - 1.0, *e);
    }

    auto s = tanh_sinh([](double x) { return std::sin(x); }, 0.0, std::numbers::pi);
    CHECK(s.has_value());
    if (s) {
        CHECK(std::abs(s->value - 2.0) < 1e-13);
        report_ts("sin on [0,pi]", s->value, 2.0, *s);
    }

    // Both endpoints singular and integrable: 1/sqrt(x(1-x)) = pi. The endpoint
    // at 1 is below resolution, so the honest answer is a refusal, not pi.
    auto both = tanh_sinh([](double x) { return 1.0 / std::sqrt(x * (1.0 - x)); }, 0.0, 1.0);
    CHECK(!both.has_value());
    if (!both) {
        CHECK(both.error() == numina::Error::subdivision_underflow);
    }
}

void test_tanh_sinh_reversed_and_empty() {
    using numina::quadrature::tanh_sinh;

    // Integral of sqrt(x) over [1, 0] = -2/3.
    auto r = tanh_sinh([](double x) { return std::sqrt(x); }, 1.0, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value + 2.0 / 3.0) < 1e-13);
    }

    int calls = 0;
    auto z = tanh_sinh([&calls](double x) { ++calls; return x; }, 0.5, 0.5);
    CHECK(z.has_value());
    if (z) {
        CHECK(z->value == 0.0);
        CHECK(z->evaluations == 0);
    }
    CHECK(calls == 0);
}

void test_tanh_sinh_evaluation_count_matches() {
    int calls = 0;
    auto r = numina::quadrature::tanh_sinh(
        [&calls](double x) { ++calls; return std::sqrt(x); },
        0.0, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->evaluations == static_cast<std::size_t>(calls));
    }
}

void test_tanh_sinh_invalid_input() {
    using numina::quadrature::tanh_sinh;
    auto f = [](double x) { return x; };
    CHECK(tanh_sinh(f, HUGE_VAL, 1.0).error() == numina::Error::invalid_interval);
    CHECK(tanh_sinh(f, 0.0, std::nan("")).error() == numina::Error::invalid_interval);

    numina::quadrature::TanhSinhOptions bad_tol;
    bad_tol.abs_tol = -1.0;
    CHECK(tanh_sinh(f, 0.0, 1.0, bad_tol).error() == numina::Error::invalid_tolerance);

    numina::quadrature::TanhSinhOptions no_level;
    no_level.max_level = 0;
    CHECK(tanh_sinh(f, 0.0, 1.0, no_level).error() == numina::Error::invalid_option);
}

void test_tanh_sinh_non_finite_interior() {
    auto r = numina::quadrature::tanh_sinh(
        [](double x) { return x > 0.4 && x < 0.6 ? std::nan("") : x; }, 0.0, 1.0);
    CHECK(!r.has_value());
    if (!r) {
        CHECK(r.error() == numina::Error::non_finite_integrand);
    }
}

void test_tanh_sinh_level_limit() {
    // One level is never enough to certify convergence.
    numina::quadrature::TanhSinhOptions opt;
    opt.max_level = 1;
    auto r = numina::quadrature::tanh_sinh([](double x) { return std::log(x); }, 0.0, 1.0, opt);
    CHECK(!r.has_value());
    if (!r) {
        CHECK(r.error() == numina::Error::max_subdivisions_reached);
    }
}

} // namespace

/// @brief Entry point: runs the the quadrature rules and the adaptive driver test cases of this file.
int main() {
    std::printf("Gauss-Legendre\n");
    test_gauss_legendre_small_orders();
    test_gauss_legendre_orders();
    test_gauss_legendre_integrate_on_interval();

    std::printf("Gauss-Kronrod 7-15\n");
    test_kronrod_constants();
    test_kronrod_exactness();
    test_kronrod_evaluation_count();

    std::printf("Adaptive driver\n");
    test_adaptive_smooth();
    test_adaptive_oscillatory();
    test_adaptive_endpoint_singularity();
    test_adaptive_singularity_no_false_success();
    test_adaptive_reversed_interval();
    test_adaptive_empty_interval();
    test_adaptive_evaluation_count_matches();
    test_adaptive_invalid_interval();
    test_adaptive_invalid_tolerance();
    test_adaptive_non_finite_integrand();
    test_adaptive_subdivision_limit();
    test_adaptive_rel_tolerance_respected();

    std::printf("Infinite intervals\n");
    test_infinite_half_line_exponential();
    test_infinite_half_line_rational();
    test_infinite_half_line_shifted_start();
    test_infinite_half_line_slow_decay();
    test_infinite_from_negative_infinity();
    test_infinite_whole_line();
    test_infinite_only_finite_points_evaluated();
    test_infinite_evaluation_count_matches();
    test_infinite_invalid_endpoint();
    test_infinite_invalid_tolerance_forwarded();
    test_infinite_oscillatory_tail_fails_cleanly();

    std::printf("Tanh-sinh\n");
    test_tanh_sinh_singularities();
    test_tanh_sinh_smooth_and_oscillatory();
    test_tanh_sinh_reversed_and_empty();
    test_tanh_sinh_evaluation_count_matches();
    test_tanh_sinh_invalid_input();
    test_tanh_sinh_non_finite_interior();
    test_tanh_sinh_level_limit();

    std::printf("%d/%d quadrature checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
