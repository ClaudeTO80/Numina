/**
 * @file test_ode.cpp
 * @brief Tests of the explicit Runge-Kutta integrators (numina/ode).
 *
 * Three groups, so a failure points to one layer:
 *  1. Tableau: consistency and order conditions on the coefficients.
 *  2. Fixed step: measured order of convergence against exact solutions.
 *  3. Adaptive driver: accuracy, backward integration, error paths, counters.
 */
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <cstdio>
#include <numbers>
#include <vector>

#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/tableau.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr double kTol = 1e-12;

template <std::size_t S>
bool near(double a, double b, double tol = kTol) {
    return std::abs(a - b) <= tol;
}

// Sum over stages of b_i * c_i^k, the order condition sum b c^k = 1/(k+1).
template <std::size_t S>
double weighted_power(const std::array<double, S>& w, const std::array<double, S>& c, int k) {
    double acc = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
        acc += w[i] * std::pow(c[i], k);
    }
    return acc;
}

// Row sums of a must equal c (consistency).
template <std::size_t S>
bool rows_consistent(const numina::ode::Tableau<S>& tab) {
    for (std::size_t s = 0; s < S; ++s) {
        double row = 0.0;
        for (std::size_t j = 0; j < S; ++j) {
            row += tab.a[s][j];
        }
        if (!near<S>(row, tab.c[s])) {
            return false;
        }
    }
    return true;
}

// Order-3 condition sum_i b_i sum_j a_ij c_j = 1/6 and order-4 condition
// sum_i b_i c_i sum_j a_ij c_j = 1/8. Both hold for the classical RK4 and for DP5.
template <std::size_t S>
double bac(const numina::ode::Tableau<S>& tab) {
    double acc = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
        double inner = 0.0;
        for (std::size_t j = 0; j < S; ++j) {
            inner += tab.a[i][j] * tab.c[j];
        }
        acc += tab.b[i] * inner;
    }
    return acc;
}

template <std::size_t S>
double bcac(const numina::ode::Tableau<S>& tab) {
    double acc = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
        double inner = 0.0;
        for (std::size_t j = 0; j < S; ++j) {
            inner += tab.a[i][j] * tab.c[j];
        }
        acc += tab.b[i] * tab.c[i] * inner;
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 1. Tableau checks.

void test_tableaux() {
    using namespace numina::ode;

    check(rows_consistent(rk4), "rk4: row sums of a equal c");
    check(near<4>(weighted_power(rk4.b, rk4.c, 0), 1.0), "rk4: sum b = 1");
    check(near<4>(weighted_power(rk4.b, rk4.c, 1), 0.5), "rk4: sum b c = 1/2");
    check(near<4>(weighted_power(rk4.b, rk4.c, 2), 1.0 / 3.0), "rk4: sum b c^2 = 1/3");
    check(near<4>(weighted_power(rk4.b, rk4.c, 3), 0.25), "rk4: sum b c^3 = 1/4");
    check(near<4>(bac(rk4), 1.0 / 6.0), "rk4: sum b a c = 1/6");
    check(near<4>(bcac(rk4), 1.0 / 8.0), "rk4: sum b c a c = 1/8");

    check(rows_consistent(dormand_prince_5_4), "dp54: row sums of a equal c");
    check(near<7>(weighted_power(dormand_prince_5_4.b, dormand_prince_5_4.c, 0), 1.0),
          "dp54: sum b = 1");
    check(near<7>(weighted_power(dormand_prince_5_4.b, dormand_prince_5_4.c, 1), 0.5),
          "dp54: sum b c = 1/2");
    check(near<7>(weighted_power(dormand_prince_5_4.b, dormand_prince_5_4.c, 2), 1.0 / 3.0),
          "dp54: sum b c^2 = 1/3");
    check(near<7>(weighted_power(dormand_prince_5_4.b, dormand_prince_5_4.c, 3), 0.25),
          "dp54: sum b c^3 = 1/4");
    check(near<7>(weighted_power(dormand_prince_5_4.b, dormand_prince_5_4.c, 4), 0.2),
          "dp54: sum b c^4 = 1/5 (order 5)");
    check(near<7>(bac(dormand_prince_5_4), 1.0 / 6.0), "dp54: sum b a c = 1/6");
    check(near<7>(bcac(dormand_prince_5_4), 1.0 / 8.0), "dp54: sum b c a c = 1/8");

    // Embedded weights: consistency and order 4.
    check(near<7>(weighted_power(dormand_prince_5_4.b_hat, dormand_prince_5_4.c, 0), 1.0),
          "dp54 embedded: sum b_hat = 1");
    check(near<7>(weighted_power(dormand_prince_5_4.b_hat, dormand_prince_5_4.c, 1), 0.5),
          "dp54 embedded: sum b_hat c = 1/2");
    check(near<7>(weighted_power(dormand_prince_5_4.b_hat, dormand_prince_5_4.c, 2), 1.0 / 3.0),
          "dp54 embedded: sum b_hat c^2 = 1/3");
    check(near<7>(weighted_power(dormand_prince_5_4.b_hat, dormand_prince_5_4.c, 3), 0.25),
          "dp54 embedded: sum b_hat c^3 = 1/4");
}

// ---------------------------------------------------------------------------
// 2. Fixed-step order of convergence on y' = -y, y(0) = 1, exact e^{-t}.

double fixed_error(const numina::ode::Tableau<4>& tab, std::size_t steps) {
    const double y0[1] = {1.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    auto sol = numina::ode::integrate_fixed(tab, f, 0.0, 1.0, y0, steps);
    if (!sol) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::abs(sol->y.back() - std::exp(-1.0));
}

void test_fixed_order() {
    // Halving h divides the error by 2^4 = 16 asymptotically. At coarse steps
    // (n = 10, 20, 40) the measured order is still 4.06 and 4.03: higher-order
    // terms dominate, and the deviation halves at each refinement. The check uses
    // n = 80, 160, 320, where the pre-asymptotic part is below 0.01.
    const double e1 = fixed_error(numina::ode::rk4, 80);
    const double e2 = fixed_error(numina::ode::rk4, 160);
    const double e3 = fixed_error(numina::ode::rk4, 320);
    const double p1 = std::log2(e1 / e2);
    const double p2 = std::log2(e2 / e3);
    std::printf("rk4 measured order (n=80,160,320): %.5f, %.5f (expected 4)\n", p1, p2);
    check(std::abs(p1 - 4.0) < 0.01 && std::abs(p2 - 4.0) < 0.01, "rk4: measured order is 4");
}

// ---------------------------------------------------------------------------
// 2b. Euler, midpoint, Heun, Kutta 3 and the embedded pairs of order 2(1) and 3(2).

// Order conditions up to order p (p <= 3): sum b = 1, sum b c = 1/2, sum b c^2 = 1/3,
// sum b a c = 1/6. Returns true only if every condition of order <= p holds.
template <std::size_t S>
bool holds_up_to(const numina::ode::Tableau<S>& tab, int p) {
    if (!rows_consistent(tab)) return false;
    if (p >= 1 && !near<S>(weighted_power(tab.b, tab.c, 0), 1.0)) return false;
    if (p >= 2 && !near<S>(weighted_power(tab.b, tab.c, 1), 0.5)) return false;
    if (p >= 3 && !near<S>(weighted_power(tab.b, tab.c, 2), 1.0 / 3.0)) return false;
    if (p >= 3 && !near<S>(bac(tab), 1.0 / 6.0)) return false;
    return true;
}

// Error at t = 1 for y' = -y with n fixed steps, for any tableau.
template <std::size_t S>
double fixed_error_t(const numina::ode::Tableau<S>& tab, std::size_t steps) {
    const double y0[1] = {1.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    auto sol = numina::ode::integrate_fixed(tab, f, 0.0, 1.0, y0, steps);
    if (!sol) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::abs(sol->y.back() - std::exp(-1.0));
}

// Measured order from n = 80, 160, 320, as in test_fixed_order.
template <std::size_t S>
void check_order(const numina::ode::Tableau<S>& tab, double expected, const char* name) {
    const double e1 = fixed_error_t(tab, 80);
    const double e2 = fixed_error_t(tab, 160);
    const double e3 = fixed_error_t(tab, 320);
    const double p1 = std::log2(e1 / e2);
    const double p2 = std::log2(e2 / e3);
    std::printf("%s measured order (n=80,160,320): %.5f, %.5f (expected %.0f)\n", name, p1, p2, expected);
    check(std::abs(p1 - expected) < 0.02 && std::abs(p2 - expected) < 0.02, name);
}

void test_more_tableaux() {
    using namespace numina::ode;

    // Each method satisfies the order conditions of its order, and no higher one
    // that the classical theory forbids at this stage count.
    check(holds_up_to(euler, 1), "euler: order 1 conditions");
    check(holds_up_to(midpoint, 2), "midpoint: order 2 conditions");
    check(holds_up_to(heun, 2), "heun: order 2 conditions");
    check(holds_up_to(kutta3, 3), "kutta3: order 3 conditions");
    check(!holds_up_to(midpoint, 3), "midpoint: order 3 fails (sum b a c != 1/6), as it must");
    check(!holds_up_to(heun, 3), "heun: order 3 fails (sum b a c != 1/6), as it must");
    check(holds_up_to(heun_euler_2_1, 2), "heun-euler: order 2 conditions");
    check(holds_up_to(bogacki_shampine_3_2, 3), "bogacki-shampine: order 3 conditions");

    // Embedded solutions: order 1 for Heun-Euler, order 2 for Bogacki-Shampine.
    check(near<2>(weighted_power(heun_euler_2_1.b_hat, heun_euler_2_1.c, 0), 1.0),
          "heun-euler embedded: sum b_hat = 1");
    check(near<4>(weighted_power(bogacki_shampine_3_2.b_hat, bogacki_shampine_3_2.c, 0), 1.0),
          "bogacki-shampine embedded: sum b_hat = 1");
    check(near<4>(weighted_power(bogacki_shampine_3_2.b_hat, bogacki_shampine_3_2.c, 1), 0.5),
          "bogacki-shampine embedded: sum b_hat c = 1/2 (order 2)");
    check(rows_consistent(bogacki_shampine_3_2), "bogacki-shampine: row sums equal c");

    // Measured order of convergence at fixed step.
    check_order(euler, 1.0, "euler");
    check_order(midpoint, 2.0, "midpoint");
    check_order(heun, 2.0, "heun");
    check_order(kutta3, 3.0, "kutta3");
    check_order(bogacki_shampine_3_2, 3.0, "bogacki-shampine 3(2), propagated");
}

void test_embedded_adaptive() {
    using namespace numina::ode;
    const double y0[1] = {1.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };

    Options opt;
    opt.rtol = 1e-8;
    opt.atol = 1e-12;
    auto bs = integrate(bogacki_shampine_3_2, f, 0.0, 1.0, y0, opt);
    check(bs.has_value(), "bogacki-shampine adaptive: succeeded");
    if (bs) {
        const double err = std::abs(bs->y.back() - std::exp(-1.0));
        std::printf("bogacki-shampine adaptive rtol=1e-8: accepted=%zu rejected=%zu error=%.3e\n",
                    bs->stats.accepted, bs->stats.rejected, err);
        check(err < 1e-7, "bogacki-shampine adaptive: error below 1e-7 at rtol 1e-8");
        // FSAL: the first attempt costs all 4 stages, every later attempt reuses one.
        const std::size_t attempts = bs->stats.accepted + bs->stats.rejected;
        check(bs->stats.evaluations == 4 + 3 * (attempts - 1),
              "bogacki-shampine adaptive: 4 evaluations first attempt, 3 after (FSAL)");
    }

    // Heun-Euler estimates only the first-order error, so it needs many more steps for the
    // same tolerance. The check is on accuracy; the step counts are printed for comparison.
    Options loose;
    loose.rtol = 1e-6;
    loose.atol = 1e-10;
    auto he = integrate(heun_euler_2_1, f, 0.0, 1.0, y0, loose);
    check(he.has_value(), "heun-euler adaptive: succeeded");
    if (he) {
        const double err = std::abs(he->y.back() - std::exp(-1.0));
        std::printf("heun-euler adaptive rtol=1e-6: accepted=%zu error=%.3e\n", he->stats.accepted, err);
        check(err < 1e-5, "heun-euler adaptive: error below 1e-5 at rtol 1e-6");
    }
}

// ---------------------------------------------------------------------------
// 3. Adaptive driver.

void test_adaptive_accuracy() {
    using namespace numina::ode;
    // y' = -y on [0, 1]. Adaptive DP5 should track e^{-1} far below the tolerance
    // of rtol = 1e-8, since the global error is the sum of local errors over steps.
    const double y0[1] = {1.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    Options opt;
    opt.rtol = 1e-8;
    opt.atol = 1e-12;
    auto sol = integrate(f, 0.0, 1.0, y0, opt);
    check(sol.has_value(), "adaptive exp decay: succeeded");
    if (sol) {
        check(near<1>(sol->t.back(), 1.0, 0.0), "adaptive exp decay: last time is tf exactly");
        check(std::abs(sol->y.back() - std::exp(-1.0)) < 1e-7,
              "adaptive exp decay: error below 1e-7 at rtol 1e-8");
        check(sol->stats.accepted > 0, "adaptive exp decay: some steps accepted");
        // FSAL: the first attempt costs all 7 stages, every later attempt reuses one.
        const std::size_t attempts = sol->stats.accepted + sol->stats.rejected;
        check(sol->stats.evaluations == 7 + 6 * (attempts - 1),
              "adaptive exp decay: 7 evaluations first attempt, 6 after (FSAL)");
        check(sol->t.size() == sol->stats.accepted + 1, "adaptive exp decay: one point per step plus t0");
        check(sol->y.size() == sol->t.size() * sol->dimension, "adaptive exp decay: y layout");
    }
}

void test_adaptive_oscillator() {
    using namespace numina::ode;
    // Harmonic oscillator: y0 = cos t, y1 = -sin t as a 2-component system, exact
    // solution y(t) = (cos t, -sin t) with y(0) = (1, 0). Integrated over ten periods.
    const double y0[2] = {1.0, 0.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = y[1];
        dy[1] = -y[0];
    };
    Options opt;
    opt.rtol = 1e-9;
    opt.atol = 1e-12;
    const double tf = 20.0 * std::numbers::pi;
    auto sol = integrate(f, 0.0, tf, y0, opt);
    check(sol.has_value(), "oscillator: succeeded");
    if (sol) {
        const auto last = sol->state(sol->t.size() - 1);
        const double err = std::hypot(last[0] - std::cos(tf), last[1] + std::sin(tf));
        std::printf("oscillator: accepted=%zu rejected=%zu error=%.3e\n",
                    sol->stats.accepted, sol->stats.rejected, err);
        check(err < 1e-6, "oscillator: error below 1e-6 after ten periods at rtol 1e-9");
    }
}

void test_backward() {
    using namespace numina::ode;
    // Backward in time: y' = -y, y(1) = e^{-1}, integrated to tf = 0 must give y(0) = 1.
    const double y0[1] = {std::exp(-1.0)};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    Options opt;
    opt.rtol = 1e-9;
    opt.atol = 1e-12;
    auto sol = integrate(f, 1.0, 0.0, y0, opt);
    check(sol.has_value(), "backward: succeeded");
    if (sol) {
        check(near<1>(sol->t.back(), 0.0, 0.0), "backward: last time is tf exactly");
        check(std::abs(sol->y.back() - 1.0) < 1e-7, "backward: recovers y(0) = 1");
        check(sol->t.front() > sol->t.back(), "backward: times decrease");
    }
}

void test_zero_interval() {
    using namespace numina::ode;
    const double y0[1] = {3.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    auto sol = integrate(f, 2.0, 2.0, y0);
    check(sol.has_value() && sol->t.size() == 1 && sol->y[0] == 3.0,
          "zero interval: returns the initial point only");
}

void test_errors() {
    using namespace numina::ode;
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    const double y0[1] = {1.0};
    const double nan_y0[1] = {std::numeric_limits<double>::quiet_NaN()};

    auto empty = integrate(f, 0.0, 1.0, std::span<const double>{});
    check(!empty && empty.error() == numina::Error::dimension_mismatch, "error: empty y0");

    auto bad_t = integrate(f, std::numeric_limits<double>::quiet_NaN(), 1.0, y0);
    check(!bad_t && bad_t.error() == numina::Error::invalid_interval, "error: NaN t0");

    auto nan_state = integrate(f, 0.0, 1.0, nan_y0);
    check(!nan_state && nan_state.error() == numina::Error::non_finite_state, "error: NaN y0");

    Options neg;
    neg.rtol = -1.0;
    auto bad_tol = integrate(f, 0.0, 1.0, y0, neg);
    check(!bad_tol && bad_tol.error() == numina::Error::invalid_tolerance, "error: negative rtol");

    Options zero;
    zero.rtol = 0.0;
    zero.atol = 0.0;
    auto zero_tol = integrate(f, 0.0, 1.0, y0, zero);
    check(!zero_tol && zero_tol.error() == numina::Error::invalid_tolerance,
          "error: rtol and atol both zero");

    Options zero_steps;
    zero_steps.max_steps = 0;
    auto bad_opt = integrate(f, 0.0, 1.0, y0, zero_steps);
    check(!bad_opt && bad_opt.error() == numina::Error::invalid_option, "error: max_steps zero");

    Options few;
    few.max_steps = 1;
    few.rtol = 1e-12;
    few.atol = 1e-14;
    auto limited = integrate(f, 0.0, 10.0, y0, few);
    check(!limited && limited.error() == numina::Error::max_steps_reached,
          "error: max_steps_reached on a hard problem");

    // A right-hand side that returns NaN never meets the tolerance: the step shrinks
    // until it falls below the rounding floor.
    auto nan_f = [](double, std::span<const double>, std::span<double> dy) {
        dy[0] = std::numeric_limits<double>::quiet_NaN();
    };
    auto underflow = integrate(nan_f, 0.0, 1.0, y0);
    check(!underflow && underflow.error() == numina::Error::step_underflow,
          "error: NaN derivative leads to step_underflow");

    auto fixed_bad = integrate_fixed(rk4, f, 0.0, 1.0, y0, 0);
    check(!fixed_bad && fixed_bad.error() == numina::Error::invalid_option,
          "error: zero fixed steps");

    // Dormand-Prince is embedded; a tableau without one cannot run the adaptive driver.
    auto no_embedded = integrate(rk4, f, 0.0, 1.0, y0);
    check(!no_embedded && no_embedded.error() == numina::Error::invalid_option,
          "error: adaptive driver needs an embedded pair");
}

}  // namespace

int main() {
    test_tableaux();
    test_fixed_order();
    test_more_tableaux();
    test_embedded_adaptive();
    test_adaptive_accuracy();
    test_adaptive_oscillator();
    test_backward();
    test_zero_interval();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
