/**
 * @file test_ode_radau.cpp
 * @brief Tests of the Radau IIA integrator (numina/ode/radau.hpp).
 *
 * Groups:
 *  1. Coefficients: order conditions, stage order 3, stiff accuracy.
 *  2. Local order: one step measured against a high-accuracy reference; the error
 *     ratio for a halved step must approach 2^(p+1) = 64.
 *  3. Stiff accuracy: y' = -k (y - cos t) with k = 1e6, against the closed-form
 *     solution; the explicit driver must need far more steps to finish the same run.
 *  4. Robertson problem against the published reference values.
 *  5. Statistics and error paths.
 */
#include <array>
#include <cmath>
#include <cstdio>
#include <span>

#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/radau.hpp"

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

using numina::ode::RadauIIA5;
using R = RadauIIA5;

// ---------------------------------------------------------------------------
// 1. Coefficients.

void test_coefficients() {
    for (int i = 0; i < 3; ++i) {
        double s = 0.0;
        for (int j = 0; j < 3; ++j) {
            s += R::a[i][j];
        }
        check(std::abs(s - R::c[i]) < 1e-14, "radau: row sums equal the nodes");
    }
    for (int k = 1; k <= 5; ++k) {
        double s = 0.0;
        for (int j = 0; j < 3; ++j) {
            s += R::b[j] * std::pow(R::c[j], k - 1);
        }
        check(std::abs(s - 1.0 / k) < 1e-13, "radau: quadrature order conditions up to 5");
    }
    for (int k = 1; k <= 3; ++k) {
        for (int i = 0; i < 3; ++i) {
            double s = 0.0;
            for (int j = 0; j < 3; ++j) {
                s += R::a[i][j] * std::pow(R::c[j], k - 1);
            }
            check(std::abs(s - std::pow(R::c[i], k) / k) < 1e-13, "radau: stage order 3");
        }
    }
    bool stiffly_accurate = true;
    for (int j = 0; j < 3; ++j) {
        stiffly_accurate = stiffly_accurate && std::abs(R::a[2][j] - R::b[j]) < 1e-15;
    }
    check(stiffly_accurate, "radau: last row of a equals b (stiffly accurate)");
}

// ---------------------------------------------------------------------------
// 2. Local order.

// Local error of one Radau step from (t0, y0) of size h, against a tight reference.
template <class F>
double local_error(F& f, double t0, double y0, double h) {
    const double yin[1] = {y0};
    double yout[1];
    numina::ode::detail::RadauCounters cnt;
    if (!numina::ode::detail::radau_step(f, t0, h, std::span<const double>(yin, 1),
                                         std::span<double>(yout, 1), 1e-14, cnt)) {
        return std::nan("");
    }
    numina::ode::Options o;
    o.rtol = 1e-13;
    o.atol = 1e-15;
    auto ref = numina::ode::integrate(numina::ode::dormand_prince_5_4, f, t0, t0 + h,
                                      std::span<const double>(yin, 1), o);
    if (!ref) {
        return std::nan("");
    }
    return std::abs(yout[0] - ref->y.back());
}

void test_local_order() {
    auto lin = [](double, std::span<const double> y, std::span<double> d) { d[0] = -y[0]; };
    auto nl = [](double t, std::span<const double> y, std::span<double> d) {
        d[0] = std::sin(t) * y[0] * y[0] + y[0];
    };
    // Ratio of local errors for h and h/2 is 2^(p+1) = 64 asymptotically. Use small steps,
    // where the h^(p+2) term has decayed; at larger steps the ratio is still well above 32.
    const double rl = local_error(lin, 0.0, 1.0, 0.1) / local_error(lin, 0.0, 1.0, 0.05);
    std::printf("radau local error ratio, linear: %.2f (order 5 -> 64)\n", rl);
    check(rl > 50.0 && rl < 80.0, "radau: local order 5 on y' = -y");

    const double rn = local_error(nl, 0.0, 1.0, 0.05) / local_error(nl, 0.0, 1.0, 0.025);
    std::printf("radau local error ratio, nonlinear: %.2f (order 5 -> 64)\n", rn);
    check(rn > 50.0 && rn < 80.0, "radau: local order 5 on a nonlinear problem");
}

// ---------------------------------------------------------------------------
// 3. Stiff accuracy against the closed-form solution.

// y' = -k (y - cos t), y(0) = 0. Exact: y = (k^2 cos t + k sin t - k^2 e^{-kt}) / (1 + k^2).
double stiff_exact(double t, double k) {
    const double k2 = k * k;
    return (k2 * std::cos(t) + k * std::sin(t) - k2 * std::exp(-k * t)) / (1.0 + k2);
}

void test_stiff() {
    const double k = 1e6;
    auto stiff = [k](double t, std::span<const double> y, std::span<double> d) {
        d[0] = -k * (y[0] - std::cos(t));
    };
    const double y0[1] = {0.0};
    numina::ode::Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-9;
    auto sol = numina::ode::integrate_radau5(stiff, 0.0, 2.0, y0, opt);
    check(sol.has_value(), "radau stiff: succeeded");
    if (sol) {
        const double err = std::abs(sol->y.back() - stiff_exact(2.0, k));
        std::printf("radau stiff k=1e6: accepted=%zu rejected=%zu evals=%zu error=%.3e\n",
                    sol->stats.accepted, sol->stats.rejected, sol->stats.evaluations, err);
        check(err < 1e-5, "radau stiff: error within the tolerance-scale bound");
        check(sol->stats.accepted < 1000, "radau stiff: steps are not limited by stability");
    }

    // The explicit Dormand-Prince driver is stability-limited to h ~ 1e-6 here, so the same
    // run needs about 1e6 steps. A step budget far below that must fail.
    numina::ode::Options capped = opt;
    capped.max_steps = 5000;
    auto explicit_run = numina::ode::integrate(numina::ode::dormand_prince_5_4, stiff, 0.0, 2.0, y0, capped);
    check(!explicit_run && explicit_run.error() == numina::Error::max_steps_reached,
          "radau stiff: the explicit driver exceeds a 5000-step budget on the same problem");
}

// ---------------------------------------------------------------------------
// 4. Robertson problem.

void test_robertson() {
    auto rob = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    };
    const double y0[3] = {1.0, 0.0, 0.0};
    numina::ode::Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;
    auto sol = numina::ode::integrate_radau5(rob, 0.0, 40.0, y0, opt);
    check(sol.has_value(), "radau robertson: succeeded");
    if (sol) {
        const auto y = sol->state(sol->t.size() - 1);
        std::printf("radau robertson t=40: y1=%.10f y2=%.4e y3=%.10f accepted=%zu\n", y[0], y[1], y[2],
                    sol->stats.accepted);
        check(std::abs(y[0] - 0.7158270687) < 1e-4, "radau robertson: y1 matches the reference");
        check(std::abs(y[2] - 0.2841637457) < 1e-4, "radau robertson: y3 matches the reference");
        check(std::abs(y[1] - 9.185534764e-6) < 1e-7, "radau robertson: y2 matches the reference");
        check(std::abs(y[0] + y[1] + y[2] - 1.0) < 1e-8, "radau robertson: mass is conserved");
    }
}

// Derivatives stored for dense output equal f at the accepted points.
void test_stored_derivatives() {
    auto rob = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    };
    const double y0[3] = {1.0, 0.0, 0.0};
    numina::ode::Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;
    auto sol = numina::ode::integrate_radau5(rob, 0.0, 40.0, y0, opt);
    check(sol.has_value(), "radau stored: robertson succeeded");
    if (!sol) {
        return;
    }
    check(sol->dydt.size() == sol->y.size(), "radau stored: one derivative per accepted point");
    double worst = 0.0, scale = 0.0;
    for (std::size_t k = 0; k < sol->t.size(); ++k) {
        double fk[3];
        rob(sol->t[k], sol->state(k), std::span<double>(fk, 3));
        for (int c = 0; c < 3; ++c) {
            worst = std::max(worst, std::abs(fk[c] - sol->dydt[3 * k + c]));
            scale = std::max(scale, std::abs(fk[c]));
        }
    }
    std::printf("radau stored derivative worst mismatch %.3e (scale %.3e)\n", worst, scale);
    check(worst <= 1e-6 * std::max(scale, 1.0), "radau stored: derivatives match f within Newton accuracy");
}

// ---------------------------------------------------------------------------
// 5. Statistics and error paths.

void test_stats_and_errors() {
    auto lin = [](double, std::span<const double> y, std::span<double> d) { d[0] = -y[0]; };
    const double y0[1] = {1.0};
    numina::ode::Options opt;
    opt.rtol = 1e-8;
    opt.atol = 1e-10;
    auto sol = numina::ode::integrate_radau5(lin, 0.0, 1.0, y0, opt);
    check(sol.has_value(), "radau stats: succeeded");
    if (sol) {
        // Each attempt: one step of size h and two of size h/2, so 3 Jacobians and 3 factorizations.
        const std::size_t attempts = sol->stats.accepted + sol->stats.rejected;
        check(sol->stats.jacobians == 3 * attempts, "radau stats: three Jacobians per attempt");
        check(sol->stats.factorizations == 3 * attempts, "radau stats: three factorizations per attempt");
        check(sol->stats.evaluations > 0, "radau stats: evaluations counted");
    }

    auto empty = numina::ode::integrate_radau5(lin, 0.0, 1.0, std::span<const double>{}, opt);
    check(!empty && empty.error() == numina::Error::dimension_mismatch, "radau error: empty y0");
    auto zero_tol = numina::ode::Options{};
    zero_tol.rtol = 0.0;
    zero_tol.atol = 0.0;
    auto bad_tol = numina::ode::integrate_radau5(lin, 0.0, 1.0, y0, zero_tol);
    check(!bad_tol && bad_tol.error() == numina::Error::invalid_tolerance, "radau error: zero tolerances");
    auto bad_steps = numina::ode::Options{};
    bad_steps.max_steps = 0;
    auto zero_budget = numina::ode::integrate_radau5(lin, 0.0, 1.0, y0, bad_steps);
    check(!zero_budget && zero_budget.error() == numina::Error::invalid_option, "radau error: zero step budget");
    numina::ode::Options one;
    one.max_steps = 1;
    one.rtol = 1e-12;
    one.atol = 1e-14;
    auto limited = numina::ode::integrate_radau5(lin, 0.0, 10.0, y0, one);
    check(!limited && limited.error() == numina::Error::max_steps_reached, "radau error: step budget reached");

    auto back = numina::ode::integrate_radau5(lin, 1.0, 0.0, y0, opt);
    check(back.has_value(), "radau: backward integration succeeds");
    if (back) {
        check(back->t.back() == 0.0, "radau: backward integration lands on tf");
    }
}

}  // namespace

int main() {
    test_coefficients();
    test_local_order();
    test_stiff();
    test_robertson();
    test_stats_and_errors();
    test_stored_derivatives();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
