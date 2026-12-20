/**
 * @file test_ode_implicit.cpp
 * @brief Tests of the dense LU and of the adaptive SDIRK integrator (numina/ode/implicit.hpp).
 *
 * Groups, so a failure points to one layer:
 *  1. Tableau: order conditions, stiff accuracy and the stability function of
 *     the two-stage Alexander SDIRK, checked from the coefficients.
 *  2. Dense LU: solves against a known solution, and singular input.
 *  3. Integrator: accuracy on linear problems, stiff problems (where the explicit
 *     driver needs far more steps), the Robertson problem against published
 *     reference values, backward integration, statistics and error paths.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>

#include "numina/ode/dense_lu.hpp"
#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/implicit.hpp"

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

using numina::ode::alexander_sdirk2;
constexpr double kGamma = numina::ode::kAlexanderGamma;

// Stability function R(z) = 1 + z * b^T (I - z A)^{-1} 1 for the 2-stage method.
double stability(double z) {
    // Solve (I - zA) x = 1 with the 2x2 matrix I - zA.
    const double a11 = 1.0 - z * alexander_sdirk2.a[0][0];
    const double a12 = -z * alexander_sdirk2.a[0][1];
    const double a21 = -z * alexander_sdirk2.a[1][0];
    const double a22 = 1.0 - z * alexander_sdirk2.a[1][1];
    const double det = a11 * a22 - a12 * a21;
    const double x1 = (a22 - a12) / det;
    const double x2 = (a11 - a21) / det;
    return 1.0 + z * (alexander_sdirk2.b[0] * x1 + alexander_sdirk2.b[1] * x2);
}

// ---------------------------------------------------------------------------
// 1. Tableau.

void test_tableau() {
    const auto& t = alexander_sdirk2;
    check(std::abs(t.a[0][0] - kGamma) < 1e-15 && std::abs(t.a[1][1] - kGamma) < 1e-15,
          "tableau: constant diagonal gamma");
    check(std::abs((t.a[0][0]) - t.c[0]) < 1e-15, "tableau: row 1 sums to c_1");
    check(std::abs((t.a[1][0] + t.a[1][1]) - t.c[1]) < 1e-15, "tableau: row 2 sums to c_2");
    check(std::abs(t.b[0] + t.b[1] - 1.0) < 1e-15, "tableau: sum b = 1");
    check(std::abs(t.b[0] * t.c[0] + t.b[1] * t.c[1] - 0.5) < 1e-15,
          "tableau: sum b c = 1/2 (order 2)");
    check(std::abs(t.b_hat[0] + t.b_hat[1] - 1.0) < 1e-15, "tableau: embedded sum b_hat = 1");
    check(t.b[0] == t.a[1][0] && t.b[1] == t.a[1][1], "tableau: stiffly accurate (b = last row of a)");

    // L-stability: R(z) -> 0 as z -> -infinity.
    check(std::abs(stability(-1e8)) < 1e-6, "tableau: L-stable, R(-1e8) ~ 0");
    // Order 2: R(z) = 1 + z + z^2/2 + O(z^3), so (R - 1 - z)/z^2 -> 1/2.
    const double z = 1e-3;
    const double lead = (stability(z) - 1.0 - z) / (z * z);
    check(std::abs(lead - 0.5) < 1e-2, "tableau: order 2 in the stability function");
}

// ---------------------------------------------------------------------------
// 2. Dense LU.

void test_lu() {
    using namespace numina::ode::detail;
    // A x = b with a known x; A is not symmetric and needs pivoting (zero leading entry).
    const std::size_t n = 4;
    std::vector<double> a = {
        0.0, 2.0, 1.0, 0.0,
        1.0, -1.0, 0.0, 3.0,
        4.0, 0.0, 2.0, 1.0,
        0.0, 1.0, -2.0, 5.0,
    };
    const std::vector<double> x_exact = {1.0, -2.0, 3.0, 0.5};
    std::vector<double> b(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            b[i] += a[i * n + j] * x_exact[j];
        }
    }
    std::vector<double> lu = a;
    std::vector<std::size_t> piv(n);
    auto fac = lu_factor(lu, piv, n);
    check(fac.has_value(), "lu: factors a matrix needing pivoting");
    if (fac) {
        lu_solve(lu, piv, n, b);
        double err = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            err = std::max(err, std::abs(b[i] - x_exact[i]));
        }
        check(err < 1e-12, "lu: solution matches the known x");
    }

    std::vector<double> sing = {1.0, 2.0, 2.0, 4.0};
    std::vector<std::size_t> p2(2);
    auto bad = lu_factor(sing, p2, 2);
    check(!bad && bad.error() == numina::Error::singular_matrix, "lu: singular matrix is reported");
}

// ---------------------------------------------------------------------------
// 3. Integrator.

void test_linear_accuracy() {
    using namespace numina::ode;
    const double y0[1] = {1.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;
    auto sol = integrate_implicit(f, 0.0, 1.0, y0, opt);
    check(sol.has_value(), "linear: y' = -y succeeds");
    if (sol) {
        const double err = std::abs(sol->y.back() - std::exp(-1.0));
        std::printf("linear decay: accepted=%zu rejected=%zu error=%.3e\n",
                    sol->stats.accepted, sol->stats.rejected, err);
        check(err < 1e-5, "linear: error within 1e-5 at rtol 1e-6");
        check(sol->t.back() == 1.0, "linear: last time is tf exactly");
    }
}

void test_stiff_scalar() {
    using namespace numina::ode;
    // y' = -1000 (y - cos t) - sin t, y(0) = 1. Exact solution y = cos t, with a
    // decay rate of 1000: explicit methods need h ~ 1e-3 for stability, implicit
    // methods are limited only by accuracy.
    const double y0[1] = {1.0};
    auto f = [](double t, std::span<const double> y, std::span<double> dy) {
        dy[0] = -1000.0 * (y[0] - std::cos(t)) - std::sin(t);
    };
    Options opt;
    opt.rtol = 1e-4;
    opt.atol = 1e-6;
    auto sol = integrate_implicit(f, 0.0, 10.0, y0, opt);
    check(sol.has_value(), "stiff scalar: implicit run succeeds");
    if (sol) {
        const double err = std::abs(sol->y.back() - std::cos(10.0));
        std::printf("stiff scalar: accepted=%zu rejected=%zu newton_fail=%zu error=%.3e\n",
                    sol->stats.accepted, sol->stats.rejected, sol->stats.newton_failures, err);
        check(err < 1e-3, "stiff scalar: error below 1e-3 on the slow solution");
        check(sol->stats.accepted < 2000, "stiff scalar: step count bounded by accuracy, not stability");
        check(sol->stats.factorizations == sol->stats.accepted + sol->stats.rejected,
              "stats: one factorization per attempted step");
    }

    // The explicit driver on the same problem. Its step is limited by stability,
    // so it spends far more steps for the same tolerance.
    auto ex = integrate(f, 0.0, 10.0, y0, opt);
    if (ex && sol) {
        std::printf("stiff scalar, explicit DP5 for comparison: accepted=%zu\n",
                    ex->stats.accepted);
        check(ex->stats.accepted > 5 * sol->stats.accepted,
              "stiff scalar: explicit driver needs many more steps than implicit");
    }
}

void test_robertson() {
    using namespace numina::ode;
    // Robertson's chemical kinetics: a classic stiff benchmark. Reference values at t = 40
    // from Hairer and Wanner (Solving ODEs II): y1 = 0.7158270687, y2 = 9.185534764e-6,
    // y3 = 0.2841637457.
    const double y0[3] = {1.0, 0.0, 0.0};
    auto f = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    };
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-12;
    auto sol = integrate_implicit(f, 0.0, 40.0, y0, opt);
    check(sol.has_value(), "robertson: run succeeds");
    if (sol) {
        const auto y = sol->state(sol->t.size() - 1);
        std::printf("robertson at t=40: y1=%.10f y2=%.6e y3=%.10f (accepted=%zu)\n",
                    y[0], y[1], y[2], sol->stats.accepted);
        check(std::abs(y[0] - 0.7158270687) < 1e-4, "robertson: y1 matches the reference");
        check(std::abs(y[2] - 0.2841637457) < 1e-4, "robertson: y3 matches the reference");
        check(std::abs(y[1] - 9.185534764e-6) < 1e-7, "robertson: y2 matches the reference");
        check(std::abs(y[0] + y[1] + y[2] - 1.0) < 1e-8, "robertson: mass is conserved");
    }
}

void test_backward() {
    using namespace numina::ode;
    const double y0[1] = {std::exp(-1.0)};
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;
    auto sol = integrate_implicit(f, 1.0, 0.0, y0, opt);
    check(sol.has_value() && std::abs(sol->y.back() - 1.0) < 1e-5,
          "backward: implicit recovers y(0) = 1");
    if (sol) {
        check(sol->t.front() > sol->t.back(), "backward: times decrease");
    }
}

void test_errors() {
    using namespace numina::ode;
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    const double y0[1] = {1.0};

    auto explicit_tab = integrate_implicit(rk4, f, 0.0, 1.0, y0);
    check(!explicit_tab && explicit_tab.error() == numina::Error::invalid_option,
          "error: explicit tableau is rejected by the implicit driver");

    Tableau<2> bad = alexander_sdirk2;
    bad.a[1][1] = 0.5;  // non-constant diagonal
    auto nonconst = integrate_implicit(bad, f, 0.0, 1.0, y0);
    check(!nonconst && nonconst.error() == numina::Error::invalid_option,
          "error: non-constant diagonal is rejected");

    Tableau<2> upper = alexander_sdirk2;
    upper.a[0][1] = 0.1;  // entry above the diagonal
    auto notlower = integrate_implicit(upper, f, 0.0, 1.0, y0);
    check(!notlower && notlower.error() == numina::Error::invalid_option,
          "error: entry above the diagonal is rejected");

    auto empty = integrate_implicit(alexander_sdirk2, f, 0.0, 1.0, std::span<const double>{});
    check(!empty && empty.error() == numina::Error::dimension_mismatch, "error: empty y0");

    Options few;
    few.max_steps = 1;
    few.rtol = 1e-10;
    few.atol = 1e-14;
    auto limited = integrate_implicit(f, 0.0, 10.0, y0, few);
    check(!limited && limited.error() == numina::Error::max_steps_reached,
          "error: max_steps_reached");

    // A right-hand side that is NaN everywhere: every Newton correction is NaN, the
    // stage never converges, and the step shrinks until the floor.
    auto nan_f = [](double, std::span<const double>, std::span<double> dy) {
        dy[0] = std::numeric_limits<double>::quiet_NaN();
    };
    auto underflow = integrate_implicit(nan_f, 0.0, 1.0, y0);
    check(!underflow && underflow.error() == numina::Error::step_underflow,
          "error: NaN derivative leads to step_underflow");

    Options zero;
    zero.rtol = 0.0;
    zero.atol = 0.0;
    auto zero_tol = integrate_implicit(f, 0.0, 1.0, y0, zero);
    check(!zero_tol && zero_tol.error() == numina::Error::invalid_tolerance,
          "error: both tolerances zero");
}

}  // namespace

int main() {
    test_tableau();
    test_lu();
    test_linear_accuracy();
    test_stiff_scalar();
    test_robertson();
    test_backward();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
