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
#include <complex>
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

// Stability function of a general S-stage method: R(z) = 1 + z b^T (I - z A)^{-1} 1,
// with the linear system solved by Gaussian elimination with partial pivoting.
template <std::size_t S>
std::complex<double> stability_general(const numina::ode::Tableau<S>& tab, std::complex<double> z) {
    std::array<std::array<std::complex<double>, S + 1>, S> m{};
    for (std::size_t i = 0; i < S; ++i) {
        for (std::size_t j = 0; j < S; ++j) {
            m[i][j] = (i == j ? 1.0 : 0.0) - z * tab.a[i][j];
        }
        m[i][S] = 1.0;
    }
    for (std::size_t col = 0; col < S; ++col) {
        std::size_t piv = col;
        for (std::size_t r = col + 1; r < S; ++r) {
            if (std::abs(m[r][col]) > std::abs(m[piv][col])) piv = r;
        }
        std::swap(m[col], m[piv]);
        for (std::size_t r = col + 1; r < S; ++r) {
            const std::complex<double> factor = m[r][col] / m[col][col];
            for (std::size_t j = col; j <= S; ++j) m[r][j] -= factor * m[col][j];
        }
    }
    std::array<std::complex<double>, S> x{};
    for (std::size_t i = S; i-- > 0;) {
        std::complex<double> acc = m[i][S];
        for (std::size_t j = i + 1; j < S; ++j) acc -= m[i][j] * x[j];
        x[i] = acc / m[i][i];
    }
    std::complex<double> bx = 0.0;
    for (std::size_t i = 0; i < S; ++i) bx += tab.b[i] * x[i];
    return 1.0 + z * bx;
}

// ---------------------------------------------------------------------------
// 1b. Three-stage SDIRK pair of order 3 with embedded order 2 (sdirk_3_2).

void test_sdirk32_tableau() {
    using namespace numina::ode;
    const auto& t = sdirk_3_2;
    check(t.order == 3 && t.embedded_order == 2, "sdirk32: orders are 3 and 2");

    // The stage-interior and output constants: diagonal gamma, row sums c, and c_3 = 1.
    check(std::abs(t.a[0][0] - kSdirk32Gamma) < 1e-15 && std::abs(t.a[1][1] - kSdirk32Gamma) < 1e-15 &&
              std::abs(t.a[2][2] - kSdirk32Gamma) < 1e-15,
          "sdirk32: constant diagonal gamma");
    const double g = kSdirk32Gamma;
    check(std::abs(6.0 * g * g * g - 18.0 * g * g + 9.0 * g - 1.0) < 1e-13,
          "sdirk32: gamma is a root of 6g^3 - 18g^2 + 9g - 1");
    for (std::size_t i = 0; i < 3; ++i) {
        double rowsum = 0.0;
        for (std::size_t j = 0; j < 3; ++j) rowsum += t.a[i][j];
        check(std::abs(rowsum - t.c[i]) < 1e-14, "sdirk32: row sums equal c");
    }
    check(std::abs(t.c[2] - 1.0) < 1e-14, "sdirk32: c_3 = 1");

    // Order 1, 2, 3 conditions of the propagated solution.
    double sb = 0.0, sbc = 0.0, sbc2 = 0.0, sbac = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        sb += t.b[i];
        sbc += t.b[i] * t.c[i];
        sbc2 += t.b[i] * t.c[i] * t.c[i];
        for (std::size_t j = 0; j < 3; ++j) sbac += t.b[i] * t.a[i][j] * t.c[j];
    }
    check(std::abs(sb - 1.0) < 1e-14, "sdirk32: order 1, sum b = 1");
    check(std::abs(sbc - 0.5) < 1e-14, "sdirk32: order 2, sum b c = 1/2");
    check(std::abs(sbc2 - 1.0 / 3.0) < 1e-14, "sdirk32: order 3, sum b c^2 = 1/3");
    check(std::abs(sbac - 1.0 / 6.0) < 1e-14, "sdirk32: order 3, sum b a c = 1/6");

    // Embedded solution: order 1 and order 2 only, and genuinely different from b.
    double hb = 0.0, hbc = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        hb += t.b_hat[i];
        hbc += t.b_hat[i] * t.c[i];
    }
    check(std::abs(hb - 1.0) < 1e-14, "sdirk32: embedded sum b_hat = 1");
    check(std::abs(hbc - 0.5) < 1e-14, "sdirk32: embedded order 2, sum b_hat c = 1/2");
    check(std::abs(t.b_hat[0] - t.b[0]) > 1e-3, "sdirk32: b_hat differs from b");

    // Stiffly accurate: the step value is the last stage, b = last row of a.
    check(t.b[0] == t.a[2][0] && t.b[1] == t.a[2][1] && t.b[2] == t.a[2][2],
          "sdirk32: stiffly accurate (b = last row of a)");

    // A-stability on the imaginary axis (|R(i w)| <= 1) and L-stability (R(-inf) -> 0).
    double worst = 0.0;
    for (int k = 0; k <= 4000; ++k) {
        const double w = std::pow(10.0, -4.0 + 8.0 * k / 4000.0);
        worst = std::max(worst, std::abs(stability_general(t, std::complex<double>(0.0, w))));
    }
    std::printf("sdirk32: max |R(i w)| over w in [1e-4, 1e4] = %.12f\n", worst);
    check(worst <= 1.0 + 1e-10, "sdirk32: A-stable, |R(i w)| <= 1");
    check(std::abs(stability_general(t, std::complex<double>(-1e8, 0.0))) < 1e-6,
          "sdirk32: L-stable, R(-1e8) ~ 0");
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
        check(sol->stats.factorizations >= sol->stats.accepted + sol->stats.rejected &&
                  sol->stats.factorizations <= sol->stats.accepted + sol->stats.rejected + sol->stats.jacobian_refreshes,
              "stats: one factorization per attempt, plus one per in-step Jacobian refresh");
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

void test_sdirk32_integrator() {
    using namespace numina::ode;
    // The order-3 pair on the same three problems as the order-2 driver, with the
    // same tolerances. The step counts of the two are printed side by side.
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;

    // Linear decay.
    const double y0[1] = {1.0};
    auto decay = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    auto lin3 = integrate_implicit(sdirk_3_2, decay, 0.0, 1.0, y0, opt);
    auto lin2 = integrate_implicit(alexander_sdirk2, decay, 0.0, 1.0, y0, opt);
    check(lin3.has_value(), "sdirk32 linear: run succeeds");
    if (lin3 && lin2) {
        const double err3 = std::abs(lin3->y.back() - std::exp(-1.0));
        const double err2 = std::abs(lin2->y.back() - std::exp(-1.0));
        std::printf("sdirk32 linear: accepted=%zu error=%.3e | alexander2 accepted=%zu error=%.3e\n",
                    lin3->stats.accepted, err3, lin2->stats.accepted, err2);
        check(err3 < 1e-5, "sdirk32 linear: error within 1e-5 at rtol 1e-6");
        check(lin3->t.back() == 1.0, "sdirk32 linear: last time is tf exactly");
    }

    // Stiff scalar problem with a slow exact solution y = cos t.
    auto stiff = [](double t, std::span<const double> y, std::span<double> dy) {
        dy[0] = -1000.0 * (y[0] - std::cos(t)) - std::sin(t);
    };
    Options stiff_opt;
    stiff_opt.rtol = 1e-4;
    stiff_opt.atol = 1e-6;
    auto st3 = integrate_implicit(sdirk_3_2, stiff, 0.0, 10.0, y0, stiff_opt);
    auto st2 = integrate_implicit(alexander_sdirk2, stiff, 0.0, 10.0, y0, stiff_opt);
    check(st3.has_value(), "sdirk32 stiff scalar: run succeeds");
    if (st3 && st2) {
        const double err3 = std::abs(st3->y.back() - std::cos(10.0));
        std::printf("sdirk32 stiff scalar: accepted=%zu rejected=%zu error=%.3e | alexander2 accepted=%zu\n",
                    st3->stats.accepted, st3->stats.rejected, err3, st2->stats.accepted);
        check(err3 < 1e-3, "sdirk32 stiff scalar: error below 1e-3 on the slow solution");
        check(st3->stats.factorizations >= st3->stats.accepted + st3->stats.rejected &&
                  st3->stats.factorizations <= st3->stats.accepted + st3->stats.rejected + st3->stats.jacobian_refreshes,
              "sdirk32 stats: one factorization per attempt, plus one per in-step Jacobian refresh");
    }

    // Robertson at t = 40, against the same reference values as the order-2 test.
    const double rob0[3] = {1.0, 0.0, 0.0};
    auto rob = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    };
    Options rob_opt;
    rob_opt.rtol = 1e-6;
    rob_opt.atol = 1e-12;
    auto r3 = integrate_implicit(sdirk_3_2, rob, 0.0, 40.0, rob0, rob_opt);
    check(r3.has_value(), "sdirk32 robertson: run succeeds");
    if (r3) {
        const auto y = r3->state(r3->t.size() - 1);
        std::printf("sdirk32 robertson at t=40: y1=%.10f y2=%.6e y3=%.10f (accepted=%zu)\n", y[0], y[1],
                    y[2], r3->stats.accepted);
        check(std::abs(y[0] - 0.7158270687) < 1e-4, "sdirk32 robertson: y1 matches the reference");
        check(std::abs(y[2] - 0.2841637457) < 1e-4, "sdirk32 robertson: y3 matches the reference");
        check(std::abs(y[1] - 9.185534764e-6) < 1e-7, "sdirk32 robertson: y2 matches the reference");
        check(std::abs(y[0] + y[1] + y[2] - 1.0) < 1e-8, "sdirk32 robertson: mass is conserved");
    }
}

// ---------------------------------------------------------------------------
// 3b. Jacobian reuse across steps.

void test_jacobian_reuse() {
    using namespace numina::ode;
    const std::size_t max_age = numina::ode::detail::kJacobianMaxAge;

    // Linear decay: the Jacobian is constant, so reuse is exact and the only
    // refresh is the periodic one. Attempts are accepted + rejected.
    const double y0[1] = {1.0};
    auto decay = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-10;
    auto lin = integrate_implicit(decay, 0.0, 1.0, y0, opt);
    check(lin.has_value(), "jacobian reuse: linear run succeeds");
    if (lin) {
        const std::size_t attempts = lin->stats.accepted + lin->stats.rejected;
        std::printf("jacobian reuse, linear: attempts=%zu jacobians=%zu\n", attempts, lin->stats.jacobians);
        check(lin->stats.jacobians >= 1, "jacobian reuse: the first attempt builds a Jacobian");
        check(lin->stats.jacobians <= attempts / max_age + 1,
              "jacobian reuse: linear problem rebuilds only at the periodic refresh");
        check(lin->stats.jacobians < attempts, "jacobian reuse: fewer Jacobians than attempts");
    }

    // Stiff scalar: the Jacobian is -1000 everywhere, so the reuse is exact here too.
    auto stiff = [](double t, std::span<const double> y, std::span<double> dy) {
        dy[0] = -1000.0 * (y[0] - std::cos(t)) - std::sin(t);
    };
    Options stiff_opt;
    stiff_opt.rtol = 1e-4;
    stiff_opt.atol = 1e-6;
    auto st = integrate_implicit(stiff, 0.0, 10.0, y0, stiff_opt);
    check(st.has_value(), "jacobian reuse: stiff run succeeds");
    if (st) {
        const std::size_t attempts = st->stats.accepted + st->stats.rejected;
        std::printf("jacobian reuse, stiff: attempts=%zu jacobians=%zu evaluations=%zu\n", attempts,
                    st->stats.jacobians, st->stats.evaluations);
        check(st->stats.jacobians <= attempts / max_age + st->stats.newton_failures +
                                       st->stats.jacobian_refreshes + 1,
              "jacobian reuse: stiff rebuilds only at refresh, after a failed attempt or on slow Newton");
        check(std::abs(st->y.back() - std::cos(10.0)) < 1e-3,
              "jacobian reuse: stiff error still below 1e-3");
    }

    // Robertson: the Jacobian changes strongly along the trajectory. Reuse must not
    // change the answer beyond the tolerance, and must save Jacobians.
    const double rob0[3] = {1.0, 0.0, 0.0};
    auto rob = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    };
    Options rob_opt;
    rob_opt.rtol = 1e-6;
    rob_opt.atol = 1e-12;
    auto r = integrate_implicit(rob, 0.0, 40.0, rob0, rob_opt);
    check(r.has_value(), "jacobian reuse: robertson run succeeds");
    if (r) {
        const std::size_t attempts = r->stats.accepted + r->stats.rejected;
        std::printf("jacobian reuse, robertson: attempts=%zu jacobians=%zu newton_failures=%zu\n",
                    attempts, r->stats.jacobians, r->stats.newton_failures);
        check(r->stats.jacobians < attempts, "jacobian reuse: robertson saves Jacobians");
        check(r->stats.jacobian_refreshes >= 1, "jacobian reuse: slow Newton triggers an in-step refresh");
        const auto y = r->state(r->t.size() - 1);
        check(std::abs(y[0] - 0.7158270687) < 1e-4 && std::abs(y[2] - 0.2841637457) < 1e-4,
              "jacobian reuse: robertson still matches the reference");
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

// Derivatives stored for dense output (last SDIRK stage) equal f at the accepted points.
void test_stored_derivatives_sdirk() {
    // Runtime-opaque dimension. With a compile-time size of 1, GCC 13 -O2 reported an
    // array-bounds error inside the inlined LU under -Werror, while ASan at -O1 found no
    // out-of-bounds access. Hiding the size removes the warning; the cause was not isolated further.
    const volatile std::size_t dim = 1;  // runtime-opaque size: no constant folding into the LU
    const std::vector<double> y0(dim, 1.0);
    auto f = [](double t, std::span<const double> y, std::span<double> d) { d[0] = -50.0 * y[0] + std::sin(t); };
    numina::ode::Options opt;
    opt.rtol = 1e-8;
    opt.atol = 1e-10;
    auto sol = numina::ode::integrate_implicit(f, 0.0, 3.0, std::span<const double>(y0), opt);
    check(sol.has_value(), "sdirk stored: succeeded");
    if (!sol) {
        return;
    }
    check(sol->dydt.size() == sol->y.size(), "sdirk stored: one derivative per accepted point");
    double worst = 0.0;
    for (std::size_t k = 0; k < sol->t.size(); ++k) {
        double fk[1];
        f(sol->t[k], sol->state(k), std::span<double>(fk, 1));
        worst = std::max(worst, std::abs(fk[0] - sol->dydt[k]));
    }
    std::printf("sdirk stored derivative worst mismatch %.3e\n", worst);
    check(worst < 1e-6, "sdirk stored: derivatives match f at the accepted points");
}

int main() {
    test_stored_derivatives_sdirk();
    test_tableau();
    test_sdirk32_tableau();
    test_lu();
    test_linear_accuracy();
    test_stiff_scalar();
    test_robertson();
    test_sdirk32_integrator();
    test_backward();
    test_jacobian_reuse();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
