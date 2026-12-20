/**
 * @file radau.hpp
 * @brief Radau IIA integrator (3 stages, order 5) for stiff y' = f(t, y), dense linear algebra.
 *
 * Radau IIA is fully implicit: the three stage derivatives are coupled, so each
 * step solves a 3n x 3n system instead of the n x n systems of the SDIRK driver.
 * The method is L-stable and has stage order 3, which keeps stiff problems
 * accurate at large steps.
 *
 * Per step:
 *  - the Jacobian J = df/dy at the step start, by forward differences (n evaluations);
 *  - the Newton matrix M = I_3n - h (A (x) J), factored once per step with dense LU
 *    (an attempt is three steps: one of size h and two of size h/2);
 *  - simplified Newton on the stage derivatives K_i with the frozen J. A stage
 *    value Y_i = y + h sum_j a_ij K_j is converged when its largest correction
 *    is at most the given absolute tolerance.
 *
 * Error control uses step doubling. Each attempt takes one step of size h and
 * two steps of size h/2; with local order p = 5 the difference between the two
 * results divided by 2^p - 1 estimates the local error of the two-half-step
 * result, which is the one accepted. This costs three steps per attempt, against
 * the embedded estimate used by the explicit and SDIRK drivers, which is cheaper
 * but needs an embedded pair that Radau IIA does not have in the same form. The
 * stiff tests in tests/test_ode_radau.cpp check the accuracy this gives.
 *
 * Coefficients, stage order and stiff stability: Hairer and Wanner, Solving Ordinary
 * Differential Equations II, Chapter IV. The step-doubling error estimate and the
 * controller are the ones described in the mainpage, section "Stiff integration:
 * Radau IIA".
 *
 * Solution::dydt holds the derivative at each accepted point, taken from the last
 * stage (Radau IIA is stiffly accurate). That derivative carries the Newton
 * tolerance, amplified by the stiffness: 2.7e-7 on Robertson at rtol 1e-6.
 */
#ifndef NUMINA_ODE_RADAU_HPP
#define NUMINA_ODE_RADAU_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/ode/dense_lu.hpp"
#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/implicit.hpp"

namespace numina::ode {

/// Coefficients of the 3-stage Radau IIA method (order 5, stage order 3).
struct RadauIIA5 {
    static constexpr std::size_t stages = 3;
    static constexpr int order = 5;
    /// Nodes c_i.
    static inline const std::array<double, 3> c{(4.0 - std::sqrt(6.0)) / 10.0,
                                               (4.0 + std::sqrt(6.0)) / 10.0, 1.0};
    /// Coefficients a_ij, full matrix (not lower triangular).
    static inline const std::array<std::array<double, 3>, 3> a{{
        {(88.0 - 7.0 * std::sqrt(6.0)) / 360.0, (296.0 - 169.0 * std::sqrt(6.0)) / 1800.0,
         (-2.0 + 3.0 * std::sqrt(6.0)) / 225.0},
        {(296.0 + 169.0 * std::sqrt(6.0)) / 1800.0, (88.0 + 7.0 * std::sqrt(6.0)) / 360.0,
         (-2.0 - 3.0 * std::sqrt(6.0)) / 225.0},
        {(16.0 - std::sqrt(6.0)) / 36.0, (16.0 + std::sqrt(6.0)) / 36.0, 1.0 / 9.0},
    }};
    /// Weights b_j: the last row of a, since the method is stiffly accurate.
    static inline const std::array<double, 3> b{(16.0 - std::sqrt(6.0)) / 36.0,
                                               (16.0 + std::sqrt(6.0)) / 36.0, 1.0 / 9.0};
};

namespace detail {

/// Newton iterations allowed per Radau step attempt.
inline constexpr int kRadauMaxNewton = 20;

/// Counters the Radau step updates. Owned by the caller, so Stats stays exact.
struct RadauCounters {
    std::size_t evaluations = 0;
    std::size_t factorizations = 0;
    std::size_t jacobians = 0;
    std::size_t newton_failures = 0;
};

/**
 * @brief One Radau IIA step from (t, y) with size h, without error control.
 *
 * @param f Right-hand side, void(double, span<const double>, span<double>).
 * @param newton_tol Absolute tolerance on the largest stage correction.
 * @return true on convergence; false if the Newton matrix is singular or the
 *         iteration did not converge (ynew is then unspecified).
 */
template <class F>
bool radau_step(F& f, double t, double h, std::span<const double> y, std::span<double> ynew,
                double newton_tol, RadauCounters& cnt, std::span<double> dlast = {}) {
    constexpr std::size_t S = RadauIIA5::stages;
    const std::size_t n = y.size();
    const std::size_t N = S * n;

    auto fc = [&](double tt, std::span<const double> yy, std::span<double> dd) {
        ++cnt.evaluations;
        f(tt, yy, dd);
    };

    std::vector<double> f0(n), fcol(n), yp(n), jac(n * n);
    fc(t, y, f0);

    // Jacobian at (t, y) by forward differences, one column per component.
    for (std::size_t j = 0; j < n; ++j) {
        std::copy(y.begin(), y.end(), yp.begin());
        const double d = fd_step(y[j]);
        yp[j] = y[j] + d;
        const double dj = yp[j] - y[j];
        fc(t, yp, fcol);
        for (std::size_t i = 0; i < n; ++i) {
            jac[i * n + j] = (fcol[i] - f0[i]) / dj;
        }
    }
    ++cnt.jacobians;

    // Newton matrix M[(i,r),(j,c)] = delta_ij delta_rc - h a_ij J_rc.
    std::vector<double> m(N * N);
    for (std::size_t i = 0; i < S; ++i) {
        for (std::size_t j = 0; j < S; ++j) {
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    m[(i * n + r) * N + (j * n + c)] =
                        (i == j && r == c ? 1.0 : 0.0) - h * RadauIIA5::a[i][j] * jac[r * n + c];
                }
            }
        }
    }
    std::vector<std::size_t> piv(N);
    ++cnt.factorizations;
    if (!lu_factor(m, piv, N).has_value()) {
        return false;
    }

    // Stage derivatives K_i, starting from f at the step start.
    std::vector<double> k(N), rhs(N), yst(n), fs(n), dy(n);
    for (std::size_t i = 0; i < S; ++i) {
        std::copy(f0.begin(), f0.end(), k.begin() + static_cast<std::ptrdiff_t>(i * n));
    }

    bool converged = false;
    for (int it = 0; it < kRadauMaxNewton && !converged; ++it) {
        // Residual R_i = K_i - f(t + c_i h, Y_i), with Y_i = y + h sum_j a_ij K_j.
        for (std::size_t i = 0; i < S; ++i) {
            for (std::size_t r = 0; r < n; ++r) {
                double acc = y[r];
                for (std::size_t j = 0; j < S; ++j) {
                    acc += h * RadauIIA5::a[i][j] * k[j * n + r];
                }
                yst[r] = acc;
            }
            fc(t + RadauIIA5::c[i] * h, yst, fs);
            for (std::size_t r = 0; r < n; ++r) {
                rhs[i * n + r] = -(k[i * n + r] - fs[r]);
            }
        }
        // Newton correction: M dK = -R.
        lu_solve(m, piv, N, rhs);
        for (std::size_t q = 0; q < N; ++q) {
            k[q] += rhs[q];
        }
        // Largest change of any stage value, Y_i changes by h sum_j a_ij dK_j.
        double corr = 0.0;
        for (std::size_t i = 0; i < S; ++i) {
            for (std::size_t r = 0; r < n; ++r) {
                double acc = 0.0;
                for (std::size_t j = 0; j < S; ++j) {
                    acc += h * RadauIIA5::a[i][j] * rhs[j * n + r];
                }
                corr = std::max(corr, std::abs(acc));
            }
        }
        converged = std::isfinite(corr) && corr <= newton_tol;
        if (!std::isfinite(corr)) {
            break;
        }
    }
    if (!converged) {
        ++cnt.newton_failures;
        return false;
    }

    for (std::size_t r = 0; r < n; ++r) {
        double acc = y[r];
        for (std::size_t j = 0; j < S; ++j) {
            acc += h * RadauIIA5::b[j] * k[j * n + r];
        }
        ynew[r] = acc;
    }
    // Stiffly accurate: the last stage is f at the new point (Y_S = ynew).
    if (!dlast.empty()) {
        std::copy_n(k.begin() + static_cast<std::ptrdiff_t>((S - 1) * n), n, dlast.begin());
    }
    return true;
}

}  // namespace detail

/**
 * @brief Adaptive Radau IIA integration of y' = f(t, y) from t0 to tf.
 *
 * Step doubling with the controller of explicit_rk.hpp, exponent 1/(p+1) for p = 5.
 *
 * @return The accepted points, or an Error: the input errors of integrate()
 *         (dimension_mismatch, invalid_interval, non_finite_state, invalid_tolerance,
 *         invalid_option, max_steps_reached, step_underflow). A failed Newton
 *         iteration or singular matrix shrinks the step and is counted in
 *         Stats::newton_failures; it is not returned as an error.
 */
template <class F>
[[nodiscard]] std::expected<Solution, Error>
integrate_radau5(F&& f, double t0, double tf, std::span<const double> y0, const Options& opt = {}) {
    if (auto ok = detail::validate_input(y0, t0, tf); !ok) {
        return std::unexpected(ok.error());
    }
    if (opt.rtol < 0.0 || opt.atol < 0.0 || (opt.rtol == 0.0 && opt.atol == 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.h0 < 0.0 || opt.hmax < 0.0 || opt.max_steps == 0) {
        return std::unexpected(Error::invalid_option);
    }

    const std::size_t n = y0.size();
    Solution sol;
    sol.dimension = n;
    sol.t.push_back(t0);
    sol.y.insert(sol.y.end(), y0.begin(), y0.end());

    const double span = std::abs(tf - t0);
    if (span == 0.0) {
        return sol;
    }
    const double dir = tf > t0 ? 1.0 : -1.0;
    const double hmax_eff = opt.hmax > 0.0 ? std::min(opt.hmax, span) : span;
    double h_mag = std::min(hmax_eff, opt.h0 > 0.0 ? opt.h0 : 1e-3 * span);
    const double floor_mag = 16.0 * std::numeric_limits<double>::epsilon() *
                             std::max({std::abs(t0), std::abs(tf), span});
    constexpr double q = static_cast<double>(RadauIIA5::order);

    std::vector<double> y(y0.begin(), y0.end());
    std::vector<double> y_big(n), y_half(n), y_half2(n), err(n), dl(n), dl_big(n);
    double t = t0;
    detail::RadauCounters cnt;

    // Derivative at t0, stored for dense output: one evaluation, which the driver needs anyway.
    sol.dydt.resize(n);
    ++cnt.evaluations;
    f(t0, std::span<const double>(y), std::span<double>(sol.dydt));

    while (dir * (tf - t) > 0.0) {
        if (sol.stats.accepted >= opt.max_steps) {
            return std::unexpected(Error::max_steps_reached);
        }
        const double remaining = std::abs(tf - t);
        const bool last = h_mag >= remaining;
        const double step_mag = last ? remaining : h_mag;
        const double h = dir * step_mag;

        // Newton tolerance: a small fraction of the scalar tolerance at the current state.
        double ymax = 0.0;
        for (double v : y) {
            ymax = std::max(ymax, std::abs(v));
        }
        const double newton_tol = 1e-3 * (opt.atol + opt.rtol * ymax);

        const bool ok_big = detail::radau_step(f, t, h, y, y_big, newton_tol, cnt);
        bool ok = ok_big;
        if (ok) {
            ok = detail::radau_step(f, t, 0.5 * h, y, y_half, newton_tol, cnt) &&
                 detail::radau_step(f, t + 0.5 * h, 0.5 * h, y_half, y_half2, newton_tol, cnt, dl);
        }
        if (!ok) {
            ++sol.stats.rejected;
            ++sol.stats.newton_failures;
            h_mag = step_mag * 0.25;
            if (h_mag < floor_mag) {
                return std::unexpected(Error::step_underflow);
            }
            continue;
        }

        // Step doubling: local error of the two-half-step result is (y_big - y_half2) / (2^p - 1).
        const double scale = 1.0 / (std::pow(2.0, q) - 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            err[i] = (y_big[i] - y_half2[i]) * scale;
        }
        const double e = detail::scaled_error_norm(err, y, y_half2, opt.rtol, opt.atol);

        double factor;
        if (e <= 1.0) {
            t = last ? tf : t + h;
            y.swap(y_half2);
            sol.t.push_back(t);
            sol.y.insert(sol.y.end(), y.begin(), y.end());
            sol.dydt.insert(sol.dydt.end(), dl.begin(), dl.end());
            ++sol.stats.accepted;
            factor = e == 0.0 ? 5.0 : std::clamp(0.9 * std::pow(e, -1.0 / (q + 1.0)), 0.2, 5.0);
        } else {
            ++sol.stats.rejected;
            factor = std::clamp(0.9 * std::pow(e, -1.0 / (q + 1.0)), 0.2, 1.0);
        }

        h_mag = std::min(step_mag * factor, hmax_eff);
        if (h_mag < floor_mag) {
            return std::unexpected(Error::step_underflow);
        }
    }
    sol.stats.evaluations = cnt.evaluations;
    sol.stats.factorizations = cnt.factorizations;
    sol.stats.jacobians = cnt.jacobians;
    return sol;
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_RADAU_HPP
