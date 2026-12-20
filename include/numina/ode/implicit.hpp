/**
 * @file implicit.hpp
 * @brief Adaptive diagonally implicit Runge-Kutta (SDIRK) integrator for stiff y' = f(t, y).
 *
 * Each step solves the stage equations by simplified Newton iteration:
 *  - the Jacobian J = df/dy is estimated by forward differences, one column per
 *    component (n extra evaluations of f). It is reused across steps: it is
 *    rebuilt only when missing, when it is older than kJacobianMaxAge steps, when
 *    a step fails with a Jacobian built before the step, or when the Newton
 *    correction of a stage shrinks by less than kNewtonSlowRate (then it is
 *    rebuilt at the step start, at most once per attempt);
 *  - the Newton matrix M = I - h*gamma*J depends on h, so it is formed and
 *    factored once per step with the dense LU of dense_lu.hpp, and reused by
 *    every stage and iteration;
 *  - a stage converges when the scaled correction h*gamma*dk is at most
 *    kNewtonTol in units of the local tolerance.
 *
 * A step fails when a Newton iteration does not converge, when M is singular,
 * or when the local error estimate exceeds the tolerance. A failed step is
 * retried with a smaller size. The error estimate and the step controller are
 * the same as in explicit_rk.hpp.
 *
 * The tableau must be diagonally implicit: lower triangular a, constant
 * diagonal gamma > 0. alexander_sdirk2 satisfies this. Each stage uses the
 * Jacobian of the last refresh, which may be from an earlier point than the
 * step start, so the method is not exact in the implicit equations; the stiff
 * accuracy tests measure what this costs.
 */
#ifndef NUMINA_ODE_IMPLICIT_HPP
#define NUMINA_ODE_IMPLICIT_HPP

#include <algorithm>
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
#include "numina/ode/tableau.hpp"

namespace numina::ode {

namespace detail {

/// Newton iterations allowed per stage before the step is retried.
inline constexpr int kMaxNewton = 10;
/// Convergence: scaled size of the Newton correction, in units of the local tolerance.
inline constexpr double kNewtonTol = 0.05;
/// Attempted steps after which a reused Jacobian is rebuilt, whether or not a step failed.
inline constexpr std::size_t kJacobianMaxAge = 20;
/// A Newton correction larger than this fraction of the previous one counts as slow convergence.
inline constexpr double kNewtonSlowRate = 0.5;

}  // namespace detail

/**
 * @brief Adaptive SDIRK integration of y' = f(t, y) from t0 to tf.
 *
 * @tparam S Number of stages.
 * @tparam F Callable void(double, std::span<const double>, std::span<double>).
 * @return The accepted points, or an Error:
 *  - the errors of integrate() (dimension_mismatch, invalid_interval, non_finite_state,
 *    invalid_tolerance, invalid_option, max_steps_reached, step_underflow);
 *  - invalid_option also when the tableau is not diagonally implicit or has no embedded pair;
 *  - singular_matrix is not returned: a singular Newton matrix makes the step fail and shrink.
 */
template <std::size_t S, class F>
[[nodiscard]] std::expected<Solution, Error>
integrate_implicit(const Tableau<S>& tab, F&& f, double t0, double tf,
                   std::span<const double> y0, const Options& opt = {}) {
    if (auto ok = detail::validate_input(y0, t0, tf); !ok) {
        return std::unexpected(ok.error());
    }
    if (opt.rtol < 0.0 || opt.atol < 0.0 || (opt.rtol == 0.0 && opt.atol == 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.h0 < 0.0 || opt.hmax < 0.0 || opt.max_steps == 0 || tab.embedded_order == 0) {
        return std::unexpected(Error::invalid_option);
    }
    // Diagonally implicit: lower triangular with one constant positive diagonal.
    const double gamma = tab.a[0][0];
    if (!(gamma > 0.0)) {
        return std::unexpected(Error::invalid_option);
    }
    for (std::size_t i = 0; i < S; ++i) {
        if (tab.a[i][i] != gamma) {
            return std::unexpected(Error::invalid_option);
        }
        for (std::size_t j = i + 1; j < S; ++j) {
            if (tab.a[i][j] != 0.0) {
                return std::unexpected(Error::invalid_option);
            }
        }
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
    const double q = static_cast<double>(std::min(tab.order, tab.embedded_order));
    const double sqrt_eps = std::sqrt(std::numeric_limits<double>::epsilon());

    // Every evaluation of f goes through this counter, so Stats is exact.
    auto fc = [&](double tt, std::span<const double> yy, std::span<double> dd) {
        ++sol.stats.evaluations;
        f(tt, yy, dd);
    };

    std::vector<double> y(y0.begin(), y0.end());
    std::vector<double> ynew(n), err(n), f0(n), fcol(n), yp(n), base(n), yst(n);
    std::vector<double> k(S * n), jac(n * n), m(n * n), delta(n), rhs(n);
    std::vector<std::size_t> piv(n);
    double t = t0;
    // The Jacobian in jac is valid when jac_valid; jac_age counts attempts since its
    // last rebuild, and jac_fresh says whether it was built at (t, y) for this attempt.
    bool jac_valid = false;
    bool jac_fresh = false;
    std::size_t jac_age = 0;

    // Jacobian at (t, y) by forward differences, one column per component.
    auto rebuild_jacobian = [&]() {
        for (std::size_t j = 0; j < n; ++j) {
            yp = y;
            const double d = sqrt_eps * std::max(std::abs(y[j]), 1.0);
            yp[j] = y[j] + d;
            const double dj = yp[j] - y[j];  // exact increment after rounding
            fc(t, yp, fcol);
            for (std::size_t i = 0; i < n; ++i) {
                jac[i * n + j] = (fcol[i] - f0[i]) / dj;
            }
        }
        ++sol.stats.jacobians;
    };

    // Newton matrix M = I - h*gamma*J, factored. Returns false when M is singular.
    auto factor_newton = [&](double hh) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                m[i * n + j] = (i == j ? 1.0 : 0.0) - hh * gamma * jac[i * n + j];
            }
        }
        ++sol.stats.factorizations;
        return detail::lu_factor(m, piv, n).has_value();
    };

    while (dir * (tf - t) > 0.0) {
        if (sol.stats.accepted >= opt.max_steps) {
            return std::unexpected(Error::max_steps_reached);
        }
        const double remaining = std::abs(tf - t);
        const bool last = h_mag >= remaining;
        const double step_mag = last ? remaining : h_mag;
        const double h = dir * step_mag;

        // f(t, y) is the stage guess in every attempt.
        fc(t, y, f0);
        jac_fresh = !jac_valid || jac_age >= detail::kJacobianMaxAge;
        if (jac_fresh) {
            rebuild_jacobian();
            jac_valid = true;
            jac_age = 0;
        }
        ++jac_age;

        bool step_ok = factor_newton(h);

        // Stages: k_i solves k_i = f(t + c_i h, y + h * sum_{j<i} a_ij k_j + h*gamma*k_i).
        for (std::size_t s = 0; step_ok && s < S; ++s) {
            for (std::size_t i = 0; i < n; ++i) {
                double acc = y[i];
                for (std::size_t j = 0; j < s; ++j) {
                    acc += h * tab.a[s][j] * k[j * n + i];
                }
                base[i] = acc;
            }
            std::span<double> ks(k.data() + s * n, n);
            std::copy(f0.begin(), f0.end(), ks.begin());  // initial guess: f at the step start
            bool converged = false;
            double prev_corr = 0.0;
            for (int it = 0; it < detail::kMaxNewton && !converged; ++it) {
                for (std::size_t i = 0; i < n; ++i) {
                    yst[i] = base[i] + h * gamma * ks[i];
                }
                fc(t + tab.c[s] * h, yst, fcol);
                // Residual G = k - f(...); Newton step solves M * delta = -G.
                for (std::size_t i = 0; i < n; ++i) {
                    rhs[i] = -(ks[i] - fcol[i]);
                }
                detail::lu_solve(m, piv, n, rhs);
                for (std::size_t i = 0; i < n; ++i) {
                    ks[i] += rhs[i];
                }
                // Size of the change in the stage value, h*gamma*delta, scaled to the tolerance.
                for (std::size_t i = 0; i < n; ++i) {
                    delta[i] = h * gamma * rhs[i];
                }
                const double corr = detail::scaled_error_norm(delta, y, y, opt.rtol, opt.atol);
                converged = corr <= detail::kNewtonTol;
                // Slow convergence with a Jacobian from an earlier point: rebuild it at
                // (t, y) once per attempt and refactor M. A fresh Jacobian is not rebuilt,
                // because it would be the same matrix.
                if (!converged && !jac_fresh && it > 0 && corr > detail::kNewtonSlowRate * prev_corr) {
                    rebuild_jacobian();
                    ++sol.stats.jacobian_refreshes;
                    jac_valid = true;
                    jac_age = 0;
                    jac_fresh = true;
                    if (!factor_newton(h)) {
                        break;
                    }
                }
                prev_corr = corr;
            }
            step_ok = converged;
        }

        if (!step_ok) {
            ++sol.stats.newton_failures;
            ++sol.stats.rejected;
            if (!jac_fresh) {
                // The reused Jacobian may be the cause: rebuild it and retry the same size.
                // A failure with a fresh Jacobian shrinks the step as before.
                jac_valid = false;
                continue;
            }
            h_mag = step_mag * 0.25;
            if (h_mag < floor_mag) {
                return std::unexpected(Error::step_underflow);
            }
            continue;
        }

        // Solution and local error estimate from the stage derivatives.
        for (std::size_t i = 0; i < n; ++i) {
            double acc = y[i];
            double e = 0.0;
            for (std::size_t j = 0; j < S; ++j) {
                acc += h * tab.b[j] * k[j * n + i];
                e += h * (tab.b[j] - tab.b_hat[j]) * k[j * n + i];
            }
            ynew[i] = acc;
            err[i] = e;
        }
        const double e = detail::scaled_error_norm(err, y, ynew, opt.rtol, opt.atol);

        double factor;
        if (e <= 1.0) {
            t = last ? tf : t + h;
            y.swap(ynew);
            sol.t.push_back(t);
            sol.y.insert(sol.y.end(), y.begin(), y.end());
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
    return sol;
}

/**
 * @brief Adaptive integration with the two-stage Alexander SDIRK (order 2, L-stable).
 */
template <class F>
[[nodiscard]] std::expected<Solution, Error>
integrate_implicit(F&& f, double t0, double tf, std::span<const double> y0, const Options& opt = {}) {
    return integrate_implicit(alexander_sdirk2, std::forward<F>(f), t0, tf, y0, opt);
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_IMPLICIT_HPP
