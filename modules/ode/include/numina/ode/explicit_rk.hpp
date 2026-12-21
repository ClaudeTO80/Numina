/**
 * @file explicit_rk.hpp
 * @brief Explicit Runge-Kutta integrators for y' = f(t, y) on dense state vectors.
 *
 * Two drivers are provided:
 *  - integrate(): adaptive step size. Each step compares the propagated
 *    solution with the embedded one; a step is accepted when the scaled RMS
 *    error is at most 1, and the next step size follows the usual controller
 *    h_new = h * clamp(0.9 * err^(-1/(q+1)), 0.2, 5).
 *  - integrate_fixed(): constant step count, no error control. Used to check
 *    the order of a tableau.
 *
 * The error estimate is local. The global error accumulates over steps and
 * is not bounded by the tolerance; the unit tests compare against exact or
 * high-precision references for that reason.
 *
 * The right-hand side is a callable with signature
 *   void(double t, std::span<const double> y, std::span<double> dydt)
 * that fills dydt. Its size equals y0.size(), which must be non-empty.
 */
#ifndef NUMINA_ODE_EXPLICIT_RK_HPP
#define NUMINA_ODE_EXPLICIT_RK_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/ode/tableau.hpp"

namespace numina::ode {

/**
 * @brief Tolerances and limits for adaptive integration.
 *
 * The error of each component is scaled by atol + rtol * max(|y_i|, |y_new_i|).
 * At least one of atol and rtol must be strictly positive.
 */
struct Options {
    /// Relative tolerance, must be >= 0.
    double rtol = 1e-6;
    /// Absolute tolerance, must be >= 0.
    double atol = 1e-9;
    /// Initial step magnitude. 0 selects 1e-3 * |tf - t0|.
    double h0 = 0.0;
    /// Largest step magnitude. 0 means no limit beyond |tf - t0|.
    double hmax = 0.0;
    /// Largest number of accepted steps, must be >= 1.
    std::size_t max_steps = 100000;
};

/**
 * @brief Counters collected during an integration.
 */
struct Stats {
    /// Steps whose error estimate met the tolerance.
    std::size_t accepted = 0;
    /// Steps repeated with a smaller size after failing the tolerance.
    std::size_t rejected = 0;
    /// Calls to the right-hand side.
    std::size_t evaluations = 0;
    /// Implicit solver only: Newton iterations that did not converge (step retried smaller).
    std::size_t newton_failures = 0;
    /// Implicit solver only: LU factorizations of the Newton matrix.
    std::size_t factorizations = 0;
    /// Implicit solver only: Jacobian estimates by forward differences (n + 1 evaluations each).
    std::size_t jacobians = 0;
    /// Implicit solver only: Jacobians rebuilt inside a step because Newton converged slowly.
    std::size_t jacobian_refreshes = 0;
};

/**
 * @brief Accepted points of a solution, in the order they were computed.
 *
 * The state is stored row by row: point k occupies y[k*dimension .. (k+1)*dimension).
 * The first point is the initial condition and the last one is at tf.
 */
struct Solution {
    /// Times of the accepted points, t.front() == t0 and t.back() == tf.
    std::vector<double> t;
    /// Flattened states, size t.size() * dimension.
    std::vector<double> y;
    /// Number of components of the state.
    std::size_t dimension = 0;
    /// Counters for this run.
    Stats stats;
    /// Derivatives f(t, y) at the accepted points, flattened like y. Filled by the drivers
    /// whose last stage is f at the accepted point (FSAL, stiffly accurate tableaux); empty
    /// otherwise, and then DenseOutput evaluates f itself.
    std::vector<double> dydt;

    /// @brief Returns the state at point k as a view into y.
    [[nodiscard]] std::span<const double> state(std::size_t k) const noexcept {
        return {y.data() + k * dimension, dimension};
    }
};

namespace detail {

/// Scaled RMS norm of the local error. Returns +inf if any term is not finite.
inline double scaled_error_norm(std::span<const double> err, std::span<const double> y,
                                std::span<const double> ynew, double rtol, double atol) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < err.size(); ++i) {
        const double sc = atol + rtol * std::max(std::abs(y[i]), std::abs(ynew[i]));
        const double r = err[i] / sc;
        sum += r * r;
    }
    const double norm = std::sqrt(sum / static_cast<double>(err.size()));
    return std::isfinite(norm) ? norm : std::numeric_limits<double>::infinity();
}

/**
 * @brief Performs one explicit Runge-Kutta step from (t, y) with size h.
 *
 * Writes the propagated state to ynew. If the tableau has an embedded pair,
 * writes the local error estimate h * sum_j (b_j - b_hat_j) k_j to err.
 * Stage derivatives are stored in k, which must hold stages * n values.
 *
 * Stages before first_stage are assumed to be already present in k (FSAL reuse)
 * and are not evaluated. Pass 0 to evaluate all of them.
 */
template <std::size_t S, class F>
void rk_step(const Tableau<S>& tab, F& f, double t, double h, std::span<const double> y,
             std::span<double> ynew, std::span<double> err, std::span<double> k,
             std::span<double> ytmp, std::size_t first_stage = 0) {
    const std::size_t n = y.size();
    for (std::size_t s = first_stage; s < S; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            double acc = y[i];
            for (std::size_t j = 0; j < s; ++j) {
                acc += h * tab.a[s][j] * k[j * n + i];
            }
            ytmp[i] = acc;
        }
        f(t + tab.c[s] * h, std::span<const double>(ytmp), k.subspan(s * n, n));
    }
    for (std::size_t i = 0; i < n; ++i) {
        double acc = y[i];
        for (std::size_t j = 0; j < S; ++j) {
            acc += h * tab.b[j] * k[j * n + i];
        }
        ynew[i] = acc;
    }
    if (tab.embedded_order > 0) {
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t j = 0; j < S; ++j) {
                acc += h * (tab.b[j] - tab.b_hat[j]) * k[j * n + i];
            }
            err[i] = acc;
        }
    }
}

/// Checks the options and the initial data shared by both drivers.
inline std::expected<void, Error> validate_input(std::span<const double> y0, double t0, double tf) {
    if (y0.empty()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (!std::isfinite(t0) || !std::isfinite(tf)) {
        return std::unexpected(Error::invalid_interval);
    }
    for (double v : y0) {
        if (!std::isfinite(v)) {
            return std::unexpected(Error::non_finite_state);
        }
    }
    return {};
}

}  // namespace detail

/**
 * @brief Adaptive integration of y' = f(t, y) from t0 to tf with a given tableau.
 *
 * @tparam S Number of stages of the tableau.
 * @tparam F Callable as described in the file documentation.
 * @param tab Tableau with an embedded pair (embedded_order > 0).
 * @param f Right-hand side.
 * @param t0 Initial time.
 * @param tf Final time; may be smaller than t0 for backward integration.
 * @param y0 Initial state, non-empty and finite.
 * @param opt Tolerances and limits.
 * @return The accepted points, or an Error:
 *  - dimension_mismatch: y0 is empty;
 *  - invalid_interval: t0 or tf is not finite;
 *  - non_finite_state: y0 has a NaN or infinite entry;
 *  - invalid_tolerance: rtol or atol is negative, or both are zero;
 *  - invalid_option: hmax or h0 is negative, max_steps is zero, or the tableau has no embedded pair;
 *  - max_steps_reached: more than opt.max_steps steps were needed;
 *  - step_underflow: the step size fell below the rounding floor of t.
 */
template <std::size_t S, class F>
[[nodiscard]] std::expected<Solution, Error>
integrate(const Tableau<S>& tab, F&& f, double t0, double tf,
          std::span<const double> y0, const Options& opt = {}) {
    if (auto ok = detail::validate_input(y0, t0, tf); !ok) {
        return std::unexpected(ok.error());
    }
    if (opt.rtol < 0.0 || opt.atol < 0.0 || (opt.rtol == 0.0 && opt.atol == 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.h0 < 0.0 || opt.hmax < 0.0 || opt.max_steps == 0) {
        return std::unexpected(Error::invalid_option);
    }
    if (tab.embedded_order == 0) {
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

    // Rounding floor: a step below this cannot move t in floating point.
    const double floor_mag = 16.0 * std::numeric_limits<double>::epsilon() *
                             std::max({std::abs(t0), std::abs(tf), span});
    // Order of the error controller exponent: uses the lower of the two orders.
    const double q = static_cast<double>(std::min(tab.order, tab.embedded_order));

    std::vector<double> k(S * n), ynew(n), err(n), ytmp(n);
    std::vector<double> y(y0.begin(), y0.end());
    double t = t0;
    // FSAL: when the tableau is first-same-as-last and the previous step was
    // accepted, stage S-1 already holds f(t, y) and is reused as stage 0.
    // Stage S-1 is the derivative at the accepted point; a rejected step
    // leaves y unchanged, so its stage 0 stays valid for the retry.
    // The first stage 0 is evaluated here, once, which is what the first attempt
    // would have done anyway; its value is also the derivative at t0.
    const bool store_dydt = tab.fsal && tab.c[S - 1] == 1.0;
    bool have_k0 = false;
    if (tab.fsal) {
        f(t0, std::span<const double>(y), std::span<double>(k.data(), n));
        ++sol.stats.evaluations;
        have_k0 = true;
        if (store_dydt) {
            sol.dydt.assign(k.begin(), k.begin() + static_cast<std::ptrdiff_t>(n));
        }
    }

    while (dir * (tf - t) > 0.0) {
        if (sol.stats.accepted >= opt.max_steps) {
            return std::unexpected(Error::max_steps_reached);
        }
        const double remaining = std::abs(tf - t);
        const bool last = h_mag >= remaining;
        const double step_mag = last ? remaining : h_mag;
        const double h = dir * step_mag;

        const std::size_t first_stage = (tab.fsal && have_k0) ? 1 : 0;
        detail::rk_step(tab, f, t, h, y, ynew, err, k, ytmp, first_stage);
        sol.stats.evaluations += S - first_stage;

        const double e = detail::scaled_error_norm(err, y, ynew, opt.rtol, opt.atol);
        double factor;
        if (e <= 1.0) {
            // Accept: the final step lands exactly on tf to avoid drift.
            t = last ? tf : t + h;
            y.swap(ynew);
            sol.t.push_back(t);
            sol.y.insert(sol.y.end(), y.begin(), y.end());
            ++sol.stats.accepted;
            if (tab.fsal) {
                // The last stage is f at the new point: keep it for dense output, then move
                // it into slot 0 for the next step.
                const auto last = k.begin() + static_cast<std::ptrdiff_t>((S - 1) * n);
                if (store_dydt) {
                    sol.dydt.insert(sol.dydt.end(), last, last + static_cast<std::ptrdiff_t>(n));
                }
                std::copy_n(last, n, k.begin());
                have_k0 = true;
            }
            factor = e == 0.0 ? 5.0 : std::clamp(0.9 * std::pow(e, -1.0 / (q + 1.0)), 0.2, 5.0);
        } else {
            ++sol.stats.rejected;
            factor = std::clamp(0.9 * std::pow(e, -1.0 / (q + 1.0)), 0.2, 1.0);
        }

        h_mag = std::min(step_mag * factor, hmax_eff);
        if (h_mag < floor_mag) {
            // Reached only when rejections keep shrinking the step; a successful
            // step never gets here, because its factor is at least 0.2 of step_mag.
            return std::unexpected(Error::step_underflow);
        }
    }
    return sol;
}

/**
 * @brief Adaptive integration with the Dormand-Prince 5(4) pair.
 *
 * Convenience overload for the most common case; see the general template.
 */
template <class F>
[[nodiscard]] std::expected<Solution, Error>
integrate(F&& f, double t0, double tf, std::span<const double> y0, const Options& opt = {}) {
    return integrate(dormand_prince_5_4, std::forward<F>(f), t0, tf, y0, opt);
}

/**
 * @brief Fixed-step integration with n_steps equal steps from t0 to tf.
 *
 * No error control: the result is exact in time only as far as the tableau
 * order allows. Used by the order-of-convergence tests.
 *
 * @return The n_steps + 1 points, or an Error: dimension_mismatch, invalid_interval,
 *         non_finite_state, or invalid_option when n_steps is zero.
 */
template <std::size_t S, class F>
[[nodiscard]] std::expected<Solution, Error>
integrate_fixed(const Tableau<S>& tab, F&& f, double t0, double tf,
                std::span<const double> y0, std::size_t n_steps) {
    if (auto ok = detail::validate_input(y0, t0, tf); !ok) {
        return std::unexpected(ok.error());
    }
    if (n_steps == 0) {
        return std::unexpected(Error::invalid_option);
    }
    const std::size_t n = y0.size();
    Solution sol;
    sol.dimension = n;
    sol.t.reserve(n_steps + 1);
    sol.y.reserve((n_steps + 1) * n);
    sol.t.push_back(t0);
    sol.y.insert(sol.y.end(), y0.begin(), y0.end());

    const double h = (tf - t0) / static_cast<double>(n_steps);
    std::vector<double> k(S * n), ynew(n), err(n), ytmp(n);
    std::vector<double> y(y0.begin(), y0.end());
    for (std::size_t step = 0; step < n_steps; ++step) {
        const double t = t0 + static_cast<double>(step) * h;
        detail::rk_step(tab, f, t, h, y, ynew, err, k, ytmp);
        sol.stats.evaluations += S;
        y.swap(ynew);
        sol.t.push_back(step + 1 == n_steps ? tf : t + h);
        sol.y.insert(sol.y.end(), y.begin(), y.end());
        ++sol.stats.accepted;
    }
    return sol;
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_EXPLICIT_RK_HPP
