/**
 * @file tanh_sinh.hpp
 * @brief Tanh-sinh (double exponential) quadrature on a finite interval.
 *
 * The change of variable x = tanh(pi/2 sinh t) maps the real line onto (-1, 1)
 * and makes the transformed integrand decay doubly exponentially at both ends.
 * An integrable endpoint singularity therefore costs little: the trapezoidal
 * rule on the transformed variable converges quickly even when f is infinite
 * at an endpoint (for example 1/sqrt(x) on [0, 1]).
 *
 * The rule works on levels: level k uses step h = 2^-k in t. Level k adds the
 * new midpoints to the nodes of level k-1, so no evaluation is repeated. The
 * error estimate is the change between consecutive levels.
 *
 * Endpoint distances are computed without cancellation: near x = a the point
 * is a + (b-a)/(1 + exp(-2u)), and near x = b it is b - (b-a)/(1 + exp(2u)),
 * where u = pi/2 sinh t.
 */
#ifndef NUMINA_QUADRATURE_TANH_SINH_HPP
#define NUMINA_QUADRATURE_TANH_SINH_HPP

#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <numbers>
#include <type_traits>
#include <utility>
#include <algorithm>
#include <vector>

#include "numina/error.hpp"

namespace numina::quadrature {

/**
 * @brief Tolerances and level limit for tanh-sinh integration.
 *
 * Convergence means the change between two consecutive levels is at most
 * max(abs_tol, rel_tol * |value|).
 */
struct TanhSinhOptions {
    /// Absolute error tolerance, must be >= 0.
    double abs_tol = 1e-10;
    /// Relative error tolerance, must be >= 0.
    double rel_tol = 1e-10;
    /// Largest level, must be >= 1. Level k costs about 7 * 2^k evaluations.
    std::size_t max_level = 10;
};

/**
 * @brief Result of a successful tanh-sinh integration.
 */
struct TanhSinhResult {
    /// Approximation of the integral.
    double value;
    /// Change between the last two levels, an estimate of the absolute error.
    double error;
    /// Number of integrand evaluations.
    std::size_t evaluations;
    /// Level reached (the step is 2^-level).
    std::size_t level;
};

namespace detail {

/// Half-width of the u-range that is kept (u = pi/2 sinh t). Beyond it the
/// nodes lie within exp(-2 * kTsCutoff) of an endpoint, about 1e-261 here, which
/// is still representable. A large cutoff matters for slow power singularities
/// such as x^(-0.9): their tail decays like exp(-0.2 u).
inline constexpr double kTsCutoff = 300.0;

/**
 * @brief Transformed abscissa and weight for one value of t.
 *
 * With u = pi/2 sinh t, the node is xi = tanh(u) on (-1, 1), and the weight
 * with respect to xi is (pi/2) cosh t / cosh^2 u.
 *
 * @param t Transformed variable.
 * @param frac_left (1 + xi) / 2, accurate for xi near -1.
 * @param frac_right (1 - xi) / 2, accurate for xi near +1.
 * @param weight Weight with respect to xi.
 */
inline void ts_node(double t, double& frac_left, double& frac_right, double& weight) {
    const double u = 0.5 * std::numbers::pi * std::sinh(t);
    frac_left = 1.0 / (1.0 + std::exp(-2.0 * u));
    frac_right = 1.0 / (1.0 + std::exp(2.0 * u));
    const double cu = std::cosh(u);
    weight = 0.5 * std::numbers::pi * std::cosh(t) / (cu * cu);
}

/// Outcome of summing one set of nodes.
struct TsSum {
    /// Raw sum of w * f over the nodes, without the step factor.
    double sum;
    /// Evaluations performed.
    std::size_t evaluations;
    /// A non-finite value at an interior node: the integrand is not usable.
    bool bad;
    /// A node rounded onto an endpoint where f is not finite: the mass there
    /// is below floating-point resolution and cannot be counted.
    bool unresolved;
};

/**
 * @brief Sums the integrand over one set of t-values, with the weights of ts_node.
 *
 * If the abscissa rounds onto an endpoint, f is still evaluated there. A finite
 * value is used. A non-finite value is an unresolved endpoint contribution: it
 * is skipped and flagged, so the caller can refuse to report convergence.
 */
template <typename F>
[[nodiscard]] TsSum ts_sum(F& f, double a, double b, const std::vector<double>& ts) {
    const double len = b - a;
    TsSum out{0.0, 0, false, false};
    for (const double t : ts) {
        double fl = 0.0;
        double fr = 0.0;
        double w = 0.0;
        ts_node(t, fl, fr, w);
        if (w == 0.0) {
            continue;
        }
        const double x = (t < 0.0) ? a + len * fl : b - len * fr;
        const double fx = static_cast<double>(f(x));
        ++out.evaluations;
        if (std::isfinite(fx)) {
            out.sum += w * fx;
        } else if (x == a || x == b) {
            out.unresolved = true;
        } else {
            out.bad = true;
            return out;
        }
    }
    return out;
}

} // namespace detail

/**
 * @brief Integrates f over the finite interval [a, b] by tanh-sinh quadrature.
 *
 * If a > b the integral is computed over [b, a] and its sign is flipped. If
 * a == b the result is zero with no evaluations.
 *
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand. It may be infinite at an endpoint if the integral exists.
 * @param a Lower endpoint, finite.
 * @param b Upper endpoint, finite.
 * @param opt Tolerances and level limit.
 * @return The result, or one of:
 *         - Error::invalid_interval if a or b is not finite;
 *         - Error::invalid_tolerance if a tolerance is negative or NaN, or both are zero;
 *         - Error::invalid_option if max_level is zero;
 *         - Error::non_finite_integrand if f returned NaN or infinity at an interior node;
 *         - Error::subdivision_underflow if the endpoint is singular and its mass is
 *           below floating-point resolution (for example 1/sqrt(1 - x) at x = 1):
 *           the tolerance cannot be certified;
 *         - Error::max_subdivisions_reached if the tolerance was not met by max_level.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<TanhSinhResult, Error> tanh_sinh(F&& f, double a, double b,
                                                             TanhSinhOptions opt = {}) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    // Written so that NaN fails every comparison and is rejected.
    if (!(opt.abs_tol >= 0.0) || !(opt.rel_tol >= 0.0) ||
        !(std::max(opt.abs_tol, opt.rel_tol) > 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.max_level == 0) {
        return std::unexpected(Error::invalid_option);
    }
    if (a == b) {
        return TanhSinhResult{0.0, 0.0, 0, 0};
    }

    double sign = 1.0;
    if (a > b) {
        std::swap(a, b);
        sign = -1.0;
    }

    auto g = [&f](double x) { return static_cast<double>(f(x)); };

    // Level 0: step 1 on the integers with |u| <= kTsCutoff.
    const double t_max = std::asinh(detail::kTsCutoff / (0.5 * std::numbers::pi));
    std::vector<double> ts;
    for (int j = -static_cast<int>(t_max); j <= static_cast<int>(t_max); ++j) {
        ts.push_back(static_cast<double>(j));
    }
    auto first = detail::ts_sum(g, a, b, ts);
    if (first.bad) {
        return std::unexpected(Error::non_finite_integrand);
    }
    std::size_t evaluations = first.evaluations;
    bool unresolved = first.unresolved;
    double raw = first.sum;

    double step = 1.0;
    double previous = step * raw * 0.5 * (b - a);
    double value = previous;

    for (std::size_t level = 1; level <= opt.max_level; ++level) {
        // New nodes at level k are the odd multiples of step/2 inside the range.
        const double half = 0.5 * step;
        std::vector<double> fresh;
        const int k_max = static_cast<int>(t_max / half);
        for (int m = -k_max; m <= k_max; ++m) {
            if (m % 2 != 0) {
                fresh.push_back(m * half);
            }
        }
        auto part = detail::ts_sum(g, a, b, fresh);
        if (part.bad) {
            return std::unexpected(Error::non_finite_integrand);
        }
        evaluations += part.evaluations;
        unresolved = unresolved || part.unresolved;
        raw += part.sum;
        step = half;
        value = step * raw * 0.5 * (b - a);
        const double error = std::abs(value - previous);
        const double tol = std::max(opt.abs_tol, opt.rel_tol * std::abs(value));
        if (level >= 2 && error <= tol) {
            if (unresolved) {
                // The estimate is blind to mass below floating-point resolution
                // at an endpoint, so convergence cannot be reported.
                return std::unexpected(Error::subdivision_underflow);
            }
            return TanhSinhResult{sign * value, error, evaluations, level};
        }
        previous = value;
    }
    return std::unexpected(Error::max_subdivisions_reached);
}

} // namespace numina::quadrature

#endif // NUMINA_QUADRATURE_TANH_SINH_HPP
