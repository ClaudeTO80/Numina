/**
 * @file adaptive.hpp
 * @brief Globally adaptive 1D quadrature on a finite interval.
 *
 * Bisects the subinterval with the largest error estimate until the sum of
 * the estimates meets max(abs_tol, rel_tol * |I|) or the subdivision limit is
 * reached. Each subinterval uses the 7-15 Gauss-Kronrod pair.
 */
#ifndef NUMINA_QUADRATURE_ADAPTIVE_HPP
#define NUMINA_QUADRATURE_ADAPTIVE_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/quadrature/gauss_kronrod.hpp"

namespace numina::quadrature {

/**
 * @brief Tolerances and limits for adaptive integration.
 *
 * Convergence means the sum of the subinterval error estimates is at most
 * max(abs_tol, rel_tol * |value|). At least one of the two tolerances must be
 * strictly positive.
 */
struct Options {
    /// Absolute error tolerance, must be >= 0.
    double abs_tol = 1e-10;
    /// Relative error tolerance, must be >= 0.
    double rel_tol = 1e-10;
    /// Largest number of subintervals, must be >= 1.
    std::size_t max_subdivisions = 200;
};

/**
 * @brief Result of a successful adaptive integration.
 */
struct Result {
    /// Approximation of the integral.
    double value;
    /// Sum of the subinterval error estimates. Always <= the tolerance used.
    double error;
    /// Number of integrand evaluations.
    std::size_t evaluations;
    /// Number of subintervals in the final partition.
    std::size_t subintervals;
};

/**
 * @brief Integrates f over the finite interval [a, b].
 *
 * If a > b the integral is computed over [b, a] and its sign is flipped. If
 * a == b the result is zero with no evaluations.
 *
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand. It must be callable repeatedly and must not retain state
 *          that changes the result between calls.
 * @param a Lower endpoint, finite.
 * @param b Upper endpoint, finite.
 * @param opt Tolerances and subdivision limit.
 * @return The result, or one of:
 *         - Error::invalid_interval if a or b is not finite;
 *         - Error::invalid_tolerance if a tolerance is negative or NaN, or both are zero;
 *         - Error::invalid_option if max_subdivisions is zero;
 *         - Error::non_finite_integrand if f returned NaN or infinity;
 *         - Error::max_subdivisions_reached if the tolerance was not met in time.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate(F&& f, double a, double b,
                                                     Options opt = {}) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    // Written so that NaN fails every comparison and is rejected.
    if (!(opt.abs_tol >= 0.0) || !(opt.rel_tol >= 0.0) ||
        !(std::max(opt.abs_tol, opt.rel_tol) > 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.max_subdivisions == 0) {
        return std::unexpected(Error::invalid_option);
    }
    if (a == b) {
        return Result{0.0, 0.0, 0, 0};
    }

    double sign = 1.0;
    if (a > b) {
        std::swap(a, b);
        sign = -1.0;
    }

    struct Subinterval {
        double lo;
        double hi;
        double value;
        double error;
    };
    // Max-heap on the error estimate: the worst subinterval is at the front.
    const auto by_error = [](const Subinterval& x, const Subinterval& y) {
        return x.error < y.error;
    };

    std::size_t evaluations = 0;
    // Evaluates one subinterval; fails if the integrand is not finite there.
    const auto evaluate = [&f, &evaluations](double lo, double hi)
        -> std::expected<Subinterval, Error> {
        const auto est = detail::gauss_kronrod_15(f, lo, hi);
        evaluations += 15;
        if (!std::isfinite(est.value) || !std::isfinite(est.error)) {
            return std::unexpected(Error::non_finite_integrand);
        }
        return Subinterval{lo, hi, est.value, est.error};
    };

    std::vector<Subinterval> heap;
    heap.reserve(opt.max_subdivisions + 1);

    auto first = evaluate(a, b);
    if (!first) {
        return std::unexpected(first.error());
    }
    heap.push_back(*first);

    double total_value = first->value;
    double total_error = first->error;

    while (true) {
        const double tol = std::max(opt.abs_tol, opt.rel_tol * std::abs(total_value));
        if (total_error <= tol) {
            break;
        }
        if (heap.size() >= opt.max_subdivisions) {
            return std::unexpected(Error::max_subdivisions_reached);
        }

        std::pop_heap(heap.begin(), heap.end(), by_error);
        const Subinterval worst = heap.back();
        heap.pop_back();

        const double mid = 0.5 * (worst.lo + worst.hi);
        auto left = evaluate(worst.lo, mid);
        if (!left) {
            return std::unexpected(left.error());
        }
        auto right = evaluate(mid, worst.hi);
        if (!right) {
            return std::unexpected(right.error());
        }

        total_value += left->value + right->value - worst.value;
        total_error += left->error + right->error - worst.error;

        heap.push_back(*left);
        std::push_heap(heap.begin(), heap.end(), by_error);
        heap.push_back(*right);
        std::push_heap(heap.begin(), heap.end(), by_error);
    }

    // Re-sum over the final partition: the running totals accumulate rounding
    // error over many bisections.
    double value = 0.0;
    double error = 0.0;
    for (const auto& s : heap) {
        value += s.value;
        error += s.error;
    }
    return Result{sign * value, error, evaluations, heap.size()};
}

} // namespace numina::quadrature

#endif // NUMINA_QUADRATURE_ADAPTIVE_HPP
