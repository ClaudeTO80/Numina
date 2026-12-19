/**
 * @file adaptive.hpp
 * @brief Globally adaptive 1D quadrature, on finite and infinite intervals.
 *
 * Bisects the subinterval with the largest error estimate until the sum of
 * the estimates meets max(abs_tol, rel_tol * |I|) or the subdivision limit is
 * reached. Each subinterval uses the 7-15 Gauss-Kronrod pair.
 *
 * Infinite intervals are mapped onto a finite one by a change of variable,
 * then integrated by the same driver:
 *  - [a, inf):    x = a + t / (1 - t),                 t in [0, 1)
 *  - (-inf, b]:   x = b - t / (1 - t),                 t in [0, 1)
 *  - (-inf, inf): x = t / (1 - t^2),                   t in (-1, 1)
 * The Gauss-Kronrod nodes lie strictly inside the interval, so the
 * transformations are never evaluated at t = 0 denominators.
 */
#ifndef NUMINA_QUADRATURE_ADAPTIVE_HPP
#define NUMINA_QUADRATURE_ADAPTIVE_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/quadrature/gauss_kronrod.hpp"
#include "numina/quadrature/tanh_sinh.hpp"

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
 * @brief Which implementation computed a result.
 */
enum class Backend : std::uint8_t {
    /// Numina's own adaptive driver (header-only, always available).
    native,
    /// QUADPACK (Fortran, Jacob Williams' modernisation), linked with NUMINA_QUADPACK.
    quadpack,
};

/**
 * @brief Result of a successful adaptive integration.
 */
struct Result {
    /// Approximation of the integral.
    double value;
    /// Estimate of the absolute error. For the native driver it is the sum of
    /// the subinterval estimates; it is not a guaranteed bound (see README).
    double error;
    /// Number of integrand evaluations.
    std::size_t evaluations;
    /// Number of subintervals in the final partition.
    std::size_t subintervals;
    /// Implementation that produced the value.
    Backend backend = Backend::native;
};

namespace detail {

/**
 * @brief Adaptive driver on a finite interval, with no endpoint checks.
 *
 * Callers check that the endpoints are finite. The integrand g is the
 * function actually integrated, which may already contain a change of
 * variable.
 *
 * @tparam G Callable taking a double and returning a double-convertible value.
 * @param g Integrand on [a, b].
 * @param a Lower endpoint, finite.
 * @param b Upper endpoint, finite.
 * @param opt Tolerances and subdivision limit.
 * @return The result, or an Error as documented in integrate().
 */
template <typename G>
[[nodiscard]] std::expected<Result, Error> adaptive_finite(G& g, double a, double b,
                                                           const Options& opt,
                                                           std::size_t& calls) {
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

    // Evaluates one subinterval; fails if the integrand is not finite there.
    const auto evaluate = [&g](double lo, double hi)
        -> std::expected<Subinterval, Error> {
        const auto est = gauss_kronrod_15(g, lo, hi);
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
        // In floating point the interval has no interior point left: refining
        // further would evaluate the same nodes forever and report a zero
        // error. Stop instead, so an unmet tolerance is never reported as met.
        if (!(mid > worst.lo && mid < worst.hi)) {
            return std::unexpected(Error::subdivision_underflow);
        }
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

    // A subdivided partition is cross-checked with tanh-sinh. A Gauss-Kronrod
    // error estimate is not a bound near an endpoint singularity: it can fall
    // below the tolerance while the true error is several times larger
    // (x^-0.9 on [0, 1], tolerance 1e-8: estimate 9.7e-8, true error 4.8e-7).
    // A disagreement is reported as an error, never as a converged value. If
    // tanh-sinh does not converge, the result is returned unverified; that case
    // is documented on integrate(). A single interval is not checked, so smooth
    // integrands keep their evaluation count.
    if (heap.size() > 1) {
        TanhSinhOptions check_opt;
        check_opt.abs_tol = opt.abs_tol;
        check_opt.rel_tol = opt.rel_tol;
        check_opt.max_level = 10;
        const auto check = tanh_sinh(g, a, b, check_opt);
        if (check) {
            const double tol = std::max(opt.abs_tol, opt.rel_tol * std::abs(value));
            if (!(std::abs(value - check->value) <= tol)) {
                return std::unexpected(Error::ill_behaved_integrand);
            }
        }
    }

    return Result{sign * value, error, calls, heap.size()};
}

} // namespace detail

namespace native {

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
 *         - Error::max_subdivisions_reached if the tolerance was not met in time;
 *         - Error::subdivision_underflow if an interval cannot be bisected further;
 *         - Error::ill_behaved_integrand if a subdivided result disagrees with
 *           tanh-sinh beyond the tolerance (typically an endpoint singularity
 *           that the Gauss-Kronrod estimate cannot certify). Use tanh_sinh().
 *
 * A subdivided result is accepted only when tanh-sinh agrees with it. If
 * tanh-sinh does not converge on the same integrand, the result is returned
 * without this check.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate(F&& f, double a, double b,
                                                     Options opt = {}) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    std::size_t calls = 0;
    auto g = [&f, &calls](double x) {
        ++calls;
        return static_cast<double>(f(x));
    };
    return detail::adaptive_finite(g, a, b, opt, calls);
}

/**
 * @brief Integrates f over the half-line [a, +inf).
 *
 * Uses x = a + t / (1 - t), t in [0, 1). The integrand must decay for the
 * integral to exist; the change of variable does not check that. The value
 * at t = 1 (the point at infinity) is taken as zero, which only matters if the
 * adaptive driver reaches t = 1 exactly, for example on an oscillating tail.
 *
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand.
 * @param a Finite lower endpoint.
 * @param opt Tolerances and subdivision limit.
 * @return As integrate(), with Error::invalid_interval if a is not finite.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_to_infinity(F&& f, double a,
                                                                 Options opt = {}) {
    if (!std::isfinite(a)) {
        return std::unexpected(Error::invalid_interval);
    }
    std::size_t calls = 0;
    auto g = [&f, a, &calls](double t) {
        const double omt = 1.0 - t;
        // t == 1 is the point at infinity: the integrand is taken to vanish
        // there, so the transformed value is zero instead of 0/0 or inf.
        if (omt <= 0.0) {
            return 0.0;
        }
        const double x = a + t / omt;
        ++calls;
        return static_cast<double>(f(x)) / (omt * omt);
    };
    return detail::adaptive_finite(g, 0.0, 1.0, opt, calls);
}

/**
 * @brief Integrates f over the half-line (-inf, b].
 *
 * Uses x = b - t / (1 - t), t in [0, 1).
 *
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand.
 * @param b Finite upper endpoint.
 * @param opt Tolerances and subdivision limit.
 * @return As integrate(), with Error::invalid_interval if b is not finite.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_from_infinity(F&& f, double b,
                                                                   Options opt = {}) {
    if (!std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    std::size_t calls = 0;
    auto g = [&f, b, &calls](double t) {
        const double omt = 1.0 - t;
        if (omt <= 0.0) {
            return 0.0;  // point at infinity, see integrate_to_infinity()
        }
        const double x = b - t / omt;
        ++calls;
        return static_cast<double>(f(x)) / (omt * omt);
    };
    return detail::adaptive_finite(g, 0.0, 1.0, opt, calls);
}

/**
 * @brief Integrates f over the whole real line (-inf, +inf).
 *
 * Uses x = t / (1 - t^2), t in (-1, 1). The denominator is written as
 * (1 - t)(1 + t) so that it keeps its accuracy near t = +-1.
 *
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand. It must decay for the integral to exist.
 * @param opt Tolerances and subdivision limit.
 * @return As integrate().
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_whole_line(F&& f, Options opt = {}) {
    std::size_t calls = 0;
    auto g = [&f, &calls](double t) {
        const double d = (1.0 - t) * (1.0 + t);
        if (d <= 0.0) {
            return 0.0;  // point at infinity, see integrate_to_infinity()
        }
        const double x = t / d;
        const double jac = (1.0 + t * t) / (d * d);
        ++calls;
        return static_cast<double>(f(x)) * jac;
    };
    return detail::adaptive_finite(g, -1.0, 1.0, opt, calls);
}

} // namespace native

} // namespace numina::quadrature

#endif // NUMINA_QUADRATURE_ADAPTIVE_HPP
