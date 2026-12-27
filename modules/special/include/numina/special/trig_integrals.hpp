/**
 * @file trig_integrals.hpp
 * @brief Sine and cosine integrals Si, Ci, and their hyperbolic counterparts Shi, Chi.
 *
 * Definitions:
 *   Si(x)  = integral_0^x sin(t) / t dt,        Shi(x) = integral_0^x sinh(t) / t dt,
 *   Ci(x)  = -integral_x^inf cos(t) / t dt,     Chi(x) = gamma + ln x + integral_0^x (cosh t - 1) / t dt.
 *
 * Methods: Maclaurin series of the entire parts. For Si and Shi the series is
 * accumulated in long double. Ci and Chi are defined here for x > 0.
 *
 * Domain of this implementation: |x| <= 20 for Si and Ci. The measured relative
 * error against mpmath is about 1e-13 for Si and 4e-12 for Ci at x = 20. Shi and Chi
 * have positive terms, so they are accurate for any x whose result fits in
 * a double. Asymptotic expansions for large Si and Ci are not implemented yet.
 */
#ifndef NUMINA_SPECIAL_TRIG_INTEGRALS_HPP
#define NUMINA_SPECIAL_TRIG_INTEGRALS_HPP

#include <cmath>

#include "numina/special/error.hpp"
#include "numina/special/exponential_integrals.hpp"

namespace numina::special {

/**
 * @brief Sine integral Si(x), for |x| <= 20.
 * @param x Real argument.
 * @return Si(x), an odd function, or SpecialError::domain outside |x| <= 20.
 */
[[nodiscard]] inline Result<double> si(double x) {
    if (!(std::fabs(x) <= 20.0)) {
        return std::unexpected(SpecialError::domain);
    }
    using L = long double;
    const L x2 = static_cast<L>(x) * static_cast<L>(x);
    // u_k = x^(2k+1) / (2k+1)!, term_k = (-1)^k u_k / (2k+1).
    L u = static_cast<L>(x);
    L sum = u;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        u *= -x2 / ((2.0L * k + 2.0L) * (2.0L * k + 3.0L));
        const L term = u / (2.0L * k + 3.0L);
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum)) {
            return static_cast<double>(sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Cosine integral Ci(x), for 0 < x <= 20.
 * @param x Positive argument.
 * @return Ci(x), or SpecialError::domain outside 0 < x <= 20.
 */
[[nodiscard]] inline Result<double> ci(double x) {
    if (!(x > 0.0) || !(x <= 20.0)) {
        return std::unexpected(SpecialError::domain);
    }
    using L = long double;
    const L x2 = static_cast<L>(x) * static_cast<L>(x);
    // v_k = x^(2k) / (2k)!, term_k = (-1)^k v_k / (2k) for k >= 1.
    L v = 1.0L;
    L sum = 0.0L;
    for (int k = 1; k < detail::kMaxIter; ++k) {
        v *= x2 / ((2.0L * k - 1.0L) * (2.0L * k));
        const L term = ((k % 2) != 0 ? -v : v) / (2.0L * k);
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum)) {
            return static_cast<double>(detail::kEulerGamma + std::log(static_cast<L>(x)) + sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Hyperbolic sine integral Shi(x).
 * @param x Real argument, |x| such that the result is finite (about 700).
 * @return Shi(x), an odd function.
 */
[[nodiscard]] inline Result<double> shi(double x) {
    if (!std::isfinite(x)) {
        return std::unexpected(SpecialError::domain);
    }
    const double x2 = x * x;
    double u = x;
    double sum = x;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        u *= x2 / ((2.0 * k + 2.0) * (2.0 * k + 3.0));
        const double term = u / (2.0 * k + 3.0);
        sum += term;
        if (std::fabs(term) <= detail::kEps * std::fabs(sum)) {
            if (!std::isfinite(sum)) {
                return std::unexpected(SpecialError::overflow);
            }
            return sum;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Hyperbolic cosine integral Chi(x), for x > 0.
 * @param x Positive argument whose result fits in a double (about 700).
 * @return Chi(x) = gamma + ln x + sum_{k>=1} x^(2k) / (2k (2k)!).
 */
[[nodiscard]] inline Result<double> chi(double x) {
    if (!(x > 0.0) || std::isinf(x)) {
        return std::unexpected(SpecialError::domain);
    }
    const double x2 = x * x;
    double v = 1.0;
    double sum = 0.0;
    for (int k = 1; k < detail::kMaxIter; ++k) {
        v *= x2 / ((2.0 * k - 1.0) * (2.0 * k));
        const double term = v / (2.0 * k);
        sum += term;
        if (term <= detail::kEps * sum) {
            const double value = detail::kEulerGamma + std::log(x) + sum;
            if (!std::isfinite(value)) {
                return std::unexpected(SpecialError::overflow);
            }
            return value;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_TRIG_INTEGRALS_HPP
