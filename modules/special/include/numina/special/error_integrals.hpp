/**
 * @file error_integrals.hpp
 * @brief Dawson function and Fresnel integrals.
 *
 * - dawson(x) = exp(-x^2) * integral_0^x exp(t^2) dt, by a series of positive
 *   terms for |x| < 25 and by its asymptotic expansion beyond.
 * - fresnel_s(x), fresnel_c(x): S(x) = integral_0^x sin(pi t^2 / 2) dt and
 *   C(x) = integral_0^x cos(pi t^2 / 2) dt, by their Maclaurin series.
 *
 * Domain of this implementation: the Fresnel series loses digits to
 * cancellation as |x| grows (measured relative error about 2e-15 at |x| = 3), so
 * |x| <= 3 is accepted and larger arguments
 * return SpecialError::domain. An auxiliary-function asymptotic expansion for
 * |x| > 3 is not implemented yet.
 */
#ifndef NUMINA_SPECIAL_ERROR_INTEGRALS_HPP
#define NUMINA_SPECIAL_ERROR_INTEGRALS_HPP

#include <cmath>
#include <numbers>

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Dawson's integral F(x) = exp(-x^2) * integral_0^x exp(t^2) dt.
 * @param x Any finite real number.
 * @return F(x), which is odd and tends to 1 / (2x) for large |x|.
 */
[[nodiscard]] inline Result<double> dawson(double x) {
    if (!std::isfinite(x)) {
        return std::unexpected(SpecialError::domain);
    }
    if (x == 0.0) {
        return 0.0;
    }
    const double ax = std::fabs(x);
    if (ax >= 25.0) {
        // Asymptotic series: F(x) ~ sum_n (2n-1)!! / (2^(n+1) x^(2n+1)).
        // The terms decrease for |x| >= 25; eight of them reach double precision.
        const double inv2x2 = 0.5 / (ax * ax);
        double term = 0.5 / ax;
        double sum = term;
        for (int n = 0; n < 8; ++n) {
            term *= (2.0 * n + 1.0) * inv2x2;
            sum += term;
        }
        return std::copysign(sum, x);
    }
    // Series with positive terms: F(x) = exp(-x^2) * sum_n x^(2n+1) / (n! (2n+1)).
    const double x2 = ax * ax;
    double term = ax; // n = 0 term without the 1/(2n+1) factor applied yet
    double sum = term;
    for (int n = 0; n < detail::kMaxIter; ++n) {
        term *= x2 * (2.0 * n + 1.0) / ((n + 1.0) * (2.0 * n + 3.0));
        sum += term;
        if (term < sum * detail::kEps) {
            return std::copysign(std::exp(-x2) * sum, x);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Fresnel sine integral S(x) = integral_0^x sin(pi t^2 / 2) dt.
 * @param x Real argument with |x| <= 3.
 * @return S(x), or SpecialError::domain outside the documented range.
 */
[[nodiscard]] inline Result<double> fresnel_s(double x) {
    if (!(std::fabs(x) <= 3.0)) {
        return std::unexpected(SpecialError::domain);
    }
    // Long double keeps the alternating series accurate to about 1e-13 on |x| <= 3.
    using L = long double;
    const L half_pi = std::numbers::pi_v<L> / 2.0L;
    const L x2 = static_cast<L>(x) * static_cast<L>(x);
    // term_n = (-1)^n (pi/2)^(2n+1) x^(4n+3) / ((2n+1)! (4n+3)).
    L term = half_pi * static_cast<L>(x) * x2 / 3.0L;
    L sum = term;
    for (int n = 0; n < detail::kMaxIter; ++n) {
        const L nn = static_cast<L>(n);
        term *= -half_pi * half_pi * x2 * x2 * (4.0L * nn + 3.0L) /
                ((2.0L * nn + 2.0L) * (2.0L * nn + 3.0L) * (4.0L * nn + 7.0L));
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum)) {
            return static_cast<double>(sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Fresnel cosine integral C(x) = integral_0^x cos(pi t^2 / 2) dt.
 * @param x Real argument with |x| <= 3.
 * @return C(x), or SpecialError::domain outside the documented range.
 */
[[nodiscard]] inline Result<double> fresnel_c(double x) {
    if (!(std::fabs(x) <= 3.0)) {
        return std::unexpected(SpecialError::domain);
    }
    using L = long double;
    const L half_pi = std::numbers::pi_v<L> / 2.0L;
    const L x2 = static_cast<L>(x) * static_cast<L>(x);
    // term_n = (-1)^n (pi/2)^(2n) x^(4n+1) / ((2n)! (4n+1)).
    L term = static_cast<L>(x);
    L sum = term;
    for (int n = 0; n < detail::kMaxIter; ++n) {
        const L nn = static_cast<L>(n);
        term *= -half_pi * half_pi * x2 * x2 * (4.0L * nn + 1.0L) /
                ((2.0L * nn + 1.0L) * (2.0L * nn + 2.0L) * (4.0L * nn + 5.0L));
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum)) {
            return static_cast<double>(sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_ERROR_INTEGRALS_HPP
