/**
 * @file hypergeometric.hpp
 * @brief Confluent (Kummer) and Gauss hypergeometric series.
 *
 * - hyp1f1(a, b, z) = sum_k (a)_k / (b)_k z^k / k!, for any real z.
 * - hyp2f1(a, b, c, z) = sum_k (a)_k (b)_k / (c)_k z^k / k!, for |z| < 1.
 *
 * Both are evaluated by direct summation of the series, with a budget of
 * detail::kMaxIter terms. For 1F1 with large negative z, or 2F1 with |z| close
 * to 1, the series converges slowly or cancels, and the result may be less
 * accurate or may return SpecialError::not_converged.
 */
#ifndef NUMINA_SPECIAL_HYPERGEOMETRIC_HPP
#define NUMINA_SPECIAL_HYPERGEOMETRIC_HPP

#include <cmath>

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Confluent hypergeometric function of the first kind M(a, b, z) = 1F1(a; b; z).
 * @param a Real numerator parameter.
 * @param b Real denominator parameter, not a non-positive integer.
 * @param z Real argument.
 * @return 1F1(a; b; z), or SpecialError::domain when b is a pole.
 */
[[nodiscard]] inline Result<double> hyp1f1(double a, double b, double z) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(z)) {
        return std::unexpected(SpecialError::domain);
    }
    if (b <= 0.0 && std::floor(b) == b) {
        return std::unexpected(SpecialError::domain);
    }
    double term = 1.0;
    double sum = 1.0;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        term *= (a + k) * z / ((b + k) * (k + 1.0));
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
 * @brief Gauss hypergeometric function 2F1(a, b; c; z) for |z| < 1.
 * @param a First numerator parameter.
 * @param b Second numerator parameter.
 * @param c Denominator parameter, not a non-positive integer.
 * @param z Real argument with |z| < 1.
 * @return 2F1(a, b; c; z), or SpecialError::domain outside the documented domain.
 */
[[nodiscard]] inline Result<double> hyp2f1(double a, double b, double c, double z) {
    if (!(std::fabs(z) < 1.0) || std::isnan(a) || std::isnan(b) || std::isnan(c)) {
        return std::unexpected(SpecialError::domain);
    }
    if (c <= 0.0 && std::floor(c) == c) {
        return std::unexpected(SpecialError::domain);
    }
    double term = 1.0;
    double sum = 1.0;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        term *= (a + k) * (b + k) * z / ((c + k) * (k + 1.0));
        sum += term;
        if (std::fabs(term) <= detail::kEps * std::fabs(sum)) {
            return sum;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_HYPERGEOMETRIC_HPP
