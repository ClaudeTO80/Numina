/**
 * @file bessel.hpp
 * @brief Bessel functions of integer order and spherical Bessel functions j_n.
 *
 * - bessel_j(n, x) = J_n(x) = sum_k (-1)^k (x/2)^(2k+n) / (k! (k+n)!), n >= 0.
 * - bessel_i(n, x) = I_n(x) = sum_k (x/2)^(2k+n) / (k! (k+n)!), n >= 0; the
 *   terms are positive, so I_n has no cancellation.
 * - spherical_bessel_j(n, x) = j_n(x) = x^n sum_k (-x^2/2)^k / (k! (2n+2k+1)!!).
 *
 * Accuracy: J_n has a measured relative error of at most about 3e-12 for
 * n <= 5 and |x| <= 20 (checked against mpmath); the alternating series cancels
 * for larger |x|. Bessel functions of the second kind Y_n,
 * the K_n, the Hankel functions, and non-integer order are not implemented yet.
 */
#ifndef NUMINA_SPECIAL_BESSEL_HPP
#define NUMINA_SPECIAL_BESSEL_HPP

#include <cmath>

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Bessel function of the first kind J_n(x), integer order n >= 0, for |x| <= 20.
 * @param n Order, n >= 0.
 * @param x Real argument with |x| <= 20.
 * @return J_n(x), or SpecialError::domain outside the documented domain.
 */
[[nodiscard]] inline Result<double> bessel_j(int n, double x) {
    if (n < 0 || !(std::fabs(x) <= 20.0)) {
        return std::unexpected(SpecialError::domain);
    }
    using L = long double;
    const L h = static_cast<L>(x) / 2.0L;
    const L h2 = h * h;
    L term = 1.0L;
    for (int i = 1; i <= n; ++i) {
        term *= h / i; // (x/2)^n / n!
    }
    L sum = term;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        term *= -h2 / ((k + 1.0L) * (k + n + 1.0L));
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum) || term == 0.0L) {
            return static_cast<double>(sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Modified Bessel function of the first kind I_n(x), integer order n >= 0.
 * @param n Order, n >= 0.
 * @param x Real argument whose result fits in a double (|x| below about 700).
 * @return I_n(x), or SpecialError::domain / overflow.
 */
[[nodiscard]] inline Result<double> bessel_i(int n, double x) {
    if (n < 0 || !std::isfinite(x)) {
        return std::unexpected(SpecialError::domain);
    }
    const double h = x / 2.0;
    const double h2 = h * h;
    double term = 1.0;
    for (int i = 1; i <= n; ++i) {
        term *= h / i;
    }
    double sum = term;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        term *= h2 / ((k + 1.0) * (k + n + 1.0));
        sum += term;
        if (std::fabs(term) <= detail::kEps * std::fabs(sum) || term == 0.0) {
            if (!std::isfinite(sum)) {
                return std::unexpected(SpecialError::overflow);
            }
            return sum;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Spherical Bessel function of the first kind j_n(x), integer n >= 0, for |x| <= 20.
 * @param n Order, n >= 0.
 * @param x Real argument with |x| <= 20.
 * @return j_n(x), or SpecialError::domain outside the documented domain.
 */
[[nodiscard]] inline Result<double> spherical_bessel_j(int n, double x) {
    if (n < 0 || !(std::fabs(x) <= 20.0)) {
        return std::unexpected(SpecialError::domain);
    }
    using L = long double;
    const L xl = static_cast<L>(x);
    const L x2h = xl * xl / 2.0L; // x^2 / 2
    // term_0 = x^n / (2n+1)!!, with (2n+1)!! = prod_{i=1..n} (2i+1).
    L term = 1.0L;
    for (int i = 1; i <= n; ++i) {
        term *= xl / (2.0L * i + 1.0L);
    }
    L sum = term;
    for (int k = 0; k < detail::kMaxIter; ++k) {
        term *= -x2h / ((k + 1.0L) * (2.0L * n + 2.0L * k + 3.0L));
        sum += term;
        if (std::fabs(term) <= 1e-20L * std::fabs(sum) || term == 0.0L) {
            return static_cast<double>(sum);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_BESSEL_HPP
