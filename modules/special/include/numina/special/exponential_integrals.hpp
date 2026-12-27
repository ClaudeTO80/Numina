/**
 * @file exponential_integrals.hpp
 * @brief Exponential integrals E_1, E_n and Ei.
 *
 * Definitions (for x > 0 unless noted):
 *   E_n(x) = integral_1^inf exp(-x t) / t^n dt,      n = 0, 1, 2, ...
 *   E_1(x) = -Ei(-x),
 *   Ei(x)  = -integral_{-x}^inf exp(-t) / t dt       (principal value, x != 0).
 *
 * Methods: power series for small x (E_n, E_1), Lentz's continued fraction for
 * x >= 1 (E_n, with E_1 as n = 1), and the positive series for Ei(x), x > 0.
 * Ei(x) for x < 0 is computed as -E_1(-x), which avoids cancellation.
 */
#ifndef NUMINA_SPECIAL_EXPONENTIAL_INTEGRALS_HPP
#define NUMINA_SPECIAL_EXPONENTIAL_INTEGRALS_HPP

#include <cmath>
#include <limits>

#include "numina/special/error.hpp"

namespace numina::special {

namespace detail {

/// Euler-Mascheroni constant.
inline constexpr double kEulerGamma = 0.57721566490153286061;

/// Continued fraction for E_n(x), x >= 1, by the modified Lentz method (n >= 1).
inline Result<double> expint_en_fraction(int n, double x) {
    const double nm1 = static_cast<double>(n - 1);
    double b = x + n;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIter; ++i) {
        const double di = static_cast<double>(i);
        const double an = -di * (nm1 + di);
        b += 2.0;
        d = 1.0 / (an * d + b);
        c = b + an / c;
        const double del = c * d;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) {
            return h * std::exp(-x);
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace detail

/**
 * @brief Generalized exponential integral E_n(x) for integer n >= 0 and x >= 0.
 *
 * For x = 0 the value is finite only for n >= 2, where E_n(0) = 1 / (n - 1).
 *
 * @param n Order, n >= 0.
 * @param x Argument, x >= 0.
 * @return E_n(x), or SpecialError::domain outside the domain.
 */
[[nodiscard]] inline Result<double> expint_en(int n, double x) {
    if (n < 0 || !(x >= 0.0) || std::isinf(x)) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        if (x == 0.0) {
            return std::unexpected(SpecialError::domain);
        }
        return std::exp(-x) / x;
    }
    if (x == 0.0) {
        if (n == 1) {
            return std::unexpected(SpecialError::domain);
        }
        return 1.0 / (n - 1.0);
    }
    if (x >= 1.0) {
        return detail::expint_en_fraction(n, x);
    }
    // Series (A&S 5.1.12): E_n(x) = (-x)^(n-1)/(n-1)! (psi(n) - ln x)
    //                              - sum_{k != n-1} (-x)^k / ((k - n + 1) k!).
    double psi_n = -detail::kEulerGamma;
    for (int k = 1; k < n; ++k) {
        psi_n += 1.0 / k;
    }
    // (-x)^(n-1) / (n-1)!
    double pref = 1.0;
    for (int k = 1; k < n; ++k) {
        pref *= -x / k;
    }
    double sum = 0.0;
    double xk_over_kfact = 1.0; // (-x)^k / k!, starting at k = 0
    for (int k = 0; k < detail::kMaxIter; ++k) {
        if (k != n - 1) {
            const double term = xk_over_kfact / (k - n + 1.0);
            sum += term;
            if (k > n && std::fabs(term) < detail::kEps * std::fabs(sum)) {
                return pref * (psi_n - std::log(x)) - sum;
            }
        }
        xk_over_kfact *= -x / (k + 1.0);
    }
    return std::unexpected(SpecialError::not_converged);
}

/**
 * @brief Exponential integral E_1(x) = integral_x^inf exp(-t) / t dt, for x > 0.
 * @param x Positive argument.
 * @return E_1(x), or SpecialError::domain if x <= 0.
 */
[[nodiscard]] inline Result<double> expint_e1(double x) {
    return expint_en(1, x);
}

/**
 * @brief Exponential integral Ei(x), principal value, for x != 0.
 *
 * For x > 0 the positive series gamma + ln x + sum x^k / (k k!) is used, so
 * there is no cancellation; the result overflows for x above about 709.
 *
 * @param x Nonzero finite argument.
 * @return Ei(x), or SpecialError::domain at x = 0 and for non-finite x.
 */
[[nodiscard]] inline Result<double> expint_ei(double x) {
    if (x == 0.0 || !std::isfinite(x)) {
        return std::unexpected(SpecialError::domain);
    }
    if (x < 0.0) {
        const auto e = expint_e1(-x);
        if (!e) {
            return e;
        }
        return -*e;
    }
    double term = 1.0;
    double sum = 0.0;
    for (int k = 1; k < detail::kMaxIter; ++k) {
        term *= x / k;     // x^k / k!
        const double add = term / k;
        sum += add;
        if (add < detail::kEps * sum) {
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

#endif // NUMINA_SPECIAL_EXPONENTIAL_INTEGRALS_HPP
