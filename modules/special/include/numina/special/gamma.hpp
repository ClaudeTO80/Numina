/**
 * @file gamma.hpp
 * @brief Digamma function, regularized incomplete gamma functions and the beta function.
 *
 * - digamma(x): psi(x) = Gamma'(x) / Gamma(x), by reflection for x < 0, by upward
 *   recurrence to x >= 10 and then by the asymptotic (Stirling-type) expansion.
 * - gamma_p(a, x), gamma_q(a, x): regularized lower and upper incomplete gamma
 *   functions. The power series is used for x < a + 1, Legendre's continued
 *   fraction (modified Lentz) otherwise.
 * - beta(a, b), log_beta(a, b): Euler's beta function for a, b > 0.
 */
#ifndef NUMINA_SPECIAL_GAMMA_HPP
#define NUMINA_SPECIAL_GAMMA_HPP

#include <cmath>
#include <limits>
#include <numbers>

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Digamma function psi(x).
 * @param x Any real number that is not a non-positive integer.
 * @return psi(x), or SpecialError::domain at a pole (x = 0, -1, -2, ...).
 */
[[nodiscard]] inline Result<double> digamma(double x) {
    if (std::isnan(x) || std::isinf(x)) {
        return std::unexpected(SpecialError::domain);
    }
    if (x <= 0.0 && std::floor(x) == x) {
        return std::unexpected(SpecialError::domain);
    }
    if (x < 0.0) {
        // Reflection: psi(1 - x) - psi(x) = pi * cot(pi * x).
        const auto r = digamma(1.0 - x);
        if (!r) {
            return r;
        }
        return *r - std::numbers::pi / std::tan(std::numbers::pi * x);
    }
    // Recurrence: psi(x) = psi(x + 1) - 1 / x, applied until x >= 10.
    double shift = 0.0;
    while (x < 10.0) {
        shift -= 1.0 / x;
        x += 1.0;
    }
    // Asymptotic expansion; the terms up to B_14 give an error near 1e-16 at x = 10.
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    const double series =
        inv2 * (1.0 / 12.0 +
                inv2 * (-1.0 / 120.0 +
                        inv2 * (1.0 / 252.0 +
                                inv2 * (-1.0 / 240.0 +
                                        inv2 * (1.0 / 132.0 +
                                                inv2 * (-691.0 / 32760.0 +
                                                        inv2 * (1.0 / 12.0)))))));
    return std::log(x) - 0.5 * inv - series + shift;
}

/**
 * @brief Regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a).
 * @param a Shape parameter, a > 0.
 * @param x Upper limit, x >= 0.
 * @return P(a, x) in [0, 1].
 */
[[nodiscard]] inline Result<double> gamma_p(double a, double x);

/**
 * @brief Regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x).
 * @param a Shape parameter, a > 0.
 * @param x Lower limit, x >= 0.
 * @return Q(a, x) in [0, 1].
 */
[[nodiscard]] inline Result<double> gamma_q(double a, double x);

/**
 * @brief Natural logarithm of Euler's beta function B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b).
 * @param a First parameter, a > 0.
 * @param b Second parameter, b > 0.
 * @return log B(a, b), or SpecialError::domain if a or b is not positive.
 */
[[nodiscard]] inline Result<double> log_beta(double a, double b) {
    if (!(a > 0.0) || !(b > 0.0) || std::isinf(a) || std::isinf(b)) {
        return std::unexpected(SpecialError::domain);
    }
    return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}

/**
 * @brief Euler's beta function B(a, b) for a, b > 0.
 *
 * Computed as exp(log_beta(a, b)), so the relative error grows with |log B|;
 * for large arguments prefer log_beta.
 *
 * @param a First parameter, a > 0.
 * @param b Second parameter, b > 0.
 * @return B(a, b), or SpecialError::domain / overflow.
 */
[[nodiscard]] inline Result<double> beta(double a, double b) {
    const auto lb = log_beta(a, b);
    if (!lb) {
        return lb;
    }
    if (*lb > std::log(std::numeric_limits<double>::max())) {
        return std::unexpected(SpecialError::overflow);
    }
    return std::exp(*lb);
}

namespace detail {

/// Power series for P(a, x), valid and fast for x < a + 1.
inline Result<double> gamma_p_series(double a, double x) {
    double ap = a;
    double del = 1.0 / a;
    double sum = del;
    for (int n = 0; n < kMaxIter; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * kEps) {
            return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

/// Continued fraction for Q(a, x), valid and fast for x >= a + 1 (modified Lentz).
inline Result<double> gamma_q_fraction(double a, double x) {
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIter; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) {
            d = kTiny;
        }
        c = b + an / c;
        if (std::fabs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) {
            return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace detail

inline Result<double> gamma_p(double a, double x) {
    if (!(a > 0.0) || !(x >= 0.0) || std::isinf(a)) {
        return std::unexpected(SpecialError::domain);
    }
    if (x == 0.0) {
        return 0.0;
    }
    if (std::isinf(x)) {
        return 1.0;
    }
    if (x < a + 1.0) {
        return detail::gamma_p_series(a, x);
    }
    const auto q = detail::gamma_q_fraction(a, x);
    if (!q) {
        return q;
    }
    return 1.0 - *q;
}

inline Result<double> gamma_q(double a, double x) {
    if (!(a > 0.0) || !(x >= 0.0) || std::isinf(a)) {
        return std::unexpected(SpecialError::domain);
    }
    if (x == 0.0) {
        return 1.0;
    }
    if (std::isinf(x)) {
        return 0.0;
    }
    if (x < a + 1.0) {
        const auto p = detail::gamma_p_series(a, x);
        if (!p) {
            return p;
        }
        return 1.0 - *p;
    }
    return detail::gamma_q_fraction(a, x);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_GAMMA_HPP
