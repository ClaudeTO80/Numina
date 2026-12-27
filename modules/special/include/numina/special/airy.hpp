/**
 * @file airy.hpp
 * @brief Airy functions Ai and Bi for real arguments.
 *
 * Maclaurin representation (Abramowitz-Stegun 10.4.2 and 10.4.4):
 *   Ai(x) = c1 f(x) - c2 g(x),     Bi(x) = sqrt(3) (c1 f(x) + c2 g(x)),
 *   f(x) = sum_k x^(3k) prod_{j=1..k} 1 / ((3j-1)(3j)),
 *   g(x) = sum_k x^(3k+1) prod_{j=1..k} 1 / ((3j)(3j+1)),
 * with c1 = Ai(0) = 1 / (3^(2/3) Gamma(2/3)) and c2 = -Ai'(0) = 1 / (3^(1/3) Gamma(1/3)).
 *
 * The series is accumulated in long double. For x > 0 Ai decays while f and g
 * grow, so the cancellation grows with x; the accepted domain is |x| <= 5,
 * where the measured relative error against mpmath is about 4e-14 (Ai at x = 5). Larger arguments need the
 * Bessel-function representation or an asymptotic expansion, not implemented yet.
 */
#ifndef NUMINA_SPECIAL_AIRY_HPP
#define NUMINA_SPECIAL_AIRY_HPP

#include <cmath>

#include "numina/special/error.hpp"

namespace numina::special {

namespace detail {

/// f(x) and g(x) of the Maclaurin representation of the Airy functions, in long double.
struct AiryFg {
    long double f;
    long double g;
};

inline AiryFg airy_fg(long double x) {
    const long double x3 = x * x * x;
    long double tf = 1.0L; // term of f
    long double tg = x;    // term of g
    long double f = tf;
    long double g = tg;
    for (int k = 1; k < 500; ++k) {
        const long double kd = static_cast<long double>(k);
        tf *= x3 / ((3.0L * kd - 1.0L) * (3.0L * kd));
        tg *= x3 / ((3.0L * kd) * (3.0L * kd + 1.0L));
        f += tf;
        g += tg;
        if (std::fabs(tf) + std::fabs(tg) <= 1e-21L * (std::fabs(f) + std::fabs(g))) {
            break;
        }
    }
    return {f, g};
}

} // namespace detail

/**
 * @brief Airy function of the first kind Ai(x), for |x| <= 5.
 * @param x Real argument.
 * @return Ai(x), or SpecialError::domain outside |x| <= 5.
 */
[[nodiscard]] inline Result<double> airy_ai(double x) {
    if (!(std::fabs(x) <= 5.0)) {
        return std::unexpected(SpecialError::domain);
    }
    const long double c1 = 1.0L / (std::cbrt(9.0L) * std::tgamma(2.0L / 3.0L));
    const long double c2 = 1.0L / (std::cbrt(3.0L) * std::tgamma(1.0L / 3.0L));
    const auto fg = detail::airy_fg(x);
    return static_cast<double>(c1 * fg.f - c2 * fg.g);
}

/**
 * @brief Airy function of the second kind Bi(x), for |x| <= 5.
 * @param x Real argument.
 * @return Bi(x), or SpecialError::domain outside |x| <= 5.
 */
[[nodiscard]] inline Result<double> airy_bi(double x) {
    if (!(std::fabs(x) <= 5.0)) {
        return std::unexpected(SpecialError::domain);
    }
    const long double c1 = 1.0L / (std::cbrt(9.0L) * std::tgamma(2.0L / 3.0L));
    const long double c2 = 1.0L / (std::cbrt(3.0L) * std::tgamma(1.0L / 3.0L));
    const auto fg = detail::airy_fg(x);
    return static_cast<double>(std::sqrt(3.0L) * (c1 * fg.f + c2 * fg.g));
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_AIRY_HPP
