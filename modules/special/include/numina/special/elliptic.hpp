/**
 * @file elliptic.hpp
 * @brief Complete elliptic integrals of the first and second kind.
 *
 * With the parameter convention m = k^2 (as in mpmath and Abramowitz-Stegun):
 *   K(m) = integral_0^{pi/2} dtheta / sqrt(1 - m sin^2 theta),
 *   E(m) = integral_0^{pi/2} sqrt(1 - m sin^2 theta) dtheta.
 *
 * Method: the arithmetic-geometric mean (Gauss-Landen). With a_0 = 1,
 * b_0 = sqrt(1 - m), c_0 = sqrt(m), the limit M of the AGM gives K = pi / (2 M),
 * and E = K (1 - sum_{n>=0} 2^(n-1) c_n^2), with c_{n+1} = (a_n - b_n) / 2.
 *
 * Incomplete integrals F(phi | m) and E(phi | m), and the Jacobi functions, are
 * not implemented yet.
 */
#ifndef NUMINA_SPECIAL_ELLIPTIC_HPP
#define NUMINA_SPECIAL_ELLIPTIC_HPP

#include <cmath>
#include <limits>
#include <numbers>

#include "numina/special/error.hpp"

namespace numina::special {

namespace detail {

/// Shared AGM pass returning the limit M and the sum of 2^(n-1) c_n^2 (n >= 0) for m in [0, 1).
struct AgmResult {
    double mean;
    double correction;
};

inline AgmResult agm_elliptic(double m) {
    double a = 1.0;
    double b = std::sqrt(1.0 - m);
    const double c0 = std::sqrt(m);
    double correction = 0.5 * c0 * c0; // n = 0 term: 2^(-1) c_0^2
    double weight = 1.0;               // 2^(n-1) for n = 1
    for (int n = 1; n < 64; ++n) {
        const double cn = 0.5 * (a - b);
        correction += weight * cn * cn;
        weight *= 2.0;
        const double an = 0.5 * (a + b);
        b = std::sqrt(a * b);
        a = an;
        if (std::fabs(cn) <= kEps * a) {
            break;
        }
    }
    return {a, correction};
}

} // namespace detail

/**
 * @brief Complete elliptic integral of the first kind K(m), for 0 <= m < 1.
 * @param m Parameter m = k^2.
 * @return K(m), or SpecialError::domain outside [0, 1) (K diverges at m = 1).
 */
[[nodiscard]] inline Result<double> ellint_k(double m) {
    if (!(m >= 0.0) || !(m < 1.0)) {
        return std::unexpected(SpecialError::domain);
    }
    const auto agm = detail::agm_elliptic(m);
    return std::numbers::pi / (2.0 * agm.mean);
}

/**
 * @brief Complete elliptic integral of the second kind E(m), for 0 <= m <= 1.
 * @param m Parameter m = k^2.
 * @return E(m), with E(1) = 1, or SpecialError::domain outside [0, 1].
 */
[[nodiscard]] inline Result<double> ellint_e(double m) {
    if (!(m >= 0.0) || !(m <= 1.0)) {
        return std::unexpected(SpecialError::domain);
    }
    if (m == 1.0) {
        return 1.0;
    }
    const auto agm = detail::agm_elliptic(m);
    const double k = std::numbers::pi / (2.0 * agm.mean);
    return k * (1.0 - agm.correction);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_ELLIPTIC_HPP
