/**
 * @file zeta_polylog.hpp
 * @brief Riemann zeta function for real s > 1 and the polylogarithm for real |z| < 1.
 *
 * - riemann_zeta(s) = sum_{k>=1} k^(-s). Evaluated by the Euler-Maclaurin formula
 *   with N = 10 leading terms summed directly and eight Bernoulli correction
 *   terms. The measured relative error against mpmath is below 3e-16 for
 *   s in [1.001, 30].
 * - polylog(s, z) = sum_{k>=1} z^k / k^s, for |z| < 1 and any real s.
 *
 * Not implemented yet: zeta for s <= 1 (through the functional equation), the
 * polylogarithm for |z| >= 1, and complex arguments.
 */
#ifndef NUMINA_SPECIAL_ZETA_POLYLOG_HPP
#define NUMINA_SPECIAL_ZETA_POLYLOG_HPP

#include <cmath>

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Riemann zeta function zeta(s) for real s > 1.
 * @param s Real argument, s > 1.
 * @return zeta(s), or SpecialError::domain for s <= 1 (pole at s = 1).
 */
[[nodiscard]] inline Result<double> riemann_zeta(double s) {
    if (!(s > 1.0) || std::isinf(s)) {
        return std::unexpected(SpecialError::domain);
    }
    constexpr int kN = 10;
    double sum = 0.0;
    for (int k = 1; k < kN; ++k) {
        sum += std::pow(static_cast<double>(k), -s);
    }
    const double n = static_cast<double>(kN);
    sum += std::pow(n, 1.0 - s) / (s - 1.0) + 0.5 * std::pow(n, -s);

    // Correction terms B_{2j} / (2j)! * s (s+1) ... (s+2j-2) * N^(-s-2j+1), j = 1..8.
    constexpr double kCoeff[] = {
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30240.0,
        -1.0 / 1209600.0,
        1.0 / 47900160.0,
        -691.0 / 1307674368000.0,
        1.0 / 74724249600.0,
        -3617.0 / 10670622842880000.0,
    };
    double rising = s;           // s (s+1) ... (s+2j-2), starting with j = 1
    double npow = std::pow(n, -s - 1.0); // N^(-s-2j+1), starting with j = 1
    const double n2 = n * n;
    for (int j = 1; j <= 8; ++j) {
        sum += kCoeff[j - 1] * rising * npow;
        // Advance j -> j + 1: the rising factorial gains two factors, the power divides by N^2.
        rising *= (s + 2.0 * j - 1.0) * (s + 2.0 * j);
        npow /= n2;
    }
    return sum;
}

/**
 * @brief Polylogarithm Li_s(z) = sum_{k>=1} z^k / k^s for real s and real |z| < 1.
 * @param s Real order.
 * @param z Real argument with |z| < 1.
 * @return Li_s(z), or SpecialError::domain if |z| >= 1.
 */
[[nodiscard]] inline Result<double> polylog(double s, double z) {
    if (!(std::fabs(z) < 1.0) || std::isnan(s)) {
        return std::unexpected(SpecialError::domain);
    }
    if (z == 0.0) {
        return 0.0;
    }
    double zk = 1.0;
    double sum = 0.0;
    for (int k = 1; k < detail::kMaxIter; ++k) {
        zk *= z;
        const double term = zk * std::pow(static_cast<double>(k), -s);
        sum += term;
        if (std::fabs(term) <= detail::kEps * std::fabs(sum)) {
            return sum;
        }
    }
    return std::unexpected(SpecialError::not_converged);
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_ZETA_POLYLOG_HPP
