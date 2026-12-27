/**
 * @file orthogonal_polynomials.hpp
 * @brief Classical orthogonal polynomials evaluated by their three-term recurrences.
 *
 * Provided: Legendre P_n, Chebyshev T_n and U_n (first and second kind),
 * physicists' Hermite H_n, generalized Laguerre L_n^(alpha), and Jacobi
 * P_n^(alpha, beta). Each function takes an integer degree n >= 0; a negative
 * degree returns SpecialError::domain. The recurrences are forward, which is
 * stable for these families at fixed |x| in the usual ranges.
 *
 * Not provided yet: associated Legendre P_l^m and Legendre Q_n, which need
 * different recurrences and sign conventions.
 */
#ifndef NUMINA_SPECIAL_ORTHOGONAL_POLYNOMIALS_HPP
#define NUMINA_SPECIAL_ORTHOGONAL_POLYNOMIALS_HPP

#include "numina/special/error.hpp"

namespace numina::special {

/**
 * @brief Legendre polynomial P_n(x).
 * @param n Degree, n >= 0.
 * @param x Argument.
 * @return P_n(x).
 */
[[nodiscard]] inline Result<double> legendre(int n, double x) {
    if (n < 0) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    double p0 = 1.0;
    double p1 = x;
    for (int k = 1; k < n; ++k) {
        const double kd = static_cast<double>(k);
        const double pk = ((2.0 * kd + 1.0) * x * p1 - kd * p0) / (kd + 1.0);
        p0 = p1;
        p1 = pk;
    }
    return p1;
}

/**
 * @brief Chebyshev polynomial of the first kind T_n(x).
 * @param n Degree, n >= 0.
 * @param x Argument.
 * @return T_n(x), which equals cos(n arccos x) on [-1, 1].
 */
[[nodiscard]] inline Result<double> chebyshev_t(int n, double x) {
    if (n < 0) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    double t0 = 1.0;
    double t1 = x;
    for (int k = 1; k < n; ++k) {
        const double tk = 2.0 * x * t1 - t0;
        t0 = t1;
        t1 = tk;
    }
    return t1;
}

/**
 * @brief Chebyshev polynomial of the second kind U_n(x).
 * @param n Degree, n >= 0.
 * @param x Argument.
 * @return U_n(x), which equals sin((n+1) arccos x) / sin(arccos x) on (-1, 1).
 */
[[nodiscard]] inline Result<double> chebyshev_u(int n, double x) {
    if (n < 0) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    double u0 = 1.0;
    double u1 = 2.0 * x;
    for (int k = 1; k < n; ++k) {
        const double uk = 2.0 * x * u1 - u0;
        u0 = u1;
        u1 = uk;
    }
    return u1;
}

/**
 * @brief Physicists' Hermite polynomial H_n(x).
 * @param n Degree, n >= 0.
 * @param x Argument.
 * @return H_n(x), orthogonal with weight exp(-x^2).
 */
[[nodiscard]] inline Result<double> hermite_h(int n, double x) {
    if (n < 0) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    double h0 = 1.0;
    double h1 = 2.0 * x;
    for (int k = 1; k < n; ++k) {
        const double hk = 2.0 * x * h1 - 2.0 * k * h0;
        h0 = h1;
        h1 = hk;
    }
    return h1;
}

/**
 * @brief Generalized Laguerre polynomial L_n^(alpha)(x).
 * @param n Degree, n >= 0.
 * @param alpha Parameter, alpha > -1 for orthogonality on [0, inf).
 * @param x Argument.
 * @return L_n^(alpha)(x).
 */
[[nodiscard]] inline Result<double> laguerre(int n, double alpha, double x) {
    if (n < 0) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    double l0 = 1.0;
    double l1 = 1.0 + alpha - x;
    for (int k = 1; k < n; ++k) {
        const double kd = static_cast<double>(k);
        const double lk = ((2.0 * kd + 1.0 + alpha - x) * l1 - (kd + alpha) * l0) / (kd + 1.0);
        l0 = l1;
        l1 = lk;
    }
    return l1;
}

/**
 * @brief Jacobi polynomial P_n^(alpha, beta)(x).
 * @param n Degree, n >= 0.
 * @param alpha Parameter, alpha > -1.
 * @param beta Parameter, beta > -1.
 * @param x Argument.
 * @return P_n^(alpha, beta)(x). Reduces to Legendre for alpha = beta = 0.
 */
[[nodiscard]] inline Result<double> jacobi(int n, double alpha, double beta, double x) {
    if (n < 0 || !(alpha > -1.0) || !(beta > -1.0)) {
        return std::unexpected(SpecialError::domain);
    }
    if (n == 0) {
        return 1.0;
    }
    // P_1 is given in closed form, so the recurrence below never divides by alpha + beta.
    double p0 = 1.0;
    double p1 = (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) / 2.0;
    for (int k = 1; k < n; ++k) {
        const double kd = static_cast<double>(k);
        const double s = 2.0 * kd + alpha + beta;
        const double c1 = 2.0 * (kd + 1.0) * (kd + alpha + beta + 1.0) * s;
        const double c2 = (s + 1.0) * ((s + 2.0) * s * x + alpha * alpha - beta * beta);
        const double c3 = 2.0 * (kd + alpha) * (kd + beta) * (s + 2.0);
        const double pk = (c2 * p1 - c3 * p0) / c1;
        p0 = p1;
        p1 = pk;
    }
    return p1;
}

} // namespace numina::special

#endif // NUMINA_SPECIAL_ORTHOGONAL_POLYNOMIALS_HPP
