/**
 * @file special.hpp
 * @brief Umbrella header for the Numina special functions module.
 *
 * - error.hpp: SpecialError and Result<T> = std::expected<T, SpecialError>.
 * - gamma.hpp: digamma, regularized incomplete gamma P and Q, beta and log-beta.
 * - error_integrals.hpp: Dawson function, Fresnel integrals S and C.
 * - exponential_integrals.hpp: E_n, E_1 and Ei.
 * - trig_integrals.hpp: Si, Ci, Shi, Chi.
 * - zeta_polylog.hpp: Riemann zeta for s > 1, polylogarithm for |z| < 1.
 * - hypergeometric.hpp: 1F1 (Kummer) and 2F1 (Gauss) series.
 * - orthogonal_polynomials.hpp: Legendre, Chebyshev T and U, Hermite, Laguerre, Jacobi.
 * - elliptic.hpp: complete elliptic integrals K and E.
 * - airy.hpp: Airy functions Ai and Bi for |x| <= 5.
 * - bessel.hpp: Bessel J_n and I_n for integer n, spherical j_n.
 *
 * Every function is header-only and depends only on the C++ standard library.
 * Each header states its domain and its accuracy limits.
 */
#ifndef NUMINA_SPECIAL_HPP
#define NUMINA_SPECIAL_HPP

#include "numina/special/airy.hpp"
#include "numina/special/bessel.hpp"
#include "numina/special/elliptic.hpp"
#include "numina/special/error.hpp"
#include "numina/special/error_integrals.hpp"
#include "numina/special/exponential_integrals.hpp"
#include "numina/special/gamma.hpp"
#include "numina/special/hypergeometric.hpp"
#include "numina/special/orthogonal_polynomials.hpp"
#include "numina/special/trig_integrals.hpp"
#include "numina/special/zeta_polylog.hpp"

#endif // NUMINA_SPECIAL_HPP
