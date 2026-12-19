/**
 * @file quadrature.hpp
 * @brief Umbrella header for the Numina 1D quadrature module.
 *
 * - gauss_legendre.hpp: fixed-order Gauss-Legendre rules.
 * - adaptive.hpp: globally adaptive integration on finite and infinite intervals (7-15 Gauss-Kronrod).
 * - tanh_sinh.hpp: tanh-sinh quadrature for integrable endpoint singularities.
 */
#ifndef NUMINA_QUADRATURE_HPP
#define NUMINA_QUADRATURE_HPP

#include "numina/quadrature/adaptive.hpp"
#include "numina/quadrature/gauss_kronrod.hpp"
#include "numina/quadrature/gauss_legendre.hpp"
#include "numina/quadrature/tanh_sinh.hpp"

#endif // NUMINA_QUADRATURE_HPP
