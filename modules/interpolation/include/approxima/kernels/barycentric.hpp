/**
 * @file barycentric.hpp
 * @brief Compiled double-precision kernels for barycentric Lagrange interpolation.
 *
 * These functions are implemented in the Approxima library and use a plain C-style
 * interface (pointers and sizes), so they can be called across compiler and
 * standard-library boundaries.
 */
#pragma once
#include <approxima/approxima_export.hpp>
#include <cstddef>

namespace numina::approxima::kernels {

/**
 * @brief Computes barycentric weights w_k = 1 / prod_{j != k} (x_k - x_j).
 *
 * @param x Pointer to @p n strictly increasing nodes, with n >= 2.
 * @param n Number of nodes.
 * @param w Output array of @p n weights.
 * @note For large n the weights can overflow to +/-infinity. Callers must check
 *       the result of their evaluations for finiteness.
 */
APPROXIMA_EXPORT void barycentric_weights(const double* x, std::size_t n, double* w) noexcept;

/**
 * @brief Estimates the relative rounding error of barycentric evaluation at a query point.
 *
 * Returns DBL_EPSILON * S(q) with S(q) = sum_j |t_j| / |sum_j t_j| and t_j = w_j / (q - x_j).
 * The estimate depends only on the nodes and weights, so it applies to any ordinate type.
 *
 * It bounds rounding error only. It does not estimate the approximation error of the
 * polynomial itself (for example the Runge phenomenon away from the nodes).
 *
 * @param x Pointer to the @p n nodes.
 * @param w Pointer to the @p n weights returned by barycentric_weights().
 * @param n Number of nodes.
 * @param q Query point, not equal to any node.
 * @return The estimate. It is +infinity or NaN when the weights are not finite or the sum vanishes.
 */
APPROXIMA_EXPORT double barycentric_rounding_estimate(const double* x, const double* w,
                                                      std::size_t n, double q) noexcept;

} // namespace numina::approxima::kernels
