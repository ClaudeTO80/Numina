/**
 * @file dense_lu.hpp
 * @brief In-place LU factorization with partial pivoting for small dense systems.
 *
 * Used by the implicit solver to factor the Newton matrix I - h*gamma*J once
 * per step. The matrix is stored row-major, n*n values, and is overwritten by
 * its factors L (unit lower triangle, below the diagonal) and U (upper triangle).
 * Row interchanges are recorded in piv, as in LAPACK's getrf: piv[k] is the row
 * swapped with row k at step k.
 *
 * No external dependency is needed. For large systems the LAPACK backend in
 * numina/backend/lapack.hpp is the better choice.
 */
#ifndef NUMINA_ODE_DENSE_LU_HPP
#define NUMINA_ODE_DENSE_LU_HPP

#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <utility>

#include "numina/error.hpp"

namespace numina::ode::detail {

/**
 * @brief Factors a row-major n-by-n matrix in place: P * A = L * U.
 *
 * @param a Matrix, n*n values, overwritten by L and U.
 * @param piv Pivot rows, n entries, written by the factorization.
 * @param n Dimension.
 * @return singular_matrix if a pivot is zero or not finite.
 */
inline std::expected<void, Error> lu_factor(std::span<double> a, std::span<std::size_t> piv,
                                            std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        double best = std::abs(a[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(a[i * n + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        // The negated comparison also catches NaN.
        if (!(best > 0.0) || !std::isfinite(best)) {
            return std::unexpected(Error::singular_matrix);
        }
        piv[k] = p;
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a[k * n + j], a[p * n + j]);
            }
        }
        const double pivot = a[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            const double l = a[i * n + k] / pivot;
            a[i * n + k] = l;
            for (std::size_t j = k + 1; j < n; ++j) {
                a[i * n + j] -= l * a[k * n + j];
            }
        }
    }
    return {};
}

/**
 * @brief Solves A x = b given the factors from lu_factor(). b is overwritten by x.
 */
inline void lu_solve(std::span<const double> lu, std::span<const std::size_t> piv,
                     std::size_t n, std::span<double> b) {
    // Apply the row interchanges in the order they were made.
    for (std::size_t k = 0; k < n; ++k) {
        if (piv[k] != k) {
            std::swap(b[k], b[piv[k]]);
        }
    }
    // Forward substitution with the unit lower triangle.
    for (std::size_t i = 1; i < n; ++i) {
        double acc = b[i];
        for (std::size_t j = 0; j < i; ++j) {
            acc -= lu[i * n + j] * b[j];
        }
        b[i] = acc;
    }
    // Back substitution with the upper triangle.
    for (std::size_t i = n; i-- > 0;) {
        double acc = b[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            acc -= lu[i * n + j] * b[j];
        }
        b[i] = acc / lu[i * n + i];
    }
}

}  // namespace numina::ode::detail

#endif  // NUMINA_ODE_DENSE_LU_HPP
