/**
 * @file sparse_arith.hpp
 * @brief Scalar operators for matrix::CompressedMatrix. No BLAS, no external dependency.
 *
 * Only scalar products are provided. A * s and s * A return a new matrix that
 * shares the sparsity pattern of A (clone() shares it, copies only the values),
 * so the result has the same topology as A. A *= s scales the values in place
 * and allocates nothing.
 *
 * Sums of two sparse matrices, and sparse products, change the pattern and are
 * not provided here.
 */
#ifndef NUMINA_SPARSE_ARITH_HPP
#define NUMINA_SPARSE_ARITH_HPP

#include <type_traits>

#include "numina/sparse_matrix.hpp"

namespace numina::matrix {

/// Scalar product, A * s. The result shares A's sparsity pattern.
template <typename T, typename I, Major M>
[[nodiscard]] CompressedMatrix<T, I, M> operator*(const CompressedMatrix<T, I, M>& a,
                                                  std::type_identity_t<T> s) {
    CompressedMatrix<T, I, M> out = a.clone();
    out.scale_values(s);
    return out;
}

/// Scalar product, s * A.
template <typename T, typename I, Major M>
[[nodiscard]] CompressedMatrix<T, I, M> operator*(std::type_identity_t<T> s,
                                                  const CompressedMatrix<T, I, M>& a) {
    return a * s;
}

/// In-place scalar product, A *= s. Allocates nothing.
template <typename T, typename I, Major M>
CompressedMatrix<T, I, M>& operator*=(CompressedMatrix<T, I, M>& a, std::type_identity_t<T> s) {
    a.scale_values(s);
    return a;
}

} // namespace numina::matrix

#endif // NUMINA_SPARSE_ARITH_HPP
