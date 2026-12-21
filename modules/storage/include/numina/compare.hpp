/**
 * @file compare.hpp
 * @brief Element-wise comparisons of DenseMatrix, as named functions.
 *
 * Comparison operators are not overloaded: operator< and friends must return
 * bool for the standard library to work (sorting, containers, if-statements),
 * and a matrix result would break that. The element-wise versions are named
 * functions instead.
 *
 *  - compare_three_way(A, B): element is -1 if a < b, 0 if a == b, 1 if a > b.
 *    This is the sign of the difference, the element-wise analogue of <=>.
 *  - less, less_equal, greater, greater_equal, equal: element is 1 if the
 *    relation holds, 0 otherwise (0/1 masks, not -1/0/1).
 *
 * Every function requires both operands to have the same shape: otherwise it
 * returns Error::dimension_mismatch. For floating-point types, a NaN in either
 * operand makes the ordering undefined and the function returns
 * Error::unordered_values; no partial result is produced.
 *
 * Results are DenseMatrix<int>. Operands are left unchanged.
 */
#ifndef NUMINA_COMPARE_HPP
#define NUMINA_COMPARE_HPP

#include <cmath>
#include <cstddef>
#include <expected>
#include <type_traits>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::matrix {

namespace detail {

/// True if x is a NaN; always false for non-floating-point types.
template <typename T>
[[nodiscard]] bool is_unordered(T x) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(x);
    } else {
        (void)x;
        return false;
    }
}

/// Element-wise function of two operands. Checks shape and NaN, then fills an int matrix.
template <typename T, typename F>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> compare2(const DenseMatrix<T>& a,
                                                              const DenseMatrix<T>& b, F f) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            if (is_unordered(a(i, j)) || is_unordered(b(i, j))) {
                return std::unexpected(Error::unordered_values);
            }
        }
    }
    DenseMatrix<int> out;
    if (auto r = out.resize(a.rows(), a.cols()); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            out(i, j) = f(a(i, j), b(i, j));
        }
    }
    return out;
}

} // namespace detail

/// Element-wise sign of a - b: -1 where a < b, 0 where a == b, 1 where a > b.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> compare_three_way(const DenseMatrix<T>& a,
                                                                       const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) {
        return static_cast<int>(y < x) - static_cast<int>(x < y);
    });
}

/// Element-wise a < b as 0/1.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> less(const DenseMatrix<T>& a,
                                                          const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) { return static_cast<int>(x < y); });
}

/// Element-wise a <= b as 0/1.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> less_equal(const DenseMatrix<T>& a,
                                                                const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) { return static_cast<int>(x <= y); });
}

/// Element-wise a > b as 0/1.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> greater(const DenseMatrix<T>& a,
                                                             const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) { return static_cast<int>(x > y); });
}

/// Element-wise a >= b as 0/1.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> greater_equal(const DenseMatrix<T>& a,
                                                                   const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) { return static_cast<int>(x >= y); });
}

/// Element-wise a == b as 0/1.
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> equal(const DenseMatrix<T>& a,
                                                           const DenseMatrix<T>& b) {
    return detail::compare2(a, b, [](T x, T y) { return static_cast<int>(x == y); });
}

} // namespace numina::matrix

#endif // NUMINA_COMPARE_HPP
