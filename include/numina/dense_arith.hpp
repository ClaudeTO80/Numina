/**
 * @file dense_arith.hpp
 * @brief Arithmetic operators for matrix::DenseMatrix. Only the product uses BLIS.
 *
 * The product A * B calls linalg::gemm (CBLAS, BLIS in the Numina toolchain)
 * for float and double, with beta == 0 into a freshly allocated matrix. That is
 * the one operator where BLAS pays off: measured 6x to 39x faster than a triple
 * loop for n = 64 to 512, one thread.
 *
 * The other operators are plain loops. Element-wise sums, differences and
 * scaling are limited by memory traffic, not by arithmetic: against loops, an
 * axpy or scal call was between 1.00x and 1.25x, within run-to-run noise, so
 * they do not justify a CBLAS dependency or a column-by-column dispatch.
 *
 * Binary operators return a new matrix and leave their operands unchanged.
 * Compound operators update the left operand in place and allocate nothing.
 * Shape mismatches throw std::invalid_argument; a result shape that cannot be
 * represented throws std::length_error; a rejected gemm call throws
 * std::runtime_error (not reachable after the shape checks).
 *
 * Named functions (not operators, because operator* is the matrix product):
 *  - hadamard(A, B): element-wise product.
 *  - approx_equal(A, B, tol): true when shapes match and every |a - b| <= tol.
 *    A NaN entry makes the comparison false.
 *  - block(A, i0, j0, m, n): a non-owning view of a sub-block, no copy. The view
 *    is valid while A keeps its buffer; resize() or trim_to() invalidate it.
 *
 * This header requires CBLAS, because it includes backend/blas.hpp. The
 * dependency is kept out of dense_matrix.hpp.
 */
#ifndef NUMINA_DENSE_ARITH_HPP
#define NUMINA_DENSE_ARITH_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <stdexcept>
#include <type_traits>

#include "numina/backend/blas.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::matrix {

namespace detail {

/// True for the element types that have a CBLAS routine: float and double.
template <typename T>
inline constexpr bool has_blas_v = std::is_same_v<T, float> || std::is_same_v<T, double>;

/// Allocates a matrix of the given shape; throws std::length_error if not representable.
template <typename T>
[[nodiscard]] DenseMatrix<T> make_matrix(std::size_t rows, std::size_t cols) {
    DenseMatrix<T> out;
    if (!out.resize(rows, cols)) {
        throw std::length_error("numina: matrix shape is not representable");
    }
    return out;
}

/// Throws std::invalid_argument unless a and b have the same shape.
template <typename T>
void require_same_shape(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        throw std::invalid_argument("numina: matrix shapes differ");
    }
}

/// Throws std::runtime_error if a BLAS wrapper rejected its operands.
inline void check_blas(const std::expected<void, Error>& r) {
    if (!r) {
        throw std::runtime_error("numina: BLAS wrapper rejected the operands");
    }
}

/// out(i, j) = f(a(i, j), b(i, j)) over the active area; a and b have the same shape.
template <typename T, typename F>
[[nodiscard]] DenseMatrix<T> map2(const DenseMatrix<T>& a, const DenseMatrix<T>& b, F f) {
    require_same_shape(a, b);
    DenseMatrix<T> out = make_matrix<T>(a.rows(), a.cols());
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            out(i, j) = f(a(i, j), b(i, j));
        }
    }
    return out;
}

/// out(i, j) = f(a(i, j)) over the active area.
template <typename T, typename F>
[[nodiscard]] DenseMatrix<T> map1(const DenseMatrix<T>& a, F f) {
    DenseMatrix<T> out = make_matrix<T>(a.rows(), a.cols());
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            out(i, j) = f(a(i, j));
        }
    }
    return out;
}

/// a(i, j) = f(a(i, j), b(i, j)) over the active area, in place; shapes must match.
template <typename T, typename F>
void update2(DenseMatrix<T>& a, const DenseMatrix<T>& b, F f) {
    require_same_shape(a, b);
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            a(i, j) = f(a(i, j), b(i, j));
        }
    }
}

/// a(i, j) = f(a(i, j)) over the active area, in place.
template <typename T, typename F>
void update1(DenseMatrix<T>& a, F f) {
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            a(i, j) = f(a(i, j));
        }
    }
}

} // namespace detail

/// Element-wise sum, A + B.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator+(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    return detail::map2(a, b, [](T x, T y) { return x + y; });
}

/// Element-wise difference, A - B.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator-(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    return detail::map2(a, b, [](T x, T y) { return x - y; });
}

/// Unary negation, -A.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator-(const DenseMatrix<T>& a) {
    return detail::map1(a, [](T x) { return -x; });
}

/// Scalar product, A * s.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator*(const DenseMatrix<T>& a, std::type_identity_t<T> s) {
    return detail::map1(a, [s](T x) { return x * s; });
}

/// Scalar product, s * A.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator*(std::type_identity_t<T> s, const DenseMatrix<T>& a) {
    return a * s;
}

/// Scalar quotient, A / s.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator/(const DenseMatrix<T>& a, std::type_identity_t<T> s) {
    return detail::map1(a, [s](T x) { return x / s; });
}

/// Matrix product, A * B: gemm (BLIS) for float and double, a triple loop otherwise.
template <typename T>
[[nodiscard]] DenseMatrix<T> operator*(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("numina: inner dimensions of A * B differ");
    }
    DenseMatrix<T> out = detail::make_matrix<T>(a.rows(), b.cols());
    if (out.rows() == 0 || out.cols() == 0) {
        return out;
    }
    if (a.cols() == 0) {
        // Empty inner dimension: every entry of the product is a sum of no terms.
        detail::update1(out, [](T) { return static_cast<T>(0); });
        return out;
    }
    if constexpr (detail::has_blas_v<T>) {
        // beta == 0: BLAS overwrites out without reading its uninitialised contents.
        detail::check_blas(linalg::gemm(linalg::Op::none, linalg::Op::none, static_cast<T>(1),
                                        a, b, static_cast<T>(0), out));
    } else {
        for (std::size_t j = 0; j < b.cols(); ++j) {
            for (std::size_t i = 0; i < a.rows(); ++i) {
                T sum{};
                for (std::size_t k = 0; k < a.cols(); ++k) {
                    sum += a(i, k) * b(k, j);
                }
                out(i, j) = sum;
            }
        }
    }
    return out;
}

/// In-place sum, A += B.
template <typename T>
DenseMatrix<T>& operator+=(DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    detail::update2(a, b, [](T x, T y) { return x + y; });
    return a;
}

/// In-place difference, A -= B.
template <typename T>
DenseMatrix<T>& operator-=(DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    detail::update2(a, b, [](T x, T y) { return x - y; });
    return a;
}

/// In-place scalar product, A *= s.
template <typename T>
DenseMatrix<T>& operator*=(DenseMatrix<T>& a, std::type_identity_t<T> s) {
    detail::update1(a, [s](T x) { return x * s; });
    return a;
}

/// In-place scalar quotient, A /= s.
template <typename T>
DenseMatrix<T>& operator/=(DenseMatrix<T>& a, std::type_identity_t<T> s) {
    detail::update1(a, [s](T x) { return x / s; });
    return a;
}


/// Element-wise (Hadamard) product, A .* B.
template <typename T>
[[nodiscard]] DenseMatrix<T> hadamard(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    return detail::map2(a, b, [](T x, T y) { return x * y; });
}

/**
 * @brief True when a and b have the same shape and every |a(i,j) - b(i,j)| <= tol.
 *
 * A NaN entry makes the comparison false, as in IEEE arithmetic.
 */
template <typename T>
[[nodiscard]] bool approx_equal(const DenseMatrix<T>& a, const DenseMatrix<T>& b,
                                std::type_identity_t<T> tol) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            if (!(std::abs(a(i, j) - b(i, j)) <= tol)) {
                return false;
            }
        }
    }
    return true;
}

namespace detail {

/// Throws std::out_of_range unless the m x n block at (i0, j0) lies inside a.
template <typename T>
void check_block(const DenseMatrix<T>& a, std::size_t i0, std::size_t j0, std::size_t m,
                 std::size_t n) {
    if (i0 > a.rows() || m > a.rows() - i0 || j0 > a.cols() || n > a.cols() - j0) {
        throw std::out_of_range("numina: block is outside the matrix");
    }
}

} // namespace detail

/// Mutable view of the m x n block at (i0, j0). No copy; shares A's buffer.
template <typename T>
[[nodiscard]] dense_view<T> block(DenseMatrix<T>& a, std::size_t i0, std::size_t j0,
                                  std::size_t m, std::size_t n) {
    detail::check_block(a, i0, j0, m, n);
    return dense_view<T>(a.data() + i0 + j0 * a.lda(),
                         std::layout_stride::mapping<dims2>{
                             dims2{m, n}, std::array<std::size_t, 2>{1, a.lda()}});
}

/// Read-only view of the m x n block at (i0, j0). No copy; shares A's buffer.
template <typename T>
[[nodiscard]] dense_view<const T> block(const DenseMatrix<T>& a, std::size_t i0, std::size_t j0,
                                        std::size_t m, std::size_t n) {
    detail::check_block(a, i0, j0, m, n);
    return dense_view<const T>(a.data() + i0 + j0 * a.lda(),
                               std::layout_stride::mapping<dims2>{
                                   dims2{m, n}, std::array<std::size_t, 2>{1, a.lda()}});
}

} // namespace numina::matrix

#endif // NUMINA_DENSE_ARITH_HPP
