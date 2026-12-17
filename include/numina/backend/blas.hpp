/**
 * @file blas.hpp
 * @brief Dense BLAS level-3, level-2 and level-1 operations on Numina storage, executed by CBLAS (BLIS).
 *
 * Every operation hands the Numina buffers straight to CBLAS through
 * matrix::DenseMatrix::to_blas(), so no data is copied: the pointers CBLAS receives
 * are the ones returned by data(). The padded leading dimension is passed as
 * is. Dimensions and aliasing are checked before the call, so an inconsistent
 * request fails with an Error and never reaches the library.
 *
 * Supported element types: float and double. Only the LP64 interface is
 * supported, which is the one BLIS is built with in the Numina toolchain.
 *
 * Output operands are never aliased with the inputs. Two matrix::DenseMatrix objects
 * own separate buffers, so the only possible alias is the same object passed
 * twice, and that is rejected with Error::aliased_operands.
 */
#ifndef NUMINA_BACKEND_BLAS_HPP
#define NUMINA_BACKEND_BLAS_HPP

#include <cblas.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <utility>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::linalg {

static_assert(sizeof(matrix::blas_int) == sizeof(int),
              "numina::linalg BLAS wrappers require the LP64 interface");

/// Whether a matrix operand is used as stored or transposed.
enum class Op : std::uint8_t {
    none,      ///< Use the matrix as stored.
    transpose, ///< Use the transpose of the matrix.
};

namespace detail {

// Overloads that map the element type to the CBLAS routine of the same
// precision. Arguments are the ones CBLAS expects, already validated.

inline void cblas_gemm_impl(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k,
                            double alpha, const double* A, int lda, const double* B,
                            int ldb, double beta, double* C, int ldc) {
    cblas_dgemm(CblasColMajor, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline void cblas_gemm_impl(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k,
                            float alpha, const float* A, int lda, const float* B,
                            int ldb, float beta, float* C, int ldc) {
    cblas_sgemm(CblasColMajor, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline void cblas_gemv_impl(CBLAS_TRANSPOSE t, int m, int n, double alpha, const double* A,
                            int lda, const double* x, double beta, double* y) {
    cblas_dgemv(CblasColMajor, t, m, n, alpha, A, lda, x, 1, beta, y, 1);
}

inline void cblas_gemv_impl(CBLAS_TRANSPOSE t, int m, int n, float alpha, const float* A,
                            int lda, const float* x, float beta, float* y) {
    cblas_sgemv(CblasColMajor, t, m, n, alpha, A, lda, x, 1, beta, y, 1);
}

inline void cblas_axpy_impl(int n, double alpha, const double* x, double* y) {
    cblas_daxpy(n, alpha, x, 1, y, 1);
}

inline void cblas_axpy_impl(int n, float alpha, const float* x, float* y) {
    cblas_saxpy(n, alpha, x, 1, y, 1);
}

[[nodiscard]] constexpr CBLAS_TRANSPOSE to_cblas(Op op) noexcept {
    return op == Op::transpose ? CblasTrans : CblasNoTrans;
}

/// Rejects extents that do not fit the BLAS integer type.
[[nodiscard]] constexpr std::expected<matrix::blas_int, Error> checked_extent(std::size_t v) noexcept {
    if (v > static_cast<std::size_t>(std::numeric_limits<matrix::blas_int>::max())) {
        return std::unexpected(Error::blas_int_overflow);
    }
    return static_cast<matrix::blas_int>(v);
}

} // namespace detail

/**
 * @brief General matrix-matrix product: C := alpha * op(A) * op(B) + beta * C.
 *
 * op(A) must be C.rows() x k and op(B) must be k x C.cols(), with the same
 * inner dimension k. A and B may be the same object; C must differ from both.
 *
 * @tparam T float or double.
 * @param opA Whether A is used transposed.
 * @param opB Whether B is used transposed.
 * @param alpha Scalar multiplying the product.
 * @param A Left operand, stored as is or transposed according to opA.
 * @param B Right operand, stored as is or transposed according to opB.
 * @param beta Scalar multiplying the initial contents of C.
 * @param C Output, updated in place.
 * @return Success, or dimension_mismatch, aliased_operands, or a to_blas() error.
 */
template <typename T>
[[nodiscard]] std::expected<void, Error>
gemm(Op opA, Op opB, T alpha, const matrix::DenseMatrix<T>& A, const matrix::DenseMatrix<T>& B,
     T beta, matrix::DenseMatrix<T>& C) {
    if (&C == &A || &C == &B) {
        return std::unexpected(Error::aliased_operands);
    }

    // Logical shapes of op(A) and op(B).
    const std::size_t a_rows = (opA == Op::none) ? A.rows() : A.cols();
    const std::size_t a_cols = (opA == Op::none) ? A.cols() : A.rows();
    const std::size_t b_rows = (opB == Op::none) ? B.rows() : B.cols();
    const std::size_t b_cols = (opB == Op::none) ? B.cols() : B.rows();
    if (a_rows != C.rows() || b_cols != C.cols() || a_cols != b_rows) {
        return std::unexpected(Error::dimension_mismatch);
    }

    auto m = detail::checked_extent(C.rows());
    auto n = detail::checked_extent(C.cols());
    auto k = detail::checked_extent(a_cols);
    if (!m || !n || !k) {
        return std::unexpected(Error::blas_int_overflow);
    }
    auto bA = A.to_blas();
    auto bB = B.to_blas();
    auto bC = C.to_blas();
    if (!bA || !bB || !bC) {
        return std::unexpected(!bA ? bA.error() : (!bB ? bB.error() : bC.error()));
    }

    detail::cblas_gemm_impl(detail::to_cblas(opA), detail::to_cblas(opB), *m, *n, *k,
                            alpha, bA->data, bA->lda, bB->data, bB->lda, beta,
                            bC->data, bC->lda);
    return {};
}

/**
 * @brief Matrix-vector product: y := alpha * op(A) * x + beta * y.
 *
 * With opA == none, A is m x n, x has length n and y has length m. With
 * transpose, A is n x m, x has length n and y has length m.
 *
 * @tparam T float or double.
 * @param op Whether A is used transposed.
 * @param alpha Scalar multiplying the product.
 * @param A Matrix operand.
 * @param x Input vector, stride 1.
 * @param beta Scalar multiplying the initial contents of y.
 * @param y Output vector, updated in place; must not overlap x.
 * @return Success, or dimension_mismatch, aliased_operands, or a to_blas() error.
 */
template <typename T>
[[nodiscard]] std::expected<void, Error>
gemv(Op op, T alpha, const matrix::DenseMatrix<T>& A, std::span<const T> x, T beta, std::span<T> y) {
    const std::size_t m = (op == Op::none) ? A.rows() : A.cols();
    const std::size_t n = (op == Op::none) ? A.cols() : A.rows();
    if (x.size() != n || y.size() != m) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (x.data() == static_cast<const T*>(y.data())) {
        return std::unexpected(Error::aliased_operands);
    }

    // CBLAS takes the dimensions of the matrix as stored (not of op(A)), and
    // applies the transpose itself: with op == transpose the stored shape is n x m.
    auto stored_rows = detail::checked_extent(A.rows());
    auto stored_cols = detail::checked_extent(A.cols());
    if (!stored_rows || !stored_cols) {
        return std::unexpected(Error::blas_int_overflow);
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    // y is written; y.data() is a valid pointer for the length checked above.
    detail::cblas_gemv_impl(detail::to_cblas(op), *stored_rows, *stored_cols, alpha,
                            bA->data, bA->lda, x.data(), beta, y.data());
    return {};
}

/**
 * @brief Vector update: y := alpha * x + y.
 *
 * x and y must have the same length. Unlike gemm and gemv, x and y may refer to
 * the same storage (y := alpha * y + y) because the operation is element-wise.
 *
 * @tparam T float or double.
 * @param alpha Scalar multiplying x.
 * @param x Input vector.
 * @param y Vector updated in place.
 * @return Success, or dimension_mismatch or blas_int_overflow.
 */
template <typename T>
[[nodiscard]] std::expected<void, Error>
axpy(T alpha, std::span<const T> x, std::span<T> y) {
    if (x.size() != y.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    auto ni = detail::checked_extent(y.size());
    if (!ni) {
        return std::unexpected(ni.error());
    }
    detail::cblas_axpy_impl(*ni, alpha, x.data(), y.data());
    return {};
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_BLAS_HPP
