/**
 * @file lapack.hpp
 * @brief Dense factorizations and symmetric eigenproblems on Numina storage, executed by LAPACKE.
 *
 * Factorizations overwrite their input, so they take the matrix by value and
 * consume it: the caller passes std::move(A) to factor in place, or A.clone()
 * to keep a copy. No hidden copy is made. The buffer of the consumed matrix
 * becomes the factor, so the factorization occupies the same memory as the
 * input, with the padded leading dimension unchanged.
 *
 * Elements are float or double. LP64 only, as for blas.hpp.
 *
 * Failure mapping:
 *   - non-square input                  -> dimension_mismatch
 *   - LU with an exactly zero pivot     -> singular_matrix
 *   - Cholesky of a non-SPD matrix      -> backend_failure
 *   - eigen solver not converging       -> backend_failure
 */
#ifndef NUMINA_BACKEND_LAPACK_HPP
#define NUMINA_BACKEND_LAPACK_HPP

#include <lapacke.h>

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::backend {

static_assert(sizeof(lapack_int) == sizeof(blas_int),
              "numina::backend LAPACK wrappers require lapack_int and blas_int of the same size");

namespace detail {

// One overload per precision. Each forwards to the LAPACKE routine of the same
// precision, with column-major layout, which is the Numina storage order.

inline lapack_int lapacke_getrf(lapack_int m, lapack_int n, double* a, lapack_int lda,
                                lapack_int* ipiv) {
    return LAPACKE_dgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv);
}
inline lapack_int lapacke_getrf(lapack_int m, lapack_int n, float* a, lapack_int lda,
                                lapack_int* ipiv) {
    return LAPACKE_sgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv);
}

inline lapack_int lapacke_getrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, const lapack_int* ipiv, double* b,
                                lapack_int ldb) {
    return LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', n, nrhs, a, lda, ipiv, b, ldb);
}
inline lapack_int lapacke_getrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, const lapack_int* ipiv, float* b,
                                lapack_int ldb) {
    return LAPACKE_sgetrs(LAPACK_COL_MAJOR, 'N', n, nrhs, a, lda, ipiv, b, ldb);
}

inline lapack_int lapacke_potrf(lapack_int n, double* a, lapack_int lda) {
    return LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, a, lda);
}
inline lapack_int lapacke_potrf(lapack_int n, float* a, lapack_int lda) {
    return LAPACKE_spotrf(LAPACK_COL_MAJOR, 'L', n, a, lda);
}

inline lapack_int lapacke_potrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, double* b, lapack_int ldb) {
    return LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'L', n, nrhs, a, lda, b, ldb);
}
inline lapack_int lapacke_potrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, float* b, lapack_int ldb) {
    return LAPACKE_spotrs(LAPACK_COL_MAJOR, 'L', n, nrhs, a, lda, b, ldb);
}

inline lapack_int lapacke_syevd(lapack_int n, double* a, lapack_int lda, double* w) {
    return LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'L', n, a, lda, w);
}
inline lapack_int lapacke_syevd(lapack_int n, float* a, lapack_int lda, float* w) {
    return LAPACKE_ssyevd(LAPACK_COL_MAJOR, 'V', 'L', n, a, lda, w);
}

} // namespace detail

/**
 * @brief LU factorization with partial pivoting, P A = L U, of a square matrix.
 *
 * Owns the factored matrix (L below the diagonal, U on and above) and the
 * pivot vector. Move-only, because the storage is move-only.
 *
 * @tparam T float or double.
 */
template <typename T>
class LUFactorization {
public:
    /**
     * @brief Factorizes a square matrix, consuming it.
     * @param A Square matrix. Passed by value: use std::move(A) to avoid a copy.
     * @return The factorization, dimension_mismatch if A is not square,
     *         singular_matrix if a pivot is exactly zero, or backend_failure.
     */
    [[nodiscard]] static std::expected<LUFactorization, Error> factorize(DenseMatrix<T> A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        LUFactorization f;
        f.piv_.resize(A.rows());
        const lapack_int info = detail::lapacke_getrf(bA->m, bA->n, bA->data, bA->lda,
                                                      f.piv_.data());
        if (info > 0) {
            return std::unexpected(Error::singular_matrix);
        }
        if (info < 0) {
            return std::unexpected(Error::backend_failure);
        }
        f.lu_ = std::move(A);
        return f;
    }

    /**
     * @brief Solves A X = B in place: on return B holds X.
     * @param B Right-hand sides, n x nrhs. Overwritten with the solution.
     * @return Success, dimension_mismatch if B.rows() != n, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> solve(DenseMatrix<T>& B) const {
        if (B.rows() != lu_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        if (lu_.rows() == 0 || B.cols() == 0) {
            return {};
        }
        auto bL = lu_.to_blas();
        auto bB = B.to_blas();
        if (!bL || !bB) {
            return std::unexpected(!bL ? bL.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_getrs(bL->n, bB->n, bL->data, bL->lda,
                                                      piv_.data(), bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    /// Order of the factored matrix.
    [[nodiscard]] std::size_t size() const noexcept { return lu_.rows(); }

private:
    LUFactorization() = default;

    DenseMatrix<T> lu_;
    std::vector<lapack_int> piv_;
};

/**
 * @brief Cholesky factorization A = L Lᵀ of a symmetric positive definite matrix.
 *
 * Only the lower triangle of the input is read. The upper triangle is left
 * untouched and never referenced, so it may hold anything. Move-only.
 *
 * @tparam T float or double.
 */
template <typename T>
class CholeskyFactorization {
public:
    /**
     * @brief Factorizes a symmetric positive definite matrix, consuming it.
     * @param A Square matrix; its lower triangle is used. Pass std::move(A) to avoid a copy.
     * @return The factorization, dimension_mismatch if A is not square, or
     *         backend_failure if A is not positive definite.
     */
    [[nodiscard]] static std::expected<CholeskyFactorization, Error>
    factorize(DenseMatrix<T> A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        if (bA->n != 0) {
            const lapack_int info = detail::lapacke_potrf(bA->n, bA->data, bA->lda);
            if (info != 0) {
                return std::unexpected(Error::backend_failure);
            }
        }
        CholeskyFactorization f;
        f.l_ = std::move(A);
        return f;
    }

    /**
     * @brief Solves A X = B in place: on return B holds X.
     * @param B Right-hand sides, n x nrhs. Overwritten with the solution.
     * @return Success, dimension_mismatch if B.rows() != n, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> solve(DenseMatrix<T>& B) const {
        if (B.rows() != l_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        if (l_.rows() == 0 || B.cols() == 0) {
            return {};
        }
        auto bL = l_.to_blas();
        auto bB = B.to_blas();
        if (!bL || !bB) {
            return std::unexpected(!bL ? bL.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_potrs(bL->n, bB->n, bL->data, bL->lda,
                                                      bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    /// Order of the factored matrix.
    [[nodiscard]] std::size_t size() const noexcept { return l_.rows(); }

private:
    CholeskyFactorization() = default;

    DenseMatrix<T> l_; ///< Lower triangle holds L; upper triangle is the original input.
};

/**
 * @brief Eigen-decomposition of a symmetric matrix, A = V diag(values) Vᵀ.
 * @tparam T float or double.
 */
template <typename T>
struct SymmetricEigen {
    std::vector<T> values;  ///< Eigenvalues in ascending order.
    DenseMatrix<T> vectors; ///< Orthonormal eigenvectors, one per column, same order as values.
};

/**
 * @brief Computes all eigenvalues and eigenvectors of a symmetric matrix.
 *
 * Uses LAPACK's divide-and-conquer driver (syevd). Only the lower triangle of
 * A is read. A is consumed: its buffer holds the eigenvectors on return.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<SymmetricEigen<T>, Error> symmetric_eigen(DenseMatrix<T> A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return SymmetricEigen<T>{{}, std::move(A)};
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> w(n);
    const lapack_int info = detail::lapacke_syevd(bA->n, bA->data, bA->lda, w.data());
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    return SymmetricEigen<T>{std::move(w), std::move(A)};
}

} // namespace numina::backend

#endif // NUMINA_BACKEND_LAPACK_HPP
