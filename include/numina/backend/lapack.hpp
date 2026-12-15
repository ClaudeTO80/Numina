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
 *   - QR least squares, m < n           -> dimension_mismatch
 *   - QR least squares, rank deficient  -> singular_matrix (see QRFactorization)
 */
#ifndef NUMINA_BACKEND_LAPACK_HPP
#define NUMINA_BACKEND_LAPACK_HPP

#include <lapacke.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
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

// The _work variants take a caller-provided workspace, so that no allocation
// happens inside LAPACKE. lwork = -1 asks for the optimal size, returned in work[0].
inline lapack_int lapacke_geqrf(lapack_int m, lapack_int n, double* a, lapack_int lda,
                                double* tau, double* work, lapack_int lwork) {
    return LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, m, n, a, lda, tau, work, lwork);
}
inline lapack_int lapacke_geqrf(lapack_int m, lapack_int n, float* a, lapack_int lda,
                                float* tau, float* work, lapack_int lwork) {
    return LAPACKE_sgeqrf_work(LAPACK_COL_MAJOR, m, n, a, lda, tau, work, lwork);
}

inline lapack_int lapacke_ormqr(char trans, lapack_int m, lapack_int n, lapack_int k,
                                const double* a, lapack_int lda, const double* tau,
                                double* c, lapack_int ldc, double* work, lapack_int lwork) {
    return LAPACKE_dormqr_work(LAPACK_COL_MAJOR, 'L', trans, m, n, k, a, lda, tau, c, ldc,
                               work, lwork);
}
inline lapack_int lapacke_ormqr(char trans, lapack_int m, lapack_int n, lapack_int k,
                                const float* a, lapack_int lda, const float* tau,
                                float* c, lapack_int ldc, float* work, lapack_int lwork) {
    return LAPACKE_sormqr_work(LAPACK_COL_MAJOR, 'L', trans, m, n, k, a, lda, tau, c, ldc,
                               work, lwork);
}

// Upper triangular solve, no transpose, non-unit diagonal.
inline lapack_int lapacke_trtrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, double* b, lapack_int ldb) {
    return LAPACKE_dtrtrs(LAPACK_COL_MAJOR, 'U', 'N', 'N', n, nrhs, a, lda, b, ldb);
}
inline lapack_int lapacke_trtrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, float* b, lapack_int ldb) {
    return LAPACKE_strtrs(LAPACK_COL_MAJOR, 'U', 'N', 'N', n, nrhs, a, lda, b, ldb);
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

/**
 * @brief QR factorization A = Q R of a dense matrix of any shape, by Householder reflections.
 *
 * Built from geqrf, ormqr and trtrs. The matrix buffer is factored in place:
 * R sits on and above the diagonal, and the Householder reflectors below it.
 * Q is never formed: apply_q and apply_qt apply it to a matrix. Move-only.
 *
 * Least squares is provided for m >= n with full column rank. The rank test
 * compares each |R_ii| with a threshold relative to the largest diagonal entry.
 * It is a heuristic, not a rank-revealing factorization: a matrix that is
 * numerically rank deficient but has a large diagonal entry can pass it.
 *
 * Allocations: factorize and each apply call allocate a LAPACK workspace of
 * their own, which is released before returning. least_squares also allocates
 * its result. None of this is yet covered by the allocation tests.
 *
 * @tparam T float or double.
 */
template <typename T>
class QRFactorization {
public:
    /**
     * @brief Factorizes a matrix of any shape, consuming it.
     * @param A Matrix, m x n. Pass std::move(A) to avoid a copy.
     * @return The factorization, or backend_failure if LAPACK reports an error.
     */
    [[nodiscard]] static std::expected<QRFactorization, Error> factorize(DenseMatrix<T> A) {
        QRFactorization f;
        f.tau_.assign(std::min(A.rows(), A.cols()), T(0));
        if (A.rows() == 0 || A.cols() == 0) {
            f.qr_ = std::move(A);
            return f;
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        T query{};
        lapack_int info = detail::lapacke_geqrf(bA->m, bA->n, bA->data, bA->lda,
                                                f.tau_.data(), &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        std::vector<T> work(workspace_size(query));
        info = detail::lapacke_geqrf(bA->m, bA->n, bA->data, bA->lda, f.tau_.data(),
                                     work.data(), static_cast<lapack_int>(work.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        f.qr_ = std::move(A);
        return f;
    }

    /**
     * @brief Overwrites B (m x k) with Qᵀ B.
     * @return Success, dimension_mismatch if B.rows() != m, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> apply_qt(DenseMatrix<T>& B) const {
        return apply(B, 'T');
    }

    /**
     * @brief Overwrites B (m x k) with Q B.
     * @return Success, dimension_mismatch if B.rows() != m, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> apply_q(DenseMatrix<T>& B) const {
        return apply(B, 'N');
    }

    /**
     * @brief Least squares solution X = argmin ||A X - B||_F, for m >= n and full column rank.
     *
     * B is taken by value because it is overwritten by Qᵀ B along the way.
     * The result is a new n x k matrix holding the leading rows of Qᵀ B after
     * the triangular solve, so the cost of the copy is n k, not m k.
     *
     * @param B Right-hand sides, m x k. Consumed.
     * @return The solution, dimension_mismatch if B.rows() != m or m < n,
     *         singular_matrix if R is numerically rank deficient, or backend_failure.
     */
    [[nodiscard]] std::expected<DenseMatrix<T>, Error> least_squares(DenseMatrix<T> B) const {
        const std::size_t m = qr_.rows();
        const std::size_t n = qr_.cols();
        if (B.rows() != m || m < n) {
            return std::unexpected(Error::dimension_mismatch);
        }
        DenseMatrix<T> X;
        if (auto s = X.resize(n, B.cols()); !s) {
            return std::unexpected(s.error());
        }
        if (n == 0 || B.cols() == 0) {
            return X;
        }

        T diag_max = T(0);
        for (std::size_t i = 0; i < n; ++i) {
            diag_max = std::max(diag_max, std::abs(qr_(i, i)));
        }
        const T tol = std::numeric_limits<T>::epsilon() *
                      static_cast<T>(std::max(m, n)) * diag_max;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(qr_(i, i)) <= tol) {
                return std::unexpected(Error::singular_matrix);
            }
        }

        if (auto s = apply_qt(B); !s) {
            return std::unexpected(s.error());
        }
        auto bR = qr_.to_blas();
        auto bB = B.to_blas();
        if (!bR || !bB) {
            return std::unexpected(!bR ? bR.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_trtrs(static_cast<lapack_int>(n), bB->n,
                                                      bR->data, bR->lda, bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        for (std::size_t j = 0; j < B.cols(); ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                X(i, j) = B(i, j);
            }
        }
        return X;
    }

    /**
     * @brief Returns R as a new k x n matrix, k = min(m, n), zero below the diagonal.
     * @return The matrix, or backend_failure if the allocation cannot be made.
     */
    [[nodiscard]] std::expected<DenseMatrix<T>, Error> r() const {
        const std::size_t k = std::min(qr_.rows(), qr_.cols());
        const std::size_t n = qr_.cols();
        DenseMatrix<T> R;
        if (auto s = R.resize(k, n); !s) {
            return std::unexpected(s.error());
        }
        // resize leaves the contents undefined, so every entry is written.
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < k; ++i) {
                R(i, j) = (i <= j) ? qr_(i, j) : T(0);
            }
        }
        return R;
    }

    /// Number of rows of the factored matrix.
    [[nodiscard]] std::size_t rows() const noexcept { return qr_.rows(); }
    /// Number of columns of the factored matrix.
    [[nodiscard]] std::size_t cols() const noexcept { return qr_.cols(); }

private:
    QRFactorization() = default;

    [[nodiscard]] static std::size_t workspace_size(T optimal) noexcept {
        const auto v = static_cast<std::size_t>(optimal);
        return v < 1 ? 1 : v;
    }

    // trans = 'T' applies Qᵀ, trans = 'N' applies Q.
    [[nodiscard]] std::expected<void, Error> apply(DenseMatrix<T>& B, char trans) const {
        if (B.rows() != qr_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        const std::size_t k = tau_.size();
        if (k == 0 || B.cols() == 0) {
            return {}; // Q is the identity when there are no reflectors.
        }
        auto bA = qr_.to_blas();
        auto bB = B.to_blas();
        if (!bA || !bB) {
            return std::unexpected(!bA ? bA.error() : bB.error());
        }
        T query{};
        lapack_int info = detail::lapacke_ormqr(trans, bB->m, bB->n,
                                                static_cast<lapack_int>(k), bA->data,
                                                bA->lda, tau_.data(), bB->data, bB->lda,
                                                &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        std::vector<T> work(workspace_size(query));
        info = detail::lapacke_ormqr(trans, bB->m, bB->n, static_cast<lapack_int>(k),
                                     bA->data, bA->lda, tau_.data(), bB->data, bB->lda,
                                     work.data(), static_cast<lapack_int>(work.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    DenseMatrix<T> qr_;  ///< R on and above the diagonal, reflectors below.
    std::vector<T> tau_; ///< Scalar factors of the reflectors, min(m, n) of them.
};

/**
 * @brief Calling form of QRFactorization::factorize: factors A, consuming it.
 * @tparam T float or double.
 * @param A Matrix of any shape. Pass std::move(A) to avoid a copy.
 * @return The factorization, or backend_failure.
 */
template <typename T>
[[nodiscard]] std::expected<QRFactorization<T>, Error> qr_factorize(DenseMatrix<T> A) {
    return QRFactorization<T>::factorize(std::move(A));
}

/**
 * @brief Least squares min ||A X - B||_F with a matrix of right-hand sides.
 *
 * Factors A and solves in one call. Use QRFactorization directly to solve
 * several systems with the same A, which avoids factoring it again.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n with m >= n and full column rank. Consumed.
 * @param B Right-hand sides, m x k. Consumed.
 * @return The solution, n x k. See QRFactorization::least_squares for the errors.
 */
template <typename T>
[[nodiscard]] std::expected<DenseMatrix<T>, Error> least_squares(DenseMatrix<T> A,
                                                                 DenseMatrix<T> B) {
    auto f = QRFactorization<T>::factorize(std::move(A));
    if (!f) {
        return std::unexpected(f.error());
    }
    return f->least_squares(std::move(B));
}

/**
 * @brief Least squares min ||A x - b||_2 with a single right-hand side.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n with m >= n and full column rank. Consumed.
 * @param b Right-hand side of length m. Copied into a matrix internally.
 * @return The solution vector of length n. dimension_mismatch if b.size() != m.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error> least_squares(DenseMatrix<T> A,
                                                                 std::span<const T> b) {
    if (b.size() != A.rows()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    DenseMatrix<T> B;
    if (auto s = B.resize(b.size(), 1); !s) {
        return std::unexpected(s.error());
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        B(i, 0) = b[i];
    }
    auto f = QRFactorization<T>::factorize(std::move(A));
    if (!f) {
        return std::unexpected(f.error());
    }
    auto x = f->least_squares(std::move(B));
    if (!x) {
        return std::unexpected(x.error());
    }
    std::vector<T> out(x->rows());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = (*x)(i, 0);
    }
    return out;
}

} // namespace numina::backend

#endif // NUMINA_BACKEND_LAPACK_HPP
