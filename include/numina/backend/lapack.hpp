/**
 * @file lapack.hpp
 * @brief Dense factorizations and eigenproblems on Numina storage, executed by LAPACKE.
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
 *   - QR least squares, rank deficient  -> rank_deficient (see QRFactorization)
 */
#ifndef NUMINA_BACKEND_LAPACK_HPP
#define NUMINA_BACKEND_LAPACK_HPP

#include <lapacke.h>

#include <algorithm>
#include <cmath>
#include <complex>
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

// Symmetric eigensolvers. jobz is 'V' (values and vectors) or 'N' (values only).
// Both read the lower triangle. syevd is divide-and-conquer, syev is QR iteration.
inline lapack_int lapacke_syevd(char jobz, lapack_int n, double* a, lapack_int lda,
                                double* w) {
    return LAPACKE_dsyevd(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syevd(char jobz, lapack_int n, float* a, lapack_int lda,
                                float* w) {
    return LAPACKE_ssyevd(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syev(char jobz, lapack_int n, double* a, lapack_int lda,
                               double* w) {
    return LAPACKE_dsyev(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syev(char jobz, lapack_int n, float* a, lapack_int lda,
                               float* w) {
    return LAPACKE_ssyev(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}

// General (nonsymmetric) eigensolver. jobvl and jobvr are 'N' or 'V'. The left
// vectors are never requested here, so vl is null and ldvl is 1. Eigenvalues are
// returned as real and imaginary parts; complex pairs are packed in vr, see
// general_eigen.
inline lapack_int lapacke_geev(char jobvr, lapack_int n, double* a, lapack_int lda,
                               double* wr, double* wi, double* vr, lapack_int ldvr) {
    return LAPACKE_dgeev(LAPACK_COL_MAJOR, 'N', jobvr, n, a, lda, wr, wi, nullptr, 1, vr,
                         ldvr);
}
inline lapack_int lapacke_geev(char jobvr, lapack_int n, float* a, lapack_int lda,
                               float* wr, float* wi, float* vr, lapack_int ldvr) {
    return LAPACKE_sgeev(LAPACK_COL_MAJOR, 'N', jobvr, n, a, lda, wr, wi, nullptr, 1, vr,
                         ldvr);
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

// Forms the first k columns of Q from the reflectors stored in a (m x k, k <= m).
inline lapack_int lapacke_orgqr(lapack_int m, lapack_int k, double* a, lapack_int lda,
                                const double* tau, double* work, lapack_int lwork) {
    return LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, k, k, a, lda, tau, work, lwork);
}
inline lapack_int lapacke_orgqr(lapack_int m, lapack_int k, float* a, lapack_int lda,
                                const float* tau, float* work, lapack_int lwork) {
    return LAPACKE_sorgqr_work(LAPACK_COL_MAJOR, m, k, k, a, lda, tau, work, lwork);
}

// Minimum-norm least squares with column pivoting (xGELSY): handles any shape and rank.
inline lapack_int lapacke_gelsy(lapack_int m, lapack_int n, lapack_int nrhs, double* a,
                                lapack_int lda, double* b, lapack_int ldb, lapack_int* jpvt,
                                double rcond, lapack_int* rank, double* work,
                                lapack_int lwork) {
    return LAPACKE_dgelsy_work(LAPACK_COL_MAJOR, m, n, nrhs, a, lda, b, ldb, jpvt, rcond,
                               rank, work, lwork);
}
inline lapack_int lapacke_gelsy(lapack_int m, lapack_int n, lapack_int nrhs, float* a,
                                lapack_int lda, float* b, lapack_int ldb, lapack_int* jpvt,
                                float rcond, lapack_int* rank, float* work, lapack_int lwork) {
    return LAPACKE_sgelsy_work(LAPACK_COL_MAJOR, m, n, nrhs, a, lda, b, ldb, jpvt, rcond,
                               rank, work, lwork);
}

// Turns the optimal workspace size returned by a LAPACK query into a usable length.
template <typename T>
[[nodiscard]] std::size_t lwork_from_query(T optimal) noexcept {
    const auto v = static_cast<std::size_t>(optimal);
    return v < 1 ? 1 : v;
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
 * @brief Symmetric eigensolver used by symmetric_eigen and symmetric_eigenvalues.
 *
 * - divide_and_conquer: LAPACK syevd. The default, and the fastest for large n.
 * - qr_iteration: LAPACK syev, implicit QL/QR iteration. Slower for large n;
 *   kept as a second, independent backend for cross-checking.
 */
enum class EigenDriver { divide_and_conquer, qr_iteration };

namespace detail {

/// Dispatches to the selected LAPACKE driver. jobz is 'V' or 'N'.
template <typename T>
lapack_int lapacke_symmetric_eigen(EigenDriver driver, char jobz, lapack_int n, T* a,
                                   lapack_int lda, T* w) {
    return driver == EigenDriver::qr_iteration ? lapacke_syev(jobz, n, a, lda, w)
                                               : lapacke_syevd(jobz, n, a, lda, w);
}

} // namespace detail

/**
 * @brief Computes the eigenvalues of a symmetric matrix, without the eigenvectors.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten
 * by the solver and must not be used afterwards. It is cheaper than
 * symmetric_eigen when the vectors are not needed.
 *
 * There is no driver argument: without eigenvectors, LAPACK computes the
 * eigenvalues with the same tridiagonal solver (dsterf) for both syevd and syev,
 * so the choice would have no effect. The driver matters only in
 * symmetric_eigen, where it selects the eigenvector algorithm.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @return The eigenvalues in ascending order, dimension_mismatch if A is not
 *         square, or backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error> symmetric_eigenvalues(DenseMatrix<T> A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return std::vector<T>{};
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> w(n);
    const lapack_int info = detail::lapacke_syevd('N', bA->n, bA->data, bA->lda, w.data());
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    return w;
}

/**
 * @brief Computes all eigenvalues and eigenvectors of a symmetric matrix.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer holds the
 * eigenvectors on return.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param driver Eigensolver to use. The default is divide-and-conquer.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<SymmetricEigen<T>, Error>
symmetric_eigen(DenseMatrix<T> A, EigenDriver driver = EigenDriver::divide_and_conquer) {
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
    const lapack_int info =
        detail::lapacke_symmetric_eigen<T>(driver, 'V', bA->n, bA->data, bA->lda, w.data());
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    return SymmetricEigen<T>{std::move(w), std::move(A)};
}

/**
 * @brief Eigen-decomposition of a general square matrix, with right eigenvectors.
 *
 * Complex eigenvalues come in conjugate pairs. The eigenvectors are complex
 * even when the matrix is real: column j is the eigenvector of values[j].
 * Eigenvectors have unit Euclidean norm, and for a complex pair the entry of
 * largest modulus is real (LAPACK convention). The order of the eigenvalues is
 * the order LAPACK returns, which is not sorted.
 *
 * @tparam T float or double.
 */
template <typename T>
struct GeneralEigen {
    std::vector<std::complex<T>> values;          ///< Eigenvalues, in LAPACK order.
    DenseMatrix<std::complex<T>> vectors;         ///< Right eigenvectors, one per column.
};

namespace detail {

/// Runs geev on a validated BLAS view. vr is filled only when vectors is true.
template <typename T>
lapack_int run_geev(const BlasMatrix<T>& bA, bool vectors, std::vector<T>& wr,
                    std::vector<T>& wi, std::vector<T>& vr) {
    return lapacke_geev(vectors ? 'V' : 'N', bA.n, bA.data, bA.lda, wr.data(), wi.data(),
                        vectors ? vr.data() : nullptr, vectors ? bA.n : 1);
}

} // namespace detail

/**
 * @brief Computes the eigenvalues of a general square matrix, without the eigenvectors.
 *
 * A is consumed: its buffer is overwritten by the solver. It is cheaper than
 * general_eigen when the vectors are not needed.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @return The eigenvalues, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<std::complex<T>>, Error>
general_eigenvalues(DenseMatrix<T> A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return std::vector<std::complex<T>>{};
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> wr(n), wi(n), unused;
    if (detail::run_geev(*bA, false, wr, wi, unused) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    std::vector<std::complex<T>> values(n);
    for (std::size_t j = 0; j < n; ++j) {
        values[j] = {wr[j], wi[j]};
    }
    return values;
}

/**
 * @brief Computes the eigenvalues and right eigenvectors of a general square matrix.
 *
 * A is consumed: its buffer is overwritten by the solver. The LAPACK output is
 * unpacked here: for a real eigenvalue the column is real; for a complex pair
 * (wi > 0 at j, wi < 0 at j+1) the two columns are conjugate vectors.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<GeneralEigen<T>, Error> general_eigen(DenseMatrix<T> A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    GeneralEigen<T> out;
    if (n == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> wr(n), wi(n), vr(n * n);
    if (detail::run_geev(*bA, true, wr, wi, vr) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.values.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        out.values[j] = {wr[j], wi[j]};
    }
    if (auto r = out.vectors.resize(n, n); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (wi[j] == T(0)) {
            for (std::size_t i = 0; i < n; ++i) {
                out.vectors(i, j) = {vr[i + j * n], T(0)};
            }
        } else {
            // Complex pair at (j, j+1): v = vr(:,j) + i vr(:,j+1), and its conjugate.
            for (std::size_t i = 0; i < n; ++i) {
                const T re = vr[i + j * n];
                const T im = vr[i + (j + 1) * n];
                out.vectors(i, j) = {re, im};
                out.vectors(i, j + 1) = {re, -im};
            }
            ++j; // the conjugate column is already filled
        }
    }
    return out;
}

/**
 * @brief QR factorization A = Q R of a dense matrix of any shape, by Householder reflections.
 *
 * Built from geqrf, ormqr and trtrs. The matrix buffer is factored in place:
 * R sits on and above the diagonal, and the Householder reflectors below it.
 * Q is not formed by default: apply_q and apply_qt apply it to a matrix. q()
 * forms the thin Q explicitly when it is needed. Move-only.
 *
 * Least squares is provided for m >= n with full column rank. The rank test
 * compares each |R_ii| with a threshold relative to the largest diagonal entry.
 * It is a heuristic, not a rank-revealing factorization: a matrix that is
 * numerically rank deficient but has a large diagonal entry can pass it. For
 * rank deficiency, m < n, or rank decided explicitly, use least_squares_pivoted.
 *
 * Allocations: factorize allocates tau and the LAPACK workspace, which is kept
 * for later calls. apply_qt and apply_q allocate only when the workspace has to
 * grow, so repeated calls on the same factorization do not allocate. least_squares
 * allocates its result, and q() allocates Q.
 *
 * Not thread-safe: the workspace is shared by the const methods.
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
        f.scratch_.resize(detail::lwork_from_query(query));
        info = detail::lapacke_geqrf(bA->m, bA->n, bA->data, bA->lda, f.tau_.data(),
                                     f.scratch_.data(),
                                     static_cast<lapack_int>(f.scratch_.size()));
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
     *         rank_deficient if R is numerically rank deficient, or backend_failure.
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
                return std::unexpected(Error::rank_deficient);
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

    /**
     * @brief Returns the thin factor Q (m x k, k = min(m, n)) with orthonormal columns.
     *
     * Forms Q explicitly, which costs an m x k allocation and extra flops. Prefer
     * apply_q and apply_qt when Q is only applied to a matrix.
     *
     * @return The matrix, or backend_failure.
     */
    [[nodiscard]] std::expected<DenseMatrix<T>, Error> q() const {
        const std::size_t m = qr_.rows();
        const std::size_t k = tau_.size();
        DenseMatrix<T> Q;
        if (auto s = Q.resize(m, k); !s) {
            return std::unexpected(s.error());
        }
        if (m == 0 || k == 0) {
            return Q;
        }
        // The first k columns of the factored matrix hold the reflectors.
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < m; ++i) {
                Q(i, j) = qr_(i, j);
            }
        }
        auto bQ = Q.to_blas();
        if (!bQ) {
            return std::unexpected(bQ.error());
        }
        T query{};
        lapack_int info = detail::lapacke_orgqr(bQ->m, static_cast<lapack_int>(k), bQ->data,
                                                bQ->lda, tau_.data(), &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        scratch_.resize(detail::lwork_from_query(query));
        info = detail::lapacke_orgqr(bQ->m, static_cast<lapack_int>(k), bQ->data, bQ->lda,
                                     tau_.data(), scratch_.data(),
                                     static_cast<lapack_int>(scratch_.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return Q;
    }

    /// Number of rows of the factored matrix.
    [[nodiscard]] std::size_t rows() const noexcept { return qr_.rows(); }
    /// Number of columns of the factored matrix.
    [[nodiscard]] std::size_t cols() const noexcept { return qr_.cols(); }

private:
    QRFactorization() = default;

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
        // The scratch only grows: after the first call that needs the largest size,
        // applying Q does not allocate.
        const std::size_t need = detail::lwork_from_query(query);
        if (scratch_.size() < need) {
            scratch_.resize(need);
        }
        info = detail::lapacke_ormqr(trans, bB->m, bB->n, static_cast<lapack_int>(k),
                                     bA->data, bA->lda, tau_.data(), bB->data, bB->lda,
                                     scratch_.data(), static_cast<lapack_int>(scratch_.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    DenseMatrix<T> qr_;  ///< R on and above the diagonal, reflectors below.
    std::vector<T> tau_; ///< Scalar factors of the reflectors, min(m, n) of them.
    /// LAPACK workspace, kept between calls. Mutable because the apply and q
    /// methods are const. Not safe to use one factorization from several threads.
    mutable std::vector<T> scratch_;
};

/// Result of least_squares_pivoted: the minimum-norm solution and the rank found.
template <typename T>
struct PivotedLeastSquares {
    DenseMatrix<T> x;  ///< Solution, n x k.
    std::size_t rank = 0; ///< Effective rank of A, as decided with rcond.
};

/**
 * @brief Minimum-norm least squares by QR with column pivoting (LAPACK xGELSY).
 *
 * Unlike QRFactorization, this accepts any shape and any rank. When A is rank
 * deficient, or m < n, the solution returned is the minimum-norm one. The rank
 * is decided by rcond: columns whose pivoted R entries fall below rcond times
 * the largest one are treated as zero. xGELSY uses a relative threshold, so the
 * result is not a rank-revealing SVD, but it is exact in exact arithmetic for
 * the rank it reports.
 *
 * A is consumed. B is copied internally into a buffer of max(m, n) rows, so a
 * copy of the right-hand sides is made even when the matrix is square.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n. Consumed.
 * @param B Right-hand sides, m x k. Not modified.
 * @param rcond Relative threshold. A negative value selects ε · max(m, n), the
 *        convention of MATLAB's rank. Plain machine precision is too strict: a
 *        column that is an exact copy of another leaves a residual of a few ε in
 *        R, which would not be detected as dependent.
 * @return The solution and the rank, dimension_mismatch if B.rows() != m, or
 *         backend_failure.
 */
template <typename T>
[[nodiscard]] std::expected<PivotedLeastSquares<T>, Error>
least_squares_pivoted(DenseMatrix<T> A, const DenseMatrix<T>& B, T rcond = T(-1)) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    const std::size_t nrhs = B.cols();
    if (B.rows() != m) {
        return std::unexpected(Error::dimension_mismatch);
    }
    PivotedLeastSquares<T> out;
    if (auto s = out.x.resize(n, nrhs); !s) {
        return std::unexpected(s.error());
    }
    if (m == 0 || n == 0 || nrhs == 0) {
        // No equations or no unknowns: the minimum-norm solution is zero.
        for (std::size_t j = 0; j < nrhs; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                out.x(i, j) = T(0);
            }
        }
        return out;
    }

    const std::size_t rows_w = std::max(m, n);
    DenseMatrix<T> W;
    if (auto s = W.resize(rows_w, nrhs); !s) {
        return std::unexpected(s.error());
    }
    // resize leaves the contents undefined, so every entry is written.
    for (std::size_t j = 0; j < nrhs; ++j) {
        for (std::size_t i = 0; i < rows_w; ++i) {
            W(i, j) = (i < m) ? B(i, j) : T(0);
        }
    }

    auto bA = A.to_blas();
    auto bW = W.to_blas();
    if (!bA || !bW) {
        return std::unexpected(!bA ? bA.error() : bW.error());
    }
    if (rcond < T(0)) {
        rcond = std::numeric_limits<T>::epsilon() * static_cast<T>(std::max(m, n));
    }
    std::vector<lapack_int> jpvt(n, 0); // 0: the column is free to be pivoted
    lapack_int rank = 0;
    T query{};
    lapack_int info = detail::lapacke_gelsy(bA->m, bA->n, bW->n, bA->data, bA->lda,
                                            bW->data, bW->lda, jpvt.data(), rcond, &rank,
                                            &query, -1);
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    std::vector<T> work(detail::lwork_from_query(query));
    info = detail::lapacke_gelsy(bA->m, bA->n, bW->n, bA->data, bA->lda, bW->data, bW->lda,
                                 jpvt.data(), rcond, &rank, work.data(),
                                 static_cast<lapack_int>(work.size()));
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.rank = static_cast<std::size_t>(rank);
    for (std::size_t j = 0; j < nrhs; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            out.x(i, j) = W(i, j);
        }
    }
    return out;
}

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
