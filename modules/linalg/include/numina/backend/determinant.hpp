/**
 * @file determinant.hpp
 * @brief Backend-transparent determinant: one name for dense and sparse matrices.
 *
 * det(A) picks the backend from the type of A:
 *   - DenseMatrix<double>: LU with partial pivoting (LAPACKE getrf);
 *   - DirectMatrix (CSC, int32, double): UMFPACK numeric factorization.
 * The result records which backend computed it (Determinant::backend), so the
 * routing is visible. A singular matrix has determinant 0 and is not an error.
 *
 * The dense path copies A (the factorization consumes its input). The sparse
 * path does not copy the values, except inside UMFPACK.
 */
#ifndef NUMINA_BACKEND_DETERMINANT_HPP
#define NUMINA_BACKEND_DETERMINANT_HPP

#include <cstddef>
#include <expected>
#include <utility>

#include "numina/backend/lapack.hpp"
#include "numina/backend/sparse_direct.hpp"
#include "numina/backend/suitesparse.hpp"
#include "numina/backend/umfpack.hpp"
#include "numina/determinant.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::linalg {

/**
 * @brief Determinant of a square dense matrix, by LU with partial pivoting.
 * @return The determinant, or dimension_mismatch if A is not square, or backend_failure.
 */
[[nodiscard]] inline std::expected<Determinant, Error>
det(const matrix::DenseMatrix<double>& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return Determinant::from(1.0, 0.0, DetBackend::dense_lu);
    }
    // The factorization consumes its input: copy A (DenseMatrix is move-only).
    matrix::DenseMatrix<double> work;
    if (auto r = work.resize(n, n); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            work(i, j) = A(i, j);
        }
    }
    auto f = LUFactorization<double>::factorize(std::move(work));
    if (!f) {
        if (f.error() == Error::singular_matrix) {
            return Determinant::from(0.0, 0.0, DetBackend::dense_lu);
        }
        return std::unexpected(f.error());
    }
    return f->determinant();
}

/**
 * @brief Determinant of a square sparse matrix, by UMFPACK.
 * @return The determinant, or dimension_mismatch if A is not square, or backend_failure.
 */
[[nodiscard]] inline std::expected<Determinant, Error> det(const DirectMatrix& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (A.rows() == 0) {
        return Determinant::from(1.0, 0.0, DetBackend::sparse_umfpack);
    }
    if (A.nnz() == 0) {
        // No stored entry: every row is zero, so the matrix is singular. UMFPACK
        // is not called, because its analysis rejects an empty value array.
        return Determinant::from(0.0, 0.0, DetBackend::sparse_umfpack);
    }
    auto f = UmfpackLU::factorize(A);
    if (!f) {
        if (f.error() == Error::singular_matrix) {
            return Determinant::from(0.0, 0.0, DetBackend::sparse_umfpack);
        }
        return std::unexpected(f.error());
    }
    return (*f)->determinant();
}

/**
 * @brief Determinant of a symmetric positive definite sparse matrix, by CHOLMOD.
 *
 * Only the upper triangle is read (the same input as CholmodCholesky). Use this
 * when A is known to be SPD: it is cheaper than the LU of det(DirectMatrix).
 * @return The determinant, or dimension_mismatch if A is not square, or
 *         backend_failure if A is not positive definite (a singular or indefinite
 *         matrix is not an error for det(), so use det(DirectMatrix) for those).
 */
[[nodiscard]] inline std::expected<Determinant, Error> det_spd(const CholmodMatrix& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (A.rows() == 0) {
        return Determinant::from(1.0, 0.0, DetBackend::sparse_cholmod);
    }
    auto f = CholmodCholesky::factorize(A);
    if (!f) {
        return std::unexpected(f.error());
    }
    return (*f)->determinant();
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_DETERMINANT_HPP
