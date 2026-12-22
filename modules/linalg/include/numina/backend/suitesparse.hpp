/**
 * @file suitesparse.hpp
 * @brief Sparse Cholesky solver on top of SuiteSparse CHOLMOD.
 *
 * Numina's CSC storage is handed to CHOLMOD through a non-owning cholmod_sparse
 * that points directly at the aligned buffers. CHOLMOD reads its input and
 * does not keep pointers to it after factorization.
 *
 * CHOLMOD's stype > 0 mode reads only the upper triangle, so the matrix must be
 * given as its upper part. Any entry below the diagonal is rejected here rather
 * than being silently ignored.
 */
#ifndef NUMINA_BACKEND_SUITESPARSE_HPP
#define NUMINA_BACKEND_SUITESPARSE_HPP

#include <algorithm>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include <cholmod.h>

#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/// Compressed sparse column matrix with the index and value types CHOLMOD is built with.
using CholmodMatrix = matrix::SparseMatrixCSC<double, std::int32_t>;

/**
 * @brief Sparse Cholesky factorization of a symmetric positive definite matrix.
 *
 * Owns the CHOLMOD workspace and the factor. Not movable: the factor and the
 * workspace refer to each other, so the object lives behind a unique_ptr.
 */
class CholmodCholesky {
public:
    /**
     * @brief Factorizes A = L L^T.
     * @param A Upper triangle of a symmetric positive definite matrix, in CSC.
     *          Entries below the diagonal are rejected.
     * @return The factorization, invalid_structure if A has entries below the
     *         diagonal, or backend_failure if A is not positive definite.
     */
    [[nodiscard]] static std::expected<std::unique_ptr<CholmodCholesky>, Error>
    factorize(const CholmodMatrix& A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::invalid_structure);
        }
        // CHOLMOD with stype > 0 reads only the upper triangle, so reject anything else.
        const auto v = A.view();
        for (std::size_t j = 0; j < v.cols; ++j) {
            for (auto k = v.major_ptr[j]; k < v.major_ptr[j + 1]; ++k) {
                if (static_cast<std::size_t>(v.minor_idx[k]) > j) {
                    return std::unexpected(Error::invalid_structure);
                }
            }
        }

        auto self = std::unique_ptr<CholmodCholesky>(new CholmodCholesky());
        cholmod_sparse sp = make_sparse_view(v);
        self->L_ = cholmod_analyze(&sp, &self->c_);
        if (self->L_ == nullptr || self->c_.status != CHOLMOD_OK) {
            return std::unexpected(Error::backend_failure);
        }
        // cholmod_factorize returns TRUE (1) on success; NOT_POSDEF is reported in status.
        if (cholmod_factorize(&sp, self->L_, &self->c_) != 1 ||
            self->c_.status != CHOLMOD_OK) {
            return std::unexpected(Error::backend_failure);
        }
        return self;
    }

    /**
     * @brief Determinant of the factorized matrix: det(A) = (prod L_jj)^2 for A = L L'.
     *
     * The stored factor may be supernodal, so a copy is converted to simplicial
     * LL' form, where the diagonal entry L_jj is the first entry of column j.
     * The stored factor is not changed.
     * @return The determinant, or backend_failure if CHOLMOD cannot convert the copy.
     */
    [[nodiscard]] std::expected<Determinant, Error> determinant() {
        cholmod_factor* copy = cholmod_copy_factor(L_, &c_);
        if (copy == nullptr) {
            return std::unexpected(Error::backend_failure);
        }
        // to_ll = 1: LL' form; to_super = 0: simplicial; to_packed = 1: no gaps.
        const int ok = cholmod_change_factor(CHOLMOD_REAL, 1, 0, 1, 1, copy, &c_);
        if (ok != 1 || copy->is_super != 0 || copy->is_ll != 1) {
            cholmod_free_factor(&copy, &c_);
            return std::unexpected(Error::backend_failure);
        }
        const auto* Lp = static_cast<const std::int32_t*>(copy->p);
        const auto* Lx = static_cast<const double*>(copy->x);
        Determinant d = Determinant::from(1.0, 0.0, DetBackend::sparse_cholmod);
        for (std::size_t j = 0; j < static_cast<std::size_t>(copy->n); ++j) {
            const double ljj = Lx[Lp[j]];
            d.multiply(ljj);   // det(A) = prod(L_jj)^2: each diagonal entry enters twice
            d.multiply(ljj);
        }
        cholmod_free_factor(&copy, &c_);
        return d;
    }

    /**
     * @brief Solves A x = b with the stored factorization.
     * @param b Right-hand side, length n.
     * @return The solution x, or backend_failure if CHOLMOD reports an error.
     */
    [[nodiscard]] std::expected<std::vector<double>, Error>
    solve(std::span<const double> b) {
        const auto n = static_cast<std::size_t>(L_->n);
        if (b.size() != n) {
            return std::unexpected(Error::invalid_structure);
        }
        cholmod_dense* rhs = cholmod_zeros(n, 1, CHOLMOD_REAL, &c_);
        if (rhs == nullptr) {
            return std::unexpected(Error::backend_failure);
        }
        auto* rhs_data = static_cast<double*>(rhs->x);
        std::copy(b.begin(), b.end(), rhs_data);

        cholmod_dense* sol = cholmod_solve(CHOLMOD_A, L_, rhs, &c_);
        if (sol == nullptr || c_.status != CHOLMOD_OK) {
            cholmod_free_dense(&rhs, &c_);
            if (sol) cholmod_free_dense(&sol, &c_);
            return std::unexpected(Error::backend_failure);
        }
        const auto* sol_data = static_cast<const double*>(sol->x);
        std::vector<double> x(sol_data, sol_data + n);
        cholmod_free_dense(&rhs, &c_);
        cholmod_free_dense(&sol, &c_);
        return x;
    }

    /// @brief Destructor. Frees the CHOLMOD factor and the common workspace.
    ~CholmodCholesky() {
        cholmod_free_factor(&L_, &c_);
        cholmod_finish(&c_);
    }

    /// @brief Copy constructor is disabled: the factor is owned by this object.
    CholmodCholesky(const CholmodCholesky&) = delete;
    /// @brief Copy assignment is disabled.
    CholmodCholesky& operator=(const CholmodCholesky&) = delete;
    /// @brief Move constructor is disabled: the CHOLMOD handles are tied to this object.
    CholmodCholesky(CholmodCholesky&&) = delete;
    /// @brief Move assignment is disabled.
    CholmodCholesky& operator=(CholmodCholesky&&) = delete;

private:
    /// @brief Default constructor: starts CHOLMOD and selects the LL' Cholesky factorization.
    CholmodCholesky() {
        cholmod_start(&c_);
        // Default is LDL' (accepts indefinite matrices). final_ll = 1 selects the
        // Cholesky LL' factorization, which reports non-positive-definite input.
        c_.final_ll = 1;
    }

    /// Non-owning cholmod_sparse over Numina's buffers. Nothing is written to them.
    [[nodiscard]] static cholmod_sparse make_sparse_view(const matrix::CompressedView<double, std::int32_t, matrix::Major::col>& v) noexcept {
        cholmod_sparse sp{};
        sp.nrow = v.rows;
        sp.ncol = v.cols;
        sp.nzmax = v.nnz;
        // CHOLMOD's struct has non-const pointers but does not modify its input.
        sp.p = const_cast<std::int32_t*>(v.major_ptr);
        sp.i = const_cast<std::int32_t*>(v.minor_idx);
        sp.x = const_cast<double*>(v.values);
        sp.nz = nullptr;
        sp.z = nullptr;
        sp.stype = 1;  // upper triangle only
        sp.itype = CHOLMOD_INT;
        sp.xtype = CHOLMOD_REAL;
        sp.dtype = CHOLMOD_DOUBLE;
        sp.sorted = 1;
        sp.packed = 1;
        return sp;
    }

    cholmod_common c_{}; ///< CHOLMOD common structure: parameters and workspace.
    cholmod_factor* L_ = nullptr; ///< Cholesky factor L, owned by CHOLMOD; null until a factorization exists.
};

} // namespace numina::linalg

#endif // NUMINA_BACKEND_SUITESPARSE_HPP
