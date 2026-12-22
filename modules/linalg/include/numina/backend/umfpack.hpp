/**
 * @file umfpack.hpp
 * @brief Sparse LU solver on top of SuiteSparse UMFPACK (non-symmetric matrices).
 *
 * UMFPACK's 6.x prototypes take every input array as `const`, so this binding
 * passes Numina's CSC buffers directly and UMFPACK cannot modify them.
 *
 * The symbolic analysis depends only on the sparsity pattern. refactor()
 * reuses it when only the values change, which is the path for time steps and
 * Newton iterations on a fixed pattern (design document, §4.1).
 */
#ifndef NUMINA_BACKEND_UMFPACK_HPP
#define NUMINA_BACKEND_UMFPACK_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include <umfpack.h>

#include "numina/determinant.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/// Compressed sparse column matrix with the index and value types UMFPACK uses (int32, double).
using UmfpackMatrix = matrix::SparseMatrixCSC<double, std::int32_t>;

/**
 * @brief LU factorization PA = LU of a square sparse matrix, reusable for new values.
 */
class UmfpackLU {
public:
    /**
     * @brief Symbolic analysis plus numeric factorization.
     * @param A Square matrix in CSC. Any sparsity pattern is allowed.
     * @return The factorization, invalid_structure if A is not square,
     *         singular_matrix if UMFPACK reports the matrix singular, or
     *         backend_failure if UMFPACK fails.
     */
    [[nodiscard]] static std::expected<std::unique_ptr<UmfpackLU>, Error>
    factorize(const UmfpackMatrix& A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::invalid_structure);
        }
        auto self = std::unique_ptr<UmfpackLU>(new UmfpackLU());
        self->store_structure(A);

        const auto v = A.view();
        const auto n = static_cast<std::int32_t>(v.rows);
        const int s = umfpack_di_symbolic(n, n, v.major_ptr, v.minor_idx, v.values,
                                          &self->symbolic_, self->control_, self->info_);
        if (s == UMFPACK_WARNING_singular_matrix) {
            // Structurally singular (for example an empty column): no numeric step.
            return std::unexpected(Error::singular_matrix);
        }
        if (s != UMFPACK_OK) {
            return std::unexpected(Error::backend_failure);
        }
        if (auto st = self->numeric(v); !st) {
            return std::unexpected(st.error());
        }
        return self;
    }

    /**
     * @brief Refactors with new values on the same sparsity pattern.
     *
     * Reuses the symbolic analysis. Fails with invalid_structure if the pattern
     * differs from the one used in factorize().
     */
    [[nodiscard]] std::expected<void, Error> refactor(const UmfpackMatrix& A) {
        if (!same_pattern(A)) {
            return std::unexpected(Error::invalid_structure);
        }
        return numeric(A.view());
    }

    /**
     * @brief Solves A x = b with the current numeric factors.
     * @param b Right-hand side, length n.
     * @return The solution x, or backend_failure if UMFPACK reports an error.
     */
    [[nodiscard]] std::expected<std::vector<double>, Error>
    solve(std::span<const double> b) const {
        if (b.size() != n_) {
            return std::unexpected(Error::invalid_structure);
        }
        std::vector<double> x(n_);
        const int s = umfpack_di_solve(UMFPACK_A, ptr_.data(), idx_.data(), val_.data(),
                                       x.data(), b.data(), numeric_, control_, info_);
        if (s != UMFPACK_OK) {
            return std::unexpected(Error::backend_failure);
        }
        return x;
    }

    /**
     * @brief Determinant of the factorized matrix, from UMFPACK's mantissa and base-10 exponent.
     * @return The determinant, or backend_failure if UMFPACK reports an error.
     */
    [[nodiscard]] std::expected<Determinant, Error> determinant() const {
        double mx = 0.0;
        double ex = 0.0;
        const int s = umfpack_di_get_determinant(&mx, &ex, numeric_, info_);
        if (s < 0) {
            return std::unexpected(Error::backend_failure);
        }
        return Determinant::from(mx, ex, DetBackend::sparse_umfpack);
    }

    /// @brief Destructor. Frees the symbolic and numeric factorizations.
    ~UmfpackLU() {
        umfpack_di_free_numeric(&numeric_);
        umfpack_di_free_symbolic(&symbolic_);
    }

    /// @brief Copy constructor is disabled: the factorization owns UMFPACK handles.
    UmfpackLU(const UmfpackLU&) = delete;
    /// @brief Copy assignment is disabled.
    UmfpackLU& operator=(const UmfpackLU&) = delete;
    /// @brief Move constructor is disabled: handles are tied to this object.
    UmfpackLU(UmfpackLU&&) = delete;
    /// @brief Move assignment is disabled.
    UmfpackLU& operator=(UmfpackLU&&) = delete;

private:
    /// @brief Default constructor: sets the UMFPACK default control values.
    UmfpackLU() {
        umfpack_di_defaults(control_);
    }

    /// Runs the numeric factorization for the given values.
    [[nodiscard]] std::expected<void, Error> numeric(const matrix::CompressedView<double, std::int32_t, matrix::Major::col>& v) {
        umfpack_di_free_numeric(&numeric_);
        // Keep the refinement copy in step with the factorized values.
        std::copy(v.values, v.values + v.nnz, val_.begin());
        const int s = umfpack_di_numeric(v.major_ptr, v.minor_idx, v.values, symbolic_,
                                         &numeric_, control_, info_);
        if (s == UMFPACK_WARNING_singular_matrix) {
            return std::unexpected(Error::singular_matrix);
        }
        if (s != UMFPACK_OK) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    /**
     * @brief Keeps a copy of the pattern, and of the values.
     *
     * UMFPACK's solve uses the original matrix for iterative refinement, so the
     * values must stay available. This is the one copy the binding makes, and
     * it costs nnz doubles. The factorization itself reads the Numina buffers
     * directly.
     */
    void store_structure(const UmfpackMatrix& A) {
        const auto v = A.view();
        n_ = v.rows;
        ptr_.assign(v.major_ptr, v.major_ptr + v.cols + 1);
        idx_.assign(v.minor_idx, v.minor_idx + v.nnz);
        val_.assign(v.values, v.values + v.nnz);
    }

    /// @brief True if A has the same sparsity pattern as the matrix already factorized.
    [[nodiscard]] bool same_pattern(const UmfpackMatrix& A) const {
        const auto v = A.view();
        return v.rows == n_ && v.cols == n_ &&
               std::equal(ptr_.begin(), ptr_.end(), v.major_ptr, v.major_ptr + v.cols + 1) &&
               std::equal(idx_.begin(), idx_.end(), v.minor_idx, v.minor_idx + v.nnz);
    }

    std::size_t n_ = 0; ///< Order of the matrix.
    std::vector<std::int32_t> ptr_; ///< Column pointers of the factorized matrix.
    std::vector<std::int32_t> idx_; ///< Row indices of the factorized matrix.
    std::vector<double> val_; ///< Values of the factorized matrix.
    void* symbolic_ = nullptr; ///< Opaque UMFPACK symbolic analysis handle.
    void* numeric_ = nullptr; ///< Opaque UMFPACK numeric factorization handle.
    double control_[UMFPACK_CONTROL]; ///< UMFPACK control parameters.
    /// @brief UMFPACK status information, written by the solve calls.
    mutable double info_[UMFPACK_INFO];  // written by umfpack_di_solve from a const method
};

} // namespace numina::linalg

#endif // NUMINA_BACKEND_UMFPACK_HPP
