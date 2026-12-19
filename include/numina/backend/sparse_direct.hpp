/**
 * @file sparse_direct.hpp
 * @brief Generic entry point for sparse direct factorization: analysis and dispatch.
 *
 * Two APIs coexist:
 *   - the specific one, CholmodCholesky and UmfpackLU in their own headers,
 *     called directly by whoever knows which backend is needed;
 *   - this generic one, factorize_sparse(), which analyzes the matrix, picks a
 *     backend and returns a handle that hides the choice behind a common
 *     interface.
 *
 * This layer only calls the specific classes; it does not duplicate their logic.
 *
 * Routing under SparseDirectMethod::automatic:
 *   1. symmetric values and positive diagonal -> try CHOLMOD (LLᵀ) on the upper
 *      triangle; if it fails with backend_failure (not positive definite), fall
 *      back to UMFPACK and report the fallback;
 *   2. anything else -> UMFPACK directly.
 *
 * Positive definiteness is not checked up front: the only reliable test is the
 * attempt, so the symmetric positive-diagonal test selects a candidate only.
 *
 * An explicit SparseDirectMethod::cholmod_llt request on a matrix that is not
 * symmetric is refused with invalid_structure. Without this check CHOLMOD would
 * silently factorize the upper triangle as if it were the whole matrix.
 */
#ifndef NUMINA_BACKEND_SPARSE_DIRECT_HPP
#define NUMINA_BACKEND_SPARSE_DIRECT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "numina/backend/suitesparse.hpp"
#include "numina/backend/umfpack.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/// Matrix type accepted by the generic entry point (CSC, int32, double).
using DirectMatrix = matrix::SparseMatrixCSC<double, std::int32_t>;

/// Backend selection. automatic runs the analysis described above.
enum class SparseDirectMethod : std::uint8_t {
    automatic,   ///< Analysis picks CHOLMOD or UMFPACK, with fallback.
    cholmod_llt, ///< Force CHOLMOD. Requires a symmetric matrix.
    umfpack_lu,  ///< Force UMFPACK (any square matrix).
};

/// Options of the generic entry point.
struct SparseDirectOptions {
    /// Backend to use. SparseDirectMethod::automatic routes as described in the header.
    SparseDirectMethod method = SparseDirectMethod::automatic;
};

/// What the entry point actually did, for reproducibility and debugging.
struct SparseDirectReport {
    /// Backend that holds the factorization.
    SparseDirectMethod used = SparseDirectMethod::umfpack_lu;
    /// True if automatic dispatch tried another backend first and it failed.
    bool fallback = false;
};

/**
 * @brief Common handle to a sparse factorization, whatever the backend.
 *
 * Solve writes into the caller's buffer, as the Krylov solvers do, so the
 * generic API does not allocate its output. The backend's own solve still
 * returns a vector internally, so one allocation per call remains until the
 * specific classes change.
 */
class SparseDirectFactorization {
public:
    /// @brief Destructor. Virtual, so that the factorization is released through the base pointer.
    virtual ~SparseDirectFactorization() = default;

    /// Backend and fallback information, fixed at factorization time.
    [[nodiscard]] virtual SparseDirectReport report() const noexcept = 0;

    /// True if refactor() is supported by the backend in use.
    [[nodiscard]] virtual bool supports_refactor() const noexcept = 0;

    /**
     * @brief Solves A x = b.
     * @param b Right-hand side, length n.
     * @param x Output, length n. Overwritten.
     * @return dimension_mismatch on wrong lengths, backend_failure on a backend error.
     */
    [[nodiscard]] virtual std::expected<void, Error>
    solve(std::span<const double> b, std::span<double> x) const = 0;

    /**
     * @brief Refactors with new values on the same pattern.
     *
     * Only UMFPACK supports it today. For the CHOLMOD handle this returns
     * unsupported_operation: the caller must factorize again.
     */
    [[nodiscard]] virtual std::expected<void, Error> refactor(const DirectMatrix& A) = 0;
};

namespace detail {

/// Structural facts about a square matrix, computed in O(nnz).
struct Structure {
    bool symmetric_pattern = false;
    bool symmetric_values = false;
    bool positive_diagonal = false;
};

/**
 * @brief Analyzes A with one row-major conversion, O(nnz) time and one allocation.
 *
 * The row-major copy has the same pointer and index arrays as the column-major
 * transpose of A. Comparing them with A's own arrays tests the pattern; the
 * values, read in the same order, test A = Aᵀ.
 */
inline Structure analyze(const DirectMatrix& A) {
    Structure s;
    const auto v = A.view();
    const std::size_t n = v.rows;
    if (n == 0 || v.cols != n) {
        return s;
    }
    const auto rows = A.convert<matrix::Major::row>();
    const auto r = rows.view();
    s.symmetric_pattern =
        std::equal(v.major_ptr, v.major_ptr + n + 1, r.major_ptr) &&
        std::equal(v.minor_idx, v.minor_idx + v.nnz, r.minor_idx);
    s.symmetric_values = s.symmetric_pattern &&
        std::equal(v.values, v.values + v.nnz, r.values);

    s.positive_diagonal = true;
    for (std::size_t j = 0; j < n; ++j) {
        bool found = false;
        for (auto k = v.major_ptr[j]; k < v.major_ptr[j + 1]; ++k) {
            if (static_cast<std::size_t>(v.minor_idx[k]) == j) {
                found = v.values[k] > 0.0;
                break;
            }
        }
        if (!found) {
            s.positive_diagonal = false;
            break;
        }
    }
    return s;
}

/// Upper triangle (row <= col) of A, in CSC, as CHOLMOD expects it.
inline std::expected<DirectMatrix, Error> upper_triangle(const DirectMatrix& A) {
    const auto v = A.view();
    std::vector<numina::matrix::Triplet<double>> t;
    t.reserve(v.nnz);
    for (std::size_t j = 0; j < v.cols; ++j) {
        for (auto k = v.major_ptr[j]; k < v.major_ptr[j + 1]; ++k) {
            const auto i = static_cast<std::size_t>(v.minor_idx[k]);
            if (i <= j) {
                t.push_back({i, j, v.values[k]});
            }
        }
    }
    return DirectMatrix::from_triplets(v.rows, v.cols, t);
}

/// Adapter over CholmodCholesky. Owns the factorization.
class CholmodHandle final : public SparseDirectFactorization {
public:
    CholmodHandle(std::unique_ptr<CholmodCholesky> f, std::size_t n, bool fallback)
        : f_(std::move(f)), n_(n), report_{SparseDirectMethod::cholmod_llt, fallback} {}

    [[nodiscard]] SparseDirectReport report() const noexcept override { return report_; }
    [[nodiscard]] bool supports_refactor() const noexcept override { return false; }

    [[nodiscard]] std::expected<void, Error>
    solve(std::span<const double> b, std::span<double> x) const override {
        if (b.size() != n_ || x.size() != n_) {
            return std::unexpected(Error::dimension_mismatch);
        }
        // CholmodCholesky::solve is not const; the factorization is not modified
        // in the logical sense, but the backend's workspace is.
        auto sol = f_->solve(b);
        if (!sol) {
            return std::unexpected(sol.error());
        }
        std::copy(sol->begin(), sol->end(), x.begin());
        return {};
    }

    [[nodiscard]] std::expected<void, Error> refactor(const DirectMatrix&) override {
        return std::unexpected(Error::unsupported_operation);
    }

private:
    std::unique_ptr<CholmodCholesky> f_;
    std::size_t n_;
    SparseDirectReport report_;
};

/// Adapter over UmfpackLU. Owns the factorization.
class UmfpackHandle final : public SparseDirectFactorization {
public:
    UmfpackHandle(std::unique_ptr<UmfpackLU> f, std::size_t n, bool fallback)
        : f_(std::move(f)), n_(n), report_{SparseDirectMethod::umfpack_lu, fallback} {}

    [[nodiscard]] SparseDirectReport report() const noexcept override { return report_; }
    [[nodiscard]] bool supports_refactor() const noexcept override { return true; }

    [[nodiscard]] std::expected<void, Error>
    solve(std::span<const double> b, std::span<double> x) const override {
        if (b.size() != n_ || x.size() != n_) {
            return std::unexpected(Error::dimension_mismatch);
        }
        auto sol = f_->solve(b);
        if (!sol) {
            return std::unexpected(sol.error());
        }
        std::copy(sol->begin(), sol->end(), x.begin());
        return {};
    }

    [[nodiscard]] std::expected<void, Error> refactor(const DirectMatrix& A) override {
        return f_->refactor(A);
    }

private:
    std::unique_ptr<UmfpackLU> f_;
    std::size_t n_;
    SparseDirectReport report_;
};

/// CHOLMOD factorization of the upper triangle of A.
inline std::expected<std::unique_ptr<SparseDirectFactorization>, Error>
make_cholmod(const DirectMatrix& A, bool fallback) {
    auto up = upper_triangle(A);
    if (!up) {
        return std::unexpected(up.error());
    }
    auto f = CholmodCholesky::factorize(*up);
    if (!f) {
        return std::unexpected(f.error());
    }
    return std::unique_ptr<SparseDirectFactorization>(
        std::make_unique<CholmodHandle>(std::move(*f), A.rows(), fallback));
}

/// UMFPACK factorization of A.
inline std::expected<std::unique_ptr<SparseDirectFactorization>, Error>
make_umfpack(const DirectMatrix& A, bool fallback) {
    auto f = UmfpackLU::factorize(A);
    if (!f) {
        return std::unexpected(f.error());
    }
    return std::unique_ptr<SparseDirectFactorization>(
        std::make_unique<UmfpackHandle>(std::move(*f), A.rows(), fallback));
}

} // namespace detail

/**
 * @brief Factorizes a square sparse matrix, choosing the backend according to opts.
 *
 * @param A    Square matrix in CSC. Not modified.
 * @param opts Backend selection. Default: automatic.
 * @return The handle, or:
 *         - dimension_mismatch if A is not square or is empty;
 *         - invalid_structure if cholmod_llt is requested on a non-symmetric matrix;
 *         - the backend's error otherwise (singular for UMFPACK, backend_failure).
 */
[[nodiscard]] inline std::expected<std::unique_ptr<SparseDirectFactorization>, Error>
factorize_sparse(const DirectMatrix& A, const SparseDirectOptions& opts = {}) {
    if (A.rows() != A.cols() || A.rows() == 0) {
        return std::unexpected(Error::dimension_mismatch);
    }
    switch (opts.method) {
        case SparseDirectMethod::umfpack_lu:
            return detail::make_umfpack(A, false);
        case SparseDirectMethod::cholmod_llt: {
            if (!detail::analyze(A).symmetric_values) {
                return std::unexpected(Error::invalid_structure);
            }
            return detail::make_cholmod(A, false);
        }
        case SparseDirectMethod::automatic:
            break;
    }

    const auto s = detail::analyze(A);
    if (s.symmetric_values && s.positive_diagonal) {
        auto chol = detail::make_cholmod(A, false);
        if (chol || chol.error() != Error::backend_failure) {
            return chol;
        }
        // Symmetric with a positive diagonal but not positive definite: UMFPACK.
        return detail::make_umfpack(A, true);
    }
    return detail::make_umfpack(A, false);
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_SPARSE_DIRECT_HPP
