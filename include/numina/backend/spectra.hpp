/**
 * @file spectra.hpp
 * @brief Partial eigenproblems on Numina storage, computed by the Spectra library.
 *
 * Spectra computes a few eigenvalues of a large matrix with Krylov methods (implicitly
 * restarted Lanczos and Arnoldi). It works only through matrix-vector products, so the
 * matrix is never factorized and its full spectrum is never computed. The operators in
 * this file read the Numina buffers directly:
 *   - dense matrices through an Eigen map with the leading dimension, with no copy;
 *   - compressed sparse matrices (CSR and CSC) through their index arrays, with no copy.
 * Only the results are written into new Numina matrices.
 *
 * Three entry points:
 *   - symmetric_sparse_eigen:  real symmetric sparse matrix, SymEigsSolver (Lanczos);
 *   - general_dense_eigen:     real nonsymmetric dense matrix, GenEigsSolver (Arnoldi);
 *   - general_sparse_eigen:    real nonsymmetric sparse matrix, GenEigsSolver (Arnoldi).
 *
 * For small matrices, or when the whole spectrum is needed, the dense LAPACK routines
 * in lapack.hpp are the better choice. Measured, one thread, best of 3: a symmetric
 * sparse matrix with n = 3000 and 38738 nonzeros, k = 5 largest magnitude, took 0.030 s
 * with Spectra against 2.28 s for the full dense symmetric spectrum. A dense
 * nonsymmetric matrix with n = 800, k = 5, took 0.62 s with Spectra against 0.39 s for
 * the full LAPACK geev: for that dense case the full routine is the faster one.
 *
 * Subspace size of the nonsymmetric solver. A small Arnoldi subspace can report success
 * with eigenvalues that are not the dominant ones: Spectra checks convergence of the
 * Ritz values it has, not of the whole spectrum. Measured on random dense matrices
 * (largest_magnitude, compared with the full LAPACK spectrum):
 *   - n = 40,  k = 4: ncv = 9 gave 25 non-dominant results in 200 matrices and 2
 *     backend errors; ncv = 16 gave 0 and 0; ncv = 32 gave 0 and 0;
 *   - n = 60,  k = 2: ncv = 5 gave 44 non-dominant in 100; ncv = 16 gave 3 and 3
 *     errors; ncv = 24 gave 1; ncv = 32 gave 0;
 *   - n = 60,  k = 8: ncv = 17 gave 4 non-dominant in 100; ncv = 24 and 32 gave 0.
 * The default is therefore min(n, max(32, 4k)). The rule for k above 8 is an
 * extrapolation, not measured. The symmetric solver showed no failure with 2k + 1 on
 * 100 random sparse matrices (n = 120, k = 4, both largest_magnitude and
 * largest_algebraic), so its default is smaller.
 *
 * Not implemented: shift-and-invert. Without it, the smallest eigenvalues in magnitude
 * converge slowly, and the smallest_* selections can fail with backend_failure when the
 * iteration limit is reached.
 *
 * Failure mapping:
 *   - non-square matrix                       -> dimension_mismatch
 *   - k or ncv outside the valid range, or a bad option -> invalid_option
 *   - solver not converged for k eigenvalues  -> backend_failure
 *   - allocation failure                      -> allocation_failed
 *
 * Elements are float or double. LP64 index arithmetic, as elsewhere in Numina.
 * Requires Eigen (3.4 tested) and Spectra (1.2 tested), both header-only.
 */
#ifndef NUMINA_BACKEND_SPECTRA_HPP
#define NUMINA_BACKEND_SPECTRA_HPP

#include <Eigen/Core>
#include <Spectra/GenEigsSolver.h>
#include <Spectra/SymEigsSolver.h>
#include <Spectra/Util/CompInfo.h>
#include <Spectra/Util/SelectionRule.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <limits>
#include <new>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/// Eigenvalues of a real symmetric matrix. Column j of vectors belongs to values[j].
template <typename T>
struct PartialSymmetricEigen {
    std::vector<T> values;             ///< Selected eigenvalues, ascending.
    matrix::DenseMatrix<T> vectors;    ///< Orthonormal eigenvectors, n by k, one per column.
};

/**
 * @brief Eigenvalues of a real nonsymmetric matrix. Column j of vectors belongs to values[j].
 *
 * The eigenvalues are complex. They are sorted by real part, then by imaginary part,
 * both ascending. The eigenvectors are the right eigenvectors, A v = lambda v.
 */
template <typename T>
struct PartialGeneralEigen {
    std::vector<std::complex<T>> values;               ///< Selected eigenvalues, sorted.
    matrix::DenseMatrix<std::complex<T>> vectors;      ///< Right eigenvectors, n by k, one per column.
};

/**
 * @brief Eigenvalues selected from a symmetric matrix.
 */
enum class SymSelection : std::uint8_t {
    largest_magnitude,  ///< Largest |lambda|.
    largest_algebraic,  ///< Largest lambda, counting the sign.
    smallest_algebraic, ///< Smallest lambda, counting the sign.
    smallest_magnitude, ///< Smallest |lambda|. Slow without shift-and-invert.
};

/**
 * @brief Eigenvalues selected from a nonsymmetric matrix.
 */
enum class GenSelection : std::uint8_t {
    largest_magnitude,  ///< Largest |lambda|.
    smallest_magnitude, ///< Smallest |lambda|. Slow without shift-and-invert.
    largest_real,       ///< Largest real part.
    smallest_real,      ///< Smallest real part.
    largest_imag,       ///< Largest imaginary part in magnitude.
    smallest_imag,      ///< Smallest imaginary part in magnitude.
};

/**
 * @brief Tuning parameters of the Krylov iteration.
 */
struct PartialEigenOptions {
    /// Dimension of the Krylov subspace. 0 selects a default: min(n, 2k + 1) for the
    /// symmetric solver, and min(n, max(32, 4k)) for the general one. A given value must
    /// satisfy k < ncv <= n for the symmetric solver, and k + 2 <= ncv <= n for the
    /// general one. The general default is larger on purpose: see the file header.
    std::size_t ncv = 0;
    /// Maximum number of restarts. Must be at least 1.
    std::size_t max_iters = 1000;
    /// Relative accuracy of the Ritz values. 0 selects the machine epsilon of the
    /// element type. Must not be negative.
    double tolerance = 0.0;
};

namespace detail {

/// Maps a symmetric selection onto Spectra's sort rule.
[[nodiscard]] inline Spectra::SortRule to_sort_rule(SymSelection s) noexcept {
    switch (s) {
        case SymSelection::largest_magnitude:  return Spectra::SortRule::LargestMagn;
        case SymSelection::largest_algebraic:  return Spectra::SortRule::LargestAlge;
        case SymSelection::smallest_algebraic: return Spectra::SortRule::SmallestAlge;
        case SymSelection::smallest_magnitude: return Spectra::SortRule::SmallestMagn;
    }
    return Spectra::SortRule::LargestMagn;
}

/// Maps a general selection onto Spectra's sort rule.
[[nodiscard]] inline Spectra::SortRule to_sort_rule(GenSelection s) noexcept {
    switch (s) {
        case GenSelection::largest_magnitude:  return Spectra::SortRule::LargestMagn;
        case GenSelection::smallest_magnitude: return Spectra::SortRule::SmallestMagn;
        case GenSelection::largest_real:       return Spectra::SortRule::LargestReal;
        case GenSelection::smallest_real:      return Spectra::SortRule::SmallestReal;
        case GenSelection::largest_imag:       return Spectra::SortRule::LargestImag;
        case GenSelection::smallest_imag:      return Spectra::SortRule::SmallestImag;
    }
    return Spectra::SortRule::LargestMagn;
}

/**
 * @brief Matrix-vector product on a column-major dense block, read in place.
 *
 * The block is an n by n matrix with leading dimension lda. The product is computed
 * by Eigen on a map of the Numina buffer, so no element is copied.
 */
template <typename T>
class DenseOperator {
public:
    /// Element type, as Spectra requires of an operator.
    using Scalar = T;

    /// Wraps the n by n block at data with leading dimension lda. Does not copy.
    DenseOperator(const T* data, std::size_t n, std::size_t lda) noexcept
        : data_(data), n_(n), lda_(lda) {}

    /// Number of rows, n.
    [[nodiscard]] Eigen::Index rows() const noexcept { return static_cast<Eigen::Index>(n_); }
    /// Number of columns, n.
    [[nodiscard]] Eigen::Index cols() const noexcept { return static_cast<Eigen::Index>(n_); }

    /// y = A x. x and y have n entries each and must not overlap.
    void perform_op(const T* x_in, T* y_out) const {
        using Stride = Eigen::OuterStride<>;
        const auto n = static_cast<Eigen::Index>(n_);
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0, Stride>
            A(data_, n, n, Stride(static_cast<Eigen::Index>(lda_)));
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> x(x_in, n);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> y(y_out, n);
        y.noalias() = A * x;
    }

private:
    const T* data_;
    std::size_t n_;
    std::size_t lda_;
};

/**
 * @brief Matrix-vector product on a compressed sparse matrix, read in place.
 *
 * CSR (row-major) accumulates each row. CSC (column-major) scatters each column into
 * the output. Both read the index arrays of the Numina matrix directly.
 */
template <typename T, typename I, matrix::Major M>
class SparseOperator {
public:
    /// Element type, as Spectra requires of an operator.
    using Scalar = T;

    /// Reads the index and value arrays of A. A must outlive the operator and is not copied.
    explicit SparseOperator(const matrix::CompressedMatrix<T, I, M>& A) noexcept
        : ptr_(A.major_ptr()), idx_(A.minor_idx()), val_(A.values()),
          rows_(A.rows()), cols_(A.cols()) {}

    /// Number of rows of the matrix.
    [[nodiscard]] Eigen::Index rows() const noexcept { return static_cast<Eigen::Index>(rows_); }
    /// Number of columns of the matrix.
    [[nodiscard]] Eigen::Index cols() const noexcept { return static_cast<Eigen::Index>(cols_); }

    /// y = A x. x has cols() entries and y has rows() entries; they must not overlap.
    void perform_op(const T* x, T* y) const {
        if constexpr (M == matrix::Major::row) {
            for (std::size_t i = 0; i < rows_; ++i) {
                T acc = T(0);
                const auto end = static_cast<std::size_t>(ptr_[i + 1]);
                for (auto p = static_cast<std::size_t>(ptr_[i]); p < end; ++p) {
                    acc += val_[p] * x[static_cast<std::size_t>(idx_[p])];
                }
                y[i] = acc;
            }
        } else {
            std::fill_n(y, rows_, T(0));
            for (std::size_t j = 0; j < cols_; ++j) {
                const T xj = x[j];
                const auto end = static_cast<std::size_t>(ptr_[j + 1]);
                for (auto p = static_cast<std::size_t>(ptr_[j]); p < end; ++p) {
                    y[static_cast<std::size_t>(idx_[p])] += val_[p] * xj;
                }
            }
        }
    }

private:
    const I* ptr_;
    const I* idx_;
    const T* val_;
    std::size_t rows_;
    std::size_t cols_;
};

/// Checks the options shared by the three entry points.
[[nodiscard]] inline std::expected<void, Error> check_common(const PartialEigenOptions& opt) {
    // The negated comparison also rejects a NaN tolerance.
    if (opt.max_iters < 1 || !(opt.tolerance >= 0.0)) {
        return std::unexpected(Error::invalid_option);
    }
    return {};
}

/// Resolves the Ritz tolerance for the element type.
template <typename T>
[[nodiscard]] T resolve_tolerance(const PartialEigenOptions& opt) noexcept {
    return opt.tolerance > 0.0 ? static_cast<T>(opt.tolerance) : std::numeric_limits<T>::epsilon();
}

/// Runs SymEigsSolver on op and returns the k selected eigenpairs, ascending.
template <typename T, typename Op>
[[nodiscard]] std::expected<PartialSymmetricEigen<T>, Error>
run_symmetric(Op& op, std::size_t n, std::size_t k, SymSelection sel,
              const PartialEigenOptions& opt) {
    if (auto ok = check_common(opt); !ok) return std::unexpected(ok.error());
    if (k < 1 || k >= n) return std::unexpected(Error::invalid_option);
    const std::size_t ncv = opt.ncv == 0 ? std::min<std::size_t>(n, 2 * k + 1) : opt.ncv;
    if (ncv <= k || ncv > n) return std::unexpected(Error::invalid_option);

    try {
        Spectra::SymEigsSolver<Op> eigs(op, static_cast<Eigen::Index>(k),
                                        static_cast<Eigen::Index>(ncv));
        eigs.init();
        const Eigen::Index nconv =
            eigs.compute(to_sort_rule(sel), static_cast<Eigen::Index>(opt.max_iters),
                         resolve_tolerance<T>(opt), Spectra::SortRule::LargestAlge);
        if (eigs.info() != Spectra::CompInfo::Successful || static_cast<std::size_t>(nconv) != k) {
            return std::unexpected(Error::backend_failure);
        }

        const Eigen::Matrix<T, Eigen::Dynamic, 1> evals = eigs.eigenvalues();
        const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> evecs = eigs.eigenvectors();

        // Sort ascending, carrying the vectors along.
        std::vector<std::size_t> perm(k);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
            return evals[static_cast<Eigen::Index>(a)] < evals[static_cast<Eigen::Index>(b)];
        });

        PartialSymmetricEigen<T> out;
        out.values.resize(k);
        for (std::size_t j = 0; j < k; ++j) {
            out.values[j] = evals[static_cast<Eigen::Index>(perm[j])];
        }
        if (auto r = out.vectors.resize(n, k); !r) return std::unexpected(r.error());
        for (std::size_t c = 0; c < k; ++c) {
            for (std::size_t i = 0; i < n; ++i) {
                out.vectors(i, c) = evecs(static_cast<Eigen::Index>(i),
                                          static_cast<Eigen::Index>(perm[c]));
            }
        }
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(Error::allocation_failed);
    } catch (const std::exception&) {
        return std::unexpected(Error::backend_failure);
    }
}

/// Runs GenEigsSolver on op and returns the k selected right eigenpairs, sorted.
template <typename T, typename Op>
[[nodiscard]] std::expected<PartialGeneralEigen<T>, Error>
run_general(Op& op, std::size_t n, std::size_t k, GenSelection sel,
            const PartialEigenOptions& opt) {
    if (auto ok = check_common(opt); !ok) return std::unexpected(ok.error());
    if (k < 1 || k + 2 > n) return std::unexpected(Error::invalid_option);
    // Default 32 (or 4k beyond k = 8): a subspace of 2k + 1 returned eigenvalues that
    // were not the dominant ones while still reporting convergence. See the file header.
    const std::size_t ncv = opt.ncv == 0
        ? std::min<std::size_t>(n, std::max<std::size_t>(32, 4 * k))
        : opt.ncv;
    if (ncv < k + 2 || ncv > n) return std::unexpected(Error::invalid_option);

    using Complex = std::complex<T>;
    try {
        Spectra::GenEigsSolver<Op> eigs(op, static_cast<Eigen::Index>(k),
                                        static_cast<Eigen::Index>(ncv));
        eigs.init();
        const Eigen::Index nconv =
            eigs.compute(to_sort_rule(sel), static_cast<Eigen::Index>(opt.max_iters),
                         resolve_tolerance<T>(opt), Spectra::SortRule::LargestMagn);
        if (eigs.info() != Spectra::CompInfo::Successful || static_cast<std::size_t>(nconv) != k) {
            return std::unexpected(Error::backend_failure);
        }

        const Eigen::Matrix<Complex, Eigen::Dynamic, 1> evals = eigs.eigenvalues();
        const Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic> evecs = eigs.eigenvectors();

        // Sort by real part, then imaginary part, both ascending.
        std::vector<std::size_t> perm(k);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
            const Complex la = evals[static_cast<Eigen::Index>(a)];
            const Complex lb = evals[static_cast<Eigen::Index>(b)];
            if (la.real() != lb.real()) return la.real() < lb.real();
            return la.imag() < lb.imag();
        });

        PartialGeneralEigen<T> out;
        out.values.resize(k);
        for (std::size_t j = 0; j < k; ++j) {
            out.values[j] = evals[static_cast<Eigen::Index>(perm[j])];
        }
        if (auto r = out.vectors.resize(n, k); !r) return std::unexpected(r.error());
        for (std::size_t c = 0; c < k; ++c) {
            for (std::size_t i = 0; i < n; ++i) {
                out.vectors(i, c) = evecs(static_cast<Eigen::Index>(i),
                                          static_cast<Eigen::Index>(perm[c]));
            }
        }
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(Error::allocation_failed);
    } catch (const std::exception&) {
        return std::unexpected(Error::backend_failure);
    }
}

} // namespace detail

/**
 * @brief Computes k eigenpairs of a real symmetric sparse matrix.
 *
 * Uses the Lanczos method (Spectra SymEigsSolver). The matrix must be symmetric; only
 * its values are read, the symmetry is not checked. A is not modified.
 *
 * @tparam T float or double.
 * @tparam I Index type of the compressed matrix.
 * @tparam M Major direction (CSR or CSC). The result does not depend on it.
 * @param A Square sparse matrix, symmetric.
 * @param k Number of eigenpairs to compute. Must satisfy 1 <= k < n.
 * @param sel Which eigenvalues to select.
 * @param opt Tuning parameters.
 * @return The eigenvalues in ascending order and their eigenvectors, or an Error as
 *         described in the file header.
 */
template <typename T, typename I, matrix::Major M>
[[nodiscard]] std::expected<PartialSymmetricEigen<T>, Error>
symmetric_sparse_eigen(const matrix::CompressedMatrix<T, I, M>& A, std::size_t k,
                       SymSelection sel, const PartialEigenOptions& opt = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Spectra entry points take float or double");
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    detail::SparseOperator<T, I, M> op(A);
    return detail::run_symmetric<T>(op, A.rows(), k, sel, opt);
}

/**
 * @brief Computes k right eigenpairs of a real nonsymmetric dense matrix.
 *
 * Uses the Arnoldi method (Spectra GenEigsSolver). A is read in place through its
 * leading dimension and is not modified.
 *
 * @tparam T float or double.
 * @param A Square dense matrix.
 * @param k Number of eigenpairs to compute. Must satisfy 1 <= k <= n - 2.
 * @param sel Which eigenvalues to select.
 * @param opt Tuning parameters.
 * @return The selected eigenvalues, sorted by real then imaginary part, with their
 *         right eigenvectors, or an Error as described in the file header.
 */
template <typename T>
[[nodiscard]] std::expected<PartialGeneralEigen<T>, Error>
general_dense_eigen(const matrix::DenseMatrix<T>& A, std::size_t k, GenSelection sel,
                    const PartialEigenOptions& opt = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Spectra entry points take float or double");
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    detail::DenseOperator<T> op(bA->data, A.rows(), static_cast<std::size_t>(bA->lda));
    return detail::run_general<T>(op, A.rows(), k, sel, opt);
}

/**
 * @brief Computes k right eigenpairs of a real nonsymmetric sparse matrix.
 *
 * Uses the Arnoldi method (Spectra GenEigsSolver). A is not modified.
 *
 * @tparam T float or double.
 * @tparam I Index type of the compressed matrix.
 * @tparam M Major direction (CSR or CSC). The result does not depend on it.
 * @param A Square sparse matrix.
 * @param k Number of eigenpairs to compute. Must satisfy 1 <= k <= n - 2.
 * @param sel Which eigenvalues to select.
 * @param opt Tuning parameters.
 * @return The selected eigenvalues, sorted by real then imaginary part, with their
 *         right eigenvectors, or an Error as described in the file header.
 */
template <typename T, typename I, matrix::Major M>
[[nodiscard]] std::expected<PartialGeneralEigen<T>, Error>
general_sparse_eigen(const matrix::CompressedMatrix<T, I, M>& A, std::size_t k,
                     GenSelection sel, const PartialEigenOptions& opt = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Spectra entry points take float or double");
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    detail::SparseOperator<T, I, M> op(A);
    return detail::run_general<T>(op, A.rows(), k, sel, opt);
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_SPECTRA_HPP
