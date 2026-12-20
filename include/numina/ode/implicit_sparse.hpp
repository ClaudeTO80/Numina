/**
 * @file implicit_sparse.hpp
 * @brief SDIRK integrator for stiff systems with a sparse Jacobian (UMFPACK linear algebra).
 *
 * Same step logic as integrate_implicit() (implicit.hpp), with two differences:
 *  - the Jacobian is estimated over a column coloring of the sparsity pattern.
 *    Columns that share no row are perturbed together, so the cost of a rebuild
 *    is one evaluation of f per color, not one per component. The pattern must
 *    contain every nonzero of the Jacobian; the diagonal is added internally;
 *  - the Newton matrix I - h*gamma*J has the same pattern at every step, so it
 *    is factored by UMFPACK's refactor(), which reuses the symbolic analysis.
 *
 * The solve allocates the solution vector inside the UMFPACK binding, once per
 * Newton iteration; this is a known cost of the binding, not of the method.
 *
 * Requires SuiteSparse (umfpack.h), like backend/umfpack.hpp.
 */
#ifndef NUMINA_ODE_IMPLICIT_SPARSE_HPP
#define NUMINA_ODE_IMPLICIT_SPARSE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "numina/backend/umfpack.hpp"
#include "numina/error.hpp"
#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/implicit.hpp"
#include "numina/ode/tableau.hpp"

namespace numina::ode {

namespace detail {

/**
 * @brief Linear-algebra policy of the sparse driver: colored Jacobian and UMFPACK.
 *
 * Use: construct, call init() with the Jacobian pattern, then pass it to sdirk_run().
 * Not movable: it owns UMFPACK handles through a unique_ptr.
 */
class SparseNewton {
public:
    using Matrix = linalg::UmfpackMatrix;

    /**
     * @brief Builds the augmented pattern, the column coloring and the Newton matrix.
     * @param pattern Square CSC matrix whose nonzeros are the Jacobian's; values are ignored.
     * @return invalid_structure if the pattern is not square or has an index out of range.
     */
    [[nodiscard]] std::expected<void, Error> init(const Matrix& pattern) {
        if (pattern.rows() != pattern.cols()) {
            return std::unexpected(Error::invalid_structure);
        }
        n_ = pattern.rows();
        const auto v = pattern.view();

        // Augmented pattern: each column holds its input rows plus the diagonal, sorted.
        std::vector<std::vector<std::int32_t>> rows_of_col(n_);
        for (std::size_t j = 0; j < n_; ++j) {
            auto& r = rows_of_col[j];
            for (std::int32_t p = v.major_ptr[j]; p < v.major_ptr[j + 1]; ++p) {
                const auto i = v.minor_idx[p];
                if (i < 0 || static_cast<std::size_t>(i) >= n_) {
                    return std::unexpected(Error::invalid_structure);
                }
                r.push_back(i);
            }
            r.push_back(static_cast<std::int32_t>(j));
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }

        // Greedy coloring: columns that share a row get different colors, so the
        // columns of one color can be perturbed together without mixing.
        std::vector<std::vector<std::size_t>> cols_of_row(n_);
        for (std::size_t j = 0; j < n_; ++j) {
            for (auto i : rows_of_col[j]) {
                cols_of_row[static_cast<std::size_t>(i)].push_back(j);
            }
        }
        constexpr std::size_t none = static_cast<std::size_t>(-1);
        std::vector<std::size_t> color(n_, none), forbidden(n_, none);
        std::size_t ncolors = 0;
        for (std::size_t j = 0; j < n_; ++j) {
            for (auto i : rows_of_col[j]) {
                for (auto k : cols_of_row[static_cast<std::size_t>(i)]) {
                    if (color[k] != none) {
                        forbidden[color[k]] = j;  // stamp: j is unique per iteration
                    }
                }
            }
            std::size_t c = 0;
            while (forbidden[c] == j) {
                ++c;
            }
            color[j] = c;
            ncolors = std::max(ncolors, c + 1);
        }
        groups_.assign(ncolors, {});
        for (std::size_t j = 0; j < n_; ++j) {
            groups_[color[j]].push_back(j);
        }

        // CSC arrays of the Newton matrix, and the position of each diagonal entry.
        std::vector<std::int32_t> ptr(n_ + 1, 0), idx;
        diag_pos_.assign(n_, 0);
        for (std::size_t j = 0; j < n_; ++j) {
            for (auto i : rows_of_col[j]) {
                if (static_cast<std::size_t>(i) == j) {
                    diag_pos_[j] = idx.size();
                }
                idx.push_back(i);
            }
            ptr[j + 1] = static_cast<std::int32_t>(idx.size());
        }
        const std::size_t nnz = idx.size();
        jv_.assign(nnz, 0.0);
        mv_.assign(nnz, 0.0);
        row_idx_ = idx;
        col_ptr_ = ptr;
        dj_.assign(n_, 0.0);
        yp_.assign(n_, 0.0);
        fcol_.assign(n_, 0.0);

        const std::vector<double> zero(nnz, 0.0);
        auto made = Matrix::from_compressed(n_, n_, std::span<const std::int32_t>(col_ptr_),
                                            std::span<const std::int32_t>(row_idx_),
                                            std::span<const double>(zero));
        if (!made) {
            return std::unexpected(made.error());
        }
        mat_ = std::make_unique<Matrix>(std::move(*made));
        return {};
    }

    /// Jacobian at (t, y) by colored forward differences: one evaluation of f per color.
    template <class Eval>
    void build_jacobian(Eval& fc, double t, std::span<const double> y, std::span<const double> f0) {
        std::copy(y.begin(), y.end(), yp_.begin());
        for (const auto& group : groups_) {
            for (auto j : group) {
                yp_[j] = y[j] + fd_step(y[j]);
                dj_[j] = yp_[j] - y[j];  // exact increment after rounding
            }
            fc(t, std::span<const double>(yp_), std::span<double>(fcol_));
            for (auto j : group) {
                for (std::int32_t p = col_ptr_[j]; p < col_ptr_[j + 1]; ++p) {
                    const auto i = static_cast<std::size_t>(row_idx_[p]);
                    jv_[p] = (fcol_[i] - f0[i]) / dj_[j];
                }
            }
            for (auto j : group) {
                yp_[j] = y[j];
            }
        }
    }

    /// Forms M = I - hg*J on the fixed pattern and factors it (refactor after the first time).
    bool factor(double hg) {
        for (std::size_t p = 0; p < jv_.size(); ++p) {
            mv_[p] = -hg * jv_[p];
        }
        for (std::size_t j = 0; j < n_; ++j) {
            mv_[diag_pos_[j]] += 1.0;
        }
        if (!mat_->update_values(std::span<const double>(mv_)).has_value()) {
            return false;
        }
        if (!lu_) {
            auto f = linalg::UmfpackLU::factorize(*mat_);
            if (!f) {
                return false;
            }
            lu_ = std::move(*f);
            return true;
        }
        return lu_->refactor(*mat_).has_value();
    }

    /// Solves M x = rhs with the current factors, overwriting rhs.
    bool solve(std::span<double> rhs) {
        if (!lu_) {
            return false;
        }
        auto x = lu_->solve(std::span<const double>(rhs.data(), rhs.size()));
        if (!x) {
            return false;
        }
        std::copy(x->begin(), x->end(), rhs.begin());
        return true;
    }

private:
    std::size_t n_ = 0;
    std::vector<std::int32_t> col_ptr_, row_idx_;
    std::vector<std::size_t> diag_pos_;
    std::vector<std::vector<std::size_t>> groups_;
    std::vector<double> jv_, mv_, dj_, yp_, fcol_;
    std::unique_ptr<Matrix> mat_;
    std::unique_ptr<linalg::UmfpackLU> lu_;
};

}  // namespace detail

/**
 * @brief Adaptive SDIRK integration of y' = f(t, y) for a sparse Jacobian, with UMFPACK.
 *
 * @param jac_pattern Square CSC matrix with the sparsity pattern of df/dy (values ignored).
 * @return The accepted points, or an Error: the errors of integrate_implicit(), plus
 *         dimension_mismatch if the pattern size differs from y0, invalid_structure if
 *         the pattern is not square.
 */
template <std::size_t S, class F>
[[nodiscard]] std::expected<Solution, Error>
integrate_implicit_sparse(const Tableau<S>& tab, F&& f, double t0, double tf,
                          std::span<const double> y0, const linalg::UmfpackMatrix& jac_pattern,
                          const Options& opt = {}) {
    if (auto ok = detail::validate_implicit(tab, y0, t0, tf, opt); !ok) {
        return std::unexpected(ok.error());
    }
    if (jac_pattern.rows() != y0.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    detail::SparseNewton lin;
    if (auto ok = lin.init(jac_pattern); !ok) {
        return std::unexpected(ok.error());
    }
    return detail::sdirk_run(tab, std::forward<F>(f), t0, tf, y0, opt, lin);
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_IMPLICIT_SPARSE_HPP
