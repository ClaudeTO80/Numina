/**
 * @file ginkgo_solvers.hpp
 * @brief Krylov solvers on Numina storage, executed by Ginkgo.
 *
 * The matrix and both vectors are bound with the zero-copy bindings of
 * ginkgo.hpp, so the solver reads A and b and writes x in the Numina buffers.
 * The Jacobi preconditioner is built by Ginkgo and owns its own inverse
 * diagonal: this is the only allocation that is not part of the storage.
 *
 * x is used as the initial guess. Convergence is read from Ginkgo's
 * convergence logger, not inferred from the return of apply(): a solver that
 * stops at max_iters returns normally with converged == false.
 *
 * Lifetime: A, b and x must outlive the call. The Krylov workspace is allocated
 * inside each call; reuse across right-hand sides is a later step.
 */
#ifndef NUMINA_BACKEND_GINKGO_SOLVERS_HPP
#define NUMINA_BACKEND_GINKGO_SOLVERS_HPP

#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <memory>
#include <span>
#include <type_traits>

#include <ginkgo/ginkgo.hpp>

#include "numina/backend/ginkgo.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/// Krylov method to use. CG needs a symmetric positive definite matrix.
enum class KrylovMethod : std::uint8_t {
    cg,       ///< Conjugate gradient, for SPD matrices.
    bicgstab, ///< BiCGSTAB, for general square matrices.
    gmres,    ///< GMRES(m), for general square matrices.
};

/// Stopping and tuning parameters.
struct KrylovOptions {
    /// Maximum number of iterations. Must be at least 1.
    std::size_t max_iters = 1000;
    /// Stop when ||r|| <= reduction * ||b||. Must be positive.
    double reduction = 1e-10;
    /// Restart length m of GMRES(m). Must be at least 1; ignored by other methods.
    std::size_t gmres_krylov_dim = 100;
};

/// Outcome of a solve that ran without a backend error.
struct KrylovReport {
    /// True if the residual reached the requested reduction.
    bool converged = false;
    /// Number of iterations performed.
    std::size_t iterations = 0;
};

namespace detail {

/// Stops after max_iters iterations.
[[nodiscard]] inline std::shared_ptr<const gko::stop::CriterionFactory>
iteration_criterion(std::shared_ptr<const gko::Executor> exec, std::size_t max_iters) {
    return gko::stop::Iteration::build().with_max_iters(max_iters).on(exec);
}

/// Stops when ||r|| <= reduction * ||b||.
template <typename T>
[[nodiscard]] std::shared_ptr<const gko::stop::CriterionFactory>
residual_criterion(std::shared_ptr<const gko::Executor> exec, double reduction) {
    return gko::stop::ResidualNorm<T>::build()
        .with_reduction_factor(static_cast<gko::remove_complex<T>>(reduction))
        .with_baseline(gko::stop::mode::rhs_norm)
        .on(exec);
}

} // namespace detail

/**
 * @brief Solves A x = b with a Krylov method and a Jacobi preconditioner.
 * @param method Krylov method.
 * @param exec   Executor on which the Numina buffers reside.
 * @param A      Square CSR matrix; must outlive the call.
 * @param b      Right-hand side, length A.rows(). T is deduced from A only, so a
 *                 std::vector converts to the span implicitly.
 * @param x      Initial guess on input, solution on output, length A.cols().
 * @param opts   Stopping and tuning parameters.
 * @return The convergence report, or:
 *         - dimension_mismatch if A is not square or b or x has the wrong length;
 *         - invalid_option if max_iters, reduction or gmres_krylov_dim is out of range;
 *         - copy_detected if a binding copied its data;
 *         - backend_failure if Ginkgo rejected the problem (for example a zero
 *           diagonal entry in the Jacobi preconditioner).
 */
template <typename T, typename I>
[[nodiscard]] std::expected<KrylovReport, Error>
solve_krylov(KrylovMethod method, std::shared_ptr<const gko::Executor> exec,
             const matrix::SparseMatrixCSR<T, I>& A,
             std::span<const std::type_identity_t<T>> b,
             std::span<std::type_identity_t<T>> x,
             const KrylovOptions& opts = {}) {
    if (A.rows() != A.cols() || b.size() != A.rows() || x.size() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (opts.max_iters == 0 || opts.gmres_krylov_dim == 0 || !(opts.reduction > 0.0)) {
        return std::unexpected(Error::invalid_option);
    }

    auto A_bind = bind_csr(exec, A);
    if (!A_bind) return std::unexpected(A_bind.error());
    auto b_bind = bind_const_vector(exec, b);
    if (!b_bind) return std::unexpected(b_bind.error());
    auto x_bind = bind_vector(exec, x);
    if (!x_bind) return std::unexpected(x_bind.error());

    std::shared_ptr<const gko::LinOp> system = std::move(*A_bind);
    std::shared_ptr<const gko::log::Convergence<T>> conv = gko::log::Convergence<T>::create();

    try {
        std::shared_ptr<const gko::LinOpFactory> jacobi =
            gko::preconditioner::Jacobi<T, I>::build().on(exec);

        std::unique_ptr<gko::LinOp> solver;
        switch (method) {
            case KrylovMethod::cg: {
                auto factory = gko::solver::Cg<T>::build()
                    .with_criteria(detail::iteration_criterion(exec, opts.max_iters),
                                   detail::residual_criterion<T>(exec, opts.reduction))
                    .with_preconditioner(jacobi)
                    .on(exec);
                solver = factory->generate(system);
                break;
            }
            case KrylovMethod::bicgstab: {
                auto factory = gko::solver::Bicgstab<T>::build()
                    .with_criteria(detail::iteration_criterion(exec, opts.max_iters),
                                   detail::residual_criterion<T>(exec, opts.reduction))
                    .with_preconditioner(jacobi)
                    .on(exec);
                solver = factory->generate(system);
                break;
            }
            case KrylovMethod::gmres: {
                auto factory = gko::solver::Gmres<T>::build()
                    .with_criteria(detail::iteration_criterion(exec, opts.max_iters),
                                   detail::residual_criterion<T>(exec, opts.reduction))
                    .with_preconditioner(jacobi)
                    .with_krylov_dim(opts.gmres_krylov_dim)
                    .on(exec);
                solver = factory->generate(system);
                break;
            }
        }

        solver->add_logger(conv);
        apply_vector(solver.get(), b_bind->get(), x_bind->get());
    } catch (const std::exception&) {
        return std::unexpected(Error::backend_failure);
    }

    return KrylovReport{conv->has_converged(), conv->get_num_iterations()};
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_GINKGO_SOLVERS_HPP
