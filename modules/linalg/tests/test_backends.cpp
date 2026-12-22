/**
 * @file test_backends.cpp
 * @brief Integration tests for the Ginkgo and CHOLMOD bindings.
 *
 * The main test is cross-backend. Ginkgo computes b = A x_true on the full
 * symmetric matrix, and CHOLMOD solves A x = b on its upper triangle, then the
 * test checks that x_true is recovered. Both backends see the same Numina
 * matrix, so a mismatch points at a binding, not at the mathematics.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <ginkgo/ginkgo.hpp>

#include "numina/backend/ginkgo.hpp"
#include "numina/backend/ginkgo_solvers.hpp"
#include "numina/backend/suitesparse.hpp"
#include "numina/backend/umfpack.hpp"
#include "numina/sparse_matrix.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

using numina::matrix::SparseMatrixCSR;
using numina::matrix::SparseMatrixCSC;
using Triplet = numina::matrix::Triplet<double>;

constexpr std::size_t kN = 200;

// Symmetric positive definite 1D Laplacian, full (both triangles).
std::vector<Triplet> laplacian_full() {
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < kN; ++i) {
        t.push_back({i, i, 2.0});
        if (i + 1 < kN) {
            t.push_back({i, i + 1, -1.0});
            t.push_back({i + 1, i, -1.0});
        }
    }
    return t;
}

// Upper triangle only (row <= col), the form CHOLMOD expects.
std::vector<Triplet> upper_part(const std::vector<Triplet>& full) {
    std::vector<Triplet> up;
    for (const Triplet& t : full)
        if (t.row <= t.col) up.push_back(t);
    return up;
}

void test_cross_backend_solve() {
    auto exec = gko::ReferenceExecutor::create();

    // 1. Full symmetric matrix in CSR, for Ginkgo.
    auto full = laplacian_full();
    auto A_csr = SparseMatrixCSR<double>::from_triplets(kN, kN, full).value();
    CHECK(A_csr.validate().has_value());

    // 2. Known solution, and b = A x_true computed by Ginkgo through a zero-copy binding.
    std::vector<double> x_true(kN), b(kN, 0.0);
    for (std::size_t i = 0; i < kN; ++i) x_true[i] = std::sin(0.1 * static_cast<double>(i));

    auto A_gko = numina::linalg::bind_csr(exec, A_csr);
    CHECK(A_gko.has_value());
    if (!A_gko) return;
    auto x_gko = numina::linalg::bind_vector(exec, std::span<double>(x_true));
    auto b_gko = numina::linalg::bind_vector(exec, std::span<double>(b));
    CHECK(x_gko.has_value() && b_gko.has_value());
    if (!x_gko || !b_gko) return;
    numina::linalg::apply_vector((*A_gko).get(), (*x_gko).get(), (*b_gko).get());

    // 3. Upper triangle in CSC, for CHOLMOD.
    auto up = SparseMatrixCSC<double>::from_triplets(kN, kN, upper_part(full)).value();
    CHECK(up.validate().has_value());
    auto fac = numina::linalg::CholmodCholesky::factorize(up);
    CHECK(fac.has_value());
    if (!fac) return;

    // 4. Solve and compare with the known solution.
    auto x = (*fac)->solve(b);
    CHECK(x.has_value());
    if (!x) return;
    double max_err = 0.0;
    for (std::size_t i = 0; i < kN; ++i)
        max_err = std::fmax(max_err, std::fabs((*x)[i] - x_true[i]));
    std::printf("cross-backend max |x - x_true| = %.3e\n", max_err);
    CHECK(max_err < 1e-10);
}

void test_cholmod_rejects_lower_entries() {
    // Entry (1,0) is below the diagonal: CHOLMOD would ignore it, so we refuse.
    std::vector<Triplet> t = {{0, 0, 2.0}, {1, 0, -1.0}, {1, 1, 2.0}};
    auto M = SparseMatrixCSC<double>::from_triplets(2, 2, t).value();
    auto fac = numina::linalg::CholmodCholesky::factorize(M);
    CHECK(!fac.has_value());
    CHECK(fac.error() == numina::Error::invalid_structure);
}

void test_cholmod_rejects_not_positive_definite() {
    std::vector<Triplet> t = {{0, 0, -1.0}, {0, 1, 0.0}, {1, 1, 2.0}};
    auto M = SparseMatrixCSC<double>::from_triplets(2, 2, t).value();
    auto fac = numina::linalg::CholmodCholesky::factorize(M);
    CHECK(!fac.has_value());
    CHECK(fac.error() == numina::Error::backend_failure);
}

void test_cholmod_rhs_size_checked() {
    auto up = SparseMatrixCSC<double>::from_triplets(
        2, 2, std::vector<Triplet>{{0, 0, 2.0}, {1, 1, 2.0}}).value();
    auto fac = numina::linalg::CholmodCholesky::factorize(up);
    CHECK(fac.has_value());
    if (!fac) return;
    std::vector<double> wrong(3, 1.0);
    auto x = (*fac)->solve(wrong);
    CHECK(!x.has_value());
    CHECK(x.error() == numina::Error::invalid_structure);
}

// Non-symmetric convection-diffusion-like tridiagonal matrix (diagonally dominant).
std::vector<Triplet> nonsymmetric_full(double scale = 1.0) {
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < kN; ++i) {
        t.push_back({i, i, scale * 4.0});
        if (i + 1 < kN) t.push_back({i, i + 1, scale * -0.5});
        if (i > 0)      t.push_back({i, i - 1, scale * -1.5});
    }
    return t;
}

void test_umfpack_nonsymmetric_matches_ginkgo() {
    auto exec = gko::ReferenceExecutor::create();
    auto full = nonsymmetric_full();

    auto A_csr = SparseMatrixCSR<double>::from_triplets(kN, kN, full).value();
    std::vector<double> x_true(kN), b(kN, 0.0);
    for (std::size_t i = 0; i < kN; ++i) x_true[i] = std::cos(0.05 * static_cast<double>(i)) + 1.0;

    auto A_gko = numina::linalg::bind_csr(exec, A_csr);
    auto x_gko = numina::linalg::bind_vector(exec, std::span<double>(x_true));
    auto b_gko = numina::linalg::bind_vector(exec, std::span<double>(b));
    CHECK(A_gko.has_value() && x_gko.has_value() && b_gko.has_value());
    if (!A_gko || !x_gko || !b_gko) return;
    numina::linalg::apply_vector((*A_gko).get(), (*x_gko).get(), (*b_gko).get());

    auto A_csc = SparseMatrixCSC<double>::from_triplets(kN, kN, full).value();
    auto lu = numina::linalg::UmfpackLU::factorize(A_csc);
    CHECK(lu.has_value());
    if (!lu) return;
    auto x = (*lu)->solve(b);
    CHECK(x.has_value());
    if (!x) return;
    double max_err = 0.0;
    for (std::size_t i = 0; i < kN; ++i)
        max_err = std::fmax(max_err, std::fabs((*x)[i] - x_true[i]));
    std::printf("UMFPACK non-symmetric max |x - x_true| = %.3e\n", max_err);
    CHECK(max_err < 1e-10);
}

void test_umfpack_refactor_reuses_pattern() {
    auto exec = gko::ReferenceExecutor::create();
    auto A_csc = SparseMatrixCSC<double>::from_triplets(kN, kN, nonsymmetric_full(1.0)).value();
    auto lu = numina::linalg::UmfpackLU::factorize(A_csc);
    CHECK(lu.has_value());
    if (!lu) return;

    // New values, same pattern: 2A. Then 2A x = b must give x = x_true / 2.
    std::vector<double> x_true(kN, 1.0), b2(kN, 0.0);
    auto A2_csr = SparseMatrixCSR<double>::from_triplets(kN, kN, nonsymmetric_full(2.0)).value();
    auto A2_gko = numina::linalg::bind_csr(exec, A2_csr);
    CHECK(A2_gko.has_value());
    if (!A2_gko) return;
    auto x_gko = numina::linalg::bind_vector(exec, std::span<double>(x_true));
    auto b_gko = numina::linalg::bind_vector(exec, std::span<double>(b2));
    if (!x_gko || !b_gko) return;
    numina::linalg::apply_vector((*A2_gko).get(), (*x_gko).get(), (*b_gko).get());

    auto A2_csc = SparseMatrixCSC<double>::from_triplets(kN, kN, nonsymmetric_full(2.0)).value();
    CHECK((*lu)->refactor(A2_csc).has_value());
    auto x = (*lu)->solve(b2);
    CHECK(x.has_value());
    if (!x) return;
    double max_err = 0.0;
    for (std::size_t i = 0; i < kN; ++i)
        max_err = std::fmax(max_err, std::fabs((*x)[i] - 1.0));
    std::printf("UMFPACK refactor (same pattern) max |x - 1| = %.3e\n", max_err);
    CHECK(max_err < 1e-10);

    // A different pattern must be refused, not silently refactored.
    auto other = SparseMatrixCSC<double>::from_triplets(kN, kN,
        std::vector<Triplet>{{0, 0, 1.0}, {kN - 1, kN - 1, 1.0}}).value();
    auto r = (*lu)->refactor(other);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::invalid_structure);
}

void test_umfpack_rejects_non_square_and_singular() {
    auto rect = SparseMatrixCSC<double>::from_triplets(3, 2,
        std::vector<Triplet>{{0, 0, 1.0}, {1, 1, 1.0}}).value();
    auto r1 = numina::linalg::UmfpackLU::factorize(rect);
    CHECK(!r1.has_value());
    CHECK(r1.error() == numina::Error::invalid_structure);

    // All-zero 2x2 is singular.
    auto zero = SparseMatrixCSC<double>::from_triplets(2, 2, std::vector<Triplet>{}).value();
    auto r2 = numina::linalg::UmfpackLU::factorize(zero);
    CHECK(!r2.has_value());
    CHECK(r2.error() == numina::Error::singular_matrix);
}

} // namespace

// b = A x_true, computed by Ginkgo's own apply, so that the Krylov tests do not
// reuse the arithmetic of the solver they check.
/// @brief Builds the right-hand side A*x_true for a known solution.
std::vector<double> rhs_for(const SparseMatrixCSR<double>& A, const std::vector<double>& x_true) {
    auto exec = gko::ReferenceExecutor::create();
    std::vector<double> b(A.rows(), 0.0);
    auto A_gko = numina::linalg::bind_csr(exec, A);
    auto x_gko = numina::linalg::bind_const_vector(exec, std::span<const double>(x_true));
    auto b_gko = numina::linalg::bind_vector(exec, std::span<double>(b));
    CHECK(A_gko.has_value() && x_gko.has_value() && b_gko.has_value());
    if (A_gko && x_gko && b_gko) numina::linalg::apply_vector((*A_gko).get(), (*x_gko).get(), (*b_gko).get());
    return b;
}

/// @brief Largest absolute error between x and the reference solution.
double max_error(const std::vector<double>& x, const std::vector<double>& x_true) {
    double e = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) e = std::fmax(e, std::fabs(x[i] - x_true[i]));
    return e;
}

/// @brief Checks that a non-symmetric Krylov method converges to the known solution.
void test_krylov_nonsymmetric(numina::linalg::KrylovMethod method, const char* name) {
    auto exec = gko::ReferenceExecutor::create();
    auto A = SparseMatrixCSR<double>::from_triplets(kN, kN, nonsymmetric_full()).value();
    std::vector<double> x_true(kN);
    // Broadband solution: a smooth one lies in a small Krylov subspace and hides the iterations.
    for (std::size_t i = 0; i < kN; ++i) x_true[i] = std::sin(0.37 * static_cast<double>(i * i) + 0.1 * static_cast<double>(i));
    const auto b = rhs_for(A, x_true);

    std::vector<double> x(kN, 0.0);
    const numina::linalg::KrylovOptions opts{.max_iters = 500, .reduction = 1e-12,
                                              .gmres_krylov_dim = 50};
    auto r = numina::linalg::solve_krylov(method, exec, A, std::span<const double>(b),
                                           std::span<double>(x), opts);
    CHECK(r.has_value());
    if (!r) return;
    CHECK(r->converged);
    const double err = max_error(x, x_true);
    std::printf("%s non-symmetric: %zu iterations, max |x - x_true| = %.3e\n",
                name, r->iterations, err);
    CHECK(err < 1e-8);
}

/// @brief Checks that conjugate gradients solve a symmetric positive definite system.
void test_cg_spd() {
    auto exec = gko::ReferenceExecutor::create();
    auto A = SparseMatrixCSR<double>::from_triplets(kN, kN, laplacian_full()).value();
    std::vector<double> x_true(kN);
    // Broadband solution, as above.
    for (std::size_t i = 0; i < kN; ++i) x_true[i] = std::sin(0.37 * static_cast<double>(i * i) + 0.1 * static_cast<double>(i));
    const auto b = rhs_for(A, x_true);

    std::vector<double> x(kN, 0.0);
    const numina::linalg::KrylovOptions opts{.max_iters = 2000, .reduction = 1e-12};
    auto r = numina::linalg::solve_krylov(numina::linalg::KrylovMethod::cg, exec, A,
                                           std::span<const double>(b), std::span<double>(x), opts);
    CHECK(r.has_value());
    if (!r) return;
    CHECK(r->converged);
    const double err = max_error(x, x_true);
    std::printf("CG SPD: %zu iterations, max |x - x_true| = %.3e\n", r->iterations, err);
    CHECK(err < 1e-8);
}

/// @brief Checks that a Krylov method reports non-convergence when it runs out of iterations.
void test_krylov_reports_non_convergence() {
    auto exec = gko::ReferenceExecutor::create();
    auto A = SparseMatrixCSR<double>::from_triplets(kN, kN, nonsymmetric_full()).value();
    const std::vector<double> b(kN, 1.0);
    std::vector<double> x(kN, 0.0);
    const numina::linalg::KrylovOptions opts{.max_iters = 2, .reduction = 1e-12};
    auto r = numina::linalg::solve_krylov(numina::linalg::KrylovMethod::bicgstab, exec, A,
                                           std::span<const double>(b), std::span<double>(x), opts);
    // Hitting max_iters is a normal return, not an error: the report says so.
    CHECK(r.has_value());
    if (!r) return;
    CHECK(!r->converged);
    CHECK(r->iterations <= 2);
}

/// @brief Checks that the Krylov solvers reject invalid input.
void test_krylov_rejects_bad_input() {
    auto exec = gko::ReferenceExecutor::create();
    auto square = SparseMatrixCSR<double>::from_triplets(kN, kN, nonsymmetric_full()).value();
    auto rect = SparseMatrixCSR<double>::from_triplets(kN, kN + 1, nonsymmetric_full()).value();
    const std::vector<double> b(kN, 1.0), b_short(kN - 1, 1.0);
    std::vector<double> x(kN, 0.0), x_rect(kN + 1, 0.0);
    using numina::linalg::KrylovMethod;
    using numina::linalg::solve_krylov;

    auto non_square = solve_krylov(KrylovMethod::gmres, exec, rect, std::span<const double>(b),
                                   std::span<double>(x_rect));
    CHECK(!non_square.has_value() && non_square.error() == numina::Error::dimension_mismatch);

    auto short_rhs = solve_krylov(KrylovMethod::gmres, exec, square, std::span<const double>(b_short),
                                  std::span<double>(x));
    CHECK(!short_rhs.has_value() && short_rhs.error() == numina::Error::dimension_mismatch);

    const numina::linalg::KrylovOptions no_iters{.max_iters = 0};
    auto zero_iters = solve_krylov(KrylovMethod::cg, exec, square, std::span<const double>(b),
                                   std::span<double>(x), no_iters);
    CHECK(!zero_iters.has_value() && zero_iters.error() == numina::Error::invalid_option);
}

/// @brief Entry point: runs the backend test cases of this file.
int main() {
    test_cross_backend_solve();
    test_krylov_nonsymmetric(numina::linalg::KrylovMethod::gmres, "GMRES(50)");
    test_krylov_nonsymmetric(numina::linalg::KrylovMethod::bicgstab, "BiCGSTAB");
    test_cg_spd();
    test_krylov_reports_non_convergence();
    test_krylov_rejects_bad_input();
    test_cholmod_rejects_lower_entries();
    test_cholmod_rejects_not_positive_definite();
    test_cholmod_rhs_size_checked();
    test_umfpack_nonsymmetric_matches_ginkgo();
    test_umfpack_refactor_reuses_pattern();
    test_umfpack_rejects_non_square_and_singular();

    std::printf("%d/%d backend checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
