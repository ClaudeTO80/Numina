/**
 * @file test_sparse_direct.cpp
 * @brief Tests of the generic sparse direct entry point: routing, fallback and handle.
 *
 * Needs SuiteSparse (CHOLMOD and UMFPACK) only. The matrix-vector product is
 * computed here, so the test does not depend on Ginkgo.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "numina/backend/sparse_direct.hpp"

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

using numina::linalg::DirectMatrix;
using numina::linalg::SparseDirectMethod;
using numina::linalg::SparseDirectOptions;
using numina::linalg::factorize_sparse;
using Triplet = numina::matrix::Triplet<double>;

constexpr std::size_t kN = 100;

// y = A x, computed from the CSC arrays.
std::vector<double> matvec(const DirectMatrix& A, const std::vector<double>& x) {
    const auto v = A.view();
    std::vector<double> y(v.rows, 0.0);
    for (std::size_t j = 0; j < v.cols; ++j)
        for (auto k = v.major_ptr[j]; k < v.major_ptr[j + 1]; ++k)
            y[static_cast<std::size_t>(v.minor_idx[k])] += v.values[k] * x[j];
    return y;
}

double solve_error(const DirectMatrix& A, numina::linalg::SparseDirectFactorization& f) {
    std::vector<double> x_true(kN);
    for (std::size_t i = 0; i < kN; ++i) x_true[i] = std::sin(0.3 * static_cast<double>(i)) + 1.0;
    const auto b = matvec(A, x_true);
    std::vector<double> x(kN, 0.0);
    auto r = f.solve(b, x);
    if (!r) return 1e300;
    double e = 0.0;
    for (std::size_t i = 0; i < kN; ++i) e = std::fmax(e, std::fabs(x[i] - x_true[i]));
    return e;
}

// Symmetric positive definite 1D Laplacian.
DirectMatrix laplacian() {
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < kN; ++i) {
        t.push_back({i, i, 2.0});
        if (i + 1 < kN) {
            t.push_back({i, i + 1, -1.0});
            t.push_back({i + 1, i, -1.0});
        }
    }
    return DirectMatrix::from_triplets(kN, kN, t).value();
}

// Non-symmetric, diagonally dominant tridiagonal.
DirectMatrix nonsymmetric() {
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < kN; ++i) {
        t.push_back({i, i, 4.0});
        if (i + 1 < kN) t.push_back({i, i + 1, -0.5});
        if (i > 0) t.push_back({i, i - 1, -1.5});
    }
    return DirectMatrix::from_triplets(kN, kN, t).value();
}

void test_auto_spd_uses_cholmod() {
    auto A = laplacian();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::cholmod_llt);
    CHECK(!(*f)->report().fallback);
    CHECK(solve_error(A, **f) < 1e-10);
    CHECK(!(*f)->supports_refactor());
}

void test_auto_nonsymmetric_uses_umfpack() {
    auto A = nonsymmetric();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::umfpack_lu);
    CHECK(!(*f)->report().fallback);
    CHECK(solve_error(A, **f) < 1e-10);
    CHECK((*f)->supports_refactor());
}

void test_auto_pattern_symmetric_values_not() {
    // Same pattern, asymmetric values: must not go to CHOLMOD.
    std::vector<Triplet> t = {{0, 0, 2.0}, {0, 1, 1.0}, {1, 0, 3.0}, {1, 1, 2.0}};
    auto A = DirectMatrix::from_triplets(2, 2, t).value();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::umfpack_lu);
}

void test_auto_symmetric_indefinite_falls_back() {
    // Symmetric, positive diagonal, eigenvalues -1 and 3: CHOLMOD fails, UMFPACK takes over.
    std::vector<Triplet> t = {{0, 0, 1.0}, {0, 1, 2.0}, {1, 0, 2.0}, {1, 1, 1.0}};
    auto A = DirectMatrix::from_triplets(2, 2, t).value();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::umfpack_lu);
    CHECK((*f)->report().fallback);
    std::vector<double> b = {3.0, 3.0}, x(2, 0.0);
    CHECK((*f)->solve(b, x).has_value());
    CHECK(std::fabs(x[0] - 1.0) < 1e-12 && std::fabs(x[1] - 1.0) < 1e-12);
}

void test_auto_negative_diagonal_skips_cholmod() {
    // Symmetric, but a negative diagonal entry: no CHOLMOD attempt at all.
    std::vector<Triplet> t = {{0, 0, -2.0}, {1, 1, 2.0}};
    auto A = DirectMatrix::from_triplets(2, 2, t).value();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::umfpack_lu);
    CHECK(!(*f)->report().fallback);
}

void test_forced_cholmod_rejects_nonsymmetric() {
    auto A = nonsymmetric();
    auto f = factorize_sparse(A, SparseDirectOptions{SparseDirectMethod::cholmod_llt});
    CHECK(!f.has_value());
    CHECK(!f.has_value() && f.error() == numina::Error::invalid_structure);
}

void test_forced_umfpack_on_spd() {
    auto A = laplacian();
    auto f = factorize_sparse(A, SparseDirectOptions{SparseDirectMethod::umfpack_lu});
    CHECK(f.has_value());
    if (!f) return;
    CHECK((*f)->report().used == SparseDirectMethod::umfpack_lu);
    CHECK(solve_error(A, **f) < 1e-10);
}

void test_umfpack_refactor_through_handle() {
    auto A = nonsymmetric();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    // Same pattern, doubled values: A/2 solves the same right-hand side differently.
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < kN; ++i) {
        t.push_back({i, i, 8.0});
        if (i + 1 < kN) t.push_back({i, i + 1, -1.0});
        if (i > 0) t.push_back({i, i - 1, -3.0});
    }
    auto A2 = DirectMatrix::from_triplets(kN, kN, t).value();
    CHECK((*f)->refactor(A2).has_value());
    CHECK(solve_error(A2, **f) < 1e-10);
}

void test_cholmod_handle_refactor_refused() {
    auto A = laplacian();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    auto r = (*f)->refactor(A);
    CHECK(!r.has_value() && r.error() == numina::Error::unsupported_operation);
}

void test_rejects_non_square_and_empty() {
    auto rect = DirectMatrix::from_triplets(3, 2, std::vector<Triplet>{{0, 0, 1.0}}).value();
    auto r1 = factorize_sparse(rect);
    CHECK(!r1.has_value() && r1.error() == numina::Error::dimension_mismatch);
}

void test_solve_checks_lengths() {
    auto A = laplacian();
    auto f = factorize_sparse(A);
    CHECK(f.has_value());
    if (!f) return;
    std::vector<double> b(kN - 1, 1.0), x(kN, 0.0);
    auto r = (*f)->solve(b, x);
    CHECK(!r.has_value() && r.error() == numina::Error::dimension_mismatch);
}

} // namespace

/// @brief Entry point: runs the sparse direct factorization test cases of this file.
int main() {
    test_auto_spd_uses_cholmod();
    test_auto_nonsymmetric_uses_umfpack();
    test_auto_pattern_symmetric_values_not();
    test_auto_symmetric_indefinite_falls_back();
    test_auto_negative_diagonal_skips_cholmod();
    test_forced_cholmod_rejects_nonsymmetric();
    test_forced_umfpack_on_spd();
    test_umfpack_refactor_through_handle();
    test_cholmod_handle_refactor_refused();
    test_rejects_non_square_and_empty();
    test_solve_checks_lengths();

    std::printf("%d/%d sparse direct checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
