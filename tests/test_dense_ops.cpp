/**
 * @file test_dense_ops.cpp
 * @brief Tests for the BLIS (CBLAS) and LAPACKE dense wrappers.
 *
 * Every BLAS result is compared with a naive reference loop written here, not
 * with the library under test. Factorizations are verified through their
 * residuals, and eigendecompositions through A v = lambda v and the
 * orthonormality of V. Sizes are chosen so that the padded leading dimension
 * differs from the number of rows, which exercises the padding path.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/backend/blas.hpp"
#include "numina/backend/lapack.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

using numina::DenseMatrix;
using numina::Error;
using numina::backend::Op;

// Builds an r x c matrix with entries uniform in [-1, 1].
template <typename T>
DenseMatrix<T> random_matrix(std::size_t r, std::size_t c, std::mt19937& rng) {
    DenseMatrix<T> M;
    if (!M.resize(r, c)) {
        std::fprintf(stderr, "resize failed\n");
        std::exit(EXIT_FAILURE);
    }
    std::uniform_real_distribution<T> dist(T(-1), T(1));
    for (std::size_t j = 0; j < c; ++j)
        for (std::size_t i = 0; i < r; ++i)
            M(i, j) = dist(rng);
    return M;
}

template <typename T>
double max_abs(const DenseMatrix<T>& M) {
    double m = 0.0;
    for (std::size_t j = 0; j < M.cols(); ++j)
        for (std::size_t i = 0; i < M.rows(); ++i)
            m = std::max(m, std::abs(static_cast<double>(M(i, j))));
    return m;
}

template <typename T>
double max_abs_diff(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
    double m = 0.0;
    for (std::size_t j = 0; j < a.cols(); ++j)
        for (std::size_t i = 0; i < a.rows(); ++i)
            m = std::max(m, std::abs(static_cast<double>(a(i, j)) -
                                     static_cast<double>(b(i, j))));
    return m;
}

// Logical element of op(M): transposed if requested.
template <typename T>
T op_at(const DenseMatrix<T>& M, Op op, std::size_t i, std::size_t j) {
    return op == Op::none ? M(i, j) : M(j, i);
}

// Tolerance per precision for sums of length k with entries in [-1, 1].
template <typename T>
constexpr double tol(std::size_t k) {
    return (std::is_same_v<T, double> ? 1e-13 : 1e-5) * static_cast<double>(k + 1);
}

// ---------------------------------------------------------------------------
// BLAS
// ---------------------------------------------------------------------------

template <typename T>
void test_gemm(std::mt19937& rng) {
    struct Shape { std::size_t m, n, k; };
    const Shape shapes[] = {{13, 7, 5}, {9, 17, 12}, {1, 1, 1}, {0, 4, 3}, {33, 31, 30}};
    const Op ops[] = {Op::none, Op::transpose};
    const T alpha = T(0.7), beta = T(-0.3);

    for (const Shape& s : shapes) {
        for (Op opA : ops) {
            for (Op opB : ops) {
                // Stored shapes such that op(A) is m x k and op(B) is k x n.
                DenseMatrix<T> A = (opA == Op::none) ? random_matrix<T>(s.m, s.k, rng)
                                                     : random_matrix<T>(s.k, s.m, rng);
                DenseMatrix<T> B = (opB == Op::none) ? random_matrix<T>(s.k, s.n, rng)
                                                     : random_matrix<T>(s.n, s.k, rng);
                DenseMatrix<T> C = random_matrix<T>(s.m, s.n, rng);
                DenseMatrix<T> ref = C.clone();

                for (std::size_t i = 0; i < s.m; ++i)
                    for (std::size_t j = 0; j < s.n; ++j) {
                        double acc = 0.0;
                        for (std::size_t p = 0; p < s.k; ++p)
                            acc += static_cast<double>(op_at(A, opA, i, p)) *
                                   static_cast<double>(op_at(B, opB, p, j));
                        ref(i, j) = static_cast<T>(static_cast<double>(alpha) * acc +
                                                   static_cast<double>(beta) * C(i, j));
                    }

                auto r = numina::backend::gemm(opA, opB, alpha, A, B, beta, C);
                CHECK(r.has_value());
                if (s.m > 0 && s.n > 0) {
                    CHECK(max_abs_diff(C, ref) <= tol<T>(s.k) * (1.0 + max_abs(ref)));
                }
            }
        }
    }

    // Padding really happens for the 13-row shape (lda > rows).
    DenseMatrix<T> P = random_matrix<T>(13, 7, rng);
    CHECK(P.lda() != P.rows());
}

template <typename T>
void test_gemm_errors(std::mt19937& rng) {
    DenseMatrix<T> A = random_matrix<T>(6, 6, rng);
    DenseMatrix<T> B = random_matrix<T>(6, 6, rng);
    DenseMatrix<T> C = random_matrix<T>(6, 6, rng);

    // Output shares storage with an input: same object, rejected before the call.
    auto alias = numina::backend::gemm(Op::none, Op::none, T(1), A, B, T(0), A);
    CHECK(!alias.has_value() && alias.error() == Error::aliased_operands);

    // Output of the wrong shape.
    DenseMatrix<T> Cbad = random_matrix<T>(6, 5, rng);
    auto shape = numina::backend::gemm(Op::none, Op::none, T(1), A, B, T(0), Cbad);
    CHECK(!shape.has_value() && shape.error() == Error::dimension_mismatch);

    // Inner dimensions disagree: A is 6x6, B is 4x6.
    DenseMatrix<T> B4 = random_matrix<T>(4, 6, rng);
    auto inner = numina::backend::gemm(Op::none, Op::none, T(1), A, B4, T(0), C);
    CHECK(!inner.has_value() && inner.error() == Error::dimension_mismatch);
}

template <typename T>
void test_gemv(std::mt19937& rng) {
    const std::size_t m = 11, n = 6; // A is m x n, lda padded to a cache line
    DenseMatrix<T> A = random_matrix<T>(m, n, rng);
    CHECK(A.lda() != A.rows());

    for (Op op : {Op::none, Op::transpose}) {
        const std::size_t xs = (op == Op::none) ? n : m;
        const std::size_t ys = (op == Op::none) ? m : n;
        std::uniform_real_distribution<T> dist(T(-1), T(1));
        std::vector<T> x(xs), y(ys);
        for (auto& v : x) v = dist(rng);
        for (auto& v : y) v = dist(rng);
        std::vector<T> ref = y;

        for (std::size_t i = 0; i < ys; ++i) {
            double acc = 0.0;
            for (std::size_t p = 0; p < xs; ++p)
                acc += static_cast<double>(op_at(A, op, i, p)) * static_cast<double>(x[p]);
            ref[i] = static_cast<T>(0.5 * acc + 0.25 * static_cast<double>(y[i]));
        }

        auto r = numina::backend::gemv(op, T(0.5), A, std::span<const T>(x), T(0.25),
                                       std::span<T>(y));
        CHECK(r.has_value());
        double worst = 0.0;
        for (std::size_t i = 0; i < ys; ++i)
            worst = std::max(worst, std::abs(static_cast<double>(y[i]) -
                                             static_cast<double>(ref[i])));
        CHECK(worst <= tol<T>(xs));
    }

    // Wrong vector length.
    std::vector<T> short_x(n - 1, T(1)), y(m, T(0));
    auto bad = numina::backend::gemv(Op::none, T(1), A, std::span<const T>(short_x), T(0),
                                     std::span<T>(y));
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);

    // x and y in the same storage: square matrix, one vector used as both.
    DenseMatrix<T> S = random_matrix<T>(5, 5, rng);
    std::vector<T> v(5, T(1));
    auto alias = numina::backend::gemv(Op::none, T(1), S, std::span<const T>(v), T(0),
                                       std::span<T>(v));
    CHECK(!alias.has_value() && alias.error() == Error::aliased_operands);
}

template <typename T>
void test_axpy(std::mt19937& rng) {
    std::uniform_real_distribution<T> dist(T(-1), T(1));
    std::vector<T> x(37), y(37);
    for (auto& v : x) v = dist(rng);
    for (auto& v : y) v = dist(rng);
    std::vector<T> ref(y.size());
    for (std::size_t i = 0; i < y.size(); ++i)
        ref[i] = static_cast<T>(0.9 * static_cast<double>(x[i]) + static_cast<double>(y[i]));

    auto r = numina::backend::axpy(T(0.9), std::span<const T>(x), std::span<T>(y));
    CHECK(r.has_value());
    double worst = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i)
        worst = std::max(worst, std::abs(static_cast<double>(y[i]) - static_cast<double>(ref[i])));
    CHECK(worst <= tol<T>(1));

    std::vector<T> longer(38, T(1));
    auto bad = numina::backend::axpy(T(1), std::span<const T>(x), std::span<T>(longer));
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);
}

// ---------------------------------------------------------------------------
// LAPACKE
// ---------------------------------------------------------------------------

// Residual A X - B, relative to the norms involved. A0 is the original matrix.
template <typename T>
double solve_residual(const DenseMatrix<T>& A0, const DenseMatrix<T>& X, const DenseMatrix<T>& B0) {
    double worst = 0.0;
    for (std::size_t i = 0; i < A0.rows(); ++i)
        for (std::size_t c = 0; c < B0.cols(); ++c) {
            double acc = 0.0;
            for (std::size_t p = 0; p < A0.cols(); ++p)
                acc += static_cast<double>(A0(i, p)) * static_cast<double>(X(p, c));
            worst = std::max(worst, std::abs(acc - static_cast<double>(B0(i, c))));
        }
    const double scale = max_abs(A0) * max_abs(X) + max_abs(B0);
    return worst / scale;
}

template <typename T>
void test_lu(std::mt19937& rng) {
    const std::size_t n = 50, nrhs = 3;
    DenseMatrix<T> A = random_matrix<T>(n, n, rng);
    for (std::size_t i = 0; i < n; ++i) // diagonal dominance: well conditioned
        A(i, i) += static_cast<T>(n);
    DenseMatrix<T> A0 = A.clone();
    DenseMatrix<T> B = random_matrix<T>(n, nrhs, rng);

    auto lu = numina::backend::LUFactorization<T>::factorize(std::move(A));
    CHECK(lu.has_value());
    if (!lu) return;
    CHECK(lu->size() == n);

    DenseMatrix<T> X = B.clone();
    auto s = lu->solve(X);
    CHECK(s.has_value());
    CHECK(solve_residual(A0, X, B) < (std::is_same_v<T, double> ? 1e-12 : 1e-4));

    DenseMatrix<T> wrong = random_matrix<T>(n - 1, nrhs, rng);
    auto bad = lu->solve(wrong);
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);

    // A zero matrix is singular: the first pivot is exactly zero.
    DenseMatrix<T> Z;
    CHECK(Z.resize(4, 4).has_value());
    auto sing = numina::backend::LUFactorization<T>::factorize(std::move(Z));
    CHECK(!sing.has_value() && sing.error() == Error::singular_matrix);

    // Non-square input.
    DenseMatrix<T> R = random_matrix<T>(3, 4, rng);
    auto rect = numina::backend::LUFactorization<T>::factorize(std::move(R));
    CHECK(!rect.has_value() && rect.error() == Error::dimension_mismatch);
}

template <typename T>
void test_cholesky(std::mt19937& rng) {
    const std::size_t n = 40, nrhs = 2;
    // Symmetric positive definite: M = Bᵀ B + n I, computed naively.
    DenseMatrix<T> G = random_matrix<T>(n, n, rng);
    DenseMatrix<T> M;
    CHECK(M.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(G(p, i)) * static_cast<double>(G(p, j));
            M(i, j) = static_cast<T>(acc + (i == j ? static_cast<double>(n) : 0.0));
        }
    DenseMatrix<T> M0 = M.clone();

    // Poison the upper triangle: the factorization must read the lower one only.
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < j; ++i)
            M(i, j) = static_cast<T>(12345.0);

    DenseMatrix<T> B = random_matrix<T>(n, nrhs, rng);
    auto ch = numina::backend::CholeskyFactorization<T>::factorize(std::move(M));
    CHECK(ch.has_value());
    if (!ch) return;

    DenseMatrix<T> X = B.clone();
    CHECK(ch->solve(X).has_value());
    CHECK(solve_residual(M0, X, B) < (std::is_same_v<T, double> ? 1e-12 : 1e-4));

    // Not positive definite: diag(1, -1).
    DenseMatrix<T> ind;
    CHECK(ind.resize(2, 2).has_value());
    ind(0, 0) = T(1);
    ind(1, 1) = T(-1);
    auto bad = numina::backend::CholeskyFactorization<T>::factorize(std::move(ind));
    CHECK(!bad.has_value() && bad.error() == Error::backend_failure);
}

template <typename T>
void test_eigen(std::mt19937& rng) {
    const std::size_t n = 30;
    DenseMatrix<T> G = random_matrix<T>(n, n, rng);
    DenseMatrix<T> S;
    CHECK(S.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            S(i, j) = static_cast<T>(0.5 * (static_cast<double>(G(i, j)) +
                                            static_cast<double>(G(j, i))));
    DenseMatrix<T> S0 = S.clone();

    auto eig = numina::backend::symmetric_eigen<T>(std::move(S));
    CHECK(eig.has_value());
    if (!eig) return;

    const auto& w = eig->values;
    const auto& V = eig->vectors;
    CHECK(w.size() == n);
    CHECK(std::is_sorted(w.begin(), w.end()));

    // A v_i = lambda_i v_i
    const double ev_tol = std::is_same_v<T, double> ? 1e-11 : 1e-4;
    double worst_res = 0.0;
    for (std::size_t c = 0; c < n; ++c)
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(S0(i, p)) * static_cast<double>(V(p, c));
            worst_res = std::max(worst_res,
                                 std::abs(acc - static_cast<double>(w[c]) *
                                                    static_cast<double>(V(i, c))));
        }
    CHECK(worst_res <= ev_tol * (1.0 + max_abs(S0)));

    // Vᵀ V = I
    double worst_orth = 0.0;
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(V(p, a)) * static_cast<double>(V(p, b));
            worst_orth = std::max(worst_orth, std::abs(acc - (a == b ? 1.0 : 0.0)));
        }
    CHECK(worst_orth <= ev_tol);

    // Known spectrum: diagonal input returns its entries sorted.
    DenseMatrix<T> D;
    CHECK(D.resize(3, 3).has_value());
    D(0, 0) = T(3); D(1, 1) = T(1); D(2, 2) = T(2);
    auto dd = numina::backend::symmetric_eigen<T>(std::move(D));
    CHECK(dd.has_value());
    if (dd) {
        CHECK(std::abs(dd->values[0] - T(1)) < T(1e-6));
        CHECK(std::abs(dd->values[1] - T(2)) < T(1e-6));
        CHECK(std::abs(dd->values[2] - T(3)) < T(1e-6));
    }

    DenseMatrix<T> R = random_matrix<T>(3, 4, rng);
    auto rect = numina::backend::symmetric_eigen<T>(std::move(R));
    CHECK(!rect.has_value() && rect.error() == Error::dimension_mismatch);
}

// ---------------------------------------------------------------------------
// Zero-copy: the pointers handed to the libraries are the Numina buffers.
// ---------------------------------------------------------------------------
void test_zero_copy() {
    DenseMatrix<double> A;
    CHECK(A.resize(13, 7).has_value());
    auto bm = A.to_blas();
    CHECK(bm.has_value());
    CHECK(bm->data == A.data());
    CHECK(bm->lda == static_cast<numina::blas_int>(A.lda()));

    const DenseMatrix<double>& cA = A;
    auto cbm = cA.to_blas();
    CHECK(cbm.has_value());
    CHECK(cbm->data == cA.data());
}

} // namespace

int main() {
    std::mt19937 rng(20261215);

    test_zero_copy();

    test_gemm<double>(rng);
    test_gemm<float>(rng);
    test_gemm_errors<double>(rng);
    test_gemm_errors<float>(rng);
    test_gemv<double>(rng);
    test_gemv<float>(rng);
    test_axpy<double>(rng);
    test_axpy<float>(rng);

    test_lu<double>(rng);
    test_lu<float>(rng);
    test_cholesky<double>(rng);
    test_cholesky<float>(rng);
    test_eigen<double>(rng);
    test_eigen<float>(rng);

    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
