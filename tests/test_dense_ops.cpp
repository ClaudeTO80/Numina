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

// The two eigensolvers and the values-only path must agree with each other and
// with the reference residual test above.
template <typename T>
void test_eigen_drivers(std::mt19937& rng) {
    const std::size_t n = 25;
    DenseMatrix<T> G = random_matrix<T>(n, n, rng);
    DenseMatrix<T> S;
    CHECK(S.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            S(i, j) = static_cast<T>(0.5 * (static_cast<double>(G(i, j)) +
                                            static_cast<double>(G(j, i))));
    const double tol = std::is_same_v<T, double> ? 1e-10 : 1e-3;
    const double scale = 1.0 + max_abs(S);
    using numina::backend::EigenDriver;

    // Values only, with each driver. Both call dsterf, so the values agree to rounding.
    DenseMatrix<T> S1 = S.clone();
    auto w = numina::backend::symmetric_eigenvalues<T>(std::move(S1));
    CHECK(w.has_value());
    if (!w) return;
    CHECK(w->size() == n);
    CHECK(std::is_sorted(w->begin(), w->end()));
    DenseMatrix<T> S1q = S.clone();
    auto wq = numina::backend::symmetric_eigenvalues<T>(std::move(S1q), EigenDriver::qr_iteration);
    CHECK(wq.has_value());
    if (!wq) return;
    double worst_values_drivers = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        worst_values_drivers = std::max(worst_values_drivers,
                                        std::abs(static_cast<double>((*w)[i]) -
                                                 static_cast<double>((*wq)[i])));
    CHECK(worst_values_drivers <= tol * scale);

    // Both drivers with vectors: the values-only path matches each of them.
    DenseMatrix<T> S2 = S.clone();
    auto dc = numina::backend::symmetric_eigen<T>(std::move(S2));
    DenseMatrix<T> S3 = S.clone();
    auto qr = numina::backend::symmetric_eigen<T>(std::move(S3), EigenDriver::qr_iteration);
    CHECK(dc.has_value() && qr.has_value());
    if (!dc || !qr) return;

    double worst_path = 0.0, worst_drivers = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        worst_path = std::max(worst_path, std::abs(static_cast<double>((*w)[i]) -
                                                   static_cast<double>(dc->values[i])));
        worst_drivers = std::max(worst_drivers, std::abs(static_cast<double>(dc->values[i]) -
                                                         static_cast<double>(qr->values[i])));
    }
    CHECK(worst_path <= tol * scale);
    CHECK(worst_drivers <= tol * scale);

    // The QR driver, with vectors, satisfies A v = lambda v and stays orthonormal.
    double worst_res = 0.0, worst_orth = 0.0;
    for (std::size_t c = 0; c < n; ++c)
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(S(i, p)) * static_cast<double>(qr->vectors(p, c));
            worst_res = std::max(worst_res,
                                 std::abs(acc - static_cast<double>(qr->values[c]) *
                                                    static_cast<double>(qr->vectors(i, c))));
        }
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(qr->vectors(p, a)) * static_cast<double>(qr->vectors(p, b));
            worst_orth = std::max(worst_orth, std::abs(acc - (a == b ? 1.0 : 0.0)));
        }
    CHECK(worst_res <= tol * scale);
    CHECK(worst_orth <= tol);

    // Errors and the empty case of the values-only path.
    DenseMatrix<T> R = random_matrix<T>(3, 4, rng);
    auto bad = numina::backend::symmetric_eigenvalues<T>(std::move(R));
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);
    DenseMatrix<T> E;
    auto empty = numina::backend::symmetric_eigenvalues<T>(std::move(E));
    CHECK(empty.has_value() && empty->empty());
}

// Nonsymmetric eigenproblem. Residuals are computed in double complex arithmetic,
// so the check is the same for float and double.
template <typename T>
void test_general_eigen(std::mt19937& rng) {
    using C = std::complex<double>;
    const double tol = std::is_same_v<T, double> ? 1e-9 : 1e-3;

    // Random nonsymmetric matrix: the complex-pair unpacking is exercised.
    const std::size_t n = 30;
    DenseMatrix<T> M = random_matrix<T>(n, n, rng);
    DenseMatrix<T> M0 = M.clone();
    const double scale = 1.0 + max_abs(M0);
    auto eig = numina::backend::general_eigen<T>(std::move(M));
    CHECK(eig.has_value());
    if (!eig) return;
    CHECK(eig->values.size() == n);
    CHECK(eig->right.rows() == n && eig->right.cols() == n);

    bool has_complex = false;
    for (const auto& lam : eig->values) has_complex = has_complex || lam.imag() != 0.0;
    CHECK(has_complex);

    double worst_res = 0.0, worst_norm = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        const C lam(eig->values[c].real(), eig->values[c].imag());
        double norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            C acc = 0.0;
            for (std::size_t p = 0; p < n; ++p) {
                const C v(eig->right(p, c).real(), eig->right(p, c).imag());
                acc += static_cast<double>(M0(i, p)) * v;
            }
            const C vi(eig->right(i, c).real(), eig->right(i, c).imag());
            worst_res = std::max(worst_res, std::abs(acc - lam * vi));
            norm2 += std::norm(vi);
        }
        worst_norm = std::max(worst_norm, std::abs(std::sqrt(norm2) - 1.0));
    }
    CHECK(worst_res <= tol * scale * static_cast<double>(n));
    CHECK(worst_norm <= tol * static_cast<double>(n));

    // The values-only path returns the same spectrum (compared as sorted multisets).
    auto vals = numina::backend::general_eigenvalues<T>(M0.clone());
    CHECK(vals.has_value());
    if (vals) {
        auto key = [](const std::complex<T>& a, const std::complex<T>& b) {
            return a.real() != b.real() ? a.real() < b.real() : a.imag() < b.imag();
        };
        std::vector<std::complex<T>> a = eig->values, b = *vals;
        std::sort(a.begin(), a.end(), key);
        std::sort(b.begin(), b.end(), key);
        double worst_spec = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            worst_spec = std::max(worst_spec, std::abs(static_cast<double>(a[i].real()) -
                                                       static_cast<double>(b[i].real())) +
                                                  std::abs(static_cast<double>(a[i].imag()) -
                                                           static_cast<double>(b[i].imag())));
        CHECK(worst_spec <= tol * scale * static_cast<double>(n));
    }

    // 2x2 rotation: eigenvalues +i and -i, exactly.
    DenseMatrix<T> R;
    CHECK(R.resize(2, 2).has_value());
    R(0, 0) = T(0); R(0, 1) = T(-1); R(1, 0) = T(1); R(1, 1) = T(0);
    auto rot = numina::backend::general_eigen<T>(std::move(R));
    CHECK(rot.has_value());
    if (rot) {
        CHECK(std::abs(rot->values[0].real()) < tol && std::abs(std::abs(rot->values[0].imag()) - 1.0) < tol);
        CHECK(std::abs(rot->values[1].real()) < tol && std::abs(std::abs(rot->values[1].imag()) - 1.0) < tol);
        CHECK(std::abs(rot->values[0] + rot->values[1]) < tol); // conjugate pair
    }

    // Upper triangular: the eigenvalues are the diagonal, all real.
    DenseMatrix<T> U;
    CHECK(U.resize(3, 3).has_value());
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            U(i, j) = (i == j) ? T(i + 1) : (j > i ? T(0.5) : T(0));
    auto tri = numina::backend::general_eigen<T>(U.clone());
    CHECK(tri.has_value());
    if (tri) {
        std::vector<double> re;
        for (const auto& lam : tri->values) {
            CHECK(std::abs(lam.imag()) < tol);
            re.push_back(lam.real());
        }
        std::sort(re.begin(), re.end());
        CHECK(std::abs(re[0] - 1.0) < tol && std::abs(re[1] - 2.0) < tol && std::abs(re[2] - 3.0) < tol);
    }

    // Errors: non-square input, and the empty matrix.
    DenseMatrix<T> W = random_matrix<T>(3, 4, rng);
    auto bad = numina::backend::general_eigen<T>(std::move(W));
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);
    DenseMatrix<T> E;
    auto empty = numina::backend::general_eigen<T>(std::move(E));
    CHECK(empty.has_value() && empty->values.empty());
}

// Residual helpers for the nonsymmetric decomposition, in double complex arithmetic.
template <typename T>
double right_residual(const DenseMatrix<T>& M0, const numina::backend::GeneralEigen<T>& e) {
    using C = std::complex<double>;
    const std::size_t n = M0.rows();
    double worst = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        const C lam(e.values[c].real(), e.values[c].imag());
        for (std::size_t i = 0; i < n; ++i) {
            C acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(M0(i, p)) * C(e.right(p, c).real(), e.right(p, c).imag());
            const C vi(e.right(i, c).real(), e.right(i, c).imag());
            worst = std::max(worst, std::abs(acc - lam * vi));
        }
    }
    return worst;
}

template <typename T>
double left_residual(const DenseMatrix<T>& M0, const numina::backend::GeneralEigen<T>& e) {
    using C = std::complex<double>;
    const std::size_t n = M0.rows();
    double worst = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        const C lam(e.values[c].real(), e.values[c].imag());
        for (std::size_t i = 0; i < n; ++i) {
            // (u^H A)_i = sum_p conj(u_p) A(p, i) must equal lambda conj(u_i).
            C acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += std::conj(C(e.left(p, c).real(), e.left(p, c).imag())) *
                       static_cast<double>(M0(p, i));
            const C ui(e.left(i, c).real(), e.left(i, c).imag());
            worst = std::max(worst, std::abs(acc - lam * std::conj(ui)));
        }
    }
    return worst;
}

// Largest deviation of a column norm from 1. A zero column has norm 0 and fails it,
// which the residual alone does not: A 0 - lambda 0 = 0 always.
template <typename C>
double column_norm_error(const DenseMatrix<C>& Q) {
    double worst = 0.0;
    for (std::size_t c = 0; c < Q.cols(); ++c) {
        double n2 = 0.0;
        for (std::size_t p = 0; p < Q.rows(); ++p) n2 += std::norm(Q(p, c));
        worst = std::max(worst, std::abs(std::sqrt(n2) - 1.0));
    }
    return worst;
}

// Options of general_eigen: which vectors, and the order of the output.
template <typename T>
void test_general_options(std::mt19937& rng) {
    using numina::backend::EigenOrder;
    using numina::backend::GeneralEigenOptions;
    using numina::backend::Vectors;
    const double tol = std::is_same_v<T, double> ? 1e-9 : 1e-3;
    const std::size_t n = 20;
    DenseMatrix<T> M = random_matrix<T>(n, n, rng);
    DenseMatrix<T> M0 = M.clone();
    const double scale = (1.0 + max_abs(M0)) * static_cast<double>(n);

    GeneralEigenOptions none_opts;
    none_opts.vectors = Vectors::none;
    auto none = numina::backend::general_eigen<T>(M.clone(), none_opts);
    CHECK(none.has_value() && none->values.size() == n);
    if (none) CHECK(none->right.rows() == 0 && none->left.rows() == 0);

    GeneralEigenOptions both_opts;
    both_opts.vectors = Vectors::both;
    auto both = numina::backend::general_eigen<T>(M.clone(), both_opts);
    CHECK(both.has_value());
    if (!both) return;
    CHECK(both->right.rows() == n && both->right.cols() == n);
    CHECK(both->left.rows() == n && both->left.cols() == n);
    CHECK(right_residual(M0, *both) <= tol * scale);
    CHECK(left_residual(M0, *both) <= tol * scale);
    CHECK(column_norm_error(both->right) <= tol && column_norm_error(both->left) <= tol);

    // Sorting permutes the eigenvectors with their eigenvalues: residuals still hold.
    GeneralEigenOptions asc_opts;
    asc_opts.vectors = Vectors::right;
    asc_opts.order = EigenOrder::real_ascending;
    auto asc = numina::backend::general_eigen<T>(M.clone(), asc_opts);
    CHECK(asc.has_value());
    if (asc) {
        bool sorted = true;
        for (std::size_t k = 1; k < n; ++k) {
            const auto& a = asc->values[k - 1];
            const auto& b = asc->values[k];
            sorted = sorted && (a.real() < b.real() || (a.real() == b.real() && a.imag() <= b.imag()));
        }
        CHECK(sorted);
        CHECK(right_residual(M0, *asc) <= tol * scale);
        CHECK(column_norm_error(asc->right) <= tol);
    }

    GeneralEigenOptions mod_opts;
    mod_opts.vectors = Vectors::left;
    mod_opts.order = EigenOrder::modulus_descending;
    auto mod = numina::backend::general_eigen<T>(M.clone(), mod_opts);
    CHECK(mod.has_value());
    if (mod) {
        bool sorted = true;
        for (std::size_t k = 1; k < n; ++k)
            sorted = sorted && std::abs(mod->values[k - 1]) >= std::abs(mod->values[k]);
        CHECK(sorted);
        CHECK(mod->right.rows() == 0);
        CHECK(left_residual(M0, *mod) <= tol * scale);
        CHECK(column_norm_error(mod->left) <= tol);
    }

    // Eigenvalues only, with the order option.
    auto vals = numina::backend::general_eigenvalues<T>(M0.clone(), EigenOrder::real_descending);
    CHECK(vals.has_value());
    if (vals) {
        bool sorted = true;
        for (std::size_t k = 1; k < n; ++k)
            sorted = sorted && (*vals)[k - 1].real() >= (*vals)[k].real();
        CHECK(sorted);
    }
}

// Singular value decomposition, for each job and for several shapes.
template <typename T>
void test_svd(std::mt19937& rng) {
    using numina::backend::SvdJob;
    const double tol = std::is_same_v<T, double> ? 1e-9 : 1e-3;
    const std::pair<std::size_t, std::size_t> shapes[] = {{7, 4}, {4, 7}, {9, 9}};
    for (const auto& [m, n] : shapes) {
        const std::size_t k = std::min(m, n);
        DenseMatrix<T> A = random_matrix<T>(m, n, rng);
        DenseMatrix<T> A0 = A.clone();
        const double scale = (1.0 + max_abs(A0)) * static_cast<double>(k);

        auto vals = numina::backend::svd<T>(A.clone(), SvdJob::values_only);
        auto eco = numina::backend::svd<T>(A.clone(), SvdJob::economy);
        auto ful = numina::backend::svd<T>(std::move(A), SvdJob::full);
        CHECK(vals.has_value() && eco.has_value() && ful.has_value());
        if (!vals || !eco || !ful) continue;

        CHECK(vals->s.size() == k && eco->s.size() == k && ful->s.size() == k);
        CHECK(vals->U.rows() == 0 && vals->Vt.rows() == 0);
        CHECK(eco->U.rows() == m && eco->U.cols() == k && eco->Vt.rows() == k && eco->Vt.cols() == n);
        CHECK(ful->U.rows() == m && ful->U.cols() == m && ful->Vt.rows() == n && ful->Vt.cols() == n);

        bool descending = true;
        for (std::size_t i = 0; i < k; ++i) {
            descending = descending && eco->s[i] >= T(0);
            if (i > 0) descending = descending && eco->s[i - 1] >= eco->s[i];
        }
        CHECK(descending);

        double worst_vals = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            worst_vals = std::max(worst_vals, std::abs(static_cast<double>(vals->s[i]) -
                                                       static_cast<double>(eco->s[i])));
            worst_vals = std::max(worst_vals, std::abs(static_cast<double>(ful->s[i]) -
                                                       static_cast<double>(eco->s[i])));
        }
        CHECK(worst_vals <= tol * scale);

        // A = U diag(s) Vt with the first k singular triplets, for both economy and full.
        for (const auto* d : {&*eco, &*ful}) {
            double worst = 0.0;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (std::size_t l = 0; l < k; ++l)
                        acc += static_cast<double>(d->U(i, l)) * static_cast<double>(d->s[l]) *
                               static_cast<double>(d->Vt(l, j));
                    worst = std::max(worst, std::abs(acc - static_cast<double>(A0(i, j))));
                }
            CHECK(worst <= tol * scale);
        }

        // Orthonormal columns of U and orthonormal rows of Vt.
        auto orth = [](const DenseMatrix<T>& Q, bool by_columns) {
            const std::size_t r = by_columns ? Q.cols() : Q.rows();
            const std::size_t len = by_columns ? Q.rows() : Q.cols();
            double worst = 0.0;
            for (std::size_t a = 0; a < r; ++a)
                for (std::size_t b = 0; b < r; ++b) {
                    double acc = 0.0;
                    for (std::size_t p = 0; p < len; ++p)
                        acc += by_columns ? static_cast<double>(Q(p, a)) * static_cast<double>(Q(p, b))
                                          : static_cast<double>(Q(a, p)) * static_cast<double>(Q(b, p));
                    worst = std::max(worst, std::abs(acc - (a == b ? 1.0 : 0.0)));
                }
            return worst;
        };
        CHECK(orth(ful->U, true) <= tol);
        CHECK(orth(ful->Vt, false) <= tol);
        CHECK(orth(eco->U, true) <= tol);
        CHECK(orth(eco->Vt, false) <= tol);
    }
}

// Real Schur decomposition: orthogonality, A Z = Z T, quasi triangular form,
// eigenvalues, and the selection order.
template <typename T>
void test_real_schur(std::mt19937& rng) {
    using numina::backend::SchurOrder;
    const double tol = std::is_same_v<T, double> ? 1e-9 : 1e-3;
    const std::size_t n = 16;
    DenseMatrix<T> A = random_matrix<T>(n, n, rng);
    DenseMatrix<T> A0 = A.clone();
    const double scale = (1.0 + max_abs(A0)) * static_cast<double>(n);

    auto F = numina::backend::real_schur<T>(std::move(A));
    CHECK(F.has_value());
    if (!F) return;
    const auto& Z = F->vectors;
    const auto& Tm = F->form;

    // Z orthogonal.
    double worst_orth = 0.0;
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>(Z(p, a)) * static_cast<double>(Z(p, b));
            worst_orth = std::max(worst_orth, std::abs(acc - (a == b ? 1.0 : 0.0)));
        }
    CHECK(worst_orth <= tol);

    // A Z = Z T.
    double worst_az = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double lhs = 0.0, rhs = 0.0;
            for (std::size_t p = 0; p < n; ++p) {
                lhs += static_cast<double>(A0(i, p)) * static_cast<double>(Z(p, j));
                rhs += static_cast<double>(Z(i, p)) * static_cast<double>(Tm(p, j));
            }
            worst_az = std::max(worst_az, std::abs(lhs - rhs));
        }
    CHECK(worst_az <= tol * scale);

    // Quasi upper triangular: zero below the first subdiagonal; each nonzero
    // subdiagonal entry is a 2x2 block in standard form.
    bool quasi = true;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j + 1 < i; ++j)
            quasi = quasi && std::abs(static_cast<double>(Tm(i, j))) <= tol * scale;
    for (std::size_t i = 0; i + 1 < n; ++i) {
        if (std::abs(static_cast<double>(Tm(i + 1, i))) > tol * scale) {
            quasi = quasi && std::abs(static_cast<double>(Tm(i, i) - Tm(i + 1, i + 1))) <= tol * scale;
            quasi = quasi && static_cast<double>(Tm(i, i + 1)) * static_cast<double>(Tm(i + 1, i)) < 0.0;
        }
    }
    CHECK(quasi);

    // The diagonal blocks give the spectrum of A.
    auto ref = numina::backend::general_eigenvalues<T>(A0.clone());
    CHECK(ref.has_value());
    if (ref) {
        auto key = [](const std::complex<T>& a, const std::complex<T>& b) {
            return a.real() != b.real() ? a.real() < b.real() : a.imag() < b.imag();
        };
        std::vector<std::complex<T>> a = F->values, b = *ref;
        std::sort(a.begin(), a.end(), key);
        std::sort(b.begin(), b.end(), key);
        double worst = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            worst = std::max(worst, std::abs(static_cast<double>(a[i].real() - b[i].real())) +
                                        std::abs(static_cast<double>(a[i].imag() - b[i].imag())));
        CHECK(worst <= tol * scale);
    }

    // Ordering: the selected eigenvalues come first, the others after.
    for (SchurOrder order : {SchurOrder::lhp_first, SchurOrder::rhp_first}) {
        const bool lhp = order == SchurOrder::lhp_first;
        auto sorted = numina::backend::real_schur<T>(A0.clone(), false, order);
        CHECK(sorted.has_value());
        if (!sorted) continue;
        bool split = true;
        for (std::size_t k = 0; k < n; ++k) {
            const double re = static_cast<double>(sorted->values[k].real());
            const bool selected_here = lhp ? re < 0.0 : re > 0.0;
            split = split && (k < sorted->selected ? selected_here : !selected_here);
        }
        CHECK(split);
    }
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

// ---------------------------------------------------------------------------
// QR (Householder, geqrf + ormqr + trtrs)
// ---------------------------------------------------------------------------

template <typename T>
void test_qr(std::mt19937& rng) {
    using numina::backend::QRFactorization;
    const double tol = std::is_same_v<T, double> ? 1e-12 : 1e-4;

    // Tall matrix; 61 rows is not a multiple of the 64-byte line, so lda is padded.
    const std::size_t m = 61, n = 20, nrhs = 3;
    DenseMatrix<T> A0 = random_matrix<T>(m, n, rng);
    DenseMatrix<T> A = A0.clone();

    auto qr = QRFactorization<T>::factorize(std::move(A));
    CHECK(qr.has_value());
    if (!qr) return;
    CHECK(qr->rows() == m && qr->cols() == n);

    // Qᵀ A0 = [R; 0]: the top n rows are R, the rows below vanish.
    DenseMatrix<T> QtA = A0.clone();
    CHECK(qr->apply_qt(QtA).has_value());
    auto R = qr->r();
    CHECK(R.has_value());
    if (!R) return;
    CHECK(R->rows() == n && R->cols() == n);
    double err_top = 0.0, err_tail = 0.0;
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < m; ++i) {
            if (i < n)
                err_top = std::max(err_top, std::abs(static_cast<double>(QtA(i, j)) -
                                                     static_cast<double>((*R)(i, j))));
            else
                err_tail = std::max(err_tail, std::abs(static_cast<double>(QtA(i, j))));
        }
    const double scale_a = 1.0 + max_abs(A0);
    CHECK(err_top <= tol * static_cast<double>(n) * scale_a);
    CHECK(err_tail <= tol * static_cast<double>(n) * scale_a);

    // Q (Qᵀ B) = B: Q is orthogonal, so the round trip is the identity.
    DenseMatrix<T> B = random_matrix<T>(m, nrhs, rng);
    DenseMatrix<T> Y = B.clone();
    CHECK(qr->apply_qt(Y).has_value());
    CHECK(qr->apply_q(Y).has_value());
    CHECK(max_abs_diff(Y, B) <= tol * 10.0 * (1.0 + max_abs(B)));

    // Orthogonal transformations preserve the 2-norm of each column.
    DenseMatrix<T> Z = B.clone();
    CHECK(qr->apply_qt(Z).has_value());
    for (std::size_t c = 0; c < nrhs; ++c) {
        double nb = 0.0, nz = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            nb += static_cast<double>(B(i, c)) * static_cast<double>(B(i, c));
            nz += static_cast<double>(Z(i, c)) * static_cast<double>(Z(i, c));
        }
        CHECK(std::abs(nb - nz) <= tol * 100.0 * nb);
    }

    // Consistent system: B = A0 X_true must give back X_true.
    DenseMatrix<T> Xtrue = random_matrix<T>(n, nrhs, rng);
    DenseMatrix<T> Bc;
    CHECK(Bc.resize(m, nrhs).has_value());
    for (std::size_t c = 0; c < nrhs; ++c)
        for (std::size_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (std::size_t q = 0; q < n; ++q)
                acc += static_cast<double>(A0(i, q)) * static_cast<double>(Xtrue(q, c));
            Bc(i, c) = static_cast<T>(acc);
        }
    auto Xc = qr->least_squares(Bc.clone());
    CHECK(Xc.has_value());
    if (Xc) {
        const double tol_x = std::is_same_v<T, double> ? 1e-10 : 1e-2;
        CHECK(max_abs_diff(*Xc, Xtrue) <= tol_x * (1.0 + max_abs(Xtrue)));
    }

    // Inconsistent system: the least squares solution satisfies Aᵀ (A X - B) = 0.
    auto X = qr->least_squares(B.clone());
    CHECK(X.has_value());
    if (!X) return;
    CHECK(X->rows() == n && X->cols() == nrhs);
    double worst = 0.0;
    for (std::size_t c = 0; c < nrhs; ++c) {
        std::vector<double> res(m);
        for (std::size_t i = 0; i < m; ++i) {
            double acc = -static_cast<double>(B(i, c));
            for (std::size_t q = 0; q < n; ++q)
                acc += static_cast<double>(A0(i, q)) * static_cast<double>((*X)(q, c));
            res[i] = acc;
        }
        for (std::size_t p = 0; p < n; ++p) {
            double acc = 0.0;
            for (std::size_t i = 0; i < m; ++i)
                acc += static_cast<double>(A0(i, p)) * res[i];
            worst = std::max(worst, std::abs(acc));
        }
    }
    const double scale_ls = static_cast<double>(m) *
                            (max_abs(A0) * max_abs(A0) * max_abs(*X) + max_abs(A0) * max_abs(B));
    CHECK(worst <= tol * 10.0 * scale_ls);

    // Wrong number of rows on the right-hand side.
    DenseMatrix<T> bad_rows = random_matrix<T>(m - 1, nrhs, rng);
    auto bad_apply = qr->apply_qt(bad_rows);
    CHECK(!bad_apply.has_value() && bad_apply.error() == Error::dimension_mismatch);
    auto bad_ls = qr->least_squares(random_matrix<T>(m - 1, nrhs, rng));
    CHECK(!bad_ls.has_value() && bad_ls.error() == Error::dimension_mismatch);

    // Exact duplicate column: rank n - 1, so the solve must be refused.
    DenseMatrix<T> D = random_matrix<T>(m, n, rng);
    for (std::size_t i = 0; i < m; ++i)
        D(i, n - 1) = D(i, 0);
    auto dq = QRFactorization<T>::factorize(std::move(D));
    CHECK(dq.has_value());
    if (dq) {
        auto dx = dq->least_squares(B.clone());
        CHECK(!dx.has_value() && dx.error() == Error::rank_deficient);
    }

    // All-zero matrix: rank 0.
    DenseMatrix<T> Zm;
    CHECK(Zm.resize(4, 3).has_value());
    auto zq = QRFactorization<T>::factorize(std::move(Zm));
    CHECK(zq.has_value());
    if (zq) {
        auto zx = zq->least_squares(random_matrix<T>(4, 1, rng));
        CHECK(!zx.has_value() && zx.error() == Error::rank_deficient);
    }

    // Wide matrix (m < n): factorization and R are valid, least squares is refused.
    DenseMatrix<T> W = random_matrix<T>(4, 6, rng);
    auto wq = QRFactorization<T>::factorize(std::move(W));
    CHECK(wq.has_value());
    if (wq) {
        auto wR = wq->r();
        CHECK(wR.has_value() && wR->rows() == 4 && wR->cols() == 6);
        auto wx = wq->least_squares(random_matrix<T>(4, 1, rng));
        CHECK(!wx.has_value() && wx.error() == Error::dimension_mismatch);
    }
}

// Calling forms: qr_factorize and the two least_squares overloads.
template <typename T>
void test_qr_calls(std::mt19937& rng) {
    using numina::backend::least_squares;
    using numina::backend::qr_factorize;
    const std::size_t m = 33, n = 7;
    DenseMatrix<T> A0 = random_matrix<T>(m, n, rng);
    std::uniform_real_distribution<T> dist(T(-1), T(1));
    std::vector<T> b(m);
    for (auto& v : b)
        v = dist(rng);
    DenseMatrix<T> Bm;
    CHECK(Bm.resize(m, 1).has_value());
    for (std::size_t i = 0; i < m; ++i)
        Bm(i, 0) = b[i];

    auto f = qr_factorize(A0.clone());
    CHECK(f.has_value());
    if (f) CHECK(f->rows() == m && f->cols() == n);

    // Same code path underneath, so the two overloads must agree bit for bit.
    auto xm = least_squares(A0.clone(), Bm.clone());
    auto xv = least_squares(A0.clone(), std::span<const T>(b));
    CHECK(xm.has_value() && xv.has_value());
    if (xm && xv) {
        CHECK(xv->size() == n && xm->rows() == n);
        for (std::size_t i = 0; i < n; ++i)
            CHECK((*xv)[i] == (*xm)(i, 0));
    }

    // Length of b different from rows of A.
    auto short_b = least_squares(A0.clone(), std::span<const T>(b).first(m - 1));
    CHECK(!short_b.has_value() && short_b.error() == Error::dimension_mismatch);

    // Wide matrix: factorization is fine, the solve is refused.
    auto wide = least_squares(random_matrix<T>(4, 6, rng), random_matrix<T>(4, 1, rng));
    CHECK(!wide.has_value() && wide.error() == Error::dimension_mismatch);
    auto wide_v = least_squares(random_matrix<T>(4, 6, rng), std::span<const T>(b).first(4));
    CHECK(!wide_v.has_value() && wide_v.error() == Error::dimension_mismatch);
}

// Explicit Q (q()), and the pivoted minimum-norm solver (least_squares_pivoted).
template <typename T>
void test_qr_complete(std::mt19937& rng) {
    using numina::backend::least_squares_pivoted;
    using numina::backend::QRFactorization;
    const double tol = std::is_same_v<T, double> ? 1e-12 : 1e-4;

    // q(): thin Q has orthonormal columns, and Q R reproduces A.
    const std::size_t m = 37, n = 9;
    DenseMatrix<T> A0 = random_matrix<T>(m, n, rng);
    auto qr = QRFactorization<T>::factorize(A0.clone());
    CHECK(qr.has_value());
    if (!qr) return;
    auto Q = qr->q();
    auto R = qr->r();
    CHECK(Q.has_value() && R.has_value());
    if (!Q || !R) return;
    CHECK(Q->rows() == m && Q->cols() == n);
    double ortho = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t p = 0; p < m; ++p)
                acc += static_cast<double>((*Q)(p, i)) * static_cast<double>((*Q)(p, j));
            ortho = std::max(ortho, std::abs(acc - (i == j ? 1.0 : 0.0)));
        }
    CHECK(ortho <= tol * 10.0 * static_cast<double>(n));
    double recon = 0.0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p)
                acc += static_cast<double>((*Q)(i, p)) * static_cast<double>((*R)(p, j));
            recon = std::max(recon, std::abs(acc - static_cast<double>(A0(i, j))));
        }
    CHECK(recon <= tol * 10.0 * (1.0 + max_abs(A0)) * static_cast<double>(n));

    // Full rank: the pivoted minimum-norm solution equals the QR solution.
    DenseMatrix<T> B = random_matrix<T>(m, 2, rng);
    auto piv = least_squares_pivoted(A0.clone(), B);
    auto ref = qr->least_squares(B.clone());
    CHECK(piv.has_value() && ref.has_value());
    if (piv && ref) {
        CHECK(piv->rank == n);
        CHECK(max_abs_diff(piv->x, *ref) <= tol * 100.0 * (1.0 + max_abs(*ref)));
    }

    // Rank deficient: duplicate the first column into the last one. The rank drops
    // to n - 1, and the minimum-norm solution lies in the row space of A, so it is
    // orthogonal to the null vector e_0 - e_{n-1}: x_0 = x_{n-1}.
    DenseMatrix<T> D = A0.clone();
    for (std::size_t i = 0; i < m; ++i)
        D(i, n - 1) = D(i, 0);
    auto dpiv = least_squares_pivoted(D.clone(), B);
    CHECK(dpiv.has_value());
    if (dpiv) {
        CHECK(dpiv->rank == n - 1);
        const double scale = 1.0 + max_abs(dpiv->x);
        for (std::size_t c = 0; c < 2; ++c)
            CHECK(std::abs(static_cast<double>(dpiv->x(0, c)) -
                           static_cast<double>(dpiv->x(n - 1, c))) <= tol * 100.0 * scale);
    }

    // Wide matrix (m < n): consistent system, so A x = b, and the solution is the
    // minimum-norm one, x = Aᵀ y with (A Aᵀ) y = b, computed with the LU of this library.
    const std::size_t wm = 4, wn = 6;
    DenseMatrix<T> W = random_matrix<T>(wm, wn, rng);
    DenseMatrix<T> bw = random_matrix<T>(wm, 1, rng);
    auto wpiv = least_squares_pivoted(W.clone(), bw);
    CHECK(wpiv.has_value());
    if (wpiv) {
        CHECK(wpiv->rank == wm);
        CHECK(wpiv->x.rows() == wn && wpiv->x.cols() == 1);
        double res = 0.0;
        for (std::size_t i = 0; i < wm; ++i) {
            double acc = -static_cast<double>(bw(i, 0));
            for (std::size_t q = 0; q < wn; ++q)
                acc += static_cast<double>(W(i, q)) * static_cast<double>(wpiv->x(q, 0));
            res = std::max(res, std::abs(acc));
        }
        CHECK(res <= tol * 100.0 * (1.0 + max_abs(bw)));

        DenseMatrix<T> AAt;
        CHECK(AAt.resize(wm, wm).has_value());
        for (std::size_t i = 0; i < wm; ++i)
            for (std::size_t j = 0; j < wm; ++j) {
                double acc = 0.0;
                for (std::size_t q = 0; q < wn; ++q)
                    acc += static_cast<double>(W(i, q)) * static_cast<double>(W(j, q));
                AAt(i, j) = static_cast<T>(acc);
            }
        auto lu = numina::backend::LUFactorization<T>::factorize(std::move(AAt));
        CHECK(lu.has_value());
        if (lu) {
            DenseMatrix<T> y = bw.clone();
            CHECK(lu->solve(y).has_value());
            double worst = 0.0, scale = 1.0 + max_abs(bw);
            for (std::size_t q = 0; q < wn; ++q) {
                double acc = 0.0;
                for (std::size_t i = 0; i < wm; ++i)
                    acc += static_cast<double>(W(i, q)) * static_cast<double>(y(i, 0));
                worst = std::max(worst, std::abs(acc - static_cast<double>(wpiv->x(q, 0))));
            }
            CHECK(worst <= tol * 1000.0 * scale);
        }
    }

    // Zero matrix: rank 0, solution zero.
    DenseMatrix<T> Z;
    CHECK(Z.resize(5, 3).has_value());
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            Z(i, j) = T(0);
    auto zpiv = least_squares_pivoted(std::move(Z), random_matrix<T>(5, 1, rng));
    CHECK(zpiv.has_value());
    if (zpiv) {
        CHECK(zpiv->rank == 0);
        for (std::size_t i = 0; i < 3; ++i)
            CHECK(zpiv->x(i, 0) == T(0));
    }

    // Wrong number of rows on the right-hand side.
    auto bad = least_squares_pivoted(random_matrix<T>(5, 3, rng), random_matrix<T>(4, 1, rng));
    CHECK(!bad.has_value() && bad.error() == Error::dimension_mismatch);

    // q() of a wide factorization: thin Q is m x m and orthogonal.
    auto wqr = QRFactorization<T>::factorize(random_matrix<T>(3, 5, rng));
    CHECK(wqr.has_value());
    if (wqr) {
        auto wq = wqr->q();
        CHECK(wq.has_value() && wq->rows() == 3 && wq->cols() == 3);
    }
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
    test_eigen_drivers<double>(rng);
    test_eigen_drivers<float>(rng);
    test_general_eigen<double>(rng);
    test_general_eigen<float>(rng);
    test_general_options<double>(rng);
    test_general_options<float>(rng);
    test_svd<double>(rng);
    test_svd<float>(rng);
    test_real_schur<double>(rng);
    test_real_schur<float>(rng);
    test_qr<double>(rng);
    test_qr<float>(rng);
    test_qr_calls<double>(rng);
    test_qr_calls<float>(rng);
    test_qr_complete<double>(rng);
    test_qr_complete<float>(rng);

    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
