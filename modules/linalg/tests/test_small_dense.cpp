/**
 * @file test_small_dense.cpp
 * @brief Tests of numina/linalg/small_dense.hpp. No external dependency.
 *        Checks are identities (A L L^T, A A^-1 = I, A v = lambda v, W^T W = (n-1) I), not reference outputs.
 */
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

#include "numina/linalg/small_dense.hpp"

namespace {
int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failures;                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                \
    } while (0)

using numina::linalg::small::Matrix;

Matrix random_matrix(std::size_t r, std::size_t c, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Matrix m(r, c);
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < c; ++j) {
            m(i, j) = nd(gen);
        }
    }
    return m;
}

double max_abs_diff(const Matrix& a, const Matrix& b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) {
            d = std::max(d, std::abs(a(i, j) - b(i, j)));
        }
    }
    return d;
}

} // namespace

int main() {
    using namespace numina::linalg::small;

    // SPD matrix G G^T + n I.
    const std::size_t n = 30;
    Matrix g = random_matrix(n, n, 5);
    Matrix a = multiply(g, transpose(g));
    for (std::size_t i = 0; i < n; ++i) {
        a(i, i) += static_cast<double>(n);
    }

    // Cholesky: L L^T reproduces A, L lower triangular with positive diagonal.
    {
        auto l = cholesky(a);
        CHECK(l.has_value());
        if (l) {
            CHECK(max_abs_diff(multiply(*l, transpose(*l)), a) < 1e-10);
            bool lower = true;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    lower = lower && (*l)(i, j) == 0.0;
                }
                lower = lower && (*l)(i, i) > 0.0;
            }
            CHECK(lower);
        }
    }
    // Cholesky rejects an indefinite matrix.
    {
        Matrix bad(2, 2);
        bad(0, 0) = 1; bad(0, 1) = 2; bad(1, 0) = 2; bad(1, 1) = 1; // eigenvalues 3 and -1
        CHECK(!cholesky(bad).has_value());
        CHECK(!spd_inverse(bad).has_value());
    }
    // SPD inverse: A A^-1 = I.
    {
        auto inv = spd_inverse(a);
        CHECK(inv.has_value());
        if (inv) {
            CHECK(max_abs_diff(multiply(a, *inv), Matrix::identity(n)) < 1e-10);
        }
    }
    // Jacobi: A v = lambda v and V orthonormal.
    {
        Matrix s = multiply(random_matrix(12, 12, 9), transpose(random_matrix(12, 12, 9)));
        auto e = jacobi_eigen(s);
        double resid = 0.0;
        for (std::size_t k = 0; k < 12; ++k) {
            for (std::size_t i = 0; i < 12; ++i) {
                double av = 0.0;
                for (std::size_t j = 0; j < 12; ++j) {
                    av += s(i, j) * e.vectors(j, k);
                }
                resid = std::max(resid, std::abs(av - e.values[k] * e.vectors(i, k)));
            }
        }
        CHECK(resid < 1e-10);
        CHECK(max_abs_diff(multiply(transpose(e.vectors), e.vectors), Matrix::identity(12)) < 1e-12);
    }
    // Whitening, full rank: W^T W = (n-1) I on the Cholesky path.
    {
        Matrix s = random_matrix(100, 10, 42);
        auto r = whiten_scores(s);
        CHECK(r.used_cholesky);
        // W^T W = (n - 1) I with n = 100, so the diagonal is 99.
        Matrix target(10, 10);
        for (std::size_t i = 0; i < 10; ++i) {
            target(i, i) = 99.0;
        }
        CHECK(max_abs_diff(multiply(transpose(r.w), r.w), target) < 1e-6);
    }
    // Whitening, fallback path (n <= d): clipped eigenvalues reported.
    {
        auto r = whiten_scores(random_matrix(15, 50, 42));
        CHECK(!r.used_cholesky);
        CHECK(r.clipped > 0);
    }
    // Error paths.
    {
        bool threw = false;
        try { (void)whiten_scores(random_matrix(1, 3, 1)); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void)cholesky(Matrix(2, 3)); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void)multiply(Matrix(2, 3), Matrix(2, 2)); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
