/**
 * @file test_dense_arith.cpp
 * @brief Unit tests for the DenseMatrix arithmetic operators (no external dependencies).
 *
 * Each result is compared with the same value computed by hand on a fixed
 * example, or with a triple loop written in the test, so a failure points to an
 * operator and not to BLIS. Requires CBLAS: the operators run through BLIS for
 * float and double.
 */
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "numina/dense_arith.hpp"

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

using numina::matrix::DenseMatrix;

/// Builds a rows x cols matrix with element (i, j) = f(i, j).
template <typename F>
DenseMatrix<double> make(std::size_t rows, std::size_t cols, F f) {
    DenseMatrix<double> m;
    if (!m.resize(rows, cols)) {
        throw std::runtime_error("resize failed in test helper");
    }
    for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            m(i, j) = f(i, j);
        }
    }
    return m;
}

bool equal(const DenseMatrix<double>& a, const DenseMatrix<double>& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            if (a(i, j) != b(i, j)) {
                return false;
            }
        }
    }
    return true;
}

void test_add_sub_neg() {
    // A = [1 2; 3 4], B = [10 20; 30 40]
    auto A = make(2, 2, [](std::size_t i, std::size_t j) { return 1.0 + 2.0 * i + j; });
    auto B = make(2, 2, [](std::size_t i, std::size_t j) { return 10.0 * (1.0 + 2.0 * i + j); });

    auto S = A + B;
    CHECK(S.rows() == 2 && S.cols() == 2);
    CHECK(S(0, 0) == 11.0 && S(0, 1) == 22.0 && S(1, 0) == 33.0 && S(1, 1) == 44.0);
    // Operands are untouched.
    CHECK(A(1, 1) == 4.0 && B(1, 1) == 40.0);

    auto D = B - A;
    CHECK(D(0, 0) == 9.0 && D(1, 1) == 36.0);

    auto N = -A;
    CHECK(N(0, 0) == -1.0 && N(1, 1) == -4.0);
}

void test_scalar_ops() {
    auto A = make(2, 3, [](std::size_t i, std::size_t j) { return static_cast<double>(i * 3 + j); });
    auto P = A * 2.0;
    auto Q = 2.0 * A;
    CHECK(P(1, 2) == 10.0 && Q(1, 2) == 10.0);
    auto R = A / 2.0;
    CHECK(R(1, 2) == 2.5);
}

void test_matmul() {
    // A is 2x3, B is 3x2: C = A B is 2x2.
    auto A = make(2, 3, [](std::size_t i, std::size_t j) { return static_cast<double>(i + j + 1); });
    auto B = make(3, 2, [](std::size_t i, std::size_t j) { return static_cast<double>(i * 2 + j); });
    // A = [1 2 3; 2 3 4], B = [0 1; 2 3; 4 5]
    // C = [16 22; 22 31]
    auto C = A * B;
    CHECK(C.rows() == 2 && C.cols() == 2);
    CHECK(C(0, 0) == 16.0 && C(0, 1) == 22.0 && C(1, 0) == 22.0 && C(1, 1) == 31.0);

    // Identity is neutral.
    auto I = make(3, 3, [](std::size_t i, std::size_t j) { return i == j ? 1.0 : 0.0; });
    CHECK(equal(A * I, A));
}

void test_compound_in_place() {
    auto A = make(2, 2, [](std::size_t i, std::size_t j) { return 1.0 + 2.0 * i + j; });
    const double* before = A.data();
    auto B = make(2, 2, [](std::size_t, std::size_t) { return 1.0; });

    A += B;
    CHECK(A.data() == before); // no reallocation
    CHECK(A(0, 0) == 2.0 && A(1, 1) == 5.0);

    A -= B;
    CHECK(A(0, 0) == 1.0 && A(1, 1) == 4.0);

    A *= 3.0;
    CHECK(A(1, 1) == 12.0);

    A /= 3.0;
    CHECK(A(1, 1) == 4.0);

    // Self-addition is element-wise and therefore well defined.
    A += A;
    CHECK(A(0, 1) == 4.0 && A(1, 1) == 8.0);
}

void test_shape_mismatch_throws() {
    auto A = make(2, 3, [](std::size_t, std::size_t) { return 1.0; });
    auto B = make(2, 2, [](std::size_t, std::size_t) { return 1.0; });

    bool thrown = false;
    try { auto r = A + B; (void)r; } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown);

    thrown = false;
    try { A += B; } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown);

    thrown = false;
    try { auto r = A * A; (void)r; } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown); // 2x3 times 2x3: inner dimensions 3 and 2 differ
}

void test_empty_matrices() {
    DenseMatrix<double> E0, E1;
    auto S = E0 + E1;
    CHECK(S.rows() == 0 && S.cols() == 0);
    auto P = E0 * E1;
    CHECK(P.rows() == 0 && P.cols() == 0);
}


void test_float_path() {
    // float uses sgemm/saxpy/sscal: same expected values as the double tests.
    DenseMatrix<float> A, B;
    CHECK(A.resize(2, 3).has_value() && B.resize(3, 2).has_value());
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) A(i, j) = static_cast<float>(i + j + 1);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j) B(i, j) = static_cast<float>(i * 2 + j);
    auto C = A * B;
    CHECK(C(0, 0) == 16.0f && C(0, 1) == 22.0f && C(1, 0) == 22.0f && C(1, 1) == 31.0f);
    auto S = C + C;
    CHECK(S(1, 1) == 62.0f);
    S -= C;
    CHECK(S(1, 1) == 31.0f);
    S *= 0.5f;
    CHECK(S(1, 1) == 15.5f);
    auto N = -S;
    CHECK(N(0, 0) == -S(0, 0));
}

void test_int_fallback() {
    // int has no CBLAS routine: every operator takes the loop path.
    DenseMatrix<int> A, B;
    CHECK(A.resize(2, 3).has_value() && B.resize(3, 2).has_value());
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) A(i, j) = static_cast<int>(i + j + 1);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j) B(i, j) = static_cast<int>(i * 2 + j);
    auto C = A * B;
    CHECK(C(0, 0) == 16 && C(0, 1) == 22 && C(1, 0) == 22 && C(1, 1) == 31);
    auto D = C - C;
    CHECK(D(1, 1) == 0);
    C /= 2;
    CHECK(C(1, 1) == 15); // integer division
}

void test_product_against_reference() {
    // Shapes that are not multiples of the cache-line padding (8 doubles).
    const std::size_t m = 37, k = 41, n = 23;
    auto A = make(m, k, [](std::size_t i, std::size_t j) { return std::sin(0.3 * i + 0.7 * j); });
    auto B = make(k, n, [](std::size_t i, std::size_t j) { return std::cos(0.5 * i - 0.2 * j); });
    auto C = A * B;
    CHECK(C.rows() == m && C.cols() == n);
    double worst = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            double ref = 0.0;
            for (std::size_t p = 0; p < k; ++p) ref += A(i, p) * B(p, j);
            worst = std::fmax(worst, std::fabs(C(i, j) - ref));
        }
    }
    CHECK(worst < 1e-12);
    // The product with an empty inner dimension is zero.
    DenseMatrix<double> E, Z;
    CHECK(E.resize(3, 0).has_value() && Z.resize(0, 2).has_value());
    auto P = E * Z;
    CHECK(P.rows() == 3 && P.cols() == 2 && P(2, 1) == 0.0);
}

void test_in_place_scaling_keeps_padding_out() {
    // Scaling a column-major matrix must touch only the active rows of each column.
    auto A = make(3, 2, [](std::size_t i, std::size_t j) { return 1.0 + i + 10.0 * j; });
    A *= 2.0;
    CHECK(A(2, 0) == 6.0 && A(2, 1) == 26.0);
    CHECK(A.lda() == 8);
}

} // namespace

int main() {
    test_add_sub_neg();
    test_scalar_ops();
    test_matmul();
    test_compound_in_place();
    test_shape_mismatch_throws();
    test_empty_matrices();
    test_float_path();
    test_int_fallback();
    test_product_against_reference();
    test_in_place_scaling_keeps_padding_out();
    std::printf("test_dense_arith: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
