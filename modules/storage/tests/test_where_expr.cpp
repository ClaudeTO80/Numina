/**
 * @file test_where_expr.cpp
 * @brief Tests for the text-predicate overloads of find() and where() (ExprTk).
 *
 * Each string expression is paired with the lambda that computes the same
 * predicate. Results must match the lambda results exactly, on dense and on
 * sparse (CSR and CSC) operands.
 */
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "numina/where_expr.hpp"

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

using numina::matrix::CompressedMatrix;
using numina::matrix::DenseMatrix;
using numina::Error;
using numina::matrix::Major;
using numina::matrix::Triplet;

DenseMatrix<double> random_dense(std::size_t r, std::size_t c, double density, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> val(-5.0, 5.0);
    std::bernoulli_distribution keep(density);
    DenseMatrix<double> d;
    (void)d.resize(r, c);
    for (std::size_t j = 0; j < c; ++j) {
        for (std::size_t i = 0; i < r; ++i) {
            d(i, j) = keep(gen) ? val(gen) : 0.0;
        }
    }
    return d;
}

template <Major M>
CompressedMatrix<double, int, M> to_sparse(const DenseMatrix<double>& d) {
    std::vector<Triplet<double>> trips;
    for (std::size_t j = 0; j < d.cols(); ++j) {
        for (std::size_t i = 0; i < d.rows(); ++i) {
            if (d(i, j) != 0.0) {
                trips.push_back({i, j, d(i, j)});
            }
        }
    }
    auto m = CompressedMatrix<double, int, M>::from_triplets(d.rows(), d.cols(), trips);
    return std::move(*m);
}

template <typename P>
std::vector<std::size_t> dense_find(const DenseMatrix<double>& d, P pred) {
    std::vector<std::size_t> out;
    for (std::size_t j = 0; j < d.cols(); ++j) {
        for (std::size_t i = 0; i < d.rows(); ++i) {
            if (pred(d(i, j))) {
                out.push_back(i + j * d.rows());
            }
        }
    }
    return out;
}

template <typename P>
DenseMatrix<int> dense_where(const DenseMatrix<double>& d, P pred) {
    DenseMatrix<int> m;
    (void)m.resize(d.rows(), d.cols());
    for (std::size_t j = 0; j < d.cols(); ++j) {
        for (std::size_t i = 0; i < d.rows(); ++i) {
            m(i, j) = pred(d(i, j)) ? 1 : 0;
        }
    }
    return m;
}

/// Expands a sparse 0/1 mask to a dense one, for comparison with the reference.
template <Major M>
DenseMatrix<int> expand_mask(const CompressedMatrix<int, int, M>& s) {
    DenseMatrix<int> d;
    (void)d.resize(s.rows(), s.cols());
    for (std::size_t j = 0; j < s.cols(); ++j) {
        for (std::size_t i = 0; i < s.rows(); ++i) {
            d(i, j) = 0;
        }
    }
    const auto v = s.view();
    const std::size_t majors = (M == Major::row) ? v.rows : v.cols;
    for (std::size_t p = 0; p < majors; ++p) {
        for (std::size_t k = static_cast<std::size_t>(v.major_ptr[p]);
             k < static_cast<std::size_t>(v.major_ptr[p + 1]); ++k) {
            const std::size_t q = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t i = (M == Major::row) ? p : q;
            const std::size_t j = (M == Major::row) ? q : p;
            d(i, j) = v.values[k];
        }
    }
    return d;
}

bool same_mask(const DenseMatrix<int>& a, const DenseMatrix<int>& b) {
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

/// One expression with its lambda equivalent. zero_matches tells which sparse path it takes.
struct Case {
    const char* text;
    bool (*pred)(double);
};

bool p_positive(double x) { return x > 0.0; }
bool p_nonnegative(double x) { return x >= 0.0; }
bool p_square_gt4(double x) { return x * x > 4.0; }
bool p_affine(double x) { return 2.0 * x - 1.0 > 0.0; }
bool p_zero(double x) { return x == 0.0; }

const Case kCases[] = {
    {"x > 0", p_positive},
    {"x >= 0", p_nonnegative},          // true on zero: dense sparse mask
    {"x * x > 4", p_square_gt4},        // false on zero
    {"2 * x - 1 > 0", p_affine},
    {"x == 0", p_zero},                 // true on zero
};

void test_dense(unsigned seed) {
    const auto d = random_dense(9, 13, 0.5, seed);
    for (const auto& c : kCases) {
        auto idx = numina::matrix::find(d, std::string_view(c.text));
        CHECK(idx.has_value());
        if (idx) {
            CHECK(*idx == dense_find(d, c.pred));
        }
        auto mask = numina::matrix::where(d, std::string_view(c.text));
        CHECK(mask.has_value());
        if (mask) {
            CHECK(same_mask(*mask, dense_where(d, c.pred)));
        }
    }
}

void test_sparse(unsigned seed, double density) {
    const auto d = random_dense(9, 13, density, seed);
    const auto row = to_sparse<Major::row>(d);
    const auto col = to_sparse<Major::col>(d);
    for (const auto& c : kCases) {
        auto fr = numina::matrix::find(row, std::string_view(c.text));
        auto fc = numina::matrix::find(col, std::string_view(c.text));
        CHECK(fr.has_value() && fc.has_value());
        if (fr && fc) {
            CHECK(*fr == dense_find(d, c.pred));
            CHECK(*fc == dense_find(d, c.pred));
        }
        auto wr = numina::matrix::where(row, std::string_view(c.text));
        auto wc = numina::matrix::where(col, std::string_view(c.text));
        CHECK(wr.has_value() && wc.has_value());
        if (wr && wc) {
            CHECK(same_mask(expand_mask(*wr), dense_where(d, c.pred)));
            CHECK(same_mask(expand_mask(*wc), dense_where(d, c.pred)));
        }
    }
}

void test_integer_elements() {
    DenseMatrix<int> m;
    (void)m.resize(2, 3);
    m(0, 0) = 1; m(1, 0) = 5;
    m(0, 1) = 2; m(1, 1) = 0;
    m(0, 2) = 7; m(1, 2) = 3;
    auto idx = numina::matrix::find(m, std::string_view("x > 1"));
    CHECK(idx.has_value());
    if (idx) {
        const std::vector<std::size_t> expect{1, 2, 4, 5};
        CHECK(*idx == expect);
    }
}

void test_errors() {
    DenseMatrix<double> d;
    (void)d.resize(2, 2);
    auto syntax = numina::matrix::find(d, std::string_view("x >"));
    CHECK(!syntax.has_value() && syntax.error() == Error::expression_error);
    auto unknown = numina::matrix::where(d, std::string_view("y > 0"));
    CHECK(!unknown.has_value() && unknown.error() == Error::expression_error);
    // Position is not allowed in the expression: only x is bound.
    auto position = numina::matrix::find(d, std::string_view("i == j"));
    CHECK(!position.has_value() && position.error() == Error::expression_error);
    auto empty = numina::matrix::find(d, std::string_view(""));
    CHECK(!empty.has_value() && empty.error() == Error::expression_error);
}

}  // namespace

int main() {
    for (unsigned seed = 1; seed <= 10; ++seed) {
        test_dense(seed);
        test_sparse(seed, 0.1);
        test_sparse(seed, 0.5);
        test_sparse(seed, 0.9);
    }
    test_integer_elements();
    test_errors();

    std::printf("test_where_expr: %d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
