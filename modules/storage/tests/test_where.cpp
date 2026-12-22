/**
 * @file test_where.cpp
 * @brief Tests for find() and where() on DenseMatrix and CompressedMatrix (no external dependencies).
 *
 * Every sparse result is compared against the dense result computed from the same
 * random matrix, so a sparse bug shows up as a mismatch with the dense reference.
 */
#include <cstdio>
#include <random>
#include <vector>

#include "numina/dense_matrix.hpp"
#include "numina/sparse_matrix.hpp"
#include "numina/where.hpp"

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
using numina::matrix::Major;
using numina::matrix::Triplet;

/// Random dense matrix with a given sparsity (probability of a nonzero entry).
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

/// Builds a sparse matrix holding the nonzeros of the dense reference.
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

/// Dense reference: linear indices where pred holds, column-major.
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

/// Dense reference mask as 0/1 values in the same shape.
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

// Predicates used in the tests. The first is false on zero, the second is true on zero.
auto positive = [](double x) { return x > 0.0; };
auto nonnegative = [](double x) { return x >= 0.0; };

void test_dense_find_order() {
    // Column-major order check on a known 2x3 matrix.
    DenseMatrix<double> d;
    (void)d.resize(2, 3);
    d(0, 0) = 1; d(1, 0) = -1;
    d(0, 1) = 2; d(1, 1) = 2;
    d(0, 2) = -3; d(1, 2) = 4;
    const auto idx = numina::matrix::find(d, positive);
    // Positive entries: (0,0)->0, (0,1)->2, (1,1)->3, (1,2)->5.
    const std::vector<std::size_t> expect{0, 2, 3, 5};
    CHECK(idx == expect);
}

void test_dense_where_shape() {
    auto d = random_dense(4, 7, 0.5, 11);
    auto m = numina::matrix::where(d, positive);
    CHECK(m.has_value());
    if (m) {
        CHECK(m->rows() == 4 && m->cols() == 7);
        CHECK(same_mask(*m, dense_where(d, positive)));
    }
}

void test_sparse_matches_dense(unsigned seed, double density) {
    const std::size_t r = 9, c = 13;
    const auto d = random_dense(r, c, density, seed);

    // Predicate false on zero: find and where must equal the dense reference.
    {
        const auto row = to_sparse<Major::row>(d);
        const auto col = to_sparse<Major::col>(d);
        CHECK(numina::matrix::find(row, positive) == dense_find(d, positive));
        CHECK(numina::matrix::find(col, positive) == dense_find(d, positive));

        auto mr = numina::matrix::where(row, positive);
        auto mc = numina::matrix::where(col, positive);
        CHECK(mr.has_value() && mc.has_value());
        if (mr && mc) {
            CHECK(same_mask(expand_mask(*mr), dense_where(d, positive)));
            CHECK(same_mask(expand_mask(*mc), dense_where(d, positive)));
        }
    }

    // Predicate true on zero: find and where must equal the dense reference too.
    {
        const auto row = to_sparse<Major::row>(d);
        const auto col = to_sparse<Major::col>(d);
        CHECK(numina::matrix::find(row, nonnegative) == dense_find(d, nonnegative));
        CHECK(numina::matrix::find(col, nonnegative) == dense_find(d, nonnegative));

        auto mr = numina::matrix::where(row, nonnegative);
        auto mc = numina::matrix::where(col, nonnegative);
        CHECK(mr.has_value() && mc.has_value());
        if (mr && mc) {
            CHECK(same_mask(expand_mask(*mr), dense_where(d, nonnegative)));
            CHECK(same_mask(expand_mask(*mc), dense_where(d, nonnegative)));
        }
    }
}

void test_sparse_no_match() {
    // All zeros: positive matches nothing, nonnegative matches everything.
    DenseMatrix<double> z;
    (void)z.resize(3, 4);
    for (std::size_t j = 0; j < 4; ++j) {
        for (std::size_t i = 0; i < 3; ++i) {
            z(i, j) = 0.0;
        }
    }
    const auto row = to_sparse<Major::row>(z);
    CHECK(numina::matrix::find(row, positive).empty());
    CHECK(numina::matrix::find(row, nonnegative).size() == 12);
}

}  // namespace

int main() {
    test_dense_find_order();
    test_dense_where_shape();
    for (unsigned seed = 1; seed <= 20; ++seed) {
        test_sparse_matches_dense(seed, 0.1);
        test_sparse_matches_dense(seed, 0.5);
        test_sparse_matches_dense(seed, 0.9);
    }
    test_sparse_no_match();

    std::printf("test_where: %d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
