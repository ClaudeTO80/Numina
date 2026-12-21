/**
 * @file test_sparse_compare.cpp
 * @brief Unit tests for the element-wise comparisons of CompressedMatrix (sparse_compare.hpp).
 *
 * Each expected value is written by hand on the same 2 x 3 example as
 * test_compare.cpp, so a failure points to a comparison and not to a helper.
 * The examples contain implicit zeros, which the comparisons must evaluate.
 * Both CSR and CSC are covered. Also checked: sparsity of the result when the
 * relation is zero on two zeros, full storage when it is one, shape mismatch
 * and stored NaN.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "numina/sparse_compare.hpp"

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

using numina::Error;
using numina::matrix::CompressedMatrix;
using numina::matrix::Major;
using numina::matrix::Triplet;

/// Value at (i, j) of a compressed matrix, 0 if not stored. Scans one slice.
template <typename T, typename I, Major M>
T at(const CompressedMatrix<T, I, M>& m, std::size_t i, std::size_t j) {
    const auto v = m.view();
    const std::size_t p = (M == Major::row) ? i : j;
    const std::size_t q = (M == Major::row) ? j : i;
    for (std::size_t k = static_cast<std::size_t>(v.major_ptr[p]);
         k < static_cast<std::size_t>(v.major_ptr[p + 1]); ++k) {
        if (static_cast<std::size_t>(v.minor_idx[k]) == q) {
            return v.values[k];
        }
    }
    return T{};
}

/// Builds a rows x cols matrix in format M from a list of triplets.
template <typename T, Major M>
CompressedMatrix<T, std::int32_t, M> build(std::size_t rows, std::size_t cols,
                                           const std::vector<Triplet<T>>& entries) {
    auto m = CompressedMatrix<T, std::int32_t, M>::from_triplets(rows, cols, entries);
    if (!m) {
        throw std::runtime_error("from_triplets failed in test helper");
    }
    return std::move(*m);
}

/// Row-major expected 2 x 3 result: values[i * 3 + j].
template <typename R>
void expect_all(const R& r, const int (&v)[6]) {
    CHECK(r.rows() == 2 && r.cols() == 3);
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK(at(r, i, j) == v[i * 3 + j]);
        }
    }
}

/// Runs every check of the 2 x 3 example in one format.
template <Major M>
void run_example(const char* label) {
    namespace nm = numina::matrix;
    // a = | 1  5  3 |   (a(1,1) is not stored: implicit zero)
    //     | 4  .  -2 |
    // b = | 2  5  1 |
    //     | 4  -1 -2 |
    const auto a = build<int, M>(2, 3, {{0, 0, 1}, {0, 1, 5}, {0, 2, 3}, {1, 0, 4}, {1, 2, -2}});
    const auto b = build<int, M>(2, 3, {{0, 0, 2}, {0, 1, 5}, {0, 2, 1}, {1, 0, 4}, {1, 1, -1}, {1, 2, -2}});
    std::fprintf(stderr, "[%s]\n", label);

    {
        auto r = nm::compare_three_way(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {-1, 0, 1, 0, 1, 0};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }
    {
        auto r = nm::less(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {1, 0, 0, 0, 0, 0};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }
    {
        auto r = nm::less_equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {1, 1, 0, 1, 0, 1};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }
    {
        auto r = nm::greater(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 0, 1, 0, 1, 0};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }
    {
        auto r = nm::greater_equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 1, 1, 1, 1, 1};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }
    {
        auto r = nm::equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 1, 0, 1, 0, 1};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*r, expect);
        }
    }

    // Sparsity: sign(a - a) and a < a store nothing; equal(a, a) stores everything.
    {
        auto z = nm::compare_three_way(a, a);
        CHECK(z.has_value() && z->nnz() == 0);
        auto l = nm::less(a, a);
        CHECK(l.has_value() && l->nnz() == 0);
        auto e = nm::equal(a, a);
        CHECK(e.has_value() && e->nnz() == 6);
    }

    // Operands are unchanged.
    CHECK(a.nnz() == 5 && b.nnz() == 6);
    CHECK(at(a, 1, 1) == 0 && at(b, 1, 1) == -1);

    // Two empty matrices: compare_three_way is empty; the 1-on-zeros relations are full.
    {
        const auto e1 = build<int, M>(2, 3, {});
        const auto e2 = build<int, M>(2, 3, {});
        auto z = nm::compare_three_way(e1, e2);
        CHECK(z.has_value() && z->nnz() == 0);
        auto q = nm::less_equal(e1, e2);
        CHECK(q.has_value() && q->nnz() == 6);
        if (q) {
            const int ones[6] = {1, 1, 1, 1, 1, 1};
            expect_all<CompressedMatrix<int, std::int32_t, M>>(*q, ones);
        }
    }

    // Shape mismatch -> dimension_mismatch.
    {
        const auto c = build<int, M>(3, 2, {});
        auto r1 = nm::compare_three_way(a, c);
        CHECK(!r1.has_value() && r1.error() == Error::dimension_mismatch);
        auto r2 = nm::equal(a, c);
        CHECK(!r2.has_value() && r2.error() == Error::dimension_mismatch);
    }
}

} // namespace

/// @brief Entry point: runs the element-wise comparisons of sparse matrices test cases of this file.
int main() {
    run_example<Major::row>("CSR");
    run_example<Major::col>("CSC");

    // Stored NaN in either operand -> unordered_values, no partial result.
    {
        namespace nm = numina::matrix;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const auto n = build<double, Major::row>(1, 2, {{0, 0, 1.0}, {0, 1, nan}});
        const auto o = build<double, Major::row>(1, 2, {{0, 0, 2.0}, {0, 1, 2.0}});
        auto r1 = nm::compare_three_way(n, o);
        CHECK(!r1.has_value() && r1.error() == Error::unordered_values);
        auto r2 = nm::less(o, n);
        CHECK(!r2.has_value() && r2.error() == Error::unordered_values);
        auto r3 = nm::equal(n, n);
        CHECK(!r3.has_value() && r3.error() == Error::unordered_values);
    }

    if (g_failures == 0) {
        std::printf("test_sparse_compare: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_sparse_compare: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
