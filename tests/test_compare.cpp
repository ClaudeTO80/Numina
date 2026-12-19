/**
 * @file test_compare.cpp
 * @brief Unit tests for the element-wise comparisons in compare.hpp (no external dependencies).
 *
 * Each expected matrix is written by hand on a fixed example, so a failure
 * points to a comparison and not to a helper. Covers the -1/0/1 sign, the 0/1
 * masks, shape mismatch, NaN rejection and the operands' immutability.
 */
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "numina/compare.hpp"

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
using numina::matrix::DenseMatrix;

/// Builds a rows x cols matrix with element (i, j) = f(i, j).
template <typename T, typename F>
DenseMatrix<T> make(std::size_t rows, std::size_t cols, F f) {
    DenseMatrix<T> m;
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

/// True if an int matrix holds exactly the given values (row-major list, 2 x 3 for the examples).
bool is_2x3(const DenseMatrix<int>& m, const int (&v)[6]) {
    if (m.rows() != 2 || m.cols() != 3) {
        return false;
    }
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            if (m(i, j) != v[i * 3 + j]) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

/// @brief Entry point: runs the element-wise comparisons of dense matrices test cases of this file.
int main() {
    namespace nm = numina::matrix;

    // a and b, 2 x 3, integers. Row-major view:
    //   a = | 1  5  3 |     b = | 2  5  1 |
    //       | 4  0 -2 |         | 4 -1 -2 |
    auto a = make<int>(2, 3, [](std::size_t i, std::size_t j) {
        const int av[2][3] = {{1, 5, 3}, {4, 0, -2}};
        return av[i][j];
    });
    auto b = make<int>(2, 3, [](std::size_t i, std::size_t j) {
        const int bv[2][3] = {{2, 5, 1}, {4, -1, -2}};
        return bv[i][j];
    });

    // compare_three_way: sign(a - b)
    {
        auto r = nm::compare_three_way(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {-1, 0, 1, 0, 1, 0};
            CHECK(is_2x3(*r, expect));
        }
    }
    // less: a < b
    {
        auto r = nm::less(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {1, 0, 0, 0, 0, 0};
            CHECK(is_2x3(*r, expect));
        }
    }
    // less_equal: a <= b
    {
        auto r = nm::less_equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {1, 1, 0, 1, 0, 1};
            CHECK(is_2x3(*r, expect));
        }
    }
    // greater: a > b
    {
        auto r = nm::greater(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 0, 1, 0, 1, 0};
            CHECK(is_2x3(*r, expect));
        }
    }
    // greater_equal: a >= b
    {
        auto r = nm::greater_equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 1, 1, 1, 1, 1};
            CHECK(is_2x3(*r, expect));
        }
    }
    // equal: a == b
    {
        auto r = nm::equal(a, b);
        CHECK(r.has_value());
        if (r) {
            const int expect[6] = {0, 1, 0, 1, 0, 1};
            CHECK(is_2x3(*r, expect));
        }
    }

    // Self-comparison: sign(a - a) is zero everywhere; equal(a, a) is all ones.
    {
        auto z = nm::compare_three_way(a, a);
        CHECK(z.has_value());
        if (z) {
            const int expect[6] = {0, 0, 0, 0, 0, 0};
            CHECK(is_2x3(*z, expect));
        }
        auto e = nm::equal(a, a);
        CHECK(e.has_value());
        if (e) {
            const int expect[6] = {1, 1, 1, 1, 1, 1};
            CHECK(is_2x3(*e, expect));
        }
    }

    // Operands are unchanged.
    CHECK(a(0, 0) == 1 && a(1, 2) == -2 && b(0, 2) == 1 && b(1, 1) == -1);

    // Shape mismatch -> dimension_mismatch, for every function.
    {
        auto c = make<int>(3, 2, [](std::size_t, std::size_t) { return 0; });
        auto r1 = nm::compare_three_way(a, c);
        CHECK(!r1.has_value() && r1.error() == Error::dimension_mismatch);
        auto r2 = nm::less(a, c);
        CHECK(!r2.has_value() && r2.error() == Error::dimension_mismatch);
        auto r3 = nm::equal(a, c);
        CHECK(!r3.has_value() && r3.error() == Error::dimension_mismatch);
        // Same number of elements, different shape: still a mismatch.
        auto t = make<int>(3, 2, [](std::size_t, std::size_t) { return 1; });
        auto r4 = nm::greater(a, t);
        CHECK(!r4.has_value() && r4.error() == Error::dimension_mismatch);
    }

    // Empty matrices compare to an empty result of the same shape.
    {
        DenseMatrix<int> e1;
        DenseMatrix<int> e2;
        CHECK(e1.resize(0, 0).has_value() && e2.resize(0, 0).has_value());
        auto r = nm::compare_three_way(e1, e2);
        CHECK(r.has_value());
        if (r) {
            CHECK(r->rows() == 0 && r->cols() == 0);
        }
    }

    // Doubles: ordering and sign, including negative zero equal to zero.
    {
        auto x = make<double>(1, 3, [](std::size_t, std::size_t j) {
            const double xv[3] = {-0.0, 1.5, -2.0};
            return xv[j];
        });
        auto y = make<double>(1, 3, [](std::size_t, std::size_t j) {
            const double yv[3] = {0.0, -1.5, -2.0};
            return yv[j];
        });
        auto r = nm::compare_three_way(x, y);
        CHECK(r.has_value());
        if (r) {
            CHECK((*r)(0, 0) == 0);
            CHECK((*r)(0, 1) == 1);
            CHECK((*r)(0, 2) == 0);
        }
        auto q = nm::equal(x, y);
        CHECK(q.has_value());
        if (q) {
            CHECK((*q)(0, 0) == 1 && (*q)(0, 1) == 0 && (*q)(0, 2) == 1);
        }
    }

    // NaN in either operand -> unordered_values, no partial result.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        auto n = make<double>(1, 2, [nan](std::size_t, std::size_t j) {
            return j == 0 ? 1.0 : nan;
        });
        auto o = make<double>(1, 2, [](std::size_t, std::size_t) { return 2.0; });
        auto r1 = nm::compare_three_way(n, o);
        CHECK(!r1.has_value() && r1.error() == Error::unordered_values);
        auto r2 = nm::less(o, n);
        CHECK(!r2.has_value() && r2.error() == Error::unordered_values);
        auto r3 = nm::equal(n, n);
        CHECK(!r3.has_value() && r3.error() == Error::unordered_values);
    }

    // Integer types have no NaN: the NaN check is a no-op for them.
    {
        auto r = nm::greater_equal(a, a);
        CHECK(r.has_value());
    }

    if (g_failures == 0) {
        std::printf("test_compare: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_compare: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
