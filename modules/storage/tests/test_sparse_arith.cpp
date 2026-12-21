/**
 * @file test_sparse_arith.cpp
 * @brief Tests for the scalar operators of CompressedMatrix (no external dependencies).
 */
#include <cstdio>
#include <vector>

#include "numina/sparse_arith.hpp"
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
using Trip = numina::matrix::Triplet<double>;

SparseMatrixCSR<double> sample() {
    // 3x4 with 5 entries: (0,0)=1 (0,2)=3 (1,1)=3 (2,0)=4 (2,3)=5
    const std::vector<Trip> t = {{0, 0, 1.0}, {0, 2, 3.0}, {1, 1, 3.0}, {2, 0, 4.0}, {2, 3, 5.0}};
    return SparseMatrixCSR<double>::from_triplets(3, 4, t).value();
}

void test_scalar_product_keeps_pattern() {
    auto A = sample();
    auto B = A * 2.0;
    CHECK(B.rows() == 3 && B.cols() == 4 && B.nnz() == 5);
    CHECK(B.shares_topology_with(A));
    CHECK(B.values()[0] == 2.0 && B.values()[4] == 10.0);
    // A is unchanged.
    CHECK(A.values()[0] == 1.0 && A.values()[4] == 5.0);
    CHECK(B.validate().has_value());
}

void test_left_scalar_and_compound() {
    auto A = sample();
    auto B = 3.0 * A;
    CHECK(B.values()[2] == 9.0);
    const double* before = A.values();
    A *= 0.5;
    CHECK(A.values() == before);          // no reallocation
    CHECK(A.values()[2] == 1.5);          // 3 * 0.5
    CHECK(A.values()[4] == 2.5);
    CHECK(B.shares_topology_with(A));     // 3 * A shares A's pattern, as A * s does
}

void test_scaling_by_zero_keeps_entries() {
    // Stored zeros stay in the pattern: scaling does not drop entries.
    auto Z = sample() * 0.0;
    CHECK(Z.nnz() == 5);
    CHECK(Z.values()[0] == 0.0);
    CHECK(Z.validate().has_value());
}

void test_csc() {
    const std::vector<numina::matrix::Triplet<double>> t = {{0, 0, 2.0}, {1, 2, 4.0}};
    auto C = SparseMatrixCSC<double>::from_triplets(2, 3, t).value();
    auto D = C * -1.0;
    CHECK(D.values()[0] == -2.0 && D.values()[1] == -4.0);
    CHECK(D.validate().has_value());
}

} // namespace

/// @brief Entry point: runs the sparse matrix arithmetic test cases of this file.
int main() {
    test_scalar_product_keeps_pattern();
    test_left_scalar_and_compound();
    test_scaling_by_zero_keeps_entries();
    test_csc();
    std::printf("test_sparse_arith: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
