/**
 * @file test_sparse.cpp
 * @brief Unit tests for CompressedMatrix (CSR/CSC). No external dependencies.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "numina/sparse_matrix.hpp"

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

using T = double;
using Tr = numina::Triplet<T>;

// 3x4 matrix:
//   [ 1 0 2 0 ]
//   [ 0 3 0 0 ]
//   [ 4 0 0 5 ]
// Input order is shuffled on purpose, and (0,2) is given twice (2 + 1 = 3 sums).
std::vector<Tr> sample_triplets() {
    return {
        {2, 3, 5.0}, {0, 2, 2.0}, {1, 1, 3.0}, {0, 0, 1.0}, {2, 0, 4.0}, {0, 2, 1.0},
    };
}

// Dense reconstruction, used as an oracle for every format conversion.
template <typename M>
std::vector<T> to_dense(const M& m) {
    const auto v = m.view();
    std::vector<T> d(v.rows * v.cols, 0.0);
    const std::size_t md = (M::major == numina::Major::row) ? v.rows : v.cols;
    for (std::size_t i = 0; i < md; ++i)
        for (auto k = v.major_ptr[i]; k < v.major_ptr[i + 1]; ++k) {
            const std::size_t j = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M::major == numina::Major::row) ? i : j;
            const std::size_t c = (M::major == numina::Major::row) ? j : i;
            d[r * v.cols + c] = v.values[k];
        }
    return d;
}

const std::vector<T> kExpectedDense = {
    1, 0, 3, 0,
    0, 3, 0, 0,
    4, 0, 0, 5,
};

void test_from_triplets_csr() {
    auto r = numina::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets());
    CHECK(r.has_value());
    auto& A = *r;
    CHECK(A.rows() == 3 && A.cols() == 4);
    CHECK(A.nnz() == 5);  // six inputs, one duplicate merged
    CHECK(A.validate().has_value());
    CHECK(to_dense(A) == kExpectedDense);

    // Row pointers for CSR: rows 0,1,2 hold 2,1,2 entries.
    const auto v = A.view();
    CHECK(v.major_ptr[0] == 0 && v.major_ptr[1] == 2 && v.major_ptr[2] == 3 && v.major_ptr[3] == 5);
}

void test_from_triplets_rejects_out_of_range() {
    std::vector<Tr> bad = {{3, 0, 1.0}};  // row 3 in a 3-row matrix
    auto r = numina::SparseMatrixCSR<T>::from_triplets(3, 4, bad);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::index_out_of_range);
}

void test_convert_csr_to_csc_and_back() {
    auto csr = numina::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    auto csc = csr.convert<numina::Major::col>();
    CHECK(csc.validate().has_value());
    CHECK(csc.nnz() == csr.nnz());
    CHECK(to_dense(csc) == kExpectedDense);

    auto back = csc.convert<numina::Major::row>();
    CHECK(back.validate().has_value());
    CHECK(to_dense(back) == kExpectedDense);
}

void test_convert_keeps_minor_indices_sorted() {
    // A denser pattern, so that sorting bugs in the transposition would show.
    std::vector<Tr> t;
    for (std::size_t i = 0; i < 20; ++i)
        for (std::size_t j = 0; j < 20; ++j)
            if ((i * 7 + j * 3) % 5 == 0) t.push_back({i, j, static_cast<T>(i * 100 + j)});
    auto csr = numina::SparseMatrixCSR<T>::from_triplets(20, 20, t).value();
    auto csc = csr.convert<numina::Major::col>();
    CHECK(csc.validate().has_value());  // validate() enforces strictly increasing minors
    CHECK(to_dense(csc) == to_dense(csr));
}

void test_update_values_in_place() {
    auto A = numina::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    const T* before = A.values();
    std::vector<T> nv(A.nnz(), 2.0);
    CHECK(A.update_values(nv).has_value());
    CHECK(A.values() == before);  // same buffer, no reallocation
    CHECK(A.values()[0] == 2.0);

    std::vector<T> wrong(A.nnz() + 1, 0.0);
    auto r = A.update_values(wrong);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::invalid_structure);
}

void test_buffers_are_aligned() {
    auto A = numina::SparseMatrixCSC<T>::from_triplets(3, 4, sample_triplets()).value();
    CHECK(reinterpret_cast<std::uintptr_t>(A.values()) % 64 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(A.minor_idx()) % 64 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(A.major_ptr()) % 64 == 0);
}

void test_move_leaves_source_empty() {
    auto A = numina::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    numina::SparseMatrixCSR<T> B(std::move(A));
    CHECK(B.nnz() == 5);
    CHECK(A.rows() == 0 && A.cols() == 0);
    CHECK(A.values() == nullptr);
}

void test_empty_matrix() {
    auto r = numina::SparseMatrixCSR<T>::from_triplets(4, 4, {});
    CHECK(r.has_value());
    CHECK(r->nnz() == 0);
    CHECK(r->validate().has_value());
    auto csc = r->convert<numina::Major::col>();
    CHECK(csc.validate().has_value());
}

} // namespace

int main() {
    test_from_triplets_csr();
    test_from_triplets_rejects_out_of_range();
    test_convert_csr_to_csc_and_back();
    test_convert_keeps_minor_indices_sorted();
    test_update_values_in_place();
    test_buffers_are_aligned();
    test_move_leaves_source_empty();
    test_empty_matrix();

    std::printf("%d/%d sparse checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
