/**
 * @file test_storage.cpp
 * @brief Unit tests for the dense storage layer (no external dependencies).
 *
 * These tests exercise only the storage and view logic. They deliberately do
 * not call BLIS, LAPACK, SuiteSparse or Ginkgo, so a failure here is a storage
 * bug and never a solver or linking bug.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

#include "numina/aligned_allocator.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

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

void test_aligned_allocator() {
    numina::matrix::AlignedAllocator<double, 64> alloc;
    for (std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{4097}}) {
        double* p = alloc.allocate(n);
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 64 == 0);
        alloc.deallocate(p, n);
    }
}

void test_padded_lda() {
    using numina::matrix::padded_lda;
    // double: 8 elements per cache line.
    CHECK(padded_lda<double>(0).value() == 8);
    CHECK(padded_lda<double>(1).value() == 8);
    CHECK(padded_lda<double>(8).value() == 8);
    CHECK(padded_lda<double>(9).value() == 16);
    // float: 16 elements per cache line.
    CHECK(padded_lda<float>(17).value() == 32);
    CHECK(padded_lda<float>(16).value() == 16);
}

void test_resize_and_alignment() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(5, 3).has_value());
    CHECK(a.rows() == 5);
    CHECK(a.cols() == 3);
    CHECK(a.lda() == 8);
    CHECK(reinterpret_cast<std::uintptr_t>(a.data()) % 64 == 0);
    CHECK(a.capacity() >= 8 * 3);
}

void test_element_access_and_view_agree() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(5, 3).has_value());
    for (std::size_t j = 0; j < a.cols(); ++j)
        for (std::size_t i = 0; i < a.rows(); ++i)
            a(i, j) = static_cast<double>(10 * i + j);

    auto v = a.view();
    CHECK(v.extent(0) == 5);
    CHECK(v.extent(1) == 3);
    CHECK(v.stride(0) == 1);
    CHECK(v.stride(1) == 8);
    // C++23 multidimensional subscript; std::mdspan has no operator().
    // Parentheses protect the comma from splitting the CHECK macro argument.
    CHECK((v[4, 2]) == 42.0);
    CHECK((a.cview()[2, 1]) == 21.0);

    // The raw column-major offset must agree with the view.
    CHECK(a.data()[4 + 2 * a.lda()] == 42.0);
}

void test_reuse_capacity_without_reallocation() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(5, 3).has_value());
    const double* p0 = a.data();

    CHECK(a.resize(4, 2).has_value());   // shrink
    CHECK(a.data() == p0);
    CHECK(a.resize(5, 3).has_value());   // grow back within capacity
    CHECK(a.data() == p0);
}

void test_growth_beyond_capacity_reallocates() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(2, 2).has_value());
    CHECK(a.resize(100, 100).has_value());
    CHECK(a.rows() == 100);
    CHECK(a.cols() == 100);
    CHECK(a.lda() == 104);
    CHECK(a.capacity() >= 104 * 100);
    CHECK(reinterpret_cast<std::uintptr_t>(a.data()) % 64 == 0);
}

void test_trim_releases_capacity() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(200, 200).has_value());
    CHECK(a.trim_to(2, 2).has_value());
    CHECK(a.lda() == 8);
    CHECK(a.capacity() == 8 * 2);
}

void test_move_leaves_source_empty() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(5, 3).has_value());
    a(3, 2) = 7.5;

    numina::matrix::DenseMatrix<double> b(std::move(a));
    CHECK(b.rows() == 5);
    CHECK(b.cols() == 3);
    CHECK(b(3, 2) == 7.5);
    CHECK(a.rows() == 0);
    CHECK(a.cols() == 0);
    CHECK(a.lda() == 0);
    CHECK(a.data() == nullptr);

    numina::matrix::DenseMatrix<double> c;
    c = std::move(b);
    CHECK(c.rows() == 5);
    CHECK(b.rows() == 0);
}

void test_clone_is_deep() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(3, 3).has_value());
    a(1, 1) = 2.0;

    numina::matrix::DenseMatrix<double> b = a.clone();
    CHECK(b.data() != a.data());
    CHECK(b(1, 1) == 2.0);
    b(1, 1) = 9.0;
    CHECK(a(1, 1) == 2.0);
}

void test_to_blas_matches_shape() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(5, 3).has_value());
    auto blas = a.to_blas();
    CHECK(blas.has_value());
    CHECK(blas->m == 5);
    CHECK(blas->n == 3);
    CHECK(blas->lda == 8);
    CHECK(blas->data == a.data());

    auto from_view = numina::matrix::DenseMatrix<double>::blas_from_view(a.view());
    CHECK(from_view.has_value());
    CHECK(from_view->lda == 8);
}

void test_blas_int_overflow_is_rejected_before_allocation() {
    numina::matrix::DenseMatrix<double> a;
    const std::size_t too_big =
        static_cast<std::size_t>(std::numeric_limits<numina::matrix::blas_int>::max()) + 1;
    auto r = a.resize(too_big, 1);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::blas_int_overflow);
    // Nothing was allocated.
    CHECK(a.capacity() == 0);
    CHECK(a.data() == nullptr);
}

void test_rows_zero_is_valid() {
    numina::matrix::DenseMatrix<double> a;
    CHECK(a.resize(0, 4).has_value());
    CHECK(a.lda() == 8);
    auto blas = a.to_blas();
    CHECK(blas.has_value());
    CHECK(blas->m == 0);
}

} // namespace

/// @brief Entry point: runs the dense and sparse storage test cases of this file.
int main() {
    test_aligned_allocator();
    test_padded_lda();
    test_resize_and_alignment();
    test_element_access_and_view_agree();
    test_reuse_capacity_without_reallocation();
    test_growth_beyond_capacity_reallocates();
    test_trim_releases_capacity();
    test_move_leaves_source_empty();
    test_clone_is_deep();
    test_to_blas_matches_shape();
    test_blas_int_overflow_is_rejected_before_allocation();
    test_rows_zero_is_valid();

    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
