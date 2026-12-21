/**
 * @file ginkgo_zero_copy.cpp
 * @brief Verifies that Numina-owned CSR and vector buffers can be handed to
 *        Ginkgo without a copy, and detects the silent-copy case.
 *
 * Zero-copy is checked by pointer identity, not assumed: Ginkgo's accessors
 * must return the exact addresses of the buffers Numina owns. The matrix is a
 * 1D Laplacian (tridiagonal), so its CSR arrays are small and known.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <ginkgo/ginkgo.hpp>

#include "numina/aligned_allocator.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

/// @brief Records a failed check with its location and aborts the prototype.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

using value_type = double;
using index_type = std::int32_t;
using numina_vec = std::vector<value_type, numina::matrix::AlignedAllocator<value_type>>;
using numina_idx = std::vector<index_type, numina::matrix::AlignedAllocator<index_type>>;

// Tridiagonal 1D Laplacian: 2 on the diagonal, -1 off-diagonal, sorted columns.
void build_laplacian(index_type n, numina_vec& values, numina_idx& cols, numina_idx& ptrs) {
    ptrs.assign(1, 0);
    for (index_type i = 0; i < n; ++i) {
        if (i > 0) { cols.push_back(i - 1); values.push_back(-1.0); }
        cols.push_back(i); values.push_back(2.0);
        if (i + 1 < n) { cols.push_back(i + 1); values.push_back(-1.0); }
        ptrs.push_back(static_cast<index_type>(cols.size()));
    }
}

// Reference SpMV, used to check Ginkgo's result independently.
numina_vec reference_spmv(const numina_vec& x, const numina_vec& v,
                          const numina_idx& c, const numina_idx& p) {
    numina_vec y(x.size(), 0.0);
    for (std::size_t i = 0; i + 1 < p.size(); ++i)
        for (index_type k = p[i]; k < p[i + 1]; ++k)
            y[i] += v[k] * x[c[k]];
    return y;
}

void test_zero_copy_const_matrix(const std::shared_ptr<const gko::Executor>& exec) {
    const index_type n = 100;
    numina_vec values; numina_idx cols, ptrs;
    build_laplacian(n, values, cols, ptrs);
    const auto nnz = static_cast<gko::size_type>(values.size());

    // Read-only wrap: create_const takes a const_array_view rvalue.
    auto A = gko::matrix::Csr<value_type, index_type>::create_const(
        exec, gko::dim<2>{n, n},
        gko::detail::const_array_view<value_type>{exec, nnz, values.data()},
        gko::detail::const_array_view<index_type>{exec, nnz, cols.data()},
        gko::detail::const_array_view<index_type>{exec, ptrs.size(), ptrs.data()});

    CHECK(A->get_const_values() == values.data());
    CHECK(A->get_const_col_idxs() == cols.data());
    CHECK(A->get_const_row_ptrs() == ptrs.data());

    // SpMV result must match the independent reference.
    numina_vec x(n, 1.0), y(n, 0.0);
    auto x_mat = gko::matrix::Dense<value_type>::create(
        exec, gko::dim<2>{static_cast<gko::size_type>(n), 1},
        gko::array<value_type>::view(exec, n, x.data()), 1);
    auto y_mat = gko::matrix::Dense<value_type>::create(
        exec, gko::dim<2>{static_cast<gko::size_type>(n), 1},
        gko::array<value_type>::view(exec, n, y.data()), 1);
    A->apply(x_mat.get(), y_mat.get());
    const auto ref = reference_spmv(x, values, cols, ptrs);
    double max_err = 0.0;
    for (index_type i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(y[i] - ref[i]));
    CHECK(max_err < 1e-12);

    // Mutating our buffer is visible to Ginkgo: it is the same memory.
    values[0] = 4.0;
    CHECK(A->get_const_values()[0] == 4.0);
}

void test_zero_copy_mutable_matrix(const std::shared_ptr<const gko::Executor>& exec) {
    const index_type n = 64;
    numina_vec values; numina_idx cols, ptrs;
    build_laplacian(n, values, cols, ptrs);
    const auto nnz = static_cast<gko::size_type>(values.size());

    // Mutable wrap: array::view is non-owning; the rvalue avoids a copy.
    auto A = gko::matrix::Csr<value_type, index_type>::create(
        exec, gko::dim<2>{n, n},
        gko::array<value_type>::view(exec, nnz, values.data()),
        gko::array<index_type>::view(exec, nnz, cols.data()),
        gko::array<index_type>::view(exec, ptrs.size(), ptrs.data()));

    CHECK(A->get_values() == values.data());
    CHECK(A->get_col_idxs() == cols.data());
    CHECK(A->get_row_ptrs() == ptrs.data());
}

void test_silent_copy_is_detected(const std::shared_ptr<const gko::Executor>& exec) {
    const index_type n = 16;
    numina_vec values; numina_idx cols, ptrs;
    build_laplacian(n, values, cols, ptrs);
    const auto nnz = static_cast<gko::size_type>(values.size());

    // Hazard: an lvalue array is copied, not wrapped. Ginkgo gives no warning.
    auto v_arr = gko::array<value_type>::view(exec, nnz, values.data());
    auto c_arr = gko::array<index_type>::view(exec, nnz, cols.data());
    auto p_arr = gko::array<index_type>::view(exec, ptrs.size(), ptrs.data());
    auto A = gko::matrix::Csr<value_type, index_type>::create(
        exec, gko::dim<2>{n, n}, v_arr, c_arr, p_arr);  // lvalues -> copies

    CHECK(A->get_values() != values.data());
    std::printf("silent-copy case: Ginkgo values at %p, Numina buffer at %p (copy, as documented)\n",
                static_cast<const void*>(A->get_values()),
                static_cast<const void*>(values.data()));
}

void test_dense_zero_copy(const std::shared_ptr<const gko::Executor>& exec) {
    const index_type n = 32;
    numina_vec x(n, 3.0);
    auto x_mat = gko::matrix::Dense<value_type>::create(
        exec, gko::dim<2>{static_cast<gko::size_type>(n), 1},
        gko::array<value_type>::view(exec, n, x.data()), 1);
    CHECK(x_mat->get_const_values() == x.data());
}

} // namespace

/// @brief Entry point: runs the zero-copy Ginkgo prototype.
int main() {
    auto exec = gko::ReferenceExecutor::create();
    test_zero_copy_const_matrix(exec);
    test_zero_copy_mutable_matrix(exec);
    test_silent_copy_is_detected(exec);
    test_dense_zero_copy(exec);
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
