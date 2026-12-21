/**
 * @file ginkgo.hpp
 * @brief Zero-copy binding of Numina storage to Ginkgo.
 *
 * The binding builds Ginkgo's views itself, so it never passes an lvalue array,
 * which Ginkgo would copy silently. After construction it also compares the
 * pointers Ginkgo reports with the Numina buffers. If they differ, the call
 * returns Error::copy_detected instead of a matrix that quietly owns a copy.
 *
 * Lifetime: the bound Ginkgo object does NOT own the data. The Numina matrix
 * must outlive it, and its structure must not change while it is in use.
 */
#ifndef NUMINA_BACKEND_GINKGO_BINDING_HPP
#define NUMINA_BACKEND_GINKGO_BINDING_HPP

#include <expected>
#include <memory>
#include <span>

#include <ginkgo/ginkgo.hpp>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::linalg {

/**
 * @brief Binds a CSR matrix to Ginkgo without copying its data.
 * @param exec Executor on which the Numina buffers reside.
 * @param A    CSR matrix; must outlive the returned object.
 * @return A read-only Ginkgo matrix wrapping A, or copy_detected.
 */
template <typename T, typename I>
[[nodiscard]] std::expected<std::unique_ptr<const gko::matrix::Csr<T, I>>, Error>
bind_csr(std::shared_ptr<const gko::Executor> exec, const matrix::SparseMatrixCSR<T, I>& A) {
    const auto v = A.view();
    auto mat = gko::matrix::Csr<T, I>::create_const(
        exec, gko::dim<2>{v.rows, v.cols},
        gko::detail::const_array_view<T>{exec, v.nnz, v.values},
        gko::detail::const_array_view<I>{exec, v.nnz, v.minor_idx},
        gko::detail::const_array_view<I>{exec, v.rows + 1, v.major_ptr});

    if (mat->get_const_values() != v.values ||
        mat->get_const_col_idxs() != v.minor_idx ||
        mat->get_const_row_ptrs() != v.major_ptr) {
        return std::unexpected(Error::copy_detected);
    }
    return mat;
}

/**
 * @brief Binds a mutable vector span to a Ginkgo dense column without copying.
 * @param exec Executor on which the data resides.
 * @param x    Vector data; must outlive the returned object.
 * @return A Ginkgo dense matrix (n x 1) wrapping x, or copy_detected.
 */
template <typename T>
[[nodiscard]] std::expected<std::unique_ptr<gko::matrix::Dense<T>>, Error>
bind_vector(std::shared_ptr<const gko::Executor> exec, std::span<T> x) {
    auto mat = gko::matrix::Dense<T>::create(
        exec, gko::dim<2>{x.size(), 1},
        gko::array<T>::view(exec, x.size(), x.data()), 1);
    if (mat->get_values() != x.data()) {
        return std::unexpected(Error::copy_detected);
    }
    return mat;
}

/**
 * @brief Binds a read-only vector span to a Ginkgo dense column without copying.
 * @param exec Executor on which the data resides.
 * @param x    Vector data; must outlive the returned object.
 * @return A read-only Ginkgo dense matrix (n x 1) wrapping x, or copy_detected.
 */
template <typename T>
[[nodiscard]] std::expected<std::unique_ptr<const gko::matrix::Dense<T>>, Error>
bind_const_vector(std::shared_ptr<const gko::Executor> exec, std::span<const T> x) {
    auto mat = gko::matrix::Dense<T>::create_const(
        exec, gko::dim<2>{x.size(), 1},
        gko::detail::const_array_view<T>{exec, x.size(), x.data()}, 1);
    if (mat->get_const_values() != x.data()) {
        return std::unexpected(Error::copy_detected);
    }
    return mat;
}

/**
 * @brief Applies a Ginkgo operator to bound vectors: out = op(in).
 *
 * Ginkgo deprecated apply() on Dense pointers, and the replacement takes
 * multivector views. The views are non-owning, so the data stay in place.
 *
 * @param op  Operator to apply; must outlive the call.
 * @param in  Input vector bound with bind_vector or bind_const_vector.
 * @param out Output vector bound with bind_vector.
 */
template <typename T>
void apply_vector(const gko::LinOp* op, const gko::matrix::Dense<T>* in,
                  gko::matrix::Dense<T>* out) {
    auto in_view = in->as_const_multivector_view();
    auto out_view = out->as_multivector_view();
    op->apply(in_view.get(), out_view.get());
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_GINKGO_BINDING_HPP
