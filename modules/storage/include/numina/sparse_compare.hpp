/**
 * @file sparse_compare.hpp
 * @brief Element-wise comparisons of CompressedMatrix, as named functions.
 *
 * Same API as compare.hpp, overloaded for CompressedMatrix<T, I, M>:
 *  - compare_three_way(A, B): -1, 0, 1 as the sign of a - b.
 *  - less, less_equal, greater, greater_equal, equal: 0/1 masks.
 *
 * The result is a CompressedMatrix<int, I, M> with the same major direction
 * (and index type) as the operands. Positions that are not stored in either
 * operand are zeros, and the comparison is evaluated on them too.
 *
 * Cost depends on the relation:
 *  - If the relation gives 0 for two zeros (compare_three_way, less, greater),
 *    the work and the result are sparse: O(nnz(A) + nnz(B)) and the result
 *    stores only the nonzero comparisons.
 *  - If it gives 1 for two zeros (less_equal, greater_equal, equal), every
 *    position of the matrix is 1 in the result. The result is stored in full,
 *    with rows * cols entries, and the work is O(rows * cols). Use the dense
 *    functions in compare.hpp for such cases.
 *
 * Every function requires the same shape: otherwise it returns
 * Error::dimension_mismatch. For floating-point types, a stored NaN in either
 * operand returns Error::unordered_values and no partial result is produced.
 * Operands are left unchanged.
 */
#ifndef NUMINA_SPARSE_COMPARE_HPP
#define NUMINA_SPARSE_COMPARE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <type_traits>
#include <vector>

#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::matrix {

namespace detail_sparse {

/// True if x is a NaN; always false for non-floating-point types.
template <typename T>
[[nodiscard]] bool is_unordered(T x) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(x);
    } else {
        (void)x;
        return false;
    }
}

/// Element-wise f over the two operands, returning a CompressedMatrix<int, I, M>.
template <typename T, typename I, Major M, typename F>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
compare_sparse(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b, F f) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const auto va = a.view();
    const auto vb = b.view();
    for (std::size_t k = 0; k < va.nnz; ++k) {
        if (is_unordered(va.values[k])) {
            return std::unexpected(Error::unordered_values);
        }
    }
    for (std::size_t k = 0; k < vb.nnz; ++k) {
        if (is_unordered(vb.values[k])) {
            return std::unexpected(Error::unordered_values);
        }
    }

    // md: number of major slices; nd: minor dimension (positions per slice).
    const std::size_t md = (M == Major::row) ? a.rows() : a.cols();
    const std::size_t nd = (M == Major::row) ? a.cols() : a.rows();
    // A relation that is nonzero on two zeros needs every position in the output.
    const bool dense_out = f(T{}, T{}) != 0;

    std::vector<Triplet<int>> out;
    for (std::size_t p = 0; p < md; ++p) {
        std::size_t ia = static_cast<std::size_t>(va.major_ptr[p]);
        const std::size_t ea = static_cast<std::size_t>(va.major_ptr[p + 1]);
        std::size_t ib = static_cast<std::size_t>(vb.major_ptr[p]);
        const std::size_t eb = static_cast<std::size_t>(vb.major_ptr[p + 1]);

        auto emit = [&out, p](std::size_t q, int r) {
            if (r == 0) {
                return;
            }
            if constexpr (M == Major::row) {
                out.push_back({p, q, r});
            } else {
                out.push_back({q, p, r});
            }
        };

        if (dense_out) {
            // Every minor position q is visited; stored entries are consumed in order.
            for (std::size_t q = 0; q < nd; ++q) {
                T xa{};
                T xb{};
                if (ia < ea && static_cast<std::size_t>(va.minor_idx[ia]) == q) {
                    xa = va.values[ia++];
                }
                if (ib < eb && static_cast<std::size_t>(vb.minor_idx[ib]) == q) {
                    xb = vb.values[ib++];
                }
                emit(q, f(xa, xb));
            }
        } else {
            // Only the union of stored positions can be nonzero.
            constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
            while (ia < ea || ib < eb) {
                const std::size_t qa = ia < ea ? static_cast<std::size_t>(va.minor_idx[ia]) : none;
                const std::size_t qb = ib < eb ? static_cast<std::size_t>(vb.minor_idx[ib]) : none;
                const std::size_t q = std::min(qa, qb);
                T xa{};
                T xb{};
                if (qa == q) {
                    xa = va.values[ia++];
                }
                if (qb == q) {
                    xb = vb.values[ib++];
                }
                emit(q, f(xa, xb));
            }
        }
    }
    return CompressedMatrix<int, I, M>::from_triplets(a.rows(), a.cols(), out);
}

} // namespace detail_sparse

/// Element-wise sign of a - b: -1 where a < b, 0 where a == b, 1 where a > b.
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
compare_three_way(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) {
        return static_cast<int>(y < x) - static_cast<int>(x < y);
    });
}

/// Element-wise a < b as 0/1.
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
less(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) { return static_cast<int>(x < y); });
}

/// Element-wise a <= b as 0/1. Stores every position (see the file comment).
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
less_equal(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) { return static_cast<int>(x <= y); });
}

/// Element-wise a > b as 0/1.
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
greater(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) { return static_cast<int>(x > y); });
}

/// Element-wise a >= b as 0/1. Stores every position (see the file comment).
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
greater_equal(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) { return static_cast<int>(x >= y); });
}

/// Element-wise a == b as 0/1. Stores every position (see the file comment).
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
equal(const CompressedMatrix<T, I, M>& a, const CompressedMatrix<T, I, M>& b) {
    return detail_sparse::compare_sparse(a, b, [](T x, T y) { return static_cast<int>(x == y); });
}

} // namespace numina::matrix

#endif // NUMINA_SPARSE_COMPARE_HPP
