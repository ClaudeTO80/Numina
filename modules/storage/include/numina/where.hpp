/**
 * @file where.hpp
 * @brief MATLAB-style element selection for DenseMatrix and CompressedMatrix.
 *
 * Two families of functions, both taking a predicate pred(T) -> bool:
 *  - find(A, pred): linear indices of the elements for which pred holds, as
 *    std::vector<std::size_t>, sorted in column-major order (MATLAB find).
 *    For (i, j) the linear index is i + j * rows().
 *  - where(A, pred): a 0/1 mask with the shape of A. The result is
 *    DenseMatrix<int> for a dense A and CompressedMatrix<int, I, M> for a
 *    sparse A.
 *
 * Sparse operands: the implicit zeros are part of the matrix, so they are
 * tested too. If pred(T{}) is false, the zeros never match and the cost is
 * O(nnz). If pred(T{}) is true, every zero matches, the result is dense in
 * its pattern (rows * cols entries) and the cost is O(rows * cols), the same
 * rule documented in sparse_compare.hpp.
 *
 * The predicate is any callable. A string expression evaluated element by
 * element is not part of this header yet; it is planned on top of ExprTk.
 *
 * The operand is left unchanged.
 */
#ifndef NUMINA_WHERE_HPP
#define NUMINA_WHERE_HPP

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>
#include <iterator>
#include <utility>
#include <vector>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::matrix {

/**
 * @brief Linear indices of the elements of a dense matrix for which pred holds.
 * @details Column-major order, index = i + j * rows(). The result is sorted.
 * @tparam T Element type.
 * @tparam P Callable with signature bool(const T&) (or bool(T)).
 */
template <typename T, typename P>
    requires std::predicate<P, const T&>
[[nodiscard]] std::vector<std::size_t> find(const DenseMatrix<T>& a, P pred) {
    std::vector<std::size_t> out;
    const std::size_t r = a.rows();
    const std::size_t c = a.cols();
    for (std::size_t j = 0; j < c; ++j) {
        for (std::size_t i = 0; i < r; ++i) {
            if (pred(a(i, j))) {
                out.push_back(i + j * r);
            }
        }
    }
    return out;
}

/**
 * @brief 0/1 mask with the shape of a dense matrix: 1 where pred holds.
 * @return DenseMatrix<int> of rows() x cols(), or the error from resize().
 */
template <typename T, typename P>
    requires std::predicate<P, const T&>
[[nodiscard]] std::expected<DenseMatrix<int>, Error> where(const DenseMatrix<T>& a, P pred) {
    DenseMatrix<int> mask;
    if (auto ok = mask.resize(a.rows(), a.cols()); !ok) {
        return std::unexpected(ok.error());
    }
    for (std::size_t j = 0; j < a.cols(); ++j) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            mask(i, j) = pred(a(i, j)) ? 1 : 0;
        }
    }
    return mask;
}

namespace detail_where {

/**
 * @brief Calls f(i, j, value) for every stored entry, in column-major order.
 *
 * The matrix is read through its CompressedView, so for CSR the slices are
 * rows and for CSC they are columns. Stored entries are sorted by the minor
 * index within each slice, so a merge over the slices gives column-major order
 * only after sorting the collected linear indices; callers do that.
 */
template <typename T, typename I, Major M, typename F>
void for_each_stored(const CompressedMatrix<T, I, M>& a, F f) {
    const auto v = a.view();
    const std::size_t majors = (M == Major::row) ? v.rows : v.cols;
    for (std::size_t p = 0; p < majors; ++p) {
        const std::size_t begin = static_cast<std::size_t>(v.major_ptr[p]);
        const std::size_t end = static_cast<std::size_t>(v.major_ptr[p + 1]);
        for (std::size_t k = begin; k < end; ++k) {
            const std::size_t q = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t i = (M == Major::row) ? p : q;
            const std::size_t j = (M == Major::row) ? q : p;
            f(i, j, v.values[k]);
        }
    }
}

}  // namespace detail_where

/**
 * @brief Linear indices of the elements of a sparse matrix for which pred holds.
 * @details Stored entries are tested directly. If pred(T{}) is true, the
 * positions that are not stored match too, so the list covers the whole matrix.
 * The result is sorted in column-major order, index = i + j * rows().
 */
template <typename T, typename I, Major M, typename P>
    requires std::predicate<P, const T&>
[[nodiscard]] std::vector<std::size_t> find(const CompressedMatrix<T, I, M>& a, P pred) {
    const std::size_t r = a.rows();
    const std::size_t c = a.cols();
    const bool zero_matches = pred(T{});

    std::vector<std::size_t> out;
    if (!zero_matches) {
        detail_where::for_each_stored(a, [&](std::size_t i, std::size_t j, const T& x) {
            if (pred(x)) {
                out.push_back(i + j * r);
            }
        });
        std::sort(out.begin(), out.end());
        return out;
    }

    // Zeros match: build the set of stored positions, then emit the complement.
    std::vector<unsigned char> stored(r * c, 0);
    std::vector<unsigned char> hit(r * c, 0);
    detail_where::for_each_stored(a, [&](std::size_t i, std::size_t j, const T& x) {
        const std::size_t lin = i + j * r;
        stored[lin] = 1;
        hit[lin] = pred(x) ? 1 : 0;
    });
    out.reserve(r * c);
    for (std::size_t lin = 0; lin < r * c; ++lin) {
        if (!stored[lin] || hit[lin]) {
            out.push_back(lin);
        }
    }
    return out;
}

/**
 * @brief 0/1 mask of a sparse matrix, as CompressedMatrix<int, I, M>.
 * @details Cost is O(nnz) when pred(T{}) is false. When it is true, every
 * implicit zero matches, so the pattern is dense: O(rows * cols).
 * The result keeps the major direction of A. Stored entries are sorted by minor
 * index within a slice, so each slice is built with a single merge pass.
 */
template <typename T, typename I, Major M, typename P>
    requires std::predicate<P, const T&>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
where(const CompressedMatrix<T, I, M>& a, P pred) {
    const auto v = a.view();
    const std::size_t r = a.rows();
    const std::size_t c = a.cols();
    const bool zero_matches = pred(T{});
    const std::size_t majors = (M == Major::row) ? r : c;
    const std::size_t minors = (M == Major::row) ? c : r;

    std::vector<I> ptr;
    std::vector<I> idx;
    ptr.reserve(majors + 1);
    ptr.push_back(I{0});
    for (std::size_t p = 0; p < majors; ++p) {
        std::size_t k = static_cast<std::size_t>(v.major_ptr[p]);
        const std::size_t end = static_cast<std::size_t>(v.major_ptr[p + 1]);
        if (zero_matches) {
            // Every position of the slice matches: walk all minors, consuming stored entries.
            for (std::size_t q = 0; q < minors; ++q) {
                const bool stored_here = k < end && static_cast<std::size_t>(v.minor_idx[k]) == q;
                const bool hit = stored_here ? pred(v.values[k]) : true;
                if (stored_here) {
                    ++k;
                }
                if (hit) {
                    idx.push_back(static_cast<I>(q));
                }
            }
        } else {
            // Only stored entries can match: O(nnz) overall.
            for (; k < end; ++k) {
                if (pred(v.values[k])) {
                    idx.push_back(v.minor_idx[k]);
                }
            }
        }
        ptr.push_back(static_cast<I>(idx.size()));
    }

    std::vector<int> vals(idx.size(), 1);
    return CompressedMatrix<int, I, M>::from_compressed(r, c, std::span<const I>(ptr),
                                                        std::span<const I>(idx),
                                                        std::span<const int>(vals));
}

}  // namespace numina::matrix

#endif  // NUMINA_WHERE_HPP
