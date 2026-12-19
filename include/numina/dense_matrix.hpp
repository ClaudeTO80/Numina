/**
 * @file dense_matrix.hpp
 * @brief Move-only, column-major dense matrix with padded leading dimension.
 *
 * Storage is a std::vector over AlignedAllocator<T, 64>. The leading
 * dimension (lda) is padded so that every column starts on a cache-line
 * boundary. Views are std::mdspan with std::layout_stride, which models the
 * padding exactly; to_blas() validates a view before it is handed to BLIS or
 * LAPACK.
 *
 * @note Contents are indefinite after resize(): capacity is reused for speed,
 *       so no data from the previous shape is preserved.
 */
#ifndef NUMINA_DENSE_MATRIX_HPP
#define NUMINA_DENSE_MATRIX_HPP

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/aligned_allocator.hpp"
#include "numina/error.hpp"

namespace numina::matrix {

/**
 * @brief Integer type used by the BLAS/LAPACK ABI.
 *
 * Defined as std::int32_t (LP64) by default. Compile with -DNUMINA_BLAS_ILP64
 * to select std::int64_t, which must match the integer size the external
 * BLIS and LAPACK builds were compiled with.
 */
#if defined(NUMINA_BLAS_ILP64)
using blas_int = std::int64_t;
#else
using blas_int = std::int32_t;
#endif

/// Two-dimensional extents with std::size_t indices.
using dims2 = std::dextents<std::size_t, 2>;

/// Non-owning, column-major view with explicit strides (padding-aware).
template <typename T>
using dense_view = std::mdspan<T, dims2, std::layout_stride>;

/**
 * @brief Pointer, dimensions and leading dimension in the form BLAS expects.
 * @tparam T Element type.
 */
template <typename T>
struct BlasMatrix {
    /// Pointer to the first element of the active area. The pointer is not owned.
    T* data;
    blas_int m;   ///< number of rows
    blas_int n;   ///< number of columns
    blas_int lda; ///< leading dimension, >= max(1, m)
};

/**
 * @brief Number of T elements that fill one cache line.
 * @tparam T Element type; sizeof(T) must divide kAlignment.
 */
template <typename T>
[[nodiscard]] constexpr std::size_t line_elems() noexcept {
    static_assert(kAlignment % sizeof(T) == 0,
                  "sizeof(T) must divide the cache-line size");
    return kAlignment / sizeof(T);
}

/**
 * @brief Leading dimension padded to a whole number of cache lines.
 *
 * @details The padded leading dimension is
 * \f[
 *   \operatorname{lda} = \left\lceil \frac{\max(m,\,1)}{L} \right\rceil \cdot L,
 *   \qquad L = \frac{\texttt{kAlignment}}{\texttt{sizeof}(T)},
 * \f]
 * where \f$m\f$ is the number of rows and \f$L\f$ the number of elements per
 * cache line (\f$L = 8\f$ for `double`, \f$L = 16\f$ for `float`). The clamp
 * \f$\max(m,1)\f$ is needed because BLAS requires \f$\operatorname{lda}\ge\max(1,m)\f$.
 * Every column therefore starts on a 64-byte boundary, provided the buffer does.
 *
 * Worked values for `double` (\f$L = 8\f$): \f$m=0 \Rightarrow 8\f$,
 * \f$m=8 \Rightarrow 8\f$, \f$m=9 \Rightarrow 16\f$. For `float` (\f$L = 16\f$),
 * \f$m=17 \Rightarrow 32\f$. These values were checked by running the code.
 *
 * @see DenseMatrix::lda(), DenseMatrix::to_blas(), kAlignment
 * @tparam T Element type.
 * @param rows Number of rows of the matrix.
 * @return The padded lda, or Error::size_overflow if rounding overflows.
 */
template <typename T>
[[nodiscard]] constexpr std::expected<std::size_t, Error>
padded_lda(std::size_t rows) noexcept {
    constexpr std::size_t le = line_elems<T>();
    const std::size_t r = (rows == 0) ? 1 : rows;
    if (r > std::numeric_limits<std::size_t>::max() - le) {
        return std::unexpected(Error::size_overflow);
    }
    return ((r + le - 1) / le) * le;
}

/**
 * @brief Owning dense matrix, column-major, with padded leading dimension.
 *
 * @details Element \f$(i,j)\f$ with \f$0\le i<m\f$ and \f$0\le j<n\f$ is stored at
 * offset
 * \f[
 *   \operatorname{off}(i,j) = i + j\cdot\operatorname{lda},
 * \f]
 * so the active area of a column is contiguous, and the \f$\operatorname{lda}-m\f$
 * elements after it are padding that is never read through the public API.
 * Memory is \f$\operatorname{lda}\cdot n\f$ elements, with \f$\operatorname{lda}\f$ from
 * padded_lda(). Move-only: copies must be explicit through clone().
 *
 * Typical use, showing the zero-copy path to BLAS:
 * @code
 * numina::matrix::DenseMatrix<double> A;
 * if (auto r = A.resize(9, 4); !r) {
 *     // handle r.error(): see Error
 * }
 * A(8, 3) = 1.0;                       // offset 8 + 3*16 = 56 (lda = 16)
 * auto blas = A.to_blas();             // {data, m=9, n=4, lda=16}, no copy
 * @endcode
 *
 * @see padded_lda(), to_blas(), blas_from_view(), dense_view
 * @tparam T Trivially copyable element type (for example float or double).
 */
template <typename T>
class DenseMatrix {
    static_assert(std::is_trivially_copyable_v<T>,
                  "DenseMatrix requires a trivially copyable element type");

public:
    /// Element type.
    using value_type = T;

    /// @brief Default constructor: an empty matrix with no storage.
    DenseMatrix() noexcept = default;

    /// Non-copyable: use clone() to copy explicitly.
    DenseMatrix(const DenseMatrix&) = delete;
    /// @brief Copy assignment is disabled: use an explicit copy or move.
    DenseMatrix& operator=(const DenseMatrix&) = delete;

    /// Move constructor: leaves the source empty (0 x 0).
    DenseMatrix(DenseMatrix&& other) noexcept
        : buf_(std::move(other.buf_)),
          rows_(std::exchange(other.rows_, 0)),
          cols_(std::exchange(other.cols_, 0)),
          lda_(std::exchange(other.lda_, 0)) {}

    /// Move assignment: leaves the source empty (0 x 0).
    DenseMatrix& operator=(DenseMatrix&& other) noexcept {
        if (this != &other) {
            buf_ = std::move(other.buf_);
            rows_ = std::exchange(other.rows_, 0);
            cols_ = std::exchange(other.cols_, 0);
            lda_ = std::exchange(other.lda_, 0);
        }
        return *this;
    }

    /// @brief Destructor. The aligned buffer is released with the matrix.
    ~DenseMatrix() = default;

    /**
     * @brief Reshapes the matrix, reusing existing capacity when possible.
     *
     * Allocates only if the new padded size exceeds the current capacity.
     * The previous contents are NOT preserved.
     *
     * @param rows New row count.
     * @param cols New column count.
     * @return Success, or an Error describing why the shape is not representable.
     */
    [[nodiscard]] std::expected<void, Error> resize(std::size_t rows, std::size_t cols) {
        auto layout = compute_layout(rows, cols);
        if (!layout) {
            return std::unexpected(layout.error());
        }
        const std::size_t need = layout->second;
        if (need > buf_.capacity()) {
            std::vector<T, AlignedAllocator<T, kAlignment>>(need).swap(buf_);
        } else {
            buf_.resize(need);
        }
        rows_ = rows;
        cols_ = cols;
        lda_ = layout->first;
        return {};
    }

    /**
     * @brief Reshapes the matrix and releases any capacity beyond the new size.
     *
     * Use after a peak has passed to return memory. The previous contents are
     * NOT preserved.
     *
     * @param rows New row count.
     * @param cols New column count.
     * @return Success, or an Error describing why the shape is not representable.
     */
    [[nodiscard]] std::expected<void, Error> trim_to(std::size_t rows, std::size_t cols) {
        auto layout = compute_layout(rows, cols);
        if (!layout) {
            return std::unexpected(layout.error());
        }
        std::vector<T, AlignedAllocator<T, kAlignment>>(layout->second).swap(buf_);
        rows_ = rows;
        cols_ = cols;
        lda_ = layout->first;
        return {};
    }

    /**
     * @brief Explicit deep copy of the matrix, including padding.
     * @return A new DenseMatrix with identical shape and contents.
     */
    [[nodiscard]] DenseMatrix clone() const {
        DenseMatrix out;
        out.buf_ = buf_;
        out.rows_ = rows_;
        out.cols_ = cols_;
        out.lda_ = lda_;
        return out;
    }

    /// Element access, column-major. Bounds are checked only in debug builds.
    [[nodiscard]] T& operator()(std::size_t i, std::size_t j) noexcept {
        assert(i < rows_ && j < cols_);
        return buf_[i + j * lda_];
    }

    /// Const element access, column-major.
    [[nodiscard]] const T& operator()(std::size_t i, std::size_t j) const noexcept {
        assert(i < rows_ && j < cols_);
        return buf_[i + j * lda_];
    }

    /// Mutable view over the active area [0, rows) x [0, cols).
    [[nodiscard]] dense_view<T> view() noexcept {
        return dense_view<T>(buf_.data(), make_mapping());
    }

    /// Read-only view over the active area.
    [[nodiscard]] dense_view<const T> cview() const noexcept {
        return dense_view<const T>(buf_.data(), make_mapping());
    }

    /**
     * @brief Validates the matrix and exposes it in BLAS form.
     * @return The pointer, dimensions and lda, or an Error if a value does not
     *         fit blas_int.
     */
    [[nodiscard]] std::expected<BlasMatrix<T>, Error> to_blas() noexcept {
        return make_blas(buf_.data(), rows_, cols_, lda_);
    }

    /**
     * @brief Read-only counterpart of to_blas(), for inputs to BLAS calls.
     * @return The pointer (to const), dimensions and lda, or an Error.
     */
    [[nodiscard]] std::expected<BlasMatrix<const T>, Error> to_blas() const noexcept {
        return make_blas(buf_.data(), rows_, cols_, lda_);
    }

    /**
     * @brief Validates an arbitrary mutable view and exposes it in BLAS form.
     *
     * Enforces the rule from the design document: stride(0) must be 1, and
     * stride(1) is then the leading dimension.
     */
    [[nodiscard]] static std::expected<BlasMatrix<T>, Error>
    blas_from_view(dense_view<T> v) noexcept {
        if (v.stride(0) != 1) {
            return std::unexpected(Error::non_unit_row_stride);
        }
        return make_blas(v.data_handle(), v.extent(0), v.extent(1), v.stride(1));
    }

    /// Number of rows of the active area, as set by the last resize() or trim_to().
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    /// Number of columns of the active area.
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    /// Padded leading dimension, that is padded_lda<T>(rows()) for the current shape.
    [[nodiscard]] std::size_t lda() const noexcept { return lda_; }
    /// Mutable pointer to the buffer, padding included. The pointer is not owned.
    [[nodiscard]] T* data() noexcept { return buf_.data(); }
    /// Const pointer to the buffer, padding included.
    [[nodiscard]] const T* data() const noexcept { return buf_.data(); }
    /// Number of elements the buffer can hold without reallocating.
    [[nodiscard]] std::size_t capacity() const noexcept { return buf_.capacity(); }

private:
    /// @brief Aligned storage type of the elements, aligned to kAlignment bytes.
    using buffer_type = std::vector<T, AlignedAllocator<T, kAlignment>>;

    buffer_type buf_; ///< Element storage, column-major with padded leading dimension.
    std::size_t rows_ = 0; ///< Number of rows.
    std::size_t cols_ = 0; ///< Number of columns.
    std::size_t lda_ = 0; ///< Leading dimension: the distance in elements between consecutive columns.

    /**
     * @brief Returns {lda, total elements} for a shape, or an error if not representable.
     *
     * The BLAS range check runs before any allocation, so an unusable shape
     * (for example rows > INT32_MAX under LP64) fails without touching memory.
     */
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::size_t>, Error>
    compute_layout(std::size_t rows, std::size_t cols) noexcept {
        constexpr auto max_int = static_cast<std::size_t>(std::numeric_limits<blas_int>::max());
        if (rows > max_int || cols > max_int) {
            return std::unexpected(Error::blas_int_overflow);
        }
        auto lda = padded_lda<T>(rows);
        if (!lda) {
            return std::unexpected(lda.error());
        }
        if (*lda > max_int) {
            return std::unexpected(Error::blas_int_overflow);
        }
        if (cols != 0 && *lda > std::numeric_limits<std::size_t>::max() / cols) {
            return std::unexpected(Error::size_overflow);
        }
        return std::pair{*lda, *lda * cols};
    }

    /// @brief Layout mapping of the padded column-major storage, for std::mdspan views.
    [[nodiscard]] std::layout_stride::mapping<dims2> make_mapping() const noexcept {
        return std::layout_stride::mapping<dims2>{
            dims2{rows_, cols_},
            std::array<std::size_t, 2>{1, lda_}};
    }

    template <typename P>
    [[nodiscard]] static std::expected<BlasMatrix<P>, Error>
    /// @brief Builds the BLAS view of a column-major block, checking that its sizes and leading dimension fit BLAS integers.
    make_blas(P* p, std::size_t m, std::size_t n, std::size_t lda) noexcept {
        constexpr auto max_int = static_cast<std::size_t>(std::numeric_limits<blas_int>::max());
        if (m > max_int || n > max_int || lda > max_int) {
            return std::unexpected(Error::blas_int_overflow);
        }
        if (lda < m || lda == 0) {
            return std::unexpected(Error::invalid_leading_dimension);
        }
        return BlasMatrix<P>{p, static_cast<blas_int>(m), static_cast<blas_int>(n),
                             static_cast<blas_int>(lda)};
    }
};

} // namespace numina::matrix

#endif // NUMINA_DENSE_MATRIX_HPP
