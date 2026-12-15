/**
 * @file sparse_matrix.hpp
 * @brief Compressed sparse matrices (CSR and CSC) with 64-byte aligned storage.
 *
 * One template covers both formats, parameterised by the major direction:
 *   - Major::row -> CSR: row_ptr (rows + 1), col_idx (nnz), values (nnz)
 *   - Major::col -> CSC: col_ptr (cols + 1), row_idx (nnz), values (nnz)
 *
 * Storage is three std::vectors over AlignedAllocator. Views are plain
 * pointer bundles, so they carry no ownership. Assembly goes through a
 * triplet (COO) staging step, which sorts, sums duplicates and compacts in one
 * pass. Conversion between CSR and CSC is a linear-time transposition that
 * keeps minor indices strictly increasing, as the design document requires.
 */
#ifndef NUMINA_SPARSE_MATRIX_HPP
#define NUMINA_SPARSE_MATRIX_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/aligned_allocator.hpp"
#include "numina/arena.hpp"
#include "numina/error.hpp"

namespace numina {

/// Direction of compression: row-major (CSR) or column-major (CSC).
enum class Major : std::uint8_t { row, col };

/**
 * @brief Non-owning view of a compressed matrix.
 *
 * Valid only while the owning matrix is alive and its structure is unchanged.
 */
template <typename T, typename I, Major M>
struct CompressedView {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t nnz = 0;
    const I* major_ptr = nullptr; ///< length: major dimension + 1
    const I* minor_idx = nullptr; ///< length: nnz, strictly increasing per major slice
    const T* values = nullptr;    ///< length: nnz
};

/**
 * @brief A single nonzero entry, used for assembly.
 *
 * Declared at namespace scope so that CSR and CSC accept the same input type.
 */
template <typename T>
struct Triplet {
    std::size_t row;
    std::size_t col;
    T value;
};

/**
 * @brief Owning compressed sparse matrix.
 * @tparam T Element type.
 * @tparam I Index type (signed integer; std::int32_t or std::int64_t).
 * @tparam M Compression direction.
 */
template <typename T, typename I, Major M>
class CompressedMatrix {
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    static_assert(std::is_integral_v<I> && std::is_signed_v<I>, "I must be a signed integer");

    template <typename, typename, Major>
    friend class CompressedMatrix;

public:
    using value_type = T;
    using index_type = I;
    static constexpr Major major = M;

    /// Assembly entry type (same for CSR and CSC).
    using Triplet = numina::Triplet<T>;

    /// Default-constructed objects are empty and invalid until assigned.
    CompressedMatrix() noexcept = default;

    CompressedMatrix(const CompressedMatrix&) = delete;
    CompressedMatrix& operator=(const CompressedMatrix&) = delete;

    CompressedMatrix(CompressedMatrix&& other) noexcept
        : rows_(std::exchange(other.rows_, 0)),
          cols_(std::exchange(other.cols_, 0)),
          ptr_(std::move(other.ptr_)),
          idx_(std::move(other.idx_)),
          val_(std::move(other.val_)) {}

    CompressedMatrix& operator=(CompressedMatrix&& other) noexcept {
        if (this != &other) {
            rows_ = std::exchange(other.rows_, 0);
            cols_ = std::exchange(other.cols_, 0);
            ptr_ = std::move(other.ptr_);
            idx_ = std::move(other.idx_);
            val_ = std::move(other.val_);
        }
        return *this;
    }

    ~CompressedMatrix() = default;

    /**
     * @brief Builds a matrix from triplets. Duplicates are summed.
     *
     * Entries are sorted by (major, minor), duplicates are merged, and the
     * result is written in a single sequential pass. The input order does not
     * matter.
     *
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param entries Nonzero entries; duplicates are allowed.
     * @return The matrix, or an Error if an index is out of range or does not
     *         fit the index type.
     */
    [[nodiscard]] static std::expected<CompressedMatrix, Error>
    from_triplets(std::size_t rows, std::size_t cols, std::span<const Triplet> entries,
                  Arena& arena) {
        constexpr auto max_i = static_cast<std::size_t>(std::numeric_limits<I>::max());
        if (rows > max_i || cols > max_i) {
            return std::unexpected(Error::index_overflow);
        }
        for (const Triplet& t : entries) {
            if (t.row >= rows || t.col >= cols) {
                return std::unexpected(Error::index_out_of_range);
            }
        }

        // Staging copy in the arena: sorted in place, then deduplicated in place.
        auto staged = arena.allocate<Triplet>(entries.size());
        if (!staged) {
            return std::unexpected(staged.error());
        }
        std::copy(entries.begin(), entries.end(), staged->begin());
        const std::span<Triplet> sorted = *staged;
        std::sort(sorted.begin(), sorted.end(), [](const Triplet& a, const Triplet& b) {
            return major_of(a) != major_of(b) ? major_of(a) < major_of(b)
                                              : minor_of(a) < minor_of(b);
        });

        // Merge duplicates in place: the first w entries are the unique ones.
        std::size_t w = 0;
        for (std::size_t r = 0; r < sorted.size(); ++r) {
            if (w > 0 && major_of(sorted[w - 1]) == major_of(sorted[r]) &&
                minor_of(sorted[w - 1]) == minor_of(sorted[r])) {
                sorted[w - 1].value += sorted[r].value;
            } else {
                sorted[w++] = sorted[r];
            }
        }
        const std::span<const Triplet> uniq = sorted.first(w);
        if (uniq.size() > max_i) {
            return std::unexpected(Error::index_overflow);
        }

        CompressedMatrix out;
        out.rows_ = rows;
        out.cols_ = cols;
        const std::size_t md = major_dim(rows, cols);
        out.ptr_.assign(md + 1, I{0});
        for (const Triplet& t : uniq) {
            ++out.ptr_[major_of(t) + 1];
        }
        for (std::size_t i = 0; i < md; ++i) {
            out.ptr_[i + 1] += out.ptr_[i];
        }
        out.idx_.resize(uniq.size());
        out.val_.resize(uniq.size());
        for (std::size_t k = 0; k < uniq.size(); ++k) {
            out.idx_[k] = static_cast<I>(minor_of(uniq[k]));
            out.val_[k] = uniq[k].value;
        }
        return out;
    }

    /**
     * @brief Assembles from triplets, staging in a private arena sized for them.
     *
     * Same contract as the overload with an explicit arena. The arena is
     * released before returning; use the overload to reuse one across calls.
     */
    [[nodiscard]] static std::expected<CompressedMatrix, Error>
    from_triplets(std::size_t rows, std::size_t cols, std::span<const Triplet> entries) {
        auto arena = Arena::create(entries.size() * sizeof(Triplet) + kArenaAlignment);
        if (!arena) {
            return std::unexpected(arena.error());
        }
        return from_triplets(rows, cols, entries, *arena);
    }

    /**
     * @brief Replaces the values without touching the sparsity pattern.
     *
     * The buffer is reused, so no allocation happens. This is the path for
     * time steps and Newton iterations on a fixed pattern.
     *
     * @param values New values, in the same order as the current storage.
     * @return Success, or invalid_structure if the count differs from nnz.
     */
    [[nodiscard]] std::expected<void, Error> update_values(std::span<const T> values) {
        if (values.size() != val_.size()) {
            return std::unexpected(Error::invalid_structure);
        }
        std::copy(values.begin(), values.end(), val_.begin());
        return {};
    }

    /// Non-owning view of the matrix. Pointers stay valid until the matrix changes shape.
    [[nodiscard]] CompressedView<T, I, M> view() const noexcept {
        return CompressedView<T, I, M>{rows_, cols_, idx_.size(), ptr_.data(),
                                       idx_.data(), val_.data()};
    }

    /**
     * @brief Checks the invariants of the compressed format.
     *
     * Verifies that pointers are monotone and end at nnz, that minor indices
     * are in range, and that they are strictly increasing within each slice.
     */
    [[nodiscard]] std::expected<void, Error> validate() const {
        const std::size_t md = major_dim(rows_, cols_);
        const std::size_t mn = minor_dim(rows_, cols_);
        if (ptr_.size() != md + 1 || idx_.size() != val_.size()) {
            return std::unexpected(Error::invalid_structure);
        }
        if (ptr_.front() != I{0} || static_cast<std::size_t>(ptr_.back()) != idx_.size()) {
            return std::unexpected(Error::invalid_structure);
        }
        for (std::size_t i = 0; i < md; ++i) {
            if (ptr_[i] > ptr_[i + 1]) {
                return std::unexpected(Error::invalid_structure);
            }
            for (I k = ptr_[i]; k < ptr_[i + 1]; ++k) {
                const auto j = idx_[k];
                if (j < I{0} || static_cast<std::size_t>(j) >= mn) {
                    return std::unexpected(Error::index_out_of_range);
                }
                if (k > ptr_[i] && j <= idx_[k - 1]) {
                    return std::unexpected(Error::invalid_structure);
                }
            }
        }
        return {};
    }

    /**
     * @brief Converts to the other compression direction (CSR <-> CSC).
     *
     * A counting-sort transposition in O(nnz + rows + cols). Minor indices of
     * the result are strictly increasing because the source is traversed in
     * major order.
     *
     * @tparam N Target direction; must differ from M.
     */
    template <Major N>
        requires(N != M)
    [[nodiscard]] CompressedMatrix<T, I, N> convert() const {
        CompressedMatrix<T, I, N> out;
        out.rows_ = rows_;
        out.cols_ = cols_;
        const std::size_t md_out = minor_dim(rows_, cols_);
        const std::size_t md_in = major_dim(rows_, cols_);
        const std::size_t nnz = idx_.size();

        out.ptr_.assign(md_out + 1, I{0});
        for (std::size_t k = 0; k < nnz; ++k) {
            ++out.ptr_[static_cast<std::size_t>(idx_[k]) + 1];
        }
        for (std::size_t j = 0; j < md_out; ++j) {
            out.ptr_[j + 1] += out.ptr_[j];
        }

        std::vector<I> next(out.ptr_.begin(), out.ptr_.end() - 1);
        out.idx_.resize(nnz);
        out.val_.resize(nnz);
        for (std::size_t i = 0; i < md_in; ++i) {
            for (I k = ptr_[i]; k < ptr_[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(idx_[k]);
                const auto pos = static_cast<std::size_t>(next[j]++);
                out.idx_[pos] = static_cast<I>(i);
                out.val_[pos] = val_[k];
            }
        }
        return out;
    }

    /// Deep copy. Explicit by design, since copies are expensive.
    [[nodiscard]] CompressedMatrix clone() const {
        CompressedMatrix out;
        out.rows_ = rows_;
        out.cols_ = cols_;
        out.ptr_ = ptr_;
        out.idx_ = idx_;
        out.val_ = val_;
        return out;
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t nnz() const noexcept { return idx_.size(); }
    [[nodiscard]] const I* major_ptr() const noexcept { return ptr_.data(); }
    [[nodiscard]] const I* minor_idx() const noexcept { return idx_.data(); }
    [[nodiscard]] const T* values() const noexcept { return val_.data(); }

private:
    using index_buffer = std::vector<I, AlignedAllocator<I, kAlignment>>;
    using value_buffer = std::vector<T, AlignedAllocator<T, kAlignment>>;

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    index_buffer ptr_;
    index_buffer idx_;
    value_buffer val_;

    [[nodiscard]] static constexpr std::size_t major_dim(std::size_t rows, std::size_t cols) noexcept {
        return M == Major::row ? rows : cols;
    }
    [[nodiscard]] static constexpr std::size_t minor_dim(std::size_t rows, std::size_t cols) noexcept {
        return M == Major::row ? cols : rows;
    }
    [[nodiscard]] static constexpr std::size_t major_of(const Triplet& t) noexcept {
        return M == Major::row ? t.row : t.col;
    }
    [[nodiscard]] static constexpr std::size_t minor_of(const Triplet& t) noexcept {
        return M == Major::row ? t.col : t.row;
    }
};

/// Compressed Sparse Row: the format used by Ginkgo.
template <typename T, typename I = std::int32_t>
using SparseMatrixCSR = CompressedMatrix<T, I, Major::row>;

/// Compressed Sparse Column: the format used by SuiteSparse.
template <typename T, typename I = std::int32_t>
using SparseMatrixCSC = CompressedMatrix<T, I, Major::col>;

} // namespace numina

#endif // NUMINA_SPARSE_MATRIX_HPP
