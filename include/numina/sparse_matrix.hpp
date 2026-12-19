/**
 * @file sparse_matrix.hpp
 * @brief Compressed sparse matrices (CSR and CSC) with 64-byte aligned storage.
 *
 * One template covers both formats, parameterised by the major direction:
 *   - Major::row -> CSR: row_ptr (rows + 1), col_idx (nnz), values (nnz)
 *   - Major::col -> CSC: col_ptr (cols + 1), row_idx (nnz), values (nnz)
 *
 * The structure is split in two parts:
 *   - Topology: the pointer and index arrays (the sparsity pattern). It is
 *     immutable once built and is shared through a TopologyHandle, so several
 *     matrices with the same pattern store it once.
 *   - the values: one array per matrix, owned by that matrix alone.
 *
 * Views are plain pointer bundles, so they carry no ownership. Assembly goes
 * through a triplet (COO) staging step, which sorts, sums duplicates and
 * compacts in one pass. Conversion between CSR and CSC is a linear-time
 * transposition that keeps minor indices strictly increasing, as the design
 * document requires.
 */
#ifndef NUMINA_SPARSE_MATRIX_HPP
#define NUMINA_SPARSE_MATRIX_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/aligned_allocator.hpp"
#include "numina/arena.hpp"
#include "numina/error.hpp"

namespace numina::matrix {

/// Direction of compression: row-major (CSR) or column-major (CSC).
enum class Major : std::uint8_t { row, col };

/**
 * @brief Non-owning view of a compressed matrix.
 *
 * Valid only while the owning matrix is alive and its values are not
 * reallocated. The pattern pointers stay valid as long as the matrix (or any
 * other matrix sharing its topology) is alive.
 */
template <typename T, typename I, Major M>
struct CompressedView {
    /// Number of rows.
    std::size_t rows = 0;
    /// Number of columns.
    std::size_t cols = 0;
    /// Number of stored entries.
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
    /// Row index, in [0, rows).
    std::size_t row;
    /// Column index, in [0, cols).
    std::size_t col;
    /// Value of the entry. Triplets with the same position are summed during assembly.
    T value;
};

template <typename T, typename I, Major M>
class CompressedMatrix;

/**
 * @brief Sparsity pattern of a compressed matrix. Immutable after construction.
 *
 * There is no mutable access to the arrays, so a topology can be shared by any
 * number of matrices without synchronisation. Objects are created only by
 * CompressedMatrix, through the PrivateKey token.
 *
 * @tparam I Index type (signed integer).
 * @tparam M Compression direction.
 */
template <typename I, Major M>
class Topology {
    static_assert(std::is_integral_v<I> && std::is_signed_v<I>, "I must be a signed integer");

    /// @brief Lets the matrix class pass its key to the private constructor.
    template <typename, typename, Major>
    friend class CompressedMatrix;

    /// Token that only CompressedMatrix can name, so only it can build a topology.
    struct PrivateKey {
        /// @brief Tag type: only CompressedMatrix can create a PrivateKey, which restricts the private constructors.
        explicit PrivateKey() = default;
    };

public:
    /// Growable array of indices, aligned to kAlignment bytes.
    using index_buffer = std::vector<I, AlignedAllocator<I, kAlignment>>;

    /// Builds the pattern. Only CompressedMatrix holds the PrivateKey, so only it can
    /// create a Topology.
    Topology(PrivateKey, std::size_t rows, std::size_t cols, index_buffer ptr,
             index_buffer idx) noexcept
        : rows_(rows), cols_(cols), ptr_(std::move(ptr)), idx_(std::move(idx)) {}

    /// Number of rows of the pattern.
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    /// Number of columns of the pattern.
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    /// Number of stored entries: the length of the minor index array.
    [[nodiscard]] std::size_t nnz() const noexcept { return idx_.size(); }
    /// Length of the major dimension: rows for CSR, columns for CSC.
    [[nodiscard]] std::size_t major_dim() const noexcept { return M == Major::row ? rows_ : cols_; }
    /// Length of the minor dimension: columns for CSR, rows for CSC.
    [[nodiscard]] std::size_t minor_dim() const noexcept { return M == Major::row ? cols_ : rows_; }
    /// Major pointer array, of length major_dim() + 1.
    [[nodiscard]] const I* major_ptr() const noexcept { return ptr_.data(); }
    /// Minor index array, of length nnz().
    [[nodiscard]] const I* minor_idx() const noexcept { return idx_.data(); }

    /**
     * @brief Checks the invariants of the pattern.
     *
     * Verifies that pointers start at zero, are monotone and end at nnz, and
     * that minor indices are in range and strictly increasing within each slice.
     */
    [[nodiscard]] std::expected<void, Error> validate() const {
        const std::size_t md = major_dim();
        const std::size_t mn = minor_dim();
        if (ptr_.size() != md + 1) {
            return std::unexpected(Error::invalid_structure);
        }
        if (ptr_.front() != I{0} || static_cast<std::size_t>(ptr_.back()) != idx_.size()) {
            return std::unexpected(Error::invalid_structure);
        }
        // Pointers first: once they are monotone and bounded by nnz, the index
        // loop below cannot read outside idx_.
        for (std::size_t i = 0; i < md; ++i) {
            if (ptr_[i] > ptr_[i + 1]) {
                return std::unexpected(Error::invalid_structure);
            }
        }
        for (std::size_t i = 0; i < md; ++i) {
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

private:
    std::size_t rows_ = 0; ///< Number of rows.
    std::size_t cols_ = 0; ///< Number of columns.
    index_buffer ptr_; ///< Offsets of the major slices into idx_ and the values.
    index_buffer idx_; ///< Indices of the minor dimension, one per stored entry.
};

/// Shared, immutable handle to a sparsity pattern.
template <typename I, Major M>
using TopologyHandle = std::shared_ptr<const Topology<I, M>>;

/**
 * @brief Owning compressed sparse matrix: a shared pattern plus its own values.
 *
 * @details For a matrix \f$A\in\mathbb{R}^{m\times n}\f$ with \f$\mathrm{nnz}\f$ stored
 * entries, the compressed form in row direction (CSR, Major::row) is
 * \f[
 *   \mathrm{row\_ptr}\in\mathbb{Z}^{m+1},\quad
 *   \mathrm{col\_idx}\in\mathbb{Z}^{\mathrm{nnz}},\quad
 *   \mathrm{values}\in\mathbb{R}^{\mathrm{nnz}},
 * \f]
 * with \f$\mathrm{row\_ptr}[0]=0\f$, \f$\mathrm{row\_ptr}[m]=\mathrm{nnz}\f$, and
 * the entries of row \f$i\f$ stored at positions
 * \f$\mathrm{row\_ptr}[i]\le k<\mathrm{row\_ptr}[i+1]\f$ with
 * \f$a_{i,\mathrm{col\_idx}[k]}=\mathrm{values}[k]\f$. Column indices are
 * strictly increasing within each row, so duplicates are impossible in a valid
 * matrix. CSC (Major::col) is the same with rows and columns exchanged.
 *
 * The matrix-vector product is then the usual row loop
 * \f$y_i=\sum_{k=\mathrm{row\_ptr}[i]}^{\mathrm{row\_ptr}[i+1]-1}\mathrm{values}[k]\,x_{\mathrm{col\_idx}[k]}\f$.
 *
 * @see Topology, TopologyHandle, from_triplets(), convert(), CompressedView
 * @tparam T Element type.
 * @tparam I Index type (signed integer; std::int32_t or std::int64_t).
 * @tparam M Compression direction.
 */
template <typename T, typename I, Major M>
class CompressedMatrix {
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    static_assert(std::is_integral_v<I> && std::is_signed_v<I>, "I must be a signed integer");

    /// @brief Lets the matrix class pass its key to the private constructor.
    template <typename, typename, Major>
    friend class CompressedMatrix;

public:
    /// Element type.
    using value_type = T;
    /// Index type.
    using index_type = I;
    /// Compression direction of this type: Major::row for CSR, Major::col for CSC.
    static constexpr Major major = M;
    /// Type of the sparsity pattern shared between matrices.
    using topology_type = Topology<I, M>;

    /// Assembly entry type (same for CSR and CSC).
    using Triplet = numina::matrix::Triplet<T>;

    /// Default-constructed objects are empty and invalid until assigned.
    CompressedMatrix() noexcept = default;

    /// @brief Copying is disabled: a sparse matrix owns its storage and must be moved or copied explicitly.
    CompressedMatrix(const CompressedMatrix&) = delete;
    /// @brief Copy assignment is disabled, as for the copy constructor.
    CompressedMatrix& operator=(const CompressedMatrix&) = delete;

    /// Moves the pattern handle and the values. The source becomes an empty matrix.
    CompressedMatrix(CompressedMatrix&& other) noexcept
        : topo_(std::exchange(other.topo_, nullptr)), val_(std::move(other.val_)) {}

    /// Move assignment: takes the pattern handle and the values of the other matrix.
    CompressedMatrix& operator=(CompressedMatrix&& other) noexcept {
        if (this != &other) {
            topo_ = std::exchange(other.topo_, nullptr);
            val_ = std::move(other.val_);
        }
        return *this;
    }

    /// @brief Destructor. The topology is released together with the last handle that refers to it.
    ~CompressedMatrix() = default;

    /**
     * @brief Builds a matrix from triplets \f$(r_k,\,c_k,\,v_k)\f$. Duplicates are summed.
     *
     * @details The assembly rule is
     * \f[
     *   a_{ij} = \sum_{k:\; r_k=i,\; c_k=j} v_k ,
     * \f]
     * so repeated entries of a finite-element stiffness matrix add up, as
     * usual. Entries are sorted by (major, minor) in an arena-allocated copy,
     * duplicates are merged in place, and the result is written in one pass.
     * The input order does not matter.
     *
     * The compressed pointer array has \f$\text{major\_dim}+1\f$ entries whatever
     * the number of nonzeros. For CSR that is \f$\text{rows}+1\f$, so one entry in
     * a matrix with \f$2^{28}\f$ rows needs about 1 GB for the pointers alone.
     * For very rectangular shapes, prefer the direction with the smaller
     * major dimension. The pattern of the result is new; use from_topology()
     * to reuse one.
     *
     * @see from_topology(), update_values(), Topology, Triplet
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param entries Nonzero entries; duplicates are allowed.
     * @param arena Arena that receives the sorted staging copy of the entries. The
     *        copy occupies about entries.size() * sizeof(Triplet) bytes plus alignment
     *        padding and is NOT released when the call returns: the arena's offset is
     *        not rolled back. Take a checkpoint() before the call and rollback() it
     *        afterwards, or call reset(), before reusing the arena for another
     *        assembly. Checked by running it: a second call on the same arena with no
     *        rollback fails with Error::arena_exhausted.
     * @return The matrix, or an Error if an index is out of range or does not
     *         fit the index type, or allocation_failed if the system cannot
     *         provide the memory for the result.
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

        // The pointer array is sized by the major dimension, not by nnz, so the
        // allocations below are where a huge shape fails. Turn that into an Error.
        try {
            const std::size_t md = major_dim(rows, cols);
            typename topology_type::index_buffer ptr(md + 1, I{0});
            for (const Triplet& t : uniq) {
                ++ptr[major_of(t) + 1];
            }
            for (std::size_t i = 0; i < md; ++i) {
                ptr[i + 1] += ptr[i];
            }
            typename topology_type::index_buffer idx(uniq.size());
            value_buffer val(uniq.size());
            for (std::size_t k = 0; k < uniq.size(); ++k) {
                idx[k] = static_cast<I>(minor_of(uniq[k]));
                val[k] = uniq[k].value;
            }
            return CompressedMatrix(make_topology(rows, cols, std::move(ptr), std::move(idx)),
                                    std::move(val));
        } catch (const std::bad_alloc&) {
            return std::unexpected(Error::allocation_failed);
        }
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
     * @brief Builds a matrix that shares an existing pattern and takes new values.
     *
     * The pattern is not copied: the result refers to the same topology as
     * \p topo. Only the values are copied.
     *
     * @param topo Pattern to share. Must not be null.
     * @param values One value per nonzero, in the order of the pattern.
     * @return The matrix, or invalid_structure if \p topo is null or the number
     *         of values differs from its nnz.
     */
    [[nodiscard]] static std::expected<CompressedMatrix, Error>
    from_topology(TopologyHandle<I, M> topo, std::span<const T> values) {
        if (!topo || values.size() != topo->nnz()) {
            return std::unexpected(Error::invalid_structure);
        }
        return CompressedMatrix(std::move(topo), value_buffer(values.begin(), values.end()));
    }

    /**
     * @brief Builds a matrix from raw compressed arrays, copying and validating them.
     *
     * The arrays are copied into the matrix's aligned storage, so the caller
     * keeps ownership of its buffers. The pointer array must have
     * major_dim + 1 entries, start at zero and end at nnz; minor indices must
     * be strictly increasing within each major slice. The pattern is checked
     * with Topology::validate() before the matrix is returned.
     *
     * @param rows   Number of rows.
     * @param cols   Number of columns.
     * @param ptr    Major pointer array (row_ptr for CSR, col_ptr for CSC).
     * @param idx    Minor index array (col_idx for CSR, row_idx for CSC).
     * @param values One value per nonzero, in the order of \p idx.
     * @return The matrix, or index_overflow if a dimension does not fit I,
     *         invalid_structure if the sizes or pointers are inconsistent,
     *         index_out_of_range or invalid_structure if the pattern is invalid.
     */
    [[nodiscard]] static std::expected<CompressedMatrix, Error>
    from_compressed(std::size_t rows, std::size_t cols, std::span<const I> ptr,
                    std::span<const I> idx, std::span<const T> values) {
        constexpr auto max_i = static_cast<std::size_t>(std::numeric_limits<I>::max());
        if (rows > max_i || cols > max_i || idx.size() > max_i) {
            return std::unexpected(Error::index_overflow);
        }
        if (values.size() != idx.size() || ptr.size() != major_dim(rows, cols) + 1) {
            return std::unexpected(Error::invalid_structure);
        }
        auto topo = make_topology(rows, cols,
                                  typename topology_type::index_buffer(ptr.begin(), ptr.end()),
                                  typename topology_type::index_buffer(idx.begin(), idx.end()));
        if (auto ok = topo->validate(); !ok) {
            return std::unexpected(ok.error());
        }
        return CompressedMatrix(std::move(topo), value_buffer(values.begin(), values.end()));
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

    /**
     * @brief Multiplies every stored value by s, in place. The pattern is untouched.
     *
     * Allocates nothing, and the pattern stays shared with any other matrix
     * that refers to it.
     */
    void scale_values(T s) noexcept {
        for (T& v : val_) {
            v *= s;
        }
    }

    /// Handle to the sparsity pattern. Null for a default-constructed matrix.
    [[nodiscard]] TopologyHandle<I, M> topology() const noexcept { return topo_; }

    /// True if both matrices refer to the same pattern object (two empty matrices also count).
    [[nodiscard]] bool shares_topology_with(const CompressedMatrix& other) const noexcept {
        return topo_ == other.topo_;
    }

    /// Non-owning view of the matrix. Pointers stay valid until the values are reallocated.
    [[nodiscard]] CompressedView<T, I, M> view() const noexcept {
        if (!topo_) {
            return {};
        }
        return CompressedView<T, I, M>{topo_->rows(), topo_->cols(), topo_->nnz(),
                                       topo_->major_ptr(), topo_->minor_idx(), val_.data()};
    }

    /**
     * @brief Checks the invariants of the pattern and that the values match it.
     */
    [[nodiscard]] std::expected<void, Error> validate() const {
        if (!topo_) {
            return std::unexpected(Error::invalid_structure);
        }
        if (auto pattern = topo_->validate(); !pattern) {
            return std::unexpected(pattern.error());
        }
        if (val_.size() != topo_->nnz()) {
            return std::unexpected(Error::invalid_structure);
        }
        return {};
    }

    /**
     * @brief Converts to the other compression direction (CSR <-> CSC).
     *
     * A counting-sort transposition in O(nnz + rows + cols). Minor indices of
     * the result are strictly increasing because the source is traversed in
     * major order. The result has a new pattern; it does not share this one.
     *
     * @tparam N Target direction; must differ from M.
     */
    template <Major N>
        requires(N != M)
    [[nodiscard]] CompressedMatrix<T, I, N> convert() const {
        CompressedMatrix<T, I, N> out;
        convert_into(out);
        return out;
    }

    /**
     * @brief Converts into an existing matrix, reusing its buffers when possible.
     *
     * Same result as convert(). When \p out is the only owner of its pattern,
     * the pattern arrays and the value array keep their capacity, so repeated
     * conversions of a matrix of the same size make no heap allocation after
     * the first one. If the pattern of \p out is shared with another matrix, that
     * pattern is left untouched and \p out gets a new one.
     *
     * The counting sort needs no scratch array: the row pointers are advanced as
     * write cursors, then shifted back into place.
     *
     * @tparam N Target direction; must differ from M.
     * @param out Destination. Its previous contents are replaced.
     */
    template <Major N>
        requires(N != M)
    void convert_into(CompressedMatrix<T, I, N>& out) const {
        if (!topo_) {
            out = CompressedMatrix<T, I, N>{};
            return;
        }
        using Dst = Topology<I, N>;
        const std::size_t rows = topo_->rows();
        const std::size_t cols = topo_->cols();
        const std::size_t md_out = topo_->minor_dim();
        const std::size_t md_in = topo_->major_dim();
        const std::size_t nnz = topo_->nnz();
        const I* in_ptr = topo_->major_ptr();
        const I* in_idx = topo_->minor_idx();

        // Topologies are created non-const (see make_topology), so when this
        // matrix is the only owner, its arrays can be rewritten in place.
        std::shared_ptr<Dst> dst;
        if (out.topo_ && out.topo_.use_count() == 1) {
            dst = std::const_pointer_cast<Dst>(out.topo_);
        } else {
            dst = std::make_shared<Dst>(typename Dst::PrivateKey{}, rows, cols,
                                        typename Dst::index_buffer{}, typename Dst::index_buffer{});
        }
        dst->rows_ = rows;
        dst->cols_ = cols;
        typename Dst::index_buffer& ptr = dst->ptr_;
        typename Dst::index_buffer& idx = dst->idx_;

        ptr.assign(md_out + 1, I{0});
        for (std::size_t k = 0; k < nnz; ++k) {
            ++ptr[static_cast<std::size_t>(in_idx[k]) + 1];
        }
        for (std::size_t j = 0; j < md_out; ++j) {
            ptr[j + 1] += ptr[j];
        }

        // ptr[j] is now the start of minor slice j and serves as its write cursor.
        idx.resize(nnz);
        out.val_.resize(nnz);
        for (std::size_t i = 0; i < md_in; ++i) {
            for (I k = in_ptr[i]; k < in_ptr[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(in_idx[k]);
                const auto pos = static_cast<std::size_t>(ptr[j]++);
                idx[pos] = static_cast<I>(i);
                out.val_[pos] = val_[k];
            }
        }
        // Each cursor now holds the end of its slice, i.e. the start of the next
        // one: shift right by one to restore the row pointers.
        for (std::size_t j = md_out; j > 0; --j) {
            ptr[j] = ptr[j - 1];
        }
        ptr[0] = I{0};

        out.topo_ = std::move(dst);
    }

    /**
     * @brief Deep copy of the values. The pattern is shared, not copied.
     *
     * Explicit by design, since copying the values is expensive. The shared
     * pattern is immutable, so sharing it is not observable.
     */
    [[nodiscard]] CompressedMatrix clone() const {
        return CompressedMatrix(topo_, value_buffer(val_.begin(), val_.end()));
    }
    /// Number of rows; 0 for an empty matrix.
    [[nodiscard]] std::size_t rows() const noexcept { return topo_ ? topo_->rows() : 0; }
    /// Number of columns; 0 for an empty matrix.
    [[nodiscard]] std::size_t cols() const noexcept { return topo_ ? topo_->cols() : 0; }
    /// Number of stored entries.
    [[nodiscard]] std::size_t nnz() const noexcept { return val_.size(); }
    /// Major pointer array of the pattern, or nullptr for an empty matrix.
    [[nodiscard]] const I* major_ptr() const noexcept {
        return topo_ ? topo_->major_ptr() : nullptr;
    }
    /// Minor index array of the pattern, or nullptr for an empty matrix.
    [[nodiscard]] const I* minor_idx() const noexcept {
        return topo_ ? topo_->minor_idx() : nullptr;
    }
    /// Value array, one entry per stored nonzero, in pattern order.
    [[nodiscard]] const T* values() const noexcept { return val_.data(); }

private:
    /// @brief Aligned storage type of the values, aligned to kAlignment bytes.
    using value_buffer = std::vector<T, AlignedAllocator<T, kAlignment>>;

    TopologyHandle<I, M> topo_; ///< Shared topology: the sparsity pattern, shared by matrices with the same structure.
    value_buffer val_; ///< Stored values, one per entry of the topology.

    /// @brief Builds a matrix from an existing topology handle and its values, without validation.
    CompressedMatrix(TopologyHandle<I, M> topo, value_buffer val) noexcept
        : topo_(std::move(topo)), val_(std::move(val)) {}

    /// @brief Creates the topology for the given shape from the triplets.
    [[nodiscard]] static TopologyHandle<I, M> make_topology(std::size_t rows, std::size_t cols,
                                                           typename topology_type::index_buffer ptr,
                                                           typename topology_type::index_buffer idx) {
        return std::make_shared<topology_type>(typename topology_type::PrivateKey{}, rows, cols,
                                               std::move(ptr), std::move(idx));
    }

    /// @brief Length of the major dimension for a matrix of the given shape.
    [[nodiscard]] static constexpr std::size_t major_dim(std::size_t rows, std::size_t cols) noexcept {
        return M == Major::row ? rows : cols;
    }
    /// @brief Length of the minor dimension for a matrix of the given shape.
    [[nodiscard]] static constexpr std::size_t minor_dim(std::size_t rows, std::size_t cols) noexcept {
        return M == Major::row ? cols : rows;
    }
    /// @brief Major-dimension index of a triplet.
    [[nodiscard]] static constexpr std::size_t major_of(const Triplet& t) noexcept {
        return M == Major::row ? t.row : t.col;
    }
    /// @brief Minor-dimension index of a triplet.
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

} // namespace numina::matrix

#endif // NUMINA_SPARSE_MATRIX_HPP
