/**
 * @file arena.hpp
 * @brief Fixed-capacity linear arena with checkpoints, for temporary buffers.
 *
 * The arena owns one block of memory of a capacity chosen at construction. It
 * never grows: an allocation that does not fit returns arena_exhausted, so no
 * span handed out earlier is ever invalidated.
 *
 * Allocation is a bump of an offset. A checkpoint records the offset and
 * rollback() restores it, which frees everything allocated after the
 * checkpoint at no cost. Spans obtained after a checkpoint must not be used
 * after the matching rollback.
 *
 * Every allocation starts on a 64-byte boundary, which suits SIMD loads and
 * cache lines.
 */
#ifndef NUMINA_ARENA_HPP
#define NUMINA_ARENA_HPP

#include <cstddef>
#include <expected>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include "numina/error.hpp"

namespace numina::matrix {

/// Alignment of every block the arena hands out, in bytes.
inline constexpr std::size_t kArenaAlignment = 64;

/**
 * @brief Linear allocator with fixed capacity and checkpoint/rollback.
 *
 * Move-only. The block is released when the arena is destroyed.
 */
class Arena {
public:
    /// Opaque position in the arena, returned by checkpoint().
    using Checkpoint = std::size_t;

    /**
     * @brief Creates an arena with the given capacity in bytes.
     * @param capacity_bytes Size of the block. A capacity of 0 is allowed, and
     *        every non-empty allocation from it then fails.
     * @return The arena, or arena_exhausted if the capacity cannot be rounded up.
     */
    [[nodiscard]] static std::expected<Arena, Error> create(std::size_t capacity_bytes) {
        if (capacity_bytes > max_capacity()) {
            return std::unexpected(Error::arena_exhausted);
        }
        const std::size_t rounded = round_up(capacity_bytes);
        if (rounded == 0) {
            return Arena{nullptr, 0};
        }
        auto* data = static_cast<std::byte*>(
            ::operator new(rounded, std::align_val_t{kArenaAlignment}, std::nothrow));
        if (data == nullptr) {
            return std::unexpected(Error::arena_exhausted);
        }
        return Arena{data, rounded};
    }

    /// Moves the block. The source is left without a block and with zero capacity, so
    /// destroying it is safe.
    Arena(Arena&& other) noexcept
        : data_{std::exchange(other.data_, nullptr)},
          capacity_{std::exchange(other.capacity_, 0)},
          offset_{std::exchange(other.offset_, 0)} {}

    /// Move assignment: releases the current block, then takes over the other one.
    Arena& operator=(Arena&& other) noexcept {
        if (this != &other) {
            release();
            data_ = std::exchange(other.data_, nullptr);
            capacity_ = std::exchange(other.capacity_, 0);
            offset_ = std::exchange(other.offset_, 0);
        }
        return *this;
    }

    /// @brief Copy constructor is disabled: an arena owns its block.
    Arena(const Arena&) = delete;
    /// @brief Copy assignment is disabled: an arena owns its block.
    Arena& operator=(const Arena&) = delete;

    /// @brief Destructor. Releases the block and invalidates all spans handed out.
    ~Arena() { release(); }

    /**
     * @brief Allocates n objects of type T, aligned to kArenaAlignment.
     *
     * The memory is not initialised. T must be trivially copyable, because the
     * arena never runs destructors.
     *
     * @tparam T Element type.
     * @param n  Number of elements. Zero yields an empty span.
     * @return The span, or arena_exhausted if it does not fit.
     */
    template <typename T>
    [[nodiscard]] std::expected<std::span<T>, Error> allocate(std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T>,
                      "Arena only holds trivially copyable types");
        static_assert(alignof(T) <= kArenaAlignment, "over-aligned type");
        if (n == 0) {
            return std::span<T>{};
        }
        if (n > (capacity_ - offset_) / sizeof(T)) {
            return std::unexpected(Error::arena_exhausted);
        }
        const std::size_t start = round_up(offset_);
        const std::size_t bytes = n * sizeof(T);
        if (start > capacity_ || bytes > capacity_ - start) {
            return std::unexpected(Error::arena_exhausted);
        }
        offset_ = start + bytes;
        return std::span<T>{reinterpret_cast<T*>(data_ + start), n};
    }

    /// Records the current position. Everything allocated after it can be freed with rollback().
    [[nodiscard]] Checkpoint checkpoint() const noexcept { return offset_; }

    /// Frees everything allocated after the checkpoint. Spans taken after it become invalid.
    void rollback(Checkpoint cp) noexcept {
        if (cp <= offset_) {
            offset_ = cp;
        }
    }

    /// Frees all allocations.
    void reset() noexcept { offset_ = 0; }

    /// Total capacity in bytes.
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    /// Bytes in use, including alignment padding.
    [[nodiscard]] std::size_t used() const noexcept { return offset_; }

private:
    /// @brief Wraps an existing block of memory of the given capacity.
    Arena(std::byte* data, std::size_t capacity) noexcept
        : data_{data}, capacity_{capacity}, offset_{0} {}

    /// @brief Largest capacity accepted, leaving room for the round-up to kArenaAlignment.
    static constexpr std::size_t max_capacity() noexcept {
        return static_cast<std::size_t>(-1) - kArenaAlignment;
    }

    /// @brief Rounds a size up to the next multiple of kArenaAlignment.
    static constexpr std::size_t round_up(std::size_t n) noexcept {
        return (n + kArenaAlignment - 1) & ~(kArenaAlignment - 1);
    }

    /// @brief Releases the block and resets the arena to the empty state.
    void release() noexcept {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kArenaAlignment});
            data_ = nullptr;
        }
    }

    std::byte* data_; ///< Start of the managed block.
    std::size_t capacity_; ///< Capacity of the block in bytes.
    std::size_t offset_; ///< Current bump offset in bytes.
};

} // namespace numina::matrix

#endif // NUMINA_ARENA_HPP
