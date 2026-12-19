/**
 * @file aligned_allocator.hpp
 * @brief Allocator guaranteeing over-alignment for SIMD and cache-line use.
 *
 * std::allocator only guarantees alignof(T) (8 bytes for double). Buffers
 * handed to BLIS/LAPACK/Ginkgo benefit from 64-byte alignment (cache line
 * and AVX-512 register width), so this allocator forwards to the aligned
 * form of `operator new` and `operator delete`.
 */
#ifndef NUMINA_ALIGNED_ALLOCATOR_HPP
#define NUMINA_ALIGNED_ALLOCATOR_HPP

#include <bit>
#include <cstddef>
#include <new>
#include <type_traits>

namespace numina::matrix {

/// Alignment, in bytes, of every buffer owned by Numina (cache line and AVX-512 width).
inline constexpr std::size_t kAlignment = 64;

/**
 * @brief Standard-conforming allocator returning Alignment-aligned storage.
 * @tparam T         Element type.
 * @tparam Alignment Alignment in bytes; must be a power of two and at least alignof(T).
 */
template <typename T, std::size_t Alignment = 64>
class AlignedAllocator {
    static_assert(std::has_single_bit(Alignment), "Alignment must be a power of two");
    static_assert(Alignment >= alignof(T), "Alignment must be at least alignof(T)");

public:
    /// Element type of the allocator.
    using value_type = T;
    /// Instances are interchangeable: any two allocators of this type compare equal.
    using is_always_equal = std::true_type;

    /// Required for rebinding in std containers.
    template <typename U>
    struct rebind {
        /// Allocator for elements of type U, with the same alignment.
        using other = AlignedAllocator<U, Alignment>;
    };

    /// @brief Default constructor. The allocator is stateless and noexcept.
    constexpr AlignedAllocator() noexcept = default;

    template <typename U>
    /// Converting constructor from the allocator of another element type with the same
    /// alignment. The allocator holds no state, so there is nothing to copy.
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    /**
     * @brief Allocates storage for n objects of type T.
     * @param n Number of elements.
     * @return Pointer aligned to Alignment bytes.
     * @throws std::bad_array_new_length if n * sizeof(T) overflows.
     * @throws std::bad_alloc on allocation failure.
     */
    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > max_size()) {
            throw std::bad_array_new_length{};
        }
        return static_cast<T*>(
            ::operator new(n * sizeof(T), std::align_val_t{Alignment}));
    }

    /**
     * @brief Releases storage previously obtained from allocate().
     * @param p Pointer returned by allocate().
     * @param n Element count passed to allocate().
     */
    void deallocate(T* p, std::size_t n) noexcept {
        ::operator delete(p, n * sizeof(T), std::align_val_t{Alignment});
    }

    /// Largest element count for which allocate() does not overflow the byte count:
    /// (SIZE_MAX - Alignment) / sizeof(T).
    [[nodiscard]] static constexpr std::size_t max_size() noexcept {
        return (static_cast<std::size_t>(-1) - Alignment) / sizeof(T);
    }

    template <typename U>
    /// Always true: allocators of this type are stateless, so memory from one can be
    /// released through another.
    friend constexpr bool operator==(const AlignedAllocator&,
                                     const AlignedAllocator<U, Alignment>&) noexcept {
        return true;
    }
};

} // namespace numina::matrix

#endif // NUMINA_ALIGNED_ALLOCATOR_HPP
