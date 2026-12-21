/**
 * @file test_arena.cpp
 * @brief Tests for the fixed-capacity arena and its use in sparse assembly.
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "numina/arena.hpp"
#include "numina/sparse_matrix.hpp"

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

void test_alignment_and_bounds() {
    auto arena = numina::matrix::Arena::create(4096);
    CHECK(arena.has_value());
    if (!arena) return;
    // Every block starts on a 64-byte boundary, whatever the previous size was.
    for (std::size_t n : {1u, 7u, 3u, 33u}) {
        auto s = arena->allocate<std::uint8_t>(n);
        CHECK(s.has_value());
        if (s) {
            CHECK(reinterpret_cast<std::uintptr_t>(s->data()) % numina::matrix::kArenaAlignment == 0);
            CHECK(s->size() == n);
        }
    }
    auto d = arena->allocate<double>(10);
    CHECK(d.has_value());
    if (d) CHECK(reinterpret_cast<std::uintptr_t>(d->data()) % numina::matrix::kArenaAlignment == 0);
}

void test_exhaustion_does_not_invalidate_earlier_spans() {
    auto arena = numina::matrix::Arena::create(256);
    CHECK(arena.has_value());
    if (!arena) return;
    auto first = arena->allocate<double>(16); // 128 bytes
    CHECK(first.has_value());
    if (!first) return;
    (*first)[0] = 42.0;
    const double* addr_before = first->data();

    auto too_big = arena->allocate<double>(64); // 512 bytes: does not fit
    CHECK(!too_big.has_value() && too_big.error() == numina::Error::arena_exhausted);

    // Failure leaves the arena and the earlier span untouched.
    CHECK(first->data() == addr_before);
    CHECK((*first)[0] == 42.0);
    CHECK(arena->capacity() == 256);
}

void test_checkpoint_rollback_reuses_memory() {
    auto arena = numina::matrix::Arena::create(1024);
    CHECK(arena.has_value());
    if (!arena) return;
    auto keep = arena->allocate<int>(8);
    CHECK(keep.has_value());
    const auto cp = arena->checkpoint();
    const std::size_t used_at_cp = arena->used();

    auto temp = arena->allocate<int>(100);
    CHECK(temp.has_value());
    const int* temp_addr = temp ? temp->data() : nullptr;
    CHECK(arena->used() > used_at_cp);

    arena->rollback(cp);
    CHECK(arena->used() == used_at_cp);
    // The same space is handed out again, so no new memory is taken.
    auto again = arena->allocate<int>(100);
    CHECK(again.has_value());
    if (again) CHECK(again->data() == temp_addr);
}

void test_zero_and_empty() {
    auto empty = numina::matrix::Arena::create(0);
    CHECK(empty.has_value());
    if (empty) {
        auto zero = empty->allocate<int>(0);
        CHECK(zero.has_value() && zero->empty());
        auto one = empty->allocate<int>(1);
        CHECK(!one.has_value() && one.error() == numina::Error::arena_exhausted);
    }
}

void test_move_keeps_contents() {
    auto made = numina::matrix::Arena::create(512);
    CHECK(made.has_value());
    if (!made) return;
    auto s = made->allocate<int>(4);
    CHECK(s.has_value());
    if (!s) return;
    (*s)[2] = 7;
    numina::matrix::Arena moved = std::move(*made);
    CHECK(moved.capacity() == 512);
    CHECK((*s)[2] == 7);
    CHECK(made->capacity() == 0); // moved-from arena holds nothing
}

/// Builds the same matrix via the arena and via the wrapper, and compares them.
void test_from_triplets_arena_matches_wrapper() {
    using Trip = numina::matrix::Triplet<double>;
    const std::vector<Trip> entries = {
        {0, 3, 1.0}, {0, 3, 2.0}, {2, 0, 5.0}, {4, 1, -1.0}, {2, 0, 0.5}, {1, 1, 9.0},
    };
    auto plain = numina::matrix::SparseMatrixCSR<double>::from_triplets(5, 4, entries);
    CHECK(plain.has_value());

    auto arena = numina::matrix::Arena::create(entries.size() * sizeof(Trip) + numina::matrix::kArenaAlignment);
    CHECK(arena.has_value());
    if (!plain || !arena) return;
    auto staged = numina::matrix::SparseMatrixCSR<double>::from_triplets(5, 4, entries, *arena);
    CHECK(staged.has_value());
    if (!staged) return;

    CHECK(staged->nnz() == plain->nnz());
    CHECK(staged->nnz() == 4); // (0,3) and (2,0) merged; 6 triplets become 4 entries
    CHECK(staged->validate().has_value());
    CHECK(std::equal(staged->major_ptr(), staged->major_ptr() + 6, plain->major_ptr()));
    CHECK(std::equal(staged->minor_idx(), staged->minor_idx() + 4, plain->minor_idx()));
    CHECK(std::equal(staged->values(), staged->values() + 4, plain->values()));
    // Row-major order, duplicates summed: (0,3)=1+2, (1,1)=9, (2,0)=5+0.5, (4,1)=-1.
    CHECK(staged->values()[0] == 3.0);
    CHECK(staged->values()[1] == 9.0);
    CHECK(staged->values()[2] == 5.5);
    CHECK(staged->values()[3] == -1.0);
}

void test_from_triplets_arena_too_small() {
    using Trip = numina::matrix::Triplet<double>;
    const std::vector<Trip> entries = {{0, 0, 1.0}, {1, 1, 2.0}, {2, 2, 3.0}};
    auto arena = numina::matrix::Arena::create(sizeof(Trip)); // room for one entry only
    CHECK(arena.has_value());
    if (!arena) return;
    auto r = numina::matrix::SparseMatrixCSR<double>::from_triplets(3, 3, entries, *arena);
    CHECK(!r.has_value() && r.error() == numina::Error::arena_exhausted);
}

void test_arena_reused_across_assemblies() {
    using Trip = numina::matrix::Triplet<double>;
    const std::vector<Trip> entries = {{0, 0, 1.0}, {1, 1, 2.0}, {1, 1, 3.0}};
    // 50 runs need 50 * 72 bytes; a 256-byte arena only survives them if each run is rolled back.
    auto arena = numina::matrix::Arena::create(256);
    CHECK(arena.has_value());
    if (!arena) return;
    for (int pass = 0; pass < 50; ++pass) {
        const auto cp = arena->checkpoint();
        auto m = numina::matrix::SparseMatrixCSR<double>::from_triplets(2, 2, entries, *arena);
        CHECK(m.has_value());
        if (m) CHECK(m->nnz() == 2);
        arena->rollback(cp);
    }
    CHECK(arena->used() == 0);
}

} // namespace

/// @brief Entry point: runs the arena allocation and rollback test cases of this file.
int main() {
    test_alignment_and_bounds();
    test_exhaustion_does_not_invalidate_earlier_spans();
    test_checkpoint_rollback_reuses_memory();
    test_zero_and_empty();
    test_move_keeps_contents();
    test_from_triplets_arena_matches_wrapper();
    test_from_triplets_arena_too_small();
    test_arena_reused_across_assemblies();

    if (g_failures == 0) {
        std::printf("%d/%d arena checks passed\n", g_checks - g_failures, g_checks);
        return 0;
    }
    std::printf("%d of %d arena checks FAILED\n", g_failures, g_checks);
    return 1;
}
