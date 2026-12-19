/**
 * @file test_sparse.cpp
 * @brief Unit tests for CompressedMatrix (CSR/CSC). No external dependencies.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

using T = double;
using Tr = numina::matrix::Triplet<T>;

// 3x4 matrix:
//   [ 1 0 2 0 ]
//   [ 0 3 0 0 ]
//   [ 4 0 0 5 ]
// Input order is shuffled on purpose, and (0,2) is given twice (2 + 1 = 3 sums).
std::vector<Tr> sample_triplets() {
    return {
        {2, 3, 5.0}, {0, 2, 2.0}, {1, 1, 3.0}, {0, 0, 1.0}, {2, 0, 4.0}, {0, 2, 1.0},
    };
}

// Dense reconstruction, used as an oracle for every format conversion.
template <typename M>
std::vector<T> to_dense(const M& m) {
    const auto v = m.view();
    std::vector<T> d(v.rows * v.cols, 0.0);
    const std::size_t md = (M::major == numina::matrix::Major::row) ? v.rows : v.cols;
    for (std::size_t i = 0; i < md; ++i)
        for (auto k = v.major_ptr[i]; k < v.major_ptr[i + 1]; ++k) {
            const std::size_t j = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M::major == numina::matrix::Major::row) ? i : j;
            const std::size_t c = (M::major == numina::matrix::Major::row) ? j : i;
            d[r * v.cols + c] = v.values[k];
        }
    return d;
}

const std::vector<T> kExpectedDense = {
    1, 0, 3, 0,
    0, 3, 0, 0,
    4, 0, 0, 5,
};

void test_from_triplets_csr() {
    auto r = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets());
    CHECK(r.has_value());
    auto& A = *r;
    CHECK(A.rows() == 3 && A.cols() == 4);
    CHECK(A.nnz() == 5);  // six inputs, one duplicate merged
    CHECK(A.validate().has_value());
    CHECK(to_dense(A) == kExpectedDense);

    // Row pointers for CSR: rows 0,1,2 hold 2,1,2 entries.
    const auto v = A.view();
    CHECK(v.major_ptr[0] == 0 && v.major_ptr[1] == 2 && v.major_ptr[2] == 3 && v.major_ptr[3] == 5);
}

void test_from_triplets_rejects_out_of_range() {
    std::vector<Tr> bad = {{3, 0, 1.0}};  // row 3 in a 3-row matrix
    auto r = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, bad);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::index_out_of_range);
}

void test_convert_csr_to_csc_and_back() {
    auto csr = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    auto csc = csr.convert<numina::matrix::Major::col>();
    CHECK(csc.validate().has_value());
    CHECK(csc.nnz() == csr.nnz());
    CHECK(to_dense(csc) == kExpectedDense);

    auto back = csc.convert<numina::matrix::Major::row>();
    CHECK(back.validate().has_value());
    CHECK(to_dense(back) == kExpectedDense);
}

void test_convert_keeps_minor_indices_sorted() {
    // A denser pattern, so that sorting bugs in the transposition would show.
    std::vector<Tr> t;
    for (std::size_t i = 0; i < 20; ++i)
        for (std::size_t j = 0; j < 20; ++j)
            if ((i * 7 + j * 3) % 5 == 0) t.push_back({i, j, static_cast<T>(i * 100 + j)});
    auto csr = numina::matrix::SparseMatrixCSR<T>::from_triplets(20, 20, t).value();
    auto csc = csr.convert<numina::matrix::Major::col>();
    CHECK(csc.validate().has_value());  // validate() enforces strictly increasing minors
    CHECK(to_dense(csc) == to_dense(csr));
}

void test_update_values_in_place() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    const T* before = A.values();
    std::vector<T> nv(A.nnz(), 2.0);
    CHECK(A.update_values(nv).has_value());
    CHECK(A.values() == before);  // same buffer, no reallocation
    CHECK(A.values()[0] == 2.0);

    std::vector<T> wrong(A.nnz() + 1, 0.0);
    auto r = A.update_values(wrong);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::invalid_structure);
}

void test_buffers_are_aligned() {
    auto A = numina::matrix::SparseMatrixCSC<T>::from_triplets(3, 4, sample_triplets()).value();
    CHECK(reinterpret_cast<std::uintptr_t>(A.values()) % 64 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(A.minor_idx()) % 64 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(A.major_ptr()) % 64 == 0);
}

void test_move_leaves_source_empty() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    numina::matrix::SparseMatrixCSR<T> B(std::move(A));
    CHECK(B.nnz() == 5);
    CHECK(A.rows() == 0 && A.cols() == 0);
    CHECK(A.values() == nullptr);
}

void test_empty_matrix() {
    auto r = numina::matrix::SparseMatrixCSR<T>::from_triplets(4, 4, {});
    CHECK(r.has_value());
    CHECK(r->nnz() == 0);
    CHECK(r->validate().has_value());
    auto csc = r->convert<numina::matrix::Major::col>();
    CHECK(csc.validate().has_value());
}

// The dense pattern of kExpectedDense with every nonzero replaced by v.
std::vector<T> pattern_with_value(T v) {
    std::vector<T> d = kExpectedDense;
    for (T& x : d)
        if (x != 0.0) x = v;
    return d;
}

void test_topology_is_shared_not_copied() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    const std::vector<T> nv(A.nnz(), 7.0);
    auto B = numina::matrix::SparseMatrixCSR<T>::from_topology(A.topology(), nv);
    CHECK(B.has_value());
    CHECK(B->shares_topology_with(A));
    CHECK(B->major_ptr() == A.major_ptr());  // same pattern storage, no copy
    CHECK(B->minor_idx() == A.minor_idx());
    CHECK(B->values() != A.values());        // values belong to each matrix
    CHECK(B->validate().has_value());
    CHECK(to_dense(*B) == pattern_with_value(7.0));
    CHECK(to_dense(A) == kExpectedDense);    // the sharer did not touch A
}

void test_from_topology_rejects_bad_input() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    const std::vector<T> wrong(A.nnz() + 1, 0.0);
    auto r = numina::matrix::SparseMatrixCSR<T>::from_topology(A.topology(), wrong);
    CHECK(!r.has_value());
    CHECK(r.error() == numina::Error::invalid_structure);

    const std::vector<T> any(5, 0.0);
    auto n = numina::matrix::SparseMatrixCSR<T>::from_topology(nullptr, any);
    CHECK(!n.has_value());
    CHECK(n.error() == numina::Error::invalid_structure);
}

void test_pattern_outlives_its_first_owner() {
    numina::matrix::TopologyHandle<std::int32_t, numina::matrix::Major::row> topo;
    {
        auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
        topo = A.topology();
        CHECK(topo.use_count() == 2);  // A and our local handle
    }
    CHECK(topo.use_count() == 1);       // A is gone, the pattern is still alive
    const std::vector<T> nv(topo->nnz(), 2.0);
    auto B = numina::matrix::SparseMatrixCSR<T>::from_topology(topo, nv).value();
    CHECK(topo.use_count() == 2);
    CHECK(B.validate().has_value());
    CHECK(to_dense(B) == pattern_with_value(2.0));
}

void test_one_pattern_many_value_sets() {
    // Time-stepping pattern: one topology, several matrices with their own values.
    auto base = numina::matrix::SparseMatrixCSC<T>::from_triplets(3, 4, sample_triplets()).value();
    std::vector<numina::matrix::SparseMatrixCSC<T>> steps;
    for (int s = 1; s <= 3; ++s) {
        const std::vector<T> nv(base.nnz(), static_cast<T>(s));
        steps.push_back(numina::matrix::SparseMatrixCSC<T>::from_topology(base.topology(), nv).value());
    }
    for (std::size_t s = 0; s < steps.size(); ++s) {
        CHECK(steps[s].shares_topology_with(base));
        CHECK(steps[s].validate().has_value());
        CHECK(to_dense(steps[s]) == pattern_with_value(static_cast<T>(s + 1)));
    }
    const auto base_topo = base.topology();  // named: a temporary would add one to use_count
    CHECK(base_topo.use_count() == static_cast<long>(2 + steps.size()));
}

void test_update_values_does_not_affect_sharers() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    auto B = numina::matrix::SparseMatrixCSR<T>::from_topology(
                 A.topology(), std::vector<T>(A.nnz(), 1.0))
                 .value();
    const auto topo_before = B.topology();
    const T a_first = A.values()[0];
    const std::vector<T> nv(B.nnz(), 9.0);
    CHECK(B.update_values(nv).has_value());
    CHECK(B.topology() == topo_before);     // the pattern is untouched
    CHECK(A.values()[0] == a_first);        // the sharer keeps its values
    CHECK(B.values()[0] == 9.0);
    CHECK(to_dense(A) == kExpectedDense);
}

void test_move_transfers_pattern() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    const auto topo = A.topology();
    numina::matrix::SparseMatrixCSR<T> B(std::move(A));
    CHECK(B.topology() == topo);
    CHECK(A.topology() == nullptr);
    CHECK(A.nnz() == 0 && A.values() == nullptr);
    CHECK(A.view().major_ptr == nullptr);

    numina::matrix::SparseMatrixCSR<T> C;
    C = std::move(B);
    CHECK(C.topology() == topo);
    CHECK(B.topology() == nullptr);
    CHECK(C.validate().has_value());
}

void test_clone_shares_pattern_copies_values() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    auto C = A.clone();
    CHECK(C.shares_topology_with(A));
    CHECK(C.values() != A.values());
    CHECK(to_dense(C) == kExpectedDense);
    const std::vector<T> zeros(C.nnz(), 0.0);
    CHECK(C.update_values(zeros).has_value());
    CHECK(to_dense(A) == kExpectedDense);   // A is independent of the clone's values
}

void test_convert_builds_its_own_pattern() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    auto csc = A.convert<numina::matrix::Major::col>();
    const auto csc_topo = csc.topology();    // named: a temporary would add one to use_count
    const auto a_topo = A.topology();
    CHECK(csc_topo != nullptr);
    CHECK(csc_topo.use_count() == 2);        // csc and csc_topo: a new pattern, not a shared one
    CHECK(a_topo.use_count() == 2);          // A and a_topo: the source pattern is unaffected
    CHECK(csc.validate().has_value());
    CHECK(to_dense(csc) == kExpectedDense);
}

void test_convert_into_matches_convert() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    numina::matrix::SparseMatrixCSC<T> out;
    A.convert_into(out);
    CHECK(out.validate().has_value());
    CHECK(out.nnz() == A.nnz());
    CHECK(to_dense(out) == kExpectedDense);
}

void test_convert_into_reuses_buffers() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    numina::matrix::SparseMatrixCSC<T> out;
    A.convert_into(out);
    // Raw pointers, not handles: a live handle would raise use_count and,
    // correctly, stop convert_into from reusing the pattern.
    const void* topo = out.topology().get();
    const auto* ptr = out.major_ptr();
    const auto* idx = out.minor_idx();
    const auto* val = out.values();

    A.convert_into(out);  // same size: every buffer is reused
    CHECK(out.topology().get() == topo);
    CHECK(out.major_ptr() == ptr);
    CHECK(out.minor_idx() == idx);
    CHECK(out.values() == val);
    CHECK(out.validate().has_value());
    CHECK(to_dense(out) == kExpectedDense);
}

void test_convert_into_keeps_shared_pattern_intact() {
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    numina::matrix::SparseMatrixCSC<T> out = A.convert<numina::matrix::Major::col>();
    const auto held = out.topology();  // another owner of the current pattern
    const std::vector<std::int32_t> before(held->minor_idx(), held->minor_idx() + held->nnz());

    A.convert_into(out);
    CHECK(out.topology() != held);     // out moved to a new pattern
    CHECK(held.use_count() == 1);      // only our local handle still holds the old one
    CHECK(std::equal(before.begin(), before.end(), held->minor_idx()));
    CHECK(held->validate().has_value());
    CHECK(out.validate().has_value());
    CHECK(to_dense(out) == kExpectedDense);
}

void test_convert_into_resizes_destination() {
    // The destination starts with a different shape and size.
    const std::vector<Tr> two = {{0, 0, 1.0}, {1, 1, 2.0}};
    auto small = numina::matrix::SparseMatrixCSR<T>::from_triplets(2, 2, two).value();
    numina::matrix::SparseMatrixCSC<T> out = small.convert<numina::matrix::Major::col>();
    auto A = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets()).value();
    A.convert_into(out);
    CHECK(out.rows() == 3 && out.cols() == 4);
    CHECK(out.nnz() == A.nnz());
    CHECK(out.validate().has_value());
    CHECK(to_dense(out) == kExpectedDense);
}

void test_convert_into_round_trip() {
    std::vector<Tr> t;
    for (std::size_t i = 0; i < 20; ++i)
        for (std::size_t j = 0; j < 20; ++j)
            if ((i * 7 + j * 3) % 5 == 0) t.push_back({i, j, static_cast<T>(i * 100 + j)});
    auto csr = numina::matrix::SparseMatrixCSR<T>::from_triplets(20, 20, t).value();
    const auto want = to_dense(csr);

    numina::matrix::SparseMatrixCSC<T> csc;
    csr.convert_into(csc);
    numina::matrix::SparseMatrixCSR<T> back;
    csc.convert_into(back);
    CHECK(csc.validate().has_value());
    CHECK(back.validate().has_value());
    CHECK(to_dense(csc) == want);
    CHECK(to_dense(back) == want);
}

void test_convert_into_empty_source() {
    numina::matrix::SparseMatrixCSR<T> E;
    numina::matrix::SparseMatrixCSC<T> out = numina::matrix::SparseMatrixCSR<T>::from_triplets(3, 4, sample_triplets())
                                         .value()
                                         .convert<numina::matrix::Major::col>();
    E.convert_into(out);
    CHECK(out.topology() == nullptr);
    CHECK(out.nnz() == 0);
}

void test_default_constructed_is_empty() {
    numina::matrix::SparseMatrixCSR<T> E;
    CHECK(E.topology() == nullptr);
    CHECK(E.rows() == 0 && E.cols() == 0 && E.nnz() == 0);
    CHECK(E.view().major_ptr == nullptr);
    CHECK(!E.validate().has_value());
    auto c = E.convert<numina::matrix::Major::col>();
    CHECK(c.topology() == nullptr && c.nnz() == 0);
}

#if defined(__unix__) || defined(__APPLE__)
#define NUMINA_TEST_POSIX 1
#endif

// ASan reserves a large virtual address range at start-up, so RLIMIT_AS cannot
// be lowered under it: the allocation-failure test is skipped there.
#if defined(__SANITIZE_ADDRESS__)
#define NUMINA_TEST_UNDER_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NUMINA_TEST_UNDER_ASAN 1
#endif
#endif

/**
 * @brief An allocation that the system cannot satisfy is reported as an Error.
 *
 * The pointer array of CSR for 2^31-1 rows is about 8 GB. With the address
 * space capped at 512 MB, the allocation fails and from_triplets must return
 * allocation_failed instead of letting std::bad_alloc escape. The check runs in
 * a child process so that the cap does not affect the rest of the suite.
 */
void test_from_triplets_allocation_failure_is_an_error() {
#if defined(NUMINA_TEST_POSIX) && !defined(NUMINA_TEST_UNDER_ASAN)
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        rlimit lim{512ULL << 20, 512ULL << 20};
        if (setrlimit(RLIMIT_AS, &lim) != 0) {
            _exit(2);
        }
        const std::vector<Tr> one{{0, 0, 1.0}};
        const auto r = numina::matrix::SparseMatrixCSR<T>::from_triplets(
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()), 1, one);
        _exit(!r && r.error() == numina::Error::allocation_failed ? 0 : 1);
    }
    if (pid > 0) {
        int status = 0;
        CHECK(waitpid(pid, &status, 0) == pid);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
#else
    std::printf("skipped: allocation-failure check needs POSIX and no sanitizer\n");
#endif
}

} // namespace

/// @brief Entry point: runs the sparse matrix storage test cases of this file.
int main() {
    test_from_triplets_allocation_failure_is_an_error();
    test_from_triplets_csr();
    test_from_triplets_rejects_out_of_range();
    test_convert_csr_to_csc_and_back();
    test_convert_keeps_minor_indices_sorted();
    test_update_values_in_place();
    test_buffers_are_aligned();
    test_move_leaves_source_empty();
    test_empty_matrix();
    test_topology_is_shared_not_copied();
    test_from_topology_rejects_bad_input();
    test_pattern_outlives_its_first_owner();
    test_one_pattern_many_value_sets();
    test_update_values_does_not_affect_sharers();
    test_move_transfers_pattern();
    test_clone_shares_pattern_copies_values();
    test_convert_builds_its_own_pattern();
    test_default_constructed_is_empty();
    test_convert_into_matches_convert();
    test_convert_into_reuses_buffers();
    test_convert_into_keeps_shared_pattern_intact();
    test_convert_into_resizes_destination();
    test_convert_into_round_trip();
    test_convert_into_empty_source();

    std::printf("%d/%d sparse checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
