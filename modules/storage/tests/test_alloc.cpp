/**
 * @file test_alloc.cpp
 * @brief Counts the heap allocations made by Numina's operations after warm-up.
 *
 * The design promises that once the buffers have been sized, the numerical
 * operations do not touch the heap (section 2 of the design document). This
 * test checks that promise by replacing the global operator new and
 * operator delete, counting the allocations made while a measurement window
 * is open.
 *
 * Two kinds of operation are measured:
 *  - steady-state operations, which must make zero allocations after one
 *    warm-up call. They are asserted.
 *  - operations that allocate by nature (creating a matrix, copying,
 *    factorizing). They are counted once and reported, not asserted.
 *
 * The file is built twice. numina_alloc_tests covers storage, arena and
 * sparse matrices and has no external dependency. numina_alloc_dense_tests
 * also covers the BLAS and LAPACKE wrappers and is compiled with
 * NUMINA_ALLOC_WITH_BLAS.
 *
 * @note The counter is global, so it also sees allocations made by libraries
 *       linked into the binary. The BLAS threads are therefore fixed to one
 *       (see CMakeLists.txt), so that worker threads do not add to the count.
 */
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <stdlib.h>
#endif

#include "numina/arena.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/sparse_matrix.hpp"

#if defined(NUMINA_ALLOC_WITH_BLAS)
#include "numina/backend/blas.hpp"
#include "numina/backend/lapack.hpp"
#endif

// ---------------------------------------------------------------------------
// Allocation counter. Every global allocation function is replaced, so that
// no allocation path escapes the count.
// ---------------------------------------------------------------------------

namespace {

std::atomic<std::size_t> g_allocs{0};
std::atomic<bool> g_counting{false};

void note_allocation() noexcept {
    if (g_counting.load(std::memory_order_relaxed)) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
}

void* raw_malloc(std::size_t n) noexcept {
    note_allocation();
    return std::malloc(n == 0 ? 1 : n);
}

void* raw_aligned(std::size_t n, std::size_t align) noexcept {
    note_allocation();
#if defined(_WIN32)
    return _aligned_malloc(n == 0 ? 1 : n, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, n == 0 ? 1 : n) != 0) {
        return nullptr;
    }
    return p;
#endif
}

void raw_free_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void* or_throw(void* p) {
    if (p == nullptr) {
        throw std::bad_alloc{};
    }
    return p;
}

} // namespace

/// @brief Replacement global operator new: counts the allocation and throws std::bad_alloc on failure.
void* operator new(std::size_t n) { return or_throw(raw_malloc(n)); }
/// @brief Replacement global operator new[]: counts the allocation and throws std::bad_alloc on failure.
void* operator new[](std::size_t n) { return or_throw(raw_malloc(n)); }
/// @brief Replacement non-throwing operator new: counts the allocation and returns null on failure.
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return raw_malloc(n); }
/// @brief Replacement non-throwing operator new[]: counts the allocation and returns null on failure.
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return raw_malloc(n); }

/// @brief Replacement over-aligned operator new, aligned to the requested alignment.
void* operator new(std::size_t n, std::align_val_t a) {
    return or_throw(raw_aligned(n, static_cast<std::size_t>(a)));
}
/// @brief Replacement over-aligned operator new[], aligned to the requested alignment.
void* operator new[](std::size_t n, std::align_val_t a) {
    return or_throw(raw_aligned(n, static_cast<std::size_t>(a)));
}
/// @brief Replacement non-throwing over-aligned operator new.
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return raw_aligned(n, static_cast<std::size_t>(a));
}
/// @brief Replacement non-throwing over-aligned operator new[].
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return raw_aligned(n, static_cast<std::size_t>(a));
}

/// @brief Replacement operator delete, releasing memory allocated by the replaced new.
void operator delete(void* p) noexcept { std::free(p); }
/// @brief Replacement operator delete[], releasing memory allocated by the replaced new[].
void operator delete[](void* p) noexcept { std::free(p); }
/// @brief Sized replacement operator delete.
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
/// @brief Sized replacement operator delete[].
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
/// @brief Replacement non-throwing operator delete.
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
/// @brief Replacement non-throwing operator delete[].
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

/// @brief Replacement operator delete for over-aligned memory.
void operator delete(void* p, std::align_val_t) noexcept { raw_free_aligned(p); }
/// @brief Replacement operator delete[] for over-aligned memory.
void operator delete[](void* p, std::align_val_t) noexcept { raw_free_aligned(p); }
/// @brief Sized replacement operator delete for over-aligned memory.
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { raw_free_aligned(p); }
/// @brief Sized replacement operator delete[] for over-aligned memory.
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { raw_free_aligned(p); }
/// @brief Non-throwing replacement operator delete for over-aligned memory.
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { raw_free_aligned(p); }
/// @brief Non-throwing replacement operator delete[] for over-aligned memory.
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { raw_free_aligned(p); }

// ---------------------------------------------------------------------------
// Measurement helpers and reporting.
// ---------------------------------------------------------------------------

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

struct Row {
    std::string name;
    std::size_t allocs;
    bool asserted;
};

std::vector<Row> g_rows;

/// Number of heap allocations made by op(). Only calls made inside op are counted.
template <typename F>
std::size_t allocations_during(F&& op) {
    g_allocs.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_relaxed);
    op();
    g_counting.store(false, std::memory_order_relaxed);
    return g_allocs.load(std::memory_order_relaxed);
}

/**
 * @brief Asserts that an operation makes no allocation once warmed up.
 *
 * One warm-up call sizes the buffers. The following iterations are counted,
 * and every call must succeed.
 *
 * @param name       Label of the row in the report.
 * @param op         Callable returning bool (true on success). Its result is
 *                   discarded only after it is checked.
 * @param iterations Number of measured calls after the warm-up.
 */
template <typename F>
void steady_state(std::string name, F&& op, int iterations = 8) {
    bool all_ok = op();
    const std::size_t n = allocations_during([&] {
        for (int i = 0; i < iterations; ++i) {
            all_ok = op() && all_ok;
        }
    });
    g_rows.push_back({std::move(name), n, true});
    CHECK(all_ok);
    CHECK(n == 0);
}

/**
 * @brief Reports the allocations of one call of an operation that allocates by nature.
 *
 * Not asserted: the report shows what the call costs, so that the figure is
 * visible next to the asserted ones.
 *
 * @param name Label of the row in the report.
 * @param op   Callable executing the operation once.
 */
template <typename F>
void single_call(std::string name, F&& op) {
    g_rows.push_back({std::move(name), allocations_during(op), false});
}

// ---------------------------------------------------------------------------
// Dense storage.
// ---------------------------------------------------------------------------

template <typename T>
void dense_storage(const std::string& t) {
    using numina::matrix::DenseMatrix;

    // resize() within capacity reuses the buffer.
    DenseMatrix<T> M;
    (void)M.resize(64, 64);
    steady_state(t + "::resize (within capacity)", [&] {
        bool ok = M.resize(40, 30).has_value();
        ok = M.resize(17, 9).has_value() && ok;
        ok = M.resize(64, 64).has_value() && ok;
        return ok;
    });

    // Views, BLAS descriptors and element access.
    DenseMatrix<T> A;
    (void)A.resize(13, 7);
    for (std::size_t j = 0; j < A.cols(); ++j) {
        for (std::size_t i = 0; i < A.rows(); ++i) {
            A(i, j) = static_cast<T>(i + 2 * j + 1);
        }
    }
    steady_state(t + "::view / cview / to_blas / blas_from_view / operator()", [&] {
        auto v = A.view();
        auto cv = A.cview();
        auto bm = A.to_blas();
        auto bv = DenseMatrix<T>::blas_from_view(v);
        bool ok = bm.has_value() && bv.has_value() && cv.extent(0) == A.rows();
        double acc = 0.0;
        for (std::size_t j = 0; j < A.cols(); ++j) {
            for (std::size_t i = 0; i < A.rows(); ++i) {
                acc += static_cast<double>(A(i, j));
                A(i, j) = A(i, j) + T(0);
            }
        }
        return ok && std::isfinite(acc);
    });

    // Moves transfer the buffer without copying it.
    DenseMatrix<T> keep;
    (void)keep.resize(9, 9);
    steady_state(t + "::move construction and move assignment", [&] {
        DenseMatrix<T> tmp(std::move(keep));
        keep = std::move(tmp);
        return keep.rows() == 9 && keep.cols() == 9;
    });

    // Allocating by nature: reported for reference.
    DenseMatrix<T> big;
    (void)big.resize(64, 64);
    single_call(t + "::clone (explicit copy)", [&] { (void)big.clone(); });
    single_call(t + "::trim_to (releases capacity)", [&] { (void)big.trim_to(4, 4); });
}

// ---------------------------------------------------------------------------
// Arena.
// ---------------------------------------------------------------------------

void arena_tests() {
    auto arena = numina::matrix::Arena::create(1u << 16);
    if (!arena) {
        CHECK(false);
        return;
    }
    steady_state("Arena::allocate + rollback (checkpoint loop)", [&] {
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
            const auto cp = arena->checkpoint();
            auto a = arena->allocate<double>(256);
            auto b = arena->allocate<float>(100);
            ok = a.has_value() && b.has_value() && ok;
            arena->rollback(cp);
        }
        return ok;
    });
    steady_state("Arena::reset + allocate", [&] {
        arena->reset();
        auto a = arena->allocate<double>(512);
        return a.has_value();
    });
}

// ---------------------------------------------------------------------------
// Sparse storage.
// ---------------------------------------------------------------------------

void sparse_tests() {
    using Csr = numina::matrix::SparseMatrixCSR<double>;
    constexpr std::size_t n = 200;

    // Tridiagonal Laplacian-like pattern: 3n - 2 entries.
    std::vector<numina::matrix::Triplet<double>> trips;
    trips.reserve(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        trips.push_back({i, i, 2.0});
        if (i + 1 < n) {
            trips.push_back({i, i + 1, -1.0});
            trips.push_back({i + 1, i, -1.0});
        }
    }

    auto built = Csr::from_triplets(n, n, trips);
    if (!built) {
        CHECK(false);
        return;
    }
    Csr A = std::move(*built);
    std::vector<double> values(A.nnz(), 1.0);

    steady_state("CompressedMatrix::update_values", [&] {
        return A.update_values(values).has_value();
    });
    steady_state("CompressedMatrix::view + validate", [&] {
        auto v = A.view();
        return v.nnz == A.nnz() && A.validate().has_value();
    });

    // Reuse of the destination buffers: the first call sizes them (warm-up),
    // then every conversion into the same matrix must be allocation-free.
    numina::matrix::SparseMatrixCSC<double> C;
    steady_state("CompressedMatrix::convert_into (reused destination)", [&] {
        A.convert_into(C);
        return C.validate().has_value() && C.nnz() == A.nnz();
    });

    // Allocating by nature: reported for reference.
    auto explicit_arena = numina::matrix::Arena::create(trips.size() * sizeof(numina::matrix::Triplet<double>) +
                                                numina::matrix::kArenaAlignment);
    if (!explicit_arena) {
        CHECK(false);
        return;
    }
    single_call("CompressedMatrix::from_triplets (explicit arena)", [&] {
        (void)Csr::from_triplets(n, n, trips, *explicit_arena);
    });
    single_call("CompressedMatrix::convert<col> (CSR to CSC)", [&] {
        (void)A.convert<numina::matrix::Major::col>();
    });
}

// ---------------------------------------------------------------------------
// BLAS and LAPACKE wrappers (only with NUMINA_ALLOC_WITH_BLAS).
// ---------------------------------------------------------------------------

#if defined(NUMINA_ALLOC_WITH_BLAS)
void dense_ops_tests() {
    using numina::matrix::DenseMatrix;
    using numina::linalg::Op;

    constexpr std::size_t n = 48;
    constexpr std::size_t nrhs = 4;

    // Well-conditioned, symmetric positive definite: diagonally dominant.
    DenseMatrix<double> S;
    (void)S.resize(n, n);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(i > j ? i - j : j - i);
            S(i, j) = (i == j) ? static_cast<double>(n) + 1.0 : 1.0 / (1.0 + d);
        }
    }
    // Nonsymmetric, nonsingular, for the LU path.
    DenseMatrix<double> G = S.clone();
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = j + 1; i < n; ++i) {
            G(i, j) += 0.1;
        }
    }

    DenseMatrix<double> A = S.clone();
    DenseMatrix<double> B = S.clone();
    DenseMatrix<double> C = S.clone();
    (void)B.resize(n, n);
    (void)C.resize(n, n);
    std::vector<double> x(n, 1.0);
    std::vector<double> y(n, 0.0);

    steady_state("backend::gemm (C preallocated)", [&] {
        return numina::linalg::gemm(Op::none, Op::none, 1.0, A, A, 0.0, C).has_value();
    });
    steady_state("backend::gemv (y preallocated)", [&] {
        return numina::linalg::gemv(Op::none, 1.0, A, std::span<const double>(x), 0.0,
                                     std::span<double>(y))
            .has_value();
    });
    steady_state("backend::axpy", [&] {
        return numina::linalg::axpy(0.5, std::span<const double>(x), std::span<double>(y))
            .has_value();
    });

    // Factorizations are reported once; the solves are asserted.
    std::optional<numina::linalg::CholeskyFactorization<double>> chol;
    single_call("backend::CholeskyFactorization::factorize", [&] {
        auto f = numina::linalg::CholeskyFactorization<double>::factorize(S.clone());
        if (f) {
            chol.emplace(std::move(*f));
        }
    });
    std::optional<numina::linalg::LUFactorization<double>> lu;
    single_call("backend::LUFactorization::factorize", [&] {
        auto f = numina::linalg::LUFactorization<double>::factorize(G.clone());
        if (f) {
            lu.emplace(std::move(*f));
        }
    });
    single_call("backend::symmetric_eigen", [&] {
        (void)numina::linalg::symmetric_eigen(S.clone());
    });

    if (!chol || !lu) {
        CHECK(false);
        return;
    }
    DenseMatrix<double> rhs_c;
    DenseMatrix<double> rhs_l;
    (void)rhs_c.resize(n, nrhs);
    (void)rhs_l.resize(n, nrhs);
    steady_state("backend::CholeskyFactorization::solve (B preallocated)", [&] {
        return chol->solve(rhs_c).has_value();
    });
    steady_state("backend::LUFactorization::solve (B preallocated)", [&] {
        return lu->solve(rhs_l).has_value();
    });

    // QR: applying Q reuses the workspace kept by the factorization, so it is
    // asserted. Factorize, q and the pivoted solver allocate their results and
    // are reported.
    std::optional<numina::linalg::QRFactorization<double>> qrf;
    single_call("backend::QRFactorization::factorize", [&] {
        auto f = numina::linalg::QRFactorization<double>::factorize(G.clone());
        if (f) {
            qrf.emplace(std::move(*f));
        }
    });
    if (!qrf) {
        CHECK(false);
        return;
    }
    DenseMatrix<double> qrhs;
    (void)qrhs.resize(n, nrhs);
    steady_state("backend::QRFactorization::apply_qt (B preallocated)", [&] {
        return qrf->apply_qt(qrhs).has_value();
    });
    steady_state("backend::QRFactorization::apply_q (B preallocated)", [&] {
        return qrf->apply_q(qrhs).has_value();
    });
    single_call("backend::QRFactorization::q", [&] { (void)qrf->q(); });
    single_call("backend::least_squares_pivoted", [&] {
        (void)numina::linalg::least_squares_pivoted(G.clone(), rhs_l);
    });
}
#endif

void print_report() {
    std::printf("\n%-72s %12s  %s\n", "operation", "allocations", "policy");
    std::printf("%-72s %12s  %s\n", std::string(72, '-').c_str(),
                std::string(12, '-').c_str(), "------");
    for (const Row& r : g_rows) {
        std::printf("%-72s %12zu  %s\n", r.name.c_str(), r.allocs,
                    r.asserted ? "must be 0" : "reported");
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
}

} // namespace

/// @brief Entry point: runs the allocation test cases of this file.
int main() {
    dense_storage<double>("DenseMatrix<double>");
    dense_storage<float>("DenseMatrix<float>");
    arena_tests();
    sparse_tests();
#if defined(NUMINA_ALLOC_WITH_BLAS)
    dense_ops_tests();
#endif
    print_report();
    return g_failures == 0 ? 0 : 1;
}
