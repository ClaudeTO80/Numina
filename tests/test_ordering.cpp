/**
 * @file test_ordering.cpp
 * @brief Unit tests for reverse Cuthill-McKee, minimum degree, fill counting and
 *        symmetric permutation. No external dependencies.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "numina/ordering.hpp"
#include "numina/sparse_matrix.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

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
using Tr = numina::Triplet<T>;
using Csr = numina::SparseMatrixCSR<T>;
using Csc = numina::SparseMatrixCSC<T>;
using numina::Permutation;

// Dense row-major copy, used as the oracle for every comparison.
template <typename M>
std::vector<T> to_dense(const M& m) {
    const auto v = m.view();
    std::vector<T> d(v.rows * v.cols, 0.0);
    const std::size_t md = (M::major == numina::Major::row) ? v.rows : v.cols;
    for (std::size_t i = 0; i < md; ++i)
        for (auto k = v.major_ptr[i]; k < v.major_ptr[i + 1]; ++k) {
            const auto j = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M::major == numina::Major::row) ? i : j;
            const std::size_t c = (M::major == numina::Major::row) ? j : i;
            d[r * v.cols + c] = v.values[k];
        }
    return d;
}

// Largest |i - j| over the stored nonzeros.
template <typename M>
std::size_t bandwidth(const M& m) {
    const auto d = to_dense(m);
    const std::size_t n = m.cols();
    std::size_t bw = 0;
    for (std::size_t i = 0; i < m.rows(); ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (d[i * n + j] != 0.0)
                bw = std::max(bw, i > j ? i - j : j - i);
    return bw;
}

Permutation identity(std::size_t n) {
    Permutation p(n);
    std::iota(p.begin(), p.end(), std::size_t{0});
    return p;
}

// Symmetric tridiagonal pattern (a path graph) with a nonzero diagonal.
Csr path_matrix(std::size_t n) {
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 2.0});
        if (i + 1 < n) {
            t.push_back({i, i + 1, -1.0});
            t.push_back({i + 1, i, -1.0});
        }
    }
    return Csr::from_triplets(n, n, t).value();
}

// 5-point Laplacian on a side x side grid, row-major numbering.
Csr grid_matrix(std::size_t side) {
    const std::size_t n = side * side;
    std::vector<Tr> t;
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const std::size_t p = y * side + x;
            t.push_back({p, p, 4.0});
            if (x + 1 < side) { t.push_back({p, p + 1, -1.0}); t.push_back({p + 1, p, -1.0}); }
            if (y + 1 < side) { t.push_back({p, p + side, -1.0}); t.push_back({p + side, p, -1.0}); }
        }
    return Csr::from_triplets(n, n, t).value();
}

// Arrow matrix: node 0 (the hub) is connected to every other node.
Csr arrow_matrix(std::size_t n) {
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 4.0});
        if (i > 0) {
            t.push_back({0, i, 1.0});
            t.push_back({i, 0, 1.0});
        }
    }
    return Csr::from_triplets(n, n, t).value();
}

void test_permutation_validity() {
    using namespace numina::ordering;
    CHECK(is_permutation({2, 0, 1}, 3));
    CHECK(!is_permutation({0, 0, 1}, 3));  // duplicate
    CHECK(!is_permutation({0, 1, 3}, 3));  // out of range
    CHECK(!is_permutation({0, 1}, 3));     // wrong size

    std::mt19937 gen(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t n = 60;
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 1.0});
        for (std::size_t j = 0; j < n; ++j)
            if (i != j && u(gen) < 0.05) t.push_back({i, j, 1.0});
    }
    auto A = Csr::from_triplets(n, n, t).value();
    auto rcm = numina::reverse_cuthill_mckee(A);
    auto md = numina::minimum_degree_order(A);
    CHECK(rcm.has_value() && is_permutation(*rcm, n));
    CHECK(md.has_value() && is_permutation(*md, n));
}

void test_rcm_recovers_band_of_scrambled_path() {
    const std::size_t n = 200;
    const Csr A = path_matrix(n);
    std::mt19937 gen(42);
    Permutation scramble = identity(n);
    std::shuffle(scramble.begin(), scramble.end(), gen);
    auto scrambled = numina::permute_symmetric(A, scramble).value();
    CHECK(bandwidth(scrambled) > 10);  // the shuffle really spread the band out

    auto perm = numina::reverse_cuthill_mckee(scrambled);
    CHECK(perm.has_value());
    auto banded = numina::permute_symmetric(scrambled, *perm).value();
    CHECK(bandwidth(banded) == 1);     // a path has bandwidth 1 once ordered
}

void test_rcm_handles_disconnected_graph() {
    // Two paths of 40 nodes each, interleaved.
    const std::size_t n = 80;
    // Even indices form one path, odd indices another.
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 2.0});
        const std::size_t next = i + 2;
        if (next < n) {
            t.push_back({i, next, -1.0});
            t.push_back({next, i, -1.0});
        }
    }
    auto A = Csr::from_triplets(n, n, t).value();
    auto perm = numina::reverse_cuthill_mckee(A);
    CHECK(perm.has_value() && numina::ordering::is_permutation(*perm, n));
    auto B = numina::permute_symmetric(A, *perm).value();
    CHECK(bandwidth(B) <= 2);  // each path is banded on its own
    CHECK(B.validate().has_value());
}

void test_minimum_degree_eliminates_hub_late() {
    // Leaves go first. When only the hub and one leaf remain, both have degree 1
    // and the tie goes to the smaller index, so the hub may be second to last.
    // Either position gives zero fill-in; this checks the hub is among the last two.
    const std::size_t n = 50;
    const Csr A = arrow_matrix(n);
    auto perm = numina::minimum_degree_order(A);
    CHECK(perm.has_value());
    CHECK(perm->size() >= 2 && (perm->back() == 0 || (*perm)[n - 2] == 0));
}

void test_minimum_degree_removes_arrow_fill() {
    const std::size_t n = 50;
    const Csr A = arrow_matrix(n);
    auto natural = numina::elimination_fill(A, identity(n));
    auto md = numina::minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value());
    auto fill = numina::elimination_fill(A, *md);
    CHECK(fill.has_value());
    // Natural order eliminates the hub first and fills the whole lower triangle.
    CHECK(*natural == (n - 1) * (n - 2) / 2 + (n - 1));
    // Minimum degree: each leaf has only the hub as neighbour, so no fill at all.
    CHECK(*fill == n - 1);
}

void test_minimum_degree_beats_natural_on_grid() {
    const Csr A = grid_matrix(12);
    const std::size_t n = A.rows();
    auto natural = numina::elimination_fill(A, identity(n));
    auto md = numina::minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value());
    auto fill = numina::elimination_fill(A, *md);
    CHECK(fill.has_value());
    CHECK(*fill < *natural);
}

void test_fill_of_tridiagonal_is_none() {
    const std::size_t n = 30;
    const Csr A = path_matrix(n);
    auto fill = numina::elimination_fill(A, identity(n));
    CHECK(fill.has_value());
    CHECK(*fill == n - 1);  // one subdiagonal entry per column, no fill-in
}

void test_permute_symmetric_moves_entries() {
    std::mt19937 gen(3);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const std::size_t n = 25;
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (u(gen) > 0.3) t.push_back({i, j, u(gen)});
    auto A = Csr::from_triplets(n, n, t).value();
    auto C = numina::SparseMatrixCSC<T>::from_triplets(n, n, t).value();

    Permutation p = identity(n);
    std::shuffle(p.begin(), p.end(), gen);
    const auto dA = to_dense(A);

    auto Bp = numina::permute_symmetric(A, p);
    CHECK(Bp.has_value());
    if (Bp) {
        const auto dB = to_dense(*Bp);
        bool ok = true;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                ok = ok && dB[i * n + j] == dA[p[i] * n + p[j]];
        CHECK(ok);
        CHECK(Bp->validate().has_value());
    }

    // The same permutation on the CSC matrix gives the same result.
    auto Cp = numina::permute_symmetric(C, p);
    CHECK(Cp.has_value());
    if (Cp) {
        const auto dC = to_dense(*Cp);
        bool ok = true;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                ok = ok && dC[i * n + j] == dA[p[i] * n + p[j]];
        CHECK(ok);
    }
}

void test_errors_and_empty_input() {
    // Non-square input.
    const std::vector<Tr> one = {{0, 0, 1.0}};
    auto rect = Csr::from_triplets(3, 4, one).value();
    CHECK(!numina::reverse_cuthill_mckee(rect).has_value());
    CHECK(numina::reverse_cuthill_mckee(rect).error() == numina::Error::dimension_mismatch);
    CHECK(!numina::minimum_degree_order(rect).has_value());
    CHECK(!numina::permute_symmetric(rect, identity(3)).has_value());

    // A permutation of the wrong length or with a repeat is rejected.
    const Csr A = path_matrix(4);
    CHECK(!numina::permute_symmetric(A, {0, 1, 2}).has_value());
    CHECK(numina::permute_symmetric(A, {0, 1, 1, 3}).error() == numina::Error::invalid_structure);
    CHECK(!numina::elimination_fill(A, {0, 0, 1, 2}).has_value());

    // Empty matrix: valid, with empty orderings.
    const Csr E = Csr::from_triplets(0, 0, {}).value();
    auto re = numina::reverse_cuthill_mckee(E);
    auto me = numina::minimum_degree_order(E);
    CHECK(re.has_value() && re->empty());
    CHECK(me.has_value() && me->empty());
}

} // namespace

// Dense symmetric matrix of size k: every node is adjacent to every other.
Csr clique_matrix(std::size_t k) {
    std::vector<Tr> t;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) t.push_back({i, j, i == j ? 2.0 : 1.0});
    return Csr::from_triplets(k, k, t).value();
}

void test_amd_is_a_permutation() {
    const std::size_t n = 60;
    std::mt19937 gen(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 1.0});
        for (std::size_t j = 0; j < n; ++j)
            if (i != j && u(gen) < 0.06) t.push_back({i, j, 1.0});
    }
    const Csr random = Csr::from_triplets(n, n, t).value();
    auto p = numina::approximate_minimum_degree_order(random);
    CHECK(p.has_value() && numina::ordering::is_permutation(*p, n));

    auto arrow = numina::approximate_minimum_degree_order(arrow_matrix(50));
    CHECK(arrow.has_value() && numina::ordering::is_permutation(*arrow, 50));

    auto clique = numina::approximate_minimum_degree_order(clique_matrix(9));
    CHECK(clique.has_value() && numina::ordering::is_permutation(*clique, 9));

    auto empty = numina::approximate_minimum_degree_order(Csr::from_triplets(0, 0, {}).value());
    CHECK(empty.has_value() && empty->empty());

    auto rect = Csr::from_triplets(3, 4, std::vector<Tr>{{0, 0, 1.0}}).value();
    CHECK(numina::approximate_minimum_degree_order(rect).error() == numina::Error::dimension_mismatch);
}

void test_amd_path_and_arrow_have_no_fill() {
    const std::size_t n = 40;
    auto path = numina::approximate_minimum_degree_order(path_matrix(n));
    CHECK(path.has_value());
    auto fill_path = numina::elimination_fill(path_matrix(n), *path);
    CHECK(fill_path.has_value() && *fill_path == n - 1);

    const Csr A = arrow_matrix(n);
    auto p = numina::approximate_minimum_degree_order(A);
    CHECK(p.has_value());
    auto fill = numina::elimination_fill(A, *p);
    CHECK(fill.has_value() && *fill == n - 1);  // the hub must not be eliminated first
}

void test_amd_merges_indistinguishable_nodes() {
    // In a clique every order has the same fill, k(k-1)/2, whatever the merging does.
    // A wrong supervariable merge would change the permutation's validity or this count.
    const std::size_t k = 12;
    const Csr A = clique_matrix(k);
    auto p = numina::approximate_minimum_degree_order(A);
    CHECK(p.has_value() && numina::ordering::is_permutation(*p, k));
    auto fill = numina::elimination_fill(A, *p);
    CHECK(fill.has_value() && *fill == k * (k - 1) / 2);
}

void test_amd_fill_close_to_minimum_degree_on_grid() {
    const Csr A = grid_matrix(20);
    const std::size_t n = A.rows();
    numina::Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto natural = numina::elimination_fill(A, id);
    auto md = numina::minimum_degree_order(A);
    auto amd = numina::approximate_minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value() && amd.has_value());
    if (!(natural && md && amd)) return;
    auto fill_md = numina::elimination_fill(A, *md);
    auto fill_amd = numina::elimination_fill(A, *amd);
    CHECK(fill_md.has_value() && fill_amd.has_value());
    if (!(fill_md && fill_amd)) return;
    CHECK(*fill_amd < *natural);
    // Measured: AMD 3293 against exact minimum degree 3329 on this grid. The bound
    // is loose on purpose: the approximation may differ, but not by much.
    CHECK(*fill_amd <= *fill_md * 3 / 2);
}

void test_amd_handles_false_twins() {
    // Path of 6 base nodes, each duplicated: the copies are not adjacent to their
    // twin but have the same neighbours, so AMD merges them into supervariables.
    const std::size_t m = 6;
    std::vector<std::size_t> owner;
    for (std::size_t i = 0; i < m; ++i) {
        owner.push_back(i);
        owner.push_back(i);
    }
    const std::size_t n = owner.size();
    std::vector<Tr> t;
    for (std::size_t x = 0; x < n; ++x) {
        t.push_back({x, x, 2.0});
        for (std::size_t y = 0; y < n; ++y) {
            const std::size_t a = owner[x], b = owner[y];
            if (a + 1 == b || b + 1 == a) t.push_back({x, y, -1.0});
        }
    }
    const Csr A = Csr::from_triplets(n, n, t).value();
    auto p = numina::approximate_minimum_degree_order(A);
    CHECK(p.has_value() && numina::ordering::is_permutation(*p, n));
    if (!p) return;
    numina::Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto fill_amd = numina::elimination_fill(A, *p);
    auto fill_nat = numina::elimination_fill(A, id);
    CHECK(fill_amd.has_value() && fill_nat.has_value());
    if (fill_amd && fill_nat) CHECK(*fill_amd <= *fill_nat);
}

int main() {
    test_amd_handles_false_twins();
    test_amd_is_a_permutation();
    test_amd_path_and_arrow_have_no_fill();
    test_amd_merges_indistinguishable_nodes();
    test_amd_fill_close_to_minimum_degree_on_grid();
    test_permutation_validity();
    test_rcm_recovers_band_of_scrambled_path();
    test_rcm_handles_disconnected_graph();
    test_minimum_degree_eliminates_hub_late();
    test_minimum_degree_removes_arrow_fill();
    test_minimum_degree_beats_natural_on_grid();
    test_fill_of_tridiagonal_is_none();
    test_permute_symmetric_moves_entries();
    test_errors_and_empty_input();

    std::printf("%d/%d ordering checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
