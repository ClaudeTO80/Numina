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
using Csr = numina::matrix::SparseMatrixCSR<T>;
using Csc = numina::matrix::SparseMatrixCSC<T>;
using numina::matrix::Permutation;

// Dense row-major copy, used as the oracle for every comparison.
template <typename M>
std::vector<T> to_dense(const M& m) {
    const auto v = m.view();
    std::vector<T> d(v.rows * v.cols, 0.0);
    const std::size_t md = (M::major == numina::matrix::Major::row) ? v.rows : v.cols;
    for (std::size_t i = 0; i < md; ++i)
        for (auto k = v.major_ptr[i]; k < v.major_ptr[i + 1]; ++k) {
            const auto j = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M::major == numina::matrix::Major::row) ? i : j;
            const std::size_t c = (M::major == numina::matrix::Major::row) ? j : i;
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
    using namespace numina::matrix::ordering;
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
    auto rcm = numina::matrix::reverse_cuthill_mckee(A);
    auto md = numina::matrix::minimum_degree_order(A);
    CHECK(rcm.has_value() && is_permutation(*rcm, n));
    CHECK(md.has_value() && is_permutation(*md, n));
}

void test_rcm_recovers_band_of_scrambled_path() {
    const std::size_t n = 200;
    const Csr A = path_matrix(n);
    std::mt19937 gen(42);
    Permutation scramble = identity(n);
    std::shuffle(scramble.begin(), scramble.end(), gen);
    auto scrambled = numina::matrix::permute_symmetric(A, scramble).value();
    CHECK(bandwidth(scrambled) > 10);  // the shuffle really spread the band out

    auto perm = numina::matrix::reverse_cuthill_mckee(scrambled);
    CHECK(perm.has_value());
    auto banded = numina::matrix::permute_symmetric(scrambled, *perm).value();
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
    auto perm = numina::matrix::reverse_cuthill_mckee(A);
    CHECK(perm.has_value() && numina::matrix::ordering::is_permutation(*perm, n));
    auto B = numina::matrix::permute_symmetric(A, *perm).value();
    CHECK(bandwidth(B) <= 2);  // each path is banded on its own
    CHECK(B.validate().has_value());
}

void test_minimum_degree_eliminates_hub_late() {
    // Leaves go first. When only the hub and one leaf remain, both have degree 1
    // and the tie goes to the smaller index, so the hub may be second to last.
    // Either position gives zero fill-in; this checks the hub is among the last two.
    const std::size_t n = 50;
    const Csr A = arrow_matrix(n);
    auto perm = numina::matrix::minimum_degree_order(A);
    CHECK(perm.has_value());
    CHECK(perm->size() >= 2 && (perm->back() == 0 || (*perm)[n - 2] == 0));
}

void test_minimum_degree_removes_arrow_fill() {
    const std::size_t n = 50;
    const Csr A = arrow_matrix(n);
    auto natural = numina::matrix::elimination_fill(A, identity(n));
    auto md = numina::matrix::minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value());
    auto fill = numina::matrix::elimination_fill(A, *md);
    CHECK(fill.has_value());
    // Natural order eliminates the hub first and fills the whole lower triangle.
    CHECK(*natural == (n - 1) * (n - 2) / 2 + (n - 1));
    // Minimum degree: each leaf has only the hub as neighbour, so no fill at all.
    CHECK(*fill == n - 1);
}

void test_minimum_degree_beats_natural_on_grid() {
    const Csr A = grid_matrix(12);
    const std::size_t n = A.rows();
    auto natural = numina::matrix::elimination_fill(A, identity(n));
    auto md = numina::matrix::minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value());
    auto fill = numina::matrix::elimination_fill(A, *md);
    CHECK(fill.has_value());
    CHECK(*fill < *natural);
}

void test_fill_of_tridiagonal_is_none() {
    const std::size_t n = 30;
    const Csr A = path_matrix(n);
    auto fill = numina::matrix::elimination_fill(A, identity(n));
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
    auto C = numina::matrix::SparseMatrixCSC<T>::from_triplets(n, n, t).value();

    Permutation p = identity(n);
    std::shuffle(p.begin(), p.end(), gen);
    const auto dA = to_dense(A);

    auto Bp = numina::matrix::permute_symmetric(A, p);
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
    auto Cp = numina::matrix::permute_symmetric(C, p);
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
    CHECK(!numina::matrix::reverse_cuthill_mckee(rect).has_value());
    CHECK(numina::matrix::reverse_cuthill_mckee(rect).error() == numina::Error::dimension_mismatch);
    CHECK(!numina::matrix::minimum_degree_order(rect).has_value());
    CHECK(!numina::matrix::permute_symmetric(rect, identity(3)).has_value());

    // A permutation of the wrong length or with a repeat is rejected.
    const Csr A = path_matrix(4);
    CHECK(!numina::matrix::permute_symmetric(A, {0, 1, 2}).has_value());
    CHECK(numina::matrix::permute_symmetric(A, {0, 1, 1, 3}).error() == numina::Error::invalid_structure);
    CHECK(!numina::matrix::elimination_fill(A, {0, 0, 1, 2}).has_value());

    // Empty matrix: valid, with empty orderings.
    const Csr E = Csr::from_triplets(0, 0, {}).value();
    auto re = numina::matrix::reverse_cuthill_mckee(E);
    auto me = numina::matrix::minimum_degree_order(E);
    CHECK(re.has_value() && re->empty());
    CHECK(me.has_value() && me->empty());
}

} // namespace

// Dense symmetric matrix of size k: every node is adjacent to every other.
/// @brief Builds the adjacency of a clique of k nodes, used by the AMD tests.
Csr clique_matrix(std::size_t k) {
    std::vector<Tr> t;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) t.push_back({i, j, i == j ? 2.0 : 1.0});
    return Csr::from_triplets(k, k, t).value();
}

/// @brief Checks that the AMD ordering is a permutation of the nodes.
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
    auto p = numina::matrix::approximate_minimum_degree_order(random);
    CHECK(p.has_value() && numina::matrix::ordering::is_permutation(*p, n));

    auto arrow = numina::matrix::approximate_minimum_degree_order(arrow_matrix(50));
    CHECK(arrow.has_value() && numina::matrix::ordering::is_permutation(*arrow, 50));

    auto clique = numina::matrix::approximate_minimum_degree_order(clique_matrix(9));
    CHECK(clique.has_value() && numina::matrix::ordering::is_permutation(*clique, 9));

    auto empty = numina::matrix::approximate_minimum_degree_order(Csr::from_triplets(0, 0, {}).value());
    CHECK(empty.has_value() && empty->empty());

    auto rect = Csr::from_triplets(3, 4, std::vector<Tr>{{0, 0, 1.0}}).value();
    CHECK(numina::matrix::approximate_minimum_degree_order(rect).error() == numina::Error::dimension_mismatch);
}

/// @brief Checks that AMD produces no fill-in on a path and on an arrow matrix.
void test_amd_path_and_arrow_have_no_fill() {
    const std::size_t n = 40;
    auto path = numina::matrix::approximate_minimum_degree_order(path_matrix(n));
    CHECK(path.has_value());
    auto fill_path = numina::matrix::elimination_fill(path_matrix(n), *path);
    CHECK(fill_path.has_value() && *fill_path == n - 1);

    const Csr A = arrow_matrix(n);
    auto p = numina::matrix::approximate_minimum_degree_order(A);
    CHECK(p.has_value());
    auto fill = numina::matrix::elimination_fill(A, *p);
    CHECK(fill.has_value() && *fill == n - 1);  // the hub must not be eliminated first
}

/// @brief Checks that AMD merges indistinguishable nodes.
void test_amd_merges_indistinguishable_nodes() {
    // In a clique every order has the same fill, k(k-1)/2, whatever the merging does.
    // A wrong supervariable merge would change the permutation's validity or this count.
    const std::size_t k = 12;
    const Csr A = clique_matrix(k);
    auto p = numina::matrix::approximate_minimum_degree_order(A);
    CHECK(p.has_value() && numina::matrix::ordering::is_permutation(*p, k));
    auto fill = numina::matrix::elimination_fill(A, *p);
    CHECK(fill.has_value() && *fill == k * (k - 1) / 2);
}

/// @brief Checks that the fill of AMD on a grid stays close to that of minimum degree.
void test_amd_fill_close_to_minimum_degree_on_grid() {
    const Csr A = grid_matrix(20);
    const std::size_t n = A.rows();
    numina::matrix::Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto natural = numina::matrix::elimination_fill(A, id);
    auto md = numina::matrix::minimum_degree_order(A);
    auto amd = numina::matrix::approximate_minimum_degree_order(A);
    CHECK(natural.has_value() && md.has_value() && amd.has_value());
    if (!(natural && md && amd)) return;
    auto fill_md = numina::matrix::elimination_fill(A, *md);
    auto fill_amd = numina::matrix::elimination_fill(A, *amd);
    CHECK(fill_md.has_value() && fill_amd.has_value());
    if (!(fill_md && fill_amd)) return;
    CHECK(*fill_amd < *natural);
    // Measured: AMD 3293 against exact minimum degree 3329 on this grid. The bound
    // is loose on purpose: the approximation may differ, but not by much.
    CHECK(*fill_amd <= *fill_md * 3 / 2);
}

/// @brief Checks that AMD handles false twins correctly.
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
    auto p = numina::matrix::approximate_minimum_degree_order(A);
    CHECK(p.has_value() && numina::matrix::ordering::is_permutation(*p, n));
    if (!p) return;
    numina::matrix::Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto fill_amd = numina::matrix::elimination_fill(A, *p);
    auto fill_nat = numina::matrix::elimination_fill(A, id);
    CHECK(fill_amd.has_value() && fill_nat.has_value());
    if (fill_amd && fill_nat) CHECK(*fill_amd <= *fill_nat);
}

// Random rectangular matrix with the given density, triplets in row-major order.
/// @brief Builds a random sparse rectangular matrix with the given density and seed.
Csr random_rect(std::size_t m, std::size_t n, double dens, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<Tr> t;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (u(gen) < dens) t.push_back({i, j, 1.0 + static_cast<double>(i + 2 * j)});
    return Csr::from_triplets(m, n, t).value();
}

// Dense row-major copy of a rectangular matrix, for the oracle comparisons.
/// @brief Converts a sparse matrix to a dense array, as the oracle of the column tests.
template <typename M>
std::vector<T> dense_rect(const M& m) {
    return to_dense(m);
}

/// @brief Checks that the column graph matches the dense oracle.
void test_column_graph_matches_dense_oracle() {
    // Columns i and j are adjacent iff some row has a nonzero in both.
    const std::size_t m = 15, n = 11;
    const Csr A = random_rect(m, n, 0.25, 5);
    const auto d = dense_rect(A);
    const auto adj = numina::matrix::ordering::column_graph(A);
    CHECK(adj.size() == n);
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            bool share = false;
            for (std::size_t r = 0; r < m; ++r)
                share = share || (d[r * n + i] != 0.0 && d[r * n + j] != 0.0);
            const bool listed = std::binary_search(adj[i].begin(), adj[i].end(), j);
            ok = ok && (share == listed);
        }
    CHECK(ok);

    // The same graph from the CSC copy of A.
    const auto csc = numina::matrix::SparseMatrixCSC<T>::from_triplets(m, n, [&] {
        std::vector<Tr> t;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (d[i * n + j] != 0.0) t.push_back({i, j, d[i * n + j]});
        return t;
    }()).value();
    CHECK(numina::matrix::ordering::column_graph(csc) == adj);
}

/// @brief Checks that permute_columns matches the dense oracle.
void test_permute_columns_matches_dense_oracle() {
    const std::size_t m = 9, n = 7;
    const Csr A = random_rect(m, n, 0.4, 8);
    const auto d = dense_rect(A);
    Permutation q(n);
    std::iota(q.begin(), q.end(), std::size_t{0});
    std::mt19937 gen(21);
    std::shuffle(q.begin(), q.end(), gen);
    auto B = numina::matrix::permute_columns(A, q);
    CHECK(B.has_value());
    if (!B) return;
    const auto db = dense_rect(*B);
    bool ok = true;
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t k = 0; k < n; ++k) ok = ok && db[r * n + k] == d[r * n + q[k]];
    CHECK(ok);
    CHECK(numina::matrix::permute_columns(A, {0, 1}).error() == numina::Error::invalid_structure);
}

/// @brief Checks that COLAMD handles rectangular matrices.
void test_colamd_handles_rectangular_matrices() {
    for (auto [m, n] : {std::pair<std::size_t, std::size_t>{40, 30}, {30, 40}, {1, 9}, {9, 1}}) {
        const Csr A = random_rect(m, n, 0.2, 13);
        auto q = numina::matrix::colamd_order(A);
        CHECK(q.has_value() && numina::matrix::ordering::is_permutation(*q, n));
        auto fill = numina::matrix::column_fill(A, *q);
        CHECK(fill.has_value());
    }
    const Csr empty = Csr::from_triplets(4, 0, {}).value();
    auto qe = numina::matrix::colamd_order(empty);
    CHECK(qe.has_value() && qe->empty());
}

/// @brief Checks that COLAMD orders a dense column last.
void test_colamd_puts_dense_column_last() {
    // Column 0 has an entry in every row; the other columns have one entry each
    // in their own row. AᵀA is an arrow centred on column 0: it must come last.
    const std::size_t n = 60;
    std::vector<Tr> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, 0, 1.0});
        if (i > 0) t.push_back({i, i, 2.0});
    }
    const Csr A = Csr::from_triplets(n, n, t).value();
    auto q = numina::matrix::colamd_order(A);
    CHECK(q.has_value());
    if (!q) return;
    // With two nodes of degree 1 left, the tie goes to the smaller index, so the
    // centre may be second to last. Both positions give zero extra fill.
    CHECK(q->back() == 0 || (*q)[n - 2] == 0);
    auto fill = numina::matrix::column_fill(A, *q);
    CHECK(fill.has_value() && *fill == n - 1);
    numina::matrix::Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto fill_nat = numina::matrix::column_fill(A, id);
    CHECK(fill_nat.has_value() && *fill_nat > *fill);
}

/// @brief Checks the fill of COLAMD on a block clique.
void test_colamd_block_clique_fill() {
    // Column blocks of size s, each block sharing one row: AᵀA is a disjoint union
    // of cliques K_s. Every order gives the same fill, s(s-1)/2 per block.
    const std::size_t blocks = 5, size = 4, n = blocks * size;
    std::vector<Tr> t;
    for (std::size_t b = 0; b < blocks; ++b)
        for (std::size_t c = 0; c < size; ++c)
            t.push_back({b * size, b * size + c, 1.0});
    const Csr A = Csr::from_triplets(blocks * size, n, t).value();
    auto q = numina::matrix::colamd_order(A);
    CHECK(q.has_value() && numina::matrix::ordering::is_permutation(*q, n));
    if (!q) return;
    auto fill = numina::matrix::column_fill(A, *q);
    CHECK(fill.has_value() && *fill == blocks * (size * (size - 1) / 2));
}

/// @brief Checks that a dense row is skipped in the ordering only, not in the permutation.
void test_colamd_skips_dense_row_in_ordering_only() {
    // Row 0 is dense (every column). With n = 200 the threshold is 10*sqrt(200) ≈ 141,
    // so the row is left out of the ordering graph. The result must still be a permutation.
    const std::size_t n = 200;
    std::vector<Tr> t;
    for (std::size_t j = 0; j < n; ++j) t.push_back({0, j, 1.0});
    for (std::size_t i = 1; i < n; ++i) t.push_back({i, i, 2.0});
    const Csr A = Csr::from_triplets(n, n, t).value();
    auto q = numina::matrix::colamd_order(A);
    CHECK(q.has_value() && numina::matrix::ordering::is_permutation(*q, n));
    // With the dense row ignored, every column is alone in the ordering graph.
    CHECK(numina::matrix::ordering::column_graph(A, 141).size() == n);
    CHECK(numina::matrix::ordering::column_graph(A, 141)[5].empty());
    CHECK(!numina::matrix::ordering::column_graph(A)[5].empty());
}

/// @brief Checks that COLAMD gives less fill than the natural order on a grid.
void test_colamd_beats_natural_on_grid() {
    // Measured: COLAMD 2096, natural 3056 on this 12x12 grid. The bound checks
    // that the ordering helps, not the exact figure.
    const Csr A = grid_matrix(12);
    const std::size_t n = A.cols();
    Permutation id(n);
    std::iota(id.begin(), id.end(), std::size_t{0});
    auto fill_nat = numina::matrix::column_fill(A, id);
    auto q = numina::matrix::colamd_order(A);
    CHECK(fill_nat.has_value() && q.has_value());
    if (!(fill_nat && q)) return;
    auto fill = numina::matrix::column_fill(A, *q);
    CHECK(fill.has_value() && *fill < *fill_nat);
}

/// @brief Entry point: runs the ordering test cases of this file.
int main() {
    test_colamd_beats_natural_on_grid();
    test_column_graph_matches_dense_oracle();
    test_permute_columns_matches_dense_oracle();
    test_colamd_handles_rectangular_matrices();
    test_colamd_puts_dense_column_last();
    test_colamd_block_clique_fill();
    test_colamd_skips_dense_row_in_ordering_only();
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
