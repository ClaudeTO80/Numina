/**
 * @file ordering.hpp
 * @brief Symmetric reordering of sparse matrices: reverse Cuthill-McKee and minimum degree.
 *
 * Both orderings work on the graph of the symmetrized pattern of a square
 * matrix (edges i-j for every stored entry (i,j) or (j,i), diagonal ignored),
 * so they apply to CSR and CSC alike and to nonsymmetric matrices.
 *
 *   - reverse_cuthill_mckee(): reduces the bandwidth and profile. Use it to
 *     make banded solvers and locality-sensitive kernels cheaper.
 *   - minimum_degree_order(): reduces fill-in of a Cholesky or LU factor by
 *     eliminating the most connected unknowns last. This is an exact minimum
 *     degree on the elimination graph, not the approximate minimum degree (AMD)
 *     of SuiteSparse: it is slower on large graphs, but it has no dependency.
 *
 * A Permutation perm is read as "position k holds original index perm[k]"
 * (new -> old). permute_symmetric() returns P A Pᵀ in that convention.
 *
 * UMFPACK and CHOLMOD already reorder internally, so these are needed only for
 * explicit control of the ordering or for other consumers of the matrix.
 */
#ifndef NUMINA_ORDERING_HPP
#define NUMINA_ORDERING_HPP

#include <algorithm>
#include <cstddef>
#include <expected>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina {

/// Position k holds the original index perm[k] (new -> old).
using Permutation = std::vector<std::size_t>;

namespace ordering {

/// True if perm is a bijection on [0, n).
[[nodiscard]] inline bool is_permutation(const Permutation& perm, std::size_t n) {
    if (perm.size() != n) {
        return false;
    }
    std::vector<bool> seen(n, false);
    for (std::size_t p : perm) {
        if (p >= n || seen[p]) {
            return false;
        }
        seen[p] = true;
    }
    return true;
}

/// Adjacency lists of the symmetrized pattern of a square matrix, diagonal excluded.
template <typename T, typename I, Major M>
std::vector<std::vector<std::size_t>> symmetric_graph(const CompressedMatrix<T, I, M>& A) {
    const auto v = A.view();
    const std::size_t n = v.rows;
    const std::size_t md = (M == Major::row) ? v.rows : v.cols;
    std::vector<std::vector<std::size_t>> adj(n);
    for (std::size_t major = 0; major < md; ++major) {
        for (auto k = v.major_ptr[major]; k < v.major_ptr[major + 1]; ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M == Major::row) ? major : minor;
            const std::size_t c = (M == Major::row) ? minor : major;
            if (r != c) {
                adj[r].push_back(c);
                adj[c].push_back(r);
            }
        }
    }
    for (auto& list : adj) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    return adj;
}

/// BFS from s inside its component. Returns the node of the last level with the
/// smallest degree, and the eccentricity of s (the depth of that level).
inline std::pair<std::size_t, std::size_t>
last_level_min_degree(const std::vector<std::vector<std::size_t>>& adj, std::size_t s) {
    constexpr auto unseen = static_cast<std::size_t>(-1);
    std::vector<std::size_t> dist(adj.size(), unseen);
    std::vector<std::size_t> queue{s};
    dist[s] = 0;
    std::size_t head = 0;
    while (head < queue.size()) {
        const std::size_t u = queue[head++];
        for (std::size_t w : adj[u]) {
            if (dist[w] == unseen) {
                dist[w] = dist[u] + 1;
                queue.push_back(w);
            }
        }
    }
    const std::size_t ecc = dist[queue.back()];
    std::size_t best = queue.back();
    for (std::size_t u : queue) {
        if (dist[u] == ecc && adj[u].size() < adj[best].size()) {
            best = u;
        }
    }
    return {best, ecc};
}

/// A pseudo-peripheral node of the component of start (George-Liu heuristic).
inline std::size_t pseudo_peripheral(const std::vector<std::vector<std::size_t>>& adj,
                                     std::size_t start) {
    auto [far, ecc] = last_level_min_degree(adj, start);
    while (true) {
        auto [next, e] = last_level_min_degree(adj, far);
        if (e <= ecc) {
            return far;
        }
        far = next;
        ecc = e;
    }
}

} // namespace ordering

/**
 * @brief Reverse Cuthill-McKee ordering of a square matrix.
 *
 * Breadth-first search from a pseudo-peripheral node of each component, visiting
 * neighbours in order of increasing degree; the result is reversed. Components
 * are processed one after the other, so the ordering is valid for disconnected
 * matrices too.
 *
 * @return The permutation, or dimension_mismatch if A is not square.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<Permutation, Error>
reverse_cuthill_mckee(const CompressedMatrix<T, I, M>& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const auto adj = ordering::symmetric_graph(A);
    const std::size_t n = adj.size();

    std::vector<std::size_t> by_degree(n);
    std::iota(by_degree.begin(), by_degree.end(), std::size_t{0});
    std::stable_sort(by_degree.begin(), by_degree.end(), [&](std::size_t a, std::size_t b) {
        return adj[a].size() < adj[b].size();
    });

    std::vector<bool> seen(n, false);
    Permutation order;
    order.reserve(n);
    for (std::size_t candidate : by_degree) {
        if (seen[candidate]) {
            continue;
        }
        const std::size_t root = ordering::pseudo_peripheral(adj, candidate);
        std::size_t head = order.size();
        order.push_back(root);
        seen[root] = true;
        while (head < order.size()) {
            const std::size_t u = order[head++];
            std::vector<std::size_t> next;
            for (std::size_t w : adj[u]) {
                if (!seen[w]) {
                    seen[w] = true;
                    next.push_back(w);
                }
            }
            std::stable_sort(next.begin(), next.end(), [&](std::size_t a, std::size_t b) {
                return adj[a].size() < adj[b].size();
            });
            order.insert(order.end(), next.begin(), next.end());
        }
    }
    std::reverse(order.begin(), order.end());
    return order;
}

/**
 * @brief Exact minimum degree ordering on the elimination graph.
 *
 * Repeatedly eliminates a node of smallest current degree (ties broken by the
 * smaller index) and joins its neighbours into a clique, as Cholesky
 * factorization would. Returns the elimination order.
 *
 * @return The permutation, or dimension_mismatch if A is not square.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<Permutation, Error>
minimum_degree_order(const CompressedMatrix<T, I, M>& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const auto adj = ordering::symmetric_graph(A);
    const std::size_t n = adj.size();
    std::vector<std::set<std::size_t>> g(n);
    for (std::size_t v = 0; v < n; ++v) {
        g[v].insert(adj[v].begin(), adj[v].end());
    }

    std::set<std::pair<std::size_t, std::size_t>> queue;  // (degree, node)
    for (std::size_t v = 0; v < n; ++v) {
        queue.insert({g[v].size(), v});
    }
    Permutation order;
    order.reserve(n);
    while (!queue.empty()) {
        const std::size_t v = queue.begin()->second;
        queue.erase(queue.begin());
        const std::vector<std::size_t> nbrs(g[v].begin(), g[v].end());
        order.push_back(v);

        for (std::size_t u : nbrs) {
            queue.erase({g[u].size(), u});
        }
        for (std::size_t u : nbrs) {
            g[u].erase(v);
        }
        for (std::size_t u : nbrs) {
            for (std::size_t w : nbrs) {
                if (u != w) {
                    g[u].insert(w);
                }
            }
        }
        for (std::size_t u : nbrs) {
            queue.insert({g[u].size(), u});
        }
        g[v].clear();
    }
    return order;
}

/**
 * @brief Number of off-diagonal nonzeros of the Cholesky factor for a given order.
 *
 * Simulates the elimination of the symmetrized pattern in the order given by
 * \p perm and counts the entries that fill in below the diagonal. Use it to
 * compare orderings; it does not factorize anything.
 *
 * @return The count, or dimension_mismatch / invalid_structure on bad input.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<std::size_t, Error>
elimination_fill(const CompressedMatrix<T, I, M>& A, const Permutation& perm) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (!ordering::is_permutation(perm, n)) {
        return std::unexpected(Error::invalid_structure);
    }
    const auto adj = ordering::symmetric_graph(A);
    std::vector<std::set<std::size_t>> g(n);
    for (std::size_t v = 0; v < n; ++v) {
        g[v].insert(adj[v].begin(), adj[v].end());
    }
    std::size_t fill = 0;
    for (std::size_t v : perm) {
        const std::vector<std::size_t> nbrs(g[v].begin(), g[v].end());
        fill += nbrs.size();
        for (std::size_t u : nbrs) {
            g[u].erase(v);
        }
        for (std::size_t u : nbrs) {
            for (std::size_t w : nbrs) {
                if (u != w) {
                    g[u].insert(w);
                }
            }
        }
        g[v].clear();
    }
    return fill;
}

/**
 * @brief Returns P A Pᵀ for a permutation, as a new matrix of the same direction.
 *
 * Entry (i, j) of A moves to (inv[i], inv[j]), where inv is the inverse of perm.
 * The values are carried along; the pattern of the result is new.
 *
 * @return The permuted matrix, dimension_mismatch if A is not square, or
 *         invalid_structure if perm is not a permutation of [0, n).
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<T, I, M>, Error>
permute_symmetric(const CompressedMatrix<T, I, M>& A, const Permutation& perm) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (!ordering::is_permutation(perm, n)) {
        return std::unexpected(Error::invalid_structure);
    }
    std::vector<std::size_t> inv(n);
    for (std::size_t k = 0; k < n; ++k) {
        inv[perm[k]] = k;
    }
    const auto v = A.view();
    const std::size_t md = (M == Major::row) ? v.rows : v.cols;
    std::vector<Triplet<T>> entries;
    entries.reserve(v.nnz);
    for (std::size_t major = 0; major < md; ++major) {
        for (auto k = v.major_ptr[major]; k < v.major_ptr[major + 1]; ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M == Major::row) ? major : minor;
            const std::size_t c = (M == Major::row) ? minor : major;
            entries.push_back({inv[r], inv[c], v.values[k]});
        }
    }
    return CompressedMatrix<T, I, M>::from_triplets(n, n, entries);
}

} // namespace numina

#endif // NUMINA_ORDERING_HPP
