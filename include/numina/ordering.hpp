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
 * Quality measures used in this module:
 *   - bandwidth  \f$\beta(A)=\max_{a_{ij}\neq 0}|i-j|\f$, the largest distance of a
 *     nonzero from the diagonal; RCM aims at a small \f$\beta\f$;
 *   - profile    \f$\sum_i \bigl(i-\min\{j:\,a_{ij}\neq 0\}\bigr)\f$ over rows with a
 *     nonzero left of the diagonal, the storage of a skyline (envelope) factor;
 *   - fill-in    the new nonzeros of the Cholesky or QR factor, see elimination_fill()
 *     and column_fill().
 *
 * A Permutation perm is read as "position k holds original index perm[k]"
 * (new -> old). permute_symmetric() returns \f$P A P^{\mathsf T}\f$ in that
 * convention, where \f$P\f$ has entries \f$P_{k,\,\mathrm{perm}[k]}=1\f$.
 *
 * UMFPACK and CHOLMOD already reorder internally, so these are needed only for
 * explicit control of the ordering or for other consumers of the matrix.
 */
#ifndef NUMINA_ORDERING_HPP
#define NUMINA_ORDERING_HPP

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"

namespace numina::matrix {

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

/**
 * @brief Approximate minimum degree on the quotient graph (Amestoy, Davis, Duff, 1996).
 *
 * The elimination graph is kept as variables and elements. A[i] holds the
 * variable neighbours of i, E[i] the elements adjacent to i, and L[e] the
 * variables of element e. A pivot becomes an element: its adjacent elements are
 * absorbed into it, and the edges it covers are dropped. Variables with the same
 * adjacency are merged into one supervariable. A variable whose only neighbour
 * is the pivot is eliminated at once (mass elimination). Degrees are the AMD
 * upper bounds, not exact values; the output is a valid permutation whatever the
 * degrees are.
 *
 * Degree update. Let \f$L_p\f$ be the variables of the new element \f$p\f$,
 * \f$w_i\f$ the weight of supervariable \f$i\f$, \f$\bar d_i\f$ its old degree,
 * \f$n_{\text{rem}}\f$ the weight of the live variables, and \f$\mathcal{E}_i\f$
 * the elements adjacent to \f$i\f$. The approximate external degree of each
 * variable \f$i\in L_p\f$ is the minimum of three bounds:
 * \f[
 *   d_i = \min\Bigl\{\, \bar d_i + |L_p|_w - w_i,\;\;
 *        |A_i|_w + |L_p|_w - w_i + \sum_{e\in\mathcal{E}_i\setminus\{p\}} |L_e\setminus L_p|_w,\;\;
 *        n_{\text{rem}} - w_i \,\Bigr\},
 * \f]
 * where \f$|X|_w=\sum_{v\in X}w_v\f$ and \f$A_i\f$ are the variable edges of \f$i\f$
 * that are still live. The three terms are the old degree plus the new
 * element; the external degree built from the variable and element neighbours
 * of \f$i\f$, where the overlaps \f$|L_e\setminus L_p|_w\f$ are counted once per
 * element; and the trivial bound on the number of remaining nodes. Since each term is an upper bound,
 * \f$d_i\f$ is an upper bound on the true external degree, which is why the
 * ordering approximates AMD.
 *
 * Not included: aggressive absorption of elements covered by others, and the
 * special handling of dense rows, which SuiteSparse AMD has.
 *
 * @param n        Number of variables.
 * @param A        Variable adjacency lists of the variables (may be empty lists).
 * @param elements Initial elements: elements[r] lists the variables of element r,
 *                 sorted. For a graph, pass none; for COLAMD, one per row.
 * @return The elimination order, in the convention of Permutation.
 */
inline Permutation quotient_minimum_degree(std::size_t n, std::vector<std::vector<std::size_t>> A,
                                           const std::vector<std::vector<std::size_t>>& elements) {
    enum : std::uint8_t { kVariable, kElement, kDone };
    // Ids: a variable keeps its id; the element created by pivot p has id p; the
    // initial element r has id n + r.
    const std::size_t total = n + elements.size();
    Permutation order;
    order.reserve(n);

    std::vector<std::vector<std::size_t>> E(total);
    std::vector<std::vector<std::size_t>> L(total);
    std::vector<std::vector<std::size_t>> members(n);  // indistinguishable variables merged into i
    std::vector<std::size_t> weight(n, 1);             // number of original nodes of supervariable i
    std::vector<std::size_t> degree(n, 0);
    std::vector<std::size_t> mark(total, 0);           // stamp: v is in the current Lp
    std::vector<std::size_t> wseen(total, 0);          // stamp: welem[e] is valid for this pivot
    std::vector<std::size_t> welem(total, 0);          // weighted |L_e \ Lp|
    std::vector<std::uint8_t> state(total, kVariable);
    for (std::size_t r = 0; r < elements.size(); ++r) {
        L[n + r] = elements[r];
        state[n + r] = kElement;
        for (std::size_t v : elements[r]) {
            E[v].push_back(n + r);
        }
    }
    std::set<std::pair<std::size_t, std::size_t>> queue;  // (approximate degree, variable)
    for (std::size_t v = 0; v < n; ++v) {
        std::size_t d = A[v].size();
        for (std::size_t e : E[v]) {
            d += L[e].size() - 1;  // every element of v contains v, so this is >= 0
        }
        degree[v] = std::min(d, n - 1);
        queue.insert({degree[v], v});
    }
    std::size_t remaining = n;  // total weight of the live variables
    std::size_t stamp = 0;

    while (!queue.empty()) {
        const std::size_t p = queue.begin()->second;
        queue.erase(queue.begin());
        ++stamp;

        // Lp: live variables adjacent to p, directly or through an element of p.
        std::vector<std::size_t> lp;
        auto add = [&](std::size_t v) {
            if (v != p && state[v] == kVariable && mark[v] != stamp) {
                mark[v] = stamp;
                lp.push_back(v);
            }
        };
        for (std::size_t v : A[p]) {
            add(v);
        }
        for (std::size_t e : E[p]) {
            for (std::size_t v : L[e]) {
                add(v);
            }
        }

        // p becomes an element and absorbs the elements it was adjacent to.
        for (std::size_t e : E[p]) {
            state[e] = kDone;
            L[e].clear();
        }
        E[p].clear();
        A[p].clear();
        state[p] = kElement;
        remaining -= weight[p];
        order.push_back(p);
        order.insert(order.end(), members[p].begin(), members[p].end());
        members[p].clear();

        for (std::size_t i : lp) {
            queue.erase({degree[i], i});
        }

        // Drop the variable edges that element p now covers, drop the absorbed
        // elements, and record p as an element of each variable of Lp.
        for (std::size_t i : lp) {
            std::erase_if(A[i], [&](std::size_t v) {
                return v == p || state[v] != kVariable || mark[v] == stamp;
            });
            std::erase_if(E[i], [&](std::size_t e) { return state[e] != kElement; });
            E[i].push_back(p);
        }

        // Mass elimination: a variable whose only neighbour is p has no fill left.
        std::vector<std::size_t> keep;
        for (std::size_t i : lp) {
            if (A[i].empty() && E[i].size() == 1) {
                state[i] = kDone;
                remaining -= weight[i];
                order.push_back(i);
                order.insert(order.end(), members[i].begin(), members[i].end());
                members[i].clear();
                E[i].clear();
            } else {
                keep.push_back(i);
            }
        }

        // Supervariables: variables with identical adjacency are indistinguishable.
        for (std::size_t i : keep) {
            std::sort(A[i].begin(), A[i].end());
            std::sort(E[i].begin(), E[i].end());
        }
        std::vector<std::pair<std::size_t, std::size_t>> hashed;  // (hash, variable)
        for (std::size_t i : keep) {
            std::size_t h = 1469598103934665603ULL;
            for (std::size_t v : A[i]) h = (h ^ (v + 1)) * 1099511628211ULL;
            h = (h ^ 0x9e3779b97f4a7c15ULL) * 1099511628211ULL;
            for (std::size_t e : E[i]) h = (h ^ (e + 1)) * 1099511628211ULL;
            hashed.push_back({h, i});
        }
        std::sort(hashed.begin(), hashed.end());
        for (std::size_t a = 0; a < hashed.size(); ++a) {
            const std::size_t i = hashed[a].second;
            if (state[i] != kVariable) {
                continue;
            }
            for (std::size_t b = a + 1; b < hashed.size() && hashed[b].first == hashed[a].first; ++b) {
                const std::size_t j = hashed[b].second;
                if (state[j] != kVariable || A[i] != A[j] || E[i] != E[j]) {
                    continue;
                }
                // Merge j into i: same neighbours, so only the bookkeeping changes.
                weight[i] += weight[j];
                members[i].push_back(j);
                members[i].insert(members[i].end(), members[j].begin(), members[j].end());
                members[j].clear();
                state[j] = kDone;
                for (std::size_t k : A[j]) {
                    if (state[k] == kVariable) {
                        std::erase(A[k], j);
                    }
                }
                for (std::size_t e : E[j]) {
                    std::erase(L[e], j);
                }
                A[j].clear();
                E[j].clear();
            }
        }

        std::vector<std::size_t> live;
        for (std::size_t i : keep) {
            if (state[i] == kVariable) {
                live.push_back(i);
            }
        }
        std::size_t wlp = 0;
        for (std::size_t i : live) {
            wlp += weight[i];
        }

        // welem[e] = weighted |L_e \ Lp| for every other element e touching Lp.
        for (std::size_t i : live) {
            for (std::size_t e : E[i]) {
                if (e != p && wseen[e] != stamp) {
                    wseen[e] = stamp;
                    welem[e] = 0;
                    for (std::size_t v : L[e]) {
                        welem[e] += weight[v];
                    }
                }
            }
        }
        for (std::size_t i : live) {
            for (std::size_t e : E[i]) {
                if (e != p) {
                    welem[e] -= weight[i];
                }
            }
        }

        L[p] = live;

        // AMD degree bounds for the variables of Lp.
        for (std::size_t i : live) {
            std::size_t ext = 0;
            for (std::size_t v : A[i]) {
                ext += weight[v];
            }
            std::size_t elem = 0;
            for (std::size_t e : E[i]) {
                if (e != p) {
                    elem += welem[e];
                }
            }
            const std::size_t others = wlp - weight[i];
            const std::size_t d = std::min({degree[i] + others, ext + others + elem,
                                            remaining - weight[i]});
            degree[i] = d;
            queue.insert({d, i});
        }
    }
    return order;
}

/// Approximate minimum degree on a symmetric graph (no initial elements).
inline Permutation approximate_minimum_degree(const std::vector<std::vector<std::size_t>>& graph) {
    return quotient_minimum_degree(graph.size(), graph, {});
}

/// Off-diagonal nonzeros of the factor for a symmetric graph eliminated in order perm.
/// perm must be a permutation of the nodes of graph (checked by the callers).
inline std::size_t fill_of_order(const std::vector<std::vector<std::size_t>>& graph,
                                 const Permutation& perm) {
    const std::size_t n = graph.size();
    std::vector<std::set<std::size_t>> g(n);
    for (std::size_t v = 0; v < n; ++v) {
        g[v].insert(graph[v].begin(), graph[v].end());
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
 * @brief Column intersection graph: columns i and j are adjacent when they share a row.
 *
 * Rows longer than \p max_row_len are skipped, which is the dense-row rule of
 * colamd_order(). With the default, every row is used.
 *
 * @return Sorted adjacency lists over the columns, without self loops.
 */
template <typename T, typename I, Major M>
std::vector<std::vector<std::size_t>>
column_graph(const CompressedMatrix<T, I, M>& A,
             std::size_t max_row_len = std::numeric_limits<std::size_t>::max()) {
    const auto v = A.view();
    const std::size_t md = (M == Major::row) ? v.rows : v.cols;
    // cols_of_row[r]: the columns that have an entry in row r.
    std::vector<std::vector<std::size_t>> cols_of_row(v.rows);
    for (std::size_t major = 0; major < md; ++major) {
        for (auto k = v.major_ptr[major]; k < v.major_ptr[major + 1]; ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M == Major::row) ? major : minor;
            const std::size_t c = (M == Major::row) ? minor : major;
            cols_of_row[r].push_back(c);
        }
    }
    std::vector<std::vector<std::size_t>> adj(v.cols);
    for (const auto& cols : cols_of_row) {
        if (cols.size() > max_row_len) {
            continue;
        }
        for (std::size_t a : cols) {
            for (std::size_t b : cols) {
                if (a != b) {
                    adj[a].push_back(b);
                }
            }
        }
    }
    for (auto& list : adj) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    return adj;
}

/**
 * @brief Column lists of the rows of A, as COLAMD uses them.
 *
 * Each row becomes one initial element of the quotient graph. Rows with fewer
 * than two entries add no adjacency and are skipped; rows longer than
 * \p max_row_len are skipped as dense.
 *
 * @return Sorted, duplicate-free column lists, one per kept row.
 */
template <typename T, typename I, Major M>
std::vector<std::vector<std::size_t>>
row_lists(const CompressedMatrix<T, I, M>& A,
          std::size_t max_row_len = std::numeric_limits<std::size_t>::max()) {
    const auto v = A.view();
    const std::size_t md = (M == Major::row) ? v.rows : v.cols;
    std::vector<std::vector<std::size_t>> cols_of_row(v.rows);
    for (std::size_t major = 0; major < md; ++major) {
        for (auto k = v.major_ptr[major]; k < v.major_ptr[major + 1]; ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = (M == Major::row) ? major : minor;
            const std::size_t c = (M == Major::row) ? minor : major;
            cols_of_row[r].push_back(c);
        }
    }
    std::vector<std::vector<std::size_t>> kept;
    for (auto& cols : cols_of_row) {
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        if (cols.size() >= 2 && cols.size() <= max_row_len) {
            kept.push_back(std::move(cols));
        }
    }
    return kept;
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
 * @brief Approximate minimum degree ordering of a square matrix (AMD).
 *
 * Same contract as minimum_degree_order(), but with the quotient-graph
 * approximation that makes AMD fast on large graphs. The degrees are upper
 * bounds, so the order can differ from the exact minimum degree; it is not
 * guaranteed to produce less fill-in.
 *
 * @return The permutation, or dimension_mismatch if A is not square.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<Permutation, Error>
approximate_minimum_degree_order(const CompressedMatrix<T, I, M>& A) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    return ordering::approximate_minimum_degree(ordering::symmetric_graph(A));
}

/**
 * @brief Number of off-diagonal nonzeros of the Cholesky factor for a given order.
 *
 * @details Simulates the symbolic elimination of the symmetrized pattern of
 * \f$A\f$ in the order \p perm and returns
 * \f[
 *   \#\{(i,j):\; i>j,\; L_{ij}\neq 0\} ,
 * \f]
 * where \f$L\f$ is the Cholesky factor of \f$P A P^{\mathsf T}\f$. This count
 * includes the original nonzeros below the diagonal, not only the new ones.
 * The fill-in, that is the new nonzeros, is
 * \f[
 *   \mathrm{fill}(\pi) = \#\{(i,j):\, i>j,\; L_{ij}\neq 0\} - \#\{(i,j):\, i>j,\; a_{ij}\neq 0\},
 * \f]
 * with \f$a_{ij}\f$ the entries of the symmetrized pattern. Example: a
 * tridiagonal matrix of order \f$n\f$ eliminated in natural order gives
 * \f$n-1\f$, which is exactly its lower part, so its fill-in is zero.
 *
 * Use it to compare orderings. Nothing is factorized. The simulation costs
 * about \f$\sum_k d_k^2\f$, where \f$d_k\f$ is the degree of the \f$k\f$-th pivot in
 * the current elimination graph, so it is cheap when fill is low.
 *
 * @see minimum_degree_order(), approximate_minimum_degree_order(), column_fill()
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
    return ordering::fill_of_order(ordering::symmetric_graph(A), perm);
}

/**
 * @brief Fill-in bound for column reordering: the symbolic fill of AᵀA in column order.
 *
 * The Cholesky factor of AᵀA, with the columns in order \p colperm, bounds the
 * fill of the LU factors of A Q with partial pivoting, and of the R factor of
 * the QR factorization. It is the standard measure for column orderings. The
 * count is the number of off-diagonal nonzeros of that factor; the graph is the
 * full column intersection graph, not the reduced one used by colamd_order().
 *
 * @return The count, or invalid_structure if \p colperm is not a permutation of the columns.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<std::size_t, Error>
column_fill(const CompressedMatrix<T, I, M>& A, const Permutation& colperm) {
    if (!ordering::is_permutation(colperm, A.cols())) {
        return std::unexpected(Error::invalid_structure);
    }
    return ordering::fill_of_order(ordering::column_graph(A), colperm);
}

/**
 * @brief Column ordering for sparse LU and QR (COLAMD-style).
 *
 * Minimum degree on the bipartite column-row graph: the columns are the
 * variables, and each row is an initial element holding its columns. The
 * quotient-graph machinery of quotient_minimum_degree() then eliminates columns
 * in order of approximate degree, so AᵀA is never formed; its cliques are
 * represented by the row elements. Rows denser than max(16, 10·sqrt(cols)) are
 * left out, as in COLAMD, since a dense row alone makes AᵀA a clique. The result
 * is always a valid permutation, for rectangular matrices too.
 *
 * Not included: the aggressive absorption, the dense-column handling and the
 * data layout of SuiteSparse COLAMD. The degrees are upper bounds, so the order
 * is COLAMD-style rather than identical to COLAMD's.
 *
 * @return The column permutation (position k holds original column perm[k]).
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<Permutation, Error>
colamd_order(const CompressedMatrix<T, I, M>& A) {
    const auto dense = std::max<std::size_t>(
        16, static_cast<std::size_t>(10.0 * std::sqrt(static_cast<double>(A.cols()))));
    return ordering::quotient_minimum_degree(
        A.cols(), std::vector<std::vector<std::size_t>>(A.cols()), ordering::row_lists(A, dense));
}

/**
 * @brief Returns A Q: the columns reordered so that new column k is old column colperm[k].
 *
 * The result has the same direction as A and a new pattern. Values are carried
 * along.
 *
 * @return The permuted matrix, or invalid_structure if \p colperm is not a permutation of the columns.
 */
template <typename T, typename I, Major M>
[[nodiscard]] std::expected<CompressedMatrix<T, I, M>, Error>
permute_columns(const CompressedMatrix<T, I, M>& A, const Permutation& colperm) {
    if (!ordering::is_permutation(colperm, A.cols())) {
        return std::unexpected(Error::invalid_structure);
    }
    std::vector<std::size_t> inv(A.cols());
    for (std::size_t k = 0; k < colperm.size(); ++k) {
        inv[colperm[k]] = k;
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
            entries.push_back({r, inv[c], v.values[k]});
        }
    }
    return CompressedMatrix<T, I, M>::from_triplets(v.rows, v.cols, entries);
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

} // namespace numina::matrix

#endif // NUMINA_ORDERING_HPP
