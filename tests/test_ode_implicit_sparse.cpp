/**
 * @file test_ode_implicit_sparse.cpp
 * @brief Tests of the sparse SDIRK driver (numina/ode/implicit_sparse.hpp) with UMFPACK.
 *
 * Groups:
 *  1. Heat equation on a grid with Dirichlet boundaries: a smooth mode and a
 *     high mode that is stiff. The exact solution is known mode by mode, because
 *     the grid sines are eigenvectors of the discrete Laplacian.
 *  2. Dense and sparse drivers on the same problem, same Jacobian: the sparse
 *     colored Jacobian gives the same entries, so the trajectories must agree.
 *  3. Two-dimensional reaction-diffusion problem, where the coloring needs more
 *     than three colors: agreement with the dense driver and fewer evaluations.
 *  4. Error paths: non-square pattern, pattern size, invalid tableau.
 */
#include <cmath>
#include <cstdio>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "numina/ode/implicit.hpp"
#include "numina/ode/implicit_sparse.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

using Pat = numina::linalg::UmfpackMatrix;

// Square pattern from a list of (row, col) positions; values are ignored.
Pat pattern_from(std::size_t rows, std::size_t cols,
                 const std::vector<std::pair<std::size_t, std::size_t>>& pos) {
    std::vector<numina::matrix::Triplet<double>> tr;
    for (auto [i, j] : pos) {
        tr.push_back({i, j, 1.0});
    }
    auto made = Pat::from_triplets(rows, cols, tr);
    return std::move(*made);
}

// Tridiagonal pattern of the 1D Laplacian on n interior points.
Pat tridiagonal_pattern(std::size_t n) {
    std::vector<std::pair<std::size_t, std::size_t>> pos;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = (i == 0 ? 0 : i - 1); j <= std::min(n - 1, i + 1); ++j) {
            pos.emplace_back(i, j);
        }
    }
    return pattern_from(n, n, pos);
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::abs(a[i] - b[i]));
    }
    return d;
}

// ---------------------------------------------------------------------------
// 1. Heat equation with two modes.

void test_heat_modes() {
    using namespace numina::ode;
    const std::size_t n = 200;
    const double h = 1.0 / static_cast<double>(n + 1);
    const double pi = std::numbers::pi;
    const std::size_t kl = 1, kh = 60;  // smooth mode and a stiff mode
    // Discrete Laplacian with Dirichlet ends: u_i' = (u_{i-1} - 2 u_i + u_{i+1}) / h^2.
    auto f = [&](double, std::span<const double> u, std::span<double> du) {
        for (std::size_t i = 0; i < n; ++i) {
            const double left = i == 0 ? 0.0 : u[i - 1];
            const double right = i + 1 == n ? 0.0 : u[i + 1];
            du[i] = (left - 2.0 * u[i] + right) / (h * h);
        }
    };
    auto grid_sine = [&](std::size_t k, std::size_t i) {
        return std::sin(static_cast<double>(k) * pi * static_cast<double>(i + 1) * h);
    };
    auto lambda = [&](std::size_t k) {
        const double s = std::sin(static_cast<double>(k) * pi * h / 2.0);
        return 4.0 * s * s / (h * h);
    };
    std::vector<double> y0(n);
    for (std::size_t i = 0; i < n; ++i) {
        y0[i] = grid_sine(kl, i) + 0.5 * grid_sine(kh, i);
    }
    const double tf = 1.0;
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-9;

    auto sp = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, tf, y0, tridiagonal_pattern(n), opt);
    check(sp.has_value(), "heat: sparse run succeeds");
    if (!sp) {
        return;
    }
    const auto yend = sp->state(sp->t.size() - 1);
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double exact = grid_sine(kl, i) * std::exp(-lambda(kl) * tf) +
                             0.5 * grid_sine(kh, i) * std::exp(-lambda(kh) * tf);
        err = std::max(err, std::abs(yend[i] - exact));
    }
    std::printf("heat (sparse, n=%zu): accepted=%zu rejected=%zu jacobians=%zu evaluations=%zu error=%.3e\n", n,
                sp->stats.accepted, sp->stats.rejected, sp->stats.jacobians, sp->stats.evaluations, err);
    check(err < 1e-4, "heat: error against the exact modal solution below 1e-4");
    check(sp->t.back() == tf, "heat: last time is tf exactly");
}

// ---------------------------------------------------------------------------
// 2. Dense and sparse agree on the same problem.

void test_dense_sparse_agree() {
    using namespace numina::ode;
    const std::size_t n = 120;
    // Nonlinear banded problem: u_i' = (u_{i-1} - 2u_i + u_{i+1})/h^2 - u_i^3 + cos(t).
    auto f = [&](double t, std::span<const double> u, std::span<double> du) {
        for (std::size_t i = 0; i < n; ++i) {
            const double left = i == 0 ? 0.0 : u[i - 1];
            const double right = i + 1 == n ? 0.0 : u[i + 1];
            du[i] = 100.0 * (left - 2.0 * u[i] + right) - u[i] * u[i] * u[i] + std::cos(t);
        }
    };
    std::vector<double> y0(n);
    for (std::size_t i = 0; i < n; ++i) {
        y0[i] = std::sin(3.0 * static_cast<double>(i));
    }
    Options opt;
    opt.rtol = 1e-6;
    opt.atol = 1e-9;

    auto dense = integrate_implicit(f, 0.0, 2.0, y0, opt);
    auto sparse = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, 2.0, y0, tridiagonal_pattern(n), opt);
    check(dense.has_value() && sparse.has_value(), "agree: both runs succeed");
    if (dense && sparse) {
        const auto yd = dense->state(dense->t.size() - 1);
        const auto ys = sparse->state(sparse->t.size() - 1);
        const double d = max_abs_diff(std::vector<double>(yd.begin(), yd.end()),
                                      std::vector<double>(ys.begin(), ys.end()));
        std::printf("agree (n=%zu): dense evaluations=%zu, sparse evaluations=%zu, max |diff|=%.3e\n", n,
                    dense->stats.evaluations, sparse->stats.evaluations, d);
        check(d < 1e-8, "agree: sparse and dense trajectories match");
        // Newton evaluations at every step are the same in both drivers; the saving is in the
        // Jacobian rebuilds, which cost 3 colors against n = 120 components here.
        check(sparse->stats.evaluations * 2 < dense->stats.evaluations,
              "agree: colored Jacobian needs fewer evaluations than the dense one");
    }
}

// ---------------------------------------------------------------------------
// 3. Two-dimensional grid: five-point pattern, more colors.

void test_grid_2d() {
    using namespace numina::ode;
    const std::size_t m = 12;  // m x m interior grid
    const std::size_t n = m * m;
    auto id = [&](std::size_t r, std::size_t c) { return r * m + c; };
    std::vector<std::pair<std::size_t, std::size_t>> pos;
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t c = 0; c < m; ++c) {
            pos.emplace_back(id(r, c), id(r, c));
            if (r > 0) pos.emplace_back(id(r, c), id(r - 1, c));
            if (r + 1 < m) pos.emplace_back(id(r, c), id(r + 1, c));
            if (c > 0) pos.emplace_back(id(r, c), id(r, c - 1));
            if (c + 1 < m) pos.emplace_back(id(r, c), id(r, c + 1));
        }
    }
    const Pat pattern = pattern_from(n, n, pos);
    const double h2 = 1.0 / static_cast<double>((m + 1) * (m + 1));
    auto f = [&](double, std::span<const double> u, std::span<double> du) {
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t c = 0; c < m; ++c) {
                double nb = 0.0;
                if (r > 0) nb += u[id(r - 1, c)];
                if (r + 1 < m) nb += u[id(r + 1, c)];
                if (c > 0) nb += u[id(r, c - 1)];
                if (c + 1 < m) nb += u[id(r, c + 1)];
                du[id(r, c)] = (nb - 4.0 * u[id(r, c)]) / h2 - u[id(r, c)] * u[id(r, c)] * u[id(r, c)];
            }
        }
    };
    std::vector<double> y0(n);
    for (std::size_t i = 0; i < n; ++i) {
        y0[i] = 0.5 + 0.3 * std::sin(0.7 * static_cast<double>(i));
    }
    Options opt;
    opt.rtol = 1e-5;
    opt.atol = 1e-8;
    auto dense = integrate_implicit(f, 0.0, 0.5, y0, opt);
    auto sparse = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, 0.5, y0, pattern, opt);
    check(dense.has_value() && sparse.has_value(), "grid2d: both runs succeed");
    if (dense && sparse) {
        const auto yd = dense->state(dense->t.size() - 1);
        const auto ys = sparse->state(sparse->t.size() - 1);
        const double d = max_abs_diff(std::vector<double>(yd.begin(), yd.end()),
                                      std::vector<double>(ys.begin(), ys.end()));
        std::printf("grid2d (n=%zu): dense evaluations=%zu, sparse evaluations=%zu, max |diff|=%.3e\n", n,
                    dense->stats.evaluations, sparse->stats.evaluations, d);
        check(d < 1e-8, "grid2d: sparse and dense trajectories match");
        check(sparse->stats.evaluations < dense->stats.evaluations,
              "grid2d: colored Jacobian is cheaper than the dense one");
    }
}

// ---------------------------------------------------------------------------
// 4. Error paths.

void test_errors() {
    using namespace numina::ode;
    auto f = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    const double y0[1] = {1.0};

    const Pat square = tridiagonal_pattern(1);
    auto wrong_size = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, 1.0, std::span<const double>(y0, 1),
                                                tridiagonal_pattern(2));
    check(!wrong_size && wrong_size.error() == numina::Error::dimension_mismatch,
          "error: pattern size differs from y0");

    const Pat rect = pattern_from(3, 4, {{0, 0}, {1, 1}, {2, 2}});
    const double y3[3] = {1.0, 1.0, 1.0};
    auto non_square = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, 1.0, std::span<const double>(y3, 3), rect);
    check(!non_square && non_square.error() == numina::Error::invalid_structure,
          "error: non-square pattern is rejected");

    auto explicit_tab = integrate_implicit_sparse(rk4, f, 0.0, 1.0, std::span<const double>(y0, 1), square);
    check(!explicit_tab && explicit_tab.error() == numina::Error::invalid_option,
          "error: explicit tableau is rejected by the sparse driver");

    auto ok = integrate_implicit_sparse(alexander_sdirk2, f, 0.0, 1.0, std::span<const double>(y0, 1), square);
    check(ok.has_value(), "error: scalar case with a one-entry pattern runs");
}

}  // namespace

int main() {
    test_heat_modes();
    test_dense_sparse_agree();
    test_grid_2d();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
