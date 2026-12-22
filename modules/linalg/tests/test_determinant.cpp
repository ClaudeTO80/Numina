/**
 * @file test_determinant.cpp
 * @brief Tests of the backend-transparent det(): dense LU against sparse UMFPACK.
 *
 * Checks known values, singular matrices, overflow-free mantissa/exponent and
 * agreement of the two backends on random diagonally dominant matrices. With
 * the benchmark option (argument --bench) it also times both backends.
 * Needs LAPACKE, BLAS (CBLAS) and SuiteSparse (UMFPACK).
 */
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "numina/backend/determinant.hpp"

using namespace numina;
using namespace numina::linalg;
using Triplet = matrix::Triplet<double>;

static int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::fprintf(stderr, "%s:%d CHECK: %s\n", __FILE__, __LINE__, #c); } } while (0)

static matrix::DenseMatrix<double> to_dense(std::size_t n, const std::vector<Triplet>& t) {
    matrix::DenseMatrix<double> D;
    (void)D.resize(n, n);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i) D(i, j) = 0.0;
    for (const auto& e : t) D(e.row, e.col) += e.value;
    return D;
}

static DirectMatrix to_sparse(std::size_t n, const std::vector<Triplet>& t) {
    auto r = DirectMatrix::from_triplets(n, n, t);
    if (!r) { std::fprintf(stderr, "from_triplets failed\n"); std::exit(2); }
    return std::move(*r);
}

// Relative agreement of two determinants, compared as mantissa and exponent.
static bool same(const Determinant& a, const Determinant& b, double tol) {
    if (a.mantissa == 0.0 || b.mantissa == 0.0) return a.mantissa == b.mantissa;
    if (a.mantissa * b.mantissa < 0.0) return false;
    const double ra = std::log10(std::fabs(a.mantissa)) + a.exp10;
    const double rb = std::log10(std::fabs(b.mantissa)) + b.exp10;
    return std::fabs(ra - rb) <= tol;   // tolerance on log10 of the magnitude
}

static std::vector<Triplet> random_sparse(std::size_t n, double density, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_real_distribution<double> p(0.0, 1.0);
    std::vector<Triplet> t;
    for (std::size_t i = 0; i < n; ++i) {
        t.push_back({i, i, 4.0 + std::fabs(u(g))});          // diagonally dominant: nonsingular
        for (std::size_t j = 0; j < n; ++j)
            if (i != j && p(g) < density) t.push_back({i, j, u(g)});
    }
    return t;
}

template <class F>
static double best_ms(F f, int reps = 3) {
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::fmin(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    // Known values, both backends.
    {
        std::vector<Triplet> t2 = {{0,0,1},{0,1,2},{1,0,3},{1,1,4}};   // det = -2
        auto d = det(to_dense(2, t2)); auto s = det(to_sparse(2, t2));
        CHECK(d && s);
        CHECK(d && std::fabs(d->value() + 2.0) < 1e-12);
        CHECK(s && std::fabs(s->value() + 2.0) < 1e-12);
        CHECK(d && d->backend == DetBackend::dense_lu);
        CHECK(s && s->backend == DetBackend::sparse_umfpack);
    }
    // Singular: zero on both, not an error.
    {
        std::vector<Triplet> ts = {{0,0,1},{0,1,1},{1,0,2},{1,1,2}};   // rank 1
        auto d = det(to_dense(2, ts)); auto s = det(to_sparse(2, ts));
        CHECK(d && d->mantissa == 0.0);
        CHECK(s && s->mantissa == 0.0);
    }
    // Structurally singular sparse matrices: no stored entry, and an empty column.
    {
        auto none = to_sparse(2, std::vector<Triplet>{});
        auto empty_col = to_sparse(2, std::vector<Triplet>{{0, 0, 1.0}});
        auto s1 = det(none);
        auto s2 = det(empty_col);
        CHECK(s1 && s1->mantissa == 0.0);
        CHECK(s2 && s2->mantissa == 0.0);
    }
    // Overflow case: det = 1e200 * 1e200 = 1e400 is beyond double, mantissa/exp10 is not.
    {
        std::vector<Triplet> tb = {{0,0,1e200},{1,1,1e200}};
        auto d = det(to_dense(2, tb)); auto s = det(to_sparse(2, tb));
        CHECK(d && std::fabs(d->exp10 - 400.0) < 1e-9);
        CHECK(s && std::fabs(s->exp10 - 400.0) < 1e-9);
    }
    // Random agreement, dense vs sparse, several sizes and densities.
    for (std::size_t n : {10, 50, 150, 300}) {
        for (double dens : {0.01, 0.1, 0.5}) {
            auto t = random_sparse(n, dens, static_cast<unsigned>(n * 7 + dens * 1000));
            auto d = det(to_dense(n, t)); auto s = det(to_sparse(n, t));
            CHECK(d && s);
            if (d && s) {
                const bool ok = same(*d, *s, 1e-9);
                if (!ok) std::fprintf(stderr, "mismatch n=%zu dens=%g: dense %g*10^%g sparse %g*10^%g\n",
                                      n, dens, d->mantissa, d->exp10, s->mantissa, s->exp10);
                CHECK(ok);
            }
        }
    }
    // CHOLMOD path for SPD matrices: det_spd on the upper triangle against the dense LU.
    for (std::size_t n : {5, 40, 120}) {
        std::mt19937 g(static_cast<unsigned>(n) * 31u + 7u);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        // A = B' B + I is symmetric positive definite; B random dense.
        std::vector<double> B(n * n), A(n * n, 0.0);
        for (auto& x : B) x = u(g);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                double acc = (i == j) ? 1.0 : 0.0;
                for (std::size_t k = 0; k < n; ++k) acc += B[k + i * n] * B[k + j * n];
                A[i + j * n] = acc;
            }
        std::vector<Triplet> full, upper;
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) {
                full.push_back({i, j, A[i + j * n]});
                if (i <= j) upper.push_back({i, j, A[i + j * n]});
            }
        matrix::DenseMatrix<double> D;
        (void)D.resize(n, n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) D(i, j) = A[i + j * n];
        auto dd = det(D);
        auto ds = det_spd(to_sparse(n, upper));
        auto du = det(to_sparse(n, full));
        CHECK(dd && ds && du);
        if (dd && ds) {
            CHECK(ds->backend == DetBackend::sparse_cholmod);
            const bool ok = same(*dd, *ds, 1e-9);
            if (!ok) std::fprintf(stderr, "spd mismatch n=%zu: dense %g*10^%g cholmod %g*10^%g\n",
                                  n, dd->mantissa, dd->exp10, ds->mantissa, ds->exp10);
            CHECK(ok);
        }
        if (du && ds) CHECK(same(*du, *ds, 1e-9));
    }
    // Overflow-free accumulation on the CHOLMOD path: diag(1e100, 1e100) -> det 1e200.
    {
        auto ds = det_spd(to_sparse(2, std::vector<Triplet>{{0, 0, 1e100}, {1, 1, 1e100}}));
        CHECK(ds && std::fabs(ds->exp10 - 200.0) < 1e-9);
    }
    // Not positive definite: det_spd reports backend_failure, not 0.
    {
        auto ind = det_spd(to_sparse(2, std::vector<Triplet>{{0, 0, -1.0}, {1, 1, 2.0}}));
        CHECK(!ind && ind.error() == numina::Error::backend_failure);
        auto lower = det_spd(to_sparse(2, std::vector<Triplet>{{0, 0, 2.0}, {1, 0, 1.0}, {1, 1, 2.0}}));
        CHECK(!lower && lower.error() == numina::Error::invalid_structure);
    }

    std::printf("correctness: %d/%d checks passed\n", g_checks - g_fail, g_checks);

    // Benchmark: dense LU vs UMFPACK, same matrix, best of 3. Only with --bench (slow).
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!bench) {
        std::printf("%d failure(s)\n", g_fail);
        return g_fail != 0;
    }
    std::printf("\n%6s %8s %12s %12s %10s\n", "n", "density", "dense ms", "sparse ms", "nnz");
    for (std::size_t n : {200, 500, 1000, 2000}) {
        for (double dens : {0.005, 0.05}) {
            auto t = random_sparse(n, dens, 12345u + static_cast<unsigned>(n));
            auto Dm = to_dense(n, t);
            auto Sm = to_sparse(n, t);
            const double td = best_ms([&] { auto r = det(Dm); (void)r; });
            const double ts = best_ms([&] { auto r = det(Sm); (void)r; });
            std::printf("%6zu %8.3f %12.2f %12.2f %10zu\n", n, dens, td, ts, Sm.nnz());
        }
    }
    std::printf("\n%d failure(s)\n", g_fail);
    return g_fail != 0;
}
