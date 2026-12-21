/**
 * @file bench_gemm.cpp
 * @brief Measures the overhead of DenseMatrix storage against raw BLIS gemm.
 *
 * Two runs are compared on identical data:
 *   - "raw":     plain std::vector buffers with lda = n (no padding), called directly.
 *   - "numina":  DenseMatrix buffers with padded lda, validated through to_blas().
 *
 * Both are timed as the minimum over several repetitions, and the results are
 * checked against each other before any timing is reported.
 *
 * Requires CBLAS from BLIS (--enable-cblas). Built only with
 * NUMINA_BUILD_BENCHMARKS=ON.
 */
#include <cblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "numina/dense_matrix.hpp"

// CBLAS takes `int` dimensions, so this benchmark is valid only for LP64.
static_assert(sizeof(numina::matrix::blas_int) == sizeof(int),
              "bench_gemm requires the LP64 BLAS interface");

namespace {

using clock_type = std::chrono::steady_clock;

void fill_random(numina::matrix::DenseMatrix<double>& m, std::mt19937& rng) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (std::size_t j = 0; j < m.cols(); ++j)
        for (std::size_t i = 0; i < m.rows(); ++i)
            m(i, j) = dist(rng);
}

// Minimum wall time over `reps` runs of one gemm call, in seconds.
template <typename F>
double min_seconds(int reps, F&& f) {
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = clock_type::now();
        f();
        const auto t1 = clock_type::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

int run_size(std::size_t n, int reps) {
    std::mt19937 rng(42);

    // Numina storage: padded lda.
    numina::matrix::DenseMatrix<double> A, B, C;
    if (!A.resize(n, n) || !B.resize(n, n) || !C.resize(n, n)) {
        std::fprintf(stderr, "resize failed for n=%zu\n", n);
        return EXIT_FAILURE;
    }
    fill_random(A, rng);
    fill_random(B, rng);

    // Raw storage: same values, lda = n. It uses the same 64-byte aligned
    // allocator, so the only difference from the Numina run is the padding.
    std::vector<double, numina::matrix::AlignedAllocator<double>> rA(n * n), rB(n * n), rC(n * n);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i) {
            rA[i + j * n] = A(i, j);
            rB[i + j * n] = B(i, j);
        }

    auto bA = A.to_blas();
    auto bB = B.to_blas();
    auto bC = C.to_blas();
    if (!bA || !bB || !bC) {
        std::fprintf(stderr, "to_blas failed for n=%zu\n", n);
        return EXIT_FAILURE;
    }

    const int ni = static_cast<int>(n);
    auto numina_gemm = [&] {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ni, ni, ni, 1.0,
                    bA->data, bA->lda, bB->data, bB->lda, 0.0, bC->data, bC->lda);
    };
    auto raw_gemm = [&] {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ni, ni, ni, 1.0,
                    rA.data(), ni, rB.data(), ni, 0.0, rC.data(), ni);
    };

    // Correctness first: the two paths must agree.
    numina_gemm();
    raw_gemm();
    double max_diff = 0.0;
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i)
            max_diff = std::max(max_diff, std::abs(C(i, j) - rC[i + j * n]));
    if (max_diff > 1e-9 * static_cast<double>(n)) {
        std::fprintf(stderr, "MISMATCH n=%zu max_diff=%g\n", n, max_diff);
        return EXIT_FAILURE;
    }

    // Interleave the two paths, flipping the order each repetition, so that
    // slow drifts (frequency scaling, noisy neighbours) hit both equally.
    // The overhead is the median of the per-repetition time ratios.
    std::vector<double> t_raw_all, t_numina_all, ratios;
    for (int r = 0; r < reps; ++r) {
        double t_r = 0.0, t_n = 0.0;
        if (r % 2 == 0) {
            t_r = min_seconds(1, raw_gemm);
            t_n = min_seconds(1, numina_gemm);
        } else {
            t_n = min_seconds(1, numina_gemm);
            t_r = min_seconds(1, raw_gemm);
        }
        t_raw_all.push_back(t_r);
        t_numina_all.push_back(t_n);
        ratios.push_back(t_n / t_r);
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    const double flops = 2.0 * static_cast<double>(n) * n * n;
    const double t_raw = *std::min_element(t_raw_all.begin(), t_raw_all.end());
    const double t_numina = *std::min_element(t_numina_all.begin(), t_numina_all.end());
    const double overhead_pct = (median(ratios) - 1.0) * 100.0;

    std::printf("n=%5zu  lda=%5zu  raw=%7.2f GFLOPS  numina=%7.2f GFLOPS  "
                "overhead(median)=%+6.2f%%  max_diff=%.2e\n",
                n, A.lda(), flops / t_raw * 1e-9, flops / t_numina * 1e-9,
                overhead_pct, max_diff);
    return EXIT_SUCCESS;
}

} // namespace

/// @brief Entry point: times the matrix-matrix product for a range of sizes.
int main() {
    // Sizes are chosen so that padding really happens: lda = ceil(n/8)*8.
    //   250 -> lda 256 (padded), 500 -> lda 504 (padded),
    //  1001 -> lda 1008 (padded), 1024 -> lda 1024 (no padding, control case).
    int status = EXIT_SUCCESS;
    for (std::size_t n : {std::size_t{250}, std::size_t{500}, std::size_t{1001}, std::size_t{1024}}) {
        status |= run_size(n, 10);
    }
    return status;
}
