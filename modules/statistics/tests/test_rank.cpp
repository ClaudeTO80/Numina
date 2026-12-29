/**
 * @file test_rank.cpp
 * @brief Tests of average ranks and Spearman correlation. Reference values from SciPy 1.18
 *        (scipy.stats.rankdata and scipy.stats.spearmanr, default settings).
 */
#include <cmath>
#include <cstdio>
#include <vector>

#include "numina/statistics.hpp"

namespace {
int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                       \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                       \
    do {                                                                        \
        const double a_ = (actual);                                             \
        const double e_ = (expected);                                           \
        ++g_checks;                                                             \
        if (!(std::abs(a_ - e_) <= (tol))) {                                    \
            ++g_failures;                                                       \
            std::fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s = %.17g, expected %.17g\n", \
                         __FILE__, __LINE__, #actual, a_, e_);                  \
        }                                                                       \
    } while (0)
} // namespace

int main() {
    using namespace numina::statistics;
    using numina::Error;

    // Ranks with ties: scipy.stats.rankdata([1,2,2,3,4,4,4]).
    {
        auto r = average_ranks(std::vector<double>{1, 2, 2, 3, 4, 4, 4});
        CHECK(r.has_value());
        const std::vector<double> ref{1.0, 2.5, 2.5, 4.0, 6.0, 6.0, 6.0};
        for (std::size_t i = 0; r && i < ref.size(); ++i) CHECK_NEAR((*r)[i], ref[i], 0.0);
    }
    // Ranks with two tied groups: scipy.stats.rankdata([5,5,1,2,2,9,9,9]).
    {
        auto r = average_ranks(std::vector<double>{5, 5, 1, 2, 2, 9, 9, 9});
        CHECK(r.has_value());
        const std::vector<double> ref{4.5, 4.5, 1.0, 2.5, 2.5, 7.0, 7.0, 7.0};
        for (std::size_t i = 0; r && i < ref.size(); ++i) CHECK_NEAR((*r)[i], ref[i], 0.0);
    }
    // Ranks sum to n(n+1)/2 whatever the ties.
    {
        auto r = average_ranks(std::vector<double>{3, 3, 3, 3});
        CHECK(r.has_value());
        double sum = 0.0;
        for (double v : *r) sum += v;
        CHECK_NEAR(sum, 10.0, 0.0); // 4*5/2
    }

    // Spearman without ties: SciPy 0.7999999999999999.
    {
        auto rho = spearman_correlation(std::vector<double>{1, 2, 3, 4, 5}, std::vector<double>{2, 1, 4, 3, 7});
        CHECK(rho.has_value());
        if (rho) CHECK_NEAR(*rho, 0.8, 1e-14);
    }
    // Spearman with ties in x: SciPy 0.7080514800462759.
    {
        auto rho = spearman_correlation(std::vector<double>{1, 2, 2, 3, 4, 4, 4},
                                        std::vector<double>{3, 1, 2, 2, 5, 6, 4});
        CHECK(rho.has_value());
        if (rho) CHECK_NEAR(*rho, 0.7080514800462759, 1e-12);
    }
    // Spearman with ties in both: SciPy 0.5472672331698879.
    {
        auto rho = spearman_correlation(std::vector<double>{5, 5, 1, 2, 2, 9, 9, 9},
                                        std::vector<double>{1, 1, 3, 3, 2, 8, 8, 7});
        CHECK(rho.has_value());
        if (rho) CHECK_NEAR(*rho, 0.5472672331698879, 1e-12);
    }
    // Monotone nonlinear relation: rho = 1 exactly up to rounding.
    {
        std::vector<double> x{1, 2, 3, 4, 5, 6};
        std::vector<double> y{1, 8, 27, 64, 125, 216};
        auto rho = spearman_correlation(x, y);
        CHECK(rho.has_value());
        if (rho) CHECK_NEAR(*rho, 1.0, 1e-14);
    }

    // Error paths.
    CHECK(!spearman_correlation(std::vector<double>{1, 2}, std::vector<double>{1, 2, 3}).has_value());
    CHECK(spearman_correlation(std::vector<double>{1, 2}, std::vector<double>{1, 2, 3}).error() == Error::dimension_mismatch);
    CHECK(spearman_correlation(std::vector<double>{1}, std::vector<double>{1}).error() == Error::insufficient_samples);
    CHECK(spearman_correlation(std::vector<double>{2, 2, 2}, std::vector<double>{1, 2, 3}).error() == Error::degenerate_sample);
    CHECK(average_ranks(std::vector<double>{}).error() == Error::empty_sample);
    CHECK(average_ranks(std::vector<double>{1.0, NAN}).error() == Error::non_finite_input);

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
