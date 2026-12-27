/**
 * @file test_statistics.cpp
 * @brief Unit tests for the statistics module. No external dependencies.
 *
 * Reference values are not outputs of this code: they were computed with
 * NumPy 2.5 and SciPy 1.18 (default settings, quoted in the comments) and are
 * written with 17 significant digits. The tests also check closed-form cases
 * (exact lines, constant samples, offsets) and the error codes of invalid input.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "numina/statistics.hpp"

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

/// @brief Checks |actual - expected| <= tol * max(1, |expected|).
#define CHECK_NEAR(actual, expected, tol)                                        \
    do {                                                                         \
        const double a_ = (actual);                                              \
        const double e_ = (expected);                                            \
        ++g_checks;                                                              \
        if (!(std::abs(a_ - e_) <= (tol) * std::max(1.0, std::abs(e_)))) {       \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s = %.17g, expected %.17g\n", \
                         __FILE__, __LINE__, #actual, a_, e_);                   \
        }                                                                        \
    } while (0)

/// @brief Checks that an expression returns exactly the given error.
#define CHECK_ERR(expr, code)                                                    \
    do {                                                                         \
        auto r_ = (expr);                                                        \
        ++g_checks;                                                              \
        if (r_ || r_.error() != (code)) {                                        \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: expected error %s from %s\n", __FILE__, \
                         __LINE__, #code, #expr);                                \
        }                                                                        \
    } while (0)

/// @brief Unwraps an expected; reports and returns a default value on error.
template <typename T>
T unwrap(const std::expected<T, numina::Error>& r, const char* what, int line) {
    ++g_checks;
    if (!r) {
        ++g_failures;
        std::fprintf(stderr, "%s:%d: unexpected error on %s: %s\n", __FILE__, line, what,
                     std::string(numina::to_string(r.error())).c_str());
        return T{};
    }
    return *r;
}

#define VAL(expr) unwrap((expr), #expr, __LINE__)

// Reference sample A (10 values) and its paired sample B.
const std::vector<double> kA = {2.5, 3.1, 4.7, 1.2, 5.9, 3.3, 4.4, 2.8, 6.1, 3.9};
const std::vector<double> kB = {3.0, 2.2, 6.1, 1.0, 7.5, 2.9, 5.0, 2.1, 7.9, 4.2};

// ---------------------------------------------------------------------------
// Layer 1: descriptive statistics.
// ---------------------------------------------------------------------------

void test_location_and_spread() {
    // numpy.mean, numpy.var(ddof=1), numpy.var(ddof=0), numpy.std(ddof=1)
    CHECK_NEAR(VAL(numina::statistics::mean(kA)), 3.79, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::variance(kA)), 2.3409999999999997, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::variance(kA, numina::statistics::Normalization::population)),
               2.1069, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::standard_deviation(kA)), 1.5300326793895611, 1e-14);
    // numpy.median
    CHECK_NEAR(VAL(numina::statistics::median(kA)), 3.5999999999999996, 1e-14);
}

void test_quantiles() {
    // numpy.quantile, default method "linear"
    CHECK_NEAR(VAL(numina::statistics::quantile(kA, 0.1)), 2.37, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::quantile(kA, 0.25)), 2.875, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::quantile(kA, 0.9)), 5.92, 1e-14);
    // Endpoints are the extreme values.
    CHECK_NEAR(VAL(numina::statistics::quantile(kA, 0.0)), 1.2, 1e-15);
    CHECK_NEAR(VAL(numina::statistics::quantile(kA, 1.0)), 6.1, 1e-15);
    // The input is not reordered.
    CHECK(kA[0] == 2.5 && kA[9] == 3.9);
    // A single value is its own quantile for every p.
    const std::vector<double> one = {7.25};
    CHECK_NEAR(VAL(numina::statistics::quantile(one, 0.3)), 7.25, 0.0);
    CHECK_ERR(numina::statistics::quantile(kA, 1.5), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::quantile(kA, -0.1), numina::Error::invalid_option);
}

void test_shape() {
    // scipy.stats.skew (bias=True / bias=False), scipy.stats.kurtosis (fisher, same bias)
    CHECK_NEAR(VAL(numina::statistics::skewness(kA)), 0.057716303610840056, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::skewness(kA, true)), 0.06844311657602066, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::excess_kurtosis(kA)), -0.7893297739592122, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::excess_kurtosis(kA, true)), -0.43113656467789285, 1e-12);

    // A sample symmetric about its mean has zero skewness.
    const std::vector<double> sym = {-2.0, -1.0, 0.0, 1.0, 2.0};
    CHECK_NEAR(VAL(numina::statistics::skewness(sym)), 0.0, 1e-15);
}

void test_describe() {
    const auto s = VAL(numina::statistics::describe(kA));
    CHECK(s.count == 10);
    CHECK_NEAR(s.mean, 3.79, 1e-14);
    CHECK_NEAR(s.variance, 2.3409999999999997, 1e-14);
    CHECK_NEAR(s.stddev, 1.5300326793895611, 1e-14);
    CHECK_NEAR(s.min, 1.2, 0.0);
    CHECK_NEAR(s.max, 6.1, 0.0);
    CHECK_NEAR(s.median, 3.5999999999999996, 1e-14);
}

void test_large_sample() {
    // x_i = 3 sin(i) + 0.5 i / 1000, i = 1..1000 (generated, not stored as a list).
    std::vector<double> z;
    for (int i = 1; i <= 1000; ++i) {
        z.push_back(3.0 * std::sin(static_cast<double>(i)) + 0.5 * i / 1000.0);
    }
    CHECK_NEAR(VAL(numina::statistics::mean(z)), 0.2526919089022195, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::variance(z)), 4.525562760489262, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::skewness(z)), -0.0020245369287364787, 1e-9);
    CHECK_NEAR(VAL(numina::statistics::excess_kurtosis(z)), -1.4869749302003812, 1e-9);
    CHECK_NEAR(VAL(numina::statistics::median(z)), 0.2703351116918641, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::quantile(z, 0.37)), -0.9221663621384937, 1e-12);
}

void test_offset_stability() {
    // A common offset of 1e9 must not change the spread: the two-pass variance
    // keeps the deviations exact. numpy.var(ddof=1) of 1e9 + {1,2,3,4}.
    const std::vector<double> big = {1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0};
    CHECK_NEAR(VAL(numina::statistics::variance(big)), 1.6666666666666667, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::mean(big)), 1000000002.5, 1e-15);
}

void test_constant_sample() {
    const std::vector<double> c = {4.0, 4.0, 4.0, 4.0};
    CHECK_NEAR(VAL(numina::statistics::variance(c)), 0.0, 0.0);
    CHECK_ERR(numina::statistics::skewness(c), numina::Error::degenerate_sample);
    CHECK_ERR(numina::statistics::excess_kurtosis(c), numina::Error::degenerate_sample);
}

void test_descriptive_errors() {
    const std::vector<double> empty;
    const std::vector<double> one = {1.0};
    const std::vector<double> nan_sample = {1.0, std::nan(""), 3.0};
    const std::vector<double> inf_sample = {1.0, 2.0, HUGE_VAL};

    CHECK_ERR(numina::statistics::mean(empty), numina::Error::empty_sample);
    CHECK_ERR(numina::statistics::median(empty), numina::Error::empty_sample);
    CHECK_ERR(numina::statistics::describe(empty), numina::Error::empty_sample);
    CHECK_ERR(numina::statistics::variance(empty), numina::Error::empty_sample);
    CHECK_ERR(numina::statistics::variance(one), numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::describe(one), numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::skewness(std::vector<double>{1.0, 2.0}, true),
              numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::excess_kurtosis(std::vector<double>{1.0, 2.0, 3.0}, true),
              numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::mean(nan_sample), numina::Error::non_finite_input);
    CHECK_ERR(numina::statistics::quantile(inf_sample, 0.5), numina::Error::non_finite_input);

    // Population variance of one value is zero and allowed.
    CHECK_NEAR(VAL(numina::statistics::variance(one, numina::statistics::Normalization::population)),
               0.0, 0.0);
}

// ---------------------------------------------------------------------------
// Layer 2: covariance and correlation.
// ---------------------------------------------------------------------------

void test_covariance_and_pearson() {
    // numpy.cov(x, y, ddof=1)[0, 1] and scipy.stats.pearsonr
    CHECK_NEAR(VAL(numina::statistics::covariance(kA, kB)), 3.517666666666667, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::pearson_correlation(kA, kB)), 0.9695302262712276, 1e-13);

    // Correlation is symmetric and invariant under positive affine maps.
    std::vector<double> scaled;
    for (const double v : kA) {
        scaled.push_back(-4.0 * v + 10.0);
    }
    CHECK_NEAR(VAL(numina::statistics::pearson_correlation(kB, kA)),
               VAL(numina::statistics::pearson_correlation(kA, kB)), 1e-14);
    CHECK_NEAR(VAL(numina::statistics::pearson_correlation(scaled, kB)), -0.9695302262712276, 1e-13);

    // An exact line gives |r| = 1.
    const std::vector<double> line = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> twice = {3.0, 5.0, 7.0, 9.0};
    CHECK_NEAR(VAL(numina::statistics::pearson_correlation(line, twice)), 1.0, 1e-15);

    // Population covariance divides by n.
    CHECK_NEAR(VAL(numina::statistics::covariance(kA, kB, numina::statistics::Normalization::population)),
               3.517666666666667 * 9.0 / 10.0, 1e-14);
}

void test_correlation_errors() {
    const std::vector<double> flat = {2.0, 2.0, 2.0, 2.0};
    const std::vector<double> shorter = {1.0, 2.0};
    CHECK_ERR(numina::statistics::covariance(kA, shorter), numina::Error::dimension_mismatch);
    CHECK_ERR(numina::statistics::pearson_correlation(kA, shorter), numina::Error::dimension_mismatch);
    CHECK_ERR(numina::statistics::pearson_correlation(flat, std::vector<double>{1.0, 2.0, 3.0, 4.0}),
              numina::Error::degenerate_sample);
    CHECK_ERR(numina::statistics::pearson_correlation(std::vector<double>{1.0}, std::vector<double>{2.0}),
              numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::covariance(std::vector<double>{1.0}, std::vector<double>{2.0}),
              numina::Error::insufficient_samples);
}

// ---------------------------------------------------------------------------
// Layer 3: simple linear regression.
// ---------------------------------------------------------------------------

void test_linear_fit_reference() {
    // scipy.stats.linregress(x, y): slope, intercept, rvalue**2, stderr, intercept_stderr;
    // residual_stddev = sqrt(sum(residual**2) / (n - 2)).
    const auto fit = VAL(numina::statistics::linear_fit(kA, kB));
    CHECK(fit.count == 10);
    CHECK_NEAR(fit.slope, 1.5026342019080163, 1e-12);
    CHECK_NEAR(fit.intercept, -1.5049836252313815, 1e-12);
    CHECK_NEAR(fit.r_squared, 0.9399888596535376, 1e-12);
    CHECK_NEAR(fit.slope_stderr, 0.1342341022641183, 1e-12);
    CHECK_NEAR(fit.intercept_stderr, 0.5447821210756445, 1e-12);
    CHECK_NEAR(fit.residual_stddev, 0.6161476894578629, 1e-12);
}

void test_linear_fit_large_sample() {
    // Same generated samples as test_large_sample; w_i = cos(0.7 i) + 0.3 sin(0.2 i).
    std::vector<double> z;
    std::vector<double> w;
    for (int i = 1; i <= 1000; ++i) {
        z.push_back(3.0 * std::sin(static_cast<double>(i)) + 0.5 * i / 1000.0);
        w.push_back(std::cos(0.7 * i) + 0.3 * std::sin(0.2 * i));
    }
    const auto fit = VAL(numina::statistics::linear_fit(z, w));
    CHECK_NEAR(fit.slope, 0.0011255418450903292, 1e-9);
    CHECK_NEAR(fit.intercept, 0.00017679757142144117, 1e-9);
    CHECK_NEAR(fit.r_squared, 1.0526220215192775e-05, 1e-6);
    CHECK_NEAR(fit.slope_stderr, 0.010981403855295354, 1e-9);
}

void test_linear_fit_exact_line() {
    // y = 2x + 1 exactly: zero residuals, perfect fit, zero standard errors.
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0, 4.0};
    std::vector<double> y;
    for (const double v : x) {
        y.push_back(2.0 * v + 1.0);
    }
    const auto fit = VAL(numina::statistics::linear_fit(x, y));
    CHECK_NEAR(fit.slope, 2.0, 1e-15);
    CHECK_NEAR(fit.intercept, 1.0, 1e-15);
    CHECK_NEAR(fit.r_squared, 1.0, 1e-15);
    CHECK_NEAR(fit.residual_stddev, 0.0, 1e-14);
    CHECK_NEAR(fit.slope_stderr, 0.0, 1e-14);
}

void test_linear_fit_errors() {
    const std::vector<double> x3 = {1.0, 2.0, 3.0};
    const std::vector<double> y3 = {1.0, 3.0, 2.0};
    CHECK_ERR(numina::statistics::linear_fit(x3, std::vector<double>{1.0, 2.0}),
              numina::Error::dimension_mismatch);
    CHECK_ERR(numina::statistics::linear_fit(std::vector<double>{1.0, 2.0}, std::vector<double>{1.0, 2.0}),
              numina::Error::insufficient_samples);
    CHECK_ERR(numina::statistics::linear_fit(std::vector<double>{2.0, 2.0, 2.0}, y3),
              numina::Error::degenerate_sample);
    CHECK_ERR(numina::statistics::linear_fit(x3, std::vector<double>{5.0, 5.0, 5.0}),
              numina::Error::degenerate_sample);
    CHECK_ERR(numina::statistics::linear_fit(x3, std::vector<double>{1.0, std::nan(""), 2.0}),
              numina::Error::non_finite_input);
}

// ---------------------------------------------------------------------------
// Layer 4: normal distribution.
// ---------------------------------------------------------------------------

void test_normal_values() {
    // scipy.stats.norm.cdf / norm.pdf at standard parameters.
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(-3.0)), 0.0013498980316300933, 1e-13);
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(-1.0)), 0.15865525393145707, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(0.0)), 0.5, 0.0);
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(0.5)), 0.6914624612740131, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(1.96)), 0.9750021048517795, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(4.0)), 0.9999683287581669, 1e-14);

    CHECK_NEAR(VAL(numina::statistics::normal_pdf(-3.0)), 0.0044318484119380075, 1e-14);
    CHECK_NEAR(VAL(numina::statistics::normal_pdf(0.0)), 0.3989422804014327, 1e-15);
    CHECK_NEAR(VAL(numina::statistics::normal_pdf(0.5)), 0.35206532676429947, 1e-14);

    // Location and scale: N(10, 4) at 12 is the standard normal at 1.
    CHECK_NEAR(VAL(numina::statistics::normal_cdf(12.0, 10.0, 2.0)), 0.8413447460685429, 1e-14);
}

void test_normal_quantile_values() {
    // scipy.stats.norm.ppf
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(1e-10)), -6.361340902404056, 1e-11);
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(0.025)), -1.9599639845400545, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(0.3)), -0.5244005127080409, 1e-12);
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(0.5)), 0.0, 1e-15);
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(0.975)), 1.959963984540054, 1e-12);
    // Upper tail: p is only known to the spacing of doubles near 1, see the header.
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(1.0 - 1e-6)), 4.753424308817087, 1e-9);
    CHECK_NEAR(VAL(numina::statistics::normal_quantile(0.975, 10.0, 2.0)), 13.919927969080108, 1e-11);
}

void test_normal_round_trip() {
    for (double p = 0.001; p < 1.0; p += 0.037) {
        const double x = VAL(numina::statistics::normal_quantile(p));
        CHECK_NEAR(VAL(numina::statistics::normal_cdf(x)), p, 1e-13);
    }
}

void test_normal_errors() {
    CHECK_ERR(numina::statistics::normal_quantile(0.0), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_quantile(1.0), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_quantile(1.2), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_cdf(0.0, 0.0, 0.0), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_cdf(0.0, 0.0, -1.0), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_pdf(0.0, 0.0, 0.0), numina::Error::invalid_option);
    CHECK_ERR(numina::statistics::normal_cdf(std::nan("")), numina::Error::non_finite_input);
    CHECK_ERR(numina::statistics::normal_pdf(0.0, HUGE_VAL), numina::Error::non_finite_input);
}

} // namespace

int main() {
    test_location_and_spread();
    test_quantiles();
    test_shape();
    test_describe();
    test_large_sample();
    test_offset_stability();
    test_constant_sample();
    test_descriptive_errors();
    test_covariance_and_pearson();
    test_correlation_errors();
    test_linear_fit_reference();
    test_linear_fit_large_sample();
    test_linear_fit_exact_line();
    test_linear_fit_errors();
    test_normal_values();
    test_normal_quantile_values();
    test_normal_round_trip();
    test_normal_errors();

    std::printf("numina_statistics: %d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
