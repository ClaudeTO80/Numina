/**
 * @file descriptive.hpp
 * @brief Descriptive statistics of a sample: location, spread, quantiles and shape.
 *
 * Conventions, chosen to match NumPy and SciPy defaults so that results can be
 * compared with them directly:
 *  - variance and standard deviation: Normalization::sample divides by n - 1,
 *    Normalization::population divides by n;
 *  - quantile(): linear interpolation between order statistics (NumPy "linear",
 *    R type 7): h = (n - 1) p, value = x_(floor h) + (h - floor h) (x_(floor h + 1) - x_(floor h));
 *  - skewness and excess kurtosis: moment estimators g1 = m3 / m2^(3/2) and
 *    g2 = m4 / m2^2 - 3, with m_k the central moments divided by n. The
 *    optional bias correction gives the adjusted Fisher-Pearson G1 and G2.
 *
 * Every function takes the sample as a std::span<const double>, does not modify
 * it, and reports failures through std::expected<T, numina::Error>.
 */
#ifndef NUMINA_STATISTICS_DESCRIPTIVE_HPP
#define NUMINA_STATISTICS_DESCRIPTIVE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "numina/error.hpp"
#include "numina/statistics/detail.hpp"

namespace numina::statistics {

/**
 * @brief Divisor used by the variance and the standard deviation.
 */
enum class Normalization : std::uint8_t {
    /// Divide by n - 1 (unbiased estimate from a sample). Needs n >= 2.
    sample,
    /// Divide by n (the variance of the values as a complete population). Needs n >= 1.
    population,
};

/**
 * @brief Summary of a sample, as returned by describe().
 */
struct Summary {
    /// Number of values.
    std::size_t count;
    /// Arithmetic mean.
    double mean;
    /// Sample variance (divisor n - 1).
    double variance;
    /// Sample standard deviation, the square root of variance.
    double stddev;
    /// Smallest value.
    double min;
    /// Largest value.
    double max;
    /// Median, the 0.5 quantile.
    double median;
};

/**
 * @brief Arithmetic mean of a sample.
 * @param x Sample, at least one value.
 * @return The mean, or Error::empty_sample / Error::non_finite_input.
 */
[[nodiscard]] inline std::expected<double, Error> mean(std::span<const double> x) {
    if (auto ok = detail::check_count(x.size(), 1); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    detail::CompensatedSum total;
    for (const double v : x) {
        total.add(v);
    }
    const double m = total.value() / static_cast<double>(x.size());
    if (!std::isfinite(m)) {
        return std::unexpected(Error::non_finite_input);
    }
    return m;
}

/**
 * @brief Variance of a sample, computed with the two-pass algorithm.
 *
 * The mean is subtracted before squaring, so a large common offset does not
 * destroy the result as the textbook sum-of-squares formula would.
 *
 * @param x Sample.
 * @param norm Sample (n - 1, needs n >= 2) or population (n, needs n >= 1).
 * @return The variance, or an error as for mean(), or Error::insufficient_samples.
 */
[[nodiscard]] inline std::expected<double, Error> variance(std::span<const double> x,
                                                           Normalization norm = Normalization::sample) {
    const std::size_t minimum = (norm == Normalization::sample) ? 2 : 1;
    if (auto ok = detail::check_count(x.size(), minimum); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    detail::CompensatedSum total;
    for (const double v : x) {
        total.add(v);
    }
    const double n = static_cast<double>(x.size());
    const double m = total.value() / n;

    detail::CompensatedSum squares;
    for (const double v : x) {
        const double d = v - m;
        squares.add(d * d);
    }
    const double divisor = (norm == Normalization::sample) ? n - 1.0 : n;
    const double var = squares.value() / divisor;
    if (!std::isfinite(var)) {
        return std::unexpected(Error::non_finite_input);
    }
    return var;
}

/**
 * @brief Standard deviation, the square root of variance().
 * @param x Sample.
 * @param norm Normalization, as for variance().
 * @return The standard deviation, or the error of variance().
 */
[[nodiscard]] inline std::expected<double, Error> standard_deviation(std::span<const double> x,
                                                                     Normalization norm = Normalization::sample) {
    auto v = variance(x, norm);
    if (!v) {
        return std::unexpected(v.error());
    }
    return std::sqrt(*v);
}

/**
 * @brief Sample quantile with linear interpolation (NumPy "linear", R type 7).
 *
 * Sorts a copy of the sample, so the input is left untouched. Costs O(n log n).
 *
 * @param x Sample, at least one value.
 * @param p Probability in [0, 1]. Values outside it give Error::invalid_option.
 * @return The quantile, or an error as for mean().
 */
[[nodiscard]] inline std::expected<double, Error> quantile(std::span<const double> x, double p) {
    if (!(p >= 0.0 && p <= 1.0)) {
        return std::unexpected(Error::invalid_option);
    }
    if (auto ok = detail::check_count(x.size(), 1); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    std::vector<double> sorted(x.begin(), x.end());
    std::sort(sorted.begin(), sorted.end());

    const double h = p * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(h));
    if (lo + 1 >= sorted.size()) {
        return sorted.back();
    }
    const double frac = h - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

/**
 * @brief Median of a sample, the 0.5 quantile().
 * @param x Sample, at least one value.
 * @return The median, or the error of quantile().
 */
[[nodiscard]] inline std::expected<double, Error> median(std::span<const double> x) {
    return quantile(x, 0.5);
}

/**
 * @brief Skewness, the third standardised moment.
 *
 * Without bias correction, g1 = m3 / m2^(3/2) with central moments divided by n.
 * With bias correction, G1 = g1 sqrt(n (n - 1)) / (n - 2), which needs n >= 3.
 *
 * @param x Sample, at least two values, not all equal.
 * @param bias_corrected Apply the small-sample correction.
 * @return The skewness, Error::degenerate_sample if all values are equal,
 *         or Error::insufficient_samples.
 */
[[nodiscard]] inline std::expected<double, Error> skewness(std::span<const double> x,
                                                           bool bias_corrected = false) {
    const std::size_t minimum = bias_corrected ? 3 : 2;
    if (auto ok = detail::check_count(x.size(), minimum); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    const double n = static_cast<double>(x.size());
    detail::CompensatedSum total;
    for (const double v : x) {
        total.add(v);
    }
    const double m = total.value() / n;

    detail::CompensatedSum m2s;
    detail::CompensatedSum m3s;
    for (const double v : x) {
        const double d = v - m;
        m2s.add(d * d);
        m3s.add(d * d * d);
    }
    const double m2 = m2s.value() / n;
    const double m3 = m3s.value() / n;
    if (m2 <= 0.0) {
        return std::unexpected(Error::degenerate_sample);
    }
    const double g1 = m3 / std::pow(m2, 1.5);
    if (!bias_corrected) {
        return g1;
    }
    return g1 * std::sqrt(n * (n - 1.0)) / (n - 2.0);
}

/**
 * @brief Excess kurtosis, the fourth standardised moment minus 3 (zero for a normal distribution).
 *
 * Without bias correction, g2 = m4 / m2^2 - 3 with central moments divided by n.
 * With bias correction, G2 = ((n + 1) g2 + 6) (n - 1) / ((n - 2) (n - 3)), which needs n >= 4.
 *
 * @param x Sample, at least two values, not all equal.
 * @param bias_corrected Apply the small-sample correction.
 * @return The excess kurtosis, Error::degenerate_sample if all values are equal,
 *         or Error::insufficient_samples.
 */
[[nodiscard]] inline std::expected<double, Error> excess_kurtosis(std::span<const double> x,
                                                                  bool bias_corrected = false) {
    const std::size_t minimum = bias_corrected ? 4 : 2;
    if (auto ok = detail::check_count(x.size(), minimum); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    const double n = static_cast<double>(x.size());
    detail::CompensatedSum total;
    for (const double v : x) {
        total.add(v);
    }
    const double m = total.value() / n;

    detail::CompensatedSum m2s;
    detail::CompensatedSum m4s;
    for (const double v : x) {
        const double d = v - m;
        const double d2 = d * d;
        m2s.add(d2);
        m4s.add(d2 * d2);
    }
    const double m2 = m2s.value() / n;
    const double m4 = m4s.value() / n;
    if (m2 <= 0.0) {
        return std::unexpected(Error::degenerate_sample);
    }
    const double g2 = m4 / (m2 * m2) - 3.0;
    if (!bias_corrected) {
        return g2;
    }
    return ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
}

/**
 * @brief Summary statistics of a sample in one pass over the sorted values.
 * @param x Sample, at least two values (the sample variance needs them).
 * @return Count, mean, sample variance, sample standard deviation, min, max and median.
 */
[[nodiscard]] inline std::expected<Summary, Error> describe(std::span<const double> x) {
    if (auto ok = detail::check_count(x.size(), 2); !ok) {
        return std::unexpected(ok.error());
    }
    auto m = mean(x);
    if (!m) {
        return std::unexpected(m.error());
    }
    auto v = variance(x, Normalization::sample);
    if (!v) {
        return std::unexpected(v.error());
    }
    auto med = median(x);
    if (!med) {
        return std::unexpected(med.error());
    }
    const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
    return Summary{
        .count = x.size(),
        .mean = *m,
        .variance = *v,
        .stddev = std::sqrt(*v),
        .min = *lo,
        .max = *hi,
        .median = *med,
    };
}

} // namespace numina::statistics

#endif // NUMINA_STATISTICS_DESCRIPTIVE_HPP
