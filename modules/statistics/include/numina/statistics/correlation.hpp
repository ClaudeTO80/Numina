/**
 * @file correlation.hpp
 * @brief Covariance and Pearson correlation of two paired samples.
 *
 * Both functions use the two-pass algorithm: the means are computed first and
 * the centred products are summed afterwards, so a large common offset in the
 * data does not cause cancellation. The Pearson coefficient is clamped to
 * [-1, 1] to absorb the last rounding error of the normalisation.
 */
#ifndef NUMINA_STATISTICS_CORRELATION_HPP
#define NUMINA_STATISTICS_CORRELATION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#include "numina/error.hpp"
#include "numina/statistics/descriptive.hpp"
#include "numina/statistics/detail.hpp"

namespace numina::statistics {

/**
 * @brief Covariance of two paired samples.
 *
 * @param x First sample.
 * @param y Second sample, same length as x.
 * @param norm Sample (divide by n - 1, needs n >= 2) or population (divide by n).
 * @return The covariance, Error::dimension_mismatch if the lengths differ,
 *         or the error of variance() for empty or too short samples.
 */
[[nodiscard]] inline std::expected<double, Error> covariance(std::span<const double> x,
                                                             std::span<const double> y,
                                                             Normalization norm = Normalization::sample) {
    if (x.size() != y.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t minimum = (norm == Normalization::sample) ? 2 : 1;
    if (auto ok = detail::check_count(x.size(), minimum); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(y); !ok) {
        return std::unexpected(ok.error());
    }
    const double n = static_cast<double>(x.size());

    detail::CompensatedSum sx;
    detail::CompensatedSum sy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sx.add(x[i]);
        sy.add(y[i]);
    }
    const double mx = sx.value() / n;
    const double my = sy.value() / n;

    detail::CompensatedSum cross;
    for (std::size_t i = 0; i < x.size(); ++i) {
        cross.add((x[i] - mx) * (y[i] - my));
    }
    const double divisor = (norm == Normalization::sample) ? n - 1.0 : n;
    const double cov = cross.value() / divisor;
    if (!std::isfinite(cov)) {
        return std::unexpected(Error::non_finite_input);
    }
    return cov;
}

/**
 * @brief Pearson product-moment correlation coefficient of two paired samples.
 *
 * @param x First sample, at least two values.
 * @param y Second sample, same length as x.
 * @return r in [-1, 1]; Error::dimension_mismatch if the lengths differ;
 *         Error::degenerate_sample if either sample has zero variance, since r is
 *         then undefined; Error::insufficient_samples for fewer than two pairs.
 */
[[nodiscard]] inline std::expected<double, Error> pearson_correlation(std::span<const double> x,
                                                                      std::span<const double> y) {
    if (x.size() != y.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (auto ok = detail::check_count(x.size(), 2); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(y); !ok) {
        return std::unexpected(ok.error());
    }
    const double n = static_cast<double>(x.size());

    detail::CompensatedSum sx;
    detail::CompensatedSum sy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sx.add(x[i]);
        sy.add(y[i]);
    }
    const double mx = sx.value() / n;
    const double my = sy.value() / n;

    detail::CompensatedSum cross;
    detail::CompensatedSum xx;
    detail::CompensatedSum yy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        cross.add(dx * dy);
        xx.add(dx * dx);
        yy.add(dy * dy);
    }
    const double sxx = xx.value();
    const double syy = yy.value();
    if (sxx <= 0.0 || syy <= 0.0) {
        return std::unexpected(Error::degenerate_sample);
    }
    const double r = cross.value() / (std::sqrt(sxx) * std::sqrt(syy));
    return std::clamp(r, -1.0, 1.0);
}

} // namespace numina::statistics

#endif // NUMINA_STATISTICS_CORRELATION_HPP
