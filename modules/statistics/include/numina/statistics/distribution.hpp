/**
 * @file distribution.hpp
 * @brief Normal distribution: density, cumulative distribution and quantile.
 *
 * The cumulative function is built on std::erfc, so its lower tail keeps full
 * relative accuracy. The quantile inverts the cumulative function by bisection
 * on doubles, which needs no tabulated coefficients and returns the value whose
 * cumulative probability is closest to p. Its accuracy is limited by how well
 * p itself is represented: for p close to 1 the absolute error of the quantile
 * grows as the spacing of doubles near p divided by the density.
 */
#ifndef NUMINA_STATISTICS_DISTRIBUTION_HPP
#define NUMINA_STATISTICS_DISTRIBUTION_HPP

#include <cmath>
#include <expected>
#include <numbers>

#include "numina/error.hpp"

namespace numina::statistics {

namespace detail {

/// Standard normal cumulative distribution, 0.5 erfc(-z / sqrt 2).
[[nodiscard]] inline double standard_normal_cdf(double z) noexcept {
    return 0.5 * std::erfc(-z / std::numbers::sqrt2);
}

} // namespace detail

/**
 * @brief Density of the normal distribution N(mu, sigma^2) at x.
 *
 * @param x Point, finite.
 * @param mu Mean, finite.
 * @param sigma Standard deviation, finite and strictly positive.
 * @return The density, or Error::non_finite_input / Error::invalid_option.
 */
[[nodiscard]] inline std::expected<double, Error> normal_pdf(double x, double mu = 0.0, double sigma = 1.0) {
    if (!std::isfinite(x) || !std::isfinite(mu)) {
        return std::unexpected(Error::non_finite_input);
    }
    if (!(std::isfinite(sigma) && sigma > 0.0)) {
        return std::unexpected(Error::invalid_option);
    }
    const double z = (x - mu) / sigma;
    return std::exp(-0.5 * z * z) / (sigma * std::sqrt(2.0 * std::numbers::pi));
}

/**
 * @brief Cumulative distribution of the normal distribution N(mu, sigma^2) at x.
 *
 * @param x Point, finite.
 * @param mu Mean, finite.
 * @param sigma Standard deviation, finite and strictly positive.
 * @return P(X <= x) in [0, 1], or Error::non_finite_input / Error::invalid_option.
 */
[[nodiscard]] inline std::expected<double, Error> normal_cdf(double x, double mu = 0.0, double sigma = 1.0) {
    if (!std::isfinite(x) || !std::isfinite(mu)) {
        return std::unexpected(Error::non_finite_input);
    }
    if (!(std::isfinite(sigma) && sigma > 0.0)) {
        return std::unexpected(Error::invalid_option);
    }
    return detail::standard_normal_cdf((x - mu) / sigma);
}

/**
 * @brief Quantile (inverse cumulative distribution) of N(mu, sigma^2).
 *
 * @param p Probability, strictly between 0 and 1. Other values give Error::invalid_option.
 * @param mu Mean, finite.
 * @param sigma Standard deviation, finite and strictly positive.
 * @return The x with P(X <= x) = p, or an error as for normal_cdf().
 */
[[nodiscard]] inline std::expected<double, Error> normal_quantile(double p, double mu = 0.0, double sigma = 1.0) {
    if (!(p > 0.0 && p < 1.0)) {
        return std::unexpected(Error::invalid_option);
    }
    if (!std::isfinite(mu)) {
        return std::unexpected(Error::non_finite_input);
    }
    if (!(std::isfinite(sigma) && sigma > 0.0)) {
        return std::unexpected(Error::invalid_option);
    }
    // For every p in (0, 1) representable as a double, the standard normal
    // quantile lies inside [-40, 40].
    double lo = -40.0;
    double hi = 40.0;
    for (int iter = 0; iter < 400; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) {
            break;
        }
        if (detail::standard_normal_cdf(mid) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return mu + sigma * 0.5 * (lo + hi);
}

} // namespace numina::statistics

#endif // NUMINA_STATISTICS_DISTRIBUTION_HPP
