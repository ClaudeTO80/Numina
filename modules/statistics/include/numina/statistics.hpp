/**
 * @file statistics.hpp
 * @brief Umbrella header for the Numina statistics module.
 *
 * - statistics/descriptive.hpp: mean, variance, standard deviation, quantiles,
 *   median, skewness, excess kurtosis and describe().
 * - statistics/correlation.hpp: covariance and Pearson correlation.
 * - statistics/rank.hpp: average ranks and Spearman rank correlation.
 * - statistics/regression.hpp: least squares straight line with standard errors.
 * - statistics/distribution.hpp: normal density, cumulative distribution and quantile.
 *
 * Header-only. Failures are reported with std::expected<T, numina::Error>.
 */
#ifndef NUMINA_STATISTICS_HPP
#define NUMINA_STATISTICS_HPP

#include "numina/statistics/correlation.hpp"
#include "numina/statistics/rank.hpp"
#include "numina/statistics/descriptive.hpp"
#include "numina/statistics/distribution.hpp"
#include "numina/statistics/regression.hpp"

#endif // NUMINA_STATISTICS_HPP
