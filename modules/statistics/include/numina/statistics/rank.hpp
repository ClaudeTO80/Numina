/**
 * @file rank.hpp
 * @brief Average ranks and Spearman rank correlation of two paired samples.
 *
 * Ties receive the average of the positions they occupy (fractional ranking),
 * so the Pearson coefficient of the ranks is the Spearman coefficient with the
 * tie correction built in. The simplified formula 1 - 6 sum d^2 / (n (n^2 - 1))
 * is valid only without ties and is not used here.
 */
#ifndef NUMINA_STATISTICS_RANK_HPP
#define NUMINA_STATISTICS_RANK_HPP

#include <algorithm>
#include <cstddef>
#include <expected>
#include <numeric>
#include <span>
#include <vector>

#include "numina/error.hpp"
#include "numina/statistics/correlation.hpp"
#include "numina/statistics/detail.hpp"

namespace numina::statistics {

/**
 * @brief Average (fractional) ranks of a sample, 1-based.
 *
 * Sorts the indices once, O(n log n). Every group of equal values receives the
 * mean of the positions it occupies, so the ranks sum to n(n+1)/2 whatever the ties.
 *
 * @param x Sample, at least one value, all finite.
 * @return A vector of the same length as x with the rank of each element.
 *         Error::empty_sample or Error::non_finite_input on invalid input.
 */
[[nodiscard]] inline std::expected<std::vector<double>, Error> average_ranks(std::span<const double> x) {
    if (auto ok = detail::check_count(x.size(), 1); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = detail::check_finite(x); !ok) {
        return std::unexpected(ok.error());
    }

    std::vector<std::size_t> order(x.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&x](std::size_t a, std::size_t b) { return x[a] < x[b]; });

    std::vector<double> ranks(x.size());
    std::size_t first = 0;
    while (first < order.size()) {
        std::size_t last = first;
        while (last + 1 < order.size() && x[order[last + 1]] == x[order[first]]) {
            ++last;
        }
        // Positions first..last (0-based) correspond to ranks first+1..last+1; their mean is:
        const double mean_rank = 0.5 * (static_cast<double>(first) + static_cast<double>(last)) + 1.0;
        for (std::size_t k = first; k <= last; ++k) {
            ranks[order[k]] = mean_rank;
        }
        first = last + 1;
    }
    return ranks;
}

/**
 * @brief Spearman rank correlation coefficient of two paired samples.
 *
 * Computed as the Pearson correlation of the average ranks of x and y, so it
 * matches scipy.stats.spearmanr with tied values.
 *
 * @param x First sample, at least two values.
 * @param y Second sample, same length as x.
 * @return rho in [-1, 1]; Error::dimension_mismatch if the lengths differ;
 *         Error::degenerate_sample if either sample is constant (all ranks equal);
 *         Error::insufficient_samples for fewer than two pairs.
 */
[[nodiscard]] inline std::expected<double, Error> spearman_correlation(std::span<const double> x,
                                                                       std::span<const double> y) {
    if (x.size() != y.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (auto ok = detail::check_count(x.size(), 2); !ok) {
        return std::unexpected(ok.error());
    }
    auto rx = average_ranks(x);
    if (!rx) {
        return std::unexpected(rx.error());
    }
    auto ry = average_ranks(y);
    if (!ry) {
        return std::unexpected(ry.error());
    }
    return pearson_correlation(*rx, *ry);
}

} // namespace numina::statistics

#endif // NUMINA_STATISTICS_RANK_HPP
