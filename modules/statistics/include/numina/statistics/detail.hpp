/**
 * @file detail.hpp
 * @brief Internal helpers of the statistics module: input validation and compensated summation.
 *
 * Nothing here is part of the public API. The accumulator uses Neumaier's
 * variant of Kahan summation, so that sums of many terms of mixed magnitude
 * keep their accuracy close to that of a single rounding.
 */
#ifndef NUMINA_STATISTICS_DETAIL_HPP
#define NUMINA_STATISTICS_DETAIL_HPP

#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#include "numina/error.hpp"

namespace numina::statistics::detail {

/**
 * @brief Neumaier compensated accumulator for doubles.
 */
class CompensatedSum {
public:
    /// @brief Adds one term to the running sum.
    void add(double v) noexcept {
        const double t = sum_ + v;
        if (std::abs(sum_) >= std::abs(v)) {
            compensation_ += (sum_ - t) + v;
        } else {
            compensation_ += (v - t) + sum_;
        }
        sum_ = t;
    }

    /// @brief Returns the compensated total of the terms added so far.
    [[nodiscard]] double value() const noexcept { return sum_ + compensation_; }

private:
    double sum_ = 0.0;
    double compensation_ = 0.0;
};

/**
 * @brief Checks that every value is finite.
 * @param x Values to check.
 * @return Nothing on success, Error::non_finite_input otherwise.
 */
[[nodiscard]] inline std::expected<void, Error> check_finite(std::span<const double> x) {
    for (const double v : x) {
        if (!std::isfinite(v)) {
            return std::unexpected(Error::non_finite_input);
        }
    }
    return {};
}

/**
 * @brief Checks that a sample has at least `minimum` values.
 * @param count Number of values available.
 * @param minimum Number of values the statistic needs.
 * @return Nothing on success, Error::empty_sample when count is 0,
 *         Error::insufficient_samples when count is below the minimum.
 */
[[nodiscard]] inline std::expected<void, Error> check_count(std::size_t count, std::size_t minimum) {
    if (count == 0) {
        return std::unexpected(Error::empty_sample);
    }
    if (count < minimum) {
        return std::unexpected(Error::insufficient_samples);
    }
    return {};
}

} // namespace numina::statistics::detail

#endif // NUMINA_STATISTICS_DETAIL_HPP
