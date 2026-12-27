/**
 * @file regression.hpp
 * @brief Ordinary least squares fit of a straight line y = intercept + slope * x.
 *
 * The fit is computed from centred sums, so it is stable for data with a large
 * offset. Standard errors use the residual variance with n - 2 degrees of
 * freedom and assume the usual linear-model hypotheses (independent errors
 * with constant variance). They are not valid for correlated or heteroscedastic
 * data, and the module does not compute p-values or confidence intervals.
 */
#ifndef NUMINA_STATISTICS_REGRESSION_HPP
#define NUMINA_STATISTICS_REGRESSION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#include "numina/error.hpp"
#include "numina/statistics/detail.hpp"

namespace numina::statistics {

/**
 * @brief Result of a simple linear regression.
 */
struct LinearFit {
    /// Number of (x, y) pairs used.
    std::size_t count;
    /// Estimated slope.
    double slope;
    /// Estimated intercept, the value of y at x = 0.
    double intercept;
    /// Coefficient of determination, 1 - SSE / SST, in [0, 1].
    double r_squared;
    /// Standard error of the slope.
    double slope_stderr;
    /// Standard error of the intercept.
    double intercept_stderr;
    /// Residual standard deviation, sqrt(SSE / (n - 2)).
    double residual_stddev;
};

/**
 * @brief Least squares straight line through paired samples.
 *
 * @param x Independent variable, at least three pairs (the residual variance needs n - 2 > 0).
 * @param y Dependent variable, same length as x.
 * @return The fit; Error::dimension_mismatch if the lengths differ;
 *         Error::degenerate_sample if x or y is constant; Error::insufficient_samples
 *         for fewer than three pairs; Error::non_finite_input for NaN or infinite data.
 */
[[nodiscard]] inline std::expected<LinearFit, Error> linear_fit(std::span<const double> x,
                                                                std::span<const double> y) {
    if (x.size() != y.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (auto ok = detail::check_count(x.size(), 3); !ok) {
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

    detail::CompensatedSum sxx;
    detail::CompensatedSum sxy;
    detail::CompensatedSum syy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxx.add(dx * dx);
        sxy.add(dx * dy);
        syy.add(dy * dy);
    }
    const double s_xx = sxx.value();
    const double s_xy = sxy.value();
    const double s_yy = syy.value();
    if (s_xx <= 0.0 || s_yy <= 0.0) {
        return std::unexpected(Error::degenerate_sample);
    }

    const double slope = s_xy / s_xx;
    const double intercept = my - slope * mx;

    // Residuals are formed explicitly: SSE = syy - slope * sxy would lose
    // accuracy when the fit is nearly perfect.
    detail::CompensatedSum sse;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double e = (y[i] - my) - slope * (x[i] - mx);
        sse.add(e * e);
    }
    const double sse_value = sse.value();
    const double dof = n - 2.0;
    const double residual_var = sse_value / dof;

    LinearFit fit{};
    fit.count = x.size();
    fit.slope = slope;
    fit.intercept = intercept;
    fit.r_squared = std::clamp(1.0 - sse_value / s_yy, 0.0, 1.0);
    fit.slope_stderr = std::sqrt(residual_var / s_xx);
    fit.intercept_stderr = std::sqrt(residual_var * (1.0 / n + mx * mx / s_xx));
    fit.residual_stddev = std::sqrt(residual_var);
    return fit;
}

} // namespace numina::statistics

#endif // NUMINA_STATISTICS_REGRESSION_HPP
