/**
 * @file akima.hpp
 * @brief Akima cubic interpolation: C1 piecewise cubic that avoids overshoot near outliers.
 */
#pragma once
#include <expected>

#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace numina::approxima {

// Akima's local piecewise-cubic interpolant. Scalar ordinates are used because
// the slope weighting is based on absolute differences between scalar secants.
template<Coordinate X, std::floating_point Y>
/// Akima interpolation: local piecewise cubic with reduced oscillation (Akima, 1970).
/// @details Secants \f$\delta_i\f$ are extended by two values at each end, by linear extrapolation.
/// The slope at node i is the weighted average
/// \f[ m_i = \frac{|\delta_{i+1}-\delta_i|\,\delta_{i-1} + |\delta_{i-1}-\delta_{i-2}|\,\delta_i}
///              {|\delta_{i+1}-\delta_i| + |\delta_{i-1}-\delta_{i-2}|}, \f]
/// and the cell is the cubic Hermite interpolant with those slopes. When both weights vanish, the
/// slope is the mean of the two adjacent secants. The weights damp the effect of a jump in the
/// secants, so the curve flattens near outliers instead of overshooting.
/// @see PchipInterpolator, SampleSet
class AkimaInterpolator {
public:
    /// Computes the nodal slopes at construction.
    /// @param data Validated samples, at least two.
    /// @param options Out-of-domain policy.
    explicit AkimaInterpolator(SampleSet<X, Y> data, EvaluationOptions options = {})
        : data_(std::move(data)), options_(options) {
        const auto& s = data_.samples();
        const std::size_t n = s.size();
        h_.resize(n - 1);
        secants_.resize(n - 1);
        slopes_.resize(n);

        for (std::size_t i = 0; i + 1 < n; ++i) {
            h_[i] = static_cast<double>(s[i + 1].x) - static_cast<double>(s[i].x);
            secants_[i] = (static_cast<double>(s[i + 1].y) - static_cast<double>(s[i].y)) / h_[i];
        }

        if (n == 2) {
            slopes_[0] = slopes_[1] = secants_[0];
            return;
        }

        // Extend the secant sequence by linear extrapolation at both ends.
        // This gives a well-defined Akima estimate also for 3- and 4-point sets.
        std::vector<double> extended(n + 3);
        for (std::size_t i = 0; i < n - 1; ++i) extended[i + 2] = secants_[i];
        extended[1] = 2.0 * extended[2] - extended[3];
        extended[0] = 2.0 * extended[1] - extended[2];
        extended[n + 1] = 2.0 * extended[n] - extended[n - 1];
        extended[n + 2] = 2.0 * extended[n + 1] - extended[n];

        for (std::size_t i = 0; i < n; ++i) {
            const double w_left = std::abs(extended[i + 3] - extended[i + 2]);
            const double w_right = std::abs(extended[i + 1] - extended[i]);
            const double denominator = w_left + w_right;
            if (denominator > 0.0) {
                slopes_[i] = (w_left * extended[i + 1] + w_right * extended[i + 2]) / denominator;
            } else {
                slopes_[i] = 0.5 * (extended[i + 1] + extended[i + 2]);
            }
        }
    }

    /// Value at q, by the cubic Hermite formula on the cell that contains q.
    [[nodiscard]] Result<Y> evaluate(X q) const {
        auto checked = check_query(q);
        if (!checked) return std::unexpected(checked.error());
        const auto& s = data_.samples();
        if (q < s.front().x) {
            if (options_.extrapolation == Extrapolation::clamp) return s.front().y;
            return linear_extension(s.front(), slopes_.front(), q);
        }
        if (q > s.back().x) {
            if (options_.extrapolation == Extrapolation::clamp) return s.back().y;
            return linear_extension(s.back(), slopes_.back(), q);
        }
        if (q == s.back().x) return s.back().y;
        const std::size_t i = interval(q);
        const auto c = coefficients(i);
        const double t = dx(q, s[i].x) / h_[i];
        const Y result = static_cast<Y>(((c[3] * t + c[2]) * t + c[1]) * t + c[0]);
        if (!std::isfinite(static_cast<double>(result)))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Akima evaluation produced a non-finite value"});
        return result;
    }

    /// First derivative at q.
    [[nodiscard]] Result<double> derivative(X q) const {
        auto checked = check_query(q);
        if (!checked) return std::unexpected(checked.error());
        const auto& s = data_.samples();
        if (q < s.front().x)
            return options_.extrapolation == Extrapolation::clamp ? 0.0 : slopes_.front();
        if (q > s.back().x)
            return options_.extrapolation == Extrapolation::clamp ? 0.0 : slopes_.back();
        const std::size_t i = q == s.back().x ? s.size() - 2 : interval(q);
        const auto c = coefficients(i);
        const double t = dx(q, s[i].x) / h_[i];
        const double result = (c[1] + 2.0 * c[2] * t + 3.0 * c[3] * t * t) / h_[i];
        if (!std::isfinite(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Akima derivative produced a non-finite value"});
        return result;
    }

    // The second derivative is piecewise-defined and may jump at knots.
    /// Second derivative at q, from the cubic on the cell (piecewise linear, discontinuous at nodes).
    [[nodiscard]] Result<double> second_derivative(X q) const {
        auto checked = check_query(q);
        if (!checked) return std::unexpected(checked.error());
        const auto& s = data_.samples();
        if (q < s.front().x || q > s.back().x) return 0.0;
        const std::size_t i = q == s.back().x ? s.size() - 2 : interval(q);
        const auto c = coefficients(i);
        const double t = dx(q, s[i].x) / h_[i];
        const double result = (2.0 * c[2] + 6.0 * c[3] * t) / (h_[i] * h_[i]);
        if (!std::isfinite(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Akima second derivative produced a non-finite value"});
        return result;
    }

    // Exact integral of the piecewise-cubic Hermite representation.
    // Outside the sample domain, honor the configured reject/clamp/linear policy.
    /// Exact integral over [a, b], summed cell by cell.
    [[nodiscard]] Result<double> integral(X a, X b) const {
        const double da = static_cast<double>(a), db = static_cast<double>(b);
        if (!std::isfinite(da) || !std::isfinite(db))
            return std::unexpected(Error{ErrorCode::invalid_input, "Integration limits must be finite"});
        if (da == db) return 0.0;
        if (db < da) {
            auto reversed = integral(b, a);
            if (!reversed) return std::unexpected(reversed.error());
            return -reversed.value();
        }
        const auto& samples = data_.samples();
        const double x0 = static_cast<double>(samples.front().x);
        const double xn = static_cast<double>(samples.back().x);
        if (options_.extrapolation == Extrapolation::reject && (da < x0 || db > xn))
            return std::unexpected(Error{ErrorCode::out_of_range, "Integration interval is outside interpolation domain"});

        double total = 0.0;
        double left = da;
        if (left < x0) {
            const double end = std::min(db, x0);
            if (options_.extrapolation == Extrapolation::clamp) total += static_cast<double>(samples.front().y) * (end-left);
            else {
                const double u0 = left-x0, u1 = end-x0;
                total += static_cast<double>(samples.front().y)*(u1-u0)
                       + slopes_.front()*0.5*(u1*u1-u0*u0);
            }
            left = end;
        }
        while (left < db && left < xn) {
            const std::size_t i = interval(static_cast<X>(left));
            const double h = h_[i];
            const double xl = std::max(left, static_cast<double>(samples[i].x));
            const double xr = std::min(db, static_cast<double>(samples[i+1].x));
            const auto c = coefficients(i); // polynomial in t=(x-x_i)/h
            const double t0 = (xl-static_cast<double>(samples[i].x))/h;
            const double t1 = (xr-static_cast<double>(samples[i].x))/h;
            auto primitive = [&](double t) {
                return h*(c[0]*t + c[1]*t*t/2.0 + c[2]*t*t*t/3.0 + c[3]*t*t*t*t/4.0);
            };
            total += primitive(t1)-primitive(t0);
            left = xr;
        }
        if (left < db) {
            if (options_.extrapolation == Extrapolation::clamp) total += static_cast<double>(samples.back().y)*(db-left);
            else {
                const std::size_t i = samples.size()-2;
                const double h = h_[i];
                const auto c = coefficients(i);
                    const double end_value = static_cast<double>(samples.back().y);
                const double end_slope = (c[1]+2.0*c[2]+3.0*c[3])/h;
                const double u0=left-xn, u1=db-xn;
                total += end_value*(u1-u0)+end_slope*0.5*(u1*u1-u0*u0);
            }
        }
        if (!std::isfinite(total))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Akima integral produced a non-finite value"});
        return total;
    }

    /// The samples the interpolant was built from.
    [[nodiscard]] const SampleSet<X, Y>& data() const noexcept { return data_; }
    /// The Akima slope at each node.
    [[nodiscard]] const std::vector<double>& nodal_slopes() const noexcept { return slopes_; }

private:
    /** @brief Linear continuation of the cubic from end sample @p end with slope @p slope. */
    [[nodiscard]] Result<Y> linear_extension(const Sample<X, Y>& end, double slope, X q) const {
        const Y value = static_cast<Y>(static_cast<double>(end.y) + slope * dx(q, end.x));
        if (!std::isfinite(static_cast<double>(value)))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Akima extrapolation produced a non-finite value"});
        return value;
    }

    /// @brief Difference of two abscissae, as a double.
    [[nodiscard]] static double dx(X a, X b) {
        return static_cast<double>(a) - static_cast<double>(b);
    }

    /// @brief Cubic coefficients of the polynomial on interval i.
    [[nodiscard]] std::array<double, 4> coefficients(std::size_t i) const {
        const auto& s = data_.samples();
        const double y0 = static_cast<double>(s[i].y);
        const double y1 = static_cast<double>(s[i + 1].y);
        const double hm0 = h_[i] * slopes_[i];
        const double hm1 = h_[i] * slopes_[i + 1];
        return {y0, hm0, 3.0 * (y1 - y0) - 2.0 * hm0 - hm1,
                2.0 * (y0 - y1) + hm0 + hm1};
    }

    /// @brief Checks that the query is finite and, under the reject policy, inside the domain.
    [[nodiscard]] Result<bool> check_query(X q) const {
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
        const auto& s = data_.samples();
        if ((q < s.front().x || q > s.back().x) && options_.extrapolation == Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside interpolation domain"});
        return true;
    }

    /// @brief Index of the interval that contains the query.
    [[nodiscard]] std::size_t interval(X q) const {
        const auto& s = data_.samples();
        auto it = std::upper_bound(s.begin(), s.end(), q,
            [](X value, const auto& sample) { return value < sample.x; });
        return it == s.begin() ? 0 : static_cast<std::size_t>(it - s.begin() - 1);
    }

    SampleSet<X, Y> data_; ///< Copy of the samples, owned by the interpolator.
    EvaluationOptions options_; ///< Evaluation options: extrapolation policy and related settings.
    std::vector<double> h_;       ///< Interval lengths.
    std::vector<double> secants_; ///< Secant slopes of the intervals.
    std::vector<double> slopes_;  ///< Slope at each sample (Akima estimate).
};

} // namespace numina::approxima
