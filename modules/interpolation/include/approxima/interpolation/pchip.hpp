/**
 * @file pchip.hpp
 * @brief Monotone piecewise cubic Hermite interpolation (PCHIP).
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

// Shape-preserving piecewise cubic Hermite interpolation (PCHIP).
// This implementation intentionally targets scalar arithmetic ordinates:
// monotonicity requires an ordering operation on the dependent variable.
template<Coordinate X, std::floating_point Y>
/// Shape-preserving piecewise cubic Hermite interpolation (PCHIP, Fritsch-Carlson type).
/// @details On a cell of width \f$h\f$ with \f$t=(q-x_i)/h\f$ and nodal slopes \f$m_i\f$, \f$m_{i+1}\f$:
/// \f[ f(q) = h_{00}(t)\,y_i + h\,h_{10}(t)\,m_i + h_{01}(t)\,y_{i+1} + h\,h_{11}(t)\,m_{i+1}, \f]
/// with the cubic Hermite basis \f$h_{00}=2t^3-3t^2+1\f$, \f$h_{10}=t^3-2t^2+t\f$,
/// \f$h_{01}=-2t^3+3t^2\f$, \f$h_{11}=t^3-t^2\f$.
/// Slopes come from the secants \f$\delta_i=(y_{i+1}-y_i)/h_i\f$. Interior slopes are the
/// weighted harmonic mean of the two neighbouring secants (Fritsch-Butland), and zero where
/// the secant changes sign or is zero, so the interpolant is monotone where the data are.
/// The endpoint slope is the three-point formula
/// \f$m_0=\frac{(2h_0+h_1)\delta_0-h_0\delta_1}{h_0+h_1}\f$, limited to keep the shape.
/// @see SampleSet, EvaluationOptions
class PchipInterpolator {
public:
    /// Computes the secants and the nodal slopes at construction.
    /// @param data Validated samples, at least two.
    /// @param options Out-of-domain policy.
    explicit PchipInterpolator(SampleSet<X, Y> data, EvaluationOptions options = {})
        : data_(std::move(data)), options_(options) {
        const auto& s = data_.samples();
        const std::size_t n = s.size();
        h_.resize(n - 1);
        delta_.resize(n - 1);
        slopes_.resize(n);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            h_[i] = static_cast<double>(s[i + 1].x) - static_cast<double>(s[i].x);
            delta_[i] = (static_cast<double>(s[i + 1].y) - static_cast<double>(s[i].y)) / h_[i];
        }
        if (n == 2) {
            slopes_[0] = slopes_[1] = delta_[0];
            return;
        }
        slopes_.front() = endpoint_slope(h_[0], h_[1], delta_[0], delta_[1]);
        slopes_.back() = endpoint_slope(h_[n - 2], h_[n - 3], delta_[n - 2], delta_[n - 3]);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double left = delta_[i - 1];
            const double right = delta_[i];
            if (left == 0.0 || right == 0.0 || std::signbit(left) != std::signbit(right)) {
                slopes_[i] = 0.0;
            } else {
                // Weighted harmonic mean of the neighbouring secants (Fritsch-Butland),
                // with weights w1 and w2 normalised by the larger interval.
                const double h_scale = std::max(h_[i], h_[i - 1]);
                const double w1 = 2.0 * (h_[i] / h_scale) + h_[i - 1] / h_scale;
                const double w2 = (h_[i] / h_scale) + 2.0 * (h_[i - 1] / h_scale);
                const double harmonic = (w1 + w2) / (w1 / std::abs(left) + w2 / std::abs(right));
                slopes_[i] = std::copysign(harmonic, left);
            }
        }
    }

    /// Value at q, by the cubic Hermite formula on the cell that contains q.
    /// @return The value, or an Error.
    [[nodiscard]] Result<Y> evaluate(X q) const {
        auto checked = check_query(q);
        if (!checked) return std::unexpected(checked.error());
        const auto& s = data_.samples();
        if (q < s.front().x) {
            if (options_.extrapolation == Extrapolation::clamp) return s.front().y;
            const Y result = static_cast<Y>(static_cast<double>(s.front().y) + slopes_.front() * dx(q, s.front().x));
            if (!std::isfinite(static_cast<double>(result)))
                return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP extrapolation produced a non-finite value"});
            return result;
        }
        if (q > s.back().x) {
            if (options_.extrapolation == Extrapolation::clamp) return s.back().y;
            const Y result = static_cast<Y>(static_cast<double>(s.back().y) + slopes_.back() * dx(q, s.back().x));
            if (!std::isfinite(static_cast<double>(result)))
                return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP extrapolation produced a non-finite value"});
            return result;
        }
        if (q == s.back().x) return s.back().y;
        const std::size_t i = interval(q);
        const double t = dx(q, s[i].x) / h_[i];
        const double t2 = t * t, t3 = t2 * t;
        const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const double h10 = t3 - 2.0 * t2 + t;
        const double h01 = -2.0 * t3 + 3.0 * t2;
        const double h11 = t3 - t2;
        const Y result = static_cast<Y>(h00 * static_cast<double>(s[i].y)
            + h10 * h_[i] * slopes_[i]
            + h01 * static_cast<double>(s[i + 1].y)
            + h11 * h_[i] * slopes_[i + 1]);
        if (!std::isfinite(static_cast<double>(result)))
            return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP evaluation produced a non-finite value"});
        return result;
    }

    /// Derivative at q: the derivative of the Hermite cubic.
    [[nodiscard]] Result<double> derivative(X q) const {
        auto checked = check_query(q);
        if (!checked) return std::unexpected(checked.error());
        const auto& s = data_.samples();
        if (q < s.front().x) {
            const double result = options_.extrapolation == Extrapolation::clamp ? 0.0 : slopes_.front();
            if (!std::isfinite(result)) return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP endpoint derivative is not finite"});
            return result;
        }
        if (q > s.back().x) {
            const double result = options_.extrapolation == Extrapolation::clamp ? 0.0 : slopes_.back();
            if (!std::isfinite(result)) return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP endpoint derivative is not finite"});
            return result;
        }
        if (q == s.back().x) {
            if (!std::isfinite(slopes_.back())) return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP endpoint derivative is not finite"});
            return slopes_.back();
        }
        const std::size_t i = interval(q);
        const double t = dx(q, s[i].x) / h_[i];
        const double t2 = t * t;
        const double result = ((6.0 * t2 - 6.0 * t) * static_cast<double>(s[i].y)
            + (3.0 * t2 - 4.0 * t + 1.0) * h_[i] * slopes_[i]
            + (-6.0 * t2 + 6.0 * t) * static_cast<double>(s[i + 1].y)
            + (3.0 * t2 - 2.0 * t) * h_[i] * slopes_[i + 1]) / h_[i];
        if (!std::isfinite(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP derivative produced a non-finite value"});
        return result;
    }

    // Exact integral of the piecewise-cubic Hermite representation.
    // Outside the sample domain, honor the configured reject/clamp/linear policy.
    /// Exact integral of the Hermite cubic over [a, b], summed cell by cell.
    /// @return The integral with orientation: integral(b, a) == -integral(a, b).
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
            return std::unexpected(Error{ErrorCode::numerical_instability,"PCHIP integral produced a non-finite value"});
        return total;
    }

    /// The samples the interpolant was built from.
    [[nodiscard]] const SampleSet<X, Y>& data() const noexcept { return data_; }
    /// The slope \f$m_i\f$ at each node, as computed at construction.
    [[nodiscard]] const std::vector<double>& nodal_slopes() const noexcept { return slopes_; }

private:
    /// @brief Cubic coefficients of the polynomial on interval i.
    [[nodiscard]] std::array<double, 4> coefficients(std::size_t i) const {
        const auto& s = data_.samples();
        const double y0 = static_cast<double>(s[i].y);
        const double y1 = static_cast<double>(s[i + 1].y);
        const double hm0 = h_[i] * slopes_[i];
        const double hm1 = h_[i] * slopes_[i + 1];
        return {y0, hm0, 3.0 * (y1-y0) - 2.0*hm0 - hm1,
                2.0*(y0-y1) + hm0 + hm1};
    }

    /// @brief Difference of two abscissae, as a double.
    static double dx(X a, X b) { return static_cast<double>(a) - static_cast<double>(b); }
    /// @brief Endpoint slope, from the two adjacent interval lengths and secants, that keeps the interpolant monotone.
    static double endpoint_slope(double h0, double h1, double d0, double d1) {
        // Scale interval lengths before forming the weighted expression. This
        // avoids overflowing 2*h0+h1 when coordinates are large but valid.
        const double scale = std::max(h0, h1);
        const double a = h0 / scale;
        const double b = h1 / scale;
        double m = ((2.0 * a + b) * d0 - a * d1) / (a + b);
        if (m == 0.0 || d0 == 0.0 || std::signbit(m) != std::signbit(d0)) return 0.0;
        if (std::signbit(d0) != std::signbit(d1) && std::abs(m) > 3.0 * std::abs(d0))
            m = 3.0 * d0;
        return m;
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
    std::vector<double> h_;      ///< Interval lengths.
    std::vector<double> delta_;  ///< Secant slopes of the intervals.
    std::vector<double> slopes_; ///< Slope at each sample (PCHIP estimate).
};

} // namespace numina::approxima
