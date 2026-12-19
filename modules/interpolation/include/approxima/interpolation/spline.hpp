/**
 * @file spline.hpp
 * @brief Cubic spline interpolation with natural, clamped, not-a-knot or periodic boundaries.
 */
#pragma once
#include <expected>

#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include "../search/interval.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <optional>
#include <vector>

namespace numina::approxima {

// Piecewise cubic spline. Supports natural and clamped endpoint conditions.
// The tridiagonal system is solved using the Thomas algorithm; its matrix
// coefficients are scalar while the right-hand side may be vector/tensor-like.
/// Cubic spline interpolant of class \f$C^2\f$, with four boundary conditions.
/// @details On each cell the spline is cubic. With \f$h_i=x_{i+1}-x_i\f$ and the second
/// derivatives \f$M_i = S''(x_i)\f$, the cell formula is
/// \f[ S(x)= y_i + b_i\,dx + \tfrac{M_i}{2}dx^2 + \frac{M_{i+1}-M_i}{6h_i}dx^3,\qquad dx=x-x_i. \f]
/// The \f$M_i\f$ solve a tridiagonal system, with \f$\delta_i=(y_{i+1}-y_i)/h_i\f$:
/// \f[ h_{i-1}M_{i-1}+2(h_{i-1}+h_i)M_i+h_iM_{i+1}=6(\delta_i-\delta_{i-1}). \f]
/// The boundary condition closes the system: natural (\f$M_0=M_{n-1}=0\f$), clamped (prescribed
/// end slopes), not-a-knot (third derivative continuous at the second and penultimate nodes),
/// or periodic. The periodic case needs at least four samples, scalar ordinates and
/// \f$y_0=y_{n-1}\f$; it makes \f$S'\f$ and \f$S''\f$ agree at the two ends. The natural and clamped
/// systems are solved by the Thomas algorithm; the others by Gaussian elimination with partial pivoting.
/// @see SplineBoundary, SampleSet, EvaluationOptions
template<Coordinate X, class Y>
requires InterpolationOrdinate<Y>
class CubicSpline {
public:
    /// Builds the spline: assembles and solves the system for the second derivatives.
    /// @param data Validated samples, at least three for the chosen boundary.
    /// @param boundary Boundary condition; default natural.
    /// @param left_slope Required end slope for SplineBoundary::clamped, at the left end.
    /// @param right_slope Required end slope for SplineBoundary::clamped, at the right end.
    /// @param options Out-of-domain policy stored with the spline.
    /// @return The spline, or an Error (singular_system if the system is singular).
    static Result<CubicSpline> create(
        SampleSet<X, Y> data,
        SplineBoundary boundary = SplineBoundary::natural,
        std::optional<Y> left_slope = std::nullopt,
        std::optional<Y> right_slope = std::nullopt,
        EvaluationOptions options = {}) {

        if (boundary == SplineBoundary::clamped && (!left_slope || !right_slope))
            return std::unexpected(Error{ErrorCode::invalid_input, "Clamped spline requires both endpoint slopes"});
        if (boundary != SplineBoundary::clamped && (left_slope || right_slope))
            return std::unexpected(Error{ErrorCode::invalid_input, "Endpoint slopes are only valid for clamped splines"});

        CubicSpline spline(std::move(data), boundary, options);
        const auto& s = spline.data_.samples();
        const std::size_t n = s.size();
        std::vector<double> h(n - 1);
        for (std::size_t i = 0; i + 1 < n; ++i)
            h[i] = static_cast<double>(s[i + 1].x) - static_cast<double>(s[i].x);
        // Singularity is judged relative to the spacing scale of the system, so that
        // well-posed problems at small coordinate scales are not rejected.
        const double matrix_scale = *std::max_element(h.begin(), h.end());
        const double singular_tolerance = std::numeric_limits<double>::epsilon() * matrix_scale;

        if (boundary == SplineBoundary::not_a_knot && n < 4)
            return std::unexpected(Error{ErrorCode::invalid_input, "Not-a-knot spline requires at least four samples"});
        if (boundary == SplineBoundary::periodic) {
            if (n < 4)
                return std::unexpected(Error{ErrorCode::invalid_input, "Periodic spline requires at least four samples"});
            if constexpr (std::is_arithmetic_v<Y>) {
                if (s.front().y != s.back().y)
                    return std::unexpected(Error{ErrorCode::invalid_input, "Periodic spline requires exactly matching endpoint values"});
            } else {
                return std::unexpected(Error{ErrorCode::unsupported_operation,
                             "Periodic spline currently requires a scalar value type"});
            }
        }

        // Assemble the second-derivative system. The two non-tridiagonal
        // boundary variants use pivoted Gaussian elimination; the common
        // natural/clamped cases retain the O(n) Thomas solver below.
        std::vector<double> lower(n, 0.0), diagonal(n, 0.0), upper(n, 0.0);
        std::vector<Y> rhs(n, s.front().y * 0.0);
        const auto slope = [&](std::size_t i) { return (s[i + 1].y - s[i].y) / h[i]; };

        if (boundary == SplineBoundary::natural) {
            diagonal.front() = diagonal.back() = 1.0;
        } else if (boundary == SplineBoundary::clamped) {
            diagonal.front() = 2.0 * h.front();
            upper.front() = h.front();
            rhs.front() = (slope(0) - *left_slope) * 6.0;
            lower.back() = h.back();
            diagonal.back() = 2.0 * h.back();
            rhs.back() = (*right_slope - slope(n - 2)) * 6.0;
        }
        for (std::size_t i = 1; i + 1 < n; ++i) {
            lower[i] = h[i - 1];
            diagonal[i] = 2.0 * (h[i - 1] + h[i]);
            upper[i] = h[i];
            rhs[i] = (slope(i) - slope(i - 1)) * 6.0;
        }

        if (boundary == SplineBoundary::not_a_knot || boundary == SplineBoundary::periodic) {
            const std::size_t m = boundary == SplineBoundary::periodic ? n - 1 : n;
            std::vector<std::vector<double>> matrix(m, std::vector<double>(m, 0.0));
            std::vector<Y> values(m, s.front().y * 0.0);
            if (boundary == SplineBoundary::not_a_knot) {
                matrix[0][0] = -h[1]; matrix[0][1] = h[0] + h[1]; matrix[0][2] = -h[0];
                matrix[n-1][n-3] = -h[n-2];
                matrix[n-1][n-2] = h[n-3] + h[n-2];
                matrix[n-1][n-1] = -h[n-3];
                for (std::size_t i = 1; i + 1 < n; ++i) {
                    matrix[i][i-1] = h[i-1];
                    matrix[i][i] = 2.0 * (h[i-1] + h[i]);
                    matrix[i][i+1] = h[i];
                    values[i] = rhs[i];
                }
            } else {
                // Periodic system has n-1 independent second derivatives;
                // M[n-1] is identified with M[0].
                matrix[0][0] = 2.0 * (h[n-2] + h[0]);
                matrix[0][1] = h[0];
                matrix[0][m-1] = h[n-2];
                values[0] = (slope(0) - slope(n-2)) * 6.0;
                for (std::size_t i = 1; i < m; ++i) {
                    matrix[i][i-1] = h[i-1];
                    matrix[i][i] = 2.0 * (h[i-1] + h[i]);
                    if (i + 1 < m) matrix[i][i+1] = h[i];
                    else matrix[i][0] = h[i];
                    values[i] = (slope(i) - slope(i-1)) * 6.0;
                }
            }
            // Partial pivoting improves robustness for non-uniform grids.
            for (std::size_t col = 0; col < m; ++col) {
                std::size_t pivot = col;
                for (std::size_t row = col + 1; row < m; ++row)
                    if (std::abs(matrix[row][col]) > std::abs(matrix[pivot][col])) pivot = row;
                if (std::abs(matrix[pivot][col]) <= singular_tolerance)
                    return std::unexpected(Error{ErrorCode::singular_system, "Spline boundary system is singular"});
                if (pivot != col) { std::swap(matrix[pivot], matrix[col]); std::swap(values[pivot], values[col]); }
                for (std::size_t row = col + 1; row < m; ++row) {
                    const double factor = matrix[row][col] / matrix[col][col];
                    for (std::size_t j = col; j < m; ++j) matrix[row][j] -= factor * matrix[col][j];
                    values[row] = values[row] - values[col] * factor;
                }
            }
            std::vector<Y> solution(m, s.front().y * 0.0);
            for (std::size_t row = m; row-- > 0;) {
                Y value = values[row];
                for (std::size_t j = row + 1; j < m; ++j) value = value - solution[j] * matrix[row][j];
                solution[row] = value / matrix[row][row];
            }
            spline.second_ = std::move(solution);
            if (boundary == SplineBoundary::periodic) spline.second_.push_back(spline.second_.front());
        } else {
            // Thomas algorithm for natural and clamped systems.
            for (std::size_t i = 1; i < n; ++i) {
                if (std::abs(diagonal[i - 1]) <= singular_tolerance)
                    return std::unexpected(Error{ErrorCode::singular_system, "Spline tridiagonal system is singular"});
                const double factor = lower[i] / diagonal[i - 1];
                diagonal[i] -= factor * upper[i - 1];
                rhs[i] = rhs[i] - rhs[i - 1] * factor;
            }
            if (std::abs(diagonal.back()) <= singular_tolerance)
                return std::unexpected(Error{ErrorCode::singular_system, "Spline tridiagonal system is singular"});
            spline.second_.resize(n, s.front().y * 0.0);
            spline.second_.back() = rhs.back() / diagonal.back();
            for (std::size_t i = n - 1; i-- > 0;)
                spline.second_[i] = (rhs[i] - spline.second_[i + 1] * upper[i]) / diagonal[i];
        }
        spline.build_coefficients();
        return spline;
    }

    /// Value of the spline at q.
    [[nodiscard]] Result<Y> evaluate(X q) const {
        auto location = locate(q);
        if (!location) return std::unexpected(location.error());
        if (location.value().clamped) return *location.value().endpoint;
        const auto& samples = data_.samples();
        if (options_.extrapolation == Extrapolation::linear && q < samples.front().x) {
            const double dx = static_cast<double>(q) - static_cast<double>(samples.front().x);
            return samples.front().y + b_.front() * dx;
        }
        if (options_.extrapolation == Extrapolation::linear && q > samples.back().x) {
            const double h = static_cast<double>(samples.back().x) - static_cast<double>(samples[samples.size()-2].x);
            const Y slope = b_.back() + c_.back() * (2.0*h) + d_.back() * (3.0*h*h);
            const double dx = static_cast<double>(q) - static_cast<double>(samples.back().x);
            return samples.back().y + slope * dx;
        }
        const auto i = location.value().interval;
        const double dx = static_cast<double>(q) - static_cast<double>(data_[i].x);
        Y result = a_[i] + b_[i] * dx + c_[i] * (dx * dx) + d_[i] * (dx * dx * dx);
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Spline evaluation produced a non-finite value"});
        return result;
    }

    /// First derivative \f$S'(q)\f$.
    [[nodiscard]] Result<Y> derivative(X q) const {
        auto location = locate(q);
        if (!location) return std::unexpected(location.error());
        if (location.value().clamped) return data_[0].y * 0.0;
        const auto& samples = data_.samples();
        if (options_.extrapolation == Extrapolation::linear && q < samples.front().x) return b_.front();
        if (options_.extrapolation == Extrapolation::linear && q > samples.back().x) {
            const double h = static_cast<double>(samples.back().x) - static_cast<double>(samples[samples.size()-2].x);
            return b_.back() + c_.back() * (2.0*h) + d_.back() * (3.0*h*h);
        }
        const auto i = location.value().interval;
        const double dx = static_cast<double>(q) - static_cast<double>(data_[i].x);
        Y result = b_[i] + c_[i] * (2.0 * dx) + d_[i] * (3.0 * dx * dx);
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Spline derivative produced a non-finite value"});
        return result;
    }

    /// Second derivative \f$S''(q)\f$, linear on each cell and continuous across the nodes.
    [[nodiscard]] Result<Y> second_derivative(X q) const {
        auto location = locate(q);
        if (!location) return std::unexpected(location.error());
        if (location.value().clamped || (options_.extrapolation == Extrapolation::linear &&
            (q < data_[0].x || q > data_[data_.size()-1].x))) return data_[0].y * 0.0;
        const auto i = location.value().interval;
        const double dx = static_cast<double>(q) - static_cast<double>(data_[i].x);
        Y result = c_[i] * 2.0 + d_[i] * (6.0 * dx);
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Spline second derivative produced a non-finite value"});
        return result;
    }

    // Exact integral of the piecewise-cubic representation, including the
    // selected clamp/linear extrapolation policy outside the data domain.
    /// Exact integral of the cubic pieces over [a, b].
    /// @return The integral, oriented as integral(b, a) == -integral(a, b).
    [[nodiscard]] Result<Y> integral(X a, X b) const {
        if (!std::isfinite(static_cast<double>(a)) || !std::isfinite(static_cast<double>(b)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Integration limits must be finite"});
        if (a == b) return data_[0].y * 0.0;
        if (b < a) {
            auto reversed = integral(b, a);
            if (!reversed) return std::unexpected(reversed.error());
            return reversed.value() * -1.0;
        }
        const auto& samples = data_.samples();
        const double x0 = static_cast<double>(samples.front().x);
        const double xn = static_cast<double>(samples.back().x);
        double left = static_cast<double>(a);
        const double right = static_cast<double>(b);
        if (options_.extrapolation == Extrapolation::reject && (left < x0 || right > xn))
            return std::unexpected(Error{ErrorCode::out_of_range, "Integration interval is outside interpolation domain"});
        Y total = samples.front().y * 0.0;
        if (left < x0) {
            const double end = std::min(right, x0);
            if (options_.extrapolation == Extrapolation::clamp) total = total + samples.front().y * (end-left);
            else total = total + linear_tail_integral(false, left, end);
            left = end;
        }
        while (left < right && left < xn) {
            const auto i = search::interval(coordinates_, static_cast<X>(left));
            const double xl = std::max(left, static_cast<double>(samples[i].x));
            const double xr = std::min(right, static_cast<double>(samples[i+1].x));
            total = total + primitive(i, xr) - primitive(i, xl);
            left = xr;
        }
        if (left < right) {
            if (options_.extrapolation == Extrapolation::clamp) total = total + samples.back().y * (right-left);
            else total = total + linear_tail_integral(true, left, right);
        }
        if (!detail::finite_value(total))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Spline integral produced a non-finite value"});
        return total;
    }

    /// The samples the spline was built from.
    [[nodiscard]] const SampleSet<X, Y>& data() const noexcept { return data_; }
    /// Boundary condition the spline was built with.
    [[nodiscard]] SplineBoundary boundary() const noexcept { return boundary_; }

private:
    struct Location {
        std::size_t interval{}; ///< Interval index of a location, used by the evaluation.
        bool clamped{false}; ///< True if the query lies in the clamped tail (beyond an end of the range).
        std::optional<Y> endpoint; ///< Value of the nearest end sample, used when the query is clamped beyond the range.
    };

    /// @brief Builds the spline from validated samples and allocates the coefficient arrays.
    CubicSpline(SampleSet<X, Y> data, SplineBoundary boundary, EvaluationOptions options)
        : data_(std::move(data)), boundary_(boundary), options_(options) {
        const auto& s = data_.samples();
        const std::size_t n = s.size();
        a_.resize(n - 1); b_.resize(n - 1); c_.resize(n - 1); d_.resize(n - 1);
        // Coefficients are completed after the second-derivative system is solved.
    }

    /// @brief Value of the spline primitive (the antiderivative) on interval i, at offset x.
    [[nodiscard]] Y primitive(std::size_t i, double x) const {
        const double dx = x - static_cast<double>(data_[i].x);
        return a_[i] * dx + b_[i] * (dx*dx*0.5)
             + c_[i] * (dx*dx*dx/3.0) + d_[i] * (dx*dx*dx*dx/4.0);
    }

    /// @brief Integral of the linear extension of the spline beyond one end of the range.
    [[nodiscard]] Y linear_tail_integral(bool right, double from, double to) const {
        const auto& s = data_.samples();
        if (!right) {
            const double x0 = static_cast<double>(s.front().x);
            const double slope = b_.front();
            const double u0=from-x0, u1=to-x0;
            return s.front().y*(u1-u0)+slope*((u1*u1-u0*u0)*0.5);
        }
        const std::size_t i=s.size()-2;
        const double h=static_cast<double>(s.back().x)-static_cast<double>(s[i].x);
        const Y slope=b_.back()+c_.back()*(2.0*h)+d_.back()*(3.0*h*h);
        const double xN=static_cast<double>(s.back().x);
        const double u0=from-xN, u1=to-xN;
        return s.back().y*(u1-u0)+slope*((u1*u1-u0*u0)*0.5);
    }

    /// @brief Computes the cubic coefficients of every interval from the second derivatives.
    void build_coefficients() {
        const auto& s = data_.samples();
        for (std::size_t i = 0; i + 1 < s.size(); ++i) {
            const double h = static_cast<double>(s[i + 1].x) - static_cast<double>(s[i].x);
            a_[i] = s[i].y;
            b_[i] = (s[i + 1].y - s[i].y) / h
                  - (second_[i] * 2.0 + second_[i + 1]) * (h / 6.0);
            c_[i] = second_[i] * 0.5;
            d_[i] = (second_[i + 1] - second_[i]) / (6.0 * h);
        }
    }

    /// @brief Locates the query: the interval, and whether it lies in a clamped tail.
    [[nodiscard]] Result<Location> locate(X q) const {
        const auto& s = data_.samples();
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
        if ((q < s.front().x || q > s.back().x) && options_.extrapolation == Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside interpolation domain"});
        if (options_.extrapolation == Extrapolation::clamp) {
            if (q < s.front().x) return Location{0, true, s.front().y};
            if (q > s.back().x) return Location{s.size() - 2, true, s.back().y};
        }
        return Location{search::interval(coordinates_, q), false, std::nullopt};
    }

    SampleSet<X, Y> data_; ///< Copy of the samples, owned by the interpolator.
    SplineBoundary boundary_; ///< Boundary condition selected for the spline.
    EvaluationOptions options_; ///< Evaluation options: extrapolation policy and related settings.
    std::vector<Y> second_; ///< Second derivatives at the samples.
    std::vector<Y> a_;      ///< Constant coefficient of each interval.
    std::vector<Y> b_;      ///< Linear coefficient of each interval.
    std::vector<Y> c_;      ///< Quadratic coefficient of each interval.
    std::vector<Y> d_;      ///< Cubic coefficient of each interval.
    /// @brief Abscissae of the samples, cached for the interval search.
    std::vector<X> coordinates_ = [&] {
        std::vector<X> result;
        result.reserve(data_.size());
        for (const auto& p : data_.samples()) result.push_back(p.x);
        return result;
    }();
};

} // namespace numina::approxima
