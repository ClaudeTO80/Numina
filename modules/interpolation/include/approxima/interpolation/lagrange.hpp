/**
 * @file lagrange.hpp
 * @brief Barycentric Lagrange polynomial interpolation.
 */
#pragma once
#include <expected>
#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include "../kernels/barycentric.hpp"
#include <cmath>
#include <cstddef>
#include <vector>

namespace numina::approxima {

/**
 * @brief Global polynomial interpolant evaluated in barycentric form.
 *
 * Evaluation reports `ErrorCode::numerical_instability` instead of returning a
 * value whose rounding error estimate exceeds max_rounding_estimate. This covers
 * equispaced data with many samples, where the weights grow exponentially.
 *
 * Extrapolation::linear uses the tangent of the interpolating polynomial at the
 * end nodes, so it agrees with NewtonInterpolator on the same data.
 *
 * @tparam X Coordinate type (arithmetic).
 * @tparam Y Ordinate type (InterpolationOrdinate).
 */
template<Coordinate X, class Y>
requires InterpolationOrdinate<Y>
class BarycentricLagrange {
public:
    /** @brief Largest relative rounding error estimate accepted by evaluate(). */
    static constexpr double max_rounding_estimate = 1.0e-6;

    /**
     * @brief Builds the interpolant and its barycentric weights.
     * @param data Validated samples.
     * @param options Extrapolation policy.
     */
    explicit BarycentricLagrange(SampleSet<X,Y> data, EvaluationOptions options = {})
        : data_(std::move(data)), options_(options) {
        const auto& s = data_.samples();
        const std::size_t n = s.size();
        nodes_.resize(n);
        for (std::size_t i = 0; i < n; ++i) nodes_[i] = static_cast<double>(s[i].x);
        weights_.resize(n);
        kernels::barycentric_weights(nodes_.data(), n, weights_.data());

        const Y zero = s.front().y * 0.0;
        endpoint_slopes_ = {endpoint_slope(0, zero), endpoint_slope(n - 1, zero)};
    }

    /**
     * @brief Evaluates the interpolant at @p q.
     * @return The value, or an Error (invalid input, out of range, or numerical instability).
     */
    [[nodiscard]] Result<Y> evaluate(X q) const {
        const auto& s = data_.samples();
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
        if ((q<s.front().x || q>s.back().x) && options_.extrapolation==Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside interpolation domain"});
        if (options_.extrapolation==Extrapolation::clamp) {
            if (q<=s.front().x) return s.front().y;
            if (q>=s.back().x) return s.back().y;
        }
        if (options_.extrapolation==Extrapolation::linear) {
            if (q<s.front().x) return linear_tail(0, q);
            if (q>s.back().x) return linear_tail(s.size()-1, q);
        }
        for (std::size_t i = 0; i < s.size(); ++i)
            if (q == s[i].x) return s[i].y;

        const double qd = static_cast<double>(q);
        const std::size_t n = nodes_.size();
        // Written as a negated comparison so that NaN is also rejected.
        if (!(kernels::barycentric_rounding_estimate(nodes_.data(), weights_.data(), n, qd)
              <= max_rounding_estimate))
            return std::unexpected(Error{ErrorCode::numerical_instability,
                         "Barycentric evaluation is ill-conditioned at the query point"});

        double denominator = 0.0;
        Y numerator = s.front().y * 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double term = weights_[i] / (qd - nodes_[i]);
            numerator = numerator + s[i].y * term;
            denominator += term;
        }
        if (!std::isfinite(denominator) || denominator == 0.0)
            return std::unexpected(Error{ErrorCode::numerical_instability, "Barycentric denominator is singular"});
        Y result = numerator / denominator;
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Lagrange evaluation produced a non-finite value"});
        return result;
    }

private:
    /**
     * @brief Derivative of the interpolating polynomial at node @p k.
     *
     * p'(x_k) = sum_{j != k} (w_j / w_k) (y_j - y_k) / (x_k - x_j)
     */
    [[nodiscard]] Y endpoint_slope(std::size_t k, const Y& zero) const {
        const auto& s = data_.samples();
        Y slope = zero;
        for (std::size_t j = 0; j < s.size(); ++j) {
            if (j == k) continue;
            const double factor = (weights_[j] / weights_[k]) / (nodes_[k] - nodes_[j]);
            slope = slope + (s[j].y - s[k].y) * factor;
        }
        return slope;
    }

    /** @brief Linear continuation of the polynomial beyond endpoint @p k. */
    [[nodiscard]] Result<Y> linear_tail(std::size_t k, X q) const {
        const auto& s = data_.samples();
        const Y& slope = endpoint_slopes_[k == 0 ? 0 : 1];
        const Y value = s[k].y + slope * (static_cast<double>(q) - static_cast<double>(s[k].x));
        if (!detail::finite_value(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Lagrange linear extrapolation is not finite"});
        return value;
    }

    SampleSet<X,Y> data_; ///< Copy of the samples, owned by the interpolator.
    EvaluationOptions options_; ///< Evaluation options: extrapolation policy and related settings.
    std::vector<double> nodes_; ///< Interpolation nodes, the abscissae of the samples.
    std::vector<double> weights_; ///< Barycentric weights of the nodes.
    /// @brief Slopes at the two ends, used by the derivative evaluation.
    std::vector<Y> endpoint_slopes_;  // [0] left end, [1] right end
};

} // namespace numina::approxima
