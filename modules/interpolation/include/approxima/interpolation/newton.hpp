/**
 * @file newton.hpp
 * @brief Newton divided-difference interpolating polynomial.
 */
#pragma once
#include <expected>

#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include <cmath>
#include <vector>

namespace numina::approxima {

/// Newton form of the interpolating polynomial, from divided differences.
/// @details The unique polynomial of degree at most \f$n-1\f$ through the \f$n\f$ samples is
/// \f[ p(q) = \sum_{k=0}^{n-1} c_k \prod_{j=0}^{k-1}(q-x_j), \qquad c_k = f[x_0,\ldots,x_k], \f]
/// with the divided differences computed in place by
/// \f$f[x_i,\ldots,x_{i+k}]=\dfrac{f[x_{i+1},\ldots,x_{i+k}]-f[x_i,\ldots,x_{i+k-1}]}{x_{i+k}-x_i}\f$.
/// Evaluation uses Horner form on the Newton basis. This is a global polynomial: it is exact at
/// the nodes but can oscillate between them for many samples. Prefer splines or PCHIP for large n.
/// @see SampleSet, EvaluationOptions
template<Coordinate X, class Y>
requires InterpolationOrdinate<Y>
class NewtonInterpolator {
public:
    /// Computes the divided differences once, at construction, in O(n^2) operations.
    /// @param data Validated samples.
    /// @param options Out-of-domain policy (see EvaluationOptions).
    explicit NewtonInterpolator(SampleSet<X, Y> data, EvaluationOptions options = {})
        : data_(std::move(data)), options_(options) {
        const auto& samples = data_.samples();
        coefficients_.reserve(samples.size());
        for (const auto& sample : samples) coefficients_.push_back(sample.y);

        // In-place divided differences. coefficients_[k] becomes f[x0,...,xk].
        for (std::size_t order = 1; order < coefficients_.size(); ++order) {
            for (std::size_t i = coefficients_.size() - 1; i >= order; --i) {
                const double denominator = static_cast<double>(samples[i].x)
                                         - static_cast<double>(samples[i - order].x);
                coefficients_[i] = (coefficients_[i] - coefficients_[i - 1]) / denominator;
                if (i == order) break; // avoid unsigned underflow
            }
        }
    }

    /// Value of the polynomial at q, by Horner evaluation in O(n).
    /// @return The value, or an Error.
    [[nodiscard]] Result<Y> evaluate(X q) const {
        const auto& s = data_.samples();
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
        if (outside(q) && options_.extrapolation == Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside interpolation domain"});
        if (options_.extrapolation == Extrapolation::clamp) {
            if (q <= s.front().x) return s.front().y;
            if (q >= s.back().x) return s.back().y;
        }
        if (options_.extrapolation == Extrapolation::linear && q < s.front().x) {
            auto slope = derivative_unchecked(s.front().x);
            return s.front().y + slope * (static_cast<double>(q) - static_cast<double>(s.front().x));
        }
        if (options_.extrapolation == Extrapolation::linear && q > s.back().x) {
            auto slope = derivative_unchecked(s.back().x);
            return s.back().y + slope * (static_cast<double>(q) - static_cast<double>(s.back().x));
        }
        Y result = evaluate_unchecked(q);
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Newton evaluation produced a non-finite value"});
        return result;
    }

    /// Derivative of the polynomial at q, from the same Newton basis.
    [[nodiscard]] Result<Y> derivative(X q) const {
        const auto& s = data_.samples();
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
        if (outside(q) && options_.extrapolation == Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside interpolation domain"});
        if (options_.extrapolation == Extrapolation::clamp && (q < s.front().x || q > s.back().x))
            return data_[0].y * 0.0;
        if (options_.extrapolation == Extrapolation::linear && q < s.front().x)
            return derivative_unchecked(s.front().x);
        if (options_.extrapolation == Extrapolation::linear && q > s.back().x)
            return derivative_unchecked(s.back().x);
        Y result = derivative_unchecked(q);
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Newton derivative produced a non-finite value"});
        return result;
    }

    /// The samples the polynomial was built from.
    [[nodiscard]] const SampleSet<X, Y>& data() const noexcept { return data_; }
    /// Divided differences \f$c_k=f[x_0,\ldots,x_k]\f$, one per sample.
    [[nodiscard]] const std::vector<Y>& coefficients() const noexcept { return coefficients_; }

private:
    /// @brief Derivative of the Newton polynomial at q, without checking the domain.
    [[nodiscard]] Y derivative_unchecked(X q) const {
        const auto& s = data_.samples();
        // Simultaneous nested evaluation of polynomial and its first derivative.
        Y value = coefficients_.back();
        Y deriv = value * 0.0;
        for (std::size_t k = coefficients_.size() - 1; k > 0; --k) {
            const double dx = static_cast<double>(q) - static_cast<double>(s[k - 1].x);
            deriv = deriv * dx + value;
            value = value * dx + coefficients_[k - 1];
        }
        return deriv;
    }

    /// @brief True if q lies outside the sample range.
    [[nodiscard]] bool outside(X q) const noexcept {
        return q < data_[0].x || q > data_[data_.size() - 1].x;
    }
    /// @brief Value of the Newton polynomial at q, without checking the domain.
    [[nodiscard]] Y evaluate_unchecked(X q) const {
        const auto& s = data_.samples();
        Y value = coefficients_.back();
        for (std::size_t k = coefficients_.size() - 1; k > 0; --k)
            value = value * (static_cast<double>(q) - static_cast<double>(s[k - 1].x))
                  + coefficients_[k - 1];
        return value;
    }

    SampleSet<X, Y> data_; ///< Copy of the samples, owned by the interpolator.
    EvaluationOptions options_; ///< Evaluation options: extrapolation policy and related settings.
    std::vector<Y> coefficients_; ///< Divided-difference coefficients of the Newton form.
};

} // namespace numina::approxima
