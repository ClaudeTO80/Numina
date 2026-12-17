#pragma once
#include <expected>

#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include <cmath>
#include <vector>

namespace numina::approxima {

template<Coordinate X, class Y>
requires InterpolationOrdinate<Y>
class NewtonInterpolator {
public:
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

    [[nodiscard]] const SampleSet<X, Y>& data() const noexcept { return data_; }
    [[nodiscard]] const std::vector<Y>& coefficients() const noexcept { return coefficients_; }

private:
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

    [[nodiscard]] bool outside(X q) const noexcept {
        return q < data_[0].x || q > data_[data_.size() - 1].x;
    }
    [[nodiscard]] Y evaluate_unchecked(X q) const {
        const auto& s = data_.samples();
        Y value = coefficients_.back();
        for (std::size_t k = coefficients_.size() - 1; k > 0; --k)
            value = value * (static_cast<double>(q) - static_cast<double>(s[k - 1].x))
                  + coefficients_[k - 1];
        return value;
    }

    SampleSet<X, Y> data_;
    EvaluationOptions options_;
    std::vector<Y> coefficients_;
};

} // namespace numina::approxima
