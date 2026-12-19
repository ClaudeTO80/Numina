/**
 * @file sample_set.hpp
 * @brief Validated, sorted set of (x, y) samples used as the input of every interpolator.
 */
#pragma once
#include <expected>
#include "../core/result.hpp"
#include "../core/concepts.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace numina::approxima {
/// One sample \f$(x_i, y_i)\f$ of a function.
/// @tparam X Abscissa type (floating point).
/// @tparam Y Ordinate type (floating point or a scalable value type).
template<Coordinate X, class Y>
struct Sample {
    /// Abscissa.
    X x;
    /// Ordinate: the value of the sampled function at x.
    Y y;
};

/// Validated, strictly increasing set of samples \f$\{(x_i,y_i)\}_{i=0}^{n-1}\f$.
/// @details Input is checked once, in create(). Every interpolator built from a SampleSet
/// relies on these invariants and does not check them again.
/// @see Sample, EvaluationOptions
template<Coordinate X, class Y>
class SampleSet {
public:
    /// Type of one (x, y) pair.
    using sample_type = Sample<X,Y>;
    /// Validates and builds a sample set.
    /// @details Rejects, with an Error, mismatched lengths, non-finite ordinates, duplicate or
    /// unsorted abscissae, and spacings or secant slopes that overflow double.
    /// @param x Strictly increasing abscissae.
    /// @param y Ordinates, one per abscissa.
    /// @return The validated set, or an Error describing the violated condition.
    static Result<SampleSet> create(std::vector<X> x, std::vector<Y> y) {
        if (x.size() != y.size() || x.size() < 2)
            return std::unexpected(Error{ErrorCode::invalid_input, "SampleSet requires equal arrays with at least two samples"});
        std::vector<sample_type> samples; samples.reserve(x.size());
        for (std::size_t i=0; i<x.size(); ++i) {
            const double coordinate = static_cast<double>(x[i]);
            if (!std::isfinite(coordinate))
                return std::unexpected(Error{ErrorCode::invalid_input, "Coordinates must be finite and representable in double precision"});
            if (!detail::finite_value(y[i]))
                return std::unexpected(Error{ErrorCode::invalid_input, "Sample ordinates must contain only finite values"});
            samples.push_back({x[i], std::move(y[i])});
        }
        std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b){ return a.x < b.x; });
        for (std::size_t i=1; i<samples.size(); ++i) {
            if (!(samples[i].x > samples[i-1].x))
                return std::unexpected(Error{ErrorCode::duplicate_abscissa, "Coordinates must be unique"});
            const double spacing = static_cast<double>(samples[i].x)
                                 - static_cast<double>(samples[i-1].x);
            if (!std::isfinite(spacing) || spacing <= 0.0)
                return std::unexpected(Error{ErrorCode::invalid_input, "Adjacent coordinate spacing must be finite and positive in double precision"});
            if constexpr (std::is_arithmetic_v<Y>) {
                const double dy = static_cast<double>(samples[i].y)
                                - static_cast<double>(samples[i-1].y);
                if (!std::isfinite(dy) || !std::isfinite(dy / spacing))
                    return std::unexpected(Error{ErrorCode::numerical_instability, "Sample differences or secant slopes overflow double precision"});
            }
        }
        return SampleSet(std::move(samples));
    }
    /// All samples, in increasing order of x.
    const std::vector<sample_type>& samples() const noexcept { return samples_; }
    /// Number of samples.
    std::size_t size() const noexcept { return samples_.size(); }
    /// Sample at index i, without bounds checking beyond the vector access.
    const sample_type& operator[](std::size_t i) const { return samples_[i]; }
private:
    /// @brief Builds the set from samples already validated by create().
    explicit SampleSet(std::vector<sample_type> s) : samples_(std::move(s)) {}
    std::vector<sample_type> samples_; ///< Samples, sorted by strictly increasing abscissa.
};
}
