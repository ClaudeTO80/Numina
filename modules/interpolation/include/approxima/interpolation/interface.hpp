/**
 * @file interface.hpp
 * @brief Concepts and free-function entry points shared by all interpolators.
 */
#pragma once

#include "../core/result.hpp"
#include "../core/concepts.hpp"
#include <concepts>

namespace numina::approxima {

// Compile-time common interface. Interpolators remain value types and do not
// pay for virtual dispatch; optional capabilities are expressed separately.
template<class T, class X, class Y>
concept Interpolator = Coordinate<X> && requires(const T& interpolator, X x) {
    { interpolator.evaluate(x) } -> std::same_as<Result<Y>>;
};

template<class T, class X>
concept DifferentiableInterpolator = requires(const T& interpolator, X x) {
    interpolator.derivative(x);
};

template<class T, class X>
concept TwiceDifferentiableInterpolator = DifferentiableInterpolator<T, X> && requires(const T& interpolator, X x) {
    interpolator.second_derivative(x);
};

template<class T, class X>
concept IntegrableInterpolator = requires(const T& interpolator, X a, X b) {
    interpolator.integral(a, b);
};

template<class T, class X>
concept DataBackedInterpolator = requires(const T& interpolator) {
    interpolator.data();
};

// Uniform free-function entry points are useful in generic algorithms.
/// @brief Evaluates an interpolator at x through the free-function entry point.
template<class T, class X>
requires requires(const T& value, X coordinate) { value.evaluate(coordinate); }
[[nodiscard]] auto interpolate(const T& interpolator, X x) {
    return interpolator.evaluate(x);
}

/// @brief Evaluates the first derivative of an interpolator at x.
template<class T, class X>
requires DifferentiableInterpolator<T, X>
[[nodiscard]] auto differentiate(const T& interpolator, X x) {
    return interpolator.derivative(x);
}

/// @brief Integrates an interpolator over the interval from a to b.
template<class T, class X>
requires IntegrableInterpolator<T, X>
[[nodiscard]] auto integrate(const T& interpolator, X a, X b) {
    return interpolator.integral(a, b);
}

/// @brief Evaluates the second derivative of an interpolator at x.
template<class T, class X>
requires TwiceDifferentiableInterpolator<T, X>
[[nodiscard]] auto differentiate_twice(const T& interpolator, X x) {
    return interpolator.second_derivative(x);
}

} // namespace numina::approxima
