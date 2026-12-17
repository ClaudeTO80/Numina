/**
 * @file concepts.hpp
 * @brief Concepts describing coordinate and ordinate types accepted by Approxima.
 */
#pragma once
#include <concepts>
#include <type_traits>
#include <cmath>
#include <complex>
#include <ranges>

namespace numina::approxima {
namespace detail {

/**
 * @brief Returns whether a value is finite, recursing into complex and range types.
 *
 * Opaque user-defined types are assumed finite; their owner is responsible for that.
 * @tparam T Value type.
 * @param value Value to test.
 * @return true if every component of @p value is finite.
 */
template<class T>
[[nodiscard]] constexpr bool finite_value(const T& value) {
    if constexpr (std::is_arithmetic_v<T>) {
        return std::isfinite(static_cast<double>(value));
    } else if constexpr (requires { value.real(); value.imag(); }) {
        return std::isfinite(static_cast<double>(value.real()))
            && std::isfinite(static_cast<double>(value.imag()));
    } else if constexpr (std::ranges::input_range<const T>) {
        for (const auto& component : value)
            if (!finite_value(component)) return false;
        return true;
    } else {
        // Opaque user-defined value types remain the responsibility of their owner.
        return true;
    }
}
} // namespace detail

/** @brief A coordinate type: any arithmetic type. */
template<class T>
concept Coordinate = std::is_arithmetic_v<T>;

/**
 * @brief Scalar-compatible value type that supports addition, subtraction, and scaling by S.
 */
template<class Y, class S>
concept ScalableValue = requires(Y a, const Y ca, S s) {
    { ca + ca } -> std::convertible_to<Y>;
    { ca - ca } -> std::convertible_to<Y>;
    { ca * s } -> std::convertible_to<Y>;
    { ca / s } -> std::convertible_to<Y>;
};

/** @brief A value type that can be copied and scaled by S. */
template<class Y, class S>
concept InterpolatableValue = ScalableValue<Y, S> && std::copy_constructible<Y>;

/**
 * @brief Ordinate types accepted for arithmetic (scalar) values.
 *
 * Integer and other non-floating arithmetic ordinates are rejected: their
 * interpolated values would be silently truncated. Non-arithmetic value types
 * (for example vectors) remain allowed where they satisfy InterpolatableValue.
 */
template<class Y>
concept SupportedOrdinate = !std::is_arithmetic_v<Y> || std::is_floating_point_v<Y>;

/** @brief Ordinate types accepted by the interpolators: supported and interpolatable. */
template<class Y>
concept InterpolationOrdinate = SupportedOrdinate<Y> && InterpolatableValue<Y, double>;

} // namespace numina::approxima
