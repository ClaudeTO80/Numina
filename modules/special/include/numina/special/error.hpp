/**
 * @file error.hpp
 * @brief Error type and result alias shared by the special functions module.
 *
 * Every function that can leave its domain or fail to converge returns
 * std::expected<double, SpecialError>. Functions that are total on their
 * domain (polynomials of fixed degree, for instance) return plain values.
 */
#ifndef NUMINA_SPECIAL_ERROR_HPP
#define NUMINA_SPECIAL_ERROR_HPP

#include <cstdint>
#include <expected>

namespace numina::special {

/**
 * @brief Reasons why a special function cannot return a value.
 */
enum class SpecialError : std::uint8_t {
    /// The arguments are outside the mathematical domain, or inside the
    /// documented domain of this implementation (see each function).
    domain,
    /// The series or continued fraction did not meet the tolerance within its
    /// iteration budget.
    not_converged,
    /// The result would overflow the double range.
    overflow,
};

/**
 * @brief Result of a special function that may fail.
 * @tparam T Value type, normally double.
 */
template <class T = double>
using Result = std::expected<T, SpecialError>;

namespace detail {

/// Relative tolerance used by the series and continued fractions.
inline constexpr double kEps = 1e-16;

/// Iteration budget for series and continued fractions.
inline constexpr int kMaxIter = 10000;

/// Smallest magnitude used to avoid division by zero in Lentz's method.
inline constexpr double kTiny = 1e-300;

} // namespace detail

} // namespace numina::special

#endif // NUMINA_SPECIAL_ERROR_HPP
