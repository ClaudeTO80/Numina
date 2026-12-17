/**
 * @file result.hpp
 * @brief Error type and result alias used by every fallible Approxima operation.
 *
 * Results are std::expected values (C++23). A failed operation holds an Error with
 * an ErrorCode and a message. Test with `if (!r)` or `r.has_value()`, then read
 * `r.value()` or `r.error()`. Calling `value()` on an error throws
 * std::bad_expected_access<Error>, which carries the Error.
 */
#pragma once
#include <expected>
#include <string>
#include <utility>

namespace numina::approxima {

/** @brief Category of a failed operation. */
enum class ErrorCode {
    invalid_input,         ///< Arguments violate a precondition (size, order, non-finite value).
    invalid_grid,          ///< Grid axes or values are inconsistent.
    duplicate_abscissa,    ///< Two samples share a coordinate.
    out_of_range,          ///< Query outside the domain under the reject policy.
    numerical_instability, ///< A result is not finite or its rounding error is too large.
    singular_system,       ///< A linear system used by a method is singular.
    unsupported_operation  ///< The requested combination is not implemented.
};

/** @brief Description of a failed operation. */
struct Error {
    ErrorCode code{ErrorCode::invalid_input};  ///< Category of the failure.
    std::string message;                       ///< Human-readable description.
};

/**
 * @brief Value or Error. Equivalent to std::expected<T, Error>.
 * @tparam T Value type on success.
 */
template<class T>
using Result = std::expected<T, Error>;

} // namespace numina::approxima
