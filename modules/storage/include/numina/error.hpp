/**
 * @file error.hpp
 * @brief Error codes shared by the Numina storage layer.
 *
 * Operations that can fail on user-controlled input (sizes, leading
 * dimensions passed to an external solver) report failures through
 * std::expected<T, Error> rather than exceptions, so that numerical loops
 * can branch on errors without unwinding.
 */
#ifndef NUMINA_ERROR_HPP
#define NUMINA_ERROR_HPP

#include <cstdint>
#include <string_view>

namespace numina {

/**
 * @brief Enumeration of storage-level error conditions.
 */
enum class Error : std::uint8_t {
    /// rows * cols or the padded allocation size overflows std::size_t.
    size_overflow,
    /// A dimension or leading dimension does not fit in the BLAS integer type.
    blas_int_overflow,
    /// A view was requested whose stride(0) is not 1 (not column-major contiguous).
    non_unit_row_stride,
    /// The requested leading dimension is smaller than the number of rows.
    invalid_leading_dimension,
    /// A sparse index does not fit the chosen index type (e.g. nnz > INT32_MAX).
    index_overflow,
    /// A sparse index is outside [0, rows) or [0, cols).
    index_out_of_range,
    /// Sparse structure is inconsistent (non-monotone pointers, unsorted or
    /// duplicate minor indices, wrong value count).
    invalid_structure,
    /// A backend binding detected that the library copied the data instead of
    /// wrapping it. The zero-copy guarantee does not hold for that call.
    copy_detected,
    /// The backend rejected the matrix (for example, not positive definite).
    backend_failure,
    /// A vector or matrix dimension does not match the operation (for example a
    /// non-square matrix for a solver, or a right-hand side of the wrong length).
    dimension_mismatch,
    /// A solver option is out of its valid range (for example zero iterations).
    invalid_option,
    /// A fixed-capacity arena has no room left for the request.
    arena_exhausted,
    /// An LU factorization met an exactly zero pivot: the matrix is singular.
    singular_matrix,
    /// The output of an operation shares storage with one of its inputs.
    aliased_operands,
    /// A least squares problem has a column dependence: the matrix does not have
    /// full column rank, so the solution is not unique and the QR-based solve refuses it.
    rank_deficient,
    /// The operation exists in the API but the backend in use does not implement
    /// it (for example refactor() on a CHOLMOD factorization).
    unsupported_operation,
    /// A heap allocation failed (std::bad_alloc), for example because the
    /// requested size is far beyond what the system can provide.
    allocation_failed,
    /// A quadrature interval has a non-finite endpoint (infinite intervals are
    /// not supported yet) or the integrand was asked on an invalid range.
    invalid_interval,
    /// A quadrature tolerance is negative, NaN, or both abs and rel are zero.
    invalid_tolerance,
    /// Adaptive quadrature used the allowed number of subintervals without
    /// meeting the requested tolerance.
    max_subdivisions_reached,
    /// The integrand returned a NaN or infinite value at an evaluation point.
    non_finite_integrand,
    /// An adaptive subinterval can no longer be bisected in floating point
    /// (its midpoint equals an endpoint) while the tolerance is still unmet.
    /// Typical of non-integrable tails, for example 1/x on [1, inf).
    subdivision_underflow,
    /// QUADPACK detected roundoff error that prevents the requested tolerance.
    roundoff_detected,
    /// QUADPACK found extremely bad integrand behaviour at some point. The native
    /// driver also returns it when a subdivided result disagrees with tanh-sinh.
    ill_behaved_integrand,
    /// QUADPACK judges the integral divergent or too slowly convergent.
    integral_divergent,
    /// A comparison met a NaN entry: the ordering of that element is undefined,
    /// so no -1/0/1 value or 0/1 mask is produced for the operation.
    unordered_values,
    /// An ODE initial state has a NaN or infinite entry.
    non_finite_state,
    /// An adaptive ODE step shrank below the rounding floor of the time variable
    /// without meeting the tolerance (typically a singularity or a stiff problem).
    step_underflow,
    /// An adaptive ODE integration needed more accepted steps than allowed.
    max_steps_reached,
    /// A text expression (ODE equation or find/where predicate) does not parse, or uses an unknown symbol.
    expression_error,
    /// A statistic needs at least one value, but the sample is empty.
    empty_sample,
    /// A statistic needs more values than the sample holds (for example two
    /// for a sample variance, or three for a regression standard error).
    insufficient_samples,
    /// A sample has zero variance, so a ratio that divides by it (correlation,
    /// regression slope) is undefined.
    degenerate_sample,
    /// A statistical input contains a NaN or infinite value.
    non_finite_input,
};

/**
 * @brief Returns a short, stable, human-readable description of an error.
 * @param e Error code to describe.
 * @return A string view with static storage duration.
 */
[[nodiscard]] constexpr std::string_view to_string(Error e) noexcept {
    switch (e) {
        case Error::size_overflow:            return "size overflow";
        case Error::blas_int_overflow:        return "value exceeds BLAS integer range";
        case Error::non_unit_row_stride:      return "view is not unit-stride along rows";
        case Error::invalid_leading_dimension:return "leading dimension smaller than rows";
        case Error::index_overflow:           return "sparse index exceeds index type range";
        case Error::index_out_of_range:       return "sparse index out of matrix bounds";
        case Error::invalid_structure:        return "inconsistent sparse structure";
        case Error::copy_detected:            return "backend copied data instead of wrapping it";
        case Error::backend_failure:          return "backend rejected the matrix";
        case Error::dimension_mismatch:       return "dimension mismatch";
        case Error::invalid_option:           return "solver option out of range";
        case Error::arena_exhausted:          return "arena has no room left";
        case Error::singular_matrix:          return "matrix is singular";
        case Error::aliased_operands:         return "output aliases an input";
        case Error::rank_deficient:           return "matrix is rank deficient";
        case Error::unsupported_operation:    return "operation not supported by this backend";
        case Error::allocation_failed:        return "heap allocation failed";
        case Error::invalid_interval:         return "quadrature interval is not finite";
        case Error::invalid_tolerance:        return "quadrature tolerance is invalid";
        case Error::max_subdivisions_reached: return "quadrature subdivision limit reached";
        case Error::non_finite_integrand:     return "integrand is not finite";
        case Error::subdivision_underflow:    return "subinterval cannot be bisected further";
        case Error::roundoff_detected:        return "roundoff error prevents the tolerance";
        case Error::ill_behaved_integrand:    return "integrand is extremely ill-behaved";
        case Error::integral_divergent:       return "integral is divergent or too slowly convergent";
        case Error::unordered_values:         return "comparison met a NaN entry";
        case Error::non_finite_state:         return "ODE initial state is not finite";
        case Error::step_underflow:           return "ODE step size below rounding floor";
        case Error::max_steps_reached:        return "ODE step limit reached";
        case Error::expression_error:         return "expression does not compile";
        case Error::empty_sample:             return "sample is empty";
        case Error::insufficient_samples:     return "sample has too few values";
        case Error::degenerate_sample:        return "sample has zero variance";
        case Error::non_finite_input:         return "statistical input is not finite";
    }
    return "unknown error";
}

} // namespace numina

#endif // NUMINA_ERROR_HPP
