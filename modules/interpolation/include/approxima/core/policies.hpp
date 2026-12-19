/**
 * @file policies.hpp
 * @brief Policies for extrapolation and spline end conditions.
 */
#pragma once
namespace numina::approxima {
/// @brief How a query outside the sample range is handled: reject, clamp to the end, or extend linearly.
enum class Extrapolation { reject, clamp, linear };
/// @brief End conditions of a cubic spline: natural, clamped, not-a-knot or periodic.
enum class SplineBoundary { natural, clamped, not_a_knot, periodic };
/// Evaluation policy shared by all interpolators.
/// @details Selects what happens for a query outside the data domain \f$[x_0,x_{n-1}]\f$.
/// Extrapolation::reject returns an out_of_range Error, Extrapolation::clamp returns the
/// boundary value (zero derivative), and Extrapolation::linear continues the boundary
/// piece (for splines, the boundary tangent). Each method documents its exact rule.
/// @see Extrapolation, SplineBoundary
struct EvaluationOptions {
    /// Behaviour outside the data domain. The default rejects such queries.
    Extrapolation extrapolation{Extrapolation::reject};
};
}
