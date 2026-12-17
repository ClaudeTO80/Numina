#pragma once
namespace numina::approxima {
enum class Extrapolation { reject, clamp, linear };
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
