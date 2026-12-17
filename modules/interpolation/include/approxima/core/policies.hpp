#pragma once
namespace numina::approxima {
enum class Extrapolation { reject, clamp, linear };
enum class SplineBoundary { natural, clamped, not_a_knot, periodic };
struct EvaluationOptions {
    Extrapolation extrapolation{Extrapolation::reject};
};
}
