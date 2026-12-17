Approxima: Interpolation and Approximation {#approxima_module}
=========================================

Approxima is the interpolation and approximation module of Numina, in the
namespace `numina::approxima`. It was the standalone library NumInterp. The
interpolators are templates in headers, and a few compiled double-precision
kernels are built as a static or shared library.

Version 0.11.0. The module source is in `modules/interpolation/`; the build and
test instructions are in its [README](https://github.com/ClaudeTO80/Numina/blob/main/modules/interpolation/README.md),
and the history of changes in its [CHANGELOG](https://github.com/ClaudeTO80/Numina/blob/main/modules/interpolation/CHANGELOG.md).

Problem and notation
--------------------

Given samples \f$\{(x_i,y_i)\}_{i=0}^{n-1}\f$ with \f$x_0<x_1<\cdots<x_{n-1}\f$, and
\f$h_i=x_{i+1}-x_i\f$, \f$\delta_i=(y_{i+1}-y_i)/h_i\f$, an interpolant \f$f\f$ satisfies
\f$f(x_i)=y_i\f$. The methods differ in how they fill the cells between the samples.
Each one is a class with the same shape: `evaluate`, `derivative`, and (where it
applies) `second_derivative` and `integral`, all returning `Result<...>`.

Methods
-------

| Method | Class | Continuity | Derivative | Integral | Note |
|---|---|---|---|---|---|
| Piecewise linear | LinearInterpolator | \f$C^0\f$ | yes | exact | Monotone; derivative jumps at nodes |
| Newton polynomial | NewtonInterpolator | global | yes | no | Divided differences; global, oscillates for large \f$n\f$ |
| Cubic spline | CubicSpline | \f$C^2\f$ | yes | exact | Natural, clamped, not-a-knot, periodic |
| PCHIP | PchipInterpolator | \f$C^1\f$ | yes | exact | Shape-preserving; no overshoot on monotone data |
| Akima | AkimaInterpolator | \f$C^1\f$ | yes | exact | Local; damps the effect of outliers |
| Multilinear | MultilinearInterpolator | \f$C^0\f$ | no | no | On structured N-D grids (GridND) |

The formulas used by each method are in the class pages linked above. In short:

- **Linear**, on \f$[x_i,x_{i+1}]\f$ with \f$t=(q-x_i)/h_i\f$: \f$f=(1-t)y_i+t\,y_{i+1}\f$.
- **Cubic spline**: the second derivatives \f$M_i\f$ solve
  \f$h_{i-1}M_{i-1}+2(h_{i-1}+h_i)M_i+h_iM_{i+1}=6(\delta_i-\delta_{i-1})\f$, and the cell
  polynomial is cubic with \f$c_i=M_i/2\f$ and \f$d_i=(M_{i+1}-M_i)/(6h_i)\f$.
- **PCHIP**: cubic Hermite with nodal slopes from the weighted harmonic mean of the
  secants (Fritsch-Butland), zero where the secant changes sign.
- **Akima**: nodal slope \f$m_i=\dfrac{|\delta_{i+1}-\delta_i|\,\delta_{i-1}+|\delta_{i-1}-\delta_{i-2}|\,\delta_i}{|\delta_{i+1}-\delta_i|+|\delta_{i-1}-\delta_{i-2}|}\f$.
- **Multilinear**: the tensor product of the linear weights over the \f$2^N\f$ corners of a cell.

Out-of-domain policy
--------------------

Every method takes an `EvaluationOptions` with one of three policies for a query
outside \f$[x_0,x_{n-1}]\f$:

- `Extrapolation::reject` (default): returns an `out_of_range` error.
- `Extrapolation::clamp`: returns the boundary value; the derivative is zero there.
- `Extrapolation::linear`: extends the boundary behaviour. The exact rule depends on
  the method; the class page states it.

Validated input and errors
--------------------------

`SampleSet::create` checks the input once: equal lengths, finite values, strictly
increasing abscissae, and spacings and secant slopes that do not overflow `double`.
Every interpolator then relies on those invariants. Failures are reported as
`Error` values, with an `ErrorCode` such as `invalid_input`, `out_of_range`,
`singular_system` or `numerical_instability`. Nothing throws on a bad query.

Example
-------

@code{.cpp}
#include "approxima/approxima.hpp"
#include <vector>

using namespace numina::approxima;

int main() {
    // Validated samples: the factory rejects unsorted or non-finite input.
    auto samples = SampleSet<double, double>::create({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
    if (!samples) return 1;

    // Piecewise linear, rejecting queries outside [0, 2].
    LinearInterpolator<double, double> lin(*samples);
    auto v = lin.evaluate(0.5);      // 0.5, the mean of the two nodes
    auto d = lin.derivative(1.5);    // slope of the cell [1, 2]: 3.0
    auto I = lin.integral(0.0, 2.0); // exact: 0.5 + 2.5 = 3.0
    return (v && d && I) ? 0 : 1;
}
@endcode

Each method is documented on its class page, with its formula and its error codes.
