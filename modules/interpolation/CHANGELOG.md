# Changelog

## Unreleased
### Changed
- Moved into the Numina repository as `modules/interpolation/`. The public API, the namespace and the
  headers are unchanged. The CI workflow stayed with the standalone repository.
- CI workflow redefined: jobs `gcc-linux`, `clang-linux` (libc++), `mingw64` (tests run only if Wine is installed), kept `windows-msvc`, `macos-clang` and `aarch64`. Permissions are read-only and concurrent runs on the same ref are cancelled.
- README and TODO updated to C++23 and to the approximation methods.

### Added
- `approxima::LeastSquaresPolynomial<X, Y>`: polynomial approximation by least squares, in
  `<approxima/approximation/least_squares.hpp>`. `fit(data, degree, options)` minimises the sum of
  squared residuals and returns `Result<LeastSquaresPolynomial>`. It provides `evaluate`,
  `derivative`, `coefficients` (Chebyshev, in the scaled variable), `max_residual`, `rms_residual`
  and the fitted domain.
- Numerics: the basis is Chebyshev on the scaled domain, and the system is solved by Householder
  QR, not the normal equations. Rank deficiency returns `singular_system`.
- Extrapolation: `reject` returns `out_of_range`, `clamp` evaluates at the endpoints, and `linear`
  returns `unsupported_operation`. The fit is not an interpolator and does not satisfy the
  `Interpolator` concept.
- `approxima::MinimaxPolynomial<X, Y>` (`approximation/minimax.hpp`): discrete uniform
  approximation by the Remez exchange algorithm. It minimises the maximum error over the samples,
  with equioscillation checked (`converged()`, `level()`). Measured: x^4 of degree 3 on a grid gives
  error 1/8 in one step, the exact Chebyshev value, and degree-5 sine error 5.96e-4 against 1.22e-3
  for least squares.
- `approxima::OrthogonalPolynomialApproximation<X, Y>` (`approximation/orthogonal.hpp`): weighted
  least squares in a discrete orthogonal basis built by the Stieltjes procedure. Matches
  `LeastSquaresPolynomial` to 2e-15 on sine data, and accepts positive sample weights.
- `approxima::RationalApproximation<X, Y>` (`approximation/rational.hpp`): R = P/Q with Chebyshev
  P and Q (constant term of Q fixed to 1), fitted by linearised weighted least squares and Lawson
  reweighting. It is not guaranteed to reach the rational minimax. Measured on exp(2x), (3,3) gives
  2.0e-5, against 4.6e-4 for minimax of degree 6. Exact rational data is recovered to 2e-15.
  Data that is exactly a rational function of lower degree gives `singular_system`.
- `approxima/approximation/common.hpp`: shared internal numerics (scaled domain, extrapolation
  policy, Chebyshev basis, Clenshaw evaluation, pivoted Gaussian elimination, Householder QR).
- Tests: `approxima_approximation_tests` (minimax closed form, orthogonal vs least squares, weighted mean, rational exact recovery and the exp(2x) comparison).
- Tests: `approxima_least_squares_tests` (closed-form line fit, exact recovery, derivatives against
  finite differences, optimality, input errors, extrapolation, and a baseline 1.474305e-5 for
  degree-7 sine). Coefficients were cross-checked against numpy `chebfit`.

## 0.12.0
### Breaking changes
- Requires C++23 (`std::expected`). Requires Visual Studio 2022 17.6 or later with MSVC, and a
  standard library that provides `<expected>`. With Clang on Linux that means libc++; the CMake
  configuration stops with a message otherwise.
- The public namespace is now `approxima`. The `numinterp` namespace and `numinterp/` headers
  are deprecated and will be removed in the next major series (see below).
- `Result<T>` is `std::expected<T, Error>`. `value()` on an error throws `std::bad_expected_access<Error>`,
  which carries the `Error`; the message is no longer lost.
- Compiled kernel symbols moved to `approxima::kernels`.
- The Eigen option was removed: it was never used.

### Deprecated
- `numinterp/` headers forward to `approxima/` and emit a `#pragma message`. Define
  `APPROXIMA_NO_LEGACY_WARNING` to silence it.
- The `numinterp` namespace is an alias of `approxima`.
- The CMake target `NumInterp::NumInterp`, the package `find_package(NumInterp)` and the option
  `NUMINTERP_ENABLE_OPENMP` (now `APPROXIMA_ENABLE_OPENMP`) are deprecated.

### Added
- OpenMP, optional and enabled by default when found. Used for the barycentric weights kernel
  (about 1.9x with 2 threads on the reference machine) and for `approxima::evaluate_all`.
  Only OpenMP 2.0 constructs are used (signed loop index, single `parallel for`), which is the
  level MSVC `/openmp` supports.
- `approxima::evaluate_all(model, queries)` for batch evaluation, parallel when OpenMP is enabled.
- A configure-time check that the standard library provides `<expected>`.

## 0.11.0
Approxima is now a compiled library. It builds as a static or shared library, is installed
with a CMake package, and can be cross compiled for other operating systems and processor
architectures through toolchain files in `cmake/toolchains/`.

### Breaking changes
- Interpolators that take integer or other non-floating arithmetic ordinates no longer compile.
  Their results were silently truncated. Use `double` or `float` ordinates.
- `PchipInterpolator` and `AkimaInterpolator` require a floating-point ordinate type
  (`std::floating_point`).
- Applications must link `Approxima::Approxima`. The headers call compiled kernels.
- Package version matching uses `SameMinorVersion` while the major version is 0. A consumer that
  requests `find_package(Approxima 0.3)` must now request the minor version it was built for.

### Fixed
- Spline singularity checks are relative to the spacing scale of the system. Well-posed problems
  at tiny coordinate scales (for example spacing 1e-15) are no longer rejected.
- Akima extrapolation and multilinear evaluation report `numerical_instability` when the result
  overflows, instead of returning infinity.
- `LinearInterpolator::derivative` returns 0 outside the domain under `Extrapolation::clamp`,
  consistent with the cubic spline, Newton, PCHIP and Akima interpolators.
- `BarycentricLagrange` implements `Extrapolation::linear` using the tangent of the
  interpolating polynomial at the end nodes. The result agrees with `NewtonInterpolator`.
- `BarycentricLagrange::evaluate` reports `ErrorCode::numerical_instability` when the estimated
  rounding error exceeds 1e-6 (relative). Previously it returned silently wrong values, for example
  0.2135 instead of 0.2261 at n = 500, and 1.054 at n = 700, on equispaced Runge data. At the query point x = 0.37, with this
  guard, n <= 300 is accepted with error below 1e-8 and n >= 400 is rejected.
  The estimate covers rounding error only, not the approximation error of the polynomial.

### Added
- Compiled library target `Approxima` (static or shared, selected by `BUILD_SHARED_LIBS`), with
  generated export macros so that shared builds work on Windows and on ELF/Mach-O.
- Compiled kernels `numinterp::kernels::barycentric_weights` and
  `numinterp::kernels::barycentric_rounding_estimate`.
- Explicit instantiations of the common `double` interpolators in the library.
- Toolchain files for `aarch64-linux-gnu` and `x86_64-w64-mingw32`.
- `APPROXIMA_WARNINGS_AS_ERRORS` option.
- Regression test target `approxima_regression_tests` for the defects above.
- Accuracy baselines for all interpolators, including the multilinear and trilinear cases. A
  regression of more than 10% fails. `approxima_accuracy_tests <file.csv>` writes the metrics as CSV.
- Multilinear accuracy tests on a non-uniform grid (second-order convergence under refinement,
  exact reproduction of affine and trilinear functions).
- CI jobs for MSVC, macOS, and cross builds for AArch64 and MinGW.

### Verification
- GCC 13.3 and Clang 18.1, Debug and Release, static and shared: build with warnings as errors, all
  five test targets pass.
- AArch64 Linux cross build, static and shared: all five test targets pass under qemu-aarch64.
- Windows x64 MinGW cross build, static and shared: compiles and links. The produced DLL exports
  133 symbols. Execution was not verified: Wine could not start in the test environment.
- MSVC and macOS: not built in this environment. They are covered only by the new CI jobs.

## 0.10.0
- Added finite-value validation for sample ordinates and structured-grid values (including range-like value types).
- Reject coordinate spacings that overflow or collapse in the library's double-precision arithmetic.
- Reject scalar sample differences/secant slopes that overflow double precision.
- Added non-finite result checks for interpolation, derivative and integration paths where applicable.
- Added a dedicated input-robustness CTest target covering NaN, infinity, duplicates, extreme ranges and invalid queries.
- Verified GCC 14.2 and Clang 17 builds/tests in Debug and Release.

## 0.9.0
- Added numerical-quality tests for first/second derivative accuracy and grid-refinement convergence.
- Added non-uniform-grid checks and PCHIP interval-wise shape-preservation tests.
- Added exact cubic-polynomial reproduction checks for not-a-knot splines.
- Added periodic first/second derivative continuity checks and Akima derivative finiteness checks.
- Added a dedicated `approxima_quality_tests` CTest target.
- Kept `assert` checks active in Release and RelWithDebInfo test builds.
- Updated project documentation and version metadata.

## 0.8.0
- Added exact analytical integration for Akima and PCHIP interpolants.
- Integration supports oriented limits and reject, clamp, or linear extrapolation policies.
- Added deterministic accuracy tests reporting maximum absolute and RMS errors for sine and exponential reference functions.

## 0.7.0
- Implemented not-a-knot cubic spline boundary conditions (minimum four samples).
- Implemented periodic cubic splines for scalar values, with exact endpoint-value validation.
- Added regression tests for exact cubic reproduction and periodic derivative continuity.
- Non-tridiagonal boundary systems use partial-pivoting dense Gaussian elimination; natural/clamped retain Thomas.

## 0.6.0
- Added the `IntegrableInterpolator` capability concept and generic `integrate()` entry point.
- Added exact definite integration for piecewise-linear interpolation and cubic splines.
- Integration supports reversed limits and follows reject, clamp, or linear extrapolation policy.
- Added compile-time capability checks and analytical integration tests.

## 0.5.0
- Added the C++20 `Interpolator<T, X, Y>` concept as the common evaluation contract.
- Added optional capability concepts for derivatives and data-backed interpolators.
- Added generic `interpolate`, `differentiate`, and `differentiate_twice` entry points.
- Kept the interface compile-time and zero-overhead, without virtual dispatch.

## 0.4.0
- Added local Akima piecewise-cubic interpolation for scalar ordinates.
- Added weighted neighboring secant slopes, derivatives and extrapolation policies.

## 0.3.0
- Renamed the project and primary CMake package/target to Approxima.
- Kept NumInterp namespace, include tree and CMake target as compatibility interfaces.
- Added shape-preserving PCHIP interpolation for scalar ordinates.

## 0.2.0
- Added Newton polynomial interpolation and natural/clamped cubic splines.
- Added first- and second-derivative evaluation for cubic splines.
- Added installable CMake package configuration.

## 0.1.0
- Initial header-only C++20 baseline with validated sample data, linear, barycentric Lagrange, N-D grids and multilinear interpolation.
