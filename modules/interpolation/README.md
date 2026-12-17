# Approxima

> **Module of Numina.** This library is part of the Numina repository, in `modules/interpolation/`.
> It was previously published as a standalone repository. Build it from this directory, or from the
> top level of Numina with `NUMINA_BUILD_INTERPOLATION=ON`.

C++23 library for one-dimensional and N-dimensional numerical interpolation and approximation.

Approxima (formerly **NumInterp**) provides validated sample sets, several interpolation methods with derivatives and integrals where applicable, explicit out-of-domain policies, and a compile-time common interface. The interpolators are templates in headers. The library also contains compiled double-precision kernels and explicit instantiations, so it is built and installed as a static or shared library.

**Version:** 0.11.0. See [CHANGELOG.md](CHANGELOG.md).

## Features

- **Validated data:** `SampleSet` (1D) and `GridND` (N-D structured grids) reject non-finite values, duplicate or unsorted coordinates, and spacings or secant slopes that overflow `double`.
- **Methods:**
  - Piecewise linear
  - Barycentric Lagrange polynomial
  - Newton polynomial (divided differences)
  - Cubic spline with natural, clamped, not-a-knot and periodic boundaries
  - PCHIP (shape-preserving cubic Hermite)
  - Akima (local piecewise cubic)
  - Multilinear on structured N-D grids
- **Ordinates:** floating-point scalars and value types that support scaling. Integer ordinates are rejected at compile time, because their results would be truncated.
- **Derivatives:** first derivative for most methods, second derivative for splines and Akima.
- **Integrals:** exact definite integrals for piecewise linear, cubic spline, PCHIP and Akima.
- **Out-of-domain policies:** `reject`, `clamp` and `linear`, selected per interpolator. Each method documents its behavior below.
- **Numerical guard:** barycentric Lagrange reports `numerical_instability` when its rounding error estimate is too large, instead of returning a wrong value.
- **Generic entry points:** `interpolate`, `differentiate`, `differentiate_twice`, `integrate`, constrained by concepts.

## Requirements

- A C++23 compiler with `std::expected`, and CMake 3.20 or later.
  - GCC 13 or later.
  - Clang 18 or later with libc++ on Linux. Clang with libstdc++ 13 does not provide `<expected>`; CMake stops with a message.
  - MSVC from Visual Studio 2022 17.6 onward.
  - Apple Clang with the system libc++.
- OpenMP is optional. When found, it parallelizes some kernels and `evaluate_all`. Apple Clang has no OpenMP, so the build runs serially there.
- No other external dependencies.

Verified in the standalone repository before the merge into Numina. After the merge, the
combined Numina tree was rebuilt and the nine CTest targets of this module passed (see the root
README, *Verified status*).

| Platform | Compiler | Build | Tests |
|---|---|---|---|
| Linux x86-64 | GCC 13.3 | static and shared, Debug and Release, OpenMP on and off | all pass |
| Linux x86-64 | Clang 18.1 with libc++ 18 | Debug, Release | all pass |
| Linux AArch64 (cross) | GCC 13.3 | static, Release, OpenMP | all pass under qemu-aarch64 |
| Windows x64 (cross) | MinGW-w64 GCC | shared, Release | compiles and links; not executed (Wine broken in test environment) |
| Windows | MSVC | CI job `windows-msvc` | not verified locally |
| macOS | Apple Clang | CI job `macos-clang` | not verified locally |

The CI jobs of the standalone repository (`gcc-linux`, `clang-linux` with libc++, `mingw64`, `windows-msvc`, `macos-clang` and `aarch64` under qemu) are not part of this module; the workflow file stayed with the standalone repository. The MSVC and macOS jobs were never run by GitHub Actions, so those platforms remain unverified.

## Build, install and test

```bash
cmake -S . -B build -DBUILD_SHARED_LIBS=OFF -DAPPROXIMA_WARNINGS_AS_ERRORS=ON
cmake --build build --config Release
ctest --test-dir build --output-on-failure
cmake --install build --prefix /opt/approxima
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | Build a shared library instead of a static one |
| `APPROXIMA_BUILD_TESTS` | `ON` | Build and register the CTest targets |
| `APPROXIMA_BUILD_EXAMPLES` | `ON` | Build the example program |
| `APPROXIMA_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors |
| `APPROXIMA_ENABLE_OPENMP` | `ON` | Use OpenMP if it is found |

The test suite has five targets:

| Target | Purpose |
|---|---|
| `approxima_tests` | Functional regression |
| `approxima_accuracy_tests` | Error on reference functions, with baselines (10% tolerance) |
| `approxima_quality_tests` | Derivative accuracy, convergence, shape preservation, periodicity |
| `approxima_input_robustness_tests` | NaN, infinities, duplicates, extreme ranges, invalid queries |
| `approxima_regression_tests` | Defects corrected in 0.11.0 |
| `approxima_least_squares_tests` | Least-squares fit: closed form, exact recovery, derivatives, baseline |
| `approxima_approximation_tests` | Minimax (closed form x^4), orthogonal, rational |

To record accuracy metrics as CSV, run `approxima_accuracy_tests metrics.csv` from the build directory.

Test assertions are kept active in Release builds.

## Cross compilation

Toolchain files live in `cmake/toolchains/`. Pass one with `CMAKE_TOOLCHAIN_FILE`:

```bash
# 64-bit ARM Linux (package g++-aarch64-linux-gnu; tests run under qemu-aarch64)
cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake

# 64-bit Windows with MinGW-w64 (package g++-mingw-w64-x86-64-posix; tests run under Wine if available)
cmake -S . -B build-win64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/x86_64-w64-mingw32.cmake
```

To target another platform, write a toolchain file with the compiler, the sysroot and `CMAKE_FIND_ROOT_PATH_MODE_*` set as in the examples. The library itself has no platform-specific code: it uses the export macro generated by CMake and standard C++23.

## Usage

```cpp
#include <approxima/approxima.hpp>
#include <iostream>
#include <utility>

int main() {
    auto samples = numina::approxima::SampleSet<double, double>::create(
        {0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
    if (!samples) return 1;

    numina::approxima::PchipInterpolator<double, double> interpolation(
        std::move(samples).value());
    auto value = interpolation.evaluate(1.5);
    if (!value) return 2;
    std::cout << value.value() << '\n';
}
```

Every fallible operation returns `numina::approxima::Result<T>`, which is `std::expected<T, Error>`. Check it with `if (!result)` before calling `.value()`. An `Error` holds an `ErrorCode` and a message. Calling `.value()` on an error throws `std::bad_expected_access<Error>`, which carries the `Error`.

Batch evaluation:

```cpp
std::vector<double> queries = {0.5, 1.5, 2.5};
auto results = numina::approxima::evaluate_all(interpolation, std::span<const double>(queries));
```

Link the library. The headers call compiled code:

```cmake
find_package(Approxima 0.12 CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE Approxima::Approxima)
```

With a static library on Windows, the export macro must be disabled. The installed package does this automatically through `APPROXIMA_STATIC_DEFINE`.

### Approximation methods

Besides the interpolators, the library provides approximants. They do not pass through the samples; they minimise an error.

| Class | Criterion | Notes |
|---|---|---|
| `LeastSquaresPolynomial` | sum of squared residuals | Chebyshev basis, Householder QR |
| `OrthogonalPolynomialApproximation` | weighted sum of squared residuals | discrete orthogonal basis (Stieltjes); accepts sample weights |
| `MinimaxPolynomial` | maximum error over the samples | Remez exchange; equioscillation checked via `converged()` |
| `RationalApproximation` | squared residuals, reweighted toward the maximum | P/Q; approximate minimax, not guaranteed; fails with `singular_system` on lower-degree rational data |

Minimax is discrete: it minimises the error over the given samples, so denser samples approach the continuous minimax.

### Least-squares approximation

`numina::approxima::LeastSquaresPolynomial` fits a polynomial of degree *k* to a sample set by minimising the squared residuals. Unlike the interpolators, it does not pass through the samples.

```cpp
auto fit = numina::approxima::LeastSquaresPolynomial<double,double>::fit(samples, 3);
if (fit) {
    double y = fit->evaluate(0.5).value();
    double rms = fit->rms_residual();
}
```

The basis is Chebyshev on the scaled domain, and the system is solved by Householder QR. The normal equations are not used because they square the condition number.

### Deprecated names

The `numinterp` namespace, the `numinterp/` include paths, `find_package(NumInterp)` and `NumInterp::NumInterp` still work, but they are deprecated and will be removed in the next major series. `numinterp` is an alias of `numina::approxima`. Migrate to `numina::approxima` and `<approxima/approxima.hpp>`. Define `APPROXIMA_NO_LEGACY_WARNING` to silence the deprecation message from the `numinterp/` headers.

## Choosing a method

| Method | Characteristic | Typical use |
|---|---|---|
| Linear | Local, robust, continuous; derivative is piecewise constant | Baseline interpolation, tabulated data |
| Barycentric Lagrange | Global polynomial | Small, well-scaled data sets |
| Newton | Global polynomial in nested form | Incremental coefficient workflows |
| Cubic spline | Smooth piecewise cubic | Smooth curves when overshoot is acceptable |
| PCHIP | Shape-preserving; no new extrema on monotone data | Monotone measurements, lookup tables |
| Akima | Local piecewise cubic, weighted slopes | Irregular experimental data |
| Multilinear | Tensor-product interpolation | Scalar or vector fields on regular N-D grids |

## Out-of-domain behavior

| Method | `reject` | `clamp` | `linear` |
|---|---|---|---|
| Linear | error | end value; derivative 0 | end segment extended; derivative = end slope |
| Barycentric Lagrange | error | end value | tangent of the polynomial at the end node |
| Newton | error | end value; derivative 0 | tangent of the polynomial at the end node |
| Cubic spline | error | end value; derivative 0 | end cubic extended with its end slope |
| PCHIP | error | end value; derivative 0 | end Hermite slope |
| Akima | error | end value; derivative 0 | end Hermite slope |
| Multilinear | error | coordinate clamped to the grid | linear extension of the end cell |

## Numerical notes and limits

- **Global polynomials** (Lagrange, Newton) are ill-conditioned for many points or poorly scaled coordinates.
  - Barycentric Lagrange estimates the rounding error at each query and returns `numerical_instability` when the estimate exceeds 1e-6 (relative). On equispaced Runge data on [-1, 1], at the query point x = 0.37, it accepts 100 and 300 points and rejects 400 and more.
  - The estimate covers rounding only. It does not bound the approximation error of the polynomial, which can be large away from the query point and grows with the number of points.
  - Prefer piecewise methods for larger data sets.
- **Scalar-only methods:** PCHIP and Akima require floating-point ordinates. Shape preservation and slope weighting need an ordering or an absolute difference on the dependent variable.
- **Spline boundaries:** not-a-knot and periodic systems are solved by dense pivoted Gaussian elimination. Natural and clamped systems use the Thomas algorithm. Not-a-knot needs at least four samples. Periodic needs at least four samples and exactly matching endpoint values.
- **Akima** is piecewise defined, and its second derivative can be discontinuous at sample coordinates.
- **Coordinates:** any arithmetic type is accepted, but evaluations use `double` arithmetic internally.
- **Known open issues** are listed in [TODO.md](TODO.md).

## Repository layout

```
include/approxima/        Umbrella header, approximation and interpolation headers
include/numinterp/        Deprecated forwarding headers to approxima/
src/                      Compiled kernels and explicit instantiations
tests/                    CTest targets
examples/                 Minimal usage example
cmake/                    Package configuration templates and toolchain files
```

## Status

Version 0.11.0 is pre-1.0. The public API may change between minor versions.

## License

See [LICENSE](LICENSE).
