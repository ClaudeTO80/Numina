1D quadrature: Numerical Integration {#quadrature_module}
=========================================================

The module `numina::quadrature` integrates \f$\int_a^b f(x)\,dx\f$ on a finite
interval, and on the infinite intervals \f$[a,\infty)\f$, \f$(-\infty,b]\f$ and
\f$(-\infty,\infty)\f$. Every function returns `std::expected<Result, Error>`, so a
failure is a value, not an exception.

The public entry points are in `dispatch.hpp`:

| Function | Interval | Backend |
|---|---|---|
| `integrate(f, a, b, opt)` | \f$[a,b]\f$ | default backend |
| `integrate_to_infinity(f, a, opt)` | \f$[a,\infty)\f$ | default backend |
| `integrate_from_infinity(f, b, opt)` | \f$(-\infty,b]\f$ | default backend |
| `integrate_whole_line(f, opt)` | \f$(-\infty,\infty)\f$ | default backend |

The default backend is QUADPACK when the library is built with `NUMINA_QUADPACK=ON`
(the `NUMINA_HAS_QUADPACK` macro is defined), and the native driver otherwise.
`Result::backend` says which one ran. The native driver stays available in
`numina::quadrature::native` in both builds.

## Native adaptive driver

`native::integrate` is an adaptive Gauss-Kronrod 7-15 rule: it bisects the
subinterval with the largest error estimate until the tolerance is met or
`max_subdivisions` is reached. `Options` holds `abs_tol` and `rel_tol`
(both \f$\ge 0\f$, default \f$10^{-10}\f$) and `max_subdivisions` (default 200).
`Result` holds `value`, `error`, `evaluations`, `subintervals` and `backend`.

The error estimate is not a guaranteed bound. The driver cross-checks the
subinterval sums against tanh-sinh, and it returns `ill_behaved_integrand`
instead of a false success when the two disagree.

## Fixed-node rules

`gauss_legendre.hpp` gives the \f$N\f$-point Gauss-Legendre rule, with nodes
computed by Newton iteration and cached. It is exact for polynomials of degree
\f$2N-1\f$ and is the right tool for smooth integrands with a known degree of
regularity. `gauss_kronrod.hpp` gives the 7-15 pair used by the adaptive driver.

## Endpoint singularities: tanh-sinh

`tanh_sinh.hpp` uses the double-exponential transformation. It resolves
integrable endpoint singularities such as \f$1/\sqrt{x}\f$ on \f$[0,1]\f$ with few
evaluations: a level \f$k\f$ costs about \f$7\cdot 2^k\f$ evaluations, and
\f$1/\sqrt{x}\f$ on \f$[0,1]\f$ needs 95 evaluations against 1820 for the adaptive driver
(measured with Clang 20 and libc++ 20, default tolerances).
It is always native, also in a QUADPACK build. A singularity so close to an end
of the interval that it falls below floating-point resolution is rejected with
`subdivision_underflow`.

## Infinite intervals

The three infinite-interval functions map the tail onto a finite interval. They
resolve the transformed interval only to floating-point precision near infinity,
so a non-integrable tail can return a finite value without an error. The caller
must know that the integral converges. An oscillatory tail such as
\f$\sin(x)/x\f$ stops with `max_subdivisions_reached`.

## Backends and accuracy

QUADPACK (Fortran, Jacob Williams' modernisation, BSD-3) is compared with
mpmath to 30 digits on twelve integrands. Its true error stays below the
declared error in every case, and it reaches \f$10^{-13}\f$ to \f$10^{-17}\f$
accuracy, including tails and singularities. The native driver does not meet the
tolerance on \f$x^{-0.9}\f$ over \f$[0,1]\f$ and on \f$x^{-1.5}\f$ over
\f$[1,\infty)\f$. In both cases it returns an error, not a value: on
\f$x^{-0.9}\f$ `max_subdivisions_reached`, on \f$x^{-1.5}\f$
`ill_behaved_integrand`. The failure is visible, and QUADPACK is the default
when it is linked. Extrapolation (QAGS/QAGI) in the native driver is
open work, see `TODO.md`, section 0b.

## Limits

- The native driver's error estimate is not a bound; use the tanh-sinh cross-check
  or QUADPACK when the tolerance must be guaranteed.
- Infinite intervals can lose a non-integrable tail silently (see above).
- The native driver does not handle \f$x^{-0.9}\f$ over \f$[0,1]\f$ and \f$x^{-1.5}\f$
  over \f$[1,\infty)\f$ at tight tolerances; QUADPACK does.
- The QUADPACK backend is verified on Linux with Clang 20 and libc++ 20 only.
  Windows (MinGW DLL and MSVC) is not verified.
