Special functions {#special_module}
=================

The module `numina::special` implements classical special functions: the gamma family,
Dawson and Fresnel integrals, exponential and trigonometric integrals, the Riemann zeta
function and the polylogarithm, the hypergeometric series \f${}_1F_1\f$ and \f${}_2F_1\f$,
the classical orthogonal polynomials, the complete elliptic integrals, the Airy functions
and Bessel functions of integer order. It is header-only and depends only on the C++
standard library.

Every function that can leave its domain or fail to converge returns
`std::expected<double, SpecialError>`. Functions that are total on their domain, such as the
polynomials of a fixed degree, return the value directly, except that a negative degree is
still an error. The error enumeration is `SpecialError`, with the values `domain`,
`not_converged` and `overflow`. A function documents its own domain. Outside that domain it
returns an error, never a silent value.

## Gamma family

Header `numina/special/gamma.hpp`.

- `digamma(x)`: \f$\psi(x) = \Gamma'(x)/\Gamma(x)\f$. Reflection for \f$x<0\f$, upward recurrence
  to \f$x \ge 10\f$, then the asymptotic expansion through \f$B_{14}\f$.
- `gamma_p(a, x)`, `gamma_q(a, x)`: the regularized incomplete gamma functions
  \f$P(a,x)\f$ and \f$Q(a,x)\f$. The power series is used for \f$x < a+1\f$ and Legendre's
  continued fraction, evaluated with the modified Lentz method, otherwise.
- `beta(a, b)`, `log_beta(a, b)`: Euler's beta function for \f$a, b > 0\f$, computed from
  \f$\log\Gamma\f$. `beta` is \f$\exp(\text{log\_beta})\f$, so its relative error grows with
  \f$|\log B|\f$.

## Integrals

- `dawson(x)` (`numina/special/error_integrals.hpp`): \f$F(x) = e^{-x^2}\int_0^x e^{t^2}\,dt\f$,
  by a series of positive terms for \f$|x| < 25\f$ and by the asymptotic series beyond.
- `fresnel_s(x)`, `fresnel_c(x)` (same header): \f$S(x)\f$ and \f$C(x)\f$ with the
  \f$\pi t^2/2\f$ convention, by the Maclaurin series. Accepted for \f$|x| \le 3\f$.
- `expint_e1(x)`, `expint_en(n, x)`, `expint_ei(x)` (`numina/special/exponential_integrals.hpp`):
  \f$E_1\f$, \f$E_n\f$ for integer \f$n \ge 0\f$, and \f$\mathrm{Ei}\f$. The series is used for
  \f$x < 1\f$, the continued fraction for \f$x \ge 1\f$. \f$\mathrm{Ei}(x)\f$ for \f$x<0\f$ is
  computed as \f$-E_1(-x)\f$, which avoids cancellation.
- `si(x)`, `ci(x)`, `shi(x)`, `chi(x)` (`numina/special/trig_integrals.hpp`): the sine and
  cosine integrals and their hyperbolic counterparts, by Maclaurin series.
  \f$\mathrm{Si}\f$ and \f$\mathrm{Ci}\f$ are accepted for \f$|x| \le 20\f$ (\f$x>0\f$ for
  \f$\mathrm{Ci}\f$).

## Zeta and polylogarithm

Header `numina/special/zeta_polylog.hpp`.

- `riemann_zeta(s)`: \f$\zeta(s)\f$ for real \f$s > 1\f$, by the Euler-Maclaurin formula with
  ten leading terms and eight Bernoulli correction terms.
- `polylog(s, z)`: \f$\mathrm{Li}_s(z) = \sum_{k\ge1} z^k/k^s\f$ for real \f$s\f$ and real
  \f$|z| < 1\f$.

## Hypergeometric series

Header `numina/special/hypergeometric.hpp`.

- `hyp1f1(a, b, z)`: the confluent function \f${}_1F_1(a;b;z)\f$ for any real \f$z\f$.
- `hyp2f1(a, b, c, z)`: the Gauss function \f${}_2F_1(a,b;c;z)\f$ for \f$|z| < 1\f$.

Both sum the series directly. For \f$_1F_1\f$ with large negative \f$z\f$, and for
\f$_2F_1\f$ with \f$|z|\f$ close to 1, the summation can cancel or converge slowly.

## Orthogonal polynomials

Header `numina/special/orthogonal_polynomials.hpp`. Each function takes an integer degree
\f$n \ge 0\f$ and evaluates the three-term recurrence.

| Function | Polynomial | Convention |
|---|---|---|
| `legendre(n, x)` | \f$P_n(x)\f$ | standard |
| `chebyshev_t(n, x)` | \f$T_n(x)\f$ | \f$T_n(\cos\theta) = \cos n\theta\f$ |
| `chebyshev_u(n, x)` | \f$U_n(x)\f$ | \f$U_n(\cos\theta)\,\sin\theta = \sin(n+1)\theta\f$ |
| `hermite_h(n, x)` | \f$H_n(x)\f$ | physicists', weight \f$e^{-x^2}\f$ |
| `laguerre(n, alpha, x)` | \f$L_n^{(\alpha)}(x)\f$ | generalized, \f$\alpha > -1\f$ |
| `jacobi(n, alpha, beta, x)` | \f$P_n^{(\alpha,\beta)}(x)\f$ | \f$\alpha,\beta > -1\f$; Legendre when both are zero |

## Elliptic integrals

Header `numina/special/elliptic.hpp`. With the parameter \f$m = k^2\f$:

\f[
K(m) = \int_0^{\pi/2} \frac{d\theta}{\sqrt{1 - m\sin^2\theta}}, \qquad
E(m) = \int_0^{\pi/2} \sqrt{1 - m\sin^2\theta}\,d\theta .
\f]

`ellint_k(m)` is defined for \f$0 \le m < 1\f$, since \f$K\f$ diverges at \f$m = 1\f$.
`ellint_e(m)` is defined for \f$0 \le m \le 1\f$. Both use the arithmetic-geometric mean:
\f$K = \pi/(2M)\f$, where \f$M\f$ is the limit of the AGM of \f$1\f$ and \f$\sqrt{1-m}\f$, and
\f$E = K\bigl(1 - \sum_{n\ge0} 2^{n-1} c_n^2\bigr)\f$ with \f$c_0 = \sqrt{m}\f$.

## Airy and Bessel functions

- `airy_ai(x)`, `airy_bi(x)` (`numina/special/airy.hpp`): the Maclaurin representation with
  \f$f\f$ and \f$g\f$, accumulated in `long double`. Accepted for \f$|x| \le 5\f$.
- `bessel_j(n, x)`, `bessel_i(n, x)` (`numina/special/bessel.hpp`): \f$J_n\f$ and \f$I_n\f$
  for integer \f$n \ge 0\f$. The series for \f$J_n\f$ is accepted for \f$|x| \le 20\f$.
- `spherical_bessel_j(n, x)`: \f$j_n(x)\f$ for integer \f$n \ge 0\f$, with \f$|x| \le 20\f$.

## Accuracy

The accuracy figures below were measured against mpmath 1.3.0 at 30 digits, at the edges of the
accepted domains, with GCC 13 and `long double` of 80 bits.

| Function | Argument | Measured relative error |
|---|---|---|
| `airy_ai`, `airy_bi` | \f$\lvert x\rvert = 5\f$ | below \f$4\cdot10^{-14}\f$ |
| `bessel_j` | \f$\lvert x\rvert = 20\f$, \f$n\le5\f$ | below \f$3\cdot10^{-12}\f$ |
| `si` | \f$x = 20\f$ | about \f$10^{-13}\f$ |
| `ci` | \f$x = 20\f$ | about \f$4\cdot10^{-12}\f$ |
| `fresnel_s`, `fresnel_c` | \f$\lvert x\rvert = 3\f$ | about \f$2\cdot10^{-15}\f$ |
| `riemann_zeta` | \f$s\in[1.001, 30]\f$ | below \f$3\cdot10^{-16}\f$ |

On platforms where `long double` is the same as `double` (MSVC, for instance), the figures above
do not hold, and the series near the edges of the domain lose most of their precision.

## Not implemented yet

Bessel functions of the second kind \f$Y_n\f$, the modified Bessel functions \f$K_n\f$, the Hankel
functions, Bessel functions of non-integer order, the Kelvin functions, the Whittaker and
Mathieu functions, the Weierstrass \f$\wp\f$ function, the Jacobi elliptic functions
\f$\mathrm{sn}\f$, \f$\mathrm{cn}\f$, \f$\mathrm{dn}\f$, the incomplete elliptic integrals, the
Legendre functions of the second kind and the associated Legendre functions. The domain limits
above are also open items: the Airy functions beyond \f$|x| = 5\f$, the Fresnel integrals beyond
\f$|x| = 3\f$, the asymptotic expansions of \f$\mathrm{Si}\f$ and \f$\mathrm{Ci}\f$, and the zeta
function for \f$s \le 1\f$. The open items are listed in `TODO.md`, section 0e.

`erf`, `erfc`, `tgamma` and `lgamma` are not wrapped, because `<cmath>` provides them.
