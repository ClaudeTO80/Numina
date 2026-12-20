Numina {#mainpage}
======

\htmlonly
<div class="numina-hero">
\endhtmlonly

<img src="numina-logo.jpg" alt="Numina logo, C++ general-purpose math library" width="100%"/>

\htmlonly
</div>
\endhtmlonly

Numina is a C++23 storage layer for dense and sparse vectors and matrices. It
owns the memory once, in a layout that external numerical libraries can read
without copying it: BLIS and LAPACK for dense algebra, SuiteSparse (CHOLMOD and
UMFPACK) and Ginkgo for sparse algebra. Version 0.1.0.

The repository also contains two numerical modules, documented in their own
namespaces: interpolation and approximation (`numina::approxima`) and the
spectral module, FFT and filters (`numina::spectrum`).

This site has two readers in mind. The first part, **Application**, says what
the library does and gives the formulas it relies on. The second part,
**Technical**, is for those who build, test and extend it.

Namespaces
----------

| Namespace | Contents | Headers |
|---|---|---|
| `numina::matrix` | Storage: `DenseMatrix`, `CompressedMatrix`, `Arena`, `Topology`, reordering | `include/numina/*.hpp` |
| `numina::linalg` | Bindings to external solvers: BLAS, LAPACK, sparse direct, Ginkgo | `include/numina/backend/*.hpp` |
| `numina::approxima` | Interpolation and approximation (module) | `modules/interpolation/include/approxima/` |
| `numina::spectrum` | FFT and filters (module) | `modules/spectral/include/fft/` |
| `numina::ode` | Explicit, SDIRK (dense and sparse) and Radau IIA integrators, dense output and events, text right-hand sides (ExprTk) | `include/numina/ode/*.hpp` |

Application
===========

What the library provides
-------------------------

- **Dense matrices** in column-major order, with the leading dimension padded
  to a cache line, so that every column starts on a 64-byte boundary. See
  matrix::DenseMatrix.
- **Sparse matrices** in compressed row (CSR) or compressed column (CSC) form,
  with a sparsity pattern that can be shared between matrices. See
  matrix::CompressedMatrix.
- **Temporary buffers** from a fixed-capacity arena with checkpoints. See
  matrix::Arena.
- **Fill-reducing orderings** for sparse matrices: reverse Cuthill-McKee,
  minimum degree, approximate minimum degree, and a COLAMD-style column order.
  See matrix::reverse_cuthill_mckee(), matrix::approximate_minimum_degree_order(),
  and matrix::colamd_order().
- **Solvers**: dense LU, Cholesky, least squares with QR, symmetric and
  nonsymmetric eigenproblems, SVD (linalg, `lapack.hpp`); sparse Cholesky and
  LU (`suitesparse.hpp`, `umfpack.hpp`); Krylov solvers (`ginkgo_solvers.hpp`).

ODE integrators
---------------

The module `numina::ode` integrates \f$y' = f(t,y)\f$ on dense state vectors.
The right-hand side is a callable `void(double, span<const double>, span<double>)`
or, with the optional ExprTk backend, a list of text equations. Every driver
returns `std::expected<Solution, Error>`. A Solution holds the accepted points,
the derivatives where the driver computes them, and the counters in
ode::Stats.

| Driver | Header | Method | Typical use |
|---|---|---|---|
| ode::integrate() | explicit_rk.hpp | Dormand-Prince 5(4), FSAL, adaptive | non-stiff problems |
| ode::integrate_fixed() | explicit_rk.hpp | any explicit tableau, fixed step | order checks |
| ode::integrate_implicit() | implicit.hpp | SDIRK, dense LU | stiff, dense Jacobian |
| ode::integrate_implicit_sparse() | implicit_sparse.hpp | SDIRK, colored Jacobian, UMFPACK | stiff, sparse Jacobian |
| ode::integrate_radau5() | radau.hpp | Radau IIA, order 5, step doubling | stiff, high accuracy |
| ode::make_dense_output(), ode::interpolate(), ode::find_events() | events.hpp | cubic Hermite output, bisection | post-processing |
| ode::ExpressionSystem, ode::integrate_expression() | expression.hpp | text right-hand sides (ExprTk) | parameter sweeps |

The tableaux are in tableau.hpp: `rk4`, `dormand_prince_5_4`, `euler`,
`midpoint`, `heun`, `kutta3` (explicit), `alexander_sdirk2` and `sdirk_3_2`
(diagonally implicit). Any tableau with the same structure can be passed to the
drivers.

### Explicit error control

A tableau with an embedded pair \f$\hat b\f$ gives a local error estimate with no
extra evaluation of \f$f\f$. The error of each component is scaled by the
tolerances,
\f[
  \mathrm{err} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}
    \left(\frac{e_i}{\mathrm{atol} + \mathrm{rtol}\,\max(|y_i|,\,|y_i^{\mathrm{new}}|)}\right)^{2}},
  \qquad e = h\sum_j (b_j - \hat b_j)\,k_j .
\f]
A step is accepted when \f$\mathrm{err}\le 1\f$. The next step size is
\f[
  h_{\mathrm{new}} = h\cdot\operatorname{clamp}\!\left(0.9\,\mathrm{err}^{-1/(q+1)},\,0.2,\,5\right),
\f]
with \f$q = \min(p,\hat p)\f$ the lower of the two orders. A rejected step uses the
same formula with an upper clamp of 1. The implementation is ode::integrate()
in explicit_rk.hpp, with `detail::scaled_error_norm` and the FSAL reuse of the last
stage.

### Stiff integration: SDIRK

For a diagonally implicit tableau with \f$a_{ii}=\gamma\f$ every stage solves
\f[
  k_i = f\!\left(t + c_i h,\; y + h\sum_{j<i} a_{ij}k_j + h\gamma\,k_i\right),
  \qquad
  y_{n+1} = y_n + h\sum_i b_i k_i .
\f]
Each attempt forms and factors \f$M = I - h\gamma J\f$ once, and every stage uses
simplified Newton iterations with this matrix. The Jacobian \f$J\f$ is not rebuilt
at every step. It is reused until one of these holds: it is older than
`kJacobianMaxAge` attempts, a step fails while the Jacobian is reused, or a Newton
correction is more than half the previous one. In the last case the Jacobian is
rebuilt at the current point, once per attempt. The implementation is
ode::integrate_implicit() in implicit.hpp, with the policy `detail::DenseNewton`.

Stability is given by the stability function
\f[
  R(z) = 1 + z\,b^{T}(I - zA)^{-1}\mathbf{1}.
\f]
Two properties matter here:

- **Alexander, order 2** (`alexander_sdirk2`), \f$\gamma = 1-\sqrt{2}/2\f$. The
  method is L-stable: \f$R(z)\to 0\f$ as \f$z\to-\infty\f$. Its embedded weights are
  \f$\hat b = (1, 0)\f$, so the error estimate \f$h\gamma(k_2-k_1)\f$ is of order 1.
  The controller therefore uses \f$q=1\f$ and takes more steps than the order would
  require.
- **SDIRK 3(2)** (`sdirk_3_2`), \f$\gamma\f$ the root in \f$(0,1)\f$ of
  \f$6\gamma^3-18\gamma^2+9\gamma-1=0\f$, \f$\gamma\approx 0.4358665\f$. The method is
  order 3, stiffly accurate (\f$b\f$ equals the last row of \f$A\f$) and A-stable,
  hence L-stable. The embedded order-2 solution has \f$\hat b_3 = 0\f$, which fixes
  \f$\hat b_1\f$ and \f$\hat b_2\f$ uniquely.

Both tableaux satisfy their order conditions and have \f$\max|R(i\omega)| = 1\f$ on
the imaginary axis, checked numerically when this page was written.

### Stiff integration: Radau IIA

ode::integrate_radau5() uses the three-stage Radau IIA method, with nodes
\f$c = \left(\tfrac{4-\sqrt6}{10},\,\tfrac{4+\sqrt6}{10},\,1\right)\f$. It has order 5,
stage order 3, and it is stiffly accurate and L-stable. The stage derivatives
\f$K = (K_1,K_2,K_3)\f$ solve the \f$3n\times 3n\f$ system with Newton matrix
\f[
  M = I_{3n} - h\,(A\otimes J),
\f]
factored with `detail::lu_factor` at every step of the attempt: an attempt is three
steps (one of size h, two of size h/2), and each one rebuilds its own Jacobian and
factorization. A stage is converged when its
correction is at most \f$10^{-3}\,(\mathrm{atol}+\mathrm{rtol}\max|y_i|)\f$.

Error control is step doubling. One step of size \f$h\f$ gives \f$y_{h}\f$, and two
steps of size \f$h/2\f$ give \f$y_{h/2,2}\f$. With \f$p=5\f$ the local error of the
accepted result is
\f[
  \mathrm{err} = \frac{y_{h} - y_{h/2,2}}{2^{p}-1},
\f]
and the controller of the previous section applies with exponent \f$1/(p+1)\f$. Each
attempt costs three steps, which is more than the embedded estimate of the
explicit and SDIRK drivers. Radau IIA has no embedded pair of the same form, so
step doubling is the available estimate.

### Dense output and event location

Between two accepted points \f$t_k\f$ and \f$t_{k+1}\f$, with \f$h=t_{k+1}-t_k\f$ and
\f$s=(t-t_k)/h\f$, ode::interpolate() uses the cubic Hermite interpolant
\f[
  y(t) = h_{00}(s)\,y_k + h\,h_{10}(s)\,f_k + h_{01}(s)\,y_{k+1} + h\,h_{11}(s)\,f_{k+1},
\f]
\f[
  h_{00}=2s^3-3s^2+1,\quad h_{10}=s^3-2s^2+s,\quad h_{01}=-2s^3+3s^2,\quad h_{11}=s^3-s^2 .
\f]
Its error is \f$O(h^4)\f$ on each step. The derivatives \f$f_k\f$ are taken from
Solution::dydt when the driver stored them (FSAL, SDIRK and Radau drivers). Otherwise
ode::make_dense_output() evaluates \f$f\f$ once per point.

An event is a sign change of \f$g(t,y)\f$ between consecutive accepted points.
ode::find_events() locates the root by bisection on the interpolant, so \f$f\f$ is
not called during the search. The limits are these:

- two crossings inside one step cancel in the sign and are both missed;
- a touch without a sign change is not an event;
- the location is only as accurate as the interpolant, and a tighter tolerance
  reduces both risks.

Events are located after the integration. The driver does not stop at an event.

### Sparse Jacobian

ode::integrate_implicit_sparse() estimates \f$J\f$ by forward differences over a
column coloring of the sparsity pattern. Columns that share no row are perturbed
together, so a rebuild costs one evaluation of \f$f\f$ per color, not per
component. The pattern must contain every nonzero of \f$J\f$, and the diagonal is
added internally. The Newton matrix has the same pattern at every step, so UMFPACK
refactors it with `refactor()` and reuses the symbolic analysis.

### Text right-hand sides

ode::ExpressionSystem compiles one equation per component with ExprTk. It is
callable exactly like a lambda, so every driver accepts it unchanged. Parameters
are bound by reference, so `set_parameter()` changes the value seen by the next
evaluation without recompiling. The backend is optional: it is built with the
CMake option `NUMINA_EXPRTK` and needs `3rdParty/exprtk`.

### Limits

- The error estimate is local. The global error accumulates over the steps and is
  not bounded by the tolerance.
- The implicit drivers use a Jacobian that may be older than the step. The
  stiff accuracy tests measure what this costs.
- The estimate of Alexander's method has order 1, so it is pessimistic and the
  controller takes more steps than the order would require. Higher-order embedded
  pairs for this method are not implemented yet.
- Infinite integration intervals and differential-algebraic systems are not
  supported.

### References

1. J. R. Dormand, P. J. Prince, *A family of embedded Runge-Kutta formulae*, J.
   Comput. Appl. Math. 6(1), 1980, pp. 19-26,
   [doi:10.1016/0771-050X(80)90013-3](https://doi.org/10.1016/0771-050X(80)90013-3).
   Dormand-Prince 5(4) in ode::dormand_prince_5_4.
2. R. Alexander, *Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s*,
   SIAM J. Numer. Anal. 14(6), 1977, pp. 1006-1021,
   [doi:10.1137/0714068](https://doi.org/10.1137/0714068). Source of
   ode::alexander_sdirk2.
3. E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential Equations
   I: Nonstiff Problems*, 2nd ed., Springer, 1993. Explicit Runge-Kutta methods,
   order conditions and step size control.
4. E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and
   Differential-Algebraic Problems*, 2nd ed., Springer, 1996. SDIRK methods, Radau
   IIA (Chapter IV), stability functions and the Robertson problem.
5. H. H. Robertson, *The solution of a set of reaction rate equations*, in:
   J. Walsh (ed.), Numerical Analysis: An Introduction, Academic Press, 1966.
   Stiff test problem used in the implicit and Radau tests.
6. A. Partow, *ExprTk: the C++ Mathematical Expression Toolkit*, MIT license,
   [github.com/ArashPartow/exprtk](https://github.com/ArashPartow/exprtk). Pinned
   in `3rdParty/versions.txt`.
7. T. A. Davis, *Algorithm 832: UMFPACK, an unsymmetric-pattern multifrontal method*,
   ACM Trans. Math. Softw. 30(2), 2004. Sparse LU of
   ode::integrate_implicit_sparse().

Source files: explicit_rk.hpp, tableau.hpp, implicit.hpp, dense_lu.hpp,
implicit_sparse.hpp, radau.hpp, events.hpp, expression.hpp, error.hpp in
`include/numina/ode/`. Tests in `tests/test_ode*.cpp`, built by the CMake targets
`numina_ode*`.

Storage formulas
----------------

### Dense padded leading dimension

For a matrix with \f$m\f$ rows and \f$L=64/\texttt{sizeof}(T)\f$ elements per cache
line, the leading dimension is
\f[
  \operatorname{lda}(m) = \left\lceil \frac{\max(m,1)}{L} \right\rceil L .
\f]
The element \f$(i,j)\f$ is at offset \f$i+j\cdot\operatorname{lda}\f$ in the buffer. The
padding does not change any value; it only moves the start of each column.

### Compressed sparse row

A matrix \f$A\in\mathbb{R}^{m\times n}\f$ with \f$\mathrm{nnz}\f$ stored entries is held
by three arrays: \f$\mathrm{row\_ptr}\in\mathbb{Z}^{m+1}\f$,
\f$\mathrm{col\_idx}\in\mathbb{Z}^{\mathrm{nnz}}\f$ and \f$\mathrm{values}\in\mathbb{R}^{\mathrm{nnz}}\f$,
with \f$\mathrm{row\_ptr}[0]=0\f$ and \f$\mathrm{row\_ptr}[m]=\mathrm{nnz}\f$. The matrix-vector
product is
\f[
  y_i = \sum_{k=\mathrm{row\_ptr}[i]}^{\mathrm{row\_ptr}[i+1]-1} \mathrm{values}[k]\; x_{\mathrm{col\_idx}[k]} .
\f]

### Assembly from triplets

A list of entries \f$(r_k, c_k, v_k)\f$ is assembled into \f$a_{ij}=\sum_{k:\,r_k=i,\,c_k=j} v_k\f$.
Duplicates are summed, which is the usual rule for finite-element assembly.
See matrix::CompressedMatrix::from_triplets().

### Conversion between CSR and CSC

The conversion is a counting sort, in \f$O(\mathrm{nnz}+m+n)\f$. The minor indices of
the result are strictly increasing, because the source is read in major order.

Reordering
----------

A reordering is a permutation \f$\pi\f$ with \f$\pi[k]\f$ the original index in
position \f$k\f$. The symmetric permutation of a square matrix is
\f$P A P^{\mathsf T}\f$, with entries \f$(k,l)\mapsto A_{\pi[k],\pi[l]}\f$. The quality of an
order is measured by:

- **Bandwidth**, \f$\beta(A)=\max_{a_{ij}\neq 0}|i-j|\f$. Reverse Cuthill-McKee
  reduces it, which makes banded factorizations cheaper.
- **Fill-in**, the new nonzeros created by a factorization. For a Cholesky
  factor \f$L\f$ of \f$P A P^{\mathsf T}\f$,
  \f[
    \mathrm{fill}(\pi) = \#\{(i,j): i>j,\ L_{ij}\neq 0\} - \#\{(i,j): i>j,\ a_{ij}\neq 0\} .
  \f]
  Minimum degree and approximate minimum degree choose, at each step, the node
  of smallest degree in the elimination graph.
  matrix::elimination_fill() computes the count without factorizing.

For column orders (LU and QR), the measure is the fill of the Cholesky factor
of \f$A^{\mathsf T}A\f$ in column order, which bounds the fill of the QR factor. See
matrix::column_fill().

Error model
-----------

Operations that depend on user input do not throw. They return
`std::expected<T, numina::Error>`. The error codes are listed in
numina::Error, with a short description from numina::to_string(). For example,
a dimension that does not match the operation gives `dimension_mismatch`, and a
singular LU pivot gives `singular_matrix`. Sparse assembly that cannot obtain
its pointer array reports `allocation_failed`; `DenseMatrix::resize()` reports
`size_overflow` or `blas_int_overflow` through the same type.

Technical
=========

Zero-copy rule
--------------

A binding to an external library must pass the pointer held by the Numina
object, and never a copy. Three rules enforce this:

1. The dense bindings take the buffers from `to_blas()` or `blas_from_view()`, which
   check the leading dimension and the range of `blas_int` before the call.
2. The Ginkgo bindings build Ginkgo's views themselves, and compare the pointers
   Ginkgo reports with the Numina buffers. A mismatch returns `copy_detected`.
3. The SuiteSparse and UMFPACK bindings pass the CSC arrays directly. UMFPACK's
   prototypes take them as `const`, so the library cannot modify them.

Lifetime: a bound object does not own its data. The Numina matrix must outlive
it, and its structure must not change while it is in use.

Factorizations overwrite their input, so they take the matrix by value. A caller
that needs the original passes `clone()`.

Topology sharing
----------------

A sparsity pattern (matrix::Topology) is immutable and shared through a
`std::shared_ptr`. Several matrices with the same pattern store it once, and only
the values are per matrix. `update_values()` replaces the values without touching
the pattern and without allocating, which is the path for time steps and Newton
iterations. The symbolic analysis of UMFPACK depends only on the pattern, so
`refactor()` reuses it.

Build and test
--------------

The storage layer has no external dependency. It needs `std::mdspan`, which is
available in libc++ 20:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The backend tests are switched on separately, with `NUMINA_BUILD_DENSE_OPS_TESTS`,
`NUMINA_BUILD_BACKEND_TESTS` and `NUMINA_BUILD_SPARSE_DIRECT_TESTS`. The ODE text
right-hand sides need `NUMINA_EXPRTK=ON`, and the sparse SDIRK tests need
`NUMINA_BUILD_ODE_SPARSE_TESTS=ON` with SuiteSparse. The full
procedure, with the external dependencies, is in the README.

Documentation conventions
-------------------------

- Functions that can fail document their `\return` in terms of the `Error`
  codes. Where a file has a design rule (zero-copy, lifetime, aliasing), the file
  header states it.
- Formulas are written in LaTeX between `\f$...\f$` (inline) or `\f[...\f]`
  (display). They are rendered by MathJax in the HTML output.
- Links between entities use `\ref` and `\see`.
- Comments are in English.

To regenerate this site locally:

```
doxygen docs/doxygen/Doxyfile
```

The output goes to `docs/doxygen/html/`. Warnings are written to
`docs/doxygen/doxygen-warnings.log`.
