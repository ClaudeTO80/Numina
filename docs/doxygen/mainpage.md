Numina {#mainpage}
======

\htmlonly
<div class="numina-hero">
\endhtmlonly

<img src="numina-logo.jpg" alt="Numina logo, C++ general-purpose math library" width="360"/>

\htmlonly
</div>
\endhtmlonly

Numina is a C++23 storage layer for dense and sparse vectors and matrices. It
owns the memory once, in a layout that external numerical libraries can read
without copying it: BLIS and LAPACK for dense algebra, SuiteSparse (CHOLMOD and
UMFPACK) and Ginkgo for sparse algebra. Version 0.1.0.

The repository also contains the following numerical modules. Each has its own page: see
the list under **Modules** below.

This site has two readers in mind. The first part, **Application**, says what
the library does and gives the formulas it relies on. The second part,
**Technical**, is for those who build, test and extend it.

Namespaces
----------

| Namespace | Contents | Headers |
|---|---|---|
| `numina::matrix` | Storage: `DenseMatrix`, `CompressedMatrix`, `Arena`, `Topology`, reordering | `modules/storage/include/numina/*.hpp` |
| `numina::linalg` | Bindings to external solvers: LAPACK, sparse direct (SuiteSparse, UMFPACK), Ginkgo, Spectra | `modules/linalg/include/numina/backend/*.hpp` |
| `numina::approxima` | Interpolation and approximation (module) | `modules/interpolation/include/approxima/` |
| `numina::spectrum` | FFT and filters (module) | `modules/spectral/include/fft/` |
| `numina::ode` | Explicit, SDIRK (dense and sparse) and Radau IIA integrators, dense output and events, text right-hand sides (ExprTk) | `modules/ode/include/numina/ode/*.hpp` |
| `numina::quadrature` | 1D quadrature: Gauss-Legendre, adaptive Gauss-Kronrod, tanh-sinh, infinite intervals, optional QUADPACK | `modules/quadrature/include/numina/quadrature/*.hpp` |
| `numina::statistics` | Descriptive statistics, covariance and Pearson correlation, linear regression, normal distribution | `modules/statistics/include/numina/statistics/*.hpp` |
| `numina::special` | Gamma family, Dawson and Fresnel, exponential and trigonometric integrals, zeta and polylogarithm, hypergeometric series, orthogonal polynomials, elliptic integrals, Airy and integer-order Bessel functions | `modules/special/include/numina/special/*.hpp` |

Modules
-------

- \ref matrix_module "Storage" for dense and sparse matrices, orderings and I/O (`numina::matrix`).
- \ref linalg_module "Linear algebra backends" for LAPACK, SuiteSparse, UMFPACK, Ginkgo and Spectra (`numina::linalg`).
- \ref approxima_module "Approxima" for interpolation and approximation (`numina::approxima`).
- \ref spectrum_module "Spectrum++" for FFT and filters (`numina::spectrum`).
- \ref ode_module "ODE integrators" (`numina::ode`).
- \ref quadrature_module "1D quadrature" (`numina::quadrature`).
- \ref statistics_module "Statistics" (`numina::statistics`).
- \ref special_module "Special functions" (`numina::special`).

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
