Linear Algebra Backends {#linalg_module}
========================================

The module `numina::linalg` binds Numina storage to the external solvers. Its
headers are in `modules/linalg/include/numina/backend/`, and its target is the
`Numina::linalg` interface library. Every backend is optional: a build that does
not enable one does not need its library.

The BLAS wrappers (`gemm`, `gemv`, `axpy`) are in `modules/storage/include/numina/backend/blas.hpp`,
in the same namespace. They stay with the storage because `DenseMatrix` arithmetic
calls them, and storage does not depend on this module.

| Header | Backend | Content |
|---|---|---|
| `lapack.hpp` | LAPACKE | LU and Cholesky factorizations; symmetric eigenproblems, all eigenvalues or a range by index or by value interval; nonsymmetric eigenproblems with left and right eigenvectors; singular values; real Schur form; QR factorization and least squares, including the pivoted minimum-norm solver |
| `suitesparse.hpp` | CHOLMOD | `CholmodCholesky`: \f$LL^T\f$ factorization of a symmetric positive definite matrix |
| `umfpack.hpp` | UMFPACK | `UmfpackLU`: LU factorization of a sparse matrix, with `refactor()`, which reuses the symbolic analysis for a matrix with the same pattern |
| `sparse_direct.hpp` | CHOLMOD and UMFPACK | `factorize_sparse()`: a generic entry point. It analyzes the matrix and chooses CHOLMOD or UMFPACK, with a fallback, or uses the one requested |
| `ginkgo.hpp` | Ginkgo | Zero-copy binding of a CSR matrix and of vectors to Ginkgo |
| `ginkgo_solvers.hpp` | Ginkgo | Krylov solvers with a Jacobi preconditioner: CG for symmetric positive definite systems, BiCGSTAB and GMRES(m) otherwise |
| `spectra.hpp` | Spectra | Partial eigenproblems: Lanczos for symmetric sparse matrices, Arnoldi for general dense and sparse ones, with the selection rules of Spectra. The matrices are read in place |

## Build options

- `NUMINA_BLIS_DIR`: the install prefix of BLIS, which provides `cblas.h` and
  `libblis`;
- `NUMINA_LAPACK_DIR`: the install prefix of LAPACK with LAPACKE;
- `NUMINA_SUITESPARSE_DIR`: the install prefix of SuiteSparse;
- Ginkgo and Spectra are found through `CMAKE_PREFIX_PATH`.

The option that enables each group of tests is listed in the README, under
the CMake options.

## Source files and tests

Headers in `modules/linalg/include/numina/backend/`. Tests in
`modules/linalg/tests/`, built by the CMake targets `numina_dense_ops`,
`numina_sparse_direct`, `numina_spectra` and `numina_backends`.
