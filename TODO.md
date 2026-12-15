# TODO — Numina development plan

Legend: `[x]` done and verified · `[ ]` to do · `[~]` partial.
References `§` point to the design document `design_storage_array_high_performance_c_23.md` (not included in the repository).

## 1. Dense storage

- [x] `AlignedAllocator<T, 64>` based on `operator new(..., align_val_t)` (§3.1)
- [x] `DenseMatrix<T>` column-major with `lda` padded to cache-line multiples (§3.2)
- [x] `std::mdspan` view with `layout_stride`, validation of `stride(0) == 1` (§3.2)
- [x] Move-only, with explicit move that empties the source, and explicit `clone()`
- [x] `resize()` reuses capacity; contents undefined after resize (documented choice)
- [x] `trim_to()` to release excess memory (§3.3)
- [x] BLAS range check **before** allocation (correction to the document)
- [ ] Micro-matrices `2x2`, `3x3`, `4x4` with inline dispatch (§3.4)
- [x] C++ wrappers for BLIS dense operations (`gemm`, `gemv`, `axpy`) using `to_blas()`, for float and double, with dimension and aliasing checks (`numina/backend/blas.hpp`). Verified with the BLIS build from `3rdParty/`, 158/158 checks (earlier run); re-run for 0.1.0 with OpenBLAS standing in for BLIS, 158/158
- [x] LAPACKE wrappers: `LUFactorization` (getrf/getrs), `CholeskyFactorization` (potrf/potrs, lower triangle), `symmetric_eigen` (syevd), which consume the matrix by move (`numina/backend/lapack.hpp`). Verified with LAPACK built against BLIS from `3rdParty/`, as in the README (earlier run); re-run for 0.1.0 with the system LAPACKE and OpenBLAS
- [~] QR factorization `QRFactorization<T>` (`numina/backend/lapack.hpp`), draft: `geqrf` + `ormqr` + `trtrs`, with `apply_qt`, `apply_q`, `r()` and `least_squares` for m ≥ n and full column rank. Calling functions `qr_factorize(A)` and `least_squares(A, B)` (matrix or `std::span` right-hand side) on top of the class. Rank test on |R_ii| against a threshold relative to the largest diagonal entry, reusing `singular_matrix`. Verified: 248/248 checks in `test_dense_ops` with OpenBLAS and LAPACKE 3.12 standing in for BLIS and the `3rdParty/` build (not yet with the `3rdParty/` build); swapping Qᵀ for Q makes 10 checks fail. Draft: not yet reviewed
- [ ] QR: caller-provided workspace, so that factorize and the apply calls do not allocate (today each call allocates its own LAPACK workspace)
- [ ] QR: rank-revealing least squares with column pivoting (`geqp3`, `gelsy`) instead of the diagonal threshold
- [ ] QR: minimum-norm solution for m < n (`gelsd` or LQ); today refused with `dimension_mismatch`
- [ ] QR: explicit Q (`orgqr`), only if a consumer needs it
- [ ] QR: dedicated error code for rank deficiency, instead of reusing `singular_matrix`
- [ ] Full `ILP64` support (today the flag changes `blas_int` to 64 bit, and `blas.hpp` rejects it with a `static_assert`)

## 2. Sparse storage

- [x] `CompressedMatrix<T, I, Major>` with aliases `SparseMatrixCSR` and `SparseMatrixCSC`
- [x] Three arrays aligned to 64 bytes, non-owning `CompressedView` (§4)
- [x] Assembly from triplets: sorting, summing of duplicates, one sequential pass (§4.2)
- [x] CSR↔CSC conversion in linear time, strictly increasing minor indices (§4.3, §4.5)
- [x] `update_values()` without reallocation (§4.1)
- [x] `validate()` checks monotonic pointers, ranges and ordering
- [ ] Explicit separation **topology / values** (`TopologyHandle`, §4.1): today the pattern is copied into each matrix
- [ ] Buffer reuse in CSR↔CSC conversion (§4.5): today `convert()` allocates the result
- [x] COO staging in arena (§4.2): `from_triplets` uses the arena and deduplicates in place, without the second buffer. The wrapper without an arena creates a service arena. Allocation count measured: 3 per call with an explicit arena (see section 6)
- [ ] Row/column reordering: RCM for bandwidth, AMD/COLAMD for fill-in (§4.3). Note: UMFPACK and CHOLMOD already reorder internally, so this is only needed for explicit control
- [ ] Basic sparse operations (SpMV, SpMM) on `CompressedMatrix`, today only through Ginkgo

## 3. Arena and temporaries

- [x] Linear checkpoint arena aligned to 64 bytes (§5): `numina/arena.hpp`, 153/153 checks, ASan/UBSan clean on arena and sparse
- [x] Zero-cost reset and view lifetime constraint (§5): `rollback()` and `reset()` restore the offset at no cost. Views taken after a checkpoint must not be used after rollback; this is documented, not enforced by the type
- [x] Arena used in staging
- [ ] Arena used in CSR↔CSC conversion (the result is still allocated in a `std::vector`)

## 4. Backends

### Ginkgo
- [x] `bind_csr()` zero-copy, verified by pointer; `copy_detected` if the library copies
- [x] `bind_vector()` zero-copy
- [x] Zero-copy verification prototype (`prototypes/`)
- [x] Iterative solver: GMRES(m) and BiCGSTAB with Jacobi preconditioner (`numina/backend/ginkgo_solvers.hpp`). Verified on the nonsymmetric matrix: error ~10⁻¹³, explicit results on non-convergence and invalid input
- [x] SPD solver (CG) with the same preconditioner: verified on the Laplacian, error ~10⁻¹³. The performance comparison with CHOLMOD stays in the benchmark section
- [ ] Build with OpenMP executor (`GINKGO_BUILD_OMP`) and tests of the binding on it
- [ ] CUDA/HIP build, to be evaluated when a GPU target exists
- [ ] Remove the prototype once the integration tests fully cover it

### SuiteSparse
- [x] `CholmodCholesky`: LLᵀ with `final_ll = 1`, upper triangle, rejects entries below the diagonal and non-positive-definite matrices
- [x] `UmfpackLU`: LU with `refactor()` that reuses the symbolic analysis and rejects different patterns
- [ ] Zero-copy verified for CHOLMOD and UMFPACK. Today the guarantee holds by construction: pointers are not checked as they are for Ginkgo
- [ ] Reduce the value copy in UMFPACK (today `nnz` extra doubles for iterative refinement)
- [ ] Silence or intercept the CHOLMOD warning for non-positive-definite matrices (today it goes to stderr)
- [ ] `int64` support (`cholmod_l_*`, `umfpack_dl_*`) for problems with `nnz` above `2³¹`
- [ ] Adapter for `SPQR` (orthogonal, least squares) and `KLU` (circuits), if needed

### Integration tests
- [x] Cross-backend: Ginkgo computes `b = A·x`, CHOLMOD and UMFPACK recover `x`
- [ ] Tests with real matrices (e.g. Matrix Market) instead of generated ones
- [ ] Tolerance regression tests: a threshold per backend, fixed and documented

## 5. Build, packaging and distribution

- [x] CMake with header-only `numina` target, options for tests, backends, benchmarks, prototypes
- [x] `std::mdspan` check at configure time, shared in `cmake/NuminaRequirements.cmake`
- [x] Same `std::mdspan` check in the installed package (`NuminaConfig.cmake`), with a message naming the toolchain (exercised with an `mdspan` stub)
- [x] Clang 20 + libc++ toolchain (`cmake/toolchains/`), without unused C or Fortran compilers
- [x] `scripts/fetch-3rdparty.sh` script with versions pinned in `3rdParty/versions.txt`
- [x] Dependencies built from `3rdParty/` with the README recipes (BLIS, LAPACKE, SuiteSparse, Ginkgo). Two corrections to the recipes: SuiteSparse does not use the Clang toolchain (it is pure C, and `-stdlib=libc++` in the link flags breaks the C compiler); LAPACK requires `gfortran`, which is not in the starting system
- [x] Project version 0.1.0 (`project()` in `CMakeLists.txt`), propagated to the package version file
- [x] MIT license (`LICENSE`)
- [ ] Verify `cmake --install` and `find_package(Numina)` from an external project with a real toolchain
- [x] GCC 16 job on Linux (`gcc-16-linux` in `ci.yml`, `ubuntu-toolchain-r/test` PPA): green on GitHub Actions in Release and Debug, on merge `21ef6fe`. `std::mdspan` is not in libstdc++ before GCC 16; Ubuntu's GCC 15 and GCC 14 do not have it
- [ ] CMake superbuild that builds the dependencies in `3rdParty/` (today the recipes are manual, in the README)
- [x] CI workflow (GitHub Actions) in `.github/workflows/ci.yml`: Clang 20 + libc++, ASan/UBSan, GCC 16 on Linux, MinGW-w64 on MSYS2, with a Release/Debug matrix. All seven jobs green on merge `21ef6fe` (run `49500115796`). Backends and dense operations are excluded from the workflow, see below
- [ ] API documentation with Doxygen (comments already in Doxygen style, the `Doxyfile` is missing)
- [ ] Backends (integration tests) and dense operations in the CI workflow: they need BLIS, LAPACKE, SuiteSparse and Ginkgo, to be installed in the job with the `3rdParty/` recipes

## 6. Benchmarks and performance

- [x] `bench_gemm`: storage against direct BLIS, with interleaved measurements and median of the ratio
- [~] **Reliable measurement** on a dedicated host (the figures below are from an earlier run): the current VM (2 vCPU) has ±5–20% noise and cannot confirm the 2–3% overhead target (design §). `bench_gemm` run with the `3rdParty/` build: overhead from −1% to +2% at 250, 500, 1001 and 1024, not conclusive given the noise
- [ ] SpMV benchmark: `CompressedMatrix` (via Ginkgo) against direct Ginkgo
- [ ] Factorization benchmark: CHOLMOD and UMFPACK, with and without `refactor()`
- [x] Count allocations in numerical loops (target: zero after warm-up, §2). `tests/test_alloc.cpp` replaces the global `operator new`/`operator delete` and asserts zero allocations after warm-up for: resize within capacity, views, moves, arena checkpoints, `update_values`, `view`/`validate`, and with BLAS/LAPACKE `gemm`, `gemv`, `axpy`, LU and Cholesky solves. Reported, not asserted: clone, trim_to, factorize, `symmetric_eigen`, `from_triplets` (3 per call), `convert` (4). Re-run for 0.1.0: 20 checks (storage and arena) and 30 checks (with BLAS and LAPACKE), 0 failures; the test also fails on a planted allocation. Not covered: Ginkgo and SuiteSparse backends (their libraries are not available in the verification environment)
- [ ] Measure the CSR↔CSC conversion cost normalized by `nnz`
- [ ] Check whether LAPACKE high-level routines call `malloc` internally: the `operator new` counter in `test_alloc.cpp` does not see it. The QR draft uses the `_work` variants, so it should not, but this is unverified
- [ ] Add QR (`factorize`, `apply_qt`, `least_squares`) to the allocation report of `test_alloc.cpp`, once the workspace item above is done

## 7. Code quality

- [x] Tests for storage, sparse, arena, backend integration and dense operations: 70 + 30 + 153 + 47 + 158 checks, with the `3rdParty/` build
- [x] Tests with ASan and UBSan, including leak detection
- [x] `-Wall -Wextra -Wpedantic -Werror` on the storage and sparse tests
- [x] `-Werror` also on the backend tests: built and passed with clang 18 + libc++ 18, Ginkgo 57101be, system SuiteSparse. It surfaced the deprecated `apply` call in Ginkgo, fixed with `apply_vector`
- [ ] Static analysis (clang-tidy) with the project configuration
- [ ] Robustness tests on malformed input (negative indices, huge nnz) beyond those already present
- [~] QR tests in `test_dense_ops.cpp`: residual of Qᵀ A = [R; 0], round trip Q (Qᵀ B) = B, norm preservation, consistent system recovered, least squares optimality (Aᵀ r = 0), rank deficiency, zero matrix, wide matrix refused. Run for `float` and `double`; not yet in the `3rdParty/` build

## 8. Known limitations

Taken from the README, to be fixed or documented:

- [ ] Only `int32` indices in the CHOLMOD and UMFPACK backends
- [ ] Value copy in UMFPACK for iterative refinement
- [ ] CHOLMOD warning on stderr
- [ ] Ginkgo only with the reference executor in the current build
- [ ] Dense operations only `float` and `double`, only LP64 (`ILP64` is rejected at compile time)
- [ ] Performance not measured reliably

## Proposed work order

1. ~~Iterative Ginkgo solver (GMRES/BiCGSTAB + Jacobi) as the third comparison.~~ Done.
2. Arena and COO staging (§4.2, §5): removes allocations in loops. Staging and arena are done; the remaining item is using the arena in CSR↔CSC conversion.
3. Allocation counting (§6). Done, see section 6.
4. Reliable benchmarks on a dedicated host (§6): without them, performance remains unproven.
5. Verified packaging (`cmake --install`, `find_package` from an external project) and CI run on GitHub Actions.
6. ~~LAPACK and BLIS wrappers for dense operations, now that linking is correct.~~ Done (see section 1), with the verification limits stated there.
7. Reduction of the UMFPACK copy and `int64` support.
