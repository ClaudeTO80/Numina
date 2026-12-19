# Numina

[![CI](https://github.com/ClaudeTO80/Numina/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ClaudeTO80/Numina/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](CMakeLists.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue)](CMakeLists.txt)
[![Compilers](https://img.shields.io/badge/compilers-Clang%2020%20%7C%20GCC%2016%20%7C%20MinGW--w64-lightgrey)](#continuous-integration)

Storage layer for dense and sparse vectors and matrices in C++23. It is designed
to be passed without copies to BLIS, LAPACK, SuiteSparse (CHOLMOD, UMFPACK), Ginkgo
and Spectra.

The development plan and open tasks are in [TODO.md](TODO.md).

## Repository contents

| Path | Contents |
|---|---|
| `include/numina/aligned_allocator.hpp` | Allocator aligned to 64 bytes, constant `kAlignment` |
| `include/numina/dense_matrix.hpp` | `DenseMatrix<T>`: column-major, padded `lda`, `std::mdspan` views, `to_blas()` |
| `include/numina/dense_arith.hpp` | Operators of `DenseMatrix` (`+`, `-`, unary `-`, scalar `*` and `/`, matrix `*` through BLIS `gemm` for float and double, compound forms), plus `hadamard`, `approx_equal` and `block` views. Requires CBLAS |
| `include/numina/sparse_matrix.hpp` | `CompressedMatrix<T,I,Major>`, aliases `SparseMatrixCSR` and `SparseMatrixCSC`, `Triplet<T>`, the shared `Topology` / `TopologyHandle` pattern, `scale_values` |
| `include/numina/sparse_arith.hpp` | Scalar operators of `CompressedMatrix` (`*`, `*=`), which keep the sparsity pattern shared. No BLAS |
| `include/numina/compare.hpp` | Element-wise comparisons of `DenseMatrix` as named functions (`compare_three_way`, `less`, `less_equal`, `greater`, `greater_equal`, `equal`), not overloaded operators. `compare_three_way` gives -1, 0, 1; the others 0/1 masks. `std::expected<DenseMatrix<int>, Error>`. No BLAS |
| `include/numina/sparse_compare.hpp` | Same comparisons for `CompressedMatrix`, result in `CompressedMatrix<int, I, M>`. Relations that are zero on two zeros keep the result sparse; `less_equal`, `greater_equal` and `equal` store every position. No BLAS |
| `include/numina/ordering.hpp` | Reordering: symmetric (`reverse_cuthill_mckee`, `approximate_minimum_degree_order`, `minimum_degree_order`, `permute_symmetric`) and column (`colamd_order`, `permute_columns`, `column_fill`), plus `elimination_fill` |
| `include/numina/io/matrix_market.hpp` | Matrix Market `coordinate` format for `CompressedMatrix` (real, integer, pattern; general, symmetric, skew-symmetric): `read` and `write` for CSR and CSC. Header-only, no mdspan |
| `include/numina/io/matrix_market_dense.hpp` | Matrix Market `array` format for `DenseMatrix` (real, integer; general, symmetric, skew-symmetric): `read_dense` and `write_dense`. Needs `DenseMatrix`, hence `std::mdspan` |
| `include/numina/io/harwell_boeing.hpp` | Harwell-Boeing for `CompressedMatrix` in CSC (RUA, RSA, RZA): `read` and `write`, with Fortran fixed-width descriptors (`Iw`, `Ew.d`, `Dw.d`, `Fw.d`). Right-hand sides are not read |
| `include/numina/io/io_error.hpp`, `include/numina/io/detail.hpp` | `IoError` codes and `ParseError` (with the 1-based line number), and internal parsing helpers |
| `include/numina/sparse_matrix.hpp` (`from_compressed`) | Builds a matrix from raw pointer, index and value arrays, copied and validated, for the readers |
| `include/numina/error.hpp` | `Error` enum, used with `std::expected` |
| `include/numina/arena.hpp` | Linear arena with checkpoints, aligned to 64 bytes |
| `include/numina/backend/blas.hpp` | `gemm`, `gemv`, `axpy` on `DenseMatrix` through CBLAS (BLIS) |
| `include/numina/backend/lapack.hpp` | `LUFactorization`, `CholeskyFactorization`, `symmetric_eigen` and `symmetric_eigenvalues` (with `EigenDriver`: divide-and-conquer or QR iteration), `symmetric_eigen_by_index` and `symmetric_eigenvalues_by_index` (a range of the eigenvalues, selected by index, through `syevr`), `symmetric_eigen_in_interval` and `symmetric_eigenvalues_in_interval` (the eigenvalues in a half-open interval (vl, vu], through `syevr`), `general_eigen` and `general_eigenvalues` (nonsymmetric, complex results, with the choice of left and right eigenvectors and the output order), `svd` (singular value decomposition of any shape, `SvdJob`), `real_schur` (real Schur form, with `SchurOrder`), `QRFactorization`, the calls `qr_factorize`, `least_squares`, and the pivoted minimum-norm solver `least_squares_pivoted`, through LAPACKE |
| `include/numina/backend/ginkgo.hpp` | Zero-copy bindings of CSR matrices and vectors to Ginkgo |
| `include/numina/backend/ginkgo_solvers.hpp` | Krylov solvers (CG, BiCGSTAB, GMRES) with Ginkgo |
| `include/numina/backend/suitesparse.hpp` | `CholmodCholesky`: LLᵀ Cholesky through CHOLMOD |
| `include/numina/backend/spectra.hpp` | Partial eigenproblems through [Spectra](https://github.com/yixuan/spectra) 1.2 (MPL-2.0, header-only, needs Eigen): `symmetric_sparse_eigen` (Lanczos), `general_dense_eigen` and `general_sparse_eigen` (Arnoldi), over Numina storage without copies; no shift-and-invert yet. CMake option `NUMINA_BUILD_SPECTRA_TESTS`. Requires Eigen 3.4 (not pinned in `3rdParty/`) |
| `include/numina/backend/umfpack.hpp` | `UmfpackLU`: LU through UMFPACK, with `refactor()` |
| `include/numina/backend/sparse_direct.hpp` | `factorize_sparse()`: generic entry point for sparse direct factorization. Analyzes the matrix and picks CHOLMOD or UMFPACK (with fallback), or forces one; returns a common `SparseDirectFactorization` handle |
| `modules/interpolation/` | Interpolation and approximation module (from Approxima 0.12.0, namespace `numina::approxima`, compiled library `Approxima`, CMake option `NUMINA_BUILD_INTERPOLATION`). See [Numerical modules](#numerical-modules) |
| `modules/spectral/` | Spectral module: complex and real FFT in 1D and N-D, filters and streaming filter (from Spectrum++ 1.0.0, namespace `numina::spectrum`, headers `fft/`, libraries `FFTShared` and `FFTStatic`, CMake option `NUMINA_BUILD_SPECTRAL`). See [Numerical modules](#numerical-modules) |
| `include/numina/quadrature.hpp` | 1D quadrature, umbrella header. `quadrature/dispatch.hpp`: the public `integrate`, `integrate_to_infinity`, `integrate_from_infinity`, `integrate_whole_line`, which use QUADPACK when `NUMINA_QUADPACK=ON` and the native driver otherwise. `quadrature/adaptive.hpp`: native driver in `numina::quadrature::native`, plus `Options`, `Result` and `Backend`. `quadrature/gauss_legendre.hpp`, `quadrature/gauss_kronrod.hpp`, `quadrature/tanh_sinh.hpp` (endpoint singularities, always native). `std::expected<Result, Error>` throughout. Header-only by default |
| `include/numina/backend/quadpack.hpp` | QUADPACK backend (optional, `NUMINA_QUADPACK=ON`): C++ wrapper with the same contract as the native driver |
| `src/quadpack/` | C layer (thread-local callback context, workspace by `calloc`) and Fortran shim of the QUADPACK backend. Compiled into `numina_quadpack` only when the option is on |
| `tests/` | Tests for dense storage, 1D quadrature, sparse storage, arena, sparse ordering, allocations after warm-up, backend integration, dense operations, and I/O (`test_io.cpp` sparse, `test_io_dense.cpp` dense) |
| `benchmarks/bench_gemm.cpp` | `gemm` on `DenseMatrix` against direct BLIS |
| `prototypes/ginkgo_zero_copy.cpp` | Original prototype of the Ginkgo zero-copy check |
| `scripts/fetch-3rdparty.sh` | Downloads the dependencies at their pinned versions |
| `3rdParty/versions.txt` | URLs and commits of the external dependencies |
| `cmake/` | Clang 20 + libc++ toolchain, `NuminaConfig.cmake` package file, shared `NuminaRequirements.cmake` module |
| `.github/workflows/ci.yml` | Build and test workflow, see [Continuous integration](#continuous-integration) |

## Numerical modules

The repository is a set of numerical modules. The storage layer and the
solver bindings are in `include/numina/` (headers only). The modules below are
separate CMake projects under `modules/`, each with its own sources, tests and
install rules. They were merged from the standalone repositories Approxima and
Spectrum++, whose history is not carried over into this repository.

| Module | Namespace or headers | Target | Standard | Options |
|---|---|---|---|---|
| Interpolation and approximation | `numina::approxima::`, `approxima/` | `Approxima` (static or shared) | C++23 with `std::expected` | `NUMINA_BUILD_INTERPOLATION`, `APPROXIMA_BUILD_TESTS`, `APPROXIMA_ENABLE_OPENMP` |
| Spectral (FFT) | `numina::spectrum::`, `fft/` | `FFTStatic`, `FFTShared` | C++20 | `NUMINA_BUILD_SPECTRAL`, `FFT_BUILD_TESTS`, `FFT_BUILD_STRESS_TESTS` |

Namespaces: everything is under `numina`. The storage module is `numina::matrix`
(`DenseMatrix`, `CompressedMatrix`, `Arena`, `numina::matrix::ordering`), the linear
algebra backends are `numina::linalg` (BLAS, LAPACK, sparse direct, Ginkgo), the
interpolation module is `numina::approxima` and the spectral module is
`numina::spectrum`. The former `numina::backend` and `numina::ordering` names are gone,
and `numinterp` is a deprecated alias of `numina::approxima`.

The top-level `CMakeLists.txt` adds both modules with `add_subdirectory`, so a
single configure and build covers all of them. The top-level minimum CMake
version is 3.25, required by the spectral module. Each module's public headers
keep their original paths, so existing code that includes `approxima/...` or
`fft/...` does not change.

## Verified status

Version 0.1.0. Counts marked *re-run* were executed on this
version. Counts marked *earlier run* come from previous runs and were not
repeated for 0.1.0.

- **Merged modules** (2026-12-17, GCC 13.3, Release, Ninja, OpenMP on for Approxima):
  the combined tree configures, builds without warnings and passes 14/14 CTest targets:
  Approxima 9/9 and FFT 5/5, the last including the stress tests. This was run with the
  `std::mdspan` configure check bypassed through the cache variable `_numina_has_mdspan`,
  because no compiler in this environment provides `<mdspan>`. The storage, LinAlg and
  backend tests were not built here, so this verification does not cover them. The install
  step produces separate CMake packages (`Numina`, `Approxima`, `NumInterp`, `FFT`) and
  include directories that do not overlap.
- **I/O** (2026-12-19, clang 20 + libc++ 20, `-Werror`, CTest 25/25 including `numina_io` and `numina_io_dense`): `test_io` 76/76 and `test_io_dense` 25/25, both clean under ASan and UBSan. Cross-checked against SciPy on generated matrices: Matrix Market coordinate 60/60 exact (general, symmetric, skew-symmetric; read and write), Matrix Market array 45/45 exact, Harwell-Boeing 25/25 exact with an independent writer and reparse. Real Harwell-Boeing files from the SuiteSparse collection were not tested.
- **Dense storage**: 70/70 checks (re-run).
- **Element-wise comparisons** (`compare.hpp`, `sparse_compare.hpp`): 34/34 checks on dense, 131/131 on sparse in CSR and CSC, clean under ASan and UBSan. Verified with clang 20 + libc++ 20; full default CTest 23/23.
- **Dense arithmetic** (`dense_arith.hpp`): 54/54 checks, clean under ASan and UBSan. Sparse scalar operators: 15/15 checks, clean under ASan and UBSan. Full CMake build with clang 18 + libc++ 18 and OpenBLAS standing in for BLIS: 24/24 CTest passed after the merge with `main`.
- **Arena**: 153/153 checks (re-run). 64-byte alignment, exhaustion without invalidating
  earlier views, checkpoint/rollback, move. The `from_triplets` staging uses the
  arena and deduplicates in place.
- **Sparse storage**: 112/112 checks (re-run 2026-12-16, Clang 20 + libc++ 20, and clean under
  ASan and UBSan). Includes assembly from triplets, CSR↔CSC conversion, `validate()`,
  `update_values()` without reallocation, the split between the sparsity pattern
  (`Topology`, shared through `TopologyHandle`) and the values of each matrix
  (`from_topology()` builds a matrix on an existing pattern without copying it),
  `convert_into()`, which reuses the buffers of its destination. `from_triplets()`
  returns `Error::allocation_failed` when the system cannot provide the pointer array,
  tested in a child process with a memory cap (skipped under sanitizers).
- **Ordering** (`numina_ordering_tests`, re-run 2026-12-16, Clang 20 + libc++ 20, clean under
  ASan and UBSan): 82/82 checks. Reverse Cuthill-McKee, approximate minimum degree (AMD),
  exact minimum degree, COLAMD-style column ordering, fill counts (`elimination_fill`,
  `column_fill`), and symmetric and column permutations. Checked against dense oracles,
  on structured cases (path, arrow, grid, clique, false twins), and by fuzzing 400 random
  graphs, 300 false-twin graphs and 400 random rectangular matrices with valid permutations
  throughout.
- **Allocations after warm-up** (`numina_alloc_tests`, `numina_alloc_dense_tests`;
  re-run 2026-12-16: 22 and 36 checks, 0 failures; the dense one with OpenBLAS in place of BLIS):
  the test replaces the global `operator new` and `operator delete` and counts
  allocations. Zero for resize within capacity, views, moves, the arena,
  `update_values`, `gemm`, `gemv`, `axpy`, the LU and Cholesky solves, and the QR
  `apply_qt` and `apply_q` (after warm-up, the workspace is reused).
  Reported but not asserted: `clone`, `trim_to`, factorize, `symmetric_eigen`,
  QR factorize, `q()`, `least_squares_pivoted`,
  `from_triplets` (4 per call with an explicit arena), and `convert` (4). The
  extra allocation of `from_triplets` over the previous 3 is the shared `Topology`
  object; `convert` is back to 4 because its scratch array is gone. Asserted zero:
  `convert_into` into a destination that is reused. The
  test detects an allocation planted on purpose. The MinGW branch that uses
  `_aligned_malloc` is not verified.
- **Backends** (integration tests, 47/47; earlier run, SuiteSparse and Ginkgo are not
  available in the 0.1.0 verification environment). Ginkgo computes `b = A·x` on a 200×200
  matrix; CHOLMOD and UMFPACK recover `x`:
  - CHOLMOD (SPD): maximum error ~9·10⁻¹⁴
  - UMFPACK (nonsymmetric): maximum error ~4·10⁻¹⁶
  - `refactor()` with the same pattern: error ~2·10⁻¹⁶
- **Krylov solvers** (Ginkgo, Jacobi preconditioner, tolerance 10⁻¹²; earlier run):
  - GMRES(50) and BiCGSTAB on a nonsymmetric matrix: error ~10⁻¹³ or lower
  - CG on an SPD Laplacian: error ~10⁻¹³
  - The iteration count (2–14) reflects the spectrum of these matrices, not
    performance. Real measurements are in the benchmark section of the TODO.
  - Non-convergence and invalid inputs return an explicit result, not an exception.
- **Dense operations** (BLIS and LAPACKE): 510/510 checks, with the QR code, the
  symmetric eigensolver drivers, the nonsymmetric eigensolver, the SVD and the real Schur form included. The
  nonsymmetric residuals are computed in complex arithmetic (`A v = λ v`, unit norm),
  and a deliberately broken conjugate-pair unpacking makes the checks fail. The
  eigenvalue checks compare the values-only path with both drivers, and the QR
  driver's vectors with `A v = λ v` and `VᵀV = I`.
  Re-run 2026-12-16 with the `3rdParty/` build of BLIS and LAPACK 3.12.1 (see below),
  with clang 18 and libc++ 18, and `-Werror`. Re-run again 2026-12-16 with Clang 20 + libc++ 20, OpenBLAS and the system LAPACKE
  3.12.0: 510/510, and 36/36 for the allocation test. The same suite also passed with OpenBLAS
  and the system LAPACKE, under ASan and UBSan. `gemm`, `gemv` and `axpy` compared with a hand-written reference,
  for `float` and `double`. LU, Cholesky and eigendecompositions verified through
  their residuals, and the expected errors (dimensions, aliasing, singular or
  non-positive-definite matrix) return an explicit `Error`. QR is verified through
  residuals, orthogonality of Q and Q R = A, least squares optimality (Aᵀ r = 0),
  rank deficiency with the rank reported, the minimum-norm solution for m < n, and
  wide matrices. Swapping Qᵀ for Q, and dropping the reflectors in `q()`, make checks
  fail, so the tests tell these apart. QR was reviewed by reading the code against
  the LAPACK calls and the error paths; this is not a peer review.
- **Generic sparse direct** (`factorize_sparse`, re-run 2026-12-16 with SuiteSparse 7.6.1 from
  the Ubuntu 24.04 packages and Clang 20 + libc++ 20): 33/33 checks, clean under ASan and UBSan
  with leak detection. Not in CI yet.
- **Build from `3rdParty/`** (re-run 2026-12-16, Ubuntu 24.04, 2 cores): BLIS and
  LAPACK 3.12.1 built from the commits in `3rdParty/versions.txt` with the README
  recipes, with the default GCC 13 and gfortran 13. The dense operations tests
  (510/510 and 34/34) were built and run against this build with clang 18 and libc++ 18.
  Backends (Ginkgo, SuiteSparse) were not built. Earlier run, not repeated: arena
  153/153, backends 47/47.
- **Sanitizers** (re-run 2026-12-16): all six test executables pass under ASan, with
  leak detection, and UBSan, with clang 18 and libc++ 18 and OpenBLAS standing in for
  BLIS. Not yet run against the `3rdParty/` build or with clang 20. The generic sparse direct
  tests (`factorize_sparse`, SuiteSparse 7.6.1) also pass under ASan and UBSan with Clang 20
  (33/33). Ginkgo and the specific backends under sanitizers are not verified yet.
- **Benchmark** (`bench_gemm`, one earlier run on 2 vCPU): storage overhead against direct
  BLIS ranges from −1% to +2%. VM noise is ±5%, so the result is not conclusive.

Performance is not yet measured reliably. See [TODO.md](TODO.md).

### 1D quadrature

Public API: `numina::quadrature::integrate` and the infinite-interval variants. Build with `NUMINA_QUADPACK=OFF` (default): these use the native driver. Build with `NUMINA_QUADPACK=ON`: they use QUADPACK, and `Result::backend` says which one ran. The native driver stays in `numina::quadrature::native` in both builds; `tanh_sinh` is always native.

**QUADPACK backend** (`NUMINA_QUADPACK=ON`, Clang 20 + libc++ 20, gfortran 13, Debug):
- Configure, build and install OK. Full CTest suite (`numina_quadpack` and `numina_quadrature`) passes. An external project using `find_package(Numina)` builds and runs against the installed library.
- `tests/test_quadpack.cpp`: **65/65** checks, also under ASan and UBSan (Fortran compiled without sanitizers, because GCC's and Clang's sanitizer runtimes cannot be loaded together).
- Covers: accuracy at 1e-6 and 1e-10 on finite, singular and infinite cases; nested integrals (Ein(1)); exceptions from the integrand reaching the caller, also through a nested call; eight concurrent threads; non-finite values; invalid input; subdivision limit.
- Accuracy against closed forms: QUADPACK meets every requested tolerance on all the cases tested, and its declared error is above the true error in each one measured.

**Native driver** (`numina::quadrature::native`, always available):
- `tests/test_quadrature.cpp`: **560/560** checks with Clang 20 + libc++ 20, under ASan and UBSan, and with g++ 13 (no sanitizers).
- **A subdivided result is cross-checked with `tanh_sinh`.** The Gauss-Kronrod estimate is not a bound near an endpoint singularity: on `x^-0.9` over [0, 1] it was 5 times below the true error and the driver reported success. Now the result is returned only when `tanh_sinh` agrees within tolerance; otherwise the driver returns `Error::ill_behaved_integrand`. Measured on exponents 0.5 to 0.95, tolerances 1e-6 to 1e-10: exponent 0.5 is accepted and within tolerance; exponents 0.7 to 0.95 are refused. `x^-1.5` on [1, inf) at 1e-8 is within tolerance; at 2e-10 it is refused. No measured case returns a value outside tolerance as success. This is an empirical check, not a proof: `tanh_sinh` is an independent rule, not a guarantee.
- Refused cases are not integrated by the native driver. Use `tanh_sinh` for one-sided endpoint singularities (it integrates `x^-0.9` at 1e-10 with 95 evaluations); QUADPACK was not re-measured here.
- A smooth integrand on one interval takes 15 evaluations. A subdivided one also pays the `tanh_sinh` cross-check: `sin(20x)` on [0, 1] takes 546 evaluations (165 before the check), `4/(1+x^2)` on [0, 1] takes 236 (45 before). QUADPACK uses 21 for `exp` and 63 for `sin(20x)`.

With QUADPACK in use, the per-case evaluation counts differ from the native ones: QUADPACK's 21-point rule (finite) and 15-point transformed rule (infinite) are fixed, and `Options` has no key.

## Build

### Toolchain

`std::mdspan` is not available in libstdc++ 13 or 14 (Ubuntu 24.04), but it is
available in libc++ 20. The project therefore uses Clang 20 + libc++, through the
file `cmake/toolchains/clang20-libcxx.cmake`. The `std::mdspan` check in
`cmake/NuminaRequirements.cmake` runs at configure time for both the project and
the installed package: a compiler without `mdspan` stops immediately with a
message naming the toolchain to use.

The CI workflow also builds with GCC 16 on Linux, installed from the
`ubuntu-toolchain-r/test` PPA: `std::mdspan` is not in libstdc++ before GCC 16,
and Ubuntu 24.04 provides only GCC 14. The MinGW-w64 GCC build on MSYS2 is in the
workflow described in [Continuous integration](#continuous-integration). The
configure check rejects any compiler without `mdspan` in any case.

### Storage and tests (no external dependencies)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake
cmake --build build -j
ctest --test-dir build --output-on-failure
```

With sanitizers:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DCMAKE_CXX_FLAGS="-stdlib=libc++ -fsanitize=address,undefined -g" \
      -DCMAKE_EXE_LINKER_FLAGS="-stdlib=libc++ -lc++abi -fsanitize=address,undefined"
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

### External dependencies

Dependencies are downloaded with the script, at the versions in
`3rdParty/versions.txt`:

```bash
scripts/fetch-3rdparty.sh
```

Then they are built into `3rdParty/install/`. The recipes below are the ones that
worked on Ubuntu 24.04 with 2 cores. Each deviation from a recipe produced real
errors, documented below.

**BLIS** (BLAS and CBLAS, LP64):

```bash
cd 3rdParty/blis
./configure --prefix=$PWD/../install --enable-blas --enable-cblas -t none auto
make -j2 && make install
```

**LAPACK with LAPACKE, linked to BLIS**. The extended `_64` API must be disabled:
with BLIS in LP64, the `_64` variants leave 136 undefined symbols, and linking any
executable fails.

```bash
cmake -S 3rdParty/lapack -B 3rdParty/lapack/build \
      -DCMAKE_INSTALL_PREFIX=$PWD/3rdParty/install \
      -DBUILD_SHARED_LIBS=ON -DLAPACKE=ON -DCBLAS=OFF -DBUILD_TESTING=OFF \
      -DBUILD_INDEX64_EXT_API=OFF -DBLA_VENDOR=Generic \
      -DBLAS_LIBRARIES=$PWD/3rdParty/install/lib/libblis.so \
      -DCMAKE_BUILD_TYPE=Release
cmake --build 3rdParty/lapack/build -j2 && cmake --install 3rdParty/lapack/build
```

Requires `gfortran`.

At run time, put `3rdParty/install/lib` first in `LD_LIBRARY_PATH`
(`export LD_LIBRARY_PATH=$PWD/3rdParty/install/lib`). Without it, the dynamic loader
finds the system `liblapacke.so.3`, which is linked to the system OpenBLAS, and the
programs run against a different BLAS than the one verified here.

**SuiteSparse** (CHOLMOD and UMFPACK). Without `BLA_VENDOR` the configure fails.
The demos are built but not needed. The Clang toolchain is not used: SuiteSparse
is pure C, and the toolchain adds `-stdlib=libc++` to the link flags, which the C
compiler rejects (`cc: error: unrecognized command-line option '-stdlib=libc++'`).
The toolchain is for Numina and Ginkgo, which are C++.

```bash
cmake -S 3rdParty/SuiteSparse -B 3rdParty/ss-build \
      -DBLA_VENDOR=Generic \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/3rdParty/install \
      -DSUITESPARSE_ENABLE_PROJECTS="cholmod;umfpack" \
      -DSUITESPARSE_USE_CUDA=OFF -DSUITESPARSE_USE_OPENMP=OFF \
      -DSUITESPARSE_USE_FORTRAN=OFF -DSUITESPARSE_DEMOS=OFF \
      -DBLAS_LIBRARIES=$PWD/3rdParty/install/lib/libblis.so \
      -DLAPACK_LIBRARIES=$PWD/3rdParty/install/lib/liblapack.so
cmake --build 3rdParty/ss-build -j2 && cmake --install 3rdParty/ss-build
```

**Ginkgo** (reference executor only, for now):

```bash
cmake -S 3rdParty/ginkgo -B 3rdParty/ginkgo-build \
      -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/toolchains/clang20-libcxx.cmake \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/3rdParty/install \
      -DGINKGO_BUILD_TESTS=OFF -DGINKGO_BUILD_EXAMPLES=OFF \
      -DGINKGO_BUILD_BENCHMARKS=OFF -DGINKGO_BUILD_OMP=OFF \
      -DGINKGO_BUILD_CUDA=OFF -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF \
      -DGINKGO_BUILD_REFERENCE=ON -DGINKGO_BUILD_DOC=OFF
cmake --build 3rdParty/ginkgo-build -j2 && cmake --install 3rdParty/ginkgo-build
```

### Backend integration tests

```bash
cmake -S . -B build-be -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_BACKEND_TESTS=ON \
      -DNUMINA_SUITESPARSE_DIR=$PWD/3rdParty/install \
      -DCMAKE_PREFIX_PATH=$PWD/3rdParty/install
cmake --build build-be --target numina_backend_tests
LD_LIBRARY_PATH=$PWD/3rdParty/install/lib ./build-be/numina_backend_tests
```

### Benchmarks and prototypes

```bash
# gemm: Numina storage against direct BLIS
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_BENCHMARKS=ON -DNUMINA_BLIS_DIR=$PWD/3rdParty/install
cmake --build build-bench --target bench_gemm
LD_LIBRARY_PATH=$PWD/3rdParty/install/lib ./build-bench/bench_gemm
```

The `ginkgo_zero_copy` prototype is covered by the integration tests. It stays as a
minimal check and builds with `-DNUMINA_BUILD_PROTOTYPES=ON`.

### CMake options

| Option | Default | Meaning |
|---|---|---|
| `NUMINA_BUILD_TESTS` | `ON` | Dense and sparse storage tests, arena, and allocations after warm-up |
| `NUMINA_BLAS_ILP64` | `OFF` | `blas_int` as 64 bit. Must match the BLIS and LAPACK build. Not supported by the CHOLMOD and UMFPACK bindings, which use `int32` |
| `NUMINA_BUILD_BACKEND_TESTS` | `OFF` | Integration tests (requires `NUMINA_SUITESPARSE_DIR`) |
| `NUMINA_BUILD_SPARSE_DIRECT_TESTS` | `OFF` | Generic sparse direct tests, CHOLMOD and UMFPACK only, no Ginkgo (requires `NUMINA_SUITESPARSE_DIR`) |
| `NUMINA_BUILD_BENCHMARKS` | `OFF` | `bench_gemm` (requires `NUMINA_BLIS_DIR`) |
| `NUMINA_BUILD_PROTOTYPES` | `OFF` | Ginkgo prototype (requires Ginkgo through `CMAKE_PREFIX_PATH`) |
| `NUMINA_QUADPACK` | `OFF` | QUADPACK (Fortran, fetched to `3rdParty/quadpack`) as the primary 1D quadrature backend. Needs `gfortran`. With Clang, the C layer is built with the matching `clang` driver. Windows is not verified |
| `NUMINA_BUILD_DENSE_OPS_TESTS` | `OFF` | Tests for the BLIS wrappers (`gemm`, `gemv`, `axpy`), the arithmetic operators of `DenseMatrix`, and LAPACKE (LU, Cholesky, eigenvalues, QR). Requires `NUMINA_BLIS_DIR` and `NUMINA_LAPACK_DIR` |

## Using it as a library

The target is header-only. The intended use is through `find_package`:

```cmake
find_package(Numina REQUIRED)
target_link_libraries(my_app PRIVATE Numina::numina)
```

> **Not verified:** `NuminaConfig.cmake` is generated and its `mdspan` check has
> been exercised, but `cmake --install` has not been run yet, and no external
> project consuming it has been built with a real toolchain. See TODO.

## Continuous integration

The workflow `.github/workflows/ci.yml` runs on pushes to `main`, on pull requests,
and on manual dispatch. Every job configures, builds and runs `ctest`. The
allocation test is part of `ctest`, so it runs in every job below.

| Job | Runner | Build type | Compiler | Notes |
|---|---|---|---|---|
| Clang 20 + libc++ 20 | `ubuntu-24.04` | Release, Debug | `clang++-20` from LLVM 20 (apt.llvm.org), with `libc++-20-dev` and `libc++abi-20-dev`, using `cmake/toolchains/clang20-libcxx.cmake` | |
| Clang 20 + libc++ 20, sanitizers | `ubuntu-24.04` | Debug | `clang++-20`, same libc++ | `-fsanitize=address,undefined`, `UBSAN_OPTIONS=halt_on_error=1` |
| GCC 16 on Linux | `ubuntu-24.04` | Release, Debug | `g++-16` from the `ubuntu-toolchain-r/test` PPA, with the system libstdc++ | Only Linux compiler in the workflow with `std::mdspan` |
| MinGW-w64 GCC | `windows-latest`, MSYS2 MINGW64 | Release, Debug | `g++` from `mingw-w64-x86_64-gcc`, with CMake and Ninja from MSYS2 | Version not pinned in the workflow; a comment in the file says GCC 15 |

Runner images (`ubuntu-24.04`, `windows-latest`) are not pinned to a specific
image build, so the exact OS image can change over time.

> **Last green run on GitHub Actions**: merge `21ef6fe`, run `49500115796`. All
> seven jobs succeeded: Clang 20 Release and Debug, the sanitizer job, GCC 16
> Release and Debug, and MinGW-w64 Release and Debug (checked through the GitHub API).
> The allocation test added on branch `test/alloc-after-warmup` has not run in CI yet:
> it runs when a pull request is opened or the branch is merged to `main`.

The backend integration tests and the dense operations tests are not in the
workflow. They need the dependencies built in `3rdParty/`.

The workflow configures the whole repository, so the numerical modules are built
and tested in every job as well: the interpolation module (`NUMINA_BUILD_INTERPOLATION`)
and the spectral module (`NUMINA_BUILD_SPECTRAL`), both ON by default. Two effects to
watch: the spectral stress tests run in each job, including the sanitizer job, where
they are slower than the rest; and the top-level CMake minimum is now 3.25. Neither
has been observed on GitHub Actions yet, so the first run after the merge is the check.

## Dense operations (BLIS and LAPACKE)

`numina/backend/blas.hpp` and `numina/backend/lapack.hpp` operate on `DenseMatrix`
without copies: the pointers passed to the libraries are those of Numina's buffers.
Each operation checks dimensions and aliasing before the call and returns a
`std::expected`. Factorizations consume the matrix by move: `std::move(A)` avoids
the copy, `A.clone()` keeps it.

```cpp
#include <utility>

#include "numina/backend/blas.hpp"
#include "numina/backend/lapack.hpp"

using numina::matrix::DenseMatrix;
using numina::linalg::Op;

// C := 2 A B + C
auto r = numina::linalg::gemm(Op::none, Op::none, 2.0, A, B, 1.0, C);

// Solve A X = B: factorize consumes A, solve overwrites B with X.
auto lu = numina::linalg::LUFactorization<double>::factorize(std::move(A));
if (lu && lu->solve(B)) { /* B now holds X */ }
```

`dense_arith.hpp` gives `DenseMatrix` its operators. Only the matrix product uses BLIS:
`A * B` calls `gemm` with `beta = 0` for float and double, and was 6× to 60× faster than
a plain loop for n = 64 to 512 in our measurements (one thread, OpenBLAS in place of BLIS).
Element-wise sums, scaling and division are loops: against loops, `axpy` and `scal` made no
measurable difference, since these operations are limited by memory traffic.
`hadamard(A, B)` is the element-wise product, `approx_equal(A, B, tol)` compares within a
tolerance, and `block(A, i0, j0, m, n)` returns a view of a sub-block without copying.

Available for `float` and `double`: `gemm`, `gemv` and `axpy` from BLIS;
`LUFactorization` (LU with partial pivoting), `CholeskyFactorization` (uses the
lower triangle, the upper one is not read), `symmetric_eigen` (eigenvalues in
ascending order, eigenvectors as columns) and `symmetric_eigenvalues` (eigenvalues
only, which is cheaper) from LAPACKE. `symmetric_eigen` takes an optional
`EigenDriver`: `divide_and_conquer` (syevd, the default) or `qr_iteration` (syev).
Without eigenvectors the two drivers compute the eigenvalues with the same
algorithm, so `symmetric_eigenvalues` accepts the driver for symmetry and returns the same
values with either: the driver changes the eigenvector algorithm only in `symmetric_eigen`.
`general_eigen` handles nonsymmetric matrices through LAPACK `geev`. Its `GeneralEigenOptions`
choose the vectors (`Vectors::none`, `right`, `left` or `both`) and the output order
(`EigenOrder`: LAPACK order, by real part, or by modulus, ascending or descending). The
eigenvalues are complex (`std::complex<T>`). The right eigenvectors satisfy `A v = λ v`, the
left ones `uᴴ A = λ uᴴ`. Eigenvectors are permuted together with their eigenvalues.
`general_eigenvalues` is the values-only variant.

`svd(A, SvdJob)` computes A = U diag(s) Vᵀ through LAPACK `gesdd`, for any shape. `SvdJob` selects
`values_only`, `economy` (U is m×k, k = min(m, n)) or `full` (U is m×m). The singular values are
descending.

`real_schur(A, with_vectors, SchurOrder)` computes A = Z T Zᵀ through LAPACK `gees`. T is quasi
upper triangular, with 2×2 blocks in standard form for complex pairs. `SchurOrder` moves the
eigenvalues with negative (`lhp_first`) or positive (`rhp_first`) real part to the top of T. These
are the only sorting criteria offered, because LAPACK's sorting callback takes no user data.

A complete program using
these three was compiled with `-Werror` and run against the `3rdParty/` build; the
snippet above is an excerpt.

QR is a Householder factorization of a matrix of any shape.
`QRFactorization` provides least squares for m ≥ n with full column rank. Q is not
formed by default: `apply_q` and `apply_qt` apply it to a matrix, and `q()` returns
the thin Q explicitly. Rank in `QRFactorization` is judged by a threshold on the
diagonal of R, which is a heuristic. For rank deficiency, m < n, or an explicit rank
threshold, use `least_squares_pivoted`, which runs LAPACK's xGELSY.

Memory: `factorize` consumes the matrix and factors it in place, so R and the
reflectors share the buffer of the input and no copy of the matrix is made. `r()`,
`q()` and the solutions returned by `least_squares` and `least_squares_pivoted` are
new matrices, so they allocate.

```cpp
// Least squares with one right-hand side: factors A, consumes it.
auto x = numina::linalg::least_squares(std::move(A), std::span<const double>(b));
if (x) { /* x is a std::vector<double> of length n */ }

// Several systems with the same A: factor once, then solve.
auto qr = numina::linalg::QRFactorization<double>::factorize(std::move(A));
if (qr) {
    auto X1 = qr->least_squares(std::move(B1));
    auto X2 = qr->least_squares(std::move(B2));
}

// Any shape and rank: minimum-norm solution and the rank found.
auto p = numina::linalg::least_squares_pivoted(std::move(A), B);  // B is not modified
if (p) { /* p->x is n x k, p->rank is the effective rank */ }
```

The test is in the `numina_dense_ops_tests` target. Enable it with
`-DNUMINA_BUILD_DENSE_OPS_TESTS=ON -DNUMINA_BLIS_DIR=$PWD/3rdParty/install -DNUMINA_LAPACK_DIR=$PWD/3rdParty/install`.

## Iterative solvers

`numina/backend/ginkgo_solvers.hpp` solves `A x = b` with CG, BiCGSTAB or GMRES(m),
with a Jacobi preconditioner. The matrix and vectors are bound without copies.
`x` is the starting point and holds the solution on return.

```cpp
#include "numina/backend/ginkgo_solvers.hpp"

auto exec = gko::ReferenceExecutor::create();
numina::linalg::KrylovOptions opts{.max_iters = 500, .reduction = 1e-10};
auto r = numina::linalg::solve_krylov(numina::linalg::KrylovMethod::gmres,
                                       exec, A, b, x, opts);
if (r && r->converged) { /* x holds the solution */ }
```

`r->converged` tells whether the tolerance was reached. If `max_iters` is hit, the
call still returns a value, with `converged == false`.

## Known limitations

- **1D quadrature on infinite intervals is a change of variable and can lose a tail silently.** `integrate_to_infinity`, `integrate_from_infinity` and `integrate_whole_line` resolve the transformed interval only to floating-point precision near infinity. A non-integrable tail (such as `1/x` on [1, inf)) can return a finite value without an error: the caller must know that the integral converges. Oscillatory tails (such as `sin(x)/x`) stop at `max_subdivisions_reached`.
- **Endpoint singularities below floating-point resolution are refused, not integrated.** `tanh_sinh` cannot count the mass of a singularity whose endpoint rounds onto the abscissa grid (for example `1/sqrt(x(1-x))` at `x = 1`): it returns `subdivision_underflow`. Passing the distance to the endpoint in the integrand would remove the limit; it is not implemented.
- **The native error estimate is not a bound.** It is `|Kronrod - Gauss|` with a rounding floor, not QUADPACK's scaled estimate. The native driver guards subdivided results with a `tanh_sinh` cross-check and refuses disagreements (see the native driver above); it does not extrapolate, so singularities such as `x^-0.9` on [0, 1] are refused rather than integrated. Use `NUMINA_QUADPACK=ON` or `tanh_sinh` for those cases.
- **QUADPACK writes diagnostics to stderr** when it returns abnormally (its `xerror`). It does not stop the program: no call on the QAG path uses its error-stop level. The message is not suppressed, to keep the upstream source unchanged.
- **QUADPACK refuses relative tolerances below 50 epsilon when `abs_tol == 0`.** The wrapper returns `invalid_tolerance`; the native driver accepts them.
- **Windows is not verified.** The MinGW-w64 build of the QUADPACK backend (shared library with `-static` runtime, for MSVC consumers) was checked for exports and dependencies only, not linked or run from Visual Studio.
- **Sparse pointer arrays cost O(rows) for CSR and O(cols) for CSC**, whatever the number of
  nonzeros: one entry in a matrix with 2^28 rows allocates about 1 GB. If the system cannot
  provide it, `from_triplets` returns `allocation_failed`. Choosing the smaller dimension as
  the major one reduces the cost.
- **Sparse storage and backends use only `int32` indices.** The CHOLMOD and UMFPACK
  bindings accept only `int32`, even though `CompressedMatrix` is parametric in `I`.
- **UMFPACK keeps a copy of the values**, needed for the iterative refinement in
  `solve()`: this costs `nnz` extra doubles. It also keeps a copy of the sparsity
  pattern, which the shared `Topology` would avoid; that change needs the SuiteSparse
  headers to compile and is not done yet. It is not a complete zero-copy path.
- **Ordering is not SuiteSparse.** AMD has no aggressive absorption and no dense-row
  handling. COLAMD-style ordering is minimum degree on the bipartite column-row graph,
  not the COLAMD library. Quality has been measured against fill counts and the exact
  minimum degree only, not yet against SuiteSparse.
- **CHOLMOD prints a warning on stderr** when the matrix is not positive definite.
  The behaviour comes from the library and is not silenced yet.
- **Benchmark not conclusive** on a 2-vCPU VM: the noise (±5%) is larger than the
  overhead being measured.
- **Ginkgo with the reference executor only**: CUDA, HIP, OpenMP and SYCL are not built.
- **Krylov solvers use only diagonal (Jacobi) preconditioning**, and reallocate
  their workspace on every call. There is no stronger preconditioner and no reuse
  across several right-hand sides.
- **Dense arithmetic operators allocate their results.** `A + B`, `A * B` and the other binary forms
  return a new matrix, so they are not allocation-free: inside loops use the compound forms
  (`+=`, `-=`, `*=`, `/=`), which allocate nothing, or `gemm` with a preallocated output.
- **Operator errors are exceptions, not `std::expected`.** Shape mismatches throw
  `std::invalid_argument`; this differs from the BLAS and LAPACK wrappers, which return
  `std::expected`.
- **Dense operations only for `float` and `double`, and only LP64.** With
  `NUMINA_BLAS_ILP64`, compiling `numina/backend/blas.hpp` and `lapack.hpp` fails
  with an explicit message.
- **Dense LAPACK limited** to LU, Cholesky, symmetric and nonsymmetric eigenproblems, SVD, real
  Schur form and QR: no complex Schur form, no generalized eigenproblems, no blocked factorizations,
  no condition estimates. `least_squares_pivoted`
  decides the rank with a relative threshold, not with a singular value decomposition.
- **QR allocations**: the factorization owns its LAPACK workspace, so `apply_qt` and
  `apply_q` do not allocate after warm-up. `factorize`, `q()`, `least_squares` and
  `least_squares_pivoted` allocate their results. The allocation test counts only
  `operator new`, so heap allocations made inside LAPACKE are not counted.
- **QR is not thread-safe per object**: the workspace is shared by the const methods.
- **I/O supports only `real`, `integer` and `pattern` fields, and `general`, `symmetric`, `skew-symmetric` symmetry.** `complex` and `hermitian` Matrix Market files are rejected with `unsupported_type`. Harwell-Boeing supports RUA, RSA and RZA only; right-hand sides are not read.
- **I/O indices are `int32` in the sparse readers**, like the rest of the sparse storage. Harwell-Boeing symmetric files are assumed to store the lower triangle, as Matrix Market does; this is not yet checked against a real Harwell-Boeing file.
- **Matrix Market duplicates are rejected by default** (`reject_duplicates`). With `false` they are summed, which is the behaviour of `from_triplets`.

## License

MIT. See [LICENSE](LICENSE).
