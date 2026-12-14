# Numina

Storage layer per array e matrici dense/sparse in C++23, progettato per essere
usato a costo zero da BLIS, LAPACK, SuiteSparse e Ginkgo.

## Stato

- **Storage denso** (`DenseMatrix<T>`): allineato a 64 byte, `lda` padded,
  viste `std::mdspan`, validazione verso BLAS. Test: 70/70.
- **Storage sparso** (`CompressedMatrix<T,I,Major>`, alias `SparseMatrixCSR` e
  `SparseMatrixCSC`): assemblaggio da triplette (duplicati sommati),
  conversione CSR↔CSC in tempo lineare, `validate()`, `update_values()` senza
  riallocazione. Test: 30/30.
- **Binding Ginkgo** (`numina/backend/ginkgo.hpp`): wrapping zero-copy di CSR e
  vettori, con controllo runtime dei puntatori che restituisce `copy_detected`
  se la libreria copia. Verificato in integrazione.
- **Binding CHOLMOD** (`numina/backend/suitesparse.hpp`): Cholesky LLᵀ su
  matrice simmetrica definita positiva (triangolo superiore). Rifiuta entry
  sotto la diagonale e matrici non definite positive.
- **Binding UMFPACK** (`numina/backend/umfpack.hpp`): LU per matrici non
  simmetriche, con `refactor()` che riusa l'analisi simbolica quando cambiano
  solo i valori. Rifiuta pattern diversi e matrici non quadrate o singolari.
  Mantiene una copia dei valori per il raffinamento iterativo di UMFPACK.
- **Test di integrazione backend**: Ginkgo calcola `b = A·x`, CHOLMOD e UMFPACK
  risolvono `A·x = b` e recuperano `x`. Errori: CHOLMOD ~9e-14, UMFPACK ~4e-16
  su 200 incognite. Test: 29/29.
- **Sanitizer**: tutti i test (denso, sparso, backend) passano con ASan + UBSan,
  inclusa la rilevazione di perdite.
- **Toolchain**: BLIS, LAPACK (LAPACKE, solo API LP64) e SuiteSparse (CHOLMOD,
  UMFPACK) compilati in `3rdParty/install/`.
- **Benchmark** `bench_gemm`: su questa VM il rumore (±5%) supera l'overhead
  atteso; non conclusivo.
- **Non ancora:** arena; solutore iterativo Ginkgo; benchmark affidabile dello
  storage; prestazioni del sparso non misurate.

## Toolchain

`std::mdspan` non è disponibile in libstdc++ 13 né 14 (Ubuntu 24.04), ma lo è
in libc++ 20. Per questo il progetto usa Clang 20 + libc++:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Opzioni:

- `NUMINA_BUILD_TESTS` (default `ON`)
- `NUMINA_BLAS_ILP64` (default `OFF`): usa `int64_t` come `blas_int`. Deve
  corrispondere alla build di BLIS e LAPACK.

## Test

I test del livello di storage non dipendono da librerie esterne, così un errore
qui non si confonde con un errore di solver o di linking.

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DCMAKE_CXX_FLAGS="-stdlib=libc++ -fsanitize=address,undefined -g" \
      -DCMAKE_EXE_LINKER_FLAGS="-stdlib=libc++ -lc++abi -fsanitize=address,undefined"
cmake --build build-asan && ./build-asan/numina_tests
```

## Prototipi e benchmark

```bash
cmake -S . -B build-proto -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_PROTOTYPES=ON -DCMAKE_PREFIX_PATH=$PWD/3rdParty/install
cmake --build build-proto --target ginkgo_zero_copy
```

Test di integrazione dei backend (richiede Ginkgo e SuiteSparse installati):

```bash
cmake -S . -B build-be -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_BACKEND_TESTS=ON \
      -DNUMINA_SUITESPARSE_DIR=$PWD/3rdParty/install \
      -DCMAKE_PREFIX_PATH=$PWD/3rdParty/install
cmake --build build-be --target numina_backend_tests
LD_LIBRARY_PATH=$PWD/3rdParty/install/lib ./build-be/numina_backend_tests
```

Il benchmark `bench_gemm` richiede `-DNUMINA_BUILD_BENCHMARKS=ON -DNUMINA_BLIS_DIR=...`.

## Layout

```
include/numina/   header del livello storage
tests/            test unitari (denso, sparso, integrazione backend)
include/numina/backend/   binding verso Ginkgo e CHOLMOD
benchmarks/       benchmark gemm storage vs BLIS
prototypes/       prototipi di integrazione (Ginkgo zero-copy)
cmake/            config package e toolchain
3rdParty/         BLIS, LAPACK, SuiteSparse, Ginkgo (shallow clone)
```
