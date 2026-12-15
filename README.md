# Numina

Livello di storage per vettori e matrici dense e sparse in C++23, progettato per
essere usato senza copie da BLIS, LAPACK, SuiteSparse (CHOLMOD, UMFPACK) e Ginkgo.

Il piano di sviluppo e i compiti aperti sono in [TODO.md](TODO.md).

## Cosa contiene il repository

| Percorso | Contenuto |
|---|---|
| `include/numina/aligned_allocator.hpp` | Allocatore allineato a 64 byte, costante `kAlignment` |
| `include/numina/dense_matrix.hpp` | `DenseMatrix<T>`: column-major, `lda` padded, viste `std::mdspan`, `to_blas()` |
| `include/numina/sparse_matrix.hpp` | `CompressedMatrix<T,I,Major>`, alias `SparseMatrixCSR` e `SparseMatrixCSC`, `Triplet<T>` |
| `include/numina/error.hpp` | Enum `Error`, usato con `std::expected` |
| `include/numina/backend/ginkgo.hpp` | Binding zero-copy di CSR e vettori verso Ginkgo |
| `include/numina/backend/suitesparse.hpp` | `CholmodCholesky`: Cholesky LLᵀ con CHOLMOD |
| `include/numina/backend/umfpack.hpp` | `UmfpackLU`: LU con UMFPACK e `refactor()` |
| `tests/` | Test di storage denso, sparso e integrazione dei backend |
| `benchmarks/bench_gemm.cpp` | `gemm` su `DenseMatrix` contro BLIS diretto |
| `prototypes/ginkgo_zero_copy.cpp` | Prototipo originale della verifica zero-copy con Ginkgo |
| `scripts/fetch-3rdparty.sh` | Scarica le dipendenze alle versioni fissate |
| `3rdParty/versions.txt` | URL e commit delle dipendenze esterne |
| `cmake/` | Toolchain Clang 20 + libc++, file di package `NuminaConfig.cmake`, modulo dei requisiti condiviso `NuminaRequirements.cmake` |
| `.github/workflows/ci.yml` | Workflow di build e test: GCC 15, Clang 20 + libc++, ASan/UBSan, MinGW-w64 |

## Stato verificato

- **Storage denso**: 70/70 check.
- **Arena**: 153/153 check. Allineamento a 64 byte, esaurimento senza invalidare
  le viste precedenti, checkpoint/rollback, spostamento. Lo staging di
  `from_triplets` usa l'arena e deduplica sul posto.
- **Storage sparso**: 30/30 check. Include assemblaggio da triplette, conversione
  CSR↔CSC, `validate()`, `update_values()` senza riallocazione.
- **Backend** (test di integrazione, 47/47). Ginkgo calcola `b = A·x` su una
  matrice 200×200; CHOLMOD e UMFPACK recuperano `x`:
  - CHOLMOD (SPD): errore massimo ~9·10⁻¹⁴
  - UMFPACK (non simmetrica): errore massimo ~4·10⁻¹⁶
  - `refactor()` con stesso pattern: errore ~2·10⁻¹⁶
- **Solutori Krylov** (Ginkgo, precondizionatore Jacobi, tolleranza 10⁻¹²):
  - GMRES(50) e BiCGSTAB su matrice non simmetrica: errore ~10⁻¹³ o inferiore
  - CG su Laplaciano SPD: errore ~10⁻¹³
  - Il numero di iterazioni (2–14) riflette lo spettro di queste matrici, non
    prestazioni: le misure vere sono nella sezione benchmark del TODO.
  - Il caso di non convergenza e gli input non validi restituiscono un
    risultato esplicito, non un'eccezione.
- **Sanitizer**: arena e sparso passano con ASan e UBSan (clang 18, libc++ 18).
  Storage e backend con sanitizer non sono ancora verificati.

Non ancora misurato: le prestazioni. Vedi [TODO.md](TODO.md).

## Build

### Toolchain

`std::mdspan` non è disponibile in libstdc++ 13 né 14 (Ubuntu 24.04), ma lo è
in libc++ 20. Il progetto usa quindi Clang 20 + libc++, con il file
`cmake/toolchains/clang20-libcxx.cmake`. Il check di `std::mdspan` è in
`cmake/NuminaRequirements.cmake` e gira al configure sia del progetto sia del
pacchetto installato: un compilatore senza `mdspan` si ferma subito con un
messaggio che indica il toolchain da usare.

Sono previste anche build con GCC 15 (libstdc++ con `mdspan`) e con MinGW-w64
GCC 15 su MSYS2, verificate dal workflow descritto nella sezione seguente.

### Storage e test (nessuna dipendenza esterna)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Con sanitizer:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DCMAKE_CXX_FLAGS="-stdlib=libc++ -fsanitize=address,undefined -g" \
      -DCMAKE_EXE_LINKER_FLAGS="-stdlib=libc++ -lc++abi -fsanitize=address,undefined"
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

### Dipendenze esterne

Le dipendenze si scaricano con lo script, alle versioni in `3rdParty/versions.txt`:

```bash
scripts/fetch-3rdparty.sh
```

Poi si compilano in `3rdParty/install/`. Le ricette seguenti sono quelle che
hanno funzionato su Ubuntu 24.04 con 2 core: ogni deviazione dalla ricetta ha
prodotto errori reali, documentati qui sotto.

**BLIS** (BLAS e CBLAS, LP64):

```bash
cd 3rdParty/blis
./configure --prefix=$PWD/../install --enable-blas --enable-cblas -t none auto
make -j2 && make install
```

**LAPACK con LAPACKE, collegato a BLIS**. Va disattivata l'API estesa `_64`:
con BLIS in LP64 le varianti `_64` lasciano 136 simboli indefiniti, e il link
di qualunque eseguibile fallisce.

```bash
cmake -S 3rdParty/lapack -B 3rdParty/lapack/build \
      -DCMAKE_INSTALL_PREFIX=$PWD/3rdParty/install \
      -DBUILD_SHARED_LIBS=ON -DLAPACKE=ON -DCBLAS=OFF -DBUILD_TESTING=OFF \
      -DBUILD_INDEX64_EXT_API=OFF -DBLA_VENDOR=Generic \
      -DBLAS_LIBRARIES=$PWD/3rdParty/install/lib/libblis.so \
      -DCMAKE_BUILD_TYPE=Release
cmake --build 3rdParty/lapack/build -j2 && cmake --install 3rdParty/lapack/build
```

Richiede `gfortran`.

**SuiteSparse** (CHOLMOD e UMFPACK). Senza `BLA_VENDOR` la configurazione
fallisce; i demo vengono compilati ma non sono necessari:

```bash
cmake -S 3rdParty/SuiteSparse -B 3rdParty/ss-build \
      -DBLA_VENDOR=Generic \
      -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/toolchains/clang20-libcxx.cmake \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/3rdParty/install \
      -DSUITESPARSE_ENABLE_PROJECTS="cholmod;umfpack" \
      -DSUITESPARSE_USE_CUDA=OFF -DSUITESPARSE_USE_OPENMP=OFF \
      -DSUITESPARSE_USE_FORTRAN=OFF -DSUITESPARSE_DEMOS=OFF \
      -DBLAS_LIBRARIES=$PWD/3rdParty/install/lib/libblis.so \
      -DLAPACK_LIBRARIES=$PWD/3rdParty/install/lib/liblapack.so
cmake --build 3rdParty/ss-build -j2 && cmake --install 3rdParty/ss-build
```

**Ginkgo** (solo executor reference, per ora):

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

### Test di integrazione dei backend

```bash
cmake -S . -B build-be -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_BACKEND_TESTS=ON \
      -DNUMINA_SUITESPARSE_DIR=$PWD/3rdParty/install \
      -DCMAKE_PREFIX_PATH=$PWD/3rdParty/install
cmake --build build-be --target numina_backend_tests
LD_LIBRARY_PATH=$PWD/3rdParty/install/lib ./build-be/numina_backend_tests
```

### Benchmark e prototipi

```bash
# gemm: storage Numina contro BLIS diretto
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake \
      -DNUMINA_BUILD_BENCHMARKS=ON -DNUMINA_BLIS_DIR=$PWD/3rdParty/install
cmake --build build-bench --target bench_gemm
LD_LIBRARY_PATH=$PWD/3rdParty/install/lib ./build-bench/bench_gemm
```

Il prototipo `ginkgo_zero_copy` è coperto dai test di integrazione; resta come
verifica minimale e si compila con `-DNUMINA_BUILD_PROTOTYPES=ON`.

### Opzioni CMake

| Opzione | Default | Significato |
|---|---|---|
| `NUMINA_BUILD_TESTS` | `ON` | Test di storage denso e sparso |
| `NUMINA_BLAS_ILP64` | `OFF` | `blas_int` a 64 bit. Va allineato alla build di BLIS e LAPACK. Non supportato dai binding CHOLMOD e UMFPACK, che usano `int32` |
| `NUMINA_BUILD_BACKEND_TESTS` | `OFF` | Test di integrazione (richiede `NUMINA_SUITESPARSE_DIR`) |
| `NUMINA_BUILD_BENCHMARKS` | `OFF` | `bench_gemm` (richiede `NUMINA_BLIS_DIR`) |
| `NUMINA_BUILD_PROTOTYPES` | `OFF` | Prototipo Ginkgo (richiede Ginkgo via `CMAKE_PREFIX_PATH`) |

## Uso come libreria

Il target è header-only. L'uso previsto è via `find_package`:

```cmake
find_package(Numina REQUIRED)
target_link_libraries(my_app PRIVATE Numina::numina)
```

> **Non verificato:** `NuminaConfig.cmake` è generato e il suo check di `mdspan`
> è stato provato, ma non ho ancora eseguito `cmake --install` né un progetto
> esterno che lo consuma con un toolchain reale. Vedi TODO.

## Integrazione continua

Il workflow `.github/workflows/ci.yml` gira su push verso `main`, sulle pull
request e a richiesta manuale. Ha quattro gruppi di job:

| Job | Runner | Build type | Compilatore |
|---|---|---|---|
| GCC 15 | `ubuntu-24.04` | Release, Debug | `g++-15` |
| Clang 20 + libc++ | `ubuntu-24.04` | Release, Debug | `clang++-20` con il toolchain del repository |
| Clang 20 + libc++, sanitizer | `ubuntu-24.04` | Debug + ASan/UBSan | `clang++-20` |
| MinGW-w64 GCC | `windows-latest`, MSYS2 MINGW64 | Release, Debug | `g++` di MSYS2 |

Ogni job configura, compila ed esegue `ctest`. I test di backend non sono
ancora nel workflow, perché richiedono la build delle dipendenze in `3rdParty/`.

> **Non ancora eseguito:** il workflow è stato validato come YAML, ma non è
> ancora stato lanciato su GitHub Actions.

## Solutori iterativi

`numina/backend/ginkgo_solvers.hpp` risolve `A x = b` con CG, BiCGSTAB o GMRES(m),
con precondizionatore Jacobi. La matrice e i vettori sono legati senza copia.
`x` è il punto di partenza e contiene la soluzione al termine.

```cpp
#include "numina/backend/ginkgo_solvers.hpp"

auto exec = gko::ReferenceExecutor::create();
numina::backend::KrylovOptions opts{.max_iters = 500, .reduction = 1e-10};
auto r = numina::backend::solve_krylov(numina::backend::KrylovMethod::gmres,
                                       exec, A, b, x, opts);
if (r && r->converged) { /* x contiene la soluzione */ }
```

`r->converged` dice se la tolleranza è stata raggiunta: se si arriva a
`max_iters` la chiamata restituisce comunque un valore, con `converged == false`.

## Limiti noti

- **Sparso e backend solo con indici `int32`.** I binding CHOLMOD e UMFPACK
  accettano solo `int32`, anche se `CompressedMatrix` è parametrico in `I`.
- **UMFPACK conserva una copia dei valori**, necessaria per il raffinamento
  iterativo in `solve()`: costa `nnz` doubles in più. Non è uno zero-copy
  completo.
- **CHOLMOD stampa un warning su stderr** quando la matrice non è definita
  positiva. Il comportamento è della libreria, e non è ancora silenziato.
- **Benchmark non conclusivo** su VM con 2 vCPU: il rumore (±5%) è maggiore
  dell'overhead che si vuole misurare.
- **Ginkgo solo con executor reference**: CUDA, HIP, OpenMP e SYCL non sono
  compilati.
- **Solutori Krylov con sola diagonale (Jacobi)** e workspace riallocato a ogni
  chiamata. Nessun precondizionatore più forte e nessun riuso tra più
  right-hand side.

## Licenza

MIT, vedi [LICENSE](LICENSE).
