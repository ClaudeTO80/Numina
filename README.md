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
| `include/numina/arena.hpp` | Arena lineare a checkpoint, allineata a 64 byte |
| `include/numina/backend/blas.hpp` | `gemm`, `gemv`, `axpy` su `DenseMatrix` con CBLAS (BLIS) |
| `include/numina/backend/lapack.hpp` | `LUFactorization`, `CholeskyFactorization`, `symmetric_eigen` con LAPACKE |
| `include/numina/backend/ginkgo.hpp` | Binding zero-copy di CSR e vettori verso Ginkgo |
| `include/numina/backend/ginkgo_solvers.hpp` | Solutori Krylov (CG, BiCGSTAB, GMRES) con Ginkgo |
| `include/numina/backend/suitesparse.hpp` | `CholmodCholesky`: Cholesky LLᵀ con CHOLMOD |
| `include/numina/backend/umfpack.hpp` | `UmfpackLU`: LU con UMFPACK e `refactor()` |
| `tests/` | Test di storage denso, sparso, arena, allocazioni dopo il warm-up, integrazione dei backend e operazioni dense |
| `benchmarks/bench_gemm.cpp` | `gemm` su `DenseMatrix` contro BLIS diretto |
| `prototypes/ginkgo_zero_copy.cpp` | Prototipo originale della verifica zero-copy con Ginkgo |
| `scripts/fetch-3rdparty.sh` | Scarica le dipendenze alle versioni fissate |
| `3rdParty/versions.txt` | URL e commit delle dipendenze esterne |
| `cmake/` | Toolchain Clang 20 + libc++, file di package `NuminaConfig.cmake`, modulo dei requisiti condiviso `NuminaRequirements.cmake` |
| `.github/workflows/ci.yml` | Workflow di build e test: Clang 20 + libc++, ASan/UBSan, GCC 16 su Linux, MinGW-w64 |

## Stato verificato

- **Storage denso**: 70/70 check.
- **Arena**: 153/153 check. Allineamento a 64 byte, esaurimento senza invalidare
  le viste precedenti, checkpoint/rollback, spostamento. Lo staging di
  `from_triplets` usa l'arena e deduplica sul posto.
- **Storage sparso**: 30/30 check. Include assemblaggio da triplette, conversione
  CSR↔CSC, `validate()`, `update_values()` senza riallocazione.
- **Allocazioni dopo il warm-up** (`numina_alloc_tests`, `numina_alloc_dense_tests`):
  il test sostituisce `operator new` e `operator delete` e conta le allocazioni.
  Zero per resize entro la capacità, viste, move, arena, `update_values`,
  `gemm`, `gemv`, `axpy` e i solve LU e Cholesky. Riportate ma non asserite:
  `clone`, `trim_to`, factorize, `symmetric_eigen`, `from_triplets` (3 per chiamata
  con arena esplicita) e `convert` (4). Il test rileva un'allocazione introdotta
  di proposito. Il ramo MinGW con `_aligned_malloc` non è verificato.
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
- **Operazioni dense** (BLIS e LAPACKE): 158/158 check. `gemm`, `gemv` e `axpy`
  confrontati con un riferimento scritto a mano, per `float` e `double`. LU,
  Cholesky e autovalori verificati con il residuo, e gli errori attesi
  (dimensioni, aliasing, matrice singolare o non definita positiva) restituiscono
  un `Error` esplicito.
- **Build da `3rdParty/`**: le ricette sotto sono state eseguite su Ubuntu 24.04.
  Test: storage 70/70, sparso 30/30, arena 153/153, backend 47/47, operazioni
  dense 158/158.
- **Sanitizer**: storage, sparso, arena, allocazioni e operazioni dense passano con
  ASan e UBSan con clang 20 e libc++ 20 su tutti i test di questa versione (le
  esecuzioni precedenti erano con clang 18). Backend con sanitizer non ancora verificati.
- **Benchmark** (`bench_gemm`, una esecuzione su 2 vCPU): l'overhead dello storage
  rispetto a BLIS diretto va da −1% a +2%. Il rumore della VM è ±5%, quindi il
  risultato non è conclusivo.

Non ancora misurato con precisione: le prestazioni. Vedi [TODO.md](TODO.md).

## Build

### Toolchain

`std::mdspan` non è disponibile in libstdc++ 13 né 14 (Ubuntu 24.04), ma lo è
in libc++ 20. Il progetto usa quindi Clang 20 + libc++, con il file
`cmake/toolchains/clang20-libcxx.cmake`. Il check di `std::mdspan` è in
`cmake/NuminaRequirements.cmake` e gira al configure sia del progetto sia del
pacchetto installato: un compilatore senza `mdspan` si ferma subito con un
messaggio che indica il toolchain da usare.

Il workflow CI compila anche con GCC 16 su Linux, installato dal PPA
`ubuntu-toolchain-r/test`: `std::mdspan` non è in libstdc++ prima di GCC 16, e
Ubuntu 24.04 fornisce solo GCC 14. La build con MinGW-w64 GCC su MSYS2 è nel
workflow descritto nella sezione seguente. Il check di configurazione rifiuta
comunque un compilatore senza `mdspan`.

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
fallisce; i demo vengono compilati ma non sono necessari. Non si usa il
toolchain di Clang: SuiteSparse è in puro C, e il toolchain aggiunge
`-stdlib=libc++` ai flag di link, che il compilatore C rifiuta (`cc: error:
unrecognized command-line option '-stdlib=libc++'`). Il toolchain serve a
Numina e a Ginkgo, che sono C++.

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
| `NUMINA_BUILD_TESTS` | `ON` | Test di storage denso e sparso, arena e allocazioni dopo il warm-up |
| `NUMINA_BLAS_ILP64` | `OFF` | `blas_int` a 64 bit. Va allineato alla build di BLIS e LAPACK. Non supportato dai binding CHOLMOD e UMFPACK, che usano `int32` |
| `NUMINA_BUILD_BACKEND_TESTS` | `OFF` | Test di integrazione (richiede `NUMINA_SUITESPARSE_DIR`) |
| `NUMINA_BUILD_BENCHMARKS` | `OFF` | `bench_gemm` (richiede `NUMINA_BLIS_DIR`) |
| `NUMINA_BUILD_PROTOTYPES` | `OFF` | Prototipo Ginkgo (richiede Ginkgo via `CMAKE_PREFIX_PATH`) |
| `NUMINA_BUILD_DENSE_OPS_TESTS` | `OFF` | Test dei wrapper BLIS (`gemm`, `gemv`, `axpy`) e LAPACKE (LU, Cholesky, autovalori). Richiede `NUMINA_BLIS_DIR` e `NUMINA_LAPACK_DIR` |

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
request e a richiesta manuale. Ha quattro job:

| Job | Runner | Build type | Compilatore |
|---|---|---|---|
| Clang 20 + libc++ | `ubuntu-24.04` | Release, Debug | `clang++-20` con il toolchain del repository |
| Clang 20 + libc++, sanitizer | `ubuntu-24.04` | Debug + ASan/UBSan | `clang++-20` |
| GCC 16 su Linux | `ubuntu-24.04` | Release, Debug | `g++-16` dal PPA `ubuntu-toolchain-r/test` |
| MinGW-w64 GCC | `windows-latest`, MSYS2 MINGW64 | Release, Debug | `g++` di MSYS2 |

Ogni job configura, compila ed esegue `ctest`. I test di backend e quelli di
operazioni dense non sono nel workflow, perché richiedono la build delle
dipendenze in `3rdParty/`.

> **Eseguito su GitHub Actions** sul merge `21ef6fe`: tutti e sette i job sono
> verdi, incluso GCC 16 su Linux in Release e Debug. Il job GCC 16 è l'unico
> compilatore Linux con `std::mdspan` nel workflow.

## Operazioni dense (BLIS e LAPACKE)

`numina/backend/blas.hpp` e `numina/backend/lapack.hpp` operano sui `DenseMatrix`
senza copie: i puntatori passati alle librerie sono quelli dei buffer Numina.
Ogni operazione controlla dimensioni e aliasing prima della chiamata e restituisce
un `std::expected`. Le fattorizzazioni consumano la matrice per move: `std::move(A)`
evita la copia, `A.clone()` la conserva.

```cpp
#include <utility>

#include "numina/backend/blas.hpp"
#include "numina/backend/lapack.hpp"

using numina::DenseMatrix;
using numina::backend::Op;

// C := 2 A B + C
auto r = numina::backend::gemm(Op::none, Op::none, 2.0, A, B, 1.0, C);

// Solve A X = B: factorize consumes A, solve overwrites B with X.
auto lu = numina::backend::LUFactorization<double>::factorize(std::move(A));
if (lu && lu->solve(B)) { /* B contiene X */ }
```

Disponibili per `float` e `double`: `gemm`, `gemv` e `axpy` da BLIS;
`LUFactorization` (LU con pivoting parziale), `CholeskyFactorization` (usa il
triangolo inferiore, il superiore non viene letto) e `symmetric_eigen` (autovalori
in ordine crescente, autovettori in colonna) da LAPACKE. Un programma completo
con questi tre usi è stato compilato con `-Werror` e eseguito con la build di
`3rdParty/`; il frammento sopra ne è l'estratto.

Il test è nel target `numina_dense_ops_tests`, da attivare con
`-DNUMINA_BUILD_DENSE_OPS_TESTS=ON -DNUMINA_BLIS_DIR=$PWD/3rdParty/install -DNUMINA_LAPACK_DIR=$PWD/3rdParty/install`.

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
- **Operazioni dense solo `float` e `double`, solo LP64.** Con
  `NUMINA_BLAS_ILP64` la compilazione di `numina/backend/blas.hpp` e `lapack.hpp`
  fallisce con un messaggio esplicito.
- **Dense LAPACK limitato** a LU, Cholesky e autovalori simmetrici: niente SVD,
  niente fattorizzazioni QR o a blocchi, niente condizionamento.

## Licenza

MIT, vedi [LICENSE](LICENSE).
