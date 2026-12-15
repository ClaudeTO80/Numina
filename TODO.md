# TODO — Piano di sviluppo di Numina

Stato legenda: `[x]` fatto e verificato · `[ ]` da fare · `[~]` parziale.
I riferimenti `§` puntano al documento di design `design_storage_array_high_performance_c_23.md` (non incluso nel repository).

## 1. Storage denso

- [x] `AlignedAllocator<T, 64>` basato su `operator new(..., align_val_t)` (§3.1)
- [x] `DenseMatrix<T>` column-major con `lda` padded a multipli di cache line (§3.2)
- [x] Vista `std::mdspan` con `layout_stride`, validazione `stride(0) == 1` (§3.2)
- [x] Move-only con movimento esplicito che svuota la sorgente, `clone()` esplicito
- [x] `resize()` con riuso della capacità; contenuto indefinito dopo il resize (scelta documentata)
- [x] `trim_to()` per rilasciare la memoria in eccesso (§3.3)
- [x] Controllo di range BLAS **prima** dell'allocazione (correzione rispetto al documento)
- [ ] Micro-matrici `2x2`, `3x3`, `4x4` con dispatch inline (§3.4)
- [x] Wrapper C++ per le operazioni dense di BLIS (`gemm`, `gemv`, `axpy`) che usino `to_blas()`, per float e double, con controllo di dimensioni e aliasing (`numina/backend/blas.hpp`). Verificato con la build di BLIS da `3rdParty/`, 158/158 check
- [x] Wrapper LAPACKE: `LUFactorization` (getrf/getrs), `CholeskyFactorization` (potrf/potrs, triangolo inferiore), `symmetric_eigen` (syevd), che consumano la matrice per move (`numina/backend/lapack.hpp`). Verificato con LAPACK compilato contro BLIS da `3rdParty/`, come nel README
- [ ] Supporto `ILP64` completo (oggi il flag cambia solo `blas_int`; i binding usano `int32`)

## 2. Storage sparso

- [x] `CompressedMatrix<T, I, Major>` con alias `SparseMatrixCSR` e `SparseMatrixCSC`
- [x] Tre array allineati a 64 byte, viste non proprietarie `CompressedView` (§4)
- [x] Assemblaggio da triplette: ordinamento, somma dei duplicati, un passaggio sequenziale (§4.2)
- [x] Conversione CSR↔CSC in tempo lineare, indici minori strettamente crescenti (§4.3, §4.5)
- [x] `update_values()` senza riallocazione (§4.1)
- [x] `validate()` che controlla puntatori monotoni, range e ordinamento
- [ ] Separazione esplicita **topologia / valori** (`TopologyHandle`, §4.1): oggi il pattern è copiato dentro ogni matrice
- [ ] Riuso dei buffer nella conversione CSR↔CSC (§4.5): oggi `convert()` alloca il risultato
- [x] Staging COO in arena (§4.2): `from_triplets` usa l'arena e deduplica sul posto, senza il secondo buffer. Il wrapper senza arena crea un'arena di servizio. Allocazioni misurate: 3 per chiamata con arena esplicita (vedi sezione 6)
- [ ] Riordino di righe/colonne: RCM per la banda, AMD/COLAMD per il fill-in (§4.3). Nota: UMFPACK e CHOLMOD già riordinano internamente, quindi serve solo per controllo esplicito
- [ ] Operazioni sparse di base (SpMV, SpMM) su `CompressedMatrix`, oggi solo tramite Ginkgo

## 3. Arena e temporanei

- [x] Arena lineare a checkpoint allineata a 64 byte (§5): `numina/arena.hpp`, 153/153 check, ASan/UBSan puliti su arena e sparso
- [x] Reset a costo zero e vincolo di ciclo di vita delle viste (§5): `rollback()` e `reset()` riportano l'offset senza costi. Le viste prese dopo un checkpoint non vanno usate dopo il rollback, ma questo è documentato, non imposto dal tipo
- [x] Uso dell'arena nello staging
- [ ] Uso dell'arena nella conversione CSR↔CSC (il risultato resta allocato in `std::vector`)

## 4. Backend

### Ginkgo
- [x] `bind_csr()` zero-copy, verificato per puntatori; `copy_detected` se la libreria copia
- [x] `bind_vector()` zero-copy
- [x] Prototipo di verifica zero-copy (`prototypes/`)
- [x] Solutore iterativo: GMRES(m) e BiCGSTAB con precondizionatore Jacobi (`numina/backend/ginkgo_solvers.hpp`). Verificato sulla matrice non simmetrica: errore ~10⁻¹³, risultati espliciti su non convergenza e input non validi
- [x] Solutore SPD (CG) con lo stesso precondizionatore: verificato sul Laplaciano, errore ~10⁻¹³. Il confronto di prestazioni con CHOLMOD resta nella sezione benchmark
- [ ] Build con executor OpenMP (`GINKGO_BUILD_OMP`) e test del binding su di esso
- [ ] Build CUDA/HIP, da valutare quando c'è un target GPU
- [ ] Rimuovere il prototipo quando i test di integrazione lo coprono pienamente

### SuiteSparse
- [x] `CholmodCholesky`: LLᵀ con `final_ll = 1`, triangolo superiore, rifiuta entry sotto la diagonale e matrici non definite positive
- [x] `UmfpackLU`: LU con `refactor()` che riusa l'analisi simbolica e rifiuta pattern diversi
- [ ] Zero-copy verificato per CHOLMOD e UMFPACK. Oggi la garanzia è per costruzione: i puntatori non sono verificati come per Ginkgo
- [ ] Ridurre la copia dei valori di UMFPACK (oggi `nnz` doubles in più per il raffinamento iterativo)
- [ ] Silenziare o intercettare il warning di CHOLMOD per matrici non definite positive (oggi va su stderr)
- [ ] Supporto `int64` (`cholmod_l_*`, `umfpack_dl_*`) per problemi con `nnz` oltre `2³¹`
- [ ] Adapter per `SPQR` (ortogonale, minimi quadrati) e `KLU` (circuiti), se servono

### Test di integrazione
- [x] Cross-backend: Ginkgo calcola `b = A·x`, CHOLMOD e UMFPACK recuperano `x`
- [ ] Test con matrici reali (es. Matrix Market) invece di quelle generate
- [ ] Test di regressione sulla tolleranza: soglia per backend fissata e documentata

## 5. Build, packaging e distribuzione

- [x] CMake con target `numina` header-only, opzioni per test, backend, benchmark, prototipi
- [x] Check di `std::mdspan` al configure, condiviso in `cmake/NuminaRequirements.cmake`
- [x] Stesso check di `std::mdspan` nel pacchetto installato (`NuminaConfig.cmake`), con messaggio che indica il toolchain (provato con stub di `mdspan`)
- [x] Toolchain Clang 20 + libc++ (`cmake/toolchains/`), senza compilatori C o Fortran non usati
- [x] Script `scripts/fetch-3rdparty.sh` con versioni fissate in `3rdParty/versions.txt`
- [x] Build delle dipendenze da `3rdParty/` con le ricette del README (BLIS, LAPACKE, SuiteSparse, Ginkgo). Due correzioni alle ricette: SuiteSparse non usa il toolchain di Clang (è C puro, `-stdlib=libc++` nei flag di link fa fallire il compilatore C); LAPACK richiede `gfortran`, non incluso nel sistema di partenza
- [ ] Verificare `cmake --install` e `find_package(Numina)` da un progetto esterno con un toolchain reale
- [x] Job GCC 16 su Linux (`gcc-16-linux` in `ci.yml`, PPA `ubuntu-toolchain-r/test`): verde su GitHub Actions in Release e Debug, sul merge `21ef6fe`. `std::mdspan` non è in libstdc++ prima di GCC 16; GCC 15 di Ubuntu e GCC 14 non lo hanno
- [ ] Superbuild CMake che compili le dipendenze in `3rdParty/` (oggi le ricette sono manuali, nel README)
- [x] Workflow CI (GitHub Actions) in `.github/workflows/ci.yml`: Clang 20 + libc++, ASan/UBSan, GCC 16 su Linux, MinGW-w64 su MSYS2, con matrice Release/Debug. Tutti e sette i job verdi sul merge `21ef6fe`. Backend e operazioni dense esclusi dal workflow, vedi sotto
- [ ] Documentazione API con Doxygen (commenti già in stile Doxygen, manca il `Doxyfile`)
- [ ] Backend (test di integrazione) e operazioni dense nel workflow CI: richiedono BLIS, LAPACKE, SuiteSparse e Ginkgo, da installare nel job con le ricette di `3rdParty/`

## 6. Benchmark e prestazioni

- [x] `bench_gemm`: confronto storage vs BLIS diretto, con alternanza delle misure e mediana del rapporto
- [~] **Misura affidabile** su host dedicato: la VM attuale (2 vCPU) ha rumore ±5–20% e non permette di confermare l'obiettivo del 2–3% di overhead (§ design). Eseguito `bench_gemm` con la build di `3rdParty/`: overhead da −1% a +2% su 250, 500, 1001 e 1024, non conclusivo per il rumore
- [ ] Benchmark di SpMV: `CompressedMatrix` (via Ginkgo) contro Ginkgo diretto
- [ ] Benchmark di fattorizzazione: CHOLMOD e UMFPACK, con e senza `refactor()`
- [x] Contare allocazioni nei cicli numerici (obiettivo: zero dopo il warm-up, §2): `tests/test_alloc.cpp`, con sostituzione globale di `operator new`/`delete`. Asserite a zero: resize, viste, move, arena, `update_values`, `view`/`validate`, `gemm`/`gemv`/`axpy`, solve LU e Cholesky. Riportate: clone, trim_to, factorize, eigen, `from_triplets`, `convert`. Non coperti: backend Ginkgo e SuiteSparse (non presenti nell'ambiente di verifica)
- [ ] Misurare il costo della conversione CSR↔CSC normalizzato su `nnz`

## 7. Qualità del codice

- [x] Test di storage, sparso, arena, integrazione dei backend e operazioni dense: 70 + 30 + 153 + 47 + 158 check, con la build di `3rdParty/`
- [x] Test con ASan e UBSan, inclusa la rilevazione di perdite
- [x] `-Wall -Wextra -Wpedantic -Werror` sui test di storage e sparso
- [x] Attivare `-Werror` anche sui test di backend: compilati e passati con clang 18 + libc++ 18, Ginkgo 57101be, SuiteSparse di sistema. Ha fatto emergere la chiamata `apply` deprecata in Ginkgo, corretta con `apply_vector`
- [ ] Analisi statica (clang-tidy) con configurazione del progetto
- [ ] Test di robustezza su input malformati (indici negativi, nnz enormi) oltre a quelli già presenti

## 8. Limiti noti

Elenco ripreso dal README, da risolvere o da documentare:

- [ ] Indici solo `int32` nei backend CHOLMOD e UMFPACK
- [ ] Copia dei valori in UMFPACK per il raffinamento iterativo
- [ ] Warning di CHOLMOD su stderr
- [ ] Ginkgo solo con executor reference nella build attuale
- [ ] Operazioni dense solo `float` e `double`, solo LP64 (`ILP64` è rifiutato a compile-time)
- [ ] Prestazioni non misurate in modo affidabile

## Ordine di lavoro proposto

1. ~~Solutore iterativo Ginkgo (GMRES/BiCGSTAB + Jacobi) come terzo confronto.~~ Fatto.
2. Arena e staging COO (§4.2, §5): elimina le allocazioni nei cicli.
3. Benchmark affidabili su un host dedicato (§6): senza di essi le prestazioni restano non dimostrate.
4. Packaging verificato (`cmake --install`, `find_package` da progetto esterno) e CI eseguita su GitHub Actions.
5. ~~Wrapper LAPACK e BLIS per le operazioni dense, ora che il link è corretto.~~ Fatto (vedi sezione 1), con i limiti di verifica indicati lì.
6. Riduzione della copia in UMFPACK e supporto `int64`.
