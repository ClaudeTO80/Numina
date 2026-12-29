# TODO — Numina development plan

Legend: `[x]` done and verified · `[ ]` to do · `[~]` partial.
References `§` point to the design document `design_storage_array_high_performance_c_23.md` (not included in the repository).

## 0. Moduli numerici

- [x] Modulo LinAlg (`modules/linalg/`, target `Numina::linalg`): LAPACKE, SuiteSparse (CHOLMOD, UMFPACK), la sparse direct generica, Ginkgo e Spectra spostati fuori da storage. `backend/blas.hpp` resta in storage perché `dense_arith.hpp` lo usa per `gemm`; spostarlo avrebbe creato una dipendenza circolare storage → linalg. Verificato con clang 20 + libc++ 20: default 29/29; con BLIS sostituito da OpenBLAS, LAPACKE 3.12, SuiteSparse e Spectra 1.2 alla commit pinnata, 35/35; consumer `find_package` compila e linka, con umfpack.h e lapacke.h da aggiungere esplicitamente dal consumer
- [x] ExprTk condiviso da tutti i moduli: il percorso e l'opzione `NUMINA_EXPRTK` sono in `cmake/NuminaExprTk.cmake`, che espone il target `Numina::exprtk`. Il modulo ode lo usa invece di definire il proprio percorso. Verificato con clang 20 + libc++ 20: configurazione di default senza il test ExprTk; con `NUMINA_EXPRTK=ON`, `numina_ode_expression` 1/1 e CTest completo 31/31, senza warning
- [x] `3rdParty/` alla radice del repository, condiviso da tutti i moduli, con `scripts/fetch-3rdparty.sh`. Verificato lo script su una copia ridotta: QUADPACK ed ExprTk alle commit pinnate
- [x] Correzioni dopo la ristrutturazione: il test ExprTk `numina_ode_expression` era scomparso ed è tornato in `modules/ode` dietro `NUMINA_EXPRTK`; `numina_quadpack` si trovava in storage ma il sorgente è in `modules/quadrature/tests`, quindi `NUMINA_QUADPACK` non configurava (ora in quadrature); il test sparse SDIRK non configurava (percorso errato in storage, ora in ode). Verificato con NUMINA_EXPRTK, NUMINA_QUADPACK (gfortran) e i test opzionali: 37/37
- [ ] Verificare `modules/linalg` con Ginkgo: `NUMINA_BUILD_BACKEND_TESTS` e `NUMINA_BUILD_PROTOTYPES` non sono stati compilati, perché Ginkgo non è disponibile in apt e la sua build non è stata fatta
- [ ] Scaricare e costruire BLIS, LAPACK, SuiteSparse e Ginkgo dai pin di `3rdParty/versions.txt`: finora verificati solo QUADPACK ed ExprTk con lo script, mentre gli altri sono stati sostituiti da pacchetti di sistema
- [ ] Verifica su Windows di `modules/linalg` e del backend QUADPACK
- [x] Unione in un unico repository: `modules/interpolation/` (da Approxima 0.12.0) e `modules/spectral/` (da Spectrum++ 1.0.0). Namespace e percorsi di include invariati. Verificato con la build unificata: 14/14 test CTest, senza warning (GCC 13.3, Release)
- [~] Verificare la CI di GitHub con i moduli inclusi: il run `CI` su `1dda191` (2026-12-17) è verde e i moduli sono attivi di default (`NUMINA_BUILD_INTERPOLATION`, `NUMINA_BUILD_SPECTRAL`). Resta da controllare nei log che il job con sanitizer esegua davvero i test di stress spettrali
- [ ] Eliminare i repository `ClaudeTO80/Approxima` e `ClaudeTO80/Spectrum-` dopo conferma esplicita
- [x] Namespace uniformati sotto `numina::`: `numina::matrix`, `numina::linalg`, `numina::approxima`, `numina::spectrum`. Verificato con clang 20 + libc++ 20: 19/19 test di default, 510/510 dense ops, 36/36 allocazioni dense, 33/33 sparse direct
- [ ] Storia git dei moduli: i file sono stati copiati, la storia dei repository sorgente non è importata

## 0d. Statistica (`modules/statistics/include/numina/statistics/`)

- [x] Statistiche descrittive (media, varianza campionaria e di popolazione, deviazione standard, mediana, quantili con interpolazione lineare, asimmetria e curtosi con correzione opzionale, `describe`), con somma compensata di Neumaier e varianza a due passate. Riferimenti NumPy 2.5 / SciPy 1.18 nel test
- [x] Covarianza e correlazione di Pearson (`covariance`, `pearson_correlation`), con `degenerate_sample` per varianza nulla
- [x] Regressione lineare semplice (`linear_fit`): coefficienti, R², errori standard di pendenza e intercetta, deviazione standard residua. Confronto con `scipy.stats.linregress`
- [x] Distribuzione normale: densità, funzione di ripartizione (`std::erfc`) e quantile per bisezione, senza coefficienti tabulati
- [x] Ranghi medi e correlazione di Spearman (`average_ranks`, `spearman_correlation`, `statistics/rank.hpp`), con pareggi. Riferimenti SciPy 1.18 con pareggi in uno e in entrambi i campioni; 33/33 in `test_rank`, `test_statistics` ancora 240/240 (PR #6)
- [x] Codici di errore `empty_sample`, `insufficient_samples`, `degenerate_sample`, `non_finite_input` aggiunti all'enum condiviso `numina::Error` (`modules/storage/include/numina/error.hpp`)
- [x] Verificato con g++ 13 + ASan/UBSan (240/240) e build CMake del modulo con target `numina` di prova (ctest verde). Un valore di riferimento alterato fa fallire il test
- [ ] Verificare con clang 20 + libc++ 20 (toolchain del progetto, non disponibile nell'ambiente di lavoro). Con clang 18 su libstdc++ 13 né `test_statistics` né `test_rank` compilano: manca `std::expected`
- [ ] Build completa dalla radice con `NUMINA_BUILD_STATISTICS=ON` (richiede `std::mdspan`) e verifica che il consumer `find_package(Numina)` veda `Numina::statistics`
- [~] Documentazione Doxygen del modulo: pagina `docs/doxygen/modules/statistics.md`, inserimento in `Doxyfile` e nel mainpage. Non compilata: Doxygen non installato nell'ambiente
- [ ] Intervalli di confidenza e p-value per la regressione (richiedono la distribuzione t, cioè la funzione beta incompleta, non ancora implementata)
- [ ] Quantile normale per p vicino a 1 con precisione piena: oggi limitato dalla rappresentazione di p

## 0b. Quadratura 1D (`modules/quadrature/include/numina/quadrature/`, `modules/storage/include/numina/backend/quadpack.hpp`)

- [x] Gauss-Legendre a N fisso (nodi per Newton, cache statica) e coppia Gauss-Kronrod 7-15 con driver adattivo nativo, errori via `std::expected` (`numina::quadrature::native`)
- [x] Intervalli infiniti (`integrate_to_infinity`, `integrate_from_infinity`, `integrate_whole_line`) e `tanh_sinh` per estremi singolari, entrambi nativi
- [x] Backend QUADPACK opzionale (`NUMINA_QUADPACK=ON`, `3rdParty/quadpack` fissato a `ab42d50`): primario nelle API pubbliche, con `Result::backend`. Shim C con contesto `thread_local` e workspace `calloc`; eccezioni rilanciate all'host; test `test_quadpack.cpp` 65/65, ASan/UBSan puliti; `find_package` verificato con un consumer esterno
- [x] Toolchain: `-stdlib=libc++` solo sulle righe di link C++ (`CMAKE_CXX_LINK_FLAGS`), non più su tutti i linguaggi. Suite completa di default 20/20 dopo il cambio
- [x] Driver nativo: l'errore stimato non è un limite. Corretto con un controllo incrociato con `tanh_sinh` sui risultati suddivisi: un disaccordo restituisce `ill_behaved_integrand` invece di un successo falso. Verificato 2026-12-19 con clang 20 + libc++ 20: 560/560 in `test_quadrature` (test di regressione `test_adaptive_singularity_no_false_success`; con il controllo disabilitato il test fallisce 6 verifiche), ASan/UBSan puliti. Resta aperto: l'estrapolazione (QAGS/QAGI) per accettare `x^-0.9` su [0,1] invece di rifiutarlo
- [ ] Verifica su Windows: link di `numina_qp.dll` (MinGW-w64, `-static`) con un consumer MSVC e `lib.exe /def:`. Oggi solo export e dipendenze controllati. Rinviata su richiesta
- [ ] Silenziare `xerror` di QUADPACK (stderr) senza modificare il sorgente fissato
- [ ] Integrando che riceve anche la distanza dall'estremo (`f(x, d)`), per eliminare il limite su `1/sqrt(x(1-x))` a x = 1 nel backend nativo
- [ ] Regole Kronrod di ordine superiore (G10-K21, G15-K31) come policy nel driver nativo
- [ ] Heap del driver nativo su `arena` per un regime senza allocazioni
- [ ] Decisione di API per integrandi vettoriali (`std::span`)

## 0c. Solutori ODE (`modules/ode/include/numina/ode/`)

- [x] Driver esplicito adattivo su stato denso (`integrate`), RK4 a passo fisso (`integrate_fixed`) e Dormand-Prince 5(4) come default; errori via `std::expected`. Verificato: ordine 4 misurato per RK4, condizioni d'ordine dei tableau controllate sui coefficienti, 44/44 check, ASan/UBSan, clang 20 + libc++ 20
- [x] Equazioni testuali con ExprTk (`expression.hpp`): `ExpressionSystem` richiamabile come un lambda, parametri modificabili senza ricompilare, `integrate_expression`. Opzione `NUMINA_EXPRTK`, ExprTk fissata a `1e4a80b5`. 31/31 check, risultati identici bit a bit al lambda
- [x] Solutore implicito SDIRK a 2 stadi (`integrate_implicit`, `alexander_sdirk2`), Jacobiana per differenze finite, LU densa senza dipendenze. 34/34 check; Robertson a t = 40 entro 3e-8 dei riferimenti
- [x] Coppia embedded di ordine 2 o 3 per l'SDIRK: `sdirk_3_2` (ordine 3, embedded di ordine 2, 3 stadi, stiffly accurate, A-stabile). Condizioni d'ordine, A-stabilità e radice di gamma verificate nei test; decadimento lineare 50 passi contro 506, Robertson a t = 40 789 contro 3050. Build clang 20 + libc++ 20 CTest 27/27, ASan/UBSan puliti
- [x] Runge-Kutta di ordini diversi (`tableau.hpp`): Eulero (1), punto medio e Heun (2), Kutta a 3 stadi (3), pair Heun-Eulero 2(1) e Bogacki-Shampine 3(2). Ordini misurati a passo fisso su y' = -y: 1.004, 2.007, 3.007 (n = 80, 160, 320), condizioni d'ordine verificate nei test. Test esplicito 66/66, clang 20 + libc++ 20, ASan/UBSan puliti
- [x] Riuso della Jacobiana tra passi con una strategia di aggiornamento: la Jacobiana si ricostruisce solo se manca, se ha più di `kJacobianMaxAge` = 20 tentativi, o se un passo fallisce usando una Jacobiana precedente (in quel caso si riprova lo stesso passo, senza ridurlo). Contatore `Stats::jacobians`. Valutazioni di f rispetto a `main` (stesso passo accettato): lineare 3036 → 2556 (−16%), stiff 2987 → 2424 (−19%), Robertson a t = 40 24516 → 15845 (−35%). 72/72 check con g++ 13 + ASan/UBSan. Non verificato: clang 20 + libc++ 20 (libc++ non installato nell'ambiente)
- [x] Newton con Jacobiana aggiornata quando la convergenza rallenta: se la correzione di un tentativo non scende almeno del 50% rispetto alla precedente e la Jacobiana non è stata costruita per questo tentativo, si ricostruisce in (t, y) e si rifattorizza M, una volta per tentativo (`Stats::jacobian_refreshes`). Su Robertson a t = 40: 13 → 11 tentativi rifiutati, 7 → 5 fallimenti di Newton, valutazioni 15845 → 15823 (refresh attivato 2 volte). Gli altri due problemi non attivano il percorso. 73/73 check con g++ 13 + ASan/UBSan. Non verificato: clang 20 + libc++ 20; test_ode_expression non compilato (ExprTk non scaricato nell'ambiente)
- [x] Jacobiana sparsa e fattorizzazione via UMFPACK per sistemi grandi (`modules/ode/include/numina/ode/implicit_sparse.hpp`, `integrate_implicit_sparse`, opzione `NUMINA_BUILD_ODE_SPARSE_TESTS`). Il pattern di Jacobiana è dato dall'utente (CSC, valori ignorati) e completato con la diagonale; le colonne si colorano in greedy e si perturbano per gruppo, quindi una ricostruzione costa un valutazione di f per colore. Il Newton usa `UmfpackLU` con `refactor()` a ogni cambio di h. Il ciclo SDIRK è condiviso con il driver denso (`detail::sdirk_run` con una policy per l'algebra lineare): le valutazioni del driver denso non cambiano. Verifica: sparso e denso coincidono a 1e-15 su un problema non lineare a banda (n = 120), valutazioni 58454 → 27332; calore 1D con un modo stiff, errore 3e-10 rispetto alla soluzione esatta (n = 200); griglia 12×12 (5 punti), coincidenza a 3e-20. 13/13 check con g++ 13 + UMFPACK 7.6.1, ASan/UBSan puliti. Non verificato: `cmake` del progetto (richiede mdspan, non disponibile), clang 20 + libc++ 20. Limiti: la soluzione è allocata dentro il binding UMFPACK a ogni iterazione di Newton; il pattern deve contenere tutti i non zeri della Jacobiana, e non è controllato
- [x] Metodi completamente impliciti (Radau IIA, 3 stadi, ordine 5) per problemi stiff di ordine alto (`modules/ode/include/numina/ode/radau.hpp`, `integrate_radau5`). Sistema 3n x 3n con LU densa, Jacobiana per differenze finite a ogni passo, errore per step doubling (Richardson, p = 5). Verifica: condizioni d'ordine e ordine di stadio 3 controllati sui coefficienti; ordine locale misurato 60 e 71 (atteso 64) su due problemi; stiff y' = -1e6 (y - cos t) con 18 passi accettati contro un budget di 5000 passi che il driver esplicito non rispetta; Robertson a t = 40 entro 1e-4 dei riferimenti. 39/39 check con g++ 13, ASan/UBSan puliti. Limiti: un Jacobiano per passo (nessun riuso), tre passi per tentativo, nessun riuso della fattorizzazione tra tentativi; niente versione sparsa; non verificato con clang 20 + libc++ 20
- [x] FSAL nel Dormand-Prince e nel Bogacki-Shampine (`tableau.hpp`, campo `fsal`; `rk_step` salta lo stadio già noto). Il primo tentativo costa tutti gli stadi, i successivi uno in meno. Valutazioni rispetto a prima: y' = -y su [0, 20] 721 → 619 (−14%), oscillatore su [0, 50] 4662 → 3997 (−14%). Soluzione bit-identica al codice precedente (620 accettati, 46 rifiutati, stesso valore finale). 66/66 check con g++ 13, ASan/UBSan puliti, `-Werror`. Non verificato: clang 20 + libc++ 20 (libc++ non installato nell'ambiente)
- [x] Rilevamento di eventi e output denso oltre ai punti accettati (`modules/ode/include/numina/ode/events.hpp`: `make_dense_output`, `interpolate`, `find_events`). Interpolante di Hermite cubico sui punti accettati, con f ricalcolata in ogni punto (un valutazione per punto, riportata). Eventi come cambio di segno di g, localizzati per bisezione sull'interpolante senza valutazioni di f. Verifica: errore dell'interpolante 4e-9 su [0, 2 pi] per l'oscillatore; eventi su cos t a pi/2 (direzione -1) e 3 pi/2 (+1) entro 1e-7; integrazione all'indietro; errore su intervalli non validi. 25/25 check, ASan/UBSan puliti. Limiti: due attraversamenti nello stesso passo non si vedono; un tocco senza cambio di segno non è un evento; uno zero esattamente su un punto accettato viene contato al passo successivo sul bordo; l'interpolante è O(h^4), quindi con passi grandi (Radau a rtol 1e-9) l'errore è circa 2e-6. Le derivate ai punti accettati sono memorizzate in `Solution::dydt` dai driver FSAL (Dormand-Prince, Bogacki-Shampine), Radau e SDIRK (tableau stiffly accurate): nessuna valutazione di ricalcolo. Dove non sono memorizzate (RK non FSAL, `integrate_fixed`) f viene richiamata in ogni punto. Conteggi del driver esplicito invariati (619 e 3997). Limite in più: con Radau la derivata memorizzata porta l'errore del Newton amplificato dalla rigidità (2.7e-7 su Robertson).
- [ ] Tolleranza e iterazioni di Newton del driver implicito nelle `Options`, invece di costanti interne
- [ ] Verifica su MSVC e Windows dei moduli ODE
- [ ] Confronto con una libreria di riferimento (SUNDIALS o Boost.Odeint) su problemi comuni, con errore e numero di valutazioni
- [ ] Pair esplicito di ordine alto per tolleranze strette (per esempio Dormand-Prince 8(7) o Verner), oggi il massimo è il 5(4)
- [ ] Metodi multistep BDF e Adams a passo e ordine variabili, per problemi stiff e non stiff
- [ ] Equazioni differenziali-algebriche (DAE), almeno di indice 1, con i metodi impliciti esistenti
- [x] Sistemi a molte variabili con Jacobiana sparsa collegata a UMFPACK del backend SuiteSparse: fatto con `integrate_implicit_sparse` (vedi la voce sopra). Base disponibile per la sezione 0d, che resta da progettare

## 0d. Discretizzazione spaziale per PDE in più dimensioni (da progettare)

Nessuna voce è implementata. Il percorso previsto è il method of lines: lo spazio si discretizza su una griglia, il problema diventa un sistema ODE grande e spesso stiff, e si usa il solutore della sezione 0c.

- [ ] Progettazione del modulo: griglie 1D, 2D e 3D (cartesiane, uniformi), e il ruolo rispetto a `modules/ode/include/numina/ode/`
- [ ] Operatori di differenze finite come matrici sparse (Laplaciano, divergenza, gradiente) su `CompressedMatrix`
- [ ] Condizioni al contorno di Dirichlet, Neumann e periodiche sulla griglia
- [ ] Elementi finiti o volumi finiti come alternativa alle differenze finite, da valutare su un problema di riferimento
- [ ] Test di convergenza spaziale su un problema con soluzione esatta (per esempio il calore con soluzione gaussiana), con ordine misurato
- [ ] Benchmark del sistema risultante: dimensione, nonzeri e costo della fattorizzazione, contro il solutore denso

## 0e. Funzioni speciali (`modules/special/include/numina/special/`)

Header-only, namespace `numina::special`, target `Numina::special`, option `NUMINA_BUILD_SPECIAL`. Each function returns `std::expected<double, SpecialError>` where the domain is limited.

- [x] Gamma family: `digamma` (reflection, recurrence, asymptotic), `gamma_p` and `gamma_q` (regularized incomplete, power series and Lentz continued fraction), `beta`, `log_beta`
- [x] Integrals: `dawson` (positive series, asymptotic for |x| >= 25), `fresnel_s` and `fresnel_c` (|x| <= 3), `expint_e1`, `expint_en`, `expint_ei`, `si`, `ci` (|x| <= 20), `shi`, `chi`
- [x] `riemann_zeta` for real s > 1 (Euler-Maclaurin), `polylog` for real |z| < 1
- [x] `hyp1f1` (Kummer) and `hyp2f1` (Gauss, |z| < 1), by series
- [x] Orthogonal polynomials: `legendre`, `chebyshev_t`, `chebyshev_u`, `hermite_h`, `laguerre`, `jacobi`, by recurrence
- [x] Complete elliptic integrals `ellint_k` and `ellint_e` (AGM, 0 <= m < 1, E also at m = 1)
- [x] `airy_ai` and `airy_bi` (|x| <= 5), `bessel_j` and `bessel_i` (integer order; |x| <= 20 for J), `spherical_bessel_j`
- [x] Test `modules/special/tests/test_special.cpp`: 226/226 checks against mpmath 1.3.0 at 30 digits, closed forms, identities and domain errors. Verified with g++ 13 (-Werror, ASan/UBSan), clang 18 + libc++ 18 (-Werror), standalone CMake and the root build with only this module on
- [x] Accuracy measured against mpmath at the domain edges: Ai, Bi at |x| = 5 below 4e-14; J_n at |x| = 20 below 3e-12; Si at 20 about 1e-13, Ci at 20 about 4e-12; Fresnel at |x| = 3 about 2e-15; zeta in [1.001, 30] below 3e-16
- [ ] Bessel Y_n, K_n, Hankel H^(1) and H^(2), and non-integer order (Temme's method or series of general order)
- [ ] Kelvin functions ber, bei, ker, kei
- [ ] Airy functions for |x| > 5 (Bessel representation or asymptotic expansion)
- [ ] Fresnel integrals for |x| > 3 (auxiliary functions f and g); Si, Ci, Shi, Chi for large |x| (asymptotic expansions)
- [ ] `riemann_zeta` for s <= 1 (functional equation); `polylog` for |z| >= 1 and for complex arguments
- [ ] Whittaker functions M and W, and Kummer U
- [ ] Mathieu functions
- [ ] Jacobi elliptic functions sn, cn, dn; incomplete elliptic integrals F, E, Pi; Weierstrass ell-P
- [ ] Legendre functions Q_n and associated P_l^m; spherical Bessel y_n and h_n
- [ ] Not wrapped on purpose: erf, erfc, tgamma and lgamma are already in <cmath>
- [x] Doxygen: module page `docs/doxygen/modules/special.md` (`special_module`), linked from the mainpage and from the Doxyfile input; no Doxygen warnings come from this module (Doxygen 1.9.8). Measured accuracy is in the page, section "Accuracy"
- [ ] Verification with the project toolchain (clang 20 + libc++ 20): not run here, only libc++ 18. Clang sanitizers are not installed in this environment
- [ ] Windows and MSVC: `long double` is `double` there, so the accuracy figures above are not valid and the tests need looser tolerances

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
- [x] LAPACKE wrappers: `LUFactorization` (getrf/getrs), `CholeskyFactorization` (potrf/potrs, lower triangle), `symmetric_eigen` (syevd by default, or syev through `EigenDriver::qr_iteration`) and `symmetric_eigenvalues` (values only, with the same driver choice; both drivers call dsterf, so the values coincide), which consume the matrix by move (`numina/backend/lapack.hpp`). Verified 2026-12-16 with BLIS and LAPACK 3.12.1 built with the README recipes (510/510 checks, clang 18 + libc++ 18; residuals and orthogonality of the eigenvectors around 10⁻¹⁴ for double). The driver is checked against raw LAPACKE calls outside the suite. Nonsymmetric eigenproblems: `general_eigen` (LAPACK `geev`, right, left or both eigenvectors, output order chosen with `EigenOrder`) and `general_eigenvalues`. SVD: `svd` (LAPACK `gesdd`, values only, economy or full). Real Schur form: `real_schur` (LAPACK `gees`, optional Schur vectors, ordering by sign of the real part). Each checked by residuals in complex arithmetic, orthogonality, reconstruction, and quasi-triangular structure; a deliberate permutation error and a swapped `Vt` index are both detected. Re-run for 0.1.0 with the system LAPACKE and OpenBLAS still open
- [x] Partial symmetric eigenproblem by index: `symmetric_eigen_by_index` and `symmetric_eigenvalues_by_index` (LAPACK `syevr`, range `'I'`, 0-based inclusive range in ascending order; `invalid_option` for an empty or out-of-range selection). Doxygen-documented; no new dependency. Verified 2026-12-18 with clang 18 + libc++ 18, OpenBLAS in place of BLIS, LAPACKE 3.12.0: 812/812 checks in `test_dense_ops` (112 new, compared with the full spectrum and residuals, repeated eigenvalues, error paths), clean under ASan and UBSan, `-Werror`. Two mutations on a copy: a 0-based `il` makes the program crash with a heap error (not a clean check failure), a reversed result fails 16 checks. Timing, n = 1000, k = 5, one thread, best of 3: values only 0.095 s full vs 0.083 s subset (1.14×, the tridiagonal reduction dominates), with eigenvectors 0.212 s vs 0.088 s (2.4×). The nonsymmetric and sparse cases are done through Spectra, see the item below
- [x] Partial symmetric eigenproblem by value interval: `symmetric_eigenvalues_in_interval` and `symmetric_eigen_in_interval` (LAPACK `syevr`, range `'V'`, half-open interval (vl, vu]; `invalid_option` if vl ≥ vu or a bound is NaN; the number of values is only known after the call, so the vectors path uses a temporary n×n matrix). Doxygen-documented, no new dependency. Verified 2026-12-18 with clang 18 + libc++ 18, OpenBLAS in place of BLIS, LAPACKE 3.12.0: 884/884 checks in `test_dense_ops` (60 new: exact count against the full spectrum, residuals, orthonormality, empty interval, whole spectrum, exact boundary semantics on diag(1,2,3,4), error paths), clean under ASan and UBSan, `-Werror`. Mutations on a copy: an accepted empty interval fails 2 checks; the lower bound included on the vectors branch fails 4, and on the values branch fails 4 (the boundary test originally covered only the values branch, the vectors-branch check was added after the mutation exposed that gap). Not tested: infinite bounds
- [x] Partial eigenproblems through Spectra 1.2 (`numina/backend/spectra.hpp`): `symmetric_sparse_eigen` (Lanczos), `general_dense_eigen` and `general_sparse_eigen` (Arnoldi), with selections by magnitude, algebraic value, real and imaginary part; eigenvectors returned; CSR and CSC both read in place. Dependencies: Spectra pinned in `3rdParty/versions.txt`, Eigen 3.4 from the system package (not pinned yet: its commit must be taken from the official repository). Verified 2026-12-18 with clang 18 + libc++ 18, OpenBLAS in place of BLIS, LAPACKE 3.12.0: 147/147 checks in `test_spectra` (symmetric sparse against the full dense spectrum, CSR and CSC, a float instance, nonsymmetric dense and sparse checked as eigenvalues that dominate under the rule, residuals, error paths, and a regression on 20 seeded matrices for the default subspace), clean under ASan and UBSan, Doxygen without warnings on `spectra.hpp`. Mutations on copies: the dense stride read as `n` instead of `lda` fails 9 checks; CSR and CSC branches swapped fails 1 check (a transposition is invisible on symmetric matrices, which is why the nonsymmetric sparse test is the one that catches it). Finding: with a Krylov subspace of `2k+1` the nonsymmetric solver reported success with non-dominant eigenvalues (25 of 200 matrices, n=40, k=4); the default is now `min(n, max(32, 4k))`, measured for k = 2, 4, 8 and extrapolated above. Timing, one thread: symmetric sparse n=3000, 38738 nonzeros, k=5: 0.030 s against 2.28 s for the full dense spectrum; dense nonsymmetric n=800, k=5: 0.62 s against 0.39 s for the full `geev`, so the full routine is the faster one for dense nonsymmetric matrices. Not implemented: shift-and-invert; `smallest_magnitude` on the symmetric test case does not converge and returns `backend_failure`
- [x] QR factorization `QRFactorization<T>` (verified 2026-12-16 with the `3rdParty/` build of BLIS and LAPACKE 3.12.1, 306/306 and 34/34, clang 18 + libc++, `-Werror`) (`numina/backend/lapack.hpp`): `geqrf` + `ormqr` + `trtrs`, with `apply_qt`, `apply_q`, `q()`, `r()` and `least_squares` for m ≥ n and full column rank. Calling functions `qr_factorize(A)`, `least_squares(A, B)` (matrix or `std::span` right-hand side) and `least_squares_pivoted(A, B, rcond)` (xGELSY, any shape and rank, returns the rank). Rank test in `QRFactorization::least_squares` on |R_ii| against a threshold relative to the largest diagonal entry, reports `rank_deficient`. Verified 2026-12-16: 306/306 checks in `test_dense_ops` with the `3rdParty/` build (BLIS, LAPACK 3.12.1), clang 18 + libc++ 18, `-Werror`; the same suite with OpenBLAS and the system LAPACKE passes under ASan/UBSan. Mutations on Qᵀ/Q and on the reflectors in `q()` are caught. Code review done (2026-12-16): LAPACK flags checked (trtrs upper/non-unit, ormqr left side, orgqr m,k,k), workspace sizing, rank threshold and error paths read against the implementation; no defects found. Code review by an automated read, not a peer review
- [x] QR: workspace kept in the factorization and reused by `apply_qt`/`apply_q`: zero allocations after warm-up (asserted in `test_alloc`). Not a caller-provided workspace; the factorization owns it, and it is not thread-safe
- [x] Complex-input eigenproblems and complex Schur form: `general_eigen` and `general_eigenvalues` on `DenseMatrix<std::complex<T>>` (`zgeev`/`cgeev`, left and right vectors, the same orders as the real case), and `complex_schur` (`zgees`/`cgees`, unitary Z, upper triangular T, ordering by real part). Verified 2026-12-18 with clang 20 + libc++ 20, OpenBLAS and LAPACKE 3.12.0 in place of BLIS and LAPACK: 584/584 checks (74 new), clean under ASan and UBSan, and 7/7 CTest. Mutation check: an inverted complex Schur ordering fails 1 check, and eigenvectors left unpermuted by the ordering fail 6
- [x] Generalized eigenproblem `A x = λ B x` (`generalized_eigen`, real and complex, via `ggev`/`zggev`): alpha, beta, infinite eigenvalues flagged, left and right vectors. Infinite eigenvalues are beta = 0, which `general_eigen` cannot represent. No ordering option
- [x] SVD by `gesvd` as a second driver (`SvdDriver::qr_iteration`); `gesdd` stays the default
- [x] Schur ordering by an arbitrary predicate (`real_schur_ordered`, `complex_schur_ordered`), through `trsen`/`ztrsen`, whose selection array is filled by the caller instead of LAPACK's fixed sign criteria. A complex pair is selected by the predicate on its eigenvalue with positive imaginary part
- Verified 2026-12-18 with clang 20 + libc++ 20, OpenBLAS and LAPACKE 3.12.0 in place of BLIS and LAPACK: 700/700 checks (116 new), clean under ASan and UBSan, 7/7 CTest. Mutations caught: negated ordering predicate (5 checks), inverted alpha/beta (2 checks). Not isolated by the tests: a mutation that drops the selection of a complex pair's second member, because `trsen` reads only the first one. The high-level LAPACKE `dtrsen` crashes in this build, so the `_work` variant is used
- [ ] Dense eigen: the SVD driver check compares results, not the routine called. gdb confirmed that `gesvd` is invoked, but a silent fallback to `gesdd` would pass the tests. Non risolto 2026-12-19: nel codice non c'è un fallback (il ramo è `qr ? gesvd : gesdd`), e i due driver danno gli stessi valori singolari, quindi un test sui risultati non può distinguerli. Serve un'osservabilità del routine nel risultato, che è una modifica di API
- [x] QR: rank-revealing minimum-norm least squares with column pivoting (`least_squares_pivoted`, xGELSY). Default `rcond` is ε·max(m,n): plain ε misses an exact duplicate column (measured: rank 9 instead of 8)
- [x] QR: minimum-norm solution for m < n, through `least_squares_pivoted` (xGELSY). Full-rank m < n is checked against Aᵀ (A Aᵀ)⁻¹ b
- [x] QR: explicit thin Q via `q()` (`orgqr`), checked for orthonormal columns and for Q R = A
- [x] QR: dedicated `Error::rank_deficient` for rank deficiency; `singular_matrix` is now only for LU
- [x] Arithmetic operators on `DenseMatrix` (`dense_arith.hpp`): `+`, `-`, unary `-`, scalar `*` and `/`, matrix `*`, and the compound forms `+=`, `-=`, `*=`, `/=`. The matrix product calls BLIS `gemm` with `beta = 0` for float and double; the other operators are loops, because `axpy` and `scal` made no measurable difference against loops. Shape mismatches throw `std::invalid_argument`. Named functions `hadamard`, `approx_equal` and `block` (a view, no copy). Verified 2026-12-19 with clang 18 + libc++ 18, OpenBLAS in place of BLIS: 54/54 checks in `test_dense_arith`, clean under ASan and UBSan with `alloc_dealloc_mismatch` disabled (a libc++ shared-library false positive). Product timing, one thread, median: n = 128 about 21× faster than a loop, n = 512 40–60×. Not done: a zero-allocation path for the binary operators; they allocate their result by design
- [ ] Full `ILP64` support (today the flag changes `blas_int` to 64 bit, and `blas.hpp` rejects it with a `static_assert`)

## 2. Sparse storage

- [x] `CompressedMatrix<T, I, Major>` with aliases `SparseMatrixCSR` and `SparseMatrixCSC`
- [x] Three arrays aligned to 64 bytes, non-owning `CompressedView` (§4)
- [x] Assembly from triplets: sorting, summing of duplicates, one sequential pass (§4.2)
- [x] `from_compressed()`: builds a matrix from raw pointer, index and value arrays, copied and validated (used by the Harwell-Boeing reader)
- [x] Matrix Market reader and writer for `CompressedMatrix` (coordinate; real, integer, pattern; general, symmetric, skew-symmetric), `numina::io::matrix_market`. Verified 2026-12-19 with clang 20 + libc++ 20: `test_io` 76/76, ASan/UBSan clean; SciPy cross-check 60/60 exact
- [x] Matrix Market `array` reader and writer for `DenseMatrix` (`matrix_market_dense.hpp`). Verified 2026-12-19: `test_io_dense` 25/25, ASan/UBSan clean; SciPy cross-check 45/45 exact
- [x] Harwell-Boeing reader and writer for `CompressedMatrix` in CSC (RUA, RSA, RZA), with Fortran fixed-width descriptors. Verified 2026-12-19: `test_io` 76/76; SciPy-independent writer and reparse 25/25 exact. Real Harwell-Boeing files still to test (see below)
- [x] CSR↔CSC conversion in linear time, strictly increasing minor indices (§4.3, §4.5)
- [x] `update_values()` without reallocation (§4.1)
- [x] `validate()` checks monotonic pointers, ranges and ordering
- [x] Explicit separation **topology / values** (`TopologyHandle`, §4.1): `Topology<I,M>` holds the pointer and index arrays, is immutable after construction and is shared through `std::shared_ptr<const Topology>`. Each matrix owns only its values. `from_topology()` builds a matrix on an existing pattern without copying it, `shares_topology_with()` tests sharing, `clone()` shares the pattern and copies the values. Verified 2026-12-16 (84/84 sparse checks, Clang 20 + libc++ 20, ASan/UBSan clean). Not yet used by the UMFPACK binding (see the backends section)
- [x] Buffer reuse in CSR↔CSC conversion (§4.5): `convert_into(out)` reuses the pattern arrays and the values of `out` when it is their only owner, and never modifies a pattern that is shared. The counting sort no longer needs the scratch `next` array. `convert()` is now a wrapper around it. Verified 2026-12-16: 109/109 sparse checks, a round trip CSR→CSC→CSR, zero allocations after warm-up (asserted in `test_alloc`), clean under ASan and UBSan
- [x] COO staging in arena (§4.2): `from_triplets` uses the arena and deduplicates in place, without the second buffer. The wrapper without an arena creates a service arena. Allocation count measured: 4 per call with an explicit arena, since the shared `Topology` object is one more allocation (see section 6)
- [x] Row/column reordering (§4.3). Done in `numina/ordering.hpp`, verified 2026-12-16 with 82/82 checks (Clang 20 + libc++ 20, ASan/UBSan clean, GCC 13, CTest 5/5): reverse Cuthill-McKee (`reverse_cuthill_mckee`, with a pseudo-peripheral start, components handled one by one); AMD on the quotient graph (`approximate_minimum_degree_order`: supervariables, mass elimination, element absorption; no aggressive absorption and no dense-row handling); an exact minimum degree on the elimination graph (`minimum_degree_order`); the fill counter `elimination_fill`; and the symmetric permutation `permute_symmetric`. AMD fill on a 20×20 grid: 3293 against 3329 for exact minimum degree. Column ordering (`colamd_order`) is COLAMD-style: minimum degree on the bipartite column-row graph, with each row an initial element of the quotient graph, so AᵀA is never formed; rows denser than max(16, 10·√cols) are left out. Measured column fill against the natural order: grid 12×12 2096 against 3056; random rectangular matrices 2–3 times lower. Column fill is measured by `column_fill` (symbolic fill of AᵀA in column order, the bound for LU with partial pivoting). Fuzzing: 400 random graphs, 300 false-twin graphs and 400 random rectangular matrices under ASan/UBSan, all permutations valid, never worse than the natural order. Worst measured ratio of AMD to exact minimum degree: 123%, on false-twin graphs. Not included: the aggressive absorption, the dense-column handling and the data layout of SuiteSparse COLAMD, so the order is COLAMD-style rather than identical to COLAMD's. Note: UMFPACK and CHOLMOD already reorder internally, so this is only needed for explicit control
- [x] `from_triplets` returns `Error::allocation_failed` instead of letting `std::bad_alloc` escape when the pointer array cannot be allocated. Regression test in a child process with `RLIMIT_AS` capped (skipped under sanitizers and off POSIX); checked by mutation (the test fails with the catch removed). The pointer array costs O(rows) for CSR and O(cols) for CSC, a property of the format, now documented
- [x] Scalar operators on `CompressedMatrix` (`sparse_arith.hpp`): `A * s`, `s * A`, `A *= s`. `scale_values` multiplies the stored values in place, so the sparsity pattern stays shared (`shares_topology_with`) and nothing is allocated. Verified 2026-12-19: 15/15 checks in `test_sparse_arith`, clean under ASan and UBSan. Sums of sparse matrices and sparse products change the pattern and are not implemented
- [x] Element-wise comparisons on `DenseMatrix` (`compare.hpp`) and `CompressedMatrix` (`sparse_compare.hpp`): named functions `compare_three_way` (sign, -1/0/1), `less`, `less_equal`, `greater`, `greater_equal`, `equal` (0/1 masks). No overloaded operators, because `operator<` must return `bool`. Shape mismatch gives `dimension_mismatch`; a NaN gives `unordered_values`. Sparse results keep sparsity when the relation is zero on two zeros; `less_equal`, `greater_equal`, `equal` store all positions, O(rows × cols). Verified 2026-12-19 with clang 20 + libc++ 20: 34/34 dense, 131/131 sparse in CSR and CSC, clean under ASan and UBSan; full default CTest 23/23
- [x] Selection by predicate on `DenseMatrix` and `CompressedMatrix` (`where.hpp`): `find` returns the sorted column-major indices, `where` a 0/1 mask of the same shape. Predicate is any callable `bool(T)`. Verified 2026-12-21 with clang 20 + libc++ 20, `-Werror`: `test_where` 606/606, ASan/UBSan clean, full CTest 30/30. Sparse cost is O(nnz) when the predicate is false on zero, O(rows × cols) when it is true on zero
- [x] `find` and `where` with a text expression in `x` (`where_expr.hpp`, ExprTk through `Numina::exprtk`, option `NUMINA_EXPRTK`). Only `x` is bound: `i` and `j` do not compile, so sparse zero handling stays position-independent. Verified 2026-12-22 with clang 20 + libc++ 20, `-Werror`: `test_where_expr` 1106/1106, ASan/UBSan clean, CTest 32/32 with ExprTk on
- [ ] Measure the O(nnz) cost of sparse `where` and `find`, and the memory of `find` when the predicate is true on zero (it allocates two `rows × cols` byte arrays)
- [ ] Basic sparse operations (SpMV, SpMM) on `CompressedMatrix`, today only through Ginkgo

## 3. Arena and temporaries

- [x] Linear checkpoint arena aligned to 64 bytes (§5): `numina/arena.hpp`, 153/153 checks, ASan/UBSan clean on arena and sparse
- [x] Zero-cost reset and view lifetime constraint (§5): `rollback()` and `reset()` restore the offset at no cost. Views taken after a checkpoint must not be used after rollback; this is documented, not enforced by the type
- [x] Arena used in staging
- [ ] Arena used in CSR↔CSC conversion (the result is still allocated in a `std::vector`)

## 4. Backends (`modules/linalg/`)

- [x] Algebra densa senza dipendenze (`modules/linalg/include/numina/linalg/small_dense.hpp`): `cholesky`, `spd_inverse`, `jacobi_eigen` (Jacobi ciclico), `whiten_scores`. Test identitari in `test_small_dense` 16/16 con g++ 13 e clang 18 (PR #6). Usata da Opti++ per `Sdi`. Limite: Jacobi costa O(d³) per sweep, misurato 0.30 s a n = 200 e non misurato oltre
- [ ] `small_dense`: test non ancora nel build CMake del progetto con la toolchain di riferimento (clang 20 + libc++ 20). Verificare il costo di `jacobi_eigen` per d ≥ 500, o sostituirlo con tridiagonalizzazione + QR implicita per matrici grandi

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
- [x] Generic entry point `factorize_sparse()` (`numina/backend/sparse_direct.hpp`): O(nnz) structural analysis (square, pattern and value symmetry, positive diagonal); automatic routing to CHOLMOD (symmetric with positive diagonal) with fallback to UMFPACK on `backend_failure`, or forced method. Returns a common handle with `solve(b, x)` writing into the caller's buffer, `refactor()` (UMFPACK only; CHOLMOD returns `unsupported_operation`) and `report()` (backend used, fallback flag). Forcing CHOLMOD on a non-symmetric matrix is refused with `invalid_structure`. Verified 33/33 with GCC 13 and Clang 18 + libc++ 18, `-Werror`, with SuiteSparse 7.6.1. Re-run 2026-12-16 with Clang 20 + libc++ 20 and SuiteSparse 7.6.1 (Ubuntu 24.04 packages): 33/33, and clean under ASan and UBSan with leak detection. Not yet run in CI
- [ ] Generic entry point: its solve still allocates the output inside the specific backend; remove once the specific solvers write into a caller buffer
- [ ] Zero-copy verified for CHOLMOD and UMFPACK. Today the guarantee holds by construction: pointers are not checked as they are for Ginkgo
- [ ] Reduce the value copy in UMFPACK (today `nnz` extra doubles for iterative refinement)
- [ ] UMFPACK: keep a `TopologyHandle` instead of copying `ptr_` and `idx_` in `UmfpackLU`, and compare handles in `same_pattern()` (pointer comparison, with the content comparison as fallback for matrices built separately). Needs the SuiteSparse headers to compile; not done in this step because they are not available in the verification environment
- [ ] Silence or intercept the CHOLMOD warning for non-positive-definite matrices (today it goes to stderr)
- [ ] `int64` support (`cholmod_l_*`, `umfpack_dl_*`) for problems with `nnz` above `2³¹`
- [ ] Register the generic sparse direct tests in CI (`NUMINA_BUILD_SPARSE_DIRECT_TESTS`, needs SuiteSparse in the job)
- [ ] Adapter for `SPQR` (orthogonal, least squares) and `KLU` (circuits), if needed

### Determinant (`numina/backend/determinant.hpp`, `numina/determinant.hpp`)
- [x] `det()` for `DenseMatrix<double>` (LAPACKE LU, `LUFactorization::determinant()`) and for `DirectMatrix` (UMFPACK, `UmfpackLU::determinant()`), one name, backend reported in `Determinant::backend`. Singular gives 0. Verified 2026-12-22 with clang 18 + libc++ 18: `numina_determinant` 35/35; agreement of the two backends on random matrices
- [x] Value as mantissa × 10^exp10 so that the product of pivots does not overflow
- [x] Measured crossover on random matrices: sparse faster at 0.5% density, dense faster at 5%, for n = 200 to 2000 (numbers in the README, verified status)
- [ ] Choose dense or sparse automatically once the crossover is measured on the matrices the library is used for. Random matrices are not enough: structured matrices change the fill-in
- [x] CHOLMOD path `det_spd()` for SPD matrices (prod of squared L_jj on a simplicial copy of the factor); tested against the dense LU
- [x] Verify `numina_determinant` with clang 20 + libc++ 20 and ASan/UBSan (clean, 2026-12-22)ironment
- [x] CI job `determinant-backends` (`NUMINA_BUILD_DETERMINANT_TESTS`, LAPACKE, BLIS, SuiteSparse). Not run on GitHub yet; the same configuration was reproduced locally with clang 20
- [ ] Nearly singular matrices: a tolerance on the pivots, decided together with the users of `det`

### Integration tests
- [x] Cross-backend: Ginkgo computes `b = A·x`, CHOLMOD and UMFPACK recover `x`
- [~] Tests with real matrices: the I/O is cross-checked against SciPy on generated matrices. Still missing: real Harwell-Boeing files from the SuiteSparse collection (the host was unreachable from the verification environment) and the convention for the symmetric triangle checked against one of them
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
- [x] Count allocations in numerical loops (target: zero after warm-up, §2). `tests/test_alloc.cpp` replaces the global `operator new`/`operator delete` and asserts zero allocations after warm-up for: resize within capacity, views, moves, arena checkpoints, `update_values`, `view`/`validate`, and with BLAS/LAPACKE `gemm`, `gemv`, `axpy`, LU and Cholesky solves. Reported, not asserted: clone, trim_to, factorize, `symmetric_eigen`, `from_triplets` (4 per call), `convert` (4). Asserted: `convert_into` into a reused destination, zero. Re-run 2026-12-16: 22 checks (storage and arena) and 36 checks (with BLAS and LAPACKE, OpenBLAS in place of BLIS), 0 failures; the test also fails on a planted allocation. Not covered: Ginkgo and SuiteSparse backends (their libraries are not available in the verification environment)
- [ ] Measure the CSR↔CSC conversion cost normalized by `nnz`
- [ ] Check whether LAPACKE high-level routines call `malloc` internally: the `operator new` counter in `test_alloc.cpp` does not see it. The QR draft uses the `_work` variants, so it should not, but this is unverified
- [x] QR (`factorize`, `apply_qt`, `apply_q`, `q`, `least_squares_pivoted`) in the allocation report of `test_alloc.cpp`: apply is asserted at zero after warm-up, the rest is reported

## 7. Code quality

- [x] Tests for storage, sparse, arena, ordering, generic sparse direct and dense operations: 70 + 112 + 153 + 82 + 33 + 510 checks, re-run 2026-12-16 with Clang 20 + libc++ 20 (dense operations with OpenBLAS and the system LAPACKE in place of BLIS, the `3rdParty/` build run earlier). Backend integration tests (47 checks) are from an earlier run
- [x] Tests with ASan and UBSan, including leak detection
- [x] `-Wall -Wextra -Wpedantic -Werror` on the storage and sparse tests
- [x] `-Werror` also on the backend tests: built and passed with clang 18 + libc++ 18, Ginkgo 57101be, system SuiteSparse. It surfaced the deprecated `apply` call in Ginkgo, fixed with `apply_vector`
- [ ] Static analysis (clang-tidy) with the project configuration
- [~] Robustness tests on malformed input (negative indices, huge nnz) beyond those already present. Done for `from_triplets` (allocation failure, see section 2). Still open for the other constructors and for huge nnz in the backends
- [x] QR tests in `test_dense_ops.cpp`: residual of Qᵀ A = [R; 0], round trip Q (Qᵀ B) = B, norm preservation, consistent system recovered, least squares optimality (Aᵀ r = 0), rank deficiency with the rank reported, minimum-norm null-space check, wide matrix (m < n) against Aᵀ (A Aᵀ)⁻¹ b, explicit Q orthonormal and Q R = A, zero matrix, wrong shapes. `float` and `double`. Also run in the `3rdParty/` build on 2026-12-16

## 8. Known limitations

Taken from the README, to be fixed or documented:

- [ ] Only `int32` indices in the CHOLMOD and UMFPACK backends
- [ ] Value copy in UMFPACK for iterative refinement
- [ ] CHOLMOD warning on stderr
- [ ] Ginkgo only with the reference executor in the current build
- [ ] Dense operations only `float` and `double`, only LP64 (`ILP64` is rejected at compile time)
- [ ] Performance not measured reliably
- [ ] `UmfpackLU` reports a singular matrix (structural or numerical) as `singular_matrix`, where it was `backend_failure`. `test_backends.cpp` is updated; it needs Ginkgo and was not built here. Check the ODE sparse driver, which factorizes the Newton matrix, for the same case
- [ ] `from_triplets` pointer memory is O(rows) for CSR (O(cols) for CSC): one nonzero in a 2^28-row matrix allocates about 1 GB. Documented, not reduced

## Proposed work order

1. ~~Iterative Ginkgo solver (GMRES/BiCGSTAB + Jacobi) as the third comparison.~~ Done.
2. Arena and COO staging (§4.2, §5): removes allocations in loops. Staging and arena are done; the remaining item is using the arena in CSR↔CSC conversion.
3. Allocation counting (§6). Done, see section 6.
4. Reliable benchmarks on a dedicated host (§6): without them, performance remains unproven.
5. Verified packaging (`cmake --install`, `find_package` from an external project) and CI run on GitHub Actions.
6. ~~LAPACK and BLIS wrappers for dense operations, now that linking is correct.~~ Done (see section 1), with the verification limits stated there.
7. Reduction of the UMFPACK copy and `int64` support.
