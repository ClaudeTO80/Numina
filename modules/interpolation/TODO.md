# TODO — Approxima 0.12.0

Interventi emersi dall'analisi del pacchetto 0.10.0. Ordinati per priorità.

Legenda: **[alta]** risultati errati senza segnalazione · **[media]** comportamento incoerente o rischio numerico · **[bassa]** qualità, documentazione, pulizia.

## 1. Correttezza

- [x] **[alta] Ordinate intere producono risultati troncati.** `LinearInterpolator`, `PchipInterpolator` e `AkimaInterpolator` convertono il risultato con `static_cast<Y>` o con assegnazione implicita. Con `Y=int`, `evaluate(0.5)` su y = x restituisce 0 invece di 0.5.
  - Corretto in 0.11.0: `SupportedOrdinate` impone tipi in virgola mobile per gli aritmetici; `Pchip` e `Akima` richiedono `std::floating_point`. Test in `approxima_regression_tests`.
  - Decidere: vietare tipi non in virgola mobile con `static_assert`, oppure restituire `double`.
  - Aggiungere test con `Y=int`.
- [x] **[media] `LinearInterpolator::derivative` incoerente con `clamp`.** Fuori dominio restituisce la pendenza del segmento terminale (3 nell'esempio y = x² su {0,1,2}), mentre `evaluate` è costante. `CubicSpline`, `NewtonInterpolator`, `PchipInterpolator` e `AkimaInterpolator` restituiscono 0.
  - Corretto in 0.11.0: la derivata sotto `clamp` fuori dominio è 0. Test in `approxima_regression_tests`.
  - Allineare Linear al comportamento degli altri.
  - Definire un contratto unico per derivate e integrali sotto ogni policy, e testarlo per tutti i metodi.
- [x] **[media] `BarycentricLagrange` ignora `Extrapolation::linear`.** Restituisce l'estrapolazione polinomiale (25 per y = x² a x = 5), mentre `NewtonInterpolator` restituisce la tangente terminale (21).
  - Corretto in 0.11.0: `Extrapolation::linear` ora usa la tangente del polinomio agli estremi, uguale a Newton (21 per y = x² a x = 5). Test di confronto con Newton.
  - Implementare la policy, oppure rifiutarla con `unsupported_operation`.
  - Documentare il comportamento per ogni metodo in una tabella.
- [x] **[media] Lagrange restituisce valori errati senza avviso.** Su nodi equispaziati (Runge, 1/(1+25x²) su [-1,1], x = 0.37, vero 0.226116):
  - Corretto in 0.11.0: guardia sulla stima dell'errore di arrotondamento (soglia 1e-6 relativa): valori sbagliati diventano `numerical_instability`. Limite: la stima copre solo l'arrotondamento, non l'errore di approssimazione.
  - n = 300: errore ~1e-9.
  - n = 500: restituisce 0.2135.
  - n = 700: restituisce 1.054, senza errori.
  - n = 900: errore per denominatore singolare.
  - Aggiungere una stima del condizionamento, o un limite sul numero di nodi, che produca `numerical_instability` quando i risultati non sono affidabili.
- [x] **[bassa] Soglie assolute nei sistemi dello spline.** Il controllo `<= 1e-14` su pivot e diagonali non è invariante di scala. Un problema ben posto con passo 1e-15 viene rifiutato come singolare; con passo 1e-13 passa.
  - Usare una soglia relativa alla scala della matrice.
  - Aggiungere un test a scala piccola e a scala grande.
- [x] **[bassa] Finitezza non controllata.** Nel ramo di estrapolazione di `AkimaInterpolator::evaluate` il risultato non viene verificato con `finite_value` (il ramo interno sì). `PchipInterpolator::evaluate` lo verifica in entrambi. `MultilinearInterpolator::evaluate` non lo fa in nessun caso.

## 2. Test

- [x] **Sostituire le soglie larghe con baseline.** Baseline in `test_accuracy.cpp`, tolleranza 10%; verificato che un errore 2x fallisce. I test di accuratezza usano soglie come spline < 2e-3 e Akima < 2e-2. Registrare errori di riferimento per ogni metodo e confrontarli con una tolleranza stretta, così che le regressioni piccole siano rilevate.
- [x] **Coprire i casi emersi dall'analisi:**
  - ordinate intere (punto 1);
  - derivata di Linear con `clamp` fuori dominio;
  - estrapolazione lineare di Lagrange;
  - scale piccole e grandi per lo spline;
  - Lagrange oltre 300 nodi, con risultato atteso e assenza di risultati silenziosamente errati.
- [x] **Test di accuratezza per il multilineare.** Oggi c'è un solo test di layout. Aggiungere un confronto con una funzione nota su griglia non uniforme, e la verifica dell'estrapolazione lineare.
- [x] **Stampare le metriche in modo strutturato.** I test di accuratezza stampano errori massimi e RMS ma non li confrontano con nulla. Valutare un formato leggibile da script (CSV o JSON) per tracciare l'andamento tra versioni.
- [ ] **Verificare MSVC.** Il job MSVC è in CI (Visual Studio 2022 17.6 o successivo), ma non è stato eseguito localmente. Verificare che il job passi davvero.
- [x] **Allineare le versioni dichiarate.** Il README dichiara solo le versioni effettivamente testate: GCC 13.3, Clang 18.1 con libc++ 18.

## 3. API e design

- [x] **[bassa] `Result::value()` lancia eccezioni.** Corretto in 0.12.0: `Result` è `std::expected<T, Error>`, e `value()` su errore lancia `std::bad_expected_access<Error>`, che conserva l'`Error`.
- [x] **[bassa] Decidere lo standard e il tipo di errore.** Corretto in 0.12.0: C++23 con `std::expected`. Il tipo `Result` personalizzato è sostituito da un alias. Breaking change, documentato nel CHANGELOG.
- [ ] **[bassa] Incoerenza dei tipi di ritorno.** `PchipInterpolator::derivative` e `integral` restituiscono `Result<double>`, mentre `evaluate` restituisce `Result<Y>`. Allinearli, oppure documentare la differenza.
- [x] **[bassa] Opzioni CMake inattive.** Corretto in 0.12.0: l'opzione Eigen è rimossa. `APPROXIMA_ENABLE_OPENMP` (default ON) è usata davvero dal kernel dei pesi e da `evaluate_all`. Le vecchie `NUMINTERP_*` sono mappate con avviso di deprecazione.
- [x] **[bassa] PCHIP: pendenza interna poco leggibile.** La formula usa una `min_slope` che si cancella algebricamente; il risultato è la media armonica pesata. È corretta, ma va riscritta in forma diretta con un commento che dica cosa calcola.

## 4. Packaging

- [x] **[media] Compatibilità delle versioni 0.x.** `write_basic_package_version_file(... COMPATIBILITY SameMajorVersion)` con major 0 accetta qualsiasi 0.x. Cambi incompatibili tra minor non vengono rilevati. Usare `SameMinorVersion` finché la versione è 0.x.
- [x] **[bassa] Compatibilità legacy `NumInterp`.** Corretto in 0.12.0: deprecati nel README, nel CHANGELOG, nel CMake (`message(DEPRECATION)`) e nei header (`#pragma message`). Rimozione prevista nella prossima serie major; la data non è ancora fissata.
- [x] **[bassa] Namespace.** Corretto in 0.12.0: il namespace è `approxima`; `numinterp` è un alias deprecato.

## 5. Repository e documentazione

- [x] **[bassa] Eliminare `consumer_old/`.** È identica a `consumer/` a parte i nomi di progetto e target.
- [x] **[bassa] Correggere il README.** Il frammento d'esempio usa `'\\n'`, che produce un warning multicarattere e non va a capo. Va corretto in `'\n'`.
- [x] **[bassa] Documentare la convenzione del layout di `GridND`.** Il primo asse è il più lento (row-major). Il README non lo dice esplicitamente.
- [ ] **[bassa] Documentare i punti di aggiornamento.** Il CHANGELOG e il README si ripetono. Tenere un solo riferimento per ogni cambiamento di comportamento.

## Ordine di esecuzione suggerito

1. Test di regressione per i punti 1 (ordinate intere, derivata clamp, Lagrange `linear`, Runge), scritti prima delle correzioni in modo che falliscano.
2. Correzioni di correttezza (sezione 1).
3. Baseline di accuratezza e soglie strette (sezione 2).
4. Packaging e pulizia (sezioni 4 e 5).
5. Decisioni di API (sezione 3), da prendere con il team prima di implementarle.

## 6. Approssimazione (0.12.0, Unreleased)

- [x] **Minimi quadrati polinomiali.** `LeastSquaresPolynomial`: base di Chebyshev, QR di Householder.
- [x] **Approssimazione ortogonale.** `OrthogonalPolynomialApproximation`: base discreta (Stieltjes), pesi campione. Uguale ai minimi quadrati a 2e-15.
- [x] **Minimax polinomiale discreto.** `MinimaxPolynomial`: algoritmo di Remez. Riproduce il valore chiuso 1/8 per x⁴ di grado 3.
- [x] **Approssimazione razionale.** `RationalApproximation`: linearizzazione e reweighting di Lawson. Su exp(2x), (3,3) dà 2.0e-5.
- [ ] **[media] Razionale: ottimalità non garantita.** Il reweighting di Lawson sul problema linearizzato non garantisce il minimax razionale. Confrontare con un riferimento razionale di Remez.
- [ ] **[bassa] Razionale: caso degenere.** Dati esattamente razionali di grado inferiore danno `singular_system` (nucleo del sistema linearizzato). Valutare una soluzione a norma minima con SVD o QR con pivoting.
- [ ] **[bassa] Minimax discreto.** Minimizza sui campioni, non sull'intervallo continuo. Aggiungere un'opzione con funzione continua campionata su un grigliato di Chebyshev.
- [ ] **[bassa] Approssimazione: estrapolazione lineare.** Non implementata in nessuno dei quattro metodi (`unsupported_operation`).

## Verifiche non eseguite (0.12.0)

- [ ] **Windows: esecuzione dei test.** La cross-compilazione MinGW compila e collega, ma Wine non si avvia in questo ambiente (anche un programma Hello World termina con `free(): invalid pointer`). Eseguire `ctest` su un Windows reale o su un runner con Wine funzionante.
- [ ] **MSVC e macOS.** Non compilati in locale. Verificati solo dai job CI del repository standalone (`.github/workflows/ci.yml`), non inclusi in Numina. OpenMP su MSVC è limitato a OpenMP 2.0 (indice con segno, un solo `parallel for`, niente `collapse` né `omp simd`); il codice rispetta questo vincolo ma non è stato compilato con MSVC.
- [ ] **Clang con libstdc++.** Clang 18 con libstdc++ 13 non fornisce `<expected>`: la configurazione si ferma con un messaggio. Richiede libc++ o una libstdc++ più recente.
- [ ] **Stima dell'errore di approssimazione.** La guardia di Lagrange copre solo l'arrotondamento. Una stima dell'errore di troncamento del polinomio resta aperta.
- [ ] **Workflow CI su GitHub.** `ci.yml` è valido come YAML e le configurazioni gcc, clang e MinGW sono state eseguite localmente, ma non ancora da GitHub Actions. Controllare la tab Actions dopo il push.

## Stato dopo 0.12.0

- Aperti: verifica su MSVC e macOS reali, esecuzione dei test Windows, stima dell'errore di troncamento di Lagrange, ottimalità del razionale, esecuzione del workflow su GitHub Actions.
- Metriche: `approxima_accuracy_tests <file.csv>` scrive la tabella in CSV. CTest non passa il file, quindi va lanciato a mano.
