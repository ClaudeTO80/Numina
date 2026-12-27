/*
 @licstart  The following is the entire license notice for the JavaScript code in this file.

 The MIT License (MIT)

 Copyright (C) 1997-2020 by Dimitri van Heesch

 Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 and associated documentation files (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all copies or
 substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
 BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

 @licend  The above is the entire license notice for the JavaScript code in this file
*/
var NAVTREE =
[
  [ "Numina", "index.html", [
    [ "Namespaces", "index.html#autotoc_md0", null ],
    [ "Modules", "index.html#autotoc_md1", null ],
    [ "Application", "index.html#autotoc_md2", [
      [ "What the library provides", "index.html#autotoc_md3", null ],
      [ "Storage formulas", "index.html#autotoc_md4", [
        [ "Dense padded leading dimension", "index.html#autotoc_md5", null ],
        [ "Compressed sparse row", "index.html#autotoc_md6", null ],
        [ "Assembly from triplets", "index.html#autotoc_md7", null ],
        [ "Conversion between CSR and CSC", "index.html#autotoc_md8", null ]
      ] ],
      [ "Reordering", "index.html#autotoc_md9", null ],
      [ "Error model", "index.html#autotoc_md10", null ]
    ] ],
    [ "Technical", "index.html#autotoc_md11", [
      [ "Zero-copy rule", "index.html#autotoc_md12", null ],
      [ "Topology sharing", "index.html#autotoc_md13", null ],
      [ "Build and test", "index.html#autotoc_md14", null ],
      [ "Documentation conventions", "index.html#autotoc_md15", null ]
    ] ],
    [ "Storage: Dense and Sparse Matrices", "matrix_module.html", [
      [ "Dense matrices", "matrix_module.html#autotoc_md16", null ],
      [ "Sparse matrices", "matrix_module.html#autotoc_md17", null ],
      [ "Temporaries", "matrix_module.html#autotoc_md18", null ],
      [ "Orderings", "matrix_module.html#autotoc_md19", null ],
      [ "Arithmetic and comparisons", "matrix_module.html#autotoc_md20", null ],
      [ "Input and output", "matrix_module.html#autotoc_md21", null ],
      [ "Source files and tests", "matrix_module.html#autotoc_md22", null ]
    ] ],
    [ "Linear Algebra Backends", "linalg_module.html", [
      [ "Build options", "linalg_module.html#autotoc_md23", null ],
      [ "Source files and tests", "linalg_module.html#autotoc_md24", null ]
    ] ],
    [ "Approxima: Interpolation and Approximation", "approxima_module.html", [
      [ "Problem and notation", "approxima_module.html#autotoc_md25", null ],
      [ "Methods", "approxima_module.html#autotoc_md26", null ],
      [ "Out-of-domain policy", "approxima_module.html#autotoc_md27", null ],
      [ "Validated input and errors", "approxima_module.html#autotoc_md28", null ],
      [ "Example", "approxima_module.html#autotoc_md29", null ]
    ] ],
    [ "Spectrum++ Module (FFT and Filters)", "spectrum_module.html", [
      [ "Where to start", "spectrum_module.html#autotoc_md30", null ],
      [ "What the library computes", "spectrum_module.html#autotoc_md31", null ],
      [ "How a filter works", "spectrum_module.html#autotoc_md32", null ],
      [ "Building and testing", "spectrum_module.html#autotoc_md33", null ],
      [ "Repository layout", "spectrum_module.html#autotoc_md34", null ],
      [ "External references", "spectrum_module.html#autotoc_md35", null ],
      [ "Algorithms and Their Cost", "algorithms.html", [
        [ "1. The definition", "algorithms.html#autotoc_md64", null ],
        [ "2. Algorithm selection", "algorithms.html#autotoc_md65", null ],
        [ "3. Cooley-Tukey (Radix2, Radix4, MixedRadix)", "algorithms.html#autotoc_md66", null ],
        [ "4. Rader's algorithm (prime length)", "algorithms.html#autotoc_md67", null ],
        [ "5. Bluestein (chirp-z)", "algorithms.html#autotoc_md68", null ],
        [ "6. Real input", "algorithms.html#autotoc_md69", null ],
        [ "7. Normalization and round trip", "algorithms.html#autotoc_md70", null ],
        [ "8. Filtering in the frequency domain", "algorithms.html#autotoc_md71", null ],
        [ "9. The seam (edge modes)", "algorithms.html#autotoc_md72", null ],
        [ "10. Images (FilterPlan2D)", "algorithms.html#autotoc_md73", null ],
        [ "11. Costs and reuse", "algorithms.html#autotoc_md74", null ]
      ] ]
    ] ],
    [ "ODE integrators: Numerical Solvers", "ode_module.html", [
      [ "Explicit error control", "ode_module.html#autotoc_md36", null ],
      [ "Stiff integration: SDIRK", "ode_module.html#autotoc_md37", null ],
      [ "Stiff integration: Radau IIA", "ode_module.html#autotoc_md38", null ],
      [ "Dense output and event location", "ode_module.html#autotoc_md39", null ],
      [ "Sparse Jacobian", "ode_module.html#autotoc_md40", null ],
      [ "Text right-hand sides", "ode_module.html#autotoc_md41", null ],
      [ "Limits", "ode_module.html#autotoc_md42", null ],
      [ "References", "ode_module.html#autotoc_md43", null ]
    ] ],
    [ "1D quadrature: Numerical Integration", "quadrature_module.html", [
      [ "Native adaptive driver", "quadrature_module.html#autotoc_md44", null ],
      [ "Fixed-node rules", "quadrature_module.html#autotoc_md45", null ],
      [ "Endpoint singularities: tanh-sinh", "quadrature_module.html#autotoc_md46", null ],
      [ "Infinite intervals", "quadrature_module.html#autotoc_md47", null ],
      [ "Backends and accuracy", "quadrature_module.html#autotoc_md48", null ],
      [ "Limits", "quadrature_module.html#autotoc_md49", null ]
    ] ],
    [ "Statistics: Descriptive Statistics and Regression", "statistics_module.html", [
      [ "Descriptive statistics (<tt>descriptive.hpp</tt>)", "statistics_module.html#autotoc_md50", null ],
      [ "Covariance and correlation (<tt>correlation.hpp</tt>)", "statistics_module.html#autotoc_md51", null ],
      [ "Linear regression (<tt>regression.hpp</tt>)", "statistics_module.html#autotoc_md52", null ],
      [ "Normal distribution (<tt>distribution.hpp</tt>)", "statistics_module.html#autotoc_md53", null ],
      [ "Errors", "statistics_module.html#autotoc_md54", null ]
    ] ],
    [ "Special functions", "special_module.html", [
      [ "Gamma family", "special_module.html#autotoc_md55", null ],
      [ "Integrals", "special_module.html#autotoc_md56", null ],
      [ "Zeta and polylogarithm", "special_module.html#autotoc_md57", null ],
      [ "Hypergeometric series", "special_module.html#autotoc_md58", null ],
      [ "Orthogonal polynomials", "special_module.html#autotoc_md59", null ],
      [ "Elliptic integrals", "special_module.html#autotoc_md60", null ],
      [ "Airy and Bessel functions", "special_module.html#autotoc_md61", null ],
      [ "Accuracy", "special_module.html#autotoc_md62", null ],
      [ "Not implemented yet", "special_module.html#autotoc_md63", null ]
    ] ],
    [ "Concepts", "concepts.html", "concepts" ],
    [ "Classes", "annotated.html", [
      [ "Class List", "annotated.html", "annotated_dup" ],
      [ "Class Index", "classes.html", null ],
      [ "Class Hierarchy", "hierarchy.html", "hierarchy" ],
      [ "Class Members", "functions.html", [
        [ "All", "functions.html", "functions_dup" ],
        [ "Functions", "functions_func.html", "functions_func" ],
        [ "Variables", "functions_vars.html", null ],
        [ "Typedefs", "functions_type.html", null ],
        [ "Related Symbols", "functions_rela.html", null ]
      ] ]
    ] ],
    [ "Files", "files.html", [
      [ "File List", "files.html", "files_dup" ],
      [ "File Members", "globals.html", [
        [ "All", "globals.html", null ],
        [ "Functions", "globals_func.html", null ],
        [ "Variables", "globals_vars.html", null ],
        [ "Typedefs", "globals_type.html", null ],
        [ "Macros", "globals_defs.html", null ]
      ] ]
    ] ]
  ] ]
];

var NAVTREEINDEX =
[
"adaptive_8hpp.html",
"classnumina_1_1linalg_1_1QRFactorization.html#a692971c7bf6f29d4fcf1213cc1bbcad2",
"classnumina_1_1spectrum_1_1Workspace.html#a636b8b8a9ec898cb00ad03d89e199730",
"functions_g.html",
"numinterp_8hpp.html",
"structnumina_1_1approxima_1_1MinimaxControl.html#a3b2f9550245fd8dc6c83ffa6613166db",
"tableau_8hpp.html#af34a27cb78059c104039e94bc06d0489",
"trig__integrals_8hpp.html#a27148aae4b9779c19d717243e5f6076f"
];

var SYNCONMSG = 'click to disable panel synchronisation';
var SYNCOFFMSG = 'click to enable panel synchronisation';