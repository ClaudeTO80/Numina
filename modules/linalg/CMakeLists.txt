cmake_minimum_required(VERSION 3.25)

# Linear algebra backends of Numina, split by family. Each family is its own
# sub-module with its own external dependencies, so a build needs only the
# libraries of the families it enables. All of them depend on the numina storage.

option(NUMINA_LINALG_BLAS          "Build the BLAS (BLIS) family" ON)
option(NUMINA_LINALG_LAPACK        "Build the LAPACK (LAPACKE) family" ON)
option(NUMINA_LINALG_SPARSE_DIRECT "Build the sparse direct family (CHOLMOD, UMFPACK)" ON)
option(NUMINA_LINALG_ITERATIVE     "Build the iterative family (Ginkgo)" OFF)
option(NUMINA_LINALG_SPECTRA       "Build the partial eigenproblem family (Spectra, needs Eigen)" OFF)

if(NUMINA_LINALG_BLAS)
    add_subdirectory(blas)
endif()
if(NUMINA_LINALG_LAPACK)
    add_subdirectory(lapack)
endif()
if(NUMINA_LINALG_SPARSE_DIRECT)
    add_subdirectory(sparse-direct)
endif()
if(NUMINA_LINALG_ITERATIVE)
    add_subdirectory(iterative)
endif()
if(NUMINA_LINALG_SPECTRA)
    add_subdirectory(spectra)
endif()
