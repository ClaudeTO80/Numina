cmake_minimum_required(VERSION 3.25)
project(NuminaLinAlg VERSION 0.1.0 LANGUAGES CXX)

# LinAlg module of Numina: the solver backends that sit on top of the storage types.
# LAPACKE dense factorizations, SuiteSparse CHOLMOD and UMFPACK, Ginkgo, and the
# Spectra partial eigensolvers. Headers live in include/numina/backend/, so the
# include paths numina/backend/... do not change.
#
# The BLAS wrappers (backend/blas.hpp) stay in the storage module: DenseMatrix
# arithmetic calls them, and storage must not depend on this module.
#
# Every backend is optional and off by default, so the default configure needs
# no third-party library. The options and their cache variables keep the names
# they had in the storage module.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg needs the numina target: add it from the top-level CMakeLists.txt")
endif()

option(NUMINA_BUILD_BACKEND_TESTS "Build the Ginkgo and CHOLMOD integration tests" OFF)
option(NUMINA_BUILD_SPARSE_DIRECT_TESTS "Build the generic sparse direct tests (CHOLMOD and UMFPACK only)" OFF)
option(NUMINA_BUILD_DENSE_OPS_TESTS "Build the BLIS and LAPACKE dense-operation tests" OFF)
option(NUMINA_BUILD_SPECTRA_TESTS "Build the Spectra partial-eigenproblem tests (needs Eigen, Spectra, BLIS and LAPACKE)" OFF)
option(NUMINA_BUILD_PROTOTYPES "Build the Ginkgo zero-copy prototype (needs Ginkgo)" OFF)
option(NUMINA_BUILD_DETERMINANT_TESTS "Build the backend-transparent determinant tests (dense LU and UMFPACK; needs LAPACKE, CBLAS and SuiteSparse)" OFF)
set(NUMINA_LAPACK_DIR "" CACHE PATH "Install prefix of LAPACK with LAPACKE (contains include/lapacke.h and lib/liblapacke.so)")
set(NUMINA_SUITESPARSE_DIR "" CACHE PATH "Install prefix of SuiteSparse (contains include/suitesparse/cholmod.h and lib/libcholmod.so)")

# Public target. Header-only, so it is an interface library with the include paths.
add_library(numina_linalg INTERFACE)
set_target_properties(numina_linalg PROPERTIES EXPORT_NAME linalg)
add_library(Numina::linalg ALIAS numina_linalg)
target_include_directories(numina_linalg INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg INTERFACE numina)

# Dependency-free small dense linear algebra (numina/linalg/small_dense.hpp): no external library needed.
option(NUMINA_LINALG_BUILD_SMALL_DENSE_TESTS "Build the dependency-free small dense tests" ON)
if(NUMINA_LINALG_BUILD_SMALL_DENSE_TESTS)
    add_executable(numina_small_dense_tests tests/test_small_dense.cpp)
    target_link_libraries(numina_small_dense_tests PRIVATE numina_linalg)
    target_compile_options(numina_small_dense_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_small_dense COMMAND numina_small_dense_tests)
endif()

if(NUMINA_BUILD_BACKEND_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_BACKEND_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_package(Ginkgo REQUIRED)
    find_library(NUMINA_CHOLMOD_LIB cholmod PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_backend_tests tests/test_backends.cpp)
    target_link_libraries(numina_backend_tests PRIVATE numina_linalg Ginkgo::ginkgo ${NUMINA_CHOLMOD_LIB} ${NUMINA_UMFPACK_LIB})
    target_include_directories(numina_backend_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_backend_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_backends COMMAND numina_backend_tests)
endif()

# Generic sparse direct entry point (factorize_sparse): needs SuiteSparse only, not Ginkgo.
if(NUMINA_BUILD_SPARSE_DIRECT_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_SPARSE_DIRECT_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_library(NUMINA_SD_CHOLMOD_LIB cholmod PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_SD_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_sparse_direct_tests tests/test_sparse_direct.cpp)
    target_link_libraries(numina_sparse_direct_tests PRIVATE numina_linalg ${NUMINA_SD_CHOLMOD_LIB} ${NUMINA_SD_UMFPACK_LIB})
    target_include_directories(numina_sparse_direct_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_sparse_direct_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_sparse_direct COMMAND numina_sparse_direct_tests)
endif()

# Backend-transparent determinant: det() on a dense matrix (LAPACKE LU), on a sparse one
# (UMFPACK) and det_spd() on an SPD one (CHOLMOD). Needs CBLAS for the storage headers,
# LAPACKE and SuiteSparse.
if(NUMINA_BUILD_DETERMINANT_TESTS)
    if(NOT NUMINA_BLIS_DIR OR NOT NUMINA_LAPACK_DIR OR NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_DETERMINANT_TESTS needs NUMINA_BLIS_DIR, NUMINA_LAPACK_DIR and NUMINA_SUITESPARSE_DIR")
    endif()
    find_path(NUMINA_DET_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    find_path(NUMINA_DET_LAPACKE_INC lapacke.h PATHS ${NUMINA_LAPACK_DIR}/include REQUIRED)
    find_library(NUMINA_DET_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    find_library(NUMINA_DET_LAPACKE_LIB lapacke PATHS ${NUMINA_LAPACK_DIR}/lib REQUIRED)
    find_library(NUMINA_DET_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_DET_CHOLMOD_LIB cholmod PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)

    add_executable(numina_determinant_tests tests/test_determinant.cpp)
    target_link_libraries(numina_determinant_tests PRIVATE numina_linalg ${NUMINA_DET_BLIS_LIB} ${NUMINA_DET_LAPACKE_LIB} ${NUMINA_DET_UMFPACK_LIB} ${NUMINA_DET_CHOLMOD_LIB})
    target_include_directories(numina_determinant_tests SYSTEM PRIVATE ${NUMINA_DET_CBLAS_INC} ${NUMINA_DET_LAPACKE_INC} ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_determinant_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_determinant COMMAND numina_determinant_tests)
endif()

# Dense operations: BLIS (CBLAS) level 1-3 wrappers and LAPACKE factorizations.
# NUMINA_BLIS_DIR is defined by the storage module and must contain include/cblas.h
# and lib/libblis.so. NUMINA_LAPACK_DIR must contain include/lapacke.h and lib/liblapacke.so.
if(NUMINA_BUILD_DENSE_OPS_TESTS)
    if(NOT NUMINA_BLIS_DIR OR NOT NUMINA_LAPACK_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_DENSE_OPS_TESTS needs NUMINA_BLIS_DIR and NUMINA_LAPACK_DIR")
    endif()
    find_path(NUMINA_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    find_library(NUMINA_DENSE_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    find_path(NUMINA_LAPACKE_INC lapacke.h PATHS ${NUMINA_LAPACK_DIR}/include REQUIRED)
    find_library(NUMINA_LAPACKE_LIB lapacke PATHS ${NUMINA_LAPACK_DIR}/lib REQUIRED)

    add_executable(numina_dense_ops_tests tests/test_dense_ops.cpp)
    target_link_libraries(numina_dense_ops_tests PRIVATE numina_linalg ${NUMINA_DENSE_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
    # The BLAS and LAPACK headers are system headers for this target: their warnings are not ours.
    target_include_directories(numina_dense_ops_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC} ${NUMINA_LAPACKE_INC})
    target_compile_options(numina_dense_ops_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_dense_ops COMMAND numina_dense_ops_tests)

    # Allocations of the BLAS and LAPACKE wrappers after warm-up. The source is the
    # storage allocation test; its BLAS/LAPACK section is enabled by NUMINA_ALLOC_WITH_BLAS.
    # The BLAS threads are fixed to one, so that worker threads do not add to the count.
    add_executable(numina_alloc_dense_tests ${CMAKE_CURRENT_SOURCE_DIR}/../storage/tests/test_alloc.cpp)
    target_compile_definitions(numina_alloc_dense_tests PRIVATE NUMINA_ALLOC_WITH_BLAS)
    target_link_libraries(numina_alloc_dense_tests PRIVATE numina_linalg ${NUMINA_DENSE_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
    target_include_directories(numina_alloc_dense_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC} ${NUMINA_LAPACKE_INC})
    target_compile_options(numina_alloc_dense_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_alloc_dense COMMAND numina_alloc_dense_tests)
    set_tests_properties(numina_alloc_dense PROPERTIES
        ENVIRONMENT "OPENBLAS_NUM_THREADS=1;BLIS_NUM_THREADS=1;OMP_NUM_THREADS=1")
endif()

# Partial eigenproblems through Spectra (header-only, needs Eigen). The Spectra
# entry points are installed with the headers and need Eigen and Spectra in the
# consumer's build. The tests also compare against LAPACK, so they need the same
# BLIS and LAPACKE prefixes as the dense-operation tests.
if(NUMINA_BUILD_SPECTRA_TESTS)
    if(NOT NUMINA_BLIS_DIR OR NOT NUMINA_LAPACK_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_SPECTRA_TESTS needs NUMINA_BLIS_DIR and NUMINA_LAPACK_DIR")
    endif()
    find_package(Eigen3 3.4 CONFIG REQUIRED)
    find_package(Spectra 1.2 CONFIG REQUIRED)
    find_path(NUMINA_SPECTRA_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    find_library(NUMINA_SPECTRA_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    find_path(NUMINA_SPECTRA_LAPACKE_INC lapacke.h PATHS ${NUMINA_LAPACK_DIR}/include REQUIRED)
    find_library(NUMINA_SPECTRA_LAPACKE_LIB lapacke PATHS ${NUMINA_LAPACK_DIR}/lib REQUIRED)

    add_executable(numina_spectra_tests tests/test_spectra.cpp)
    target_link_libraries(numina_spectra_tests PRIVATE numina_linalg Eigen3::Eigen Spectra::Spectra
        ${NUMINA_SPECTRA_BLIS_LIB} ${NUMINA_SPECTRA_LAPACKE_LIB})
    # Eigen, Spectra and the BLAS and LAPACK headers are system headers for this target.
    target_include_directories(numina_spectra_tests SYSTEM PRIVATE
        ${NUMINA_SPECTRA_CBLAS_INC} ${NUMINA_SPECTRA_LAPACKE_INC})
    target_compile_options(numina_spectra_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_spectra COMMAND numina_spectra_tests)
endif()

if(NUMINA_BUILD_PROTOTYPES)
    find_package(Ginkgo REQUIRED)
    add_executable(ginkgo_zero_copy prototypes/ginkgo_zero_copy.cpp)
    target_link_libraries(ginkgo_zero_copy PRIVATE numina_linalg Ginkgo::ginkgo)
endif()

install(TARGETS numina_linalg EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
