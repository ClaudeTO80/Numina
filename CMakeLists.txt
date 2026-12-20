cmake_minimum_required(VERSION 3.25)

project(Numina
    VERSION 0.1.0
    DESCRIPTION "High-performance C++23 numerical storage layer"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NUMINA_BUILD_TESTS "Build the Numina unit tests" ON)
option(NUMINA_BLAS_ILP64  "Use 64-bit integers in the BLAS/LAPACK ABI" OFF)
option(NUMINA_EXPRTK "Build the ODE text-expression tests with ExprTk (3rdParty/exprtk)" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Header-only storage layer. Has no third-party dependency by design: the
# solver backends are added in later modules, so the storage can be tested alone.
add_library(numina INTERFACE)
add_library(Numina::numina ALIAS numina)

target_include_directories(numina INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

target_compile_features(numina INTERFACE cxx_std_23)

# Optional QUADPACK backend (Fortran). Off by default so the default build keeps
# its header-only, dependency-free nature. When on, QUADPACK becomes the primary
# 1D quadrature backend; the native driver stays available as numina::quadrature::native.
option(NUMINA_QUADPACK "Use QUADPACK (fetched to 3rdParty/quadpack) as the primary 1D quadrature backend. Needs gfortran and a C compiler" OFF)
if(NUMINA_QUADPACK)
    # The Clang toolchain passes -stdlib=libc++ to every language. GCC's cc rejects
    # it, so with Clang the C compiler is taken from the matching clang driver.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_C_COMPILER)
        string(REPLACE "++" "" _numina_c_compiler "${CMAKE_CXX_COMPILER}")
        if(EXISTS "${_numina_c_compiler}")
            set(CMAKE_C_COMPILER "${_numina_c_compiler}")
        endif()
    endif()
    if(NOT CMAKE_Fortran_COMPILER)
        find_program(NUMINA_GFORTRAN gfortran REQUIRED)
        set(CMAKE_Fortran_COMPILER "${NUMINA_GFORTRAN}")
    endif()
    enable_language(C Fortran)
    set(NUMINA_QUADPACK_SRC ${CMAKE_CURRENT_SOURCE_DIR}/3rdParty/quadpack/src)
    if(NOT EXISTS ${NUMINA_QUADPACK_SRC}/quadpack_double.F90)
        message(FATAL_ERROR "QUADPACK sources not found in 3rdParty/quadpack. Run scripts/fetch-3rdparty.sh")
    endif()
    add_library(numina_quadpack STATIC
        ${NUMINA_QUADPACK_SRC}/quadpack_double.F90
        ${CMAKE_CURRENT_SOURCE_DIR}/src/quadpack/numina_qp_shim.F90
        ${CMAKE_CURRENT_SOURCE_DIR}/src/quadpack/numina_qp.c)
    set_target_properties(numina_quadpack PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(numina_quadpack PRIVATE ${NUMINA_QUADPACK_SRC})
    target_link_libraries(numina_quadpack PUBLIC ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})
    target_link_libraries(numina INTERFACE numina_quadpack)
    target_compile_definitions(numina INTERFACE NUMINA_HAS_QUADPACK=1)
endif()

if(NUMINA_BLAS_ILP64)
    target_compile_definitions(numina INTERFACE NUMINA_BLAS_ILP64)
endif()

# std::mdspan is C++23 and requires a library that ships it (libc++ 20 in the
# supported toolchain). Check it at configure time rather than failing deep in a
# header. The same check runs in NuminaConfig.cmake for downstream consumers.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaRequirements.cmake)
numina_require_mdspan(NUMINA_HAS_MDSPAN)

enable_testing()

if(NUMINA_BUILD_TESTS)
    add_executable(numina_tests tests/test_storage.cpp)
    target_link_libraries(numina_tests PRIVATE numina)
    if(MSVC)
        target_compile_options(numina_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(numina_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_storage COMMAND numina_tests)

    add_executable(numina_sparse_tests tests/test_sparse.cpp)
    target_link_libraries(numina_sparse_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_sparse_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_sparse COMMAND numina_sparse_tests)

    add_executable(numina_arena_tests tests/test_arena.cpp)
    target_link_libraries(numina_arena_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_arena_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_arena COMMAND numina_arena_tests)

    add_executable(numina_io_tests tests/test_io.cpp)
    target_link_libraries(numina_io_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_io_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_io COMMAND numina_io_tests)

    add_executable(numina_io_dense_tests tests/test_io_dense.cpp)
    target_link_libraries(numina_io_dense_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_io_dense_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_io_dense COMMAND numina_io_dense_tests)

    # Element-wise comparisons of DenseMatrix (compare.hpp). No external dependencies.
    add_executable(numina_compare_tests tests/test_compare.cpp)
    target_link_libraries(numina_compare_tests PRIVATE numina)
    target_compile_options(numina_compare_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_compare COMMAND numina_compare_tests)

    # Element-wise comparisons of CompressedMatrix (sparse_compare.hpp). No external dependencies.
    add_executable(numina_sparse_compare_tests tests/test_sparse_compare.cpp)
    target_link_libraries(numina_sparse_compare_tests PRIVATE numina)
    target_compile_options(numina_sparse_compare_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_sparse_compare COMMAND numina_sparse_compare_tests)

    # Heap allocations after warm-up. Replaces the global operator new, so it
    # is a separate executable with no other test linked in.
    add_executable(numina_alloc_tests tests/test_alloc.cpp)
    target_link_libraries(numina_alloc_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_alloc_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_alloc COMMAND numina_alloc_tests)

    add_executable(numina_ordering_tests tests/test_ordering.cpp)
    target_link_libraries(numina_ordering_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_ordering_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_ordering COMMAND numina_ordering_tests)

    add_executable(numina_sparse_arith_tests tests/test_sparse_arith.cpp)
    target_link_libraries(numina_sparse_arith_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_sparse_arith_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_sparse_arith COMMAND numina_sparse_arith_tests)

    add_executable(numina_quadrature_tests tests/test_quadrature.cpp)
    target_link_libraries(numina_quadrature_tests PRIVATE numina)
    if(NOT MSVC)
        target_compile_options(numina_quadrature_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_quadrature COMMAND numina_quadrature_tests)

    # Explicit Runge-Kutta integrators (numina/ode). No external dependencies.
    add_executable(numina_ode_tests tests/test_ode.cpp)
    target_link_libraries(numina_ode_tests PRIVATE numina)
    target_compile_options(numina_ode_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode COMMAND numina_ode_tests)

    # Adaptive SDIRK integrator and dense LU for stiff problems (numina/ode). No external dependencies.
    add_executable(numina_ode_implicit_tests tests/test_ode_implicit.cpp)
    target_link_libraries(numina_ode_implicit_tests PRIVATE numina)
    target_compile_options(numina_ode_implicit_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_implicit COMMAND numina_ode_implicit_tests)

    # Radau IIA (fully implicit, order 5) and dense output / event location (numina/ode).
    add_executable(numina_ode_radau_tests tests/test_ode_radau.cpp)
    target_link_libraries(numina_ode_radau_tests PRIVATE numina)
    target_compile_options(numina_ode_radau_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_radau COMMAND numina_ode_radau_tests)

    add_executable(numina_ode_events_tests tests/test_ode_events.cpp)
    target_link_libraries(numina_ode_events_tests PRIVATE numina)
    target_compile_options(numina_ode_events_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_events COMMAND numina_ode_events_tests)

    # Text-equation right-hand sides for the ODE drivers (ExprTk, 3rdParty/exprtk).
    # Only built when NUMINA_EXPRTK is on, so the default build stays dependency-free.
    if(NUMINA_EXPRTK)
        if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/3rdParty/exprtk/exprtk.hpp)
            message(FATAL_ERROR "ExprTk not found in 3rdParty/exprtk. Run scripts/fetch-3rdparty.sh")
        endif()
        add_executable(numina_ode_expression_tests tests/test_ode_expression.cpp)
        target_link_libraries(numina_ode_expression_tests PRIVATE numina)
        # ExprTk is third-party: its headers go in as SYSTEM so their warnings do not hit -Werror.
        target_include_directories(numina_ode_expression_tests SYSTEM PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/3rdParty/exprtk)
        if(NOT MSVC)
            target_compile_options(numina_ode_expression_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME numina_ode_expression COMMAND numina_ode_expression_tests)
    endif()

    if(NUMINA_QUADPACK)
        add_executable(numina_quadpack_tests tests/test_quadpack.cpp)
        target_link_libraries(numina_quadpack_tests PRIVATE numina)
        if(NOT MSVC)
            target_compile_options(numina_quadpack_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME numina_quadpack COMMAND numina_quadpack_tests)
    endif()
endif()

option(NUMINA_BUILD_BENCHMARKS "Build the storage-vs-BLIS gemm benchmark" OFF)
set(NUMINA_BLIS_DIR "" CACHE PATH "Install prefix of BLIS (contains include/cblas.h and lib/libblis.so)")

if(NUMINA_BUILD_BENCHMARKS)
    if(NOT NUMINA_BLIS_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_BENCHMARKS needs NUMINA_BLIS_DIR")
    endif()
    find_library(NUMINA_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    add_executable(bench_gemm benchmarks/bench_gemm.cpp)
    target_link_libraries(bench_gemm PRIVATE numina ${NUMINA_BLIS_LIB})
    target_include_directories(bench_gemm PRIVATE ${NUMINA_BLIS_DIR}/include)
    target_compile_options(bench_gemm PRIVATE -O3 -march=native)
endif()

option(NUMINA_BUILD_PROTOTYPES "Build the Ginkgo zero-copy prototype (needs Ginkgo)" OFF)
if(NUMINA_BUILD_PROTOTYPES)
    find_package(Ginkgo REQUIRED)
    add_executable(ginkgo_zero_copy prototypes/ginkgo_zero_copy.cpp)
    target_link_libraries(ginkgo_zero_copy PRIVATE numina Ginkgo::ginkgo)
endif()

option(NUMINA_BUILD_BACKEND_TESTS "Build the Ginkgo and CHOLMOD integration tests" OFF)
set(NUMINA_SUITESPARSE_DIR "" CACHE PATH "Install prefix of SuiteSparse (contains include/suitesparse/cholmod.h and lib/libcholmod.so)")

if(NUMINA_BUILD_BACKEND_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_BACKEND_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_package(Ginkgo REQUIRED)
    find_library(NUMINA_CHOLMOD_LIB cholmod PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_backend_tests tests/test_backends.cpp)
    target_link_libraries(numina_backend_tests PRIVATE numina Ginkgo::ginkgo ${NUMINA_CHOLMOD_LIB} ${NUMINA_UMFPACK_LIB})
    target_include_directories(numina_backend_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_backend_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_backends COMMAND numina_backend_tests)
endif()

# Generic sparse direct entry point (factorize_sparse): needs SuiteSparse only, not Ginkgo.
option(NUMINA_BUILD_SPARSE_DIRECT_TESTS "Build the generic sparse direct tests (CHOLMOD and UMFPACK only)" OFF)

if(NUMINA_BUILD_SPARSE_DIRECT_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_SPARSE_DIRECT_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_library(NUMINA_SD_CHOLMOD_LIB cholmod PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_SD_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_sparse_direct_tests tests/test_sparse_direct.cpp)
    target_link_libraries(numina_sparse_direct_tests PRIVATE numina ${NUMINA_SD_CHOLMOD_LIB} ${NUMINA_SD_UMFPACK_LIB})
    target_include_directories(numina_sparse_direct_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_sparse_direct_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_sparse_direct COMMAND numina_sparse_direct_tests)
endif()

# Sparse SDIRK integrator (numina/ode/implicit_sparse.hpp): needs SuiteSparse UMFPACK.
option(NUMINA_BUILD_ODE_SPARSE_TESTS "Build the sparse SDIRK tests (UMFPACK)" OFF)

if(NUMINA_BUILD_ODE_SPARSE_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_ODE_SPARSE_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_library(NUMINA_ODE_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_ode_sparse_tests tests/test_ode_implicit_sparse.cpp)
    target_link_libraries(numina_ode_sparse_tests PRIVATE numina ${NUMINA_ODE_UMFPACK_LIB})
    target_include_directories(numina_ode_sparse_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_ode_sparse_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_sparse COMMAND numina_ode_sparse_tests)
endif()

# Dense operations: BLIS (CBLAS) level 1-3 wrappers and LAPACKE factorizations.
# NUMINA_BLIS_DIR is shared with the benchmark above: it must contain include/cblas.h
# and lib/libblis.so. NUMINA_LAPACK_DIR must contain include/lapacke.h and lib/liblapacke.so.
option(NUMINA_BUILD_DENSE_OPS_TESTS "Build the BLIS and LAPACKE dense-operation tests" OFF)
set(NUMINA_LAPACK_DIR "" CACHE PATH "Install prefix of LAPACK with LAPACKE (contains include/lapacke.h and lib/liblapacke.so)")

if(NUMINA_BUILD_DENSE_OPS_TESTS)
    if(NOT NUMINA_BLIS_DIR OR NOT NUMINA_LAPACK_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_DENSE_OPS_TESTS needs NUMINA_BLIS_DIR and NUMINA_LAPACK_DIR")
    endif()
    find_path(NUMINA_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    find_library(NUMINA_DENSE_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    find_path(NUMINA_LAPACKE_INC lapacke.h PATHS ${NUMINA_LAPACK_DIR}/include REQUIRED)
    find_library(NUMINA_LAPACKE_LIB lapacke PATHS ${NUMINA_LAPACK_DIR}/lib REQUIRED)

    add_executable(numina_dense_ops_tests tests/test_dense_ops.cpp)
    target_link_libraries(numina_dense_ops_tests PRIVATE numina ${NUMINA_DENSE_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
    # The BLAS and LAPACK headers are system headers for this target: their warnings are not ours.
    target_include_directories(numina_dense_ops_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC} ${NUMINA_LAPACKE_INC})
    target_compile_options(numina_dense_ops_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_dense_ops COMMAND numina_dense_ops_tests)

    # Arithmetic operators of DenseMatrix (dense_arith.hpp), executed by BLIS for float and double.
    add_executable(numina_arith_tests tests/test_dense_arith.cpp)
    target_link_libraries(numina_arith_tests PRIVATE numina ${NUMINA_DENSE_BLIS_LIB})
    target_include_directories(numina_arith_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC})
    target_compile_options(numina_arith_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_arith COMMAND numina_arith_tests)

    # Allocations of the BLAS and LAPACKE wrappers after warm-up. The BLAS
    # threads are fixed to one, so that worker threads do not add to the count.
    add_executable(numina_alloc_dense_tests tests/test_alloc.cpp)
    target_compile_definitions(numina_alloc_dense_tests PRIVATE NUMINA_ALLOC_WITH_BLAS)
    target_link_libraries(numina_alloc_dense_tests PRIVATE numina ${NUMINA_DENSE_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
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
option(NUMINA_BUILD_SPECTRA_TESTS "Build the Spectra partial-eigenproblem tests (needs Eigen, Spectra, BLIS and LAPACKE)" OFF)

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
    target_link_libraries(numina_spectra_tests PRIVATE numina Eigen3::Eigen Spectra::Spectra
        ${NUMINA_SPECTRA_BLIS_LIB} ${NUMINA_SPECTRA_LAPACKE_LIB})
    # Eigen, Spectra and the BLAS and LAPACK headers are system headers for this target.
    target_include_directories(numina_spectra_tests SYSTEM PRIVATE
        ${NUMINA_SPECTRA_CBLAS_INC} ${NUMINA_SPECTRA_LAPACKE_INC})
    target_compile_options(numina_spectra_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_spectra COMMAND numina_spectra_tests)
endif()

# Numerical modules. Each one is a self-contained project with its own tests,
# sources and install rules, kept under modules/. Their namespaces and header
# paths are unchanged from the standalone repositories they come from.
option(NUMINA_BUILD_INTERPOLATION "Build the interpolation and approximation module (modules/interpolation)" ON)
option(NUMINA_BUILD_SPECTRAL "Build the spectral module, FFT and filters (modules/spectral)" ON)

if(NUMINA_BUILD_INTERPOLATION)
    add_subdirectory(modules/interpolation)
endif()

if(NUMINA_BUILD_SPECTRAL)
    add_subdirectory(modules/spectral)
endif()

# Install and export so that downstream projects can use find_package(Numina).
install(TARGETS numina
    EXPORT NuminaTargets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(NUMINA_QUADPACK)
    install(TARGETS numina_quadpack
        EXPORT NuminaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT NuminaTargets
    FILE NuminaTargets.cmake
    NAMESPACE Numina::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfigVersion.cmake
    COMPATIBILITY SameMajorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfigVersion.cmake
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaRequirements.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)
