cmake_minimum_required(VERSION 3.25)

# Storage module of Numina: dense and sparse matrices, arena, orderings, comparisons,
# I/O, the BLAS wrappers that DenseMatrix arithmetic uses, and the optional QUADPACK
# backend. Its headers are in include/numina/ and are the base of every other module.
# The LinAlg backends (LAPACK, SuiteSparse, UMFPACK, Ginkgo, Spectra) are in modules/linalg.
# The top-level CMakeLists.txt adds this directory; this file works on its own too.

if(NOT PROJECT_NAME)
    project(NuminaStorage VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    enable_testing()
endif()


option(NUMINA_BUILD_TESTS "Build the Numina unit tests" ON)
option(NUMINA_BLAS_ILP64  "Use 64-bit integers in the BLAS/LAPACK ABI" OFF)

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
option(NUMINA_QUADPACK "Use QUADPACK (fetched to the root 3rdParty/quadpack) as the primary 1D quadrature backend. Needs gfortran and a C compiler" OFF)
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
    # 3rdParty/ sits at the repository root and is shared by every module.
    set(NUMINA_QUADPACK_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../3rdParty/quadpack/src)
    if(NOT EXISTS ${NUMINA_QUADPACK_SRC}/quadpack_double.F90)
        message(FATAL_ERROR "QUADPACK sources not found in 3rdParty/quadpack. Run scripts/fetch-3rdparty.sh from the repository root")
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
include(${CMAKE_SOURCE_DIR}/cmake/NuminaRequirements.cmake)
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

    add_executable(numina_where_tests tests/test_where.cpp)
    target_link_libraries(numina_where_tests PRIVATE numina)
    target_compile_options(numina_where_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_where COMMAND numina_where_tests)

    # Text predicates for find and where (where_expr.hpp), with ExprTk from the shared
    # setup. Built only when NUMINA_EXPRTK is on.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/NuminaExprTk.cmake)
    if(NUMINA_EXPRTK)
        add_executable(numina_where_expr_tests tests/test_where_expr.cpp)
        target_link_libraries(numina_where_expr_tests PRIVATE numina Numina::exprtk)
        target_compile_options(numina_where_expr_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        add_test(NAME numina_where_expr COMMAND numina_where_expr_tests)
    endif()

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

# Arithmetic operators of DenseMatrix (dense_arith.hpp). They call BLIS for gemm,
# so this storage test needs NUMINA_BLIS_DIR. The BLAS and LAPACKE tests of the
# LinAlg module are built from modules/linalg.
option(NUMINA_BUILD_DENSE_ARITH_TESTS "Build the DenseMatrix arithmetic tests (needs BLIS)" OFF)

if(NUMINA_BUILD_DENSE_ARITH_TESTS)
    if(NOT NUMINA_BLIS_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_DENSE_ARITH_TESTS needs NUMINA_BLIS_DIR")
    endif()
    find_path(NUMINA_ARITH_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    find_library(NUMINA_ARITH_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
    add_executable(numina_arith_tests tests/test_dense_arith.cpp)
    target_link_libraries(numina_arith_tests PRIVATE numina ${NUMINA_ARITH_BLIS_LIB})
    target_include_directories(numina_arith_tests SYSTEM PRIVATE ${NUMINA_ARITH_CBLAS_INC})
    target_compile_options(numina_arith_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_arith COMMAND numina_arith_tests)
endif()

# Storage owns its headers and, when QUADPACK is on, its static library.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(NUMINA_QUADPACK)
    install(TARGETS numina_quadpack
        EXPORT NuminaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
