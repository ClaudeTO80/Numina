cmake_minimum_required(VERSION 3.25)

# Storage module of Numina: dense and sparse matrices, arena, orderings, comparisons,
# I/O, the BLAS/LAPACK/sparse-direct backends and the optional QUADPACK backend.
# Its headers are in include/numina/ and are the base of every other module.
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

    if(NUMINA_QUADPACK)
        add_executable(numina_quadpack_tests tests/test_quadpack.cpp)
        target_link_libraries(numina_quadpack_tests PRIVATE numina)
        if(NOT MSVC)
            target_compile_options(numina_quadpack_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME numina_quadpack COMMAND numina_quadpack_tests)
    endif()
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



# Numerical modules. Each one is a self-contained project with its own tests,
# sources and install rules, kept under modules/. Their namespaces and header
# paths are unchanged from the standalone repositories they come from.
option(NUMINA_BUILD_INTERPOLATION "Build the interpolation and approximation module (modules/interpolation)" ON)
option(NUMINA_BUILD_ODE "Build the ODE module (modules/ode)" ON)
option(NUMINA_BUILD_QUADRATURE "Build the quadrature module (modules/quadrature)" ON)
option(NUMINA_BUILD_SPECTRAL "Build the spectral module, FFT and filters (modules/spectral)" ON)

# Storage owns its headers and, when QUADPACK is on, its static library.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(NUMINA_QUADPACK)
    install(TARGETS numina_quadpack
        EXPORT NuminaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
