cmake_minimum_required(VERSION 3.20)

project(Numina
    VERSION 0.1.0
    DESCRIPTION "High-performance C++23 numerical storage layer"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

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

if(NUMINA_BLAS_ILP64)
    target_compile_definitions(numina INTERFACE NUMINA_BLAS_ILP64)
endif()

# std::mdspan is C++23 and requires a library that ships it (libc++ 20 in the
# supported toolchain). Check it at configure time rather than failing deep in a
# header. The same check runs in NuminaConfig.cmake for downstream consumers.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaRequirements.cmake)
numina_require_mdspan(NUMINA_HAS_MDSPAN)

if(NUMINA_BUILD_TESTS)
    enable_testing()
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

# Install and export so that downstream projects can use find_package(Numina).
install(TARGETS numina
    EXPORT NuminaTargets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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
