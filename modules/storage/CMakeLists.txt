cmake_minimum_required(VERSION 3.25)

# Storage module of Numina: dense and sparse matrices, arena, orderings,
# element-wise comparisons and Matrix Market / Harwell-Boeing I/O. It has no
# external dependency. It is the base of every other module, which link to its
# `numina` target. The linear algebra backends live in modules/linalg, and the
# QUADPACK backend in modules/quadrature.

if(NOT PROJECT_NAME)
    project(NuminaStorage VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    enable_testing()
endif()

option(NUMINA_BUILD_TESTS "Build the storage module tests" ON)
option(NUMINA_BLAS_ILP64  "Use 64-bit integers in the BLAS/LAPACK ABI" OFF)

# Header-only storage layer, with no third-party dependency.
add_library(numina INTERFACE)
add_library(Numina::numina ALIAS numina)
target_include_directories(numina INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(numina INTERFACE cxx_std_23)

if(NUMINA_BLAS_ILP64)
    target_compile_definitions(numina INTERFACE NUMINA_BLAS_ILP64)
endif()

# std::mdspan is C++23 and needs a library that ships it (libc++ 20 in the
# supported toolchain). Checked at configure time, not deep in a header.
include(${CMAKE_SOURCE_DIR}/cmake/NuminaRequirements.cmake)
numina_require_mdspan(NUMINA_HAS_MDSPAN)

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

endif()

# Installed headers and the export of the storage target.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
