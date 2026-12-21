cmake_minimum_required(VERSION 3.25)

# BLAS (BLIS) dense operations: gemm, gemv, axpy on DenseMatrix. Needs CBLAS.
# Header-only interface target. It depends on the numina storage module and on the
# external libraries of this family only; the others are not required.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg/blas needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_linalg_blas INTERFACE)
set_target_properties(numina_linalg_blas PROPERTIES EXPORT_NAME linalg_blas)
add_library(Numina::linalg_blas ALIAS numina_linalg_blas)
target_include_directories(numina_linalg_blas INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg_blas INTERFACE numina)

install(TARGETS numina_linalg_blas EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Tests and benchmark of the BLAS family, built against BLIS through CBLAS.
# BLIS is found in the system location by default; NUMINA_BLIS_DIR overrides it.
option(NUMINA_BLAS_BUILD_TESTS "Build the BLAS family tests and the gemm benchmark (needs BLIS)" ON)
option(NUMINA_BLAS_BUILD_BENCHMARKS "Build the storage-vs-BLIS gemm benchmark" OFF)
set(NUMINA_BLIS_DIR "" CACHE PATH "Install prefix of BLIS (contains include/cblas.h and lib/libblis.so). Empty uses the system location")

if(NUMINA_BLAS_BUILD_TESTS OR NUMINA_BLAS_BUILD_BENCHMARKS)
    if(NUMINA_BLIS_DIR)
        find_library(NUMINA_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
        find_path(NUMINA_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    else()
        find_library(NUMINA_BLIS_LIB blis REQUIRED)
        find_path(NUMINA_CBLAS_INC cblas.h PATHS /usr/include/x86_64-linux-gnu REQUIRED)
    endif()
endif()

if(NUMINA_BLAS_BUILD_TESTS)
    add_executable(numina_arith_tests tests/test_dense_arith.cpp)
    target_link_libraries(numina_arith_tests PRIVATE numina_linalg_blas ${NUMINA_BLIS_LIB})
    target_include_directories(numina_arith_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC})
    target_compile_options(numina_arith_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_arith COMMAND numina_arith_tests)
endif()

if(NUMINA_BLAS_BUILD_BENCHMARKS)
    add_executable(bench_gemm benchmarks/bench_gemm.cpp)
    target_link_libraries(bench_gemm PRIVATE numina_linalg_blas ${NUMINA_BLIS_LIB})
    target_include_directories(bench_gemm SYSTEM PRIVATE ${NUMINA_CBLAS_INC})
    target_compile_options(bench_gemm PRIVATE -O3 -march=native)
endif()
