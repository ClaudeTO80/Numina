cmake_minimum_required(VERSION 3.25)

# LAPACK through LAPACKE: LU, Cholesky, eigen, QR, SVD, Schur. Needs LAPACKE.
# Header-only interface target. It depends on the numina storage module and on the
# external libraries of this family only; the others are not required.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg/lapack needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_linalg_lapack INTERFACE)
set_target_properties(numina_linalg_lapack PROPERTIES EXPORT_NAME linalg_lapack)
add_library(Numina::linalg_lapack ALIAS numina_linalg_lapack)
target_include_directories(numina_linalg_lapack INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg_lapack INTERFACE numina)

install(TARGETS numina_linalg_lapack EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Tests of the LAPACK family: dense operations and the allocation check of the
# BLAS and LAPACKE wrappers. They need BLIS (through CBLAS) and LAPACKE.
option(NUMINA_LAPACK_BUILD_TESTS "Build the LAPACK family tests (needs BLIS and LAPACKE)" ON)
set(NUMINA_LAPACK_DIR "" CACHE PATH "Install prefix of LAPACK with LAPACKE (contains include/lapacke.h and lib/liblapacke.so). Empty uses the system location")

if(NUMINA_LAPACK_BUILD_TESTS)
    if(NUMINA_LAPACK_DIR)
        find_library(NUMINA_LAPACKE_LIB lapacke PATHS ${NUMINA_LAPACK_DIR}/lib REQUIRED)
        find_path(NUMINA_LAPACKE_INC lapacke.h PATHS ${NUMINA_LAPACK_DIR}/include REQUIRED)
    else()
        find_library(NUMINA_LAPACKE_LIB lapacke REQUIRED)
        find_path(NUMINA_LAPACKE_INC lapacke.h REQUIRED)
    endif()
    # CBLAS and BLIS come from the BLAS family. Look them up here too, so this
    # family does not depend on whether the BLAS tests were enabled.
    if(NUMINA_BLIS_DIR)
        find_library(NUMINA_LAPACK_BLIS_LIB blis PATHS ${NUMINA_BLIS_DIR}/lib REQUIRED)
        find_path(NUMINA_CBLAS_INC cblas.h PATHS ${NUMINA_BLIS_DIR}/include REQUIRED)
    else()
        find_library(NUMINA_LAPACK_BLIS_LIB blis REQUIRED)
        find_path(NUMINA_CBLAS_INC cblas.h PATHS /usr/include/x86_64-linux-gnu REQUIRED)
    endif()

    add_executable(numina_dense_ops_tests tests/test_dense_ops.cpp)
    target_link_libraries(numina_dense_ops_tests PRIVATE numina_linalg_lapack numina_linalg_blas ${NUMINA_LAPACK_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
    target_include_directories(numina_dense_ops_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC} ${NUMINA_LAPACKE_INC})
    target_compile_options(numina_dense_ops_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_dense_ops COMMAND numina_dense_ops_tests)

# Allocations of the BLAS and LAPACKE wrappers after warm-up. It reuses the
# storage allocation test source, compiled with the BLAS/LAPACKE calls enabled.
# The BLAS threads are fixed to one, so that worker threads do not add to the count.
add_executable(numina_alloc_dense_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../storage/tests/test_alloc.cpp)
target_compile_definitions(numina_alloc_dense_tests PRIVATE NUMINA_ALLOC_WITH_BLAS)
target_link_libraries(numina_alloc_dense_tests PRIVATE numina_linalg_lapack numina_linalg_blas ${NUMINA_LAPACK_BLIS_LIB} ${NUMINA_LAPACKE_LIB})
target_include_directories(numina_alloc_dense_tests SYSTEM PRIVATE ${NUMINA_CBLAS_INC} ${NUMINA_LAPACKE_INC})
target_compile_options(numina_alloc_dense_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME numina_alloc_dense COMMAND numina_alloc_dense_tests)
set_tests_properties(numina_alloc_dense PROPERTIES
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;BLIS_NUM_THREADS=1;OMP_NUM_THREADS=1")
endif()
