cmake_minimum_required(VERSION 3.25)

# Sparse direct solvers: CHOLMOD and UMFPACK, generic factorize_sparse. Needs SuiteSparse.
# Header-only interface target. It depends on the numina storage module and on the
# external libraries of this family only; the others are not required.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg/sparse-direct needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_linalg_sparse INTERFACE)
set_target_properties(numina_linalg_sparse PROPERTIES EXPORT_NAME linalg_sparse)
add_library(Numina::linalg_sparse ALIAS numina_linalg_sparse)
target_include_directories(numina_linalg_sparse INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg_sparse INTERFACE numina)

install(TARGETS numina_linalg_sparse EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Tests of the sparse direct family: CHOLMOD and UMFPACK through factorize_sparse.
# They need SuiteSparse, located with NUMINA_SUITESPARSE_DIR as before.
option(NUMINA_SPARSE_DIRECT_BUILD_TESTS "Build the sparse direct family tests (CHOLMOD and UMFPACK)" ON)
set(NUMINA_SUITESPARSE_DIR "" CACHE PATH "Install prefix of SuiteSparse (contains include/suitesparse/cholmod.h and lib/libcholmod.so). Empty uses the system location")

if(NUMINA_SPARSE_DIRECT_BUILD_TESTS)
    find_library(NUMINA_SD_CHOLMOD_LIB cholmod ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_library(NUMINA_SD_UMFPACK_LIB umfpack ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    find_path(NUMINA_SD_INC umfpack.h PATHS ${NUMINA_SUITESPARSE_DIR}/include/suitesparse /usr/include/suitesparse REQUIRED)

    add_executable(numina_sparse_direct_tests tests/test_sparse_direct.cpp)
    target_link_libraries(numina_sparse_direct_tests PRIVATE numina_linalg_sparse ${NUMINA_SD_CHOLMOD_LIB} ${NUMINA_SD_UMFPACK_LIB})
    target_include_directories(numina_sparse_direct_tests SYSTEM PRIVATE ${NUMINA_SD_INC})
    target_compile_options(numina_sparse_direct_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_sparse_direct COMMAND numina_sparse_direct_tests)
endif()
