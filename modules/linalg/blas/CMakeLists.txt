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
