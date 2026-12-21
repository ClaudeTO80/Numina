cmake_minimum_required(VERSION 3.25)

# Iterative Krylov solvers through Ginkgo (zero-copy bindings). Needs Ginkgo.
# Header-only interface target. It depends on the numina storage module and on the
# external libraries of this family only; the others are not required.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg/iterative needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_linalg_iterative INTERFACE)
set_target_properties(numina_linalg_iterative PROPERTIES EXPORT_NAME linalg_iterative)
add_library(Numina::linalg_iterative ALIAS numina_linalg_iterative)
target_include_directories(numina_linalg_iterative INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg_iterative INTERFACE numina)

install(TARGETS numina_linalg_iterative EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
