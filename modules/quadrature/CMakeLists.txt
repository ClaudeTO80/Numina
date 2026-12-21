cmake_minimum_required(VERSION 3.25)
project(NuminaQuadrature VERSION 0.1.0 LANGUAGES CXX)

# Quadrature module of Numina: 1D Gauss-Legendre, adaptive Gauss-Kronrod, tanh-sinh
# and infinite-interval variants. Headers live in include/numina/quadrature/.
# The optional QUADPACK backend (NUMINA_QUADPACK) is configured by the top level,
# as before; this module only exposes the headers and the tests.

option(NUMINA_QUADRATURE_BUILD_TESTS "Build the quadrature module tests" ON)

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/quadrature needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_quadrature INTERFACE)
set_target_properties(numina_quadrature PROPERTIES EXPORT_NAME quadrature)
add_library(Numina::quadrature ALIAS numina_quadrature)
target_include_directories(numina_quadrature INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_quadrature INTERFACE numina)

if(NUMINA_QUADRATURE_BUILD_TESTS)
    include(CTest)
    add_executable(numina_quadrature_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_quadrature.cpp)
    target_link_libraries(numina_quadrature_tests PRIVATE numina_quadrature)
    target_compile_options(numina_quadrature_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_quadrature COMMAND numina_quadrature_tests)
endif()

install(TARGETS numina_quadrature EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
