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
    add_executable(numina_quadrature_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quadrature.cpp)
    target_link_libraries(numina_quadrature_tests PRIVATE numina_quadrature)
    target_compile_options(numina_quadrature_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_quadrature COMMAND numina_quadrature_tests)

    # QUADPACK backend tests (numina/quadrature/... through numina/backend/quadpack.hpp).
    # The backend itself is built by the storage module when NUMINA_QUADPACK is on.
    if(NUMINA_QUADPACK)
        add_executable(numina_quadpack_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quadpack.cpp)
        target_link_libraries(numina_quadpack_tests PRIVATE numina_quadrature)
        if(NOT MSVC)
            target_compile_options(numina_quadpack_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME numina_quadpack COMMAND numina_quadpack_tests)
    endif()
endif()

install(TARGETS numina_quadrature EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
