cmake_minimum_required(VERSION 3.25)
project(NuminaODE VERSION 0.1.0 LANGUAGES CXX)

# ODE module of Numina: explicit and implicit Runge-Kutta integrators, Radau IIA,
# dense output and event location. Headers live in include/numina/ode/, so the
# include paths numina/ode/... do not change. The module depends on the numina target
# for numina/error.hpp and, for the sparse driver, on UMFPACK.

option(NUMINA_ODE_BUILD_TESTS "Build the ODE module tests" ON)

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/ode needs the numina target: add it from the top-level CMakeLists.txt")
endif()

# Public target. Header-only, so it is an interface library with the include paths.
add_library(numina_ode INTERFACE)
set_target_properties(numina_ode PROPERTIES EXPORT_NAME ode)
add_library(Numina::ode ALIAS numina_ode)
target_include_directories(numina_ode INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_ode INTERFACE numina)

if(NUMINA_ODE_BUILD_TESTS)
    include(CTest)
    add_executable(numina_ode_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_ode.cpp)
    target_link_libraries(numina_ode_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode COMMAND numina_ode_tests)

    add_executable(numina_ode_implicit_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_ode_implicit.cpp)
    target_link_libraries(numina_ode_implicit_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_implicit_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_implicit COMMAND numina_ode_implicit_tests)

    add_executable(numina_ode_radau_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_ode_radau.cpp)
    target_link_libraries(numina_ode_radau_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_radau_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_radau COMMAND numina_ode_radau_tests)

    add_executable(numina_ode_events_tests ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_ode_events.cpp)
    target_link_libraries(numina_ode_events_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_events_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_events COMMAND numina_ode_events_tests)
endif()

install(TARGETS numina_ode EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
