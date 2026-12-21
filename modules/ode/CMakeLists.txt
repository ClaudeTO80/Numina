cmake_minimum_required(VERSION 3.25)
project(NuminaODE VERSION 0.1.0 LANGUAGES CXX)

# ODE module of Numina: explicit and implicit Runge-Kutta integrators, Radau IIA,
# dense output and event location. Headers live in include/numina/ode/, so the
# include paths numina/ode/... do not change. The module depends on the numina target
# for numina/error.hpp and, when the LinAlg module is built, on its headers for the
# sparse driver, which uses the UMFPACK wrapper.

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
if(TARGET numina_linalg)
    target_link_libraries(numina_ode INTERFACE numina_linalg)
endif()

# Sparse SDIRK integrator (numina/ode/implicit_sparse.hpp): needs SuiteSparse UMFPACK.
option(NUMINA_BUILD_ODE_SPARSE_TESTS "Build the sparse SDIRK tests (UMFPACK)" OFF)
set(NUMINA_SUITESPARSE_DIR "" CACHE PATH "Install prefix of SuiteSparse (contains include/suitesparse/cholmod.h and lib/libcholmod.so)")

if(NUMINA_ODE_BUILD_TESTS)
    include(CTest)
    add_executable(numina_ode_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode.cpp)
    target_link_libraries(numina_ode_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode COMMAND numina_ode_tests)

    add_executable(numina_ode_implicit_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode_implicit.cpp)
    target_link_libraries(numina_ode_implicit_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_implicit_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_implicit COMMAND numina_ode_implicit_tests)

    add_executable(numina_ode_radau_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode_radau.cpp)
    target_link_libraries(numina_ode_radau_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_radau_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_radau COMMAND numina_ode_radau_tests)

    add_executable(numina_ode_events_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode_events.cpp)
    target_link_libraries(numina_ode_events_tests PRIVATE numina_ode)
    target_compile_options(numina_ode_events_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_events COMMAND numina_ode_events_tests)
endif()

if(NUMINA_BUILD_ODE_SPARSE_TESTS)
    if(NOT NUMINA_SUITESPARSE_DIR)
        message(FATAL_ERROR "NUMINA_BUILD_ODE_SPARSE_TESTS needs NUMINA_SUITESPARSE_DIR")
    endif()
    find_library(NUMINA_ODE_UMFPACK_LIB umfpack PATHS ${NUMINA_SUITESPARSE_DIR}/lib REQUIRED)
    add_executable(numina_ode_sparse_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode_implicit_sparse.cpp)
    target_link_libraries(numina_ode_sparse_tests PRIVATE numina_ode ${NUMINA_ODE_UMFPACK_LIB})
    target_include_directories(numina_ode_sparse_tests PRIVATE ${NUMINA_SUITESPARSE_DIR}/include/suitesparse)
    target_compile_options(numina_ode_sparse_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_ode_sparse COMMAND numina_ode_sparse_tests)
endif()

# Text-equation right-hand sides for the ODE drivers (ExprTk, in the root 3rdParty/).
# Only built when NUMINA_EXPRTK is on, so the default build stays dependency-free.
option(NUMINA_EXPRTK "Build the ODE text-expression tests with ExprTk (3rdParty/exprtk)" OFF)
if(NUMINA_EXPRTK AND NUMINA_ODE_BUILD_TESTS)
    set(NUMINA_EXPRTK_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../3rdParty/exprtk)
    if(NOT EXISTS ${NUMINA_EXPRTK_DIR}/exprtk.hpp)
        message(FATAL_ERROR "ExprTk not found in 3rdParty/exprtk. Run scripts/fetch-3rdparty.sh from the repository root")
    endif()
    add_executable(numina_ode_expression_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ode_expression.cpp)
    target_link_libraries(numina_ode_expression_tests PRIVATE numina_ode)
    # ExprTk is third-party: its headers go in as SYSTEM so their warnings do not hit -Werror.
    target_include_directories(numina_ode_expression_tests SYSTEM PRIVATE ${NUMINA_EXPRTK_DIR})
    if(NOT MSVC)
        target_compile_options(numina_ode_expression_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME numina_ode_expression COMMAND numina_ode_expression_tests)
endif()

install(TARGETS numina_ode EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
