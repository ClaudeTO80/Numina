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
endif()

# Optional QUADPACK backend (Fortran, fetched to 3rdParty/quadpack). Off by default so
# the default build stays header-only. When on, QUADPACK is the primary 1D backend; the
# native driver stays in numina::quadrature::native. Needs gfortran and a C compiler.
option(NUMINA_QUADPACK "Use QUADPACK (fetched to 3rdParty/quadpack) as the primary 1D quadrature backend. Needs gfortran and a C compiler" OFF)
if(NUMINA_QUADPACK)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_C_COMPILER)
        string(REPLACE "++" "" _numina_c_compiler "${CMAKE_CXX_COMPILER}")
        if(EXISTS "${_numina_c_compiler}")
            set(CMAKE_C_COMPILER "${_numina_c_compiler}")
        endif()
    endif()
    if(NOT CMAKE_Fortran_COMPILER)
        find_program(NUMINA_GFORTRAN gfortran REQUIRED)
        set(CMAKE_Fortran_COMPILER "${NUMINA_GFORTRAN}")
    endif()
    enable_language(C Fortran)
    # Sources are fetched by scripts/fetch-3rdparty.sh into the top-level 3rdParty/.
    set(NUMINA_QUADPACK_SRC ${CMAKE_SOURCE_DIR}/3rdParty/quadpack/src)
    if(NOT EXISTS ${NUMINA_QUADPACK_SRC}/quadpack_double.F90)
        message(FATAL_ERROR "QUADPACK sources not found in 3rdParty/quadpack. Run scripts/fetch-3rdparty.sh")
    endif()
    add_library(numina_quadpack STATIC
        ${NUMINA_QUADPACK_SRC}/quadpack_double.F90
        ${CMAKE_CURRENT_SOURCE_DIR}/src/numina_qp_shim.F90
        ${CMAKE_CURRENT_SOURCE_DIR}/src/numina_qp.c)
    set_target_properties(numina_quadpack PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set_target_properties(numina_quadpack PROPERTIES EXPORT_NAME quadpack)
    install(TARGETS numina_quadpack EXPORT NuminaTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    target_include_directories(numina_quadpack PRIVATE ${NUMINA_QUADPACK_SRC})
    target_link_libraries(numina_quadpack PUBLIC ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})
    target_link_libraries(numina_quadrature INTERFACE numina_quadpack)
    target_compile_definitions(numina_quadrature INTERFACE NUMINA_HAS_QUADPACK=1)
endif()

# QUADPACK backend test: built only with NUMINA_QUADPACK (needs the backend library).
if(NUMINA_QUADPACK AND TARGET numina_quadpack)
    add_executable(numina_quadpack_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quadpack.cpp)
    target_link_libraries(numina_quadpack_tests PRIVATE numina_quadrature numina_quadpack)
    target_compile_options(numina_quadpack_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_quadpack COMMAND numina_quadpack_tests)
endif()

install(TARGETS numina_quadrature EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
