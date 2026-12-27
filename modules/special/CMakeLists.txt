cmake_minimum_required(VERSION 3.25)
project(NuminaSpecial VERSION 0.1.0 LANGUAGES CXX)

# Special functions module of Numina: gamma family, Dawson and Fresnel, exponential
# and trigonometric integrals, zeta and polylogarithm, hypergeometric series,
# classical orthogonal polynomials, complete elliptic integrals, Airy and Bessel
# functions. Headers live in include/numina/special/. Header-only, no dependencies.

include(GNUInstallDirs)

option(NUMINA_SPECIAL_BUILD_TESTS "Build the special functions module tests" ON)

add_library(numina_special INTERFACE)
set_target_properties(numina_special PROPERTIES EXPORT_NAME special)
add_library(Numina::special ALIAS numina_special)
target_include_directories(numina_special INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
# std::expected needs C++23; the requirement travels to every consumer of the target.
target_compile_features(numina_special INTERFACE cxx_std_23)

if(NUMINA_SPECIAL_BUILD_TESTS)
    include(CTest)
    add_executable(numina_special_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_special.cpp)
    target_link_libraries(numina_special_tests PRIVATE numina_special)
    target_compile_options(numina_special_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_special COMMAND numina_special_tests)
endif()

install(TARGETS numina_special EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
