cmake_minimum_required(VERSION 3.25)

# Partial eigenproblems through Spectra (header-only, needs Eigen 3.4 and Spectra).
# Header-only interface target. It depends on the numina storage module and on the
# external libraries of this family only; the others are not required.

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/linalg/spectra needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_linalg_spectra INTERFACE)
set_target_properties(numina_linalg_spectra PROPERTIES EXPORT_NAME linalg_spectra)
add_library(Numina::linalg_spectra ALIAS numina_linalg_spectra)
target_include_directories(numina_linalg_spectra INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_linalg_spectra INTERFACE numina)

install(TARGETS numina_linalg_spectra EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Tests of the spectra family: partial eigenproblems through Spectra (header-only).
# Needs Eigen 3.4 and Spectra 1.2, found through CMake config files. Not verified
# in the development environment: Spectra is not packaged for it, see README.
option(NUMINA_SPECTRA_BUILD_TESTS "Build the spectra family tests (needs Eigen 3.4 and Spectra 1.2)" ON)

if(NUMINA_SPECTRA_BUILD_TESTS)
    find_package(Eigen3 3.4 CONFIG REQUIRED)
    find_package(Spectra 1.2 CONFIG REQUIRED)

    add_executable(numina_spectra_tests tests/test_spectra.cpp)
    target_link_libraries(numina_spectra_tests PRIVATE numina_linalg_spectra Eigen3::Eigen Spectra::Spectra)
    target_compile_options(numina_spectra_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_spectra COMMAND numina_spectra_tests)
endif()
