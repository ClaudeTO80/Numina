cmake_minimum_required(VERSION 3.25)

# Numina: top-level orchestrator. Every numerical module is a self-contained CMake
# project under modules/. The storage module comes first, because the others link
# to its numina target; LinAlg comes next, because ODE uses its UMFPACK wrapper.

project(Numina
    VERSION 0.1.0
    DESCRIPTION "Numerical modules: storage, LinAlg, ODE, quadrature, interpolation, spectral, statistics, special functions"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
enable_testing()

option(NUMINA_BUILD_STORAGE     "Build the storage module (modules/storage)" ON)
option(NUMINA_BUILD_LINALG      "Build the LinAlg module: LAPACK, SuiteSparse, Ginkgo and Spectra backends (modules/linalg)" ON)
option(NUMINA_BUILD_ODE         "Build the ODE module (modules/ode)" ON)
option(NUMINA_BUILD_QUADRATURE  "Build the quadrature module (modules/quadrature)" ON)
option(NUMINA_BUILD_INTERPOLATION "Build the interpolation and approximation module (modules/interpolation)" ON)
option(NUMINA_BUILD_SPECTRAL    "Build the spectral module, FFT and filters (modules/spectral)" ON)
option(NUMINA_BUILD_STATISTICS  "Build the statistics module: descriptive statistics, correlation, regression, normal distribution (modules/statistics)" ON)
option(NUMINA_BUILD_SPECIAL     "Build the special functions module (modules/special)" ON)

# Storage first: it defines the numina target the others depend on.
if(NUMINA_BUILD_STORAGE)
    add_subdirectory(modules/storage)
endif()

if(NUMINA_BUILD_LINALG)
    add_subdirectory(modules/linalg)
endif()

if(NUMINA_BUILD_ODE)
    add_subdirectory(modules/ode)
endif()

if(NUMINA_BUILD_QUADRATURE)
    add_subdirectory(modules/quadrature)
endif()

if(NUMINA_BUILD_INTERPOLATION)
    add_subdirectory(modules/interpolation)
endif()

if(NUMINA_BUILD_SPECTRAL)
    add_subdirectory(modules/spectral)
endif()

if(NUMINA_BUILD_STATISTICS)
    add_subdirectory(modules/statistics)
endif()

if(NUMINA_BUILD_SPECIAL)
    add_subdirectory(modules/special)
endif()

# Install and export so that downstream projects can use find_package(Numina).
# The export set needs the numina target, which only the storage module defines.
if(NUMINA_BUILD_STORAGE)
install(TARGETS numina
    EXPORT NuminaTargets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT NuminaTargets
    FILE NuminaTargets.cmake
    NAMESPACE Numina::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)

endif()

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfigVersion.cmake
    COMPATIBILITY SameMajorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NuminaConfigVersion.cmake
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/NuminaRequirements.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Numina)
