cmake_minimum_required(VERSION 3.25)
project(NuminaStatistics VERSION 0.1.0 LANGUAGES CXX)

# Statistics module of Numina: descriptive statistics, covariance and Pearson
# correlation, simple linear regression and the normal distribution.
# Headers live in include/numina/statistics/. Header-only, no external dependency.

option(NUMINA_STATISTICS_BUILD_TESTS "Build the statistics module tests" ON)

if(NOT TARGET numina)
    message(FATAL_ERROR "modules/statistics needs the numina target: add it from the top-level CMakeLists.txt")
endif()

add_library(numina_statistics INTERFACE)
set_target_properties(numina_statistics PROPERTIES EXPORT_NAME statistics)
add_library(Numina::statistics ALIAS numina_statistics)
target_include_directories(numina_statistics INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(numina_statistics INTERFACE numina)

if(NUMINA_STATISTICS_BUILD_TESTS)
    include(CTest)
    add_executable(numina_statistics_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_statistics.cpp)
    target_link_libraries(numina_statistics_tests PRIVATE numina_statistics)
    target_compile_options(numina_statistics_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_statistics COMMAND numina_statistics_tests)

    add_executable(numina_statistics_rank_tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rank.cpp)
    target_link_libraries(numina_statistics_rank_tests PRIVATE numina_statistics)
    target_compile_options(numina_statistics_rank_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME numina_statistics_rank COMMAND numina_statistics_rank_tests)
endif()

install(TARGETS numina_statistics EXPORT NuminaTargets INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
