# NuminaRequirements.cmake
#
# Shared requirement checks for Numina. Included both by the project build
# (CMakeLists.txt) and by the installed package (NuminaConfig.cmake), so that
# a downstream consumer gets the same diagnostics as the project itself.

include_guard(GLOBAL)
include(CheckCXXSourceCompiles)

# numina_check_mdspan(<result_var>)
#
# Sets <result_var> (cached) to TRUE if the C++ compiler in use provides
# std::mdspan with C++23 enabled, FALSE otherwise. Numina needs it for every
# dense view, and libstdc++ 13/14 (Ubuntu 24.04 default) do not ship it, while
# libc++ 20 does.
function(numina_check_mdspan result_var)
    if(MSVC)
        set(_numina_std_flag "/std:c++latest")
    else()
        set(_numina_std_flag "-std=c++23")
    endif()
    # check_cxx_source_compiles does not inherit CMAKE_CXX_STANDARD, so the flag is passed explicitly.
    set(CMAKE_REQUIRED_FLAGS "${_numina_std_flag}")
    check_cxx_source_compiles("
        #include <mdspan>
        int main() { int a[2] = {1,2}; std::mdspan<int, std::dextents<std::size_t,1>> m(a, 2); return m[0] - 1; }
    " ${result_var})
    set(CMAKE_REQUIRED_FLAGS "")
endfunction()

# numina_require_mdspan(<result_var>)
#
# Same as numina_check_mdspan, but aborts configuration with an explanation
# that tells the user which toolchain to use.
function(numina_require_mdspan result_var)
    numina_check_mdspan(_numina_has_mdspan)
    if(NOT _numina_has_mdspan)
        message(FATAL_ERROR
            "Numina requires std::mdspan (C++23), which is not available with the "
            "current compiler/standard library (${CMAKE_CXX_COMPILER_ID} "
            "${CMAKE_CXX_COMPILER_VERSION}).\n"
            "On Ubuntu 24.04 libstdc++ 13/14 does not provide it. Use Clang 18+ with "
            "libc++ 20 (for example cmake/toolchains/clang20-libcxx.cmake from the "
            "Numina sources, or -DCMAKE_CXX_COMPILER=clang++-20 -DCMAKE_CXX_FLAGS=-stdlib=libc++ "
            "with -DCMAKE_EXE_LINKER_FLAGS=\"-stdlib=libc++ -lc++abi\").")
    endif()
    set(${result_var} TRUE PARENT_SCOPE)
endfunction()
