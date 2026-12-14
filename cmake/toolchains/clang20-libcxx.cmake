# Toolchain file: Clang 20 with libc++ 20.
#
# Why this toolchain: std::mdspan (C++23) is not shipped by libstdc++ 13 or 14
# on Ubuntu 24.04, but it is available in libc++ 20. Use with:
#   cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake

set(CMAKE_C_COMPILER   clang-20)
set(CMAKE_CXX_COMPILER clang++-20)
set(CMAKE_Fortran_COMPILER gfortran)

set(CMAKE_CXX_FLAGS_INIT "-stdlib=libc++")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-stdlib=libc++ -lc++abi")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-stdlib=libc++ -lc++abi")
