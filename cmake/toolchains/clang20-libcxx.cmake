# Toolchain file: Clang 20 with libc++ 20.
#
# Why this toolchain: std::mdspan (C++23) is not shipped by libstdc++ 13 or 14
# on Ubuntu 24.04, but it is available in libc++ 20. Use with:
#   cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/clang20-libcxx.cmake

# Numina is a C++-only project (LANGUAGES CXX), so no C or Fortran compiler is set.
set(CMAKE_CXX_COMPILER clang++-20)

# libc++ is a C++ runtime choice. It is passed only to C++ compile and link lines:
# CMAKE_EXE/SHARED_LINKER_FLAGS apply to every language, and C or Fortran drivers
# (gcc, gfortran) reject -stdlib=libc++.
set(CMAKE_CXX_FLAGS_INIT "-stdlib=libc++")
set(CMAKE_CXX_LINK_FLAGS "-stdlib=libc++ -lc++abi")
