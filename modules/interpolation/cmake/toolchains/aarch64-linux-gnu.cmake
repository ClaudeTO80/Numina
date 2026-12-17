# Toolchain file: 64-bit ARM Linux, GNU toolchain (Debian/Ubuntu package
# g++-aarch64-linux-gnu). Usage:
#   cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
# Set APPROXIMA_TOOLCHAIN_SYSROOT to override the sysroot used for tests under qemu.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(APPROXIMA_TRIPLE aarch64-linux-gnu)
set(CMAKE_C_COMPILER ${APPROXIMA_TRIPLE}-gcc)
set(CMAKE_CXX_COMPILER ${APPROXIMA_TRIPLE}-g++)

if(NOT APPROXIMA_TOOLCHAIN_SYSROOT)
    set(APPROXIMA_TOOLCHAIN_SYSROOT /usr/${APPROXIMA_TRIPLE})
endif()
set(CMAKE_FIND_ROOT_PATH ${APPROXIMA_TOOLCHAIN_SYSROOT})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Run cross-built test programs through user-mode emulation so CTest can execute them.
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-aarch64 -L ${APPROXIMA_TOOLCHAIN_SYSROOT})
