# Toolchain file: 64-bit Windows, MinGW-w64 (Debian/Ubuntu packages
# g++-mingw-w64-x86-64-posix). Usage:
#   cmake -S . -B build-win64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/x86_64-w64-mingw32.cmake
# Test programs run under Wine when it is installed. Shared runtime libraries
# are linked statically so the produced executables and DLLs need no extra DLLs.

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(APPROXIMA_TRIPLE x86_64-w64-mingw32)
set(CMAKE_C_COMPILER ${APPROXIMA_TRIPLE}-gcc)
set(CMAKE_CXX_COMPILER ${APPROXIMA_TRIPLE}-g++)
set(CMAKE_RC_COMPILER ${APPROXIMA_TRIPLE}-windres)

set(CMAKE_FIND_ROOT_PATH /usr/${APPROXIMA_TRIPLE})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-static-libgcc -static-libstdc++")

find_program(APPROXIMA_WINE NAMES wine64 wine HINTS /usr/lib/wine /usr/bin)
if(APPROXIMA_WINE)
    set(CMAKE_CROSSCOMPILING_EMULATOR ${APPROXIMA_WINE})
endif()
