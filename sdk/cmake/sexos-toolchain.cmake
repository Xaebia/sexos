# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# CMake toolchain for C and C++ programs on SexOS. It points CMake at the SexOS
# sysroot (scripts/build_sysroot.sh), whose compilers make finished SexOS programs:
# `add_executable` works, and so do the link checks configure steps run.
#
#   cmake -S my-project -B build -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=/path/to/sexos/sdk/cmake/sexos-toolchain.cmake
#
# C++ is for programs outside the core system (games, DXVK, Mesa, ported engines),
# each sandboxed in its own run: docs/DESIGN_GUARDRAILS.md section 7.
#
#   SEXOS_SYSROOT   the sysroot (default: <checkout>/target/sexos-sysroot)
#
# In CMake code, `SEXOS` is true. In C and C++, `__sexos__` is defined.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(SEXOS TRUE)
set(UNIX TRUE) # POSIX-shaped C library: lets portable projects take their POSIX paths

get_filename_component(_sexos_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
if(NOT SEXOS_SYSROOT)
  if(DEFINED ENV{SEXOS_SYSROOT})
    set(SEXOS_SYSROOT "$ENV{SEXOS_SYSROOT}")
  else()
    set(SEXOS_SYSROOT "${_sexos_root}/target/sexos-sysroot")
  endif()
endif()
set(SEXOS_SYSROOT "${SEXOS_SYSROOT}" CACHE PATH "SexOS sysroot (scripts/build_sysroot.sh)")
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES SEXOS_SYSROOT)
if(NOT EXISTS "${SEXOS_SYSROOT}/lib/libc.a")
  message(FATAL_ERROR "SexOS sysroot not found in ${SEXOS_SYSROOT}: run scripts/build_sysroot.sh")
endif()

set(CMAKE_C_COMPILER "${SEXOS_SYSROOT}/bin/x86_64-sexos-clang")
set(CMAKE_CXX_COMPILER "${SEXOS_SYSROOT}/bin/x86_64-sexos-clang++")
set(CMAKE_ASM_COMPILER "${SEXOS_SYSROOT}/bin/x86_64-sexos-clang")
foreach(tool ar ranlib nm objcopy strip)
  string(TOUPPER "${tool}" up)
  find_program(SEXOS_LLVM_${up} llvm-${tool})
  if(SEXOS_LLVM_${up})
    set(CMAKE_${up} "${SEXOS_LLVM_${up}}" CACHE FILEPATH "" FORCE)
  endif()
endforeach()

set(CMAKE_SYSROOT "${SEXOS_SYSROOT}")
# pkg_check_modules reads the sysroot's .pc files, never the build machine's.
set(PKG_CONFIG_EXECUTABLE "${SEXOS_SYSROOT}/bin/x86_64-sexos-pkg-config" CACHE FILEPATH "pkg-config for SexOS")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "SexOS programs are single static images" FORCE)
set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS FALSE)
set(CMAKE_FIND_LIBRARY_SUFFIXES .a)
set(CMAKE_FIND_ROOT_PATH "${SEXOS_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# project() clears UNIX again (CMakeSystemSpecificInitialize.cmake) and the Generic
# platform does not set it, so portable projects took their non-POSIX paths (zlib named
# its library libzlib.a, libpng liblibpng16_static.a). Set it once more after project().
set(CMAKE_PROJECT_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/sexos-project.cmake")
