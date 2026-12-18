# SPDX-License-Identifier: GPL-3.0-only
cmake_minimum_required(VERSION 3.20)
project(webkit_sexos LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SEXOS_ENABLE_FULL_WPE "Link full WPE WebKit static archives when present in sysroot" OFF)

add_library(webkit_sexos STATIC
    PlatformDisplaySexos.cpp
    NetworkSessionSexos.cpp
    WebProcessHostSexos.cpp
    SexosWebView.cpp
    glib_sexos_minimal.c
)

target_include_directories(webkit_sexos
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/glib-2.0"
)

target_compile_options(webkit_sexos PRIVATE
    -Wall
    -Wextra
    -fPIC
    $<$<BOOL:${SEXOS}>:-mno-red-zone>
    $<$<BOOL:${SEXOS}>:-fno-stack-protector>
    $<$<BOOL:${SEXOS}>:-ffunction-sections>
    $<$<BOOL:${SEXOS}>:-fdata-sections>
    -include "${CMAKE_CURRENT_SOURCE_DIR}/sexos_jsc_platform.h"
)

if(SEXOS_ENABLE_FULL_WPE)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(WPE_WEBKIT REQUIRED IMPORTED_TARGET wpe-webkit-2.0)
    target_compile_definitions(webkit_sexos PUBLIC SEXOS_HAVE_WPE_WEBKIT=1)
    target_link_libraries(webkit_sexos PUBLIC PkgConfig::WPE_WEBKIT)
endif()

install(TARGETS webkit_sexos ARCHIVE DESTINATION lib)
install(FILES
    SexosWebView.h
    sexos_jsc_platform.h
    DESTINATION include/sexos
)
