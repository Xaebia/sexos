# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# Proof that the WebCore sysroot packages (scripts/sysroot_packages/webcore.sh) are
# found the way WebKit's CMake finds them, and link into one SexOS program.
cmake_minimum_required(VERSION 3.20)
project(packages_smoke C)
find_package(ZLIB REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(Freetype 2.9 REQUIRED)
find_package(EXPAT REQUIRED)
find_package(Fontconfig 2.13 REQUIRED)
find_package(LibXml2 2.9.7 REQUIRED)
find_package(SQLite3 3.23.1 REQUIRED)
find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
find_package(PkgConfig REQUIRED)
pkg_check_modules(DEPS REQUIRED IMPORTED_TARGET harfbuzz harfbuzz-icu libwebp libwebpdemux cairo pixman-1)
add_executable(packages_smoke main.c)
target_link_libraries(packages_smoke PRIVATE PkgConfig::DEPS ZLIB::ZLIB PNG::PNG JPEG::JPEG Freetype::Freetype
  EXPAT::EXPAT Fontconfig::Fontconfig LibXml2::LibXml2 SQLite::SQLite3 OpenSSL::Crypto)
