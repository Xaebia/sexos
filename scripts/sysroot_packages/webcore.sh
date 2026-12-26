#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Every C library WebCore (Kaleidoscope's WebKit port) links, in dependency order:
#   SEXOS_SYSROOT_PACKAGES="icu webcore" bash scripts/build_sysroot.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
for pkg in zlib libpng libjpeg-turbo libwebp freetype harfbuzz expat fontconfig libxml2 sqlite pixman cairo openssl; do
  bash "$here/$pkg.sh" "$1"
done
