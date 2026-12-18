#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Convenience wrapper so `SEXOS_SYSROOT_PACKAGES="glib-minimal" bash scripts/build_sysroot.sh`
# delegates cleanly to `scripts/sysroot_packages/webkit_deps.sh`.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
if [[ $# -lt 1 ]]; then
  echo "usage: $0 SYSROOT" >&2
  exit 2
fi
exec env SEXOS_WEBKIT_DEPS="glib-minimal" bash "$SCRIPT_DIR/webkit_deps.sh" "$1"
