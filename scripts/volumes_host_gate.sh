#!/usr/bin/env bash
# Other systems' filesystems (FAT, exFAT, ext4, NTFS) on the host: fixture images made by
# each system's own mkfs, and, where the host has the tools, its own fsck after our writes.
# Usage: volumes_host_gate.sh [TEST_NAME_FILTER]
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-volumes.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
# The crate and its dependencies (zlib and zstd for btrfs) through cargo, optimised but
# with overflow checks and debug assertions (the dev profile), in their own target dir.
GATE_TARGET="${VOLUMES_GATE_TARGET:-$ROOT_DIR/target/volumes-gate}"
CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 \
  cargo build --locked --quiet -p sex-volumes --manifest-path "$ROOT_DIR/Cargo.toml" --target-dir "$GATE_TARGET"
LIB="$GATE_TARGET/debug"
for t in "$ROOT_DIR"/tests/volumes_*.rs; do
  name="$(basename "$t" .rs)"
  [ "$name" = volumes_common ] && continue
  rustc --edition=2021 --test -O -C overflow-checks=on -A dead_code -L dependency="$LIB/deps" \
    --extern sex_volumes="$LIB/libsex_volumes.rlib" "$t" -o "$TEST_DIR/$name"
  "$TEST_DIR/$name" ${1:-}
done
echo "[volumes.host.gate] PASS"
