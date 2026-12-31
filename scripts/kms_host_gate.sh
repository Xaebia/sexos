#!/usr/bin/env bash
# Display model (crates/sex-kms), the Intel Gen12 display engine driver logic
# (crates/sex-gpu-intel) and the AMD DCN display engine driver logic
# (crates/sex-gpu-amd), checked on the host against fake registers.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-kms.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
R="rustc --edition=2021 -O -C overflow-checks=on"
$R --crate-type=rlib --crate-name sex_kms "$ROOT_DIR/crates/sex-kms/src/lib.rs" --out-dir "$TEST_DIR"
$R --crate-type=rlib --crate-name sex_display_mst "$ROOT_DIR/crates/sex-display-mst/src/lib.rs" --out-dir "$TEST_DIR"
MST="--extern sex_display_mst=$TEST_DIR/libsex_display_mst.rlib"
$R --cfg 'feature="kms"' --crate-type=rlib --crate-name sex_gpu_intel -L "$TEST_DIR" --extern sex_kms="$TEST_DIR/libsex_kms.rlib" $MST \
  "$ROOT_DIR/crates/sex-gpu-intel/src/lib.rs" --out-dir "$TEST_DIR"
$R --cfg 'feature="kms"' --crate-type=rlib --crate-name sex_gpu_amd -L "$TEST_DIR" --extern sex_kms="$TEST_DIR/libsex_kms.rlib" $MST \
  "$ROOT_DIR/crates/sex-gpu-amd/src/lib.rs" --out-dir "$TEST_DIR"
for t in "$ROOT_DIR"/crates/sex-kms/tests/*.rs "$ROOT_DIR"/crates/sex-gpu-intel/tests/*.rs "$ROOT_DIR"/crates/sex-gpu-amd/tests/*.rs; do
  # Hardware replay tests need the harness crate: driver_sdk_host_gate.sh runs them with cargo.
  [ "$(basename "$t")" = hw_replay.rs ] && continue
  name="$(basename "$(dirname "$(dirname "$t")")")-$(basename "$t" .rs)"
  $R --test -L "$TEST_DIR" --extern sex_kms="$TEST_DIR/libsex_kms.rlib" $MST \
    --extern sex_gpu_intel="$TEST_DIR/libsex_gpu_intel.rlib" --extern sex_gpu_amd="$TEST_DIR/libsex_gpu_amd.rlib" "$t" -o "$TEST_DIR/$name"
  "$TEST_DIR/$name" -q
done
echo "[kms.host.gate] PASS"
