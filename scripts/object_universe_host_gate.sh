#!/usr/bin/env bash
# Host model of Moonshot #8 — one persistent typed object universe.
# Compiles crates/sex-object-model to an rlib and links the model against the real
# SexObjectHeader / SexObjectRef / SexObjectKind types. No kernel, no hardware.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-object-universe.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --crate-type=rlib --crate-name=sex_object_model \
  "$ROOT_DIR/crates/sex-object-model/src/lib.rs" \
  -o "$TEST_DIR/libsex_object_model.rlib"
rustc --edition=2021 --test -A dead_code \
  "$ROOT_DIR/tests/object_universe_model.rs" \
  --extern sex_object_model="$TEST_DIR/libsex_object_model.rlib" \
  -o "$TEST_DIR/object-universe-tests"
"$TEST_DIR/object-universe-tests" --nocapture
echo '[gate.object_universe_model.result] PASS'
