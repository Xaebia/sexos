#!/usr/bin/env bash
# FRX1 flight-recorder host gate: the bounded ring, canonical trace bytes and
# strict replay cursor, checked on a modelled boot that reaches two marks and a
# recorded deliberate device fault. Then the same boot is replayed with one
# recorded value changed and must diverge at the first mark.
#
# Host only: no kernel change, no device, no live boot. The crate is a
# standalone workspace until the lead wires it in; this gate is not in CI.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
MANIFEST="crates/sex-flight-recorder/Cargo.toml"

cargo test --offline --manifest-path "$MANIFEST"

TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-flight-recorder.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT

cargo run --quiet --offline --manifest-path "$MANIFEST" \
  --example boot_mark -- "$TEST_DIR/boot-mark.frx"

echo '[gate.flight_recorder_host.result] PASS scope=frx1_format_ring_replay_model_not_kernel_or_live_boot'
