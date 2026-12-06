#!/usr/bin/env bash
# AMD Audio Coprocessor (crates/sex-acp): power-up, reset, pins, PDM microphone
# capture and the SoundWire managers (link start, commands, numbering the A14's
# RT721), and the RT721 codec driver (crates/sex-rt721: Linux's setup sequences,
# mixer, jack and buttons), checked on the host against register and bus models.
# Then Bell's back end for the A14 (servers/sexbell/src/acp.rs) against a simulated
# ACP + SoundWire + RT721: bring-up order, codec init, playback and capture DMA, jack.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
cargo test --locked -p sex-acp
cargo test --locked -p sex-rt721
TEST_DIR="$(mktemp -d)"
trap 'rm -rf "$TEST_DIR"' EXIT
for c in sex-acp sex-rt721; do
  rustc --edition=2021 --crate-type rlib --crate-name "${c//-/_}" "crates/$c/src/lib.rs" -o "$TEST_DIR/lib${c//-/_}.rlib"
done
rustc --edition=2021 --test -D warnings tests/bell_acp.rs -L "$TEST_DIR" \
  --extern sex_acp="$TEST_DIR/libsex_acp.rlib" --extern sex_rt721="$TEST_DIR/libsex_rt721.rlib" -o "$TEST_DIR/bell-acp"
"$TEST_DIR/bell-acp"
echo "[acp.host.gate] PASS"
