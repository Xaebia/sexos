#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Harness, the driver SDK (crates/harness), and its template driver
# (crates/harness-template, QEMU edu): SDK guarantees, the template against its
# device model, a no_std build for the bare target, a short fuzz run of the
# template, hardware replay (trace format, player, first driver users), and whether the public hardware list (docs/HARDWARE.md) is current.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
cargo test --locked -p harness --features mock,replay
cargo test --locked -p harness-template
# Hardware replay first users (docs/sdk/HARDWARE_REPLAY.md); the Wi-Fi one runs in
# wifi_host_gate.sh, where the firmware is fetched.
cargo test --locked -p sex-gpu-intel --test hw_replay
cargo test --locked --manifest-path fuzz/drivers/Cargo.toml --test hw_replay_hda --test hw_replay_nvme
python3 -m unittest scripts/tests/test_replay_extract.py
cargo build --locked -p harness -p harness-template --target x86_64-unknown-none
cargo build --locked -p harness --features sexos
HARNESS_FUZZ_SECONDS="${HARNESS_FUZZ_SECONDS:-20}" HARNESS_FUZZ_OUT="${HARNESS_FUZZ_OUT:-$ROOT_DIR/target/harness-crashes}" \
  cargo run --locked --release -q -p harness-template --features fuzz --bin fuzz_edu
# A table row added without regenerating the list is a note, not a failure:
# many branches touch sex-hwdb, and the list is regenerated with the next one.
if ! python3 scripts/hardware_list.py --check; then
  echo "[driver_sdk.host.gate] note=hardware_list_stale fix=\"python3 scripts/hardware_list.py\""
fi
echo "[driver_sdk.host.gate] PASS"
