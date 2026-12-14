#!/usr/bin/env bash
# Laptop parts beyond the x17 (mega wave lane L17), on the host:
# - crates/sex-hda-realtek: Realtek ALC2xx chip init, Linux's per-laptop fixup
#   tables (picking, chains, plans), mute and mic-mute LEDs, against a codec model;
#   then the tables are compared with Linux (scripts/gen_realtek_hda_tables.py
#   --check; skipped with a NOTE when GitHub cannot be reached).
# - crates/sex-hid-sensor: HID sensor hub (ALS, accelerometer, gyro, compass,
#   lid/hinge where the hub reports it): descriptor parse, attribute lookup,
#   power/report states, Linux unit scaling.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
cargo test --locked -p sex-hda-realtek
cargo test --locked -p sex-hid-sensor
set +e
python3 scripts/gen_realtek_hda_tables.py --check
rc=$?
set -e
if [ "$rc" = 3 ]; then
  echo "[laptop_parts.gate] NOTE: Linux not reachable, table check skipped"
elif [ "$rc" != 0 ]; then
  exit "$rc"
fi
echo "[laptop_parts.gate] PASS"
