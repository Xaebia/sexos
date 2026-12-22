#!/bin/sh
# Host-only gate for the wave-4 lab TSC trap.  It does NOT boot an image.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
cargo test -p sex-flight-recorder --offline --quiet
cargo check -p sex-kernel --target x86_64-sex.json -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --quiet
cargo check -p sex-kernel --target x86_64-sex.json -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --features lab-tsc-trap --quiet
cargo check -p timeprobe --target x86_64-sex-app.json -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --quiet
python3 scripts/tsc_trap_report.py --self-test
python3 -m unittest scripts.tests.test_tsc_trap_report
echo '[gate.tsc_trap_host.result] PASS scope=decode_oracle_fixture_compile_kernel_feature_on_off_not_live'
