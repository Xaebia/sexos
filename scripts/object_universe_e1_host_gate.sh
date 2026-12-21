#!/usr/bin/env bash
# Moonshot #8 E1 on a macOS/arm64 host: the real versions.rs/versions_plan.rs source
# (lifted exactly as crates/sex-pdx/tests/versions.rs does) run against the real sexfs
# library. sex_pdx is a tiny compile-time stand-in that provides only `fs` (and the two
# catalog symbols fs.rs names) because the full sex-pdx crate contains x86_64-only asm
# that cannot build on this host. On the x86 Linux CI the untouched command
#   cargo test --locked -p sex-pdx --test versions
# compiles the same test with the real sex-pdx.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-object-universe-e1.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT

cat > "$TEST_DIR/sex_pdx_lite.rs" <<EOF
pub mod app_catalog { pub const SPINDLE_TARGETS: [&str; 0] = []; }
pub mod program_pool {
    #[derive(Clone, Copy)] pub enum Holder { Files }
    #[derive(Clone, Copy)] pub enum Grant { Provider }
    pub const fn slot(_h: Holder, _g: Grant, _i: usize) -> Option<u64> { None }
}
#[path = "$ROOT_DIR/crates/sex-pdx/src/fs.rs"]
pub mod fs;
EOF

rustc --edition=2021 --crate-type=rlib --crate-name=sex_pdx \
  "$TEST_DIR/sex_pdx_lite.rs" -o "$TEST_DIR/libsex_pdx.rlib"
rustc --edition=2021 --crate-type=rlib --crate-name=sexfs \
  "$ROOT_DIR/crates/sexfs/src/lib.rs" -o "$TEST_DIR/libsexfs.rlib"
rustc --edition=2021 --test \
  "$ROOT_DIR/crates/sex-pdx/tests/versions.rs" \
  --extern sex_pdx="$TEST_DIR/libsex_pdx.rlib" \
  --extern sexfs="$TEST_DIR/libsexfs.rlib" \
  -o "$TEST_DIR/versions-host"
# `versions::tests` share `static mut SHARED` (last_shared); keep the suite serial so
# the E1 marker is the value this save computed, not another test's.
"$TEST_DIR/versions-host" --test-threads=1 --nocapture
echo '[gate.object_universe_e1.result] PASS'
