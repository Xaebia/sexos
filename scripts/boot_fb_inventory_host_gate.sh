#!/usr/bin/env bash
# Boot framebuffer inventory rules (crates/sex-kernel-rules) on the host; no kernel boot.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-boot-fb.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
cd "$ROOT_DIR"
rustc --edition=2021 --test tests/boot_fb_inventory.rs -o "$TEST_DIR/boot_fb"
"$TEST_DIR/boot_fb"
