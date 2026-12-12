#!/usr/bin/env bash
# Native Rust SOMA Engine host gate (`crates/sex-soma`):
# verifies frozen `soma-contract` v0.1 schemas, RFC 8785 JCS, BLAKE3-256,
# Ed25519 signing/verification, `SomaEpochArena`, end-to-end Q4_K + LoRA `.craft`
# flip proof with `soma-kernels`, and `#![no_std]` `x86_64-unknown-none` lib check
# with zero warnings.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/sexos-soma-gate.XXXXXX")}"
CLEANUP_TARGET=0
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
  CLEANUP_TARGET=1
fi
trap 'if [ "$CLEANUP_TARGET" -eq 1 ]; then rm -rf "$TARGET_DIR"; fi' EXIT

CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="-D warnings" \
  cargo test --manifest-path "$ROOT_DIR/crates/sex-soma/Cargo.toml"

if rustup target list --installed 2>/dev/null | grep -qx "x86_64-unknown-none"; then
  echo "[soma.host.gate] Checking #![no_std] lib build for x86_64-unknown-none..."
  CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="-D warnings" \
    cargo check --manifest-path "$ROOT_DIR/crates/sex-soma/Cargo.toml" --lib --target x86_64-unknown-none
fi

echo "[soma.host.gate] PASS"
