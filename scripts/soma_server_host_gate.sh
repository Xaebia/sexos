#!/usr/bin/env bash
# Native SexOS SOMA Daemon host gate (`servers/soma`):
# verifies `SomaDaemon` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` library),
# `SXP9` IPC, isolated Verifier Staging Compartment, 2-node `X9MS` cluster sync,
# and `sexacpi` thermal-aware nightly loop with `-D warnings`, plus `x86_64-unknown-none` check.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/sexos-soma-server-gate.XXXXXX")}"
CLEANUP_TARGET=0
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
  CLEANUP_TARGET=1
fi
trap 'if [ "$CLEANUP_TARGET" -eq 1 ]; then rm -rf "$TARGET_DIR"; fi' EXIT

CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="-D warnings" \
  cargo test --manifest-path "$ROOT_DIR/servers/soma/Cargo.toml"

if rustup target list --installed 2>/dev/null | grep -qx 'x86_64-unknown-none'; then
  CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="-D warnings" \
    cargo check --manifest-path "$ROOT_DIR/servers/soma/Cargo.toml" --target x86_64-unknown-none
fi

echo "[soma.server.host.gate] PASS"
