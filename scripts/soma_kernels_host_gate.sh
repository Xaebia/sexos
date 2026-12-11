#!/usr/bin/env bash
# Native SOMA Quantized & LoRA GPU Compute Kernels host gate
# (crates/soma-kernels): verifies Q4_K, Q6_K, FP16/BF16, RMSNorm, RoPE,
# LoRA .craft forward/backward, Fnords/EGM recovery, SPIR-V 1.5 emitters,
# unified-memory dispatch descriptors, and #![no_std] x86_64-unknown-none check.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT_DIR/crates/soma-kernels/Cargo.toml"

if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    TMP_TARGET="$(mktemp -d "${TMPDIR:-/tmp}/sexos-soma-kernels-gate.XXXXXX")"
    trap 'rm -rf "$TMP_TARGET"' EXIT
    export CARGO_TARGET_DIR="$TMP_TARGET"
fi

echo "[soma.kernels.host.gate] Running host tests with -D warnings..."
RUSTFLAGS="-D warnings" cargo test --manifest-path "$MANIFEST"

if rustup target list --installed 2>/dev/null | grep -qx "x86_64-unknown-none"; then
    echo "[soma.kernels.host.gate] Checking #![no_std] build for x86_64-unknown-none..."
    RUSTFLAGS="-D warnings" cargo check --manifest-path "$MANIFEST" --target x86_64-unknown-none
fi

echo "[soma.kernels.host.gate] PASS"
