#!/usr/bin/env bash
# W1a (Moonshot #2) host gate: the NVK v3 WaitPoint wake-source / TSC latency
# accounting state in servers/sexgpu-nv/src/nvk_wait_stats.rs. No GPU and no
# scheduler: this is the host-testable half of the feature-gated baseline
# instrumentation (servers/sexgpu-nv, feature `nvk-v3-wait-stats`).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-waitgraph-w1a.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
cd "$ROOT_DIR"
rustc --edition=2021 --test -D warnings tests/waitgraph_w1a.rs -o "$TEST_DIR/waitgraph_w1a"
"$TEST_DIR/waitgraph_w1a" -q
echo "[gate.waitgraph.w1a.result] PASS scope=waitpoint_state_host"
