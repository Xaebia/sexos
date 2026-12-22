#!/usr/bin/env bash
# Host model for Moonshot #4 L2: per-world protection views/leaf tables plus
# the existing view-rule tests. The same Rust leaf/COW checks as L1 still run
# in the middle so the model cannot hide a regression.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-world-fork-l2.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test "$ROOT_DIR/tests/world_fork_l2_model.rs" -o "$TEST_DIR/world-fork-l2-tests"
"$TEST_DIR/world-fork-l2-tests" --nocapture
bash "$ROOT_DIR/scripts/world_fork_l1_host_gate.sh"
bash "$ROOT_DIR/scripts/protection_views_host_gate.sh"
echo '[gate.world_fork_l2_model.result] PASS'
