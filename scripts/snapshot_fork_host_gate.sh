#!/usr/bin/env bash
# Host model of a scoped, closed-world fork for Moonshot #4 (tests/snapshot_fork_model.rs).
# Models COW leaf tables, capability refusal and request-boundary checks; no hardware.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-snapshot-fork.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test "$ROOT_DIR/tests/snapshot_fork_model.rs" -o "$TEST_DIR/snapshot-fork-tests"
"$TEST_DIR/snapshot-fork-tests" --nocapture
echo '[gate.snapshot_fork_model.result] PASS'
