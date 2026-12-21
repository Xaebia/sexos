#!/usr/bin/env bash
# Host model for Moonshot #4 L1: two persistent leaf worlds over one Program
# record (tests/world_fork_l1_model.rs) plus the shared worldprobe digest reference.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-world-fork-l1.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test "$ROOT_DIR/tests/world_fork_l1_model.rs" -o "$TEST_DIR/world-fork-l1-tests"
"$TEST_DIR/world-fork-l1-tests" --nocapture
rustc --edition=2021 --test "$ROOT_DIR/tests/worldprobe_digest.rs" -o "$TEST_DIR/worldprobe-digest-tests"
"$TEST_DIR/worldprobe-digest-tests"
echo '[gate.world_fork_l1_model.result] PASS'
