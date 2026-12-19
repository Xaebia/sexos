#!/usr/bin/env bash
# Host test of the program row pool rules (crates/sex-program-rules/src/program_pool.rs).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-program-pool.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test -C overflow-checks=on "$ROOT_DIR/tests/program_pool_rules.rs" -o "$TEST_DIR/program-pool-tests"
"$TEST_DIR/program-pool-tests"
# A run's first-touch memory rules (crates/sex-program-rules/src/lazy.rs).
rustc --edition=2021 --test -C overflow-checks=on "$ROOT_DIR/tests/program_lazy_rules.rs" -o "$TEST_DIR/program-lazy-tests"
"$TEST_DIR/program-lazy-tests"
echo '[gate.program_pool_host.result] PASS'
