#!/usr/bin/env bash
# Host test of the program record pool size rule (crates/sex-program-rules/src/record_pool.rs).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-record-pool.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test -C overflow-checks=on "$ROOT_DIR/tests/record_pool.rs" -o "$TEST_DIR/record-pool-tests"
"$TEST_DIR/record-pool-tests"
echo '[gate.record_pool_host.result] PASS'
