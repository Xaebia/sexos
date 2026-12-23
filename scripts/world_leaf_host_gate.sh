#!/usr/bin/env bash
# The page rules of a forked program record (SYS_WORLD), and worldprobe's reference digests.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-world-leaf.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
for t in world_leaf worldprobe_digest; do
  rustc --edition=2021 -O -C debug-assertions=on --test "$ROOT_DIR/tests/$t.rs" -o "$TEST_DIR/$t"
  "$TEST_DIR/$t"
done
# A rule that copies nothing on a shared page must be caught.
mkdir -p "$TEST_DIR/crates/sex-kernel-rules/src" "$TEST_DIR/tests"
sed 's/(live ^ parked) & FRAME == 0/false/' "$ROOT_DIR/crates/sex-kernel-rules/src/world_leaf.rs" > "$TEST_DIR/crates/sex-kernel-rules/src/world_leaf.rs"
cp "$ROOT_DIR/tests/world_leaf.rs" "$TEST_DIR/tests/"
rustc --edition=2021 -O -C debug-assertions=on --test "$TEST_DIR/tests/world_leaf.rs" -o "$TEST_DIR/mutant"
if "$TEST_DIR/mutant" >/dev/null 2>&1; then echo '[FAIL] the sharing mutant passed'; exit 1; fi
echo '[gate.world_leaf.result] PASS'
