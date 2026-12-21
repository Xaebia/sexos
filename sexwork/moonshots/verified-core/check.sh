#!/usr/bin/env bash
# Re-run the verified-core host evidence.  No kernel/image/x17 build is involved.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"

echo '== 1. exhaustive interleaving model of Generations (Python, no dependencies)'
python3 "$HERE/cap_lifecycle_model.py"

echo '== 2. Loom witness for the instrumented claim -> generation window'
RUSTFLAGS="--cfg loom" cargo test --release --manifest-path fuzz/models/Cargo.toml \
    --test model_loom_authority_lifecycle

echo '== 3. existing sequential capability-table model (context: all green, no interleavings)'
cargo test --manifest-path fuzz/models/Cargo.toml --test model_capability_table

echo 'verified-core host check: PASS'
