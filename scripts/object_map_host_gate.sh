#!/usr/bin/env bash
# Read-only typed-object VAS page map model over the real SexFS object records.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo test --offline -p sexfs --test object_map
