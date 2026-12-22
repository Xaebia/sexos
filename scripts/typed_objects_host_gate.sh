#!/usr/bin/env bash
# Typed persistent object records over the real SexFS COW tree (host RAM device).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo test --offline -p sexfs --test typed_objects
