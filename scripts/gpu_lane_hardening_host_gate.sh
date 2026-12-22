#!/usr/bin/env bash
# Host gate for W5 per-lane fault ownership + per-generation allocation cleanup.
# The Xid13/lane isolation proof is the serialized x17 run, not this script.
set -euo pipefail
cd "$(dirname "$0")/.."
echo '[gate.gpu_lane_hardening] complete sex-gpu-nv host test suite'
cargo test --offline -q -p sex-gpu-nv
echo '[gate.gpu_lane_hardening] W4 server compile matrix (single, multilane, multilane+lab)'
bash scripts/gpu_multilane_host_gate.sh
echo '[gate.gpu_lane_hardening] PASS host+compile only; x17 lane isolation is separate'
