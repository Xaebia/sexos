#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Real QEMU x86_64 Boot Gate for SOMA cognition daemon (PD 80).
#
# Wraps scripts/qemu_harness.sh -t 30 -m (BIOS/Limine ISO boot in headless QEMU)
# and enforces required SOMA boot/advisory/ready serial markers with zero fault markers.
#
# Usage:
#   ./scripts/soma_qemu_gate.sh [--timeout SEC]
#
# Environment:
#   SOMA_QEMU_TIMEOUT   Timeout in seconds passed to qemu_harness.sh (default: 30)
#   QEMU_BIN            Optional qemu-system-x86_64 override
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS="$ROOT_DIR/scripts/qemu_harness.sh"
LOG_FILE="$ROOT_DIR/logs/qemu-latest.log"
TIMEOUT="${SOMA_QEMU_TIMEOUT:-30}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--timeout)
      if [[ $# -lt 2 ]]; then
        echo "[soma.qemu.gate] FAIL: $1 requires an integer argument" >&2
        exit 2
      fi
      TIMEOUT="$2"
      shift 2
      ;;
    --timeout=*)
      TIMEOUT="${1#--timeout=}"
      shift
      ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/soma_qemu_gate.sh [--timeout SEC]

Boots sexos-v1.0.0.iso via scripts/qemu_harness.sh -t SEC -m (default SEC=30)
and verifies live serial markers for the SOMA Ring-3 daemon (PD 80):
  Required:
    - [kernel.spawn.soma] id=80
    - [boot.soma.advisory]
    - [soma.ready] pd=80 (with non-zero advisory_va)
  Forbidden (must be 0 occurrences):
    - PANIC
    - DOUBLE FAULT
    - ERR_CAP_INVALID
HELP
      exit 0
      ;;
    *)
      echo "[soma.qemu.gate] FAIL: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! "$TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  echo "[soma.qemu.gate] FAIL: timeout must be a positive integer (got: $TIMEOUT)" >&2
  exit 2
fi

if [[ ! -x "$HARNESS" ]]; then
  echo "[soma.qemu.gate] FAIL: missing executable harness: $HARNESS" >&2
  exit 1
fi

set +e
# Detach stdin from any controlling TTY so GNU timeout's child process group does not
# trigger SIGTTIN/SIGTTOU when qemu-system-x86_64 initializes `-serial stdio`.
"$HARNESS" -t "$TIMEOUT" -m </dev/null
HARNESS_RC=$?
set -e

# qemu_harness.sh returns 124 when timeout terminates a running QEMU guest cleanly.
if [[ "$HARNESS_RC" -ne 0 && "$HARNESS_RC" -ne 124 ]]; then
  echo "[soma.qemu.gate] FAIL: qemu_harness.sh exited with status $HARNESS_RC" >&2
  exit "$HARNESS_RC"
fi

if [[ ! -s "$LOG_FILE" ]]; then
  echo "[soma.qemu.gate] FAIL: serial log missing or empty: $LOG_FILE" >&2
  exit 1
fi

REQUIRED_LABELS=(
  "[kernel.spawn.soma] id=80"
  "[boot.soma.advisory]"
  "[soma.ready] pd=80"
)
REQUIRED_PATTERNS=(
  '\[kernel\.spawn\.soma\] id=80([^0-9]|$)'
  '\[boot\.soma\.advisory\]'
  '\[soma\.ready\] pd=80([^0-9]|$)'
)

FORBIDDEN_MARKERS=(
  "PANIC"
  "DOUBLE FAULT"
  "ERR_CAP_INVALID"
)

FAILED=0

echo "=== [soma.qemu.gate] Marker Verification ($LOG_FILE) ==="

for idx in "${!REQUIRED_LABELS[@]}"; do
  label="${REQUIRED_LABELS[$idx]}"
  pattern="${REQUIRED_PATTERNS[$idx]}"
  if grep -aEq -- "$pattern" "$LOG_FILE"; then
    line="$(grep -aEn -- "$pattern" "$LOG_FILE" | head -n 1 | tr '\000' ' ')"
    echo "  [OK]   required:  $line"
  else
    echo "  [MISS] required:  $label" >&2
    FAILED=1
  fi
done

# Parse every `[soma.ready] pd=80` line and enforce a present, valid, non-zero 64-bit `advisory_va=0x<hex>`.
check_soma_ready_advisory_va() {
  local ready_line="$1"
  ready_line="${ready_line//$'\r'/}"
  if [[ "$ready_line" =~ (^|[[:space:]])advisory_va=0x([0-9a-fA-F]+)([[:space:]]|$) ]]; then
    local va_hex="${BASH_REMATCH[2]}"
    if (( ${#va_hex} > 16 )); then
      echo "  [FAIL] advisory_va exceeds 64-bit hex width: $ready_line" >&2
      return 1
    fi
    if (( 16#$va_hex != 0 )); then
      echo "  [OK]   advisory_va=0x$va_hex (non-zero)"
      return 0
    fi
    echo "  [FAIL] advisory_va is null (0x$va_hex): $ready_line" >&2
    return 1
  fi
  echo "  [FAIL] [soma.ready] missing valid advisory_va=0x<hex>: $ready_line" >&2
  return 1
}

ready_count=0
while IFS= read -r ready_line; do
  ready_count=$((ready_count + 1))
  if ! check_soma_ready_advisory_va "$ready_line"; then
    FAILED=1
  fi
done < <(grep -aE -- '\[soma\.ready\] pd=80([^0-9]|$)' "$LOG_FILE" | tr '\000' ' ' || true)

if (( ready_count == 0 )); then
  echo "  [FAIL] missing [soma.ready] pd=80 line for advisory_va check" >&2
  FAILED=1
fi

for forbidden in "${FORBIDDEN_MARKERS[@]}"; do
  hits="$(grep -aFc -- "$forbidden" "$LOG_FILE" || true)"
  if [[ "$hits" -gt 0 ]]; then
    sample="$(grep -aFn -- "$forbidden" "$LOG_FILE" | head -n 3 | tr '\000' ' ')"
    echo "  [FAIL] forbidden ($hits hit(s)): $forbidden" >&2
    printf '%s\n' "$sample" >&2
    FAILED=1
  else
    echo "  [OK]   forbidden: $forbidden (0 hits)"
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "[soma.qemu.gate] FAIL" >&2
  exit 1
fi

echo "[soma.qemu.gate] PASS"
