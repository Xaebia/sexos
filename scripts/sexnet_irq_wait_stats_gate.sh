#!/usr/bin/env bash
# W3/N1 quiet-sleep wake-source accounting. Pure state machine + report parser
# host tests only: this does not prove a live NIC MSI, wake ordering, or timing.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexnet-irq-stats.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT

rustc --edition=2021 --test "$ROOT_DIR/tests/sexnet_irq_wait.rs" -o "$TEST_DIR/irq-wait"
"$TEST_DIR/irq-wait" --test-threads=1

PYTHONDONTWRITEBYTECODE=1 python3 "$ROOT_DIR/scripts/sexnet_irq_wait_report.py" --self-test

python3 - "$ROOT_DIR" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
toml = (root / "servers/sexnet/Cargo.toml").read_text()
assert "net-irq-wait-stats = []" in toml
main = (root / "servers/sexnet/src/main.rs").read_text()
assert main.count('#[cfg(feature="net-irq-wait-stats")]') >= 4
assert 'quiet_stats.observe(bits' in main and '[sexnet.irq.wait]' in main
i = main.index("quiet_stats.observe(bits")
window = main[i - 800:i + 900]
assert "sys_wait_self_ticks(irq_wait::QUIET_TICKS)" in window
assert "device::irq_take()" in window
print("[gate.sexnet_irq_wait_stats.result] PASS scope=host_stats_identity_and_parser_not_live_irq")
PY

python3 "$ROOT_DIR/scripts/self_wait_pin.py" check
