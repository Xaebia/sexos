# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed source pins for check_self_wait.py, one file per pin.

Every pin is its own file in scripts/self_wait_pins.d/, named KIND-HASH.py, so
two branches that each add a pin add two different files and never conflict.
GitHub's merges (pull request mergeability and the merge queue) ignore
.gitattributes merge drivers, so the old one-file list with merge=union still
conflicted there. To retire a pin, delete its file.

A pin file holds a comment saying why the change was reviewed as safe, and one line:

  PIN = ('timed', path, sha256 or wait-v1/fn-v1 fingerprint)
      a reviewed timed-wait causal source (APPROVED_TIMED_WAIT_SOURCES)
  PIN = ('tree', '', sha256)
      a reviewed whole kernel Rust tree digest, kept as a review receipt
  PIN = ('observer', path, sha256 or wait-v2 fingerprint)
      a reviewed passive wait-observer source (PASSIVE_OBSERVER_SOURCES)
  PIN = ('acpi', sha256 of servers/sexacpi/src/main.rs, sha256 of crates/sex-pdx/src/power.rs)
      a reviewed ACPI auxiliary cohort (ACPI_AUX_COHORTS): the two files together

Do not write a pin by hand: review the change, then run
  python3 scripts/self_wait_pin.py add KIND PATH "why it is safe"
which computes the fingerprint and writes the file. `python3 scripts/self_wait_pin.py
check` lists every stale source with the exact command to re-pin it.

The pin files end in .py so the frozen-source snapshot (freeze_native_evidence.py
copies scripts/**/*.py) carries them; they are read with ast, never imported.
"""
PINS = (
    ('timed', 'servers/sexnet/src/main.rs', '98c84e8923571735cf1807fce8fa38cdf9a6bb027ecfb76047ff0c5180c13134'),  # vpn set_lease each turn beside set_link; no wait added or changed, 2026-12-19, 2026-12-19

    ('timed', 'apps/spindle/src/main.rs', 'afe49563ec158780be86f0fb267a7918d9591cc0fc322f65f0a2e15b055fb272'),  # vpn command: step/next_wait_ms/receive beside wifi's, same 500 ms resend clock; no new wait, 2026-12-18, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', 'cd77798605ff2ed26e09d1b8b81692419822317bc209e0b76d4358a83a0df423'),  # WireGuard shim (vpn.rs) on the frame pump: tunnel datagrams go first, frames pass through vpn egress/ingress, vpn tick each turn; no wait added or changed, 2026-12-18, 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', '5b5d6ba00793d6bcf63f583226727362211ee5ec3215bc7d9d864b8e6823a90f'),  # merge of master (RTX fold 1501) with the program pool lifecycle grants: both reviewed, grants only at BOOT, 2026-12-18
import ast
from pathlib import Path

DIR = Path(__file__).resolve().with_name('self_wait_pins.d')


def pin_of(text):
    """The PIN tuple of one pin file's text."""
    for node in ast.parse(text).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'PIN'):
            return tuple(ast.literal_eval(node.value))
    raise ValueError('no PIN = (...) line')


def load(directory=DIR):
    out = []
    for path in sorted(directory.glob('*.py')):
        try:
            out.append(pin_of(path.read_text()))
        except (SyntaxError, ValueError) as error:
            raise SystemExit(f'{path}: {error}')
    return tuple(out)


PINS = load()
