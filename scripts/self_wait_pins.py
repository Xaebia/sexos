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
import ast
from pathlib import Path

DIR = Path(__file__).resolve().with_name('self_wait_pins.d')

    ('observer', 'kernel/src/app_resources.rs', 'b3a941875178f967d8ab638117394d9208ce453246106a49b9f21db8446f9850'),  # watches(holder, client): a read of the watch table under the program table lock (no observer change; GPU memory loan), 2026-12-06, 2026-12-06
    ('timed', 'kernel/src/init.rs', 'fn-v1:d84f13ac54760bebbe8a0cc21f7d8242e0cc4b1b9fc71738903fff9fdb51a9c6'),  # GPU service joins boot routes (Files firmware read) and gets a service arena; no wait change, 2026-12-10
    ('observer', 'kernel/src/crash_log.rs', 'b0ce70258de17deee7621ffaab22043ba868e15ccf4fc86e913ca17073e56eae'),  # boot id reads RDRAND through asm instead of the intrinsic; same instruction, same CPUID guard, no wait or wake changed, 2026-12-18

    ('observer', 'servers/silk-shell/src/main.rs', 'wait-v2:d51a2850b21e23655598c70aac239b3a6db6868c6e21fa73a9f71c6307d9ad1e'),  # x17 rollup: #1306 proof switch removal deletes yield spins from proof-only code; live observer path unchanged, 2026-12-17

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
