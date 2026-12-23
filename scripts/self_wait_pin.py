#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Add or check self-wait pins without hand-editing hashes.

  python3 scripts/self_wait_pin.py check
      list every pinned source whose current text has no pin, each with the
      exact `add` command to run after reviewing the change (exit 1 if any)
  python3 scripts/self_wait_pin.py add KIND PATH "why it is safe"
      compute the fingerprint of PATH as check_self_wait.py does and write one
      pin file scripts/self_wait_pins.d/KIND-HASH.py holding `# why, DATE` and
      `PIN = (KIND, PATH, digest)`. KIND is timed, observer or acpi (acpi pins
      servers/sexacpi/src/main.rs and crates/sex-pdx/src/power.rs together;
      PATH is ignored, pass -). Re-running with the same digest does nothing.

Each pin is its own file, so two branches that each add a pin never conflict. A pin is a review receipt: run `add` only after reading the
change and confirming the wait shape is unchanged.
"""
import datetime
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import check_self_wait as gate  # noqa: E402
import shell_source  # noqa: E402

import self_wait_pins  # noqa: E402

PIN_DIR = self_wait_pins.DIR
ACPI = gate.ACPI_AUX_SOURCES


def digest(kind, name, root=ROOT):
    if kind == 'acpi':
        return tuple(hashlib.sha256((root / n).read_bytes()).hexdigest() for n in ACPI)
    data = (root / name).read_bytes()
    if kind == 'timed' and name in gate.MODELLED_SOURCES:
        raise SystemExit(f'{name} is checked against tests/model_scheduler_wait.rs, not pinned')
    if kind == 'observer' and name == shell_source.MAIN:
        data = shell_source.flat(root).encode()
    return gate.wait_fingerprint(name, data)


def rows():
    return [tuple(r) for r in gate._pin_rows()]


def stale(root=ROOT):
    """(kind, path) of every pinned source whose current fingerprint is not pinned."""
    have, out = set(rows()), []
    for kind in ('timed', 'observer'):
        for name in sorted({p for k, p, _ in have if k == kind}):
            if not (root / name).is_file():
                continue
            if kind == 'timed' and name in gate.MODELLED_SOURCES:
                continue
            if (kind, name, digest(kind, name, root)) not in have:
                out.append((kind, name))
    if ('acpi', *digest('acpi', '-', root)) not in have:
        out.append(('acpi', '-'))
    return out


def pin_file(kind, name, value, why):
    """(file name, text) of one pin file."""
    tup = ('acpi', *value) if kind == 'acpi' else (kind, name, value)
    why = ' '.join(why.split())
    key = hashlib.sha256(repr(tup).encode()).hexdigest()[:16]
    text = (f"# SPDX-License-Identifier: GPL-3.0-only\n# {why}, {datetime.date.today().isoformat()}\n"
            f"PIN = {tup!r}\n")
    return f'{kind}-{key}.py', text


def add(kind, name, why):
    if kind not in ('timed', 'observer', 'acpi'):
        raise SystemExit('KIND is timed, observer or acpi')
    if not why.strip():
        raise SystemExit('say why the change is safe (it is the review receipt)')
    value = digest(kind, name)
    key = ('acpi', *value) if kind == 'acpi' else (kind, name, value)
    if key in set(rows()):
        print('already pinned:', key)
        return
    fname, text = pin_file(kind, name, value, why)
    PIN_DIR.mkdir(exist_ok=True)
    (PIN_DIR / fname).write_text(text)
    print('pinned:', key, '->', PIN_DIR.relative_to(ROOT) / fname)


def main(argv):
    if argv[:1] == ['check'] and len(argv) == 1:
        bad = stale()
        for kind, name in bad:
            print(f'stale {kind} pin: {name}\n  after review: python3 scripts/self_wait_pin.py add {kind} {name} "why it is safe"')
        if not bad:
            print('every self-wait pin matches the tree')
        return 1 if bad else 0
    if argv[:1] == ['add'] and len(argv) == 4:
        add(*argv[1:])
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
