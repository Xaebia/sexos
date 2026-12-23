#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The composed NVK Lean edition really is the 75-PD desktop with its Lite app set.

Reads a `scripts/compose_edition.py lean` output and checks the real limine.cfg
against the source model and spec/editions.toml.  This catches the easy stale
composition: optional-driver MODULE_PATH lines surviving, a program list drifting
from Lite, or the NVIDIA entry/firmware falling out.

    scripts/edition_lean_gate.py --root out/lean/iso_root
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compose_edition as ce  # noqa: E402
sys.path.insert(0, str(ROOT / 'tools' / 'moonshot-just-enough'))
import closure  # noqa: E402

OPTIONAL = {'denim', 'cufflinks', 'sexuvc', 'saddle'}
OPTIONAL_MODULES = {f'servers/{name}' for name in OPTIONAL}
EXPECTED_PDS = 75
EXPECTED_HANDOFFS = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path, help='composed lean iso_root')
    a = ap.parse_args()
    root = a.root.resolve()
    ed = ce.load()['lean']
    cfg_text = (root / 'limine.cfg').read_text()
    entries = closure.parse_limine_cfg(cfg_text)
    if 'SexOS with NVIDIA GPU' not in entries:
        sys.exit('[lean.edition] FAIL: no SexOS with NVIDIA GPU entry')

    for title, entry in entries.items():
        modules = {m.removeprefix('boot:///') for m in entry['modules']}
        bad = modules & OPTIONAL_MODULES
        if bad:
            sys.exit(f'[lean.edition] FAIL: entry {title!r} still starts optional drivers {sorted(bad)}')
    for name in OPTIONAL:
        if (root / 'servers' / name).exists():
            sys.exit(f'[lean.edition] FAIL: optional driver servers/{name} was copied into the edition')

    nv = set(entries['SexOS with NVIDIA GPU']['modules'])
    for need in ('boot:///servers/sexgpu-nv', 'boot:///firmware/NVGSP.PAK'):
        if need not in nv:
            sys.exit(f'[lean.edition] FAIL: NVIDIA entry lacks {need}')

    model = closure.Model(ROOT)
    pds = model.boot_set_from_modules(nv)
    handoffs = closure.expected_handoffs(model, pds)
    if len(pds) != EXPECTED_PDS:
        sys.exit(f'[lean.edition] FAIL: NVIDIA entry boot set is {len(pds)} PDs, expected {EXPECTED_PDS}')
    if len(handoffs) != EXPECTED_HANDOFFS:
        sys.exit(f'[lean.edition] FAIL: predicted handoffs is {len(handoffs)}, expected {EXPECTED_HANDOFFS}')
    if pds & OPTIONAL:
        sys.exit(f'[lean.edition] FAIL: optional PDs are still in the boot set: {sorted(pds & OPTIONAL)}')

    programs = {p.name for p in (root / 'programs').iterdir() if p.is_file()}
    if programs != set(ed['programs']):
        sys.exit('[lean.edition] FAIL: program set differs from spec/editions.toml [edition.lean]')
    if programs != set(ce.load()['ultralight']['programs']):
        sys.exit('[lean.edition] FAIL: program set drifted from Lean\'s Lite baseline')
    if 'tether' not in programs:
        sys.exit('[lean.edition] FAIL: tether must stay for remote use')
    print(f'[lean.edition] PASS pds={len(pds)} handoffs={len(handoffs)} programs={len(programs)} '
          f'entry={len(nv)} modules')


if __name__ == '__main__':
    main()
