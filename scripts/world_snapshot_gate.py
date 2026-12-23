#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""One program record snapshots, rewinds, forks and commits (`apps/worldprobe`).

First three branches from one snapshot, each rewound to it; then two worlds that write the
same pages and switch back and forth. The digests are fixed references
(tests/worldprobe_digest.rs). The kernel's `[world]` lines must show each step, and the
record pool must be back at its starting size after both drops.
"""
import argparse, os, re, shutil, time
os.environ.setdefault("SEXOS_GATE_BOUND", "900")
from pathlib import Path
from install_program import install
from quil_autosave_gate import boot

ROOT = Path(__file__).resolve().parents[1]
INITIAL = 0x236296beed08ea47
BRANCH = [0xb122d7b1e412ab5b, 0x08d6deeaf81b59c6, 0x3220bc7afab1343e]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--iso', type=Path, required=True)
    p.add_argument('--source-disk', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resolution', default='1280x800')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    disk = a.out / 'nvme.img'
    shutil.copyfile(a.source_disk, disk)
    elf = (ROOT / 'iso_root/programs/worldprobe').read_bytes()
    assert elf[:4] == b'\x7fELF'
    install(disk, [('worldprobe', elf)])
    g = boot(a.iso, disk, a.out, 'worldprobe', a.resolution)
    t, q = g['text'], g['q']
    try:
        g['wait'](r'\[app.private.retired\] target=41 ', 0, 120)
        s0 = len(t())
        g['focus'](153)
        time.sleep(.5)
        for k in 'spawn worldprobe 1':
            q.key('spc' if k == ' ' else k); time.sleep(.05)
        q.key('ret')
        g['wait'](r'\[worldprobe\.init\] digest=(0x[0-9a-f]+)', s0, 120)
        end = g['wait'](r'\[worldprobe\.l1\.done\] world=1 digest=(0x[0-9a-f]+)', s0, 180)
        text = t()[s0:s0 + end.end()]  # wait_serial offsets are relative to its start
        assert 'KERNEL PANIC' not in t() and '[worldprobe.fail]' not in text and '[worldprobe.fatal]' not in text, text[-2000:]
        found = lambda kind, key: [(int(n), int(d, 16)) for n, d in
                                   re.findall(rf'\[worldprobe\.{kind}\] {key}=(\d+) digest=(0x[0-9a-f]+)', text)]
        assert found('enter', 'tag') == [(n, INITIAL) for n in range(3)], text[-2000:]
        assert found('branch', 'tag') == list(enumerate(BRANCH)), text[-2000:]
        assert found('enter', 'world') == [(0, INITIAL), (1, INITIAL)], text[-2000:]
        assert found('branch', 'world') == found('resume', 'world') == list(enumerate(BRANCH[:2])), text[-2000:]
        assert int(end.group(1), 16) == BRANCH[1]
        calls = [tuple(map(int, c)) for c in
                 re.findall(r'\[world\] pd=\d+ op=(\d+) arg=(\d+) status=0x[0-9a-f]+ copies=(\d+) pool_free=(\d+)', text)]
        # snapshot, two restores, drop; fork, three switches, drop.
        assert [c[:2] for c in calls] == [(0, 0), (1, 1), (1, 2), (2, 0), (3, 0), (4, 1), (4, 0), (4, 1), (2, 0)], calls
        assert calls[3][2] >= 9 and calls[8][2] >= 3, calls
        assert {calls[i][3] for i in (0, 1, 2, 3, 4, 8)} == {calls[0][3]}, calls
        print({'ok': True, 'calls': calls})
    finally:
        g['stop']()

if __name__ == '__main__':
    main()
