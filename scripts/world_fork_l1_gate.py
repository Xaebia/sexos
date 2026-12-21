#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Moonshot #4 L1: two persistent leaf worlds, COW isolation, switch, commit.

Boots a composed ISO in QEMU, types `spawn worldprobe 1` at Spindle, and checks
the `[worldsnapshot.fork|switch|drop]` and `[worldprobe...]` serial records of
the L1 pass (the same program runs the L0 pass first; that gate remains
`world_snapshot_gate.py`).
"""
import argparse, os, re, shutil, time
os.environ.setdefault("SEXOS_GATE_BOUND", "900")
from pathlib import Path
from install_program import install
from quil_autosave_gate import boot

ROOT = Path(__file__).resolve().parents[1]
INITIAL = 0x236296beed08ea47
BRANCH = [0xb122d7b1e412ab5b, 0x08d6deeaf81b59c6]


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
        g['wait'](r'\[worldprobe\.l1\.init\] digest=(0x[0-9a-f]+)', s0, 300)
        end = g['wait'](r'\[worldprobe\.l1\.done\] world=1 digest=(0x[0-9a-f]+)', s0, 300)
        text = t()[s0:s0 + end.end()]
        assert 'KERNEL PANIC' not in t() and '[worldprobe.fail]' not in text and '[worldprobe.fatal]' not in text, text[-2000:]
        enters = re.findall(r'\[worldprobe\.enter\] world=(\d+) digest=(0x[0-9a-f]+) reset=(\d+)', text)
        assert [(int(w), int(d, 16), int(r)) for w, d, r in enters] == [(0, INITIAL, 1), (1, INITIAL, 1)], enters
        branches = re.findall(r'\[worldprobe\.branch\] world=(\d+) digest=(0x[0-9a-f]+)', text)
        assert [(int(w), int(d, 16)) for w, d in branches] == list(enumerate(BRANCH)), branches
        resumes = re.findall(r'\[worldprobe\.resume\] world=(\d+) digest=(0x[0-9a-f]+)', text)
        assert [(int(w), int(d, 16)) for w, d in resumes] == list(enumerate(BRANCH)), resumes
        assert int(end.group(1), 16) == BRANCH[1]
        forks = re.findall(r'\[worldsnapshot\.fork\] pd=(\d+) task=\d+ leaf=(0x[0-9a-f]+) present=(\d+) armed=(\d+) worlds=(\d+) tracked=(\d+) forks=(\d+) lent=(\d+)', text)
        assert len(forks) == 1 and forks[0][0] == '1025' and forks[0][4] == '2' and int(forks[0][2]) > 0 and int(forks[0][3]) > 0 and int(forks[0][5]) > 0 and forks[0][6] == '1', forks
        switches = re.findall(r'\[worldsnapshot\.switch\] pd=\d+ task=\d+ from=(\d+) to=(\d+) switches=(\d+) leaf=', text)
        assert [(int(a), int(b), int(c)) for a, b, c in switches] == [(0, 1, 1), (1, 0, 2), (0, 1, 3)], switches
        drops = re.findall(r'\[worldsnapshot\.drop\] pd=\d+ world=(\d+) commits=(\d+) forks=(\d+) switches=(\d+) cow_faults=(\d+) cow_bytes=(\d+) freed_frames=(\d+) armed_on_commit=(\d+) lent=(\d+)', text)
        assert len(drops) == 1, drops
        world, commits, nforks, nsw, faults, cow_bytes, freed, armed, lent = map(int, drops[0])
        assert (world, commits, nforks, nsw) == (1, 1, 1, 3), drops[0]
        assert faults > 0 and cow_bytes == faults * 4096 and freed > 0, drops[0]
        print({'ok': True, 'initial': hex(INITIAL), 'branches': [hex(x) for x in BRANCH],
               'fork': forks[0], 'switches': switches, 'drop': drops[0]})
    finally:
        g['stop']()


if __name__ == '__main__':
    main()
