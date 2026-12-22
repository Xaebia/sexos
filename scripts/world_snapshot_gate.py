#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Moonshot #4 L0: one pure Program record snapshots, COW-writes, restores and reruns.

The record does three deterministic branches from the same snapshot; the digests are
fixed host references (tests/worldprobe_digest.rs). Every branch must report reset=1,
the kernel must log one snapshot, two restores, one drop, and the final digest must be
branch 2. No device, clock, randomness or capability table entry is involved.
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
        end = g['wait'](r'\[worldprobe\.done\] digest=(0x[0-9a-f]+)', s0, 180)
        text = t()[s0:s0 + end.end()]  # wait_serial offsets are relative to its start
        assert 'KERNEL PANIC' not in t() and '[worldprobe.fail]' not in text and '[worldprobe.fatal]' not in text, text[-2000:]
        enters = re.findall(r'\[worldprobe\.enter\] tag=(\d+) digest=(0x[0-9a-f]+) reset=(\d+)', text)
        assert [(int(tag), int(dig,16), reset) for tag,dig,reset in enters] == [(0,INITIAL,'1'),(1,INITIAL,'1'),(2,INITIAL,'1')], enters
        branches = re.findall(r'\[worldprobe\.branch\] tag=(\d+) digest=(0x[0-9a-f]+)', text)
        assert [(int(tag), int(dig,16)) for tag,dig in branches] == list(enumerate(BRANCH)), branches
        assert int(end.group(1),16) == BRANCH[2]
        snap = re.findall(r'\[worldsnapshot\.snapshot\] pd=(\d+) task=\d+ leaf=(0x[0-9a-f]+) present=(\d+) armed=(\d+) tracked=(\d+) snapshot_total=(\d+)', text)
        assert len(snap) == 1 and snap[0][-1] == '1' and int(snap[0][4]) > 0 and int(snap[0][5]) > 0, snap
        restores = re.findall(r'\[worldsnapshot\.restore\] pd=(\d+) task=\d+ tag=(\d+) restores=(\d+) leaf=', text)
        assert [(int(a),int(b),int(c)) for a,b,c in restores] == [(int(snap[0][0]),1,1),(int(snap[0][0]),2,2)], restores
        drop = re.findall(r'\[worldsnapshot\.drop\] pd=\d+ commits=(\d+) snapshots=(\d+) restores=(\d+) cow_faults=(\d+) cow_bytes=(\d+)', text)
        assert len(drop) == 1, drop
        commits, snaps, rest, faults, cow_bytes = map(int, drop[0])
        assert (commits, snaps, rest) == (1,1,2) and faults > 0 and cow_bytes == faults*4096, drop
        assert len(re.findall(r'\[worldsnapshot\.cow\]', text)) <= faults
        print({'ok': True, 'initial': hex(INITIAL), 'branches': [hex(x) for x in BRANCH],
               'snapshot': snap[0], 'restores': restores, 'drop': drop[0]})
    finally:
        g['stop']()

if __name__ == '__main__':
    main()
