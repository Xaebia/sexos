#!/usr/bin/env python3
"""A long read from the second drive goes straight into the asking program's memory.

The drive holds the btrfs volume of tests/volumes/btrfs.sparse, written by Linux. Behind
QEMU's Intel IOMMU, `elopetest` reads a file that lies in 300 pieces in one go. The bytes
must match the same file read in short pieces (the ordinary way), no device may reach memory
it wasn't lent, and the drive's image must stay as it was. Then the drive stops answering
in the middle of the same read: SexDrive must restart it and still deliver the right bytes. Files whose bytes are not on the
disk as they are (compressed, holes, inline): tests/volumes_btrfs.rs."""
import argparse, os, re, shutil, struct, time
from pathlib import Path
from install_program import install
from second_drive_gate import sha

ROOT = Path(__file__).resolve().parents[1]
KEYS = {' ': 'spc', '/': 'slash', '.': 'dot'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--iso', required=True, type=Path)
    p.add_argument('--source-disk', required=True, type=Path)
    p.add_argument('--program', default=ROOT / 'iso_root/programs/elopetest', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--resolution', default='1280x800')
    a = p.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    disk, second = a.out / 'nvme.img', a.out / 'second.img'
    shutil.copyfile(a.source_disk, disk)
    install(disk, [('elopetest', a.program.read_bytes())])

    packed = (ROOT / 'tests/volumes/btrfs.sparse').read_bytes()
    assert packed[:8] == b'SXSPARSE'
    with second.open('wb') as f:
        f.truncate(struct.unpack_from('<Q', packed, 8)[0] * 512)
        for at in range(16, len(packed), 520):
            f.seek(struct.unpack_from('<Q', packed, at)[0] * 512)
            f.write(packed[at + 8:at + 520])
    before = sha(second)

    os.environ['SEXOS_GATE_DEVICES'] = f'-drive if=none,id=second,file={second},format=raw -device nvme,serial=SECOND,drive=second'
    os.environ['SEXOS_GATE_IOMMU'] = '-device intel-iommu,aw-bits=48'
    os.environ['SEXOS_GATE_MEMORY'] = '1G'
    os.environ.setdefault('SEXOS_GATE_BOUND', '600')
    from quil_autosave_gate import boot
    g = boot(a.iso, disk, a.out, 'direct', a.resolution)
    t, q = g['text'], g['q']

    def rate(bytes_a_second):
        q.cmd('block_set_io_throttle', {'device': 'second', 'bps': 0, 'bps_rd': bytes_a_second, 'bps_wr': 0, 'iops': 0, 'iops_rd': 0, 'iops_wr': 0})

    def drive(path, stall=False):
        """Runs elopetest on `path`; what the log said until it was done. `stall`: the drive
        answers nothing until SexDrive has given up on it once."""
        if stall:
            rate(100)
        s = len(t())
        g['focus'](153)
        time.sleep(.5)
        for k in f'run elopetest @/media/GAMES/{path}':
            shifted = '2' if k == '@' else k.lower() if k.isupper() else None
            if shifted:
                q.cmd('send-key', {'keys': [{'type': 'qcode', 'data': 'shift'}, {'type': 'qcode', 'data': shifted}], 'hold-time': 80})
            else:
                q.key(KEYS.get(k, k))
            time.sleep(.06)
        q.key('ret')
        if stall:
            g['wait'](r'\[sexdrive\.nvme2\.\w+\.err\] reason=timeout .* stopped=1 resets=1', s, 90)
            rate(0)
        g['wait'](r'\[elopetest\] drive kib=\d+ long_ms=\d+ short_ms=\d+ same=1 result=pass', s, 90)
        g['wait'](r'\[elopetest\] stopped step=stat', s, 30)
        return t()[s:]
    try:
        g['wait'](r'\[files\.media\.mounted\] name=GAMES format=btrfs .*read_only=1', 0, 120)
        g['wait'](r'\[app.private.retired\] target=41 ', 0, 120)
        time.sleep(2)
        pieces = re.search(r'\[files\.direct\.volume\] reads=1 bytes=1228800 runs=(\d+) ', drive('plain/frag.bin'))
        assert pieces and int(pieces[1]) > 100, 'the file did not come straight from the drive'
        drive('plain/frag.bin', stall=True)
        faults = [line for line in re.findall(r'\[iommu\.fault\][^\n]*', t()) if 'owner_pd=selftest' not in line]
        assert not faults, faults[:3]
    finally:
        g['stop']()
    assert sha(second) == before, 'the second drive was written to'
    print(f'[gate.second_drive_direct.result] PASS runs={pieces[1]} restarted=1 drive_unchanged=1')


if __name__ == '__main__':
    main()
