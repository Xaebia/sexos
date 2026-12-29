#!/usr/bin/env python3
"""The machine's second NVMe drive: its files under /media, and not one byte written to it.

The drive has a GPT with one ext4 partition made by Linux, unmounted badly: the last
change is only in its journal. SexOS must find the volume by itself, show the file as the
journal has it (replayed in memory), refuse to write, make a folder, rename or remove, and
leave the drive's image byte for byte as it was. After the machine slept and woke, a file
nobody has read yet must still come from the drive."""
import argparse, hashlib, os, shutil, struct, subprocess, time, uuid, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = {' ': 'spc', '/': 'slash', '.': 'dot', '-': 'minus'}
SECTOR, FIRST, SECTORS = 512, 2048, 64 * 2048


def gpt(f, total):
    """A protective MBR and both GPT headers, one Linux partition."""
    entry = uuid.UUID('0fc63daf-8483-4772-8e79-3d69d8477de4').bytes_le + uuid.UUID(int=1).bytes_le
    entry += struct.pack('<QQQ', FIRST, FIRST + SECTORS - 1, 0) + 'games'.encode('utf-16le').ljust(72, b'\0')
    table = entry.ljust(128 * 128, b'\0')

    def header(here, other, entries):
        h = struct.pack('<8sIIIIQQQQ16sQIII', b'EFI PART', 0x10000, 92, 0, 0, here, other, 34, total - 34,
                        uuid.UUID(int=2).bytes_le, entries, 128, 128, zlib.crc32(table))
        return (h[:16] + struct.pack('<I', zlib.crc32(h)) + h[20:]).ljust(SECTOR, b'\0')
    f.seek(446)
    f.write(struct.pack('<B3sB3sII', 0, b'\0\2\0', 0xEE, b'\xff\xff\xff', 1, total - 1).ljust(64, b'\0') + b'\x55\xaa')
    f.write(header(1, total - 1, 2) + table)
    f.seek((total - 33) * SECTOR)
    f.write(table + header(total - 1, 1, total - 33))


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--iso', required=True, type=Path)
    p.add_argument('--source-disk', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--resolution', default='1280x800')
    a = p.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    disk = a.out / 'nvme.img'
    shutil.copyfile(a.source_disk, disk)
    with disk.open('r+b') as f:
        f.truncate(1024 ** 3)

    seed, part, second = a.out / 'seed', a.out / 'ext4.img', a.out / 'second.img'
    (seed / 'Games').mkdir(parents=True)
    (seed / 'linux.txt').write_bytes(b'written by linux\n')
    (seed / 'later.txt').write_bytes(b'read after sleep\n')
    (seed / 'journalled.txt').write_bytes(b'o' * 4096)
    (seed / 'Games' / 'big.bin').write_bytes(os.urandom(9_000_000))
    subprocess.run(['truncate', '-s', str(SECTORS * SECTOR), str(part)], check=True)
    subprocess.run(['mkfs.ext4', '-q', '-F', '-b', '4096', '-L', 'GAMES', '-d', str(seed), str(part)], check=True)
    blk = subprocess.run(['debugfs', '-R', 'bmap /journalled.txt 0', str(part)], capture_output=True, text=True).stdout.strip()
    (a.out / 'new.blk').write_bytes((b'from the journal\n' + b' ' * 4079) * 2)
    (a.out / 'jcmd').write_text(f'jo -c\njw -b {blk} {a.out / "new.blk"}\njc\n')
    subprocess.run(['debugfs', '-w', '-f', str(a.out / 'jcmd'), str(part)], capture_output=True, check=True)
    assert 'needs_recovery' in subprocess.run(['dumpe2fs', '-h', str(part)], capture_output=True, text=True).stdout
    total = FIRST + SECTORS + 2048
    with second.open('wb') as f:
        f.truncate(total * SECTOR)
        gpt(f, total)
        f.seek(FIRST * SECTOR)
        f.write(part.read_bytes())
    before = sha(second)

    os.environ['SEXOS_GATE_DEVICES'] = f'-drive if=none,id=second,file={second},format=raw -device nvme,serial=SECOND,drive=second'
    os.environ.setdefault('SEXOS_GATE_BOUND', '600')
    from quil_autosave_gate import boot
    from quil_workflow_gate import palette_commands, palette_select
    g = boot(a.iso, disk, a.out, 'second', a.resolution)
    t, q = g['text'], g['q']

    def expect(line, pattern, timeout=60):
        s = len(t())
        g['focus'](153)
        time.sleep(.5)
        for k in line:
            if k.isupper():
                q.cmd('send-key', {'keys': [{'type': 'qcode', 'data': 'shift'}, {'type': 'qcode', 'data': k.lower()}], 'hold-time': 80})
            else:
                q.key(KEYS.get(k, k))
            time.sleep(.06)
        q.key('ret')
        return g['wait'](pattern, s, timeout)
    try:
        g['wait'](r'\[sexdrive\.nvme2\.partition\] index=0 first_lba=%d sectors=%d name=games' % (FIRST, SECTORS), 0, 120)
        g['wait'](r'\[files\.media\.mounted\] name=GAMES format=ext4 sectors=%d start=%d read_only=1' % (SECTORS, FIRST), 0, 120)
        g['wait'](r'\[app.private.retired\] target=41 ', 0, 120)
        time.sleep(2)
        expect('cat /media/GAMES/linux.txt', r'\[spindle.fs.cat\] written by linux')
        expect('cat /media/GAMES/journalled.txt', r'\[spindle.fs.cat\] from the journal')
        refused = r'\[spindle.fs.result\] kind=\d+ status=[1-9]'
        expect('write /media/GAMES/new.txt no', refused)
        expect('append /media/GAMES/linux.txt no', refused)
        expect('mkdir /media/GAMES/new', refused)
        expect('mv /media/GAMES/linux.txt /media/GAMES/moved.txt', refused)
        expect('rm /media/GAMES/linux.txt', refused)
        expect('cat /media/GAMES/linux.txt', r'\[spindle.fs.cat\] written by linux')
        # Sleep from the launcher, wake by the power button. The drive is set up again by
        # the first read after it.
        s = len(t())
        palette_select(g['key'], 'Sleep', palette_commands(ROOT))
        q.key('ret')
        g['wait'](r'\[sexdrive\.sleep\] disk=nvme asleep=1 flush=0x0', s, 60)
        time.sleep(3)
        s = len(t())
        q.cmd('system_powerdown')
        g['wait'](r'\[sexdrive\.sleep\] disk=nvme asleep=0 d0=1 ok=1', s, 60)
        q.key('esc')  # the launcher is still open
        time.sleep(2)
        s = len(t())
        expect('cat /media/GAMES/later.txt', r'\[spindle.fs.cat\] read after sleep')
        g['wait'](r'\[sexdrive\.nvme2\.up\] ', s, 5)
    finally:
        g['stop']()
    assert sha(second) == before, 'the second drive was written to'
    print('[gate.second_drive.result] PASS mounted=1 journal=in_memory writes_refused=5 slept=1 drive_unchanged=1')


if __name__ == '__main__':
    main()
