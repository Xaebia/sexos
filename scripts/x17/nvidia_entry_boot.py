#!/usr/bin/env python3
"""Boots the "SexOS with NVIDIA GPU" entry of an ISO in QEMU and looks for a kernel panic.

QEMU has no NVIDIA GPU, so this proves only that the kernel and the services of that entry
come up: no other check starts it. v624 stopped there on the x17 with a slot collision.
The entry is chosen by rewriting the first lines of a copy's limine.cfg in place.
"""
import argparse, re, shutil, subprocess, sys, time
from pathlib import Path

TITLE = ':SexOS with NVIDIA GPU'
HEAD = b'TIMEOUT=1\nSERIAL=yes\n\n'

p = argparse.ArgumentParser()
p.add_argument('--iso', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seconds', type=int, default=90)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

menu = [l for l in (Path(__file__).resolve().parents[2] / 'limine.cfg').read_text().splitlines() if re.match(r':[^:]', l)]
pick = f'DEFAULT_ENTRY={menu.index(TITLE) + 1}\n'.encode().ljust(len(HEAD), b'\n')
assert len(pick) == len(HEAD), pick
iso, log = a.out / 'nvidia-entry.iso', a.out / 'nvidia-entry.log'
shutil.copyfile(a.iso, iso)
data = iso.read_bytes()
places = [m.start() for m in re.finditer(re.escape(HEAD), data)]
del data
if not places:
    sys.exit('limine.cfg not found in the ISO')
with iso.open('r+b') as f:
    for at in places:
        f.seek(at)
        f.write(pick)

log.unlink(missing_ok=True)
vm = subprocess.Popen(['qemu-system-x86_64', '-M', 'q35', '-m', '3G', '-smp', '2', '-cpu', 'max,+pku', '-cdrom', str(iso),
    '-serial', f'file:{log}', '-display', 'none', '-no-reboot'])
text, end = '', time.time() + a.seconds
try:
    while time.time() < end and vm.poll() is None:
        time.sleep(2)
        text = log.read_text(errors='replace') if log.exists() else ''
        if re.search(r'panicked at|KERNEL PANIC', text):
            time.sleep(2)
            break
finally:
    vm.kill()
    vm.wait()
    iso.unlink()
text = log.read_text(errors='replace') if log.exists() else ''
bad = [l for l in text.splitlines() if re.search(r'panicked at|KERNEL PANIC', l)]
gpu = 'sexgpu' in text or '[nvidia.' in text
print(f'[nvidia.entry.boot] lines={len(text.splitlines())} gpu_service={int(gpu)} panic={int(bool(bad))}')
print('\n'.join(bad[:10]) or '\n'.join(text.splitlines()[-5:]))
sys.exit(bool(bad))
