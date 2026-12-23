#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Secure Boot with SexOS's own keys: the signed system starts, nothing else does.

Real QEMU boots under OVMF with Secure Boot on and only our PK, KEK and db enrolled
(tools/sexos_secureboot.py makes throwaway keys for the run). One GPT disk per case, its
ESP holding a copy of TREE (an ISO root, or any tree with a Limine menu and kernel):

- signed:   signed with our db, menu locked -> Limine runs and the kernel starts.
- unsigned: Limine as shipped -> the firmware refuses to run it.
- stranger: signed with another db key -> the firmware refuses it.
- menu:     signed, then one byte of the menu changed -> Limine refuses the menu.
- kernel:   signed, then the kernel changed -> Limine refuses the kernel.

  scripts/secureboot_gate.py --tree iso_root --out target/secureboot-gate [--kernel-line REGEX]

Needs qemu-system-x86_64, OVMF (OVMF_CODE_4M.secboot.fd), sgdisk, mtools, sbsigntool,
efitools, openssl and virt-fw-vars (pip install virt-firmware), and limine/limine built.
"""
import argparse, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import sexos_secureboot as sb  # noqa: E402

CODE = os.environ.get('SEXOS_UEFI_SECBOOT_CODE', '/usr/share/OVMF/OVMF_CODE_4M.secboot.fd')
VARS = os.environ.get('SEXOS_UEFI_VARS', '/usr/share/OVMF/OVMF_VARS_4M.fd')
MIB = 1024 * 1024
# Limine's own words (v7.13): anything it prints, and its two refusals.
LIMINE_SEEN = re.compile(r'(?i)limine|PANIC:')
MENU_REFUSED = re.compile(r'CHECKSUM MISMATCH FOR CONFIG FILE')
# OVMF's words when Secure Boot refuses a loader.
FIRMWARE_REFUSED = re.compile(r'failed to load .*Access Denied')
FILE_REFUSED = re.compile(r'Blake2b hash for URI `boot:///\S+` does not match')


def sh(*cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


ANSI = re.compile(r'\x1b\[[0-9;=?]*[A-Za-z]')


def plain(raw: str) -> str:
    """Serial text without the firmware's and Limine's cursor moves (they draw a character
    at a time); a move to a new row becomes a line break."""
    raw = re.sub(r'\x1b\[\d+;01H', '\n', raw)
    return ANSI.sub('', raw)


def boot(disk: Path, vars_fd: Path, log: Path, seconds: int, want=None):
    """Boots the disk; returns the serial text once `want` shows or time runs out."""
    v = log.with_suffix('.vars.fd')
    shutil.copyfile(vars_fd, v)
    cmd = ['qemu-system-x86_64', '-machine', 'q35,smm=on', '-m', '2048', '-nographic', '-no-reboot',
           '-global', 'driver=cfi.pflash01,property=secure,value=on',
           '-drive', f'if=pflash,format=raw,unit=0,readonly=on,file={CODE}',
           '-drive', f'if=pflash,format=raw,unit=1,file={v}',
           '-drive', f'if=none,id=d0,format=raw,file={disk}', '-device', 'virtio-blk-pci,drive=d0,bootindex=1',
           '-serial', f'file:{log}', '-monitor', 'none', '-display', 'none', '-net', 'none']
    # A runner can have /dev/kvm that its user may not open; QEMU then exits at once.
    if os.access('/dev/kvm', os.R_OK | os.W_OK):
        cmd[1:1] = ['-enable-kvm', '-cpu', 'host']
    err = open(log.with_suffix('.qemu.txt'), 'w')
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err)
    end = time.time() + seconds
    text = ''
    try:
        while time.time() < end and p.poll() is None:
            time.sleep(1)
            text = plain(log.read_text(errors='replace')) if log.exists() else ''
            if want and re.search(want, text):
                break
    finally:
        p.kill(); p.wait(); err.close()
    return plain(log.read_text(errors='replace')) if log.exists() else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--kernel-line', default=r'init: Found \d+ Limine modules',
                    help='a line the kernel prints on serial soon after it starts')
    ap.add_argument('--seconds', type=int, default=60)
    ap.add_argument('--keep', action='store_true', help='keep each case\'s tree and disk')
    ap.add_argument('--limine', type=Path, default=ROOT / 'limine/limine')
    a = ap.parse_args()
    out = a.out.resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    keys, stranger = out / 'keys', out / 'stranger'
    sb.keygen(keys, 2048, 'SexOS gate')
    sb.keygen(stranger, 2048, 'Stranger')
    vars_fd = out / 'vars.fd'
    sb.make_vars(keys, Path(VARS), vars_fd)

    src = a.tree.resolve()
    menu_rel = sb.find_menu(src).relative_to(src)
    loader = ROOT / 'limine/BOOTX64.EFI'

    menu_text = sb.find_menu(src).read_text()
    named = {m.group(2).split('#', 1)[0][len('boot:///'):] for line in menu_text.splitlines()
             if (m := sb.PATH_KEYS.match(line)) and m.group(2).startswith('boot:///')}

    def tree(name):
        """The menu and only the files it names (an ISO root also holds every program)."""
        t = out / name / 'tree'
        for rel in sorted(named | {str(menu_rel)}):
            (t / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, t / rel)
        (t / 'EFI/BOOT').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / sb.LOADER if (src / sb.LOADER).is_file() else loader, t / sb.LOADER)
        menu = t / menu_rel
        # The gate wants the kernel at once and its log on serial.
        text = re.sub(r'(?im)^\s*TIMEOUT\s*[=:].*$', 'TIMEOUT=0', menu.read_text())
        if not re.search(r'(?im)^\s*SERIAL\s*[=:]\s*yes', text):
            text = 'SERIAL=yes\n' + text
        menu.write_text(text)
        return t

    kernel_uri = re.search(r'(?im)^\s*KERNEL_PATH\s*[=:]\s*boot:///(\S+?)(#\S*)?\s*$', sb.find_menu(src).read_text())
    if not kernel_uri:
        print('secureboot_gate: the menu names no boot:/// kernel', file=sys.stderr)
        return 1
    kernel_rel = kernel_uri.group(1)

    cases = {}
    t = tree('signed'); sb.sign(t, keys, a.limine); cases['signed'] = t
    t = tree('unsigned'); cases['unsigned'] = t
    t = tree('stranger'); sb.sign(t, stranger, a.limine); cases['stranger'] = t
    t = tree('menu'); sb.sign(t, keys, a.limine)
    m = t / menu_rel; m.write_text(m.read_text().replace('TIMEOUT=0', 'TIMEOUT=1', 1)); cases['menu'] = t
    t = tree('kernel'); sb.sign(t, keys, a.limine)
    with open(t / kernel_rel, 'ab') as f:
        f.write(b'\0')
    cases['kernel'] = t

    results = {}
    for name, t in cases.items():
        disk = out / name / 'disk.img'
        sb.esp_disk(t, disk)
        log = out / name / 'serial.log'
        want = {'signed': a.kernel_line, 'unsigned': FIRMWARE_REFUSED.pattern, 'stranger': FIRMWARE_REFUSED.pattern,
                'menu': MENU_REFUSED.pattern, 'kernel': FILE_REFUSED.pattern}[name]
        text = boot(disk, vars_fd, log, a.seconds, want)
        limine = bool(LIMINE_SEEN.search(text))
        kernel = bool(re.search(a.kernel_line, text)) and limine
        if name == 'signed':
            kernel = kernel and not FILE_REFUSED.search(text) and not MENU_REFUSED.search(text)
            ok, why = kernel, 'kernel started' if kernel else 'kernel never started'
        elif name in ('unsigned', 'stranger'):
            ok = not limine and bool(FIRMWARE_REFUSED.search(text))
            why = 'firmware refused Limine' if ok else 'Limine ran without our signature'
        elif name == 'menu':
            ok = bool(MENU_REFUSED.search(text)) and not re.search(a.kernel_line, text)
            why = 'Limine refused the changed menu' if ok else 'changed menu was not refused'
        else:
            ok = bool(FILE_REFUSED.search(text))
            why = 'Limine refused the changed kernel' if ok else 'changed kernel was not refused'
        results[name] = ok
        print(f'secureboot_gate: {name:9} {"PASS" if ok else "FAIL"}  {why}')
        if not ok:
            tail = '\n'.join(text.strip().splitlines()[-15:])
            print(f'--- {name} serial (last lines) ---\n{tail}\n---')
            qemu = log.with_suffix('.qemu.txt')
            if qemu.exists() and qemu.read_text(errors='replace').strip():
                print(f'--- {name} qemu ---\n{qemu.read_text(errors="replace").strip()}\n---')
        if not a.keep:
            shutil.rmtree(out / name / 'tree', ignore_errors=True)
            disk.unlink(missing_ok=True)
    good = all(results.values())
    print(f'secureboot_gate: {"PASS" if good else "FAIL"} ({sum(results.values())}/{len(results)})')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
