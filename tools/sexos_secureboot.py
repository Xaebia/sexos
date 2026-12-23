#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""SexOS's own UEFI Secure Boot keys, and a boot tree signed with them.

  tools/sexos_secureboot.py keygen KEYDIR [--bits 2048] [--name "SexOS"]
  tools/sexos_secureboot.py sign TREE --keys KEYDIR [--limine limine/limine]
  tools/sexos_secureboot.py vars --keys KEYDIR --template OVMF_VARS.fd --out VARS.fd
  tools/sexos_secureboot.py usb --root iso_root --out sexos-usb.img [--keys KEYDIR]

keygen  makes PK, KEK and db: a private key and certificate each (`*.key`, `*.crt`), the
        certificate in DER (`*.cer`, what most firmware setup screens take from a USB
        stick), as an EFI signature list (`*.esl`) and as a signed update (`*.auth`, what
        KeyTool and `efi-updatevar` take in Setup Mode). `GUID` is the owner of all three.
        The private keys never leave KEYDIR; keep it off the machine you sign for.

sign    locks and signs a boot tree (an ISO root, a slot image's tree or an ESP):
        1. every `boot:///` file the Limine menu names gets its BLAKE2B hash appended
           (`path#hash`), so Limine refuses a kernel or module that changed;
        2. the menu turns its editor off (`EDITOR_ENABLED=no`), so nobody types a new path
           at the boot screen;
        3. the menu's own BLAKE2B is enrolled into Limine's EFI program
           (`limine enroll-config`), so a changed menu is refused too;
        4. that program is signed with db (`sbsign`), so the firmware runs it only while
           our db certificate is enrolled.
        The tree's menu is `limine.cfg` (or `boot/limine/limine.cfg`, `EFI/BOOT/LIMINE.CFG`)
        and its program `EFI/BOOT/BOOTX64.EFI`. Both are rewritten in place.

vars    writes an OVMF variable store with our PK, KEK and db and Secure Boot on, for QEMU
        gates (needs `virt-fw-vars` from the virt-firmware Python package).

usb     writes a USB stick image (GPT, one EFI System partition) holding the whole ISO root:
        the live system with its installer, booting on UEFI. With --keys the copy on the
        stick is signed and locked first (`sign`); the ISO root itself is left alone.
        Write it with `dd` or any USB imager.

RSA 2048 is the default because it is the size every UEFI firmware verifies; the x17's
Dell firmware has not been tried with 3072 or 4096 yet (pass --bits to try). This is the
one place SexOS uses RSA: the UEFI signature format is not ours to choose (CNSA 2.0
applies where we control the protocol).
"""
import argparse, hashlib, os, re, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ('PK', 'KEK', 'db')
# Which key signs each variable's update: PK signs itself and KEK, KEK signs db.
SIGNER = {'PK': 'PK', 'KEK': 'PK', 'db': 'KEK'}
MENUS = ('limine.cfg', 'boot/limine/limine.cfg', 'boot/limine.cfg', 'limine/limine.cfg', 'EFI/BOOT/LIMINE.CFG')
LOADER = 'EFI/BOOT/BOOTX64.EFI'
MICROSOFT_OWNER = '77fa9abd-0359-4d32-bd60-28f4e78f784b'


class SignError(Exception):
    pass


def run(*cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SignError(f'{cmd[0]} failed: {(r.stderr or r.stdout).strip()}')
    return r.stdout


def need(tool, package):
    if not shutil.which(tool):
        raise SignError(f'{tool} not found (apt install {package})')


def keygen(keydir: Path, bits: int, name: str):
    need('openssl', 'openssl'); need('cert-to-efi-sig-list', 'efitools'); need('sign-efi-sig-list', 'efitools')
    keydir.mkdir(parents=True, exist_ok=True)
    os.chmod(keydir, 0o700)
    if any((keydir / f'{k}.key').exists() for k in KEYS):
        raise SignError(f'{keydir} already holds keys; refusing to overwrite them')
    owner = str(uuid.uuid4())
    (keydir / 'GUID').write_text(owner + '\n')
    for k in KEYS:
        key, crt = keydir / f'{k}.key', keydir / f'{k}.crt'
        run('openssl', 'req', '-new', '-x509', '-newkey', f'rsa:{bits}', '-sha256', '-days', '7300', '-nodes',
            '-subj', f'/CN={name} {k}/', '-keyout', key, '-out', crt)
        os.chmod(key, 0o600)
        run('openssl', 'x509', '-in', crt, '-outform', 'DER', '-out', keydir / f'{k}.cer')
        run('cert-to-efi-sig-list', '-g', owner, crt, keydir / f'{k}.esl')
    for k in KEYS:
        s = SIGNER[k]
        run('sign-efi-sig-list', '-g', owner, '-k', keydir / f'{s}.key', '-c', keydir / f'{s}.crt',
            k, keydir / f'{k}.esl', keydir / f'{k}.auth')
    # An empty PK update signed by PK: puts the firmware back in Setup Mode (undo).
    empty = keydir / 'noPK.esl'
    empty.write_bytes(b'')
    run('sign-efi-sig-list', '-g', owner, '-k', keydir / 'PK.key', '-c', keydir / 'PK.crt', 'PK', empty, keydir / 'noPK.auth')
    print(f'keys in {keydir} (owner {owner})')


def b2(path: Path) -> str:
    h = hashlib.blake2b()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_menu(tree: Path) -> Path:
    for m in MENUS:
        if (tree / m).is_file():
            return tree / m
    raise SignError(f'no Limine menu in {tree} (looked for {", ".join(MENUS)})')


PATH_KEYS = re.compile(r'^(\s*(?:KERNEL_PATH|MODULE_PATH|PATH|IMAGE_PATH|DTB_PATH|INTERFACE_BRANDING_PATH|'
                       r'WALLPAPER_PATH|FONT_PATH|TERM_WALLPAPER|TERM_FONT|BACKGROUND_PATH)\s*[=:]\s*)(\S+)(.*)$', re.I)


def lock_menu(text: str, tree: Path) -> str:
    """Every boot:/// path gets its file's hash; the editor goes off. A path whose file is
    not in the tree (another partition's, `boot(N):` or `guid(...)`) stops the signing:
    Limine could not check it, so it must not be in a locked menu."""
    out, editor = [], False
    for line in text.splitlines():
        if re.match(r'^\s*EDITOR_ENABLED\s*[=:]', line, re.I):
            line, editor = 'EDITOR_ENABLED=no', True
        m = PATH_KEYS.match(line)
        if m:
            uri = m.group(2).split('#', 1)[0]
            if not uri.startswith('boot:///'):
                raise SignError(f'menu names {uri}, which is not in this tree; a signed menu can only name its own files')
            f = tree / uri[len('boot:///'):]
            if not f.is_file():
                raise SignError(f'menu names {uri} but {f} is missing')
            line = f'{m.group(1)}{uri}#{b2(f)}{m.group(3)}'
        out.append(line)
    if not editor:
        out.insert(0, 'EDITOR_ENABLED=no')
    return '\n'.join(out) + '\n'


def sign(tree: Path, keydir: Path, limine: Path):
    need('sbsign', 'sbsigntool')
    if not limine.is_file():
        raise SignError(f'{limine} missing (make -C limine limine)')
    menu = find_menu(tree)
    loader = tree / LOADER
    if not loader.is_file():
        raise SignError(f'{loader} missing')
    menu.write_text(lock_menu(menu.read_text(), tree))
    run(limine, 'enroll-config', loader, b2(menu))
    with tempfile.TemporaryDirectory() as t:
        signed = Path(t) / 'BOOTX64.EFI'
        run('sbsign', '--key', keydir / 'db.key', '--cert', keydir / 'db.crt', '--output', signed, loader)
        shutil.copyfile(signed, loader)
    if shutil.which('sbverify'):
        run('sbverify', '--cert', keydir / 'db.crt', loader)
    print(f'signed {loader.relative_to(tree)}; menu {menu.relative_to(tree)} locked ({b2(menu)[:16]}...)')


MIB = 1024 * 1024


def esp_disk(tree: Path, disk: Path):
    """A GPT disk whose only partition is an EFI System partition holding the tree."""
    for t, pkg in (('sgdisk', 'gdisk'), ('mformat', 'mtools'), ('mcopy', 'mtools')):
        need(t, pkg)
    size = sum(f.stat().st_size for f in tree.rglob('*') if f.is_file())
    mib = max(64, (size * 5 // 4) // MIB + 32)
    disk.unlink(missing_ok=True)
    with open(disk, 'wb') as f:
        f.truncate(mib * MIB)
    run('sgdisk', '-n', '1:2048:0', '-t', '1:ef00', '-c', '1:SEXOS', disk)
    part = f'{disk}@@{MIB}'
    run('mformat', '-i', part, '-F', '-v', 'SEXOS', '::')
    for item in sorted(tree.iterdir()):
        run('mcopy', '-i', part, '-s', '-Q', item, '::/')


def usb(root: Path, out: Path, keydir, limine: Path):
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        tree = Path(t) / 'tree'
        shutil.copytree(root, tree)
        loader = tree / LOADER
        if not loader.is_file():
            loader.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(limine.parent / 'BOOTX64.EFI', loader)
        if keydir:
            sign(tree, keydir, limine)
        esp_disk(tree, out)
    print(f'{out} ({out.stat().st_size // MIB} MiB{", signed" if keydir else ""})')


def make_vars(keydir: Path, template: Path, out: Path):
    need('virt-fw-vars', 'pip install virt-firmware')
    owner = (keydir / 'GUID').read_text().strip()
    run('virt-fw-vars', '--input', template, '--output', out, '--set-pk', owner, keydir / 'PK.crt',
        '--add-kek', owner, keydir / 'KEK.crt', '--add-db', owner, keydir / 'db.crt', '--secure-boot')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('keygen'); k.add_argument('keydir', type=Path)
    k.add_argument('--bits', type=int, default=2048, choices=(2048, 3072, 4096)); k.add_argument('--name', default='SexOS')
    s = sub.add_parser('sign'); s.add_argument('tree', type=Path); s.add_argument('--keys', type=Path, required=True)
    s.add_argument('--limine', type=Path, default=ROOT / 'limine/limine')
    v = sub.add_parser('vars'); v.add_argument('--keys', type=Path, required=True)
    v.add_argument('--template', type=Path, required=True); v.add_argument('--out', type=Path, required=True)
    u = sub.add_parser('usb'); u.add_argument('--root', type=Path, default=ROOT / 'iso_root')
    u.add_argument('--out', type=Path, required=True); u.add_argument('--keys', type=Path)
    u.add_argument('--limine', type=Path, default=ROOT / 'limine/limine')
    a = p.parse_args(argv)
    try:
        if a.cmd == 'keygen':
            keygen(a.keydir, a.bits, a.name)
        elif a.cmd == 'sign':
            sign(a.tree, a.keys, a.limine)
        elif a.cmd == 'usb':
            a.out.parent.mkdir(parents=True, exist_ok=True)
            usb(a.root, a.out.resolve(), a.keys, a.limine)
        else:
            make_vars(a.keys, a.template, a.out)
    except SignError as e:
        print(f'sexos_secureboot: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
