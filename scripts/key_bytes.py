#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Finds bytes the program loader refuses in code: WRPKRU (0F 01 EF), XRSTOR (0F AE /5,
memory form) and XRSTORS (0F C7 /3, memory form), at any offset, in the executable
segments of a program file (ELF) or the executable sections of an object file.

The same rule as sex_pdx::program_code::refused. A compiler can make them by chance,
for example `rol $0xf,%ebx` followed by `add %ebp,%edi` (c1 c3 0f 01 ef), or a
RIP-relative displacement that happens to hold them.

  key_bytes.py FILE...    prints each hit; exits 1 if any file has one
"""
import shutil
import subprocess, sys


def refused(b1, b2):
    reg, memory = (b2 >> 3) & 7, (b2 >> 6) != 3
    return (b1 == 0x01 and b2 == 0xEF) or (b1 == 0xAE and reg == 5 and memory) or (b1 == 0xC7 and reg == 3 and memory)


def hits(data):
    out = []
    limit = len(data) - 2
    find = data.find
    pos = find(b'\x0f', 0, limit)
    while pos != -1:
        b1, b2 = data[pos + 1], data[pos + 2]
        if ((b1 == 0x01 and b2 == 0xEF)
                or (b1 == 0xAE and (b2 & 0x38) == 0x28 and b2 < 0xC0)
                or (b1 == 0xC7 and (b2 & 0x38) == 0x18 and b2 < 0xC0)):
            out.append(pos)
        pos = find(b'\x0f', pos + 1, limit)
    return out


# llvm-readelf prints GNU readelf's layout; runners without LLVM have binutils' readelf.
READELF = shutil.which('llvm-readelf') or shutil.which('readelf') or 'llvm-readelf'


def ranges(path):
    """(name, file offset, size, address) of each executable piece."""
    data = open(path, 'rb').read(18)
    kind = int.from_bytes(data[16:18], 'little')
    if kind == 1:  # relocatable object: executable sections
        out = subprocess.run([READELF, '-SW', path], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if ']' not in line:
                continue
            parts = line.split(']', 1)[1].split()
            if len(parts) >= 7 and parts[1] == 'PROGBITS' and 'X' in parts[6]:
                yield parts[0], int(parts[3], 16), int(parts[4], 16), 0
    else:  # program: executable LOAD segments
        out = subprocess.run([READELF, '-lW', path], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0] == 'LOAD' and 'E' in parts[-2]:
                yield 'LOAD', int(parts[1], 16), int(parts[4], 16), int(parts[2], 16)


def scan(path, near=False):
    """(name, address) of each hit. With `near`, also the bytes around it as hex, the
    refused ones in brackets: the same at every layout means fixed code, which a new
    layout cannot move; a displacement holds other bytes each time."""
    data = open(path, 'rb').read()
    found = []
    for name, off, size, va in ranges(path):
        piece = data[off:off + size]
        for i in hits(piece):
            around = f'{piece[max(i - 8, 0):i].hex(" ")} [{piece[i:i + 3].hex(" ")}] {piece[i + 3:i + 11].hex(" ")}'.strip()
            found.append((name, va + i if va else i) + ((around,) if near else ()))
    return found


def main():
    bad = False
    for path in sys.argv[1:]:
        for name, at, around in scan(path, near=True):
            print(f'{path}: {name} {at:#x}  {around}')
            bad = True
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
