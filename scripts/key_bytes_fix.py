#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Takes the bytes the program loader refuses (scripts/key_bytes.py) out of a linked
program, where they sit in the distance of a call or jump.

  key_bytes_fix.py PROGRAM        rewrites PROGRAM in place; exits 0 when none are left

A big program has millions of `call` and `jmp` instructions, each with a 32-bit distance
to its target. A few of those distances hold WRPKRU or XRSTOR bytes by chance (in 60 MiB
of code, three or four). Linking again in another order moves them and makes as many new
ones, so for a program this size no order is clean.

The fix here keeps the layout: such a call goes to a five-byte `jmp TARGET` placed in a
block the program sets aside for it, so both distances are other numbers. The block is
the symbol `sexos_key_stubs` up to `sexos_key_stubs_end`, in an executable section,
filled with int3 (see apps/prism/src/main.rs for the three lines of assembly). Control
flow is the same; a return address is still inside the calling function.

Only `call rel32`, `jmp rel32` and `jcc rel32` are rewritten, and only when the
disassembler agrees that an instruction starts there. Anything else (bytes that span two
instructions, a data reference) is left and reported: link again in another order for
those. The program is scanned again at the end, so the loader's rule is what decides."""
import bisect, re, subprocess, sys
from key_bytes import hits, ranges, scan


def tool(name):
    import shutil
    return shutil.which(name + '-20') or shutil.which(name) or sys.exit(f'{name} is not installed')


def symbols(path):
    out = subprocess.run([tool('llvm-nm'), '-n', '--defined-only', path], capture_output=True, text=True, check=True).stdout
    table = []
    for line in out.splitlines():
        parts = line.split(' ', 2)
        if len(parts) == 3:
            table.append((int(parts[0], 16), parts[1], parts[2]))
    return table


def instruction_at(path, start, address):
    """(start, bytes) of the instruction that covers `address`, disassembling from `start`."""
    out = subprocess.run([tool('llvm-objdump'), '-d', f'--start-address={start:#x}', f'--stop-address={address + 16:#x}', path],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        m = re.match(r'\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )+)', line)
        if not m:
            continue
        at, raw = int(m[1], 16), bytes.fromhex(m[2])
        if at <= address < at + len(raw):
            return at, raw
    return None


def clean(data, lo, hi):
    return not hits(bytes(data[max(lo, 0):hi]))


def main():
    path = sys.argv[1]
    found = scan(path)
    if not found:
        return 0
    data = bytearray(open(path, 'rb').read())
    segments = [(va, off, size) for _, off, size, va in ranges(path)]
    def offset(va):
        for seg_va, off, size in segments:
            if seg_va <= va < seg_va + size:
                return off + va - seg_va
        raise SystemExit(f'{va:#x} is in no executable segment')
    table = symbols(path)
    by_name = {name: at for at, _, name in table}
    if 'sexos_key_stubs' not in by_name or 'sexos_key_stubs_end' not in by_name:
        print(f'{path}: no sexos_key_stubs block to put jumps in; {len(found)} refused places stay')
        return 1
    stub, stub_end = by_name['sexos_key_stubs'], by_name['sexos_key_stubs_end']
    code = [at for at, kind, _ in table if kind in 'tTwW']
    left = 0
    for _, va in found:
        if not hits(bytes(data[offset(va):offset(va) + 3])):
            continue  # an earlier rewrite covered it
        start = code[max(bisect.bisect_right(code, va) - 1, 0)]
        got = instruction_at(path, start, va)
        kind = None
        if got:
            at, raw = got
            if raw[0] in (0xE8, 0xE9) and len(raw) == 5: kind, field = 'call' if raw[0] == 0xE8 else 'jmp', at + 1
            elif raw[0] == 0x0F and 0x80 <= raw[1] <= 0x8F and len(raw) == 6: kind, field = 'jcc', at + 2
        if not kind or not (field <= va and va + 3 <= field + 4):
            print(f'{path}: {va:#x} is not inside the distance of a call or jump ({got[1].hex() if got else "no instruction"}): left as it is')
            left += 1
            continue
        end = field + 4
        target = end + int.from_bytes(data[offset(field):offset(field) + 4], 'little', signed=True)
        done = False
        while stub + 5 <= stub_end:
            via = (stub - end).to_bytes(4, 'little', signed=True)
            jump = b'\xE9' + (target - (stub + 5)).to_bytes(4, 'little', signed=True)
            trial = bytearray(data)
            trial[offset(field):offset(field) + 4] = via
            trial[offset(stub):offset(stub) + 5] = jump
            if clean(trial, offset(at) - 3, offset(end) + 3) and clean(trial, offset(stub) - 3, offset(stub) + 8):
                data = trial
                print(f'{path}: {kind} at {at:#x} to {target:#x} now goes by way of {stub:#x}')
                stub += 5
                done = True
                break
            stub += 1  # another place for the jump gives other distances
        if not done:
            print(f'{path}: the sexos_key_stubs block is full')
            left += 1
    open(path, 'wb').write(data)
    remaining = scan(path)
    for name, at in remaining:
        print(f'{path}: {name} {at:#x}')
    return 1 if remaining or left else 0


if __name__ == '__main__':
    sys.exit(main())
