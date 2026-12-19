#!/usr/bin/env python3
"""Contents of the btrfs fixture files, written to stdout. tests/volumes_btrfs.rs computes
the same bytes: `pattern SEED LEN` (xorshift32, as in tests/volumes_ext4.rs) and
`text NAME LINES` (compressible lines)."""
import sys
def pattern(seed, n):
    x = ((seed * 0x9E3779B9) & 0xFFFFFFFF) | 1
    out = bytearray()
    while len(out) < n:
        x ^= (x << 13) & 0xFFFFFFFF; x ^= x >> 17; x ^= (x << 5) & 0xFFFFFFFF
        out += x.to_bytes(4, 'little')
    return bytes(out[:n])
def text(name, lines):
    return ''.join(f'{name} line {i}: the quick brown fox jumps {i * 7 % 13} times\n' for i in range(lines)).encode()
kind = sys.argv[1]
sys.stdout.buffer.write(pattern(int(sys.argv[2]), int(sys.argv[3])) if kind == 'pattern' else text(sys.argv[2], int(sys.argv[3])))
