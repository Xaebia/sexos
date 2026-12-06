#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Keeps the C side of NVK service contract v3 equal to the Rust definition.

Compares every constant of crates/sex-pdx/src/nvk_ring.rs and nvk_v3.rs (or,
until the GPU service owner has applied them, the draft copies in
ports/mesa/contract/) with ports/mesa/winsys/sexos_nvk_ring.h and
sexos_nvk_wire.h. Struct layout is pinned on both sides by their own size
and offset asserts.
"""
import pathlib
import re
import sys

here = pathlib.Path(__file__).resolve().parent
repo = here.parent.parent


def rust(name):
    live = repo / 'crates/sex-pdx/src' / name
    text = (live if live.exists() else here / 'contract' / name).read_text()
    out = {}
    for key, expr in re.findall(r'^pub const (\w+): \w+ = ([^;]+);', text, re.M):
        expr = expr.replace('_', '').replace('u64::MAX', str(2**64 - 1))
        out[key] = eval(expr, {'__builtins__': {}}, dict(out))
    return out


def c(name):
    text = (here / 'winsys' / name).read_text()
    out = {}
    for key, expr in re.findall(r'^#define (SEXOS_NVK3_\w+)\s+(.+?)\s*(?:/\*.*)?$', text, re.M):
        expr = re.sub(r'UINT(?:32|64)_C\((\w+)\)', r'\1', expr).replace('UINT64_MAX', str(2**64 - 1))
        expr = re.sub(r'\b(\d+)u\b', r'\1', expr)
        out[key[len('SEXOS_NVK3_'):]] = eval(expr, {'__builtins__': {}})
    for body in re.findall(r'enum sexos_nvk3_\w+ \{(.*?)\};', text, re.S):
        body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
        for key, value in re.findall(r'SEXOS_NVK3_(\w+)\s*=\s*(\w+)', body):
            out[key] = int(value, 0)
    return out


RENAMES = {
    'nvk_ring.rs': {'OP_EXEC': 'EXEC', 'OP_BIND': 'BIND', 'OP_UNBIND': 'UNBIND', 'OP_SPARSE': 'SPARSE',
                    'OP_WAIT': 'WAIT', 'OP_SEAL': 'SEAL'},
    'nvk_v3.rs': {'OP': 'CALL_OP', 'VERSION': 'CALL_VERSION'},
}
# Rust-only helpers with no C constant (Mesa has its own names for them).
SKIP = {'EXEC_MAX_BYTES', 'ENGINE_COPY', 'ENGINE_2D', 'ENGINE_3D', 'ENGINE_M2MF', 'ENGINE_COMPUTE',
        'ENGINE_BIND', 'ENGINES'}

bad = 0
for rs, header in (('nvk_ring.rs', 'sexos_nvk_ring.h'), ('nvk_v3.rs', 'sexos_nvk_wire.h')):
    theirs, ours = rust(rs), c(header)
    for key, value in theirs.items():
        if key in SKIP:
            continue
        name = RENAMES[rs].get(key, key)
        if ours.get(name) != value:
            print(f'{rs} {key} = {value:#x} but {header} SEXOS_NVK3_{name} = {ours.get(name)}')
            bad += 1
    print(f'{rs} == {header}: {len(theirs) - len(SKIP & theirs.keys())} constants')
sys.exit(1 if bad else 0)
