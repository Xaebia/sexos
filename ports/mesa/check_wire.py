#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Keeps the C side of NVK service contract v3 equal to the Rust definition.

Compares every constant of crates/sex-pdx/src/nvk_ring.rs and nvk_v3.rs with
ports/mesa/winsys/sexos_nvk_ring.h and sexos_nvk_wire.h. Struct layout is pinned on both sides by their own size
and offset asserts.
"""
import pathlib
import re
import sys

here = pathlib.Path(__file__).resolve().parent
repo = here.parent.parent


def rust(name):
    text = (repo / 'crates/sex-pdx/src' / name).read_text()
    out = {}
    for key, expr in re.findall(r'^pub const (\w+): \w+ =\s*([^;]+);', text, re.M):
        expr = expr.replace('u64::MAX', str(2**64 - 1))
        expr = re.sub(r'\b(\d+)(?:u8|u16|u32|u64|usize)\b', r'\1', expr)
        out[key] = eval(expr, {'__builtins__': {}}, dict(out))
    return out


def c(name):
    text = (here / 'winsys' / name).read_text()
    out = {}
    for key, expr in re.findall(r'^#define (SEXOS_NVK3_\w+)\s+(.+?)\s*(?:/\*.*)?$', text, re.M):
        expr = re.sub(r'UINT(?:32|64)_C\((\w+)\)', r'\1', expr).replace('UINT64_MAX', str(2**64 - 1))
        expr = re.sub(r'\b(0x[0-9a-fA-F]+|\d+)u\b', r'\1', expr)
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
# Rust-only helper with no C constant (the writer checks sizes itself).
SKIP = {'EXEC_MAX_BYTES'}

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

# Also verify VK_SEXOS_surface swapchain constants against gpu_direct.rs.
gpu_rs = rust('gpu_direct.rs')
swap_text = (here / 'winsys/sexos_nvk_swapchain.h').read_text()
swap_c = {}
for key, expr in re.findall(r'^#define (SEXOS_(?:SWAPCHAIN|SURFACE|PRESENT)_\w+)\s+(.+?)\s*(?:/\*.*)?$', swap_text, re.M):
    expr = re.sub(r'UINT(?:32|64)_C\((\w+)\)', r'\1', expr)
    expr = re.sub(r'\b(0x[0-9a-fA-F]+|\d+)u\b', r'\1', expr)
    try:
        swap_c[key] = eval(expr, {'__builtins__': {}}, dict(swap_c))
    except Exception:
        pass

SWAPCHAIN_MAP = {
    'WIRE_VERSION_V1': 'SEXOS_SWAPCHAIN_WIRE_VERSION_V1',
    'PAGE_BYTES': 'SEXOS_SWAPCHAIN_PAGE_BYTES',
    'MAX_GPU_VA': 'SEXOS_SWAPCHAIN_MAX_GPU_VA',
    'SCANOUT_STRIDE_ALIGN': 'SEXOS_SWAPCHAIN_STRIDE_ALIGN',
    'MAX_SWAPCHAIN_WIDTH': 'SEXOS_SWAPCHAIN_MAX_WIDTH',
    'MAX_SWAPCHAIN_HEIGHT': 'SEXOS_SWAPCHAIN_MAX_HEIGHT',
    'MAX_SWAPCHAIN_IMAGES': 'SEXOS_SWAPCHAIN_MAX_IMAGES',
    'MIN_SWAPCHAIN_IMAGES': 'SEXOS_SWAPCHAIN_MIN_IMAGES',
    'MAX_REFRESH_HZ': 'SEXOS_SWAPCHAIN_MAX_REFRESH_HZ',
    'DIRECT_SCANOUT_LATENCY_BUDGET_US': 'SEXOS_SWAPCHAIN_DIRECT_SCANOUT_LATENCY_BUDGET_US',
    'OP_SWAPCHAIN_QUERY_CAPS': 'SEXOS_SWAPCHAIN_OP_QUERY_CAPS',
    'OP_SWAPCHAIN_REGISTER_IMAGE': 'SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE',
    'OP_SWAPCHAIN_PRESENT': 'SEXOS_SWAPCHAIN_OP_PRESENT',
    'OP_SWAPCHAIN_QUERY_TIMELINE': 'SEXOS_SWAPCHAIN_OP_QUERY_TIMELINE',
    'SURFACE_CAP_DIRECT_SCANOUT': 'SEXOS_SURFACE_CAP_DIRECT_SCANOUT',
    'SURFACE_CAP_VRAM_SCANOUT': 'SEXOS_SURFACE_CAP_VRAM_SCANOUT',
    'SURFACE_CAPS_VALID_MASK': 'SEXOS_SURFACE_CAPS_VALID_MASK',
    'PRESENT_FLAG_DIRECT_SCANOUT': 'SEXOS_PRESENT_FLAG_DIRECT_SCANOUT',
    'PRESENT_FLAG_ALLOW_TEARING': 'SEXOS_PRESENT_FLAG_ALLOW_TEARING',
    'PRESENT_FLAG_HDR_METADATA_DIRTY': 'SEXOS_PRESENT_FLAG_HDR_METADATA_DIRTY',
    'PRESENT_FLAGS_VALID_MASK': 'SEXOS_PRESENT_FLAGS_VALID_MASK',
}
for rkey, ckey in SWAPCHAIN_MAP.items():
    if gpu_rs.get(rkey) != swap_c.get(ckey):
        print(f'gpu_direct.rs {rkey} = {gpu_rs.get(rkey)} but sexos_nvk_swapchain.h {ckey} = {swap_c.get(ckey)}')
        bad += 1
print(f'gpu_direct.rs == sexos_nvk_swapchain.h: {len(SWAPCHAIN_MAP)} constants')

# Verify packed SwapchainCaps bit layout parity across gpu_direct.rs, vk_swapchain.rs, and sexos_nvk_swapchain.h.
CAPS_FIELDS = [
    ('max_refresh_hz', 'MAX_REFRESH_HZ', 48, 0xFFFF),
    ('min_image_count', 'MIN_IMAGE_COUNT', 40, 0xFF),
    ('max_image_count', 'MAX_IMAGE_COUNT', 32, 0xFF),
    ('supported_formats_mask', 'FORMATS_MASK', 24, 0xFF),
    ('supported_present_modes_mask', 'PRESENT_MODES_MASK', 16, 0xFF),
    ('cap_flags', 'CAP_FLAGS', 0, 0xFFFF),
]
gpu_direct_src = (repo / 'crates/sex-pdx/src/gpu_direct.rs').read_text()
vk_swap_src = (repo / 'servers/sexdisplay/src/vk_swapchain.rs').read_text()
gpu_caps_block = re.search(
    r'impl SexosSurfaceCaps \{.*?pub fn encode_words\(&self\).*?let arg1 = (.*?);',
    gpu_direct_src,
    re.S,
)
vk_caps_block = re.search(r'pub const fn pack\(caps: &SexosSurfaceCaps\).*?let word = (.*?);', vk_swap_src, re.S)
if not gpu_caps_block or not vk_caps_block:
    print('failed to locate SwapchainCaps packing blocks in Rust sources')
    bad += 1
else:
    for field, suffix, expected_shift, expected_mask in CAPS_FIELDS:
        c_shift = swap_c.get(f'SEXOS_SURFACE_CAPS_SHIFT_{suffix}')
        c_mask = swap_c.get(f'SEXOS_SURFACE_CAPS_MASK_{suffix}')
        if c_shift != expected_shift or c_mask != expected_mask:
            print(f'sexos_nvk_swapchain.h SEXOS_SURFACE_CAPS_{suffix} mismatch: shift={c_shift} mask={c_mask}')
            bad += 1
        pat = rf'{field}\s+as\s+u64\)\s*<<\s*{expected_shift}\b' if expected_shift else rf'{field}\s+as\s+u64\b'
        if not re.search(pat, gpu_caps_block.group(1)):
            print(f'gpu_direct.rs SwapchainCaps field {field} shift != {expected_shift}')
            bad += 1
        if not re.search(pat, vk_caps_block.group(1)):
            print(f'vk_swapchain.rs SwapchainCaps field {field} shift != {expected_shift}')
            bad += 1
print(f'SwapchainCaps bit layout == gpu_direct.rs == vk_swapchain.rs: {len(CAPS_FIELDS)} fields')
sys.exit(1 if bad else 0)
