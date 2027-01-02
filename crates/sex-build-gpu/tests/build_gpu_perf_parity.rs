// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive bit-exact parity tests, adversarial hardening checks, and `--release`
//! `black_box` BEFORE->AFTER benchmarks across all 5 modules of `sex-build-gpu`:
//! - `merkle_hash` (SHA-256, leaf/internal Merkle hashing, zero-copy tree hashing, O(N+M) `diff_trees`)
//! - `opcode_scan` (4x-unrolled 32B SWAR scanner, `classify_after_0f`, zero-alloc batch scan)
//! - `link_accel`  (zero-copy flat open-addressed string interner + SWAR NUL scan, symbol table, reloc batcher)
//! - `pack_accel`  (GF(2) `crc32_combine`, L1 `u16` LZ4 + 64-bit match extension + bulk/RLE/doubling decode, single-pass archive)
//! - `spirv`       (single-alloc SPIR-V 1.5 emitter, OOM-proof 3-tier SSA validator, 3D workgroup folding)
//!
//! Run parity & adversarial hardening tests:
//!   rustc --edition 2021 --test -O -D warnings --extern sex_build_gpu=... tests/build_gpu_perf_parity.rs
//!
//! Run BEFORE->AFTER `--release` benchmarks:
//!   <binary> --ignored --nocapture

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_build_gpu::all_compute_kernels;
use sex_build_gpu::link_accel::{
    elf_gnu_hash, fnv1a_64, merge_string_sections_cpu, MergedStringTable, RelocBatch, RelocEntry,
    RelocError, RelocKind, StringRemap, StringSectionInput, SymbolBucket, SymbolHashTable,
    SymbolInput, EMPTY_BUCKET,
};
use sex_build_gpu::merkle_hash::{
    diff_trees, execute_batch_cpu, hash_file_tree_cpu, hash_internal_node, hash_leaf_chunk,
    reduce_merkle_root_cpu, sha256, verify_chunk_parity, ChunkDigest, FileTreeEntry,
    HashBatchDescriptor, MerkleBatch, MerkleBatchError, TreeDiff, CHUNK_SIZE, DOMAIN_LEAF,
    DOMAIN_NODE, MAX_BATCH_DESCRIPTORS,
};
use sex_build_gpu::opcode_scan::{
    classify_after_0f, scan_batch_cpu, scan_segment_scalar, scan_segment_swar, verify_scan_parity,
    OpcodeKind, OpcodeViolation, ScanError, TextScanBatch, TextSegmentDesc,
};
use sex_build_gpu::pack_accel::{
    apply_delta_cpu, compress_archive_cpu, compute_delta_cpu, crc32_ieee, decompress_archive_cpu,
    lz4_compress_block, lz4_decompress_block, BlockCodec, BlockFrameDesc, PackError, PackedArchive,
    PACK_BLOCK_SIZE,
};
use sex_build_gpu::spirv::{
    build_compute_spirv_1_5, op, spv, validate_spirv_module, BufferAccess, ComputeDispatchPlan,
    SpirvError, StorageBufferBinding, SPIRV_GENERATOR_SEXBUILD, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() + 8 <= len {
            out.extend_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = len - out.len();
        if rem > 0 {
            out.extend_from_slice(&self.next_u64().to_le_bytes()[..rem]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Original (BEFORE) reference implementations for parity + apples-to-apples bench
// ---------------------------------------------------------------------------

const REF_SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const REF_SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

fn ref_sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(REF_SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn ref_sha256(mut data: &[u8]) -> [u8; 32] {
    let mut state = REF_SHA256_H0;
    let total_bits = (data.len() as u64).wrapping_mul(8);
    while data.len() >= 64 {
        let mut block = [0u8; 64];
        block.copy_from_slice(&data[..64]);
        ref_sha256_compress(&mut state, &block);
        data = &data[64..];
    }
    let mut buf = [0u8; 64];
    buf[..data.len()].copy_from_slice(data);
    buf[data.len()] = 0x80;
    if data.len() + 1 > 56 {
        ref_sha256_compress(&mut state, &buf);
        buf = [0u8; 64];
    }
    buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
    ref_sha256_compress(&mut state, &buf);
    let mut out = [0u8; 32];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn ref_diff_trees(old: &[FileTreeEntry], new: &[FileTreeEntry]) -> TreeDiff {
    let old_map: BTreeMap<u32, &FileTreeEntry> = old.iter().map(|e| (e.file_id, e)).collect();
    let new_map: BTreeMap<u32, &FileTreeEntry> = new.iter().map(|e| (e.file_id, e)).collect();
    let mut diff = TreeDiff::default();
    for (&id, new_entry) in &new_map {
        match old_map.get(&id) {
            None => diff.added.push(id),
            Some(old_entry) => {
                if old_entry.root_digest == new_entry.root_digest
                    && old_entry.byte_len == new_entry.byte_len
                {
                    diff.unchanged.push(id);
                } else {
                    diff.modified.push(id);
                }
            }
        }
    }
    for &id in old_map.keys() {
        if !new_map.contains_key(&id) {
            diff.removed.push(id);
        }
    }
    diff
}

fn ref_merge_string_sections_cpu(sections: &[StringSectionInput]) -> MergedStringTable {
    let mut out_data = Vec::new();
    let mut remaps = Vec::new();
    let mut intern: BTreeMap<(u64, Vec<u8>), u32> = BTreeMap::new();
    let mut input_count = 0usize;

    for sec in sections {
        let mut pos = 0usize;
        while pos < sec.data.len() {
            let rel_nul = sec.data[pos..]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(sec.data.len() - pos);
            let slice = &sec.data[pos..pos + rel_nul];
            let hash = fnv1a_64(slice);
            let key = (hash, slice.to_vec());
            let new_offset = match intern.get(&key) {
                Some(&off) => off,
                None => {
                    let off = out_data.len() as u32;
                    out_data.extend_from_slice(slice);
                    out_data.push(0);
                    intern.insert(key, off);
                    off
                }
            };
            remaps.push(StringRemap {
                object_id: sec.object_id,
                old_offset: pos as u32,
                new_offset,
                len: rel_nul as u32,
                hash,
            });
            input_count += 1;
            pos += rel_nul + 1;
        }
    }

    MergedStringTable {
        data: out_data,
        remaps,
        unique_count: intern.len(),
        input_count,
    }
}

fn ref_classify_after_0f(b1: u8, b2: u8) -> Option<OpcodeKind> {
    if b1 == 0x01 && b2 == 0xEF {
        return Some(OpcodeKind::Wrpkru);
    }
    let reg = (b2 >> 3) & 7;
    let is_memory = (b2 >> 6) != 3;
    if b1 == 0xAE && reg == 5 && is_memory {
        return Some(OpcodeKind::Xrstor);
    }
    if b1 == 0xC7 && reg == 3 && is_memory {
        return Some(OpcodeKind::Xrstors);
    }
    None
}

fn ref_scan_segment_swar_1x(binary_id: u32, bytes: &[u8]) -> Vec<OpcodeViolation> {
    let mut violations = Vec::new();
    if bytes.len() < 3 {
        return violations;
    }
    let limit = bytes.len() - 2;
    const MASK_0F: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const LO_BITS: u64 = 0x0101_0101_0101_0101;
    const HI_BITS: u64 = 0x8080_8080_8080_8080;
    let mut i = 0usize;
    while i + 8 <= limit {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x = word ^ MASK_0F;
        let mut hits = x.wrapping_sub(LO_BITS) & !x & HI_BITS;
        while hits != 0 {
            let lane = (hits.trailing_zeros() / 8) as usize;
            let pos = i + lane;
            if let Some(kind) = ref_classify_after_0f(bytes[pos + 1], bytes[pos + 2]) {
                violations.push(OpcodeViolation {
                    binary_id,
                    offset: pos as u32,
                    kind,
                });
            }
            hits &= hits - 1;
        }
        i += 8;
    }
    while i < limit {
        if bytes[i] == 0x0F {
            if let Some(kind) = ref_classify_after_0f(bytes[i + 1], bytes[i + 2]) {
                violations.push(OpcodeViolation {
                    binary_id,
                    offset: i as u32,
                    kind,
                });
            }
        }
        i += 1;
    }
    violations
}

fn ref_build_spirv_1_5(
    entry_point: &str,
    workgroup_size: [u32; 3],
    bindings: &[StorageBufferBinding],
) -> Vec<u32> {
    fn enc(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let wc = (bytes.len() + 1).div_ceil(4);
        let mut w = vec![0u32; wc];
        for (i, &b) in bytes.iter().enumerate() {
            w[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        w
    }
    fn push(out: &mut Vec<u32>, opcode: u16, ops: &[u32]) {
        out.push((((1 + ops.len()) as u32) << 16) | (opcode as u32));
        out.extend_from_slice(ops);
    }

    let mut next_id = 1u32;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let ext_glsl = alloc_id();
    let entry_fn = alloc_id();
    let ty_void = alloc_id();
    let ty_fn_void = alloc_id();
    let ty_u32 = alloc_id();
    let ty_v3u32 = alloc_id();
    let ty_ptr_input_v3u32 = alloc_id();
    let var_gid = alloc_id();
    let ty_rt_u32 = alloc_id();
    let ty_ssbo_struct = alloc_id();
    let ty_ptr_ssbo_struct = alloc_id();
    let ty_ptr_ssbo_u32 = alloc_id();
    let const_u32_0 = alloc_id();
    let ssbo_vars: Vec<u32> = bindings.iter().map(|_| alloc_id()).collect();
    let entry_label = alloc_id();
    let gid_val = alloc_id();
    let gid_x = alloc_id();
    let mut load_chains = Vec::with_capacity(bindings.len());
    let mut load_vals = Vec::with_capacity(bindings.len());
    for _ in bindings {
        load_chains.push(alloc_id());
        load_vals.push(alloc_id());
    }
    let bound = next_id;
    let mut words = Vec::with_capacity(128 + bindings.len() * 16);
    words.extend_from_slice(&[
        SPIRV_MAGIC,
        SPIRV_VERSION_1_5,
        SPIRV_GENERATOR_SEXBUILD,
        bound,
        0,
    ]);
    push(&mut words, op::CAPABILITY, &[spv::CAPABILITY_SHADER]);
    let mut ext_ops = vec![ext_glsl];
    ext_ops.extend_from_slice(&enc("GLSL.std.450"));
    push(&mut words, op::EXT_INST_IMPORT, &ext_ops);
    push(
        &mut words,
        op::MEMORY_MODEL,
        &[spv::ADDRESSING_MODEL_LOGICAL, spv::MEMORY_MODEL_GLSL450],
    );
    let mut ep_ops = vec![spv::EXECUTION_MODEL_GLCOMPUTE, entry_fn];
    ep_ops.extend_from_slice(&enc(entry_point));
    ep_ops.push(var_gid);
    ep_ops.extend_from_slice(&ssbo_vars);
    push(&mut words, op::ENTRY_POINT, &ep_ops);
    push(
        &mut words,
        op::EXECUTION_MODE,
        &[
            entry_fn,
            spv::EXECUTION_MODE_LOCAL_SIZE,
            workgroup_size[0],
            workgroup_size[1],
            workgroup_size[2],
        ],
    );
    let mut nm = vec![entry_fn];
    nm.extend_from_slice(&enc(entry_point));
    push(&mut words, op::NAME, &nm);
    for (b, &vid) in bindings.iter().zip(ssbo_vars.iter()) {
        let mut ops = vec![vid];
        ops.extend_from_slice(&enc(b.name));
        push(&mut words, op::NAME, &ops);
    }
    push(
        &mut words,
        op::DECORATE,
        &[
            var_gid,
            spv::DECORATION_BUILTIN,
            spv::BUILTIN_GLOBAL_INVOCATION_ID,
        ],
    );
    push(
        &mut words,
        op::DECORATE,
        &[ty_rt_u32, spv::DECORATION_ARRAY_STRIDE, 4],
    );
    push(
        &mut words,
        op::DECORATE,
        &[ty_ssbo_struct, spv::DECORATION_BLOCK],
    );
    push(
        &mut words,
        op::MEMBER_DECORATE,
        &[ty_ssbo_struct, 0, spv::DECORATION_OFFSET, 0],
    );
    for (b, &vid) in bindings.iter().zip(ssbo_vars.iter()) {
        push(
            &mut words,
            op::DECORATE,
            &[vid, spv::DECORATION_DESCRIPTOR_SET, b.set],
        );
        push(
            &mut words,
            op::DECORATE,
            &[vid, spv::DECORATION_BINDING, b.binding],
        );
        if b.access == BufferAccess::ReadOnly {
            push(&mut words, op::DECORATE, &[vid, spv::DECORATION_NON_WRITABLE]);
        }
    }
    push(&mut words, op::TYPE_VOID, &[ty_void]);
    push(&mut words, op::TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    push(&mut words, op::TYPE_INT, &[ty_u32, 32, 0]);
    push(&mut words, op::TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    push(
        &mut words,
        op::TYPE_POINTER,
        &[ty_ptr_input_v3u32, spv::STORAGE_CLASS_INPUT, ty_v3u32],
    );
    push(
        &mut words,
        op::VARIABLE,
        &[ty_ptr_input_v3u32, var_gid, spv::STORAGE_CLASS_INPUT],
    );
    push(&mut words, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    push(&mut words, op::TYPE_STRUCT, &[ty_ssbo_struct, ty_rt_u32]);
    push(
        &mut words,
        op::TYPE_POINTER,
        &[
            ty_ptr_ssbo_struct,
            spv::STORAGE_CLASS_STORAGE_BUFFER,
            ty_ssbo_struct,
        ],
    );
    push(
        &mut words,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u32, spv::STORAGE_CLASS_STORAGE_BUFFER, ty_u32],
    );
    push(&mut words, op::CONSTANT, &[ty_u32, const_u32_0, 0]);
    for &vid in &ssbo_vars {
        push(
            &mut words,
            op::VARIABLE,
            &[ty_ptr_ssbo_struct, vid, spv::STORAGE_CLASS_STORAGE_BUFFER],
        );
    }
    push(
        &mut words,
        op::FUNCTION,
        &[ty_void, entry_fn, spv::FUNCTION_CONTROL_NONE, ty_fn_void],
    );
    push(&mut words, op::LABEL, &[entry_label]);
    push(&mut words, op::LOAD, &[ty_v3u32, gid_val, var_gid]);
    push(&mut words, op::COMPOSITE_EXTRACT, &[ty_u32, gid_x, gid_val, 0]);
    for ((b, &vid), (&cid, &valid)) in bindings
        .iter()
        .zip(ssbo_vars.iter())
        .zip(load_chains.iter().zip(load_vals.iter()))
    {
        push(
            &mut words,
            op::ACCESS_CHAIN,
            &[ty_ptr_ssbo_u32, cid, vid, const_u32_0, gid_x],
        );
        push(&mut words, op::LOAD, &[ty_u32, valid, cid]);
        if b.access == BufferAccess::ReadWrite {
            push(&mut words, op::STORE, &[cid, valid]);
        }
    }
    push(&mut words, op::RETURN, &[]);
    push(&mut words, op::FUNCTION_END, &[]);
    words
}

fn ref_lz4_compress_block(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    if input.len() < 13 {
        let mut out = Vec::with_capacity(input.len() + 4);
        out.push((input.len().min(15) as u8) << 4);
        out.extend_from_slice(input);
        return out;
    }
    let mut table = [u32::MAX; 4096];
    let mut out = Vec::with_capacity(input.len() + input.len() / 16 + 16);
    let mut anchor = 0usize;
    let mut ip = 0usize;
    let limit = input.len() - 12;
    let match_limit = input.len() - 5;
    while ip <= limit {
        let seq = u32::from_le_bytes([input[ip], input[ip + 1], input[ip + 2], input[ip + 3]]);
        let h = ((seq.wrapping_mul(2654435761)) >> 20) as usize;
        let ref_pos = table[h];
        table[h] = ip as u32;
        if ref_pos != u32::MAX {
            let rp = ref_pos as usize;
            let dist = ip.saturating_sub(rp);
            if dist > 0
                && dist <= 65_535
                && input[rp] == input[ip]
                && input[rp + 1] == input[ip + 1]
                && input[rp + 2] == input[ip + 2]
                && input[rp + 3] == input[ip + 3]
            {
                let mut ml = 4;
                while ip + ml < match_limit && input[rp + ml] == input[ip + ml] {
                    ml += 1;
                }
                let lit_len = ip - anchor;
                let mc = ml - 4;
                out.push(((lit_len.min(15) as u8) << 4) | (mc.min(15) as u8));
                if lit_len >= 15 {
                    let mut rem = lit_len - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }
                out.extend_from_slice(&input[anchor..ip]);
                out.extend_from_slice(&(dist as u16).to_le_bytes());
                if mc >= 15 {
                    let mut rem = mc - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }
                ip += ml;
                anchor = ip;
                continue;
            }
        }
        ip += 1;
    }
    let last_lits = &input[anchor..];
    out.push((last_lits.len().min(15) as u8) << 4);
    if last_lits.len() >= 15 {
        let mut rem = last_lits.len() - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(last_lits);
    out
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Parity Tests Across All 5 Modules
// ---------------------------------------------------------------------------

#[test]
fn merkle_sha256_and_tree_bit_exact_parity() {
    let mut rng = XorShift64(0xABCD_EF01_2345_6789);
    for &len in &[
        0usize, 1, 2, 54, 55, 56, 57, 58, 59, 60, 63, 64, 65, 127, 128, 129, 1024, 65_536, 65_537,
        131_075,
    ] {
        let data = rng.fill(len);
        assert_eq!(sha256(&data), ref_sha256(&data), "sha256 mismatch len={len}");

        // Leaf chunk parity
        let mut leaf_in = Vec::with_capacity(5 + len);
        leaf_in.push(DOMAIN_LEAF);
        leaf_in.extend_from_slice(&7u32.to_le_bytes());
        leaf_in.extend_from_slice(&data);
        assert_eq!(
            hash_leaf_chunk(7, &data).0,
            ref_sha256(&leaf_in),
            "leaf hash mismatch len={len}"
        );
    }

    // Internal node fixed 65-byte path parity
    let left = ref_sha256(b"left-node");
    let right = ref_sha256(b"right-node");
    let mut node_in = Vec::with_capacity(65);
    node_in.push(DOMAIN_NODE);
    node_in.extend_from_slice(&left);
    node_in.extend_from_slice(&right);
    assert_eq!(hash_internal_node(&left, &right), ref_sha256(&node_in));

    // Merkle root reduction parity for odd/even counts 0..=19 and 100
    for count in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 19, 100] {
        let digests: Vec<ChunkDigest> = (0..count as u32)
            .map(|i| ChunkDigest(ref_sha256(&i.to_le_bytes())))
            .collect();
        let got = reduce_merkle_root_cpu(&digests);

        // Reference level-by-level reduction
        let exp = if digests.is_empty() {
            ref_sha256(&[DOMAIN_LEAF])
        } else {
            let mut lvl: Vec<[u8; 32]> = digests.iter().map(|d| d.0).collect();
            while lvl.len() > 1 {
                let mut next = Vec::new();
                let mut i = 0;
                while i < lvl.len() {
                    if i + 1 < lvl.len() {
                        let mut buf = [0u8; 65];
                        buf[0] = DOMAIN_NODE;
                        buf[1..33].copy_from_slice(&lvl[i]);
                        buf[33..65].copy_from_slice(&lvl[i + 1]);
                        next.push(ref_sha256(&buf));
                    } else {
                        next.push(lvl[i]);
                    }
                    i += 2;
                }
                lvl = next;
            }
            lvl[0]
        };
        assert_eq!(got, exp, "reduce_merkle_root_cpu mismatch count={count}");
    }

    // hash_file_tree_cpu parity against MerkleBatch per-file execution
    let f0: Vec<u8> = Vec::new();
    let f1 = rng.fill(59);
    let f2 = rng.fill(CHUNK_SIZE);
    let f3 = rng.fill(CHUNK_SIZE * 2 + 777);
    let files: Vec<(u32, u64, &[u8])> = vec![(10, 1, &f0), (20, 2, &f1), (30, 3, &f2), (40, 4, &f3)];
    let (entries, tree_root) = hash_file_tree_cpu(&files);
    let mut ref_roots = Vec::new();
    for (idx, &(fid, ph, data)) in files.iter().enumerate() {
        let mut batch = MerkleBatch::new();
        let cc = batch.push_file(fid, data).unwrap();
        let d = execute_batch_cpu(&batch);
        let root = reduce_merkle_root_cpu(&d);
        assert_eq!(entries[idx].file_id, fid);
        assert_eq!(entries[idx].path_hash, ph);
        assert_eq!(entries[idx].root_digest, root);
        assert_eq!(entries[idx].byte_len, data.len() as u64);
        assert_eq!(entries[idx].chunk_count, cc);
        ref_roots.push(ChunkDigest(root));
    }
    assert_eq!(tree_root, reduce_merkle_root_cpu(&ref_roots));
}

#[test]
fn diff_trees_parity_sorted_unsorted_and_duplicate_ids() {
    let mk = |id: u32, tag: u8, len: u64| FileTreeEntry {
        file_id: id,
        path_hash: id as u64,
        root_digest: [tag; 32],
        byte_len: len,
        chunk_count: 1,
    };

    // Strictly sorted fast path
    let old_s = vec![mk(1, 1, 10), mk(2, 2, 20), mk(4, 4, 40), mk(9, 9, 90)];
    let new_s = vec![mk(1, 1, 10), mk(2, 99, 20), mk(3, 3, 30), mk(4, 4, 41)];
    assert_eq!(diff_trees(&old_s, &new_s), ref_diff_trees(&old_s, &new_s));

    // Unsorted + duplicate file_id last-write-wins path
    let old_u = vec![
        mk(5, 1, 10),
        mk(2, 1, 10),
        mk(5, 2, 20),
        mk(1, 7, 7),
        mk(8, 8, 8),
    ];
    let new_u = vec![
        mk(9, 9, 9),
        mk(5, 2, 20),
        mk(2, 1, 10),
        mk(2, 3, 10),
        mk(1, 7, 7),
    ];
    assert_eq!(diff_trees(&old_u, &new_u), ref_diff_trees(&old_u, &new_u));

    // Empty edge cases
    assert_eq!(diff_trees(&[], &[]), ref_diff_trees(&[], &[]));
    assert_eq!(diff_trees(&old_s, &[]), ref_diff_trees(&old_s, &[]));
    assert_eq!(diff_trees(&[], &new_s), ref_diff_trees(&[], &new_s));
}

#[test]
fn opcode_classifier_exhaustive_65536_and_swar_32b_parity() {
    for b1 in 0u8..=255 {
        for b2 in 0u8..=255 {
            assert_eq!(
                classify_after_0f(b1, b2),
                ref_classify_after_0f(b1, b2),
                "classify_after_0f mismatch at b1=0x{b1:02X}, b2=0x{b2:02X}"
            );
        }
    }

    let mut rng = XorShift64(0x5555_AAAA_1234_5678);
    for len in 0..=140 {
        let mut buf = rng.fill(len);
        // Inject dense 0x0F patterns across all 32-byte and 8-byte boundaries.
        for pos in (0..len.saturating_sub(2)).step_by(7) {
            buf[pos] = 0x0F;
            match pos % 4 {
                0 => {
                    buf[pos + 1] = 0x01;
                    buf[pos + 2] = 0xEF;
                }
                1 => {
                    buf[pos + 1] = 0xAE;
                    buf[pos + 2] = 0x28;
                }
                2 => {
                    buf[pos + 1] = 0xC7;
                    buf[pos + 2] = 0x18;
                }
                _ => {
                    buf[pos + 1] = 0xAE;
                    buf[pos + 2] = 0xE8; // LFENCE (register form, allowed)
                }
            }
        }
        assert_eq!(
            scan_segment_swar(99, &buf),
            scan_segment_scalar(99, &buf),
            "SWAR vs scalar mismatch len={len}"
        );
    }

    // All-0x0F buffer + overlapping 0F 0F 01 EF sequences
    let mut dense = vec![0x0Fu8; 99];
    dense[31..34].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    dense[63..66].copy_from_slice(&[0x0F, 0xAE, 0x6F]);
    assert_eq!(scan_segment_swar(7, &dense), scan_segment_scalar(7, &dense));

    // P0 regression: SWAR cross-lane borrow trap (`0x0F, 0x0E` followed by forbidden 2-byte tails).
    // Lane k has 0x0F (x == 0x00) and lane k+1 has 0x0E (x == 0x01); naive `x - 0x01` borrows across
    // lanes and falsely flags lane k+1 as 0x0F. Verify zero false positives across all 0..32 offsets.
    for tail in [
        [0x01u8, 0xEFu8], // WRPKRU tail
        [0xAEu8, 0x28u8], // XRSTOR memory tail
        [0xC7u8, 0x18u8], // XRSTORS memory tail
    ] {
        for off in 0..32usize {
            let mut buf = vec![0x90u8; 64];
            buf[off] = 0x0F;
            buf[off + 1] = 0x0E;
            buf[off + 2] = tail[0];
            buf[off + 3] = tail[1];
            assert_eq!(
                scan_segment_swar(1, &buf),
                Vec::<OpcodeViolation>::new(),
                "false positive at off={off} tail={tail:02X?}"
            );
            assert_eq!(scan_segment_swar(1, &buf), scan_segment_scalar(1, &buf));

            // Also verify adjacent true positive right after the borrow pair is still detected.
            let mut buf2 = vec![0x90u8; 64];
            buf2[off] = 0x0F;
            buf2[off + 1] = 0x0E;
            buf2[off + 2] = 0x0F;
            buf2[off + 3] = tail[0];
            buf2[off + 4] = tail[1];
            assert_eq!(
                scan_segment_swar(2, &buf2),
                scan_segment_scalar(2, &buf2),
                "true positive missed/corrupted at off={off} tail={tail:02X?}"
            );
            assert_eq!(scan_segment_swar(2, &buf2).len(), 1);
            assert_eq!(scan_segment_swar(2, &buf2)[0].offset, (off + 2) as u32);
        }
    }
}

#[test]
fn link_string_merge_and_reloc_bit_exact_parity() {
    let sections = vec![
        StringSectionInput {
            object_id: 0,
            data: b"\0\0a\0ab\0abc\0abcd\0abcdefg\0abcdefgh\0abcdefgh\0".to_vec(),
        },
        StringSectionInput {
            object_id: 1,
            // Include C0/DEL/C1/UTF-8 bytes and an unterminated trailing string.
            data: b"abcd\0\x01\x1F\x7F\x80\x9F\xFF\0unterminated_tail".to_vec(),
        },
        StringSectionInput {
            object_id: 2,
            data: Vec::new(),
        },
    ];
    let got = merge_string_sections_cpu(&sections);
    let exp = ref_merge_string_sections_cpu(&sections);
    assert_eq!(got, exp);
    for r in &got.remaps {
        assert_eq!(fnv1a_64(got.slice_for(r)), r.hash);
    }

    // Boundary ELF64 relocations: wraparound Abs64/Relative and exact i32::MIN/MAX Pc32/GotPcRel.
    let mut batch = RelocBatch::new(u64::MAX - 10, 0x1000);
    batch.push(RelocEntry {
        target_offset: 0,
        place_vaddr: 0,
        symbol_vaddr: u64::MAX,
        addend: 1,
        kind: RelocKind::Abs64,
    });
    batch.push(RelocEntry {
        target_offset: 8,
        place_vaddr: 0,
        symbol_vaddr: 0,
        addend: i64::MIN,
        kind: RelocKind::Relative,
    });
    batch.push(RelocEntry {
        target_offset: 16,
        place_vaddr: 0x1_0000_0000,
        symbol_vaddr: 0x1_0000_0000 + i32::MAX as u64,
        addend: 0,
        kind: RelocKind::Pc32,
    });
    batch.push(RelocEntry {
        target_offset: 20,
        place_vaddr: 0x1_0000_0000,
        symbol_vaddr: 0x1_0000_0000 - (i32::MAX as u64) - 1,
        addend: 0,
        kind: RelocKind::Plt32,
    });
    let mut img = vec![0u8; 24];
    assert_eq!(batch.apply_relocations_cpu(&mut img).unwrap(), 4);
    assert_eq!(u64::from_le_bytes(img[0..8].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(img[8..16].try_into().unwrap()),
        (u64::MAX - 10).wrapping_add(i64::MIN as u64)
    );
    assert_eq!(i32::from_le_bytes(img[16..20].try_into().unwrap()), i32::MAX);
    assert_eq!(i32::from_le_bytes(img[20..24].try_into().unwrap()), i32::MIN);
}

#[test]
fn spirv_emitter_word_for_word_parity_and_validator_tiers() {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "a",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "abcd",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 1,
            binding: 2,
            name: "output_buf_long_name",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    for ep_len in 0..=17 {
        let ep: String = (0..ep_len).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let got = build_compute_spirv_1_5(&ep, [128, 2, 1], &bindings);
        let exp = ref_build_spirv_1_5(&ep, [128, 2, 1], &bindings);
        assert_eq!(got, exp, "SPIR-V emitter mismatch for ep_len={ep_len}");
        let stats = validate_spirv_module(&got).unwrap();
        assert_eq!(stats.entry_point_name, ep);
        assert_eq!(stats.local_size, [128, 2, 1]);
    }
    // 0 bindings
    let got0 = build_compute_spirv_1_5("empty_kernel", [64, 1, 1], &[]);
    let exp0 = ref_build_spirv_1_5("empty_kernel", [64, 1, 1], &[]);
    assert_eq!(got0, exp0);
    assert!(validate_spirv_module(&got0).is_ok());

    // Exercise all 3 SsaIdSet tiers: Inline (<=256), Bitset (1024), Sparse (u32::MAX)
    let base = all_compute_kernels().remove(0).spirv;
    for bound in [base[3], 512, 1024, 100_000, u32::MAX] {
        let mut m = base.clone();
        m[3] = bound;
        let stats = validate_spirv_module(&m).unwrap();
        assert_eq!(stats.bound, bound);
    }
}

#[test]
fn pack_accel_crc32_combine_lz4_overlaps_and_archive_roundtrip() {
    let mut rng = XorShift64(0x9988_7766_5544_3322);

    // Verify archive GF(2) CRC32 combine matches direct crc32_ieee across tricky multi-block sizes.
    for &len in &[
        0usize,
        1,
        7,
        65_535,
        PACK_BLOCK_SIZE,
        PACK_BLOCK_SIZE + 1,
        PACK_BLOCK_SIZE * 2,
        PACK_BLOCK_SIZE * 2 + 1337,
        PACK_BLOCK_SIZE * 3 + 65_535,
    ] {
        let mut payload = rng.fill(len);
        // Make block 0 compressible so both Lz4Block and Raw codecs are exercised.
        if payload.len() >= 1024 {
            payload[..1024].fill(0x42);
        }
        let arch = compress_archive_cpu(&payload);
        assert_eq!(
            arch.payload_crc32,
            crc32_ieee(&payload),
            "GF(2) archive CRC32 mismatch at len={len}"
        );
        let roundtrip = decompress_archive_cpu(&arch).unwrap();
        assert_eq!(roundtrip, payload);
    }

    // Periodic overlapping LZ4 matches (offsets 1, 2, 3, 5, 7, 13) + large >64KiB block (>u16 table path)
    for period in [1usize, 2, 3, 5, 7, 13] {
        let mut data = Vec::with_capacity(8192);
        for i in 0..8192 {
            data.push(((i % period) as u8).wrapping_mul(37).wrapping_add(11));
        }
        let comp = lz4_compress_block(&data);
        assert!(comp.len() < data.len() / 4);
        assert_eq!(lz4_decompress_block(&comp, data.len()).unwrap(), data);
    }

    let big_structured: Vec<u8> = (0..100_000usize)
        .map(|i| b"SEXOS_KERNEL_BUILD_GPU_PAGE_"[i % 28])
        .collect();
    let comp_big = lz4_compress_block(&big_structured);
    assert!(comp_big.len() < big_structured.len() / 4);
    assert_eq!(
        lz4_decompress_block(&comp_big, big_structured.len()).unwrap(),
        big_structured
    );
}

// ---------------------------------------------------------------------------
// 2. Adversarial & Malformed-Input Hardening Tests (Zero Panics, Zero OOMs)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_malformed_inputs_never_panic_or_oom() {
    // (a) SPIR-V: huge bound u32::MAX must NOT OOM; duplicate IDs caught in Sparse tier too.
    let mut oom_attempt = all_compute_kernels().remove(0).spirv;
    oom_attempt[3] = u32::MAX;
    assert!(validate_spirv_module(&oom_attempt).is_ok());

    // Inject duplicate result ID (OpTypeVoid %1) into Sparse-tier module.
    let mut dup_sparse = oom_attempt.clone();
    let dup_inst = (2u32 << 16) | (op::TYPE_VOID as u32);
    dup_sparse.insert(5, 1); // duplicate ID 1 (ext_glsl)
    dup_sparse.insert(5, dup_inst);
    assert_eq!(
        validate_spirv_module(&dup_sparse),
        Err(SpirvError::DuplicateSsaId(1))
    );

    // Zero word count, invalid bound 0, non-zero schema, truncated header, C0/DEL/C1 entry point.
    assert_eq!(validate_spirv_module(&[1, 2, 3]), Err(SpirvError::TooShort));
    assert_eq!(
        validate_spirv_module(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 0, 0]),
        Err(SpirvError::InvalidBound(0))
    );
    assert_eq!(
        validate_spirv_module(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 1]),
        Err(SpirvError::NonZeroSchema(1))
    );
    assert_eq!(
        validate_spirv_module(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 0, 0]),
        Err(SpirvError::ZeroWordCount { word_index: 5 })
    );
    assert_eq!(
        validate_spirv_module(&[
            SPIRV_MAGIC,
            SPIRV_VERSION_1_5,
            0,
            10,
            0,
            (0xFFFFu32 << 16) | 17
        ]),
        Err(SpirvError::TruncatedInstruction {
            word_index: 5,
            word_count: 0xFFFF
        })
    );
    // Non-UTF-8 & C0/DEL/C1 bytes in EntryPoint string never panic.
    let mut bad_utf8_spv = build_compute_spirv_1_5("\x01\x7F\u{0085}k", [64, 1, 1], &[]);
    let stats_ctrl = validate_spirv_module(&bad_utf8_spv).unwrap();
    assert_eq!(stats_ctrl.entry_point_name, "\x01\x7F\u{0085}k");
    // Corrupt one instruction to have raw invalid UTF-8 bytes in EntryPoint literal.
    for w in bad_utf8_spv.iter_mut() {
        if (*w & 0xFF) == 0x01 && ((*w >> 8) & 0xFF) == 0x7F {
            *w = 0x00FF_FE80;
        }
    }
    assert!(validate_spirv_module(&bad_utf8_spv).is_ok());

    // Workgroups 3D folding for extreme u64::MAX never truncates Y or divides by zero.
    assert_eq!(ComputeDispatchPlan::workgroups_1d(u64::MAX, 0), [0, 1, 1]);
    let wg_max = ComputeDispatchPlan::workgroups_1d(u64::MAX, 1);
    assert_eq!(wg_max[0], 65_535);
    assert_eq!(wg_max[1], 65_535);
    assert!(wg_max[2] > 1);

    // (b) MerkleBatch: OOB descriptor must not panic; descriptor limit error is atomic.
    let mut mb = MerkleBatch::new();
    mb.descriptors.push(HashBatchDescriptor {
        file_id: 1,
        chunk_index: 0,
        byte_offset: u32::MAX,
        byte_len: u32::MAX,
    });
    let res = execute_batch_cpu(&mb);
    assert_eq!(res.len(), 1);
    assert!(verify_chunk_parity(&mb, &res).is_ok());
    assert_eq!(
        verify_chunk_parity(&mb, &[]),
        Err(MerkleBatchError::DigestCountMismatch {
            expected: 1,
            actual: 0
        })
    );
    let mut mb_full = MerkleBatch::new();
    mb_full.descriptors.resize(
        MAX_BATCH_DESCRIPTORS,
        HashBatchDescriptor {
            file_id: 0,
            chunk_index: 0,
            byte_offset: 0,
            byte_len: 0,
        },
    );
    assert!(matches!(
        mb_full.push_file(9, b"overflow"),
        Err(MerkleBatchError::BatchDescriptorLimitExceeded { .. })
    ));

    // (c) TextScanBatch: OOB segment descriptor never panics; parity catches mismatches.
    let mut tb = TextScanBatch::new();
    tb.segments.push(TextSegmentDesc {
        binary_id: 7,
        flat_offset: u32::MAX,
        byte_len: u32::MAX,
        vaddr_lo: 0,
        vaddr_hi: 0,
        flags: 0,
    });
    assert!(scan_batch_cpu(&tb).is_empty());
    assert!(matches!(
        verify_scan_parity(
            &tb,
            &[OpcodeViolation {
                binary_id: 7,
                offset: 0,
                kind: OpcodeKind::Wrpkru
            }]
        ),
        Err(ScanError::ParityMismatch {
            cpu_count: 0,
            gpu_count: 1
        })
    ));

    // (d) link_accel: corrupt SymbolHashTable, SymbolInput, MergedStringTable, RelocBatch.
    let zero_tbl = SymbolHashTable {
        capacity: 0,
        buckets: Vec::new(),
        symbols: Vec::new(),
    };
    assert_eq!(zero_tbl.lookup(b"abc", b"abc"), None);

    let non_pow2_tbl = SymbolHashTable {
        capacity: 3,
        buckets: vec![
            SymbolBucket {
                gnu_hash: elf_gnu_hash(b"x"),
                symbol_index: 99,
            };
            3
        ],
        symbols: Vec::new(),
    };
    assert_eq!(non_pow2_tbl.lookup(b"x", b"x"), None);

    let oob_sym_tbl = SymbolHashTable {
        capacity: 4,
        buckets: vec![
            SymbolBucket {
                gnu_hash: elf_gnu_hash(b"x"),
                symbol_index: 999,
            };
            4
        ],
        symbols: Vec::new(),
    };
    assert_eq!(oob_sym_tbl.lookup(b"x", b"x"), None);

    let oob_sym = SymbolInput {
        name_offset: u32::MAX,
        name_len: u32::MAX,
        value: 0,
        size: 0,
        section_idx: 0,
        binding: 0,
        sym_type: 0,
        object_id: 0,
    };
    assert_eq!(oob_sym.name(b"pool"), b"");
    let _ = EMPTY_BUCKET;

    let mst = MergedStringTable {
        data: b"hi\0".to_vec(),
        remaps: Vec::new(),
        unique_count: 1,
        input_count: 1,
    };
    assert_eq!(
        mst.slice_for(&StringRemap {
            object_id: 0,
            old_offset: 0,
            new_offset: u32::MAX,
            len: u32::MAX,
            hash: 0,
        }),
        b""
    );

    let mut oob_reloc = RelocBatch::new(0, 0);
    oob_reloc.push(RelocEntry {
        target_offset: u32::MAX,
        place_vaddr: 0,
        symbol_vaddr: 0,
        addend: 0,
        kind: RelocKind::Abs64,
    });
    let mut small_img = [0u8; 16];
    assert!(matches!(
        oob_reloc.apply_relocations_cpu(&mut small_img),
        Err(RelocError::OutOfBounds {
            index: 0,
            width: 8,
            ..
        })
    ));

    // (e) pack_accel: cross-block LZ4 back-reference attempt & zip-bomb rejection.
    // Block 0 outputs 4 bytes "AAAA". Block 1 tries to back-reference offset=2 before emitting any literals!
    let cross_blk_arch = PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: 8,
        blocks: vec![
            BlockFrameDesc {
                compressed_offset: 0,
                compressed_len: 4,
                uncompressed_len: 4,
                crc32: crc32_ieee(b"AAAA"),
                codec: BlockCodec::Raw,
            },
            BlockFrameDesc {
                compressed_offset: 4,
                compressed_len: 3,
                uncompressed_len: 4,
                crc32: crc32_ieee(b"AAAA"),
                codec: BlockCodec::Lz4Block,
            },
        ],
        // Block 1: token=0x00 (0 lits, match_len=4), offset=2 -> MUST FAIL (cannot read block 0!)
        data: vec![b'A', b'A', b'A', b'A', 0x00, 0x02, 0x00],
        payload_crc32: crc32_ieee(b"AAAAAAAA"),
        payload_sha256: sha256(b"AAAAAAAA"),
    };
    assert_eq!(
        decompress_archive_cpu(&cross_blk_arch),
        Err(PackError::CorruptLz4Stream)
    );

    // Zip-bomb: declared uncompressed_len = u32::MAX exceeds total_uncompressed_len = 8.
    let zip_bomb = PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: 8,
        blocks: vec![BlockFrameDesc {
            compressed_offset: 0,
            compressed_len: 4,
            uncompressed_len: u32::MAX,
            crc32: 0,
            codec: BlockCodec::Lz4Block,
        }],
        data: vec![0x10, b'A', 0x01, 0x00],
        payload_crc32: 0,
        payload_sha256: [0u8; 32],
    };
    assert!(matches!(
        decompress_archive_cpu(&zip_bomb),
        Err(PackError::DecompressedLengthMismatch { .. })
    ));

    // Apply delta empty & tiny sanity
    let d_empty = compute_delta_cpu(b"", b"");
    assert_eq!(apply_delta_cpu(b"", &d_empty).unwrap(), b"");
}

// ---------------------------------------------------------------------------
// 3. `--release` `black_box` BEFORE -> AFTER Benchmarks (`--ignored --nocapture`)
// ---------------------------------------------------------------------------

fn bench_pair_median_ns(
    warmup: usize,
    trials: usize,
    iters_before: usize,
    iters_after: usize,
    mut f_before: impl FnMut(),
    mut f_after: impl FnMut(),
) -> (f64, f64) {
    for _ in 0..warmup {
        f_before();
        f_after();
    }
    let mut b_samples = Vec::with_capacity(trials);
    let mut a_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters_before {
            f_before();
        }
        b_samples.push(t0.elapsed().as_nanos() as f64 / iters_before as f64);

        let t1 = Instant::now();
        for _ in 0..iters_after {
            f_after();
        }
        a_samples.push(t1.elapsed().as_nanos() as f64 / iters_after as f64);
    }
    b_samples.sort_by(|a, b| a.total_cmp(b));
    a_samples.sort_by(|a, b| a.total_cmp(b));
    (b_samples[b_samples.len() / 2], a_samples[a_samples.len() / 2])
}

fn ref_lz4_decompress_block(compressed: &[u8], expected_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(expected_len);
    let mut ip = 0usize;
    while ip < compressed.len() {
        let token = compressed[ip];
        ip += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let extra = compressed[ip] as usize;
                ip += 1;
                lit_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }
        out.extend_from_slice(&compressed[ip..ip + lit_len]);
        ip += lit_len;
        if ip == compressed.len() {
            break;
        }
        let offset = u16::from_le_bytes([compressed[ip], compressed[ip + 1]]) as usize;
        ip += 2;
        let mut match_len = (token & 0x0F) as usize + 4;
        if (token & 0x0F) == 15 {
            loop {
                let extra = compressed[ip] as usize;
                ip += 1;
                match_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }
        let start = out.len() - offset;
        for i in 0..match_len {
            let b = out[start + i];
            out.push(b);
        }
    }
    out
}

fn ref_hash_file_tree_cpu(files: &[(u32, u64, &[u8])]) -> (Vec<FileTreeEntry>, [u8; 32]) {
    let mut entries = Vec::with_capacity(files.len());
    let mut roots = Vec::with_capacity(files.len());
    for &(file_id, path_hash, data) in files {
        let mut batch = MerkleBatch::new();
        let cc = batch.push_file(file_id, data).unwrap_or(0);
        let mut chunk_digests = Vec::with_capacity(batch.descriptors.len());
        for d in &batch.descriptors {
            let start = d.byte_offset as usize;
            let end = start + d.byte_len as usize;
            let mut buf = Vec::with_capacity(5 + (end - start));
            buf.push(DOMAIN_LEAF);
            buf.extend_from_slice(&d.chunk_index.to_le_bytes());
            buf.extend_from_slice(&batch.payload[start..end]);
            chunk_digests.push(ChunkDigest(ref_sha256(&buf)));
        }
        let root_digest = if chunk_digests.is_empty() {
            ref_sha256(&[DOMAIN_LEAF])
        } else {
            let mut lvl: Vec<[u8; 32]> = chunk_digests.iter().map(|d| d.0).collect();
            while lvl.len() > 1 {
                let mut next = Vec::with_capacity(lvl.len().div_ceil(2));
                let mut i = 0;
                while i < lvl.len() {
                    if i + 1 < lvl.len() {
                        let mut b = [0u8; 65];
                        b[0] = DOMAIN_NODE;
                        b[1..33].copy_from_slice(&lvl[i]);
                        b[33..65].copy_from_slice(&lvl[i + 1]);
                        next.push(ref_sha256(&b));
                    } else {
                        next.push(lvl[i]);
                    }
                    i += 2;
                }
                lvl = next;
            }
            lvl[0]
        };
        entries.push(FileTreeEntry {
            file_id,
            path_hash,
            root_digest,
            byte_len: data.len() as u64,
            chunk_count: cc,
        });
        roots.push(root_digest);
    }
    let tree_root = if roots.is_empty() {
        ref_sha256(&[DOMAIN_LEAF])
    } else {
        let mut lvl = roots;
        while lvl.len() > 1 {
            let mut next = Vec::with_capacity(lvl.len().div_ceil(2));
            let mut i = 0;
            while i < lvl.len() {
                if i + 1 < lvl.len() {
                    let mut b = [0u8; 65];
                    b[0] = DOMAIN_NODE;
                    b[1..33].copy_from_slice(&lvl[i]);
                    b[33..65].copy_from_slice(&lvl[i + 1]);
                    next.push(ref_sha256(&b));
                } else {
                    next.push(lvl[i]);
                }
                i += 2;
            }
            lvl = next;
        }
        lvl[0]
    };
    (entries, tree_root)
}

fn report(label: &str, before_ns: f64, after_ns: f64) {
    let speedup = before_ns / after_ns.max(0.1);
    println!(
        "{label:<36} | BEFORE: {before_ns:>11.1} ns | AFTER: {after_ns:>11.1} ns | {speedup:>6.2}x"
    );
}

#[test]
#[ignore]
fn bench_build_gpu_before_after_release() {
    let mut rng = XorShift64(0x1337_C0DE_CAFE_BEEF);
    println!("\n=== sex-build-gpu BEFORE -> AFTER (--release black_box interleaved median) ===");

    // 1. SHA-256 1 MiB
    let buf1m = rng.fill(1024 * 1024);
    let (b_sha, a_sha) = bench_pair_median_ns(
        2,
        7,
        1,
        1,
        || {
            black_box(ref_sha256(black_box(&buf1m)));
        },
        || {
            black_box(sha256(black_box(&buf1m)));
        },
    );
    report("merkle: sha256 (1 MiB)", b_sha, a_sha);

    // 2. hash_file_tree_cpu (512 files x 4 KiB = 2 MiB)
    let file_blobs: Vec<Vec<u8>> = (0..512).map(|_| rng.fill(4096)).collect();
    let files_ref: Vec<(u32, u64, &[u8])> = file_blobs
        .iter()
        .enumerate()
        .map(|(i, b)| (i as u32, (i as u64) * 31, b.as_slice()))
        .collect();
    let (b_tree, a_tree) = bench_pair_median_ns(
        1,
        5,
        1,
        1,
        || {
            black_box(ref_hash_file_tree_cpu(black_box(&files_ref)));
        },
        || {
            black_box(hash_file_tree_cpu(black_box(&files_ref)));
        },
    );
    report("merkle: hash_file_tree (512x4KiB)", b_tree, a_tree);

    // 3. diff_trees 10k sorted entries
    let mut old_t = Vec::with_capacity(10_000);
    let mut new_t = Vec::with_capacity(10_000);
    for i in 0..10_000u32 {
        let mut d = [0u8; 32];
        d[0..4].copy_from_slice(&i.to_le_bytes());
        old_t.push(FileTreeEntry {
            file_id: i * 2,
            path_hash: i as u64,
            root_digest: d,
            byte_len: 4096,
            chunk_count: 1,
        });
        if i % 100 != 0 {
            let mut d2 = d;
            if i % 50 == 0 {
                d2[31] ^= 1;
            }
            new_t.push(FileTreeEntry {
                file_id: i * 2,
                path_hash: i as u64,
                root_digest: d2,
                byte_len: 4096,
                chunk_count: 1,
            });
        } else {
            new_t.push(FileTreeEntry {
                file_id: i * 2 + 1,
                path_hash: i as u64,
                root_digest: d,
                byte_len: 4096,
                chunk_count: 1,
            });
        }
    }
    let (b_diff, a_diff) = bench_pair_median_ns(
        2,
        7,
        3,
        10,
        || {
            black_box(ref_diff_trees(black_box(&old_t), black_box(&new_t)));
        },
        || {
            black_box(diff_trees(black_box(&old_t), black_box(&new_t)));
        },
    );
    report("merkle: diff_trees (10k sorted)", b_diff, a_diff);

    // 4. opcode_scan 4 MiB realistic x86 .text (~1% 0x0F)
    let mut text4m = rng.fill(4 * 1024 * 1024);
    for b in text4m.iter_mut() {
        if *b == 0x0F {
            *b = 0x90;
        }
    }
    for idx in (0..text4m.len() - 4).step_by(97) {
        text4m[idx] = 0x0F;
        text4m[idx + 1] = 0x84;
    }
    text4m[1_000_000..1_000_003].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    let (b_scan, a_scan) = bench_pair_median_ns(
        2,
        7,
        2,
        5,
        || {
            black_box(ref_scan_segment_swar_1x(1, black_box(&text4m)));
        },
        || {
            black_box(scan_segment_swar(1, black_box(&text4m)));
        },
    );
    report("opcode: scan_segment_swar (4 MiB)", b_scan, a_scan);

    // 5. link_accel: merge_string_sections_cpu (32k strings, 4k unique)
    let mut sections = Vec::with_capacity(64);
    for obj in 0..64u32 {
        let mut data = Vec::with_capacity(16384);
        for s in 0..500u32 {
            let id = (obj * 37 + s) % 4000;
            data.extend_from_slice(format!("sexos_symbol_section_rodata_str_{id:05}\0").as_bytes());
        }
        sections.push(StringSectionInput {
            object_id: obj,
            data,
        });
    }
    let (b_merge, a_merge) = bench_pair_median_ns(
        1,
        5,
        1,
        1,
        || {
            black_box(ref_merge_string_sections_cpu(black_box(&sections)));
        },
        || {
            black_box(merge_string_sections_cpu(black_box(&sections)));
        },
    );
    report("link: merge_string_sections (32k)", b_merge, a_merge);

    // 6. pack_accel: LZ4 compress structured/random + decompress (64 KiB)
    let mut lz4_comp = Vec::with_capacity(65_536);
    for i in 0..4096u32 {
        lz4_comp.extend_from_slice(b"SEXOS_ELF64_");
        lz4_comp.extend_from_slice(&i.to_le_bytes());
    }
    let lz4_rand = rng.fill(65_536);
    let lz4_encoded = lz4_compress_block(&lz4_comp);
    let (b_lz4_s, a_lz4_s) = bench_pair_median_ns(
        2,
        7,
        5,
        20,
        || {
            black_box(ref_lz4_compress_block(black_box(&lz4_comp)));
        },
        || {
            black_box(lz4_compress_block(black_box(&lz4_comp)));
        },
    );
    report("pack: lz4_compress 64KiB struct", b_lz4_s, a_lz4_s);

    let (b_lz4_r, a_lz4_r) = bench_pair_median_ns(
        2,
        7,
        5,
        50,
        || {
            black_box(ref_lz4_compress_block(black_box(&lz4_rand)));
        },
        || {
            black_box(lz4_compress_block(black_box(&lz4_rand)));
        },
    );
    report("pack: lz4_compress 64KiB random", b_lz4_r, a_lz4_r);

    let (b_lz4_d, a_lz4_d) = bench_pair_median_ns(
        2,
        7,
        10,
        25,
        || {
            black_box(ref_lz4_decompress_block(black_box(&lz4_encoded), 65_536));
        },
        || {
            black_box(lz4_decompress_block(black_box(&lz4_encoded), 65_536).unwrap());
        },
    );
    report("pack: lz4_decompress 64KiB", b_lz4_d, a_lz4_d);

    // 7. spirv: build_compute_spirv_1_5 (3 SSBO)
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "descriptors",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "payload",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "digests_out",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let (b_spv, a_spv) = bench_pair_median_ns(
        5,
        7,
        500,
        1000,
        || {
            black_box(ref_build_spirv_1_5(
                "merkle_chunk_hash",
                [256, 1, 1],
                black_box(&bindings),
            ));
        },
        || {
            black_box(build_compute_spirv_1_5(
                "merkle_chunk_hash",
                [256, 1, 1],
                black_box(&bindings),
            ));
        },
    );
    report("spirv: build_compute_spirv_1_5", b_spv, a_spv);
}
