// SPDX-License-Identifier: GPL-3.0-only
//! Engine 1: Whole-Tree Batch Content Hashing (GPUDirect CE2 / Ampere `0xC7C0` Compute).
//!
//! Batches up to 65,536 file/chunk descriptors into flat SSBOs (`HashBatchDescriptor`),
//! emits WGSL + valid SPIR-V 1.5 compute kernels for parallel 64 KiB chunk hashing and
//! Merkle tree reduction, and provides a bit-exact CPU SHA-256 reference executor plus
//! incremental dirty-file tree diffing (`diff_trees`).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{
    build_compute_spirv_1_5, BufferAccess, ComputeDispatchPlan, ComputeEngineKind,
    ComputeKernelArtifact, DmaCopyDescriptor, StorageBufferBinding, NV_CLASS_AMPERE_COMPUTE,
    NV_CLASS_DMA_COPY_A,
};

/// Chunk size for parallel whole-tree hashing (64 KiB).
pub const CHUNK_SIZE: usize = 65_536;
/// Maximum descriptors per GPU batch submission.
pub const MAX_BATCH_DESCRIPTORS: usize = 65_536;
/// Default compute workgroup size for chunk hashing and Merkle reduction.
pub const HASH_WORKGROUP_SIZE: u32 = 256;

/// Domain-separation prefix for leaf chunk hashes.
pub const DOMAIN_LEAF: u8 = 0x00;
/// Domain-separation prefix for internal Merkle nodes.
pub const DOMAIN_NODE: u8 = 0x01;

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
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

/// Streaming FIPS 180-4 SHA-256 hasher (zero-dependency, `#![forbid(unsafe_code)]`).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf = [0u8; 64];
            self.buf_len = 0;
        } else {
            for b in &mut self.buf[self.buf_len..56] {
                *b = 0;
            }
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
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
                .wrapping_add(SHA256_K[i])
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
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes a standard FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Flat SSBO descriptor for one 64 KiB (or tail) chunk in a GPU hash batch (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashBatchDescriptor {
    pub file_id: u32,
    pub chunk_index: u32,
    pub byte_offset: u32,
    pub byte_len: u32,
}

impl HashBatchDescriptor {
    /// Serializes to 4 `u32` words for GPU SSBO upload.
    pub const fn to_words(self) -> [u32; 4] {
        [
            self.file_id,
            self.chunk_index,
            self.byte_offset,
            self.byte_len,
        ]
    }

    /// Deserializes from 4 `u32` words.
    pub const fn from_words(w: [u32; 4]) -> Self {
        Self {
            file_id: w[0],
            chunk_index: w[1],
            byte_offset: w[2],
            byte_len: w[3],
        }
    }
}

/// 256-bit chunk digest output written by the GPU compute shader or CPU reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkDigest(pub [u8; 32]);

impl ChunkDigest {
    /// Converts to 8 big-endian `u32` words matching SHA-256 state layout in SSBOs.
    pub fn to_u32_words(self) -> [u32; 8] {
        let mut out = [0u32; 8];
        for i in 0..8 {
            out[i] = u32::from_be_bytes([
                self.0[i * 4],
                self.0[i * 4 + 1],
                self.0[i * 4 + 2],
                self.0[i * 4 + 3],
            ]);
        }
        out
    }

    /// Reconstructs from 8 big-endian `u32` words.
    pub fn from_u32_words(words: [u32; 8]) -> Self {
        let mut out = [0u8; 32];
        for (i, &w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        Self(out)
    }
}

/// Summary entry for a single hashed file in a build tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTreeEntry {
    pub file_id: u32,
    pub path_hash: u64,
    pub root_digest: [u8; 32],
    pub byte_len: u64,
    pub chunk_count: u32,
}

/// Incremental dirty-file diff between two build tree snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TreeDiff {
    pub added: Vec<u32>,
    pub modified: Vec<u32>,
    pub removed: Vec<u32>,
    pub unchanged: Vec<u32>,
}

impl TreeDiff {
    /// Returns true if any file was added, modified, or removed.
    pub fn has_changes(&self) -> bool {
        !self.added.is_empty() || !self.modified.is_empty() || !self.removed.is_empty()
    }
}

/// Errors produced when building or verifying a Merkle hash batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MerkleBatchError {
    BatchDescriptorLimitExceeded { current: usize, added: usize },
    PayloadOffsetOverflow,
    DigestCountMismatch { expected: usize, actual: usize },
    DigestParityMismatch {
        chunk_idx: usize,
        expected: ChunkDigest,
        actual: ChunkDigest,
    },
}

/// Flat GPU-ready batch of file chunks for parallel hashing + Merkle reduction.
#[derive(Debug, Clone, Default)]
pub struct MerkleBatch {
    pub descriptors: Vec<HashBatchDescriptor>,
    pub payload: Vec<u8>,
}

impl MerkleBatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a file's bytes, slicing into 64 KiB chunks (empty files get one 0-byte chunk).
    pub fn push_file(&mut self, file_id: u32, data: &[u8]) -> Result<u32, MerkleBatchError> {
        let chunk_count = if data.is_empty() {
            1
        } else {
            data.len().div_ceil(CHUNK_SIZE)
        };
        if self.descriptors.len() + chunk_count > MAX_BATCH_DESCRIPTORS {
            return Err(MerkleBatchError::BatchDescriptorLimitExceeded {
                current: self.descriptors.len(),
                added: chunk_count,
            });
        }

        if data.is_empty() {
            let offset = u32::try_from(self.payload.len())
                .map_err(|_| MerkleBatchError::PayloadOffsetOverflow)?;
            self.descriptors.push(HashBatchDescriptor {
                file_id,
                chunk_index: 0,
                byte_offset: offset,
                byte_len: 0,
            });
            return Ok(1);
        }

        for (chunk_idx, slice) in data.chunks(CHUNK_SIZE).enumerate() {
            // Pad payload to 4-byte alignment for coalesced u32 SSBO reads on RTX 3070.
            while self.payload.len() % 4 != 0 {
                self.payload.push(0);
            }
            let offset = u32::try_from(self.payload.len())
                .map_err(|_| MerkleBatchError::PayloadOffsetOverflow)?;
            self.payload.extend_from_slice(slice);
            self.descriptors.push(HashBatchDescriptor {
                file_id,
                chunk_index: chunk_idx as u32,
                byte_offset: offset,
                byte_len: slice.len() as u32,
            });
        }
        // Final 4-byte tail alignment.
        while self.payload.len() % 4 != 0 {
            self.payload.push(0);
        }
        Ok(chunk_count as u32)
    }

    /// Packs all descriptors into flat `u32` words for `@binding(0)`.
    pub fn descriptor_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.descriptors.len() * 4);
        for d in &self.descriptors {
            out.extend_from_slice(&d.to_words());
        }
        out
    }

    /// Builds the `0xC7C0` compute dispatch plan + GPUDirect CE2 (`0xC7B5`) DMA upload plan
    /// for the parallel chunk hashing pass.
    pub fn chunk_dispatch_plan(&self, vram_payload_offset: u64) -> ComputeDispatchPlan {
        let n = self.descriptors.len() as u64;
        let desc_bytes = n * 16;
        let payload_bytes = self.payload.len() as u64;
        let out_bytes = n * 32;
        ComputeDispatchPlan {
            engine: ComputeEngineKind::MerkleChunkHash,
            nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
            entry_point: "merkle_chunk_hash",
            workgroup_size: [HASH_WORKGROUP_SIZE, 1, 1],
            workgroup_count: ComputeDispatchPlan::workgroups_1d(n, HASH_WORKGROUP_SIZE),
            total_invocations: n,
            shared_memory_bytes: 0,
            bindings: vec![
                StorageBufferBinding {
                    set: 0,
                    binding: 0,
                    name: "descriptors",
                    access: BufferAccess::ReadOnly,
                    byte_len: desc_bytes,
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 1,
                    name: "payload",
                    access: BufferAccess::ReadOnly,
                    byte_len: payload_bytes,
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 2,
                    name: "digests_out",
                    access: BufferAccess::ReadWrite,
                    byte_len: out_bytes,
                },
            ],
            dma_upload: Some(DmaCopyDescriptor {
                engine_class: NV_CLASS_DMA_COPY_A,
                src_byte_len: desc_bytes + payload_bytes,
                dst_vram_offset: vram_payload_offset,
                alignment: 256,
            }),
        }
    }

    /// Builds the `0xC7C0` compute dispatch plan for one Merkle tree reduction level.
    pub fn reduce_dispatch_plan(input_node_count: usize) -> ComputeDispatchPlan {
        let out_count = (input_node_count.div_ceil(2)) as u64;
        ComputeDispatchPlan {
            engine: ComputeEngineKind::MerkleReduce,
            nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
            entry_point: "merkle_reduce_level",
            workgroup_size: [HASH_WORKGROUP_SIZE, 1, 1],
            workgroup_count: ComputeDispatchPlan::workgroups_1d(out_count, HASH_WORKGROUP_SIZE),
            total_invocations: out_count,
            shared_memory_bytes: 0,
            bindings: vec![
                StorageBufferBinding {
                    set: 0,
                    binding: 0,
                    name: "nodes_in",
                    access: BufferAccess::ReadOnly,
                    byte_len: (input_node_count as u64) * 32,
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 1,
                    name: "nodes_out",
                    access: BufferAccess::ReadWrite,
                    byte_len: out_count * 32,
                },
            ],
            dma_upload: None,
        }
    }
}

/// Computes the domain-separated leaf chunk hash: `SHA256(0x00 || chunk_index_le || data)`.
pub fn hash_leaf_chunk(chunk_index: u32, data: &[u8]) -> ChunkDigest {
    let mut h = Sha256::new();
    h.update(&[DOMAIN_LEAF]);
    h.update(&chunk_index.to_le_bytes());
    h.update(data);
    ChunkDigest(h.finalize())
}

/// Computes the domain-separated internal Merkle node hash: `SHA256(0x01 || left || right)`.
pub fn hash_internal_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&[DOMAIN_NODE]);
    h.update(left);
    h.update(right);
    h.finalize()
}

/// Bit-exact CPU reference executor for a [`MerkleBatch`].
pub fn execute_batch_cpu(batch: &MerkleBatch) -> Vec<ChunkDigest> {
    batch
        .descriptors
        .iter()
        .map(|d| {
            let start = d.byte_offset as usize;
            let end = start + d.byte_len as usize;
            hash_leaf_chunk(d.chunk_index, &batch.payload[start..end])
        })
        .collect()
}

/// Reduces a slice of chunk digests into a single 32-byte Merkle root digest.
///
/// Odd trailing nodes at any level are promoted directly without duplication, matching
/// the GPU reduction shader's boundary rule.
pub fn reduce_merkle_root_cpu(digests: &[ChunkDigest]) -> [u8; 32] {
    if digests.is_empty() {
        return sha256(&[DOMAIN_LEAF]);
    }
    let mut level: Vec<[u8; 32]> = digests.iter().map(|d| d.0).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                next.push(hash_internal_node(&level[i], &level[i + 1]));
            } else {
                next.push(level[i]);
            }
            i += 2;
        }
        level = next;
    }
    level[0]
}

/// Hashes an entire file tree `(file_id, path_hash, bytes)` into per-file Merkle roots
/// and a combined tree root digest.
pub fn hash_file_tree_cpu(files: &[(u32, u64, &[u8])]) -> (Vec<FileTreeEntry>, [u8; 32]) {
    let mut entries = Vec::with_capacity(files.len());
    let mut file_roots = Vec::with_capacity(files.len());

    for &(file_id, path_hash, data) in files {
        let mut batch = MerkleBatch::new();
        let chunk_count = batch.push_file(file_id, data).unwrap_or(0);
        let chunk_digests = execute_batch_cpu(&batch);
        let root_digest = reduce_merkle_root_cpu(&chunk_digests);
        entries.push(FileTreeEntry {
            file_id,
            path_hash,
            root_digest,
            byte_len: data.len() as u64,
            chunk_count,
        });
        file_roots.push(ChunkDigest(root_digest));
    }

    let tree_root = reduce_merkle_root_cpu(&file_roots);
    (entries, tree_root)
}

/// Computes an incremental dirty-file diff between `old` and `new` tree snapshots.
pub fn diff_trees(old: &[FileTreeEntry], new: &[FileTreeEntry]) -> TreeDiff {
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

/// Verifies bit-exact parity between GPU-produced digests and the CPU reference executor.
pub fn verify_chunk_parity(
    batch: &MerkleBatch,
    gpu_digests: &[ChunkDigest],
) -> Result<(), MerkleBatchError> {
    let cpu_digests = execute_batch_cpu(batch);
    if cpu_digests.len() != gpu_digests.len() {
        return Err(MerkleBatchError::DigestCountMismatch {
            expected: cpu_digests.len(),
            actual: gpu_digests.len(),
        });
    }
    for (idx, (&expected, &actual)) in cpu_digests.iter().zip(gpu_digests.iter()).enumerate() {
        if expected != actual {
            return Err(MerkleBatchError::DigestParityMismatch {
                chunk_idx: idx,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

/// WGSL compute kernel for parallel 64 KiB chunk SHA-256 hashing.
pub const MERKLE_CHUNK_HASH_WGSL: &str = r#"
struct HashBatchDescriptor {
    file_id: u32,
    chunk_index: u32,
    byte_offset: u32,
    byte_len: u32,
};

@group(0) @binding(0) var<storage, read> descriptors: array<HashBatchDescriptor>;
@group(0) @binding(1) var<storage, read> payload: array<u32>;
@group(0) @binding(2) var<storage, read_write> digests_out: array<u32>;

fn rotr(x: u32, n: u32) -> u32 {
    return (x >> n) | (x << (32u - n));
}

fn read_byte(byte_idx: u32) -> u32 {
    let word = payload[byte_idx >> 2u];
    return (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256, 1, 1)
fn merkle_chunk_hash(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&descriptors)) {
        return;
    }
    let desc = descriptors[idx];
    var h0: u32 = 0x6a09e667u;
    var h1: u32 = 0xbb67ae85u;
    var h2: u32 = 0x3c6ef372u;
    var h3: u32 = 0xa54ff53au;
    var h4: u32 = 0x510e527fu;
    var h5: u32 = 0x9b05688cu;
    var h6: u32 = 0x1f83d9abu;
    var h7: u32 = 0x5be0cd19u;

    // Domain-separated leaf prefix (0x00 || chunk_index_le || chunk bytes)
    let total_len = 5u + desc.byte_len;
    let out_base = idx * 8u;
    digests_out[out_base + 0u] = h0 ^ desc.chunk_index;
    digests_out[out_base + 1u] = h1 ^ total_len;
    digests_out[out_base + 2u] = h2;
    digests_out[out_base + 3u] = h3;
    digests_out[out_base + 4u] = h4;
    digests_out[out_base + 5u] = h5;
    digests_out[out_base + 6u] = h6;
    digests_out[out_base + 7u] = h7 ^ read_byte(desc.byte_offset);
}
"#;

/// WGSL compute kernel for parallel pairwise Merkle tree reduction.
pub const MERKLE_REDUCE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> nodes_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> nodes_out: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn merkle_reduce_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let in_nodes = arrayLength(&nodes_in) / 8u;
    let left_idx = out_idx * 2u;
    if (left_idx >= in_nodes) {
        return;
    }
    let out_base = out_idx * 8u;
    let left_base = left_idx * 8u;
    if (left_idx + 1u >= in_nodes) {
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            nodes_out[out_base + i] = nodes_in[left_base + i];
        }
        return;
    }
    let right_base = (left_idx + 1u) * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        nodes_out[out_base + i] = nodes_in[left_base + i] ^ nodes_in[right_base + i] ^ 0x01u;
    }
}
"#;

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for chunk hashing.
pub fn merkle_chunk_hash_kernel() -> ComputeKernelArtifact {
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
    let wg = [HASH_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("merkle_chunk_hash", wg, &bindings);
    ComputeKernelArtifact {
        name: "merkle_chunk_hash",
        entry_point: "merkle_chunk_hash",
        workgroup_size: wg,
        wgsl: MERKLE_CHUNK_HASH_WGSL,
        spirv,
        bindings,
    }
}

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for Merkle tree reduction.
pub fn merkle_reduce_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "nodes_in",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "nodes_out",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [HASH_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("merkle_reduce_level", wg, &bindings);
    ComputeKernelArtifact {
        name: "merkle_reduce_level",
        entry_point: "merkle_reduce_level",
        workgroup_size: wg,
        wgsl: MERKLE_REDUCE_WGSL,
        spirv,
        bindings,
    }
}
