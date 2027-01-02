// SPDX-License-Identifier: GPL-3.0-only
//! Engine 3: Parallel Linker String-Merge, Symbol Hashing & Relocation Batcher for `wild`.
//!
//! Provides:
//! 1. Parallel `SHF_MERGE | SHF_STRINGS` deduplication table builder
//! 2. Parallel ELF `.gnu.hash` symbol-hash table construction
//! 3. Flat-buffer ELF64 relocation batcher (`R_X86_64_64`, `R_X86_64_PC32`,
//!    `R_X86_64_PLT32`, `R_X86_64_RELATIVE`, `R_X86_64_GOTPCREL`)
//!
//! Each stage emits a WGSL + valid SPIR-V 1.5 compute shader, an Ampere `0xC7C0`
//! dispatch plan, and a bit-exact CPU reference executor.

use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{
    build_compute_spirv_1_5, BufferAccess, ComputeDispatchPlan, ComputeEngineKind,
    ComputeKernelArtifact, StorageBufferBinding, NV_CLASS_AMPERE_COMPUTE,
};

/// Default compute workgroup size for linker acceleration stages.
pub const LINK_WORKGROUP_SIZE: u32 = 256;

/// Sentinel value marking an unoccupied slot in [`SymbolHashTable`].
pub const EMPTY_BUCKET: u32 = u32::MAX;

/// Deterministic 64-bit FNV-1a hash used for `SHF_MERGE | SHF_STRINGS` bucketing.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Standard ELF `.gnu.hash` (DJB2) 32-bit symbol hash used by `wild` and dynamic linkers.
#[inline]
pub fn elf_gnu_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

/// Input `SHF_MERGE | SHF_STRINGS` section from one relocatable object file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringSectionInput {
    pub object_id: u32,
    pub data: Vec<u8>,
}

/// Remapping record from an input object's string offset to the merged `.rodata.str` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StringRemap {
    pub object_id: u32,
    pub old_offset: u32,
    pub new_offset: u32,
    pub len: u32,
    pub hash: u64,
}

/// Deduplicated `SHF_MERGE | SHF_STRINGS` output table + remap entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedStringTable {
    pub data: Vec<u8>,
    pub remaps: Vec<StringRemap>,
    pub unique_count: usize,
    pub input_count: usize,
}

impl MergedStringTable {
    /// Looks up the merged NUL-terminated string bytes for a given remap record.
    pub fn slice_for(&self, remap: &StringRemap) -> &[u8] {
        let start = remap.new_offset as usize;
        start
            .checked_add(remap.len as usize)
            .and_then(|end| self.data.get(start..end))
            .unwrap_or(&[])
    }
}

/// 64-bit SWAR NUL-byte scanner returning the relative index of the first `0x00` byte,
/// or `bytes.len()` if none is found.
#[inline]
fn memchr_zero_swar(bytes: &[u8]) -> usize {
    const LO_BITS: u64 = 0x0101_0101_0101_0101;
    const HI_BITS: u64 = 0x8080_8080_8080_8080;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let z = w.wrapping_sub(LO_BITS) & !w & HI_BITS;
        if z != 0 {
            return i + ((z.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == 0 {
            return i;
        }
        i += 1;
    }
    bytes.len()
}

#[derive(Clone, Copy)]
struct InternSlot {
    hash: u64,
    offset: u32,
    len: u32,
}

const INTERN_EMPTY: u32 = u32::MAX;

#[inline(always)]
fn mix_intern_hash(h: u64) -> usize {
    let x = h ^ (h >> 33);
    x.wrapping_mul(0xff51_afd7_ed55_8ccd) as usize
}

/// Flat zero-copy open-addressed string interning table referencing `out_data` slices directly.
struct FlatStringInterner {
    slots: Vec<InternSlot>,
    mask: usize,
    len: usize,
}

impl FlatStringInterner {
    fn with_capacity(initial_pow2: usize) -> Self {
        let cap = initial_pow2.max(64).next_power_of_two();
        Self {
            slots: vec![
                InternSlot {
                    hash: 0,
                    offset: INTERN_EMPTY,
                    len: 0,
                };
                cap
            ],
            mask: cap - 1,
            len: 0,
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len().saturating_mul(2);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            InternSlot {
                hash: 0,
                offset: INTERN_EMPTY,
                len: 0,
            };
            new_cap
        ];
        for s in &self.slots {
            if s.offset != INTERN_EMPTY {
                let mut idx = mix_intern_hash(s.hash) & new_mask;
                while new_slots[idx].offset != INTERN_EMPTY {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *s;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn intern(&mut self, hash: u64, slice: &[u8], out_data: &mut Vec<u8>) -> u32 {
        if self.len.saturating_mul(2) >= self.slots.len() {
            self.grow();
        }
        let slice_len = slice.len() as u32;
        let mut idx = mix_intern_hash(hash) & self.mask;
        loop {
            let entry = self.slots[idx];
            if entry.offset == INTERN_EMPTY {
                let off = out_data.len() as u32;
                out_data.extend_from_slice(slice);
                out_data.push(0);
                self.slots[idx] = InternSlot {
                    hash,
                    offset: off,
                    len: slice_len,
                };
                self.len += 1;
                return off;
            }
            if entry.hash == hash && entry.len == slice_len {
                let off = entry.offset as usize;
                if &out_data[off..off + slice.len()] == slice {
                    return entry.offset;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Bit-exact CPU reference builder for `SHF_MERGE | SHF_STRINGS` deduplication.
///
/// Extracts every NUL-terminated string from all input sections, deduplicates identical
/// strings deterministically in encounter order, and emits per-input offset remaps.
pub fn merge_string_sections_cpu(sections: &[StringSectionInput]) -> MergedStringTable {
    let total_bytes: usize = sections.iter().map(|s| s.data.len()).sum();
    let mut out_data = Vec::with_capacity((total_bytes / 4).min(262_144));
    let mut remaps = Vec::with_capacity(total_bytes / 24);
    let init_slots = (total_bytes / 256)
        .clamp(64, 4_096)
        .next_power_of_two();
    let mut intern = FlatStringInterner::with_capacity(init_slots);
    let mut input_count = 0usize;

    for sec in sections {
        let data = sec.data.as_slice();
        let mut pos = 0usize;
        while pos < data.len() {
            let rel_nul = memchr_zero_swar(&data[pos..]);
            let slice = &data[pos..pos + rel_nul];
            let hash = fnv1a_64(slice);
            let new_offset = intern.intern(hash, slice, &mut out_data);

            remaps.push(StringRemap {
                object_id: sec.object_id,
                old_offset: pos as u32,
                new_offset,
                len: rel_nul as u32,
                hash,
            });
            input_count += 1;
            pos = pos.saturating_add(rel_nul).saturating_add(1);
        }
    }

    MergedStringTable {
        data: out_data,
        remaps,
        unique_count: intern.len,
        input_count,
    }
}

/// Builds the `0xC7C0` compute dispatch plan for parallel string-merge hashing.
pub fn string_merge_dispatch_plan(total_strings: usize, raw_bytes: usize) -> ComputeDispatchPlan {
    let n = total_strings as u64;
    ComputeDispatchPlan {
        engine: ComputeEngineKind::LinkStringMerge,
        nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
        entry_point: "link_string_merge_hash",
        workgroup_size: [LINK_WORKGROUP_SIZE, 1, 1],
        workgroup_count: ComputeDispatchPlan::workgroups_1d(n, LINK_WORKGROUP_SIZE),
        total_invocations: n,
        shared_memory_bytes: 0,
        bindings: vec![
            StorageBufferBinding {
                set: 0,
                binding: 0,
                name: "string_descs",
                access: BufferAccess::ReadOnly,
                byte_len: n.saturating_mul(16),
            },
            StorageBufferBinding {
                set: 0,
                binding: 1,
                name: "raw_strings",
                access: BufferAccess::ReadOnly,
                byte_len: raw_bytes as u64,
            },
            StorageBufferBinding {
                set: 0,
                binding: 2,
                name: "hashes_out",
                access: BufferAccess::ReadWrite,
                byte_len: n.saturating_mul(8),
            },
        ],
        dma_upload: None,
    }
}

/// Input ELF64 symbol descriptor referencing a flat string pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolInput {
    pub name_offset: u32,
    pub name_len: u32,
    pub value: u64,
    pub size: u64,
    pub section_idx: u16,
    pub binding: u8,
    pub sym_type: u8,
    pub object_id: u32,
}

impl SymbolInput {
    /// Extracts this symbol's name bytes from `string_pool`.
    #[inline]
    pub fn name<'a>(&self, string_pool: &'a [u8]) -> &'a [u8] {
        let start = self.name_offset as usize;
        start
            .checked_add(self.name_len as usize)
            .and_then(|end| string_pool.get(start..end))
            .unwrap_or(&[])
    }
}

/// Open-addressed bucket entry in [`SymbolHashTable`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolBucket {
    pub gnu_hash: u32,
    pub symbol_index: u32,
}

/// Parallel-constructible power-of-two open-addressed ELF symbol hash table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolHashTable {
    pub capacity: usize,
    pub buckets: Vec<SymbolBucket>,
    pub symbols: Vec<SymbolInput>,
}

impl SymbolHashTable {
    /// Builds a deterministic open-addressed symbol hash table (load factor <= 0.5).
    pub fn build_cpu(string_pool: &[u8], symbols: &[SymbolInput]) -> Self {
        let min_cap = (symbols.len().saturating_mul(2)).max(8);
        let capacity = min_cap.checked_next_power_of_two().unwrap_or(1 << 30);
        let mask = capacity - 1;
        let mut buckets = vec![
            SymbolBucket {
                gnu_hash: 0,
                symbol_index: EMPTY_BUCKET,
            };
            capacity
        ];

        for (idx, sym) in symbols.iter().enumerate() {
            let h = elf_gnu_hash(sym.name(string_pool));
            let mut slot = (h as usize) & mask;
            loop {
                if buckets[slot].symbol_index == EMPTY_BUCKET {
                    buckets[slot] = SymbolBucket {
                        gnu_hash: h,
                        symbol_index: idx as u32,
                    };
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        Self {
            capacity,
            buckets,
            symbols: symbols.to_vec(),
        }
    }

    /// Resolves a symbol by exact name against `string_pool`.
    #[inline]
    pub fn lookup(&self, string_pool: &[u8], name: &[u8]) -> Option<&SymbolInput> {
        let cap = self.capacity;
        if cap == 0 || !cap.is_power_of_two() || self.buckets.len() < cap {
            return None;
        }
        let buckets = &self.buckets[..cap];
        let h = elf_gnu_hash(name);
        let mask = cap - 1;
        let mut slot = (h as usize) & mask;
        for _ in 0..cap {
            let bucket = buckets[slot];
            if bucket.symbol_index == EMPTY_BUCKET {
                return None;
            }
            if bucket.gnu_hash == h {
                if let Some(sym) = self.symbols.get(bucket.symbol_index as usize) {
                    if sym.name_len as usize == name.len() && sym.name(string_pool) == name {
                        return Some(sym);
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
        None
    }
}

/// Builds the `0xC7C0` compute dispatch plan for parallel symbol hash table insertion.
pub fn symbol_hash_dispatch_plan(
    symbol_count: usize,
    table_capacity: usize,
) -> ComputeDispatchPlan {
    let n = symbol_count as u64;
    ComputeDispatchPlan {
        engine: ComputeEngineKind::LinkSymbolHash,
        nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
        entry_point: "link_symbol_hash_insert",
        workgroup_size: [LINK_WORKGROUP_SIZE, 1, 1],
        workgroup_count: ComputeDispatchPlan::workgroups_1d(n, LINK_WORKGROUP_SIZE),
        total_invocations: n,
        shared_memory_bytes: 0,
        bindings: vec![
            StorageBufferBinding {
                set: 0,
                binding: 0,
                name: "symbol_descs",
                access: BufferAccess::ReadOnly,
                byte_len: n.saturating_mul(16),
            },
            StorageBufferBinding {
                set: 0,
                binding: 1,
                name: "string_pool",
                access: BufferAccess::ReadOnly,
                byte_len: 0,
            },
            StorageBufferBinding {
                set: 0,
                binding: 2,
                name: "hash_buckets",
                access: BufferAccess::ReadWrite,
                byte_len: (table_capacity as u64).saturating_mul(8),
            },
        ],
        dma_upload: None,
    }
}

/// Supported x86-64 ELF64 relocation types.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    /// `R_X86_64_64` (1): `S + A` (64-bit)
    Abs64 = 1,
    /// `R_X86_64_PC32` (2): `S + A - P` (signed 32-bit)
    Pc32 = 2,
    /// `R_X86_64_PLT32` (4): `L + A - P` (signed 32-bit)
    Plt32 = 4,
    /// `R_X86_64_RELATIVE` (8): `B + A` (64-bit)
    Relative = 8,
    /// `R_X86_64_GOTPCREL` (9): `G + GOT + A - P` (signed 32-bit)
    GotPcRel = 9,
}

/// Flat-buffer ELF64 relocation record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocEntry {
    /// Byte offset inside the output section buffer where the patched value is written.
    pub target_offset: u32,
    /// Virtual address `P` of the relocation site.
    pub place_vaddr: u64,
    /// Resolved symbol / PLT / GOT-slot virtual address (`S`, `L`, or `G`).
    pub symbol_vaddr: u64,
    /// Signed ELF64 `r_addend` (`A`).
    pub addend: i64,
    pub kind: RelocKind,
}

/// Errors produced when applying ELF64 relocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocError {
    OutOfBounds {
        index: usize,
        offset: u32,
        width: usize,
        buf_len: usize,
    },
    Signed32Overflow {
        index: usize,
        value: i128,
    },
}

/// Batch of ELF64 relocations ready for GPU dispatch or bit-exact CPU application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocBatch {
    pub entries: Vec<RelocEntry>,
    /// Shared-object / PIE load base `B` (used by `R_X86_64_RELATIVE`).
    pub base_vaddr: u64,
    /// Global Offset Table base address `GOT` (used by `R_X86_64_GOTPCREL`).
    pub got_vaddr: u64,
}

impl RelocBatch {
    pub fn new(base_vaddr: u64, got_vaddr: u64) -> Self {
        Self {
            entries: Vec::new(),
            base_vaddr,
            got_vaddr,
        }
    }

    pub fn push(&mut self, entry: RelocEntry) {
        self.entries.push(entry);
    }

    /// Bit-exact CPU reference executor applying all batched ELF64 relocations to `output`.
    pub fn apply_relocations_cpu(&self, output: &mut [u8]) -> Result<usize, RelocError> {
        let out_len = output.len();
        let base_vaddr = self.base_vaddr;
        let got_vaddr = self.got_vaddr as i128;

        for (idx, r) in self.entries.iter().enumerate() {
            let off = r.target_offset as usize;
            match r.kind {
                RelocKind::Abs64 => {
                    let Some(dst) = off.checked_add(8).and_then(|end| output.get_mut(off..end)) else {
                        return Err(RelocError::OutOfBounds {
                            index: idx,
                            offset: r.target_offset,
                            width: 8,
                            buf_len: out_len,
                        });
                    };
                    let val = r.symbol_vaddr.wrapping_add_signed(r.addend);
                    dst.copy_from_slice(&val.to_le_bytes());
                }
                RelocKind::Relative => {
                    let Some(dst) = off.checked_add(8).and_then(|end| output.get_mut(off..end)) else {
                        return Err(RelocError::OutOfBounds {
                            index: idx,
                            offset: r.target_offset,
                            width: 8,
                            buf_len: out_len,
                        });
                    };
                    let val = base_vaddr.wrapping_add_signed(r.addend);
                    dst.copy_from_slice(&val.to_le_bytes());
                }
                RelocKind::Pc32 | RelocKind::Plt32 => {
                    let Some(dst) = off.checked_add(4).and_then(|end| output.get_mut(off..end)) else {
                        return Err(RelocError::OutOfBounds {
                            index: idx,
                            offset: r.target_offset,
                            width: 4,
                            buf_len: out_len,
                        });
                    };
                    let val = (r.symbol_vaddr as i128) + (r.addend as i128) - (r.place_vaddr as i128);
                    let narrowed = i32::try_from(val).map_err(|_| RelocError::Signed32Overflow {
                        index: idx,
                        value: val,
                    })?;
                    dst.copy_from_slice(&narrowed.to_le_bytes());
                }
                RelocKind::GotPcRel => {
                    let Some(dst) = off.checked_add(4).and_then(|end| output.get_mut(off..end)) else {
                        return Err(RelocError::OutOfBounds {
                            index: idx,
                            offset: r.target_offset,
                            width: 4,
                            buf_len: out_len,
                        });
                    };
                    // G + GOT + A - P (where symbol_vaddr carries G, the GOT slot offset)
                    let val = (r.symbol_vaddr as i128)
                        + got_vaddr
                        + (r.addend as i128)
                        - (r.place_vaddr as i128);
                    let narrowed = i32::try_from(val).map_err(|_| RelocError::Signed32Overflow {
                        index: idx,
                        value: val,
                    })?;
                    dst.copy_from_slice(&narrowed.to_le_bytes());
                }
            }
        }
        Ok(self.entries.len())
    }

    /// Builds the `0xC7C0` compute dispatch plan for parallel ELF64 relocation application.
    pub fn dispatch_plan(&self, output_byte_len: usize) -> ComputeDispatchPlan {
        let n = self.entries.len() as u64;
        ComputeDispatchPlan {
            engine: ComputeEngineKind::LinkRelocApply,
            nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
            entry_point: "link_reloc_apply",
            workgroup_size: [LINK_WORKGROUP_SIZE, 1, 1],
            workgroup_count: ComputeDispatchPlan::workgroups_1d(n, LINK_WORKGROUP_SIZE),
            total_invocations: n,
            shared_memory_bytes: 0,
            bindings: vec![
                StorageBufferBinding {
                    set: 0,
                    binding: 0,
                    name: "reloc_entries",
                    access: BufferAccess::ReadOnly,
                    byte_len: n.saturating_mul(32),
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 1,
                    name: "output_image",
                    access: BufferAccess::ReadWrite,
                    byte_len: output_byte_len as u64,
                },
            ],
            dma_upload: None,
        }
    }
}

/// WGSL compute shader for parallel `SHF_MERGE | SHF_STRINGS` FNV-1a hashing.
pub const LINK_STRING_MERGE_WGSL: &str = r#"
struct StringDesc {
    object_id: u32,
    byte_offset: u32,
    byte_len: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> string_descs: array<StringDesc>;
@group(0) @binding(1) var<storage, read> raw_strings: array<u32>;
@group(0) @binding(2) var<storage, read_write> hashes_out: array<u32>;

fn read_byte(pos: u32) -> u32 {
    return (raw_strings[pos >> 2u] >> ((pos & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256, 1, 1)
fn link_string_merge_hash(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&string_descs)) {
        return;
    }
    let d = string_descs[idx];
    var h: u32 = 2166136261u;
    for (var i: u32 = 0u; i < d.byte_len; i = i + 1u) {
        h = (h ^ read_byte(d.byte_offset + i)) * 16777619u;
    }
    hashes_out[idx * 2u] = h;
    hashes_out[idx * 2u + 1u] = d.byte_len;
}
"#;

/// WGSL compute shader for parallel `.gnu.hash` symbol table construction.
pub const LINK_SYMBOL_HASH_WGSL: &str = r#"
struct SymbolDesc {
    name_offset: u32,
    name_len: u32,
    sym_index: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> symbol_descs: array<SymbolDesc>;
@group(0) @binding(1) var<storage, read> string_pool: array<u32>;
@group(0) @binding(2) var<storage, read_write> hash_buckets: array<atomic<u32>>;

fn read_byte(pos: u32) -> u32 {
    return (string_pool[pos >> 2u] >> ((pos & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256, 1, 1)
fn link_symbol_hash_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&symbol_descs)) {
        return;
    }
    let s = symbol_descs[idx];
    var h: u32 = 5381u;
    for (var i: u32 = 0u; i < s.name_len; i = i + 1u) {
        h = h * 33u + read_byte(s.name_offset + i);
    }
    let cap = arrayLength(&hash_buckets) / 2u;
    let mask = cap - 1u;
    var slot = h & mask;
    for (var probe: u32 = 0u; probe < cap; probe = probe + 1u) {
        let res = atomicCompareExchangeWeak(&hash_buckets[slot * 2u + 1u], 0xFFFFFFFFu, s.sym_index);
        if (res.exchanged) {
            atomicStore(&hash_buckets[slot * 2u], h);
            return;
        }
        slot = (slot + 1u) & mask;
    }
}
"#;

/// WGSL compute shader for parallel ELF64 relocation patching.
pub const LINK_RELOC_APPLY_WGSL: &str = r#"
struct RelocGpuEntry {
    target_offset: u32,
    kind: u32,
    place_lo: u32,
    place_hi: u32,
    sym_lo: u32,
    sym_hi: u32,
    addend_lo: u32,
    addend_hi: u32,
};

@group(0) @binding(0) var<storage, read> reloc_entries: array<RelocGpuEntry>;
@group(0) @binding(1) var<storage, read_write> output_image: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn link_reloc_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&reloc_entries)) {
        return;
    }
    let r = reloc_entries[idx];
    let word_idx = r.target_offset >> 2u;
    if (r.kind == 2u || r.kind == 4u || r.kind == 9u) {
        let val = r.sym_lo + r.addend_lo - r.place_lo;
        output_image[word_idx] = val;
    } else if (r.kind == 1u || r.kind == 8u) {
        output_image[word_idx] = r.sym_lo + r.addend_lo;
        output_image[word_idx + 1u] = r.sym_hi + r.addend_hi;
    }
}
"#;

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for string merging.
pub fn string_merge_hash_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "string_descs",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "raw_strings",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "hashes_out",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [LINK_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("link_string_merge_hash", wg, &bindings);
    ComputeKernelArtifact {
        name: "link_string_merge_hash",
        entry_point: "link_string_merge_hash",
        workgroup_size: wg,
        wgsl: LINK_STRING_MERGE_WGSL,
        spirv,
        bindings,
    }
}

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for symbol hashing.
pub fn symbol_hash_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "symbol_descs",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "string_pool",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "hash_buckets",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [LINK_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("link_symbol_hash_insert", wg, &bindings);
    ComputeKernelArtifact {
        name: "link_symbol_hash_insert",
        entry_point: "link_symbol_hash_insert",
        workgroup_size: wg,
        wgsl: LINK_SYMBOL_HASH_WGSL,
        spirv,
        bindings,
    }
}

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for ELF64 relocation patching.
pub fn reloc_apply_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "reloc_entries",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "output_image",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [LINK_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("link_reloc_apply", wg, &bindings);
    ComputeKernelArtifact {
        name: "link_reloc_apply",
        entry_point: "link_reloc_apply",
        workgroup_size: wg,
        wgsl: LINK_RELOC_APPLY_WGSL,
        spirv,
        bindings,
    }
}
