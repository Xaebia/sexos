// SPDX-License-Identifier: GPL-3.0-only
//! Engine 2: Batch `WRPKRU` / `XRSTOR` / `XRSTORS` OS-Image Safety Gate.
//!
//! Packs all `.text` segments of an entire SexOS build into a single flat GPU buffer with
//! per-binary segment descriptors (`TextSegmentDesc`), emits a WGSL + valid SPIR-V 1.5
//! compute shader that scans every byte offset in parallel and writes atomic violation
//! records (`OpcodeViolation { binary_id, offset, kind }`), and provides a bit-exact
//! 64-bit SWAR CPU reference scanner matching `sex_pdx::program_code::refused`.

use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{
    build_compute_spirv_1_5, BufferAccess, ComputeDispatchPlan, ComputeEngineKind,
    ComputeKernelArtifact, DmaCopyDescriptor, StorageBufferBinding, NV_CLASS_AMPERE_COMPUTE,
    NV_CLASS_DMA_COPY_A,
};

/// Default compute workgroup size for parallel byte-offset opcode scanning.
pub const OPCODE_SCAN_WORKGROUP_SIZE: u32 = 256;

/// Forbidden x86-64 opcode family refused by the SexOS PKU/program loader.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpcodeKind {
    /// `WRPKRU` (`0F 01 EF`) — unprivileged PKU register write.
    Wrpkru = 1,
    /// `XRSTOR` memory form (`0F AE /5`, `mod != 0b11`) — can overwrite PKRU state.
    Xrstor = 2,
    /// `XRSTORS` memory form (`0F C7 /3`, `mod != 0b11`) — supervisor state restore.
    Xrstors = 3,
}

impl OpcodeKind {
    /// Decodes from a raw GPU SSBO `u32` tag.
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Wrpkru),
            2 => Some(Self::Xrstor),
            3 => Some(Self::Xrstors),
            _ => None,
        }
    }
}

/// Classifies the two bytes following a `0x0F` escape prefix.
///
/// Matches `scripts/key_bytes.py` and `sex_pdx::program_code::refused`:
/// - `0F 01 EF` => `Wrpkru`
/// - `0F AE modrm` with `((modrm >> 3) & 7) == 5 && (modrm >> 6) != 3` => `Xrstor`
/// - `0F C7 modrm` with `((modrm >> 3) & 7) == 3 && (modrm >> 6) != 3` => `Xrstors`
#[inline]
pub const fn classify_after_0f(b1: u8, b2: u8) -> Option<OpcodeKind> {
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

/// Flat SSBO descriptor for one executable `.text` segment in a whole-OS scan batch (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSegmentDesc {
    pub binary_id: u32,
    pub flat_offset: u32,
    pub byte_len: u32,
    pub vaddr_lo: u32,
    pub vaddr_hi: u32,
    pub flags: u32,
}

impl TextSegmentDesc {
    /// Returns the 64-bit virtual address of this segment.
    pub const fn vaddr(&self) -> u64 {
        ((self.vaddr_hi as u64) << 32) | (self.vaddr_lo as u64)
    }

    /// Serializes to 6 `u32` words for GPU SSBO upload.
    pub const fn to_words(self) -> [u32; 6] {
        [
            self.binary_id,
            self.flat_offset,
            self.byte_len,
            self.vaddr_lo,
            self.vaddr_hi,
            self.flags,
        ]
    }
}

/// Violation record emitted atomically by the GPU shader or CPU SWAR scanner.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpcodeViolation {
    pub binary_id: u32,
    pub offset: u32,
    pub kind: OpcodeKind,
}

impl OpcodeViolation {
    /// Computes the virtual address of this violation within its owning segment.
    pub const fn vaddr(&self, seg: &TextSegmentDesc) -> u64 {
        seg.vaddr().wrapping_add(self.offset as u64)
    }
}

/// Errors from packing or parity-checking an opcode scan batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanError {
    BufferOffsetOverflow,
    ParityMismatch {
        cpu_count: usize,
        gpu_count: usize,
    },
}

/// Flat GPU buffer holding all executable `.text` segments of an OS build.
#[derive(Debug, Clone, Default)]
pub struct TextScanBatch {
    pub segments: Vec<TextSegmentDesc>,
    pub flat_text: Vec<u8>,
}

impl TextScanBatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an executable `.text` segment to the flat scan buffer with NOP (`0x90`)
    /// 4-byte alignment padding between segments.
    pub fn push_segment(
        &mut self,
        binary_id: u32,
        vaddr: u64,
        flags: u32,
        text: &[u8],
    ) -> Result<(), ScanError> {
        while self.flat_text.len() % 4 != 0 {
            self.flat_text.push(0x90);
        }
        let flat_offset =
            u32::try_from(self.flat_text.len()).map_err(|_| ScanError::BufferOffsetOverflow)?;
        let byte_len = u32::try_from(text.len()).map_err(|_| ScanError::BufferOffsetOverflow)?;
        self.flat_text.extend_from_slice(text);
        // Ensure at least 2 safe NOP bytes after the segment and 4-byte alignment so GPU
        // u32 loads at segment tail never read out-of-bounds or bleed across segments.
        self.flat_text.push(0x90);
        self.flat_text.push(0x90);
        while self.flat_text.len() % 4 != 0 {
            self.flat_text.push(0x90);
        }
        self.segments.push(TextSegmentDesc {
            binary_id,
            flat_offset,
            byte_len,
            vaddr_lo: vaddr as u32,
            vaddr_hi: (vaddr >> 32) as u32,
            flags,
        });
        Ok(())
    }

    /// Serializes segment descriptors into flat `u32` words for `@binding(0)`.
    pub fn descriptor_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.segments.len() * 6);
        for s in &self.segments {
            out.extend_from_slice(&s.to_words());
        }
        out
    }

    /// Builds the `0xC7C0` compute dispatch plan for scanning every byte offset in parallel.
    pub fn dispatch_plan(&self, max_violations: u32, vram_offset: u64) -> ComputeDispatchPlan {
        let total_bytes = self.flat_text.len() as u64;
        let desc_bytes = (self.segments.len() as u64) * 24;
        let out_bytes = 4 + (max_violations as u64) * 12;
        ComputeDispatchPlan {
            engine: ComputeEngineKind::OpcodeScan,
            nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
            entry_point: "opcode_scan_main",
            workgroup_size: [OPCODE_SCAN_WORKGROUP_SIZE, 1, 1],
            workgroup_count: ComputeDispatchPlan::workgroups_1d(
                total_bytes,
                OPCODE_SCAN_WORKGROUP_SIZE,
            ),
            total_invocations: total_bytes,
            shared_memory_bytes: 0,
            bindings: vec![
                StorageBufferBinding {
                    set: 0,
                    binding: 0,
                    name: "segments",
                    access: BufferAccess::ReadOnly,
                    byte_len: desc_bytes,
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 1,
                    name: "flat_text",
                    access: BufferAccess::ReadOnly,
                    byte_len: total_bytes,
                },
                StorageBufferBinding {
                    set: 0,
                    binding: 2,
                    name: "violations_out",
                    access: BufferAccess::ReadWrite,
                    byte_len: out_bytes,
                },
            ],
            dma_upload: Some(DmaCopyDescriptor {
                engine_class: NV_CLASS_DMA_COPY_A,
                src_byte_len: desc_bytes + total_bytes,
                dst_vram_offset: vram_offset,
                alignment: 256,
            }),
        }
    }
}

/// Bit-exact 64-bit SWAR CPU reference scanner for a single `.text` segment.
///
/// Uses SWAR byte-broadcast (`0x0F0F_0F0F_0F0F_0F0F`) to skip clean 8-byte words in O(1)
/// and inspects every candidate `0x0F` offset with exact boundary handling.
pub fn scan_segment_swar(binary_id: u32, bytes: &[u8]) -> Vec<OpcodeViolation> {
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
            if let Some(kind) = classify_after_0f(bytes[pos + 1], bytes[pos + 2]) {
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
            if let Some(kind) = classify_after_0f(bytes[i + 1], bytes[i + 2]) {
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

/// Simple scalar byte-by-byte reference scanner used to cross-verify the SWAR implementation.
pub fn scan_segment_scalar(binary_id: u32, bytes: &[u8]) -> Vec<OpcodeViolation> {
    let mut violations = Vec::new();
    if bytes.len() < 3 {
        return violations;
    }
    for i in 0..bytes.len() - 2 {
        if bytes[i] == 0x0F {
            if let Some(kind) = classify_after_0f(bytes[i + 1], bytes[i + 2]) {
                violations.push(OpcodeViolation {
                    binary_id,
                    offset: i as u32,
                    kind,
                });
            }
        }
    }
    violations
}

/// Scans every packed `.text` segment in a [`TextScanBatch`] using the CPU SWAR scanner.
pub fn scan_batch_cpu(batch: &TextScanBatch) -> Vec<OpcodeViolation> {
    let mut all = Vec::new();
    for seg in &batch.segments {
        let start = seg.flat_offset as usize;
        let end = start + seg.byte_len as usize;
        let hits = scan_segment_swar(seg.binary_id, &batch.flat_text[start..end]);
        all.extend(hits);
    }
    all
}

/// Verifies bit-exact parity between unordered GPU atomic violations and the CPU SWAR scanner.
pub fn verify_scan_parity(
    batch: &TextScanBatch,
    gpu_violations: &[OpcodeViolation],
) -> Result<(), ScanError> {
    let mut cpu = scan_batch_cpu(batch);
    let mut gpu = gpu_violations.to_vec();
    cpu.sort();
    gpu.sort();
    if cpu != gpu {
        return Err(ScanError::ParityMismatch {
            cpu_count: cpu.len(),
            gpu_count: gpu.len(),
        });
    }
    Ok(())
}

/// WGSL compute shader for parallel whole-OS `WRPKRU` / `XRSTOR` / `XRSTORS` scanning.
pub const OPCODE_SCAN_WGSL: &str = r#"
struct TextSegmentDesc {
    binary_id: u32,
    flat_offset: u32,
    byte_len: u32,
    vaddr_lo: u32,
    vaddr_hi: u32,
    flags: u32,
};

struct ViolationRecord {
    binary_id: u32,
    offset: u32,
    kind: u32,
};

struct ViolationBuffer {
    count: atomic<u32>,
    records: array<ViolationRecord>,
};

@group(0) @binding(0) var<storage, read> segments: array<TextSegmentDesc>;
@group(0) @binding(1) var<storage, read> flat_text: array<u32>;
@group(0) @binding(2) var<storage, read_write> violations_out: ViolationBuffer;

fn read_byte(pos: u32) -> u32 {
    let w = flat_text[pos >> 2u];
    return (w >> ((pos & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256, 1, 1)
fn opcode_scan_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_pos = gid.x;
    let total_bytes = arrayLength(&flat_text) * 4u;
    if (flat_pos + 2u >= total_bytes) {
        return;
    }
    if (read_byte(flat_pos) != 0x0Fu) {
        return;
    }
    let b1 = read_byte(flat_pos + 1u);
    let b2 = read_byte(flat_pos + 2u);

    var kind: u32 = 0u;
    if (b1 == 0x01u && b2 == 0xEFu) {
        kind = 1u; // WRPKRU
    } else {
        let reg = (b2 >> 3u) & 7u;
        let is_mem = (b2 >> 6u) != 3u;
        if (b1 == 0xAEu && reg == 5u && is_mem) {
            kind = 2u; // XRSTOR
        } else if (b1 == 0xC7u && reg == 3u && is_mem) {
            kind = 3u; // XRSTORS
        }
    }
    if (kind == 0u) {
        return;
    }

    // Locate owning segment descriptor (binary search over sorted flat_offset).
    let seg_count = arrayLength(&segments);
    var lo: u32 = 0u;
    var hi: u32 = seg_count;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let s = segments[mid];
        if (flat_pos < s.flat_offset) {
            hi = mid;
        } else if (flat_pos >= s.flat_offset + s.byte_len) {
            lo = mid + 1u;
        } else {
            let rel = flat_pos - s.flat_offset;
            if (rel + 2u < s.byte_len) {
                let slot = atomicAdd(&violations_out.count, 1u);
                if (slot < arrayLength(&violations_out.records)) {
                    violations_out.records[slot] = ViolationRecord(s.binary_id, rel, kind);
                }
            }
            return;
        }
    }
}
"#;

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for opcode scanning.
pub fn opcode_scan_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "segments",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "flat_text",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "violations_out",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [OPCODE_SCAN_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("opcode_scan_main", wg, &bindings);
    ComputeKernelArtifact {
        name: "opcode_scan_main",
        entry_point: "opcode_scan_main",
        workgroup_size: wg,
        wgsl: OPCODE_SCAN_WGSL,
        spirv,
        bindings,
    }
}
