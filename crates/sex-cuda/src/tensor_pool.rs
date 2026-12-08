// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GDDR6 Tensor Slab Pool & GPUDirect Storage `dma_lend` Load Descriptors (`no_std` + `alloc`).
//!
//! Sub-allocates LLM weights, KV-cache blocks, and activation tensors inside
//! 2 MiB GDDR6 slabs (`PAGE_2M`) with 256-byte Ampere Tensor Core alignment
//! and address-ordered coalescing free lists (zero internal slab fragmentation).
//!
//! Multi-gigabyte quantized models (FP16 / BF16 / INT4 / Q4_K) can generate
//! SexOS `dma_lend` GPUDirect Storage descriptors to stream weights directly
//! from NVMe into RTX 3070 GDDR6 over PCIe P2P with **0 CPU copies**.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use sex_gpu_nv::vram_alloc::{PAGE_2M, PAGE_4K};

use crate::driver::{CuContextHandle, CuDevicePtr, CuError, CuResult, CudaDriver};

/// Standard GDDR6 slab size (2 MiB — matches Ampere GMMU huge-page granularity).
pub const SLAB_SIZE_BYTES: u64 = PAGE_2M;
/// Ampere Tensor Core & L2 cache-line alignment (256 bytes).
pub const TENSOR_CORE_ALIGN: u64 = 256;
/// Maximum single IOMMU `dma_lend` window per SexOS `sex_pdx::dma_lend::WINDOW_BYTES` (128 MiB).
pub const DMA_LEND_MAX_WINDOW_BYTES: u64 = 128 * 1024 * 1024;
/// SexOS `SYS_DMA` (`syscall 90`) `OP_LEND` opcode (`sex_pdx::dma_lend::OP_LEND`).
pub const DMA_LEND_OP_LEND: u64 = 1;
/// SexOS `SYS_DMA` `OP_LEND_CLIENT` opcode (`sex_pdx::dma_lend::OP_LEND_CLIENT`).
pub const DMA_LEND_OP_LEND_CLIENT: u64 = 3;

/// IOMMU access rights for a `dma_lend` transfer (matches `sex_pdx::dma_lend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum DmaLendAccess {
    DeviceRead = 1,
    DeviceWrite = 2,
    DeviceReadWrite = 3,
}

/// Quantization / numeric data type for LLM weights and KV-cache tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDType {
    /// IEEE 754 32-bit float (4 bytes/element).
    Fp32,
    /// IEEE 754 16-bit float (2 bytes/element).
    Fp16,
    /// Brain Float 16 (2 bytes/element).
    Bf16,
    /// Signed 8-bit integer (1 byte/element).
    Int8,
    /// Packed 4-bit integer (2 elements per byte).
    Int4,
    /// GGUF `Q4_K` super-block quantization (256 elements per 144-byte super-block).
    Q4K,
    /// GGUF `Q8_0` block quantization (32 elements per 34-byte block).
    Q8_0,
}

impl TensorDType {
    /// Compute the exact unpadded storage size in bytes for `num_elements`.
    pub const fn byte_size(self, num_elements: u64) -> Option<u64> {
        if num_elements == 0 {
            return Some(0);
        }
        match self {
            Self::Fp32 => num_elements.checked_mul(4),
            Self::Fp16 | Self::Bf16 => num_elements.checked_mul(2),
            Self::Int8 => Some(num_elements),
            Self::Int4 => match num_elements.checked_add(1) {
                Some(n) => Some(n / 2),
                None => None,
            },
            // Q4_K: 256 elements per 144-byte super-block.
            Self::Q4K => match num_elements.checked_add(255) {
                Some(n) => (n / 256).checked_mul(144),
                None => None,
            },
            // Q8_0: 32 elements per 34-byte block.
            Self::Q8_0 => match num_elements.checked_add(31) {
                Some(n) => (n / 32).checked_mul(34),
                None => None,
            },
        }
    }

    /// Compute the 256-byte tensor-core-aligned size in bytes for `num_elements`.
    pub const fn aligned_byte_size(self, num_elements: u64) -> Option<u64> {
        let Some(raw) = self.byte_size(num_elements) else {
            return None;
        };
        if raw == 0 {
            return Some(0);
        }
        checked_align_up(raw, TENSOR_CORE_ALIGN)
    }
}

/// Logical role of a tensor within the slab pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRole {
    /// Read-mostly LLM weight matrices (packed densely in 2 MiB slabs).
    ModelWeights,
    /// Dynamic per-layer / per-sequence KV-cache blocks (freed and reused across requests).
    KvCache,
    /// Ephemeral intermediate activation / scratch tensors.
    Activation,
}

/// Opaque handle to a live tensor sub-allocation inside [`TensorSlabPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorHandle(pub u64);

/// Receipt describing a live tensor allocated inside a 2 MiB GDDR6 slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorAllocation {
    pub handle: TensorHandle,
    /// Owning slab ID inside [`TensorSlabPool`].
    pub slab_id: u32,
    /// 256-byte-aligned GPU device pointer inside RTX 3070 GDDR6.
    pub gpu_ptr: CuDevicePtr,
    /// Exact logical byte length of the tensor payload.
    pub logical_bytes: u64,
    /// 256-byte-aligned byte span reserved inside the GDDR6 slab.
    pub allocated_bytes: u64,
    pub dtype: TensorDType,
    pub role: TensorRole,
}

impl TensorAllocation {
    /// Exclusive end GPU address of this tensor (`gpu_ptr + allocated_bytes`).
    pub const fn end_addr(&self) -> u64 {
        self.gpu_ptr.0 + self.allocated_bytes
    }
}

/// GPUDirect Storage `dma_lend` load descriptor for streaming model weights
/// directly from NVMe into RTX 3070 GDDR6 with **0 CPU copies**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpudirectLoadDescriptor {
    /// Target tensor in GDDR6.
    pub tensor: TensorHandle,
    /// Starting NVMe Logical Block Address (LBA).
    pub nvme_lba: u64,
    /// NVMe logical block size in bytes (e.g. `4096` or `512`).
    pub nvme_block_size: u32,
    /// Number of NVMe blocks transferred by this descriptor.
    pub nvme_block_count: u32,
    /// Byte offset inside the source model file.
    pub file_byte_offset: u64,
    /// Destination RTX 3070 GDDR6 physical/BAR1 address (256-byte aligned).
    pub vram_dst_addr: u64,
    /// Exact payload bytes transferred by this descriptor (`<= DMA_LEND_MAX_WINDOW_BYTES`).
    pub transfer_bytes: u64,
    /// SexOS `SYS_DMA` `dma_lend` operation code (`DMA_LEND_OP_LEND`).
    pub dma_lend_op: u64,
    /// IOMMU DMA access right (`DmaLendAccess::DeviceWrite` for NVMe → GDDR6).
    pub dma_lend_access: DmaLendAccess,
    /// Number of 4 KiB IOMMU pages pinned/lent for this descriptor.
    pub iommu_page_count: u64,
    /// Number of CPU memory copies performed (always `0` for GPUDirect Storage).
    pub cpu_copies: u32,
}

/// Utilization and fragmentation snapshot for [`TensorSlabPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TensorPoolStats {
    /// Number of active GDDR6 slabs currently held by the pool.
    pub slab_count: usize,
    /// Total GDDR6 bytes backed by slabs in this pool.
    pub total_slab_bytes: u64,
    /// Total 256-byte-aligned tensor bytes currently live.
    pub allocated_bytes: u64,
    /// Free bytes available inside existing slabs for immediate sub-allocation.
    pub free_bytes_in_slabs: u64,
    /// Number of currently live tensor allocations.
    pub active_tensors: usize,
    /// Number of completely empty slabs eligible for [`TensorSlabPool::reclaim_empty_slabs`].
    pub empty_slabs: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlabFreeExtent {
    offset: u64,
    size: u64,
}

impl SlabFreeExtent {
    const fn end(self) -> u64 {
        self.offset + self.size
    }
}

struct Gddr6Slab {
    id: u32,
    base_ptr: CuDevicePtr,
    size: u64,
    role: TensorRole,
    allocated_bytes: u64,
    live_tensors: usize,
    /// Strictly offset-ordered, maximally coalesced free extents within `[0, size)`.
    free_list: Vec<SlabFreeExtent>,
}

impl Gddr6Slab {
    fn new(id: u32, base_ptr: CuDevicePtr, size: u64, role: TensorRole) -> Self {
        Self {
            id,
            base_ptr,
            size,
            role,
            allocated_bytes: 0,
            live_tensors: 0,
            free_list: vec![SlabFreeExtent { offset: 0, size }],
        }
    }

    fn try_suballoc(&mut self, aligned_bytes: u64) -> Option<u64> {
        // Best-fit search inside the slab (ties broken by lowest offset).
        let mut best: Option<(usize, u64)> = None;
        for (idx, ext) in self.free_list.iter().enumerate() {
            if ext.size < aligned_bytes {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, best_size)) => ext.size < best_size,
            };
            if better {
                best = Some((idx, ext.size));
                if ext.size == aligned_bytes {
                    break;
                }
            }
        }

        let (best_idx, _) = best?;
        let ext = self.free_list[best_idx];
        let offset = ext.offset;
        let rem = ext.size - aligned_bytes;

        if rem == 0 {
            self.free_list.remove(best_idx);
        } else {
            self.free_list[best_idx] = SlabFreeExtent {
                offset: offset + aligned_bytes,
                size: rem,
            };
        }

        self.allocated_bytes += aligned_bytes;
        self.live_tensors += 1;
        Some(self.base_ptr.0 + offset)
    }

    fn free_suballoc(&mut self, gpu_addr: u64, aligned_bytes: u64) {
        let offset = gpu_addr - self.base_ptr.0;
        self.allocated_bytes -= aligned_bytes;
        self.live_tensors -= 1;

        let pos = self.free_list.partition_point(|e| e.offset < offset);
        let merge_left = pos > 0 && self.free_list[pos - 1].end() == offset;
        let merge_right =
            pos < self.free_list.len() && offset + aligned_bytes == self.free_list[pos].offset;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_size = self.free_list[pos].size;
                self.free_list[pos - 1].size += aligned_bytes + right_size;
                self.free_list.remove(pos);
            }
            (true, false) => {
                self.free_list[pos - 1].size += aligned_bytes;
            }
            (false, true) => {
                self.free_list[pos].offset = offset;
                self.free_list[pos].size += aligned_bytes;
            }
            (false, false) => {
                self.free_list.insert(
                    pos,
                    SlabFreeExtent {
                        offset,
                        size: aligned_bytes,
                    },
                );
            }
        }
    }

    const fn is_empty(&self) -> bool {
        self.live_tensors == 0
    }
}

/// 2 MiB GDDR6 Tensor Slab Pool for zero-fragmentation LLM weights & KV-cache
/// allocation and GPUDirect Storage `dma_lend` streaming.
pub struct TensorSlabPool {
    slabs: BTreeMap<u32, Gddr6Slab>,
    tensors: BTreeMap<TensorHandle, TensorAllocation>,
    next_slab_id: u32,
    next_tensor_id: u64,
}

impl Default for TensorSlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl TensorSlabPool {
    /// Create an empty GDDR6 tensor slab pool.
    pub const fn new() -> Self {
        Self {
            slabs: BTreeMap::new(),
            tensors: BTreeMap::new(),
            next_slab_id: 1,
            next_tensor_id: 1,
        }
    }

    /// Sub-allocate a tensor of `num_elements` elements of type `dtype` for `role`
    /// with 256-byte Ampere Tensor Core alignment inside a 2 MiB GDDR6 slab.
    pub fn alloc_tensor(
        &mut self,
        driver: &mut CudaDriver,
        ctx: CuContextHandle,
        num_elements: u64,
        dtype: TensorDType,
        role: TensorRole,
    ) -> CuResult<TensorAllocation> {
        if num_elements == 0 {
            return Err(CuError::InvalidValue("tensor num_elements must be non-zero"));
        }
        let logical_bytes = dtype
            .byte_size(num_elements)
            .ok_or(CuError::InvalidValue("tensor byte_size overflow"))?;
        self.alloc_bytes(driver, ctx, logical_bytes, dtype, role)
    }

    /// Sub-allocate a raw `logical_bytes` tensor with 256-byte tensor-core alignment.
    ///
    /// Tensors `<= 2 MiB` are packed into role-segregated 2 MiB GDDR6 slabs with
    /// best-fit + coalescing reuse; tensors `> 2 MiB` acquire a dedicated
    /// 2 MiB-aligned multi-slab GDDR6 extent.
    pub fn alloc_bytes(
        &mut self,
        driver: &mut CudaDriver,
        ctx: CuContextHandle,
        logical_bytes: u64,
        dtype: TensorDType,
        role: TensorRole,
    ) -> CuResult<TensorAllocation> {
        if logical_bytes == 0 {
            return Err(CuError::InvalidValue("tensor logical_bytes must be non-zero"));
        }
        let allocated_bytes = checked_align_up(logical_bytes, TENSOR_CORE_ALIGN)
            .ok_or(CuError::InvalidValue("tensor aligned size overflow"))?;

        // First try to sub-allocate inside an existing slab of the same role.
        if allocated_bytes <= SLAB_SIZE_BYTES {
            let mut found = None;
            for slab in self.slabs.values_mut() {
                if slab.role != role {
                    continue;
                }
                if let Some(gpu_addr) = slab.try_suballoc(allocated_bytes) {
                    found = Some((slab.id, gpu_addr));
                    break;
                }
            }
            if let Some((slab_id, gpu_addr)) = found {
                let handle = self.next_handle();
                let alloc = TensorAllocation {
                    handle,
                    slab_id,
                    gpu_ptr: CuDevicePtr(gpu_addr),
                    logical_bytes,
                    allocated_bytes,
                    dtype,
                    role,
                };
                self.tensors.insert(handle, alloc);
                return Ok(alloc);
            }
        }

        // No existing slab could fit it -> request a fresh 2 MiB-aligned GDDR6 slab from VramAllocator.
        let slab_bytes = checked_align_up(allocated_bytes.max(SLAB_SIZE_BYTES), SLAB_SIZE_BYTES)
            .ok_or(CuError::InvalidValue("slab size overflow"))?;
        let base_ptr = driver.cu_mem_alloc_aligned(ctx, slab_bytes, PAGE_2M)?;

        let slab_id = self.next_slab_id;
        self.next_slab_id += 1;

        let mut slab = Gddr6Slab::new(slab_id, base_ptr, slab_bytes, role);
        let gpu_addr = slab
            .try_suballoc(allocated_bytes)
            .ok_or(CuError::InvalidValue("fresh slab sub-allocation failed"))?;
        self.slabs.insert(slab_id, slab);

        let handle = self.next_handle();
        let alloc = TensorAllocation {
            handle,
            slab_id,
            gpu_ptr: CuDevicePtr(gpu_addr),
            logical_bytes,
            allocated_bytes,
            dtype,
            role,
        };
        self.tensors.insert(handle, alloc);
        Ok(alloc)
    }

    /// Free a previously allocated tensor, immediately coalescing its 256-byte-aligned
    /// extent back into its owning 2 MiB slab for zero-fragmentation reuse.
    pub fn free_tensor(&mut self, handle: TensorHandle) -> CuResult<TensorAllocation> {
        let alloc = self
            .tensors
            .remove(&handle)
            .ok_or(CuError::InvalidPointer(handle.0))?;
        if let Some(slab) = self.slabs.get_mut(&alloc.slab_id) {
            slab.free_suballoc(alloc.gpu_ptr.0, alloc.allocated_bytes);
        }
        Ok(alloc)
    }

    /// Look up a live tensor allocation by handle.
    pub fn get(&self, handle: TensorHandle) -> Option<TensorAllocation> {
        self.tensors.get(&handle).copied()
    }

    /// Return all completely empty 2 MiB slabs back to [`CudaDriver::cu_mem_free`].
    pub fn reclaim_empty_slabs(
        &mut self,
        driver: &mut CudaDriver,
        ctx: CuContextHandle,
    ) -> CuResult<usize> {
        let empty_ids: Vec<(u32, CuDevicePtr)> = self
            .slabs
            .iter()
            .filter_map(|(&id, s)| s.is_empty().then_some((id, s.base_ptr)))
            .collect();

        for &(id, ptr) in &empty_ids {
            driver.cu_mem_free(ctx, ptr)?;
            self.slabs.remove(&id);
        }
        Ok(empty_ids.len())
    }

    /// Free all live tensors and return every backing 2 MiB slab to GDDR6 VRAM.
    pub fn release_all(
        &mut self,
        driver: &mut CudaDriver,
        ctx: CuContextHandle,
    ) -> CuResult<usize> {
        self.tensors.clear();
        let all_slabs: Vec<(u32, CuDevicePtr)> = self
            .slabs
            .iter()
            .map(|(&id, s)| (id, s.base_ptr))
            .collect();
        for &(id, ptr) in &all_slabs {
            driver.cu_mem_free(ctx, ptr)?;
            self.slabs.remove(&id);
        }
        Ok(all_slabs.len())
    }

    /// Snapshot current slab and tensor utilization.
    pub fn stats(&self) -> TensorPoolStats {
        let mut total_slab_bytes = 0u64;
        let mut allocated_bytes = 0u64;
        let mut empty_slabs = 0usize;
        for slab in self.slabs.values() {
            total_slab_bytes += slab.size;
            allocated_bytes += slab.allocated_bytes;
            if slab.is_empty() {
                empty_slabs += 1;
            }
        }
        TensorPoolStats {
            slab_count: self.slabs.len(),
            total_slab_bytes,
            allocated_bytes,
            free_bytes_in_slabs: total_slab_bytes - allocated_bytes,
            active_tensors: self.tensors.len(),
            empty_slabs,
        }
    }

    /// Build a single SexOS `dma_lend` GPUDirect Storage load descriptor to stream
    /// a tensor (`<= DMA_LEND_MAX_WINDOW_BYTES`) directly from NVMe into GDDR6
    /// with **0 CPU copies**.
    pub fn build_gpudirect_load_descriptor(
        &self,
        handle: TensorHandle,
        nvme_lba: u64,
        nvme_block_size: u32,
        file_byte_offset: u64,
    ) -> CuResult<GpudirectLoadDescriptor> {
        let alloc = self
            .tensors
            .get(&handle)
            .ok_or(CuError::InvalidPointer(handle.0))?;
        if alloc.logical_bytes > DMA_LEND_MAX_WINDOW_BYTES {
            return Err(CuError::InvalidValue(
                "tensor exceeds single 128 MiB dma_lend window; use build_gpudirect_load_plan",
            ));
        }
        make_gpudirect_descriptor(
            handle,
            nvme_lba,
            nvme_block_size,
            file_byte_offset,
            alloc.gpu_ptr.0,
            alloc.logical_bytes,
        )
    }

    /// Build a chunked GPUDirect Storage `dma_lend` streaming plan for arbitrarily
    /// large multi-GB model weight tensors, partitioning transfers into `<= 128 MiB`
    /// IOMMU windows so NVMe writes directly into RTX 3070 GDDR6 with **0 CPU copies**.
    pub fn build_gpudirect_load_plan(
        &self,
        handle: TensorHandle,
        start_lba: u64,
        nvme_block_size: u32,
        file_byte_offset: u64,
    ) -> CuResult<Vec<GpudirectLoadDescriptor>> {
        let alloc = self
            .tensors
            .get(&handle)
            .ok_or(CuError::InvalidPointer(handle.0))?;
        validate_nvme_block_size(nvme_block_size)?;

        let mut plan = Vec::new();
        let mut remaining = alloc.logical_bytes;
        let mut offset = 0u64;
        let mut cur_lba = start_lba;

        while remaining > 0 {
            let chunk = remaining.min(DMA_LEND_MAX_WINDOW_BYTES);
            let desc = make_gpudirect_descriptor(
                handle,
                cur_lba,
                nvme_block_size,
                file_byte_offset + offset,
                alloc.gpu_ptr.0 + offset,
                chunk,
            )?;
            cur_lba = cur_lba
                .checked_add(desc.nvme_block_count as u64)
                .ok_or(CuError::InvalidValue("NVMe LBA overflow"))?;
            offset += chunk;
            remaining -= chunk;
            plan.push(desc);
        }
        Ok(plan)
    }

    fn next_handle(&mut self) -> TensorHandle {
        let id = self.next_tensor_id;
        self.next_tensor_id += 1;
        TensorHandle(id)
    }
}

fn validate_nvme_block_size(block_size: u32) -> CuResult<()> {
    if block_size < 512 || !block_size.is_power_of_two() || block_size > 65_536 {
        return Err(CuError::InvalidValue(
            "nvme_block_size must be a power of two in 512..=65536",
        ));
    }
    Ok(())
}

fn make_gpudirect_descriptor(
    tensor: TensorHandle,
    nvme_lba: u64,
    nvme_block_size: u32,
    file_byte_offset: u64,
    vram_dst_addr: u64,
    transfer_bytes: u64,
) -> CuResult<GpudirectLoadDescriptor> {
    validate_nvme_block_size(nvme_block_size)?;
    if transfer_bytes == 0 {
        return Err(CuError::InvalidValue("transfer_bytes must be non-zero"));
    }
    let bs = nvme_block_size as u64;
    let blocks = transfer_bytes
        .checked_add(bs - 1)
        .ok_or(CuError::InvalidValue("block count overflow"))?
        / bs;
    if blocks > u32::MAX as u64 {
        return Err(CuError::InvalidValue("nvme_block_count exceeds u32::MAX"));
    }
    let iommu_page_count = checked_align_up(transfer_bytes, PAGE_4K)
        .ok_or(CuError::InvalidValue("IOMMU page count overflow"))?
        / PAGE_4K;

    Ok(GpudirectLoadDescriptor {
        tensor,
        nvme_lba,
        nvme_block_size,
        nvme_block_count: blocks as u32,
        file_byte_offset,
        vram_dst_addr,
        transfer_bytes,
        dma_lend_op: DMA_LEND_OP_LEND,
        dma_lend_access: DmaLendAccess::DeviceWrite,
        iommu_page_count,
        cpu_copies: 0,
    })
}

#[inline]
const fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_byte_sizes_and_256b_tensor_core_alignment() {
        // FP16 / BF16: 1024 elems = 2048 bytes (already 256-byte aligned).
        assert_eq!(TensorDType::Fp16.byte_size(1024), Some(2048));
        assert_eq!(TensorDType::Bf16.aligned_byte_size(1024), Some(2048));

        // INT4: 513 elems = 257 bytes -> rounds up to 512 bytes for 256B Tensor Core alignment.
        assert_eq!(TensorDType::Int4.byte_size(513), Some(257));
        assert_eq!(TensorDType::Int4.aligned_byte_size(513), Some(512));

        // Q4_K: 256 elems = 144 bytes -> rounds up to 256 bytes; 4096 elems = 16 * 144 = 2304 -> 2304 (9 * 256).
        assert_eq!(TensorDType::Q4K.byte_size(256), Some(144));
        assert_eq!(TensorDType::Q4K.aligned_byte_size(256), Some(256));
        assert_eq!(TensorDType::Q4K.byte_size(4096), Some(2304));
        assert_eq!(TensorDType::Q4K.aligned_byte_size(4096), Some(2304));
    }
}
