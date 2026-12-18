// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GPU memory as Vulkan sees it: heaps carved out of address ranges that sexgpu-nv
//! leases to a program, sub-allocated here in user space without a system call.
//!
//! The RTX 3070 Laptop has 8 GiB of VRAM. Satin exposes three memory types:
//! device-local (VRAM, not mapped), host-visible coherent system memory (pinned pages
//! the GPU reads through the IOMMU), and device-local + host-visible (VRAM seen through
//! BAR1; all of it when resizable BAR is on, otherwise a 256 MiB window).
//!
//! V4/V5 adds [`MultiSlabAllocator`] for multi-slab dynamic VRAM (`v3::VramAlloc`) +
//! sysmem (`v3::MemPin`) sub-allocation, host-mapped range tracking (`vkMapMemory`),
//! and `VK_EXT_memory_budget` reporting.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Vram,
    Sysmem,
    VramMapped,
}

impl Kind {
    /// `VkMemoryPropertyFlags`: DEVICE_LOCAL 1, HOST_VISIBLE 2, HOST_COHERENT 4, HOST_CACHED 8.
    pub fn vk_flags(self) -> u32 {
        match self {
            Kind::Vram => 0x1,
            Kind::Sysmem => 0x2 | 0x4 | 0x8,
            Kind::VramMapped => 0x1 | 0x2 | 0x4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
    BadAlign,
    TooFragmented,
    NotAllocated,
    HostNotVisible,
    AlreadyMapped,
    NotMapped,
    InvalidRange,
    BackingFailed,
}

const SLOTS: usize = 128;

/// First-fit allocator over `[base, base + size)` with coalescing frees. Fixed
/// capacity, no heap: it runs inside the driver library of any program.
pub struct Heap {
    pub kind: Kind,
    pub base: u64,
    pub size: u64,
    free: [(u64, u64); SLOTS],
    n: usize,
    used: u64,
}

impl Heap {
    pub fn new(kind: Kind, base: u64, size: u64) -> Heap {
        let mut free = [(0, 0); SLOTS];
        free[0] = (base, size);
        Heap { kind, base, size, free, n: 1, used: 0 }
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn alloc(&mut self, size: u64, align: u64) -> Result<u64, Error> {
        if size == 0 || !align.is_power_of_two() {
            return Err(Error::BadAlign);
        }
        let size = (size + 255) & !255;
        let mut fragmented = false;
        for i in 0..self.n {
            let (start, len) = self.free[i];
            let at = (start + align - 1) & !(align - 1);
            let pad = at - start;
            if pad + size > len {
                continue;
            }
            let tail = (at + size, len - pad - size);
            // A split needs a new slot: check before touching the free list.
            if pad > 0 && tail.1 > 0 && self.n == SLOTS {
                fragmented = true;
                continue;
            }
            match (pad > 0, tail.1 > 0) {
                (false, false) => self.remove(i),
                (false, true) => self.free[i] = tail,
                (true, false) => self.free[i] = (start, pad),
                (true, true) => {
                    self.free[i] = (start, pad);
                    self.insert(i + 1, tail)?;
                }
            }
            self.used += size;
            return Ok(at);
        }
        Err(if fragmented { Error::TooFragmented } else { Error::OutOfMemory })
    }

    pub fn free(&mut self, at: u64, size: u64) -> Result<(), Error> {
        let size = (size + 255) & !255;
        if at < self.base || at + size > self.base + self.size {
            return Err(Error::NotAllocated);
        }
        let i = self.free[..self.n].iter().position(|f| f.0 > at).unwrap_or(self.n);
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 > at {
            return Err(Error::NotAllocated);
        }
        if i < self.n && at + size > self.free[i].0 {
            return Err(Error::NotAllocated);
        }
        let merge_prev = i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == at;
        let merge_next = i < self.n && at + size == self.free[i].0;
        match (merge_prev, merge_next) {
            (true, true) => {
                self.free[i - 1].1 += size + self.free[i].1;
                self.remove(i);
            }
            (true, false) => self.free[i - 1].1 += size,
            (false, true) => self.free[i] = (at, size + self.free[i].1),
            (false, false) => self.insert(i, (at, size))?,
        }
        self.used -= size;
        Ok(())
    }

    fn remove(&mut self, i: usize) {
        self.free.copy_within(i + 1..self.n, i);
        self.n -= 1;
    }

    fn insert(&mut self, i: usize, r: (u64, u64)) -> Result<(), Error> {
        if self.n == SLOTS {
            return Err(Error::TooFragmented);
        }
        self.free.copy_within(i..self.n, i + 1);
        self.free[i] = r;
        self.n += 1;
        Ok(())
    }
}

/// RTX 3070 Laptop GA104 VRAM total (8 GiB).
pub const VRAM_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Per-client pinned sysmem IOMMU window ceiling (`dma_lend::CLIENT_BYTES`, 2 GiB).
pub const SYSMEM_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default slab size matching `nvk_v3::PIN_MAX_PAGES` (4096 * 4 KiB = 16 MiB).
pub const DEFAULT_SLAB_BYTES: u64 = 16 * 1024 * 1024;
/// `VK_WHOLE_SIZE` sentinel.
pub const VK_WHOLE_SIZE: u64 = u64::MAX;

/// Coalescing first-fit allocator over `[base, base + size)` with dynamic free-list.
#[derive(Clone, Debug)]
pub struct DynamicHeap {
    pub kind: Kind,
    pub base: u64,
    pub size: u64,
    free: Vec<(u64, u64)>,
    used: u64,
}

impl DynamicHeap {
    pub fn new(kind: Kind, base: u64, size: u64) -> Self {
        let mut free = Vec::with_capacity(16);
        if size > 0 {
            free.push((base, size));
        }
        Self { kind, base, size, free, used: 0 }
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn free_bytes(&self) -> u64 {
        self.size.saturating_sub(self.used)
    }

    pub fn alloc(&mut self, size: u64, align: u64) -> Result<u64, Error> {
        if size == 0 || !align.is_power_of_two() {
            return Err(Error::BadAlign);
        }
        let align = align.max(256);
        let size = (size + 255) & !255;
        for i in 0..self.free.len() {
            let (start, len) = self.free[i];
            let at = (start + align - 1) & !(align - 1);
            let pad = at - start;
            if pad.saturating_add(size) > len {
                continue;
            }
            let tail = (at + size, len - pad - size);
            match (pad > 0, tail.1 > 0) {
                (false, false) => {
                    self.free.remove(i);
                }
                (false, true) => self.free[i] = tail,
                (true, false) => self.free[i] = (start, pad),
                (true, true) => {
                    self.free[i] = (start, pad);
                    self.free.insert(i + 1, tail);
                }
            }
            self.used += size;
            return Ok(at);
        }
        Err(Error::OutOfMemory)
    }

    pub fn free(&mut self, at: u64, size: u64) -> Result<(), Error> {
        let size = (size + 255) & !255;
        if size == 0 || at < self.base || at.checked_add(size).is_none_or(|e| e > self.base + self.size) {
            return Err(Error::NotAllocated);
        }
        let i = self.free.iter().position(|f| f.0 > at).unwrap_or(self.free.len());
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 > at {
            return Err(Error::NotAllocated);
        }
        if i < self.free.len() && at + size > self.free[i].0 {
            return Err(Error::NotAllocated);
        }
        let merge_prev = i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == at;
        let merge_next = i < self.free.len() && at + size == self.free[i].0;
        match (merge_prev, merge_next) {
            (true, true) => {
                self.free[i - 1].1 += size + self.free[i].1;
                self.free.remove(i);
            }
            (true, false) => self.free[i - 1].1 += size,
            (false, true) => self.free[i] = (at, size + self.free[i].1),
            (false, false) => self.free.insert(i, (at, size)),
        }
        self.used -= size;
        Ok(())
    }
}

/// Backing slab allocated from `v3::VramAlloc`, `v3::MemPin`, or a simulator.
#[derive(Clone, Copy, Debug)]
pub struct SlabDesc {
    pub id: u32,
    pub kind: Kind,
    pub v3_object: u64,
    pub gpu_va: u64,
    pub cpu_ptr: Option<*mut u8>,
    pub size: u64,
}

/// Backend hook that allocates and frees physical VRAM / pinned sysmem slabs.
pub trait SlabBacking {
    fn alloc_slab(&mut self, kind: Kind, bytes: u64) -> Result<SlabDesc, Error>;
    fn free_slab(&mut self, slab: &SlabDesc) -> Result<(), Error>;
    fn vram_used(&self) -> Option<u64> {
        None
    }
}

#[derive(Clone, Debug)]
pub struct Slab {
    pub desc: SlabDesc,
    pub heap: DynamicHeap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedRange {
    pub ptr: *mut u8,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryAlloc {
    pub id: u64,
    pub kind: Kind,
    pub slab_id: u32,
    pub gpu_va: u64,
    pub size: u64,
    pub mapped: Option<MappedRange>,
    pub device_address: bool,
}

/// `VK_EXT_memory_budget` snapshot for `[VRAM heap 0, Sysmem heap 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    pub heap_budget: [u64; 2],
    pub heap_usage: [u64; 2],
}

/// Multi-slab GPU memory allocator supporting dynamic slab growth (`v3::VramAlloc` +
/// `v3::MemPin`), host-mapped range tracking, and `VK_EXT_memory_budget` accounting.
pub struct MultiSlabAllocator {
    slabs: Vec<Slab>,
    allocs: Vec<Option<MemoryAlloc>>,
    next_alloc_id: u64,
    slab_bytes: u64,
    vram_budget: u64,
    sysmem_budget: u64,
}

impl MultiSlabAllocator {
    pub fn new(vram_budget: u64, sysmem_budget: u64) -> Self {
        Self {
            slabs: Vec::new(),
            allocs: Vec::new(),
            next_alloc_id: 1,
            slab_bytes: DEFAULT_SLAB_BYTES,
            vram_budget,
            sysmem_budget,
        }
    }

    pub fn with_slab_size(mut self, slab_bytes: u64) -> Self {
        self.slab_bytes = slab_bytes.max(64 * 1024);
        self
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    pub fn slabs(&self) -> &[Slab] {
        &self.slabs
    }

    pub fn get(&self, alloc_id: u64) -> Option<&MemoryAlloc> {
        self.allocs.iter().flatten().find(|a| a.id == alloc_id)
    }

    fn heap_usage_for(&self, kind: Kind) -> u64 {
        self.slabs
            .iter()
            .filter(|s| match kind {
                Kind::Sysmem => s.desc.kind == Kind::Sysmem,
                Kind::Vram | Kind::VramMapped => s.desc.kind == Kind::Vram || s.desc.kind == Kind::VramMapped,
            })
            .map(|s| s.heap.used())
            .sum()
    }

    fn slab_bytes_for(&self, kind: Kind) -> u64 {
        self.slabs
            .iter()
            .filter(|s| match kind {
                Kind::Sysmem => s.desc.kind == Kind::Sysmem,
                Kind::Vram | Kind::VramMapped => s.desc.kind == Kind::Vram || s.desc.kind == Kind::VramMapped,
            })
            .map(|s| s.desc.size)
            .sum()
    }

    pub fn allocate(
        &mut self,
        backing: &mut dyn SlabBacking,
        kind: Kind,
        size: u64,
        align: u64,
        device_address: bool,
    ) -> Result<MemoryAlloc, Error> {
        if size == 0 || !align.is_power_of_two() {
            return Err(Error::BadAlign);
        }
        let aligned_size = (size + 255) & !255;
        let align = align.max(256);

        // Try existing slabs of matching kind first.
        let mut found = None;
        for slab in &mut self.slabs {
            if slab.desc.kind == kind {
                if let Ok(gpu_va) = slab.heap.alloc(aligned_size, align) {
                    found = Some((slab.desc.id, gpu_va));
                    break;
                }
            }
        }
        if let Some((slab_id, gpu_va)) = found {
            return Ok(self.record_alloc(kind, slab_id, gpu_va, aligned_size, device_address));
        }

        // Check budget before allocating a new slab.
        let need_slab = aligned_size.max(self.slab_bytes).div_ceil(65536) * 65536;
        let cur_slab_bytes = self.slab_bytes_for(kind);
        let limit = match kind {
            Kind::Sysmem => self.sysmem_budget,
            Kind::Vram | Kind::VramMapped => self.vram_budget,
        };
        if cur_slab_bytes.saturating_add(need_slab) > limit {
            return Err(Error::OutOfMemory);
        }

        let desc = backing.alloc_slab(kind, need_slab)?;
        let mut heap = DynamicHeap::new(kind, desc.gpu_va, desc.size);
        let gpu_va = match heap.alloc(aligned_size, align) {
            Ok(va) => va,
            Err(e) => {
                let _ = backing.free_slab(&desc);
                return Err(e);
            }
        };
        let slab_id = desc.id;
        self.slabs.push(Slab { desc, heap });
        Ok(self.record_alloc(kind, slab_id, gpu_va, aligned_size, device_address))
    }

    fn record_alloc(&mut self, kind: Kind, slab_id: u32, gpu_va: u64, size: u64, device_address: bool) -> MemoryAlloc {
        let id = self.next_alloc_id;
        self.next_alloc_id += 1;
        let alloc = MemoryAlloc {
            id,
            kind,
            slab_id,
            gpu_va,
            size,
            mapped: None,
            device_address,
        };
        if let Some(slot) = self.allocs.iter_mut().find(|s| s.is_none()) {
            *slot = Some(alloc);
        } else {
            self.allocs.push(Some(alloc));
        }
        alloc
    }

    pub fn free(&mut self, backing: &mut dyn SlabBacking, alloc_id: u64) -> Result<(), Error> {
        let slot_idx = self
            .allocs
            .iter()
            .position(|a| a.as_ref().is_some_and(|x| x.id == alloc_id))
            .ok_or(Error::NotAllocated)?;
        let alloc = self.allocs[slot_idx].take().unwrap();
        let slab_idx = self
            .slabs
            .iter()
            .position(|s| s.desc.id == alloc.slab_id)
            .ok_or(Error::NotAllocated)?;
        self.slabs[slab_idx].heap.free(alloc.gpu_va, alloc.size)?;

        // Reclaim empty slabs when more than one slab of this kind exists.
        if self.slabs[slab_idx].heap.used() == 0 {
            let same_kind = self.slabs.iter().filter(|s| s.desc.kind == alloc.kind).count();
            if same_kind > 1 {
                let removed = self.slabs.remove(slab_idx);
                let _ = backing.free_slab(&removed.desc);
            }
        }
        Ok(())
    }

    pub fn map(&mut self, alloc_id: u64, offset: u64, size: u64) -> Result<*mut u8, Error> {
        let alloc_idx = self
            .allocs
            .iter()
            .position(|a| a.as_ref().is_some_and(|x| x.id == alloc_id))
            .ok_or(Error::NotAllocated)?;
        let alloc = self.allocs[alloc_idx].as_ref().unwrap();
        if alloc.kind == Kind::Vram {
            return Err(Error::HostNotVisible);
        }
        if alloc.mapped.is_some() {
            return Err(Error::AlreadyMapped);
        }
        if offset > alloc.size {
            return Err(Error::InvalidRange);
        }
        let map_size = if size == VK_WHOLE_SIZE {
            alloc.size - offset
        } else {
            size
        };
        if map_size == 0 || offset.checked_add(map_size).is_none_or(|e| e > alloc.size) {
            return Err(Error::InvalidRange);
        }
        let slab = self
            .slabs
            .iter()
            .find(|s| s.desc.id == alloc.slab_id)
            .ok_or(Error::NotAllocated)?;
        let base_ptr = slab.desc.cpu_ptr.ok_or(Error::HostNotVisible)?;
        let rel_offset = alloc.gpu_va - slab.desc.gpu_va + offset;
        let ptr = unsafe { base_ptr.add(rel_offset as usize) };
        self.allocs[alloc_idx].as_mut().unwrap().mapped = Some(MappedRange {
            ptr,
            offset,
            size: map_size,
        });
        Ok(ptr)
    }

    pub fn unmap(&mut self, alloc_id: u64) -> Result<(), Error> {
        let alloc = self
            .allocs
            .iter_mut()
            .flatten()
            .find(|a| a.id == alloc_id)
            .ok_or(Error::NotAllocated)?;
        if alloc.mapped.is_none() {
            return Err(Error::NotMapped);
        }
        alloc.mapped = None;
        Ok(())
    }

    pub fn host_ptr_for_va(&self, gpu_va: u64, bytes: u64) -> Option<*mut u8> {
        for slab in &self.slabs {
            let start = slab.desc.gpu_va;
            let end = start.saturating_add(slab.desc.size);
            if gpu_va >= start && gpu_va.checked_add(bytes).is_some_and(|e| e <= end) {
                let base = slab.desc.cpu_ptr?;
                return Some(unsafe { base.add((gpu_va - start) as usize) });
            }
        }
        None
    }

    pub fn budget(&self, backing: Option<&dyn SlabBacking>) -> MemoryBudget {
        let vram_used = backing
            .and_then(|b| b.vram_used())
            .unwrap_or_else(|| self.heap_usage_for(Kind::Vram))
            .max(self.heap_usage_for(Kind::Vram));
        let sys_used = self.heap_usage_for(Kind::Sysmem);
        MemoryBudget {
            heap_budget: [self.vram_budget, self.sysmem_budget],
            heap_usage: [vram_used, sys_used],
        }
    }

    pub fn release_all(&mut self, backing: &mut dyn SlabBacking) {
        self.allocs.clear();
        for slab in self.slabs.drain(..) {
            let _ = backing.free_slab(&slab.desc);
        }
    }
}
