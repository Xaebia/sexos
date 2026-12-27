// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Dynamic GA104 multi-level GPU page-table manager and reference-counted
//! NVK v3 pin/mapping tracker.
//!
//! Covers four GPU VA regions without ever touching R535's reserved PD1 slot
//! (`[0x1_0000_0000, 0x1_2000_0000)`):
//! - Legacy `nvkpin` fixture window `[0x0070_0000, 0x0071_0000)` (in the
//!   pre-allocated `R535LocalImage` leaf table, zero dynamic allocation).
//! - Mesa usable VA range `[0x1_2000_0000, 1 << 38)` (`pd1[9..512]`).
//! - Mesa capture/replay VA range `[1 << 38, 1 << 39)` (`pd2[1] -> pd1 -> pd0`).
//! - A program's own memory at the address the program itself uses,
//!   `[1 << 46, 1 << 47)` (`pd2[0x100..0x200]`), so one pointer works on both sides.
//!
//! Dynamic page tables (PD1/PD0/2 MiB leaf tables) are allocated on demand
//! from cleared 64 KiB `ProgramVram` chunks and installed via `pramin` before
//! any leaf PTE is made valid.
//!
//! Video memory also gets 64 KiB and 2 MiB pages wherever the GPU address and the memory
//! are aligned alike, so the GPU looks up far fewer addresses.

use core::ops::Range;
use crate::{
    gr_vm, pde, pramin,
    program_slot::ProgramSlot,
    program_vram::{ProgramVram, VramAlloc, CHUNK},
    pte::{self, Access, Aperture},
    tlb, Clock, Error, Mmio,
};

pub const PAGE: u64 = 4096;
const WINDOW: u64 = 1 << 21;

/// Legacy `nvkpin` bind window inside `R535LocalImage`'s pre-built leaf tables.
pub const LEGACY_BIND_START: u64 = 0x0070_0000;
pub const LEGACY_BIND_END: u64 = 0x0071_0000;
/// Contract v3 usable and replay VA ranges (matching `nvk_device_info.rs`).
pub const VA_USABLE_START: u64 = 0x1_2000_0000;
pub const VA_USABLE_END: u64 = 1 << 38;
pub const VA_REPLAY_START: u64 = 1 << 38;
pub const VA_REPLAY_END: u64 = 1 << 39;
/// Where programs' own addresses are. Only a program's own memory goes here, each page at
/// the address the program sees it at ([`PinTable::may_bind`]). RM opens our address
/// spaces with the full 49 bits (`gpu_vaspace.c`: `vaLimit` 0 is the format's maximum).
pub const VA_OWN_START: u64 = 1 << 46;
pub const VA_OWN_END: u64 = 1 << 47;

/// Mesa takes memory in pieces of 16 MiB: this many can be all of the card's.
pub const MAX_PINS: usize = 1024;
pub const MAX_PIN_PAGES: u64 = 4096;
/// Live VA ranges per session. Fernbank (x17 v616) keeps ~500 binds, mostly
/// 64 KiB pieces of one object; neighbours of one object are merged, and this
/// is the ceiling after merging (~160 KiB per lane table).
pub const MAX_MAPPINGS: usize = 4096;
pub const MAX_SPARSE: usize = 64;

/// 512 MiB of addresses each. Fernbank (x17 v644) used 3.7 GiB of addresses, scattered.
const MAX_DYNAMIC_PD0: usize = 64;
/// Replay, and a program's memory across up to three 256 GiB blocks.
const MAX_DYNAMIC_PD1: usize = 4;
/// 8192 × 2 MiB leaf tables = 16 GiB of dynamically mapped GPU VA. A lane's table memory
/// runs out first if it was given less than 32 MiB.
const MAX_DYNAMIC_LEAVES: usize = 8192;
/// Windows below one PD0.
const PD0_WINDOWS: usize = 256;
const PAGES_PER_CHUNK: usize = (CHUNK / PAGE) as usize;
const PAGES_PER_WINDOW: u64 = WINDOW / PAGE;

fn window_batch_len(va: u64, remaining: u64) -> usize {
    let page_in_win = (va % WINDOW) / PAGE;
    let mut max_in_win = PAGES_PER_WINDOW - page_in_win;
    if (LEGACY_BIND_START..LEGACY_BIND_END).contains(&va) {
        max_in_win = max_in_win.min((LEGACY_BIND_END - va) / PAGE);
    }
    remaining.min(max_in_win) as usize
}

/// True when `[va, va + bytes)` is non-empty, 4 KiB-aligned, and lies wholly
/// inside one of the four managed NVK v3 VA regions.
pub fn valid_va_range(va: u64, bytes: u64) -> bool {
    if bytes == 0 || va % PAGE != 0 || bytes % PAGE != 0 {
        return false;
    }
    let Some(end) = va.checked_add(bytes) else { return false };
    (va >= LEGACY_BIND_START && end <= LEGACY_BIND_END)
        || (va >= VA_USABLE_START && end <= VA_USABLE_END)
        || (va >= VA_REPLAY_START && end <= VA_REPLAY_END)
        || (va >= VA_OWN_START && end <= VA_OWN_END)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pin {
    pub caller: u32,
    pub object: u64,
    pub device_address: u64,
    pub pages: u64,
    pub bound_pages: u64,
    pub is_vram: bool,
    /// Where the program itself sees the first page; 0 for video memory.
    pub address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mapping {
    caller: u32,
    start: u64,
    end: u64,
    object: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseRange {
    caller: u32,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnpinError {
    Stale,
    Busy,
}

/// Reference-counted pin, VA mapping, and sparse residency table for one NVK
/// v3 session. Supports sub-range binding of 16 MiB slabs, overlapping re-binds,
/// partial unbinds, and sparse residency tracking.
pub struct PinTable {
    pins: [Option<Pin>; MAX_PINS],
    mappings: [Option<Mapping>; MAX_MAPPINGS],
    sparse: [Option<SparseRange>; MAX_SPARSE],
    next_object: u64,
    /// Where [`PinTable::covers`] found its last answer; push buffers share a few objects.
    last_hit: usize,
}

impl PinTable {
    pub const fn new() -> Self {
        Self {
            pins: [None; MAX_PINS],
            mappings: [None; MAX_MAPPINGS],
            sparse: [None; MAX_SPARSE],
            next_object: 1,
            last_hit: 0,
        }
    }

    /// Allocate and initialize [`PinTable`] directly on the heap, avoiding any stack temporary.
    pub fn boxed() -> alloc::boxed::Box<Self> {
        let layout = core::alloc::Layout::new::<Self>();
        // SAFETY: `Self` is non-zero-sized.
        let raw = unsafe { alloc::alloc::alloc(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `raw` points to valid, aligned, writable memory for `Self`.
        unsafe { Self::init_in_place(raw) };
        // SAFETY: `init_in_place` initialized all fields.
        unsafe { alloc::boxed::Box::from_raw(raw) }
    }

    /// Initialize [`PinTable`] directly into `dst` (e.g. static BSS or heap `Box`),
    /// avoiding a ~22 KiB stack temporary.
    ///
    /// # Safety
    /// `dst` must be valid, writable, and properly aligned for `PinTable`.
    pub unsafe fn init_in_place(dst: *mut Self) {
        unsafe {
            let pins = core::ptr::addr_of_mut!((*dst).pins) as *mut Option<Pin>;
            for i in 0..MAX_PINS { pins.add(i).write(None); }
            let mappings = core::ptr::addr_of_mut!((*dst).mappings) as *mut Option<Mapping>;
            for i in 0..MAX_MAPPINGS { mappings.add(i).write(None); }
            let sparse = core::ptr::addr_of_mut!((*dst).sparse) as *mut Option<SparseRange>;
            for i in 0..MAX_SPARSE { sparse.add(i).write(None); }
            core::ptr::addr_of_mut!((*dst).next_object).write(1);
            core::ptr::addr_of_mut!((*dst).last_hit).write(0);
        }
    }

    pub fn pin_count(&self) -> usize {
        self.pins.iter().flatten().count()
    }

    pub fn caller_pin_count(&self, caller: u32) -> usize {
        self.pins.iter().flatten().filter(|p| p.caller == caller).count()
    }

    pub fn get(&self, object: u64) -> Option<Pin> {
        self.pins.iter().flatten().copied().find(|p| p.object == object)
    }

    pub fn object_bytes(&self, object: u64) -> Option<u64> {
        self.get(object).map(|p| p.pages * PAGE)
    }

    pub fn insert(&mut self, caller: u32, address: u64, device_address: u64, pages: u64) -> Option<u64> {
        self.insert_with_kind(caller, address, device_address, pages, false)
    }

    /// Whether `object` from `offset` on may be bound at `va`. Anywhere managed, except that
    /// the programs' own addresses take only that program's memory, at its own address.
    pub fn may_bind(&self, object: u64, va: u64, offset: u64) -> bool {
        let Some(pin) = self.get(object) else { return false };
        !(VA_OWN_START..VA_OWN_END).contains(&va)
            || (!pin.is_vram && pin.address != 0 && pin.address.checked_add(offset) == Some(va))
    }

    /// Whether a frame may be put at `[va, va + bytes)`: Mesa's usable range, nothing bound
    /// or sparse there.
    pub fn free_for_frame(&self, va: u64, bytes: u64) -> Result<(), &'static str> {
        if !valid_va_range(va, bytes) || va < VA_USABLE_START || va + bytes > VA_USABLE_END {
            return Err("range");
        }
        let taken = |(start, end): (u64, u64)| start < va + bytes && va < end;
        if self.mapped_ranges().any(taken) || self.sparse_ranges().any(taken) {
            return Err("address_in_use");
        }
        Ok(())
    }

    pub fn insert_vram(&mut self, caller: u32, phys_address: u64, pages: u64) -> Option<u64> {
        self.insert_with_kind(caller, 0, phys_address, pages, true)
    }

    fn insert_with_kind(
        &mut self,
        caller: u32,
        address: u64,
        device_address: u64,
        pages: u64,
        is_vram: bool,
    ) -> Option<u64> {
        if pages == 0 || pages > MAX_PIN_PAGES {
            return None;
        }
        let slot = self.pins.iter().position(Option::is_none)?;
        let object = self.next_object;
        self.next_object = self.next_object.checked_add(1)?;
        self.pins[slot] = Some(Pin {
            caller,
            object,
            device_address,
            pages,
            bound_pages: 0,
            is_vram,
            address,
        });
        Some(object)
    }

    /// Remove a pin only if zero GPU VA pages are currently bound to it.
    pub fn remove_if_unbound(&mut self, object: u64) -> Result<Pin, UnpinError> {
        let idx = self
            .pins
            .iter()
            .position(|p| p.is_some_and(|p| p.object == object))
            .ok_or(UnpinError::Stale)?;
        let pin = self.pins[idx].ok_or(UnpinError::Stale)?;
        if pin.bound_pages != 0 {
            return Err(UnpinError::Busy);
        }
        self.pins[idx] = None;
        Ok(pin)
    }

    /// Force-remove a pin after its mappings were unmapped (e.g. `Close` / `owner_exit`).
    pub fn force_remove(&mut self, object: u64) -> Option<Pin> {
        let idx = self.pins.iter().position(|p| p.is_some_and(|p| p.object == object))?;
        self.pins[idx].take()
    }

    /// True if `page` (4 KiB-aligned) is covered by an active sparse range.
    pub fn is_sparse(&self, page: u64) -> bool {
        self.sparse
            .iter()
            .flatten()
            .any(|s| page >= s.start && page < s.end)
    }

    /// True if `page` (4 KiB-aligned) is currently backed by a pinned object.
    pub fn is_mapped(&self, page: u64) -> bool {
        self.mappings
            .iter()
            .flatten()
            .any(|m| page >= m.start && page < m.end)
    }

    /// Whether `caller` has something bound at every page of `[va, va + bytes)`.
    pub fn covers(&mut self, caller: u32, va: u64, bytes: u64) -> bool {
        let Some(end) = va.checked_add(bytes) else { return false };
        let mut at = va;
        while at < end {
            let holds = |m: &Option<Mapping>| m.is_some_and(|m| m.caller == caller && m.start <= at && at < m.end);
            if !holds(&self.mappings[self.last_hit]) {
                let Some(hit) = self.mappings.iter().position(holds) else { return false };
                self.last_hit = hit;
            }
            at = self.mappings[self.last_hit].map_or(end, |m| m.end);
        }
        true
    }

    fn adjust_bound(&mut self, object: u64, delta: i64) {
        if let Some(pin) = self.pins.iter_mut().flatten().find(|p| p.object == object) {
            if delta >= 0 {
                pin.bound_pages = pin.bound_pages.saturating_add(delta as u64);
            } else {
                pin.bound_pages = pin.bound_pages.saturating_sub(delta.unsigned_abs());
            }
        }
    }

    /// Live mapping entries (after merging neighbours).
    pub fn mapping_count(&self) -> usize {
        MAX_MAPPINGS - self.free_mapping_slots()
    }

    fn free_mapping_slots(&self) -> usize {
        self.mappings.iter().filter(|m| m.is_none()).count()
    }

    fn push_mapping(&mut self, m: Mapping) -> bool {
        if let Some(slot) = self.mappings.iter_mut().find(|s| s.is_none()) {
            *slot = Some(m);
            true
        } else {
            false
        }
    }

    /// Carve `[va, end)` out of existing mappings (optionally restricted to
    /// `only_caller`), splitting any mapping that strictly straddles `[va, end)`
    /// and decrementing affected pin counts.
    fn carve_mappings(&mut self, va: u64, end: u64, only_caller: Option<u32>) -> Result<(), ()> {
        // Count splits first so we never partially mutate on slot exhaustion.
        let mut splits = 0usize;
        for m in self.mappings.iter().flatten() {
            if only_caller.is_some_and(|c| m.caller != c) {
                continue;
            }
            if m.start < va && m.end > end {
                splits += 1;
            }
        }
        if splits > self.free_mapping_slots() {
            return Err(());
        }
        for i in 0..MAX_MAPPINGS {
            let Some(m) = self.mappings[i] else { continue };
            if only_caller.is_some_and(|c| m.caller != c) {
                continue;
            }
            if m.end <= va || m.start >= end {
                continue;
            }
            let ov_start = m.start.max(va);
            let ov_end = m.end.min(end);
            let ov_pages = (ov_end - ov_start) / PAGE;
            self.adjust_bound(m.object, -(ov_pages as i64));
            if m.start < va && m.end > end {
                self.mappings[i] = Some(Mapping { caller: m.caller, start: m.start, end: va, object: m.object });
                let ok = self.push_mapping(Mapping { caller: m.caller, start: end, end: m.end, object: m.object });
                debug_assert!(ok);
            } else if m.start < va {
                self.mappings[i] = Some(Mapping { caller: m.caller, start: m.start, end: va, object: m.object });
            } else if m.end > end {
                self.mappings[i] = Some(Mapping { caller: m.caller, start: end, end: m.end, object: m.object });
            } else {
                self.mappings[i] = None;
            }
        }
        Ok(())
    }

    /// Record a new binding `[va, va + bytes)` -> `object`.
    pub fn record_bind(&mut self, va: u64, bytes: u64, object: u64) -> Result<(), ()> {
        let Some(pin) = self.get(object) else {
            return Err(());
        };
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        let end = va + bytes;
        // Ensure room for splits + 1 new entry before mutating.
        let mut splits = 0usize;
        let mut exact_freed = 0usize;
        for m in self.mappings.iter().flatten() {
            if m.start < va && m.end > end {
                splits += 1;
            } else if m.start >= va && m.end <= end {
                exact_freed += 1;
            }
        }
        if splits + 1 > self.free_mapping_slots() + exact_freed {
            return Err(());
        }
        self.carve_mappings(va, end, None)?;
        // Merge with a neighbour of the same caller and object (refcounts and
        // teardown only need the VA range and the object, not the offset).
        let mut start = va;
        let mut stop = end;
        for i in 0..MAX_MAPPINGS {
            let Some(m) = self.mappings[i] else { continue };
            if m.caller == pin.caller && m.object == object && (m.end == start || m.start == stop) {
                start = start.min(m.start);
                stop = stop.max(m.end);
                self.mappings[i] = None;
            }
        }
        if !self.push_mapping(Mapping { caller: pin.caller, start, end: stop, object }) {
            return Err(());
        }
        self.adjust_bound(object, (bytes / PAGE) as i64);
        Ok(())
    }

    /// Record an unbind of `[va, va + bytes)` across all callers.
    pub fn record_unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        self.carve_mappings(va, va + bytes, None)
    }

    /// Record an unbind of `[va, va + bytes)` restricted to `caller`'s mappings.
    pub fn record_unbind_for(&mut self, caller: u32, va: u64, bytes: u64) -> Result<(), ()> {
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        self.carve_mappings(va, va + bytes, Some(caller))
    }

    /// Record sparse residency on/off for `[va, va + bytes)`.
    pub fn record_sparse(&mut self, va: u64, bytes: u64, on: bool) -> Result<(), ()> {
        self.record_sparse_for(0, va, bytes, on)
    }

    /// Record sparse residency on/off for `[va, va + bytes)` owned by `caller`.
    pub fn record_sparse_for(&mut self, caller: u32, va: u64, bytes: u64, on: bool) -> Result<(), ()> {
        if !valid_va_range(va, bytes) || va >= VA_OWN_START {
            return Err(());
        }
        let end = va + bytes;
        let free = self.sparse.iter().filter(|s| s.is_none()).count();
        let mut splits = 0usize;
        let mut exact_freed = 0usize;
        for s in self.sparse.iter().flatten() {
            if s.caller != caller {
                continue;
            }
            if s.start < va && s.end > end {
                splits += 1;
            } else if s.start >= va && s.end <= end {
                exact_freed += 1;
            }
        }
        let need = splits + usize::from(on);
        if need > free + exact_freed {
            return Err(());
        }
        for i in 0..MAX_SPARSE {
            let Some(s) = self.sparse[i] else { continue };
            if s.caller != caller || s.end <= va || s.start >= end {
                continue;
            }
            if s.start < va && s.end > end {
                self.sparse[i] = Some(SparseRange { caller, start: s.start, end: va });
                if let Some(slot) = self.sparse.iter_mut().find(|x| x.is_none()) {
                    *slot = Some(SparseRange { caller, start: end, end: s.end });
                }
            } else if s.start < va {
                self.sparse[i] = Some(SparseRange { caller, start: s.start, end: va });
            } else if s.end > end {
                self.sparse[i] = Some(SparseRange { caller, start: end, end: s.end });
            } else {
                self.sparse[i] = None;
            }
        }
        if on {
            if let Some(slot) = self.sparse.iter_mut().find(|x| x.is_none()) {
                *slot = Some(SparseRange { caller, start: va, end });
            } else {
                return Err(());
            }
        }
        Ok(())
    }

    /// Iterate all currently mapped VA ranges `(start, end)` (for teardown).
    pub fn mapped_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.mappings.iter().flatten().map(|m| (m.start, m.end))
    }

    /// Iterate all currently sparse VA ranges `(start, end)` (for teardown).
    pub fn sparse_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.sparse.iter().flatten().map(|s| (s.start, s.end))
    }

    /// Clear all mapping and sparse metadata (after hardware PTEs were cleared).
    pub fn clear_all_mappings(&mut self) {
        // In place: a `[None; MAX_MAPPINGS]` temporary would be ~160 KiB of stack.
        for m in self.mappings.iter_mut() { *m = None; }
        for s in self.sparse.iter_mut() { *s = None; }
        for pin in self.pins.iter_mut().flatten() {
            pin.bound_pages = 0;
        }
    }

    /// Pop one mapped or sparse VA range for iterative teardown without fixed
    /// stack buffers. Decrements the associated pin's `bound_pages` when popping
    /// a mapped extent.
    pub fn pop_any_extent(&mut self) -> Option<(u64, u64)> {
        for slot in &mut self.mappings {
            if let Some(m) = slot.take() {
                let pages = (m.end - m.start) / PAGE;
                self.adjust_bound(m.object, -(pages as i64));
                return Some((m.start, m.end));
            }
        }
        for slot in &mut self.sparse {
            if let Some(s) = slot.take() {
                return Some((s.start, s.end));
            }
        }
        None
    }

    /// Pop one mapped VA range belonging to `caller` for per-client teardown
    /// without disturbing other active clients. Decrements the associated pin's
    /// `bound_pages`.
    pub fn pop_caller_mapping(&mut self, caller: u32) -> Option<(u64, u64)> {
        for slot in &mut self.mappings {
            if slot.is_some_and(|m| m.caller == caller) {
                if let Some(m) = slot.take() {
                    let pages = (m.end - m.start) / PAGE;
                    self.adjust_bound(m.object, -(pages as i64));
                    return Some((m.start, m.end));
                }
            }
        }
        None
    }

    /// Pop one sparse VA range belonging to `caller` for per-client teardown
    /// without disturbing other active clients.
    pub fn pop_caller_sparse(&mut self, caller: u32) -> Option<(u64, u64)> {
        for slot in &mut self.sparse {
            if slot.is_some_and(|s| s.caller == caller) {
                if let Some(s) = slot.take() {
                    return Some((s.start, s.end));
                }
            }
        }
        None
    }

    /// Return all active pins belonging to `caller`.
    pub fn caller_pins(&self, caller: u32) -> impl Iterator<Item = Pin> + '_ {
        self.pins.iter().flatten().copied().filter(move |p| p.caller == caller)
    }
}

/// Allocates zeroed 4 KiB local-VRAM page tables from 64 KiB `ProgramVram` chunks.
pub struct PageTablePool {
    vram: ProgramVram,
    slot: ProgramSlot,
    current: Option<(VramAlloc, usize)>,
}

impl PageTablePool {
    pub fn new(vram: ProgramVram, slot: ProgramSlot) -> Self {
        Self { vram, slot, current: None }
    }

    /// Allocate and initialize [`PageTablePool`] directly on the heap, avoiding any
    /// 32 KiB `ProgramVram` stack allocation.
    pub fn boxed(pool: Range<u64>, slot: ProgramSlot) -> Result<alloc::boxed::Box<Self>, Error> {
        let layout = core::alloc::Layout::new::<Self>();
        // SAFETY: `Self` is non-zero-sized.
        let raw = unsafe { alloc::alloc::alloc(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `raw` points to valid, aligned, writable memory for `Self`.
        if let Err(e) = unsafe { Self::init_in_place(raw, pool, slot) } {
            unsafe { alloc::alloc::dealloc(raw as *mut u8, layout) };
            return Err(e);
        }
        // SAFETY: `init_in_place` initialized all fields.
        Ok(unsafe { alloc::boxed::Box::from_raw(raw) })
    }

    /// Initialize [`PageTablePool`] directly into `dst`, avoiding a 32 KiB
    /// `ProgramVram` stack temporary on no_std service threads.
    ///
    /// # Safety
    /// `dst` must be valid, writable, and properly aligned for `PageTablePool`.
    pub unsafe fn init_in_place(
        dst: *mut Self,
        pool: Range<u64>,
        slot: ProgramSlot,
    ) -> Result<(), Error> {
        unsafe {
            ProgramVram::init_in_place(core::ptr::addr_of_mut!((*dst).vram), pool)?;
            core::ptr::addr_of_mut!((*dst).slot).write(slot);
            core::ptr::addr_of_mut!((*dst).current).write(None);
        }
        Ok(())
    }

    pub fn pool_extent(&self) -> Range<u64> {
        self.vram.pool()
    }

    /// Allocate one guaranteed-zeroed 4 KiB VRAM page for a page table.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; `ProgramVram` pool is exclusively owned for this epoch.
    pub unsafe fn alloc_zero_page(&mut self, mmio: &mut impl Mmio) -> Result<u64, Error> {
        if let Some((ref alloc, ref mut cursor)) = self.current {
            if *cursor < PAGES_PER_CHUNK {
                let addr = alloc.extent().start + (*cursor as u64) * PAGE;
                *cursor += 1;
                return Ok(addr);
            }
        }
        let dirty = self.vram.alloc(self.slot, CHUNK)?;
        let cleared = unsafe { dirty.clear(mmio)? };
        let addr = cleared.extent().start;
        self.current = Some((cleared, 1));
        Ok(addr)
    }
}

struct Pd0Entry {
    pd2_idx: u16,
    pd1_idx: u16,
    phys: u64,
    /// Where each window's entry is in `DynamicVas::leaves`, plus one; 0 is none.
    leaf: [u16; PD0_WINDOWS],
}

/// The three indices of `va`'s window: PD2, PD1 and PD0.
fn window_indices(va: u64) -> (u16, u16, usize) {
    (((va >> 38) & 0x1ff) as u16, ((va >> 29) & 0x1ff) as u16, ((va >> 21) & 0xff) as usize)
}

#[derive(Clone, Copy)]
struct LeafEntry {
    /// The table of 4 KiB entries. It is kept right under large pages too, so a large page
    /// can be given up at any time.
    phys: u64,
    /// This window's 16-byte entry in PD0.
    pd0_at: u64,
    /// The table of 32 entries of 64 KiB; 0 until one is needed.
    big: u64,
    /// The PD0 entry is one 2 MiB page and names no table.
    huge: bool,
}

/// A 64 KiB table is 256 bytes (Nouveau `gp100_vmm_desc_16`: 5 bits of 8 bytes).
const BIG_ENTRIES: usize = (WINDOW / pte::BIG_PAGE_BYTES) as usize;
const BIG_TABLE: u64 = BIG_ENTRIES as u64 * 8;
const PAGES_PER_BIG: usize = (pte::BIG_PAGE_BYTES / PAGE) as usize;

/// What a run of pages in one window now maps to.
#[derive(Clone)]
struct Run {
    phys: u64,
    owned: Range<u64>,
    access: Access,
    kind: u8,
}

/// Dynamic multi-level GA104 VAS table walker & updater.
pub struct DynamicVas {
    local: Range<u64>,
    root: u64,
    pool: Option<alloc::boxed::Box<PageTablePool>>,
    /// PD1 tables below `pd2[1..]`: index and address.
    pd1s: [Option<(u16, u64)>; MAX_DYNAMIC_PD1],
    /// Table pages out of use, cleared when taken again.
    spare: alloc::vec::Vec<u64>,
    pd0s: alloc::vec::Vec<Pd0Entry>,
    /// Grows with use: most programs need a few hundred of the most there can be.
    leaves: alloc::vec::Vec<LeafEntry>,
    /// Pages cut into 64 KiB tables, and how many tables the last one has given out.
    big_pages: alloc::vec::Vec<u64>,
    big_used: u64,
}

impl DynamicVas {
    pub fn new(local: Range<u64>, root: u64, pool: Option<PageTablePool>) -> Self {
        let mut uninit = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `uninit` points to valid, aligned storage for `Self`.
        unsafe { Self::init_in_place(uninit.as_mut_ptr(), local, root, pool.map(alloc::boxed::Box::new)) };
        // SAFETY: `init_in_place` initialized every field.
        unsafe { uninit.assume_init() }
    }

    /// Allocate and initialize [`DynamicVas`] directly on the heap (zero stack temporaries).
    pub fn boxed(
        local: Range<u64>,
        root: u64,
        pool: Option<alloc::boxed::Box<PageTablePool>>,
    ) -> alloc::boxed::Box<Self> {
        let layout = core::alloc::Layout::new::<Self>();
        // SAFETY: `Self` is non-zero-sized.
        let raw = unsafe { alloc::alloc::alloc(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `raw` points to valid, aligned, writable memory for `Self`.
        unsafe { Self::init_in_place(raw, local, root, pool) };
        // SAFETY: `init_in_place` initialized all fields.
        unsafe { alloc::boxed::Box::from_raw(raw) }
    }

    /// Initialize [`DynamicVas`] directly into `dst` (e.g. static BSS or heap `Box`),
    /// avoiding a ~33 KiB stack temporary.
    ///
    /// # Safety
    /// `dst` must be valid, writable, and properly aligned for `DynamicVas`.
    pub unsafe fn init_in_place(
        dst: *mut Self,
        local: Range<u64>,
        root: u64,
        pool: Option<alloc::boxed::Box<PageTablePool>>,
    ) {
        unsafe {
            core::ptr::addr_of_mut!((*dst).local).write(local);
            core::ptr::addr_of_mut!((*dst).root).write(root);
            core::ptr::addr_of_mut!((*dst).pool).write(pool);
            core::ptr::addr_of_mut!((*dst).pd1s).write([None; MAX_DYNAMIC_PD1]);
            core::ptr::addr_of_mut!((*dst).spare).write(alloc::vec::Vec::new());
            core::ptr::addr_of_mut!((*dst).pd0s).write(alloc::vec::Vec::new());
            core::ptr::addr_of_mut!((*dst).leaves).write(alloc::vec::Vec::new());
            core::ptr::addr_of_mut!((*dst).big_pages).write(alloc::vec::Vec::new());
            core::ptr::addr_of_mut!((*dst).big_used).write(0);
        }
    }

    pub fn local(&self) -> Range<u64> {
        self.local.clone()
    }

    pub fn root(&self) -> u64 {
        self.root
    }

    pub fn has_dynamic_pool(&self) -> bool {
        self.pool.is_some()
    }

    fn pd1_addr(&self) -> u64 {
        self.local.start + gr_vm::PD1_INDEX as u64 * PAGE
    }

    fn pd2_addr(&self) -> u64 {
        self.local.start + gr_vm::PD2_INDEX as u64 * PAGE
    }

    fn legacy_leaf_entry(&self, va: u64) -> Option<(u64, Range<u64>)> {
        if !(LEGACY_BIND_START..LEGACY_BIND_END).contains(&va) || va % PAGE != 0 {
            return None;
        }
        let table = self.local.start + (va / WINDOW) * PAGE;
        let at = table + (va % WINDOW) / PAGE * 8;
        (at + 8 <= self.local.end).then(|| (at, self.local.clone()))
    }

    fn pd0(&self, va: u64) -> Option<usize> {
        let (pd2_idx, pd1_idx, _) = window_indices(va);
        self.pd0s.iter().position(|e| e.pd2_idx == pd2_idx && e.pd1_idx == pd1_idx)
    }

    /// The entry of `va`'s window in `leaves`.
    fn leaf_index(&self, va: u64) -> Option<usize> {
        let (_, _, window) = window_indices(va);
        usize::from(self.pd0s[self.pd0(va)?].leaf[window]).checked_sub(1)
    }

    fn lookup_leaf_entry(&self, va: u64) -> Option<(u64, Range<u64>)> {
        if let Some(hit) = self.legacy_leaf_entry(va) {
            return Some(hit);
        }
        let entry = &self.leaves[self.leaf_index(va)?];
        let pool_extent = self.pool.as_ref()?.pool_extent();
        let at = entry.phys + ((va % WINDOW) / PAGE) * 8;
        Some((at, pool_extent))
    }

    /// A zeroed page for a table.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; the pool is owned by this address space.
    unsafe fn table_page(&mut self, mmio: &mut impl Mmio) -> Result<u64, &'static str> {
        let pool = self.pool.as_mut().ok_or("no_table_pool")?;
        let Some(page) = self.spare.pop() else {
            return unsafe { pool.alloc_zero_page(mmio) }.map_err(|_| "page_tables_full");
        };
        unsafe { pramin::write_entries_batch(mmio, pool.pool_extent(), page, &[0; PAGES_PER_WINDOW as usize]) }
            .map_err(|_| "pramin")?;
        Ok(page)
    }

    /// The last program here is gone: takes every directory made for programs out and keeps
    /// the table pages for reuse. Each program uses other addresses, so without this the
    /// tables run out after a few of them (x17 v631: Zebra, after Fernbank and three more).
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; nothing but the fixed tables' range is mapped or used by
    /// GPU work.
    pub unsafe fn forget_all(&mut self, mmio: &mut impl Mmio, clock: &mut impl Clock) -> Result<(), &'static str> {
        if self.pd0s.is_empty() && self.pd1s.iter().all(Option::is_none) {
            return Ok(());
        }
        let below_fixed_pd1 = self.pd0s.iter().filter(|entry| entry.pd2_idx == 0)
            .map(|entry| self.pd1_addr() + u64::from(entry.pd1_idx) * 8);
        let below_pd2 = self.pd1s.iter().flatten().map(|&(index, _)| self.pd2_addr() + u64::from(index) * 8);
        for at in below_fixed_pd1.chain(below_pd2) {
            unsafe { pramin::write_entries_batch(mmio, self.local.clone(), at, &[0]) }.map_err(|_| "pramin_directory")?;
        }
        // The pages are free only once the GPU holds no directory entry that names them.
        unsafe { tlb::invalidate_new(mmio, clock, self.root, tlb::Aperture::LocalVram) }.map_err(|_| "tlb")?;
        self.spare.extend(self.pd1s.iter_mut().filter_map(Option::take).map(|(_, page)| page));
        self.spare.extend(self.pd0s.drain(..).map(|entry| entry.phys));
        self.spare.extend(self.leaves.drain(..).map(|leaf| leaf.phys));
        self.spare.append(&mut self.big_pages);
        self.big_used = 0;
        Ok(())
    }

    /// A zeroed table of 64 KiB entries.
    ///
    /// # Safety
    /// As [`Self::table_page`].
    unsafe fn big_table(&mut self, mmio: &mut impl Mmio) -> Result<u64, &'static str> {
        if self.big_pages.is_empty() || self.big_used == PAGE / BIG_TABLE {
            let page = unsafe { self.table_page(mmio) }?;
            self.big_pages.push(page);
            self.big_used = 0;
        }
        let page = *self.big_pages.last().ok_or("big_table")?;
        self.big_used += 1;
        Ok(page + (self.big_used - 1) * BIG_TABLE)
    }

    /// Brings the large pages of `va`'s window in line after `count` of its 4 KiB entries
    /// from `va` on have changed to `run` (`None`: to nothing).
    ///
    /// The walker looks at a 2 MiB page first, then at the 64 KiB table, and at the 4 KiB
    /// table only where the 64 KiB entry is zero (Nouveau `gp100_vmm_lpt_invalid`). So with
    /// the small entries always written, a large page only saves the GPU address lookups.
    ///
    /// # Safety
    /// As [`Self::map_vram`], and the caller flushes the TLB afterwards.
    unsafe fn large_pages(&mut self, mmio: &mut impl Mmio, va: u64, count: usize, run: Option<Run>) -> Result<(), &'static str> {
        let va_2m = va & !(WINDOW - 1);
        if self.legacy_leaf_entry(va).is_some() {
            return Ok(());
        }
        let index = self.leaf_index(va).ok_or("no_leaf")?;
        let LeafEntry { phys: small, pd0_at, mut big, huge, .. } = self.leaves[index];
        let owned = self.pool.as_ref().ok_or("no_table_pool")?.pool_extent();
        let first = ((va - va_2m) / PAGE) as usize;

        if let Some(run) = run.as_ref().filter(|run| count as u64 == PAGES_PER_WINDOW && run.phys % WINDOW == 0) {
            if let Some(leaf) = pte::program_leaf(Aperture::LocalVideo, run.owned.clone(), run.phys, run.access, run.kind) {
                // The second half first: nothing in this window was in use.
                for (at, word) in [(pd0_at + 8, 0), (pd0_at, leaf)] {
                    unsafe { pramin::replace_entry(mmio, owned.clone(), at, word) }.map_err(|_| "pramin_huge")?;
                }
                self.leaves[index].huge = true;
                return Ok(());
            }
        }

        let mut entries = [0u64; BIG_ENTRIES];
        let (from, to) = (first / PAGES_PER_BIG, (first + count).div_ceil(PAGES_PER_BIG));
        if let Some(run) = &run {
            for (b, entry) in entries.iter_mut().enumerate().take(to).skip(from) {
                let page = b * PAGES_PER_BIG;
                if page < first || page + PAGES_PER_BIG > first + count {
                    continue;
                }
                let phys = run.phys + (page - first) as u64 * PAGE;
                *entry = pte::big_page_leaf(Aperture::LocalVideo, run.owned.clone(), phys, run.access, run.kind).unwrap_or(0);
            }
        }
        let wanted = entries.iter().any(|&e| e != 0);
        if big == 0 && wanted {
            // Out of tables: the small pages do the work.
            let Ok(table) = (unsafe { self.big_table(mmio) }) else { return Ok(()) };
            big = table;
        }
        if big != 0 {
            // Under a 2 MiB page the table still says what was here before it.
            let part = if huge { 0..BIG_ENTRIES } else { from..to };
            unsafe { pramin::write_entries_batch(mmio, owned.clone(), big + part.start as u64 * 8, &entries[part]) }
                .map_err(|_| "pramin_big")?;
        }
        if huge || big != self.leaves[index].big {
            let pointer = |table| pde::directory_pointer(owned.clone(), table, Aperture::LocalVideo).ok_or("pde_encode");
            if huge {
                // While the 2 MiB page holds, the walker does not read this half.
                unsafe { pramin::replace_entry(mmio, owned.clone(), pd0_at + 8, pointer(small)?) }.map_err(|_| "pramin_pd0")?;
            }
            let word = if big == 0 { 0 } else {
                pde::big_table_pointer(owned.clone(), big, Aperture::LocalVideo).ok_or("pde_encode")?
            };
            unsafe { pramin::replace_entry(mmio, owned, pd0_at, word) }.map_err(|_| "pramin_pd0")?;
            self.leaves[index].huge = false;
            self.leaves[index].big = big;
        }
        Ok(())
    }

    /// Ensure the 4 KiB leaf table for `va` exists in VRAM and return the
    /// physical address of `va`'s 8-byte PTE slot and the owned VRAM range
    /// containing it.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; the VAS root is owned by this service.
    unsafe fn ensure_leaf_entry(
        &mut self,
        mmio: &mut impl Mmio,
        va: u64,
    ) -> Result<(u64, Range<u64>), &'static str> {
        if let Some(hit) = self.legacy_leaf_entry(va) {
            return Ok(hit);
        }
        if !valid_va_range(va, PAGE) {
            return Err("outside_range");
        }
        if let Some(hit) = self.lookup_leaf_entry(va) {
            return Ok(hit);
        }
        let pool_extent = self
            .pool
            .as_ref()
            .ok_or("no_table_pool")?
            .pool_extent();

        let (pd2_idx, pd1_idx, window) = window_indices(va);
        // Safety guard: never touch PD1[0] (fixed local tables) or PD1[8] (R535 reserved).
        if pd2_idx == 0 && (pd1_idx == 0 || pd1_idx == 8) {
            return Err("reserved_pde");
        }

        // 1. Ensure PD1 exists for pd2_idx (0 is in self.local, the others are dynamic).
        let (pd1_phys, pd1_owned) = if pd2_idx == 0 {
            (self.pd1_addr(), self.local.clone())
        } else if let Some((_, phys)) = self.pd1s.iter().flatten().find(|(index, _)| *index == pd2_idx) {
            (*phys, pool_extent.clone())
        } else {
            let slot = self.pd1s.iter().position(Option::is_none).ok_or("pd1_full")?;
            {
                let phys = unsafe { self.table_page(mmio) }?;
                let ptr = pde::directory_pointer(pool_extent.clone(), phys, Aperture::LocalVideo)
                    .ok_or("pde_encode")?;
                let at = self.pd2_addr() + u64::from(pd2_idx) * 8;
                unsafe { pramin::replace_entry(mmio, self.local.clone(), at, ptr) }
                    .map_err(|_| "pramin_pd2")?;
                self.pd1s[slot] = Some((pd2_idx, phys));
                (phys, pool_extent.clone())
            }
        };

        // 2. Ensure PD0 exists for (pd2_idx, pd1_idx).
        let pd0 = if let Some(pd0) = self.pd0(va) {
            pd0
        } else {
            if self.pd0s.len() >= MAX_DYNAMIC_PD0 || self.pd0s.try_reserve(1).is_err() {
                return Err("pd0_full");
            }
            let phys = unsafe { self.table_page(mmio) }?;
            let ptr = pde::directory_pointer(pool_extent.clone(), phys, Aperture::LocalVideo)
                .ok_or("pde_encode")?;
            let at = pd1_phys + u64::from(pd1_idx) * 8;
            unsafe { pramin::replace_entry(mmio, pd1_owned, at, ptr) }
                .map_err(|_| "pramin_pd1")?;
            self.pd0s.push(Pd0Entry { pd2_idx, pd1_idx, phys, leaf: [0; PD0_WINDOWS] });
            self.pd0s.len() - 1
        };

        // 3. Allocate 2 MiB leaf table and link into PD0's small-table slot (high 8 bytes of dual PDE).
        if self.leaves.len() >= MAX_DYNAMIC_LEAVES || self.leaves.try_reserve(1).is_err() {
            return Err("leaves_full");
        }
        let leaf_phys = unsafe { self.table_page(mmio) }?;
        let ptr = pde::directory_pointer(pool_extent.clone(), leaf_phys, Aperture::LocalVideo)
            .ok_or("pde_encode")?;
        let pd0_at = self.pd0s[pd0].phys + window as u64 * 16;
        unsafe { pramin::replace_entry(mmio, pool_extent.clone(), pd0_at + 8, ptr) }
            .map_err(|_| "pramin_pd0")?;
        self.leaves.push(LeafEntry { phys: leaf_phys, pd0_at, big: 0, huge: false });
        self.pd0s[pd0].leaf[window] = self.leaves.len() as u16;
        let pte_at = leaf_phys + ((va % WINDOW) / PAGE) * 8;
        Ok((pte_at, pool_extent))
    }

    /// Map `pages` coherent host pages starting at `device_start` (within `owned_iova`)
    /// at `[va, va + pages * 4096)` with GP100 PTE `kind`, then invalidate the GPU TLB.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; `owned_iova` stays pinned until unmapped and TLB-flushed.
    pub unsafe fn map_coherent(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        device_start: u64,
        owned_iova: Range<u64>,
        kind: u8,
    ) -> Result<(), &'static str> {
        unsafe {
            self.map_aperture(mmio, clock, Aperture::CoherentSystem, Access::ReadWrite, va, pages, device_start, owned_iova, kind)
        }
    }

    /// [`Self::map_coherent`] for a program's own memory, which the GPU's L2 cache may keep.
    /// Without that every read crosses PCIe again (x17 v632: 1.8 us for each of 3,073 cubes
    /// that share 36 corners). See [`pte::cached`] for what its batches need.
    ///
    /// # Safety
    /// As [`Self::map_coherent`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn map_cached(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        device_start: u64,
        owned_iova: Range<u64>,
        kind: u8,
    ) -> Result<(), &'static str> {
        unsafe {
            self.map_leaves(mmio, clock, Aperture::CoherentSystem, Access::ReadWrite, true, va, pages, device_start, owned_iova, kind)
        }
    }

    /// Map `pages` local GDDR6 VRAM pages starting at `phys_start` (within `owned_vram`)
    /// at `[va, va + pages * 4096)` with GP100 PTE `kind`, then invalidate the GPU TLB.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; `owned_vram` stays allocated & cleared until unmapped and TLB-flushed.
    pub unsafe fn map_vram(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        phys_start: u64,
        owned_vram: Range<u64>,
        kind: u8,
    ) -> Result<(), &'static str> {
        unsafe {
            self.map_aperture(mmio, clock, Aperture::LocalVideo, Access::ReadWrite, va, pages, phys_start, owned_vram, kind)
        }
    }

    /// Map memory that belongs to another address space's program, for reading only.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; `owned` stays that program's until unmapped and TLB-flushed.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn map_read_only(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        start: u64,
        owned: Range<u64>,
        vram: bool,
        kind: u8,
    ) -> Result<(), &'static str> {
        let aperture = if vram { Aperture::LocalVideo } else { Aperture::CoherentSystem };
        unsafe { self.map_aperture(mmio, clock, aperture, Access::ReadOnly, va, pages, start, owned, kind) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn map_aperture(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        aperture: Aperture,
        access: Access,
        va: u64,
        pages: u64,
        phys_start: u64,
        owned: Range<u64>,
        kind: u8,
    ) -> Result<(), &'static str> {
        unsafe { self.map_leaves(mmio, clock, aperture, access, false, va, pages, phys_start, owned, kind) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn map_leaves(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        aperture: Aperture,
        access: Access,
        cached: bool,
        va: u64,
        pages: u64,
        phys_start: u64,
        owned: Range<u64>,
        kind: u8,
    ) -> Result<(), &'static str> {
        let mut batch = [0u64; PAGES_PER_WINDOW as usize];
        let mut written = 0u64;
        let mut res = Ok(());
        while written < pages {
            let chunk_va = va + written * PAGE;
            let count = window_batch_len(chunk_va, pages - written);
            for j in 0..count {
                let page_idx = written + j as u64;
                match pte::program_leaf(
                    aperture,
                    owned.clone(),
                    phys_start + page_idx * PAGE,
                    access,
                    kind,
                ) {
                    Some(v) => batch[j] = if cached { pte::cached(v) } else { v },
                    None => {
                        res = Err("leaf");
                        break;
                    }
                }
            }
            if res.is_err() {
                break;
            }
            let (base_at, owned_vram) = match unsafe { self.ensure_leaf_entry(mmio, chunk_va) } {
                Ok(pair) => pair,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            };
            if unsafe { pramin::write_entries_batch(mmio, owned_vram, base_at, &batch[..count]) }
                .is_err()
            {
                res = Err("pramin");
                break;
            }
            written += count as u64;
            // 64 KiB and 2 MiB pages for video memory; CPU memory stays in 4 KiB pages, as in Nouveau.
            let run = (aperture == Aperture::LocalVideo).then(|| Run {
                phys: phys_start + (written - count as u64) * PAGE, owned: owned.clone(), access, kind,
            });
            if let Err(e) = unsafe { self.large_pages(mmio, chunk_va, count, run) } {
                res = Err(e);
                break;
            }
        }
        if res.is_err() && written > 0 {
            let zeros = [0u64; PAGES_PER_WINDOW as usize];
            let mut cleared = 0u64;
            while cleared < written {
                let chunk_va = va + cleared * PAGE;
                let count = window_batch_len(chunk_va, written - cleared);
                if let Some((base_at, owned_vram)) = self.lookup_leaf_entry(chunk_va) {
                    let _ = unsafe {
                        pramin::write_entries_batch(mmio, owned_vram, base_at, &zeros[..count])
                    };
                    let _ = unsafe { self.large_pages(mmio, chunk_va, count, None) };
                }
                cleared += count as u64;
            }
        }
        let flushed = unsafe { tlb::invalidate_new(mmio, clock, self.root, tlb::Aperture::LocalVram) };
        res?;
        flushed.map_err(|_| "tlb")
    }

    /// Unmap `[va, va + pages * 4096)`. Any page where `restore_sparse(page_va)` is
    /// true gets `pte::SPARSE_LEAF`; all others get `0`. Then invalidates the GPU TLB.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; no GPU work still references the cleared translations.
    pub unsafe fn unmap_range(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        restore_sparse: impl Fn(u64) -> bool,
    ) -> Result<(), &'static str> {
        let mut batch = [0u64; PAGES_PER_WINDOW as usize];
        let mut touched = false;
        let mut res = Ok(());
        let mut done = 0u64;
        while done < pages {
            let chunk_va = va + done * PAGE;
            let count = window_batch_len(chunk_va, pages - done);
            let mut any_sparse = false;
            for j in 0..count {
                let page_va = chunk_va + (j as u64) * PAGE;
                if restore_sparse(page_va) {
                    batch[j] = pte::SPARSE_LEAF;
                    any_sparse = true;
                } else {
                    batch[j] = 0;
                }
            }
            let target = if any_sparse {
                match unsafe { self.ensure_leaf_entry(mmio, chunk_va) } {
                    Ok(pair) => Some(pair),
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            } else {
                self.lookup_leaf_entry(chunk_va)
            };
            if let Some((base_at, owned_vram)) = target {
                if unsafe { pramin::write_entries_batch(mmio, owned_vram, base_at, &batch[..count]) }
                    .is_err()
                {
                    res = Err("pramin");
                    break;
                }
                touched = true;
                if let Err(e) = unsafe { self.large_pages(mmio, chunk_va, count, None) } {
                    res = Err(e);
                    break;
                }
            }
            done += count as u64;
        }
        if touched {
            let flushed =
                unsafe { tlb::invalidate_new(mmio, clock, self.root, tlb::Aperture::LocalVram) };
            res?;
            flushed.map_err(|_| "tlb")?;
        } else {
            res?;
        }
        Ok(())
    }

    /// Set or clear `pte::SPARSE_LEAF` on every currently unbacked page in
    /// `[va, va + pages * 4096)`, then invalidate the GPU TLB.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; VAS root is owned by this service.
    pub unsafe fn apply_sparse(
        &mut self,
        mmio: &mut impl Mmio,
        clock: &mut impl Clock,
        va: u64,
        pages: u64,
        on: bool,
        is_mapped: impl Fn(u64) -> bool,
    ) -> Result<(), &'static str> {
        let value = if on { pte::SPARSE_LEAF } else { 0 };
        let batch = [value; PAGES_PER_WINDOW as usize];
        let mut touched = false;
        let mut res = Ok(());
        let mut done = 0u64;
        while done < pages {
            let chunk_va = va + done * PAGE;
            let count = window_batch_len(chunk_va, pages - done);
            let mut j = 0usize;
            while j < count {
                if is_mapped(chunk_va + (j as u64) * PAGE) {
                    j += 1;
                    continue;
                }
                let run_start = j;
                while j < count && !is_mapped(chunk_va + (j as u64) * PAGE) {
                    j += 1;
                }
                let run_va = chunk_va + (run_start as u64) * PAGE;
                let run_len = j - run_start;
                let target = if on {
                    match unsafe { self.ensure_leaf_entry(mmio, run_va) } {
                        Ok(pair) => Some(pair),
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                } else {
                    self.lookup_leaf_entry(run_va)
                };
                if let Some((base_at, owned_vram)) = target {
                    if unsafe {
                        pramin::write_entries_batch(mmio, owned_vram, base_at, &batch[..run_len])
                    }
                    .is_err()
                    {
                        res = Err("pramin");
                        break;
                    }
                    touched = true;
                }
            }
            if res.is_err() {
                break;
            }
            done += count as u64;
        }
        if touched {
            let flushed =
                unsafe { tlb::invalidate_new(mmio, clock, self.root, tlb::Aperture::LocalVram) };
            res?;
            flushed.map_err(|_| "tlb")?;
        } else {
            res?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;

    struct FakeMmio {
        selector: u32,
        selector_writes: usize,
        vram: BTreeMap<u64, u32>,
        tlb_flushes: u32,
    }

    impl FakeMmio {
        fn new() -> Self {
            Self { selector: 0, selector_writes: 0, vram: BTreeMap::new(), tlb_flushes: 0 }
        }

        fn read64(&self, addr: u64) -> u64 {
            let lo = *self.vram.get(&addr).unwrap_or(&0);
            let hi = *self.vram.get(&(addr + 4)).unwrap_or(&0);
            u64::from(lo) | (u64::from(hi) << 32)
        }
    }

    impl Mmio for FakeMmio {
        fn read(&mut self, offset: u32) -> u32 {
            match offset {
                0x001700 => self.selector,
                0x700000..0x800000 => {
                    let addr = (u64::from(self.selector & 0x00ff_ffff) << 16)
                        + u64::from(offset - 0x700000);
                    *self.vram.get(&addr).unwrap_or(&0)
                }
                // TLB invalidate trigger/status registers read ready (0).
                0x100c80 | 0x100cb8 | 0x100cbc => 0,
                _ => 0,
            }
        }

        fn write(&mut self, offset: u32, value: u32) {
            match offset {
                0x001700 => {
                    self.selector = value;
                    self.selector_writes += 1;
                }
                0x700000..0x800000 => {
                    let addr = (u64::from(self.selector & 0x00ff_ffff) << 16)
                        + u64::from(offset - 0x700000);
                    self.vram.insert(addr, value);
                }
                0x100cbc => self.tlb_flushes += 1,
                _ => {}
            }
        }
    }

    struct FakeClock(u64);
    impl Clock for FakeClock {
        fn delay_us(&mut self, us: u32) { self.0 += u64::from(us); }
    }

    #[test]
    fn neighbouring_binds_of_one_object_share_a_mapping() {
        let mut t = PinTable::boxed();
        let obj = t.insert(44, 0, 0x1_0000_0000, 4096).unwrap();
        let piece = 16 * PAGE;
        for i in 0..2000u64 {
            t.record_bind(VA_USABLE_START + i * piece, piece, obj).unwrap();
        }
        assert_eq!(t.mapping_count(), 1);
        assert_eq!(t.get(obj).unwrap().bound_pages, 2000 * 16);
        t.record_unbind(VA_USABLE_START + 100 * piece, piece).unwrap();
        assert_eq!(t.mapping_count(), 2);
        assert_eq!(t.get(obj).unwrap().bound_pages, 1999 * 16);
        t.record_bind(VA_USABLE_START + 100 * piece, piece, obj).unwrap();
        assert_eq!(t.mapping_count(), 1);
        // Disjoint binds of many objects still fit up to MAX_MAPPINGS.
        let mut t = PinTable::boxed();
        let objs: alloc::vec::Vec<u64> = (0..MAX_PINS).map(|i| t.insert(44, 0, i as u64 * 0x100_0000, 16).unwrap()).collect();
        for i in 0..MAX_MAPPINGS as u64 {
            t.record_bind(VA_USABLE_START + i * 2 * PAGE, PAGE, objs[i as usize % MAX_PINS]).unwrap();
        }
        assert_eq!(t.mapping_count(), MAX_MAPPINGS);
        assert!(t.record_bind(VA_USABLE_START + MAX_MAPPINGS as u64 * 2 * PAGE, PAGE, objs[0]).is_err());
    }

    #[test]
    fn pin_table_tracks_subrange_binds_splits_and_refcounts() {
        let mut t = PinTable::new();
        let slab = t.insert(44, 0, 0x1_0000_0000, 4096).unwrap();
        let other = t.insert(44, 0, 0x1_0100_0000, 16).unwrap();

        // Bind two disjoint sub-ranges from the same 16 MiB slab.
        t.record_bind(VA_USABLE_START, 4 * PAGE, slab).unwrap();
        t.record_bind(VA_USABLE_START + 16 * PAGE, 8 * PAGE, slab).unwrap();
        assert_eq!(t.get(slab).unwrap().bound_pages, 12);
        assert_eq!(t.remove_if_unbound(slab), Err(UnpinError::Busy));

        // Overwrite the middle 2 pages of the first binding with `other`.
        t.record_bind(VA_USABLE_START + PAGE, 2 * PAGE, other).unwrap();
        assert_eq!(t.get(slab).unwrap().bound_pages, 10);
        assert_eq!(t.get(other).unwrap().bound_pages, 2);

        // Partial unbind covering the entire first region.
        t.record_unbind(VA_USABLE_START, 4 * PAGE).unwrap();
        assert_eq!(t.get(other).unwrap().bound_pages, 0);
        assert_eq!(t.get(slab).unwrap().bound_pages, 8);
        assert!(t.remove_if_unbound(other).is_ok());

        // Unbind remaining 8 pages of slab -> unpin succeeds.
        t.record_unbind(VA_USABLE_START + 16 * PAGE, 8 * PAGE).unwrap();
        assert_eq!(t.get(slab).unwrap().bound_pages, 0);
        assert!(t.remove_if_unbound(slab).is_ok());
    }

    #[test]
    fn dynamic_vas_maps_usable_replay_sparse_and_legacy_without_touching_reserved_pde() {
        let local_base = 0x1000_0000u64;
        let local = local_base..local_base + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local_base + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(0x2000_0000..0x2040_0000).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        let mut vas = DynamicVas::new(local.clone(), root, Some(PageTablePool::new(pool_vram, slot)));
        let mut mmio = FakeMmio::new();
        let mut clock = FakeClock(0);

        // Seed sentinel in PD1[8] (R535 reserved) and verify it is never overwritten.
        let r535_pd1 = local_base + gr_vm::PD1_INDEX as u64 * PAGE + 8 * 8;
        mmio.vram.insert(r535_pd1, 0xdead_beef);

        // 1. Legacy window maps into fixed local tables with zero pool consumption.
        let iova = 0x1_0000_0000..0x1_0001_0000;
        unsafe {
            vas.map_coherent(&mut mmio, &mut clock, LEGACY_BIND_START, 2, iova.start, iova.clone(), 0)
        }
        .unwrap();
        let legacy_pte_addr = local_base + (LEGACY_BIND_START / WINDOW) * PAGE + ((LEGACY_BIND_START % WINDOW) / PAGE) * 8;
        assert_eq!(
            mmio.read64(legacy_pte_addr),
            pte::program_leaf(Aperture::CoherentSystem, iova.clone(), iova.start, Access::ReadWrite, 0).unwrap()
        );

        // 2. Mesa VA_USABLE dynamically allocates PD0 + leaf table and honors PTE kind (e.g. kind 6).
        let mesa_va = VA_USABLE_START + 0x40_0000;
        unsafe {
            vas.map_coherent(&mut mmio, &mut clock, mesa_va, 2, iova.start, iova.clone(), 6)
        }
        .unwrap();
        let pd1_word = mmio.read64(local_base + gr_vm::PD1_INDEX as u64 * PAGE + 9 * 8);
        assert_ne!(pd1_word, 0);
        let pd0_phys = (pd1_word & !0xf) << 4;
        let pd0_small = mmio.read64(pd0_phys + 2 * 16 + 8);
        assert_ne!(pd0_small, 0);
        let leaf_phys = (pd0_small & !0xf) << 4;
        assert_eq!(
            mmio.read64(leaf_phys),
            pte::program_leaf(Aperture::CoherentSystem, iova.clone(), iova.start, Access::ReadWrite, 6).unwrap()
        );

        // A program's own memory differs only in that the L2 cache may keep it.
        unsafe { vas.map_cached(&mut mmio, &mut clock, mesa_va, 1, iova.start, iova.clone(), 6) }.unwrap();
        assert_eq!(mmio.read64(leaf_phys), pte::program_leaf(Aperture::CoherentSystem, iova.clone(), iova.start, Access::ReadWrite, 6).unwrap() ^ 1 << 3);
        unsafe { vas.map_coherent(&mut mmio, &mut clock, mesa_va, 1, iova.start, iova.clone(), 6) }.unwrap();

        // 3. Sparse on/off sets SPARSE_LEAF on unbacked pages without touching mapped ones.
        unsafe {
            vas.apply_sparse(&mut mmio, &mut clock, mesa_va, 4, true, |p| p < mesa_va + 2 * PAGE)
        }
        .unwrap();
        assert_eq!(mmio.read64(leaf_phys + 2 * 8), pte::SPARSE_LEAF);
        assert_eq!(mmio.read64(leaf_phys + 3 * 8), pte::SPARSE_LEAF);
        assert_ne!(mmio.read64(leaf_phys), pte::SPARSE_LEAF);

        // Unbinding page 0..2 with sparse active restores SPARSE_LEAF.
        unsafe {
            vas.unmap_range(&mut mmio, &mut clock, mesa_va, 2, |_| true)
        }
        .unwrap();
        assert_eq!(mmio.read64(leaf_phys), pte::SPARSE_LEAF);

        // 4. VA_REPLAY dynamically allocates PD1 in PD2[1].
        unsafe {
            vas.map_coherent(&mut mmio, &mut clock, VA_REPLAY_START, 1, iova.start, iova.clone(), 0)
        }
        .unwrap();
        let pd2_word = mmio.read64(local_base + gr_vm::PD2_INDEX as u64 * PAGE + 8);
        assert_ne!(pd2_word, 0);

        // R535 reserved PD1[8] untouched.
        assert_eq!(*mmio.vram.get(&r535_pd1).unwrap(), 0xdead_beef);
    }

    #[test]
    fn a_program_address_takes_only_that_memory_at_that_address() {
        let mut t = PinTable::new();
        let own = 0x4053_a9f5_6000u64;
        let memory = t.insert(44, own, 0x1_0000_0000, 16).unwrap();
        let video = t.insert_vram(44, 0x5000_0000, 16).unwrap();
        assert!(t.may_bind(memory, own, 0));
        assert!(t.may_bind(memory, own + 3 * PAGE, 3 * PAGE));
        assert!(!t.may_bind(memory, own + PAGE, 0));
        assert!(!t.may_bind(video, own, 0));
        assert!(!t.may_bind(99, own, 0));
        // Mesa's addresses take any object anywhere, as before.
        assert!(t.may_bind(memory, VA_USABLE_START, 5 * PAGE) && t.may_bind(video, VA_REPLAY_START, 0));
        assert!(t.record_bind(own, 16 * PAGE, memory).is_ok());
        assert!(t.record_sparse(own, PAGE, true).is_err());
        assert!(!valid_va_range(VA_OWN_END - PAGE, 2 * PAGE) && !valid_va_range(VA_OWN_START - PAGE, 2 * PAGE));
    }

    #[test]
    fn a_push_buffer_must_be_bound_from_end_to_end() {
        let mut t = PinTable::boxed();
        let at = VA_USABLE_START;
        let (a, b) = (t.insert(41, 0, 0x1000, 4).unwrap(), t.insert(41, 0, 0x9000, 4).unwrap());
        t.record_bind(at, 4 * PAGE, a).unwrap();
        t.record_bind(at + 4 * PAGE, 4 * PAGE, b).unwrap();
        assert!(t.covers(41, at + 3 * PAGE + 8, 2 * PAGE));
        assert!(t.covers(41, at, 8 * PAGE) && !t.covers(41, at, 8 * PAGE + 4));
        assert!(!t.covers(42, at, 64) && !t.covers(41, at - 4, 8) && !t.covers(41, u64::MAX, 8));
        t.record_unbind_for(41, at + PAGE, PAGE).unwrap();
        assert!(t.covers(41, at, PAGE) && !t.covers(41, at, PAGE + 4) && !t.covers(41, at + PAGE, 4));
    }

    #[test]
    fn program_addresses_are_forgotten_and_their_tables_used_again() {
        let local_base = 0x1000_0000u64;
        let local = local_base..local_base + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local_base + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool = PageTablePool::new(ProgramVram::new(0x2000_0000..0x2040_0000).unwrap(), ProgramSlot::new(1).unwrap());
        let mut vas = DynamicVas::new(local, root, Some(pool));
        let (mut mmio, mut clock) = (FakeMmio::new(), FakeClock(0));
        let iova = 0x1_0000_0000..0x1_0001_0000;
        let pd2 = |index: u64| local_base + gr_vm::PD2_INDEX as u64 * PAGE + index * 8;
        let down = |word: u64| (word & !0xf) << 4;
        let pd1_fixed = |va: u64| local_base + gr_vm::PD1_INDEX as u64 * PAGE + (va >> 29) * 8;
        let kept = (0..512).map(|i| mmio.read64(pd1_fixed(i << 29))).collect::<alloc::vec::Vec<_>>();
        let mut spare = None;
        // More programs, each elsewhere, than there are PD1 slots.
        for program in 0..40u64 {
            let va = VA_OWN_START + program * (3 << 38) + 0x13_a9f5_6000;
            let index = va >> 38;
            unsafe { vas.map_coherent(&mut mmio, &mut clock, va, 2, iova.start, iova.clone(), 0) }.unwrap();
            // Walk the tables as the GPU does.
            let pd1 = down(mmio.read64(pd2(index)));
            let pd0 = down(mmio.read64(pd1 + ((va >> 29) & 0x1ff) * 8));
            let leaf = down(mmio.read64(pd0 + ((va >> 21) & 0xff) * 16 + 8));
            assert_eq!(mmio.read64(leaf + ((va >> 12) & 0x1ff) * 8),
                pte::program_leaf(Aperture::CoherentSystem, iova.clone(), iova.start, Access::ReadWrite, 0).unwrap());
            // Mesa's ranges too, below the fixed PD1 and in the replay range.
            let usable = VA_USABLE_START + program * (1 << 30);
            for va in [usable, VA_REPLAY_START + (program << 21)] {
                unsafe { vas.map_coherent(&mut mmio, &mut clock, va, 1, iova.start, iova.clone(), 0) }.unwrap();
                unsafe { vas.unmap_range(&mut mmio, &mut clock, va, 1, |_| false) }.unwrap();
            }
            assert_ne!(mmio.read64(pd1_fixed(usable)), 0);
            unsafe { vas.unmap_range(&mut mmio, &mut clock, va, 2, |_| false) }.unwrap();
            unsafe { vas.forget_all(&mut mmio, &mut clock) }.unwrap();
            assert_eq!((mmio.read64(pd2(index)), mmio.read64(pd2(1))), (0, 0));
            assert!((0..512).all(|i| mmio.read64(pd1_fixed(i << 29)) == kept[i as usize]));
            assert_eq!(*spare.get_or_insert(vas.spare.len()), vas.spare.len());
        }
    }

    #[test]
    fn another_programs_memory_is_mapped_for_reading_only() {
        let local_base = 0x1000_0000u64;
        let local = local_base..local_base + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local_base + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool = PageTablePool::new(ProgramVram::new(0x2000_0000..0x2040_0000).unwrap(), ProgramSlot::new(1).unwrap());
        let mut vas = DynamicVas::new(local, root, Some(pool));
        let (mut mmio, mut clock) = (FakeMmio::new(), FakeClock(0));
        for (va, memory, vram, aperture) in [
            (VA_USABLE_START, 0x1_0000_0000..0x1_0000_2000u64, false, Aperture::CoherentSystem),
            (VA_USABLE_START + WINDOW, 0x3000_0000..0x3000_2000, true, Aperture::LocalVideo),
        ] {
            unsafe { vas.map_read_only(&mut mmio, &mut clock, va, 2, memory.start, memory.clone(), vram, 0) }.unwrap();
            let (at, _) = vas.lookup_leaf_entry(va + PAGE).unwrap();
            let word = mmio.read64(at);
            assert_eq!(word, pte::program_leaf(aperture, memory.clone(), memory.start + PAGE, Access::ReadOnly, 0).unwrap());
            assert_ne!(word, pte::program_leaf(aperture, memory.clone(), memory.start + PAGE, Access::ReadWrite, 0).unwrap());
            unsafe { vas.unmap_range(&mut mmio, &mut clock, va, 2, |_| false) }.unwrap();
            assert_eq!(mmio.read64(at), 0);
        }
    }

    #[test]
    fn a_frame_takes_only_free_addresses_and_a_program_cannot_unbind_it() {
        const FRAME: u64 = 8 * PAGE;
        let mut t = PinTable::boxed();
        let at = VA_USABLE_START + 0x10_0000;
        let mine = t.insert(41, 0x4000_0000_0000, 0x1000, 8).unwrap();
        t.record_bind(at, FRAME, mine).unwrap();
        t.record_sparse_for(41, at + 4 * FRAME, FRAME, true).unwrap();
        assert_eq!(t.free_for_frame(at + FRAME - PAGE, FRAME), Err("address_in_use"));
        assert_eq!(t.free_for_frame(at + 4 * FRAME, PAGE), Err("address_in_use"));
        assert_eq!(t.free_for_frame(VA_OWN_START, FRAME), Err("range"));
        assert_eq!(t.free_for_frame(VA_USABLE_END - PAGE, FRAME), Err("range"));
        assert_eq!(t.free_for_frame(at + FRAME + 1, FRAME), Err("range"));
        assert_eq!(t.free_for_frame(at + FRAME, FRAME), Ok(()));

        let frame = t.insert(u32::MAX, at + FRAME, 0x9_0000, 8).unwrap();
        t.record_bind(at + FRAME, FRAME, frame).unwrap();
        t.record_unbind_for(41, at, 2 * FRAME).unwrap();
        assert!(!t.is_mapped(at) && t.is_mapped(at + FRAME));
        assert_eq!(t.remove_if_unbound(frame), Err(UnpinError::Busy));
        t.record_unbind_for(u32::MAX, at + FRAME, FRAME).unwrap();
        assert!(t.remove_if_unbound(frame).is_ok());
    }

    #[test]
    fn pin_table_isolates_multiple_clients_on_teardown() {
        let mut t = PinTable::new();
        let a_obj = t.insert(10, 0, 0x1_0000_0000, 16).unwrap();
        let b_obj = t.insert_vram(20, 0x2_0000_0000, 32).unwrap();

        let va_a = VA_USABLE_START;
        let va_b = VA_USABLE_START + 0x20_0000;
        t.record_bind(va_a, 4 * PAGE, a_obj).unwrap();
        t.record_bind(va_b, 8 * PAGE, b_obj).unwrap();
        t.record_sparse_for(10, va_a + 4 * PAGE, 4 * PAGE, true).unwrap();
        t.record_sparse_for(20, va_b + 8 * PAGE, 4 * PAGE, true).unwrap();

        // Client 10 unbinding client 20's VA range does not touch client 20's mapping.
        t.record_unbind_for(10, va_b, 8 * PAGE).unwrap();
        assert_eq!(t.get(b_obj).unwrap().bound_pages, 8);

        // Popping client 10's extents leaves client 20's mappings, sparse ranges, and pins intact.
        assert_eq!(t.pop_caller_sparse(10), Some((va_a + 4 * PAGE, va_a + 8 * PAGE)));
        assert_eq!(t.pop_caller_sparse(10), None);
        assert_eq!(t.pop_caller_mapping(10), Some((va_a, va_a + 4 * PAGE)));
        assert_eq!(t.pop_caller_mapping(10), None);
        assert_eq!(t.get(a_obj).unwrap().bound_pages, 0);
        assert!(t.remove_if_unbound(a_obj).is_ok());

        // Client 20 is completely undisturbed.
        assert_eq!(t.caller_pin_count(20), 1);
        assert_eq!(t.get(b_obj).unwrap().bound_pages, 8);
        assert!(t.is_mapped(va_b));
        assert!(t.is_sparse(va_b + 8 * PAGE));
        assert!(!t.is_mapped(va_a));
        assert!(!t.is_sparse(va_a + 4 * PAGE));
    }

    #[test]
    fn dynamic_vas_batches_pramin_selector_switches_across_multi_megabyte_vram_mappings() {
        let local_base = 0x1000_0000u64;
        let local = local_base..local_base + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local_base + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(0x2000_0000..0x2040_0000).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool_vram, slot)));
        let mut mmio = FakeMmio::new();
        let mut clock = FakeClock(0);

        // Map 4 MiB (1024 × 4 KiB pages) spanning two 2 MiB leaf tables.
        let vram_backing = 0x3000_0000u64..0x3040_0000u64;
        let va = VA_USABLE_START + 0x20_0000; // starts mid-way through first 2 MiB window
        let pages = 1024u64;
        // Wait: 0x20_0000 is aligned to 2 MiB! Start at +0x10_0000 so it crosses 3 leaf tables!
        let va = va - 0x10_0000;
        unsafe {
            vas.map_vram(&mut mmio, &mut clock, va, pages, vram_backing.start, vram_backing.clone(), 6)
        }
        .unwrap();

        // Initial map allocates 1 chunk (zero_range: 2 selector writes), 1 PD0 (2), 3 leaf PDEs (6),
        // 3 batched PTE writes (6), and for the 64 KiB tables one page (2), 3 batches (6) and
        // 3 pointers (6) = 30 selector writes total for 1024 PTEs (vs >2048 unbatched!).
        assert!(
            mmio.selector_writes <= 34,
            "expected batched selector writes, got {}",
            mmio.selector_writes
        );

        // Verify first, middle (across window boundary), and last PTE landed with kind 6.
        for idx in [0u64, 255, 256, 767, 768, 1023] {
            let (pte_addr, _) = vas.lookup_leaf_entry(va + idx * PAGE).unwrap();
            let expected = pte::program_leaf(
                Aperture::LocalVideo,
                vram_backing.clone(),
                vram_backing.start + idx * PAGE,
                Access::ReadWrite,
                6,
            )
            .unwrap();
            assert_eq!(mmio.read64(pte_addr), expected, "mismatch at page {idx}");
        }

        // Unmapping all 1024 pages takes only 3 PRAMIN batches (6 selector writes).
        mmio.selector_writes = 0;
        unsafe { vas.unmap_range(&mut mmio, &mut clock, va, pages, |_| false) }.unwrap();
        // Three more clear the 64 KiB tables (this mapping is 1 MiB off a 2 MiB page).
        assert_eq!(mmio.selector_writes, 12);
        for idx in [0u64, 256, 1023] {
            let (pte_addr, _) = vas.lookup_leaf_entry(va + idx * PAGE).unwrap();
            assert_eq!(mmio.read64(pte_addr), 0);
        }
    }

    /// What the GPU's walker would find: page size, and the memory `va` leads to.
    fn walk(vas: &DynamicVas, mmio: &FakeMmio, va: u64) -> Option<(u64, u64)> {
        let leaf = &vas.leaves[vas.leaf_index(va)?];
        let address = |entry: u64| (entry & 0x1_ffff_ff00) << 4;
        let (low, high) = (mmio.read64(leaf.pd0_at), mmio.read64(leaf.pd0_at + 8));
        if low & 1 != 0 {
            return Some((WINDOW, address(low) + va % WINDOW));
        }
        if low != 0 {
            let table = (low & !0xf) << 4;
            let entry = mmio.read64(table + va % WINDOW / 65536 * 8);
            if entry & 1 != 0 {
                return Some((65536, address(entry) + va % 65536));
            }
        }
        let entry = mmio.read64(((high & !0xff) << 4) + va % WINDOW / PAGE * 8);
        (entry & 1 != 0).then(|| (PAGE, address(entry) + va % PAGE))
    }

    /// Fernbank on x17 v644: more windows in use than one page table each in 8 MiB.
    #[test]
    fn a_32_mib_pool_holds_tables_for_scattered_addresses() {
        let local = 0x1000_0000u64..0x1000_0000 + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local.start + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool = ProgramVram::new(0x2000_0000..0x2200_0000).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool, ProgramSlot::new(1).unwrap())));
        let (mut mmio, mut clock) = (FakeMmio::new(), FakeClock(0));
        let memory = 0x1_3100_0000u64..0x1_3200_0000;
        // One page in every window, from the top of Mesa's range down, as Mesa hands them out.
        let va = |n: u64| VA_USABLE_END - (n + 1) * WINDOW + 7 * PAGE;
        let windows = 3000;
        for n in 0..windows {
            let phys = memory.start + (n % 4096) * PAGE;
            unsafe { vas.map_coherent(&mut mmio, &mut clock, va(n), 1, phys, memory.clone(), 0) }.unwrap();
        }
        assert_eq!(vas.leaves.len(), windows as usize);
        for n in [0, 255, 256, 2047, 2999] {
            let entry = &vas.leaves[vas.leaf_index(va(n)).unwrap()];
            assert_eq!(entry.phys + 7 * 8, vas.lookup_leaf_entry(va(n)).unwrap().0);
            assert_eq!(walk(&vas, &mmio, va(n)).map(|(page, _)| page), Some(PAGE));
        }
        assert!(vas.lookup_leaf_entry(va(windows)).is_none());
        // All of them come back for the next program.
        unsafe { vas.forget_all(&mut mmio, &mut clock) }.unwrap();
        assert!(vas.lookup_leaf_entry(va(0)).is_none());
        assert!(vas.spare.len() > windows as usize);
    }

    #[test]
    fn video_memory_gets_the_largest_pages_that_fit_and_gives_them_up_again() {
        let local = 0x1000_0000u64..0x1000_0000 + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = local.start + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool = ProgramVram::new(0x2000_0000..0x2040_0000).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool, ProgramSlot::new(1).unwrap())));
        let (mut mmio, mut clock) = (FakeMmio::new(), FakeClock(0));
        let vram = 0x3000_0000u64..0x3100_0000;
        let va = VA_USABLE_START;
        let mut map = |vas: &mut DynamicVas, mmio: &mut FakeMmio, va: u64, pages: u64, phys: u64| {
            unsafe { vas.map_vram(mmio, &mut clock, va, pages, phys, vram.clone(), 6) }.unwrap();
        };
        // 2 MiB, then 1 MiB more: one 2 MiB page and sixteen of 64 KiB.
        map(&mut vas, &mut mmio, va, 768, vram.start);
        assert_eq!(walk(&vas, &mmio, va + 0x12_3000), Some((WINDOW, vram.start + 0x12_3000)));
        assert_eq!(walk(&vas, &mmio, va + 0x2f_f000), Some((65536, vram.start + 0x2f_f000)));
        assert_eq!(walk(&vas, &mmio, va + 0x30_0000), None);
        // One page taken out of the 2 MiB page: the rest stays, in small pages.
        let mut clock = FakeClock(0);
        unsafe { vas.unmap_range(&mut mmio, &mut clock, va + 0x1_0000, 1, |_| false) }.unwrap();
        assert_eq!(walk(&vas, &mmio, va + 0x1_0000), None);
        assert_eq!(walk(&vas, &mmio, va + 0x1_1000), Some((PAGE, vram.start + 0x1_1000)));
        assert_eq!(walk(&vas, &mmio, va + 0x1f_f000), Some((PAGE, vram.start + 0x1f_f000)));
        // One page out of a 64 KiB page: its neighbours keep theirs.
        unsafe { vas.unmap_range(&mut mmio, &mut clock, va + 0x20_1000, 1, |_| true) }.unwrap();
        assert_eq!(walk(&vas, &mmio, va + 0x20_1000), None);
        assert_eq!(walk(&vas, &mmio, va + 0x20_2000), Some((PAGE, vram.start + 0x20_2000)));
        assert_eq!(walk(&vas, &mmio, va + 0x21_2000), Some((65536, vram.start + 0x21_2000)));
        // Memory that sits elsewhere in its 64 KiB than the address does: small pages only.
        let mut map = |vas: &mut DynamicVas, mmio: &mut FakeMmio, va: u64, pages: u64, phys: u64| {
            unsafe { vas.map_vram(mmio, &mut clock, va, pages, phys, vram.clone(), 0) }.unwrap();
        };
        map(&mut vas, &mut mmio, va + 0x40_0000, 512, vram.start + 0x80_1000);
        assert_eq!(walk(&vas, &mmio, va + 0x40_0000), Some((PAGE, vram.start + 0x80_1000)));
        // Mapped again over all of it: a 2 MiB page after small ones and after a hole.
        map(&mut vas, &mut mmio, va, 512, vram.start + 0x40_0000);
        assert_eq!(walk(&vas, &mmio, va + 0x1_0000), Some((WINDOW, vram.start + 0x41_0000)));
        // Other memory over a part of a 2 MiB page.
        map(&mut vas, &mut mmio, va + 0x8_0000, 16, vram.start + 0x60_0000);
        assert_eq!(walk(&vas, &mmio, va + 0x8_f000), Some((65536, vram.start + 0x60_f000)));
        assert_eq!(walk(&vas, &mmio, va + 0x9_0000), Some((PAGE, vram.start + 0x49_0000)));
        // CPU memory over a large page wins.
        let mut clock = FakeClock(0);
        let host = 0x5000_0000u64..0x5010_0000;
        unsafe { vas.map_coherent(&mut mmio, &mut clock, va + 0x8_0000, 16, host.start, host.clone(), 0) }.unwrap();
        assert_eq!(walk(&vas, &mmio, va + 0x8_0000).map(|(size, _)| size), Some(PAGE));
        // Every table comes back and is given out empty.
        unsafe { vas.forget_all(&mut mmio, &mut clock) }.unwrap();
        assert!(vas.big_pages.is_empty());
        unsafe { vas.map_vram(&mut mmio, &mut clock, va, 16, vram.start, vram.clone(), 0) }.unwrap();
        assert_eq!(walk(&vas, &mmio, va), Some((65536, vram.start)));
        assert_eq!(walk(&vas, &mmio, va + 0x1_0000), None);
    }
}
