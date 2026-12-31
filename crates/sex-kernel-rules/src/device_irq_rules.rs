// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` state machine and register-encoding rules for device IRQ routing,
//! vector/bit allocation, notification binding, and I/O APIC line reservations.
//! Hardware MMIO, PCI config space, and IDT handlers live in `kernel/src/device_irq.rs`.
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering as O};

pub const FIRST_VECTOR: u8 = 0x50;
pub const VECTORS: usize = 64;
pub const MAX_VECTORS_PER_SERVICE: u32 = 64;
pub const MAX_LINES_TOTAL: usize = 8;

/// MSI address for fixed delivery to one local APIC.
pub const fn msi_address(apic: u32) -> u32 {
    0xFEE0_0000 | (apic & 0xff) << 12
}

/// CPU interrupt vector number for vector index `0..VECTORS`.
pub const fn vector_num(index: usize) -> u32 {
    FIRST_VECTOR as u32 + index as u32
}

/// `(low, high)` 32-bit words of a masked I/O APIC redirection table entry.
pub const fn ioapic_rte(vector: usize, apic: u32, level: bool, active_low: bool) -> (u32, u32) {
    let low = vector_num(vector) | (level as u32) << 15 | (active_low as u32) << 13 | 1 << 16;
    (low, (apic & 0xff) << 24)
}

/// Validates MSI-X table bounds in its BAR and returns `(page_pa, map_bytes, page_offset)`.
pub const fn msix_table_window(pa: u64, off: u64, size: u32, len: u64) -> Option<(u64, u64, u64)> {
    let bytes = size as u64 * 16;
    if off.saturating_add(bytes) > len {
        return None;
    }
    let base = pa + off;
    let page = base & !0xfff;
    let delta = base - page;
    Some((page, (delta + bytes + 0xfff) & !0xfff, delta))
}

/// A line BOOT reserved: owner, vector index, pending bit, target core; the bound input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub pd: u32,
    pub vector: usize,
    pub bit: u8,
    pub apic: u32,
    pub gsi: Option<u32>,
}

/// Fixed-capacity table of BOOT-reserved I/O APIC lines.
pub struct LineTable([Option<Line>; MAX_LINES_TOTAL]);

impl LineTable {
    pub const fn new() -> Self {
        Self([None; MAX_LINES_TOTAL])
    }

    pub fn reserve_with(&mut self, make: impl FnOnce() -> Option<Line>) -> Option<Line> {
        let free = self.0.iter_mut().find(|l| l.is_none())?;
        let line = make()?;
        *free = Some(line);
        Some(line)
    }

    pub fn gsi_taken(&self, gsi: u32) -> bool {
        self.0.iter().flatten().any(|l| l.gsi == Some(gsi))
    }

    pub fn get_mut(&mut self, pd: u32, i: usize) -> Option<&mut Line> {
        self.0.iter_mut().flatten().filter(|l| l.pd == pd).nth(i)
    }
}

/// Outcome of routing one fired device interrupt vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireOutcome {
    BoundDelivered,
    Pending { pd: u32, bit: u8, first: bool },
    Unrouted,
}

const Z64: AtomicU64 = AtomicU64::new(0);
const Z32: AtomicU32 = AtomicU32::new(0);

/// Lock-free IRQ vector allocator, routing table, pending bitmasks, and notification bindings.
pub struct IrqRouter<const DOMAINS: usize> {
    pending: [AtomicU64; DOMAINS],
    next_bit: [AtomicU32; DOMAINS],
    route: [AtomicU64; VECTORS],
    fired: [AtomicU64; VECTORS],
    next_vector: AtomicU32,
    bound: [AtomicU64; VECTORS],
    bound_gen: [AtomicU32; VECTORS],
    line_rte: [AtomicU64; VECTORS],
}

impl<const DOMAINS: usize> IrqRouter<DOMAINS> {
    pub const fn new() -> Self {
        Self {
            pending: [Z64; DOMAINS],
            next_bit: [Z32; DOMAINS],
            route: [Z64; VECTORS],
            fired: [Z64; VECTORS],
            next_vector: Z32,
            bound: [Z64; VECTORS],
            bound_gen: [Z32; VECTORS],
            line_rte: [Z64; VECTORS],
        }
    }

    /// Allocates `want` contiguous vectors and pending bits for domain `pd`.
    pub fn allocate(&self, pd: u32, want: u32) -> Option<(usize, u8)> {
        let p = pd as usize;
        let bit = self.next_bit.get(p)?.load(O::Relaxed);
        let vec = self.next_vector.load(O::Relaxed) as usize;
        if want == 0 || want > MAX_VECTORS_PER_SERVICE - bit || want as usize > VECTORS - vec {
            return None;
        }
        self.next_bit[p].store(bit + want, O::Relaxed);
        self.next_vector
            .store((vec + want as usize) as u32, O::Relaxed);
        for i in 0..want as usize {
            let entry = 1 << 40 | ((bit + i as u32) as u64) << 32 | pd as u64;
            self.route[vec + i].store(entry, O::Release);
        }
        Some((vec, bit as u8))
    }

    pub fn set_bound(&self, index: usize, target: Option<(usize, u32, u32, u8)>) {
        if let Some((entry, obj, gen, bit)) = target {
            self.bound_gen[index].store(gen, O::Release);
            let packed = 1 << 63 | ((bit & 63) as u64) << 48 | (entry as u64) << 32 | obj as u64;
            self.bound[index].store(packed, O::Release);
        } else {
            self.bound[index].store(0, O::Release);
        }
    }

    pub fn set_line_rte(&self, index: usize, addr: u32, entry: u32, level: bool) {
        let rte = 1 << 63 | (level as u64) << 62 | (entry as u64) << 32 | addr as u64;
        self.line_rte[index].store(rte, O::Release);
    }

    /// Returns `(ioapic_addr, low_reg, is_level)` if `index` is bound to an I/O APIC line.
    pub fn line_rte(&self, index: usize) -> Option<(u32, u32, bool)> {
        let r = self.line_rte[index].load(O::Acquire);
        (r >> 63 != 0).then_some((r as u32, 0x10 + 2 * (r >> 32 & 0xff) as u32, r >> 62 == 3))
    }

    /// The domain a routed vector belongs to, bound or not.
    pub fn route_pd(&self, index: usize) -> Option<u32> {
        let r = self.route[index].load(O::Acquire);
        (r >> 40 & 1 != 0).then_some(r as u32)
    }

    pub fn take_pending(&self, pd: u32) -> u64 {
        self.pending[pd as usize].swap(0, O::AcqRel)
    }

    pub fn clear_pending(&self, pd: u32) {
        if let Some(a) = self.pending.get(pd as usize) {
            a.store(0, O::Release);
        }
    }

    pub fn pending(&self, pd: u32) -> bool {
        self.pending
            .get(pd as usize)
            .is_some_and(|a| a.load(O::Acquire) != 0)
    }

    pub fn fired(&self, index: usize) -> u64 {
        self.fired[index].load(O::Relaxed)
    }

    /// Routes one interrupt on `index`: tries a bound notification first (auto-unbinding
    /// if gone), otherwise sets the owning domain's pending bit.
    pub fn dispatch(
        &self,
        i: usize,
        signal: impl FnOnce(usize, u32, u32, u64) -> bool,
    ) -> FireOutcome {
        let route = self.route[i].load(O::Acquire);
        let b = self.bound[i].load(O::Acquire);
        if b >> 63 != 0 {
            self.fired[i].fetch_add(1, O::Relaxed);
            let g = self.bound_gen[i].load(O::Acquire);
            if signal(
                (b >> 32) as u16 as usize,
                b as u32,
                g,
                1u64 << (b >> 48 & 63),
            ) {
                return FireOutcome::BoundDelivered;
            }
            let _ = self.bound[i].compare_exchange(b, 0, O::AcqRel, O::Relaxed);
        }
        if route >> 40 & 1 != 0 {
            let (pd, bit) = (route as u32, (route >> 32) as u8 & 63);
            self.pending[pd as usize].fetch_or(1u64 << bit, O::AcqRel);
            let first = self.fired[i].fetch_add(1, O::Relaxed) == 0;
            return FireOutcome::Pending { pd, bit, first };
        }
        FireOutcome::Unrouted
    }
}

#[cfg(test)]
#[path = "../tests/unit/device_irq_rules.rs"]
mod tests;
