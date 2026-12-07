// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free rules and state machines for APIC, SMP topology / TLB shootdowns,
//! boot memory region planning / page-table walking, and the binary buddy frame allocator.
//!
//! Nothing here touches hardware MMIO, MSRs, ports, `invlpg`, or kernel locks: plain data
//! and atomics over `core` so host unit tests exercise the exact same logic.

/// Pure APIC/IOAPIC routing, CPUID clock decoding, timer calibration, and ICR encoding.
pub mod apic {
    pub const LAPIC_ID_OFFSET: isize = 0x020 / 4;
    pub const LAPIC_TPR_OFFSET: isize = 0x080 / 4;
    pub const LAPIC_SVR_OFFSET: isize = 0x0F0 / 4;
    pub const LAPIC_ICR_LOW_OFFSET: isize = 0x300 / 4;
    pub const LAPIC_ICR_HIGH_OFFSET: isize = 0x310 / 4;
    pub const LAPIC_LVT_TIMER_OFFSET: isize = 0x320 / 4;
    pub const LAPIC_TIMER_INIT_OFFSET: isize = 0x380 / 4;
    pub const LAPIC_TIMER_CUR_OFFSET: isize = 0x390 / 4;
    pub const LAPIC_TIMER_DIV_OFFSET: isize = 0x3E0 / 4;

    pub const LAPIC_DIVIDE_BY_16: u32 = 0x3;
    pub const LAPIC_TIMER_PERIODIC_VEC20: u32 = 0x20000 | 0x20;
    pub const LAPIC_TIMER_MASKED_ONESHOT_VEC20: u32 = 0x10000 | 0x20;
    pub const LAPIC_ICR_DELIVERY_PENDING: u32 = 1 << 12;

    pub const CALIB_MS: u64 = 10;
    /// The periodic timer's period, microseconds (one tick).
    pub const TICK_US: u32 = 1000;
    pub const FALLBACK_TICKS_PER_MS: u32 = 1_000_000;
    pub const MAX_VALID_TICKS_PER_MS: u32 = 10_000_000;
    pub const PIT_FREQ_HZ: u64 = 1_193_182;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ProcessorInfo {
        pub id: u32,
        pub local_apic_id: u8,
        pub is_bsp: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct IoApicInfo {
        pub id: u8,
        pub address: u32,
        pub global_system_interrupt_base: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SexPciRegion {
        pub segment: u16,
        pub bus_start: u8,
        pub bus_end: u8,
        pub phys_addr: usize,
    }

    /// Stored MADT Interrupt Source Override entry for IOAPIC polarity/trigger correction.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct IsoOverride {
        pub isa_source: u8,
        pub gsi: u32,
        pub active_low: bool,
        pub level_triggered: bool,
    }

    /// What CPUID says about this machine's clocks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CpuClocks {
        pub crystal_hz: Option<u64>,
        pub tsc_hz: Option<u64>,
        pub hypervisor: bool,
    }

    /// Resolved IOAPIC redirection table programming values for an IRQ.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct IoApicRoute {
        pub io_apic_id: u8,
        pub io_apic_address: u32,
        pub gsi: u32,
        pub low_index: u32,
        pub high_index: u32,
        pub low_val: u32,
        pub high_val: u32,
    }

    /// Resolve an IRQ to its IOAPIC redirection table entry indices and register values.
    ///
    /// An ISA IRQ (0-15) sits on the GSI a MADT source override names, else on its own number.
    /// Polarity (bit 13) and trigger mode (bit 15) are applied from `iso_map[gsi]`.
    pub fn plan_ioapic_route(
        irq: u8,
        vector: u8,
        dest_lapic_id: u8,
        io_apics: &[IoApicInfo],
        iso_map: &[Option<IsoOverride>; 256],
    ) -> Option<IoApicRoute> {
        let gsi = if irq < 16 {
            iso_map
                .iter()
                .flatten()
                .find(|o| o.isa_source == irq)
                .map_or(irq as u32, |o| o.gsi)
        } else {
            irq as u32
        };

        let io_apic = io_apics
            .iter()
            .find(|io| {
                gsi >= io.global_system_interrupt_base
                    && gsi < io.global_system_interrupt_base + 24
            })
            .or_else(|| io_apics.first())?;

        let relative_irq = gsi - io_apic.global_system_interrupt_base;
        let low_index = 0x10 + relative_irq * 2;
        let high_index = low_index + 1;

        let mut low_val = vector as u32;
        if (gsi as usize) < 256 {
            if let Some(iso) = iso_map[gsi as usize] {
                if iso.active_low {
                    low_val |= 1 << 13; // INT_POL = active-low
                }
                if iso.level_triggered {
                    low_val |= 1 << 15; // TRIGGER_MODE = level
                }
            }
        }

        Some(IoApicRoute {
            io_apic_id: io_apic.id,
            io_apic_address: io_apic.address,
            gsi,
            low_index,
            high_index,
            low_val,
            high_val: (dest_lapic_id as u32) << 24,
        })
    }

    /// True if CPUID leaf 0 vendor registers spell "GenuineIntel".
    pub fn is_genuine_intel(ebx: u32, edx: u32, ecx: u32) -> bool {
        (ebx, edx, ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e)
    }

    /// Decode Intel core crystal clock and TSC rate from CPUID leaves 0x01, 0x15, and 0x16.
    pub fn decode_intel_clocks(
        l1_eax: u32,
        hypervisor: bool,
        l15_eax: u32,
        l15_ebx: u32,
        l15_ecx: u32,
        l16_eax: Option<u32>,
    ) -> CpuClocks {
        let (den, num) = (l15_eax as u64, l15_ebx as u64);
        let base_hz = l16_eax.map_or(0, |eax| (eax & 0xFFFF) as u64 * 1_000_000);
        let model = ((l1_eax >> 4) & 0xF) | ((l1_eax >> 12) & 0xF0);
        let family = (l1_eax >> 8) & 0xF;
        let crystal_hz = if l15_ecx != 0 {
            Some(l15_ecx as u64)
        } else if den != 0 && num != 0 && base_hz != 0 {
            // Leaf 0x15 without the crystal: derive it from the base clock (Linux does too).
            Some(base_hz * den / num)
        } else if family == 6 && matches!(model, 0x4E | 0x5E | 0x8E | 0x9E) {
            // Skylake and Kaby Lake client parts report a ratio but no crystal: 24 MHz.
            Some(24_000_000)
        } else {
            None
        };
        let tsc_hz = match crystal_hz {
            Some(c) if den != 0 && num != 0 => Some(c * num / den),
            _ => (base_hz != 0).then_some(base_hz),
        };
        CpuClocks {
            crystal_hz,
            tsc_hz,
            hypervisor,
        }
    }

    /// LAPIC ticks/ms derived directly from the Intel core crystal clock (bare metal only).
    pub fn crystal_ticks_per_ms(clocks: CpuClocks) -> Option<u32> {
        clocks
            .crystal_hz
            .filter(|_| !clocks.hypervisor)
            .map(|hz| (hz / 16 / 1000) as u32)
    }

    /// Record an MADT Interrupt Source Override into `iso_map` if `gsi < 256`.
    pub fn record_iso_override(
        iso_map: &mut [Option<IsoOverride>; 256],
        isa_source: u8,
        gsi: u32,
        active_low: bool,
        level_triggered: bool,
    ) -> bool {
        if (gsi as usize) >= 256 {
            return false;
        }
        iso_map[gsi as usize] = Some(IsoOverride {
            isa_source,
            gsi,
            active_low,
            level_triggered,
        });
        true
    }

    /// Select and validate the LAPIC timer tick rate (ticks/ms) from crystal, PIT, or TSC.
    /// Returns `(measured_per_ms, source_name, validated_ticks_or_fallback)`.
    pub fn calibrate_timer_ticks(
        clocks: CpuClocks,
        mut measure_pit: impl FnMut(u64) -> Option<u32>,
        mut measure_tsc: impl FnMut(u64, u64) -> Option<u32>,
    ) -> (u32, &'static str, Result<u32, u32>) {
        let (per_ms, source) = if let Some(ticks) = crystal_ticks_per_ms(clocks) {
            (ticks, "crystal")
        } else if let Some(n) = measure_pit(CALIB_MS) {
            (n / CALIB_MS as u32, "pit")
        } else if let Some(tsc) = clocks.tsc_hz {
            (measure_tsc(tsc, CALIB_MS).map_or(0, |n| n / CALIB_MS as u32), "tsc")
        } else {
            (0, "none")
        };
        (per_ms, source, validate_timer_ticks(per_ms))
    }

    /// Validate calibrated LAPIC ticks/ms; returns `Err(FALLBACK_TICKS_PER_MS)` if out of bounds.
    pub fn validate_timer_ticks(per_ms: u32) -> Result<u32, u32> {
        if per_ms == 0 || per_ms > MAX_VALID_TICKS_PER_MS {
            Err(FALLBACK_TICKS_PER_MS)
        } else {
            Ok(per_ms)
        }
    }

    /// Convert a masked one-shot LAPIC countdown result into elapsed ticks.
    pub fn lapic_elapsed_counts(ok: bool, remaining: u32) -> Option<u32> {
        (ok && remaining < 0xFFFF_FFFE).then(|| 0xFFFF_FFFFu32.wrapping_sub(remaining).wrapping_add(1))
    }

    /// PIT channel 2 reload count for `ms` milliseconds, clamped to u16::MAX.
    pub fn pit_channel2_count(ms: u64) -> u16 {
        ((PIT_FREQ_HZ * ms) / 1000).min(65535) as u16
    }

    /// TSC ticks corresponding to `ms` milliseconds at `hz`.
    pub fn tsc_wait_ticks(hz: u64, ms: u64) -> u64 {
        hz / 1000 * ms
    }

    /// Microseconds until the next timer tick from the remaining count and calibrated ticks/ms.
    pub fn until_tick_us(left: u32, per_ms: u32) -> u32 {
        let per = per_ms.max(1) as u64;
        ((left as u64) * TICK_US as u64 / per).min(TICK_US as u64) as u32
    }

    /// ICR low register value: fixed delivery, level assert, all-excluding-self shorthand.
    pub fn icr_fixed_others(vector: u8) -> u32 {
        (0b11 << 18) | (1 << 14) | vector as u32
    }

    /// ICR low register value: NMI delivery, level assert, all-excluding-self shorthand.
    pub fn icr_nmi_others() -> u32 {
        (0b11 << 18) | (1 << 14) | (0b100 << 8)
    }

    /// ICR low register value: fixed delivery, level assert, physical destination in ICR high.
    pub fn icr_fixed_dest(vector: u8) -> u32 {
        (1 << 14) | vector as u32
    }

    /// ICR high register value for physical destination `lapic_id`.
    pub fn icr_dest_high(lapic_id: u32) -> u32 {
        lapic_id << 24
    }
}

/// Pure SMP core ranking, logical-to-physical home routing, and TLB shootdown state machine.
pub mod smp {
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

    pub const MAX_CORES: usize = 256;
    pub const WAKE_VECTOR: u8 = 0xF1;
    pub const PREEMPT_VECTOR: u8 = 0xF2;
    pub const TLB_VECTOR: u8 = 0xF0;
    /// A request for every translation, not one page: `page` holds this instead of an address.
    pub const TLB_EVERYTHING: u64 = u64::MAX;
    /// Past this many pages one request for everything is cheaper than one per page.
    pub const TLB_BATCH: usize = 8;

    /// Map a logical core to its physical core using `order` (0 and 1 are identity).
    pub fn resolve_program_core(logical: u32, order: &[AtomicU32; MAX_CORES]) -> u32 {
        match logical.checked_sub(2).and_then(|i| order.get(i as usize)) {
            Some(c) => match c.load(Ordering::Acquire) {
                0 => logical,
                c => c,
            },
            None => logical,
        }
    }

    /// Rank program cores (`2..online`) by descending `highest_perf(core)` stably, storing the
    /// result into `order`. Returns `(count, first_core, worst_perf, best_perf)` when `count > 0`.
    pub fn rank_program_cores<F: FnMut(u32) -> u8>(
        online: u32,
        mut highest_perf: F,
        order: &[AtomicU32; MAX_CORES],
    ) -> Option<(usize, u32, u8, u8)> {
        let mut buf = [0u32; MAX_CORES];
        let n = online.saturating_sub(2).min(MAX_CORES as u32) as usize;
        for (i, slot) in buf[..n].iter_mut().enumerate() {
            *slot = 2 + i as u32;
        }
        // Stable insertion sort by descending perf: equal cores keep their order,
        // so machines without ranking are unchanged, and no heap allocation is needed.
        for i in 1..n {
            let key = buf[i];
            let key_perf = highest_perf(key);
            let mut j = i;
            while j > 0 && highest_perf(buf[j - 1]) < key_perf {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = key;
        }
        for (i, &c) in buf[..n].iter().enumerate() {
            order[i].store(c, Ordering::Release);
        }
        if n > 0 {
            let best = highest_perf(buf[0]);
            let worst = highest_perf(buf[n - 1]);
            Some((n, buf[0], worst, best))
        } else {
            None
        }
    }

    /// Compute the logical home core for domain `pd` before preferred-core remapping.
    pub fn resolve_logical_home(
        pd: u64,
        is_record: bool,
        guest_core: u32,
        spare: u32,
        is_app_or_program: bool,
        moved_pds: &[u64],
    ) -> u32 {
        if is_record {
            return guest_core;
        }
        if spare == 0 {
            return 0;
        }
        if is_app_or_program {
            return 2 + pd as u32 % spare;
        }
        match moved_pds.iter().position(|m| *m == pd) {
            Some(index) => 2 + index as u32 % spare,
            None => 0,
        }
    }

    /// Look up the stored LAPIC ID for logical `core` (`table` stores `lapic_id + 1`).
    pub fn lapic_id_for_core(core: u32, table: &[AtomicU32; MAX_CORES]) -> Option<u32> {
        table.get(core as usize)?.load(Ordering::Acquire).checked_sub(1)
    }

    /// True when every initialized core is covered by TLB shootdowns.
    pub fn shootdown_covers_all(initialized_cores: u32, covered: u32) -> bool {
        initialized_cores == covered.max(1)
    }

    /// Hardware-free TLB shootdown coordinator state machine.
    pub struct TlbShootdownState {
        pub covered: AtomicU32,
        lock: AtomicBool,
        page: AtomicU64,
        generation: AtomicU64,
        owed: AtomicU32,
        served: [AtomicU64; MAX_CORES],
        sent: AtomicU64,
    }

    impl TlbShootdownState {
        pub const fn new() -> Self {
            Self {
                covered: AtomicU32::new(0),
                lock: AtomicBool::new(false),
                page: AtomicU64::new(0),
                generation: AtomicU64::new(0),
                owed: AtomicU32::new(0),
                served: [const { AtomicU64::new(0) }; MAX_CORES],
                sent: AtomicU64::new(0),
            }
        }

        /// Answer a shootdown request not yet answered on `local_id`.
        pub fn service(&self, local_id: usize, invalidate: impl FnOnce(u64)) {
            let generation = self.generation.load(Ordering::Acquire);
            if generation == 0 {
                return;
            }
            if self.served[local_id].load(Ordering::Relaxed) == generation {
                return;
            }
            self.served[local_id].store(generation, Ordering::Relaxed);
            invalidate(self.page.load(Ordering::Acquire));
            self.owed.fetch_sub(1, Ordering::AcqRel);
        }

        /// Flush a single virtual address or `TLB_EVERYTHING` across all covered cores.
        pub fn request(
            &self,
            va: u64,
            local_id: impl Fn() -> usize,
            invalidate: impl Fn(u64),
            send_ipi: impl FnOnce(),
            without_interrupts: impl FnOnce(&mut dyn FnMut()),
        ) {
            invalidate(va);
            let others = self.covered.load(Ordering::Acquire).saturating_sub(1);
            if others == 0 {
                return;
            }
            let mut send_ipi = Some(send_ipi);
            without_interrupts(&mut || {
                while self.lock.swap(true, Ordering::Acquire) {
                    self.service(local_id(), &invalidate);
                    core::hint::spin_loop();
                }
                let me = local_id();
                self.page.store(va, Ordering::Release);
                self.owed.store(others, Ordering::Release);
                let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
                self.served[me].store(generation, Ordering::Relaxed);
                if let Some(f) = send_ipi.take() {
                    f();
                }
                self.sent.fetch_add(1, Ordering::Relaxed);
                while self.owed.load(Ordering::Acquire) != 0 {
                    core::hint::spin_loop();
                }
                self.lock.store(false, Ordering::Release);
            });
        }

        /// Flush a batch of pages on every core, collapsing to `TLB_EVERYTHING` past `TLB_BATCH`.
        pub fn flush_pages(
            &self,
            count: usize,
            pages: impl Iterator<Item = u64>,
            local_id: impl Fn() -> usize + Copy,
            invalidate: impl Fn(u64) + Copy,
            send_ipi: impl Fn() + Copy,
            without_interrupts: impl Fn(&mut dyn FnMut()) + Copy,
        ) {
            if count > TLB_BATCH {
                self.request(TLB_EVERYTHING, local_id, invalidate, send_ipi, without_interrupts);
            } else {
                for va in pages {
                    self.request(va & !0xFFF, local_id, invalidate, send_ipi, without_interrupts);
                }
            }
        }

        /// Flush a batch of pages locally, collapsing to `TLB_EVERYTHING` past `TLB_BATCH`.
        pub fn flush_pages_local(
            count: usize,
            pages: impl Iterator<Item = u64>,
            mut invalidate: impl FnMut(u64),
        ) {
            if count > TLB_BATCH {
                invalidate(TLB_EVERYTHING);
            } else {
                for va in pages {
                    invalidate(va & !0xFFF);
                }
            }
        }

        pub fn sent(&self) -> u64 {
            self.sent.load(Ordering::Relaxed)
        }
    }
}

/// Pure boot memory region walking, metadata sizing, pstore splitting, and 4-level PTE walk.
pub mod mem_manager {
    pub const PAGE_SIZE: u64 = 4096;
    pub const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    pub const PTE_PRESENT: u64 = 1;
    pub const PTE_HUGE: u64 = 1 << 7;
    pub const PTE_USER_WRITE_BITS: u64 = 0b110;

    /// Log policy for boot-frame allocations (first 4 lines, then power-of-two summaries).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BootFrameLog {
        FirstFour,
        PowerOfTwoSummary,
        Quiet,
    }

    pub fn boot_frame_log_kind(n: u64) -> BootFrameLog {
        if n <= 4 {
            BootFrameLog::FirstFour
        } else if n & (n - 1) == 0 {
            BootFrameLog::PowerOfTwoSummary
        } else {
            BootFrameLog::Quiet
        }
    }

    /// Human-readable name for a Limine memory map entry type.
    pub fn memmap_kind_name(type_: u64) -> &'static str {
        match type_ {
            0 => "usable",
            1 => "reserved",
            2 => "acpi_reclaimable",
            3 => "acpi_nvs",
            4 => "bad_memory",
            5 => "bootloader_reclaimable",
            6 => "kernel_and_modules",
            7 => "framebuffer",
            _ => "unknown",
        }
    }

    /// Check whether `[target_start, target_end)` overlaps the first `consumed_frames` pages
    /// across usable `(base, length)` regions.
    pub fn consumed_prefix_overlaps(
        mut remaining: u64,
        usable_regions: impl Iterator<Item = (u64, u64)>,
        target_start: u64,
        target_end: u64,
    ) -> bool {
        for (base, length) in usable_regions {
            let consumed = remaining.min(length / PAGE_SIZE);
            if consumed != 0 {
                let end = base + consumed * PAGE_SIZE;
                if target_start < end && base < target_end {
                    return true;
                }
            }
            remaining -= consumed;
            if remaining == 0 {
                break;
            }
        }
        false
    }

    /// Cursor-based boot frame selection across usable `(base, length)` regions, skipping
    /// any physical address for which `is_reserved(phys)` returns true.
    pub fn next_boot_frame(
        next: &mut usize,
        usable_regions: impl Iterator<Item = (u64, u64)>,
        mut is_reserved: impl FnMut(u64) -> bool,
    ) -> Option<u64> {
        let mut frame_index = 0usize;
        for (base, length) in usable_regions {
            let frames_in_region = (length / PAGE_SIZE) as usize;
            while frame_index + frames_in_region > *next {
                let offset = (*next).saturating_sub(frame_index) as u64;
                let phys_addr = base + offset * PAGE_SIZE;
                *next += 1;
                if !is_reserved(phys_addr) {
                    return Some(phys_addr);
                }
            }
            frame_index += frames_in_region;
        }
        None
    }

    /// Compute `(total_pages, metadata_pages)` from the highest usable physical address.
    pub fn metadata_sizing(
        usable_regions: impl Iterator<Item = (u64, u64)>,
        meta_entry_bytes: u64,
    ) -> (u64, u64) {
        let mut max_usable_phys_addr = 0u64;
        for (base, length) in usable_regions {
            let end = base + length;
            if end > max_usable_phys_addr {
                max_usable_phys_addr = end;
            }
        }
        let total_pages = (max_usable_phys_addr + PAGE_SIZE - 1) / PAGE_SIZE;
        let metadata_bytes = total_pages * meta_entry_bytes;
        let metadata_pages = (metadata_bytes + PAGE_SIZE - 1) / PAGE_SIZE;
        (total_pages, metadata_pages)
    }

    /// Split a usable region `[base, base + length)` around an optional kept pstore interval.
    /// Returns up to 3 `(start, len, is_kept)` pieces.
    pub fn split_region_around_pstore(
        base: u64,
        length: u64,
        pstore: Option<(u64, u64)>,
    ) -> [(u64, u64, bool); 3] {
        let end = base + length;
        match pstore {
            Some((ps, pe)) if ps < end && base < pe => [
                (base, ps - base, false),
                (ps, pe - ps, true),
                (pe, end - pe, false),
            ],
            _ => [(base, length, false), (0, 0, false), (0, 0, false)],
        }
    }

    /// Run the bootstrap region planner across all usable `(base, length)` regions,
    /// splitting around `pstore`, emitting free buddy regions to `on_free`, and returning
    /// the carved metadata range.
    pub fn plan_bootstrap_regions(
        usable: impl Iterator<Item = (u64, u64)>,
        consumed_by_init: u64,
        metadata_bytes: u64,
        pstore: Option<(u64, u64)>,
        mut on_free: impl FnMut(crate::boot_frame_reservations::Range),
    ) -> Result<crate::boot_frame_reservations::Range, &'static str> {
        let mut plan =
            crate::boot_frame_reservations::BootstrapPlanner::new(consumed_by_init, metadata_bytes);
        for (entry_base, entry_len) in usable {
            for (base, length, kept) in split_region_around_pstore(entry_base, entry_len, pstore) {
                if length == 0 {
                    continue;
                }
                if kept {
                    plan.skip(length);
                    continue;
                }
                if let Some(free) = plan.region(base, length).map_err(|_| "BOOT_MEMORY_PLAN_INVALID")? {
                    on_free(free);
                }
            }
        }
        plan.metadata.ok_or("BOOT_ALLOCATOR_METADATA_UNAVAILABLE")
    }

    /// Walk a 4-level x86_64 page table rooted at `cr3_phys` for `va`, returning the effective
    /// PTE flags (intersecting user/write bits across all levels as the CPU does).
    pub fn walk_pte_flags(
        va: u64,
        cr3_phys: u64,
        read_entry: impl Fn(u64, usize) -> u64,
    ) -> Result<u64, &'static str> {
        let pml4_i = ((va >> 39) & 0x1ff) as usize;
        let pdpt_i = ((va >> 30) & 0x1ff) as usize;
        let pd_i = ((va >> 21) & 0x1ff) as usize;
        let pt_i = ((va >> 12) & 0x1ff) as usize;

        let pml4e = read_entry(cr3_phys, pml4_i);
        if (pml4e & PTE_PRESENT) == 0 {
            return Err("pml4e not present");
        }
        let pdpte = read_entry(pml4e & PTE_ADDR_MASK, pdpt_i);
        if (pdpte & PTE_PRESENT) == 0 {
            return Err("pdpte not present");
        }
        if (pdpte & PTE_HUGE) != 0 {
            return Ok(pdpte);
        }
        let pde = read_entry(pdpte & PTE_ADDR_MASK, pd_i);
        if (pde & PTE_PRESENT) == 0 {
            return Err("pde not present");
        }
        if (pde & PTE_HUGE) != 0 {
            return Ok(pde);
        }
        let pte = read_entry(pde & PTE_ADDR_MASK, pt_i);
        if (pte & PTE_PRESENT) == 0 {
            return Err("pte not present");
        }
        // User and write hold only where every level grants them, as the CPU sees it:
        // a closed span (`program_tenancy`) leaves its leaves set.
        Ok(pte & (pml4e & pdpte & pde | !PTE_USER_WRITE_BITS))
    }
}

/// Pure binary buddy frame allocator, diagnostic overlap ring, and log budget.
pub mod buddy {
    use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

    pub const MAX_ORDER: usize = 18; // Up to 1 GiB
    pub const PAGE_SIZE: u64 = 4096;
    const FREE: u8 = 1;
    /// List end. Physical page 0 is never handed out (real-mode IVT and BIOS data).
    const NIL: u64 = 0;

    /// Simple saturating atomic budget for diagnostic log throttling.
    pub struct LogBudget {
        remaining: AtomicU32,
    }

    impl LogBudget {
        pub const fn new(initial: u32) -> Self {
            Self {
                remaining: AtomicU32::new(initial),
            }
        }

        #[inline(always)]
        pub fn take(&self) -> bool {
            let v = self.remaining.load(Ordering::Relaxed);
            if v == 0 {
                return false;
            }
            self.remaining.store(v - 1, Ordering::Relaxed);
            true
        }
    }

    /// Fixed-size ring buffer tracking recent boot-frame physical addresses for overlap checks.
    pub struct DiagRing<const N: usize> {
        ring: [AtomicU64; N],
        idx: AtomicU64,
    }

    impl<const N: usize> DiagRing<N> {
        pub const fn new() -> Self {
            Self {
                ring: [const { AtomicU64::new(0) }; N],
                idx: AtomicU64::new(0),
            }
        }

        pub fn record(&self, phys: u64) {
            let idx = self.idx.fetch_add(1, Ordering::Relaxed) as usize % N;
            self.ring[idx].store(phys, Ordering::Relaxed);
        }

        pub fn contains(&self, phys: u64) -> bool {
            for entry in self.ring.iter() {
                if entry.load(Ordering::Relaxed) == phys {
                    return true;
                }
            }
            false
        }
    }

    /// One entry per physical page. Only the first page of a free block is marked free;
    /// every other page reads as in use, so zeroed metadata hands nothing out.
    #[repr(C)]
    pub struct PageMetadata {
        pub state: AtomicU8, // FREE: the head of a free block of `order`; anything else: not free
        pub order: AtomicU8,
        pub next: AtomicU64,
        pub prev: AtomicU64,
    }

    /// Per-order doubly-linked free list heads guarded by the caller's lock.
    pub struct BuddyLists {
        heads: [u64; MAX_ORDER + 1],
    }

    impl BuddyLists {
        pub const fn new() -> Self {
            Self {
                heads: [NIL; MAX_ORDER + 1],
            }
        }
    }

    /// Core binary buddy allocator state and operations, decoupled from interrupt/lock policy.
    pub struct BuddyCore {
        pub metadata_base: AtomicU64,
        pub total_pages: AtomicU64,
        free_pages: AtomicU64,
    }

    impl BuddyCore {
        pub const fn new() -> Self {
            Self {
                metadata_base: AtomicU64::new(0),
                total_pages: AtomicU64::new(0),
                free_pages: AtomicU64::new(0),
            }
        }

        pub unsafe fn init_metadata(&self, metadata_vaddr: u64, total_pages: u64) {
            self.metadata_base.store(metadata_vaddr, Ordering::Release);
            self.total_pages.store(total_pages, Ordering::Release);
            let ptr = metadata_vaddr as *mut u8;
            core::ptr::write_bytes(
                ptr,
                0,
                total_pages as usize * core::mem::size_of::<PageMetadata>(),
            );
        }

        pub fn is_initialized(&self) -> bool {
            self.metadata_base.load(Ordering::Acquire) != 0
        }

        pub fn total_pages(&self) -> u64 {
            self.total_pages.load(Ordering::Acquire)
        }

        pub fn free_frames(&self) -> u64 {
            self.free_pages.load(Ordering::Relaxed)
        }

        fn meta(&self, phys: u64) -> Option<&PageMetadata> {
            let base = self.metadata_base.load(Ordering::Acquire);
            let idx = phys / PAGE_SIZE;
            if base == 0 || idx >= self.total_pages.load(Ordering::Acquire) {
                return None;
            }
            Some(unsafe {
                &*((base + idx * core::mem::size_of::<PageMetadata>() as u64) as *const PageMetadata)
            })
        }

        fn push(&self, l: &mut BuddyLists, order: usize, phys: u64) {
            let m = self.meta(phys).expect("BUDDY_PUSH_NO_META");
            let head = l.heads[order];
            m.state.store(FREE, Ordering::Relaxed);
            m.order.store(order as u8, Ordering::Relaxed);
            m.prev.store(NIL, Ordering::Relaxed);
            m.next.store(head, Ordering::Relaxed);
            if head != NIL {
                self.meta(head)
                    .expect("BUDDY_HEAD")
                    .prev
                    .store(phys, Ordering::Relaxed);
            }
            l.heads[order] = phys;
            self.free_pages.fetch_add(1 << order, Ordering::Relaxed);
        }

        fn unlink(&self, l: &mut BuddyLists, order: usize, phys: u64) {
            let m = self.meta(phys).expect("BUDDY_UNLINK_NO_META");
            debug_assert!(
                m.state.load(Ordering::Relaxed) == FREE
                    && m.order.load(Ordering::Relaxed) as usize == order
            );
            let (prev, next) = (
                m.prev.load(Ordering::Relaxed),
                m.next.load(Ordering::Relaxed),
            );
            if prev == NIL {
                l.heads[order] = next;
            } else {
                self.meta(prev)
                    .expect("BUDDY_PREV")
                    .next
                    .store(next, Ordering::Relaxed);
            }
            if next != NIL {
                self.meta(next)
                    .expect("BUDDY_NEXT")
                    .prev
                    .store(prev, Ordering::Relaxed);
            }
            m.state.store(0, Ordering::Relaxed);
            self.free_pages.fetch_sub(1 << order, Ordering::Relaxed);
        }

        fn free_head(&self, phys: u64, order: usize) -> bool {
            self.meta(phys).is_some_and(|m| {
                m.state.load(Ordering::Relaxed) == FREE
                    && m.order.load(Ordering::Relaxed) as usize == order
            })
        }

        /// Adds usable memory `[start_phys, start_phys + size)` as the largest aligned blocks.
        pub fn add_memory_region(&self, l: &mut BuddyLists, start_phys: u64, size: u64) {
            let mut start = (start_phys + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            let end = (start_phys + size) & !(PAGE_SIZE - 1);
            if start == NIL {
                start = PAGE_SIZE;
            }
            while start < end {
                let mut order = MAX_ORDER;
                while order > 0
                    && (start % (PAGE_SIZE << order) != 0 || start + (PAGE_SIZE << order) > end)
                {
                    order -= 1;
                }
                if self.meta(start).is_none() {
                    break;
                }
                self.push(l, order, start);
                start += PAGE_SIZE << order;
            }
        }

        /// Allocate a block of `2^order` pages, splitting a larger block if necessary.
        pub fn alloc(&self, l: &mut BuddyLists, order: usize) -> Option<u64> {
            if order > MAX_ORDER {
                return None;
            }
            let mut o = order;
            while o <= MAX_ORDER && l.heads[o] == NIL {
                o += 1;
            }
            if o > MAX_ORDER {
                return None;
            }
            let phys = l.heads[o];
            self.unlink(l, o, phys);
            // Split down, keeping the lower half each time.
            while o > order {
                o -= 1;
                self.push(l, o, phys + (PAGE_SIZE << o));
            }
            let m = self.meta(phys).expect("BUDDY_ALLOC_META");
            m.order.store(order as u8, Ordering::Relaxed);
            Some(phys)
        }

        /// Carve one page out of whatever free block holds it so it is never handed out.
        pub fn carve(&self, l: &mut BuddyLists, phys: u64) {
            let phys = phys & !(PAGE_SIZE - 1);
            for order in 0..=MAX_ORDER {
                let head = phys & !((PAGE_SIZE << order) - 1);
                if !self.free_head(head, order) {
                    continue;
                }
                self.unlink(l, order, head);
                let (mut block, mut o) = (head, order);
                while o > 0 {
                    o -= 1;
                    let upper = block + (PAGE_SIZE << o);
                    if phys >= upper {
                        self.push(l, o, block);
                        block = upper;
                    } else {
                        self.push(l, o, upper);
                    }
                }
                return;
            }
        }

        /// Carve a range of page indices `[start_page, end_page)` out of free blocks.
        /// Returns `(clamped_end_page, newly_reserved_pages)`.
        pub fn carve_range(
            &self,
            l: &mut BuddyLists,
            start_page: u64,
            end_page: u64,
        ) -> (u64, u64) {
            let end = end_page.min(self.total_pages.load(Ordering::Acquire));
            let before = self.free_pages.load(Ordering::Relaxed);
            for idx in start_page..end {
                self.carve(l, idx * PAGE_SIZE);
            }
            let reserved = before - self.free_pages.load(Ordering::Relaxed);
            (end, reserved)
        }

        /// Return a block of `2^order` pages, coalescing with free buddies upward.
        pub fn free(&self, l: &mut BuddyLists, phys: u64, order: usize) {
            assert!(
                phys % (PAGE_SIZE << order) == 0 && phys != NIL && order <= MAX_ORDER,
                "BUDDY_FREE_SHAPE"
            );
            let m = self.meta(phys).expect("BUDDY_FREE_NO_META");
            assert!(m.state.load(Ordering::Relaxed) != FREE, "BUDDY_DOUBLE_FREE");
            let (mut block, mut o) = (phys, order);
            while o < MAX_ORDER {
                let buddy = block ^ (PAGE_SIZE << o);
                if !self.free_head(buddy, o) {
                    break;
                }
                self.unlink(l, o, buddy);
                block = block.min(buddy);
                o += 1;
            }
            self.push(l, o, block);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{apic, buddy, mem_manager, smp};
    use core::sync::atomic::{AtomicU32, Ordering};

    // ── APIC tests ──

    #[test]
    fn apic_plan_ioapic_route_applies_iso_and_selects_ioapic() {
        let io_apics = [
            apic::IoApicInfo {
                id: 0,
                address: 0xFEC0_0000,
                global_system_interrupt_base: 0,
            },
            apic::IoApicInfo {
                id: 1,
                address: 0xFEC0_1000,
                global_system_interrupt_base: 24,
            },
        ];
        let mut iso = [None; 256];
        iso[2] = Some(apic::IsoOverride {
            isa_source: 0,
            gsi: 2,
            active_low: true,
            level_triggered: true,
        });

        // ISA IRQ 0 -> remapped to GSI 2 with active-low + level-triggered on IOAPIC 0
        let r0 = apic::plan_ioapic_route(0, 0x20, 3, &io_apics, &iso).unwrap();
        assert_eq!(r0.io_apic_id, 0);
        assert_eq!(r0.gsi, 2);
        assert_eq!(r0.low_index, 0x14);
        assert_eq!(r0.high_index, 0x15);
        assert_eq!(r0.low_val, 0x20 | (1 << 13) | (1 << 15));
        assert_eq!(r0.high_val, 3 << 24);

        // Non-ISA IRQ 26 -> GSI 26 on IOAPIC 1 (relative_irq = 2)
        let r26 = apic::plan_ioapic_route(26, 0x45, 7, &io_apics, &iso).unwrap();
        assert_eq!(r26.io_apic_id, 1);
        assert_eq!(r26.io_apic_address, 0xFEC0_1000);
        assert_eq!(r26.gsi, 26);
        assert_eq!(r26.low_index, 0x14);
        assert_eq!(r26.low_val, 0x45);
        assert_eq!(r26.high_val, 7 << 24);
    }

    #[test]
    fn apic_decode_intel_clocks_covers_crystal_derived_and_skylake() {
        assert!(apic::is_genuine_intel(0x756e_6547, 0x4965_6e69, 0x6c65_746e));
        assert!(!apic::is_genuine_intel(0x6874_7541, 0x6974_6e65, 0x444d_4163));

        // Explicit crystal 38.4 MHz, ratio 130/2 -> TSC = 2.496 GHz
        let c1 = apic::decode_intel_clocks(0x0008_06D1, false, 2, 130, 38_400_000, None);
        assert_eq!(c1.crystal_hz, Some(38_400_000));
        assert_eq!(c1.tsc_hz, Some(2_496_000_000));
        assert_eq!(apic::crystal_ticks_per_ms(c1), Some(2400));

        // Hypervisor disables direct crystal timer shortcut
        let c1_hv = apic::CpuClocks {
            hypervisor: true,
            ..c1
        };
        assert_eq!(apic::crystal_ticks_per_ms(c1_hv), None);

        // Derived crystal from leaf 0x16 base MHz when leaf 0x15 ecx == 0
        let c2 = apic::decode_intel_clocks(0x000A_0671, false, 2, 200, 0, Some(2400));
        assert_eq!(c2.crystal_hz, Some(24_000_000));
        assert_eq!(c2.tsc_hz, Some(2_400_000_000));

        // Skylake client fallback (family 6, model 0x5E) -> 24 MHz
        let c3 = apic::decode_intel_clocks(0x0005_06E3, false, 2, 216, 0, None);
        assert_eq!(c3.crystal_hz, Some(24_000_000));
        assert_eq!(c3.tsc_hz, Some(2_592_000_000));
    }

    #[test]
    fn apic_timer_math_and_icr_encoding() {
        assert_eq!(apic::validate_timer_ticks(0), Err(1_000_000));
        assert_eq!(apic::validate_timer_ticks(10_000_001), Err(1_000_000));
        assert_eq!(apic::validate_timer_ticks(2400), Ok(2400));

        assert_eq!(apic::lapic_elapsed_counts(false, 100), None);
        assert_eq!(apic::lapic_elapsed_counts(true, 0xFFFF_FFFE), None);
        assert_eq!(apic::lapic_elapsed_counts(true, 0xFFFF_FF00), Some(0x100));

        assert_eq!(apic::pit_channel2_count(10), 11_931);
        assert_eq!(apic::pit_channel2_count(1000), 65_535);
        assert_eq!(apic::tsc_wait_ticks(2_400_000_000, 10), 24_000_000);
        assert_eq!(apic::until_tick_us(1200, 2400), 500);
        assert_eq!(apic::until_tick_us(9999, 2400), 1000);

        assert_eq!(apic::icr_fixed_others(0xF0), (0b11 << 18) | (1 << 14) | 0xF0);
        assert_eq!(apic::icr_nmi_others(), (0b11 << 18) | (1 << 14) | (0b100 << 8));
        assert_eq!(apic::icr_fixed_dest(0xF1), (1 << 14) | 0xF1);
        assert_eq!(apic::icr_dest_high(5), 5 << 24);
    }

    // ── SMP & TLB shootdown tests ──

    #[test]
    fn smp_rank_program_cores_prefers_highest_perf_stably() {
        let order = [const { AtomicU32::new(0) }; smp::MAX_CORES];
        // Cores 2..6 have perf [100, 150, 150, 80]
        let summary = smp::rank_program_cores(
            6,
            |c| match c {
                2 => 100,
                3 => 150,
                4 => 150,
                5 => 80,
                _ => 0,
            },
            &order,
        )
        .unwrap();
        assert_eq!(summary, (4, 3, 80, 150));
        // Logical 0 and 1 stay identity; logical 2..6 map to [3, 4, 2, 5]
        assert_eq!(smp::resolve_program_core(0, &order), 0);
        assert_eq!(smp::resolve_program_core(1, &order), 1);
        assert_eq!(smp::resolve_program_core(2, &order), 3);
        assert_eq!(smp::resolve_program_core(3, &order), 4);
        assert_eq!(smp::resolve_program_core(4, &order), 2);
        assert_eq!(smp::resolve_program_core(5, &order), 5);
    }

    #[test]
    fn smp_logical_home_and_lapic_table() {
        let moved = [13u64, 11, 8, 2];
        assert_eq!(smp::resolve_logical_home(99, true, 1, 4, false, &moved), 1);
        assert_eq!(smp::resolve_logical_home(13, false, 1, 0, false, &moved), 0);
        assert_eq!(smp::resolve_logical_home(13, false, 1, 4, false, &moved), 2);
        assert_eq!(smp::resolve_logical_home(11, false, 1, 4, false, &moved), 3);
        assert_eq!(smp::resolve_logical_home(42, false, 1, 4, true, &moved), 2 + 42 % 4);
        assert_eq!(smp::resolve_logical_home(77, false, 1, 4, false, &moved), 0);

        let lapic = [const { AtomicU32::new(0) }; smp::MAX_CORES];
        assert_eq!(smp::lapic_id_for_core(0, &lapic), None);
        lapic[0].store(1, Ordering::Release); // lapic_id 0 stored as 1
        lapic[2].store(5, Ordering::Release); // lapic_id 4 stored as 5
        assert_eq!(smp::lapic_id_for_core(0, &lapic), Some(0));
        assert_eq!(smp::lapic_id_for_core(2, &lapic), Some(4));
        assert!(smp::shootdown_covers_all(1, 0));
        assert!(smp::shootdown_covers_all(4, 4));
        assert!(!smp::shootdown_covers_all(4, 3));
    }

    #[test]
    fn smp_tlb_shootdown_single_core_and_multi_core_protocol() {
        let state = smp::TlbShootdownState::new();
        state.covered.store(1, Ordering::Release);

        // Single-core fast path: invalidates locally, sends 0 IPIs.
        let local_flushes = std::cell::RefCell::new(std::vec::Vec::new());
        let ipis = AtomicU32::new(0);
        state.request(
            0x4000,
            || 0,
            |va| local_flushes.borrow_mut().push(va),
            || {
                ipis.fetch_add(1, Ordering::Relaxed);
            },
            |f| f(),
        );
        assert_eq!(*local_flushes.borrow(), vec![0x4000]);
        assert_eq!(ipis.load(Ordering::Relaxed), 0);
        assert_eq!(state.sent(), 0);

        // Multi-core (3 cores): send_ipi simulates cores 1 and 2 servicing the IPI.
        state.covered.store(3, Ordering::Release);
        let remote_flushes = std::cell::RefCell::new(std::vec::Vec::new());
        state.request(
            0x8000,
            || 0,
            |va| remote_flushes.borrow_mut().push((0usize, va)),
            || {
                // Core 1 services twice (second call must be idempotent)
                state.service(1, |va| remote_flushes.borrow_mut().push((1, va)));
                state.service(1, |va| remote_flushes.borrow_mut().push((1, va)));
                // Core 2 services once
                state.service(2, |va| remote_flushes.borrow_mut().push((2, va)));
            },
            |f| f(),
        );
        assert_eq!(state.sent(), 1);
        assert_eq!(
            *remote_flushes.borrow(),
            vec![(0, 0x8000), (1, 0x8000), (2, 0x8000)]
        );
    }

    #[test]
    fn smp_tlb_flush_pages_local_collapses_past_batch() {
        let mut small = std::vec::Vec::new();
        smp::TlbShootdownState::flush_pages_local(2, [0x1005, 0x20FF].into_iter(), |va| {
            small.push(va);
        });
        assert_eq!(small, vec![0x1000, 0x2000]);

        let mut large = std::vec::Vec::new();
        smp::TlbShootdownState::flush_pages_local(
            smp::TLB_BATCH + 1,
            [0x1000, 0x2000].into_iter(),
            |va| large.push(va),
        );
        assert_eq!(large, vec![smp::TLB_EVERYTHING]);
    }

    // ── Memory manager tests ──

    #[test]
    fn mem_manager_consumed_prefix_and_next_boot_frame() {
        let regions = [(0x1000, 0x2000), (0x10000, 0x3000)];
        // First 3 frames are 0x1000, 0x2000, 0x10000
        assert!(mem_manager::consumed_prefix_overlaps(3, regions.into_iter(), 0x2000, 0x3000));
        assert!(mem_manager::consumed_prefix_overlaps(3, regions.into_iter(), 0x10000, 0x11000));
        assert!(!mem_manager::consumed_prefix_overlaps(3, regions.into_iter(), 0x11000, 0x12000));

        let mut next = 0usize;
        // Skip 0x2000 as reserved
        let f0 = mem_manager::next_boot_frame(&mut next, regions.into_iter(), |p| p == 0x2000);
        let f1 = mem_manager::next_boot_frame(&mut next, regions.into_iter(), |p| p == 0x2000);
        let f2 = mem_manager::next_boot_frame(&mut next, regions.into_iter(), |p| p == 0x2000);
        let f3 = mem_manager::next_boot_frame(&mut next, regions.into_iter(), |p| p == 0x2000);
        let f4 = mem_manager::next_boot_frame(&mut next, regions.into_iter(), |p| p == 0x2000);
        assert_eq!(f0, Some(0x1000));
        assert_eq!(f1, Some(0x10000));
        assert_eq!(f2, Some(0x11000));
        assert_eq!(f3, Some(0x12000));
        assert_eq!(f4, None);
    }

    #[test]
    fn mem_manager_metadata_sizing_pstore_split_and_helpers() {
        assert_eq!(mem_manager::memmap_kind_name(0), "usable");
        assert_eq!(mem_manager::memmap_kind_name(7), "framebuffer");
        assert_eq!(mem_manager::memmap_kind_name(99), "unknown");

        assert_eq!(mem_manager::boot_frame_log_kind(1), mem_manager::BootFrameLog::FirstFour);
        assert_eq!(mem_manager::boot_frame_log_kind(8), mem_manager::BootFrameLog::PowerOfTwoSummary);
        assert_eq!(mem_manager::boot_frame_log_kind(9), mem_manager::BootFrameLog::Quiet);

        let regions = [(0x1000, 0x3000), (0x100000, 0x100000)];
        let (total_pages, meta_pages) = mem_manager::metadata_sizing(regions.into_iter(), 24);
        assert_eq!(total_pages, 512);
        assert_eq!(meta_pages, (512 * 24 + 4095) / 4096);

        let pieces = mem_manager::split_region_around_pstore(0x10000, 0x10000, Some((0x14000, 0x16000)));
        assert_eq!(
            pieces,
            [
                (0x10000, 0x4000, false),
                (0x14000, 0x2000, true),
                (0x16000, 0xA000, false),
            ]
        );
    }

    #[test]
    fn mem_manager_walk_pte_flags_intersects_permissions_and_handles_huge_pages() {
        // Fake tables keyed by physical address
        let pml4_phys = 0x1000u64;
        let pdpt_phys = 0x2000u64;
        let pd_phys = 0x3000u64;
        let pt_phys = 0x4000u64;
        let va = 0x0000_0000_0020_1000u64; // pml4=0, pdpt=0, pd=1, pt=1

        // 4KiB leaf has USER|WRITABLE|PRESENT, but PD lacks USER -> effective clears USER
        let res = mem_manager::walk_pte_flags(va, pml4_phys, |table, idx| match (table, idx) {
            (0x1000, 0) => pdpt_phys | 0b111,
            (0x2000, 0) => pd_phys | 0b111,
            (0x3000, 1) => pt_phys | 0b011, // writable + present, NO user
            (0x4000, 1) => 0x5000 | 0b111,
            _ => 0,
        })
        .unwrap();
        assert_eq!(res, 0x5000 | 0b011);

        // 2MiB huge page at PD level
        let huge = mem_manager::walk_pte_flags(va, pml4_phys, |table, idx| match (table, idx) {
            (0x1000, 0) => pdpt_phys | 0b111,
            (0x2000, 0) => pd_phys | 0b111,
            (0x3000, 1) => 0x20_0000 | (1 << 7) | 0b111,
            _ => 0,
        })
        .unwrap();
        assert_eq!(huge, 0x20_0000 | (1 << 7) | 0b111);

        // Missing PML4 entry
        let err = mem_manager::walk_pte_flags(va, pml4_phys, |_, _| 0);
        assert_eq!(err, Err("pml4e not present"));
    }

    // ── Buddy allocator tests ──

    #[test]
    fn buddy_log_budget_and_diag_ring() {
        let budget = buddy::LogBudget::new(2);
        assert!(budget.take());
        assert!(budget.take());
        assert!(!budget.take());

        let ring = buddy::DiagRing::<4>::new();
        ring.record(0x1000);
        ring.record(0x2000);
        ring.record(0x3000);
        ring.record(0x4000);
        assert!(ring.contains(0x1000));
        ring.record(0x5000); // evicts 0x1000
        assert!(!ring.contains(0x1000));
        assert!(ring.contains(0x5000));
    }

    #[test]
    fn buddy_add_alloc_split_free_and_coalesce() {
        const PAGES: usize = 64;
        let mut backing = std::vec::Vec::<buddy::PageMetadata>::with_capacity(PAGES);
        let core = buddy::BuddyCore::new();
        let mut lists = buddy::BuddyLists::new();
        unsafe {
            core.init_metadata(backing.as_mut_ptr() as u64, PAGES as u64);
            // Add region starting at 0x0 (page 0 must be skipped) of 16 pages = [0x1000..0x10000)
            core.add_memory_region(&mut lists, 0, 16 * buddy::PAGE_SIZE);
        }
        assert_eq!(core.free_frames(), 15);

        // Allocate order 0 (1 page) and order 2 (4 pages)
        let p0 = core.alloc(&mut lists, 0).unwrap();
        assert_ne!(p0, 0);
        assert_eq!(core.free_frames(), 14);
        let p4 = core.alloc(&mut lists, 2).unwrap();
        assert_eq!(p4 % (4 * buddy::PAGE_SIZE), 0);
        assert_eq!(core.free_frames(), 10);

        // Free both and verify all 15 pages are back and coalesced (can allocate order 3 = 8 pages)
        core.free(&mut lists, p0, 0);
        core.free(&mut lists, p4, 2);
        assert_eq!(core.free_frames(), 15);
        let p8 = core.alloc(&mut lists, 3).unwrap();
        assert_eq!(p8, 8 * buddy::PAGE_SIZE);
        assert_eq!(core.free_frames(), 7);
    }

    #[test]
    fn buddy_carve_removes_single_page_from_larger_block_idempotently() {
        const PAGES: usize = 32;
        let mut backing = std::vec::Vec::<buddy::PageMetadata>::with_capacity(PAGES);
        let core = buddy::BuddyCore::new();
        let mut lists = buddy::BuddyLists::new();
        unsafe {
            core.init_metadata(backing.as_mut_ptr() as u64, PAGES as u64);
            // Single order-3 block [0x8000..0x10000) = 8 pages
            core.add_memory_region(&mut lists, 8 * buddy::PAGE_SIZE, 8 * buddy::PAGE_SIZE);
        }
        assert_eq!(core.free_frames(), 8);

        // Carve page 0xB000 out of the middle of the order-3 block
        core.carve(&mut lists, 0xB000);
        assert_eq!(core.free_frames(), 7);
        // Carving again is a no-op
        core.carve(&mut lists, 0xB000);
        assert_eq!(core.free_frames(), 7);

        // Drain all remaining 7 pages and ensure 0xB000 is never handed out
        let mut got = std::vec::Vec::new();
        while let Some(p) = core.alloc(&mut lists, 0) {
            got.push(p);
        }
        assert_eq!(got.len(), 7);
        assert!(!got.contains(&0xB000));
    }

    #[test]
    fn apic_plan_ioapic_route_fallback_and_empty() {
        let iso = [None; 256];
        assert!(apic::plan_ioapic_route(1, 0x21, 0, &[], &iso).is_none());

        let io_apics = [apic::IoApicInfo {
            id: 4,
            address: 0xFEC0_0000,
            global_system_interrupt_base: 0,
        }];
        // GSI 30 falls back to first IOAPIC when none covers [30, 54)
        let r = apic::plan_ioapic_route(30, 0x50, 2, &io_apics, &iso).unwrap();
        assert_eq!(r.io_apic_id, 4);
        assert_eq!(r.gsi, 30);
        assert_eq!(r.low_index, 0x10 + 30 * 2);
    }

    #[test]
    fn buddy_alloc_rejects_invalid_order_and_handles_exhaustion() {
        const PAGES: usize = 8;
        let mut backing = std::vec::Vec::<buddy::PageMetadata>::with_capacity(PAGES);
        let core = buddy::BuddyCore::new();
        let mut lists = buddy::BuddyLists::new();
        unsafe {
            core.init_metadata(backing.as_mut_ptr() as u64, PAGES as u64);
            core.add_memory_region(&mut lists, 4 * buddy::PAGE_SIZE, 2 * buddy::PAGE_SIZE);
        }
        assert_eq!(core.alloc(&mut lists, buddy::MAX_ORDER + 1), None);
        assert_eq!(core.alloc(&mut lists, 2), None); // only 2 pages available, order 2 needs 4
        assert_eq!(core.alloc(&mut lists, 1), Some(4 * buddy::PAGE_SIZE));
        assert_eq!(core.alloc(&mut lists, 0), None);
        assert_eq!(core.free_frames(), 0);
    }

    #[test]
    fn apic_calibrate_timer_ticks_and_record_iso_override() {
        let mut iso = [None; 256];
        assert!(apic::record_iso_override(&mut iso, 0, 2, true, false));
        assert!(!apic::record_iso_override(&mut iso, 0, 256, true, false));
        assert_eq!(iso[2].unwrap().gsi, 2);

        // Crystal path on bare metal
        let bare = apic::CpuClocks {
            crystal_hz: Some(38_400_000),
            tsc_hz: Some(2_496_000_000),
            hypervisor: false,
        };
        let (per, src, val) = apic::calibrate_timer_ticks(bare, |_| unreachable!(), |_, _| unreachable!());
        assert_eq!((per, src, val), (2400, "crystal", Ok(2400)));

        // PIT path when hypervisor=true
        let hv = apic::CpuClocks { hypervisor: true, ..bare };
        let (per, src, val) = apic::calibrate_timer_ticks(hv, |ms| Some(ms as u32 * 5000), |_, _| unreachable!());
        assert_eq!((per, src, val), (5000, "pit", Ok(5000)));

        // TSC fallback when PIT returns None
        let (per, src, val) = apic::calibrate_timer_ticks(hv, |_| None, |_, ms| Some(ms as u32 * 3000));
        assert_eq!((per, src, val), (3000, "tsc", Ok(3000)));

        // Fallback when none succeeds
        let none = apic::CpuClocks { crystal_hz: None, tsc_hz: None, hypervisor: true };
        let (per, src, val) = apic::calibrate_timer_ticks(none, |_| None, |_, _| None);
        assert_eq!((per, src, val), (0, "none", Err(apic::FALLBACK_TICKS_PER_MS)));
    }

    #[test]
    fn mem_manager_plan_bootstrap_regions_and_buddy_carve_range() {
        let usable = [(0x10_0000, 0x40_0000)]; // 4 MiB = 1024 pages
        let mut free_regions = std::vec::Vec::new();
        let meta = mem_manager::plan_bootstrap_regions(
            usable.into_iter(),
            16,                     // 16 frames consumed by init
            8 * 4096,               // 8 pages metadata
            Some((0x12_0000, 0x12_2000)), // 2 pages pstore
            |r| free_regions.push(r),
        )
        .unwrap();
        assert_eq!(meta.start, 0x11_0000);
        assert_eq!(meta.end, 0x11_8000);
        assert_eq!(free_regions.len(), 2);

        const PAGES: usize = 32;
        let mut backing = std::vec::Vec::<buddy::PageMetadata>::with_capacity(PAGES);
        let core = buddy::BuddyCore::new();
        let mut lists = buddy::BuddyLists::new();
        unsafe {
            core.init_metadata(backing.as_mut_ptr() as u64, PAGES as u64);
            core.add_memory_region(&mut lists, 4 * buddy::PAGE_SIZE, 8 * buddy::PAGE_SIZE);
        }
        let (clamped_end, reserved) = core.carve_range(&mut lists, 5, 100);
        assert_eq!(clamped_end, PAGES as u64);
        assert_eq!(reserved, 7); // pages 5..12 carved out of [4..12)
        assert_eq!(core.free_frames(), 1);
    }
}
