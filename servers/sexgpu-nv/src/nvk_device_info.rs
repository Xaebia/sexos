//! Read-only NVK device-info v2 facts from a single PD53 bring-up.
//!
//! Selectors 0-12 follow ports/mesa-nvk/device_info_v2.h; 13-16 are the GPU
//! address ranges named in crates/sex-pdx/NVK_V3.md. Every hardware value
//! comes from this boot's firmware or registers: GSP static info (enabled
//! GPC/TPC masks, VRAM), the RM class list, GR engine 0 static info and the
//! PCI config mirror in BAR0. 17-20 say how the card divides its ZCULL memory; a program
//! that gets no answer to them draws without it. A fact the service does not offer (GART
//! aperture, CPU view of VRAM) is answered as a tagged zero, never as a guess.

use core::sync::atomic::{AtomicU64, Ordering};
use sex_gpu_nv::rm::ZcullInfo;

pub(super) const OP: u64 = 0x4e56_4402;
const VERSION: u64 = 2;
const TAG: u64 = 0xd200;
const MAX_SELECTOR: u64 = 20;
const FIELDS: usize = MAX_SELECTOR as usize + 1;
const VALUE_MASK: u64 = (1 << 48) - 1;
const WRITING: u64 = u64::MAX;
const PAGE_SIZE: u64 = 4096;

// Mesa nvkmd engine bits (nvkmd.h): copy, 2D, 3D, M2MF, compute, bind.
const ENGINES_HARDWARE: u64 = 1 | 2 | 4 | 8 | 16;
const ENGINE_BIND: u64 = 32;
const SYNC_TIMELINE: u64 = 1;
const PCI_DISCRETE: u64 = 1;
/// GPU address ranges in bytes (NVK_V3.md): usable, then capture/replay.
pub(super) const VA_USABLE: (u64, u64) = (0x1_2000_0000, 1 << 38);
pub(super) const VA_REPLAY: (u64, u64) = (1 << 38, 1 << 39);
/// The service binds GPU memory in 4 KiB small pages (GP100 PTEs).
const BIND_ALIGNMENT: u64 = PAGE_SIZE;
/// The queue classes proven together on one GA104 channel (x17 v362):
/// copy, 2D, 3D, inline-to-memory (Mesa's m2mf slot) and compute.
pub(super) const CLASSES: [u32; 5] = [0xc7b5, 0x902d, 0xc797, 0xa140, 0xc7c0];

#[derive(Clone, Copy)]
pub(super) struct Epochs {
    pub service: u64,
    pub device: u64,
}

/// Facts read from GSP-RM and the PCI config mirror during bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hardware {
    /// Segment 0 only: the kernel enumerates PCI segment 0 (pci_power.rs).
    pub bus: u8,
    pub devfn: u8,
    /// Low byte of config dword 0x08 read through BAR0's config mirror.
    pub revision: u8,
    /// Every class in CLASSES appears in the RM class list.
    pub classes_present: bool,
    /// Mesa's SM number from NV2080_CTRL_GR_INFO_SM_VERSION.
    pub sm: u8,
    /// Enabled counts from GSP static info masks.
    pub gpcs: u32,
    pub tpcs: u32,
    pub sm_per_tpc: u32,
    pub max_warps_per_sm: u32,
    /// All zero: not known, so programs draw without ZCULL.
    pub zcull: ZcullInfo,
}

pub(super) struct Snapshot {
    epochs: Epochs,
    values: [u64; FIELDS],
}

impl Snapshot {
    pub(super) fn from_ga104(
        epochs: Epochs,
        vendor: u16,
        product: u16,
        chipset: u16,
        boot_bytes: u64,
        rm_bytes: u64,
        hardware: Option<Hardware>,
    ) -> Option<Self> {
        if !(1..=VALUE_MASK).contains(&epochs.service)
            || epochs.device == 0
            || vendor != 0x10de
            || !(1..u16::MAX).contains(&product)
            || chipset != 0x174
        {
            return None;
        }

        let mut values = [0; FIELDS];
        values[1] = u64::from(vendor) | (u64::from(product) << 16) | (u64::from(chipset) << 32);
        // The field is total physical VRAM, distinct from RM's usable regions.
        if boot_bytes == rm_bytes && boot_bytes % PAGE_SIZE == 0 && boot_bytes / PAGE_SIZE <= VALUE_MASK {
            values[7] = boot_bytes / PAGE_SIZE;
        }
        if let Some(h) = hardware.filter(Hardware::complete) {
            values[2] = u64::from(h.bus) << 16
                | u64::from(h.devfn >> 3) << 24
                | u64::from(h.devfn & 7) << 29
                | u64::from(h.revision) << 32
                | PCI_DISCRETE << 40;
            values[3] = ENGINES_HARDWARE;
            values[4] = u64::from(CLASSES[0]) | u64::from(CLASSES[1]) << 16 | u64::from(CLASSES[2]) << 32;
            values[5] = u64::from(CLASSES[3]) | u64::from(CLASSES[4]) << 16;
            values[6] = u64::from(h.sm)
                | u64::from(h.gpcs) << 8
                | u64::from(h.tpcs) << 16
                | u64::from(h.sm_per_tpc) << 32
                | u64::from(h.max_warps_per_sm) << 40;
            values[10] = (VA_USABLE.1 - VA_USABLE.0) / PAGE_SIZE;
            values[11] = BIND_ALIGNMENT;
            values[12] = SYNC_TIMELINE;
            values[13] = VA_USABLE.0 / PAGE_SIZE;
            values[14] = VA_USABLE.1 / PAGE_SIZE;
            values[15] = VA_REPLAY.0 / PAGE_SIZE;
            values[16] = VA_REPLAY.1 / PAGE_SIZE;
            if let Some(words) = zcull_words(h.zcull) {
                values[17..=20].copy_from_slice(&words);
            }
        }
        Some(Self { epochs, values })
    }
}

/// Selectors 17-20, or nothing if a value does not fit its bits or would make Mesa divide by
/// zero or overrun its 16 subregions.
fn zcull_words(z: ZcullInfo) -> Option<[u64; 4]> {
    let pack = |parts: [u32; 3], bits: u32| -> Option<u64> {
        parts.iter().rev().try_fold(0u64, |word, &part| {
            (u64::from(part) >> bits == 0).then(|| word << bits | u64::from(part))
        })
    };
    let nonzero = [z.width_align, z.height_align, z.pixel_squares_by_aliquots, z.aliquot_total,
        z.region_byte_multiplier, z.subregion_width_align, z.subregion_height_align];
    if nonzero.contains(&0) || !(1..=16).contains(&z.subregion_count) {
        return None;
    }
    Some([
        pack([z.width_align, z.height_align, z.subregion_count], 16)?,
        pack([z.pixel_squares_by_aliquots, z.aliquot_total, 0], 24)?,
        // The headers may be empty; the multiplier keeps the word from being zero.
        pack([z.region_byte_multiplier, z.region_header_size, z.subregion_header_size], 16)?,
        pack([z.subregion_width_align, z.subregion_height_align, 0], 16)?,
    ])
}

impl Hardware {
    /// Mesa's decoder bounds: an 8-bit GPC count, 16-bit TPC count at least
    /// the GPC count, 8-bit SM-per-TPC and warp counts, all non-zero.
    fn complete(&self) -> bool {
        self.classes_present
            && self.sm != 0
            && (1..=0xff).contains(&self.gpcs)
            && (self.gpcs..=0xffff).contains(&self.tpcs)
            && (1..=0xff).contains(&self.sm_per_tpc)
            && (1..=0xff).contains(&self.max_warps_per_sm)
    }
}

/// Selectors the service answers as a tagged zero once hardware facts exist:
/// 8 GART aperture (host memory arrives by MemPin instead) and 9 CPU view of
/// VRAM (not offered to programs).
const ZERO_FACTS: [usize; 2] = [8, 9];

pub(super) struct Store {
    service_epoch: AtomicU64,
    device_epoch: AtomicU64,
    values: [AtomicU64; FIELDS],
}

impl Store {
    pub(super) const fn new() -> Self {
        Self {
            service_epoch: AtomicU64::new(0),
            device_epoch: AtomicU64::new(0),
            values: [const { AtomicU64::new(0) }; FIELDS],
        }
    }

    /// Publish at most once. Readers acquire the epoch before loading facts.
    pub(super) fn publish(&self, snapshot: Snapshot) {
        if self
            .service_epoch
            .compare_exchange(0, WRITING, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        self.device_epoch
            .store(snapshot.epochs.device, Ordering::Relaxed);
        for (slot, value) in self.values.iter().zip(snapshot.values) {
            slot.store(value, Ordering::Relaxed);
        }
        self.service_epoch
            .store(snapshot.epochs.service, Ordering::Release);
    }

    /// Advertise `ENGINE_BIND` (bit 5) once the NVK v3 service is live and
    /// accepting program contexts (Mesa's `sexos_nvk_pdx.c` requires
    /// `ENGINES_QUEUE | ENGINE_BIND`). No-op if hardware facts were not published.
    #[cfg_attr(not(any(feature = "nvk-v3-fixture", feature = "nvk-program-service")), allow(dead_code))]
    pub(super) fn enable_bind_engine(&self) {
        let cur = self.values[3].load(Ordering::Acquire);
        if cur != 0 {
            self.values[3].store(cur | ENGINE_BIND, Ordering::Release);
        }
    }

    /// Zero is unavailable. The caller identity must come from the PDX envelope.
    pub(super) fn reply(
        &self,
        sender: (u32, u32),
        request: (u64, u64, u64),
        live_epochs: impl FnOnce() -> Option<Epochs>,
    ) -> u64 {
        let (version, selector, expected_epoch) = request;
        if sender.0 == 0 || sender.1 == 0 || version != VERSION || selector > MAX_SELECTOR {
            return 0;
        }

        let epoch = self.service_epoch.load(Ordering::Acquire);
        if !(1..=VALUE_MASK).contains(&epoch)
            || (expected_epoch != epoch && (selector, expected_epoch) != (0, 0))
        {
            return 0;
        }
        let Some(live) = live_epochs() else { return 0 };
        if live.service != epoch || live.device != self.device_epoch.load(Ordering::Relaxed) {
            return 0;
        }

        let value = match selector {
            0 => epoch,
            _ => self.values[selector as usize].load(Ordering::Relaxed),
        };
        // A zero fact is offered only once the hardware facts were read.
        let zero_fact = ZERO_FACTS.contains(&(selector as usize))
            && self.values[3].load(Ordering::Relaxed) != 0;
        if value == 0 && !zero_fact {
            0
        } else {
            ((TAG | selector) << 48) | value
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPOCHS: Epochs = Epochs {
        service: 3,
        device: 5,
    };
    const VRAM_BYTES: u64 = 8 << 30;

    fn snapshot(rm_bytes: u64) -> Snapshot {
        Snapshot::from_ga104(EPOCHS, 0x10de, 0x24dd, 0x174, VRAM_BYTES, rm_bytes, None).unwrap()
    }

    // x17 values: 01:00.0, GSP gpcs=6 tpcs=20 (v319+ logs), SM 8.6.
    const X17: Hardware = Hardware {
        bus: 1, devfn: 0, revision: 0xa1, classes_present: true, sm: 86,
        gpcs: 6, tpcs: 20, sm_per_tpc: 2, max_warps_per_sm: 48,
        zcull: ZcullInfo::from_words([0; ZcullInfo::WORDS]),
    };

    #[test]
    fn hardware_facts_pack_exactly_as_the_mesa_decoder_reads_them() {
        let store = Store::new();
        store.publish(
            Snapshot::from_ga104(EPOCHS, 0x10de, 0x24dd, 0x174, VRAM_BYTES, VRAM_BYTES, Some(X17)).unwrap(),
        );
        let read = |selector| store.reply((2, 8), (2, selector, 3), || Some(EPOCHS));
        assert_eq!(read(2), 0xd202_01a1_0001_0000);
        assert_eq!(read(3), 0xd203_0000_0000_001f);
        assert_eq!(read(4), 0xd204_c797_902d_c7b5);
        assert_eq!(read(5), 0xd205_0000_c7c0_a140);
        assert_eq!(read(6), 0xd206_3002_0014_0656);
        assert_eq!(read(7), 0xd207_0000_0020_0000);
        assert_eq!(read(8), 0xd208_0000_0000_0000);
        assert_eq!(read(9), 0xd209_0000_0000_0000);
        assert_eq!(read(10), 0xd20a_0000_03ee_0000);
        assert_eq!(read(11), 0xd20b_0000_0000_1000);
        assert_eq!(read(12), 0xd20c_0000_0000_0001);
        assert_eq!(read(13), 0xd20d_0000_0012_0000);
        assert_eq!(read(14), 0xd20e_0000_0400_0000);
        assert_eq!(read(15), 0xd20f_0000_0400_0000);
        assert_eq!(read(16), 0xd210_0000_0800_0000);
        assert_eq!(store.reply((2, 8), (2, 21, 3), || Some(EPOCHS)), 0);
        store.enable_bind_engine();
        assert_eq!(read(3), 0xd203_0000_0000_003f);
    }

    #[test]
    fn zcull_facts_pack_into_four_words_or_none() {
        let z = ZcullInfo {
            width_align: 0x140, height_align: 0x20, pixel_squares_by_aliquots: 0x1400, aliquot_total: 0x3000,
            region_byte_multiplier: 0x40, region_header_size: 0x60, subregion_header_size: 0xc0,
            subregion_count: 0x10, subregion_width_align: 0x140, subregion_height_align: 0x40,
        };
        let read = |zcull, selector| {
            let store = Store::new();
            store.publish(Snapshot::from_ga104(EPOCHS, 0x10de, 0x24dd, 0x174, VRAM_BYTES, VRAM_BYTES,
                Some(Hardware { zcull, ..X17 })).unwrap());
            store.reply((2, 8), (2, selector, 3), || Some(EPOCHS))
        };
        assert_eq!(read(z, 17), 0xd211_0010_0020_0140);
        assert_eq!(read(z, 18), 0xd212_0030_0000_1400);
        assert_eq!(read(z, 19), 0xd213_00c0_0060_0040);
        assert_eq!(read(z, 20), 0xd214_0000_0040_0140);
        for bad in [
            X17.zcull,
            ZcullInfo { subregion_count: 17, ..z },
            ZcullInfo { pixel_squares_by_aliquots: 0, ..z },
            ZcullInfo { aliquot_total: 1 << 24, ..z },
        ] {
            for selector in 17..=20 { assert_eq!(read(bad, selector), 0); }
        }
    }

    #[test]
    fn incomplete_hardware_facts_publish_nothing_beyond_identity() {
        for h in [
            Hardware { classes_present: false, ..X17 },
            Hardware { sm: 0, ..X17 },
            Hardware { tpcs: 5, ..X17 },
            Hardware { max_warps_per_sm: 256, ..X17 },
        ] {
            let store = Store::new();
            store.publish(
                Snapshot::from_ga104(EPOCHS, 0x10de, 0x24dd, 0x174, VRAM_BYTES, VRAM_BYTES, Some(h)).unwrap(),
            );
            for selector in 2..=16 {
                let word = store.reply((2, 8), (2, selector, 3), || Some(EPOCHS));
                assert_eq!(word == 0, selector != 7, "selector {selector}");
            }
        }
    }

    #[test]
    fn answers_only_complete_facts_with_exact_wire_tags() {
        assert_eq!(OP, 0x4e56_4402);
        let store = Store::new();
        store.publish(snapshot(VRAM_BYTES));
        let read =
            |selector, expected| store.reply((2, 8), (2, selector, expected), || Some(EPOCHS));
        assert_eq!(read(0, 0), 0xd200_0000_0000_0003);
        assert_eq!(read(1, 3), 0xd201_0174_24dd_10de);
        for selector in 2..=16 {
            if selector == 7 { continue; }
            assert_eq!(read(selector, 3), 0);
        }
        assert_eq!(read(7, 3), 0xd207_0000_0020_0000);
        assert_eq!(read(0, 3), 0xd200_0000_0000_0003);
    }

    #[test]
    fn rejects_untrusted_sender_and_malformed_or_stale_epoch_requests() {
        let store = Store::new();
        assert_eq!(store.reply((2, 8), (2, 0, 0), || unreachable!()), 0);
        store.publish(snapshot(VRAM_BYTES));
        for (sender, request) in [
            ((0, 8), (2, 0, 0)),
            ((2, 0), (2, 0, 0)),
            ((2, 8), (1, 0, 0)),
            ((2, 8), (2, 21, 3)),
            ((2, 8), (2, 1, 0)),
            ((2, 8), (2, 0, 2)),
            ((2, 8), (2, 1, (1 << 48) | 3)),
        ] {
            assert_eq!(store.reply(sender, request, || unreachable!()), 0);
        }
        for epochs in [
            None,
            Some(Epochs {
                service: 4,
                ..EPOCHS
            }),
            Some(Epochs {
                device: 6,
                ..EPOCHS
            }),
        ] {
            assert_eq!(store.reply((2, 8), (2, 0, 3), || epochs), 0);
        }
    }

    #[test]
    fn contradictory_vram_is_unavailable_and_the_snapshot_is_immutable() {
        let store = Store::new();
        store.publish(snapshot(VRAM_BYTES - PAGE_SIZE));
        store.publish(snapshot(VRAM_BYTES));
        assert_eq!(store.reply((2, 8), (2, 7, 3), || Some(EPOCHS)), 0);
        assert_eq!(
            store.reply((2, 8), (2, 1, 3), || Some(EPOCHS)),
            0xd201_0174_24dd_10de
        );
    }
}
