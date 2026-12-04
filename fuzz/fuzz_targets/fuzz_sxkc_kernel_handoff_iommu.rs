// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 42 L10: Wave 41 SXKC Kernel Capsule, Handoff Planner & IOMMU DMA
//   - crates/sex-hotswap/src/sxkc_kernel_capsule.rs
//   - crates/sex-hotswap/src/kernel_handoff_plan.rs
//   - crates/sex-hotswap/src/iommu_dma_preserve.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/sxkc_kernel_capsule.rs"]
mod sxkc_kernel_capsule;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/kernel_handoff_plan.rs"]
mod kernel_handoff_plan;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/iommu_dma_preserve.rs"]
mod iommu_dma_preserve;

use iommu_dma_preserve::{
    decode_dma_table, encode_dma_table, sha256 as dma_sha256, validate_dma_table, DmaMapping,
    DmaPermissions, DmaPreservationTable, DmaPreserveError, IommuBackend, IommuDomainEntry,
    MsiXVectorEntry, PcieBdf, PreservedDeviceLease, ReservedPhysRange as DmaReservedPhysRange,
    ReservedRangeKind, DMA_TABLE_HEADER_LEN, DMA_TABLE_VERSION_V1, PAGE_SIZE_4K,
    SHA256_DIGEST_LEN as DMA_SHA256_LEN,
};
use kernel_handoff_plan::{
    ElfLoadSegment, HandoffError, HandoffPhase, HandoffStateMachine, KernelHandoffPlanner,
    PhysRegion, ProtectedRegionKind, RendezvousState, SmpRendezvous, PAGE_SIZE as HANDOFF_PAGE_SIZE,
};
use sxkc_kernel_capsule::{
    compute_capability_table_sha256, decode_kernel_capsule, decode_kernel_capsule_verified,
    encode_kernel_capsule, sha256 as sxkc_sha256, KernelArch, PhysRangeKind, PreservedCapEntry,
    PreservedPd, PreservedTask, ReservedPhysRange as SxkcReservedPhysRange, SxkcCapsule, SxkcError,
    SxkcHeader, PAGE_SIZE as SXKC_PAGE_SIZE, SHA256_DIGEST_LEN as SXKC_SHA256_LEN,
    SXKC_HEADER_LEN,
};

const MAX_INPUT_LEN: usize = 8192;

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u8() & 1) != 0
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_bytes(&mut self, max_len: usize) -> &'a [u8] {
        let avail = self.data.len().saturating_sub(self.pos);
        let len = (self.next_u8() as usize).min(max_len).min(avail);
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        slice
    }
}

fn apply_mutations(buf: &mut [u8], mutations: &[u8]) {
    if buf.is_empty() {
        return;
    }
    for (i, &m) in mutations.iter().enumerate() {
        let idx = (usize::from(m) + i * 17) % buf.len();
        buf[idx] ^= m | 1;
    }
}

/// Mode 0: `SXKC` v1 microkernel state capsule encode/decode, anti-rollback,
/// zero capability-inflation, tamper, re-signed deep mutation, and arbitrary validation.
fn fuzz_sxkc_kernel_capsule(c: &mut ByteCursor<'_>) {
    let raw = c.remaining();
    let _ = decode_kernel_capsule(raw);

    let arch = if c.next_bool() {
        KernelArch::X86_64
    } else {
        KernelArch::Aarch64
    };
    let other_arch = match arch {
        KernelArch::X86_64 => KernelArch::Aarch64,
        KernelArch::Aarch64 => KernelArch::X86_64,
    };
    let abi_version = u16::from(c.next_u8() % 16) + 1;
    let old_epoch = u64::from(c.next_u32());
    let new_epoch = old_epoch + u64::from(c.next_u8() % 32) + 1;
    let monotonic_ns = c.next_u64();
    let tsc_or_cntpct = c.next_u64();
    let freq_hz = u64::from(c.next_u32()).max(1);

    let pd_count = usize::from(c.next_u8() % 5) + 1;
    let mut pds = Vec::with_capacity(pd_count);
    for i in 0..pd_count {
        let pd_id = (i as u64) + 1;
        let root_pt_pa = ((u64::from(c.next_u16()).max(1)) + (i as u64) * 16) * SXKC_PAGE_SIZE;
        let parent_pd = if i == 0 || c.next_bool() {
            0
        } else {
            u64::from(c.next_u8() % (i as u8)) + 1
        };
        pds.push(PreservedPd {
            pd_id,
            root_pt_pa,
            pku_or_asid: u32::from(c.next_u16()),
            parent_pd,
        });
    }

    let task_count = usize::from(c.next_u8() % 6);
    let mut tasks = Vec::with_capacity(task_count);
    for i in 0..task_count {
        let pd_id = u64::from(c.next_u8() % (pd_count as u8)) + 1;
        let affinity = c.next_u64() | 1;
        tasks.push(PreservedTask {
            task_id: (i as u64) + 1,
            pd_id,
            ip: c.next_u64(),
            sp: c.next_u64(),
            priority: c.next_u8(),
            cpu_affinity_mask: affinity,
        });
    }

    let cap_count = usize::from(c.next_u8() % 6);
    let mut caps = Vec::with_capacity(cap_count);
    for i in 0..cap_count {
        let owner_pd = u64::from(c.next_u8() % (pd_count as u8)) + 1;
        let target_pd = if c.next_bool() {
            0
        } else {
            u64::from(c.next_u8() % (pd_count as u8)) + 1
        };
        let rights_mask = c.next_u64() | 1;
        caps.push(PreservedCapEntry {
            cap_id: (i as u64) + 1,
            owner_pd,
            target_pd,
            rights_mask,
        });
    }

    let cap_digest = compute_capability_table_sha256(&caps);
    let mut reversed_caps = caps.clone();
    reversed_caps.reverse();
    assert_eq!(
        cap_digest,
        compute_capability_table_sha256(&reversed_caps),
        "compute_capability_table_sha256 must be order-independent"
    );

    let range_count = usize::from(c.next_u8() % 5);
    let mut phys_ranges = Vec::with_capacity(range_count);
    let mut next_page: u64 = 0x100;
    for _ in 0..range_count {
        let gap_pages = u64::from(c.next_u8() % 16);
        next_page += gap_pages;
        let len_pages = u64::from(c.next_u8() % 16) + 1;
        let kind = match c.next_u8() % 4 {
            0 => PhysRangeKind::UserPd,
            1 => PhysRangeKind::DmaBuffer,
            2 => PhysRangeKind::Framebuffer,
            _ => PhysRangeKind::SxkcCapsule,
        };
        phys_ranges.push(SxkcReservedPhysRange {
            base_pa: next_page * SXKC_PAGE_SIZE,
            len_bytes: len_pages * SXKC_PAGE_SIZE,
            kind,
        });
        next_page += len_pages;
    }

    let capsule = SxkcCapsule {
        header: SxkcHeader {
            arch,
            abi_version,
            old_kernel_epoch: old_epoch,
            new_kernel_epoch: new_epoch,
            monotonic_ns,
            tsc_or_cntpct,
            freq_hz,
            capability_table_sha256: cap_digest,
        },
        pds,
        tasks,
        caps,
        phys_ranges,
    };

    let wire = encode_kernel_capsule(&capsule).expect("valid SXKC capsule must encode");
    let decoded = decode_kernel_capsule(&wire).expect("valid SXKC capsule must decode");
    assert_eq!(capsule, decoded);

    // Verified decode: happy path, arch mismatch, stale epoch, capability inflation.
    let verified = decode_kernel_capsule_verified(&wire, arch, old_epoch, &cap_digest)
        .expect("verified SXKC decode must succeed");
    assert_eq!(capsule, verified);

    assert_eq!(
        decode_kernel_capsule_verified(&wire, other_arch, old_epoch, &cap_digest),
        Err(SxkcError::ArchMismatch {
            expected: other_arch,
            found: arch,
        })
    );
    assert_eq!(
        decode_kernel_capsule_verified(&wire, arch, old_epoch + 1, &cap_digest),
        Err(SxkcError::StaleEpoch {
            found_old_epoch: old_epoch,
            min_old_epoch: old_epoch + 1,
        })
    );
    let mut inflated_digest = cap_digest;
    inflated_digest[usize::from(c.next_u8()) % SXKC_SHA256_LEN] ^= 0x01;
    assert_eq!(
        decode_kernel_capsule_verified(&wire, arch, old_epoch, &inflated_digest),
        Err(SxkcError::CapabilityTableDigestMismatch)
    );

    // 1. Tamper without recomputing SHA-256 -> must fail integrity check.
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(
            decode_kernel_capsule(&tampered).is_err(),
            "tampered SXKC capsule without recomputed SHA-256 must fail"
        );
    }

    // 2. Mutate body AND recompute SHA-256 trailer to stress header/record validation.
    if wire.len() > SXKC_HEADER_LEN + SXKC_SHA256_LEN {
        let mut deep = wire.clone();
        let body_len = deep.len() - SXKC_SHA256_LEN;
        apply_mutations(&mut deep[4..body_len], mutations);
        let new_digest = sxkc_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&new_digest);
        let _ = decode_kernel_capsule(&deep);
    }

    // 3. Truncation & trailing-byte checks.
    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(decode_kernel_capsule(&wire[..trunc]).is_err());

    let mut extra = wire;
    extra.push(c.next_u8());
    assert!(decode_kernel_capsule(&extra).is_err());

    // 4. Arbitrary unvalidated capsule construction to exercise every semantic error branch.
    let arb_capsule = SxkcCapsule {
        header: SxkcHeader {
            arch,
            abi_version: c.next_u16(),
            old_kernel_epoch: c.next_u64(),
            new_kernel_epoch: c.next_u64(),
            monotonic_ns: c.next_u64(),
            tsc_or_cntpct: c.next_u64(),
            freq_hz: c.next_u64(),
            capability_table_sha256: [c.next_u8(); 32],
        },
        pds: alloc::vec![PreservedPd {
            pd_id: u64::from(c.next_u8() % 4),
            root_pt_pa: c.next_u64(),
            pku_or_asid: c.next_u32(),
            parent_pd: u64::from(c.next_u8() % 4),
        }],
        tasks: alloc::vec![PreservedTask {
            task_id: u64::from(c.next_u8() % 4),
            pd_id: u64::from(c.next_u8() % 4),
            ip: c.next_u64(),
            sp: c.next_u64(),
            priority: c.next_u8(),
            cpu_affinity_mask: u64::from(c.next_u8() % 4),
        }],
        caps: alloc::vec![PreservedCapEntry {
            cap_id: u64::from(c.next_u8() % 4),
            owner_pd: u64::from(c.next_u8() % 4),
            target_pd: u64::from(c.next_u8() % 4),
            rights_mask: u64::from(c.next_u8() % 4),
        }],
        phys_ranges: alloc::vec![
            SxkcReservedPhysRange {
                base_pa: u64::from(c.next_u16()) * 512,
                len_bytes: u64::from(c.next_u16()) * 512,
                kind: PhysRangeKind::UserPd,
            },
            SxkcReservedPhysRange {
                base_pa: u64::from(c.next_u16()) * 512,
                len_bytes: u64::from(c.next_u16()) * 512,
                kind: PhysRangeKind::DmaBuffer,
            },
        ],
    };
    let _ = arb_capsule.validate();
    let _ = encode_kernel_capsule(&arb_capsule);
}

/// Mode 1: `KernelHandoffPlanner`, `SmpRendezvous`, and `HandoffStateMachine` fuzzing.
fn fuzz_kernel_handoff_plan(c: &mut ByteCursor<'_>) {
    let entry_phys = u64::from(c.next_u16()) * HANDOFF_PAGE_SIZE;
    let tramp_phys = u64::from(c.next_u16()) * HANDOFF_PAGE_SIZE;
    let sxkc_phys = u64::from(c.next_u16()) * HANDOFF_PAGE_SIZE;

    let mut planner = KernelHandoffPlanner::new(entry_phys, tramp_phys, sxkc_phys);

    let prot_count = usize::from(c.next_u8() % 6) + 1;
    let mut protected_regions = Vec::with_capacity(prot_count);
    for i in 0..prot_count {
        let kind = match c.next_u8() % 6 {
            0 => ProtectedRegionKind::UserPageDirectory,
            1 => ProtectedRegionKind::DmaBuffer,
            2 => ProtectedRegionKind::ActiveFramebuffer,
            3 => ProtectedRegionKind::SxkcCapsule,
            4 => ProtectedRegionKind::TrampolineCode,
            _ => ProtectedRegionKind::ReservedHardware,
        };
        let start = u64::from(c.next_u16() % 512) * HANDOFF_PAGE_SIZE;
        let len = u64::from(c.next_u8() % 16) * HANDOFF_PAGE_SIZE;
        let label = match i {
            0 => String::from("user-pd"),
            1 => String::from("dma-ring"),
            2 => String::from("fb0"),
            _ => String::from("prot"),
        };
        if let Ok(reg) = PhysRegion::new(start, len, kind, label) {
            protected_regions.push(reg.clone());
            planner.add_protected_region(reg);
        }
    }

    if c.next_bool() {
        let bounce_start = (0x0400 + u64::from(c.next_u8())) * HANDOFF_PAGE_SIZE;
        let bounce_len = u64::from(c.next_u8() % 64) * HANDOFF_PAGE_SIZE;
        let _ = planner.set_bounce_pool(bounce_start, bounce_len);
    }

    let seg_count = usize::from(c.next_u8() % 6);
    for i in 0..seg_count {
        let scratch_phys = u64::from(c.next_u16() % 768) * HANDOFF_PAGE_SIZE;
        let dest_phys = u64::from(c.next_u16() % 768) * HANDOFF_PAGE_SIZE;
        let file_size = u64::from(c.next_u8() % 16) * HANDOFF_PAGE_SIZE;
        let bss_extra = u64::from(c.next_u8() % 8) * HANDOFF_PAGE_SIZE;
        let mem_size = if c.next_u8() % 8 == 0 {
            // Occasionally test invalid file_size > mem_size or mem_size == 0.
            file_size.saturating_sub(HANDOFF_PAGE_SIZE)
        } else {
            file_size.saturating_add(bss_extra)
        };
        planner.add_load_segment(ElfLoadSegment {
            segment_index: i,
            scratch_phys,
            dest_phys,
            file_size,
            mem_size,
            flags: u32::from(c.next_u8() & 0x7),
        });
    }

    if let Ok(plan) = planner.plan() {
        // Invariant: no relocation move destination may overlap any protected region.
        let mut copy_sum = 0u64;
        let mut zero_sum = 0u64;
        for mv in &plan.moves {
            copy_sum = copy_sum.saturating_add(mv.copy_len);
            zero_sum = zero_sum.saturating_add(mv.zero_fill_len);
            let mv_end = mv
                .dest_phys
                .saturating_add(mv.copy_len)
                .saturating_add(mv.zero_fill_len);
            if mv_end > mv.dest_phys {
                for prot in &protected_regions {
                    let overlaps = prot
                        .overlaps_pages(mv.dest_phys, mv_end)
                        .expect("validated move bounds must not overflow");
                    assert!(
                        !overlaps,
                        "RelocationPlan move overlapped protected region {}",
                        prot.label
                    );
                }
            }
        }
        assert_eq!(plan.total_copy_bytes, copy_sum);
        assert_eq!(plan.total_zero_bytes, zero_sum);
    }

    // Exercise SmpRendezvous with arbitrary online_mask / bsp_core / park sequences.
    let core_count = (c.next_u8() % 16) + 1;
    let bsp_core = c.next_u8() % core_count;
    let max_park_us = u64::from(c.next_u16() % 8_000) + 100;
    let online_mask = (1u64 << core_count) - 1;
    if let Ok(mut smp) = SmpRendezvous::new(online_mask, bsp_core, max_park_us) {
        let mut now_us: u64 = 1_000;
        let _ = smp.dispatch_park_ipi(now_us);
        let steps = usize::from(c.next_u8() % 24) + 2;
        for _ in 0..steps {
            let delta = u64::from(c.next_u16() % 1_500);
            if c.next_u8() % 16 == 0 {
                // Non-monotonic clock probe.
                let _ = smp.check_progress(now_us.saturating_sub(10));
            }
            now_us = now_us.saturating_add(delta);
            match c.next_u8() % 4 {
                0 | 1 => {
                    let core_id = c.next_u8() % (core_count + 2);
                    let _ = smp.acknowledge_core_parked(core_id, now_us);
                }
                2 => {
                    let _ = smp.check_progress(now_us);
                }
                _ => {
                    let _ = smp.abort_and_unpark();
                }
            }
            if smp.all_secondaries_parked() {
                assert_eq!(smp.missing_cores_mask(), 0);
                assert_eq!(smp.parked_mask(), smp.expected_parked_mask());
                assert_eq!(smp.state(), RendezvousState::AllParked);
            }
        }
    }

    // Exercise HandoffStateMachine with randomized budget, SMP, and transitions.
    let budget_us = u64::from(c.next_u16() % 55_000) + 1_000;
    let mut fsm = HandoffStateMachine::with_budget_us(budget_us);
    let mut now_us: u64 = 10_000;

    let _ = fsm.begin_validating_elf(now_us);
    now_us = now_us.saturating_add(u64::from(c.next_u16() % 4_000));
    let _ = fsm.plan_and_stage_pages(&planner, now_us);

    if fsm.phase() == HandoffPhase::StagingPages {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 4_000));
        if let Ok(smp) = SmpRendezvous::with_core_count(core_count, bsp_core) {
            let _ = fsm.begin_parking_smp(smp, now_us);
        }
    }

    let fsm_steps = usize::from(c.next_u8() % 20) + 2;
    for _ in 0..fsm_steps {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 3_000));
        match c.next_u8() % 7 {
            0 => {
                let cid = c.next_u8() % (core_count + 1);
                let _ = fsm.acknowledge_smp_core(cid, now_us);
            }
            1 => {
                let _ = fsm.poll_smp_park(now_us);
            }
            2 => {
                let _ = fsm.begin_exporting_sxkc(now_us);
            }
            3 => {
                let _ = fsm.begin_jumping_trampoline(now_us);
            }
            4 => {
                let _ = fsm.complete_hydrated(now_us);
            }
            5 => {
                let target = match c.next_u8() % 6 {
                    0 => HandoffPhase::ValidatingElf,
                    1 => HandoffPhase::StagingPages,
                    2 => HandoffPhase::ParkingSmp,
                    3 => HandoffPhase::ExportingSxkc,
                    4 => HandoffPhase::JumpingTrampoline,
                    _ => HandoffPhase::Hydrated,
                };
                let _ = fsm.try_transition(target, now_us);
            }
            _ => {
                let _ = fsm.abort(now_us, HandoffError::NoLoadSegments);
            }
        }
    }

    if fsm.phase() == HandoffPhase::Hydrated {
        assert!(
            fsm.total_elapsed_us() < fsm.budget_us(),
            "Hydrated handoff must complete strictly within budget_us"
        );
    }
    let _ = fsm.sum_stage_durations_us();
    let _ = fsm.stage_telemetry();
}

/// Mode 2: `DmaPreservationTable` encode/decode, tamper, cross-PD DMA overlap,
/// and reserved kernel/SXKC memory protection fuzzing.
fn fuzz_iommu_dma_preserve(c: &mut ByteCursor<'_>) {
    let raw = c.remaining();
    let _ = decode_dma_table(raw);

    let backend = match c.next_u8() % 3 {
        0 => IommuBackend::IntelVtd,
        1 => IommuBackend::AmdVi,
        _ => IommuBackend::ArmSmmuV3,
    };

    let mut table = DmaPreservationTable::new(
        u64::from(c.next_u16()) + 1,
        u64::from(c.next_u16()),
        u64::from(c.next_u16()) + 1,
        backend,
    );

    // Reserved ranges in [0x0010_0000 .. 0x0020_0000).
    let res_count = usize::from(c.next_u8() % 4);
    for i in 0..res_count {
        let kind = match c.next_u8() % 5 {
            0 => ReservedRangeKind::KernelImage,
            1 => ReservedRangeKind::KernelHeap,
            2 => ReservedRangeKind::SxkcCapsule,
            3 => ReservedRangeKind::BootTrampoline,
            _ => ReservedRangeKind::AcpiFirmware,
        };
        table.reserved_ranges.push(DmaReservedPhysRange::new(
            0x0010_0000 + (i as u64) * 0x10_000,
            0x8_000,
            kind,
        ));
    }

    // Valid IOMMU domains & pinned non-overlapping mappings in [0x0100_0000 ..).
    let dom_count = usize::from(c.next_u8() % 3) + 1;
    let mut next_phys_page: u64 = 0x1000;
    for d in 0..dom_count {
        let domain_id = (d as u32) + 1;
        let owner_pd = (d as u64) + 1;
        let iova_root_pa = next_phys_page * PAGE_SIZE_4K;
        next_phys_page += 4;

        let map_count = usize::from(c.next_u8() % 4);
        let mut mappings = Vec::with_capacity(map_count);
        let mut next_iova_page: u64 = 0x100;
        for _ in 0..map_count {
            let pages = u64::from(c.next_u8() % 4) + 1;
            let perms = match c.next_u8() % 4 {
                0 => DmaPermissions::ReadOnly,
                1 => DmaPermissions::WriteOnly,
                2 => DmaPermissions::ReadWrite,
                _ => DmaPermissions::SharedReadOnly,
            };
            mappings.push(DmaMapping {
                iova: next_iova_page * PAGE_SIZE_4K,
                phys_addr: next_phys_page * PAGE_SIZE_4K,
                size_bytes: pages * PAGE_SIZE_4K,
                permissions: perms,
                pinned: true,
            });
            next_iova_page += pages + 1;
            next_phys_page += pages + 1;
        }

        let levels = 3 + (c.next_u8() % 3);
        let width = 36 + (c.next_u8() % 22);
        table.domains.push(IommuDomainEntry {
            domain_id,
            backend,
            owner_pd,
            iova_root_pa,
            page_table_levels: levels,
            address_width_bits: width,
            mappings,
        });
    }

    // Valid PCIe device leases bound to the created domains.
    let dev_count = usize::from(c.next_u8() % 3);
    for i in 0..dev_count {
        let dom = &table.domains[i % dom_count];
        let vec_count = usize::from(c.next_u8() % 4);
        let mut msix_vectors = Vec::with_capacity(vec_count);
        for v in 0..vec_count {
            msix_vectors.push(MsiXVectorEntry {
                vector_index: v as u16,
                msg_addr: 0xFEE0_0000 + ((v as u64) * 4),
                msg_data: c.next_u32(),
                target_cpu: u32::from(c.next_u8() % 16),
                target_irq: 32 + (v as u32),
                masked: c.next_bool(),
            });
        }
        table.device_leases.push(PreservedDeviceLease {
            bdf: PcieBdf::new(0, c.next_u8(), (i as u8) % 32, c.next_u8() % 8),
            domain_id: dom.domain_id,
            owner_pd: dom.owner_pd,
            vendor_id: c.next_u16(),
            device_id: c.next_u16(),
            class_code: c.next_u32() & 0x00FF_FFFF,
            bar_phys_bases: [0xE000_0000 + (i as u64) * 0x10_000, 0, 0, 0, 0, 0],
            bus_master_enabled: c.next_bool(),
            msix_enabled: !msix_vectors.is_empty(),
            msix_vectors,
        });
    }

    let wire = encode_dma_table(&table).expect("valid DmaPreservationTable must encode");
    let decoded = decode_dma_table(&wire).expect("valid DmaPreservationTable must decode");
    assert_eq!(table, decoded);
    let _ = decoded.total_pinned_dma_bytes();
    let _ = decoded.total_msix_vectors();

    // 1. Tamper without recomputing SHA-256 -> must fail integrity check.
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(
            decode_dma_table(&tampered).is_err(),
            "tampered SXDM table without recomputed SHA-256 must fail"
        );
    }

    // 2. Mutate body AND recompute SHA-256 trailer to stress deep parser & invariant checks.
    if wire.len() > DMA_TABLE_HEADER_LEN + DMA_SHA256_LEN {
        let mut deep = wire.clone();
        let body_len = deep.len() - DMA_SHA256_LEN;
        apply_mutations(&mut deep[4..body_len], mutations);
        let digest = dma_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = decode_dma_table(&deep);
    }

    // 3. Truncation & trailing-byte checks.
    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(decode_dma_table(&wire[..trunc]).is_err());

    let mut extra = wire;
    extra.push(c.next_u8());
    assert!(decode_dma_table(&extra).is_err());

    // 4. Cross-PD DMA overlap invariant check:
    //    Overlapping physical DMA across distinct owner_pds MUST fail unless BOTH are SharedReadOnly.
    let perm_a = match c.next_u8() % 4 {
        0 => DmaPermissions::ReadOnly,
        1 => DmaPermissions::WriteOnly,
        2 => DmaPermissions::ReadWrite,
        _ => DmaPermissions::SharedReadOnly,
    };
    let perm_b = match c.next_u8() % 4 {
        0 => DmaPermissions::ReadOnly,
        1 => DmaPermissions::WriteOnly,
        2 => DmaPermissions::ReadWrite,
        _ => DmaPermissions::SharedReadOnly,
    };
    let mut overlap_tbl = DmaPreservationTable {
        version: DMA_TABLE_VERSION_V1,
        generation_epoch: 2,
        kernel_generation_from: 1,
        kernel_generation_to: 2,
        iommu_backend: backend,
        reserved_ranges: Vec::new(),
        domains: alloc::vec![
            IommuDomainEntry {
                domain_id: 10,
                backend,
                owner_pd: 100,
                iova_root_pa: 0x0200_0000,
                page_table_levels: 4,
                address_width_bits: 48,
                mappings: alloc::vec![DmaMapping {
                    iova: 0x0010_0000,
                    phys_addr: 0x0300_0000,
                    size_bytes: 0x0000_4000,
                    permissions: perm_a,
                    pinned: true,
                }],
            },
            IommuDomainEntry {
                domain_id: 11,
                backend,
                owner_pd: 200,
                iova_root_pa: 0x0201_0000,
                page_table_levels: 4,
                address_width_bits: 48,
                mappings: alloc::vec![DmaMapping {
                    iova: 0x0020_0000,
                    phys_addr: 0x0300_2000,
                    size_bytes: 0x0000_4000,
                    permissions: perm_b,
                    pinned: true,
                }],
            },
        ],
        device_leases: Vec::new(),
    };
    let res = validate_dma_table(&overlap_tbl);
    if perm_a.is_shared_read_only() && perm_b.is_shared_read_only() {
        assert!(
            res.is_ok(),
            "SharedReadOnly + SharedReadOnly cross-PD overlap must be permitted"
        );
    } else {
        assert!(
            matches!(res, Err(DmaPreserveError::CrossPdDmaOverlap { .. })),
            "non-SharedReadOnly cross-PD DMA overlap must be refused: {res:?}"
        );
    }

    // Also test DMA into reserved memory rejection.
    overlap_tbl
        .reserved_ranges
        .push(DmaReservedPhysRange::new(
            0x0300_0000,
            0x0000_2000,
            ReservedRangeKind::SxkcCapsule,
        ));
    assert!(matches!(
        validate_dma_table(&overlap_tbl),
        Err(DmaPreserveError::DmaIntoReservedMemory { .. })
    ));
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    // Always feed raw input directly into both SXKC and SXDM wire decoders.
    let _ = decode_kernel_capsule(data);
    let _ = decode_kernel_capsule_verified(data, KernelArch::X86_64, 0, &[0u8; SXKC_SHA256_LEN]);
    let _ = decode_dma_table(data);

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 4 {
        0 => fuzz_sxkc_kernel_capsule(&mut cursor),
        1 => fuzz_kernel_handoff_plan(&mut cursor),
        2 => fuzz_iommu_dma_preserve(&mut cursor),
        _ => {
            fuzz_sxkc_kernel_capsule(&mut cursor);
            fuzz_kernel_handoff_plan(&mut cursor);
            fuzz_iommu_dma_preserve(&mut cursor);
        }
    }
});
