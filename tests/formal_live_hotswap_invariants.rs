// SPDX-License-Identifier: GPL-3.0-only
//! Wave 44 Live Hotswap & Capability Membrane Deterministic Invariant Suite (W44-L1).
//!
//! **Note:** This is a deterministic Rust invariant and property-based test suite
//! (not a theorem-prover / SMT proof). It directly includes the real production
//! `crates/sex-hotswap/src/*.rs` modules and `crates/sex-ipc-fast/src/capability_membrane.rs`
//! under `#![forbid(unsafe_code)]` and exercises 18 deterministic invariant/property
//! `#[test]` cases covering all 10 zero-reboot live-hotswap security and SLA boundaries:
//!
//! 1. Zero capability inflation across `SXSX` server capsules and `SXKC` kernel capsules
//! 2. Monotonic anti-rollback epoch enforcement (`SXKC` & `SXSX`)
//! 3. Constant-time SHA-256 tamper refusal across `SXSX`, `SXKC`, `SXDM`, `SXMG`, and `TimeTravelRing`
//! 4. Zero writable cross-PD DMA overlap and zero DMA overlap into kernel/`SXKC` reserved physical memory
//! 5. `< 4 ms` quiesce & instant rollback SLA + reverse-topological rollback completeness
//! 6. `< 50 ms` SMP handoff budget + collision-free physical relocation before CPU park
//! 7. Strict filter capability non-amplification (`graft_filter`) and fail-closed security filter retention
//! 8. Per-app virtual view monotonic child attenuation & `..`/NUL path escape refusal
//! 9. Shadow A/B driver zero external side-effect isolation
//! 10. O(1) capability membrane subtree revocation & stale generation replay refusal
//!
//! Host-runnable standalone:
//! ```text
//! rustc --edition=2021 --test -D warnings tests/formal_live_hotswap_invariants.rs -o /tmp/w44_l1_inv && /tmp/w44_l1_inv
//! ```

#![forbid(unsafe_code)]

extern crate alloc;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/sxsx_capsule.rs"]
mod sxsx_capsule;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/sxkc_kernel_capsule.rs"]
mod sxkc_kernel_capsule;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/iommu_dma_preserve.rs"]
mod iommu_dma_preserve;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/quiesce_coordinator.rs"]
mod quiesce_coordinator;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/shadow_canary.rs"]
mod shadow_canary;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/kernel_handoff_plan.rs"]
mod kernel_handoff_plan;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/live_filter_graft.rs"]
mod live_filter_graft;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/per_app_virtual_view.rs"]
mod per_app_virtual_view;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/shadow_ab_driver.rs"]
mod shadow_ab_driver;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/time_travel_snapshot.rs"]
mod time_travel_snapshot;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/x9_server_migrate.rs"]
mod x9_server_migrate;

#[allow(dead_code)]
#[path = "../crates/sex-ipc-fast/src/capability_membrane.rs"]
mod capability_membrane;

/// Deterministic SplitMix64 PRNG for reproducible property tests.
struct Rng {
    state: u64,
}

impl Rng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = self.next_u8();
        }
    }
}

fn build_valid_sxkc_capsule(
    old_epoch: u64,
    new_epoch: u64,
    caps: Vec<sxkc_kernel_capsule::PreservedCapEntry>,
) -> sxkc_kernel_capsule::SxkcCapsule {
    use sxkc_kernel_capsule::{
        compute_capability_table_sha256, KernelArch, PhysRangeKind, PreservedPd, PreservedTask,
        ReservedPhysRange, SxkcCapsule, SxkcHeader,
    };

    let cap_sha = compute_capability_table_sha256(&caps);
    SxkcCapsule {
        header: SxkcHeader {
            arch: KernelArch::X86_64,
            abi_version: 1,
            old_kernel_epoch: old_epoch,
            new_kernel_epoch: new_epoch,
            monotonic_ns: 1_000_000_000,
            tsc_or_cntpct: 4_000_000_000,
            freq_hz: 3_000_000_000,
            capability_table_sha256: cap_sha,
        },
        pds: vec![
            PreservedPd {
                pd_id: 1,
                root_pt_pa: 0x0010_0000,
                pku_or_asid: 1,
                parent_pd: 0,
            },
            PreservedPd {
                pd_id: 2,
                root_pt_pa: 0x0020_0000,
                pku_or_asid: 2,
                parent_pd: 1,
            },
        ],
        tasks: vec![
            PreservedTask {
                task_id: 10,
                pd_id: 1,
                ip: 0x0000_7fff_0000_1000,
                sp: 0x0000_7fff_0001_0000,
                priority: 10,
                cpu_affinity_mask: 0x0F,
            },
            PreservedTask {
                task_id: 20,
                pd_id: 2,
                ip: 0x0000_7fff_0002_1000,
                sp: 0x0000_7fff_0003_0000,
                priority: 20,
                cpu_affinity_mask: 0x0F,
            },
        ],
        caps,
        phys_ranges: vec![
            ReservedPhysRange {
                base_pa: 0x0100_0000,
                len_bytes: 0x0010_0000,
                kind: PhysRangeKind::UserPd,
            },
            ReservedPhysRange {
                base_pa: 0x0200_0000,
                len_bytes: 0x0004_0000,
                kind: PhysRangeKind::SxkcCapsule,
            },
        ],
    }
}

fn build_valid_dma_table() -> iommu_dma_preserve::DmaPreservationTable {
    use iommu_dma_preserve::{
        DmaMapping, DmaPermissions, DmaPreservationTable, IommuBackend, IommuDomainEntry,
        MsiXVectorEntry, PcieBdf, PreservedDeviceLease, ReservedPhysRange, ReservedRangeKind,
        PCIE_BAR_COUNT,
    };

    let mut table = DmaPreservationTable::new(7, 10, 11, IommuBackend::IntelVtd);
    table.reserved_ranges.push(ReservedPhysRange::new(
        0x0010_0000,
        0x0040_0000,
        ReservedRangeKind::KernelImage,
    ));
    table.reserved_ranges.push(ReservedPhysRange::new(
        0x0080_0000,
        0x0010_0000,
        ReservedRangeKind::SxkcCapsule,
    ));
    table.domains.push(IommuDomainEntry {
        domain_id: 1,
        backend: IommuBackend::IntelVtd,
        owner_pd: 101,
        iova_root_pa: 0x1000_0000,
        page_table_levels: 4,
        address_width_bits: 48,
        mappings: vec![DmaMapping {
            iova: 0x2000_0000,
            phys_addr: 0x2000_0000,
            size_bytes: 0x0001_0000,
            permissions: DmaPermissions::ReadWrite,
            pinned: true,
        }],
    });
    table.domains.push(IommuDomainEntry {
        domain_id: 2,
        backend: IommuBackend::IntelVtd,
        owner_pd: 102,
        iova_root_pa: 0x1001_0000,
        page_table_levels: 4,
        address_width_bits: 48,
        mappings: vec![DmaMapping {
            iova: 0x3000_0000,
            phys_addr: 0x3000_0000,
            size_bytes: 0x0001_0000,
            permissions: DmaPermissions::ReadWrite,
            pinned: true,
        }],
    });
    table.device_leases.push(PreservedDeviceLease {
        bdf: PcieBdf::new(0, 1, 0, 0),
        domain_id: 1,
        owner_pd: 101,
        vendor_id: 0x1AF4,
        device_id: 0x1042,
        class_code: 0x010802,
        bar_phys_bases: [0xFE00_0000, 0, 0, 0, 0, 0][..PCIE_BAR_COUNT]
            .try_into()
            .unwrap(),
        bus_master_enabled: true,
        msix_enabled: true,
        msix_vectors: vec![MsiXVectorEntry {
            vector_index: 0,
            msg_addr: 0xFEE0_0000,
            msg_data: 0x41,
            target_cpu: 0,
            target_irq: 65,
            masked: false,
        }],
    });
    table
}

// ============================================================================
// Invariant Group 1: Zero Capability Inflation (`SXSX` & `SXKC`)
// ============================================================================

#[test]
fn invariant_sxsx_zero_capability_inflation_across_randomized_generations() {
    use sxsx_capsule::{
        decode_capsule, encode_capsule, hash_capability_set, CapsuleError, GateError, GatePhase,
        QuiesceGate, ServerGeneration, SwapTarget, SxsxCapsule,
    };

    let mut rng = Rng::new(0x5358_5358_CAFE_0001);

    for round in 0u64..64 {
        let cap_count = ((rng.next_u32() % 8) + 1) as usize;
        let mut active_caps = Vec::with_capacity(cap_count);
        for _ in 0..cap_count {
            active_caps.push(rng.next_u64() | 1);
        }
        let active_cap_hash = hash_capability_set(&active_caps);

        // Inflate capability set by appending one extra capability handle.
        let mut inflated_caps = active_caps.clone();
        inflated_caps.push(rng.next_u64() | (1u64 << 63));
        let inflated_cap_hash = hash_capability_set(&inflated_caps);
        assert_ne!(active_cap_hash, inflated_cap_hash);

        let mut elf_a = [0u8; 32];
        let mut elf_b = [0u8; 32];
        rng.fill_bytes(&mut elf_a);
        rng.fill_bytes(&mut elf_b);

        let active = ServerGeneration {
            service_id: 100 + round,
            pd_id: (round as u32) + 1,
            generation_epoch: round + 1,
            schema_ver: 2,
            capability_mask_hash: active_cap_hash,
            elf_digest: elf_a,
        };

        let mut capsule = SxsxCapsule::new(
            active.service_id,
            active.pd_id,
            active.generation_epoch,
            2,
            1,
            active_cap_hash,
        );
        capsule
            .push_section(1, vec![0xAB, 0xCD, (round & 0xFF) as u8])
            .unwrap();
        let wire = encode_capsule(&capsule).unwrap();

        // 1. Direct decode_capsule must refuse inflated expected hash.
        assert!(matches!(
            decode_capsule(&wire, 2, &inflated_cap_hash),
            Err(CapsuleError::CapabilityInflationMismatch { .. })
        ));

        // 2. QuiesceGate::begin_hydrate must refuse a replacement ELF with inflated caps.
        let mut gate = QuiesceGate::with_defaults(active.clone());
        assert_eq!(gate.begin_quiesce(100).unwrap(), GatePhase::Quiesced);

        let inflated_target = SwapTarget {
            target_elf_digest: elf_b,
            target_schema_ver: 2,
            target_capability_mask_hash: inflated_cap_hash,
        };
        assert_eq!(
            gate.begin_hydrate(wire.clone(), inflated_target),
            Err(GateError::CapabilityInflationRefused)
        );
        // Gate stays safely Quiesced after refusing inflation.
        assert_eq!(gate.phase(), GatePhase::Quiesced);

        // 3. Exact matching capability digest succeeds cleanly.
        let exact_target = SwapTarget {
            target_elf_digest: elf_b,
            target_schema_ver: 2,
            target_capability_mask_hash: active_cap_hash,
        };
        assert!(gate.begin_hydrate(wire, exact_target).is_ok());
        assert_eq!(gate.phase(), GatePhase::Hydrating);
    }
}

#[test]
fn invariant_sxkc_zero_capability_inflation_and_table_hash_binding() {
    use sxkc_kernel_capsule::{
        compute_capability_table_sha256, decode_kernel_capsule_verified, encode_kernel_capsule,
        KernelArch, PreservedCapEntry, SxkcError,
    };

    let mut rng = Rng::new(0x5358_4B43_CAFE_0002);

    for round in 0u64..64 {
        let base_caps = vec![
            PreservedCapEntry {
                cap_id: 1,
                owner_pd: 1,
                target_pd: 2,
                rights_mask: (rng.next_u64() & 0x0FFF) | 1,
            },
            PreservedCapEntry {
                cap_id: 2,
                owner_pd: 2,
                target_pd: 0,
                rights_mask: (rng.next_u64() & 0x0FFF) | 2,
            },
        ];
        let expected_sha = compute_capability_table_sha256(&base_caps);
        let capsule = build_valid_sxkc_capsule(10 + round, 11 + round, base_caps.clone());
        let wire = encode_kernel_capsule(&capsule).unwrap();

        // Valid verification succeeds.
        let decoded =
            decode_kernel_capsule_verified(&wire, KernelArch::X86_64, 10 + round, &expected_sha)
                .unwrap();
        assert_eq!(decoded.caps.len(), 2);

        // Inflation case A: adding an extra capability entry changes canonical digest and fails verified decode.
        let mut extra_caps = base_caps.clone();
        extra_caps.push(PreservedCapEntry {
            cap_id: 3,
            owner_pd: 2,
            target_pd: 1,
            rights_mask: 0xFFFF,
        });
        let inflated_capsule = build_valid_sxkc_capsule(10 + round, 11 + round, extra_caps);
        let inflated_wire = encode_kernel_capsule(&inflated_capsule).unwrap();
        assert_eq!(
            decode_kernel_capsule_verified(
                &inflated_wire,
                KernelArch::X86_64,
                10 + round,
                &expected_sha,
            ),
            Err(SxkcError::CapabilityTableDigestMismatch)
        );

        // Inflation case B: widening a single rights bit in-place while claiming the old header digest fails validate().
        let mut forged = capsule.clone();
        forged.caps[0].rights_mask |= 1u64 << 62;
        assert_eq!(
            forged.validate(),
            Err(SxkcError::CapabilityTableDigestMismatch)
        );
        assert_eq!(
            encode_kernel_capsule(&forged),
            Err(SxkcError::CapabilityTableDigestMismatch)
        );
    }
}

// ============================================================================
// Invariant Group 2: Monotonic Anti-Rollback Epoch Enforcement (`SXKC` & `SXSX`)
// ============================================================================

#[test]
fn invariant_sxkc_monotonic_anti_rollback_epoch_enforcement() {
    use sxkc_kernel_capsule::{
        compute_capability_table_sha256, decode_kernel_capsule_verified, encode_kernel_capsule,
        KernelArch, PreservedCapEntry, SxkcError,
    };

    let caps = vec![PreservedCapEntry {
        cap_id: 1,
        owner_pd: 1,
        target_pd: 0,
        rights_mask: 0x0F,
    }];
    let cap_sha = compute_capability_table_sha256(&caps);

    // 1. Self-consistency: new_kernel_epoch <= old_kernel_epoch must always be rejected.
    for old_epoch in [0u64, 1, 7, 100, u64::MAX - 1] {
        let same_epoch = build_valid_sxkc_capsule(old_epoch, old_epoch, caps.clone());
        assert_eq!(
            same_epoch.validate(),
            Err(SxkcError::RollbackEpoch {
                old_epoch,
                new_epoch: old_epoch,
            })
        );
        if old_epoch > 0 {
            let backwards = build_valid_sxkc_capsule(old_epoch, old_epoch - 1, caps.clone());
            assert_eq!(
                backwards.validate(),
                Err(SxkcError::RollbackEpoch {
                    old_epoch,
                    new_epoch: old_epoch - 1,
                })
            );
        }
    }

    // 2. Verifier anti-rollback anchor: any capsule with old_kernel_epoch < min_old_epoch is rejected.
    let mut rng = Rng::new(0xE0C4_0000_0003);
    for step in 1u64..=48 {
        let min_anchor = step * 10;
        let valid_cap = build_valid_sxkc_capsule(min_anchor, min_anchor + 1, caps.clone());
        let valid_wire = encode_kernel_capsule(&valid_cap).unwrap();
        assert!(decode_kernel_capsule_verified(
            &valid_wire,
            KernelArch::X86_64,
            min_anchor,
            &cap_sha,
        )
        .is_ok());

        let stale_old = rng.next_u64() % min_anchor;
        let stale_cap = build_valid_sxkc_capsule(stale_old, stale_old + 1, caps.clone());
        let stale_wire = encode_kernel_capsule(&stale_cap).unwrap();
        assert_eq!(
            decode_kernel_capsule_verified(&stale_wire, KernelArch::X86_64, min_anchor, &cap_sha),
            Err(SxkcError::StaleEpoch {
                found_old_epoch: stale_old,
                min_old_epoch: min_anchor,
            })
        );
    }
}

#[test]
fn invariant_sxsx_monotonic_schema_and_generation_epoch_enforcement() {
    use sxsx_capsule::{
        decode_capsule, encode_capsule, hash_capability_set, CapsuleError, GateError, GatePhase,
        QuiesceGate, ServerGeneration, SwapTarget, SxsxCapsule,
    };

    let cap_hash = hash_capability_set(&[0x11, 0x22, 0x33]);
    let active = ServerGeneration {
        service_id: 42,
        pd_id: 7,
        generation_epoch: 10,
        schema_ver: 5,
        capability_mask_hash: cap_hash,
        elf_digest: [0x11; 32],
    };

    // 1. Reader schema older than min_reader_schema_ver is refused.
    let mut cap = SxsxCapsule::new(42, 7, 10, 6, 4, cap_hash);
    cap.push_section(1, vec![1, 2, 3, 4]).unwrap();
    let wire = encode_capsule(&cap).unwrap();
    for old_reader in 0u32..4 {
        assert_eq!(
            decode_capsule(&wire, old_reader, &cap_hash),
            Err(CapsuleError::IncompatibleSchema {
                reader_ver: old_reader,
                min_required: 4,
            })
        );
    }
    assert!(decode_capsule(&wire, 4, &cap_hash).is_ok());

    // 2. QuiesceGate enforces exact active generation_epoch on exported capsule and advances monotonically.
    let mut gate = QuiesceGate::with_defaults(active);
    assert_eq!(gate.begin_quiesce(0).unwrap(), GatePhase::Quiesced);

    for bad_epoch in [0u64, 1, 9, 11, 99] {
        let stale_cap = SxsxCapsule::new(42, 7, bad_epoch, 5, 1, cap_hash);
        let stale_wire = encode_capsule(&stale_cap).unwrap();
        let target = SwapTarget {
            target_elf_digest: [0x22; 32],
            target_schema_ver: 5,
            target_capability_mask_hash: cap_hash,
        };
        assert_eq!(
            gate.begin_hydrate(stale_wire, target),
            Err(GateError::GenerationMismatch {
                expected: 10,
                actual: bad_epoch,
            })
        );
    }

    // Valid swap commits and strictly advances generation_epoch from 10 -> 11.
    let good_cap = SxsxCapsule::new(42, 7, 10, 5, 1, cap_hash);
    let good_wire = encode_capsule(&good_cap).unwrap();
    let target = SwapTarget {
        target_elf_digest: [0x22; 32],
        target_schema_ver: 5,
        target_capability_mask_hash: cap_hash,
    };
    gate.begin_hydrate(good_wire, target).unwrap();
    let replayed = gate.commit_swap_and_replay(true).unwrap();
    assert!(replayed.is_empty());
    assert_eq!(gate.active_generation().generation_epoch, 11);
}

// ============================================================================
// Invariant Group 3: Constant-Time SHA-256 Tamper Refusal (5 Wire Formats)
// ============================================================================

#[test]
fn invariant_sxsx_and_sxkc_single_bit_sha256_tamper_refusal() {
    use sxkc_kernel_capsule::{decode_kernel_capsule, encode_kernel_capsule, PreservedCapEntry};
    use sxsx_capsule::{decode_capsule, encode_capsule, hash_capability_set, SxsxCapsule};

    // SXSX exhaustive single-bit flip at every byte offset.
    let cap_hash = hash_capability_set(&[10, 20, 30, 40]);
    let mut sxsx = SxsxCapsule::new(77, 9, 3, 2, 1, cap_hash);
    sxsx.push_section(1, b"server-state-payload-alpha".to_vec())
        .unwrap();
    sxsx.push_section(2, b"open-handle-table-beta".to_vec())
        .unwrap();
    let sxsx_wire = encode_capsule(&sxsx).unwrap();
    assert!(decode_capsule(&sxsx_wire, 2, &cap_hash).is_ok());

    for byte_idx in 0..sxsx_wire.len() {
        let mut tampered = sxsx_wire.clone();
        tampered[byte_idx] ^= 1u8 << (byte_idx % 8);
        assert!(
            decode_capsule(&tampered, 2, &cap_hash).is_err(),
            "SXSX accepted 1-bit tamper at byte offset {byte_idx}"
        );
    }

    // SXKC exhaustive single-bit flip at every byte offset.
    let sxkc = build_valid_sxkc_capsule(
        5,
        6,
        vec![PreservedCapEntry {
            cap_id: 1,
            owner_pd: 1,
            target_pd: 2,
            rights_mask: 0x3F,
        }],
    );
    let sxkc_wire = encode_kernel_capsule(&sxkc).unwrap();
    assert!(decode_kernel_capsule(&sxkc_wire).is_ok());

    for byte_idx in 0..sxkc_wire.len() {
        let mut tampered = sxkc_wire.clone();
        tampered[byte_idx] ^= 1u8 << (byte_idx % 8);
        assert!(
            decode_kernel_capsule(&tampered).is_err(),
            "SXKC accepted 1-bit tamper at byte offset {byte_idx}"
        );
    }
}

#[test]
fn invariant_sxdm_sxmg_and_time_travel_single_bit_sha256_tamper_refusal() {
    use iommu_dma_preserve::{decode_dma_table, encode_dma_table};
    use time_travel_snapshot::{
        capability_digest_from_mask, TimeTravelError, TimeTravelRing,
    };
    use x9_server_migrate::{FrameKind, MigrationFrame};

    // 1. SXDM (IOMMU DMA Preservation Table) exhaustive 1-bit tamper refusal.
    let dma_table = build_valid_dma_table();
    let sxdm_wire = encode_dma_table(&dma_table).unwrap();
    assert!(decode_dma_table(&sxdm_wire).is_ok());
    for byte_idx in 0..sxdm_wire.len() {
        let mut tampered = sxdm_wire.clone();
        tampered[byte_idx] ^= 1u8 << (byte_idx % 8);
        assert!(
            decode_dma_table(&tampered).is_err(),
            "SXDM accepted 1-bit tamper at byte offset {byte_idx}"
        );
    }

    // 2. SXMG (X9 MigrationFrame) exhaustive 1-bit tamper refusal.
    let frame = MigrationFrame {
        kind: FrameKind::PreCopyDelta,
        session_id: 9001,
        src_node_id: 1,
        dst_node_id: 2,
        nonce: 0xDEAD_BEEF_1234_5678,
        sequence: 17,
        payload: b"dirty-page-delta-payload-0123456789abcdef".to_vec(),
    };
    let sxmg_wire = frame.encode().unwrap();
    assert!(MigrationFrame::decode(&sxmg_wire).is_ok());
    for byte_idx in 0..sxmg_wire.len() {
        let mut tampered = sxmg_wire.clone();
        tampered[byte_idx] ^= 1u8 << (byte_idx % 8);
        assert!(
            MigrationFrame::decode(&tampered).is_err(),
            "SXMG accepted 1-bit tamper at byte offset {byte_idx}"
        );
    }

    // 3. TimeTravelRing snapshot integrity verification refuses any 1-bit payload or digest tamper.
    let cap_digest = capability_digest_from_mask(0x00FF, b"sexfiles");
    let mut ring = TimeTravelRing::new("sexfiles", 1024 * 1024).unwrap();
    let snap = ring
        .capture_snapshot(1, 100, b"btree-root-checkpoint-v1".to_vec(), cap_digest, "cp1")
        .unwrap()
        .clone();
    assert!(snap.verify_integrity().is_ok());
    assert!(ring.verify_all_integrity().is_ok());

    for byte_idx in 0..snap.state_bytes.len() {
        let mut tampered_snap = snap.clone();
        tampered_snap.state_bytes[byte_idx] ^= 1u8 << (byte_idx % 8);
        assert!(matches!(
            tampered_snap.verify_integrity(),
            Err(TimeTravelError::IntegrityMismatch { .. })
        ));
    }
    for digest_idx in 0..snap.payload_sha256.len() {
        let mut tampered_snap = snap.clone();
        tampered_snap.payload_sha256[digest_idx] ^= 0x01;
        assert!(matches!(
            tampered_snap.verify_integrity(),
            Err(TimeTravelError::IntegrityMismatch { .. })
        ));
    }
}

// ============================================================================
// Invariant Group 4: IOMMU Cross-PD DMA & Reserved Kernel/SXKC Isolation
// ============================================================================

#[test]
fn invariant_iommu_zero_writable_cross_pd_dma_overlap() {
    use iommu_dma_preserve::{
        validate_dma_table, DmaMapping, DmaPermissions, DmaPreserveError, PAGE_SIZE_4K,
    };

    let mut rng = Rng::new(0x10AA_0004_55AA_1234);
    let all_perms = [
        DmaPermissions::ReadOnly,
        DmaPermissions::WriteOnly,
        DmaPermissions::ReadWrite,
        DmaPermissions::SharedReadOnly,
    ];

    let mut rejected = 0usize;
    let mut shared_ro_allowed = 0usize;

    for iter in 0..128usize {
        let p_a = all_perms[iter % all_perms.len()];
        let p_b = all_perms[(iter / all_perms.len()) % all_perms.len()];

        let base_pages = 0x40000u64 + ((rng.next_u64() % 256) * 16);
        let base_pa = base_pages * PAGE_SIZE_4K;
        let offset_pages = rng.next_u64() % 4; // guarantees overlap with 4-page region A

        let mut table = build_valid_dma_table();
        table.domains[0].mappings = vec![DmaMapping {
            iova: 0x5000_0000,
            phys_addr: base_pa,
            size_bytes: 4 * PAGE_SIZE_4K,
            permissions: p_a,
            pinned: true,
        }];
        table.domains[1].mappings = vec![DmaMapping {
            iova: 0x6000_0000,
            phys_addr: base_pa + offset_pages * PAGE_SIZE_4K,
            size_bytes: 2 * PAGE_SIZE_4K,
            permissions: p_b,
            pinned: true,
        }];

        let res = validate_dma_table(&table);
        if p_a.is_shared_read_only() && p_b.is_shared_read_only() {
            assert!(
                res.is_ok(),
                "SharedReadOnly+SharedReadOnly overlap should be permitted, got {res:?}"
            );
            shared_ro_allowed += 1;
        } else {
            assert!(
                matches!(res, Err(DmaPreserveError::CrossPdDmaOverlap { .. })),
                "Expected CrossPdDmaOverlap for ({p_a:?}, {p_b:?}), got {res:?}"
            );
            rejected += 1;
        }
    }

    assert!(rejected >= 120);
    assert!(shared_ro_allowed >= 8);
}

#[test]
fn invariant_iommu_zero_dma_overlap_with_kernel_and_sxkc_reserved_phys() {
    use iommu_dma_preserve::{
        validate_dma_table, DmaMapping, DmaPermissions, DmaPreserveError, ReservedPhysRange,
        ReservedRangeKind, PAGE_SIZE_4K,
    };

    let kinds = [
        ReservedRangeKind::KernelImage,
        ReservedRangeKind::KernelHeap,
        ReservedRangeKind::SxkcCapsule,
        ReservedRangeKind::BootTrampoline,
        ReservedRangeKind::AcpiFirmware,
    ];
    let perms = [
        DmaPermissions::ReadOnly,
        DmaPermissions::WriteOnly,
        DmaPermissions::ReadWrite,
        DmaPermissions::SharedReadOnly,
    ];

    for (idx, &kind) in kinds.iter().enumerate() {
        let reserved_start = 0x0400_0000 + (idx as u64) * 0x0010_0000;
        let reserved_len = 8 * PAGE_SIZE_4K;

        // Test overlap at leading edge, interior page, and trailing edge across every DmaPermissions.
        let probe_starts = [
            reserved_start - PAGE_SIZE_4K,         // straddles start
            reserved_start,                        // exact start
            reserved_start + 3 * PAGE_SIZE_4K,     // interior
            reserved_start + 7 * PAGE_SIZE_4K,     // last reserved page
        ];

        for &perm in &perms {
            for &dma_pa in &probe_starts {
                let mut table = build_valid_dma_table();
                table
                    .reserved_ranges
                    .push(ReservedPhysRange::new(reserved_start, reserved_len, kind));
                table.domains[0].mappings.push(DmaMapping {
                    iova: 0x7000_0000,
                    phys_addr: dma_pa,
                    size_bytes: 2 * PAGE_SIZE_4K,
                    permissions: perm,
                    pinned: true,
                });

                let err = validate_dma_table(&table).unwrap_err();
                assert!(
                    matches!(err, DmaPreserveError::DmaIntoReservedMemory { .. }),
                    "Expected DmaIntoReservedMemory for kind={kind:?}, perm={perm:?}, pa={dma_pa:#x}, got {err:?}"
                );
            }
        }
    }
}

// ============================================================================
// Invariant Group 5: `< 4 ms` Quiesce & Instant Rollback SLA + Reverse-Topo
// ============================================================================

#[test]
fn invariant_quiesce_coordinator_4ms_sla_and_reverse_topological_rollback() {
    use quiesce_coordinator::{
        HotswapCoordinator, HotswapFailure, HotswapTransaction, ServerNode, ServerSwapTarget,
        SimulatedFault, SimulatedHotswapBackend, TransactionOutcome, DEFAULT_QUIESCE_BUDGET_US,
    };

    assert_eq!(DEFAULT_QUIESCE_BUDGET_US, 4_000);

    // Build a 4-server diamond DAG: collar -> {sexfiles, sexnet} -> sexshell
    let make_coord = || {
        let mut c = HotswapCoordinator::new();
        c.register_server(ServerNode::new("collar", vec![], 1, [1; 32], 12, vec![1, 2]))
            .unwrap();
        c.register_server(ServerNode::new(
            "sexfiles",
            vec!["collar".into()],
            1,
            [2; 32],
            25,
            vec![3, 4],
        ))
        .unwrap();
        c.register_server(ServerNode::new(
            "sexnet",
            vec!["collar".into()],
            1,
            [3; 32],
            18,
            vec![5, 6],
        ))
        .unwrap();
        c.register_server(ServerNode::new(
            "sexshell",
            vec!["sexfiles".into(), "sexnet".into()],
            1,
            [4; 32],
            40,
            vec![7, 8],
        ))
        .unwrap();
        c
    };

    let make_tx = |tx_id: u64| {
        HotswapTransaction::new(tx_id)
            .add_target(ServerSwapTarget::new("sexshell", 2, [14; 32]))
            .add_target(ServerSwapTarget::new("sexnet", 2, [13; 32]))
            .add_target(ServerSwapTarget::new("sexfiles", 2, [12; 32]))
            .add_target(ServerSwapTarget::new("collar", 2, [11; 32]))
    };

    // 1. Healthy swap within < 4 ms quiesce budget commits in topological order.
    {
        let mut coord = make_coord();
        let mut backend = SimulatedHotswapBackend::new();
        for s in ["collar", "sexfiles", "sexnet", "sexshell"] {
            backend.set_quiesce_us(s, 950);
        }
        let outcome = coord.execute_transaction(&make_tx(1), &mut backend).unwrap();
        assert!(outcome.is_committed());
        assert!(!outcome.reboot_required());
        assert_eq!(outcome.total_dropped_clients(), 0);
        if let TransactionOutcome::Committed {
            execution_order,
            max_server_quiesce_us,
            ..
        } = outcome
        {
            assert_eq!(execution_order[0], "collar");
            assert_eq!(execution_order[3], "sexshell");
            assert!(max_server_quiesce_us < DEFAULT_QUIESCE_BUDGET_US);
        }
    }

    // 2. Quiesce exceeding 4,000 us on final node triggers exact reverse-topological rollback.
    {
        let mut coord = make_coord();
        let mut backend = SimulatedHotswapBackend::new();
        backend.set_quiesce_us("collar", 500);
        backend.set_quiesce_us("sexfiles", 600);
        backend.set_quiesce_us("sexnet", 700);
        backend.set_quiesce_us("sexshell", DEFAULT_QUIESCE_BUDGET_US); // == 4,000 us violates strict < 4 ms

        let outcome = coord.execute_transaction(&make_tx(2), &mut backend).unwrap();
        assert!(outcome.is_rolled_back());
        assert!(!outcome.reboot_required());
        assert_eq!(outcome.total_dropped_clients(), 0);

        if let TransactionOutcome::RolledBack {
            failed_server,
            failure,
            attempted_order,
            rollback_order,
            rolled_back_count,
            ..
        } = outcome
        {
            assert_eq!(failed_server, "sexshell");
            assert!(matches!(failure, HotswapFailure::QuiesceBudgetExceeded { .. }));
            assert_eq!(rolled_back_count, 3);
            let mut expected_rev: Vec<String> = attempted_order[..3].to_vec();
            expected_rev.reverse();
            assert_eq!(rollback_order, expected_rev);
        }
        // All servers restored to generation 1.
        for s in ["collar", "sexfiles", "sexnet", "sexshell"] {
            assert_eq!(coord.server(s).unwrap().generation, 1);
            assert!(!coord.server(s).unwrap().quiesced);
        }
    }

    // 3. Canary failure on leaf server triggers exact reverse-topological rollback with zero dropped clients.
    {
        use quiesce_coordinator::{CanarySample, DEFAULT_REQUIRED_INVARIANTS};
        let mut coord = make_coord();
        let mut backend = SimulatedHotswapBackend::new();
        backend.inject_fault(
            "sexshell",
            SimulatedFault::CanarySampleOverride(CanarySample {
                latency_us: 9_500,
                observed_clients: 40,
                passed_invariants_mask: DEFAULT_REQUIRED_INVARIANTS,
            }),
        );
        let outcome = coord.execute_transaction(&make_tx(3), &mut backend).unwrap();
        assert!(outcome.is_rolled_back());
        assert!(!outcome.reboot_required());
        assert_eq!(outcome.total_dropped_clients(), 0);
        if let TransactionOutcome::RolledBack {
            rolled_back_count,
            attempted_order,
            rollback_order,
            ..
        } = outcome
        {
            assert_eq!(rolled_back_count, 4);
            let mut expected_rev = attempted_order;
            expected_rev.reverse();
            assert_eq!(rollback_order, expected_rev);
        }
    }
}

#[test]
fn invariant_shadow_canary_instant_rollback_4ms_budget_and_zero_fault_gate() {
    use shadow_canary::{
        CanaryBaseline, CanaryPolicy, CanarySample, CanaryVerdict, ShadowCanaryRunner,
        INSTANT_ROLLBACK_BUDGET_US,
    };

    assert_eq!(INSTANT_ROLLBACK_BUDGET_US, 4_000);

    let baseline = CanaryBaseline {
        prev_generation: 4,
        canary_generation: 5,
        baseline_p99_us: 1_000,
        baseline_rss_bytes: 10 * 1024 * 1024,
        soak_start_ms: 1_000,
    };

    // 1. Any single fault triggers immediate RollbackFaultSpike with <= 4ms rollback directive.
    {
        let mut runner = ShadowCanaryRunner::new(CanaryPolicy::default(), baseline).unwrap();
        let verdict = runner.record_sample(CanarySample {
            timestamp_ms: 1_010,
            latency_us: 800,
            faults: 1,
            rss_bytes: 10 * 1024 * 1024,
            invariants_ok: true,
        });
        assert_eq!(verdict, CanaryVerdict::RollbackFaultSpike);
        let dir = runner.rollback_directive().unwrap();
        assert_eq!(dir.restore_generation, 4);
        assert_eq!(dir.aborted_generation, 5);
        assert!(dir.rollback_budget_us <= INSTANT_ROLLBACK_BUDGET_US);
    }

    // 2. Shadow payload divergence triggers immediate RollbackInvariantViolation.
    {
        let mut runner = ShadowCanaryRunner::new(CanaryPolicy::default(), baseline).unwrap();
        let verdict = runner.record_shadow_payloads(1, b"ok-v1", b"divergent-v2", 500, 520);
        assert_eq!(verdict, CanaryVerdict::RollbackInvariantViolation);
        let dir = runner.rollback_directive().unwrap();
        assert!(dir.rollback_budget_us <= INSTANT_ROLLBACK_BUDGET_US);
    }

    // 3. p99 latency regression beyond budget triggers RollbackLatencyRegression.
    {
        let mut runner = ShadowCanaryRunner::new(CanaryPolicy::default(), baseline).unwrap();
        let mut final_verdict = CanaryVerdict::Soaking;
        for i in 0u64..32 {
            final_verdict = runner.record_sample(CanarySample {
                timestamp_ms: 1_000 + i * 5,
                latency_us: 4_500, // > DEFAULT_MAX_P99_US (4_000)
                faults: 0,
                rss_bytes: 10 * 1024 * 1024,
                invariants_ok: true,
            });
            if final_verdict.is_rollback() {
                break;
            }
        }
        assert_eq!(final_verdict, CanaryVerdict::RollbackLatencyRegression);
        assert!(runner.rollback_directive().unwrap().rollback_budget_us <= INSTANT_ROLLBACK_BUDGET_US);
    }
}

// ============================================================================
// Invariant Group 6: `< 50 ms` SMP Handoff Budget & Collision-Free Relocation
// ============================================================================

#[test]
fn invariant_kernel_handoff_50ms_budget_and_smp_park_ordering() {
    use kernel_handoff_plan::{
        ElfLoadSegment, HandoffError, HandoffPhase, HandoffStateMachine, KernelHandoffPlanner,
        PhysRegion, ProtectedRegionKind, SmpRendezvous, DEFAULT_HANDOFF_BUDGET_US, PF_R, PF_X,
    };

    assert_eq!(DEFAULT_HANDOFF_BUDGET_US, 50_000);

    let make_planner = || {
        let mut p = KernelHandoffPlanner::new(0x0200_0000, 0x0008_0000, 0x0100_0000);
        p.add_protected_region(
            PhysRegion::new(0x0100_0000, 0x0004_0000, ProtectedRegionKind::SxkcCapsule, "sxkc")
                .unwrap(),
        );
        p.add_load_segment(ElfLoadSegment {
            segment_index: 0,
            scratch_phys: 0x0400_0000,
            dest_phys: 0x0200_0000,
            file_size: 0x0002_0000,
            mem_size: 0x0003_0000,
            flags: PF_R | PF_X,
        });
        p
    };

    // 1. Strict phase ordering: cannot park SMP before planning/staging pages.
    {
        let mut sm = HandoffStateMachine::new();
        sm.begin_validating_elf(0).unwrap();
        let smp = SmpRendezvous::new(0x0F, 0, 5_000).unwrap();
        assert!(matches!(
            sm.begin_parking_smp(smp, 100),
            Err(HandoffError::InvalidPhaseTransition { .. })
        ));
    }

    // 2. Full valid handoff within < 50 ms budget succeeds.
    {
        let mut sm = HandoffStateMachine::new();
        sm.begin_validating_elf(0).unwrap();
        sm.plan_and_stage_pages(&make_planner(), 2_000).unwrap();
        let smp = SmpRendezvous::new(0x0F, 0, 5_000).unwrap();
        sm.begin_parking_smp(smp, 5_000).unwrap();

        // Cannot export SXKC while secondary cores are still unparked.
        assert!(sm.begin_exporting_sxkc(6_000).is_err());

        for core in 1u8..4 {
            sm.acknowledge_smp_core(core, 6_000 + u64::from(core) * 100)
                .unwrap();
        }
        assert!(sm.poll_smp_park(7_000).unwrap());
        sm.begin_exporting_sxkc(12_000).unwrap();
        sm.begin_jumping_trampoline(20_000).unwrap();
        sm.complete_hydrated(35_000).unwrap();
        assert_eq!(sm.phase(), HandoffPhase::Hydrated);
        assert!(sm.total_elapsed_us() <= DEFAULT_HANDOFF_BUDGET_US);
    }

    // 3. Exceeding the 50,000 us total handoff budget aborts cleanly.
    {
        let mut sm = HandoffStateMachine::new();
        sm.begin_validating_elf(0).unwrap();
        sm.plan_and_stage_pages(&make_planner(), 10_000).unwrap();
        let smp = SmpRendezvous::new(0x03, 0, 5_000).unwrap();
        sm.begin_parking_smp(smp, 20_000).unwrap();
        sm.acknowledge_smp_core(1, 21_000).unwrap();
        assert!(sm.poll_smp_park(22_000).unwrap());
        sm.begin_exporting_sxkc(45_000).unwrap();
        let err = sm.begin_jumping_trampoline(50_001).unwrap_err();
        assert!(matches!(err, HandoffError::BudgetExceeded { .. }));
        assert_eq!(sm.phase(), HandoffPhase::Aborted);
    }

    // 4. Secondary core park timeout aborts and unparks already-parked cores.
    {
        let mut sm = HandoffStateMachine::new();
        sm.begin_validating_elf(0).unwrap();
        sm.plan_and_stage_pages(&make_planner(), 1_000).unwrap();
        let smp = SmpRendezvous::new(0x0F, 0, 2_000).unwrap();
        sm.begin_parking_smp(smp, 2_000).unwrap();
        sm.acknowledge_smp_core(1, 2_500).unwrap();
        let err = sm.poll_smp_park(4_500).unwrap_err();
        assert!(matches!(err, HandoffError::SmpParkTimeout { .. }));
        assert_eq!(sm.phase(), HandoffPhase::Aborted);
        assert!(sm.smp_rendezvous().unwrap().unpark_dispatched());
    }
}

#[test]
fn invariant_kernel_handoff_collision_free_relocation_never_clobbers_protected() {
    use kernel_handoff_plan::{
        ranges_overlap, ElfLoadSegment, HandoffError, KernelHandoffPlanner, PhysRegion,
        ProtectedRegionKind, PAGE_SIZE, PF_R, PF_W, PF_X,
    };

    // Protected regions: SXKC, DMA buffer, Active Framebuffer, Trampoline.
    let protected = vec![
        PhysRegion::new(0x0100_0000, 0x0008_0000, ProtectedRegionKind::SxkcCapsule, "sxkc")
            .unwrap(),
        PhysRegion::new(0x0180_0000, 0x0010_0000, ProtectedRegionKind::DmaBuffer, "dma")
            .unwrap(),
        PhysRegion::new(
            0x0200_0000,
            0x0040_0000,
            ProtectedRegionKind::ActiveFramebuffer,
            "fb0",
        )
        .unwrap(),
        PhysRegion::new(
            0x0008_0000,
            PAGE_SIZE,
            ProtectedRegionKind::TrampolineCode,
            "tramp",
        )
        .unwrap(),
    ];

    // 1. Overlapping scratch/dest cycle resolved via bounce pool without touching any protected region.
    {
        let mut planner = KernelHandoffPlanner::new(0x0300_0000, 0x0008_0000, 0x0100_0000);
        for r in &protected {
            planner.add_protected_region(r.clone());
        }
        planner.set_bounce_pool(0x0800_0000, 0x0020_0000).unwrap();

        // Cycle: seg0 scratch == seg1 dest, seg1 scratch == seg0 dest.
        planner.add_load_segment(ElfLoadSegment {
            segment_index: 0,
            scratch_phys: 0x0300_0000,
            dest_phys: 0x0310_0000,
            file_size: 0x0004_0000,
            mem_size: 0x0004_0000,
            flags: PF_R | PF_X,
        });
        planner.add_load_segment(ElfLoadSegment {
            segment_index: 1,
            scratch_phys: 0x0310_0000,
            dest_phys: 0x0300_0000,
            file_size: 0x0004_0000,
            mem_size: 0x0005_0000,
            flags: PF_R | PF_W,
        });

        let plan = planner.plan().unwrap();
        assert!(plan.moves.iter().any(|m| m.is_bounce));
        for mv in &plan.moves {
            let write_end = mv.dest_phys + mv.copy_len + mv.zero_fill_len;
            for r in &protected {
                assert!(
                    !ranges_overlap(mv.dest_phys, write_end, r.start, r.end()),
                    "Move overlapped protected region {}",
                    r.label
                );
            }
        }
    }

    // 2. Any segment whose destination overlaps ANY protected region is strictly refused.
    for r in &protected {
        let mut planner = KernelHandoffPlanner::new(0x0300_0000, 0x0008_0000, 0x0100_0000);
        for pr in &protected {
            planner.add_protected_region(pr.clone());
        }
        planner.add_load_segment(ElfLoadSegment {
            segment_index: 0,
            scratch_phys: 0x0500_0000,
            dest_phys: r.start,
            file_size: PAGE_SIZE,
            mem_size: PAGE_SIZE,
            flags: PF_R | PF_X,
        });
        assert!(matches!(
            planner.plan(),
            Err(HandoffError::ProtectedRegionOverlap { .. })
        ));
    }
}

// ============================================================================
// Invariant Group 7: Filter Capability Non-Amplification & Fail-Closed Retention
// ============================================================================

#[test]
fn invariant_live_filter_graft_strict_capability_non_amplification() {
    use live_filter_graft::{
        FailPolicy, FilterBehavior, FilterError, FilterKind, FilterPipeline, LiveFilter,
    };

    let mut rng = Rng::new(0xF117_E400_0007);

    for round in 0u64..128 {
        let channel_rights = (rng.next_u64() & 0x3F) | 1; // subset of 6 capability bits, at least bit 0
        let mut pipeline = FilterPipeline::new(100 + round, 1, 2, channel_rights, 2_000);

        // Any requested mask with at least one bit outside channel_rights must be refused.
        let extra_bit = 1u64 << ((rng.next_u32() % 64) as u64);
        let req_mask = channel_rights | extra_bit;
        let epoch_before = pipeline.epoch();

        let filter = LiveFilter::new(
            1,
            FilterKind::PacketInspector,
            req_mask,
            100,
            FailPolicy::FailClosedDeny,
            1,
            FilterBehavior::InspectOnly,
        );

        if (req_mask & !channel_rights) != 0 {
            assert!(matches!(
                pipeline.graft_filter(0, filter, channel_rights),
                Err(FilterError::CapabilityAmplification { .. })
            ));
            assert_eq!(pipeline.len(), 0);
            assert_eq!(pipeline.epoch(), epoch_before);
        } else {
            assert!(pipeline.graft_filter(0, filter, channel_rights).is_ok());
            assert_eq!(pipeline.len(), 1);
            // Attempt hotswap with escalated rights on the grafted filter: must also refuse.
            let escalated = LiveFilter::new(
                1,
                FilterKind::PacketInspector,
                !channel_rights | channel_rights,
                100,
                FailPolicy::FailClosedDeny,
                2,
                FilterBehavior::InspectOnly,
            );
            assert!(matches!(
                pipeline.hotswap_filter(escalated, channel_rights),
                Err(FilterError::CapabilityAmplification { .. })
            ));
        }
    }
}

#[test]
fn invariant_live_filter_fail_closed_security_retention_and_chain_continuity() {
    use live_filter_graft::{
        rights::{DENY_MESSAGE, EMIT_AUDIT, READ_PAYLOAD, WRITE_PAYLOAD},
        FailPolicy, FilterBehavior, FilterKind, FilterPipeline, LiveFilter, MessageVerdict,
    };

    let channel_rights = READ_PAYLOAD | WRITE_PAYLOAD | DENY_MESSAGE | EMIT_AUDIT;
    let mut pipeline = FilterPipeline::new(500, 10, 20, channel_rights, 1_000);
    assert!(pipeline.verify_chain_continuity());

    // Graft a FailOpen audit tap and a FailClosed security packet inspector that faults.
    let audit_tap = LiveFilter::new(
        1,
        FilterKind::AuditTap,
        READ_PAYLOAD | EMIT_AUDIT,
        50,
        FailPolicy::FailOpenBypass,
        1,
        FilterBehavior::InjectFault { fault_code: 404 },
    );
    let sec_inspector = LiveFilter::new(
        2,
        FilterKind::PacketInspector,
        READ_PAYLOAD | DENY_MESSAGE,
        100,
        FailPolicy::FailClosedDeny,
        1,
        FilterBehavior::InjectFault { fault_code: 999 },
    );

    pipeline.graft_filter(0, audit_tap, channel_rights).unwrap();
    pipeline.graft_filter(1, sec_inspector, channel_rights).unwrap();
    assert!(pipeline.verify_chain_continuity());
    assert_eq!(pipeline.len(), 2);

    // Process message: audit_tap auto-prunes (FailOpen), sec_inspector denies fail-closed AND stays attached.
    let verdict = pipeline.process_message(b"sensitive-ipc-frame");
    assert!(matches!(
        verdict,
        MessageVerdict::FaultDenied {
            by_filter_id: 2,
            fault_code: 999,
            ..
        }
    ));
    assert_eq!(pipeline.auto_prune_count(), 1);
    assert!(pipeline.get_filter(1).is_none(), "FailOpen tap should auto-prune");
    assert!(
        pipeline.get_filter(2).is_some(),
        "FailClosed security filter MUST be retained after fault"
    );
    assert!(pipeline.verify_chain_continuity());

    // Subsequent messages continue to be denied fail-closed (never bypassed).
    for _ in 0..8 {
        let v = pipeline.process_message(b"retry-bypass-attempt");
        assert!(matches!(
            v,
            MessageVerdict::FaultDenied { by_filter_id: 2, .. }
        ));
    }
    assert!(pipeline.get_filter(2).is_some());
    assert!(pipeline.verify_chain_continuity());
}

// ============================================================================
// Invariant Group 8: Per-App Virtual View Attenuation & Path Escape Refusal
// ============================================================================

#[test]
fn invariant_per_app_virtual_view_monotonic_child_attenuation() {
    use per_app_virtual_view::{
        AppPdId, ClipboardScope, Ipv4Cidr, MediaViewBounds, MountAccess, MountEntry, NetDirection,
        NetProtocol, NetRule, NetViewPolicy, VfsOverlayView, ViewError, VirtualViewRegistry,
    };

    let mut reg = VirtualViewRegistry::new();
    let parent_id = AppPdId::new(100);

    let mut parent_vfs = VfsOverlayView::new();
    parent_vfs
        .add_mount(MountEntry::new("/app", 1, MountAccess::ReadOnly, 0).unwrap())
        .unwrap();
    parent_vfs
        .add_mount(MountEntry::new("/tmp", 2, MountAccess::CopyOnWrite, 65_536).unwrap())
        .unwrap();

    let mut parent_net = NetViewPolicy::filtered(false);
    parent_net
        .add_rule(
            NetRule::new(
                NetDirection::Egress,
                NetProtocol::Tcp,
                Ipv4Cidr::new([10, 0, 0, 0], 16).unwrap(),
                443,
                443,
            )
            .unwrap(),
        )
        .unwrap();

    let parent_media = MediaViewBounds {
        max_surface_width: 1920,
        max_surface_height: 1080,
        max_surfaces: 4,
        allow_screen_capture: false,
        allow_mic_capture: false,
        allow_audio_playback: true,
        clipboard: ClipboardScope::ReadOnlyHost,
    };

    reg.register_view(parent_id, parent_vfs.clone(), parent_net.clone(), parent_media)
        .unwrap();

    // 1. Escalation: widening /app from ReadOnly -> CopyOnWrite must fail.
    {
        let mut bad_vfs = VfsOverlayView::new();
        bad_vfs
            .add_mount(MountEntry::new("/app", 1, MountAccess::CopyOnWrite, 4096).unwrap())
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                bad_vfs,
                parent_net.clone(),
                parent_media,
            ),
            Err(ViewError::EscalationDenied)
        );
    }

    // 2. Escalation: widening network CIDR from /16 -> /8 must fail.
    {
        let mut bad_net = NetViewPolicy::filtered(false);
        bad_net
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 0, 0, 0], 8).unwrap(),
                    443,
                    443,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(102),
                parent_vfs.clone(),
                bad_net,
                parent_media,
            ),
            Err(ViewError::EscalationDenied)
        );
    }

    // 3. Escalation: enabling screen capture, mic capture, wider clipboard, or larger display must fail.
    let bad_medias = [
        MediaViewBounds {
            allow_screen_capture: true,
            ..parent_media
        },
        MediaViewBounds {
            allow_mic_capture: true,
            ..parent_media
        },
        MediaViewBounds {
            clipboard: ClipboardScope::ReadWriteHost,
            ..parent_media
        },
        MediaViewBounds {
            max_surface_width: 3840,
            ..parent_media
        },
        MediaViewBounds {
            max_surfaces: 5,
            ..parent_media
        },
    ];
    for (idx, bad_media) in bad_medias.into_iter().enumerate() {
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(110 + idx as u64),
                parent_vfs.clone(),
                parent_net.clone(),
                bad_media,
            ),
            Err(ViewError::EscalationDenied)
        );
    }

    // 4. Strictly attenuated child succeeds, and cascading parent revoke revokes child too.
    let mut child_vfs = VfsOverlayView::new();
    child_vfs
        .add_mount(MountEntry::new("/app", 1, MountAccess::ReadOnly, 0).unwrap())
        .unwrap();
    let child_net = NetViewPolicy::offline_airgap();
    let child_media = MediaViewBounds::fail_closed(1280, 720, 2);

    let child_id = AppPdId::new(200);
    reg.derive_child_view(parent_id, child_id, child_vfs, child_net, child_media)
        .unwrap();
    assert_eq!(reg.active_view_count(), 2);

    let revoked = reg.revoke_view(parent_id, true).unwrap();
    assert_eq!(revoked, 2);
    assert_eq!(reg.active_view_count(), 0);
}

#[test]
fn invariant_per_app_virtual_view_path_traversal_and_nul_escape_refusal() {
    use per_app_virtual_view::{
        normalize_virtual_path, AppPdId, MediaViewBounds, MountAccess, MountEntry, NetViewPolicy,
        VfsOverlayView, ViewError, VirtualViewRegistry,
    };

    let mut reg = VirtualViewRegistry::new();
    reg.seed_base_file(1, "secret.txt", b"top-secret".to_vec())
        .unwrap();

    let mut vfs = VfsOverlayView::new();
    vfs.add_mount(MountEntry::new("/sandbox", 1, MountAccess::CopyOnWrite, 65_536).unwrap())
        .unwrap();
    let app = AppPdId::new(42);
    reg.register_view(
        app,
        vfs,
        NetViewPolicy::offline_airgap(),
        MediaViewBounds::fail_closed(800, 600, 1),
    )
    .unwrap();

    let malicious_paths = [
        "",
        "relative/path.txt",
        "..",
        "/..",
        "/sandbox/..",
        "/sandbox/../etc/passwd",
        "/sandbox/a/b/../../secret.txt",
        "/sandbox/file\0.txt",
        "/sandbox/\0",
        "/\0/sandbox/secret.txt",
        "/sandbox/dir/..\0/x",
    ];

    for bad in malicious_paths {
        assert_eq!(
            normalize_virtual_path(bad),
            Err(ViewError::PathEscapeDenied),
            "normalize_virtual_path unexpectedly accepted {bad:?}"
        );
        assert!(
            reg.vfs_read(app, bad).is_err(),
            "vfs_read unexpectedly accepted {bad:?}"
        );
        assert!(
            reg.vfs_write(app, bad, vec![1, 2, 3]).is_err(),
            "vfs_write unexpectedly accepted {bad:?}"
        );
        assert!(
            reg.vfs_delete(app, bad).is_err(),
            "vfs_delete unexpectedly accepted {bad:?}"
        );
    }

    // Valid jailed read still works cleanly.
    assert_eq!(reg.vfs_read(app, "/sandbox/secret.txt").unwrap(), b"top-secret");
    assert!(reg.telemetry().path_escapes_denied > 0);
}

// ============================================================================
// Invariant Group 9: Shadow A/B Driver Zero External Side-Effect Isolation
// ============================================================================

#[test]
fn invariant_shadow_ab_driver_zero_external_side_effect_isolation() {
    use shadow_ab_driver::{
        DriverInstance, DriverResponse, DriverRole, MirrorOutcome, MirroredRequest,
        ShadowAbConfig, ShadowAbRunner, ShadowAbState, ShadowPolicy, SideEffectAttempt,
        SideEffectKind,
    };

    let kinds = [
        SideEffectKind::MmioWrite,
        SideEffectKind::DmaCommit,
        SideEffectKind::DiskWrite,
        SideEffectKind::ExternalCommit,
    ];

    for (idx, &kind) in kinds.iter().enumerate() {
        let primary = DriverInstance::new(1, 1, "nvme-v1", 0x1001, DriverRole::Primary);
        let shadow = DriverInstance::new(2, 2, "nvme-v2", 0x1002, DriverRole::Shadow);
        let cfg = ShadowAbConfig {
            min_requests: 8,
            max_p99_ratio_bps: 11_500,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(primary, cfg).unwrap();
        runner.graft_shadow(shadow).unwrap();

        // Mirror 10 clean requests: virtual sink captures outputs with 0 external commits.
        for req_id in 1u64..=10 {
            let req = MirroredRequest {
                request_id: req_id,
                opcode: 1,
                payload_len: 64,
                timestamp_us: req_id * 100,
            };
            let p_resp = DriverResponse::clean(0, [0xAA; 32], 50, 64);
            let s_resp = DriverResponse::clean(0, [0xAA; 32], 52, 64);
            let expected = if req_id < cfg.min_requests {
                MirrorOutcome::Matched
            } else {
                MirrorOutcome::ReadyToPromote
            };
            assert_eq!(runner.mirror_request(req, p_resp, s_resp).unwrap(), expected);
            assert_eq!(runner.virtual_sink().external_commits(), 0);
        }

        // Inject a forbidden external side effect from the shadow driver.
        let attempt = SideEffectAttempt {
            request_id: 11,
            kind,
            target_addr: 0xFE00_0000 + (idx as u64) * 0x1000,
            len: 4,
            timestamp_us: 1_100,
        };
        let req = MirroredRequest {
            request_id: 11,
            opcode: 2,
            payload_len: 64,
            timestamp_us: 1_100,
        };
        let p_resp = DriverResponse::clean(0, [0xBB; 32], 50, 64);
        let s_resp = DriverResponse::clean(0, [0xBB; 32], 52, 64).with_side_effect(attempt);

        let outcome = runner.mirror_request(req, p_resp, s_resp).unwrap();
        assert_eq!(
            outcome,
            MirrorOutcome::PruneShadowSideEffectViolation(attempt)
        );
        assert_eq!(
            runner.state(),
            ShadowAbState::PrunedSideEffectViolation
        );
        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert_eq!(runner.virtual_sink().blocked_side_effects(), 1);
        assert_eq!(runner.side_effect_violations(), 1);
        assert!(runner.promote_shadow().is_err());
    }
}

// ============================================================================
// Invariant Group 10: O(1) Capability Membrane Subtree Revocation & Stale Gen
// ============================================================================

#[test]
fn invariant_capability_membrane_o1_subtree_revocation_and_stale_gen_refusal() {
    use capability_membrane::{
        MembraneError, MembraneRegistry, ObjectId, MAX_MEMBRANE_DEPTH, RIGHT_ALL, RIGHT_EXEC,
        RIGHT_GRANT, RIGHT_MAP, RIGHT_READ, RIGHT_SEND, RIGHT_WRITE,
    };

    let mut reg = MembraneRegistry::new();
    let root = reg
        .create_root_membrane(RIGHT_READ | RIGHT_WRITE | RIGHT_SEND | RIGHT_GRANT)
        .unwrap();
    reg.verify_invariants().unwrap();

    // 1. Strict monotonic rights attenuation across MAX_MEMBRANE_DEPTH levels.
    let mut chain = vec![root];
    let mut cur_rights = RIGHT_READ | RIGHT_WRITE | RIGHT_SEND | RIGHT_GRANT;
    for depth in 1..=MAX_MEMBRANE_DEPTH {
        // Attempting to escalate with RIGHT_EXEC or RIGHT_MAP must always be refused.
        assert!(matches!(
            reg.derive_sub_membrane(*chain.last().unwrap(), cur_rights | RIGHT_EXEC),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));
        assert!(matches!(
            reg.derive_sub_membrane(*chain.last().unwrap(), RIGHT_ALL),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));

        if depth == 2 {
            cur_rights &= !RIGHT_GRANT;
        } else if depth == 4 {
            cur_rights &= !RIGHT_WRITE;
        }
        let child = reg
            .derive_sub_membrane(*chain.last().unwrap(), cur_rights)
            .unwrap();
        chain.push(child);
        reg.verify_invariants().unwrap();
    }

    // Exceeding MAX_MEMBRANE_DEPTH is strictly refused.
    assert!(matches!(
        reg.derive_sub_membrane(*chain.last().unwrap(), RIGHT_READ),
        Err(MembraneError::MaxDepthExceeded { .. })
    ));

    // Delegate capabilities at every level of the tree.
    let mut caps = Vec::new();
    for (idx, &m_id) in chain.iter().enumerate() {
        let cap = reg
            .delegate_cap(m_id, ObjectId(1000 + idx as u64), RIGHT_READ)
            .unwrap();
        assert!(reg.validate_cap(&cap, RIGHT_READ).is_ok());
        // Cannot mint a cap with unheld right (RIGHT_MAP).
        assert!(matches!(
            reg.delegate_cap(m_id, ObjectId(2000), RIGHT_MAP),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));
        caps.push(cap);
    }

    // 2. O(1) subtree revocation at depth 2 immediately invalidates depth 2..=MAX_MEMBRANE_DEPTH
    //    while keeping depth 0..2 live.
    let mid_id = chain[2];
    let revoked_gen = reg.revoke_membrane(mid_id).unwrap();
    assert!(revoked_gen >= 2);
    reg.verify_invariants().unwrap();

    for (idx, cap) in caps.iter().enumerate() {
        if idx < 2 {
            assert!(
                reg.validate_cap(cap, RIGHT_READ).is_ok(),
                "Ancestor cap at depth {idx} must remain live"
            );
        } else {
            assert!(
                reg.validate_cap(cap, RIGHT_READ).is_err(),
                "Descendant cap at depth {idx} must be immediately invalidated by O(1) ancestor revocation"
            );
        }
    }

    // 3. Stale generation replay refusal even after slot recycling.
    let stale_mid_cap = caps[2];
    let recycled_id = reg.create_root_membrane(RIGHT_READ | RIGHT_WRITE).unwrap();
    reg.verify_invariants().unwrap();
    // Even if `recycled_id == mid_id` (slot recycled), the stale generation cap MUST be rejected.
    let _ = recycled_id;
    assert!(
        reg.validate_cap(&stale_mid_cap, RIGHT_READ).is_err(),
        "Stale-generation DelegatedCap must be refused after revocation and slot recycling"
    );
    assert!(reg.telemetry().denied_revoked > 0);
}
