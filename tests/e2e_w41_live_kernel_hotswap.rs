// SPDX-License-Identifier: GPL-3.0-only
//! Wave 42 Lane 9 (W42-L9): End-to-End Integration & Invariant Test Suite for
//! Wave 41 Zero-Reboot Live Kernel & Peripheral Server Hotswap.
//!
//! Directly includes (`#[path = ...]`) Wave 41's real pure-Rust modules:
//! - `crates/sex-hotswap/src/sxkc_kernel_capsule.rs`
//! - `crates/sex-hotswap/src/kernel_handoff_plan.rs`
//! - `crates/sex-hotswap/src/shadow_canary.rs`
//! - `crates/sex-hotswap/src/iommu_dma_preserve.rs`
//! - `servers/patchwork/src/live_update_orchestrator.rs`
//! - `apps/settings/src/hotswap_dashboard.rs`
//! - `servers/sexusb/src/hotswap_state.rs`
//! - `servers/sexinput/src/hotswap_state.rs`
//! - `servers/sexacpi/src/hotswap_state.rs`
//! - `servers/cufflinks/src/hotswap_state.rs`
//!
//! Standalone host verification:
//! `rustc --edition=2021 --test -D warnings tests/e2e_w41_live_kernel_hotswap.rs -o /tmp/w42_l9_e2e && /tmp/w42_l9_e2e`

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/sxkc_kernel_capsule.rs"]
mod sxkc_kernel_capsule;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/kernel_handoff_plan.rs"]
mod kernel_handoff_plan;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/shadow_canary.rs"]
mod shadow_canary;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/iommu_dma_preserve.rs"]
mod iommu_dma_preserve;

#[allow(dead_code)]
#[path = "../servers/patchwork/src/live_update_orchestrator.rs"]
mod live_update_orchestrator;

#[allow(dead_code)]
#[path = "../apps/settings/src/hotswap_dashboard.rs"]
mod hotswap_dashboard;

#[allow(dead_code)]
#[path = "../servers/sexusb/src/hotswap_state.rs"]
mod sexusb_hotswap_state;

#[allow(dead_code)]
#[path = "../servers/sexinput/src/hotswap_state.rs"]
mod sexinput_hotswap_state;

#[allow(dead_code)]
#[path = "../servers/sexacpi/src/hotswap_state.rs"]
mod sexacpi_hotswap_state;

#[allow(dead_code)]
#[path = "../servers/cufflinks/src/hotswap_state.rs"]
mod cufflinks_hotswap_state;

#[cfg(test)]
mod e2e_w41_tests {
    use crate::cufflinks_hotswap_state as bt;
    use crate::hotswap_dashboard as dash;
    use crate::iommu_dma_preserve as dma;
    use crate::kernel_handoff_plan as handoff;
    use crate::live_update_orchestrator as patchwork;
    use crate::sexacpi_hotswap_state as acpi;
    use crate::sexinput_hotswap_state as input;
    use crate::sexusb_hotswap_state as usb;
    use crate::shadow_canary as canary;
    use crate::sxkc_kernel_capsule as sxkc;

    const RELEASE_KEY_ALPHA: [u8; 32] = [0xA1; 32];
    const RELEASE_KEY_BETA: [u8; 32] = [0xB2; 32];
    const RELEASE_KEY_GAMMA: [u8; 32] = [0xC3; 32];

    fn make_patchwork_2_of_3(initial_epoch: u64) -> patchwork::LiveUpdateOrchestrator {
        let mut orch = patchwork::LiveUpdateOrchestrator::new(initial_epoch)
            .with_signature_threshold(2)
            .expect("valid 2-of-3 threshold");
        orch.add_trusted_key(patchwork::TrustedReleaseKey::active(
            "release-alpha",
            RELEASE_KEY_ALPHA,
            Some(10_000),
        ))
        .expect("register alpha key");
        orch.add_trusted_key(patchwork::TrustedReleaseKey::active(
            "release-beta",
            RELEASE_KEY_BETA,
            Some(10_000),
        ))
        .expect("register beta key");
        orch.add_trusted_key(patchwork::TrustedReleaseKey::active(
            "release-gamma",
            RELEASE_KEY_GAMMA,
            Some(10_000),
        ))
        .expect("register gamma key");
        orch
    }

    fn sign_2_of_3(bundle: &mut patchwork::SignedOtaBundle) {
        bundle.sign_with("release-alpha", &RELEASE_KEY_ALPHA);
        bundle.sign_with("release-beta", &RELEASE_KEY_BETA);
    }

    fn sample_protected_regions() -> Vec<handoff::PhysRegion> {
        vec![
            handoff::PhysRegion::new(
                0x0010_0000,
                0x0004_0000,
                handoff::ProtectedRegionKind::UserPageDirectory,
                "user-pd-silk-shell",
            )
            .expect("valid user PD region"),
            handoff::PhysRegion::new(
                0x0080_0000,
                0x0020_0000,
                handoff::ProtectedRegionKind::DmaBuffer,
                "nvme-gpu-dma-rings",
            )
            .expect("valid DMA buffer region"),
            handoff::PhysRegion::new(
                0x0400_0000,
                0x0080_0000,
                handoff::ProtectedRegionKind::ActiveFramebuffer,
                "fb0-scanout",
            )
            .expect("valid framebuffer region"),
            handoff::PhysRegion::new(
                0x0100_0000,
                0x0004_0000,
                handoff::ProtectedRegionKind::SxkcCapsule,
                "sxkc-v1-capsule",
            )
            .expect("valid SXKC capsule region"),
            handoff::PhysRegion::new(
                0x0008_0000,
                0x0000_2000,
                handoff::ProtectedRegionKind::TrampolineCode,
                "handoff-trampoline",
            )
            .expect("valid trampoline region"),
        ]
    }

    fn sample_collision_free_planner() -> handoff::KernelHandoffPlanner {
        let mut planner =
            handoff::KernelHandoffPlanner::new(0x0200_0000, 0x0008_0000, 0x0100_0000);
        for reg in sample_protected_regions() {
            planner.add_protected_region(reg);
        }
        // .text
        planner.add_load_segment(handoff::ElfLoadSegment {
            segment_index: 0,
            scratch_phys: 0x1000_0000,
            dest_phys: 0x0200_0000,
            file_size: 0x0010_0000,
            mem_size: 0x0010_0000,
            flags: handoff::PF_R | handoff::PF_X,
        });
        // .rodata
        planner.add_load_segment(handoff::ElfLoadSegment {
            segment_index: 1,
            scratch_phys: 0x1010_0000,
            dest_phys: 0x0210_0000,
            file_size: 0x0004_0000,
            mem_size: 0x0004_0000,
            flags: handoff::PF_R,
        });
        // .data + .bss
        planner.add_load_segment(handoff::ElfLoadSegment {
            segment_index: 2,
            scratch_phys: 0x1014_0000,
            dest_phys: 0x0220_0000,
            file_size: 0x0002_0000,
            mem_size: 0x0006_0000,
            flags: handoff::PF_R | handoff::PF_W,
        });
        planner
    }

    fn sample_sxkc_capsule(old_epoch: u64, new_epoch: u64) -> sxkc::SxkcCapsule {
        let pds = vec![
            sxkc::PreservedPd {
                pd_id: 1,
                root_pt_pa: 0x0010_0000,
                pku_or_asid: 1,
                parent_pd: 0,
            },
            sxkc::PreservedPd {
                pd_id: 2,
                root_pt_pa: 0x0011_0000,
                pku_or_asid: 2,
                parent_pd: 1,
            },
            sxkc::PreservedPd {
                pd_id: 3,
                root_pt_pa: 0x0012_0000,
                pku_or_asid: 3,
                parent_pd: 1,
            },
        ];
        let tasks = vec![
            sxkc::PreservedTask {
                task_id: 101,
                pd_id: 1,
                ip: 0x0000_0000_0040_1000,
                sp: 0x0000_7FFF_F000_0000,
                priority: 10,
                cpu_affinity_mask: 0xFFFF,
            },
            sxkc::PreservedTask {
                task_id: 102,
                pd_id: 2,
                ip: 0x0000_0000_0050_2000,
                sp: 0x0000_7FFF_E000_0000,
                priority: 20,
                cpu_affinity_mask: 0x00FF,
            },
        ];
        let caps = vec![
            sxkc::PreservedCapEntry {
                cap_id: 1,
                owner_pd: 1,
                target_pd: 0,
                rights_mask: 0x000F,
            },
            sxkc::PreservedCapEntry {
                cap_id: 2,
                owner_pd: 2,
                target_pd: 1,
                rights_mask: 0x0003,
            },
            sxkc::PreservedCapEntry {
                cap_id: 3,
                owner_pd: 3,
                target_pd: 1,
                rights_mask: 0x0001,
            },
        ];
        let phys_ranges = vec![
            sxkc::ReservedPhysRange {
                base_pa: 0x0010_0000,
                len_bytes: 0x0004_0000,
                kind: sxkc::PhysRangeKind::UserPd,
            },
            sxkc::ReservedPhysRange {
                base_pa: 0x0080_0000,
                len_bytes: 0x0020_0000,
                kind: sxkc::PhysRangeKind::DmaBuffer,
            },
            sxkc::ReservedPhysRange {
                base_pa: 0x0100_0000,
                len_bytes: 0x0004_0000,
                kind: sxkc::PhysRangeKind::SxkcCapsule,
            },
            sxkc::ReservedPhysRange {
                base_pa: 0x0400_0000,
                len_bytes: 0x0080_0000,
                kind: sxkc::PhysRangeKind::Framebuffer,
            },
        ];
        let cap_digest = sxkc::compute_capability_table_sha256(&caps);
        sxkc::SxkcCapsule {
            header: sxkc::SxkcHeader {
                arch: sxkc::KernelArch::X86_64,
                abi_version: 1,
                old_kernel_epoch: old_epoch,
                new_kernel_epoch: new_epoch,
                monotonic_ns: 987_654_321_000,
                tsc_or_cntpct: 2_962_962_963_000,
                freq_hz: 3_000_000_000,
                capability_table_sha256: cap_digest,
            },
            pds,
            tasks,
            caps,
            phys_ranges,
        }
    }

    fn sample_dma_table(old_epoch: u64, new_epoch: u64) -> dma::DmaPreservationTable {
        let mut table = dma::DmaPreservationTable::new(
            new_epoch,
            old_epoch,
            new_epoch,
            dma::IommuBackend::IntelVtd,
        );
        table.reserved_ranges.push(dma::ReservedPhysRange::new(
            0x0200_0000,
            0x0030_0000,
            dma::ReservedRangeKind::KernelImage,
        ));
        table.reserved_ranges.push(dma::ReservedPhysRange::new(
            0x0100_0000,
            0x0004_0000,
            dma::ReservedRangeKind::SxkcCapsule,
        ));

        // Domain 10 (PD 2, NVMe controller)
        table.domains.push(dma::IommuDomainEntry {
            domain_id: 10,
            backend: dma::IommuBackend::IntelVtd,
            owner_pd: 2,
            iova_root_pa: 0x0050_0000,
            page_table_levels: 4,
            address_width_bits: 48,
            mappings: vec![dma::DmaMapping {
                iova: 0x0001_0000_0000,
                phys_addr: 0x0080_0000,
                size_bytes: 0x0010_0000,
                permissions: dma::DmaPermissions::ReadWrite,
                pinned: true,
            }],
        });

        // Domain 20 (PD 3, GPU / display scanout DMA)
        table.domains.push(dma::IommuDomainEntry {
            domain_id: 20,
            backend: dma::IommuBackend::IntelVtd,
            owner_pd: 3,
            iova_root_pa: 0x0051_0000,
            page_table_levels: 4,
            address_width_bits: 48,
            mappings: vec![dma::DmaMapping {
                iova: 0x0002_0000_0000,
                phys_addr: 0x0090_0000,
                size_bytes: 0x0010_0000,
                permissions: dma::DmaPermissions::ReadWrite,
                pinned: true,
            }],
        });

        table.device_leases.push(dma::PreservedDeviceLease {
            bdf: dma::PcieBdf::new(0, 1, 0, 0),
            domain_id: 10,
            owner_pd: 2,
            vendor_id: 0x144D,
            device_id: 0xA80A,
            class_code: 0x01_0802, // NVMe
            bar_phys_bases: [0xFE00_0000, 0, 0, 0, 0, 0],
            bus_master_enabled: true,
            msix_enabled: true,
            msix_vectors: vec![
                dma::MsiXVectorEntry {
                    vector_index: 0,
                    msg_addr: 0xFEE0_0000,
                    msg_data: 0x4041,
                    target_cpu: 0,
                    target_irq: 41,
                    masked: false,
                },
                dma::MsiXVectorEntry {
                    vector_index: 1,
                    msg_addr: 0xFEE0_1000,
                    msg_data: 0x4042,
                    target_cpu: 1,
                    target_irq: 42,
                    masked: false,
                },
            ],
        });

        table.device_leases.push(dma::PreservedDeviceLease {
            bdf: dma::PcieBdf::new(0, 2, 0, 0),
            domain_id: 20,
            owner_pd: 3,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            class_code: 0x03_0000, // Display / GPU
            bar_phys_bases: [0xD000_0000, 0xE000_0000, 0, 0, 0, 0],
            bus_master_enabled: true,
            msix_enabled: true,
            msix_vectors: vec![dma::MsiXVectorEntry {
                vector_index: 0,
                msg_addr: 0xFEE0_2000,
                msg_data: 0x4050,
                target_cpu: 2,
                target_irq: 50,
                masked: false,
            }],
        });

        table
    }

    /// Scenario 1: Full zero-reboot live kernel update workflow across Patchwork,
    /// KernelHandoffPlanner + 16-core SmpRendezvous (< 50 ms), SXKC v1 capsule,
    /// IOMMU DMA Preservation Table (SXDM v1), ShadowCanaryRunner soak/promotion,
    /// and HotswapDashboardState UI accounting & canonical terminology audit.
    #[test]
    fn e2e_01_full_zero_reboot_live_kernel_hotswap_workflow() {
        // 1. Patchwork verifies 2-of-3 M-of-N signatures & classifies ZeroRebootKernelSxkc.
        let mut orch = make_patchwork_2_of_3(41);
        let mut bundle = patchwork::SignedOtaBundle::new(
            "ota-w42-kernel-42",
            "0.42.0-sxkc",
            42,
            vec![patchwork::UpdateComponent::microkernel(
                "0.42.0",
                b"ELF64-sex-kernel-v42-sxkc-image".to_vec(),
                true,
            )],
        );
        sign_2_of_3(&mut bundle);

        let receipt = orch
            .apply_live_update(&bundle)
            .expect("2-of-3 signed SXKC kernel bundle must apply");
        assert_eq!(receipt.strategy, patchwork::UpdateStrategy::ZeroRebootKernelSxkc);
        assert!(!receipt.reboot_required);
        assert!(!receipt.sxkc_fallback_to_slot_b);
        assert_eq!(receipt.staged_slot, None);
        assert_eq!(receipt.canonical_action_label, "hotswap");
        assert_eq!(receipt.approved_by.len(), 2);
        assert_eq!(orch.reboots_avoided(), 1);
        assert_eq!(orch.current_epoch(), 42);

        // 2. KernelHandoffPlanner validates collision-free ELF64 relocation against
        //    protected user PDs, DMA buffers, framebuffer, SXKC, and trampoline,
        //    and HandoffStateMachine parks 16 SMP cores within < 50 ms.
        let planner = sample_collision_free_planner();
        let mut sm = handoff::HandoffStateMachine::new();
        let t0 = 1_000_000u64;
        sm.begin_validating_elf(t0).expect("ValidatingElf");
        let plan = sm
            .plan_and_stage_pages(&planner, t0 + 2_500)
            .expect("collision-free plan");
        assert_eq!(plan.moves.len(), 3);
        assert_eq!(plan.total_copy_bytes, 0x0016_0000);
        assert_eq!(plan.total_zero_bytes, 0x0004_0000);

        let smp = handoff::SmpRendezvous::with_core_count(16, 0).expect("16-core SMP");
        let ipi_mask = sm
            .begin_parking_smp(smp, t0 + 4_000)
            .expect("dispatch park IPI to 15 secondaries");
        assert_eq!(ipi_mask, 0xFFFE);

        // Park all 15 secondary cores within 1.5 ms (< 5 ms park budget).
        for core_id in 1..16u8 {
            let done = sm
                .acknowledge_smp_core(core_id, t0 + 4_000 + u64::from(core_id) * 100)
                .expect("secondary core park ack");
            assert_eq!(done, core_id == 15);
        }
        assert!(sm.smp_rendezvous().unwrap().all_secondaries_parked());

        sm.begin_exporting_sxkc(t0 + 6_000).expect("ExportingSxkc");

        // 3. Encode & verify SXKC v1 kernel capsule (zero capability inflation)
        //    and DmaPreservationTable (SXDM v1, zero DMA overlap).
        let capsule = sample_sxkc_capsule(41, 42);
        let frozen_cap_digest = capsule.header.capability_table_sha256;
        let sxkc_wire = sxkc::encode_kernel_capsule(&capsule).expect("encode SXKC v1");
        let decoded_capsule = sxkc::decode_kernel_capsule_verified(
            &sxkc_wire,
            sxkc::KernelArch::X86_64,
            41,
            &frozen_cap_digest,
        )
        .expect("verified SXKC v1 decode");
        assert_eq!(decoded_capsule, capsule);

        let dma_table = sample_dma_table(41, 42);
        let dma_wire = dma::encode_dma_table(&dma_table).expect("encode SXDM v1");
        let decoded_dma = dma::decode_dma_table(&dma_wire).expect("decode SXDM v1");
        assert_eq!(decoded_dma, dma_table);
        assert_eq!(decoded_dma.total_pinned_dma_bytes(), 0x0020_0000);
        assert_eq!(decoded_dma.total_msix_vectors(), 3);

        // Complete trampoline jump and kernel hydration strictly under 50 ms.
        sm.begin_jumping_trampoline(t0 + 11_000)
            .expect("JumpingTrampoline");
        sm.complete_hydrated(t0 + 18_400).expect("Hydrated");
        assert_eq!(sm.phase(), handoff::HandoffPhase::Hydrated);
        let total_handoff_us = sm.total_elapsed_us();
        assert_eq!(total_handoff_us, 18_400);
        assert!(total_handoff_us < handoff::DEFAULT_HANDOFF_BUDGET_US);

        // 4. ShadowCanaryRunner soaks >= 100 ms with >= 32 healthy samples and promotes.
        let policy = canary::CanaryPolicy::default();
        let baseline = canary::CanaryBaseline {
            prev_generation: 41,
            canary_generation: 42,
            baseline_p99_us: 1_200,
            baseline_rss_bytes: 32 * 1024 * 1024,
            soak_start_ms: 50_000,
        };
        let mut runner = canary::ShadowCanaryRunner::new(policy, baseline).expect("valid policy");
        for i in 0..32u64 {
            let v = runner.record_shadow_payloads(
                i + 1,
                b"ipc-reply-ok-v42",
                b"ipc-reply-ok-v42",
                900,
                920,
            );
            assert_eq!(v, canary::CanaryVerdict::Soaking);
            let verdict = runner.record_sample(canary::CanarySample {
                timestamp_ms: 50_000 + (i + 1) * 4,
                latency_us: 950 + (i % 5) * 40,
                faults: 0,
                rss_bytes: 33 * 1024 * 1024,
                invariants_ok: true,
            });
            if i < 31 {
                assert_eq!(verdict, canary::CanaryVerdict::Soaking);
            } else {
                assert_eq!(verdict, canary::CanaryVerdict::Promote);
            }
        }
        assert!(runner.shadow_diff_report().is_clean());
        assert_eq!(runner.rollback_directive(), None);

        // 5. HotswapDashboardState records kernel hotswap, increments reboots_avoided,
        //    and preserves canonical UI terminology.
        let mut dashboard = dash::HotswapDashboardState::new(86_400, dash::BootSlot::SlotA, true);
        let outcome = dashboard
            .apply_action(
                dash::DashboardAction::TriggerKernelHotswap {
                    quiesce_us: total_handoff_us,
                    sxkc_verified: true,
                },
                86_420,
            )
            .expect("dashboard kernel hotswap");
        assert_eq!(
            outcome,
            dash::ActionOutcome::KernelHotswapped {
                new_epoch: 2,
                quiesce_us: 18_400,
                badge: dash::QuiesceBadge::WithinBudget,
            }
        );
        assert_eq!(dashboard.reboots_avoided, 1);
        assert_eq!(dashboard.kernel_sxkc_badge(), dash::QuiesceBadge::WithinBudget);
        let lines = dashboard.render_summary_lines();
        assert!(dash::audit_canonical_terminology(&lines).is_ok());
    }

    /// Scenario 2: Canary fault spike triggers instant `< 4 ms` rollback verdict
    /// and drives HotswapDashboardState into RolledBack state.
    #[test]
    fn e2e_02_canary_fault_spike_instant_rollback_and_dashboard_transition() {
        let mut dashboard = dash::HotswapDashboardState::new(4_000, dash::BootSlot::SlotA, true);
        let swap = dashboard
            .apply_action(
                dash::DashboardAction::TriggerServerHotswap {
                    service_name: String::from("sexdisplay"),
                    quiesce_us: 1_250,
                    canary_ok: true,
                },
                4_010,
            )
            .expect("initial server hotswap");
        assert!(matches!(swap, dash::ActionOutcome::ServerHotswapped { new_generation: 2, .. }));
        assert_eq!(
            dashboard.server("sexdisplay").unwrap().status,
            dash::ServerHotswapStatus::CanarySoaking
        );

        let mut runner = canary::ShadowCanaryRunner::new(
            canary::CanaryPolicy::default(),
            canary::CanaryBaseline {
                prev_generation: 1,
                canary_generation: 2,
                baseline_p99_us: 1_000,
                baseline_rss_bytes: 16 * 1024 * 1024,
                soak_start_ms: 10_000,
            },
        )
        .expect("valid policy");

        // Healthy warm-up sample, then fault spike.
        assert_eq!(
            runner.record_sample(canary::CanarySample {
                timestamp_ms: 10_010,
                latency_us: 900,
                faults: 0,
                rss_bytes: 16 * 1024 * 1024,
                invariants_ok: true,
            }),
            canary::CanaryVerdict::Soaking
        );
        let verdict = runner.record_sample(canary::CanarySample {
            timestamp_ms: 10_020,
            latency_us: 950,
            faults: 1,
            rss_bytes: 16 * 1024 * 1024,
            invariants_ok: true,
        });
        assert_eq!(verdict, canary::CanaryVerdict::RollbackFaultSpike);
        assert!(verdict.is_rollback());

        let directive = runner
            .rollback_directive()
            .expect("rollback directive must be emitted");
        assert_eq!(directive.restore_generation, 1);
        assert_eq!(directive.aborted_generation, 2);
        assert_eq!(directive.verdict, canary::CanaryVerdict::RollbackFaultSpike);
        assert_eq!(directive.rollback_budget_us, canary::INSTANT_ROLLBACK_BUDGET_US);
        assert!(directive.rollback_budget_us <= 4_000);

        let rb = dashboard
            .apply_action(
                dash::DashboardAction::RunCanaryCheck {
                    service_name: String::from("sexdisplay"),
                    healthy: false,
                    latency_us: directive.percentiles.p99_us,
                },
                4_012,
            )
            .expect("dashboard canary rollback");
        assert_eq!(
            rb,
            dash::ActionOutcome::CanaryFailedRolledBack {
                service_name: String::from("sexdisplay"),
                restored_generation: 1,
                latency_us: directive.percentiles.p99_us,
            }
        );
        let row = dashboard.server("sexdisplay").unwrap();
        assert_eq!(row.generation, 1);
        assert_eq!(row.status, dash::ServerHotswapStatus::RolledBack);
        assert!(!row.rollback_available);
        assert_eq!(
            dashboard.history.latest().unwrap().kind,
            dash::HistoryEventKind::AutoRollback
        );
        assert!(dash::audit_canonical_terminology(&dashboard.render_summary_lines()).is_ok());
    }

    /// Scenario 3: Canary p99 latency regression and mirrored shadow-traffic divergence
    /// each trigger instant `< 4 ms` rollback directives and dashboard rollback transitions.
    #[test]
    fn e2e_03_canary_latency_regression_and_shadow_diff_instant_rollback() {
        // Part A: p99 latency regression (> 15% over 1_000 us baseline).
        let mut lat_runner = canary::ShadowCanaryRunner::new(
            canary::CanaryPolicy::default(),
            canary::CanaryBaseline {
                prev_generation: 4,
                canary_generation: 5,
                baseline_p99_us: 1_000,
                baseline_rss_bytes: 8 * 1024 * 1024,
                soak_start_ms: 1_000,
            },
        )
        .expect("valid policy");
        let verdict = lat_runner.record_sample(canary::CanarySample {
            timestamp_ms: 1_015,
            latency_us: 1_450, // +45% over baseline_p99_us
            faults: 0,
            rss_bytes: 8 * 1024 * 1024,
            invariants_ok: true,
        });
        assert_eq!(verdict, canary::CanaryVerdict::RollbackLatencyRegression);
        let dir = lat_runner.rollback_directive().expect("latency directive");
        assert_eq!(dir.restore_generation, 4);
        assert_eq!(dir.rollback_budget_us, 4_000);

        // Part B: Shadow traffic hash divergence -> RollbackInvariantViolation + dashboard InstantRollback.
        let mut shadow_runner = canary::ShadowCanaryRunner::new(
            canary::CanaryPolicy::default(),
            canary::CanaryBaseline {
                prev_generation: 1,
                canary_generation: 2,
                baseline_p99_us: 800,
                baseline_rss_bytes: 8 * 1024 * 1024,
                soak_start_ms: 2_000,
            },
        )
        .expect("valid policy");
        assert_eq!(
            shadow_runner.record_shadow_payloads(1, b"frame-ok", b"frame-ok", 400, 410),
            canary::CanaryVerdict::Soaking
        );
        let diverge = shadow_runner.record_shadow_payloads(
            2,
            b"frame-ok",
            b"frame-corrupt",
            400,
            420,
        );
        assert_eq!(diverge, canary::CanaryVerdict::RollbackInvariantViolation);
        let diff = shadow_runner.shadow_diff_report();
        assert_eq!(diff.total_compared, 2);
        assert_eq!(diff.hash_mismatches, 1);
        assert!(!diff.is_clean());

        let mut dashboard = dash::HotswapDashboardState::new(900, dash::BootSlot::SlotA, true);
        dashboard
            .apply_action(
                dash::DashboardAction::TriggerServerHotswap {
                    service_name: String::from("sexnet"),
                    quiesce_us: 900,
                    canary_ok: true,
                },
                905,
            )
            .expect("swap sexnet to gen 2");
        let rb = dashboard
            .apply_action(
                dash::DashboardAction::InstantRollback {
                    target: dash::RollbackTarget::Server(String::from("sexnet")),
                },
                906,
            )
            .expect("instant rollback sexnet");
        assert_eq!(
            rb,
            dash::ActionOutcome::RolledBack {
                target: dash::RollbackTarget::Server(String::from("sexnet")),
                restored_generation_or_epoch: 1,
            }
        );
        assert_eq!(
            dashboard.server("sexnet").unwrap().status,
            dash::ServerHotswapStatus::RolledBack
        );
    }

    /// Scenario 4: Firmware update automatically classifies as `FirmwareRebootRequired`
    /// (`SlotB`, `reboot_required == true`) while app, core server (`boot_dag`-ordered),
    /// and `SXKC` kernel updates stay zero-reboot.
    #[test]
    fn e2e_04_firmware_update_slot_b_reboot_vs_zero_reboot_app_server_kernel() {
        let mut orch = make_patchwork_2_of_3(10);

        // 1. App-only bundle -> ZeroRebootAppSwap
        let mut app_bundle = patchwork::SignedOtaBundle::new(
            "ota-app-1",
            "1.1.0",
            11,
            vec![patchwork::UpdateComponent::app(
                "sext-editor",
                "1.1.0",
                b"sext-binary-v11".to_vec(),
            )],
        );
        sign_2_of_3(&mut app_bundle);
        let r1 = orch.apply_live_update(&app_bundle).expect("apply app");
        assert_eq!(r1.strategy, patchwork::UpdateStrategy::ZeroRebootAppSwap);
        assert!(!r1.reboot_required);
        assert_eq!(r1.staged_slot, None);
        assert_eq!(orch.reboots_avoided(), 1);

        // 2. Core servers supplied out of dependency order -> ZeroRebootServerSxsx, boot_dag sorted
        let mut srv_bundle = patchwork::SignedOtaBundle::new(
            "ota-srv-2",
            "1.2.0",
            12,
            vec![
                patchwork::UpdateComponent::core_server("silk-shell", "1.2.0", b"shell".to_vec()),
                patchwork::UpdateComponent::core_server("sexdisplay", "1.2.0", b"disp".to_vec()),
                patchwork::UpdateComponent::core_server("sexfiles", "1.2.0", b"files".to_vec()),
                patchwork::UpdateComponent::core_server("sexdrive", "1.2.0", b"drive".to_vec()),
                patchwork::UpdateComponent::core_server("collar", "1.2.0", b"collar".to_vec()),
            ],
        );
        sign_2_of_3(&mut srv_bundle);
        let plan = orch.plan_live_update(&srv_bundle).expect("plan servers");
        assert_eq!(plan.strategy, patchwork::UpdateStrategy::ZeroRebootServerSxsx);
        assert!(!plan.reboot_required);
        let pos = |name: &str| {
            plan.ordered_servers
                .iter()
                .position(|s| s == name)
                .expect("server in ordered list")
        };
        assert!(pos("collar") < pos("sexdrive"));
        assert!(pos("sexdrive") < pos("sexfiles"));
        assert!(pos("sexfiles") < pos("sexdisplay"));
        assert!(pos("sexdisplay") < pos("silk-shell"));
        let r2 = orch.apply_live_update(&srv_bundle).expect("apply servers");
        assert!(!r2.reboot_required);
        assert_eq!(orch.reboots_avoided(), 2);

        // 3. SXKC-compatible kernel -> ZeroRebootKernelSxkc
        let mut kern_bundle = patchwork::SignedOtaBundle::new(
            "ota-kern-3",
            "1.3.0",
            13,
            vec![patchwork::UpdateComponent::microkernel(
                "1.3.0",
                b"sex-kernel-sxkc-13".to_vec(),
                true,
            )],
        );
        sign_2_of_3(&mut kern_bundle);
        let r3 = orch.apply_live_update(&kern_bundle).expect("apply kernel");
        assert_eq!(r3.strategy, patchwork::UpdateStrategy::ZeroRebootKernelSxkc);
        assert!(!r3.reboot_required);
        assert_eq!(orch.reboots_avoided(), 3);

        // 4. Firmware bundle -> FirmwareRebootRequired (SlotB, reboot_required == true)
        let mut fw_bundle = patchwork::SignedOtaBundle::new(
            "ota-fw-4",
            "1.4.0-fw",
            14,
            vec![
                patchwork::UpdateComponent::firmware(
                    "uefi-capsule",
                    "2.0.1",
                    b"uefi-fw-capsule".to_vec(),
                ),
                patchwork::UpdateComponent::auto(
                    "limine-stage2",
                    "8.4.0",
                    b"limine-stage2-bin".to_vec(),
                    false,
                ),
            ],
        );
        sign_2_of_3(&mut fw_bundle);
        let r4 = orch.apply_live_update(&fw_bundle).expect("stage firmware");
        assert_eq!(r4.strategy, patchwork::UpdateStrategy::FirmwareRebootRequired);
        assert!(r4.reboot_required);
        assert!(!r4.sxkc_fallback_to_slot_b);
        assert_eq!(r4.staged_slot, Some(patchwork::TargetSlot::SlotB));
        assert_eq!(r4.canonical_action_label, "Reboot");
        assert_eq!(orch.reboots_avoided(), 3); // unchanged for reboot-required update
        assert_eq!(orch.reboot_staged_updates(), 1);
        assert!(orch.staged_slot_b().is_some());

        // Dashboard stages Slot B for scheduled Reboot.
        let mut dashboard = dash::HotswapDashboardState::new(10_000, dash::BootSlot::SlotA, true);
        let staged = dashboard
            .apply_action(
                dash::DashboardAction::StageRebootSlot {
                    slot: dash::BootSlot::SlotB,
                },
                10_005,
            )
            .expect("stage SlotB on dashboard");
        assert_eq!(
            staged,
            dash::ActionOutcome::RebootSlotStaged {
                staged_slot: dash::BootSlot::SlotB,
                active_slot: dash::BootSlot::SlotA,
            }
        );

        let confirmed_epoch = orch.confirm_slot_b_reboot().expect("confirm SlotB reboot");
        assert_eq!(confirmed_epoch, 14);
        assert_eq!(orch.running_version("uefi-capsule"), Some("2.0.1"));
        assert!(orch.staged_slot_b().is_none());
    }

    /// Scenario 5: Microkernel bundle with `sxkc_compatible == false` automatically
    /// falls back to A/B `SlotB` (`FirmwareRebootRequired`, `sxkc_fallback_to_slot_b == true`).
    #[test]
    fn e2e_05_sxkc_incompatible_kernel_falls_back_to_slot_b_reboot() {
        let mut orch = make_patchwork_2_of_3(20);
        let mut bundle = patchwork::SignedOtaBundle::new(
            "ota-kern-abi-break",
            "2.0.0-abi2",
            21,
            vec![patchwork::UpdateComponent::microkernel(
                "2.0.0",
                b"sex-kernel-abi2-non-sxkc".to_vec(),
                false,
            )],
        );
        sign_2_of_3(&mut bundle);

        let receipt = orch
            .apply_live_update(&bundle)
            .expect("stage non-SXKC kernel to SlotB");
        assert_eq!(
            receipt.strategy,
            patchwork::UpdateStrategy::FirmwareRebootRequired
        );
        assert!(receipt.reboot_required);
        assert!(receipt.sxkc_fallback_to_slot_b);
        assert_eq!(receipt.staged_slot, Some(patchwork::TargetSlot::SlotB));
        assert_eq!(orch.reboots_avoided(), 0);
        assert_eq!(orch.current_epoch(), 20); // not advanced until SlotB reboot confirmed
        assert!(orch.staged_slot_b().unwrap().sxkc_fallback);
    }

    /// Scenario 6: Full peripheral server hotswap round-trip across `sexusb` (FIDO2/HID),
    /// `sexinput` (chord/layer/gesture/stuck-key policy), `sexacpi` (thermal/fan floor),
    /// and `cufflinks` (LE Audio multipoint).
    #[test]
    fn e2e_06_peripheral_servers_hotswap_roundtrip_all_four() {
        // 1. sexusb: FIDO2 CTAPHID + HID keyboard + xHCI rings + session continuity.
        let mut usb_before = usb::UsbHotswapState::new(7);
        usb_before
            .push_xhci_ring(usb::XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 1_200,
                event_ring_seq: 9_800,
                cmd_cycle_bit: true,
                event_cycle_bit: false,
            })
            .expect("push xhci ring");
        usb_before
            .push_device(usb::UsbDeviceLease {
                slot_id: 1,
                bus: 0,
                address: 4,
                vid: 0x1050,
                pid: 0x0407, // YubiKey FIDO2
                device_class: usb::USB_CLASS_HID,
                hid_report_len: 64,
                fido2_channel_id: 0x1122_3344,
                active_endpoints_mask: 0x0000_000F,
                suspended: false,
            })
            .expect("push FIDO2 device");
        usb_before
            .push_device(usb::UsbDeviceLease {
                slot_id: 2,
                bus: 0,
                address: 5,
                vid: 0x3434,
                pid: 0x0123, // HID keyboard
                device_class: usb::USB_CLASS_HID,
                hid_report_len: 8,
                fido2_channel_id: 0,
                active_endpoints_mask: 0x0000_0003,
                suspended: false,
            })
            .expect("push HID keyboard");

        let mut usb_buf = [0u8; usb::MAX_ENCODED_LEN];
        let usb_len = usb_before.encode(&mut usb_buf).expect("encode SXUS");
        let mut usb_after = usb::UsbHotswapState::decode(&usb_buf[..usb_len]).expect("decode SXUS");
        assert_eq!(usb_after, usb_before);
        usb_after.generation = 8;
        let cont = usb::verify_session_continuity(&usb_before, &usb_after)
            .expect("FIDO2 + HID sessions preserved");
        assert_eq!(cont.preserved_fido2_sessions, 1);
        assert_eq!(cont.preserved_hid_sessions, 2);
        assert_eq!(cont.preserved_controllers, 1);

        // 2. sexinput: keymap layer + chord mask + 3-finger gesture + held scancodes.
        let mut in_state = input::InputHotswapState::new(12);
        in_state.modifiers = input::modifiers::LCTRL | input::modifiers::LSHIFT;
        in_state.stuck_key_policy = input::StuckKeyPolicy::AutoReleaseOnHydrate;
        in_state.keymap_layer_id = 3;
        in_state.repeat_delay_ms = 250;
        in_state.repeat_rate_ms = 25;
        in_state.pointer_sensitivity_q16 = input::Q16_ONE + (input::Q16_ONE / 2);
        in_state.pointer_accel_q16 = input::Q16_ONE / 2;
        in_state.gesture_state = input::ActiveGestureState {
            kind: input::GestureKind::ThreeFingerSwipe,
            finger_count: 3,
            accum_dx_q16: 12 * input::Q16_ONE,
            accum_dy_q16: -4 * input::Q16_ONE,
            active_chord_mask: 0x0005_0003,
            chord_layer_id: 2,
        };
        in_state.push_pressed_scancode(0x1D).expect("LCTRL scancode");
        in_state.push_pressed_scancode(0x2E).expect("'C' scancode");

        let mut in_buf = [0u8; input::MAX_ENCODED_LEN];
        let in_len = in_state.encode(&mut in_buf).expect("encode SXIN");
        let mut in_decoded =
            input::InputHotswapState::decode(&in_buf[..in_len]).expect("decode SXIN");
        assert_eq!(in_decoded, in_state);
        let mut released = [0u8; input::MAX_PRESSED_SCANCODES];
        let rel_count = in_decoded.resolve_stuck_keys(&mut released);
        assert_eq!(rel_count, 2);
        assert_eq!(&released[..2], &[0x1D, 0x2E]);
        assert_eq!(in_decoded.modifiers, 0);
        assert!(in_decoded.pressed_scancodes().is_empty());

        // 3. sexacpi: thermal zones + fail-safe fan floor + power profile.
        let mut acpi_state = acpi::AcpiHotswapState::new(5, acpi::PowerProfile::Performance);
        acpi_state.battery_soc_permille = 840;
        acpi_state.ac_online = true;
        acpi_state.inhibit_sleep_leases = 2;
        acpi_state
            .add_thermal_zone(acpi::ThermalZoneState {
                zone_id: 0,
                temp_millicelsius: 78_000,
                trip_passive_mc: 75_000,
                trip_critical_mc: 100_000,
                fan_pwm_permille: 600,
            })
            .expect("add CPU thermal zone");
        acpi_state
            .add_thermal_zone(acpi::ThermalZoneState {
                zone_id: 1,
                temp_millicelsius: 62_000,
                trip_passive_mc: 70_000,
                trip_critical_mc: 95_000,
                fan_pwm_permille: 300,
            })
            .expect("add GPU thermal zone");

        let mut acpi_buf = [0u8; acpi::MAX_ENCODED_LEN];
        let acpi_len = acpi_state.encode(&mut acpi_buf).expect("encode SXAC");
        let mut acpi_decoded =
            acpi::AcpiHotswapState::decode(&acpi_buf[..acpi_len]).expect("decode SXAC");
        assert_eq!(acpi_decoded, acpi_state);
        // Simulate hot zone below failsafe floor and verify enforcement.
        acpi_decoded.thermal_zones[0].fan_pwm_permille = 100;
        acpi_decoded.enforce_failsafe_fan_floors();
        assert_eq!(
            acpi_decoded.thermal_zones[0].fan_pwm_permille,
            acpi::FAILSAFE_FAN_FLOOR_PERMILLE
        );

        // 4. cufflinks: Bluetooth 5.3 LE Audio multipoint + active audio sink.
        let mut bt_state = bt::CufflinksHotswapState::new(9, true);
        bt_state.discoverable = false;
        let idx0 = bt_state
            .add_paired_device(bt::BtDeviceLease {
                bd_addr: [0xAA, 0xBB, 0xCC, 0x01, 0x02, 0x03],
                connected: true,
                le_audio_cis_handle: 0x0101,
                codec_id: 0x06, // LC3
                battery_pct: 92,
                rssi_dbm: -48,
                multipoint_slot: 0,
            })
            .expect("add LE Audio earbuds");
        let _idx1 = bt_state
            .add_paired_device(bt::BtDeviceLease {
                bd_addr: [0xAA, 0xBB, 0xCC, 0x04, 0x05, 0x06],
                connected: true,
                le_audio_cis_handle: 0x0102,
                codec_id: 0x06, // LC3
                battery_pct: 77,
                rssi_dbm: -55,
                multipoint_slot: 1,
            })
            .expect("add multipoint headset");
        bt_state.active_audio_device_idx = Some(idx0);

        let mut bt_buf = [0u8; bt::MAX_ENCODED_LEN];
        let bt_len = bt_state.encode(&mut bt_buf).expect("encode SXBT");
        let mut bt_decoded =
            bt::CufflinksHotswapState::decode(&bt_buf[..bt_len]).expect("decode SXBT");
        assert_eq!(bt_decoded, bt_state);
        bt_decoded.discoverable = true;
        bt_decoded.set_adapter_powered(false);
        assert!(!bt_decoded.effective_discoverable());
    }

    /// Scenario 7: Peripheral server capsules refuse bit-flip tampering and
    /// domain safety violations (lost FIDO2 session, zero fan at passive trip,
    /// discoverable while powered off).
    #[test]
    fn e2e_07_peripheral_servers_tamper_and_invariant_refusal() {
        // sexusb tamper + FIDO2 loss refusal.
        let mut usb_s = usb::UsbHotswapState::new(1);
        usb_s
            .push_device(usb::UsbDeviceLease {
                slot_id: 1,
                bus: 0,
                address: 2,
                vid: 0x1050,
                pid: 0x0407,
                device_class: usb::USB_CLASS_HID,
                hid_report_len: 64,
                fido2_channel_id: 0xDEAD_BEEF,
                active_endpoints_mask: 0x3,
                suspended: false,
            })
            .unwrap();
        let mut ubuf = [0u8; usb::MAX_ENCODED_LEN];
        let ulen = usb_s.encode(&mut ubuf).unwrap();
        ubuf[16] ^= 0xFF;
        assert_eq!(
            usb::UsbHotswapState::decode(&ubuf[..ulen]),
            Err(usb::UsbHotswapError::IntegrityMismatch)
        );
        let usb_dropped = usb::UsbHotswapState::new(2);
        assert_eq!(
            usb::verify_session_continuity(&usb_s, &usb_dropped),
            Err(usb::UsbHotswapError::Fido2SessionLost {
                slot_id: 1,
                channel_id: 0xDEAD_BEEF,
            })
        );

        // sexinput tamper refusal.
        let in_s = input::InputHotswapState::new(3);
        let mut ibuf = [0u8; input::MAX_ENCODED_LEN];
        let ilen = in_s.encode(&mut ibuf).unwrap();
        ibuf[20] ^= 0x01;
        assert_eq!(
            input::InputHotswapState::decode(&ibuf[..ilen]),
            Err(input::InputHotswapError::IntegrityMismatch)
        );

        // sexacpi tamper + fail-safe fan floor refusal.
        let mut acpi_s = acpi::AcpiHotswapState::new(4, acpi::PowerProfile::Balanced);
        assert_eq!(
            acpi_s.add_thermal_zone(acpi::ThermalZoneState {
                zone_id: 0,
                temp_millicelsius: 80_000,
                trip_passive_mc: 75_000,
                trip_critical_mc: 100_000,
                fan_pwm_permille: 0, // forbidden at/above passive trip
            }),
            Err(acpi::AcpiHotswapError::FailsafeFanFloorViolated {
                zone_id: 0,
                temp_millicelsius: 80_000,
                trip_passive_mc: 75_000,
            })
        );
        let mut abuf = [0u8; acpi::MAX_ENCODED_LEN];
        let alen = acpi_s.encode(&mut abuf).unwrap();
        abuf[14] ^= 0x80;
        assert_eq!(
            acpi::AcpiHotswapState::decode(&abuf[..alen]),
            Err(acpi::AcpiHotswapError::IntegrityCheckFailed)
        );

        // cufflinks tamper + discoverable-while-powered-off refusal + fail-closed fallback.
        let mut bt_s = bt::CufflinksHotswapState::new(5, false);
        bt_s.discoverable = true;
        assert_eq!(
            bt_s.validate(),
            Err(bt::CufflinksHotswapError::DiscoverableWhilePoweredOff)
        );
        bt_s.sanitize_fail_closed();
        let mut bbuf = [0u8; bt::MAX_ENCODED_LEN];
        let blen = bt_s.encode(&mut bbuf).unwrap();
        bbuf[15] ^= 0x40;
        assert_eq!(
            bt::CufflinksHotswapState::decode(&bbuf[..blen]),
            Err(bt::CufflinksHotswapError::IntegrityCheckFailed)
        );
        let fallback = bt::CufflinksHotswapState::decode_or_fail_closed(&bbuf[..blen]);
        assert!(!fallback.adapter_powered);
        assert!(!fallback.discoverable);
    }

    /// Scenario 8: Security refusal of forged SXKC epoch rollback, stale SXKC epoch,
    /// and Patchwork OTA downgrade / insufficient M-of-N signatures.
    #[test]
    fn e2e_08_security_refusal_forged_sxkc_epoch_rollback_and_patchwork_downgrade() {
        // 1. SXKC rollback epoch (new <= old) refused.
        let bad_capsule = sample_sxkc_capsule(50, 50);
        assert_eq!(
            sxkc::encode_kernel_capsule(&bad_capsule),
            Err(sxkc::SxkcError::RollbackEpoch {
                old_epoch: 50,
                new_epoch: 50,
            })
        );
        let downgrade_capsule = sample_sxkc_capsule(50, 49);
        assert_eq!(
            sxkc::encode_kernel_capsule(&downgrade_capsule),
            Err(sxkc::SxkcError::RollbackEpoch {
                old_epoch: 50,
                new_epoch: 49,
            })
        );

        // 2. Validly sealed SXKC capsule from stale epoch refused by verifier anchor.
        let stale_capsule = sample_sxkc_capsule(40, 41);
        let stale_wire = sxkc::encode_kernel_capsule(&stale_capsule).expect("encode stale");
        assert_eq!(
            sxkc::decode_kernel_capsule_verified(
                &stale_wire,
                sxkc::KernelArch::X86_64,
                42,
                &stale_capsule.header.capability_table_sha256,
            ),
            Err(sxkc::SxkcError::StaleEpoch {
                found_old_epoch: 40,
                min_old_epoch: 42,
            })
        );

        // 3. Patchwork refuses epoch downgrade and 1-of-3 under-threshold signature.
        let mut orch = make_patchwork_2_of_3(42);
        let mut old_bundle = patchwork::SignedOtaBundle::new(
            "ota-downgrade",
            "0.41.0",
            41,
            vec![patchwork::UpdateComponent::microkernel(
                "0.41.0",
                b"old-kernel".to_vec(),
                true,
            )],
        );
        sign_2_of_3(&mut old_bundle);
        assert_eq!(
            orch.apply_live_update(&old_bundle),
            Err(patchwork::OrchestratorError::RollbackEpochRefused {
                current_epoch: 42,
                bundle_epoch: 41,
            })
        );

        let mut single_sig = patchwork::SignedOtaBundle::new(
            "ota-1sig",
            "0.43.0",
            43,
            vec![patchwork::UpdateComponent::microkernel(
                "0.43.0",
                b"new-kernel".to_vec(),
                true,
            )],
        );
        single_sig.sign_with("release-alpha", &RELEASE_KEY_ALPHA);
        assert_eq!(
            orch.apply_live_update(&single_sig),
            Err(patchwork::OrchestratorError::InsufficientSignatures {
                required: 2,
                valid: 1,
            })
        );
        assert_eq!(orch.current_epoch(), 42);
        assert_eq!(orch.reboots_avoided(), 0);
    }

    /// Scenario 9: Security refusal of SXKC capability inflation (both mismatched
    /// internal digest and forged re-sealed capsule against pre-swap frozen digest)
    /// and wire-level SHA-256 tamper.
    #[test]
    fn e2e_09_security_refusal_sxkc_capability_inflation_and_tamper() {
        let mut capsule = sample_sxkc_capsule(41, 42);
        let frozen_cap_digest = capsule.header.capability_table_sha256;

        // 1. Inflating rights without updating header digest fails validate/encode.
        capsule.caps[2].rights_mask |= 0xFFFF_0000;
        assert_eq!(
            sxkc::encode_kernel_capsule(&capsule),
            Err(sxkc::SxkcError::CapabilityTableDigestMismatch)
        );

        // 2. Even if an attacker recomputes header.capability_table_sha256 and
        //    re-seals the outer SHA-256, decode_kernel_capsule_verified against
        //    the pre-swap frozen capability digest refuses inflation.
        capsule.header.capability_table_sha256 =
            sxkc::compute_capability_table_sha256(&capsule.caps);
        let forged_wire =
            sxkc::encode_kernel_capsule(&capsule).expect("self-consistent forged wire");
        assert_eq!(
            sxkc::decode_kernel_capsule_verified(
                &forged_wire,
                sxkc::KernelArch::X86_64,
                41,
                &frozen_cap_digest,
            ),
            Err(sxkc::SxkcError::CapabilityTableDigestMismatch)
        );

        // 3. Bit-flip in serialized SXKC wire fails outer SHA-256 integrity seal.
        let valid_capsule = sample_sxkc_capsule(41, 42);
        let mut wire = sxkc::encode_kernel_capsule(&valid_capsule).expect("encode valid");
        wire[64] ^= 0x01;
        assert_eq!(
            sxkc::decode_kernel_capsule(&wire),
            Err(sxkc::SxkcError::IntegrityMismatch)
        );
    }

    /// Scenario 10: Security refusal of DMA mappings overlapping kernel image or
    /// SXKC capsule RAM, IOMMU root overlap, cross-PD private DMA overlap, and
    /// SXDM wire tampering (while permitting explicit SharedReadOnly cross-PD DMA).
    #[test]
    fn e2e_10_security_refusal_dma_overlap_into_kernel_sxkc_and_cross_pd() {
        // 1. DMA mapping into KernelImage reserved RAM refused.
        let mut bad_kernel_dma = sample_dma_table(41, 42);
        bad_kernel_dma.domains[0].mappings.push(dma::DmaMapping {
            iova: 0x0003_0000_0000,
            phys_addr: 0x0201_0000, // inside KernelImage [0x0200_0000..0x0230_0000)
            size_bytes: 0x0001_0000,
            permissions: dma::DmaPermissions::ReadWrite,
            pinned: true,
        });
        assert_eq!(
            dma::encode_dma_table(&bad_kernel_dma),
            Err(dma::DmaPreserveError::DmaIntoReservedMemory {
                domain_id: 10,
                phys_addr: 0x0201_0000,
                range_kind: dma::ReservedRangeKind::KernelImage,
            })
        );

        // 2. DMA mapping into SxkcCapsule reserved RAM refused.
        let mut bad_sxkc_dma = sample_dma_table(41, 42);
        bad_sxkc_dma.domains[1].mappings.push(dma::DmaMapping {
            iova: 0x0004_0000_0000,
            phys_addr: 0x0100_2000, // inside SxkcCapsule [0x0100_0000..0x0104_0000)
            size_bytes: 0x0000_4000,
            permissions: dma::DmaPermissions::ReadOnly,
            pinned: true,
        });
        assert_eq!(
            dma::encode_dma_table(&bad_sxkc_dma),
            Err(dma::DmaPreserveError::DmaIntoReservedMemory {
                domain_id: 20,
                phys_addr: 0x0100_2000,
                range_kind: dma::ReservedRangeKind::SxkcCapsule,
            })
        );

        // 3. Cross-PD DMA physical overlap without SharedReadOnly refused.
        let mut cross_pd = sample_dma_table(41, 42);
        cross_pd.domains[1].mappings.push(dma::DmaMapping {
            iova: 0x0005_0000_0000,
            phys_addr: 0x0080_4000, // overlaps PD 2's ReadWrite buffer [0x0080_0000..0x0090_0000)
            size_bytes: 0x0000_4000,
            permissions: dma::DmaPermissions::ReadWrite,
            pinned: true,
        });
        assert_eq!(
            dma::encode_dma_table(&cross_pd),
            Err(dma::DmaPreserveError::CrossPdDmaOverlap {
                pd_a: 2,
                pd_b: 3,
                overlap_pa: 0x0080_4000,
            })
        );

        // 4. Explicit SharedReadOnly on both PDs is permitted, and wire tamper is refused.
        let mut shared_ro = sample_dma_table(41, 42);
        shared_ro.domains[0].mappings.push(dma::DmaMapping {
            iova: 0x0006_0000_0000,
            phys_addr: 0x00A0_0000,
            size_bytes: 0x0001_0000,
            permissions: dma::DmaPermissions::SharedReadOnly,
            pinned: true,
        });
        shared_ro.domains[1].mappings.push(dma::DmaMapping {
            iova: 0x0007_0000_0000,
            phys_addr: 0x00A0_0000,
            size_bytes: 0x0001_0000,
            permissions: dma::DmaPermissions::SharedReadOnly,
            pinned: true,
        });
        let mut wire = dma::encode_dma_table(&shared_ro).expect("SharedReadOnly overlap allowed");
        assert_eq!(dma::decode_dma_table(&wire).expect("decode"), shared_ro);
        wire[32] ^= 0x55;
        assert_eq!(
            dma::decode_dma_table(&wire),
            Err(dma::DmaPreserveError::IntegrityMismatch)
        );
    }

    /// Scenario 11: Security refusal on SMP stuck-core park timeout — cleanly aborts
    /// and unparks every previously parked core without downtime.
    #[test]
    fn e2e_11_security_refusal_smp_stuck_core_timeout_clean_unpark_abort() {
        let planner = sample_collision_free_planner();
        let mut sm = handoff::HandoffStateMachine::new();
        let t0 = 500_000u64;

        sm.begin_validating_elf(t0).unwrap();
        sm.plan_and_stage_pages(&planner, t0 + 1_000).unwrap();

        let smp = handoff::SmpRendezvous::with_core_count(16, 0).unwrap();
        sm.begin_parking_smp(smp, t0 + 2_000).unwrap();

        // Cores 1..=14 park quickly; core 15 is stuck.
        for core_id in 1..15u8 {
            let all = sm
                .acknowledge_smp_core(core_id, t0 + 2_000 + u64::from(core_id) * 80)
                .expect("park ack for responsive core");
            assert!(!all);
        }

        // Poll after max_park_us (5_000 us) elapses -> clean abort + unpark all 14 cores.
        let err = sm
            .poll_smp_park(t0 + 2_000 + handoff::DEFAULT_MAX_PARK_US + 1)
            .expect_err("stuck core 15 must trigger SmpParkTimeout");
        assert_eq!(
            err,
            handoff::HandoffError::SmpParkTimeout {
                missing_mask: 1u64 << 15,
                unparked_mask: 0x7FFE, // cores 1..=14
                elapsed_us: handoff::DEFAULT_MAX_PARK_US + 1,
                max_park_us: handoff::DEFAULT_MAX_PARK_US,
            }
        );

        assert_eq!(sm.phase(), handoff::HandoffPhase::Aborted);
        let smp_after = sm.smp_rendezvous().expect("smp tracked");
        assert_eq!(smp_after.state(), handoff::RendezvousState::AbortedUnparked);
        assert_eq!(smp_after.parked_mask(), 0);
        assert!(smp_after.unpark_dispatched());
        assert_eq!(smp_after.last_unparked_mask(), 0x7FFE);

        // Cannot advance to ExportingSxkc after abort.
        assert_eq!(
            sm.begin_exporting_sxkc(t0 + 8_000),
            Err(handoff::HandoffError::InvalidPhaseTransition {
                from: handoff::HandoffPhase::Aborted,
                to: handoff::HandoffPhase::ExportingSxkc,
            })
        );
    }

    /// Scenario 12: ELF64 relocation overlap with protected regions (user PD / DMA /
    /// framebuffer / SXKC) is refused BEFORE parking any CPU, and total `< 50 ms`
    /// handoff budget overrun cleanly aborts and unparks SMP cores.
    #[test]
    fn e2e_12_security_refusal_elf_relocation_overlap_and_handoff_budget_overrun() {
        // Part A: ELF segment overlapping active framebuffer refused before quiesce.
        let mut bad_planner =
            handoff::KernelHandoffPlanner::new(0x0400_0000, 0x0008_0000, 0x0100_0000);
        for reg in sample_protected_regions() {
            bad_planner.add_protected_region(reg);
        }
        bad_planner.add_load_segment(handoff::ElfLoadSegment {
            segment_index: 0,
            scratch_phys: 0x1000_0000,
            dest_phys: 0x0401_0000, // inside fb0-scanout [0x0400_0000..0x0480_0000)
            file_size: 0x0004_0000,
            mem_size: 0x0004_0000,
            flags: handoff::PF_R | handoff::PF_X,
        });

        let mut sm_overlap = handoff::HandoffStateMachine::new();
        sm_overlap.begin_validating_elf(100).unwrap();
        let err = sm_overlap
            .plan_and_stage_pages(&bad_planner, 500)
            .expect_err("framebuffer overlap must be refused");
        assert!(matches!(
            err,
            handoff::HandoffError::ProtectedRegionOverlap {
                segment_index: 0,
                protected_kind: handoff::ProtectedRegionKind::ActiveFramebuffer,
                ..
            }
        ));
        assert_eq!(sm_overlap.phase(), handoff::HandoffPhase::Aborted);
        assert!(sm_overlap.smp_rendezvous().is_none()); // zero CPUs were ever parked

        // Part B: Exceeding < 50 ms total handoff budget cleanly aborts & unparks cores.
        let good_planner = sample_collision_free_planner();
        let mut sm_budget = handoff::HandoffStateMachine::new();
        let t0 = 10_000u64;
        sm_budget.begin_validating_elf(t0).unwrap();
        sm_budget.plan_and_stage_pages(&good_planner, t0 + 10_000).unwrap();
        let smp = handoff::SmpRendezvous::with_core_count(4, 0).unwrap();
        sm_budget.begin_parking_smp(smp, t0 + 20_000).unwrap();
        for c in 1..4u8 {
            sm_budget.acknowledge_smp_core(c, t0 + 20_500).unwrap();
        }
        sm_budget.begin_exporting_sxkc(t0 + 35_000).unwrap();
        // Attempting to jump at +50_000 us breaches strict `< 50 ms` deadline.
        let budget_err = sm_budget
            .begin_jumping_trampoline(t0 + handoff::DEFAULT_HANDOFF_BUDGET_US)
            .expect_err("50 ms boundary must trigger BudgetExceeded");
        assert_eq!(
            budget_err,
            handoff::HandoffError::BudgetExceeded {
                elapsed_us: handoff::DEFAULT_HANDOFF_BUDGET_US,
                budget_us: handoff::DEFAULT_HANDOFF_BUDGET_US,
                phase: handoff::HandoffPhase::ExportingSxkc,
            }
        );
        assert_eq!(sm_budget.phase(), handoff::HandoffPhase::Aborted);
        assert_eq!(
            sm_budget.smp_rendezvous().unwrap().state(),
            handoff::RendezvousState::AbortedUnparked
        );
        assert_eq!(sm_budget.smp_rendezvous().unwrap().parked_mask(), 0);
    }
}
