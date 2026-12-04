// SPDX-License-Identifier: GPL-3.0-only
//! Wave 44 Lane 5 (W44-L5) Standalone E2E Integration & Invariant Test Suite
//! for the 8 Wave 43 Server Superpowers Modules:
//!
//! - `crates/sex-hotswap/src/time_travel_snapshot.rs`
//! - `crates/sex-hotswap/src/live_filter_graft.rs`
//! - `crates/sex-hotswap/src/x9_server_migrate.rs`
//! - `crates/sex-hotswap/src/per_app_virtual_view.rs`
//! - `crates/sex-hotswap/src/shadow_ab_driver.rs`
//! - `crates/sex-ipc-fast/src/capability_membrane.rs`
//! - `apps/spindle/src/live_inspector_ui.rs`
//! - `servers/silk-shell/src/live_migration_hud.rs`
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, zero external crate dependencies,
//! verifiable directly via:
//! `rustc --edition=2021 --test -D warnings tests/e2e_w43_server_superpowers.rs -o /tmp/w44_l5_e2e && /tmp/w44_l5_e2e`

#![forbid(unsafe_code)]

#[path = "../crates/sex-hotswap/src/time_travel_snapshot.rs"]
pub mod time_travel_snapshot;
#[path = "../crates/sex-hotswap/src/live_filter_graft.rs"]
pub mod live_filter_graft;
#[path = "../crates/sex-hotswap/src/x9_server_migrate.rs"]
pub mod x9_server_migrate;
#[path = "../crates/sex-hotswap/src/per_app_virtual_view.rs"]
pub mod per_app_virtual_view;
#[path = "../crates/sex-hotswap/src/shadow_ab_driver.rs"]
pub mod shadow_ab_driver;
#[path = "../crates/sex-ipc-fast/src/capability_membrane.rs"]
pub mod capability_membrane;
#[path = "../apps/spindle/src/live_inspector_ui.rs"]
pub mod live_inspector_ui;
#[path = "../servers/silk-shell/src/live_migration_hud.rs"]
pub mod live_migration_hud;

#[cfg(test)]
mod e2e_w43_tests {
    use crate::capability_membrane::{
        MembraneError, MembraneRegistry, ObjectId, MAX_MEMBRANE_DEPTH, RIGHT_ALL,
    };
    use crate::live_filter_graft::{
        rights as filter_rights, ChainEndpoint, FailPolicy, FilterBehavior, FilterError,
        FilterKind as GraftFilterKind, FilterPipeline, FilterStepOutcome, LiveFilter,
        MessageVerdict, DEFAULT_MAX_CUMULATIVE_LATENCY_US,
    };
    use crate::live_inspector_ui::{
        FilterKind as UiFilterKind, InspectorAction, InspectorError, InspectorOutcome,
        InspectorTab, LiveInspectorState, RewindSlaBadge, ShadowAbStatus,
        RIGHT_AUDIT as UI_RIGHT_AUDIT, RIGHT_CRYPTO as UI_RIGHT_CRYPTO,
        RIGHT_INSPECT as UI_RIGHT_INSPECT, RIGHT_READ as UI_RIGHT_READ,
        RIGHT_TRANSFORM as UI_RIGHT_TRANSFORM, RIGHT_WRITE as UI_RIGHT_WRITE,
    };
    use crate::live_migration_hud::{
        HudEventKind, HudSeverity, LiveMigrationHud, INFO_DURATION_MS, MAX_PROGRESS_PERMILLE,
        MAX_TOASTS, WARNING_DURATION_MS,
    };
    use crate::per_app_virtual_view::{
        AppPdId, ClipboardScope, Ipv4Cidr, MediaViewBounds, MountAccess, MountEntry, NetDirection,
        NetPacket, NetProtocol, NetRule, NetViewPolicy, VfsOverlayView, ViewError,
        VirtualViewRegistry,
    };
    use crate::shadow_ab_driver::{
        DriverInstance, DriverResponse, DriverRole, MirrorOutcome, MismatchKind, MirroredRequest,
        ShadowAbConfig, ShadowAbError, ShadowAbRunner, ShadowAbState, ShadowPolicy,
        SideEffectAttempt, SideEffectKind,
    };
    use crate::time_travel_snapshot::{
        capability_digest_from_mask, sha256 as tt_sha256, snapshot_delta_bytes,
        TimeTravelError, TimeTravelRing, TimelineDirection, DEFAULT_MAX_TOTAL_BYTES,
        INSTANT_REWIND_BUDGET_US,
    };
    use crate::x9_server_migrate::{
        sha256 as x9_sha256, AbortReason, AttestationProof, AttestationRole, ConvergenceReason,
        DirtyPageDelta, FrameError, FrameKind, LocalEndpointBinding, MigrationConfig,
        MigrationError, MigrationFrame, MigrationSession, MigrationState, RemoteEndpointMapping,
        DEFAULT_MAX_CUTOVER_US,
    };

    fn digest_prefix_u64(digest: &[u8; 32]) -> u64 {
        u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ])
    }

    // =========================================================================
    // Scenario 1: Time-Travel Snapshot capture -> fault injection -> < 2 ms
    // instant rewind -> Spindle Live Inspector & Silk-Shell HUD toast ->
    // redo branch pruned on subsequent capture.
    // =========================================================================
    #[test]
    fn e2e_01_time_travel_capture_fault_instant_rewind_inspector_hud_and_branch_prune() {
        let cap_digest = capability_digest_from_mask(0x00FF, b"sexnet-v1");
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES)
            .expect("create time-travel ring");
        let mut inspector = LiveInspectorState::with_default_topology();
        let mut hud = LiveMigrationHud::new();

        // Capture 4 sequential server state checkpoints, mirroring into Spindle Inspector.
        let payloads: [(&str, Vec<u8>); 4] = [
            ("boot-clean", b"sexnet:epoch1:routes=4:state=ok".to_vec()),
            ("post-dhcp", b"sexnet:epoch2:routes=8:state=ok".to_vec()),
            ("tls-ready", b"sexnet:epoch3:routes=12:state=ok".to_vec()),
            ("faulted-routing-table", b"sexnet:epoch4:CORRUPT_TABLE!!!!".to_vec()),
        ];

        let mut cp_ids = Vec::new();
        for (idx, (label, bytes)) in payloads.iter().enumerate() {
            let gen = (idx + 1) as u64;
            let ts_us = 10_000 + gen * 5_000;
            let entry = ring
                .capture_snapshot(gen, ts_us, bytes.clone(), cap_digest, *label)
                .expect("capture snapshot");
            let snap_id = entry.snapshot_id;
            let digest64 = digest_prefix_u64(&entry.payload_sha256);
            cp_ids.push(snap_id);

            let out = inspector
                .dispatch(InspectorAction::CaptureCheckpoint {
                    server: String::from("sexnet"),
                    state_bytes: bytes.len() as u64,
                    captured_at_us: ts_us,
                    label: String::from(*label),
                    state_digest: digest64,
                })
                .expect("mirror capture into Spindle");
            assert_eq!(
                out,
                InspectorOutcome::CheckpointCaptured {
                    server: String::from("sexnet"),
                    checkpoint_id: snap_id,
                    epoch: gen,
                }
            );
        }

        // Verify byte-level diff detects divergence between healthy cp#2 and faulted cp#4.
        let delta = ring
            .diff_snapshots(cp_ids[1], cp_ids[3])
            .expect("diff cp#2 -> cp#4");
        assert!(!delta.identical_payload);
        assert!(delta.changed_bytes > 0);
        assert!(!delta.capability_digest_changed);

        // Also cross-check standalone snapshot_delta_bytes helper.
        let direct_delta = snapshot_delta_bytes(
            ring.get(cp_ids[1]).expect("cp#2"),
            ring.get(cp_ids[3]).expect("cp#4"),
        );
        assert_eq!(delta, direct_delta);

        // Instant < 2 ms rewind from faulted cp#4 back to healthy cp#2 (380 us < 2_000 us).
        let rewind_us = 380u64;
        assert!(rewind_us < INSTANT_REWIND_BUDGET_US);
        let receipt = ring
            .rewind_to(cp_ids[1], cap_digest, rewind_us)
            .expect("instant rewind to cp#2");
        assert_eq!(receipt.rewind_epoch, 1);
        assert_eq!(receipt.direction, TimelineDirection::Rewind);
        assert_eq!(receipt.target_snapshot_id, cp_ids[1]);
        assert_eq!(receipt.previous_snapshot_id, Some(cp_ids[3]));
        assert_eq!(receipt.restored_generation, 2);
        assert_eq!(receipt.superseded_count, 2);
        assert!(receipt.sla_met);
        assert_eq!(receipt.elapsed_us, rewind_us);
        assert_eq!(receipt.restored_state_bytes, payloads[1].1);
        assert_eq!(receipt.verified_payload_sha256, tt_sha256(&payloads[1].1));
        assert_eq!(ring.redo_len(), 2);
        assert_eq!(ring.telemetry().sla_met_count, 1);
        assert_eq!(ring.telemetry().sla_breach_count, 0);

        // Mirror rewind into Spindle Live Inspector and check < 2 ms SLA badge.
        let ui_out = inspector
            .dispatch(InspectorAction::RewindToCheckpoint {
                server: String::from("sexnet"),
                checkpoint_id: cp_ids[1],
                rewind_duration_us: rewind_us,
            })
            .expect("Spindle rewind action");
        assert_eq!(
            ui_out,
            InspectorOutcome::Rewound {
                server: String::from("sexnet"),
                checkpoint_id: cp_ids[1],
                target_epoch: 2,
                duration_us: rewind_us,
                sla_badge: RewindSlaBadge::WithinSla,
            }
        );
        let tt_lines = inspector.render_tab_lines(InspectorTab::TimeTravel);
        assert!(tt_lines.iter().any(|l| l.contains("< 2 ms SLA OK")));
        assert!(inspector.audit_canonical_terminology().is_ok());

        // Emit Silk-Shell HUD toast notification for the rewind.
        let toast_id = hud.enqueue(
            HudEventKind::TimeTravelRewind {
                service: String::from("sexnet"),
                snapshot_id: receipt.target_snapshot_id,
                rewind_us: receipt.elapsed_us,
            },
            50_000,
        );
        assert_eq!(toast_id, 1);
        assert_eq!(hud.active_toasts()[0].severity, HudSeverity::Warning);
        assert!(!hud.active_toasts()[0].focus_stealing);

        let unlocked = hud.render_visible_toasts(false);
        assert_eq!(unlocked.len(), 1);
        assert!(!unlocked[0].redacted);
        let banner = unlocked[0].to_banner_line();
        assert!(banner.contains("sexnet"));
        assert!(banner.contains("380 us"));

        let locked = hud.render_visible_toasts(true);
        assert!(locked[0].redacted);
        assert!(!locked[0].to_banner_line().contains("sexnet"));
        assert!(hud.audit_canonical_terminology().is_ok());

        // Step forward once into cp#3, then rewind back to cp#2.
        let fwd = ring
            .step_forward(cap_digest, 210)
            .expect("step forward to cp#3");
        assert_eq!(fwd.direction, TimelineDirection::Forward);
        assert_eq!(fwd.target_snapshot_id, cp_ids[2]);
        assert_eq!(ring.redo_len(), 1);

        let _ = ring
            .rewind_to(cp_ids[1], cap_digest, 190)
            .expect("rewind back to cp#2");
        assert_eq!(ring.redo_len(), 2);

        // Subsequent capture creates a new timeline branch and prunes the obsolete redo branch.
        let branch_entry = ring
            .capture_snapshot(
                5,
                40_000,
                b"sexnet:epoch5:recovered-branch".to_vec(),
                cap_digest,
                "recovered-branch",
            )
            .expect("capture on new branch");
        assert_eq!(branch_entry.snapshot_id, 5);
        assert_eq!(ring.redo_len(), 0);
        assert_eq!(ring.redo_bytes(), 0);
        assert_eq!(ring.branch_pruned_count(), 2);
        assert_eq!(
            ring.step_forward(cap_digest, 100),
            Err(TimeTravelError::RedoStackEmpty)
        );
        assert!(ring.verify_all_integrity().is_ok());
    }

    // =========================================================================
    // Scenario 2: Time-Travel security & invariant refusals — capability
    // inflation, digest mismatch, SLA breach (>= 2 ms), and byte budget caps.
    // =========================================================================
    #[test]
    fn e2e_02_time_travel_security_refusals_capability_inflation_sla_breach_and_budget() {
        let domain = b"sexfs-cap-domain";
        let wide_caps: u64 = 0b1111;
        let narrowed_caps: u64 = 0b0011;
        let wide_digest = capability_digest_from_mask(wide_caps, domain);

        let mut ring = TimeTravelRing::with_capacity("sexfs", 4, 64)
            .expect("create bounded ring (4 slots, 64 bytes)");

        let cp1_id = ring
            .capture_snapshot(1, 1_000, vec![0x11; 24], wide_digest, "cp-wide-1")
            .expect("cp1")
            .snapshot_id;
        let cp2_id = ring
            .capture_snapshot(2, 2_000, vec![0x22; 24], wide_digest, "cp-wide-2")
            .expect("cp2")
            .snapshot_id;

        // 1. Capability inflation refused when live server's rights were attenuated.
        let err = ring
            .rewind_to_with_cap_mask(cp1_id, wide_caps, narrowed_caps, domain, 250)
            .expect_err("capability inflation must be refused");
        assert_eq!(
            err,
            TimeTravelError::CapabilityInflation {
                snapshot_id: cp1_id,
                snapshot_caps_mask: wide_caps,
                current_caps_mask: narrowed_caps,
                inflated_bits: 0b1100,
            }
        );

        // 2. Capability digest mismatch refused.
        let wrong_digest = capability_digest_from_mask(narrowed_caps, domain);
        assert!(matches!(
            ring.rewind_to(cp1_id, wrong_digest, 250),
            Err(TimeTravelError::CapabilityDigestMismatch { .. })
        ));

        // 3. Rewind SLA breach (>= 2_000 us) refused without mutating timeline head.
        assert_eq!(
            ring.rewind_to(cp1_id, wide_digest, INSTANT_REWIND_BUDGET_US),
            Err(TimeTravelError::RewindSlaExceeded {
                snapshot_id: cp1_id,
                elapsed_us: INSTANT_REWIND_BUDGET_US,
                budget_us: INSTANT_REWIND_BUDGET_US,
            })
        );
        assert_eq!(ring.telemetry().sla_breach_count, 1);
        assert_eq!(ring.latest().expect("head unchanged").snapshot_id, cp2_id);

        // 4. Single snapshot exceeding total byte budget refused without evicting existing entries.
        assert_eq!(
            ring.capture_snapshot(3, 3_000, vec![0x33; 65], wide_digest, "oversized"),
            Err(TimeTravelError::SnapshotExceedsBudget {
                snapshot_bytes: 65,
                max_total_bytes: 64,
            })
        );
        assert_eq!(ring.len(), 2);

        // 5. Capturing a 32-byte snapshot evicts oldest entry by byte budget (24 + 24 + 32 > 64).
        let _ = ring
            .capture_snapshot(3, 3_000, vec![0x33; 32], wide_digest, "cp3-evicts-cp1")
            .expect("cp3");
        assert_eq!(ring.evicted_by_budget(), 1);
        assert!(ring.get(cp1_id).is_none());
        assert!(ring.active_bytes() <= 64);
        assert!(ring.verify_all_integrity().is_ok());
    }

    // =========================================================================
    // Scenario 3: Live Filter graft_filter (PacketInspector + AudioEqVst +
    // FsEncryption) under O(1) MembraneRegistry -> capability non-amplification
    // enforced -> revoking membrane invalidates all filter capabilities in O(1)
    // -> prune_filter reconnects cleanly with zero dropped messages.
    // =========================================================================
    #[test]
    fn e2e_03_live_filter_graft_under_o1_membrane_revocation_and_clean_prune() {
        let channel_rights = filter_rights::READ_PAYLOAD
            | filter_rights::WRITE_PAYLOAD
            | filter_rights::DENY_MESSAGE
            | filter_rights::EMIT_AUDIT
            | filter_rights::CRYPTO_KEYSLOT
            | filter_rights::DSP_SCRATCH;

        // 1. Set up O(1) MembraneRegistry hierarchy: root -> filter_membrane -> grandchild_membrane.
        let mut membranes = MembraneRegistry::new();
        let root_m = membranes
            .create_root_membrane(channel_rights)
            .expect("create root membrane");
        let filter_m = membranes
            .derive_sub_membrane(root_m, channel_rights)
            .expect("derive filter sub-membrane");
        let grandchild_m = membranes
            .derive_sub_membrane(
                filter_m,
                filter_rights::READ_PAYLOAD | filter_rights::EMIT_AUDIT,
            )
            .expect("derive grandchild membrane");

        // Delegate per-filter capabilities bound to filter_m.
        let cap_pkt = membranes
            .delegate_cap(
                filter_m,
                ObjectId(101),
                filter_rights::READ_PAYLOAD | filter_rights::DENY_MESSAGE,
            )
            .expect("delegate PacketInspector cap");
        let cap_eq = membranes
            .delegate_cap(
                filter_m,
                ObjectId(102),
                filter_rights::READ_PAYLOAD
                    | filter_rights::WRITE_PAYLOAD
                    | filter_rights::DSP_SCRATCH,
            )
            .expect("delegate AudioEqVst cap");
        let cap_enc = membranes
            .delegate_cap(
                filter_m,
                ObjectId(103),
                filter_rights::READ_PAYLOAD
                    | filter_rights::WRITE_PAYLOAD
                    | filter_rights::CRYPTO_KEYSLOT,
            )
            .expect("delegate FsEncryption cap");
        let cap_grandchild = membranes
            .delegate_cap(grandchild_m, ObjectId(104), filter_rights::READ_PAYLOAD)
            .expect("delegate grandchild cap");

        // Enforce capability non-amplification across MembraneRegistry, FilterPipeline, and Spindle.
        let rogue_right = 1u64 << 30;
        assert!(matches!(
            membranes.delegate_cap(filter_m, ObjectId(999), channel_rights | rogue_right),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));

        let mut pipe = FilterPipeline::new(
            77,
            1001,
            2002,
            channel_rights,
            DEFAULT_MAX_CUMULATIVE_LATENCY_US,
        );
        let mut inspector = LiveInspectorState::with_default_topology();
        let mut hud = LiveMigrationHud::new();

        // FilterPipeline refuses capability amplification.
        let rogue_filter = LiveFilter::new(
            999,
            GraftFilterKind::PacketInspector,
            channel_rights | rogue_right,
            50,
            FailPolicy::FailClosedDeny,
            1,
            FilterBehavior::InspectOnly,
        );
        assert!(matches!(
            pipe.graft_filter(0, rogue_filter, channel_rights),
            Err(FilterError::CapabilityAmplification { .. })
        ));

        // Spindle Live Inspector refuses capability amplification on net.ingress (no CRYPTO right).
        assert!(matches!(
            inspector.dispatch(InspectorAction::GraftFilter {
                channel: String::from("net.ingress"),
                name: String::from("rogue-crypto"),
                kind: UiFilterKind::FsEncryption,
                rights_mask: UI_RIGHT_READ | UI_RIGHT_CRYPTO,
                latency_us: 40,
            }),
            Err(InspectorError::CapabilityAmplificationRefused { .. })
        ));

        // 2. Graft PacketInspector, AudioEqVst, and FsEncryption into FilterPipeline.
        let f_pkt = LiveFilter::new(
            10,
            GraftFilterKind::PacketInspector,
            cap_pkt.rights_mask,
            120,
            FailPolicy::FailClosedDeny,
            1,
            FilterBehavior::DenyIfContains {
                forbidden_byte: 0xFF,
                reason_code: 403,
            },
        );
        let f_eq = LiveFilter::new(
            20,
            GraftFilterKind::AudioEqVst,
            cap_eq.rights_mask,
            180,
            FailPolicy::FailOpenBypass,
            1,
            FilterBehavior::PrefixTag { tag: *b"EQ24" },
        );
        let f_enc = LiveFilter::new(
            30,
            GraftFilterKind::FsEncryption,
            cap_enc.rights_mask,
            250,
            FailPolicy::FailClosedDeny,
            1,
            FilterBehavior::XorTransform { key: 0x5A },
        );

        pipe.graft_filter(0, f_pkt, channel_rights)
            .expect("graft PacketInspector");
        pipe.graft_filter(1, f_eq, channel_rights)
            .expect("graft AudioEqVst");
        pipe.graft_filter(2, f_enc, channel_rights)
            .expect("graft FsEncryption");
        assert!(pipe.verify_chain_continuity());
        assert_eq!(pipe.cumulative_latency_us(), 550);
        assert_eq!(pipe.restarts(), 0);

        // Mirror grafts into Spindle Inspector and Silk-Shell HUD.
        inspector
            .dispatch(InspectorAction::GraftFilter {
                channel: String::from("net.ingress"),
                name: String::from("pkt-guard"),
                kind: UiFilterKind::PacketInspector,
                rights_mask: UI_RIGHT_READ | UI_RIGHT_INSPECT,
                latency_us: 120,
            })
            .expect("Spindle graft PacketInspector");
        inspector
            .dispatch(InspectorAction::GraftFilter {
                channel: String::from("audio.dsp"),
                name: String::from("eq-vst-24"),
                kind: UiFilterKind::AudioEqVst,
                rights_mask: UI_RIGHT_READ | UI_RIGHT_WRITE | UI_RIGHT_TRANSFORM,
                latency_us: 180,
            })
            .expect("Spindle graft AudioEqVst");
        inspector
            .dispatch(InspectorAction::GraftFilter {
                channel: String::from("fs.block"),
                name: String::from("aes-xts-stream"),
                kind: UiFilterKind::FsEncryption,
                rights_mask: UI_RIGHT_READ | UI_RIGHT_WRITE | UI_RIGHT_CRYPTO | UI_RIGHT_AUDIT,
                latency_us: 250,
            })
            .expect("Spindle graft FsEncryption");

        for (svc, fname) in [
            ("sexnet", "pkt-guard"),
            ("sexaudio", "eq-vst-24"),
            ("sexfs", "aes-xts-stream"),
        ] {
            hud.enqueue(
                HudEventKind::FilterGrafted {
                    service: String::from(svc),
                    filter_name: String::from(fname),
                },
                1_000,
            );
        }

        // 3. Process messages while membrane is live, validating filter capabilities at each stage.
        let filter_caps = [(10u64, cap_pkt), (20u64, cap_eq), (30u64, cap_enc)];
        let verdict = pipe.process_message_with(b"hello", |filter, buf| {
            let (_, cap) = filter_caps
                .iter()
                .find(|(id, _)| *id == filter.filter_id)
                .expect("cap bound to filter");
            if membranes.validate_cap(cap, filter.rights_mask).is_err() {
                return FilterStepOutcome::Deny { reason_code: 401 };
            }
            filter.execute_behavior(buf)
        });
        let expected_encrypted: Vec<u8> = b"EQ24hello".iter().map(|b| b ^ 0x5A).collect();
        assert_eq!(
            verdict,
            MessageVerdict::Delivered {
                payload: expected_encrypted,
                filters_traversed: 3,
                auto_pruned_filters: Vec::new(),
                total_budget_us: 550,
            }
        );

        // Forbidden byte 0xFF is denied by PacketInspector.
        let denied = pipe.process_message(&[0x01, 0xFF, 0x02]);
        assert_eq!(
            denied,
            MessageVerdict::Denied {
                by_filter_id: 10,
                reason_code: 403,
                filters_traversed: 1,
                auto_pruned_filters: Vec::new(),
            }
        );

        // 4. O(1) membrane revocation immediately invalidates ALL 3 filter caps + grandchild cap.
        let post_rev_gen = membranes
            .revoke_membrane(filter_m)
            .expect("revoke filter membrane in O(1)");
        assert!(post_rev_gen >= 2);
        assert!(!membranes.is_membrane_live(filter_m));
        assert!(!membranes.is_membrane_live(grandchild_m));

        assert_eq!(
            membranes.validate_cap(&cap_pkt, filter_rights::READ_PAYLOAD),
            Err(MembraneError::MembraneRevoked(filter_m))
        );
        assert_eq!(
            membranes.validate_cap(&cap_eq, filter_rights::READ_PAYLOAD),
            Err(MembraneError::MembraneRevoked(filter_m))
        );
        assert_eq!(
            membranes.validate_cap(&cap_enc, filter_rights::READ_PAYLOAD),
            Err(MembraneError::MembraneRevoked(filter_m))
        );
        assert_eq!(
            membranes.validate_cap(&cap_grandchild, filter_rights::READ_PAYLOAD),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: grandchild_m,
                revoked_ancestor: filter_m,
            })
        );
        assert!(membranes.verify_invariants().is_ok());

        // 5. Prune all 3 filters cleanly (middle -> head -> tail) and verify zero dropped messages.
        let p_mid = pipe.prune_filter(20).expect("prune AudioEqVst");
        assert_eq!(p_mid.reconnected_upstream, ChainEndpoint::Filter(10));
        assert_eq!(p_mid.reconnected_downstream, ChainEndpoint::Filter(30));
        assert!(pipe.verify_chain_continuity());

        let p_head = pipe.prune_filter(10).expect("prune PacketInspector");
        assert_eq!(p_head.reconnected_upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(p_head.reconnected_downstream, ChainEndpoint::Filter(30));
        assert!(pipe.verify_chain_continuity());

        let p_tail = pipe.prune_filter(30).expect("prune FsEncryption");
        assert_eq!(p_tail.reconnected_upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(
            p_tail.reconnected_downstream,
            ChainEndpoint::BackendServer(2002)
        );
        assert!(pipe.is_empty());
        assert!(pipe.verify_chain_continuity());
        assert_eq!(pipe.dropped_messages(), 0);
        assert_eq!(pipe.restarts(), 0);

        // Post-prune traffic flows directly ClientPd -> BackendServer untouched.
        let direct = pipe.process_message(b"direct-after-prune");
        assert_eq!(
            direct,
            MessageVerdict::Delivered {
                payload: b"direct-after-prune".to_vec(),
                filters_traversed: 0,
                auto_pruned_filters: Vec::new(),
                total_budget_us: 0,
            }
        );

        hud.enqueue(
            HudEventKind::FilterPruned {
                service: String::from("sexfs"),
                filter_name: String::from("aes-xts-stream"),
            },
            1_500,
        );
        assert!(hud.audit_canonical_terminology().is_ok());
        assert!(inspector.audit_canonical_terminology().is_ok());
    }

    // =========================================================================
    // Scenario 4: Live Filter fault isolation (FailOpenBypass auto-prune vs
    // FailClosedDeny retention) and monotonic generation hotswap_filter.
    // =========================================================================
    #[test]
    fn e2e_04_live_filter_fault_isolation_and_hotswap_generation_upgrade() {
        let rights = filter_rights::READ_PAYLOAD
            | filter_rights::WRITE_PAYLOAD
            | filter_rights::DSP_SCRATCH
            | filter_rights::CRYPTO_KEYSLOT;
        let mut pipe = FilterPipeline::new(88, 10, 20, rights, 1_000);

        pipe.graft_filter(
            0,
            LiveFilter::new(
                1,
                GraftFilterKind::PacketInspector,
                filter_rights::READ_PAYLOAD,
                100,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::InspectOnly,
            ),
            rights,
        )
        .expect("graft inspector");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                2,
                GraftFilterKind::AudioEqVst,
                filter_rights::READ_PAYLOAD | filter_rights::DSP_SCRATCH,
                150,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InjectFault { fault_code: 77 },
            ),
            rights,
        )
        .expect("graft faulting AudioEqVst");
        pipe.graft_filter(
            2,
            LiveFilter::new(
                3,
                GraftFilterKind::FsEncryption,
                filter_rights::READ_PAYLOAD
                    | filter_rights::WRITE_PAYLOAD
                    | filter_rights::CRYPTO_KEYSLOT,
                200,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::XorTransform { key: 0x33 },
            ),
            rights,
        )
        .expect("graft FsEncryption");

        // FailOpenBypass filter 2 faults -> bypassed, auto-pruned, downstream filter 3 still runs!
        let v = pipe.process_message(b"audio-frame");
        let expected: Vec<u8> = b"audio-frame".iter().map(|b| b ^ 0x33).collect();
        assert_eq!(
            v,
            MessageVerdict::Delivered {
                payload: expected,
                filters_traversed: 3,
                auto_pruned_filters: vec![2],
                total_budget_us: 300,
            }
        );
        assert_eq!(pipe.len(), 2);
        assert_eq!(pipe.auto_prune_count(), 1);
        assert_eq!(pipe.dropped_messages(), 0);
        assert!(pipe.verify_chain_continuity());

        // Live hotswap filter 3 from gen 1 -> gen 2 with new XOR key 0xA5.
        let hs = pipe
            .hotswap_filter(
                LiveFilter::new(
                    3,
                    GraftFilterKind::FsEncryption,
                    filter_rights::READ_PAYLOAD
                        | filter_rights::WRITE_PAYLOAD
                        | filter_rights::CRYPTO_KEYSLOT,
                    220,
                    FailPolicy::FailClosedDeny,
                    2,
                    FilterBehavior::XorTransform { key: 0xA5 },
                ),
                rights,
            )
            .expect("hotswap filter 3 to gen 2");
        assert_eq!(hs.old_generation, 1);
        assert_eq!(hs.new_generation, 2);

        // Stale generation hotswap is refused.
        assert_eq!(
            pipe.hotswap_filter(
                LiveFilter::new(
                    3,
                    GraftFilterKind::FsEncryption,
                    filter_rights::READ_PAYLOAD,
                    100,
                    FailPolicy::FailClosedDeny,
                    2,
                    FilterBehavior::InspectOnly,
                ),
                rights,
            ),
            Err(FilterError::StaleGeneration {
                filter_id: 3,
                current_generation: 2,
                proposed_generation: 2,
            })
        );

        // Hotswap PacketInspector (FailClosedDeny) into a fault state -> denies and stays attached.
        pipe.hotswap_filter(
            LiveFilter::new(
                1,
                GraftFilterKind::PacketInspector,
                filter_rights::READ_PAYLOAD,
                100,
                FailPolicy::FailClosedDeny,
                2,
                FilterBehavior::InjectFault { fault_code: 909 },
            ),
            rights,
        )
        .expect("hotswap filter 1 to faulting gen 2");

        let fault_v = pipe.process_message(b"blocked");
        assert_eq!(
            fault_v,
            MessageVerdict::FaultDenied {
                by_filter_id: 1,
                fault_code: 909,
                filters_traversed: 1,
                auto_pruned_filters: Vec::new(),
            }
        );
        assert!(pipe.get_filter(1).is_some());
        assert_eq!(pipe.restarts(), 0);
    }

    // =========================================================================
    // Scenario 5: Cross-Machine X9 + SXSX Live Migration — mutual Collar
    // HMAC-SHA256 attestation -> iterative pre-copy dirty-delta convergence ->
    // < 15 ms stop-and-copy cutover -> Silk-Shell HUD progress & lock-screen
    // privacy redaction.
    // =========================================================================
    #[test]
    fn e2e_05_x9_sxsx_live_migration_attestation_precopy_cutover_and_hud_redaction() {
        let shared_secret = b"collar-cluster-shared-key-w43-v1";
        let policy_digest = x9_sha256(b"collar-policy:strict-v1");
        let cap_digest_a = x9_sha256(b"endpoint-cap:sexaudio-ctrl");
        let cap_digest_b = x9_sha256(b"endpoint-cap:sexaudio-pcm");

        let mut session = MigrationSession::new(
            7001,
            101,
            202,
            42,
            10,
            policy_digest,
            MigrationConfig::default(),
        )
        .expect("create X9 migration session");
        assert_eq!(session.state(), MigrationState::Idle);
        assert!(session.source_is_live());

        session
            .register_local_endpoint(LocalEndpointBinding {
                local_endpoint_id: 500,
                service_id: 42,
                capability_digest: cap_digest_a,
            })
            .expect("register ctrl endpoint");
        session
            .register_local_endpoint(LocalEndpointBinding {
                local_endpoint_id: 501,
                service_id: 42,
                capability_digest: cap_digest_b,
            })
            .expect("register pcm endpoint");

        // 1. Mutual Collar HMAC-SHA256 attestation wrapped inside SXMG v1 wire frames.
        session.begin_attestation().expect("begin attestation");
        let src_proof = AttestationProof::sign(
            shared_secret,
            7001,
            101,
            202,
            policy_digest,
            1_001,
            AttestationRole::Source,
        );
        let dst_proof = AttestationProof::sign(
            shared_secret,
            7001,
            202,
            101,
            policy_digest,
            1_002,
            AttestationRole::Target,
        );

        let req_wire = MigrationFrame {
            kind: FrameKind::AttestRequest,
            session_id: 7001,
            src_node_id: 101,
            dst_node_id: 202,
            nonce: 1_001,
            sequence: 1,
            payload: src_proof.encode_payload().to_vec(),
        }
        .encode()
        .expect("encode AttestRequest");
        let resp_wire = MigrationFrame {
            kind: FrameKind::AttestResponse,
            session_id: 7001,
            src_node_id: 202,
            dst_node_id: 101,
            nonce: 1_002,
            sequence: 2,
            payload: dst_proof.encode_payload().to_vec(),
        }
        .encode()
        .expect("encode AttestResponse");

        let decoded_src = AttestationProof::decode_payload(
            &MigrationFrame::decode(&req_wire)
                .expect("decode AttestRequest")
                .payload,
        )
        .expect("decode source proof");
        let decoded_dst = AttestationProof::decode_payload(
            &MigrationFrame::decode(&resp_wire)
                .expect("decode AttestResponse")
                .payload,
        )
        .expect("decode target proof");

        session
            .verify_mutual_attestation(&decoded_src, &decoded_dst, shared_secret)
            .expect("mutual Collar attestation succeeds");
        assert!(session.attestation_verified());
        assert_eq!(session.state(), MigrationState::PreCopyRounds);

        // 2. Iterative pre-copy dirty-delta convergence + Silk-Shell HUD progress.
        let mut hud = LiveMigrationHud::new();
        let rounds: [(u64, u64, u16); 3] = [
            (2_001, 192 * 1024, 333),
            (2_002, 96 * 1024, 720),
            (2_003, 32 * 1024, 950), // <= 64 KiB cutover threshold -> converges!
        ];

        for (idx, (nonce, remaining, permille)) in rounds.iter().enumerate() {
            let deltas = [
                DirtyPageDelta {
                    page_index: (idx as u64) * 2,
                    byte_len: 4_096,
                    delta_digest: x9_sha256(&[(idx + 1) as u8; 16]),
                },
                DirtyPageDelta {
                    page_index: (idx as u64) * 2 + 1,
                    byte_len: 4_096,
                    delta_digest: x9_sha256(&[(idx + 11) as u8; 16]),
                },
            ];
            let report = session
                .submit_precopy_round(*nonce, &deltas, *remaining)
                .expect("submit precopy round");
            if idx < 2 {
                assert!(!report.converged);
            } else {
                assert!(report.converged);
                assert_eq!(
                    report.convergence_reason,
                    Some(ConvergenceReason::BelowThreshold)
                );
            }
            hud.enqueue(
                HudEventKind::X9MigrationProgress {
                    service: String::from("sexaudio"),
                    target_node: String::from("workstation-beta-202"),
                    progress_permille: *permille,
                },
                10_000 + (idx as u64) * 250,
            );
        }

        // 3. < 15 ms stop-and-copy & target hydration cutover.
        let quiesce_start_us = 1_000_000u64;
        let final_capsule_digest = x9_sha256(b"sxsx-capsule:sexaudio:gen11");
        session
            .begin_quiesce_stop_and_copy(quiesce_start_us)
            .expect("begin quiesce stop-and-copy");
        session
            .complete_stop_and_copy(
                3_001,
                final_capsule_digest,
                16 * 1024,
                quiesce_start_us + 4_200,
            )
            .expect("complete stop-and-copy within budget");
        assert_eq!(session.state(), MigrationState::TargetHydrate);

        let mappings = [
            RemoteEndpointMapping {
                local_endpoint_id: 500,
                remote_endpoint_id: 9500,
                x9_channel_id: 800,
            },
            RemoteEndpointMapping {
                local_endpoint_id: 501,
                remote_endpoint_id: 9501,
                x9_channel_id: 801,
            },
        ];
        let cutover = session
            .commit_cutover(
                3_002,
                final_capsule_digest,
                &mappings,
                quiesce_start_us + 8_900,
            )
            .expect("commit cutover within 15 ms");
        assert!(cutover.cutover_duration_us < DEFAULT_MAX_CUTOVER_US);
        assert_eq!(cutover.cutover_duration_us, 8_900);
        assert_eq!(cutover.new_generation_epoch, 11);
        assert_eq!(cutover.proxy_handles.len(), 2);
        assert_eq!(cutover.proxy_handles[0].capability_digest, cap_digest_a);
        assert_eq!(cutover.proxy_handles[1].capability_digest, cap_digest_b);
        assert_eq!(session.state(), MigrationState::CutoverCommit);
        assert!(!session.source_is_live());

        // 4. Emit X9MigrationCommitted toast and verify unlocked vs lock-screen redaction.
        hud.enqueue(
            HudEventKind::X9MigrationCommitted {
                service: String::from("sexaudio"),
                target_node: String::from("workstation-beta-202"),
            },
            11_000,
        );

        let unlocked = hud.render_visible_toasts(false);
        let committed_unlocked = unlocked.last().expect("committed toast");
        assert_eq!(
            committed_unlocked.progress_permille,
            Some(MAX_PROGRESS_PERMILLE)
        );
        let unlocked_line = committed_unlocked.to_banner_line();
        assert!(unlocked_line.contains("sexaudio"));
        assert!(unlocked_line.contains("workstation-beta-202"));
        assert!(unlocked_line.contains("[##########] 100.0%"));

        let locked = hud.render_visible_toasts(true);
        for toast in &locked {
            assert!(toast.redacted);
            let line = toast.to_banner_line();
            assert!(!line.contains("sexaudio"));
            assert!(!line.contains("workstation-beta-202"));
        }
        assert!(hud.audit_canonical_terminology().is_ok());
    }

    // =========================================================================
    // Scenario 6: X9 Migration failure safety — network drop before commit,
    // cutover budget overrun, forged attestation MAC, replay, and frame tamper
    // all leave source server live (AbortedSourceLive, zero data loss).
    // =========================================================================
    #[test]
    fn e2e_06_x9_migration_network_drop_and_security_failures_keep_source_live() {
        let secret = b"collar-secret-drop-test";
        let policy = x9_sha256(b"collar-policy:v1");
        let cap = x9_sha256(b"cap:sexfs");

        // A. Network drop during TargetHydrate (just before commit) -> AbortedSourceLive.
        let mut s_drop =
            MigrationSession::new(8001, 1, 2, 10, 1, policy, MigrationConfig::default())
                .expect("session");
        s_drop
            .register_local_endpoint(LocalEndpointBinding {
                local_endpoint_id: 11,
                service_id: 10,
                capability_digest: cap,
            })
            .expect("register ep");
        s_drop.begin_attestation().expect("attest");
        let p_src = AttestationProof::sign(secret, 8001, 1, 2, policy, 10, AttestationRole::Source);
        let p_dst = AttestationProof::sign(secret, 8001, 2, 1, policy, 11, AttestationRole::Target);
        s_drop
            .verify_mutual_attestation(&p_src, &p_dst, secret)
            .expect("verify");
        s_drop
            .submit_precopy_round(12, &[], 16 * 1024)
            .expect("converged precopy");
        s_drop.begin_quiesce_stop_and_copy(50_000).expect("quiesce");
        s_drop
            .complete_stop_and_copy(13, x9_sha256(b"capsule"), 4_096, 55_000)
            .expect("stop-and-copy");
        assert_eq!(s_drop.state(), MigrationState::TargetHydrate);

        let resume = s_drop.on_network_drop().expect("network drop abort");
        assert_eq!(resume.aborted_from, MigrationState::TargetHydrate);
        assert_eq!(resume.reason, AbortReason::NetworkDrop);
        assert!(resume.source_live);
        assert_eq!(resume.data_loss_bytes, 0);
        assert_eq!(resume.preserved_local_endpoints, 1);
        assert_eq!(s_drop.state(), MigrationState::AbortedSourceLive);
        assert!(s_drop.source_is_live());
        assert!(s_drop.rebound_proxies().is_empty());

        // Surface abort in Silk-Shell HUD and verify lock-screen redaction.
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::X9MigrationAbortedSourceLive {
                service: String::from("sexfs"),
                target_node: String::from("node-edge-99"),
                reason: String::from("transport drop before commit"),
            },
            20_000,
        );
        assert_eq!(hud.active_toasts()[0].severity, HudSeverity::Warning);
        let locked_abort = hud.render_visible_toasts(true)[0].to_banner_line();
        assert!(!locked_abort.contains("sexfs"));
        assert!(!locked_abort.contains("node-edge-99"));
        assert!(!locked_abort.contains("transport drop before commit"));

        // B. Cutover budget overrun (> 15_000 us) aborts to AbortedSourceLive.
        let mut s_slow =
            MigrationSession::new(8002, 1, 2, 10, 1, policy, MigrationConfig::default())
                .expect("session");
        s_slow.begin_attestation().expect("attest");
        let ps = AttestationProof::sign(secret, 8002, 1, 2, policy, 20, AttestationRole::Source);
        let pd = AttestationProof::sign(secret, 8002, 2, 1, policy, 21, AttestationRole::Target);
        s_slow
            .verify_mutual_attestation(&ps, &pd, secret)
            .expect("verify");
        s_slow.submit_precopy_round(22, &[], 0).expect("converge");
        s_slow.begin_quiesce_stop_and_copy(100_000).expect("quiesce");
        assert_eq!(
            s_slow.complete_stop_and_copy(23, x9_sha256(b"cap"), 1024, 116_500),
            Err(MigrationError::CutoverBudgetExceeded {
                elapsed_us: 16_500,
                budget_us: DEFAULT_MAX_CUTOVER_US,
            })
        );
        assert_eq!(s_slow.state(), MigrationState::AbortedSourceLive);
        assert!(s_slow.source_is_live());

        // C. Forged MAC refuses migration before a single state byte leaves source.
        let mut s_forged =
            MigrationSession::new(8003, 1, 2, 10, 1, policy, MigrationConfig::default())
                .expect("session");
        s_forged.begin_attestation().expect("attest");
        let p_ok = AttestationProof::sign(secret, 8003, 1, 2, policy, 30, AttestationRole::Source);
        let mut p_bad =
            AttestationProof::sign(secret, 8003, 2, 1, policy, 31, AttestationRole::Target);
        p_bad.mac_tag[0] ^= 0x80;
        assert_eq!(
            s_forged.verify_mutual_attestation(&p_ok, &p_bad, secret),
            Err(MigrationError::AttestationMacInvalid)
        );
        assert_eq!(s_forged.state(), MigrationState::AbortedSourceLive);
        assert_eq!(s_forged.total_bytes_transferred(), 0);
        assert!(s_forged.source_is_live());

        // D. Bit-flipped SXMG frame fails SHA-256 trailer check.
        let mut wire = MigrationFrame {
            kind: FrameKind::PreCopyDelta,
            session_id: 8003,
            src_node_id: 1,
            dst_node_id: 2,
            nonce: 99,
            sequence: 1,
            payload: b"delta-bytes".to_vec(),
        }
        .encode()
        .expect("encode frame");
        wire[50] ^= 0x01;
        assert_eq!(
            MigrationFrame::decode(&wire),
            Err(FrameError::IntegrityCheckFailed)
        );
    }

    // =========================================================================
    // Scenario 7: Per-App Virtualized Server Views — two apps isolated in CoW
    // VFS overlays + network airgap vs filtered namespace + fail-closed
    // display/mic/clipboard sandbox.
    // =========================================================================
    #[test]
    fn e2e_07_per_app_virtual_views_cow_isolation_airgap_and_fail_closed_media() {
        let mut reg = VirtualViewRegistry::new();
        reg.seed_base_file(1, "bin/service", b"ELF-BINARY-V1".to_vec())
            .expect("seed /app/bin/service");
        reg.seed_base_file(2, "config.toml", b"mode = \"default\"\n".to_vec())
            .expect("seed /data/config.toml");
        reg.seed_base_file(2, "shared.txt", b"base-shared-content".to_vec())
            .expect("seed /data/shared.txt");

        let make_vfs = || {
            let mut vfs = VfsOverlayView::new();
            vfs.add_mount(MountEntry::new("/app", 1, MountAccess::ReadOnly, 0).expect("m1"))
                .expect("add /app");
            vfs.add_mount(MountEntry::new("/data", 2, MountAccess::CopyOnWrite, 1024).expect("m2"))
                .expect("add /data");
            vfs.add_mount(MountEntry::new("/tmp", 0, MountAccess::CopyOnWrite, 512).expect("m3"))
                .expect("add /tmp");
            vfs
        };

        let app_airgap = AppPdId::new(10);
        let app_net = AppPdId::new(20);

        // App 10: strictly airgapped network + fail-closed media.
        reg.register_view(
            app_airgap,
            make_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .expect("register airgapped app");

        // App 20: filtered network (isolated loopback + 198.51.100.0/24 TCP:443) + fail-closed media.
        let mut net20 = NetViewPolicy::filtered(true);
        net20
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([198, 51, 100, 0], 24).expect("cidr"),
                    443,
                    443,
                )
                .expect("rule"),
            )
            .expect("add rule");
        reg.register_view(app_net, make_vfs(), net20, MediaViewBounds::default())
            .expect("register filtered app");

        // 1. CoW VFS isolation between App 10 and App 20.
        reg.vfs_write(app_airgap, "/data/config.toml", b"mode = \"vault\"\n".to_vec())
            .expect("app 10 CoW write");
        reg.vfs_delete(app_airgap, "/data/shared.txt")
            .expect("app 10 whiteout delete");
        reg.vfs_write(app_airgap, "/tmp/secret.key", b"PRIVATE-KEY".to_vec())
            .expect("app 10 /tmp write");

        assert_eq!(
            reg.vfs_read(app_airgap, "/data/config.toml").expect("read 10"),
            b"mode = \"vault\"\n"
        );
        assert_eq!(
            reg.vfs_read(app_airgap, "/data/shared.txt"),
            Err(ViewError::FileNotFound)
        );

        // App 20 sees completely untouched base files and cannot see App 10's /tmp file.
        assert_eq!(
            reg.vfs_read(app_net, "/data/config.toml").expect("read 20"),
            b"mode = \"default\"\n"
        );
        assert_eq!(
            reg.vfs_read(app_net, "/data/shared.txt").expect("read 20 shared"),
            b"base-shared-content"
        );
        assert_eq!(
            reg.vfs_read(app_net, "/tmp/secret.key"),
            Err(ViewError::FileNotFound)
        );

        // Path escape, read-only mount write, and CoW quota enforcement.
        assert_eq!(
            reg.vfs_read(app_airgap, "/data/../etc/passwd"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(
            reg.vfs_read(app_airgap, "/apple/secret"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(
            reg.vfs_write(app_airgap, "/app/bin/service", b"tamper".to_vec()),
            Err(ViewError::ReadOnlyMount)
        );
        assert_eq!(
            reg.vfs_write(app_airgap, "/tmp/too-big", vec![0u8; 600]),
            Err(ViewError::QuotaExceeded)
        );

        // 2. Network airgap vs isolated loopback & CIDR allowlist.
        let pkt_https = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [198, 51, 100, 42],
            port: 443,
            target_loopback_pd: None,
        };
        let pkt_loop_self_10 = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [127, 0, 0, 1],
            port: 8080,
            target_loopback_pd: Some(app_airgap),
        };
        let pkt_loop_self_20 = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [127, 0, 0, 1],
            port: 8080,
            target_loopback_pd: Some(app_net),
        };
        assert_eq!(
            reg.check_net_packet(app_airgap, &pkt_https),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(
            reg.check_net_packet(app_airgap, &pkt_loop_self_10),
            Err(ViewError::NetworkDenied)
        );
        assert!(reg.check_net_packet(app_net, &pkt_https).is_ok());
        assert!(reg.check_net_packet(app_net, &pkt_loop_self_20).is_ok());
        // Cross-app loopback to App 10 from App 20 is strictly denied.
        assert_eq!(
            reg.check_net_packet(app_net, &pkt_loop_self_10),
            Err(ViewError::NetworkDenied)
        );

        // 3. Fail-closed display/mic/audio/clipboard sandbox + surface clamping.
        assert_eq!(
            reg.clamp_display_surface(app_airgap, 3840, 2160).expect("clamp"),
            (1920, 1080)
        );
        assert_eq!(
            reg.check_screen_capture(app_airgap),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_mic_capture(app_airgap),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_audio_playback(app_airgap),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_clipboard(app_airgap, ClipboardScope::AppLocalOnly),
            Err(ViewError::MediaPermissionDenied)
        );
    }

    // =========================================================================
    // Scenario 8: Monotonic child-view derivation refuses EVERY escalation
    // across VFS, network, and media, and cascades revocation to descendants.
    // =========================================================================
    #[test]
    fn e2e_08_per_app_monotonic_child_derivation_refuses_escalations_and_cascades_revoke() {
        let mut reg = VirtualViewRegistry::new();
        let parent_id = AppPdId::new(100);

        let mut parent_vfs = VfsOverlayView::new();
        parent_vfs
            .add_mount(MountEntry::new("/app", 1, MountAccess::ReadOnly, 0).expect("m1"))
            .expect("add /app");
        parent_vfs
            .add_mount(MountEntry::new("/data", 2, MountAccess::CopyOnWrite, 4096).expect("m2"))
            .expect("add /data");

        let mut parent_net = NetViewPolicy::filtered(true);
        parent_net
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 0, 0, 0], 16).expect("cidr"),
                    80,
                    443,
                )
                .expect("rule"),
            )
            .expect("add rule");

        let parent_media = MediaViewBounds {
            max_surface_width: 1280,
            max_surface_height: 720,
            max_surfaces: 2,
            allow_screen_capture: false,
            allow_mic_capture: false,
            allow_audio_playback: true,
            clipboard: ClipboardScope::ReadOnlyHost,
        };

        reg.register_view(parent_id, parent_vfs.clone(), parent_net.clone(), parent_media)
            .expect("register parent");

        // Escalation 1: VFS mount mode RO -> CoW.
        let mut vfs_esc_rw = VfsOverlayView::new();
        vfs_esc_rw
            .add_mount(MountEntry::new("/app", 1, MountAccess::CopyOnWrite, 128).expect("m"))
            .expect("add");
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                vfs_esc_rw,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::fail_closed(640, 480, 1),
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalation 2: VFS CoW quota > parent quota.
        let mut vfs_esc_quota = VfsOverlayView::new();
        vfs_esc_quota
            .add_mount(MountEntry::new("/data", 2, MountAccess::CopyOnWrite, 8192).expect("m"))
            .expect("add");
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                vfs_esc_quota,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::fail_closed(640, 480, 1),
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalation 3: Network CIDR broader than parent (/8 vs /16).
        let mut net_esc_cidr = NetViewPolicy::filtered(false);
        net_esc_cidr
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 0, 0, 0], 8).expect("cidr"),
                    443,
                    443,
                )
                .expect("rule"),
            )
            .expect("add");
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                parent_vfs.clone(),
                net_esc_cidr,
                parent_media,
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalation 4: Media screen capture or clipboard escalation.
        let mut media_esc = parent_media;
        media_esc.allow_screen_capture = true;
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                parent_vfs.clone(),
                NetViewPolicy::offline_airgap(),
                media_esc,
            ),
            Err(ViewError::EscalationDenied)
        );
        let mut clip_esc = parent_media;
        clip_esc.clipboard = ClipboardScope::ReadWriteHost;
        assert_eq!(
            reg.derive_child_view(
                parent_id,
                AppPdId::new(101),
                parent_vfs.clone(),
                NetViewPolicy::offline_airgap(),
                clip_esc,
            ),
            Err(ViewError::EscalationDenied)
        );
        assert_eq!(reg.telemetry().escalations_denied, 5);

        // Valid monotonic attenuation: child -> grandchild.
        let mut child_vfs = VfsOverlayView::new();
        child_vfs
            .add_mount(MountEntry::new("/data", 2, MountAccess::ReadOnly, 0).expect("m"))
            .expect("add");
        let mut child_net = NetViewPolicy::filtered(false);
        child_net
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 0, 1, 0], 24).expect("cidr"),
                    443,
                    443,
                )
                .expect("rule"),
            )
            .expect("add");
        let child_media = MediaViewBounds {
            max_surface_width: 640,
            max_surface_height: 480,
            max_surfaces: 1,
            allow_screen_capture: false,
            allow_mic_capture: false,
            allow_audio_playback: false,
            clipboard: ClipboardScope::AppLocalOnly,
        };
        let child_id = AppPdId::new(101);
        let grandchild_id = AppPdId::new(102);

        reg.derive_child_view(parent_id, child_id, child_vfs.clone(), child_net, child_media)
            .expect("derive strictly attenuated child");
        reg.derive_child_view(
            child_id,
            grandchild_id,
            child_vfs,
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::fail_closed(320, 240, 1),
        )
        .expect("derive strictly attenuated grandchild");
        assert_eq!(reg.active_view_count(), 3);

        // Cascading revocation invalidates parent, child, and grandchild atomically.
        let revoked_n = reg
            .revoke_view(parent_id, true)
            .expect("cascade revoke parent");
        assert_eq!(revoked_n, 3);
        assert_eq!(reg.active_view_count(), 0);
        assert_eq!(
            reg.get_active_view(grandchild_id),
            Err(ViewError::ViewRevoked(grandchild_id))
        );
    }

    // =========================================================================
    // Scenario 9: Live Shadow-Canary A/B Driver Runner — mirrored traffic
    // parity -> shadow side-effect violation immediately triggers
    // PrunedSideEffectViolation -> clean candidate promotes via hotswap and
    // updates Spindle Inspector & Silk-Shell HUD.
    // =========================================================================
    #[test]
    fn e2e_09_shadow_ab_side_effect_prune_then_clean_candidate_hotswap_promotion() {
        let cfg = ShadowAbConfig {
            min_requests: 16,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let primary = DriverInstance::new(1, 1, "sexnvme-v1", 0x1001, DriverRole::Primary);
        let mut runner = ShadowAbRunner::new(primary, cfg).expect("create ShadowAbRunner");
        let mut inspector = LiveInspectorState::with_default_topology();
        let mut hud = LiveMigrationHud::new();

        // Phase A: Graft rogue shadow candidate that attempts a forbidden MMIO write.
        let rogue = DriverInstance::new(2, 2, "sexnvme-v2-rogue", 0x2002, DriverRole::Shadow);
        runner.graft_shadow(rogue).expect("graft rogue shadow");
        inspector
            .dispatch(InspectorAction::StartShadowAb {
                service: String::from("sexnvme"),
                primary_driver: String::from("sexnvme-v1"),
                shadow_driver: String::from("sexnvme-v2-rogue"),
                min_samples_for_promote: 16,
                max_regression_bps_for_promote: 500,
            })
            .expect("Spindle start shadow A/B");

        for i in 1..=5u64 {
            let h = [i as u8; 32];
            let out = runner
                .mirror_request(
                    MirroredRequest {
                        request_id: i,
                        opcode: 0x02,
                        payload_len: 4096,
                        timestamp_us: i * 1_000,
                    },
                    DriverResponse::clean(0, h, 1_000, 4096),
                    DriverResponse::clean(0, h, 900, 4096),
                )
                .expect("mirror clean request");
            assert_eq!(out, MirrorOutcome::Matched);
        }
        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert_eq!(runner.virtual_sink().total_captured(), 5);

        // Request 6: rogue shadow attempts a direct MMIO BAR write -> immediate prune!
        let violation = SideEffectAttempt {
            request_id: 6,
            kind: SideEffectKind::MmioWrite,
            target_addr: 0xFED0_0040,
            len: 4,
            timestamp_us: 6_000,
        };
        let out = runner
            .mirror_request(
                MirroredRequest {
                    request_id: 6,
                    opcode: 0x02,
                    payload_len: 4096,
                    timestamp_us: 6_000,
                },
                DriverResponse::clean(0, [6u8; 32], 1_000, 4096),
                DriverResponse::clean(0, [6u8; 32], 900, 4096).with_side_effect(violation),
            )
            .expect("intercept shadow side effect");
        assert_eq!(out, MirrorOutcome::PruneShadowSideEffectViolation(violation));
        assert_eq!(runner.state(), ShadowAbState::PrunedSideEffectViolation);
        assert!(runner.shadow().is_none());
        assert_eq!(runner.side_effect_violations(), 1);
        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert_eq!(runner.virtual_sink().blocked_side_effects(), 1);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));

        // Reflect prune in Spindle and rollback alert in Silk-Shell HUD.
        inspector
            .dispatch(InspectorAction::PruneShadow {
                service: String::from("sexnvme"),
            })
            .expect("Spindle prune rogue shadow");
        assert_eq!(
            inspector.shadow_session("sexnvme").expect("sess").status,
            ShadowAbStatus::Pruned
        );
        hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("sexnvme"),
                reason: String::from("shadow MMIO side-effect violation"),
            },
            10_000,
        );

        // Phase B: Reset runner, graft clean faster candidate, achieve 100% parity -> promote via hotswap!
        runner.reset_to_inactive().expect("reset runner");
        let clean = DriverInstance::new(3, 3, "sexnvme-v2-clean", 0x3003, DriverRole::Shadow);
        runner.graft_shadow(clean).expect("graft clean shadow");
        inspector
            .dispatch(InspectorAction::StartShadowAb {
                service: String::from("sexnvme"),
                primary_driver: String::from("sexnvme-v1"),
                shadow_driver: String::from("sexnvme-v2-clean"),
                min_samples_for_promote: 16,
                max_regression_bps_for_promote: 500,
            })
            .expect("Spindle restart shadow A/B");

        for i in 1..=16u64 {
            let h = [(i + 100) as u8; 32];
            let out = runner
                .mirror_request(
                    MirroredRequest {
                        request_id: 100 + i,
                        opcode: 0x02,
                        payload_len: 4096,
                        timestamp_us: 20_000 + i * 1_000,
                    },
                    DriverResponse::clean(0, h, 1_000, 4096),
                    DriverResponse::clean(0, h, 750, 4096),
                )
                .expect("mirror clean parity");
            if i < 16 {
                assert_eq!(out, MirrorOutcome::Matched);
            } else {
                assert_eq!(out, MirrorOutcome::ReadyToPromote);
            }
        }
        assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);
        assert_eq!(runner.virtual_sink().external_commits(), 0);

        let receipt = runner.promote_shadow().expect("promote clean shadow");
        assert_eq!(runner.state(), ShadowAbState::PromotedViaHotswap);
        assert_eq!(receipt.promoted_primary.id, 3);
        assert_eq!(receipt.promoted_primary.version_tag, "sexnvme-v2-clean");
        assert_eq!(receipt.pruned_old_primary.id, 1);
        assert_eq!(runner.primary().id, 3);

        // Sync telemetry & promote in Spindle Live Inspector.
        inspector
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: String::from("sexnvme"),
                samples_delta: receipt.total_mirrored,
                mismatches_delta: 0,
                primary_p99_us: receipt.latency_comparison.primary.p99_us,
                shadow_p99_us: receipt.latency_comparison.shadow.p99_us,
            })
            .expect("record shadow telemetry");
        let promo_out = inspector
            .dispatch(InspectorAction::PromoteViaHotswap {
                service: String::from("sexnvme"),
            })
            .expect("Spindle promote via hotswap");
        assert_eq!(
            promo_out,
            InspectorOutcome::ShadowPromotedViaHotswap {
                service: String::from("sexnvme"),
                new_primary_driver: String::from("sexnvme-v2-clean"),
                p99_speedup_bps: 2_500, // (1000 - 750) / 1000 = +25.00%
            }
        );
        let sess = inspector.shadow_session("sexnvme").expect("sess");
        assert_eq!(sess.status, ShadowAbStatus::Promoted);
        assert_eq!(sess.primary_driver, "sexnvme-v2-clean");
        assert_eq!(sess.promotions_count, 1);
        assert!(inspector.audit_canonical_terminology().is_ok());

        hud.enqueue(
            HudEventKind::ServerHotswapCompleted {
                service: String::from("sexnvme"),
                quiesce_us: 640,
                generation: receipt.promoted_primary.generation,
            },
            30_000,
        );
        assert!(hud.audit_canonical_terminology().is_ok());
    }

    // =========================================================================
    // Scenario 10: Shadow A/B mismatch, latency regression, and out-of-band
    // disk write interception + Spindle promotion gate refusals.
    // =========================================================================
    #[test]
    fn e2e_10_shadow_ab_mismatch_regression_oob_side_effect_and_inspector_gates() {
        let cfg = ShadowAbConfig {
            min_requests: 8,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(
            DriverInstance::new(1, 1, "sexnet-v1", 0x100, DriverRole::Primary),
            cfg,
        )
        .expect("runner");

        // 1. Hash mismatch auto-prunes shadow.
        runner
            .graft_shadow(DriverInstance::new(
                2,
                2,
                "sexnet-v2-bad-hash",
                0x200,
                DriverRole::Shadow,
            ))
            .expect("graft");
        let mm = runner
            .mirror_request(
                MirroredRequest {
                    request_id: 1,
                    opcode: 1,
                    payload_len: 64,
                    timestamp_us: 100,
                },
                DriverResponse::clean(0, [0xAA; 32], 400, 64),
                DriverResponse::clean(0, [0xBB; 32], 400, 64),
            )
            .expect("mirror mismatch");
        assert!(matches!(
            mm,
            MirrorOutcome::PrunedMismatch(rec) if rec.kind == MismatchKind::ResponseHashMismatch
        ));
        assert_eq!(runner.state(), ShadowAbState::PrunedMismatch);

        // 2. Latency regression auto-prunes shadow once min_requests reached.
        runner.reset_to_inactive().expect("reset");
        runner
            .graft_shadow(DriverInstance::new(
                3,
                3,
                "sexnet-v2-slow",
                0x300,
                DriverRole::Shadow,
            ))
            .expect("graft slow");
        for i in 1..=8u64 {
            let h = [i as u8; 32];
            let out = runner
                .mirror_request(
                    MirroredRequest {
                        request_id: 10 + i,
                        opcode: 1,
                        payload_len: 64,
                        timestamp_us: i * 100,
                    },
                    DriverResponse::clean(0, h, 500, 64),
                    DriverResponse::clean(0, h, 700, 64), // 14_000 bps > 11_000 bps
                )
                .expect("mirror slow");
            if i < 8 {
                assert_eq!(out, MirrorOutcome::Matched);
            } else {
                assert!(matches!(
                    out,
                    MirrorOutcome::PrunedLatencyRegression {
                        primary_p99_us: 500,
                        shadow_p99_us: 700,
                        ratio_bps: 14_000,
                    }
                ));
            }
        }
        assert_eq!(runner.state(), ShadowAbState::PrunedLatencyRegression);

        // 3. Out-of-band direct DiskWrite side-effect attempt immediately prunes shadow.
        runner.reset_to_inactive().expect("reset");
        runner
            .graft_shadow(DriverInstance::new(
                4,
                4,
                "sexnet-v2-oob",
                0x400,
                DriverRole::Shadow,
            ))
            .expect("graft oob");
        let oob = SideEffectAttempt {
            request_id: 0,
            kind: SideEffectKind::DiskWrite,
            target_addr: 0x0004_0000,
            len: 512,
            timestamp_us: 99_000,
        };
        assert_eq!(
            runner.record_shadow_side_effect(oob),
            Ok(MirrorOutcome::PruneShadowSideEffectViolation(oob))
        );
        assert_eq!(runner.state(), ShadowAbState::PrunedSideEffectViolation);

        // 4. Spindle Live Inspector independently enforces parity & latency promotion gates.
        let mut inspector = LiveInspectorState::new();
        inspector
            .dispatch(InspectorAction::StartShadowAb {
                service: String::from("sexnet"),
                primary_driver: String::from("sexnet-v1"),
                shadow_driver: String::from("sexnet-v2"),
                min_samples_for_promote: 10,
                max_regression_bps_for_promote: 500,
            })
            .expect("start");
        inspector
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: String::from("sexnet"),
                samples_delta: 10,
                mismatches_delta: 1,
                primary_p99_us: 500,
                shadow_p99_us: 500,
            })
            .expect("record mismatch");
        assert!(matches!(
            inspector.dispatch(InspectorAction::PromoteViaHotswap {
                service: String::from("sexnet"),
            }),
            Err(InspectorError::ShadowParityMismatchRefused {
                mismatch_count: 1,
                ..
            })
        ));
    }

    // =========================================================================
    // Scenario 11: O(1) Capability Membrane depth-8 tree, subtree revocation,
    // and slot-reuse ABA / generation-tag immunity.
    // =========================================================================
    #[test]
    fn e2e_11_membrane_depth_8_subtree_revocation_and_slot_reuse_aba_immunity() {
        let mut reg = MembraneRegistry::new();
        let mut chain = Vec::new();
        let root = reg.create_root_membrane(RIGHT_ALL).expect("root depth 0");
        chain.push(root);

        for depth in 1..=MAX_MEMBRANE_DEPTH {
            let parent = *chain.last().expect("parent");
            let child = reg
                .derive_sub_membrane(parent, RIGHT_ALL >> depth)
                .expect("derive child");
            chain.push(child);
        }
        assert_eq!(chain.len(), (MAX_MEMBRANE_DEPTH as usize) + 1);

        // Depth 9 exceeds MAX_MEMBRANE_DEPTH.
        assert_eq!(
            reg.derive_sub_membrane(*chain.last().expect("depth 8"), 1),
            Err(MembraneError::MaxDepthExceeded {
                parent_depth: MAX_MEMBRANE_DEPTH,
                max_depth: MAX_MEMBRANE_DEPTH,
            })
        );

        let cap_mid = reg
            .delegate_cap(chain[3], ObjectId(300), 1)
            .expect("cap at depth 3");
        let cap_leaf = reg
            .delegate_cap(chain[8], ObjectId(800), 1)
            .expect("cap at depth 8");
        assert!(reg.validate_cap(&cap_mid, 1).is_ok());
        assert!(reg.validate_cap(&cap_leaf, 1).is_ok());

        // Revoke depth 3 in O(1) -> invalidates depth 3 and depth 8 immediately.
        let rev_gen = reg.revoke_membrane(chain[3]).expect("revoke depth 3");
        assert_eq!(
            reg.validate_cap(&cap_mid, 1),
            Err(MembraneError::MembraneRevoked(chain[3]))
        );
        assert_eq!(
            reg.validate_cap(&cap_leaf, 1),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: chain[8],
                revoked_ancestor: chain[3],
            })
        );

        // Recycle the revoked slot for a brand-new root membrane -> generation bumps again.
        let recycled = reg.create_root_membrane(RIGHT_ALL).expect("recycle slot");
        assert_eq!(recycled, chain[3]);
        assert_eq!(reg.telemetry().slots_recycled, 1);
        assert!(reg.membrane(recycled).expect("slot").generation > rev_gen);

        // Both the stale cap_mid and orphaned descendant cap_leaf MUST remain permanently invalid!
        assert!(matches!(
            reg.validate_cap(&cap_mid, 1),
            Err(MembraneError::GenerationMismatch { .. })
        ));
        assert_eq!(
            reg.validate_cap(&cap_leaf, 1),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: chain[8],
                revoked_ancestor: chain[3],
            })
        );
        assert!(reg.verify_invariants().is_ok());
    }

    // =========================================================================
    // Scenario 12: Full Wave 43 Server Superpowers lifecycle across all 8
    // modules — canonical terminology audit, HUD FIFO bounds & auto-expiry.
    // =========================================================================
    #[test]
    fn e2e_12_full_superpowers_lifecycle_terminology_and_hud_bounds_audit() {
        // 1. VirtualViewRegistry isolates app PD 500.
        let mut views = VirtualViewRegistry::new();
        views
            .seed_base_file(1, "cfg.json", b"{\"v\":1}".to_vec())
            .expect("seed");
        let mut vfs = VfsOverlayView::new();
        vfs.add_mount(MountEntry::new("/data", 1, MountAccess::CopyOnWrite, 256).expect("m"))
            .expect("add");
        views
            .register_view(
                AppPdId::new(500),
                vfs,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            )
            .expect("register app 500");

        // 2. MembraneRegistry + FilterPipeline attach an AuditTap on the channel.
        let mut membranes = MembraneRegistry::new();
        let m_root = membranes
            .create_root_membrane(filter_rights::READ_PAYLOAD | filter_rights::EMIT_AUDIT)
            .expect("root membrane");
        let tap_cap = membranes
            .delegate_cap(m_root, ObjectId(500), filter_rights::EMIT_AUDIT)
            .expect("tap cap");
        let mut pipe = FilterPipeline::new(
            500,
            500,
            900,
            filter_rights::READ_PAYLOAD | filter_rights::EMIT_AUDIT,
            500,
        );
        pipe.graft_filter(
            0,
            LiveFilter::new(
                1,
                GraftFilterKind::AuditTap,
                tap_cap.rights_mask,
                25,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InspectOnly,
            ),
            filter_rights::READ_PAYLOAD | filter_rights::EMIT_AUDIT,
        )
        .expect("graft AuditTap");

        // 3. TimeTravelRing captures checkpoint before Shadow A/B hotswap.
        let cap_digest = capability_digest_from_mask(0x0F, b"sexfs");
        let mut tt = TimeTravelRing::new("sexfs", 4096).expect("tt ring");
        let cp = tt
            .capture_snapshot(1, 1_000, b"sexfs-pre-upgrade".to_vec(), cap_digest, "pre-ab")
            .expect("capture")
            .snapshot_id;

        // 4. ShadowAbRunner promotes v2 driver via hotswap.
        let mut ab = ShadowAbRunner::new(
            DriverInstance::new(1, 1, "sexfs-v1", 0x10, DriverRole::Primary),
            ShadowAbConfig {
                min_requests: 4,
                max_p99_ratio_bps: 10_500,
                policy: ShadowPolicy::DenyExternalSideEffects,
            },
        )
        .expect("ab runner");
        ab.graft_shadow(DriverInstance::new(
            2,
            2,
            "sexfs-v2",
            0x20,
            DriverRole::Shadow,
        ))
        .expect("graft shadow");
        for i in 1..=4u64 {
            let h = [i as u8; 32];
            ab.mirror_request(
                MirroredRequest {
                    request_id: i,
                    opcode: 1,
                    payload_len: 128,
                    timestamp_us: i * 50,
                },
                DriverResponse::clean(0, h, 200, 128),
                DriverResponse::clean(0, h, 180, 128),
            )
            .expect("mirror");
        }
        let ab_receipt = ab.promote_shadow().expect("promote v2");

        // 5. X9 MigrationSession teleports upgraded server to peer node 2.
        let policy = x9_sha256(b"collar-policy:prod");
        let secret = b"cluster-key";
        let mut mig =
            MigrationSession::new(9001, 1, 2, 900, 2, policy, MigrationConfig::default())
                .expect("mig");
        mig.begin_attestation().expect("attest");
        let ps = AttestationProof::sign(secret, 9001, 1, 2, policy, 1, AttestationRole::Source);
        let pd = AttestationProof::sign(secret, 9001, 2, 1, policy, 2, AttestationRole::Target);
        mig.verify_mutual_attestation(&ps, &pd, secret)
            .expect("verify");
        mig.submit_precopy_round(3, &[], 0).expect("precopy");
        mig.begin_quiesce_stop_and_copy(10_000).expect("quiesce");
        let sxsx_hash = x9_sha256(b"sexfs-v2-state");
        mig.complete_stop_and_copy(4, sxsx_hash, 512, 12_000)
            .expect("stop-and-copy");
        let cutover = mig
            .commit_cutover(5, sxsx_hash, &[], 14_500)
            .expect("commit");
        assert!(cutover.cutover_duration_us < DEFAULT_MAX_CUTOVER_US);

        // 6. Spindle Live Inspector & Silk-Shell HUD audit canonical terminology + HUD bounds/expiry.
        let mut inspector = LiveInspectorState::with_default_topology();
        inspector
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: String::from("sexfs"),
                state_bytes: 17,
                captured_at_us: 1_000,
                label: String::from("pre-ab"),
                state_digest: cp,
            })
            .expect("ui capture");
        inspector
            .dispatch(InspectorAction::SelectTab(InspectorTab::ShadowAb))
            .expect("select ShadowAb");
        assert!(inspector.audit_canonical_terminology().is_ok());

        let mut hud = LiveMigrationHud::new();
        for i in 0..(MAX_TOASTS + 4) {
            hud.enqueue(
                HudEventKind::ServerHotswapCompleted {
                    service: String::from("sexfs"),
                    quiesce_us: 450,
                    generation: ab_receipt.promoted_primary.generation + (i as u64),
                },
                1_000,
            );
        }
        assert_eq!(hud.len(), MAX_TOASTS);
        assert_eq!(hud.evicted_count(), 4);
        hud.enqueue(
            HudEventKind::TimeTravelRewind {
                service: String::from("sexfs"),
                snapshot_id: cp,
                rewind_us: 320,
            },
            1_000,
        );
        assert!(hud.audit_canonical_terminology().is_ok());

        // Info toasts expire at 1_000 + 3_000 = 4_000 ms; Warning toast remains until 7_000 ms.
        let expired_info = hud.tick(1_000 + INFO_DURATION_MS);
        assert_eq!(expired_info, MAX_TOASTS - 1);
        assert_eq!(hud.len(), 1);
        assert_eq!(hud.tick(1_000 + WARNING_DURATION_MS), 1);
        assert!(hud.is_empty());
    }
}
