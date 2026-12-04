// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 44 L10: Wave 43 Server Superpowers Fuzzing (Time-Travel, Filters,
// X9 Live Migration & Silk Shell HUD)
//   - crates/sex-hotswap/src/time_travel_snapshot.rs
//   - crates/sex-hotswap/src/live_filter_graft.rs
//   - crates/sex-hotswap/src/x9_server_migrate.rs
//   - servers/silk-shell/src/live_migration_hud.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/time_travel_snapshot.rs"]
mod time_travel_snapshot;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/live_filter_graft.rs"]
mod live_filter_graft;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/x9_server_migrate.rs"]
mod x9_server_migrate;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/silk-shell/src/live_migration_hud.rs"]
mod live_migration_hud;

use live_filter_graft::{
    rights as filter_rights, FailPolicy, FilterBehavior, FilterError, FilterKind, FilterPipeline,
    FilterStepOutcome, LiveFilter, MAX_AUDIT_EVENTS, MAX_FILTERS,
};
use live_migration_hud::{
    audit_canonical_terminology_lines, clamp_progress_permille, format_progress_bar, HudEventKind,
    LiveMigrationHud, MAX_PROGRESS_PERMILLE, MAX_TOASTS,
};
use time_travel_snapshot::{
    capability_digest_from_mask, TimeTravelError, TimeTravelRing, INSTANT_REWIND_BUDGET_US,
    MAX_RECEIPT_HISTORY, MAX_SNAPSHOTS,
};
use x9_server_migrate::{
    AbortReason, AttestationProof, AttestationRole, DirtyPageDelta, FrameKind,
    LocalEndpointBinding, MigrationConfig, MigrationFrame, MigrationSession, MigrationState,
    RemoteEndpointMapping,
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

    fn take_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = usize::from(self.next_u8()) % (max_len + 1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u8());
        }
        out
    }

    fn remaining(&self) -> &'a [u8] {
        if self.pos < self.data.len() {
            &self.data[self.pos..]
        } else {
            &[]
        }
    }
}

/// Mode 0: `TimeTravelRing` snapshot capture, bounded count/byte-budget eviction,
/// SHA-256 integrity verification, capability-digest & capability-mask anti-inflation,
/// `< 2_000 us` SLA enforcement, redo-stack forward-stepping, and byte-level diffs.
fn fuzz_time_travel_snapshot(c: &mut ByteCursor<'_>) {
    // Exercise invalid config bounds.
    let probe_max_snaps = usize::from(c.next_u8() % (MAX_SNAPSHOTS as u8 + 4));
    let probe_budget = usize::from(c.next_u8() % 4);
    let _ = TimeTravelRing::with_capacity("probe-svc", probe_max_snaps, probe_budget);

    let max_snaps = usize::from(c.next_u8() % (MAX_SNAPSHOTS as u8)) + 1;
    let max_total_bytes = usize::from(c.next_u16() % 2048) + 64;
    let mut ring = TimeTravelRing::with_capacity("sexnet", max_snaps, max_total_bytes)
        .expect("valid TimeTravelRing config must initialize");

    let domain_tag = b"sexnet-domain-v1";
    let cap_masks: [u64; 4] = [0x000F, 0x003F, 0x00FF, 0x0003];
    let mut known_ids: Vec<(u64, u64)> = Vec::new(); // (snapshot_id, cap_mask)
    let mut ts_us: u64 = 1_000;
    let mut gen_counter: u64 = 1;

    let ops = usize::from(c.next_u8() % 40) + 8;
    for _ in 0..ops {
        match c.next_u8() % 6 {
            0 | 1 => {
                // Capture snapshot (occasionally oversized to exercise atomic refusal).
                let payload = if c.next_u8() % 11 == 0 {
                    alloc::vec![c.next_u8(); max_total_bytes + 1]
                } else {
                    c.take_bytes(96)
                };
                let mask = cap_masks[usize::from(c.next_u8()) % cap_masks.len()];
                let cap_digest = capability_digest_from_mask(mask, domain_tag);
                ts_us = ts_us.saturating_add(u64::from(c.next_u16()));
                let gen = gen_counter;
                gen_counter = gen_counter.saturating_add(1);
                let label = format!("cp-{gen}");

                let payload_len = payload.len();
                match ring.capture_snapshot(gen, ts_us, payload, cap_digest, label) {
                    Ok(entry) => {
                        let id = entry.snapshot_id;
                        if known_ids.len() < 48 {
                            known_ids.push((id, mask));
                        }
                    }
                    Err(TimeTravelError::SnapshotExceedsBudget { .. }) => {
                        assert!(payload_len > max_total_bytes);
                    }
                    Err(other) => panic!("unexpected capture_snapshot error: {other:?}"),
                }
            }
            2 => {
                // Rewind by exact capability digest.
                let (target_id, target_mask) = if !known_ids.is_empty() && c.next_u8() % 6 != 0 {
                    known_ids[usize::from(c.next_u8()) % known_ids.len()]
                } else {
                    (u64::from(c.next_u8() % 64), cap_masks[0])
                };
                let use_matching_cap = c.next_bool();
                let digest = if use_matching_cap {
                    capability_digest_from_mask(target_mask, domain_tag)
                } else {
                    capability_digest_from_mask(target_mask ^ 0x1000, domain_tag)
                };
                let elapsed_us = if c.next_u8() % 5 == 0 {
                    INSTANT_REWIND_BUDGET_US + u64::from(c.next_u16() % 500)
                } else {
                    u64::from(c.next_u16()) % INSTANT_REWIND_BUDGET_US
                };

                if let Ok(receipt) = ring.rewind_to(target_id, digest, elapsed_us) {
                    assert!(receipt.sla_met);
                    assert!(receipt.elapsed_us < INSTANT_REWIND_BUDGET_US);
                    assert_eq!(receipt.target_snapshot_id, target_id);
                    assert_eq!(receipt.verified_capability_digest, digest);
                }
            }
            3 => {
                // Rewind with capability-mask subset check (anti-inflation).
                if !known_ids.is_empty() {
                    let (target_id, snap_mask) =
                        known_ids[usize::from(c.next_u8()) % known_ids.len()];
                    let current_mask = cap_masks[usize::from(c.next_u8()) % cap_masks.len()];
                    let elapsed_us = u64::from(c.next_u16()) % (INSTANT_REWIND_BUDGET_US + 250);
                    let res = ring.rewind_to_with_cap_mask(
                        target_id,
                        snap_mask,
                        current_mask,
                        domain_tag,
                        elapsed_us,
                    );
                    if (snap_mask & !current_mask) != 0 && ring.get(target_id).is_some() {
                        assert!(
                            matches!(res, Err(TimeTravelError::CapabilityInflation { .. })),
                            "capability inflation must be refused"
                        );
                    }
                }
            }
            4 => {
                // Step forward from redo stack.
                let mask = if let Some(top) = ring.redo_stack().last() {
                    let _ = top.payload_len();
                    if c.next_bool() {
                        // Use exact digest of top redo entry.
                        let d = top.capability_digest;
                        let elapsed_us =
                            u64::from(c.next_u16()) % (INSTANT_REWIND_BUDGET_US + 300);
                        let _ = ring.step_forward(d, elapsed_us);
                        continue;
                    }
                    cap_masks[usize::from(c.next_u8()) % cap_masks.len()]
                } else {
                    cap_masks[0]
                };
                let d = capability_digest_from_mask(mask, domain_tag);
                let elapsed_us = u64::from(c.next_u16()) % (INSTANT_REWIND_BUDGET_US + 300);
                let _ = ring.step_forward(d, elapsed_us);
            }
            _ => {
                // Diff two snapshots across active + redo stacks.
                if !known_ids.is_empty() {
                    let a = known_ids[usize::from(c.next_u8()) % known_ids.len()].0;
                    let b = known_ids[usize::from(c.next_u8()) % known_ids.len()].0;
                    if let Ok(delta) = ring.diff_snapshots(a, b) {
                        let max_len = core::cmp::max(delta.from_bytes, delta.to_bytes);
                        assert_eq!(delta.changed_bytes + delta.unchanged_bytes, max_len);
                        if a == b {
                            assert!(delta.identical_payload);
                            assert_eq!(delta.changed_bytes, 0);
                        }
                    }
                }
            }
        }

        // Core structural & accounting invariants.
        assert!(ring.len() <= ring.max_snapshots());
        assert!(ring.active_bytes() <= ring.max_total_bytes());
        let sum_active: usize = ring.entries().iter().map(|e| e.state_bytes.len()).sum();
        assert_eq!(ring.active_bytes(), sum_active);
        let sum_redo: usize = ring.redo_stack().iter().map(|e| e.state_bytes.len()).sum();
        assert_eq!(ring.redo_bytes(), sum_redo);
        assert!(ring.receipt_history().len() <= MAX_RECEIPT_HISTORY);
        assert_eq!(
            ring.total_evicted(),
            ring.evicted_by_count().saturating_add(ring.evicted_by_budget())
        );
        ring.verify_all_integrity()
            .expect("all sealed checkpoints must pass SHA-256 verification");
    }

    let _ = ring.telemetry().avg_rewind_us();
    let _ = ring.latest();
    let _ = ring.rewind_epoch();
    let _ = ring.branch_pruned_count();
}

/// Mode 1: `FilterPipeline` live `graft_filter` / `prune_filter` / `hotswap_filter`,
/// capability non-amplification, cumulative latency budget enforcement, doubly-linked
/// topology continuity, and `FailClosedDeny` vs `FailOpenBypass` fault isolation.
fn fuzz_live_filter_graft(c: &mut ByteCursor<'_>) {
    let channel_rights = u64::from(c.next_u8() & 0x3F) | filter_rights::READ_PAYLOAD;
    let max_latency_us = u32::from(c.next_u16() % 2_000) + 100;
    let mut pipe = FilterPipeline::new(7, 1001, 2002, channel_rights, max_latency_us);

    let mut next_id: u64 = 1;
    let mut known_ids: Vec<u64> = Vec::new();
    let ops = usize::from(c.next_u8() % 44) + 8;

    for _ in 0..ops {
        let kind = match c.next_u8() % 6 {
            0 => FilterKind::PacketInspector,
            1 => FilterKind::AudioEqVst,
            2 => FilterKind::FsCompression,
            3 => FilterKind::FsEncryption,
            4 => FilterKind::AuditTap,
            _ => FilterKind::Custom,
        };
        let fail_policy = if c.next_bool() {
            kind.default_fail_policy()
        } else if c.next_bool() {
            FailPolicy::FailClosedDeny
        } else {
            FailPolicy::FailOpenBypass
        };
        let behavior = match c.next_u8() % 7 {
            0 => FilterBehavior::InspectOnly,
            1 => FilterBehavior::XorTransform { key: c.next_u8() },
            2 => FilterBehavior::PrefixTag {
                tag: [c.next_u8(), c.next_u8(), c.next_u8(), c.next_u8()],
            },
            3 => FilterBehavior::AppendTag {
                tag: [c.next_u8(), c.next_u8(), c.next_u8(), c.next_u8()],
            },
            4 => FilterBehavior::DenyIfContains {
                forbidden_byte: c.next_u8(),
                reason_code: u32::from(c.next_u16()),
            },
            5 => FilterBehavior::DenyAlways {
                reason_code: u32::from(c.next_u16()),
            },
            _ => FilterBehavior::InjectFault {
                fault_code: u32::from(c.next_u16()),
            },
        };

        match c.next_u8() % 5 {
            0 | 1 => {
                // Graft a filter at head, middle, tail, or invalid position.
                let fid = if !known_ids.is_empty() && c.next_u8() % 9 == 0 {
                    known_ids[usize::from(c.next_u8()) % known_ids.len()]
                } else {
                    let id = next_id;
                    next_id = next_id.saturating_add(1);
                    id
                };
                let pos = usize::from(c.next_u8()) % (pipe.len() + 2);
                let req_rights = if c.next_u8() % 5 == 0 {
                    // Intentionally request an amplified bit.
                    channel_rights | (1u64 << 12)
                } else {
                    u64::from(c.next_u8() & 0x3F) & channel_rights
                };
                let lat = u32::from(c.next_u16() % 450);
                let filter = LiveFilter::new(fid, kind, req_rights, lat, fail_policy, 1, behavior);
                let call_rights = if c.next_u8() % 7 == 0 {
                    channel_rights & !filter_rights::WRITE_PAYLOAD
                } else {
                    channel_rights
                };
                let res = pipe.graft_filter(pos, filter, call_rights);
                if (req_rights & !(channel_rights & call_rights)) != 0
                    && pipe.len() < MAX_FILTERS
                    && pos <= pipe.len()
                    && pipe.get_filter(fid).is_none()
                {
                    assert!(
                        matches!(res, Err(FilterError::CapabilityAmplification { .. })),
                        "capability amplification must be refused on graft"
                    );
                }
                if res.is_ok() && known_ids.len() < 32 {
                    known_ids.push(fid);
                }
            }
            2 => {
                // Prune an existing or unknown filter.
                let fid = if !known_ids.is_empty() && c.next_u8() % 5 != 0 {
                    known_ids[usize::from(c.next_u8()) % known_ids.len()]
                } else {
                    u64::from(c.next_u8() % 32)
                };
                let _ = pipe.prune_filter(fid);
            }
            3 => {
                // Hotswap an existing filter in place.
                if !known_ids.is_empty() {
                    let fid = known_ids[usize::from(c.next_u8()) % known_ids.len()];
                    let cur_gen = pipe.get_filter(fid).map(|f| f.generation).unwrap_or(1);
                    let new_gen = if c.next_u8() % 4 == 0 {
                        cur_gen // stale generation probe
                    } else {
                        cur_gen.saturating_add(1)
                    };
                    let req_rights = if c.next_u8() % 5 == 0 {
                        channel_rights | (1u64 << 15)
                    } else {
                        u64::from(c.next_u8() & 0x3F) & channel_rights
                    };
                    let lat = u32::from(c.next_u16() % 450);
                    let replacement =
                        LiveFilter::new(fid, kind, req_rights, lat, fail_policy, new_gen, behavior);
                    let _ = pipe.hotswap_filter(replacement, channel_rights);
                }
            }
            _ => {
                // Process a message through the live pipeline (built-in or custom evaluator).
                let payload = c.take_bytes(48);
                if c.next_bool() {
                    let _ = pipe.process_message(&payload);
                } else {
                    let salt = c.next_u8();
                    let _ = pipe.process_message_with(&payload, |f, buf| {
                        match ((f.filter_id as u8) ^ salt) % 4 {
                            0 => FilterStepOutcome::Pass,
                            1 => FilterStepOutcome::Transform(buf.to_vec()),
                            2 => FilterStepOutcome::Deny { reason_code: 77 },
                            _ => FilterStepOutcome::Fault { fault_code: 99 },
                        }
                    });
                }
            }
        }

        // Structural, security, and accounting invariants.
        assert!(pipe.verify_chain_continuity());
        assert!(pipe.len() <= MAX_FILTERS);
        assert!(pipe.cumulative_latency_us() <= pipe.max_cumulative_latency_us());
        assert_eq!(pipe.restarts(), 0);
        assert_eq!(pipe.dropped_messages(), 0);
        assert!(pipe.audit_log().len() <= MAX_AUDIT_EVENTS);
        assert_eq!(pipe.topology_links().len(), pipe.len() + 1);
        assert_eq!(
            pipe.messages_processed(),
            pipe.messages_delivered()
                .saturating_add(pipe.messages_denied())
        );
    }

    let _ = (
        pipe.channel_id(),
        pipe.client_pd_id(),
        pipe.backend_server_id(),
        pipe.epoch(),
        pipe.graft_count(),
        pipe.prune_count(),
        pipe.auto_prune_count(),
        pipe.hotswap_count(),
    );
}

/// Mode 2: `x9_server_migrate` `SXMG` v1 wire frame decode/encode/tamper detection,
/// `AttestationProof` HMAC-SHA256 verification, and `MigrationSession` state machine
/// (pre-copy convergence, cutover budget, atomic abort with source live, and X9 rebind).
fn fuzz_x9_server_migrate(c: &mut ByteCursor<'_>) {
    // 1. Raw arbitrary bytes into SXMG wire frame & AttestationProof decoders.
    let raw = c.remaining();
    let _ = MigrationFrame::decode(raw);
    let _ = AttestationProof::decode_payload(raw);

    // 2. Round-trip + tamper rejection on a structured SXMG v1 frame.
    let kind = match c.next_u8() % 7 {
        0 => FrameKind::AttestRequest,
        1 => FrameKind::AttestResponse,
        2 => FrameKind::PreCopyDelta,
        3 => FrameKind::StopAndCopyFinal,
        4 => FrameKind::TargetHydrateAck,
        5 => FrameKind::CutoverCommitAck,
        _ => FrameKind::AbortNotice,
    };
    let frame = MigrationFrame {
        kind,
        session_id: c.next_u64(),
        src_node_id: u64::from(c.next_u16()) + 1,
        dst_node_id: u64::from(c.next_u16()) + 10_000,
        nonce: c.next_u64(),
        sequence: c.next_u32(),
        payload: c.take_bytes(96),
    };
    let encoded = frame.encode().expect("bounded SXMG frame must encode");
    let decoded = MigrationFrame::decode(&encoded).expect("freshly encoded SXMG frame must decode");
    assert_eq!(decoded, frame);

    // Single-bit tamper anywhere in header/payload/trailer must fail decode.
    let tamper_idx = usize::from(c.next_u16()) % encoded.len();
    let mut tampered = encoded.clone();
    tampered[tamper_idx] ^= 0x01;
    assert!(
        MigrationFrame::decode(&tampered).is_err(),
        "tampered SXMG frame must be rejected"
    );

    // Truncated and trailing-byte frames must fail decode.
    assert!(MigrationFrame::decode(&encoded[..encoded.len() - 1]).is_err());
    let mut extended = encoded;
    extended.push(0x00);
    assert!(MigrationFrame::decode(&extended).is_err());

    // 3. Exercise arbitrary MigrationConfig validation & same-node rejection.
    let probe_cfg = MigrationConfig {
        cutover_threshold_bytes: u64::from(c.next_u16()),
        max_precopy_rounds: u32::from(c.next_u8() % 5),
        max_cutover_us: u64::from(c.next_u8() % 5),
        page_size_bytes: u64::from(c.next_u8() % 5),
        max_dirty_deltas_per_round: usize::from(c.next_u8() % 5),
    };
    let _ = probe_cfg.validate();
    let _ = MigrationSession::new(
        1,
        42,
        42,
        7,
        1,
        [0x5Au8; 32],
        MigrationConfig::default(),
    );

    // 4. Full MigrationSession state machine fuzzing.
    let cfg = MigrationConfig {
        cutover_threshold_bytes: u64::from(c.next_u16() % 4096) + 64,
        max_precopy_rounds: u32::from(c.next_u8() % 4) + 1,
        max_cutover_us: u64::from(c.next_u16() % 15_000) + 500,
        page_size_bytes: 4096,
        max_dirty_deltas_per_round: 16,
    };
    let session_id = c.next_u64();
    let src_node = 1001u64;
    let dst_node = 2002u64;
    let policy_digest = [c.next_u8(); 32];
    let secret = b"sexos-w44-fuzz-collar-secret";

    let mut session =
        MigrationSession::new(session_id, src_node, dst_node, 9, 1, policy_digest, cfg)
            .expect("valid MigrationSession must initialize");

    let ep_count = usize::from(c.next_u8() % 4) + 1;
    let mut local_eps: Vec<LocalEndpointBinding> = Vec::with_capacity(ep_count);
    for i in 0..ep_count {
        let b = LocalEndpointBinding {
            local_endpoint_id: 100 + i as u64,
            service_id: 9,
            capability_digest: [(i as u8).wrapping_add(0x11); 32],
        };
        let _ = session.register_local_endpoint(b);
        local_eps.push(b);
    }
    // Duplicate endpoint registration probe.
    if let Some(&first) = local_eps.first() {
        assert!(session.register_local_endpoint(first).is_err());
    }

    let mut next_nonce: u64 = 1;
    let mut final_digest = [0xCCu8; 32];
    let mut now_us: u64 = 10_000;
    let ops = usize::from(c.next_u8() % 24) + 6;

    for _ in 0..ops {
        match c.next_u8() % 8 {
            0 => {
                let _ = session.begin_attestation();
            }
            1 => {
                let src_nonce = next_nonce;
                next_nonce = next_nonce.wrapping_add(1);
                let dst_nonce = if c.next_u8() % 8 == 0 {
                    src_nonce // intentional replay probe
                } else {
                    let n = next_nonce;
                    next_nonce = next_nonce.wrapping_add(1);
                    n
                };
                let mut src_proof = AttestationProof::sign(
                    secret,
                    session_id,
                    src_node,
                    dst_node,
                    policy_digest,
                    src_nonce,
                    AttestationRole::Source,
                );
                let dst_proof = AttestationProof::sign(
                    secret,
                    session_id,
                    dst_node,
                    src_node,
                    policy_digest,
                    dst_nonce,
                    AttestationRole::Target,
                );
                // Exercise proof payload codec round-trip.
                let wire = src_proof.encode_payload();
                let decoded_proof = AttestationProof::decode_payload(&wire)
                    .expect("AttestationProof payload must round-trip");
                assert_eq!(decoded_proof, src_proof);

                if c.next_u8() % 9 == 0 {
                    src_proof.mac_tag[0] ^= 0xFF;
                }
                let _ = session.verify_mutual_attestation(&src_proof, &dst_proof, secret);
            }
            2 => {
                let n_deltas = usize::from(c.next_u8() % 6);
                let mut deltas = Vec::with_capacity(n_deltas);
                for i in 0..n_deltas {
                    deltas.push(DirtyPageDelta {
                        page_index: u64::from(c.next_u8() % 32) + i as u64,
                        byte_len: u32::from(c.next_u16() % 4096),
                        delta_digest: [c.next_u8(); 32],
                    });
                }
                let remaining_dirty = if c.next_bool() {
                    u64::from(c.next_u8() % 64)
                } else {
                    u64::from(c.next_u16())
                };
                let frame_nonce = if c.next_u8() % 10 == 0 {
                    1 // replay probe
                } else {
                    let n = next_nonce;
                    next_nonce = next_nonce.wrapping_add(1);
                    n
                };
                let _ = session.submit_precopy_round(frame_nonce, &deltas, remaining_dirty);
            }
            3 => {
                let _ = session.begin_quiesce_stop_and_copy(now_us);
            }
            4 => {
                let frame_nonce = next_nonce;
                next_nonce = next_nonce.wrapping_add(1);
                final_digest = [c.next_u8(); 32];
                let step = if c.next_u8() % 6 == 0 {
                    cfg.max_cutover_us.saturating_add(500)
                } else {
                    u64::from(c.next_u16() % 200)
                };
                now_us = now_us.saturating_add(step);
                let _ = session.complete_stop_and_copy(
                    frame_nonce,
                    final_digest,
                    u64::from(c.next_u16()),
                    now_us,
                );
            }
            5 => {
                let frame_nonce = next_nonce;
                next_nonce = next_nonce.wrapping_add(1);
                let mut hydrated = final_digest;
                if c.next_u8() % 8 == 0 {
                    hydrated[0] ^= 0x01;
                }
                let mut mappings: Vec<RemoteEndpointMapping> = local_eps
                    .iter()
                    .enumerate()
                    .map(|(i, ep)| RemoteEndpointMapping {
                        local_endpoint_id: ep.local_endpoint_id,
                        remote_endpoint_id: 500 + i as u64,
                        x9_channel_id: 900 + i as u64,
                    })
                    .collect();
                if c.next_u8() % 9 == 0 && !mappings.is_empty() {
                    mappings.pop(); // incomplete mapping probe
                }
                now_us = now_us.saturating_add(u64::from(c.next_u16() % 200));
                let _ = session.commit_cutover(frame_nonce, hydrated, &mappings, now_us);
            }
            6 => {
                if c.next_bool() {
                    let _ = session.on_network_drop();
                } else {
                    let _ = session.on_target_hydrate_failure();
                }
            }
            _ => {
                let _ = session.abort(AbortReason::OperatorCancelled);
            }
        }

        // Core migration safety invariants.
        assert_eq!(
            session.source_is_live(),
            session.state() != MigrationState::CutoverCommit
        );
        if session.state() == MigrationState::AbortedSourceLive {
            assert!(session.rebound_proxies().is_empty());
        }
        if session.state() == MigrationState::CutoverCommit {
            assert_eq!(
                session.rebound_proxies().len(),
                session.local_endpoints().len()
            );
            for proxy in session.rebound_proxies() {
                let orig = session
                    .local_endpoints()
                    .iter()
                    .find(|e| e.local_endpoint_id == proxy.local_endpoint_id)
                    .expect("every rebound proxy must map to a registered local endpoint");
                assert_eq!(proxy.capability_digest, orig.capability_digest);
            }
        }
    }

    let _ = (
        session.session_id(),
        session.source_node_id(),
        session.target_node_id(),
        session.service_id(),
        session.attestation_verified(),
        session.total_bytes_transferred(),
        session.precopy_rounds_completed(),
        session.unique_dirty_pages_count(),
        session.cutover_duration_us(),
        session.abort_reason(),
    );
}

/// Mode 3: `LiveMigrationHud` bounded FIFO toast queue (`MAX_TOASTS = 16`),
/// severity-tiered auto-expiry with saturating timestamps, non-blocking focus
/// invariant, lock-screen privacy redaction, pure-integer progress bars, and
/// canonical SexOS terminology audit.
fn fuzz_live_migration_hud(c: &mut ByteCursor<'_>) {
    let suppress_when_locked = c.next_bool();
    let mut hud = LiveMigrationHud::with_lock_suppression(suppress_when_locked);

    const SERVICES: [&str; 4] = ["sexnet", "sexfiles", "sexdisplay", "vault-svc"];
    const NODES: [&str; 3] = ["node-alpha", "node-beta", "node-prod-7"];
    const FILTERS: [&str; 3] = ["pkt-inspect", "audio-eq", "fs-crypt"];
    const REASONS: [&str; 3] = [
        "canary fault",
        "cutover budget exceeded",
        "peer link reset",
    ];

    let mut now_ms: u64 = u64::from(c.next_u16());
    let mut known_ids: Vec<u64> = Vec::new();
    let ops = usize::from(c.next_u8() % 40) + 8;

    for _ in 0..ops {
        match c.next_u8() % 5 {
            0 | 1 | 2 => {
                let svc = format!(
                    "{}-{}",
                    SERVICES[usize::from(c.next_u8()) % SERVICES.len()],
                    c.next_u8() % 16
                );
                let node = format!(
                    "{}-{}",
                    NODES[usize::from(c.next_u8()) % NODES.len()],
                    c.next_u8() % 8
                );
                let filt = String::from(FILTERS[usize::from(c.next_u8()) % FILTERS.len()]);
                let reason = String::from(REASONS[usize::from(c.next_u8()) % REASONS.len()]);

                let event = match c.next_u8() % 9 {
                    0 => HudEventKind::ServerHotswapCompleted {
                        service: svc,
                        quiesce_us: u64::from(c.next_u16()),
                        generation: u64::from(c.next_u16()),
                    },
                    1 => HudEventKind::KernelSxkcHotswapCompleted {
                        handoff_us: u64::from(c.next_u16()),
                        epoch: u64::from(c.next_u16()),
                    },
                    2 => HudEventKind::InstantRollbackTriggered {
                        service: svc,
                        reason,
                    },
                    3 => HudEventKind::TimeTravelRewind {
                        service: svc,
                        snapshot_id: u64::from(c.next_u16()),
                        rewind_us: u64::from(c.next_u16()),
                    },
                    4 => HudEventKind::FilterGrafted {
                        service: svc,
                        filter_name: filt,
                    },
                    5 => HudEventKind::FilterPruned {
                        service: svc,
                        filter_name: filt,
                    },
                    6 => HudEventKind::X9MigrationProgress {
                        service: svc,
                        target_node: node,
                        progress_permille: c.next_u16(),
                    },
                    7 => HudEventKind::X9MigrationCommitted {
                        service: svc,
                        target_node: node,
                    },
                    _ => HudEventKind::X9MigrationAbortedSourceLive {
                        service: svc,
                        target_node: node,
                        reason,
                    },
                };

                let enqueue_ts = if c.next_u8() % 13 == 0 {
                    u64::MAX.saturating_sub(u64::from(c.next_u16()))
                } else {
                    now_ms
                };
                let id = hud.enqueue(event, enqueue_ts);
                if known_ids.len() < 32 {
                    known_ids.push(id);
                }
            }
            3 => {
                now_ms = now_ms.saturating_add(u64::from(c.next_u16() % 8_000));
                let _ = hud.tick(now_ms);
            }
            _ => {
                if !known_ids.is_empty() && c.next_bool() {
                    let id = known_ids[usize::from(c.next_u8()) % known_ids.len()];
                    let _ = hud.dismiss(id);
                } else if c.next_u8() % 4 == 0 {
                    hud.clear();
                }
            }
        }

        // Core HUD invariants.
        assert!(hud.len() <= MAX_TOASTS);
        assert!(hud.non_blocking);
        assert!(hud.active_toasts().iter().all(|t| !t.focus_stealing));
        hud.audit_canonical_terminology()
            .expect("canonical HUD events must pass terminology audit");

        let unlocked = hud.render_visible_toasts(false);
        let locked = hud.render_visible_toasts(true);
        assert_eq!(unlocked.len(), hud.len());
        assert_eq!(locked.len(), hud.len());
        for t in &locked {
            if let Some(p) = t.progress_permille {
                assert!(p <= MAX_PROGRESS_PERMILLE);
            }
            if suppress_when_locked {
                assert!(t.redacted);
                let line = t.to_banner_line();
                assert!(!line.contains("vault-svc"));
                assert!(!line.contains("node-prod-7"));
            }
        }
    }

    // Exercise raw progress bar & terminology line auditor on arbitrary bytes.
    let p = c.next_u16();
    assert!(clamp_progress_permille(p) <= MAX_PROGRESS_PERMILLE);
    let bar = format_progress_bar(p);
    assert!(bar.starts_with('[') && bar.ends_with('%'));

    let raw_str = String::from_utf8_lossy(c.remaining()).into_owned();
    let _ = audit_canonical_terminology_lines(&[raw_str]);
    let _ = (hud.evicted_count(), hud.expired_count());
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 5 {
        0 => fuzz_time_travel_snapshot(&mut cursor),
        1 => fuzz_live_filter_graft(&mut cursor),
        2 => fuzz_x9_server_migrate(&mut cursor),
        3 => fuzz_live_migration_hud(&mut cursor),
        _ => {
            fuzz_time_travel_snapshot(&mut cursor);
            fuzz_live_filter_graft(&mut cursor);
            fuzz_x9_server_migrate(&mut cursor);
            fuzz_live_migration_hud(&mut cursor);
        }
    }
});
