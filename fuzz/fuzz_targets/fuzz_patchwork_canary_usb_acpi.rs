// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 42 L10: Wave 41 Patchwork Orchestrator, Shadow Canary, Settings
// Hotswap Dashboard, & 4 Peripheral Hotswap State Binary Codecs
//   - servers/patchwork/src/live_update_orchestrator.rs
//   - crates/sex-hotswap/src/shadow_canary.rs
//   - apps/settings/src/hotswap_dashboard.rs
//   - servers/sexusb/src/hotswap_state.rs
//   - servers/sexinput/src/hotswap_state.rs
//   - servers/sexacpi/src/hotswap_state.rs
//   - servers/cufflinks/src/hotswap_state.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../servers/patchwork/src/live_update_orchestrator.rs"]
mod live_update_orchestrator;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/shadow_canary.rs"]
mod shadow_canary;

#[allow(dead_code, unused_imports)]
#[path = "../../apps/settings/src/hotswap_dashboard.rs"]
mod hotswap_dashboard;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexusb/src/hotswap_state.rs"]
mod sexusb_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexinput/src/hotswap_state.rs"]
mod sexinput_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexacpi/src/hotswap_state.rs"]
mod sexacpi_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/cufflinks/src/hotswap_state.rs"]
mod cufflinks_hotswap;

use cufflinks_hotswap::{
    BtDeviceLease, CufflinksHotswapError, CufflinksHotswapState,
    HEADER_LEN as CUFF_HEADER_LEN, MAX_BATTERY_PCT, MAX_ENCODED_LEN as CUFF_MAX_LEN,
    SHA256_LEN as CUFF_SHA256_LEN,
};
use hotswap_dashboard::{
    BootSlot, DashboardAction, HotswapDashboardState, RollbackTarget, CORE_SERVER_NAMES,
    HISTORY_CAPACITY,
};
use live_update_orchestrator::{
    LiveUpdateOrchestrator, SignedOtaBundle, TargetSlot, TrustedReleaseKey, UpdateComponent,
};
use sexacpi_hotswap::{
    AcpiHotswapError, AcpiHotswapState, PowerProfile, ThermalZoneState,
    HEADER_LEN as ACPI_HEADER_LEN, MAX_ENCODED_LEN as ACPI_MAX_LEN, MAX_PERMILLE,
    SHA256_LEN as ACPI_SHA256_LEN,
};
use sexinput_hotswap::{
    ActiveGestureState, GestureKind, InputHotswapState, StuckKeyPolicy,
    HEADER_LEN as INPUT_HEADER_LEN, INTEGRITY_TAG_LEN as INPUT_TAG_LEN,
    MAX_ACCEL_Q16, MAX_ENCODED_LEN as INPUT_MAX_LEN, MAX_KEYMAP_LAYERS, MAX_PRESSED_SCANCODES,
    MAX_REPEAT_DELAY_MS, MAX_REPEAT_RATE_MS, MAX_SENSITIVITY_Q16, MIN_REPEAT_DELAY_MS,
    MIN_REPEAT_RATE_MS, MIN_SENSITIVITY_Q16,
};
use sexusb_hotswap::{
    verify_session_continuity, UsbDeviceLease, UsbHotswapState, XhciRingSeq,
    FIDO2_MIN_HID_REPORT_LEN, HEADER_LEN as USB_HEADER_LEN, INTEGRITY_TAG_LEN as USB_TAG_LEN,
    MAX_ENCODED_LEN as USB_MAX_LEN, MAX_USB_ADDRESS, MAX_XHCI_CONTROLLERS, USB_CLASS_HID,
};
use shadow_canary::{
    sha256 as common_sha256, CanaryBaseline, CanaryPolicy, CanarySample, ShadowCanaryRunner,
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

/// Mode 0: Patchwork `LiveUpdateOrchestrator` bundle classification, anti-rollback,
/// M-of-N HMAC verification, `boot_dag` cycle rejection, and `SlotB` staging.
fn fuzz_patchwork_orchestrator(c: &mut ByteCursor<'_>) {
    let initial_epoch = u64::from(c.next_u16() % 100) + 1;
    let threshold = usize::from(c.next_u8() % 2) + 1;
    let mut orch = LiveUpdateOrchestrator::new(initial_epoch)
        .with_signature_threshold(threshold)
        .expect("threshold >= 1 must succeed");

    let key1_mat = [c.next_u8().wrapping_add(0x11); 32];
    let key2_mat = [c.next_u8().wrapping_add(0x22); 32];
    let key3_mat = [c.next_u8().wrapping_add(0x33); 32];

    let _ = orch.add_trusted_key(TrustedReleaseKey::active("rel-k1", key1_mat, None));
    let _ = orch.add_trusted_key(TrustedReleaseKey::active(
        "rel-k2",
        key2_mat,
        Some(initial_epoch + 10),
    ));
    let _ = orch.add_trusted_key(TrustedReleaseKey::active("rel-k3", key3_mat, None));
    if c.next_bool() {
        let _ = orch.revoke_key("rel-k3");
    }

    // Exercise custom boot_dag edge registration (including self-dep and cycle attempts).
    let dag_nodes = ["collar", "sexfiles", "sexnet", "silk-shell", "ext-svc-a", "ext-svc-b"];
    let edge_attempts = usize::from(c.next_u8() % 4);
    for _ in 0..edge_attempts {
        let src = dag_nodes[usize::from(c.next_u8()) % dag_nodes.len()];
        let dst = dag_nodes[usize::from(c.next_u8()) % dag_nodes.len()];
        let _ = orch.register_server_dependency(src, dst);
        assert!(
            orch.topological_sort_full_dag().is_ok(),
            "boot_dag must remain acyclic after any register_server_dependency call"
        );
    }

    let comp_names = [
        "kaleidoscope",
        "splicy",
        "sexnet",
        "sexfiles",
        "sexdisplay",
        "silk-shell",
        "sex-kernel",
        "uefi-capsule",
        "limine-stage2",
    ];

    let bundle_count = usize::from(c.next_u8() % 4) + 1;
    for b in 0..bundle_count {
        let comp_count = usize::from(c.next_u8() % 4);
        let mut components = Vec::with_capacity(comp_count);
        for _ in 0..comp_count {
            let name = comp_names[usize::from(c.next_u8()) % comp_names.len()];
            let payload = c.next_bytes(24).to_vec();
            let sxkc_ok = c.next_bool();
            let mut comp = UpdateComponent::auto(name, "1.2.3", payload, sxkc_ok);
            if c.next_u8() % 8 == 0 && !comp.payload_bytes.is_empty() {
                // Tamper payload bytes without updating payload_sha256.
                comp.payload_bytes[0] ^= 0xFF;
            }
            components.push(comp);
        }

        let epoch = match c.next_u8() % 4 {
            0 => orch.current_epoch().saturating_sub(1), // rollback attempt
            1 => orch.current_epoch(),
            _ => orch.current_epoch().saturating_add(u64::from(c.next_u8() % 5) + 1),
        };
        let mut bundle = SignedOtaBundle::new(
            alloc::format!("ota-{b}"),
            "2026.12",
            epoch,
            components,
        );

        let sig_mode = c.next_u8() % 6;
        if sig_mode != 0 {
            bundle.sign_with("rel-k1", &key1_mat);
        }
        if sig_mode >= 2 {
            bundle.sign_with("rel-k2", &key2_mat);
        }
        if sig_mode == 3 {
            bundle.sign_with("rel-k3", &key3_mat);
        }
        if sig_mode == 4 && !bundle.signatures.is_empty() {
            bundle.signatures[0].tag[0] ^= 0x01;
        }

        let _ = orch.classify_bundle(&bundle);
        let _ = orch.plan_live_update(&bundle);

        let prev_epoch = orch.current_epoch();
        let prev_zero = orch.zero_reboot_updates_applied();
        let prev_avoided = orch.reboots_avoided();
        if let Ok(receipt) = orch.apply_live_update(&bundle) {
            assert!(
                receipt.security_epoch >= prev_epoch,
                "anti-rollback epoch must never regress"
            );
            if receipt.reboot_required {
                assert_eq!(receipt.staged_slot, Some(TargetSlot::SlotB));
                assert!(orch.staged_slot_b().is_some());
            } else {
                assert_eq!(receipt.staged_slot, None);
                assert_eq!(orch.zero_reboot_updates_applied(), prev_zero.saturating_add(1));
                assert_eq!(orch.reboots_avoided(), prev_avoided.saturating_add(1));
            }
        }

        if c.next_bool() {
            let _ = orch.confirm_slot_b_reboot();
        }
    }
    let _ = orch.audit_receipts();
}

/// Mode 1: `ShadowCanaryRunner` soak window, exact integer percentiles,
/// shadow traffic diffing, and latched rollback invariants.
fn fuzz_shadow_canary(c: &mut ByteCursor<'_>) {
    let policy = CanaryPolicy {
        min_soak_ms: u64::from(c.next_u8() % 100) + 10,
        min_samples: u32::from(c.next_u8() % 16),
        max_p99_us: u64::from(c.next_u16() % 8_000),
        max_p99_regression_pct: u32::from(c.next_u8() % 50),
        max_faults: u32::from(c.next_u8() % 3),
        max_rss_growth_pct: u32::from(c.next_u8() % 50),
        max_shadow_mismatches: u64::from(c.next_u8() % 3),
    };
    let baseline = CanaryBaseline {
        prev_generation: u64::from(c.next_u8()) + 1,
        canary_generation: u64::from(c.next_u8()) + 2,
        baseline_p99_us: u64::from(c.next_u16() % 4_000),
        baseline_rss_bytes: u64::from(c.next_u16()) * 4096,
        soak_start_ms: 1_000,
    };

    let Ok(mut runner) = ShadowCanaryRunner::new(policy, baseline) else {
        return;
    };

    let mut ts_ms = baseline.soak_start_ms;
    let mut latched_terminal = None;
    let steps = usize::from(c.next_u8() % 32) + 4;

    for i in 0..steps {
        ts_ms = ts_ms.saturating_add(u64::from(c.next_u8() % 30));
        let verdict = if c.next_bool() {
            let sample = CanarySample {
                timestamp_ms: ts_ms,
                latency_us: u64::from(c.next_u16() % 10_000),
                faults: if c.next_u8() % 10 == 0 { 1 } else { 0 },
                rss_bytes: baseline
                    .baseline_rss_bytes
                    .saturating_add(u64::from(c.next_u16()) * 1024),
                invariants_ok: c.next_u8() % 12 != 0,
            };
            runner.record_sample(sample)
        } else {
            let p1 = c.next_bytes(24);
            let p2 = if c.next_u8() % 6 == 0 {
                c.next_bytes(24)
            } else {
                p1
            };
            runner.record_shadow_payloads(
                i as u64,
                p1,
                p2,
                u64::from(c.next_u16() % 4_000),
                u64::from(c.next_u16() % 4_000),
            )
        };

        if let Some(prev_term) = latched_terminal {
            assert_eq!(
                verdict, prev_term,
                "terminal canary verdict must remain latched"
            );
        } else if verdict.is_terminal() {
            latched_terminal = Some(verdict);
        }

        assert_eq!(
            runner.rollback_directive().is_some(),
            verdict.is_rollback(),
            "rollback_directive presence must match verdict.is_rollback()"
        );
    }

    let pct = runner.percentiles();
    if pct.sample_count > 0 {
        assert!(pct.min_us <= pct.p50_us);
        assert!(pct.p50_us <= pct.p95_us);
        assert!(pct.p95_us <= pct.p99_us);
        assert!(pct.p99_us <= pct.max_us);
    }

    let diff = runner.shadow_diff_report();
    assert!(diff.mismatch_rate_bps <= 10_000);
}

/// Mode 2: Settings `HotswapDashboardState` actions, SLA badges, bounded 32-entry
/// history ring buffer, and canonical summary rendering.
fn fuzz_hotswap_dashboard(c: &mut ByteCursor<'_>) {
    let active_slot = if c.next_bool() {
        BootSlot::SlotA
    } else {
        BootSlot::SlotB
    };
    let sxkc_ready = c.next_bool();
    let mut dash = HotswapDashboardState::new(u64::from(c.next_u32()), active_slot, sxkc_ready);
    let mut now_secs = dash.uptime_secs_without_reboot;

    let steps = usize::from(c.next_u8() % 44) + 6;
    for _ in 0..steps {
        now_secs = now_secs.saturating_add(u64::from(c.next_u16() % 600));
        let svc_idx = usize::from(c.next_u8()) % (CORE_SERVER_NAMES.len() + 1);
        let svc_name = if svc_idx < CORE_SERVER_NAMES.len() {
            String::from(CORE_SERVER_NAMES[svc_idx])
        } else {
            String::from("unknown-svc")
        };

        let action = match c.next_u8() % 6 {
            0 => DashboardAction::TriggerServerHotswap {
                service_name: svc_name,
                quiesce_us: u64::from(c.next_u16() % 6_000),
                canary_ok: c.next_bool(),
            },
            1 => DashboardAction::TriggerKernelHotswap {
                quiesce_us: u64::from(c.next_u32() % 70_000),
                sxkc_verified: c.next_bool(),
            },
            2 => DashboardAction::InstantRollback {
                target: RollbackTarget::Server(svc_name),
            },
            3 => DashboardAction::InstantRollback {
                target: RollbackTarget::Kernel,
            },
            4 => DashboardAction::RunCanaryCheck {
                service_name: svc_name,
                healthy: c.next_bool(),
                latency_us: u64::from(c.next_u16() % 6_000),
            },
            _ => DashboardAction::StageRebootSlot {
                slot: if c.next_bool() {
                    BootSlot::SlotA
                } else {
                    BootSlot::SlotB
                },
            },
        };

        let _ = dash.apply_action(action, now_secs);
        assert!(dash.history.len() <= HISTORY_CAPACITY);
    }

    let ordered = dash.history.ordered();
    assert_eq!(ordered.len(), dash.history.len());
    for pair in ordered.windows(2) {
        assert!(pair[0].sequence < pair[1].sequence);
    }
    let lines = dash.render_summary_lines();
    assert!(!lines.is_empty());
}

/// Mode 3: `servers/sexusb/src/hotswap_state.rs` (`SXUS` v1) codec & session continuity.
fn fuzz_sexusb_codec(c: &mut ByteCursor<'_>) {
    let gen = u64::from(c.next_u32()) + 1;
    let mut state = UsbHotswapState::new(gen);

    let ring_count = usize::from(c.next_u8() % (MAX_XHCI_CONTROLLERS as u8 + 1));
    for i in 0..ring_count {
        let _ = state.push_xhci_ring(XhciRingSeq {
            controller_id: i as u8,
            cmd_ring_seq: u64::from(c.next_u32()),
            event_ring_seq: u64::from(c.next_u32()),
            cmd_cycle_bit: c.next_bool(),
            event_cycle_bit: c.next_bool(),
        });
    }

    let dev_count = usize::from(c.next_u8() % 8);
    for i in 0..dev_count {
        let is_fido2 = c.next_u8() % 4 == 0;
        let is_hid = is_fido2 || c.next_bool();
        let device_class = if is_hid { USB_CLASS_HID } else { c.next_u8() };
        let hid_report_len = if is_fido2 {
            FIDO2_MIN_HID_REPORT_LEN + u16::from(c.next_u8())
        } else if is_hid {
            u16::from(c.next_u8() % 64) + 1
        } else {
            0
        };
        let fido2_channel_id = if is_fido2 {
            (i as u32) + 1
        } else {
            0
        };
        let _ = state.push_device(UsbDeviceLease {
            slot_id: (i as u8) + 1,
            bus: (i as u8) % (MAX_XHCI_CONTROLLERS as u8),
            address: ((i as u8) % MAX_USB_ADDRESS) + 1,
            vid: c.next_u16(),
            pid: c.next_u16(),
            device_class,
            hid_report_len,
            fido2_channel_id,
            active_endpoints_mask: c.next_u32(),
            suspended: c.next_bool(),
        });
    }

    let mut buf = [0u8; USB_MAX_LEN];
    let len = state.encode(&mut buf).expect("valid UsbHotswapState must encode");
    assert_eq!(len, state.encoded_len());
    let wire = &buf[..len];
    let decoded = UsbHotswapState::decode(wire).expect("valid SXUS must decode");
    assert_eq!(state, decoded);

    // Continuity check across generation bump.
    let mut next_state = decoded;
    next_state.generation = decoded.generation.saturating_add(1);
    assert!(verify_session_continuity(&decoded, &next_state).is_ok());
    // Regression check: same generation must fail.
    assert!(verify_session_continuity(&decoded, &decoded).is_err());

    // Tamper without re-hashing -> must fail.
    let mutations = c.next_bytes(16);
    let mut tampered = wire.to_vec();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(UsbHotswapState::decode(&tampered).is_err());
    }

    // Re-signed deep payload mutation.
    if wire.len() > USB_HEADER_LEN + USB_TAG_LEN {
        let mut deep = wire.to_vec();
        let body_len = deep.len() - USB_TAG_LEN;
        apply_mutations(&mut deep[USB_HEADER_LEN..body_len], mutations);
        let tag = common_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&tag);
        let _ = UsbHotswapState::decode(&deep);
    }

    // Truncation & trailing byte.
    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(UsbHotswapState::decode(&wire[..trunc]).is_err());
    let mut extra = wire.to_vec();
    extra.push(c.next_u8());
    assert!(UsbHotswapState::decode(&extra).is_err());
}

/// Mode 4: `servers/sexinput/src/hotswap_state.rs` (`SXIN` v1) codec & stuck-key policy.
fn fuzz_sexinput_codec(c: &mut ByteCursor<'_>) {
    let mut state = InputHotswapState::new(u64::from(c.next_u32()) + 1);
    state.modifiers = c.next_u8();
    state.stuck_key_policy = if c.next_bool() {
        StuckKeyPolicy::AutoReleaseOnHydrate
    } else {
        StuckKeyPolicy::PreserveHeldKeys
    };
    state.keymap_layer_id = c.next_u8() % MAX_KEYMAP_LAYERS;
    state.repeat_delay_ms =
        MIN_REPEAT_DELAY_MS + (c.next_u16() % (MAX_REPEAT_DELAY_MS - MIN_REPEAT_DELAY_MS + 1));
    state.repeat_rate_ms =
        MIN_REPEAT_RATE_MS + (c.next_u16() % (MAX_REPEAT_RATE_MS - MIN_REPEAT_RATE_MS + 1));
    let sens_span = (MAX_SENSITIVITY_Q16 - MIN_SENSITIVITY_Q16 + 1) as u32;
    state.pointer_sensitivity_q16 = MIN_SENSITIVITY_Q16 + ((c.next_u32() % sens_span) as i32);
    state.pointer_accel_q16 = (c.next_u32() % ((MAX_ACCEL_Q16 + 1) as u32)) as i32;
    state.touchpad_natural_scroll = c.next_bool();
    state.touchpad_tap_to_click = c.next_bool();

    let gkind = match c.next_u8() % 6 {
        0 => GestureKind::None,
        1 => GestureKind::TwoFingerScroll,
        2 => GestureKind::PinchZoom,
        3 => GestureKind::ThreeFingerSwipe,
        4 => GestureKind::FourFingerSwipe,
        _ => GestureKind::TapDrag,
    };
    let fingers = if gkind == GestureKind::None {
        0
    } else {
        (c.next_u8() % 5) + 1
    };
    state.gesture_state = ActiveGestureState {
        kind: gkind,
        finger_count: fingers,
        accum_dx_q16: c.next_u32() as i32,
        accum_dy_q16: c.next_u32() as i32,
        active_chord_mask: c.next_u32(),
        chord_layer_id: c.next_u8() % MAX_KEYMAP_LAYERS,
    };

    let key_count = usize::from(c.next_u8() % (MAX_PRESSED_SCANCODES as u8 + 1));
    for i in 0..key_count {
        let sc = ((i as u8) * 3 + 1).max(1);
        let _ = state.push_pressed_scancode(sc);
    }

    let mut buf = [0u8; INPUT_MAX_LEN];
    let len = state.encode(&mut buf).expect("valid InputHotswapState must encode");
    assert_eq!(len, state.encoded_len());
    let wire = &buf[..len];
    let mut decoded = InputHotswapState::decode(wire).expect("valid SXIN must decode");
    assert_eq!(state, decoded);

    // Stuck-key resolution invariant check.
    let mut releases = [0u8; MAX_PRESSED_SCANCODES];
    let rel_count = decoded.resolve_stuck_keys(&mut releases);
    if decoded.stuck_key_policy == StuckKeyPolicy::AutoReleaseOnHydrate {
        assert_eq!(rel_count, state.pressed_scancodes().len());
        assert!(decoded.pressed_scancodes().is_empty());
        assert_eq!(decoded.modifiers, 0);
    } else {
        assert_eq!(rel_count, 0);
        assert_eq!(decoded.pressed_scancodes(), state.pressed_scancodes());
    }

    // Tamper, re-signed deep mutation, truncation & trailing byte.
    let mutations = c.next_bytes(16);
    let mut tampered = wire.to_vec();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(InputHotswapState::decode(&tampered).is_err());
    }

    if wire.len() > INPUT_HEADER_LEN + INPUT_TAG_LEN {
        let mut deep = wire.to_vec();
        let body_len = deep.len() - INPUT_TAG_LEN;
        apply_mutations(&mut deep[INPUT_HEADER_LEN..body_len], mutations);
        let tag = common_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&tag);
        let _ = InputHotswapState::decode(&deep);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(InputHotswapState::decode(&wire[..trunc]).is_err());
    let mut extra = wire.to_vec();
    extra.push(c.next_u8());
    assert!(InputHotswapState::decode(&extra).is_err());
}

/// Mode 5: `servers/sexacpi/src/hotswap_state.rs` (`SXAC` v1) codec & fail-safe fan floor.
fn fuzz_sexacpi_codec(c: &mut ByteCursor<'_>) {
    let profile = match c.next_u8() % 3 {
        0 => PowerProfile::Performance,
        1 => PowerProfile::Balanced,
        _ => PowerProfile::PowerSaver,
    };
    let mut state = AcpiHotswapState::new(u64::from(c.next_u32()) + 1, profile);
    state.battery_soc_permille = c.next_u16() % (MAX_PERMILLE + 1);
    state.ac_online = c.next_bool();
    state.lid_closed = c.next_bool();
    state.inhibit_sleep_leases = c.next_u32();

    let zone_count = usize::from(c.next_u8() % 8);
    for i in 0..zone_count {
        let passive = 50_000 + i32::from(c.next_u8()) * 100;
        let critical = passive + 10_000 + i32::from(c.next_u8()) * 100;
        let temp = 30_000 + i32::from(c.next_u8()) * 250;
        let mut zone = ThermalZoneState {
            zone_id: i as u16,
            temp_millicelsius: temp,
            trip_passive_mc: passive,
            trip_critical_mc: critical,
            fan_pwm_permille: c.next_u16() % (MAX_PERMILLE + 1),
        };
        zone.enforce_failsafe_fan_floor();
        let _ = state.add_thermal_zone(zone);
    }

    let mut buf = [0u8; ACPI_MAX_LEN];
    let len = state.encode(&mut buf).expect("valid AcpiHotswapState must encode");
    assert_eq!(len, state.encoded_len());
    let wire = &buf[..len];
    let decoded = AcpiHotswapState::decode(wire).expect("valid SXAC must decode");
    assert_eq!(state, decoded);

    // Fail-safe fan floor violation MUST be rejected.
    let unsafe_zone = ThermalZoneState {
        zone_id: 99,
        temp_millicelsius: 85_000,
        trip_passive_mc: 75_000,
        trip_critical_mc: 100_000,
        fan_pwm_permille: 0,
    };
    assert!(matches!(
        unsafe_zone.validate(),
        Err(AcpiHotswapError::FailsafeFanFloorViolated { .. })
    ));

    // Tamper, re-signed deep mutation, truncation & trailing byte.
    let mutations = c.next_bytes(16);
    let mut tampered = wire.to_vec();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(AcpiHotswapState::decode(&tampered).is_err());
    }

    if wire.len() > ACPI_HEADER_LEN + ACPI_SHA256_LEN {
        let mut deep = wire.to_vec();
        let body_len = deep.len() - ACPI_SHA256_LEN;
        apply_mutations(&mut deep[ACPI_HEADER_LEN..body_len], mutations);
        let tag = common_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&tag);
        let _ = AcpiHotswapState::decode(&deep);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(AcpiHotswapState::decode(&wire[..trunc]).is_err());
    let mut extra = wire.to_vec();
    extra.push(c.next_u8());
    assert!(AcpiHotswapState::decode(&extra).is_err());
}

/// Mode 6: `servers/cufflinks/src/hotswap_state.rs` (`SXBT` v1) codec & fail-closed discoverability.
fn fuzz_cufflinks_codec(c: &mut ByteCursor<'_>) {
    let powered = c.next_bool();
    let mut state = CufflinksHotswapState::new(u64::from(c.next_u32()) + 1, powered);
    state.discoverable = c.next_bool();
    if !state.adapter_powered && state.discoverable {
        assert_eq!(
            state.validate(),
            Err(CufflinksHotswapError::DiscoverableWhilePoweredOff),
            "discoverable while powered off must be refused"
        );
        state.sanitize_fail_closed();
    }
    if !state.adapter_powered {
        assert!(!state.effective_discoverable());
    }

    let dev_count = usize::from(c.next_u8() % 8);
    let mut connected_indices = Vec::new();
    for i in 0..dev_count {
        let connected = c.next_bool();
        let lease = BtDeviceLease {
            bd_addr: [0xA4, 0xC1, 0x38, 0x00, c.next_u8(), i as u8],
            connected,
            le_audio_cis_handle: c.next_u16(),
            codec_id: c.next_u8(),
            battery_pct: c.next_u8() % (MAX_BATTERY_PCT + 1),
            rssi_dbm: c.next_u8() as i8,
            multipoint_slot: c.next_u8() % 4,
        };
        if let Ok(idx) = state.add_paired_device(lease) {
            if connected {
                connected_indices.push(idx);
            }
        }
    }
    if !connected_indices.is_empty() && c.next_bool() {
        let pick = usize::from(c.next_u8()) % connected_indices.len();
        state.active_audio_device_idx = Some(connected_indices[pick]);
    }

    let mut buf = [0u8; CUFF_MAX_LEN];
    let len = state
        .encode(&mut buf)
        .expect("valid CufflinksHotswapState must encode");
    assert_eq!(len, state.encoded_len());
    let wire = &buf[..len];
    let decoded = CufflinksHotswapState::decode(wire).expect("valid SXBT must decode");
    assert_eq!(state, decoded);

    // Tamper, re-signed deep mutation, truncation & trailing byte.
    let mutations = c.next_bytes(16);
    let mut tampered = wire.to_vec();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(CufflinksHotswapState::decode(&tampered).is_err());
    }

    if wire.len() > CUFF_HEADER_LEN + CUFF_SHA256_LEN {
        let mut deep = wire.to_vec();
        let body_len = deep.len() - CUFF_SHA256_LEN;
        apply_mutations(&mut deep[CUFF_HEADER_LEN..body_len], mutations);
        let tag = common_sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&tag);
        let _ = CufflinksHotswapState::decode(&deep);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(CufflinksHotswapState::decode(&wire[..trunc]).is_err());
    let mut extra = wire.to_vec();
    extra.push(c.next_u8());
    assert!(CufflinksHotswapState::decode(&extra).is_err());
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    // Always feed raw input directly to all 4 peripheral capsule decoders (cross-protocol confusion).
    let _ = UsbHotswapState::decode(data);
    let _ = InputHotswapState::decode(data);
    let _ = AcpiHotswapState::decode(data);
    let _ = CufflinksHotswapState::decode(data);

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 8 {
        0 => fuzz_patchwork_orchestrator(&mut cursor),
        1 => fuzz_shadow_canary(&mut cursor),
        2 => fuzz_hotswap_dashboard(&mut cursor),
        3 => fuzz_sexusb_codec(&mut cursor),
        4 => fuzz_sexinput_codec(&mut cursor),
        5 => fuzz_sexacpi_codec(&mut cursor),
        6 => fuzz_cufflinks_codec(&mut cursor),
        _ => {
            fuzz_patchwork_orchestrator(&mut cursor);
            fuzz_shadow_canary(&mut cursor);
            fuzz_hotswap_dashboard(&mut cursor);
            fuzz_sexusb_codec(&mut cursor);
            fuzz_sexinput_codec(&mut cursor);
            fuzz_sexacpi_codec(&mut cursor);
            fuzz_cufflinks_codec(&mut cursor);
        }
    }
});
