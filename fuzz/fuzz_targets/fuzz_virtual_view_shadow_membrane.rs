// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 44 L10: Wave 43 Server Superpowers Fuzzing (Per-App Virtual Views,
// Shadow A/B Driver Runner, O(1) Capability Membrane & Spindle Live Inspector)
//   - crates/sex-hotswap/src/per_app_virtual_view.rs
//   - crates/sex-hotswap/src/shadow_ab_driver.rs
//   - crates/sex-ipc-fast/src/capability_membrane.rs
//   - apps/spindle/src/live_inspector_ui.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/per_app_virtual_view.rs"]
mod per_app_virtual_view;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/shadow_ab_driver.rs"]
mod shadow_ab_driver;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/capability_membrane.rs"]
mod capability_membrane;

#[allow(dead_code, unused_imports)]
#[path = "../../apps/spindle/src/live_inspector_ui.rs"]
mod live_inspector_ui;

use capability_membrane::{
    DelegatedCap, MembraneError, MembraneId, MembraneRegistry, ObjectId, MAX_MEMBRANE_DEPTH,
    RIGHT_GRANT, RIGHT_READ, RIGHT_SEND, RIGHT_WRITE,
};
use live_inspector_ui::{
    audit_lines_canonical_terminology, format_bps_pct, format_speedup_bps, FilterKind,
    InspectorAction, InspectorTab, LiveInspectorState, MAX_CHECKPOINTS_PER_SERVER,
    MAX_EVENT_LOG_ENTRIES, MAX_FILTERS_PER_CHANNEL, RIGHT_AUDIT, RIGHT_CRYPTO, RIGHT_INSPECT,
    RIGHT_READ as UI_RIGHT_READ, RIGHT_TRANSFORM, RIGHT_WRITE as UI_RIGHT_WRITE,
};
use per_app_virtual_view::{
    normalize_virtual_path, AppPdId, ClipboardScope, Ipv4Cidr, MediaViewBounds, MountAccess,
    MountEntry, NetDirection, NetMode, NetPacket, NetProtocol, NetRule, NetViewPolicy,
    VfsOverlayView, ViewError, VirtualViewRegistry,
};
use shadow_ab_driver::{
    DriverInstance, DriverResponse, DriverRole, MirroredRequest, ShadowAbConfig, ShadowAbRunner,
    ShadowPolicy, SideEffectAttempt, SideEffectKind, LATENCY_RING_CAPACITY, MAX_MISMATCH_LOG,
    VIRTUAL_SINK_CAPACITY,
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

fn build_standard_vfs(data_quota: u64, tmp_quota: u64) -> VfsOverlayView {
    let mut vfs = VfsOverlayView::new();
    let _ = vfs.add_mount(
        MountEntry::new("/app", 1, MountAccess::ReadOnly, 0).expect("valid /app mount"),
    );
    let _ = vfs.add_mount(
        MountEntry::new("/data", 2, MountAccess::CopyOnWrite, data_quota)
            .expect("valid /data mount"),
    );
    let _ = vfs.add_mount(
        MountEntry::new("/tmp", 0, MountAccess::CopyOnWrite, tmp_quota).expect("valid /tmp mount"),
    );
    vfs
}

/// Mode 0: `VirtualViewRegistry` per-app VFS overlay (path normalization, CoW isolation,
/// whiteouts, byte quotas, path-escape refusal), virtual network namespace (airgap,
/// loopback PD isolation, CIDR/port allowlists), media bounds, monotonic child-view
/// derivation, and cascading revocation.
fn fuzz_per_app_virtual_view(c: &mut ByteCursor<'_>) {
    // 1. Fuzz canonical path normalizer directly with arbitrary UTF-8 bytes.
    let raw_path = String::from_utf8_lossy(c.remaining());
    if let Ok(norm) = normalize_virtual_path(&raw_path) {
        assert!(norm.starts_with('/'));
        assert!(!norm.as_bytes().contains(&0));
        assert!(!norm.split('/').any(|seg| seg == ".."));
    }

    // 2. Fuzz CIDR & NetRule constructors with arbitrary prefix lengths / ports.
    let probe_cidr = Ipv4Cidr::new([c.next_u8(), c.next_u8(), c.next_u8(), c.next_u8()], c.next_u8());
    if let Ok(cidr) = probe_cidr {
        assert!(cidr.prefix_len <= 32);
        let _ = NetRule::new(
            NetDirection::Egress,
            NetProtocol::Any,
            cidr,
            c.next_u16(),
            c.next_u16(),
        );
    }

    // 3. Multi-app VirtualViewRegistry fuzzing.
    let mut reg = VirtualViewRegistry::new();
    let _ = reg.seed_base_file(1, "bin/viewer", b"ELF-VIEWER".to_vec());
    let _ = reg.seed_base_file(2, "cfg.ini", b"mode=safe".to_vec());
    let _ = reg.seed_base_file(2, "sub/doc.txt", b"hello".to_vec());

    let app_a = AppPdId::new(100);
    let app_b = AppPdId::new(200);

    let mut net_a = NetViewPolicy::filtered(true);
    let _ = net_a.add_rule(
        NetRule::new(
            NetDirection::Egress,
            NetProtocol::Tcp,
            Ipv4Cidr::new([10, 0, 0, 0], 8).expect("valid CIDR"),
            80,
            443,
        )
        .expect("valid NetRule"),
    );

    let media_a = MediaViewBounds {
        max_surface_width: 1920,
        max_surface_height: 1080,
        max_surfaces: 4,
        allow_screen_capture: c.next_bool(),
        allow_mic_capture: c.next_bool(),
        allow_audio_playback: true,
        clipboard: ClipboardScope::ReadOnlyHost,
    };

    reg.register_view(app_a, build_standard_vfs(512, 256), net_a, media_a)
        .expect("register app_a");
    reg.register_view(
        app_b,
        build_standard_vfs(256, 128),
        NetViewPolicy::offline_airgap(),
        MediaViewBounds::default(),
    )
    .expect("register app_b");

    let mut apps = alloc::vec![app_a, app_b];
    let mut next_pd: u64 = 300;
    const PATHS: [&str; 9] = [
        "/app/bin/viewer",
        "/data/cfg.ini",
        "/data/sub/doc.txt",
        "/tmp/scratch.bin",
        "/data/../etc/passwd",
        "/apple/escape",
        "relative/path",
        "/unmounted/file",
        "/data/bad\0nul",
    ];

    let ops = usize::from(c.next_u8() % 44) + 8;
    for _ in 0..ops {
        let app = apps[usize::from(c.next_u8()) % apps.len()];
        match c.next_u8() % 8 {
            0 => {
                let p = PATHS[usize::from(c.next_u8()) % PATHS.len()];
                let res = reg.vfs_read(app, p);
                if p.contains("..") || !p.starts_with('/') || p.contains('\0') {
                    if reg.get_active_view(app).is_ok() {
                        assert_eq!(res, Err(ViewError::PathEscapeDenied));
                    }
                }
            }
            1 => {
                let p = PATHS[usize::from(c.next_u8()) % PATHS.len()];
                let data = c.take_bytes(96);
                let res = reg.vfs_write(app, p, data);
                if p == "/app/bin/viewer" && reg.get_active_view(app).is_ok() {
                    assert_eq!(res, Err(ViewError::ReadOnlyMount));
                }
            }
            2 => {
                let p = PATHS[usize::from(c.next_u8()) % PATHS.len()];
                let _ = reg.vfs_delete(app, p);
            }
            3 => {
                let dir = if c.next_bool() {
                    NetDirection::Egress
                } else {
                    NetDirection::Ingress
                };
                let proto = match c.next_u8() % 3 {
                    0 => NetProtocol::Tcp,
                    1 => NetProtocol::Udp,
                    _ => NetProtocol::Any,
                };
                let ip = if c.next_u8() % 3 == 0 {
                    [127, 0, 0, 1]
                } else if c.next_u8() % 2 == 0 {
                    [10, c.next_u8(), c.next_u8(), c.next_u8()]
                } else {
                    [c.next_u8(), c.next_u8(), c.next_u8(), c.next_u8()]
                };
                let target_pd = if c.next_bool() {
                    Some(app)
                } else {
                    Some(apps[usize::from(c.next_u8()) % apps.len()])
                };
                let pkt = NetPacket {
                    direction: dir,
                    protocol: proto,
                    remote_ip: ip,
                    port: c.next_u16(),
                    target_loopback_pd: target_pd,
                };
                let _ = reg.check_net_packet(app, &pkt);
            }
            4 => {
                let req_w = c.next_u32();
                let req_h = c.next_u32();
                if let Ok(view) = reg.get_active_view(app) {
                    let max_w = view.media.max_surface_width;
                    let max_h = view.media.max_surface_height;
                    let (cw, ch) = reg
                        .clamp_display_surface(app, req_w, req_h)
                        .expect("active view must clamp surface");
                    assert!(cw <= max_w && ch <= max_h);
                    let _ = view.media.check_surface_count(c.next_u16() % 8);
                }
                let _ = reg.check_screen_capture(app);
                let _ = reg.check_mic_capture(app);
                let _ = reg.check_audio_playback(app);
                let scope = match c.next_u8() % 4 {
                    0 => ClipboardScope::Denied,
                    1 => ClipboardScope::AppLocalOnly,
                    2 => ClipboardScope::ReadOnlyHost,
                    _ => ClipboardScope::ReadWriteHost,
                };
                let _ = reg.check_clipboard(app, scope);
            }
            5 => {
                // Derive child view (either attenuated or intentionally escalated).
                if apps.len() < 12 {
                    let child_id = AppPdId::new(next_pd);
                    next_pd = next_pd.saturating_add(1);
                    let escalate = c.next_bool();
                    let child_vfs = if escalate {
                        // Attempt RO -> CoW escalation on /app.
                        let mut v = VfsOverlayView::new();
                        let _ = v.add_mount(
                            MountEntry::new("/app", 1, MountAccess::CopyOnWrite, 128)
                                .expect("valid mount"),
                        );
                        v
                    } else {
                        let mut v = VfsOverlayView::new();
                        let _ = v.add_mount(
                            MountEntry::new("/app", 1, MountAccess::ReadOnly, 0)
                                .expect("valid mount"),
                        );
                        v
                    };
                    let child_net = if escalate {
                        NetViewPolicy {
                            mode: NetMode::Filtered,
                            allow_loopback: true,
                            rules: Vec::new(),
                        }
                    } else {
                        NetViewPolicy::offline_airgap()
                    };
                    let child_media = if escalate {
                        MediaViewBounds {
                            max_surface_width: 4096,
                            max_surface_height: 2160,
                            max_surfaces: 16,
                            allow_screen_capture: true,
                            allow_mic_capture: true,
                            allow_audio_playback: true,
                            clipboard: ClipboardScope::ReadWriteHost,
                        }
                    } else {
                        MediaViewBounds::fail_closed(800, 600, 2)
                    };
                    let res = reg.derive_child_view(app, child_id, child_vfs, child_net, child_media);
                    if escalate && reg.get_active_view(app).is_ok() {
                        assert_eq!(res, Err(ViewError::EscalationDenied));
                    }
                    if res.is_ok() {
                        apps.push(child_id);
                    }
                }
            }
            _ => {
                // Revoke a non-root or child view and confirm revoked refusal.
                if apps.len() > 2 {
                    let idx = usize::from(c.next_u8()) % (apps.len() - 2) + 2;
                    let target = apps[idx];
                    if reg.revoke_view(target, c.next_bool()).is_ok() {
                        assert_eq!(
                            reg.get_active_view(target),
                            Err(ViewError::ViewRevoked(target))
                        );
                    }
                }
            }
        }
    }

    let _ = reg.active_view_count();
    let _ = reg.telemetry();
}

/// Mode 1: `ShadowAbRunner` live A/B mirroring, strict shadow side-effect isolation,
/// exact `(status_code, response_sha256)` parity checks, bounded 256-sample `p50`/`p95`/`p99`
/// integer latency rings, atomic `hotswap` promotion, and `prune` rollback paths.
fn fuzz_shadow_ab_driver(c: &mut ByteCursor<'_>) {
    // Exercise config validation including zero bounds.
    let probe_cfg = ShadowAbConfig {
        min_requests: u64::from(c.next_u8() % 4),
        max_p99_ratio_bps: u64::from(c.next_u8() % 4),
        policy: ShadowPolicy::DenyExternalSideEffects,
    };
    let _ = probe_cfg.validate();

    let cfg = ShadowAbConfig {
        min_requests: u64::from(c.next_u8() % 12) + 1,
        max_p99_ratio_bps: u64::from(c.next_u16() % 15_000) + 5_000,
        policy: ShadowPolicy::DenyExternalSideEffects,
    };
    let primary = DriverInstance::new(1, 1, "sexnvme-v1", 0x1001, DriverRole::Primary);
    let mut runner = ShadowAbRunner::new(primary, cfg).expect("valid ShadowAbRunner must init");

    let mut next_shadow_id: u64 = 2;
    let mut req_id: u64 = 1;
    let ops = usize::from(c.next_u8() % 52) + 8;

    for _ in 0..ops {
        match c.next_u8() % 6 {
            0 => {
                // Graft a candidate shadow (occasionally duplicate primary ID).
                let sid = if c.next_u8() % 8 == 0 {
                    runner.primary().id
                } else {
                    let id = next_shadow_id;
                    next_shadow_id = next_shadow_id.saturating_add(1);
                    id
                };
                let shadow = DriverInstance::new(
                    sid,
                    sid,
                    format!("sexnvme-v{sid}"),
                    0x2000 + sid,
                    DriverRole::Shadow,
                );
                let _ = runner.graft_shadow(shadow);
            }
            1 | 2 => {
                // Mirror a live IPC request across primary and shadow.
                let req = MirroredRequest {
                    request_id: req_id,
                    opcode: u32::from(c.next_u8() % 16),
                    payload_len: u32::from(c.next_u16()),
                    timestamp_us: req_id.saturating_mul(100),
                };
                req_id = req_id.saturating_add(1);

                let base_hash = [c.next_u8(); 32];
                let p_lat = u64::from(c.next_u16() % 2_000) + 10;
                let s_lat = u64::from(c.next_u16() % 3_000) + 10;
                let p_resp = DriverResponse::clean(0, base_hash, p_lat, 512);

                let s_status = if c.next_u8() % 11 == 0 { -5 } else { 0 };
                let s_hash = if c.next_u8() % 11 == 0 {
                    [base_hash[0].wrapping_add(1); 32]
                } else {
                    base_hash
                };
                let mut s_resp = DriverResponse::clean(s_status, s_hash, s_lat, 512);
                if c.next_u8() % 13 == 0 {
                    let kind = match c.next_u8() % 4 {
                        0 => SideEffectKind::MmioWrite,
                        1 => SideEffectKind::DmaCommit,
                        2 => SideEffectKind::DiskWrite,
                        _ => SideEffectKind::ExternalCommit,
                    };
                    s_resp = s_resp.with_side_effect(SideEffectAttempt {
                        request_id: req.request_id,
                        kind,
                        target_addr: c.next_u64(),
                        len: u32::from(c.next_u16()),
                        timestamp_us: req.timestamp_us,
                    });
                }
                let _ = runner.mirror_request(req, p_resp, s_resp);
            }
            3 => {
                // Out-of-band side-effect interception.
                let attempt = SideEffectAttempt {
                    request_id: 0,
                    kind: SideEffectKind::MmioWrite,
                    target_addr: 0xFEB0_0000,
                    len: 4,
                    timestamp_us: req_id.saturating_mul(100),
                };
                let _ = runner.record_shadow_side_effect(attempt);
            }
            4 => {
                let _ = runner.promote_shadow();
            }
            _ => {
                let _ = runner.reset_to_inactive();
            }
        }

        // Strict isolation & bounded ring invariants.
        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert!(runner.virtual_sink().len() <= VIRTUAL_SINK_CAPACITY);
        assert!(runner.primary_latency_ring().len() <= LATENCY_RING_CAPACITY);
        assert!(runner.shadow_latency_ring().len() <= LATENCY_RING_CAPACITY);
        assert!(runner.mismatch_log().len() <= MAX_MISMATCH_LOG);
        assert_eq!(runner.primary().role, DriverRole::Primary);

        let cmp = runner.latency_comparison();
        if cmp.primary.sample_count > 0 {
            assert!(cmp.primary.min_us <= cmp.primary.p50_us);
            assert!(cmp.primary.p50_us <= cmp.primary.p95_us);
            assert!(cmp.primary.p95_us <= cmp.primary.p99_us);
            assert!(cmp.primary.p99_us <= cmp.primary.max_us);
        }
        if cmp.shadow.sample_count > 0 {
            assert!(cmp.shadow.min_us <= cmp.shadow.p50_us);
            assert!(cmp.shadow.p50_us <= cmp.shadow.p95_us);
            assert!(cmp.shadow.p95_us <= cmp.shadow.p99_us);
            assert!(cmp.shadow.p99_us <= cmp.shadow.max_us);
        }
    }

    let _ = (
        runner.state(),
        runner.config(),
        runner.shadow(),
        runner.pruned_instances().len(),
        runner.total_mirrored(),
        runner.mismatch_count(),
        runner.side_effect_violations(),
        runner.last_side_effect_violation(),
    );
}

/// Mode 2: `MembraneRegistry` O(1) revocable capability membranes, bounded-depth
/// sub-membrane derivation, strict monotonic attenuation, slot recycling ABA
/// protection, and structural invariant verification after every operation.
fn fuzz_capability_membrane(c: &mut ByteCursor<'_>) {
    let mut reg = MembraneRegistry::new();
    let mut membranes: Vec<MembraneId> = Vec::new();
    let mut caps: Vec<DelegatedCap> = Vec::new();

    let ops = usize::from(c.next_u8() % 56) + 8;
    for _ in 0..ops {
        match c.next_u8() % 7 {
            0 => {
                // Create root membrane.
                let mask = u64::from(c.next_u8()) | RIGHT_READ;
                if let Ok(id) = reg.create_root_membrane(mask) {
                    if membranes.len() < 48 {
                        membranes.push(id);
                    }
                }
            }
            1 => {
                // Derive sub-membrane (attenuated or intentionally escalated).
                if !membranes.is_empty() {
                    let parent = membranes[usize::from(c.next_u8()) % membranes.len()];
                    let parent_mask = reg.membrane(parent).map(|m| m.max_rights_mask).unwrap_or(0);
                    let req_mask = if c.next_u8() % 5 == 0 {
                        // Escalation probe.
                        parent_mask | (1u64 << 20)
                    } else {
                        parent_mask & u64::from(c.next_u8())
                    };
                    let parent_live = reg.is_membrane_live(parent);
                    let parent_depth = reg.membrane(parent).map(|m| m.depth).unwrap_or(0);
                    let res = reg.derive_sub_membrane(parent, req_mask);
                    if parent_live && (req_mask & !parent_mask) != 0 {
                        assert!(
                            matches!(res, Err(MembraneError::PrivilegeEscalation { .. })),
                            "sub-membrane privilege escalation must be denied"
                        );
                    } else if parent_live && parent_depth >= MAX_MEMBRANE_DEPTH {
                        assert!(
                            matches!(res, Err(MembraneError::MaxDepthExceeded { .. })),
                            "sub-membrane beyond MAX_MEMBRANE_DEPTH must be denied"
                        );
                    }
                    if let Ok(child) = res {
                        if membranes.len() < 48 {
                            membranes.push(child);
                        }
                    }
                }
            }
            2 => {
                // Delegate capability inside a membrane.
                if !membranes.is_empty() {
                    let mid = membranes[usize::from(c.next_u8()) % membranes.len()];
                    let rights = if c.next_u8() % 5 == 0 {
                        RIGHT_READ | RIGHT_WRITE | RIGHT_SEND | RIGHT_GRANT | (1u64 << 30)
                    } else {
                        u64::from(c.next_u8())
                    };
                    if let Ok(cap) = reg.delegate_cap(mid, ObjectId(u64::from(c.next_u16())), rights)
                    {
                        if caps.len() < 48 {
                            caps.push(cap);
                        }
                    }
                }
            }
            3 => {
                // Attenuate an existing capability into another membrane.
                if !caps.is_empty() && !membranes.is_empty() {
                    let parent_cap = caps[usize::from(c.next_u8()) % caps.len()];
                    let target_mid = membranes[usize::from(c.next_u8()) % membranes.len()];
                    let new_rights = parent_cap.rights_mask & u64::from(c.next_u8());
                    if let Ok(cap) = reg.attenuate_cap(&parent_cap, target_mid, new_rights) {
                        if caps.len() < 48 {
                            caps.push(cap);
                        }
                    }
                }
            }
            4 => {
                // Validate a tracked or forged DelegatedCap.
                let cap = if !caps.is_empty() && c.next_u8() % 6 != 0 {
                    caps[usize::from(c.next_u8()) % caps.len()]
                } else {
                    DelegatedCap {
                        cap_id: capability_membrane::CapId(u64::from(c.next_u16())),
                        membrane_id: MembraneId(u32::from(c.next_u8())),
                        membrane_gen: u64::from(c.next_u8() % 8),
                        rights_mask: u64::from(c.next_u8()),
                        target_object_id: ObjectId(u64::from(c.next_u16())),
                    }
                };
                let required = u64::from(c.next_u8());
                let chk = reg.check_cap(&cap, required);
                let val = reg.validate_cap(&cap, required);
                assert_eq!(chk, val);
            }
            5 => {
                // Revoke a membrane in O(1) and verify immediate invalidation.
                if !membranes.is_empty() {
                    let mid = membranes[usize::from(c.next_u8()) % membranes.len()];
                    if reg.revoke_membrane(mid).is_ok() {
                        assert!(!reg.is_membrane_live(mid));
                        for cap in &caps {
                            if cap.membrane_id == mid {
                                assert!(
                                    reg.check_cap(cap, 0).is_err(),
                                    "revoked membrane cap must fail check immediately"
                                );
                            }
                        }
                    }
                }
            }
            _ => {
                // Exercise invalid membrane ID probes.
                let bad_id = MembraneId(u32::from(c.next_u16()) + 128);
                assert!(!reg.is_membrane_live(bad_id));
                assert!(reg.revoke_membrane(bad_id).is_err());
            }
        }

        reg.verify_invariants()
            .expect("MembraneRegistry structural invariants must hold after every op");
    }

    let _ = reg.active_membrane_count();
    let _ = reg.telemetry();
}

/// Mode 3: `LiveInspectorState` Spindle Live Server Superpowers UI controller across
/// `TimeTravel`, `FilterPipeline`, and `ShadowAb` tabs, enforcing capability
/// non-amplification, latency/memory budgets, promotion gates, and canonical
/// SexOS terminology.
fn fuzz_live_inspector_ui(c: &mut ByteCursor<'_>) {
    let mut state = LiveInspectorState::with_default_topology();

    const SERVERS: [&str; 4] = ["sexnet", "sexaudio", "sexfs", "unknown-svc"];
    const CHANNELS: [&str; 4] = ["net.ingress", "audio.dsp", "fs.block", "unknown.chan"];
    const SERVICES: [&str; 3] = ["sexnvme", "sexnet", "sexaudio"];
    const FILTER_NAMES: [&str; 4] = ["pkt-guard", "eq-stage", "lz4-stream", "audit-tap"];

    let ops = usize::from(c.next_u8() % 44) + 8;
    for _ in 0..ops {
        let action = match c.next_u8() % 11 {
            0 => {
                let tab = match c.next_u8() % 3 {
                    0 => InspectorTab::TimeTravel,
                    1 => InspectorTab::FilterPipeline,
                    _ => InspectorTab::ShadowAb,
                };
                let _ = (tab.next(), tab.prev());
                InspectorAction::SelectTab(tab)
            }
            1 => InspectorAction::CaptureCheckpoint {
                server: String::from(SERVERS[usize::from(c.next_u8()) % SERVERS.len()]),
                state_bytes: u64::from(c.next_u16()) * 1024,
                captured_at_us: u64::from(c.next_u32()),
                label: format!("snap-{}", c.next_u8() % 32),
                state_digest: c.next_u64(),
            },
            2 => InspectorAction::RewindToCheckpoint {
                server: String::from(SERVERS[usize::from(c.next_u8()) % SERVERS.len()]),
                checkpoint_id: u64::from(c.next_u8() % 16) + 1,
                rewind_duration_us: u64::from(c.next_u16() % 4_000),
            },
            3 => InspectorAction::StepForward {
                server: String::from(SERVERS[usize::from(c.next_u8()) % SERVERS.len()]),
            },
            4 => {
                let kind = match c.next_u8() % 5 {
                    0 => FilterKind::PacketInspector,
                    1 => FilterKind::AudioEqVst,
                    2 => FilterKind::FsCompression,
                    3 => FilterKind::FsEncryption,
                    _ => FilterKind::AuditTap,
                };
                let all_rights = UI_RIGHT_READ
                    | UI_RIGHT_WRITE
                    | RIGHT_INSPECT
                    | RIGHT_TRANSFORM
                    | RIGHT_AUDIT
                    | RIGHT_CRYPTO;
                let rights_mask = u64::from(c.next_u8()) & (all_rights | (1u64 << 7));
                InspectorAction::GraftFilter {
                    channel: String::from(CHANNELS[usize::from(c.next_u8()) % CHANNELS.len()]),
                    name: String::from(FILTER_NAMES[usize::from(c.next_u8()) % FILTER_NAMES.len()]),
                    kind,
                    rights_mask,
                    latency_us: u64::from(c.next_u16() % 300),
                }
            }
            5 => InspectorAction::PruneFilter {
                channel: String::from(CHANNELS[usize::from(c.next_u8()) % CHANNELS.len()]),
                filter_id: u64::from(c.next_u8() % 12) + 1,
            },
            6 => {
                let new_kind = match c.next_u8() % 5 {
                    0 => FilterKind::PacketInspector,
                    1 => FilterKind::AudioEqVst,
                    2 => FilterKind::FsCompression,
                    3 => FilterKind::FsEncryption,
                    _ => FilterKind::AuditTap,
                };
                InspectorAction::HotswapFilter {
                    channel: String::from(CHANNELS[usize::from(c.next_u8()) % CHANNELS.len()]),
                    filter_id: u64::from(c.next_u8() % 12) + 1,
                    new_name: format!("filt-v{}", c.next_u8() % 8),
                    new_kind,
                    new_rights_mask: u64::from(c.next_u8() & 0x7F),
                    new_latency_us: u64::from(c.next_u16() % 300),
                }
            }
            7 => {
                let svc = String::from(SERVICES[usize::from(c.next_u8()) % SERVICES.len()]);
                let floor = i64::from(c.next_u16() % 10_001);
                let max_reg = if c.next_bool() { floor } else { -floor };
                InspectorAction::StartShadowAb {
                    service: svc,
                    primary_driver: format!("drv-v{}", c.next_u8() % 4 + 1),
                    shadow_driver: format!("drv-v{}", c.next_u8() % 4 + 5),
                    min_samples_for_promote: u64::from(c.next_u8() % 16),
                    max_regression_bps_for_promote: max_reg,
                }
            }
            8 => InspectorAction::RecordShadowTelemetry {
                service: String::from(SERVICES[usize::from(c.next_u8()) % SERVICES.len()]),
                samples_delta: u64::from(c.next_u8() % 32),
                mismatches_delta: u64::from(c.next_u8() % 4),
                primary_p99_us: u64::from(c.next_u16() % 2_000),
                shadow_p99_us: u64::from(c.next_u16() % 2_000),
            },
            9 => InspectorAction::PromoteViaHotswap {
                service: String::from(SERVICES[usize::from(c.next_u8()) % SERVICES.len()]),
            },
            _ => InspectorAction::PruneShadow {
                service: String::from(SERVICES[usize::from(c.next_u8()) % SERVICES.len()]),
            },
        };

        let _ = state.dispatch(action);

        // Structural, security, and UI accounting invariants.
        assert!(state.event_log.len() <= MAX_EVENT_LOG_ENTRIES);
        for srv in &state.time_travel_servers {
            assert!(srv.checkpoints.len() <= MAX_CHECKPOINTS_PER_SERVER);
            assert!(srv.total_bytes_used <= srv.memory_cap_bytes);
            assert!(srv.memory_usage_bps() <= 10_000);
            let _ = srv.can_step_forward();
            let _ = srv.sla_badge();
        }
        for ch in &state.filter_channels {
            assert!(ch.filters.len() <= MAX_FILTERS_PER_CHANNEL);
            assert!(ch.total_latency_us() <= ch.latency_budget_us);
            let _ = ch.remaining_latency_budget_us();
            for f in &ch.filters {
                assert_eq!(
                    f.rights_mask & !ch.channel_rights_mask,
                    0,
                    "grafted filter must never exceed channel rights mask"
                );
            }
        }
        for sess in &state.shadow_sessions {
            assert!(sess.mismatch_count <= sess.samples_compared);
            assert!(sess.parity_bps() <= 10_000);
            let _ = sess.p99_speedup_bps();
        }
    }

    let _ = state.render_panel_lines();
    state
        .audit_canonical_terminology()
        .expect("Spindle Live Inspector canonical actions must pass terminology audit");

    // Exercise formatting helpers and raw terminology auditor.
    let _ = format_bps_pct(u64::from(c.next_u16()));
    let _ = format_speedup_bps(i64::from(c.next_u16() as i16));
    let raw_line = String::from_utf8_lossy(c.remaining()).into_owned();
    let _ = audit_lines_canonical_terminology(&[raw_line]);
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 5 {
        0 => fuzz_per_app_virtual_view(&mut cursor),
        1 => fuzz_shadow_ab_driver(&mut cursor),
        2 => fuzz_capability_membrane(&mut cursor),
        3 => fuzz_live_inspector_ui(&mut cursor),
        _ => {
            fuzz_per_app_virtual_view(&mut cursor);
            fuzz_shadow_ab_driver(&mut cursor);
            fuzz_capability_membrane(&mut cursor);
            fuzz_live_inspector_ui(&mut cursor);
        }
    }
});
