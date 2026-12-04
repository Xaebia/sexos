// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::string::String;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 41 L10: Wave 40 Server Hotswap State Binary Codec Fuzzing (7 Servers)
//   - sexdisplay : servers/sexdisplay/src/hotswap_state.rs
//   - sexnet     : servers/sexnet/src/hotswap_state.rs
//   - sexfiles   : servers/sexfiles/src/hotswap_state.rs
//   - sexbell    : servers/sexbell/src/hotswap_state.rs
//   - silk-shell : servers/silk-shell/src/hotswap_state.rs (via desktop_hub)
//   - collar     : servers/collar/src/hotswap_state.rs
//   - sexdrive   : servers/sexdrive/src/hotswap_state.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexdisplay/src/hotswap_state.rs"]
mod sexdisplay_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexnet/src/hotswap_state.rs"]
mod sexnet_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexfiles/src/hotswap_state.rs"]
mod sexfiles_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexbell/src/hotswap_state.rs"]
mod sexbell_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/collar/src/hotswap_state.rs"]
mod collar_hotswap;

#[allow(dead_code, unused_imports)]
#[path = "../../servers/sexdrive/src/hotswap_state.rs"]
mod sexdrive_hotswap;

// Silk Shell DesktopHub sibling modules (desktop_hub exports `pub mod hotswap_state`).
#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/notifications.rs"]
mod notifications;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/switcher.rs"]
mod switcher;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/spaces_mgr.rs"]
mod spaces_mgr;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/overview.rs"]
mod overview;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/clipboard_history.rs"]
mod clipboard_history;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/scratchpad.rs"]
mod scratchpad;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/lock_screen.rs"]
mod lock_screen;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/session_restore.rs"]
mod session_restore;

#[allow(dead_code)]
#[path = "../../servers/silk-shell/src/desktop_hub.rs"]
mod desktop_hub;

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

    fn next_bytes(&mut self, max_len: usize) -> &'a [u8] {
        let avail = self.data.len().saturating_sub(self.pos);
        let len = (self.next_u8() as usize).min(max_len).min(avail);
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        slice
    }

    fn next_ascii(&mut self, max_len: usize, fallback: &str) -> String {
        let raw = self.next_bytes(max_len);
        if raw.is_empty() {
            return String::from(fallback);
        }
        let mut s = String::with_capacity(raw.len());
        for &b in raw {
            s.push((b'a' + (b % 26)) as char);
        }
        s
    }
}

fn apply_mutations(buf: &mut [u8], mutations: &[u8]) {
    if buf.is_empty() {
        return;
    }
    for (i, &m) in mutations.iter().enumerate() {
        let idx = (usize::from(m) + i * 19) % buf.len();
        buf[idx] ^= m | 1;
    }
}

/// Cross-server raw confusion: feed raw fuzz bytes into all 7 server binary decoders.
fn fuzz_cross_server_raw(raw: &[u8]) {
    let _ = sexdisplay_hotswap::hydrate_display_state(raw);
    let _ = sexnet_hotswap::NetHotswapCapsule::decode(raw);
    let _ = sexfiles_hotswap::FilesHotswapCapsule::decode(raw);
    let _ = sexbell_hotswap::BellHotswapCapsule::from_bytes(raw);
    let _ = collar_hotswap::CollarHotswapCapsule::from_bytes(raw);
    let _ = sexdrive_hotswap::hydrate_drive_state(raw);
    let _ = desktop_hub::hotswap_state::ShellHotswapCapsule::from_bytes(raw);
}

/// Mode 0: `sexdisplay` hotswap state binary codec & invariants.
fn fuzz_sexdisplay_hotswap(c: &mut ByteCursor<'_>) {
    use sexdisplay_hotswap::{
        export_display_state, hydrate_display_state, hydrate_display_state_after, ieee_crc32,
        sha256, CursorPlaneState, DisplayHotswapCapsule, Hdr10Mode, PreservedAccentCache,
        PreservedDisplayOutput, PreservedSurface, PreservedSurfaceFormat, VrrTargetHz,
    };

    let width = (u32::from(c.next_u8() % 8) + 1) * 256;
    let height = (u32::from(c.next_u8() % 8) + 1) * 128;
    let stride = width * 4;
    let fb_size = u64::from(stride) * u64::from(height);
    let output_id = u32::from(c.next_u8()) + 1;

    let vrr = match c.next_u8() % 3 {
        0 => VrrTargetHz::Hz60,
        1 => VrrTargetHz::Hz120,
        _ => VrrTargetHz::Hz240,
    };
    let hdr_mode = if c.next_bool() {
        Hdr10Mode::Sdr
    } else {
        Hdr10Mode::Hdr10PqBt2020
    };
    let fmt = match c.next_u8() % 4 {
        0 => PreservedSurfaceFormat::Bgra8UnormSrgb,
        1 => PreservedSurfaceFormat::Rgba16Float,
        2 => PreservedSurfaceFormat::Nv12,
        _ => PreservedSurfaceFormat::P010Hdr10,
    };
    let surf_hdr10 = fmt.supports_hdr10() && c.next_bool();
    let surf_stride = (width * fmt.bytes_per_pixel_plane0()).div_ceil(256) * 256;

    let cap = DisplayHotswapCapsule {
        generation: u64::from(c.next_u16()).max(1),
        swap_timestamp_ns: c.next_u64(),
        max_swap_budget_us: u32::from(c.next_u16()).max(500),
        outputs: alloc::vec![PreservedDisplayOutput {
            output_id,
            width,
            height,
            x_origin: i32::from(c.next_u16() as i16),
            y_origin: i32::from(c.next_u16() as i16),
            vrr_target_hz: vrr,
            vrr_active: c.next_bool(),
            hdr10_mode: hdr_mode,
            hdr10_max_cll_nits: 1000,
            hdr10_max_fall_nits: 400,
            primary_fb_phys_addr: 0x1000_0000,
            primary_fb_stride_bytes: stride,
            primary_fb_size_bytes: fb_size,
            scanout_vblank_seq: c.next_u64(),
            active: true,
        }],
        surfaces: alloc::vec![PreservedSurface {
            surface_id: u64::from(c.next_u16()).max(1),
            client_pd: u32::from(c.next_u8()).max(1),
            output_id,
            x: 0,
            y: 0,
            width,
            height,
            z_order: i32::from(c.next_u8() as i8),
            format: fmt,
            stride_bytes: surf_stride,
            buffer_handles: [101, 102, 103],
            front_buffer_index: c.next_u8() % 3,
            monotonic_fence: c.next_u64(),
            hdr10_enabled: surf_hdr10,
            visible: c.next_bool(),
        }],
        cursor: CursorPlaneState {
            x: i32::from(c.next_u16() as i16),
            y: i32::from(c.next_u16() as i16),
            hotspot_x: 4,
            hotspot_y: 4,
            width: 32,
            height: 32,
            cursor_fb_phys_addr: 0x2000_0000,
            visible: c.next_bool(),
        },
        accent_cache: PreservedAccentCache {
            wallpaper_hash: c.next_u64(),
            surface_argb: 0xFF1E_1E2E,
            surface_elevated_argb: 0xFF28_283C,
            ink_primary_argb: 0xFFF5_F5FA,
            accent_argb: 0xFFE8_79F9,
            on_accent_argb: 0xFF10_1018,
            accent_on_surface_argb: 0xFFF0_ABFC,
            glass_tint_argb: 0xCC20_2032,
            ink_contrast_x100: 1200,
            on_accent_contrast_x100: 750,
            accent_on_surface_contrast_x100: 620,
            dark_mode: c.next_bool(),
        },
    };

    let wire = export_display_state(&cap).expect("valid DisplayHotswapCapsule must export");
    let decoded = hydrate_display_state(&wire).expect("valid DisplayHotswapCapsule must hydrate");
    assert_eq!(cap, decoded);
    let _ = hydrate_display_state_after(&wire, cap.generation.saturating_sub(1));

    // Tamper without recomputing trailer -> must fail.
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(hydrate_display_state(&tampered).is_err());
    }

    // Deep mutation with recomputed CRC-32 + SHA-256 trailer (36 bytes).
    if wire.len() > 44 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 36;
        apply_mutations(&mut deep[8..body_len], mutations);
        let crc = ieee_crc32(&deep[..body_len]);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..body_len + 4].copy_from_slice(&crc.to_le_bytes());
        deep[body_len + 4..].copy_from_slice(&digest);
        let _ = hydrate_display_state(&deep);
    }

    // Truncation rejection.
    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(hydrate_display_state(&wire[..trunc]).is_err());
}

/// Mode 1: `sexnet` hotswap state binary codec & WireGuard/SSRF invariants.
fn fuzz_sexnet_hotswap(c: &mut ByteCursor<'_>) {
    use sexnet_hotswap::{
        export_net_state, hydrate_net_state, sha256, DnsUpstreamProto, LiveNetState, NetEndpoint,
        NetHotswapCapsule, NetIpAddr, PreservedDnsEntry, PreservedSsrfPolicy, PreservedTcpSocket,
        PreservedWgPeer, SocketAlpn, SsrfAllowRule, TcpConnState, WgKeyMaterial, WgNonceFloor,
    };

    let mut tx_key_bytes = [0x42u8; 32];
    tx_key_bytes[0] = c.next_u8().max(1);
    let mut rx_key_bytes = [0x77u8; 32];
    rx_key_bytes[0] = c.next_u8().max(1);

    let wg_peer = PreservedWgPeer {
        peer_id: u32::from(c.next_u8()) + 1,
        session_key_epoch: u64::from(c.next_u16()) + 1,
        tx_key: WgKeyMaterial::from_bytes(tx_key_bytes),
        rx_key: WgKeyMaterial::from_bytes(rx_key_bytes),
        tx_nonce: u64::from(c.next_u32()) + 10,
        rx_nonce_max: u64::from(c.next_u32()) + 10,
        replay_bitmap: c.next_u64() | 1,
        endpoint: Some(NetEndpoint {
            ip: NetIpAddr::V4([93, 184, 216, 34]),
            port: 51820,
        }),
    };
    let floor = WgNonceFloor::from_peer(&wg_peer);

    let state = LiveNetState {
        tcp_sockets: alloc::vec![PreservedTcpSocket {
            socket_id: u64::from(c.next_u16()).max(1),
            owner_pd: u32::from(c.next_u8()).max(1),
            local: NetEndpoint {
                ip: NetIpAddr::V4([10, 0, 2, 15]),
                port: 44321,
            },
            remote: NetEndpoint {
                ip: NetIpAddr::V4([93, 184, 216, 34]),
                port: 443,
            },
            state: TcpConnState::Established,
            alpn: if c.next_bool() {
                SocketAlpn::H3
            } else {
                SocketAlpn::H2
            },
            snd_nxt: c.next_u32(),
            rcv_nxt: c.next_u32(),
            cwnd: 65_535,
            ssthresh: 65_535,
            rcv_wnd: 65_535,
            unread_bytes: c.next_bytes(32).to_vec(),
        }],
        wg_peers: alloc::vec![wg_peer],
        dns_entries: alloc::vec![PreservedDnsEntry {
            hostname: c.next_ascii(20, "sexos.org"),
            protocol: if c.next_bool() {
                DnsUpstreamProto::DoH
            } else {
                DnsUpstreamProto::DoQ
            },
            addresses: alloc::vec![NetIpAddr::V4([93, 184, 216, 34])],
            is_negative: false,
            expires_at_ms: 60_000,
        }],
        ssrf_policy: PreservedSsrfPolicy::fail_closed_with_rules(
            true,
            alloc::vec![SsrfAllowRule {
                network: NetIpAddr::V4([93, 184, 216, 0]),
                prefix_len: 24,
                allowed_ports: alloc::vec![443],
            }],
        ),
    };

    let (cap, wire) = export_net_state(&state, 1, 1_000).expect("valid LiveNetState must export");
    let decoded = NetHotswapCapsule::decode(&wire).expect("valid NetHotswapCapsule must decode");
    assert_eq!(cap, decoded);
    assert!(decoded.verify_integrity());

    let hydrated = hydrate_net_state(&wire, 2_000, &[floor]).expect("valid net state must hydrate");
    assert!(hydrated.state.ssrf_policy.fail_closed);

    // Nonce floor regression refusal check.
    let regressed_floor = WgNonceFloor {
        min_tx_nonce: floor.min_tx_nonce.saturating_add(1),
        ..floor
    };
    assert!(
        hydrate_net_state(&wire, 2_000, &[regressed_floor]).is_err(),
        "WireGuard TX nonce regression must be refused"
    );

    // Tamper without recomputing SHA-256 -> must fail.
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(NetHotswapCapsule::decode(&tampered).is_err());
    }

    // Deep mutation with recomputed trailing SHA-256.
    if wire.len() > 40 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[8..body_len], mutations);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = hydrate_net_state(&deep, 2_000, &[floor]);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(NetHotswapCapsule::decode(&wire[..trunc]).is_err());
}

/// Mode 2: `sexfiles` hotswap state binary codec & WAL/FDE invariants.
fn fuzz_sexfiles_hotswap(c: &mut ByteCursor<'_>) {
    use sexfiles_hotswap::{
        export_files_state, hydrate_files_state_from_bytes, sha256, FdFlags, FilesHotswapCapsule,
        FilesLiveState, PreservedByteLock, PreservedFdeSlot, PreservedJournalTxn, PreservedOpenFd,
        PreservedOriginQuota,
    };

    let txn_data = c.next_bytes(32).to_vec();
    let mut handle_token = [0xABu8; 32];
    handle_token[0] = c.next_u8();

    let state = FilesLiveState {
        capsule_generation: u64::from(c.next_u16()).max(1),
        last_replayed_txn_id: 5,
        open_fds: alloc::vec![PreservedOpenFd {
            fd: u32::from(c.next_u8()) + 3,
            owner_pd: u64::from(c.next_u8()) + 1,
            inode_id: u64::from(c.next_u16()) + 1,
            offset: u64::from(c.next_u32()),
            flags: FdFlags::READ_WRITE,
            generation: 1,
        }],
        byte_locks: alloc::vec![PreservedByteLock {
            inode_id: 42,
            owner_pd: 1,
            start: u64::from(c.next_u16()),
            len: u64::from(c.next_u16()).max(1),
            exclusive: c.next_bool(),
        }],
        journal_txns: alloc::vec![PreservedJournalTxn::new(6, 1024, txn_data)],
        fde_slots: alloc::vec![PreservedFdeSlot {
            volume_id: 1,
            slot_index: 0,
            key_epoch: 2,
            cipher_suite: 1,
            handle_token,
            active: true,
        }],
        origin_quotas: alloc::vec![PreservedOriginQuota {
            origin: c.next_ascii(20, "https://sexos.org"),
            used_bytes: u64::from(c.next_u16()),
            quota_bytes: 1_048_576,
            key_epoch: 1,
            persistent: c.next_bool(),
        }],
        replayed_blocks: alloc::collections::BTreeMap::new(),
        replayed_txn_count: 0,
        skipped_txn_count: 0,
    };

    let cap = export_files_state(&state).expect("valid FilesLiveState must export");
    let wire = cap.encode();
    let decoded = FilesHotswapCapsule::decode(&wire).expect("valid FilesHotswapCapsule must decode");
    assert_eq!(cap, decoded);
    assert!(decoded.verify_integrity());

    let hydrated = hydrate_files_state_from_bytes(&wire).expect("valid files capsule must hydrate");
    assert_eq!(hydrated.replayed_txn_count, 1);

    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(FilesHotswapCapsule::decode(&tampered).is_err());
    }

    if wire.len() > 40 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[8..body_len], mutations);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = hydrate_files_state_from_bytes(&deep);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(FilesHotswapCapsule::decode(&wire[..trunc]).is_err());
}

/// Mode 3: `sexbell` hotswap state binary codec, crossfade splice, & fail-closed shutter.
fn fuzz_sexbell_hotswap(c: &mut ByteCursor<'_>) {
    use sexbell_hotswap::{
        export_bell_state, hydrate_bell_state_from_bytes, sha256, BellHotswapCapsule,
        BellRuntimeState, HydrationOutcome, PreservedAudioStream, PreservedShutterState,
    };

    let sample = c.next_u16() as i16;
    let stream_id = u32::from(c.next_u8()) + 1;
    let state = BellRuntimeState {
        streams: alloc::vec![PreservedAudioStream::new(
            stream_id,
            u32::from(c.next_u8()) + 1,
            c.next_u16(),
            c.next_bool(),
            48_000,
            [sample; 32],
        )],
        shutter: PreservedShutterState::new(c.next_bool(), c.next_bool()),
        master_volume_q15: c.next_u16().min(32_768),
        active_output_device_id: u32::from(c.next_u8()),
        generation: u64::from(c.next_u16()).max(1),
    };

    let cap = export_bell_state(&state);
    let wire = cap.to_bytes();
    let decoded = BellHotswapCapsule::from_bytes(&wire).expect("valid BellHotswapCapsule must decode");
    assert_eq!(cap, decoded);
    assert!(decoded.verify_integrity().is_ok());

    let mut hydrated = hydrate_bell_state_from_bytes(Some(&wire));
    assert_eq!(hydrated.outcome, HydrationOutcome::RestoredFromCapsule);
    let mut new_buf = [1000i16; 64];
    let _ = hydrated.apply_stream_crossfade(stream_id, &mut new_buf);

    // Tampered capsule MUST fail-closed with shutter engaged & hardware locked!
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        let fail_closed = hydrate_bell_state_from_bytes(Some(&tampered));
        assert!(fail_closed.state.shutter.shutter_engaged);
        assert!(fail_closed.state.shutter.hardware_locked);
        let mut mic_buf = [0x4321i16; 32];
        assert!(fail_closed.state.shutter.enforce_capture_silence(&mut mic_buf));
        assert_eq!(mic_buf, [0i16; 32]);
    }

    if wire.len() > 40 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[8..body_len], mutations);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = hydrate_bell_state_from_bytes(Some(&deep));
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(BellHotswapCapsule::from_bytes(&wire[..trunc]).is_err());
}

/// Mode 4: `collar` hotswap state binary codec, taint monotonicity, & zero cap inflation.
fn fuzz_collar_hotswap(c: &mut ByteCursor<'_>) {
    use collar_hotswap::{
        export_collar_state, hydrate_collar_bytes, sha256, verify_zero_capability_inflation,
        CollarHotswapCapsule, CollarLiveState, TaintMarkState,
    };

    let now_ms = 10_000u64;
    let mut live = CollarLiveState::new();
    live.generation = u64::from(c.next_u16()).max(1);
    live.grant_cap(u32::from(c.next_u8()) + 1, u64::from(c.next_u32()) | 1, now_ms + 50_000);
    live.grant_cap(99, 0xFF, now_ms + 50_000);
    if c.next_bool() {
        live.revoke_pd(99);
    }
    let taint = match c.next_u8() % 3 {
        0 => TaintMarkState::Clean,
        1 => TaintMarkState::LocalWorkspace,
        _ => TaintMarkState::Tainted,
    };
    live.escalate_taint(1, 7, taint, now_ms);
    live.append_audit_event(now_ms, 7, 1, 1, c.next_bytes(16));

    let cap = export_collar_state(&live, now_ms);
    let wire = cap.to_bytes();
    let decoded = CollarHotswapCapsule::from_bytes(&wire).expect("valid CollarHotswapCapsule must decode");
    assert_eq!(cap, decoded);
    assert!(decoded.verify_integrity().is_ok());

    let report = hydrate_collar_bytes(&wire, now_ms + 100, &live.taint_marks);
    assert!(!report.state.fail_closed);
    assert!(
        verify_zero_capability_inflation(&live.grants, now_ms, &report.state, now_ms + 100).is_ok()
    );

    // Tampered capsule MUST fail-closed!
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        let fc = hydrate_collar_bytes(&tampered, now_ms + 100, &live.taint_marks);
        assert!(fc.state.fail_closed, "tampered Collar capsule must hydrate fail-closed");
    }

    if wire.len() > 40 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[8..body_len], mutations);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = hydrate_collar_bytes(&deep, now_ms + 100, &live.taint_marks);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(CollarHotswapCapsule::from_bytes(&wire[..trunc]).is_err());
}

/// Mode 5: `sexdrive` NVMe hotswap state binary codec & zero-in-flight-DMA invariant.
fn fuzz_sexdrive_hotswap(c: &mut ByteCursor<'_>) {
    use sexdrive_hotswap::{
        export_drive_state, hydrate_drive_state, sha256, DriveHotswapCapsule, NamespaceGeometry,
        PreservedNvmeQueuePair, PreservedSmartCounters, PreservedTrimRange,
    };

    let lba_size = match c.next_u8() % 3 {
        0 => 512,
        1 => 4096,
        _ => 8192,
    };
    let qdepth = u32::from(c.next_u8() % 64) + 2;
    let total_lbas = 1_000_000u64;
    let trim_start = u64::from(c.next_u16());
    let trim_count = u32::from(c.next_u8()).max(1);

    let cap = DriveHotswapCapsule {
        generation: u64::from(c.next_u16()).max(1),
        timestamp_ns: c.next_u64(),
        controller_id: c.next_u16(),
        in_flight_io_count: 0,
        namespace: NamespaceGeometry {
            nsid: 1,
            lba_size_bytes: lba_size,
            total_lbas,
            max_transfer_blocks: 256,
            write_cache_enabled: c.next_bool(),
        },
        queue_pairs: alloc::vec![
            PreservedNvmeQueuePair {
                qid: 0,
                queue_depth: qdepth,
                sq_tail: u32::from(c.next_u8()) % qdepth,
                sq_head: u32::from(c.next_u8()) % qdepth,
                cq_head: u32::from(c.next_u8()) % qdepth,
                phase_bit: c.next_bool(),
                sq_base_phys: 0x3000_0000,
                cq_base_phys: 0x3001_0000,
                irq_vector: 32,
            },
            PreservedNvmeQueuePair {
                qid: 1,
                queue_depth: qdepth,
                sq_tail: 0,
                sq_head: 0,
                cq_head: 0,
                phase_bit: true,
                sq_base_phys: 0x3002_0000,
                cq_base_phys: 0x3003_0000,
                irq_vector: 33,
            },
        ],
        pending_trims: alloc::vec![PreservedTrimRange {
            start_lba: trim_start,
            block_count: trim_count,
            dataset_attributes: c.next_u32(),
        }],
        smart: PreservedSmartCounters {
            temperature_kelvin: 310,
            available_spare_pct: 100,
            available_spare_threshold_pct: 10,
            percentage_used: c.next_u8() % 100,
            critical_warning_flags: 0,
            data_units_read: c.next_u64(),
            data_units_written: c.next_u64(),
            host_read_commands: c.next_u64(),
            host_write_commands: c.next_u64(),
            media_errors: 0,
            error_log_entries: 0,
            power_cycles: 5,
            power_on_hours: 120,
            unsafe_shutdowns: 0,
        },
    };

    let wire = export_drive_state(&cap).expect("valid DriveHotswapCapsule must export");
    let decoded = hydrate_drive_state(&wire).expect("valid DriveHotswapCapsule must hydrate");
    assert_eq!(cap, decoded);

    // Non-zero in-flight DMA MUST be refused on export!
    let mut bad_dma = cap;
    bad_dma.in_flight_io_count = 1;
    assert!(export_drive_state(&bad_dma).is_err());

    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(hydrate_drive_state(&tampered).is_err());
    }

    if wire.len() > 44 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[12..body_len], mutations);
        let digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let _ = hydrate_drive_state(&deep);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(hydrate_drive_state(&wire[..trunc]).is_err());
}

/// Mode 6: `silk-shell` hotswap state binary codec & Fail-Closed Lock Screen Invariant.
fn fuzz_silk_shell_hotswap(c: &mut ByteCursor<'_>) {
    use desktop_hub::hotswap_state::{
        export_shell_state, hydrate_shell_state_bytes, sha256, ShellHotswapCapsule,
    };
    use desktop_hub::DesktopHub;

    let now_ms = 50_000u64;
    let hub = DesktopHub::new(1920, 1080, now_ms);
    let cap = export_shell_state(&hub, now_ms);
    let wire = cap.to_bytes();

    let decoded = ShellHotswapCapsule::from_bytes(&wire).expect("valid ShellHotswapCapsule must decode");
    assert_eq!(cap, decoded);
    assert!(decoded.verify_integrity().is_ok());

    let mut target_hub = DesktopHub::new(1920, 1080, now_ms + 50);
    let report = hydrate_shell_state_bytes(&mut target_hub, &wire, now_ms + 50)
        .expect("valid shell capsule must hydrate");
    assert!(report.accent_wcag_aa_verified);

    // Tampered capsule MUST trigger Fail-Closed Lock Screen Invariant!
    let mutations = c.next_bytes(20);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        let mut locked_hub = DesktopHub::new(1920, 1080, now_ms + 50);
        assert!(hydrate_shell_state_bytes(&mut locked_hub, &tampered, now_ms + 50).is_err());
        assert!(
            locked_hub.lock.is_locked(),
            "tampered Silk Shell capsule MUST lock the session fail-closed"
        );
    }

    if wire.len() > 44 {
        let mut deep = wire.clone();
        let body_len = deep.len() - 32;
        apply_mutations(&mut deep[8..body_len], mutations);
        let digest = sha256(&deep[8..body_len]);
        deep[body_len..].copy_from_slice(&digest);
        let mut deep_hub = DesktopHub::new(1920, 1080, now_ms + 50);
        let _ = hydrate_shell_state_bytes(&mut deep_hub, &deep, now_ms + 50);
    }

    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(ShellHotswapCapsule::from_bytes(&wire[..trunc]).is_err());
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    // Always run cross-server raw confusion across all 7 decoders.
    fuzz_cross_server_raw(data);

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 8 {
        0 => fuzz_sexdisplay_hotswap(&mut cursor),
        1 => fuzz_sexnet_hotswap(&mut cursor),
        2 => fuzz_sexfiles_hotswap(&mut cursor),
        3 => fuzz_sexbell_hotswap(&mut cursor),
        4 => fuzz_collar_hotswap(&mut cursor),
        5 => fuzz_sexdrive_hotswap(&mut cursor),
        6 => fuzz_silk_shell_hotswap(&mut cursor),
        _ => {
            fuzz_sexdisplay_hotswap(&mut cursor);
            fuzz_sexnet_hotswap(&mut cursor);
            fuzz_sexfiles_hotswap(&mut cursor);
            fuzz_sexbell_hotswap(&mut cursor);
            fuzz_collar_hotswap(&mut cursor);
            fuzz_sexdrive_hotswap(&mut cursor);
            fuzz_silk_shell_hotswap(&mut cursor);
        }
    }
});
