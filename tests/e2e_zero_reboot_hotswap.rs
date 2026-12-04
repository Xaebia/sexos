// SPDX-License-Identifier: GPL-3.0-only
//! Wave 41 Lane 9 (W41-L9) — End-to-End Zero-Reboot Multi-Server Live Hotswap Proof Suite.
//!
//! Directly imports and exercises Wave 40's real `#![no_std]` + `alloc` Rust modules
//! via `#[path = "../..."]` under `#![forbid(unsafe_code)]`:
//! - `crates/sex-hotswap/src/sxsx_capsule.rs`
//! - `crates/sex-hotswap/src/quiesce_coordinator.rs`
//! - `servers/sexdrive/src/hotswap_state.rs`
//! - `servers/sexfiles/src/hotswap_state.rs`
//! - `servers/collar/src/hotswap_state.rs`
//! - `servers/sexnet/src/hotswap_state.rs`
//! - `servers/sexbell/src/hotswap_state.rs`
//! - `servers/sexdisplay/src/hotswap_state.rs`
//! - `servers/silk-shell/src/hotswap_state.rs`
//!
//! Compile & run standalone with zero warnings:
//! ```sh
//! rustc --edition=2021 --test -D warnings tests/e2e_zero_reboot_hotswap.rs -o /tmp/w41_l9_e2e && /tmp/w41_l9_e2e
//! ```

#![forbid(unsafe_code)]

extern crate alloc;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/sxsx_capsule.rs"]
mod sxsx_capsule;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/quiesce_coordinator.rs"]
mod quiesce_coordinator;

#[allow(dead_code)]
#[path = "../servers/sexdisplay/src/hotswap_state.rs"]
mod sexdisplay_hotswap;

#[allow(dead_code)]
#[path = "../servers/sexnet/src/hotswap_state.rs"]
mod sexnet_hotswap;

#[allow(dead_code)]
#[path = "../servers/sexfiles/src/hotswap_state.rs"]
mod sexfiles_hotswap;

#[allow(dead_code)]
#[path = "../servers/sexbell/src/hotswap_state.rs"]
mod sexbell_hotswap;

#[allow(dead_code)]
#[path = "../servers/collar/src/hotswap_state.rs"]
mod collar_hotswap;

#[allow(dead_code)]
#[path = "../servers/sexdrive/src/hotswap_state.rs"]
mod sexdrive_hotswap;

/// Safe host harness mounting the real `servers/silk-shell/src/hotswap_state.rs`
/// and its real safe Silk Shell submodules (omitting `clipboard_history.rs` so the
/// entire E2E proof binary compiles under crate-wide `#![forbid(unsafe_code)]`).
#[allow(dead_code, unused_imports)]
#[path = "../servers/silk-shell/src"]
mod silk_shell {
    use alloc::string::String;
    use alloc::vec::Vec;

    pub mod lock_screen;
    pub mod monitor_workspaces;
    pub mod oobe_wizard;
    pub mod session_restore;
    pub mod spaces_mgr;
    pub mod switcher;
    pub mod window_rules;
    pub mod x9_continuity;
    pub mod hotswap_state;

    pub mod shell_ui_actions {
        pub const WCAG_AA_MIN_CONTRAST_X100: u16 = 450;
        pub const DEFAULT_ACCENT_PRIMARY_RGB: u32 = 0x7A_A2_F7;
        pub const DEFAULT_ACCENT_SURFACE_RGB: u32 = 0x1E_1E_2E;
        pub const DEFAULT_ON_ACCENT_RGB: u32 = 0x11_11_1B;
        pub const DEFAULT_ACCENT_CONTRAST_X100: u16 = 780;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct AccentThemeTokens {
            pub primary_rgb: u32,
            pub surface_rgb: u32,
            pub on_accent_rgb: u32,
            pub contrast_x100: u16,
        }

        impl Default for AccentThemeTokens {
            fn default() -> Self {
                Self {
                    primary_rgb: DEFAULT_ACCENT_PRIMARY_RGB,
                    surface_rgb: DEFAULT_ACCENT_SURFACE_RGB,
                    on_accent_rgb: DEFAULT_ON_ACCENT_RGB,
                    contrast_x100: DEFAULT_ACCENT_CONTRAST_X100,
                }
            }
        }

        impl AccentThemeTokens {
            pub const fn is_wcag_aa_compliant(&self) -> bool {
                self.contrast_x100 >= WCAG_AA_MIN_CONTRAST_X100
            }
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ShellUiCommand {
            ApplyWcagAccent {
                primary_rgb: u32,
                surface_rgb: u32,
                on_accent_rgb: u32,
                contrast_x100: u16,
            },
            DismissOverlay,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ShellUiOutcome {
            AccentApplied(AccentThemeTokens),
            OverlayDismissed,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ShellUiError {
            SessionLocked,
            InsufficientContrast {
                contrast_x100: u16,
                min_required_x100: u16,
            },
        }
    }

    pub use lock_screen::{LockPhase, LockScreenState, NotificationPrivacy};
    pub use monitor_workspaces::MonitorWorkspaceManager;
    pub use oobe_wizard::{CollarTrustProfile, OobeStep, OobeWizard, WallpaperAccent};
    pub use shell_ui_actions::{
        AccentThemeTokens, ShellUiCommand, ShellUiError, ShellUiOutcome, WCAG_AA_MIN_CONTRAST_X100,
    };
    pub use spaces_mgr::SpacesManager;
    pub use switcher::{SwitcherWindow, WindowSwitcher};
    pub use window_rules::{MatchPattern, MatchSpec, PlacementMode, RuleAction, RuleEngine, WindowActions, WindowRule};
    pub use x9_continuity::{ScreenEdge, X9ContinuityBridge, X9DeviceClass, X9Peer};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DesktopChord {
        SuperL,
        SuperV,
        SuperSpace(usize),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum HubAction {
        Locked,
        LockedOut,
        SpaceSwitched { index: usize },
        NoOp,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DesktopWindow {
        pub id: u64,
        pub app_id: u32,
        pub app_name: String,
        pub title: String,
        pub space: u8,
        pub width: u32,
        pub height: u32,
        pub floating_rect: Option<session_restore::Rect>,
        pub minimized: bool,
    }

    impl DesktopWindow {
        pub fn tiled(
            id: u64,
            app_id: u32,
            app_name: &str,
            title: &str,
            space: u8,
            width: u32,
            height: u32,
        ) -> Self {
            Self {
                id,
                app_id,
                app_name: String::from(app_name),
                title: String::from(title),
                space,
                width,
                height,
                floating_rect: None,
                minimized: false,
            }
        }

        pub fn floating(
            id: u64,
            app_id: u32,
            app_name: &str,
            title: &str,
            space: u8,
            rect: session_restore::Rect,
        ) -> Self {
            Self {
                id,
                app_id,
                app_name: String::from(app_name),
                title: String::from(title),
                space,
                width: rect.w,
                height: rect.h,
                floating_rect: Some(rect),
                minimized: false,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ContinuitySummary {
        pub trusted_peers: usize,
    }

    pub struct DesktopHub {
        screen: session_restore::Rect,
        windows: Vec<DesktopWindow>,
        accent: AccentThemeTokens,
        pub spaces: SpacesManager,
        pub monitor_workspaces: MonitorWorkspaceManager,
        pub switcher: WindowSwitcher,
        pub window_rules: RuleEngine,
        pub lock: LockScreenState,
        pub oobe: OobeWizard,
        pub continuity: X9ContinuityBridge,
    }

    impl DesktopHub {
        pub fn new(width: u32, height: u32, now_ms: u64) -> Self {
            let mut lock = LockScreenState::new(now_ms);
            lock.on_activity(now_ms);
            Self {
                screen: session_restore::Rect::new(0, 0, width, height),
                windows: Vec::new(),
                accent: AccentThemeTokens::default(),
                spaces: SpacesManager::new(),
                monitor_workspaces: MonitorWorkspaceManager::new(),
                switcher: WindowSwitcher::new(),
                window_rules: RuleEngine::new(),
                lock,
                oobe: OobeWizard::new(),
                continuity: X9ContinuityBridge::new(),
            }
        }

        pub fn screen_rect(&self) -> session_restore::Rect {
            self.screen
        }

        pub fn set_screen_size(&mut self, width: u32, height: u32) {
            self.screen = session_restore::Rect::new(0, 0, width, height);
        }

        pub fn windows(&self) -> &[DesktopWindow] {
            &self.windows
        }

        pub fn is_locked(&self) -> bool {
            self.lock.is_locked()
        }

        pub fn dismiss_transient_overlays(&mut self) {}

        pub fn accent_theme_tokens(&self) -> AccentThemeTokens {
            self.accent
        }

        pub fn continuity_summary(&self) -> ContinuitySummary {
            ContinuitySummary {
                trusted_peers: self.continuity.peers().iter().filter(|p| p.trusted).count(),
            }
        }

        pub fn register_window(&mut self, win: DesktopWindow, focus: bool) {
            let sw = SwitcherWindow {
                id: win.id,
                app_id: win.app_id,
                space: win.space,
                minimized: win.minimized,
            };
            self.windows.retain(|w| w.id != win.id);
            self.windows.push(win);
            let _ = self.switcher.register_window(sw, focus);
            self.sync_space_window_counts();
        }

        pub fn close_window(&mut self, id: u64) {
            self.windows.retain(|w| w.id != id);
            let _ = self.switcher.remove_window(id);
            self.sync_space_window_counts();
        }

        pub fn focus_window(&mut self, id: u64) -> bool {
            if self.windows.iter().any(|w| w.id == id) {
                self.switcher.on_focus(id)
            } else {
                false
            }
        }

        pub fn sync_space_window_counts(&mut self) {
            let count = self.spaces.len();
            for idx in 0..count {
                let n = self.windows.iter().filter(|w| w.space as usize == idx).count() as u16;
                let _ = self.spaces.set_window_count(idx, n);
            }
        }

        pub fn dispatch_desktop_chord(&mut self, chord: DesktopChord, now_ms: u64) -> HubAction {
            if self.is_locked() {
                return HubAction::LockedOut;
            }
            match chord {
                DesktopChord::SuperL => {
                    self.lock.lock_now(now_ms);
                    HubAction::Locked
                }
                DesktopChord::SuperSpace(idx) => {
                    if self.spaces.switch_to(idx).is_ok() {
                        HubAction::SpaceSwitched { index: idx }
                    } else {
                        HubAction::NoOp
                    }
                }
                DesktopChord::SuperV => HubAction::NoOp,
            }
        }

        pub fn dispatch_ui_command(
            &mut self,
            cmd: ShellUiCommand,
            _now_ms: u64,
        ) -> Result<ShellUiOutcome, ShellUiError> {
            if self.is_locked() {
                return Err(ShellUiError::SessionLocked);
            }
            match cmd {
                ShellUiCommand::ApplyWcagAccent {
                    primary_rgb,
                    surface_rgb,
                    on_accent_rgb,
                    contrast_x100,
                } => {
                    if contrast_x100 < WCAG_AA_MIN_CONTRAST_X100 {
                        return Err(ShellUiError::InsufficientContrast {
                            contrast_x100,
                            min_required_x100: WCAG_AA_MIN_CONTRAST_X100,
                        });
                    }
                    self.accent = AccentThemeTokens {
                        primary_rgb: primary_rgb & 0x00FF_FFFF,
                        surface_rgb: surface_rgb & 0x00FF_FFFF,
                        on_accent_rgb: on_accent_rgb & 0x00FF_FFFF,
                        contrast_x100,
                    };
                    Ok(ShellUiOutcome::AccentApplied(self.accent))
                }
                _ => Ok(ShellUiOutcome::OverlayDismissed),
            }
        }

        pub fn apply_window_rules(&self, win: &mut DesktopWindow) -> WindowActions {
            let actions = self.window_rules.evaluate(&win.app_name, &win.title);
            if let Some(ws) = actions.pin_workspace {
                win.space = ws;
            }
            let (w, h) = actions.preferred_size.map(|(pw, ph)| (u32::from(pw), u32::from(ph))).unwrap_or((win.width, win.height));
            if actions.is_floating() {
                let x = if actions.center_on_monitor {
                    self.screen.x + ((self.screen.w.saturating_sub(w)) / 2) as i32
                } else {
                    self.screen.x
                };
                let y = if actions.center_on_monitor {
                    self.screen.y + ((self.screen.h.saturating_sub(h)) / 2) as i32
                } else {
                    self.screen.y
                };
                win.floating_rect = Some(session_restore::Rect::new(x, y, w, h));
                win.width = w;
                win.height = h;
            }
            actions
        }
    }
}

// Re-export for `servers/silk-shell/src/hotswap_state.rs`'s embedded `#[cfg(test)]` suite.
#[allow(unused_imports)]
pub use silk_shell::{DesktopChord, HubAction};

#[cfg(test)]
mod e2e_zero_reboot_hotswap_proofs {
    use alloc::collections::BTreeMap;
    use alloc::string::{String, ToString};
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::collar_hotswap::{
        export_collar_state, hydrate_collar_bytes, hydrate_collar_state,
        hydrate_collar_state_with_prior, verify_zero_capability_inflation, CollarHotswapCapsule,
        CollarLiveState, HotswapError as CollarError, PreservedAuditTip, PreservedCapGrant,
        PreservedTaintMark, TaintMarkState, BASELINE_CAP_BITS,
    };
    use crate::quiesce_coordinator::{
        CanaryFailureReason, CanaryHealthProbe, CanarySample, HotswapBackend, HotswapCoordinator,
        HotswapFailure, HotswapStepError, HotswapTransaction, HydrateResult, QuiesceResult,
        RollbackEntry, ServerNode, ServerSwapTarget, SxsxCapsule as CoordSxsxCapsule,
        TransactionOutcome, DEFAULT_QUIESCE_BUDGET_US, DEFAULT_REQUIRED_INVARIANTS,
        INVARIANT_IPC_RESPONSIVE,
    };
    use crate::sexbell_hotswap::{
        apply_hotswap_crossfade_q15, export_bell_state, hydrate_bell_state,
        hydrate_bell_state_from_bytes, BellHotswapCapsule, BellRuntimeState,
        HotswapError as BellError, HydrationOutcome as BellHydrationOutcome, PreservedAudioStream,
        PreservedShutterState, CROSSFADE_TAIL_SAMPLES, DEFAULT_SAMPLE_RATE_HZ, Q15_ONE,
    };
    use crate::sexdisplay_hotswap::{
        export_display_state, hydrate_display_state, CursorPlaneState, DisplayHotswapCapsule,
        Hdr10Mode, HotswapError as DisplayError, PreservedAccentCache, PreservedDisplayOutput,
        PreservedSurface, PreservedSurfaceFormat, VrrTargetHz, DEFAULT_MAX_SWAP_BUDGET_US,
    };
    use crate::sexdrive_hotswap::{
        export_drive_state, hydrate_drive_state, DriveHotswapCapsule, DriveHotswapError,
        NamespaceGeometry, PreservedNvmeQueuePair, PreservedSmartCounters, PreservedTrimRange,
    };
    use crate::sexfiles_hotswap::{
        export_files_state, hydrate_files_state, hydrate_files_state_from_bytes, FdFlags,
        FilesLiveState, HotswapStateError as FilesError, PreservedByteLock, PreservedFdeSlot,
        PreservedJournalTxn, PreservedOpenFd, PreservedOriginQuota, CIPHER_SUITE_CHACHA20_POLY1305,
    };
    use crate::sexnet_hotswap::{
        export_net_state, hydrate_net_state, DnsUpstreamProto, HotswapError as NetError,
        LiveNetState, NetEndpoint, NetIpAddr, NonceDirection, PreservedDnsEntry,
        PreservedSsrfPolicy, PreservedTcpSocket, PreservedWgPeer, SocketAlpn, SsrfAllowRule,
        TcpConnState, WgKeyMaterial, WgNonceFloor,
    };
    use crate::silk_shell::hotswap_state::{
        export_shell_state, hydrate_shell_state, hydrate_shell_state_bytes, HotswapCapsuleError,
    };
    use crate::silk_shell::{
        CollarTrustProfile, DesktopChord, DesktopHub, DesktopWindow, NotificationPrivacy, OobeStep,
        ScreenEdge, ShellUiCommand, WallpaperAccent, X9DeviceClass, X9Peer,
    };
    use crate::sxsx_capsule::{
        decode_capsule, encode_capsule, hash_capability_set, sha256 as sxsx_sha256, CapsuleError,
        GateError, GatePhase, IpcIngressDecision, QuiesceGate, ServerGeneration, SwapTarget,
        SxsxCapsule as WireSxsxCapsule,
    };

    const SEVEN_SERVER_ORDER: [&str; 7] = [
        "sexdrive",
        "sexfiles",
        "collar",
        "sexnet",
        "sexbell",
        "sexdisplay",
        "silk-shell",
    ];

    fn digest_seed(seed: u8) -> [u8; 32] {
        sxsx_sha256(&[seed; 32])
    }

    // ------------------------------------------------------------------------
    // Rich Real State Fixtures for all 7 SexOS System Servers
    // ------------------------------------------------------------------------

    fn make_sexdrive_state(generation: u64) -> DriveHotswapCapsule {
        DriveHotswapCapsule {
            generation,
            timestamp_ns: 9_000_000,
            controller_id: 1,
            in_flight_io_count: 0,
            namespace: NamespaceGeometry {
                nsid: 1,
                lba_size_bytes: 4096,
                total_lbas: 134_217_728,
                max_transfer_blocks: 256,
                write_cache_enabled: true,
            },
            queue_pairs: vec![
                PreservedNvmeQueuePair {
                    qid: 0,
                    queue_depth: 64,
                    sq_tail: 12,
                    sq_head: 12,
                    cq_head: 12,
                    phase_bit: true,
                    sq_base_phys: 0x0010_0000,
                    cq_base_phys: 0x0011_0000,
                    irq_vector: 48,
                },
                PreservedNvmeQueuePair {
                    qid: 1,
                    queue_depth: 1024,
                    sq_tail: 511,
                    sq_head: 511,
                    cq_head: 511,
                    phase_bit: false,
                    sq_base_phys: 0x0020_0000,
                    cq_base_phys: 0x0021_0000,
                    irq_vector: 49,
                },
            ],
            pending_trims: vec![PreservedTrimRange {
                start_lba: 4096,
                block_count: 128,
                dataset_attributes: 0x01,
            }],
            smart: PreservedSmartCounters {
                temperature_kelvin: 311,
                available_spare_pct: 99,
                available_spare_threshold_pct: 10,
                percentage_used: 2,
                critical_warning_flags: 0,
                data_units_read: 120_000,
                data_units_written: 85_000,
                host_read_commands: 900_000,
                host_write_commands: 450_000,
                media_errors: 0,
                error_log_entries: 0,
                power_cycles: 7,
                power_on_hours: 312,
                unsafe_shutdowns: 0,
            },
        }
    }

    fn make_sexfiles_state(generation: u64) -> FilesLiveState {
        FilesLiveState {
            capsule_generation: generation,
            last_replayed_txn_id: 100,
            open_fds: vec![
                PreservedOpenFd {
                    fd: 3,
                    owner_pd: 11,
                    inode_id: 5001,
                    offset: 4096,
                    flags: FdFlags::READ_WRITE,
                    generation: 2,
                },
                PreservedOpenFd {
                    fd: 4,
                    owner_pd: 12,
                    inode_id: 5002,
                    offset: 0,
                    flags: FdFlags::READ_ONLY,
                    generation: 1,
                },
            ],
            byte_locks: vec![
                PreservedByteLock {
                    inode_id: 5001,
                    owner_pd: 11,
                    start: 0,
                    len: 4096,
                    exclusive: true,
                },
                PreservedByteLock {
                    inode_id: 5002,
                    owner_pd: 12,
                    start: 0,
                    len: 0,
                    exclusive: false,
                },
            ],
            journal_txns: vec![
                PreservedJournalTxn::new(100, 800, b"already-flushed".to_vec()),
                PreservedJournalTxn::new(101, 801, b"dirty-page-101".to_vec()),
                PreservedJournalTxn::new(102, 802, b"dirty-page-102".to_vec()),
            ],
            fde_slots: vec![PreservedFdeSlot {
                volume_id: 1,
                slot_index: 0,
                key_epoch: 5,
                cipher_suite: CIPHER_SUITE_CHACHA20_POLY1305,
                handle_token: [0x5Au8; 32],
                active: true,
            }],
            origin_quotas: vec![PreservedOriginQuota {
                origin: String::from("https://sexos.local:443"),
                used_bytes: 1_048_576,
                quota_bytes: 67_108_864,
                key_epoch: 3,
                persistent: true,
            }],
            replayed_blocks: BTreeMap::new(),
            replayed_txn_count: 0,
            skipped_txn_count: 0,
        }
    }

    fn make_collar_state(generation: u64, now_ms: u64) -> CollarLiveState {
        let mut state = CollarLiveState::new();
        state.generation = generation;
        state.grant_cap(11, 0x000F, now_ms + 60_000);
        state.grant_cap(12, 0x0003, now_ms + 60_000);
        // Add an expired grant & a revoked grant to verify pruning on hydrate.
        state.grant_cap(13, 0x00FF, now_ms.saturating_sub(1));
        state.grant_cap(14, 0x00AA, now_ms + 60_000);
        state.revoke_pd(14);
        state.escalate_taint(7001, 11, TaintMarkState::Tainted, now_ms);
        state.escalate_taint(7002, 12, TaintMarkState::LocalWorkspace, now_ms);
        state.append_audit_event(1_700_000_001, 11, 1, 1, b"grant-pd11");
        state.append_audit_event(1_700_000_002, 12, 2, 1, b"grant-pd12");
        state
    }

    fn make_sexnet_state(now_ms: u64) -> LiveNetState {
        LiveNetState {
            tcp_sockets: vec![
                PreservedTcpSocket {
                    socket_id: 1001,
                    owner_pd: 21,
                    local: NetEndpoint::new(NetIpAddr::V4([10, 0, 2, 15]), 51234),
                    remote: NetEndpoint::new(NetIpAddr::V4([93, 184, 216, 34]), 443),
                    state: TcpConnState::Established,
                    alpn: SocketAlpn::H2,
                    snd_nxt: 900_001,
                    rcv_nxt: 450_002,
                    cwnd: 65_536,
                    ssthresh: 131_072,
                    rcv_wnd: 65_535,
                    unread_bytes: b"HTTP/2 DATA FRAME".to_vec(),
                },
                PreservedTcpSocket {
                    socket_id: 1002,
                    owner_pd: 22,
                    local: NetEndpoint::new(NetIpAddr::V4([10, 0, 2, 15]), 51235),
                    remote: NetEndpoint::new(NetIpAddr::V4([1, 1, 1, 1]), 443),
                    state: TcpConnState::Established,
                    alpn: SocketAlpn::H3,
                    snd_nxt: 12_000,
                    rcv_nxt: 8_000,
                    cwnd: 32_768,
                    ssthresh: 65_536,
                    rcv_wnd: 65_535,
                    unread_bytes: Vec::new(),
                },
            ],
            wg_peers: vec![PreservedWgPeer {
                peer_id: 7,
                session_key_epoch: 4,
                tx_key: WgKeyMaterial::from_bytes([0x11u8; 32]),
                rx_key: WgKeyMaterial::from_bytes([0x22u8; 32]),
                tx_nonce: 500,
                rx_nonce_max: 480,
                replay_bitmap: 0b1011,
                endpoint: Some(NetEndpoint::new(NetIpAddr::V4([198, 51, 100, 10]), 51820)),
            }],
            dns_entries: vec![
                PreservedDnsEntry {
                    hostname: String::from("api.sexos.org"),
                    protocol: DnsUpstreamProto::DoQ,
                    addresses: vec![NetIpAddr::V4([93, 184, 216, 34])],
                    is_negative: false,
                    expires_at_ms: now_ms + 30_000,
                },
                PreservedDnsEntry {
                    hostname: String::from("stale.sexos.org"),
                    protocol: DnsUpstreamProto::DoH,
                    addresses: vec![NetIpAddr::V4([203, 0, 113, 9])],
                    is_negative: false,
                    expires_at_ms: now_ms.saturating_sub(1),
                },
            ],
            ssrf_policy: PreservedSsrfPolicy::fail_closed_with_rules(
                true,
                vec![SsrfAllowRule {
                    network: NetIpAddr::V4([10, 10, 0, 0]),
                    prefix_len: 16,
                    allowed_ports: vec![443, 8443],
                }],
            ),
        }
    }

    fn make_sexbell_state(generation: u64) -> BellRuntimeState {
        let mut tail = [0i16; CROSSFADE_TAIL_SAMPLES];
        for (i, slot) in tail.iter_mut().enumerate() {
            *slot = (i as i16) * 256;
        }
        BellRuntimeState {
            streams: vec![
                PreservedAudioStream::new(
                    1,
                    31,
                    24_576,
                    false,
                    DEFAULT_SAMPLE_RATE_HZ,
                    tail,
                ),
                PreservedAudioStream::new(
                    2,
                    32,
                    Q15_ONE as u16,
                    true,
                    DEFAULT_SAMPLE_RATE_HZ,
                    [0i16; CROSSFADE_TAIL_SAMPLES],
                ),
            ],
            shutter: PreservedShutterState::new(true, true),
            master_volume_q15: 28_000,
            active_output_device_id: 2,
            generation,
        }
    }

    fn make_sexdisplay_state(generation: u64) -> DisplayHotswapCapsule {
        DisplayHotswapCapsule {
            generation,
            swap_timestamp_ns: 12_345_678,
            max_swap_budget_us: DEFAULT_MAX_SWAP_BUDGET_US,
            outputs: vec![PreservedDisplayOutput {
                output_id: 1,
                width: 2560,
                height: 1440,
                x_origin: 0,
                y_origin: 0,
                vrr_target_hz: VrrTargetHz::Hz240,
                vrr_active: true,
                hdr10_mode: Hdr10Mode::Hdr10PqBt2020,
                hdr10_max_cll_nits: 1000,
                hdr10_max_fall_nits: 400,
                primary_fb_phys_addr: 0x8000_0000,
                primary_fb_stride_bytes: 2560 * 4,
                primary_fb_size_bytes: (2560 * 4) as u64 * 1440,
                scanout_vblank_seq: 99_420,
                active: true,
            }],
            surfaces: vec![
                PreservedSurface {
                    surface_id: 501,
                    client_pd: 41,
                    output_id: 1,
                    x: 100,
                    y: 80,
                    width: 1280,
                    height: 720,
                    z_order: 10,
                    format: PreservedSurfaceFormat::Bgra8UnormSrgb,
                    stride_bytes: 1280 * 4,
                    buffer_handles: [0xA001, 0xA002, 0xA003],
                    front_buffer_index: 1,
                    monotonic_fence: 777,
                    hdr10_enabled: false,
                    visible: true,
                },
                PreservedSurface {
                    surface_id: 502,
                    client_pd: 42,
                    output_id: 1,
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                    z_order: 20,
                    format: PreservedSurfaceFormat::P010Hdr10,
                    stride_bytes: 3840,
                    buffer_handles: [0xB001, 0xB002, 0xB003],
                    front_buffer_index: 2,
                    monotonic_fence: 888,
                    hdr10_enabled: true,
                    visible: true,
                },
            ],
            cursor: CursorPlaneState {
                x: 640,
                y: 360,
                hotspot_x: 4,
                hotspot_y: 4,
                width: 32,
                height: 32,
                cursor_fb_phys_addr: 0x8200_0000,
                visible: true,
            },
            accent_cache: PreservedAccentCache {
                wallpaper_hash: 0xCAFE_BABE_1234_5678,
                surface_argb: 0xFF1E_1E2E,
                surface_elevated_argb: 0xFF2B_2B3C,
                ink_primary_argb: 0xFFF5_F5F7,
                accent_argb: 0xFF88_C0D0,
                on_accent_argb: 0xFF10_141C,
                accent_on_surface_argb: 0xFF88_C0D0,
                glass_tint_argb: 0xCC1E_1E2E,
                ink_contrast_x100: 1420,
                on_accent_contrast_x100: 890,
                accent_on_surface_contrast_x100: 710,
                dark_mode: true,
            },
        }
    }

    fn make_silk_shell_hub(now_ms: u64, locked: bool) -> DesktopHub {
        let mut hub = DesktopHub::new(2560, 1440, now_ms);
        let _ = hub.spaces.create(Some("Zero-Reboot Lab"));
        let _ = hub.dispatch_desktop_chord(DesktopChord::SuperSpace(2), now_ms + 10);
        hub.register_window(
            DesktopWindow::tiled(101, 51, "Spindle", "Live OTA Console", 0, 1280, 720),
            true,
        );
        hub.register_window(
            DesktopWindow::tiled(202, 52, "Kaleidoscope", "SexOS Docs", 2, 1600, 900),
            true,
        );
        hub.oobe.set_language_keymap("en_US", "us");
        let _ = hub.oobe.set_display_theme(125, WallpaperAccent::Nord);
        hub.oobe.set_collar_profile(CollarTrustProfile::Strict);
        while hub.oobe.current_step() != OobeStep::Ready {
            let _ = hub.oobe.next_step();
        }
        let _ = hub.oobe.finish();
        let _ = hub.dispatch_ui_command(
            ShellUiCommand::ApplyWcagAccent {
                primary_rgb: 0x88_C0_D0,
                surface_rgb: 0x2E_34_40,
                on_accent_rgb: 0x1A_1D_23,
                contrast_x100: 620,
            },
            now_ms + 20,
        );
        let _ = hub.continuity.register_peer(X9Peer::new(
            77,
            "SilkPad",
            X9DeviceClass::Tablet,
            Some(ScreenEdge::Right),
            true,
            now_ms,
        ));
        if locked {
            hub.lock.set_notification_privacy(NotificationPrivacy::HideAll);
            let _ = hub.dispatch_desktop_chord(DesktopChord::SuperL, now_ms + 30);
        }
        hub
    }

    // ------------------------------------------------------------------------
    // Real Multi-Server Backend bridging HotswapCoordinator + QuiesceGate +
    // all 7 real server hotswap_state.rs codecs
    // ------------------------------------------------------------------------

    struct RealSevenServerBackend {
        now_ms: u64,
        gates: BTreeMap<String, QuiesceGate>,
        replayed_ipc_counts: BTreeMap<String, usize>,
        quiesce_override_us: BTreeMap<String, u64>,
        canary_override: BTreeMap<String, CanarySample>,
        rollback_log: Vec<String>,
        // Live server states
        drive: DriveHotswapCapsule,
        files: FilesLiveState,
        collar: CollarLiveState,
        net: LiveNetState,
        net_floors: Vec<WgNonceFloor>,
        bell: BellRuntimeState,
        display: DisplayHotswapCapsule,
        shell: DesktopHub,
    }

    impl RealSevenServerBackend {
        fn new(initial_gen: u64, now_ms: u64) -> Self {
            let mut gates = BTreeMap::new();
            for (idx, &name) in SEVEN_SERVER_ORDER.iter().enumerate() {
                let svc_id = 0x5345_5800_0000_0000u64 | (idx as u64 + 1);
                let cap_hash = hash_capability_set(&[0x1000 + idx as u64, 0x2000 + idx as u64]);
                let gen = ServerGeneration {
                    service_id: svc_id,
                    pd_id: (idx as u32) + 1,
                    generation_epoch: initial_gen,
                    schema_ver: 1,
                    capability_mask_hash: cap_hash,
                    elf_digest: digest_seed(0x10 + idx as u8),
                };
                gates.insert(name.to_string(), QuiesceGate::with_defaults(gen));
            }
            let net = make_sexnet_state(now_ms);
            let net_floors: Vec<WgNonceFloor> =
                net.wg_peers.iter().map(WgNonceFloor::from_peer).collect();
            Self {
                now_ms,
                gates,
                replayed_ipc_counts: BTreeMap::new(),
                quiesce_override_us: BTreeMap::new(),
                canary_override: BTreeMap::new(),
                rollback_log: Vec::new(),
                drive: make_sexdrive_state(initial_gen),
                files: make_sexfiles_state(initial_gen),
                collar: make_collar_state(initial_gen, now_ms),
                net,
                net_floors,
                bell: make_sexbell_state(initial_gen),
                display: make_sexdisplay_state(initial_gen),
                shell: make_silk_shell_hub(now_ms, false),
            }
        }

        fn build_coordinator(&self, initial_gen: u64) -> HotswapCoordinator {
            let mut coord = HotswapCoordinator::new();
            // Register intentionally out of topological order so Kahn's sort is exercised.
            let nodes = vec![
                ServerNode::new(
                    "silk-shell",
                    vec!["sexdisplay".to_string()],
                    initial_gen,
                    digest_seed(0x16),
                    2,
                    b"shell".to_vec(),
                ),
                ServerNode::new(
                    "sexnet",
                    vec!["collar".to_string()],
                    initial_gen,
                    digest_seed(0x13),
                    3,
                    b"net".to_vec(),
                ),
                ServerNode::new(
                    "sexfiles",
                    vec!["sexdrive".to_string()],
                    initial_gen,
                    digest_seed(0x11),
                    2,
                    b"files".to_vec(),
                ),
                ServerNode::new(
                    "sexdisplay",
                    vec!["sexbell".to_string()],
                    initial_gen,
                    digest_seed(0x15),
                    2,
                    b"display".to_vec(),
                ),
                ServerNode::new(
                    "collar",
                    vec!["sexfiles".to_string()],
                    initial_gen,
                    digest_seed(0x12),
                    4,
                    b"collar".to_vec(),
                ),
                ServerNode::new(
                    "sexdrive",
                    vec![],
                    initial_gen,
                    digest_seed(0x10),
                    2,
                    b"drive".to_vec(),
                ),
                ServerNode::new(
                    "sexbell",
                    vec!["sexnet".to_string()],
                    initial_gen,
                    digest_seed(0x14),
                    2,
                    b"bell".to_vec(),
                ),
            ];
            for node in nodes {
                coord.register_server(node).expect("valid server node");
            }
            coord
        }

        fn build_full_wave_tx(&self, tx_id: u64, next_gen: u64) -> HotswapTransaction {
            let mut tx = HotswapTransaction::new(tx_id);
            // Add targets in reverse order to prove coordinator sorts them topologically.
            for (idx, &name) in SEVEN_SERVER_ORDER.iter().enumerate().rev() {
                tx = tx.add_target(ServerSwapTarget::new(
                    name,
                    next_gen,
                    digest_seed(0x80 + idx as u8),
                ));
            }
            tx
        }

        fn export_server_wire_payload(&self, server_id: &str) -> Result<Vec<u8>, HotswapStepError> {
            match server_id {
                "sexdrive" => export_drive_state(&self.drive)
                    .map_err(|_| HotswapStepError::CapsuleExportFailed("sexdrive export failed")),
                "sexfiles" => export_files_state(&self.files)
                    .map(|c| c.encode())
                    .map_err(|_| HotswapStepError::CapsuleExportFailed("sexfiles export failed")),
                "collar" => Ok(export_collar_state(&self.collar, self.now_ms).to_bytes()),
                "sexnet" => export_net_state(&self.net, 1, self.now_ms)
                    .map(|(_, wire)| wire)
                    .map_err(|_| HotswapStepError::CapsuleExportFailed("sexnet export failed")),
                "sexbell" => Ok(export_bell_state(&self.bell).to_bytes()),
                "sexdisplay" => export_display_state(&self.display)
                    .map_err(|_| HotswapStepError::CapsuleExportFailed("sexdisplay export failed")),
                "silk-shell" => Ok(export_shell_state(&self.shell, self.now_ms).to_bytes()),
                _ => Err(HotswapStepError::CapsuleExportFailed("unknown server")),
            }
        }

        fn hydrate_server_wire_payload(
            &mut self,
            server_id: &str,
            wire: &[u8],
            target_gen: u64,
        ) -> Result<u32, HotswapStepError> {
            match server_id {
                "sexdrive" => {
                    let mut hydrated = hydrate_drive_state(wire)
                        .map_err(|_| HotswapStepError::HydrationFailed("sexdrive hydrate"))?;
                    hydrated.generation = target_gen;
                    let clients = hydrated.queue_pairs.len() as u32;
                    self.drive = hydrated;
                    Ok(clients)
                }
                "sexfiles" => {
                    let mut hydrated = hydrate_files_state_from_bytes(wire)
                        .map_err(|_| HotswapStepError::HydrationFailed("sexfiles hydrate"))?;
                    hydrated.capsule_generation = target_gen;
                    let clients = hydrated.open_fds.len() as u32;
                    self.files = hydrated;
                    Ok(clients)
                }
                "collar" => {
                    let report = hydrate_collar_bytes(wire, self.now_ms + 5, &self.collar.taint_marks);
                    if report.fail_closed_triggered || report.error.is_some() {
                        return Err(HotswapStepError::HydrationFailed("collar fail-closed"));
                    }
                    let mut st = report.state;
                    st.generation = target_gen;
                    self.collar = st;
                    Ok(4)
                }
                "sexnet" => {
                    let hydrated = hydrate_net_state(wire, self.now_ms + 5, &self.net_floors)
                        .map_err(|_| HotswapStepError::HydrationFailed("sexnet hydrate"))?;
                    let clients = (hydrated.state.tcp_sockets.len() + hydrated.state.wg_peers.len()) as u32;
                    self.net = hydrated.state;
                    Ok(clients)
                }
                "sexbell" => {
                    let hydrated = hydrate_bell_state_from_bytes(Some(wire));
                    if hydrated.outcome != BellHydrationOutcome::RestoredFromCapsule {
                        return Err(HotswapStepError::HydrationFailed("sexbell fail-closed"));
                    }
                    let mut st = hydrated.state;
                    st.generation = target_gen;
                    let clients = st.streams.len() as u32;
                    self.bell = st;
                    Ok(clients)
                }
                "sexdisplay" => {
                    let mut hydrated = hydrate_display_state(wire)
                        .map_err(|_| HotswapStepError::HydrationFailed("sexdisplay hydrate"))?;
                    hydrated.generation = target_gen;
                    let clients = hydrated.surfaces.len() as u32;
                    self.display = hydrated;
                    Ok(clients)
                }
                "silk-shell" => {
                    let mut fresh = DesktopHub::new(2560, 1440, self.now_ms + 5);
                    let report = hydrate_shell_state_bytes(&mut fresh, wire, self.now_ms + 5)
                        .map_err(|_| HotswapStepError::HydrationFailed("silk-shell hydrate"))?;
                    let clients = report.windows_restored as u32;
                    self.shell = fresh;
                    Ok(clients)
                }
                _ => Err(HotswapStepError::HydrationFailed("unknown server")),
            }
        }
    }

    impl HotswapBackend for RealSevenServerBackend {
        fn quiesce(&mut self, server: &ServerNode) -> Result<QuiesceResult, HotswapStepError> {
            let gate = self
                .gates
                .get_mut(&server.id)
                .ok_or(HotswapStepError::QuiesceFailed("missing gate"))?;
            // Simulate 1 in-flight IPC call that drains cleanly + 3 new calls held during drain.
            let _ = gate
                .on_ipc_call(100, 9001, 1, b"in-flight".to_vec(), 1_000)
                .map_err(|_| HotswapStepError::QuiesceFailed("dispatch in-flight"))?;
            let phase = gate
                .begin_quiesce(1_050)
                .map_err(|_| HotswapStepError::QuiesceFailed("begin quiesce"))?;
            assert_eq!(phase, GatePhase::Draining);

            for i in 0..3u64 {
                let dec = gate
                    .on_ipc_call(200 + i as u32, 10_000 + i, 7, vec![i as u8; 4], 1_100 + i * 50)
                    .map_err(|_| HotswapStepError::QuiesceFailed("hold ipc"))?;
                assert!(matches!(dec, IpcIngressDecision::Held { .. }));
            }

            let drain_us = self
                .quiesce_override_us
                .get(&server.id)
                .copied()
                .unwrap_or(620);
            let done_phase = gate
                .on_ipc_complete(9001, 1_050 + drain_us)
                .map_err(|_| HotswapStepError::QuiesceFailed("complete in-flight"))?;
            assert_eq!(done_phase, GatePhase::Quiesced);

            Ok(QuiesceResult {
                quiesce_us: drain_us,
                dropped_clients: 0,
            })
        }

        fn resume(&mut self, server_id: &str) -> Result<(), HotswapStepError> {
            let gate = self
                .gates
                .get_mut(server_id)
                .ok_or(HotswapStepError::QuiesceFailed("missing gate"))?;
            match gate.phase() {
                GatePhase::Hydrating => {
                    let replayed = gate
                        .commit_swap_and_replay(true)
                        .map_err(|_| HotswapStepError::QuiesceFailed("commit replay"))?;
                    // Verify exact FIFO order of held IPC calls.
                    let seqs: Vec<u64> = replayed.iter().map(|c| c.seq).collect();
                    assert!(seqs.windows(2).all(|w| w[0] < w[1]));
                    *self
                        .replayed_ipc_counts
                        .entry(server_id.to_string())
                        .or_insert(0) += replayed.len();
                }
                GatePhase::Quiesced | GatePhase::Draining => {
                    let _ = gate
                        .abort_drain_and_replay()
                        .map_err(|_| HotswapStepError::QuiesceFailed("abort drain"))?;
                }
                GatePhase::Running => {}
                GatePhase::RollingBack => {
                    let _ = gate
                        .complete_rollback_and_replay()
                        .map_err(|_| HotswapStepError::RollbackStepFailed("rollback replay"))?;
                }
            }
            Ok(())
        }

        fn export_capsule(&mut self, server: &ServerNode) -> Result<CoordSxsxCapsule, HotswapStepError> {
            let raw_server_capsule = self.export_server_wire_payload(&server.id)?;
            let gate = self
                .gates
                .get(&server.id)
                .ok_or(HotswapStepError::CapsuleExportFailed("missing gate"))?;
            let active = gate.active_generation();

            // Wrap real server capsule inside a FIPS 180-4 SHA-256 authenticated SXSX v1 envelope.
            let mut envelope = WireSxsxCapsule::new(
                active.service_id,
                active.pd_id,
                active.generation_epoch,
                active.schema_ver,
                1,
                active.capability_mask_hash,
            );
            envelope
                .push_section(0x0001, raw_server_capsule)
                .map_err(|_| HotswapStepError::CapsuleExportFailed("push section"))?;
            let wire_envelope = encode_capsule(&envelope)
                .map_err(|_| HotswapStepError::CapsuleExportFailed("encode sxsx"))?;

            Ok(CoordSxsxCapsule::new(
                server.id.clone(),
                server.generation,
                server.binary_digest,
                server.active_clients,
                wire_envelope,
            ))
        }

        fn swap_binary(
            &mut self,
            _server_id: &str,
            _new_generation: u64,
            _new_digest: [u8; 32],
        ) -> Result<(), HotswapStepError> {
            Ok(())
        }

        fn hydrate(
            &mut self,
            server_id: &str,
            capsule: &CoordSxsxCapsule,
            target_generation: u64,
        ) -> Result<HydrateResult, HotswapStepError> {
            let inner_payload = {
                let gate = self
                    .gates
                    .get_mut(server_id)
                    .ok_or(HotswapStepError::HydrationFailed("missing gate"))?;
                let active = gate.active_generation().clone();
                let target = SwapTarget {
                    target_elf_digest: digest_seed((target_generation as u8).wrapping_add(0x40)),
                    target_schema_ver: active.schema_ver,
                    target_capability_mask_hash: active.capability_mask_hash,
                };
                let decoded_env = gate
                    .begin_hydrate(capsule.payload.clone(), target)
                    .map_err(|_| HotswapStepError::HydrationFailed("sxsx envelope verify"))?;
                decoded_env
                    .find_section(0x0001)
                    .ok_or(HotswapStepError::HydrationFailed("missing section 0x0001"))?
                    .payload
                    .clone()
            };

            let restored_clients =
                self.hydrate_server_wire_payload(server_id, &inner_payload, target_generation)?;
            Ok(HydrateResult {
                hydrate_us: 340,
                restored_clients,
                dropped_clients: 0,
            })
        }

        fn run_canary_probe(
            &mut self,
            server_id: &str,
            expected_clients: u32,
        ) -> Result<CanarySample, HotswapStepError> {
            if let Some(&override_sample) = self.canary_override.get(server_id) {
                return Ok(override_sample);
            }
            Ok(CanarySample {
                latency_us: 280,
                observed_clients: expected_clients,
                passed_invariants_mask: DEFAULT_REQUIRED_INVARIANTS,
            })
        }

        fn rollback_server(&mut self, entry: &RollbackEntry) -> Result<(), HotswapStepError> {
            self.rollback_log.push(entry.server_id.clone());

            let inner_payload = {
                let gate = self
                    .gates
                    .get_mut(&entry.server_id)
                    .ok_or(HotswapStepError::RollbackStepFailed("missing gate"))?;
                let cap_hash = gate.active_generation().capability_mask_hash;
                if gate.phase() == GatePhase::Hydrating {
                    let _ = gate
                        .fail_hydrate(42)
                        .map_err(|_| HotswapStepError::RollbackStepFailed("fail hydrate"))?;
                    let rb = gate
                        .complete_rollback_and_replay()
                        .map_err(|_| HotswapStepError::RollbackStepFailed("complete rollback"))?;
                    assert_eq!(rb.restored_generation.generation_epoch, entry.prior_generation);
                }
                let decoded_env = decode_capsule(&entry.prior_capsule.payload, 1, &cap_hash)
                    .map_err(|_| HotswapStepError::RollbackStepFailed("decode prior sxsx"))?;
                decoded_env
                    .find_section(0x0001)
                    .ok_or(HotswapStepError::RollbackStepFailed("missing prior section"))?
                    .payload
                    .clone()
            };

            let _ = self
                .hydrate_server_wire_payload(&entry.server_id, &inner_payload, entry.prior_generation)
                .map_err(|_| HotswapStepError::RollbackStepFailed("restore prior state"))?;
            Ok(())
        }
    }

    // ========================================================================
    // Scenario 1: Full 7-Server Dependency-Ordered Zero-Drop Live Hotswap Wave
    // ========================================================================

    #[test]
    fn e2e_01_full_7_server_dependency_ordered_live_hotswap_wave() {
        let initial_gen = 10;
        let next_gen = 11;
        let now_ms = 50_000;

        let mut backend = RealSevenServerBackend::new(initial_gen, now_ms);
        let mut coord = backend.build_coordinator(initial_gen);
        let tx = backend.build_full_wave_tx(1, next_gen);

        let outcome = coord
            .execute_transaction(&tx, &mut backend)
            .expect("7-server hotswap wave must succeed without coordinator error");

        match outcome {
            TransactionOutcome::Committed {
                tx_id,
                execution_order,
                telemetry,
                max_server_quiesce_us,
                total_dropped_clients,
                reboot_required,
                ..
            } => {
                assert_eq!(tx_id, 1);
                assert_eq!(
                    execution_order,
                    SEVEN_SERVER_ORDER
                        .iter()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                );
                assert_eq!(telemetry.len(), 7);
                assert!(max_server_quiesce_us < DEFAULT_QUIESCE_BUDGET_US);
                assert_eq!(total_dropped_clients, 0);
                assert!(!reboot_required);
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        // Verify all 7 servers advanced to generation N+1 with 0 dropped IPC/resources.
        for &srv in &SEVEN_SERVER_ORDER {
            let node = coord.server(srv).unwrap();
            assert_eq!(node.generation, next_gen, "server {srv} must be on gen N+1");
            assert!(!node.quiesced);
            assert_eq!(
                backend.replayed_ipc_counts.get(srv).copied().unwrap_or(0),
                3,
                "all 3 held IPC calls for {srv} must replay cleanly"
            );
            assert_eq!(
                backend.gates.get(srv).unwrap().active_generation().generation_epoch,
                next_gen
            );
        }

        // Verify real hydrated domain state across all 7 servers.
        assert_eq!(backend.drive.queue_pairs.len(), 2);
        assert_eq!(backend.drive.pending_trims.len(), 1);
        assert_eq!(backend.files.open_fds.len(), 2);
        assert_eq!(backend.files.replayed_txn_count, 2);
        assert_eq!(backend.files.skipped_txn_count, 1);
        assert_eq!(backend.collar.audit_tip.last_seq, 2);
        assert_eq!(backend.collar.taint_of(7001), TaintMarkState::Tainted);
        assert_eq!(backend.net.tcp_sockets.len(), 2);
        assert_eq!(backend.net.wg_peers.len(), 1);
        assert_eq!(backend.net.dns_entries.len(), 1); // expired DNS pruned
        assert_eq!(backend.bell.streams.len(), 2);
        assert!(backend.bell.shutter.shutter_engaged);
        assert_eq!(backend.display.outputs.len(), 1);
        assert_eq!(backend.display.surfaces.len(), 2);
        assert_eq!(backend.shell.windows().len(), 2);
        assert_eq!(backend.shell.spaces.active_index(), 2);
    }

    // ========================================================================
    // Scenario 2: Reverse-Order Atomic Rollback on silk-shell Canary Failure
    // ========================================================================

    #[test]
    fn e2e_02_reverse_order_atomic_rollback_on_silk_shell_canary_failure() {
        let initial_gen = 20;
        let next_gen = 21;
        let now_ms = 80_000;

        let mut backend = RealSevenServerBackend::new(initial_gen, now_ms);
        backend.canary_override.insert(
            "silk-shell".to_string(),
            CanarySample {
                latency_us: 9_500, // exceeds 2_000 us canary latency budget
                observed_clients: 2,
                passed_invariants_mask: DEFAULT_REQUIRED_INVARIANTS,
            },
        );

        let mut coord = backend.build_coordinator(initial_gen);
        let tx = backend.build_full_wave_tx(2, next_gen);

        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                failure,
                rollback_order,
                rolled_back_count,
                reboot_required,
                total_dropped_clients,
                ..
            } => {
                assert_eq!(failed_server, "silk-shell");
                assert!(!reboot_required);
                assert_eq!(total_dropped_clients, 0);
                assert_eq!(rolled_back_count, 7);
                let expected_rev: Vec<String> = SEVEN_SERVER_ORDER
                    .iter()
                    .rev()
                    .map(|s| s.to_string())
                    .collect();
                assert_eq!(rollback_order, expected_rev);
                assert_eq!(backend.rollback_log, expected_rev);
                assert!(matches!(
                    failure,
                    HotswapFailure::CanaryProbeFailed(ref rep)
                        if matches!(rep.failure_reason, Some(CanaryFailureReason::LatencyBudgetExceeded { .. }))
                ));
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        // Every server must be restored to exact pre-swap generation & intact state.
        for &srv in &SEVEN_SERVER_ORDER {
            let node = coord.server(srv).unwrap();
            assert_eq!(node.generation, initial_gen);
            assert!(!node.quiesced);
        }
        assert_eq!(backend.drive.generation, initial_gen);
        assert_eq!(backend.files.capsule_generation, initial_gen);
        assert_eq!(backend.collar.generation, initial_gen);
        assert_eq!(backend.bell.generation, initial_gen);
        assert_eq!(backend.display.generation, initial_gen);
        assert_eq!(backend.shell.windows().len(), 2);
    }

    // ========================================================================
    // Scenario 3: Reverse-Order Atomic Rollback on sexdisplay Canary Failure
    // ========================================================================

    #[test]
    fn e2e_03_reverse_order_atomic_rollback_on_sexdisplay_canary_failure() {
        let initial_gen = 30;
        let next_gen = 31;
        let now_ms = 90_000;

        let mut backend = RealSevenServerBackend::new(initial_gen, now_ms);
        backend.canary_override.insert(
            "sexdisplay".to_string(),
            CanarySample {
                latency_us: 300,
                observed_clients: 2,
                passed_invariants_mask: INVARIANT_IPC_RESPONSIVE, // missing CAPS + STATE_HYDRATED
            },
        );

        let mut coord = backend.build_coordinator(initial_gen);
        let tx = backend.build_full_wave_tx(3, next_gen);

        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                attempted_order,
                rollback_order,
                rolled_back_count,
                reboot_required,
                ..
            } => {
                assert_eq!(failed_server, "sexdisplay");
                assert!(!reboot_required);
                assert_eq!(attempted_order.len(), 6);
                assert!(!attempted_order.contains(&"silk-shell".to_string()));
                assert_eq!(rolled_back_count, 6);
                assert_eq!(
                    rollback_order,
                    vec![
                        "sexdisplay",
                        "sexbell",
                        "sexnet",
                        "collar",
                        "sexfiles",
                        "sexdrive",
                    ]
                );
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        for &srv in &SEVEN_SERVER_ORDER {
            assert_eq!(coord.server(srv).unwrap().generation, initial_gen);
        }
    }

    // ========================================================================
    // Scenario 4: Tampered SXSX Capsule Byte-Flip Refusal Across All Servers
    // ========================================================================

    #[test]
    fn e2e_04_tampered_sxsx_capsule_byte_flip_refusal_across_all_servers() {
        let now_ms = 100_000;

        // 1. SXSX v1 wire envelope
        let cap_hash = hash_capability_set(&[1, 2, 3]);
        let mut env = WireSxsxCapsule::new(42, 7, 1, 1, 1, cap_hash);
        env.push_section(1, b"state-payload".to_vec()).unwrap();
        let mut env_wire = encode_capsule(&env).unwrap();
        env_wire[76] ^= 0x01;
        assert_eq!(
            decode_capsule(&env_wire, 1, &cap_hash),
            Err(CapsuleError::IntegrityCheckFailed)
        );

        // 2. SexDrive
        let mut drive_wire = export_drive_state(&make_sexdrive_state(1)).unwrap();
        drive_wire[20] ^= 0x80;
        assert_eq!(
            hydrate_drive_state(&drive_wire),
            Err(DriveHotswapError::IntegrityCheckFailed)
        );

        // 3. SexFiles
        let mut files_wire = export_files_state(&make_sexfiles_state(1)).unwrap().encode();
        files_wire[24] ^= 0x04;
        assert_eq!(
            hydrate_files_state_from_bytes(&files_wire),
            Err(FilesError::IntegrityCheckFailed)
        );

        // 4. Collar (fail-closed on tamper)
        let mut collar_wire = export_collar_state(&make_collar_state(1, now_ms), now_ms).to_bytes();
        collar_wire[30] ^= 0x02;
        let collar_rep = hydrate_collar_bytes(&collar_wire, now_ms + 10, &[]);
        assert!(collar_rep.fail_closed_triggered);
        assert!(collar_rep.state.fail_closed);
        assert_eq!(collar_rep.error, Some(CollarError::CapsuleTampered));
        assert!(!collar_rep.state.check_request(11, 0x000F, now_ms + 10));

        // 5. SexNet
        let (_, mut net_wire) = export_net_state(&make_sexnet_state(now_ms), 1, now_ms).unwrap();
        net_wire[28] ^= 0x10;
        assert_eq!(
            hydrate_net_state(&net_wire, now_ms + 10, &[]),
            Err(NetError::ChecksumMismatch)
        );

        // 6. SexBell (fail-closed mic shutter engaged on tamper)
        let mut bell_wire = export_bell_state(&make_sexbell_state(1)).to_bytes();
        bell_wire[14] ^= 0x01;
        let bell_res = hydrate_bell_state_from_bytes(Some(&bell_wire));
        assert_eq!(
            bell_res.outcome,
            BellHydrationOutcome::CorruptedCapsuleFailClosed(BellError::DigestMismatch)
        );
        assert!(bell_res.is_shutter_engaged());
        assert!(bell_res.state.shutter.hardware_locked);
        assert!(bell_res.state.streams.is_empty());

        // 7. SexDisplay
        let mut disp_wire = export_display_state(&make_sexdisplay_state(1)).unwrap();
        disp_wire[40] ^= 0x01;
        let disp_err = hydrate_display_state(&disp_wire).unwrap_err();
        assert!(matches!(
            disp_err,
            DisplayError::Crc32Mismatch | DisplayError::Sha256Mismatch
        ));

        // 8. Silk-Shell (fail-closed lock screen engaged on tamper, zero partial window mutation)
        let src_hub = make_silk_shell_hub(now_ms, false);
        let mut shell_wire = export_shell_state(&src_hub, now_ms).to_bytes();
        shell_wire[16] ^= 0x01;
        let mut dst_hub = DesktopHub::new(2560, 1440, now_ms + 10);
        assert!(!dst_hub.is_locked());
        let shell_err =
            hydrate_shell_state_bytes(&mut dst_hub, &shell_wire, now_ms + 10).unwrap_err();
        assert_eq!(shell_err, HotswapCapsuleError::DigestMismatch);
        assert!(dst_hub.is_locked());
        assert!(dst_hub.windows().is_empty());
    }

    // ========================================================================
    // Scenario 5: Collar Zero Capability Inflation & Audit Chain Continuity
    // ========================================================================

    #[test]
    fn e2e_05_collar_zero_capability_inflation_and_audit_chain_continuity() {
        let now_ms = 200_000;
        let live = make_collar_state(4, now_ms);
        let prior_tip = live.audit_tip;
        let exported = export_collar_state(&live, now_ms);

        // Honest hydrate prunes expired & revoked grants, preserves active grants & audit tip.
        let report = hydrate_collar_state(&exported, now_ms + 50);
        assert!(!report.fail_closed_triggered);
        assert!(report.cap_bits_digest_matched);
        assert_eq!(report.restored_grants, 2);
        assert_eq!(report.pruned_grants, 2);
        assert!(verify_zero_capability_inflation(
            &live.grants,
            now_ms,
            &report.state,
            now_ms + 50
        )
        .is_ok());

        // Attempt to inflate capability bits on hydrated state -> strictly detected.
        let mut inflated = report.state.clone();
        inflated.grant_cap(11, 0xF000, now_ms + 60_000);
        assert!(matches!(
            verify_zero_capability_inflation(&live.grants, now_ms, &inflated, now_ms + 50),
            Err(CollarError::CapabilityInflationDetected { pd_id: 11, .. })
        ));

        // QuiesceGate also refuses replacement ELF with inflated capability_mask_hash.
        let orig_caps = hash_capability_set(&[0x10, 0x20]);
        let inflated_caps = hash_capability_set(&[0x10, 0x20, 0x30]);
        let mut gate = QuiesceGate::with_defaults(ServerGeneration {
            service_id: 3,
            pd_id: 3,
            generation_epoch: 4,
            schema_ver: 1,
            capability_mask_hash: orig_caps,
            elf_digest: digest_seed(1),
        });
        gate.begin_quiesce(100).unwrap();
        let env = WireSxsxCapsule::new(3, 3, 4, 1, 1, orig_caps);
        let env_wire = encode_capsule(&env).unwrap();
        assert_eq!(
            gate.begin_hydrate(
                env_wire,
                SwapTarget {
                    target_elf_digest: digest_seed(2),
                    target_schema_ver: 1,
                    target_capability_mask_hash: inflated_caps,
                }
            ),
            Err(GateError::CapabilityInflationRefused)
        );

        // Monotonic taint cannot be lowered from Tainted -> Clean across hotswap.
        let prior_taints = vec![PreservedTaintMark {
            session_id: 7001,
            pd_id: 11,
            taint: TaintMarkState::Tainted,
            escalated_at_ms: now_ms,
        }];
        let mut clean_live = CollarLiveState::new();
        clean_live.escalate_taint(7001, 11, TaintMarkState::Clean, now_ms + 10);
        let clean_cap = export_collar_state(&clean_live, now_ms + 10);
        let merged = hydrate_collar_state_with_prior(&clean_cap, now_ms + 20, &prior_taints);
        assert_eq!(merged.state.taint_of(7001), TaintMarkState::Tainted);

        // Audit chain continues unbroken from prior tip on generation N+1.
        let mut hydrated_state = report.state;
        assert_eq!(hydrated_state.audit_tip, prior_tip);
        let (seq3, prev_hash, entry3_hash) =
            hydrated_state.append_audit_event(1_700_000_010, 11, 3, 1, b"post-hotswap-event");
        assert_eq!(seq3, prior_tip.last_seq + 1);
        assert_eq!(prev_hash, prior_tip.last_entry_hash);
        assert_ne!(entry3_hash, prior_tip.last_entry_hash);
        assert!(hydrated_state.audit_tip.is_well_formed());

        // Clock rollback refused fail-closed.
        let rollback_rep = hydrate_collar_state(&exported, now_ms - 1);
        assert!(rollback_rep.fail_closed_triggered);
        assert!(rollback_rep.state.check_request(11, BASELINE_CAP_BITS, now_ms));
        assert!(!rollback_rep.state.check_request(11, 0x000F, now_ms));

        // Direct CollarHotswapCapsule::from_bytes round-trip preserves audit tip.
        let decoded = CollarHotswapCapsule::from_bytes(&exported.to_bytes()).unwrap();
        assert_eq!(decoded.audit_tip, prior_tip);
        assert_eq!(PreservedAuditTip::genesis().last_seq, 0);
        let _ = PreservedCapGrant {
            pd_id: 1,
            cap_bits: 1,
            expires_at_ms: 10,
            revoked: false,
        };
    }

    // ========================================================================
    // Scenario 6: Silk-Shell Fail-Closed Lock Screen Preserved Across Hotswap
    // ========================================================================

    #[test]
    fn e2e_06_silk_shell_fail_closed_lock_screen_preserved_across_hotswap() {
        let now_ms = 300_000;
        let locked_src = make_silk_shell_hub(now_ms, true);
        assert!(locked_src.is_locked());

        let mut capsule = export_shell_state(&locked_src, now_ms + 50);
        assert!(capsule.lock_state.session_locked);

        // 1. Hydrating a locked capsule into a fresh unlocked hub MUST remain locked.
        let mut dst_fresh = DesktopHub::new(2560, 1440, now_ms + 100);
        assert!(!dst_fresh.is_locked());
        let rep = hydrate_shell_state(&mut dst_fresh, &capsule, now_ms + 100).unwrap();
        assert!(rep.session_locked);
        assert!(dst_fresh.is_locked());
        assert_eq!(dst_fresh.windows().len(), 2);
        assert_eq!(
            dst_fresh.dispatch_desktop_chord(DesktopChord::SuperV, now_ms + 110),
            crate::HubAction::LockedOut
        );

        // 2. An unlocked capsule can NEVER unlock an already-locked target hub.
        let unlocked_src = make_silk_shell_hub(now_ms, false);
        let unlocked_cap = export_shell_state(&unlocked_src, now_ms + 120);
        assert!(!unlocked_cap.lock_state.session_locked);
        let rep2 = hydrate_shell_state(&mut dst_fresh, &unlocked_cap, now_ms + 130).unwrap();
        assert!(rep2.session_locked);
        assert!(dst_fresh.is_locked());

        // 3. Tampering with session_locked = false is refused and locks the target hub.
        capsule.lock_state.session_locked = false;
        let mut dst_tamper = DesktopHub::new(2560, 1440, now_ms + 140);
        assert!(!dst_tamper.is_locked());
        let err = hydrate_shell_state(&mut dst_tamper, &capsule, now_ms + 140).unwrap_err();
        assert_eq!(err, HotswapCapsuleError::DigestMismatch);
        assert!(dst_tamper.is_locked());
    }

    // ========================================================================
    // Scenario 7: SexBell Hardware Mic-Shutter Preserved & Glitchless Crossfade
    // ========================================================================

    #[test]
    fn e2e_07_sexbell_hardware_mic_shutter_fail_closed_and_glitchless_crossfade() {
        let live = make_sexbell_state(7);
        assert!(live.shutter.shutter_engaged);
        assert!(live.shutter.hardware_locked);
        assert!(!live.shutter.can_software_open());

        let capsule = export_bell_state(&live);
        let wire = capsule.to_bytes();
        let mut hydrated = hydrate_bell_state_from_bytes(Some(&wire));
        assert_eq!(hydrated.outcome, BellHydrationOutcome::RestoredFromCapsule);
        assert!(hydrated.is_shutter_engaged());
        assert!(hydrated.state.shutter.hardware_locked);
        assert_eq!(hydrated.state.streams.len(), 2);

        // Mic shutter enforces bit-exact zero silence on capture buffer after hotswap.
        let mut mic_buf = [12_345i16; 64];
        assert!(hydrated.state.shutter.enforce_capture_silence(&mut mic_buf));
        assert!(mic_buf.iter().all(|&s| s == 0));

        // Glitchless 32-sample Q15 crossfade splice bridges pre-swap tail smoothly.
        let mut post_swap_audio = [-8_000i16; 64];
        let spliced = hydrated.apply_stream_crossfade(1, &mut post_swap_audio);
        assert_eq!(spliced, CROSSFADE_TAIL_SAMPLES);
        // First spliced sample is close to tail[31] (7936), NOT a -15,936 DC pop.
        assert!(post_swap_audio[0] > 7_000);
        assert_eq!(post_swap_audio[CROSSFADE_TAIL_SAMPLES], -8_000);

        // One-shot helper also returns 32 spliced samples.
        let mut oneshot = [4_000i16; 48];
        assert_eq!(
            apply_hotswap_crossfade_q15(&live.streams[0].tail_samples_q15, &mut oneshot),
            CROSSFADE_TAIL_SAMPLES
        );

        // Missing capsule fails closed with shutter engaged & locked.
        let missing = hydrate_bell_state(None);
        assert_eq!(
            missing.outcome,
            BellHydrationOutcome::MissingCapsuleFailClosed
        );
        assert!(missing.is_shutter_engaged());
        assert!(missing.state.shutter.hardware_locked);
        let _ = BellHotswapCapsule::from_bytes(&wire).unwrap();
    }

    // ========================================================================
    // Scenario 8: SexDrive DMA-Quiesced NVMe Namespace & In-Flight Barrier
    // ========================================================================

    #[test]
    fn e2e_08_sexdrive_dma_quiesced_nvme_namespace_and_inflight_barrier() {
        // 1. Refuse export while any NVMe DMA command is still in flight.
        let mut active_dma = make_sexdrive_state(5);
        active_dma.in_flight_io_count = 3;
        assert_eq!(
            export_drive_state(&active_dma),
            Err(DriveHotswapError::InFlightDmaActive {
                in_flight_io_count: 3
            })
        );

        // 2. Once DMA barrier drains to 0, export & hydrate bit-for-bit.
        active_dma.in_flight_io_count = 0;
        let wire = export_drive_state(&active_dma).unwrap();
        let hydrated = hydrate_drive_state(&wire).unwrap();
        assert_eq!(hydrated, active_dma);
        assert_eq!(hydrated.in_flight_io_count, 0);
        assert_eq!(hydrated.queue_pairs[1].sq_tail, 511);
        assert_eq!(hydrated.queue_pairs[1].cq_head, 511);
        assert_eq!(hydrated.namespace.lba_size_bytes, 4096);

        // 3. Reject out-of-bounds queue tail index.
        let mut bad_sq = active_dma.clone();
        bad_sq.queue_pairs[0].sq_tail = bad_sq.queue_pairs[0].queue_depth;
        assert!(matches!(
            export_drive_state(&bad_sq),
            Err(DriveHotswapError::SqTailOutOfBounds { qid: 0, .. })
        ));

        // 4. Reject out-of-bounds pending TRIM range past namespace total_lbas.
        let mut bad_trim = active_dma;
        bad_trim.pending_trims[0].start_lba = bad_trim.namespace.total_lbas - 10;
        bad_trim.pending_trims[0].block_count = 64;
        assert!(matches!(
            export_drive_state(&bad_trim),
            Err(DriveHotswapError::InvalidTrimRange { .. })
        ));
    }

    // ========================================================================
    // Scenario 9: Held-IPC Queue FIFO Order Preservation Across Commit & Rollback
    // ========================================================================

    #[test]
    fn e2e_09_held_ipc_queue_fifo_order_preservation_across_quiesce_and_rollback() {
        let cap_hash = hash_capability_set(&[0xAA, 0xBB]);
        let gen1 = ServerGeneration {
            service_id: 99,
            pd_id: 9,
            generation_epoch: 1,
            schema_ver: 1,
            capability_mask_hash: cap_hash,
            elf_digest: digest_seed(0x01),
        };
        let mut gate = QuiesceGate::with_defaults(gen1.clone());

        // Dispatch 2 in-flight calls while Running.
        assert_eq!(
            gate.on_ipc_call(10, 1, 0x10, b"a".to_vec(), 100).unwrap(),
            IpcIngressDecision::DispatchNow {
                call_id: 1,
                generation_epoch: 1,
            }
        );
        assert_eq!(
            gate.on_ipc_call(10, 2, 0x10, b"b".to_vec(), 110).unwrap(),
            IpcIngressDecision::DispatchNow {
                call_id: 2,
                generation_epoch: 1,
            }
        );

        // Enter Draining; enqueue 32 calls during Draining.
        assert_eq!(gate.begin_quiesce(200).unwrap(), GatePhase::Draining);
        for i in 0..32u64 {
            let dec = gate
                .on_ipc_call(50, 1000 + i, 0x20, vec![i as u8], 210 + i)
                .unwrap();
            assert_eq!(
                dec,
                IpcIngressDecision::Held {
                    seq: i + 1,
                    queue_depth: (i + 1) as usize,
                }
            );
        }

        // Complete both in-flight calls -> Quiesced.
        assert_eq!(gate.on_ipc_complete(1, 300).unwrap(), GatePhase::Draining);
        assert_eq!(gate.on_ipc_complete(2, 400).unwrap(), GatePhase::Quiesced);

        // Enqueue 16 more calls during Quiesced.
        for i in 32..48u64 {
            let dec = gate
                .on_ipc_call(51, 1000 + i, 0x21, vec![i as u8], 410 + i)
                .unwrap();
            assert_eq!(
                dec,
                IpcIngressDecision::Held {
                    seq: i + 1,
                    queue_depth: (i + 1) as usize,
                }
            );
        }

        // Begin hydrate; enqueue 16 more calls during Hydrating.
        let mut env = WireSxsxCapsule::new(99, 9, 1, 1, 1, cap_hash);
        env.push_section(1, b"gen1-state".to_vec()).unwrap();
        let env_wire = encode_capsule(&env).unwrap();
        gate.begin_hydrate(
            env_wire,
            SwapTarget {
                target_elf_digest: digest_seed(0x02),
                target_schema_ver: 1,
                target_capability_mask_hash: cap_hash,
            },
        )
        .unwrap();
        for i in 48..64u64 {
            gate.on_ipc_call(52, 1000 + i, 0x22, vec![i as u8], 500 + i)
                .unwrap();
        }

        // Commit swap & verify all 64 calls replay in exact FIFO order 1..=64.
        let replayed = gate.commit_swap_and_replay(true).unwrap();
        assert_eq!(replayed.len(), 64);
        for (idx, call) in replayed.iter().enumerate() {
            assert_eq!(call.seq, (idx as u64) + 1);
            assert_eq!(call.call_id, 1000 + idx as u64);
            assert_eq!(call.payload, vec![idx as u8]);
        }
        assert_eq!(gate.active_generation().generation_epoch, 2);

        // Second swap fails post-swap health check -> RollingBack -> exact FIFO replay + prior gen.
        assert_eq!(gate.begin_quiesce(1_000).unwrap(), GatePhase::Quiesced);
        let mut env2 = WireSxsxCapsule::new(99, 9, 2, 1, 1, cap_hash);
        env2.push_section(1, b"gen2-state".to_vec()).unwrap();
        let env2_wire = encode_capsule(&env2).unwrap();
        gate.begin_hydrate(
            env2_wire.clone(),
            SwapTarget {
                target_elf_digest: digest_seed(0x03),
                target_schema_ver: 1,
                target_capability_mask_hash: cap_hash,
            },
        )
        .unwrap();
        gate.on_ipc_call(60, 2001, 0x30, b"first".to_vec(), 1_010)
            .unwrap();
        assert!(matches!(
            gate.commit_swap_and_replay(false),
            Err(GateError::HealthCheckFailed { .. })
        ));
        assert_eq!(gate.phase(), GatePhase::RollingBack);
        gate.on_ipc_call(60, 2002, 0x30, b"second".to_vec(), 1_020)
            .unwrap();

        let rb = gate.complete_rollback_and_replay().unwrap();
        assert_eq!(rb.restored_generation.generation_epoch, 2);
        assert_eq!(rb.prior_capsule_bytes, env2_wire);
        assert_eq!(rb.replayed_calls.len(), 2);
        assert_eq!(rb.replayed_calls[0].call_id, 2001);
        assert_eq!(rb.replayed_calls[1].call_id, 2002);
        assert_eq!(gate.stats().total_queue_overflows, 0);
    }

    // ========================================================================
    // Scenario 10: SexNet Zero-Drop Sockets, WireGuard Monotonic Nonces & SSRF
    // ========================================================================

    #[test]
    fn e2e_10_sexnet_zero_drop_sockets_wg_nonces_and_ssrf_fail_closed() {
        let now_ms = 400_000;
        let state = make_sexnet_state(now_ms);
        let floors: Vec<WgNonceFloor> = state.wg_peers.iter().map(WgNonceFloor::from_peer).collect();
        let (_, wire) = export_net_state(&state, 1, now_ms).unwrap();

        // Clean hydrate preserves sockets & WG peers, prunes 1 expired DNS entry, keeps SSRF fail-closed.
        let mut hydrated = hydrate_net_state(&wire, now_ms + 100, &floors).unwrap();
        assert_eq!(hydrated.state.tcp_sockets.len(), 2);
        assert_eq!(hydrated.state.tcp_sockets[0].unread_bytes, b"HTTP/2 DATA FRAME");
        assert_eq!(hydrated.dns_entries_pruned, 1);
        assert_eq!(hydrated.state.dns_entries.len(), 1);
        assert!(hydrated.state.ssrf_policy.fail_closed);
        // Cloud metadata SSRF endpoint remains strictly blocked after hotswap.
        assert!(!hydrated.state.ssrf_policy.is_egress_allowed(NetEndpoint::new(
            NetIpAddr::V4([169, 254, 169, 254]),
            80,
        )));

        // WireGuard replay window rejects already-seen nonce 480 and accepts 481.
        let peer = &mut hydrated.state.wg_peers[0];
        assert!(matches!(
            peer.check_and_accept_rx_nonce(480),
            Err(NetError::WgReplayRejected { peer_id: 7, nonce: 480, .. })
        ));
        assert!(peer.check_and_accept_rx_nonce(481).is_ok());

        // Refuses WireGuard TX nonce regression against recorded floor.
        let higher_floor = vec![WgNonceFloor {
            peer_id: 7,
            min_session_epoch: 4,
            min_tx_nonce: 501,
            min_rx_nonce_max: 480,
        }];
        assert_eq!(
            hydrate_net_state(&wire, now_ms + 100, &higher_floor),
            Err(NetError::WgNonceRegression {
                peer_id: 7,
                direction: NonceDirection::Tx,
                preserved_nonce: 500,
                floor_nonce: 501,
            })
        );

        // Refuses SSRF fail-open downgrade at export time.
        let mut bad_ssrf = state;
        bad_ssrf.ssrf_policy.fail_closed = false;
        assert_eq!(
            export_net_state(&bad_ssrf, 2, now_ms),
            Err(NetError::SsrfFailOpenForbidden)
        );
    }

    // ========================================================================
    // Scenario 11: SexFiles Zero-Drop FDs, Byte-Range Locks & Idempotent WAL
    // ========================================================================

    #[test]
    fn e2e_11_sexfiles_zero_drop_fds_byte_locks_and_idempotent_wal_replay() {
        let state = make_sexfiles_state(8);
        let capsule = export_files_state(&state).unwrap();
        let hydrated = hydrate_files_state(&capsule).unwrap();

        assert_eq!(hydrated.open_fds.len(), 2);
        assert_eq!(hydrated.byte_locks.len(), 2);
        assert_eq!(hydrated.replayed_txn_count, 2);
        assert_eq!(hydrated.skipped_txn_count, 1);
        assert_eq!(hydrated.last_replayed_txn_id, 102);
        assert_eq!(
            hydrated.replayed_blocks.get(&801).map(Vec::as_slice),
            Some(b"dirty-page-101".as_slice())
        );

        // Re-hydrating after updating last_replayed_txn_id is idempotent (0 newly replayed).
        let cap2 = export_files_state(&hydrated).unwrap();
        let hydrated2 = hydrate_files_state(&cap2).unwrap();
        assert_eq!(hydrated2.replayed_txn_count, 0);
        assert_eq!(hydrated2.skipped_txn_count, 3);

        // Conflicting cross-PD exclusive byte-range lock is refused.
        let mut conflicting = state;
        conflicting.byte_locks.push(PreservedByteLock {
            inode_id: 5001,
            owner_pd: 99,
            start: 1024,
            len: 512,
            exclusive: false,
        });
        assert!(matches!(
            export_files_state(&conflicting),
            Err(FilesError::ByteLockConflict { inode_id: 5001, .. })
        ));
    }

    // ========================================================================
    // Scenario 12: Quiesce Budget Overrun (>= 4_000 us) Triggers Atomic Rollback
    // ========================================================================

    #[test]
    fn e2e_12_quiesce_budget_overrun_triggers_atomic_rollback_zero_reboot() {
        let initial_gen = 40;
        let next_gen = 41;
        let now_ms = 500_000;

        let mut backend = RealSevenServerBackend::new(initial_gen, now_ms);
        backend
            .quiesce_override_us
            .insert("sexnet".to_string(), DEFAULT_QUIESCE_BUDGET_US); // == 4_000 us violates < 4_000 us

        let mut coord = backend.build_coordinator(initial_gen);
        let tx = backend.build_full_wave_tx(12, next_gen);

        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                failure,
                rollback_order,
                rolled_back_count,
                reboot_required,
                total_dropped_clients,
                ..
            } => {
                assert_eq!(failed_server, "sexnet");
                assert!(!reboot_required);
                assert_eq!(total_dropped_clients, 0);
                assert_eq!(
                    failure,
                    HotswapFailure::QuiesceBudgetExceeded {
                        observed_us: DEFAULT_QUIESCE_BUDGET_US,
                        budget_us: DEFAULT_QUIESCE_BUDGET_US,
                    }
                );
                // Prior 3 servers (collar, sexfiles, sexdrive) roll back in exact reverse order.
                assert_eq!(rolled_back_count, 3);
                assert_eq!(rollback_order, vec!["collar", "sexfiles", "sexdrive"]);
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        for &srv in &SEVEN_SERVER_ORDER {
            let node = coord.server(srv).unwrap();
            assert_eq!(node.generation, initial_gen);
            assert!(!node.quiesced);
        }
        let _ = CanaryHealthProbe::default();
    }
}
