// SPDX-License-Identifier: GPL-3.0-only
//! Pure `tether.cfg` parser, agent table, and early-boot auto-connect state machine,
//! kept free of SexOS syscalls so it can be unit-tested on the host.

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::String;
use tether_proto::frame::DEFAULT_PORT;
use tether_proto::rpc::CapabilityMode;

/// Retry `tether.cfg` every 1s during early boot in case Tether launched before NVMe/`sexfiles` mounted `/data/tether`.
pub const CONFIG_RETRY_INTERVAL_TICKS: u64 = 1_000;
/// Stop retrying `tether.cfg` after 60s of Tether runtime if the user genuinely has no config file.
pub const CONFIG_RETRY_DEADLINE_TICKS: u64 = 60_000;
/// Delay between automatic reconnect attempts when disconnected.
pub const RECONNECT_INTERVAL_TICKS: u64 = 3_000;
/// Tear down a stalled TCP/DNS/pre-Wi-Fi `Connecting` socket after 6s so auto-reconnect retries.
pub const CONNECT_TIMEOUT_TICKS: u64 = 6_000;
/// Tear down a stalled post-TCP handshake stage (`WaitingHello` / `WaitingChallenge` / `WaitingAuthOk`) after 6s.
pub const HANDSHAKE_TIMEOUT_TICKS: u64 = 6_000;
/// Check `/data/tether/instance.gen` every 500ms so a superseded Tether exits cleanly.
pub const INSTANCE_CHECK_INTERVAL_TICKS: u64 = 500;

/// The agents the host bridge can run behind ACP (`tether/agent`): its own names, and
/// what the toolbar shows. Antigravity (Gemini), Claude and Codex all drive SexOS through
/// the bridge's MCP tools, gated by this app's capability tier and kill switch.
pub const AGENTS: [(&str, &str); 3] = [
    ("antigravity", "Antigravity"),
    ("claude", "Claude"),
    ("codex", "Codex"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnPhase {
    Disconnected,
    Connecting,
    WaitingHello,
    WaitingChallenge,
    WaitingAuthOk,
    Live,
}

impl ConnPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            ConnPhase::Disconnected => "disconnected",
            ConnPhase::Connecting => "connecting",
            ConnPhase::WaitingHello => "waiting_hello",
            ConnPhase::WaitingChallenge => "waiting_challenge",
            ConnPhase::WaitingAuthOk => "waiting_auth_ok",
            ConnPhase::Live => "live",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigLoadErr {
    Fs(u8),
    InvalidUtf8,
    EmptyHost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisconnectedAction {
    None,
    ConfigDeadlineExpired { elapsed_ms: u64, attempts: u32 },
    RetryConfig { attempt: u32 },
    Reconnect { elapsed_ms: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveTimeoutAction {
    None,
    SendPing,
    HeartbeatTimeout { elapsed_ms: u64 },
    PhaseTimeout { phase: ConnPhase, elapsed_ms: u64 },
}

/// Pure early-boot config-retry and auto-reconnect state machine.
pub struct AutoConnectState {
    pub config_pending: bool,
    pub config_retry_start_tick: u64,
    pub last_config_retry_tick: u64,
    pub config_retry_attempts: u32,
    pub cli_cap_override: Option<CapabilityMode>,
    pub cli_pin_override: Option<String>,
    pub auto_reconnect: bool,
    pub last_reconnect_tick: u64,
    pub phase: ConnPhase,
    pub phase_since_tick: u64,
    pub last_ping_tick: u64,
    pub last_rx_tick: u64,
}

impl AutoConnectState {
    pub fn new(
        now: u64,
        has_host: bool,
        has_cli_host: bool,
        cli_cap_override: Option<CapabilityMode>,
        cli_pin_override: Option<String>,
    ) -> Self {
        Self {
            // Keep retrying `tether.cfg` whenever we still have no host and no explicit CLI host.
            config_pending: !has_host && !has_cli_host,
            config_retry_start_tick: now,
            last_config_retry_tick: now,
            config_retry_attempts: 0,
            cli_cap_override,
            cli_pin_override,
            auto_reconnect: has_host,
            last_reconnect_tick: now,
            phase: ConnPhase::Disconnected,
            phase_since_tick: now,
            last_ping_tick: now,
            last_rx_tick: now,
        }
    }

    /// Never overwrite `tether.cfg` at startup with an empty host (e.g. when launched
    /// with flag-only CLI args like `--full` before `sexfiles` finishes mounting).
    pub fn should_save_startup_config(has_host: bool, has_cli_override: bool) -> bool {
        has_host && has_cli_override
    }

    pub fn on_config_loaded(&mut self, now: u64, has_host: bool) {
        if has_host {
            self.config_pending = false;
            self.auto_reconnect = true;
            self.last_reconnect_tick = now;
        }
    }

    pub fn on_manual_connect(&mut self, now: u64, has_host: bool) {
        self.config_pending = false;
        self.auto_reconnect = has_host;
        self.last_reconnect_tick = now;
    }

    pub fn on_phase_change(&mut self, now: u64, next: ConnPhase) {
        self.phase = next;
        self.phase_since_tick = now;
        match next {
            ConnPhase::Live => {
                self.last_rx_tick = now;
                self.last_ping_tick = now;
            }
            ConnPhase::Disconnected => {
                self.last_reconnect_tick = now;
            }
            _ => {}
        }
    }

    pub fn poll_disconnected(
        &mut self,
        now: u64,
        has_host: bool,
        kill_switch: bool,
    ) -> DisconnectedAction {
        if self.config_pending && !has_host {
            let elapsed = now.saturating_sub(self.config_retry_start_tick);
            if elapsed >= CONFIG_RETRY_DEADLINE_TICKS {
                self.config_pending = false;
                return DisconnectedAction::ConfigDeadlineExpired {
                    elapsed_ms: elapsed,
                    attempts: self.config_retry_attempts,
                };
            }
            if now.saturating_sub(self.last_config_retry_tick) >= CONFIG_RETRY_INTERVAL_TICKS {
                self.last_config_retry_tick = now;
                self.config_retry_attempts = self.config_retry_attempts.saturating_add(1);
                return DisconnectedAction::RetryConfig {
                    attempt: self.config_retry_attempts,
                };
            }
            return DisconnectedAction::None;
        }
        if self.auto_reconnect && has_host && !kill_switch {
            let elapsed = now.saturating_sub(self.last_reconnect_tick);
            if elapsed >= RECONNECT_INTERVAL_TICKS {
                self.last_reconnect_tick = now;
                return DisconnectedAction::Reconnect {
                    elapsed_ms: elapsed,
                };
            }
        }
        DisconnectedAction::None
    }

    pub fn poll_active_timeout(
        &mut self,
        now: u64,
        heartbeat_interval: u64,
        heartbeat_timeout: u64,
    ) -> ActiveTimeoutAction {
        if self.phase == ConnPhase::Live {
            let rx_elapsed = now.saturating_sub(self.last_rx_tick);
            if rx_elapsed >= heartbeat_timeout {
                return ActiveTimeoutAction::HeartbeatTimeout {
                    elapsed_ms: rx_elapsed,
                };
            }
            if now.saturating_sub(self.last_ping_tick) >= heartbeat_interval {
                self.last_ping_tick = now;
                return ActiveTimeoutAction::SendPing;
            }
            return ActiveTimeoutAction::None;
        }
        if self.phase != ConnPhase::Disconnected {
            let limit = if self.phase == ConnPhase::Connecting {
                CONNECT_TIMEOUT_TICKS
            } else {
                HANDSHAKE_TIMEOUT_TICKS
            };
            let elapsed = now.saturating_sub(self.phase_since_tick);
            if elapsed >= limit {
                return ActiveTimeoutAction::PhaseTimeout {
                    phase: self.phase,
                    elapsed_ms: elapsed,
                };
            }
        }
        ActiveTimeoutAction::None
    }
}

pub fn parse_config(text: &str) -> (String, u16, Option<String>, CapabilityMode, usize) {
    let mut host = String::new();
    let mut port = DEFAULT_PORT;
    let mut pin = None;
    let mut cap = CapabilityMode::Observe;
    let mut agent = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("host=") {
            let v = v.trim();
            if !v.is_empty() {
                host = String::from(v);
            }
        } else if let Some(v) = line.strip_prefix("port=") {
            if let Ok(p) = v.trim().parse::<u16>() {
                if p > 0 {
                    port = p;
                }
            }
        } else if let Some(v) = line.strip_prefix("pin=") {
            let v = v.trim();
            if !v.is_empty() {
                pin = Some(String::from(v));
            }
        } else if let Some(v) = line.strip_prefix("capability=") {
            if let Ok(c) = v.trim().parse::<u8>() {
                if let Some(mode) = CapabilityMode::from_u8(c) {
                    cap = mode;
                }
            }
        } else if let Some(v) = line.strip_prefix("agent=") {
            let v = v.trim();
            if let Some(idx) = AGENTS.iter().position(|(k, _)| *k == v) {
                agent = idx;
            }
        }
    }
    (host, port, pin, cap, agent)
}

/// The Mac's tether id in `tether.cfg` (`mac_id=`, learned from the bridge's Hello or a
/// search answer): a search takes only that computer's answer. Empty when none is saved.
pub fn parse_mac_id(text: &str) -> String {
    text.lines()
        .filter_map(|l| l.trim().strip_prefix("mac_id="))
        .map(str::trim)
        .find(|v| tether_proto::discovery::id_ok(v.as_bytes()))
        .map(String::from)
        .unwrap_or_default()
}

/// When to ask the network where the Mac went instead of dialing the saved address again:
/// after a dial failed, once per failed dial (`dials` counts dials since the last live link).
pub fn should_search(dials: u32, searched_at: u32) -> bool {
    dials >= 1 && searched_at != dials
}

/// Monotonic instance identity written to `/data/tether/instance.gen` on launch.
/// Combining an incremented generation counter with `boot_tick` uniquely identifies
/// each Tether launch even if two launches race on the same prior generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceToken {
    pub gen: u64,
    pub tick: u64,
}

impl InstanceToken {
    pub fn next_after(existing: Option<InstanceToken>, boot_tick: u64) -> Self {
        let prev_gen = existing.map(|t| t.gen).unwrap_or(0);
        Self {
            gen: prev_gen.saturating_add(1),
            tick: boot_tick,
        }
    }

    pub fn format(self) -> String {
        format!("gen={}\ntick={}\n", self.gen, self.tick)
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut gen = None;
        let mut tick = 0u64;
        for line in text.lines() {
            let line = line.trim();
            if let Some(v) = line.strip_prefix("gen=") {
                if let Ok(g) = v.trim().parse::<u64>() {
                    if g > 0 {
                        gen = Some(g);
                    }
                }
            } else if let Some(v) = line.strip_prefix("tick=") {
                if let Ok(t) = v.trim().parse::<u64>() {
                    tick = t;
                }
            }
        }
        gen.map(|g| Self { gen: g, tick })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingleInstanceAction {
    None,
    Claim,
    Check,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstanceCheckResult {
    Active,
    Superseded { active: InstanceToken },
}

/// Pure single-instance replace state machine.
/// Every new launch bumps `instance.gen`; any older instance polling `instance.gen`
/// sees `active != self.token`, disconnects cleanly, and exits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SingleInstanceState {
    pub token: InstanceToken,
    pub claimed: bool,
    pub last_check_tick: u64,
}

impl SingleInstanceState {
    pub fn claim(existing: Option<InstanceToken>, boot_tick: u64, write_ok: bool) -> Self {
        let token = InstanceToken::next_after(existing, boot_tick);
        Self {
            token,
            claimed: write_ok,
            last_check_tick: boot_tick,
        }
    }

    pub fn on_claimed(&mut self, token: InstanceToken, now: u64) {
        self.token = token;
        self.claimed = true;
        self.last_check_tick = now;
    }

    pub fn poll(&mut self, now: u64) -> SingleInstanceAction {
        if now.saturating_sub(self.last_check_tick) < INSTANCE_CHECK_INTERVAL_TICKS {
            return SingleInstanceAction::None;
        }
        self.last_check_tick = now;
        if !self.claimed {
            SingleInstanceAction::Claim
        } else {
            SingleInstanceAction::Check
        }
    }

    pub fn evaluate(&self, active_on_disk: Option<InstanceToken>) -> InstanceCheckResult {
        if !self.claimed {
            return InstanceCheckResult::Active;
        }
        match active_on_disk {
            Some(active) if active != self.token => InstanceCheckResult::Superseded { active },
            _ => InstanceCheckResult::Active,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_id_line_and_search_rule() {
        let cfg = "host=192.168.1.236\nport=7178\nmac_id=3f9c0a1b2c3d4e5f\n";
        assert_eq!(parse_mac_id(cfg), "3f9c0a1b2c3d4e5f");
        assert_eq!(parse_config(cfg).0, "192.168.1.236");
        assert_eq!(parse_mac_id("host=1.2.3.4\n"), "");
        assert_eq!(parse_mac_id("mac_id=Bad Id\n"), "");
        // First dial still running: no search. It failed: one search, then dial again.
        assert!(!should_search(0, 0));
        assert!(should_search(1, 0));
        assert!(!should_search(1, 1));
        assert!(should_search(2, 1));
    }

    #[test]
    fn parse_full_config() {
        let cfg = "host=192.168.1.42\nport=9443\npin=123456\ncapability=2\nagent=claude\n";
        let (host, port, pin, cap, agent) = parse_config(cfg);
        assert_eq!(host, "192.168.1.42");
        assert_eq!(port, 9443);
        assert_eq!(pin.as_deref(), Some("123456"));
        assert_eq!(cap, CapabilityMode::FullControl);
        assert_eq!(agent, 1);
        assert_eq!(AGENTS[agent].0, "claude");
    }

    #[test]
    fn parse_missing_fields_uses_defaults() {
        let (host, port, pin, cap, agent) = parse_config("");
        assert_eq!(host, "");
        assert_eq!(port, DEFAULT_PORT);
        assert_eq!(pin, None);
        assert_eq!(cap, CapabilityMode::Observe);
        assert_eq!(agent, 0);

        let (host, port, pin, cap, agent) = parse_config("host=10.0.0.5\nport=0\npin=\ncapability=99\nagent=unknown\n");
        assert_eq!(host, "10.0.0.5");
        assert_eq!(port, DEFAULT_PORT);
        assert_eq!(pin, None);
        assert_eq!(cap, CapabilityMode::Observe);
        assert_eq!(agent, 0);
    }

    #[test]
    fn parse_capability_modes() {
        assert_eq!(parse_config("capability=0").3, CapabilityMode::Observe);
        assert_eq!(parse_config("capability=1").3, CapabilityMode::Dev);
        assert_eq!(parse_config("capability=2").3, CapabilityMode::FullControl);
    }

    #[test]
    fn parse_all_agents() {
        let (_, _, _, _, idx) = parse_config("agent=antigravity\n");
        assert_eq!(idx, 0);
        assert_eq!(AGENTS[idx], ("antigravity", "Antigravity"));

        let (_, _, _, _, idx) = parse_config("agent=claude\n");
        assert_eq!(idx, 1);
        assert_eq!(AGENTS[idx], ("claude", "Claude"));

        let (_, _, _, _, idx) = parse_config("agent=codex\n");
        assert_eq!(idx, 2);
        assert_eq!(AGENTS[idx], ("codex", "Codex"));
    }

    #[test]
    fn parse_trims_whitespace_and_crlf() {
        let cfg = "  host= 192.168.64.1 \r\n  port = 7777\r\nport= 8123 \r\n pin= 654321 \r\n capability= 2 \r\n agent= codex \r\n";
        let (host, port, pin, cap, agent) = parse_config(cfg);
        assert_eq!(host, "192.168.64.1");
        assert_eq!(port, 8123);
        assert_eq!(pin.as_deref(), Some("654321"));
        assert_eq!(cap, CapabilityMode::FullControl);
        assert_eq!(agent, 2);
    }

    #[test]
    fn late_config_at_10s_and_late_wifi_at_15s_autoconnects() {
        // Boot at t=2ms: sexfiles not mounted yet, so host is empty.
        let mut ac = AutoConnectState::new(2, false, false, None, None);
        assert!(ac.config_pending);
        assert!(!ac.auto_reconnect);

        // Retries every 1s until t=10s when tether.cfg becomes readable.
        for sec in 1..10u64 {
            let t = 2 + sec * 1_000;
            assert_eq!(
                ac.poll_disconnected(t, false, false),
                DisconnectedAction::RetryConfig { attempt: sec as u32 }
            );
            // Still no host (empty/fs err): config_pending stays true.
            assert!(ac.config_pending);
        }

        // At t=10,002ms: config retry triggers and loads host.
        assert_eq!(
            ac.poll_disconnected(10_002, false, false),
            DisconnectedAction::RetryConfig { attempt: 10 }
        );
        ac.on_config_loaded(10_002, true);
        assert!(!ac.config_pending);
        assert!(ac.auto_reconnect);

        // App dials immediately at t=10,002ms, but Wi-Fi isn't up yet.
        ac.on_phase_change(10_002, ConnPhase::Connecting);
        // At t=15,500ms (still < 6s connect timeout): Wi-Fi DHCP finishes and TCP connects!
        assert_eq!(
            ac.poll_active_timeout(15_500, 10_000, 45_000),
            ActiveTimeoutAction::None
        );
        ac.on_phase_change(15_500, ConnPhase::WaitingHello);
        // At t=16,100ms (would have tripped old 6s timeout from 10,002ms!):
        // phase_since_tick reset on WaitingHello so handshake is NOT killed!
        assert_eq!(
            ac.poll_active_timeout(16_100, 10_000, 45_000),
            ActiveTimeoutAction::None
        );

        // Handshake completes at t=16,200ms.
        ac.on_phase_change(16_200, ConnPhase::Live);
        assert_eq!(ac.phase, ConnPhase::Live);
    }

    #[test]
    fn stalled_connect_times_out_and_retries_every_3s_until_wifi_up() {
        let mut ac = AutoConnectState::new(100, true, false, None, None);
        ac.on_phase_change(100, ConnPhase::Connecting);

        // At t=6,099ms: not timed out yet.
        assert_eq!(
            ac.poll_active_timeout(6_099, 10_000, 45_000),
            ActiveTimeoutAction::None
        );
        // At t=6,100ms: 6s connect timeout fires.
        assert_eq!(
            ac.poll_active_timeout(6_100, 10_000, 45_000),
            ActiveTimeoutAction::PhaseTimeout {
                phase: ConnPhase::Connecting,
                elapsed_ms: 6_000,
            }
        );
        ac.on_phase_change(6_100, ConnPhase::Disconnected);

        // Before 3s backoff: no reconnect yet.
        assert_eq!(ac.poll_disconnected(9_099, true, false), DisconnectedAction::None);
        // At 3s backoff (t=9,100ms): reconnect fires.
        assert_eq!(
            ac.poll_disconnected(9_100, true, false),
            DisconnectedAction::Reconnect { elapsed_ms: 3_000 }
        );
    }

    #[test]
    fn relative_config_deadline_works_after_60s_uptime() {
        // Tether restarted at t=120s uptime (past absolute 60s!).
        let mut ac = AutoConnectState::new(120_000, false, false, None, None);
        assert!(ac.config_pending);

        // At t=121s: must retry, NOT expire immediately.
        assert_eq!(
            ac.poll_disconnected(121_000, false, false),
            DisconnectedAction::RetryConfig { attempt: 1 }
        );
        assert!(ac.config_pending);

        // At t=180s (60s after Tether started): deadline expires cleanly.
        assert_eq!(
            ac.poll_disconnected(180_000, false, false),
            DisconnectedAction::ConfigDeadlineExpired {
                elapsed_ms: 60_000,
                attempts: 1,
            }
        );
        assert!(!ac.config_pending);
    }

    #[test]
    fn flag_only_cli_override_preserves_config_pending_and_does_not_wipe_cfg() {
        let ac = AutoConnectState::new(
            10,
            false,
            false,
            Some(CapabilityMode::FullControl),
            None,
        );
        assert!(ac.config_pending);
        assert!(!AutoConnectState::should_save_startup_config(false, true));
        assert!(AutoConnectState::should_save_startup_config(true, true));
        assert!(!AutoConnectState::should_save_startup_config(true, false));
    }

    #[test]
    fn kill_switch_pauses_and_resumes_auto_reconnect() {
        let mut ac = AutoConnectState::new(1_000, true, false, None, None);
        assert_eq!(ac.poll_disconnected(5_000, true, true), DisconnectedAction::None);
        assert_eq!(
            ac.poll_disconnected(5_000, true, false),
            DisconnectedAction::Reconnect { elapsed_ms: 4_000 }
        );
    }

    #[test]
    fn single_instance_first_launch_claims_gen1_and_second_supersedes_it() {
        // First launch: no instance.gen exists yet -> claims gen=1.
        let mut first = SingleInstanceState::claim(None, 1_000, true);
        assert!(first.claimed);
        assert_eq!(first.token, InstanceToken { gen: 1, tick: 1_000 });
        let disk_v1 = first.token.format();
        assert_eq!(InstanceToken::parse(&disk_v1), Some(first.token));

        // Before 500ms, poll does nothing; at 500ms, first checks and stays active.
        assert_eq!(first.poll(1_499), SingleInstanceAction::None);
        assert_eq!(first.poll(1_500), SingleInstanceAction::Check);
        assert_eq!(first.evaluate(InstanceToken::parse(&disk_v1)), InstanceCheckResult::Active);

        // Second launch at t=2_200ms reads gen=1 and bumps to gen=2.
        let mut second = SingleInstanceState::claim(InstanceToken::parse(&disk_v1), 2_200, true);
        assert!(second.claimed);
        assert_eq!(second.token, InstanceToken { gen: 2, tick: 2_200 });
        let disk_v2 = second.token.format();
        assert_eq!(InstanceToken::parse(&disk_v2), Some(second.token));

        // First launch polls at t=2_500ms, reads gen=2 != gen=1 -> Superseded!
        assert_eq!(first.poll(2_500), SingleInstanceAction::Check);
        assert_eq!(
            first.evaluate(InstanceToken::parse(&disk_v2)),
            InstanceCheckResult::Superseded {
                active: second.token,
            }
        );

        // Second launch polls at t=2_700ms, reads gen=2 == gen=2 -> stays Active!
        assert_eq!(second.poll(2_700), SingleInstanceAction::Check);
        assert_eq!(
            second.evaluate(InstanceToken::parse(&disk_v2)),
            InstanceCheckResult::Active
        );
    }

    #[test]
    fn single_instance_deferred_claim_after_early_boot_fs_mount() {
        // Early boot: sexfiles not mounted yet so initial write fails.
        let mut inst = SingleInstanceState::claim(None, 10, false);
        assert!(!inst.claimed);
        // Must not spuriously exit before claiming.
        assert_eq!(inst.evaluate(None), InstanceCheckResult::Active);
        assert_eq!(inst.poll(509), SingleInstanceAction::None);
        assert_eq!(inst.poll(510), SingleInstanceAction::Claim);

        // FS mounts with stale gen=4 from a previous boot; claim bumps to gen=5.
        let next = InstanceToken::next_after(InstanceToken::parse("gen=4\ntick=99999\n"), 510);
        assert_eq!(next, InstanceToken { gen: 5, tick: 510 });
        inst.on_claimed(next, 510);
        assert!(inst.claimed);
        assert_eq!(inst.poll(1_010), SingleInstanceAction::Check);
        assert_eq!(inst.evaluate(Some(next)), InstanceCheckResult::Active);
        // Transient unreadable file after claiming does not kill the active instance.
        assert_eq!(inst.evaluate(None), InstanceCheckResult::Active);
    }
}
