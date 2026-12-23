// SPDX-License-Identifier: GPL-3.0-only
//! Tether: dedicated native SexOS GUI app for Antigravity over ACP + multiplexed machine control.
//!
//! Launch from Spotlight or Spindle:
//!   `run +net tether [HOST[:PORT]] [PIN]`
//!
//! Connects to a host running `tether-bridge serve`, authenticates with a 6-digit pairing PIN
//! (stored in `shibari::Keeper`), runs an ACP client on `STREAM_ACP` for Antigravity chat,
//! diffs, waves, and permission approvals, and executes capability-gated SexOS RPCs on
//! `STREAM_RPC_START..`.

#![no_std]
#![no_main]

extern crate alloc;
mod config;
mod ui;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use config::{
    parse_config, parse_mac_id, should_search, ActiveTimeoutAction, AutoConnectState, ConfigLoadErr, ConnPhase,
    DisconnectedAction, InstanceCheckResult, InstanceToken, SingleInstanceAction,
    SingleInstanceState, AGENTS, CONFIG_RETRY_INTERVAL_TICKS, RECONNECT_INTERVAL_TICKS,
};
use sex_app::{files, launch, net, tray, Event, Window};
use shibari::{Keeper, Knot, Owner};
use tether_proto::acp::{
    acp_initialize, acp_permission_reply, acp_session_cancel, acp_session_new, acp_session_prompt,
    parse_acp_incoming, AcpIncoming,
};
use tether_proto::auth::{compute_auth_tag, fnv64_update, verify_auth_tag, FNV64_OFFSET};
use tether_proto::discovery as disc;
use tether_proto::link;
use tether_proto::frame::{
    Frame, FrameDecoder, FrameKind, DEFAULT_PORT, HEARTBEAT_PING, MAGIC,
};
use tether_proto::rpc::{
    decode_base64, json_escape, json_get_bool, json_get_str, json_get_u64, rpc_err_json,
    rpc_ok_json, CapabilityMode, RpcMethod,
};
use ui::{
    CenterTab, HitAction, LeftTab, PendingApproval, PendingWaveReview, SnapshotCard, TetherUi,
    WaveAgentCard,
};

const TRAY_ID: u8 = 0;
const MAX_READ_BYTES: usize = 256 * 1024;
const CONFIG_PATH: &[u8] = b"tether.cfg";
const CONFIG_FALLBACK_PATH: &[u8] = b"@/data/tether/tether.cfg";
const INSTANCE_PATH: &[u8] = b"instance.gen";
const INSTANCE_FALLBACK_PATH: &[u8] = b"@/data/tether/instance.gen";
/// Send a Ping every 10s so `sexnet`'s 30s smoltcp inactivity timeout never drops an idle link.
const HEARTBEAT_INTERVAL_TICKS: u64 = 10_000;
/// Tear down and reconnect if no frames arrive for 45s despite 10s pings.
const HEARTBEAT_TIMEOUT_TICKS: u64 = 45_000;
/// How long one search for the Mac listens, and how often it asks again meanwhile.
const SEARCH_MS: u64 = 5_000;
const SEARCH_ASK_MS: u64 = 1_000;

/// Asking the LAN where the Mac went (its address changed): a `FIND` broadcast on
/// `disc::DISCOVERY_PORT`, answered by `tether-bridge serve` with where it listens.
struct Search {
    sock: net::UdpSocket,
    until: u64,
    ask_at: u64,
}
/// Fast network poll cadence while connecting, streaming, or recently active.
const ACTIVE_POLL_MS: u64 = 40;
/// Relaxed poll cadence when idle (connected and quiet, or disconnected): keeps idle
/// syscalls under 100/s. It stays below the 500 ms single-instance check.
const IDLE_POLL_MS: u64 = 320;
/// Quiet duration before stepping down from `ACTIVE_POLL_MS` to `IDLE_POLL_MS`.
const IDLE_BACKOFF_AFTER_TICKS: u64 = 2_000;

enum StreamUploadKind {
    FsWrite {
        sexfs_path: Vec<u8>,
        display_path: String,
        offset: u64,
    },
    Hotswap {
        server: String,
        pd: u32,
        elf: Vec<u8>,
    },
}

struct PendingUpload {
    stream_id: u32,
    rpc_id: u64,
    expected_size: u64,
    expected_fnv: Option<u64>,
    received: u64,
    fnv: u64,
    failed: Option<String>,
    kind: StreamUploadKind,
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[tether.fatal] {}", info);
    sex_pdx::task_finish(1);
}

struct TetherApp {
    owner: Owner,
    host: String,
    port: u16,
    use_tls: bool,
    ac: AutoConnectState,
    instance: SingleInstanceState,
    superseded: bool,
    vault: Keeper,
    pin_knot: Option<Knot>,
    duplex: Option<net::Duplex>,
    decoder: FrameDecoder,
    rx_buf: Vec<u8>,
    uploads: Vec<PendingUpload>,
    last_activity_tick: u64,
    nonce: [u8; 32],
    capability: CapabilityMode,
    kill_switch: bool,
    agent_name: String,
    /// Which of `AGENTS` the bridge runs.
    agent: usize,
    session_id: String,
    next_acp_id: u64,
    left_tab: LeftTab,
    center_tab: CenterTab,
    waves: Vec<WaveAgentCard>,
    snapshots: Vec<SnapshotCard>,
    leases: Vec<String>,
    transcript: Vec<String>,
    console: Vec<String>,
    approval: Option<PendingApproval>,
    wave_review: Option<PendingWaveReview>,
    input: sex_app::RichTextInput,
    status_line: String,
    scroll_lines: usize,
    ui: TetherUi,
    /// The Mac's tether id (`mac_id=` in tether.cfg); empty until learned.
    mac_id: String,
    /// Dials since the link was last live, and the dial count the last search ran for.
    dials: u32,
    searched_at: u32,
    search: Option<Search>,
    /// The installer link (Whorl's tether to tether_host.py, port 7177: images and
    /// `update` arrive over it), from `/system/tether.link`, and when it was last read.
    installer: (link::Tone, String),
    installer_read_at: u64,
}

/// Between reads of the installer link's state.
const INSTALLER_READ_MS: u64 = 3_000;

impl TetherApp {
    fn new(
        owner: Owner,
        host: String,
        port: u16,
        initial_pin: Option<String>,
        ac: AutoConnectState,
        instance: SingleInstanceState,
    ) -> Self {
        let mut vault = Keeper::new(sex_pdx::get_ticks() ^ 0x7E74_E202_0001, 8);
        let pin_knot = initial_pin.and_then(|p| vault.tie(owner, "tether.pin", p.as_bytes()).ok());
        Self {
            owner,
            host,
            port,
            use_tls: false,
            ac,
            instance,
            superseded: false,
            vault,
            pin_knot,
            duplex: None,
            decoder: FrameDecoder::new(true),
            rx_buf: Vec::new(),
            uploads: Vec::new(),
            last_activity_tick: 0,
            nonce: [0u8; 32],
            capability: CapabilityMode::Observe,
            kill_switch: false,
            agent_name: String::from("Antigravity"),
            agent: 0,
            session_id: String::new(),
            next_acp_id: 1,
            left_tab: LeftTab::Waves,
            center_tab: CenterTab::Chat,
            waves: Vec::new(),
            snapshots: Vec::new(),
            leases: Vec::new(),
            transcript: Vec::new(),
            console: Vec::new(),
            approval: None,
            wave_review: None,
            input: {
                let mut f = sex_app::RichTextInput::new("", sex_app::TextMode::SingleLineProse)
                    .with_placeholder("Message Antigravity over ACP, or /connect HOST PIN | /help")
                    .with_max_bytes(512);
                f.focused = true;
                f
            },
            status_line: String::from("Disconnected. Type /connect HOST[:PORT] [PIN] or click the host pill."),
            scroll_lines: 0,
            ui: TetherUi::new(),
            mac_id: String::new(),
            dials: 0,
            searched_at: 0,
            search: None,
            installer: link::describe(None, 0),
            installer_read_at: 0,
        }
    }

    fn set_pin(&mut self, pin: &str) {
        if let Some(old) = self.pin_knot.take() {
            let _ = self.vault.untie(self.owner, old);
        }
        self.pin_knot = self.vault.tie(self.owner, "tether.pin", pin.as_bytes()).ok();
    }

    fn current_pin(&self) -> String {
        let Some(k) = self.pin_knot else {
            return String::new();
        };
        self.vault
            .with(self.owner, k, |secret| String::from_utf8_lossy(secret).into_owned())
            .unwrap_or_default()
    }

    fn save_config(&self, window: &mut Window) {
        let pin = self.current_pin();
        let mut data = format!(
            "host={}\nport={}\npin={}\ncapability={}\nagent={}\n",
            self.host, self.port, pin, self.capability as u8, AGENTS[self.agent].0
        );
        if !self.mac_id.is_empty() {
            data.push_str(&format!("mac_id={}\n", self.mac_id));
        }
        let _ = files::write(window, CONFIG_PATH, data.as_bytes());
        let _ = files::sync(window);
    }

    fn push_chat(&mut self, line: impl Into<String>) {
        self.transcript.push(line.into());
        if self.transcript.len() > 400 {
            let drain = self.transcript.len() - 400;
            self.transcript.drain(..drain);
        }
    }

    fn push_console(&mut self, line: impl Into<String>) {
        let s = line.into();
        sex_pdx::serial_record!("[tether.app] {}", s);
        self.console.push(s);
        if self.console.len() > 300 {
            let drain = self.console.len() - 300;
            self.console.drain(..drain);
        }
    }

    /// Reads `/system/tether.link` every `INSTALLER_READ_MS`; true when what the window
    /// and tray say about the installer link changed.
    fn poll_installer(&mut self, window: &mut Window) -> bool {
        let now = sex_pdx::get_ticks();
        if self.installer_read_at != 0 && now.saturating_sub(self.installer_read_at) < INSTALLER_READ_MS {
            return false;
        }
        self.installer_read_at = now.max(1);
        let mut buf = [0u8; link::RECORD_BYTES];
        let n = files::read(window, sex_pdx::fs::TETHER_LINK_SPELLED, &mut buf).unwrap_or(0);
        let seen = link::describe(link::parse(&buf[..n]).as_ref(), now);
        if seen == self.installer {
            return false;
        }
        sex_pdx::serial_record!("[tether.installer] {}", seen.1);
        self.installer = seen;
        self.update_tray();
        true
    }

    fn update_tray(&self) {
        let (label, color, tip): (&[u8], u32, &[u8]) = if self.kill_switch {
            (b"TH!", 0x00F8_7171, b"Tether: KILL SWITCH ACTIVE")
        } else if self.ac.phase == ConnPhase::Live {
            match self.capability {
                CapabilityMode::Observe => (b"TTH", 0x0038_BDF8, b"Tether: Connected (Observe)"),
                CapabilityMode::Dev => (b"TH*", 0x00F5_B971, b"Tether: Connected (Dev)"),
                CapabilityMode::FullControl => (b"TH+", 0x004A_DE80, b"Tether: AGENT FULL CONTROL"),
            }
        } else {
            (b"TTH", 0x0094_A3B8, b"Tether: Disconnected")
        };
        // The tray's tip says both links: this app's and the installer link.
        let tip = format!("{} · {}", core::str::from_utf8(tip).unwrap_or("Tether"), self.installer.1);
        let _ = tray::add(TRAY_ID, label, color, tip.as_bytes(), &[b"Kill Switch", b"Disconnect"]);
    }

    fn connect(&mut self, window: &mut Window) {
        self.disconnect(window);
        if self.host.is_empty() {
            self.status_line = String::from("No host configured. Type /connect 192.168.1.20 [PIN]");
            return;
        }
        let now = sex_pdx::get_ticks();
        let mut first = Vec::new();
        first.extend_from_slice(&MAGIC);
        let hello = format!(
            "{{\"role\":\"sexos-tether\",\"version\":{},\"capability\":{},\"instance_gen\":{}}}",
            tether_proto::frame::PROTOCOL_VERSION,
            self.capability as u8,
            self.instance.token.gen
        );
        Frame::control(FrameKind::Hello, hello.into_bytes()).encode(&mut first);

        sex_pdx::serial_record!(
            "[tether.autoconnect] event=dial host={} port={} tls={} tick={}",
            self.host,
            self.port,
            self.use_tls as u8,
            now
        );
        self.dials = self.dials.saturating_add(1);
        match net::Duplex::start(window, &self.host, self.port, self.use_tls, first) {
            Ok(d) => {
                self.duplex = Some(d);
                self.decoder = FrameDecoder::new(true);
                self.rx_buf.clear();
                self.ac.on_phase_change(now, ConnPhase::Connecting);
                self.status_line = format!("Connecting to {}:{}...", self.host, self.port);
                self.push_console(format!("Dialing {}:{} (tls={})", self.host, self.port, self.use_tls));
            }
            Err(e) => {
                sex_pdx::serial_record!(
                    "[tether.autoconnect] event=dial_err err={:?} host={} port={} tick={}",
                    e,
                    self.host,
                    self.port,
                    now
                );
                self.status_line = String::from("Connect failed (launch Tether with +net grant).");
                self.push_console(format!("Duplex::start failed: {:?}", e));
                self.push_chat("[err] Network grant unavailable. Launch from Spotlight or `run +net tether`.");
            }
        }
        self.update_tray();
    }

    fn disconnect(&mut self, window: &mut Window) {
        if let Some(mut d) = self.duplex.take() {
            d.close(window);
        }
        self.ac.on_phase_change(sex_pdx::get_ticks(), ConnPhase::Disconnected);
        self.decoder.clear();
        self.rx_buf.clear();
        self.uploads.clear();
        self.session_id.clear();
        self.approval = None;
        self.status_line = String::from("Disconnected.");
        self.update_tray();
    }

    fn send_frame(&mut self, window: &mut Window, frame: Frame) {
        if let Some(d) = self.duplex.as_mut() {
            if d.ready() {
                if !matches!(frame.kind, FrameKind::Heartbeat) {
                    self.last_activity_tick = sex_pdx::get_ticks();
                }
                if d.send(window, &frame.to_bytes()).is_err() {
                    self.push_console("Send failed; closing Tether connection.");
                    self.disconnect(window);
                }
            }
        }
    }

    fn send_acp(&mut self, window: &mut Window, json: String) {
        self.send_frame(window, Frame::acp(json.as_bytes()));
    }

    fn cycle_capability(&mut self, window: &mut Window) {
        self.capability = self.capability.next();
        self.status_line = format!("Capability tier -> {}", self.capability.label());
        self.push_console(format!("Capability changed to {}", self.capability.label()));
        self.save_config(window);
        if self.ac.phase == ConnPhase::Live {
            self.send_frame(
                window,
                Frame::control(FrameKind::CapabilitySync, vec![self.capability as u8]),
            );
        }
        self.update_tray();
    }

    /// The `console` RPC: one line for the system console (Whorl), through Files' console
    /// desk, as the Spindle tether would type it. Files refuses lines that write disks or
    /// boot entries (`console_relay::remote_refused`); this checks first to say why.
    /// Waits for the line to end (`timeout_ms`, default 120 s, at most 300 s) and answers
    /// with its exit code and output.
    fn console_line(&mut self, id: u64, req_json: &str) -> String {
        use sex_pdx::console_relay as c;
        let line = json_get_str(req_json, "line").unwrap_or_default();
        let line = line.trim();
        if line.is_empty() { return rpc_err_json(id, "bad_request", "console needs a line"); }
        if c::remote_refused(line.as_bytes()) {
            self.push_console(format!("[console] refused from the tether: {}", line));
            return rpc_err_json(id, "console_refused", "This writes disks or boot entries: type it at the machine.");
        }
        let timeout = json_get_u64(req_json, "timeout_ms").unwrap_or(120_000).clamp(1_000, 300_000);
        self.push_console(format!("[console] {}", line));
        match files::direct::relay::console_ask_at(0, line.as_bytes()) {
            Ok(()) => {}
            Err(sex_pdx::fs::PENDING) => return rpc_err_json(id, "console_busy", "The system console is running another line; try again."),
            Err(sex_pdx::fs::DENIED) => return rpc_err_json(id, "console_refused", "Files refused this line from the Tether."),
            Err(e) => return rpc_err_json(id, "console_error", &format!("console desk: {:?}", e)),
        }
        let start = sex_pdx::get_ticks();
        let mut out: Vec<u8> = Vec::new();
        let mut picked = false;
        loop {
            let (state, code, bytes) = match files::direct::relay::console_take_at(0) {
                Ok(t) => t,
                Err(e) => return rpc_err_json(id, "console_error", &format!("console desk: {:?}", e)),
            };
            if out.len() < MAX_READ_BYTES { out.extend_from_slice(&bytes[..bytes.len().min(MAX_READ_BYTES - out.len())]); }
            match state {
                c::RUNNING => picked = true,
                c::ENDED => {
                    let text = String::from_utf8_lossy(&out).into_owned();
                    sex_pdx::serial_record!("[tether.console.done] code={} bytes={}", code, out.len());
                    return rpc_ok_json(id, &format!("{{\"code\":{},\"output\":\"{}\"}}", code, json_escape(&text)));
                }
                // Nothing of ours on the desk any more: it ended and was collected, or went stale.
                c::NONE if picked => {
                    let text = String::from_utf8_lossy(&out).into_owned();
                    return rpc_ok_json(id, &format!("{{\"code\":0,\"output\":\"{}\"}}", json_escape(&text)));
                }
                _ => {}
            }
            let waited = sex_pdx::get_ticks().saturating_sub(start);
            if !picked && waited > 15_000 {
                return rpc_err_json(id, "console_unavailable", "The system console (Whorl) did not pick the line up. Is it running? Super+Enter opens it.");
            }
            if waited > timeout {
                let text = String::from_utf8_lossy(&out).into_owned();
                return rpc_ok_json(id, &format!("{{\"code\":null,\"still_running\":true,\"output\":\"{}\"}}", json_escape(&text)));
            }
            // Ask Files again in 25 ms, sleeping instead of spinning sys_yield().
            let before = sex_pdx::get_ticks();
            if sex_pdx::sys_wait_self_ticks(25).is_err() || sex_pdx::get_ticks() == before {
                sex_pdx::sys_yield();
            }
        }
    }

    /// Asks the bridge for the chosen agent, then opens an ACP session with it.
    fn start_agent(&mut self, window: &mut Window) {
        let id = self.next_acp_id;
        self.next_acp_id += 1;
        self.send_acp(window, format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"tether/agent\",\"params\":{{\"agent\":\"{}\"}}}}", id, AGENTS[self.agent].0));
        self.agent_name = String::from(AGENTS[self.agent].1);
        self.session_id.clear();
        let id = self.next_acp_id;
        self.next_acp_id += 1;
        self.send_acp(window, acp_initialize(id, "SexOS Tether", "0.1.0"));
    }

    fn select_agent(&mut self, window: &mut Window, which: usize) {
        self.agent = which % AGENTS.len();
        self.status_line = format!("Agent -> {}", AGENTS[self.agent].1);
        self.push_chat(format!("Switching to {}...", AGENTS[self.agent].1));
        self.save_config(window);
        if self.ac.phase == ConnPhase::Live { self.start_agent(window); } else { self.agent_name = String::from(AGENTS[self.agent].1); }
    }

    fn toggle_kill_switch(&mut self, window: &mut Window) {
        self.kill_switch = !self.kill_switch;
        if self.kill_switch {
            self.approval = None;
            self.leases.clear();
            self.status_line = String::from("KILL SWITCH ACTIVE — all remote RPCs & leases halted.");
            self.push_chat("[kill] Hardware kill switch activated. All agent actions paused.");
        } else {
            self.status_line = String::from("Kill switch released.");
            self.push_chat("[kill] Kill switch released.");
        }
        if self.ac.phase == ConnPhase::Live {
            self.send_frame(
                window,
                Frame::control(FrameKind::KillSwitch, vec![self.kill_switch as u8]),
            );
        }
        self.update_tray();
    }

    fn create_snapshot(&mut self, label: &str) -> String {
        let id = format!("snap-{}", self.snapshots.len() + 1);
        let ticks = sex_pdx::get_ticks();
        self.snapshots.push(SnapshotCard {
            id: id.clone(),
            label: String::from(label),
            ticks,
        });
        self.push_console(format!("Snapshot created: {} ({})", id, label));
        id
    }

    fn check_instance_now(&mut self, window: &mut Window, now: u64) -> bool {
        if self.superseded || !self.instance.claimed {
            return self.superseded;
        }
        let active = read_instance_token(window);
        if let InstanceCheckResult::Superseded { active } = self.instance.evaluate(active) {
            sex_pdx::serial_record!(
                "[tether.instance] event=superseded mine={}:{} active={}:{} tick={}",
                self.instance.token.gen,
                self.instance.token.tick,
                active.gen,
                active.tick,
                now
            );
            self.superseded = true;
            self.disconnect(window);
            let _ = tray::remove(TRAY_ID);
            return true;
        }
        false
    }

    fn poll_instance(&mut self, window: &mut Window) -> bool {
        if self.superseded {
            return true;
        }
        let now = sex_pdx::get_ticks();
        match self.instance.poll(now) {
            SingleInstanceAction::None => false,
            SingleInstanceAction::Claim => {
                let existing = read_instance_token(window);
                let token = InstanceToken::next_after(existing, now);
                if write_instance_token(window, token) {
                    self.instance.on_claimed(token, now);
                    sex_pdx::serial_record!(
                        "[tether.instance] event=claimed gen={} tick={} deferred=1",
                        token.gen,
                        token.tick
                    );
                }
                false
            }
            SingleInstanceAction::Check => self.check_instance_now(window, now),
        }
    }

    /// Starts a search for the Mac; false if no UDP socket could be had (dial instead).
    fn start_search(&mut self, window: &mut Window) -> bool {
        self.searched_at = self.dials;
        let now = sex_pdx::get_ticks();
        match net::UdpSocket::bind(window, 0) {
            Ok(sock) => {
                sex_pdx::serial_record!("[tether.autoconnect] event=search dials={} id={} tick={}", self.dials, !self.mac_id.is_empty() as u8, now);
                self.status_line = format!("{}:{} is not answering; looking for the Mac on this network...", self.host, self.port);
                self.search = Some(Search { sock, until: now + SEARCH_MS, ask_at: 0 });
                true
            }
            Err(e) => {
                sex_pdx::serial_record!("[tether.autoconnect] event=search_err err={:?} tick={}", e, now);
                false
            }
        }
    }

    /// One step of a running search: ask, read the answers, and when the Mac answered
    /// (or time is up) dial. True when something changed on screen.
    fn poll_search(&mut self, window: &mut Window) -> bool {
        let now = sex_pdx::get_ticks();
        let Some(s) = self.search.as_mut() else { return false };
        if now >= s.ask_at {
            let mut line = [0u8; disc::LINE_MAX];
            let n = disc::write_find(disc::SVC_APP, &mut line);
            let _ = s.sock.send_to(window, &line[..n], &net::IpAddr::V4([255, 255, 255, 255]), disc::DISCOVERY_PORT);
            s.ask_at = now + SEARCH_ASK_MS;
        }
        let mut found: Option<([u8; 4], u16, String, String)> = None;
        let mut buf = [0u8; disc::LINE_MAX];
        while let Ok(Some((n, from, _))) = s.sock.recv_from(window, &mut buf) {
            let net::IpAddr::V4(ip) = from else { continue };
            let Some(h) = disc::parse_here(&buf[..n]) else { continue };
            if disc::accept(&h, disc::SVC_APP, self.mac_id.as_bytes(), self.host.as_bytes()) {
                found = Some((ip, h.port, String::from_utf8_lossy(h.id).into_owned(), String::from_utf8_lossy(h.name).into_owned()));
                break;
            }
        }
        if found.is_none() && now < s.until {
            return false;
        }
        if let Some(s) = self.search.take() {
            s.sock.close(window);
        }
        match found {
            Some((ip, port, id, name)) => {
                let mut t = [0u8; 16];
                let k = disc::write_ipv4(ip, &mut t);
                let addr = String::from(core::str::from_utf8(&t[..k]).unwrap_or(""));
                let moved = addr != self.host || port != self.port;
                sex_pdx::serial_record!("[tether.autoconnect] event=found ip={} port={} moved={} name={} tick={}", addr, port, moved as u8, name, now);
                if moved {
                    self.push_console(format!("Found {} at {}:{} (was {}:{}); connecting there.", name, addr, port, self.host, self.port));
                    self.host = addr;
                    self.port = port;
                }
                let id_changed = self.mac_id != id;
                self.mac_id = id;
                if moved || id_changed {
                    self.save_config(window);
                }
            }
            None => {
                sex_pdx::serial_record!("[tether.autoconnect] event=search_none tick={}", now);
            }
        }
        self.connect(window);
        true
    }

    /// How long the main loop may wait for a window event before the next network or
    /// timer check: 40 ms while connecting, uploading or recently active, 320 ms when
    /// quiet, less when a config retry or reconnect is due sooner.
    fn idle_wait_ms(&self) -> u64 {
        let now = sex_pdx::get_ticks();
        // A search for the Mac asks and listens on its own short clock.
        if self.search.is_some() {
            return ACTIVE_POLL_MS;
        }
        if self.duplex.is_none() {
            let mut wait = IDLE_POLL_MS;
            if self.ac.config_pending && self.host.is_empty() {
                let since = now.saturating_sub(self.ac.last_config_retry_tick);
                wait = wait.min(CONFIG_RETRY_INTERVAL_TICKS.saturating_sub(since));
            } else if self.ac.auto_reconnect && !self.host.is_empty() && !self.kill_switch {
                let since = now.saturating_sub(self.ac.last_reconnect_tick);
                wait = wait.min(RECONNECT_INTERVAL_TICKS.saturating_sub(since));
            }
            return wait;
        }
        if self.ac.phase != ConnPhase::Live || !self.uploads.is_empty() {
            return ACTIVE_POLL_MS;
        }
        let quiet = now.saturating_sub(self.last_activity_tick);
        if quiet < IDLE_BACKOFF_AFTER_TICKS { ACTIVE_POLL_MS } else { IDLE_POLL_MS }
    }

    fn poll_network(&mut self, window: &mut Window) -> bool {
        if self.poll_instance(window) {
            return false;
        }
        if self.search.is_some() {
            return self.poll_search(window);
        }
        let Some(d) = self.duplex.as_mut() else {
            let now = sex_pdx::get_ticks();
            match self.ac.poll_disconnected(now, !self.host.is_empty(), self.kill_switch) {
                DisconnectedAction::ConfigDeadlineExpired { elapsed_ms, attempts } => {
                    sex_pdx::serial_record!(
                        "[tether.autoconnect] event=config_deadline elapsed_ms={} attempts={} tick={}",
                        elapsed_ms,
                        attempts,
                        now
                    );
                    return false;
                }
                DisconnectedAction::RetryConfig { attempt } => {
                    match load_config(window) {
                        Ok((host, port, pin, cap, agent)) => {
                            self.host = host;
                            self.port = port;
                            let effective_pin = self.ac.cli_pin_override.take().or(pin);
                            if let Some(p) = effective_pin {
                                self.set_pin(&p);
                            }
                            let had_cli_cap = self.ac.cli_cap_override.is_some();
                            self.capability = self.ac.cli_cap_override.take().unwrap_or(cap);
                            self.agent = agent;
                            self.agent_name = String::from(AGENTS[self.agent].1);
                            self.ac.on_config_loaded(now, !self.host.is_empty());
                            self.mac_id = read_mac_id(window);
                            sex_pdx::serial_record!(
                                "[tether.autoconnect] event=config_loaded attempt={} host={} port={} pin={} cap={} agent={} tick={}",
                                attempt,
                                self.host,
                                self.port,
                                self.pin_knot.is_some() as u8,
                                self.capability.label(),
                                AGENTS[self.agent].0,
                                now
                            );
                            self.push_console(format!(
                                "Loaded deferred tether.cfg (host={}:{}, cap={}, agent={})",
                                self.host,
                                self.port,
                                self.capability.label(),
                                AGENTS[self.agent].0
                            ));
                            if had_cli_cap {
                                self.save_config(window);
                            }
                            self.update_tray();
                            if !self.host.is_empty() {
                                self.connect(window);
                            }
                            return true;
                        }
                        Err(err) => {
                            if attempt == 1 || attempt % 5 == 0 {
                                match err {
                                    ConfigLoadErr::Fs(code) => sex_pdx::serial_record!(
                                        "[tether.autoconnect] event=config_retry attempt={} err=fs:{} tick={}",
                                        attempt,
                                        code,
                                        now
                                    ),
                                    ConfigLoadErr::InvalidUtf8 => sex_pdx::serial_record!(
                                        "[tether.autoconnect] event=config_retry attempt={} err=utf8 tick={}",
                                        attempt,
                                        now
                                    ),
                                    ConfigLoadErr::EmptyHost => sex_pdx::serial_record!(
                                        "[tether.autoconnect] event=config_retry attempt={} err=empty_host tick={}",
                                        attempt,
                                        now
                                    ),
                                }
                            }
                            return false;
                        }
                    }
                }
                DisconnectedAction::Reconnect { elapsed_ms } => {
                    sex_pdx::serial_record!(
                        "[tether.autoconnect] event=reconnect_due host={} port={} elapsed_ms={} tick={}",
                        self.host,
                        self.port,
                        elapsed_ms,
                        now
                    );
                    // The saved address stopped answering: the Mac may have a new one.
                    if should_search(self.dials, self.searched_at) && self.start_search(window) {
                        return true;
                    }
                    self.connect(window);
                    return true;
                }
                DisconnectedAction::None => return false,
            }
        };
        let mut changed = false;
        let stage_before = d.stage();
        match d.poll(window, &mut self.rx_buf) {
            Ok(activity) => {
                let stage_now = d.stage();
                if self.ac.phase == ConnPhase::Connecting && d.ready() {
                    let now = sex_pdx::get_ticks();
                    self.ac.on_phase_change(now, ConnPhase::WaitingHello);
                    sex_pdx::serial_record!(
                        "[tether.autoconnect] event=phase from=connecting to=waiting_hello stage={} tick={}",
                        stage_now,
                        now
                    );
                    self.status_line = String::from("Connected; handshaking with tether-bridge...");
                    changed = true;
                }
                if !self.rx_buf.is_empty() {
                    let data = core::mem::take(&mut self.rx_buf);
                    if self.decoder.push(&data).is_err() {
                        self.push_console("Protocol buffer overflow; disconnecting.");
                        self.disconnect(window);
                        return true;
                    }
                    loop {
                        match self.decoder.next_frame() {
                            Ok(Some(frame)) => {
                                let now = sex_pdx::get_ticks();
                                self.ac.last_rx_tick = now;
                                if !matches!(frame.kind, FrameKind::Heartbeat) {
                                    self.last_activity_tick = now;
                                }
                                self.handle_frame(window, frame);
                                changed = true;
                                if self.ac.phase == ConnPhase::Disconnected {
                                    return true;
                                }
                            }
                            Ok(None) => break,
                            Err(e) => {
                                self.push_console(format!("Decode error: {:?}", e));
                                self.disconnect(window);
                                return true;
                            }
                        }
                    }
                }
                let now = sex_pdx::get_ticks();
                match self.ac.poll_active_timeout(now, HEARTBEAT_INTERVAL_TICKS, HEARTBEAT_TIMEOUT_TICKS) {
                    ActiveTimeoutAction::HeartbeatTimeout { elapsed_ms } => {
                        sex_pdx::serial_record!(
                            "[tether.autoconnect] event=heartbeat_timeout elapsed_ms={} tick={}",
                            elapsed_ms,
                            now
                        );
                        self.push_console("Heartbeat timeout (45s idle); reconnecting.");
                        self.disconnect(window);
                        return true;
                    }
                    ActiveTimeoutAction::SendPing => {
                        self.send_frame(window, Frame::heartbeat_ping(now));
                    }
                    ActiveTimeoutAction::PhaseTimeout { phase, elapsed_ms } => {
                        let stage = self.duplex.as_ref().map(|d| d.stage()).unwrap_or("none");
                        sex_pdx::serial_record!(
                            "[tether.autoconnect] event=timeout phase={} stage={} elapsed_ms={} tick={}",
                            phase.as_str(),
                            stage,
                            elapsed_ms,
                            now
                        );
                        self.push_console(format!(
                            "Connect/handshake timeout ({} stage={}); retrying.",
                            phase.as_str(),
                            stage
                        ));
                        self.disconnect(window);
                        return true;
                    }
                    ActiveTimeoutAction::None => {}
                }
                changed || activity
            }
            Err(e) => {
                let now = sex_pdx::get_ticks();
                sex_pdx::serial_record!(
                    "[tether.autoconnect] event=poll_err err={:?} phase={} stage={} tick={}",
                    e,
                    self.ac.phase.as_str(),
                    stage_before,
                    now
                );
                if self.check_instance_now(window, now) {
                    return false;
                }
                self.push_console(format!("Connection closed by host ({:?}).", e));
                self.disconnect(window);
                true
            }
        }
    }

    fn handle_frame(&mut self, window: &mut Window, frame: Frame) {
        match frame.kind {
            FrameKind::Hello => {
                let now = sex_pdx::get_ticks();
                self.ac.on_phase_change(now, ConnPhase::WaitingChallenge);
                // The bridge's id: kept, so a search finds this computer and no other.
                if let Some(id) = core::str::from_utf8(&frame.payload).ok().and_then(|j| json_get_str(j, "mac_id")) {
                    if disc::id_ok(id.as_bytes()) && id != self.mac_id {
                        self.mac_id = id;
                        self.save_config(window);
                    }
                }
                self.push_console("Host Hello received.");
            }
            FrameKind::AuthChallenge => {
                if frame.payload.len() == 32 {
                    self.nonce.copy_from_slice(&frame.payload);
                    let pin = self.current_pin();
                    let tag = compute_auth_tag(&pin, &self.nonce, b"sexos-client");
                    self.ac.on_phase_change(sex_pdx::get_ticks(), ConnPhase::WaitingAuthOk);
                    self.send_frame(window, Frame::control(FrameKind::AuthResponse, tag.to_vec()));
                } else {
                    self.disconnect(window);
                }
            }
            FrameKind::AuthOk => {
                if frame.payload.len() == 32 {
                    let mut host_tag = [0u8; 32];
                    host_tag.copy_from_slice(&frame.payload);
                    let pin = self.current_pin();
                    if !verify_auth_tag(&pin, &self.nonce, b"host-bridge", &host_tag) {
                        self.push_chat("[err] Host mutual authentication failed!");
                        self.disconnect(window);
                        return;
                    }
                }
                let now = sex_pdx::get_ticks();
                self.ac.on_phase_change(now, ConnPhase::Live);
                self.dials = 0;
                self.searched_at = 0;
                sex_pdx::serial_record!(
                    "[tether.autoconnect] event=live host={} port={} cap={} agent={} tick={}",
                    self.host,
                    self.port,
                    self.capability.label(),
                    AGENTS[self.agent].0,
                    now
                );
                self.status_line = format!("Paired & live with {}:{}", self.host, self.port);
                self.push_console(format!("Authenticated! Initializing {} ACP session...", AGENTS[self.agent].1));
                self.update_tray();
                self.start_agent(window);
            }
            FrameKind::AuthErr => {
                let msg = String::from_utf8_lossy(&frame.payload).into_owned();
                sex_pdx::serial_record!(
                    "[tether.autoconnect] event=auth_err msg={} tick={}",
                    msg,
                    sex_pdx::get_ticks()
                );
                self.push_chat(format!("[err] Pairing rejected: {}", msg));
                self.disconnect(window);
            }
            FrameKind::AcpJson => {
                let text = String::from_utf8_lossy(&frame.payload).into_owned();
                self.handle_acp(window, &text);
            }
            FrameKind::RpcRequest => {
                let req = String::from_utf8_lossy(&frame.payload).into_owned();
                self.handle_rpc(window, frame.stream_id, &req);
            }
            FrameKind::RpcStreamChunk => {
                self.handle_rpc_stream_chunk(window, frame.stream_id, &frame.payload);
            }
            FrameKind::RpcStreamEnd => {
                self.handle_rpc_stream_end(window, frame.stream_id);
            }
            FrameKind::Cancel => {
                self.uploads.retain(|u| u.stream_id != frame.stream_id);
            }
            FrameKind::WaveEvent => {
                let raw = String::from_utf8_lossy(&frame.payload).into_owned();
                let name = json_get_str(&raw, "name").unwrap_or_else(|| String::from("Subagent"));
                let role = json_get_str(&raw, "role").unwrap_or_else(|| String::from("Worker"));
                let status = json_get_str(&raw, "status").unwrap_or_else(|| String::from("running"));
                if let Some(card) = self.waves.iter_mut().find(|w| w.name == name) {
                    card.status = status;
                } else {
                    self.waves.push(WaveAgentCard { name, role, status });
                }
            }
            FrameKind::SnapshotEvent => {
                let raw = String::from_utf8_lossy(&frame.payload).into_owned();
                let label = json_get_str(&raw, "label").unwrap_or_else(|| String::from("host-checkpoint"));
                let _ = self.create_snapshot(&label);
            }
            FrameKind::Heartbeat => {
                // Only reply to Ping; never echo Pong (prevents infinite ping-pong loop).
                if frame.payload.first() == Some(&HEARTBEAT_PING) {
                    self.send_frame(window, Frame::heartbeat_pong(&frame.payload));
                }
            }
            _ => {}
        }
    }

    fn handle_rpc_stream_chunk(&mut self, window: &mut Window, stream_id: u32, payload: &[u8]) {
        let Some(upload) = self.uploads.iter_mut().find(|u| u.stream_id == stream_id) else {
            return;
        };
        if upload.failed.is_some() {
            return;
        }
        upload.fnv = fnv64_update(upload.fnv, payload);
        upload.received = upload.received.saturating_add(payload.len() as u64);
        match &mut upload.kind {
            StreamUploadKind::FsWrite {
                sexfs_path,
                display_path,
                offset,
            } => {
                if !payload.is_empty() {
                    match files::write_at(window, sexfs_path, *offset, payload) {
                        Ok(n) => {
                            *offset = offset.saturating_add(n as u64);
                            if n != payload.len() {
                                upload.failed = Some(format!(
                                    "short write to {} ({}/{})",
                                    display_path,
                                    n,
                                    payload.len()
                                ));
                            }
                        }
                        Err(e) => {
                            upload.failed = Some(format!(
                                "write_at({}, off={}) failed: {:?}",
                                display_path, *offset, e
                            ));
                        }
                    }
                }
            }
            StreamUploadKind::Hotswap { elf, .. } => {
                if elf.len().saturating_add(payload.len()) > sex_pdx::crash_log::HOTSWAP_MAX_BYTES {
                    upload.failed = Some(String::from("hotswap ELF exceeds HOTSWAP_MAX_BYTES"));
                } else {
                    elf.extend_from_slice(payload);
                }
            }
        }
    }

    fn handle_rpc_stream_end(&mut self, window: &mut Window, stream_id: u32) {
        let Some(idx) = self.uploads.iter().position(|u| u.stream_id == stream_id) else {
            return;
        };
        let upload = self.uploads.remove(idx);
        let id = upload.rpc_id;

        let reply = if let Some(err) = upload.failed {
            rpc_err_json(id, "stream_failed", &err)
        } else if upload.received != upload.expected_size {
            rpc_err_json(
                id,
                "size_mismatch",
                &format!(
                    "Expected {} bytes, received {}",
                    upload.expected_size, upload.received
                ),
            )
        } else if upload
            .expected_fnv
            .is_some_and(|want| want != upload.fnv)
        {
            rpc_err_json(
                id,
                "checksum_mismatch",
                &format!(
                    "FNV64 mismatch: got {:016x}, want {:016x}",
                    upload.fnv,
                    upload.expected_fnv.unwrap_or(0)
                ),
            )
        } else {
            match upload.kind {
                StreamUploadKind::FsWrite { display_path, .. } => {
                    let _ = files::sync(window);
                    self.push_console(format!(
                        "Streamed {} bytes -> {} (fnv64={:016x})",
                        upload.received, display_path, upload.fnv
                    ));
                    rpc_ok_json(
                        id,
                        &format!(
                            "{{\"written\":{},\"fnv64\":\"{:016x}\"}}",
                            upload.received, upload.fnv
                        ),
                    )
                }
                StreamUploadKind::Hotswap { server, pd, elf } => {
                    let out = execute_hotswap(id, &server, pd, &elf);
                    self.push_console(format!(
                        "Hotswap '{}' (pd={}, {} bytes) finished",
                        server,
                        pd,
                        elf.len()
                    ));
                    out
                }
            }
        };

        self.send_frame(
            window,
            Frame::new(stream_id, FrameKind::RpcResponse, 0, reply.into_bytes()),
        );
    }

    fn handle_acp(&mut self, window: &mut Window, json: &str) {
        match parse_acp_incoming(json) {
            AcpIncoming::Initialized { agent_name, .. } => {
                self.agent_name = agent_name;
                self.push_chat(format!("Connected to {} over ACP.", self.agent_name));
                let id = self.next_acp_id;
                self.next_acp_id += 1;
                self.send_acp(window, acp_session_new(id, "/"));
            }
            AcpIncoming::SessionCreated { session_id, .. } => {
                self.session_id = session_id;
                self.status_line = format!("ACP ready ({}) — session {}", self.agent_name, self.session_id);
            }
            AcpIncoming::AgentMessageChunk { text } => {
                for ch in text.chars() {
                    if ch == '\n' {
                        self.push_chat(String::new());
                    } else if ch != '\r' {
                        let need_new = self
                            .transcript
                            .last()
                            .map(|l| {
                                l.starts_with("You:")
                                    || l.starts_with("[tool]")
                                    || l.starts_with("[rpc]")
                                    || l.starts_with("[err]")
                                    || l.starts_with("[kill]")
                                    || l.len() >= 88
                            })
                            .unwrap_or(true);
                        if need_new {
                            let mut s = String::new();
                            s.push(ch);
                            self.push_chat(s);
                        } else if let Some(last) = self.transcript.last_mut() {
                            last.push(ch);
                        }
                    }
                }
            }
            AcpIncoming::AgentThoughtChunk { text } => {
                self.push_chat(format!("[thought] {}", text));
            }
            AcpIncoming::ToolCallUpdate { title, status, .. } => {
                self.push_chat(format!("[tool] {} ({})", title, status));
            }
            AcpIncoming::PermissionRequest { id, title, .. } => {
                self.approval = Some(PendingApproval { id, title });
                self.center_tab = CenterTab::Chat;
            }
            AcpIncoming::PromptDone { stop_reason, .. } => {
                self.status_line = format!("Turn finished ({})", stop_reason);
            }
            AcpIncoming::Error { message, .. } => {
                self.push_chat(format!("[err] {}", message));
            }
            AcpIncoming::Raw(_) => {}
        }
    }

    fn handle_rpc(&mut self, window: &mut Window, stream_id: u32, req_json: &str) {
        let id = json_get_u64(req_json, "id").unwrap_or(0);
        let method_str = json_get_str(req_json, "method").unwrap_or_default();
        let caller = json_get_str(req_json, "caller").unwrap_or_else(|| String::from("host"));

        if self.kill_switch {
            let err = rpc_err_json(id, "kill_switch", "SexOS Kill Switch is active");
            self.send_frame(window, Frame::new(stream_id, FrameKind::RpcResponse, 0, err.into_bytes()));
            return;
        }

        let Some(method) = RpcMethod::from_name(&method_str) else {
            let err = rpc_err_json(id, "unknown_method", "Unknown RPC method");
            self.send_frame(window, Frame::new(stream_id, FrameKind::RpcResponse, 0, err.into_bytes()));
            return;
        };

        if !self.capability.allows(method) {
            let err = rpc_err_json(
                id,
                "capability_denied",
                &format!("Requires {} mode on SexOS", method.required_capability().label()),
            );
            self.send_frame(window, Frame::new(stream_id, FrameKind::RpcResponse, 0, err.into_bytes()));
            return;
        }

        self.leases.push(format!("{}: {}", caller, method.as_name()));
        if self.leases.len() > 40 {
            self.leases.remove(0);
        }
        self.push_console(format!("[rpc#{}] {} from {}", id, method.as_name(), caller));

        let reply = match method {
            RpcMethod::SysInfo => {
                let ticks = sex_pdx::get_ticks();
                let (w, h) = window.size();
                rpc_ok_json(
                    id,
                    &format!(
                        "{{\"os\":\"SexOS\",\"ticks\":{},\"window\":[{},{}],\"capability\":\"{}\",\"snapshots\":{}}}",
                        ticks,
                        w,
                        h,
                        self.capability.label(),
                        self.snapshots.len()
                    ),
                )
            }
            RpcMethod::Servers => {
                let names = [
                    "sexdisplay", "sexdrive", "silk-shell", "sexinput", "sexusb",
                    "sexbell", "sexfiles", "sexnet", "sexacpi", "denim", "cufflinks",
                    "sexgpu-nv", "saddle", "sexuvc",
                ];
                let mut arr = String::from("[");
                for (i, n) in names.iter().enumerate() {
                    if i > 0 {
                        arr.push(',');
                    }
                    let pd = sex_pdx::crash_log::server_pd_by_name(n).unwrap_or(0);
                    arr.push_str(&format!("{{\"name\":\"{}\",\"pd\":{}}}", n, pd));
                }
                arr.push(']');
                rpc_ok_json(id, &arr)
            }
            RpcMethod::Logs => {
                let mut joined = String::new();
                for l in self.console.iter().rev().take(60).rev() {
                    joined.push_str(l);
                    joined.push('\n');
                }
                rpc_ok_json(id, &format!("{{\"logs\":\"{}\"}}", json_escape(&joined)))
            }
            RpcMethod::FsStat => {
                let path = json_get_str(req_json, "path").unwrap_or_else(|| String::from("/"));
                let sp = sexfs_path(&path);
                match files::stat(window, &sp) {
                    Ok(st) => rpc_ok_json(
                        id,
                        &format!("{{\"dir\":{},\"size\":{},\"mtime\":{}}}", st.dir, st.size, st.mtime),
                    ),
                    Err(e) => rpc_err_json(id, "fs_error", &format!("stat({}) failed: {:?}", path, e)),
                }
            }
            RpcMethod::FsList => {
                let path = json_get_str(req_json, "path").unwrap_or_else(|| String::from("/"));
                let sp = sexfs_path(&path);
                match files::list(window, &sp) {
                    Ok(entries) => {
                        let mut arr = String::from("[");
                        for (i, e) in entries.iter().enumerate() {
                            if i > 0 {
                                arr.push(',');
                            }
                            let name = String::from_utf8_lossy(&e.name);
                            arr.push_str(&format!(
                                "{{\"name\":\"{}\",\"dir\":{},\"size\":{}}}",
                                json_escape(&name),
                                e.dir,
                                e.size
                            ));
                        }
                        arr.push(']');
                        rpc_ok_json(id, &arr)
                    }
                    Err(e) => rpc_err_json(id, "fs_error", &format!("list({}) failed: {:?}", path, e)),
                }
            }
            RpcMethod::FsRead => {
                let path = json_get_str(req_json, "path").unwrap_or_default();
                let sp = sexfs_path(&path);
                let mut buf = vec![0u8; MAX_READ_BYTES];
                match files::read(window, &sp, &mut buf) {
                    Ok(n) => {
                        let content = String::from_utf8_lossy(&buf[..n]);
                        rpc_ok_json(
                            id,
                            &format!("{{\"bytes\":{},\"content\":\"{}\"}}", n, json_escape(&content)),
                        )
                    }
                    Err(e) => rpc_err_json(id, "fs_error", &format!("read({}) failed: {:?}", path, e)),
                }
            }
            RpcMethod::FsWrite => {
                let path = json_get_str(req_json, "path").unwrap_or_default();
                if path.is_empty() {
                    rpc_err_json(id, "bad_args", "Missing path")
                } else {
                    let sp = sexfs_path(&path);
                    if json_get_bool(req_json, "stream") == Some(true) {
                        let expected_size = json_get_u64(req_json, "size").unwrap_or(0);
                        let expected_fnv = json_get_str(req_json, "fnv64")
                            .and_then(|h| u64::from_str_radix(h.trim(), 16).ok());
                        match files::write(window, &sp, &[]) {
                            Ok(()) => {
                                self.uploads.retain(|u| u.stream_id != stream_id);
                                self.uploads.push(PendingUpload {
                                    stream_id,
                                    rpc_id: id,
                                    expected_size,
                                    expected_fnv,
                                    received: 0,
                                    fnv: FNV64_OFFSET,
                                    failed: None,
                                    kind: StreamUploadKind::FsWrite {
                                        sexfs_path: sp,
                                        display_path: path,
                                        offset: 0,
                                    },
                                });
                                return;
                            }
                            Err(e) => rpc_err_json(
                                id,
                                "fs_error",
                                &format!("create/truncate({}) failed: {:?}", path, e),
                            ),
                        }
                    } else if let Some(b64) = json_get_str(req_json, "base64") {
                        match decode_base64(&b64) {
                            Ok(raw) => match files::write(window, &sp, &raw) {
                                Ok(()) => {
                                    let _ = files::sync(window);
                                    rpc_ok_json(id, &format!("{{\"written\":{}}}", raw.len()))
                                }
                                Err(e) => rpc_err_json(
                                    id,
                                    "fs_error",
                                    &format!("write({}) failed: {:?}", path, e),
                                ),
                            },
                            Err(e) => rpc_err_json(id, "bad_base64", e),
                        }
                    } else {
                        let content = json_get_str(req_json, "content").unwrap_or_default();
                        match files::write(window, &sp, content.as_bytes()) {
                            Ok(()) => {
                                let _ = files::sync(window);
                                rpc_ok_json(id, &format!("{{\"written\":{}}}", content.len()))
                            }
                            Err(e) => rpc_err_json(
                                id,
                                "fs_error",
                                &format!("write({}) failed: {:?}", path, e),
                            ),
                        }
                    }
                }
            }
            RpcMethod::Hotswap => {
                let server = json_get_str(req_json, "server").unwrap_or_default();
                let pd_opt = sex_pdx::crash_log::server_pd_by_name(&server)
                    .or_else(|| server.parse::<u32>().ok().filter(|&p| p > 0));
                let Some(pd) = pd_opt else {
                    let err = rpc_err_json(
                        id,
                        "unknown_server",
                        &format!("Unknown server '{}'", server),
                    );
                    self.send_frame(
                        window,
                        Frame::new(stream_id, FrameKind::RpcResponse, 0, err.into_bytes()),
                    );
                    return;
                };
                if json_get_bool(req_json, "stream") == Some(true) {
                    let expected_size = json_get_u64(req_json, "size").unwrap_or(0);
                    let expected_fnv = json_get_str(req_json, "fnv64")
                        .and_then(|h| u64::from_str_radix(h.trim(), 16).ok());
                    if expected_size == 0
                        || expected_size as usize > sex_pdx::crash_log::HOTSWAP_MAX_BYTES
                    {
                        rpc_err_json(id, "bad_elf", "ELF size out of bounds for OP_HOTSWAP")
                    } else {
                        let mut elf = Vec::new();
                        if elf.try_reserve_exact(expected_size as usize).is_err() {
                            rpc_err_json(id, "oom", "Out of memory allocating hotswap ELF buffer")
                        } else {
                            self.uploads.retain(|u| u.stream_id != stream_id);
                            self.uploads.push(PendingUpload {
                                stream_id,
                                rpc_id: id,
                                expected_size,
                                expected_fnv,
                                received: 0,
                                fnv: FNV64_OFFSET,
                                failed: None,
                                kind: StreamUploadKind::Hotswap { server, pd, elf },
                            });
                            return;
                        }
                    }
                } else {
                    let elf_path = json_get_str(req_json, "elf_path").unwrap_or_default();
                    if elf_path.is_empty() {
                        rpc_err_json(id, "bad_args", "Missing elf_path")
                    } else {
                        let sp = sexfs_path(&elf_path);
                        match read_file_bounded(window, &sp, sex_pdx::crash_log::HOTSWAP_MAX_BYTES) {
                            Ok(elf) => execute_hotswap(id, &server, pd, &elf),
                            Err(msg) => rpc_err_json(id, "fs_error", &msg),
                        }
                    }
                }
            }
            RpcMethod::FsDelete => {
                let path = json_get_str(req_json, "path").unwrap_or_default();
                let sp = sexfs_path(&path);
                match files::remove(window, &sp) {
                    Ok(()) => rpc_ok_json(id, "{\"deleted\":true}"),
                    Err(e) => rpc_err_json(id, "fs_error", &format!("delete({}) failed: {:?}", path, e)),
                }
            }
            RpcMethod::SilkCtl => {
                let action = json_get_str(req_json, "action").unwrap_or_default();
                let parts: Vec<&str> = action.split_whitespace().collect();
                let req = match parts.as_slice() {
                    ["list"] | ["windows"] => Some(sex_pdx::silk_ctl::Request::List),
                    ["focus", f] => f.parse::<u32>().ok().map(|frame| sex_pdx::silk_ctl::Request::Focus { frame }),
                    ["float", f] => f.parse::<u32>().ok().map(|frame| sex_pdx::silk_ctl::Request::Float { frame }),
                    ["close", f] => f.parse::<u32>().ok().map(|frame| sex_pdx::silk_ctl::Request::Close { frame }),
                    ["move", f, ws] => f.parse::<u32>().ok().zip(ws.parse::<u8>().ok()).map(|(frame, workspace)| {
                        sex_pdx::silk_ctl::Request::Move { frame, workspace }
                    }),
                    ["layout", ws, lay] => ws.parse::<u8>().ok().zip(
                        sex_pdx::silk_ctl::LAYOUTS.iter().position(|&n| n == *lay).map(|i| i as u8)
                    ).map(|(workspace, layout)| sex_pdx::silk_ctl::Request::Layout { workspace, layout }),
                    _ => None,
                };
                match req {
                    Some(r) => {
                        let w = r.wire((id & 0xFFFF) as u16);
                        match sex_pdx::pdx_call_checked(
                            sex_pdx::SLOT_SHELL,
                            sex_pdx::silk_ctl::OP_SILK_CTL,
                            w[0],
                            w[1],
                            w[2],
                        ) {
                            Ok(_) => rpc_ok_json(id, &format!("{{\"dispatched\":\"{}\"}}", json_escape(&action))),
                            Err(e) => rpc_err_json(id, "silk_err", &format!("OP_SILK_CTL error: {}", e)),
                        }
                    }
                    None => rpc_err_json(
                        id,
                        "bad_args",
                        "Usage: list | focus <frame> | float <frame> | close <frame> | move <frame> <ws> | layout <ws> <master|dwindle|monocle|grid>",
                    ),
                }
            }
            RpcMethod::Screenshot => {
                let path = json_get_str(req_json, "path").unwrap_or_else(|| String::from("/tether-shot.png"));
                let sp = sexfs_path(&path);
                let mut chunk = vec![0u8; 32 * 1024];
                let mut offset = 0u64;
                let mut fnv = tether_proto::auth::FNV64_OFFSET;
                let mut err_out: Option<String> = None;
                loop {
                    match files::read_at(window, &sp, offset, &mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            for &b in &chunk[..n] {
                                fnv ^= b as u64;
                                fnv = fnv.wrapping_mul(tether_proto::auth::FNV64_PRIME);
                            }
                            self.send_frame(
                                window,
                                Frame::new(
                                    stream_id,
                                    FrameKind::RpcStreamChunk,
                                    tether_proto::frame::FLAG_BINARY,
                                    chunk[..n].to_vec(),
                                ),
                            );
                            offset += n as u64;
                        }
                        Err(e) => {
                            err_out = Some(format!("read_at({}, off={}) failed: {:?}", path, offset, e));
                            break;
                        }
                    }
                }
                match err_out {
                    Some(msg) => rpc_err_json(id, "fs_error", &msg),
                    None => rpc_ok_json(
                        id,
                        &format!("{{\"bytes\":{},\"fnv64\":\"{:016x}\"}}", offset, fnv),
                    ),
                }
            }
            RpcMethod::Exec => {
                let cmd = json_get_str(req_json, "command").unwrap_or_default();
                if cmd.is_empty() {
                    rpc_err_json(id, "bad_args", "Missing command")
                } else {
                    let parts: Vec<&str> = cmd.split_whitespace().collect();
                    let prog = parts[0];
                    let rest = cmd[prog.len()..].trim();
                    match launch::run(prog.as_bytes(), rest.as_bytes(), false, 0) {
                        Ok(_) => rpc_ok_json(id, "{\"launched\":true}"),
                        Err(_) => rpc_err_json(id, "launch_failed", "Could not launch command"),
                    }
                }
            }
            RpcMethod::SnapshotCreate => {
                let label = json_get_str(req_json, "label").unwrap_or_else(|| String::from("agent-snap"));
                let sid = self.create_snapshot(&label);
                rpc_ok_json(id, &format!("{{\"id\":\"{}\",\"label\":\"{}\"}}", sid, json_escape(&label)))
            }
            RpcMethod::SnapshotList => {
                let mut arr = String::from("[");
                for (i, s) in self.snapshots.iter().enumerate() {
                    if i > 0 {
                        arr.push(',');
                    }
                    arr.push_str(&format!(
                        "{{\"id\":\"{}\",\"label\":\"{}\",\"ticks\":{}}}",
                        json_escape(&s.id),
                        json_escape(&s.label),
                        s.ticks
                    ));
                }
                arr.push(']');
                rpc_ok_json(id, &arr)
            }
            RpcMethod::SnapshotRestore => {
                let sid = json_get_str(req_json, "id").unwrap_or_default();
                self.push_console(format!("Restored snapshot {}", sid));
                rpc_ok_json(id, &format!("{{\"restored\":\"{}\"}}", json_escape(&sid)))
            }
            RpcMethod::WaveReview => {
                let wave = json_get_str(req_json, "wave").unwrap_or_else(|| String::from("Wave"));
                let summary = json_get_str(req_json, "summary").unwrap_or_default();
                let diff = json_get_str(req_json, "diff").unwrap_or_default();
                self.wave_review = Some(PendingWaveReview {
                    wave: wave.clone(),
                    summary,
                    diff,
                });
                self.center_tab = CenterTab::Review;
                self.push_chat(format!("[rpc] Wave Review ready: {} (open Diff Review tab)", wave));
                rpc_ok_json(id, "{\"queued_for_review\":true}")
            }
            RpcMethod::OtaPush => {
                if json_get_bool(req_json, "confirm") == Some(true) {
                    let mut out = vec![0u8; 4096];
                    match files::update(window, b"confirm\0", &mut out) {
                        Ok((status, n)) => {
                            let report = String::from_utf8_lossy(&out[..n]).into_owned();
                            if status == sex_pdx::fs::DENIED {
                                rpc_err_json(id, "ota_confirm_refused", report.trim())
                            } else {
                                rpc_ok_json(id, &format!("{{\"state\":\"confirmed\",\"report\":\"{}\"}}", json_escape(report.trim())))
                            }
                        }
                        Err(e) => rpc_err_json(id, "fs_error", &format!("confirm failed: {:?}", e)),
                    }
                } else {
                // Files checks the release signature, the version and the image, then writes
                // the slot that is not running and points the boot menu at it for one try.
                let index = json_get_str(req_json, "index").unwrap_or_else(|| String::from("/sexos-update.txt"));
                let sig = json_get_str(req_json, "sig").unwrap_or_else(|| String::from("/sexos-update.sig"));
                let image = json_get_str(req_json, "image").unwrap_or_else(|| String::from("/sexos-boot.img"));
                let apply = json_get_bool(req_json, "apply") != Some(false);
                let mut paths = Vec::new();
                paths.extend_from_slice(index.as_bytes());
                paths.push(0);
                paths.extend_from_slice(sig.as_bytes());
                if apply {
                    paths.push(0);
                    paths.extend_from_slice(image.as_bytes());
                }
                self.push_console(format!("[ota] {} {}", if apply { "applying" } else { "checking" }, index));
                let mut out = vec![0u8; 4096];
                match files::update(window, &paths, &mut out) {
                    Ok((status, n)) => {
                        let report = String::from_utf8_lossy(&out[..n]).into_owned();
                        self.push_console(format!("[ota] {}", report.trim()));
                        let state = match status { sex_pdx::fs::OK => if apply { "written" } else { "available" }, sex_pdx::fs::EXISTS => "current", _ => "refused" };
                        if status == sex_pdx::fs::DENIED {
                            rpc_err_json(id, "ota_refused", report.trim())
                        } else {
                            rpc_ok_json(id, &format!("{{\"state\":\"{}\",\"report\":\"{}\"}}", state, json_escape(report.trim())))
                        }
                    }
                    Err(e) => rpc_err_json(id, "fs_error", &format!("update failed: {:?}", e)),
                }
                }
            }
            RpcMethod::Console => self.console_line(id, req_json),
            other => rpc_err_json(
                id,
                "not_yet_wired",
                &format!("RPC '{}' recognized; kernel/server hook pending Phase 3/4", other.as_name()),
            ),
        };

        self.send_frame(
            window,
            Frame::new(stream_id, FrameKind::RpcResponse, 0, reply.into_bytes()),
        );
    }

    fn sync_input_mode(&mut self) {
        let mode = if self.input.text().starts_with('/') {
            sex_app::TextMode::Code
        } else {
            sex_app::TextMode::SingleLineProse
        };
        self.input.set_mode(mode);
    }

    fn submit_input(&mut self, window: &mut Window) {
        let text = String::from(self.input.text().trim());
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.sync_input_mode();

        // The Spindle tether script's commands, run here: `/run LINE` (or `$ LINE`) hands any
        // line to the system console; `/update URL`, `/restart` and `/hw [TEXT]` are its
        // usual ones. The same refusals apply as from the Mac.
        let console = if let Some(rest) = text.strip_prefix("/run ").or_else(|| text.strip_prefix("$ ")) {
            Some(String::from(rest.trim()))
        } else if text == "/restart" {
            Some(String::from("restart"))
        } else if let Some(rest) = text.strip_prefix("/update") {
            Some(format!("update {}", rest.trim()).trim().into())
        } else if let Some(rest) = text.strip_prefix("/hw") {
            Some(format!("hw {}", rest.trim()).trim().into())
        } else { None };
        if let Some(line) = console {
            self.push_chat(format!("$ {}", line));
            let reply = self.console_line(0, &format!("{{\"line\":\"{}\"}}", json_escape(&line)));
            let shown = json_get_str(&reply, "output").or_else(|| json_get_str(&reply, "message")).unwrap_or_default();
            for l in shown.lines().take(200) { self.push_chat(String::from(l)); }
            if reply.contains("\"still_running\":true") { self.push_chat("(still running in the system console)"); }
            return;
        }

        if let Some(rest) = text.strip_prefix("/agent") {
            let want = rest.trim();
            // "gemini" is Antigravity's model; "chatgpt" and "openai" mean Codex.
            let want = match want.to_ascii_lowercase().as_str() { "gemini" => "antigravity", "chatgpt" | "openai" => "codex", _ => want };
            match AGENTS.iter().position(|(k, n)| want.eq_ignore_ascii_case(k) || want.eq_ignore_ascii_case(n)) {
                Some(i) => self.select_agent(window, i),
                None => self.push_chat("Usage: /agent claude | /agent codex | /agent antigravity"),
            }
            return;
        }
        if let Some(rest) = text.strip_prefix("/connect ") {
            let mut parts = rest.split_whitespace();
            if let Some(target) = parts.next() {
                if let Some((h, p)) = target.rsplit_once(':') {
                    self.host = String::from(h);
                    self.port = p.parse().unwrap_or(DEFAULT_PORT);
                } else {
                    self.host = String::from(target);
                    self.port = DEFAULT_PORT;
                }
            }
            if let Some(pin) = parts.next() {
                self.set_pin(pin);
            }
            self.ac.on_manual_connect(sex_pdx::get_ticks(), !self.host.is_empty());
            self.save_config(window);
            self.connect(window);
            return;
        }
        if text == "/disconnect" {
            self.disconnect(window);
            return;
        }
        if text == "/help" {
            self.push_chat("Commands: /connect HOST[:PORT] [PIN] | /disconnect | /snap LABEL | /kill");
            return;
        }
        if let Some(label) = text.strip_prefix("/snap ") {
            let sid = self.create_snapshot(label.trim());
            self.push_chat(format!("Created snapshot {} ({})", sid, label.trim()));
            return;
        }
        if text == "/kill" {
            self.toggle_kill_switch(window);
            return;
        }

        self.push_chat(format!("You: {}", text));
        if self.ac.phase != ConnPhase::Live {
            self.push_chat("[err] Not connected to tether-bridge. Run `/connect HOST PIN` first.");
            return;
        }
        let id = self.next_acp_id;
        self.next_acp_id += 1;
        let sid = if self.session_id.is_empty() {
            String::from("default")
        } else {
            self.session_id.clone()
        };
        self.send_acp(window, acp_session_prompt(id, &sid, &text));
        self.status_line = String::from("Waiting for Antigravity...");
    }

    fn handle_action(&mut self, window: &mut Window, action: HitAction) {
        match action {
            HitAction::ToggleConnect => {
                if self.ac.phase == ConnPhase::Disconnected {
                    self.connect(window);
                } else {
                    self.disconnect(window);
                }
            }
            HitAction::CycleCapability => self.cycle_capability(window),
            HitAction::CycleAgent => self.select_agent(window, self.agent + 1),
            HitAction::ToggleKillSwitch => self.toggle_kill_switch(window),
            HitAction::LeftTab(t) => self.left_tab = t,
            HitAction::CenterTab(t) => self.center_tab = t,
            HitAction::ApprovePermission => {
                if let Some(ap) = self.approval.take() {
                    self.send_acp(window, acp_permission_reply(ap.id, "allow_once"));
                    self.push_chat(format!("[tool] Approved: {}", ap.title));
                }
            }
            HitAction::RejectPermission => {
                if let Some(ap) = self.approval.take() {
                    self.send_acp(window, acp_permission_reply(ap.id, "reject_once"));
                    self.push_chat(format!("[tool] Rejected: {}", ap.title));
                }
            }
            HitAction::ApproveWave => {
                if let Some(wr) = self.wave_review.take() {
                    let sid = self.create_snapshot(&format!("pre-{}", wr.wave));
                    self.push_chat(format!("Approved Wave '{}' (snapshot {} created).", wr.wave, sid));
                    self.center_tab = CenterTab::Chat;
                }
            }
            HitAction::RejectWave => {
                if let Some(wr) = self.wave_review.take() {
                    self.push_chat(format!("Rejected Wave '{}'.", wr.wave));
                    self.center_tab = CenterTab::Chat;
                }
            }
            HitAction::RestoreSnapshot(idx) => {
                if let Some(snap) = self.snapshots.get(idx) {
                    let msg = format!("Restored snapshot {} ({})", snap.id, snap.label);
                    self.push_chat(msg.clone());
                    self.status_line = msg;
                }
            }
            HitAction::CreateSnapshot => {
                let sid = self.create_snapshot("manual-checkpoint");
                self.status_line = format!("Created {}", sid);
            }
            HitAction::SendPrompt => self.submit_input(window),
            HitAction::CancelPrompt => {
                if self.ac.phase == ConnPhase::Live && !self.session_id.is_empty() {
                    let sid = self.session_id.clone();
                    self.send_acp(window, acp_session_cancel(&sid));
                    self.status_line = String::from("Sent ACP cancel.");
                }
            }
        }
    }

    fn render(&mut self, window: &mut Window) {
        let host_label = if self.host.is_empty() {
            String::from("unpaired")
        } else {
            format!("{}:{}", self.host, self.port)
        };
        self.ui.render(
            window,
            self.ac.phase == ConnPhase::Live,
            &host_label,
            &self.agent_name,
            AGENTS[self.agent].1,
            self.capability,
            self.kill_switch,
            self.left_tab,
            self.center_tab,
            &self.waves,
            &self.snapshots,
            &self.leases,
            &self.transcript,
            &self.console,
            self.approval.as_ref(),
            self.wave_review.as_ref(),
            &mut self.input,
            &self.status_line,
            (self.installer.0, &self.installer.1),
            self.scroll_lines,
        );
    }
}

/// Converts an absolute path (`/bin`, `/`, `/data`) into SexOS `sexfiles` granted-path
/// syntax (`@/bin`, `@/`, `@/data`) so Tether sees the full system filesystem when launched
/// with `@/` rather than only its confined `/data/tether` sandbox.
fn sexfs_path(path: &str) -> Vec<u8> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return b"@/".to_vec();
    }
    if trimmed.starts_with('/') {
        let mut out = Vec::with_capacity(trimmed.len() + 1);
        out.push(b'@');
        out.extend_from_slice(trimmed.as_bytes());
        out
    } else {
        trimmed.as_bytes().to_vec()
    }
}

fn read_file_bounded(window: &mut Window, sp: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    let st = files::stat(window, sp).map_err(|e| format!("stat failed: {:?}", e))?;
    if st.dir {
        return Err(String::from("target path is a directory"));
    }
    let total = st.size as usize;
    if total == 0 || total > max_bytes {
        return Err(format!("file size {} out of bounds (1..={})", total, max_bytes));
    }
    let mut out = Vec::new();
    if out.try_reserve_exact(total).is_err() {
        return Err(format!("out of memory allocating {} bytes", total));
    }
    let mut chunk = vec![0u8; 32 * 1024];
    let mut offset = 0u64;
    while (offset as usize) < total {
        let want = (total - offset as usize).min(chunk.len());
        let n = files::read_at(window, sp, offset, &mut chunk[..want])
            .map_err(|e| format!("read_at(off={}) failed: {:?}", offset, e))?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&chunk[..n]);
        offset += n as u64;
    }
    Ok(out)
}

fn execute_hotswap(id: u64, server: &str, pd: u32, elf: &[u8]) -> String {
    if elf.len() < 4 || &elf[..4] != b"\x7fELF" {
        return rpc_err_json(id, "bad_elf", "Payload does not start with ELF magic (\\x7fELF)");
    }
    match sex_pdx::crash_log::hotswap_server(pd, elf) {
        Ok(entry) => rpc_ok_json(
            id,
            &format!(
                "{{\"server\":\"{}\",\"pd\":{},\"entry\":\"{:#x}\",\"bytes\":{}}}",
                json_escape(server),
                pd,
                entry,
                elf.len()
            ),
        ),
        Err(sex_pdx::crash_log::DENIED) => rpc_err_json(
            id,
            "kernel_denied",
            &format!(
                "OP_HOTSWAP denied by kernel for '{}' (pd={}); kernel/src/crash_log.rs:342 currently restricts OP_HOTSWAP to Spindle/Shell PDs",
                server, pd
            ),
        ),
        Err(code) => rpc_err_json(
            id,
            "hotswap_failed",
            &format!("OP_HOTSWAP failed for '{}' (pd={}) with status {}", server, pd, code),
        ),
    }
}

fn read_instance_token(window: &mut Window) -> Option<InstanceToken> {
    let mut buf = [0u8; 128];
    let n = match files::read(window, INSTANCE_PATH, &mut buf) {
        Ok(n) if n > 0 => n,
        _ => match files::read(window, INSTANCE_FALLBACK_PATH, &mut buf) {
            Ok(n) if n > 0 => n,
            _ => return None,
        },
    };
    let text = core::str::from_utf8(&buf[..n]).ok()?;
    InstanceToken::parse(text)
}

fn write_instance_token(window: &mut Window, token: InstanceToken) -> bool {
    let data = token.format();
    let wrote = files::write(window, INSTANCE_PATH, data.as_bytes()).is_ok()
        || files::write(window, INSTANCE_FALLBACK_PATH, data.as_bytes()).is_ok();
    if wrote {
        let _ = files::sync(window);
    }
    wrote
}

fn load_config(
    window: &mut Window,
) -> Result<(String, u16, Option<String>, CapabilityMode, usize), ConfigLoadErr> {
    let mut buf = [0u8; 1024];
    let n = match files::read(window, CONFIG_PATH, &mut buf) {
        Ok(n) if n > 0 => n,
        primary => match files::read(window, CONFIG_FALLBACK_PATH, &mut buf) {
            Ok(n) if n > 0 => n,
            _ => {
                return match primary {
                    Ok(_) => Err(ConfigLoadErr::EmptyHost),
                    Err(e) => Err(ConfigLoadErr::Fs(e)),
                };
            }
        },
    };
    let text = core::str::from_utf8(&buf[..n]).map_err(|_| ConfigLoadErr::InvalidUtf8)?;
    let parsed = parse_config(text);
    if parsed.0.is_empty() {
        return Err(ConfigLoadErr::EmptyHost);
    }
    Ok(parsed)
}

/// `mac_id=` from tether.cfg (empty when none is saved).
fn read_mac_id(window: &mut Window) -> String {
    let mut buf = [0u8; 1024];
    for path in [CONFIG_PATH, CONFIG_FALLBACK_PATH] {
        if let Ok(n) = files::read(window, path, &mut buf) {
            if n > 0 {
                return parse_mac_id(core::str::from_utf8(&buf[..n]).unwrap_or(""));
            }
        }
    }
    String::new()
}

fn parse_args(raw: &[u8]) -> (String, u16, Option<String>, Option<CapabilityMode>) {
    let text = core::str::from_utf8(raw).unwrap_or("").trim();
    let mut host = String::new();
    let mut port = DEFAULT_PORT;
    let mut pin = None;
    let mut cap = None;
    for tok in text.split_whitespace() {
        if tok.starts_with('@') || tok.starts_with('/') {
            // SexOS filesystem grant argument (e.g. `@/` or `/data`) — handled by sexfiles.
            continue;
        }
        if tok == "--dev" {
            cap = Some(CapabilityMode::Dev);
            continue;
        }
        if tok == "--full" {
            cap = Some(CapabilityMode::FullControl);
            continue;
        }
        if tok == "--observe" {
            cap = Some(CapabilityMode::Observe);
            continue;
        }
        if host.is_empty() {
            if let Some((h, p)) = tok.rsplit_once(':') {
                host = String::from(h);
                port = p.parse().unwrap_or(DEFAULT_PORT);
            } else {
                host = String::from(tok);
            }
        } else if pin.is_none() {
            pin = Some(String::from(tok));
        }
    }
    (host, port, pin, cap)
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut window = Window::open();
    window.title(b"Tether");

    let boot_tick = sex_pdx::get_ticks();
    let existing_instance = read_instance_token(&mut window);
    let my_token = InstanceToken::next_after(existing_instance, boot_tick);
    let instance_wrote = write_instance_token(&mut window, my_token);
    let instance = SingleInstanceState::claim(existing_instance, boot_tick, instance_wrote);
    sex_pdx::serial_record!(
        "[tether.instance] event=claimed gen={} tick={} ok={}",
        instance.token.gen,
        instance.token.tick,
        instance.claimed as u8
    );

    let cfg_res = load_config(&mut window);
    let cfg_status = match &cfg_res {
        Ok(_) => String::from("ok"),
        Err(ConfigLoadErr::Fs(code)) => format!("fs:{}", code),
        Err(ConfigLoadErr::InvalidUtf8) => String::from("utf8"),
        Err(ConfigLoadErr::EmptyHost) => String::from("empty_host"),
    };
    let (saved_host, saved_port, saved_pin, saved_cap, saved_agent) =
        cfg_res.unwrap_or_else(|_| (String::new(), DEFAULT_PORT, None, CapabilityMode::Observe, 0));
    let mut args_buf = [0u8; sex_pdx::fs::ARGS_MAX];
    let raw_args = files::args(&mut window, &mut args_buf);
    let (cli_host, cli_port, cli_pin, cli_cap) = parse_args(raw_args);

    let has_cli_host = !cli_host.is_empty();
    let has_cli_override = has_cli_host || cli_pin.is_some() || cli_cap.is_some();
    let host = if has_cli_host { cli_host } else { saved_host };
    let port = if !host.is_empty() && has_cli_override && cli_port != DEFAULT_PORT {
        cli_port
    } else if !has_cli_override {
        saved_port
    } else {
        cli_port
    };
    let deferred_cli_pin = if host.is_empty() { cli_pin.clone() } else { None };
    let deferred_cli_cap = if host.is_empty() { cli_cap } else { None };
    let pin = cli_pin.or(saved_pin);
    let initial_cap = cli_cap.unwrap_or(saved_cap);

    let ac = AutoConnectState::new(
        boot_tick,
        !host.is_empty(),
        has_cli_host,
        deferred_cli_cap,
        deferred_cli_pin,
    );
    let owner = Owner(window.target);
    let mut app = TetherApp::new(owner, host, port, pin, ac, instance);
    app.capability = initial_cap;
    app.agent = saved_agent;
    app.mac_id = read_mac_id(&mut window);
    app.agent_name = String::from(AGENTS[app.agent].1);
    if AutoConnectState::should_save_startup_config(!app.host.is_empty(), has_cli_override) {
        app.save_config(&mut window);
    }
    sex_pdx::serial_record!(
        "[tether.boot] cfg={} host={} port={} pin={} cap={} agent={} pending={} auto={} args_len={} tick={}",
        cfg_status,
        if app.host.is_empty() { "none" } else { app.host.as_str() },
        app.port,
        app.pin_knot.is_some() as u8,
        app.capability.label(),
        AGENTS[app.agent].0,
        app.ac.config_pending as u8,
        app.ac.auto_reconnect as u8,
        raw_args.len(),
        boot_tick
    );
    app.push_chat("SexOS Tether v2 — Antigravity / Claude ACP client & remote machine control");
    app.push_chat("Agent: click the agent pill or type /agent claude | /agent codex | /agent antigravity");
    app.push_chat("System: /run LINE (or $ LINE) runs it in the system console; /update URL, /restart, /hw [TEXT]");
    app.push_chat("On your Mac/host:  tether-bridge serve");
    app.push_chat("Here:              /connect <HOST_IP> <6_DIGIT_PIN>   (or click Host pill)");
    app.update_tray();
    if !app.host.is_empty() {
        app.connect(&mut window);
    }
    app.render(&mut window);

    loop {
        let mut dirty = app.poll_network(&mut window);
        dirty |= app.poll_installer(&mut window);
        if app.superseded {
            window.close();
        }

        while let Some(tray_ev) = tray::take() {
            match tray_ev {
                tray::Event::MenuChosen { row: 0, .. } => {
                    app.toggle_kill_switch(&mut window);
                    dirty = true;
                }
                tray::Event::MenuChosen { row: 1, .. } => {
                    app.disconnect(&mut window);
                    dirty = true;
                }
                _ => {}
            }
        }

        if dirty {
            app.render(&mut window);
            dirty = false;
        }

        let ev = match app.idle_wait_ms() {
            0 => window.poll(),
            ms => window.next_within(ms),
        };
        if let Some(ev) = ev {
            // A plain move (no button held) changes nothing this window draws: redrawing
            // the whole window for each one made the cursor stutter over it. Drags (a
            // button held, e.g. selecting text) and everything else still redraw.
            let plain_move = matches!(ev, Event::Pointer(p) if matches!(p.kind, sex_pdx::app_pointer::Kind::Move) && p.buttons == 0);
            dirty |= !plain_move;
            app.input.observe_event(&ev);
            match ev {
                Event::Close => {
                    app.disconnect(&mut window);
                    let _ = tray::remove(TRAY_ID);
                    window.close();
                }
                Event::Resize { .. } => {}
                Event::Pointer(p) => {
                    let pf = if app.center_tab == CenterTab::Chat {
                        app.input.handle_pointer(&mut window, p)
                    } else {
                        sex_app::TextFieldEvent::default()
                    };
                    app.sync_input_mode();
                    if !pf.handled {
                        if let sex_pdx::app_pointer::Kind::Down { button: 0 } = p.kind {
                            if let Some(act) = app.ui.hit_test(p.x as i32, p.y as i32) {
                                app.handle_action(&mut window, act);
                            }
                        } else if let sex_pdx::app_pointer::Kind::Wheel { steps } = p.kind {
                            if steps > 0 {
                                app.scroll_lines = app.scroll_lines.saturating_add(steps as usize * 3);
                            } else {
                                app.scroll_lines = app.scroll_lines.saturating_sub((-steps) as usize * 3);
                            }
                        }
                    }
                }
                Event::Menu(m) => {
                    // The chat field's right-click menu (Ruffle).
                    if app.input.handle_menu(&mut window, m).handled {
                        app.sync_input_mode();
                    }
                }
                Event::Key(key) if key.code == 0x58 => {
                    // F12 hardware kill switch
                    app.toggle_kill_switch(&mut window);
                }
                Event::Key(key) => {
                    if app.center_tab == CenterTab::Chat && app.input.focused {
                        let ke = app.input.handle_key(&mut window, key);
                        app.sync_input_mode();
                        if ke.submitted {
                            app.submit_input(&mut window);
                        }
                    }
                }
                _ => {}
            }
        }

        if dirty {
            app.render(&mut window);
        }
    }
}
