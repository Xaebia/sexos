// SPDX-License-Identifier: GPL-3.0-only
//! Host-side Tether v2 Bridge:
//! - Listens for SexOS `apps/tether` connections on TCP (default 7178)
//! - Performs PIN-based HMAC-SHA256 mutual auth
//! - Bridges `STREAM_ACP` <-> `agy acp` (or `--mock-acp` for testing)
//! - Exposes a local control port (default `127.0.0.1:7179`) for `tether-bridge mcp` and CLI
//! - Enforces concurrent read vs exclusive mutating hardware leases for fanned-out subagents

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, IoSlice, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tether_proto::auth::{compute_auth_tag, fnv64, verify_auth_tag};
use tether_proto::frame::{
    Frame, FrameDecoder, FrameKind, FLAG_BINARY, FLAG_END_STREAM, FLAG_ERROR, HEADER_LEN,
    HEARTBEAT_PING, MAGIC, STREAM_RPC_START,
};
use tether_proto::rpc::{
    decode_base64, json_escape, json_get_bool, json_get_str, json_get_u64, rpc_err_json,
    rpc_ok_json, CapabilityMode, RpcMethod, STREAM_CHUNK_BYTES,
};

const HOTSWAP_MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_RPC_STREAM_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONTROL_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RECENT_LOGS: usize = 2000;
const MAX_SNAPSHOTS: usize = 256;
const MAX_HEARTBEAT_ECHO_BYTES: usize = 64;
const MAX_JSON_DEPTH: usize = 64;
const SMALL_FRAME_COALESCE_LIMIT: usize = 4096;
const BATCH_WIRE_LIMIT: usize = 64 * 1024;
const BATCH_MAX_FRAMES: usize = 16;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);
const SESSION_IDLE_TIMEOUT: Duration = Duration::from_secs(45);
/// A session that sent something this recently counts as live (the app pings every 10 s).
const DUPLICATE_LIVE: Duration = Duration::from_secs(12);

const TOOL_USE_MARKER: &str = "\"type\":\"tool_use\"";

pub struct BridgeConfig {
    pub listen_addr: String,
    pub control_addr: String,
    pub pin: Option<String>,
    pub acp_cmd: Vec<String>,
    pub mock_acp: bool,
    /// The agent behind ACP at the start of each session: "antigravity" (the `acp_cmd` /
    /// `agy` path), "claude" (Claude Code headless) or "codex" (OpenAI Codex CLI,
    /// `codex exec`). The SexOS app may switch with the `tether/agent` ACP request.
    pub agent: String,
    /// The `claude` command for the Claude agent (default `claude`).
    pub claude_cmd: Vec<String>,
    /// The `codex` command for the Codex agent (default `codex`); `exec ...` follows it,
    /// so root options such as `-m MODEL` or `-c key=value` may be given here.
    pub codex_cmd: Vec<String>,
    /// Folder the agent works in (default: the bridge's current folder).
    pub workdir: Option<String>,
}

struct PendingRpc {
    tx: mpsc::Sender<String>,
    chunks: Arc<Mutex<Vec<u8>>>,
}

pub struct BridgeState {
    pub connected: AtomicBool,
    pub session_gen: AtomicU64,
    pub peer_addr: Mutex<Option<String>>,
    pub capability_mode: Mutex<CapabilityMode>,
    pub kill_switch_active: AtomicBool,
    pub active_lease_holder: Mutex<Option<String>>,
    /// Exclusive hardware lease for mutating SexOS RPCs (prevents fanned-out agent collisions).
    pub mutating_lease: Mutex<()>,
    pub next_stream_id: AtomicU32,
    pub next_rpc_id: AtomicU64,
    pub out_tx: Mutex<Option<mpsc::Sender<Frame>>>,
    pub active_stream: Mutex<Option<Arc<TcpStream>>>,
    pending_rpcs: Mutex<HashMap<u32, PendingRpc>>,
    pub recent_logs: Mutex<VecDeque<String>>,
    pub snapshots: Mutex<VecDeque<String>>,
    /// The agent behind ACP now ("antigravity", "claude" or "codex").
    pub agent: Mutex<String>,
    /// The live session's peer IP, when it last sent anything after authenticating, and
    /// its optional monotonic `instance_gen` from `/data/tether/instance.gen`:
    /// a duplicate Tether without a newer `instance_gen` must not take its place (two copies
    /// preempting each other every few seconds made the link flap on the x17), whereas a
    /// relaunch with a strictly newer `instance_gen` intentionally supersedes the old one.
    pub live_peer: Mutex<Option<(String, Instant, Option<u64>)>>,
    /// Serializes session admission and teardown transitions so concurrent connects or
    /// disconnects cannot interleave and clobber a newer session's shared state.
    session_mu: Mutex<()>,
}

impl BridgeState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            connected: AtomicBool::new(false),
            session_gen: AtomicU64::new(0),
            peer_addr: Mutex::new(None),
            capability_mode: Mutex::new(CapabilityMode::Observe),
            kill_switch_active: AtomicBool::new(false),
            active_lease_holder: Mutex::new(None),
            mutating_lease: Mutex::new(()),
            next_stream_id: AtomicU32::new(STREAM_RPC_START),
            next_rpc_id: AtomicU64::new(1),
            out_tx: Mutex::new(None),
            active_stream: Mutex::new(None),
            pending_rpcs: Mutex::new(HashMap::new()),
            recent_logs: Mutex::new(VecDeque::new()),
            snapshots: Mutex::new(VecDeque::new()),
            agent: Mutex::new(String::from("antigravity")),
            live_peer: Mutex::new(None),
            session_mu: Mutex::new(()),
        })
    }

    pub fn send_frame(&self, frame: Frame) -> Result<(), String> {
        let guard = self.out_tx.lock().unwrap();
        if let Some(tx) = guard.as_ref() {
            tx.send(frame)
                .map_err(|_| String::from("SexOS session writer closed"))
        } else {
            Err(String::from("SexOS is not connected"))
        }
    }

    pub fn status_json(&self) -> String {
        let connected = self.connected.load(Ordering::SeqCst);
        let peer = self.peer_addr.lock().unwrap().clone().unwrap_or_default();
        let cap = *self.capability_mode.lock().unwrap();
        let killed = self.kill_switch_active.load(Ordering::SeqCst);
        let lease = self
            .active_lease_holder
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_default();
        format!(
            "{{\"connected\":{},\"peer\":\"{}\",\"capability\":\"{}\",\"kill_switch\":{},\"active_lease\":\"{}\",\"agent\":\"{}\"}}",
            connected,
            json_escape(&peer),
            cap.label(),
            killed,
            json_escape(&lease),
            json_escape(&self.agent.lock().unwrap())
        )
    }

    /// Executes a typed RPC against the connected SexOS machine, enforcing hardware leases.
    pub fn call_rpc(
        &self,
        method_name: &str,
        params_json: &str,
        caller: &str,
        timeout: Duration,
    ) -> String {
        let id = self.next_rpc_id.fetch_add(1, Ordering::SeqCst);
        if method_name == "status" {
            return rpc_ok_json(id, &self.status_json());
        }
        if !self.connected.load(Ordering::SeqCst) {
            return rpc_err_json(id, "not_connected", "SexOS Tether app is not connected");
        }
        if self.kill_switch_active.load(Ordering::SeqCst) {
            return rpc_err_json(id, "kill_switch", "SexOS hardware kill switch is active");
        }
        let Some(method) = RpcMethod::from_name(method_name) else {
            return rpc_err_json(id, "unknown_method", "Unknown Tether RPC method");
        };

        let cap = *self.capability_mode.lock().unwrap();
        if !cap.allows(method) {
            return rpc_err_json(
                id,
                "capability_denied",
                &format!(
                    "Method '{}' requires '{}' mode on SexOS (current: '{}')",
                    method.as_name(),
                    method.required_capability().label(),
                    cap.label()
                ),
            );
        }

        // Long operations get the time they need whatever the caller asked: a streamed
        // write or hot swap moves megabytes over Wi-Fi, an update hashes and writes 32 MiB.
        let timeout = timeout.max(match method {
            RpcMethod::FsWrite | RpcMethod::Hotswap => Duration::from_secs(600),
            RpcMethod::OtaPush => Duration::from_secs(900),
            // The app waits up to 300 s for the console line to end.
            RpcMethod::Console => Duration::from_secs(330),
            _ => Duration::from_secs(0),
        });

        // ota_push with `dir`: a release folder on this host (sexos-update.txt, .sig and
        // sexos-boot.img, as `tools/sexos-release sign` writes it). Its files go to SexOS
        // first; then Files checks the signature and writes the other slot.
        if method == RpcMethod::OtaPush {
            if let Some(dir) = json_get_str(params_json, "dir") {
                let apply = json_get_bool(params_json, "apply").unwrap_or(true);
                let files: &[(&str, &str)] = if apply {
                    &[
                        ("sexos-update.txt", "/sexos-update.txt"),
                        ("sexos-update.sig", "/sexos-update.sig"),
                        ("sexos-boot.img", "/sexos-boot.img"),
                    ]
                } else {
                    &[
                        ("sexos-update.txt", "/sexos-update.txt"),
                        ("sexos-update.sig", "/sexos-update.sig"),
                    ]
                };
                for (name, dest) in files {
                    let local = std::path::Path::new(&dir).join(name);
                    if !local.is_file() {
                        return rpc_err_json(
                            id,
                            "local_read_failed",
                            &format!("{} is missing", local.display()),
                        );
                    }
                    let p = format!(
                        "{{\"path\":\"{}\",\"local_path\":\"{}\"}}",
                        dest,
                        json_escape(&local.display().to_string())
                    );
                    let r = self.call_rpc("fs_write", &p, caller, Duration::from_secs(600));
                    if r.contains("\"ok\":false") {
                        return r;
                    }
                }
                let p = format!(
                    "{{\"index\":\"/sexos-update.txt\",\"sig\":\"/sexos-update.sig\",\"image\":\"/sexos-boot.img\",\"apply\":{}}}",
                    apply
                );
                return self.call_rpc("ota_push", &p, caller, timeout);
            }
        }

        // For Screenshot, trigger Spindle's native `capture /tether-shot.png` if the
        // Spindle tether inbox exists on this host so we always grab a fresh frame.
        if method == RpcMethod::Screenshot {
            let inbox = std::path::Path::new("sexwork/tether/logs/inbox.txt");
            if inbox.exists() {
                if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(inbox) {
                    let _ = writeln!(f, "rm /tether-shot.png");
                    let _ = writeln!(f, "capture /tether-shot.png");
                    let _ = f.flush();
                    thread::sleep(Duration::from_millis(2000));
                }
            }
        }

        // Prepare optional binary payload streaming for `fs_write` (local_path/base64)
        // and `hotswap` (when elf_path/local_path points to a readable host file).
        let mut stream_bytes: Option<Vec<u8>> = None;
        let effective_params: String = match method {
            RpcMethod::FsWrite => {
                let local_path = json_get_str(params_json, "local_path");
                let b64 = json_get_str(params_json, "base64");
                if local_path.is_some() || b64.is_some() {
                    let dest_path = json_get_str(params_json, "path").unwrap_or_default();
                    if dest_path.is_empty() {
                        return rpc_err_json(id, "bad_args", "Missing destination 'path'");
                    }
                    let raw = if let Some(lp) = local_path {
                        match std::fs::read(&lp) {
                            Ok(data) => data,
                            Err(e) => {
                                return rpc_err_json(
                                    id,
                                    "local_read_failed",
                                    &format!("Could not read local_path '{}': {}", lp, e),
                                );
                            }
                        }
                    } else {
                        match decode_base64(b64.as_deref().unwrap_or("")) {
                            Ok(data) => data,
                            Err(e) => {
                                return rpc_err_json(id, "bad_base64", e);
                            }
                        }
                    };
                    let checksum = fnv64(&raw);
                    let total = raw.len();
                    stream_bytes = Some(raw);
                    format!(
                        "{{\"path\":\"{}\",\"stream\":true,\"size\":{},\"fnv64\":\"{:016x}\"}}",
                        json_escape(&dest_path),
                        total,
                        checksum
                    )
                } else if params_json.trim().is_empty() {
                    String::from("{}")
                } else {
                    String::from(params_json)
                }
            }
            RpcMethod::Hotswap => {
                let server = json_get_str(params_json, "server").unwrap_or_default();
                if server.is_empty() {
                    return rpc_err_json(id, "bad_args", "Missing 'server' name or PD");
                }
                let elf_path = json_get_str(params_json, "local_path")
                    .or_else(|| json_get_str(params_json, "elf_path"))
                    .unwrap_or_default();
                if elf_path.is_empty() {
                    return rpc_err_json(id, "bad_args", "Missing 'elf_path'");
                }
                if std::path::Path::new(&elf_path).is_file() {
                    let raw = match std::fs::read(&elf_path) {
                        Ok(data) => data,
                        Err(e) => {
                            return rpc_err_json(
                                id,
                                "local_read_failed",
                                &format!("Could not read ELF '{}': {}", elf_path, e),
                            );
                        }
                    };
                    if raw.is_empty() || raw.len() > HOTSWAP_MAX_BYTES {
                        return rpc_err_json(
                            id,
                            "bad_elf",
                            &format!(
                                "ELF size {} out of bounds (1..={})",
                                raw.len(),
                                HOTSWAP_MAX_BYTES
                            ),
                        );
                    }
                    if raw.len() < 4 || &raw[..4] != b"\x7fELF" {
                        return rpc_err_json(
                            id,
                            "bad_elf",
                            "File does not begin with ELF magic (\\x7fELF)",
                        );
                    }
                    let checksum = fnv64(&raw);
                    let total = raw.len();
                    stream_bytes = Some(raw);
                    format!(
                        "{{\"server\":\"{}\",\"stream\":true,\"size\":{},\"fnv64\":\"{:016x}\"}}",
                        json_escape(&server),
                        total,
                        checksum
                    )
                } else if params_json.trim().is_empty() {
                    String::from("{}")
                } else {
                    String::from(params_json)
                }
            }
            _ => {
                if params_json.trim().is_empty() {
                    String::from("{}")
                } else {
                    String::from(params_json)
                }
            }
        };

        // Exclusive lease for mutating operations so fanned-out agents never stomp on SexOS.
        let _lease_guard = if method.is_mutating() {
            let guard = self.mutating_lease.lock().unwrap();
            *self.active_lease_holder.lock().unwrap() =
                Some(format!("{}:{}", caller, method.as_name()));
            Some(guard)
        } else {
            None
        };

        let stream_id = self.next_stream_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel();
        let chunks = Arc::new(Mutex::new(Vec::new()));
        self.pending_rpcs.lock().unwrap().insert(
            stream_id,
            PendingRpc {
                tx,
                chunks: Arc::clone(&chunks),
            },
        );

        let payload = format!(
            "{{\"id\":{},\"method\":\"{}\",\"caller\":\"{}\",\"params\":{}}}",
            id,
            method.as_name(),
            json_escape(caller),
            effective_params
        );

        let wait_timeout = if stream_bytes.is_some() {
            timeout.max(Duration::from_secs(120))
        } else {
            timeout
        };

        let mut send_res = self.send_frame(Frame::new(
            stream_id,
            FrameKind::RpcRequest,
            0,
            payload.into_bytes(),
        ));

        if send_res.is_ok() {
            if let Some(bytes) = stream_bytes {
                for chunk in bytes.chunks(STREAM_CHUNK_BYTES) {
                    if let Err(e) = self.send_frame(Frame::new(
                        stream_id,
                        FrameKind::RpcStreamChunk,
                        FLAG_BINARY,
                        chunk.to_vec(),
                    )) {
                        send_res = Err(e);
                        break;
                    }
                }
                if send_res.is_ok() {
                    send_res = self.send_frame(Frame::new(
                        stream_id,
                        FrameKind::RpcStreamEnd,
                        FLAG_END_STREAM,
                        Vec::new(),
                    ));
                }
            }
        }

        let res = match send_res {
            Ok(()) => match rx.recv_timeout(wait_timeout) {
                Ok(reply) => {
                    if method == RpcMethod::Screenshot {
                        let bytes = chunks.lock().unwrap();
                        if !bytes.is_empty() {
                            let ts = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|d| d.as_secs())
                                .unwrap_or(0);
                            let out_path = format!("/tmp/sexos-screenshot-{}.png", ts);
                            match std::fs::write(&out_path, &*bytes) {
                                Ok(()) => rpc_ok_json(
                                    id,
                                    &format!(
                                        "{{\"path\":\"{}\",\"bytes\":{},\"fnv64\":\"{:016x}\"}}",
                                        json_escape(&out_path),
                                        bytes.len(),
                                        tether_proto::auth::fnv64(&bytes)
                                    ),
                                ),
                                Err(e) => rpc_err_json(id, "write_failed", &e.to_string()),
                            }
                        } else {
                            reply
                        }
                    } else {
                        reply
                    }
                }
                Err(_) => {
                    let _ =
                        self.send_frame(Frame::new(stream_id, FrameKind::Cancel, 0, Vec::new()));
                    rpc_err_json(id, "timeout", "Timed out waiting for SexOS RPC response")
                }
            },
            Err(e) => rpc_err_json(id, "send_failed", &e),
        };

        self.pending_rpcs.lock().unwrap().remove(&stream_id);
        if method.is_mutating() {
            *self.active_lease_holder.lock().unwrap() = None;
        }
        res
    }
}

/// Generates a 32-byte nonce on the stack using OS randomness (`/dev/urandom`), monotonic
/// counter, process id, and wall-clock nanoseconds (zero heap allocations).
fn generate_nonce() -> [u8; 32] {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let mut seed = [0u8; 60];
    let _ = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| Read::read_exact(&mut f, &mut seed[..32]));
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    seed[32..48].copy_from_slice(&nanos.to_le_bytes());
    seed[48..52].copy_from_slice(&std::process::id().to_le_bytes());
    seed[52..60].copy_from_slice(&COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    tether_proto::auth::sha256(&seed)
}

pub fn generate_pin() -> String {
    let nonce = generate_nonce();
    let v = u32::from_le_bytes([nonce[0], nonce[1], nonce[2], nonce[3]]) % 1_000_000;
    format!("{:06}", v)
}

/// Encodes a Tether v2 frame header into a stack array without heap allocation.
#[inline]
pub(crate) fn encode_frame_header(frame: &Frame) -> [u8; HEADER_LEN] {
    let sid = frame.stream_id.to_le_bytes();
    let len = (frame.payload.len() as u32).to_le_bytes();
    [
        sid[0],
        sid[1],
        sid[2],
        sid[3],
        frame.kind as u8,
        frame.flags,
        len[0],
        len[1],
        len[2],
        len[3],
    ]
}

/// Writes two contiguous slices via vectored I/O (`writev`), handling partial writes and
/// `EINTR` cleanly with zero heap allocation and zero payload copies.
pub(crate) fn write_all_vectored_pair<W: Write>(w: &mut W, a: &[u8], b: &[u8]) -> io::Result<()> {
    let mut off_a = 0usize;
    let mut off_b = 0usize;
    while off_a < a.len() || off_b < b.len() {
        let written = if off_a < a.len() && off_b < b.len() {
            let slices = [IoSlice::new(&a[off_a..]), IoSlice::new(&b[off_b..])];
            w.write_vectored(&slices)
        } else if off_a < a.len() {
            w.write(&a[off_a..])
        } else {
            w.write(&b[off_b..])
        };
        match written {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole frame",
                ));
            }
            Ok(n) => {
                let rem_a = a.len() - off_a;
                if n <= rem_a {
                    off_a += n;
                } else {
                    off_a = a.len();
                    off_b += n - rem_a;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Zero-allocation, zero-copy wire write for a single `Frame`.
#[inline]
pub(crate) fn write_frame_vectored<W: Write>(w: &mut W, frame: &Frame) -> io::Result<()> {
    let hdr = encode_frame_header(frame);
    write_all_vectored_pair(w, &hdr, &frame.payload)
}

/// Writes `first` plus any immediately queued small frames from `rx`:
/// - Large frames (`> SMALL_FRAME_COALESCE_LIMIT`) go straight through `write_frame_vectored`
///   (zero heap allocation, zero payload memcpy).
/// - Small frames are coalesced into `scratch` (reused across calls) to collapse syscalls.
pub(crate) fn write_frames_batch<W: Write>(
    w: &mut W,
    first: Frame,
    rx: &mpsc::Receiver<Frame>,
    scratch: &mut Vec<u8>,
) -> io::Result<()> {
    if first.payload.len() > SMALL_FRAME_COALESCE_LIMIT {
        return write_frame_vectored(w, &first);
    }
    scratch.clear();
    first.encode(scratch);
    let mut deferred_large: Option<Frame> = None;
    for _ in 1..BATCH_MAX_FRAMES {
        match rx.try_recv() {
            Ok(next) => {
                if next.payload.len() > SMALL_FRAME_COALESCE_LIMIT
                    || scratch.len().saturating_add(HEADER_LEN + next.payload.len())
                        > BATCH_WIRE_LIMIT
                {
                    deferred_large = Some(next);
                    break;
                }
                next.encode(scratch);
            }
            Err(_) => break,
        }
    }
    w.write_all(scratch)?;
    if let Some(large) = deferred_large {
        write_frame_vectored(w, &large)?;
    }
    Ok(())
}

/// Extracts the raw `{...}` JSON object value for `"key"` using a single-pass, zero-allocation
/// lexical scanner that:
/// - ignores `"key"` occurrences inside string values,
/// - requires only JSON ASCII whitespace between `"key"` and `:`,
/// - enforces balanced braces up to `MAX_JSON_DEPTH`,
/// - rejects unescaped C0 control bytes (`< 0x20`), DEL (`0x7F`), and UTF-8 C1 controls
///   (`U+0080..=U+009F`) inside the extracted object, plus any non-ASCII byte outside strings.
pub(crate) fn extract_json_object<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let bytes = json.as_bytes();
    let kb = key.as_bytes();
    if kb.is_empty() || bytes.len() < kb.len() + 4 {
        return None;
    }

    let mut i = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut obj_start: Option<usize> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            let key_end = i + 1 + kb.len();
            if key_end < bytes.len() && &bytes[i + 1..key_end] == kb && bytes[key_end] == b'"' {
                let mut j = key_end + 1;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'{' {
                        obj_start = Some(j);
                        break;
                    }
                    return None;
                }
            }
            in_str = true;
            i += 1;
            continue;
        }
        i += 1;
    }

    let start = obj_start?;
    let mut depth = 0usize;
    let mut in_s = false;
    let mut escaped = false;
    let mut prev = 0u8;
    for (rel, &b) in bytes[start..].iter().enumerate() {
        if in_s {
            if b < 0x20 || b == 0x7F || (prev == 0xC2 && (0x80..=0x9F).contains(&b)) {
                return None;
            }
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_s = false;
            }
            prev = b;
            continue;
        }
        if b >= 0x7F || (b < 0x20 && !matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
            return None;
        }
        match b {
            b'"' => {
                in_s = true;
                prev = b;
            }
            b'{' => {
                depth += 1;
                if depth > MAX_JSON_DEPTH {
                    return None;
                }
            }
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&json[start..=start + rel]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parses a `capability` field from client Hello without integer-truncation privilege escalation.
#[inline]
pub(crate) fn parse_capability_mode(hello_json: &str) -> CapabilityMode {
    json_get_u64(hello_json, "capability")
        .and_then(|v| u8::try_from(v).ok())
        .and_then(CapabilityMode::from_u8)
        .unwrap_or(CapabilityMode::Observe)
}

fn read_frame_blocking(stream: &mut TcpStream, dec: &mut FrameDecoder) -> Result<Frame, String> {
    let mut tmp = [0u8; 4096];
    loop {
        if let Some(frame) = dec
            .next_frame()
            .map_err(|e| format!("decode error: {:?}", e))?
        {
            return Ok(frame);
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("read error: {}", e))?;
        if n == 0 {
            return Err(String::from("peer closed"));
        }
        dec.push(&tmp[..n])
            .map_err(|e| format!("buffer error: {:?}", e))?;
    }
}

/// Reads one newline-delimited UTF-8 line up to `max_bytes`, rejecting unbounded streams.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut String,
    max_bytes: usize,
) -> io::Result<usize> {
    out.clear();
    let mut raw = Vec::new();
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            break;
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if raw.len().saturating_add(take) > max_bytes {
                reader.consume(take);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "control line exceeds max length",
                ));
            }
            raw.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        }
        let take = avail.len();
        if raw.len().saturating_add(take) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control line exceeds max length",
            ));
        }
        raw.extend_from_slice(avail);
        reader.consume(take);
    }
    let n = raw.len();
    if n > 0 {
        match String::from_utf8(raw) {
            Ok(s) => *out = s,
            Err(e) => {
                *out = String::from_utf8_lossy(e.as_bytes()).into_owned();
            }
        }
    }
    Ok(n)
}

/// This computer's tether id, read once.
fn mac_id() -> String {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(crate::discovery::mac_id).clone()
}

fn perform_host_handshake(
    stream: &mut TcpStream,
    dec: &mut FrameDecoder,
    pin: Option<&str>,
) -> Result<(CapabilityMode, Option<u64>), String> {
    // 1. Send magic + Hello
    let mut hello_wire = Vec::with_capacity(128);
    hello_wire.extend_from_slice(&MAGIC);
    // `mac_id`: the app keeps it, and a search after a failed connect takes only this
    // computer's answer (tether-proto discovery).
    let hello_json = format!(
        "{{\"role\":\"host-bridge\",\"version\":{},\"auth_required\":{},\"mac_id\":\"{}\"}}",
        tether_proto::frame::PROTOCOL_VERSION,
        pin.is_some(),
        mac_id()
    );
    Frame::control(FrameKind::Hello, hello_json.into_bytes()).encode(&mut hello_wire);
    stream.write_all(&hello_wire).map_err(|e| e.to_string())?;

    // 2. Receive client Hello
    let client_hello = read_frame_blocking(stream, dec)?;
    if client_hello.kind != FrameKind::Hello {
        return Err(String::from("expected Hello from SexOS client"));
    }
    let hello_text = String::from_utf8_lossy(&client_hello.payload);
    let cap = parse_capability_mode(&hello_text);
    let instance_gen = json_get_u64(&hello_text, "instance_gen");

    // 3. Optional PIN mutual challenge-response
    if let Some(expected_pin) = pin {
        let nonce = generate_nonce();
        let chal = Frame::control(FrameKind::AuthChallenge, nonce.to_vec());
        write_frame_vectored(stream, &chal).map_err(|e| e.to_string())?;

        let resp = read_frame_blocking(stream, dec)?;
        if resp.kind != FrameKind::AuthResponse || resp.payload.len() != 32 {
            let err = Frame::control(FrameKind::AuthErr, b"invalid auth response".to_vec());
            let _ = write_frame_vectored(stream, &err);
            return Err(String::from("invalid auth response frame"));
        }
        let mut tag = [0u8; 32];
        tag.copy_from_slice(&resp.payload);
        if !verify_auth_tag(expected_pin, &nonce, b"sexos-client", &tag) {
            let err = Frame::control(FrameKind::AuthErr, b"invalid pairing PIN".to_vec());
            let _ = write_frame_vectored(stream, &err);
            return Err(String::from("invalid pairing PIN"));
        }
        let host_tag = compute_auth_tag(expected_pin, &nonce, b"host-bridge");
        let ok = Frame::control(FrameKind::AuthOk, host_tag.to_vec());
        write_frame_vectored(stream, &ok).map_err(|e| e.to_string())?;
    } else {
        let ok = Frame::control(FrameKind::AuthOk, Vec::new());
        write_frame_vectored(stream, &ok).map_err(|e| e.to_string())?;
    }

    Ok((cap, instance_gen))
}

enum AcpBackend {
    /// Claude Code headless (`claude -p` with stream-json in and out): one long-lived
    /// conversation, SexOS reachable through this bridge's MCP tools.
    ClaudeStream {
        child: Child,
        stdin: std::process::ChildStdin,
        out_tx: mpsc::Sender<Frame>,
        last_prompt_id: Arc<AtomicU64>,
    },
    /// OpenAI Codex CLI: one `codex exec --json` run per prompt, each later one resuming
    /// the first's thread, SexOS reachable through this bridge's MCP tools.
    CodexExec {
        out_tx: mpsc::Sender<Frame>,
        /// `codex_cmd` followed by `exec` and the fixed options.
        base: Vec<String>,
        workdir: Option<String>,
        /// The Codex thread to resume, once the first run has named it.
        thread: Arc<Mutex<Option<String>>>,
        /// The current prompt's child process paired with its own per-turn active flag so
        /// an exiting older reader can never clobber a newer turn's state.
        running: Arc<Mutex<Option<(Child, Arc<AtomicBool>)>>>,
    },
    AgyStream {
        child: Child,
        stdin: std::process::ChildStdin,
        out_tx: mpsc::Sender<Frame>,
        last_prompt_id: Arc<AtomicU64>,
    },
    Subprocess {
        child: Child,
        stdin: std::process::ChildStdin,
    },
    Mock {
        out_tx: mpsc::Sender<Frame>,
    },
}

fn find_agy_binary() -> Option<String> {
    let candidates = [
        "/Applications/Gemini.app/Contents/Helpers/agy",
        "/Applications/Antigravity.app/Contents/Helpers/agy",
        "agy",
    ];
    for c in candidates {
        if c.starts_with('/') {
            if std::path::Path::new(c).exists() {
                return Some(String::from(c));
            }
        } else if Command::new("which")
            .arg(c)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(String::from(c));
        }
    }
    None
}

/// An ACP `session/update` agent message chunk.
fn acp_text_chunk(session: &str, text: &str) -> Frame {
    Frame::acp(
        format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":\"{}\",\"update\":{{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{{\"type\":\"text\",\"text\":\"{}\"}}}}}}}}",
            session,
            json_escape(text)
        )
        .as_bytes(),
    )
}

/// What the Codex agent is told about where it is (sent with its first message).
const CODEX_CONTEXT: &str = "You are Codex, connected from the SexOS Tether app (a native SexOS GUI) through tether-bridge on the developer's host. SexOS is a pure-Rust single-address-space microkernel OS, not Unix/POSIX. Act on the live SexOS machine only through the sexos-tether MCP tools (sysinfo, logs, fs_read/fs_write, exec, console for system commands such as update, restart and hw, hotswap, screenshot, ota_push); the person at SexOS gates them with the capability tier (Observe/Dev/Full Control) and the F12 kill switch, and SexOS refuses disk and boot writes from remote callers. Keep replies short: they show in a small chat pane on SexOS.";

/// What the Claude agent is told about where it is.
const CLAUDE_CONTEXT: &str = "You are Claude, connected from the SexOS Tether app (a native SexOS GUI) through tether-bridge on the developer's host. SexOS is a pure-Rust single-address-space microkernel OS, not Unix/POSIX. The sexos-tether MCP tools act on the live SexOS machine (sysinfo, logs, fs_read/fs_write, exec, console for system commands such as update, restart and hw, hotswap of servers, screenshot, ota_push for signed A/B updates); the person at SexOS gates them with the capability tier (Observe/Dev/Full Control) and the F12 kill switch. Keep replies short: they show in a small chat pane on SexOS.";

impl AcpBackend {
    /// The backend for `agent` ("claude", else the configured Antigravity/ACP command).
    fn start_agent(cfg: &BridgeConfig, agent: &str, out_tx: mpsc::Sender<Frame>) -> Self {
        if cfg.mock_acp {
            return Self::Mock { out_tx };
        }
        if agent == "claude" {
            return Self::start_claude(cfg, out_tx);
        }
        if agent == "codex" {
            return Self::start_codex(cfg, out_tx);
        }
        Self::start(cfg, out_tx)
    }

    fn start_codex(cfg: &BridgeConfig, out_tx: mpsc::Sender<Frame>) -> Self {
        let mut base = if cfg.codex_cmd.is_empty() {
            vec![String::from("codex")]
        } else {
            cfg.codex_cmd.clone()
        };
        let me = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| String::from("tether-bridge"));
        let control_port = cfg.control_addr.rsplit(':').next().unwrap_or("7179");
        // TOML values for `-c`: the bridge's own MCP server, naming Codex as the caller.
        let toml_str = |v: &str| format!("\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\""));
        base.extend([
            String::from("exec"),
            String::from("--json"),
            String::from("--skip-git-repo-check"),
            // Codex's own shell stays read-only: SexOS is acted on only through the MCP
            // tools, which SexOS gates (capability tier, kill switch, remote refusals).
            String::from("-s"),
            String::from("read-only"),
            String::from("-c"),
            format!("mcp_servers.sexos-tether.command={}", toml_str(&me)),
            String::from("-c"),
            format!(
                "mcp_servers.sexos-tether.args=[\"mcp\",\"--control-port\",{},\"--caller\",\"codex\"]",
                toml_str(control_port)
            ),
        ]);
        eprintln!(
            "tether-bridge: Codex backend ready: {} (one run per prompt)",
            base.join(" ")
        );
        Self::CodexExec {
            out_tx,
            base,
            workdir: cfg.workdir.clone(),
            thread: Arc::new(Mutex::new(None)),
            running: Arc::new(Mutex::new(None)),
        }
    }

    fn start_claude(cfg: &BridgeConfig, out_tx: mpsc::Sender<Frame>) -> Self {
        let claude = if cfg.claude_cmd.is_empty() {
            vec![String::from("claude")]
        } else {
            cfg.claude_cmd.clone()
        };
        let me = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| String::from("tether-bridge"));
        let control_port = cfg.control_addr.rsplit(':').next().unwrap_or("7179");
        let mcp = format!(
            "{{\"mcpServers\":{{\"sexos-tether\":{{\"command\":\"{}\",\"args\":[\"mcp\",\"--control-port\",\"{}\",\"--caller\",\"claude\"]}}}}}}",
            json_escape(&me),
            json_escape(control_port)
        );
        let mut cmd = Command::new(&claude[0]);
        cmd.args(&claude[1..])
            .args([
                "-p",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-partial-messages",
                "--mcp-config",
                &mcp,
                // SexOS's tools are gated on SexOS itself (tier + kill switch); nothing else is
                // allowed without the person at the host.
                "--allowedTools",
                "mcp__sexos-tether",
                "--append-system-prompt",
                CLAUDE_CONTEXT,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(dir) = &cfg.workdir {
            cmd.current_dir(dir);
        }
        match cmd.spawn() {
            Ok(mut child) => {
                eprintln!(
                    "tether-bridge: spawned Claude backend: {}",
                    claude.join(" ")
                );
                let stdin = child.stdin.take().expect("claude stdin");
                let stdout = child.stdout.take().expect("claude stdout");
                let tx = out_tx.clone();
                let last_prompt_id = Arc::new(AtomicU64::new(0));
                let prompt_id = Arc::clone(&last_prompt_id);
                thread::spawn(move || claude_reader(stdout, tx, prompt_id));
                Self::ClaudeStream {
                    child,
                    stdin,
                    out_tx,
                    last_prompt_id,
                }
            }
            Err(e) => {
                eprintln!(
                    "tether-bridge: failed to spawn Claude ({}): {}; falling back to mock ACP",
                    claude.join(" "),
                    e
                );
                let _ = out_tx.send(acp_text_chunk(
                    "claude-live",
                    &format!("[bridge] could not start Claude: {}", e),
                ));
                Self::Mock { out_tx }
            }
        }
    }

    fn start(cfg: &BridgeConfig, out_tx: mpsc::Sender<Frame>) -> Self {
        if cfg.mock_acp {
            return Self::Mock { out_tx };
        }
        // Prefer native `agy --input-format stream-json --output-format stream-json --print=""`
        // when using default `agy acp` or when `agy` is found on macOS.
        let use_agy_stream = cfg.acp_cmd.is_empty()
            || (cfg.acp_cmd.len() == 2 && cfg.acp_cmd[0] == "agy" && cfg.acp_cmd[1] == "acp");
        if use_agy_stream {
            if let Some(agy_bin) = find_agy_binary() {
                let mut cmd = Command::new(&agy_bin);
                cmd.args([
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "--dangerously-skip-permissions",
                    "--print=",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit());
                match cmd.spawn() {
                    Ok(mut child) => {
                        eprintln!(
                            "tether-bridge: spawned real Antigravity backend: {}",
                            agy_bin
                        );
                        let stdin = child.stdin.take().expect("agy stdin");
                        let stdout = child.stdout.take().expect("agy stdout");
                        let tx_reader = out_tx.clone();
                        let last_prompt_id = Arc::new(AtomicU64::new(0));
                        let prompt_id_reader = Arc::clone(&last_prompt_id);
                        thread::spawn(move || {
                            let reader = BufReader::new(stdout);
                            let mut last_tool_step: Option<u64> = None;
                            let mut streamed_any_text = false;
                            for line in reader.lines().map_while(Result::ok) {
                                let trimmed = line.trim();
                                if trimmed.is_empty() {
                                    continue;
                                }
                                let event = json_get_str(trimmed, "event").unwrap_or_default();
                                match event.as_str() {
                                    "step_update" => {
                                        let step_type =
                                            json_get_str(trimmed, "step_type").unwrap_or_default();
                                        let state =
                                            json_get_str(trimmed, "state").unwrap_or_default();
                                        let step_idx =
                                            json_get_u64(trimmed, "step_index").unwrap_or(0);
                                        if step_type == "user_input" {
                                            streamed_any_text = false;
                                            last_tool_step = None;
                                        }
                                        if let Some(delta) = json_get_str(trimmed, "text_delta") {
                                            if !delta.is_empty() {
                                                streamed_any_text = true;
                                                if tx_reader
                                                    .send(acp_text_chunk("agy-live", &delta))
                                                    .is_err()
                                                {
                                                    break;
                                                }
                                            }
                                        }
                                        if !step_type.is_empty()
                                            && step_type != "user_input"
                                            && step_type != "agent_response"
                                            && step_type != "system_message"
                                            && state == "ACTIVE"
                                            && last_tool_step != Some(step_idx)
                                        {
                                            last_tool_step = Some(step_idx);
                                            let title = json_get_str(trimmed, "tool_name")
                                                .or_else(|| json_get_str(trimmed, "name"))
                                                .or_else(|| json_get_str(trimmed, "summary"))
                                                .unwrap_or_else(|| step_type.clone());
                                            eprintln!(
                                                "tether-bridge: [agy step#{}] {} ({})",
                                                step_idx, title, state
                                            );
                                            let tc = format!(
                                                "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":\"agy-live\",\"update\":{{\"sessionUpdate\":\"tool_call_update\",\"toolCallId\":\"step-{}\",\"title\":\"{}\",\"status\":\"running\"}}}}}}",
                                                step_idx,
                                                json_escape(&title)
                                            );
                                            let _ = tx_reader.send(Frame::acp(tc.as_bytes()));
                                        }
                                    }
                                    "result" => {
                                        if !streamed_any_text {
                                            if let Some(resp) = json_get_str(trimmed, "response") {
                                                if !resp.is_empty() {
                                                    let _ = tx_reader
                                                        .send(acp_text_chunk("agy-live", &resp));
                                                }
                                            }
                                        }
                                        if let Some(err) = json_get_str(trimmed, "error") {
                                            if !err.is_empty() {
                                                let msg = format!(
                                                    "{{\"jsonrpc\":\"2.0\",\"error\":{{\"code\":-32000,\"message\":\"{}\"}}}}",
                                                    json_escape(&err)
                                                );
                                                let _ = tx_reader.send(Frame::acp(msg.as_bytes()));
                                            }
                                        }
                                        let pid = prompt_id_reader.load(Ordering::SeqCst);
                                        if pid > 0 {
                                            let done = format!(
                                                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                                                pid
                                            );
                                            let _ = tx_reader.send(Frame::acp(done.as_bytes()));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        });
                        return Self::AgyStream {
                            child,
                            stdin,
                            out_tx,
                            last_prompt_id,
                        };
                    }
                    Err(e) => {
                        eprintln!(
                            "tether-bridge: failed to spawn {}: {}; falling back to mock ACP",
                            agy_bin, e
                        );
                    }
                }
            }
        }
        if cfg.acp_cmd.is_empty() {
            return Self::Mock { out_tx };
        }
        let mut cmd = Command::new(&cfg.acp_cmd[0]);
        if cfg.acp_cmd.len() > 1 {
            cmd.args(&cfg.acp_cmd[1..]);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        match cmd.spawn() {
            Ok(mut child) => {
                let stdin = child.stdin.take().expect("acp stdin");
                let stdout = child.stdout.take().expect("acp stdout");
                thread::spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(Result::ok) {
                        let trimmed = line.trim();
                        if !trimmed.is_empty()
                            && out_tx.send(Frame::acp(trimmed.as_bytes())).is_err()
                        {
                            break;
                        }
                    }
                });
                Self::Subprocess { child, stdin }
            }
            Err(e) => {
                eprintln!(
                    "tether-bridge: failed to spawn ACP backend {:?} ({}); falling back to mock ACP",
                    cfg.acp_cmd, e
                );
                Self::Mock { out_tx }
            }
        }
    }

    fn send_acp_json(&mut self, json: &str) {
        match self {
            Self::CodexExec {
                out_tx,
                base,
                workdir,
                thread,
                running,
            } => {
                let method = json_get_str(json, "method").unwrap_or_default();
                let id = json_get_u64(json, "id").unwrap_or(1);
                let end = |tx: &mpsc::Sender<Frame>, id: u64| {
                    let _ = tx.send(Frame::acp(
                        format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                            id
                        )
                        .as_bytes(),
                    ));
                };
                match method.as_str() {
                    "initialize" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":1,\"agentInfo\":{{\"name\":\"Codex\",\"version\":\"codex-cli\"}}}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/new" => {
                        *thread.lock().unwrap() = None;
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"sessionId\":\"codex-live\"}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/prompt" => {
                        let prompt = json_get_str(json, "text").unwrap_or_default();
                        eprintln!("tether-bridge: [SexOS -> Codex] {}", prompt);
                        let mut slot = running.lock().unwrap();
                        if let Some((child, prev_active)) = slot.as_mut() {
                            if prev_active.load(Ordering::Acquire)
                                && matches!(child.try_wait(), Ok(None))
                            {
                                let _ = out_tx.send(acp_text_chunk(
                                    "codex-live",
                                    "[bridge] Codex is still answering the last message; wait for it to finish.",
                                ));
                                end(out_tx, id);
                                return;
                            }
                        }
                        if let Some((mut finished, _)) = slot.take() {
                            // Previous turn already emitted `end_turn` (or exited); reap
                            // asynchronously if it is still tearing down so we never block
                            // the SexOS TCP session reader loop.
                            if matches!(finished.try_wait(), Ok(None)) {
                                thread::spawn(move || {
                                    let _ = finished.wait();
                                });
                            }
                        }
                        let mut cmd = Command::new(&base[0]);
                        cmd.args(&base[1..]);
                        if let Some(dir) = workdir.as_ref() {
                            cmd.args(["-C", dir]).current_dir(dir);
                        }
                        match thread.lock().unwrap().clone() {
                            Some(t) => {
                                cmd.args(["resume", &t, &prompt]);
                            }
                            None => {
                                cmd.arg(format!("{}\n\n{}", CODEX_CONTEXT, prompt));
                            }
                        }
                        cmd.stdin(Stdio::null())
                            .stdout(Stdio::piped())
                            .stderr(Stdio::piped());
                        match cmd.spawn() {
                            Ok(mut child) => {
                                let stdout = child.stdout.take().expect("codex stdout");
                                let stderr = child.stderr.take().expect("codex stderr");
                                let tx = out_tx.clone();
                                let th = Arc::clone(thread);
                                let turn_active = Arc::new(AtomicBool::new(true));
                                let reader_active = Arc::clone(&turn_active);
                                thread::spawn(move || {
                                    codex_reader(stdout, stderr, tx, th, reader_active, id)
                                });
                                *slot = Some((child, turn_active));
                            }
                            Err(e) => {
                                let _ = out_tx.send(acp_text_chunk(
                                    "codex-live",
                                    &format!("[bridge] could not start Codex ({}): {}", base[0], e),
                                ));
                                end(out_tx, id);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Self::ClaudeStream {
                stdin,
                out_tx,
                last_prompt_id,
                ..
            } => {
                let method = json_get_str(json, "method").unwrap_or_default();
                let id = json_get_u64(json, "id").unwrap_or(1);
                match method.as_str() {
                    "initialize" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":1,\"agentInfo\":{{\"name\":\"Claude\",\"version\":\"claude-code\"}}}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/new" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"sessionId\":\"claude-live\"}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/prompt" => {
                        let prompt = json_get_str(json, "text").unwrap_or_default();
                        last_prompt_id.store(id, Ordering::SeqCst);
                        eprintln!("tether-bridge: [SexOS -> Claude] {}", prompt);
                        let line = format!(
                            "{{\"type\":\"user\",\"message\":{{\"role\":\"user\",\"content\":\"{}\"}}}}",
                            json_escape(&prompt)
                        );
                        if writeln!(stdin, "{}", line).and_then(|_| stdin.flush()).is_err() {
                            let _ = out_tx.send(acp_text_chunk(
                                "claude-live",
                                "[bridge] Claude has exited; switch agents or reconnect to restart it.",
                            ));
                            let _ = out_tx.send(Frame::acp(
                                format!(
                                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                                    id
                                )
                                .as_bytes(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            Self::AgyStream {
                stdin,
                out_tx,
                last_prompt_id,
                ..
            } => {
                let method = json_get_str(json, "method").unwrap_or_default();
                let id = json_get_u64(json, "id").unwrap_or(1);
                match method.as_str() {
                    "initialize" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":1,\"agentInfo\":{{\"name\":\"Antigravity\",\"version\":\"2.0\"}}}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/new" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"sessionId\":\"agy-live\"}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/prompt" => {
                        let prompt = json_get_str(json, "text").unwrap_or_default();
                        last_prompt_id.store(id, Ordering::SeqCst);
                        eprintln!("tether-bridge: [SexOS -> Antigravity] {}", prompt);
                        let ndjson = format!(
                            "{{\"event\":\"user\",\"message\":{{\"content\":\"{}\"}}}}",
                            json_escape(&prompt)
                        );
                        let _ = writeln!(stdin, "{}", ndjson);
                        let _ = stdin.flush();
                    }
                    _ => {}
                }
            }
            Self::Subprocess { stdin, .. } => {
                let _ = writeln!(stdin, "{}", json.trim());
                let _ = stdin.flush();
            }
            Self::Mock { out_tx } => {
                let method = json_get_str(json, "method").unwrap_or_default();
                let id = json_get_u64(json, "id").unwrap_or(1);
                match method.as_str() {
                    "initialize" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":1,\"agentInfo\":{{\"name\":\"Antigravity (Mock ACP)\",\"version\":\"2.0.0\"}}}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/new" => {
                        let reply = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"sessionId\":\"sexos-mock-1\"}}}}",
                            id
                        );
                        let _ = out_tx.send(Frame::acp(reply.as_bytes()));
                    }
                    "session/prompt" => {
                        let prompt = json_get_str(json, "text").unwrap_or_default();
                        let chunk = acp_text_chunk(
                            "sexos-mock-1",
                            &format!("[Antigravity ACP Bridge] Received: {}", prompt),
                        );
                        let done = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                            id
                        );
                        let _ = out_tx.send(chunk);
                        let _ = out_tx.send(Frame::acp(done.as_bytes()));
                    }
                    _ => {}
                }
            }
        }
    }
}

impl Drop for AcpBackend {
    fn drop(&mut self) {
        match self {
            Self::AgyStream { child, .. }
            | Self::Subprocess { child, .. }
            | Self::ClaudeStream { child, .. } => {
                let _ = child.kill();
                let _ = child.wait();
            }
            Self::CodexExec { running, .. } => {
                if let Some((mut child, active)) = running.lock().unwrap().take() {
                    active.store(false, Ordering::Release);
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            Self::Mock { .. } => {}
        }
    }
}

/// Turns one `codex exec --json` run's events into ACP updates: agent messages as
/// message chunks, MCP tool calls as tool-call updates, the turn's end as the prompt's
/// answer (exactly once, also when the run dies early).
fn codex_reader(
    stdout: std::process::ChildStdout,
    stderr: std::process::ChildStderr,
    tx: mpsc::Sender<Frame>,
    thread: Arc<Mutex<Option<String>>>,
    turn_active: Arc<AtomicBool>,
    prompt_id: u64,
) {
    // Codex prints why it could not run (bad model, unknown thread...) on stderr, not as
    // an event: keep its last line for the chat if the turn never ends properly.
    let last_err = Arc::new(Mutex::new(String::new()));
    let keep = Arc::clone(&last_err);
    let err_reader = thread::spawn(move || {
        for l in BufReader::new(stderr).lines().map_while(Result::ok) {
            if !l.trim().is_empty() {
                *keep.lock().unwrap() = l.trim().chars().take(400).collect();
            }
        }
    });
    let reader = BufReader::new(stdout);
    let mut ended = false;
    let done = |tx: &mpsc::Sender<Frame>, active: &AtomicBool| {
        active.store(false, Ordering::Release);
        let _ = tx.send(Frame::acp(
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                prompt_id
            )
            .as_bytes(),
        ));
    };
    for line in reader.lines().map_while(Result::ok) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let ty = json_get_str(line, "type").unwrap_or_default();
        // The item's own fields, past `"item":`.
        let item = line.find("\"item\"").map(|at| &line[at..]).unwrap_or("");
        let item_ty = json_get_str(item, "type").unwrap_or_default();
        match ty.as_str() {
            "thread.started" => {
                if let Some(t) = json_get_str(line, "thread_id") {
                    *thread.lock().unwrap() = Some(t);
                }
            }
            "item.started" if item_ty == "mcp_tool_call" => {
                let tool = json_get_str(item, "tool").unwrap_or_else(|| String::from("tool"));
                let tid = json_get_str(item, "id").unwrap_or_default();
                eprintln!("tether-bridge: [codex tool] {}", tool);
                let _ = tx.send(Frame::acp(
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":\"codex-live\",\"update\":{{\"sessionUpdate\":\"tool_call_update\",\"toolCallId\":\"{}\",\"title\":\"{}\",\"status\":\"running\"}}}}}}",
                        json_escape(&tid),
                        json_escape(&tool)
                    )
                    .as_bytes(),
                ));
            }
            "item.completed" if item_ty == "agent_message" => {
                if let Some(text) = json_get_str(item, "text").filter(|t| !t.is_empty()) {
                    let _ = tx.send(acp_text_chunk("codex-live", &text));
                }
            }
            "turn.completed" if !ended => {
                ended = true;
                done(&tx, &turn_active);
            }
            "turn.failed" | "error" if !ended => {
                let why = json_get_str(line, "message")
                    .unwrap_or_else(|| String::from("Codex reported an error"));
                let _ = tx.send(acp_text_chunk("codex-live", &format!("[codex] {}", why)));
                if ty == "turn.failed" {
                    ended = true;
                    done(&tx, &turn_active);
                }
            }
            _ => {}
        }
    }
    if !ended {
        let _ = err_reader.join();
        let why = last_err.lock().unwrap().clone();
        let why = if why.is_empty() {
            String::from("Codex stopped without answering.")
        } else {
            why
        };
        let _ = tx.send(acp_text_chunk("codex-live", &format!("[codex] {}", why)));
        done(&tx, &turn_active);
    } else {
        turn_active.store(false, Ordering::Release);
    }
}

/// Parses one Claude Code `stream-json` line into zero or more ACP `Frame`s via `emit`,
/// avoiding per-line `Vec<Frame>` allocations and safely advancing on `TOOL_USE_MARKER.len()`
/// (fixing an OOB / UTF-8 boundary panic on short or multibyte `"type":"tool_use"` objects).
/// Returns `false` if `emit` reported a closed downstream channel.
pub(crate) fn parse_claude_line(
    line: &str,
    streamed: &mut bool,
    prompt_id: u64,
    emit: &mut impl FnMut(Frame) -> bool,
) -> bool {
    let line = line.trim();
    if line.is_empty() {
        return true;
    }
    let ty = json_get_str(line, "type").unwrap_or_default();
    match ty.as_str() {
        "stream_event" if line.contains("\"text_delta\"") => {
            if let Some(text) = line
                .find("\"delta\"")
                .and_then(|at| json_get_str(&line[at..], "text"))
                .filter(|t| !t.is_empty())
            {
                *streamed = true;
                return emit(acp_text_chunk("claude-live", &text));
            }
        }
        "assistant" => {
            let mut rest = line;
            while let Some(at) = rest.find(TOOL_USE_MARKER) {
                let block = &rest[at..];
                let name = json_get_str(block, "name").unwrap_or_else(|| String::from("tool"));
                let tid = json_get_str(block, "id").unwrap_or_default();
                eprintln!("tether-bridge: [claude tool] {}", name);
                let frame = Frame::acp(
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":\"claude-live\",\"update\":{{\"sessionUpdate\":\"tool_call_update\",\"toolCallId\":\"{}\",\"title\":\"{}\",\"status\":\"running\"}}}}}}",
                        json_escape(&tid),
                        json_escape(&name)
                    )
                    .as_bytes(),
                );
                if !emit(frame) {
                    return false;
                }
                rest = &block[TOOL_USE_MARKER.len()..];
            }
        }
        "result" => {
            if !*streamed {
                if let Some(text) = json_get_str(line, "result").filter(|t| !t.is_empty()) {
                    if !emit(acp_text_chunk("claude-live", &text)) {
                        return false;
                    }
                }
            }
            if json_get_bool(line, "is_error") == Some(true) {
                let why = json_get_str(line, "result")
                    .or_else(|| json_get_str(line, "subtype"))
                    .unwrap_or_else(|| String::from("Claude reported an error"));
                let err_frame = Frame::acp(
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"error\":{{\"code\":-32000,\"message\":\"{}\"}}}}",
                        json_escape(&why)
                    )
                    .as_bytes(),
                );
                if !emit(err_frame) {
                    return false;
                }
            }
            if prompt_id > 0 {
                let done = Frame::acp(
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"stopReason\":\"end_turn\"}}}}",
                        prompt_id
                    )
                    .as_bytes(),
                );
                if !emit(done) {
                    return false;
                }
            }
            *streamed = false;
        }
        _ => {}
    }
    true
}

/// Turns Claude Code's stream-json events into ACP updates: text deltas as message
/// chunks, tool uses as tool-call updates, the turn's result as the prompt's answer.
fn claude_reader(
    stdout: std::process::ChildStdout,
    tx: mpsc::Sender<Frame>,
    prompt_id: Arc<AtomicU64>,
) {
    let reader = BufReader::new(stdout);
    let mut streamed = false;
    for line in reader.lines().map_while(Result::ok) {
        let pid = prompt_id.load(Ordering::SeqCst);
        if !parse_claude_line(&line, &mut streamed, pid, &mut |f| tx.send(f).is_ok()) {
            return;
        }
    }
}

fn spawn_control_server(
    control_addr: String,
    state: Arc<BridgeState>,
) -> Result<TcpListener, String> {
    let listener = TcpListener::bind(&control_addr).map_err(|e| e.to_string())?;
    let listener_clone = listener.try_clone().map_err(|e| e.to_string())?;
    thread::spawn(move || {
        for conn in listener_clone.incoming().flatten() {
            let st = Arc::clone(&state);
            thread::spawn(move || {
                handle_control_client(conn, st);
            });
        }
    });
    Ok(listener)
}

fn handle_control_client(stream: TcpStream, state: Arc<BridgeState>) {
    let stream = Arc::new(stream);
    let mut reader = BufReader::new(&*stream);
    let mut line = String::new();
    while let Ok(n) = read_bounded_line(&mut reader, &mut line, MAX_CONTROL_LINE_BYTES) {
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let method = json_get_str(trimmed, "method").unwrap_or_else(|| String::from("status"));
            let caller = json_get_str(trimmed, "caller").unwrap_or_else(|| String::from("cli"));
            let timeout_ms = json_get_u64(trimmed, "timeout_ms").unwrap_or(15_000);
            let reply = if method == "wave_event" {
                let _ = state.send_frame(Frame::control(
                    FrameKind::WaveEvent,
                    trimmed.as_bytes().to_vec(),
                ));
                rpc_ok_json(0, "{\"sent\":true}")
            } else if method == "snapshot_event" {
                let mut snaps = state.snapshots.lock().unwrap();
                if snaps.len() >= MAX_SNAPSHOTS {
                    snaps.pop_front();
                }
                snaps.push_back(String::from(trimmed));
                drop(snaps);
                let _ = state.send_frame(Frame::control(
                    FrameKind::SnapshotEvent,
                    trimmed.as_bytes().to_vec(),
                ));
                rpc_ok_json(0, "{\"sent\":true}")
            } else {
                // Pass through raw params slice if present, else `{}`
                let params = extract_json_object(trimmed, "params").unwrap_or("{}");
                state.call_rpc(&method, params, &caller, Duration::from_millis(timeout_ms))
            };
            let mut w = &*stream;
            let _ = writeln!(w, "{}", reply);
            let _ = w.flush();
        }
    }
}

fn dispatch_incoming_frame(
    frame: Frame,
    acp: &mut AcpBackend,
    cfg: &BridgeConfig,
    state: &BridgeState,
    out_tx: &mpsc::Sender<Frame>,
) {
    match frame.kind {
        FrameKind::AcpJson => {
            if let Ok(s) = core::str::from_utf8(&frame.payload) {
                // The app picks the agent: the old backend ends, the new one starts.
                if json_get_str(s, "method").as_deref() == Some("tether/agent") {
                    let agent = json_get_str(s, "agent").unwrap_or_else(|| cfg.agent.clone());
                    let agent = match agent.as_str() {
                        "claude" | "codex" => agent,
                        _ => String::from("antigravity"),
                    };
                    eprintln!("tether-bridge: SexOS selected agent {}", agent);
                    *acp = AcpBackend::start_agent(cfg, &agent, out_tx.clone());
                    *state.agent.lock().unwrap() = agent.clone();
                    let id = json_get_u64(s, "id").unwrap_or(0);
                    let _ = out_tx.send(Frame::acp(
                        format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"agent\":\"{}\"}}}}",
                            id, agent
                        )
                        .as_bytes(),
                    ));
                    return;
                }
                acp.send_acp_json(s);
            }
        }
        FrameKind::RpcStreamChunk => {
            if let Some(pending) = state.pending_rpcs.lock().unwrap().get(&frame.stream_id) {
                let mut buf = pending.chunks.lock().unwrap();
                if buf.len().saturating_add(frame.payload.len()) <= MAX_RPC_STREAM_BYTES {
                    buf.extend_from_slice(&frame.payload);
                }
            }
        }
        FrameKind::RpcResponse => {
            let reply = String::from_utf8_lossy(&frame.payload).into_owned();
            if let Some(pending) = state.pending_rpcs.lock().unwrap().remove(&frame.stream_id) {
                let _ = pending.tx.send(reply);
            }
        }
        FrameKind::CapabilitySync => {
            if let Some(&b) = frame.payload.first() {
                if let Some(new_cap) = CapabilityMode::from_u8(b) {
                    *state.capability_mode.lock().unwrap() = new_cap;
                    eprintln!(
                        "tether-bridge: SexOS capability changed to {}",
                        new_cap.label()
                    );
                }
            }
        }
        FrameKind::KillSwitch => {
            let active = frame.payload.first().copied().unwrap_or(1) != 0;
            state.kill_switch_active.store(active, Ordering::SeqCst);
            eprintln!("tether-bridge: SexOS kill switch = {}", active);
            if active {
                let mut pending = state.pending_rpcs.lock().unwrap();
                for (_, p) in pending.drain() {
                    let _ = p.tx.send(rpc_err_json(
                        0,
                        "kill_switch",
                        "Aborted by SexOS Kill Switch",
                    ));
                }
            }
        }
        FrameKind::LogEvent => {
            let line = String::from_utf8_lossy(&frame.payload).into_owned();
            let mut logs = state.recent_logs.lock().unwrap();
            if logs.len() >= MAX_RECENT_LOGS {
                logs.pop_front();
            }
            logs.push_back(line);
        }
        FrameKind::Heartbeat => {
            // Only reply to explicit Ping frames; never echo Pong (prevents infinite ping-pong).
            // Bound echoed payload to prevent reflection amplification.
            if frame.payload.first() == Some(&HEARTBEAT_PING) {
                let bounded = &frame.payload[..frame.payload.len().min(MAX_HEARTBEAT_ECHO_BYTES)];
                let _ = out_tx.send(Frame::heartbeat_pong(bounded));
            }
        }
        _ => {
            if (frame.flags & FLAG_ERROR) != 0 {
                eprintln!("tether-bridge: error frame on stream {}", frame.stream_id);
            }
        }
    }
}

pub fn handle_sexos_session(
    mut stream: TcpStream,
    peer: String,
    cfg: &BridgeConfig,
    state: Arc<BridgeState>,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));

    let mut dec = FrameDecoder::new(true);
    let (cap, instance_gen) =
        match perform_host_handshake(&mut stream, &mut dec, cfg.pin.as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("tether-bridge: handshake failed with {}: {}", peer, e);
                let _ = stream.shutdown(Shutdown::Both);
                return;
            }
        };

    // Atomic admission under `session_mu`:
    // A live session from the same machine (another copy of the app) keeps the link
    // UNLESS the newcomer carries a strictly newer monotonic `instance_gen` (intentional
    // single-instance relaunch/replace). A session that has gone quiet (no frame for
    // DUPLICATE_LIVE) is taken over as before: that is a reconnect.
    let ip = peer
        .rsplit_once(':')
        .map(|(h, _)| String::from(h))
        .unwrap_or_else(|| peer.clone());
    let stream = Arc::new(stream);
    let (out_tx, out_rx) = mpsc::channel::<Frame>();
    let (my_gen, old_stream) = {
        let _guard = state.session_mu.lock().unwrap();
        if let Some((live_ip, at, live_gen)) = state.live_peer.lock().unwrap().clone() {
            if live_ip == ip
                && at.elapsed() < DUPLICATE_LIVE
                && state.connected.load(Ordering::SeqCst)
            {
                let supersedes = match (instance_gen, live_gen) {
                    (Some(new_g), Some(old_g)) => new_g > old_g,
                    (Some(_), None) => true,
                    _ => false,
                };
                if !supersedes {
                    eprintln!(
                        "tether-bridge: refused {} (instance_gen={:?}): another Tether on that machine is connected and live (live_gen={:?})",
                        peer, instance_gen, live_gen
                    );
                    let _ = stream.shutdown(Shutdown::Both);
                    return;
                }
                eprintln!(
                    "tether-bridge: {} (instance_gen={:?}) supersedes live session (live_gen={:?})",
                    peer, instance_gen, live_gen
                );
            }
        }
        let my_gen = state.session_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let old = state
            .active_stream
            .lock()
            .unwrap()
            .replace(Arc::clone(&stream));
        state.connected.store(true, Ordering::SeqCst);
        state.kill_switch_active.store(false, Ordering::SeqCst);
        *state.peer_addr.lock().unwrap() = Some(peer.clone());
        *state.capability_mode.lock().unwrap() = cap;
        *state.out_tx.lock().unwrap() = Some(out_tx.clone());
        if instance_gen.is_some() {
            *state.live_peer.lock().unwrap() = Some((ip.clone(), Instant::now(), instance_gen));
        }
        (my_gen, old)
    };

    // Preempt any prior live session immediately (outside `session_mu`) so its reader &
    // writer threads wake up, drop their TcpStream refs, and never leak TCP FDs.
    if let Some(old_stream) = old_stream {
        let _ = old_stream.shutdown(Shutdown::Both);
    }

    eprintln!(
        "tether-bridge: SexOS connected from {} (gen={}, instance_gen={:?}, capability: {})",
        peer,
        my_gen,
        instance_gen,
        cap.label()
    );

    let session_closed = Arc::new(AtomicBool::new(false));
    let write_stream = Arc::clone(&stream);
    let writer_closed = Arc::clone(&session_closed);
    let writer_handle = thread::spawn(move || {
        let mut ping_seq: u64 = 1;
        let mut scratch = Vec::with_capacity(4096);
        loop {
            if writer_closed.load(Ordering::SeqCst) {
                break;
            }
            match out_rx.recv_timeout(HEARTBEAT_INTERVAL) {
                Ok(frame) => {
                    if writer_closed.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut w = &*write_stream;
                    if write_frames_batch(&mut w, frame, &out_rx, &mut scratch).is_err() {
                        writer_closed.store(true, Ordering::SeqCst);
                        let _ = write_stream.shutdown(Shutdown::Both);
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if writer_closed.load(Ordering::SeqCst) {
                        break;
                    }
                    let ping = Frame::heartbeat_ping(ping_seq);
                    ping_seq = ping_seq.wrapping_add(1);
                    let mut w = &*write_stream;
                    if write_frame_vectored(&mut w, &ping).is_err() {
                        writer_closed.store(true, Ordering::SeqCst);
                        let _ = write_stream.shutdown(Shutdown::Both);
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let first_agent = cfg.agent.clone();
    let mut acp = AcpBackend::start_agent(cfg, &first_agent, out_tx.clone());
    *state.agent.lock().unwrap() = first_agent;

    // Drain any frames already buffered in `dec` from the handshake read.
    while let Ok(Some(frame)) = dec.next_frame() {
        dispatch_incoming_frame(frame, &mut acp, cfg, &state, &out_tx);
    }

    let mut tmp = [0u8; 8192];
    let mut last_rx = Instant::now();
    let disconnect_reason: String;
    loop {
        if session_closed.load(Ordering::SeqCst) {
            disconnect_reason = String::from("writer closed");
            break;
        }
        let mut r = &*stream;
        match r.read(&mut tmp) {
            Ok(0) => {
                disconnect_reason = String::from("peer closed (EOF)");
                break;
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if session_closed.load(Ordering::SeqCst)
                    || state.session_gen.load(Ordering::SeqCst) != my_gen
                {
                    disconnect_reason = String::from("preempted");
                    break;
                }
                if last_rx.elapsed() >= SESSION_IDLE_TIMEOUT {
                    disconnect_reason = String::from("heartbeat timeout (45s idle)");
                    break;
                }
                continue;
            }
            Err(e) => {
                disconnect_reason = format!("read error: {}", e);
                break;
            }
            Ok(n) => {
                last_rx = Instant::now();
                if state.session_gen.load(Ordering::SeqCst) == my_gen {
                    let mut live = state.live_peer.lock().unwrap();
                    match live.as_mut() {
                        Some((cur_ip, at, cur_gen))
                            if cur_ip == &ip && *cur_gen == instance_gen =>
                        {
                            *at = last_rx;
                        }
                        _ => {
                            *live = Some((ip.clone(), last_rx, instance_gen));
                        }
                    }
                }
                if let Err(e) = dec.push(&tmp[..n]) {
                    disconnect_reason = format!("buffer error: {:?}", e);
                    break;
                }
                let mut decode_err = None;
                loop {
                    match dec.next_frame() {
                        Ok(Some(frame)) => {
                            dispatch_incoming_frame(frame, &mut acp, cfg, &state, &out_tx);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            decode_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = decode_err {
                    disconnect_reason = format!("decode error: {:?}", e);
                    break;
                }
            }
        }
    }

    // Signal writer to exit and shut down socket before joining.
    session_closed.store(true, Ordering::SeqCst);
    let _ = stream.shutdown(Shutdown::Both);

    // Atomic teardown under `session_mu`: only clear shared state if no newer session has
    // already preempted us.
    {
        let _guard = state.session_mu.lock().unwrap();
        if state.session_gen.load(Ordering::SeqCst) == my_gen {
            state.connected.store(false, Ordering::SeqCst);
            *state.peer_addr.lock().unwrap() = None;
            *state.out_tx.lock().unwrap() = None;
            *state.active_stream.lock().unwrap() = None;
            *state.live_peer.lock().unwrap() = None;
        }
    }

    // CRITICAL: drop `acp` (kills child & closes its stdout reader's `out_tx` clone)
    // and our own `out_tx` BEFORE joining `writer_handle` so `out_rx` disconnects
    // immediately and `writer_handle` drops its `Arc<TcpStream>` with zero FD leaks.
    drop(acp);
    drop(out_tx);
    drop(stream);
    let _ = writer_handle.join();
    eprintln!(
        "tether-bridge: SexOS {} (gen={}) disconnected ({})",
        peer, my_gen, disconnect_reason
    );
}

pub fn run_serve(cfg: BridgeConfig) -> Result<(), String> {
    let state = BridgeState::new();
    let _ctrl = spawn_control_server(cfg.control_addr.clone(), Arc::clone(&state))?;
    let listener = TcpListener::bind(&cfg.listen_addr).map_err(|e| e.to_string())?;
    eprintln!("tether-bridge v2 listening on {}", cfg.listen_addr);
    if let Ok(addr) = listener.local_addr() {
        crate::discovery::start(addr.port(), &mac_id());
    }
    eprintln!(
        "  control port : {} (for `tether-bridge mcp` & CLI)",
        cfg.control_addr
    );
    if let Some(pin) = &cfg.pin {
        eprintln!("  pairing PIN  : {}  (enter in SexOS Tether app)", pin);
    } else {
        eprintln!("  pairing PIN  : DISABLED (--no-auth lab mode)");
    }
    eprintln!(
        "  ACP backend  : {}",
        if cfg.mock_acp {
            "mock-acp".to_string()
        } else {
            cfg.acp_cmd.join(" ")
        }
    );

    let cfg = Arc::new(cfg);
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let peer = stream
                    .peer_addr()
                    .map(|a| a.to_string())
                    .unwrap_or_else(|_| String::from("unknown"));
                let st = Arc::clone(&state);
                let cfg_c = Arc::clone(&cfg);
                thread::spawn(move || {
                    handle_sexos_session(stream, peer, &cfg_c, st);
                });
            }
            Err(e) => eprintln!("tether-bridge: accept error: {}", e),
        }
    }
    Ok(())
}

/// Sends a single JSON command to a running `tether-bridge serve` control port.
pub fn control_call(control_addr: &str, req_json: &str) -> Result<String, String> {
    if req_json.bytes().any(|b| b == b'\n' || b == b'\r' || b == 0) {
        return Err(String::from(
            "control request must be a single line without NUL/CR/LF",
        ));
    }
    let mut stream = TcpStream::connect(control_addr)
        .map_err(|e| format!("could not connect to tether-bridge at {}: {}", control_addr, e))?;
    writeln!(stream, "{}", req_json).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    read_bounded_line(&mut reader, &mut line, MAX_CONTROL_LINE_BYTES)
        .map_err(|e| e.to_string())?;
    Ok(line.trim().to_string())
}

/// Starts an ephemeral bridge on OS-assigned ports (used by integration tests).
#[cfg(test)]
pub fn start_test_bridge(pin: Option<String>) -> (String, String, Arc<BridgeState>) {
    let state = BridgeState::new();
    let ctrl = spawn_control_server(String::from("127.0.0.1:0"), Arc::clone(&state)).unwrap();
    let ctrl_addr = ctrl.local_addr().unwrap().to_string();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let listen_addr = listener.local_addr().unwrap().to_string();
    let cfg = Arc::new(BridgeConfig {
        listen_addr: listen_addr.clone(),
        control_addr: ctrl_addr.clone(),
        pin,
        acp_cmd: Vec::new(),
        mock_acp: true,
        agent: String::from("antigravity"),
        claude_cmd: Vec::new(),
        codex_cmd: Vec::new(),
        workdir: None,
    });
    let st = Arc::clone(&state);
    thread::spawn(move || {
        let _keep_ctrl = ctrl;
        for conn in listener.incoming() {
            let Ok(stream) = conn else { break };
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_else(|_| String::from("test"));
            let st_c = Arc::clone(&st);
            let cfg_c = Arc::clone(&cfg);
            thread::spawn(move || {
                handle_sexos_session(stream, peer, &cfg_c, st_c);
            });
        }
    });
    (listen_addr, ctrl_addr, state)
}

#[cfg(test)]
mod codex_tests {
    use super::*;
    use std::path::PathBuf;

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A stand-in `codex`: prints `codex exec --json` events, its last argument echoed
    /// in the agent message, so the test sees what each run was asked and whether it resumed.
    fn fake_codex() -> TempFileGuard {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fake-codex-{}-{}.sh",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, concat!(
            "#!/bin/sh\n",
            "for a in \"$@\"; do last=\"$a\"; done\n",
            "case \" $* \" in *\" resume \"*) r=1;; *) r=0;; esac\n",
            "echo '{\"type\":\"thread.started\",\"thread_id\":\"t-123\"}'\n",
            "echo '{\"type\":\"turn.started\"}'\n",
            "echo '{\"type\":\"item.started\",\"item\":{\"id\":\"item_1\",\"type\":\"mcp_tool_call\",\"server\":\"sexos-tether\",\"tool\":\"sysinfo\",\"status\":\"in_progress\"}}'\n",
            "printf '{\"type\":\"item.completed\",\"item\":{\"id\":\"item_2\",\"type\":\"agent_message\",\"text\":\"resume=%s last=%s\"}}\\n' \"$r\" \"$(printf %s \"$last\" | tail -c 5)\"\n",
            "echo '{\"type\":\"turn.completed\",\"usage\":{}}'\n",
        )).unwrap();
        TempFileGuard(path)
    }

    fn collect(rx: &mpsc::Receiver<Frame>, until_id: u64) -> Vec<String> {
        let mut out = Vec::new();
        let end = format!("\"id\":{},\"result\":{{\"stopReason\"", until_id);
        while let Ok(f) = rx.recv_timeout(Duration::from_secs(10)) {
            let s = String::from_utf8_lossy(&f.payload).into_owned();
            let stop = s.contains(&end);
            out.push(s);
            if stop {
                break;
            }
        }
        out
    }

    #[test]
    fn codex_backend_runs_then_resumes_its_thread() {
        let script = fake_codex();
        let (tx, rx) = mpsc::channel();
        let cfg = BridgeConfig {
            listen_addr: String::new(),
            control_addr: String::from("127.0.0.1:0"),
            pin: None,
            acp_cmd: Vec::new(),
            mock_acp: false,
            agent: String::from("codex"),
            claude_cmd: Vec::new(),
            codex_cmd: vec![String::from("/bin/sh"), script.0.display().to_string()],
            workdir: None,
        };
        let mut acp = AcpBackend::start_agent(&cfg, "codex", tx);
        acp.send_acp_json("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}");
        let init = String::from_utf8_lossy(&rx.recv_timeout(Duration::from_secs(5)).unwrap().payload)
            .into_owned();
        assert!(init.contains("\"name\":\"Codex\""), "{init}");
        acp.send_acp_json("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\"}");
        assert!(
            String::from_utf8_lossy(&rx.recv_timeout(Duration::from_secs(5)).unwrap().payload)
                .contains("codex-live")
        );

        acp.send_acp_json(
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/prompt\",\"params\":{\"text\":\"hello\"}}",
        );
        let first = collect(&rx, 3).join("\n");
        assert!(first.contains("\"title\":\"sysinfo\""), "{first}");
        assert!(first.contains("resume=0 last=hello"), "{first}");
        assert!(
            first.contains("\"id\":3,\"result\":{\"stopReason\":\"end_turn\"}"),
            "{first}"
        );

        // Immediately send the second message with ZERO sleep: `turn_active` is already
        // cleared before `end_turn`, so the bridge deterministically reaps and resumes.
        acp.send_acp_json(
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"session/prompt\",\"params\":{\"text\":\"again\"}}",
        );
        let second = collect(&rx, 4).join("\n");
        assert!(second.contains("resume=1 last=again"), "{second}");
        assert!(
            second.contains("\"id\":4,\"result\":{\"stopReason\":\"end_turn\"}"),
            "{second}"
        );
    }

    #[test]
    fn codex_lingering_turn1_cannot_clobber_active_turn2_or_block_turn3() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fake-codex-linger-{}-{}.sh",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(
            &path,
            concat!(
                "#!/bin/sh\n",
                "for a in \"$@\"; do last=\"$a\"; done\n",
                "case \"$last\" in\n",
                "  *linger*)\n",
                "    echo '{\"type\":\"thread.started\",\"thread_id\":\"t-linger\"}'\n",
                "    echo '{\"type\":\"item.completed\",\"item\":{\"id\":\"i1\",\"type\":\"agent_message\",\"text\":\"turn1-done\"}}'\n",
                "    echo '{\"type\":\"turn.completed\",\"usage\":{}}'\n",
                "    sleep 0.15\n",
                "    ;;\n",
                "  *slow*)\n",
                "    sleep 0.60\n",
                "    echo '{\"type\":\"item.completed\",\"item\":{\"id\":\"i2\",\"type\":\"agent_message\",\"text\":\"turn2-done\"}}'\n",
                "    echo '{\"type\":\"turn.completed\",\"usage\":{}}'\n",
                "    ;;\n",
                "  *)\n",
                "    echo '{\"type\":\"item.completed\",\"item\":{\"id\":\"i3\",\"type\":\"agent_message\",\"text\":\"unexpected-turn3\"}}'\n",
                "    echo '{\"type\":\"turn.completed\",\"usage\":{}}'\n",
                "    ;;\n",
                "esac\n",
            ),
        )
        .unwrap();
        let script = TempFileGuard(path);

        let (tx, rx) = mpsc::channel();
        let cfg = BridgeConfig {
            listen_addr: String::new(),
            control_addr: String::from("127.0.0.1:0"),
            pin: None,
            acp_cmd: Vec::new(),
            mock_acp: false,
            agent: String::from("codex"),
            claude_cmd: Vec::new(),
            codex_cmd: vec![String::from("/bin/sh"), script.0.display().to_string()],
            workdir: None,
        };
        let mut acp = AcpBackend::start_agent(&cfg, "codex", tx);

        // Turn 1 emits turn.completed and then lingers 150ms before closing stdout / exiting.
        acp.send_acp_json(
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/prompt\",\"params\":{\"text\":\"linger\"}}",
        );
        let first = collect(&rx, 3).join("\n");
        assert!(first.contains("turn1-done"), "{first}");

        // Turn 2 starts immediately while Turn 1 is still lingering; must NOT block on Turn 1's wait().
        let t2_start = Instant::now();
        acp.send_acp_json(
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"session/prompt\",\"params\":{\"text\":\"slow\"}}",
        );
        assert!(
            t2_start.elapsed() < Duration::from_millis(120),
            "Turn 2 send_acp_json blocked synchronously on lingering Turn 1 ({:?})",
            t2_start.elapsed()
        );

        // Wait past Turn 1's 150ms linger (so Turn 1's reader hits EOF and runs its teardown)
        // while Turn 2 (600ms) is still actively running.
        thread::sleep(Duration::from_millis(250));

        // Turn 3 must immediately see Turn 2 as still active and return the busy notice
        // without blocking on Turn 2 or spawning a concurrent Codex run.
        let t3_start = Instant::now();
        acp.send_acp_json(
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"session/prompt\",\"params\":{\"text\":\"probe\"}}",
        );
        assert!(
            t3_start.elapsed() < Duration::from_millis(120),
            "Turn 3 send_acp_json blocked on active Turn 2 ({:?})",
            t3_start.elapsed()
        );
        let third = collect(&rx, 5).join("\n");
        assert!(
            third.contains("[bridge] Codex is still answering"),
            "expected busy notice for Turn 3 while Turn 2 active, got: {third}"
        );
        assert!(!third.contains("unexpected-turn3"), "{third}");

        // Turn 2 finishes cleanly on its own.
        let second = collect(&rx, 4).join("\n");
        assert!(second.contains("turn2-done"), "{second}");
    }

    #[test]
    fn extract_json_object_hardening_and_spoof_resistance() {
        // Ignores fake `"params"` inside string values and finds the real object.
        let s = r#"{"msg":"ignore \"params\": {\"evil\":1}","params":{"command":"hw","n":1}}"#;
        assert_eq!(
            extract_json_object(s, "params"),
            Some(r#"{"command":"hw","n":1}"#)
        );

        // Ignores non-whitespace between key and colon.
        let s2 = r#"{"note":"x","params" junk : {"bad":1}}"#;
        assert_eq!(extract_json_object(s2, "params"), None);

        // Nested braces and escaped quotes + valid multibyte UTF-8.
        let s3 = r#"{"params":{"a":"he\"llo } café 🚀","b":{"c":2}}}"#;
        assert_eq!(
            extract_json_object(s3, "params"),
            Some(r#"{"a":"he\"llo } café 🚀","b":{"c":2}}"#)
        );

        // Rejects truncated input, unclosed string, excessive nesting, C0, DEL, and C1.
        assert_eq!(extract_json_object(r#"{"params":{"a":1"#, "params"), None);
        assert_eq!(
            extract_json_object(r#"{"params":{"a":"unclosed\"}"#, "params"),
            None
        );
        assert_eq!(
            extract_json_object("{\"params\":{\"a\":\"bad\nline\"}}", "params"),
            None
        );
        assert_eq!(
            extract_json_object("{\"params\":{\"a\":\"del\x7f\"}}", "params"),
            None
        );
        assert_eq!(
            extract_json_object("{\"params\":{\"a\":\"c1\u{0085}\"}}", "params"),
            None
        );
        assert_eq!(
            extract_json_object("{\"params\":{\x7f\"a\":1}}", "params"),
            None
        );
        let deep = format!("{{\"params\":{}{}}}", "{".repeat(70), "}".repeat(70));
        assert_eq!(extract_json_object(&deep, "params"), None);
    }

    #[test]
    fn parse_claude_line_no_oob_or_utf8_panic() {
        // Exact regression for old `&block[20..]` OOB panic (block len = 19 < 20):
        let short = r#"{"type":"assistant","x":{"type":"tool_use"}}"#;
        let mut streamed = false;
        let mut out = Vec::new();
        assert!(parse_claude_line(short, &mut streamed, 1, &mut |f| {
            out.push(f);
            true
        }));
        assert_eq!(out.len(), 1);

        // Exact regression for old `&block[20..]` UTF-8 char-boundary panic (byte 20 inside `é`):
        let utf8_boundary = "{\"type\":\"assistant\",\"x\":{\"type\":\"tool_use\",\"é\":1,\"id\":\"t1\",\"name\":\"sexos_sysinfo\"}}";
        out.clear();
        assert!(parse_claude_line(utf8_boundary, &mut streamed, 1, &mut |f| {
            out.push(f);
            true
        }));
        assert_eq!(out.len(), 1);
        let s = String::from_utf8(out[0].payload.clone()).unwrap();
        assert!(s.contains("\"title\":\"sexos_sysinfo\""), "{s}");
        assert!(s.contains("\"toolCallId\":\"t1\""), "{s}");

        // Multiple tool_use entries on one line + result error handling.
        let multi = r#"{"type":"assistant","c":[{"type":"tool_use","id":"1","name":"a"},{"type":"tool_use","id":"2","name":"b"}]}"#;
        out.clear();
        assert!(parse_claude_line(multi, &mut streamed, 7, &mut |f| {
            out.push(f);
            true
        }));
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn parse_capability_mode_prevents_u64_truncation_escalation() {
        assert_eq!(
            parse_capability_mode(r#"{"capability":0}"#),
            CapabilityMode::Observe
        );
        assert_eq!(
            parse_capability_mode(r#"{"capability":1}"#),
            CapabilityMode::Dev
        );
        assert_eq!(
            parse_capability_mode(r#"{"capability":2}"#),
            CapabilityMode::FullControl
        );
        // 258u64 as u8 would previously wrap to 2 (FullControl)!
        assert_eq!(
            parse_capability_mode(r#"{"capability":258}"#),
            CapabilityMode::Observe
        );
        assert_eq!(
            parse_capability_mode(r#"{"capability":257}"#),
            CapabilityMode::Observe
        );
        assert_eq!(
            parse_capability_mode(r#"{"capability":99}"#),
            CapabilityMode::Observe
        );
    }

    #[test]
    fn vectored_and_batched_frame_writes_match_wire_format_under_short_writes() {
        struct ShortWriter {
            buf: Vec<u8>,
            max_step: usize,
            eintr_toggle: bool,
        }
        impl Write for ShortWriter {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.eintr_toggle = !self.eintr_toggle;
                if self.eintr_toggle {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
                }
                let n = data.len().min(self.max_step);
                self.buf.extend_from_slice(&data[..n]);
                Ok(n)
            }
            fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
                self.eintr_toggle = !self.eintr_toggle;
                if self.eintr_toggle {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
                }
                let mut left = self.max_step;
                let mut total = 0;
                for s in bufs {
                    let take = s.len().min(left);
                    self.buf.extend_from_slice(&s[..take]);
                    total += take;
                    left -= take;
                    if left == 0 {
                        break;
                    }
                }
                Ok(total)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let frames = vec![
            Frame::new(3, FrameKind::RpcRequest, 0, Vec::new()),
            Frame::acp(br#"{"jsonrpc":"2.0","method":"ping"}"#),
            Frame::new(
                4,
                FrameKind::RpcStreamChunk,
                FLAG_BINARY,
                (0..32 * 1024).map(|i| (i % 251) as u8).collect(),
            ),
            Frame::new(4, FrameKind::RpcStreamEnd, FLAG_END_STREAM, Vec::new()),
        ];

        let mut expected = Vec::new();
        for f in &frames {
            expected.extend_from_slice(&f.to_bytes());
        }

        // 1. Direct vectored write under 3-byte partial writes + EINTR.
        let mut sw = ShortWriter {
            buf: Vec::new(),
            max_step: 3,
            eintr_toggle: false,
        };
        for f in &frames {
            write_frame_vectored(&mut sw, f).unwrap();
        }
        assert_eq!(sw.buf, expected);

        // 2. Batched write (small coalesced + large zero-copy vectored).
        let (tx, rx) = mpsc::channel();
        for f in frames.clone() {
            tx.send(f).unwrap();
        }
        drop(tx);
        let mut batched = ShortWriter {
            buf: Vec::new(),
            max_step: 7,
            eintr_toggle: false,
        };
        let mut scratch = Vec::new();
        while let Ok(first) = rx.recv() {
            write_frames_batch(&mut batched, first, &rx, &mut scratch).unwrap();
        }
        assert_eq!(batched.buf, expected);

        // Decode back with FrameDecoder for full end-to-end parity.
        let mut dec = FrameDecoder::new(false);
        dec.push(&batched.buf).unwrap();
        let mut decoded = Vec::new();
        while let Some(f) = dec.next_frame().unwrap() {
            decoded.push(f);
        }
        assert_eq!(decoded, frames);
    }

    #[test]
    fn control_call_rejects_line_injection() {
        assert!(control_call("127.0.0.1:1", "{\"method\":\"status\"}\n{\"method\":\"exec\"}").is_err());
        assert!(control_call("127.0.0.1:1", "{\"method\":\"status\"}\r").is_err());
        assert!(control_call("127.0.0.1:1", "{\"method\":\"status\0\"}").is_err());
    }
}
