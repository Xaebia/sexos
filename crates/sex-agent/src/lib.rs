// SPDX-License-Identifier: GPL-3.0-only
//! SexOS Server Edition Engine 6 & 8 (`sex-agent`):
//! - [`gateway`]: Unified Eliza / Tether / Vegavis Soma agent gateway + `narhorn-bridge` WebSocket multiplexer
//! - [`voice`]: Dograh-compatible Voice API router + VAD turn detection + Whisper transcription queue
//! - [`pollers`]: Declarative HTTP cron poller engine + `Denim` `AggressiveIdle` sleep hints
//! - [`local_ai`]: Local GPU AI dispatcher (`sexgpu-nv` / `sex-cuda` / CPU fallback) + VRAM budget tracking
//! - [`radicle`]: Native Rust Git/Radicle seed node protocol & smart-HTTP ref/upload-pack framing
//! - [`vmm_escape`]: `drag-vmm` DeepFreeze microVM lifecycle controller
//! - [`webui`]: Zero-CDN dark-mode HTML5/CSS/JS workspace panel

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod gateway;
pub mod local_ai;
pub mod pollers;
pub mod radicle;
pub mod soma_router;
pub mod vmm_escape;
pub mod voice;
pub mod webui;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::Write as _;

use gateway::{AgentBackend, AgentGateway, CapabilityScope, CapabilitySet, RateBudget};
use local_ai::{AiTaskKind, ComputeBackend, ComputeDevice, LocalAiDispatcher};
use pollers::{BackoffPolicy, PollerEngine, PollerKind, PollerSpec};
use radicle::{DelegateRole, GitRef, GitService, RadicleDelegate, RadicleRepo, RadicleSeedNode};
use vmm_escape::{MicroVmSpec, VmState, VmWorkload, VmmEscapeController};
use voice::{SubtitleFormat, TranscriptionTarget, VoiceRouter};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Two-digit ASCII decimal lookup table (`00`..`99`) for fast stack integer formatting.
const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
pub(crate) fn format_u64_digits(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = 20usize;
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + (n as u8);
    }
    &buf[i..]
}

#[inline]
pub(crate) fn cmp_decimal_ascii(a: u64, b: u64) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let mut ba = [0u8; 20];
    let mut bb = [0u8; 20];
    format_u64_digits(a, &mut ba).cmp(format_u64_digits(b, &mut bb))
}

#[inline]
pub(crate) fn push_u64(out: &mut String, n: u64) {
    let mut buf = [0u8; 20];
    let digits = format_u64_digits(n, &mut buf);
    if let Ok(s) = core::str::from_utf8(digits) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_usize(out: &mut String, n: usize) {
    push_u64(out, n as u64);
}

#[inline]
pub(crate) fn push_u32(out: &mut String, n: u32) {
    push_u64(out, n as u64);
}

#[inline]
pub(crate) fn push_u16(out: &mut String, n: u16) {
    push_u64(out, n as u64);
}

#[inline]
pub(crate) fn push_u8(out: &mut String, n: u8) {
    push_u64(out, n as u64);
}

#[inline]
pub(crate) fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
pub(crate) fn format_prefixed_u64(prefix: &str, n: u64) -> String {
    let mut digits_buf = [0u8; 20];
    let digits = format_u64_digits(n, &mut digits_buf);
    let mut out = String::with_capacity(prefix.len() + digits.len());
    out.push_str(prefix);
    if let Ok(s) = core::str::from_utf8(digits) {
        out.push_str(s);
    }
    out
}

/// Appends `input` JSON-escaped directly into `out` using an 8-byte SWAR scanner.
///
/// Only ASCII bytes `< 0x20`, `"` (`0x22`), and `\` (`0x5C`) require escaping;
/// because every byte `< 0x80` in valid UTF-8 is a character boundary, slicing
/// clean runs around escapable bytes never splits a multi-byte UTF-8 sequence
/// and leaves `0x7F` and all C1/non-ASCII UTF-8 bytes intact.
pub(crate) fn push_json_escaped(out: &mut String, input: &str) {
    const LO_01: u64 = 0x0101_0101_0101_0101;
    const LO_20: u64 = 0x2020_2020_2020_2020;
    const HI_80: u64 = 0x8080_8080_8080_8080;
    const QUOTE: u64 = 0x2222_2222_2222_2222;
    const BSLASH: u64 = 0x5C5C_5C5C_5C5C_5C5C;

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < len {
        // SWAR 8-byte fast skip over clean ASCII + multi-byte UTF-8 runs.
        while i + 8 <= len {
            let w = u64::from_le_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
                bytes[i + 4],
                bytes[i + 5],
                bytes[i + 6],
                bytes[i + 7],
            ]);
            let lt_20 = w.wrapping_sub(LO_20) & !w & HI_80;
            let xq = w ^ QUOTE;
            let eq_quote = xq.wrapping_sub(LO_01) & !xq & HI_80;
            let xb = w ^ BSLASH;
            let eq_bslash = xb.wrapping_sub(LO_01) & !xb & HI_80;
            let mask = lt_20 | eq_quote | eq_bslash;
            if mask == 0 {
                i += 8;
            } else {
                i += (mask.trailing_zeros() >> 3) as usize;
                break;
            }
        }

        if i >= len {
            break;
        }

        let b = bytes[i];
        if b >= 0x20 && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }

        if start < i {
            out.push_str(&input[start..i]);
        }
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX_LOWER[(c >> 4) as usize],
                    HEX_LOWER[(c & 0x0F) as usize],
                ];
                if let Ok(s) = core::str::from_utf8(&esc) {
                    out.push_str(s);
                }
            }
        }
        i += 1;
        start = i;
    }

    if start < len {
        out.push_str(&input[start..]);
    }
}

/// Escapes a string for safe embedding inside a JSON string literal.
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    push_json_escaped(&mut out, input);
    out
}

/// Minimal HTTP response produced by [`AgentEngine::handle_http`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn ok_json(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "application/json; charset=utf-8",
            body: body.into_bytes(),
        }
    }

    pub fn ok_html(body: &'static str) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            body: body.as_bytes().to_vec(),
        }
    }

    pub fn ok_bytes(content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type,
            body,
        }
    }

    pub fn error(status: u16, reason: &'static str, msg: &str) -> Self {
        let mut out = String::with_capacity(msg.len() + 12);
        out.push_str("{\"error\":\"");
        push_json_escaped(&mut out, msg);
        out.push_str("\"}");
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            body: out.into_bytes(),
        }
    }
}

/// Unified Engine 6 & 8 coordinator bundling all `sex-agent` subsystems.
#[derive(Clone, Debug, Default)]
pub struct AgentEngine {
    pub gateway: AgentGateway,
    pub voice: VoiceRouter,
    pub pollers: PollerEngine,
    pub local_ai: LocalAiDispatcher,
    pub radicle: RadicleSeedNode,
    pub vmm: VmmEscapeController,
}

impl AgentEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bootstraps a ready-to-serve SexOS Server Edition instance with default
    /// gateway sessions, cron pollers, GPU devices, Radicle `sexos` repo, and `drag-vmm` microVMs.
    pub fn bootstrap_default(now_ms: u64) -> Self {
        let mut eng = Self::new();

        // 1. Default scoped sessions for Eliza, Tether, and Vegavis Soma
        let eliza_scope = CapabilityScope::new(
            "eliza@sexos.local",
            "mp-eliza-01",
            "shibari:agent-standard",
            CapabilitySet::READ_FILES
                .union(CapabilitySet::NET_EGRESS)
                .union(CapabilitySet::GPU_INFERENCE),
        );
        eng.gateway.open_session(
            AgentBackend::Eliza,
            eliza_scope,
            RateBudget::new(250_000, 120, 60_000, now_ms),
            now_ms,
        );

        let tether_scope = CapabilityScope::new(
            "tether@sexos.local",
            "mp-tether-01",
            "shibari:tether-bridge",
            CapabilitySet::READ_FILES
                .union(CapabilitySet::WRITE_FILES)
                .union(CapabilitySet::GIT_READ)
                .union(CapabilitySet::VMM_CONTROL),
        );
        let tether_id = eng.gateway.open_session(
            AgentBackend::Tether,
            tether_scope,
            RateBudget::new(500_000, 240, 60_000, now_ms),
            now_ms,
        );
        let _ = eng
            .gateway
            .attach_channel(&tether_id, 1, AgentBackend::VegavisSoma, "soma.events");

        // 2. Default cron pollers (`tweet-fetcher`, `iss-proxy`, RSS)
        eng.pollers.register(
            PollerSpec {
                id: String::from("tweet-fetcher"),
                name: String::from("Tweet Fetcher"),
                kind: PollerKind::TweetFetcher,
                url: String::from("https://api.x.local/v2/tweets/search/recent"),
                interval_ms: 60_000,
                backoff: BackoffPolicy::default(),
                enabled: true,
            },
            now_ms + 30_000,
        );
        eng.pollers.register(
            PollerSpec {
                id: String::from("iss-proxy"),
                name: String::from("ISS Telemetry Proxy"),
                kind: PollerKind::IssProxy,
                url: String::from("https://api.wheretheiss.at/v1/satellites/25544"),
                interval_ms: 30_000,
                backoff: BackoffPolicy::default(),
                enabled: true,
            },
            now_ms + 20_000,
        );

        // 3. Local GPU AI backends (`sexgpu-nv` + `sex-cuda` + default CPU fallback)
        eng.local_ai.register_device(ComputeDevice {
            backend: ComputeBackend::SexGpuNv,
            name: String::from("sexgpu-nv RTX-class Local GPU"),
            total_vram_mb: 16_384,
            reserved_vram_mb: 1_024,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 54,
        });
        eng.local_ai.register_device(ComputeDevice {
            backend: ComputeBackend::SexCuda,
            name: String::from("sex-cuda Compute Shim"),
            total_vram_mb: 8_192,
            reserved_vram_mb: 512,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 50,
        });
        let clip_job = eng.local_ai.submit_job(
            AiTaskKind::ClipEmbedding {
                model: String::from("clip-vit-b32"),
                vault_asset_id: String::from("gaze:photo-0001"),
                dimensions: 512,
            },
            None,
            5,
            true,
            now_ms,
        );
        let _ = eng.local_ai.dispatch_next(now_ms);
        let _ = eng
            .local_ai
            .finish_job(&clip_job, true, "512-d embedding indexed for sex-vault", now_ms + 15);

        // 4. Sample Whisper job for `sex-media-srv` subtitles
        eng.voice.enqueue_transcription(
            TranscriptionTarget::MediaSubtitles {
                media_id: String::from("media-intro-01"),
                format: SubtitleFormat::WebVtt,
            },
            "en",
            125_000,
            5,
            now_ms,
        );

        // 5. Radicle seed catalog with `sexos` repository
        let _ = eng.radicle.register_repo(RadicleRepo {
            rid: String::from("rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5"),
            name: String::from("sexos"),
            description: String::from("SexOS kernel, userspace, and Server Edition"),
            default_branch: String::from("main"),
            delegates: vec![RadicleDelegate {
                did: String::from("did:key:z6MkZimaSexOSSeedNode111111111111111111111111"),
                alias: String::from("zima"),
                role: DelegateRole::Maintainer,
            }],
            refs: vec![
                GitRef {
                    name: String::from("HEAD"),
                    oid: String::from("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                },
                GitRef {
                    name: String::from("refs/heads/main"),
                    oid: String::from("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                },
            ],
            public: true,
            pack_bytes: 48 * 1024 * 1024,
            last_synced_ms: now_ms,
        });

        // 6. `drag-vmm` DeepFreeze microVMs (XMeta & Dresby staging)
        eng.vmm.register_vm(
            MicroVmSpec {
                id: String::from("vm-xmeta"),
                name: String::from("xmeta-edge"),
                workload: VmWorkload::XMeta,
                listen_host: String::from("xmeta.sexos.local"),
                listen_port: 8401,
                memory_mb: 512,
                vcpus: 2,
                idle_timeout_ms: 300_000,
            },
            VmState::DeepFrozen,
            now_ms,
        );
        eng.vmm.register_vm(
            MicroVmSpec {
                id: String::from("vm-dresby"),
                name: String::from("dresby-staging"),
                workload: VmWorkload::DresbyStaging,
                listen_host: String::from("dresby.sexos.local"),
                listen_port: 8402,
                memory_mb: 1024,
                vcpus: 2,
                idle_timeout_ms: 300_000,
            },
            VmState::DeepFrozen,
            now_ms,
        );

        eng
    }

    /// Serializes a unified JSON status snapshot across all 6 subsystems.
    pub fn status_json(&self, now_ms: u64) -> String {
        let est = 128
            + self.gateway.estimated_json_len()
            + self.voice.estimated_json_len()
            + self.pollers.estimated_json_len()
            + self.local_ai.estimated_json_len()
            + self.radicle.estimated_json_len()
            + self.vmm.estimated_json_len();
        let mut out = String::with_capacity(est);
        out.push_str("{\"service\":\"sex-agent\",\"now_ms\":");
        push_u64(&mut out, now_ms);
        out.push_str(",\"gateway\":");
        self.gateway.write_json(&mut out);
        out.push_str(",\"voice\":");
        self.voice.write_json(&mut out);
        out.push_str(",\"pollers\":");
        self.pollers.write_json(now_ms, &mut out);
        out.push_str(",\"local_ai\":");
        self.local_ai.write_json(&mut out);
        out.push_str(",\"radicle\":");
        self.radicle.write_json(&mut out);
        out.push_str(",\"vmm\":");
        self.vmm.write_json(&mut out);
        out.push('}');
        out
    }

    /// Routes an HTTP/1.1 request against the embedded WebUI, JSON API, and Radicle smart-HTTP endpoints.
    pub fn handle_http(
        &mut self,
        method: &str,
        raw_path: &str,
        body: &[u8],
        now_ms: u64,
    ) -> HttpResponse {
        let (path, query) = match raw_path.split_once('?') {
            Some((p, q)) => (p, q),
            None => (raw_path, ""),
        };

        match (method, path) {
            ("GET", "/") | ("GET", "/index.html") => {
                HttpResponse::ok_html(webui::render_dashboard_html())
            }
            ("GET", "/health") => {
                let mut out = String::with_capacity(96);
                out.push_str("{\"status\":\"ok\",\"service\":\"sex-agent\",\"active_sessions\":");
                push_usize(&mut out, self.gateway.active_count());
                out.push_str(",\"running_vms\":");
                push_usize(&mut out, self.vmm.running_count());
                out.push('}');
                HttpResponse::ok_json(out)
            }
            ("GET", "/api/status") => HttpResponse::ok_json(self.status_json(now_ms)),
            ("GET", "/api/gateway/sessions") => HttpResponse::ok_json(self.gateway.to_json()),
            ("GET", "/api/voice/queue") => HttpResponse::ok_json(self.voice.to_json()),
            ("GET", "/api/pollers") => HttpResponse::ok_json(self.pollers.to_json(now_ms)),
            ("POST", "/api/pollers/tick") => {
                let due = self.pollers.due_pollers(now_ms);
                let hint = self.pollers.next_sleep_hint(now_ms);
                let mut out = String::with_capacity(64 + due.len() * 24);
                out.push_str("{\"due\":[");
                for (i, id) in due.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_json_escaped(&mut out, id);
                    out.push('"');
                }
                out.push_str("],\"denim_hint\":\"");
                out.push_str(hint.mode_str());
                out.push_str("\",\"sleep_ms\":");
                push_u64(&mut out, hint.sleep_ms());
                out.push('}');
                HttpResponse::ok_json(out)
            }
            ("GET", "/api/ai/status") => HttpResponse::ok_json(self.local_ai.to_json()),
            ("GET", "/api/radicle/repos") => HttpResponse::ok_json(self.radicle.to_json()),
            ("GET", "/api/vmm/vms") => HttpResponse::ok_json(self.vmm.to_json()),
            ("POST", "/api/vmm/tick") => {
                let frozen = self.vmm.tick_idle_timers(now_ms);
                let mut out = String::with_capacity(16 + frozen.len() * 24);
                out.push_str("{\"frozen\":[");
                for (i, id) in frozen.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_json_escaped(&mut out, id);
                    out.push('"');
                }
                out.push_str("]}");
                HttpResponse::ok_json(out)
            }
            _ => self.route_dynamic(method, path, query, body, now_ms),
        }
    }

    fn route_dynamic(
        &mut self,
        method: &str,
        path: &str,
        query: &str,
        body: &[u8],
        now_ms: u64,
    ) -> HttpResponse {
        // POST /api/vmm/<id>/wake | /freeze
        if method == "POST" {
            if let Some(rest) = path.strip_prefix("/api/vmm/") {
                if let Some(vm_id) = rest.strip_suffix("/wake") {
                    return match self.vmm.on_traffic_hit(vm_id, now_ms) {
                        Ok(action) => {
                            let mut out = String::with_capacity(vm_id.len() + 64);
                            out.push_str("{\"vm_id\":\"");
                            push_json_escaped(&mut out, vm_id);
                            out.push_str("\",\"action\":\"");
                            let _ = write!(&mut out, "{:?}", action);
                            out.push_str("\"}");
                            HttpResponse::ok_json(out)
                        }
                        Err(_) => HttpResponse::error(404, "Not Found", "unknown microVM"),
                    };
                }
                if let Some(vm_id) = rest.strip_suffix("/freeze") {
                    return match self.vmm.deep_freeze(vm_id, now_ms) {
                        Ok(()) => {
                            let mut out = String::with_capacity(vm_id.len() + 40);
                            out.push_str("{\"vm_id\":\"");
                            push_json_escaped(&mut out, vm_id);
                            out.push_str("\",\"state\":\"deep-frozen\"}");
                            HttpResponse::ok_json(out)
                        }
                        Err(_) => HttpResponse::error(404, "Not Found", "unknown microVM"),
                    };
                }
            }
        }

        // Git smart-HTTP: GET /git/<repo>/info/refs?service=git-upload-pack
        if method == "GET" {
            if let Some(rest) = path.strip_prefix("/git/") {
                if let Some(repo_key) = rest.strip_suffix("/info/refs") {
                    let svc_param = query
                        .split('&')
                        .find_map(|kv| kv.strip_prefix("service="))
                        .unwrap_or("git-upload-pack");
                    let Some(service) = GitService::parse(svc_param) else {
                        return HttpResponse::error(400, "Bad Request", "unsupported git service");
                    };
                    return match self.radicle.advertise_refs(repo_key, service) {
                        Ok(bytes) => {
                            HttpResponse::ok_bytes(service.content_type_advertisement(), bytes)
                        }
                        Err(radicle::RadicleError::RepoNotFound) => {
                            HttpResponse::error(404, "Not Found", "repository not found")
                        }
                        Err(radicle::RadicleError::ReceivePackDisabled) => {
                            HttpResponse::error(403, "Forbidden", "git-receive-pack disabled")
                        }
                        Err(_) => HttpResponse::error(400, "Bad Request", "invalid git request"),
                    };
                }
            }
        }

        // Git smart-HTTP: POST /git/<repo>/git-upload-pack
        if method == "POST" {
            if let Some(rest) = path.strip_prefix("/git/") {
                if let Some(repo_key) = rest.strip_suffix("/git-upload-pack") {
                    return match self.radicle.handle_upload_pack(repo_key, body) {
                        Ok(bytes) => HttpResponse::ok_bytes(
                            GitService::UploadPack.content_type_result(),
                            bytes,
                        ),
                        Err(radicle::RadicleError::RepoNotFound) => {
                            HttpResponse::error(404, "Not Found", "repository not found")
                        }
                        Err(_) => {
                            HttpResponse::error(400, "Bad Request", "invalid upload-pack request")
                        }
                    };
                }
            }
        }

        let mut out = String::with_capacity(method.len() + path.len() + 32);
        out.push_str("{\"error\":\"no route for ");
        push_json_escaped(&mut out, method);
        out.push(' ');
        push_json_escaped(&mut out, path);
        out.push_str("\"}");
        HttpResponse {
            status: 404,
            reason: "Not Found",
            content_type: "application/json; charset=utf-8",
            body: out.into_bytes(),
        }
    }
}
