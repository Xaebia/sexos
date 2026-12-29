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

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use gateway::{AgentBackend, AgentGateway, CapabilityScope, CapabilitySet, RateBudget};
use local_ai::{AiTaskKind, ComputeBackend, ComputeDevice, LocalAiDispatcher};
use pollers::{BackoffPolicy, PollerEngine, PollerKind, PollerSpec};
use radicle::{DelegateRole, GitRef, GitService, RadicleDelegate, RadicleRepo, RadicleSeedNode};
use vmm_escape::{MicroVmSpec, VmState, VmWorkload, VmmEscapeController};
use voice::{SubtitleFormat, TranscriptionTarget, VoiceRouter};

/// Escapes a string for safe embedding inside a JSON string literal.
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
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
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            body: format!("{{\"error\":\"{}\"}}", json_escape(msg)).into_bytes(),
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
        format!(
            "{{\"service\":\"sex-agent\",\"now_ms\":{},\"gateway\":{},\"voice\":{},\"pollers\":{},\"local_ai\":{},\"radicle\":{},\"vmm\":{}}}",
            now_ms,
            self.gateway.to_json(),
            self.voice.to_json(),
            self.pollers.to_json(now_ms),
            self.local_ai.to_json(),
            self.radicle.to_json(),
            self.vmm.to_json()
        )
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
            ("GET", "/health") => HttpResponse::ok_json(format!(
                "{{\"status\":\"ok\",\"service\":\"sex-agent\",\"active_sessions\":{},\"running_vms\":{}}}",
                self.gateway.active_count(),
                self.vmm.running_count()
            )),
            ("GET", "/api/status") => HttpResponse::ok_json(self.status_json(now_ms)),
            ("GET", "/api/gateway/sessions") => HttpResponse::ok_json(self.gateway.to_json()),
            ("GET", "/api/voice/queue") => HttpResponse::ok_json(self.voice.to_json()),
            ("GET", "/api/pollers") => HttpResponse::ok_json(self.pollers.to_json(now_ms)),
            ("POST", "/api/pollers/tick") => {
                let due = self.pollers.due_pollers(now_ms);
                let hint = self.pollers.next_sleep_hint(now_ms);
                let due_json: Vec<String> = due
                    .iter()
                    .map(|id| format!("\"{}\"", json_escape(id)))
                    .collect();
                HttpResponse::ok_json(format!(
                    "{{\"due\":[{}],\"denim_hint\":\"{}\",\"sleep_ms\":{}}}",
                    due_json.join(","),
                    hint.mode_str(),
                    hint.sleep_ms()
                ))
            }
            ("GET", "/api/ai/status") => HttpResponse::ok_json(self.local_ai.to_json()),
            ("GET", "/api/radicle/repos") => HttpResponse::ok_json(self.radicle.to_json()),
            ("GET", "/api/vmm/vms") => HttpResponse::ok_json(self.vmm.to_json()),
            ("POST", "/api/vmm/tick") => {
                let frozen = self.vmm.tick_idle_timers(now_ms);
                let list: Vec<String> = frozen
                    .iter()
                    .map(|id| format!("\"{}\"", json_escape(id)))
                    .collect();
                HttpResponse::ok_json(format!("{{\"frozen\":[{}]}}", list.join(",")))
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
                        Ok(action) => HttpResponse::ok_json(format!(
                            "{{\"vm_id\":\"{}\",\"action\":\"{:?}\"}}",
                            json_escape(vm_id),
                            action
                        )),
                        Err(_) => HttpResponse::error(404, "Not Found", "unknown microVM"),
                    };
                }
                if let Some(vm_id) = rest.strip_suffix("/freeze") {
                    return match self.vmm.deep_freeze(vm_id, now_ms) {
                        Ok(()) => HttpResponse::ok_json(format!(
                            "{{\"vm_id\":\"{}\",\"state\":\"deep-frozen\"}}",
                            json_escape(vm_id)
                        )),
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

        HttpResponse::error(404, "Not Found", &format!("no route for {} {}", method, path))
    }
}
