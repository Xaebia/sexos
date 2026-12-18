// SPDX-License-Identifier: GPL-3.0-only
//! Vegavis <-> Zebra Service IPC Client (`zebra-on-rtx`).
//!
//! Connects Vegavis to `#1574`'s `apps/zebra` + `sexgpu-nv` service contract:
//! - On SexOS (`target_os = "hermit"`), probes `sexgpu-nv` / PDX opcodes `0x352..=0x354`,
//!   streams over Zebra's OpenAI-compatible HTTP/SSE endpoint (`127.0.0.1:8080/v1`) or
//!   invokes `zebra run` on the RTX 3070 (`#1574` Satin backend), and fails closed with
//!   structured `ZebraError` if Zebra or the RTX service is offline.
//! - On host builds, supports real HTTP/SSE against `zebra serve` AND an explicit
//!   [`MockZebraTransport`] test seam whose outputs are strictly labeled
//!   `host-test-mock` (`hardware_verified = false`), never spoofing RTX hardware pass.

use std::fmt;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use vegavis_core::chat::{Chat, Message, Role};
use vegavis_core::http::Endpoint;
use vegavis_core::json::{self, obj, Value};
use vegavis_core::openai::{Assembler, Sse};

use crate::bench_log::{BackendTag, InferenceMetrics, LatencyTimer};
use crate::soma_models::SomaModel;

pub const DEFAULT_ZEBRA_ENDPOINT: &str = "http://127.0.0.1:8080/v1";

/// User / CLI preference for how Vegavis drives Zebra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtxPreference {
    Auto,
    RequireRtx,
    CpuOnly,
    HostMock,
}

impl RtxPreference {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RequireRtx => "rtx",
            Self::CpuOnly => "cpu",
            Self::HostMock => "host-test-mock",
        }
    }

    pub fn from_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "rtx" | "gpu" | "on" => Some(Self::RequireRtx),
            "cpu" | "off" => Some(Self::CpuOnly),
            "mock" | "host-test-mock" => Some(Self::HostMock),
            _ => None,
        }
    }
}

/// Live status reported by Zebra / `sexgpu-nv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZebraStatus {
    pub online: bool,
    pub rtx_ready: bool,
    pub backend: BackendTag,
    pub endpoint: String,
    pub active_model: String,
    pub available_models: Vec<String>,
    pub vram_total_bytes: u64,
    pub detail: String,
}

impl Default for ZebraStatus {
    fn default() -> Self {
        Self {
            online: false,
            rtx_ready: false,
            backend: BackendTag::ZebraHttp,
            endpoint: DEFAULT_ZEBRA_ENDPOINT.into(),
            active_model: String::new(),
            available_models: Vec::new(),
            vram_total_bytes: 0,
            detail: "Not probed".into(),
        }
    }
}

/// Prompt + model selection request sent from Vegavis to Zebra.
#[derive(Clone, Debug)]
pub struct ZebraChatRequest {
    pub model_id: String,
    pub model_path: Option<String>,
    pub quant: String,
    pub architecture: String,
    pub vram_est_bytes: u64,
    pub system: String,
    pub messages: Vec<(String, String)>,
    pub prompt_text: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub context_length: u32,
    pub require_rtx: bool,
    pub cancel: Arc<AtomicBool>,
}

impl ZebraChatRequest {
    pub fn from_chat(
        chat: &Chat,
        soma_model: Option<&SomaModel>,
        require_rtx: bool,
        context_length: u32,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let model_id = soma_model
            .map(|m| m.display_name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| chat.model.clone());
        let messages: Vec<(String, String)> = chat
            .messages
            .iter()
            .filter(|m| matches!(m.role, Role::User | Role::Assistant | Role::System))
            .map(|m| (m.role.name().to_string(), m.content.clone()))
            .collect();
        let prompt_text = chat
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        Self {
            model_id,
            model_path: soma_model.map(|m| m.path.to_string_lossy().into_owned()),
            quant: soma_model
                .map(|m| m.quant.as_str().to_string())
                .unwrap_or_else(|| infer_quant_from_id(&chat.model)),
            architecture: soma_model
                .map(|m| m.architecture.clone())
                .unwrap_or_else(|| "llama".into()),
            vram_est_bytes: soma_model.map_or(0, |m| m.vram_est_bytes),
            system: chat.system.clone(),
            messages,
            prompt_text,
            temperature: chat.sampling.temperature.unwrap_or(0.7),
            max_tokens: chat.sampling.max_tokens.unwrap_or(512),
            context_length,
            require_rtx,
            cancel,
        }
    }

    pub fn to_openai_chat_json(&self) -> String {
        let mut msgs = Vec::new();
        if !self.system.trim().is_empty() {
            msgs.push(obj([("role", "system".into()), ("content", self.system.as_str().into())]));
        }
        for (role, content) in &self.messages {
            msgs.push(obj([("role", role.as_str().into()), ("content", content.as_str().into())]));
        }
        if msgs.is_empty() {
            msgs.push(obj([("role", "user".into()), ("content", self.prompt_text.as_str().into())]));
        }
        let mut fields: Vec<(String, Value)> = Vec::new();
        if !self.model_id.is_empty() {
            fields.push(("model".into(), self.model_id.as_str().into()));
        }
        fields.push(("messages".into(), Value::Array(msgs)));
        fields.push(("stream".into(), true.into()));
        fields.push(("stream_options".into(), obj([("include_usage", true.into())])));
        fields.push(("temperature".into(), f64::from(self.temperature).into()));
        fields.push(("max_tokens".into(), u64::from(self.max_tokens).into()));
        Value::Object(fields).to_json()
    }
}

/// Incremental token chunk emitted while Zebra streams an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZebraStreamChunk {
    pub raw_sse_data: String,
    pub delta_text: String,
    pub delta_reasoning: String,
    pub done: bool,
}

/// Full completion output + measured wall-clock performance metrics.
#[derive(Clone, Debug)]
pub struct ZebraCompletion {
    pub text: String,
    pub reasoning: String,
    pub metrics: InferenceMetrics,
}

/// Structured error returned when Zebra / RTX daemon is offline or rejects a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZebraError {
    DaemonOffline { endpoint: String, detail: String },
    RtxUnavailable { reason: String },
    ModelNotFound { path: String },
    InvalidRequest(String),
    ProtocolError(String),
    Cancelled,
}

impl fmt::Display for ZebraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DaemonOffline { endpoint, detail } => {
                write!(f, "Zebra daemon offline at {endpoint}: {detail}")
            }
            Self::RtxUnavailable { reason } => write!(f, "RTX backend unavailable: {reason}"),
            Self::ModelNotFound { path } => write!(f, "Model not found: {path}"),
            Self::InvalidRequest(m) => write!(f, "Invalid Zebra request: {m}"),
            Self::ProtocolError(m) => write!(f, "Zebra protocol error: {m}"),
            Self::Cancelled => write!(f, "Generation cancelled"),
        }
    }
}

impl std::error::Error for ZebraError {}

/// Transport seam separating real Zebra HTTP/PDX IPC from host unit-test mocks.
pub trait ZebraTransport: Send + Sync {
    fn probe(&self) -> Result<ZebraStatus, ZebraError>;
    fn select_model(&self, model: &SomaModel, rtx: bool, context: u32) -> Result<ZebraStatus, ZebraError>;
    fn stream_chat(
        &self,
        req: &ZebraChatRequest,
        on_chunk: &mut dyn FnMut(ZebraStreamChunk) -> bool,
    ) -> Result<ZebraCompletion, ZebraError>;
}

/// Real HTTP/SSE + SexOS PDX transport matching `#1574`'s `apps/zebra` & `sexgpu-nv` contract.
pub struct ZebraHttpTransport {
    pub endpoint_url: String,
    pub api_key: String,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
}

impl ZebraHttpTransport {
    pub fn new(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            api_key: String::new(),
            connect_timeout: Duration::from_secs(3),
            read_timeout: Duration::from_secs(180),
        }
    }

    fn parsed_endpoint(&self) -> Result<Endpoint, ZebraError> {
        Endpoint::parse(&self.endpoint_url).ok_or_else(|| {
            ZebraError::InvalidRequest(format!("invalid Zebra endpoint URL: {}", self.endpoint_url))
        })
    }

    fn connect(&self) -> Result<(Endpoint, TcpStream), ZebraError> {
        let ep = self.parsed_endpoint()?;
        let addr = format!("{}:{}", ep.host, ep.port);
        let sock = TcpStream::connect(&addr).map_err(|e| ZebraError::DaemonOffline {
            endpoint: ep.url(),
            detail: e.to_string(),
        })?;
        let _ = sock.set_read_timeout(Some(self.read_timeout));
        let _ = sock.set_write_timeout(Some(self.connect_timeout));
        let _ = sock.set_nodelay(true);
        Ok((ep, sock))
    }

    fn http_get(&self, sub_path: &str) -> Result<(u16, String), ZebraError> {
        let (ep, mut sock) = self.connect()?;
        let path = join_base_path(&ep.base, sub_path);
        let auth = if self.api_key.is_empty() {
            String::new()
        } else {
            format!("Authorization: Bearer {}\r\n", self.api_key)
        };
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}:{}\r\n{auth}Accept: application/json\r\nConnection: close\r\n\r\n",
            ep.host, ep.port
        );
        sock.write_all(req.as_bytes()).map_err(|e| ZebraError::DaemonOffline {
            endpoint: ep.url(),
            detail: e.to_string(),
        })?;
        let mut raw = Vec::new();
        sock.read_to_end(&mut raw).map_err(|e| ZebraError::ProtocolError(e.to_string()))?;
        parse_http_response(&raw)
    }
}

impl ZebraTransport for ZebraHttpTransport {
    fn probe(&self) -> Result<ZebraStatus, ZebraError> {
        let rtx_hw = probe_sexos_rtx_hardware();
        let (code, body) = self.http_get("/models")?;
        if code >= 400 {
            return Err(ZebraError::DaemonOffline {
                endpoint: self.endpoint_url.clone(),
                detail: format!("HTTP {code}"),
            });
        }
        let parsed = json::parse(body.trim())
            .map_err(|e| ZebraError::ProtocolError(format!("models JSON: {e:?}")))?;
        let mut models = Vec::new();
        if let Some(arr) = parsed.get("data").and_then(Value::as_array) {
            for item in arr {
                let id = item.str_of("id");
                if !id.is_empty() {
                    models.push(id.to_string());
                }
            }
        }
        let active_model = models.first().cloned().unwrap_or_default();
        let (rtx_ready, backend, vram_total_bytes, detail) = match rtx_hw {
            Some(hw) if hw.rtx_ready => (
                true,
                BackendTag::ZebraRtx,
                hw.vram_bytes,
                format!("Zebra online · RTX ready ({} MiB VRAM)", hw.vram_bytes >> 20),
            ),
            _ => (
                false,
                BackendTag::ZebraHttp,
                0,
                format!("Zebra HTTP online ({} model(s))", models.len()),
            ),
        };
        Ok(ZebraStatus {
            online: true,
            rtx_ready,
            backend,
            endpoint: self.endpoint_url.clone(),
            active_model,
            available_models: models,
            vram_total_bytes,
            detail,
        })
    }

    fn select_model(&self, model: &SomaModel, rtx: bool, context: u32) -> Result<ZebraStatus, ZebraError> {
        if !model.path.exists() {
            return Err(ZebraError::ModelNotFound {
                path: model.path.to_string_lossy().into_owned(),
            });
        }
        // Check if Zebra daemon is already serving this or another model; if offline on SexOS,
        // request launch via SexOS program launcher (`platform::open_program("zebra", ...)`).
        match self.probe() {
            Ok(mut st) => {
                if rtx && !st.rtx_ready {
                    // On SexOS, check PDX RTX state explicitly before failing closed.
                    #[cfg(target_os = "hermit")]
                    return Err(ZebraError::RtxUnavailable {
                        reason: "sexgpu-nv RTX device is not ready".into(),
                    });
                }
                if st.active_model.is_empty() {
                    st.active_model = model.display_name.clone();
                }
                Ok(st)
            }
            Err(offline_err) => {
                let mut arg = format!("serve {} -c {}", model.path.display(), context.max(1024));
                if !rtx {
                    arg.push_str(" --cpu");
                }
                match crate::platform::open_program("zebra", &arg) {
                    Ok(()) => Ok(ZebraStatus {
                        online: false,
                        rtx_ready: rtx && probe_sexos_rtx_hardware().is_some_and(|h| h.rtx_ready),
                        backend: if rtx { BackendTag::ZebraRtx } else { BackendTag::ZebraCpu },
                        endpoint: self.endpoint_url.clone(),
                        active_model: model.display_name.clone(),
                        available_models: vec![model.display_name.clone()],
                        vram_total_bytes: 0,
                        detail: format!("Starting Zebra with {} ({})", model.display_name, model.quant.as_str()),
                    }),
                    Err(_) => Err(offline_err),
                }
            }
        }
    }

    fn stream_chat(
        &self,
        req: &ZebraChatRequest,
        on_chunk: &mut dyn FnMut(ZebraStreamChunk) -> bool,
    ) -> Result<ZebraCompletion, ZebraError> {
        // On SexOS, when `require_rtx` is active and HTTP daemon is offline, fall back to
        // one-shot `zebra run` RTX execution if the model file exists and `sexgpu-nv` is ready;
        // otherwise use the streaming HTTP/SSE path and fail closed if offline.
        let rtx_hw = probe_sexos_rtx_hardware();
        if req.require_rtx {
            #[cfg(target_os = "hermit")]
            if !rtx_hw.as_ref().is_some_and(|h| h.rtx_ready) {
                return Err(ZebraError::RtxUnavailable {
                    reason: "NVIDIA RTX GPU service (sexgpu-nv) is not active in this boot".into(),
                });
            }
        }

        let conn = self.connect();
        let (ep, mut sock) = match conn {
            Ok(c) => c,
            Err(err) => {
                #[cfg(target_os = "hermit")]
                if let Some(model_path) = req.model_path.as_deref() {
                    return run_zebra_oneshot_sexos(req, model_path, rtx_hw.is_some_and(|h| h.rtx_ready), on_chunk);
                }
                return Err(err);
            }
        };

        let body = req.to_openai_chat_json();
        let path = join_base_path(&ep.base, "/chat/completions");
        let auth = if self.api_key.is_empty() {
            String::new()
        } else {
            format!("Authorization: Bearer {}\r\n", self.api_key)
        };
        let http_req = format!(
            "POST {path} HTTP/1.1\r\nHost: {}:{}\r\n{auth}Content-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            ep.host,
            ep.port,
            body.len()
        );

        let mut timer = LatencyTimer::start();
        sock.write_all(http_req.as_bytes()).map_err(|e| ZebraError::DaemonOffline {
            endpoint: ep.url(),
            detail: e.to_string(),
        })?;

        let mut header_buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut header_end = None;
        while header_end.is_none() {
            let n = sock.read(&mut tmp).map_err(|e| ZebraError::ProtocolError(e.to_string()))?;
            if n == 0 {
                return Err(ZebraError::ProtocolError("connection closed before HTTP headers".into()));
            }
            header_buf.extend_from_slice(&tmp[..n]);
            header_end = find_header_end(&header_buf);
            if header_buf.len() > 64 * 1024 {
                return Err(ZebraError::ProtocolError("HTTP response header too large".into()));
            }
        }
        let split = header_end.unwrap();
        let header_str = String::from_utf8_lossy(&header_buf[..split]);
        let status_code = parse_status_code(&header_str)?;
        if status_code >= 400 {
            let rest = String::from_utf8_lossy(&header_buf[split + 4..]).into_owned();
            return Err(ZebraError::ProtocolError(format!("HTTP {status_code}: {rest}")));
        }

        struct StreamState<'a> {
            req: &'a ZebraChatRequest,
            timer: &'a mut LatencyTimer,
            asm: Assembler,
            aborted: bool,
            prev_text_len: usize,
            prev_reason_len: usize,
            cached_tokens: u64,
            on_chunk: &'a mut dyn FnMut(ZebraStreamChunk) -> bool,
        }

        impl StreamState<'_> {
            fn handle(&mut self, payload: &str) {
                if self.req.cancel.load(Ordering::Relaxed) {
                    self.aborted = true;
                    return;
                }
                if let Ok(v) = json::parse(payload.trim()) {
                    if let Some(c) = v
                        .get("usage")
                        .and_then(|u| u.get("prompt_tokens_details"))
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                    {
                        self.cached_tokens = c;
                    }
                }
                let ch = self.asm.event(payload);
                if ch.text || ch.reasoning {
                    self.timer.mark_first_token();
                }
                let delta_text = self.asm.message.content[self.prev_text_len..].to_string();
                self.prev_text_len = self.asm.message.content.len();
                let delta_reasoning = self.asm.message.reasoning[self.prev_reason_len..].to_string();
                self.prev_reason_len = self.asm.message.reasoning.len();
                let keep_going = (self.on_chunk)(ZebraStreamChunk {
                    raw_sse_data: payload.into(),
                    delta_text,
                    delta_reasoning,
                    done: ch.done,
                });
                if !keep_going {
                    self.aborted = true;
                }
            }
        }

        let mut sse = Sse::new();
        let mut st = StreamState {
            req,
            timer: &mut timer,
            asm: Assembler::new(),
            aborted: false,
            prev_text_len: 0,
            prev_reason_len: 0,
            cached_tokens: 0,
            on_chunk,
        };

        if split + 4 < header_buf.len() {
            sse.feed(&header_buf[split + 4..], &mut |p| st.handle(p));
        }
        while !st.aborted && !st.asm.done {
            match sock.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => sse.feed(&tmp[..n], &mut |p| st.handle(p)),
                Err(e) => return Err(ZebraError::ProtocolError(e.to_string())),
            }
            if req.cancel.load(Ordering::Relaxed) {
                return Err(ZebraError::Cancelled);
            }
        }
        sse.finish(&mut |p| st.handle(p));
        let aborted = st.aborted;
        let mut asm = st.asm;
        let cached_tokens = st.cached_tokens;
        if aborted || req.cancel.load(Ordering::Relaxed) {
            return Err(ZebraError::Cancelled);
        }
        if let Some(err) = asm.error.take() {
            return Err(ZebraError::ProtocolError(err));
        }

        let prompt_tokens = asm
            .usage
            .map(|u| u.prompt)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| estimate_token_count(&req.prompt_text));
        let completion_tokens = asm
            .usage
            .map(|u| u.completion)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| estimate_token_count(&asm.message.content));

        let backend = if req.require_rtx && rtx_hw.is_some_and(|h| h.rtx_ready) {
            BackendTag::ZebraRtx
        } else if rtx_hw.is_some_and(|h| h.rtx_ready) {
            BackendTag::ZebraRtx
        } else {
            BackendTag::ZebraHttp
        };

        let metrics = timer.finish(
            &req.model_id,
            &req.quant,
            &req.architecture,
            backend,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            req.vram_est_bytes,
        );
        Ok(ZebraCompletion {
            text: asm.message.content,
            reasoning: asm.message.reasoning,
            metrics,
        })
    }
}

#[cfg(target_os = "hermit")]
fn run_zebra_oneshot_sexos(
    req: &ZebraChatRequest,
    model_path: &str,
    rtx_ready: bool,
    on_chunk: &mut dyn FnMut(ZebraStreamChunk) -> bool,
) -> Result<ZebraCompletion, ZebraError> {
    if req.require_rtx && !rtx_ready {
        return Err(ZebraError::RtxUnavailable {
            reason: "sexgpu-nv RTX hardware not active".into(),
        });
    }
    let mut cmd = std::process::Command::new("zebra");
    cmd.arg("run")
        .arg(model_path)
        .arg("-p")
        .arg(&req.prompt_text)
        .arg("-n")
        .arg(req.max_tokens.to_string())
        .arg("--temp")
        .arg(format!("{:.2}", req.temperature))
        .arg("-c")
        .arg(req.context_length.max(512).to_string());
    if !req.require_rtx && !rtx_ready {
        cmd.arg("--cpu");
    }
    let mut timer = LatencyTimer::start();
    let out = cmd.output().map_err(|e| ZebraError::DaemonOffline {
        endpoint: "pdx:zebra".into(),
        detail: e.to_string(),
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        return Err(ZebraError::ProtocolError(format!(
            "zebra run exited {:?}: {stderr}",
            out.status.code()
        )));
    }
    timer.mark_first_token();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let _ = on_chunk(ZebraStreamChunk {
        raw_sse_data: String::new(),
        delta_text: text.clone(),
        delta_reasoning: String::new(),
        done: true,
    });
    let prompt_tokens = estimate_token_count(&req.prompt_text);
    let completion_tokens = estimate_token_count(&text);
    let backend = if rtx_ready {
        BackendTag::ZebraRtx
    } else {
        BackendTag::ZebraCpu
    };
    let metrics = timer.finish(
        &req.model_id,
        &req.quant,
        &req.architecture,
        backend,
        prompt_tokens,
        completion_tokens,
        0,
        req.vram_est_bytes,
    );
    Ok(ZebraCompletion {
        text,
        reasoning: String::new(),
        metrics,
    })
}

/// Hardware status observed from SexOS `sexgpu-nv` via PDX (`sex_pdx::nvidia_gpu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SexOsRtxHardware {
    pub rtx_ready: bool,
    pub vram_bytes: u64,
}

#[cfg(target_os = "hermit")]
pub fn probe_sexos_rtx_hardware() -> Option<SexOsRtxHardware> {
    use sex_std::sex_pdx::nvidia_gpu::{
        nvk_capability_reply, ZebraRtxQueryReply, ZebraRtxState, NVK_CAPABILITY_OP,
        NVK_CAPABILITY_VERSION, NVK_CAP_SERVICE_EPOCH, SWEEP_SLOT, ZEBRA_RTX_OP_QUERY,
    };
    // Query PD53 (`sexgpu-nv`) service epoch and optional Zebra-on-RTX query opcode 0x352.
    let (status, cap_word, _) =
        sex_std::sex_pdx::pdx_call(SWEEP_SLOT, NVK_CAPABILITY_OP, NVK_CAPABILITY_VERSION, NVK_CAP_SERVICE_EPOCH, 0);
    let epoch_live = status == 0 && (cap_word & 0x0000_ffff_ffff_ffff) != 0 && cap_word != u64::MAX;
    let (z_status, z_word, _) = sex_std::sex_pdx::pdx_call(SWEEP_SLOT, ZEBRA_RTX_OP_QUERY, 1, 0, 0);
    if z_status == 0 {
        if let Some(q) = ZebraRtxQueryReply::decode(z_word) {
            return Some(SexOsRtxHardware {
                rtx_ready: matches!(q.state, ZebraRtxState::ReadyRtx | ZebraRtxState::Busy),
                vram_bytes: u64::from(q.vram_mib) << 20,
            });
        }
    }
    let _ = nvk_capability_reply;
    Some(SexOsRtxHardware {
        rtx_ready: epoch_live,
        vram_bytes: if epoch_live { 8 * (1u64 << 30) } else { 0 },
    })
}

#[cfg(not(target_os = "hermit"))]
pub fn probe_sexos_rtx_hardware() -> Option<SexOsRtxHardware> {
    None
}

/// Explicit host test mock transport. NEVER simulates or claims hardware RTX verification.
pub struct MockZebraTransport {
    pub offline_error: Option<ZebraError>,
    pub reply_tokens: Vec<String>,
    pub token_delay: Duration,
    pub available_models: Vec<String>,
}

impl Default for MockZebraTransport {
    fn default() -> Self {
        Self {
            offline_error: None,
            reply_tokens: vec![
                "Zebra ".into(),
                "mock ".into(),
                "streaming ".into(),
                "answer.".into(),
            ],
            token_delay: Duration::from_millis(2),
            available_models: vec!["qwen3-1.7b-q4_k_m".into()],
        }
    }
}

impl MockZebraTransport {
    pub fn offline(detail: impl Into<String>) -> Self {
        Self {
            offline_error: Some(ZebraError::DaemonOffline {
                endpoint: DEFAULT_ZEBRA_ENDPOINT.into(),
                detail: detail.into(),
            }),
            ..Self::default()
        }
    }

    pub fn rtx_unavailable(reason: impl Into<String>) -> Self {
        Self {
            offline_error: Some(ZebraError::RtxUnavailable {
                reason: reason.into(),
            }),
            ..Self::default()
        }
    }
}

impl ZebraTransport for MockZebraTransport {
    fn probe(&self) -> Result<ZebraStatus, ZebraError> {
        if let Some(err) = &self.offline_error {
            return Err(err.clone());
        }
        Ok(ZebraStatus {
            online: true,
            rtx_ready: false,
            backend: BackendTag::HostTestMock,
            endpoint: "mock://host-test".into(),
            active_model: self.available_models.first().cloned().unwrap_or_default(),
            available_models: self.available_models.clone(),
            vram_total_bytes: 0,
            detail: "Host test mock active (non-hardware)".into(),
        })
    }

    fn select_model(&self, model: &SomaModel, _rtx: bool, _context: u32) -> Result<ZebraStatus, ZebraError> {
        if let Some(err) = &self.offline_error {
            return Err(err.clone());
        }
        Ok(ZebraStatus {
            online: true,
            rtx_ready: false,
            backend: BackendTag::HostTestMock,
            endpoint: "mock://host-test".into(),
            active_model: model.display_name.clone(),
            available_models: vec![model.display_name.clone()],
            vram_total_bytes: 0,
            detail: format!("Host test mock selected {}", model.display_name),
        })
    }

    fn stream_chat(
        &self,
        req: &ZebraChatRequest,
        on_chunk: &mut dyn FnMut(ZebraStreamChunk) -> bool,
    ) -> Result<ZebraCompletion, ZebraError> {
        if let Some(err) = &self.offline_error {
            return Err(err.clone());
        }
        let mut timer = LatencyTimer::start();
        let mut full = String::new();
        for (i, tok) in self.reply_tokens.iter().enumerate() {
            if req.cancel.load(Ordering::Relaxed) {
                return Err(ZebraError::Cancelled);
            }
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay);
            }
            timer.mark_first_token();
            full.push_str(tok);
            let done = i + 1 == self.reply_tokens.len();
            let sse_payload = obj([
                ("id", "mock-1".into()),
                ("object", "chat.completion.chunk".into()),
                ("model", req.model_id.as_str().into()),
                (
                    "choices",
                    Value::Array(vec![obj([
                        ("index", 0u64.into()),
                        ("delta", obj([("content", tok.as_str().into())])),
                        ("finish_reason", if done { "stop".into() } else { Value::Null }),
                    ])]),
                ),
            ])
            .to_json();
            if !on_chunk(ZebraStreamChunk {
                raw_sse_data: sse_payload,
                delta_text: tok.clone(),
                delta_reasoning: String::new(),
                done,
            }) {
                return Err(ZebraError::Cancelled);
            }
        }
        let prompt_tokens = estimate_token_count(&req.prompt_text);
        let completion_tokens = self.reply_tokens.len().max(1) as u64;
        // CRITICAL: Host mock ALWAYS records BackendTag::HostTestMock & hardware_verified = false.
        let metrics = timer.finish(
            &req.model_id,
            &req.quant,
            &req.architecture,
            BackendTag::HostTestMock,
            prompt_tokens,
            completion_tokens,
            0,
            req.vram_est_bytes,
        );
        Ok(ZebraCompletion {
            text: full,
            reasoning: String::new(),
            metrics,
        })
    }
}

fn infer_quant_from_id(id: &str) -> String {
    let q = crate::soma_models::QuantKind::from_tag(id);
    q.as_str().to_string()
}

fn estimate_token_count(text: &str) -> u64 {
    let words = text.split_whitespace().count() as u64;
    if words == 0 && !text.is_empty() {
        1
    } else {
        words.max(1)
    }
}

fn join_base_path(base: &str, sub: &str) -> String {
    let b = base.trim_end_matches('/');
    if b.is_empty() {
        sub.to_string()
    } else {
        format!("{b}{sub}")
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_status_code(headers: &str) -> Result<u16, ZebraError> {
    let first = headers.lines().next().unwrap_or("");
    let code = first
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| ZebraError::ProtocolError(format!("bad HTTP status line: {first}")))?;
    Ok(code)
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, String), ZebraError> {
    let Some(split) = find_header_end(raw) else {
        return Err(ZebraError::ProtocolError("incomplete HTTP response".into()));
    };
    let hdr = String::from_utf8_lossy(&raw[..split]);
    let code = parse_status_code(&hdr)?;
    let body = String::from_utf8_lossy(&raw[split + 4..]).into_owned();
    Ok((code, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn http_sse_transport_streams_tokens_and_records_wall_clock_metrics() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.starts_with("GET /v1/models") {
                    let body = r#"{"object":"list","data":[{"id":"qwen3-1.7b-q4_k_m","owned_by":"zebra"}]}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").unwrap();
                    let chunks = [
                        r#"data: {"id":"1","object":"chat.completion.chunk","model":"qwen3-1.7b-q4_k_m","choices":[{"index":0,"delta":{"content":"Paris"},"finish_reason":null}]}"#,
                        r#"data: {"id":"1","object":"chat.completion.chunk","model":"qwen3-1.7b-q4_k_m","choices":[{"index":0,"delta":{"content":" is the capital."},"finish_reason":"stop"}],"usage":{"prompt_tokens":32,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":8}}}"#,
                        "data: [DONE]",
                    ];
                    for c in chunks {
                        std::thread::sleep(Duration::from_millis(5));
                        stream.write_all(format!("{c}\n\n").as_bytes()).unwrap();
                        stream.flush().unwrap();
                    }
                }
            }
        });

        let transport = ZebraHttpTransport::new(format!("http://127.0.0.1:{port}/v1"));
        let status = transport.probe().unwrap();
        assert!(status.online);
        assert_eq!(status.available_models, vec!["qwen3-1.7b-q4_k_m"]);

        let mut chat = Chat::new();
        chat.model = "qwen3-1.7b-q4_k_m".into();
        chat.messages.push(Message::new(Role::User, "What is the capital of France?"));
        let req = ZebraChatRequest::from_chat(&chat, None, false, 4096, Arc::new(AtomicBool::new(false)));

        let mut streamed = Vec::new();
        let completion = transport
            .stream_chat(&req, &mut |chunk| {
                if !chunk.delta_text.is_empty() {
                    streamed.push(chunk.delta_text);
                }
                true
            })
            .unwrap();

        assert_eq!(completion.text, "Paris is the capital.");
        assert_eq!(streamed, vec!["Paris", " is the capital."]);
        assert_eq!(completion.metrics.prompt_tokens, 32);
        assert_eq!(completion.metrics.completion_tokens, 5);
        assert_eq!(completion.metrics.cached_tokens, 8);
        assert_eq!(completion.metrics.quant, "Q4_K_M");
        assert!(completion.metrics.ttft_ms > 0.0);
        assert!(completion.metrics.decode_tok_s > 0.0);
        assert!(!completion.metrics.hardware_verified);
        handle.join().unwrap();
    }

    #[test]
    fn offline_daemon_returns_structured_error_and_mock_never_fakes_rtx() {
        let offline = ZebraHttpTransport::new("http://127.0.0.1:9/v1");
        let err = offline.probe().unwrap_err();
        assert!(matches!(err, ZebraError::DaemonOffline { .. }));

        let mock_off = MockZebraTransport::offline("socket refused");
        assert!(matches!(mock_off.probe(), Err(ZebraError::DaemonOffline { .. })));

        let mock_no_rtx = MockZebraTransport::rtx_unavailable("RTX powered off");
        assert!(matches!(mock_no_rtx.probe(), Err(ZebraError::RtxUnavailable { .. })));

        let mock = MockZebraTransport::default();
        let mut chat = Chat::new();
        chat.model = "qwen3-1.7b-q4_k_m".into();
        chat.messages.push(Message::new(Role::User, "Hello Zebra"));
        let req = ZebraChatRequest::from_chat(&chat, None, true, 4096, Arc::new(AtomicBool::new(false)));
        let mut chunks = 0usize;
        let out = mock
            .stream_chat(&req, &mut |c| {
                if !c.delta_text.is_empty() {
                    chunks += 1;
                }
                true
            })
            .unwrap();
        assert_eq!(chunks, 4);
        assert_eq!(out.text, "Zebra mock streaming answer.");
        assert_eq!(out.metrics.backend, BackendTag::HostTestMock);
        assert!(!out.metrics.hardware_verified);
    }
}
