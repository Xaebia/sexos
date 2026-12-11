// SPDX-License-Identifier: GPL-3.0-only
//! Local GPU AI dispatcher (`sexgpu-nv` / `sex-cuda` / CPU fallback) routing
//! Whisper STT, CLIP photo embeddings (for `sex-vault` Gaze smart search), and
//! local LLM completions with VRAM budget tracking.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::json_escape;

/// Compute backend available on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComputeBackend {
    SexGpuNv,
    SexCuda,
    CpuFallback,
}

impl ComputeBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SexGpuNv => "sexgpu-nv",
            Self::SexCuda => "sex-cuda",
            Self::CpuFallback => "cpu-fallback",
        }
    }
}

/// Registered compute device and its live VRAM budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeDevice {
    pub backend: ComputeBackend,
    pub name: String,
    pub total_vram_mb: u32,
    pub reserved_vram_mb: u32,
    pub used_vram_mb: u32,
    pub healthy: bool,
    pub temperature_c: u8,
}

impl ComputeDevice {
    pub fn available_vram_mb(&self) -> u32 {
        self.total_vram_mb
            .saturating_sub(self.reserved_vram_mb)
            .saturating_sub(self.used_vram_mb)
    }

    pub fn can_fit(&self, required_vram_mb: u32) -> bool {
        if !self.healthy {
            return false;
        }
        if self.backend == ComputeBackend::CpuFallback {
            return true;
        }
        self.available_vram_mb() >= required_vram_mb
    }
}

/// Supported local AI workloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiTaskKind {
    WhisperStt {
        model: String,
        audio_ms: u32,
        language: Option<String>,
    },
    ClipEmbedding {
        model: String,
        vault_asset_id: String,
        dimensions: u16,
    },
    LlmCompletion {
        model: String,
        prompt_tokens: u32,
        max_tokens: u32,
    },
}

impl AiTaskKind {
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::WhisperStt { .. } => "whisper-stt",
            Self::ClipEmbedding { .. } => "clip-embedding",
            Self::LlmCompletion { .. } => "llm-completion",
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::WhisperStt { model, .. } => model,
            Self::ClipEmbedding { model, .. } => model,
            Self::LlmCompletion { model, .. } => model,
        }
    }

    /// Default estimated VRAM footprint (MiB) if caller does not override.
    pub fn default_vram_mb(&self) -> u32 {
        match self {
            Self::WhisperStt { .. } => 1_536,
            Self::ClipEmbedding { .. } => 768,
            Self::LlmCompletion { max_tokens, .. } => {
                4_096 + ((*max_tokens / 1024).min(4) * 512)
            }
        }
    }
}

/// Execution status of a local AI job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiJobStatus {
    Queued,
    Dispatched,
    Completed,
    Failed,
}

impl AiJobStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Dispatched => "dispatched",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// A tracked local AI job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiJob {
    pub id: String,
    pub kind: AiTaskKind,
    pub vram_required_mb: u32,
    pub priority: u8,
    pub allow_cpu_fallback: bool,
    pub assigned_backend: Option<ComputeBackend>,
    pub status: AiJobStatus,
    pub created_ms: u64,
    pub started_ms: Option<u64>,
    pub completed_ms: Option<u64>,
    pub output_summary: Option<String>,
}

/// Dispatcher errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiError {
    JobNotFound,
    NoCapableBackend,
    InvalidState,
}

/// Local GPU AI dispatcher with VRAM budget tracking and fallback routing.
#[derive(Clone, Debug)]
pub struct LocalAiDispatcher {
    devices: BTreeMap<ComputeBackend, ComputeDevice>,
    jobs: BTreeMap<String, AiJob>,
    next_seq: u64,
}

impl Default for LocalAiDispatcher {
    fn default() -> Self {
        let mut d = Self {
            devices: BTreeMap::new(),
            jobs: BTreeMap::new(),
            next_seq: 0,
        };
        d.register_device(ComputeDevice {
            backend: ComputeBackend::CpuFallback,
            name: String::from("SexOS Host CPU (AVX2/NEON)"),
            total_vram_mb: 0,
            reserved_vram_mb: 0,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 42,
        });
        d
    }
}

impl LocalAiDispatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_device(&mut self, device: ComputeDevice) {
        self.devices.insert(device.backend, device);
    }

    pub fn set_device_health(&mut self, backend: ComputeBackend, healthy: bool) {
        if let Some(dev) = self.devices.get_mut(&backend) {
            dev.healthy = healthy;
        }
    }

    /// Enqueues a new AI inference job.
    pub fn submit_job(
        &mut self,
        kind: AiTaskKind,
        vram_override_mb: Option<u32>,
        priority: u8,
        allow_cpu_fallback: bool,
        now_ms: u64,
    ) -> String {
        self.next_seq += 1;
        let id = format!("ai-job-{}", self.next_seq);
        let vram_required_mb = vram_override_mb.unwrap_or_else(|| kind.default_vram_mb());
        let job = AiJob {
            id: id.clone(),
            kind,
            vram_required_mb,
            priority,
            allow_cpu_fallback,
            assigned_backend: None,
            status: AiJobStatus::Queued,
            created_ms: now_ms,
            started_ms: None,
            completed_ms: None,
            output_summary: None,
        };
        self.jobs.insert(id.clone(), job);
        id
    }

    /// Selects the highest-priority queued job that fits into an available backend
    /// (`sexgpu-nv` -> `sex-cuda` -> `cpu-fallback`), reserves VRAM, and marks it `Dispatched`.
    pub fn dispatch_next(&mut self, now_ms: u64) -> Option<(String, ComputeBackend)> {
        let mut candidates: Vec<(u8, u64, String, u32, bool)> = self
            .jobs
            .values()
            .filter(|j| j.status == AiJobStatus::Queued)
            .map(|j| {
                (
                    j.priority,
                    u64::MAX - j.created_ms,
                    j.id.clone(),
                    j.vram_required_mb,
                    j.allow_cpu_fallback,
                )
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        for (_, _, job_id, vram_req, allow_cpu) in candidates {
            if let Some(backend) = self.select_backend(vram_req, allow_cpu) {
                if backend != ComputeBackend::CpuFallback {
                    if let Some(dev) = self.devices.get_mut(&backend) {
                        dev.used_vram_mb = dev.used_vram_mb.saturating_add(vram_req);
                    }
                }
                if let Some(job) = self.jobs.get_mut(&job_id) {
                    job.assigned_backend = Some(backend);
                    job.status = AiJobStatus::Dispatched;
                    job.started_ms = Some(now_ms);
                }
                return Some((job_id, backend));
            }
        }
        None
    }

    fn select_backend(&self, vram_req: u32, allow_cpu: bool) -> Option<ComputeBackend> {
        let order = [
            ComputeBackend::SexGpuNv,
            ComputeBackend::SexCuda,
            ComputeBackend::CpuFallback,
        ];
        for backend in order {
            if backend == ComputeBackend::CpuFallback && !allow_cpu {
                continue;
            }
            if let Some(dev) = self.devices.get(&backend) {
                if dev.can_fit(vram_req) {
                    return Some(backend);
                }
            }
        }
        None
    }

    /// Marks a dispatched job completed (or failed) and releases its reserved VRAM.
    pub fn finish_job(
        &mut self,
        job_id: &str,
        succeeded: bool,
        output_summary: impl Into<String>,
        now_ms: u64,
    ) -> Result<(), AiError> {
        let (backend, vram) = {
            let job = self.jobs.get_mut(job_id).ok_or(AiError::JobNotFound)?;
            if job.status != AiJobStatus::Dispatched {
                return Err(AiError::InvalidState);
            }
            job.status = if succeeded {
                AiJobStatus::Completed
            } else {
                AiJobStatus::Failed
            };
            job.completed_ms = Some(now_ms);
            job.output_summary = Some(output_summary.into());
            (job.assigned_backend, job.vram_required_mb)
        };

        if let Some(b) = backend {
            if b != ComputeBackend::CpuFallback {
                if let Some(dev) = self.devices.get_mut(&b) {
                    dev.used_vram_mb = dev.used_vram_mb.saturating_sub(vram);
                }
            }
        }
        Ok(())
    }

    pub fn device(&self, backend: ComputeBackend) -> Option<&ComputeDevice> {
        self.devices.get(&backend)
    }

    pub fn job(&self, job_id: &str) -> Option<&AiJob> {
        self.jobs.get(job_id)
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"devices\":[");
        for (i, d) in self.devices.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"backend\":\"{}\",\"name\":\"{}\",\"total_vram_mb\":{},\"reserved_vram_mb\":{},\"used_vram_mb\":{},\"available_vram_mb\":{},\"healthy\":{},\"temp_c\":{}}}",
                d.backend.as_str(),
                json_escape(&d.name),
                d.total_vram_mb,
                d.reserved_vram_mb,
                d.used_vram_mb,
                d.available_vram_mb(),
                d.healthy,
                d.temperature_c
            ));
        }
        out.push_str("],\"jobs\":[");
        for (i, j) in self.jobs.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let backend = j
                .assigned_backend
                .map(|b| b.as_str())
                .unwrap_or("unassigned");
            out.push_str(&format!(
                "{{\"id\":\"{}\",\"kind\":\"{}\",\"model\":\"{}\",\"vram_mb\":{},\"priority\":{},\"backend\":\"{}\",\"status\":\"{}\"}}",
                json_escape(&j.id),
                j.kind.kind_str(),
                json_escape(j.kind.model_name()),
                j.vram_required_mb,
                j.priority,
                backend,
                j.status.as_str()
            ));
        }
        out.push_str("]}");
        out
    }
}
