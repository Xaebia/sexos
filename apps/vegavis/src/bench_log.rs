// SPDX-License-Identifier: GPL-3.0-only
//! Wall-clock inference performance measurement, structured `[vegavis.zebra]`
//! hardware telemetry logging, and persistent benchmark summary storage.
//!
//! Honest reporting rule:
//! - `BackendTag::ZebraRtx` sets `hardware_verified = true` only when SexOS `sexgpu-nv`
//!   reports an active RTX GPU service (`platform::probe_rtx_ready()`) and RTX execution
//!   is enabled.
//! - `BackendTag::ZebraCpu` and `BackendTag::ZebraHttp` ALWAYS set `hardware_verified = false`
//!   so host/CPU runs are never confused with RTX hardware runs.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use vegavis_core::json::{self, obj, Value};

pub const DEFAULT_BENCH_JSONL: &str = "zebra_bench.jsonl";
pub const DEFAULT_BENCH_SUMMARY: &str = "zebra_bench_summary.json";

/// Execution backend tag recorded in every benchmark entry and `[vegavis.zebra]` log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendTag {
    ZebraRtx,
    ZebraCpu,
    ZebraHttp,
}

impl BackendTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ZebraRtx => "zebra-rtx",
            Self::ZebraCpu => "zebra-cpu",
            Self::ZebraHttp => "zebra-http",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim() {
            "zebra-rtx" => Self::ZebraRtx,
            "zebra-cpu" => Self::ZebraCpu,
            "zebra-http" => Self::ZebraHttp,
            _ => Self::ZebraHttp,
        }
    }

    pub fn is_hardware_rtx(self) -> bool {
        matches!(self, Self::ZebraRtx)
    }
}

/// Extracts `usage.prompt_tokens_details.cached_tokens` from an OpenAI/Zebra SSE event payload.
pub fn extract_cached_tokens(sse_payload: &str) -> Option<u64> {
    let trimmed = sse_payload.trim();
    if !trimmed.starts_with('{') || !trimmed.contains("cached_tokens") {
        return None;
    }
    let v = json::parse(trimmed).ok()?;
    v.get("usage")?
        .get("prompt_tokens_details")?
        .get("cached_tokens")?
        .as_u64()
}

/// Measured wall-clock performance and hardware telemetry for one Zebra completion.
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceMetrics {
    pub timestamp_unix_s: u64,
    pub model_id: String,
    pub quant: String,
    pub architecture: String,
    pub backend: BackendTag,
    pub hardware_verified: bool,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub vram_est_bytes: u64,
}

impl InferenceMetrics {
    /// Formats a structured single-line `[vegavis.zebra]` serial/log telemetry record.
    /// Token fields are sanitized and bounded so the whole line stays well within
    /// SexOS's 256-byte `serial_record_buffer::CAPACITY`.
    pub fn format_telemetry_line(&self) -> String {
        format!(
            "[vegavis.zebra] backend={} model={} quant={} arch={} prompt_tok={} gen_tok={} cached_tok={} ttft_ms={:.1} prefill_tps={:.1} decode_tps={:.1} total_ms={:.1} hw_verified={}",
            self.backend.as_str(),
            sanitize_log_token_bounded(&self.model_id, 32),
            sanitize_log_token_bounded(&self.quant, 12),
            sanitize_log_token_bounded(&self.architecture, 16),
            self.prompt_tokens,
            self.completion_tokens,
            self.cached_tokens,
            clamp_nonneg_finite(self.ttft_ms),
            clamp_nonneg_finite(self.prefill_tok_s),
            clamp_nonneg_finite(self.decode_tok_s),
            clamp_nonneg_finite(self.total_ms),
            self.hardware_verified,
        )
    }

    /// Formats a concise one-line status string for the Vegavis footer bar.
    pub fn format_footer_line(&self) -> String {
        let q = if self.quant.is_empty() {
            "GGUF".to_string()
        } else {
            sanitize_log_token_bounded(&self.quant, 16)
        };
        format!(
            "prefill {:.1} tok/s · decode {:.1} tok/s · TTFT {:.0} ms · {} tok · {} · {}",
            clamp_nonneg_finite(self.prefill_tok_s),
            clamp_nonneg_finite(self.decode_tok_s),
            clamp_nonneg_finite(self.ttft_ms),
            self.completion_tokens,
            q,
            self.backend.as_str()
        )
    }

    pub fn emit_log(&self) {
        crate::platform::log(&self.format_telemetry_line());
    }

    pub fn to_json_value(&self) -> Value {
        obj([
            ("ts", (self.timestamp_unix_s as f64).into()),
            ("model_id", self.model_id.as_str().into()),
            ("quant", self.quant.as_str().into()),
            ("architecture", self.architecture.as_str().into()),
            ("backend", self.backend.as_str().into()),
            ("hardware_verified", self.hardware_verified.into()),
            ("prompt_tokens", self.prompt_tokens.into()),
            ("completion_tokens", self.completion_tokens.into()),
            ("cached_tokens", self.cached_tokens.into()),
            ("ttft_ms", clamp_nonneg_finite(self.ttft_ms).into()),
            ("prefill_ms", clamp_nonneg_finite(self.prefill_ms).into()),
            ("decode_ms", clamp_nonneg_finite(self.decode_ms).into()),
            ("total_ms", clamp_nonneg_finite(self.total_ms).into()),
            ("prefill_tok_s", clamp_nonneg_finite(self.prefill_tok_s).into()),
            ("decode_tok_s", clamp_nonneg_finite(self.decode_tok_s).into()),
            ("vram_est_bytes", self.vram_est_bytes.into()),
        ])
    }

    pub fn from_json_value(v: &Value) -> Option<Self> {
        let model_id = v.str_of("model_id").to_string();
        if model_id.is_empty() {
            return None;
        }
        let backend = BackendTag::from_str(v.str_of("backend"));
        let raw_hw = v.get("hardware_verified").and_then(Value::as_bool).unwrap_or(false);
        let finite = |k: &str| {
            clamp_nonneg_finite(v.get(k).and_then(Value::as_f64).unwrap_or(0.0))
        };
        Some(Self {
            timestamp_unix_s: v.get("ts").and_then(Value::as_u64).unwrap_or(0),
            model_id,
            quant: v.str_of("quant").to_string(),
            architecture: v.str_of("architecture").to_string(),
            backend,
            // Never allow deserialized non-RTX runs to claim hardware verification.
            hardware_verified: raw_hw && backend.is_hardware_rtx(),
            prompt_tokens: v.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            completion_tokens: v.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            cached_tokens: v.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0),
            ttft_ms: finite("ttft_ms"),
            prefill_ms: finite("prefill_ms"),
            decode_ms: finite("decode_ms"),
            total_ms: finite("total_ms"),
            prefill_tok_s: finite("prefill_tok_s"),
            decode_tok_s: finite("decode_tok_s"),
            vram_est_bytes: v.get("vram_est_bytes").and_then(Value::as_u64).unwrap_or(0),
        })
    }
}

/// Real wall-clock stopwatch measuring TTFT, prefill tok/s, and decode tok/s.
pub struct LatencyTimer {
    started: Instant,
    first_token: Option<Instant>,
}

impl LatencyTimer {
    pub fn start() -> Self {
        Self {
            started: Instant::now(),
            first_token: None,
        }
    }

    pub fn mark_first_token(&mut self) {
        if self.first_token.is_none() {
            self.first_token = Some(Instant::now());
        }
    }

    pub fn finish(
        self,
        model_id: &str,
        quant: &str,
        architecture: &str,
        backend: BackendTag,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
        vram_est_bytes: u64,
    ) -> InferenceMetrics {
        let now = Instant::now();
        let total_ms = (now.duration_since(self.started).as_secs_f64() * 1000.0).max(0.001);
        let ttft_ms = self
            .first_token
            .map(|t| (t.duration_since(self.started).as_secs_f64() * 1000.0).max(0.001))
            .unwrap_or(total_ms);
        let prefill_ms = ttft_ms;
        let decode_ms = (total_ms - ttft_ms).max(0.0);

        let prefill_tok_s = if prompt_tokens > 0 {
            prompt_tokens as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if completion_tokens > 1 && decode_ms > 0.001 {
            (completion_tokens - 1) as f64 / (decode_ms / 1000.0)
        } else if completion_tokens > 0 {
            completion_tokens as f64 / (total_ms / 1000.0)
        } else {
            0.0
        };

        InferenceMetrics {
            timestamp_unix_s: crate::platform::now(),
            model_id: model_id.into(),
            quant: quant.into(),
            architecture: architecture.into(),
            backend,
            hardware_verified: backend.is_hardware_rtx(),
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            ttft_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            prefill_tok_s,
            decode_tok_s,
            vram_est_bytes,
        }
    }
}

/// Aggregated summary persisted alongside `zebra_bench.jsonl`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BenchSummary {
    pub total_runs: usize,
    pub hw_verified_runs: usize,
    pub avg_ttft_ms: f64,
    pub avg_prefill_tok_s: f64,
    pub avg_decode_tok_s: f64,
    pub best_decode_tok_s: f64,
    pub best_decode_model: String,
    pub last_quant: String,
    pub last_backend: String,
}

/// Persistent benchmark log (`zebra_bench.jsonl` + `zebra_bench_summary.json`).
pub struct BenchLog {
    jsonl_path: PathBuf,
    summary_path: PathBuf,
    pub entries: Vec<InferenceMetrics>,
}

impl Default for BenchLog {
    fn default() -> Self {
        Self::new(PathBuf::from(DEFAULT_BENCH_JSONL), PathBuf::from(DEFAULT_BENCH_SUMMARY))
    }
}

impl BenchLog {
    pub fn new(jsonl_path: PathBuf, summary_path: PathBuf) -> Self {
        let mut log = Self {
            jsonl_path,
            summary_path,
            entries: Vec::new(),
        };
        log.reload();
        log
    }

    pub fn reload(&mut self) {
        self.entries.clear();
        let Ok(text) = fs::read_to_string(&self.jsonl_path) else { return };
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = json::parse(trimmed) {
                if let Some(m) = InferenceMetrics::from_json_value(&v) {
                    self.entries.push(m);
                }
            }
        }
    }

    pub fn record(&mut self, metrics: InferenceMetrics) -> Result<(), String> {
        metrics.emit_log();
        if let Some(parent) = self.jsonl_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.jsonl_path)
            .map_err(|e| format!("open {}: {e}", self.jsonl_path.display()))?;
        writeln!(f, "{}", metrics.to_json_value().to_json())
            .map_err(|e| format!("write {}: {e}", self.jsonl_path.display()))?;
        self.entries.push(metrics);
        self.write_summary()?;
        Ok(())
    }

    pub fn summary(&self) -> BenchSummary {
        if self.entries.is_empty() {
            return BenchSummary::default();
        }
        let n = self.entries.len() as f64;
        let hw_verified_runs = self.entries.iter().filter(|m| m.hardware_verified).count();
        let avg_ttft_ms = clamp_nonneg_finite(
            self.entries.iter().map(|m| clamp_nonneg_finite(m.ttft_ms)).sum::<f64>() / n,
        );
        let avg_prefill_tok_s = clamp_nonneg_finite(
            self.entries.iter().map(|m| clamp_nonneg_finite(m.prefill_tok_s)).sum::<f64>() / n,
        );
        let avg_decode_tok_s = clamp_nonneg_finite(
            self.entries.iter().map(|m| clamp_nonneg_finite(m.decode_tok_s)).sum::<f64>() / n,
        );
        let best = self.entries.iter().max_by(|a, b| {
            clamp_nonneg_finite(a.decode_tok_s).total_cmp(&clamp_nonneg_finite(b.decode_tok_s))
        });
        let last = self.entries.last();
        BenchSummary {
            total_runs: self.entries.len(),
            hw_verified_runs,
            avg_ttft_ms,
            avg_prefill_tok_s,
            avg_decode_tok_s,
            best_decode_tok_s: best.map_or(0.0, |m| clamp_nonneg_finite(m.decode_tok_s)),
            best_decode_model: best.map_or_else(String::new, |m| m.model_id.clone()),
            last_quant: last.map_or_else(String::new, |m| m.quant.clone()),
            last_backend: last.map_or_else(String::new, |m| m.backend.as_str().to_string()),
        }
    }

    fn write_summary(&self) -> Result<(), String> {
        let s = self.summary();
        let v = obj([
            ("total_runs", (s.total_runs as u64).into()),
            ("hw_verified_runs", (s.hw_verified_runs as u64).into()),
            ("avg_ttft_ms", s.avg_ttft_ms.into()),
            ("avg_prefill_tok_s", s.avg_prefill_tok_s.into()),
            ("avg_decode_tok_s", s.avg_decode_tok_s.into()),
            ("best_decode_tok_s", s.best_decode_tok_s.into()),
            ("best_decode_model", s.best_decode_model.as_str().into()),
            ("last_quant", s.last_quant.as_str().into()),
            ("last_backend", s.last_backend.as_str().into()),
        ]);
        fs::write(&self.summary_path, v.to_json())
            .map_err(|e| format!("write {}: {e}", self.summary_path.display()))
    }
}

fn clamp_nonneg_finite(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

/// Sanitizes an untrusted token for single-line structured `[vegavis.zebra]` logs:
/// replaces whitespace, control chars, quotes, and backslashes with `_` and caps at 48 bytes.
pub(crate) fn sanitize_log_token(s: &str) -> String {
    sanitize_log_token_bounded(s, 48)
}

fn sanitize_log_token_bounded(s: &str, max_bytes: usize) -> String {
    let mut cleaned = String::new();
    for c in s.chars() {
        let mapped = if c.is_whitespace() || c.is_control() || c == '"' || c == '\\' {
            '_'
        } else {
            c
        };
        if cleaned.len() + mapped.len_utf8() > max_bytes {
            break;
        }
        cleaned.push(mapped);
    }
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_timer_and_telemetry_formatting_are_honest() {
        let mut timer = LatencyTimer::start();
        std::thread::sleep(std::time::Duration::from_millis(8));
        timer.mark_first_token();
        std::thread::sleep(std::time::Duration::from_millis(12));

        let rtx = timer.finish(
            "qwen3-1.7b",
            "Q4_K_M",
            "qwen3",
            BackendTag::ZebraRtx,
            120,
            24,
            16,
            1_400_000_000,
        );
        assert!(rtx.hardware_verified);
        assert!(rtx.ttft_ms >= 5.0);
        assert!(rtx.total_ms > rtx.ttft_ms);
        assert!(rtx.prefill_tok_s > 0.0);
        assert!(rtx.decode_tok_s > 0.0);
        let line = rtx.format_telemetry_line();
        assert!(line.contains("[vegavis.zebra] backend=zebra-rtx"));
        assert!(line.contains("quant=Q4_K_M"));
        assert!(line.contains("hw_verified=true"));
        assert!(line.contains("prefill_tps="));
        assert!(line.contains("decode_tps="));
        assert!(line.contains("ttft_ms="));
        let footer = rtx.format_footer_line();
        assert!(footer.contains("prefill "));
        assert!(footer.contains("decode "));
        assert!(footer.contains("TTFT "));
        assert!(footer.contains("Q4_K_M"));

        let mut cpu_timer = LatencyTimer::start();
        cpu_timer.mark_first_token();
        let cpu = cpu_timer.finish(
            "qwen3-1.7b",
            "Q6_K",
            "qwen3",
            BackendTag::ZebraCpu,
            64,
            16,
            0,
            1_800_000_000,
        );
        assert!(!cpu.hardware_verified);
        assert!(cpu.format_telemetry_line().contains("backend=zebra-cpu"));
        assert!(cpu.format_telemetry_line().contains("hw_verified=false"));

        // Cached prompt token extraction from OpenAI/Zebra SSE usage chunk
        let sse = r#"{"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":24,"prompt_tokens_details":{"cached_tokens":96}}}"#;
        assert_eq!(extract_cached_tokens(sse), Some(96));
        assert_eq!(extract_cached_tokens("[DONE]"), None);
    }

    #[test]
    fn bench_log_persists_jsonl_and_summary_roundtrip() {
        let dir = std::env::temp_dir().join(format!("vegavis-bench-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let jsonl = dir.join("zebra_bench.jsonl");
        let summary = dir.join("zebra_bench_summary.json");

        let mut log = BenchLog::new(jsonl.clone(), summary.clone());
        log.record(InferenceMetrics {
            timestamp_unix_s: 1700000001,
            model_id: "llama32-3b".into(),
            quant: "Q4_K_M".into(),
            architecture: "llama".into(),
            backend: BackendTag::ZebraRtx,
            hardware_verified: true,
            prompt_tokens: 100,
            completion_tokens: 50,
            cached_tokens: 0,
            ttft_ms: 25.0,
            prefill_ms: 25.0,
            decode_ms: 500.0,
            total_ms: 525.0,
            prefill_tok_s: 4000.0,
            decode_tok_s: 98.0,
            vram_est_bytes: 2_000_000_000,
        })
        .unwrap();
        log.record(InferenceMetrics {
            timestamp_unix_s: 1700000002,
            model_id: "qwen3-1.7b".into(),
            quant: "Q6_K".into(),
            architecture: "qwen3".into(),
            backend: BackendTag::ZebraHttp,
            hardware_verified: false,
            prompt_tokens: 80,
            completion_tokens: 40,
            cached_tokens: 10,
            ttft_ms: 15.0,
            prefill_ms: 15.0,
            decode_ms: 400.0,
            total_ms: 415.0,
            prefill_tok_s: 5333.3,
            decode_tok_s: 97.5,
            vram_est_bytes: 1_500_000_000,
        })
        .unwrap();

        let reloaded = BenchLog::new(jsonl, summary.clone());
        assert_eq!(reloaded.entries.len(), 2);
        assert!(reloaded.entries[0].hardware_verified);
        assert!(!reloaded.entries[1].hardware_verified);
        let sum = reloaded.summary();
        assert_eq!(sum.total_runs, 2);
        assert_eq!(sum.hw_verified_runs, 1);
        assert_eq!(sum.best_decode_model, "llama32-3b");
        assert!(fs::read_to_string(&summary).unwrap().contains("\"hw_verified_runs\":1"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_sanitizes_control_quotes_bounds_length_and_clamps_nonfinite_floats() {
        // 0 tokens & immediate finish must yield finite 0.0 rates without NaN/inf.
        let zero = LatencyTimer::start().finish(
            "empty-run",
            "Q4_K",
            "qwen3",
            BackendTag::ZebraHttp,
            0,
            0,
            0,
            0,
        );
        assert_eq!(zero.prefill_tok_s, 0.0);
        assert_eq!(zero.decode_tok_s, 0.0);
        assert!(zero.ttft_ms.is_finite() && zero.ttft_ms >= 0.0);

        // Log injection (newline, CR, NUL, quotes, backslash) + adversarial 200-char fields.
        let evil_model = format!("evil\n[vegavis.zebra]\r\"\\{}\0", "A".repeat(200));
        let evil_quant = format!("Q4_K\n{}", "Q".repeat(120));
        let evil_arch = format!("qwen3\t\"\\{}", "X".repeat(120));
        let bad = InferenceMetrics {
            timestamp_unix_s: 1,
            model_id: evil_model,
            quant: evil_quant,
            architecture: evil_arch,
            backend: BackendTag::ZebraRtx,
            hardware_verified: true,
            prompt_tokens: 100,
            completion_tokens: 50,
            cached_tokens: 0,
            ttft_ms: f64::NAN,
            prefill_ms: f64::INFINITY,
            decode_ms: f64::NEG_INFINITY,
            total_ms: -42.0,
            prefill_tok_s: f64::INFINITY,
            decode_tok_s: f64::NAN,
            vram_est_bytes: 0,
        };
        let line = bad.format_telemetry_line();
        assert!(line.len() < 256, "telemetry line ({}B) exceeded 256B serial_record_buffer::CAPACITY: {line}", line.len());
        assert!(!line.contains('\n') && !line.contains('\r') && !line.contains('\0'));
        assert!(!line.contains('"') && !line.contains('\\'));
        assert!(!line.contains("NaN") && !line.contains("inf"));
        assert!(line.ends_with("hw_verified=true"));
        assert!(sanitize_log_token(&"Z".repeat(120)).len() <= 48);

        let footer = bad.format_footer_line();
        assert!(!footer.contains("NaN") && !footer.contains("inf") && !footer.contains('\n'));

        // JSON 1e309 (overflows f64 to inf) + negative values clamp cleanly to 0.0.
        let raw_json = r#"{"model_id":"m","backend":"zebra-http","hardware_verified":true,"ttft_ms":1e309,"prefill_ms":-10.0,"decode_ms":1e309,"total_ms":1e309,"prefill_tok_s":1e309,"decode_tok_s":-5.0}"#;
        let parsed = InferenceMetrics::from_json_value(&json::parse(raw_json).unwrap()).unwrap();
        assert!(!parsed.hardware_verified);
        assert_eq!(parsed.ttft_ms, 0.0);
        assert_eq!(parsed.prefill_ms, 0.0);
        assert_eq!(parsed.decode_ms, 0.0);
        assert_eq!(parsed.total_ms, 0.0);
        assert_eq!(parsed.prefill_tok_s, 0.0);
        assert_eq!(parsed.decode_tok_s, 0.0);

        let log = BenchLog {
            jsonl_path: PathBuf::new(),
            summary_path: PathBuf::new(),
            entries: vec![bad, parsed],
        };
        let s = log.summary();
        assert!(s.avg_ttft_ms.is_finite() && s.avg_ttft_ms == 0.0);
        assert!(s.avg_prefill_tok_s.is_finite() && s.avg_prefill_tok_s == 0.0);
        assert!(s.avg_decode_tok_s.is_finite() && s.avg_decode_tok_s == 0.0);
        assert!(s.best_decode_tok_s.is_finite() && s.best_decode_tok_s == 0.0);
    }
}
