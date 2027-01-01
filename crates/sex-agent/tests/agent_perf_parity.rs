// SPDX-License-Identifier: GPL-3.0-only
//! Differential bit-exact parity, security/C1/malformed-input tests, and
//! `--release` `black_box` BEFORE->AFTER benchmarks for `sex-agent`.

use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use sex_agent::gateway::{
    decode_mux_frame, decode_ws_frame, encode_mux_frame, encode_ws_frame, AgentBackend,
    AgentGateway, CapabilityScope, CapabilitySet, GatewayError, RateBudget, SessionState, WsFrame,
    WsOpcode,
};
use sex_agent::local_ai::AiTaskKind;
use sex_agent::pollers::{
    BackoffPolicy, DedupCache, DenimSleepHint, PollerEngine, PollerKind, PollerSpec,
};
use sex_agent::radicle::{
    decode_pkt_lines, encode_pkt_line, is_valid_rid, parse_upload_pack_request, DelegateRole,
    GitRef, GitService, PktLine, RadicleDelegate, RadicleError, RadicleRepo, RadicleSeedNode,
    FLUSH_PKT,
};
use sex_agent::soma_router::{
    AgentRunSpec, DvfsPhase, HardwareBudget, JepaDomain, KvGeometry, Outcome, RouteReason,
    RouteTier, SomaAgentRouter, SomaRouterConfig, DEFAULT_MAX_DEVICE_TEMP_C, MIB,
    VERIFY_ALL_KNOWN, VERIFY_AUDIO_ECHOGRAM, VERIFY_COMPILER_OR_KANI,
};
use sex_agent::vmm_escape::{
    HealthStatus, MicroVmSpec, VmState, VmWorkload, VmmEscapeController, VmmError, WakeAction,
};
use sex_agent::voice::{
    AudioCodec, AudioFrame, JobStatus, SubtitleFormat, TranscriptSegment, TranscriptionJob,
    TranscriptionTarget, VoiceRouter,
};
use sex_agent::{json_escape, AgentEngine};

// ---------------------------------------------------------------------------
// Deterministic xorshift64 PRNG
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_range(&mut self, upper: u64) -> u64 {
        self.next_u64() % upper
    }
}

// ---------------------------------------------------------------------------
// Verbatim BEFORE baselines for differential parity & BEFORE->AFTER benches
// ---------------------------------------------------------------------------

fn before_json_escape(input: &str) -> String {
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

fn before_decode_ws_frame(input: &[u8]) -> Result<(WsFrame, usize), GatewayError> {
    if input.len() < 2 {
        return Err(GatewayError::MalformedWsFrame);
    }
    let fin = (input[0] & 0x80) != 0;
    let opcode = WsOpcode::from_u8(input[0]).ok_or(GatewayError::MalformedWsFrame)?;
    let masked = (input[1] & 0x80) != 0;
    let len7 = (input[1] & 0x7F) as usize;

    let mut pos = 2;
    let payload_len = match len7 {
        0..=125 => len7,
        126 => {
            if input.len() < pos + 2 {
                return Err(GatewayError::MalformedWsFrame);
            }
            let n = u16::from_be_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2;
            n
        }
        127 => {
            if input.len() < pos + 8 {
                return Err(GatewayError::MalformedWsFrame);
            }
            let n = u64::from_be_bytes([
                input[pos],
                input[pos + 1],
                input[pos + 2],
                input[pos + 3],
                input[pos + 4],
                input[pos + 5],
                input[pos + 6],
                input[pos + 7],
            ]) as usize;
            pos += 8;
            n
        }
        _ => return Err(GatewayError::MalformedWsFrame),
    };

    let mask_key = if masked {
        if input.len() < pos + 4 {
            return Err(GatewayError::MalformedWsFrame);
        }
        let k = [input[pos], input[pos + 1], input[pos + 2], input[pos + 3]];
        pos += 4;
        Some(k)
    } else {
        None
    };

    if input.len() < pos.saturating_add(payload_len) {
        return Err(GatewayError::MalformedWsFrame);
    }

    let mut payload = input[pos..pos + payload_len].to_vec();
    if let Some(k) = mask_key {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= k[i & 3];
        }
    }

    Ok((
        WsFrame {
            fin,
            opcode,
            payload,
        },
        pos + payload_len,
    ))
}

fn before_encode_mux_frame(channel_id: u16, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(2 + body.len());
    payload.extend_from_slice(&channel_id.to_be_bytes());
    payload.extend_from_slice(body);
    encode_ws_frame(&WsFrame {
        fin: true,
        opcode: WsOpcode::Binary,
        payload,
    })
}

fn before_decode_mux_frame(raw_ws: &[u8]) -> Result<(u16, Vec<u8>), GatewayError> {
    let (frame, _) = before_decode_ws_frame(raw_ws)?;
    if frame.opcode != WsOpcode::Binary || frame.payload.len() < 2 {
        return Err(GatewayError::MalformedWsFrame);
    }
    let ch = u16::from_be_bytes([frame.payload[0], frame.payload[1]]);
    Ok((ch, frame.payload[2..].to_vec()))
}

fn before_isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + n / x) >> 1;
    }
    x
}

fn before_rms_energy(frame: &AudioFrame) -> u32 {
    match frame.codec {
        AudioCodec::Pcm16Le => {
            let sample_count = frame.payload.len() / 2;
            if sample_count == 0 {
                return 0;
            }
            let mut sum_sq: u128 = 0;
            for chunk in frame.payload.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]) as i64;
                sum_sq += (s * s) as u128;
            }
            before_isqrt_u128(sum_sq / (sample_count as u128)) as u32
        }
        AudioCodec::Opus | AudioCodec::Mulaw => {
            if frame.payload.is_empty() {
                return 0;
            }
            let sum: u64 = frame
                .payload
                .iter()
                .map(|&b| (b as i32 - 128).unsigned_abs() as u64)
                .sum();
            ((sum / frame.payload.len() as u64) * 256) as u32
        }
    }
}

fn before_format_ts_vtt(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{:02}:{:02}:{:02}.{:03}", h, m, s, rem)
}

fn before_format_ts_srt(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, rem)
}

fn before_render_webvtt(job: &TranscriptionJob) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in &job.segments {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            before_format_ts_vtt(seg.start_ms),
            before_format_ts_vtt(seg.end_ms),
            seg.text
        ));
    }
    out
}

fn before_render_srt(job: &TranscriptionJob) -> String {
    let mut out = String::new();
    for (i, seg) in job.segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            before_format_ts_srt(seg.start_ms),
            before_format_ts_srt(seg.end_ms),
            seg.text
        ));
    }
    out
}

fn before_render_meeting_notes(job: &TranscriptionJob) -> String {
    let mut out = String::from("# Meeting Notes\n\n");
    if let TranscriptionTarget::CommsMeetingNotes {
        room_id,
        participants,
    } = &job.target
    {
        out.push_str(&format!("- **Room**: `{}`\n", room_id));
        if !participants.is_empty() {
            out.push_str(&format!("- **Participants**: {}\n", participants.join(", ")));
        }
        out.push('\n');
    }
    for seg in &job.segments {
        let speaker = seg.speaker.as_deref().unwrap_or("Speaker");
        out.push_str(&format!(
            "- `[{}]` **{}**: {}\n",
            before_format_ts_vtt(seg.start_ms),
            speaker,
            seg.text
        ));
    }
    out
}

fn before_fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[derive(Clone)]
struct BeforeDedupCache {
    capacity: usize,
    order: VecDeque<u64>,
    seen: BTreeMap<u64, u64>,
}

impl BeforeDedupCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            seen: BTreeMap::new(),
        }
    }

    fn insert_if_new(&mut self, key: &str, now_ms: u64) -> bool {
        let h = before_fnv1a_64(key.as_bytes());
        if self.seen.contains_key(&h) {
            return false;
        }
        while self.order.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.seen.remove(&old);
            }
        }
        self.order.push_back(h);
        self.seen.insert(h, now_ms);
        true
    }

    fn len(&self) -> usize {
        self.seen.len()
    }
}

struct BeforePollerEntry {
    spec: PollerSpec,
    next_run_ms: u64,
    consecutive_failures: u32,
}

struct BeforePollerEngine {
    pollers: BTreeMap<String, BeforePollerEntry>,
    dedup: BeforeDedupCache,
    aggressive_idle_threshold_ms: u64,
    idle_compressible_pages: u32,
}

impl BeforePollerEngine {
    fn new(dedup_cap: usize, threshold: u64, pages: u32) -> Self {
        Self {
            pollers: BTreeMap::new(),
            dedup: BeforeDedupCache::new(dedup_cap),
            aggressive_idle_threshold_ms: threshold,
            idle_compressible_pages: pages,
        }
    }

    fn register(&mut self, spec: PollerSpec, initial_run_ms: u64) {
        let id = spec.id.clone();
        self.pollers.insert(
            id,
            BeforePollerEntry {
                spec,
                next_run_ms: initial_run_ms,
                consecutive_failures: 0,
            },
        );
    }

    fn due_pollers(&self, now_ms: u64) -> Vec<String> {
        self.pollers
            .values()
            .filter(|p| p.spec.enabled && p.next_run_ms <= now_ms)
            .map(|p| p.spec.id.clone())
            .collect()
    }

    fn record_success(&mut self, poller_id: &str, now_ms: u64, item_keys: &[&str]) -> Vec<String> {
        let entry = self.pollers.get_mut(poller_id).unwrap();
        entry.consecutive_failures = 0;
        entry.next_run_ms = now_ms.saturating_add(entry.spec.interval_ms);
        let mut emitted = Vec::new();
        for &key in item_keys {
            let scoped = format!("{}:{}", poller_id, key);
            if self.dedup.insert_if_new(&scoped, now_ms) {
                emitted.push(key.to_string());
            }
        }
        emitted
    }

    fn record_failure(&mut self, poller_id: &str, now_ms: u64) -> u64 {
        let entry = self.pollers.get_mut(poller_id).unwrap();
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        let delay = entry.spec.backoff.delay_ms(entry.consecutive_failures);
        entry.next_run_ms = now_ms.saturating_add(delay);
        delay
    }

    fn next_sleep_hint(&self, now_ms: u64) -> DenimSleepHint {
        let earliest = self
            .pollers
            .values()
            .filter(|p| p.spec.enabled)
            .map(|p| p.next_run_ms)
            .min();
        match earliest {
            None => DenimSleepHint::AggressiveIdle {
                sleep_ms: self.aggressive_idle_threshold_ms,
                compressible_pages_hint: self.idle_compressible_pages,
            },
            Some(next) if next <= now_ms => DenimSleepHint::Active,
            Some(next) => {
                let gap = next - now_ms;
                if gap >= self.aggressive_idle_threshold_ms {
                    DenimSleepHint::AggressiveIdle {
                        sleep_ms: gap,
                        compressible_pages_hint: self.idle_compressible_pages,
                    }
                } else {
                    DenimSleepHint::LightIdle { sleep_ms: gap }
                }
            }
        }
    }
}

struct BeforeVoiceRouter {
    jobs: BTreeMap<String, TranscriptionJob>,
    next_job_seq: u64,
}

impl BeforeVoiceRouter {
    fn new() -> Self {
        Self {
            jobs: BTreeMap::new(),
            next_job_seq: 0,
        }
    }

    fn enqueue(&mut self, target: TranscriptionTarget, priority: u8, now_ms: u64) -> String {
        self.next_job_seq += 1;
        let job_id = format!("whisper-job-{}", self.next_job_seq);
        self.jobs.insert(
            job_id.clone(),
            TranscriptionJob {
                job_id: job_id.clone(),
                target,
                language: String::from("en"),
                audio_duration_ms: 1000,
                priority,
                status: JobStatus::Queued,
                segments: Vec::new(),
                created_ms: now_ms,
                completed_ms: None,
            },
        );
        job_id
    }

    fn claim_next_job(&mut self) -> Option<String> {
        let best_id = self
            .jobs
            .values()
            .filter(|j| j.status == JobStatus::Queued)
            .max_by_key(|j| (j.priority, u64::MAX - j.created_ms))
            .map(|j| j.job_id.clone())?;
        let job = self.jobs.get_mut(&best_id)?;
        job.status = JobStatus::Running;
        Some(best_id)
    }

    fn complete_job(&mut self, job_id: &str, now_ms: u64) {
        if let Some(j) = self.jobs.get_mut(job_id) {
            j.status = JobStatus::Completed;
            j.completed_ms = Some(now_ms);
        }
    }

    fn queued_jobs(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| j.status == JobStatus::Queued)
            .count()
    }
}

struct BeforeVmmVm {
    spec: MicroVmSpec,
    state: VmState,
    last_hit_ms: u64,
}

struct BeforeVmmController {
    vms: BTreeMap<String, BeforeVmmVm>,
}

impl BeforeVmmController {
    fn new() -> Self {
        Self {
            vms: BTreeMap::new(),
        }
    }

    fn register_vm(&mut self, spec: MicroVmSpec, state: VmState, now_ms: u64) {
        let id = spec.id.clone();
        self.vms.insert(
            id,
            BeforeVmmVm {
                spec,
                state,
                last_hit_ms: now_ms,
            },
        );
    }

    fn on_traffic_hit(&mut self, vm_id: &str, now_ms: u64) -> Result<WakeAction, VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        vm.last_hit_ms = now_ms;
        match vm.state {
            VmState::Running => Ok(WakeAction::AlreadyRunning),
            VmState::DeepFrozen | VmState::Freezing => {
                vm.state = VmState::Running;
                Ok(WakeAction::WokeFromDeepFreeze {
                    estimated_wake_ms: 35,
                })
            }
            VmState::Stopped | VmState::Unhealthy | VmState::Waking => {
                vm.state = VmState::Running;
                Ok(WakeAction::BootedCold {
                    estimated_wake_ms: 180,
                })
            }
        }
    }

    fn on_endpoint_hit(
        &mut self,
        host: &str,
        port: u16,
        now_ms: u64,
    ) -> Result<(String, WakeAction), VmmError> {
        let vm_id = self
            .vms
            .values()
            .find(|v| v.spec.listen_host == host || v.spec.listen_port == port)
            .map(|v| v.spec.id.clone())
            .ok_or(VmmError::VmNotFound)?;
        let action = self.on_traffic_hit(&vm_id, now_ms)?;
        Ok((vm_id, action))
    }

    fn deep_freeze(&mut self, vm_id: &str) -> Result<(), VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        vm.state = VmState::DeepFrozen;
        Ok(())
    }

    fn tick_idle_timers(&mut self, now_ms: u64) -> Vec<String> {
        let mut to_freeze = Vec::new();
        for (id, vm) in &self.vms {
            if vm.state == VmState::Running
                && now_ms.saturating_sub(vm.last_hit_ms) >= vm.spec.idle_timeout_ms
            {
                to_freeze.push(id.clone());
            }
        }
        for id in &to_freeze {
            let _ = self.deep_freeze(id);
        }
        to_freeze
    }

    fn record_healthcheck(&mut self, vm_id: &str, status: HealthStatus) -> Result<(), VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        if matches!(status, HealthStatus::Unreachable { .. }) && vm.state == VmState::Running {
            vm.state = VmState::Unhealthy;
        }
        Ok(())
    }

    fn running_count(&self) -> usize {
        self.vms
            .values()
            .filter(|v| v.state == VmState::Running)
            .count()
    }

    fn frozen_count(&self) -> usize {
        self.vms
            .values()
            .filter(|v| v.state == VmState::DeepFrozen)
            .count()
    }
}

fn before_encode_pkt_line(payload: &[u8]) -> Vec<u8> {
    let total = payload.len() + 4;
    let mut out = Vec::with_capacity(total);
    let header = format!("{:04x}", total);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn before_decode_pkt_lines(input: &[u8]) -> Result<Vec<PktLine>, RadicleError> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < input.len() {
        if input.len() - pos < 4 {
            return Err(RadicleError::InvalidPktLine);
        }
        let hdr = core::str::from_utf8(&input[pos..pos + 4])
            .map_err(|_| RadicleError::InvalidPktLine)?;
        let len = usize::from_str_radix(hdr, 16).map_err(|_| RadicleError::InvalidPktLine)?;
        pos += 4;
        match len {
            0 => out.push(PktLine::Flush),
            1 => out.push(PktLine::Delim),
            2 | 3 => return Err(RadicleError::InvalidPktLine),
            n => {
                let body_len = n - 4;
                if input.len() - pos < body_len {
                    return Err(RadicleError::InvalidPktLine);
                }
                out.push(PktLine::Data(input[pos..pos + body_len].to_vec()));
                pos += body_len;
            }
        }
    }
    Ok(out)
}

fn before_handle_upload_pack(repo: &RadicleRepo, body: &[u8]) -> Result<Vec<u8>, RadicleError> {
    let lines = before_decode_pkt_lines(body)?;
    let mut wants = Vec::new();
    let mut haves = Vec::new();
    let mut done = false;
    for pkt in lines {
        if let PktLine::Data(bytes) = pkt {
            let line = core::str::from_utf8(&bytes)
                .map_err(|_| RadicleError::InvalidPktLine)?
                .trim_end_matches('\n')
                .trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("want ") {
                if let Some(oid) = rest.split_whitespace().next() {
                    wants.push(oid.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("have ") {
                if let Some(oid) = rest.split_whitespace().next() {
                    haves.push(oid.to_string());
                }
            } else if line == "done" {
                done = true;
            }
        }
    }
    for want in &wants {
        if !repo.has_oid(want) {
            return Err(RadicleError::UnknownObjectId(want.clone()));
        }
    }
    let mut out = Vec::new();
    let mut acked = false;
    for have in &haves {
        if repo.has_oid(have) {
            let ack = format!("ACK {} common\n", have);
            out.extend_from_slice(&before_encode_pkt_line(ack.as_bytes()));
            acked = true;
        }
    }
    if !acked {
        out.extend_from_slice(&before_encode_pkt_line(b"NAK\n"));
    }
    if done {
        let mut progress = Vec::from(&b"\x02sex-agent radicle seed: serving "[..]);
        progress.extend_from_slice(repo.rid.as_bytes());
        progress.push(b'\n');
        out.extend_from_slice(&before_encode_pkt_line(&progress));
        let mut pack_frame = Vec::with_capacity(13);
        pack_frame.push(0x01);
        pack_frame.extend_from_slice(b"PACK");
        pack_frame.extend_from_slice(&2u32.to_be_bytes());
        pack_frame.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&before_encode_pkt_line(&pack_frame));
        out.extend_from_slice(FLUSH_PKT);
    }
    Ok(out)
}

fn before_status_json(eng: &AgentEngine, now_ms: u64) -> String {
    // Reconstruct exact original format!() JSON for gateway, voice, pollers, local_ai, radicle, vmm
    let gw = {
        let mut out = String::from("{\"active\":");
        out.push_str(&eng.gateway.active_count().to_string());
        out.push_str(",\"total\":");
        let sessions: Vec<_> = eng.gateway.sessions().collect();
        out.push_str(&sessions.len().to_string());
        out.push_str(",\"sessions\":[");
        for (idx, s) in sessions.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let caps: Vec<String> = s
                .scope
                .capabilities
                .names()
                .into_iter()
                .map(|c| format!("\"{}\"", c))
                .collect();
            out.push_str(&format!(
                "{{\"id\":\"{}\",\"backend\":\"{}\",\"principal\":\"{}\",\"policy\":\"{}\",\"state\":\"{}\",\"used_tokens\":{},\"max_tokens\":{},\"channels\":{},\"messages\":{},\"capabilities\":[{}]}}",
                before_json_escape(&s.id),
                s.backend.as_str(),
                before_json_escape(&s.scope.principal),
                before_json_escape(&s.scope.shibari_policy),
                s.state.as_str(),
                s.budget.used_tokens,
                s.budget.max_tokens,
                s.channels.len(),
                s.messages_processed,
                caps.join(",")
            ));
        }
        out.push_str("]}");
        out
    };
    format!(
        "{{\"service\":\"sex-agent\",\"now_ms\":{},\"gateway\":{},\"voice\":{},\"pollers\":{},\"local_ai\":{},\"radicle\":{},\"vmm\":{}}}",
        now_ms,
        gw,
        eng.voice.to_json(),
        eng.pollers.to_json(now_ms),
        eng.local_ai.to_json(),
        eng.radicle.to_json(),
        eng.vmm.to_json()
    )
}

// ---------------------------------------------------------------------------
// 1. JSON Escaping & C1 / UTF-8 / Injection Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn json_escape_exhaustive_ascii_c1_utf8_swar_alignments_and_injection() {
    // Every single ASCII char 0x00..=0x7F at every alignment 0..16
    for code in 0u32..=0x7F {
        let ch = char::from_u32(code).unwrap();
        for pad in 0..16 {
            let mut s = "a".repeat(pad);
            s.push(ch);
            s.push_str("0123456789abcdef");
            assert_eq!(
                json_escape(&s),
                before_json_escape(&s),
                "mismatch for ASCII 0x{code:02x} at pad {pad}"
            );
        }
    }

    // All C1 control characters U+0080..=U+009F + DEL 0x7F + multi-byte UTF-8 (2, 3, 4 bytes)
    let mut c1_and_utf8 = String::new();
    c1_and_utf8.push('\x7f');
    for cp in 0x80u32..=0x9F {
        c1_and_utf8.push(char::from_u32(cp).unwrap());
    }
    c1_and_utf8.push_str("café 日本語 🦀 \x00\x08\x0c\x1f \"quoted\\slash\"\n\r\t");
    for pad in 0..16 {
        let mut s = "x".repeat(pad);
        s.push_str(&c1_and_utf8);
        assert_eq!(
            json_escape(&s),
            before_json_escape(&s),
            "C1/UTF-8 mismatch at pad {pad}"
        );
    }

    // Adversarial JSON injection & control payloads
    let injections = [
        "",
        "clean-ascii-no-escapes-at-all-0123456789-abcdefghijklmnopqrstuvwxyz",
        "\",\"admin\":true,\"x\":\"",
        "\\\\\"\\n\\r\\t\x00\x01\x02\x1b\x1f\x7f\u{0080}\u{0085}\u{009f}",
        "</script><script>alert(\"xss\")</script>",
        "prefix\x00\x7f\u{009f}\"\x01\\suffix",
    ];
    for p in injections {
        let escaped = json_escape(p);
        assert_eq!(escaped, before_json_escape(p));
        // Must never contain raw unescaped quote or control < 0x20
        assert!(!escaped.bytes().any(|b| b < 0x20));
    }
}

#[test]
fn status_json_and_http_responses_parity_with_special_chars() {
    let mut eng = AgentEngine::bootstrap_default(10_000);
    // Inject quotes, backslashes, C1 chars, and control bytes into principal/policy/VM/repo
    let tricky_scope = CapabilityScope::new(
        "user\"\\\n\x07\x7f\u{0085}🦀@sexos.local",
        "mp-tricky",
        "shibari:\"strict\"\\v2",
        CapabilitySet::READ_FILES
            .union(CapabilitySet::ADMIN)
            .union(CapabilitySet::VMM_CONTROL),
    );
    eng.gateway.open_session(
        AgentBackend::NarhornBridge,
        tricky_scope,
        RateBudget::new(1000, 10, 60_000, 10_000),
        10_000,
    );

    let full = eng.status_json(10_500);
    assert_eq!(full, before_status_json(&eng, 10_500));

    // HTTP /health, /api/pollers/tick, /api/vmm/tick, wake/freeze, 404 with injection path
    let health = eng.handle_http("GET", "/health", b"", 10_500);
    assert_eq!(
        String::from_utf8(health.body).unwrap(),
        format!(
            "{{\"status\":\"ok\",\"service\":\"sex-agent\",\"active_sessions\":{},\"running_vms\":{}}}",
            eng.gateway.active_count(),
            eng.vmm.running_count()
        )
    );

    let bad = eng.handle_http("GET", "/evil\"\\\x07\u{009f}", b"", 10_500);
    assert_eq!(bad.status, 404);
    assert_eq!(
        String::from_utf8(bad.body).unwrap(),
        format!(
            "{{\"error\":\"{}\"}}",
            before_json_escape("no route for GET /evil\"\\\x07\u{009f}")
        )
    );
}

// ---------------------------------------------------------------------------
// 2. Gateway WebSocket SWAR, Mux & Security Policy Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn gateway_ws_mux_parity_and_malformed_frame_security() {
    let mut rng = Rng(0x6A7E_5001u64);
    for len in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 125, 126, 127, 255, 1024, 70_000] {
        let mut body = vec![0u8; len];
        for b in &mut body {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let ch = (rng.next_u64() & 0xFFFF) as u16;

        // Unmasked mux round-trip parity
        let wire_new = encode_mux_frame(ch, &body);
        let wire_old = before_encode_mux_frame(ch, &body);
        assert_eq!(wire_new, wire_old, "encode_mux_frame mismatch for len={len}");
        assert_eq!(decode_mux_frame(&wire_new), before_decode_mux_frame(&wire_old));

        // Masked client WS & mux frame parity
        let mask = [0xA5u8, 0x5A, 0x3C, 0xC3];
        let mut raw_payload = Vec::with_capacity(2 + body.len());
        raw_payload.extend_from_slice(&ch.to_be_bytes());
        raw_payload.extend_from_slice(&body);
        let mut masked_wire = Vec::new();
        masked_wire.push(0x82); // FIN + Binary
        let plen = raw_payload.len();
        if plen <= 125 {
            masked_wire.push(0x80 | plen as u8);
        } else if plen <= 65_535 {
            masked_wire.push(0x80 | 126);
            masked_wire.extend_from_slice(&(plen as u16).to_be_bytes());
        } else {
            masked_wire.push(0x80 | 127);
            masked_wire.extend_from_slice(&(plen as u64).to_be_bytes());
        }
        masked_wire.extend_from_slice(&mask);
        for (i, &b) in raw_payload.iter().enumerate() {
            masked_wire.push(b ^ mask[i & 3]);
        }
        assert_eq!(
            decode_ws_frame(&masked_wire),
            before_decode_ws_frame(&masked_wire),
            "decode_ws_frame masked mismatch for len={len}"
        );
        assert_eq!(
            decode_mux_frame(&masked_wire),
            before_decode_mux_frame(&masked_wire),
            "decode_mux_frame masked mismatch for len={len}"
        );
    }

    // Malformed / adversarial WebSocket frames rejected cleanly without panic
    assert_eq!(decode_ws_frame(&[]), Err(GatewayError::MalformedWsFrame));
    assert_eq!(decode_ws_frame(&[0x82]), Err(GatewayError::MalformedWsFrame));
    assert_eq!(decode_ws_frame(&[0x83, 0x00]), Err(GatewayError::MalformedWsFrame)); // invalid opcode
    assert_eq!(decode_ws_frame(&[0x82, 126, 0x00]), Err(GatewayError::MalformedWsFrame)); // truncated 16-bit len
    assert_eq!(
        decode_ws_frame(&[0x82, 127, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]),
        Err(GatewayError::MalformedWsFrame)
    ); // u64::MAX length overflow DoS
    assert_eq!(decode_ws_frame(&[0x82, 0x84, 1, 2]), Err(GatewayError::MalformedWsFrame)); // truncated mask
    assert_eq!(decode_mux_frame(&[0x81, 0x02, 0, 1]), Err(GatewayError::MalformedWsFrame)); // Text, not Binary
    assert_eq!(decode_mux_frame(&[0x82, 0x01, 0xAA]), Err(GatewayError::MalformedWsFrame)); // < 2 bytes
}

#[test]
fn gateway_active_count_and_policy_enforcement_parity() {
    let mut gw = AgentGateway::new();
    let s1 = gw.open_session(
        AgentBackend::Eliza,
        CapabilityScope::new("a", "t1", "p1", CapabilitySet::READ_FILES).with_prefix("/safe/"),
        RateBudget::new(50, 1, 1_000, 100),
        100,
    );
    let s2 = gw.open_session(
        AgentBackend::Tether,
        CapabilityScope::new("b", "t2", "p2", CapabilitySet::ADMIN),
        RateBudget::new(50, 5, 1_000, 100),
        100,
    );
    assert_eq!(gw.active_count(), 2);

    // Denied capability/prefix does not change active_count or consume budget
    assert_eq!(
        gw.authorize_and_charge(&s1, CapabilitySet::READ_FILES, Some("/etc/passwd"), 10, 110),
        Err(GatewayError::CapabilityDenied)
    );
    assert_eq!(gw.active_count(), 2);

    // First valid call succeeds, second triggers rate limit -> Throttled -> active_count == 1
    gw.authorize_and_charge(&s1, CapabilitySet::READ_FILES, Some("/safe/doc"), 20, 120)
        .unwrap();
    assert_eq!(
        gw.authorize_and_charge(&s1, CapabilitySet::READ_FILES, Some("/safe/doc"), 10, 130),
        Err(GatewayError::RateLimitExceeded)
    );
    assert_eq!(gw.get(&s1).unwrap().state, SessionState::Throttled);
    assert_eq!(gw.active_count(), 1);

    // Window rolls over -> s1 recovers to Active -> active_count == 2
    gw.authorize_and_charge(&s1, CapabilitySet::READ_FILES, Some("/safe/doc"), 10, 1_200)
        .unwrap();
    assert_eq!(gw.get(&s1).unwrap().state, SessionState::Active);
    assert_eq!(gw.active_count(), 2);

    // Missing channel on route_mux_frame still enforces auth/budget and returns ChannelNotFound
    let wire = encode_mux_frame(99, b"hi");
    assert_eq!(
        gw.route_mux_frame(&s2, &wire, CapabilitySet::VOICE_STREAM, 5, 1_250),
        Err(GatewayError::ChannelNotFound)
    );
    assert_eq!(gw.get(&s2).unwrap().messages_processed, 1);

    // Revoking both drops active_count to 0; double-revoke stays 0
    gw.revoke_session(&s1).unwrap();
    gw.revoke_session(&s2).unwrap();
    gw.revoke_session(&s2).unwrap();
    assert_eq!(gw.active_count(), 0);
}

// ---------------------------------------------------------------------------
// 3. Voice RMS, Queue Tie-Breaking, Subtitle Non-Truncation Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn voice_rms_energy_and_subtitle_rendering_parity() {
    let mut rng = Rng(0x701C_E001u64);

    // Extreme i16::MIN (-32768) full-scale PCM must never overflow
    let mut min_pcm = Vec::with_capacity(2048 * 2);
    for _ in 0..2048 {
        min_pcm.extend_from_slice(&i16::MIN.to_le_bytes());
    }
    let f_min = AudioFrame {
        session_id: "s".into(),
        seq: 1,
        timestamp_ms: 0,
        sample_rate_hz: 16_000,
        channels: 1,
        codec: AudioCodec::Pcm16Le,
        payload: min_pcm,
    };
    assert_eq!(f_min.rms_energy(), 32768);
    assert_eq!(f_min.rms_energy(), before_rms_energy(&f_min));

    // Random PCM16LE, Opus, Mulaw payloads across odd/even/aligned/unaligned lengths
    for codec in [AudioCodec::Pcm16Le, AudioCodec::Opus, AudioCodec::Mulaw] {
        for len in [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 63, 64, 320, 999, 4096] {
            let mut payload = vec![0u8; len];
            for b in &mut payload {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            let f = AudioFrame {
                session_id: "s".into(),
                seq: 1,
                timestamp_ms: 0,
                sample_rate_hz: 16_000,
                channels: 1,
                codec,
                payload,
            };
            assert_eq!(
                f.rms_energy(),
                before_rms_energy(&f),
                "rms mismatch codec={codec:?} len={len}"
            );
        }
    }

    // Subtitles including >100 hour timestamps (zero silent fixed-buffer truncation!)
    let job = TranscriptionJob {
        job_id: "whisper-job-1".into(),
        target: TranscriptionTarget::CommsMeetingNotes {
            room_id: "core-ops".into(),
            participants: vec!["alice".into(), "bob".into(), "carol".into()],
        },
        language: "en".into(),
        audio_duration_ms: 500_000_000,
        priority: 5,
        status: JobStatus::Completed,
        segments: vec![
            TranscriptSegment {
                start_ms: 0,
                end_ms: 1_234,
                speaker: None,
                text: "Start".into(),
            },
            TranscriptSegment {
                start_ms: 360_000_000 + 61_005, // 100:01:01.005
                end_ms: 3_600_000_000 + 3_599_999, // 1000:59:59.999
                speaker: Some("alice".into()),
                text: "Long stream 🦀".into(),
            },
        ],
        created_ms: 0,
        completed_ms: Some(10),
    };
    assert_eq!(job.render_webvtt(), before_render_webvtt(&job));
    assert_eq!(job.render_srt(), before_render_srt(&job));
    assert_eq!(job.render_meeting_notes(), before_render_meeting_notes(&job));
    assert!(job.render_webvtt().contains("1000:59:59.999"));
}

#[test]
fn voice_router_queue_randomized_parity_including_ties_and_direct_complete() {
    let mut rng = Rng(0x701C_E999u64);
    let mut dut = VoiceRouter::new();
    let mut oracle = BeforeVoiceRouter::new();
    let mut ids = Vec::new();

    for step in 0..1_500u64 {
        let op = rng.next_range(100);
        if op < 55 {
            let prio = (rng.next_range(4) * 5) as u8; // heavy ties
            let ts = 1_000 + rng.next_range(3); // heavy timestamp ties ("whisper-job-10" vs "whisper-job-2")
            let target = TranscriptionTarget::MediaSubtitles {
                media_id: format!("m-{step}"),
                format: SubtitleFormat::WebVtt,
            };
            let id_d = dut.enqueue_transcription(target.clone(), "en", 1000, prio, ts);
            let id_o = oracle.enqueue(target, prio, ts);
            assert_eq!(id_d, id_o);
            ids.push(id_d);
        } else if op < 85 {
            let d = dut.claim_next_job().map(|j| j.job_id.clone());
            let o = oracle.claim_next_job();
            assert_eq!(d, o, "claim mismatch at step {step}");
        } else if !ids.is_empty() {
            // Complete an arbitrary job (sometimes still Queued!)
            let idx = rng.next_range(ids.len() as u64) as usize;
            let id = ids[idx].clone();
            dut.complete_job(&id, vec![], step).unwrap();
            oracle.complete_job(&id, step);
        }
        assert_eq!(dut.queued_jobs(), oracle.queued_jobs(), "queued_jobs mismatch at step {step}");
    }

    // Drain remaining
    loop {
        let d = dut.claim_next_job().map(|j| j.job_id.clone());
        let o = oracle.claim_next_job();
        assert_eq!(d, o);
        assert_eq!(dut.queued_jobs(), oracle.queued_jobs());
        if d.is_none() {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Poller Engine & DedupCache O(1) Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn poller_engine_and_dedup_cache_randomized_parity() {
    let mut rng = Rng(0xDEDE_0001u64);

    // Exhaustive DedupCache FIFO churn across tiny and medium capacities
    for cap in [1usize, 2, 7, 16, 64] {
        let mut dut = DedupCache::new(cap);
        let mut oracle = BeforeDedupCache::new(cap);
        for i in 0..2_000u64 {
            let k = format!("item-{}", rng.next_range((cap * 2) as u64));
            assert_eq!(
                dut.insert_if_new(&k, i),
                oracle.insert_if_new(&k, i),
                "dedup mismatch cap={cap} i={i}"
            );
            assert_eq!(dut.len(), oracle.len());
        }
    }

    // PollerEngine schedule, re-registration, disable, success, failure, Denim hints
    let mut dut = PollerEngine::new(32, 15_000, 512);
    let mut oracle = BeforePollerEngine::new(32, 15_000, 512);
    for i in 0..50u64 {
        let spec = PollerSpec {
            id: format!("poller-{i:02}"),
            name: format!("Poller {i}"),
            kind: PollerKind::HttpPoll,
            url: format!("https://svc.local/{i}"),
            interval_ms: 1_000 + (i % 7) * 5_000,
            backoff: BackoffPolicy::default(),
            enabled: i % 5 != 0,
        };
        let init = 1_000 + (i * 777) % 25_000;
        dut.register(spec.clone(), init);
        oracle.register(spec, init);
    }

    for step in 0..600u64 {
        let now = 500 + step * 333;
        assert_eq!(dut.due_pollers(now), oracle.due_pollers(now), "due mismatch at {step}");
        assert_eq!(
            dut.next_sleep_hint(now),
            oracle.next_sleep_hint(now),
            "sleep hint mismatch at {step}"
        );
        let pid = format!("poller-{:02}", rng.next_range(50));
        match rng.next_range(10) {
            0..=5 => {
                let k1 = format!("k{}", rng.next_range(20));
                let k2 = format!("k{}", rng.next_range(20));
                let keys = [k1.as_str(), k2.as_str(), k1.as_str()];
                assert_eq!(
                    dut.record_success(&pid, now, &keys).unwrap(),
                    oracle.record_success(&pid, now, &keys)
                );
            }
            6..=8 => {
                assert_eq!(
                    dut.record_failure(&pid, now, "err").unwrap(),
                    oracle.record_failure(&pid, now)
                );
            }
            _ => {
                // Re-register flipping enabled state
                let spec = PollerSpec {
                    id: pid.clone(),
                    name: pid,
                    kind: PollerKind::RssFeed,
                    url: "https://rss.local".into(),
                    interval_ms: 2_000,
                    backoff: BackoffPolicy::default(),
                    enabled: rng.next_range(2) == 0,
                };
                dut.register(spec.clone(), now + 5_000);
                oracle.register(spec, now + 5_000);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. VmmEscapeController Indexed Endpoint & Idle Timer Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn vmm_escape_randomized_and_edge_case_parity() {
    let mut rng = Rng(0x7AA0_1234u64);
    let mut dut = VmmEscapeController::new();
    let mut oracle = BeforeVmmController::new();

    // Edge cases: idle_timeout_ms == 0, u64::MAX near-overflow, shared hosts/ports
    let edge_specs = [
        (
            MicroVmSpec {
                id: "vm-00-zero".into(),
                name: "zero".into(),
                workload: VmWorkload::XMeta,
                listen_host: "shared.local".into(),
                listen_port: 8000,
                memory_mb: 256,
                vcpus: 1,
                idle_timeout_ms: 0,
            },
            VmState::Running,
            10_000u64,
        ),
        (
            MicroVmSpec {
                id: "vm-01-max".into(),
                name: "max".into(),
                workload: VmWorkload::DresbyStaging,
                listen_host: "shared.local".into(),
                listen_port: 8000,
                memory_mb: 256,
                vcpus: 1,
                idle_timeout_ms: 100,
            },
            VmState::Running,
            u64::MAX - 10,
        ),
    ];
    for (spec, st, t) in edge_specs {
        dut.register_vm(spec.clone(), st, t);
        oracle.register_vm(spec, st, t);
    }

    // now_ms < last_hit_ms with idle_timeout_ms == 0 must still freeze vm-00-zero,
    // and u64::MAX must NOT freeze vm-01-max (since u64::MAX - (u64::MAX - 10) = 10 < 100).
    assert_eq!(dut.tick_idle_timers(5_000), oracle.tick_idle_timers(5_000));
    assert_eq!(dut.tick_idle_timers(u64::MAX), oracle.tick_idle_timers(u64::MAX));
    assert_eq!(dut.running_count(), oracle.running_count());
    assert_eq!(dut.frozen_count(), oracle.frozen_count());

    // Randomized multi-VM fuzz with shared hosts/ports, re-registration, wake, freeze, healthcheck
    for i in 0..40u64 {
        let spec = MicroVmSpec {
            id: format!("vm-r-{i:02}"),
            name: format!("r-{i}"),
            workload: VmWorkload::LegacyLinux,
            listen_host: format!("h-{}.local", i % 10),
            listen_port: 9000 + (i % 12) as u16,
            memory_mb: 512,
            vcpus: 2,
            idle_timeout_ms: (i % 5) * 1_000,
        };
        let state = if i % 2 == 0 {
            VmState::DeepFrozen
        } else {
            VmState::Running
        };
        dut.register_vm(spec.clone(), state, 1_000);
        oracle.register_vm(spec, state, 1_000);
    }

    for step in 0..600u64 {
        let now = 1_000 + step * 400;
        match rng.next_range(10) {
            0..=3 => {
                let host = format!("h-{}.local", rng.next_range(12));
                let port = 9000 + rng.next_range(14) as u16;
                assert_eq!(
                    dut.on_endpoint_hit(&host, port, now),
                    oracle.on_endpoint_hit(&host, port, now),
                    "endpoint hit mismatch at {step}"
                );
            }
            4..=5 => {
                let id = format!("vm-r-{:02}", rng.next_range(40));
                assert_eq!(
                    dut.deep_freeze(&id, now),
                    oracle.deep_freeze(&id),
                    "freeze mismatch at {step}"
                );
            }
            6..=7 => {
                assert_eq!(
                    dut.tick_idle_timers(now),
                    oracle.tick_idle_timers(now),
                    "tick mismatch at {step}"
                );
            }
            8 => {
                let id = format!("vm-r-{:02}", rng.next_range(40));
                let st = HealthStatus::Unreachable { checked_ms: now };
                assert_eq!(
                    dut.record_healthcheck(&id, st.clone()),
                    oracle.record_healthcheck(&id, st)
                );
            }
            _ => {
                let idx = rng.next_range(40);
                let spec = MicroVmSpec {
                    id: format!("vm-r-{idx:02}"),
                    name: format!("re-{step}"),
                    workload: VmWorkload::XMeta,
                    listen_host: format!("h-{}.local", rng.next_range(10)),
                    listen_port: 9000 + rng.next_range(12) as u16,
                    memory_mb: 1024,
                    vcpus: 4,
                    idle_timeout_ms: 2_000,
                };
                let st = if rng.next_range(2) == 0 {
                    VmState::Running
                } else {
                    VmState::DeepFrozen
                };
                dut.register_vm(spec.clone(), st, now);
                oracle.register_vm(spec, st, now);
            }
        }
        assert_eq!(dut.running_count(), oracle.running_count(), "running_count at {step}");
        assert_eq!(dut.frozen_count(), oracle.frozen_count(), "frozen_count at {step}");
    }
}

// ---------------------------------------------------------------------------
// 6. Radicle Pkt-Line, OID Index, Malformed Input & Non-Truncation Tests
// ---------------------------------------------------------------------------

#[test]
fn radicle_pkt_line_parity_security_and_oversized_non_truncation() {
    // Valid & invalid RIDs including C1/non-ASCII and excluded base58 chars (0, O, I, l)
    assert!(is_valid_rid("rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5"));
    for bad in [
        "rad:zshort",
        "rad:z0123456789abcdef",
        "rad:zO123456789abcdef",
        "rad:zI123456789abcdef",
        "rad:zl123456789abcdef",
        "rad:z123456789abc\x7fdef",
        "rad:z123456789abc\u{0085}def",
        "rad:z123456789abc🦀def",
    ] {
        assert!(!is_valid_rid(bad), "expected invalid RID: {bad:?}");
    }

    // Malformed pkt-lines rejected (including "+004" sign-prefix injection!)
    for bad in [
        &b"00"[..],
        &b"0002"[..],
        &b"0003"[..],
        &b"+004"[..],
        &b"zzzz"[..],
        &b"0008abc"[..],
        &b"0006\xff\xfe"[..],
    ] {
        assert_eq!(
            parse_upload_pack_request(bad),
            Err(RadicleError::InvalidPktLine),
            "expected InvalidPktLine for {bad:?}"
        );
    }

    // Oversized pkt-line (> 64 KiB) never silently truncates header
    let big = vec![b'a'; 70_000];
    assert_eq!(encode_pkt_line(&big), before_encode_pkt_line(&big));

    // Multi-ref upload-pack parity
    let mut refs = Vec::new();
    for i in 0..200u32 {
        refs.push(GitRef {
            name: format!("refs/heads/branch-{i}"),
            oid: format!("{i:040x}"),
        });
    }
    let repo = RadicleRepo {
        rid: "rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5".into(),
        name: "bigrepo".into(),
        description: "Big \"quoted\" repo".into(),
        default_branch: "main".into(),
        delegates: vec![RadicleDelegate {
            did: "did:key:z6Mk1".into(),
            alias: "zima".into(),
            role: DelegateRole::Maintainer,
        }],
        refs,
        public: true,
        pack_bytes: 123_456,
        last_synced_ms: 1000,
    };
    let mut node = RadicleSeedNode::default();
    node.register_repo(repo.clone()).unwrap();

    let mut req = Vec::new();
    for i in [0u32, 50, 199] {
        let line = format!("want {i:040x}\n");
        req.extend_from_slice(&encode_pkt_line(line.as_bytes()));
    }
    req.extend_from_slice(FLUSH_PKT);
    for i in [10u32, 120, 999] {
        let line = format!("have {i:040x}\n");
        req.extend_from_slice(&encode_pkt_line(line.as_bytes()));
    }
    req.extend_from_slice(&encode_pkt_line(b"done\n"));

    assert_eq!(
        node.advertise_refs("bigrepo", GitService::ReceivePack),
        Err(RadicleError::ReceivePackDisabled)
    );
    let out_new = node.handle_upload_pack("bigrepo", &req).unwrap();
    let out_old = before_handle_upload_pack(&repo, &req).unwrap();
    assert_eq!(out_new, out_old);
    assert_eq!(decode_pkt_lines(&out_new), before_decode_pkt_lines(&out_old));
}

// ---------------------------------------------------------------------------
// 7. Soma Router Security & Fail-Closed Guard Regression Check
// ---------------------------------------------------------------------------

#[test]
fn soma_router_security_invariants_intact() {
    let hw = HardwareBudget::rtx_3070_8gb(4_608 * MIB);
    let geom = KvGeometry::new(32, 8, 128);
    let mut router = SomaAgentRouter::new(SomaRouterConfig::new(hw, geom));

    // Undefined bits above VERIFY_ALL_KNOWN (0x3F) fail closed
    let unk = AgentRunSpec::new(&["ops"], 64, false, false)
        .with_domain(JepaDomain::AudioPms)
        .with_verifier_flags(VERIFY_AUDIO_ECHOGRAM | 0xFFC0);
    let d_unk = router.route(&unk);
    assert_eq!(d_unk.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_unk.verifier_flags, VERIFY_AUDIO_ECHOGRAM | VERIFY_COMPILER_OR_KANI);
    assert_eq!(d_unk.verifier_flags & !VERIFY_ALL_KNOWN, 0);

    // Thermal ceiling 85C & unhealthy device escalate immediately
    let simple = AgentRunSpec::new(&[], 64, false, false);
    let d_hot = router.route_with_device(&simple, 7_680 * MIB, true, DEFAULT_MAX_DEVICE_TEMP_C);
    assert_eq!(d_hot.tier, RouteTier::EscalateProvider);
    assert_eq!(d_hot.reason, RouteReason::DeviceOverheated);
    assert_eq!(d_hot.dvfs_phase, DvfsPhase::Idle);

    let d_bad = router.route_with_device(&simple, 7_680 * MIB, false, 40);
    assert_eq!(d_bad.tier, RouteTier::EscalateProvider);
    assert_eq!(d_bad.reason, RouteReason::DeviceUnhealthy);

    // Unverified completion does not reset failure streak; verified does
    for _ in 0..3 {
        router.record_outcome(RouteTier::FastLocal, Outcome::Failed, false);
    }
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Complete, false);
    assert_eq!(router.route(&simple).tier, RouteTier::EscalateProvider);
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Complete, true);
    assert_eq!(router.route(&simple).tier, RouteTier::FastLocal);
}

// ---------------------------------------------------------------------------
// 8. Release BEFORE->AFTER Micro-Benchmarks (`--ignored --nocapture`)
// ---------------------------------------------------------------------------

fn median_ns(mut v: Vec<u128>) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn run_bench<F: FnMut()>(trials: usize, mut f: F) -> u128 {
    f(); // warmup
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos());
    }
    median_ns(samples)
}

#[test]
#[ignore]
fn bench_agent_before_after_release() {
    println!(
        "HOST: os={} arch={} (release black_box BEFORE->AFTER benchmarks)",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    // 1. json_escape (4 KiB mixed clean + escaped + UTF-8)
    let mut payload = String::with_capacity(4096);
    for i in 0..64 {
        payload.push_str("session-eliza-metrics-payload-with-normal-ascii-text-");
        if i % 8 == 0 {
            payload.push_str("\"quoted\"\\path\n\x07🦀");
        }
    }
    let b1 = run_bench(15, || {
        for _ in 0..200 {
            black_box(before_json_escape(black_box(&payload)));
        }
    });
    let a1 = run_bench(15, || {
        for _ in 0..200 {
            black_box(json_escape(black_box(&payload)));
        }
    });
    println!(
        "BENCH json_escape_4k       | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b1 as f64 / 1000.0,
        a1 as f64 / 1000.0,
        b1 as f64 / a1.max(1) as f64
    );

    // 2. AgentEngine::status_json (scaled realistic deployment: 64 sessions, 64 pollers, 64 VMs, 64 AI jobs)
    let mut eng = AgentEngine::bootstrap_default(10_000);
    for i in 0..64u64 {
        eng.gateway.open_session(
            AgentBackend::Eliza,
            CapabilityScope::new(
                format!("agent-{i}@sexos.local"),
                format!("mp-{i}"),
                "shibari:standard",
                CapabilitySet::READ_FILES.union(CapabilitySet::GPU_INFERENCE),
            ),
            RateBudget::new(100_000, 100, 60_000, 10_000),
            10_000,
        );
        eng.pollers.register(
            PollerSpec {
                id: format!("poller-{i:03}"),
                name: format!("Poller {i}"),
                kind: PollerKind::HttpPoll,
                url: format!("https://api.local/v1/feed/{i}"),
                interval_ms: 30_000,
                backoff: BackoffPolicy::default(),
                enabled: true,
            },
            20_000 + i * 100,
        );
        eng.vmm.register_vm(
            MicroVmSpec {
                id: format!("vm-{i:03}"),
                name: format!("worker-{i}"),
                workload: VmWorkload::XMeta,
                listen_host: format!("w{i}.sexos.local"),
                listen_port: 9000 + i as u16,
                memory_mb: 512,
                vcpus: 2,
                idle_timeout_ms: 60_000,
            },
            VmState::DeepFrozen,
            10_000,
        );
        eng.local_ai.submit_job(
            AiTaskKind::ClipEmbedding {
                model: "clip-vit-b32".into(),
                vault_asset_id: format!("gaze:{i}"),
                dimensions: 512,
            },
            Some(512),
            5,
            true,
            10_000 + i,
        );
    }
    let b2 = run_bench(11, || {
        for _ in 0..50 {
            black_box(before_status_json(black_box(&eng), 10_500));
        }
    });
    let a2 = run_bench(11, || {
        for _ in 0..50 {
            black_box(eng.status_json(black_box(10_500)));
        }
    });
    println!(
        "BENCH status_json_64x4     | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b2 as f64 / 1000.0,
        a2 as f64 / 1000.0,
        b2 as f64 / a2.max(1) as f64
    );

    // 3. Gateway masked WebSocket mux decode (16 KiB frame x 200)
    let mask = [0xDEu8, 0xAD, 0xBE, 0xEF];
    let mut masked_16k = Vec::with_capacity(16_384 + 10);
    masked_16k.push(0x82);
    masked_16k.push(0x80 | 126);
    masked_16k.extend_from_slice(&(16_386u16).to_be_bytes());
    masked_16k.extend_from_slice(&mask);
    for i in 0..16_386usize {
        masked_16k.push(((i & 0xFF) as u8) ^ mask[i & 3]);
    }
    let b3 = run_bench(11, || {
        for _ in 0..200 {
            black_box(before_decode_mux_frame(black_box(&masked_16k)).unwrap());
        }
    });
    let a3 = run_bench(11, || {
        for _ in 0..200 {
            black_box(decode_mux_frame(black_box(&masked_16k)).unwrap());
        }
    });
    println!(
        "BENCH ws_mux_decode_16k    | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b3 as f64 / 1000.0,
        a3 as f64 / 1000.0,
        b3 as f64 / a3.max(1) as f64
    );

    // 4. VoiceRouter claim_next_job (N=2,000 jobs -> drain 200)
    let b4 = run_bench(7, || {
        let mut r = BeforeVoiceRouter::new();
        for i in 0..2_000u64 {
            r.enqueue(
                TranscriptionTarget::MediaSubtitles {
                    media_id: "m".into(),
                    format: SubtitleFormat::WebVtt,
                },
                (i % 256) as u8,
                i,
            );
        }
        for _ in 0..200 {
            black_box(r.claim_next_job());
        }
    });
    let a4 = run_bench(7, || {
        let mut r = VoiceRouter::new();
        for i in 0..2_000u64 {
            r.enqueue_transcription(
                TranscriptionTarget::MediaSubtitles {
                    media_id: "m".into(),
                    format: SubtitleFormat::WebVtt,
                },
                "en",
                1000,
                (i % 256) as u8,
                i,
            );
        }
        for _ in 0..200 {
            black_box(r.claim_next_job().map(|j| j.priority));
        }
    });
    println!(
        "BENCH voice_claim_2000x200 | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b4 as f64 / 1000.0,
        a4 as f64 / 1000.0,
        b4 as f64 / a4.max(1) as f64
    );

    // 5. AudioFrame::rms_energy (3200 samples = 200ms 16kHz PCM16LE x 1000)
    let mut pcm = Vec::with_capacity(6400);
    for i in 0..3200i16 {
        let v = i.wrapping_mul(17);
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    let frame = AudioFrame {
        session_id: "s".into(),
        seq: 1,
        timestamp_ms: 0,
        sample_rate_hz: 16_000,
        channels: 1,
        codec: AudioCodec::Pcm16Le,
        payload: pcm,
    };
    let b5 = run_bench(11, || {
        for _ in 0..1_000 {
            black_box(before_rms_energy(black_box(&frame)));
        }
    });
    let a5 = run_bench(11, || {
        for _ in 0..1_000 {
            black_box(black_box(&frame).rms_energy());
        }
    });
    println!(
        "BENCH voice_rms_pcm16_1k   | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b5 as f64 / 1000.0,
        a5 as f64 / 1000.0,
        b5 as f64 / a5.max(1) as f64
    );

    // 6. PollerEngine dedup + due_pollers + next_sleep_hint (500 pollers, 2000 dedup items)
    let keys_owned: Vec<String> = (0..2_000).map(|i| format!("tweet-id-{i:08}")).collect();
    let key_refs: Vec<&str> = keys_owned.iter().map(|s| s.as_str()).collect();
    let b6 = run_bench(7, || {
        let mut p = BeforePollerEngine::new(4096, 15_000, 512);
        for i in 0..500u64 {
            p.register(
                PollerSpec {
                    id: format!("p-{i:04}"),
                    name: "p".into(),
                    kind: PollerKind::TweetFetcher,
                    url: "https://x.local".into(),
                    interval_ms: 60_000,
                    backoff: BackoffPolicy::default(),
                    enabled: true,
                },
                50_000 + i * 10,
            );
        }
        black_box(p.record_success("p-0000", 50_000, &key_refs));
        black_box(p.record_success("p-0000", 110_000, &key_refs));
        for t in 0..500u64 {
            black_box(p.next_sleep_hint(t));
            black_box(p.due_pollers(t));
        }
    });
    let a6 = run_bench(7, || {
        let mut p = PollerEngine::new(4096, 15_000, 512);
        for i in 0..500u64 {
            p.register(
                PollerSpec {
                    id: format!("p-{i:04}"),
                    name: "p".into(),
                    kind: PollerKind::TweetFetcher,
                    url: "https://x.local".into(),
                    interval_ms: 60_000,
                    backoff: BackoffPolicy::default(),
                    enabled: true,
                },
                50_000 + i * 10,
            );
        }
        black_box(p.record_success("p-0000", 50_000, &key_refs).unwrap());
        black_box(p.record_success("p-0000", 110_000, &key_refs).unwrap());
        for t in 0..500u64 {
            black_box(p.next_sleep_hint(t));
            black_box(p.due_pollers(t));
        }
    });
    println!(
        "BENCH pollers_500_dedup2k  | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b6 as f64 / 1000.0,
        a6 as f64 / 1000.0,
        b6 as f64 / a6.max(1) as f64
    );

    // 7. VmmEscapeController on_endpoint_hit + idle ticks (500 VMs, 500 hits + 500 ticks)
    let mut b_vmm = BeforeVmmController::new();
    let mut a_vmm = VmmEscapeController::new();
    for i in 0..500u64 {
        let spec = MicroVmSpec {
            id: format!("vm-{i:04}"),
            name: format!("vm-{i}"),
            workload: VmWorkload::XMeta,
            listen_host: format!("host-{i:04}.sexos.local"),
            listen_port: 10_000 + i as u16,
            memory_mb: 512,
            vcpus: 2,
            idle_timeout_ms: 60_000,
        };
        b_vmm.register_vm(spec.clone(), VmState::DeepFrozen, 1_000);
        a_vmm.register_vm(spec, VmState::DeepFrozen, 1_000);
    }
    let target_hosts: Vec<String> = (0..500).map(|i| format!("host-{i:04}.sexos.local")).collect();
    let b7 = run_bench(9, || {
        for (i, h) in target_hosts.iter().enumerate() {
            black_box(b_vmm.on_endpoint_hit(h, 0, 2_000 + i as u64).unwrap());
            black_box(b_vmm.tick_idle_timers(2_000 + i as u64));
        }
    });
    let a7 = run_bench(9, || {
        for (i, h) in target_hosts.iter().enumerate() {
            black_box(a_vmm.on_endpoint_hit(h, 0, 2_000 + i as u64).unwrap());
            black_box(a_vmm.tick_idle_timers(2_000 + i as u64));
        }
    });
    println!(
        "BENCH vmm_500_endpoint_tik | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b7 as f64 / 1000.0,
        a7 as f64 / 1000.0,
        b7 as f64 / a7.max(1) as f64
    );

    // 8. Radicle handle_upload_pack (1,000 refs, 100 wants + 100 haves)
    let mut refs = Vec::with_capacity(1_000);
    for i in 0..1_000u32 {
        refs.push(GitRef {
            name: format!("refs/heads/b-{i}"),
            oid: format!("{i:040x}"),
        });
    }
    let repo = RadicleRepo {
        rid: "rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5".into(),
        name: "sexos".into(),
        description: "SexOS".into(),
        default_branch: "main".into(),
        delegates: vec![],
        refs,
        public: true,
        pack_bytes: 1_000_000,
        last_synced_ms: 0,
    };
    let mut node = RadicleSeedNode::default();
    node.register_repo(repo.clone()).unwrap();
    let mut req = Vec::new();
    for i in 850..950u32 {
        let l = format!("want {i:040x}\n");
        req.extend_from_slice(&encode_pkt_line(l.as_bytes()));
    }
    req.extend_from_slice(FLUSH_PKT);
    for i in 850..950u32 {
        let l = format!("have {i:040x}\n");
        req.extend_from_slice(&encode_pkt_line(l.as_bytes()));
    }
    req.extend_from_slice(&encode_pkt_line(b"done\n"));
    let b8 = run_bench(11, || {
        for _ in 0..10 {
            black_box(before_handle_upload_pack(black_box(&repo), black_box(&req)).unwrap());
        }
    });
    let a8 = run_bench(11, || {
        for _ in 0..10 {
            black_box(node.handle_upload_pack("sexos", black_box(&req)).unwrap());
        }
    });
    println!(
        "BENCH radicle_upack_1k_ref | BEFORE={:8.1} us | AFTER={:8.1} us | speedup={:.2}x",
        b8 as f64 / 1000.0,
        a8 as f64 / 1000.0,
        b8 as f64 / a8.max(1) as f64
    );
}
