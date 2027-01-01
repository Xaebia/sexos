// SPDX-License-Identifier: GPL-3.0-only
//! Dograh-compatible Voice API router: realtime audio stream framing,
//! STT/TTS pipeline hooks, VAD turn detection, and Whisper transcription
//! job queue for `sex-media-srv` subtitles & `sex-comms` meeting notes.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::{cmp_decimal_ascii, format_prefixed_u64, format_u64_digits, push_json_escaped, push_u64, push_u8, push_usize};

/// Supported realtime voice stream codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioCodec {
    Pcm16Le,
    Opus,
    Mulaw,
}

impl AudioCodec {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16Le => "pcm16le",
            Self::Opus => "opus",
            Self::Mulaw => "mulaw",
        }
    }
}

/// Realtime audio frame carried over the Dograh Voice API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioFrame {
    pub session_id: String,
    pub seq: u64,
    pub timestamp_ms: u64,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub codec: AudioCodec,
    pub payload: Vec<u8>,
}

impl AudioFrame {
    /// Computes integer RMS energy over little-endian 16-bit PCM payload bytes.
    /// For non-PCM codecs, falls back to mean absolute byte deviation from 128.
    pub fn rms_energy(&self) -> u32 {
        match self.codec {
            AudioCodec::Pcm16Le => {
                let sample_count = self.payload.len() / 2;
                if sample_count == 0 {
                    return 0;
                }
                // Each sample squared is <= 32768^2 = 2^30, so up to 4M samples
                // accumulate safely in u64 without overflow (4M * 2^30 = 2^52 < 2^64).
                const CHUNK_BYTES: usize = 8 * 1024 * 1024;
                let usable = &self.payload[..sample_count * 2];
                let mean_sq = if usable.len() <= CHUNK_BYTES {
                    let sum_sq = sum_pcm16_sq_u64(usable);
                    sum_sq / (sample_count as u64)
                } else {
                    let mut sum_sq: u128 = 0;
                    for block in usable.chunks(CHUNK_BYTES) {
                        sum_sq += sum_pcm16_sq_u64(block) as u128;
                    }
                    (sum_sq / (sample_count as u128)) as u64
                };
                isqrt_u64(mean_sq) as u32
            }
            AudioCodec::Opus | AudioCodec::Mulaw => {
                if self.payload.is_empty() {
                    return 0;
                }
                let mut sum: u64 = 0;
                let mut chunks = self.payload.chunks_exact(8);
                for c in &mut chunks {
                    sum += c[0].abs_diff(128) as u64
                        + c[1].abs_diff(128) as u64
                        + c[2].abs_diff(128) as u64
                        + c[3].abs_diff(128) as u64
                        + c[4].abs_diff(128) as u64
                        + c[5].abs_diff(128) as u64
                        + c[6].abs_diff(128) as u64
                        + c[7].abs_diff(128) as u64;
                }
                for &b in chunks.remainder() {
                    sum += b.abs_diff(128) as u64;
                }
                ((sum / self.payload.len() as u64) * 256) as u32
            }
        }
    }
}

#[inline]
fn sum_pcm16_sq_u64(bytes: &[u8]) -> u64 {
    let mut sum0: u64 = 0;
    let mut sum1: u64 = 0;
    let mut sum2: u64 = 0;
    let mut sum3: u64 = 0;
    let mut quads = bytes.chunks_exact(8);
    for q in &mut quads {
        let s0 = i16::from_le_bytes([q[0], q[1]]) as i64;
        let s1 = i16::from_le_bytes([q[2], q[3]]) as i64;
        let s2 = i16::from_le_bytes([q[4], q[5]]) as i64;
        let s3 = i16::from_le_bytes([q[6], q[7]]) as i64;
        sum0 += (s0 * s0) as u64;
        sum1 += (s1 * s1) as u64;
        sum2 += (s2 * s2) as u64;
        sum3 += (s3 * s3) as u64;
    }
    let mut total = sum0 + sum1 + sum2 + sum3;
    for pair in quads.remainder().chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]) as i64;
        total += (s * s) as u64;
    }
    total
}

/// Bit-seeded integer square root via Newton's method (pure `#![no_std]`, 3-5 iters).
#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (64 - n.leading_zeros() + 1) >> 1;
    let mut x = 1u64 << shift;
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Voice Activity Detection configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VadConfig {
    pub energy_threshold_rms: u32,
    pub min_speech_frames: u32,
    pub silence_hangover_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold_rms: 500,
            min_speech_frames: 2,
            silence_hangover_ms: 450,
        }
    }
}

/// VAD turn-detection state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadState {
    Silence,
    SpeechPending,
    Speaking,
    TurnComplete,
}

impl VadState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::SpeechPending => "speech-pending",
            Self::Speaking => "speaking",
            Self::TurnComplete => "turn-complete",
        }
    }
}

/// Event emitted when ingesting an audio frame into the VAD state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VadEvent {
    Silence,
    SpeechStarted,
    SpeechContinuing,
    TurnCompleted {
        turn_id: u64,
        frame_count: usize,
        duration_ms: u64,
    },
}

/// STT pipeline hook provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SttProvider {
    LocalWhisper,
    DograhStream,
    Custom(String),
}

impl SttProvider {
    pub fn as_str(&self) -> &str {
        match self {
            Self::LocalWhisper => "local-whisper",
            Self::DograhStream => "dograh-stream",
            Self::Custom(s) => s.as_str(),
        }
    }
}

/// TTS pipeline hook provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TtsProvider {
    LocalKokoro,
    DograhSynth,
    Custom(String),
}

impl TtsProvider {
    pub fn as_str(&self) -> &str {
        match self {
            Self::LocalKokoro => "local-kokoro",
            Self::DograhSynth => "dograh-synth",
            Self::Custom(s) => s.as_str(),
        }
    }
}

/// Completed conversational turn within a Dograh voice session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceTurn {
    pub turn_id: u64,
    pub started_ms: u64,
    pub ended_ms: u64,
    pub frame_count: usize,
    pub transcript: Option<String>,
    pub tts_response_text: Option<String>,
}

/// Active Dograh-compatible voice session.
#[derive(Clone, Debug)]
pub struct VoiceSession {
    pub id: String,
    pub agent_session_id: String,
    pub stt: SttProvider,
    pub tts: TtsProvider,
    pub vad_config: VadConfig,
    pub vad_state: VadState,
    pub speech_frames_in_turn: usize,
    pub turn_start_ms: u64,
    pub last_speech_ms: u64,
    pub next_turn_id: u64,
    pub turns: Vec<VoiceTurn>,
    pub frames_ingested: u64,
}

impl VoiceSession {
    pub fn new(
        id: impl Into<String>,
        agent_session_id: impl Into<String>,
        stt: SttProvider,
        tts: TtsProvider,
        vad_config: VadConfig,
    ) -> Self {
        Self {
            id: id.into(),
            agent_session_id: agent_session_id.into(),
            stt,
            tts,
            vad_config,
            vad_state: VadState::Silence,
            speech_frames_in_turn: 0,
            turn_start_ms: 0,
            last_speech_ms: 0,
            next_turn_id: 1,
            turns: Vec::new(),
            frames_ingested: 0,
        }
    }

    /// Processes a realtime audio frame through the VAD turn detector.
    pub fn ingest_frame(&mut self, frame: &AudioFrame) -> VadEvent {
        self.frames_ingested += 1;
        let energy = frame.rms_energy();
        let is_speech = energy >= self.vad_config.energy_threshold_rms;

        match self.vad_state {
            VadState::Silence | VadState::TurnComplete => {
                if is_speech {
                    self.turn_start_ms = frame.timestamp_ms;
                    self.last_speech_ms = frame.timestamp_ms;
                    self.speech_frames_in_turn = 1;
                    if self.vad_config.min_speech_frames <= 1 {
                        self.vad_state = VadState::Speaking;
                        VadEvent::SpeechStarted
                    } else {
                        self.vad_state = VadState::SpeechPending;
                        VadEvent::SpeechContinuing
                    }
                } else {
                    self.vad_state = VadState::Silence;
                    VadEvent::Silence
                }
            }
            VadState::SpeechPending => {
                if is_speech {
                    self.last_speech_ms = frame.timestamp_ms;
                    self.speech_frames_in_turn += 1;
                    if self.speech_frames_in_turn as u32 >= self.vad_config.min_speech_frames {
                        self.vad_state = VadState::Speaking;
                        VadEvent::SpeechStarted
                    } else {
                        VadEvent::SpeechContinuing
                    }
                } else {
                    self.vad_state = VadState::Silence;
                    self.speech_frames_in_turn = 0;
                    VadEvent::Silence
                }
            }
            VadState::Speaking => {
                if is_speech {
                    self.last_speech_ms = frame.timestamp_ms;
                    self.speech_frames_in_turn += 1;
                    VadEvent::SpeechContinuing
                } else if frame.timestamp_ms.saturating_sub(self.last_speech_ms)
                    >= self.vad_config.silence_hangover_ms
                {
                    let turn_id = self.next_turn_id;
                    self.next_turn_id += 1;
                    let frame_count = self.speech_frames_in_turn;
                    let duration_ms = frame.timestamp_ms.saturating_sub(self.turn_start_ms);
                    self.turns.push(VoiceTurn {
                        turn_id,
                        started_ms: self.turn_start_ms,
                        ended_ms: frame.timestamp_ms,
                        frame_count,
                        transcript: None,
                        tts_response_text: None,
                    });
                    self.speech_frames_in_turn = 0;
                    self.vad_state = VadState::TurnComplete;
                    VadEvent::TurnCompleted {
                        turn_id,
                        frame_count,
                        duration_ms,
                    }
                } else {
                    VadEvent::SpeechContinuing
                }
            }
        }
    }
}

/// Subtitle output format for `sex-media-srv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubtitleFormat {
    WebVtt,
    Srt,
}

/// Target consumer for a Whisper transcription job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranscriptionTarget {
    MediaSubtitles {
        media_id: String,
        format: SubtitleFormat,
    },
    CommsMeetingNotes {
        room_id: String,
        participants: Vec<String>,
    },
    VoiceTurn {
        session_id: String,
        turn_id: u64,
    },
}

impl TranscriptionTarget {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::MediaSubtitles { .. } => "sex-media-srv:subtitles",
            Self::CommsMeetingNotes { .. } => "sex-comms:meeting-notes",
            Self::VoiceTurn { .. } => "dograh:voice-turn",
        }
    }
}

/// Timed transcript segment emitted by Whisper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker: Option<String>,
    pub text: String,
}

/// Status of a queued Whisper transcription job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
}

impl JobStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// Whisper transcription job in the router queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptionJob {
    pub job_id: String,
    pub target: TranscriptionTarget,
    pub language: String,
    pub audio_duration_ms: u64,
    pub priority: u8,
    pub status: JobStatus,
    pub segments: Vec<TranscriptSegment>,
    pub created_ms: u64,
    pub completed_ms: Option<u64>,
}

impl TranscriptionJob {
    /// Renders completed segments as WebVTT subtitles for `sex-media-srv`.
    pub fn render_webvtt(&self) -> String {
        let mut cap = 8usize;
        for seg in &self.segments {
            cap += 32 + seg.text.len();
        }
        let mut out = String::with_capacity(cap);
        out.push_str("WEBVTT\n\n");
        for seg in &self.segments {
            push_ts(&mut out, seg.start_ms, b'.');
            out.push_str(" --> ");
            push_ts(&mut out, seg.end_ms, b'.');
            out.push('\n');
            out.push_str(&seg.text);
            out.push_str("\n\n");
        }
        out
    }

    /// Renders completed segments as SubRip (SRT) subtitles for `sex-media-srv`.
    pub fn render_srt(&self) -> String {
        let mut cap = 0usize;
        for seg in &self.segments {
            cap += 40 + seg.text.len();
        }
        let mut out = String::with_capacity(cap);
        for (i, seg) in self.segments.iter().enumerate() {
            push_usize(&mut out, i + 1);
            out.push('\n');
            push_ts(&mut out, seg.start_ms, b',');
            out.push_str(" --> ");
            push_ts(&mut out, seg.end_ms, b',');
            out.push('\n');
            out.push_str(&seg.text);
            out.push_str("\n\n");
        }
        out
    }

    /// Renders completed segments as structured Markdown meeting notes for `sex-comms`.
    pub fn render_meeting_notes(&self) -> String {
        let mut cap = 32usize;
        for seg in &self.segments {
            cap += 32 + seg.text.len() + seg.speaker.as_ref().map_or(7, |s| s.len());
        }
        let mut out = String::with_capacity(cap);
        out.push_str("# Meeting Notes\n\n");
        if let TranscriptionTarget::CommsMeetingNotes {
            room_id,
            participants,
        } = &self.target
        {
            out.push_str("- **Room**: `");
            out.push_str(room_id);
            out.push_str("`\n");
            if !participants.is_empty() {
                out.push_str("- **Participants**: ");
                for (i, p) in participants.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(p);
                }
                out.push('\n');
            }
            out.push('\n');
        }
        for seg in &self.segments {
            let speaker = seg.speaker.as_deref().unwrap_or("Speaker");
            out.push_str("- `[");
            push_ts(&mut out, seg.start_ms, b'.');
            out.push_str("]` **");
            out.push_str(speaker);
            out.push_str("**: ");
            out.push_str(&seg.text);
            out.push('\n');
        }
        out
    }
}

#[inline]
fn push_ts(out: &mut String, ms: u64, frac_sep: u8) {
    let h = ms / 3_600_000;
    let m = ((ms % 3_600_000) / 60_000) as u8;
    let s = ((ms % 60_000) / 1_000) as u8;
    let rem = (ms % 1_000) as u16;
    if h >= 100 {
        push_u64(out, h);
    } else {
        let h2 = h as u8;
        let hb = [b'0' + (h2 / 10), b'0' + (h2 % 10)];
        if let Ok(hs) = core::str::from_utf8(&hb) {
            out.push_str(hs);
        }
    }
    let tail = [
        b':',
        b'0' + (m / 10),
        b'0' + (m % 10),
        b':',
        b'0' + (s / 10),
        b'0' + (s % 10),
        frac_sep,
        b'0' + ((rem / 100) as u8),
        b'0' + (((rem / 10) % 10) as u8),
        b'0' + ((rem % 10) as u8),
    ];
    if let Ok(ts) = core::str::from_utf8(&tail) {
        out.push_str(ts);
    }
}

/// Errors returned by the Voice API router.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceError {
    SessionNotFound,
    JobNotFound,
    TurnNotFound,
}

/// Exact priority + FIFO + lexicographical `job_id` key matching
/// `BTreeMap::values().filter(Queued).max_by_key(|j| (j.priority, u64::MAX - j.created_ms))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VoiceReadyKey {
    priority: u8,
    inv_created_ms: u64,
    seq: u64,
}

impl VoiceReadyKey {
    #[inline]
    fn new(priority: u8, created_ms: u64, seq: u64) -> Self {
        Self {
            priority,
            inv_created_ms: u64::MAX - created_ms,
            seq,
        }
    }
}

impl Ord for VoiceReadyKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.inv_created_ms.cmp(&other.inv_created_ms))
            .then_with(|| cmp_decimal_ascii(self.seq, other.seq))
    }
}

impl PartialOrd for VoiceReadyKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Dograh-compatible Voice API router & Whisper transcription queue.
#[derive(Clone, Debug, Default)]
pub struct VoiceRouter {
    sessions: BTreeMap<String, VoiceSession>,
    jobs: BTreeMap<String, TranscriptionJob>,
    ready_jobs: BTreeSet<VoiceReadyKey>,
    next_session_seq: u64,
    next_job_seq: u64,
}

impl VoiceRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open_voice_session(
        &mut self,
        agent_session_id: impl Into<String>,
        stt: SttProvider,
        tts: TtsProvider,
        vad_config: VadConfig,
    ) -> String {
        self.next_session_seq += 1;
        let id = format_prefixed_u64("dograh-voice-", self.next_session_seq);
        let session = VoiceSession::new(id.clone(), agent_session_id, stt, tts, vad_config);
        self.sessions.insert(id.clone(), session);
        id
    }

    /// Ingests an audio frame; when VAD completes a turn, automatically enqueues
    /// a high-priority Whisper STT job for that turn.
    pub fn ingest_audio_frame(
        &mut self,
        frame: &AudioFrame,
    ) -> Result<(VadEvent, Option<String>), VoiceError> {
        let sess = self
            .sessions
            .get_mut(&frame.session_id)
            .ok_or(VoiceError::SessionNotFound)?;
        let event = sess.ingest_frame(frame);
        let job_id = if let VadEvent::TurnCompleted {
            turn_id,
            duration_ms,
            ..
        } = event
        {
            let jid = self.enqueue_transcription(
                TranscriptionTarget::VoiceTurn {
                    session_id: frame.session_id.clone(),
                    turn_id,
                },
                "en",
                duration_ms,
                10,
                frame.timestamp_ms,
            );
            Some(jid)
        } else {
            None
        };
        Ok((event, job_id))
    }

    /// Enqueues a Whisper transcription job (for `sex-media-srv`, `sex-comms`, or a live voice turn).
    pub fn enqueue_transcription(
        &mut self,
        target: TranscriptionTarget,
        language: impl Into<String>,
        audio_duration_ms: u64,
        priority: u8,
        now_ms: u64,
    ) -> String {
        self.next_job_seq += 1;
        let seq = self.next_job_seq;
        let job_id = format_prefixed_u64("whisper-job-", seq);
        let job = TranscriptionJob {
            job_id: job_id.clone(),
            target,
            language: language.into(),
            audio_duration_ms,
            priority,
            status: JobStatus::Queued,
            segments: Vec::new(),
            created_ms: now_ms,
            completed_ms: None,
        };
        self.ready_jobs.insert(VoiceReadyKey::new(priority, now_ms, seq));
        self.jobs.insert(job_id.clone(), job);
        job_id
    }

    /// Pops the highest-priority queued Whisper job and marks it `Running`.
    pub fn claim_next_job(&mut self) -> Option<&TranscriptionJob> {
        let key = self.ready_jobs.pop_last()?;
        let mut id_buf = [0u8; 32];
        const PREFIX: &[u8] = b"whisper-job-";
        id_buf[..PREFIX.len()].copy_from_slice(PREFIX);
        let mut digit_buf = [0u8; 20];
        let digits = format_u64_digits(key.seq, &mut digit_buf);
        let total_len = PREFIX.len() + digits.len();
        id_buf[PREFIX.len()..total_len].copy_from_slice(digits);
        let id_str = core::str::from_utf8(&id_buf[..total_len]).ok()?;
        let job = self.jobs.get_mut(id_str)?;
        job.status = JobStatus::Running;
        Some(job)
    }

    #[inline]
    fn find_turn_mut(turns: &mut [VoiceTurn], turn_id: u64) -> Option<&mut VoiceTurn> {
        if let Some(idx) = turn_id.checked_sub(1).and_then(|i| usize::try_from(i).ok()) {
            if turns.get(idx).is_some_and(|t| t.turn_id == turn_id) {
                return turns.get_mut(idx);
            }
        }
        turns.iter_mut().find(|t| t.turn_id == turn_id)
    }

    /// Completes a Whisper transcription job and propagates transcripts to any linked Dograh voice turn.
    pub fn complete_job(
        &mut self,
        job_id: &str,
        segments: Vec<TranscriptSegment>,
        now_ms: u64,
    ) -> Result<(), VoiceError> {
        let (target, prev_queued_key) = {
            let job = self.jobs.get_mut(job_id).ok_or(VoiceError::JobNotFound)?;
            let queued_key = if job.status == JobStatus::Queued {
                job_id
                    .strip_prefix("whisper-job-")
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|seq| VoiceReadyKey::new(job.priority, job.created_ms, seq))
            } else {
                None
            };
            job.segments = segments;
            job.status = JobStatus::Completed;
            job.completed_ms = Some(now_ms);
            (job.target.clone(), queued_key)
        };
        if let Some(key) = prev_queued_key {
            self.ready_jobs.remove(&key);
        }

        if let TranscriptionTarget::VoiceTurn {
            session_id,
            turn_id,
        } = target
        {
            if let Some(sess) = self.sessions.get_mut(&session_id) {
                if let Some(turn) = Self::find_turn_mut(&mut sess.turns, turn_id) {
                    let combined = if let Some(job) = self.jobs.get(job_id) {
                        let total_len: usize = job
                            .segments
                            .iter()
                            .map(|s| s.text.len())
                            .sum::<usize>()
                            .saturating_add(job.segments.len().saturating_sub(1));
                        let mut s = String::with_capacity(total_len);
                        for (i, seg) in job.segments.iter().enumerate() {
                            if i > 0 {
                                s.push(' ');
                            }
                            s.push_str(&seg.text);
                        }
                        s
                    } else {
                        String::new()
                    };
                    turn.transcript = Some(combined);
                }
            }
        }
        Ok(())
    }

    /// Attaches a TTS synthesized response to a completed voice turn.
    pub fn attach_tts_response(
        &mut self,
        session_id: &str,
        turn_id: u64,
        text: impl Into<String>,
    ) -> Result<(), VoiceError> {
        let sess = self
            .sessions
            .get_mut(session_id)
            .ok_or(VoiceError::SessionNotFound)?;
        let turn = Self::find_turn_mut(&mut sess.turns, turn_id).ok_or(VoiceError::TurnNotFound)?;
        turn.tts_response_text = Some(text.into());
        Ok(())
    }

    pub fn get_session(&self, id: &str) -> Option<&VoiceSession> {
        self.sessions.get(id)
    }

    pub fn get_job(&self, id: &str) -> Option<&TranscriptionJob> {
        self.jobs.get(id)
    }

    pub fn queued_jobs(&self) -> usize {
        self.ready_jobs.len()
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        48 + self.jobs.len() * 144
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"sessions\":");
        push_usize(out, self.sessions.len());
        out.push_str(",\"queued_jobs\":");
        push_usize(out, self.ready_jobs.len());
        out.push_str(",\"jobs\":[");
        for (i, j) in self.jobs.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"job_id\":\"");
            push_json_escaped(out, &j.job_id);
            out.push_str("\",\"target\":\"");
            out.push_str(j.target.kind_str());
            out.push_str("\",\"language\":\"");
            push_json_escaped(out, &j.language);
            out.push_str("\",\"duration_ms\":");
            push_u64(out, j.audio_duration_ms);
            out.push_str(",\"priority\":");
            push_u8(out, j.priority);
            out.push_str(",\"status\":\"");
            out.push_str(j.status.as_str());
            out.push_str("\",\"segments\":");
            push_usize(out, j.segments.len());
            out.push('}');
        }
        out.push_str("]}");
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(&mut out);
        out
    }
}
