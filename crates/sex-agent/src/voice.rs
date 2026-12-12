// SPDX-License-Identifier: GPL-3.0-only
//! Dograh-compatible Voice API router: realtime audio stream framing,
//! STT/TTS pipeline hooks, VAD turn detection, and Whisper transcription
//! job queue for `sex-media-srv` subtitles & `sex-comms` meeting notes.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::json_escape;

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
                let mut sum_sq: u128 = 0;
                for chunk in self.payload.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]) as i64;
                    sum_sq += (s * s) as u128;
                }
                isqrt_u128(sum_sq / (sample_count as u128)) as u32
            }
            AudioCodec::Opus | AudioCodec::Mulaw => {
                if self.payload.is_empty() {
                    return 0;
                }
                let sum: u64 = self
                    .payload
                    .iter()
                    .map(|&b| (b as i32 - 128).unsigned_abs() as u64)
                    .sum();
                ((sum / self.payload.len() as u64) * 256) as u32
            }
        }
    }
}

/// Integer square root via Newton's method (pure `#![no_std]`).
fn isqrt_u128(n: u128) -> u128 {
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
        let mut out = String::from("WEBVTT\n\n");
        for seg in &self.segments {
            out.push_str(&format!(
                "{} --> {}\n{}\n\n",
                format_ts_vtt(seg.start_ms),
                format_ts_vtt(seg.end_ms),
                seg.text
            ));
        }
        out
    }

    /// Renders completed segments as SubRip (SRT) subtitles for `sex-media-srv`.
    pub fn render_srt(&self) -> String {
        let mut out = String::new();
        for (i, seg) in self.segments.iter().enumerate() {
            out.push_str(&format!(
                "{}\n{} --> {}\n{}\n\n",
                i + 1,
                format_ts_srt(seg.start_ms),
                format_ts_srt(seg.end_ms),
                seg.text
            ));
        }
        out
    }

    /// Renders completed segments as structured Markdown meeting notes for `sex-comms`.
    pub fn render_meeting_notes(&self) -> String {
        let mut out = String::from("# Meeting Notes\n\n");
        if let TranscriptionTarget::CommsMeetingNotes {
            room_id,
            participants,
        } = &self.target
        {
            out.push_str(&format!("- **Room**: `{}`\n", room_id));
            if !participants.is_empty() {
                out.push_str(&format!("- **Participants**: {}\n", participants.join(", ")));
            }
            out.push('\n');
        }
        for seg in &self.segments {
            let speaker = seg.speaker.as_deref().unwrap_or("Speaker");
            out.push_str(&format!(
                "- `[{}]` **{}**: {}\n",
                format_ts_vtt(seg.start_ms),
                speaker,
                seg.text
            ));
        }
        out
    }
}

fn format_ts_vtt(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{:02}:{:02}:{:02}.{:03}", h, m, s, rem)
}

fn format_ts_srt(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, rem)
}

/// Errors returned by the Voice API router.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceError {
    SessionNotFound,
    JobNotFound,
    TurnNotFound,
}

/// Dograh-compatible Voice API router & Whisper transcription queue.
#[derive(Clone, Debug, Default)]
pub struct VoiceRouter {
    sessions: BTreeMap<String, VoiceSession>,
    jobs: BTreeMap<String, TranscriptionJob>,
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
        let id = format!("dograh-voice-{}", self.next_session_seq);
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
        let job_id = format!("whisper-job-{}", self.next_job_seq);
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
        self.jobs.insert(job_id.clone(), job);
        job_id
    }

    /// Pops the highest-priority queued Whisper job and marks it `Running`.
    pub fn claim_next_job(&mut self) -> Option<&TranscriptionJob> {
        let best_id = self
            .jobs
            .values()
            .filter(|j| j.status == JobStatus::Queued)
            .max_by_key(|j| (j.priority, u64::MAX - j.created_ms))
            .map(|j| j.job_id.clone())?;
        let job = self.jobs.get_mut(&best_id)?;
        job.status = JobStatus::Running;
        Some(job)
    }

    /// Completes a Whisper transcription job and propagates transcripts to any linked Dograh voice turn.
    pub fn complete_job(
        &mut self,
        job_id: &str,
        segments: Vec<TranscriptSegment>,
        now_ms: u64,
    ) -> Result<(), VoiceError> {
        let target = {
            let job = self.jobs.get_mut(job_id).ok_or(VoiceError::JobNotFound)?;
            job.segments = segments;
            job.status = JobStatus::Completed;
            job.completed_ms = Some(now_ms);
            job.target.clone()
        };

        if let TranscriptionTarget::VoiceTurn {
            session_id,
            turn_id,
        } = target
        {
            if let Some(sess) = self.sessions.get_mut(&session_id) {
                if let Some(turn) = sess.turns.iter_mut().find(|t| t.turn_id == turn_id) {
                    let combined = self
                        .jobs
                        .get(job_id)
                        .map(|j| {
                            j.segments
                                .iter()
                                .map(|s| s.text.as_str())
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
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
        let turn = sess
            .turns
            .iter_mut()
            .find(|t| t.turn_id == turn_id)
            .ok_or(VoiceError::TurnNotFound)?;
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
        self.jobs
            .values()
            .filter(|j| j.status == JobStatus::Queued)
            .count()
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"sessions\":");
        out.push_str(&self.sessions.len().to_string());
        out.push_str(",\"queued_jobs\":");
        out.push_str(&self.queued_jobs().to_string());
        out.push_str(",\"jobs\":[");
        for (i, j) in self.jobs.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"job_id\":\"{}\",\"target\":\"{}\",\"language\":\"{}\",\"duration_ms\":{},\"priority\":{},\"status\":\"{}\",\"segments\":{}}}",
                json_escape(&j.job_id),
                j.target.kind_str(),
                json_escape(&j.language),
                j.audio_duration_ms,
                j.priority,
                j.status.as_str(),
                j.segments.len()
            ));
        }
        out.push_str("]}");
        out
    }
}
