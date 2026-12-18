// SPDX-License-Identifier: GPL-3.0-only
//! SXVC v2 streaming voice wire protocol.
//!
//! Zero-allocation framing for low-latency 12.5 Hz streaming synthesis, speculative
//! Klatt preview chunks, zero-copy `sexbell` ring handoff, and persistent VoiceBank
//! KV-cache snapshot creation.

use crate::{Error, JobState, ResultAsset, Status, MAX_LANGUAGE, MAX_MODEL, MAX_TEXT};

pub const MAGIC: &[u8; 4] = b"SXVC";
pub const VERSION_V2: u8 = 2;
pub const MAX_FRAME_V2: usize = 65_536;
pub const MAX_RVQ_CODEBOOKS: u8 = 32;
pub const MIN_RVQ_CODEBOOKS: u8 = 1;
pub const DEFAULT_STREAM_HZ: u32 = 48_000;

pub const MODEL_ARCH_MOSS_TTS_LOCAL_V15: u8 = 1;
pub const MODEL_ARCH_MOSS_TTS_DELAY_V15: u8 = 2;
pub const MODEL_ARCH_MOSS_VOICE_GENERATOR: u8 = 3;

const HEADER: usize = 16;
const CHUNK_FLAG_FINAL: u8 = 1 << 0;
const CHUNK_FLAG_SPECULATIVE_PREVIEW: u8 = 1 << 1;
const CHUNK_FLAGS_ALL: u8 = CHUNK_FLAG_FINAL | CHUNK_FLAG_SPECULATIVE_PREVIEW;

/// Feature flags carried in [`SubmitV2::flags`].
pub mod flags {
    pub const STREAMING: u16 = 1 << 0;
    pub const SPECULATIVE_KLATT_PREVIEW: u16 = 1 << 1;
    pub const ZERO_COPY_RING: u16 = 1 << 2;
    pub const USE_VOICE_BANK_KV: u16 = 1 << 3;
    pub const ALL_KNOWN: u16 =
        STREAMING | SPECULATIVE_KLATT_PREVIEW | ZERO_COPY_RING | USE_VOICE_BANK_KV;
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationV2 {
    CreateVoice = 1,
    Synthesize = 2,
    Continue = 3,
    StreamSynthesize = 4,
    CreateVoiceBank = 5,
}

impl OperationV2 {
    fn parse(n: u8) -> Result<Self, Error> {
        match n {
            1 => Ok(Self::CreateVoice),
            2 => Ok(Self::Synthesize),
            3 => Ok(Self::Continue),
            4 => Ok(Self::StreamSynthesize),
            5 => Ok(Self::CreateVoiceBank),
            _ => Err(Error::Value),
        }
    }
}

fn parse_job_state(n: u8) -> Result<JobState, Error> {
    match n {
        1 => Ok(JobState::Queued),
        2 => Ok(JobState::Running),
        3 => Ok(JobState::Complete),
        4 => Ok(JobState::Cancelled),
        5 => Ok(JobState::Failed),
        _ => Err(Error::Value),
    }
}

fn validate_status(s: &Status) -> Result<(), Error> {
    if s.progress_bps > 10_000 || (s.state != JobState::Failed && s.error_code != 0) {
        Err(Error::Value)
    } else {
        Ok(())
    }
}

fn validate_result_asset(r: &ResultAsset<'_>) -> Result<(), Error> {
    if r.model.len() > MAX_MODEL {
        return Err(Error::TooLong);
    }
    if r.asset_id == 0
        || !(8_000..=192_000).contains(&r.sample_rate)
        || !(1..=8).contains(&r.channels)
        || r.frames == 0
        || r.model.is_empty()
    {
        Err(Error::Value)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmitV2<'a> {
    pub operation: OperationV2,
    pub seed: u64,
    pub voice_id: u64,
    pub reference_asset_id: u64,
    pub kv_snapshot_id: u64,
    pub max_frames: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub rvq_codebooks: u8,
    pub flags: u16,
    pub language: &'a str,
    pub model: &'a str,
    pub text: &'a str,
}

impl SubmitV2<'_> {
    pub fn validate(&self) -> Result<(), Error> {
        if self.language.len() > MAX_LANGUAGE
            || self.model.len() > MAX_MODEL
            || self.text.len() > MAX_TEXT
        {
            return Err(Error::TooLong);
        }
        if self.model.is_empty() || self.max_frames == 0 {
            return Err(Error::Value);
        }
        if !(8_000..=192_000).contains(&self.sample_rate) || !(1..=8).contains(&self.channels) {
            return Err(Error::Value);
        }
        if self.rvq_codebooks != 0
            && !(MIN_RVQ_CODEBOOKS..=MAX_RVQ_CODEBOOKS).contains(&self.rvq_codebooks)
        {
            return Err(Error::Value);
        }
        if (self.flags & !flags::ALL_KNOWN) != 0 {
            return Err(Error::Value);
        }
        if (self.flags & flags::USE_VOICE_BANK_KV) != 0 && self.kv_snapshot_id == 0 {
            return Err(Error::Value);
        }
        match self.operation {
            OperationV2::CreateVoice | OperationV2::CreateVoiceBank
                if self.reference_asset_id == 0 =>
            {
                Err(Error::Value)
            }
            OperationV2::Synthesize | OperationV2::StreamSynthesize if self.text.is_empty() => {
                Err(Error::Value)
            }
            OperationV2::Continue
                if self.text.is_empty()
                    || (self.reference_asset_id == 0 && self.kv_snapshot_id == 0) =>
            {
                Err(Error::Value)
            }
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamChunk<'a> {
    pub seq: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub rvq_depth_used: u8,
    pub is_final: bool,
    pub is_speculative_preview: bool,
    pub ring_offset: u32,
    pub pcm_s16le: &'a [u8],
}

impl StreamChunk<'_> {
    pub fn validate(&self) -> Result<(), Error> {
        if !(8_000..=192_000).contains(&self.sample_rate)
            || !(1..=8).contains(&self.channels)
            || !(MIN_RVQ_CODEBOOKS..=MAX_RVQ_CODEBOOKS).contains(&self.rvq_depth_used)
        {
            return Err(Error::Value);
        }
        if self.pcm_s16le.len() > u16::MAX as usize {
            return Err(Error::TooLong);
        }
        let sample_frame_bytes = 2usize * (self.channels as usize);
        if !self.pcm_s16le.is_empty() && (self.pcm_s16le.len() % sample_frame_bytes) != 0 {
            return Err(Error::Value);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceBankReady {
    pub snapshot_id: u64,
    pub rvq_frames: u32,
    pub kv_pages: u32,
    pub kv_bytes: u64,
    pub model_arch: u8,
    pub content_hash: [u8; 32],
}

impl VoiceBankReady {
    pub fn validate(&self) -> Result<(), Error> {
        if self.snapshot_id == 0
            || self.rvq_frames == 0
            || self.kv_pages == 0
            || self.kv_bytes == 0
            || !(MODEL_ARCH_MOSS_TTS_LOCAL_V15..=MODEL_ARCH_MOSS_VOICE_GENERATOR)
                .contains(&self.model_arch)
        {
            Err(Error::Value)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageV2<'a> {
    Submit { job_id: u64, data: SubmitV2<'a> },
    Cancel { job_id: u64 },
    GetStatus { job_id: u64 },
    Status { job_id: u64, data: Status },
    Result { job_id: u64, data: ResultAsset<'a> },
    StreamChunk { job_id: u64, data: StreamChunk<'a> },
    VoiceBankReady { job_id: u64, data: VoiceBankReady },
}

impl MessageV2<'_> {
    pub fn job_id(&self) -> u64 {
        match self {
            Self::Submit { job_id, .. }
            | Self::Cancel { job_id }
            | Self::GetStatus { job_id }
            | Self::Status { job_id, .. }
            | Self::Result { job_id, .. }
            | Self::StreamChunk { job_id, .. }
            | Self::VoiceBankReady { job_id, .. } => *job_id,
        }
    }

    fn kind(&self) -> u8 {
        match self {
            Self::Submit { .. } => 1,
            Self::Cancel { .. } => 2,
            Self::GetStatus { .. } => 3,
            Self::Status { .. } => 4,
            Self::Result { .. } => 5,
            Self::StreamChunk { .. } => 6,
            Self::VoiceBankReady { .. } => 7,
        }
    }
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if src.len() < n {
        return Err(Error::Short);
    }
    let (head, tail) = src.split_at(n);
    *src = tail;
    Ok(head)
}

fn u16_from(src: &mut &[u8]) -> Result<u16, Error> {
    Ok(u16::from_le_bytes(take(src, 2)?.try_into().unwrap()))
}

fn u32_from(src: &mut &[u8]) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(take(src, 4)?.try_into().unwrap()))
}

fn u64_from(src: &mut &[u8]) -> Result<u64, Error> {
    Ok(u64::from_le_bytes(take(src, 8)?.try_into().unwrap()))
}

fn utf8<'a>(src: &mut &'a [u8], n: usize, max: usize) -> Result<&'a str, Error> {
    if n > max {
        return Err(Error::TooLong);
    }
    core::str::from_utf8(take(src, n)?).map_err(|_| Error::Value)
}

/// Decode one SXVC v2 frame without allocation.
///
/// Rejects unknown versions, unknown message kinds, non-zero reserved bytes,
/// invalid UTF-8, out-of-range RVQ depths, misaligned PCM samples, and trailing bytes.
pub fn decode_v2(frame: &[u8]) -> Result<MessageV2<'_>, Error> {
    if frame.len() < HEADER {
        return Err(Error::Short);
    }
    if frame.len() > MAX_FRAME_V2 {
        return Err(Error::TooLong);
    }
    if &frame[..4] != MAGIC {
        return Err(Error::Magic);
    }
    if frame[4] != VERSION_V2 {
        return Err(Error::Version);
    }
    if frame[6] != 0 || frame[7] != 0 {
        return Err(Error::Value);
    }
    let mut h = &frame[8..];
    let job_id = u64_from(&mut h)?;
    if job_id == 0 {
        return Err(Error::Value);
    }
    let mut p = &frame[HEADER..];
    let message = match frame[5] {
        1 => {
            let operation = OperationV2::parse(take(&mut p, 1)?[0])?;
            let channels = take(&mut p, 1)?[0];
            let rvq_codebooks = take(&mut p, 1)?[0];
            let reserved = take(&mut p, 1)?[0];
            if reserved != 0 {
                return Err(Error::Value);
            }
            let flags = u16_from(&mut p)?;
            let reserved2 = u16_from(&mut p)?;
            if reserved2 != 0 {
                return Err(Error::Value);
            }
            let seed = u64_from(&mut p)?;
            let voice_id = u64_from(&mut p)?;
            let reference_asset_id = u64_from(&mut p)?;
            let kv_snapshot_id = u64_from(&mut p)?;
            let max_frames = u32_from(&mut p)?;
            let sample_rate = u32_from(&mut p)?;
            let language_len = take(&mut p, 1)?[0] as usize;
            let model_len = take(&mut p, 1)?[0] as usize;
            let text_len = u16_from(&mut p)? as usize;
            let language = utf8(&mut p, language_len, MAX_LANGUAGE)?;
            let model = utf8(&mut p, model_len, MAX_MODEL)?;
            let text = utf8(&mut p, text_len, MAX_TEXT)?;
            let data = SubmitV2 {
                operation,
                seed,
                voice_id,
                reference_asset_id,
                kv_snapshot_id,
                max_frames,
                sample_rate,
                channels,
                rvq_codebooks,
                flags,
                language,
                model,
                text,
            };
            data.validate()?;
            MessageV2::Submit { job_id, data }
        }
        2 => MessageV2::Cancel { job_id },
        3 => MessageV2::GetStatus { job_id },
        4 => {
            let state = parse_job_state(take(&mut p, 1)?[0])?;
            let reserved = take(&mut p, 1)?[0];
            if reserved != 0 {
                return Err(Error::Value);
            }
            let data = Status {
                state,
                progress_bps: u16_from(&mut p)?,
                error_code: u16_from(&mut p)?,
            };
            validate_status(&data)?;
            MessageV2::Status { job_id, data }
        }
        5 => {
            let asset_id = u64_from(&mut p)?;
            let sample_rate = u32_from(&mut p)?;
            let channels = take(&mut p, 1)?[0];
            let reserved = take(&mut p, 3)?;
            if reserved != [0, 0, 0] {
                return Err(Error::Value);
            }
            let frames = u64_from(&mut p)?;
            let content_hash = take(&mut p, 32)?.try_into().unwrap();
            let seed = u64_from(&mut p)?;
            let model_len = take(&mut p, 1)?[0] as usize;
            let model = utf8(&mut p, model_len, MAX_MODEL)?;
            let data = ResultAsset {
                asset_id,
                sample_rate,
                channels,
                frames,
                content_hash,
                seed,
                model,
            };
            validate_result_asset(&data)?;
            MessageV2::Result { job_id, data }
        }
        6 => {
            let seq = u32_from(&mut p)?;
            let sample_rate = u32_from(&mut p)?;
            let channels = take(&mut p, 1)?[0];
            let rvq_depth_used = take(&mut p, 1)?[0];
            let chunk_flags = take(&mut p, 1)?[0];
            let reserved = take(&mut p, 1)?[0];
            if reserved != 0 || (chunk_flags & !CHUNK_FLAGS_ALL) != 0 {
                return Err(Error::Value);
            }
            let ring_offset = u32_from(&mut p)?;
            let pcm_len = u16_from(&mut p)? as usize;
            let reserved2 = u16_from(&mut p)?;
            if reserved2 != 0 {
                return Err(Error::Value);
            }
            let pcm_s16le = take(&mut p, pcm_len)?;
            let data = StreamChunk {
                seq,
                sample_rate,
                channels,
                rvq_depth_used,
                is_final: (chunk_flags & CHUNK_FLAG_FINAL) != 0,
                is_speculative_preview: (chunk_flags & CHUNK_FLAG_SPECULATIVE_PREVIEW) != 0,
                ring_offset,
                pcm_s16le,
            };
            data.validate()?;
            MessageV2::StreamChunk { job_id, data }
        }
        7 => {
            let snapshot_id = u64_from(&mut p)?;
            let rvq_frames = u32_from(&mut p)?;
            let kv_pages = u32_from(&mut p)?;
            let kv_bytes = u64_from(&mut p)?;
            let model_arch = take(&mut p, 1)?[0];
            let reserved = take(&mut p, 3)?;
            if reserved != [0, 0, 0] {
                return Err(Error::Value);
            }
            let content_hash = take(&mut p, 32)?.try_into().unwrap();
            let data = VoiceBankReady {
                snapshot_id,
                rvq_frames,
                kv_pages,
                kv_bytes,
                model_arch,
                content_hash,
            };
            data.validate()?;
            MessageV2::VoiceBankReady { job_id, data }
        }
        _ => return Err(Error::Kind),
    };
    if !p.is_empty() {
        return Err(Error::Trailing);
    }
    Ok(message)
}

struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Writer<'_> {
    fn add(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if self
            .at
            .checked_add(bytes.len())
            .filter(|n| *n <= self.out.len() && *n <= MAX_FRAME_V2)
            .is_none()
        {
            return Err(Error::TooLong);
        }
        self.out[self.at..self.at + bytes.len()].copy_from_slice(bytes);
        self.at += bytes.len();
        Ok(())
    }

    fn u8(&mut self, n: u8) -> Result<(), Error> {
        self.add(&[n])
    }

    fn u16(&mut self, n: u16) -> Result<(), Error> {
        self.add(&n.to_le_bytes())
    }

    fn u32(&mut self, n: u32) -> Result<(), Error> {
        self.add(&n.to_le_bytes())
    }

    fn u64(&mut self, n: u64) -> Result<(), Error> {
        self.add(&n.to_le_bytes())
    }
}

/// Encode one SXVC v2 message into caller-owned memory; returns the encoded byte length.
pub fn encode_v2(msg: MessageV2<'_>, out: &mut [u8]) -> Result<usize, Error> {
    if msg.job_id() == 0 {
        return Err(Error::Value);
    }
    let mut w = Writer { out, at: 0 };
    w.add(MAGIC)?;
    w.u8(VERSION_V2)?;
    w.u8(msg.kind())?;
    w.u16(0)?;
    w.u64(msg.job_id())?;
    match msg {
        MessageV2::Submit { data, .. } => {
            data.validate()?;
            w.u8(data.operation as u8)?;
            w.u8(data.channels)?;
            w.u8(data.rvq_codebooks)?;
            w.u8(0)?;
            w.u16(data.flags)?;
            w.u16(0)?;
            w.u64(data.seed)?;
            w.u64(data.voice_id)?;
            w.u64(data.reference_asset_id)?;
            w.u64(data.kv_snapshot_id)?;
            w.u32(data.max_frames)?;
            w.u32(data.sample_rate)?;
            w.u8(data.language.len() as u8)?;
            w.u8(data.model.len() as u8)?;
            w.u16(data.text.len() as u16)?;
            w.add(data.language.as_bytes())?;
            w.add(data.model.as_bytes())?;
            w.add(data.text.as_bytes())?;
        }
        MessageV2::Cancel { .. } | MessageV2::GetStatus { .. } => {}
        MessageV2::Status { data, .. } => {
            validate_status(&data)?;
            w.u8(data.state as u8)?;
            w.u8(0)?;
            w.u16(data.progress_bps)?;
            w.u16(data.error_code)?;
        }
        MessageV2::Result { data, .. } => {
            validate_result_asset(&data)?;
            w.u64(data.asset_id)?;
            w.u32(data.sample_rate)?;
            w.u8(data.channels)?;
            w.add(&[0; 3])?;
            w.u64(data.frames)?;
            w.add(&data.content_hash)?;
            w.u64(data.seed)?;
            w.u8(data.model.len() as u8)?;
            w.add(data.model.as_bytes())?;
        }
        MessageV2::StreamChunk { data, .. } => {
            data.validate()?;
            let mut chunk_flags = 0u8;
            if data.is_final {
                chunk_flags |= CHUNK_FLAG_FINAL;
            }
            if data.is_speculative_preview {
                chunk_flags |= CHUNK_FLAG_SPECULATIVE_PREVIEW;
            }
            w.u32(data.seq)?;
            w.u32(data.sample_rate)?;
            w.u8(data.channels)?;
            w.u8(data.rvq_depth_used)?;
            w.u8(chunk_flags)?;
            w.u8(0)?;
            w.u32(data.ring_offset)?;
            w.u16(data.pcm_s16le.len() as u16)?;
            w.u16(0)?;
            w.add(data.pcm_s16le)?;
        }
        MessageV2::VoiceBankReady { data, .. } => {
            data.validate()?;
            w.u64(data.snapshot_id)?;
            w.u32(data.rvq_frames)?;
            w.u32(data.kv_pages)?;
            w.u64(data.kv_bytes)?;
            w.u8(data.model_arch)?;
            w.add(&[0; 3])?;
            w.add(&data.content_hash)?;
        }
    }
    Ok(w.at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn round_trip(msg: MessageV2<'_>) {
        let mut buf = vec![0u8; MAX_FRAME_V2];
        let used = encode_v2(msg, &mut buf).unwrap();
        let decoded = decode_v2(&buf[..used]).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn all_v2_messages_round_trip() {
        let pcm_80ms_stereo_48k = vec![0x34u8; 15_360];
        round_trip(MessageV2::Submit {
            job_id: 101,
            data: SubmitV2 {
                operation: OperationV2::StreamSynthesize,
                seed: 42,
                voice_id: 7,
                reference_asset_id: 0,
                kv_snapshot_id: 9001,
                max_frames: 48_000,
                sample_rate: DEFAULT_STREAM_HZ,
                channels: 2,
                rvq_codebooks: 16,
                flags: flags::STREAMING
                    | flags::SPECULATIVE_KLATT_PREVIEW
                    | flags::ZERO_COPY_RING
                    | flags::USE_VOICE_BANK_KV,
                language: "en-US",
                model: "MOSS-TTS-Delay-v1.5",
                text: "Streaming voice synthesis on SexOS.",
            },
        });
        round_trip(MessageV2::Submit {
            job_id: 102,
            data: SubmitV2 {
                operation: OperationV2::CreateVoiceBank,
                seed: 1,
                voice_id: 7,
                reference_asset_id: 55,
                kv_snapshot_id: 0,
                max_frames: 24_000,
                sample_rate: 24_000,
                channels: 1,
                rvq_codebooks: 0, // backend default
                flags: 0,
                language: "en",
                model: "MOSS-TTS-Local-v1.5",
                text: "",
            },
        });
        round_trip(MessageV2::Cancel { job_id: 101 });
        round_trip(MessageV2::GetStatus { job_id: 101 });
        round_trip(MessageV2::Status {
            job_id: 101,
            data: Status {
                state: JobState::Running,
                progress_bps: 4_500,
                error_code: 0,
            },
        });
        round_trip(MessageV2::Result {
            job_id: 101,
            data: ResultAsset {
                asset_id: 88,
                sample_rate: 48_000,
                channels: 2,
                frames: 192_000,
                content_hash: [0xAB; 32],
                seed: 42,
                model: "MOSS-TTS-Delay-v1.5",
            },
        });
        round_trip(MessageV2::StreamChunk {
            job_id: 101,
            data: StreamChunk {
                seq: 0,
                sample_rate: DEFAULT_STREAM_HZ,
                channels: 2,
                rvq_depth_used: 32,
                is_final: false,
                is_speculative_preview: true,
                ring_offset: 0,
                pcm_s16le: &pcm_80ms_stereo_48k,
            },
        });
        round_trip(MessageV2::StreamChunk {
            job_id: 101,
            data: StreamChunk {
                seq: 12,
                sample_rate: DEFAULT_STREAM_HZ,
                channels: 2,
                rvq_depth_used: 8,
                is_final: true,
                is_speculative_preview: false,
                ring_offset: 4096,
                pcm_s16le: &[],
            },
        });
        round_trip(MessageV2::VoiceBankReady {
            job_id: 102,
            data: VoiceBankReady {
                snapshot_id: 9001,
                rvq_frames: 125,
                kv_pages: 64,
                kv_bytes: 262_144,
                model_arch: MODEL_ARCH_MOSS_TTS_LOCAL_V15,
                content_hash: [0x5C; 32],
            },
        });
    }

    #[test]
    fn rejects_invalid_rvq_bounds_and_flags() {
        let mut buf = vec![0u8; MAX_FRAME_V2];
        let base = SubmitV2 {
            operation: OperationV2::StreamSynthesize,
            seed: 0,
            voice_id: 1,
            reference_asset_id: 0,
            kv_snapshot_id: 0,
            max_frames: 100,
            sample_rate: 24_000,
            channels: 1,
            rvq_codebooks: 33, // > MAX_RVQ_CODEBOOKS
            flags: flags::STREAMING,
            language: "en",
            model: "m",
            text: "hi",
        };
        assert_eq!(
            encode_v2(MessageV2::Submit { job_id: 1, data: base }, &mut buf),
            Err(Error::Value)
        );

        let bad_flag = SubmitV2 {
            rvq_codebooks: 16,
            flags: 1 << 15,
            ..base
        };
        assert_eq!(
            encode_v2(MessageV2::Submit { job_id: 1, data: bad_flag }, &mut buf),
            Err(Error::Value)
        );

        let missing_kv = SubmitV2 {
            rvq_codebooks: 16,
            flags: flags::USE_VOICE_BANK_KV,
            kv_snapshot_id: 0,
            ..base
        };
        assert_eq!(
            encode_v2(MessageV2::Submit { job_id: 1, data: missing_kv }, &mut buf),
            Err(Error::Value)
        );

        let bad_chunk_rvq = StreamChunk {
            seq: 0,
            sample_rate: 48_000,
            channels: 1,
            rvq_depth_used: 0,
            is_final: false,
            is_speculative_preview: false,
            ring_offset: 0,
            pcm_s16le: &[0, 0],
        };
        assert_eq!(
            encode_v2(
                MessageV2::StreamChunk { job_id: 1, data: bad_chunk_rvq },
                &mut buf
            ),
            Err(Error::Value)
        );
    }

    #[test]
    fn rejects_misaligned_pcm_chunk() {
        let mut buf = vec![0u8; MAX_FRAME_V2];
        // Stereo PCM16 requires multiples of 4 bytes (2 * channels).
        let misaligned = StreamChunk {
            seq: 1,
            sample_rate: 48_000,
            channels: 2,
            rvq_depth_used: 16,
            is_final: false,
            is_speculative_preview: false,
            ring_offset: 0,
            pcm_s16le: &[0, 1, 2],
        };
        assert_eq!(
            encode_v2(
                MessageV2::StreamChunk { job_id: 5, data: misaligned },
                &mut buf
            ),
            Err(Error::Value)
        );
    }

    #[test]
    fn rejects_bad_magic_version_trailing_and_invalid_utf8() {
        let mut buf = vec![0u8; MAX_FRAME_V2];
        let used = encode_v2(
            MessageV2::Submit {
                job_id: 9,
                data: SubmitV2 {
                    operation: OperationV2::Synthesize,
                    seed: 0,
                    voice_id: 1,
                    reference_asset_id: 0,
                    kv_snapshot_id: 0,
                    max_frames: 100,
                    sample_rate: 24_000,
                    channels: 1,
                    rvq_codebooks: 8,
                    flags: 0,
                    language: "en",
                    model: "m",
                    text: "ok",
                },
            },
            &mut buf,
        )
        .unwrap();

        // Trailing byte
        assert_eq!(decode_v2(&buf[..used + 1]), Err(Error::Trailing));

        // Corrupt UTF-8 in text (last 2 bytes)
        let mut bad_utf8 = buf[..used].to_vec();
        bad_utf8[used - 2] = 0xFF;
        bad_utf8[used - 1] = 0xFE;
        assert_eq!(decode_v2(&bad_utf8), Err(Error::Value));

        // Bad version (v1)
        let mut bad_ver = buf[..used].to_vec();
        bad_ver[4] = 1;
        assert_eq!(decode_v2(&bad_ver), Err(Error::Version));

        // Bad magic
        let mut bad_magic = buf[..used].to_vec();
        bad_magic[0] = b'X';
        assert_eq!(decode_v2(&bad_magic), Err(Error::Magic));

        // Unknown kind
        let mut bad_kind = buf[..used].to_vec();
        bad_kind[5] = 99;
        assert_eq!(decode_v2(&bad_kind), Err(Error::Kind));
    }

    #[test]
    fn rejects_invalid_voice_bank_ready() {
        let mut buf = vec![0u8; MAX_FRAME_V2];
        let bad_arch = VoiceBankReady {
            snapshot_id: 1,
            rvq_frames: 10,
            kv_pages: 4,
            kv_bytes: 16_384,
            model_arch: 9,
            content_hash: [0; 32],
        };
        assert_eq!(
            encode_v2(
                MessageV2::VoiceBankReady { job_id: 1, data: bad_arch },
                &mut buf
            ),
            Err(Error::Value)
        );
    }

    #[test]
    fn rejects_undersized_output_buffer() {
        let mut tiny = [0u8; 8];
        assert_eq!(
            encode_v2(MessageV2::Cancel { job_id: 1 }, &mut tiny),
            Err(Error::TooLong)
        );
    }
}
