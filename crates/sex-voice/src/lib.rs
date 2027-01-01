// SPDX-License-Identifier: GPL-3.0-only
//! A bounded voice-job message contract. Job and asset IDs are data, never authority.
//! A transport must authenticate the caller and enforce access to referenced assets.
#![no_std]

extern crate alloc;

pub mod phoneme_g2p;
pub mod tts_synthesizer;

pub const VERSION: u8 = 1;
pub const MAX_FRAME: usize = 4096;
pub const MAX_TEXT: usize = 3072;
pub const MAX_MODEL: usize = 96;
pub const MAX_LANGUAGE: usize = 24;
const MAGIC: &[u8; 4] = b"SXVC";
const HEADER: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Short, TooLong, Magic, Version, Kind, Value, Trailing }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation { CreateVoice = 1, Synthesize = 2, Continue = 3 }
impl Operation {
    fn parse(n: u8) -> Result<Self, Error> {
        match n { 1 => Ok(Self::CreateVoice), 2 => Ok(Self::Synthesize), 3 => Ok(Self::Continue), _ => Err(Error::Value) }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState { Queued = 1, Running = 2, Complete = 3, Cancelled = 4, Failed = 5 }
impl JobState {
    fn parse(n: u8) -> Result<Self, Error> {
        match n { 1 => Ok(Self::Queued), 2 => Ok(Self::Running), 3 => Ok(Self::Complete), 4 => Ok(Self::Cancelled), 5 => Ok(Self::Failed), _ => Err(Error::Value) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Submit<'a> {
    pub operation: Operation,
    pub seed: u64,
    pub voice_id: u64,
    pub reference_asset_id: u64,
    pub max_frames: u32,
    pub language: &'a str,
    pub model: &'a str,
    pub text: &'a str,
}
impl Submit<'_> {
    fn validate(&self) -> Result<(), Error> {
        if self.language.len() > MAX_LANGUAGE || self.model.len() > MAX_MODEL
            || self.text.len() > MAX_TEXT { return Err(Error::TooLong); }
        if self.model.is_empty() || self.max_frames == 0 { return Err(Error::Value); }
        match self.operation {
            Operation::CreateVoice if self.reference_asset_id == 0 => Err(Error::Value),
            Operation::Synthesize if self.text.is_empty() => Err(Error::Value),
            Operation::Continue if self.text.is_empty() || self.reference_asset_id == 0 => Err(Error::Value),
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status { pub state: JobState, pub progress_bps: u16, pub error_code: u16 }
impl Status {
    fn validate(&self) -> Result<(), Error> {
        if self.progress_bps > 10_000 || (self.state != JobState::Failed && self.error_code != 0) { Err(Error::Value) } else { Ok(()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultAsset<'a> {
    pub asset_id: u64,
    pub sample_rate: u32,
    pub channels: u8,
    pub frames: u64,
    pub content_hash: [u8; 32],
    pub seed: u64,
    pub model: &'a str,
}
impl ResultAsset<'_> {
    fn validate(&self) -> Result<(), Error> {
        if self.model.len() > MAX_MODEL { return Err(Error::TooLong); }
        if self.asset_id == 0 || !(8_000..=192_000).contains(&self.sample_rate)
            || !(1..=8).contains(&self.channels) || self.frames == 0
            || self.model.is_empty() { Err(Error::Value) } else { Ok(()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Message<'a> {
    Submit { job_id: u64, data: Submit<'a> },
    Cancel { job_id: u64 },
    GetStatus { job_id: u64 },
    Status { job_id: u64, data: Status },
    Result { job_id: u64, data: ResultAsset<'a> },
}
impl Message<'_> {
    pub fn job_id(&self) -> u64 {
        match self { Self::Submit { job_id, .. } | Self::Cancel { job_id }
            | Self::GetStatus { job_id } | Self::Status { job_id, .. }
            | Self::Result { job_id, .. } => *job_id }
    }
    fn kind(&self) -> u8 {
        match self { Self::Submit { .. } => 1, Self::Cancel { .. } => 2,
            Self::GetStatus { .. } => 3, Self::Status { .. } => 4, Self::Result { .. } => 5 }
    }
}

#[inline(always)]
fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
#[inline(always)]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
#[inline(always)]
fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if src.len() < n { return Err(Error::Short); }
    let (head, tail) = src.split_at(n);
    *src = tail;
    Ok(head)
}
fn u32_from(src: &mut &[u8]) -> Result<u32, Error> { Ok(read_u32_le(take(src, 4)?)) }
fn u64_from(src: &mut &[u8]) -> Result<u64, Error> { Ok(read_u64_le(take(src, 8)?)) }
fn utf8<'a>(src: &mut &'a [u8], n: usize, max: usize) -> Result<&'a str, Error> {
    if n > max { return Err(Error::TooLong); }
    core::str::from_utf8(take(src, n)?).map_err(|_| Error::Value)
}

/// Decode exactly one frame. Unknown versions, tags and trailing bytes are rejected.
pub fn decode(frame: &[u8]) -> Result<Message<'_>, Error> {
    if frame.len() < HEADER { return Err(Error::Short); }
    if frame.len() > MAX_FRAME { return Err(Error::TooLong); }
    if &frame[..4] != MAGIC { return Err(Error::Magic); }
    if frame[4] != VERSION { return Err(Error::Version); }
    if frame[6] != 0 || frame[7] != 0 { return Err(Error::Value); }
    let job_id = read_u64_le(&frame[8..16]);
    if job_id == 0 { return Err(Error::Value); }
    let mut p = &frame[HEADER..];
    let message = match frame[5] {
        1 => {
            if p.len() >= 36 {
                // Single-slice fast path for all non-truncated Submit frames.
                let (hdr, rest) = p.split_at(36);
                let operation = Operation::parse(hdr[0])?;
                if hdr[1] != 0 || hdr[2] != 0 || hdr[3] != 0 { return Err(Error::Value); }
                let seed = read_u64_le(&hdr[4..12]);
                let voice_id = read_u64_le(&hdr[12..20]);
                let reference_asset_id = read_u64_le(&hdr[20..28]);
                let max_frames = read_u32_le(&hdr[28..32]);
                let language_len = hdr[32] as usize;
                let model_len = hdr[33] as usize;
                let text_len = read_u16_le(&hdr[34..36]) as usize;
                p = rest;
                let language = utf8(&mut p, language_len, MAX_LANGUAGE)?;
                let model = utf8(&mut p, model_len, MAX_MODEL)?;
                let text = utf8(&mut p, text_len, MAX_TEXT)?;
                let data = Submit { operation, seed, voice_id, reference_asset_id, max_frames, language, model, text };
                data.validate()?;
                Message::Submit { job_id, data }
            } else {
                // Truncated Submit: preserve exact field-by-field error precedence.
                let _ = Operation::parse(take(&mut p, 1)?[0])?;
                let reserved = take(&mut p, 3)?;
                if reserved != [0, 0, 0] { return Err(Error::Value); }
                return Err(Error::Short);
            }
        }
        2 => Message::Cancel { job_id },
        3 => Message::GetStatus { job_id },
        4 => {
            if p.len() >= 6 {
                let state = JobState::parse(p[0])?;
                if p[1] != 0 { return Err(Error::Value); }
                let data = Status {
                    state,
                    progress_bps: read_u16_le(&p[2..4]),
                    error_code: read_u16_le(&p[4..6]),
                };
                p = &p[6..];
                data.validate()?;
                Message::Status { job_id, data }
            } else {
                let _ = JobState::parse(take(&mut p, 1)?[0])?;
                if take(&mut p, 1)?[0] != 0 { return Err(Error::Value); }
                return Err(Error::Short);
            }
        }
        5 => {
            if p.len() >= 65 {
                // Single-slice fast path for all non-truncated Result frames.
                let (hdr, rest) = p.split_at(65);
                let asset_id = read_u64_le(&hdr[0..8]);
                let sample_rate = read_u32_le(&hdr[8..12]);
                let channels = hdr[12];
                if hdr[13] != 0 || hdr[14] != 0 || hdr[15] != 0 { return Err(Error::Value); }
                let frames = read_u64_le(&hdr[16..24]);
                let mut content_hash = [0u8; 32];
                content_hash.copy_from_slice(&hdr[24..56]);
                let seed = read_u64_le(&hdr[56..64]);
                let model_len = hdr[64] as usize;
                p = rest;
                let model = utf8(&mut p, model_len, MAX_MODEL)?;
                let data = ResultAsset { asset_id, sample_rate, channels, frames, content_hash, seed, model };
                data.validate()?;
                Message::Result { job_id, data }
            } else {
                let _ = u64_from(&mut p)?;
                let _ = u32_from(&mut p)?;
                let _ = take(&mut p, 1)?;
                let reserved = take(&mut p, 3)?;
                if reserved != [0, 0, 0] { return Err(Error::Value); }
                return Err(Error::Short);
            }
        }
        _ => return Err(Error::Kind),
    };
    if !p.is_empty() { return Err(Error::Trailing); }
    Ok(message)
}

/// Encode one message into caller-owned memory; returns the used prefix length.
pub fn encode(message: Message<'_>, out: &mut [u8]) -> Result<usize, Error> {
    let job_id = message.job_id();
    if job_id == 0 { return Err(Error::Value); }
    if out.len() < HEADER { return Err(Error::TooLong); }

    let total = match message {
        Message::Submit { data, .. } => {
            data.validate()?;
            HEADER + 36 + data.language.len() + data.model.len() + data.text.len()
        }
        Message::Status { data, .. } => {
            data.validate()?;
            HEADER + 6
        }
        Message::Result { data, .. } => {
            data.validate()?;
            HEADER + 65 + data.model.len()
        }
        Message::Cancel { .. } | Message::GetStatus { .. } => HEADER,
    };
    if total > out.len() || total > MAX_FRAME {
        return Err(Error::TooLong);
    }

    let dst = &mut out[..total];
    dst[0..4].copy_from_slice(MAGIC);
    dst[4] = VERSION;
    dst[5] = message.kind();
    dst[6] = 0;
    dst[7] = 0;
    dst[8..16].copy_from_slice(&job_id.to_le_bytes());

    match message {
        Message::Submit { data, .. } => {
            dst[16] = data.operation as u8;
            dst[17..20].copy_from_slice(&[0; 3]);
            dst[20..28].copy_from_slice(&data.seed.to_le_bytes());
            dst[28..36].copy_from_slice(&data.voice_id.to_le_bytes());
            dst[36..44].copy_from_slice(&data.reference_asset_id.to_le_bytes());
            dst[44..48].copy_from_slice(&data.max_frames.to_le_bytes());
            dst[48] = data.language.len() as u8;
            dst[49] = data.model.len() as u8;
            dst[50..52].copy_from_slice(&(data.text.len() as u16).to_le_bytes());
            let mut at = 52;
            let lb = data.language.as_bytes();
            dst[at..at + lb.len()].copy_from_slice(lb);
            at += lb.len();
            let mb = data.model.as_bytes();
            dst[at..at + mb.len()].copy_from_slice(mb);
            at += mb.len();
            let tb = data.text.as_bytes();
            dst[at..at + tb.len()].copy_from_slice(tb);
        }
        Message::Status { data, .. } => {
            dst[16] = data.state as u8;
            dst[17] = 0;
            dst[18..20].copy_from_slice(&data.progress_bps.to_le_bytes());
            dst[20..22].copy_from_slice(&data.error_code.to_le_bytes());
        }
        Message::Result { data, .. } => {
            dst[16..24].copy_from_slice(&data.asset_id.to_le_bytes());
            dst[24..28].copy_from_slice(&data.sample_rate.to_le_bytes());
            dst[28] = data.channels;
            dst[29..32].copy_from_slice(&[0; 3]);
            dst[32..40].copy_from_slice(&data.frames.to_le_bytes());
            dst[40..72].copy_from_slice(&data.content_hash);
            dst[72..80].copy_from_slice(&data.seed.to_le_bytes());
            let mb = data.model.as_bytes();
            dst[80] = mb.len() as u8;
            dst[81..81 + mb.len()].copy_from_slice(mb);
        }
        Message::Cancel { .. } | Message::GetStatus { .. } => {}
    }
    Ok(total)
}

/// File, in a client's own folder, that holds the worker's bearer token (the bridge's
/// `MOSS_VOICE_TOKEN`). Without it, clients send no Authorization header, which a
/// loopback worker started without a token accepts.
pub const TOKEN_FILE: &str = "voice.token";

/// The token in a [`TOKEN_FILE`]'s bytes: surrounding whitespace trimmed, then 1..=256
/// visible ASCII bytes, or `None` (nothing that could end or split a header).
pub fn bearer_token(file: &[u8]) -> Option<&[u8]> {
    let mut start = 0usize;
    let mut end = file.len();
    while start < end && file[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && file[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let len = end - start;
    if len == 0 || len > 256 {
        return None;
    }
    let token = &file[start..end];
    token.iter().all(|&b| (0x21..=0x7e).contains(&b)).then_some(token)
}

#[cfg(test)]
mod tests {
    #[test]
    fn bearer_token_trims_and_refuses_header_breaks() {
        assert_eq!(super::bearer_token(b"  s3cret-token\n"), Some(&b"s3cret-token"[..]));
        assert_eq!(super::bearer_token(b"\n\n"), None);
        assert_eq!(super::bearer_token(b"two words"), None);
        assert_eq!(super::bearer_token(b"a\r\nX-Evil: 1"), None);
        assert_eq!(super::bearer_token(&[b'a'; 257]), None);
        assert!(super::bearer_token(&[b'a'; 256]).is_some());
    }

    use super::*;

    fn round_trip(message: Message<'_>) {
        let mut out = [0; MAX_FRAME];
        let used = encode(message, &mut out).unwrap();
        assert_eq!(decode(&out[..used]).unwrap(), message);
    }

    #[test]
    fn every_message_round_trips() {
        round_trip(Message::Submit { job_id: 42, data: Submit { operation: Operation::Synthesize,
            seed: 7, voice_id: 9, reference_asset_id: 0, max_frames: 48_000,
            language: "en-US", model: "MOSS-TTS-v1.5", text: "Hello, SexOS." } });
        round_trip(Message::Cancel { job_id: 42 });
        round_trip(Message::GetStatus { job_id: 42 });
        round_trip(Message::Status { job_id: 42, data: Status { state: JobState::Running, progress_bps: 5_000, error_code: 0 } });
        round_trip(Message::Result { job_id: 42, data: ResultAsset { asset_id: 25, sample_rate: 48_000,
            channels: 1, frames: 96_000, content_hash: [0x5a; 32], seed: 7, model: "MOSS-TTS-v1.5" } });
    }

    #[test]
    fn rejects_version_trailing_and_invalid_asset() {
        let mut out = [0; MAX_FRAME];
        let n = encode(Message::Cancel { job_id: 1 }, &mut out).unwrap();
        out[4] = 2;
        assert_eq!(decode(&out[..n]), Err(Error::Version));
        out[4] = VERSION;
        assert_eq!(decode(&out[..n + 1]), Err(Error::Trailing));
        assert_eq!(encode(Message::Result { job_id: 1, data: ResultAsset { asset_id: 0,
            sample_rate: 48_000, channels: 1, frames: 1, content_hash: [0; 32], seed: 1,
            model: "m" } }, &mut out), Err(Error::Value));
    }

    #[test]
    fn bounded_text_and_continuation_reference_are_required() {
        let text = [b'x'; MAX_TEXT + 1];
        let too_long = core::str::from_utf8(&text).unwrap();
        let data = Submit { operation: Operation::Synthesize, seed: 0, voice_id: 1,
            reference_asset_id: 0, max_frames: 10, language: "en", model: "m", text: too_long };
        let mut out = [0; MAX_FRAME];
        assert_eq!(encode(Message::Submit { job_id: 1, data }, &mut out), Err(Error::TooLong));
        let missing_reference = Submit { operation: Operation::Continue, text: "hello", voice_id: 0, ..data };
        assert_eq!(encode(Message::Submit { job_id: 1, data: missing_reference }, &mut out), Err(Error::Value));
    }
}
