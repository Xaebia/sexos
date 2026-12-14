// SPDX-License-Identifier: GPL-3.0-only
//! Native Spindle `soma` command parser, `SXP9` control request/response codec,
//! and structured value/text formatters for `servers/soma`.
//!
//! Supported commands:
//! - `soma status`
//! - `soma epochs`
//! - `soma flip <id>`
//! - `soma rollback`
//! - `soma ask [--craft <id>] [--max-tokens <n>] <prompt>`

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::value::{Record, Value};

/// 4-byte wire magic for SexOS X9 (`SXP9`) control frames.
pub const SXP9_MAGIC: [u8; 4] = *b"SXP9";
/// Current `SXP9` wire protocol version.
pub const SXP9_VERSION: u16 = 1;
/// `SXP9` logical channel ID reserved for `servers/soma` control IPC (`"SM"`).
pub const SXP9_CHANNEL_SOMA: u16 = 0x534D;
/// Canonical target service path for SOMA daemon requests.
pub const SOMA_SERVICE_TARGET: &str = "servers/soma";
/// Canonical local `SXP9` endpoint URI for `servers/soma`.
pub const SOMA_SXP9_ENDPOINT: &str = "sxp9://localhost/servers/soma";
/// Default token limit for `soma ask` inference requests.
pub const DEFAULT_ASK_MAX_TOKENS: u32 = 512;

/// Parsed native Spindle `soma` command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SomaCommand {
    /// `soma status` — query active base model, epoch, PKU seal, thermal & cluster state.
    Status,
    /// `soma epochs` — list verified `.craft` epochs in the daemon table.
    Epochs,
    /// `soma flip <id>` — verify and atomically flip the active `.craft` epoch.
    Flip { epoch_id: u64 },
    /// `soma rollback` — roll back to the previous verified `.craft` epoch.
    Rollback,
    /// `soma ask <prompt>` — run local inference through `servers/soma`.
    Ask {
        prompt: String,
        craft_id: Option<String>,
        max_tokens: u32,
    },
}

/// Errors produced while parsing a `soma ...` Spindle command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SomaParseError {
    NotSomaCommand,
    MissingSubcommand,
    UnknownSubcommand(String),
    UnclosedQuote,
    MissingEpochId,
    InvalidEpochId(String),
    MissingPrompt,
    MissingFlagValue(String),
    InvalidFlagValue { flag: String, value: String },
    UnknownFlag(String),
    UnexpectedArguments(String),
}

impl fmt::Display for SomaParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSomaCommand => f.write_str("command does not start with `soma`"),
            Self::MissingSubcommand => {
                f.write_str("missing `soma` subcommand (expected status, epochs, flip, rollback, or ask)")
            }
            Self::UnknownSubcommand(sub) => {
                write!(f, "unknown `soma` subcommand `{sub}` (expected status, epochs, flip, rollback, or ask)")
            }
            Self::UnclosedQuote => f.write_str("unclosed quote in `soma` command"),
            Self::MissingEpochId => f.write_str("`soma flip` requires an epoch `<id>`"),
            Self::InvalidEpochId(raw) => write!(f, "invalid epoch id `{raw}`"),
            Self::MissingPrompt => f.write_str("`soma ask` requires a `<prompt>`"),
            Self::MissingFlagValue(flag) => write!(f, "flag `{flag}` requires a value"),
            Self::InvalidFlagValue { flag, value } => {
                write!(f, "invalid value `{value}` for flag `{flag}`")
            }
            Self::UnknownFlag(flag) => write!(f, "unknown flag `{flag}`"),
            Self::UnexpectedArguments(arg) => write!(f, "unexpected argument `{arg}`"),
        }
    }
}

/// Returns `true` if `line` begins with the `soma` command word.
pub fn is_soma_invocation(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed == "soma"
        || trimmed
            .strip_prefix("soma")
            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

/// Returns subcommand completion candidates for `soma <prefix>`.
pub fn soma_subcommand_completions(prefix: &str) -> Vec<&'static str> {
    const SUBCOMMANDS: &[&str] = &["status", "epochs", "flip", "rollback", "ask"];
    let p = prefix.trim_start();
    SUBCOMMANDS
        .iter()
        .copied()
        .filter(|sub| sub.starts_with(p))
        .collect()
}

/// Tokenizes a shell command line respecting `'single'` and `"double"` quotes.
fn tokenize_command(line: &str) -> Result<Vec<String>, SomaParseError> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut escape = false;

    for ch in line.chars() {
        if escape {
            current.push(ch);
            escape = false;
            in_token = true;
            continue;
        }
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
                in_token = true;
            }
            Some('"') => {
                if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    quote = None;
                } else {
                    current.push(ch);
                }
                in_token = true;
            }
            None => {
                if ch == '\\' {
                    escape = true;
                    in_token = true;
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_token = true;
                } else if ch.is_whitespace() {
                    if in_token {
                        tokens.push(core::mem::take(&mut current));
                        in_token = false;
                    }
                } else {
                    current.push(ch);
                    in_token = true;
                }
            }
            _ => unreachable!(),
        }
    }

    if escape || quote.is_some() {
        return Err(SomaParseError::UnclosedQuote);
    }
    if in_token {
        tokens.push(current);
    }
    Ok(tokens)
}

fn parse_epoch_id(raw: &str) -> Result<u64, SomaParseError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(SomaParseError::InvalidEpochId(raw.to_string()));
    }
    let stripped = s
        .strip_prefix('#')
        .or_else(|| s.strip_prefix("epoch-"))
        .unwrap_or(s);
    if let Some(hex) = stripped.strip_prefix("0x").or_else(|| stripped.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| SomaParseError::InvalidEpochId(raw.to_string()))
    } else {
        stripped
            .parse::<u64>()
            .map_err(|_| SomaParseError::InvalidEpochId(raw.to_string()))
    }
}

/// Parses a Spindle `soma status | epochs | flip <id> | rollback | ask <prompt>` line.
pub fn parse_soma_command(line: &str) -> Result<SomaCommand, SomaParseError> {
    let tokens = tokenize_command(line)?;
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    parse_soma_tokens(&refs)
}

/// Parses pre-split argv tokens starting with `"soma"`.
pub fn parse_soma_tokens(tokens: &[&str]) -> Result<SomaCommand, SomaParseError> {
    let Some((&head, rest)) = tokens.split_first() else {
        return Err(SomaParseError::NotSomaCommand);
    };
    if head != "soma" {
        return Err(SomaParseError::NotSomaCommand);
    }
    let Some((&sub, args)) = rest.split_first() else {
        return Err(SomaParseError::MissingSubcommand);
    };

    match sub {
        "status" => {
            if let Some(extra) = args.first() {
                return Err(SomaParseError::UnexpectedArguments((*extra).to_string()));
            }
            Ok(SomaCommand::Status)
        }
        "epochs" => {
            if let Some(extra) = args.first() {
                return Err(SomaParseError::UnexpectedArguments((*extra).to_string()));
            }
            Ok(SomaCommand::Epochs)
        }
        "flip" => {
            let Some(&raw_id) = args.first() else {
                return Err(SomaParseError::MissingEpochId);
            };
            if let Some(extra) = args.get(1) {
                return Err(SomaParseError::UnexpectedArguments((*extra).to_string()));
            }
            let epoch_id = parse_epoch_id(raw_id)?;
            Ok(SomaCommand::Flip { epoch_id })
        }
        "rollback" => {
            if let Some(extra) = args.first() {
                return Err(SomaParseError::UnexpectedArguments((*extra).to_string()));
            }
            Ok(SomaCommand::Rollback)
        }
        "ask" => parse_ask_args(args),
        other => Err(SomaParseError::UnknownSubcommand(other.to_string())),
    }
}

fn parse_ask_args(args: &[&str]) -> Result<SomaCommand, SomaParseError> {
    let mut craft_id: Option<String> = None;
    let mut max_tokens: u32 = DEFAULT_ASK_MAX_TOKENS;
    let mut prompt_parts: Vec<&str> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let tok = args[i];
        if tok == "--" {
            prompt_parts.extend_from_slice(&args[i + 1..]);
            break;
        }
        if tok == "--craft" || tok == "-c" {
            let Some(&val) = args.get(i + 1) else {
                return Err(SomaParseError::MissingFlagValue(tok.to_string()));
            };
            if val.is_empty() {
                return Err(SomaParseError::InvalidFlagValue {
                    flag: tok.to_string(),
                    value: val.to_string(),
                });
            }
            craft_id = Some(val.to_string());
            i += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--craft=") {
            if val.is_empty() {
                return Err(SomaParseError::InvalidFlagValue {
                    flag: String::from("--craft"),
                    value: val.to_string(),
                });
            }
            craft_id = Some(val.to_string());
            i += 1;
            continue;
        }
        if tok == "--max-tokens" || tok == "-n" {
            let Some(&val) = args.get(i + 1) else {
                return Err(SomaParseError::MissingFlagValue(tok.to_string()));
            };
            let parsed = val.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(|| {
                SomaParseError::InvalidFlagValue {
                    flag: tok.to_string(),
                    value: val.to_string(),
                }
            })?;
            max_tokens = parsed;
            i += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--max-tokens=") {
            let parsed = val.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(|| {
                SomaParseError::InvalidFlagValue {
                    flag: String::from("--max-tokens"),
                    value: val.to_string(),
                }
            })?;
            max_tokens = parsed;
            i += 1;
            continue;
        }
        if tok.starts_with('-') && tok != "-" {
            return Err(SomaParseError::UnknownFlag(tok.to_string()));
        }
        prompt_parts.push(tok);
        i += 1;
    }

    let prompt = prompt_parts.join(" ");
    if prompt.trim().is_empty() {
        return Err(SomaParseError::MissingPrompt);
    }

    Ok(SomaCommand::Ask {
        prompt,
        craft_id,
        max_tokens,
    })
}

impl SomaCommand {
    /// Emits a typed `SXP9` control request addressed to `servers/soma`.
    pub fn into_sxp9_request(&self, request_id: u64) -> Sxp9ControlRequest {
        let op = match self {
            Self::Status => Sxp9SomaOp::EpochStatus {
                include_epochs: false,
            },
            Self::Epochs => Sxp9SomaOp::EpochStatus {
                include_epochs: true,
            },
            Self::Flip { epoch_id } => Sxp9SomaOp::VerifyAndFlip {
                target_epoch_id: *epoch_id,
            },
            Self::Rollback => Sxp9SomaOp::Rollback,
            Self::Ask {
                prompt,
                craft_id,
                max_tokens,
            } => Sxp9SomaOp::Infer {
                prompt: prompt.clone(),
                craft_id: craft_id.clone(),
                max_tokens: *max_tokens,
            },
        };
        Sxp9ControlRequest {
            request_id,
            target: String::from(SOMA_SERVICE_TARGET),
            endpoint: String::from(SOMA_SXP9_ENDPOINT),
            op,
        }
    }
}

/// Typed `SXP9` control operations accepted by `servers/soma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sxp9SomaOp {
    EpochStatus {
        include_epochs: bool,
    },
    VerifyAndFlip {
        target_epoch_id: u64,
    },
    Rollback,
    Infer {
        prompt: String,
        craft_id: Option<String>,
        max_tokens: u32,
    },
}

impl Sxp9SomaOp {
    const fn opcode(&self) -> u8 {
        match self {
            Self::EpochStatus { .. } => 0x01,
            Self::VerifyAndFlip { .. } => 0x02,
            Self::Rollback => 0x03,
            Self::Infer { .. } => 0x04,
        }
    }

    pub const fn name(&self) -> &'static str {
        match self {
            Self::EpochStatus {
                include_epochs: false,
            } => "EpochStatus",
            Self::EpochStatus {
                include_epochs: true,
            } => "EpochList",
            Self::VerifyAndFlip { .. } => "VerifyAndFlip",
            Self::Rollback => "Rollback",
            Self::Infer { .. } => "Infer",
        }
    }
}

/// Typed `SXP9` control request emitted by Spindle toward `servers/soma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sxp9ControlRequest {
    pub request_id: u64,
    pub target: String,
    pub endpoint: String,
    pub op: Sxp9SomaOp,
}

/// Status snapshot returned by `servers/soma` for `soma status`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaDaemonStatus {
    pub base_model: String,
    pub active_epoch_id: u64,
    pub staged_epoch_id: Option<u64>,
    pub active_crafts: Vec<String>,
    pub pku_sealed: bool,
    pub thermal_budget_ok: bool,
    pub cluster_peers_online: u16,
    pub uptime_secs: u64,
}

/// One epoch entry returned by `servers/soma` for `soma epochs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaEpochRow {
    pub epoch_id: u64,
    pub label: String,
    pub craft_hash: String,
    pub active: bool,
    pub verified: bool,
    pub receipt_id: String,
    pub created_unix_s: u64,
}

/// Outcome returned by `servers/soma` for `soma flip <id>` or `soma rollback`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaEpochSwitch {
    pub previous_epoch_id: u64,
    pub active_epoch_id: u64,
    pub receipt_id: String,
    pub verified: bool,
}

/// Inference output returned by `servers/soma` for `soma ask <prompt>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaInferenceAnswer {
    pub epoch_id: u64,
    pub model: String,
    pub crafts_used: Vec<String>,
    pub tokens_generated: u32,
    pub latency_ms: u32,
    pub text: String,
}

/// Typed response payload returned by `servers/soma` over `SXP9`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sxp9ResponsePayload {
    Status(SomaDaemonStatus),
    Epochs(Vec<SomaEpochRow>),
    Flipped(SomaEpochSwitch),
    RolledBack(SomaEpochSwitch),
    Answer(SomaInferenceAnswer),
    Error { code: u16, message: String },
}

impl Sxp9ResponsePayload {
    const fn opcode(&self) -> u8 {
        match self {
            Self::Status(_) => 0x81,
            Self::Epochs(_) => 0x82,
            Self::Flipped(_) => 0x83,
            Self::RolledBack(_) => 0x84,
            Self::Answer(_) => 0x85,
            Self::Error { .. } => 0xFF,
        }
    }
}

/// Framed `SXP9` response envelope from `servers/soma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sxp9ControlResponse {
    pub request_id: u64,
    pub payload: Sxp9ResponsePayload,
}

/// Wire encoding/decoding errors for `SXP9` SOMA control frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sxp9SomaWireError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u16),
    UnexpectedChannel(u16),
    ChecksumMismatch { expected: u32, actual: u32 },
    UnknownOpcode(u8),
    TruncatedPayload,
    TrailingBytes,
    InvalidUtf8,
}

impl fmt::Display for Sxp9SomaWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => f.write_str("SXP9 frame is shorter than minimum header + CRC"),
            Self::InvalidMagic => f.write_str("invalid SXP9 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SXP9 version {v}"),
            Self::UnexpectedChannel(ch) => write!(f, "unexpected SXP9 channel 0x{ch:04x}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "SXP9 CRC32 mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})")
            }
            Self::UnknownOpcode(op) => write!(f, "unknown SXP9 SOMA opcode 0x{op:02x}"),
            Self::TruncatedPayload => f.write_str("truncated SXP9 payload"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes in SXP9 frame"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 string in SXP9 payload"),
        }
    }
}

/// Standard IEEE 802.3 CRC-32 (tableless bitwise, `#![no_std]` + safe).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u32::MAX as usize) as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&bytes[..len as usize]);
}

fn push_opt_str(buf: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            buf.push(1);
            push_str(buf, v);
        }
        None => buf.push(0),
    }
}

fn push_str_list(buf: &mut Vec<u8>, items: &[String]) {
    let count = items.len().min(u16::MAX as usize) as u16;
    buf.extend_from_slice(&count.to_le_bytes());
    for item in items.iter().take(count as usize) {
        push_str(buf, item);
    }
}

fn read_bytes<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], Sxp9SomaWireError> {
    let end = pos
        .checked_add(n)
        .ok_or(Sxp9SomaWireError::TruncatedPayload)?;
    if end > data.len() {
        return Err(Sxp9SomaWireError::TruncatedPayload);
    }
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8, Sxp9SomaWireError> {
    Ok(read_bytes(data, pos, 1)?[0])
}

fn read_bool(data: &[u8], pos: &mut usize) -> Result<bool, Sxp9SomaWireError> {
    Ok(read_u8(data, pos)? != 0)
}

fn read_u16(data: &[u8], pos: &mut usize) -> Result<u16, Sxp9SomaWireError> {
    let b = read_bytes(data, pos, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, Sxp9SomaWireError> {
    let b = read_bytes(data, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64, Sxp9SomaWireError> {
    let b = read_bytes(data, pos, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, Sxp9SomaWireError> {
    let len = read_u32(data, pos)? as usize;
    let b = read_bytes(data, pos, len)?;
    let s = core::str::from_utf8(b).map_err(|_| Sxp9SomaWireError::InvalidUtf8)?;
    Ok(s.to_string())
}

fn read_opt_str(data: &[u8], pos: &mut usize) -> Result<Option<String>, Sxp9SomaWireError> {
    if read_u8(data, pos)? == 0 {
        Ok(None)
    } else {
        Ok(Some(read_str(data, pos)?))
    }
}

fn read_str_list(data: &[u8], pos: &mut usize) -> Result<Vec<String>, Sxp9SomaWireError> {
    let count = read_u16(data, pos)? as usize;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(read_str(data, pos)?);
    }
    Ok(out)
}

fn verify_envelope<'a>(bytes: &'a [u8]) -> Result<(&'a [u8], u64, u8, usize), Sxp9SomaWireError> {
    // Header: 4 magic + 2 version + 2 channel + 8 request_id + 1 opcode = 17 bytes; + 4 CRC = 21 bytes.
    if bytes.len() < 21 {
        return Err(Sxp9SomaWireError::TooShort);
    }
    let body = &bytes[..bytes.len() - 4];
    let crc_bytes = &bytes[bytes.len() - 4..];
    let expected = u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
    let actual = crc32_ieee(body);
    if expected != actual {
        return Err(Sxp9SomaWireError::ChecksumMismatch { expected, actual });
    }

    let mut pos = 0usize;
    let magic = read_bytes(body, &mut pos, 4)?;
    if magic != SXP9_MAGIC {
        return Err(Sxp9SomaWireError::InvalidMagic);
    }
    let version = read_u16(body, &mut pos)?;
    if version != SXP9_VERSION {
        return Err(Sxp9SomaWireError::UnsupportedVersion(version));
    }
    let channel = read_u16(body, &mut pos)?;
    if channel != SXP9_CHANNEL_SOMA {
        return Err(Sxp9SomaWireError::UnexpectedChannel(channel));
    }
    let request_id = read_u64(body, &mut pos)?;
    let opcode = read_u8(body, &mut pos)?;
    Ok((body, request_id, opcode, pos))
}

fn begin_envelope(request_id: u64, opcode: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&SXP9_MAGIC);
    buf.extend_from_slice(&SXP9_VERSION.to_le_bytes());
    buf.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    buf.extend_from_slice(&request_id.to_le_bytes());
    buf.push(opcode);
    buf
}

fn finish_envelope(mut buf: Vec<u8>) -> Vec<u8> {
    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

impl Sxp9ControlRequest {
    /// Encodes the request into a CRC32-protected `SXP9` binary frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = begin_envelope(self.request_id, self.op.opcode());
        push_str(&mut buf, &self.target);
        push_str(&mut buf, &self.endpoint);
        match &self.op {
            Sxp9SomaOp::EpochStatus { include_epochs } => {
                buf.push(u8::from(*include_epochs));
            }
            Sxp9SomaOp::VerifyAndFlip { target_epoch_id } => {
                buf.extend_from_slice(&target_epoch_id.to_le_bytes());
            }
            Sxp9SomaOp::Rollback => {}
            Sxp9SomaOp::Infer {
                prompt,
                craft_id,
                max_tokens,
            } => {
                push_str(&mut buf, prompt);
                push_opt_str(&mut buf, craft_id.as_deref());
                buf.extend_from_slice(&max_tokens.to_le_bytes());
            }
        }
        finish_envelope(buf)
    }

    /// Decodes and validates an `SXP9` request frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, Sxp9SomaWireError> {
        let (body, request_id, opcode, mut pos) = verify_envelope(bytes)?;
        let target = read_str(body, &mut pos)?;
        let endpoint = read_str(body, &mut pos)?;
        let op = match opcode {
            0x01 => Sxp9SomaOp::EpochStatus {
                include_epochs: read_bool(body, &mut pos)?,
            },
            0x02 => Sxp9SomaOp::VerifyAndFlip {
                target_epoch_id: read_u64(body, &mut pos)?,
            },
            0x03 => Sxp9SomaOp::Rollback,
            0x04 => Sxp9SomaOp::Infer {
                prompt: read_str(body, &mut pos)?,
                craft_id: read_opt_str(body, &mut pos)?,
                max_tokens: read_u32(body, &mut pos)?,
            },
            other => return Err(Sxp9SomaWireError::UnknownOpcode(other)),
        };
        if pos != body.len() {
            return Err(Sxp9SomaWireError::TrailingBytes);
        }
        Ok(Self {
            request_id,
            target,
            endpoint,
            op,
        })
    }
}

impl Sxp9ControlResponse {
    /// Encodes the response into a CRC32-protected `SXP9` binary frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = begin_envelope(self.request_id, self.payload.opcode());
        match &self.payload {
            Sxp9ResponsePayload::Status(s) => {
                push_str(&mut buf, &s.base_model);
                buf.extend_from_slice(&s.active_epoch_id.to_le_bytes());
                match s.staged_epoch_id {
                    Some(id) => {
                        buf.push(1);
                        buf.extend_from_slice(&id.to_le_bytes());
                    }
                    None => buf.push(0),
                }
                push_str_list(&mut buf, &s.active_crafts);
                buf.push(u8::from(s.pku_sealed));
                buf.push(u8::from(s.thermal_budget_ok));
                buf.extend_from_slice(&s.cluster_peers_online.to_le_bytes());
                buf.extend_from_slice(&s.uptime_secs.to_le_bytes());
            }
            Sxp9ResponsePayload::Epochs(rows) => {
                let count = rows.len().min(u16::MAX as usize) as u16;
                buf.extend_from_slice(&count.to_le_bytes());
                for row in rows.iter().take(count as usize) {
                    buf.extend_from_slice(&row.epoch_id.to_le_bytes());
                    push_str(&mut buf, &row.label);
                    push_str(&mut buf, &row.craft_hash);
                    buf.push(u8::from(row.active));
                    buf.push(u8::from(row.verified));
                    push_str(&mut buf, &row.receipt_id);
                    buf.extend_from_slice(&row.created_unix_s.to_le_bytes());
                }
            }
            Sxp9ResponsePayload::Flipped(sw) | Sxp9ResponsePayload::RolledBack(sw) => {
                buf.extend_from_slice(&sw.previous_epoch_id.to_le_bytes());
                buf.extend_from_slice(&sw.active_epoch_id.to_le_bytes());
                push_str(&mut buf, &sw.receipt_id);
                buf.push(u8::from(sw.verified));
            }
            Sxp9ResponsePayload::Answer(ans) => {
                buf.extend_from_slice(&ans.epoch_id.to_le_bytes());
                push_str(&mut buf, &ans.model);
                push_str_list(&mut buf, &ans.crafts_used);
                buf.extend_from_slice(&ans.tokens_generated.to_le_bytes());
                buf.extend_from_slice(&ans.latency_ms.to_le_bytes());
                push_str(&mut buf, &ans.text);
            }
            Sxp9ResponsePayload::Error { code, message } => {
                buf.extend_from_slice(&code.to_le_bytes());
                push_str(&mut buf, message);
            }
        }
        finish_envelope(buf)
    }

    /// Decodes and validates an `SXP9` response frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, Sxp9SomaWireError> {
        let (body, request_id, opcode, mut pos) = verify_envelope(bytes)?;
        let payload = match opcode {
            0x81 => {
                let base_model = read_str(body, &mut pos)?;
                let active_epoch_id = read_u64(body, &mut pos)?;
                let staged_epoch_id = if read_u8(body, &mut pos)? != 0 {
                    Some(read_u64(body, &mut pos)?)
                } else {
                    None
                };
                let active_crafts = read_str_list(body, &mut pos)?;
                let pku_sealed = read_bool(body, &mut pos)?;
                let thermal_budget_ok = read_bool(body, &mut pos)?;
                let cluster_peers_online = read_u16(body, &mut pos)?;
                let uptime_secs = read_u64(body, &mut pos)?;
                Sxp9ResponsePayload::Status(SomaDaemonStatus {
                    base_model,
                    active_epoch_id,
                    staged_epoch_id,
                    active_crafts,
                    pku_sealed,
                    thermal_budget_ok,
                    cluster_peers_online,
                    uptime_secs,
                })
            }
            0x82 => {
                let count = read_u16(body, &mut pos)? as usize;
                let mut rows = Vec::with_capacity(count.min(256));
                for _ in 0..count {
                    rows.push(SomaEpochRow {
                        epoch_id: read_u64(body, &mut pos)?,
                        label: read_str(body, &mut pos)?,
                        craft_hash: read_str(body, &mut pos)?,
                        active: read_bool(body, &mut pos)?,
                        verified: read_bool(body, &mut pos)?,
                        receipt_id: read_str(body, &mut pos)?,
                        created_unix_s: read_u64(body, &mut pos)?,
                    });
                }
                Sxp9ResponsePayload::Epochs(rows)
            }
            0x83 | 0x84 => {
                let sw = SomaEpochSwitch {
                    previous_epoch_id: read_u64(body, &mut pos)?,
                    active_epoch_id: read_u64(body, &mut pos)?,
                    receipt_id: read_str(body, &mut pos)?,
                    verified: read_bool(body, &mut pos)?,
                };
                if opcode == 0x83 {
                    Sxp9ResponsePayload::Flipped(sw)
                } else {
                    Sxp9ResponsePayload::RolledBack(sw)
                }
            }
            0x85 => Sxp9ResponsePayload::Answer(SomaInferenceAnswer {
                epoch_id: read_u64(body, &mut pos)?,
                model: read_str(body, &mut pos)?,
                crafts_used: read_str_list(body, &mut pos)?,
                tokens_generated: read_u32(body, &mut pos)?,
                latency_ms: read_u32(body, &mut pos)?,
                text: read_str(body, &mut pos)?,
            }),
            0xFF => Sxp9ResponsePayload::Error {
                code: read_u16(body, &mut pos)?,
                message: read_str(body, &mut pos)?,
            },
            other => return Err(Sxp9SomaWireError::UnknownOpcode(other)),
        };
        if pos != body.len() {
            return Err(Sxp9SomaWireError::TrailingBytes);
        }
        Ok(Self {
            request_id,
            payload,
        })
    }
}

/// Converts a typed `Sxp9ControlRequest` into a structured Spindle [`Value::Record`].
pub fn format_request_value(req: &Sxp9ControlRequest) -> Value {
    let mut rec = Record::new()
        .with("request_id", Value::Int(req.request_id as i64))
        .with("target", Value::String(req.target.clone()))
        .with("endpoint", Value::String(req.endpoint.clone()))
        .with("op", Value::String(req.op.name().to_string()));

    match &req.op {
        Sxp9SomaOp::EpochStatus { include_epochs } => {
            rec.insert("include_epochs", Value::Bool(*include_epochs));
        }
        Sxp9SomaOp::VerifyAndFlip { target_epoch_id } => {
            rec.insert("target_epoch_id", Value::Int(*target_epoch_id as i64));
        }
        Sxp9SomaOp::Rollback => {}
        Sxp9SomaOp::Infer {
            prompt,
            craft_id,
            max_tokens,
        } => {
            rec.insert("prompt", Value::String(prompt.clone()));
            rec.insert(
                "craft_id",
                match craft_id {
                    Some(c) => Value::String(c.clone()),
                    None => Value::Nothing,
                },
            );
            rec.insert("max_tokens", Value::Int(*max_tokens as i64));
        }
    }
    Value::Record(rec)
}

/// Converts an `Sxp9ControlResponse` into a structured Spindle [`Value`] suitable for pipes.
pub fn format_response_value(resp: &Sxp9ControlResponse) -> Value {
    match &resp.payload {
        Sxp9ResponsePayload::Status(s) => Value::Record(
            Record::new()
                .with("base_model", Value::String(s.base_model.clone()))
                .with("active_epoch", Value::Int(s.active_epoch_id as i64))
                .with(
                    "staged_epoch",
                    s.staged_epoch_id
                        .map(|id| Value::Int(id as i64))
                        .unwrap_or(Value::Nothing),
                )
                .with(
                    "crafts",
                    Value::List(
                        s.active_crafts
                            .iter()
                            .cloned()
                            .map(Value::String)
                            .collect(),
                    ),
                )
                .with("pku_sealed", Value::Bool(s.pku_sealed))
                .with("thermal_ok", Value::Bool(s.thermal_budget_ok))
                .with("cluster_peers", Value::Int(s.cluster_peers_online as i64))
                .with("uptime_secs", Value::Int(s.uptime_secs as i64)),
        ),
        Sxp9ResponsePayload::Epochs(rows) => Value::List(
            rows.iter()
                .map(|row| {
                    Value::Record(
                        Record::new()
                            .with("epoch", Value::Int(row.epoch_id as i64))
                            .with("label", Value::String(row.label.clone()))
                            .with("craft_hash", Value::String(row.craft_hash.clone()))
                            .with("active", Value::Bool(row.active))
                            .with("verified", Value::Bool(row.verified))
                            .with("receipt_id", Value::String(row.receipt_id.clone()))
                            .with("created_unix_s", Value::Date(row.created_unix_s as i64)),
                    )
                })
                .collect(),
        ),
        Sxp9ResponsePayload::Flipped(sw) => Value::Record(
            Record::new()
                .with("action", Value::String(String::from("flip")))
                .with("previous_epoch", Value::Int(sw.previous_epoch_id as i64))
                .with("active_epoch", Value::Int(sw.active_epoch_id as i64))
                .with("receipt_id", Value::String(sw.receipt_id.clone()))
                .with("verified", Value::Bool(sw.verified)),
        ),
        Sxp9ResponsePayload::RolledBack(sw) => Value::Record(
            Record::new()
                .with("action", Value::String(String::from("rollback")))
                .with("previous_epoch", Value::Int(sw.previous_epoch_id as i64))
                .with("active_epoch", Value::Int(sw.active_epoch_id as i64))
                .with("receipt_id", Value::String(sw.receipt_id.clone()))
                .with("verified", Value::Bool(sw.verified)),
        ),
        Sxp9ResponsePayload::Answer(ans) => Value::Record(
            Record::new()
                .with("epoch", Value::Int(ans.epoch_id as i64))
                .with("model", Value::String(ans.model.clone()))
                .with(
                    "crafts",
                    Value::List(ans.crafts_used.iter().cloned().map(Value::String).collect()),
                )
                .with("tokens", Value::Int(ans.tokens_generated as i64))
                .with("latency_ms", Value::Int(ans.latency_ms as i64))
                .with("text", Value::String(ans.text.clone())),
        ),
        Sxp9ResponsePayload::Error { code, message } => Value::Record(
            Record::new()
                .with("ok", Value::Bool(false))
                .with("code", Value::Int(*code as i64))
                .with("message", Value::String(message.clone())),
        ),
    }
}

/// Formats an `Sxp9ControlResponse` into human-readable Spindle terminal text.
pub fn format_response_text(resp: &Sxp9ControlResponse) -> String {
    match &resp.payload {
        Sxp9ResponsePayload::Status(s) => {
            let staged = match s.staged_epoch_id {
                Some(id) => format!("epoch #{id}"),
                None => String::from("none"),
            };
            let crafts = if s.active_crafts.is_empty() {
                String::from("(none)")
            } else {
                s.active_crafts.join(", ")
            };
            format!(
                "SOMA Daemon ({SOMA_SERVICE_TARGET})\n  base_model   : {}\n  active_epoch : #{}\n  staged_epoch : {}\n  crafts       : {}\n  pku_sealed   : {}\n  thermal_ok   : {}\n  cluster_peers: {}\n  uptime       : {}s\n",
                s.base_model,
                s.active_epoch_id,
                staged,
                crafts,
                if s.pku_sealed { "yes (WD=1)" } else { "no" },
                if s.thermal_budget_ok { "within budget" } else { "throttled" },
                s.cluster_peers_online,
                s.uptime_secs,
            )
        }
        Sxp9ResponsePayload::Epochs(rows) => {
            if rows.is_empty() {
                return String::from("No SOMA epochs recorded.\n");
            }
            let mut out = String::from("EPOCH  ACTIVE  VERIFIED  LABEL                CRAFT HASH\n");
            for r in rows {
                let active_mark = if r.active { "*" } else { "-" };
                let ver_mark = if r.verified { "pass" } else { "fail" };
                let short_hash: String = r.craft_hash.chars().take(18).collect();
                out.push_str(&format!(
                    "#{:<5} {:<7} {:<9} {:<20} {}\n",
                    r.epoch_id, active_mark, ver_mark, r.label, short_hash
                ));
            }
            out
        }
        Sxp9ResponsePayload::Flipped(sw) => format!(
            "SOMA epoch flipped: #{} -> #{} (receipt: {}, verified: {})\n",
            sw.previous_epoch_id, sw.active_epoch_id, sw.receipt_id, sw.verified
        ),
        Sxp9ResponsePayload::RolledBack(sw) => format!(
            "SOMA epoch rolled back: #{} -> #{} (receipt: {}, verified: {})\n",
            sw.previous_epoch_id, sw.active_epoch_id, sw.receipt_id, sw.verified
        ),
        Sxp9ResponsePayload::Answer(ans) => {
            let crafts = if ans.crafts_used.is_empty() {
                String::from("base")
            } else {
                ans.crafts_used.join(", ")
            };
            format!(
                "{}\n\n[soma epoch #{} | {} | crafts: {} | {} tok in {} ms]\n",
                ans.text, ans.epoch_id, ans.model, crafts, ans.tokens_generated, ans.latency_ms
            )
        }
        Sxp9ResponsePayload::Error { code, message } => {
            format!("soma error ({code}): {message}\n")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn parses_all_soma_subcommands_and_emits_typed_sxp9_requests() {
        assert_eq!(parse_soma_command("soma status"), Ok(SomaCommand::Status));
        assert_eq!(parse_soma_command("soma epochs"), Ok(SomaCommand::Epochs));
        assert_eq!(
            parse_soma_command("soma flip 42"),
            Ok(SomaCommand::Flip { epoch_id: 42 })
        );
        assert_eq!(
            parse_soma_command("soma flip #0x1f"),
            Ok(SomaCommand::Flip { epoch_id: 0x1f })
        );
        assert_eq!(
            parse_soma_command("soma flip epoch-7"),
            Ok(SomaCommand::Flip { epoch_id: 7 })
        );
        assert_eq!(
            parse_soma_command("soma rollback"),
            Ok(SomaCommand::Rollback)
        );
        assert_eq!(
            parse_soma_command("soma ask --craft rust-nostd --max-tokens 256 explain PKU sealing"),
            Ok(SomaCommand::Ask {
                prompt: String::from("explain PKU sealing"),
                craft_id: Some(String::from("rust-nostd")),
                max_tokens: 256,
            })
        );
        assert_eq!(
            parse_soma_command("soma ask \"why is SXP9 framed with CRC32?\""),
            Ok(SomaCommand::Ask {
                prompt: String::from("why is SXP9 framed with CRC32?"),
                craft_id: None,
                max_tokens: DEFAULT_ASK_MAX_TOKENS,
            })
        );

        let flip_req = SomaCommand::Flip { epoch_id: 9 }.into_sxp9_request(101);
        assert_eq!(flip_req.target, SOMA_SERVICE_TARGET);
        assert_eq!(flip_req.endpoint, SOMA_SXP9_ENDPOINT);
        assert_eq!(
            flip_req.op,
            Sxp9SomaOp::VerifyAndFlip { target_epoch_id: 9 }
        );
    }

    #[test]
    fn rejects_invalid_soma_commands_cleanly() {
        assert_eq!(parse_soma_command("ls -l"), Err(SomaParseError::NotSomaCommand));
        assert_eq!(parse_soma_command("soma"), Err(SomaParseError::MissingSubcommand));
        assert_eq!(
            parse_soma_command("soma flip"),
            Err(SomaParseError::MissingEpochId)
        );
        assert!(matches!(
            parse_soma_command("soma flip nope"),
            Err(SomaParseError::InvalidEpochId(_))
        ));
        assert_eq!(
            parse_soma_command("soma ask"),
            Err(SomaParseError::MissingPrompt)
        );
        assert_eq!(
            parse_soma_command("soma ask \"unterminated"),
            Err(SomaParseError::UnclosedQuote)
        );
        assert!(matches!(
            parse_soma_command("soma status extra"),
            Err(SomaParseError::UnexpectedArguments(_))
        ));
        assert!(matches!(
            parse_soma_command("soma bogus"),
            Err(SomaParseError::UnknownSubcommand(_))
        ));
    }

    #[test]
    fn sxp9_request_and_response_wire_roundtrip_and_crc_verification() {
        let cmds = [
            SomaCommand::Status,
            SomaCommand::Epochs,
            SomaCommand::Flip { epoch_id: 12 },
            SomaCommand::Rollback,
            SomaCommand::Ask {
                prompt: String::from("summarize local crafts"),
                craft_id: Some(String::from("craft-spindle")),
                max_tokens: 128,
            },
        ];

        for (idx, cmd) in cmds.iter().enumerate() {
            let req = cmd.into_sxp9_request(idx as u64 + 1);
            let wire = req.encode();
            assert_eq!(&wire[0..4], b"SXP9");
            let decoded = Sxp9ControlRequest::decode(&wire).expect("valid SXP9 request");
            assert_eq!(decoded, req);

            let mut tampered = wire.clone();
            tampered[18] ^= 0x55;
            assert!(matches!(
                Sxp9ControlRequest::decode(&tampered),
                Err(Sxp9SomaWireError::ChecksumMismatch { .. })
            ));
        }

        let resp = Sxp9ControlResponse {
            request_id: 5,
            payload: Sxp9ResponsePayload::Epochs(vec![
                SomaEpochRow {
                    epoch_id: 11,
                    label: String::from("baseline-q4k"),
                    craft_hash: String::from("blake3:0123456789abcdef"),
                    active: false,
                    verified: true,
                    receipt_id: String::from("soma.receipt/0.1#11"),
                    created_unix_s: 1_765_432_100,
                },
                SomaEpochRow {
                    epoch_id: 12,
                    label: String::from("rust-nostd-v2"),
                    craft_hash: String::from("blake3:fedcba9876543210"),
                    active: true,
                    verified: true,
                    receipt_id: String::from("soma.receipt/0.1#12"),
                    created_unix_s: 1_765_435_700,
                },
            ]),
        };
        let wire_resp = resp.encode();
        let decoded_resp = Sxp9ControlResponse::decode(&wire_resp).expect("valid SXP9 response");
        assert_eq!(decoded_resp, resp);
    }

    #[test]
    fn formats_responses_as_spindle_values_and_terminal_text() {
        let status = Sxp9ControlResponse {
            request_id: 1,
            payload: Sxp9ResponsePayload::Status(SomaDaemonStatus {
                base_model: String::from("qwen2.5-coder-32b-q4k"),
                active_epoch_id: 7,
                staged_epoch_id: Some(8),
                active_crafts: vec![String::from("rust-nostd"), String::from("sexos-ipc")],
                pku_sealed: true,
                thermal_budget_ok: true,
                cluster_peers_online: 2,
                uptime_secs: 420,
            }),
        };
        let val = format_response_value(&status);
        let Value::Record(rec) = val else {
            panic!("expected record");
        };
        assert_eq!(rec.get("active_epoch"), Some(&Value::Int(7)));
        assert_eq!(rec.get("pku_sealed"), Some(&Value::Bool(true)));
        let text = format_response_text(&status);
        assert!(text.contains("qwen2.5-coder-32b-q4k"));
        assert!(text.contains("yes (WD=1)"));

        let answer = Sxp9ControlResponse {
            request_id: 2,
            payload: Sxp9ResponsePayload::Answer(SomaInferenceAnswer {
                epoch_id: 7,
                model: String::from("qwen2.5-coder-32b-q4k"),
                crafts_used: vec![String::from("rust-nostd")],
                tokens_generated: 48,
                latency_ms: 95,
                text: String::from("PKU seals base weights read-only."),
            }),
        };
        let ans_text = format_response_text(&answer);
        assert!(ans_text.contains("PKU seals base weights read-only."));
        assert!(ans_text.contains("rust-nostd"));
    }

    #[test]
    fn invocation_and_subcommand_completion_helpers_work() {
        assert!(is_soma_invocation("soma status"));
        assert!(is_soma_invocation("  soma"));
        assert!(!is_soma_invocation("somactl status"));
        assert_eq!(soma_subcommand_completions("fl"), vec!["flip"]);
        assert_eq!(
            soma_subcommand_completions(""),
            vec!["status", "epochs", "flip", "rollback", "ask"]
        );
    }
}
