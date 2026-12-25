// SPDX-License-Identifier: GPL-3.0-only
//! Incremental HTTP/1.1 + Chunked Transfer-Encoding + Server-Sent Events (SSE) decoder.

use alloc::string::String;
use alloc::vec::Vec;

use crate::json::JsonValue;

/// Provider-agnostic streaming events emitted by Tailor's AI adapters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
    ThoughtSignature(String),
    ToolCall {
        id: String,
        name: String,
        arguments: JsonValue,
    },
    Done {
        stop_reason: Option<String>,
    },
    Error(String),
}

/// One decoded Server-Sent Event frame (`event:` optional + joined `data:` payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseMessage {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseError {
    MalformedHeaders,
    MalformedChunkSize,
    HttpStatus { status: u16, body: String },
    HeaderTooLarge,
}

/// Maximum bytes allowed for the HTTP response header block (excluding the separator).
const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Maximum cumulative bytes allowed for HTTP chunked trailers after the `0\r\n` terminator.
const MAX_TRAILER_BYTES: usize = 16 * 1024;
/// Maximum bytes captured from a non-2xx HTTP error response body.
const MAX_ERROR_BODY: usize = 8 * 1024;
/// Maximum bytes allowed for a single HTTP chunk-size (+ extension) line before `\r\n`.
const MAX_CHUNK_LINE_BYTES: usize = 4 * 1024;
/// Maximum size of a single HTTP chunk payload (16 MiB).
const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Maximum bytes allowed for a single SSE line (4 MiB).
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum accumulated bytes allowed for a single SSE event's `data:` payload (8 MiB).
const MAX_SSE_EVENT_BYTES: usize = 8 * 1024 * 1024;
/// Bounded slice window when merging into an existing non-empty framing buffer.
const MERGE_CHUNK_BYTES: usize = 64 * 1024;
/// Minimum consumed prefix before compacting the internal read buffer.
const COMPACT_THRESHOLD: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Framing {
    Chunked,
    ContentLength(usize),
    CloseDelimited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkState {
    SizeLine,
    Data(usize),
    DataCr,
    DataLf,
    Trailers,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Headers,
    Body,
    Done,
}

/// Inner SSE line & event parser separated from the framing buffer so decoded slices can be
/// fed straight from the input/framing buffer without an intermediate `decoded_body` copy.
struct SseParser {
    is_error_status: bool,
    sse_line: Vec<u8>,
    cur_event: Option<String>,
    cur_data: String,
    has_data: bool,
    error_body: Vec<u8>,
}

impl SseParser {
    fn new() -> Self {
        Self {
            is_error_status: false,
            sse_line: Vec::new(),
            cur_event: None,
            cur_data: String::new(),
            has_data: false,
            error_body: Vec::new(),
        }
    }

    fn clear_buffers(&mut self) {
        self.sse_line.clear();
        self.cur_event = None;
        self.cur_data.clear();
        self.has_data = false;
    }

    fn consume_bytes(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<SseMessage>,
    ) -> Result<(), SseError> {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.is_error_status {
            let space = MAX_ERROR_BODY.saturating_sub(self.error_body.len());
            let take = bytes.len().min(space);
            self.error_body.extend_from_slice(&bytes[..take]);
            return Ok(());
        }

        let mut pos = 0usize;
        while pos < bytes.len() {
            match find_byte(&bytes[pos..], b'\n') {
                Some(rel_nl) => {
                    let nl = pos + rel_nl;
                    if self.sse_line.is_empty() {
                        // Fast path: complete line sits directly in `bytes`, zero copy.
                        let mut line = &bytes[pos..nl];
                        if line.last() == Some(&b'\r') {
                            line = &line[..line.len() - 1];
                        }
                        if line.len() > MAX_SSE_LINE_BYTES {
                            return Err(SseError::HeaderTooLarge);
                        }
                        process_sse_line(
                            line,
                            &mut self.cur_event,
                            &mut self.cur_data,
                            &mut self.has_data,
                            out,
                        )?;
                    } else {
                        // Finish buffered partial line, reusing `self.sse_line` capacity.
                        let piece = &bytes[pos..nl];
                        let total = self.sse_line.len().saturating_add(piece.len());
                        if total > MAX_SSE_LINE_BYTES + 1 {
                            return Err(SseError::HeaderTooLarge);
                        }
                        self.sse_line.extend_from_slice(piece);
                        if self.sse_line.last() == Some(&b'\r') {
                            self.sse_line.pop();
                        }
                        if self.sse_line.len() > MAX_SSE_LINE_BYTES {
                            return Err(SseError::HeaderTooLarge);
                        }
                        process_sse_line(
                            &self.sse_line,
                            &mut self.cur_event,
                            &mut self.cur_data,
                            &mut self.has_data,
                            out,
                        )?;
                        self.sse_line.clear();
                    }
                    pos = nl + 1;
                }
                None => {
                    let rem = &bytes[pos..];
                    let total = self.sse_line.len().saturating_add(rem.len());
                    if total > MAX_SSE_LINE_BYTES + 1 {
                        return Err(SseError::HeaderTooLarge);
                    }
                    self.sse_line.extend_from_slice(rem);
                    break;
                }
            }
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Vec<SseMessage>) -> Result<(), SseError> {
        if !self.sse_line.is_empty() {
            if self.sse_line.last() == Some(&b'\r') {
                self.sse_line.pop();
            }
            if self.sse_line.len() > MAX_SSE_LINE_BYTES {
                return Err(SseError::HeaderTooLarge);
            }
            process_sse_line(
                &self.sse_line,
                &mut self.cur_event,
                &mut self.cur_data,
                &mut self.has_data,
                out,
            )?;
            self.sse_line.clear();
        }
        dispatch_sse_event(&mut self.cur_event, &mut self.cur_data, &mut self.has_data, out);
        Ok(())
    }
}

fn process_sse_line(
    line: &[u8],
    cur_event: &mut Option<String>,
    cur_data: &mut String,
    has_data: &mut bool,
    out: &mut Vec<SseMessage>,
) -> Result<(), SseError> {
    if line.is_empty() {
        dispatch_sse_event(cur_event, cur_data, has_data, out);
        return Ok(());
    }
    if line[0] == b':' {
        // SSE comment / keepalive ping.
        return Ok(());
    }
    let Ok(text) = core::str::from_utf8(line) else {
        return Ok(());
    };
    let (field, raw_val) = match text.find(':') {
        Some(idx) => {
            let val = &text[idx + 1..];
            let val = val.strip_prefix(' ').unwrap_or(val);
            (&text[..idx], val)
        }
        None => (text, ""),
    };
    match field {
        "event" => {
            if let Some(ev) = cur_event.as_mut() {
                ev.clear();
                ev.push_str(raw_val);
            } else {
                *cur_event = Some(String::from(raw_val));
            }
        }
        "data" => {
            let sep = usize::from(*has_data);
            let next_len = cur_data.len().saturating_add(sep).saturating_add(raw_val.len());
            if next_len > MAX_SSE_EVENT_BYTES {
                return Err(SseError::HeaderTooLarge);
            }
            if *has_data {
                cur_data.push('\n');
                cur_data.push_str(raw_val);
            } else {
                // Exact-sized allocation for the common single-data-line SSE event.
                *cur_data = String::from(raw_val);
                *has_data = true;
            }
        }
        _ => {}
    }
    Ok(())
}

#[inline]
fn dispatch_sse_event(
    cur_event: &mut Option<String>,
    cur_data: &mut String,
    has_data: &mut bool,
    out: &mut Vec<SseMessage>,
) {
    if !*has_data {
        *cur_event = None;
        return;
    }
    *has_data = false;
    let data = core::mem::take(cur_data);
    let event = cur_event.take();
    out.push(SseMessage { event, data });
}

/// Incremental HTTP/1.1 + chunked + SSE decoder.
///
/// Accepts arbitrary byte slices (even 1 byte at a time) and emits complete [`SseMessage`]s
/// as soon as each blank-line-delimited SSE frame arrives.
pub struct HttpSseDecoder {
    stage: Stage,
    status: Option<u16>,
    framing: Framing,
    chunk_state: ChunkState,
    buf: Vec<u8>,
    buf_pos: usize,
    header_scan_pos: usize,
    trailer_bytes: usize,
    sse: SseParser,
}

impl Default for HttpSseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpSseDecoder {
    pub fn new() -> Self {
        Self {
            stage: Stage::Headers,
            status: None,
            framing: Framing::CloseDelimited,
            chunk_state: ChunkState::SizeLine,
            buf: Vec::new(),
            buf_pos: 0,
            header_scan_pos: 0,
            trailer_bytes: 0,
            sse: SseParser::new(),
        }
    }

    pub fn status(&self) -> Option<u16> {
        self.status
    }

    pub fn is_complete(&self) -> bool {
        self.stage == Stage::Done
    }

    #[inline]
    fn unread_len(&self) -> usize {
        self.buf.len() - self.buf_pos
    }

    #[inline]
    fn compact_buf(&mut self) {
        if self.buf_pos == 0 {
            return;
        }
        if self.buf_pos >= self.buf.len() {
            self.buf.clear();
            self.buf_pos = 0;
        } else if self.buf_pos >= COMPACT_THRESHOLD && self.buf_pos * 2 >= self.buf.len() {
            let rem = self.buf.len() - self.buf_pos;
            self.buf.copy_within(self.buf_pos.., 0);
            self.buf.truncate(rem);
            self.buf_pos = 0;
        }
    }

    fn compact_for_append(&mut self, incoming: usize) {
        if self.buf_pos == 0 {
            return;
        }
        if self.buf_pos >= self.buf.len() {
            self.buf.clear();
            self.buf_pos = 0;
        } else if self.buf.len().saturating_add(incoming) > self.buf.capacity()
            || self.buf_pos >= COMPACT_THRESHOLD
        {
            let rem = self.buf.len() - self.buf_pos;
            self.buf.copy_within(self.buf_pos.., 0);
            self.buf.truncate(rem);
            self.buf_pos = 0;
        }
    }

    fn abort_with(&mut self, err: SseError) -> SseError {
        self.stage = Stage::Done;
        self.buf.clear();
        self.buf_pos = 0;
        self.sse.clear_buffers();
        err
    }

    /// Feeds newly arrived raw HTTP bytes and returns any newly completed SSE messages.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<SseMessage>, SseError> {
        if self.stage == Stage::Done || bytes.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut input = bytes;

        if self.stage == Stage::Headers {
            if self.unread_len() == 0 {
                // Fast zero-copy header parse when the entire header block arrives in `bytes`.
                let scan_limit = input.len().min(MAX_HEADER_BYTES + 4);
                if let Some((head_end, sep_len)) = find_header_end(&input[..scan_limit], 0) {
                    if head_end > MAX_HEADER_BYTES {
                        return Err(self.abort_with(SseError::HeaderTooLarge));
                    }
                    let (status, framing) = match parse_headers(&input[..head_end]) {
                        Ok(parsed) => parsed,
                        Err(e) => return Err(self.abort_with(e)),
                    };
                    self.apply_headers(status, framing);
                    input = &input[head_end + sep_len..];
                } else if input.len() > MAX_HEADER_BYTES + 3 {
                    return Err(self.abort_with(SseError::HeaderTooLarge));
                } else {
                    self.buf.extend_from_slice(input);
                    self.buf_pos = 0;
                    self.header_scan_pos = self.buf.len();
                    return Ok(out);
                }
            } else {
                // Incremental header arrival: only copy at most enough bytes to hit the header cap.
                let max_needed = (MAX_HEADER_BYTES + 4).saturating_sub(self.buf.len());
                let take = input.len().min(max_needed);
                self.buf.extend_from_slice(&input[..take]);
                let scan_from = self.header_scan_pos.saturating_sub(3);
                if let Some((head_end, sep_len)) = find_header_end(&self.buf, scan_from) {
                    if head_end > MAX_HEADER_BYTES {
                        return Err(self.abort_with(SseError::HeaderTooLarge));
                    }
                    let (status, framing) = match parse_headers(&self.buf[..head_end]) {
                        Ok(parsed) => parsed,
                        Err(e) => return Err(self.abort_with(e)),
                    };
                    self.buf_pos = head_end + sep_len;
                    self.apply_headers(status, framing);
                    input = &input[take..];
                    if self.buf_pos >= self.buf.len() {
                        self.buf.clear();
                        self.buf_pos = 0;
                    }
                } else if self.buf.len() > MAX_HEADER_BYTES + 3 || input.len() > take {
                    return Err(self.abort_with(SseError::HeaderTooLarge));
                } else {
                    self.header_scan_pos = self.buf.len();
                    return Ok(out);
                }
            }
        }

        if self.stage == Stage::Body {
            // Drain any leftover bytes in `self.buf` (combining with bounded slices of `input`
            // until `self.buf` empties so we never shift or bloat `self.buf`).
            while self.stage == Stage::Body && self.unread_len() > 0 {
                if !input.is_empty() {
                    let take = input.len().min(MERGE_CHUNK_BYTES);
                    self.compact_for_append(take);
                    self.buf.extend_from_slice(&input[..take]);
                    input = &input[take..];
                }
                let prev_unread = self.unread_len();
                if let Err(e) = self.drain_body_from_buf(&mut out) {
                    return Err(self.abort_with(e));
                }
                if self.unread_len() == 0 {
                    self.buf.clear();
                    self.buf_pos = 0;
                    break;
                }
                if input.is_empty() || self.unread_len() == prev_unread {
                    break;
                }
            }

            // Fast zero-copy path directly over `input` when `self.buf` is empty.
            if self.stage == Stage::Body && !input.is_empty() && self.unread_len() == 0 {
                let mut pos = 0usize;
                if let Err(e) = drain_body_slice(
                    input,
                    &mut pos,
                    &mut self.framing,
                    &mut self.chunk_state,
                    &mut self.stage,
                    &mut self.trailer_bytes,
                    &mut self.sse,
                    &mut out,
                ) {
                    return Err(self.abort_with(e));
                }
                if self.stage == Stage::Body && pos < input.len() {
                    self.buf.extend_from_slice(&input[pos..]);
                    self.buf_pos = 0;
                }
            }

            // Compact at most once per `feed()` call.
            self.compact_buf();
        }

        if self.stage == Stage::Done {
            if let Err(e) = self.sse.flush(&mut out) {
                return Err(self.abort_with(e));
            }
            if let Some(status) = self.status {
                if !(200..300).contains(&status) {
                    let body = String::from_utf8_lossy(&self.sse.error_body).into_owned();
                    return Err(SseError::HttpStatus { status, body });
                }
            }
        }

        Ok(out)
    }

    fn apply_headers(&mut self, status: u16, framing: Framing) {
        self.status = Some(status);
        self.sse.is_error_status = !(200..300).contains(&status);
        self.framing = framing;
        self.stage = match framing {
            Framing::ContentLength(0) => Stage::Done,
            _ => Stage::Body,
        };
    }

    /// Signals EOF from the peer, flushing any trailing SSE event or HTTP error body.
    pub fn finish(&mut self) -> Result<Vec<SseMessage>, SseError> {
        let mut out = Vec::new();
        if self.stage == Stage::Headers && self.unread_len() > 0 {
            return Err(self.abort_with(SseError::MalformedHeaders));
        }
        if self.stage == Stage::Body {
            if self.framing == Framing::CloseDelimited && self.unread_len() > 0 {
                let res = self
                    .sse
                    .consume_bytes(&self.buf[self.buf_pos..], &mut out);
                self.buf.clear();
                self.buf_pos = 0;
                if let Err(e) = res {
                    return Err(self.abort_with(e));
                }
            }
            self.stage = Stage::Done;
        }
        if let Err(e) = self.sse.flush(&mut out) {
            return Err(self.abort_with(e));
        }
        if let Some(status) = self.status {
            if !(200..300).contains(&status) {
                let body = String::from_utf8_lossy(&self.sse.error_body).into_owned();
                return Err(SseError::HttpStatus { status, body });
            }
        }
        Ok(out)
    }

    fn drain_body_from_buf(&mut self, out: &mut Vec<SseMessage>) -> Result<(), SseError> {
        drain_body_slice(
            &self.buf,
            &mut self.buf_pos,
            &mut self.framing,
            &mut self.chunk_state,
            &mut self.stage,
            &mut self.trailer_bytes,
            &mut self.sse,
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_body_slice(
    src: &[u8],
    pos: &mut usize,
    framing: &mut Framing,
    chunk_state: &mut ChunkState,
    stage: &mut Stage,
    trailer_bytes: &mut usize,
    sse: &mut SseParser,
    out: &mut Vec<SseMessage>,
) -> Result<(), SseError> {
    match framing {
        Framing::CloseDelimited => {
            if *pos < src.len() {
                let slice = &src[*pos..];
                *pos = src.len();
                sse.consume_bytes(slice, out)?;
            }
        }
        Framing::ContentLength(remaining) => {
            let avail = src.len() - *pos;
            let take = (*remaining).min(avail);
            if take > 0 {
                let start = *pos;
                *pos += take;
                *remaining -= take;
                sse.consume_bytes(&src[start..start + take], out)?;
            }
            if *remaining == 0 {
                *stage = Stage::Done;
            }
        }
        Framing::Chunked => {
            drain_chunked_slice(src, pos, chunk_state, stage, trailer_bytes, sse, out)?;
        }
    }
    Ok(())
}

fn drain_chunked_slice(
    src: &[u8],
    pos: &mut usize,
    chunk_state: &mut ChunkState,
    stage: &mut Stage,
    trailer_bytes: &mut usize,
    sse: &mut SseParser,
    out: &mut Vec<SseMessage>,
) -> Result<(), SseError> {
    loop {
        let unread = &src[*pos..];
        match *chunk_state {
            ChunkState::SizeLine => {
                let Some(nl) = find_byte(unread, b'\n') else {
                    if unread.len() > MAX_CHUNK_LINE_BYTES {
                        return Err(SseError::MalformedChunkSize);
                    }
                    break;
                };
                if nl == 0 || unread[nl - 1] != b'\r' {
                    return Err(SseError::MalformedChunkSize);
                }
                let line_end = nl - 1;
                if line_end > MAX_CHUNK_LINE_BYTES {
                    return Err(SseError::MalformedChunkSize);
                }
                let line_bytes = &unread[..line_end];
                if find_byte(line_bytes, b'\r').is_some() {
                    return Err(SseError::MalformedChunkSize);
                }
                let size_line =
                    core::str::from_utf8(line_bytes).map_err(|_| SseError::MalformedChunkSize)?;
                let hex_part = size_line
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c| c == ' ' || c == '\t');
                let size = parse_chunk_hex(hex_part)?;
                if size > MAX_CHUNK_BYTES {
                    return Err(SseError::MalformedChunkSize);
                }
                *pos += nl + 1;
                if size == 0 {
                    *chunk_state = ChunkState::Trailers;
                } else {
                    *chunk_state = ChunkState::Data(size);
                }
            }
            ChunkState::Data(rem) => {
                if unread.is_empty() {
                    break;
                }
                let take = rem.min(unread.len());
                let start = *pos;
                *pos += take;
                let left = rem - take;
                *chunk_state = if left == 0 {
                    ChunkState::DataCr
                } else {
                    ChunkState::Data(left)
                };
                sse.consume_bytes(&src[start..start + take], out)?;
            }
            ChunkState::DataCr => {
                if unread.is_empty() {
                    break;
                }
                if unread.len() >= 2 {
                    if unread[0] != b'\r' || unread[1] != b'\n' {
                        return Err(SseError::MalformedChunkSize);
                    }
                    *pos += 2;
                    *chunk_state = ChunkState::SizeLine;
                } else {
                    if unread[0] != b'\r' {
                        return Err(SseError::MalformedChunkSize);
                    }
                    *pos += 1;
                    *chunk_state = ChunkState::DataLf;
                    break;
                }
            }
            ChunkState::DataLf => {
                if unread.is_empty() {
                    break;
                }
                if unread[0] != b'\n' {
                    return Err(SseError::MalformedChunkSize);
                }
                *pos += 1;
                *chunk_state = ChunkState::SizeLine;
            }
            ChunkState::Trailers => {
                // Trailers end with an empty CRLF line.
                let Some(nl) = find_byte(unread, b'\n') else {
                    if trailer_bytes.saturating_add(unread.len()) > MAX_TRAILER_BYTES {
                        return Err(SseError::HeaderTooLarge);
                    }
                    break;
                };
                if nl == 0 || unread[nl - 1] != b'\r' {
                    return Err(SseError::MalformedChunkSize);
                }
                let line_end = nl - 1;
                if find_byte(&unread[..line_end], b'\r').is_some() {
                    return Err(SseError::MalformedChunkSize);
                }
                *trailer_bytes = trailer_bytes.saturating_add(nl + 1);
                if *trailer_bytes > MAX_TRAILER_BYTES {
                    return Err(SseError::HeaderTooLarge);
                }
                *pos += nl + 1;
                if line_end == 0 {
                    *chunk_state = ChunkState::Done;
                    *stage = Stage::Done;
                    break;
                }
            }
            ChunkState::Done => {
                *stage = Stage::Done;
                break;
            }
        }
    }
    Ok(())
}

#[inline]
fn parse_chunk_hex(hex: &str) -> Result<usize, SseError> {
    if hex.is_empty() {
        return Err(SseError::MalformedChunkSize);
    }
    let mut val: usize = 0;
    for &b in hex.as_bytes() {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as usize,
            b'a'..=b'f' => (b - b'a' + 10) as usize,
            b'A'..=b'F' => (b - b'A' + 10) as usize,
            _ => return Err(SseError::MalformedChunkSize),
        };
        val = val
            .checked_mul(16)
            .and_then(|v| v.checked_add(digit))
            .ok_or(SseError::MalformedChunkSize)?;
    }
    Ok(val)
}

#[inline]
fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
    buf.iter().position(|&b| b == needle)
}

fn find_header_end(buf: &[u8], start: usize) -> Option<(usize, usize)> {
    let len = buf.len();
    let mut i = start;
    while i < len {
        let b = buf[i];
        if b == b'\r' {
            if i + 3 < len && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
                return Some((i, 4));
            }
        } else if b == b'\n' && i + 1 < len && buf[i + 1] == b'\n' {
            return Some((i, 2));
        }
        i += 1;
    }
    None
}

fn parse_headers(raw: &[u8]) -> Result<(u16, Framing), SseError> {
    let text = core::str::from_utf8(raw).map_err(|_| SseError::MalformedHeaders)?;
    let mut lines = text.split('\n').map(|l| l.trim_end_matches('\r'));
    let status_line = lines.next().ok_or(SseError::MalformedHeaders)?;
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().ok_or(SseError::MalformedHeaders)?;
    if !proto.starts_with("HTTP/") || proto.len() < 6 {
        return Err(SseError::MalformedHeaders);
    }
    let code_str = parts.next().ok_or(SseError::MalformedHeaders)?;
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SseError::MalformedHeaders);
    }
    let status = code_str
        .parse::<u16>()
        .map_err(|_| SseError::MalformedHeaders)?;

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        if name.eq_ignore_ascii_case("transfer-encoding") {
            if value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
            {
                is_chunked = true;
            }
        } else if name.eq_ignore_ascii_case("content-length") {
            if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SseError::MalformedHeaders);
            }
            let len = value
                .parse::<usize>()
                .map_err(|_| SseError::MalformedHeaders)?;
            if let Some(prev) = content_length {
                if prev != len {
                    return Err(SseError::MalformedHeaders);
                }
            } else {
                content_length = Some(len);
            }
        }
    }

    let framing = if is_chunked {
        Framing::Chunked
    } else if let Some(len) = content_length {
        Framing::ContentLength(len)
    } else {
        Framing::CloseDelimited
    };
    Ok((status, framing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn decodes_chunked_sse_byte_by_byte() {
        let sse1 = "event: message\r\ndata: {\"a\":1}\r\n\r\n";
        let sse2 = ": keepalive\ndata: line1\ndata: line2\n\n";
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            sse1.len(),
            sse1,
            sse2.len(),
            sse2
        );

        let mut dec = HttpSseDecoder::new();
        let mut msgs = Vec::new();
        for b in wire.as_bytes() {
            msgs.extend(dec.feed(&[*b]).unwrap());
        }
        msgs.extend(dec.finish().unwrap());
        assert_eq!(dec.status(), Some(200));
        assert!(dec.is_complete());
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].event.as_deref(), Some("message"));
        assert_eq!(msgs[0].data, r#"{"a":1}"#);
        assert_eq!(msgs[1].event, None);
        assert_eq!(msgs[1].data, "line1\nline2");
    }

    #[test]
    fn decodes_content_length_http_error() {
        let body = r#"{"error":"bad key"}"#;
        let wire = format!(
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut dec = HttpSseDecoder::new();
        let err = dec.feed(wire.as_bytes()).unwrap_err();
        assert_eq!(
            err,
            SseError::HttpStatus {
                status: 401,
                body: String::from(body),
            }
        );
    }
}
