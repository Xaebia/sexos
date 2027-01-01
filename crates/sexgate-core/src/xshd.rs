// SPDX-License-Identifier: GPL-3.0-only
//! sexgate's xsh server, without I/O: one [`XshConnection`] per TCP client.
//!
//! xsh is X9's shell protocol (docs/XSH.md in xirtus/x9): a fixed suite at CNSA 2.0
//! level (ML-KEM-1024 + X25519, Ed25519 + ML-DSA-87, AES-256-GCM), keys pinned by
//! fingerprint. A key listed in `xsh_authorized` gets exactly what its `cap://`
//! tokens say:
//!
//! - `cap://sexfiles/<folder>?ops=rwcd` (as in `authorized_keys`): X9 file streams
//!   (`xsh ls`, `get`, `put`, ...) in that folder ([`crate::x9files`]);
//! - `cap://sexshell`: a shell and commands, Spindle's shell run against those same
//!   folders ([`crate::shell`]). Without it only files are served.
//!
//! Over TCP every handshake message and record has its length in front (4 bytes, big
//! endian). Grants (`Delegate`) are not honoured yet: only listed keys get in.
use crate::caps::CapSet;
use crate::shell::{self, CapHost, Next, Terminal};
use crate::x9files::{Clock, SharedFiles, X9Stream};
use std::rc::Rc;
use std::sync::Arc;
use xsh::handshake::REFUSED_UNKNOWN_KEY;
use xsh::keys::{fingerprint_text, parse_fingerprint};
use xsh::{Fingerprint, Frame, Identity, Kind, ServerHandshake, Session};

pub const SHELL_CAP: &str = "cap://sexshell";
const MAX_RECORD: usize = (1 << 20) + xsh::record::OVERHEAD;
const MAX_STREAMS: usize = 16;
/// Data bytes in one frame.
const CHUNK: usize = 32 << 10;
const X9_SCRATCH_RETAIN_MAX: usize = 256 << 10;

/// One line of `xsh_authorized`: a fingerprint, its caps, and a note.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XshKey { pub fingerprint: Fingerprint, pub caps: Vec<String>, pub note: String }

/// Reads `xsh_authorized`: `xsh-sha384:<hex> [cap://... ...] [note]` per line, `#` comments.
/// Returns the keys and, by line number, what was wrong with the lines left out.
pub fn parse_authorized(text: &str) -> (Vec<XshKey>, Vec<(usize, String)>) {
    let (mut keys, mut errors) = (Vec::new(), Vec::new());
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut words = line.split_whitespace();
        let Some(fingerprint) = words.next().and_then(parse_fingerprint) else { errors.push((i + 1, "does not start with an xsh-sha384: fingerprint".to_string())); continue };
        let mut caps = Vec::new();
        let mut note = String::new();
        for w in words {
            if w.starts_with("cap://") {
                caps.push(w.to_string());
            } else {
                if !note.is_empty() { note.push(' '); }
                note.push_str(w);
            }
        }
        if let Err(why) = CapSet::parse(&caps) { errors.push((i + 1, why)); continue; }
        keys.push(XshKey { fingerprint, caps, note });
    }
    (keys, errors)
}

enum State { Hello, Auth(Option<ServerHandshake>), Open(Session), Closed }
enum Stream { Files(X9Stream), Terminal(Terminal) }

pub struct XshConnection {
    identity: Arc<Identity>,
    keys: Arc<Vec<XshKey>>,
    files: SharedFiles,
    clock: Clock,
    rng: Box<dyn FnMut(&mut [u8])>,
    state: State,
    input: Vec<u8>,
    out: Vec<u8>,
    x9_scratch: Vec<u8>,
    log: Vec<String>,
    caps: Rc<CapSet>,
    shell: bool,
    streams: Vec<(u32, Stream)>,
}

impl XshConnection {
    /// `clock` gives unix seconds (cap expiry); `rng` fills buffers with random bytes.
    pub fn new(identity: Arc<Identity>, keys: Arc<Vec<XshKey>>, files: SharedFiles, rng: Box<dyn FnMut(&mut [u8])>, clock: Clock) -> Self {
        Self { identity, keys, files, clock, rng, state: State::Hello, input: Vec::new(), out: Vec::new(), x9_scratch: Vec::new(), log: Vec::new(), caps: Rc::new(CapSet::default()), shell: false, streams: Vec::new() }
    }
    pub fn output(&mut self) -> Vec<u8> { std::mem::take(&mut self.out) }
    pub fn closed(&self) -> bool { matches!(self.state, State::Closed) }
    pub fn take_log(&mut self) -> Vec<String> { std::mem::take(&mut self.log) }

    #[inline]
    fn find_stream(&self, stream: u32) -> Option<usize> {
        self.streams.iter().position(|(id, _)| *id == stream)
    }

    #[inline]
    fn remove_stream(&mut self, stream: u32) -> Option<Stream> {
        let idx = self.find_stream(stream)?;
        Some(self.streams.swap_remove(idx).1)
    }

    fn message(&mut self, bytes: &[u8]) {
        self.out.reserve(4 + bytes.len());
        self.out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        self.out.extend_from_slice(bytes);
    }
    fn send(&mut self, frames: &[Frame]) {
        let State::Open(session) = &mut self.state else { return };
        let record = session.seal(&Frame::encode_all(frames));
        self.message(&record);
    }
    fn send_data(&mut self, stream: u32, lane: u8, bytes: &[u8]) {
        for part in bytes.chunks(CHUNK) { self.send(&[Frame::Data { stream, lane, bytes: part.to_vec() }]); }
    }
    fn send_data_owned(&mut self, stream: u32, lane: u8, bytes: Vec<u8>) {
        if bytes.is_empty() { return; }
        if bytes.len() <= CHUNK {
            self.send(&[Frame::Data { stream, lane, bytes }]);
        } else {
            self.send_data(stream, lane, &bytes);
        }
    }

    fn max_frame_len(&self) -> usize {
        match self.state { State::Hello => 4096, State::Auth(_) => 16 << 10, _ => MAX_RECORD }
    }

    /// Takes bytes from the client. `Err` ends the connection (output may hold a goodbye).
    pub fn receive(&mut self, mut bytes: &[u8]) -> Result<(), ()> {
        if self.closed() { return Err(()); }
        if !self.input.is_empty() {
            if self.input.len() < 4 {
                let take = (4 - self.input.len()).min(bytes.len());
                self.input.extend_from_slice(&bytes[..take]);
                bytes = &bytes[take..];
                if self.input.len() < 4 { return Ok(()); }
            }
            let len = u32::from_be_bytes([self.input[0], self.input[1], self.input[2], self.input[3]]) as usize;
            if len > self.max_frame_len() {
                self.input.clear();
                self.state = State::Closed;
                return Err(());
            }
            let Some(total) = 4usize.checked_add(len) else {
                self.input.clear();
                self.state = State::Closed;
                return Err(());
            };
            let need = total.saturating_sub(self.input.len());
            if bytes.len() < need {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            self.input.extend_from_slice(&bytes[..need]);
            bytes = &bytes[need..];
            let mut message = std::mem::take(&mut self.input);
            self.step(&message[4..total]);
            if self.closed() { return Err(()); }
            message.clear();
            self.input = message;
        }

        while !bytes.is_empty() {
            if self.closed() { self.input.clear(); return Err(()); }
            if bytes.len() < 4 {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            if len > self.max_frame_len() {
                self.input.clear();
                self.state = State::Closed;
                return Err(());
            }
            let Some(total) = 4usize.checked_add(len) else {
                self.input.clear();
                self.state = State::Closed;
                return Err(());
            };
            if bytes.len() < total {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            self.step(&bytes[4..total]);
            if self.closed() {
                self.input.clear();
                return Err(());
            }
            bytes = &bytes[total..];
        }
        Ok(())
    }

    fn step(&mut self, message: &[u8]) {
        match std::mem::replace(&mut self.state, State::Closed) {
            State::Hello => {
                let Ok((hs, m2)) = ServerHandshake::hello(message, &self.identity, &mut *self.rng) else { return };
                self.message(&m2);
                self.state = State::Auth(Some(hs));
            }
            State::Auth(hs) => {
                let Some(mut hs) = hs else { return };
                let Ok(client) = hs.auth(message) else { return };
                let fingerprint = client.fingerprint();
                let Some(key) = self.keys.iter().find(|k| k.fingerprint == fingerprint).cloned() else {
                    self.log.push(format!("refused {}: not in xsh_authorized", fingerprint_text(&fingerprint)));
                    let no = hs.refuse(REFUSED_UNKNOWN_KEY);
                    self.message(&no);
                    return;
                };
                let caps = CapSet::parse(&key.caps).unwrap_or_default();
                self.shell = caps.other.iter().any(|t| t == SHELL_CAP);
                self.log.push(format!("{} ({}) came in over xsh: {} file caps{}", fingerprint_text(&fingerprint), key.note, caps.files.len(), if self.shell { ", shell" } else { "" }));
                self.caps = Rc::new(caps);
                let (m4, session) = hs.welcome(&mut *self.rng);
                self.message(&m4);
                self.state = State::Open(session);
            }
            State::Open(mut session) => {
                let opened = session.open(message);
                self.state = State::Open(session);
                let Ok(frames) = opened.map_err(|_| ()).and_then(|o| Frame::decode_all(&o.payload).map_err(|_| ())) else { self.state = State::Closed; return };
                for frame in frames {
                    self.frame(frame);
                    if self.closed() { return; }
                }
            }
            State::Closed => {}
        }
    }

    fn host(&self) -> CapHost { CapHost::new(self.files.clone(), self.caps.clone(), self.clock.clone()) }

    fn open(&mut self, stream: u32, kind: Kind, arg: &str, cols: u16) -> Result<(), &'static str> {
        if stream % 2 == 0 || self.find_stream(stream).is_some() { return Err("stream number is not free"); }
        if self.streams.len() >= MAX_STREAMS { return Err("too many streams are open"); }
        match kind {
            Kind::X9 => {
                if self.caps.files.is_empty() { return Err("this key has no file caps on this machine"); }
                self.send(&[Frame::Accept { stream }]);
                self.streams.push((stream, Stream::Files(X9Stream::new(self.files.clone(), self.caps.clone(), self.clock.clone()))));
            }
            Kind::Command | Kind::Terminal if !self.shell => return Err("this key has no shell cap (cap://sexshell) on this machine; it may use files: xsh ls, get, put"),
            Kind::Command => {
                self.send(&[Frame::Accept { stream }]);
                let (text, status) = shell::run_command(arg, self.host());
                self.log.push(format!("ran: {arg}"));
                // What went wrong goes to the error lane, like any program's.
                self.send_data_owned(stream, if status == 0 { 0 } else { 1 }, text.into_bytes());
                self.send(&[Frame::Exit { stream, status }]);
            }
            Kind::Terminal => {
                self.send(&[Frame::Accept { stream }]);
                let terminal = Terminal::new(self.host(), cols);
                let hello = terminal.greeting();
                self.send_data_owned(stream, 0, hello);
                self.streams.push((stream, Stream::Terminal(terminal)));
            }
            _ => return Err("this server does not offer that kind of stream"),
        }
        Ok(())
    }

    fn frame(&mut self, frame: Frame) {
        match frame {
            Frame::Open { stream, kind, arg, cols, .. } => {
                if let Err(reason) = self.open(stream, kind, &arg, cols) {
                    self.log.push(format!("refused a stream: {reason}"));
                    self.send(&[Frame::Refuse { stream, reason: reason.to_string() }]);
                }
            }
            Frame::Data { stream, bytes, .. } => {
                let Some(idx) = self.find_stream(stream) else { return };
                match &mut self.streams[idx].1 {
                    Stream::Files(files) => {
                        let mut scratch = std::mem::take(&mut self.x9_scratch);
                        scratch.clear();
                        let res = files.receive_into_vec(&bytes, &mut scratch);
                        match res {
                            Ok(()) => {
                                self.send_data(stream, 0, &scratch);
                                if scratch.capacity() <= X9_SCRATCH_RETAIN_MAX {
                                    scratch.clear();
                                    self.x9_scratch = scratch;
                                }
                            }
                            Err(why) => {
                                self.streams.swap_remove(idx);
                                self.log.push(format!("closed a file stream: {why}"));
                                self.send_data_owned(stream, 1, format!("sexgate: {why}\n").into_bytes());
                                self.send(&[Frame::Exit { stream, status: 1 }]);
                            }
                        }
                    }
                    Stream::Terminal(terminal) => {
                        let (shown, next) = terminal.receive(&bytes);
                        self.send_data_owned(stream, 0, shown);
                        if let Next::Exit(status) = next {
                            self.streams.swap_remove(idx);
                            self.send(&[Frame::Exit { stream, status }]);
                        }
                    }
                }
            }
            Frame::End { stream } => {
                if self.remove_stream(stream).is_some() { self.send(&[Frame::Exit { stream, status: 0 }]); }
            }
            Frame::Resize { stream, cols, .. } => {
                if let Some(idx) = self.find_stream(stream) {
                    if let Stream::Terminal(terminal) = &mut self.streams[idx].1 { terminal.resize(cols); }
                }
            }
            Frame::Signal { stream, .. } => {
                if let Some(idx) = self.find_stream(stream) {
                    if let Stream::Terminal(terminal) = &mut self.streams[idx].1 {
                        let shown = terminal.interrupt();
                        self.send_data_owned(stream, 0, shown);
                    }
                }
            }
            Frame::Delegate { .. } => self.log.push("a grant was presented; grants are not honoured here yet".to_string()),
            Frame::Ping { number } => self.send(&[Frame::Pong { number }]),
            Frame::Bye { .. } => {
                self.streams.clear();
                self.input.clear();
                self.x9_scratch.clear();
                self.state = State::Closed;
            }
            _ => {}
        }
    }
}
