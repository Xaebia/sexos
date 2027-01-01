// SPDX-License-Identifier: GPL-3.0-only
//! The shell an xsh session gets: Spindle's shell (`spindle-shell`), run inside
//! sexgate against the key's folders and nothing else.
//!
//! Every file call goes through [`CapHost`], which checks the key's [`CapSet`] first,
//! so `ls`, `open`, `save`, `rm`, `mv` and pipelines over them work exactly where the
//! key's caps reach. Programs cannot be started from here yet.
use crate::caps::{clean_cow, CapSet, Ops};
use crate::files::{FsErr, Meta};
use crate::x9files::{Clock, SharedFiles, STAGE_DIR};
use spindle_shell::{DirEntry, Engine, EntryKind, ExternalResult, Host};
use std::borrow::Cow;
use std::rc::Rc;

const DENIED: &str = "not allowed by this key's caps";
/// The largest file `open` and friends read whole.
const MAX_FILE: usize = 32 << 20;
/// Cap initial pre-allocation in `read_file` so a sparse or forged `Meta.size`
/// cannot trigger a 32 MiB upfront heap allocation before reading any bytes.
const INITIAL_READ_CAP: usize = 64 << 10;
const READ_CHUNK: usize = 1 << 20;
const MAX_LINE: usize = 4096;
const NO_PROGRAMS: &[u8] = b"programs cannot be started over xsh yet\n";

fn why(e: FsErr) -> String {
    match e { FsErr::NotFound => "not found", FsErr::Exists => "already there", FsErr::Denied => DENIED, FsErr::NotEmpty => "the folder is not empty", FsErr::Failed => "failed" }.to_string()
}

/// Files sees only clean paths (absolute, no `.`/`..`, no NUL), whatever the shell
/// engine hands over: the caps are checked on the same spelling Files acts on.
fn checked(path: &str) -> Result<Cow<'_, str>, String> { clean_cow(path).ok_or_else(|| DENIED.to_string()) }

pub struct CapHost {
    files: SharedFiles,
    caps: Rc<CapSet>,
    clock: Clock,
    cwd: String,
}

impl CapHost {
    pub fn new(files: SharedFiles, caps: Rc<CapSet>, clock: Clock) -> Self {
        let cwd = caps.home();
        Self { files, caps, clock, cwd }
    }
    fn can(&self, path: &str, need: Ops) -> bool { self.caps.allows(path, need, (self.clock)()) }
    fn need(&self, path: &str, need: Ops) -> Result<(), String> { if self.can(path, need) { Ok(()) } else { Err(DENIED.to_string()) } }
    fn visible(&self, path: &str) -> bool { self.can(path, Ops::R) || self.caps.leads_to_grant(path, (self.clock)()) }
    fn entry(name: &str, m: &Meta) -> DirEntry {
        DirEntry { name: name.to_string(), kind: if m.dir { EntryKind::Dir } else { EntryKind::File }, size: if m.dir { 0 } else { m.size }, modified: Some(m.mtime as i64) }
    }
    fn child(dir: &str, name: &str) -> String { if dir == "/" { format!("/{name}") } else { format!("{dir}/{name}") } }
}

impl Host for CapHost {
    fn cwd(&self) -> String { self.cwd.clone() }
    fn set_cwd(&mut self, path: &str) -> Result<(), String> {
        let path = &*checked(path)?;
        if !self.visible(path) { return Err(DENIED.to_string()); }
        if !self.files.borrow().stat(path).map_err(why)?.dir { return Err("not a folder".to_string()); }
        self.cwd = path.to_string();
        Ok(())
    }
    fn home(&self) -> String { self.caps.home() }
    fn list_dir(&self, path: &str) -> Result<Vec<DirEntry>, String> {
        let path = &*checked(path)?;
        let now = (self.clock)();
        let full = self.caps.allows(path, Ops::R, now);
        if !full && !self.caps.leads_to_grant(path, now) { return Err(DENIED.to_string()); }
        let entries = self.files.borrow().list(path).map_err(why)?;
        let mut out = Vec::with_capacity(if full { entries.len() } else { 0 });
        for (name, m) in entries {
            if path == "/" && name == STAGE_DIR { continue; }
            if full || self.caps.leads_to_grant_child(path, &name, now) || self.caps.allows_child(path, &name, Ops::R, now) {
                out.push(Self::entry(&name, &m));
            }
        }
        Ok(out)
    }
    fn stat(&self, path: &str) -> Result<DirEntry, String> {
        let path = &*checked(path)?;
        if !self.visible(path) { return Err(DENIED.to_string()); }
        let m = self.files.borrow().stat(path).map_err(why)?;
        Ok(Self::entry(path.rsplit('/').next().unwrap_or(""), &m))
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
        let path = &*checked(path)?;
        self.need(path, Ops::R)?;
        let files = self.files.borrow();
        let m = files.stat(path).map_err(why)?;
        if m.dir { return Err("that is a folder".to_string()); }
        if m.size > MAX_FILE as u64 { return Err("too large to read whole here (32 MiB at most); fetch it with xsh get".to_string()); }
        let initial_cap = usize::try_from(m.size).unwrap_or(INITIAL_READ_CAP).min(INITIAL_READ_CAP);
        let mut out = Vec::new();
        out.try_reserve(initial_cap).map_err(|_| "not enough memory to read file".to_string())?;
        loop {
            let piece = files.read(path, out.len() as u64, READ_CHUNK).map_err(why)?;
            if piece.is_empty() { return Ok(out); }
            let new_len = out.len().checked_add(piece.len()).ok_or_else(|| "too large to read whole here".to_string())?;
            if new_len > MAX_FILE { return Err("too large to read whole here".to_string()); }
            out.try_reserve(piece.len()).map_err(|_| "not enough memory to read file".to_string())?;
            out.extend_from_slice(&piece);
        }
    }
    fn write_file(&mut self, path: &str, data: &[u8], append: bool) -> Result<(), String> {
        let path = &*checked(path)?;
        self.need(path, Ops::W)?;
        let there = self.files.borrow().stat(path).is_ok();
        // A new file needs write and create; changing one that is there needs delete too.
        self.need(path, Ops::W.union(if there { Ops::D } else { Ops::C }))?;
        let old = if append && there { self.read_file(path)? } else { Vec::new() };
        let mut files = self.files.borrow_mut();
        let id = files.upload_begin(path).map_err(why)?;
        for part in [&old[..], data] {
            if let Err(e) = files.upload_append(id, part) { files.upload_abort(id); return Err(why(e)); }
        }
        files.upload_commit(id, there).map_err(why)
    }
    fn make_dir(&mut self, path: &str) -> Result<(), String> {
        let path = &*checked(path)?;
        self.need(path, Ops::C)?;
        self.files.borrow_mut().mkdir(path).map_err(why)
    }
    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), String> {
        let path = &*checked(path)?;
        self.need(path, Ops::D)?;
        let m = self.files.borrow().stat(path).map_err(why)?;
        if !m.dir { return self.files.borrow_mut().remove_file(path).map_err(why); }
        if recursive {
            let names: Vec<String> = self.files.borrow().list(path).map_err(why)?.into_iter().map(|(n, _)| n).collect();
            for name in names { self.remove(&Self::child(path, &name), true)?; }
        }
        self.files.borrow_mut().remove_dir(path).map_err(why)
    }
    fn rename(&mut self, from: &str, to: &str) -> Result<(), String> {
        let (from, to) = (&*checked(from)?, &*checked(to)?);
        self.need(from, Ops::D)?;
        self.need(to, Ops::C)?;
        let mut files = self.files.borrow_mut();
        if files.stat(to).is_ok() { return Err("already there".to_string()); }
        files.rename(from, to, false).map_err(why)
    }
    fn now(&self) -> i64 { (self.clock)() as i64 }
    fn is_external(&self, _: &str) -> bool { false }
}

fn refuse_programs() -> impl FnMut(&mut dyn Host, &spindle_shell::ExternalRequest) -> ExternalResult {
    |_, _| ExternalResult { output: NO_PROGRAMS.to_vec(), exit_code: 127 }
}

/// Runs one line (`xsh HOST COMMAND`) and returns its plain-text output and status.
pub fn run_command(line: &str, mut host: CapHost) -> (String, i32) {
    let mut engine = Engine::new();
    engine.color = false;
    let out = engine.run_sync(line, &mut host, 0, &mut refuse_programs());
    let status = if out.error.is_some() { 1 } else { out.exit_code };
    (out.text, status)
}

/// What a terminal stream does next.
pub enum Next { Go, Exit(i32) }

/// An interactive shell on a terminal stream: a line at a time, echoed here.
pub struct Terminal {
    engine: Engine,
    host: CapHost,
    line: Vec<u8>,
    cols: usize,
    /// Inside an escape sequence from the keyboard (arrow keys and the like): 1 after ESC, 2 inside CSI.
    escape: u8,
    /// The byte before this one was a carriage return (so a line feed after it is the same Enter).
    after_return: bool,
}

fn push_crlf(out: &mut Vec<u8>, text: &str) {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            out.extend_from_slice(&bytes[start..i]);
            out.extend_from_slice(b"\r\n");
            start = i + 1;
        }
    }
    out.extend_from_slice(&bytes[start..]);
}

impl Terminal {
    pub fn new(host: CapHost, cols: u16) -> Self {
        Self { engine: Engine::new(), host, line: Vec::new(), cols: cols as usize, escape: 0, after_return: false }
    }
    pub fn resize(&mut self, cols: u16) { self.cols = cols as usize; }
    fn push_prompt(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self.host.cwd.as_bytes());
        out.extend_from_slice(b" > ");
    }
    /// What the terminal shows first.
    pub fn greeting(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(b"SexOS over xsh. Your folders: ");
        for (i, c) in self.host.caps.files.iter().enumerate() {
            if i > 0 { out.extend_from_slice(b", "); }
            out.extend_from_slice(c.prefix.as_bytes());
        }
        out.extend_from_slice(b". `help` lists the commands; `exit` leaves.\r\n");
        self.push_prompt(&mut out);
        out
    }
    /// Ctrl+C from the far side.
    pub fn interrupt(&mut self) -> Vec<u8> {
        self.line.clear();
        let mut out = Vec::with_capacity(4 + self.host.cwd.len() + 3);
        out.extend_from_slice(b"^C\r\n");
        self.push_prompt(&mut out);
        out
    }

    /// Takes typed bytes; returns what to show.
    pub fn receive(&mut self, bytes: &[u8]) -> (Vec<u8>, Next) {
        let mut out = Vec::with_capacity(bytes.len());
        for &b in bytes {
            let was_return = std::mem::replace(&mut self.after_return, b == b'\r');
            match (self.escape, b) {
                (1, b'[') | (1, b'O') => self.escape = 2,
                (1, _) => self.escape = 0,
                (2, 0x40..=0x7e) => self.escape = 0,
                (2, _) => {}
                (_, 0x1b) => self.escape = 1,
                (_, b'\n') if was_return => {}
                (_, b'\r') | (_, b'\n') => {
                    out.extend_from_slice(b"\r\n");
                    let mut raw_line = std::mem::take(&mut self.line);
                    let exit = {
                        let line = String::from_utf8_lossy(&raw_line);
                        let trimmed = line.trim();
                        if trimmed == "exit" || trimmed == "logout" {
                            true
                        } else {
                            if !trimmed.is_empty() {
                                let shown = self.engine.run_sync(trimmed, &mut self.host, self.cols, &mut refuse_programs());
                                push_crlf(&mut out, &shown.text);
                            }
                            false
                        }
                    };
                    raw_line.clear();
                    self.line = raw_line;
                    if exit { return (out, Next::Exit(0)); }
                    self.push_prompt(&mut out);
                }
                (_, 3) => out.extend_from_slice(&self.interrupt()),
                (_, 4) if self.line.is_empty() => return (out, Next::Exit(0)),
                (_, 0x7f) | (_, 8) => {
                    if !self.line.is_empty() {
                        // One whole character, however many bytes it took.
                        while self.line.pop().is_some_and(|b| b & 0xC0 == 0x80) {}
                        out.extend_from_slice(b"\x08 \x08");
                    }
                }
                (_, b) if b >= 0x20 && self.line.len() < MAX_LINE => {
                    self.line.push(b);
                    out.push(b);
                }
                _ => {}
            }
        }
        (out, Next::Go)
    }
}
