// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Plays a hardware trace back to a driver on the host.
//!
//! ```
//! use harness::replay::{Mode, Player, Trace};
//! use harness::Regs;
//! let trace = Trace::parse("@ dev 8086:2725\nr 8 421\nw 0 1\nt 5\nr 0 80000001\n").unwrap();
//! assert_eq!(trace.meta("dev"), Some("8086:2725"));
//! let player = Player::new(&trace, Mode::Strict);
//! let mut regs = player.regs();
//! assert_eq!(regs.read32(8), 0x421);
//! regs.write32(0, 1);
//! assert_eq!(regs.read32(0), 0x8000_0001);
//! let report = player.report();
//! assert!(report.exact(), "{report}");
//! ```
//!
//! Two ways to play:
//!
//! * [`Mode::Strict`]: the driver must make the same accesses in the same order.
//!   The first access that differs is the report's `first_divergence`; play then
//!   goes on as `Loose` so the rest of the run still says something.
//! * [`Mode::Loose`]: each register answers its own recorded reads in order and
//!   then keeps its last answer, whatever order the driver asks in. A changed
//!   driver (more polls, steps reordered, a new readout) still runs on what the
//!   hardware really said. The report lists reads of registers the hardware was
//!   never asked about (answered all ones, like a missing device) and writes of
//!   values the hardware never saw at that register: those are exactly the parts
//!   of a change the trace cannot vouch for.
//!
//! Interrupts, clock readings and DMA replies are handed out at the point of
//! the run where they happened: once the register read just before them on the
//! machine has been answered here.
#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::rc::Rc;

use crate::error::Error;
use crate::irq::Irq;
use crate::regs::{Regs, GONE};
use crate::trace::{self, Event, TraceSink};
use crate::wait::Clock;

/// Longest `R` run a trace may hold (a poll loop's bound, with room).
pub const MAX_RUN: u32 = crate::trace::MAX_RUN;

/// One event of a parsed trace, owning its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ev {
    Read(u32, u32),
    Write(u32, u32),
    CfgRead(u32, u32),
    CfgWrite(u32, u32),
    Irq(u64),
    Time(u64),
    Dma(u64, Vec<u8>),
    Mark(String),
}

/// A parse failure: the line (1-based) and what was wrong with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError { pub line: usize, pub what: String }
impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "trace line {}: {}", self.line, self.what) }
}
impl std::error::Error for ParseError {}

/// A recorded session: its facts (`@` lines) and its events.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    pub meta: BTreeMap<String, String>,
    pub events: Vec<Ev>,
}

/// 256-entry ASCII hex nibble LUT (`0xFF` = invalid).
const HEX_VAL: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0;
    while i < 10 {
        t[(b'0' as usize) + i] = i as u8;
        i += 1;
    }
    let mut j = 0;
    while j < 6 {
        t[(b'a' as usize) + j] = (10 + j) as u8;
        t[(b'A' as usize) + j] = (10 + j) as u8;
        j += 1;
    }
    t
};

/// Rejects C0 (other than `\t`), DEL (`0x7F`), and C1 (`U+0080..=U+009F`) controls
/// in a single byte pass (zero UTF-8 decoding on the ASCII path).
#[inline]
fn has_disallowed_control(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let x = b[i];
        if x < 0x20 {
            if x != b'\t' { return true; }
        } else if x >= 0x7F {
            if x == 0x7F { return true; }
            // C1 controls U+0080..=U+009F encode in UTF-8 as 0xC2 followed by 0x80..=0x9F.
            if x == 0xC2 && i + 1 < b.len() && (0x80..=0x9F).contains(&b[i + 1]) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Fast ASCII byte-level whitespace tokenizer (falls back cleanly for any non-ASCII whitespace).
struct Words<'a>(&'a [u8]);

impl<'a> Words<'a> {
    #[inline]
    fn new(s: &'a str) -> Self { Words(s.as_bytes()) }
    #[inline]
    fn next(&mut self) -> Option<&'a [u8]> {
        let mut b = self.0;
        let mut i = 0;
        while i < b.len() && matches!(b[i], b' ' | b'\t') {
            i += 1;
        }
        b = &b[i..];
        if b.is_empty() {
            self.0 = b;
            return None;
        }
        let mut j = 0;
        while j < b.len() && !matches!(b[j], b' ' | b'\t') {
            j += 1;
        }
        self.0 = &b[j..];
        Some(&b[..j])
    }
    #[inline]
    fn has_more(&mut self) -> bool { self.next().is_some() }
}

#[inline]
fn parse_hex32_bytes(bytes: &[u8]) -> Result<u32, String> {
    if bytes.is_empty() { return Err("bad hex \"\"".into()); }
    let mut acc = 0u32;
    for &b in bytes {
        let d = HEX_VAL[b as usize];
        if d == 0xFF || acc > (u32::MAX >> 4) {
            let s = core::str::from_utf8(bytes).unwrap_or("");
            return Err(format!("bad hex {s:?}"));
        }
        acc = (acc << 4) | d as u32;
    }
    Ok(acc)
}

#[inline]
fn parse_hex64_bytes(bytes: &[u8]) -> Result<u64, String> {
    if bytes.is_empty() { return Err("bad hex \"\"".into()); }
    let mut acc = 0u64;
    for &b in bytes {
        let d = HEX_VAL[b as usize];
        if d == 0xFF || acc > (u64::MAX >> 4) {
            let s = core::str::from_utf8(bytes).unwrap_or("");
            return Err(format!("bad hex {s:?}"));
        }
        acc = (acc << 4) | d as u64;
    }
    Ok(acc)
}

#[inline]
fn parse_dec64_bytes(bytes: &[u8]) -> Result<u64, &'static str> {
    if bytes.is_empty() { return Err("bad time"); }
    let mut acc = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() { return Err("bad time"); }
        acc = acc.checked_mul(10).and_then(|v| v.checked_add((b - b'0') as u64)).ok_or("bad time")?;
    }
    Ok(acc)
}

#[inline]
fn parse_hex64(s: &str) -> Result<u64, String> { parse_hex64_bytes(s.as_bytes()) }

#[inline]
fn parse_dec64(s: &str) -> Result<u64, &'static str> { parse_dec64_bytes(s.as_bytes()) }

#[inline]
fn hex32(s: Option<&[u8]>) -> Result<u32, String> {
    parse_hex32_bytes(s.ok_or("missing number")?)
}

#[inline]
fn hex64(s: Option<&[u8]>) -> Result<u64, String> {
    parse_hex64_bytes(s.ok_or("missing number")?)
}

/// Decodes hex bytes (allowing embedded ASCII whitespace from wrapped log lines)
/// directly into `out`, rolling back `out` on any error. Never panics on non-ASCII.
fn decode_hex_words_into(rest: &str, out: &mut Vec<u8>) -> Result<(), String> {
    let start_len = out.len();
    let bytes = rest.as_bytes();
    // Fast path: single contiguous hex token without whitespace (common case).
    if !bytes.iter().any(|b| b.is_ascii_whitespace()) {
        if bytes.len() & 1 != 0 {
            return Err("odd hex byte string".into());
        }
        out.reserve(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            let hi = HEX_VAL[pair[0] as usize];
            let lo = HEX_VAL[pair[1] as usize];
            if (hi | lo) == 0xFF {
                out.truncate(start_len);
                return Err(format!("bad hex byte {:?}", &rest[..]));
            }
            out.push((hi << 4) | lo);
        }
        return Ok(());
    }
    // Wrapped path: ignore whitespace tokens between hex nibbles.
    out.reserve(bytes.len() / 2);
    let mut high: Option<u8> = None;
    for &b in bytes {
        if b.is_ascii_whitespace() {
            continue;
        }
        let d = HEX_VAL[b as usize];
        if d == 0xFF {
            out.truncate(start_len);
            return Err("bad hex byte".into());
        }
        if let Some(hi) = high.take() {
            out.push((hi << 4) | d);
        } else {
            high = Some(d);
        }
    }
    if high.is_some() {
        out.truncate(start_len);
        return Err("odd hex byte string".into());
    }
    Ok(())
}

/// Computes the 1-based logical line number (after joining wrapped `[trace.` lines)
/// for a byte offset inside `log`. Called only on the cold error path.
#[cold]
fn logical_line_at(log: &str, byte_pos: usize) -> usize {
    let mut count = 0usize;
    let mut prev_open_trace = false;
    for l in log[..byte_pos].lines() {
        if prev_open_trace && l.starts_with("  ") {
            if l.trim_end().ends_with('"') {
                prev_open_trace = false;
            }
            continue;
        }
        count += 1;
        prev_open_trace = l.contains("[trace.") && !l.trim_end().ends_with('"');
    }
    count + 1
}

impl Trace {
    /// Parses a trace file: one event per line, `#` comments, blank lines.
    pub fn parse(text: &str) -> Result<Trace, ParseError> {
        let mut t = Trace {
            meta: BTreeMap::new(),
            events: Vec::with_capacity((text.len() / 16).min(1 << 20)),
        };
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            if has_disallowed_control(line) {
                return Err(ParseError { line: n + 1, what: "control character in trace".into() });
            }
            t.push_words(line).map_err(|what| ParseError { line: n + 1, what })?;
        }
        Ok(t)
    }

    /// Reads a trace file from disk.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Trace, String> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        Trace::parse(&text).map_err(|e| format!("{}: {e}", p.display()))
    }

    /// Collects the `[trace.NAME]` lines of a log (Tether log, `hw save` report,
    /// serial capture) into a trace. Lines may carry any prefix. A missing line
    /// (a gap in `s=`) is an error naming the gap: a trace with a hole would
    /// replay as a different device.
    pub fn from_log(log: &str, name: &str) -> Result<Trace, ParseError> {
        let open = format!("[trace.{name}] ");
        let mut t = Trace::default();
        let mut next = 0u64;
        let mut first_line: Option<String> = None;
        let mut merged = String::new();
        let log_bytes = log.as_bytes();
        let mut scan_pos = 0usize;

        while let Some(rel) = log[scan_pos..].find(&open) {
            let match_pos = scan_pos + rel;
            let line_start = log[..match_pos].rfind('\n').map_or(0, |i| i + 1);
            let mut line_end = log[match_pos..].find('\n').map_or(log.len(), |i| match_pos + i);
            let raw = log[line_start..line_end].strip_suffix('\r').unwrap_or(&log[line_start..line_end]);
            let raw_trimmed = raw.trim_end();

            let line: &str = if !raw_trimmed.ends_with('"')
                && line_end < log.len()
                && log[line_end + 1..].starts_with("  ")
            {
                merged.clear();
                merged.push_str(raw_trimmed);
                let mut cur = line_end + 1;
                while cur < log.len() && !merged.ends_with('"') {
                    let nl = log[cur..].find('\n').map_or(log.len(), |i| cur + i);
                    let cont = log[cur..nl].strip_suffix('\r').unwrap_or(&log[cur..nl]);
                    if !cont.starts_with("  ") {
                        break;
                    }
                    merged.push(' ');
                    merged.push_str(cont.trim());
                    line_end = nl;
                    cur = if nl < log.len() { nl + 1 } else { log.len() };
                }
                merged.as_str()
            } else {
                raw
            };
            scan_pos = if line_end < log_bytes.len() { line_end + 1 } else { log_bytes.len() };

            let Some(at) = line.find(&open) else { continue };
            let rest = &line[at + open.len()..];
            if rest.starts_with("end=") {
                for kv in rest.split_whitespace() {
                    if let Some(d) = kv.strip_prefix("dropped=") {
                        if d != "0" { t.meta.insert("dropped".into(), d.into()); }
                    }
                }
                continue;
            }
            // A cut or wrapped line (a screen echo of the log) is never whole.
            let rest = rest.trim_end();
            if !rest.ends_with('"') { continue; }
            let err = |what: String| ParseError { line: logical_line_at(log, line_start), what };
            let seq = rest.strip_prefix("s=")
                .and_then(|r| r.split(' ').next())
                .and_then(|s| parse_dec64(s).ok())
                .ok_or_else(|| err("no s=".into()))?;
            // A log that shows the same lines twice (a `hw` query echoing the
            // boot log) repeats a line already taken: skip it.
            // Spindle cuts echoed lines at the screen width, so an echo of a
            // line already taken (below the next `s`, not a restart at 0) is skipped.
            if (seq > 0 && seq < next) || (seq == 0 && first_line.as_deref() == Some(rest)) {
                continue;
            }
            if seq == 0 && next != 0 {
                // A second session of the same driver (it restarted): keep the
                // newest whole one.
                t = Trace::default();
                next = 0;
                first_line = None;
            }
            if seq != next {
                return Err(err(format!(
                    "line s={seq} came after s={}; {} line(s) lost",
                    next.wrapping_sub(1) as i64,
                    seq.saturating_sub(next)
                )));
            }
            next = next.checked_add(1).ok_or_else(|| err("sequence overflow".into()))?;
            if first_line.is_none() {
                first_line = Some(rest.to_string());
            }
            let body = rest.split_once(" e=").map(|(_, e)| e.trim().trim_matches('"')).ok_or_else(|| err("no e=".into()))?;
            if has_disallowed_control(body) {
                return Err(err("control character in trace".into()));
            }
            for ev in body.split(';') {
                if ev.is_empty() { continue; }
                t.push_words(ev).map_err(err)?;
            }
        }
        Ok(t)
    }

    #[inline]
    fn push_words(&mut self, line: &str) -> Result<(), String> {
        let line = line.trim_start_matches([' ', '\t']);
        if line.is_empty() {
            return Ok(());
        }
        let (word, rest) = match line.find([' ', '\t']) {
            Some(pos) => (&line[..pos], &line[pos + 1..]),
            None => (line, ""),
        };
        let mut it = Words::new(rest);
        let ev = match word {
            "r" => Ev::Read(hex32(it.next())?, hex32(it.next())?),
            "R" => {
                let (off, val, n) = (hex32(it.next())?, hex32(it.next())?, hex32(it.next())?);
                if n == 0 || n > MAX_RUN { return Err(format!("read run of {n} (1..={MAX_RUN})")); }
                if it.has_more() { return Err("extra words".into()); }
                self.events.extend(core::iter::repeat_n(Ev::Read(off, val), n as usize));
                return Ok(());
            }
            "w" => Ev::Write(hex32(it.next())?, hex32(it.next())?),
            "c" => Ev::CfgRead(hex32(it.next())?, hex32(it.next())?),
            "C" => Ev::CfgWrite(hex32(it.next())?, hex32(it.next())?),
            "i" => Ev::Irq(hex64(it.next())?),
            "t" => Ev::Time(parse_dec64_bytes(it.next().ok_or("missing time")?)?),
            "d" | "d+" => {
                let trimmed = rest.trim_start();
                let (off_str, blob_rest) = match trimmed.find(|c: char| c.is_ascii_whitespace()) {
                    Some(pos) => (&trimmed[..pos], trimmed[pos..].trim()),
                    None => (trimmed, ""),
                };
                if off_str.is_empty() {
                    return Err("missing number".into());
                }
                let off = parse_hex64(off_str)?;
                if word == "d+" {
                    match self.events.last_mut() {
                        Some(Ev::Dma(start, have)) if start.checked_add(have.len() as u64) == Some(off) => {
                            decode_hex_words_into(blob_rest, have)?;
                            return Ok(());
                        }
                        _ => return Err("d+ without the d it continues".into()),
                    }
                }
                let mut bytes = Vec::new();
                decode_hex_words_into(blob_rest, &mut bytes)?;
                self.events.push(Ev::Dma(off, bytes));
                return Ok(());
            }
            "m" => {
                self.events.push(Ev::Mark(rest.to_string()));
                return Ok(());
            }
            "@" => {
                let rest = rest.trim_start_matches([' ', '\t']);
                let (k, v) = match rest.find([' ', '\t']) {
                    Some(pos) => (&rest[..pos], &rest[pos + 1..]),
                    None => (rest, ""),
                };
                self.meta.insert(k.to_string(), v.to_string());
                return Ok(());
            }
            w => return Err(format!("unknown event word {w:?}")),
        };
        if it.has_more() { return Err("extra words".into()); }
        self.events.push(ev);
        Ok(())
    }

    /// A fact recorded with the session (`@ KEY VALUE`).
    pub fn meta(&self, key: &str) -> Option<&str> { self.meta.get(key).map(String::as_str) }
    /// A fact that is a hex number.
    pub fn meta_hex(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(|v| parse_hex64(v.trim_start_matches("0x")).ok())
    }

    /// The trace file text: facts first, then one event per line.
    pub fn to_text(&self) -> String {
        let cap = 32usize
            .saturating_add(self.meta.len().saturating_mul(24))
            .saturating_add(self.events.len().saturating_mul(14));
        let mut out = String::with_capacity(cap);
        out.push_str("# harness-trace 1\n");
        for (k, v) in &self.meta {
            let _ = trace::write_event(&mut out, &Event::Meta(k, v));
            out.push('\n');
        }
        let mut i = 0;
        while i < self.events.len() {
            let e = &self.events[i];
            let mut n = 1;
            if let Ev::Read(..) = e {
                while self.events.get(i + n) == Some(e) && n < MAX_RUN as usize { n += 1; }
            }
            let ev = match (e, n) {
                (Ev::Read(o, v), n) if n > 1 => Event::ReadRun { off: *o, val: *v, n: n as u32 },
                _ => e.as_event(),
            };
            let _ = trace::write_event(&mut out, &ev);
            out.push('\n');
            i += n;
        }
        out
    }

    /// Steps (`m` marks) in order.
    pub fn marks(&self) -> Vec<&str> { self.events.iter().filter_map(|e| if let Ev::Mark(m) = e { Some(m.as_str()) } else { None }).collect() }
    pub fn reads(&self) -> usize { self.events.iter().filter(|e| matches!(e, Ev::Read(..) | Ev::CfgRead(..))).count() }
}

impl Ev {
    pub fn as_event(&self) -> Event<'_> {
        match self {
            Ev::Read(o, v) => Event::Read { off: *o, val: *v },
            Ev::Write(o, v) => Event::Write { off: *o, val: *v },
            Ev::CfgRead(o, v) => Event::CfgRead { off: *o, val: *v },
            Ev::CfgWrite(o, v) => Event::CfgWrite { off: *o, val: *v },
            Ev::Irq(b) => Event::Irq(*b),
            Ev::Time(t) => Event::Time(*t),
            Ev::Dma(o, b) => Event::Dma { off: *o, bytes: b },
            Ev::Mark(m) => Event::Mark(m),
        }
    }
    fn from_event(e: &Event) -> Option<Ev> {
        Some(match *e {
            Event::Read { off, val } => Ev::Read(off, val),
            Event::ReadRun { .. } => return None,
            Event::Write { off, val } => Ev::Write(off, val),
            Event::CfgRead { off, val } => Ev::CfgRead(off, val),
            Event::CfgWrite { off, val } => Ev::CfgWrite(off, val),
            Event::Irq(b) => Ev::Irq(b),
            Event::Time(t) => Ev::Time(t),
            Event::Dma { off, bytes } | Event::DmaMore { off, bytes } => Ev::Dma(off, bytes.to_vec()),
            Event::Mark(m) => Ev::Mark(m.to_string()),
            Event::Meta(..) => return None,
        })
    }
}

/// Records straight into a [`Trace`] (host tests: record a run against a model,
/// play it back against a changed driver).
impl TraceSink for Trace {
    fn event(&mut self, e: &Event) {
        if let Event::Meta(k, v) = *e { self.meta.insert(k.to_string(), v.to_string()); return; }
        if let (Event::DmaMore { off, bytes }, Some(Ev::Dma(start, have))) = (*e, self.events.last_mut()) {
            if start.checked_add(have.len() as u64) == Some(off) { have.extend_from_slice(bytes); return; }
        }
        if let Event::ReadRun { off, val, n } = *e {
            self.events.extend(core::iter::repeat_n(Ev::Read(off, val), n.min(MAX_RUN) as usize));
            return;
        }
        if let Some(ev) = Ev::from_event(e) { self.events.push(ev); }
    }
}

/// How strictly a [`Player`] holds the driver to the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Strict, Loose }

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(u8)]
enum Sp { M = 0, C = 1 }

#[inline]
fn pack_reg(sp: Sp, off: u32) -> u64 { ((sp as u64) << 32) | (off as u64) }

#[inline]
fn unpack_reg(key: u64) -> (Sp, u32) {
    (if (key >> 32) == 0 { Sp::M } else { Sp::C }, key as u32)
}

/// Open-addressed power-of-2 index table mapping any `u64` key -> `u32` slot index.
/// Empty slots use `val == u32::MAX`, so all `u64` keys (including `0` and `u64::MAX`) are valid.
#[derive(Default)]
struct U64IndexMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    len: usize,
    mask: usize,
    shift: u32,
}

impl U64IndexMap {
    fn with_cap(cap: usize) -> Self {
        let cap = cap.next_power_of_two().max(16);
        U64IndexMap {
            keys: vec![0; cap],
            vals: vec![u32::MAX; cap],
            len: 0,
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
        }
    }

    #[inline]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        if self.vals.is_empty() { return None; }
        let mut idx = self.slot(key);
        loop {
            let v = self.vals[idx];
            if v == u32::MAX { return None; }
            if self.keys[idx] == key { return Some(v); }
            idx = (idx + 1) & self.mask;
        }
    }

    fn insert(&mut self, key: u64, val: u32) {
        debug_assert!(val != u32::MAX);
        if self.vals.is_empty() {
            *self = Self::with_cap(16);
        } else if (self.len + 1) * 2 > self.vals.len() {
            self.grow();
        }
        let mut idx = self.slot(key);
        loop {
            let v = self.vals[idx];
            if v == u32::MAX {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return;
            }
            if self.keys[idx] == key {
                self.vals[idx] = val;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let mut next = Self::with_cap(self.vals.len() * 2);
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if v != u32::MAX {
                next.insert(k, v);
            }
        }
        *self = next;
    }
}

/// Open-addressed power-of-2 set of `(packed_reg, value)` pairs.
/// Valid packed register keys have bit 63 == 0, so `u64::MAX` is an exact empty sentinel.
#[derive(Default)]
struct WriteSet {
    keys: Vec<u64>,
    vals: Vec<u32>,
    len: usize,
    mask: usize,
    shift: u32,
}

impl WriteSet {
    const EMPTY: u64 = u64::MAX;

    fn with_cap(cap: usize) -> Self {
        let cap = cap.next_power_of_two().max(16);
        WriteSet {
            keys: vec![Self::EMPTY; cap],
            vals: vec![0; cap],
            len: 0,
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
        }
    }

    #[inline]
    fn slot(&self, key: u64, val: u32) -> usize {
        let mix = (key ^ (val as u64).wrapping_mul(0x517c_c1b7_2722_0a95)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (mix >> self.shift) as usize
    }

    #[inline]
    fn contains(&self, key: u64, val: u32) -> bool {
        if self.keys.is_empty() { return false; }
        let mut idx = self.slot(key, val);
        loop {
            let k = self.keys[idx];
            if k == Self::EMPTY { return false; }
            if k == key && self.vals[idx] == val { return true; }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Returns `true` if `(key, val)` was newly inserted.
    fn insert(&mut self, key: u64, val: u32) -> bool {
        debug_assert!(key != Self::EMPTY);
        if self.keys.is_empty() {
            *self = Self::with_cap(16);
        } else if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mut idx = self.slot(key, val);
        loop {
            let k = self.keys[idx];
            if k == Self::EMPTY {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return true;
            }
            if k == key && self.vals[idx] == val {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let mut next = Self::with_cap(self.keys.len() * 2);
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if k != Self::EMPTY {
                next.insert(k, v);
            }
        }
        *self = next;
    }
}

/// RLE-compressed recorded answers + served count + DMA waiters for one register.
#[derive(Default)]
struct Answers {
    runs: Vec<(u32, u32)>,
    run_head: usize,
    total_recorded: usize,
    served: usize,
    last: Option<u32>,
    /// DMA slot indices gated on `(this_reg, k)`, in non-decreasing `k` order.
    dma_waiters: Vec<(usize, u32)>,
    dma_wait_pos: usize,
}

impl Answers {
    #[inline]
    fn push(&mut self, val: u32) {
        if let Some((v, n)) = self.runs.last_mut() {
            if *v == val && *n < u32::MAX {
                *n += 1;
                self.total_recorded += 1;
                return;
            }
        }
        self.runs.push((val, 1));
        self.total_recorded += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        let (val, count) = self.runs.get_mut(self.run_head)?;
        let v = *val;
        *count -= 1;
        if *count == 0 {
            self.run_head += 1;
        }
        self.last = Some(v);
        self.served += 1;
        Some(v)
    }
}

/// Compact representation of expected strict-mode accesses (zero DMA/Mark cloning).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum OpKind { Read, Write, CfgRead, CfgWrite }

#[derive(Clone, Copy, Debug)]
struct StrictRun {
    event_idx: usize,
    kind: OpKind,
    off: u32,
    val: u32,
    count: u32,
}

/// When an interrupt, clock reading or DMA reply of the recording comes due:
/// once the register read just before it has been answered (its `k`th read of
/// `reg_id`, where `u32::MAX` means no preceding read).
#[derive(Clone, Copy, Debug)]
struct Gate { reg_id: u32, k: usize, seq: usize }

struct DmaSlot {
    off: u64,
    queue: VecDeque<(Gate, Vec<u8>)>,
    queued: bool,
}

struct State {
    mode: Mode,
    strict_ops: Vec<StrictRun>,
    strict_cursor: usize,
    strict_end_idx: usize,
    reg_map: U64IndexMap,
    answers: Vec<Answers>,
    total_remaining: usize,
    seen_writes: WriteSet,
    new_writes_seen: WriteSet,
    unrecorded_map: U64IndexMap,
    unrecorded_counts: Vec<(u64, usize)>,
    irqs: Vec<(Gate, u64)>,
    irq_head: usize,
    times: Vec<(Gate, u64)>,
    time_cursor: Cell<usize>,
    dma_map: U64IndexMap,
    dma_slots: Vec<DmaSlot>,
    dma_ready_slots: Vec<u32>,
    served: usize,
    extra_ms: u64,
    report: Report,
}

/// What a replay found. [`Report::exact`]: the driver did what it did on the
/// hardware. [`Report::faithful`]: every answer it needed came from the
/// hardware and it wrote nothing the hardware never saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub strict: bool,
    pub events: usize,
    pub reads_recorded: usize,
    pub reads_served: usize,
    /// Reads asked again after the register's recorded answers ran out (polls
    /// beyond the recording; answered with the last value).
    pub reads_beyond: usize,
    /// Strict play: the first access that differed, and how many did.
    pub first_divergence: Option<String>,
    pub divergences: usize,
    /// Registers read that the hardware was never asked about, with counts.
    pub unrecorded_reads: BTreeMap<String, usize>,
    /// Writes of values the hardware never saw at that register.
    pub new_writes: Vec<String>,
    /// Recorded reads the driver never asked for.
    pub unused_reads: usize,
}

impl Report {
    pub fn faithful(&self) -> bool { self.unrecorded_reads.is_empty() && self.new_writes.is_empty() }
    pub fn exact(&self) -> bool { self.faithful() && self.first_divergence.is_none() && self.unused_reads == 0 && self.reads_beyond == 0 }
    /// One `[replay] ...` record line, for test output and CI logs.
    pub fn line(&self, name: &str) -> String {
        format!(
            "[replay] trace={name} mode={} exact={} faithful={} reads={}/{} beyond={} unrecorded={} new_writes={} unused={} divergences={}",
            if self.strict { "strict" } else { "loose" },
            self.exact() as u8,
            self.faithful() as u8,
            self.reads_served,
            self.reads_recorded,
            self.reads_beyond,
            self.unrecorded_reads.values().sum::<usize>(),
            self.new_writes.len(),
            self.unused_reads,
            self.divergences
        )
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.line("-"))?;
        if let Some(d) = &self.first_divergence { writeln!(f, "  first divergence: {d}")?; }
        for (r, n) in self.unrecorded_reads.iter().take(16) { writeln!(f, "  unrecorded read {r} x{n}")?; }
        for w in self.new_writes.iter().take(16) { writeln!(f, "  new write {w}")?; }
        Ok(())
    }
}

fn sp_name(sp: Sp) -> &'static str { match sp { Sp::M => "reg", Sp::C => "cfg" } }

fn fmt_op(kind: OpKind, off: u32, val: u32) -> String {
    match kind {
        OpKind::Read => format!("read reg {off:#x}"),
        OpKind::CfgRead => format!("read cfg {off:#x}"),
        OpKind::Write => format!("write reg {off:#x}={val:#x}"),
        OpKind::CfgWrite => format!("write cfg {off:#x}={val:#x}"),
    }
}

impl State {
    fn new(trace: &Trace, mode: Mode) -> State {
        let strict = mode == Mode::Strict;
        let mut s = State {
            mode,
            strict_ops: Vec::new(),
            strict_cursor: 0,
            strict_end_idx: trace.events.len(),
            reg_map: U64IndexMap::default(),
            answers: Vec::new(),
            total_remaining: 0,
            seen_writes: WriteSet::default(),
            new_writes_seen: WriteSet::default(),
            unrecorded_map: U64IndexMap::default(),
            unrecorded_counts: Vec::new(),
            irqs: Vec::new(),
            irq_head: 0,
            times: Vec::new(),
            time_cursor: Cell::new(0),
            dma_map: U64IndexMap::default(),
            dma_slots: Vec::new(),
            dma_ready_slots: Vec::new(),
            served: 0,
            extra_ms: 0,
            report: Report { strict, events: trace.events.len(), ..Report::default() },
        };
        let mut reads = 0usize;
        let mut gate = Gate { reg_id: u32::MAX, k: 0, seq: 0 };
        for (seq, e) in trace.events.iter().enumerate() {
            gate.seq = seq;
            match e {
                Ev::Read(o, v) | Ev::CfgRead(o, v) => {
                    let sp = if matches!(e, Ev::Read(..)) { Sp::M } else { Sp::C };
                    let key = pack_reg(sp, *o);
                    let reg_id = match s.reg_map.get(key) {
                        Some(id) => id,
                        None => {
                            let id = s.answers.len() as u32;
                            s.answers.push(Answers::default());
                            s.reg_map.insert(key, id);
                            id
                        }
                    };
                    let a = &mut s.answers[reg_id as usize];
                    a.push(*v);
                    gate = Gate { reg_id, k: a.total_recorded, seq };
                    reads += 1;
                    if strict {
                        let kind = if sp == Sp::M { OpKind::Read } else { OpKind::CfgRead };
                        if let Some(last) = s.strict_ops.last_mut() {
                            if last.kind == kind
                                && last.off == *o
                                && last.event_idx.checked_add(last.count as usize) == Some(seq)
                                && last.count < u32::MAX
                            {
                                last.count += 1;
                                continue;
                            }
                        }
                        s.strict_ops.push(StrictRun { event_idx: seq, kind, off: *o, val: *v, count: 1 });
                    }
                }
                Ev::Write(o, v) | Ev::CfgWrite(o, v) => {
                    let sp = if matches!(e, Ev::Write(..)) { Sp::M } else { Sp::C };
                    s.seen_writes.insert(pack_reg(sp, *o), *v);
                    if strict {
                        let kind = if sp == Sp::M { OpKind::Write } else { OpKind::CfgWrite };
                        s.strict_ops.push(StrictRun { event_idx: seq, kind, off: *o, val: *v, count: 1 });
                    }
                }
                Ev::Irq(b) => s.irqs.push((gate, *b)),
                Ev::Time(t) => s.times.push((gate, *t)),
                Ev::Dma(o, b) => {
                    let slot_idx = match s.dma_map.get(*o) {
                        Some(idx) => idx,
                        None => {
                            let idx = s.dma_slots.len() as u32;
                            s.dma_slots.push(DmaSlot { off: *o, queue: VecDeque::new(), queued: false });
                            s.dma_map.insert(*o, idx);
                            idx
                        }
                    };
                    let slot = &mut s.dma_slots[slot_idx as usize];
                    slot.queue.push_back((gate, b.clone()));
                    if gate.reg_id == u32::MAX {
                        if !slot.queued {
                            slot.queued = true;
                            s.dma_ready_slots.push(slot_idx);
                        }
                    } else {
                        s.answers[gate.reg_id as usize].dma_waiters.push((gate.k, slot_idx));
                    }
                }
                Ev::Mark(_) => {}
            }
        }
        s.total_remaining = reads;
        s.report.reads_recorded = reads;
        s
    }

    /// Strict play: checks next recorded access against `(kind, off, val)`.
    #[inline]
    fn strict_step(&mut self, kind: OpKind, off: u32, val: u32) -> bool {
        if let Some(op) = self.strict_ops.get_mut(self.strict_cursor) {
            let same = match (op.kind, kind) {
                (OpKind::Read, OpKind::Read) | (OpKind::CfgRead, OpKind::CfgRead) => op.off == off,
                (a, b) => a == b && op.off == off && op.val == val,
            };
            if same {
                if op.count > 1 {
                    op.event_idx += 1;
                    op.count -= 1;
                } else {
                    self.strict_cursor += 1;
                }
                return true;
            }
            let ev_idx = op.event_idx;
            let got_kind = op.kind;
            let got_off = op.off;
            let got_val = op.val;
            self.record_divergence(ev_idx, kind, off, val, Some((got_kind, got_off, got_val)));
        } else {
            self.record_divergence(self.strict_end_idx, kind, off, val, None);
        }
        false
    }

    #[cold]
    fn record_divergence(&mut self, ev_idx: usize, kind: OpKind, off: u32, val: u32, got: Option<(OpKind, u32, u32)>) {
        self.report.divergences += 1;
        if self.report.first_divergence.is_none() {
            let got_str = match got {
                Some((gk, go, gv)) => fmt_op(gk, go, gv),
                None => "the end".to_string(),
            };
            self.report.first_divergence = Some(format!(
                "event {ev_idx}: driver did {}, hardware log has {got_str}",
                fmt_op(kind, off, val)
            ));
        }
        self.mode = Mode::Loose;
    }

    #[inline]
    fn read(&mut self, sp: Sp, off: u32) -> u32 {
        if self.mode == Mode::Strict {
            let kind = if sp == Sp::M { OpKind::Read } else { OpKind::CfgRead };
            self.strict_step(kind, off, 0);
        }
        let key = pack_reg(sp, off);
        let Some(reg_id) = self.reg_map.get(key) else {
            self.record_unrecorded_read(key);
            self.extra_ms = self.extra_ms.saturating_add(1);
            return GONE;
        };
        let a = &mut self.answers[reg_id as usize];
        match a.pop() {
            Some(v) => {
                self.served += 1;
                self.total_remaining -= 1;
                self.report.reads_served += 1;
                // Wake any DMA slots gated on this read count.
                let new_served = a.served;
                while let Some(&(k, slot_idx)) = a.dma_waiters.get(a.dma_wait_pos) {
                    if k > new_served { break; }
                    a.dma_wait_pos += 1;
                    let slot = &mut self.dma_slots[slot_idx as usize];
                    if !slot.queued {
                        slot.queued = true;
                        self.dma_ready_slots.push(slot_idx);
                    }
                }
                v
            }
            None => {
                self.report.reads_beyond += 1;
                // Past the recording on this register, time moves on its own so
                // the driver's own timeouts still end the wait.
                self.extra_ms = self.extra_ms.saturating_add(1);
                a.last.unwrap_or(GONE)
            }
        }
    }

    #[cold]
    fn record_unrecorded_read(&mut self, key: u64) {
        if let Some(idx) = self.unrecorded_map.get(key) {
            self.unrecorded_counts[idx as usize].1 += 1;
        } else {
            let idx = self.unrecorded_counts.len() as u32;
            self.unrecorded_counts.push((key, 1));
            self.unrecorded_map.insert(key, idx);
        }
    }

    #[inline]
    fn write(&mut self, sp: Sp, off: u32, val: u32) {
        if self.mode == Mode::Strict {
            let kind = if sp == Sp::M { OpKind::Write } else { OpKind::CfgWrite };
            self.strict_step(kind, off, val);
        }
        let key = pack_reg(sp, off);
        if !self.seen_writes.contains(key, val) && self.new_writes_seen.insert(key, val) {
            self.report.new_writes.push(format!("{} {off:#x}={val:#x}", sp_name(sp)));
        }
    }

    fn take_irq(&mut self) -> u64 {
        let mut bits = 0;
        while let Some(&(g, b)) = self.irqs.get(self.irq_head) {
            if !self.due(g) { break; }
            bits |= b;
            self.irq_head += 1;
        }
        bits
    }

    #[inline]
    fn due(&self, g: Gate) -> bool {
        g.reg_id == u32::MAX || self.answers[g.reg_id as usize].served >= g.k
    }

    #[inline]
    fn now(&self) -> u64 {
        let mut i = self.time_cursor.get();
        while let Some(&(g, _)) = self.times.get(i) {
            if !self.due(g) { break; }
            i += 1;
        }
        self.time_cursor.set(i);
        let base = if i == 0 { self.times.first().map_or(0, |t| t.1) } else { self.times[i - 1].1 };
        base.saturating_add(self.extra_ms)
    }

    fn sleep(&mut self, ms: u64) {
        // While the recording still has clock readings ahead, time follows it;
        // past them, a sleep moves the clock.
        let ahead = self.times.last().is_some_and(|&(g, _)| !self.due(g));
        if !ahead { self.extra_ms = self.extra_ms.saturating_add(ms.max(1)); }
    }

    fn dma_due(&mut self) -> Vec<(u64, Vec<u8>)> {
        if self.dma_ready_slots.is_empty() {
            return Vec::new();
        }
        let ready = core::mem::take(&mut self.dma_ready_slots);
        let mut out: Vec<(usize, u64, Vec<u8>)> = Vec::with_capacity(ready.len());
        for slot_idx in ready {
            let s_idx = slot_idx as usize;
            self.dma_slots[s_idx].queued = false;
            let off = self.dma_slots[s_idx].off;
            while let Some(&(g, _)) = self.dma_slots[s_idx].queue.front() {
                if !self.due(g) { break; }
                let (g, b) = self.dma_slots[s_idx].queue.pop_front().unwrap();
                out.push((g.seq, off, b));
            }
        }
        if out.len() > 1 {
            out.sort_by_key(|&(seq, off, _)| (seq, off));
        }
        out.into_iter().map(|(_, off, b)| (off, b)).collect()
    }

    fn dma(&mut self, off: u64) -> Option<Vec<u8>> {
        let slot_idx = self.dma_map.get(off)?;
        let s_idx = slot_idx as usize;
        let g = self.dma_slots[s_idx].queue.front()?.0;
        if !self.due(g) { return None; }
        let (_, bytes) = self.dma_slots[s_idx].queue.pop_front()?;
        // If another reply is now at the front and already due, make sure dma_due sees it.
        if let Some(&(next_g, _)) = self.dma_slots[s_idx].queue.front() {
            if self.due(next_g) && !self.dma_slots[s_idx].queued {
                self.dma_slots[s_idx].queued = true;
                self.dma_ready_slots.push(slot_idx);
            }
        }
        Some(bytes)
    }
}

/// Plays one trace. Hand its [`ReplayRegs`], [`ReplayIrq`], [`ReplayClock`]
/// (and [`Player::dma`] answers) to the driver, run it, then read the
/// [`Report`]. All of them share one position in the recording.
#[derive(Clone)]
pub struct Player { st: Rc<RefCell<State>> }

impl Player {
    pub fn new(trace: &Trace, mode: Mode) -> Player { Player { st: Rc::new(RefCell::new(State::new(trace, mode))) } }
    /// The device's registers as the hardware answered.
    pub fn regs(&self) -> ReplayRegs { ReplayRegs { st: self.st.clone(), sp: Sp::M } }
    /// Its PCI config space as the hardware answered.
    pub fn config(&self) -> ReplayRegs { ReplayRegs { st: self.st.clone(), sp: Sp::C } }
    pub fn irq(&self) -> ReplayIrq { ReplayIrq { st: self.st.clone() } }
    pub fn clock(&self) -> ReplayClock { ReplayClock { st: self.st.clone() } }
    /// The bytes the device had left in DMA memory at `off` by this point of the
    /// run, if the recording has a reply there (each reply is handed out once).
    pub fn dma(&self, off: u64) -> Option<Vec<u8>> { self.st.borrow_mut().dma(off) }
    /// Every DMA reply due by this point of the run, oldest first, each handed
    /// out once: for drivers that read DMA memory through pointers, copy these
    /// into the host's pool after each register read (a ring the device fills).
    pub fn dma_due(&self) -> Vec<(u64, Vec<u8>)> { self.st.borrow_mut().dma_due() }
    /// The report so far (recorded reads never asked for count as unused).
    pub fn report(&self) -> Report {
        let st = self.st.borrow();
        let mut r = st.report.clone();
        r.unused_reads = st.total_remaining;
        if !st.unrecorded_counts.is_empty() {
            for &(key, count) in &st.unrecorded_counts {
                let (sp, off) = unpack_reg(key);
                r.unrecorded_reads.insert(format!("{} {off:#x}", sp_name(sp)), count);
            }
        }
        r
    }
}

/// Registers answered from the recording (see [`Mode`]).
pub struct ReplayRegs { st: Rc<RefCell<State>>, sp: Sp }
impl Regs for ReplayRegs {
    #[inline]
    fn read32(&mut self, offset: u32) -> u32 { self.st.borrow_mut().read(self.sp, offset) }
    #[inline]
    fn write32(&mut self, offset: u32, value: u32) { self.st.borrow_mut().write(self.sp, offset, value) }
}

/// Interrupt bits as they arrived on the hardware: a take returns the bits
/// recorded up to this point of the run.
pub struct ReplayIrq { st: Rc<RefCell<State>> }
impl Irq for ReplayIrq {
    fn unmask(&mut self, _vector: u8) -> Result<(), Error> { Ok(()) }
    fn mask(&mut self, _vector: u8) -> Result<(), Error> { Ok(()) }
    fn take(&mut self) -> u64 { self.st.borrow_mut().take_irq() }
}

/// The clock the driver saw on the hardware, by position in the run; past the
/// recording it moves with sleeps and extra polls, so timeouts still end.
pub struct ReplayClock { st: Rc<RefCell<State>> }
impl ReplayClock {
    #[inline]
    pub fn now(&self) -> u64 { self.st.borrow().now() }
}
impl Clock for ReplayClock {
    #[inline]
    fn now_ms(&mut self) -> u64 { self.st.borrow().now() }
    fn sleep_ms(&mut self, ms: u64) { self.st.borrow_mut().sleep(ms) }
}

/// Every `*.trace` file in `dir` whose name starts with `prefix`, sorted, so a
/// driver crate's test plays every recording filed for it. A missing folder is
/// an empty list.
pub fn traces_in(dir: impl AsRef<std::path::Path>, prefix: &str) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "trace")
            && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)))
        .collect();
    v.sort();
    v
}

/// The repository's `hw-reports/traces` folder, found from a crate's
/// `CARGO_MANIFEST_DIR` (walks up to the workspace root).
pub fn traces_root(manifest_dir: &str) -> std::path::PathBuf {
    let mut p = std::path::PathBuf::from(manifest_dir);
    loop {
        let t = p.join("hw-reports").join("traces");
        if t.is_dir() || !p.pop() { return t; }
    }
}
