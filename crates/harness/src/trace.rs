// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hardware traces: what a real device answered, written down so a host test
//! can play it back.
//!
//! A driver on a real machine runs with a [`Recorder`] around its registers (and
//! [`Tap`] calls for interrupts, time, DMA replies and firmware answers). Every
//! access becomes one [`Event`]. On SexOS the events go out as record lines
//! through a [`LineBatcher`]:
//!
//! ```text
//! [trace.wifi] s=0 e="@ dev 8086:2725;@ sub 1a56:1673;m boot"
//! [trace.wifi] s=1 e="r 24 421;w 24 4;t 12;r 0 80000001;i 1"
//! [trace.wifi] end=1 events=7 dropped=0
//! ```
//!
//! `scripts/replay/extract.py` (or [`crate::replay::Trace::from_log`]) turns a
//! Tether log or a `hw save` report holding such lines into a trace file under
//! `hw-reports/traces/<machine>/`, one event per line in the same words:
//!
//! | Word | Meaning |
//! |---|---|
//! | `r OFF VAL` / `w OFF VAL` | register read (what the device answered) / write |
//! | `R OFF VAL N` | the same read answered the same `N` times in a row (a poll loop) |
//! | `c OFF VAL` / `C OFF VAL` | PCI config space read / write |
//! | `i BITS` | interrupt bits the driver took (only non-zero takes) |
//! | `t MS` | the driver's clock said `MS` |
//! | `d OFF HEX` / `d+ OFF HEX` | bytes the device left in DMA memory at `OFF` (continued) |
//! | `m TEXT` | a mark: the driver's own step name |
//! | `@ KEY VALUE` | a fact about the session (device ids, firmware, parameters) |
//!
//! Numbers are lower-case hex without `0x`, except `t` (decimal milliseconds).
//! [`crate::replay::Player`] plays a trace back to the same driver code on the
//! host. See `docs/sdk/HARDWARE_REPLAY.md`.

use core::cell::RefCell;
use core::fmt::Write;

use crate::irq::Irq;
use crate::record::{Record, Sink, MAX_LINE};
use crate::regs::Regs;
use crate::wait::Clock;
use crate::error::Error;

/// One thing that happened between a driver and its device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event<'a> {
    Read { off: u32, val: u32 },
    /// `n` reads in a row of `off`, each answered `val` (a poll loop, sent as one event).
    ReadRun { off: u32, val: u32, n: u32 },
    Write { off: u32, val: u32 },
    CfgRead { off: u32, val: u32 },
    CfgWrite { off: u32, val: u32 },
    /// Interrupt bits taken (non-zero).
    Irq(u64),
    /// The driver's clock read, milliseconds.
    Time(u64),
    /// Bytes the device produced in DMA memory, as the driver read them.
    Dma { off: u64, bytes: &'a [u8] },
    /// The rest of the previous `Dma` (a reply longer than one record line).
    DmaMore { off: u64, bytes: &'a [u8] },
    /// The driver's step name.
    Mark(&'a str),
    /// A fact about the session.
    Meta(&'a str, &'a str),
}

/// Characters a mark or meta word may not hold (they separate events and
/// words); they become `_`.
fn clean_char(c: char) -> char { if c == ';' || c == '"' || c.is_whitespace() || c.is_control() { '_' } else { c } }
fn clean_text(c: char) -> char { if c == ';' || c == '"' || c.is_control() { '_' } else { c } }

/// Writes one event in trace words (no line end).
pub fn write_event<W: Write>(w: &mut W, e: &Event) -> core::fmt::Result {
    match *e {
        Event::Read { off, val } => write!(w, "r {off:x} {val:x}"),
        Event::ReadRun { off, val, n } => write!(w, "R {off:x} {val:x} {n:x}"),
        Event::Write { off, val } => write!(w, "w {off:x} {val:x}"),
        Event::CfgRead { off, val } => write!(w, "c {off:x} {val:x}"),
        Event::CfgWrite { off, val } => write!(w, "C {off:x} {val:x}"),
        Event::Irq(bits) => write!(w, "i {bits:x}"),
        Event::Time(ms) => write!(w, "t {ms}"),
        Event::Dma { off, bytes } | Event::DmaMore { off, bytes } => {
            w.write_str(if matches!(e, Event::Dma { .. }) { "d " } else { "d+ " })?;
            write!(w, "{off:x} ")?;
            for b in bytes { write!(w, "{b:02x}")?; }
            Ok(())
        }
        Event::Mark(text) => {
            w.write_str("m ")?;
            for c in text.chars() { w.write_char(clean_text(c))?; }
            Ok(())
        }
        Event::Meta(key, value) => {
            w.write_str("@ ")?;
            for c in key.chars() { w.write_char(clean_char(c))?; }
            w.write_char(' ')?;
            for c in value.chars() { w.write_char(clean_text(c))?; }
            Ok(())
        }
    }
}

/// Where trace events go.
pub trait TraceSink {
    fn event(&mut self, e: &Event);
}

impl<T: TraceSink + ?Sized> TraceSink for &mut T {
    fn event(&mut self, e: &Event) { (**self).event(e) }
}

/// A sink that keeps nothing: the same driver glue with tracing off.
pub struct Off;
impl TraceSink for Off { fn event(&mut self, _: &Event) {} }

/// Counts the bytes an event takes in trace words.
struct Count(usize);
impl Write for Count { fn write_str(&mut self, s: &str) -> core::fmt::Result { self.0 += s.len(); Ok(()) } }

/// Fixed buffer of one batch's events, `;`-separated.
struct Buf { b: [u8; MAX_LINE], n: usize }
impl Write for Buf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        if self.n + bytes.len() > self.b.len() { return Err(core::fmt::Error); }
        self.b[self.n..self.n + bytes.len()].copy_from_slice(bytes);
        self.n += bytes.len();
        Ok(())
    }
}

/// Packs events into `[trace.NAME] s=SEQ e="..."` record lines, as many per
/// line as fit, with no allocation. `s` counts lines from 0 so a lost line is
/// seen. After `budget` events the rest are counted, not sent, so a driver in a
/// tight poll loop cannot flood the log; [`LineBatcher::finish`] says how many.
pub struct LineBatcher<'t, S: Sink> {
    sink: S,
    tag: &'t str,
    buf: Buf,
    /// Room for events in one line once the tag and the `s=` are written.
    room: usize,
    seq: u32,
    sent: u32,
    dropped: u32,
    budget: u32,
    done: bool,
    /// A read not sent yet, and how many times in a row it came the same.
    run: Option<(u32, u32, u32)>,
}

impl<'t, S: Sink> LineBatcher<'t, S> {
    /// `tag` is the record tag, `trace.` and the driver's name (`trace.wifi`).
    pub fn new(sink: S, tag: &'t str, budget: u32) -> Self {
        // [tag] s=4294967295 e="..."
        let room = MAX_LINE.saturating_sub(tag.len() + 2 + 1 + 2 + 10 + 3 + 2);
        LineBatcher { sink, tag, buf: Buf { b: [0; MAX_LINE], n: 0 }, room: room.min(MAX_LINE), seq: 0, sent: 0, dropped: 0, budget, done: false, run: None }
    }
    pub fn sent(&self) -> u32 { self.sent }
    pub fn dropped(&self) -> u32 { self.dropped }
    /// Sends a held read (as `r`, or `R` for a run).
    fn end_run(&mut self) {
        let Some((off, val, n)) = self.run.take() else { return };
        let e = if n == 1 { Event::Read { off, val } } else { Event::ReadRun { off, val, n } };
        self.send(&e);
    }
    /// Sends the batch in hand (and a held read).
    pub fn flush_all(&mut self) { self.end_run(); self.flush(); }
    /// Sends the batch in hand.
    pub fn flush(&mut self) {
        if self.buf.n == 0 { return; }
        let text = core::str::from_utf8(&self.buf.b[..self.buf.n]).unwrap_or("");
        Record::new(self.tag).num("s", self.seq as u64).text("e", text).emit(&mut self.sink);
        self.seq = self.seq.wrapping_add(1);
        self.buf.n = 0;
    }
    /// Sends the batch in hand and the closing line. Later events are dropped.
    pub fn finish(&mut self) {
        if self.done { return; }
        self.end_run();
        self.flush();
        Record::new(self.tag).flag("end", true).num("events", self.sent as u64).num("dropped", self.dropped as u64).emit(&mut self.sink);
        self.done = true;
    }
    fn push(&mut self, e: &Event) -> bool {
        let mut c = Count(0);
        let _ = write_event(&mut c, e);
        let sep = usize::from(self.buf.n > 0);
        if self.buf.n + sep + c.0 > self.room { self.flush(); }
        if c.0 > self.room { return false; }
        let mark = self.buf.n;
        if self.buf.n > 0 && self.buf.write_char(';').is_err() { self.buf.n = mark; return false; }
        if write_event(&mut self.buf, e).is_err() { self.buf.n = mark; return false; }
        true
    }
}

impl<S: Sink> TraceSink for LineBatcher<'_, S> {
    fn event(&mut self, e: &Event) {
        if self.done { self.dropped = self.dropped.saturating_add(1); return; }
        // Poll loops: the same register answering the same value again and
        // again is one `R` event, however long the loop.
        if let Event::Read { off, val } = *e {
            match &mut self.run {
                Some((o, v, n)) if *o == off && *v == val && *n < u32::MAX => { *n += 1; return; }
                _ => { self.end_run(); self.run = Some((off, val, 1)); return; }
            }
        }
        self.end_run();
        self.send(e);
    }
}

impl<S: Sink> LineBatcher<'_, S> {
    fn send(&mut self, e: &Event) {
        if self.sent >= self.budget { self.dropped = self.dropped.saturating_add(1); return; }
        match *e {
            // DMA replies and long marks are cut to fit a line; the cut pieces
            // are `d+` so the reader joins them again.
            Event::Dma { off, bytes } | Event::DmaMore { off, bytes } => {
                let head = matches!(e, Event::Dma { .. });
                // "d+ " + 16 hex digits of offset + " " = 20, two hex digits a byte.
                let per = (self.room.saturating_sub(20) / 2).max(1);
                let mut at = 0;
                while at < bytes.len() || (at == 0 && bytes.is_empty()) {
                    let end = (at + per).min(bytes.len());
                    let piece = &bytes[at..end];
                    let ev = if at == 0 && head { Event::Dma { off, bytes: piece } } else { Event::DmaMore { off: off + at as u64, bytes: piece } };
                    if !self.push(&ev) { self.dropped = self.dropped.saturating_add(1); return; }
                    if bytes.is_empty() { break; }
                    at = end;
                }
                self.sent += 1;
            }
            Event::Mark(t) => { let t = &t[..floor_char(t, self.room.saturating_sub(4))]; if self.push(&Event::Mark(t)) { self.sent += 1 } else { self.dropped += 1 } }
            _ => { if self.push(e) { self.sent += 1 } else { self.dropped = self.dropped.saturating_add(1) } }
        }
    }
}

fn floor_char(s: &str, max: usize) -> usize {
    if s.len() <= max { return s.len(); }
    let mut n = max;
    while !s.is_char_boundary(n) { n -= 1; }
    n
}

/// The recording end of a trace, shared by the wrappers of one device's
/// registers, config space, interrupts and clock (a `RefCell`, so one sink keeps
/// one order). Also called directly from driver glue whose register trait is
/// not [`Regs`]: `tap.read(off, value)` after the real read.
pub struct Tap<'a, T: TraceSink> { sink: &'a RefCell<T> }

impl<T: TraceSink> Clone for Tap<'_, T> { fn clone(&self) -> Self { Tap { sink: self.sink } } }
impl<T: TraceSink> Copy for Tap<'_, T> {}

impl<'a, T: TraceSink> Tap<'a, T> {
    pub fn new(sink: &'a RefCell<T>) -> Self { Tap { sink } }
    pub fn event(&self, e: &Event) { if let Ok(mut s) = self.sink.try_borrow_mut() { s.event(e) } }
    /// Logs a register read and passes the value through.
    pub fn read(&self, off: u32, val: u32) -> u32 { self.event(&Event::Read { off, val }); val }
    pub fn write(&self, off: u32, val: u32) { self.event(&Event::Write { off, val }) }
    pub fn cfg_read(&self, off: u32, val: u32) -> u32 { self.event(&Event::CfgRead { off, val }); val }
    pub fn cfg_write(&self, off: u32, val: u32) { self.event(&Event::CfgWrite { off, val }) }
    /// Logs taken interrupt bits (nothing for 0) and passes them through.
    pub fn irq(&self, bits: u64) -> u64 { if bits != 0 { self.event(&Event::Irq(bits)) } bits }
    /// Logs a clock read and passes it through.
    pub fn time(&self, ms: u64) -> u64 { self.event(&Event::Time(ms)); ms }
    pub fn dma(&self, off: u64, bytes: &[u8]) { self.event(&Event::Dma { off, bytes }) }
    pub fn mark(&self, step: &str) { self.event(&Event::Mark(step)) }
    pub fn meta(&self, key: &str, value: &str) { self.event(&Event::Meta(key, value)) }
    /// Logs a fact whose value is a number (hex).
    pub fn meta_hex(&self, key: &str, value: u64) {
        let mut b = Buf { b: [0; MAX_LINE], n: 0 };
        let _ = write!(b, "{value:x}");
        self.meta(key, core::str::from_utf8(&b.b[..b.n]).unwrap_or("0"));
    }
}

/// Which space a [`Recorder`] logs: the register window or PCI config space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space { Mmio, Config }

/// Registers that log every access to a [`Tap`] and otherwise behave exactly
/// like the registers they wrap.
pub struct Recorder<'a, R: Regs, T: TraceSink> { inner: R, tap: Tap<'a, T>, space: Space }

impl<'a, R: Regs, T: TraceSink> Recorder<'a, R, T> {
    pub fn new(inner: R, tap: Tap<'a, T>) -> Self { Recorder { inner, tap, space: Space::Mmio } }
    pub fn config(inner: R, tap: Tap<'a, T>) -> Self { Recorder { inner, tap, space: Space::Config } }
    pub fn inner(&mut self) -> &mut R { &mut self.inner }
    pub fn into_inner(self) -> R { self.inner }
}

impl<R: Regs, T: TraceSink> Regs for Recorder<'_, R, T> {
    fn read32(&mut self, offset: u32) -> u32 {
        let v = self.inner.read32(offset);
        match self.space { Space::Mmio => self.tap.read(offset, v), Space::Config => self.tap.cfg_read(offset, v) }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        match self.space { Space::Mmio => self.tap.write(offset, value), Space::Config => self.tap.cfg_write(offset, value) }
        self.inner.write32(offset, value)
    }
}

/// Interrupts that log every non-empty take.
pub struct RecIrq<'a, I: Irq, T: TraceSink> { pub inner: I, tap: Tap<'a, T> }
impl<'a, I: Irq, T: TraceSink> RecIrq<'a, I, T> { pub fn new(inner: I, tap: Tap<'a, T>) -> Self { RecIrq { inner, tap } } }
impl<I: Irq, T: TraceSink> Irq for RecIrq<'_, I, T> {
    fn unmask(&mut self, vector: u8) -> Result<(), Error> { self.inner.unmask(vector) }
    fn mask(&mut self, vector: u8) -> Result<(), Error> { self.inner.mask(vector) }
    fn take(&mut self) -> u64 { let b = self.inner.take(); self.tap.irq(b) }
}

/// A clock that logs every reading, so replay gives the driver the same times.
pub struct RecClock<'a, C: Clock, T: TraceSink> { pub inner: C, tap: Tap<'a, T> }
impl<'a, C: Clock, T: TraceSink> RecClock<'a, C, T> { pub fn new(inner: C, tap: Tap<'a, T>) -> Self { RecClock { inner, tap } } }
impl<C: Clock, T: TraceSink> Clock for RecClock<'_, C, T> {
    fn now_ms(&mut self) -> u64 { let t = self.inner.now_ms(); self.tap.time(t) }
    fn sleep_ms(&mut self, ms: u64) { self.inner.sleep_ms(ms) }
}
