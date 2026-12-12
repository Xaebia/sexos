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

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::rc::Rc;

use crate::error::Error;
use crate::irq::Irq;
use crate::regs::{Regs, GONE};
use crate::trace::{self, Event, TraceSink};
use crate::wait::Clock;

/// Longest `R` run a trace may hold (a poll loop's bound, with room).
pub const MAX_RUN: u32 = 4_000_000;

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

fn hex32(s: Option<&str>) -> Result<u32, String> {
    let s = s.ok_or("missing number")?;
    u32::from_str_radix(s, 16).map_err(|_| format!("bad hex {s:?}"))
}
fn hex64(s: Option<&str>) -> Result<u64, String> {
    let s = s.ok_or("missing number")?;
    u64::from_str_radix(s, 16).map_err(|_| format!("bad hex {s:?}"))
}
fn hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 { return Err("odd hex byte string".into()); }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| format!("bad hex byte {:?}", &s[i..i + 2]))).collect()
}

impl Trace {
    /// Parses a trace file: one event per line, `#` comments, blank lines.
    pub fn parse(text: &str) -> Result<Trace, ParseError> {
        let mut t = Trace::default();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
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
        let mut seen: Vec<String> = Vec::new();
        // Spindle's screen wraps long lines at a space and indents the rest: a
        // trace line without its closing quote takes the indented lines back.
        let mut lines: Vec<String> = Vec::new();
        for l in log.lines() {
            match lines.last_mut() {
                Some(prev) if l.starts_with("  ") && prev.contains("[trace.") && !prev.trim_end().ends_with('"') => {
                    let t = prev.trim_end().len();
                    prev.truncate(t);
                    prev.push(' ');
                    prev.push_str(l.trim());
                }
                _ => lines.push(l.to_string()),
            }
        }
        for (n, line) in lines.iter().enumerate() {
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
            let err = |what: String| ParseError { line: n + 1, what };
            let seq = rest.strip_prefix("s=").and_then(|r| r.split(' ').next()).and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| err("no s=".into()))?;
            // A log that shows the same lines twice (a `hw` query echoing the
            // boot log) repeats a line already taken: skip it.
            // Spindle cuts echoed lines at the screen width, so an echo of a
            // line already taken (below the next `s`, not a restart at 0) is skipped.
            if (seq > 0 && seq < next) || (seq == 0 && seen.first().is_some_and(|l| l == rest)) { continue; }
            if seq == 0 && next != 0 {
                // A second session of the same driver (it restarted): keep the
                // newest whole one.
                t = Trace::default();
                next = 0;
                seen.clear();
            }
            if seq != next { return Err(err(format!("line s={seq} came after s={}; {} line(s) lost", next.wrapping_sub(1) as i64, seq.saturating_sub(next)))); }
            next += 1;
            seen.push(rest.to_string());
            let body = rest.split_once(" e=").map(|(_, e)| e.trim().trim_matches('"')).ok_or_else(|| err("no e=".into()))?;
            for ev in body.split(';') {
                if ev.is_empty() { continue; }
                t.push_words(ev).map_err(err)?;
            }
        }
        Ok(t)
    }

    fn push_words(&mut self, line: &str) -> Result<(), String> {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let mut it = rest.split_whitespace();
        let ev = match word {
            "r" => Ev::Read(hex32(it.next())?, hex32(it.next())?),
            "R" => {
                let (off, val, n) = (hex32(it.next())?, hex32(it.next())?, hex32(it.next())?);
                if n == 0 || n > MAX_RUN { return Err(format!("read run of {n} (1..={MAX_RUN})")); }
                if it.next().is_some() { return Err("extra words".into()); }
                self.events.extend(core::iter::repeat_n(Ev::Read(off, val), n as usize));
                return Ok(());
            }
            "w" => Ev::Write(hex32(it.next())?, hex32(it.next())?),
            "c" => Ev::CfgRead(hex32(it.next())?, hex32(it.next())?),
            "C" => Ev::CfgWrite(hex32(it.next())?, hex32(it.next())?),
            "i" => Ev::Irq(hex64(it.next())?),
            "t" => Ev::Time(it.next().ok_or("missing time")?.parse().map_err(|_| "bad time")?),
            "d" | "d+" => {
                let off = hex64(it.next())?;
                // A wrapped hex blob comes back with a space in it.
                let blob: String = it.by_ref().collect();
                let bytes = hex_bytes(&blob)?;
                if word == "d+" {
                    match self.events.last_mut() {
                        Some(Ev::Dma(start, have)) if *start + have.len() as u64 == off => { have.extend(bytes); return Ok(()); }
                        _ => return Err("d+ without the d it continues".into()),
                    }
                }
                Ev::Dma(off, bytes)
            }
            "m" => Ev::Mark(rest.to_string()),
            "@" => {
                let (k, v) = rest.split_once(' ').unwrap_or((rest, ""));
                self.meta.insert(k.to_string(), v.to_string());
                return Ok(());
            }
            w => return Err(format!("unknown event word {w:?}")),
        };
        if it.next().is_some() && !matches!(ev, Ev::Mark(_)) { return Err("extra words".into()); }
        self.events.push(ev);
        Ok(())
    }

    /// A fact recorded with the session (`@ KEY VALUE`).
    pub fn meta(&self, key: &str) -> Option<&str> { self.meta.get(key).map(String::as_str) }
    /// A fact that is a hex number.
    pub fn meta_hex(&self, key: &str) -> Option<u64> { self.meta(key).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) }

    /// The trace file text: facts first, then one event per line.
    pub fn to_text(&self) -> String {
        let mut out = String::from("# harness-trace 1\n");
        for (k, v) in &self.meta {
            let mut s = String::new();
            let _ = trace::write_event(&mut s, &Event::Meta(k, v));
            out.push_str(&s);
            out.push('\n');
        }
        let mut i = 0;
        while i < self.events.len() {
            let e = &self.events[i];
            let mut n = 1;
            if let Ev::Read(..) = e { while self.events.get(i + n) == Some(e) && n < MAX_RUN as usize { n += 1; } }
            let ev = match (e, n) { (Ev::Read(o, v), n) if n > 1 => Event::ReadRun { off: *o, val: *v, n: n as u32 }, _ => e.as_event() };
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
            if *start + have.len() as u64 == off { have.extend_from_slice(bytes); return; }
        }
        if let Event::ReadRun { off, val, n } = *e { self.events.extend(core::iter::repeat_n(Ev::Read(off, val), n.min(MAX_RUN) as usize)); return; }
        if let Some(ev) = Ev::from_event(e) { self.events.push(ev); }
    }
}

/// How strictly a [`Player`] holds the driver to the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Strict, Loose }

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Sp { M, C }

#[derive(Default)]
struct Answers { queue: VecDeque<u32>, last: Option<u32> }

/// When an interrupt, clock reading or DMA reply of the recording comes due:
/// once the register read just before it has been answered (its `k`th read of
/// that register), so a driver that polls other registers more or less often
/// than on the machine still gets it at the same point of its own work.
/// `seq` keeps recording order among things due together.
#[derive(Clone, Copy, Debug)]
struct Gate { key: Option<(Sp, u32)>, k: usize, seq: usize }

struct State {
    events: Vec<Ev>,
    mode: Mode,
    cursor: usize,
    reads: HashMap<(Sp, u32), Answers>,
    seen_writes: HashMap<(Sp, u32), Vec<u32>>,
    irqs: VecDeque<(Gate, u64)>,
    times: Vec<(Gate, u64)>,
    dma: HashMap<u64, VecDeque<(Gate, Vec<u8>)>>,
    /// Recorded reads answered so far, per register.
    served_by: HashMap<(Sp, u32), usize>,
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
        format!("[replay] trace={name} mode={} exact={} faithful={} reads={}/{} beyond={} unrecorded={} new_writes={} unused={} divergences={}",
            if self.strict { "strict" } else { "loose" }, self.exact() as u8, self.faithful() as u8, self.reads_served, self.reads_recorded,
            self.reads_beyond, self.unrecorded_reads.values().sum::<usize>(), self.new_writes.len(), self.unused_reads, self.divergences)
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

impl State {
    fn new(trace: &Trace, mode: Mode) -> State {
        let mut s = State {
            events: trace.events.clone(), mode, cursor: 0, reads: HashMap::new(), seen_writes: HashMap::new(),
            irqs: VecDeque::new(), times: Vec::new(), dma: HashMap::new(), served_by: HashMap::new(), served: 0, extra_ms: 0,
            report: Report { strict: mode == Mode::Strict, events: trace.events.len(), ..Report::default() },
        };
        let mut reads = 0usize;
        let mut gate = Gate { key: None, k: 0, seq: 0 };
        for (seq, e) in trace.events.iter().enumerate() {
            gate.seq = seq;
            match e {
                Ev::Read(o, v) | Ev::CfgRead(o, v) => {
                    let key = (if matches!(e, Ev::Read(..)) { Sp::M } else { Sp::C }, *o);
                    let a = s.reads.entry(key).or_default();
                    a.queue.push_back(*v);
                    gate = Gate { key: Some(key), k: a.queue.len(), seq };
                    reads += 1;
                }
                Ev::Write(o, v) => s.seen_writes.entry((Sp::M, *o)).or_default().push(*v),
                Ev::CfgWrite(o, v) => s.seen_writes.entry((Sp::C, *o)).or_default().push(*v),
                Ev::Irq(b) => s.irqs.push_back((gate, *b)),
                Ev::Time(t) => s.times.push((gate, *t)),
                Ev::Dma(o, b) => s.dma.entry(*o).or_default().push_back((gate, b.clone())),
                Ev::Mark(_) => {}
            }
        }
        s.report.reads_recorded = reads;
        s
    }

    /// Strict play: skips to the next access, checks it is `want`.
    fn strict_step(&mut self, want: &Ev) -> bool {
        while let Some(e) = self.events.get(self.cursor) {
            if matches!(e, Ev::Read(..) | Ev::Write(..) | Ev::CfgRead(..) | Ev::CfgWrite(..)) { break; }
            self.cursor += 1;
        }
        let got = self.events.get(self.cursor).cloned();
        let same = match (&got, want) {
            (Some(Ev::Read(a, _)), Ev::Read(b, _)) | (Some(Ev::CfgRead(a, _)), Ev::CfgRead(b, _)) => a == b,
            (Some(g), w) => g == w,
            (None, _) => false,
        };
        if same { self.cursor += 1; return true; }
        self.report.divergences += 1;
        if self.report.first_divergence.is_none() {
            let wanted = |e: &Ev| match e {
                Ev::Read(o, _) => format!("read reg {o:#x}"),
                Ev::CfgRead(o, _) => format!("read cfg {o:#x}"),
                Ev::Write(o, v) => format!("write reg {o:#x}={v:#x}"),
                Ev::CfgWrite(o, v) => format!("write cfg {o:#x}={v:#x}"),
                e => format!("{e:?}"),
            };
            self.report.first_divergence = Some(format!("event {}: driver did {}, hardware log has {}", self.cursor,
                wanted(want), got.as_ref().map_or("the end".to_string(), wanted)));
        }
        self.mode = Mode::Loose;
        false
    }

    fn read(&mut self, sp: Sp, off: u32) -> u32 {
        if self.mode == Mode::Strict {
            let want = if sp == Sp::M { Ev::Read(off, 0) } else { Ev::CfgRead(off, 0) };
            self.strict_step(&want);
        }
        let Some(a) = self.reads.get_mut(&(sp, off)) else {
            *self.report.unrecorded_reads.entry(format!("{} {off:#x}", sp_name(sp))).or_default() += 1;
            self.extra_ms += 1;
            return GONE;
        };
        match a.queue.pop_front() {
            Some(v) => {
                a.last = Some(v);
                self.served += 1;
                *self.served_by.entry((sp, off)).or_default() += 1;
                self.report.reads_served += 1;
                v
            }
            None => {
                self.report.reads_beyond += 1;
                // Past the recording on this register, time moves on its own so
                // the driver's own timeouts still end the wait.
                self.extra_ms += 1;
                a.last.unwrap_or(GONE)
            }
        }
    }

    fn write(&mut self, sp: Sp, off: u32, val: u32) {
        if self.mode == Mode::Strict {
            self.strict_step(&if sp == Sp::M { Ev::Write(off, val) } else { Ev::CfgWrite(off, val) });
        }
        if !self.seen_writes.get(&(sp, off)).is_some_and(|v| v.contains(&val)) {
            let w = format!("{} {off:#x}={val:#x}", sp_name(sp));
            if !self.report.new_writes.contains(&w) { self.report.new_writes.push(w); }
        }
    }

    fn take_irq(&mut self) -> u64 {
        let mut bits = 0;
        while let Some(&(g, b)) = self.irqs.front() {
            if !self.due(g) { break; }
            bits |= b;
            self.irqs.pop_front();
        }
        bits
    }

    fn due(&self, g: Gate) -> bool {
        g.key.is_none_or(|k| self.served_by.get(&k).copied().unwrap_or(0) >= g.k)
    }

    fn now(&self) -> u64 {
        let i = self.times.iter().take_while(|&&(g, _)| self.due(g)).count();
        let base = if i == 0 { self.times.first().map_or(0, |t| t.1) } else { self.times[i - 1].1 };
        base + self.extra_ms
    }

    fn sleep(&mut self, ms: u64) {
        // While the recording still has clock readings ahead, time follows it;
        // past them, a sleep moves the clock.
        let ahead = self.times.last().is_some_and(|&(g, _)| !self.due(g));
        if !ahead { self.extra_ms += ms.max(1); }
    }

    fn dma_due(&mut self) -> Vec<(u64, Vec<u8>)> {
        let mut out = Vec::new();
        let offs: Vec<u64> = self.dma.keys().copied().collect();
        for off in offs {
            while let Some(&(g, _)) = self.dma[&off].front() {
                if !self.due(g) { break; }
                let (g, b) = self.dma.get_mut(&off).unwrap().pop_front().unwrap();
                out.push((g.seq, off, b));
            }
        }
        out.sort_by_key(|&(at, off, _)| (at, off));
        out.into_iter().map(|(_, off, b)| (off, b)).collect()
    }

    fn dma(&mut self, off: u64) -> Option<Vec<u8>> {
        let g = self.dma.get(&off)?.front()?.0;
        if !self.due(g) { return None; }
        self.dma.get_mut(&off)?.pop_front().map(|(_, b)| b)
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
        r.unused_reads = st.reads.values().map(|a| a.queue.len()).sum();
        r
    }
}

/// Registers answered from the recording (see [`Mode`]).
pub struct ReplayRegs { st: Rc<RefCell<State>>, sp: Sp }
impl Regs for ReplayRegs {
    fn read32(&mut self, offset: u32) -> u32 { self.st.borrow_mut().read(self.sp, offset) }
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
    pub fn now(&self) -> u64 { self.st.borrow().now() }
}
impl Clock for ReplayClock {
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
