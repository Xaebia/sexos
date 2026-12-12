// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hardware traces: the record lines a machine sends, the trace file a host
//! test reads, and replay in both modes.
use std::cell::RefCell;

use harness::mock::{DeviceModel, Lines, ModelRegs};
use harness::record::MAX_LINE;
use harness::replay::{Ev, Mode, Player, Trace};
use harness::trace::{Event, LineBatcher, Recorder, Tap, TraceSink};
use harness::{Clock, Irq, Regs};

/// A small device: register 0 counts reads, 4 holds what was written.
struct Counter { n: u32, held: u32 }
impl DeviceModel for Counter {
    fn read32(&mut self, off: u32) -> u32 { match off { 0 => { self.n += 1; self.n } 4 => self.held, _ => 0 } }
    fn write32(&mut self, off: u32, v: u32) { if off == 4 { self.held = v } }
}

fn session(tap: Tap<'_, impl TraceSink>) {
    tap.meta("dev", "8086:2725");
    tap.meta_hex("rev", 0x421);
    tap.mark("power up");
    let mut regs = Recorder::new(ModelRegs::new(Counter { n: 0, held: 0 }), tap);
    regs.write32(4, 0xabcd);
    tap.time(12);
    for _ in 0..3 { regs.read32(0); }
    regs.read32(4);
    tap.irq(0);
    tap.irq(0b101);
    tap.dma(0x40, &(0..200u8).collect::<Vec<_>>());
}

#[test]
fn record_lines_round_trip_into_the_same_trace() {
    // Straight into a trace...
    let direct = RefCell::new(Trace::default());
    session(Tap::new(&direct));
    let direct = direct.into_inner();
    // ...and through record lines, the way a machine sends them.
    let lines = Lines::new();
    let batch = RefCell::new(LineBatcher::new(lines.clone(), "trace.wifi", 1000));
    session(Tap::new(&batch));
    batch.borrow_mut().finish();
    let log: Vec<String> = lines.all();
    assert!(log.iter().all(|l| l.len() <= MAX_LINE), "{log:#?}");
    assert!(log.len() >= 3, "the DMA reply needs more than one line");
    assert_eq!(log.last().unwrap(), "[trace.wifi] end=1 events=11 dropped=0");
    // A log prefix (serial timestamps, Tether's own) does not matter.
    let text: String = log.iter().map(|l| format!("12:00:01 x17> {l}\n")).collect();
    let back = Trace::from_log(&text, "wifi").unwrap();
    assert_eq!(back, direct);
    assert_eq!(back.meta("rev"), Some("421"));
    assert_eq!(back.marks(), ["power up"]);
    assert!(matches!(back.events.last(), Some(Ev::Dma(0x40, b)) if b.len() == 200));
    // The file form parses to the same thing.
    assert_eq!(Trace::parse(&back.to_text()).unwrap(), direct);
}

#[test]
fn the_committed_sample_matches_what_the_recorder_sends() {
    // scripts/replay/extract.py is tested against the same two files, so the
    // Rust and Python readers agree on the format.
    let lines = Lines::new();
    let batch = RefCell::new(LineBatcher::new(lines.clone(), "trace.wifi", 1000));
    session(Tap::new(&batch));
    batch.borrow_mut().finish();
    let log: String = lines.all().iter().map(|l| format!("{l}\n")).collect();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
    let want_log = std::fs::read_to_string(format!("{dir}/sample.log")).unwrap();
    let want_trace = std::fs::read_to_string(format!("{dir}/sample.trace")).unwrap();
    if std::env::var_os("HARNESS_BLESS").is_some() {
        std::fs::write(format!("{dir}/sample.log"), &log).unwrap();
        std::fs::write(format!("{dir}/sample.trace"), Trace::from_log(&log, "wifi").unwrap().to_text()).unwrap();
        return;
    }
    assert_eq!(log, want_log, "run with HARNESS_BLESS=1 to rewrite tests/data after a format change");
    assert_eq!(Trace::from_log(&want_log, "wifi").unwrap().to_text(), want_trace);
}

#[test]
fn a_lost_line_is_an_error_and_a_restart_keeps_the_newest_session() {
    let log = "[trace.hda] s=0 e=\"r 0 1\"\n[trace.hda] s=2 e=\"r 0 2\"\n";
    let e = Trace::from_log(log, "hda").unwrap_err();
    assert!(e.what.contains("1 line(s) lost"), "{e}");
    let log = "[trace.hda] s=0 e=\"r 0 1\"\n[trace.hda] s=1 e=\"r 0 2\"\n[trace.hda] s=0 e=\"r 0 9\"\n[trace.other] s=5 e=\"r 0 3\"\n";
    assert_eq!(Trace::from_log(log, "hda").unwrap().events, vec![Ev::Read(0, 9)]);
    assert!(Trace::parse("r 0").is_err());
    assert!(Trace::parse("x 0 0").is_err());
    assert!(Trace::parse("d+ 0 00").is_err());
}

#[test]
fn the_budget_stops_a_flood_and_says_so() {
    let lines = Lines::new();
    let batch = RefCell::new(LineBatcher::new(lines.clone(), "trace.nvme", 10));
    let tap = Tap::new(&batch);
    for i in 0..25 { tap.read(0x1c, i); }
    batch.borrow_mut().finish();
    assert_eq!(lines.all().last().unwrap(), "[trace.nvme] end=1 events=10 dropped=15");
    let t = Trace::from_log(&lines.all().join("\n"), "nvme").unwrap();
    assert_eq!(t.reads(), 10);
    assert_eq!(t.meta("dropped"), Some("15"));
}

fn sample() -> Trace {
    Trace::parse("@ dev 8086:2725\nm reset\nw 20 1\nr 24 0\nr 24 0\nt 3\nr 24 1\ni 1\nm alive\nd 100 aabbccdd\nr 8 421\n").unwrap()
}

#[test]
fn strict_replay_of_the_same_steps_is_exact() {
    let p = Player::new(&sample(), Mode::Strict);
    let (mut r, mut irq, clock) = (p.regs(), p.irq(), p.clock());
    r.write32(0x20, 1);
    assert_eq!(irq.take(), 0);
    while r.read32(0x24) & 1 == 0 {}
    assert_eq!(clock.now(), 3);
    assert_eq!(irq.take(), 1, "the interrupt came after the third poll");
    assert_eq!(p.dma(0x100), Some(vec![0xaa, 0xbb, 0xcc, 0xdd]));
    assert_eq!(p.dma(0x100), None, "a reply is handed out once");
    assert!(p.dma_due().is_empty(), "dma() and dma_due() share the replies");
    assert_eq!(r.read32(8), 0x421);
    let rep = p.report();
    assert!(rep.exact(), "{rep}");
    assert_eq!(rep.line("sample"), "[replay] trace=sample mode=strict exact=1 faithful=1 reads=4/4 beyond=0 unrecorded=0 new_writes=0 unused=0 divergences=0");
}

#[test]
fn strict_replay_names_the_first_step_that_differs() {
    let p = Player::new(&sample(), Mode::Strict);
    let mut r = p.regs();
    r.write32(0x20, 1);
    assert_eq!(r.read32(8), 0x421, "after a divergence the answers still come from the hardware");
    let rep = p.report();
    assert!(!rep.exact());
    assert!(rep.faithful(), "every answer was recorded");
    assert_eq!(rep.first_divergence.as_deref(), Some("event 2: driver did read reg 0x8, hardware log has read reg 0x24"));
}

#[test]
fn loose_replay_runs_a_changed_driver_on_the_real_answers() {
    let p = Player::new(&sample(), Mode::Loose);
    let (mut r, mut clock) = (p.regs(), p.clock());
    // A reordered driver: identity first, then reset, with a 1 ms sleep per poll.
    assert_eq!(r.read32(8), 0x421);
    r.write32(0x20, 1);
    let start = clock.now_ms();
    let mut polls = 0;
    while r.read32(0x24) & 1 == 0 { clock.sleep_ms(1); polls += 1; }
    assert_eq!(polls, 2);
    assert!(clock.now_ms() >= start);
    // It also asks a register the hardware never saw, and writes a new value.
    assert_eq!(r.read32(0x30), harness::GONE);
    r.write32(0x20, 7);
    let rep = p.report();
    assert!(!rep.faithful());
    assert_eq!(rep.unrecorded_reads.get("reg 0x30"), Some(&1));
    assert_eq!(rep.new_writes, vec!["reg 0x20=0x7".to_string()]);
}

#[test]
fn polling_past_the_recording_still_times_out() {
    // The hardware answered "busy" twice; a changed driver that polls longer
    // must still see its own deadline pass instead of spinning forever.
    let t = Trace::parse("t 0\nr 24 0\nr 24 0\n").unwrap();
    let p = Player::new(&t, Mode::Loose);
    let (mut r, mut c) = (p.regs(), p.clock());
    let got = harness::wait::poll_until(&mut r, &mut c, 0x24, 1, 1, 50);
    assert_eq!(got, Err(harness::Error::Timeout));
    assert!(p.report().reads_beyond > 0);
}

#[test]
fn config_space_is_its_own_space() {
    let t = Trace::parse("c 0 27258086\nC 4 6\nr 0 1\n").unwrap();
    let p = Player::new(&t, Mode::Strict);
    let (mut cfg, mut r) = (p.config(), p.regs());
    assert_eq!(cfg.read32(0), 0x2725_8086);
    cfg.write32(4, 6);
    assert_eq!(r.read32(0), 1);
    assert!(p.report().exact());
    let mut rec = Trace::default();
    {
        let cell = RefCell::new(&mut rec);
        let mut c = Recorder::config(ModelRegs::new(Counter { n: 0, held: 0 }), Tap::new(&cell));
        c.read32(4);
        c.write32(4, 6);
    }
    assert_eq!(rec.events, vec![Ev::CfgRead(4, 0), Ev::CfgWrite(4, 6)]);
}

#[test]
fn long_marks_and_odd_characters_stay_one_event() {
    let lines = Lines::new();
    let batch = RefCell::new(LineBatcher::new(lines.clone(), "trace.x", 100));
    let tap = Tap::new(&batch);
    tap.mark(&"é;\"x".repeat(200));
    tap.meta("fw name", "iwlwifi-ty-a0-gf-a0-83.ucode; \"x\"");
    batch.borrow_mut().finish();
    assert!(lines.all().iter().all(|l| l.len() <= MAX_LINE));
    let t = Trace::from_log(&lines.all().join("\n"), "x").unwrap();
    assert_eq!(t.marks().len(), 1);
    assert!(!t.marks()[0].contains(';'));
    assert_eq!(t.meta("fw_name"), Some("iwlwifi-ty-a0-gf-a0-83.ucode_ _x_"));
}

#[test]
fn a_recorded_irq_wrapper_and_clock_log_what_they_pass_through() {
    use harness::trace::{RecClock, RecIrq};
    let line = harness::mock::IrqLine::new();
    let mut t = Trace::default();
    {
        let cell = RefCell::new(&mut t);
        let tap = Tap::new(&cell);
        let mut irq = RecIrq::new(harness::mock::MockIrq::new(line.clone(), 1), tap);
        irq.unmask(0).unwrap();
        let mut clock = RecClock::new(harness::mock::MockClock::new(), tap);
        clock.sleep_ms(4);
        clock.now_ms();
        assert_eq!(irq.take(), 0);
        line.raise(0);
        assert_eq!(irq.take(), 1);
    }
    assert_eq!(t.events, vec![Ev::Time(4), Ev::Irq(1)]);
    let _ = Event::Irq(0);
}

#[test]
fn dma_replies_come_due_with_the_reads_before_them() {
    let t = Trace::parse("r 58 1\nd 800 0102\nr 58 2\nd 808 0304\nd 0 ff\n").unwrap();
    let p = Player::new(&t, Mode::Strict);
    let mut r = p.regs();
    assert!(p.dma_due().is_empty());
    assert_eq!(r.read32(0x58), 1);
    assert_eq!(p.dma_due(), vec![(0x800, vec![1, 2])]);
    assert_eq!(r.read32(0x58), 2);
    assert_eq!(p.dma_due(), vec![(0x808, vec![3, 4]), (0x0, vec![0xff])], "in recording order");
    assert!(p.dma_due().is_empty());
}

#[test]
fn poll_loops_go_out_as_one_run_and_replay_as_every_read() {
    let lines = Lines::new();
    let batch = RefCell::new(LineBatcher::new(lines.clone(), "trace.intel_display", 10));
    let tap = Tap::new(&batch);
    for _ in 0..3845 { tap.read(0x64010, 0x8000_0000); }
    tap.read(0x64010, 0x4000_0000);
    tap.write(0x64010, 1);
    batch.borrow_mut().finish();
    let log = lines.all().join("\n");
    assert!(log.contains("R 64010 80000000 f05;r 64010 40000000;w 64010 1"), "{log}");
    assert!(log.ends_with("end=1 events=3 dropped=0"), "{log}");
    // An echoed log (the same lines shown twice) reads the same.
    let t = Trace::from_log(&format!("{log}\n{log}"), "intel_display").unwrap();
    assert_eq!(t.reads(), 3846);
    assert!(t.to_text().contains("R 64010 80000000 f05\n"));
    let p = Player::new(&t, Mode::Strict);
    let mut r = p.regs();
    while r.read32(0x64010) & 0x8000_0000 != 0 {}
    r.write32(0x64010, 1);
    assert!(p.report().exact(), "{}", p.report());
    assert!(Trace::parse("R 0 0 0").is_err());
    // A screen echo wraps a long line at a space and indents the rest.
    let wrapped = "[trace.w] s=0 e=\"r 0 1;r\n  4 2\"\n[trace.w] s=1 e=\"w 0\n  1\"\n";
    assert_eq!(Trace::from_log(wrapped, "w").unwrap().events, vec![Ev::Read(0, 1), Ev::Read(4, 2), Ev::Write(0, 1)]);
}
