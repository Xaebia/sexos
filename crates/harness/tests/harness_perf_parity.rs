// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive parity, adversarial hardening, and release `black_box`
//! benchmark suite for `harness`. Compiles cleanly with `-D warnings` under
//! every feature combination (`--no-default-features`, `std`, `mock`, `replay`,
//! `mock,replay`, `--all-features`).

use core::cell::RefCell;
use std::hint::black_box;
use std::time::Instant;

use harness::dma::{DmaBuf, DmaPool, RingIndex};
use harness::record::{valid_tag, Quiet, Record, Sink, MAX_LINE};
use harness::regs::{field, is_gone, Mmio};
use harness::trace::{write_event, Event, LineBatcher, Tap};
use harness::{DeviceMatch, DriverInfo, Error, Regs, GONE};

struct VecSink(Vec<String>);
impl Sink for VecSink {
    fn line(&mut self, line: &str) {
        self.0.push(line.to_string());
    }
}

/// Reference oracle for `Record::text` matching original char-by-char semantics.
fn ref_record_text(tag: &str, key: &str, value: &str) -> String {
    let mut s = String::new();
    let tag = if valid_tag(tag) { tag } else { "harness.bad_tag" };
    s.push('[');
    s.push_str(tag);
    s.push_str("] ");
    if key.is_empty() {
        s.push('_');
    } else {
        for c in key.chars() {
            s.push(if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' });
        }
    }
    s.push('=');
    let quote = value.is_empty() || value.chars().any(|c| c.is_whitespace() || c == '"');
    if quote {
        s.push('"');
    }
    for c in value.chars() {
        let out = match c {
            '"' => '\'',
            c if c.is_control() => '?',
            c if quote || !c.is_whitespace() => c,
            _ => '_',
        };
        s.push(out);
    }
    if quote {
        s.push('"');
    }
    if s.len() > MAX_LINE {
        let mut n = MAX_LINE;
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        s.truncate(n);
    }
    s
}

#[test]
fn dma_and_ring_overflow_and_boundary_hardening() {
    // RingIndex::next at u32::MAX must never overflow.
    let r8 = RingIndex::new(8).unwrap();
    assert_eq!(r8.next(u32::MAX), 0);
    assert_eq!(r8.next(7), 0);
    assert_eq!(r8.next(6), 7);
    let r1 = RingIndex::new(1).unwrap();
    assert_eq!(r1.next(0), 0);
    assert_eq!(r1.next(u32::MAX), 0);
    let rmax = RingIndex::new(u32::MAX).unwrap();
    assert_eq!(rmax.next(u32::MAX - 2), u32::MAX - 1);
    assert_eq!(rmax.next(u32::MAX - 1), 0);
    assert_eq!(rmax.next(u32::MAX), 0);
    assert_eq!(rmax.distance(u32::MAX - 1, 2), 3);

    // DmaBuf bus overflow / wrap refusal.
    let mut backing = [0u8; 32];
    let mut buf = DmaBuf::new(&mut backing, u64::MAX - 8);
    assert_eq!(buf.bus_at(0), Some(u64::MAX - 8));
    assert_eq!(buf.bus_at(8), Some(u64::MAX));
    assert_eq!(buf.bus_at(9), None, "wrapped bus address must be refused");
    assert!(buf.contains_bus(u64::MAX - 8, 8));
    assert!(!buf.contains_bus(u64::MAX - 8, 16), "wrapped range must be refused");
    assert!(!buf.contains_bus(u64::MAX, 1));
    assert_eq!(buf.write_u64(0, 0x0102_0304_0506_0708), Ok(()));
    assert_eq!(buf.read_u64(0), Some(0x0102_0304_0506_0708));
    assert_eq!(buf.read_u64(25), None);
    assert_eq!(buf.read_u64(usize::MAX - 3), None);
    assert_eq!(buf.write_u64(usize::MAX - 3, 1), Err(Error::BadRequest));

    // DmaPool near u64::MAX refuses wrap without corrupting remaining bytes.
    let mut pool_mem = [0xAAu8; 64];
    let mut pool = DmaPool::new(&mut pool_mem, u64::MAX - 8);
    assert!(pool.take(16, 1).is_none());
    assert_eq!(pool.remaining(), 64, "failed take must not consume pool");
    assert!(pool.take(4, 16).is_none(), "alignment pad wrapping u64::MAX must fail");
    assert_eq!(pool.remaining(), 64);
    let ok = pool.take(8, 1).unwrap();
    assert_eq!(ok.bus, u64::MAX - 8);
    assert!(ok.cpu.iter().all(|&b| b == 0));

    // Mmio rejects null pointer, unaligned offsets, and overflowing offsets.
    let mut null_mmio = unsafe { Mmio::new(core::ptr::null_mut(), 64) };
    assert_eq!(null_mmio.read32(0), GONE);
    null_mmio.write32(0, 1);
    assert_eq!(null_mmio.stray_accesses(), 2);
    assert!(is_gone(GONE));
    assert_eq!(field(0xdead_beef, 0, 0), 0);
    assert_eq!(field(0xdead_beef, 32, 4), 0);
}

#[test]
fn record_and_trace_formatting_parity_and_control_hardening() {
    // Exhaustive single-byte ASCII + C0/DEL/C1 + UTF-8 parity against reference oracle.
    for b in 0u8..=127 {
        let s = format!("a{}b", b as char);
        let got = Record::new("drv.t").text("k", &s).as_str().to_string();
        assert_eq!(got, ref_record_text("drv.t", "k", &s), "byte {b:#x}");
    }
    for cp in [0x0080u32, 0x0085, 0x009F, 0x00A0, 0x00E9, 0x2028, 0x1F680] {
        let c = char::from_u32(cp).unwrap();
        let s = format!("x{c}y");
        let got = Record::new("drv.u").text("k", &s).as_str().to_string();
        assert_eq!(got, ref_record_text("drv.u", "k", &s), "cp U+{cp:04X}");
    }
    // Edge numeric formatting (0, MIN, MAX).
    let r = Record::new("drv.num")
        .num("z", 0)
        .num("max", u64::MAX)
        .int("imin", i64::MIN)
        .int("imax", i64::MAX)
        .hex("hz", 0)
        .hex("hm", u64::MAX)
        .flag("f0", false)
        .flag("f1", true);
    assert_eq!(
        r.as_str(),
        "[drv.num] z=0 max=18446744073709551615 imin=-9223372036854775808 imax=9223372036854775807 hz=0x0 hm=0xffffffffffffffff f0=0 f1=1"
    );
    // Multi-byte UTF-8 truncation at MAX_LINE never panics or splits codepoint.
    let emoji = "🚀".repeat(80);
    let r_utf8 = Record::new("drv.utf8").text("v", &emoji);
    assert!(r_utf8.as_str().len() <= MAX_LINE);
    assert!(r_utf8.as_str().starts_with("[drv.utf8] v=🚀"));

    // LineBatcher with invalid short tag ("X") must account for "harness.bad_tag" length
    // and never produce a line > MAX_LINE, and must refuse overflowing DMA offset cleanly.
    let mut out = VecSink(Vec::new());
    {
        let batch = RefCell::new(LineBatcher::new(&mut out, "X", 100));
        let tap = Tap::new(&batch);
        tap.dma(0x10, &[0xAB; 220]);
        tap.dma(u64::MAX - 4, &[0xCD; 200]); // overflow on continuation chunk -> dropped safely
        batch.borrow_mut().finish();
    }
    assert!(out.0.iter().all(|l| l.len() <= MAX_LINE), "{:#?}", out.0);
    assert!(out.0.last().unwrap().contains("dropped=1"), "{:#?}", out.0);

    // Direct write_event check for all event variants + C0/DEL/C1 sanitization.
    let mut buf = String::new();
    write_event(&mut buf, &Event::ReadRun { off: 0x10, val: 0x20, n: 0x30 }).unwrap();
    assert_eq!(buf, "R 10 20 30");
    buf.clear();
    write_event(&mut buf, &Event::Mark("a;b\"c\x00d\x7fe\u{0085}f")).unwrap();
    assert_eq!(buf, "m a_b_c_d_e_f");

    // DeviceMatch & DriverInfo sanity.
    const DM: [DeviceMatch; 1] = [DeviceMatch::id(0x8086, 0x2725)];
    let info = DriverInfo {
        name: "wifi",
        service: harness::manifest::Service::Net,
        matches: &DM,
        tags: &["wifi.ready"],
    };
    assert!(info.tags_ok());
}

#[cfg(feature = "mock")]
#[test]
fn mock_and_fuzz_adversarial_and_pin_table_parity() {
    use harness::fuzz::{self, FuzzRegs, Src};
    use harness::mock::{IrqLine, Lines, MockDma, MockIrq};
    use harness::Irq;

    // MockIrq refuses vectors >= 64 even when constructed with vectors = 255 (no shift panic).
    let line = IrqLine::new();
    let mut irq = MockIrq::new(line.clone(), 255);
    assert_eq!(irq.unmask(63), Ok(()));
    assert_eq!(irq.unmask(64), Err(Error::Denied));
    assert_eq!(irq.mask(64), Err(Error::Denied));
    assert_eq!(irq.unmask(255), Err(Error::Denied));
    line.raise(63);
    assert_eq!(irq.take(), 1u64 << 63);

    // MockDma BusPort rejects wrapping ranges cleanly.
    let dma = MockDma::new(32, 0x1000);
    let port = dma.port();
    let mut tmp = [0u8; 4];
    assert!(!port.read(u64::MAX, &mut tmp));
    assert!(!port.write(0xfff, &tmp));
    assert_eq!(port.faults(), 2);

    // FuzzRegs with > 4 pins (promotes to PinTable) including offset 0, u32::MAX, and duplicate pin.
    let input = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];
    let mut fr = FuzzRegs::new(&input)
        .pin(0, 0xAAAA_0000)
        .pin(u32::MAX, 0xBBBB_FFFF)
        .pin(0, 0xDEAD_BEEF) // duplicate: first pin must win
        .pin(4, 0x1111)
        .pin(8, 0x2222)
        .pin(12, 0x3333)
        .pin(16, 0x4444)
        .pin(20, 0x5555)
        .pin(u32::MAX, 0x9999); // duplicate after table promotion: first pin must win
    fuzz::reset_reads();
    assert_eq!(fr.read32(0), 0xAAAA_0000);
    assert_eq!(fr.read32(u32::MAX), 0xBBBB_FFFF);
    assert_eq!(fr.read32(20), 0x5555);
    assert_eq!(fr.read32(0x100), 0x4433_2211);
    assert_eq!(fr.read32(0x100), 0x0000_6655);
    assert_eq!(fr.read32(0x100), GONE);

    // Src u16/u32/u64 partial-EOF zero-fill parity.
    let mut src = Src::new(&[1, 2, 3, 4, 5]);
    assert_eq!(src.u32(), 0x0403_0201);
    assert_eq!(src.u64(), 5);
    assert_eq!(src.u16(), 0);

    // Lines::find and Lines::field parity on edge tags and keys.
    let mut lines = Lines::new();
    Record::new("drv.event").num("idx", 1).text("model", "other").emit(&mut lines);
    Record::new("drv.ready").hex("id", 0x8086).text("model", "Wi-Fi 6E").num("rev", 9).emit(&mut lines);
    assert_eq!(lines.field("drv.ready", "id").as_deref(), Some("0x8086"));
    assert_eq!(lines.field("drv.ready", "model").as_deref(), Some("Wi-Fi 6E"));
    assert_eq!(lines.field("drv.ready", "rev").as_deref(), Some("9"));
    assert_eq!(lines.field("drv.ready", "missing"), None);
    assert_eq!(lines.field("drv", "id"), None);
}

#[cfg(feature = "replay")]
#[test]
fn replay_adversarial_malformed_controls_overflows_and_dma_ordering() {
    use harness::replay::{Ev, Mode, Player, Trace};
    use harness::{Clock, Irq};

    // Strict C0 / DEL / C1 rejection in Trace::parse.
    assert!(Trace::parse("m hello\x00world\n").is_err(), "NUL must be rejected");
    assert!(Trace::parse("m esc\x1b[31m\n").is_err(), "ESC must be rejected");
    assert!(Trace::parse("m del\x7f!\n").is_err(), "DEL must be rejected");
    assert!(Trace::parse("m c1\u{0085}x\n").is_err(), "C1 NEL must be rejected");
    assert!(Trace::parse("m c1\u{009f}x\n").is_err(), "C1 APC must be rejected");
    // Valid UTF-8 mark and tab whitespace remain accepted, including tab right after command word.
    let ok = Trace::parse("r 0\t1\nr\t4\t2\n@\tdev\t8086:2725\nm café\n").unwrap();
    assert_eq!(ok.events, vec![Ev::Read(0, 1), Ev::Read(4, 2), Ev::Mark("café".into())]);
    assert_eq!(ok.meta("dev"), Some("8086:2725"));

    // Leading spaces after `;` (e.g. Spindle wrapping a trace line right after `;`) parse cleanly.
    let spaced_log = "[trace.x] s=0 e=\"r 0 1; w 4 2;   ; m boot ok\"\n";
    assert_eq!(
        Trace::from_log(spaced_log, "x").unwrap().events,
        vec![Ev::Read(0, 1), Ev::Write(4, 2), Ev::Mark("boot ok".into())]
    );
    let wrapped_after_semi = "[trace.x] s=0 e=\"r 0 1;\n  w 4 2;\n  @ rev 421\"\n";
    let wrapped_t = Trace::from_log(wrapped_after_semi, "x").unwrap();
    assert_eq!(wrapped_t.events, vec![Ev::Read(0, 1), Ev::Write(4, 2)]);
    assert_eq!(wrapped_t.meta("rev"), Some("421"));

    // Non-ASCII UTF-8 inside hex blob must error cleanly (never panic on char boundary).
    assert!(Trace::parse("d 0 aéb\n").is_err());
    assert!(Trace::parse("d 0 éé\n").is_err());
    assert!(Trace::parse("d 0 012\n").is_err());
    assert!(Trace::parse("r +1 2\n").is_err());
    assert!(Trace::parse("t +5\n").is_err());
    assert!(Trace::parse("r 100000000 0\n").is_err());
    assert!(Trace::parse("t 18446744073709551616\n").is_err());

    // Overflowing d+ continuation (u64::MAX + len) must error cleanly, never panic.
    assert!(Trace::parse("d ffffffffffffffff 00\nd+ 0 11\n").is_err());
    // Partial bad hex on d+ must not corrupt prior Ev::Dma.
    assert!(Trace::parse("d 10 aabb\nd+ 12 ccgg\n").is_err());

    // Control characters inside [trace.NAME] e="..." body rejected in from_log,
    // while ANSI escape codes on UNRELATED serial lines are safely ignored.
    let ok_log = "\x1b[32mboot ok\x1b[0m\n[trace.x] s=0 e=\"r 0 1\"\n";
    assert_eq!(Trace::from_log(ok_log, "x").unwrap().events, vec![Ev::Read(0, 1)]);
    let bad_log = "[trace.x] s=0 e=\"m bad\x7f\"\n";
    assert!(Trace::from_log(bad_log, "x").is_err());

    // Out-of-order Loose mode DMA + Time + u64::MAX timestamp saturation + u64::MAX DMA offset + u32::MAX reg offset.
    let t = Trace::parse(
        "d ffffffffffffffff aa\n\
         r 10 1\n\
         t 18446744073709551614\n\
         d 100 1111\n\
         r 20 2\n\
         t 18446744073709551615\n\
         d 100 2222\n\
         r ffffffff 77\n\
         w ffffffff 88\n\
         i 5\n",
    )
    .unwrap();
    let p = Player::new(&t, Mode::Loose);
    let (mut r, mut c, mut irq) = (p.regs(), p.clock(), p.irq());
    // Immediate DMA (before any read) at u64::MAX offset.
    assert_eq!(p.dma_due(), vec![(u64::MAX, vec![0xaa])]);
    // Read reg 0x20 BEFORE reg 0x10: d 100 2222 is behind d 100 1111 in FIFO for 0x100!
    assert_eq!(r.read32(0x20), 2);
    assert!(p.dma_due().is_empty(), "FIFO at 0x100 must wait for earlier gated entry");
    assert_eq!(c.now_ms(), u64::MAX - 1);
    // Now read reg 0x10: both 0x100 DMA entries become due in recording order!
    assert_eq!(r.read32(0x10), 1);
    assert_eq!(p.dma_due(), vec![(0x100, vec![0x11, 0x11]), (0x100, vec![0x22, 0x22])]);
    assert_eq!(c.now_ms(), u64::MAX);
    // Sleep & extra poll past u64::MAX must saturate, never panic!
    c.sleep_ms(10);
    assert_eq!(c.now_ms(), u64::MAX);
    assert_eq!(r.read32(u32::MAX), 0x77);
    r.write32(u32::MAX, 0x88);
    assert_eq!(irq.take(), 5);
    let rep = p.report();
    assert!(rep.faithful(), "{rep}");
    assert_eq!(rep.unused_reads, 0);

    // Strict mode divergence inside a merged consecutive read run reports exact event index!
    let t_run = Trace::parse("m start\nr 24 0\nr 24 0\nr 24 0\nr 24 1\n").unwrap();
    let ps = Player::new(&t_run, Mode::Strict);
    let mut rs = ps.regs();
    assert_eq!(rs.read32(0x24), 0); // event 1
    assert_eq!(rs.read32(0x24), 0); // event 2
    assert_eq!(rs.read32(0x99), GONE); // diverges on event 3!
    let rep_s = ps.report();
    assert_eq!(
        rep_s.first_divergence.as_deref(),
        Some("event 3: driver did read reg 0x99, hardware log has read reg 0x24")
    );
    assert_eq!(rep_s.unrecorded_reads.get("reg 0x99"), Some(&1));
}

#[test]
fn bench_core_record_and_line_batcher() {
    let edid = [0x00u8, 0xff, 0x12, 0x34, 0xab, 0xcd, 0xef, 0x01, 0x99, 0x42, 0x77, 0x88, 0xaa, 0xbb, 0xcc, 0xdd];
    let iters = if cfg!(debug_assertions) { 2 } else { 10 };
    let t0 = Instant::now();
    let mut sum = 0usize;
    for _ in 0..iters {
        for i in 0u64..10_000 {
            let r = Record::new("wifi.ready")
                .hex("id", 0x8086_2725)
                .num("seq", i)
                .int("rssi", -42)
                .flag("ok", true)
                .text("model", "Intel Wi-Fi 6E AX210")
                .bytes("edid", &edid);
            sum += black_box(r.as_str()).len();
        }
    }
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sum);
    println!("[bench] record_format_10k_lines: {:.1} ns/iter ({:.3} ms)", ns, ns / 1e6);

    let dma_blob = [0x5Au8; 256];
    let t1 = Instant::now();
    let mut sent_sum = 0u64;
    for _ in 0..iters {
        let batch = RefCell::new(LineBatcher::new(Quiet, "trace.wifi", 100_000));
        let tap = Tap::new(&batch);
        for i in 0u32..512 {
            tap.mark("step");
            tap.time(i as u64 * 2);
            for r in 0u32..8 {
                tap.read(r * 4, i ^ r);
            }
            for _ in 0..24 {
                tap.read(0x24, 0x8000_0000);
            }
            tap.read(0x24, 1);
            tap.write(0x20, i & 0x1f);
            tap.write(0x28, i);
            if i % 8 == 0 {
                tap.dma((i as u64) * 0x100, &dma_blob);
            }
            if i % 4 == 0 {
                tap.irq(1u64 << (i & 7));
            }
        }
        batch.borrow_mut().finish();
        sent_sum += black_box(batch.borrow().sent()) as u64;
    }
    let ns1 = t1.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sent_sum);
    println!("[bench] trace_line_batcher_17k_events: {:.1} ns/iter ({:.3} ms)", ns1, ns1 / 1e6);
}

#[cfg(feature = "mock")]
#[test]
fn bench_mock_and_fuzz_hot_paths() {
    use harness::fuzz::{self, FuzzRegs};
    use harness::mock::Lines;

    let iters = if cfg!(debug_assertions) { 2 } else { 10 };
    let data = vec![0x11u8; 4096];
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters {
        let mut fr = FuzzRegs::new(&data);
        for k in 0u32..32 {
            fr = fr.pin(k * 4, 0x1000 + k);
        }
        for i in 0u32..100_000 {
            fuzz::reset_reads();
            acc ^= fr.read32((i & 63) * 4);
        }
    }
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    black_box(acc);
    println!("[bench] fuzz_regs_32_pins_100k_reads: {:.1} ns/iter ({:.3} ms)", ns, ns / 1e6);

    let mut line_sink = Lines::new();
    for i in 0u64..500 {
        Record::new("drv.event").num("idx", i).hex("val", i * 17).text("state", "running ok").emit(&mut line_sink);
    }
    Record::new("drv.ready").hex("id", 0x8086).text("model", "AX210 6E").emit(&mut line_sink);
    let t1 = Instant::now();
    let mut sum = 0usize;
    for _ in 0..iters {
        for _ in 0..2_000 {
            sum += line_sink.field(black_box("drv.ready"), black_box("model")).map_or(0, |s| s.len());
        }
    }
    let ns1 = t1.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sum);
    println!("[bench] mock_lines_find_field_2k: {:.1} ns/iter ({:.3} ms)", ns1, ns1 / 1e6);
}

#[cfg(feature = "replay")]
#[test]
fn bench_replay_hot_paths() {
    use harness::replay::{Ev, Mode, Player, Trace};
    use harness::Clock;

    let mut events = Vec::with_capacity(20_000);
    let mut trace = Trace::default();
    trace.meta.insert("dev".into(), "8086:2725".into());
    trace.meta.insert("sub".into(), "1a56:1673".into());
    trace.meta.insert("fw".into(), "iwlwifi-ty-a0-gf-a0-83.ucode".into());
    for i in 0u32..512 {
        events.push(Ev::Mark(format!("step_{i}")));
        events.push(Ev::Time(i as u64 * 2));
        for r in 0u32..8 {
            events.push(Ev::Read(r * 4, i.wrapping_mul(0x101) ^ r));
        }
        for _ in 0..24 {
            events.push(Ev::Read(0x24, 0x8000_0000));
        }
        events.push(Ev::Read(0x24, 0x0000_0001));
        events.push(Ev::Write(0x20, i & 0x1f));
        events.push(Ev::Write(0x28, i));
        if i % 8 == 0 {
            let mut blob = vec![0u8; 256];
            for (j, b) in blob.iter_mut().enumerate() {
                *b = (i as u8).wrapping_add(j as u8);
            }
            events.push(Ev::Dma((i as u64) * 0x100, blob));
        }
        if i % 4 == 0 {
            events.push(Ev::Irq(1u64 << (i & 7)));
        }
    }
    trace.events = events;
    let trace_text = trace.to_text();
    assert_eq!(Trace::parse(&trace_text).unwrap(), trace);

    let mut log_sink = VecSink(Vec::new());
    {
        let batch = RefCell::new(LineBatcher::new(&mut log_sink, "trace.wifi", 100_000));
        let tap = Tap::new(&batch);
        for (k, v) in &trace.meta {
            tap.meta(k, v);
        }
        for e in &trace.events {
            let ev = e.as_event();
            tap.event(&ev);
        }
        batch.borrow_mut().finish();
    }
    let mut serial_log = String::with_capacity(1_000_000);
    for i in 0..5_000 {
        serial_log.push_str(&format!("00:01:02.345 [kernel.info] tick={i} mem=0x100000 status=ok\n"));
    }
    for (idx, l) in log_sink.0.iter().enumerate() {
        serial_log.push_str(&format!("00:01:03.{:03} x17> {l}\n", idx % 1000));
        if idx % 3 == 0 {
            serial_log.push_str("00:01:03.999 [net.rx] len=64 ok=1\n");
        }
    }
    for i in 0..5_000 {
        serial_log.push_str(&format!("00:02:02.345 [kernel.info] tail={i} ok=1\n"));
    }
    assert_eq!(Trace::from_log(&serial_log, "wifi").unwrap(), trace);

    let iters = if cfg!(debug_assertions) { 1 } else { 10 };

    let t0 = Instant::now();
    for _ in 0..iters {
        let p = Player::new(black_box(&trace), Mode::Strict);
        let (mut r, mut c) = (p.regs(), p.clock());
        let mut acc = 0u64;
        for i in 0u32..512 {
            for reg in 0u32..8 {
                acc ^= r.read32(reg * 4) as u64;
            }
            for _ in 0..25 {
                acc ^= r.read32(0x24) as u64;
                acc ^= c.now_ms();
                acc ^= p.dma_due().len() as u64;
            }
            r.write32(0x20, i & 0x1f);
            r.write32(0x28, i);
        }
        let rep = p.report();
        assert!(rep.exact(), "{rep}");
        black_box(acc);
    }
    let ns0 = t0.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_play_strict_read_now_dma: {:.1} ns/iter ({:.3} ms)", ns0, ns0 / 1e6);

    let t1 = Instant::now();
    for _ in 0..iters {
        let p = Player::new(black_box(&trace), Mode::Loose);
        let mut r = p.regs();
        for i in 0u32..2048 {
            r.write32(0x28, i & 511);
            r.write32(0x20, (i & 31) + 100);
        }
        let rep = p.report();
        assert_eq!(rep.new_writes.len(), 32);
        black_box(rep);
    }
    let ns1 = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_write_heavy_loose: {:.1} ns/iter ({:.3} ms)", ns1, ns1 / 1e6);

    let t2 = Instant::now();
    for _ in 0..iters {
        black_box(Player::new(black_box(&trace), Mode::Loose));
    }
    let ns2 = t2.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_player_new_loose: {:.1} ns/iter ({:.3} ms)", ns2, ns2 / 1e6);

    let t3 = Instant::now();
    for _ in 0..iters {
        black_box(Trace::parse(black_box(&trace_text)).unwrap());
    }
    let ns3 = t3.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_trace_parse: {:.1} ns/iter ({:.3} ms)", ns3, ns3 / 1e6);

    let t4 = Instant::now();
    for _ in 0..iters {
        black_box(Trace::from_log(black_box(&serial_log), "wifi").unwrap());
    }
    let ns4 = t4.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_trace_from_log_10k_noise: {:.1} ns/iter ({:.3} ms)", ns4, ns4 / 1e6);

    let t5 = Instant::now();
    for _ in 0..iters {
        black_box(black_box(&trace).to_text());
    }
    let ns5 = t5.elapsed().as_nanos() as f64 / iters as f64;
    println!("[bench] replay_trace_to_text: {:.1} ns/iter ({:.3} ms)", ns5, ns5 / 1e6);
}
