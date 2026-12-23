// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay: the display readout Display does at boot, played back from
//! every recording filed under `hw-reports/traces/<machine>/intel-display-*.trace`
//! (docs/sdk/HARDWARE_REPLAY.md). A change to the readout, the link and
//! watermark readers, hot-plug, backlight or AUX must still run only on
//! registers the GPU really answered, and must write nothing new to it.
//!
//! What the service records (servers/sexdisplay, `display trace`): the register
//! accesses from the first pipe readout to the panel's EDID (the refresh
//! measurement is left out), `@ lit N` pipes lit, and `@ edp PORT` when an eDP
//! panel was found (hex port index).
use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::Regs;
use sex_gpu_intel::{aux, backlight, hotplug, readout, refresh, regs, watermarks, Mmio};

struct Bar(ReplayRegs);
impl Mmio for Bar {
    fn read(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

/// The boot readout, in the order Display does it (servers/sexdisplay/src/intel.rs).
fn boot_readout(bar: &mut Bar, edp: Option<u32>) -> (u32, u32) {
    let mut lit = 0;
    for p in 0..regs::PIPES {
        let r = readout::read_pipe(bar, p);
        if !r.enabled { continue; }
        lit += 1;
        let _ = bar.read(regs::pipe(p, regs::FRMCOUNT));
        let _ = refresh::read(bar, p);
        let _ = watermarks::read(bar, p, watermarks::Which::Plane(1));
        let _ = watermarks::read(bar, p, watermarks::Which::Cursor);
        let _ = refresh::cdclk_khz(bar);
    }
    let live = hotplug::scan(bar);
    let _ = backlight::read(bar);
    if let Some(port) = edp {
        let _ = aux::caps(bar, port, true);
        let mut edid = [0u8; 256];
        let _ = aux::read_edid(bar, port, &mut edid);
    }
    (lit, live)
}

#[test]
fn recorded_readouts_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "intel-display-") {
            let trace = Trace::load(&path).unwrap();
            let player = Player::new(&trace, Mode::Loose);
            let (lit, live) = boot_readout(&mut Bar(player.regs()), trace.meta_hex("edp").map(|p| p as u32));
            let rep = player.report();
            println!("{} lit={lit} live={live:#x}", rep.line(&path.display().to_string()));
            assert!(rep.faithful(), "{}: {rep}", path.display());
            if let Some(want) = trace.meta_hex("lit") { assert_eq!(lit as u64, want, "{}", path.display()); }
        }
    }
}

/// The same readout against a recording made on the host from a pipe the
/// test lights itself, so this file is exercised before any machine trace is
/// filed.
#[test]
fn a_dark_gpu_replays_faithfully() {
    use std::cell::RefCell;
    use harness::trace::{Recorder, Tap};
    struct Dark;
    impl Regs for Dark { fn read32(&mut self, _: u32) -> u32 { 0 } fn write32(&mut self, _: u32, _: u32) {} }
    struct R<'a>(Recorder<'a, Dark, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }
    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(Dark, Tap::new(&cell)));
        let mut lit = 0;
        for p in 0..regs::PIPES { if readout::read_pipe(&mut bar, p).enabled { lit += 1 } }
        let _ = hotplug::scan(&mut bar);
        let _ = backlight::read(&mut bar);
        assert_eq!(lit, 0);
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    assert_eq!(boot_readout(&mut Bar(player.regs()), None), (0, 0));
    let rep = player.report();
    assert!(rep.exact(), "{rep}");
}

#[test]
fn psr_dpcd_caps_probe_replays_faithfully() {
    use std::cell::RefCell;
    use harness::trace::{Recorder, Tap};
    struct Panel;
    impl Regs for Panel {
        fn read32(&mut self, o: u32) -> u32 {
            // Return AUX DONE + 3 bytes (native ACK, DPCD 0x070=3, 0x071=1).
            if o == regs::aux_ctl(0) { return regs::AUX_DONE | (3 << regs::AUX_SIZE_SHIFT); }
            if o == regs::aux_data(0, 0) { return 0x00_03_01_00; }
            0
        }
        fn write32(&mut self, _: u32, _: u32) {}
    }
    struct R<'a>(Recorder<'a, Panel, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }
    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(Panel, Tap::new(&cell)));
        let ctrl = sex_gpu_intel::psr::Controller::probe_after_takeover(&mut bar, 0, 0, false, 100);
        assert!(ctrl.is_supported());
        assert_eq!(ctrl.dpcd_caps, [3, 1]);
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let ctrl = sex_gpu_intel::psr::Controller::probe_after_takeover(&mut Bar(player.regs()), 0, 0, false, 100);
    assert!(ctrl.is_supported());
    assert_eq!(ctrl.dpcd_caps, [3, 1]);
    assert!(player.report().exact());
}
