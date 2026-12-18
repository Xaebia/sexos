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
    println!("{} trace=synthetic:in-memory-DarkGpu (synthetic dark GPU, not physical trace)", rep.line("synthetic:in-memory-DarkGpu"));
    assert!(rep.exact(), "{rep}");
}

/// Replays any physical x17 USB-C/DP-MST dock traces once filed under
/// `hw-reports/traces/<machine>/intel-mst-*.trace`.
#[test]
fn recorded_mst_traces_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "intel-mst-") {
            let trace = Trace::load(&path).unwrap();
            let player = Player::new(&trace, Mode::Loose);
            let mut bar = Bar(player.regs());
            let port = trace.meta_hex("port").unwrap_or(3) as u32;
            let _ = sex_gpu_intel::mst::read_mst_cap(&mut bar, port);
            let rep = player.report();
            println!("[hw_replay.mst] trace={} status={}", path.display(), rep.line("intel-mst"));
            assert!(rep.faithful(), "{}: {rep}", path.display());
        }
    }
}

/// SYNTHETIC host-recorded DP-MST AUX mock replay (`trace_id = synthetic:in-memory-MstMock`).
/// This exercises `read_mst_cap`, `set_mst_ctrl`, and `VcpiTable` against an in-memory DPCD double;
/// it is NOT a physical x17 USB-C dock capture (no `hw-reports/traces/*/intel-mst-*.trace` filed yet).
#[test]
fn synthetic_mst_mock_capability_and_vcpi_clear_replays_faithfully() {
    use std::cell::RefCell;
    use harness::trace::{Recorder, Tap};
    use sex_gpu_intel::mst;

    struct MstMock {
        dpcd: [u8; 0x300],
        aux_regs: [u32; 6],
    }
    impl MstMock {
        fn new() -> Self {
            let mut dpcd = [0u8; 0x300];
            dpcd[mst::dpcd::MSTM_CAP as usize] = mst::dpcd::MST_CAP_BIT;
            dpcd[mst::dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] = mst::dpcd::PAYLOAD_TABLE_UPDATED;
            Self { dpcd, aux_regs: [0; 6] }
        }
    }
    impl Regs for MstMock {
        fn read32(&mut self, offset: u32) -> u32 {
            for i in 0..5 {
                if offset == regs::aux_data(3, i) {
                    return self.aux_regs[1 + i as usize];
                }
            }
            if offset == regs::aux_ctl(3) {
                return self.aux_regs[0];
            }
            0
        }
        fn write32(&mut self, offset: u32, value: u32) {
            for i in 0..5 {
                if offset == regs::aux_data(3, i) {
                    self.aux_regs[1 + i as usize] = value;
                    return;
                }
            }
            if offset == regs::aux_ctl(3) && (value & regs::AUX_SEND_BUSY) != 0 {
                let mut msg = [0u8; 20];
                for i in 0..5 {
                    aux::unpack(self.aux_regs[1 + i], &mut msg[i * 4..i * 4 + 4]);
                }
                let n = ((value & regs::AUX_SIZE_MASK) >> regs::AUX_SIZE_SHIFT) as usize;
                let cmd = msg[0] >> 4;
                let addr = ((msg[0] & 0xf) as usize) << 16 | (msg[1] as usize) << 8 | msg[2] as usize;
                let len = if n > 3 { msg[3] as usize + 1 } else { 0 };
                let mut rep = [0u8; 20];
                let rlen = if cmd == aux::NATIVE_READ {
                    rep[1..1 + len].copy_from_slice(&self.dpcd[addr..addr + len]);
                    1 + len
                } else {
                    self.dpcd[addr..addr + len].copy_from_slice(&msg[4..4 + len]);
                    if addr == mst::dpcd::PAYLOAD_ALLOCATE_SET as usize {
                        self.dpcd[mst::dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] =
                            mst::dpcd::PAYLOAD_TABLE_UPDATED;
                    }
                    1
                };
                for (i, c) in rep[..rlen].chunks(4).enumerate() {
                    self.aux_regs[1 + i] = aux::pack(c);
                }
                self.aux_regs[0] = regs::AUX_DONE | ((rlen as u32) << regs::AUX_SIZE_SHIFT);
                return;
            }
            if offset == regs::aux_ctl(3) {
                self.aux_regs[0] = value;
            }
        }
    }
    struct R<'a>(Recorder<'a, MstMock, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }

    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(MstMock::new(), Tap::new(&cell)));
        let cap = mst::read_mst_cap(&mut bar, 3).unwrap();
        assert!(cap.mst_capable);
        mst::set_mst_ctrl(&mut bar, 3, true).unwrap();
        let mut vcpi = mst::VcpiTable::new();
        let e = vcpi.allocate(&mut bar, 3, mst::MstRad::ROOT, 1, 528, 13, Some(1)).unwrap();
        assert_eq!(e.vc_id, 1);
        vcpi.clear_all(&mut bar, 3).unwrap();
        mst::set_mst_ctrl(&mut bar, 3, false).unwrap();
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let mut bar = Bar(player.regs());
    let cap = mst::read_mst_cap(&mut bar, 3).unwrap();
    assert!(cap.mst_capable);
    mst::set_mst_ctrl(&mut bar, 3, true).unwrap();
    let mut vcpi = mst::VcpiTable::new();
    let _ = vcpi.allocate(&mut bar, 3, mst::MstRad::ROOT, 1, 528, 13, Some(1)).unwrap();
    vcpi.clear_all(&mut bar, 3).unwrap();
    mst::set_mst_ctrl(&mut bar, 3, false).unwrap();
    let rep = player.report();
    println!("{} trace=synthetic:in-memory-MstMock (not physical x17 dock capture)", rep.line("synthetic:in-memory-MstMock"));
    assert!(rep.exact(), "{rep}");
}
