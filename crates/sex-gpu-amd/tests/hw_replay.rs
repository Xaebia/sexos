// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hardware replay scaffolding for AMD DCN 3.5+ (ASUS TUF A14 / Radeon 8060S).
//!
//! Plays back every `hw-reports/traces/<machine>/amd-display-*.trace` captured
//! on real hardware (see `docs/sdk/HARDWARE_REPLAY.md`), plus a host-recorded
//! dark-GPU self-check so the replay runner is always exercised in CI.
use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::Regs;
use sex_gpu_amd::{identify, readout, refresh, Mmio};

struct Bar(ReplayRegs);
impl Mmio for Bar {
    fn read(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

fn boot_readout(bar: &mut Bar, device_id: u16) -> u32 {
    let Some(asic) = identify(0x1002, device_id) else { return 0 };
    let _ap = readout::read_aperture(bar, &asic);
    let mut lit = 0u32;
    let mut otgs = [None; 6];
    readout::for_each_head(bar, &asic, |h| {
        if (lit as usize) < otgs.len() {
            otgs[lit as usize] = Some(h.otg.otg);
        }
        lit += 1;
    });
    for otg in otgs.into_iter().flatten() {
        let _dto = refresh::read_dto(bar, otg);
        let _odm = refresh::odm_segments(bar, otg);
    }
    lit
}

#[test]
fn recorded_amd_readouts_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "amd-display-") {
            let trace = Trace::load(&path).unwrap();
            let dev = trace.meta_hex("device").unwrap_or(0x1586) as u16;
            let player = Player::new(&trace, Mode::Loose);
            let lit = boot_readout(&mut Bar(player.regs()), dev);
            let rep = player.report();
            println!("{} lit={lit}", rep.line(&path.display().to_string()));
            assert!(rep.faithful(), "{}: {rep}", path.display());
            if let Some(want) = trace.meta_hex("lit") {
                assert_eq!(lit as u64, want, "{}", path.display());
            }
        }
    }
}

#[test]
fn dark_amd_dcn35_replays_faithfully() {
    use harness::trace::{Recorder, Tap};
    use std::cell::RefCell;

    struct Dark;
    impl Regs for Dark {
        fn read32(&mut self, _: u32) -> u32 { 0 }
        fn write32(&mut self, _: u32, _: u32) {}
    }
    struct R<'a>(Recorder<'a, Dark, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }

    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(Dark, Tap::new(&cell)));
        let asic = identify(0x1002, 0x1586).unwrap();
        let _ = readout::read_aperture(&mut bar, &asic);
        readout::for_each_head(&mut bar, &asic, |_| {});
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let lit = boot_readout(&mut Bar(player.regs()), 0x1586);
    assert_eq!(lit, 0);
    assert!(player.report().exact());
}
