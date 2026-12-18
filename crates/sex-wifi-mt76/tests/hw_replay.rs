// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hardware replay scaffolding for MediaTek MT7921/MT7922/MT7925 (ASUS TUF A14).
//!
//! Plays back every `hw-reports/traces/<machine>/wifi-mt76-*.trace` captured on
//! real hardware (`docs/sdk/HARDWARE_REPLAY.md`), plus a host-recorded self-check
//! so the runner is always exercised in CI.
use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::Regs;
use sex_wifi_mt76::devices;
use sex_wifi_mt76::power::{self, Identity};
use sex_wifi_mt76::remap::Remap;
use sex_wifi_mt76::Mmio;

struct Bar(ReplayRegs);
impl Mmio for Bar {
    fn read32(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write32(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

fn probe_chip(bar: &mut Bar, vendor: u16, device: u16) -> Option<Identity> {
    let chip = devices::identify(vendor, device)?;
    let mut remap = Remap::new(chip.family);
    power::identify(chip, &mut remap, bar).ok()
}

#[test]
fn recorded_mt76_probes_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "wifi-mt76-") {
            let trace = Trace::load(&path).unwrap();
            let vendor = trace.meta_hex("vendor").unwrap_or(0x14c3) as u16;
            let device = trace.meta_hex("device").unwrap_or(0x7925) as u16;
            let player = Player::new(&trace, Mode::Loose);
            let id = probe_chip(&mut Bar(player.regs()), vendor, device);
            let rep = player.report();
            println!("{} id={id:?}", rep.line(&path.display().to_string()));
            assert!(rep.faithful(), "{}: {rep}", path.display());
            if let Some(want) = trace.meta_hex("chip_id") {
                assert_eq!(id.map(|i| i.chip_id as u64), Some(want), "{}", path.display());
            }
        }
    }
}

#[test]
fn dark_mt7925_probe_replays_faithfully() {
    use harness::trace::{Recorder, Tap};
    use sex_wifi_mt76::regs as r;
    use std::cell::RefCell;

    struct FakeMt7925 {
        l1: u32,
        l2: u32,
    }
    impl Regs for FakeMt7925 {
        fn read32(&mut self, offset: u32) -> u32 {
            // MT7925 CONN_INFRA_BASE (0x1800_0000) maps into L2 window or fixed remap.
            if offset == r::HIF_REMAP_L2_7925 {
                return self.l2;
            }
            if offset == r::HIF_REMAP_L1_7925 {
                return self.l1;
            }
            // Chip ID low bits 0x7925, HW rev 0x8a00
            if offset & 0xfff == (r::HW_CHIPID & 0xfff) {
                return 0x7925;
            }
            if offset & 0xfff == (r::HW_REV & 0xfff) {
                return 0x0000_8a00;
            }
            0
        }
        fn write32(&mut self, offset: u32, val: u32) {
            if offset == r::HIF_REMAP_L2_7925 {
                self.l2 = val;
            } else if offset == r::HIF_REMAP_L1_7925 {
                self.l1 = val;
            }
        }
    }
    struct R<'a>(Recorder<'a, FakeMt7925, Trace>);
    impl Mmio for R<'_> {
        fn read32(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write32(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }

    let cell = RefCell::new(Trace::default());
    let first = {
        let mut bar = R(Recorder::new(FakeMt7925 { l1: 0, l2: 0 }, Tap::new(&cell)));
        let chip = devices::identify(0x14c3, 0x7925).unwrap();
        let mut remap = Remap::new(chip.family);
        power::identify(chip, &mut remap, &mut bar).unwrap()
    };
    assert_eq!(first.chip_id, 0x7925);

    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let replayed = probe_chip(&mut Bar(player.regs()), 0x14c3, 0x7925).unwrap();
    assert_eq!(replayed.chip_id, 0x7925);
    assert!(player.report().exact(), "{}", player.report());
}
