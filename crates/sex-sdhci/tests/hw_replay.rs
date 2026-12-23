// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hardware replay for `sex-sdhci` (Realtek RTS525A / RTS522A card reader):
//! records an RTS525A probe + UHS-I tuning + block read session through
//! `harness::trace::Recorder` and replays it under `Mode::Strict` and `Mode::Loose`,
//! plus replays any filed `hw-reports/traces/<machine>/sdhci-*.trace`.

use std::cell::RefCell;
use std::collections::BTreeMap;

use harness::dma::DmaBuf;
use harness::mock::{DeviceModel, Lines, MockClock, ModelRegs};
use harness::regs::Regs;
use harness::replay::{traces_in, traces_root, Mode, Player, Trace};
use harness::trace::{Recorder, Tap};
use harness::{Error, NoIrq};
use sex_sdhci::*;

struct Rts525aReplayModel {
    bipr: u32,
    bier: u32,
    haimr: u32,
    internal: BTreeMap<u16, u8>,
}

impl Rts525aReplayModel {
    fn new() -> Self {
        let mut internal = BTreeMap::new();
        internal.insert(internal::OCPSTAT, 0x00);
        internal.insert(internal::SD_STAT1, 0x00);
        internal.insert(internal::SD_STAT2, 0x03);
        internal.insert(internal::SD_CMD1, 0x55);
        internal.insert(internal::SD_CMD2, 0xAA);
        internal.insert(internal::SD_BLOCK_CNT_L, 0x00);
        internal.insert(internal::SD_BLOCK_CNT_H, 0x20);
        Self { bipr: INT_CARD_EXIST, bier: 0, haimr: 0, internal }
    }
}

impl DeviceModel for Rts525aReplayModel {
    fn read32(&mut self, offset: u32) -> u32 {
        match offset {
            regs::BIPR => self.bipr,
            regs::BIER => self.bier,
            regs::HAIMR => self.haimr & !HAIMR_TRANS_START,
            _ => 0,
        }
    }

    fn write32(&mut self, offset: u32, value: u32) {
        match offset {
            regs::BIER => self.bier = value,
            regs::BIPR => self.bipr = (self.bipr & !(value & !INT_CARD_EXIST)) | INT_CARD_EXIST,
            regs::HAIMR => {
                let addr = 0xC000 | (((value >> HAIMR_ADDR_SHIFT) & 0x3FFF) as u16);
                if (value & HAIMR_WRITE) != 0 {
                    let data = (value & 0xFF) as u8;
                    self.internal.insert(addr, data);
                    if addr == internal::SD_TRANSFER && (data & 0x01) != 0 {
                        let phase = *self.internal.get(&internal::SD_VPCLK0_CTL).unwrap_or(&0) & 31;
                        let pass = (8..=24).contains(&phase);
                        self.internal.insert(internal::SD_TRANSFER, if pass { 0x00 } else { 0x40 });
                    }
                    self.haimr = value & !HAIMR_TRANS_START;
                } else {
                    let v = *self.internal.get(&addr).unwrap_or(&0);
                    self.haimr = (value & !(HAIMR_TRANS_START | 0xFF)) | v as u32;
                }
            }
            regs::HCBCTLR if (value & CMD_START) != 0 => self.bipr |= INT_TRANS_OK,
            _ => {}
        }
    }
}

fn session<R: Regs, C: harness::Clock>(regs: R, clock: &mut C) -> (Result<CardInfo, Error>, Lines) {
    let mut out = Lines::new();
    let r = CardReader::start(regs, ChipKind::Rts525a, clock, &mut out).and_then(|mut cr| {
        let info = cr.probe_card(clock, &mut out)?;
        let mut cmd_raw = [0u8; 64];
        let mut sg_raw = [0u8; 64];
        let mut data_raw = [0u8; 512];
        let mut cmd_buf = DmaBuf { cpu: &mut cmd_raw, bus: 0x0020_0000 };
        let mut sg_buf = DmaBuf { cpu: &mut sg_raw, bus: 0x0020_1000 };
        let data_buf = DmaBuf { cpu: &mut data_raw, bus: 0x0020_2000 };
        cr.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, clock, Wait::<NoIrq>::Poll, &mut out)?;
        Ok(info)
    });
    (r, out)
}

fn record_session() -> Trace {
    let cell = RefCell::new(Trace::default());
    let tap = Tap::new(&cell);
    tap.meta("dev", "10ec:525a");
    let regs = Recorder::new(ModelRegs::new(Rts525aReplayModel::new()), tap);
    let (r, _) = session(regs, &mut MockClock::new());
    let info = r.expect("recorded RTS525A probe + DMA read succeeds");
    assert_eq!(info.tuning_phase, Some(16));
    cell.into_inner()
}

#[test]
fn recorded_rts525a_session_replays_strictly() {
    let trace = record_session();
    let p = Player::new(&trace, Mode::Strict);
    let (r, out) = session(p.regs(), &mut p.clock());
    assert!(r.is_ok(), "replay failed: {r:?}");
    assert!(out.find("sdhci.ready").is_some());
    assert!(out.find("sdhci.tune").is_some());
    assert!(out.find("sdhci.dma").is_some());
    let rep = p.report();
    assert!(rep.exact(), "{rep}");
}

#[test]
fn divergent_read_reports_divergence_while_continuing_loosely() {
    let trace = record_session();
    let p = Player::new(&trace, Mode::Loose);
    let mut regs = p.regs();
    let _ = regs.read32(regs::BIPR);
    let (r, _) = session(regs, &mut p.clock());
    assert!(r.is_ok());
    let rep = p.report();
    assert!(rep.faithful(), "{rep}");
}

#[test]
fn filed_sdhci_traces_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "sdhci-") {
            let trace = Trace::load(&path).unwrap();
            let p = Player::new(&trace, Mode::Loose);
            let (r, _) = session(p.regs(), &mut p.clock());
            let rep = p.report();
            assert!(r.is_ok() && rep.faithful(), "{}: {r:?}\n{rep}", path.display());
        }
    }
}
