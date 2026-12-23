// SPDX-License-Identifier: GPL-3.0-only
//! Realtek RTS522A / RTS525A PCIe card reader (`crates/sex-sdhci`): hostile
//! BAR0 MMIO / HAIMR / SG descriptor / 32-phase tuning fuzz target.
#![cfg_attr(all(fuzzing, feature = "libfuzzer"), no_main)]
#![allow(dead_code)]
use sexos_driver_fuzz::{tick, Src};
use std::cell::{Cell, RefCell};

struct FuzzRegs {
    src: RefCell<Src<'static>>,
}

impl harness::Regs for FuzzRegs {
    fn read32(&mut self, _offset: u32) -> u32 {
        tick();
        let mut s = self.src.borrow_mut();
        if s.is_empty() { 0 } else { s.u32() & !sex_sdhci::HAIMR_TRANS_START }
    }
    fn write32(&mut self, _offset: u32, _value: u32) {
        tick();
    }
}

struct FuzzClock(Cell<u64>);
impl harness::Clock for FuzzClock {
    fn now_ms(&mut self) -> u64 {
        let t = self.0.get().saturating_add(1);
        self.0.set(t);
        t
    }
    fn sleep_ms(&mut self, ms: u64) {
        self.0.set(self.0.get().saturating_add(ms.min(10)));
    }
}

fn run(d: &[u8]) {
    let leaked: &'static [u8] = Box::leak(d.to_vec().into_boxed_slice());
    let mut s = Src::new(leaked);
    let mask = s.u32();
    let _ = sex_sdhci::select_best_tuning_phase(mask);
    let addr = s.u64();
    let len = s.u32();
    let mut table = [sex_sdhci::SgDesc::default(); 2];
    let _ = sex_sdhci::build_sg_table(&[(addr, len)], sex_sdhci::DEFAULT_DMA_LIMIT, &mut table);

    let mut clock = FuzzClock(Cell::new(0));
    let mut sink = harness::record::Sink::new(|_| {});
    let kind = if s.u8() & 1 == 0 { sex_sdhci::ChipKind::Rts525a } else { sex_sdhci::ChipKind::Rts522a };
    let regs = FuzzRegs { src: RefCell::new(s) };
    if let Ok(mut cr) = sex_sdhci::CardReader::start(regs, kind, &mut clock, &mut sink) {
        let _ = cr.poll_card_detect(&mut sink);
        let _ = cr.probe_card(&mut clock, &mut sink);
    }
}

fn seeds() -> Vec<Vec<u8>> {
    vec![vec![0xFF; 64], vec![0x00; 64], vec![0xAA; 128]]
}

sexos_driver_fuzz::fuzz!(run, seeds);
