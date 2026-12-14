// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A simulated SMU mailbox and root complex, for the tests here and in other crates.
#![cfg_attr(not(test), allow(dead_code))]

extern crate alloc;
use crate::mailbox::{self, Layout, Regs};
use crate::smn;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// An SMU that answers every message at once. It remembers the PMF limits it was given,
/// so "get" messages read them back.
pub struct Smu {
    pub layout: Layout,
    pub regs: BTreeMap<u32, u32>,
    pub writes: Vec<(u32, u32)>,
    pub messages: Vec<(u8, u32)>,
    /// (message, answer) for "get" messages, used once each.
    pub answers: Vec<(u8, u32)>,
    /// (message, response) refused once each.
    pub refuse: Vec<(u8, u32)>,
    /// Response for any other message.
    pub reply: u32,
    /// The response register never becomes non-zero.
    pub hung: bool,
    /// Ready at first, but never answers a message.
    pub never_finish: bool,
    pub waited_us: u64,
}

impl Smu {
    pub fn new(layout: Layout) -> Self {
        let mut regs = BTreeMap::new();
        regs.insert(layout.response, mailbox::OK);
        Self { layout, regs, writes: Vec::new(), messages: Vec::new(), answers: Vec::new(), refuse: Vec::new(),
            reply: mailbox::OK, hung: false, never_finish: false, waited_us: 0 }
    }
}

impl Regs for Smu {
    fn read32(&mut self, offset: u32) -> u32 {
        if self.hung && offset == self.layout.response { return 0; }
        self.regs.get(&offset).copied().unwrap_or(0)
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.writes.push((offset, value));
        self.regs.insert(offset, value);
        if offset != self.layout.message { return; }
        let msg = value as u8;
        let arg = self.regs.get(&self.layout.argument).copied().unwrap_or(0);
        self.messages.push((msg, arg));
        if self.never_finish { return; }
        let response = match self.refuse.iter().position(|(m, _)| *m == msg) {
            Some(i) => self.refuse.remove(i).1,
            None => self.reply,
        };
        if response == mailbox::OK {
            // PMF: a set is remembered under its get message (set id + 8).
            if matches!(msg, 0x03 | 0x05 | 0x07) { self.regs.insert(0x1_0000 + msg as u32 + 8, arg); }
            let answer = match self.answers.iter().position(|(m, _)| *m == msg) {
                Some(i) => Some(self.answers.remove(i).1),
                None => self.regs.get(&(0x1_0000 + msg as u32)).copied(),
            };
            if let Some(a) = answer { self.regs.insert(self.layout.argument, a); }
        }
        self.regs.insert(self.layout.response, response);
    }
    fn delay_us(&mut self, us: u32) { self.waited_us += us as u64; }
}

/// A root complex with the SMN index/data pair.
pub struct RootComplex { index: u32, pub smn: BTreeMap<u32, u32>, pub smn_writes: Vec<(u32, u32)> }

impl RootComplex {
    pub fn new(base_lo: u32, base_hi: u32) -> Self {
        let mut smn = BTreeMap::new();
        smn.insert(smn::BASE_LO, base_lo);
        smn.insert(smn::BASE_HI, base_hi);
        Self { index: 0, smn, smn_writes: Vec::new() }
    }
}

impl smn::Config for RootComplex {
    fn read32(&mut self, offset: u16) -> Option<u32> {
        (offset == smn::DATA).then(|| self.smn.get(&self.index).copied().unwrap_or(0))
    }
    fn write32(&mut self, offset: u16, value: u32) -> bool {
        match offset {
            smn::INDEX => self.index = value,
            smn::DATA => { self.smn.insert(self.index, value); self.smn_writes.push((self.index, value)); }
            _ => return false,
        }
        true
    }
}

/// Physical memory: every word reads (0 unless written), unless `refuse` is set, as the
/// kernel refuses RAM.
#[derive(Default)]
pub struct Memory { pub words: BTreeMap<u64, u32>, pub writes: usize, pub refuse: bool }

impl crate::pmc::Dram for Memory {
    fn read32(&mut self, address: u64) -> Option<u32> {
        if self.refuse { return None; }
        Some(self.words.get(&address).copied().unwrap_or(0))
    }
    fn write32(&mut self, address: u64, value: u32) -> bool {
        if self.refuse { return false; }
        self.words.insert(address, value);
        self.writes += 1;
        true
    }
}

/// A static slider table like a 70 W-class laptop's: AC perf/balanced/saver, then battery.
pub fn slider_table() -> Vec<u8> {
    // (spl, sppt, fppt, sppt_apu_only, stt_min, skin_apu, skin_hs2, fan)
    let rows: [(u32, u32, u32, u32, u32, u8, u8, u32); 6] = [
        (70_000, 80_000, 90_000, 60_000, 30_000, 50, 48, 0),
        (55_000, 65_000, 75_000, 50_000, 28_000, 47, 45, 1),
        (35_000, 45_000, 55_000, 32_000, 24_000, 45, 43, 2),
        (45_000, 55_000, 65_000, 40_000, 25_000, 46, 44, 0),
        (35_000, 42_000, 50_000, 30_000, 22_000, 44, 42, 1),
        (25_000, 30_000, 35_000, 22_000, 20_000, 42, 40, 2),
    ];
    let mut b = Vec::new();
    b.extend_from_slice(&((2 + 6 * crate::pmf::ROW) as u16).to_le_bytes());
    for (spl, sppt, fppt, apu, stt, sa, sh, fan) in rows {
        for v in [fppt, sppt, apu, spl, stt] { b.extend_from_slice(&v.to_le_bytes()); }
        b.push(sa);
        b.push(sh);
        b.extend_from_slice(&fan.to_le_bytes());
    }
    b
}
