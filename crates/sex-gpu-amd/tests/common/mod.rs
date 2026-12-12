// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Shared host-test harness for slice A5c: a simulated DCN 3.5 register file,
//! a scripted VBIOS whose command tables copy their parameter block into
//! marker registers, and a simulated DPCD sink.
#![allow(dead_code)]
use std::collections::HashMap;
use sex_gpu_amd::atom::{table as tbl, Host, Interpreter};
use sex_gpu_amd::dcn35::{dccg, dig, odm, otg, s1};
use sex_gpu_amd::modeset::Aux;
use sex_gpu_amd::{hpd, Error, Mmio};

// ---- scripted VBIOS ---------------------------------------------------------

/// Register dwords each table copies its parameter dwords to (outside DCN).
pub const TX_BASE: u32 = 0x7000;
pub const ENC_BASE: u32 = 0x7100;
pub const PIX_BASE: u32 = 0x7200;

const HEADER: usize = 0x100;
const COMMANDS: usize = 0x200;
const DATA: usize = 0x300;

/// A table with content revision `crev` that copies `dwords` PS dwords to
/// registers `base..base+dwords` (MOVE reg <- PS, dword aligned), then ends.
pub fn copy_table(crev: u8, dwords: u8, base: u32) -> Vec<u8> {
    let mut c = vec![];
    for i in 0..dwords {
        // MOVE (1) + K_REG (0), attribute: source PS (1), dword, destination dword.
        c.extend_from_slice(&[1, 1]);
        c.extend_from_slice(&((base + i as u32) as u16).to_le_bytes());
        c.push(i);
    }
    c.push(91); // EOT
    let mut t = vec![0u8; 6];
    t[0..2].copy_from_slice(&((6 + c.len()) as u16).to_le_bytes());
    t[2] = 2; t[3] = crev; t[4] = 0; t[5] = dwords * 4;
    t.extend(c);
    t
}

/// A 64 KiB ROM with the given command tables.
pub fn image(tables: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut b = vec![0u8; 0x10000];
    b[0] = 0x55; b[1] = 0xAA;
    b[0x48..0x4A].copy_from_slice(&(HEADER as u16).to_le_bytes());
    b[HEADER + 4..HEADER + 8].copy_from_slice(b"ATOM");
    b[HEADER + 0x1E..HEADER + 0x20].copy_from_slice(&(COMMANDS as u16).to_le_bytes());
    b[HEADER + 0x20..HEADER + 0x22].copy_from_slice(&(DATA as u16).to_le_bytes());
    b[COMMANDS..COMMANDS + 2].copy_from_slice(&(4 + 81 * 2u16).to_le_bytes());
    b[DATA..DATA + 2].copy_from_slice(&(4 + 35 * 2u16).to_le_bytes());
    let mut at = 0x1000;
    for (i, t) in tables {
        b[COMMANDS + 4 + 2 * *i as usize..][..2].copy_from_slice(&(at as u16).to_le_bytes());
        b[at..at + t.len()].copy_from_slice(t);
        at += (t.len() + 15) & !15;
    }
    b
}

/// The DCN 3.5.1 VBIOS shape: DIG1TransmitterControl `tx_crev` (6 or 7),
/// DIGxEncoderControl 5, SetPixelClock 7.
pub fn dcn35_rom(tx_crev: u8) -> Vec<u8> {
    let tx_dwords = if tx_crev == 7 { 15 } else { 8 };
    image(&[(tbl::DIG1_TRANSMITTER_CONTROL, copy_table(tx_crev, tx_dwords, TX_BASE)),
        (tbl::DIGX_ENCODER_CONTROL, copy_table(5, 3, ENC_BASE)),
        (tbl::SET_PIXEL_CLOCK, copy_table(7, 4, PIX_BASE))])
}

pub fn interpreter(img: &[u8]) -> Interpreter<'_> {
    let rom = sex_gpu_amd::vbios::Rom::parse(img).unwrap();
    let (c, d) = rom.master_tables();
    Interpreter::new(img, c, d)
}

// ---- DCN register file ----------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status { OtgClock, InputClock, OtgControl, VidStream, Fifo, Dentist, Hpd }

/// Registers with the status bits the sequences wait on following their
/// control bits, every write logged, every delay recorded.
pub struct Dcn {
    pub regs: HashMap<u32, u32>,
    pub log: Vec<(u32, u32)>,
    pub delays: Vec<u32>,
    pub hpd_high: bool,
    status: HashMap<u32, Status>,
}
impl Dcn {
    pub fn new() -> Dcn {
        let mut status = HashMap::new();
        for i in 0..6 {
            status.insert(otg::at(i, otg::CLOCK_CONTROL), Status::OtgClock);
            status.insert(odm::at(i, odm::INPUT_CLOCK_CONTROL), Status::InputClock);
            status.insert(otg::at(i, otg::CONTROL), Status::OtgControl);
            status.insert(dig::at(i, dig::DP_VID_STREAM_CNTL), Status::VidStream);
            status.insert(dig::at(i, dig::FIFO_CTRL0), Status::Fifo);
            status.insert(hpd::hpd(i, hpd::HPD_INT_STATUS), Status::Hpd);
        }
        status.insert(s1(dccg::DENTIST_DISPCLK_CNTL), Status::Dentist);
        Dcn { regs: HashMap::new(), log: vec![], delays: vec![], hpd_high: true, status }
    }
    pub fn get(&self, o: u32) -> u32 { *self.regs.get(&o).unwrap_or(&0) }
    pub fn set(&mut self, o: u32, v: u32) { self.regs.insert(o, v); }
    /// The parameter blocks the tables at `base` received, one per call.
    pub fn calls(&self, base: u32, dwords: u32) -> Vec<Vec<u32>> {
        let mut out = vec![];
        let mut cur: Vec<u32> = vec![];
        for &(o, v) in &self.log {
            let d = o / 4;
            if d >= base && d < base + dwords {
                if d == base && !cur.is_empty() { out.push(core::mem::take(&mut cur)); }
                cur.push(v);
            }
        }
        if !cur.is_empty() { out.push(cur); }
        out
    }
    /// Values written to `o`, in order.
    pub fn writes_to(&self, o: u32) -> Vec<u32> { self.log.iter().filter(|w| w.0 == o).map(|w| w.1).collect() }
    pub fn total_delay_us(&self) -> u64 { self.delays.iter().map(|&d| d as u64).sum() }
}
impl Mmio for Dcn {
    fn read(&mut self, o: u32) -> u32 {
        let v = self.get(o);
        match self.status.get(&o) {
            Some(Status::OtgClock) => (v & !(otg::CLOCK_ON | otg::BUSY)) | if v & otg::CLOCK_EN != 0 { otg::CLOCK_ON } else { 0 },
            Some(Status::InputClock) => (v & !odm::INPUT_CLK_ON) | if v & odm::INPUT_CLK_EN != 0 { odm::INPUT_CLK_ON } else { 0 },
            Some(Status::OtgControl) => (v & !otg::CURRENT_MASTER_EN_STATE) | if v & otg::MASTER_EN != 0 { otg::CURRENT_MASTER_EN_STATE } else { 0 },
            Some(Status::VidStream) => (v & !dig::DP_VID_STREAM_STATUS) | if v & dig::DP_VID_STREAM_ENABLE != 0 { dig::DP_VID_STREAM_STATUS } else { 0 },
            Some(Status::Fifo) => (v & !dig::FIFO_RESET_DONE) | if v & dig::FIFO_RESET != 0 { dig::FIFO_RESET_DONE } else { 0 },
            Some(Status::Dentist) => v | dccg::DENTIST_DISPCLK_CHG_DONE,
            Some(Status::Hpd) => if self.hpd_high { v | hpd::HPD_SENSE } else { v & !hpd::HPD_SENSE },
            None => v,
        }
    }
    fn write(&mut self, o: u32, v: u32) {
        // Status bits are read-only: what a read-modify-write carries back is dropped.
        let ro = match self.status.get(&o) {
            Some(Status::OtgClock) => otg::CLOCK_ON | otg::BUSY,
            Some(Status::InputClock) => odm::INPUT_CLK_ON,
            Some(Status::OtgControl) => otg::CURRENT_MASTER_EN_STATE,
            Some(Status::VidStream) => dig::DP_VID_STREAM_STATUS,
            Some(Status::Fifo) => dig::FIFO_RESET_DONE,
            Some(Status::Dentist) => dccg::DENTIST_DISPCLK_CHG_DONE,
            Some(Status::Hpd) => hpd::HPD_SENSE,
            None => 0,
        };
        self.log.push((o, v & !ro));
        self.regs.insert(o, v & !ro);
    }
}
impl Host for Dcn {
    fn delay_us(&mut self, us: u32) { self.delays.push(us); self.log.push((DELAY, us)); }
    fn register_dwords(&self) -> u32 { 0x10000 }
}
/// Delays show up in the write log under this offset.
pub const DELAY: u32 = u32::MAX;

// ---- DPCD sink --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behaviour {
    /// Clock recovery on TPS1, everything locked on the EQ pattern.
    Cooperative,
    /// Asks for this voltage swing on every lane before it gets clock recovery.
    WantsSwing(u8),
    /// Answers AUX but never locks.
    Dead,
}

/// A DPCD sink: 0x3000 bytes of registers, training status computed from the
/// pattern and lane sets written to it, every write logged.
pub struct Sink {
    pub mem: Vec<u8>,
    pub behaviour: Behaviour,
    pub writes: Vec<(u32, Vec<u8>)>,
    /// Answer no AUX at all.
    pub silent: bool,
}

/// The eDP 1.4 intermediate link rates of the test panel, in 200 kHz units:
/// 1.62, 2.7, 5.4, 6.75 and 8.1 Gbps.
pub const ILR: [u16; 5] = [8100, 13500, 27000, 33750, 40500];

impl Sink {
    /// An eDP 1.4 panel: DPCD 1.4, HBR3 x4, TPS3, alternate scrambler reset, ILR table.
    pub fn edp(behaviour: Behaviour) -> Sink {
        let mut mem = vec![0u8; 0x3000];
        mem[0x000] = 0x14;
        mem[0x001] = 0x1E;
        mem[0x002] = 0x80 | 0x40 | 4;
        mem[0x003] = 0x01;
        mem[0x00D] = 0x01 | 0x02;
        for (i, r) in ILR.iter().enumerate() { mem[0x010 + 2 * i..][..2].copy_from_slice(&r.to_le_bytes()); }
        mem[0x700] = 0x03;
        mem[0x205] = 0x01;
        Sink { mem, behaviour, writes: vec![], silent: false }
    }
    pub fn written(&self, addr: u32) -> Vec<Vec<u8>> { self.writes.iter().filter(|w| w.0 == addr).map(|w| w.1.clone()).collect() }
    fn update_status(&mut self) {
        let lanes = (self.mem[0x101] & 0x1F).clamp(1, 4) as usize;
        let pattern = self.mem[0x102] & 0x0F;
        let mut st = [0u8; 4];
        let mut adj = [0u8; 4];
        let mut align = 0u8;
        match self.behaviour {
            Behaviour::Dead => {}
            b => {
                let want = if let Behaviour::WantsSwing(v) = b { v } else { 0 };
                let swing_ok = (0..lanes).all(|l| self.mem[0x103 + l] & 3 >= want);
                for l in 0..lanes { adj[l] = want & 3; }
                if pattern != 0 && swing_ok {
                    for s in st.iter_mut().take(lanes) { *s = if pattern == 1 { 0x1 } else { 0x7 }; }
                    if pattern != 1 { align = 1; }
                }
            }
        }
        self.mem[0x202] = st[0] | st[1] << 4;
        self.mem[0x203] = st[2] | st[3] << 4;
        self.mem[0x204] = align;
        self.mem[0x206] = adj[0] | adj[1] << 4;
        self.mem[0x207] = adj[2] | adj[3] << 4;
    }
}
impl Aux for Sink {
    fn read<M: Mmio>(&mut self, _m: &mut M, addr: u32, buf: &mut [u8]) -> Result<(), Error> {
        if self.silent { return Err(Error::Timeout(0)); }
        buf.copy_from_slice(&self.mem[addr as usize..addr as usize + buf.len()]);
        Ok(())
    }
    fn write<M: Mmio>(&mut self, _m: &mut M, addr: u32, data: &[u8]) -> Result<(), Error> {
        if self.silent { return Err(Error::Timeout(0)); }
        self.writes.push((addr, data.to_vec()));
        self.mem[addr as usize..addr as usize + data.len()].copy_from_slice(data);
        if addr == 0x600 { self.mem[0x205] = (data[0] == 1) as u8; }
        if (0x101..=0x106).contains(&addr) || (addr < 0x101 && addr as usize + data.len() > 0x101) { self.update_status(); }
        Ok(())
    }
}
