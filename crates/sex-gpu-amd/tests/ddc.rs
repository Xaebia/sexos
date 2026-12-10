// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5d: EDID and SCDC over DCN's I2C engine. A small model of the
//! DC_I2C block (arbitration, the 538-byte index/data buffer, GO running the
//! queued transactions against an EDID ROM and SCDC registers) checks what
//! comes back; the write log is compared with amdgpu's `dce_i2c_hw.c`
//! sequence written out by hand with literal offsets.
use std::collections::HashMap;
use sex_gpu_amd::atom::Host;
use sex_gpu_amd::ddc::{self, Line};
use sex_gpu_amd::{Error, Mmio};

const fn s1(x: u32) -> u32 { (0xC0 + x) * 4 }
const fn s2(x: u32) -> u32 { (0x34C0 + x) * 4 }
const CONTROL: u32 = s2(0x1E98);
const ARB: u32 = s2(0x1E99);
const SW_STATUS: u32 = s2(0x1E9B);
const DATA: u32 = s2(0x1EB2);
const DELAY: u32 = u32::MAX;

struct I2c {
    regs: HashMap<u32, u32>,
    log: Vec<(u32, u32)>,
    owned: bool,
    busy_reads: u32,
    done: bool,
    buf: [u8; 1024],
    index: usize,
    edid: Vec<u8>,
    segment: u8,
    scdc: [u8; 256],
    nack: bool,
}
impl I2c {
    fn new(edid: Vec<u8>) -> I2c {
        let mut regs = HashMap::new();
        regs.insert(s1(0x7B), 0x30 | 2 << 8); // MICROSECOND_TIME_BASE_DIV: 48, XTAL_REF_DIV 2
        regs.insert(s2(0x28D0 + 4), 0x1_0101); // DDC2 MASK: both pins masked, pad in AUX mode, no pull-downs
        I2c { regs, log: vec![], owned: false, busy_reads: 0, done: false, buf: [0; 1024], index: 0, edid, segment: 0, scdc: [0; 256], nack: false }
    }
    fn get(&self, o: u32) -> u32 { *self.regs.get(&o).unwrap_or(&0) }
    /// Run the queued transactions: [address, data...] per transaction; a
    /// read's reply lands right after its address byte.
    fn go(&mut self) {
        let count = ((self.get(CONTROL) >> 20) & 3) + 1;
        let mut at = 0;
        let mut offset = 0u8;
        for t in 0..count {
            let tr = self.get(s2(0x1EAE + t));
            let len = ((tr >> 16) & 0x3FF) as usize;
            let addr = self.buf[at] >> 1;
            at += 1;
            if addr != 0x50 && addr != 0x30 && addr != 0x54 { self.nack = true; return; }
            if tr & 1 == 0 {
                match addr { 0x30 => self.segment = self.buf[at], 0x50 => offset = self.buf[at], _ => {
                    offset = self.buf[at];
                    if len == 2 { self.scdc[offset as usize] = self.buf[at + 1]; }
                } }
                at += len;
            } else {
                for k in 0..len {
                    let i = offset as usize + k;
                    self.buf[at + k] = if addr == 0x50 { self.edid.get(self.segment as usize * 256 + i).copied().unwrap_or(0xFF) } else { self.scdc[i & 0xFF] };
                }
                at += len;
            }
        }
        self.segment = 0;
    }
}
impl Mmio for I2c {
    fn read(&mut self, o: u32) -> u32 {
        match o {
            ARB => self.get(o) | if self.owned { 1 << 2 } else { 0 },
            SW_STATUS => {
                if self.busy_reads > 0 { self.busy_reads -= 1; return 1; }
                if self.nack { return 0x100 | 0x4; }
                if self.done { 0x4 } else { 0 }
            }
            DATA => { let v = (self.buf[self.index] as u32) << 8; self.index += 1; v }
            _ => self.get(o),
        }
    }
    fn write(&mut self, o: u32, v: u32) {
        self.log.push((o, v));
        match o {
            ARB => {
                if v & 1 << 20 != 0 && v & 1 << 21 == 0 { self.owned = true; }
                // SW_DONE_USING_I2C_REG ends the ownership and clears the request.
                if v & 1 << 21 != 0 { self.owned = false; self.regs.insert(o, v & !(0xC | 3 << 20)); } else { self.regs.insert(o, v & !0xC); }
            }
            CONTROL => {
                if v & 0x8 != 0 { self.done = false; self.nack = false; }
                self.regs.insert(o, v);
                if v & 1 != 0 && self.owned { self.busy_reads = 1; self.done = true; self.go(); }
            }
            DATA => {
                if v & 1 << 31 != 0 { self.index = ((v >> 16) & 0x3FF) as usize; }
                if v & 1 == 0 { self.buf[self.index] = (v >> 8) as u8; self.index += 1; }
                self.regs.insert(o, v);
            }
            _ => { self.regs.insert(o, v); }
        }
    }
}
impl Host for I2c {
    fn delay_us(&mut self, us: u32) { self.log.push((DELAY, us)); }
    fn register_dwords(&self) -> u32 { 0x10000 }
}

fn edid(blocks: usize) -> Vec<u8> {
    let mut e = vec![0u8; 128 * blocks];
    e[..8].copy_from_slice(&[0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0]);
    e[126] = (blocks - 1) as u8;
    for (i, b) in e.iter_mut().enumerate().skip(8) { if i % 128 != 126 && i != 126 { *b = (i * 7) as u8; } }
    e[128] = 0x02;
    e
}
const LINE: Line = Line { line: 1, crystal_khz: 48_000 };

#[test]
fn edid_block_read_follows_dce_i2c_hw() {
    let mut m = I2c::new(edid(2));
    let mut out = [0u8; 128];
    ddc::read_edid_block(&mut m, LINE, 0, &mut out).unwrap();
    assert_eq!(&out[..], &m.edid[..128]);
    let (mask, a, en) = (s2(0x28D4), s2(0x28D5), s2(0x28D6));
    let (speed, setup) = (s2(0x1EA4), s2(0x1EA5));
    let want: Vec<(u32, u32)> = vec![
        // dal_ddc_open: data pin then clock pin to hardware mode, pull-downs on, pad out of AUX mode, I2C pad mode, RX select
        (mask, 0x1_0001), (mask, 0x1_0000), (mask, 0x1_1010), (mask, 0x1010), (s2(0x291D), 0x2000), (s2(0x28FF), 0x1000),
        // setup_engine
        (CONTROL, 0), (s2(0x1EDE), 0), (setup, 0x8), (ARB, 1 << 20), (speed, 240 << 16 | 2 << 8 | 2), (CONTROL, 0x108),
        (setup, 3 << 24 | 0x40 | 0x8 | 0x4), (ARB, 1 << 20 | 1 << 2),
        // dce_i2c_submit_command_hw: speed, payload 1 (write offset 0, MOT), payload 2 (read 128, last)
        (speed, 240 << 16 | 2 << 8 | 2),
        (s2(0x1EAE), 1 << 16 | 0x1100), (DATA, 1 << 31 | 0xA0 << 8), (DATA, 0),
        (s2(0x1EAF), 128 << 16 | 0x3101), (DATA, 0xA1 << 8),
        (CONTROL, 0x108), (setup, 3 << 24 | 0x40 | 0x8 | 0x4), (CONTROL, 1 << 20 | 0x100), (CONTROL, 1 << 20 | 0x101),
        (DELAY, 1),
        // process_channel_reply from index 3
        (DATA, 1 << 31 | 3 << 16 | 1),
        // release_engine, dal_ddc_close (clock pin, then data pin)
        (CONTROL, 1 << 20 | 0x109), (speed, 240 << 16 | 2 << 8 | 2), (ARB, 3 << 20 | 1 << 2), (s2(0x1EDE), 1),
        (mask, 0x1011), (a, 0), (en, 0), (mask, 0x1111), (a, 0), (en, 0),
    ];
    assert_eq!(m.log.len(), want.len(), "{:x?}", m.log);
    for (i, (got, w)) in m.log.iter().zip(want.iter()).enumerate() {
        assert_eq!(got, w, "write {i}: got {:#x}={:#x}, want {:#x}={:#x}", got.0, got.1, w.0, w.1);
    }
}

#[test]
fn whole_edid_with_extensions_and_segment_pointer() {
    let mut m = I2c::new(edid(4));
    let mut out = [0u8; 512];
    assert_eq!(ddc::read_edid(&mut m, LINE, &mut out).unwrap(), 512);
    assert_eq!(&out[..], &m.edid[..]);
    // Blocks 2 and 3 set segment 1 first (address 0x30 << 1).
    assert!(m.log.contains(&(DATA, 1 << 31 | 0x60 << 8)));
    // A buffer for two blocks reads two.
    let mut m = I2c::new(edid(4));
    let mut small = [0u8; 256];
    assert_eq!(ddc::read_edid(&mut m, LINE, &mut small).unwrap(), 256);
}

#[test]
fn an_absent_address_naks_and_a_dmcu_owned_engine_is_busy() {
    let mut m = I2c::new(vec![]);
    m.nack = false;
    // A sink that does not answer: the model NAKs address 0x51.
    let r = ddc::transfer(&mut m, LINE, &mut [ddc::Msg::Write(0x51, &[0])]);
    assert_eq!(r, Err(Error::Nak));
    let mut m = I2c::new(vec![]);
    m.regs.insert(ARB, 2 << 2);
    let r = ddc::transfer(&mut m, LINE, &mut [ddc::Msg::Write(0x50, &[0])]);
    assert_eq!(r, Err(Error::Busy));
    assert!(m.log.is_empty());
}

#[test]
fn scdc_write_for_a_600mhz_mode() {
    let mut m = I2c::new(vec![]);
    m.scdc[0x01] = 1; // sink version 1
    m.scdc[0x31] = 0x3; // a stale FRL rate
    m.scdc[0x10] = 0x20; // FLT_update set
    ddc::write_scdc(&mut m, LINE, 594_000, false).unwrap();
    assert_eq!((m.scdc[0x31], m.scdc[0x10], m.scdc[0x02], m.scdc[0x20]), (0, 0x20, 1, 3));
    let mut m = I2c::new(vec![]);
    ddc::write_scdc(&mut m, LINE, 297_000, true).unwrap();
    assert_eq!((m.scdc[0x02], m.scdc[0x20]), (0, 1));
    m.scdc[0x21] = 1;
    assert_eq!(ddc::read_scdc(&mut m, LINE).unwrap(), (1, 1));
}
