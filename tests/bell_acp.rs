// SPDX-License-Identifier: GPL-3.0-only
//! Bell's ACP back end (servers/sexbell/src/acp.rs) against a simulated ASUS TUF A14:
//! the ACP 7.0 register block (power tiles, soft reset, pin config), SoundWire
//! manager 1 with its immediate command port, one RT721 on the bus (id, numbering,
//! SDCA paging, write-1-to-clear status and interrupt flags, the SDCA cascade that
//! raises Alert in a ping), and the SoundWire DMA (page table in ACP SRAM, a byte
//! counter per stream, ring memory copied out to "the speaker" or in from "the
//! microphones").
//!
//! Built by scripts/acp_host_gate.sh against rlibs of crates/sex-acp and
//! crates/sex-rt721.
#[path = "../servers/sexbell/src/acp.rs"]
mod acp;
#[allow(dead_code)]
#[path = "../servers/sexbell/src/hdmi.rs"]
mod hdmi;
#[path = "../servers/sexbell/src/pair.rs"]
mod pair;

use sex_acp::stream::{self, MANAGER_PORTS};
use sex_acp::{dma, regs, sdw, Mmio};
use sex_rt721 as rt;
use sex_rt721::regs::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

const POOL_BUS: u64 = 0x1_2340_0000;
const RT721_ID: [u8; 6] = [0x30, 0x02, 0x5d, 0x07, 0x21, 0x01];
/// A pin configuration ACP 7.0 documents as SoundWire only. Which value the A14's
/// firmware sets is not known until it boots; any SoundWire one takes this path.
const PINS_SOUNDWIRE: u32 = 16;

/// One step on the wires, in order: an ACP register write, or a codec command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    Acp(u32, u32),
    Read(u8, u32),
    Write(u8, u32, u8),
}

struct Codec {
    id: [u8; 6],
    number: u8,
    page1: u8,
    page2: u8,
    regs: HashMap<u32, u8>,
}

impl Codec {
    fn new(id: [u8; 6], product: u16) -> Codec {
        let mut c = Codec { id, number: 0, page1: 0, page2: 0, regs: HashMap::new() };
        for f in [FUNC_JACK, FUNC_MIC_ARRAY, FUNC_AMP] {
            c.regs.insert(ctl(f, ENT0, CTL_FUNC_STATUS, 0), FUNCTION_NEEDS_INITIALIZATION);
        }
        c.set16(index(VENDOR_REG, JD_PRODUCT_NUM), product);
        // Calibration results settle at once (as in crates/sex-rt721/tests/model.rs).
        c.set16(0x0581003a, 0x0011);
        c.set16(0x0581003b, 0x1234);
        c
    }
    fn set16(&mut self, a: u32, v: u16) { self.regs.insert(a, v as u8); self.regs.insert(mbq(a), (v >> 8) as u8); }
    fn get(&self, a: u32) -> u8 { *self.regs.get(&a).unwrap_or(&0) }
    fn get16(&self, a: u32) -> u16 { self.get(a) as u16 | (self.get(mbq(a)) as u16) << 8 }
    /// An unmasked SDCA interrupt is pending: DP0's cascade bit, and Alert in a ping.
    fn alerting(&self) -> bool {
        self.get(sdw::SCP_SDCA_INT1) & self.get(sdw::SCP_SDCA_INTMASK1) != 0
            || self.get(sdw::SCP_SDCA_INT2) & self.get(sdw::SCP_SDCA_INTMASK2) != 0
    }
    fn w1c(a: u32) -> bool {
        a == sdw::SCP_INT1 || a == sdw::SCP_SDCA_INT1 || a == sdw::SCP_SDCA_INT2
            || [FUNC_JACK, FUNC_MIC_ARRAY, FUNC_AMP].iter().any(|&f| a == ctl(f, ENT0, CTL_FUNC_STATUS, 0))
    }
}

struct Hw {
    regs: HashMap<u32, u32>,
    log: Vec<Ev>,
    codec: Option<Codec>,
    resp: u64,
    pending: bool,
    mem: Vec<u8>,
    counters: [u64; 6],
    /// Bytes the DMA took from each send ring (streams 0..=2).
    played: [Vec<u8>; 3],
    /// Bytes the microphones have produced so far.
    recorded: u64,
    slept_us: u64,
}

fn mgr() -> u32 { sdw::manager_base(acp::LINK) }
fn mic_byte(n: u64) -> u8 { (n * 7 + 3) as u8 }

impl Hw {
    fn new(codec: Option<Codec>) -> Hw {
        let mut regs = HashMap::new();
        regs.insert(regs::PGFSM_STATUS, 0x1f);
        regs.insert(regs::PIN_CONFIG, PINS_SOUNDWIRE);
        Hw { regs, log: vec![], codec, resp: 0, pending: false, mem: vec![0xee; acp::POOL_BYTES],
            counters: [0; 6], played: Default::default(), recorded: 0, slept_us: 0 }
    }
    fn get(&self, o: u32) -> u32 { *self.regs.get(&o).unwrap_or(&0) }
    fn running(&self, id: usize) -> bool { self.get(mgr() + MANAGER_PORTS[id].en) == 1 }

    fn command(&mut self, upper: u32, lower: u32) -> u64 {
        let cmd = upper >> 12 & 7;
        let dev = (upper >> 8 & 0xf) as u8;
        let addr = (upper & 0xff) << 8 | lower >> 24;
        let data = (lower >> 7 & 0xff) as u8;
        let on = self.get(mgr() + sdw::EN) == 1;
        let Some(c) = self.codec.as_mut().filter(|_| on) else { return 0 };
        if cmd == 0 {
            let st = if c.alerting() && c.number != 0 { 2u64 } else { 1 };
            let bits = st << (c.number as u64 * 2);
            return (bits & 0xff) << 7 | (bits >> 8 & 0xffff) << 24;
        }
        if dev == 15 && cmd == 3 {
            if c.number == 0 { return 0; }
            c.regs.insert(addr, data);
            self.log.push(Ev::Write(15, addr, data));
            // ClockStopNow: the manager reports the clock stopped.
            if addr == sdw::SCP_CTRL && data & sdw::SCP_CTRL_CLK_STP_NOW != 0 {
                self.regs.insert(mgr() + sdw::CLK_RESUME_CTRL, sdw::CLK_STOP_DONE);
            }
            return 1;
        }
        if dev == 15 && cmd == 2 {
            // Broadcast read of SCP_STAT: the RT721 finished preparing at once.
            if c.number == 0 { return 0; }
            self.log.push(Ev::Read(15, addr));
            return 1;
        }
        if dev != c.number { return 0; }
        let full = if addr & 0x8000 != 0 { (c.page1 as u32) << 23 | (c.page2 as u32) << 15 | (addr & 0x7fff) } else { addr };
        if cmd == 3 {
            self.log.push(Ev::Write(dev, full, data));
            match full {
                sdw::SCP_DEVNUMBER => c.number = data,
                sdw::SCP_ADDRPAGE1 => c.page1 = data,
                sdw::SCP_ADDRPAGE2 => c.page2 = data,
                a if Codec::w1c(a) => { let v = c.get(a); c.regs.insert(a, v & !data); }
                a => { c.regs.insert(a, data); }
            }
            return 1;
        }
        if cmd == 2 {
            self.log.push(Ev::Read(dev, full));
            let v = match full {
                a if (sdw::SCP_DEVID_0..sdw::SCP_DEVID_0 + 6).contains(&a) => c.id[(a - sdw::SCP_DEVID_0) as usize],
                sdw::DP0_INT => c.get(sdw::DP0_INT) | if c.alerting() { sdw::DP0_SDCA_CASCADE } else { 0 },
                a => c.get(a),
            };
            return 1 | (v as u64) << 7;
        }
        0
    }

    /// Where byte `pos` of stream `id`'s ring is in the pool, through its page table.
    fn translate(&self, id: usize, pos: u64) -> usize {
        let table = regs::SCRATCH_REG_0 + 0x400 + acp::LINK * 0x600 + id as u32 * 0x100;
        let e = table + (pos / dma::PAGE) as u32 * 8;
        let (lo, hi) = (self.get(e), self.get(e + 4));
        assert!(hi & regs::PTE_VALID != 0, "stream {id} reads a page with no valid entry");
        let page = ((hi & !regs::PTE_VALID) as u64) << 32 | lo as u64;
        (page + pos % dma::PAGE - POOL_BUS) as usize
    }

    /// The DMA runs for `bytes` on every enabled stream of manager 1.
    fn tick(&mut self, bytes: usize) {
        for id in 0..6 {
            if !self.running(id) { continue; }
            let size = self.get(dma::block(acp::LINK, id as u32).ring_size) as u64;
            for _ in 0..bytes {
                let at = self.translate(id, self.counters[id] % size);
                if id < 3 { let b = self.mem[at]; self.played[id].push(b); }
                else { self.mem[at] = mic_byte(self.recorded); self.recorded += 1; }
                self.counters[id] += 1;
            }
        }
    }

    fn acp_writes(&self, o: u32) -> Vec<u32> {
        self.log.iter().filter_map(|e| match *e { Ev::Acp(a, v) if a == o => Some(v), _ => None }).collect()
    }
}

#[derive(Clone)]
struct Regs(Rc<RefCell<Hw>>);

impl Mmio for Regs {
    fn read(&mut self, o: u32) -> u32 {
        let h = self.0.borrow_mut();
        let rel = o.wrapping_sub(mgr());
        for id in 0..6u32 {
            let b = dma::block(acp::LINK, id);
            if o == b.pos_low { return h.counters[id as usize] as u32; }
            if o == b.pos_high { return (h.counters[id as usize] >> 32) as u32; }
        }
        match o {
            regs::PGFSM_STATUS => if h.get(regs::PGFSM_CONTROL) != 0 { 0 } else { h.get(o) },
            regs::SOFT_RESET if h.get(o) == 1 => regs::SOFT_RESET_DONE | 1,
            _ => match rel {
                sdw::EN_STATUS => h.get(mgr() + sdw::EN),
                r if MANAGER_PORTS.iter().any(|p| p.en + 4 == r) => h.get(o - 4),
                sdw::BUS_RESET_CTRL if h.get(o) == sdw::BUS_RESET_REQ => sdw::BUS_RESET_DONE,
                sdw::IMM_CMD_STS => if h.pending { sdw::IMM_RES_VALID } else { 0 },
                sdw::IMM_RESP_UPPER_WORD => (h.resp >> 32) as u32,
                sdw::IMM_RESP_LOWER_QWORD => h.resp as u32,
                _ => h.get(o),
            },
        }
    }
    fn write(&mut self, o: u32, v: u32) {
        let mut h = self.0.borrow_mut();
        if o == regs::EXTERNAL_INTR_STAT || o == regs::EXTERNAL_INTR_STAT1 {
            h.log.push(Ev::Acp(o, v));
            let old = h.get(o);
            h.regs.insert(o, old & !v);
            return;
        }
        let rel = o.wrapping_sub(mgr());
        match rel {
            sdw::IMM_CMD_STS if v & sdw::IMM_RES_VALID != 0 => h.pending = false,
            // A bus reset: the codec loses its number, paging and SCP masks and
            // attaches as device 0 again; its SDCA registers keep their values.
            sdw::BUS_RESET_CTRL if v == sdw::BUS_RESET_REQ => {
                h.log.push(Ev::Acp(o, v));
                h.regs.insert(o, v);
                if let Some(c) = h.codec.as_mut() {
                    c.number = 0;
                    (c.page1, c.page2) = (0, 0);
                    for a in [sdw::SCP_INTMASK1, sdw::SCP_SDCA_INTMASK1, sdw::SCP_SDCA_INTMASK2] { c.regs.remove(&a); }
                }
            }
            // A clock restart request is granted at once.
            sdw::CLK_RESUME_CTRL if v & sdw::CLK_RESUME_REQ != 0 => { h.log.push(Ev::Acp(o, v)); h.regs.insert(o, sdw::CLK_RESUME_DONE); }
            sdw::IMM_CMD_LOWER_QWORD => {
                let upper = h.get(mgr() + sdw::IMM_CMD_UPPER_WORD);
                h.resp = h.command(upper, v);
                h.pending = true;
            }
            _ => { h.log.push(Ev::Acp(o, v)); h.regs.insert(o, v); }
        }
    }
    fn delay_us(&mut self, us: u32) { self.0.borrow_mut().slept_us += us as u64; }
}

struct Pool { hw: Rc<RefCell<Hw>>, len: usize, bus: u64 }

impl acp::Dma for Pool {
    fn bus(&self) -> u64 { self.bus }
    fn len(&self) -> usize { self.len }
    fn write(&mut self, at: usize, data: &[u8]) { self.hw.borrow_mut().mem[at..at + data.len()].copy_from_slice(data); }
    fn read(&mut self, at: usize, out: &mut [u8]) { out.copy_from_slice(&self.hw.borrow().mem[at..at + out.len()]); }
    fn zero(&mut self, at: usize, len: usize) { self.hw.borrow_mut().mem[at..at + len].fill(0); }
}

type Card = acp::Card<Regs, Pool>;

fn machine(codec: Option<Codec>) -> Rc<RefCell<Hw>> { Rc::new(RefCell::new(Hw::new(codec))) }

fn open_with(hw: &Rc<RefCell<Hw>>) -> Result<Card, acp::Fail> {
    acp::Card::open(Regs(hw.clone()), Pool { hw: hw.clone(), len: acp::POOL_BYTES, bus: POOL_BUS }, 0x70)
}

/// The A14 with an RT721 of the given product number (0x10: the -U part).
fn a14(product: u16) -> (Rc<RefCell<Hw>>, Card) {
    let hw = machine(Some(Codec::new(RT721_ID, product)));
    let card = open_with(&hw).unwrap();
    hw.borrow_mut().log.clear();
    (hw, card)
}

fn period(seed: u8) -> Vec<u8> { (0..acp::PERIOD_BYTES).map(|i| (i as u8).wrapping_mul(3).wrapping_add(seed)).collect() }

/// Plugs (`mode` = the codec's detected mode) or unplugs (`0`) the jack: the codec
/// raises its jack interrupt.
fn jack(hw: &Rc<RefCell<Hw>>, mode: u8) {
    let mut h = hw.borrow_mut();
    let c = h.codec.as_mut().unwrap();
    c.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), mode);
    c.regs.insert(sdw::SCP_SDCA_INT1, 1);
}

#[test]
fn bring_up_runs_in_linux_order() {
    let hw = machine(Some(Codec::new(RT721_ID, 0x10)));
    let card = open_with(&hw).unwrap();
    let h = hw.borrow();
    let at = |e: Ev| h.log.iter().position(|x| *x == e).unwrap_or_else(|| panic!("{e:x?} never happened"));
    let first = |f: &dyn Fn(&Ev) -> bool| h.log.iter().position(|x| f(x)).unwrap();
    let m = mgr();
    let amp = MANAGER_PORTS[acp::PIN_AMP_OUT];
    let steps = [
        // acp70_init: tiles on, host control, reset raised and dropped, interrupts, PME.
        at(Ev::Acp(regs::PGFSM_CONTROL, 0x1f)),
        at(Ev::Acp(regs::CONTROL, 1)),
        at(Ev::Acp(regs::SOFT_RESET, 1)),
        at(Ev::Acp(regs::SOFT_RESET, 0)),
        at(Ev::Acp(regs::PME_EN, 1)),
        // amd_sdw_manager_start: clock, enable + bus reset, interrupts, enable, frame shape.
        at(Ev::Acp(m + sdw::CLK_FREQUENCY_CTRL, 1)),
        at(Ev::Acp(m + sdw::BUS_RESET_CTRL, sdw::BUS_RESET_REQ)),
        at(Ev::Acp(m + sdw::FRAMESIZE, 0x0c)),
        // Numbering: the id read at device 0, then number 1.
        at(Ev::Read(0, sdw::SCP_DEVID_0)),
        at(Ev::Write(0, sdw::SCP_DEVNUMBER, 1)),
        // sdw_initialize_slave: clock scale, then the SCP interrupt mask.
        at(Ev::Write(1, sdw::SCP_BUS_CLOCK_BASE, 2)),
        at(Ev::Write(1, sdw::SCP_INTMASK1, rt::SCP_INT1_MASK)),
        // rt721: jack interrupts armed, software reset, function setup, UCM mixer.
        at(Ev::Write(1, sdw::SCP_SDCA_INTMASK1, 1)),
        at(Ev::Write(1, mbq(index(VENDOR_REG, VD_HIDDEN_CTRL)), 0x40)),
        at(Ev::Write(1, ctl(FUNC_AMP, ENT0, CTL_FUNC_STATUS, 0), FUNCTION_NEEDS_INITIALIZATION)),
        first(&|e| matches!(*e, Ev::Write(1, a, _) if a == index(HDA_SDCA_FLOAT, HDA_LEGACY_MUX_CTL0))),
        // Speakers: hw_params (codec rate, then the ring), prepare (stream, then
        // DAPM), trigger (channels, then DMA).
        at(Ev::Write(1, ctl(FUNC_AMP, ENT_CS31, CTL_SAMPLE_FREQ_INDEX, 0), 0x09)),
        at(Ev::Acp(dma::block(1, 1).ring_size, acp::RING_BYTES as u32)),
        at(Ev::Acp(dma::block(1, 1).watermark, acp::PERIOD_BYTES as u32)),
        first(&|e| matches!(*e, Ev::Write(1, a, _) if a == stream::dpn(3, stream::DPN_HCTRL + stream::BANK1))),
        at(Ev::Write(1, ctl(FUNC_AMP, ENT_PDE41, CTL_REQ_POWER_STATE, 0), 0)),
        at(Ev::Write(1, stream::dpn(3, stream::DPN_CHANNELEN), 3)),
        at(Ev::Acp(m + amp.en, 1)),
    ];
    for w in steps.windows(2) { assert!(w[0] < w[1], "out of order: {steps:?}"); }
    assert_eq!(h.acp_writes(m + sdw::EN), vec![1, 0, 1]);
    assert_eq!((card.device, card.id.part, card.id.manufacturer), (1, acp::RT721_PART, acp::RT721_MFG));
    assert_eq!(card.generation(), sex_acp::Generation::Acp70);
    assert_eq!((card.playing(), card.on(), card.auto, card.mic_on()), (Some(rt::Path::Speakers), 1, true, false));
}

#[test]
fn the_codec_gets_its_init_and_the_ucm_boot_mixer() {
    let (hw, card) = a14(0x10);
    assert_eq!(card.codec.wf_id, Some(rt::WF_U));
    let h = hw.borrow();
    let c = h.codec.as_ref().unwrap();
    // NEEDS_INITIALIZATION written back on every function, so it reads clear.
    for f in [FUNC_JACK, FUNC_MIC_ARRAY, FUNC_AMP] { assert_eq!(c.get(ctl(f, ENT0, CTL_FUNC_STATUS, 0)), 0); }
    // The bus core's setup: bank clock scale 12 MHz of 24 (base 2, index 2), parity and clash.
    assert_eq!((c.get(sdw::SCP_BUS_CLOCK_BASE), c.get(sdw::SCP_BUSCLOCK_SCALE_B0), c.get(sdw::SCP_BUSCLOCK_SCALE_B1)), (2, 2, 2));
    assert_eq!(c.get(sdw::SCP_INTMASK1), rt::SCP_INT1_MASK);
    // Jack interrupts unmasked, UCM's mic routing and gains, speakers unmuted.
    assert_eq!((c.get(sdw::SCP_SDCA_INTMASK1), c.get(sdw::SCP_SDCA_INTMASK2)), (1, 1));
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_MUX_CTL0)), 0x00e4);
    for ch in 1..=4 { assert_eq!(c.get16(ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_VOLUME, ch)), 0x1e00); }
    for ch in [CH_L, CH_R] { assert_eq!(c.get(ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_MUTE, ch)), 0); }
    // The mics stay muted while no capture runs.
    assert_eq!(c.get(ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, 1)), 1);
    // The speaker stream: codec port 3 prepared and carrying both channels in the live bank.
    assert_eq!(c.get(stream::dpn(3, stream::DPN_CHANNELEN)), 3);
}

#[test]
fn played_periods_leave_through_the_speaker_dma() {
    let (hw, mut card) = a14(0x10);
    let amp = acp::PIN_AMP_OUT;
    // The DMA owns period 0 from the start; three periods follow it.
    assert!(card.room());
    let p: Vec<Vec<u8>> = (1..=3).map(period).collect();
    let tokens: Vec<u16> = p.iter().map(|x| card.submit(x).unwrap()).collect();
    assert_eq!(tokens, vec![1, 2, 3]);
    assert!(!card.done(tokens[0]));
    assert!(card.submit(&p[0][..100]).is_none(), "only whole periods");
    hw.borrow_mut().tick(4 * acp::PERIOD_BYTES);
    {
        let h = hw.borrow();
        let out = &h.played[amp];
        assert_eq!(out.len(), 4 * acp::PERIOD_BYTES);
        assert!(out[..acp::PERIOD_BYTES].iter().all(|&b| b == 0), "silence first");
        for (i, x) in p.iter().enumerate() { assert_eq!(&out[(i + 1) * acp::PERIOD_BYTES..][..acp::PERIOD_BYTES], &x[..]); }
        assert!(h.played[acp::PIN_JACK_OUT].is_empty());
    }
    for t in tokens { assert!(card.done(t)); }
    // Played periods are zeroed: a ring that runs dry plays silence, not old sound.
    hw.borrow_mut().tick(acp::RING_BYTES);
    assert!(hw.borrow().played[amp][4 * acp::PERIOD_BYTES..].iter().all(|&b| b == 0));
    // A full queue says so: at most PERIODS - 2 waiting.
    let mut n = 0;
    while card.room() { card.submit(&period(9)).unwrap(); n += 1; }
    assert_eq!(n, acp::PERIODS - 2);
    assert!(card.submit(&period(9)).is_none());
}

#[test]
fn the_dmic_records_through_its_own_ring() {
    let (hw, mut card) = a14(0x10);
    let mut buf = vec![0u8; acp::PERIOD_BYTES];
    assert!(!card.mic_take(&mut buf));
    card.mic_start().unwrap();
    assert!(card.mic_on());
    {
        let h = hw.borrow();
        let c = h.codec.as_ref().unwrap();
        // DMIC on manager port 5 (receive audio 2) from the codec's port 6; PDE 2A on, mics unmuted.
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_DMIC].en), 1);
        assert_eq!(h.get(dma::block(1, 5).ring_size), acp::RING_BYTES as u32);
        assert_eq!(c.get(stream::dpn(6, stream::DPN_CHANNELEN)), 3);
        assert_eq!(c.get(ctl(FUNC_MIC_ARRAY, ENT_PDE2A, CTL_REQ_POWER_STATE, 0)), 0);
        for ch in 1..=4 { assert_eq!(c.get(ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, ch)), 0); }
        // Speakers keep playing alongside.
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_AMP_OUT].en), 1);
    }
    // Half a period recorded: nothing to take yet.
    hw.borrow_mut().tick(acp::PERIOD_BYTES / 2);
    assert!(!card.mic_take(&mut buf));
    hw.borrow_mut().tick(acp::PERIOD_BYTES * 3 / 2);
    for k in 0..2u64 {
        assert!(card.mic_take(&mut buf));
        let want: Vec<u8> = (0..acp::PERIOD_BYTES as u64).map(|i| mic_byte(k * acp::PERIOD_BYTES as u64 + i)).collect();
        assert_eq!(buf, want, "period {k}");
    }
    assert!(!card.mic_take(&mut buf));
    card.mic_stop().unwrap();
    let h = hw.borrow();
    let c = h.codec.as_ref().unwrap();
    assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_DMIC].en), 0);
    assert_eq!(c.get(ctl(FUNC_MIC_ARRAY, ENT_PDE2A, CTL_REQ_POWER_STATE, 0)), 3);
    assert_eq!(c.get(stream::dpn(6, stream::DPN_CHANNELEN)), 0);
    assert_eq!(h.get(regs::EXTERNAL_INTR_CNTL1) & dma::irq(1, 5).1, 0);
}

#[test]
fn headphones_in_moves_playback_off_the_speakers_and_back() {
    let (hw, mut card) = a14(0x10);
    assert_eq!(card.poll(0).unwrap(), None);
    jack(&hw, 0x03);
    // The alert is handled at once; the jack check waits for the codec's delay.
    assert_eq!(card.poll(1000).unwrap(), None);
    assert!(!hw.borrow().codec.as_ref().unwrap().alerting(), "the alert was cleared");
    assert_eq!(card.playing(), Some(rt::Path::Speakers));
    assert_eq!(card.poll(1100).unwrap(), None);
    let ev = card.poll(1280).unwrap();
    assert_eq!(ev, Some(acp::Event::Jack { state: rt::JACK_HEADPHONE, playing: rt::Path::Headphones }));
    assert_eq!((card.on(), card.jack), (2, rt::JACK_HEADPHONE));
    {
        let h = hw.borrow();
        let c = h.codec.as_ref().unwrap();
        // The codec was told what it found.
        assert_eq!(c.get(ctl(FUNC_JACK, ENT_GE49, CTL_SELECTED_MODE, 0)), 0x03);
        // Speakers: DMA and channels off, PDE 41 to PS3. Headphones: manager port 0
        // into the codec's port 1, PDE 40 on and FU 05 unmuted.
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_AMP_OUT].en), 0);
        assert_eq!(c.get(stream::dpn(3, stream::DPN_CHANNELEN)), 0);
        assert_eq!(c.get(ctl(FUNC_AMP, ENT_PDE41, CTL_REQ_POWER_STATE, 0)), 3);
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_JACK_OUT].en), 1);
        assert_eq!(c.get(stream::dpn(1, stream::DPN_CHANNELEN)), 3);
        assert_eq!(c.get(ctl(FUNC_JACK, ENT_PDE40, CTL_REQ_POWER_STATE, 0)), 0);
        for ch in [CH_L, CH_R] { assert_eq!(c.get(ctl(FUNC_JACK, ENT_USER_FU05, CTL_FU_MUTE, ch)), 0); }
    }
    // Sound now leaves through the jack's DMA.
    card.submit(&period(5)).unwrap();
    hw.borrow_mut().tick(2 * acp::PERIOD_BYTES);
    assert_eq!(&hw.borrow().played[acp::PIN_JACK_OUT][acp::PERIOD_BYTES..], &period(5)[..]);
    // Unplugged: back to the speakers.
    jack(&hw, 0);
    card.poll(2000).unwrap();
    let ev = card.poll(2300).unwrap();
    assert_eq!(ev, Some(acp::Event::Jack { state: 0, playing: rt::Path::Speakers }));
    assert_eq!(card.on(), 1);
    assert_eq!(hw.borrow().get(mgr() + MANAGER_PORTS[acp::PIN_JACK_OUT].en), 0);
}

#[test]
fn a_picked_output_stays_until_the_jack_is_followed_again() {
    let (hw, mut card) = a14(0x10);
    assert!(card.select(2));
    assert_eq!((card.on(), card.auto), (2, false));
    assert!(!card.select(3), "exactly one output");
    // A headphone plug is noted but does not move playback the person picked.
    assert!(card.select(1));
    jack(&hw, 0x03);
    card.poll(0).unwrap();
    assert_eq!(card.poll(300).unwrap(), Some(acp::Event::Jack { state: rt::JACK_HEADPHONE, playing: rt::Path::Speakers }));
    card.follow().unwrap();
    assert_eq!((card.on(), card.auto), (2, true));
}

#[test]
fn an_s_part_senses_the_load_before_switching() {
    let (hw, mut card) = a14(0x00);
    assert_eq!(card.codec.wf_id, Some(rt::WF_S));
    {
        let mut h = hw.borrow_mut();
        let c = h.codec.as_mut().unwrap();
        c.set16(index(JD_CTRL, JD_1PIN_GAT_STA1), 1); // plugged
        c.set16(IMP_SEN_CTRL13, 0x2000); // a headphone load
    }
    jack(&hw, 0);
    card.poll(0).unwrap();
    // First pass: impedance sensing only.
    assert_eq!(card.poll(280).unwrap(), None);
    assert_eq!(card.playing(), Some(rt::Path::Speakers));
    // The codec interrupts again once it knows.
    jack(&hw, 0x03);
    card.poll(400).unwrap();
    assert_eq!(card.poll(680).unwrap(), Some(acp::Event::Jack { state: rt::JACK_HEADPHONE, playing: rt::Path::Headphones }));
}

#[test]
fn missing_pieces_fail_by_name() {
    // Pool too small.
    let hw = machine(Some(Codec::new(RT721_ID, 0x10)));
    let r = acp::Card::open(Regs(hw.clone()), Pool { hw: hw.clone(), len: acp::POOL_BYTES - 4096, bus: POOL_BUS }, 0x70);
    assert_eq!(r.err().map(|e| e.name()), Some("pool"));
    // Firmware wired PDM microphones only.
    let hw = machine(Some(Codec::new(RT721_ID, 0x10)));
    hw.borrow_mut().regs.insert(regs::PIN_CONFIG, 4);
    assert_eq!(open_with(&hw).err(), Some(acp::Fail::NoSoundWire(4)));
    // Nothing on the link: a bounded wait, then a clear failure.
    let hw = machine(None);
    assert_eq!(open_with(&hw).err(), Some(acp::Fail::NoCodec(None)));
    assert_eq!(hw.borrow().slept_us, (acp::ATTACH_TRIES * acp::ATTACH_WAIT_US) as u64);
    // Another part: its id is reported and nothing is written to it.
    let hw = machine(Some(Codec::new([0x30, 0x01, 0xfa, 0x35, 0x56, 0x00], 0)));
    let e = open_with(&hw).err().unwrap();
    assert_eq!(e.name(), "not_rt721");
    assert!(!hw.borrow().log.iter().any(|e| matches!(e, Ev::Write(1, a, _) if *a != sdw::SCP_DEVNUMBER)));
    // A powered-off block.
    let hw = machine(Some(Codec::new(RT721_ID, 0x10)));
    hw.borrow_mut().regs.insert(regs::PGFSM_STATUS, u32::MAX);
    assert_eq!(open_with(&hw).err().map(|e| e.name()), Some("acp_absent"));
}

#[test]
fn a_headset_mic_takes_over_capture_and_gives_it_back() {
    let (hw, mut card) = a14(0x10);
    let fu0f = |ch| ctl(FUNC_JACK, ENT_USER_FU0F, CTL_FU_MUTE, ch);
    let fu1e = |ch| ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, ch);
    // Built-in mics record first.
    card.mic_start().unwrap();
    assert_eq!(card.mic_source(), Some(rt::Capture::Mic));
    // Headphones without a microphone change nothing.
    jack(&hw, 0x03);
    card.poll(0).unwrap();
    card.poll(280).unwrap();
    assert!(!card.headset_mic());
    assert_eq!(card.mic_source(), Some(rt::Capture::Mic));
    // A headset (detected mode 5): capture moves to its mic, UCM's priority 200.
    jack(&hw, 0x05);
    card.poll(1000).unwrap();
    assert_eq!(card.poll(1280).unwrap(), Some(acp::Event::Jack { state: rt::JACK_HEADSET, playing: rt::Path::Headphones }));
    assert!(card.headset_mic());
    assert_eq!(card.mic_source(), Some(rt::Capture::Headset));
    {
        let h = hw.borrow();
        let c = h.codec.as_ref().unwrap();
        assert_eq!(c.get(ctl(FUNC_JACK, ENT_GE49, CTL_SELECTED_MODE, 0)), 0x05);
        // DMIC stream gone: manager port 5 off, codec port 6 off, PDE 2A in PS3, and
        // UCM's Mic DisableSequence left FU 1E switched off.
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_DMIC].en), 0);
        assert_eq!(c.get(stream::dpn(6, stream::DPN_CHANNELEN)), 0);
        assert_eq!(c.get(ctl(FUNC_MIC_ARRAY, ENT_PDE2A, CTL_REQ_POWER_STATE, 0)), 3);
        for ch in 1..=4 { assert_eq!(c.get(fu1e(ch)), 1); }
        // Headset mic: manager port 3 (ACP70_SW_AUDIO0_RX) from codec port 2, AIF1's
        // rate, PDE 12 on, FU 0F unmuted; its ring is the capture ring.
        assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_JACK_IN].en), 1);
        assert_eq!(c.get(stream::dpn(2, stream::DPN_CHANNELEN)), 3);
        assert_eq!(c.get(ctl(FUNC_JACK, ENT_CS11, CTL_SAMPLE_FREQ_INDEX, 0)), 0x09);
        assert_eq!(c.get(ctl(FUNC_JACK, ENT_PDE12, CTL_REQ_POWER_STATE, 0)), 0);
        for ch in [CH_L, CH_R] { assert_eq!(c.get(fu0f(ch)), 0); }
        assert_eq!(h.get(dma::block(1, acp::PIN_JACK_IN as u32).ring_size), acp::RING_BYTES as u32);
    }
    // What the headset mic records comes out of mic_take.
    let mut buf = vec![0u8; acp::PERIOD_BYTES];
    let start = hw.borrow().recorded;
    hw.borrow_mut().tick(acp::PERIOD_BYTES);
    assert!(card.mic_take(&mut buf));
    let want: Vec<u8> = (0..acp::PERIOD_BYTES as u64).map(|i| mic_byte(start + i)).collect();
    assert_eq!(buf, want);
    // The person picks the built-in mics while the headset stays in.
    assert!(card.mic_select(false).unwrap());
    assert_eq!(card.mic_source(), Some(rt::Capture::Mic));
    assert!(card.mic_select(true).unwrap());
    // Unplugged: capture falls back to the built-in mics.
    jack(&hw, 0);
    card.poll(2000).unwrap();
    card.poll(2300).unwrap();
    assert_eq!(card.mic_source(), Some(rt::Capture::Mic));
    let h = hw.borrow();
    let c = h.codec.as_ref().unwrap();
    assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_JACK_IN].en), 0);
    assert_eq!(h.get(mgr() + MANAGER_PORTS[acp::PIN_DMIC].en), 1);
    assert_eq!(c.get(ctl(FUNC_JACK, ENT_PDE12, CTL_REQ_POWER_STATE, 0)), 3);
    for ch in [CH_L, CH_R] { assert_eq!(c.get(fu0f(ch)), 1); }
    for ch in 1..=4 { assert_eq!(c.get(fu1e(ch)), 0); }
}

/// A headset button: the codec's HID message (report id 0x11, two bytes of button
/// nibbles) and its button interrupt (SDCA_8).
fn button(hw: &Rc<RefCell<Hw>>, msg: [u8; 2]) {
    let mut h = hw.borrow_mut();
    let c = h.codec.as_mut().unwrap();
    c.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0), 0);
    c.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_MESSAGE_OFFSET, 0), 0);
    for (i, b) in [0x11, msg[0], msg[1]].into_iter().enumerate() { c.regs.insert(BUF_ADDR_HID1 + i as u32, b); }
    c.regs.insert(sdw::SCP_SDCA_INT2, 1);
}

#[test]
fn headset_buttons_become_media_keys() {
    let (hw, mut card) = a14(0x10);
    jack(&hw, 0x05);
    card.poll(0).unwrap();
    card.poll(280).unwrap();
    assert_eq!(card.take_buttons(), 0);
    // Play/pause (nibble bit 2 → BTN_0): one press, reported with the jack unchanged.
    button(&hw, [0x04, 0x00]);
    card.poll(1000).unwrap();
    assert_eq!(card.poll(1280).unwrap(), None);
    let b = card.take_buttons();
    assert_eq!(b, rt::JACK_BTN_0);
    let usages: Vec<_> = rt::keys(b).map(acp::key_usage).collect();
    assert_eq!(usages, vec![Some(0xE8)]);
    {
        let h = hw.borrow();
        let c = h.codec.as_ref().unwrap();
        // The message buffer went back to the codec, the interrupt was cleared.
        assert_eq!(c.get(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0)), 1);
        assert_eq!(c.get(sdw::SCP_SDCA_INT2), 0);
    }
    // Still held at the codec's 200 ms check: pressed again (Linux repeats every 200 ms).
    card.poll(1480).unwrap();
    assert_eq!(card.take_buttons(), rt::JACK_BTN_0);
    // Let go: the check finds no button and stops.
    {
        let mut h = hw.borrow_mut();
        let c = h.codec.as_mut().unwrap();
        for i in 1..3 { c.regs.insert(BUF_ADDR_HID1 + i, 0); }
    }
    card.poll(1680).unwrap();
    assert_eq!(card.take_buttons(), 0);
    card.poll(5000).unwrap();
    assert_eq!(card.take_buttons(), 0);
    // Volume up (bit 0 → BTN_2) and down (bit 1 → BTN_3); the voice command button
    // (bit 3 → BTN_1) has no key here.
    for (msg, bit, usage) in [([0x00, 0x01], rt::JACK_BTN_2, Some(0x80)), ([0x02, 0x00], rt::JACK_BTN_3, Some(0x81)), ([0x08, 0x00], rt::JACK_BTN_1, None)] {
        button(&hw, msg);
        card.poll(10_000).unwrap();
        card.poll(10_280).unwrap();
        let b = card.take_buttons();
        assert_eq!(b, bit);
        assert_eq!(rt::keys(b).map(acp::key_usage).collect::<Vec<_>>(), vec![usage]);
        { let mut h = hw.borrow_mut(); for i in 1..3 { h.codec.as_mut().unwrap().regs.insert(BUF_ADDR_HID1 + i, 0); } }
        card.poll(10_480).unwrap();
        card.take_buttons();
    }
    // An empty jack has no buttons (Linux drops them while jack_type is 0).
    jack(&hw, 0);
    card.poll(20_000).unwrap();
    card.poll(20_280).unwrap();
    button(&hw, [0x04, 0x00]);
    card.poll(21_000).unwrap();
    card.poll(21_280).unwrap();
    assert_eq!(card.jack, 0);
    assert_eq!(card.take_buttons(), 0);
}

#[test]
fn a_system_sleep_runs_linux_order_and_brings_sound_back() {
    let (hw, mut card) = a14(0x10);
    card.mic_start().unwrap();
    hw.borrow_mut().log.clear();
    card.suspend().unwrap();
    assert!(card.asleep());
    {
        let h = hw.borrow();
        let at = |e: Ev| h.log.iter().position(|x| *x == e).unwrap_or_else(|| panic!("{e:x?} never happened"));
        let m = mgr();
        let steps = [
            // ALSA: the streams stop, DAPM powers the paths down.
            at(Ev::Acp(m + MANAGER_PORTS[acp::PIN_AMP_OUT].en, 0)),
            at(Ev::Write(1, ctl(FUNC_AMP, ENT_PDE41, CTL_REQ_POWER_STATE, 0), 3)),
            at(Ev::Acp(m + MANAGER_PORTS[acp::PIN_DMIC].en, 0)),
            at(Ev::Write(1, ctl(FUNC_MIC_ARRAY, ENT_PDE2A, CTL_REQ_POWER_STATE, 0), 3)),
            // rt721_sdca_dev_system_suspend: SDCA interrupts masked.
            at(Ev::Write(1, sdw::SCP_SDCA_INTMASK1, 0)),
            at(Ev::Write(1, sdw::SCP_SDCA_INTMASK2, 0)),
            // amd_suspend (power-off): wake masked, clock stop prepared and broadcast,
            // manager off, D3.
            at(Ev::Acp(m + sdw::STATE_CHANGE_STATUS_MASK_8TO11, sdw::IRQ_MASK_8TO11 & !sdw::WAKE_INTR_MASK)),
            at(Ev::Write(1, sdw::SCP_SYSTEMCTRL, 0x09)),
            at(Ev::Read(15, sdw::SCP_STAT)),
            at(Ev::Write(15, sdw::SCP_CTRL, sdw::SCP_CTRL_CLK_STP_NOW)),
            at(Ev::Acp(m + sdw::EN, 0)),
            at(Ev::Acp(sdw::DEVICE_STATE, 3 << 2)),
            // snd_acp70_suspend: no manager enabled, so acp70_deinit (reset, DSP gate on).
            at(Ev::Acp(regs::SOFT_RESET, 1)),
            at(Ev::Acp(regs::ZSC_DSP_CTRL, 1)),
        ];
        for w in steps.windows(2) { assert!(w[0] < w[1], "out of order: {steps:?}"); }
    }
    // Asleep: nothing plays, the jack is not looked at, a pick waits.
    assert!(!card.room());
    let commands = hw.borrow().log.len();
    assert_eq!(card.poll(100_000).unwrap(), None);
    assert_eq!(hw.borrow().log.len(), commands, "no bus traffic while asleep");
    assert!(card.select(2));
    // While asleep the codec's mixer may change: the change waits in the cache.
    card.codec.set_mics_boost([3; 4]).unwrap();
    let fu15 = ctl(FUNC_MIC_ARRAY, ENT_FU15, CTL_FU_CH_GAIN, 1);
    assert_eq!(hw.borrow().codec.as_ref().unwrap().get16(fu15), 0);
    hw.borrow_mut().log.clear();
    card.resume().unwrap();
    assert!(!card.asleep());
    let h = hw.borrow();
    let at = |e: Ev| h.log.iter().position(|x| *x == e).unwrap_or_else(|| panic!("{e:x?} never happened"));
    let m = mgr();
    let steps = [
        // snd_acp70_resume: acp70_init again.
        at(Ev::Acp(regs::CONTROL, 1)),
        at(Ev::Acp(regs::PME_EN, 1)),
        // amd_resume_runtime (power-off): wake off, clock restarted, manager started over, D0.
        at(Ev::Acp(sdw::wake_en_reg(1), 0)),
        at(Ev::Acp(m + sdw::CLK_RESUME_CTRL, sdw::CLK_STOP_DONE | sdw::CLK_RESUME_REQ)),
        at(Ev::Acp(m + sdw::CLK_RESUME_CTRL, 0)),
        at(Ev::Acp(m + sdw::BUS_RESET_CTRL, sdw::BUS_RESET_REQ)),
        at(Ev::Acp(m + sdw::FRAMESIZE, 0x0c)),
        at(Ev::Acp(sdw::DEVICE_STATE, 0)),
        // The codec attaches again, is numbered and set up by the bus core and its driver.
        at(Ev::Write(0, sdw::SCP_DEVNUMBER, 1)),
        at(Ev::Write(1, sdw::SCP_INTMASK1, rt::SCP_INT1_MASK)),
        at(Ev::Write(1, sdw::SCP_SDCA_INTMASK1, 1)),
        // Its mixer synced, the boost changed while asleep included.
        at(Ev::Write(1, mbq(fu15), 0x1e)),
        // Playback starts again, on the output picked while asleep, then the mics.
        at(Ev::Acp(m + MANAGER_PORTS[acp::PIN_JACK_OUT].en, 1)),
        at(Ev::Acp(m + MANAGER_PORTS[acp::PIN_DMIC].en, 1)),
    ];
    for w in steps.windows(2) { assert!(w[0] < w[1], "out of order: {steps:?}"); }
    let c = h.codec.as_ref().unwrap();
    assert_eq!(c.get16(fu15), 0x1e00);
    assert_eq!((c.get(sdw::SCP_SDCA_INTMASK1), c.get(sdw::SCP_SDCA_INTMASK2)), (1, 1));
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_MUX_CTL0)), 0x00e4);
    drop(h);
    assert_eq!((card.on(), card.mic_on(), card.device), (2, true, 1));
    // Sound flows again, and the jack is looked at again.
    card.submit(&period(7)).unwrap();
    hw.borrow_mut().tick(2 * acp::PERIOD_BYTES);
    let played = hw.borrow().played[acp::PIN_JACK_OUT].clone();
    assert_eq!(&played[played.len() - acp::PERIOD_BYTES..], &period(7)[..]);
    jack(&hw, 0x05);
    card.poll(200_000).unwrap();
    assert_eq!(card.poll(200_280).unwrap(), Some(acp::Event::Jack { state: rt::JACK_HEADSET, playing: rt::Path::Headphones }));
}

// ── The ACP beside the Radeon's HDMI/DP audio (servers/sexbell/src/pair.rs) ──

/// The Radeon HD Audio function's AMD display codec: `pins` monitor pins, each with
/// a sense word and the vendor-verb answers the display driver's audio endpoint gives
/// (`hdmi::ati_eld`). What Bell plays to it lands in `played`.
struct Radeon { kinds: Vec<hdmi::Display>, sense: Vec<u32>, spkalloc: Vec<u32>, picked: Option<usize>, played: Vec<Vec<u8>>, picks: Vec<usize>, coding: u32 }
impl Radeon {
    fn new(kinds: &[hdmi::Display]) -> Radeon {
        Radeon { kinds: kinds.to_vec(), sense: vec![0; kinds.len()], spkalloc: vec![0; kinds.len()], picked: None, played: vec![], picks: vec![], coding: 0 }
    }
    /// A monitor plugged into pin `k` (the display driver enabled its endpoint), or unplugged.
    fn plug(&mut self, k: usize, on: bool) {
        self.sense[k] = if on { hdmi::SENSE_PRESENT | hdmi::SENSE_ELD_VALID } else { 0 };
        self.spkalloc[k] = if on { 0x0101 } else { 0 };
    }
}
impl pair::Monitors for Radeon {
    fn outputs(&self) -> usize { self.kinds.len() }
    fn display(&self, k: usize) -> Option<hdmi::Display> { self.kinds.get(k).copied() }
    fn sense(&mut self, k: usize) -> u32 { self.sense[k] }
    fn eld(&mut self, k: usize) -> Option<hdmi::Eld> {
        let spk = self.spkalloc[k];
        let mut buf = [0u8; hdmi::ATI_ELD_BYTES];
        let coding = &mut self.coding;
        let n = hdmi::ati_eld(false, |v, p| Some(match v {
            hdmi::ATI_GET_SPEAKER_ALLOCATION => spk,
            hdmi::ATI_SET_AUDIO_DESCRIPTOR => { *coding = p >> 3; 0 }
            hdmi::ATI_GET_AUDIO_DESCRIPTOR if *coding == 1 => 0x0000_0709,
            _ => 0,
        }), &mut buf)?;
        hdmi::parse_eld(&buf[..n])
    }
    fn pick(&mut self, k: usize) -> bool { self.picked = Some(k); self.picks.push(k); true }
    fn room(&mut self) -> bool { true }
    fn submit(&mut self, period: &[u8]) -> Option<u16> { self.played.push(period.to_vec()); Some(self.played.len() as u16) }
    fn done(&mut self, _: u16) -> bool { true }
}

type Pair = pair::Pair<Card, Radeon>;

fn a14_pair(kinds: &[hdmi::Display]) -> (Rc<RefCell<Hw>>, Pair) {
    let (hw, card) = a14(0x10);
    (hw, pair::Pair::new(card, Radeon::new(kinds)))
}

#[test]
fn both_cards_run_and_the_mixer_lists_their_outputs() {
    use hdmi::Display::*;
    let (hw, mut p) = a14_pair(&[Hdmi, DisplayPort, DisplayPort]);
    // No monitor: the speakers play, Bell chooses.
    assert_eq!((p.side, p.auto, p.sinks, p.on()), (pair::Side::Laptop, true, 0, 1));
    let mut kinds = [0u8; 8];
    let n = p.kinds(&mut kinds);
    // sound_mixer kinds: speaker, headphones, HDMI, DisplayPort, DisplayPort.
    assert_eq!(&kinds[..n], &[1, 2, 3, 4, 4]);
    // Periods go to the ACP's speaker DMA; the Radeon gets none.
    assert!(p.room());
    p.submit(&period(9)).unwrap();
    hw.borrow_mut().tick(2 * acp::PERIOD_BYTES);
    assert_eq!(&hw.borrow().played[acp::PIN_AMP_OUT][acp::PERIOD_BYTES..], &period(9)[..]);
    assert!(p.monitors.played.is_empty());
}

#[test]
fn a_monitor_plugged_in_takes_playback_and_gives_it_back() {
    use hdmi::Display::*;
    let (_hw, mut p) = a14_pair(&[Hdmi, DisplayPort]);
    // Plugged into the DisplayPort pin: seen at the next look (every 500 ms).
    p.monitors.plug(1, true);
    assert_eq!(p.turn(100), (None, false), "not looked at before 500 ms");
    let (plug, moved) = p.turn(500);
    let plug = plug.unwrap();
    assert_eq!((plug.output, plug.present, plug.eld_valid, moved), (1, true, true, true));
    assert_eq!((p.side, p.on(), p.sinks), (pair::Side::Monitor(1), 1 << 3, 0b10));
    assert_eq!(p.monitors.picked, Some(1));
    // The mix now goes to the Radeon.
    let token = p.submit(&period(4)).unwrap();
    assert!(p.done(token));
    assert_eq!(p.monitors.played, vec![period(4)]);
    // Present but ELD not valid yet (the display side has not enabled audio): no sink.
    p.monitors.sense[0] = hdmi::SENSE_PRESENT;
    assert_eq!(p.turn(1000), (None, false));
    // Unplugged: back to the speakers.
    p.monitors.plug(1, false);
    let (plug, moved) = p.turn(1500);
    assert_eq!((plug.unwrap().eld_valid, moved, p.side, p.on()), (false, true, pair::Side::Laptop, 1));
}

#[test]
fn headphones_win_over_a_monitor_while_plugged_in() {
    use hdmi::Display::*;
    let (hw, mut p) = a14_pair(&[Hdmi]);
    p.monitors.plug(0, true);
    assert!(p.turn(500).1);
    assert_eq!(p.side, pair::Side::Monitor(0));
    // Headphones in: the ACP follows its jack, then the pair moves to it.
    jack(&hw, 0x03);
    p.laptop.poll(600).unwrap();
    p.laptop.poll(900).unwrap();
    assert_eq!(p.laptop.on(), 2);
    assert_eq!(p.turn(900), (None, true));
    assert_eq!((p.side, p.on()), (pair::Side::Laptop, 2));
    // Out again: the monitor, still there, plays again.
    jack(&hw, 0);
    p.laptop.poll(1000).unwrap();
    p.laptop.poll(1300).unwrap();
    assert_eq!(p.turn(1300), (None, true));
    assert_eq!(p.side, pair::Side::Monitor(0));
}

#[test]
fn a_picked_output_holds_until_auto() {
    use hdmi::Display::*;
    let (_hw, mut p) = a14_pair(&[Hdmi, Hdmi]);
    // The person picks the second HDMI pin (bit 2 + 1) with nothing plugged in.
    assert_eq!(p.select(1 << 3, false), (true, true));
    assert_eq!((p.side, p.auto, p.on()), (pair::Side::Monitor(1), false, 1 << 3));
    assert_eq!(p.select(0b11, false), (false, false), "exactly one output");
    assert_eq!(p.select(1 << 4, false), (false, false), "no such output");
    // A monitor on the first pin is noted but playback stays where it was picked.
    p.monitors.plug(0, true);
    let (plug, moved) = p.turn(500);
    assert_eq!((plug.unwrap().output, moved, p.side), (0, false, pair::Side::Monitor(1)));
    // Headphones picked: the ACP stops following its jack too.
    assert_eq!(p.select(2, false), (true, true));
    assert_eq!((p.side, p.laptop.on(), p.laptop.auto), (pair::Side::Laptop, 2, false));
    // AUTO: the ACP follows its (empty) jack, and the plugged monitor plays.
    assert_eq!(p.select(0, true), (true, true));
    assert_eq!((p.side, p.auto, p.laptop.auto, p.laptop.on()), (pair::Side::Monitor(0), true, true, 1));
}

#[test]
fn irq_and_disco_props_govern_card_lifecycle() {
    let hw = machine(Some(Codec::new(RT721_ID, 0x10)));
    let mut disco = sdw::DiscoProps::default();
    assert!(disco.apply("amd-sdw-power-mode", 1));
    assert!(disco.apply("amd-sdw-wakeup-enable", 1));
    assert!(disco.apply("mipi-sdw-clock-stop-mode1-supported", 1));
    let mut card = acp::Card::open_with_irq(
        Regs(hw.clone()),
        Pool { hw: hw.clone(), len: acp::POOL_BYTES, bus: POOL_BUS },
        0x70,
        true,
        disco,
    )
    .unwrap();
    assert!(card.interrupts());
    assert_eq!(card.disco(), disco);

    // Mask and re-arm host IRQ gate.
    card.arm(false);
    assert_eq!(hw.borrow().get(regs::EXTERNAL_INTR_ENB), 0);
    card.arm(true);
    assert_eq!(hw.borrow().get(regs::EXTERNAL_INTR_ENB), 1);

    // Raising SoundWire manager 1 interrupt sets `take_alert()` and clears W1C status.
    hw.borrow_mut().regs.insert(regs::EXTERNAL_INTR_STAT1, regs::INTR1_SDW1);
    let pending = card.ack();
    assert_ne!(pending & regs::INTR1_SDW1, 0);
    assert!(card.take_alert());
    assert!(!card.take_alert());
    assert_eq!(hw.borrow().get(regs::EXTERNAL_INTR_STAT1), 0);

    // Suspend/resume honors DisCo ClockStop + wake enable.
    card.suspend().unwrap();
    assert_eq!(hw.borrow().get(sdw::wake_en_reg(acp::LINK)), 1);
    assert_eq!(hw.borrow().get(sdw::DEVICE_STATE) >> (acp::LINK * 2) & 3, sdw::DEVICE_STATE_D3);
    card.resume().unwrap();
    assert_eq!(hw.borrow().get(sdw::DEVICE_STATE) >> (acp::LINK * 2) & 3, sdw::DEVICE_STATE_D0);
    assert_eq!(hw.borrow().get(mgr() + sdw::CLK_RESUME_CTRL), 0);

    // Updating DisCo properties (e.g. received later from sexacpi) updates Card state.
    let mut updated_disco = sdw::DiscoProps::default();
    assert!(updated_disco.apply("amd-sdw-power-mode", 2));
    assert!(updated_disco.apply("amd-sdw-wakeup-enable", 0));
    assert!(updated_disco.apply("mipi-sdw-max-clock-frequency", 12_000_000));
    card.set_disco(updated_disco);
    assert_eq!(card.disco(), updated_disco);

    // Falling back to poll mode masks host interrupts cleanly.
    card.poll_instead();
    assert!(!card.interrupts());
    assert_eq!(hw.borrow().get(regs::EXTERNAL_INTR_ENB), 0);
}
