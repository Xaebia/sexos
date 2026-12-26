// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The Synopsys DesignWare APB I2C controller as an I2C master.
//!
//! Intel puts this block behind every Serial IO ("LPSS") I2C function, and AMD uses it
//! for its FCH I2C buses. Laptop touchpads (HID over I2C) sit behind one of them.
//!
//! The driver is a pure state machine over a [`Regs`] window: the service that holds
//! the controller's register lease supplies the reads and writes, and tests supply a
//! simulated controller. It polls; it never waits on an interrupt and never sleeps, so
//! every loop has a bound and every failure is a value.
#![cfg_attr(not(test), no_std)]

pub mod timing;
#[cfg(test)]
mod sim;
#[cfg(test)]
mod sweep_tests;

pub const IC_CON: u32 = 0x00;
pub const IC_TAR: u32 = 0x04;
pub const IC_DATA_CMD: u32 = 0x10;
pub const IC_SS_SCL_HCNT: u32 = 0x14;
pub const IC_SS_SCL_LCNT: u32 = 0x18;
pub const IC_FS_SCL_HCNT: u32 = 0x1C;
pub const IC_FS_SCL_LCNT: u32 = 0x20;
pub const IC_INTR_MASK: u32 = 0x30;
pub const IC_RAW_INTR_STAT: u32 = 0x34;
pub const IC_RX_TL: u32 = 0x38;
pub const IC_TX_TL: u32 = 0x3C;
pub const IC_CLR_INTR: u32 = 0x40;
pub const IC_CLR_TX_ABRT: u32 = 0x54;
pub const IC_CLR_STOP_DET: u32 = 0x60;
pub const IC_ENABLE: u32 = 0x6C;
pub const IC_STATUS: u32 = 0x70;
pub const IC_TXFLR: u32 = 0x74;
pub const IC_RXFLR: u32 = 0x78;
pub const IC_SDA_HOLD: u32 = 0x7C;
pub const IC_TX_ABRT_SOURCE: u32 = 0x80;
pub const IC_ENABLE_STATUS: u32 = 0x9C;
pub const IC_COMP_PARAM_1: u32 = 0xF4;
pub const IC_COMP_VERSION: u32 = 0xF8;
pub const IC_COMP_TYPE: u32 = 0xFC;
/// What `IC_COMP_TYPE` reads on every DesignWare I2C block ("DW" 0x0140).
pub const COMP_TYPE: u32 = 0x4457_0140;
/// `IC_SDA_HOLD` has an RX hold field (bits 23:16) from version "111*".
pub const SDA_HOLD_MIN_VERSION: u32 = 0x3131_312A;
/// `IC_ENABLE.SDA_STUCK_RECOVERY_ENABLE` exists from DesignWare version "120*".
pub const SDA_STUCK_MIN_VERSION: u32 = 0x3132_302A;
pub const SDA_HOLD_RX_MASK: u32 = 0xff << 16;

/// Intel Serial IO private registers, after the DesignWare block in the same BAR.
pub const LPSS_PRIVATE: u32 = 0x200;
pub const LPSS_RESETS: u32 = LPSS_PRIVATE + 0x04;
/// Function and DMA out of reset.
pub const LPSS_RESETS_RELEASE: u32 = 0x7;
/// The BAR bytes a driver must be able to reach (DesignWare block plus Intel's private page).
pub const REGISTERS_END: u64 = 0x300;

pub const CON_MASTER: u32 = 1 << 0;
pub const CON_SPEED_STANDARD: u32 = 1 << 1;
pub const CON_SPEED_FAST: u32 = 2 << 1;
pub const CON_10BIT_MASTER: u32 = 1 << 4;
pub const CON_RESTART_EN: u32 = 1 << 5;
pub const CON_SLAVE_DISABLE: u32 = 1 << 6;

pub const TAR_10BIT_MASTER: u32 = 1 << 12;

pub const ENABLE_EN: u32 = 1 << 0;
pub const ENABLE_ABORT: u32 = 1 << 1;
pub const ENABLE_SDA_STUCK_RECOVERY: u32 = 1 << 3;

pub const CMD_READ: u32 = 1 << 8;
pub const CMD_STOP: u32 = 1 << 9;
pub const CMD_RESTART: u32 = 1 << 10;

pub const INTR_TX_ABRT: u32 = 1 << 6;
pub const INTR_STOP_DET: u32 = 1 << 9;

pub const STATUS_TFNF: u32 = 1 << 1;
pub const STATUS_RFNE: u32 = 1 << 3;
pub const STATUS_MST_ACTIVITY: u32 = 1 << 5;

pub const ABRT_7B_ADDR_NOACK: u32 = 1 << 0;
pub const ABRT_10ADDR1_NOACK: u32 = 1 << 1;
pub const ABRT_10ADDR2_NOACK: u32 = 1 << 2;
pub const ABRT_TXDATA_NOACK: u32 = 1 << 3;
pub const ABRT_GCALL_NOACK: u32 = 1 << 4;
pub const ABRT_10B_RD_NORSTRT: u32 = 1 << 10;
pub const ABRT_MASTER_DIS: u32 = 1 << 11;
pub const ABRT_ARB_LOST: u32 = 1 << 12;
pub const ABRT_USER_ABRT: u32 = 1 << 16;

/// Register reads and writes of one controller, 32 bits wide, at byte offsets in its BAR.
pub trait Regs {
    fn read(&mut self, offset: u32) -> u32;
    fn write(&mut self, offset: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `IC_COMP_TYPE` is not DesignWare's: wrong BAR, or the function is powered off.
    NotDesignWare(u32),
    /// The controller never reported enabled or disabled.
    EnableTimeout,
    /// Nobody answered at that address.
    AddressNack,
    /// The device refused a data byte.
    DataNack,
    /// Another master won the bus.
    ArbitrationLost,
    /// Any other abort, as `IC_TX_ABRT_SOURCE`.
    Abort(u32),
    /// The transfer did not finish within the poll budget.
    Timeout,
    /// More bytes than one transfer allows, or nothing to do.
    Length,
    /// Not a valid 7-bit (`0x08..=0x77`) or 10-bit (`0x000..=0x3ff`) I2C address.
    InvalidAddress,
    /// Clock rate or SCL/SDA count configuration is invalid.
    InvalidTiming,
}

/// Validated I2C target address, keeping 7-bit and 10-bit addressing distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address(AddressInner);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AddressInner {
    SevenBit(u8),
    TenBit(u16),
}

impl Address {
    /// Constructs a 7-bit I2C address, rejecting reserved/broadcast (`0x00..=0x07`,
    /// `0x78..=0x7f`) and out-of-range values (`> 0x7f`).
    pub const fn seven_bit(addr: u8) -> Result<Self, Error> {
        if addr < 0x08 || addr > 0x77 {
            return Err(Error::InvalidAddress);
        }
        Ok(Self(AddressInner::SevenBit(addr)))
    }

    /// Constructs an explicit 10-bit I2C address (`0x000..=0x3ff`).
    pub const fn ten_bit(addr: u16) -> Result<Self, Error> {
        if addr > 0x3ff {
            return Err(Error::InvalidAddress);
        }
        Ok(Self(AddressInner::TenBit(addr)))
    }

    /// Interprets a raw `u16` address: `0x08..=0x77` as 7-bit, `0x80..=0x3ff` as
    /// 10-bit, rejecting reserved 7-bit addresses and `> 0x3ff`.
    pub const fn from_u16(addr: u16) -> Result<Self, Error> {
        if addr <= 0x7f {
            Self::seven_bit(addr as u8)
        } else {
            Self::ten_bit(addr)
        }
    }

    pub const fn is_ten_bit(self) -> bool {
        matches!(self.0, AddressInner::TenBit(_))
    }

    pub const fn raw(self) -> u16 {
        match self.0 {
            AddressInner::SevenBit(a) => a as u16,
            AddressInner::TenBit(a) => a,
        }
    }
}

/// Bus speed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed { Standard, Fast }

/// Clock counts for one speed, as firmware (`SSCN`/`FMCN`) or [`timing`] gives them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts { pub high: u16, pub low: u16, pub sda_hold: u16 }

impl Counts {
    /// Validates and constructs clock counts (`high > 0`, `low > 0`, and `sda_hold < low`).
    pub const fn new(high: u16, low: u16, sda_hold: u16) -> Result<Self, Error> {
        if high == 0 || low == 0 || (sda_hold != 0 && sda_hold >= low) {
            return Err(Error::InvalidTiming);
        }
        Ok(Self { high, low, sda_hold })
    }
}

/// Register polls one transfer may take: at 400 kHz a byte is ~23 µs, and a register read
/// costs well under a microsecond, so this covers a full 4 KiB transfer many times over.
pub const POLL_BUDGET: u32 = 2_000_000;
/// Register polls an enable/disable or abort transition may take.
pub const ENABLE_POLL_BUDGET: u32 = 10_000;
/// The longest single transfer: a report descriptor of a large touchpad, with room.
pub const MAX_TRANSFER: usize = 4096;

pub struct Controller<R: Regs> {
    regs: R,
    tx_depth: u32,
    rx_depth: u32,
    target: Option<Address>,
    pub version: u32,
}

impl<R: Regs> Controller<R> {
    /// Takes the controller out of Intel's LPSS reset (harmless where that page is
    /// absent), checks it is DesignWare, and sets it up as a master at `speed`.
    pub fn new(mut regs: R, speed: Speed, counts: Counts, intel_lpss: bool) -> Result<Self, Error> {
        if intel_lpss && regs.read(LPSS_RESETS) & LPSS_RESETS_RELEASE != LPSS_RESETS_RELEASE {
            regs.write(LPSS_RESETS, 0);
            let _ = regs.read(LPSS_RESETS);
            regs.write(LPSS_RESETS, LPSS_RESETS_RELEASE);
            let _ = regs.read(LPSS_RESETS);
        }
        let kind = regs.read(IC_COMP_TYPE);
        if kind != COMP_TYPE { return Err(Error::NotDesignWare(kind)); }
        let version = regs.read(IC_COMP_VERSION);
        let param = regs.read(IC_COMP_PARAM_1);
        if version == u32::MAX || param == u32::MAX { return Err(Error::NotDesignWare(u32::MAX)); }
        // A zero parameter word means the block does not report its FIFOs: assume the
        // smallest depth any Intel or AMD part has.
        let (tx_depth, rx_depth) = if param == 0 { (16, 16) } else { (((param >> 16) & 0xff) + 1, ((param >> 8) & 0xff) + 1) };
        let counts = if counts.high == 0 || counts.low == 0 { timing::counts(timing::INTEL_TGL_HZ, speed, 300) } else { counts };
        Counts::new(counts.high, counts.low, counts.sda_hold)?;
        let mut c = Self { regs, tx_depth, rx_depth, target: None, version };
        c.enable(false)?;
        let con = CON_MASTER | CON_RESTART_EN | CON_SLAVE_DISABLE
            | match speed { Speed::Standard => CON_SPEED_STANDARD, Speed::Fast => CON_SPEED_FAST };
        c.regs.write(IC_CON, con);
        let (h, l) = match speed { Speed::Standard => (IC_SS_SCL_HCNT, IC_SS_SCL_LCNT), Speed::Fast => (IC_FS_SCL_HCNT, IC_FS_SCL_LCNT) };
        c.regs.write(h, counts.high as u32);
        c.regs.write(l, counts.low as u32);
        if counts.sda_hold != 0 { c.regs.write(IC_SDA_HOLD, counts.sda_hold as u32); }
        c.regs.write(IC_RX_TL, 0);
        c.regs.write(IC_TX_TL, 0);
        // Polled: no interrupt ever leaves the block.
        c.regs.write(IC_INTR_MASK, 0);
        let _ = c.regs.read(IC_CLR_INTR);
        c.drain_rx();
        Ok(c)
    }

    pub fn fifo_depths(&self) -> (u32, u32) { (self.tx_depth, self.rx_depth) }

    /// Linux's `i2c_dw_set_sda_hold` when firmware named no hold time: keep the
    /// controller's own `IC_SDA_HOLD` and, on blocks from version 1.11 (`0x3131312A`),
    /// add an RX hold of one clock if it has none, which stops the arbitration losses
    /// a device that pulls SDA low early causes. Call right after [`Self::new`], while
    /// the controller is still disabled. Returns the value in use.
    pub fn keep_sda_hold(&mut self) -> u32 {
        let v = self.regs.read(IC_SDA_HOLD);
        if v == u32::MAX || self.version < SDA_HOLD_MIN_VERSION || v & SDA_HOLD_RX_MASK != 0 { return v; }
        let enable_status = self.regs.read(IC_ENABLE_STATUS);
        if enable_status == u32::MAX { return v; }
        let was_enabled = enable_status & ENABLE_EN != 0;
        if was_enabled {
            self.target = None;
            if self.enable(false).is_err() { return v; }
        }
        let v = v | (1 << 16);
        self.regs.write(IC_SDA_HOLD, v);
        if was_enabled { let _ = self.enable(true); }
        v
    }

    fn drain_rx(&mut self) {
        let limit = self.rx_depth.max(64);
        for _ in 0..limit {
            let status = self.regs.read(IC_STATUS);
            if status == u32::MAX || status & STATUS_RFNE == 0 { break; }
            let _ = self.regs.read(IC_DATA_CMD);
        }
    }

    fn enable(&mut self, on: bool) -> Result<(), Error> {
        let want = on as u32;
        for _ in 0..ENABLE_POLL_BUDGET {
            self.regs.write(IC_ENABLE, want);
            let status = self.regs.read(IC_ENABLE_STATUS);
            if status == u32::MAX { return Err(Error::EnableTimeout); }
            if status & ENABLE_EN == want { return Ok(()); }
        }
        Err(Error::EnableTimeout)
    }

    fn poll_enable_bit_clear(&mut self, bit: u32) -> bool {
        for _ in 0..ENABLE_POLL_BUDGET {
            let reg = self.regs.read(IC_ENABLE);
            if reg == u32::MAX { return false; }
            if reg & bit == 0 { return true; }
        }
        false
    }

    fn select(&mut self, address: Address) -> Result<(), Error> {
        if self.target == Some(address) { return Ok(()); }
        self.target = None;
        self.enable(false)?;
        let con_raw = self.regs.read(IC_CON);
        if con_raw == u32::MAX { return Err(Error::Timeout); }
        let mut con = con_raw & !CON_10BIT_MASTER;
        let mut tar = address.raw() as u32;
        if address.is_ten_bit() { con |= CON_10BIT_MASTER; tar |= TAR_10BIT_MASTER; }
        self.regs.write(IC_CON, con);
        self.regs.write(IC_TAR, tar);
        self.enable(true)?;
        self.target = Some(address);
        Ok(())
    }

    /// One combined transfer using a validated [`Address`]: `write` (if any), then a
    /// repeated start and `read` (if any), then a stop.
    pub fn transfer_addr(&mut self, address: Address, write: &[u8], read: &mut [u8]) -> Result<(), Error> {
        let Some(total) = write.len().checked_add(read.len()) else { return Err(Error::Length); };
        if total == 0 || total > MAX_TRANSFER { return Err(Error::Length); }
        self.select(address)?;
        let mut budget = POLL_BUDGET;
        loop {
            let status = self.regs.read(IC_STATUS);
            // All ones: the controller is gone (powered down or off the bus), and
            // no amount of polling brings it back.
            if status == u32::MAX { self.target = None; return Err(Error::Timeout); }
            if status & STATUS_MST_ACTIVITY == 0 { break; }
            budget = budget.checked_sub(1).ok_or_else(|| { let _ = self.recover(); Error::Timeout })?;
        }
        self.drain_rx();
        let _ = self.regs.read(IC_CLR_INTR);
        let (mut sent, mut received) = (0usize, 0usize);
        loop {
            budget = budget.checked_sub(1).ok_or_else(|| { let _ = self.recover(); Error::Timeout })?;
            let raw = self.regs.read(IC_RAW_INTR_STAT);
            if raw == u32::MAX { self.target = None; return Err(Error::Timeout); }
            if raw & INTR_TX_ABRT != 0 { return Err(self.abort()); }
            // Queue commands while the TX FIFO has room and reads cannot overflow RX.
            while sent < total {
                let status = self.regs.read(IC_STATUS);
                if status == u32::MAX { self.target = None; return Err(Error::Timeout); }
                if status & STATUS_TFNF == 0 { break; }
                let reading = sent >= write.len();
                if reading && (sent - write.len()) - received >= self.rx_depth as usize { break; }
                let mut cmd = if reading { CMD_READ } else { write[sent] as u32 };
                if reading && sent == write.len() && !write.is_empty() { cmd |= CMD_RESTART; }
                if sent + 1 == total { cmd |= CMD_STOP; }
                self.regs.write(IC_DATA_CMD, cmd);
                sent += 1;
            }
            // Only bytes for read commands already queued: a controller that
            // claims data nobody asked for must not run `received` past them.
            while received < sent.saturating_sub(write.len()) {
                let status = self.regs.read(IC_STATUS);
                if status == u32::MAX { self.target = None; return Err(Error::Timeout); }
                if status & STATUS_RFNE == 0 { break; }
                read[received] = self.regs.read(IC_DATA_CMD) as u8;
                received += 1;
            }
            if sent == total && received == read.len() {
                let stop_raw = if raw & INTR_STOP_DET != 0 {
                    raw
                } else {
                    let r = self.regs.read(IC_RAW_INTR_STAT);
                    if r == u32::MAX { self.target = None; return Err(Error::Timeout); }
                    r
                };
                if stop_raw & INTR_STOP_DET != 0 {
                    let _ = self.regs.read(IC_CLR_STOP_DET);
                    // A NACK on the last byte can land with the stop.
                    let final_raw = self.regs.read(IC_RAW_INTR_STAT);
                    if final_raw == u32::MAX { self.target = None; return Err(Error::Timeout); }
                    if final_raw & INTR_TX_ABRT != 0 { return Err(self.abort()); }
                    return Ok(());
                }
            }
        }
    }

    /// One combined transfer: `write` (if any), then a repeated start and `read` (if
    /// any), then a stop.
    pub fn transfer(&mut self, address: u16, write: &[u8], read: &mut [u8]) -> Result<(), Error> {
        let addr = Address::from_u16(address)?;
        self.transfer_addr(addr, write, read)
    }

    pub fn write(&mut self, address: u16, bytes: &[u8]) -> Result<(), Error> { self.transfer(address, bytes, &mut []) }
    pub fn read(&mut self, address: u16, bytes: &mut [u8]) -> Result<(), Error> { self.transfer(address, &[], bytes) }
    pub fn write_addr(&mut self, address: Address, bytes: &[u8]) -> Result<(), Error> { self.transfer_addr(address, bytes, &mut []) }
    pub fn read_addr(&mut self, address: Address, bytes: &mut [u8]) -> Result<(), Error> { self.transfer_addr(address, &[], bytes) }

    fn abort(&mut self) -> Error {
        let source = self.regs.read(IC_TX_ABRT_SOURCE);
        let _ = self.regs.read(IC_CLR_TX_ABRT);
        let _ = self.regs.read(IC_CLR_INTR);
        self.drain_rx();
        if source == u32::MAX {
            self.target = None;
            return Error::Timeout;
        }
        if source & ABRT_ARB_LOST != 0 { Error::ArbitrationLost }
        else if source & (ABRT_7B_ADDR_NOACK | ABRT_10ADDR1_NOACK | ABRT_10ADDR2_NOACK) != 0 { Error::AddressNack }
        else if source & ABRT_TXDATA_NOACK != 0 { Error::DataNack }
        else { Error::Abort(source) }
    }

    /// After a timeout or wedged bus: issue DesignWare `ABORT` (and SDA stuck recovery
    /// when supported) if normal disable fails, then clear interrupts and drain RX.
    pub fn recover(&mut self) -> Result<(), Error> {
        self.target = None;
        let mut disabled = self.enable(false);
        if disabled.is_err() && self.regs.read(IC_ENABLE_STATUS) != u32::MAX {
            self.regs.write(IC_ENABLE, ENABLE_EN | ENABLE_ABORT);
            let _ = self.poll_enable_bit_clear(ENABLE_ABORT);
            let _ = self.regs.read(IC_CLR_TX_ABRT);
            if self.version >= SDA_STUCK_MIN_VERSION {
                let status = self.regs.read(IC_STATUS);
                if status != u32::MAX && status & STATUS_MST_ACTIVITY != 0 {
                    self.regs.write(IC_ENABLE, ENABLE_EN | ENABLE_SDA_STUCK_RECOVERY);
                    let _ = self.poll_enable_bit_clear(ENABLE_SDA_STUCK_RECOVERY);
                }
            }
            disabled = self.enable(false);
        }
        let _ = self.regs.read(IC_CLR_TX_ABRT);
        let _ = self.regs.read(IC_CLR_INTR);
        self.drain_rx();
        disabled
    }

    pub fn into_regs(self) -> R { self.regs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Sim, Device};

    struct Eeprom { mem: [u8; 256], at: u8 }
    impl Device for Eeprom {
        fn write(&mut self, bytes: &[u8]) -> bool {
            if let Some((&a, rest)) = bytes.split_first() {
                self.at = a;
                for b in rest { self.mem[self.at as usize] = *b; self.at = self.at.wrapping_add(1); }
            }
            true
        }
        fn read(&mut self, out: &mut [u8]) { for b in out { *b = self.mem[self.at as usize]; self.at = self.at.wrapping_add(1); } }
    }

    fn counts() -> Counts { timing::counts(100_000_000, Speed::Fast, 300) }

    #[test]
    fn writes_then_reads_back_through_a_repeated_start() {
        let sim = Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        c.write(0x50, &[0x10, 1, 2, 3, 4]).unwrap();
        let mut out = [0u8; 4];
        c.transfer(0x50, &[0x10], &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4]);
        let sim = c.into_regs();
        assert_eq!(sim.restarts, 1);
        assert_eq!(sim.stops, 2);
        assert!(sim.lpss_released);
    }

    #[test]
    fn long_reads_never_overflow_the_receive_fifo() {
        let mut mem = [0u8; 256];
        for (i, b) in mem.iter_mut().enumerate() { *b = i as u8; }
        let sim = Sim::new(0x2c, Eeprom { mem, at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let mut out = [0u8; 200];
        c.transfer(0x2c, &[0], &mut out).unwrap();
        for (i, b) in out.iter().enumerate() { assert_eq!(*b, i as u8); }
        assert!(c.into_regs().max_rx_level <= 16);
    }

    #[test]
    fn a_missing_device_is_an_address_nack_and_the_bus_still_works() {
        let sim = Sim::new(0x50, Eeprom { mem: [7; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let mut out = [0u8; 2];
        assert_eq!(c.transfer(0x51, &[0], &mut out), Err(Error::AddressNack));
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(out, [7, 7]);
    }

    #[test]
    fn a_refused_byte_is_a_data_nack() {
        struct Refuses;
        impl Device for Refuses {
            fn write(&mut self, _: &[u8]) -> bool { false }
            fn read(&mut self, _: &mut [u8]) {}
        }
        let mut c = Controller::new(Sim::new(0x15, Refuses), Speed::Fast, counts(), true).unwrap();
        assert_eq!(c.write(0x15, &[1, 2]), Err(Error::DataNack));
    }

    #[test]
    fn programs_master_mode_speed_and_counts() {
        let c = Controller::new(Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 }), Speed::Fast, Counts { high: 104, low: 138, sda_hold: 30 }, true).unwrap();
        let sim = c.into_regs();
        let con = sim.reg(IC_CON);
        assert_eq!(con & (CON_MASTER | CON_SLAVE_DISABLE | CON_RESTART_EN), CON_MASTER | CON_SLAVE_DISABLE | CON_RESTART_EN);
        assert_eq!(con & (3 << 1), CON_SPEED_FAST);
        assert_eq!((sim.reg(IC_FS_SCL_HCNT), sim.reg(IC_FS_SCL_LCNT), sim.reg(IC_SDA_HOLD)), (104, 138, 30));
        assert_eq!(sim.reg(IC_INTR_MASK), 0);
    }

    #[test]
    fn keeps_the_sda_hold_and_adds_an_rx_hold_like_linux() {
        for (version, before, after) in [(0x3132_312A, 0x0000_001E, 0x0001_001E), (0x3132_312A, 0x0004_001E, 0x0004_001E), (0x3130_302A, 0x1E, 0x1E)] {
            let mut sim = Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 });
            sim.write(IC_COMP_VERSION, version);
            sim.write(IC_SDA_HOLD, before);
            let mut c = Controller::new(sim, Speed::Fast, timing::linux_counts(timing::AMD_FCH_HZ, Speed::Fast), false).unwrap();
            assert_eq!(c.keep_sda_hold(), after);
            assert_eq!(c.into_regs().reg(IC_SDA_HOLD), after, "version {version:#x}");
        }
    }

    #[test]
    fn refuses_a_block_that_is_not_designware() {
        let mut sim = Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 });
        sim.comp_type = 0xffff_ffff;
        assert_eq!(Controller::new(sim, Speed::Fast, counts(), true).err(), Some(Error::NotDesignWare(0xffff_ffff)));
    }

    #[test]
    fn ten_bit_addresses_set_the_ten_bit_mode() {
        let sim = Sim::new(0x2a5, Eeprom { mem: [9; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Standard, timing::counts(100_000_000, Speed::Standard, 300), false).unwrap();
        let mut out = [0u8; 1];
        c.transfer(0x2a5, &[0], &mut out).unwrap();
        assert_eq!(out, [9]);
        let sim = c.into_regs();
        assert!(sim.reg(IC_CON) & CON_10BIT_MASTER != 0);
        assert!(!sim.lpss_released);
    }

    #[test]
    fn empty_and_oversized_transfers_are_refused() {
        let mut c = Controller::new(Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 }), Speed::Fast, counts(), true).unwrap();
        assert_eq!(c.transfer(0x50, &[], &mut []), Err(Error::Length));
        let mut big = [0u8; MAX_TRANSFER + 1];
        assert_eq!(c.read(0x50, &mut big), Err(Error::Length));
    }

    #[test]
    fn a_hung_bus_times_out_instead_of_spinning_forever() {
        let mut sim = Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 });
        sim.hang = true;
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let mut out = [0u8; 1];
        assert_eq!(c.read(0x50, &mut out), Err(Error::Timeout));
    }

    #[test]
    fn rejects_out_of_range_and_reserved_addresses() {
        let mut c = Controller::new(Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 }), Speed::Fast, counts(), true).unwrap();
        for bad in [0x00u16, 0x01, 0x07, 0x78, 0x7b, 0x7f, 0x400, 0x450, u16::MAX] {
            assert_eq!(c.write(bad, &[1]), Err(Error::InvalidAddress), "addr {bad:#x}");
            assert_eq!(c.read(bad, &mut [0]), Err(Error::InvalidAddress), "addr {bad:#x}");
        }
        assert_eq!(Address::seven_bit(0xa0), Err(Error::InvalidAddress));
        assert_eq!(Address::ten_bit(0x400), Err(Error::InvalidAddress));
    }

    #[test]
    fn explicit_ten_bit_and_seven_bit_addresses_prevent_mode_mismatch() {
        // 10-bit device at 0x050 must be distinct from 7-bit 0x50 in cached target state.
        let mut sim = Sim::new(0x050, Eeprom { mem: [0x5a; 256], at: 0 });
        sim.ten_bit_device = true;
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let addr10 = Address::ten_bit(0x050).unwrap();
        let mut out = [0u8; 1];
        c.transfer_addr(addr10, &[0], &mut out).unwrap();
        assert_eq!(out, [0x5a]);

        // Switching to 7-bit 0x50 (same raw bits, different mode) must reconfigure IC_CON.
        let addr7 = Address::seven_bit(0x50).unwrap();
        assert_eq!(c.transfer_addr(addr7, &[0], &mut out), Err(Error::AddressNack));
        assert_eq!(c.into_regs().reg(IC_CON) & CON_10BIT_MASTER, 0);
    }

    #[test]
    fn rejects_invalid_timing_counts() {
        assert_eq!(Counts::new(0, 100, 0), Err(Error::InvalidTiming));
        assert_eq!(Counts::new(100, 0, 0), Err(Error::InvalidTiming));
        assert_eq!(Counts::new(100, 100, 100), Err(Error::InvalidTiming));
        let sim = Sim::new(0x50, Eeprom { mem: [0; 256], at: 0 });
        assert_eq!(
            Controller::new(sim, Speed::Fast, Counts { high: 100, low: 100, sda_hold: 150 }, true).err(),
            Some(Error::InvalidTiming)
        );
    }

    #[test]
    fn dead_controller_all_ones_never_fakes_enable_or_data() {
        // Fail during select -> enable(true) when IC_ENABLE_STATUS returns u32::MAX.
        let sim = Sim::new(0x50, Eeprom { mem: [0x33; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        // 2 reads in select before enable(true): IC_ENABLE_STATUS (disable) and IC_CON.
        c.regs.reads_before_gone = Some(2);
        let mut out = [0u8; 4];
        assert_eq!(c.read(0x50, &mut out), Err(Error::EnableTimeout));
        assert!(c.target.is_none());

        // Fail during select -> IC_CON when controller returns u32::MAX.
        let sim = Sim::new(0x50, Eeprom { mem: [0x33; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        c.regs.reads_before_gone = Some(1);
        assert_eq!(c.read(0x50, &mut out), Err(Error::Timeout));
        assert!(c.target.is_none());

        // Fail mid-transfer when IC_STATUS / IC_RAW_INTR_STAT start returning u32::MAX.
        let sim = Sim::new(0x50, Eeprom { mem: [0x33; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        c.write(0x50, &[0, 0x11, 0x22]).unwrap();
        c.regs.reads_before_gone = Some(4);
        assert_eq!(c.transfer(0x50, &[0], &mut out), Err(Error::Timeout));
        assert!(c.target.is_none());
    }

    #[test]
    fn failed_select_clears_cached_target_so_next_transfer_reconfigures() {
        let sim = Sim::new(0x50, Eeprom { mem: [0x42; 256], at: 0 });
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let mut out = [0u8; 1];
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(out, [0x42]);

        c.regs.refuse_enable = true;
        assert_eq!(c.transfer(0x51, &[0], &mut out), Err(Error::EnableTimeout));
        assert!(c.target.is_none());

        c.regs.refuse_enable = false;
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(out, [0x42]);
    }

    #[test]
    fn recover_issues_designware_abort_when_disable_is_stuck() {
        let mut sim = Sim::new(0x50, Eeprom { mem: [0x77; 256], at: 0 });
        sim.hang = true;
        sim.stuck_until_abort = true;
        let mut c = Controller::new(sim, Speed::Fast, counts(), true).unwrap();
        let mut out = [0u8; 1];
        assert_eq!(c.transfer(0x50, &[0], &mut out), Err(Error::Timeout));
        // ABORT unstuck the controller so the next transfer succeeds cleanly.
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(out, [0x77]);
    }

    #[test]
    fn keep_sda_hold_safely_updates_even_after_enable() {
        let mut sim = Sim::new(0x50, Eeprom { mem: [0x12; 256], at: 0 });
        sim.write(IC_COMP_VERSION, 0x3132_312A);
        sim.write(IC_SDA_HOLD, 0x1e);
        let mut c = Controller::new(sim, Speed::Fast, timing::linux_counts(timing::AMD_FCH_HZ, Speed::Fast), false).unwrap();
        let mut out = [0u8; 1];
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(c.keep_sda_hold(), 0x0001_001e);
        c.transfer(0x50, &[0], &mut out).unwrap();
        assert_eq!(out, [0x12]);
    }
}
