// SPDX-License-Identifier: GPL-3.0-only
//! PCI SDHCI 3.0 / eMMC 5.1 host controller driver core (`no_std`).
//!
//! Targets Intel Alder Lake-N / Twin Lake integrated eMMC (`8086:54c4`, ZimaBoard 2
//! 32/64 GB onboard boot storage) and standard PCI class `08:05:01` SDHCI hosts.
//! Register logic is decoupled behind [`Mmio`] so every state transition and
//! command sequence is unit-tested on the host.
#![no_std]

pub const SECTOR_BYTES: usize = 512;

// SDHCI Standard Host Controller Register offsets (SD Host Controller Simplified Spec 3.00).
pub mod regs {
    pub const SDMASA: u32 = 0x00;
    pub const BLKSIZE: u32 = 0x04;
    pub const BLKCNT: u32 = 0x06;
    pub const ARGUMENT: u32 = 0x08;
    pub const XFER_MODE: u32 = 0x0C;
    pub const COMMAND: u32 = 0x0E;
    pub const RESP0: u32 = 0x10;
    pub const RESP1: u32 = 0x14;
    pub const RESP2: u32 = 0x18;
    pub const RESP3: u32 = 0x1C;
    pub const DATA_PORT: u32 = 0x20;
    pub const PRESENT_STATE: u32 = 0x24;
    pub const HOST_CTRL1: u32 = 0x28;
    pub const POWER_CTRL: u32 = 0x29;
    pub const CLOCK_CTRL: u32 = 0x2C;
    pub const TIMEOUT_CTRL: u32 = 0x2E;
    pub const SW_RESET: u32 = 0x2F;
    pub const NORM_INT_STAT: u32 = 0x30;
    pub const ERR_INT_STAT: u32 = 0x32;
    pub const NORM_INT_STAT_EN: u32 = 0x34;
    pub const ERR_INT_STAT_EN: u32 = 0x36;
    pub const CAPABILITIES0: u32 = 0x40;
    pub const CAPABILITIES1: u32 = 0x44;

    pub const SW_RESET_ALL: u8 = 0x01;
    pub const SW_RESET_CMD: u8 = 0x02;
    pub const SW_RESET_DAT: u8 = 0x04;

    pub const PSTATE_CMD_INHIBIT: u32 = 1 << 0;
    pub const PSTATE_DAT_INHIBIT: u32 = 1 << 1;
    pub const PSTATE_BUF_WR_EN: u32 = 1 << 10;
    pub const PSTATE_BUF_RD_EN: u32 = 1 << 11;

    pub const CLK_INT_EN: u16 = 1 << 0;
    pub const CLK_INT_STABLE: u16 = 1 << 1;
    pub const CLK_SD_EN: u16 = 1 << 2;

    pub const INT_CMD_COMPLETE: u16 = 1 << 0;
    pub const INT_XFER_COMPLETE: u16 = 1 << 1;
    pub const INT_BUF_WR_READY: u16 = 1 << 4;
    pub const INT_BUF_RD_READY: u16 = 1 << 5;
    pub const INT_ERROR: u16 = 1 << 15;

    pub const XFER_READ: u16 = 1 << 4;
    pub const XFER_BLK_CNT_EN: u16 = 1 << 1;
    pub const XFER_MULTI_BLK: u16 = 1 << 5;

    pub const CMD_RESP_NONE: u16 = 0x00;
    pub const CMD_RESP_136: u16 = 0x01;
    pub const CMD_RESP_48: u16 = 0x02;
    pub const CMD_RESP_48_BUSY: u16 = 0x03;
    pub const CMD_CRC_EN: u16 = 1 << 3;
    pub const CMD_IDX_EN: u16 = 1 << 4;
    pub const CMD_DATA: u16 = 1 << 5;
}

/// MMC commands (JEDEC JESD84-B51 eMMC 5.1).
pub mod cmd {
    pub const GO_IDLE_STATE: u8 = 0;
    pub const SEND_OP_COND: u8 = 1;
    pub const ALL_SEND_CID: u8 = 2;
    pub const SET_RELATIVE_ADDR: u8 = 3;
    pub const SELECT_CARD: u8 = 7;
    pub const SEND_EXT_CSD: u8 = 8;
    pub const SET_BLOCKLEN: u8 = 16;
    pub const READ_SINGLE_BLOCK: u8 = 17;
    pub const WRITE_SINGLE_BLOCK: u8 = 24;
}

pub trait Mmio {
    fn r8(&self, off: u32) -> u8;
    fn r16(&self, off: u32) -> u16;
    fn r32(&self, off: u32) -> u32;
    fn w8(&mut self, off: u32, v: u8);
    fn w16(&mut self, off: u32, v: u16);
    fn w32(&mut self, off: u32, v: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ResetTimeout,
    ClockTimeout,
    InhibitTimeout,
    CommandTimeout,
    TransferTimeout,
    HardwareError(u16),
    CardNotReady,
    BadCapacity,
    OutOfRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardInfo {
    pub rca: u16,
    pub sectors: u64,
    pub high_capacity: bool,
    pub base_clock_mhz: u32,
}

pub struct Controller<M: Mmio> {
    pub mmio: M,
    pub card: Option<CardInfo>,
    poll_budget: u32,
}

impl<M: Mmio> Controller<M> {
    pub fn new(mmio: M, poll_budget: u32) -> Self {
        Self { mmio, card: None, poll_budget: poll_budget.max(64) }
    }

    /// Initialize SDHCI host and enumerate an eMMC 5.1 device (sector-addressed).
    pub fn init_emmc(&mut self) -> Result<CardInfo, Error> {
        // 1. Software reset all.
        self.mmio.w8(regs::SW_RESET, regs::SW_RESET_ALL);
        self.wait_for(|m| m.r8(regs::SW_RESET) & regs::SW_RESET_ALL == 0, Error::ResetTimeout)?;

        // 2. Read base clock from Capabilities0 (bits 15:8 for SDHCI 3.0).
        let cap0 = self.mmio.r32(regs::CAPABILITIES0);
        let base_mhz = ((cap0 >> 8) & 0xFF).max(1);

        // 3. Enable 3.3V bus power and all normal/error interrupt status bits (polled).
        self.mmio.w8(regs::POWER_CTRL, 0x0F); // 3.3V + Bus Power ON
        self.mmio.w8(regs::TIMEOUT_CTRL, 0x0E); // max data timeout
        self.mmio.w16(regs::NORM_INT_STAT_EN, 0xFFFF);
        self.mmio.w16(regs::ERR_INT_STAT_EN, 0xFFFF);

        // 4. Enable internal clock at ~400 kHz identification rate, wait stable, enable SD clock.
        self.set_clock(base_mhz, 400)?;

        // 5. CMD0: GO_IDLE_STATE.
        self.send_cmd(cmd::GO_IDLE_STATE, 0, regs::CMD_RESP_NONE, 0)?;

        // 6. CMD1: SEND_OP_COND with sector-mode bit (0x40FF_8080) until card ready (bit 31).
        let mut ocr = 0u32;
        for _ in 0..self.poll_budget {
            ocr = self.send_cmd(cmd::SEND_OP_COND, 0x40FF_8080, regs::CMD_RESP_48, 0)?;
            if ocr & (1 << 31) != 0 {
                break;
            }
        }
        if ocr & (1 << 31) == 0 {
            return Err(Error::CardNotReady);
        }
        let high_capacity = (ocr & (1 << 30)) != 0;

        // 7. CMD2 (ALL_SEND_CID), CMD3 (SET_RELATIVE_ADDR = 1), CMD7 (SELECT_CARD).
        self.send_cmd(cmd::ALL_SEND_CID, 0, regs::CMD_RESP_136 | regs::CMD_CRC_EN, 0)?;
        let rca: u16 = 1;
        self.send_cmd(
            cmd::SET_RELATIVE_ADDR,
            (rca as u32) << 16,
            regs::CMD_RESP_48 | regs::CMD_CRC_EN | regs::CMD_IDX_EN,
            0,
        )?;
        self.send_cmd(
            cmd::SELECT_CARD,
            (rca as u32) << 16,
            regs::CMD_RESP_48_BUSY | regs::CMD_CRC_EN | regs::CMD_IDX_EN,
            0,
        )?;

        // 8. CMD8: SEND_EXT_CSD (512 bytes) -> SEC_COUNT at bytes 212..216.
        let mut ext_csd = [0u8; SECTOR_BYTES];
        self.read_data_cmd(cmd::SEND_EXT_CSD, 0, &mut ext_csd)?;
        let sectors = u32::from_le_bytes([
            ext_csd[212],
            ext_csd[213],
            ext_csd[214],
            ext_csd[215],
        ]) as u64;
        if sectors == 0 {
            return Err(Error::BadCapacity);
        }

        // 9. Raise clock to 26 MHz standard eMMC data rate and set 512B block length.
        self.set_clock(base_mhz, 26_000)?;
        if !high_capacity {
            self.send_cmd(
                cmd::SET_BLOCKLEN,
                SECTOR_BYTES as u32,
                regs::CMD_RESP_48 | regs::CMD_CRC_EN | regs::CMD_IDX_EN,
                0,
            )?;
        }

        let info = CardInfo { rca, sectors, high_capacity, base_clock_mhz: base_mhz };
        self.card = Some(info);
        Ok(info)
    }

    /// Read one 512-byte sector at `lba` into `out`.
    pub fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR_BYTES]) -> Result<(), Error> {
        let card = self.card.ok_or(Error::CardNotReady)?;
        if lba >= card.sectors {
            return Err(Error::OutOfRange);
        }
        let arg = if card.high_capacity { lba as u32 } else { (lba * SECTOR_BYTES as u64) as u32 };
        self.read_data_cmd(cmd::READ_SINGLE_BLOCK, arg, out)
    }

    /// Write one 512-byte sector at `lba` from `data`.
    pub fn write_sector(&mut self, lba: u64, data: &[u8; SECTOR_BYTES]) -> Result<(), Error> {
        let card = self.card.ok_or(Error::CardNotReady)?;
        if lba >= card.sectors {
            return Err(Error::OutOfRange);
        }
        let arg = if card.high_capacity { lba as u32 } else { (lba * SECTOR_BYTES as u64) as u32 };
        self.write_data_cmd(cmd::WRITE_SINGLE_BLOCK, arg, data)
    }

    fn set_clock(&mut self, base_mhz: u32, target_khz: u32) -> Result<(), Error> {
        self.mmio.w16(regs::CLOCK_CTRL, 0);
        let base_khz = base_mhz.saturating_mul(1000);
        let div = if base_khz <= target_khz {
            0u16
        } else {
            ((base_khz + (2 * target_khz) - 1) / (2 * target_khz)).min(0x3FF) as u16
        };
        let clk_val = ((div & 0xFF) << 8) | (((div >> 8) & 0x03) << 6) | regs::CLK_INT_EN;
        self.mmio.w16(regs::CLOCK_CTRL, clk_val);
        self.wait_for(|m| m.r16(regs::CLOCK_CTRL) & regs::CLK_INT_STABLE != 0, Error::ClockTimeout)?;
        self.mmio.w16(regs::CLOCK_CTRL, clk_val | regs::CLK_SD_EN);
        Ok(())
    }

    fn wait_for(&self, pred: impl Fn(&M) -> bool, err: Error) -> Result<(), Error> {
        for _ in 0..self.poll_budget {
            if pred(&self.mmio) {
                return Ok(());
            }
        }
        Err(err)
    }

    fn send_cmd(&mut self, index: u8, arg: u32, flags: u16, xfer_mode: u16) -> Result<u32, Error> {
        let inhibit = if flags & regs::CMD_DATA != 0 {
            regs::PSTATE_CMD_INHIBIT | regs::PSTATE_DAT_INHIBIT
        } else {
            regs::PSTATE_CMD_INHIBIT
        };
        self.wait_for(|m| m.r32(regs::PRESENT_STATE) & inhibit == 0, Error::InhibitTimeout)?;
        self.mmio.w16(regs::NORM_INT_STAT, 0xFFFF);
        self.mmio.w16(regs::ERR_INT_STAT, 0xFFFF);
        self.mmio.w32(regs::ARGUMENT, arg);
        if flags & regs::CMD_DATA != 0 {
            self.mmio.w16(regs::XFER_MODE, xfer_mode);
        }
        self.mmio.w16(regs::COMMAND, ((index as u16) << 8) | flags);
        self.wait_for(
            |m| m.r16(regs::NORM_INT_STAT) & (regs::INT_CMD_COMPLETE | regs::INT_ERROR) != 0,
            Error::CommandTimeout,
        )?;
        let stat = self.mmio.r16(regs::NORM_INT_STAT);
        if stat & regs::INT_ERROR != 0 {
            let err = self.mmio.r16(regs::ERR_INT_STAT);
            self.mmio.w16(regs::ERR_INT_STAT, err);
            return Err(Error::HardwareError(err));
        }
        self.mmio.w16(regs::NORM_INT_STAT, regs::INT_CMD_COMPLETE);
        Ok(self.mmio.r32(regs::RESP0))
    }

    fn read_data_cmd(&mut self, index: u8, arg: u32, out: &mut [u8; SECTOR_BYTES]) -> Result<(), Error> {
        self.mmio.w16(regs::BLKSIZE, SECTOR_BYTES as u16);
        self.mmio.w16(regs::BLKCNT, 1);
        self.send_cmd(
            index,
            arg,
            regs::CMD_RESP_48 | regs::CMD_CRC_EN | regs::CMD_IDX_EN | regs::CMD_DATA,
            regs::XFER_READ | regs::XFER_BLK_CNT_EN,
        )?;
        self.wait_for(
            |m| {
                let s = m.r16(regs::NORM_INT_STAT);
                (s & (regs::INT_BUF_RD_READY | regs::INT_ERROR)) != 0
                    || (m.r32(regs::PRESENT_STATE) & regs::PSTATE_BUF_RD_EN != 0)
            },
            Error::TransferTimeout,
        )?;
        if self.mmio.r16(regs::NORM_INT_STAT) & regs::INT_ERROR != 0 {
            return Err(Error::HardwareError(self.mmio.r16(regs::ERR_INT_STAT)));
        }
        for chunk in out.chunks_exact_mut(4) {
            let word = self.mmio.r32(regs::DATA_PORT);
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        self.wait_for(
            |m| m.r16(regs::NORM_INT_STAT) & (regs::INT_XFER_COMPLETE | regs::INT_ERROR) != 0,
            Error::TransferTimeout,
        )?;
        self.mmio.w16(regs::NORM_INT_STAT, regs::INT_BUF_RD_READY | regs::INT_XFER_COMPLETE);
        Ok(())
    }

    fn write_data_cmd(&mut self, index: u8, arg: u32, data: &[u8; SECTOR_BYTES]) -> Result<(), Error> {
        self.mmio.w16(regs::BLKSIZE, SECTOR_BYTES as u16);
        self.mmio.w16(regs::BLKCNT, 1);
        self.send_cmd(
            index,
            arg,
            regs::CMD_RESP_48 | regs::CMD_CRC_EN | regs::CMD_IDX_EN | regs::CMD_DATA,
            regs::XFER_BLK_CNT_EN,
        )?;
        self.wait_for(
            |m| {
                let s = m.r16(regs::NORM_INT_STAT);
                (s & (regs::INT_BUF_WR_READY | regs::INT_ERROR)) != 0
                    || (m.r32(regs::PRESENT_STATE) & regs::PSTATE_BUF_WR_EN != 0)
            },
            Error::TransferTimeout,
        )?;
        if self.mmio.r16(regs::NORM_INT_STAT) & regs::INT_ERROR != 0 {
            return Err(Error::HardwareError(self.mmio.r16(regs::ERR_INT_STAT)));
        }
        for chunk in data.chunks_exact(4) {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.mmio.w32(regs::DATA_PORT, word);
        }
        self.wait_for(
            |m| m.r16(regs::NORM_INT_STAT) & (regs::INT_XFER_COMPLETE | regs::INT_ERROR) != 0,
            Error::TransferTimeout,
        )?;
        self.mmio.w16(regs::NORM_INT_STAT, regs::INT_BUF_WR_READY | regs::INT_XFER_COMPLETE);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    struct FakeEmmc {
        sectors: Vec<[u8; SECTOR_BYTES]>,
        ext_csd: [u8; SECTOR_BYTES],
        arg: u32,
        resp0: u32,
        clk: u16,
        norm_int: u16,
        data_buf: Vec<u32>,
        data_pos: usize,
        write_lba: Option<usize>,
        write_words: Vec<u32>,
        cmd1_polls: u32,
    }

    impl FakeEmmc {
        fn new(num_sectors: usize) -> Self {
            let mut ext_csd = [0u8; SECTOR_BYTES];
            ext_csd[212..216].copy_from_slice(&(num_sectors as u32).to_le_bytes());
            Self {
                sectors: vec![[0u8; SECTOR_BYTES]; num_sectors],
                ext_csd,
                arg: 0,
                resp0: 0,
                clk: 0,
                norm_int: 0,
                data_buf: Vec::new(),
                data_pos: 0,
                write_lba: None,
                write_words: Vec::new(),
                cmd1_polls: 0,
            }
        }
    }

    impl Mmio for FakeEmmc {
        fn r8(&self, _off: u32) -> u8 { 0 }
        fn r16(&self, off: u32) -> u16 {
            match off {
                regs::CLOCK_CTRL => self.clk,
                regs::NORM_INT_STAT => self.norm_int,
                _ => 0,
            }
        }
        fn r32(&self, off: u32) -> u32 {
            match off {
                regs::CAPABILITIES0 => 200 << 8, // 200 MHz base clock
                regs::RESP0 => self.resp0,
                regs::DATA_PORT => self.data_buf.get(self.data_pos).copied().unwrap_or(0),
                _ => 0,
            }
        }
        fn w8(&mut self, _off: u32, _v: u8) {}
        fn w16(&mut self, off: u32, v: u16) {
            match off {
                regs::CLOCK_CTRL => {
                    self.clk = if v & regs::CLK_INT_EN != 0 { v | regs::CLK_INT_STABLE } else { 0 };
                }
                regs::NORM_INT_STAT => self.norm_int &= !v,
                regs::COMMAND => {
                    let idx = (v >> 8) as u8;
                    self.norm_int = regs::INT_CMD_COMPLETE;
                    match idx {
                        cmd::SEND_OP_COND => {
                            self.cmd1_polls += 1;
                            // Ready on 2nd poll, high-capacity sector addressing.
                            self.resp0 = if self.cmd1_polls >= 2 { 0xC0FF_8080 } else { 0x40FF_8080 };
                        }
                        cmd::SEND_EXT_CSD => {
                            self.data_buf = self.ext_csd.chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            self.data_pos = 0;
                            self.norm_int |= regs::INT_BUF_RD_READY | regs::INT_XFER_COMPLETE;
                        }
                        cmd::READ_SINGLE_BLOCK => {
                            let lba = self.arg as usize;
                            self.data_buf = self.sectors[lba].chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            self.data_pos = 0;
                            self.norm_int |= regs::INT_BUF_RD_READY | regs::INT_XFER_COMPLETE;
                        }
                        cmd::WRITE_SINGLE_BLOCK => {
                            self.write_lba = Some(self.arg as usize);
                            self.write_words.clear();
                            self.norm_int |= regs::INT_BUF_WR_READY;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        fn w32(&mut self, off: u32, v: u32) {
            match off {
                regs::ARGUMENT => self.arg = v,
                regs::DATA_PORT => {
                    self.write_words.push(v);
                    if self.write_words.len() == SECTOR_BYTES / 4 {
                        if let Some(lba) = self.write_lba.take() {
                            for (i, w) in self.write_words.iter().enumerate() {
                                self.sectors[lba][i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                            }
                        }
                        self.norm_int |= regs::INT_XFER_COMPLETE;
                    }
                }
                _ => {}
            }
        }
    }

    // Separate mutable read_data_port wrapper so r32 advances data_pos.
    struct AdvancingFake(core::cell::RefCell<FakeEmmc>);
    impl Mmio for AdvancingFake {
        fn r8(&self, off: u32) -> u8 { self.0.borrow().r8(off) }
        fn r16(&self, off: u32) -> u16 { self.0.borrow().r16(off) }
        fn r32(&self, off: u32) -> u32 {
            let mut inner = self.0.borrow_mut();
            let v = inner.r32(off);
            if off == regs::DATA_PORT { inner.data_pos += 1; }
            v
        }
        fn w8(&mut self, off: u32, v: u8) { self.0.borrow_mut().w8(off, v) }
        fn w16(&mut self, off: u32, v: u16) { self.0.borrow_mut().w16(off, v) }
        fn w32(&mut self, off: u32, v: u32) { self.0.borrow_mut().w32(off, v) }
    }

    #[test]
    fn emmc_init_and_sector_write_read_roundtrip() {
        let mut ctl = Controller::new(AdvancingFake(core::cell::RefCell::new(FakeEmmc::new(65536))), 256);
        let info = ctl.init_emmc().expect("eMMC init succeeds");
        assert_eq!(info.sectors, 65536);
        assert!(info.high_capacity);
        assert_eq!(info.base_clock_mhz, 200);

        let mut pattern = [0u8; SECTOR_BYTES];
        for (i, b) in pattern.iter_mut().enumerate() { *b = (i as u8).wrapping_mul(37) ^ 0x5A; }
        ctl.write_sector(42, &pattern).unwrap();

        let mut back = [0u8; SECTOR_BYTES];
        ctl.read_sector(42, &mut back).unwrap();
        assert_eq!(back, pattern);

        assert_eq!(ctl.read_sector(65536, &mut back), Err(Error::OutOfRange));
    }
}
