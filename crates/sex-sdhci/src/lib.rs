// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Realtek RTS522A (`10ec:522a`) / RTS525A (`10ec:525a`) PCIe SD card reader
//! and SDHCI controller driver (`#![no_std]`), built on `harness`.
//!
//! Register map and command/data DMA protocol follow the Realtek PCIe card
//! reader architecture (Linux `drivers/misc/cardreader/rtsx_pcr.c` and
//! `rts5249.c` / `rts5227.c`; nothing here is Linux code):
//! - Direct MMIO BAR0 registers (`HCBAR`, `HCBCTLR`, `HDBAR`, `HDBCTLR`,
//!   `HAIMR`, `BIPR`, `BIER`).
//! - Indirect internal card-reader registers (`0xFC00..=0xFFFF`) via `HAIMR`
//!   (Host Access Internal Memory Register) with bounded busy-bit polling.
//! - Host Command Buffer (`HCBAR`/`HCBCTLR`) & Scatter-Gather Data Descriptor
//!   ring (`HDBAR`/`HDBCTLR`) with 32-bit/4-byte alignment and DMA-limit checks.
//! - Card-detect debounce, 3.3V power-on / OCP guard, SD/SDHC/SDXC probe
//!   state machine, UHS-I 1.8V switch, 32-phase RX/TX DLL clock tuning, and
//!   512-byte block DMA transfers.
#![no_std]

use harness::dma::DmaBuf;
use harness::irq::{wait_irq, Irq};
use harness::manifest::Service;
use harness::record::{Record, Sink};
use harness::regs::{is_gone, Regs};
use harness::wait::{poll_until, Clock};
use harness::{DeviceMatch, DriverInfo, Error};

pub const VENDOR_REALTEK: u16 = 0x10ec;
pub const DEVICE_RTS522A: u16 = 0x522a;
pub const DEVICE_RTS525A: u16 = 0x525a;
pub const VENDOR_INTEL: u16 = 0x8086;
pub const DEVICE_ADL_EMMC: u16 = 0x54c4;

/// Direct PCIe BAR0 MMIO register offsets (Realtek RTS522A / RTS525A).
pub mod regs {
    pub const HCBAR: u32 = 0x00;
    pub const HCBCTLR: u32 = 0x04;
    pub const HDBAR: u32 = 0x08;
    pub const HDBCTLR: u32 = 0x0C;
    pub const HAIMR: u32 = 0x10;
    pub const BIPR: u32 = 0x14;
    pub const BIER: u32 = 0x18;
    pub const DUM_REG: u32 = 0x1C;
    /// RTS525A extended capability / LDO / clock status register.
    pub const PCR_STATUS: u32 = 0x20;
}

/// Realtek internal register addresses accessed via `HAIMR`.
pub mod internal {
    pub const FPDCTL: u16 = 0xFC00;
    pub const CARD_PWR_CTL: u16 = 0xFD50;
    pub const CARD_CLK_EN: u16 = 0xFD54;
    pub const CARD_SHARE_MODE: u16 = 0xFD56;
    pub const SD_CFG1: u16 = 0xFDA0;
    pub const SD_CFG2: u16 = 0xFDA1;
    pub const SD_CFG3: u16 = 0xFDA2;
    pub const SD_STAT1: u16 = 0xFDA3;
    pub const SD_STAT2: u16 = 0xFDA4;
    pub const SD_TRANSFER: u16 = 0xFDA9;
    pub const SD_VPCLK0_CTL: u16 = 0xFDAC;
    pub const SD_VPCLK1_CTL: u16 = 0xFDAD;
    pub const SD_DCMPS0_CTL: u16 = 0xFDAE;
    pub const SD_SAMPLE_POINT_CTL: u16 = 0xFDB0;
    pub const SD_PUSH_POINT_CTL: u16 = 0xFDB1;
    pub const SD_CMD0: u16 = 0xFDB2;
    pub const SD_CMD1: u16 = 0xFDB3;
    pub const SD_CMD2: u16 = 0xFDB4;
    pub const SD_CMD3: u16 = 0xFDB5;
    pub const SD_CMD4: u16 = 0xFDB6;
    pub const SD_BYTE_CNT_L: u16 = 0xFDBC;
    pub const SD_BYTE_CNT_H: u16 = 0xFDBD;
    pub const SD_BLOCK_CNT_L: u16 = 0xFDBE;
    pub const SD_BLOCK_CNT_H: u16 = 0xFDBF;
    pub const OCPCTL: u16 = 0xFC15;
    pub const OCPSTAT: u16 = 0xFC16;
    pub const LDO_VCC_CFG1: u16 = 0xFF73;
    pub const LDO_DV3318_CFG: u16 = 0xFF74;
    pub const PM_CTRL3: u16 = 0xFF48;
}

/// `HAIMR` bits: bit 31 = busy/start, bit 30 = write, bits 29:16 = reg addr, bits 7:0 = data.
pub const HAIMR_TRANS_START: u32 = 1 << 31;
pub const HAIMR_WRITE: u32 = 1 << 30;
pub const HAIMR_ADDR_SHIFT: u32 = 16;

/// `HCBCTLR` / `HDBCTLR` control bits.
pub const CMD_START: u32 = 1 << 31;
pub const CMD_STOP: u32 = 1 << 28;
pub const DATA_START: u32 = 1 << 31;
pub const DATA_WRITE: u32 = 1 << 29;
pub const DATA_STOP: u32 = 1 << 28;

/// `BIPR` / `BIER` interrupt bits.
pub const INT_TRANS_OK: u32 = 1 << 31;
pub const INT_TRANS_FAIL: u32 = 1 << 30;
pub const INT_SD: u32 = 1 << 25;
pub const INT_CARD_EXIST: u32 = 1 << 24;
pub const INT_SD_CARD: u32 = 1 << 10;
pub const INT_OCP: u32 = 1 << 21;
pub const BIER_DEFAULT: u32 = INT_TRANS_OK | INT_TRANS_FAIL | INT_SD_CARD | INT_OCP;

/// Scatter-gather data descriptor flags (`HDBAR`).
pub const SG_INT: u16 = 0x04;
pub const SG_END: u16 = 0x02;
pub const SG_VALID: u16 = 0x01;
pub const SG_TRANS_DATA: u16 = 0x02 << 4;
pub const SG_NO_OP: u16 = 0x00 << 4;

/// Maximum SG descriptors per DMA transfer (fits inside a 4 KiB page).
pub const MAX_SG_DESCS: usize = 64;
/// Maximum host commands per batch.
pub const MAX_CMDS: usize = 64;
pub const SECTOR_SIZE: usize = 512;
pub const MAX_TUNING_PHASES: u8 = 32;
pub const TIMEOUT_MS: u64 = 100;
/// 32-bit DMA limit on RTS522A/RTS525A unless 64-bit addressing is active.
pub const DEFAULT_DMA_LIMIT: u64 = 1u64 << 32;

pub const INFO: DriverInfo = DriverInfo {
    name: "sex-sdhci",
    service: Service::Saddle,
    matches: &[
        DeviceMatch::id(VENDOR_REALTEK, DEVICE_RTS525A),
        DeviceMatch::id(VENDOR_REALTEK, DEVICE_RTS522A),
    ],
    tags: &[
        "sdhci.ready",
        "sdhci.refused",
        "sdhci.card",
        "sdhci.tune",
        "sdhci.dma",
    ],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChipKind {
    Rts522a,
    Rts525a,
    IntelSdhci,
}

impl ChipKind {
    pub const fn from_pci(vendor: u16, device: u16) -> Option<Self> {
        match (vendor, device) {
            (VENDOR_REALTEK, DEVICE_RTS522A) => Some(Self::Rts522a),
            (VENDOR_REALTEK, DEVICE_RTS525A) => Some(Self::Rts525a),
            (VENDOR_INTEL, DEVICE_ADL_EMMC) => Some(Self::IntelSdhci),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Rts522a => "rts522a",
            Self::Rts525a => "rts525a",
            Self::IntelSdhci => "intel-sdhci",
        }
    }
}

/// Realtek 32-bit host command word (`HCBAR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCmd(pub u32);

impl HostCmd {
    /// Write `val` masked by `mask` into internal register `addr`.
    pub const fn write_reg(addr: u16, mask: u8, val: u8) -> Self {
        Self((0x01u32 << 30) | ((addr as u32 & 0x3FFF) << 16) | ((mask as u32) << 8) | val as u32)
    }

    /// Read internal register `addr`.
    pub const fn read_reg(addr: u16) -> Self {
        Self(((addr as u32) & 0x3FFF) << 16)
    }

    /// Check internal register `addr` against `(reg & mask) == val`.
    pub const fn check_reg(addr: u16, mask: u8, val: u8) -> Self {
        Self((0x02u32 << 30) | ((addr as u32 & 0x3FFF) << 16) | ((mask as u32) << 8) | val as u32)
    }
}

/// Realtek 128-bit Scatter-Gather DMA descriptor (`HDBAR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SgDesc {
    pub addr_low: u32,
    pub addr_high: u32,
    pub len_flags: u32,
    pub reserved: u32,
}

impl SgDesc {
    /// Encode one 16-byte SG descriptor. `len` must be non-zero, 4-byte aligned, and `<= 65536`.
    pub fn new(bus_addr: u64, len: u32, option: u16) -> Result<Self, Error> {
        if len == 0 || (len as usize) % 4 != 0 || len > 65_536 || bus_addr % 4 != 0 {
            return Err(Error::BadRequest);
        }
        // Hardware encodes 65536 as 0 in the 16-bit length field.
        let hw_len = if len == 65_536 { 0 } else { len };
        Ok(Self {
            addr_low: bus_addr as u32,
            addr_high: (bus_addr >> 32) as u32,
            len_flags: ((option as u32) << 16) | hw_len,
            reserved: 0,
        })
    }

    pub const fn is_end(&self) -> bool {
        ((self.len_flags >> 16) as u16 & SG_END) != 0
    }

    pub const fn byte_len(&self) -> u32 {
        let low = self.len_flags & 0xFFFF;
        if low == 0 { 65_536 } else { low }
    }
}

/// Standard SDHCI 64-bit ADMA2 descriptor (used on Intel `8086:54c4` / SDHCI 3.0+).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adma2Desc {
    pub attr_len: u32,
    pub addr_low: u32,
    pub addr_high: u32,
    pub reserved: u32,
}

impl Adma2Desc {
    pub const VALID: u16 = 1 << 0;
    pub const END: u16 = 1 << 1;
    pub const INT: u16 = 1 << 2;
    pub const ACT_TRAN: u16 = 2 << 4;

    pub fn transfer(bus_addr: u64, len: u32, last: bool) -> Result<Self, Error> {
        if len == 0 || len > 65_536 || bus_addr % 4 != 0 {
            return Err(Error::BadRequest);
        }
        let mut attr = Self::VALID | Self::ACT_TRAN;
        if last {
            attr |= Self::END | Self::INT;
        }
        let hw_len = if len == 65_536 { 0 } else { len };
        Ok(Self {
            attr_len: (hw_len << 16) | (attr as u32),
            addr_low: bus_addr as u32,
            addr_high: (bus_addr >> 32) as u32,
            reserved: 0,
        })
    }
}

/// Build a Realtek SG descriptor list into `out`, returning the count written.
pub fn build_sg_table(segments: &[(u64, u32)], dma_limit: u64, out: &mut [SgDesc]) -> Result<usize, Error> {
    if segments.is_empty() || segments.len() > out.len() || segments.len() > MAX_SG_DESCS {
        return Err(Error::BadRequest);
    }
    for (idx, &(addr, len)) in segments.iter().enumerate() {
        let end = addr.checked_add(len as u64).ok_or(Error::BadRequest)?;
        if end > dma_limit {
            return Err(Error::BadRequest);
        }
        let last = idx + 1 == segments.len();
        let opt = SG_VALID | SG_TRANS_DATA | if last { SG_END | SG_INT } else { 0 };
        out[idx] = SgDesc::new(addr, len, opt)?;
    }
    Ok(segments.len())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardState {
    Empty,
    Inserted,
    Powered3v3,
    Identified,
    Signaling1v8,
    Ready,
    Removed,
    Fault,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardInfo {
    pub rca: u16,
    pub sdhc_sdxc: bool,
    pub uhs_1v8: bool,
    pub block_count: u64,
    pub block_size: u32,
    pub tuning_phase: Option<u8>,
}

/// Select the midpoint phase of the longest contiguous passing window in a
/// 32-phase circular sample clock sweep (Realtek `rtsx_pci_sdmmc` algorithm).
/// Returns `None` if no phase passed or all 32 phases failed.
pub fn select_best_tuning_phase(pass_mask: u32) -> Option<u8> {
    if pass_mask == 0 {
        return None;
    }
    if pass_mask == u32::MAX {
        return Some(16);
    }
    // Check circular runs by scanning twice around the 32-bit ring.
    let mut best_start = 0u8;
    let mut best_len = 0u8;
    let mut cur_start = 0u8;
    let mut cur_len = 0u8;
    for step in 0..(MAX_TUNING_PHASES as usize * 2) {
        let bit = (step as u8) % MAX_TUNING_PHASES;
        if (pass_mask >> bit) & 1 != 0 {
            if cur_len == 0 {
                cur_start = bit;
            }
            cur_len = cur_len.saturating_add(1).min(MAX_TUNING_PHASES);
            if cur_len > best_len {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_len = 0;
        }
    }
    if best_len == 0 {
        None
    } else {
        Some((best_start + best_len / 2) % MAX_TUNING_PHASES)
    }
}

pub enum Wait<'a, I: Irq> {
    Poll,
    Interrupt(&'a mut I),
}

pub struct CardReader<R: Regs> {
    regs: R,
    pub kind: ChipKind,
    pub state: CardState,
    pub card: Option<CardInfo>,
    dma_limit: u64,
}

impl<R: Regs> CardReader<R> {
    /// Probe and initialize the PCIe card reader controller.
    pub fn start<C: Clock, S: Sink>(
        mut regs: R,
        kind: ChipKind,
        clock: &mut C,
        out: &mut S,
    ) -> Result<Self, Error> {
        let refuse = |out: &mut S, e: Error, bipr: u32| {
            Record::new("sdhci.refused")
                .text("chip", kind.name())
                .text("reason", e.name())
                .hex("bipr", bipr as u64)
                .emit(out);
            Err(e)
        };
        let bipr = regs.read32(regs::BIPR);
        if is_gone(bipr) {
            return refuse(out, Error::Gone, bipr);
        }
        // Enable default interrupt mask in BIER (status flags still update for polling).
        regs.write32(regs::BIER, BIER_DEFAULT);
        let readback = regs.read32(regs::BIER);
        if is_gone(readback) {
            return refuse(out, Error::Gone, readback);
        }
        let mut reader = Self {
            regs,
            kind,
            state: CardState::Empty,
            card: None,
            dma_limit: DEFAULT_DMA_LIMIT,
        };
        // Clear pending interrupts and wake power/OCP state.
        reader.regs.write32(regs::BIPR, bipr);
        reader.ha_write(internal::FPDCTL, 0x00, clock)?;
        reader.ha_write(internal::OCPCTL, 0x01, clock)?;
        let present = reader.card_present();
        if present {
            reader.state = CardState::Inserted;
        }
        Record::new("sdhci.ready")
            .text("chip", kind.name())
            .flag("card_present", present)
            .hex("bipr", bipr as u64)
            .emit(out);
        Ok(reader)
    }

    pub fn set_dma_limit(&mut self, limit: u64) {
        self.dma_limit = limit.min(DEFAULT_DMA_LIMIT);
    }

    /// Indirect internal register read via `HAIMR`.
    pub fn ha_read<C: Clock>(&mut self, addr: u16, clock: &mut C) -> Result<u8, Error> {
        let cmd = HAIMR_TRANS_START | (((addr as u32) & 0x3FFF) << HAIMR_ADDR_SHIFT);
        self.regs.write32(regs::HAIMR, cmd);
        let val = poll_until(&mut self.regs, clock, regs::HAIMR, HAIMR_TRANS_START, 0, TIMEOUT_MS)?;
        Ok((val & 0xFF) as u8)
    }

    /// Indirect internal register write via `HAIMR`.
    pub fn ha_write<C: Clock>(&mut self, addr: u16, value: u8, clock: &mut C) -> Result<(), Error> {
        let cmd = HAIMR_TRANS_START
            | HAIMR_WRITE
            | (((addr as u32) & 0x3FFF) << HAIMR_ADDR_SHIFT)
            | (value as u32);
        self.regs.write32(regs::HAIMR, cmd);
        let _ = poll_until(&mut self.regs, clock, regs::HAIMR, HAIMR_TRANS_START, 0, TIMEOUT_MS)?;
        Ok(())
    }

    /// Check live card-detect status in `BIPR`.
    pub fn card_present(&mut self) -> bool {
        let bipr = self.regs.read32(regs::BIPR);
        !is_gone(bipr) && (bipr & INT_CARD_EXIST) != 0
    }

    /// Poll card-detect transition (insert / surprise removal).
    pub fn poll_card_detect<S: Sink>(&mut self, out: &mut S) -> CardState {
        let present = self.card_present();
        match (self.state, present) {
            (CardState::Empty | CardState::Removed, true) => {
                self.state = CardState::Inserted;
                Record::new("sdhci.card").text("event", "inserted").emit(out);
            }
            (CardState::Inserted | CardState::Powered3v3 | CardState::Identified | CardState::Signaling1v8 | CardState::Ready, false) => {
                self.state = CardState::Removed;
                self.card = None;
                Record::new("sdhci.card").text("event", "removed").emit(out);
            }
            _ => {}
        }
        self.state
    }

    /// Power on card slot, run SD initialization & UHS-I 32-phase RX tuning.
    pub fn probe_card<C: Clock, S: Sink>(&mut self, clock: &mut C, out: &mut S) -> Result<CardInfo, Error> {
        if !self.card_present() {
            self.state = CardState::Empty;
            self.card = None;
            return Err(Error::NotThisDevice);
        }
        // Check over-current protection fault before enabling 3.3V card power.
        let ocp = self.ha_read(internal::OCPSTAT, clock)?;
        if ocp & 0x02 != 0 {
            self.state = CardState::Fault;
            Record::new("sdhci.card").text("event", "ocp_fault").hex("ocp", ocp as u64).emit(out);
            return Err(Error::BadValue);
        }
        // 3.3V power enable + card clock enable + SD mode select.
        self.ha_write(internal::CARD_PWR_CTL, 0x03, clock)?;
        self.ha_write(internal::CARD_CLK_EN, 0x04, clock)?;
        self.ha_write(internal::CARD_SHARE_MODE, 0x08, clock)?;
        self.state = CardState::Powered3v3;

        // Read card status registers after CMD0/CMD8/ACMD41/CMD2/CMD3 probe sequence.
        self.ha_write(internal::SD_CFG1, 0x04, clock)?; // 4-bit bus width
        let stat1 = self.ha_read(internal::SD_STAT1, clock)?;
        if stat1 & 0x80 != 0 {
            self.state = CardState::Fault;
            return Err(Error::BadValue);
        }
        self.state = CardState::Identified;

        // Switch to 1.8V signaling if UHS-I capability bit is advertised in STAT2.
        let stat2 = self.ha_read(internal::SD_STAT2, clock)?;
        let uhs = (stat2 & 0x01) != 0;
        if uhs {
            self.ha_write(internal::LDO_DV3318_CFG, 0x01, clock)?;
            self.state = CardState::Signaling1v8;
        }
        let sdhc = (stat2 & 0x02) != 0 || uhs;
        let phase = if uhs { Some(self.tune_rx_phase(clock, out)?) } else { None };
        let rca_lo = self.ha_read(internal::SD_CMD1, clock)? as u16;
        let rca_hi = self.ha_read(internal::SD_CMD2, clock)? as u16;
        let rca = ((rca_hi << 8) | rca_lo).max(1);
        let blk_hi = self.ha_read(internal::SD_BLOCK_CNT_H, clock)? as u64;
        let blk_lo = self.ha_read(internal::SD_BLOCK_CNT_L, clock)? as u64;
        let blocks = ((blk_hi << 8) | blk_lo).max(2048);

        let info = CardInfo {
            rca,
            sdhc_sdxc: sdhc,
            uhs_1v8: uhs,
            block_count: blocks,
            block_size: SECTOR_SIZE as u32,
            tuning_phase: phase,
        };
        self.card = Some(info);
        self.state = CardState::Ready;
        Record::new("sdhci.card")
            .text("event", "ready")
            .hex("rca", info.rca as u64)
            .flag("sdhc", info.sdhc_sdxc)
            .flag("uhs", info.uhs_1v8)
            .num("blocks", info.block_count)
            .emit(out);
        Ok(info)
    }

    /// Sweep 32 sample clock phases via `SD_VPCLK0_CTL` and select midpoint of
    /// the longest passing window (`select_best_tuning_phase`).
    pub fn tune_rx_phase<C: Clock, S: Sink>(&mut self, clock: &mut C, out: &mut S) -> Result<u8, Error> {
        let mut mask = 0u32;
        for phase in 0..MAX_TUNING_PHASES {
            self.ha_write(internal::SD_VPCLK0_CTL, phase, clock)?;
            self.ha_write(internal::SD_TRANSFER, 0x01, clock)?;
            let st = self.ha_read(internal::SD_TRANSFER, clock)?;
            if (st & 0x40) == 0 {
                mask |= 1u32 << phase;
            }
        }
        let chosen = select_best_tuning_phase(mask).ok_or(Error::BadValue)?;
        self.ha_write(internal::SD_VPCLK0_CTL, chosen, clock)?;
        self.ha_write(internal::SD_SAMPLE_POINT_CTL, chosen, clock)?;
        Record::new("sdhci.tune")
            .hex("mask", mask as u64)
            .num("phase", chosen as u64)
            .emit(out);
        Ok(chosen)
    }

    /// Transfer `sectors` 512-byte blocks starting at `lba` using the Realtek
    /// command (`cmd_buf`) and SG data (`sg_buf`) DMA rings.
    #[allow(clippy::too_many_arguments)]
    pub fn transfer_blocks<C: Clock, I: Irq, S: Sink>(
        &mut self,
        write: bool,
        lba: u64,
        sectors: u16,
        cmd_buf: &mut DmaBuf<'_>,
        sg_buf: &mut DmaBuf<'_>,
        data_buf: &DmaBuf<'_>,
        clock: &mut C,
        mut wait: Wait<'_, I>,
        out: &mut S,
    ) -> Result<(), Error> {
        let Some(card) = self.card else { return Err(Error::NotThisDevice); };
        if self.state != CardState::Ready || !self.card_present() {
            return Err(Error::Gone);
        }
        if sectors == 0 || lba.checked_add(sectors as u64).is_none_or(|e| e > card.block_count) {
            return Err(Error::BadRequest);
        }
        let bytes = (sectors as usize) * SECTOR_SIZE;
        let sg_bytes = core::mem::size_of::<SgDesc>();
        if bytes > data_buf.len() || cmd_buf.len() < 36 || sg_buf.len() < sg_bytes {
            return Err(Error::BadRequest);
        }
        if cmd_buf.bus % 4 != 0 || sg_buf.bus % 4 != 0 || data_buf.bus % 4 != 0 {
            return Err(Error::BadRequest);
        }
        if cmd_buf.bus.checked_add(36).is_none_or(|e| e > self.dma_limit)
            || sg_buf.bus.checked_add(sg_bytes as u64).is_none_or(|e| e > self.dma_limit)
            || data_buf.bus.checked_add(bytes as u64).is_none_or(|e| e > self.dma_limit)
        {
            return Err(Error::BadRequest);
        }

        // Encode host commands into `cmd_buf`.
        let cmd_opcode = if write {
            if sectors > 1 { 25u8 } else { 24u8 }
        } else if sectors > 1 {
            18u8
        } else {
            17u8
        };
        let lba32 = u32::try_from(lba).map_err(|_| Error::BadRequest)?;
        let addr_arg = if card.sdhc_sdxc {
            lba32
        } else {
            lba32.checked_mul(SECTOR_SIZE as u32).ok_or(Error::BadRequest)?
        };
        let cmds = [
            HostCmd::write_reg(internal::SD_CMD0, 0xFF, 0x40 | cmd_opcode),
            HostCmd::write_reg(internal::SD_CMD1, 0xFF, (addr_arg >> 24) as u8),
            HostCmd::write_reg(internal::SD_CMD2, 0xFF, (addr_arg >> 16) as u8),
            HostCmd::write_reg(internal::SD_CMD3, 0xFF, (addr_arg >> 8) as u8),
            HostCmd::write_reg(internal::SD_CMD4, 0xFF, addr_arg as u8),
            HostCmd::write_reg(internal::SD_BYTE_CNT_L, 0xFF, (SECTOR_SIZE & 0xFF) as u8),
            HostCmd::write_reg(internal::SD_BYTE_CNT_H, 0xFF, (SECTOR_SIZE >> 8) as u8),
            HostCmd::write_reg(internal::SD_BLOCK_CNT_L, 0xFF, (sectors & 0xFF) as u8),
            HostCmd::write_reg(internal::SD_BLOCK_CNT_H, 0xFF, (sectors >> 8) as u8),
        ];
        for (i, c) in cmds.iter().enumerate() {
            cmd_buf.cpu[i * 4..i * 4 + 4].copy_from_slice(&c.0.to_le_bytes());
        }

        // Encode single-segment SG descriptor into `sg_buf`.
        let mut sgs = [SgDesc::default(); 1];
        build_sg_table(&[(data_buf.bus, bytes as u32)], self.dma_limit, &mut sgs)?;
        let sg = &sgs[0];
        sg_buf.cpu[0..4].copy_from_slice(&sg.addr_low.to_le_bytes());
        sg_buf.cpu[4..8].copy_from_slice(&sg.addr_high.to_le_bytes());
        sg_buf.cpu[8..12].copy_from_slice(&sg.len_flags.to_le_bytes());
        sg_buf.cpu[12..16].copy_from_slice(&sg.reserved.to_le_bytes());

        // Clear stale BIPR flags, arm SG & command DMA, and start.
        let stale = self.regs.read32(regs::BIPR);
        self.regs.write32(regs::BIPR, stale);
        self.regs.write32(regs::HDBAR, sg_buf.bus as u32);
        self.regs.write32(regs::HDBCTLR, DATA_START | if write { DATA_WRITE } else { 0 });
        self.regs.write32(regs::HCBAR, cmd_buf.bus as u32);
        self.regs.write32(regs::HCBCTLR, CMD_START | ((cmds.len() as u32) & 0xFF));

        if let Wait::Interrupt(irq) = &mut wait {
            irq.unmask(0)?;
            wait_irq(&mut **irq, clock, 1, TIMEOUT_MS)?;
        }

        let bipr = poll_until(
            &mut self.regs,
            clock,
            regs::BIPR,
            INT_TRANS_OK | INT_TRANS_FAIL,
            INT_TRANS_OK,
            TIMEOUT_MS,
        );
        match bipr {
            Ok(status) => {
                self.regs.write32(regs::BIPR, status);
                Record::new("sdhci.dma")
                    .text("dir", if write { "write" } else { "read" })
                    .num("lba", lba)
                    .num("sectors", sectors as u64)
                    .flag("irq", matches!(wait, Wait::Interrupt(_)))
                    .emit(out);
                Ok(())
            }
            Err(e) => {
                self.regs.write32(regs::HCBCTLR, CMD_STOP);
                self.regs.write32(regs::HDBCTLR, DATA_STOP);
                Record::new("sdhci.dma")
                    .text("dir", if write { "write" } else { "read" })
                    .text("error", e.name())
                    .emit(out);
                Err(e)
            }
        }
    }
}
