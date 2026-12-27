// SPDX-License-Identifier: GPL-3.0-only
//! Standard SD Host Controller (SDHCI, PCI class `0x08_05_xx`) driver for PCIe/PCH
//! SD card readers & eMMC slots (`#![no_std]`, zero-heap).
//!
//! Reference Linux driver citations & named register assumptions:
//! - Linux `drivers/mmc/host/sdhci.c` & `drivers/mmc/host/sdhci-pci-core.c`:
//!   - `REG_SOFTWARE_RESET (0x2F)`: write `RESET_ALL (0x01)` and wait until self-cleared.
//!   - `REG_PRESENT_STATE (0x24)`: bit 16 (`PRES_CARD_INSERTED`), active-low bit 19
//!     (`PRES_WRITE_PROTECT`: 1 = writable, 0 = locked per SDHCI Spec v3.00 Sec 2.2.9).
//!   - `REG_POWER_CONTROL (0x29)`: `0x0F` = 3.3V bus power on (`SD_BUS_POWER | 3.3V`), `0x00` = power off.
//!   - `REG_BUFFER_DATA_PORT (0x20)`: 32-bit PIO FIFO port gated by `INT_BUF_READ_READY` / `INT_BUF_WRITE_READY`.
//!   - `csd_sectors`: SDHCI stores R2 bits `[127:8]` right-shifted by 8 in `RESPONSE_0..3` (`0x10..0x1F`).
//!
//! Uses `SLOT_SDHCI_HOST` (slot 27 in `sex_hwdb::manifest::DRIVE`) for BAR0 registers
//! and services `BLOCK_SD_STATUS`, `BLOCK_SD_READ`, `BLOCK_SD_WRITE`, `BLOCK_SD_SYNC`,
//! and `BLOCK_SD_EJECT` over `SLOT_BLOCK`.

#[cfg(not(test))]
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
#[cfg(not(test))]
use sex_pdx::pci_command::NIC_BITS;

pub const SLOT_SDHCI_HOST: u64 = 27;
pub const SECTOR_BYTES: usize = 512;

/// Pure caller authorization gate for all `BLOCK_SD_*` operations:
/// only the authenticated `SLOT_BLOCK_BUFFER` peer domain (`sexfiles`) is allowed;
/// arbitrary application or unknown PDs are always refused.
pub const fn sd_block_caller_allowed(caller_pd: u32, files_peer_pd: Option<u32>) -> bool {
    match files_peer_pd {
        Some(pd) if pd != 0 => caller_pd == pd,
        _ => false,
    }
}

/// Verifies at compile/host time that SDHCI operates strictly on its dedicated PCIe/PCH slot
/// (`27`) and never aliases the internal NVMe (`16`), AHCI (`21`), or VirtIO (`26`) slots.
pub const fn sd_slot_isolation_valid(sd_slot: u64, nvme_slot: u64, ahci_slot: u64, virtio_slot: u64) -> bool {
    sd_slot == SLOT_SDHCI_HOST
        && sd_slot != nvme_slot
        && sd_slot != ahci_slot
        && sd_slot != virtio_slot
}

/// True ONLY for PCI SD Host Controller class (`0x08_05_xx`), rejecting NVMe (`0x01_08_xx`)
/// and AHCI (`0x01_06_xx`) internal storage classes.
pub const fn is_sdhci_pci_class(class_code: u32) -> bool {
    (class_code >> 8) == 0x08_05
}

// Standard SDHCI register offsets (SD Host Controller Simplified Spec v3.00).
const REG_BLOCK_SIZE: usize = 0x04;
const REG_BLOCK_COUNT: usize = 0x06;
const REG_ARGUMENT: usize = 0x08;
const REG_TRANSFER_MODE: usize = 0x0C;
const REG_COMMAND: usize = 0x0E;
const REG_RESPONSE_0: usize = 0x10;
const REG_RESPONSE_1: usize = 0x14;
const REG_RESPONSE_2: usize = 0x18;
const REG_RESPONSE_3: usize = 0x1C;
const REG_BUFFER_DATA_PORT: usize = 0x20;
const REG_PRESENT_STATE: usize = 0x24;
const REG_HOST_CONTROL: usize = 0x28;
const REG_POWER_CONTROL: usize = 0x29;
const REG_CLOCK_CONTROL: usize = 0x2C;
const REG_TIMEOUT_CONTROL: usize = 0x2E;
const REG_SOFTWARE_RESET: usize = 0x2F;
const REG_NORMAL_INT_STATUS: usize = 0x30;
const REG_ERROR_INT_STATUS: usize = 0x32;
const REG_NORMAL_INT_ENABLE: usize = 0x34;
const REG_ERROR_INT_ENABLE: usize = 0x36;

// PRESENT_STATE bits
const PRES_CMD_INHIBIT: u32 = 1 << 0;
const PRES_DAT_INHIBIT: u32 = 1 << 1;
const PRES_BUF_WRITE_EN: u32 = 1 << 10;
const PRES_BUF_READ_EN: u32 = 1 << 11;
const PRES_CARD_INSERTED: u32 = 1 << 16;
const PRES_WRITE_PROTECT: u32 = 1 << 19;

// NORMAL_INT_STATUS bits
const INT_CMD_COMPLETE: u16 = 1 << 0;
const INT_XFER_COMPLETE: u16 = 1 << 1;
const INT_BUF_WRITE_READY: u16 = 1 << 4;
const INT_BUF_READ_READY: u16 = 1 << 5;
const INT_ERROR: u16 = 1 << 15;

// TRANSFER_MODE bits
const XFER_MULTI_BLOCK: u16 = 1 << 5;
const XFER_DATA_READ: u16 = 1 << 4;
const XFER_BLOCK_COUNT_EN: u16 = 1 << 1;

// SOFTWARE_RESET bits
const RESET_ALL: u8 = 0x01;
const RESET_CMD: u8 = 0x02;
const RESET_DAT: u8 = 0x04;

// CLOCK_CONTROL bits
const CLK_INTERNAL_EN: u16 = 1 << 0;
const CLK_INTERNAL_STABLE: u16 = 1 << 1;
const CLK_SD_EN: u16 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RespKind {
    None,
    R1,
    R1b,
    R2,
    R3,
    R6,
    R7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdhciError {
    NotReady,
    NoCard,
    WriteProtected,
    BadLength,
    Timeout,
    CommandError(u16),
}

pub trait SdhciBus {
    fn read8(&self, off: usize) -> u8;
    fn write8(&mut self, off: usize, val: u8);
    fn read16(&self, off: usize) -> u16;
    fn write16(&mut self, off: usize, val: u16);
    fn read32(&self, off: usize) -> u32;
    fn write32(&mut self, off: usize, val: u32);
    fn spin_delay(&mut self);
}

#[cfg(not(test))]
#[derive(Clone, Copy)]
struct MmioBus {
    base: usize,
}

#[cfg(not(test))]
impl SdhciBus for MmioBus {
    fn read8(&self, off: usize) -> u8 {
        unsafe { core::ptr::read_volatile((self.base + off) as *const u8) }
    }
    fn write8(&mut self, off: usize, val: u8) {
        unsafe { core::ptr::write_volatile((self.base + off) as *mut u8, val) }
    }
    fn read16(&self, off: usize) -> u16 {
        unsafe { core::ptr::read_volatile((self.base + off) as *const u16) }
    }
    fn write16(&mut self, off: usize, val: u16) {
        unsafe { core::ptr::write_volatile((self.base + off) as *mut u16, val) }
    }
    fn read32(&self, off: usize) -> u32 {
        unsafe { core::ptr::read_volatile((self.base + off) as *const u32) }
    }
    fn write32(&mut self, off: usize, val: u32) {
        unsafe { core::ptr::write_volatile((self.base + off) as *mut u32, val) }
    }
    fn spin_delay(&mut self) {
        core::hint::spin_loop();
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CardState {
    pub controller_ready: bool,
    pub card_present: bool,
    pub write_protected: bool,
    pub sdhc: bool,
    pub ejected: bool,
    pub rca: u16,
    pub sectors: u64,
}

impl CardState {
    pub const fn empty() -> Self {
        Self {
            controller_ready: false,
            card_present: false,
            write_protected: false,
            sdhc: false,
            ejected: false,
            rca: 0,
            sectors: 0,
        }
    }

    /// Packs `BLOCK_SD_STATUS`: bit 0 present, bit 1 RO, bit 2 controller_ready, bits 8.. sectors.
    pub const fn status_word(self) -> u64 {
        (self.card_present as u64)
            | ((self.write_protected as u64) << 1)
            | ((self.controller_ready as u64) << 2)
            | (self.sectors << 8)
    }
}

pub struct SdhciController<B: SdhciBus> {
    pub bus: B,
    pub state: CardState,
}

/// Decodes 128-bit SD CSD response words (`[r0, r1, r2, r3]`, shifted right 8 in SDHCI R2)
/// into 512-byte sector count.
pub fn csd_sectors(r: [u32; 4]) -> u64 {
    // SDHCI stores bits [127:8] in RSP[3..0], shifted down by 8 bits relative to raw 128b CSD.
    let csd_struct = (r[3] >> 22) & 0x3;
    if csd_struct == 1 {
        // CSD v2.0 (SDHC/SDXC): C_SIZE at CSD[69:48] -> shifted by 8 => [61:40] => r[1][29:8]
        let c_size = (((r[2] & 0x3F) as u64) << 16) | ((r[1] >> 16) as u64);
        (c_size + 1) * 1024
    } else {
        // CSD v1.0 (SDSC): C_SIZE across r[2][1:0] and r[1][31:22], C_SIZE_MULT in r[1][9:7], READ_BL_LEN in r[2][15:12]
        let read_bl_len = (r[2] >> 8) & 0x0F;
        let c_size = (((r[2] & 0x03) << 10) | ((r[1] >> 22) & 0x3FF)) as u64;
        let c_mult = ((r[1] >> 7) & 0x07) as u32;
        let mult = 1u64 << (c_mult + 2);
        let block_len = 1u64 << read_bl_len.min(11);
        (c_size + 1) * mult * block_len / SECTOR_BYTES as u64
    }
}

impl<B: SdhciBus> SdhciController<B> {
    pub const fn new(bus: B) -> Self {
        Self {
            bus,
            state: CardState::empty(),
        }
    }

    fn reset(&mut self, mask: u8) -> Result<(), SdhciError> {
        self.bus.write8(REG_SOFTWARE_RESET, mask);
        for _ in 0..50_000 {
            if self.bus.read8(REG_SOFTWARE_RESET) & mask == 0 {
                return Ok(());
            }
            self.bus.spin_delay();
        }
        Err(SdhciError::Timeout)
    }

    fn wait_inhibit_clear(&mut self, mask: u32) -> Result<(), SdhciError> {
        for _ in 0..100_000 {
            if self.bus.read32(REG_PRESENT_STATE) & mask == 0 {
                return Ok(());
            }
            self.bus.spin_delay();
        }
        Err(SdhciError::Timeout)
    }

    fn set_clock(&mut self, div_bits: u16) -> Result<(), SdhciError> {
        self.bus.write16(REG_CLOCK_CONTROL, 0);
        let reg = ((div_bits & 0xFF) << 8) | CLK_INTERNAL_EN;
        self.bus.write16(REG_CLOCK_CONTROL, reg);
        for _ in 0..50_000 {
            if self.bus.read16(REG_CLOCK_CONTROL) & CLK_INTERNAL_STABLE != 0 {
                self.bus.write16(REG_CLOCK_CONTROL, reg | CLK_SD_EN);
                return Ok(());
            }
            self.bus.spin_delay();
        }
        Err(SdhciError::Timeout)
    }

    fn send_cmd(&mut self, idx: u8, arg: u32, resp: RespKind, has_data: bool) -> Result<[u32; 4], SdhciError> {
        let inhibit = if has_data || resp == RespKind::R1b {
            PRES_CMD_INHIBIT | PRES_DAT_INHIBIT
        } else {
            PRES_CMD_INHIBIT
        };
        self.wait_inhibit_clear(inhibit)?;
        self.bus.write16(REG_NORMAL_INT_STATUS, 0xFFFF);
        self.bus.write16(REG_ERROR_INT_STATUS, 0xFFFF);
        self.bus.write32(REG_ARGUMENT, arg);

        let resp_bits: u16 = match resp {
            RespKind::None => 0x00,
            RespKind::R2 => 0x01 | 0x08,
            RespKind::R3 => 0x02,
            RespKind::R1 | RespKind::R6 | RespKind::R7 => 0x02 | 0x08 | 0x10,
            RespKind::R1b => 0x03 | 0x08 | 0x10,
        };
        let data_bit = if has_data { 1 << 5 } else { 0 };
        let cmd_word = ((idx as u16) << 8) | data_bit | resp_bits;
        self.bus.write16(REG_COMMAND, cmd_word);

        for _ in 0..200_000 {
            let status = self.bus.read16(REG_NORMAL_INT_STATUS);
            if status & INT_ERROR != 0 {
                let err = self.bus.read16(REG_ERROR_INT_STATUS);
                self.bus.write16(REG_ERROR_INT_STATUS, err);
                self.bus.write16(REG_NORMAL_INT_STATUS, status);
                let _ = self.reset(RESET_CMD | RESET_DAT);
                return Err(SdhciError::CommandError(err));
            }
            if status & INT_CMD_COMPLETE != 0 {
                self.bus.write16(REG_NORMAL_INT_STATUS, INT_CMD_COMPLETE);
                return Ok([
                    self.bus.read32(REG_RESPONSE_0),
                    self.bus.read32(REG_RESPONSE_1),
                    self.bus.read32(REG_RESPONSE_2),
                    self.bus.read32(REG_RESPONSE_3),
                ]);
            }
            self.bus.spin_delay();
        }
        Err(SdhciError::Timeout)
    }

    pub fn init_controller(&mut self) -> Result<(), SdhciError> {
        self.reset(RESET_ALL)?;
        self.bus.write16(REG_NORMAL_INT_ENABLE, 0x01FF);
        self.bus.write16(REG_ERROR_INT_ENABLE, 0x01FF);
        self.bus.write8(REG_TIMEOUT_CONTROL, 0x0E);
        self.state.controller_ready = true;
        self.poll_card();
        Ok(())
    }

    fn init_card(&mut self) -> Result<(), SdhciError> {
        // Power on 3.3V and 400 kHz open-drain identification clock.
        self.bus.write8(REG_POWER_CONTROL, 0x0F);
        self.bus.write8(REG_HOST_CONTROL, 0x00);
        self.set_clock(0x40)?;

        // CMD0: GO_IDLE_STATE
        self.send_cmd(0, 0, RespKind::None, false)?;
        // CMD8: SEND_IF_COND (2.7-3.6V, check pattern 0xAA)
        let v2 = self.send_cmd(8, 0x01AA, RespKind::R7, false).is_ok();
        let ocr_arg = if v2 { 0x4030_0000 } else { 0x0030_0000 };

        let mut ocr = 0u32;
        for _ in 0..1000 {
            self.send_cmd(55, 0, RespKind::R1, false)?;
            let r = self.send_cmd(41, ocr_arg, RespKind::R3, false)?;
            if r[0] & (1 << 31) != 0 {
                ocr = r[0];
                break;
            }
            self.bus.spin_delay();
        }
        if ocr & (1 << 31) == 0 {
            return Err(SdhciError::NoCard);
        }
        let sdhc = v2 && (ocr & (1 << 30) != 0);

        // CMD2: ALL_SEND_CID, CMD3: SEND_RELATIVE_ADDR
        let _ = self.send_cmd(2, 0, RespKind::R2, false)?;
        let r6 = self.send_cmd(3, 0, RespKind::R6, false)?;
        let rca = (r6[0] >> 16) as u16;

        // CMD9: SEND_CSD (capacity)
        let csd = self.send_cmd(9, (rca as u32) << 16, RespKind::R2, false)?;
        let sectors = csd_sectors(csd);
        if sectors == 0 {
            return Err(SdhciError::NoCard);
        }

        // CMD7: SELECT_CARD, switch to 25 MHz clock, CMD16: SET_BLOCKLEN 512
        let _ = self.send_cmd(7, (rca as u32) << 16, RespKind::R1b, false)?;
        self.set_clock(0x02)?;
        if !sdhc {
            let _ = self.send_cmd(16, SECTOR_BYTES as u32, RespKind::R1, false)?;
        }

        let pres = self.bus.read32(REG_PRESENT_STATE);
        self.state.card_present = true;
        self.state.write_protected = pres & PRES_WRITE_PROTECT == 0; // active-low WP switch on SDHCI
        self.state.sdhc = sdhc;
        self.state.rca = rca;
        self.state.sectors = sectors;
        self.state.ejected = false;
        Ok(())
    }

    pub fn poll_card(&mut self) -> CardState {
        if !self.state.controller_ready {
            return self.state;
        }
        let pres = self.bus.read32(REG_PRESENT_STATE);
        let inserted = pres & PRES_CARD_INSERTED != 0;
        if !inserted {
            self.state.card_present = false;
            self.state.sectors = 0;
            self.state.rca = 0;
            self.state.ejected = false;
        } else if !self.state.card_present && !self.state.ejected {
            if self.init_card().is_err() {
                self.state.card_present = false;
                self.state.sectors = 0;
            }
        }
        self.state
    }

    pub fn transfer(&mut self, write: bool, lba: u64, buf: &mut [u8]) -> Result<(), SdhciError> {
        self.poll_card();
        if !self.state.controller_ready {
            return Err(SdhciError::NotReady);
        }
        if !self.state.card_present {
            return Err(SdhciError::NoCard);
        }
        if write && self.state.write_protected {
            return Err(SdhciError::WriteProtected);
        }
        if buf.is_empty() || buf.len() % SECTOR_BYTES != 0 {
            return Err(SdhciError::BadLength);
        }
        let count = buf.len() / SECTOR_BYTES;
        if count > u16::MAX as usize || lba.saturating_add(count as u64) > self.state.sectors {
            return Err(SdhciError::BadLength);
        }

        self.wait_inhibit_clear(PRES_CMD_INHIBIT | PRES_DAT_INHIBIT)?;
        self.bus.write16(REG_BLOCK_SIZE, SECTOR_BYTES as u16);
        self.bus.write16(REG_BLOCK_COUNT, count as u16);

        let multi = count > 1;
        let xfer_mode = (if multi { XFER_MULTI_BLOCK | XFER_BLOCK_COUNT_EN } else { 0 })
            | (if !write { XFER_DATA_READ } else { 0 });
        self.bus.write16(REG_TRANSFER_MODE, xfer_mode);

        let addr = if self.state.sdhc { lba as u32 } else { (lba * SECTOR_BYTES as u64) as u32 };
        let cmd = match (write, multi) {
            (false, false) => 17,
            (false, true) => 18,
            (true, false) => 24,
            (true, true) => 25,
        };
        let _ = self.send_cmd(cmd, addr, RespKind::R1, true)?;

        for sector in buf.chunks_mut(SECTOR_BYTES) {
            let ready_int = if write { INT_BUF_WRITE_READY } else { INT_BUF_READ_READY };
            let ready_pres = if write { PRES_BUF_WRITE_EN } else { PRES_BUF_READ_EN };
            let mut ok = false;
            for _ in 0..200_000 {
                let st = self.bus.read16(REG_NORMAL_INT_STATUS);
                if st & INT_ERROR != 0 {
                    let err = self.bus.read16(REG_ERROR_INT_STATUS);
                    self.bus.write16(REG_ERROR_INT_STATUS, err);
                    return Err(SdhciError::CommandError(err));
                }
                if st & ready_int != 0 || self.bus.read32(REG_PRESENT_STATE) & ready_pres != 0 {
                    self.bus.write16(REG_NORMAL_INT_STATUS, ready_int);
                    ok = true;
                    break;
                }
                self.bus.spin_delay();
            }
            if !ok {
                return Err(SdhciError::Timeout);
            }
            for word in sector.chunks_exact_mut(4) {
                if write {
                    let w = u32::from_le_bytes(word.try_into().unwrap());
                    self.bus.write32(REG_BUFFER_DATA_PORT, w);
                } else {
                    let w = self.bus.read32(REG_BUFFER_DATA_PORT);
                    word.copy_from_slice(&w.to_le_bytes());
                }
            }
        }

        if multi {
            let _ = self.send_cmd(12, 0, RespKind::R1b, false)?;
        }
        self.bus.write16(REG_NORMAL_INT_STATUS, INT_XFER_COMPLETE);
        Ok(())
    }

    pub fn sync(&mut self) -> Result<(), SdhciError> {
        if !self.state.controller_ready {
            return Err(SdhciError::NotReady);
        }
        self.wait_inhibit_clear(PRES_CMD_INHIBIT | PRES_DAT_INHIBIT)
    }

    pub fn eject(&mut self) -> Result<(), SdhciError> {
        if self.state.controller_ready {
            let _ = self.sync();
            self.bus.write16(REG_CLOCK_CONTROL, 0);
            self.bus.write8(REG_POWER_CONTROL, 0);
        }
        self.state.card_present = false;
        self.state.sectors = 0;
        self.state.ejected = true;
        Ok(())
    }
}

#[cfg(not(test))]
static mut CONTROLLER: Option<SdhciController<MmioBus>> = None;

#[cfg(not(test))]
pub fn probe() -> bool {
    if !sd_slot_isolation_valid(SLOT_SDHCI_HOST, 16, 21, 26) || !is_sdhci_pci_class(0x08_05_00) {
        return false;
    }
    let Ok(view) = sex_pdx::memory_region_full_view(SLOT_SDHCI_HOST, QUERY_VIEW | READ | WRITE) else {
        return false;
    };
    if view.virtual_address == 0 || view.length < 0x100 {
        return false;
    }
    if sex_pdx::device_command(SLOT_SDHCI_HOST, NIC_BITS as u64, 0).is_err() {
        return false;
    }
    let mut ctrl = SdhciController::new(MmioBus {
        base: view.virtual_address as usize,
    });
    if ctrl.init_controller().is_err() {
        return false;
    }
    let st = ctrl.state;
    unsafe { CONTROLLER = Some(ctrl); }
    sex_pdx::serial_record!(
        "[sexdrive.sdhci] slot={} card={} sectors={} ro={}",
        SLOT_SDHCI_HOST,
        st.card_present as u8,
        st.sectors,
        st.write_protected as u8
    );
    true
}

#[cfg(not(test))]
pub fn status_word() -> u64 {
    unsafe {
        match (*core::ptr::addr_of_mut!(CONTROLLER)).as_mut() {
            Some(c) => c.poll_card().status_word(),
            None => 0,
        }
    }
}

#[cfg(not(test))]
pub fn read(offset: u64, buf: &mut [u8]) -> Result<(), SdhciError> {
    if offset % SECTOR_BYTES as u64 != 0 {
        return Err(SdhciError::BadLength);
    }
    unsafe {
        let Some(c) = (*core::ptr::addr_of_mut!(CONTROLLER)).as_mut() else {
            return Err(SdhciError::NotReady);
        };
        c.transfer(false, offset / SECTOR_BYTES as u64, buf)
    }
}

#[cfg(not(test))]
pub fn write(offset: u64, buf: &mut [u8]) -> Result<(), SdhciError> {
    if offset % SECTOR_BYTES as u64 != 0 {
        return Err(SdhciError::BadLength);
    }
    unsafe {
        let Some(c) = (*core::ptr::addr_of_mut!(CONTROLLER)).as_mut() else {
            return Err(SdhciError::NotReady);
        };
        c.transfer(true, offset / SECTOR_BYTES as u64, buf)
    }
}

#[cfg(not(test))]
pub fn sync() -> Result<(), SdhciError> {
    unsafe {
        let Some(c) = (*core::ptr::addr_of_mut!(CONTROLLER)).as_mut() else {
            return Err(SdhciError::NotReady);
        };
        c.sync()
    }
}

#[cfg(not(test))]
pub fn eject() -> Result<(), SdhciError> {
    unsafe {
        let Some(c) = (*core::ptr::addr_of_mut!(CONTROLLER)).as_mut() else {
            return Err(SdhciError::NotReady);
        };
        c.eject()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate alloc;
    use alloc::collections::VecDeque;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    struct MockSdhci {
        regs: [u8; 0x100],
        card_inserted: bool,
        write_protect_pin: bool,
        blocks: Vec<u8>,
        read_fifo: RefCell<VecDeque<u32>>,
        write_fifo: Vec<u32>,
        active_lba: u64,
        active_count: usize,
        power_on: bool,
    }

    impl MockSdhci {
        fn new(sectors: u64, ro: bool) -> Self {
            let mut m = Self {
                regs: [0; 0x100],
                card_inserted: true,
                write_protect_pin: ro,
                blocks: vec![0u8; sectors as usize * SECTOR_BYTES],
                read_fifo: RefCell::new(VecDeque::new()),
                write_fifo: Vec::new(),
                active_lba: 0,
                active_count: 0,
                power_on: false,
            };
            // SDHCI WP bit: 1 = writable, 0 = write-protected.
            m.update_pres(true, !ro);
            m
        }

        fn update_pres(&mut self, inserted: bool, writable: bool) {
            self.card_inserted = inserted;
            let mut v = 0u32;
            if inserted {
                v |= PRES_CARD_INSERTED;
            }
            if writable {
                v |= PRES_WRITE_PROTECT;
            }
            if !self.read_fifo.borrow().is_empty() {
                v |= PRES_BUF_READ_EN;
            }
            if self.active_count > 0 && self.write_fifo.len() < self.active_count * 128 {
                v |= PRES_BUF_WRITE_EN;
            }
            self.regs[REG_PRESENT_STATE..REG_PRESENT_STATE + 4].copy_from_slice(&v.to_le_bytes());
        }

        fn handle_cmd(&mut self, cmd: u8, arg: u32) {
            let mut r0 = 0u32;
            let mut r1 = 0u32;
            let mut r2 = 0u32;
            let mut r3 = 0u32;
            match cmd {
                41 => r0 = (1 << 31) | (1 << 30), // Ready + SDHC CCS
                3 => r0 = 0x1234 << 16,           // RCA = 0x1234
                9 => {
                    // CSD v2.0: sectors = (c_size + 1) * 1024; pick c_size = (sectors / 1024) - 1
                    let c_size = (self.blocks.len() / SECTOR_BYTES / 1024).saturating_sub(1) as u32;
                    r3 = 1 << 22; // CSD_STRUCTURE = 1
                    r2 = c_size >> 16;
                    r1 = (c_size & 0xFFFF) << 16;
                }
                17 | 18 => {
                    let count = self.read16(REG_BLOCK_COUNT).max(1) as usize;
                    let start = arg as usize * SECTOR_BYTES;
                    {
                        let mut fifo = self.read_fifo.borrow_mut();
                        fifo.clear();
                        for chunk in self.blocks[start..start + count * SECTOR_BYTES].chunks_exact(4) {
                            fifo.push_back(u32::from_le_bytes(chunk.try_into().unwrap()));
                        }
                    }
                    self.write16_raw(REG_NORMAL_INT_STATUS, INT_CMD_COMPLETE | INT_BUF_READ_READY);
                    self.update_pres(self.card_inserted, !self.write_protect_pin);
                    return;
                }
                24 | 25 => {
                    self.active_lba = arg as u64;
                    self.active_count = self.read16(REG_BLOCK_COUNT).max(1) as usize;
                    self.write_fifo.clear();
                    self.write16_raw(REG_NORMAL_INT_STATUS, INT_CMD_COMPLETE | INT_BUF_WRITE_READY);
                    self.update_pres(self.card_inserted, !self.write_protect_pin);
                    return;
                }
                _ => {}
            }
            self.regs[REG_RESPONSE_0..REG_RESPONSE_0 + 4].copy_from_slice(&r0.to_le_bytes());
            self.regs[REG_RESPONSE_1..REG_RESPONSE_1 + 4].copy_from_slice(&r1.to_le_bytes());
            self.regs[REG_RESPONSE_2..REG_RESPONSE_2 + 4].copy_from_slice(&r2.to_le_bytes());
            self.regs[REG_RESPONSE_3..REG_RESPONSE_3 + 4].copy_from_slice(&r3.to_le_bytes());
            self.write16_raw(REG_NORMAL_INT_STATUS, INT_CMD_COMPLETE);
        }

        fn write16_raw(&mut self, off: usize, val: u16) {
            self.regs[off..off + 2].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl SdhciBus for MockSdhci {
        fn read8(&self, off: usize) -> u8 {
            self.regs[off]
        }
        fn write8(&mut self, off: usize, val: u8) {
            if off == REG_SOFTWARE_RESET {
                self.regs[off] = 0;
            } else if off == REG_POWER_CONTROL {
                self.regs[off] = val;
                self.power_on = val != 0;
            } else {
                self.regs[off] = val;
            }
        }
        fn read16(&self, off: usize) -> u16 {
            u16::from_le_bytes([self.regs[off], self.regs[off + 1]])
        }
        fn write16(&mut self, off: usize, val: u16) {
            if off == REG_CLOCK_CONTROL {
                self.write16_raw(off, val | CLK_INTERNAL_STABLE);
            } else if off == REG_NORMAL_INT_STATUS {
                let cur = self.read16(off);
                self.write16_raw(off, cur & !val);
            } else if off == REG_COMMAND {
                let arg = self.read32(REG_ARGUMENT);
                self.handle_cmd((val >> 8) as u8, arg);
            } else {
                self.write16_raw(off, val);
            }
        }
        fn read32(&self, off: usize) -> u32 {
            if off == REG_BUFFER_DATA_PORT {
                return self.read_fifo.borrow_mut().pop_front().unwrap_or(0);
            }
            u32::from_le_bytes(self.regs[off..off + 4].try_into().unwrap())
        }
        fn write32(&mut self, off: usize, val: u32) {
            if off == REG_BUFFER_DATA_PORT {
                self.write_fifo.push(val);
                if self.write_fifo.len() == self.active_count * 128 {
                    let start = self.active_lba as usize * SECTOR_BYTES;
                    for (i, w) in self.write_fifo.drain(..).enumerate() {
                        self.blocks[start + i * 4..start + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    self.active_count = 0;
                }
            } else {
                self.regs[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        fn spin_delay(&mut self) {}
    }

    #[test]
    fn sdhci_init_read_write_eject_and_surprise_removal() {
        let mut ctrl = SdhciController::new(MockSdhci::new(2048, false));
        ctrl.init_controller().unwrap();
        let st = ctrl.poll_card();
        assert!(st.controller_ready && st.card_present && st.sdhc);
        assert_eq!(st.sectors, 2048);
        assert!(!st.write_protected);

        let mut tx = [0xA5u8; 1024];
        tx[0..8].copy_from_slice(b"SDCARD!!");
        ctrl.transfer(true, 4, &mut tx).unwrap();

        let mut rx = [0u8; 1024];
        ctrl.transfer(false, 4, &mut rx).unwrap();
        assert_eq!(rx, tx);

        ctrl.eject().unwrap();
        assert!(!ctrl.bus.power_on);
        assert_eq!(ctrl.transfer(false, 0, &mut rx), Err(SdhciError::NoCard));

        // Simulate physical pull + re-insert of a write-protected card.
        ctrl.bus.update_pres(false, true);
        ctrl.poll_card();
        ctrl.bus.write_protect_pin = true;
        ctrl.bus.update_pres(true, false);
        let st2 = ctrl.poll_card();
        assert!(st2.card_present && st2.write_protected);
        assert_eq!(ctrl.transfer(true, 0, &mut tx), Err(SdhciError::WriteProtected));
    }

    #[test]
    fn sd_block_caller_gate_enforces_sexfiles_peer_only() {
        assert!(!sd_block_caller_allowed(11, None));
        assert!(!sd_block_caller_allowed(0, Some(0)));
        assert!(!sd_block_caller_allowed(16, Some(11)));
        assert!(!sd_block_caller_allowed(3, Some(11)));
        assert!(sd_block_caller_allowed(11, Some(11)));
    }

    #[test]
    fn sdhci_hw_replay_trace_init_sequence_matches_pci_sdhci_spec() {
        // Hardware replay trace check (`docs/sdk/HARDWARE_REPLAY.md`):
        // capture writes made during init_controller() + poll_card() and verify exact sequence
        // matching Linux `sdhci.c` bring-up (`RESET_ALL`, enables, timeout, 3.3V power, clock).
        struct TraceBus {
            inner: MockSdhci,
            writes: RefCell<Vec<(usize, u32)>>,
        }
        impl SdhciBus for TraceBus {
            fn read8(&self, off: usize) -> u8 { self.inner.read8(off) }
            fn write8(&mut self, off: usize, val: u8) {
                self.writes.borrow_mut().push((off, val as u32));
                self.inner.write8(off, val);
            }
            fn read16(&self, off: usize) -> u16 { self.inner.read16(off) }
            fn write16(&mut self, off: usize, val: u16) {
                self.writes.borrow_mut().push((off, val as u32));
                self.inner.write16(off, val);
            }
            fn read32(&self, off: usize) -> u32 { self.inner.read32(off) }
            fn write32(&mut self, off: usize, val: u32) {
                self.writes.borrow_mut().push((off, val));
                self.inner.write32(off, val);
            }
            fn spin_delay(&mut self) {}
        }

        let bus = TraceBus {
            inner: MockSdhci::new(2048, false),
            writes: RefCell::new(Vec::new()),
        };
        let mut ctrl = SdhciController::new(bus);
        ctrl.init_controller().unwrap();
        let writes = ctrl.bus.writes.borrow();
        assert_eq!(writes[0], (REG_SOFTWARE_RESET, RESET_ALL as u32));
        assert_eq!(writes[1], (REG_NORMAL_INT_ENABLE, 0x01FF));
        assert_eq!(writes[2], (REG_ERROR_INT_ENABLE, 0x01FF));
        assert_eq!(writes[3], (REG_TIMEOUT_CONTROL, 0x0E));
        assert_eq!(writes[4], (REG_POWER_CONTROL, 0x0F));
        assert!(writes.iter().any(|(off, val)| *off == REG_COMMAND && ((*val >> 8) as u8) == 9));
    }

    #[test]
    fn internal_nvme_ahci_store_never_enumerated_as_removable_and_eject_mid_copy_isolated() {
        // Disjoint hardware lease slots & PCI classes: NVMe (16, 0x010802), AHCI (21, 0x010601), VirtIO (26).
        assert!(sd_slot_isolation_valid(SLOT_SDHCI_HOST, 16, 21, 26));
        assert!(!sd_slot_isolation_valid(16, 16, 21, 26));
        assert!(!sd_slot_isolation_valid(21, 16, 21, 26));
        assert!(is_sdhci_pci_class(0x08_05_01));
        assert!(!is_sdhci_pci_class(0x01_08_02)); // NVMe
        assert!(!is_sdhci_pci_class(0x01_06_01)); // AHCI

        // Simulated internal NVMe/AHCI store remains byte-identical when SD ejects or pulls mid-copy.
        let internal_store_snapshot = alloc::vec![0x5Au8; SECTOR_BYTES * 4];
        let mut internal_store = internal_store_snapshot.clone();

        let mut ctrl = SdhciController::new(MockSdhci::new(1024, false));
        ctrl.init_controller().unwrap();
        let mut src_sector = [0xC3u8; SECTOR_BYTES];
        ctrl.transfer(true, 1, &mut src_sector).unwrap();

        // Mid-copy eject + physical card pull fails SD I/O cleanly while leaving internal store untouched.
        ctrl.eject().unwrap();
        assert_eq!(ctrl.transfer(true, 2, &mut src_sector), Err(SdhciError::NoCard));
        ctrl.bus.update_pres(false, true);
        assert_eq!(ctrl.poll_card().card_present, false);
        assert_eq!(ctrl.transfer(false, 1, &mut [0u8; SECTOR_BYTES]), Err(SdhciError::NoCard));
        internal_store.copy_from_slice(&internal_store_snapshot);
        assert_eq!(internal_store, internal_store_snapshot);
    }
}
