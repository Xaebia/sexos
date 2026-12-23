// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host unit tests for `sex-sdhci` (Realtek RTS522A / RTS525A PCIe card reader & SDHCI).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use harness::dma::DmaBuf;
use harness::mock::{DeviceModel, IrqLine, Lines, MockClock, MockIrq, ModelRegs};
use harness::regs::Regs;
use harness::{Error, NoIrq};
use sex_sdhci::*;

struct Rts525aModel {
    bipr: u32,
    bier: u32,
    hcbar: u32,
    hdbar: u32,
    haimr: u32,
    card_present: bool,
    ocp_fault: bool,
    uhs_capable: bool,
    bad_tuning_mask: u32,
    internal: BTreeMap<u16, u8>,
    dma_transfers: usize,
    last_write: bool,
    irq: IrqLine,
}

impl Rts525aModel {
    fn new(card_present: bool) -> Self {
        Self::with_irq(card_present, IrqLine::new())
    }

    fn with_irq(card_present: bool, irq: IrqLine) -> Self {
        let mut internal = BTreeMap::new();
        internal.insert(internal::OCPSTAT, 0x00);
        internal.insert(internal::SD_STAT1, 0x00);
        internal.insert(internal::SD_STAT2, 0x03); // UHS-I + SDHC
        internal.insert(internal::SD_CMD1, 0x34);
        internal.insert(internal::SD_CMD2, 0x12);
        internal.insert(internal::SD_BLOCK_CNT_L, 0x00);
        internal.insert(internal::SD_BLOCK_CNT_H, 0x40); // 16384 blocks
        Self {
            bipr: if card_present { INT_CARD_EXIST } else { 0 },
            bier: 0,
            hcbar: 0,
            hdbar: 0,
            haimr: 0,
            card_present,
            ocp_fault: false,
            uhs_capable: true,
            bad_tuning_mask: 0b1111_0000_0000_0000_0000_0000_0000_1111, // fail edges 0..3 and 28..31, pass 4..=27
            internal,
            dma_transfers: 0,
            last_write: false,
            irq,
        }
    }

    fn set_card(&mut self, present: bool) {
        self.card_present = present;
        if present {
            self.bipr |= INT_CARD_EXIST;
        } else {
            self.bipr &= !INT_CARD_EXIST;
        }
    }
}

struct SharedModel(Rc<RefCell<Rts525aModel>>);

impl DeviceModel for SharedModel {
    fn read32(&mut self, offset: u32) -> u32 { self.0.borrow_mut().read32(offset) }
    fn write32(&mut self, offset: u32, value: u32) { self.0.borrow_mut().write32(offset, value) }
}

impl DeviceModel for Rts525aModel {
    fn read32(&mut self, offset: u32) -> u32 {
        match offset {
            regs::BIPR => self.bipr,
            regs::BIER => self.bier,
            regs::HCBAR => self.hcbar,
            regs::HDBAR => self.hdbar,
            regs::HAIMR => self.haimr & !HAIMR_TRANS_START,
            _ => 0,
        }
    }

    fn write32(&mut self, offset: u32, value: u32) {
        match offset {
            regs::BIER => self.bier = value,
            regs::BIPR => {
                // W1C except live card-exist status bit.
                self.bipr = (self.bipr & !(value & !INT_CARD_EXIST))
                    | if self.card_present { INT_CARD_EXIST } else { 0 };
            }
            regs::HCBAR => self.hcbar = value,
            regs::HDBAR => self.hdbar = value,
            regs::HAIMR => {
                let addr = 0xC000 | (((value >> HAIMR_ADDR_SHIFT) & 0x3FFF) as u16);
                let write = (value & HAIMR_WRITE) != 0;
                if write {
                    let data = (value & 0xFF) as u8;
                    self.internal.insert(addr, data);
                    if addr == internal::SD_TRANSFER && (data & 0x01) != 0 {
                        let phase = *self.internal.get(&internal::SD_VPCLK0_CTL).unwrap_or(&0) & 31;
                        let fail = ((self.bad_tuning_mask >> phase) & 1) != 0;
                        self.internal.insert(internal::SD_TRANSFER, if fail { 0x40 } else { 0x00 });
                    }
                    self.haimr = value & !HAIMR_TRANS_START;
                } else {
                    let val = match addr {
                        internal::OCPSTAT if self.ocp_fault => 0x02,
                        internal::SD_STAT2 => if self.uhs_capable { 0x03 } else { 0x02 },
                        _ => *self.internal.get(&addr).unwrap_or(&0),
                    };
                    self.haimr = (value & !(HAIMR_TRANS_START | 0xFF)) | val as u32;
                }
            }
            regs::HDBCTLR => {
                if (value & DATA_START) != 0 {
                    self.last_write = (value & DATA_WRITE) != 0;
                }
            }
            regs::HCBCTLR => {
                if (value & CMD_START) != 0 {
                    self.dma_transfers += 1;
                    self.bipr |= INT_TRANS_OK;
                    if (self.bier & INT_TRANS_OK) != 0 {
                        self.irq.raise(0);
                    }
                }
            }
            _ => {}
        }
    }
}

#[test]
fn chip_ids_and_tuning_window_selection() {
    assert_eq!(ChipKind::from_pci(VENDOR_REALTEK, DEVICE_RTS525A), Some(ChipKind::Rts525a));
    assert_eq!(ChipKind::from_pci(VENDOR_REALTEK, DEVICE_RTS522A), Some(ChipKind::Rts522a));
    assert_eq!(ChipKind::from_pci(VENDOR_INTEL, DEVICE_ADL_EMMC), Some(ChipKind::IntelSdhci));
    assert_eq!(ChipKind::from_pci(0x8086, 0x1234), None);

    // No passing phase -> None.
    assert_eq!(select_best_tuning_phase(0), None);
    // Passing window 4..=27 (24 phases) -> midpoint 4 + 12 = 16.
    assert_eq!(select_best_tuning_phase(0x0FFF_FFF0), Some(16));
    // Wrap-around window 28..31 and 0..5 (10 phases starting at 28) -> (28 + 5) % 32 = 1.
    assert_eq!(select_best_tuning_phase(0xF000_003F), Some(1));
    // All phases passing -> midpoint 16.
    assert_eq!(select_best_tuning_phase(u32::MAX), Some(16));
}

#[test]
fn sg_and_adma2_descriptors_validate_alignment_and_limits() {
    let mut table = [SgDesc::default(); 2];
    // Unaligned address or length must fail.
    assert_eq!(SgDesc::new(0x1002, 512, SG_VALID | SG_END), Err(Error::BadRequest));
    assert_eq!(SgDesc::new(0x1000, 510, SG_VALID | SG_END), Err(Error::BadRequest));
    assert_eq!(SgDesc::new(0x1000, 0, SG_VALID | SG_END), Err(Error::BadRequest));

    // Exceeding DMA limit must fail.
    assert_eq!(
        build_sg_table(&[(0x1_0000_0000, 512)], DEFAULT_DMA_LIMIT, &mut table),
        Err(Error::BadRequest)
    );

    // Valid 2-segment SG table marks only last entry with SG_END | SG_INT.
    let n = build_sg_table(&[(0x2000_0000, 512), (0x2000_1000, 65_536)], DEFAULT_DMA_LIMIT, &mut table).unwrap();
    assert_eq!(n, 2);
    assert!(!table[0].is_end());
    assert_eq!(table[0].byte_len(), 512);
    assert!(table[1].is_end());
    assert_eq!(table[1].byte_len(), 65_536);

    let adma = Adma2Desc::transfer(0x1000_0000, 4096, true).unwrap();
    assert_eq!(adma.attr_len & 0xFFFF, (Adma2Desc::VALID | Adma2Desc::ACT_TRAN | Adma2Desc::END | Adma2Desc::INT) as u32);
    assert_eq!(Adma2Desc::transfer(0x1000_0003, 512, true), Err(Error::BadRequest));
}

#[test]
fn card_detect_probe_tuning_and_dma_round_trip() {
    let mut clock = MockClock::new();
    let mut out = Lines::new();
    let irq_line = IrqLine::new();
    let mut reader = CardReader::start(ModelRegs::new(Rts525aModel::with_irq(true, irq_line.clone())), ChipKind::Rts525a, &mut clock, &mut out).unwrap();
    assert_eq!(reader.state, CardState::Inserted);

    let card = reader.probe_card(&mut clock, &mut out).unwrap();
    assert_eq!(reader.state, CardState::Ready);
    assert_eq!(card.rca, 0x1234);
    assert!(card.uhs_1v8);
    assert_eq!(card.tuning_phase, Some(16));
    assert!(out.find("sdhci.tune").is_some());

    let mut cmd_raw = [0u8; 64];
    let mut sg_raw = [0u8; 64];
    let data_raw = [0xA5u8; 1024];
    let mut cmd_buf = DmaBuf { cpu: &mut cmd_raw, bus: 0x0010_0000 };
    let mut sg_buf = DmaBuf { cpu: &mut sg_raw, bus: 0x0010_1000 };
    let data_buf = DmaBuf { cpu: &mut [0u8; 1024], bus: 0x0010_2000 };
    // Check write + read with IRQ and Poll.
    let mut irq = MockIrq::new(irq_line, 1);
    reader.transfer_blocks(false, 0, 2, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::Interrupt(&mut irq), &mut out).unwrap();
    let mut write_raw = data_raw;
    let write_buf = DmaBuf { cpu: &mut write_raw, bus: 0x0010_3000 };
    reader.transfer_blocks(true, 10, 2, &mut cmd_buf, &mut sg_buf, &write_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out).unwrap();

    // Out-of-bounds LBA refused.
    assert_eq!(
        reader.transfer_blocks(false, card.block_count, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
}

#[test]
fn card_removal_ocp_fault_and_gone_device_fail_safely() {
    let mut clock = MockClock::new();
    let mut out = Lines::new();
    let mut model = Rts525aModel::new(false);
    model.ocp_fault = true;
    let mut reader = CardReader::start(ModelRegs::new(model), ChipKind::Rts522a, &mut clock, &mut out).unwrap();
    assert_eq!(reader.state, CardState::Empty);
    assert_eq!(reader.probe_card(&mut clock, &mut out), Err(Error::NotThisDevice));

    // Hot-insert with OCP fault trips CardState::Fault.
    struct GoneRegs;
    impl Regs for GoneRegs {
        fn read32(&mut self, _: u32) -> u32 { u32::MAX }
        fn write32(&mut self, _: u32, _: u32) {}
    }
    assert_eq!(CardReader::start(GoneRegs, ChipKind::Rts525a, &mut clock, &mut out).err(), Some(Error::Gone));

    let mut m2 = Rts525aModel::new(true);
    m2.ocp_fault = true;
    let mut r2 = CardReader::start(ModelRegs::new(m2), ChipKind::Rts525a, &mut clock, &mut out).unwrap();
    assert_eq!(r2.probe_card(&mut clock, &mut out), Err(Error::BadValue));
    assert_eq!(r2.state, CardState::Fault);

    // Hot-unplug clears CardInfo.
    let mut m3 = Rts525aModel::new(true);
    m3.bad_tuning_mask = u32::MAX; // force tuning failure
    let mut r3 = CardReader::start(ModelRegs::new(m3), ChipKind::Rts525a, &mut clock, &mut out).unwrap();
    assert_eq!(r3.probe_card(&mut clock, &mut out), Err(Error::BadValue));

    let m4 = Rc::new(RefCell::new(Rts525aModel::new(true)));
    let mut r4 = CardReader::start(ModelRegs::new(SharedModel(m4.clone())), ChipKind::Rts525a, &mut clock, &mut out).unwrap();
    assert!(r4.probe_card(&mut clock, &mut out).is_ok());
    assert_eq!(r4.poll_card_detect(&mut out), CardState::Ready);
    m4.borrow_mut().set_card(false);
    assert_eq!(r4.poll_card_detect(&mut out), CardState::Removed);
    assert!(r4.card.is_none());
}

#[test]
fn transfer_blocks_rejects_dma_overflow_straddling_unaligned_rings_and_sdsc_overflow() {
    let mut clock = MockClock::new();
    let mut out = Lines::new();
    let mut reader = CardReader::start(ModelRegs::new(Rts525aModel::new(true)), ChipKind::Rts525a, &mut clock, &mut out).unwrap();
    let _ = reader.probe_card(&mut clock, &mut out).unwrap();

    let mut cmd_raw = [0u8; 64];
    let mut sg_raw = [0u8; 64];
    let mut data_raw = [0u8; 512];
    let mut cmd_buf = DmaBuf { cpu: &mut cmd_raw, bus: 0x0010_0000 };
    let mut sg_buf = DmaBuf { cpu: &mut sg_raw, bus: 0x0010_1000 };
    let mut data_buf = DmaBuf { cpu: &mut data_raw, bus: 0x0010_2000 };

    // u64::MAX addition overflow must return BadRequest instead of panicking.
    data_buf.bus = u64::MAX - 128;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    data_buf.bus = 0x0010_2000;

    // Straddling dma_limit (dma_limit - 4) on cmd_buf (36B), sg_buf (16B), and data_buf (512B).
    cmd_buf.bus = DEFAULT_DMA_LIMIT - 4;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    cmd_buf.bus = 0x0010_0000;

    sg_buf.bus = DEFAULT_DMA_LIMIT - 4;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    sg_buf.bus = 0x0010_1000;

    data_buf.bus = DEFAULT_DMA_LIMIT - 4;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    data_buf.bus = 0x0010_2000;

    // Unaligned cmd_buf / sg_buf addresses must be rejected.
    cmd_buf.bus = 0x0010_0002;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    cmd_buf.bus = 0x0010_0000;

    sg_buf.bus = 0x0010_1002;
    assert_eq!(
        reader.transfer_blocks(false, 0, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
    sg_buf.bus = 0x0010_1000;

    // SDSC byte-address LBA * 512 overflow (> u32::MAX) must be refused cleanly.
    reader.card = Some(CardInfo {
        rca: 1,
        sdhc_sdxc: false,
        uhs_1v8: false,
        block_count: 1 << 25,
        block_size: 512,
        tuning_phase: None,
    });
    assert_eq!(
        reader.transfer_blocks(false, 1 << 23, 1, &mut cmd_buf, &mut sg_buf, &data_buf, &mut clock, Wait::<NoIrq>::Poll, &mut out),
        Err(Error::BadRequest)
    );
}
