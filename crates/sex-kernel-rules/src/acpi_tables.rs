// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free ACPI table binary parsers, firmware-window validation, fixed power
//! register protocols, SMBIOS entry-point decoding, power/profile state machines, and CPU
//! performance/idle bit-packing rules.
//!
//! Nothing here touches MMIO, port I/O, MSRs, CPUID, or kernel locks so host unit tests
//! exercise the exact same code the Ring-0 HAL links.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

/// Standard 4-byte ACPI and firmware table signatures in little-endian u32 form.
pub const SIG_FACP: u32 = u32::from_le_bytes(*b"FACP");
pub const SIG_DSDT: u32 = u32::from_le_bytes(*b"DSDT");
pub const SIG_SSDT: u32 = u32::from_le_bytes(*b"SSDT");
pub const SIG_SMBI: u32 = u32::from_le_bytes(*b"SMBI");

/// Fixed size of an ACPI System Description Table (SDT) header.
pub const SDT_HEADER_LEN: usize = 36;

/// Verifies the byte-sum-mod-256 checksum of an ACPI SDT or RSDP region.
pub fn sdt_checksum_valid(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

/// Returns the payload length of an SDT after `header_len`, or `None` if the table is too short.
pub fn sdt_payload_len(total_length: u32, header_len: usize) -> Option<usize> {
    (total_length as usize).checked_sub(header_len).filter(|&n| n > 0)
}

// ── Hardware I/O abstraction for pure ACPI register protocols ──────────────

/// Minimal hardware I/O surface required by ACPI fixed-hardware register protocols.
pub trait AcpiIo {
    fn read_io(&self, port: u16, width: u8) -> u64;
    fn write_io(&self, port: u16, width: u8, value: u64);
    fn read_mem(&self, address: u64, width: u8) -> u64;
    fn write_mem(&self, address: u64, width: u8, value: u64);
    fn read_pci(&self, segment: u16, bus: u8, device: u8, function: u8, offset: u16, width: u8) -> u32;
    fn write_pci(&self, segment: u16, bus: u8, device: u8, function: u8, offset: u16, width: u8, value: u32);
    fn stall_us(&self, us: u64);
}

// ── SMBIOS entry-point parsing ─────────────────────────────────────────────

pub const SMBIOS_MAX_TABLE_LEN: u32 = 64 * 1024;
pub const SMBIOS3_ENTRY_LEN: usize = 24;
pub const SMBIOS2_ENTRY_LEN: usize = 31;

/// Decoded SMBIOS structure-table location and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmbiosEntry {
    pub address: u64,
    pub length: u32,
    pub major: u8,
    pub minor: u8,
}

/// Converts a Limine pointer that may already be offset by HHDM back to a physical address.
pub fn strip_hhdm(ptr: u64, hhdm: u64) -> u64 {
    if ptr >= hhdm { ptr - hhdm } else { ptr }
}

/// Parses a 64-bit SMBIOS 3.x entry point (`_SM3_`, 24 bytes).
pub fn parse_smbios3_entry(bytes: &[u8]) -> Option<SmbiosEntry> {
    if bytes.len() < SMBIOS3_ENTRY_LEN || &bytes[..5] != b"_SM3_" {
        return None;
    }
    let length = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let address = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
    Some(SmbiosEntry { address, length, major: bytes[7], minor: bytes[8] })
}

/// Parses a 32-bit SMBIOS 2.x entry point (`_SM_`, 31 bytes).
pub fn parse_smbios2_entry(bytes: &[u8]) -> Option<SmbiosEntry> {
    if bytes.len() < SMBIOS2_ENTRY_LEN || &bytes[..4] != b"_SM_" {
        return None;
    }
    let length = u16::from_le_bytes([bytes[22], bytes[23]]) as u32;
    let address = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as u64;
    Some(SmbiosEntry { address, length, major: bytes[6], minor: bytes[7] })
}

/// Clamps an SMBIOS structure-table length to the kernel's maximum copy window.
pub fn smbios_clamped_len(length: u32) -> usize {
    length.min(SMBIOS_MAX_TABLE_LEN) as usize
}

// ── PCI ECAM and legacy config-space math ──────────────────────────────────

/// Physical address of a PCI configuration register inside an MCFG ECAM region.
pub fn pci_ecam_offset(
    phys_addr: usize,
    bus_start: u8,
    bus: u8,
    device: u8,
    function: u8,
    offset: u16,
) -> usize {
    phys_addr
        + (((bus - bus_start) as usize) << 20
            | (device as usize) << 15
            | (function as usize) << 12)
        + offset as usize
}

/// Whether a PCI configuration access can fall back to legacy I/O ports 0xCF8/0xCFC.
pub fn pci_legacy_supported(segment: u16, offset: u16) -> bool {
    segment == 0 && offset < 256
}

/// Extracts a 1-, 2-, or 4-byte value from an aligned 32-bit PCI config word.
pub fn pci_legacy_extract(word: u32, offset: u16, bytes: u8) -> u32 {
    let shift = (offset & 3) * 8;
    match bytes {
        1 => (word >> shift) & 0xFF,
        2 => (word >> shift) & 0xFFFF,
        _ => word,
    }
}

/// Merges a 1-, 2-, or 4-byte write into an aligned 32-bit PCI config word.
pub fn pci_legacy_merge(old: u32, offset: u16, bytes: u8, value: u32) -> u32 {
    let shift = (offset & 3) * 8;
    let mask = match bytes {
        1 => 0xFFu32,
        2 => 0xFFFF,
        _ => u32::MAX,
    };
    (old & !(mask << shift)) | ((value & mask) << shift)
}

// ── Generic Address Structure (GAS), FADT binary parser, and fixed registers ─

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressSpaceKind {
    SystemMemory,
    SystemIo,
    PciConfigSpace,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenericReg {
    pub space: AddressSpaceKind,
    pub bit_width: u8,
    pub bit_offset: u8,
    pub access_size: u8,
    pub address: u64,
}

impl GenericReg {
    pub fn non_zero(self) -> Option<Self> {
        (self.address != 0).then_some(self)
    }

    pub fn bits(&self) -> u8 {
        match self.access_size {
            1 => 8,
            2 => 16,
            3 => 32,
            4 => 64,
            _ => match self.bit_width {
                0..=8 => 8,
                9..=16 => 16,
                17..=32 => 32,
                _ => 64,
            },
        }
    }

    /// A sub-register of a block: `bytes` wide at `offset`.
    pub fn part(&self, offset: u64, bytes: u8) -> Self {
        Self {
            space: self.space,
            bit_width: bytes * 8,
            bit_offset: 0,
            access_size: match bytes {
                1 => 1,
                2 => 2,
                _ => 3,
            },
            address: self.address + offset,
        }
    }

    pub fn label(reg: Option<&Self>) -> (&'static str, u64) {
        match reg {
            None => ("none", 0),
            Some(g) => (
                match g.space {
                    AddressSpaceKind::SystemIo => "io",
                    AddressSpaceKind::SystemMemory => "mmio",
                    AddressSpaceKind::PciConfigSpace => "pci",
                    AddressSpaceKind::Other => "other",
                },
                g.address,
            ),
        }
    }

    /// Extracts `(device, function, register_offset)` from a PCI-config-space GAS address.
    pub fn pci_dev_func_offset(&self) -> (u8, u8, u16) {
        ((self.address >> 32) as u8, (self.address >> 16) as u8, self.address as u16)
    }

    pub fn read(&self, io: &impl AcpiIo) -> Option<u64> {
        if self.address == 0 {
            return None;
        }
        let width = (self.bits() / 8).max(1);
        Some(match self.space {
            AddressSpaceKind::SystemIo => io.read_io(self.address as u16, width.min(4)),
            AddressSpaceKind::SystemMemory => io.read_mem(self.address, width),
            AddressSpaceKind::PciConfigSpace => {
                let (dev, func, off) = self.pci_dev_func_offset();
                io.read_pci(0, 0, dev, func, off, width.min(4)) as u64
            }
            AddressSpaceKind::Other => return None,
        })
    }

    pub fn write(&self, io: &impl AcpiIo, value: u64) -> bool {
        if self.address == 0 {
            return false;
        }
        let width = (self.bits() / 8).max(1);
        match self.space {
            AddressSpaceKind::SystemIo => io.write_io(self.address as u16, width.min(4), value),
            AddressSpaceKind::SystemMemory => io.write_mem(self.address, width, value),
            AddressSpaceKind::PciConfigSpace => {
                let (dev, func, off) = self.pci_dev_func_offset();
                io.write_pci(0, 0, dev, func, off, width.min(4), value as u32);
            }
            AddressSpaceKind::Other => return false,
        }
        true
    }
}

/// Parses a 12-byte raw ACPI Generic Address Structure at `offset` in `bytes`.
pub fn parse_raw_gas(bytes: &[u8], offset: usize) -> Option<GenericReg> {
    let slice = bytes.get(offset..offset + 12)?;
    let space = match slice[0] {
        0 => AddressSpaceKind::SystemMemory,
        1 => AddressSpaceKind::SystemIo,
        2 => AddressSpaceKind::PciConfigSpace,
        _ => AddressSpaceKind::Other,
    };
    let address = u64::from_le_bytes(slice[4..12].try_into().ok()?);
    Some(GenericReg {
        space,
        bit_width: slice[1],
        bit_offset: slice[2],
        access_size: slice[3],
        address,
    })
}

fn fadt_block_reg(
    bytes: &[u8],
    revision: u8,
    ext_offset: usize,
    legacy_offset: usize,
    legacy_len_bytes: u8,
) -> Option<GenericReg> {
    if revision >= 2 {
        if let Some(ext) = parse_raw_gas(bytes, ext_offset).and_then(GenericReg::non_zero) {
            return Some(ext);
        }
    }
    let legacy = u32::from_le_bytes(bytes.get(legacy_offset..legacy_offset + 4)?.try_into().ok()?);
    (legacy != 0).then_some(GenericReg {
        space: AddressSpaceKind::SystemIo,
        bit_width: legacy_len_bytes.wrapping_mul(8),
        bit_offset: 0,
        access_size: 0,
        address: legacy as u64,
    })
}

/// Pure result of parsing a raw FADT (`FACP`) table slice.
#[derive(Clone, Copy, Debug)]
pub struct ParsedFadt {
    pub fixed: FixedPowerRegs,
    pub smi_cmd_port: u32,
    pub acpi_enable: u8,
    pub aspm_forbidden: bool,
}

/// Parses fixed power registers and boot-architecture flags from raw FADT (`FACP`) bytes.
pub fn parse_fadt(bytes: &[u8]) -> Option<ParsedFadt> {
    if bytes.len() < 116 || &bytes[0..4] != b"FACP" {
        return None;
    }
    let revision = bytes[8];
    let sci = u16::from_le_bytes([bytes[46], bytes[47]]);
    let smi_cmd_port = u32::from_le_bytes(bytes[48..52].try_into().ok()?);
    let acpi_enable = bytes[52];
    let pm1_event_length = bytes[88];
    let pm1_control_length = bytes[89];
    let gpe0_block_length = bytes[92];
    let gpe1_block_length = bytes[93];
    let iapc_boot_arch = u16::from_le_bytes([bytes[109], bytes[110]]);
    let flags = u32::from_le_bytes(bytes[112..116].try_into().ok()?);

    let supports_reset = (flags & (1 << 10)) != 0;
    let power_button_is_control_method = (flags & (1 << 4)) != 0;
    let hw_reduced = (flags & (1 << 20)) != 0;

    let reset = if supports_reset || revision >= 2 {
        let reg = parse_raw_gas(bytes, 116).and_then(GenericReg::non_zero);
        let val = bytes.get(128).copied();
        reg.zip(val)
    } else {
        None
    };

    let sleep_cnt = if revision >= 2 {
        parse_raw_gas(bytes, 244).and_then(GenericReg::non_zero)
    } else {
        None
    };

    let fixed = FixedPowerRegs {
        pm1a_evt: fadt_block_reg(bytes, revision, 148, 56, pm1_event_length),
        pm1b_evt: fadt_block_reg(bytes, revision, 160, 60, pm1_event_length),
        pm1_half: (pm1_event_length / 2).max(1),
        pm1a_cnt: fadt_block_reg(bytes, revision, 172, 64, pm1_control_length),
        pm1b_cnt: fadt_block_reg(bytes, revision, 184, 68, pm1_control_length),
        sleep_cnt,
        reset,
        gpe: [
            (fadt_block_reg(bytes, revision, 220, 80, gpe0_block_length), gpe0_block_length),
            (fadt_block_reg(bytes, revision, 232, 84, gpe1_block_length), gpe1_block_length),
        ],
        sci,
        hw_reduced,
        power_button_fixed: !power_button_is_control_method,
    };

    Some(ParsedFadt {
        fixed,
        smi_cmd_port,
        acpi_enable,
        aspm_forbidden: (iapc_boot_arch & (1 << 4)) != 0,
    })
}

pub const PM1_PWRBTN: u64 = 1 << 8;
pub const PM1_WAK: u64 = 1 << 15;
pub const PM1_SCI_EN: u64 = 1;
pub const PM1_SLP_EN: u64 = 1 << 13;
pub const S5_UNKNOWN: u32 = u32::MAX;

/// Packs `(SLP_TYPa, SLP_TYPb)` into the atomic S5 word.
pub fn pack_s5(a: u8, b: u8) -> u32 {
    a as u32 | ((b as u32) << 8)
}

/// Masks and packs an S5 value reported by the userspace ACPI service.
pub fn pack_s5_from_fw(s5: u64) -> Option<u32> {
    if s5 == u64::MAX {
        return None;
    }
    Some((s5 & 7) as u32 | ((((s5 >> 8) & 7) as u32) << 8))
}

/// Unpacks `(SLP_TYPa, SLP_TYPb)` from the atomic S5 word, or `None` if unknown.
pub fn unpack_s5(s5: u32) -> Option<(u8, u8)> {
    if s5 == S5_UNKNOWN {
        return None;
    }
    Some(((s5 & 7) as u8, ((s5 >> 8) & 7) as u8))
}

/// Computes the two PM1x_CNT writes to enter a sleep state: first `SLP_TYP`, then `SLP_TYP | SLP_EN`.
pub fn pm1_sleep_writes(current: u64, slp_typ: u64) -> (u64, u64) {
    let base = current & !(7 << 10 | PM1_SLP_EN);
    let typ = base | (slp_typ << 10);
    (typ, typ | PM1_SLP_EN)
}

/// Computes the HW-reduced `SLEEP_CONTROL_REG` write value for `SLP_TYPa`.
pub fn hw_reduced_sleep_value(slp_typ_a: u64) -> u64 {
    (slp_typ_a << 2) | (1 << 5)
}

/// Pure fixed-hardware power registers extracted from the FADT.
#[derive(Clone, Copy, Debug)]
pub struct FixedPowerRegs {
    pub pm1a_evt: Option<GenericReg>,
    pub pm1b_evt: Option<GenericReg>,
    /// Bytes in each half (status, enable) of a PM1 event block.
    pub pm1_half: u8,
    pub pm1a_cnt: Option<GenericReg>,
    pub pm1b_cnt: Option<GenericReg>,
    pub sleep_cnt: Option<GenericReg>,
    pub reset: Option<(GenericReg, u8)>,
    pub gpe: [(Option<GenericReg>, u8); 2],
    pub sci: u16,
    pub hw_reduced: bool,
    pub power_button_fixed: bool,
}

impl FixedPowerRegs {
    pub fn pm1_status_regs(&self) -> [Option<GenericReg>; 2] {
        [
            self.pm1a_evt.map(|g| g.part(0, self.pm1_half)),
            self.pm1b_evt.map(|g| g.part(0, self.pm1_half)),
        ]
    }

    pub fn pm1_enable_regs(&self) -> [Option<GenericReg>; 2] {
        [
            self.pm1a_evt.map(|g| g.part(self.pm1_half as u64, self.pm1_half)),
            self.pm1b_evt.map(|g| g.part(self.pm1_half as u64, self.pm1_half)),
        ]
    }

    pub fn pm1_status_read(&self, io: &impl AcpiIo) -> u64 {
        self.pm1_status_regs()
            .iter()
            .flatten()
            .fold(0, |v, g| v | g.read(io).unwrap_or(0))
    }

    pub fn pm1_status_clear(&self, io: &impl AcpiIo, bits: u64) {
        for g in self.pm1_status_regs().iter().flatten() {
            g.write(io, bits);
        }
    }

    pub fn pm1_enable(&self, io: &impl AcpiIo, bits: u64) {
        for en in self.pm1_enable_regs().iter().flatten() {
            let old = en.read(io).unwrap_or(0);
            en.write(io, old | bits);
        }
    }

    pub fn sci_enabled(&self, io: &impl AcpiIo) -> u64 {
        self.pm1a_cnt.as_ref().and_then(|g| g.read(io)).map_or(0, |v| v & PM1_SCI_EN)
    }

    /// Transitions firmware into ACPI mode, masks/clears all GPEs, clears PM1 status,
    /// and enables the fixed power button if present.
    pub fn enable_acpi_mode(&self, io: &impl AcpiIo, smi_cmd_port: u32, acpi_enable: u8) {
        if self.hw_reduced {
            return;
        }
        if self.sci_enabled(io) == 0 && smi_cmd_port != 0 && acpi_enable != 0 {
            io.write_io(smi_cmd_port as u16, 1, acpi_enable as u64);
            for _ in 0..3000 {
                if self.sci_enabled(io) != 0 {
                    break;
                }
                io.stall_us(100);
            }
        }
        for (block, len) in self.gpe.iter() {
            let (Some(g), half) = (block, *len / 2) else { continue };
            if g.space != AddressSpaceKind::SystemIo {
                continue;
            }
            for i in 0..half as u64 {
                g.part(half as u64 + i, 1).write(io, 0);
                g.part(i, 1).write(io, 0xFF);
            }
        }
        self.pm1_status_clear(io, 0xFFFF);
        if self.power_button_fixed {
            self.pm1_enable(io, PM1_PWRBTN);
        }
    }

    /// Executes the ACPI S5 power-off register sequence and waits 200 ms.
    pub fn enter_s5(&self, io: &impl AcpiIo, s5: u32) -> bool {
        let Some((a, b)) = unpack_s5(s5) else { return false };
        let (a, b) = (a as u64, b as u64);
        self.pm1_status_clear(io, PM1_WAK);
        if let Some(g) = &self.sleep_cnt {
            g.write(io, hw_reduced_sleep_value(a));
        } else {
            for (g, typ) in [(self.pm1a_cnt, a), (self.pm1b_cnt, b)] {
                if let Some(g) = g {
                    g.write(io, pm1_sleep_writes(g.read(io).unwrap_or(0), typ).0);
                }
            }
            for (g, typ) in [(self.pm1a_cnt, a), (self.pm1b_cnt, b)] {
                if let Some(g) = g {
                    g.write(io, pm1_sleep_writes(g.read(io).unwrap_or(0), typ).1);
                }
            }
        }
        io.stall_us(200_000);
        true
    }

    /// Reads and acknowledges PM1 SCI status bits; returns `true` if `PM1_PWRBTN` was asserted.
    pub fn handle_sci(&self, io: &impl AcpiIo) -> bool {
        let status = self.pm1_status_read(io);
        let pwrbtn = status & PM1_PWRBTN != 0;
        if pwrbtn {
            self.pm1_status_clear(io, PM1_PWRBTN);
        }
        if status & PM1_WAK != 0 {
            self.pm1_status_clear(io, PM1_WAK);
        }
        pwrbtn
    }

    pub fn can_power_off(&self, s5: u32) -> bool {
        s5 != S5_UNKNOWN && (self.pm1a_cnt.is_some() || self.sleep_cnt.is_some())
    }

    pub fn supports_power_button(&self) -> bool {
        self.power_button_fixed && !self.hw_reduced
    }

    pub fn reset_label(&self) -> (&'static str, u64) {
        GenericReg::label(self.reset.as_ref().map(|r| &r.0))
    }

    pub fn pm1a_cnt_label(&self) -> (&'static str, u64) {
        GenericReg::label(self.pm1a_cnt.as_ref())
    }
}

// ── Firmware window validation and request decoding ────────────────────────

pub const HHDM_WALK_SHIFTS: [u64; 4] = [39, 30, 21, 12];
pub const PAGE_FRAME_MASK: u64 = 0x000f_ffff_ffff_f000;
pub const MAX_PHYS_ADDR: u64 = 1 << 52;

/// Whether a single Limine memory-map entry refuses a firmware-window access over `[address, end)`.
///
/// Refuses usable RAM (0), bootloader-reclaimable (5), kernel/modules (6), framebuffer (7),
/// and writes to ACPI-reclaimable memory (2).
pub fn memmap_entry_refused(
    entry_type: u64,
    base: u64,
    entry_len: u64,
    address: u64,
    end: u64,
    write: bool,
) -> bool {
    let refused = matches!(entry_type, 0 | 5 | 6 | 7) || (write && entry_type == 2);
    refused && address < base.saturating_add(entry_len) && end > base
}

/// Evaluates one page-table level during an HHDM identity-mapping check.
pub fn hhdm_identity_walk_step(entry: u64, va: u64, address: u64, shift: u64) -> Option<bool> {
    if entry & 1 == 0 {
        return Some(false);
    }
    if shift == 12 || (shift != 39 && entry & (1 << 7) != 0) {
        let size = 1u64 << shift;
        let frame = entry & PAGE_FRAME_MASK & !(size - 1);
        return Some(frame + (va & (size - 1)) == address);
    }
    None
}

/// Validates an access width in bytes (1, 2, 4, or 8).
pub fn width_ok(width: u64) -> Option<u8> {
    matches!(width, 1 | 2 | 4 | 8).then_some(width as u8)
}

/// Computes `(page_base, aligned_bytes, offset_in_page)` for mapping `[address, address + length)`.
pub fn page_align_span(address: u64, length: u64) -> Option<(u64, u64, u64)> {
    let base = address & !0xFFF;
    let end = address.checked_add(length)?.checked_add(0xFFF)? & !0xFFF;
    Some((base, end - base, address - base))
}

/// Packs up to 24 bytes of a firmware table at `offset` into `[len_and_sig, word0, word1, word2]`.
pub fn pack_table_chunk(
    length: u32,
    signature: u32,
    offset: u64,
    mut read_byte: impl FnMut(u64) -> u8,
) -> [u64; 4] {
    let mut words = [0u64; 3];
    for (i, word) in words.iter_mut().enumerate() {
        let mut bytes = [0u8; 8];
        for (j, b) in bytes.iter_mut().enumerate() {
            let at = offset + (i * 8 + j) as u64;
            if at < length as u64 {
                *b = read_byte(at);
            }
        }
        *word = u64::from_le_bytes(bytes);
    }
    [length as u64 | ((signature as u64) << 32), words[0], words[1], words[2]]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwIoRequest {
    pub port: u16,
    pub width: u8,
    pub write: bool,
}

pub fn decode_fw_io(arg: u64) -> Option<FwIoRequest> {
    let width = width_ok((arg >> 16) & 0xFF).filter(|&w| w <= 4)?;
    Some(FwIoRequest { port: arg as u16, width, write: (arg >> 24) & 1 != 0 })
}

pub fn exec_fw_io(io: &impl AcpiIo, req: FwIoRequest, value: u64) -> u64 {
    if req.write {
        io.write_io(req.port, req.width, value);
        0
    } else {
        io.read_io(req.port, req.width)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwMemRequest {
    pub address: u64,
    pub width: u8,
    pub write: bool,
}

pub fn decode_fw_mem(address: u64, mode: u64) -> Option<FwMemRequest> {
    let width = width_ok(mode & 0xFF)?;
    if address % width as u64 != 0 {
        return None;
    }
    Some(FwMemRequest { address, width, write: (mode >> 8) & 1 != 0 })
}

pub fn exec_fw_mem(io: &impl AcpiIo, req: FwMemRequest, value: u64) -> u64 {
    if req.write {
        io.write_mem(req.address, req.width, value);
        0
    } else {
        io.read_mem(req.address, req.width)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwPciRequest {
    pub segment: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub offset: u16,
    pub width: u8,
    pub write: bool,
}

pub fn decode_fw_pci(arg: u64, mode: u64) -> Option<FwPciRequest> {
    let width = width_ok(mode & 0xFF).filter(|&w| w <= 4)?;
    let offset = (arg & 0xFFF) as u16;
    if offset as u32 + width as u32 > 4096 || offset % width as u16 != 0 {
        return None;
    }
    Some(FwPciRequest {
        segment: (arg >> 32) as u16,
        bus: (arg >> 24) as u8,
        device: ((arg >> 19) & 31) as u8,
        function: ((arg >> 16) & 7) as u8,
        offset,
        width,
        write: (mode >> 8) & 1 != 0,
    })
}

pub fn exec_fw_pci(io: &impl AcpiIo, req: FwPciRequest, value: u64) -> u64 {
    if req.write {
        io.write_pci(req.segment, req.bus, req.device, req.function, req.offset, req.width, value as u32);
        0
    } else {
        io.read_pci(req.segment, req.bus, req.device, req.function, req.offset, req.width) as u64
    }
}

// ── CPU performance (HWP / CPPC), power profiles, and idle packing ─────────

/// Per-core highest performance level (HWP or CPPC capabilities), 0 if unknown.
pub struct CorePerfTable {
    levels: [AtomicU8; 256],
}

impl CorePerfTable {
    pub const fn new() -> Self {
        Self { levels: [const { AtomicU8::new(0) }; 256] }
    }

    pub fn get(&self, core: u32) -> u8 {
        self.levels.get(core as usize).map_or(0, |p| p.load(Ordering::Acquire))
    }

    pub fn set(&self, core: u32, highest: u8) {
        if let Some(p) = self.levels.get(core as usize) {
            p.store(highest, Ordering::Release);
        }
    }
}

/// Per-core atomic idle-state entry counters (slot 0 = HLT, 1.. = MWAIT states).
pub struct IdleUsageTable<const CORES: usize, const SLOTS: usize> {
    counts: [[AtomicU64; SLOTS]; CORES],
}

impl<const CORES: usize, const SLOTS: usize> IdleUsageTable<CORES, SLOTS> {
    pub const fn new() -> Self {
        Self { counts: [const { [const { AtomicU64::new(0) }; SLOTS] }; CORES] }
    }

    pub fn record(&self, core: usize, pick: Option<usize>) {
        let slot = pick.map_or(0, |i| i + 1);
        if let Some(c) = self.counts[core % CORES].get(slot) {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn sum(&self) -> [u64; SLOTS] {
        let mut total = [0u64; SLOTS];
        for core in self.counts.iter() {
            for (i, c) in core.iter().enumerate() {
                total[i] += c.load(Ordering::Relaxed);
            }
        }
        total
    }
}

/// Energy-performance preference per profile (performance, balanced, saver).
pub const PROFILE_EPP: [u8; 3] = [0x00, 0x80, 0xC0];
/// Longest exit latency each profile accepts (performance, balanced, saver), microseconds.
pub const PROFILE_IDLE_LIMIT_US: [u32; 3] = [100, 500, 1000];
pub const PROFILE_NAMES: [&str; 3] = ["performance", "balanced", "saver"];

pub fn profile_epp(profile: u8) -> u8 {
    PROFILE_EPP[(profile as usize) % 3]
}

pub fn profile_idle_limit_us(profile: u8) -> u32 {
    PROFILE_IDLE_LIMIT_US[(profile as usize) % 3]
}

pub fn profile_name(profile: u8) -> &'static str {
    PROFILE_NAMES[(profile as usize) % 3]
}

/// Replaces the EPP byte (bits 31:24) in an `IA32_HWP_REQUEST` or `CPPC_REQUEST` MSR value.
pub fn update_epp_msr_value(current: u64, profile: u8) -> u64 {
    let epp = profile_epp(profile) as u64;
    (current & !(0xFF << 24)) | (epp << 24)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwpConfig {
    pub highest: u8,
    pub request_msr: u64,
    pub has_epp: bool,
}

/// Computes `IA32_HWP_REQUEST` from CPUID leaf 6 EAX, `IA32_HWP_CAPABILITIES`, and active profile.
pub fn build_hwp_config(cpuid6_eax: u32, caps_msr: u64, profile: u8) -> HwpConfig {
    let highest = (caps_msr & 0xFF) as u8;
    let lowest = (caps_msr >> 24) & 0xFF;
    let has_epp = cpuid6_eax & (1 << 10) != 0;
    let epp = if has_epp { (profile_epp(profile) as u64) << 24 } else { 0 };
    HwpConfig { highest, request_msr: lowest | ((highest as u64) << 8) | epp, has_epp }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CppcConfig {
    pub highest: u8,
    pub request_msr: u64,
}

/// Computes AMD `CPPC_REQUEST` from `CPPC_CAP1`, active profile, and sleep state.
pub fn build_cppc_config(caps_msr: u64, profile: u8, sleeping: bool) -> CppcConfig {
    let highest = ((caps_msr >> 24) & 0xFF) as u8;
    let lowest = caps_msr & 0xFF;
    let epp = if sleeping { 0xFF } else { profile_epp(profile) as u64 };
    CppcConfig { highest, request_msr: highest as u64 | (lowest << 8) | (epp << 24) }
}

/// Atomic cross-core power-profile and sleep state machine.
pub struct ProfileState {
    profile: AtomicU8,
    epp_msr: AtomicU32,
    epoch: AtomicU32,
    applied: [AtomicU32; 64],
    sleeping: AtomicBool,
}

impl ProfileState {
    pub const fn new(initial_profile: u8) -> Self {
        Self {
            profile: AtomicU8::new(initial_profile),
            epp_msr: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            applied: [const { AtomicU32::new(0) }; 64],
            sleeping: AtomicBool::new(false),
        }
    }

    pub fn profile(&self) -> u8 {
        self.profile.load(Ordering::Relaxed)
    }

    pub fn sleeping(&self) -> bool {
        self.sleeping.load(Ordering::Relaxed)
    }

    pub fn epp_msr(&self) -> u32 {
        self.epp_msr.load(Ordering::Relaxed)
    }

    pub fn set_epp_msr(&self, msr: u32) {
        self.epp_msr.store(msr, Ordering::Relaxed);
    }

    pub fn set_profile(&self, p: u8, max_profile: u8) -> Option<u32> {
        if p > max_profile {
            return None;
        }
        self.profile.store(p, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        Some(self.epp_msr())
    }

    pub fn set_sleeping(&self, enter: bool) -> bool {
        if self.sleeping.swap(enter, Ordering::AcqRel) == enter {
            return false;
        }
        self.epoch.fetch_add(1, Ordering::AcqRel);
        true
    }

    /// Returns `Some((msr, profile))` once per epoch change on `core` when an EPP MSR exists.
    pub fn take_local_apply(&self, core: usize) -> Option<(u32, u8)> {
        let epoch = self.epoch.load(Ordering::Acquire);
        if self.applied[core % 64].swap(epoch, Ordering::AcqRel) == epoch {
            return None;
        }
        let msr = self.epp_msr();
        (msr != 0).then(|| (msr, self.profile()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwIdleState {
    pub kind: u8,
    pub latency_us: u16,
    pub hint: u32,
}

/// Decodes and validates a `_CST` MWAIT idle state reported by the ACPI service.
pub fn decode_fw_idle(arg: u64, has_monitor: bool, has_arat: bool) -> Option<FwIdleState> {
    let state = FwIdleState {
        kind: arg as u8,
        latency_us: (arg >> 8) as u16,
        hint: (arg >> 32) as u32,
    };
    (has_monitor && has_arat && state.latency_us <= 1000).then_some(state)
}

/// Packs an MWAIT idle state for lock-free atomic reads on the idle path.
pub fn pack_idle_state(hint: u32, latency_us: u32, kind: u8) -> u64 {
    hint as u64 | ((latency_us as u64) << 8) | ((kind as u64) << 40)
}

/// Unpacks `(hint, latency_us, kind)` from an atomic idle-state word.
pub fn unpack_idle_state(packed: u64) -> (u32, u32, u8) {
    ((packed as u32) & 0xFF, (packed >> 8) as u32, (packed >> 40) as u8)
}

/// Computes microseconds elapsed across a periodic countdown timer between `before` and `after`.
pub fn elapsed_periodic_us(before: u32, after: u32, tick_us: u32) -> u32 {
    if after > before { before + tick_us.saturating_sub(after) } else { before - after }
}

// ── Shutdown state machine, button/sensor state, control queue, inventory ──

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShutdownTrigger {
    pub kind: u64,
    pub flushed_label: &'static str,
    pub late: bool,
}

/// Atomic shutdown/restart handshake state machine (0 idle, 3 claiming, 1 waiting, 2 going down).
pub struct PowerShutdownState {
    state: AtomicU8,
    kind: AtomicU64,
    deadline: AtomicU64,
    flushed: AtomicU8,
}

impl PowerShutdownState {
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            kind: AtomicU64::new(0),
            deadline: AtomicU64::new(0),
            flushed: AtomicU8::new(0),
        }
    }

    pub fn is_idle(&self) -> bool {
        self.state.load(Ordering::Acquire) == 0
    }

    /// Claims a shutdown/restart transition and arms the flush deadline.
    pub fn begin(&self, kind: u64, now: u64, flush_ticks: u64) -> bool {
        if self.state.compare_exchange(0, 3, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        self.kind.store(kind, Ordering::Release);
        self.deadline.store(now + flush_ticks, Ordering::Release);
        self.state.store(1, Ordering::Release);
        true
    }

    pub fn mark_flusher_absent(&self) {
        self.flushed.store(2, Ordering::Release);
    }

    pub fn mark_ready(&self, ok: bool) -> bool {
        if self.state.load(Ordering::Acquire) != 1 {
            return false;
        }
        self.flushed.store(if ok { 1 } else { 3 }, Ordering::Release);
        true
    }

    /// Advances to "going down" once Files answered or the deadline elapsed.
    pub fn poll(&self, now: u64) -> Option<ShutdownTrigger> {
        if self.state.load(Ordering::Acquire) != 1 {
            return None;
        }
        let late = now >= self.deadline.load(Ordering::Acquire);
        if self.flushed.load(Ordering::Acquire) == 0 && !late {
            return None;
        }
        if self.state.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return None;
        }
        Some(ShutdownTrigger {
            kind: self.kind.load(Ordering::Acquire),
            flushed_label: flush_status_label(self.flushed.load(Ordering::Acquire)),
            late,
        })
    }
}

/// Atomic state for power-button ownership and lid/mic-mute change detection.
pub struct ButtonAndSensorState {
    claimed: AtomicBool,
    pressed: AtomicBool,
    last_lid: AtomicU8,
    last_mic_mute: AtomicU8,
}

impl ButtonAndSensorState {
    pub const fn new() -> Self {
        Self {
            claimed: AtomicBool::new(false),
            pressed: AtomicBool::new(false),
            last_lid: AtomicU8::new(0),
            last_mic_mute: AtomicU8::new(0),
        }
    }

    pub fn claim_button(&self) {
        self.claimed.store(true, Ordering::Release);
    }

    /// Returns `true` if the press should wake the desktop, `false` to shut down directly.
    pub fn on_power_button(&self) -> bool {
        self.claimed.load(Ordering::Acquire) && !self.pressed.swap(true, Ordering::AcqRel)
    }

    pub fn take_or_peek_button(&self, take: bool) -> bool {
        if take {
            self.pressed.swap(false, Ordering::AcqRel)
        } else {
            self.pressed.load(Ordering::Acquire)
        }
    }

    pub fn sensor_events_changed(&self, word1: u64) -> bool {
        let (lid, mm) = extract_sensor_events(word1);
        self.last_lid.swap(lid, Ordering::AcqRel) != lid
            || self.last_mic_mute.swap(mm, Ordering::AcqRel) != mm
    }
}

/// Fixed-capacity FIFO queue for desktop-to-ACPI-service control words.
pub struct ControlQueue {
    slots: [u64; 8],
    len: usize,
}

impl ControlQueue {
    pub const fn new() -> Self {
        Self { slots: [0; 8], len: 0 }
    }

    pub fn push(&mut self, word: u64) -> bool {
        if self.len >= self.slots.len() {
            return false;
        }
        self.slots[self.len] = word & 0xFFFF;
        self.len += 1;
        true
    }

    pub fn pop(&mut self) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        let word = self.slots[0];
        self.slots.copy_within(1.., 0);
        self.len -= 1;
        Some(word)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InventoryUpdate {
    pub batteries: u8,
    pub lids: u8,
    pub thermal_zones: u8,
    pub i2c_hid: u8,
    pub aml_present: bool,
    pub s5_packed: Option<u32>,
}

pub fn decode_fw_inventory(counts: u64, s5: u64) -> InventoryUpdate {
    InventoryUpdate {
        batteries: counts as u8,
        lids: (counts >> 8) as u8,
        thermal_zones: (counts >> 16) as u8,
        i2c_hid: (counts >> 24) as u8,
        aml_present: (counts >> 32) & 1 != 0,
        s5_packed: pack_s5_from_fw(s5),
    }
}

/// Patches kernel-owned profile, sleep, and power-button bits into sensor reply word 2.
pub fn patch_sensor_status_word(
    word2: u64,
    profile: u8,
    sleeping: bool,
    button_pressed: bool,
) -> u64 {
    let mut out = (word2 & !(7 << 20 | 3 << 24))
        | ((profile as u64 + 1) << 20)
        | ((sleeping as u64) << 25);
    if button_pressed {
        out |= 1 << 24;
    }
    out
}

/// Extracts `(lid_state, mic_mute_state)` from sensor report word 1.
pub fn extract_sensor_events(word1: u64) -> (u8, u8) {
    (((word1 >> 2) & 3) as u8, (word1 >> 26) as u8)
}

/// Returns the shutdown reason string when a thermal or battery critical trip fires.
pub fn critical_shutdown_reason(
    thermal_critical: bool,
    battery_critical: bool,
) -> Option<&'static str> {
    if thermal_critical {
        Some("thermal_critical")
    } else if battery_critical {
        Some("battery_critical")
    } else {
        None
    }
}

/// Human-readable flush state label for power-off/restart diagnostics.
pub fn flush_status_label(flushed: u8) -> &'static str {
    match flushed {
        1 => "flushed",
        2 => "absent",
        3 => "failed",
        _ => "no_answer",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;
    use std::vec::Vec;

    struct MockIo {
        io_reads: RefCell<Vec<(u16, u64)>>,
        io_writes: RefCell<Vec<(u16, u8, u64)>>,
        mem_writes: RefCell<Vec<(u64, u8, u64)>>,
        stalls: RefCell<Vec<u64>>,
    }

    impl MockIo {
        fn new() -> Self {
            Self {
                io_reads: RefCell::new(Vec::new()),
                io_writes: RefCell::new(Vec::new()),
                mem_writes: RefCell::new(Vec::new()),
                stalls: RefCell::new(Vec::new()),
            }
        }
    }

    impl AcpiIo for MockIo {
        fn read_io(&self, port: u16, _width: u8) -> u64 {
            let mut reads = self.io_reads.borrow_mut();
            if let Some(pos) = reads.iter().position(|&(p, _)| p == port) {
                reads.remove(pos).1
            } else {
                0
            }
        }
        fn write_io(&self, port: u16, width: u8, value: u64) {
            self.io_writes.borrow_mut().push((port, width, value));
        }
        fn read_mem(&self, _address: u64, _width: u8) -> u64 { 0 }
        fn write_mem(&self, address: u64, width: u8, value: u64) {
            self.mem_writes.borrow_mut().push((address, width, value));
        }
        fn read_pci(&self, _: u16, _: u8, _: u8, _: u8, _: u16, _: u8) -> u32 { 0 }
        fn write_pci(&self, _: u16, _: u8, _: u8, _: u8, _: u16, _: u8, _: u32) {}
        fn stall_us(&self, us: u64) {
            self.stalls.borrow_mut().push(us);
        }
    }

    fn write_gas(buf: &mut [u8], off: usize, space: u8, width: u8, access: u8, addr: u64) {
        buf[off] = space;
        buf[off + 1] = width;
        buf[off + 2] = 0;
        buf[off + 3] = access;
        buf[off + 4..off + 12].copy_from_slice(&addr.to_le_bytes());
    }

    #[test]
    fn sdt_checksum_and_payload_validation() {
        let mut table = [0u8; 40];
        table[0..4].copy_from_slice(b"DSDT");
        table[4..8].copy_from_slice(&40u32.to_le_bytes());
        table[36..40].copy_from_slice(&[0x10, 0x20, 0x30, 0x40]);
        let sum = table.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        table[9] = 0u8.wrapping_sub(sum);
        assert!(sdt_checksum_valid(&table));
        table[39] ^= 1;
        assert!(!sdt_checksum_valid(&table));
        assert!(!sdt_checksum_valid(&[]));
        assert_eq!(sdt_payload_len(40, SDT_HEADER_LEN), Some(4));
        assert_eq!(sdt_payload_len(36, SDT_HEADER_LEN), None);
        assert_eq!(sdt_payload_len(12, SDT_HEADER_LEN), None);
    }

    #[test]
    fn fadt_binary_parser_decodes_extended_and_legacy_blocks() {
        let mut fadt = [0u8; 276];
        fadt[0..4].copy_from_slice(b"FACP");
        fadt[8] = 6; // revision 6
        fadt[46..48].copy_from_slice(&9u16.to_le_bytes()); // SCI = 9
        fadt[48..52].copy_from_slice(&0xB2u32.to_le_bytes()); // SMI_CMD
        fadt[52] = 0xA0; // ACPI_ENABLE
        fadt[56..60].copy_from_slice(&0x1800u32.to_le_bytes()); // legacy PM1a_EVT
        fadt[64..68].copy_from_slice(&0x1804u32.to_le_bytes()); // legacy PM1a_CNT
        fadt[80..84].copy_from_slice(&0x1820u32.to_le_bytes()); // legacy GPE0
        fadt[88] = 4; // PM1_EVT_LEN
        fadt[89] = 2; // PM1_CNT_LEN
        fadt[92] = 8; // GPE0_LEN
        fadt[109..111].copy_from_slice(&(1u16 << 4).to_le_bytes()); // ASPM forbidden
        fadt[112..116].copy_from_slice(&(1u32 << 10).to_le_bytes()); // RESET_REG_SUP
        write_gas(&mut fadt, 116, 1, 8, 1, 0xCF9); // reset_reg
        fadt[128] = 0x06; // reset_value
        write_gas(&mut fadt, 172, 1, 16, 2, 0x2004); // X_PM1a_CNT overrides legacy

        let parsed = parse_fadt(&fadt).expect("valid FADT");
        assert_eq!(parsed.smi_cmd_port, 0xB2);
        assert_eq!(parsed.acpi_enable, 0xA0);
        assert!(parsed.aspm_forbidden);
        assert_eq!(parsed.fixed.sci, 9);
        assert_eq!(parsed.fixed.pm1_half, 2);
        assert!(parsed.fixed.power_button_fixed);
        assert!(!parsed.fixed.hw_reduced);
        assert_eq!(parsed.fixed.pm1a_evt.unwrap().address, 0x1800);
        assert_eq!(parsed.fixed.pm1a_cnt.unwrap().address, 0x2004);
        assert_eq!(parsed.fixed.reset.unwrap().0.address, 0xCF9);
        assert_eq!(parsed.fixed.reset.unwrap().1, 0x06);
        assert_eq!(parsed.fixed.gpe[0].0.unwrap().address, 0x1820);
        assert_eq!(parsed.fixed.gpe[0].1, 8);
        assert!(parse_fadt(&fadt[..80]).is_none());
    }

    #[test]
    fn fixed_power_regs_acpi_enable_s5_and_sci_protocol() {
        let fixed = FixedPowerRegs {
            pm1a_evt: Some(GenericReg {
                space: AddressSpaceKind::SystemIo,
                bit_width: 32,
                bit_offset: 0,
                access_size: 2,
                address: 0x1800,
            }),
            pm1b_evt: None,
            pm1_half: 2,
            pm1a_cnt: Some(GenericReg {
                space: AddressSpaceKind::SystemIo,
                bit_width: 16,
                bit_offset: 0,
                access_size: 2,
                address: 0x1804,
            }),
            pm1b_cnt: None,
            sleep_cnt: None,
            reset: None,
            gpe: [(
                Some(GenericReg {
                    space: AddressSpaceKind::SystemIo,
                    bit_width: 32,
                    bit_offset: 0,
                    access_size: 1,
                    address: 0x1820,
                }),
                4,
            ), (None, 0)],
            sci: 9,
            hw_reduced: false,
            power_button_fixed: true,
        };

        let io = MockIo::new();
        io.io_reads.borrow_mut().extend([
            (0x1804, 0),          // initial sci_enabled -> 0
            (0x1804, PM1_SCI_EN), // first poll sees SCI_EN set
            (0x1802, 0),          // pm1_enable reads current enable
        ]);
        fixed.enable_acpi_mode(&io, 0xB2, 0xA0);
        let writes = io.io_writes.borrow();
        assert_eq!(writes[0], (0xB2, 1, 0xA0));
        // GPE enable cleared (0x1822, 0x1823) and status cleared (0x1820, 0x1821)
        assert!(writes.contains(&(0x1822, 1, 0)));
        assert!(writes.contains(&(0x1820, 1, 0xFF)));
        assert!(writes.contains(&(0x1800, 2, 0xFFFF)));
        assert!(writes.contains(&(0x1802, 2, PM1_PWRBTN)));
        drop(writes);

        // SCI handling clears both PWRBTN and WAK.
        let io2 = MockIo::new();
        io2.io_reads.borrow_mut().push((0x1800, PM1_PWRBTN | PM1_WAK));
        assert!(fixed.handle_sci(&io2));
        assert_eq!(io2.io_writes.borrow().as_slice(), &[(0x1800, 2, PM1_PWRBTN), (0x1800, 2, PM1_WAK)]);

        // S5 two-pass write on PM1a_CNT.
        let io3 = MockIo::new();
        io3.io_reads.borrow_mut().extend([(0x1804, PM1_SCI_EN), (0x1804, PM1_SCI_EN)]);
        assert!(fixed.enter_s5(&io3, pack_s5(5, 0)));
        assert_eq!(
            io3.io_writes.borrow().as_slice(),
            &[
                (0x1800, 2, PM1_WAK),
                (0x1804, 2, PM1_SCI_EN | (5 << 10)),
                (0x1804, 2, PM1_SCI_EN | (5 << 10) | PM1_SLP_EN),
            ]
        );
        assert_eq!(io3.stalls.borrow().as_slice(), &[200_000]);
    }

    #[test]
    fn smbios3_and_smbios2_entry_point_parsing() {
        let mut sm3 = [0u8; SMBIOS3_ENTRY_LEN];
        sm3[0..5].copy_from_slice(b"_SM3_");
        sm3[7] = 3;
        sm3[8] = 5;
        sm3[12..16].copy_from_slice(&4096u32.to_le_bytes());
        sm3[16..24].copy_from_slice(&0x0000_0001_2345_6000u64.to_le_bytes());
        assert_eq!(
            parse_smbios3_entry(&sm3),
            Some(SmbiosEntry { address: 0x1_2345_6000, length: 4096, major: 3, minor: 5 })
        );
        sm3[0] = b'X';
        assert_eq!(parse_smbios3_entry(&sm3), None);

        let mut sm2 = [0u8; SMBIOS2_ENTRY_LEN];
        sm2[0..4].copy_from_slice(b"_SM_");
        sm2[6] = 2;
        sm2[7] = 8;
        sm2[22..24].copy_from_slice(&2048u16.to_le_bytes());
        sm2[24..28].copy_from_slice(&0x000F_1234u32.to_le_bytes());
        assert_eq!(
            parse_smbios2_entry(&sm2),
            Some(SmbiosEntry { address: 0x000F_1234, length: 2048, major: 2, minor: 8 })
        );
        assert_eq!(parse_smbios2_entry(&sm2[..20]), None);
        assert_eq!(strip_hhdm(0xffff_8000_000f_1234, 0xffff_8000_0000_0000), 0x000f_1234);
        assert_eq!(strip_hhdm(0x000f_1234, 0xffff_8000_0000_0000), 0x000f_1234);
        assert_eq!(smbios_clamped_len(128 * 1024), 64 * 1024);
    }

    #[test]
    fn pci_ecam_and_legacy_config_math() {
        let addr = pci_ecam_offset(0xE000_0000, 0, 2, 3, 5, 0x10);
        assert_eq!(addr, 0xE000_0000 + (2 << 20) + (3 << 15) + (5 << 12) + 0x10);
        assert!(pci_legacy_supported(0, 0xFC));
        assert!(!pci_legacy_supported(1, 0x00));
        assert!(!pci_legacy_supported(0, 0x100));

        let word = 0x1122_3344u32;
        assert_eq!(pci_legacy_extract(word, 0, 1), 0x44);
        assert_eq!(pci_legacy_extract(word, 1, 1), 0x33);
        assert_eq!(pci_legacy_extract(word, 2, 2), 0x1122);
        assert_eq!(pci_legacy_extract(word, 0, 4), word);

        assert_eq!(pci_legacy_merge(word, 1, 1, 0xAA), 0x1122_AA44);
        assert_eq!(pci_legacy_merge(word, 2, 2, 0xBEEF), 0xBEEF_3344);
        assert_eq!(pci_legacy_merge(word, 0, 4, 0xDEAD_BEEF), 0xDEAD_BEEF);
    }

    #[test]
    fn generic_reg_bits_subregister_and_labels() {
        let g = GenericReg {
            space: AddressSpaceKind::SystemIo,
            bit_width: 32,
            bit_offset: 0,
            access_size: 0,
            address: 0x1800,
        };
        assert_eq!(g.bits(), 32);
        let sub = g.part(2, 2);
        assert_eq!(sub.address, 0x1802);
        assert_eq!(sub.bit_width, 16);
        assert_eq!(sub.access_size, 2);
        assert_eq!(sub.bits(), 16);
        assert_eq!(GenericReg::label(Some(&g)), ("io", 0x1800));
        assert_eq!(GenericReg::label(None), ("none", 0));

        let pci_g = GenericReg {
            space: AddressSpaceKind::PciConfigSpace,
            bit_width: 8,
            bit_offset: 0,
            access_size: 1,
            address: (7u64 << 32) | (3u64 << 16) | 0x48,
        };
        assert_eq!(pci_g.pci_dev_func_offset(), (7, 3, 0x48));
        assert_eq!(GenericReg::label(Some(&pci_g)), ("pci", pci_g.address));
    }

    #[test]
    fn s5_packing_and_pm1_sleep_register_encoding() {
        let packed = pack_s5(5, 7);
        assert_eq!(unpack_s5(packed), Some((5, 7)));
        assert_eq!(unpack_s5(S5_UNKNOWN), None);
        assert_eq!(pack_s5_from_fw(u64::MAX), None);
        assert_eq!(pack_s5_from_fw(0x0503), Some(pack_s5(3, 5)));

        let (prep, enter) = pm1_sleep_writes(PM1_SCI_EN | (2 << 10) | PM1_SLP_EN, 5);
        assert_eq!(prep, PM1_SCI_EN | (5 << 10));
        assert_eq!(enter, PM1_SCI_EN | (5 << 10) | PM1_SLP_EN);
        assert_eq!(hw_reduced_sleep_value(5), (5 << 2) | (1 << 5));
    }

    #[test]
    fn firmware_window_memory_refusal_and_hhdm_walk() {
        assert!(memmap_entry_refused(0, 0x1000, 0x2000, 0x1500, 0x1504, false));
        assert!(!memmap_entry_refused(2, 0x4000, 0x1000, 0x4000, 0x4008, false));
        assert!(memmap_entry_refused(2, 0x4000, 0x1000, 0x4000, 0x4008, true));
        assert!(!memmap_entry_refused(1, 0x8000, 0x1000, 0x8000, 0x8004, true));
        assert!(!memmap_entry_refused(0, 0x1000, 0x1000, 0x2000, 0x2004, true));

        let hhdm = 0xffff_8000_0000_0000u64;
        let phys = 0x0020_1234u64;
        let va = hhdm + phys;
        assert_eq!(hhdm_identity_walk_step(0x1000 | 1, va, phys, 39), None);
        assert_eq!(hhdm_identity_walk_step(0x0020_0000 | 1 | (1 << 7), va, phys, 21), Some(true));
        assert_eq!(hhdm_identity_walk_step(0x0040_0000 | 1 | (1 << 7), va, phys, 21), Some(false));
        assert_eq!(hhdm_identity_walk_step(0, va, phys, 12), Some(false));
    }

    #[test]
    fn fw_io_mem_pci_and_table_chunk_decoders() {
        assert_eq!(
            decode_fw_io(0x01_02_03F8),
            Some(FwIoRequest { port: 0x03F8, width: 2, write: true })
        );
        assert_eq!(decode_fw_io(0x00_08_03F8), None);

        assert_eq!(
            decode_fw_mem(0xFED0_0008, 0x01_08),
            Some(FwMemRequest { address: 0xFED0_0008, width: 8, write: true })
        );
        assert_eq!(decode_fw_mem(0xFED0_0002, 0x00_04), None);

        let pci_arg = (1u64 << 32) | (2u64 << 24) | (5u64 << 19) | (3u64 << 16) | 0x010;
        assert_eq!(
            decode_fw_pci(pci_arg, 0x00_04),
            Some(FwPciRequest {
                segment: 1,
                bus: 2,
                device: 5,
                function: 3,
                offset: 0x10,
                width: 4,
                write: false,
            })
        );
        assert_eq!(decode_fw_pci(0xFFE, 0x00_04), None);

        let data = b"FACP_TEST_PAYLOAD";
        let chunk = pack_table_chunk(data.len() as u32, SIG_FACP, 4, |i| data[i as usize]);
        assert_eq!(chunk[0], data.len() as u64 | ((SIG_FACP as u64) << 32));
        assert_eq!(chunk[1].to_le_bytes(), *b"_TEST_PA");
        assert_eq!(&chunk[2].to_le_bytes()[..5], b"YLOAD");
        assert_eq!(&chunk[2].to_le_bytes()[5..], &[0, 0, 0]);
        assert_eq!(chunk[3], 0);
    }

    #[test]
    fn hwp_cppc_profile_and_idle_packing() {
        let hwp = build_hwp_config(1 << 10, 0x05_00_00_28, 1);
        assert_eq!(hwp.highest, 0x28);
        assert!(hwp.has_epp);
        assert_eq!(hwp.request_msr, 0x05 | (0x28 << 8) | (0x80 << 24));
        assert_eq!(update_epp_msr_value(hwp.request_msr, 2), 0x05 | (0x28 << 8) | (0xC0 << 24));

        let cppc_awake = build_cppc_config(0xFF_00_00_10, 0, false);
        assert_eq!(cppc_awake.highest, 0xFF);
        assert_eq!(cppc_awake.request_msr, 0xFF | (0x10 << 8));
        let cppc_sleep = build_cppc_config(0xFF_00_00_10, 0, true);
        assert_eq!(cppc_sleep.request_msr, 0xFF | (0x10 << 8) | (0xFF << 24));

        let idle_arg = 2u64 | (150u64 << 8) | (0x20u64 << 32);
        assert_eq!(
            decode_fw_idle(idle_arg, true, true),
            Some(FwIdleState { kind: 2, latency_us: 150, hint: 0x20 })
        );
        assert_eq!(decode_fw_idle(idle_arg, false, true), None);
        assert_eq!(decode_fw_idle(2u64 | (1001u64 << 8), true, true), None);

        let packed = pack_idle_state(0x31, 250, 3);
        assert_eq!(unpack_idle_state(packed), (0x31, 250, 3));
        assert_eq!(elapsed_periodic_us(800, 300, 1000), 500);
        assert_eq!(elapsed_periodic_us(200, 900, 1000), 300);
    }

    #[test]
    fn power_shutdown_profile_and_button_state_machines() {
        let sm = PowerShutdownState::new();
        assert!(sm.is_idle());
        assert!(!sm.mark_ready(true));
        assert!(sm.begin(2, 100, 50));
        assert!(!sm.begin(2, 101, 50)); // already active
        assert_eq!(sm.poll(120), None);
        assert!(sm.mark_ready(true));
        assert_eq!(
            sm.poll(125),
            Some(ShutdownTrigger { kind: 2, flushed_label: "flushed", late: false })
        );
        assert_eq!(sm.poll(200), None); // triggers only once

        let prof = ProfileState::new(1);
        prof.set_epp_msr(0x774);
        assert_eq!(prof.take_local_apply(0), None); // epoch 0 already matches
        assert_eq!(prof.set_profile(3, 2), None);
        assert_eq!(prof.set_profile(2, 2), Some(0x774));
        assert_eq!(prof.take_local_apply(0), Some((0x774, 2)));
        assert_eq!(prof.take_local_apply(0), None);
        assert!(prof.set_sleeping(true));
        assert!(!prof.set_sleeping(true));
        assert_eq!(prof.take_local_apply(0), Some((0x774, 2)));

        let bs = ButtonAndSensorState::new();
        assert!(!bs.on_power_button()); // unclaimed -> kernel shuts down
        bs.claim_button();
        assert!(bs.on_power_button()); // first press goes to desktop
        assert!(!bs.on_power_button()); // second unconsumed press shuts down
        assert!(bs.take_or_peek_button(false));
        assert!(bs.take_or_peek_button(true));
        assert!(!bs.take_or_peek_button(false));
        assert!(bs.sensor_events_changed((1 << 2) | (0 << 26)));
        assert!(!bs.sensor_events_changed((1 << 2) | (0 << 26)));
    }

    #[test]
    fn control_queue_inventory_sensor_patching_and_page_align() {
        let mut q = ControlQueue::new();
        for i in 0..8u64 {
            assert!(q.push(0x1_0000 | i));
        }
        assert!(!q.push(99));
        for i in 0..8u64 {
            assert_eq!(q.pop(), Some(i));
        }
        assert_eq!(q.pop(), None);

        let inv = decode_fw_inventory(1 | (2 << 8) | (3 << 16) | (4 << 24) | (1 << 32), 0x0502);
        assert_eq!(
            inv,
            InventoryUpdate {
                batteries: 1,
                lids: 2,
                thermal_zones: 3,
                i2c_hid: 4,
                aml_present: true,
                s5_packed: Some(pack_s5(2, 5)),
            }
        );

        let patched = patch_sensor_status_word(0xFFFF_FFFF, 2, true, true);
        assert_eq!((patched >> 20) & 7, 3);
        assert_eq!((patched >> 24) & 1, 1);
        assert_eq!((patched >> 25) & 1, 1);
        assert_eq!(extract_sensor_events((2 << 2) | (5 << 26)), (2, 5));
        assert_eq!(critical_shutdown_reason(true, true), Some("thermal_critical"));
        assert_eq!(critical_shutdown_reason(false, true), Some("battery_critical"));
        assert_eq!(critical_shutdown_reason(false, false), None);
        assert_eq!(page_align_span(0x1234, 0x100), Some((0x1000, 0x1000, 0x234)));
        assert_eq!(page_align_span(u64::MAX - 10, 100), None);

        let perf = CorePerfTable::new();
        assert_eq!(perf.get(3), 0);
        perf.set(3, 0x2A);
        assert_eq!(perf.get(3), 0x2A);
        assert_eq!(perf.get(300), 0);

        let usage: IdleUsageTable<4, 4> = IdleUsageTable::new();
        usage.record(0, None);
        usage.record(1, None);
        usage.record(2, Some(0));
        usage.record(3, Some(1));
        assert_eq!(usage.sum(), [2, 1, 1, 0]);
    }
}
