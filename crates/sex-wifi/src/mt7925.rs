// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! MediaTek MT7925 / MT7927 Wi-Fi 7 hardware bring-up primitives for SexOS.
//!
//! Targets the discrete M.2 Wi-Fi 7 cards found in AMD Strix Halo laptops such
//! as the ASUS TUF Gaming A14 (`14c3:0717`, AMD RZ717 / MT7925 variant) as well
//! as reference MT7925 (`14c3:7925`) and MT7927 (`14c3:7927`) devices.
//!
//! This module is pure `#![no_std]`, zero-allocation, and `#![forbid(unsafe_code)]`.
//! It provides:
//! - PCI vendor/device identification (`Mt7925Chip`, `PCI_DEVICES`),
//! - fixed 16-byte little-endian WFDMA scatter/gather descriptors (`WfdmaDesc`),
//! - a const-generic power-of-2 WFDMA ring state machine (`WfdmaRing`),
//! - MediaTek MCU firmware trailer/section parsing and validation (`parse_mcu_fw_trailer`),
//! - MCU command TXD v2 wire header serialization (`McuCmdHeader`).

/// MediaTek PCI vendor ID (`14c3`).
pub const VENDOR_MEDIATEK: u16 = 0x14c3;

/// PCI device ID for reference MediaTek MT7925 (`14c3:7925`).
pub const DEVICE_MT7925: u16 = 0x7925;
/// PCI device ID for MediaTek MT7927 / RZ738 320 MHz (`14c3:7927`).
pub const DEVICE_MT7927: u16 = 0x7927;
/// PCI device ID for ASUS TUF A14 Strix Halo / AMD RZ717 MT7925 variant (`14c3:0717`).
pub const DEVICE_MT7925_A14: u16 = 0x0717;

/// Silicon chip ID recorded in MediaTek MT7925 firmware trailers.
pub const CHIP_ID_MT7925: u32 = 0x7925;
/// Silicon chip ID recorded in MediaTek MT7927 firmware trailers.
pub const CHIP_ID_MT7927: u32 = 0x7927;

/// Fixed wire size of one WFDMA scatter/gather descriptor in bytes.
pub const WFDMA_DESC_BYTES: usize = 16;
/// Required DMA buffer alignment in bytes for WFDMA transfers.
pub const WFDMA_DMA_ALIGN: u64 = 4;
/// Required alignment in bytes for a WFDMA descriptor ring base address.
pub const WFDMA_RING_ALIGN: u64 = 16;
/// Maximum scatter/gather segment length (`sdl0` is 14 bits: `0..=16383`).
pub const WFDMA_MAX_SDL0: u16 = 0x3fff;
/// Maximum high-address nibble (`sdp0_hi` is 4 bits: `0..=15`, 36-bit DMA).
pub const WFDMA_MAX_SDP0_HI: u8 = 0x0f;
/// Maximum 36-bit physical/DMA address supported by MT7925 WFDMA (`64 GiB - 1`).
pub const WFDMA_MAX_DMA_ADDR: u64 = 0x000f_ffff_ffff;

/// `ctrl` bit 31: DMA Done (written by hardware on completion, or set by driver on free RX slots).
pub const WFDMA_CTRL_DDONE: u32 = 1 << 31;
/// `ctrl` bit 30: Last Segment 0.
pub const WFDMA_CTRL_LS0: u32 = 1 << 30;
/// `ctrl` bits `[29:16]`: Scatter/Gather Data Length 0 (14-bit).
pub const WFDMA_CTRL_SDL0_SHIFT: u32 = 16;
pub const WFDMA_CTRL_SDL0_MASK: u32 = 0x3fff << WFDMA_CTRL_SDL0_SHIFT;
/// `ctrl` bits `[3:0]`: High 4 bits `[35:32]` of 36-bit `sdp0` DMA address.
pub const WFDMA_CTRL_SDP0_HI_MASK: u32 = 0x0000_000f;

/// Magic word `"MT79"` (`0x4d54_3739`) at the start of `McuFwTrailer`.
pub const MCU_FW_MAGIC: u32 = 0x4d54_3739;
/// Supported MediaTek firmware trailer format version.
pub const MCU_FW_FORMAT_VERSION: u8 = 2;
/// Maximum number of flash/RAM regions allowed in a single MCU firmware image.
pub const MCU_FW_MAX_REGIONS: usize = 8;
/// Fixed byte size of `McuFwTrailer` at the end of a firmware image.
pub const MCU_FW_TRAILER_BYTES: usize = 48;
/// Fixed byte size of each `McuFwRegion` descriptor preceding the trailer.
pub const MCU_FW_REGION_DESC_BYTES: usize = 24;

/// Fixed wire size of an MCU command TXD v2 header in bytes.
pub const MCU_CMD_HEADER_BYTES: usize = 32;
/// Maximum MCU command payload bytes fitting in one WFDMA descriptor (`WFDMA_MAX_SDL0 - 32`).
pub const MCU_CMD_MAX_PAYLOAD: usize = WFDMA_MAX_SDL0 as usize - MCU_CMD_HEADER_BYTES;
/// MCU packet type identifier (`0xa0` = host-to-MCU command).
pub const MCU_PKT_TYPE_CMD: u8 = 0xa0;
/// TXD version 2 tag stored in `option`.
pub const MCU_TXD_VERSION_V2: u32 = 2;
/// Port/queue ID for normal WM (Wi-Fi Management) MCU commands.
pub const MCU_PQ_ID_WM: u16 = 0x8000;
/// Port/queue ID for Firmware Download (FWDL) commands.
pub const MCU_PQ_ID_FWDL: u16 = 0xf000;

/// Supported MediaTek Wi-Fi 7 PCIe chip variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mt7925Chip {
    /// Reference MediaTek MT7925 (`14c3:7925`), 160 MHz 2x2 Wi-Fi 7.
    Mt7925,
    /// MediaTek MT7927 / AMD RZ738 (`14c3:7927`), 320 MHz 2x2 Wi-Fi 7.
    Mt7927,
    /// ASUS TUF A14 Strix Halo / AMD RZ717 OEM variant (`14c3:0717`).
    Mt7925A14,
}

/// Static PCI device descriptor entry for hardware probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDeviceEntry {
    pub vendor_id: u16,
    pub device_id: u16,
    pub chip: Mt7925Chip,
    pub name: &'static str,
}

/// PCI device table for MediaTek MT7925/MT7927 Wi-Fi 7 adapters.
pub const PCI_DEVICES: &[PciDeviceEntry] = &[
    PciDeviceEntry {
        vendor_id: VENDOR_MEDIATEK,
        device_id: DEVICE_MT7925,
        chip: Mt7925Chip::Mt7925,
        name: "MediaTek MT7925 Wi-Fi 7",
    },
    PciDeviceEntry {
        vendor_id: VENDOR_MEDIATEK,
        device_id: DEVICE_MT7927,
        chip: Mt7925Chip::Mt7927,
        name: "MediaTek MT7927 Wi-Fi 7",
    },
    PciDeviceEntry {
        vendor_id: VENDOR_MEDIATEK,
        device_id: DEVICE_MT7925_A14,
        chip: Mt7925Chip::Mt7925A14,
        name: "MediaTek MT7925 / RZ717 Wi-Fi 7 (TUF A14)",
    },
];

/// Returns `true` if `(vendor_id, device_id)` is claimed by the MT7925 driver.
pub fn claims(vendor_id: u16, device_id: u16) -> bool {
    Mt7925Chip::identify(vendor_id, device_id).is_some()
}

impl Mt7925Chip {
    /// Identifies a supported MediaTek Wi-Fi 7 chip from PCI vendor/device IDs.
    pub fn identify(vendor_id: u16, device_id: u16) -> Option<Self> {
        if vendor_id != VENDOR_MEDIATEK {
            return None;
        }
        PCI_DEVICES
            .iter()
            .find(|entry| entry.device_id == device_id)
            .map(|entry| entry.chip)
    }

    /// PCI device ID associated with this chip variant.
    pub const fn device_id(self) -> u16 {
        match self {
            Self::Mt7925 => DEVICE_MT7925,
            Self::Mt7927 => DEVICE_MT7927,
            Self::Mt7925A14 => DEVICE_MT7925_A14,
        }
    }

    /// Silicon chip ID expected in MCU firmware trailers.
    ///
    /// Both `Mt7925` (`14c3:7925`) and `Mt7925A14` (`14c3:0717`) share the
    /// MT7925 silicon family (`0x7925`).
    pub const fn chip_id(self) -> u32 {
        match self {
            Self::Mt7925 | Self::Mt7925A14 => CHIP_ID_MT7925,
            Self::Mt7927 => CHIP_ID_MT7927,
        }
    }

    /// Human-readable adapter name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mt7925 => "MediaTek MT7925 Wi-Fi 7",
            Self::Mt7927 => "MediaTek MT7927 Wi-Fi 7",
            Self::Mt7925A14 => "MediaTek MT7925 / RZ717 Wi-Fi 7 (TUF A14)",
        }
    }

    /// Maximum supported channel bandwidth in MHz (160 MHz for MT7925, 320 MHz for MT7927).
    pub const fn max_bandwidth_mhz(self) -> u16 {
        match self {
            Self::Mt7925 | Self::Mt7925A14 => 160,
            Self::Mt7927 => 320,
        }
    }

    /// Expected RAM MCU firmware image path in the firmware store.
    pub const fn firmware_name(self) -> &'static str {
        match self {
            Self::Mt7925 | Self::Mt7925A14 => "mediatek/mt7925/WIFI_RAM_CODE_MT7925_1_1.bin",
            Self::Mt7927 => "mediatek/mt7927/WIFI_RAM_CODE_MT7927_1_1.bin",
        }
    }

    /// Expected ROM patch firmware image path in the firmware store.
    pub const fn patch_name(self) -> &'static str {
        match self {
            Self::Mt7925 | Self::Mt7925A14 => "mediatek/mt7925/WIFI_MT7925_PATCH_MCU_1_1_hdr.bin",
            Self::Mt7927 => "mediatek/mt7927/WIFI_MT7927_PATCH_MCU_1_1_hdr.bin",
        }
    }
}

/// Errors produced by MT7925 descriptor, ring, firmware, and command builders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mt7925Error {
    /// Transfer length is zero; WFDMA descriptors require at least 1 byte.
    ZeroLengthTransfer,
    /// Transfer length exceeds the 14-bit `sdl0` limit (`16383` bytes).
    TransferTooLong { len: usize, max: usize },
    /// DMA address is not 4-byte aligned.
    UnalignedDmaAddr(u64),
    /// DMA address or `addr + len - 1` exceeds the 36-bit WFDMA address space.
    DmaAddrOverflow(u64),
    /// Descriptor byte slice had an invalid length (expected 16 bytes).
    BadDescriptorSliceLen(usize),
    /// Ring capacity is invalid (must be a power of 2 and at least 2).
    InvalidRingCapacity(usize),
    /// Ring has no available descriptor slots.
    RingFull,
    /// Ring has no in-flight descriptors to complete.
    RingEmpty,
    /// Ring slot index is out of range.
    InvalidSlotIndex(usize),
    /// Firmware image is smaller than the trailer/region table or a region extends past EOF.
    FwTruncated,
    /// Firmware trailer magic word did not match `MCU_FW_MAGIC`.
    FwBadMagic(u32),
    /// Firmware trailer format version is unsupported.
    FwUnsupportedFormat(u8),
    /// Firmware chip ID did not match a known or expected chip.
    FwChipMismatch { expected: u32, found: u32 },
    /// Firmware image declared zero regions.
    FwEmptyRegions,
    /// Firmware image declared more than `MCU_FW_MAX_REGIONS` regions.
    FwTooManyRegions(u8),
    /// Firmware payload length in trailer does not match image layout.
    FwLengthMismatch,
    /// Firmware trailer CRC-32 mismatch.
    FwBadChecksum,
    /// Firmware region CRC-32 mismatch at the given region index.
    FwBadRegionChecksum(usize),
    /// Firmware region has invalid kind, zero length, or invalid offset/length.
    FwMalformedRegion(usize),
    /// Firmware region target address or file offset overflows 32-bit/address bounds.
    FwRegionOverflow(usize),
    /// Two firmware regions overlap in MCU address space or image payload space.
    FwOverlappingRegions(usize, usize),
    /// Provided output buffer is too small for encoding.
    BufferTooSmall { needed: usize, available: usize },
    /// MCU command header field or payload length is invalid.
    InvalidMcuHeader,
    /// Payload slice length does not match `McuCmdHeader::payload_len`.
    McuPayloadLenMismatch { header: u16, actual: usize },
}

/// Fixed-layout 16-byte WFDMA scatter/gather descriptor.
///
/// Wire layout (all fields little-endian):
/// - `[0..4]`: `sdp0` — low 32 bits of DMA buffer 0 physical address.
/// - `[4..8]`: `ctrl` — `[31]=ddone`, `[30]=ls0`, `[29:16]=sdl0`, `[3:0]=sdp0_hi`.
/// - `[8..12]`: `sdp1_info` — secondary buffer pointer or hardware info word.
/// - `[12..16]`: `ctrl2` — secondary control/token metadata word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct WfdmaDesc {
    sdp0: u32,
    ctrl: u32,
    sdp1_info: u32,
    ctrl2: u32,
}

impl WfdmaDesc {
    /// Creates an all-zero empty descriptor.
    pub const fn empty() -> Self {
        Self {
            sdp0: 0,
            ctrl: 0,
            sdp1_info: 0,
            ctrl2: 0,
        }
    }

    /// Constructs a validated WFDMA descriptor for a single DMA buffer segment.
    ///
    /// Checks:
    /// - `len` is non-zero and `<= WFDMA_MAX_SDL0` (`16383`),
    /// - `dma_addr` is 4-byte aligned (`dma_addr & 3 == 0`),
    /// - `dma_addr` and `dma_addr + len - 1` fit in the 36-bit DMA space (`<= 0x000f_ffff_ffff`).
    pub fn new(
        dma_addr: u64,
        len: u16,
        ls0: bool,
        ddone: bool,
        sdp1_info: u32,
        ctrl2: u32,
    ) -> Result<Self, Mt7925Error> {
        validate_dma_segment(dma_addr, len)?;
        let sdp0 = dma_addr as u32;
        let sdp0_hi = ((dma_addr >> 32) as u32) & WFDMA_CTRL_SDP0_HI_MASK;
        let mut ctrl = sdp0_hi | ((u32::from(len) << WFDMA_CTRL_SDL0_SHIFT) & WFDMA_CTRL_SDL0_MASK);
        if ls0 {
            ctrl |= WFDMA_CTRL_LS0;
        }
        if ddone {
            ctrl |= WFDMA_CTRL_DDONE;
        }
        Ok(Self {
            sdp0,
            ctrl,
            sdp1_info,
            ctrl2,
        })
    }

    /// Constructs a descriptor directly from raw 32-bit fields after validating bounds.
    ///
    /// Rejects non-zero reserved bits in `ctrl` outside `[ddone, ls0, sdl0, sdp0_hi]`,
    /// zero `sdl0`, and 36-bit DMA address overflow if `sdl0` pushes past `WFDMA_MAX_DMA_ADDR`.
    pub fn from_raw_checked(
        sdp0: u32,
        sdl0: u16,
        ls0: bool,
        ddone: bool,
        sdp0_hi: u8,
        sdp1_info: u32,
        ctrl2: u32,
    ) -> Result<Self, Mt7925Error> {
        if sdl0 == 0 {
            return Err(Mt7925Error::ZeroLengthTransfer);
        }
        if sdl0 > WFDMA_MAX_SDL0 {
            return Err(Mt7925Error::TransferTooLong {
                len: usize::from(sdl0),
                max: usize::from(WFDMA_MAX_SDL0),
            });
        }
        if sdp0_hi > WFDMA_MAX_SDP0_HI {
            let overflow_addr = (u64::from(sdp0_hi) << 32) | u64::from(sdp0);
            return Err(Mt7925Error::DmaAddrOverflow(overflow_addr));
        }
        let dma_addr = (u64::from(sdp0_hi) << 32) | u64::from(sdp0);
        Self::new(dma_addr, sdl0, ls0, ddone, sdp1_info, ctrl2)
    }

    /// Low 32 bits of DMA buffer 0 address.
    pub const fn sdp0(self) -> u32 {
        self.sdp0
    }

    /// Raw 32-bit `ctrl` word.
    pub const fn ctrl(self) -> u32 {
        self.ctrl
    }

    /// Secondary pointer / info word (`sdp1` or hardware metadata).
    pub const fn sdp1_info(self) -> u32 {
        self.sdp1_info
    }

    /// Secondary control word (`ctrl2`).
    pub const fn ctrl2(self) -> u32 {
        self.ctrl2
    }

    /// High 4 bits (`[35:32]`) of `sdp0` extracted from `ctrl`.
    pub const fn sdp0_hi(self) -> u8 {
        (self.ctrl & WFDMA_CTRL_SDP0_HI_MASK) as u8
    }

    /// Reconstructed 36-bit physical/DMA address (`sdp0_hi << 32 | sdp0`).
    pub const fn dma_addr(self) -> u64 {
        ((self.sdp0_hi() as u64) << 32) | (self.sdp0 as u64)
    }

    /// Transfer byte length (`sdl0`) extracted from `ctrl[29:16]`.
    pub const fn sdl0(self) -> u16 {
        ((self.ctrl & WFDMA_CTRL_SDL0_MASK) >> WFDMA_CTRL_SDL0_SHIFT) as u16
    }

    /// Last-segment flag (`ctrl[30]`).
    pub const fn ls0(self) -> bool {
        (self.ctrl & WFDMA_CTRL_LS0) != 0
    }

    /// DMA-done flag (`ctrl[31]`).
    pub const fn ddone(self) -> bool {
        (self.ctrl & WFDMA_CTRL_DDONE) != 0
    }

    /// Updates the `ddone` bit in place.
    pub fn set_ddone(&mut self, ddone: bool) {
        if ddone {
            self.ctrl |= WFDMA_CTRL_DDONE;
        } else {
            self.ctrl &= !WFDMA_CTRL_DDONE;
        }
    }

    /// Updates `sdl0` in place with checked bounds (`1..=WFDMA_MAX_SDL0`).
    pub fn set_sdl0(&mut self, len: u16) -> Result<(), Mt7925Error> {
        if len == 0 {
            return Err(Mt7925Error::ZeroLengthTransfer);
        }
        if len > WFDMA_MAX_SDL0 {
            return Err(Mt7925Error::TransferTooLong {
                len: usize::from(len),
                max: usize::from(WFDMA_MAX_SDL0),
            });
        }
        let end = self
            .dma_addr()
            .checked_add(u64::from(len) - 1)
            .ok_or(Mt7925Error::DmaAddrOverflow(self.dma_addr()))?;
        if end > WFDMA_MAX_DMA_ADDR {
            return Err(Mt7925Error::DmaAddrOverflow(end));
        }
        self.ctrl = (self.ctrl & !WFDMA_CTRL_SDL0_MASK)
            | ((u32::from(len) << WFDMA_CTRL_SDL0_SHIFT) & WFDMA_CTRL_SDL0_MASK);
        Ok(())
    }

    /// Serializes the descriptor into its 16-byte little-endian hardware representation.
    pub const fn to_le_bytes(self) -> [u8; WFDMA_DESC_BYTES] {
        let w0 = self.sdp0.to_le_bytes();
        let w1 = self.ctrl.to_le_bytes();
        let w2 = self.sdp1_info.to_le_bytes();
        let w3 = self.ctrl2.to_le_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    }

    /// Deserializes a 16-byte little-endian hardware descriptor without `unsafe`.
    pub const fn from_le_bytes(bytes: [u8; WFDMA_DESC_BYTES]) -> Self {
        let sdp0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let ctrl = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let sdp1_info = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let ctrl2 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        Self {
            sdp0,
            ctrl,
            sdp1_info,
            ctrl2,
        }
    }

    /// Deserializes a descriptor from a slice, requiring exactly 16 bytes.
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, Mt7925Error> {
        let fixed: [u8; WFDMA_DESC_BYTES] = bytes
            .try_into()
            .map_err(|_| Mt7925Error::BadDescriptorSliceLen(bytes.len()))?;
        Ok(Self::from_le_bytes(fixed))
    }
}

fn validate_dma_segment(dma_addr: u64, len: u16) -> Result<(), Mt7925Error> {
    if len == 0 {
        return Err(Mt7925Error::ZeroLengthTransfer);
    }
    if len > WFDMA_MAX_SDL0 {
        return Err(Mt7925Error::TransferTooLong {
            len: usize::from(len),
            max: usize::from(WFDMA_MAX_SDL0),
        });
    }
    if dma_addr & (WFDMA_DMA_ALIGN - 1) != 0 {
        return Err(Mt7925Error::UnalignedDmaAddr(dma_addr));
    }
    let end = dma_addr
        .checked_add(u64::from(len) - 1)
        .ok_or(Mt7925Error::DmaAddrOverflow(dma_addr))?;
    if end > WFDMA_MAX_DMA_ADDR {
        return Err(Mt7925Error::DmaAddrOverflow(end));
    }
    Ok(())
}

/// Zero-allocation WFDMA descriptor ring state machine of power-of-2 capacity `N`.
///
/// Tracks `head` (CPU write index), `tail` (DMA completion index), and `count`
/// (in-flight entries) with wraparound using `N - 1` bitmasking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WfdmaRing<const N: usize> {
    descs: [WfdmaDesc; N],
    head: usize,
    tail: usize,
    count: usize,
}

impl<const N: usize> Default for WfdmaRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> WfdmaRing<N> {
    /// Creates an empty WFDMA ring of capacity `N`.
    ///
    /// Fails at compile time if `N < 2` or `N` is not a power of 2.
    pub const fn new() -> Self {
        const {
            assert!(
                N >= 2 && N.is_power_of_two(),
                "WfdmaRing capacity N must be a power of 2 and at least 2"
            );
        }
        Self {
            descs: [WfdmaDesc::empty(); N],
            head: 0,
            tail: 0,
            count: 0,
        }
    }

    /// Checked constructor returning `Err(InvalidRingCapacity(N))` if `N` is not a power of 2 >= 2.
    pub fn try_new() -> Result<Self, Mt7925Error> {
        if N < 2 || !N.is_power_of_two() {
            return Err(Mt7925Error::InvalidRingCapacity(N));
        }
        Ok(Self {
            descs: [WfdmaDesc::empty(); N],
            head: 0,
            tail: 0,
            count: 0,
        })
    }

    /// Fixed ring capacity (`N`).
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Number of descriptors currently queued / in flight (`0..=N`).
    pub const fn in_flight(&self) -> usize {
        self.count
    }

    /// Number of free descriptor slots available to enqueue (`N - in_flight()`).
    pub const fn available(&self) -> usize {
        N - self.count
    }

    /// Returns `true` when no descriptors are in flight.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns `true` when all `N` descriptor slots are in flight.
    pub const fn is_full(&self) -> bool {
        self.count == N
    }

    /// Next descriptor slot index to be written by the CPU (`CPU_IDX`).
    pub const fn cpu_idx(&self) -> usize {
        self.head
    }

    /// Oldest in-flight descriptor slot index awaiting completion (`DMA_IDX`).
    pub const fn dma_idx(&self) -> usize {
        self.tail
    }

    /// Enqueues one DMA buffer segment at `head` and returns the slot index written.
    pub fn enqueue(&mut self, dma_addr: u64, len: u16, ls0: bool) -> Result<usize, Mt7925Error> {
        self.enqueue_with_info(dma_addr, len, ls0, 0, 0)
    }

    /// Enqueues one DMA buffer segment with explicit `sdp1_info` and `ctrl2` metadata.
    pub fn enqueue_with_info(
        &mut self,
        dma_addr: u64,
        len: u16,
        ls0: bool,
        sdp1_info: u32,
        ctrl2: u32,
    ) -> Result<usize, Mt7925Error> {
        if self.count >= N {
            return Err(Mt7925Error::RingFull);
        }
        let desc = WfdmaDesc::new(dma_addr, len, ls0, false, sdp1_info, ctrl2)?;
        let slot = self.head;
        self.descs[slot] = desc;
        self.head = (self.head + 1) & N.wrapping_sub(1);
        self.count += 1;
        Ok(slot)
    }

    /// Completes and pops the oldest in-flight descriptor at `tail`.
    ///
    /// Returns `Err(Mt7925Error::RingEmpty)` if no descriptors are in flight.
    pub fn complete_next(&mut self) -> Result<WfdmaDesc, Mt7925Error> {
        if self.count == 0 {
            return Err(Mt7925Error::RingEmpty);
        }
        let slot = self.tail;
        let desc = self.descs[slot];
        self.descs[slot] = WfdmaDesc::empty();
        self.tail = (self.tail + 1) & N.wrapping_sub(1);
        self.count -= 1;
        Ok(desc)
    }

    /// Completes the oldest in-flight descriptor only if its hardware `ddone` bit is set.
    pub fn complete_if_done(&mut self) -> Result<Option<WfdmaDesc>, Mt7925Error> {
        if self.count == 0 {
            return Ok(None);
        }
        if !self.descs[self.tail].ddone() {
            return Ok(None);
        }
        self.complete_next().map(Some)
    }

    /// Simulates or records hardware DMA completion writeback on descriptor `slot`.
    ///
    /// Rejects out-of-range or idle (not currently in-flight) slots, and rejects
    /// `actual_len` larger than the queued descriptor's `sdl0` buffer size.
    pub fn mark_hw_done(&mut self, slot: usize, actual_len: Option<u16>) -> Result<(), Mt7925Error> {
        if slot >= N || (slot.wrapping_sub(self.tail) & N.wrapping_sub(1)) >= self.count {
            return Err(Mt7925Error::InvalidSlotIndex(slot));
        }
        if let Some(len) = actual_len {
            let queued = self.descs[slot].sdl0();
            if len > queued {
                return Err(Mt7925Error::TransferTooLong {
                    len: usize::from(len),
                    max: usize::from(queued),
                });
            }
            self.descs[slot].set_sdl0(len)?;
        }
        self.descs[slot].set_ddone(true);
        Ok(())
    }

    /// Borrows the descriptor at `slot` (`0..N`).
    pub fn descriptor(&self, slot: usize) -> Option<&WfdmaDesc> {
        self.descs.get(slot)
    }

    /// Resets the ring to empty and zeroes all descriptor slots.
    pub fn reset(&mut self) {
        self.descs = [WfdmaDesc::empty(); N];
        self.head = 0;
        self.tail = 0;
        self.count = 0;
    }
}

/// Target memory space of an MCU firmware region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McuRegionKind {
    /// MCU SRAM / ILM / DLM / EMI RAM section (`0`).
    Ram = 0,
    /// MCU flash / ROM section (`1`).
    Flash = 1,
    /// ROM patch section (`2`).
    Patch = 2,
}

impl McuRegionKind {
    fn from_u8(raw: u8, idx: usize) -> Result<Self, Mt7925Error> {
        match raw {
            0 => Ok(Self::Ram),
            1 => Ok(Self::Flash),
            2 => Ok(Self::Patch),
            _ => Err(Mt7925Error::FwMalformedRegion(idx)),
        }
    }
}

/// Specification used to serialize an MCU firmware region into a test/image buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McuRegionSpec {
    pub addr: u32,
    pub kind: McuRegionKind,
    pub feature_set: u8,
    pub decomp_len: u32,
}

/// Parsed and validated MCU firmware region descriptor pointing into the firmware slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McuFwRegion<'a> {
    pub addr: u32,
    pub len: u32,
    pub offset: u32,
    pub checksum: u32,
    pub kind: McuRegionKind,
    pub feature_set: u8,
    pub decomp_len: u32,
    pub data: &'a [u8],
}

/// Parsed MediaTek MCU firmware trailer metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McuFwTrailer {
    pub chip_id: u32,
    pub eco_code: u8,
    pub n_region: u8,
    pub format_ver: u8,
    pub format_flag: u8,
    pub fw_ver: [u8; 10],
    pub build_date: [u8; 16],
    pub total_payload_len: u32,
    pub trailer_crc: u32,
}

/// Parsed and verified MediaTek MCU firmware image (borrowed, zero-allocation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McuFwImage<'a> {
    pub trailer: McuFwTrailer,
    regions: [Option<McuFwRegion<'a>>; MCU_FW_MAX_REGIONS],
    region_count: usize,
}

impl<'a> McuFwImage<'a> {
    /// Number of validated regions (`1..=MCU_FW_MAX_REGIONS`).
    pub const fn region_count(&self) -> usize {
        self.region_count
    }

    /// Returns the validated region at `index`, if present.
    pub fn region(&self, index: usize) -> Option<&McuFwRegion<'a>> {
        if index < self.region_count {
            self.regions[index].as_ref()
        } else {
            None
        }
    }

    /// Iterates over all validated firmware regions in table order.
    pub fn regions(&self) -> impl Iterator<Item = &McuFwRegion<'a>> {
        self.regions[..self.region_count]
            .iter()
            .filter_map(|slot| slot.as_ref())
    }
}

/// Standard IEEE 802.3 CRC-32 (`0xedb8_8320`), pure `#![no_std]` and zero-allocation.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn read_u16_le(buf: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([buf[at], buf[at + 1]])
}

fn read_u32_le(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

fn ranges_overlap_u32(a_start: u32, a_len: u32, b_start: u32, b_len: u32) -> Option<bool> {
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    Some(a_start < b_end && b_start < a_end)
}

fn ranges_overlap_usize(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> Option<bool> {
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    Some(a_start < b_end && b_start < a_end)
}

/// Parses and validates a MediaTek MCU firmware image from its trailing metadata.
///
/// Validates:
/// - minimum length for the 48-byte trailer and `n_region * 24` region descriptor table,
/// - `MCU_FW_MAGIC` and `MCU_FW_FORMAT_VERSION`,
/// - `chip_id` (must be `0x7925` or `0x7927`, and match `expected_chip` if provided),
/// - `1 <= n_region <= MCU_FW_MAX_REGIONS`,
/// - `total_payload_len` matching the payload region before the descriptor table,
/// - whole-image CRC-32 stored in the trailer,
/// - per-region offset/length bounds, 32-bit target address overflow, per-region CRC-32,
///   and non-overlapping target MCU address and file payload ranges.
pub fn parse_mcu_fw_trailer<'a>(
    image: &'a [u8],
    expected_chip: Option<Mt7925Chip>,
) -> Result<McuFwImage<'a>, Mt7925Error> {
    if image.len() < MCU_FW_TRAILER_BYTES {
        return Err(Mt7925Error::FwTruncated);
    }

    let trailer_off = image.len() - MCU_FW_TRAILER_BYTES;
    let t = &image[trailer_off..];

    let magic = read_u32_le(t, 0);
    if magic != MCU_FW_MAGIC {
        return Err(Mt7925Error::FwBadMagic(magic));
    }

    let chip_id = read_u32_le(t, 4);
    if let Some(expected) = expected_chip {
        if chip_id != expected.chip_id() {
            return Err(Mt7925Error::FwChipMismatch {
                expected: expected.chip_id(),
                found: chip_id,
            });
        }
    } else if chip_id != CHIP_ID_MT7925 && chip_id != CHIP_ID_MT7927 {
        return Err(Mt7925Error::FwChipMismatch {
            expected: CHIP_ID_MT7925,
            found: chip_id,
        });
    }

    let eco_code = t[8];
    let n_region = t[9];
    let format_ver = t[10];
    let format_flag = t[11];

    if format_ver != MCU_FW_FORMAT_VERSION {
        return Err(Mt7925Error::FwUnsupportedFormat(format_ver));
    }
    if n_region == 0 {
        return Err(Mt7925Error::FwEmptyRegions);
    }
    if usize::from(n_region) > MCU_FW_MAX_REGIONS {
        return Err(Mt7925Error::FwTooManyRegions(n_region));
    }

    let table_bytes = usize::from(n_region)
        .checked_mul(MCU_FW_REGION_DESC_BYTES)
        .ok_or(Mt7925Error::FwTruncated)?;
    let meta_bytes = table_bytes
        .checked_add(MCU_FW_TRAILER_BYTES)
        .ok_or(Mt7925Error::FwTruncated)?;
    if image.len() < meta_bytes {
        return Err(Mt7925Error::FwTruncated);
    }

    let payload_area_len = image.len() - meta_bytes;
    let total_payload_len = read_u32_le(t, 40);
    if usize::try_from(total_payload_len).ok() != Some(payload_area_len) {
        return Err(Mt7925Error::FwLengthMismatch);
    }

    let trailer_crc = read_u32_le(t, 44);
    let computed_crc = crc32_ieee(&image[..image.len() - 4]);
    if computed_crc != trailer_crc {
        return Err(Mt7925Error::FwBadChecksum);
    }

    let mut fw_ver = [0u8; 10];
    fw_ver.copy_from_slice(&t[12..22]);
    let mut build_date = [0u8; 16];
    build_date.copy_from_slice(&t[22..38]);

    let trailer = McuFwTrailer {
        chip_id,
        eco_code,
        n_region,
        format_ver,
        format_flag,
        fw_ver,
        build_date,
        total_payload_len,
        trailer_crc,
    };

    let mut regions: [Option<McuFwRegion<'a>>; MCU_FW_MAX_REGIONS] = [None; MCU_FW_MAX_REGIONS];
    let table_start = payload_area_len;

    for idx in 0..usize::from(n_region) {
        let desc_off = table_start + idx * MCU_FW_REGION_DESC_BYTES;
        let r = &image[desc_off..desc_off + MCU_FW_REGION_DESC_BYTES];
        let addr = read_u32_le(r, 0);
        let len = read_u32_le(r, 4);
        let offset = read_u32_le(r, 8);
        let checksum = read_u32_le(r, 12);
        let kind = McuRegionKind::from_u8(r[16], idx)?;
        let feature_set = r[17];
        let decomp_len = read_u32_le(r, 20);

        if len == 0 {
            return Err(Mt7925Error::FwMalformedRegion(idx));
        }

        // Reject target address wraparound past 32-bit MCU address space.
        addr.checked_add(len)
            .ok_or(Mt7925Error::FwRegionOverflow(idx))?;

        // Reject file offset + length wraparound in u32 for 32-bit/64-bit parity.
        offset
            .checked_add(len)
            .ok_or(Mt7925Error::FwRegionOverflow(idx))?;

        let off_usize = usize::try_from(offset).map_err(|_| Mt7925Error::FwRegionOverflow(idx))?;
        let len_usize = usize::try_from(len).map_err(|_| Mt7925Error::FwRegionOverflow(idx))?;
        let end_usize = off_usize
            .checked_add(len_usize)
            .ok_or(Mt7925Error::FwRegionOverflow(idx))?;
        if end_usize > payload_area_len {
            return Err(Mt7925Error::FwTruncated);
        }

        let data = &image[off_usize..end_usize];
        if crc32_ieee(data) != checksum {
            return Err(Mt7925Error::FwBadRegionChecksum(idx));
        }

        for prev_idx in 0..idx {
            let prev = regions[prev_idx]
                .as_ref()
                .ok_or(Mt7925Error::FwMalformedRegion(prev_idx))?;
            if ranges_overlap_u32(addr, len, prev.addr, prev.len)
                .ok_or(Mt7925Error::FwRegionOverflow(idx))?
            {
                return Err(Mt7925Error::FwOverlappingRegions(prev_idx, idx));
            }
            let prev_off =
                usize::try_from(prev.offset).map_err(|_| Mt7925Error::FwRegionOverflow(prev_idx))?;
            let prev_len =
                usize::try_from(prev.len).map_err(|_| Mt7925Error::FwRegionOverflow(prev_idx))?;
            if ranges_overlap_usize(off_usize, len_usize, prev_off, prev_len)
                .ok_or(Mt7925Error::FwRegionOverflow(idx))?
            {
                return Err(Mt7925Error::FwOverlappingRegions(prev_idx, idx));
            }
        }

        regions[idx] = Some(McuFwRegion {
            addr,
            len,
            offset,
            checksum,
            kind,
            feature_set,
            decomp_len,
            data,
        });
    }

    Ok(McuFwImage {
        trailer,
        regions,
        region_count: usize::from(n_region),
    })
}

/// Serializes a valid MediaTek MCU firmware image into `out`, returning total byte length.
///
/// Useful for firmware image builders and unit verification without heap allocation.
pub fn encode_mcu_fw_image(
    chip: Mt7925Chip,
    eco_code: u8,
    fw_ver: [u8; 10],
    build_date: [u8; 16],
    regions: &[(McuRegionSpec, &[u8])],
    out: &mut [u8],
) -> Result<usize, Mt7925Error> {
    if regions.is_empty() {
        return Err(Mt7925Error::FwEmptyRegions);
    }
    if regions.len() > MCU_FW_MAX_REGIONS {
        return Err(Mt7925Error::FwTooManyRegions(
            u8::try_from(regions.len()).unwrap_or(u8::MAX),
        ));
    }

    let mut payload_total: usize = 0;
    for (idx, (spec, data)) in regions.iter().enumerate() {
        if data.is_empty() {
            return Err(Mt7925Error::FwMalformedRegion(idx));
        }
        let len_u32 = u32::try_from(data.len()).map_err(|_| Mt7925Error::FwRegionOverflow(idx))?;
        spec.addr
            .checked_add(len_u32)
            .ok_or(Mt7925Error::FwRegionOverflow(idx))?;
        for prev_idx in 0..idx {
            let (prev_spec, prev_data) = &regions[prev_idx];
            let prev_len = prev_data.len() as u32;
            if ranges_overlap_u32(spec.addr, len_u32, prev_spec.addr, prev_len)
                .ok_or(Mt7925Error::FwRegionOverflow(idx))?
            {
                return Err(Mt7925Error::FwOverlappingRegions(prev_idx, idx));
            }
        }
        payload_total = payload_total
            .checked_add(data.len())
            .ok_or(Mt7925Error::FwRegionOverflow(idx))?;
    }

    let total_payload_u32 =
        u32::try_from(payload_total).map_err(|_| Mt7925Error::FwLengthMismatch)?;
    let meta_bytes = regions.len() * MCU_FW_REGION_DESC_BYTES + MCU_FW_TRAILER_BYTES;
    let total_bytes = payload_total
        .checked_add(meta_bytes)
        .ok_or(Mt7925Error::FwLengthMismatch)?;

    if out.len() < total_bytes {
        return Err(Mt7925Error::BufferTooSmall {
            needed: total_bytes,
            available: out.len(),
        });
    }

    let mut cursor = 0usize;
    let table_start = payload_total;
    for (idx, (spec, data)) in regions.iter().enumerate() {
        out[cursor..cursor + data.len()].copy_from_slice(data);
        let desc_off = table_start + idx * MCU_FW_REGION_DESC_BYTES;
        let checksum = crc32_ieee(data);
        let len_u32 = data.len() as u32;
        let off_u32 = cursor as u32;
        out[desc_off..desc_off + 4].copy_from_slice(&spec.addr.to_le_bytes());
        out[desc_off + 4..desc_off + 8].copy_from_slice(&len_u32.to_le_bytes());
        out[desc_off + 8..desc_off + 12].copy_from_slice(&off_u32.to_le_bytes());
        out[desc_off + 12..desc_off + 16].copy_from_slice(&checksum.to_le_bytes());
        out[desc_off + 16] = spec.kind as u8;
        out[desc_off + 17] = spec.feature_set;
        out[desc_off + 18..desc_off + 20].copy_from_slice(&0u16.to_le_bytes());
        out[desc_off + 20..desc_off + 24].copy_from_slice(&spec.decomp_len.to_le_bytes());
        cursor += data.len();
    }

    let t_off = payload_total + regions.len() * MCU_FW_REGION_DESC_BYTES;
    out[t_off..t_off + 4].copy_from_slice(&MCU_FW_MAGIC.to_le_bytes());
    out[t_off + 4..t_off + 8].copy_from_slice(&chip.chip_id().to_le_bytes());
    out[t_off + 8] = eco_code;
    out[t_off + 9] = regions.len() as u8;
    out[t_off + 10] = MCU_FW_FORMAT_VERSION;
    out[t_off + 11] = 0;
    out[t_off + 12..t_off + 22].copy_from_slice(&fw_ver);
    out[t_off + 22..t_off + 38].copy_from_slice(&build_date);
    out[t_off + 38..t_off + 40].copy_from_slice(&0u16.to_le_bytes());
    out[t_off + 40..t_off + 44].copy_from_slice(&total_payload_u32.to_le_bytes());

    let crc = crc32_ieee(&out[..total_bytes - 4]);
    out[t_off + 44..t_off + 48].copy_from_slice(&crc.to_le_bytes());

    Ok(total_bytes)
}

/// MCU command set/query mode in TXD v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McuSetQuery {
    Query = 0,
    Set = 1,
}

impl McuSetQuery {
    fn from_u8(raw: u8) -> Result<Self, Mt7925Error> {
        match raw {
            0 => Ok(Self::Query),
            1 => Ok(Self::Set),
            _ => Err(Mt7925Error::InvalidMcuHeader),
        }
    }
}

/// MCU source-to-destination routing index in TXD v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McuS2dIndex {
    /// Host to WM (N9/MCU).
    H2N = 0,
    /// CR4 to N9.
    C2N = 1,
    /// Host to WA (CR4).
    H2C = 2,
    /// Broadcast to both WM and WA.
    H2NAndH2C = 3,
}

impl McuS2dIndex {
    fn from_u8(raw: u8) -> Result<Self, Mt7925Error> {
        match raw {
            0 => Ok(Self::H2N),
            1 => Ok(Self::C2N),
            2 => Ok(Self::H2C),
            3 => Ok(Self::H2NAndH2C),
            _ => Err(Mt7925Error::InvalidMcuHeader),
        }
    }
}

/// MediaTek Connac3 MCU Command TXD v2 wire header (`32` bytes, little-endian).
///
/// Layout:
/// - `[0..2]`: `total_len` (`32 + payload_len`)
/// - `[2..4]`: `pq_id` (`MCU_PQ_ID_WM` / `MCU_PQ_ID_FWDL`)
/// - `[4..8]`: `txd1` (TXD v2 format flags: `HDR_FORMAT=2 | PKT_FT=MCU_CMD`)
/// - `[8..10]`: `mcu_len` (`24 + payload_len`, MCU body length after HW TXD)
/// - `[10..12]`: `pq_id` mirror
/// - `[12]`: `cid` (command ID)
/// - `[13]`: `pkt_type` (`MCU_PKT_TYPE_CMD = 0xa0`)
/// - `[14]`: `set_query` (`0 = Query`, `1 = Set`)
/// - `[15]`: `seq` (command sequence number)
/// - `[16]`: `uc_d2b0_rev` (`0`)
/// - `[17]`: `ext_cid` (extended / unified command ID)
/// - `[18]`: `s2d_index` (routing destination)
/// - `[19]`: `ext_cid_ack` (`1` when extended command ACK expected)
/// - `[20..24]`: `option` (`MCU_TXD_VERSION_V2 = 2`)
/// - `[24..32]`: reserved (`0`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McuCmdHeader {
    pq_id: u16,
    cid: u8,
    ext_cid: u8,
    seq: u8,
    set_query: McuSetQuery,
    s2d_index: McuS2dIndex,
    ext_cid_ack: bool,
    payload_len: u16,
}

const TXD1_V2_MCU_CMD_FLAGS: u32 = (0x2 << 16) | (0x2 << 25);

impl McuCmdHeader {
    /// Builds a validated MCU command TXD v2 header.
    ///
    /// Checks that `32 + payload_len` fits in `u16` and does not exceed `WFDMA_MAX_SDL0`.
    pub fn new(
        pq_id: u16,
        cid: u8,
        ext_cid: u8,
        seq: u8,
        set_query: McuSetQuery,
        s2d_index: McuS2dIndex,
        ext_cid_ack: bool,
        payload_len: u16,
    ) -> Result<Self, Mt7925Error> {
        if usize::from(payload_len) > MCU_CMD_MAX_PAYLOAD {
            return Err(Mt7925Error::TransferTooLong {
                len: MCU_CMD_HEADER_BYTES + usize::from(payload_len),
                max: usize::from(WFDMA_MAX_SDL0),
            });
        }
        Ok(Self {
            pq_id,
            cid,
            ext_cid,
            seq,
            set_query,
            s2d_index,
            ext_cid_ack,
            payload_len,
        })
    }

    /// Port/queue ID (`MCU_PQ_ID_WM` / `MCU_PQ_ID_FWDL`).
    pub const fn pq_id(self) -> u16 {
        self.pq_id
    }

    /// Command ID.
    pub const fn cid(self) -> u8 {
        self.cid
    }

    /// Extended / unified command ID.
    pub const fn ext_cid(self) -> u8 {
        self.ext_cid
    }

    /// Sequence number.
    pub const fn seq(self) -> u8 {
        self.seq
    }

    /// Command set/query mode.
    pub const fn set_query(self) -> McuSetQuery {
        self.set_query
    }

    /// Source-to-destination routing index.
    pub const fn s2d_index(self) -> McuS2dIndex {
        self.s2d_index
    }

    /// Whether extended command ACK is expected.
    pub const fn ext_cid_ack(self) -> bool {
        self.ext_cid_ack
    }

    /// Validated payload byte length (`<= MCU_CMD_MAX_PAYLOAD`).
    pub const fn payload_len(self) -> u16 {
        self.payload_len
    }

    /// Updates `payload_len` while preserving the `payload_len <= MCU_CMD_MAX_PAYLOAD` invariant.
    pub fn set_payload_len(&mut self, len: u16) -> Result<(), Mt7925Error> {
        if usize::from(len) > MCU_CMD_MAX_PAYLOAD {
            return Err(Mt7925Error::TransferTooLong {
                len: MCU_CMD_HEADER_BYTES + usize::from(len),
                max: usize::from(WFDMA_MAX_SDL0),
            });
        }
        self.payload_len = len;
        Ok(())
    }

    /// Total frame byte length (`32 + payload_len`).
    pub const fn total_len(self) -> u16 {
        MCU_CMD_HEADER_BYTES as u16 + self.payload_len
    }

    /// Serializes this header into its 32-byte little-endian TXD v2 wire format.
    pub fn to_le_bytes(self) -> [u8; MCU_CMD_HEADER_BYTES] {
        let mut out = [0u8; MCU_CMD_HEADER_BYTES];
        let total_len = self.total_len();
        let mcu_len = total_len - 8;
        out[0..2].copy_from_slice(&total_len.to_le_bytes());
        out[2..4].copy_from_slice(&self.pq_id.to_le_bytes());
        out[4..8].copy_from_slice(&TXD1_V2_MCU_CMD_FLAGS.to_le_bytes());
        out[8..10].copy_from_slice(&mcu_len.to_le_bytes());
        out[10..12].copy_from_slice(&self.pq_id.to_le_bytes());
        out[12] = self.cid;
        out[13] = MCU_PKT_TYPE_CMD;
        out[14] = self.set_query as u8;
        out[15] = self.seq;
        out[16] = 0;
        out[17] = self.ext_cid;
        out[18] = self.s2d_index as u8;
        out[19] = u8::from(self.ext_cid_ack);
        out[20..24].copy_from_slice(&MCU_TXD_VERSION_V2.to_le_bytes());
        out
    }

    /// Parses and validates a 32-byte little-endian TXD v2 header.
    pub fn from_le_bytes(bytes: [u8; MCU_CMD_HEADER_BYTES]) -> Result<Self, Mt7925Error> {
        let total_len = read_u16_le(&bytes, 0);
        let pq_id = read_u16_le(&bytes, 2);
        let txd1 = read_u32_le(&bytes, 4);
        let mcu_len = read_u16_le(&bytes, 8);
        let pq_id_2 = read_u16_le(&bytes, 10);
        let cid = bytes[12];
        let pkt_type = bytes[13];
        let set_query = McuSetQuery::from_u8(bytes[14])?;
        let seq = bytes[15];
        let uc_d2b0_rev = bytes[16];
        let ext_cid = bytes[17];
        let s2d_index = McuS2dIndex::from_u8(bytes[18])?;
        let ext_cid_ack = match bytes[19] {
            0 => false,
            1 => true,
            _ => return Err(Mt7925Error::InvalidMcuHeader),
        };
        let option = read_u32_le(&bytes, 20);

        if usize::from(total_len) < MCU_CMD_HEADER_BYTES
            || total_len > WFDMA_MAX_SDL0
            || mcu_len != total_len - 8
            || pq_id != pq_id_2
            || pkt_type != MCU_PKT_TYPE_CMD
            || txd1 != TXD1_V2_MCU_CMD_FLAGS
            || uc_d2b0_rev != 0
            || option != MCU_TXD_VERSION_V2
            || bytes[24..32] != [0u8; 8]
        {
            return Err(Mt7925Error::InvalidMcuHeader);
        }

        let payload_len = total_len - MCU_CMD_HEADER_BYTES as u16;
        Ok(Self {
            pq_id,
            cid,
            ext_cid,
            seq,
            set_query,
            s2d_index,
            ext_cid_ack,
            payload_len,
        })
    }

    /// Writes the 32-byte TXD v2 header followed by `payload` into `out`.
    pub fn encode_into(self, payload: &[u8], out: &mut [u8]) -> Result<usize, Mt7925Error> {
        if payload.len() != usize::from(self.payload_len) {
            return Err(Mt7925Error::McuPayloadLenMismatch {
                header: self.payload_len,
                actual: payload.len(),
            });
        }
        let total = usize::from(self.total_len());
        if out.len() < total {
            return Err(Mt7925Error::BufferTooSmall {
                needed: total,
                available: out.len(),
            });
        }
        out[..MCU_CMD_HEADER_BYTES].copy_from_slice(&self.to_le_bytes());
        out[MCU_CMD_HEADER_BYTES..total].copy_from_slice(payload);
        Ok(total)
    }
}
