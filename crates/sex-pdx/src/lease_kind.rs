// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What BOOT grants a controller it leases by PCI class rather than by product id
//! (HD Audio, AHCI, Intel Wi-Fi, Serial IO, Thunderbolt, NVIDIA GPUs, Saddle's
//! generic devices): which BAR, how much of it, which command bits and which DMA
//! pool. Pure data: the kernel only applies it, and host tests can read it.

/// The smallest BAR0 a generic (Saddle) lease may have; `sex_hwdb::manifest` says the same.
pub const GENERIC_REGISTERS_END: u64 = 0x100;
/// Intel HD Audio controller: multimedia, HD audio, any interface.
pub const CLASS_HDA: u32 = 0x04_03_00;
/// AHCI 1.0 SATA controller.
pub const CLASS_AHCI: u32 = 0x01_06_01;
/// "Other" network controller: Wi-Fi. The manifest claims Intel's, Realtek's
/// RTL8852CE (`Kind::WifiRtw`), and MediaTek MT7921/MT7922/MT7925 (`Kind::WifiMt76`).
pub const CLASS_WIFI: u32 = 0x02_80_00;
/// Realtek's PCI vendor id: its Wi-Fi lease is [`Kind::WifiRtw`].
pub const REALTEK: u16 = 0x10ec;
/// MediaTek and ITTIM PCI vendor ids: their Wi-Fi lease is [`Kind::WifiMt76`].
pub const MEDIATEK: u16 = 0x14c3;
pub const ITTIM: u16 = 0x0b48;
/// MT7921/MT7925 BAR0 minimum/maximum register windows (1 MiB / 2 MiB).
pub const MT76_REGISTERS_END: u64 = 0x10_0000;
pub const MT76_VIEW_MAX: u64 = 0x20_0000;
/// rtw89's indirect window (`R_AX_INDIR_ACCESS_ENTRY`); the driver writes a 32-byte
/// CMAC table entry there, the last register it touches.
pub const RTW_INDIR_ACCESS_ENTRY: u64 = 0x40000;
/// Linux's `MAC_MEM_DUMP_PAGE_SIZE_AX`: the indirect window's length, so the end of
/// everything rtw89 reaches in an AX chip's BAR2.
pub const RTW_MEM_PAGE: u64 = 0x40000;
/// "Other" serial bus controller: Intel Serial IO. The manifest only claims its I2C functions.
pub const CLASS_SERIAL_IO: u32 = 0x0c_80_00;
/// A generic lease (Saddle) carries this bit above the device's own 24-bit class, so
/// the command path recognises the kind of a held lease from the lease alone.
pub const GENERIC: u32 = 1 << 24;
/// USB4 host interface: Intel's Thunderbolt 4 NHI (to the USB service).
pub const CLASS_USB4_NHI: u32 = 0x0c_03_40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Hda, Ahci, Wifi, WifiRtw, WifiMt76, SerialIo, Thunderbolt, NvidiaGpu, Generic, Acp }
impl Kind {
    /// HD Audio ignores the programming interface; AHCI must say AHCI, not IDE or RAID.
    pub fn of_class(class: u32) -> Option<Kind> {
        match class {
            c if c & GENERIC != 0 => Some(Kind::Generic),
            c if c & 0xffff00 == CLASS_HDA => Some(Kind::Hda),
            CLASS_AHCI => Some(Kind::Ahci),
            c if c & 0xffff00 == CLASS_WIFI => Some(Kind::Wifi),
            c if c & 0xffff00 == CLASS_SERIAL_IO => Some(Kind::SerialIo),
            CLASS_USB4_NHI => Some(Kind::Thunderbolt),
            // Only `sex_hwdb::manifest::BELL` leases a multimedia "other" function: AMD's ACP.
            c if c & 0xffff00 == crate::amd_acp::CLASS => Some(Kind::Acp),
            // Only `sex_hwdb::manifest::GPU` leases a display controller with a command
            // grant, so a display-class lease that passes `authorize` is NVIDIA's.
            c if c >> 16 == 0x03 => Some(Kind::NvidiaGpu),
            _ => None,
        }
    }
    /// The Wi-Fi kind of a vendor's chip: Realtek rtw89, MediaTek mt76, or Intel.
    pub fn wifi(vendor: u16) -> Kind {
        match vendor {
            REALTEK => Kind::WifiRtw,
            MEDIATEK | ITTIM => Kind::WifiMt76,
            _ => Kind::Wifi,
        }
    }
    /// The kind of a held lease from its class word and the device's vendor: the
    /// class word alone does not tell Intel's Wi-Fi from Realtek's.
    pub fn of_device(class: u32, vendor: u16) -> Option<Kind> {
        match Kind::of_class(class) { Some(Kind::Wifi) => Some(Kind::wifi(vendor)), kind => kind }
    }
    /// The class word a lease of this kind carries, from the device's 24-bit class code.
    pub fn class(self, code: u32) -> u32 {
        match self {
            Kind::Hda => CLASS_HDA | code & 0xff,
            Kind::Ahci => CLASS_AHCI,
            Kind::Wifi | Kind::WifiRtw | Kind::WifiMt76 => CLASS_WIFI | code & 0xff,
            Kind::SerialIo => CLASS_SERIAL_IO | code & 0xff,
            Kind::Thunderbolt => CLASS_USB4_NHI,
            Kind::NvidiaGpu => code & 0xff_ffff,
            Kind::Generic => GENERIC | code & 0xff_ffff,
            Kind::Acp => crate::amd_acp::CLASS | code & 0xff,
        }
    }
    /// HDA and Intel Wi-Fi keep their registers in BAR0; AHCI's ABAR is BAR5; rtw89
    /// maps BAR2 (`rtw89_pci_setup_mapping`: `bar_id = 2`; BAR0 is an I/O BAR).
    pub fn bar(self) -> u8 { match self { Kind::Hda | Kind::Wifi | Kind::WifiMt76 | Kind::SerialIo | Kind::Thunderbolt | Kind::NvidiaGpu | Kind::Generic | Kind::Acp => 0, Kind::Ahci => 5, Kind::WifiRtw => 2 } }
    /// Global registers plus every stream (HDA: up to 30 descriptors) or port
    /// (AHCI: 32 ports at 0x100 + n*0x80) a driver may touch.
    /// Intel Wi-Fi: the CSRs up to the RX free-ring index at 0x1c80 (8 KiB BAR minimum).
    /// Serial IO: the DesignWare block and Intel's private page (resets) at 0x200.
    /// Thunderbolt NHI: rings, then the firmware status word at 0x39944.
    /// NVIDIA: all of BAR0 (falcons at 0x110000/0x840000, PROM at 0x300000, fuses at 0x824000).
    /// AMD ACP: through the SoundWire DMA page tables in ACP SRAM (`amd_acp::REGISTER_BYTES`).
    /// Realtek Wi-Fi: through the CMAC table entry in the indirect window (MAC, then the
    /// BB/RF window at 0x10000-0x1ffff below it).
    pub fn registers_end(self) -> u64 {
        match self { Kind::Hda => 0x180, Kind::Ahci => 0x180, Kind::Wifi => 0x2000, Kind::WifiRtw => RTW_INDIR_ACCESS_ENTRY + 0x20, Kind::WifiMt76 => MT76_REGISTERS_END, Kind::SerialIo => 0x300, Kind::Thunderbolt => 0x3a000,
            Kind::NvidiaGpu => crate::nvidia_gpu::REGISTER_BYTES, Kind::Generic => GENERIC_REGISTERS_END, Kind::Acp => crate::amd_acp::REGISTER_BYTES }
    }
    /// The longest register view of this kind: 64 KiB, the NHI's whole 256 KiB, the GPU's
    /// whole BAR0, exactly the ACP's registers, rtw89's whole AX map (512 KiB), or MT76 BAR0 (2 MiB).
    pub fn view_max(self) -> u64 {
        match self { Kind::WifiRtw => RTW_INDIR_ACCESS_ENTRY + RTW_MEM_PAGE, Kind::WifiMt76 => MT76_VIEW_MAX, Kind::NvidiaGpu => crate::nvidia_gpu::REGISTER_BYTES, Kind::Thunderbolt => 256 * 1024, Kind::Acp => crate::amd_acp::REGISTER_BYTES, _ => 64 * 1024 }
    }
    /// The DMA pool region a driver of this kind holds at SLOT_DMA_REGION.
    pub fn dma(self) -> (u32, u64) {
        match self {
            Kind::Hda => (crate::pci_command::HDA_DMA_REGION_ID, crate::pci_command::HDA_DMA_BYTES),
            Kind::Ahci => (crate::pci_command::AHCI_DMA_REGION_ID, crate::pci_command::AHCI_DMA_BYTES),
            Kind::Wifi => (crate::pci_command::WIFI_DMA_REGION_ID, crate::pci_command::WIFI_DMA_BYTES),
            Kind::WifiRtw | Kind::WifiMt76 => (crate::pci_command::WIFI_DMA_REGION_ID, crate::pci_command::RTW_DMA_BYTES),
            Kind::Thunderbolt => (crate::pci_command::THUNDERBOLT_DMA_REGION_ID, crate::pci_command::THUNDERBOLT_DMA_BYTES),
            Kind::SerialIo => (0, 0),
            Kind::NvidiaGpu => (crate::nvidia_gpu::DMA_REGION_ID, crate::nvidia_gpu::DMA_BYTES),
            Kind::Generic => (crate::pci_command::GENERIC_DMA_REGION_ID, crate::pci_command::GENERIC_DMA_BYTES),
            Kind::Acp => (crate::amd_acp::DMA_REGION_ID, crate::amd_acp::DMA_BYTES),
        }
    }
    /// Where that pool sits. Wi-Fi shares the network service with the wired NIC,
    /// whose pool already holds SLOT_DMA_REGION; the ACP shares Bell with HD Audio.
    pub fn dma_slot(self) -> u64 {
        match self { Kind::Wifi | Kind::WifiRtw | Kind::WifiMt76 => crate::pci_command::SLOT_WIFI_DMA, Kind::Thunderbolt => crate::pci_command::SLOT_THUNDERBOLT_DMA,
            Kind::Acp => crate::amd_acp::SLOT_DMA, _ => crate::SLOT_DMA_REGION }
    }
    /// The command bits a driver of this kind may set: Serial IO has no DMA of its own.
    pub fn command_bits(self) -> u16 {
        if self == Kind::SerialIo { crate::pci_command::MEMORY } else { crate::pci_command::NIC_BITS }
    }
    /// Kinds firmware may leave in D3hot; BOOT puts them in D0 before reading a BAR
    /// (the ACP as Linux's `pci_enable_device` does).
    pub fn wakes(self) -> bool {
        matches!(self, Kind::SerialIo | Kind::Wifi | Kind::WifiRtw | Kind::WifiMt76 | Kind::NvidiaGpu | Kind::Hda | Kind::Acp)
    }
}
