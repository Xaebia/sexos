// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! AMD's Audio Coprocessor 7.0 (`1022:15e2` revision `0x70`: Strix and Strix Halo
//! laptops such as the ASUS TUF A14), leased to Bell by `sex_hwdb::manifest::BELL`
//! (`Lease::Acp`, kind [`crate::lease_kind::Kind::Acp`]).
//!
//! Bell holds:
//!
//! - [`SLOT`]: the PCI lease with a read/write view of BAR0's first
//!   [`REGISTER_BYTES`] and the memory + bus-master command grant. The view reaches
//!   the SoundWire managers (`0x3000..0x3c00 + 0xc00`), their DMA registers and the
//!   ACP SRAM scratch area at `0x10000` where the SoundWire DMA page tables sit: Linux
//!   `sound/soc/amd/ps/acp63.h` puts manager `i` stream `n`'s table at
//!   `ACP_SCRATCH_REG_0 + 0x400 + i * 0x600 + n * 0x100`, so manager 1's last stream
//!   ends at `0x11000`.
//! - [`SLOT_DMA`]: a DMA pool of its own ([`DMA_REGION_ID`], [`DMA_BYTES`]), so the
//!   lease never meets the HD Audio pool another sound lease puts at
//!   `SLOT_DMA_REGION` (on the A14 the Radeon's HDMI audio holds slot 20 and that pool).
//!
//! The interrupt is whatever the generic lease path gives (`sex_pdx::device`: MSI
//! when the function offers it, else none); Linux drives the ACP's INTx line instead.

/// Where Bell finds the lease; `sex_hwdb::manifest::ACP_SLOT` says the same.
pub const SLOT: u64 = 1021;
/// Bytes of BAR0 in the view: the registers through the SoundWire page tables.
pub const REGISTER_BYTES: u64 = 0x11000;
/// The class word of the lease (multimedia, "other"), the programming interface below.
pub const CLASS: u32 = 0x04_80_00;

pub const SLOT_DMA: u64 = 1022;
pub const DMA_REGION_ID: u32 = 0x4304;
/// Three rings of eight 8 KiB periods (speakers, headphones, microphones: Linux's
/// largest SoundWire buffer, `SDW_PLAYBACK_MAX_NUM_PERIODS * SDW_PLAYBACK_MAX_PERIOD_SIZE`),
/// rounded up to 256 KiB.
pub const DMA_BYTES: u64 = 256 * 1024;
/// Slot in `sexacpi` holding the domain capability to Bell for SoundWire DisCo props.
pub const ACPI_ROUTE_SLOT: u64 = 205;
/// `sexacpi -> sexbell`: encoded [`sex_acp::sdw::DiscoProps`] word in `arg0`.
pub const OP_SDW_DISCO: u64 = 0x50F5;
/// `sexacpi -> sexdisplay`: packed ATIF backlight summary `[arg0, arg1]` (`Caps::pack_summary`).
pub const OP_ATIF_CAPS: u64 = 0x50F7;
