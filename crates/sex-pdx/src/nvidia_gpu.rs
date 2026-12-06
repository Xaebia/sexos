// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `sexgpu-nv`, the NVIDIA GPU service (stage N4b of
//! docs/handoff/NVIDIA_GSP_BRINGUP_2026_11_19.md): what BOOT hands it.
//!
//! BOOT starts it only when the boot entry lists its module ("SexOS with NVIDIA GPU").
//! It then leaves the NVIDIA GPU powered (no D3 park) and leases it here instead of
//! to Display: a view of all of BAR0, the memory and bus-master command bits, one DMA
//! pool for GSP-RM's boot, and the firmware pack (a boot module) read only.

/// Fixed domain id, after Cufflinks (52).
pub const GPU_PD: u32 = 53;
/// Core organ: the display stack this service will feed (sexdisplay holds key 1).
pub const GPU_KEY: u8 = 1;
/// Boot module names.
pub const SERVICE_MODULE: &str = "/sexgpu-nv";
/// An 8.3 name: installed systems keep it on the EFI system partition
/// (`/EFI/SEXOS/NVGSP.PAK`), where SexOS writes short names only.
pub const FIRMWARE_MODULE: &str = "NVGSP.PAK";
/// The GPU's lease (also `sex_hwdb::manifest::GPU`'s slot).
pub const SLOT: u64 = 16;
/// The DMA pool: the service's ordinary pool slot.
pub const SLOT_DMA: u64 = crate::SLOT_DMA_REGION;
pub const SLOT_FIRMWARE: u64 = 24;
/// Power broker -> PD53 (hybrid graphics): the GPU is powered, take the lease.
/// arg0 = WAKE_VERSION, arg1 = the generation the broker read from `lease(SLOT)`,
/// arg2 = 0. PD53 answers one word after its `lease_claim`: WAKE_STARTED, or the
/// `pci_command::LEASE_*` refusal status. A dormant PD53 makes no device call before it.
pub const WAKE_OP: u64 = 0x4e56_574b;
pub const WAKE_VERSION: u64 = 1;
pub const WAKE_STARTED: u64 = 0;
/// The ACPI service's route to PD53, for `WAKE_OP` (BOOT grants it when both run).
pub const ACPI_SLOT: u64 = 63;
/// Power broker -> PD53: give the GPU back so its power can be cut. arg0 =
/// RELEASE_VERSION, arg1 = the generation it was woken with, arg2 = 0. PD53 answers
/// RELEASE_BUSY while it has a hold (a lit HDMI screen, an open session); otherwise it
/// unloads GSP, checks WPR2 is down, calls `lease_release`, answers RELEASED and ends
/// (the kernel starts it again, dormant). PD53 answers WAKE and RELEASE with a message
/// of its own (type 1, arg0 = answer), not in the call's status.
pub const RELEASE_OP: u64 = 0x4e56_524c;
pub const RELEASE_VERSION: u64 = 1;
pub const RELEASED: u64 = 0;
pub const RELEASE_BUSY: u64 = u64::MAX - 3;
/// All of BAR0 on Turing to Ada.
pub const REGISTER_BYTES: u64 = 16 << 20;
pub const DMA_REGION_ID: u32 = 0x4500;
/// GSP-RM 535's boot takes about 39 MiB of GPU-visible memory (the image alone is
/// 36 MiB); the rest is room for the message queues and the first RM objects.
pub const DMA_BYTES: u64 = 64 << 20;
pub const FIRMWARE_REGION_ID: u32 = 0x4501;
/// SYS_IDENTITY query: the GPU's BAR0, BAR1 and BAR3 bus addresses and its bus/devfn,
/// which GSP-RM must be told (`GSP_SET_SYSTEM_INFO`). Answers only an NVIDIA GPU lease.
pub const QUERY_BARS: u64 = 3;

/// What [`bars`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bars { pub bar0: u64, pub bar1: u64, pub bar3: u64, pub bus: u8, pub devfn: u8 }

/// The held GPU's BAR addresses and location.
pub fn bars(slot: u64) -> Result<Bars, u64> {
    let (status, a, b, c, d): (u64, u64, u64, u64, u64);
    unsafe { core::arch::asm!("syscall",
        inlateout("rax") crate::pci_command::SYS_IDENTITY => status, in("rdi") slot,
        inlateout("rsi") QUERY_BARS => a, inlateout("rdx") 0u64 => b,
        inlateout("r10") 0u64 => c, inlateout("r8") 0u64 => d,
        out("rcx") _, out("r11") _, options(nostack)); }
    if status != 0 { return Err(status); }
    if a == 0 || d > 0xffff { return Err(crate::pci_command::IO); }
    Ok(Bars { bar0: a, bar1: b, bar3: c, bus: (d >> 8) as u8, devfn: d as u8 })
}
