// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! BAR0 register offsets used by the GA10x GSP boot. Names follow NVIDIA's
//! open headers (`dev_*.h` in open-gpu-kernel-modules) where they exist.

/// Chip identity: architecture, implementation, revision.
pub const PMC_BOOT_0: u32 = 0x0000_0000;
/// Newer chip identity word (Ampere onwards fills it too).
pub const PMC_BOOT_42: u32 = 0x0000_0a00;
/// Per-engine enable bits (GA100+ "device enable").
pub const PMC_DEVICE_ENABLE: u32 = 0x0000_0600;

/// GPU nanosecond wall clock (NV_PTIMER_TIME_0 low, NV_PTIMER_TIME_1 high).
pub const PTIMER_TIME_0: u32 = 0x0000_9400;
pub const PTIMER_TIME_1: u32 = 0x0000_9410;

/// Race-free 64-bit GPU timestamp in nanoseconds (hi-lo-hi as Nouveau nv04_timer_read).
pub fn read_ptimer_ns(mmio: &mut impl crate::Mmio) -> Option<u64> {
    for _ in 0..8 {
        let hi1 = mmio.read(PTIMER_TIME_1);
        let lo = mmio.read(PTIMER_TIME_0);
        let hi2 = mmio.read(PTIMER_TIME_1);
        if hi1 == u32::MAX || lo == u32::MAX || hi2 == u32::MAX {
            return None;
        }
        if hi1 == hi2 {
            return Some((u64::from(hi1) << 32) | u64::from(lo));
        }
    }
    None
}

/// Thermal sensor die temperature (`NV_THERM_TEMPENC`).
/// Hardware-verified on GA104 (RTX 3070): bits `[13:0]` read directly in
/// integer degrees Celsius (e.g. `raw = 56` -> 56 C).
pub const THERM_TEMPENC: u32 = 0x0002_0400;
/// Mask for the 14-bit integer Celsius temperature field in [`THERM_TEMPENC`].
pub const THERM_TEMPENC_MASK: u32 = 0x3fff;

/// Decode a raw [`THERM_TEMPENC`] word into die temperature in millidegrees
/// Celsius (`(raw & 0x3fff) as i32 * 1000`). Returns `None` on bus error
/// (`u32::MAX`).
pub fn decode_die_temp_mc(raw: u32) -> Option<i32> {
    if raw == u32::MAX {
        return None;
    }
    let temp_c = (raw & THERM_TEMPENC_MASK) as i32;
    Some(temp_c * 1000)
}

/// Read GA10x GPU die temperature in millidegrees Celsius from BAR0 [`THERM_TEMPENC`].
pub fn read_die_temp_mc(mmio: &mut impl crate::Mmio) -> Option<i32> {
    decode_die_temp_mc(mmio.read(THERM_TEMPENC))
}

/// Software scratch registers the boot ucodes report errors in.
pub const fn pbus_sw_scratch(i: u32) -> u32 { 0x0000_1400 + i * 4 }
/// FWSEC-FRTS writes its error code in the top half of scratch 0xe.
pub const FRTS_ERR_SCRATCH: u32 = pbus_sw_scratch(0xe);
/// FWSEC-SB (secure boot) writes its error code in the low half of 0x15.
pub const SB_ERR_SCRATCH: u32 = pbus_sw_scratch(0x15);

/// Mirror of the GPU's own PCI configuration space inside BAR0.
pub const PCI_CONFIG_MIRROR: u32 = 0x0008_8000;
pub const PCI_CONFIG_MIRROR_SIZE: u32 = 0x1000;
/// Bit 0 of mirror offset 0x50: 1 = BAR0's ROM window shows the shadow copy,
/// 0 = it reads the ROM chip itself.
pub const PCI_ROM_SHADOW: u32 = PCI_CONFIG_MIRROR + 0x50;

/// The ROM window (1 MiB): the VBIOS straight from the SPI flash.
pub const PROM: u32 = 0x0030_0000;
pub const PROM_SIZE: u32 = 0x0010_0000;

/// Usable video memory in MiB (GA102 and later).
pub const PFB_VIDMEM_SIZE_MB: u32 = 0x0011_83a4;
/// Display engine: where firmware put the VGA workspace (bit 3 = valid).
pub const PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5f04;

/// WPR2 bounds (4 KiB units in bits 31:4); HI != 0 means WPR2 exists.
pub const PFB_WPR2_ADDR_LO: u32 = 0x001f_a824;
pub const PFB_WPR2_ADDR_HI: u32 = 0x001f_a828;

/// Fuse versions per falcon ucode id, used to choose which signature to patch.
pub const FUSE_SEC2_UCODE_VERSION: u32 = 0x0082_4140;
pub const FUSE_NVDEC_UCODE_VERSION: u32 = 0x0082_4100;
pub const FUSE_GSP_UCODE_VERSION: u32 = 0x0082_41c0;

/// SEC2 resume handshake bit the CPU sequencer's CORE_RESUME waits on.
pub const SEC2_RESUME_STATUS: u32 = 0x0011_80f8;

/// Falcon engine bases on GA10x.
pub const GSP_BASE: u32 = 0x0011_0000;
pub const SEC2_BASE: u32 = 0x0084_0000;

/// Registers relative to a falcon's base.
pub mod falcon {
    pub const IRQSCLR: u32 = 0x004;
    pub const IRQSTAT: u32 = 0x008;
    pub const IRQMCLR: u32 = 0x014;
    pub const MAILBOX0: u32 = 0x040;
    pub const MAILBOX1: u32 = 0x044;
    pub const ITFEN: u32 = 0x048;
    /// "OS" register: the GSP-RM app version goes here before it runs.
    pub const OS: u32 = 0x080;
    /// "RM" register: the driver writes `PMC_BOOT_0` here after a reset.
    pub const RM: u32 = 0x084;
    pub const HWCFG2: u32 = 0x0f4;
    pub const CPUCTL: u32 = 0x100;
    pub const BOOTVEC: u32 = 0x104;
    pub const DMACTL: u32 = 0x10c;
    pub const DMATRFBASE: u32 = 0x110;
    pub const DMATRFMOFFS: u32 = 0x114;
    pub const DMATRFCMD: u32 = 0x118;
    pub const DMATRFFBOFFS: u32 = 0x11c;
    pub const DMATRFBASE1: u32 = 0x128;
    pub const CPUCTL_ALIAS: u32 = 0x130;
    pub const ENGINE_RESET: u32 = 0x3c0;
    pub const FBIF_TRANSCFG0: u32 = 0x600;
    pub const FBIF_CTL: u32 = 0x624;
    /// Command queue head 0: GSP-RM's doorbell for new RPCs.
    pub const QUEUE_HEAD0: u32 = 0xc00;

    /// Second register page (falcon2 / RISC-V), `base + ADDR2 + x`.
    pub const ADDR2: u32 = 0x1000;
    pub const BROM_MOD_SEL: u32 = 0x180;
    pub const BROM_CURR_UCODE_ID: u32 = 0x198;
    pub const BROM_ENGIDMASK: u32 = 0x19c;
    pub const BROM_PARAADDR0: u32 = 0x210;
    pub const RISCV_CPUCTL: u32 = 0x388;
    pub const RISCV_IRQMASK: u32 = 0x528;
    pub const RISCV_BCR_CTRL: u32 = 0x668;

    pub const CPUCTL_STARTCPU: u32 = 1 << 1;
    pub const CPUCTL_HALTED: u32 = 1 << 4;
    pub const CPUCTL_ALIAS_EN: u32 = 1 << 6;
    pub const HWCFG2_RESET_READY: u32 = 1 << 31;
    pub const HWCFG2_MEM_SCRUBBING: u32 = 1 << 12;
    pub const RISCV_CPUCTL_ACTIVE: u32 = 1 << 7;
    pub const DMATRFCMD_IDLE: u32 = 1 << 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mmio;

    struct FakeMmio(u32);

    impl Mmio for FakeMmio {
        fn read(&mut self, offset: u32) -> u32 {
            assert_eq!(offset, THERM_TEMPENC);
            self.0
        }

        fn write(&mut self, _offset: u32, _value: u32) {}
    }

    #[test]
    fn decodes_ga104_therm_tempenc_integer_celsius() {
        // Hardware-verified on x17 RTX 3070 (v441): raw=56 -> 56 C, raw=58 -> 58 C.
        assert_eq!(decode_die_temp_mc(56), Some(56_000));
        assert_eq!(decode_die_temp_mc(58), Some(58_000));
        // Upper status/flag bits outside [13:0] are masked off.
        assert_eq!(decode_die_temp_mc(0x8000_003a), Some(58_000));
        assert_eq!(decode_die_temp_mc(0), Some(0));
        // Bus-error / asleep GPU sentinel returns None.
        assert_eq!(decode_die_temp_mc(u32::MAX), None);
    }

    #[test]
    fn reads_die_temp_mc_from_therm_tempenc_offset() {
        let mut mmio = FakeMmio(58);
        assert_eq!(read_die_temp_mc(&mut mmio), Some(58_000));
        let mut faulted = FakeMmio(u32::MAX);
        assert_eq!(read_die_temp_mc(&mut faulted), None);
    }
}
