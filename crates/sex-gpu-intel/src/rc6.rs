// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Intel Gen12 (Tiger Lake) GT RC6 residency counters & power-gating helpers.
//!
//! Residency counters (`0x138060`, `0x138108`, `0x130044`) sit in the always-on
//! GT status MMIO page (`0x130000..0x13FFFF`), so reading them never asserts
//! GT forcewake and never blocks RC6 deep sleep (Linux `intel_rc6.c`).

use crate::Mmio;

pub const GEN6_RC_CONTROL: u32 = 0x0000_A090;
pub const GEN6_RC_STATE: u32 = 0x0000_A094;
pub const GEN9_PG_ENABLE: u32 = 0x0000_A210;
pub const FORCEWAKE_ACK_GT: u32 = 0x0013_0044;
pub const GEN6_GT_CORE_STATUS: u32 = 0x0013_8060;
pub const GEN6_GT_GFX_RC6_LOCKED: u32 = 0x0013_8104;
pub const GEN6_GT_GFX_RC6: u32 = 0x0013_8108;
pub const GEN6_GT_GFX_RC6P: u32 = 0x0013_810C;
pub const GEN6_GT_GFX_RC6PP: u32 = 0x0013_8110;

pub const PG_RENDER: u32 = 1 << 0;
pub const PG_MEDIA: u32 = 1 << 1;
pub const PG_MEDIA_SAMPLER: u32 = 1 << 2;
pub const PG_ALL: u32 = PG_RENDER | PG_MEDIA | PG_MEDIA_SAMPLER;

pub const FORCEWAKE_ACK_KERNEL: u32 = 1 << 0;
/// Gen12 RC6 residency counter increments in 1.28 us ticks (128/100 us).
pub const RC6_TICK_NUM: u64 = 128;
pub const RC6_TICK_DEN: u64 = 100;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Residency {
    pub gt_core_status: u32,
    pub fw_ack_gt: u32,
    pub rc6_raw: u32,
}

impl Residency {
    /// Reads always-on GT status and RC6 residency without waking the GT.
    pub fn read(m: &mut impl Mmio) -> Self {
        Self {
            gt_core_status: m.read(GEN6_GT_CORE_STATUS),
            fw_ack_gt: m.read(FORCEWAKE_ACK_GT),
            rc6_raw: m.read(GEN6_GT_GFX_RC6),
        }
    }

    /// True when the GT reports RC6 (`gt_core_status[2:0] == 3`) and kernel forcewake is clear.
    pub fn in_rc6(&self) -> bool {
        self.gt_core_status != u32::MAX
            && (self.gt_core_status & 0x7) == 3
            && (self.fw_ack_gt & FORCEWAKE_ACK_KERNEL) == 0
    }

    /// Microseconds spent in RC6 between two samples (wrapping 32-bit 1.28 us counter).
    pub fn delta_us(before: Self, after: Self) -> u64 {
        let ticks = after.rc6_raw.wrapping_sub(before.rc6_raw) as u64;
        (ticks * RC6_TICK_NUM) / RC6_TICK_DEN
    }
}

/// Enables render/media/sampler power gating (`GEN9_PG_ENABLE`). Caller must hold GT forcewake.
pub fn enable_power_gating(m: &mut impl Mmio) {
    m.write(GEN9_PG_ENABLE, PG_ALL);
}
