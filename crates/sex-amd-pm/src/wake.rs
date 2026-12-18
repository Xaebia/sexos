// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! ACPI S0i3 (`s2idle`) wake GPE planning & FCH GPE0 register save/arm/restore.
//!
//! Hardware / ACPI assumptions (Rule 9):
//! - Studied against Linux `drivers/acpi/sleep.c`, `drivers/acpi/wake.c`, and
//!   `drivers/platform/x86/amd/pmc/pmc.c`: before entering `s2idle` (`S0i3`), only GPEs
//!   corresponding to `_PRW` wake-capable devices (and fixed ACPI events) should be
//!   enabled in `FADT.GPE0_BLK`; pre-sleep status bits are cleared (write-1-to-clear),
//!   and on wake the fired wake GPE handlers (`\_GPE._Lxx` / `_Exx`) run before
//!   restoring the pre-sleep GPE0 enable register mask.
//! - FADT GPE0 layout: `half = gpe0_block_length / 2` bytes (`<= 32` bytes = 256 GPEs).
//!   Status registers live at `[0 .. half)` (W1C) and enable registers at
//!   `[half .. 2 * half)`.
//! - Never run on Intel platforms (`sexacpi` gates this behind `amd::Amd` so x17 GPE0
//!   registers remain untouched).

/// Up to 256 GPE bits (`32 * 8`).
pub const MAX_GPE0_HALF_BYTES: usize = 32;

/// A single decoded `_PRW` wake GPE target (`gpe < 256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeGpe {
    pub gpe: u8,
    pub deepest_s_state: u8,
}

/// Decodes element 0 (GPE bit number) and element 1 (deepest S-state) from an
/// ACPI `_PRW` package. Both integer GPE indices and `[GPE_dev, bit]` package
/// references with bit < 256 reduce to `gpe: Some(bit)`.
pub fn parse_prw(gpe_index: Option<u64>, deepest_s_state: u64) -> Option<WakeGpe> {
    let bit = gpe_index?;
    if bit >= 256 || deepest_s_state > 5 {
        return None;
    }
    Some(WakeGpe {
        gpe: bit as u8,
        deepest_s_state: deepest_s_state as u8,
    })
}

/// 256-bit GPE bitmask (status / enable bytes per GPE0 block).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpeMask {
    bytes: [u8; MAX_GPE0_HALF_BYTES],
}

impl GpeMask {
    pub const fn empty() -> Self {
        Self { bytes: [0u8; MAX_GPE0_HALF_BYTES] }
    }

    pub fn insert(&mut self, gpe: u8) {
        let idx = (gpe as usize) / 8;
        let bit = (gpe as usize) % 8;
        if idx < MAX_GPE0_HALF_BYTES {
            self.bytes[idx] |= 1u8 << bit;
        }
    }

    pub fn contains(&self, gpe: u8) -> bool {
        let idx = (gpe as usize) / 8;
        let bit = (gpe as usize) % 8;
        idx < MAX_GPE0_HALF_BYTES && (self.bytes[idx] & (1u8 << bit)) != 0
    }

    pub fn byte(&self, idx: usize) -> u8 {
        if idx < MAX_GPE0_HALF_BYTES { self.bytes[idx] } else { 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.iter().all(|&b| b == 0)
    }

    pub fn count_ones(&self) -> u32 {
        self.bytes.iter().map(|b| b.count_ones()).sum()
    }

    /// Invokes `f(gpe)` for every set bit in ascending GPE order.
    pub fn for_each(&self, mut f: impl FnMut(u8)) {
        for (i, &byte) in self.bytes.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            for b in 0..8u8 {
                if byte & (1u8 << b) != 0 {
                    f((i as u8) * 8 + b);
                }
            }
        }
    }
}

/// Set of GPE0 wake bits discovered from ACPI `_PRW` objects for S0i3 sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WakePlan {
    mask: GpeMask,
}

impl WakePlan {
    pub const fn empty() -> Self {
        Self { mask: GpeMask::empty() }
    }

    /// Adds a `_PRW` wake descriptor when it is valid for S0i3 / S3 (`deepest >= 3` or S0ix `>= 0`).
    pub fn add(&mut self, g: WakeGpe) {
        self.mask.insert(g.gpe);
    }

    pub fn mask(&self) -> &GpeMask {
        &self.mask
    }

    pub fn len(&self) -> u32 {
        self.mask.count_ones()
    }

    pub fn is_empty(&self) -> bool {
        self.mask.is_empty()
    }
}

/// Snapshot of the FCH GPE0 enable register bytes before sleep, used to restore cleanly on wake.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedGpeEnable {
    pub half_bytes: usize,
    pub saved: [u8; MAX_GPE0_HALF_BYTES],
}

/// Clears pending GPE0 wake status bits (W1C), saves pre-sleep GPE0 enable bytes,
/// and enables every wake GPE listed in `plan` (`read_en`/`write_en` indexed `0..half_bytes`,
/// `clear_sts` indexed `0..half_bytes`).
pub fn arm_wake_gpes(
    half_bytes: usize,
    plan: &WakePlan,
    mut read_en: impl FnMut(usize) -> u8,
    mut write_en: impl FnMut(usize, u8),
    mut clear_sts: impl FnMut(usize, u8),
) -> SavedGpeEnable {
    if plan.is_empty() {
        return SavedGpeEnable::default();
    }
    let n = half_bytes.min(MAX_GPE0_HALF_BYTES);
    let mut out = SavedGpeEnable {
        half_bytes: n,
        saved: [0u8; MAX_GPE0_HALF_BYTES],
    };
    for i in 0..n {
        out.saved[i] = read_en(i);
        let want = plan.mask.byte(i);
        if want != 0 {
            clear_sts(i, want);
            write_en(i, out.saved[i] | want);
        }
    }
    out
}

/// Reads and clears any armed wake GPE status bits after S0i3 exit, returning the fired mask.
pub fn take_fired_wake_gpes(
    half_bytes: usize,
    plan: &WakePlan,
    mut read_sts: impl FnMut(usize) -> u8,
    mut clear_sts: impl FnMut(usize, u8),
) -> GpeMask {
    let n = half_bytes.min(MAX_GPE0_HALF_BYTES);
    let mut fired = GpeMask::empty();
    for i in 0..n {
        let mask = plan.mask.byte(i);
        if mask == 0 {
            continue;
        }
        let sts = read_sts(i) & mask;
        if sts != 0 {
            fired.bytes[i] = sts;
            clear_sts(i, sts);
        }
    }
    fired
}

/// Restores the pre-sleep GPE0 enable register snapshot.
pub fn restore_gpe_enable(saved: &SavedGpeEnable, mut write_en: impl FnMut(usize, u8)) {
    let n = saved.half_bytes.min(MAX_GPE0_HALF_BYTES);
    for i in 0..n {
        write_en(i, saved.saved[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prw_plan_arms_fires_and_restores_gpe0() {
        let mut plan = WakePlan::empty();
        assert!(parse_prw(Some(256), 3).is_none());
        assert!(parse_prw(None, 3).is_none());
        plan.add(parse_prw(Some(0x03), 3).unwrap());
        plan.add(parse_prw(Some(0x18), 4).unwrap());
        assert_eq!(plan.len(), 2);

        let sts = core::cell::Cell::new([0x08u8, 0x00, 0x00, 0x00]); // stale GPE 3 before sleep
        let en = core::cell::Cell::new([0x01u8, 0x00, 0x00, 0x00]); // GPE 0 pre-enabled

        let saved = arm_wake_gpes(
            4,
            &plan,
            |i| en.get()[i],
            |i, v| {
                let mut arr = en.get();
                arr[i] = v;
                en.set(arr);
            },
            |i, w1c| {
                let mut arr = sts.get();
                arr[i] &= !w1c;
                sts.set(arr);
            },
        );
        // Pre-sleep stale status on armed bit 3 cleared, GPE 3 + 24 armed alongside GPE 0
        assert_eq!(sts.get()[0], 0x00);
        assert_eq!(en.get()[0], 0x09);
        assert_eq!(en.get()[3], 0x01);

        // Simulate wake trigger on GPE 24 (byte 3 bit 0)
        {
            let mut arr = sts.get();
            arr[3] = 0x01;
            sts.set(arr);
        }
        let fired = take_fired_wake_gpes(
            4,
            &plan,
            |i| sts.get()[i],
            |i, w1c| {
                let mut arr = sts.get();
                arr[i] &= !w1c;
                sts.set(arr);
            },
        );
        assert!(fired.contains(0x18));
        assert!(!fired.contains(0x03));
        assert_eq!(sts.get()[3], 0x00);

        let mut collected = [0u8; 4];
        let mut idx = 0;
        fired.for_each(|g| {
            collected[idx] = g;
            idx += 1;
        });
        assert_eq!(&collected[..idx], &[0x18]);

        restore_gpe_enable(&saved, |i, v| {
            let mut arr = en.get();
            arr[i] = v;
            en.set(arr);
        });
        assert_eq!(en.get(), [0x01, 0x00, 0x00, 0x00]);
    }
}
