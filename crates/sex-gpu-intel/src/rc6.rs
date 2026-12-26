// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GT render standby (RC6) for Gen11/Gen12 (Tiger Lake).
//!
//! Firmware leaves RC6 off (`RC_CONTROL` = 0 on the x17), so the GT never
//! powers down and the package cannot go below PC2 even with nothing drawn.
//! This is the hardware-timer mode that i915 uses on Tiger Lake when GuC
//! submission is off: the GT enters RC6 by itself after an idle interval and
//! wakes on any access. Values follow i915's `gen11_rc6_enable` (read for the
//! register list and numbers; this is our own code). Media engine
//! `RING_MAX_IDLE` and the per-VDBOX power gates are left at their reset
//! values: a guess that they don't matter while no media engine is used.

use crate::{wait_for, Error, Mmio};

/// `GEN6_RC_CONTROL`.
pub const RC_CONTROL: u32 = 0xa090;
/// `GEN6_RC_STATE` (software target state, bits 18:16).
pub const RC_STATE: u32 = 0xa094;
pub const RC6_WAKE_RATE_LIMIT: u32 = 0xa09c;
pub const MEDIA_WAKE_RATE_LIMIT: u32 = 0xa0a0;
pub const RC_EVALUATION_INTERVAL: u32 = 0xa0a8;
pub const RC_IDLE_HYSTERESIS: u32 = 0xa0ac;
pub const RC_SLEEP: u32 = 0xa0b0;
pub const RC6_THRESHOLD: u32 = 0xa0b8;
pub const MEDIA_PG_IDLE_HYSTERESIS: u32 = 0xa0c4;
pub const RENDER_PG_IDLE_HYSTERESIS: u32 = 0xa0c8;
pub const PG_ENABLE: u32 = 0xa210;
pub const GUC_MAX_IDLE_COUNT: u32 = 0xc3e4;
/// `GEN6_GT_CORE_STATUS`: bits 2:0 = current RC state (3 = RC6).
pub const GT_CORE_STATUS: u32 = 0x138060;
/// `GEN6_GT_GFX_RC6`: RC6 residency, counts while the GT is in RC6.
pub const RC6_RESIDENCY: u32 = 0x138108;

/// `RING_MAX_IDLE` of the render (0x2000) and copy (0x22000) engines.
pub const RING_MAX_IDLE: [u32; 2] = [0x2000 + 0x54, 0x22000 + 0x54];

pub const CTL_RC6_ENABLE: u32 = 1 << 18;
pub const CTL_EI_MODE_1: u32 = 1 << 27;
pub const CTL_HW_ENABLE: u32 = 1 << 31;
/// Hardware decides entry and exit; RC6 allowed; evaluation-interval mode 1.
pub const CTL_ENABLE: u32 = CTL_HW_ENABLE | CTL_RC6_ENABLE | CTL_EI_MODE_1;

pub const PG_RENDER: u32 = 1 << 0;
pub const PG_MEDIA: u32 = 1 << 1;
pub const PG_MEDIA_SAMPLER: u32 = 1 << 2;

/// GT and render forcewake requests and their acknowledges.
pub const FORCEWAKE_GT: u32 = 0xa188;
pub const FORCEWAKE_ACK_GT: u32 = 0x130044;
pub const FORCEWAKE_RENDER: u32 = 0xa278;
pub const FORCEWAKE_ACK_RENDER: u32 = 0x0d84;
const FW_BIT: u32 = 1;

/// The registers written, in order, after forcewake is held. `RC_CONTROL`
/// comes last so the hardware starts counting only once the rest is set.
pub const PROGRAM: [(u32, u32); 13] = [
    (RC6_WAKE_RATE_LIMIT, 54 << 16 | 85),
    (MEDIA_WAKE_RATE_LIMIT, 150),
    (RC_EVALUATION_INTERVAL, 125_000), // 125000 x 1280 ns = 160 ms
    (RC_IDLE_HYSTERESIS, 25),          // 32 µs
    (RING_MAX_IDLE[0], 10),
    (RING_MAX_IDLE[1], 10),
    (GUC_MAX_IDLE_COUNT, 0xa),
    (RC_SLEEP, 0),
    (RC6_THRESHOLD, 50_000),           // 50 of every 125 ms idle -> RC6
    (MEDIA_PG_IDLE_HYSTERESIS, 60),
    (RENDER_PG_IDLE_HYSTERESIS, 60),
    (PG_ENABLE, PG_RENDER | PG_MEDIA | PG_MEDIA_SAMPLER),
    (RC_CONTROL, CTL_ENABLE),
];

/// What the GT looked like before we touched it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Before { pub rc_control: u32, pub pg_enable: u32, pub fw_ack_gt: u32, pub fw_ack_render: u32 }

const fn masked(on: bool) -> u32 { if on { FW_BIT << 16 | FW_BIT } else { FW_BIT << 16 } }

fn forcewake(m: &mut impl Mmio, on: bool, budget: u32) -> Result<(), Error> {
    let want = if on { FW_BIT } else { 0 };
    m.write(FORCEWAKE_GT, masked(on));
    m.write(FORCEWAKE_RENDER, masked(on));
    wait_for(m, FORCEWAKE_ACK_GT, FW_BIT, want, budget)?;
    wait_for(m, FORCEWAKE_ACK_RENDER, FW_BIT, want, budget).map(|_| ())
}

/// Turn RC6 on: hold GT and render awake, write [`PROGRAM`], let go. The
/// forcewake is dropped even when programming fails, so we never leave the
/// GT pinned awake.
pub fn enable(m: &mut impl Mmio, budget: u32) -> Result<Before, Error> {
    let before = Before {
        rc_control: m.read(RC_CONTROL), pg_enable: m.read(PG_ENABLE),
        fw_ack_gt: m.read(FORCEWAKE_ACK_GT), fw_ack_render: m.read(FORCEWAKE_ACK_RENDER),
    };
    if let Err(e) = forcewake(m, true, budget) { let _ = forcewake(m, false, budget); return Err(e); }
    for &(reg, v) in PROGRAM.iter() { m.write(reg, v); }
    forcewake(m, false, budget)?;
    Ok(before)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake { regs: [(u32, u32); 32], n: usize, log: [(u32, u32); 32], w: usize, ack: bool }
    impl Fake {
        fn new(ack: bool) -> Self { Fake { regs: [(0, 0); 32], n: 0, log: [(0, 0); 32], w: 0, ack } }
        fn get(&self, r: u32) -> u32 { self.regs[..self.n].iter().find(|e| e.0 == r).map_or(0, |e| e.1) }
        fn set(&mut self, r: u32, v: u32) {
            if let Some(e) = self.regs[..self.n].iter_mut().find(|e| e.0 == r) { e.1 = v; } else { self.regs[self.n] = (r, v); self.n += 1; }
        }
    }
    impl Mmio for Fake {
        fn read(&mut self, r: u32) -> u32 { self.get(r) }
        fn write(&mut self, r: u32, v: u32) {
            self.log[self.w] = (r, v); self.w += 1;
            let ack = match r { FORCEWAKE_GT => Some(FORCEWAKE_ACK_GT), FORCEWAKE_RENDER => Some(FORCEWAKE_ACK_RENDER), _ => None };
            match ack {
                Some(a) if self.ack => self.set(a, v & FW_BIT),
                Some(_) => {}
                None => self.set(r, v),
            }
        }
    }

    #[test]
    fn enable_programs_then_releases() {
        let mut f = Fake::new(true);
        let before = enable(&mut f, 4).unwrap();
        assert_eq!(before.rc_control, 0);
        assert_eq!(f.get(RC_CONTROL), CTL_ENABLE);
        assert_eq!(f.get(RC6_THRESHOLD), 50_000);
        assert_eq!(f.get(PG_ENABLE), 0b111);
        // Forcewake on first, RC_CONTROL right before the release, release last.
        assert_eq!(f.log[0], (FORCEWAKE_GT, 0x1_0001));
        assert_eq!(f.log[2 + PROGRAM.len() - 1].0, RC_CONTROL);
        assert_eq!(f.log[f.w - 1], (FORCEWAKE_RENDER, 0x1_0000));
        assert_eq!(f.get(FORCEWAKE_ACK_GT), 0);
    }

    #[test]
    fn no_ack_writes_nothing_and_lets_go() {
        let mut f = Fake::new(false);
        assert_eq!(enable(&mut f, 4), Err(Error::Timeout(FORCEWAKE_ACK_GT)));
        assert_eq!(f.get(RC_CONTROL), 0);
        assert_eq!(f.log[f.w - 1], (FORCEWAKE_RENDER, 0x1_0000));
    }
}
