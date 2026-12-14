// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The SMU mailbox: one message at a time through three 32-bit registers.
//!
//! 1. Wait until the response register is non-zero (the previous message finished).
//! 2. Write 0 to the response register, the argument, then the message id.
//! 3. Wait until the response register is non-zero again: 1 is success, 0xFC busy,
//!    0xFD a prerequisite missing, 0xFE an unknown message, 0xFF failed.
//! 4. On success a "get" message leaves its answer in the argument register.
//!
//! Each wait polls every 50 µs, at most 20,000 times (one second). A "get" waits at least
//! 2 ms before reading the answer.
//!
//! Linux (`amd_pmc_send_cmd`, `amd_pmf_send_cmd`) reports busy as -EBUSY, unknown as -EINVAL
//! and folds prerequisite, failed and any other value into -EIO; [`Error`] keeps them apart
//! for the log only, every caller treats them alike.

/// The mailbox page (offsets from its base) and a way to wait.
pub trait Regs {
    fn read32(&mut self, offset: u32) -> u32;
    fn write32(&mut self, offset: u32, value: u32);
    fn delay_us(&mut self, us: u32);
}

/// Register offsets of one mailbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout { pub message: u32, pub argument: u32, pub response: u32 }

/// PMC (s2idle) mailbox on root complexes 0x15D0 through 0x14E8 (Linux `AMD_PMC_REGISTER_*`).
pub const PMC_V1: Layout = Layout { message: 0x538, argument: 0x9BC, response: 0x980 };
/// PMC mailbox behind root complexes 0x1507 and 0x1122 (Linux `AMD_PMC_REGISTER_MSG_1AH_20H`).
pub const PMC_1AH: Layout = Layout { message: 0x938, argument: 0x9BC, response: 0x980 };
/// PMC mailbox behind root complexes 0x115B and 0x1B20 (Linux `*_1AH_80H`).
pub const PMC_1AH_M80: Layout = Layout { message: 0xA10, argument: 0xA18, response: 0xA14 };
/// PMF mailbox behind root complexes 0x14B5, 0x14E8, 0x1507, 0x1122 (Linux `amd_pmf_smu_regs_v1`).
pub const PMF_V1: Layout = Layout { message: 0xA18, argument: 0xA58, response: 0xA78 };
/// PMF mailbox behind root complex 0x115B (Linux `amd_pmf_smu_regs_v2`, first argument register).
pub const PMF_V2: Layout = Layout { message: 0xA04, argument: 0xA0C, response: 0xA08 };

pub const OK: u32 = 0x01;
pub const BUSY: u32 = 0xFC;
pub const PREREQ: u32 = 0xFD;
pub const UNKNOWN: u32 = 0xFE;
pub const FAILED: u32 = 0xFF;

pub const POLL_US: u32 = 50;
pub const POLL_MAX: u32 = 20_000;
/// Firmware may need a moment before a "get" answer is in the argument register (Linux
/// sleeps 2-30 ms; we wait the minimum).
pub const GET_SETTLE_US: u32 = 2_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The previous message never finished.
    NotReady,
    /// No answer within the poll limit.
    Timeout,
    Busy,
    Prerequisite,
    Unknown,
    /// 0xFF or anything else.
    Failed(u32),
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::NotReady => "not_ready", Error::Timeout => "timeout", Error::Busy => "busy",
            Error::Prerequisite => "prerequisite", Error::Unknown => "unknown_message", Error::Failed(_) => "failed",
        }
    }
}

fn wait(r: &mut impl Regs, l: &Layout) -> Option<u32> {
    for _ in 0..POLL_MAX {
        let v = r.read32(l.response);
        if v != 0 { return Some(v); }
        r.delay_us(POLL_US);
    }
    None
}

/// Sends `message` with `argument`. With `get`, returns the argument register afterwards.
pub fn send(r: &mut impl Regs, l: &Layout, message: u8, argument: u32, get: bool) -> Result<Option<u32>, Error> {
    wait(r, l).ok_or(Error::NotReady)?;
    r.write32(l.response, 0);
    r.write32(l.argument, argument);
    r.write32(l.message, message as u32);
    match wait(r, l).ok_or(Error::Timeout)? {
        OK if get => { r.delay_us(GET_SETTLE_US); Ok(Some(r.read32(l.argument))) }
        OK => Ok(None),
        BUSY => Err(Error::Busy),
        PREREQ => Err(Error::Prerequisite),
        UNKNOWN => Err(Error::Unknown),
        v => Err(Error::Failed(v)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Smu;

    #[test]
    fn order_and_answer() {
        let mut s = Smu::new(PMC_1AH);
        s.answers.push((0x02, 0x005D_4A00));
        assert_eq!(send(&mut s, &PMC_1AH, 0x02, 0, true), Ok(Some(0x005D_4A00)));
        // Response cleared, then argument, then message.
        assert_eq!(&s.writes[s.writes.len() - 3..], &[(0x980, 0), (0x9BC, 0), (0x938, 2)]);
        assert_eq!(send(&mut s, &PMC_1AH, 0x03, 1, false), Ok(None));
        assert_eq!(s.messages.last(), Some(&(0x03, 1)));
        // Only the "get" waited for its answer to settle.
        assert_eq!(s.waited_us, GET_SETTLE_US as u64);
    }

    #[test]
    fn errors() {
        let mut s = Smu::new(PMF_V1);
        s.reply = UNKNOWN;
        assert_eq!(send(&mut s, &PMF_V1, 0x7F, 0, false), Err(Error::Unknown));
        s.reply = BUSY;
        assert_eq!(send(&mut s, &PMF_V1, 0x03, 0, false), Err(Error::Busy));
        s.reply = PREREQ;
        assert_eq!(send(&mut s, &PMF_V1, 0x03, 0, false), Err(Error::Prerequisite));
        s.reply = FAILED;
        assert_eq!(send(&mut s, &PMF_V1, 0x03, 0, false), Err(Error::Failed(FAILED)));
        s.reply = 0x42;
        assert_eq!(send(&mut s, &PMF_V1, 0x03, 0, false), Err(Error::Failed(0x42)));
        // A refused "get" reads no answer, and the next message still goes out (the
        // response register is non-zero again).
        s.reply = OK;
        s.refuse.push((0x0B, BUSY));
        assert_eq!(send(&mut s, &PMF_V1, 0x0B, 0, true), Err(Error::Busy));
        assert_eq!(send(&mut s, &PMF_V1, 0x0B, 0, true), Ok(Some(0)));
        // A hung SMU: never answers, and the wait gives up after one simulated second.
        let mut hung = Smu::new(PMF_V1);
        hung.hung = true;
        assert_eq!(send(&mut hung, &PMF_V1, 0x03, 0, false), Err(Error::NotReady));
        assert_eq!(hung.waited_us, (POLL_US * POLL_MAX) as u64);
        let mut slow = Smu::new(PMF_V1);
        slow.never_finish = true;
        assert_eq!(send(&mut slow, &PMF_V1, 0x03, 0, false), Err(Error::Timeout));
    }
}
