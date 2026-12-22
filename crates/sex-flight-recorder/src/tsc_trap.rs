// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host-visible model for the lab TSC trap probe.
//!
//! `CR4.TSD=1` makes ring-3 `RDTSC`/`RDTSCP` raise #GP.  The kernel handler
//! must decode the faulting instruction, advance RIP over it and feed the
//! consumer a value from the recorder instead of the hardware TSC.  The two
//! pieces that can be tested off-target are here: the decoder and the oracle's
//! deterministic value sequence.

/// The ring-3 instructions the TSC trap understands.  Emulation writes EAX
/// and EDX (and ECX for `RDTSCP`); it never changes the other registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TscInstruction {
    Rdtsc,
    Rdtscp,
}

impl TscInstruction {
    /// Decode `RDTSC`/`RDTSCP` at the start of `bytes`, allowing legacy/REX
    /// prefixes the CPU accepts before them.  Returns the instruction and its
    /// total length, or `None` for every other byte sequence.
    pub fn decode(bytes: &[u8]) -> Option<(Self, usize)> {
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if matches!(b, 0x66 | 0x67 | 0xf2 | 0xf3) || (0x40..=0x4f).contains(&b) {
                i += 1;
            } else {
                break;
            }
        }
        let rest = bytes.get(i..)?;
        if rest.starts_with(&[0x0f, 0x31]) {
            Some((Self::Rdtsc, i + 2))
        } else if rest.starts_with(&[0x0f, 0x01, 0xf9]) {
            Some((Self::Rdtscp, i + 3))
        } else {
            None
        }
    }

    /// Fixed anchor/source for the FRX1 `ClockRead` record.  Source 1 is the
    /// TSC trap; 2 is RDTSCP.
    pub const fn source(self) -> u16 {
        match self {
            Self::Rdtsc => 1,
            Self::Rdtscp => 2,
        }
    }
}

/// First oracle value.  The high half is ASCII "SEXT" so a recorded line is
/// obviously an oracle value, not a hardware timestamp.
pub const TSC_ORACLE_BASE: u64 = 0x5345_5854_0000_1000;

/// The deterministic time-oracle answer for the n-th consumed timestamp.
pub const fn oracle_value(sequence: u64) -> u64 {
    TSC_ORACLE_BASE.wrapping_add(sequence)
}

/// Architectural register effects: `RAX`/`RDX` receive the low/high dwords
/// zero-extended (as RDTSC does); RDTSCP also leaves its 32-bit TSC_AUX in
/// ECX.  The kernel probe supplies 0 for TSC_AUX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterEffects {
    pub rax: u64,
    pub rdx: u64,
    pub rcx: Option<u64>,
}

pub const fn emulate(sequence: u64, instruction: TscInstruction) -> RegisterEffects {
    let value = oracle_value(sequence);
    let lo = value & (u32::MAX as u64);
    let hi = value >> 32;
    match instruction {
        TscInstruction::Rdtsc => RegisterEffects {
            rax: lo,
            rdx: hi,
            rcx: None,
        },
        TscInstruction::Rdtscp => RegisterEffects {
            rax: lo,
            rdx: hi,
            rcx: Some(0),
        },
    }
}
