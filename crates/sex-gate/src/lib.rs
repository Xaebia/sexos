// SPDX-License-Identifier: GPL-3.0-only
//! PKU gate stubs (kernel redesign Phase 6, `docs/handoff/PKU_GATES_STUDY_2026_11_18.md`).
//!
//! A gate stub lets a trusted service C call a fixed entry of another trusted service E
//! without entering the kernel. The kernel builds one stub per granted (C, E, entry) and
//! maps the page user-executable and read-only; it holds the only WRPKRU bytes outside
//! the kernel. This crate builds and checks those stubs. It never assembles: the
//! template comes from `stub.S` through `scripts/gen_gate_stub.py`, and [`build`] only
//! patches fields.
//!
//! Every WRPKRU in a stub writes one of three immediates and is checked against it:
//! `G` (frame key writable, all else disabled), `E` (the callee's keys, then a direct
//! call into the fixed entry once the frame page shows this stub on top), or `C` (the
//! caller's keys, then a return that takes RSP only from C's own return slot). That is
//! what makes jumping into the middle of a stub useless (study section 4.2).
#![no_std]

pub mod template;

/// A patchable field of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Matrix,
    Stubid,
    PkruG,
    PkruE,
    PkruC,
    Cpage,
    Epage,
    Emask,
    Entry,
    Areas,
}

/// Size of the per-task frame page at the start of the task's gate area; slot pages follow it.
pub const PAGE: u32 = 4096;
/// Deepest nesting of gate calls in one task.
pub const MAX_DEPTH: u64 = 32;
/// What a stub returns in RAX when the call matrix denies it.
pub const DENIED: u64 = u64::MAX;
/// Each task's gate area is `1 << AREA_SHIFT` bytes (frame page plus 63 slot pages).
pub const AREA_SHIFT: u32 = 18;

/// Frame page layout (offsets in the task's gate area). The frame key protects it: readable by every
/// domain, writable only while PKRU is the stub's `G` value.
pub mod frame {
    pub const CUR: usize = 0x00;
    pub const DEPTH: usize = 0x08;
    pub const ACTIVE: usize = 0x10;
    pub const FRAMES: usize = 0x40;
    pub const SCRATCH_TOP: usize = 0xFF0;
}

/// Slot page layout for one domain (that domain's key).
pub mod slot {
    pub const RSP: usize = 0x00;
    pub const ID: usize = 0x08;
    pub const SAVED: usize = 0x10; // rbx, rbp, r12, r13, r14, r15
    pub const STACK: usize = 0x40;
}

/// Area offset of the slot page for domain index `d` (domain 0's page follows the frame page).
pub const fn slot_offset(domain: u32) -> u32 {
    PAGE * (1 + domain)
}

/// PKRU with every key disabled except `open` (read-write) and `read_only` keys.
pub const fn pkru(open: u16, read_only: u16) -> u32 {
    let mut v = 0u32;
    let mut k = 0;
    while k < 16 {
        let bit = 1u16 << k;
        if open & bit == 0 {
            v |= if read_only & bit != 0 { 0b10 } else { 0b11 } << (2 * k);
        }
        k += 1;
    }
    v
}

/// Everything one stub needs.
#[derive(Clone, Copy, Debug)]
pub struct Stub {
    /// Address the stub will run at (for the rel32 into the callee).
    pub at: u64,
    /// Address of this stub's matrix byte (bit 0 = allowed), readable by the caller.
    pub matrix: u64,
    /// Nonzero id, unique among stubs; at most `i32::MAX` (it is a sign-extended imm32).
    pub id: u32,
    /// The protection key of the frame pages.
    pub frame_key: u8,
    /// Caller and callee PKRU values. Both must give the frame key read-only.
    pub caller_pkru: u32,
    pub callee_pkru: u32,
    /// Domain indexes of caller and callee (slot pages and the active mask).
    pub caller: u32,
    pub callee: u32,
    /// The callee's entry point.
    pub entry: u64,
    /// Base of the gate areas: a task's area is `areas + (IA32_TSC_AUX << AREA_SHIFT)`,
    /// read with RDPID. The kernel writes TSC_AUX on every task switch.
    pub areas: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadId,
    BadFrameKey,
    /// A domain PKRU must give the frame key read-only (AD=0, WD=1).
    FrameKeyNotReadOnly,
    SameDomain,
    BadDomain,
    /// The callee entry is not within ±2 GiB of the stub.
    EntryOutOfRange,
    /// Patched immediates formed key-register bytes (WRPKRU/XRSTOR/XRSTORS) somewhere
    /// other than the four WRPKRU instructions.
    KeyBytes(usize),
}

/// Domain indexes go up to this (63 slot pages, one bit each in the active mask).
pub const MAX_DOMAIN: u32 = 62;

/// The `G` value: frame key read-write, every other key disabled.
pub const fn gate_pkru(frame_key: u8) -> u32 {
    pkru(1 << frame_key, 0)
}

/// Builds one stub.
pub fn build(s: &Stub) -> Result<[u8; template::LEN], Error> {
    if s.id == 0 || s.id > i32::MAX as u32 {
        return Err(Error::BadId);
    }
    if s.frame_key == 0 || s.frame_key > 15 {
        return Err(Error::BadFrameKey);
    }
    let fk = 2 * s.frame_key as u32;
    for p in [s.caller_pkru, s.callee_pkru] {
        if (p >> fk) & 0b11 != 0b10 {
            return Err(Error::FrameKeyNotReadOnly);
        }
    }
    if s.caller == s.callee || s.caller_pkru == s.callee_pkru {
        return Err(Error::SameDomain);
    }
    if s.caller > MAX_DOMAIN || s.callee > MAX_DOMAIN {
        return Err(Error::BadDomain);
    }
    let rel = (s.entry as i128) - (s.at as i128 + template::RETURN as i128);
    if rel < i32::MIN as i128 || rel > i32::MAX as i128 {
        return Err(Error::EntryOutOfRange);
    }
    let mut out = template::TEMPLATE;
    for &(field, at, width, addend) in template::SITES {
        let value: u64 = match field {
            Field::Matrix => s.matrix,
            Field::Stubid => s.id as u64,
            Field::PkruG => gate_pkru(s.frame_key) as u64,
            Field::PkruE => s.callee_pkru as u64,
            Field::PkruC => s.caller_pkru as u64,
            Field::Cpage => (slot_offset(s.caller) + addend) as u64,
            Field::Epage => (slot_offset(s.callee) + addend) as u64,
            Field::Emask => 1u64 << s.callee,
            Field::Entry => rel as i32 as u32 as u64,
            Field::Areas => s.areas,
        };
        out[at..at + width as usize].copy_from_slice(&value.to_le_bytes()[..width as usize]);
    }
    let hits = key_bytes(&out);
    for h in hits.iter().flatten() {
        if !template::WRPKRU.contains(h) {
            return Err(Error::KeyBytes(*h));
        }
    }
    Ok(out)
}

/// Offsets of bytes the loader refuses (same rule as `scripts/key_bytes.py`):
/// WRPKRU (0F 01 EF), XRSTOR (0F AE /5, memory) and XRSTORS (0F C7 /3, memory).
pub fn key_bytes(code: &[u8]) -> [Option<usize>; 8] {
    let mut out = [None; 8];
    let mut n = 0;
    for i in 0..code.len().saturating_sub(2) {
        let (b1, b2) = (code[i + 1], code[i + 2]);
        let reg = (b2 >> 3) & 7;
        let memory = (b2 >> 6) != 3;
        let refused = (b1 == 0x01 && b2 == 0xEF)
            || (b1 == 0xAE && reg == 5 && memory)
            || (b1 == 0xC7 && reg == 3 && memory);
        if code[i] == 0x0F && refused {
            if n == out.len() {
                out[n - 1] = Some(usize::MAX);
                break;
            }
            out[n] = Some(i);
            n += 1;
        }
    }
    out
}
