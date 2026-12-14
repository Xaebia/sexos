// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` formal state-machine proof for Tier 0 CET/PKU call gates.
//!
//! Verifies three Ring-0 / Ring-3 isolation invariants over plain data and `core::sync::atomic`:
//! 1. **Trampoline exclusivity**: only kernel-minted, RX-only, key-0 trampoline pages starting
//!    with `ENDBR64` (`F3 0F 1E FA`) and containing only ERIM-checked `WRPKRU` (`0F 01 EF`)
//!    instructions (zero stray `WRPKRU`/`XRSTOR`/`XRSTORS` bytes) may transition between PKU
//!    protection domains `1..=15`.
//! 2. **Key 0 write protection (`WD0 == 1`)**: kernel / shared RO key 0 is write-disabled
//!    before, during, and after every call-gate entry, exit, and fault/exception return.
//! 3. **O(1) cross-core fail-closed revocation**: revoking a call-gate descriptor clears
//!    `LIVE` in one atomic CAS while keeping monotonic per-slot generations, so every core
//!    fails closed on its next O(1) acquire load and never aliases a re-minted slot.
#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, Ordering::*};

pub const ENDBR64: [u8; 4] = [0xF3, 0x0F, 0x1E, 0xFA];
pub const WRPKRU: [u8; 3] = [0x0F, 0x01, 0xEF];
pub const WD0_BIT: u32 = 1 << 1;
pub const DENY_ALL_PKRU: u32 = 0xFFFF_FFFF;
pub const MAX_GATES: usize = 64;
pub const MAX_DEPTH: usize = 32;
const LIVE: u64 = 1 << 32;
const CHK: [u8; 8] = [0x31, 0xC9, 0x31, 0xD2, 0x0F, 0x01, 0xEF, 0x3D];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    BadDomain, UntrustedPage, MissingEndbr64, StrayKeyBytes(usize),
    Key0Writable, Revoked, StackViolation, Exhausted,
}
use GateError::*;

/// Attested Ring-0 trampoline `(kernel_minted_rx_key0, code_bytes, wrpkru_offsets)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trampoline<'a>(pub bool, pub &'a [u8], pub &'a [usize]);
/// Opaque call-gate handle `(slot, monotonic generation)`.
pub type GateHandle = (u16, u32);
/// PKRU values `(before, during, after)` witnessed across a transition (`WD0 == 1` on all three).
pub type Trace = (u32, u32, u32);
type Res<T> = Result<T, GateError>;

/// True iff Key 0 (kernel / shared RO) is write-disabled (`WD0 == 1`).
pub const fn wd0_protected(pkru: u32) -> bool { pkru & WD0_BIT != 0 }

/// Ring-3 PKRU for `d` in `1..=15` (`fk = 0` or `1..=15 != d`): Key 0 RO (`WD0=1`), `d` RW, `fk` RO.
pub const fn domain_pkru(d: u8, fk: u8) -> Option<u32> {
    let base = (DENY_ALL_PKRU & !1) & !(3 << (2 * (d & 15) as u32));
    match (d, fk) {
        (1..=15, 0) => Some(base),
        (1..=15, 1..=15) if fk != d => Some(base & !(1 << (2 * fk as u32))),
        _ => None,
    }
}

/// Trampoline `G` PKRU: only `fk` (`1..=15`) RW; Key 0 and all other keys disabled (`WD0=1`).
pub const fn gate_pkru(fk: u8) -> Option<u32> {
    if fk > 0 && fk < 16 { Some(DENY_ALL_PKRU & !(3 << (2 * fk as u32))) } else { None }
}

/// Matches `scripts/key_bytes.py` & `sex_pdx::program_code::refused`: `WRPKRU`, `XRSTOR`, `XRSTORS`.
pub const fn is_refused_key_insn(b0: u8, b1: u8, b2: u8) -> bool {
    let (r, m) = ((b2 >> 3) & 7, b2 >> 6 != 3);
    let op = (b1 == 1 && b2 == 0xEF) || (b1 == 0xAE && r == 5 && m) || (b1 == 0xC7 && r == 3 && m);
    b0 == 0x0F && op
}

fn le32(b: &[u8], i: usize) -> u32 { u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }

/// Verifies a kernel-minted CET/PKU trampoline (`ENDBR64` at 0, RX key-0, zero stray key bytes,
/// every `WRPKRU` ERIM-checked with `WD0 == 1`, and every `req` immediate present).
pub fn verify_trampoline(t: &Trampoline<'_>, req: &[u32]) -> Res<()> {
    let (b, ok) = (t.1, t.0 && !t.2.is_empty() && req.len() < 32);
    ok.then_some(()).ok_or(UntrustedPage)?;
    let eb = b.starts_with(&ENDBR64);
    eb.then_some(()).ok_or(MissingEndbr64)?;
    for (i, s) in b.windows(3).enumerate() {
        let bad = is_refused_key_insn(s[0], s[1], s[2]) && (s != WRPKRU || !t.2.contains(&i));
        (!bad).then_some(()).ok_or(StrayKeyBytes(i))?;
    }
    let mut hit = 0u32;
    for &w in t.2 {
        let hdr = w >= 9 && w + 10 <= b.len() && b[w - 9] == 0xB8 && b[w - 4..w + 4] == CHK;
        hdr.then_some(()).ok_or(UntrustedPage)?;
        let (imm, n, d4) = (le32(b, w - 8), w + 14, |o| le32(b, o) as i32 as isize);
        let tgt = match &b[w + 8..] {
            [0x75, d, ..] => (w + 10).checked_add_signed(*d as i8 as isize),
            [0x0F, 0x85, ..] if n <= b.len() => n.checked_add_signed(d4(w + 10)),
            _ => None,
        };
        let eq = imm == le32(b, w + 4) && tgt.and_then(|x| b.get(x..x + 2)) == Some(&[0x0F, 0x0B]);
        eq.then_some(()).ok_or(UntrustedPage)?;
        wd0_protected(imm).then_some(()).ok_or(Key0Writable)?;
        (0..req.len()).for_each(|i| hit |= ((imm == req[i]) as u32) << i);
    }
    let all = hit == (1u32 << req.len()) - 1;
    all.then_some(()).ok_or(UntrustedPage)
}

/// Shared multi-core call-gate descriptor table with O(1) lock-free atomic revocation.
pub struct GateTable([AtomicU64; MAX_GATES]);

impl GateTable {
    pub const fn new() -> Self { Self([const { AtomicU64::new(0) }; MAX_GATES]) }

    fn live(&self, h: GateHandle) -> Res<(&AtomicU64, u64)> {
        let s = self.0.get(h.0 as usize).ok_or(Revoked)?;
        let w = s.load(Acquire);
        let ok = w & LIVE != 0 && w as u32 == h.1;
        ok.then_some((s, w)).ok_or(Revoked)
    }

    pub fn mint(&self, c: u8, e: u8, fk: u8, t: &Trampoline<'_>) -> Res<GateHandle> {
        let cp = domain_pkru(c, fk).ok_or(BadDomain)?;
        let ep = domain_pkru(e, fk).filter(|_| c != e).ok_or(BadDomain)?;
        verify_trampoline(t, &[gate_pkru(fk).unwrap_or(ep), ep, cp])?;
        for (i, s) in self.0.iter().enumerate() {
            let cur = s.load(Acquire);
            if cur & LIVE == 0 {
                let g = (cur as u32).checked_add(1).ok_or(Exhausted)?;
                let w = g as u64 | LIVE | (c as u64) << 33 | (e as u64) << 37 | (fk as u64) << 41;
                if s.compare_exchange(cur, w, AcqRel, Acquire).is_ok() { return Ok((i as u16, g)); }
            }
        }
        Err(Exhausted)
    }

    /// O(1) cross-core fail-closed revocation: clears `LIVE` in one atomic CAS.
    pub fn revoke(&self, h: GateHandle) -> Res<()> {
        let (s, c) = self.live(h)?;
        let ok = s.compare_exchange(c, c & !LIVE, AcqRel, Acquire).is_ok();
        ok.then_some(()).ok_or(Revoked)
    }

    /// O(1) lock-free lookup returning `(caller, callee, frame_key)` iff live & generation matches.
    pub fn lookup(&self, h: GateHandle) -> Res<(u8, u8, u8)> {
        let w = self.live(h)?.1;
        Ok(((w >> 33) as u8 & 15, (w >> 37) as u8 & 15, (w >> 41) as u8 & 15))
    }
}

/// Per-core CET/PKU call-gate execution state `(dom, pkru, active_mask, depth, frames)`.
pub struct CoreState(u8, u32, u16, usize, [(u8, u8, u8, u32); MAX_DEPTH]);

impl CoreState {
    pub fn new(dom: u8, fk: u8) -> Res<Self> {
        let p = domain_pkru(dom, fk).ok_or(BadDomain)?;
        let fs = [(0, 0, 0, DENY_ALL_PKRU); MAX_DEPTH];
        Ok(Self(dom, p, 1 << dom, 0, fs))
    }

    pub const fn state(&self) -> (u8, u32, usize) { (self.0, self.1, self.3) }

    /// Single transition choke point enforcing `WD0 == 1` before, during, and after every step.
    fn step(&mut self, dom: u8, mid: u32, after: u32) -> Res<Trace> {
        let before = self.1;
        if !wd0_protected(before & mid & after) {
            self.1 = DENY_ALL_PKRU;
            return Err(Key0Writable);
        }
        (self.0, self.1) = (dom, after);
        Ok((before, mid, after))
    }

    pub fn enter(&mut self, g: &GateTable, h: GateHandle, t: &Trampoline, at: usize) -> Res<Trace> {
        self.step(self.0, self.1, self.1)?;
        (at == 0).then_some(()).ok_or(MissingEndbr64)?;
        let (c, e, fk) = g.lookup(h)?;
        let ok = c == self.0 && self.3 < MAX_DEPTH && self.2 & (1 << e) == 0;
        ok.then_some(()).ok_or(StackViolation)?;
        let after = domain_pkru(e, fk).ok_or(BadDomain)?;
        let mid = gate_pkru(fk).unwrap_or(after);
        verify_trampoline(t, &[mid, after, self.1])?;
        let tr = self.step(e, mid, after)?;
        self.4[self.3] = (c, e, fk, tr.0);
        (self.3, self.2) = (self.3 + 1, self.2 | 1 << e);
        Ok(tr)
    }

    pub fn exit(&mut self, t: &Trampoline) -> Res<Trace> {
        self.step(self.0, self.1, self.1)?;
        (self.3 > 0).then_some(()).ok_or(StackViolation)?;
        let (c, e, fk, after) = self.4[self.3 - 1];
        let mid = gate_pkru(fk).unwrap_or(after);
        verify_trampoline(t, &[mid, after])?;
        let tr = self.step(c, mid, after)?;
        (self.3, self.2) = (self.3 - 1, self.2 & !(1 << e));
        Ok(tr)
    }

    /// Fault/exception return (`IRETQ`), optionally unwinding a faulted callee frame.
    pub fn fault_return(&mut self, unwind: bool, ret: Option<u32>) -> Res<Trace> {
        let f = (unwind && self.3 > 0).then(|| self.4[self.3 - 1]);
        let (dom, def) = f.map_or((self.0, self.1), |x| (x.0, x.3));
        let tr = self.step(dom, self.1 | WD0_BIT, ret.unwrap_or(def))?;
        let _ = f.map(|x| (self.3, self.2) = (self.3 - 1, self.2 & !(1 << x.1)));
        Ok(tr)
    }
}

#[cfg(test)]
#[path = "../tests/unit/pku_callgate_model.rs"]
mod tests;
