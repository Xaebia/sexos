// SPDX-License-Identifier: GPL-3.0-only
//! Fail-closed hardware CSPRNG (`asm!` `rdseed` preferred, `rdrand` fallback,
//! `cpuid` via `asm!`; zero intrinsics and zero timer-only fallback), mixed
//! through SHA-256 with a running pool and counter.
use rand_core::{CryptoRng, RngCore};
use sha2::{Digest, Sha256};

pub struct HwRng {
    pool: [u8; 32],
    n: u64,
    has_rdseed: bool,
    has_rdrand: bool,
}

impl HwRng {
    pub fn new() -> Option<HwRng> {
        let (has_rdseed, has_rdrand) = hw_caps();
        if !has_rdseed && !has_rdrand {
            return None;
        }
        let mut pool = [0u8; 32];
        if !fill_hw(&mut pool, has_rdseed, has_rdrand) {
            return None;
        }
        Some(HwRng {
            pool,
            n: 0,
            has_rdseed,
            has_rdrand,
        })
    }
}

impl Drop for HwRng {
    fn drop(&mut self) {
        for b in self.pool.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn cpuid(leaf: u32, subleaf: u32) -> (u32, u32) {
    let mut eax = leaf;
    let mut ecx = subleaf;
    let ebx: u64;
    // SAFETY: CPUID with RBX preserved via scratch register; no stack/memory access.
    unsafe {
        core::arch::asm!(
            "mov {tmp:r}, rbx",
            "cpuid",
            "xchg {tmp:r}, rbx",
            tmp = out(reg) ebx,
            inout("eax") eax,
            inout("ecx") ecx,
            lateout("edx") _,
            options(nomem, nostack, preserves_flags),
        );
    }
    let _ = eax;
    (ebx as u32, ecx)
}

#[cfg(target_arch = "x86_64")]
fn hw_caps() -> (bool, bool) {
    let (_, ecx1) = cpuid(1, 0);
    let (ebx7, _) = cpuid(7, 0);
    let has_rdseed = ebx7 & (1 << 18) != 0;
    let has_rdrand = ecx1 & (1 << 30) != 0;
    (has_rdseed, has_rdrand)
}

#[cfg(not(target_arch = "x86_64"))]
fn hw_caps() -> (bool, bool) {
    (false, false)
}

#[cfg(target_arch = "x86_64")]
fn hw_word(has_rdseed: bool, has_rdrand: bool) -> Option<u64> {
    // Prefer RDSEED (up to 64 retries), then RDRAND (up to 32 retries) via inline asm!.
    if has_rdseed {
        for _ in 0..64 {
            let word: u64;
            let ok: u8;
            // SAFETY: RDSEED existence checked via CPUID leaf 7 EBX bit 18.
            unsafe {
                core::arch::asm!(
                    "rdseed {w}",
                    "setc {ok}",
                    w = out(reg) word,
                    ok = out(reg_byte) ok,
                    options(nomem, nostack),
                );
            }
            if ok != 0 {
                return Some(word);
            }
            core::hint::spin_loop();
        }
    }
    if has_rdrand {
        for _ in 0..32 {
            let word: u64;
            let ok: u8;
            // SAFETY: RDRAND existence checked via CPUID leaf 1 ECX bit 30.
            unsafe {
                core::arch::asm!(
                    "rdrand {w}",
                    "setc {ok}",
                    w = out(reg) word,
                    ok = out(reg_byte) ok,
                    options(nomem, nostack),
                );
            }
            if ok != 0 {
                return Some(word);
            }
            core::hint::spin_loop();
        }
    }
    None
}

#[cfg(not(target_arch = "x86_64"))]
fn hw_word(_has_rdseed: bool, _has_rdrand: bool) -> Option<u64> {
    None
}

fn fill_hw(out: &mut [u8], has_rdseed: bool, has_rdrand: bool) -> bool {
    for chunk in out.chunks_mut(8) {
        let Some(mut word) = hw_word(has_rdseed, has_rdrand) else {
            for b in out.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
            return false;
        };
        chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
        unsafe { core::ptr::write_volatile(&mut word, 0) };
    }
    true
}

impl RngCore for HwRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }
    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }
    fn fill_bytes(&mut self, out: &mut [u8]) {
        if self.try_fill_bytes(out).is_err() {
            panic!("Hardware RNG failed closed (RDSEED/RDRAND retry limit)");
        }
    }
    fn try_fill_bytes(&mut self, out: &mut [u8]) -> Result<(), rand_core::Error> {
        for chunk in out.chunks_mut(32) {
            let mut fresh = [0u8; 32];
            if !fill_hw(&mut fresh, self.has_rdseed, self.has_rdrand) {
                return Err(rand_core::Error::from(core::num::NonZeroU32::new(1).unwrap()));
            }
            self.n += 1;
            let block: [u8; 32] = Sha256::new()
                .chain_update(self.pool)
                .chain_update(fresh)
                .chain_update(self.n.to_le_bytes())
                .finalize()
                .into();
            for b in fresh.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
            chunk.copy_from_slice(&block[..chunk.len()]);
            self.pool = Sha256::digest(block).into();
        }
        Ok(())
    }
}

impl CryptoRng for HwRng {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fail_closed_or_distinct_blocks() {
        match HwRng::new() {
            Some(mut r) => {
                let (mut a, mut b) = ([0u8; 40], [0u8; 40]);
                r.fill_bytes(&mut a);
                r.fill_bytes(&mut b);
                assert_ne!(a, b);
                assert_ne!(a[..32], a[8..40]);
            }
            None => {
                // Non-x86_64 host or CPU without RDSEED/RDRAND must fail closed.
                assert!(hw_word(false, false).is_none());
            }
        }
    }
}
