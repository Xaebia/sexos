// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Code a program writes for itself: the base a JIT engine needs. A run turns pages of
//! its own heap into code and back, and a page is never writable and executable at once.
//!
//! The call is self-only, like `program_memory`. Only heap pages the current run was
//! given can change; the program's file image and its stack never do.
//!
//! Sealing checks every byte first. Code may not hold the instructions that rewrite the
//! protection-key register (WRPKRU, XRSTOR, XRSTORS), at any offset, because a jump into
//! the middle of another instruction would run them. That keeps a program's own code
//! inside the key the kernel gave it, which is something Linux does not promise: there
//! any code can change its keys. A JIT that meets a refusal re-encodes the constant.
//!
//! rdi = op, rsi = first page's address, rdx = pages
//! → rax = status, rsi = byte offset of a refused instruction (BLOCKED), rdx = pages changed.
pub const SYS_PROGRAM_CODE: u64 = 82;

/// Pages become code: executable, no longer writable.
pub const SEAL: u64 = 1;
/// Pages become data again: writable, not executable. For patching or reuse.
pub const OPEN: u64 = 2;

pub const OK: u64 = 0;
/// Bad op, address not page-aligned, zero pages, or more than one call changes.
pub const INVALID: u64 = 1;
/// Try again: another core holds the program table.
pub const RETRY: u64 = 2;
/// Not this row's current run, or a page that is not the run's heap.
pub const DENIED: u64 = 3;
/// The bytes hold an instruction code may not contain; rsi gives its offset.
pub const BLOCKED: u64 = 7;

/// Most pages one call changes, so the kernel's interrupts-off time stays short.
pub const MAX_PAGES_PER_CALL: u64 = 256;

/// Whether the three bytes starting with 0x0F form a refused instruction:
/// WRPKRU (0F 01 EF), XRSTOR (0F AE /5, memory form) or XRSTORS (0F C7 /3, memory form).
/// The register forms of 0F AE /5 are LFENCE and harmless.
pub const fn refused(b1: u8, b2: u8) -> bool {
    let (reg, memory) = ((b2 >> 3) & 7, b2 >> 6 != 3);
    (b1 == 0x01 && b2 == 0xEF) || (b1 == 0xAE && reg == 5 && memory) || (b1 == 0xC7 && reg == 3 && memory)
}

/// Checks code a piece at a time, so pages need not be contiguous in memory.
/// Every refused instruction is three bytes, so two bytes of history are enough.
#[derive(Clone, Copy, Debug)]
pub struct Scan { history: [u8; 2], seen: u64 }
impl Scan {
    pub const fn new() -> Self { Self { history: [0; 2], seen: 0 } }
    /// Starts with bytes that come before the checked range (an executable neighbour),
    /// so an instruction across the boundary is still found. They count as offset < 0.
    pub fn primed(before: [u8; 2]) -> Self { Self { history: before, seen: 2 } }
    /// Feeds the next bytes. Returns the offset, from the first byte fed after priming,
    /// of the first refused instruction's 0x0F; it may be negative when it starts in
    /// the priming bytes.
    pub fn feed(&mut self, bytes: &[u8], primed: bool) -> Option<i64> {
        const S7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        const HI: u64 = 0x8080_8080_8080_8080;
        const M0F: u64 = 0x0F0F_0F0F_0F0F_0F0F;
        const M01: u64 = 0x0101_0101_0101_0101;
        const M2E: u64 = 0x2E2E_2E2E_2E2E_2E2E; // 0xAE & 0x7F
        const M47: u64 = 0x4747_4747_4747_4747; // 0xC7 & 0x7F

        #[inline(always)]
        fn load_u64(b: &[u8]) -> u64 {
            u64::from_le_bytes(b[..8].try_into().unwrap())
        }
        /// Borrowless 2-byte SWAR miss mask for `(0x0F, 0x01 | 0xAE | 0xC7)`.
        /// For every byte `d in 0..=0x7F`, `d + 0x7F <= 0xFE`, so lanes never carry or
        /// borrow into neighbours. Bit 7 of lane `k` is `0` iff `w0[k] == 0x0F` and
        /// `w1[k] in {0x01, 0xAE, 0xC7}`, and `1` otherwise.
        #[inline(always)]
        const fn pair_miss(w0: u64, w1: u64) -> u64 {
            let a = ((w0 & S7) ^ M0F).wrapping_add(S7) | w0;
            let lo = w1 & S7;
            let t1 = (lo ^ M01).wrapping_add(S7);
            let t2 = (lo ^ M2E).wrapping_add(S7);
            let t3 = (lo ^ M47).wrapping_add(S7);
            // Select `{0xAE, 0xC7}` when bit 7 of `w1` is 1, or `{0x01}` when bit 7 is 0.
            let b = (w1 & (t2 & t3)) | (!w1 & t1);
            a | b
        }
        #[inline(always)]
        fn check_mask(win: &[u8], mut mask: u64) -> Option<usize> {
            while mask != 0 {
                // Exact borrowless 2-byte hit: `win[k] == 0x0F` and `win[k + 1] in {0x01, 0xAE, 0xC7}`.
                let k = (mask.trailing_zeros() >> 3) as usize;
                if refused(win[k + 1], win[k + 2]) {
                    return Some(k);
                }
                mask &= mask - 1;
            }
            None
        }

        let prime_bias = if primed { 2i64 } else { 0i64 };
        let len = bytes.len();

        // Pure-integer 2-byte borrowless SWAR fast-path (zero FPU/SSE/AVX; safe in Ring 0).
        // Filtering on the 2-byte prefix `(0x0F, 0x01 | 0xAE | 0xC7)` skips >99.9% of 32-byte
        // chunks on real x86-64 `.text`, avoiding branch mispredictions on ordinary `0x0F` escapes.
        if len >= 10 {
            let base_seen = self.seen as i64 - prime_bias;
            if self.seen >= 2 && self.history[0] == 0x0F && refused(self.history[1], bytes[0]) {
                return Some(base_seen - 2);
            }
            if self.seen >= 1 && self.history[1] == 0x0F && refused(bytes[0], bytes[1]) {
                return Some(base_seen - 1);
            }

            let mut i = 0usize;
            while i + 34 <= len {
                let c = &bytes[i..i + 34];
                let a0 = pair_miss(load_u64(&c[0..8]), load_u64(&c[1..9]));
                let a1 = pair_miss(load_u64(&c[8..16]), load_u64(&c[9..17]));
                let a2 = pair_miss(load_u64(&c[16..24]), load_u64(&c[17..25]));
                let a3 = pair_miss(load_u64(&c[24..32]), load_u64(&c[25..33]));
                if ((a0 & a1 & a2 & a3) & HI) != HI {
                    if let Some(k) = check_mask(&c[0..10], !a0 & HI) {
                        return Some(base_seen + (i + k) as i64);
                    }
                    if let Some(k) = check_mask(&c[8..18], !a1 & HI) {
                        return Some(base_seen + (i + 8 + k) as i64);
                    }
                    if let Some(k) = check_mask(&c[16..26], !a2 & HI) {
                        return Some(base_seen + (i + 16 + k) as i64);
                    }
                    if let Some(k) = check_mask(&c[24..34], !a3 & HI) {
                        return Some(base_seen + (i + 24 + k) as i64);
                    }
                }
                i += 32;
            }
            while i + 10 <= len {
                let c = &bytes[i..i + 10];
                let m = !pair_miss(load_u64(&c[0..8]), load_u64(&c[1..9])) & HI;
                if m != 0 {
                    if let Some(k) = check_mask(c, m) {
                        return Some(base_seen + (i + k) as i64);
                    }
                }
                i += 8;
            }
            while i + 2 < len {
                if bytes[i] == 0x0F && refused(bytes[i + 1], bytes[i + 2]) {
                    return Some(base_seen + i as i64);
                }
                i += 1;
            }
            self.history = [bytes[len - 2], bytes[len - 1]];
            self.seen += len as u64;
            return None;
        }

        // Scalar tail for short slices (< 10 bytes).
        for &b in bytes {
            let [h0, h1] = self.history;
            if self.seen >= 2 && h0 == 0x0F && refused(h1, b) {
                let start = self.seen as i64 - 2;
                return Some(start - prime_bias);
            }
            self.history = [h1, b];
            self.seen += 1;
        }
        None
    }
}

/// Checks `pages` pages in address order. `page` gives a code page's final bytes, or None
/// for a page that holds no code, which ends the run of adjacent code. Returns the page
/// and offset of the first refused instruction.
pub fn scan_pages<'a>(pages: u64, mut page: impl FnMut(u64) -> Option<&'a [u8]>) -> Option<(u64, i64)> {
    let mut scan = Scan::new();
    for index in 0..pages {
        match page(index) {
            Some(bytes) => if let Some(at) = scan.feed(bytes, false) { return Some((index, at)) },
            None => scan = Scan::new(),
        }
    }
    None
}

/// Whole-slice check, for hosts and tests.
pub fn check(code: &[u8]) -> Result<(), usize> {
    match Scan::new().feed(code, false) { Some(at) => Err(at as usize), None => Ok(()) }
}

/// Seals or opens `pages` pages from `va`. Retries while another core holds the table.
/// Returns pages changed, or (status, offset) where offset is set for BLOCKED.
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
pub fn call(op: u64, va: u64, pages: u64) -> Result<u64, (u64, u64)> {
    loop {
        let (status, offset, changed): (u64, u64, u64);
        unsafe {
            core::arch::asm!("syscall",
                inlateout("rax") SYS_PROGRAM_CODE => status,
                inlateout("rdi") op => _,
                inlateout("rsi") va => offset, inlateout("rdx") pages => changed,
                lateout("r10") _, lateout("r8") _,
                out("rcx") _, out("r11") _, options(nostack));
        }
        match status {
            OK => return Ok(changed),
            RETRY => crate::sys_yield(),
            e => return Err((e, offset)),
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
pub fn call(_op: u64, _va: u64, _pages: u64) -> Result<u64, (u64, u64)> { Err((u64::MAX, 0)) }

/// Makes the pages code.
pub fn seal(va: u64, pages: u64) -> Result<u64, (u64, u64)> { call(SEAL, va, pages) }
/// Makes the pages writable data again.
pub fn open(va: u64, pages: u64) -> Result<u64, (u64, u64)> { call(OPEN, va, pages) }
