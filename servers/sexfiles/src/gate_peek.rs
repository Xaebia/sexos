// SPDX-License-Identifier: GPL-3.0-only
//! Lock-free seqlock warm cache peek for `sexfiles::EXPORT_FILES_PEEK`.
//!
//! Strictly fail-closed: only verified public read-only paths with matching
//! seqlock even generation and valid caller region bounds return `OK`; any
//! auth ambiguity, unverified/permission-gated path, odd/changed seqlock
//! generation, or cache miss returns `E_MISS` so the caller falls back to
//! normal `sexfiles` IPC.

use core::sync::atomic::{fence, AtomicU16, AtomicU64, AtomicU8, Ordering};
use sex_pdx::fs as w;
use sex_pdx::gate::{E_INVALID, E_MISS, OK};

use crate::page_cache::{PageCache, PeekResult, BLOCK_SIZE};

pub const PEEK_MAX_BYTES: usize = BLOCK_SIZE;
pub const PEEK_PATH_MAX: usize = 96;
pub const PEEK_INDEX_SLOTS: usize = 64;

#[inline(always)]
fn cycles_now() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Strictly fail-closed public read-only path allowlist for zero-syscall peeks.
/// Never admits `/home`, `/data`, `/recordings`, `/media`, `/system/app-permissions.cfg`,
/// credential stores, relative paths, `@/` grants, `..`, `.`, `.versions`, or NULs.
pub fn is_public_peek_path(path: &[u8]) -> bool {
    if path.is_empty() || path.len() > PEEK_PATH_MAX || path[0] != b'/' {
        return false;
    }
    if path.contains(&0) {
        return false;
    }
    let mut parts = path[1..].split(|&b| b == b'/');
    let mut count = 0usize;
    for part in &mut parts {
        if part.is_empty() || part == b"." || part == b".." || part == b".versions" {
            return false;
        }
        count += 1;
    }
    if count == 0 {
        return false;
    }
    if path == w::TETHER_HOST {
        return true;
    }
    if let Some(rest) = path.strip_prefix(b"/system/fonts/") {
        return !rest.is_empty();
    }
    if let Some(rest) = path.strip_prefix(b"/bin/") {
        return !rest.is_empty();
    }
    false
}

fn path_hash(path: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in path {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h | 1
}

struct PeekSlot {
    hash: AtomicU64,
    block_idx: AtomicU64,
    disk_block: AtomicU64,
    file_size: AtomicU64,
    path_len: AtomicU16,
    public_verified: AtomicU8,
    path: [AtomicU8; PEEK_PATH_MAX],
}

impl PeekSlot {
    const fn empty() -> Self {
        Self {
            hash: AtomicU64::new(0),
            block_idx: AtomicU64::new(0),
            disk_block: AtomicU64::new(0),
            file_size: AtomicU64::new(0),
            path_len: AtomicU16::new(0),
            public_verified: AtomicU8::new(0),
            path: [const { AtomicU8::new(0) }; PEEK_PATH_MAX],
        }
    }

    fn clear(&self) {
        self.public_verified.store(0, Ordering::Relaxed);
        self.hash.store(0, Ordering::Relaxed);
        self.block_idx.store(0, Ordering::Relaxed);
        self.disk_block.store(0, Ordering::Relaxed);
        self.file_size.store(0, Ordering::Relaxed);
        self.path_len.store(0, Ordering::Relaxed);
    }

    fn matches(&self, h: u64, path: &[u8], block_idx: u64) -> bool {
        if self.public_verified.load(Ordering::Relaxed) != 1 {
            return false;
        }
        if self.hash.load(Ordering::Relaxed) != h
            || self.block_idx.load(Ordering::Relaxed) != block_idx
            || self.path_len.load(Ordering::Relaxed) as usize != path.len()
        {
            return false;
        }
        for (i, &b) in path.iter().enumerate() {
            if self.path[i].load(Ordering::Relaxed) != b {
                return false;
            }
        }
        true
    }
}

struct SeqWriteGuard<'a> {
    seq: &'a AtomicU64,
    odd: u64,
}

impl Drop for SeqWriteGuard<'_> {
    fn drop(&mut self) {
        self.seq.store(self.odd.wrapping_add(1), Ordering::Release);
    }
}

pub struct PeekIndex {
    seqlock: AtomicU64,
    slots: [PeekSlot; PEEK_INDEX_SLOTS],
}

impl PeekIndex {
    pub const fn new() -> Self {
        Self {
            seqlock: AtomicU64::new(0),
            slots: [const { PeekSlot::empty() }; PEEK_INDEX_SLOTS],
        }
    }

    fn write_begin(&self) -> SeqWriteGuard<'_> {
        let g = self.seqlock.load(Ordering::Relaxed);
        let odd = g | 1;
        self.seqlock.store(odd, Ordering::Release);
        fence(Ordering::Release);
        SeqWriteGuard {
            seq: &self.seqlock,
            odd,
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn seqlock_generation(&self) -> u64 {
        self.seqlock.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[inline]
    pub fn set_seqlock_for_test(&self, gen_val: u64) {
        self.seqlock.store(gen_val, Ordering::Release);
    }

    pub fn record(&self, path: &[u8], block_idx: u64, disk_block: u64, file_size: u64) {
        if !is_public_peek_path(path) {
            return;
        }
        let h = path_hash(path);
        let _guard = self.write_begin();
        let start = ((h ^ block_idx) as usize) % PEEK_INDEX_SLOTS;
        let mut target = start;
        for probe in 0..4 {
            let idx = (start + probe) % PEEK_INDEX_SLOTS;
            let s = &self.slots[idx];
            if s.matches(h, path, block_idx) || s.hash.load(Ordering::Relaxed) == 0 {
                target = idx;
                break;
            }
        }
        let s = &self.slots[target];
        s.public_verified.store(0, Ordering::Relaxed);
        s.hash.store(h, Ordering::Relaxed);
        s.block_idx.store(block_idx, Ordering::Relaxed);
        s.disk_block.store(disk_block, Ordering::Relaxed);
        s.file_size.store(file_size, Ordering::Relaxed);
        s.path_len.store(path.len() as u16, Ordering::Relaxed);
        for (i, &b) in path.iter().enumerate() {
            s.path[i].store(b, Ordering::Relaxed);
        }
        s.public_verified.store(1, Ordering::Relaxed);
    }

    pub fn invalidate_path(&self, path: &[u8]) {
        if path.is_empty() || path.len() > PEEK_PATH_MAX {
            return;
        }
        let h = path_hash(path);
        let _guard = self.write_begin();
        for s in &self.slots {
            if s.hash.load(Ordering::Relaxed) == h
                && s.path_len.load(Ordering::Relaxed) as usize == path.len()
            {
                let mut eq = true;
                for (i, &b) in path.iter().enumerate() {
                    if s.path[i].load(Ordering::Relaxed) != b {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    s.clear();
                }
            }
        }
    }

    pub fn invalidate_all(&self) {
        let _guard = self.write_begin();
        for s in &self.slots {
            s.clear();
        }
    }

    pub fn lookup_seqlock(&self, path: &[u8], block_idx: u64) -> Option<(u64, u64)> {
        self.lookup_seqlock_inner(path, block_idx, || {})
    }

    #[cfg(test)]
    pub fn lookup_seqlock_observed(
        &self,
        path: &[u8],
        block_idx: u64,
        mid_hook: impl FnMut(),
    ) -> Option<(u64, u64)> {
        self.lookup_seqlock_inner(path, block_idx, mid_hook)
    }

    fn lookup_seqlock_inner(
        &self,
        path: &[u8],
        block_idx: u64,
        mut mid_hook: impl FnMut(),
    ) -> Option<(u64, u64)> {
        if !is_public_peek_path(path) {
            return None;
        }
        let gen1 = self.seqlock.load(Ordering::Acquire);
        if gen1 & 1 != 0 {
            return None;
        }
        let h = path_hash(path);
        let start = ((h ^ block_idx) as usize) % PEEK_INDEX_SLOTS;
        let mut found = None;
        for probe in 0..4 {
            let s = &self.slots[(start + probe) % PEEK_INDEX_SLOTS];
            if s.matches(h, path, block_idx) {
                found = Some((
                    s.disk_block.load(Ordering::Relaxed),
                    s.file_size.load(Ordering::Relaxed),
                ));
                break;
            }
        }
        mid_hook();
        fence(Ordering::Acquire);
        let gen2 = self.seqlock.load(Ordering::Relaxed);
        if gen1 != gen2 {
            return None;
        }
        found
    }
}

pub struct PeekStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub invalid: AtomicU64,
    pub denied: AtomicU64,
    pub cycles: AtomicU64,
}

impl PeekStats {
    pub const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            invalid: AtomicU64::new(0),
            denied: AtomicU64::new(0),
            cycles: AtomicU64::new(0),
        }
    }
}

pub static PEEK_INDEX: PeekIndex = PeekIndex::new();
pub static PEEK_STATS: PeekStats = PeekStats::new();

pub fn record(path: &[u8], block_idx: u64, disk_block: u64, file_size: u64) {
    PEEK_INDEX.record(path, block_idx, disk_block, file_size);
}

pub fn invalidate_path(path: &[u8]) {
    PEEK_INDEX.invalidate_path(path);
}

pub fn invalidate_all() {
    PEEK_INDEX.invalidate_all();
}

/// Lock-free liveness bitmask of Spindle clients (`SPINDLE_TARGETS[idx]`),
/// updated ONLY from `sexfiles`'s normal ring-3 loop (default `0`, fail-closed).
/// Gate entrypoints check only this `AtomicU64` and never issue syscalls.
pub static SPINDLE_LIVE_MASK: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn set_spindle_live_mask(mask: u64) {
    SPINDLE_LIVE_MASK.store(mask, Ordering::Release);
}

#[inline]
pub fn set_spindle_live(client_idx: usize, live: bool) {
    if client_idx >= 64 {
        return;
    }
    let bit = 1u64 << client_idx;
    if live {
        SPINDLE_LIVE_MASK.fetch_or(bit, Ordering::Release);
    } else {
        SPINDLE_LIVE_MASK.fetch_and(!bit, Ordering::Release);
    }
}

#[inline]
pub fn is_spindle_live(client_idx: usize) -> bool {
    client_idx < 64 && (SPINDLE_LIVE_MASK.load(Ordering::Acquire) & (1u64 << client_idx)) != 0
}

#[cfg(target_os = "none")]
pub fn refresh_spindle_liveness() {
    let mut mask = 0u64;
    for (idx, &target_pd) in sex_pdx::app_catalog::SPINDLE_TARGETS.iter().enumerate() {
        if idx < 64 && crate::spindle_history::live(target_pd) {
            mask |= 1u64 << idx;
        }
    }
    set_spindle_live_mask(mask);
}

/// Pure seqlock peek over caller-validated region bytes using atomic loads/stores
/// (zero `&mut [u8]` reference aliasing UB against `sexfiles` IPC handlers).
/// Returns `OK` on hit, `E_MISS` on miss / odd or changed generation / auth failure,
/// `E_INVALID` on out-of-bounds buffer/length arguments.
///
/// # Safety
/// `region_base` must point to at least `region_len` readable/writable bytes.
pub unsafe fn peek_in_region_raw(
    index: &PeekIndex,
    cache: &PageCache,
    region_base: *mut u8,
    region_len: usize,
    path_len: usize,
    offset: u64,
    req_len: usize,
    a3: u64,
    caller_authorized: bool,
) -> u64 {
    let t0 = cycles_now();
    if a3 != 0
        || region_base.is_null()
        || path_len == 0
        || path_len > w::PATH_BYTES
        || req_len == 0
        || req_len > PEEK_MAX_BYTES
        || region_len < w::PATH_BYTES + req_len
    {
        PEEK_STATS.invalid.fetch_add(1, Ordering::Relaxed);
        return E_INVALID;
    }
    if !caller_authorized {
        PEEK_STATS.denied.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }
    if path_len > PEEK_PATH_MAX {
        PEEK_STATS.denied.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }
    // Snapshot path via atomic byte loads onto callee stack before validating to avoid TOCTOU
    // and avoid forming `&[u8]` / `&mut [u8]` aliases into the shared IPC region.
    let path_atoms = unsafe { core::slice::from_raw_parts(region_base as *const AtomicU8, path_len) };
    let mut path_buf = [0u8; PEEK_PATH_MAX];
    for (dst, src) in path_buf[..path_len].iter_mut().zip(path_atoms.iter()) {
        *dst = src.load(Ordering::Relaxed);
    }
    let path = &path_buf[..path_len];
    if !is_public_peek_path(path) {
        PEEK_STATS.denied.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }

    let in_block = (offset % BLOCK_SIZE as u64) as usize;
    if in_block + req_len > BLOCK_SIZE {
        PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }
    let block_idx = offset / BLOCK_SIZE as u64;
    let Some((disk_block, file_size)) = index.lookup_seqlock(path, block_idx) else {
        PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    };
    if offset
        .checked_add(req_len as u64)
        .is_none_or(|end| end > file_size)
    {
        PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }

    let out_atoms = unsafe {
        core::slice::from_raw_parts(region_base.add(w::PATH_BYTES) as *const AtomicU8, req_len)
    };
    let res = match cache.peek_seqlock_atomic(disk_block, in_block, out_atoms) {
        PeekResult::Hit => {
            PEEK_STATS.hits.fetch_add(1, Ordering::Relaxed);
            OK
        }
        PeekResult::Miss => {
            PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
            E_MISS
        }
        PeekResult::Invalid => {
            PEEK_STATS.invalid.fetch_add(1, Ordering::Relaxed);
            E_INVALID
        }
    };
    PEEK_STATS
        .cycles
        .fetch_add(cycles_now().wrapping_sub(t0), Ordering::Relaxed);
    res
}

/// Pure seqlock peek over caller-validated region bytes.
pub fn peek_in_region(
    index: &PeekIndex,
    cache: &PageCache,
    region: &mut [u8],
    path_len: usize,
    offset: u64,
    req_len: usize,
    a3: u64,
    caller_authorized: bool,
) -> u64 {
    unsafe {
        peek_in_region_raw(
            index,
            cache,
            region.as_mut_ptr(),
            region.len(),
            path_len,
            offset,
            req_len,
            a3,
            caller_authorized,
        )
    }
}

/// Per-client non-exported gate entrypoint for Spindle target `IDX`.
/// `IDX` is monomorphized into the function pointer and granted exclusively to
/// `SPINDLE_TARGETS[IDX]` via `OP_GRANT` — never read from caller registers!
/// `a0 = path_len`, `a1 = offset`, `a2 = req_len`, `a3 = 0`.
pub extern "C" fn entry_for_spindle<const IDX: usize>(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    if a0 > w::PATH_BYTES as u64 || a3 != 0 {
        PEEK_STATS.invalid.fetch_add(1, Ordering::Relaxed);
        return E_INVALID;
    }
    let path_len = a0 as usize;
    let Ok(req_len) = usize::try_from(a2) else {
        PEEK_STATS.invalid.fetch_add(1, Ordering::Relaxed);
        return E_INVALID;
    };
    if IDX >= sex_pdx::app_catalog::SPINDLE_TARGETS.len() || !is_spindle_live(IDX) {
        PEEK_STATS.denied.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    }
    let Some((region_base, region_len)) = crate::fs_service::peek_region_raw(IDX) else {
        PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    };
    let Some(cache) = crate::fs_service::ahead::peek_cache_ref() else {
        PEEK_STATS.misses.fetch_add(1, Ordering::Relaxed);
        return E_MISS;
    };
    unsafe { peek_in_region_raw(&PEEK_INDEX, cache, region_base, region_len, path_len, a1, req_len, a3, true) }
}

const _: () = assert!(sex_pdx::app_catalog::SPINDLE_TARGETS.len() == 9);
pub const ENTRY_TABLE: [sex_pdx::gate::GateFn; sex_pdx::app_catalog::SPINDLE_TARGETS.len()] = [
    entry_for_spindle::<0>,
    entry_for_spindle::<1>,
    entry_for_spindle::<2>,
    entry_for_spindle::<3>,
    entry_for_spindle::<4>,
    entry_for_spindle::<5>,
    entry_for_spindle::<6>,
    entry_for_spindle::<7>,
    entry_for_spindle::<8>,
];
