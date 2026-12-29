// SPDX-License-Identifier: GPL-3.0-only
//! Sequential read-ahead window accounting over `SLOT_BLOCK_BUFFER`.
//!
//! A long sequential file read fills `SLOT_BLOCK_BUFFER` (up to 4 MiB,
//! `sex_pdx::BLOCK_MAX_RUN`) in one DMA batch and serves subsequent sequential
//! chunks straight from the shared region without extra device calls. Because
//! `SexDrive` always transfers into `[0..bytes)` of `SLOT_BLOCK_BUFFER`, small
//! interleaved reads/writes and metadata bridge ops only touch the leading
//! prefix (`[0..scratch_bytes)`), which a sequential reader has already moved
//! past (`used >= BLOCK_BYTES` on the first read).
//!
//! This module tracks the exact still-valid tail `[good..len)` and provides:
//! - `reserve_scratch(buf_len, scratch_bytes)`: reserves only the leading
//!   scratch prefix when `buf_len >= 2 * BLOCK_BYTES`, falling back cleanly
//!   to `drop_all()` on tiny buffers (`< 8 KiB`) without OOB.
//! - `clobbered(bytes)` / `written(offset, bytes)`: overflow-safe prefix
//!   clobbering and disk-range invalidation so writes overlapping cached
//!   sectors never serve stale bytes.
//! - `classify_block_op(opcode, arg0, arg1)`: exact per-opcode cache effect
//!   for `DiskFs::diskfs_block_call`, so read-only device queries (`CAPACITY`,
//!   `LAYOUT`, `SD_STATUS`, `SD_SYNC`, `SD_EJECT`) leave held read-ahead
//!   untouched and bounded transfers only clobber their prefix.

/// Filesystem block size (4 KiB), matching `sexfs::BLOCK` and `BLOCK_MAX_XFER`.
pub const BLOCK_BYTES: u64 = 4096;

// Crate builds share `crate::soma_prefetch_hook::PREFETCH_SWITCH`.
// Standalone `rustc --test held_window.rs` compiles this file as a crate root,
// so `#[cfg(test)]` pulls in `soma_prefetch_hook.rs` via `#[path]` — which
// isolates a test-local `PREFETCH_SWITCH` static (all tests pass local switches).
#[cfg(not(test))]
use crate::soma_prefetch_hook as prefetch;
#[cfg(test)]
#[path = "soma_prefetch_hook.rs"]
mod prefetch;

/// Minimum shared block buffer length (`2 * BLOCK_BYTES = 8 KiB`) required to
/// retain trailing read-ahead past a single-block prefix scratch window.
pub const MIN_PARTITIONED_BUF_BYTES: u64 = 2 * BLOCK_BYTES;

/// Frozen `sex_pdx` block-device IPC opcodes used by `classify_block_op`.
/// Verified against `sex_pdx::BLOCK_*` with compile-time assertions in
/// `backends/diskfs.rs`.
pub const OP_READ: u64 = 1;
pub const OP_WRITE: u64 = 2;
pub const OP_SYNC: u64 = 3;
pub const OP_CAPACITY: u64 = 4;
pub const OP_RAW_READ: u64 = 5;
pub const OP_RAW_WRITE: u64 = 6;
pub const OP_LAYOUT: u64 = 7;
pub const OP_SHUTDOWN: u64 = 8;
pub const OP_READ_DEVICE: u64 = 9;
pub const OP_READ_DEVICE_RUNS: u64 = 10;
pub const OP_SD_STATUS: u64 = 11;
pub const OP_SD_READ: u64 = 12;
pub const OP_SD_WRITE: u64 = 13;
pub const OP_SD_SYNC: u64 = 14;
pub const OP_SD_EJECT: u64 = 15;
pub const OP_SECOND: u64 = 16;
pub const OP_SECOND_READ: u64 = 17;
pub const OP_SECOND_READ_RUNS: u64 = 18;

/// Effect of a `DiskFs::diskfs_block_call` command on the held read-ahead window.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOpEffect {
    /// Command neither touches `SLOT_BLOCK_BUFFER` nor mutates primary disk sectors.
    None,
    /// Command touches `SLOT_BLOCK_BUFFER[0..bytes)` only (no primary-disk mutation).
    Clobber(u64),
    /// Command uses `SLOT_BLOCK_BUFFER[0..bytes)` and mutates primary disk `[offset..offset+bytes)`.
    Write { offset: u64, bytes: u64 },
    /// Command may mutate arbitrary disk state or power down the device: drop all held data.
    DropAll,
}

/// Classifies how a block IPC command affects `HeldWindow`.
#[allow(dead_code)]
pub const fn classify_block_op(opcode: u64, arg0: u64, arg1: u64) -> BlockOpEffect {
    match opcode {
        OP_READ | OP_RAW_READ | OP_SD_READ | OP_SD_WRITE | OP_SECOND_READ => {
            BlockOpEffect::Clobber(arg1)
        }
        OP_WRITE => BlockOpEffect::Write {
            offset: arg0,
            bytes: arg1,
        },
        OP_SYNC
        | OP_CAPACITY
        | OP_LAYOUT
        | OP_READ_DEVICE
        | OP_SD_STATUS
        | OP_SD_SYNC
        | OP_SD_EJECT
        | OP_SECOND => BlockOpEffect::None,
        OP_READ_DEVICE_RUNS | OP_SECOND_READ_RUNS => {
            BlockOpEffect::Clobber(arg0.saturating_mul(16))
        }
        OP_RAW_WRITE | OP_SHUTDOWN | _ => BlockOpEffect::DropAll,
    }
}

/// Pure state machine for the sequential read-ahead bytes kept in `SLOT_BLOCK_BUFFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldWindow {
    /// Device byte offset corresponding to buffer byte 0.
    at: u64,
    /// Total bytes kept starting at buffer byte 0 (0 means empty).
    len: u64,
    /// First buffer byte offset still valid (`[0..good)` was clobbered).
    good: u64,
    /// High-water mark of buffer bytes consumed by readers.
    used: u64,
    /// Long reads still refused after one would have evicted under-used data.
    contended: u32,
}

impl HeldWindow {
    pub const fn new() -> Self {
        Self {
            at: 0,
            len: 0,
            good: 0,
            used: 0,
            contended: 0,
        }
    }

    /// Records `bytes` starting at device byte `offset` held at buffer offset 0.
    pub fn keep(&mut self, offset: u64, bytes: u64) {
        if bytes == 0 {
            self.drop_all();
        } else {
            self.at = offset;
            self.len = bytes;
            self.good = 0;
            self.used = 0;
        }
    }

    /// Whether a new long sequential read may occupy the shared buffer.
    /// Two sequential readers taking turns would otherwise thrash each other's
    /// 4 MiB batch after a single request; if existing kept data is less than
    /// half consumed, refuse the next 64 long keeps so both streams use the
    /// page cache instead.
    pub fn may_keep(&mut self) -> bool {
        if self.contended > 0 {
            self.contended -= 1;
            return false;
        }
        if self.len != 0 && self.used.max(self.good) < self.len / 2 {
            self.contended = 64;
            return false;
        }
        true
    }

    /// Drops all held read-ahead state.
    pub fn drop_all(&mut self) {
        self.at = 0;
        self.len = 0;
        self.good = 0;
        self.used = 0;
    }

    /// Marks buffer prefix `[0..bytes)` (rounded up to `BLOCK_BYTES`) as
    /// overwritten, keeping `[good..len)` available for sequential readers.
    pub fn clobbered(&mut self, bytes: u64) {
        if self.len == 0 || bytes == 0 {
            return;
        }
        let aligned = bytes.checked_next_multiple_of(BLOCK_BYTES).unwrap_or(u64::MAX);
        self.good = self.good.max(aligned);
        if self.good >= self.len {
            self.drop_all();
        }
    }

    /// Reserves a leading scratch prefix of `scratch_bytes` in a shared buffer
    /// of total length `buf_len`.
    ///
    /// When `buf_len < 2 * BLOCK_BYTES` (tiny buffer with no room to retain
    /// read-ahead past a 4 KiB scratch page) or `scratch_bytes` consumes the
    /// buffer, falls back cleanly to `drop_all()` without OOB.
    pub fn reserve_scratch(&mut self, buf_len: u64, scratch_bytes: u64) {
        if self.len == 0 {
            return;
        }
        if buf_len < MIN_PARTITIONED_BUF_BYTES {
            self.drop_all();
            return;
        }
        if scratch_bytes == 0 {
            return;
        }
        let aligned = scratch_bytes
            .checked_next_multiple_of(BLOCK_BYTES)
            .unwrap_or(u64::MAX);
        if aligned >= buf_len || aligned >= self.len {
            self.drop_all();
            return;
        }
        self.clobbered(aligned);
    }

    /// Invalidates held data if a primary-disk write to `[offset..offset+bytes)`
    /// overlaps the held disk byte range `[at..at+len)`.
    /// Uses inclusive last-byte overlap to stay exact up to `u64::MAX`.
    pub fn written(&mut self, offset: u64, bytes: u64) {
        if self.len == 0 || bytes == 0 {
            return;
        }
        let held_last = self.at.saturating_add(self.len - 1);
        let write_last = offset.saturating_add(bytes - 1);
        if offset <= held_last && self.at <= write_last {
            self.drop_all();
        }
    }

    /// Applies the cache effect of a `DiskFs::diskfs_block_call` opcode.
    #[allow(dead_code)]
    pub fn apply_block_op(&mut self, opcode: u64, arg0: u64, arg1: u64) {
        match classify_block_op(opcode, arg0, arg1) {
            BlockOpEffect::None => {}
            BlockOpEffect::Clobber(bytes) => self.clobbered(bytes),
            BlockOpEffect::Write { offset, bytes } => {
                self.clobbered(bytes);
                self.written(offset, bytes);
            }
            BlockOpEffect::DropAll => self.drop_all(),
        }
    }

    /// Returns the buffer offset of `[offset..offset+bytes)` if every byte is
    /// still valid inside `[at+good..at+len)`.
    pub fn find(&self, offset: u64, bytes: u64) -> Option<usize> {
        if self.len == 0 || bytes == 0 {
            return None;
        }
        let valid_start = self.at.checked_add(self.good)?;
        let held_end = self.at.checked_add(self.len)?;
        let req_end = offset.checked_add(bytes)?;
        if offset < valid_start || req_end > held_end {
            return None;
        }
        usize::try_from(offset - self.at).ok()
    }

    /// Records that a reader consumed `[at..at+bytes)` from the buffer.
    pub fn taken(&mut self, at: usize, bytes: usize) {
        if self.len == 0 {
            return;
        }
        let end = (at as u64).saturating_add(bytes as u64).min(self.len);
        self.used = self.used.max(end);
    }

    /// Default-`Off` advisory read-ahead lookup over `HeldWindow`.
    ///
    /// Staged for the `x17` `sexfiles` integration PR (`fs_service.rs` remains
    /// untouched here): wire `Disk::from_held` (not `Disk::holds`, which is a
    /// read-only probe) together with `drop_all_advised` / `written_advised` once
    /// the `x17` DMA hint consumer and `soma_ab.py` telemetry reader land.
    ///
    /// - `Off` (default): single `Acquire` atomic load fast path, bit-for-bit
    ///   identical to [`Self::find`], returning `(hit, None)`. Resets `hook`
    ///   exactly once when transitioning into `Off` (including across unobserved
    ///   `On -> Off -> On` pulses via `off_gen`).
    /// - `Shadow`: records counterfactual `(last_offset, offset)` predictions and
    ///   exact `[soma.prefetch]` telemetry without returning an active hint.
    /// - `On`: returns a bounded [`prefetch::PrefetchHint`] only when the
    ///   adaptive waste throttle allows; never mutates or corrupts held data.
    #[allow(dead_code)]
    pub fn find_advised(
        &self,
        offset: u64,
        bytes: u64,
        switch: &prefetch::AdvisorySwitch,
        hook: &mut prefetch::PrefetchHook,
    ) -> (Option<usize>, Option<prefetch::PrefetchHint>) {
        let (mode, off_gen) = switch.snapshot();
        hook.sync_off_gen(off_gen);
        if mode == prefetch::AdvisoryMode::Off {
            if hook.needs_off_reset() {
                hook.reset();
            }
            return (self.find(offset, bytes), None);
        }
        let hit = self.find(offset, bytes);
        let hint = hook.on_read(mode, offset, bytes);
        (hit, hint)
    }

    /// Drops all held data and invalidates pending prefetch hints when enabled.
    /// Staged for the `x17` `sexfiles` integration PR.
    #[allow(dead_code)]
    pub fn drop_all_advised(
        &mut self,
        switch: &prefetch::AdvisorySwitch,
        hook: &mut prefetch::PrefetchHook,
    ) {
        self.drop_all();
        let (mode, off_gen) = switch.snapshot();
        hook.sync_off_gen(off_gen);
        if mode == prefetch::AdvisoryMode::Off {
            if hook.needs_off_reset() {
                hook.reset();
            }
            return;
        }
        hook.on_drop_all();
    }

    /// Invalidates overlapping held data and any overlapping pending prefetch
    /// hints without ever bypassing write invalidation.
    /// Staged for the `x17` `sexfiles` integration PR.
    #[allow(dead_code)]
    pub fn written_advised(
        &mut self,
        offset: u64,
        bytes: u64,
        switch: &prefetch::AdvisorySwitch,
        hook: &mut prefetch::PrefetchHook,
    ) {
        let was_empty = self.len == 0;
        self.written(offset, bytes);
        let (mode, off_gen) = switch.snapshot();
        hook.sync_off_gen(off_gen);
        if mode == prefetch::AdvisoryMode::Off {
            if hook.needs_off_reset() {
                hook.reset();
            }
            return;
        }
        let dropped_held = !was_empty && self.len == 0;
        hook.on_write_invalidate(offset, bytes, dropped_held);
    }

    /// Applies `classify_block_op` to both `HeldWindow` and the advisory hook.
    #[allow(dead_code)]
    pub fn apply_block_op_advised(
        &mut self,
        opcode: u64,
        arg0: u64,
        arg1: u64,
        switch: &prefetch::AdvisorySwitch,
        hook: &mut prefetch::PrefetchHook,
    ) {
        match classify_block_op(opcode, arg0, arg1) {
            BlockOpEffect::None => {}
            BlockOpEffect::Clobber(bytes) => self.clobbered(bytes),
            BlockOpEffect::Write { offset, bytes } => {
                self.clobbered(bytes);
                self.written_advised(offset, bytes, switch, hook);
            }
            BlockOpEffect::DropAll => self.drop_all_advised(switch, hook),
        }
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    pub fn valid_range(&self) -> Option<(u64, u64)> {
        if self.len == 0 || self.good >= self.len {
            None
        } else {
            Some((self.at.saturating_add(self.good), self.at.saturating_add(self.len)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUF_4M: u64 = 4 * 1024 * 1024;
    const FS_BASE: u64 = 131_072 * 512; // 64 MiB (SexFS partition start)
    const V4_LBA_OFF: u64 = 200 * 512; // V4 pool LBA well below SexFS

    #[test]
    fn sequential_readahead_survives_interleaved_metadata_and_scratch_calls() {
        let mut h = HeldWindow::new();
        let chunk = 64 * 1024u64;
        // Initial 4 MiB sequential read-ahead; first 64 KiB served immediately.
        h.keep(FS_BASE, BUF_4M);
        assert_eq!(h.find(FS_BASE, chunk), Some(0));
        h.taken(0, chunk as usize);

        let mut hits = 0usize;
        let mut off = FS_BASE + chunk;
        while off < FS_BASE + BUF_4M {
            // Interleave every kind of non-overlapping metadata / stat / query / scratch call:
            h.apply_block_op(OP_CAPACITY, 0, 0);
            h.apply_block_op(OP_LAYOUT, 0, 0);
            h.apply_block_op(OP_SD_STATUS, 0, 0);
            h.apply_block_op(OP_SD_SYNC, 0, 0);
            h.apply_block_op(OP_SD_EJECT, 0, 0);
            h.apply_block_op(OP_SYNC, 0, 0);
            h.apply_block_op(OP_SECOND, 0, 0);
            // Bridge single-page metadata/stat/document/history scratch + non-overlapping disk op:
            h.reserve_scratch(BUF_4M, BLOCK_BYTES);
            h.apply_block_op(OP_READ, V4_LBA_OFF, 512);
            h.apply_block_op(OP_WRITE, V4_LBA_OFF, 4096);
            h.apply_block_op(OP_SD_READ, 0, 4096);
            h.apply_block_op(OP_SD_WRITE, 0, 4096);
            h.apply_block_op(OP_RAW_READ, 0, 4096);

            let at = h.find(off, chunk).expect("sequential chunk must remain a cache hit");
            assert_eq!(at as u64, off - FS_BASE);
            h.taken(at, chunk as usize);
            hits += 1;
            off += chunk;
        }
        // Every single remaining 64 KiB chunk (63 of 63) hits without a device re-read!
        assert_eq!(hits, 63);
        // After full consumption, the next 4 MiB batch is immediately eligible to be kept.
        assert!(h.may_keep());
    }

    #[test]
    fn end_to_end_buffer_bytes_match_after_interleaved_prefix_scratch_writes() {
        const BUF_LEN: usize = 64 * 1024; // 64 KiB shared buffer (16 blocks)
        const DISK_LEN: usize = 128 * 1024;
        let mut shared = [0u8; BUF_LEN];
        let mut disk = [0u8; DISK_LEN];
        for (i, b) in disk.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 8)) & 0xFF) as u8;
        }

        let file_base = 32 * 1024u64;
        let mut h = HeldWindow::new();
        // Fill 64 KiB read-ahead for file starting at `file_base`.
        shared.copy_from_slice(&disk[file_base as usize..file_base as usize + BUF_LEN]);
        h.keep(file_base, BUF_LEN as u64);

        // Reader takes first 4 KiB block.
        let mut out = [0u8; 4096];
        let at0 = h.find(file_base, 4096).unwrap();
        out.copy_from_slice(&shared[at0..at0 + 4096]);
        h.taken(at0, 4096);
        assert_eq!(&out[..], &disk[file_base as usize..file_base as usize + 4096]);

        // Interleaved metadata op uses leading 4 KiB scratch window in `shared[0..4096]`.
        h.reserve_scratch(BUF_LEN as u64, BLOCK_BYTES);
        shared[..4096].fill(0xEE); // simulates unrelated sector read/write at offset 0
        h.apply_block_op(OP_WRITE, 0, 512); // non-overlapping disk offset 0 < file_base

        // Offset 0 of held window was clobbered and must NOT be served from `shared[0..4096]`.
        assert_eq!(h.find(file_base, 4096), None);

        // Every remaining 4 KiB block [1..16) MUST hit and return exact original bytes!
        for blk in 1..16u64 {
            let dev_off = file_base + blk * 4096;
            let at = h.find(dev_off, 4096).expect("trailing sequential block must hit");
            out.copy_from_slice(&shared[at..at + 4096]);
            h.taken(at, 4096);
            assert_eq!(&out[..], &disk[dev_off as usize..dev_off as usize + 4096]);
        }
    }

    #[test]
    fn mutating_writes_and_destructive_ops_invalidate_held_cleanly() {
        let len = 256 * 1024u64;
        let cases: &[(u64, u64)] = &[
            (FS_BASE, 512),                       // start byte overlap
            (FS_BASE + 128 * 1024, 4096),         // middle overwrite
            (FS_BASE + len - 512, 512),           // last sector overlap
            (FS_BASE - 512, 1024),                // straddles start boundary
            (FS_BASE + len - 512, 4096),          // straddles end boundary
            (FS_BASE - 4096, len + 8192),         // completely covers held window
            (FS_BASE + 4096, 1),                  // 1-byte interior mutation
        ];
        for &(w_off, w_len) in cases {
            let mut h = HeldWindow::new();
            h.keep(FS_BASE, len);
            h.taken(0, 4096);
            h.apply_block_op(OP_WRITE, w_off, w_len);
            assert!(
                h.is_empty(),
                "overlapping write ({w_off:#x}, {w_len}) must drop held"
            );
            assert_eq!(h.find(FS_BASE + 64 * 1024, 4096), None);
        }

        // Raw writes, shutdown, and unknown opcodes must always drop all held data.
        for op in [OP_RAW_WRITE, OP_SHUTDOWN, 0xFF] {
            let mut h = HeldWindow::new();
            h.keep(FS_BASE, len);
            h.taken(0, 4096);
            h.apply_block_op(op, 0, 512);
            assert!(h.is_empty(), "op {op} must drop held");
        }
    }

    #[test]
    fn adjacent_non_overlapping_writes_preserve_trailing_held_window() {
        let len = 256 * 1024u64;
        let mut h = HeldWindow::new();
        h.keep(FS_BASE, len);
        h.taken(0, 4096);

        // Immediately before `FS_BASE` and immediately after `FS_BASE + len`.
        h.apply_block_op(OP_WRITE, FS_BASE - 4096, 4096);
        h.apply_block_op(OP_WRITE, FS_BASE + len, 4096);
        assert_eq!(h.valid_range(), Some((FS_BASE + 4096, FS_BASE + len)));
        assert_eq!(h.find(FS_BASE, 4096), None);
        assert_eq!(h.find(FS_BASE + 4096, 4096), Some(4096));
    }

    #[test]
    fn small_buffers_fall_back_cleanly_to_drop_all_without_oob() {
        for small_buf in [0u64, 512, 4095, 4096, 4097, 8191] {
            let mut h = HeldWindow::new();
            h.keep(FS_BASE, small_buf.max(4096));
            h.reserve_scratch(small_buf, BLOCK_BYTES);
            assert!(
                h.is_empty(),
                "buffer len {small_buf} < 2*4096 must fall back to drop_all"
            );
        }

        // Exact minimum partitioned buffer (2 * 4096 = 8192): preserves second 4 KiB page.
        let mut h = HeldWindow::new();
        h.keep(FS_BASE, 8192);
        h.reserve_scratch(8192, 512);
        assert_eq!(h.valid_range(), Some((FS_BASE + 4096, FS_BASE + 8192)));
        assert_eq!(h.find(FS_BASE, 4096), None);
        assert_eq!(h.find(FS_BASE + 4096, 4096), Some(4096));

        // Scratch larger than one page in an 8 KiB buffer consumes the whole buffer -> drop_all.
        h.reserve_scratch(8192, 4097);
        assert!(h.is_empty());
    }

    #[test]
    fn arithmetic_overflow_bounds_never_panic_or_expose_stale_data() {
        let mut h = HeldWindow::new();
        h.keep(FS_BASE, BUF_4M);
        h.clobbered(u64::MAX);
        assert!(h.is_empty());

        h.keep(FS_BASE, BUF_4M);
        h.reserve_scratch(BUF_4M, u64::MAX);
        assert!(h.is_empty());

        h.keep(FS_BASE, BUF_4M);
        h.apply_block_op(OP_READ_DEVICE_RUNS, u64::MAX, 4096);
        assert!(h.is_empty());

        h.keep(FS_BASE, BUF_4M);
        assert_eq!(h.find(u64::MAX, 4096), None);
        assert_eq!(h.find(FS_BASE + 4096, 0), None);
        h.written(u64::MAX - 10, 100);
        assert!(!h.is_empty());
        // Write wrapping from below FS_BASE via saturation must still invalidate if overlapping.
        h.written(FS_BASE - 10, u64::MAX);
        assert!(h.is_empty());

        // G3: Inclusive last-byte overlap catches 1-byte write at u64::MAX against last block.
        h.keep(0xFFFF_FFFF_FFFF_F000, BLOCK_BYTES);
        h.written(u64::MAX, 0);
        assert!(!h.is_empty());
        h.written(u64::MAX, 1);
        assert!(h.is_empty());
        // Adjacent block immediately below [0xFFFF_FFFF_FFFF_F000..=u64::MAX] is untouched.
        h.keep(0xFFFF_FFFF_FFFF_E000, BLOCK_BYTES);
        h.written(0xFFFF_FFFF_FFFF_F000, 1);
        assert!(!h.is_empty());
    }

    #[test]
    fn contention_guard_still_throttles_ping_pong_readers() {
        let mut h = HeldWindow::new();
        h.keep(FS_BASE, BUF_4M);
        h.taken(0, 64 * 1024); // < 50% used
        assert!(!h.may_keep());
        for _ in 0..64 {
            assert!(!h.may_keep());
        }
        // Once the 64-read cooldown expires and prior window is cleared, keeping resumes.
        h.drop_all();
        assert!(h.may_keep());
    }

    #[test]
    fn default_off_find_advised_is_bit_for_bit_identical_to_stock() {
        let mut h = HeldWindow::new();
        let sw = prefetch::AdvisorySwitch::off();
        let mut hook = prefetch::PrefetchHook::new();

        h.keep(FS_BASE, BUF_4M);
        for blk in 0..64u64 {
            let off = FS_BASE + blk * BLOCK_BYTES;
            let stock = h.find(off, BLOCK_BYTES);
            let (advised, hint) = h.find_advised(off, BLOCK_BYTES, &sw, &mut hook);
            assert_eq!(advised, stock);
            assert_eq!(hint, None);
        }
        h.written_advised(FS_BASE + 8 * BLOCK_BYTES, BLOCK_BYTES, &sw, &mut hook);
        assert!(h.is_empty());
        assert_eq!(hook.telemetry(), prefetch::PrefetchTelemetry::zero());
    }

    #[test]
    fn shadow_mode_tracks_reads_without_altering_held_data_or_emitting_hints() {
        let mut h = HeldWindow::new();
        let sw = prefetch::AdvisorySwitch::new(prefetch::AdvisoryMode::Shadow);
        let mut hook = prefetch::PrefetchHook::new();

        h.keep(FS_BASE, BUF_4M);
        for _run in 0..4 {
            for blk in 0..32u64 {
                let off = FS_BASE + blk * BLOCK_BYTES;
                h.reserve_scratch(BUF_4M, BLOCK_BYTES);
                let stock = h.find(off, BLOCK_BYTES);
                let (advised, hint) = h.find_advised(off, BLOCK_BYTES, &sw, &mut hook);
                assert_eq!(advised, stock);
                assert_eq!(hint, None, "Shadow mode must never emit hints");
            }
        }
        let t = hook.telemetry();
        assert!(t.hits > 0);
        assert_eq!(t.active_hints_returned, 0);
        assert!(t.waste_bps() < 1000);
    }

    #[test]
    fn on_mode_emits_bounded_hints_and_respects_write_and_off_invalidation() {
        let mut h = HeldWindow::new();
        let sw = prefetch::AdvisorySwitch::new(prefetch::AdvisoryMode::On);
        let mut hook = prefetch::PrefetchHook::new();

        h.keep(FS_BASE, BUF_4M);
        let mut emitted = 0usize;
        for _run in 0..3 {
            for blk in 0..32u64 {
                let off = FS_BASE + blk * BLOCK_BYTES;
                let (found, hint) = h.find_advised(off, BLOCK_BYTES, &sw, &mut hook);
                assert_eq!(found, h.find(off, BLOCK_BYTES));
                if let Some(ph) = hint {
                    assert!(ph.count >= 1 && ph.count <= 2);
                    emitted += 1;
                }
            }
        }
        assert!(emitted > 0);

        // Read block 10 -> predicts block 11, then overlapping write invalidates both.
        let (_, hint) = h.find_advised(FS_BASE + 10 * BLOCK_BYTES, BLOCK_BYTES, &sw, &mut hook);
        assert!(hint.is_some());
        h.apply_block_op_advised(OP_WRITE, FS_BASE + 11 * BLOCK_BYTES, 512, &sw, &mut hook);
        assert!(h.is_empty());
        assert!(hook.telemetry().invalidations >= 1);

        // Flip to Off -> next find_advised performs full reset and returns None.
        sw.set_mode(prefetch::AdvisoryMode::Off);
        let (_, hint_off) = h.find_advised(FS_BASE + 12 * BLOCK_BYTES, BLOCK_BYTES, &sw, &mut hook);
        assert_eq!(hint_off, None);
        assert_eq!(hook.telemetry(), prefetch::PrefetchTelemetry::zero());
    }

    #[test]
    fn apply_block_op_advised_preserves_oracle_on_queries_and_drops_on_destructive() {
        let mut h = HeldWindow::new();
        let sw = prefetch::AdvisorySwitch::new(prefetch::AdvisoryMode::On);
        let mut hook = prefetch::PrefetchHook::new();

        h.keep(FS_BASE, BUF_4M);
        for _run in 0..3 {
            for blk in 0..16u64 {
                let _ = h.find_advised(FS_BASE + blk * BLOCK_BYTES, BLOCK_BYTES, &sw, &mut hook);
            }
        }
        let inv_before = hook.telemetry().invalidations;
        h.apply_block_op_advised(OP_CAPACITY, 0, 0, &sw, &mut hook);
        h.apply_block_op_advised(OP_READ, 0, 4096, &sw, &mut hook);
        assert_eq!(hook.telemetry().invalidations, inv_before);
        assert!(!h.is_empty());

        h.apply_block_op_advised(OP_SHUTDOWN, 0, 0, &sw, &mut hook);
        assert!(h.is_empty());
        assert_eq!(hook.telemetry().invalidations, inv_before + 1);
    }

    #[test]
    fn find_advised_resets_cold_after_unobserved_on_off_on_pulse() {
        let mut h = HeldWindow::new();
        let sw = prefetch::AdvisorySwitch::new(prefetch::AdvisoryMode::On);
        let mut hook = prefetch::PrefetchHook::new();

        h.keep(FS_BASE, BUF_4M);
        for _ in 0..3 {
            let _ = h.find_advised(FS_BASE, BLOCK_BYTES, &sw, &mut hook);
            let _ = h.find_advised(FS_BASE + BLOCK_BYTES, BLOCK_BYTES, &sw, &mut hook);
        }
        assert!(hook.oracle().stats().occupied_buckets > 0);

        // Pulse Off -> On without calling find_advised while Off.
        sw.set_mode(prefetch::AdvisoryMode::Off);
        sw.set_mode(prefetch::AdvisoryMode::On);
        assert_eq!(sw.off_gen(), 1);

        let (_, hint) = h.find_advised(FS_BASE, BLOCK_BYTES, &sw, &mut hook);
        assert_eq!(hint, None);
        assert_eq!(hook.telemetry().hits, 0);
        assert_eq!(hook.telemetry().misses, 1);
    }
}
