// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Lock-free, zero-copy pipelined block I/O over a pre-loaned `sex_lanes` SPSC pair.
//!
//! Designed for SexOS's SASOS + IOMMU (`coherent=0`) model:
//! - A fixed pool of `slots` (up to [`MAX_SLOTS`]) capability-granted DMA buffers is
//!   lent ONCE at lane setup (`base_iova + slot * slot_bytes`), eliminating per-I/O
//!   dynamic `OP_LEND_CLIENT` / VT-d cache flushes.
//! - The client pipelines up to `QD` requests in flight using batched `push_many()`,
//!   suppressing wakeup syscalls whenever the worker is busy (`NEED_WAKEUP`).
//! - The worker coalesces contiguous `(offset, buffer)` requests in each popped batch
//!   into single large DMA runs via [`coalesce_adjacent`], then publishes completions
//!   in one `push_many()`.

use crate::ring::{
    BlockCompletion, BlockRequest, Consumer, Corrupt, Producer, BLOCK_READ, BLOCK_WRITE,
};

/// Maximum concurrent in-flight slots managed by one [`SlotPool`].
pub const MAX_SLOTS: usize = 64;

/// O(1) bitmap allocator for pre-loaned zero-copy DMA buffer slots.
#[derive(Clone, Copy, Debug)]
pub struct SlotPool {
    base_iova: u64,
    slot_bytes: u32,
    count: u8,
    free_mask: u64,
}

impl SlotPool {
    /// Creates a pool of `count` (`1..=64`) contiguous slots starting at `base_iova`.
    pub const fn new(base_iova: u64, slot_bytes: u32, count: u8) -> Option<Self> {
        if count == 0 || count as usize > MAX_SLOTS || slot_bytes == 0 {
            return None;
        }
        let free_mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        Some(Self {
            base_iova,
            slot_bytes,
            count,
            free_mask,
        })
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count as usize
    }

    #[inline]
    pub const fn slot_bytes(&self) -> u32 {
        self.slot_bytes
    }

    #[inline]
    pub const fn free_count(&self) -> usize {
        self.free_mask.count_ones() as usize
    }

    #[inline]
    pub const fn in_flight(&self) -> usize {
        self.count as usize - self.free_count()
    }

    /// Returns the pre-loaned device/virtual address of `slot`.
    #[inline]
    pub const fn iova(&self, slot: u16) -> Option<u64> {
        if (slot as usize) < self.count as usize {
            Some(self.base_iova + (slot as u64) * (self.slot_bytes as u64))
        } else {
            None
        }
    }

    /// Acquires the lowest free slot in O(1), returning `(slot_tag, iova)`.
    #[inline]
    pub fn acquire(&mut self) -> Option<(u16, u64)> {
        if self.free_mask == 0 {
            return None;
        }
        let slot = self.free_mask.trailing_zeros() as u16;
        self.free_mask &= !(1u64 << slot);
        Some((slot, self.base_iova + (slot as u64) * (self.slot_bytes as u64)))
    }

    /// Releases `slot` back to the pool. Returns `false` if invalid or already free.
    #[inline]
    pub fn release(&mut self, slot: u16) -> bool {
        if (slot as usize) >= self.count as usize {
            return false;
        }
        let bit = 1u64 << slot;
        if self.free_mask & bit != 0 {
            return false;
        }
        self.free_mask |= bit;
        true
    }
}

/// Client side of a pipelined zero-copy block lane (`sexfiles` -> `sexdrive`, or app -> `sexfiles`).
pub struct BlockLaneClient<'a> {
    sq: Producer<'a, BlockRequest>,
    cq: Consumer<'a, BlockCompletion>,
    pool: SlotPool,
}

impl<'a> BlockLaneClient<'a> {
    pub fn new(
        sq: Producer<'a, BlockRequest>,
        cq: Consumer<'a, BlockCompletion>,
        pool: SlotPool,
    ) -> Self {
        Self { sq, cq, pool }
    }

    #[inline]
    pub fn pool(&self) -> &SlotPool {
        &self.pool
    }

    #[inline]
    pub fn in_flight(&self) -> usize {
        self.pool.in_flight()
    }

    /// Submits a batch of `(op, flags, device_offset, len)` requests in one `push_many()`.
    /// Each request is assigned a pre-loaned zero-copy slot (`tag = slot_idx`).
    /// Returns `(submitted_count, must_signal_worker)`.
    pub fn submit_batch(
        &mut self,
        ops: &[(u8, u8, u64, u32)],
    ) -> Result<(usize, bool), Corrupt> {
        let free_sq = self.sq.free()? as usize;
        let can = ops.len().min(free_sq).min(self.pool.free_count()).min(MAX_SLOTS);
        if can == 0 {
            return Ok((0, false));
        }
        let mut reqs = [BlockRequest::default(); MAX_SLOTS];
        let mut built = 0usize;
        for &(op, flags, offset, len) in ops.iter().take(can) {
            let Some((tag, iova)) = self.pool.acquire() else {
                break;
            };
            reqs[built] = BlockRequest {
                op,
                flags,
                tag,
                len: len.min(self.pool.slot_bytes()),
                offset,
                buffer: iova,
            };
            built += 1;
        }
        let (pushed, signal) = self.sq.push_many(&reqs[..built])?;
        // Release any unpushed slots (should not happen since we capped by `free_sq`).
        for r in &reqs[pushed..built] {
            let _ = self.pool.release(r.tag);
        }
        Ok((pushed, signal))
    }

    /// Pipelines as many sequential `BLOCK_READ` chunks as fit in the SQ and slot pool.
    /// Returns `(bytes_submitted, chunks_submitted, must_signal_worker)`.
    pub fn submit_read_window(
        &mut self,
        start_offset: u64,
        remaining_bytes: u64,
        chunk_bytes: u32,
    ) -> Result<(u64, usize, bool), Corrupt> {
        if remaining_bytes == 0 || chunk_bytes == 0 {
            return Ok((0, 0, false));
        }
        let step = chunk_bytes.min(self.pool.slot_bytes()) as u64;
        let free_sq = self.sq.free()? as usize;
        let max_chunks = free_sq.min(self.pool.free_count()).min(MAX_SLOTS);
        if max_chunks == 0 {
            return Ok((0, 0, false));
        }
        let mut reqs = [BlockRequest::default(); MAX_SLOTS];
        let mut built = 0usize;
        let mut bytes = 0u64;
        while built < max_chunks && bytes < remaining_bytes {
            let Some((tag, iova)) = self.pool.acquire() else {
                break;
            };
            let take = step.min(remaining_bytes - bytes) as u32;
            reqs[built] = BlockRequest {
                op: BLOCK_READ,
                flags: 0,
                tag,
                len: take,
                offset: start_offset + bytes,
                buffer: iova,
            };
            bytes += take as u64;
            built += 1;
        }
        if built == 0 {
            return Ok((0, 0, false));
        }
        let (pushed, signal) = self.sq.push_many(&reqs[..built])?;
        let mut actual_bytes = 0u64;
        for r in &reqs[..pushed] {
            actual_bytes += r.len as u64;
        }
        for r in &reqs[pushed..built] {
            let _ = self.pool.release(r.tag);
        }
        Ok((actual_bytes, pushed, signal))
    }

    /// Drains up to `out.len()` completions and releases their pre-loaned slots.
    pub fn drain_completions(&mut self, out: &mut [BlockCompletion]) -> Result<usize, Corrupt> {
        let n = self.cq.pop_many(out)?;
        for c in &out[..n] {
            // Untrusted peer: ignore unknown or duplicate tags rather than panicking.
            let _ = self.pool.release(c.tag);
        }
        Ok(n)
    }

    pub fn prepare_sleep(&mut self) -> Result<bool, Corrupt> {
        self.cq.prepare_sleep()
    }

    pub fn awake(&mut self) {
        self.cq.awake();
    }
}

/// A contiguous run coalesced from `count` adjacent [`BlockRequest`]s in a single SQ batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoalescedRun {
    pub op: u8,
    pub flags: u8,
    pub offset: u64,
    pub buffer: u64,
    pub total_len: u32,
    /// Index range `start_idx..start_idx + count` into the original popped `reqs` slice.
    pub start_idx: u16,
    pub count: u16,
}

/// Coalesces adjacent `BLOCK_READ` or `BLOCK_WRITE` requests whose device `offset` and
/// pre-loaned `buffer` addresses are contiguous, up to `max_run_bytes`.
pub fn coalesce_adjacent(
    reqs: &[BlockRequest],
    max_run_bytes: u32,
    out: &mut [CoalescedRun],
) -> usize {
    let mut written = 0usize;
    let mut i = 0usize;
    while i < reqs.len() && written < out.len() {
        let first = reqs[i];
        let mut total = first.len;
        let mut end = i + 1;
        if first.op == BLOCK_READ || first.op == BLOCK_WRITE {
            while end < reqs.len() {
                let next = reqs[end];
                if next.op == first.op
                    && next.flags == first.flags
                    && next.offset == first.offset.wrapping_add(total as u64)
                    && next.buffer == first.buffer.wrapping_add(total as u64)
                    && total.saturating_add(next.len) <= max_run_bytes
                {
                    total += next.len;
                    end += 1;
                } else {
                    break;
                }
            }
        }
        out[written] = CoalescedRun {
            op: first.op,
            flags: first.flags,
            offset: first.offset,
            buffer: first.buffer,
            total_len: total,
            start_idx: i as u16,
            count: (end - i) as u16,
        };
        written += 1;
        i = end;
    }
    written
}

/// Worker/driver side of a pipelined zero-copy block lane (`sexdrive` or `sexfiles`).
pub struct BlockLaneWorker<'a> {
    sq: Consumer<'a, BlockRequest>,
    cq: Producer<'a, BlockCompletion>,
}

impl<'a> BlockLaneWorker<'a> {
    pub fn new(sq: Consumer<'a, BlockRequest>, cq: Producer<'a, BlockCompletion>) -> Self {
        Self { sq, cq }
    }

    /// Pops a batch of SQ requests, coalesces adjacent contiguous runs, invokes `exec`
    /// once per coalesced run, and publishes all completions in one `cq.push_many()`.
    /// Returns `(completed_requests, coalesced_runs_executed, must_signal_client)`.
    pub fn poll_and_dispatch<F>(
        &mut self,
        max_run_bytes: u32,
        mut exec: F,
    ) -> Result<(usize, usize, bool), Corrupt>
    where
        F: FnMut(&CoalescedRun) -> u16,
    {
        let free_cq = self.cq.free()? as usize;
        let limit = free_cq.min(MAX_SLOTS);
        if limit == 0 {
            return Ok((0, 0, false));
        }
        let mut reqs = [BlockRequest::default(); MAX_SLOTS];
        let popped = self.sq.pop_many(&mut reqs[..limit])?;
        if popped == 0 {
            return Ok((0, 0, false));
        }
        let mut runs = [CoalescedRun::default(); MAX_SLOTS];
        let n_runs = coalesce_adjacent(&reqs[..popped], max_run_bytes, &mut runs);
        let mut comps = [BlockCompletion::default(); MAX_SLOTS];
        for run in &runs[..n_runs] {
            let status = exec(run);
            let start = run.start_idx as usize;
            let end = start + run.count as usize;
            for k in start..end {
                comps[k] = BlockCompletion {
                    tag: reqs[k].tag,
                    status,
                    len: if status == 0 { reqs[k].len } else { 0 },
                };
            }
        }
        let (pushed, signal) = self.cq.push_many(&comps[..popped])?;
        Ok((pushed, n_runs, signal))
    }

    pub fn prepare_sleep(&mut self) -> Result<bool, Corrupt> {
        self.sq.prepare_sleep()
    }

    pub fn awake(&mut self) {
        self.sq.awake();
    }
}
