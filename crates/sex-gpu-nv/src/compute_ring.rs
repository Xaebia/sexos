// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Persistent Ampere (`GA10x`) compute (`0xC7C0`) + DMA copy (`0xC7B5`)
//! submission ring (`ComputeSubmitRing`).
//!
//! Pure `#![no_std]`, zero heap allocation, zero external dependencies.
//! Manages caller-provided coherent DMA rings:
//! - **GPFIFO ring** (`GP_ENTRY0`/`GP_ENTRY1`, power-of-two entries) + `USERD` (`GP_GET`/`GP_PUT`)
//! - **Pushbuffer ring** (4-byte-aligned GPU method packets on `SUBC_HOST`, `SUBC_COMPUTE`, `SUBC_COPY`)
//! - **QMD slot pool** (256-byte-aligned `QmdV03_00` descriptors supporting `DEPENDENT_QMD0` chains)
//! - **Monotonic 64-bit completion fence** (`RELEASE0`/`RELEASE1` QMD semaphores & `0xC56F` WFI release)

use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

use crate::pushbuf::{self, nvc7c0, PushBuf};
pub use crate::qmd::{QmdV03_00, QMD_SIZE};
use crate::{rd32, rd64, Error, Mmio};

/// Alias matching `QMD_V03_00` naming across kernel/GPU docs.
pub type QmdV0300 = QmdV03_00;

/// Maximum single linear `0xC7B5` DMA copy byte length (128 MiB).
pub const MAX_DMA_COPY_BYTES: u32 = 128 * 1024 * 1024;
/// Maximum number of queued submissions staged in one doorbell batch.
pub const MAX_BATCH_OPS: usize = 128;
/// Maximum number of in-flight fenced submissions tracked for ring reclamation.
pub const MAX_IN_FLIGHT_OPS: usize = 256;

/// Inclusive 40-bit GPU virtual address ceiling (`< 1 TiB`) required by GPFIFO,
/// `SEND_PCAS_A`, `DEPENDENT_QMD0`, and `QMD.RELEASE0`/`RELEASE1`.
pub const MAX_GPU_VA_40BIT: u64 = (1u64 << 40) - 1;
/// Inclusive 49-bit GPU virtual address ceiling for Ampere GMMU v2 buffers.
pub const MAX_GPU_VA_49BIT: u64 = (1u64 << 49) - 1;

/// Verified NVIDIA `clc7b5.h` (`0xC7B5` `AMPERE_DMA_COPY_B`) method offsets and
/// launch flags for [`pushbuf::SUBC_COPY`].
pub mod clc7b5 {
    pub const CLASS_ID: u32 = crate::pushbuf::CLASS_AMPERE_DMA_COPY;
    pub const SET_OBJECT: u16 = crate::pushbuf::nvc7b5::SET_OBJECT;
    pub const LAUNCH_DMA: u16 = crate::pushbuf::nvc7b5::LAUNCH_DMA;
    pub const OFFSET_IN_UPPER: u16 = crate::pushbuf::nvc7b5::OFFSET_IN_UPPER;
    pub const OFFSET_IN_LOWER: u16 = 0x0404;
    pub const OFFSET_OUT_UPPER: u16 = 0x0408;
    pub const OFFSET_OUT_LOWER: u16 = 0x040c;
    pub const PITCH_IN: u16 = 0x0410;
    pub const PITCH_OUT: u16 = 0x0414;
    pub const LINE_LENGTH_IN: u16 = crate::pushbuf::nvc7b5::LINE_LENGTH_IN;
    pub const LINE_COUNT: u16 = 0x041c;
    pub const LAUNCH_DMA_PITCH_NON_PIPELINED: u32 =
        crate::pushbuf::nvc7b5::LAUNCH_DMA_PITCH_NON_PIPELINED;
}

const _: () = assert!(clc7b5::OFFSET_IN_LOWER == clc7b5::OFFSET_IN_UPPER + 4);
const _: () = assert!(clc7b5::OFFSET_OUT_UPPER == clc7b5::OFFSET_IN_UPPER + 8);
const _: () = assert!(clc7b5::OFFSET_OUT_LOWER == clc7b5::OFFSET_IN_UPPER + 12);

/// Pushbuffer dwords emitted by `launch_qmd`:
/// `INVALIDATE_SHADER_CACHES_NO_WFI` (2) + `SEND_PCAS_A` (2) + `SEND_PCAS2_B` (2).
const LAUNCH_QMD_DWORDS: usize = 6;
/// Pushbuffer dwords emitted by `semaphore_release64`: header (1) + 5 data dwords.
const SEM_RELEASE64_DWORDS: usize = 6;
/// Pushbuffer dwords emitted by `dma_copy_linear` (9) + `semaphore_release64` (6).
const DMA_COPY_DWORDS: usize = 15;

/// Fail-closed error returned by [`ComputeSubmitRing`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingError {
    /// Backing ring buffer, GPU VA, or transfer address is misaligned or invalidly sized.
    InvalidAlignment,
    /// Provided backing buffer is smaller than required.
    BufferTooSmall,
    /// GPU virtual address exceeds hardware limits (`< 1 TiB` or `< 49-bit`).
    InvalidGpuVa,
    /// Zero-length copy, oversized copy, or empty QMD chain.
    InvalidLength,
    /// GPFIFO ring, pushbuffer ring, QMD slot pool, or batch staging queue is full.
    RingFull,
    /// QMD descriptor encoding/validation failed.
    InvalidQmd,
    /// Pushbuffer packet builder error.
    PushBuf(Error),
}

impl From<Error> for RingError {
    fn from(err: Error) -> Self {
        Self::PushBuf(err)
    }
}

/// Externally-backed coherent DMA buffers for [`ComputeSubmitRing`].
pub struct ComputeRingConfig<'a> {
    pub gpfifo_cpu: &'a mut [u8],
    pub gpfifo_entries: u32,
    pub userd_cpu: &'a mut [u8],
    pub pb_cpu: &'a mut [u8],
    pub pb_gpu_va: u64,
    pub qmd_cpu: &'a mut [u8],
    pub qmd_gpu_va: u64,
    pub sem_cpu: &'a mut [u8],
    pub sem_gpu_va: u64,
    /// Starting `GP_PUT` slot index (`0` on a fresh channel, or `1` after N4d smoke).
    pub initial_gp_index: u32,
    /// Initial monotonic fence counter (first allocated fence is `initial_fence_seq + 1`).
    pub initial_fence_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingOp {
    gp_raw: u64,
    fence_seq: u64,
    pb_end: u32,
    qmd_count: u16,
    domain_id: u32,
}

impl PendingOp {
    const EMPTY: Self = Self {
        gp_raw: 0,
        fence_seq: 0,
        pb_end: 0,
        qmd_count: 0,
        domain_id: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightOp {
    fence_seq: u64,
    pb_end: u32,
    qmd_count: u16,
    domain_id: u32,
}

impl InFlightOp {
    const EMPTY: Self = Self {
        fence_seq: 0,
        pb_end: 0,
        qmd_count: 0,
        domain_id: 0,
    };
}

/// Persistent Ampere compute + DMA copy submission ring.
pub struct ComputeSubmitRing<'a> {
    gpfifo_cpu: &'a mut [u8],
    gp_entries: u32,
    gp_mask: u32,
    gp_put: u32,
    userd_cpu: &'a mut [u8],

    pb_cpu: &'a mut [u8],
    pb_gpu_va: u64,
    pb_bytes: usize,
    pb_head: usize,
    pb_tail: usize,
    pb_empty: bool,

    qmd_cpu: &'a mut [u8],
    qmd_gpu_va: u64,
    qmd_slots_cap: usize,
    qmd_head: usize,
    qmd_tail: usize,
    qmd_used: usize,

    sem_cpu: &'a mut [u8],
    sem_gpu_va: u64,
    next_seq: u64,
    last_enqueued_seq: u64,

    pending: [PendingOp; MAX_BATCH_OPS],
    pending_len: usize,

    in_flight: [InFlightOp; MAX_IN_FLIGHT_OPS],
    in_flight_head: usize,
    in_flight_len: usize,
}

impl<'a> ComputeSubmitRing<'a> {
    /// Construct a fresh submission ring starting at GPFIFO index `0` and fence `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpfifo_cpu: &'a mut [u8],
        gpfifo_entries: u32,
        userd_cpu: &'a mut [u8],
        pb_cpu: &'a mut [u8],
        pb_gpu_va: u64,
        qmd_cpu: &'a mut [u8],
        qmd_gpu_va: u64,
        sem_cpu: &'a mut [u8],
        sem_gpu_va: u64,
    ) -> Result<Self, RingError> {
        Self::with_config(ComputeRingConfig {
            gpfifo_cpu,
            gpfifo_entries,
            userd_cpu,
            pb_cpu,
            pb_gpu_va,
            qmd_cpu,
            qmd_gpu_va,
            sem_cpu,
            sem_gpu_va,
            initial_gp_index: 0,
            initial_fence_seq: 0,
        })
    }

    fn validate_config(cfg: &ComputeRingConfig<'a>) -> Result<(usize, usize, u64), RingError> {
        if cfg.gpfifo_entries < 2 || !cfg.gpfifo_entries.is_power_of_two() {
            return Err(RingError::InvalidAlignment);
        }
        if cfg.initial_gp_index >= cfg.gpfifo_entries {
            return Err(RingError::InvalidLength);
        }
        let gpfifo_need = (cfg.gpfifo_entries as usize)
            .checked_mul(8)
            .ok_or(RingError::BufferTooSmall)?;
        if cfg.gpfifo_cpu.len() < gpfifo_need {
            return Err(RingError::BufferTooSmall);
        }
        if cfg.userd_cpu.len() < 512 {
            return Err(RingError::BufferTooSmall);
        }

        let pb_bytes = cfg.pb_cpu.len();
        if (cfg.pb_gpu_va & 0x3) != 0 || (pb_bytes & 0x3) != 0 {
            return Err(RingError::InvalidAlignment);
        }
        if pb_bytes < DMA_COPY_DWORDS * 4 {
            return Err(RingError::BufferTooSmall);
        }
        check_40bit_range(cfg.pb_gpu_va, pb_bytes as u64)?;

        let qmd_bytes = cfg.qmd_cpu.len();
        if (cfg.qmd_gpu_va & 0xff) != 0 || (qmd_bytes % QMD_SIZE) != 0 {
            return Err(RingError::InvalidAlignment);
        }
        if qmd_bytes < QMD_SIZE {
            return Err(RingError::BufferTooSmall);
        }
        check_40bit_range(cfg.qmd_gpu_va, qmd_bytes as u64)?;

        if (cfg.sem_gpu_va & 0x7) != 0 {
            return Err(RingError::InvalidAlignment);
        }
        if cfg.sem_cpu.len() < 8 {
            return Err(RingError::BufferTooSmall);
        }
        check_40bit_range(cfg.sem_gpu_va, 8)?;

        let next_seq = cfg
            .initial_fence_seq
            .checked_add(1)
            .ok_or(RingError::InvalidLength)?;

        Ok((pb_bytes, qmd_bytes, next_seq))
    }

    /// Initialize a submission ring directly into caller-allocated storage `dst`
    /// without staging the ~10 KiB `ComputeSubmitRing` struct on the stack.
    ///
    /// # Safety
    /// `dst` must be non-null, properly aligned for `Self`, and valid for writes of `size_of::<Self>()` bytes.
    pub unsafe fn init_in_place(dst: *mut Self, cfg: ComputeRingConfig<'a>) -> Result<(), RingError> {
        let (pb_bytes, qmd_bytes, next_seq) = Self::validate_config(&cfg)?;
        // SAFETY: `PendingOp::EMPTY` and `InFlightOp::EMPTY` are all-zero structs.
        unsafe {
            core::ptr::write_bytes(dst, 0, 1);
            core::ptr::addr_of_mut!((*dst).gpfifo_cpu).write(cfg.gpfifo_cpu);
            core::ptr::addr_of_mut!((*dst).gp_entries).write(cfg.gpfifo_entries);
            core::ptr::addr_of_mut!((*dst).gp_mask).write(cfg.gpfifo_entries - 1);
            core::ptr::addr_of_mut!((*dst).gp_put).write(cfg.initial_gp_index);
            core::ptr::addr_of_mut!((*dst).userd_cpu).write(cfg.userd_cpu);
            core::ptr::addr_of_mut!((*dst).pb_cpu).write(cfg.pb_cpu);
            core::ptr::addr_of_mut!((*dst).pb_gpu_va).write(cfg.pb_gpu_va);
            core::ptr::addr_of_mut!((*dst).pb_bytes).write(pb_bytes);
            core::ptr::addr_of_mut!((*dst).pb_empty).write(true);
            core::ptr::addr_of_mut!((*dst).qmd_cpu).write(cfg.qmd_cpu);
            core::ptr::addr_of_mut!((*dst).qmd_gpu_va).write(cfg.qmd_gpu_va);
            core::ptr::addr_of_mut!((*dst).qmd_slots_cap).write(qmd_bytes / QMD_SIZE);
            core::ptr::addr_of_mut!((*dst).sem_cpu).write(cfg.sem_cpu);
            core::ptr::addr_of_mut!((*dst).sem_gpu_va).write(cfg.sem_gpu_va);
            core::ptr::addr_of_mut!((*dst).next_seq).write(next_seq);
            core::ptr::addr_of_mut!((*dst).last_enqueued_seq).write(cfg.initial_fence_seq);
        }
        Ok(())
    }

    /// Construct a submission ring from an explicit [`ComputeRingConfig`].
    pub fn with_config(cfg: ComputeRingConfig<'a>) -> Result<Self, RingError> {
        let mut uninit = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `uninit.as_mut_ptr()` is aligned and valid for `size_of::<Self>()` bytes.
        unsafe {
            Self::init_in_place(uninit.as_mut_ptr(), cfg)?;
            Ok(uninit.assume_init())
        }
    }

    /// Number of queued ops waiting for the next [`Self::flush_batch`].
    pub const fn pending_count(&self) -> usize {
        self.pending_len
    }

    /// Number of flushed ops still awaiting fence completion reclamation.
    pub const fn in_flight_count(&self) -> usize {
        self.in_flight_len
    }

    /// Current CPU-committed `USERD.GP_PUT` index.
    pub const fn gp_put(&self) -> u32 {
        self.gp_put
    }

    /// Read `USERD.GP_PUT` directly from the USERD control buffer.
    pub fn userd_gp_put(&self) -> u32 {
        read_u32_acquire(&self.userd_cpu[pushbuf::USERD_GP_PUT_OFFSET..])
    }

    /// Read the raw 64-bit GPFIFO slot entry at `slot` (`0..gp_entries`).
    pub fn gpfifo_entry_raw(&self, slot: u32) -> Option<u64> {
        if slot >= self.gp_entries {
            return None;
        }
        rd64(self.gpfifo_cpu, (slot as usize) * 8)
    }

    /// Read a 32-bit dword from the pushbuffer ring at `byte_offset`.
    pub fn pushbuf_dword_at(&self, byte_offset: usize) -> Option<u32> {
        if byte_offset % 4 != 0 || byte_offset + 4 > self.pb_bytes {
            return None;
        }
        rd32(self.pb_cpu, byte_offset)
    }

    /// Read and decode the QMD descriptor currently stored at `slot` (`0..qmd_capacity()`).
    pub fn qmd_at_slot(&self, slot: usize) -> Option<QmdV03_00> {
        if slot >= self.qmd_slots_cap {
            return None;
        }
        let off = slot * QMD_SIZE;
        QmdV03_00::from_bytes(&self.qmd_cpu[off..off + QMD_SIZE]).ok()
    }

    /// Current hardware-reported `USERD.GP_GET` index (masked to ring capacity).
    pub fn gp_get(&self) -> u32 {
        read_u32_acquire(&self.userd_cpu[pushbuf::USERD_GP_GET_OFFSET..]) & self.gp_mask
    }

    /// Total capacity of the QMD slot pool in 256-byte slots.
    pub const fn qmd_capacity(&self) -> usize {
        self.qmd_slots_cap
    }

    /// Currently occupied QMD slots (pending + in-flight).
    pub const fn qmd_used(&self) -> usize {
        self.qmd_used
    }

    /// Latest fence sequence number allocated by an enqueue call.
    pub const fn last_enqueued_seq(&self) -> u64 {
        self.last_enqueued_seq
    }

    /// GPU VA of QMD slot `slot_idx` (`0..qmd_capacity()`).
    pub fn qmd_slot_va(&self, slot_idx: usize) -> Option<u64> {
        if slot_idx < self.qmd_slots_cap {
            Some(self.qmd_gpu_va + (slot_idx as u64) * (QMD_SIZE as u64))
        } else {
            None
        }
    }

    /// Look up the domain ID associated with an active or pending fence sequence.
    pub fn fence_domain(&self, seq: u64) -> Option<u32> {
        for i in 0..self.pending_len {
            if self.pending[i].fence_seq == seq {
                return Some(self.pending[i].domain_id);
            }
        }
        for i in 0..self.in_flight_len {
            let idx = (self.in_flight_head + i) % MAX_IN_FLIGHT_OPS;
            if self.in_flight[idx].fence_seq == seq {
                return Some(self.in_flight[idx].domain_id);
            }
        }
        None
    }

    /// Read the coherent 64-bit completion semaphore with `Ordering::Acquire`.
    pub fn completed_seq(&self) -> u64 {
        read_u64_acquire(self.sem_cpu)
    }

    /// Returns `true` iff the coherent semaphore has reached or passed `seq`.
    pub fn poll_fence(&self, seq: u64) -> bool {
        self.completed_seq() >= seq
    }

    /// Reclaim completed in-flight entries whose fences have been signaled by the GPU,
    /// freeing their pushbuffer bytes and QMD slots for reuse.
    pub fn reclaim_completed(&mut self) -> usize {
        let completed = self.completed_seq();
        let mut reclaimed = 0usize;
        while self.in_flight_len > 0 {
            let slot = self.in_flight[self.in_flight_head];
            if slot.fence_seq > completed {
                break;
            }
            self.pb_head = slot.pb_end as usize;
            let qmds = slot.qmd_count as usize;
            if qmds > 0 {
                self.qmd_head = (self.qmd_head + qmds) % self.qmd_slots_cap;
                self.qmd_used = self.qmd_used.saturating_sub(qmds);
            }
            self.in_flight_head = (self.in_flight_head + 1) % MAX_IN_FLIGHT_OPS;
            self.in_flight_len -= 1;
            reclaimed += 1;
        }
        if self.in_flight_len == 0 && self.pending_len == 0 {
            self.pb_head = 0;
            self.pb_tail = 0;
            self.pb_empty = true;
        }
        reclaimed
    }

    /// Enqueue a compute QMD chain (`qmds[0] -> qmds[1] -> ... -> tail`), wiring
    /// `DEPENDENT_QMD0` across allocated QMD slots, setting a 64-bit fence release on
    /// the tail QMD (`RELEASE0`, or `RELEASE1` if `RELEASE0` is already in use, or
    /// host WFI release fallback if both are in use), and emitting `SEND_PCAS_A` /
    /// `SEND_PCAS2_B` onto `SUBC_COMPUTE`.
    pub fn enqueue_compute_chain(
        &mut self,
        qmds: &[QmdV03_00],
        domain_id: u32,
    ) -> Result<u64, RingError> {
        self.enqueue_compute_chain_with_inv(qmds, domain_id, nvc7c0::INV_ALL_CACHES)
    }

    /// Like [`Self::enqueue_compute_chain`], with an explicit `INVALIDATE_SHADER_CACHES_NO_WFI` mask.
    pub fn enqueue_compute_chain_with_inv(
        &mut self,
        qmds: &[QmdV03_00],
        domain_id: u32,
        inv_cache_mask: u32,
    ) -> Result<u64, RingError> {
        if qmds.is_empty() {
            return Err(RingError::InvalidLength);
        }
        let _qmd_count_u16 = u16::try_from(qmds.len()).map_err(|_| RingError::InvalidLength)?;

        self.reclaim_completed();

        let tail_qmd = qmds[qmds.len() - 1];
        let need_host_sem_fallback = tail_qmd.release0().enabled && tail_qmd.release1().enabled;
        let pb_need_bytes = if need_host_sem_fallback {
            (LAUNCH_QMD_DWORDS + SEM_RELEASE64_DWORDS) * 4
        } else {
            LAUNCH_QMD_DWORDS * 4
        };

        self.preflight_capacity(qmds.len(), pb_need_bytes)?;
        let seq = self.peek_next_seq()?;
        let (pb_start, pb_end) = self.plan_pb_alloc(pb_need_bytes)?;

        // Populate QMD slots in staging order (all writes sit past `qmd_tail` so
        // preflight failure never leaves half-written state).
        let mut head_qmd_va = 0u64;
        for (k, &orig) in qmds.iter().enumerate() {
            let slot_idx = (self.qmd_tail + k) % self.qmd_slots_cap;
            let slot_va = self.qmd_gpu_va + (slot_idx as u64) * (QMD_SIZE as u64);
            if k == 0 {
                head_qmd_va = slot_va;
            }
            let mut q = orig;
            if k + 1 < qmds.len() {
                let next_idx = (self.qmd_tail + k + 1) % self.qmd_slots_cap;
                let next_va = self.qmd_gpu_va + (next_idx as u64) * (QMD_SIZE as u64);
                q.set_dependent_qmd0(next_va)
                    .map_err(|_| RingError::InvalidQmd)?;
            } else {
                q.clear_dependent_qmd0();
                if !q.release0().enabled {
                    q.set_release0(self.sem_gpu_va, seq, true)
                        .map_err(|_| RingError::InvalidQmd)?;
                } else if !q.release1().enabled {
                    q.set_release1(self.sem_gpu_va, seq, true)
                        .map_err(|_| RingError::InvalidQmd)?;
                }
            }
            let off = slot_idx * QMD_SIZE;
            q.write_into(&mut self.qmd_cpu[off..off + QMD_SIZE])
                .map_err(|_| RingError::InvalidQmd)?;
        }

        let pb_slice = &mut self.pb_cpu[pb_start..pb_start + pb_need_bytes];
        let mut pb = PushBuf::new(pb_slice);
        pb.launch_qmd(pushbuf::SUBC_COMPUTE, head_qmd_va, inv_cache_mask)?;
        if need_host_sem_fallback {
            pb.semaphore_release64(self.sem_gpu_va, seq, true)?;
        }
        let pb_va = self.pb_gpu_va + (pb_start as u64);
        let gp_raw = pb
            .gpfifo_entry(pb_va, false)
            .and_then(|e| e.encode_u64())
            .ok_or(RingError::InvalidGpuVa)?;

        // Commit ring cursors atomically.
        self.commit_alloc(pb_end, qmds.len(), seq, gp_raw, domain_id);
        Ok(seq)
    }

    /// Enqueue a pre-built external QMD (or pre-chained QMD chain) already resident in
    /// GPU-visible coherent memory at `qmd_gpu_va` (`256`-byte aligned, `< 1 TiB`),
    /// releasing the monotonic fence via `0xC56F` host WFI semaphore release.
    pub fn enqueue_external_qmd(
        &mut self,
        qmd_gpu_va: u64,
        domain_id: u32,
    ) -> Result<u64, RingError> {
        if (qmd_gpu_va & 0xff) != 0 {
            return Err(RingError::InvalidAlignment);
        }
        if (qmd_gpu_va >> 40) != 0 {
            return Err(RingError::InvalidGpuVa);
        }
        self.reclaim_completed();

        let pb_need_bytes = (LAUNCH_QMD_DWORDS + SEM_RELEASE64_DWORDS) * 4;
        self.preflight_capacity(0, pb_need_bytes)?;
        let seq = self.peek_next_seq()?;
        let (pb_start, pb_end) = self.plan_pb_alloc(pb_need_bytes)?;

        let pb_slice = &mut self.pb_cpu[pb_start..pb_start + pb_need_bytes];
        let mut pb = PushBuf::new(pb_slice);
        pb.launch_qmd(pushbuf::SUBC_COMPUTE, qmd_gpu_va, nvc7c0::INV_ALL_CACHES)?;
        pb.semaphore_release64(self.sem_gpu_va, seq, true)?;

        let pb_va = self.pb_gpu_va + (pb_start as u64);
        let gp_raw = pb
            .gpfifo_entry(pb_va, false)
            .and_then(|e| e.encode_u64())
            .ok_or(RingError::InvalidGpuVa)?;

        self.commit_alloc(pb_end, 0, seq, gp_raw, domain_id);
        Ok(seq)
    }

    /// Enqueue a linear pitch non-pipelined `0xC7B5` (`CLASS_AMPERE_DMA_COPY`) copy
    /// from `src_gpu_va` to `dst_gpu_va` of `bytes` bytes on `SUBC_COPY`, followed by
    /// a `0xC56F` WFI 64-bit semaphore release for the allocated monotonic fence.
    pub fn enqueue_dma_copy(
        &mut self,
        src_gpu_va: u64,
        dst_gpu_va: u64,
        bytes: u32,
        domain_id: u32,
    ) -> Result<u64, RingError> {
        if bytes == 0 || bytes > MAX_DMA_COPY_BYTES {
            return Err(RingError::InvalidLength);
        }
        if ((src_gpu_va | dst_gpu_va) & 0x3) != 0 {
            return Err(RingError::InvalidAlignment);
        }
        check_49bit_range(src_gpu_va, bytes as u64)?;
        check_49bit_range(dst_gpu_va, bytes as u64)?;

        self.reclaim_completed();

        let pb_need_bytes = DMA_COPY_DWORDS * 4;
        self.preflight_capacity(0, pb_need_bytes)?;
        let seq = self.peek_next_seq()?;
        let (pb_start, pb_end) = self.plan_pb_alloc(pb_need_bytes)?;

        let pb_slice = &mut self.pb_cpu[pb_start..pb_start + pb_need_bytes];
        let mut pb = PushBuf::new(pb_slice);
        pb.dma_copy_linear(pushbuf::SUBC_COPY, dst_gpu_va, src_gpu_va, bytes)?;
        pb.semaphore_release64(self.sem_gpu_va, seq, true)?;

        let pb_va = self.pb_gpu_va + (pb_start as u64);
        let gp_raw = pb
            .gpfifo_entry(pb_va, false)
            .and_then(|e| e.encode_u64())
            .ok_or(RingError::InvalidGpuVa)?;

        self.commit_alloc(pb_end, 0, seq, gp_raw, domain_id);
        Ok(seq)
    }

    /// Flush all queued submissions across all domains into the GPFIFO ring,
    /// advance `USERD.GP_PUT` with `Ordering::Release`, and ring
    /// `BAR0_USERMODE_DOORBELL` ONCE for the entire batch.
    ///
    /// Returns the number of GPFIFO entries flushed (`0` if nothing was queued,
    /// without touching `bar0`).
    fn stage_pending_to_gpfifo(&mut self) -> Result<u32, RingError> {
        self.reclaim_completed();
        if self.pending_len == 0 {
            return Ok(0);
        }
        if self.in_flight_len + self.pending_len > MAX_IN_FLIGHT_OPS {
            return Err(RingError::RingFull);
        }

        let count = self.pending_len;
        for i in 0..count {
            let op = self.pending[i];
            let slot = ((self.gp_put as usize) + i) & (self.gp_mask as usize);
            write_u64_plain(&mut self.gpfifo_cpu[slot * 8..slot * 8 + 8], op.gp_raw);

            let if_idx = (self.in_flight_head + self.in_flight_len) % MAX_IN_FLIGHT_OPS;
            self.in_flight[if_idx] = InFlightOp {
                fence_seq: op.fence_seq,
                pb_end: op.pb_end,
                qmd_count: op.qmd_count,
                domain_id: op.domain_id,
            };
            self.in_flight_len += 1;
        }

        fence(Ordering::Release);
        let new_gp_put = (self.gp_put + count as u32) & self.gp_mask;
        self.gp_put = new_gp_put;
        write_u32_release(&mut self.userd_cpu[pushbuf::USERD_GP_PUT_OFFSET..], new_gp_put);
        self.pending_len = 0;
        Ok(count as u32)
    }

    pub fn flush_batch(&mut self, bar0: &mut impl Mmio, token: u32) -> Result<u32, RingError> {
        let count = self.stage_pending_to_gpfifo()?;
        if count == 0 {
            return Ok(0);
        }
        // Order USERD.GP_PUT release store before ringing the BAR0 MMIO doorbell.
        fence(Ordering::Release);
        bar0.write(pushbuf::BAR0_USERMODE_DOORBELL, token);
        Ok(count)
    }

    /// Commit pending entries into GPFIFO and retire them in staging mode
    /// (used when no hardware MMIO doorbell is bound yet).
    pub fn flush_staging_complete(&mut self) -> Result<u32, RingError> {
        let count = self.stage_pending_to_gpfifo()?;
        if count == 0 {
            return Ok(0);
        }
        self.write_gpu_completion(self.gp_put, self.last_enqueued_seq);
        self.reclaim_completed();
        Ok(count)
    }

    fn gpfifo_free_slots(&self) -> usize {
        let gp_get = self.gp_get();
        let in_flight_gp = (self.gp_put + self.gp_entries - gp_get) & self.gp_mask;
        let occupied = (in_flight_gp as usize) + self.pending_len;
        let max_usable = (self.gp_entries as usize) - 1;
        max_usable.saturating_sub(occupied)
    }

    fn preflight_capacity(&self, qmd_need: usize, pb_need_bytes: usize) -> Result<(), RingError> {
        if self.pending_len >= MAX_BATCH_OPS {
            return Err(RingError::RingFull);
        }
        if self.in_flight_len + self.pending_len >= MAX_IN_FLIGHT_OPS {
            return Err(RingError::RingFull);
        }
        if self.gpfifo_free_slots() < 1 {
            return Err(RingError::RingFull);
        }
        if qmd_need > self.qmd_slots_cap.saturating_sub(self.qmd_used) {
            return Err(RingError::RingFull);
        }
        let _ = self.plan_pb_alloc(pb_need_bytes)?;
        Ok(())
    }

    fn peek_next_seq(&self) -> Result<u64, RingError> {
        // Check that advancing `next_seq` won't wrap u64.
        let _ = self.next_seq.checked_add(1).ok_or(RingError::RingFull)?;
        Ok(self.next_seq)
    }

    /// Compute `(pb_start, pb_end)` for a contiguous `need_bytes` pushbuffer slice
    /// without mutating ring state.
    fn plan_pb_alloc(&self, need_bytes: usize) -> Result<(usize, usize), RingError> {
        if need_bytes == 0 || need_bytes > self.pb_bytes {
            return Err(RingError::RingFull);
        }
        if self.pb_empty {
            return Ok((0, need_bytes % self.pb_bytes));
        }
        if self.pb_tail == self.pb_head {
            return Err(RingError::RingFull);
        }
        if self.pb_tail > self.pb_head {
            let tail_room = self.pb_bytes - self.pb_tail;
            if need_bytes <= tail_room {
                let end = (self.pb_tail + need_bytes) % self.pb_bytes;
                return Ok((self.pb_tail, end));
            }
            if need_bytes <= self.pb_head {
                let end = need_bytes % self.pb_bytes;
                return Ok((0, end));
            }
            Err(RingError::RingFull)
        } else {
            let gap = self.pb_head - self.pb_tail;
            if need_bytes <= gap {
                let end = self.pb_tail + need_bytes;
                return Ok((self.pb_tail, end));
            }
            Err(RingError::RingFull)
        }
    }

    fn commit_alloc(
        &mut self,
        pb_end: usize,
        qmd_count: usize,
        seq: u64,
        gp_raw: u64,
        domain_id: u32,
    ) {
        if self.pb_empty {
            self.pb_head = 0;
        }
        self.pb_tail = pb_end;
        self.pb_empty = false;

        if qmd_count > 0 {
            self.qmd_tail = (self.qmd_tail + qmd_count) % self.qmd_slots_cap;
            self.qmd_used += qmd_count;
        }

        self.pending[self.pending_len] = PendingOp {
            gp_raw,
            fence_seq: seq,
            pb_end: pb_end as u32,
            qmd_count: qmd_count as u16,
            domain_id,
        };
        self.pending_len += 1;

        self.last_enqueued_seq = seq;
        self.next_seq += 1;
    }

    fn write_gpu_completion(&mut self, gp_get: u32, fence_seq: u64) {
        write_u32_release(&mut self.userd_cpu[pushbuf::USERD_GP_GET_OFFSET..], gp_get);
        let ptr = self.sem_cpu.as_mut_ptr();
        if (ptr as usize) & 0x7 == 0 {
            unsafe { (*(ptr as *const AtomicU64)).store(fence_seq, Ordering::Release) };
        } else {
            let bytes = fence_seq.to_le_bytes();
            fence(Ordering::Release);
            for (i, &b) in bytes.iter().enumerate() {
                unsafe { core::ptr::write_volatile(ptr.add(i), b) };
            }
        }
    }

    #[cfg(test)]
    fn simulate_gpu_completion(&mut self, gp_get: u32, fence_seq: u64) {
        self.write_gpu_completion(gp_get, fence_seq);
    }
}

fn check_40bit_range(va: u64, len: u64) -> Result<(), RingError> {
    if len == 0 {
        return Err(RingError::InvalidLength);
    }
    let last = va.checked_add(len - 1).ok_or(RingError::InvalidGpuVa)?;
    if last > MAX_GPU_VA_40BIT {
        return Err(RingError::InvalidGpuVa);
    }
    Ok(())
}

fn check_49bit_range(va: u64, len: u64) -> Result<(), RingError> {
    if len == 0 {
        return Err(RingError::InvalidLength);
    }
    let last = va.checked_add(len - 1).ok_or(RingError::InvalidGpuVa)?;
    if last > MAX_GPU_VA_49BIT {
        return Err(RingError::InvalidGpuVa);
    }
    Ok(())
}

fn read_u32_acquire(buf: &[u8]) -> u32 {
    let ptr = buf.as_ptr();
    if (ptr as usize) & 0x3 == 0 {
        // SAFETY: `buf` is at least 4 bytes and 4-byte aligned.
        unsafe { (*(ptr as *const AtomicU32)).load(Ordering::Acquire) }
    } else {
        fence(Ordering::Acquire);
        let mut bytes = [0u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = unsafe { core::ptr::read_volatile(ptr.add(i)) };
        }
        u32::from_le_bytes(bytes)
    }
}

fn write_u32_release(buf: &mut [u8], val: u32) {
    let ptr = buf.as_mut_ptr();
    if (ptr as usize) & 0x3 == 0 {
        // SAFETY: `buf` is at least 4 bytes and 4-byte aligned.
        unsafe { (*(ptr as *const AtomicU32)).store(val, Ordering::Release) }
    } else {
        let bytes = val.to_le_bytes();
        fence(Ordering::Release);
        for (i, &b) in bytes.iter().enumerate() {
            unsafe { core::ptr::write_volatile(ptr.add(i), b) };
        }
    }
}

fn read_u64_acquire(buf: &[u8]) -> u64 {
    let ptr = buf.as_ptr();
    if (ptr as usize) & 0x7 == 0 {
        // SAFETY: `buf` is at least 8 bytes and 8-byte aligned.
        unsafe { (*(ptr as *const AtomicU64)).load(Ordering::Acquire) }
    } else {
        fence(Ordering::Acquire);
        let mut bytes = [0u8; 8];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = unsafe { core::ptr::read_volatile(ptr.add(i)) };
        }
        u64::from_le_bytes(bytes)
    }
}

fn write_u64_plain(buf: &mut [u8], val: u64) {
    let ptr = buf.as_mut_ptr();
    let bytes = val.to_le_bytes();
    if (ptr as usize) & 0x7 == 0 {
        // SAFETY: `buf` is 8 bytes and 8-byte aligned.
        unsafe { core::ptr::write_volatile(ptr as *mut u64, val.to_le()) };
    } else {
        for (i, &b) in bytes.iter().enumerate() {
            unsafe { core::ptr::write_volatile(ptr.add(i), b) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pushbuf::{
        hdr_incr, nvc56f, nvc7b5, GpFifoEntry, MethodHeader, BAR0_USERMODE_DOORBELL, SUBC_COMPUTE,
        SUBC_COPY, SUBC_HOST,
    };

    #[repr(align(256))]
    struct AlignedBuf<const N: usize>([u8; N]);

    impl<const N: usize> AlignedBuf<N> {
        const fn zeroed() -> Self {
            Self([0u8; N])
        }
    }

    struct MockBar0 {
        doorbell_writes: [u32; 64],
        doorbell_count: usize,
        other_writes: usize,
    }

    impl MockBar0 {
        const fn new() -> Self {
            Self {
                doorbell_writes: [0; 64],
                doorbell_count: 0,
                other_writes: 0,
            }
        }
    }

    impl Mmio for MockBar0 {
        fn read(&mut self, _offset: u32) -> u32 {
            0
        }

        fn write(&mut self, offset: u32, value: u32) {
            if offset == BAR0_USERMODE_DOORBELL {
                if self.doorbell_count < self.doorbell_writes.len() {
                    self.doorbell_writes[self.doorbell_count] = value;
                }
                self.doorbell_count += 1;
            } else {
                self.other_writes += 1;
            }
        }
    }

    const VA_PB: u64 = 0x0000_0010_0002_0000;
    const VA_QMD: u64 = 0x0000_0010_0004_0000;
    const VA_SEM: u64 = 0x0000_0010_0006_0000;

    #[test]
    fn dma_copy_pushbuffer_encoding_matches_clc7b5() {
        let mut gpfifo = AlignedBuf::<64>::zeroed();
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<256>::zeroed();
        let mut qmd = AlignedBuf::<512>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut bar0 = MockBar0::new();

        let src = 0x0000_0020_0000_1000u64;
        let dst = 0x0000_0010_0008_2000u64;

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            8,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        let seq = ring.enqueue_dma_copy(src, dst, 4096, 7).unwrap();
        assert_eq!(seq, 1);
        assert_eq!(ring.pending_count(), 1);
        assert_eq!(bar0.doorbell_count, 0);

        let flushed = ring.flush_batch(&mut bar0, 0x1234).unwrap();
        assert_eq!(flushed, 1);
        assert_eq!(ring.gp_put(), 1);
        assert_eq!(ring.userd_gp_put(), 1);
        assert_eq!(bar0.doorbell_count, 1);
        assert_eq!(bar0.doorbell_writes[0], 0x1234);

        let gp = GpFifoEntry::decode_u64(ring.gpfifo_entry_raw(0).unwrap());
        assert_eq!(gp.pushbuf_va, VA_PB);
        assert_eq!(gp.num_dwords, DMA_COPY_DWORDS as u32);
        assert!(!gp.sync);

        // Verify exact 0xC7B5 + 0xC56F pushbuffer words.
        assert_eq!(
            ring.pushbuf_dword_at(0),
            Some(hdr_incr(SUBC_COPY, clc7b5::OFFSET_IN_UPPER, 4))
        );
        assert_eq!(ring.pushbuf_dword_at(4), Some((src >> 32) as u32));
        assert_eq!(ring.pushbuf_dword_at(8), Some(src as u32));
        assert_eq!(ring.pushbuf_dword_at(12), Some((dst >> 32) as u32));
        assert_eq!(ring.pushbuf_dword_at(16), Some(dst as u32));
        assert_eq!(
            ring.pushbuf_dword_at(20),
            Some(hdr_incr(SUBC_COPY, clc7b5::LINE_LENGTH_IN, 1))
        );
        assert_eq!(ring.pushbuf_dword_at(24), Some(4096));
        assert_eq!(
            ring.pushbuf_dword_at(28),
            Some(hdr_incr(SUBC_COPY, clc7b5::LAUNCH_DMA, 1))
        );
        assert_eq!(
            ring.pushbuf_dword_at(32),
            Some(nvc7b5::LAUNCH_DMA_PITCH_NON_PIPELINED)
        );
        assert_eq!(
            ring.pushbuf_dword_at(36),
            Some(hdr_incr(SUBC_HOST, nvc56f::SEM_ADDR_LO, 5))
        );
        assert_eq!(ring.pushbuf_dword_at(40), Some(VA_SEM as u32));
        assert_eq!(ring.pushbuf_dword_at(44), Some((VA_SEM >> 32) as u32));
        assert_eq!(ring.pushbuf_dword_at(48), Some(1));
        assert_eq!(ring.pushbuf_dword_at(52), Some(0));
        assert_eq!(
            ring.pushbuf_dword_at(56),
            Some(nvc56f::SEM_EXEC_RELEASE_64_WFI)
        );
    }

    #[test]
    fn multi_qmd_dependent_chain_wires_release0_and_release1() {
        let mut gpfifo = AlignedBuf::<128>::zeroed();
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<512>::zeroed();
        let mut qmd = AlignedBuf::<2048>::zeroed(); // 8 QMD slots
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut bar0 = MockBar0::new();

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            16,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        let mut q0 = QmdV03_00::new_sm86();
        q0.set_program_address(0x0000_0010_0010_0000, 512).unwrap();
        let mut q1 = QmdV03_00::new_sm86();
        q1.set_program_address(0x0000_0010_0011_0000, 512).unwrap();
        let mut q2 = QmdV03_00::new_sm86();
        q2.set_program_address(0x0000_0010_0012_0000, 512).unwrap();

        let seq1 = ring.enqueue_compute_chain(&[q0, q1, q2], 42).unwrap();
        assert_eq!(seq1, 1);
        assert_eq!(ring.qmd_used(), 3);

        // Verify DEPENDENT_QMD0 chaining: slot 0 -> slot 1 -> slot 2 -> None.
        let p0 = ring.qmd_at_slot(0).unwrap();
        let p1 = ring.qmd_at_slot(1).unwrap();
        let p2 = ring.qmd_at_slot(2).unwrap();
        assert_eq!(p0.dependent_qmd0(), Some(VA_QMD + 256));
        assert_eq!(p1.dependent_qmd0(), Some(VA_QMD + 512));
        assert_eq!(p2.dependent_qmd0(), None);
        assert!(!p0.release0().enabled);
        assert!(!p1.release0().enabled);
        assert!(p2.release0().enabled);
        assert_eq!(p2.release0().gpu_va, VA_SEM);
        assert_eq!(p2.release0().payload, 1);
        assert!(p2.release0().sysmembar);

        // Verify SEND_PCAS_A / SEND_PCAS2_B emitted on SUBC_COMPUTE pointing to slot 0.
        assert_eq!(
            MethodHeader::decode(ring.pushbuf_dword_at(0).unwrap()),
            Some(MethodHeader {
                op: pushbuf::MethodOp::Incr,
                subc: SUBC_COMPUTE,
                method: nvc7c0::INVALIDATE_SHADER_CACHES_NO_WFI,
                count_or_imm: 1,
            })
        );
        assert_eq!(
            ring.pushbuf_dword_at(8),
            Some(hdr_incr(SUBC_COMPUTE, nvc7c0::SEND_PCAS_A, 1))
        );
        assert_eq!(ring.pushbuf_dword_at(12), Some((VA_QMD >> 8) as u32));
        assert_eq!(
            ring.pushbuf_dword_at(16),
            Some(hdr_incr(SUBC_COMPUTE, nvc7c0::SEND_PCAS2_B, 1))
        );
        assert_eq!(
            ring.pushbuf_dword_at(20),
            Some(nvc7c0::PCAS_PREFETCH_SCHEDULE)
        );

        // Tail QMD with RELEASE0 already occupied by caller must use RELEASE1 for ring fence.
        let mut q_user = QmdV03_00::new_sm86();
        q_user
            .set_release0(0x0000_0010_0007_0000, 0xdead_beef, true)
            .unwrap();
        let seq2 = ring.enqueue_compute_chain(&[q_user], 43).unwrap();
        assert_eq!(seq2, 2);
        let p3 = ring.qmd_at_slot(3).unwrap();
        assert_eq!(p3.release0().payload, 0xdead_beef);
        assert!(p3.release1().enabled);
        assert_eq!(p3.release1().gpu_va, VA_SEM);
        assert_eq!(p3.release1().payload, 2);

        // Tail QMD with BOTH RELEASE0 and RELEASE1 occupied falls back to host WFI semaphore release.
        let mut q_both = QmdV03_00::new_sm86();
        q_both.set_release0(0x10_0007_0000, 0x1111, false).unwrap();
        q_both.set_release1(0x10_0007_1000, 0x2222, false).unwrap();
        let seq3 = ring.enqueue_compute_chain(&[q_both], 44).unwrap();
        assert_eq!(seq3, 3);
        let p4 = ring.qmd_at_slot(4).unwrap();
        assert_eq!(p4.release0().payload, 0x1111);
        assert_eq!(p4.release1().payload, 0x2222);

        assert_eq!(ring.flush_batch(&mut bar0, 0x77).unwrap(), 3);
        assert_eq!(bar0.doorbell_count, 1);

        let gp2 = GpFifoEntry::decode_u64(ring.gpfifo_entry_raw(2).unwrap());
        assert_eq!(
            gp2.num_dwords,
            (LAUNCH_QMD_DWORDS + SEM_RELEASE64_DWORDS) as u32
        );
    }

    #[test]
    fn multi_domain_batching_single_doorbell_and_fence_polling() {
        let mut gpfifo = AlignedBuf::<256>::zeroed();
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<2048>::zeroed();
        let mut qmd = AlignedBuf::<2048>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut bar0 = MockBar0::new();

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            32,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        // Empty flush must not touch BAR0 doorbell.
        assert_eq!(ring.flush_batch(&mut bar0, 0x99).unwrap(), 0);
        assert_eq!(bar0.doorbell_count, 0);

        let q = QmdV03_00::new_sm86();
        let s1 = ring.enqueue_dma_copy(0x1000_0000, 0x2000_0000, 512, 10).unwrap();
        let s2 = ring.enqueue_compute_chain(&[q], 11).unwrap();
        let s3 = ring.enqueue_dma_copy(0x1000_1000, 0x2000_1000, 1024, 12).unwrap();
        let s4 = ring.enqueue_compute_chain(&[q, q], 10).unwrap();
        let s5 = ring.enqueue_external_qmd(0x0000_0010_0009_0000, 13).unwrap();
        assert_eq!((s1, s2, s3, s4, s5), (1, 2, 3, 4, 5));
        assert_eq!(ring.pending_count(), 5);
        assert_eq!(ring.fence_domain(s1), Some(10));
        assert_eq!(ring.fence_domain(s2), Some(11));
        assert_eq!(ring.fence_domain(s3), Some(12));
        assert_eq!(ring.fence_domain(s5), Some(13));
        assert_eq!(bar0.doorbell_count, 0);
        assert_eq!(ring.userd_gp_put(), 0);

        // Single flush_batch writes all 5 GPFIFO entries and rings doorbell ONCE.
        let flushed = ring.flush_batch(&mut bar0, 0xabcd).unwrap();
        assert_eq!(flushed, 5);
        assert_eq!(ring.pending_count(), 0);
        assert_eq!(ring.in_flight_count(), 5);
        assert_eq!(ring.gp_put(), 5);
        assert_eq!(ring.userd_gp_put(), 5);
        assert_eq!(bar0.doorbell_count, 1);
        assert_eq!(bar0.doorbell_writes[0], 0xabcd);

        // Verify fence polling before, during, and after completion.
        assert!(ring.poll_fence(0));
        assert!(!ring.poll_fence(s1));
        ring.simulate_gpu_completion(2, 2);
        assert!(ring.poll_fence(s1));
        assert!(ring.poll_fence(s2));
        assert!(!ring.poll_fence(s3));

        assert_eq!(ring.reclaim_completed(), 2);
        assert_eq!(ring.in_flight_count(), 3);
        assert_eq!(ring.qmd_used(), 2); // s4's 2 QMDs still active

        ring.simulate_gpu_completion(5, 5);
        assert!(ring.poll_fence(s5));
        assert_eq!(ring.reclaim_completed(), 3);
        assert_eq!(ring.in_flight_count(), 0);
        assert_eq!(ring.qmd_used(), 0);
    }

    #[test]
    fn ring_wrap_around_across_gpfifo_pb_and_qmd_pool() {
        // Small ring capacities to force multiple full wrap-arounds:
        // - GPFIFO: 4 entries (max 3 active at once)
        // - Pushbuffer: 128 bytes (holds 2 DMA copies of 60B each before wrapping)
        // - QMD pool: 4 slots (1024 bytes)
        let mut gpfifo = AlignedBuf::<32>::zeroed(); // 4 * 8 bytes
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<128>::zeroed();
        let mut qmd = AlignedBuf::<1024>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut bar0 = MockBar0::new();

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            4,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        let q = QmdV03_00::new_sm86();
        let mut completed_gp = 0u32;

        // Run 12 iterations of alternating DMA copy + 2-QMD compute chain across wraps.
        for iter in 0..12u64 {
            let s_dma = ring
                .enqueue_dma_copy(0x10_0000_0000, 0x10_0001_0000, 256, 1)
                .unwrap();
            let s_cmp = ring.enqueue_compute_chain(&[q, q], 2).unwrap();
            assert_eq!(ring.flush_batch(&mut bar0, 0x55).unwrap(), 2);

            let expected_put = ((iter as u32 + 1) * 2) & 3;
            assert_eq!(ring.gp_put(), expected_put);
            assert_eq!(bar0.doorbell_count as u64, iter + 1);

            completed_gp = expected_put;
            ring.simulate_gpu_completion(completed_gp, s_cmp);
            assert!(ring.poll_fence(s_dma));
            assert!(ring.poll_fence(s_cmp));
        }

        // Also test QMD chain wrap spanning slots [3, 0, 1] when head is at slot 3.
        assert_eq!(ring.reclaim_completed(), 2);
        let s3 = ring.enqueue_compute_chain(&[q, q, q], 3).unwrap();
        assert_eq!(ring.flush_batch(&mut bar0, 0x55).unwrap(), 1);
        completed_gp = (completed_gp + 1) & 3;
        ring.simulate_gpu_completion(completed_gp, s3);

        // Now qmd_tail == 3 (after reclaim qmd_head == 3), enqueue 3-QMD chain -> slots 3, 0, 1.
        let s_wrap = ring.enqueue_compute_chain(&[q, q, q], 4).unwrap();
        let slot3 = ring.qmd_at_slot(3).unwrap();
        let slot0 = ring.qmd_at_slot(0).unwrap();
        let slot1 = ring.qmd_at_slot(1).unwrap();
        assert_eq!(slot3.dependent_qmd0(), Some(VA_QMD));
        assert_eq!(slot0.dependent_qmd0(), Some(VA_QMD + 256));
        assert_eq!(slot1.dependent_qmd0(), None);
        assert_eq!(slot1.release0().payload, s_wrap);
    }

    #[test]
    fn pushbuffer_wrap_with_active_head_protects_inflight_slice() {
        // Pushbuffer = 160 bytes (40 dwords):
        // DMA copy takes 60 bytes -> 2 copies fit [0..60), [60..120), leaving 40 bytes at tail.
        let mut gpfifo = AlignedBuf::<64>::zeroed();
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<160>::zeroed();
        let mut qmd = AlignedBuf::<512>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut bar0 = MockBar0::new();

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            8,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        let s1 = ring.enqueue_dma_copy(0x1000, 0x2000, 256, 1).unwrap(); // [0..60)
        let s2 = ring.enqueue_dma_copy(0x3000, 0x4000, 256, 1).unwrap(); // [60..120)
        assert_eq!(ring.flush_batch(&mut bar0, 0x11).unwrap(), 2);

        // Tail is at 120 (40B free at end), head is at 0 (0B free at front) -> must fail closed!
        assert_eq!(
            ring.enqueue_dma_copy(0x5000, 0x6000, 256, 1),
            Err(RingError::RingFull)
        );

        // Complete s1 ONLY -> pb_head advances to 60 while s2 [60..120) stays in flight.
        ring.simulate_gpu_completion(1, s1);
        let s3 = ring.enqueue_dma_copy(0x5000, 0x6000, 256, 1).unwrap(); // wraps to [0..60)!
        assert_eq!(ring.flush_batch(&mut bar0, 0x11).unwrap(), 1);

        let gp2 = GpFifoEntry::decode_u64(ring.gpfifo_entry_raw(2).unwrap());
        assert_eq!(gp2.pushbuf_va, VA_PB);

        // Complete s2 -> pb_head advances to 120, pb_tail is 60 ([60..120) free).
        ring.simulate_gpu_completion(2, s2);
        let s4 = ring.enqueue_dma_copy(0x7000, 0x8000, 256, 1).unwrap(); // [60..120)!
        assert_eq!(ring.flush_batch(&mut bar0, 0x11).unwrap(), 1);
        let gp3 = GpFifoEntry::decode_u64(ring.gpfifo_entry_raw(3).unwrap());
        assert_eq!(gp3.pushbuf_va, VA_PB + 60);

        // Complete s3 & s4 cleanly.
        ring.simulate_gpu_completion(4, s4);
        assert!(ring.poll_fence(s3));
        assert!(ring.poll_fence(s4));
        assert_eq!(ring.reclaim_completed(), 2);
        assert_eq!(ring.in_flight_count(), 0);
    }

    #[test]
    fn fails_closed_on_alignment_bounds_and_full_ring() {
        let mut gpfifo = AlignedBuf::<32>::zeroed(); // 4 entries -> max 3 usable
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<512>::zeroed();
        let mut qmd = AlignedBuf::<512>::zeroed(); // 2 QMD slots
        let mut sem = AlignedBuf::<64>::zeroed();

        // Bad alignments / sizes at construction fail closed.
        assert_eq!(
            ComputeSubmitRing::new(
                &mut gpfifo.0,
                3, // not power of 2
                &mut userd.0,
                &mut pb.0,
                VA_PB,
                &mut qmd.0,
                VA_QMD,
                &mut sem.0,
                VA_SEM,
            )
            .err(),
            Some(RingError::InvalidAlignment)
        );
        assert_eq!(
            ComputeSubmitRing::new(
                &mut gpfifo.0,
                4,
                &mut userd.0,
                &mut pb.0,
                VA_PB + 2, // misaligned PB VA
                &mut qmd.0,
                VA_QMD,
                &mut sem.0,
                VA_SEM,
            )
            .err(),
            Some(RingError::InvalidAlignment)
        );
        assert_eq!(
            ComputeSubmitRing::new(
                &mut gpfifo.0,
                4,
                &mut userd.0,
                &mut pb.0,
                VA_PB,
                &mut qmd.0,
                VA_QMD + 0x80, // misaligned QMD VA (needs 256B)
                &mut sem.0,
                VA_SEM,
            )
            .err(),
            Some(RingError::InvalidAlignment)
        );
        assert_eq!(
            ComputeSubmitRing::new(
                &mut gpfifo.0,
                4,
                &mut userd.0,
                &mut pb.0,
                VA_PB,
                &mut qmd.0,
                VA_QMD,
                &mut sem.0,
                1u64 << 40, // >= 1 TiB
            )
            .err(),
            Some(RingError::InvalidGpuVa)
        );

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            4,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        // Zero-length, oversized, misaligned, and >49-bit DMA copies fail closed.
        assert_eq!(
            ring.enqueue_dma_copy(0x1000, 0x2000, 0, 1),
            Err(RingError::InvalidLength)
        );
        assert_eq!(
            ring.enqueue_dma_copy(0x1000, 0x2000, MAX_DMA_COPY_BYTES + 4, 1),
            Err(RingError::InvalidLength)
        );
        assert_eq!(
            ring.enqueue_dma_copy(0x1001, 0x2000, 64, 1),
            Err(RingError::InvalidAlignment)
        );
        assert_eq!(
            ring.enqueue_dma_copy(0x1000, 0x2002, 64, 1),
            Err(RingError::InvalidAlignment)
        );
        assert_eq!(
            ring.enqueue_dma_copy(1u64 << 49, 0x2000, 64, 1),
            Err(RingError::InvalidGpuVa)
        );
        assert_eq!(
            ring.enqueue_compute_chain(&[], 1),
            Err(RingError::InvalidLength)
        );
        assert_eq!(
            ring.enqueue_external_qmd(0x10_0000_0080, 1),
            Err(RingError::InvalidAlignment)
        );
        assert_eq!(
            ring.enqueue_external_qmd(1u64 << 40, 1),
            Err(RingError::InvalidGpuVa)
        );

        // QMD pool full fails closed cleanly without leaking cursors.
        let q = QmdV03_00::new_sm86();
        assert_eq!(
            ring.enqueue_compute_chain(&[q, q, q], 1),
            Err(RingError::RingFull)
        );
        assert_eq!(ring.pending_count(), 0);
        assert_eq!(ring.qmd_used(), 0);

        // GPFIFO full (capacity 4 -> max 3 entries) fails closed on 4th entry.
        assert_eq!(ring.enqueue_dma_copy(0x1000, 0x2000, 64, 1), Ok(1));
        assert_eq!(ring.enqueue_dma_copy(0x1000, 0x2000, 64, 1), Ok(2));
        assert_eq!(ring.enqueue_dma_copy(0x1000, 0x2000, 64, 1), Ok(3));
        assert_eq!(
            ring.enqueue_dma_copy(0x1000, 0x2000, 64, 1),
            Err(RingError::RingFull)
        );
        assert_eq!(ring.pending_count(), 3);
        assert_eq!(ring.last_enqueued_seq(), 3);
    }
}
