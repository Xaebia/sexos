// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Capability-isolated per-client GPFIFO + hardware `USERD` doorbell ring.
//!
//! Enables zero-syscall, <1–2 µs userspace GPU command submission on Ampere
//! (`AMPERE_CHANNEL_GPFIFO_A`, class `0xC56F`, + `VOLTA_USERMODE_A`, class
//! `0xC361`). Once `sexgpu-nv` allocates a channel, maps the client's isolated
//! GPFIFO ring + `USERD` slot + usermode doorbell page into the client's
//! Protection Domain, the client submits pushbuffer batches directly via
//! memory-mapped stores with zero kernel transitions:
//!
//! 1. Encode 8-byte [`GpEntry`] words and write them into the ring at `put`.
//! 2. Issue a release fence (`Ordering::Release`).
//! 3. Publish the updated `GP_PUT` index to `USERD + 0x8C`.
//! 4. Issue a full barrier (`Ordering::SeqCst`).
//! 5. Write the channel's work-submit `doorbell_token` to
//!    `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` (`+0x90`).
//!
//! Pure `no_std` with zero heap allocation.

use core::sync::atomic::{fence, Ordering};

/// NVIDIA Ampere GPFIFO channel class (`clc56f.h`).
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
/// NVIDIA Volta+ usermode doorbell class (`clc361.h`).
pub const VOLTA_USERMODE_A: u32 = 0xC361;

/// Size of one `Nvc56fControl` `USERD` slot in bytes.
pub const USERD_SLOT_BYTES: usize = 512;
/// Byte offset of `Nvc56fControl.GPGet` within a `USERD` slot.
pub const USERD_GP_GET_OFFSET: usize = 0x88;
/// Byte offset of `Nvc56fControl.GPPut` within a `USERD` slot.
pub const USERD_GP_PUT_OFFSET: usize = 0x8C;
/// Byte offset of `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` within the usermode page.
pub const USERMODE_DOORBELL_OFFSET: u32 = 0x90;
/// BAR0 offset of the GA104 PF usermode doorbell (`0xB80000 + 0x30000 + 0x90`).
pub const PF_USERMODE_DOORBELL_BAR0: u32 = 0xBB_0090;

/// Byte size of one `NVC56F_GP_ENTRY` (`NVC56F_GP_ENTRY__SIZE`).
pub const GP_ENTRY_BYTES: usize = 8;
/// Maximum pushbuffer length in 32-bit dwords (`NVC56F_GP_ENTRY1_LENGTH[30:10]`, 21 bits).
pub const GP_ENTRY_MAX_DWORDS: u32 = (1 << 21) - 1;
/// Exclusive upper bound of the 40-bit GPFIFO pushbuffer GPU VA (`GET[31:2]` + `GET_HI[7:0]`).
pub const GP_ENTRY_VA_LIMIT: u64 = 1u64 << 40;

/// Errors returned by [`GpEntry`] encoding and [`UserdRing`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingError {
    /// Ring capacity must be a power of two and at least 2 entries.
    InvalidCapacity { entries: u32 },
    /// Pushbuffer GPU virtual address is not 4-byte (dword) aligned.
    UnalignedGpuVa { gpu_va: u64 },
    /// Pushbuffer length is zero or exceeds [`GP_ENTRY_MAX_DWORDS`].
    InvalidLength { length_dwords: u32 },
    /// Pushbuffer range `[gpu_va, gpu_va + length_dwords * 4)` exceeds 40-bit VA space.
    AddressOutOfRange { gpu_va: u64, length_dwords: u32 },
    /// Ring does not have enough free slots for the requested push/batch.
    RingFull { requested: u32, available: u32 },
    /// Observed hardware `USERD.GP_GET` index is out of range (`>= entries`).
    InvalidGet { gp_get: u32, entries: u32 },
    /// Caller-supplied ring backing slice is smaller than `entries`.
    BufferTooSmall { need: usize, have: usize },
}

/// One 8-byte `AMPERE_CHANNEL_GPFIFO_A` (`0xC56F`) GPFIFO ring entry.
///
/// Bit layout per NVIDIA `clc56f.h`:
/// - `ENTRY0[0:0]`: `FETCH` (`0` = `UNCONDITIONAL`)
/// - `ENTRY0[31:2]`: `GET` (GPU VA bits `[31:2]`, 4-byte aligned)
/// - `ENTRY1[7:0]`: `GET_HI` (GPU VA bits `[39:32]`)
/// - `ENTRY1[9:9]`: `LEVEL` (`0` = `MAIN`)
/// - `ENTRY1[30:10]`: `LENGTH` (pushbuffer length in 32-bit dwords, `1..=0x1F_FFFF`)
/// - `ENTRY1[31:31]`: `SYNC` (`0` = `PROCEED`, `1` = `WAIT` / no-prefetch barrier)
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GpEntry(u64);

impl GpEntry {
    /// Encode a main-level unconditional GPFIFO entry for `[gpu_va, gpu_va + length_dwords * 4)`.
    ///
    /// Setting `sync = true` sets `NVC56F_GP_ENTRY1_SYNC_WAIT` (bit 31 of `ENTRY1`),
    /// preventing the PBDMA from prefetching past this entry until prior work finishes.
    pub const fn encode(gpu_va: u64, length_dwords: u32, sync: bool) -> Result<Self, RingError> {
        if gpu_va % 4 != 0 {
            return Err(RingError::UnalignedGpuVa { gpu_va });
        }
        if length_dwords == 0 || length_dwords > GP_ENTRY_MAX_DWORDS {
            return Err(RingError::InvalidLength { length_dwords });
        }
        let byte_len = (length_dwords as u64) * 4;
        match gpu_va.checked_add(byte_len) {
            Some(end) if end <= GP_ENTRY_VA_LIMIT => {}
            _ => {
                return Err(RingError::AddressOutOfRange {
                    gpu_va,
                    length_dwords,
                });
            }
        }

        // ENTRY0: FETCH[0:0]=0 (UNCONDITIONAL), GET[31:2]=gpu_va[31:2].
        let entry0 = gpu_va as u32;
        // ENTRY1: GET_HI[7:0]=gpu_va[39:32], LEVEL[9:9]=0 (MAIN),
        //         LENGTH[30:10]=length_dwords, SYNC[31:31]=sync.
        let entry1 = ((gpu_va >> 32) as u32 & 0xFF)
            | (length_dwords << 10)
            | ((sync as u32) << 31);

        Ok(Self(((entry1 as u64) << 32) | (entry0 as u64)))
    }

    /// Construct from a raw little-endian 64-bit GPFIFO word.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw 64-bit GPFIFO word (`(entry1 << 32) | entry0`).
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Lower 32-bit word (`NVC56F_GP_ENTRY0`).
    pub const fn entry0(self) -> u32 {
        self.0 as u32
    }

    /// Upper 32-bit word (`NVC56F_GP_ENTRY1`).
    pub const fn entry1(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Little-endian 8-byte wire representation for DMA ring writes.
    pub const fn to_le_bytes(self) -> [u8; GP_ENTRY_BYTES] {
        self.0.to_le_bytes()
    }

    /// Decode the 40-bit 4-byte-aligned pushbuffer GPU virtual address.
    pub const fn gpu_va(self) -> u64 {
        (((self.entry1() & 0xFF) as u64) << 32) | ((self.entry0() & !0x3) as u64)
    }

    /// Decode the pushbuffer length in 32-bit dwords.
    pub const fn length_dwords(self) -> u32 {
        (self.entry1() >> 10) & GP_ENTRY_MAX_DWORDS
    }

    /// Whether `NVC56F_GP_ENTRY1_SYNC_WAIT` (bit 31 of `ENTRY1`) is set.
    pub const fn sync(self) -> bool {
        (self.entry1() >> 31) != 0
    }
}

/// Publication receipt produced by [`UserdRing::try_push`] and [`UserdRing::try_push_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoorbellCommit {
    /// First ring slot index written (`0..entries`).
    pub start_slot: u32,
    /// Number of GPFIFO entries written in this commit.
    pub count: u32,
    /// New `USERD.GP_PUT` index to publish at offset [`USERD_GP_PUT_OFFSET`].
    pub new_put: u32,
    /// Channel work-submit token to write to [`USERMODE_DOORBELL_OFFSET`].
    pub doorbell_token: u32,
}

/// Hardware transport for a capability-isolated per-client `USERD` + doorbell page.
///
/// Implemented directly over memory-mapped pages in userspace clients (zero syscalls)
/// and over deterministic test doubles in host unit tests.
pub trait DoorbellTransport {
    /// Read hardware `USERD.GP_GET` (offset `0x88`).
    fn read_gp_get(&self) -> u32;
    /// Write `USERD.GP_PUT` (offset `0x8C`).
    fn write_gp_put(&mut self, put: u32);
    /// Ring `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` (offset `0x90`) with `token`.
    fn ring_doorbell(&mut self, token: u32);
}

/// Capability-isolated per-client GPFIFO + `USERD` doorbell ring state machine.
///
/// Tracks `put` and `cached_get` modulo a power-of-two `entries` ring size.
/// Because `put == get` denotes an empty ring in NVIDIA PBDMA hardware, at most
/// `entries - 1` entries may be in flight simultaneously.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserdRing {
    entries: u32,
    mask: u32,
    put: u32,
    cached_get: u32,
    doorbell_token: u32,
    owner_pd: u32,
    channel_id: u16,
}

impl UserdRing {
    /// Create a fresh ring starting at `put = 0, cached_get = 0`.
    ///
    /// `entries` must be a power of two and at least 2.
    pub const fn new(
        entries: u32,
        doorbell_token: u32,
        owner_pd: u32,
        channel_id: u16,
    ) -> Result<Self, RingError> {
        if entries < 2 || !entries.is_power_of_two() {
            return Err(RingError::InvalidCapacity { entries });
        }
        Ok(Self {
            entries,
            mask: entries - 1,
            put: 0,
            cached_get: 0,
            doorbell_token,
            owner_pd,
            channel_id,
        })
    }

    /// Configured power-of-two ring capacity in GPFIFO entries.
    pub const fn entries(&self) -> u32 {
        self.entries
    }

    /// Maximum number of simultaneously in-flight entries (`entries - 1`).
    pub const fn max_in_flight(&self) -> u32 {
        self.entries - 1
    }

    /// Current producer index (`GP_PUT`, in `0..entries`).
    pub const fn put(&self) -> u32 {
        self.put
    }

    /// Last observed hardware consumer index (`USERD.GP_GET`, in `0..entries`).
    pub const fn cached_get(&self) -> u32 {
        self.cached_get
    }

    /// Hardware work-submit token written to `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING`.
    pub const fn doorbell_token(&self) -> u32 {
        self.doorbell_token
    }

    /// Owning client Protection Domain ID.
    pub const fn owner_pd(&self) -> u32 {
        self.owner_pd
    }

    /// Bound channel ID on the GPU runlist.
    pub const fn channel_id(&self) -> u16 {
        self.channel_id
    }

    /// Number of entries currently in flight between `cached_get` and `put` (wrap-around safe).
    pub const fn in_flight(&self) -> u32 {
        self.put.wrapping_sub(self.cached_get) & self.mask
    }

    /// Number of free GPFIFO slots available before hitting backpressure.
    pub const fn available_slots(&self) -> u32 {
        self.max_in_flight() - self.in_flight()
    }

    /// Returns `true` when `put == cached_get`.
    pub const fn is_empty(&self) -> bool {
        self.put == self.cached_get
    }

    /// Returns `true` when no additional entry can be pushed without `GP_GET` advancing.
    pub const fn is_full(&self) -> bool {
        self.available_slots() == 0
    }

    /// Update `cached_get` from a hardware `USERD.GP_GET` sample and return
    /// the refreshed [`Self::available_slots`].
    pub fn refresh_get(&mut self, hw_gp_get: u32) -> Result<u32, RingError> {
        if hw_gp_get >= self.entries {
            return Err(RingError::InvalidGet {
                gp_get: hw_gp_get,
                entries: self.entries,
            });
        }
        self.cached_get = hw_gp_get;
        Ok(self.available_slots())
    }

    /// Read hardware `USERD.GP_GET` via `transport` and refresh `cached_get`.
    pub fn sync_get(&mut self, transport: &impl DoorbellTransport) -> Result<u32, RingError> {
        self.refresh_get(transport.read_gp_get())
    }

    /// Push a single [`GpEntry`] into `ring_buf` and advance `put` modulo `entries`.
    ///
    /// Does not perform MMIO; the caller publishes [`DoorbellCommit::new_put`]
    /// and [`DoorbellCommit::doorbell_token`] (or uses [`Self::submit_one`]).
    pub fn try_push(
        &mut self,
        ring_buf: &mut [GpEntry],
        entry: GpEntry,
    ) -> Result<DoorbellCommit, RingError> {
        if ring_buf.len() < self.entries as usize {
            return Err(RingError::BufferTooSmall {
                need: self.entries as usize,
                have: ring_buf.len(),
            });
        }
        let available = self.available_slots();
        if available == 0 {
            return Err(RingError::RingFull {
                requested: 1,
                available: 0,
            });
        }

        let start_slot = self.put;
        ring_buf[start_slot as usize] = entry;
        self.put = (start_slot + 1) & self.mask;

        Ok(DoorbellCommit {
            start_slot,
            count: 1,
            new_put: self.put,
            doorbell_token: self.doorbell_token,
        })
    }

    /// Atomically push a batch of [`GpEntry`] items into `ring_buf`, wrapping
    /// cleanly across the ring boundary.
    ///
    /// Either the entire batch fits and is written, or [`RingError::RingFull`]
    /// is returned with zero state mutation.
    pub fn try_push_batch(
        &mut self,
        ring_buf: &mut [GpEntry],
        batch: &[GpEntry],
    ) -> Result<DoorbellCommit, RingError> {
        if ring_buf.len() < self.entries as usize {
            return Err(RingError::BufferTooSmall {
                need: self.entries as usize,
                have: ring_buf.len(),
            });
        }
        if batch.is_empty() {
            return Ok(DoorbellCommit {
                start_slot: self.put,
                count: 0,
                new_put: self.put,
                doorbell_token: self.doorbell_token,
            });
        }

        let available = self.available_slots();
        if batch.len() > available as usize {
            let requested = if batch.len() > u32::MAX as usize {
                u32::MAX
            } else {
                batch.len() as u32
            };
            return Err(RingError::RingFull {
                requested,
                available,
            });
        }

        let start_slot = self.put;
        let mut slot = start_slot;
        for &entry in batch {
            ring_buf[slot as usize] = entry;
            slot = (slot + 1) & self.mask;
        }
        self.put = slot;

        Ok(DoorbellCommit {
            start_slot,
            count: batch.len() as u32,
            new_put: self.put,
            doorbell_token: self.doorbell_token,
        })
    }

    /// Zero-syscall single-entry submission: lazily refreshes `USERD.GP_GET`
    /// only if the ring appears full, writes the entry, orders memory, updates
    /// `USERD.GP_PUT`, and rings the channel's hardware doorbell token.
    pub fn submit_one(
        &mut self,
        ring_buf: &mut [GpEntry],
        transport: &mut impl DoorbellTransport,
        entry: GpEntry,
    ) -> Result<DoorbellCommit, RingError> {
        if self.is_full() {
            self.sync_get(transport)?;
        }
        let commit = self.try_push(ring_buf, entry)?;
        publish_commit(transport, commit);
        Ok(commit)
    }

    /// Zero-syscall batched submission: lazily refreshes `USERD.GP_GET` if
    /// `batch.len() > available_slots()`, writes all entries across any wrap
    /// boundary, and publishes one `GP_PUT` + one doorbell ring for the batch.
    pub fn submit_batch(
        &mut self,
        ring_buf: &mut [GpEntry],
        transport: &mut impl DoorbellTransport,
        batch: &[GpEntry],
    ) -> Result<DoorbellCommit, RingError> {
        if batch.is_empty() {
            return Ok(DoorbellCommit {
                start_slot: self.put,
                count: 0,
                new_put: self.put,
                doorbell_token: self.doorbell_token,
            });
        }
        if batch.len() > self.available_slots() as usize {
            self.sync_get(transport)?;
        }
        let commit = self.try_push_batch(ring_buf, batch)?;
        publish_commit(transport, commit);
        Ok(commit)
    }
}

#[inline]
fn publish_commit(transport: &mut impl DoorbellTransport, commit: DoorbellCommit) {
    // Ensure GPFIFO ring writes are globally visible before publishing GP_PUT.
    fence(Ordering::Release);
    transport.write_gp_put(commit.new_put);
    // Ensure GP_PUT store is ordered before the MMIO doorbell write.
    fence(Ordering::SeqCst);
    transport.ring_doorbell(commit.doorbell_token);
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use super::*;

    struct MockTransport {
        hw_gp_get: u32,
        last_gp_put: Option<u32>,
        doorbells: [u32; 16],
        doorbell_count: usize,
        get_reads: Cell<usize>,
    }

    impl MockTransport {
        const fn new() -> Self {
            Self {
                hw_gp_get: 0,
                last_gp_put: None,
                doorbells: [0; 16],
                doorbell_count: 0,
                get_reads: Cell::new(0),
            }
        }
    }

    impl DoorbellTransport for MockTransport {
        fn read_gp_get(&self) -> u32 {
            self.get_reads.set(self.get_reads.get() + 1);
            self.hw_gp_get
        }

        fn write_gp_put(&mut self, put: u32) {
            self.last_gp_put = Some(put);
        }

        fn ring_doorbell(&mut self, token: u32) {
            self.doorbells[self.doorbell_count] = token;
            self.doorbell_count += 1;
        }
    }

    #[test]
    fn gpfifo_entry_bit_exact_encoding_matches_c56f_and_satin() {
        // Test 40-bit VA with upper byte bits set, non-trivial dword length, both sync=false and sync=true.
        let va = 0x00ab_cdef_1234u64; // 4-byte aligned, bits [39:32] = 0xab
        let dwords = 0x1555u32;

        let e_proceed = GpEntry::encode(va, dwords, false).unwrap();
        let satin_raw = sex_satin::push::try_gp_entry(va, dwords).unwrap();
        assert_eq!(e_proceed.raw(), satin_raw);
        assert_eq!(e_proceed.entry0(), 0xcdef_1234);
        assert_eq!(e_proceed.entry1(), 0x0000_00ab | (dwords << 10));
        assert_eq!(e_proceed.gpu_va(), va);
        assert_eq!(e_proceed.length_dwords(), dwords);
        assert!(!e_proceed.sync());

        // sync=true sets bit 31 of ENTRY1 (NVC56F_GP_ENTRY1_SYNC_WAIT = 1 << 63).
        let e_wait = GpEntry::encode(va, dwords, true).unwrap();
        assert_eq!(e_wait.raw(), satin_raw | (1u64 << 63));
        assert_eq!(e_wait.entry0(), e_proceed.entry0());
        assert_eq!(e_wait.entry1(), e_proceed.entry1() | (1u32 << 31));
        assert_eq!(e_wait.gpu_va(), va);
        assert_eq!(e_wait.length_dwords(), dwords);
        assert!(e_wait.sync());

        // Validation rejections: unaligned VA, zero length, >21-bit length, >40-bit range.
        assert_eq!(
            GpEntry::encode(0x1002, 4, false),
            Err(RingError::UnalignedGpuVa { gpu_va: 0x1002 })
        );
        assert_eq!(
            GpEntry::encode(0x1000, 0, false),
            Err(RingError::InvalidLength { length_dwords: 0 })
        );
        assert_eq!(
            GpEntry::encode(0x1000, GP_ENTRY_MAX_DWORDS + 1, false),
            Err(RingError::InvalidLength {
                length_dwords: GP_ENTRY_MAX_DWORDS + 1
            })
        );
        assert_eq!(
            GpEntry::encode(GP_ENTRY_VA_LIMIT - 8, 4, false),
            Err(RingError::AddressOutOfRange {
                gpu_va: GP_ENTRY_VA_LIMIT - 8,
                length_dwords: 4
            })
        );
    }

    #[test]
    fn rejects_non_power_of_two_or_tiny_ring_capacity() {
        assert_eq!(
            UserdRing::new(0, 0x10001, 1, 0),
            Err(RingError::InvalidCapacity { entries: 0 })
        );
        assert_eq!(
            UserdRing::new(1, 0x10001, 1, 0),
            Err(RingError::InvalidCapacity { entries: 1 })
        );
        assert_eq!(
            UserdRing::new(3, 0x10001, 1, 0),
            Err(RingError::InvalidCapacity { entries: 3 })
        );
        assert_eq!(
            UserdRing::new(512, 0x10008, 42, 8).unwrap().max_in_flight(),
            511
        );
    }

    #[test]
    fn single_and_batch_push_with_ring_full_backpressure() {
        let mut ring = UserdRing::new(8, 0x0001_0005, 7, 5).unwrap();
        let mut buf = [GpEntry::default(); 8];

        assert_eq!(ring.available_slots(), 7);
        assert!(ring.is_empty());
        assert!(!ring.is_full());

        // Single push writes slot 0 -> new_put = 1.
        let e0 = GpEntry::encode(0x1_0000, 16, false).unwrap();
        let c0 = ring.try_push(&mut buf, e0).unwrap();
        assert_eq!(
            c0,
            DoorbellCommit {
                start_slot: 0,
                count: 1,
                new_put: 1,
                doorbell_token: 0x0001_0005,
            }
        );
        assert_eq!(buf[0], e0);
        assert_eq!(ring.available_slots(), 6);

        // Batch of 6 fills the remaining 6 slots (slots 1..=6, new_put = 7).
        let batch: [GpEntry; 6] = [
            GpEntry::encode(0x2_0000, 4, false).unwrap(),
            GpEntry::encode(0x3_0000, 8, false).unwrap(),
            GpEntry::encode(0x4_0000, 12, false).unwrap(),
            GpEntry::encode(0x5_0000, 16, false).unwrap(),
            GpEntry::encode(0x6_0000, 20, false).unwrap(),
            GpEntry::encode(0x7_0000, 24, true).unwrap(),
        ];
        let c1 = ring.try_push_batch(&mut buf, &batch).unwrap();
        assert_eq!(c1.start_slot, 1);
        assert_eq!(c1.count, 6);
        assert_eq!(c1.new_put, 7);
        assert!(ring.is_full());
        assert_eq!(ring.available_slots(), 0);
        assert_eq!(ring.in_flight(), 7);

        // Next push must hit RingFull backpressure with zero mutation.
        let overflow = GpEntry::encode(0x8_0000, 4, false).unwrap();
        assert_eq!(
            ring.try_push(&mut buf, overflow),
            Err(RingError::RingFull {
                requested: 1,
                available: 0,
            })
        );
        assert_eq!(ring.put(), 7);
    }

    #[test]
    fn wrap_around_across_ring_boundary_and_gp_get_catch_up() {
        let mut ring = UserdRing::new(4, 0x0002_0003, 9, 3).unwrap();
        let mut buf = [GpEntry::default(); 4];

        let e0 = GpEntry::encode(0x10_0000, 4, false).unwrap();
        let e1 = GpEntry::encode(0x11_0000, 8, false).unwrap();
        let e2 = GpEntry::encode(0x12_0000, 12, false).unwrap();
        let e3 = GpEntry::encode(0x13_0000, 16, true).unwrap();
        let e4 = GpEntry::encode(0x14_0000, 20, false).unwrap();

        // Fill all 3 usable slots (0, 1, 2) -> put = 3.
        ring.try_push_batch(&mut buf, &[e0, e1, e2]).unwrap();
        assert_eq!(ring.put(), 3);
        assert_eq!(ring.available_slots(), 0);

        // Hardware consumes 2 entries -> USERD.GP_GET = 2.
        assert_eq!(ring.refresh_get(2), Ok(2));
        assert_eq!(ring.cached_get(), 2);
        assert_eq!(ring.in_flight(), 1);

        // Batch of 2 wraps cleanly across boundary: writes slot 3 and slot 0 -> new_put = 1.
        let commit = ring.try_push_batch(&mut buf, &[e3, e4]).unwrap();
        assert_eq!(commit.start_slot, 3);
        assert_eq!(commit.count, 2);
        assert_eq!(commit.new_put, 1);
        assert_eq!(buf[3], e3);
        assert_eq!(buf[0], e4);
        assert_eq!(ring.in_flight(), 3);
        assert_eq!(ring.available_slots(), 0);

        // Invalid out-of-range GP_GET is rejected without corrupting cached_get.
        assert_eq!(
            ring.refresh_get(4),
            Err(RingError::InvalidGet {
                gp_get: 4,
                entries: 4,
            })
        );
        assert_eq!(ring.cached_get(), 2);

        // Hardware catches up across wrap boundary to GP_GET = 1 -> ring is completely empty.
        assert_eq!(ring.refresh_get(1), Ok(3));
        assert!(ring.is_empty());
        assert_eq!(ring.in_flight(), 0);
    }

    #[test]
    fn zero_syscall_submit_publishes_gp_put_and_doorbell_token_with_lazy_get_sync() {
        let token = 0x0001_000a;
        let mut ring = UserdRing::new(4, token, 12, 10).unwrap();
        let mut buf = [GpEntry::default(); 4];
        let mut transport = MockTransport::new();

        let e0 = GpEntry::encode(0x20_0000, 8, false).unwrap();
        let e1 = GpEntry::encode(0x21_0000, 8, false).unwrap();
        let e2 = GpEntry::encode(0x22_0000, 8, true).unwrap();
        let e3 = GpEntry::encode(0x23_0000, 16, false).unwrap();

        // Submit batch of 3 -> single GP_PUT = 3, single doorbell ring, zero GP_GET reads on fast path.
        let c0 = ring.submit_batch(&mut buf, &mut transport, &[e0, e1, e2]).unwrap();
        assert_eq!(c0.new_put, 3);
        assert_eq!(transport.last_gp_put, Some(3));
        assert_eq!(transport.doorbell_count, 1);
        assert_eq!(transport.doorbells[0], token);
        assert_eq!(transport.get_reads.get(), 0);
        assert!(ring.is_full());

        // Hardware hasn't moved GP_GET yet -> submit_one lazily syncs (1 read) and returns RingFull.
        assert_eq!(
            ring.submit_one(&mut buf, &mut transport, e3),
            Err(RingError::RingFull {
                requested: 1,
                available: 0,
            })
        );
        assert_eq!(transport.get_reads.get(), 1);
        assert_eq!(transport.doorbell_count, 1);

        // Hardware advances GP_GET to 2 -> submit_one lazily refreshes GP_GET (2nd read), writes slot 3 -> GP_PUT wraps to 0, rings doorbell.
        transport.hw_gp_get = 2;
        let c1 = ring.submit_one(&mut buf, &mut transport, e3).unwrap();
        assert_eq!(c1.start_slot, 3);
        assert_eq!(c1.new_put, 0);
        assert_eq!(buf[3], e3);
        assert_eq!(ring.cached_get(), 2);
        assert_eq!(transport.last_gp_put, Some(0));
        assert_eq!(transport.doorbell_count, 2);
        assert_eq!(transport.doorbells[1], token);
        assert_eq!(transport.get_reads.get(), 2);
    }
}
