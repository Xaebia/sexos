// SPDX-License-Identifier: MIT
//! NVK service contract v3: the per-context request ring and status page.
//! See ../NVK_V3.md. The C mirror is ports/mesa/winsys/sexos_nvk_ring.h;
//! ports/mesa/check_wire.py keeps the two equal.
//!
//! Two 4 KiB pages per context, both owned by the service and lent to the
//! program: the ring page is written only by the program, the status page
//! only by the service (the program's alias of it is read-only). All fields
//! are little-endian. The service copies a record once before it validates
//! it and never reads it again.

use core::mem::{offset_of, size_of};

pub const MAGIC: u32 = 0x334b_564e; // "NVK3"
pub const VERSION: u32 = 3;
pub const PAGE: usize = 4096;
pub const RECORDS: usize = 63;

pub const OP_EXEC: u32 = 1;
pub const OP_BIND: u32 = 2;
pub const OP_UNBIND: u32 = 3;
pub const OP_SPARSE: u32 = 4;
pub const OP_WAIT: u32 = 5;
pub const OP_SEAL: u32 = 6;

pub const EXEC_NO_PREFETCH: u32 = 1;
pub const SPARSE_ON: u32 = 1;
/// BIND flags are the PTE kind (8 bits) and this one: the GPU's L2 cache may keep this CPU
/// memory. What the program writes reaches the GPU at the next batch, and what the GPU
/// writes reaches the program when its batch has completed; nothing crosses in between.
/// So never for command buffers, which the GPU fetches ahead, nor for words that CPU and
/// GPU watch during a batch. No effect on video memory. Only with [`STATUS_CACHED_BINDS`].
pub const BIND_CACHED: u32 = 1 << 8;
/// One GPFIFO entry is below this many bytes and a multiple of four.
pub const EXEC_MAX_BYTES: u64 = 1 << 23;

pub const LOST_EPOCH: u32 = 1;
pub const LOST_FAULT: u32 = 2;
pub const LOST_RECORD: u32 = 3;
pub const LOST_TIMEOUT: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Record {
    pub op: u32,
    pub flags: u32,
    pub w: [u64; 7],
}

/// Program-written page.
#[repr(C)]
pub struct Ring {
    /// Records ever written, modulo 2^32.
    pub tail: u32,
    pub reserved: [u32; 15],
    pub records: [Record; RECORDS],
}

/// `Status::reserved`, bit 0: the service keeps `completed` current by itself while work
/// is in flight, so a program may watch the page instead of calling WAIT_POINT.
/// A program that sees no progress for long still calls it: only that call
/// reports a GPU fault.
pub const STATUS_LIVE: u32 = 1;
/// `Status::reserved`, bit 1: the service knows [`BIND_CACHED`]. An older one loses the context.
pub const STATUS_CACHED_BINDS: u32 = 2;
/// `Status::reserved`, bit 2: the service knows KICK_QUIET, the kick without an answer.
pub const STATUS_QUIET_KICK: u32 = 4;

/// Service-written page.
#[repr(C)]
pub struct Status {
    pub magic: u32,
    pub version: u32,
    /// GPU service epoch this context lives in.
    pub epoch: u64,
    /// Context id: the w0 of another context's WAIT.
    pub context: u64,
    /// Records ever consumed, modulo 2^32.
    pub head: u32,
    /// Nonzero: the service will look at the ring unasked.
    pub awake: u32,
    /// Last point the GPU has passed.
    pub completed: u64,
    /// Nonzero: the context is dead (LOST_*).
    pub lost: u32,
    /// STATUS_* bits. Keeps its frozen v1 name (`scripts/check_abi_freeze.py`).
    pub reserved: u32,
    /// GPU address of this context's release word, a service page mapped
    /// read-only in the program's GPU address space below the usable range.
    pub release_va: u64,
}

const _: () = {
    assert!(size_of::<Record>() == 64);
    assert!(size_of::<Ring>() == PAGE);
    assert!(offset_of!(Ring, records) == 64);
    assert!(size_of::<Status>() == 56);
    assert!(offset_of!(Status, epoch) == 8);
    assert!(offset_of!(Status, context) == 16);
    assert!(offset_of!(Status, head) == 24);
    assert!(offset_of!(Status, awake) == 28);
    assert!(offset_of!(Status, completed) == 32);
    assert!(offset_of!(Status, lost) == 40);
    assert!(offset_of!(Status, release_va) == 48);
};

/// A record after the service's single copy, with its shape checked. Range,
/// ownership and state checks stay with the service.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Request {
    Exec { va: u64, bytes: u32, no_prefetch: bool },
    Bind { va: u64, object: u64, offset: u64, bytes: u64, kind: u32 },
    Unbind { va: u64, bytes: u64 },
    Sparse { va: u64, bytes: u64, on: bool },
    Wait { context: u64, point: u64 },
    Seal { point: u64 },
}

fn pages(va: u64, bytes: u64) -> bool {
    bytes != 0 && va % PAGE as u64 == 0 && bytes % PAGE as u64 == 0 && va.checked_add(bytes).is_some()
}

impl Record {
    /// None: the record is refused and the context is lost (LOST_RECORD).
    pub fn request(self) -> Option<Request> {
        let w = self.w;
        match self.op {
            OP_EXEC => (self.flags & !EXEC_NO_PREFETCH == 0
                && w[1] != 0
                && w[1] < EXEC_MAX_BYTES
                && w[1] % 4 == 0
                && w[0] % 4 == 0
                && w[0].checked_add(w[1]).is_some())
            .then(|| Request::Exec { va: w[0], bytes: w[1] as u32, no_prefetch: self.flags != 0 }),
            OP_BIND => (pages(w[0], w[3]) && w[1] != 0 && w[2] % PAGE as u64 == 0 && w[2].checked_add(w[3]).is_some())
                .then(|| Request::Bind { va: w[0], object: w[1], offset: w[2], bytes: w[3], kind: self.flags }),
            OP_UNBIND => (self.flags == 0 && pages(w[0], w[3])).then(|| Request::Unbind { va: w[0], bytes: w[3] }),
            OP_SPARSE => (self.flags & !SPARSE_ON == 0 && pages(w[0], w[3]))
                .then(|| Request::Sparse { va: w[0], bytes: w[3], on: self.flags != 0 }),
            OP_WAIT => (self.flags == 0 && w[1] != 0).then(|| Request::Wait { context: w[0], point: w[1] }),
            OP_SEAL => (self.flags == 0 && w[0] != 0).then(|| Request::Seal { point: w[0] }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(op: u32, flags: u32, w: [u64; 4]) -> Record {
        Record { op, flags, w: [w[0], w[1], w[2], w[3], 0, 0, 0] }
    }

    #[test]
    fn shapes() {
        assert_eq!(
            record(OP_EXEC, 1, [0x1_2000_0000, 64, 0, 0]).request(),
            Some(Request::Exec { va: 0x1_2000_0000, bytes: 64, no_prefetch: true })
        );
        for bad in [[0x1000, 0, 0, 0], [0x1000, 6, 0, 0], [0x1002, 8, 0, 0], [0x1000, 1 << 23, 0, 0], [u64::MAX - 3, 8, 0, 0]] {
            assert_eq!(record(OP_EXEC, 0, bad).request(), None);
        }
        assert_eq!(record(OP_EXEC, 2, [0x1000, 8, 0, 0]).request(), None);
        assert_eq!(
            record(OP_BIND, 7, [0x2000, 9, 0x1000, 0x3000]).request(),
            Some(Request::Bind { va: 0x2000, object: 9, offset: 0x1000, bytes: 0x3000, kind: 7 })
        );
        for bad in [[0x2001, 9, 0, 0x1000], [0x2000, 0, 0, 0x1000], [0x2000, 9, 8, 0x1000], [0x2000, 9, 0, 0], [0x2000, 9, 0, 0x800]] {
            assert_eq!(record(OP_BIND, 0, bad).request(), None);
        }
        assert_eq!(record(OP_UNBIND, 0, [0x2000, 0, 0, 0x1000]).request(), Some(Request::Unbind { va: 0x2000, bytes: 0x1000 }));
        assert_eq!(record(OP_UNBIND, 1, [0x2000, 0, 0, 0x1000]).request(), None);
        assert_eq!(
            record(OP_SPARSE, 1, [0x2000, 0, 0, 0x1000]).request(),
            Some(Request::Sparse { va: 0x2000, bytes: 0x1000, on: true })
        );
        assert_eq!(record(OP_WAIT, 0, [5, 2, 0, 0]).request(), Some(Request::Wait { context: 5, point: 2 }));
        assert_eq!(record(OP_WAIT, 0, [5, 0, 0, 0]).request(), None);
        assert_eq!(record(OP_SEAL, 0, [1, 0, 0, 0]).request(), Some(Request::Seal { point: 1 }));
        assert_eq!(record(OP_SEAL, 0, [0, 0, 0, 0]).request(), None);
        assert_eq!(record(0, 0, [0; 4]).request(), None);
        assert_eq!(record(7, 0, [0; 4]).request(), None);
    }
}
