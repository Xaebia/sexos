// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVK contract v3 request rings: the service's rules, without hardware.
//!
//! Each context has a program-written ring of 64-byte records (shape checked
//! by `sex_pdx::nvk_ring::Record::request`, mirrored here as [`Op`]). The
//! service copies records once, consumes only whole batches (everything up
//! to the newest SEAL), and turns them into GPU work through [`Gpu`]:
//!
//! * EXEC becomes a GPFIFO entry; SEAL(n) appends the service's own
//!   semaphore release of `n` after the batch. Points rise by exactly one.
//! * WAIT{ctx, point} becomes a GPU semaphore acquire on that context's
//!   release word. If `point` is not sealed yet the service drains that
//!   context's ring first and refuses (LOST_RECORD) only if it stays unsealed.
//! * BIND/UNBIND/SPARSE run on the CPU in a bind context; a WAIT there parks
//!   the rest of the batch until the waited point has completed.
//!
//! Agreed with the Mesa port on 2026-12-05 (crates/sex-pdx/NVK_V3.md).

/// Contexts per GPU service. NVK opens three per program (main, upload, bind).
pub const MAX_CONTEXTS: usize = 8;
/// Records in one ring page.
pub const RECORDS: usize = 63;

pub const ENGINE_COPY: u64 = 1;
pub const ENGINE_2D: u64 = 2;
pub const ENGINE_3D: u64 = 4;
pub const ENGINE_M2MF: u64 = 8;
pub const ENGINE_COMPUTE: u64 = 16;
pub const ENGINE_BIND: u64 = 32;
const ENGINES_HARDWARE: u64 = ENGINE_COPY | ENGINE_2D | ENGINE_3D | ENGINE_M2MF | ENGINE_COMPUTE;

pub const LOST_FAULT: u32 = 2;
pub const LOST_RECORD: u32 = 3;

const PAGE: u64 = 4096;

/// A record after its shape check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Op {
    Exec { va: u64, bytes: u32, no_prefetch: bool },
    Bind { va: u64, object: u64, offset: u64, bytes: u64, kind: u32 },
    Unbind { va: u64, bytes: u64 },
    Sparse { va: u64, bytes: u64, on: bool },
    Wait { context: u64, point: u64 },
    Seal { point: u64 },
}

/// The GPU address ranges a program may name (device facts 13-16).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ranges {
    pub usable: (u64, u64),
    pub replay: (u64, u64),
    /// A program's own CPU addresses: only bound and unbound. Commands cannot lie there
    /// (a GPFIFO entry holds 40 address bits); `Gpu::bind` checks whose memory it is.
    pub own: (u64, u64),
}

impl Ranges {
    fn holds(&self, va: u64, bytes: u64) -> bool {
        let Some(end) = va.checked_add(bytes) else { return false };
        [self.usable, self.replay].iter().any(|&(start, limit)| start <= va && end <= limit)
    }
}

/// The program's rings, read by copy.
pub trait Rings {
    /// Records the program has written to context slot `slot`, modulo 2^32.
    fn tail(&self, slot: usize) -> u32;
    /// One copy of record `index` (modulo RECORDS); None if its shape is bad.
    fn copy(&self, slot: usize, index: u32) -> Option<Op>;
}

/// The hardware side. Any error loses the context with LOST_FAULT.
pub trait Gpu {
    /// Is there room on the channel for one more entry (plus the service's own release)?
    /// False parks the batch where it is; the service drains the context again later.
    fn has_room(&mut self) -> bool { true }
    /// The next `exec` is the first of a batch. Between a batch's pieces the service must
    /// add nothing: a piece may end inside a command whose data is the next piece.
    fn begin(&mut self) -> Result<(), ()> { Ok(()) }
    fn exec(&mut self, slot: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()>;
    /// GPU semaphore acquire: `slot` waits until `waited` has released `point`.
    fn acquire(&mut self, slot: usize, waited: usize, point: u64) -> Result<(), ()>;
    /// Ends a batch: GPU release of `point` after the batch's work, then the
    /// channel's GPFIFO put is published.
    fn release(&mut self, slot: usize, point: u64) -> Result<(), ()>;
    /// Bind contexts: every bind before it is visible (TLB invalidated), so
    /// the service writes `point` itself.
    fn release_now(&mut self, slot: usize, point: u64) -> Result<(), ()>;
    /// Last point the GPU (or service) has released for `slot`.
    fn completed(&self, slot: usize) -> u64;
    /// Bytes of pinned object `object` in this session, if it exists.
    fn object_bytes(&self, object: u64) -> Option<u64>;
    fn bind(&mut self, va: u64, object: u64, offset: u64, bytes: u64, kind: u32) -> Result<(), ()>;
    fn unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()>;
    fn sparse(&mut self, va: u64, bytes: u64, on: bool) -> Result<(), ()>;
}

#[derive(Clone, Copy, Debug)]
struct Context {
    id: u64,
    engines: u64,
    /// Records copied, modulo 2^32: the status page `head`.
    head: u32,
    /// Last point sealed (handed to the GPU or bind path).
    sealed: u64,
    lost: u32,
    draining: bool,
    /// The open batch has run an EXEC. Stays set over a batch that came in parts.
    begun: bool,
    /// Bind contexts: copied records still to run after a parked WAIT.
    parked: [Option<Op>; RECORDS],
    parked_len: usize,
    parked_at: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Drain {
    /// Records consumed by this call (whole batches only).
    Consumed(u32),
    /// A bind context waits for another context's point, or a hardware context for
    /// room on the channel. Drain it again later.
    Parked,
    Lost(u32),
}

pub struct Queues {
    slots: [Option<Context>; MAX_CONTEXTS],
    ranges: Ranges,
    extra_range: (u64, u64),
    /// The hardware context whose batch is partly on the channel. The channel's state
    /// is its own until the batch ends, so no other hardware context may add work.
    midway: Option<usize>,
}

impl Queues {
    pub const fn new(ranges: Ranges) -> Self {
        Self { slots: [None; MAX_CONTEXTS], ranges, extra_range: (0, 0), midway: None }
    }

    /// Admit one additional VA range (for example, the legacy `nvkpin` bind
    /// window alongside Mesa's `usable` and `replay` ranges).
    pub const fn with_extra_range(mut self, extra: (u64, u64)) -> Self {
        self.extra_range = extra;
        self
    }

    fn holds_range(&self, va: u64, bytes: u64) -> bool {
        if self.ranges.holds(va, bytes) {
            return true;
        }
        let (start, limit) = self.extra_range;
        start < limit
            && va.checked_add(bytes).is_some_and(|end| start <= va && end <= limit)
    }

    fn holds_bind(&self, va: u64, bytes: u64) -> bool {
        let (start, limit) = self.ranges.own;
        self.holds_range(va, bytes)
            || va.checked_add(bytes).is_some_and(|end| start <= va && end <= limit)
    }

    /// A context with Mesa's engine mask: either hardware engines or BIND alone.
    pub fn create(&mut self, id: u64, engines: u64) -> Option<usize> {
        let shape = engines != 0
            && engines & !(ENGINES_HARDWARE | ENGINE_BIND) == 0
            && (engines == ENGINE_BIND || engines & ENGINE_BIND == 0);
        if !shape || id == 0 || self.find(id).is_some() {
            return None;
        }
        let slot = self.slots.iter().position(Option::is_none)?;
        self.slots[slot] = Some(Context {
            id, engines, head: 0, sealed: 0, lost: 0, draining: false, begun: false,
            parked: [None; RECORDS], parked_len: 0, parked_at: 0,
        });
        Some(slot)
    }

    pub fn destroy(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            *entry = None;
        }
        if self.midway == Some(slot) {
            self.midway = None;
        }
    }

    /// The hardware context parked in the middle of a batch, if any.
    pub fn midway(&self) -> Option<usize> { self.midway }

    /// Has the context copied records that have not run yet?
    pub fn is_parked(&self, slot: usize) -> bool {
        self.ctx(slot).is_some_and(|c| c.lost == 0 && c.parked_at < c.parked_len)
    }

    /// The channel made no progress: give up on a context's parked work.
    pub fn give_up(&mut self, slot: usize) {
        if self.ctx(slot).is_some() {
            self.lose(slot, LOST_FAULT);
        }
    }

    pub fn find(&self, id: u64) -> Option<usize> {
        self.slots.iter().position(|c| c.is_some_and(|c| c.id == id))
    }

    pub fn head(&self, slot: usize) -> Option<u32> { self.ctx(slot).map(|c| c.head) }
    pub fn sealed(&self, slot: usize) -> Option<u64> { self.ctx(slot).map(|c| c.sealed) }
    pub fn lost(&self, slot: usize) -> Option<u32> { self.ctx(slot).map(|c| c.lost) }

    fn ctx(&self, slot: usize) -> Option<&Context> {
        self.slots.get(slot).and_then(Option::as_ref)
    }

    fn lose(&mut self, slot: usize, why: u32) -> Drain {
        if let Some(c) = self.slots[slot].as_mut() {
            if c.lost == 0 { c.lost = why; }
            c.parked_len = 0;
            c.draining = false;
        }
        if self.midway == Some(slot) {
            self.midway = None;
        }
        Drain::Lost(why)
    }

    /// Consume every whole batch in the context's ring, and resume parked work.
    pub fn drain(&mut self, slot: usize, rings: &impl Rings, gpu: &mut impl Gpu) -> Drain {
        let Some(c) = self.ctx(slot).copied() else { return Drain::Lost(LOST_RECORD) };
        if c.lost != 0 { return Drain::Lost(c.lost); }
        if c.draining { return self.lose(slot, LOST_RECORD); } // a WAIT cycle
        if c.engines != ENGINE_BIND && self.midway.is_some_and(|other| other != slot) {
            return Drain::Parked;
        }
        if let Some(c) = self.slots[slot].as_mut() { c.draining = true; }
        let result = self.drain_inner(slot, rings, gpu);
        if let Some(c) = self.slots[slot].as_mut() { c.draining = false; }
        result
    }

    fn drain_inner(&mut self, slot: usize, rings: &impl Rings, gpu: &mut impl Gpu) -> Drain {
        if let Some(d) = self.resume(slot, rings, gpu) {
            return d;
        }
        let c = self.slots[slot].expect("live context");
        let pending = rings.tail(slot).wrapping_sub(c.head);
        if pending as usize > RECORDS {
            return self.lose(slot, LOST_RECORD);
        }
        // One copy of each pending record; then only whole batches run.
        let mut copies = [None; RECORDS];
        for (i, copy) in copies[..pending as usize].iter_mut().enumerate() {
            *copy = rings.copy(slot, c.head.wrapping_add(i as u32));
        }
        let batch = match copies[..pending as usize].iter().rposition(|op| matches!(op, Some(Op::Seal { .. }))) {
            Some(last) => last + 1,
            // A full ring with no Seal yet (a batch of more than RECORDS records,
            // x17 v613/v614 Fernbank): the program spins until the head moves and
            // so can never write its Seal. Run what is there as a partial batch;
            // its GPU entries stay staged (or room() publishes them) until the Seal.
            None if pending as usize == RECORDS => RECORDS,
            None => {
                // Nothing sealed yet. A bad record is refused only when
                // it would run, so the program can still finish the batch.
                return Drain::Consumed(0);
            }
        };
        if let Some(cx) = self.slots[slot].as_mut() {
            cx.head = cx.head.wrapping_add(batch as u32);
            cx.parked = copies;
            cx.parked_len = batch;
            cx.parked_at = 0;
        }
        match self.resume(slot, rings, gpu) {
            Some(Drain::Parked) => Drain::Parked,
            Some(lost) => lost,
            None => Drain::Consumed(batch as u32),
        }
    }

    /// Runs copied records. None when all of them ran.
    fn resume(&mut self, slot: usize, rings: &impl Rings, gpu: &mut impl Gpu) -> Option<Drain> {
        loop {
            let c = self.slots[slot]?;
            if c.parked_at >= c.parked_len {
                if let Some(cx) = self.slots[slot].as_mut() { cx.parked_len = 0; cx.parked_at = 0; }
                return None;
            }
            let Some(op) = c.parked[c.parked_at] else { return Some(self.lose(slot, LOST_RECORD)) };
            match self.run(slot, c, op, rings, gpu) {
                Ok(true) => {
                    if let Some(cx) = self.slots[slot].as_mut() { cx.parked_at += 1; }
                }
                Ok(false) => return Some(Drain::Parked),
                Err(why) => return Some(self.lose(slot, why)),
            }
        }
    }

    /// Ok(false): a bind context must wait; the record runs again later.
    fn run(&mut self, slot: usize, c: Context, op: Op, rings: &impl Rings, gpu: &mut impl Gpu) -> Result<bool, u32> {
        let binder = c.engines == ENGINE_BIND;
        if !binder && matches!(op, Op::Exec { .. } | Op::Wait { .. } | Op::Seal { .. }) {
            if !gpu.has_room() {
                self.midway = Some(slot);
                return Ok(false);
            }
        }
        let fault = |r: Result<(), ()>| r.map_err(|()| LOST_FAULT);
        match op {
            Op::Exec { va, bytes, no_prefetch } => {
                if binder || !self.holds_range(va, u64::from(bytes)) { return Err(LOST_RECORD); }
                if !c.begun {
                    fault(gpu.begin())?;
                    if let Some(cx) = self.slots[slot].as_mut() { cx.begun = true; }
                }
                fault(gpu.exec(slot, va, bytes, no_prefetch))?;
                self.midway = Some(slot);
            }
            Op::Bind { va, object, offset, bytes, kind } => {
                let fits = gpu.object_bytes(object)
                    .is_some_and(|size| offset.checked_add(bytes).is_some_and(|end| end <= size));
                if !binder || !fits || !self.holds_bind(va, bytes) { return Err(LOST_RECORD); }
                fault(gpu.bind(va, object, offset, bytes, kind))?;
            }
            Op::Unbind { va, bytes } => {
                if !binder || !self.holds_bind(va, bytes) { return Err(LOST_RECORD); }
                fault(gpu.unbind(va, bytes))?;
            }
            Op::Sparse { va, bytes, on } => {
                if !binder || !self.holds_range(va, bytes) { return Err(LOST_RECORD); }
                fault(gpu.sparse(va, bytes, on))?;
            }
            Op::Wait { context, point } => {
                let waited = self.find(context).filter(|&w| w != slot).ok_or(LOST_RECORD)?;
                if self.ctx(waited).is_some_and(|w| w.sealed < point) {
                    match self.drain(waited, rings, gpu) {
                        Drain::Lost(_) => return Err(LOST_RECORD),
                        // Its batch is waiting for room or for a point: so must this one.
                        Drain::Parked => return Ok(false),
                        Drain::Consumed(_) => {}
                    }
                    if self.ctx(waited).is_none_or(|w| w.sealed < point) {
                        return Err(LOST_RECORD);
                    }
                }
                if binder {
                    if gpu.completed(waited) < point { return Ok(false); }
                } else {
                    fault(gpu.acquire(slot, waited, point))?;
                }
            }
            Op::Seal { point } => {
                if Some(point) != c.sealed.checked_add(1) { return Err(LOST_RECORD); }
                fault(if binder { gpu.release_now(slot, point) } else { gpu.release(slot, point) })?;
                if let Some(cx) = self.slots[slot].as_mut() { cx.sealed = point; cx.begun = false; }
                if self.midway == Some(slot) { self.midway = None; }
            }
        }
        Ok(true)
    }
}

/// The service's own host-class (C56F) methods around program batches,
/// encoded exactly as Nouveau's gv100_fence.c emits and syncs (Linux 6.13),
/// with method numbers from open-gpu-doc clc56f.h. Payloads are 32-bit like
/// Nouveau's; [`extend`] recovers the 64-bit point.
pub mod push {
    const SEM_ADDR_LO: u32 = 0x5c;
    const SEM_EXECUTE: u32 = 0x6c;
    const MEM_OP_A: u32 = 0x28;
    const NON_STALL_INTERRUPT: u32 = 0x20;
    /// OPERATION_RELEASE | RELEASE_WFI_EN | PAYLOAD_SIZE_32BIT | TIMESTAMP_DIS.
    const EXECUTE_RELEASE: u32 = 1 | 1 << 20;
    /// OPERATION_ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN | PAYLOAD_SIZE_32BIT.
    const EXECUTE_ACQUIRE: u32 = 3 | 1 << 12;
    /// MEM_OP_D OPERATION_MEMBAR (31:27); MEM_OP_C SYS_MEMBAR is 0.
    const MEMBAR: u32 = 5 << 27;
    const WFI: u32 = 0x78;
    /// WFI_SCOPE_ALL.
    const EVERYTHING: u32 = 1;
    /// MEM_OP_D OPERATION_L2_SYSMEM_INVALIDATE and OPERATION_L2_FLUSH_DIRTY.
    const FORGET_CPU_MEMORY: u32 = 0x0e << 27;
    const WRITE_BACK: u32 = 0x10 << 27;

    /// DMA_SEC_OP_INC_METHOD header on subchannel 0.
    pub const fn inc(method: u32, count: u32) -> u32 {
        1 << 29 | count << 16 | method >> 2
    }

    /// Words appended after a batch: release `point` at `va`, then a system
    /// membar and a non-stall interrupt. None if `va` is unusable.
    pub fn release(va: u64, point: u64) -> Option<[u32; 13]> {
        if va % 4 != 0 || va >> 40 != 0 { return None; }
        Some([
            inc(SEM_ADDR_LO, 3), va as u32, (va >> 32) as u32, point as u32,
            inc(SEM_EXECUTE, 1), EXECUTE_RELEASE,
            inc(MEM_OP_A, 4), 0, 0, 0, MEMBAR,
            inc(NON_STALL_INTERRUPT, 1), 0,
        ])
    }

    /// Words before a batch: the GPU's L2 cache forgets the CPU memory it has read, which
    /// the program may have written since. clc56f.h also names the operation
    /// L2_INVALIDATE_CLEAN_LINES: what another program's work has yet to write back stays.
    pub const fn forget_cpu_memory() -> [u32; 5] {
        [inc(MEM_OP_A, 4), 0, 0, 0, FORGET_CPU_MEMORY]
    }

    /// Words between a batch and its release: what it wrote to CPU memory leaves the L2
    /// cache before the program is told that the batch is done.
    pub const fn write_back() -> [u32; 7] {
        [inc(WFI, 1), EVERYTHING, inc(MEM_OP_A, 4), 0, 0, 0, WRITE_BACK]
    }

    /// Words placed before a batch that waits for `point` at `va`.
    pub fn acquire(va: u64, point: u64) -> Option<[u32; 6]> {
        if va % 4 != 0 || va >> 40 != 0 { return None; }
        Some([
            inc(SEM_ADDR_LO, 3), va as u32, (va >> 32) as u32, point as u32,
            inc(SEM_EXECUTE, 1), EXECUTE_ACQUIRE,
        ])
    }

    /// GPFIFO entry for a program EXEC: Satin's main-level entry, with bit 31
    /// of ENTRY1 (SYNC_WAIT) set for no-prefetch as Nouveau's nv50_dma_push.
    pub fn exec_entry(va: u64, bytes: u32, no_prefetch: bool) -> Option<u64> {
        if bytes % 4 != 0 { return None; }
        let entry = sex_satin::push::try_gp_entry(va, bytes / 4)?;
        Some(entry | u64::from(no_prefetch) << 63)
    }

    /// The 64-bit point a 32-bit release word stands for, given the newest
    /// point sealed for that context (at most 2^31 - 1 points outstanding).
    pub fn extend(sealed: u64, word: u32) -> u64 {
        let behind = (sealed as u32).wrapping_sub(word);
        if behind >= 1 << 31 { sealed } else { sealed - u64::from(behind).min(sealed) }
    }
}

/// Page-granular helper for callers that validate before building records.
pub fn page_aligned(va: u64, bytes: u64) -> bool {
    bytes != 0 && va % PAGE == 0 && bytes % PAGE == 0
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    const RANGES: Ranges = Ranges { usable: (0x1_2000_0000, 1 << 38), replay: (1 << 38, 1 << 39), own: (1 << 46, 1 << 47) };
    const VA: u64 = 0x1_2000_0000;

    #[derive(Default)]
    struct FakeRings { rings: [Vec<Option<Op>>; MAX_CONTEXTS] }
    impl FakeRings {
        fn push(&mut self, slot: usize, op: Op) { self.rings[slot].push(Some(op)); }
        fn bad(&mut self, slot: usize) { self.rings[slot].push(None); }
    }
    impl Rings for FakeRings {
        fn tail(&self, slot: usize) -> u32 { self.rings[slot].len() as u32 }
        fn copy(&self, slot: usize, index: u32) -> Option<Op> { self.rings[slot][index as usize] }
    }

    #[derive(Default)]
    struct FakeGpu { log: Vec<(usize, &'static str, u64)>, done: [u64; MAX_CONTEXTS], fail_exec: bool, room: Option<usize>, begins: Vec<usize> }
    impl Gpu for FakeGpu {
        fn has_room(&mut self) -> bool {
            match &mut self.room {
                None => true,
                Some(0) => false,
                Some(left) => { *left -= 1; true }
            }
        }
        fn begin(&mut self) -> Result<(), ()> { self.begins.push(self.log.len()); Ok(()) }
        fn exec(&mut self, s: usize, va: u64, _: u32, _: bool) -> Result<(), ()> {
            if self.fail_exec { return Err(()); }
            self.log.push((s, "exec", va)); Ok(())
        }
        fn acquire(&mut self, s: usize, w: usize, p: u64) -> Result<(), ()> { self.log.push((s, "acquire", (w as u64) << 32 | p)); Ok(()) }
        fn release(&mut self, s: usize, p: u64) -> Result<(), ()> { self.log.push((s, "release", p)); Ok(()) }
        fn release_now(&mut self, s: usize, p: u64) -> Result<(), ()> { self.done[s] = p; self.log.push((s, "release_now", p)); Ok(()) }
        fn completed(&self, s: usize) -> u64 { self.done[s] }
        fn object_bytes(&self, o: u64) -> Option<u64> { (o == 7).then_some(0x10000) }
        fn bind(&mut self, va: u64, _: u64, _: u64, _: u64, _: u32) -> Result<(), ()> { self.log.push((9, "bind", va)); Ok(()) }
        fn unbind(&mut self, va: u64, _: u64) -> Result<(), ()> { self.log.push((9, "unbind", va)); Ok(()) }
        fn sparse(&mut self, va: u64, _: u64, _: bool) -> Result<(), ()> { self.log.push((9, "sparse", va)); Ok(()) }
    }

    fn exec() -> Op { Op::Exec { va: VA, bytes: 64, no_prefetch: false } }

    #[test]
    fn only_whole_batches_run_and_points_rise_by_one() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let a = q.create(11, 0x15).unwrap();
        r.push(a, exec());
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(0));
        r.push(a, Op::Seal { point: 1 });
        r.push(a, exec());
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(2));
        assert_eq!(g.log, [(a, "exec", VA), (a, "release", 1)]);
        assert_eq!((q.head(a), q.sealed(a)), (Some(2), Some(1)));
        r.push(a, Op::Seal { point: 3 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));
    }

    #[test]
    fn a_full_ring_without_a_seal_runs_as_a_partial_batch() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let a = q.create(11, 0x15).unwrap();
        for _ in 0..RECORDS - 1 { r.push(a, exec()); }
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(0));
        r.push(a, exec());
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(RECORDS as u32));
        assert_eq!((q.head(a), q.sealed(a)), (Some(RECORDS as u32), Some(0)));
        assert!(!g.log.iter().any(|e| e.1 == "release"));
        r.push(a, exec());
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(2));
        assert_eq!(g.log.len(), RECORDS + 2);
        assert_eq!(g.log[RECORDS + 1], (a, "release", 1));
        assert_eq!(q.sealed(a), Some(1));
        // The service's own words go before the whole batch, never between its parts.
        r.push(a, exec());
        r.push(a, Op::Seal { point: 2 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(2));
        assert_eq!(g.begins, [0, RECORDS + 2]);
    }

    #[test]
    fn a_full_channel_parks_the_batch_and_nobody_gets_in_between() {
        let (mut q, mut r) = (Queues::new(RANGES), FakeRings::default());
        let mut g = FakeGpu { room: Some(2), ..Default::default() };
        let (a, b, bind) = (q.create(11, 0x15).unwrap(), q.create(12, 1).unwrap(), q.create(13, ENGINE_BIND).unwrap());
        for _ in 0..3 { r.push(a, exec()); }
        r.push(a, Op::Seal { point: 1 });
        r.push(b, exec());
        r.push(b, Op::Seal { point: 1 });
        r.push(bind, Op::Bind { va: VA, object: 7, offset: 0, bytes: 0x1000, kind: 0 });
        r.push(bind, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Parked);
        assert_eq!((q.midway(), q.is_parked(a), q.sealed(a)), (Some(a), true, Some(0)));
        // b's work stays in its ring; page-table work goes on.
        g.room = None;
        assert_eq!(q.drain(b, &r, &mut g), Drain::Parked);
        assert_eq!(q.head(b), Some(0));
        assert_eq!(q.drain(bind, &r, &mut g), Drain::Consumed(2));
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(0));
        assert_eq!((q.midway(), q.sealed(a)), (None, Some(1)));
        assert_eq!(q.drain(b, &r, &mut g), Drain::Consumed(2));
        let ran: Vec<_> = g.log.iter().filter(|e| e.0 != bind && e.0 != 9).map(|e| (e.0, e.1)).collect();
        assert_eq!(ran, [(a, "exec"), (a, "exec"), (a, "exec"), (a, "release"), (b, "exec"), (b, "release")]);
        assert_eq!(g.begins.len(), 2);
    }

    #[test]
    fn a_wait_on_a_parked_batch_parks_and_giving_up_frees_the_channel() {
        let (mut q, mut r) = (Queues::new(RANGES), FakeRings::default());
        let mut g = FakeGpu { room: Some(1), ..Default::default() };
        let (a, b) = (q.create(11, 0x15).unwrap(), q.create(12, 1).unwrap());
        r.push(b, exec());
        r.push(b, exec());
        r.push(b, Op::Seal { point: 1 });
        r.push(a, Op::Wait { context: 12, point: 1 });
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(b, &r, &mut g), Drain::Parked);
        assert_eq!(q.drain(a, &r, &mut g), Drain::Parked);
        assert_eq!((q.lost(a), q.lost(b)), (Some(0), Some(0)));
        q.give_up(b);
        assert_eq!((q.lost(b), q.midway()), (Some(LOST_FAULT), None));
        q.destroy(b);
    }

    #[test]
    fn own_addresses_are_bound_but_never_run() {
        let own = 0x4053_b33b_e000;
        let bind = |va| Op::Bind { va, object: 7, offset: 0, bytes: 0x1000, kind: 0 };
        for (op, engines, ok) in [
            (bind(own), ENGINE_BIND, true),
            (Op::Unbind { va: own, bytes: 0x1000 }, ENGINE_BIND, true),
            (bind((1 << 46) - 0x1000), ENGINE_BIND, false),
            (Op::Bind { va: (1 << 47) - 0x1000, object: 7, offset: 0, bytes: 0x2000, kind: 0 }, ENGINE_BIND, false),
            (Op::Sparse { va: own, bytes: 0x1000, on: true }, ENGINE_BIND, false),
            (Op::Exec { va: own, bytes: 64, no_prefetch: false }, 1, false),
        ] {
            let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
            let a = q.create(11, engines).unwrap();
            r.push(a, op);
            r.push(a, Op::Seal { point: 1 });
            assert_eq!(q.drain(a, &r, &mut g), if ok { Drain::Consumed(2) } else { Drain::Lost(LOST_RECORD) });
        }
    }

    #[test]
    fn wait_drains_the_other_ring_and_refuses_an_unsealed_point() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let (a, b) = (q.create(11, 0x15).unwrap(), q.create(12, 1).unwrap());
        r.push(b, exec());
        r.push(b, Op::Seal { point: 1 });
        r.push(a, Op::Wait { context: 12, point: 1 });
        r.push(a, exec());
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(3));
        assert_eq!(g.log[..3], [(b, "exec", VA), (b, "release", 1), (a, "acquire", (b as u64) << 32 | 1)]);
        assert_eq!(q.head(b), Some(2));
        r.push(a, Op::Wait { context: 12, point: 2 });
        r.push(a, Op::Seal { point: 2 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));
        assert_eq!(q.lost(b), Some(0));
    }

    #[test]
    fn wait_cycles_and_self_waits_are_refused() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let (a, b) = (q.create(11, 0x15).unwrap(), q.create(12, 1).unwrap());
        r.push(a, Op::Wait { context: 12, point: 1 });
        r.push(a, Op::Seal { point: 1 });
        r.push(b, Op::Wait { context: 11, point: 1 });
        r.push(b, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));
        let c = q.create(13, 1).unwrap();
        r.push(c, Op::Wait { context: 13, point: 1 });
        r.push(c, Op::Seal { point: 1 });
        assert_eq!(q.drain(c, &r, &mut g), Drain::Lost(LOST_RECORD));
    }

    #[test]
    fn bind_context_parks_on_wait_and_checks_objects_and_ranges() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let (a, k) = (q.create(11, 0x15).unwrap(), q.create(14, ENGINE_BIND).unwrap());
        r.push(a, exec());
        r.push(a, Op::Seal { point: 1 });
        r.push(k, Op::Wait { context: 11, point: 1 });
        r.push(k, Op::Bind { va: VA, object: 7, offset: 0, bytes: 0x10000, kind: 0 });
        r.push(k, Op::Seal { point: 1 });
        assert_eq!(q.drain(k, &r, &mut g), Drain::Parked);
        assert_eq!(q.head(k), Some(3));
        assert!(!g.log.iter().any(|e| e.1 == "bind"));
        g.done[a] = 1;
        assert_eq!(q.drain(k, &r, &mut g), Drain::Consumed(0));
        assert_eq!(g.log[g.log.len() - 2..], [(9, "bind", VA), (k, "release_now", 1)]);
        for bad in [
            Op::Bind { va: VA, object: 8, offset: 0, bytes: 0x1000, kind: 0 },
            Op::Bind { va: VA, object: 7, offset: 0x1000, bytes: 0x10000, kind: 0 },
            Op::Bind { va: 0x1000, object: 7, offset: 0, bytes: 0x1000, kind: 0 },
            Op::Unbind { va: (1 << 39) - 0x1000, bytes: 0x2000 },
        ] {
            let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
            let k = q.create(14, ENGINE_BIND).unwrap();
            r.push(k, bad);
            r.push(k, Op::Seal { point: 1 });
            assert_eq!(q.drain(k, &r, &mut g), Drain::Lost(LOST_RECORD), "{bad:?}");
        }
    }

    #[test]
    fn engines_records_and_faults_are_policed() {
        let mut q = Queues::new(RANGES);
        assert_eq!(q.create(1, 0), None);
        assert_eq!(q.create(1, 64), None);
        assert_eq!(q.create(1, ENGINE_BIND | ENGINE_COPY), None);
        assert_eq!(q.create(0, 1), None);
        let a = q.create(1, 1).unwrap();
        assert_eq!(q.create(1, 1), None);
        let (mut r, mut g) = (FakeRings::default(), FakeGpu::default());
        r.push(a, Op::Bind { va: VA, object: 7, offset: 0, bytes: 0x1000, kind: 0 });
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));

        let mut q = Queues::new(RANGES);
        let a = q.create(1, 0x15).unwrap();
        let mut r = FakeRings::default();
        r.bad(a);
        assert_eq!(q.drain(a, &r, &mut g), Drain::Consumed(0));
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));

        let mut q = Queues::new(RANGES);
        let a = q.create(1, 0x15).unwrap();
        let mut r = FakeRings::default();
        r.push(a, Op::Exec { va: 0x1000, bytes: 64, no_prefetch: false });
        r.push(a, Op::Seal { point: 1 });
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));

        let mut q = Queues::new(RANGES);
        let a = q.create(1, 0x15).unwrap();
        let mut r = FakeRings::default();
        r.push(a, exec());
        r.push(a, Op::Seal { point: 1 });
        let mut g = FakeGpu { fail_exec: true, ..FakeGpu::default() };
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_FAULT));
    }

    #[test]
    fn service_methods_match_nouveau_fence_words() {
        let va = 0x0100_0040;
        let r = push::release(va, 0x1_0000_0005).unwrap();
        assert_eq!(r, [0x2003_0017, 0x0100_0040, 0, 5, 0x2001_001b, 0x0010_0001,
                       0x2004_000a, 0, 0, 0, 0x2800_0000, 0x2001_0008, 0]);
        assert_eq!(push::acquire(va, 9).unwrap(), [0x2003_0017, 0x0100_0040, 0, 9, 0x2001_001b, 0x1003]);
        assert_eq!(push::forget_cpu_memory(), [0x2004_000a, 0, 0, 0, 0x7000_0000]);
        assert_eq!(push::write_back(), [0x2001_001e, 1, 0x2004_000a, 0, 0, 0, 0x8000_0000]);
        assert_eq!(push::release(va + 2, 1), None);
        assert_eq!(push::acquire(1 << 40, 1), None);
        assert_eq!(push::exec_entry(0x1_2000_0040, 64, true), Some(0x8000_4001_2000_0040));
        assert_eq!(push::exec_entry(0x1_2000_0040, 64, false), Some(0x0000_4001_2000_0040));
        assert_eq!(push::exec_entry(0x1_2000_0040, 6, false), None);
        assert_eq!(push::extend(0x1_0000_0005, 5), 0x1_0000_0005);
        assert_eq!(push::extend(0x1_0000_0002, 0xffff_fffe), 0xffff_fffe);
        assert_eq!(push::extend(7, 0), 0);
        assert_eq!(push::extend(7, 9), 7);
    }

    #[test]
    fn an_overfull_ring_loses_the_context() {
        let (mut q, mut r, mut g) = (Queues::new(RANGES), FakeRings::default(), FakeGpu::default());
        let a = q.create(1, 0x15).unwrap();
        for _ in 0..=RECORDS { r.push(a, exec()); }
        assert_eq!(q.drain(a, &r, &mut g), Drain::Lost(LOST_RECORD));
    }
}
