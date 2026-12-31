// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin for programs on the x17: one NVK v3 session of `sexgpu-nv` (PD 53) as a
//! [`sex_satin::device::Queue`], plus the GPU memory a program needs around it.
//!
//! - [`Gpu::open`]: the session, a compute context (dispatches) and a bind context
//!   (page-table changes), each with its ring and status page from the service.
//! - [`Gpu::sysmem`]: host memory the GPU reads and writes over PCIe. Page-aligned heap
//!   memory of this program, lent to the GPU driver (`dma_lend::offer_to`), pinned in
//!   16 MiB pieces (`MemPin`) and bound back to back from the next free GPU address.
//! - [`Gpu::vram`]: GDDR6 (`VramAlloc`, cleared by the service), bound the same way.
//!   The CPU cannot touch it: copy in and out with a dispatch.
//! - [`Gpu::exec`]: runs push words and waits for them.
//!
//! [`Queue`] wraps a [`Gpu`] for `sex_satin::device::Device`: it reaches every sysmem
//! region the session made, not only the device's own.
//!
//! The session lives as long as the program: the service drains, unbinds and takes
//! back everything when the program exits (it watches the owner).
#![no_std]
extern crate alloc;

use alloc::vec::Vec;
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{fence, AtomicU32, Ordering};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};

const _: () = {
    assert!(size_of::<AtomicU32>() == size_of::<u32>());
    assert!(align_of::<AtomicU32>() == align_of::<u32>());
    assert!(offset_of!(ring::Ring, tail) % align_of::<AtomicU32>() == 0);
    assert!(offset_of!(ring::Status, awake) % align_of::<AtomicU32>() == 0);
};

/// First GPU address handed out: the bottom of the v3 usable range.
pub const VA_START: u64 = 0x1_2000_0000;
const PAGE: u64 = 4096;
/// The RTX's largest page.
const LARGE: u64 = 2 << 20;
/// Pages one MemPin or VramAlloc takes (16 MiB).
const PIECE_PAGES: u64 = v3::PIN_MAX_PAGES;
/// How long one service reply may take (VRAM clears are the slow ones).
const CALL_MS: u64 = 5000;
/// How long a submit may run before it counts as lost.
const WAIT_ROUNDS: u32 = 200;
/// Short userspace spin window before falling back to a `WaitPoint` IPC (~2–5 µs on x17):
/// catches fast RTX 3070 dispatches without burning CPU on long shaders.
const FAST_SPIN_ITERS: u32 = 512;

/// Outcome of polling a context's shared status page without an IPC syscall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatusPoll {
    /// `status.completed >= p` observed (with `Acquire` ordering).
    Done,
    /// `status.lost != 0` observed.
    Lost,
    /// Still pending after the bounded spin window; caller must fall back to `WaitPoint`.
    Pending,
}

/// Polls the shared read-only status page for point `p` with up to `spin_iters`
/// `spin_loop()` retries before returning [`StatusPoll::Pending`].
///
/// # Safety
/// `status` must point to a readable `ring::Status` for the duration of the call.
unsafe fn poll_status_point(status: *const ring::Status, p: u64, spin_iters: u32) -> StatusPoll {
    poll_status_point_with(status, p, spin_iters, |_| core::hint::spin_loop())
}

/// Testable core of [`poll_status_point`]: invokes `on_spin(iter)` between polls.
///
/// # Safety
/// `status` must point to a readable `ring::Status` for the duration of the call.
unsafe fn poll_status_point_with<S>(
    status: *const ring::Status,
    p: u64,
    spin_iters: u32,
    mut on_spin: S,
) -> StatusPoll
where
    S: FnMut(u32),
{
    for i in 0..=spin_iters {
        if core::ptr::addr_of!((*status).lost).read_volatile() != 0 {
            return StatusPoll::Lost;
        }
        if core::ptr::addr_of!((*status).completed).read_volatile() >= p {
            fence(Ordering::Acquire);
            return StatusPoll::Done;
        }
        if i < spin_iters {
            on_spin(i);
        }
    }
    StatusPoll::Pending
}

/// Waits for `p` using a short userspace status-page spin first, falling back to
/// `wait_ipc` (`Call::WaitPoint`) only if still pending, and re-checking the status
/// page between `WAIT_AGAIN` rounds.
///
/// # Safety
/// `status` must point to a readable `ring::Status` for the duration of the call.
unsafe fn wait_with_fallback<F, S>(
    status: *const ring::Status,
    p: u64,
    spin_iters: u32,
    rounds: u32,
    mut on_spin: S,
    mut wait_ipc: F,
) -> Result<(), &'static str>
where
    S: FnMut(u32),
    F: FnMut() -> Result<u64, &'static str>,
{
    match poll_status_point_with(status, p, spin_iters, &mut on_spin) {
        StatusPoll::Done => return Ok(()),
        StatusPoll::Lost => return Err("lost"),
        StatusPoll::Pending => {}
    }
    let mut answer = Err("timeout");
    for _ in 0..rounds {
        answer = wait_ipc();
        match answer {
            Ok(v3::WAIT_DONE) => {
                fence(Ordering::Acquire);
                return Ok(());
            }
            Ok(v3::WAIT_AGAIN) => match poll_status_point(status, p, 0) {
                StatusPoll::Done => return Ok(()),
                StatusPoll::Lost => return Err("lost"),
                StatusPoll::Pending => {}
            },
            _ => break,
        }
    }
    let lost = core::ptr::addr_of!((*status).lost).read_volatile();
    match answer {
        Ok(v3::WAIT_DONE) => {
            fence(Ordering::Acquire);
            Ok(())
        }
        _ if lost != 0 => Err("lost"),
        Ok(_) => Err("not_completed"),
        Err(e) => Err(e),
    }
}

/// Writes `records` followed by an `OP_SEAL` for `point` into `ring` and publishes
/// `ring.tail` with `Ordering::Release` using wrapping `u32` arithmetic (matching
/// `ServiceRings::copy` on wraparound).
///
/// Must be paired with [`dekker_needs_kick`] / [`submit_with_dekker_kick`]
/// (`fence(Ordering::SeqCst)` + `Status.awake.load(Ordering::SeqCst)`) before
/// omitting `Call::Kick`.
///
/// # Safety
/// `ring` and `status` must point to valid, aligned shared ring/status pages; caller
/// must be the sole producer of `ring`.
unsafe fn push_sealed_records(
    ring: *mut ring::Ring,
    status: *const ring::Status,
    records: &[ring::Record],
    point: u64,
) -> Result<(), &'static str> {
    const _: () = assert!(ring::RECORDS <= 64);
    let tail_atom = AtomicU32::from_ptr(&raw mut (*ring).tail);
    let tail = tail_atom.load(Ordering::Relaxed);
    let head = (&raw const (*status).head).read_volatile();
    fence(Ordering::Acquire);
    let used = tail.wrapping_sub(head) as usize;
    let Some(count) = records.len().checked_add(1) else {
        return Err("ring_full");
    };
    if used.saturating_add(count) > ring::RECORDS {
        return Err("ring_full");
    }
    let new_tail = tail.wrapping_add(count as u32);
    // `ring::RECORDS` (63) does not divide `2^32` (`2^32 % 63 == 4`), so indices
    // `0xffff_fffc..=0xffff_ffff` alias slots `0..=3` across `u32::MAX -> 0`.
    // On the rare wrap-crossing cold path, reject any write that would collide with an
    // unconsumed slot in `[head, tail)` or self-clobber an earlier slot in this batch.
    if tail < head || new_tail < tail {
        let mut occupied = 0u64;
        for j in 0..used {
            let slot = head.wrapping_add(j as u32) as usize % ring::RECORDS;
            occupied |= 1u64 << slot;
        }
        for i in 0..count {
            let slot = tail.wrapping_add(i as u32) as usize % ring::RECORDS;
            if (occupied & (1u64 << slot)) != 0 {
                return Err("ring_full");
            }
            occupied |= 1u64 << slot;
        }
    }
    let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
    for (i, r) in records.iter().chain(core::iter::once(&seal)).enumerate() {
        let slot = tail.wrapping_add(i as u32) as usize % ring::RECORDS;
        (&raw mut (*ring).records[slot]).write_volatile(*r);
    }
    tail_atom.store(new_tail, Ordering::Release);
    Ok(())
}

/// Producer side of the two-sided `SeqCst` Dekker `Status.awake` handshake.
///
/// Must be called immediately after [`push_sealed_records`] publishes `Ring.tail`
/// with `Ordering::Release`. Issues `fence(Ordering::SeqCst)` so the prior `Ring.tail`
/// store cannot be reordered after the `Status.awake` load on x86_64 (where a
/// `Release` store emits no store-load barrier), then atomically loads `Status.awake`
/// with `Ordering::SeqCst` through a read-only `&AtomicU32` reference.
///
/// Returns `true` iff `awake == 0` and the caller must send `Call::Kick`.
/// Services that leave `Status.awake == 0` always trigger `Call::Kick` unchanged.
///
/// # Safety
/// `status` must point to a valid, aligned, readable `ring::Status` for the call.
#[inline]
unsafe fn dekker_needs_kick(status: *const ring::Status) -> bool {
    fence(Ordering::SeqCst);
    // `Status.awake` is 4-byte aligned (asserted above) and `AtomicU32` matches `u32`
    // layout; using `*const AtomicU32` avoids fabricating a `*mut u32` into the
    // service's read-only status mapping.
    let awake = &*(&raw const (*status).awake as *const AtomicU32);
    awake.load(Ordering::SeqCst) == 0
}

/// Pushes `records` sealed with `next_point` onto `ring`, executes the two-sided
/// `SeqCst` Dekker `Status.awake` check, and calls `kick_fn` iff the context is not
/// lost and `awake == 0`.
///
/// Checks `status.lost != 0` before pushing and on the cold `awake == 0` path before
/// calling `kick_fn` (and normalizes a `kick_fn` error to `Err("lost")` if
/// `status.lost != 0`).
///
/// # Safety
/// `ring` and `status` must point to valid, aligned shared ring/status pages; the
/// caller must be the sole producer of `ring`.
unsafe fn submit_with_dekker_kick<K>(
    ring: *mut ring::Ring,
    status: *const ring::Status,
    records: &[ring::Record],
    next_point: u64,
    mut kick_fn: K,
) -> Result<(), &'static str>
where
    K: FnMut() -> Result<(), &'static str>,
{
    if (&raw const (*status).lost).read_volatile() != 0 {
        return Err("lost");
    }
    push_sealed_records(ring, status, records, next_point)?;
    if dekker_needs_kick(status) {
        if (&raw const (*status).lost).read_volatile() != 0 {
            return Err("lost");
        }
        if let Err(e) = kick_fn() {
            if (&raw const (*status).lost).read_volatile() != 0 {
                return Err("lost");
            }
            return Err(e);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// CPU address, or 0 for VRAM.
    pub cpu: u64,
    /// GPU address.
    pub va: u64,
    pub bytes: u64,
}

impl Region {
    pub fn contains(&self, va: u64, bytes: u64) -> bool {
        va >= self.va && va.checked_add(bytes).is_some_and(|e| e <= self.va + self.bytes)
    }
}

struct Context {
    token: u64,
    ring: *mut ring::Ring,
    status: *const ring::Status,
    point: u64,
}

pub struct Gpu {
    epoch: u64,
    compute: Context,
    bind: Context,
    next_va: u64,
    sysmem: Vec<Region>,
    pieces: usize,
}

/// A program's shared inbox, for programs whose other tasks also wait on it (a
/// network server: `sex_app::mailbox`). `take` hands back a kept message `wanted`
/// accepts; `put` keeps one that belongs to another task.
#[derive(Clone, Copy)]
pub struct Inbox {
    pub take: fn(fn(&sex_pdx::PdxMessage) -> bool) -> Option<sex_pdx::PdxMessage>,
    pub put: fn(sex_pdx::PdxMessage),
}

static mut INBOX: Option<Inbox> = None;

/// Shares the inbox: the GPU's replies are looked for in the mailbox too, and what
/// else arrives while this program waits on the GPU goes there instead of being
/// dropped. Call once, before [`Gpu::open`] and before other tasks start.
pub fn share_inbox(inbox: Inbox) {
    // SAFETY: set once at start, before any other task reads it.
    unsafe { *core::ptr::addr_of_mut!(INBOX) = Some(inbox) }
}

fn inbox() -> Option<Inbox> {
    // SAFETY: only written by `share_inbox`, before other tasks start.
    unsafe { *core::ptr::addr_of!(INBOX) }
}

fn from_gpu(m: &sex_pdx::PdxMessage) -> bool {
    m.type_id == 1 && m.caller_pd == GPU_PD
}

/// One request and the service's one-word reply. Other inbox traffic that arrives
/// meanwhile goes to the shared inbox ([`share_inbox`]), or is dropped when there is
/// none, so a program without one should open the GPU before its own services.
fn call(c: v3::Call) -> Result<u64, &'static str> {
    let w = c.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(CALL_MS);
    let shared = inbox();
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
        .map_err(|_| "no_route")?;
    loop {
        if cur.is_none() {
            cur = shared.and_then(|b| (b.take)(from_gpu));
        }
        if let Some(m) = cur {
            if from_gpu(&m) {
                return match m.arg0 {
                    v if !v3::is_error(v) => Ok(v),
                    v3::BUSY => Err("busy"),
                    v3::STALE => Err("stale"),
                    v3::LOST => Err("lost"),
                    v3::DENIED => Err("denied"),
                    v3::UNSUPPORTED => Err("unsupported"),
                    _ => Err("invalid"),
                };
            }
            if let Some(b) = shared {
                (b.put)(m);
            }
        }
        if sex_pdx::get_ticks() > deadline {
            return Err("timeout");
        }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() {
            sex_pdx::sys_yield();
        }
    }
}

impl Context {
    fn create(epoch: u64, engines: u64) -> Result<Context, &'static str> {
        let token = call(v3::Call::CtxCreate { epoch, engines })?;
        let ring = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING })? as *mut ring::Ring;
        let status = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS })? as *const ring::Status;
        Ok(Context { token, ring, status, point: 0 })
    }

    /// Queues `records` and a seal, kicks, and waits for the seal's point.
    fn run(&mut self, records: &[ring::Record]) -> Result<(), &'static str> {
        let p = self.start(records)?;
        self.wait(p)
    }

    /// Queues `records` and a seal, kicks only if `Status.awake == 0` under the
    /// two-sided `SeqCst` Dekker handshake, and returns the seal's point.
    fn start(&mut self, records: &[ring::Record]) -> Result<u64, &'static str> {
        let next_point = self.point + 1;
        // SAFETY: the service lent this program the ring (read/write) and status (read)
        // pages; only this context writes the ring, and never over a record the service
        // has not consumed (`head`).
        let res = unsafe {
            submit_with_dekker_kick(self.ring, self.status, records, next_point, || {
                call(v3::Call::Kick { context: self.token }).map(|_| ())
            })
        };
        // Advance past the pushed seal even if Kick returns a transient error so points stay monotonic.
        if !matches!(res, Err("ring_full") | Err("lost")) {
            self.point = next_point;
        }
        res?;
        Ok(self.point)
    }

    /// Waits until the GPU has passed point `p`.
    fn wait(&mut self, p: u64) -> Result<(), &'static str> {
        // SAFETY: the status page the service lent this program.
        unsafe {
            wait_with_fallback(
                self.status,
                p,
                FAST_SPIN_ITERS,
                WAIT_ROUNDS,
                |_| core::hint::spin_loop(),
                || call(v3::Call::WaitPoint { context: self.token, point: p }),
            )
        }
    }
}

/// Gives the lane back when the program is done with the GPU, not only when its
/// window closes (x17 v604: a finished `zebra run` kept 2 GiB of VRAM until then, so
/// the next program fell back to the CPU). Close comes before the pinned memory
/// below is freed, so the GPU never sees freed pages.
impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = call(v3::Call::Close { epoch: self.epoch });
    }
}

impl Gpu {
    /// Opens a session (the first free program lane) with a compute and a bind context.
    pub fn open() -> Result<Gpu, &'static str> {
        let epoch = call(v3::Call::Open)?;
        let engines = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
        let compute = match Context::create(epoch, engines) {
            Err("unsupported") => Context::create(epoch, v3::ENGINE_COMPUTE)?,
            other => other?,
        };
        let bind = Context::create(epoch, v3::ENGINE_BIND)?;
        Ok(Gpu { epoch, compute, bind, next_va: VA_START, sysmem: Vec::new(), pieces: 0 })
    }

    /// Ends the session: the service takes everything back, a lost queue's lane too.
    pub fn close(self) -> Result<(), &'static str> {
        call(v3::Call::Close { epoch: self.epoch }).map(|_| ())
    }

    /// 16 MiB pieces (pins and VRAM allocations) the session holds.
    pub fn pieces(&self) -> usize {
        self.pieces
    }

    fn bind(&mut self, va: u64, object: u64, bytes: u64, kind: u32) -> Result<(), &'static str> {
        let r = ring::Record { op: ring::OP_BIND, flags: kind, w: [va, object, 0, bytes, 0, 0, 0] };
        self.bind.run(&[r])
    }

    /// `pages` of zeroed host memory the GPU can read and write, at the next free GPU
    /// address. The memory is this program's for good (it goes at exit).
    pub fn sysmem(&mut self, pages: u64) -> Result<Region, &'static str> {
        let bytes = pages.checked_mul(PAGE).ok_or("size")?;
        let layout = core::alloc::Layout::from_size_align(bytes as usize, PAGE as usize).map_err(|_| "size")?;
        // SAFETY: a non-zero layout; the memory is never freed (the GPU may hold it).
        let cpu = unsafe { alloc::alloc::alloc_zeroed(layout) } as u64;
        if cpu == 0 {
            return Err("memory");
        }
        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
        sex_pdx::dma_lend::offer_to(GPU_PD, cpu, bytes, access).map_err(|_| "offer")?;
        let va = self.next_va;
        let mut done = 0;
        while done < pages {
            let n = (pages - done).min(PIECE_PAGES);
            let object = call(v3::Call::MemPin { epoch: self.epoch, address: cpu + done * PAGE, pages: n })?;
            self.pieces += 1;
            self.bind(va + done * PAGE, object, n * PAGE, sex_satin::tiled::PTE_KIND)?;
            done += n;
        }
        self.next_va = (va + bytes + 0xffff) & !0xffff;
        let r = Region { cpu, va, bytes };
        self.sysmem.push(r);
        Ok(r)
    }

    /// `pages` of cleared VRAM at the next free GPU address (no CPU access). Good for
    /// textures too, and for `sex_satin::device::Device::add_local`.
    pub fn vram(&mut self, pages: u64) -> Result<Region, &'static str> {
        self.vram_as(pages, sex_satin::tiled::PTE_KIND)
    }

    /// The same for `sex_satin::device::Device::add_targets`: pictures drawn there are kept
    /// compressed. Needs a GPU service that maps VRAM in pages of 64 KiB and more.
    pub fn vram_for_targets(&mut self, pages: u64) -> Result<Region, &'static str> {
        self.vram_as(pages.next_multiple_of(sex_satin::tiled::COMPRESSED_PAGE / PAGE), sex_satin::tiled::COMPRESSED_KIND)
    }

    fn vram_as(&mut self, pages: u64, kind: u32) -> Result<Region, &'static str> {
        let bytes = pages.checked_mul(PAGE).ok_or("size")?;
        // The service lays large pages where the address and the memory are aligned alike.
        let va = self.next_va.next_multiple_of(LARGE);
        let mut done = 0;
        while done < pages {
            let n = (pages - done).min(PIECE_PAGES);
            let object = call(v3::Call::VramAlloc { epoch: self.epoch, pages: n })?;
            self.pieces += 1;
            self.bind(va + done * PAGE, object, n * PAGE, kind)?;
            done += n;
        }
        self.next_va = (va + bytes + 0xffff) & !0xffff;
        Ok(Region { cpu: 0, va, bytes })
    }

    /// Bytes of VRAM the session holds (the service's count).
    pub fn vram_used(&self) -> Result<u64, &'static str> {
        call(v3::Call::VramUsed { epoch: self.epoch })
    }

    /// Runs `words` push words at `va` on the compute context and waits for them.
    pub fn exec(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        let point = self.start(va, words)?;
        self.wait(point)
    }

    /// Starts `words` push words at `va` on the compute context; [`Gpu::wait`] takes the
    /// point it returns.
    pub fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        fence(Ordering::SeqCst);
        let r = ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, words as u64 * 4, 0, 0, 0, 0, 0] };
        self.compute.start(&[r])
    }

    /// Waits for the work [`Gpu::start`] gave `point` for.
    pub fn wait(&mut self, point: u64) -> Result<(), &'static str> {
        self.compute.wait(point)
    }

    /// The CPU address of `va..va + bytes`, when it lies in one sysmem region.
    pub fn cpu(&self, va: u64, bytes: u64) -> Option<*mut u32> {
        self.sysmem.iter().find(|r| r.contains(va, bytes)).map(|r| (r.cpu + (va - r.va)) as *mut u32)
    }
}

/// A [`Gpu`] as the queue of a `sex_satin::device::Device`.
pub struct Queue(pub Gpu);

impl sex_satin::device::Queue for Queue {
    fn write(&mut self, va: u64, words: &[u32]) {
        let at = self.0.cpu(va, words.len() as u64 * 4).expect("write outside sysmem");
        // SAFETY: inside one of this session's zeroed, pinned host regions, which `words`
        // is no part of. `exec` and `start` fence before the GPU is told to look.
        unsafe { core::ptr::copy_nonoverlapping(words.as_ptr(), at, words.len()) };
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        let at = self.0.cpu(va, out.len() as u64 * 4).expect("read outside sysmem");
        // SAFETY: as above.
        for (i, w) in out.iter_mut().enumerate() {
            *w = unsafe { at.add(i).read_volatile() };
        }
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.0.exec(va, words)
    }
    fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        self.0.start(va, words)
    }
    fn wait(&mut self, ticket: u64) -> Result<(), &'static str> {
        self.0.wait(ticket)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::UnsafeCell;

    fn status_with(completed: u64, lost: u32, head: u32) -> UnsafeCell<ring::Status> {
        UnsafeCell::new(ring::Status {
            magic: ring::MAGIC,
            version: ring::VERSION,
            epoch: 1,
            context: 1,
            head,
            awake: 0,
            completed,
            lost,
            reserved: ring::STATUS_LIVE,
            release_va: 0,
        })
    }

    fn zero_ring(tail: u32) -> UnsafeCell<ring::Ring> {
        UnsafeCell::new(ring::Ring {
            tail,
            reserved: [0; 15],
            records: [ring::Record { op: 0, flags: 0, w: [0; 7] }; ring::RECORDS],
        })
    }

    #[test]
    fn poll_already_completed_uses_zero_ipcs() {
        let status = status_with(7, 0, 0);
        let ptr = status.get() as *const ring::Status;
        assert_eq!(unsafe { poll_status_point(ptr, 7, FAST_SPIN_ITERS) }, StatusPoll::Done);
        assert_eq!(unsafe { poll_status_point(ptr, 5, FAST_SPIN_ITERS) }, StatusPoll::Done);

        let mut spins = 0u32;
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr,
                7,
                FAST_SPIN_ITERS,
                WAIT_ROUNDS,
                |_| spins += 1,
                || {
                    ipcs += 1;
                    Ok(v3::WAIT_DONE)
                },
            )
        };
        assert_eq!(res, Ok(()));
        assert_eq!(spins, 0);
        assert_eq!(ipcs, 0);
    }

    #[test]
    fn poll_completes_mid_spin_uses_zero_ipcs() {
        let status = status_with(3, 0, 0);
        let ptr = status.get();
        let mut spins = 0u32;
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr as *const ring::Status,
                4,
                32,
                WAIT_ROUNDS,
                |iter| {
                    spins += 1;
                    if iter == 5 {
                        core::ptr::addr_of_mut!((*ptr).completed).write_volatile(4);
                    }
                },
                || {
                    ipcs += 1;
                    Ok(v3::WAIT_DONE)
                },
            )
        };
        assert_eq!(res, Ok(()));
        assert_eq!(spins, 6);
        assert_eq!(ipcs, 0);
    }

    #[test]
    fn poll_lost_returns_err_with_zero_ipcs() {
        let status = status_with(0, ring::LOST_FAULT, 0);
        let ptr = status.get() as *const ring::Status;
        assert_eq!(unsafe { poll_status_point(ptr, 1, FAST_SPIN_ITERS) }, StatusPoll::Lost);

        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr,
                1,
                FAST_SPIN_ITERS,
                WAIT_ROUNDS,
                |_| {},
                || {
                    ipcs += 1;
                    Ok(v3::WAIT_DONE)
                },
            )
        };
        assert_eq!(res, Err("lost"));
        assert_eq!(ipcs, 0);
    }

    #[test]
    fn poll_pending_falls_back_and_rechecks_between_rounds() {
        // Completes on status page while WAIT_AGAIN returns -> finishes after 1 IPC.
        let status = status_with(0, 0, 0);
        let ptr = status.get();
        assert_eq!(unsafe { poll_status_point(ptr as *const ring::Status, 9, 4) }, StatusPoll::Pending);

        let mut spins = 0u32;
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr as *const ring::Status,
                9,
                4,
                10,
                |_| spins += 1,
                || {
                    ipcs += 1;
                    core::ptr::addr_of_mut!((*ptr).completed).write_volatile(9);
                    Ok(v3::WAIT_AGAIN)
                },
            )
        };
        assert_eq!(res, Ok(()));
        assert_eq!(spins, 4);
        assert_eq!(ipcs, 1);

        // Lost observed between WAIT_AGAIN rounds -> aborts without burning remaining rounds.
        let status = status_with(0, 0, 0);
        let ptr = status.get();
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr as *const ring::Status,
                9,
                2,
                10,
                |_| {},
                || {
                    ipcs += 1;
                    core::ptr::addr_of_mut!((*ptr).lost).write_volatile(ring::LOST_TIMEOUT);
                    Ok(v3::WAIT_AGAIN)
                },
            )
        };
        assert_eq!(res, Err("lost"));
        assert_eq!(ipcs, 1);

        // WAIT_AGAIN then WAIT_DONE -> Ok(()) after 2 IPCs.
        let status = status_with(0, 0, 0);
        let ptr = status.get() as *const ring::Status;
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr,
                9,
                2,
                10,
                |_| {},
                || {
                    ipcs += 1;
                    Ok(if ipcs == 1 { v3::WAIT_AGAIN } else { v3::WAIT_DONE })
                },
            )
        };
        assert_eq!(res, Ok(()));
        assert_eq!(ipcs, 2);

        // Exhausted WAIT_AGAIN rounds with lost == 0 -> Err("not_completed").
        let mut ipcs = 0u32;
        let res = unsafe {
            wait_with_fallback(
                ptr,
                9,
                2,
                3,
                |_| {},
                || {
                    ipcs += 1;
                    Ok(v3::WAIT_AGAIN)
                },
            )
        };
        assert_eq!(res, Err("not_completed"));
        assert_eq!(ipcs, 3);
    }

    #[test]
    fn push_sealed_records_wraps_u32_tail_cleanly() {
        let start = u32::MAX - 1;
        let ring_cell = zero_ring(start);
        let status_cell = status_with(0, 0, start);
        let r0 = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1_2000_0000, 16, 0, 0, 0, 0, 0] };
        let r1 = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1_2000_1000, 32, 0, 0, 0, 0, 0] };
        let r2 = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1_2000_2000, 64, 0, 0, 0, 0, 0] };
        let seal42 = ring::Record { op: ring::OP_SEAL, flags: 0, w: [42, 0, 0, 0, 0, 0, 0] };

        // Push 1: indices [0xffff_fffe, 0xffff_ffff, 0] -> slots [2, 3, 0], tail -> 1.
        let res = unsafe {
            push_sealed_records(ring_cell.get(), status_cell.get() as *const ring::Status, &[r0, r1], 42)
        };
        assert_eq!(res, Ok(()));
        {
            let ring_ref = unsafe { &*ring_cell.get() };
            assert_eq!(ring_ref.tail, 1);
            assert_eq!(ring_ref.records[2], r0);
            assert_eq!(ring_ref.records[3], r1);
            assert_eq!(ring_ref.records[0], seal42);
        }

        // Push 2 while head is still u32::MAX - 1: writing indices [1, 2] would alias
        // unconsumed slot 2 (`0xffff_fffe % 63 == 2`), so it must fail without clobbering.
        let collide = unsafe {
            push_sealed_records(ring_cell.get(), status_cell.get() as *const ring::Status, &[r2], 43)
        };
        assert_eq!(collide, Err("ring_full"));
        {
            let ring_ref = unsafe { &*ring_cell.get() };
            assert_eq!(ring_ref.tail, 1);
            assert_eq!(ring_ref.records[2], r0);
            assert_eq!(ring_ref.records[3], r1);
            assert_eq!(ring_ref.records[0], seal42);
        }

        // Once head advances past u32::MAX to 1, [2, 3, 0] are consumed and Push 2 succeeds.
        unsafe { core::ptr::addr_of_mut!((*status_cell.get()).head).write_volatile(1) };
        let ok = unsafe {
            push_sealed_records(ring_cell.get(), status_cell.get() as *const ring::Status, &[r2], 43)
        };
        assert_eq!(ok, Ok(()));
        {
            let ring_ref = unsafe { &*ring_cell.get() };
            assert_eq!(ring_ref.tail, 3);
            assert_eq!(ring_ref.records[1], r2);
            assert_eq!(ring_ref.records[2], ring::Record { op: ring::OP_SEAL, flags: 0, w: [43, 0, 0, 0, 0, 0, 0] });
        }

        // Single batch of >= 5 records crossing 0xffff_fffc -> 0 self-clobbers slot 0
        // (`0xffff_fffc % 63 == 0` and `0 % 63 == 0`) and must be rejected cleanly.
        let wrap_cell = zero_ring(0xffff_fffc);
        let wrap_status = status_with(0, 0, 0xffff_fffc);
        let self_clobber = unsafe {
            push_sealed_records(wrap_cell.get(), wrap_status.get() as *const ring::Status, &[r0; 4], 99)
        };
        assert_eq!(self_clobber, Err("ring_full"));
        assert_eq!(unsafe { (*wrap_cell.get()).tail }, 0xffff_fffc);

        // A 4-record batch at 0xffff_fffc..=0xffff_ffff touches distinct slots [0, 1, 2, 3].
        let four = unsafe {
            push_sealed_records(wrap_cell.get(), wrap_status.get() as *const ring::Status, &[r0; 3], 100)
        };
        assert_eq!(four, Ok(()));
        assert_eq!(unsafe { (*wrap_cell.get()).tail }, 0);
        // Next record at index 0 aliases unconsumed slot 0 until head advances past 0xffff_fffc.
        let blocked = unsafe {
            push_sealed_records(wrap_cell.get(), wrap_status.get() as *const ring::Status, &[], 101)
        };
        assert_eq!(blocked, Err("ring_full"));
        unsafe { core::ptr::addr_of_mut!((*wrap_status.get()).head).write_volatile(0xffff_fffd) };
        let unblocked = unsafe {
            push_sealed_records(wrap_cell.get(), wrap_status.get() as *const ring::Status, &[], 101)
        };
        assert_eq!(unblocked, Ok(()));
        assert_eq!(unsafe { (*wrap_cell.get()).tail }, 1);
    }

    #[test]
    fn dekker_needs_kick_reads_awake_atomically() {
        let status_cell = status_with(0, 0, 0);
        let status_ptr = status_cell.get() as *const ring::Status;
        let awake = unsafe { AtomicU32::from_ptr(&raw mut (*status_cell.get()).awake) };

        awake.store(0, Ordering::SeqCst);
        assert!(unsafe { dekker_needs_kick(status_ptr) });

        awake.store(1, Ordering::SeqCst);
        assert!(!unsafe { dekker_needs_kick(status_ptr) });

        awake.store(u32::MAX, Ordering::SeqCst);
        assert!(!unsafe { dekker_needs_kick(status_ptr) });
    }

    #[test]
    fn submit_with_dekker_kick_skips_when_awake_and_kicks_on_sleep() {
        let ring_cell = zero_ring(0);
        let status_cell = status_with(0, 0, 0);
        let status_ptr = status_cell.get() as *const ring::Status;
        let awake = unsafe { AtomicU32::from_ptr(&raw mut (*status_cell.get()).awake) };
        let r0 = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1_2000_0000, 16, 0, 0, 0, 0, 0] };
        let r1 = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1_2000_1000, 32, 0, 0, 0, 0, 0] };

        // awake == 0 -> kicks exactly once (1 IPC), tail advances by 2.
        awake.store(0, Ordering::SeqCst);
        let mut kicks = 0u32;
        let res = unsafe {
            submit_with_dekker_kick(ring_cell.get(), status_ptr, &[r0], 1, || {
                kicks += 1;
                Ok(())
            })
        };
        assert_eq!(res, Ok(()));
        assert_eq!(kicks, 1);
        assert_eq!(unsafe { (*ring_cell.get()).tail }, 2);
        assert_eq!(unsafe { (*ring_cell.get()).records[0] }, r0);
        assert_eq!(
            unsafe { (*ring_cell.get()).records[1] },
            ring::Record { op: ring::OP_SEAL, flags: 0, w: [1, 0, 0, 0, 0, 0, 0] }
        );

        // awake == 1 -> 0 kicks (0 IPCs!), tail advances and records are visible.
        awake.store(1, Ordering::SeqCst);
        let res = unsafe {
            submit_with_dekker_kick(ring_cell.get(), status_ptr, &[r1], 2, || {
                kicks += 1;
                Ok(())
            })
        };
        assert_eq!(res, Ok(()));
        assert_eq!(kicks, 1);
        assert_eq!(unsafe { (*ring_cell.get()).tail }, 4);
        assert_eq!(unsafe { (*ring_cell.get()).records[2] }, r1);
        assert_eq!(
            unsafe { (*ring_cell.get()).records[3] },
            ring::Record { op: ring::OP_SEAL, flags: 0, w: [2, 0, 0, 0, 0, 0, 0] }
        );

        // awake == 1 -> 0 transition -> next submit kicks exactly once again.
        awake.store(0, Ordering::SeqCst);
        let res = unsafe {
            submit_with_dekker_kick(ring_cell.get(), status_ptr, &[], 3, || {
                kicks += 1;
                Ok(())
            })
        };
        assert_eq!(res, Ok(()));
        assert_eq!(kicks, 2);
        assert_eq!(unsafe { (*ring_cell.get()).tail }, 5);
        assert_eq!(
            unsafe { (*ring_cell.get()).records[4] },
            ring::Record { op: ring::OP_SEAL, flags: 0, w: [3, 0, 0, 0, 0, 0, 0] }
        );
    }

    #[test]
    fn submit_with_dekker_kick_handles_lost_and_ring_full() {
        let ring_cell = zero_ring(0);
        let status_cell = status_with(0, ring::LOST_FAULT, 0);
        let status_ptr = status_cell.get() as *const ring::Status;
        let mut kicks = 0u32;

        // Already lost -> Err("lost"), ring tail untouched, 0 kicks.
        let res = unsafe {
            submit_with_dekker_kick(ring_cell.get(), status_ptr, &[], 1, || {
                kicks += 1;
                Ok(())
            })
        };
        assert_eq!(res, Err("lost"));
        assert_eq!(kicks, 0);
        assert_eq!(unsafe { (*ring_cell.get()).tail }, 0);

        // Full ring -> Err("ring_full"), 0 kicks, tail untouched.
        let full_ring = zero_ring(ring::RECORDS as u32);
        let live_status = status_with(0, 0, 0);
        let res = unsafe {
            submit_with_dekker_kick(
                full_ring.get(),
                live_status.get() as *const ring::Status,
                &[],
                1,
                || {
                    kicks += 1;
                    Ok(())
                },
            )
        };
        assert_eq!(res, Err("ring_full"));
        assert_eq!(kicks, 0);
        assert_eq!(unsafe { (*full_ring.get()).tail }, ring::RECORDS as u32);

        // Kick error while lost becomes nonzero normalizes to Err("lost").
        let race_ring = zero_ring(0);
        let race_status = status_with(0, 0, 0);
        let race_ptr = race_status.get();
        let res = unsafe {
            submit_with_dekker_kick(race_ring.get(), race_ptr as *const ring::Status, &[], 1, || {
                (&raw mut (*race_ptr).lost).write_volatile(ring::LOST_EPOCH);
                Err("timeout")
            })
        };
        assert_eq!(res, Err("lost"));
    }

    #[test]
    fn dekker_two_thread_stress_zero_lost_wakeups() {
        extern crate std;
        use std::sync::{Arc, Barrier, Condvar, Mutex};
        use std::thread;
        use std::time::Duration;

        struct Shared {
            ring: UnsafeCell<ring::Ring>,
            status: UnsafeCell<ring::Status>,
            wake_lock: Mutex<bool>,
            wake_cv: Condvar,
            ready: Barrier,
        }
        // SAFETY: SPSC NVK v3 contract — producer writes ring records/tail (Release) and reads
        // status head/awake (volatile/SeqCst); consumer writes status head/awake (volatile/SeqCst)
        // and reads ring records/tail (volatile/SeqCst).
        unsafe impl Sync for Shared {}

        let shared = Arc::new(Shared {
            ring: zero_ring(0),
            status: status_with(0, 0, 0),
            wake_lock: Mutex::new(false),
            wake_cv: Condvar::new(),
            ready: Barrier::new(2),
        });

        const SUBMITS: u64 = 20_000;
        let producer_shared = Arc::clone(&shared);
        let producer = thread::spawn(move || -> u64 {
            let ring_ptr = producer_shared.ring.get();
            let status_ptr = producer_shared.status.get() as *const ring::Status;
            producer_shared.ready.wait();
            let mut kicks = 0u64;
            for point in 1..=SUBMITS {
                let rec = ring::Record {
                    op: ring::OP_EXEC,
                    flags: 0,
                    w: [0x1_2000_0000 + point * 4, 4, 0, 0, 0, 0, 0],
                };
                loop {
                    let res = unsafe {
                        submit_with_dekker_kick(ring_ptr, status_ptr, &[rec], point, || {
                            kicks += 1;
                            let mut guard = producer_shared.wake_lock.lock().unwrap();
                            *guard = true;
                            producer_shared.wake_cv.notify_one();
                            Ok(())
                        })
                    };
                    match res {
                        Ok(()) => break,
                        Err("ring_full") => thread::yield_now(),
                        Err(e) => panic!("unexpected submit error: {e}"),
                    }
                }
            }
            kicks
        });

        // Consumer mirrors servers/sexgpu-nv/src/nvk_v3_fixture/dekker.rs exactly.
        let ring_ptr = shared.ring.get();
        let status_ptr = shared.status.get();
        let tail_atom = unsafe { &*(&raw const (*ring_ptr).tail as *const AtomicU32) };
        let awake_atom = unsafe { AtomicU32::from_ptr(&raw mut (*status_ptr).awake) };
        let mut head = 0u32;
        let mut seen_points = 0u64;

        awake_atom.store(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        shared.ready.wait();

        while seen_points < SUBMITS {
            let tail = tail_atom.load(Ordering::SeqCst);
            if tail != head {
                let count = tail.wrapping_sub(head);
                assert_eq!(count % 2, 0, "expected EXEC+SEAL pairs, got {count} records");
                for i in 0..(count / 2) {
                    let exec_slot = head.wrapping_add(i * 2) as usize % ring::RECORDS;
                    let seal_slot = head.wrapping_add(i * 2 + 1) as usize % ring::RECORDS;
                    let exec = unsafe { (&raw const (*ring_ptr).records[exec_slot]).read_volatile() };
                    let seal = unsafe { (&raw const (*ring_ptr).records[seal_slot]).read_volatile() };
                    let expected = seen_points + 1;
                    assert_eq!(exec.op, ring::OP_EXEC);
                    assert_eq!(exec.w[0], 0x1_2000_0000 + expected * 4);
                    assert_eq!(seal.op, ring::OP_SEAL);
                    assert_eq!(seal.w[0], expected);
                    seen_points = expected;
                }
                head = tail;
                unsafe { (&raw mut (*status_ptr).head).write_volatile(head) };
                continue;
            }

            // Two-sided SeqCst Dekker sleep handshake: awake = 0 -> fence(SeqCst) -> re-read tail.
            awake_atom.store(0, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            if tail_atom.load(Ordering::SeqCst) != head {
                awake_atom.store(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                continue;
            }

            let mut guard = shared.wake_lock.lock().unwrap();
            while !*guard {
                let (next, timeout) =
                    shared.wake_cv.wait_timeout(guard, Duration::from_secs(10)).unwrap();
                assert!(
                    !timeout.timed_out(),
                    "lost wakeup detected at seen_points={seen_points}/{SUBMITS}, head={head}"
                );
                guard = next;
            }
            *guard = false;
            drop(guard);

            awake_atom.store(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
        }

        let kicks = producer.join().unwrap();
        assert_eq!(seen_points, SUBMITS);
        assert!(
            kicks < SUBMITS,
            "expected kick coalescing while consumer awake (kicks={kicks}, submits={SUBMITS})"
        );
    }
}
