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
use core::sync::atomic::{fence, Ordering};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};

/// First GPU address handed out: the bottom of the v3 usable range.
pub const VA_START: u64 = 0x1_2000_0000;
const PAGE: u64 = 4096;
/// Pages one MemPin or VramAlloc takes (16 MiB).
const PIECE_PAGES: u64 = v3::PIN_MAX_PAGES;
/// How long one service reply may take (VRAM clears are the slow ones).
const CALL_MS: u64 = 5000;
/// How long a submit may run before it counts as lost.
const WAIT_ROUNDS: u32 = 200;
/// The longest a submit is watched before the service is asked to wait for it.
const POLL_MS: u64 = 5_000;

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

#[derive(Clone, Copy)]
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
    /// Until then it calls `poll`, which returns true once there is nothing left to see.
    fn run(&mut self, records: &[ring::Record], poll: &mut dyn FnMut() -> bool) -> Result<(), &'static str> {
        self.point += 1;
        let p = self.point;
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [p, 0, 0, 0, 0, 0, 0] };
        // SAFETY: the service lent this program the ring (read/write) and status (read)
        // pages; only this context writes the ring, and it waits for each seal, so the
        // ring never holds more than one submit.
        unsafe {
            let tail = core::ptr::addr_of!((*self.ring).tail).read_volatile();
            for (i, r) in records.iter().chain(core::iter::once(&seal)).enumerate() {
                core::ptr::addr_of_mut!((*self.ring).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*r);
            }
            fence(Ordering::Release);
            core::ptr::addr_of_mut!((*self.ring).tail).write_volatile(tail + records.len() as u32 + 1);
        }
        fence(Ordering::SeqCst);
        call(v3::Call::Kick { context: self.token })?;
        let started = sex_pdx::get_ticks();
        while !poll() && sex_pdx::get_ticks().saturating_sub(started) < POLL_MS {
            core::hint::spin_loop();
        }
        let mut answer = Err("timeout");
        for _ in 0..WAIT_ROUNDS {
            answer = call(v3::Call::WaitPoint { context: self.token, point: p });
            if answer != Ok(v3::WAIT_AGAIN) {
                break;
            }
        }
        // SAFETY: as above.
        let lost = unsafe { core::ptr::addr_of!((*self.status).lost).read_volatile() };
        match answer {
            Ok(v3::WAIT_DONE) => Ok(()),
            _ if lost != 0 => Err("lost"),
            Ok(_) => Err("not_completed"),
            Err(e) => Err(e),
        }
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

    /// 16 MiB pieces (pins and VRAM allocations) the session holds.
    pub fn pieces(&self) -> usize {
        self.pieces
    }

    fn bind(&mut self, va: u64, object: u64, bytes: u64, kind: u32) -> Result<(), &'static str> {
        let r = ring::Record { op: ring::OP_BIND, flags: kind, w: [va, object, 0, bytes, 0, 0, 0] };
        self.bind.run(&[r], &mut || true)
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

    /// `pages` of cleared VRAM at the next free GPU address (no CPU access).
    pub fn vram(&mut self, pages: u64) -> Result<Region, &'static str> {
        let bytes = pages.checked_mul(PAGE).ok_or("size")?;
        let va = self.next_va;
        let mut done = 0;
        while done < pages {
            let n = (pages - done).min(PIECE_PAGES);
            let object = call(v3::Call::VramAlloc { epoch: self.epoch, pages: n })?;
            self.pieces += 1;
            self.bind(va + done * PAGE, object, n * PAGE, 0)?;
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
        fence(Ordering::SeqCst);
        let r = ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, words as u64 * 4, 0, 0, 0, 0, 0] };
        self.compute.run(&[r], &mut || true)
    }

    /// [`Gpu::exec`], calling `poll` while the GPU works, until it returns true.
    pub fn exec_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut Gpu) -> bool) -> Result<(), &'static str> {
        fence(Ordering::SeqCst);
        let r = ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, words as u64 * 4, 0, 0, 0, 0, 0] };
        // A copy: `poll` needs the rest of `self` meanwhile.
        let mut compute = self.compute;
        let done = compute.run(&[r], &mut || poll(self));
        self.compute = compute;
        done
    }

    /// The CPU address of `va..va + bytes`, when it lies in one sysmem region.
    pub fn cpu(&self, va: u64, bytes: u64) -> Option<*mut u32> {
        self.sysmem.iter().find(|r| r.contains(va, bytes)).map(|r| (r.cpu + (va - r.va)) as *mut u32)
    }
}

impl sex_satin::device::Queue for Gpu {
    fn write(&mut self, va: u64, words: &[u32]) {
        let at = self.cpu(va, words.len() as u64 * 4).expect("write outside sysmem");
        // SAFETY: inside one of this session's zeroed, pinned host regions.
        for (i, w) in words.iter().enumerate() {
            unsafe { at.add(i).write_volatile(*w) };
        }
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        let at = self.cpu(va, out.len() as u64 * 4).expect("read outside sysmem");
        // SAFETY: as above.
        for (i, w) in out.iter_mut().enumerate() {
            *w = unsafe { at.add(i).read_volatile() };
        }
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.exec(va, words)
    }
    fn execute_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut dyn sex_satin::device::Queue) -> bool) -> Result<(), &'static str> {
        self.exec_while(va, words, &mut |g| poll(g))
    }
}

/// A [`Gpu`] as the queue of a `sex_satin::device::Device`.
pub struct Queue(pub Gpu);

impl sex_satin::device::Queue for Queue {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.0.write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.0.read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.0.exec(va, words)
    }
    fn execute_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut dyn sex_satin::device::Queue) -> bool) -> Result<(), &'static str> {
        self.0.execute_while(va, words, poll)
    }
}
