// SPDX-License-Identifier: GPL-3.0-only
//! `run bobbinrun`: Bobbin's first kernels on the RTX 3070. It compiles the
//! `vector_add` SPIR-V sample with Bobbin (on the x17, in this program) and runs
//! it twice through the NVK v3 service, the way `nvkpin` runs its pushbuffer:
//! one 16-page loan pinned and bound at the service's bind window, EXECs on a
//! compute queue, SEAL, WaitPoint.
//!
//! Pass 1 (`cpu`) proves Bobbin's machine code: the CPU writes the code, root
//! table and QMD into the loan; the push is Satin's compute setup, SEND_PCAS and
//! a report semaphore. Pass 2 (`satin`) proves Satin's whole dispatch: it uploads
//! code, root table and QMD inline from the push (`dispatch::upload_program` +
//! `dispatch::record`) into fresh slots and a second output buffer.
//! Every output word is checked against the CPU. Receipts: `[bobbinrun] ...`.
#![no_std]
#![no_main]

extern crate alloc;

use core::sync::atomic::{AtomicBool, Ordering};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};
use sex_satin::dispatch::{self, Slots};
use sex_satin::push::{self, Push};
use sex_satin::qmd;
use sex_satin::root::Root;

/// The GPU service's bind window (crates/sex-gpu-nv vas_map LEGACY_BIND_START, 16 pages).
const BIND_VA: u64 = 0x0070_0000;
const PAGES: u64 = 16;
const BYTES: u64 = PAGES * 4096;
// Layout of the 64 KiB loan, as offsets from BIND_VA.
const PUSH1_AT: u64 = 0x0000; // pass 1 push (small)
const PUSH2_AT: u64 = 0x1000; // pass 2 push (inline uploads), up to 4 KiB
const PUSH_WORDS: usize = 0x1000 / 4;
const PROGRAM1_AT: u64 = 0x2000; // pass 1 code, written by the CPU
const PROGRAM2_AT: u64 = 0x3000; // pass 2 code, uploaded inline
const ROOT1_AT: u64 = 0x4000;
const QMD1_AT: u64 = 0x4400;
const FENCE1_AT: u64 = 0x4800;
const FENCE2_AT: u64 = 0x4810;
const A_AT: u64 = 0x5000;
const B_AT: u64 = 0x6000;
const C_AT: u64 = 0x7000; // pass 1 output
const D_AT: u64 = 0x8000; // pass 2 output
const ROOT2_AT: u64 = 0x9000;
const QMD2_AT: u64 = 0x9400;
/// Local-memory window base. Bobbin kernels never spill (no local memory), so the
/// per-TPC size is 0 and the GPU never reads it; it is still mapped loan memory.
const LOCAL_AT: u64 = 0xc000;
const LOCAL_BYTES: u64 = 0x4000;
const N: usize = 1000; // elements; 1024 per buffer, the last 24 must stay untouched
const UNTOUCHED: u32 = 0xdead_beef;
const FENCE1_WORD: u32 = 0xb0bb_1001;
const FENCE2_WORD: u32 = 0xb0bb_1002;
/// RTX 3070 Laptop: 20 TPCs x 2 SMs (x17 device facts tpcs=20).
const MAX_SM_COUNT: u32 = 40;
const QUEUE_COMPUTE: u64 = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
const TIMEOUT_MS: u64 = 3000;

// The compiler's heap: talc (MIT) over a static 512 KiB arena (the host measure:
// compiling vector_add allocates ~128 KiB in all). Its own arena, not the program
// window, so the raw grow of the GPU loan below can't overlap it.
const HEAP_BYTES: usize = 512 << 10;
static mut ARENA: [u8; HEAP_BYTES] = [0; HEAP_BYTES];
/// A spin lock (this program runs on one task; talc wants a RawMutex).
struct Lock(AtomicBool);
unsafe impl talc::lock_api::RawMutex for Lock {
    #[allow(clippy::declare_interior_mutable_const)]
    const INIT: Self = Lock(AtomicBool::new(false));
    type GuardMarker = talc::lock_api::GuardSend;
    fn lock(&self) { while !self.try_lock() { core::hint::spin_loop(); } }
    fn try_lock(&self) -> bool { self.0.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() }
    unsafe fn unlock(&self) { self.0.store(false, Ordering::Release); }
}
#[global_allocator]
// SAFETY: ARENA is only ever touched through this allocator.
static HEAP: talc::TalcLock<Lock, talc::source::Claim> =
    talc::TalcLock::new(unsafe { talc::source::Claim::array(&raw mut ARENA) });

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[bobbinrun.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[bobbinrun] stopped step={} reason={}", step, why);
    sex_pdx::task_finish(2);
}

/// One request and the GPU service's one-word reply, other inbox traffic skipped (as nvkpin).
fn call(c: v3::Call) -> Result<u64, &'static str> {
    let w = c.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
        .map_err(|_| "no_route")?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                return match m.arg0 {
                    v if !v3::is_error(v) => Ok(v),
                    v3::BUSY => Err("busy"), v3::STALE => Err("stale"), v3::LOST => Err("lost"),
                    v3::DENIED => Err("denied"), v3::UNSUPPORTED => Err("unsupported"), _ => Err("invalid"),
                };
            }
        }
        if sex_pdx::get_ticks() > deadline { return Err("timeout"); }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { sex_pdx::sys_yield(); }
    }
}

fn a(i: usize) -> f32 { i as f32 * 0.5 }
fn b(i: usize) -> f32 { 3.0 - i as f32 }

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let started = sex_pdx::get_ticks();
    let k = sex_bobbin::compile(&sex_bobbin::samples::vector_add()).unwrap_or_else(|_| stop("compile", "bobbin"));
    let compile_ms = sex_pdx::get_ticks().saturating_sub(started);
    sex_pdx::serial_record!("[bobbinrun] compiled kernel=vector_add bytes={} regs={} local={}x{}x{} ms={}",
        k.bytes.len(), k.regs, k.local_size[0], k.local_size[1], k.local_size[2], compile_ms);
    if k.bytes.len() as u64 > PROGRAM2_AT - PROGRAM1_AT { stop("compile", "code_too_big"); }

    let epoch = call(v3::Call::Open).unwrap_or_else(|e| stop("open", e));
    let mut contexts = [(0u64, 0u64, 0u64); 2];
    for (n, engines) in [QUEUE_COMPUTE, v3::ENGINE_BIND].into_iter().enumerate() {
        let token = match call(v3::Call::CtxCreate { epoch, engines }) {
            Ok(token) => token,
            Err("unsupported") if engines == QUEUE_COMPUTE =>
                call(v3::Call::CtxCreate { epoch, engines: v3::ENGINE_COMPUTE }).unwrap_or_else(|e| stop("ctx_create", e)),
            Err(e) => stop("ctx_create", e),
        };
        let ring_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING }).unwrap_or_else(|e| stop("ring_page", e));
        let status_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS }).unwrap_or_else(|e| stop("status_page", e));
        contexts[n] = (token, ring_va, status_va);
    }

    // The loan: 16 fresh pages of this run (the bump heap is static, so a raw grow is ours alone).
    let base = match sex_pdx::program_memory::grow(PAGES) {
        Ok(m) if m.pages >= PAGES => m.end() - BYTES,
        _ => stop("grow", "refused"),
    };
    let word = |off: u64| (base + off) as *mut u32;
    let gpu = |off: u64| BIND_VA + off;
    let groups = [(N as u32).div_ceil(k.local_size[0]), 1, 1];
    let setup = push::ComputeSetup {
        local_memory: gpu(LOCAL_AT), local_memory_bytes: LOCAL_BYTES, local_per_tpc: 0, max_sm_count: MAX_SM_COUNT,
    };
    let root_for = |out: u64| -> Result<Root, &'static str> {
        let mut root = Root::default();
        root.set_buffer(0, gpu(A_AT), 4096).map_err(|_| "root")?;
        root.set_buffer(1, gpu(B_AT), 4096).map_err(|_| "root")?;
        root.set_buffer(2, gpu(out), 4096).map_err(|_| "root")?;
        root.set_push(0, &[N as u32]).map_err(|_| "root")?;
        root.set_groups(groups);
        Ok(root)
    };
    // Pass 1: code, root table and QMD written by the CPU; the push only launches.
    let root1 = root_for(C_AT).unwrap_or_else(|e| stop("root", e));
    let qmd1 = qmd::build(&qmd::Launch {
        program: gpu(PROGRAM1_AT), regs: k.regs, local_size: k.local_size, groups,
        shared_bytes: k.shared_bytes, barriers: k.barriers,
        root: gpu(ROOT1_AT), root_bytes: sex_bobbin::abi::ROOT_SIZE, release: None,
    }).unwrap_or_else(|_| stop("qmd", "build"));
    let mut words1 = [0u32; 64];
    let mut p1 = Push::new(&mut words1);
    let built1 = push::compute_setup(&mut p1, &setup).is_ok()
        && push::dispatch(&mut p1, gpu(QMD1_AT)).is_ok()
        && push::release_semaphore(&mut p1, gpu(FENCE1_AT), FENCE1_WORD).is_ok();
    if !built1 { stop("push", "pass1"); }
    let push1_words = p1.len();
    // Pass 2: Satin's own dispatch, uploads inline.
    let mut words2 = [0u32; PUSH_WORDS];
    let mut p2 = Push::new(&mut words2);
    let mut root2 = root_for(D_AT).unwrap_or_else(|e| stop("root", e));
    let built2 = dispatch::upload_program(&mut p2, gpu(PROGRAM2_AT), &k).is_ok()
        && dispatch::record(&mut p2, &k, &mut root2, Slots { program: gpu(PROGRAM2_AT), root: gpu(ROOT2_AT), qmd: gpu(QMD2_AT) }, groups, None).is_ok()
        && push::release_semaphore(&mut p2, gpu(FENCE2_AT), FENCE2_WORD).is_ok();
    if !built2 { stop("push", "pass2"); }
    let push2_words = p2.len();
    // SAFETY: this run's own fresh pages; the GPU sees them only after the pin below.
    unsafe {
        core::ptr::write_bytes(base as *mut u8, 0, BYTES as usize);
        for (i, w) in words1[..push1_words].iter().enumerate() { word(PUSH1_AT).add(i).write_volatile(*w); }
        for (i, w) in words2[..push2_words].iter().enumerate() { word(PUSH2_AT).add(i).write_volatile(*w); }
        for (i, c) in k.bytes.chunks_exact(4).enumerate() {
            word(PROGRAM1_AT).add(i).write_volatile(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        for (i, w) in root1.0.iter().enumerate() { word(ROOT1_AT).add(i).write_volatile(*w); }
        for (i, w) in qmd1.0.iter().enumerate() { word(QMD1_AT).add(i).write_volatile(*w); }
        for i in 0..1024 {
            word(A_AT).add(i).write_volatile(a(i).to_bits());
            word(B_AT).add(i).write_volatile(b(i).to_bits());
            word(C_AT).add(i).write_volatile(UNTOUCHED);
            word(D_AT).add(i).write_volatile(UNTOUCHED);
        }
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
    if let Err(status) = sex_pdx::dma_lend::offer_to(GPU_PD, base, BYTES, access) {
        sex_pdx::serial_record!("[bobbinrun] offer status={:#x}", status);
        stop("offer", "kernel");
    }
    let object = call(v3::Call::MemPin { epoch, address: base, pages: PAGES }).unwrap_or_else(|e| stop("mem_pin", e));
    sex_pdx::serial_record!("[bobbinrun] pin object={} pages={} push1_words={} push2_words={} compute={:#x} bind={:#x}",
        object, PAGES, push1_words, push2_words, contexts[0].0, contexts[1].0);

    let run = |n: usize, records: &[ring::Record], point: u64| -> Result<u64, &'static str> {
        let (token, ring_va, status_va) = contexts[n];
        let ring = ring_va as *mut ring::Ring;
        let status = status_va as *const ring::Status;
        // SAFETY: the service lent these pages to this run: ring read/write, status read-only.
        unsafe {
            let tail = core::ptr::addr_of!((*ring).tail).read_volatile();
            for (i, r) in records.iter().enumerate() {
                core::ptr::addr_of_mut!((*ring).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*r);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::addr_of_mut!((*ring).tail).write_volatile(tail + records.len() as u32);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        call(v3::Call::Kick { context: token })?;
        let mut answer = Err("timeout");
        for _ in 0..10 {
            answer = call(v3::Call::WaitPoint { context: token, point });
            if answer != Ok(v3::WAIT_AGAIN) { break; }
        }
        let completed = unsafe { core::ptr::addr_of!((*status).completed).read_volatile() };
        let lost = unsafe { core::ptr::addr_of!((*status).lost).read_volatile() };
        sex_pdx::serial_record!("[bobbinrun] context={} wait={:?} completed={} lost={}", n, answer, completed, lost);
        if answer != Ok(v3::WAIT_DONE) { return Err(if lost != 0 { "lost" } else { "not_completed" }); }
        Ok(completed)
    };
    let seal = |point: u64| ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
    let exec = |at: u64, n: usize| ring::Record { op: ring::OP_EXEC, flags: 0, w: [gpu(at), (n * 4) as u64, 0, 0, 0, 0, 0] };
    let bind = ring::Record { op: ring::OP_BIND, flags: 0, w: [BIND_VA, object, 0, BYTES, 0, 0, 0] };
    if let Err(e) = run(1, &[bind, seal(1)], 1) { stop("bind", e); }
    let started_ms = started;
    // Checks one pass's output buffer and fence; true when every word is right.
    let check = |pass: &str, out: u64, fence_at: u64, fence_word: u32, gpu_ms: u64| -> bool {
        // SAFETY: this run's pages; the GPU wrote them before the service's release.
        let fence = unsafe { word(fence_at).read_volatile() };
        let (mut ok, mut wrong, mut untouched, mut first_bad) = (0u32, 0u32, 0u32, None);
        for i in 0..1024 {
            let got = unsafe { word(out).add(i).read_volatile() };
            let want = if i < N { (a(i) + b(i)).to_bits() } else { UNTOUCHED };
            if got == want {
                if i < N { ok += 1 } else { untouched += 1 }
            } else {
                wrong += 1;
                if first_bad.is_none() { first_bad = Some((i, got, want)); }
            }
        }
        sex_pdx::serial_record!("[bobbinrun] pass={} fence={:#010x} expected={:#010x} ok={} untouched={} wrong={} gpu_ms={} ms={}",
            pass, fence, fence_word, ok, untouched, wrong, gpu_ms, sex_pdx::get_ticks().saturating_sub(started_ms));
        if let Some((i, got, want)) = first_bad {
            sex_pdx::serial_record!("[bobbinrun] pass={} first_wrong i={} got={:#010x} want={:#010x}", pass, i, got, want);
        }
        wrong == 0 && ok as usize == N && fence == fence_word
    };
    let t = sex_pdx::get_ticks();
    if let Err(e) = run(0, &[exec(PUSH1_AT, push1_words), seal(1)], 1) { stop("exec_cpu", e); }
    let cpu_ok = check("cpu", C_AT, FENCE1_AT, FENCE1_WORD, sex_pdx::get_ticks().saturating_sub(t));
    let t = sex_pdx::get_ticks();
    if let Err(e) = run(0, &[exec(PUSH2_AT, push2_words), seal(2)], 2) { stop("exec_satin", e); }
    let satin_ok = check("satin", D_AT, FENCE2_AT, FENCE2_WORD, sex_pdx::get_ticks().saturating_sub(t));
    if cpu_ok && satin_ok {
        sex_pdx::serial_record!("[bobbinrun] complete kernel=vector_add n={} passes=cpu,satin (Bobbin sm_86 code ran on the GPU)", N);
        sex_pdx::task_finish(0);
    }
    stop("check", match (cpu_ok, satin_ok) { (false, _) => "cpu_pass", _ => "satin_pass" });
}
