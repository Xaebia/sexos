// SPDX-License-Identifier: GPL-3.0-only
//! `run ozakirun`: an FP64-accurate matrix multiply on the RTX 3070 from integer
//! products (Ozaki scheme II, `crates/sex-ozaki`). The CPU splits two 32 x 32 f64
//! matrices into residues for each modulus of a certified schedule; for each modulus
//! the GPU runs Bobbin's `residue_gemm` kernel (exact 32-bit integer sums); the CPU
//! reduces each sum modulo its modulus and rebuilds the f64 result with CRT.
//!
//! Pass condition: every GPU residue slice equals the CPU's (`int8_mod_gemm_slice`),
//! the GPU-built result is bit-identical to the all-CPU Ozaki result, and both agree
//! with a plain f64 product to within 1e-13 of the largest entry.
//! Each slice also runs on the int8 tensor cores (`imma::residue_gemm_imma`, one
//! IMMA.16832.S8.S8 per 16 x 8 tile) and must give the same residues (`imma_wrong=0`).
//! Same loan and NVK v3 path as `bobbinrun`. Receipts: `[ozakirun] ...`.
#![no_std]
#![no_main]

extern crate alloc;

use core::sync::atomic::{AtomicBool, Ordering};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};
use sex_satin::push::{self, Push};
use sex_satin::qmd;
use sex_satin::root::Root;

/// The GPU service's bind window (crates/sex-gpu-nv vas_map LEGACY_BIND_START, 16 pages).
const BIND_VA: u64 = 0x0070_0000;
const PAGES: u64 = 16;
const BYTES: u64 = PAGES * 4096;
// Layout of the 64 KiB loan, as offsets from BIND_VA.
const PUSH1_AT: u64 = 0x0000; // pass 1 push (small)
const PROGRAM1_AT: u64 = 0x2000; // code, written by the CPU (up to 4 KiB)
// Root tables are sex_bobbin::abi::ROOT_SIZE (0x280) bytes: 0x400 apart. (At 0x100
// apart, pass 2's root overwrote pass 1's: an MMU fault on x17 v510.)
const ROOT1_AT: u64 = 0x4000;
const QMD1_AT: u64 = 0x5400;
const FENCE1_AT: u64 = 0x5800;
const A_AT: u64 = 0x6000;
const B_AT: u64 = 0x7000;
const C_AT: u64 = 0x8000; // 1024 words + 1024 untouched
// The tensor-core pass: its code, root, QMD, and the slice as packed bytes.
const PROGRAM2_AT: u64 = 0x3000;
const ROOT2_AT: u64 = 0x4400;
const QMD2_AT: u64 = 0x5500;
const A2_AT: u64 = 0xa000; // 32 x 32 bytes, row-major
const B2_AT: u64 = 0xa400; // 32 x 32 bytes, column-major
const C2_AT: u64 = 0xa800; // 32 x 32 i32
/// Local-memory window base. Bobbin kernels never spill (no local memory), so the
/// per-TPC size is 0 and the GPU never reads it; it is still mapped loan memory.
const LOCAL_AT: u64 = 0xc000;
const LOCAL_BYTES: u64 = 0x4000;
const _: () = assert!(ROOT1_AT + sex_bobbin::abi::ROOT_SIZE as u64 <= ROOT2_AT);
const _: () = assert!(ROOT2_AT + sex_bobbin::abi::ROOT_SIZE as u64 <= QMD1_AT);
const _: () = assert!(QMD1_AT + 256 <= QMD2_AT && QMD2_AT + 256 <= FENCE1_AT);
/// Matrix sizes: one 32 x 32 residue slice is 1024 words = one 4 KiB buffer.
const M: usize = 32;
const K: usize = 32;
const N: usize = 32;
const UNTOUCHED: u32 = 0xdead_beef;
const FENCE_BASE: u32 = 0x0ca4_0000;
/// RTX 3070 Laptop: 20 TPCs x 2 SMs (x17 device facts tpcs=20).
const MAX_SM_COUNT: u32 = 40;
const QUEUE_COMPUTE: u64 = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
const TIMEOUT_MS: u64 = 3000;

// The compiler's heap: talc (MIT) over a static 512 KiB arena (the host measure:
// compiling a sample allocates ~128 KiB in all). Its own arena, not the program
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
    sex_pdx::serial_record!("[ozakirun.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[ozakirun] stopped step={} reason={}", step, why);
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


/// Inputs with a wide exponent range and both signs (deterministic).
fn input(seed: u64, i: usize) -> f64 {
    let mut x = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33; x = x.wrapping_mul(0xff51_afd7_ed55_8ccd); x ^= x >> 33;
    let mant = (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0; // [-1, 1)
    let exp = ((x & 0x1f) as i32) - 16; // 2^-16 .. 2^15
    let mut scale = 1.0f64;
    if exp >= 0 { for _ in 0..exp { scale *= 2.0 } } else { for _ in 0..-exp { scale *= 0.5 } }
    mant * scale
}

fn abs(x: f64) -> f64 { if x < 0.0 { -x } else { x } }

#[no_mangle]
pub extern "C" fn _start() -> ! {
    use alloc::vec;
    use sex_ozaki as oz;
    let started = sex_pdx::get_ticks();
    let k = sex_bobbin::compile(&sex_bobbin::samples::residue_gemm()).unwrap_or_else(|_| stop("compile", "bobbin"));
    sex_pdx::serial_record!("[ozakirun] compiled kernel=residue_gemm bytes={} regs={} local={}x{}x{} ms={}",
        k.bytes.len(), k.regs, k.local_size[0], k.local_size[1], k.local_size[2], sex_pdx::get_ticks().saturating_sub(started));
    if k.bytes.len() as u64 > PROGRAM2_AT - PROGRAM1_AT { stop("compile", "code_too_big"); }
    let k2 = sex_bobbin::imma::residue_gemm_imma((K / 32) as u32).unwrap_or_else(|| stop("compile", "imma"));
    sex_pdx::serial_record!("[ozakirun] built kernel=residue_gemm_imma bytes={} regs={} imma={}",
        k2.bytes.len(), k2.regs, K / 32);
    if k2.bytes.len() as u64 > ROOT1_AT - PROGRAM2_AT { stop("compile", "imma_too_big"); }

    // CPU side: schedule, scaling, residue slices, and the all-CPU Ozaki result.
    let a: alloc::vec::Vec<f64> = (0..M * K).map(|i| input(0xa11c_e5ed, i)).collect();
    let b: alloc::vec::Vec<f64> = (0..K * N).map(|i| input(0xb0bb_1e5d, i)).collect();
    let sched = oz::solve_int8_schedule(oz::FP64_MANTISSA_BITS, K as u32).unwrap_or_else(|_| stop("schedule", "solve"));
    let slices = sched.len();
    let mut row_shifts = [0i32; M];
    let mut col_shifts = [0i32; N];
    oz::compute_row_shifts_f64(&a, M, K, oz::FP64_MANTISSA_BITS, &mut row_shifts).unwrap_or_else(|_| stop("shifts", "rows"));
    oz::compute_col_shifts_f64(&b, K, N, oz::FP64_MANTISSA_BITS, &mut col_shifts).unwrap_or_else(|_| stop("shifts", "cols"));
    let mut a_sl = vec![0i8; slices * M * K];
    let mut b_sl = vec![0i8; slices * K * N];
    oz::encode_f64_row_scaled_slices(&sched, slices, &a, M, K, &row_shifts, &mut a_sl).unwrap_or_else(|_| stop("encode", "a"));
    oz::encode_f64_col_scaled_slices(&sched, slices, &b, K, N, &col_shifts, &mut b_sl).unwrap_or_else(|_| stop("encode", "b"));
    let mut cpu_sl = vec![0i8; slices * M * N];
    oz::int8_mod_gemm(&sched, slices, M, N, K, &a_sl, &b_sl, &mut cpu_sl).unwrap_or_else(|_| stop("cpu_gemm", "slices"));
    let mut cpu_c = vec![0.0f64; M * N];
    let bits = oz::crt_reconstruct_f64_matrix(&sched, &cpu_sl, slices, M, N, K as u32, &row_shifts, &col_shifts, &mut cpu_c)
        .unwrap_or_else(|_| stop("cpu_crt", "reconstruct"));
    sex_pdx::serial_record!("[ozakirun] schedule slices={} bits={} moduli={:?} cpu_ms={}",
        slices, bits, sched.moduli(), sex_pdx::get_ticks().saturating_sub(started));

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
    let base = match sex_pdx::program_memory::grow(PAGES) {
        Ok(m) if m.pages >= PAGES => m.end() - BYTES,
        _ => stop("grow", "refused"),
    };
    let word = |off: u64| (base + off) as *mut u32;
    let gpu = |off: u64| BIND_VA + off;
    let groups = [((M * N) as u32).div_ceil(k.local_size[0]), 1, 1];
    let setup = push::ComputeSetup {
        local_memory: gpu(LOCAL_AT), local_memory_bytes: LOCAL_BYTES, local_per_tpc: 0, max_sm_count: MAX_SM_COUNT,
    };
    let mut root = Root::default();
    let rooted = root.set_buffer(0, gpu(A_AT), (M * K * 4) as u32).is_ok()
        && root.set_buffer(1, gpu(B_AT), (K * N * 4) as u32).is_ok()
        && root.set_buffer(2, gpu(C_AT), (M * N * 4) as u32).is_ok()
        && root.set_push(0, &[(M * N) as u32, N as u32, K as u32]).is_ok();
    if !rooted { stop("root", "build"); }
    root.set_groups(groups);
    let qmd1 = qmd::build(&qmd::Launch {
        program: gpu(PROGRAM1_AT), regs: k.regs, local_size: k.local_size, groups,
        shared_bytes: k.shared_bytes, barriers: k.barriers,
        root: gpu(ROOT1_AT), root_bytes: sex_bobbin::abi::ROOT_SIZE, release: None,
    }).unwrap_or_else(|_| stop("qmd", "build"));
    let groups2 = [(N / 8) as u32, (M / 16) as u32, 1];
    let mut root2 = Root::default();
    let rooted2 = root2.set_buffer(0, gpu(A2_AT), (M * K) as u32).is_ok()
        && root2.set_buffer(1, gpu(B2_AT), (K * N) as u32).is_ok()
        && root2.set_buffer(2, gpu(C2_AT), (M * N * 4) as u32).is_ok()
        && root2.set_push(0, &[K as u32, N as u32]).is_ok();
    if !rooted2 { stop("root", "imma"); }
    root2.set_groups(groups2);
    let qmd2 = qmd::build(&qmd::Launch {
        program: gpu(PROGRAM2_AT), regs: k2.regs, local_size: k2.local_size, groups: groups2,
        shared_bytes: k2.shared_bytes, barriers: k2.barriers,
        root: gpu(ROOT2_AT), root_bytes: sex_bobbin::abi::ROOT_SIZE, release: None,
    }).unwrap_or_else(|_| stop("qmd", "imma"));
    // SAFETY: this run's own fresh pages; the GPU sees them only after the pin below.
    unsafe {
        core::ptr::write_bytes(base as *mut u8, 0, BYTES as usize);
        for (i, c) in k.bytes.chunks_exact(4).enumerate() {
            word(PROGRAM1_AT).add(i).write_volatile(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        for (i, w) in root.0.iter().enumerate() { word(ROOT1_AT).add(i).write_volatile(*w); }
        for (i, w) in qmd1.0.iter().enumerate() { word(QMD1_AT).add(i).write_volatile(*w); }
        for (i, c) in k2.bytes.chunks_exact(4).enumerate() {
            word(PROGRAM2_AT).add(i).write_volatile(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        for (i, w) in root2.0.iter().enumerate() { word(ROOT2_AT).add(i).write_volatile(*w); }
        for (i, w) in qmd2.0.iter().enumerate() { word(QMD2_AT).add(i).write_volatile(*w); }
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
    if let Err(status) = sex_pdx::dma_lend::offer_to(GPU_PD, base, BYTES, access) {
        sex_pdx::serial_record!("[ozakirun] offer status={:#x}", status);
        stop("offer", "kernel");
    }
    let object = call(v3::Call::MemPin { epoch, address: base, pages: PAGES }).unwrap_or_else(|e| stop("mem_pin", e));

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
        if answer != Ok(v3::WAIT_DONE) {
            sex_pdx::serial_record!("[ozakirun] context={} wait={:?} completed={} lost={}", n, answer, completed, lost);
            return Err(if lost != 0 { "lost" } else { "not_completed" });
        }
        Ok(completed)
    };
    let seal = |point: u64| ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
    let exec = |at: u64, n: usize| ring::Record { op: ring::OP_EXEC, flags: 0, w: [gpu(at), (n * 4) as u64, 0, 0, 0, 0, 0] };
    let bind = ring::Record { op: ring::OP_BIND, flags: 0, w: [BIND_VA, object, 0, BYTES, 0, 0, 0] };
    if let Err(e) = run(1, &[bind, seal(1)], 1) { stop("bind", e); }

    // One launch per modulus: write that slice's residues, run, reduce, compare.
    let gpu_started = sex_pdx::get_ticks();
    let mut gpu_sl = vec![0i8; slices * M * N];
    let (mut wrong, mut untouched_bad, mut imma_wrong) = (0u32, 0u32, 0u32);
    for s in 0..slices {
        let fence_word = FENCE_BASE + s as u32;
        let mut words = [0u32; 64];
        let mut p = Push::new(&mut words);
        let built = push::compute_setup(&mut p, &setup).is_ok()
            && push::dispatch(&mut p, gpu(QMD1_AT)).is_ok()
            && push::dispatch(&mut p, gpu(QMD2_AT)).is_ok()
            && push::release_semaphore(&mut p, gpu(FENCE1_AT), fence_word).is_ok();
        if !built { stop("push", "slice"); }
        let len = p.len();
        // SAFETY: this run's pinned pages; the GPU reads them only after the kick below.
        unsafe {
            for (i, w) in words[..len].iter().enumerate() { word(PUSH1_AT).add(i).write_volatile(*w); }
            for i in 0..M * K { word(A_AT).add(i).write_volatile(a_sl[s * M * K + i] as i32 as u32); }
            for i in 0..K * N { word(B_AT).add(i).write_volatile(b_sl[s * K * N + i] as i32 as u32); }
            for i in 0..2 * M * N { word(C_AT).add(i).write_volatile(UNTOUCHED); }
            // Packed bytes for the tensor cores: A row-major, B column-major.
            let pack = |at: u64, i: usize, b: [i8; 4]| word(at).add(i).write_volatile(u32::from_le_bytes(b.map(|x| x as u8)));
            for i in 0..M * K / 4 {
                let o = s * M * K + 4 * i;
                pack(A2_AT, i, [a_sl[o], a_sl[o + 1], a_sl[o + 2], a_sl[o + 3]]);
            }
            for j in 0..N {
                for t in (0..K).step_by(4) {
                    let at = |tt: usize| b_sl[s * K * N + tt * N + j];
                    pack(B2_AT, (j * K + t) / 4, [at(t), at(t + 1), at(t + 2), at(t + 3)]);
                }
            }
            for i in 0..M * N { word(C2_AT).add(i).write_volatile(UNTOUCHED); }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if let Err(e) = run(0, &[exec(PUSH1_AT, len), seal(s as u64 + 1)], s as u64 + 1) { stop("exec", e); }
        let modulus = sched.moduli()[s];
        // SAFETY: as above; the GPU wrote them before the service's release.
        let fence = unsafe { word(FENCE1_AT).read_volatile() };
        if fence != fence_word { stop("fence", "slice"); }
        for i in 0..M * N {
            let sum = unsafe { word(C_AT).add(i).read_volatile() } as i32;
            let r = oz::center_mod_i8(sum, modulus);
            gpu_sl[s * M * N + i] = r;
            if r != cpu_sl[s * M * N + i] {
                if wrong == 0 {
                    sex_pdx::serial_record!("[ozakirun] first_wrong slice={} m={} i={} gpu_sum={} gpu={} cpu={}",
                        s, modulus, i, sum, r, cpu_sl[s * M * N + i]);
                }
                wrong += 1;
            }
        }
        for i in M * N..2 * M * N {
            if unsafe { word(C_AT).add(i).read_volatile() } != UNTOUCHED { untouched_bad += 1; }
        }
        for i in 0..M * N {
            let sum = unsafe { word(C2_AT).add(i).read_volatile() } as i32;
            let r = oz::center_mod_i8(sum, modulus);
            if r != cpu_sl[s * M * N + i] {
                if imma_wrong == 0 {
                    sex_pdx::serial_record!("[ozakirun] imma_first_wrong slice={} m={} i={} gpu_sum={} gpu={} cpu={}",
                        s, modulus, i, sum, r, cpu_sl[s * M * N + i]);
                }
                imma_wrong += 1;
            }
        }
    }
    let gpu_ms = sex_pdx::get_ticks().saturating_sub(gpu_started);
    let mut gpu_c = vec![0.0f64; M * N];
    oz::crt_reconstruct_f64_matrix(&sched, &gpu_sl, slices, M, N, K as u32, &row_shifts, &col_shifts, &mut gpu_c)
        .unwrap_or_else(|_| stop("gpu_crt", "reconstruct"));
    let identical = gpu_c.iter().zip(&cpu_c).filter(|(g, c)| g.to_bits() == c.to_bits()).count();
    // Plain f64 product for scale: relative error against the largest entry.
    let (mut max_ref, mut max_err) = (0.0f64, 0.0f64);
    for i in 0..M {
        for j in 0..N {
            let mut sum = 0.0f64;
            for t in 0..K { sum += a[i * K + t] * b[t * N + j]; }
            max_ref = if abs(sum) > max_ref { abs(sum) } else { max_ref };
            let e = abs(gpu_c[i * N + j] - sum);
            max_err = if e > max_err { e } else { max_err };
        }
    }
    let rel = if max_ref > 0.0 { max_err / max_ref } else { max_err };
    // Report the relative error as -log2 (bits that agree), integer to avoid float printing.
    let mut agree_bits = 0u32;
    let mut x = rel;
    while x > 0.0 && x < 0.5 && agree_bits < 64 { x *= 2.0; agree_bits += 1; }
    sex_pdx::serial_record!("[ozakirun] slices={} m={} n={} k={} wrong={} untouched_bad={} identical={}/{} agree_bits={} imma_wrong={} gpu_ms={} ms={}",
        slices, M, N, K, wrong, untouched_bad, identical, M * N, if rel == 0.0 { 64 } else { agree_bits }, imma_wrong, gpu_ms,
        sex_pdx::get_ticks().saturating_sub(started));
    let ok = wrong == 0 && untouched_bad == 0 && identical == M * N && (rel == 0.0 || agree_bits >= 43) && imma_wrong == 0;
    if ok {
        sex_pdx::serial_record!("[ozakirun] complete fp64_gemm={}x{}x{} slices={} (Ozaki II residues summed on the GPU)", M, N, K, slices);
        sex_pdx::task_finish(0);
    }
    stop("check", if imma_wrong != 0 && wrong == 0 { "imma_slices" } else if wrong != 0 { "slices" } else if untouched_bad != 0 { "untouched" } else if identical != M * N { "crt" } else { "accuracy" });
}
