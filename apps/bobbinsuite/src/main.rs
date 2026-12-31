// SPDX-License-Identifier: GPL-3.0-only
//! `run bobbinsuite`: every kernel Bobbin passes on Satin's simulated GPU, run on the
//! RTX 3070 with the same inputs and the same expected outputs (Zebra's CPU
//! references for its five AI kernels, computed values for the rest). Bobbin compiles
//! each SPIR-V here on the x17; each kernel is one launch through the NVK v3 service
//! (bobbinrun's loan and bind path). Two more cases run Bobbin's hand-written
//! tensor-core kernels (IMMA int8, HMMA f16). Receipts: `[bobbinsuite] ...`, one `case=` line
//! per kernel, a `case=satin_api` line for Satin's compute API, then `complete passed=N/N`.
#![no_std]
#![no_main]

extern crate alloc;

use core::sync::atomic::{AtomicBool, Ordering};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};
use sex_satin::device::{Device, Error};
use sex_satin::tiled::PTE_KIND;
use sex_satin::push::{self, Push};
use sex_satin::qmd;
use sex_satin::root::Root;
use alloc::vec::Vec;
use alloc::vec;

/// The GPU service's bind window (crates/sex-gpu-nv vas_map LEGACY_BIND_START, 16 pages).
const BIND_VA: u64 = 0x0070_0000;
const PAGES: u64 = 16;
const BYTES: u64 = PAGES * 4096;
// Layout of the 64 KiB loan, as offsets from BIND_VA.
const PUSH1_AT: u64 = 0x0000; // pass 1 push (small)
const PROGRAM1_AT: u64 = 0x1000; // code, written by the CPU (up to 16 KiB)
const ROOT1_AT: u64 = 0x5000;
const QMD1_AT: u64 = 0x5400;
const FENCE1_AT: u64 = 0x5800;
/// Texture headers and samplers of the image cases (at most 7 of each after the empty
/// entry, 32 bytes apiece).
const HEADERS_AT: u64 = 0x5900;
const SAMPLERS_AT: u64 = 0x5a00;
const POOL_BYTES: usize = 0x100;
/// Each case's buffers, packed from here (24 KiB).
const DATA_AT: u64 = 0x6000;
const DATA_END: u64 = 0xc000;
const FENCE_BASE: u32 = 0xb0b5_0000;
/// Local-memory window base. Bobbin kernels never spill (no local memory), so the
/// per-TPC size is 0 and the GPU never reads it; it is still mapped loan memory.
/// NVK's local-memory (spill) area: its own 16 MiB loan (one MemPin), bound in the lane's dynamic
/// range (the lanes service binds anywhere in 0x1_2000_0000..2^38). Enough for
/// `qmd::local_per_tpc(bytes) * LOCAL_TPCS` up to 224 bytes per lane.
const LOCAL_AREA_VA: u64 = 0x1_2000_0000;
const LOCAL_AREA_PAGES: u64 = 4096;
const LOCAL_AREA_BYTES: u64 = LOCAL_AREA_PAGES * 4096;
/// The part of it that the GPU also gets at this program's own address.
const SHARED_BYTES: u64 = 64 * 1024;
/// As much of the RTX's own memory, right after it, and the point its bind seals.
const OWN_VA: u64 = LOCAL_AREA_VA + LOCAL_AREA_BYTES;
/// The same again, for compressed pictures.
const TARGETS_VA: u64 = OWN_VA + LOCAL_AREA_BYTES;
const OWN_POINT: u64 = 3;
/// TPCs the area is sized for: the RTX 3070 Laptop has 20 (device facts); 24 leaves margin
/// for floorswept parts that number TPCs past the enabled count.
const LOCAL_TPCS: u64 = 24;
const LOCAL_AT: u64 = 0xc000;
const LOCAL_BYTES: u64 = 0x4000;
/// RTX 3070 Laptop: 20 TPCs x 2 SMs (x17 device facts tpcs=20).
const MAX_SM_COUNT: u32 = 40;
const NO_LOCAL: push::ComputeSetup = push::ComputeSetup {
    local_memory: BIND_VA + LOCAL_AT, local_memory_bytes: LOCAL_BYTES, local_per_tpc: 0, max_sm_count: MAX_SM_COUNT,
};
const QUEUE_COMPUTE: u64 = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
const TIMEOUT_MS: u64 = 3000;

// The heap: talc (MIT) over a static arena, and once the program runs also over pages of
// its own window (a picture of a million pixels has to fit).
const HEAP_BYTES: usize = 2 << 20;
const MORE_HEAP_PAGES: u64 = 3072;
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
    sex_pdx::serial_record!("[bobbinsuite.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[bobbinsuite] stopped step={} reason={}", step, why);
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



fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn f(v: u32) -> f32 { f32::from_bits(v) }
fn fabs(x: f32) -> f32 { if x < 0.0 { -x } else { x } }

/// What a case's output buffer must hold.
enum Want {
    /// Bit for bit.
    Exact(Vec<u32>),
    /// f32 within 1e-5 of |want| floored at the given value (1e-3 = relative,
    /// 1.0 = absolute): reductions and MUFU.
    Close(Vec<u32>, f32),
    /// Stage V4 shader-language cases: several bindings, a tolerance per word
    /// (`sex_bobbin::samples::lang::close`).
    Lang(Vec<(usize, Vec<u32>, Vec<f32>)>),
}

/// The float library the shader-language references use (libm, as on the host).
struct LibmMath;
impl sex_bobbin::samples::lang::FloatMath for LibmMath {
    fn floor(&self, x: f32) -> f32 { libm::floorf(x) }
    fn ceil(&self, x: f32) -> f32 { libm::ceilf(x) }
    fn trunc(&self, x: f32) -> f32 { libm::truncf(x) }
    fn fma(&self, a: f32, b: f32, c: f32) -> f32 { libm::fmaf(a, b, c) }
    fn powf(&self, x: f32, y: f32) -> f32 { libm::powf(x, y) }
    fn ln(&self, x: f32) -> f32 { libm::logf(x) }
    fn exp2(&self, x: f32) -> f32 { libm::exp2f(x) }
    fn log2(&self, x: f32) -> f32 { libm::log2f(x) }
    fn sqrt(&self, x: f32) -> f32 { libm::sqrtf(x) }
    fn tanh(&self, x: f32) -> f32 { libm::tanhf(x) }
    fn atan2(&self, y: f32, x: f32) -> f32 { libm::atan2f(y, x) }
    fn sin(&self, x: f32) -> f32 { libm::sinf(x) }
    fn cos(&self, x: f32) -> f32 { libm::cosf(x) }
}

struct Case {
    name: &'static str,
    /// SPIR-V for Bobbin to compile here, or a kernel Bobbin wrote in machine code.
    spirv: Vec<u32>,
    built: Option<sex_bobbin::Kernel>,
    /// Initial contents of each binding.
    buffers: Vec<Vec<u32>>,
    push: Vec<u32>,
    groups: [u32; 3],
    /// (binding, first word) of the output and what it must be.
    out: (usize, usize),
    want: Want,
    /// Slots whose GPU address follows `push` as (low, high) words (buffer device
    /// addresses).
    addresses: Vec<usize>,
    /// The shader-language case, when it binds images: its texel layouts and samplers.
    images: Option<sex_bobbin::samples::lang::Case>,
}

/// The GPU address the layout below gives slot `slot` (256-byte aligned from `gpu0`).
fn root_buffer_va(gpu0: u64, buffers: &[Vec<u32>], slot: usize) -> u64 {
    gpu0 + buffers[..slot].iter().map(|b| ((b.len() * 4) as u64 + 255) & !255).sum::<u64>()
}

fn spv(b: &[u8]) -> Vec<u32> { sex_bobbin::spirv::words_from_bytes(b).unwrap_or_else(|| stop("spirv", "bytes")) }

fn half_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => { let v = (m as f32) * f32::from_bits(0x3380_0000); return if sign != 0 { -v } else { v }; }
        (31, 0) => sign | 0x7f80_0000,
        // HADD2.F32 turns any NaN into NVIDIA's canonical 0x7fffffff (x17 v510).
        (31, _) => 0x7fff_ffff,
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

fn cases() -> Vec<Case> {
    use sex_bobbin::samples as s;
    let mut v = Vec::new();
    // vector_add: c = a + b over 1000 of 1024.
    let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..1024).map(|i| 3.0 - i as f32).collect();
    v.push(Case { addresses: vec![], images: None, name: "vector_add", built: None, spirv: s::vector_add(),
        buffers: vec![a.iter().map(|x| x.to_bits()).collect(), b.iter().map(|x| x.to_bits()).collect(), vec![0xdead_beef; 1024]],
        push: vec![1000], groups: [16, 1, 1], out: (2, 0),
        want: Want::Exact((0..1024).map(|i| if i < 1000 { (a[i] + b[i]).to_bits() } else { 0xdead_beef }).collect()) });
    // saxpy: y = fma(2.5, x, y) over 300 of 384 (f64 product then f32: within 1 ulp of fma).
    let x: Vec<f32> = (0..384).map(|i| (i as f32) * 0.013 - 2.0).collect();
    let y: Vec<f32> = (0..384).map(|i| i as f32 / 7.0).collect();
    v.push(Case { addresses: vec![], images: None, name: "saxpy", built: None, spirv: s::saxpy(),
        buffers: vec![x.iter().map(|t| t.to_bits()).collect(), y.iter().map(|t| t.to_bits()).collect()],
        push: vec![300, 2.5f32.to_bits()], groups: [3, 1, 1], out: (1, 0),
        want: Want::Close((0..384).map(|i| if i < 300 { ((2.5f64 * x[i] as f64 + y[i] as f64) as f32).to_bits() } else { y[i].to_bits() }).collect(), 1e-3) });
    // int_mix: shifts, xor, and, or, multiply, subtract.
    let xi: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(2654435761)).collect();
    v.push(Case { addresses: vec![], images: None, name: "int_mix", built: None, spirv: s::int_mix(), buffers: vec![xi.clone(), vec![0; 256]], push: vec![], groups: [8, 1, 1], out: (1, 0),
        want: Want::Exact(xi.iter().map(|&t| ((t << 3) ^ (t >> 1)) & 0xff | t.wrapping_mul(7).wrapping_sub(5)).collect()) });
    // udiv_umod: division edges including divisors of 2^31 and up.
    let pairs: Vec<(u32, u32)> = (0..64u32).map(|i| {
        ([0, 1, 7, 100, 0xffff_ffff, 0x8000_0000, 0xfffe_0001, 12345678][(i % 8) as usize],
         [1, 2, 3, 7, 0x8000_0000, 0xffff_ffff, 0x8000_0001, 65536][(i / 8) as usize])
    }).collect();
    let mut want = vec![0u32; 128];
    for (i, (a, b)) in pairs.iter().enumerate() { want[i] = a / b; want[i + 64] = a % b; }
    v.push(Case { addresses: vec![], images: None, name: "udiv_umod", built: None, spirv: s::udiv_umod(),
        buffers: vec![pairs.iter().map(|p| p.0).collect(), pairs.iter().map(|p| p.1).collect(), vec![0; 128]],
        push: vec![], groups: [1, 1, 1], out: (2, 0), want: Want::Exact(want) });
    // residue_gemm: one Ozaki slice, 13 x 11 times 11 x 9, residues mod 251.
    let (m, n, kd) = (13usize, 9usize, 11usize);
    let r = |t: usize| ((t.wrapping_mul(2654435761) >> 7) % 251) as i32 - 125;
    let ra: Vec<i32> = (0..m * kd).map(r).collect();
    let rb: Vec<i32> = (0..kd * n).map(|t| r(t + 1000)).collect();
    let mut want = vec![0xdead_beefu32; m * n + 64];
    for i in 0..m { for j in 0..n { want[i * n + j] = (0..kd).map(|t| ra[i * kd + t] * rb[t * n + j]).sum::<i32>() as u32; } }
    v.push(Case { addresses: vec![], images: None, name: "residue_gemm", built: None, spirv: s::residue_gemm(),
        buffers: vec![ra.iter().map(|&t| t as u32).collect(), rb.iter().map(|&t| t as u32).collect(), vec![0xdead_beef; m * n + 64]],
        push: vec![(m * n) as u32, n as u32, kd as u32], groups: [2, 1, 1], out: (2, 0), want: Want::Exact(want) });
    // Zebra's five AI kernels against Zebra's CPU references.
    let input = words(include_bytes!("../../../crates/sex-satin/tests/zebra/dequant_q4k.in.bin"));
    let want = words(include_bytes!("../../../crates/sex-satin/tests/zebra/dequant_q4k.out.bin"));
    let nq = want.len();
    v.push(Case { addresses: vec![], images: None, name: "zebra_dequant_q4k", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/dequant_q4k.spv")),
        buffers: vec![input, vec![0; nq]], push: vec![nq as u32], groups: [(nq as u32).div_ceil(256), 1, 1], out: (1, 0), want: Want::Exact(want) });
    let x = words(include_bytes!("../../../crates/sex-satin/tests/zebra/rope.x.in.bin"));
    let freq = words(include_bytes!("../../../crates/sex-satin/tests/zebra/rope.freq.bin"));
    for (mode, name, want) in [
        (0u32, "zebra_rope_mode0", words(include_bytes!("../../../crates/sex-satin/tests/zebra/rope.mode0.out.bin"))),
        (1, "zebra_rope_mode1", words(include_bytes!("../../../crates/sex-satin/tests/zebra/rope.mode1.out.bin"))),
    ] {
        v.push(Case { addresses: vec![], images: None, name, built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/rope.spv")),
            buffers: vec![x.clone(), freq.clone()], push: vec![4, 64, 64, 37, mode], groups: [(4u32 * 64 / 2).div_ceil(64), 1, 1],
            out: (0, 0), want: Want::Close(want, 1.0) });
    }
    let x = words(include_bytes!("../../../crates/sex-satin/tests/zebra/rms_norm.x.in.bin"));
    let w = words(include_bytes!("../../../crates/sex-satin/tests/zebra/rms_norm.w.in.bin"));
    let n2 = x.len();
    v.push(Case { addresses: vec![], images: None, name: "zebra_rms_norm", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/rms_norm.spv")),
        buffers: vec![x, w, vec![0; n2]], push: vec![1000, 1e-5f32.to_bits()], groups: [2, 1, 1], out: (2, 0),
        want: Want::Close(words(include_bytes!("../../../crates/sex-satin/tests/zebra/rms_norm.out.bin")), 1e-3) });
    v.push(Case { addresses: vec![], images: None, name: "zebra_softmax", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/softmax.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/softmax.in.bin"))], push: vec![700, 768], groups: [3, 1, 1],
        out: (0, 0), want: Want::Close(words(include_bytes!("../../../crates/sex-satin/tests/zebra/softmax.out.bin")), 1e-3) });
    let mut want = words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q4k.out.bin"));
    want.extend([0, 0]);
    v.push(Case { addresses: vec![], images: None, name: "zebra_matvec_q4k", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q4k.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q4k.w.in.bin")),
                      words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q4k.x.in.bin")), vec![0; 8]],
        push: vec![512, 6], groups: [2, 1, 1], out: (2, 0), want: Want::Close(want, 1e-3) });
    // The rest of Zebra's decoder layer (xirtus/zebra c56ae5b).
    let mut want = words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q6k.out.bin"));
    want.extend([0, 0]);
    v.push(Case { addresses: vec![], images: None, name: "zebra_matvec_q6k", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q6k.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q6k.w.in.bin")),
                      words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_q6k.x.in.bin")), vec![0; 8]],
        push: vec![512, 6], groups: [2, 1, 1], out: (2, 0), want: Want::Close(want, 1e-3) });
    let mut want = words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_a4.out.bin"));
    want.extend([0, 0]);
    v.push(Case { addresses: vec![], images: None, name: "zebra_matvec_a4", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_a4.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_a4.w.in.bin")),
                      words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_a4.x.in.bin")), vec![0; 8]],
        push: vec![512, 6], groups: [2, 1, 1], out: (2, 0), want: Want::Close(want, 1e-3) });
    // Every MLX affine layout runs through one kernel; the suite takes Fnords' 4-bit/64 BF16.
    let mut want = words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_affine.4_64_1.out.bin"));
    want.extend([0, 0]);
    v.push(Case { addresses: vec![], images: None, name: "zebra_matvec_affine", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_affine.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_affine.4_64_1.w.in.bin")),
                      words(include_bytes!("../../../crates/sex-satin/tests/zebra/matvec_affine.x.in.bin")), vec![0; 8]],
        push: vec![512, 6, 4, 64, 1], groups: [2, 1, 1], out: (2, 0), want: Want::Close(want, 1e-3) });
    v.push(Case { addresses: vec![], images: None, name: "zebra_kv_store", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/kv_store.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/kv_store.k.in.bin")), words(include_bytes!("../../../crates/sex-satin/tests/zebra/kv_store.v.in.bin")), vec![0; 256], vec![0; 256]],
        push: vec![128, 256], groups: [2, 1, 1], out: (2, 0), want: Want::Exact(words(include_bytes!("../../../crates/sex-satin/tests/zebra/kv_store.kc.exact.bin"))) });
    let kc = words(include_bytes!("../../../crates/sex-satin/tests/zebra/attention.kc.in.bin"));
    let vc = words(include_bytes!("../../../crates/sex-satin/tests/zebra/attention.vc.in.bin"));
    v.push(Case { addresses: vec![], images: None, name: "zebra_attention", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/attention.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/attention.q.in.bin")), kc, vc, vec![0; 4 * 320], vec![0; 256]],
        // head_dim, group, kv_dim, n, stride, scale, off
        push: vec![64, 2, 128, 300, 320, 0.125f32.to_bits(), 64], groups: [4, 1, 1], out: (4, 0),
        want: Want::Close(words(include_bytes!("../../../crates/sex-satin/tests/zebra/attention.out.bin")), 0.1) });
    v.push(Case { addresses: vec![], images: None, name: "zebra_silu_mul", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/zebra/silu_mul.spv")),
        buffers: vec![words(include_bytes!("../../../crates/sex-satin/tests/zebra/silu_mul.g.in.bin")), words(include_bytes!("../../../crates/sex-satin/tests/zebra/silu_mul.u.in.bin"))],
        push: vec![1000], groups: [4, 1, 1], out: (0, 0), want: Want::Close(words(include_bytes!("../../../crates/sex-satin/tests/zebra/silu_mul.out.bin")), 1e-3) });
    // Regressions: a predicated copy in a loop; unrolling, folding, fusing and halves.
    let mut want = vec![0u32; 128];
    for g in 0..32u32 { want[g as usize] = 10 + g; for i in 0..3u32 { want[(32 + g * 3 + i) as usize] = i + 10 + g; } }
    v.push(Case { addresses: vec![], images: None, name: "pred_copy_in_loop", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/regress/pred_copy_in_loop.spv")),
        buffers: vec![vec![0; 128]], push: vec![], groups: [1, 1, 1], out: (0, 0), want: Want::Exact(want) });
    let xs: Vec<f32> = (0..128).map(|i| (i % 7) as f32 - 3.0).chain([1.0 + 1.0 / 4096.0, 1.0 + 1.0 / 4096.0, -1.0]).collect();
    let halves = [0x3c00u16, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x03ff, 0x7bff, 0x7e00];
    let hs: Vec<u32> = (0..32).map(|g| halves[g % 8] as u32 | (halves[(g + 3) % 8] as u32) << 16).collect();
    let p = xs[128] * xs[129] + xs[130];
    let mut want = vec![0u32; 32 * 7];
    for g in 0..32usize {
        let sx: f32 = (0..4).map(|k| xs[g * 4 + k] * (k + 1) as f32).sum();
        let t = (0..4).rev().fold(0.0f32, |t, k| t * 2.0 + xs[g * 4 + k]);
        let u: f32 = (0..12).map(|k| xs[(g + k) & 127]).sum();
        let row = [sx, t, u, half_bits_to_f32(halves[g % 8]), half_bits_to_f32(halves[(g + 3) % 8]), p, 4.0];
        for (n, w) in row.iter().enumerate() { want[g * 7 + n] = w.to_bits(); }
    }
    v.push(Case { addresses: vec![], images: None, name: "unroll_fold_fuse", built: None, spirv: spv(include_bytes!("../../../crates/sex-satin/tests/regress/unroll_fold_fuse.spv")),
        buffers: vec![xs.iter().map(|t| t.to_bits()).collect(), hs, vec![0; 32 * 7]], push: vec![], groups: [1, 1, 1],
        out: (2, 0), want: Want::Exact(want) });
    // Tensor cores: an int8 Ozaki-style slice (IMMA) and an f16 GEMM (HMMA), machine
    // code from Bobbin's sm_86 emitter; inputs as in Satin's simulator tests.
    let (m, n, kd) = (32usize, 24usize, 64usize);
    let r8 = |t: usize| (((t.wrapping_mul(2654435761) >> 7) % 251) as i32 - 125) as i8;
    let a8: Vec<i8> = (0..m * kd).map(r8).collect();
    let b8: Vec<i8> = (0..n * kd).map(|i| r8(i + 5000)).collect();
    let pack8 = |v: &[i8]| -> Vec<u32> { v.chunks(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect() };
    let mut want = vec![0u32; m * n];
    for i in 0..m { for j in 0..n { want[i * n + j] = (0..kd).map(|t| a8[i * kd + t] as i32 * b8[j * kd + t] as i32).sum::<i32>() as u32; } }
    v.push(Case { addresses: vec![], images: None, name: "imma_tile", spirv: Vec::new(), built: sex_bobbin::imma::tile_mma(sex_bobbin::imma::Mma::S8, 2),
        buffers: vec![pack8(&a8), pack8(&b8), vec![0xdead_beef; m * n]], push: vec![kd as u32, n as u32],
        groups: [(n / 8) as u32, (m / 16) as u32, 1], out: (2, 0), want: Want::Exact(want) });
    let (m, n, kd) = (32usize, 16usize, 48usize);
    let val = |t: usize| ((t.wrapping_mul(2654435761) >> 9) % 15) as i32 - 7;
    let to_half = |v: i32| -> u16 {
        if v == 0 { return 0; }
        let a = v.unsigned_abs(); let e = 31 - a.leading_zeros(); let man = (a << (10 - e)) & 0x3ff;
        ((v < 0) as u16) << 15 | ((e + 15) as u16) << 10 | man as u16
    };
    let ah: Vec<i32> = (0..m * kd).map(val).collect();
    let bh: Vec<i32> = (0..n * kd).map(|i| val(i + 777)).collect();
    let pack16 = |v: &[i32]| -> Vec<u32> { v.chunks(2).map(|c| to_half(c[0]) as u32 | (to_half(c[1]) as u32) << 16).collect() };
    let mut want = vec![0u32; m * n];
    for i in 0..m { for j in 0..n { want[i * n + j] = ((0..kd).map(|t| ah[i * kd + t] * bh[j * kd + t]).sum::<i32>() as f32).to_bits(); } }
    v.push(Case { addresses: vec![], images: None, name: "hmma_tile", spirv: Vec::new(), built: sex_bobbin::imma::tile_mma(sex_bobbin::imma::Mma::F16, 3),
        buffers: vec![pack16(&ah), pack16(&bh), vec![0xdead_beef; m * n]], push: vec![(kd * 2) as u32, n as u32],
        groups: [(n / 8) as u32, (m / 16) as u32, 1], out: (2, 0), want: Want::Exact(want) });
    // Stage V4: the shader language (select, phi, logic, signed math, conversions,
    // GLSL.std.450, nested control flow, vectors, atomics). One workgroup of 64.
    for mut c in sex_bobbin::samples::lang::cases(&LibmMath) {
        let take = core::mem::take::<Vec<u32>>;
        v.push(Case { name: c.name, built: None, spirv: take(&mut c.spirv), buffers: core::mem::take(&mut c.buffers), push: vec![], groups: [1, 1, 1],
            out: (0, 0), want: Want::Lang(core::mem::take(&mut c.checks)), addresses: core::mem::take(&mut c.addresses),
            images: (!c.images.is_empty()).then_some(c) });
    }
    // half_math: f16 loads, HADD2/HMUL2/HFMA2, -q stored as f16, float(q) + float(x - y) * 0.5.
    let h = sex_bobbin::tensor::f32_to_f16;
    let hf = sex_bobbin::tensor::f16_to_f32;
    let hx: Vec<u16> = (0..256).map(|i| h((i as f32 - 100.0) * 0.125)).collect();
    let hy: Vec<u16> = (0..256).map(|i| h(1.5 - (i % 17) as f32 * 0.25)).collect();
    let pack = |v: &[u16]| -> Vec<u32> { v.chunks(2).map(|c| c[0] as u32 | (c[1] as u32) << 16).collect() };
    let want: Vec<u32> = (0..256).map(|i| {
        if i >= 200 { return 0xdead_beef; }
        let (x, y) = (hf(hx[i]), hf(hy[i]));
        let s = hf(h(x + y));
        let p = hf(h(s * x));
        let q = hf(h(p * y + s)); // exact in f32 for these inputs, so one rounding
        let d = hf(h(x - y));
        (q + d * 0.5).to_bits()
    }).collect();
    v.push(Case { addresses: vec![], images: None, name: "half_math", built: None, spirv: s::half_math(),
        buffers: vec![pack(&hx), pack(&hy), vec![0xdead_beef; 128], vec![0xdead_beef; 256]],
        push: vec![200], groups: [4, 1, 1], out: (3, 0), want: Want::Exact(want) });
    v
}

/// Satin's [`sex_satin::device::Queue`] over this run's loan and its v3 compute context.
struct V3Queue<'a> {
    /// The loan's address here, and the one it is bound at on the GPU.
    base: u64,
    va: u64,
    gpu: &'a Gpu,
    point: u64,
}

impl sex_satin::device::Queue for V3Queue<'_> {
    fn write(&mut self, va: u64, words: &[u32]) {
        let at = (self.base + (va - self.va)) as *mut u32;
        // SAFETY: the device's range lies inside this run's pinned loan.
        for (i, w) in words.iter().enumerate() { unsafe { at.add(i).write_volatile(*w); } }
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        let at = (self.base + (va - self.va)) as *const u32;
        // SAFETY: as above.
        for (i, w) in out.iter_mut().enumerate() { *w = unsafe { at.add(i).read_volatile() }; }
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.execute_while(va, words, &mut |_| true)
    }
    fn execute_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut dyn sex_satin::device::Queue) -> bool) -> Result<(), &'static str> {
        core::sync::atomic::fence(Ordering::SeqCst);
        let p = self.point;
        self.point += 1;
        let exec = ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, words as u64 * 4, 0, 0, 0, 0, 0] };
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [p, 0, 0, 0, 0, 0, 0] };
        let gpu = self.gpu;
        gpu.run_while(0, &[exec, seal], p, &mut || poll(self)).map(|_| ())
    }
}

/// This run's session with the GPU service: one context for work, one for binds, and the
/// two loans bound. A shader that the GPU refuses ends a session; [`Gpu::again`] starts
/// the next one over the same memory.
struct Gpu {
    /// The two loans' addresses here.
    base: u64,
    area_base: Result<u64, &'static str>,
    /// The second one's, once the GPU has it too.
    area: Result<u64, &'static str>,
    area_object: u64,
    /// The RTX's own memory at [`OWN_VA`], if the session got any.
    own: Result<(), &'static str>,
    /// More of it at [`TARGETS_VA`], in compressed pages.
    targets: Result<(), &'static str>,
    epoch: u64,
    /// Token, ring page and status page.
    contexts: [(u64, u64, u64); 2],
    /// The last point sealed on the first context.
    point: u64,
}

fn seal(point: u64) -> ring::Record {
    ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] }
}

impl Gpu {
    /// The step that failed, and why, when there is no session.
    fn open(base: u64, area_base: Result<u64, &'static str>) -> Result<Gpu, (&'static str, &'static str)> {
        let at = |step: &'static str| move |why| (step, why);
        let epoch = call(v3::Call::Open).map_err(at("open"))?;
        let mut contexts = [(0u64, 0u64, 0u64); 2];
        for (context, engines) in contexts.iter_mut().zip([QUEUE_COMPUTE, v3::ENGINE_BIND]) {
            let token = match call(v3::Call::CtxCreate { epoch, engines }) {
                Err("unsupported") if engines == QUEUE_COMPUTE => call(v3::Call::CtxCreate { epoch, engines: v3::ENGINE_COMPUTE }),
                other => other,
            }.map_err(at("ctx_create"))?;
            let ring_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING }).map_err(at("ring_page"))?;
            let status_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS }).map_err(at("status_page"))?;
            *context = (token, ring_va, status_va);
        }
        let mut gpu = Gpu { base, area_base, area: Err("not_bound"), area_object: 0, own: Err("not_bound"), targets: Err("not_bound"), epoch, contexts, point: 0 };
        gpu.lend(base, PAGES, BIND_VA, 1)?;
        // If any step is refused the suite still runs, without what needs the area.
        gpu.area = area_base.and_then(|at| {
            gpu.area_object = gpu.lend(at, LOCAL_AREA_PAGES, LOCAL_AREA_VA, 2).map_err(|(step, _)| step)?;
            Ok(at)
        });
        let vram = |gpu: &Gpu, va: u64, kind: u32, point: u64| {
            let object = call(v3::Call::VramAlloc { epoch, pages: LOCAL_AREA_PAGES })?;
            let bind = ring::Record { op: ring::OP_BIND, flags: kind, w: [va, object, 0, LOCAL_AREA_BYTES, 0, 0, 0] };
            gpu.run(1, &[bind, seal(point)], point).map(|_| ())
        };
        gpu.own = vram(&gpu, OWN_VA, PTE_KIND, OWN_POINT);
        gpu.targets = vram(&gpu, TARGETS_VA, sex_satin::tiled::COMPRESSED_KIND, OWN_POINT + 1);
        Ok(gpu)
    }

    /// Pins pages of this program for the GPU and binds them at `va`: their object.
    fn lend(&self, at: u64, pages: u64, va: u64, point: u64) -> Result<u64, (&'static str, &'static str)> {
        let bytes = pages * 4096;
        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
        if let Err(status) = sex_pdx::dma_lend::offer_to(GPU_PD, at, bytes, access) {
            sex_pdx::serial_record!("[bobbinsuite] offer status={:#x}", status);
            return Err(("offer", "kernel"));
        }
        let object = call(v3::Call::MemPin { epoch: self.epoch, address: at, pages }).map_err(|why| ("mem_pin", why))?;
        let bind = ring::Record { op: ring::OP_BIND, flags: PTE_KIND, w: [va, object, 0, bytes, 0, 0, 0] };
        self.run(1, &[bind, seal(point)], point).map_err(|why| ("bind", why))?;
        Ok(object)
    }

    /// A new session after a fault, on whatever queue the service has working by then.
    fn again(&mut self) {
        let t0 = sex_pdx::get_ticks();
        let _ = call(v3::Call::Close { epoch: self.epoch });
        loop {
            match Gpu::open(self.base, self.area_base) {
                Ok(gpu) => {
                    sex_pdx::serial_record!("[bobbinsuite] session again ms={} area={:?}", sex_pdx::get_ticks().saturating_sub(t0), gpu.area.is_ok());
                    *self = gpu;
                    return;
                }
                Err((step, why)) if sex_pdx::get_ticks().saturating_sub(t0) > 15_000 => stop(step, why),
                Err(_) => {
                    // Not this program's yet, or half open.
                    let wait = sex_pdx::get_ticks();
                    while sex_pdx::get_ticks().saturating_sub(wait) < 250 { sex_pdx::sys_yield(); }
                }
            }
        }
    }

    fn run(&self, n: usize, records: &[ring::Record], point: u64) -> Result<u64, &'static str> {
        self.run_while(n, records, point, &mut || true)
    }

    fn run_while(&self, n: usize, records: &[ring::Record], point: u64, poll: &mut dyn FnMut() -> bool) -> Result<u64, &'static str> {
        let (token, ring_va, status_va) = self.contexts[n];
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
        let kicked = sex_pdx::get_ticks();
        while !poll() && sex_pdx::get_ticks().saturating_sub(kicked) < 5_000 { core::hint::spin_loop(); }
        let mut answer = Err("timeout");
        for _ in 0..10 {
            answer = call(v3::Call::WaitPoint { context: token, point });
            if answer != Ok(v3::WAIT_AGAIN) { break; }
        }
        let completed = unsafe { core::ptr::addr_of!((*status).completed).read_volatile() };
        let lost = unsafe { core::ptr::addr_of!((*status).lost).read_volatile() };
        if answer != Ok(v3::WAIT_DONE) {
            sex_pdx::serial_record!("[bobbinsuite] context={} wait={:?} completed={} lost={}", n, answer, completed, lost);
            return Err(if lost != 0 { "lost" } else { "not_completed" });
        }
        Ok(completed)
    }
}

/// Runs `f` on a new device over the big loan: what it returned, or a name for what went
/// wrong. A fault costs the session, not the cases after it.
fn on_device<T: Default>(gpu: &mut Gpu, case: &str, bytes: u64, f: impl FnOnce(&mut Device<&mut V3Queue>) -> Result<T, Error>) -> (T, &'static str) {
    let base = match gpu.area {
        Ok(base) => base,
        Err(why) => return (T::default(), why),
    };
    let mut q = V3Queue { base, va: LOCAL_AREA_VA, gpu, point: gpu.point + 1 };
    let r = Device::new(&mut q, LOCAL_AREA_VA, bytes, NO_LOCAL).and_then(|mut dev| f(&mut dev));
    let point = q.point - 1;
    gpu.point = point;
    match r {
        Ok(r) => (r, "none"),
        Err(e) => {
            sex_pdx::serial_record!("[bobbinsuite] case={} error={:?}", case, e);
            if matches!(e, Error::Queue(_) | Error::Fence { .. }) { gpu.again(); }
            (T::default(), "device")
        }
    }
}

/// Returns how many output values were wrong.
fn satin_api(q: &mut V3Queue, setup: push::ComputeSetup) -> Result<usize, &'static str> {
    let mut dev = Device::new(q, BIND_VA, LOCAL_AT, setup).map_err(|_| "device")?;
    let add = dev.create_pipeline(&sex_bobbin::samples::vector_add()).map_err(|_| "pipeline_add")?;
    let saxpy = dev.create_pipeline(&sex_bobbin::samples::saxpy()).map_err(|_| "pipeline_saxpy")?;
    let n = 1000usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..n).map(|i| 7.0 - i as f32).collect();
    let bytes = (n * 4) as u64;
    let mut bufs = [sex_satin::device::Buffer { va: 0, bytes: 0 }; 4];
    for x in bufs.iter_mut() { *x = dev.create_buffer(bytes).map_err(|_| "buffer")?; }
    let [ba, bb, bc, bd] = bufs;
    dev.write(&ba, 0, &a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).map_err(|_| "write")?;
    dev.write(&bb, 0, &b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).map_err(|_| "write")?;
    dev.write(&bd, 0, &vec![1.5f32.to_bits(); n]).map_err(|_| "write")?;
    let before = dev.used();
    for _ in 0..3 {
        let mut c = dev.commands();
        c.dispatch(&mut dev, &add, &[&ba, &bb, &bc], &[n as u32], [(n as u32).div_ceil(add.kernel.local_size[0]), 1, 1]).map_err(|_| "record_add")?;
        c.dispatch(&mut dev, &saxpy, &[&bc, &bd], &[n as u32, 2.0f32.to_bits()], [(n as u32).div_ceil(saxpy.kernel.local_size[0]), 1, 1]).map_err(|_| "record_saxpy")?;
        match dev.submit(c) {
            Ok(()) => {}
            Err(sex_satin::device::Error::Queue(e)) => return Err(e),
            Err(sex_satin::device::Error::Fence { got, .. }) => {
                sex_pdx::serial_record!("[bobbinsuite] case=satin_api fence_got={:#x}", got);
                return Err("fence");
            }
            Err(_) => return Err("submit"),
        }
        if dev.used() != before { return Err("leak"); }
    }
    let mut d = vec![0u32; n];
    dev.read(&bd, 0, &mut d).map_err(|_| "read")?;
    let mut wrong = 0;
    for i in 0..n {
        let c = a[i] + b[i];
        let mut want = 1.5f32;
        for _ in 0..3 { want = 2.0 * c + want; } // 2c is exact, so FFMA rounds the same
        if d[i] != want.to_bits() {
            if wrong == 0 { sex_pdx::serial_record!("[bobbinsuite] case=satin_api first_wrong i={} got={:#010x} want={:#010x}", i, d[i], want.to_bits()); }
            wrong += 1;
        }
    }
    Ok(wrong)
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let started = sex_pdx::get_ticks();
    let mut cases = cases();
    // One grow call grants at most MAX_PAGES_PER_CALL pages; they follow each other, so the
    // last call's end closes the whole.
    let grow = |pages: u64| -> Result<u64, &'static str> {
        let mut left = pages;
        let mut end = 0;
        while left > 0 {
            let n = left.min(sex_pdx::program_memory::MAX_PAGES_PER_CALL);
            end = sex_pdx::program_memory::grow(n).map_err(|_| "grow")?.end();
            left -= n;
        }
        Ok(end - pages * 4096)
    };
    let base = grow(PAGES).unwrap_or_else(|_| stop("grow", "refused"));
    let word = |off: u64| (base + off) as *mut u32;
    let gpu_at = |off: u64| BIND_VA + off;
    // SAFETY: this run's own fresh pages; the GPU sees them only after the pin below.
    unsafe { core::ptr::write_bytes(base as *mut u8, 0, BYTES as usize); }
    let area = grow(LOCAL_AREA_PAGES);
    // What is left, after the memory that the cases can't do without.
    match grow(MORE_HEAP_PAGES) {
        // SAFETY: fresh pages that nothing else is told about.
        Ok(at) => { unsafe { HEAP.lock().claim(at as *mut u8, MORE_HEAP_PAGES as usize * 4096) }; }
        Err(_) => sex_pdx::serial_record!("[bobbinsuite] heap={} no_more", HEAP_BYTES),
    }
    let mut gpu = Gpu::open(base, area).unwrap_or_else(|(step, why)| stop(step, why));
    match gpu.area {
        Ok(_) => sex_pdx::serial_record!("[bobbinsuite] local_area va={:#x} bytes={} tpcs={}", LOCAL_AREA_VA, LOCAL_AREA_BYTES, LOCAL_TPCS),
        Err(why) => sex_pdx::serial_record!("[bobbinsuite] local_area refused step={}", why),
    }
    let exec = |at: u64, n: usize| ring::Record { op: ring::OP_EXEC, flags: 0, w: [gpu_at(at), (n * 4) as u64, 0, 0, 0, 0, 0] };
    let mut passed = 0usize;
    let mut skipped = 0usize;
    for case in cases.iter_mut() {
        let t0 = sex_pdx::get_ticks();
        let k = match case.built.take() {
            Some(k) => k,
            None => match sex_bobbin::compile(&case.spirv) {
                Ok(k) => k,
                Err(_) => { sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=compile", case.name); continue; }
            },
        };
        let compile_ms = sex_pdx::get_ticks().saturating_sub(t0);
        // This loan has no room for NVK's local-memory area (per TPC, times 20 TPCs), so a
        // kernel that uses local memory (spills, function-local arrays) would fault. Skip it
        // and leave it out of the count: it needs Satin Device memory, not this loan.
        // A kernel with local memory (spills, function-local arrays) needs NVK's area for
        // every TPC; without the area loan, or past its size, it is skipped and left out
        // of the count.
        let per_tpc = qmd::local_per_tpc(k.local_bytes);
        if k.local_bytes > 0 && (gpu.area.is_err() || per_tpc * LOCAL_TPCS > LOCAL_AREA_BYTES) {
            sex_pdx::serial_record!("[bobbinsuite] case={} result=skip reason=local_memory local_bytes={}", case.name, k.local_bytes);
            skipped += 1;
            continue;
        }
        let setup = if k.local_bytes > 0 {
            push::ComputeSetup { local_memory: LOCAL_AREA_VA, local_memory_bytes: LOCAL_AREA_BYTES, local_per_tpc: per_tpc, max_sm_count: MAX_SM_COUNT }
        } else {
            NO_LOCAL
        };
        if k.bytes.len() as u64 > ROOT1_AT - PROGRAM1_AT {
            sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=code_too_big bytes={}", case.name, k.bytes.len());
            continue;
        }
        // Lay the buffers out from DATA_AT, 256-byte aligned; cases too big for that
        // (attention over a KV cache) and with no local memory use the local-area loan.
        let need: u64 = case.buffers.iter().map(|b| ((b.len() * 4) as u64 + 255) & !255).sum();
        let (cpu0, gpu0, end) = match gpu.area {
            Ok(la) if need > DATA_END - DATA_AT && k.local_bytes == 0 => (la, LOCAL_AREA_VA, LOCAL_AREA_BYTES),
            _ => (base + DATA_AT, gpu_at(DATA_AT), DATA_END - DATA_AT),
        };
        let mut at = 0u64;
        let mut root = Root::default();
        let mut addrs = Vec::new();
        let mut fits = true;
        for (i, buf) in case.buffers.iter().enumerate() {
            let bytes = (buf.len() * 4) as u64;
            if at + bytes > end { fits = false; break; }
            if root.set_buffer(i as u32, gpu0 + at, bytes as u32).is_err() { fits = false; break; }
            addrs.push(cpu0 + at);
            at = (at + bytes + 255) & !255;
        }
        let mut push = case.push.clone();
        for &slot in &case.addresses {
            let va = root_buffer_va(gpu0, &case.buffers, slot);
            push.extend([va as u32, (va >> 32) as u32]);
        }
        if !fits || root.set_push(0, &push).is_err() {
            sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=layout", case.name);
            continue;
        }
        // Entry 0 of each pool stays empty, so a missing handle reads no image.
        let pools = match case.images.as_ref().map(|c| {
            sex_satin::image::case_pools(c, &k, &mut root, |n| gpu0 + (addrs[n] - cpu0))
        }) {
            None => None,
            Some(Ok((h, s))) if h.len() * 4 <= POOL_BYTES && s.len() * 4 <= POOL_BYTES => Some((h, s)),
            Some(_) => {
                sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=images", case.name);
                continue;
            }
        };
        root.set_groups(case.groups);
        let mut qmd1 = match qmd::build(&qmd::Launch {
            program: gpu_at(PROGRAM1_AT), regs: k.regs, local_size: k.local_size, groups: case.groups,
            shared_bytes: k.shared_bytes, barriers: k.barriers,
            root: gpu_at(ROOT1_AT), root_bytes: sex_bobbin::abi::ROOT_SIZE, release: None,
        }) {
            Ok(q) => q,
            Err(_) => { sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=qmd", case.name); continue; }
        };
        if qmd::set_local_bytes(&mut qmd1, k.local_bytes).is_err() {
            sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=qmd_local", case.name);
            continue;
        }
        gpu.point += 1;
        let point = gpu.point;
        let fence_word = FENCE_BASE + point as u32;
        let mut pw = [0u32; 64];
        let mut p = Push::new(&mut pw);
        let textures = |p: &mut Push| match &pools {
            None => true,
            Some((h, s)) => push::texture_pools(p, &push::TexturePools {
                header_pool: gpu_at(HEADERS_AT), headers: h.len() as u32 / 8,
                sampler_pool: gpu_at(SAMPLERS_AT), samplers: s.len() as u32 / 8,
            }).is_ok() && push::invalidate_textures(p).is_ok(),
        };
        let built = push::compute_setup(&mut p, &setup).is_ok()
            && textures(&mut p)
            && push::dispatch(&mut p, gpu_at(QMD1_AT)).is_ok()
            && push::release_semaphore(&mut p, gpu_at(FENCE1_AT), fence_word).is_ok();
        if !built { stop("push", case.name); }
        let len = p.len();
        // SAFETY: this run's pinned pages; the GPU reads them only after the kick below.
        unsafe {
            core::ptr::write_bytes((base + PROGRAM1_AT) as *mut u8, 0, (DATA_END - PROGRAM1_AT) as usize);
            for (i, w) in pw[..len].iter().enumerate() { word(PUSH1_AT).add(i).write_volatile(*w); }
            for (i, c) in k.bytes.chunks_exact(4).enumerate() {
                word(PROGRAM1_AT).add(i).write_volatile(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            for (i, w) in root.0.iter().enumerate() { word(ROOT1_AT).add(i).write_volatile(*w); }
            for (i, w) in qmd1.0.iter().enumerate() { word(QMD1_AT).add(i).write_volatile(*w); }
            if let Some((h, s)) = &pools {
                for (i, w) in h.iter().enumerate() { word(HEADERS_AT).add(i).write_volatile(*w); }
                for (i, w) in s.iter().enumerate() { word(SAMPLERS_AT).add(i).write_volatile(*w); }
            }
            for (buf, &cpu) in case.buffers.iter().zip(&addrs) {
                for (i, w) in buf.iter().enumerate() { (cpu as *mut u32).add(i).write_volatile(*w); }
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let t1 = sex_pdx::get_ticks();
        if let Err(e) = gpu.run(0, &[exec(PUSH1_AT, len), seal(point)], point) {
            sex_pdx::serial_record!("[bobbinsuite] case={} result=fail reason=gpu_{}", case.name, e);
            gpu.again();
            continue;
        }
        let gpu_ms = sex_pdx::get_ticks().saturating_sub(t1);
        let fence = unsafe { word(FENCE1_AT).read_volatile() };
        // Every check as (binding, first word, want, tolerance per word); EXACT = bits.
        use sex_bobbin::samples::lang::{close, EXACT};
        let checks: Vec<(usize, usize, &[u32], Vec<f32>)> = match &case.want {
            Want::Exact(w) => vec![(case.out.0, case.out.1, &w[..], vec![EXACT; w.len()])],
            Want::Close(w, fl) => vec![(case.out.0, case.out.1, &w[..], vec![*fl; w.len()])],
            Want::Lang(c) => c.iter().map(|(b, w, t)| (*b, 0, &w[..], t.clone())).collect(),
        };
        let (mut wrong, mut first_bad, mut worst, mut values) = (0usize, None, 0f32, 0usize);
        for (buf, first, want, tols) in &checks {
            let out = addrs[*buf];
            values += want.len();
            for (i, (&w, &tol)) in want.iter().zip(tols).enumerate() {
                let g = unsafe { (out as *const u32).add(first + i).read_volatile() };
                if tol > 0.0 {
                    let a = fabs(f(w));
                    let err = fabs(f(g) - f(w)) / if a > tol { a } else { tol };
                    if err > worst && err == err { worst = err; }
                }
                if !close(g, w, tol) { wrong += 1; if first_bad.is_none() { first_bad = Some((*buf * 100_000 + i, g, w)); } }
            }
        }
        let good = wrong == 0 && fence == fence_word;
        // Worst relative error in units of 1e-9 (no float printing needed).
        sex_pdx::serial_record!("[bobbinsuite] case={} result={} values={} wrong={} worst_e9={} bytes={} regs={} shared={} compile_ms={} gpu_ms={} fence_ok={}",
            case.name, if good { "pass" } else { "fail" }, values, wrong, (worst * 1e9) as u64, k.bytes.len(), k.regs,
            k.shared_bytes, compile_ms, gpu_ms, (fence == fence_word) as u8);
        if let Some((i, g, w)) = first_bad {
            sex_pdx::serial_record!("[bobbinsuite] case={} first_wrong i={} got={:#010x} want={:#010x}", case.name, i, g, w);
        }
        if good { passed += 1; }
    }
    // Satin's compute API (sex_satin::device) on the same queue: a device over the
    // loan's first 48 KiB, two pipelines, a command buffer with two dependent
    // dispatches (c = a + b, then d = 2c + d), submitted three times.
    let api_ok = {
        let t0 = sex_pdx::get_ticks();
        let mut q = V3Queue { base, va: BIND_VA, gpu: &gpu, point: gpu.point + 1 };
        // SAFETY: the cases are done; nothing on the GPU reads the loan any more.
        unsafe { core::ptr::write_bytes(base as *mut u8, 0, DATA_END as usize); }
        let r = satin_api(&mut q, NO_LOCAL);
        gpu.point = q.point - 1;
        if matches!(r, Err("lost" | "not_completed" | "fence")) { gpu.again(); }
        let (ok, wrong, why) = match r {
            Ok(wrong) => (wrong == 0, wrong, "none"),
            Err(why) => (false, 0, why),
        };
        sex_pdx::serial_record!("[bobbinsuite] case=satin_api result={} wrong={} error={} ms={}",
            if ok { "pass" } else { "fail" }, wrong, why, sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if api_ok { passed += 1; }
    // Images through the same API: stores in one dispatch, loads and texture fetches in
    // the next, twice over.
    // The texture pools take 40 KiB, so the device lives in the local-memory area, idle
    // by now.
    let images_ok = {
        let t0 = sex_pdx::get_ticks();
        let (wrong, why) = on_device(&mut gpu, "satin_images", LOCAL_AREA_BYTES, |dev| sex_satin::image_check::run(dev));
        let ok = why == "none" && wrong == 0;
        sex_pdx::serial_record!("[bobbinsuite] case=satin_images result={} wrong={} error={} ms={}",
            if ok { "pass" } else { "fail" }, wrong, why, sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if images_ok { passed += 1; }
    // Ray queries against the CPU's answers, then pictures made of rays, timed by the GPU.
    let rays_ok = {
        let t0 = sex_pdx::get_ticks();
        let ((wrong, ns, struck), why) = on_device(&mut gpu, "satin_rays", LOCAL_AREA_BYTES, |dev| {
            let wrong = sex_satin::rays_check::run(dev, false)?;
            let mut ns = [0; 2];
            let mut struck = 0;
            for (ns, sky) in ns.iter_mut().zip([0, 8]) {
                let p = sex_satin::rays_check::picture(dev, 1024, sky, false, &mut |t| { *ns = t; false })?;
                struck = p.pixels.iter().filter(|p| **p >> 24 != 0).count() as u64;
            }
            Ok((wrong, ns, struck))
        });
        let ok = why == "none" && (wrong.rays, wrong.leaks) == (0, 0);
        sex_pdx::serial_record!("[bobbinsuite] case=satin_rays result={} wrong={} leaks={} close={} first={:?} error={} ms={}",
            if ok { "pass" } else { "fail" }, wrong.rays, wrong.leaks, wrong.close, wrong.first, why, sex_pdx::get_ticks().saturating_sub(t0));
        // Eight more rays a struck pixel, for the sky: millions a second.
        let mrays = 8 * struck * 1000 / ns[1].saturating_sub(ns[0]).max(1);
        sex_pdx::serial_record!("[bobbinsuite] rays picture=1024x1024 struck={} us={} with_sky_us={} sky_mrays_per_s={}",
            struck, ns[0] / 1000, ns[1] / 1000, mrays);
        ok
    };
    if rays_ok { passed += 1; }
    // Textures of every shape, with mip levels, in the same place.
    let textures_ok = {
        let t0 = sex_pdx::get_ticks();
        let (wrong, why) = on_device(&mut gpu, "satin_textures", LOCAL_AREA_BYTES, |dev| sex_satin::texture_check::run(dev));
        let ok = why == "none" && wrong.none();
        for m in &wrong.misses {
            sex_pdx::serial_record!("[bobbinsuite] satin_textures miss {} vector={} at={:#x} word={} got={:#x} want={:#x} ({} {})",
                m.part, m.vector, m.at, m.word, m.got, m.want, f32::from_bits(m.got), f32::from_bits(m.want));
        }
        sex_pdx::serial_record!("[bobbinsuite] satin_textures rounded={} largest={} blending={}", wrong.rounded, wrong.rounding, wrong.blending);
        sex_pdx::serial_record!("[bobbinsuite] case=satin_textures result={} sampled={} vectors={:#x} loaded={} stored={} atomics={} gradients={} formats={} error={} ms={}",
            if ok { "pass" } else { "fail" }, wrong.sampled, wrong.sampled_mask, wrong.loaded, wrong.stored, wrong.atomics, wrong.gradients, wrong.formats, why,
            sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if textures_ok { passed += 1; }
    // Shaders that ask this program for things, and one that waits for its answer.
    let requests_ok = {
        let t0 = sex_pdx::get_ticks();
        let (r, why) = on_device(&mut gpu, "satin_requests", LOCAL_AREA_BYTES, |dev| sex_satin::request_check::run(dev, true));
        let ok = why == "none" && r.wrong == 0 && r.waited.is_some();
        sex_pdx::serial_record!("[bobbinsuite] case=satin_requests result={} wrong={} served={} during={} logged={} skipped={} dropped={} waited={:?} error={} ms={}",
            if ok { "pass" } else { "fail" }, r.wrong, r.served, r.during, r.logged, r.skipped, r.dropped, r.waited, why, sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if requests_ok { passed += 1; }
    // One memory: the end of the area bound a second time, at the very address it has
    // here, and a tree of Rust references in it walked by the GPU. A GPU service without
    // this rule refuses the bind, and may close the context over it.
    let shared_ok = {
        let t0 = sex_pdx::get_ticks();
        let at = gpu.area.map(|base| base + LOCAL_AREA_BYTES - SHARED_BYTES);
        let bound = at.and_then(|at| {
            let bind = ring::Record { op: ring::OP_BIND, flags: PTE_KIND, w: [at, gpu.area_object, LOCAL_AREA_BYTES - SHARED_BYTES, SHARED_BYTES, 0, 0, 0] };
            gpu.run(1, &[bind, seal(OWN_POINT + 2)], OWN_POINT + 2).map(|_| at)
        });
        match bound {
            Ok(at) => {
                // SAFETY: the area's last bytes, which the device below does not get; only
                // the shader uses them besides this slice, and `run` waits for it.
                let memory = unsafe { core::slice::from_raw_parts_mut(at as *mut u64, SHARED_BYTES as usize / 8) };
                let (wrong, why) = on_device(&mut gpu, "satin_same_pointers", LOCAL_AREA_BYTES - SHARED_BYTES, |dev| sex_satin::shared_check::run(dev, memory));
                let ok = why == "none" && wrong == 0;
                sex_pdx::serial_record!("[bobbinsuite] case=satin_same_pointers result={} at={:#x} wrong={} error={} ms={}",
                    if ok { "pass" } else { "fail" }, at, wrong, why, sex_pdx::get_ticks().saturating_sub(t0));
                ok
            }
            Err(why) => {
                skipped += 1;
                sex_pdx::serial_record!("[bobbinsuite] case=satin_same_pointers result=skip at={:#x} bind={}", at.unwrap_or(0), why);
                if at.is_ok() { gpu.again(); }
                false
            }
        }
    };
    if shared_ok { passed += 1; }
    // Triangles: a vertex and a pixel shader, depth, blending, textures, three passes.
    let drawing_ok = {
        let t0 = sex_pdx::get_ticks();
        let (r, why) = on_device(&mut gpu, "satin_triangles", LOCAL_AREA_BYTES, |dev| sex_satin::draw_check::run(dev));
        let ok = why == "none" && r.total() == 0;
        sex_pdx::serial_record!("[bobbinsuite] case=satin_triangles result={} scene={} depth={} posters={} linear={} targets={} samples={} resolved={} error={} ms={}",
            if ok { "pass" } else { "fail" }, r.scene, r.depth, r.posters, r.linear, r.targets, r.samples, r.resolved, why, sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if drawing_ok { passed += 1; }
    // Atomics on images of every shape.
    let atomics_ok = {
        let t0 = sex_pdx::get_ticks();
        let (wrong, why) = on_device(&mut gpu, "satin_image_atomics", LOCAL_AREA_BYTES, |dev| sex_satin::texture_check::run_atomics(dev));
        for m in &wrong.misses {
            sex_pdx::serial_record!("[bobbinsuite] satin_image_atomics miss {} vector={} at={:#x} word={} got={:#x} want={:#x}",
                m.part, m.vector, m.at, m.word, m.got, m.want);
        }
        let ok = why == "none" && wrong.none();
        sex_pdx::serial_record!("[bobbinsuite] case=satin_image_atomics result={} wrong={} error={} ms={}",
            if ok { "pass" } else { "fail" }, wrong.atomics, why, sex_pdx::get_ticks().saturating_sub(t0));
        ok
    };
    if atomics_ok { passed += 1; }
    // The same rays walked by the RTX's ray tracing cores: scene by scene against the
    // software walk, every kind of query against the CPU, then the pictures again.
    let cores_ok = {
        let t0 = sex_pdx::get_ticks();
        let (scenes, why_scenes) = on_device(&mut gpu, "satin_ray_cores", LOCAL_AREA_BYTES, |dev| {
            sex_satin::cores_check::run(dev, &mut |line| sex_pdx::serial_record!("[bobbinsuite] cores {}", line))
        });
        let (wrong, why) = on_device(&mut gpu, "satin_ray_cores", LOCAL_AREA_BYTES, |dev| sex_satin::rays_check::run(dev, true));
        let ok = (why_scenes, why) == ("none", "none") && (scenes, wrong.rays, wrong.leaks) == (0, 0, 0);
        sex_pdx::serial_record!("[bobbinsuite] case=satin_ray_cores result={} scenes_wrong={} error={} wrong={} leaks={} close={} first={:?} error={} ms={}",
            if ok { "pass" } else { "fail" }, scenes, why_scenes, wrong.rays, wrong.leaks, wrong.close, wrong.first, why, sex_pdx::get_ticks().saturating_sub(t0));
        // The same scenes in the RTX's own memory.
        let own = gpu.own;
        let (wrong, why) = on_device(&mut gpu, "satin_ray_cores", LOCAL_AREA_BYTES, |dev| {
            own.map_err(|_| Error::Bindings)?;
            dev.add_local(OWN_VA, LOCAL_AREA_BYTES)?;
            sex_satin::rays_check::run(dev, true)
        });
        let ok = ok && why == "none" && (wrong.rays, wrong.leaks) == (0, 0);
        sex_pdx::serial_record!("[bobbinsuite] cores own_memory={:?} wrong={} leaks={} error={}", own, wrong.rays, wrong.leaks, why);
        // By turns, so that heat and clocks weigh on all alike.
        for round in 0..2 {
            for (on_cores, own) in [(false, false), (true, false), (false, true), (true, true)] {
                let ((ns, struck), why) = on_device(&mut gpu, "satin_ray_cores", LOCAL_AREA_BYTES, |dev| {
                    if own { dev.add_local(OWN_VA, LOCAL_AREA_BYTES)?; }
                    let mut ns = [0; 2];
                    let mut struck = 0;
                    for (ns, sky) in ns.iter_mut().zip([0, 8]) {
                        let p = sex_satin::rays_check::picture(dev, 1024, sky, on_cores, &mut |t| { *ns = t; false })?;
                        struck = p.pixels.iter().filter(|p| **p >> 24 != 0).count() as u64;
                    }
                    Ok((ns, struck))
                });
                let mrays = 8 * struck * 1000 / ns[1].saturating_sub(ns[0]).max(1);
                sex_pdx::serial_record!("[bobbinsuite] cores round={} on_cores={} own_memory={} picture=1024x1024 struck={} us={} with_sky_us={} sky_mrays_per_s={} error={}",
                    round, on_cores, own, struck, ns[0] / 1000, ns[1] / 1000, mrays, why);
                for (kind, name) in ["past", "camera", "scattered_first", "scattered_nearest"].iter().enumerate() {
                    let ((ns, hits), why) = on_device(&mut gpu, "satin_ray_cores", LOCAL_AREA_BYTES, |dev| {
                        if own { dev.add_local(OWN_VA, LOCAL_AREA_BYTES)?; }
                        let mut ns = 0;
                        let hits = sex_satin::rays_check::speed(dev, 1024, kind as u32, on_cores, &mut |t| { ns = t; false })?;
                        Ok((ns, hits.into_iter().map(u64::from).sum::<u64>()))
                    });
                    let rays = (1024 * 1024 * sex_satin::rays_check::RAYS_EACH) as u64;
                    sex_pdx::serial_record!("[bobbinsuite] cores round={} on_cores={} own_memory={} speed={} hits={} us={} mrays_per_s={} error={}",
                        round, on_cores, own, name, hits, ns / 1000, rays * 1000 / ns.max(1), why);
                }
            }
        }
        ok
    };
    if cores_ok { passed += 1; }
    // Textures, drawing and shader code in the RTX's own memory: the same checks, then what
    // it gains, by turns.
    let own_ok = {
        let t0 = sex_pdx::get_ticks();
        let own = gpu.own;
        let mut fine = own.is_ok();
        let mut check = |name: &str, good: bool, why: &str| {
            sex_pdx::serial_record!("[bobbinsuite] own_memory check={} good={} error={}", name, good, why);
            fine &= good && why == "none";
        };
        if own.is_ok() {
            let put = |dev: &mut Device<&mut V3Queue>| dev.add_local(OWN_VA, LOCAL_AREA_BYTES);
            let (n, why) = on_device(&mut gpu, "satin_own_memory", LOCAL_AREA_BYTES, |dev| { put(dev)?; sex_satin::image_check::run(dev) });
            check("images", n == 0, why);
            let (good, why) = on_device(&mut gpu, "satin_own_memory", LOCAL_AREA_BYTES, |dev| { put(dev)?; Ok(sex_satin::texture_check::run(dev)?.none()) });
            check("textures", good, why);
            let (good, why) = on_device(&mut gpu, "satin_own_memory", LOCAL_AREA_BYTES, |dev| { put(dev)?; Ok(sex_satin::texture_check::run_atomics(dev)?.none()) });
            check("atomics", good, why);
            let (good, why) = on_device(&mut gpu, "satin_own_memory", LOCAL_AREA_BYTES, |dev| { put(dev)?; Ok(sex_satin::draw_check::run(dev)? == Default::default()) });
            check("triangles", good, why);
            let mut sums = [None; 2];
            for round in 0..3 {
                for own in [false, true] {
                    for (k, name) in ["texture", "model"].iter().enumerate() {
                        let ((ns, sum), why) = on_device(&mut gpu, "satin_own_memory", LOCAL_AREA_BYTES, |dev| {
                            if own { put(dev)?; }
                            let mut ns = 0;
                            let left = if k == 0 { sex_satin::place_check::textures(dev, 1024, &mut |t| { ns = t; false })? } else { sex_satin::place_check::model(dev, 1024, 128, &mut |t| { ns = t; false })? };
                            Ok((ns, sex_satin::place_check::sum(left.into_iter())))
                        });
                        let same = *sums[k].get_or_insert(sum) == sum;
                        sex_pdx::serial_record!("[bobbinsuite] own_memory round={} own={} {} us={} sum={:#x} same={} error={}", round, own, name, ns / 1000, sum, same, why);
                        fine &= same && why == "none";
                    }
                }
            }
        }
        sex_pdx::serial_record!("[bobbinsuite] case=satin_own_memory result={} own={:?} ms={}", if fine { "pass" } else { "fail" }, own, sex_pdx::get_ticks().saturating_sub(t0));
        fine
    };
    if own_ok { passed += 1; }
    // Compressed pictures: everything that draws, then what it gains, by turns.
    let targets_ok = {
        let t0 = sex_pdx::get_ticks();
        let targets = gpu.targets;
        let mut fine = targets.is_ok();
        if fine {
            let put = |dev: &mut Device<&mut V3Queue>, targets: bool| {
                dev.add_local(OWN_VA, LOCAL_AREA_BYTES)?;
                if targets { dev.add_targets(TARGETS_VA, LOCAL_AREA_BYTES) } else { Ok(()) }
            };
            let (wrong, why) = on_device(&mut gpu, "satin_compression", LOCAL_AREA_BYTES, |dev| { put(dev, true)?; sex_satin::draw_check::run(dev) });
            sex_pdx::serial_record!("[bobbinsuite] compression check=triangles {:?} error={}", wrong, why);
            fine = wrong == Default::default() && why == "none";
            let mut want = None;
            for round in 0..3 {
                for targets in [false, true] {
                    let ((ns, sum), why) = on_device(&mut gpu, "satin_compression", LOCAL_AREA_BYTES, |dev| {
                        put(dev, targets)?;
                        let mut ns = 0;
                        let left = sex_satin::place_check::model(dev, 1024, 128, &mut |t| { ns = t; false })?;
                        Ok((ns, sex_satin::place_check::sum(left.into_iter())))
                    });
                    let same = *want.get_or_insert(sum) == sum;
                    sex_pdx::serial_record!("[bobbinsuite] compression round={} on={} us={} sum={:#x} same={} error={}", round, targets, ns / 1000, sum, same, why);
                    fine &= same && why == "none";
                }
            }
        }
        sex_pdx::serial_record!("[bobbinsuite] case=satin_compression result={} memory={:?} ms={}", if fine { "pass" } else { "fail" }, targets, sex_pdx::get_ticks().saturating_sub(t0));
        fine
    };
    if targets_ok { passed += 1; }
    // Rays sent by drawing shaders: against the compute shader that sends the same, then
    // what the cores gain there, by turns.
    let drawn_ok = {
        use sex_satin::rays_check::{drawn, picture, unlike, By};
        let t0 = sex_pdx::get_ticks();
        let own = gpu.own;
        let mut fine = own.is_ok();
        if fine {
            let put = |dev: &mut Device<&mut V3Queue>| dev.add_local(OWN_VA, LOCAL_AREA_BYTES);
            let (want, why) = on_device(&mut gpu, "satin_drawn_rays", LOCAL_AREA_BYTES, |dev| { put(dev)?; Ok(picture(dev, 256, 2, false, &mut |_| false)?.pixels) });
            fine = why == "none";
            for by in [By::Pixels { across: 1 }, By::Pixels { across: 61 }, By::Pixels { across: 256 }, By::Vertices] {
                for on_cores in [false, true] {
                    let (got, why) = on_device(&mut gpu, "satin_drawn_rays", LOCAL_AREA_BYTES, |dev| { put(dev)?; drawn(dev, 256, 2, by, on_cores, &mut |_| false) });
                    // Rounding may send a ray past the other side of an edge.
                    let (near, far) = (unlike(&want, &got, 1), unlike(&want, &got, 8));
                    let good = why == "none" && far * 200 <= want.len();
                    sex_pdx::serial_record!("[bobbinsuite] drawn_rays by={:?} on_cores={} good={} differ={} differ_much={} error={}", by, on_cores, good, near, far, why);
                    fine &= good;
                }
            }
            for round in 0..2 {
                for on_cores in [false, true] {
                    for (across, sky) in [(1, 0), (1, 8), (128, 0), (512, 0)] {
                        let (ns, why) = on_device(&mut gpu, "satin_drawn_rays", LOCAL_AREA_BYTES, |dev| {
                            put(dev)?;
                            let mut ns = 0;
                            drawn(dev, 1024, sky, By::Pixels { across }, on_cores, &mut |t| { ns = t; false })?;
                            Ok(ns)
                        });
                        sex_pdx::serial_record!("[bobbinsuite] drawn_rays round={} on_cores={} across={} sky={} us={} error={}", round, on_cores, across, sky, ns / 1000, why);
                        fine &= why == "none";
                    }
                }
            }
        }
        sex_pdx::serial_record!("[bobbinsuite] case=satin_drawn_rays result={} own={:?} ms={}", if fine { "pass" } else { "fail" }, own, sex_pdx::get_ticks().saturating_sub(t0));
        fine
    };
    if drawn_ok { passed += 1; }
    let total = cases.len() + 12 - skipped;
    sex_pdx::serial_record!("[bobbinsuite] complete passed={}/{} skipped={} ms={}", passed, total, skipped, sex_pdx::get_ticks().saturating_sub(started));
    sex_pdx::task_finish(if passed == total { 0 } else { 3 });
}
