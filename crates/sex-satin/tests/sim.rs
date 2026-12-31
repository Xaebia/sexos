// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A simulated GA104 that reads Satin's push buffers and runs Bobbin's machine code.
//!
//! The front end decodes the GPFIFO method stream (inline uploads, SEND_PCAS_A, report
//! semaphores); the shader core interprets the sm_86 subset Bobbin emits, decoded from
//! the instruction bits. Real kernels compiled from SPIR-V run end to end and are
//! checked against plain Rust. (NVIDIA's nvdisasm checks the bits themselves in CI.)
use sex_bobbin::{compile, samples, Kernel};
use sex_satin::dispatch::{self, Slots};
use sex_satin::heap::{Heap, Kind};
use sex_satin::push::{self, Push};
use sex_satin::qmd::{self, Qmd};
use sex_satin::ring::{self, Channel, Ring, Timeline};
use sex_satin::root::Root;
mod cores;
mod differential;
mod raster;
mod texture;

pub(crate) const VA: u64 = 0x1_0000_0000;
pub(crate) const SIZE: usize = 8 << 20;

pub(crate) struct Gpu {
    mem: Vec<u8>,
    // inline-to-memory state
    line_len: u32,
    dst: u64,
    inline_at: u64,
    inline_left: u32,
    sem: [u32; 3],
    pub launches: u32,
    pub instrs: u64,
    /// Memory of this test itself, bound on the GPU at its own address: start and bytes.
    pub same: (u64, u64),
    /// Memory in compressed pages: start and bytes.
    pub targets: (u64, u64),
    /// Texture header and sampler pools: address and last index.
    header_pool: (u64, u32),
    sampler_pool: (u64, u32),
    /// Texture cache invalidations since the last launch (header, sampler, texels), and
    /// whether the running launch had all three.
    invalidated: u32,
    textures_fresh: bool,
    engine3d: raster::Engine,
}

impl Gpu {
    pub(crate) fn new() -> Gpu {
        Gpu { mem: vec![0; SIZE], line_len: 0, dst: 0, inline_at: 0, inline_left: 0, sem: [0; 3], launches: 0, instrs: 0, same: (0, 0), targets: (0, 0), header_pool: (0, 0), sampler_pool: (0, 0), invalidated: 0, textures_fresh: false, engine3d: Default::default() }
    }
    fn at(&self, va: u64) -> usize {
        assert!(va >= VA && va < VA + SIZE as u64, "GPU fault at {va:#x}");
        (va - VA) as usize
    }
    fn is_same(&self, va: u64) -> bool {
        va >= self.same.0 && va + 4 <= self.same.0 + self.same.1
    }
    pub(crate) fn r32(&self, va: u64) -> u32 {
        if self.is_same(va) {
            // SAFETY: the test keeps this memory alive and out of its own hands meanwhile.
            return unsafe { (va as *const u32).read_volatile() };
        }
        let i = self.at(va);
        u32::from_le_bytes(self.mem[i..i + 4].try_into().unwrap())
    }
    pub(crate) fn w32(&mut self, va: u64, v: u32) {
        if self.is_same(va) {
            // SAFETY: as in `r32`.
            return unsafe { (va as *mut u32).write_volatile(v) };
        }
        let i = self.at(va);
        self.mem[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Runs a push-buffer segment as the host and compute front end would.
    fn run_push(&mut self, words: &[u32]) {
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let sec = h >> 29;
            let count = (h >> 16) & 0x1fff;
            let mut method = (h & 0xfff) << 2;
            let subc = h >> 13 & 7;
            i += 1;
            if sec == 4 {
                self.on(subc, method, count);
                continue;
            }
            for n in 0..count as usize {
                let v = words[i + n];
                self.on(subc, method, v);
                match sec {
                    1 => method += 4,
                    5 if n == 0 => method += 4,
                    _ => {}
                }
            }
            i += count as usize;
        }
    }

    fn on(&mut self, subc: u32, m: u32, v: u32) {
        match subc {
            sex_satin::draw::SUBC_3D => raster::method(self, m, v),
            _ => self.method(m, v),
        }
    }

    pub(crate) fn method(&mut self, m: u32, v: u32) {
        use push::method::*;
        match m {
            LINE_LENGTH_IN => self.line_len = v,
            LINE_COUNT => assert_eq!(v, 1),
            OFFSET_OUT_UPPER => self.dst = (v as u64) << 32 | (self.dst & 0xffff_ffff),
            OFFSET_OUT => self.dst = (self.dst & !0xffff_ffff) | v as u64,
            LAUNCH_DMA => {
                assert_eq!(v & 1, 1, "pitch layout");
                self.inline_at = self.dst;
                self.inline_left = self.line_len;
            }
            LOAD_INLINE_DATA => {
                assert!(self.inline_left >= 4, "inline data past LINE_LENGTH_IN");
                let at = self.inline_at;
                self.w32(at, v);
                self.inline_at += 4;
                self.inline_left -= 4;
            }
            SEND_PCAS_A => self.launch((v as u64) << 8),
            SET_TEX_HEADER_POOL_A => self.header_pool.0 = (v as u64) << 32,
            m if m == SET_TEX_HEADER_POOL_A + 4 => self.header_pool.0 |= v as u64,
            m if m == SET_TEX_HEADER_POOL_A + 8 => self.header_pool.1 = v,
            SET_TEX_SAMPLER_POOL_A => self.sampler_pool.0 = (v as u64) << 32,
            m if m == SET_TEX_SAMPLER_POOL_A + 4 => self.sampler_pool.0 |= v as u64,
            m if m == SET_TEX_SAMPLER_POOL_A + 8 => self.sampler_pool.1 = v,
            INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI => self.invalidated |= 1,
            INVALIDATE_SAMPLER_CACHE_NO_WFI => self.invalidated |= 2,
            INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI => self.invalidated |= 4,
            SET_REPORT_SEMAPHORE_A => self.sem[0] = v,
            SET_REPORT_SEMAPHORE_B => self.sem[1] = v,
            SET_REPORT_SEMAPHORE_C => self.sem[2] = v,
            SET_REPORT_SEMAPHORE_D => {
                assert_eq!(v & 3, 0, "release");
                let a = (self.sem[0] as u64) << 32 | self.sem[1] as u64;
                let p = self.sem[2];
                self.w32(a, p);
                if v >> 28 & 1 == 0 {
                    // FOUR_WORDS: the time in nanoseconds at byte 8. This clock only
                    // knows how many instructions ran.
                    assert_eq!(a % 16, 0, "a four-word report's address");
                    self.w32(a + 4, 0);
                    self.w32(a + 8, self.instrs as u32);
                    self.w32(a + 12, (self.instrs >> 32) as u32);
                }
            }
            _ => {}
        }
    }

    fn launch(&mut self, qmd_va: u64) {
        self.launches += 1;
        self.textures_fresh = self.invalidated == 7;
        self.invalidated = 0;
        let mut q = Qmd::default();
        for w in 0..qmd::QMD_WORDS {
            q.0[w] = self.r32(qmd_va + 4 * w as u64);
        }
        assert_eq!(q.get(qmd::QMD_MAJOR_VERSION), 3);
        assert_eq!(q.get(qmd::cb_valid(0)), 1);
        let prog = q.get(qmd::PROGRAM_ADDRESS_LOWER) | q.get(qmd::PROGRAM_ADDRESS_UPPER) << 32;
        let cb0 = q.get(qmd::cb_addr_lower(0)) | q.get(qmd::cb_addr_upper(0)) << 32;
        let cb0_size = (q.get(qmd::cb_size_shifted4(0)) << 4) as u32;
        let local = [q.get(qmd::CTA_THREAD_DIMENSION0) as u32, q.get(qmd::CTA_THREAD_DIMENSION1) as u32, q.get(qmd::CTA_THREAD_DIMENSION2) as u32];
        let groups = [q.get(qmd::CTA_RASTER_WIDTH) as u32, q.get(qmd::CTA_RASTER_HEIGHT) as u32, q.get(qmd::CTA_RASTER_DEPTH) as u32];
        let regs = q.get(qmd::REGISTER_COUNT_V) as u32;
        let shared_bytes = q.get(qmd::SHARED_MEMORY_SIZE) as usize;
        let uses_bar = q.get(qmd::BARRIER_COUNT) > 0;
        let local_bytes = q.get(qmd::SHADER_LOCAL_MEMORY_LOW_SIZE) as u32;
        for gz in 0..groups[2] {
            for gy in 0..groups[1] {
                for gx in 0..groups[0] {
                    let env = Env { header: None, local_bytes, prog, cb0, cb0_size, regs, ctaid: [gx, gy, gz], uses_bar };
                    self.workgroup(&env, local, shared_bytes);
                }
            }
        }
        if q.get(qmd::RELEASE0_ENABLE) == 1 {
            let a = q.get(qmd::RELEASE0_ADDRESS_LOWER) | q.get(qmd::RELEASE0_ADDRESS_UPPER) << 32;
            let p = q.get(qmd::RELEASE0_PAYLOAD_LOWER) as u32;
            self.w32(a, p);
        }
    }

    /// Runs one workgroup: every thread runs until it exits or reaches BAR.SYNC or a
    /// warp shuffle; barriers release when every live thread has arrived, shuffles when
    /// every live lane of the warp is at the same one. Shared memory lives per workgroup.
    fn workgroup(&mut self, env: &Env, local: [u32; 3], shared_bytes: usize) {
        let mut shared = vec![0u8; shared_bytes];
        let mut ths: Vec<Th> = Vec::new();
        for tz in 0..local[2] {
            for ty in 0..local[1] {
                for tx in 0..local[0] {
                    let n = ths.len() as u32;
                    let mut p = [false; 8];
                    p[7] = true;
                    ths.push(Th { r: [0; 256], p, pc: env.prog, tid: [tx, ty, tz], lane: n % 32, at: None, done: false, bars: 0, local: Vec::new(), cores: None, pixel: Default::default() });
                }
            }
        }
        self.threads(env, &mut ths, &mut shared);
    }

    /// Runs threads to their end, meeting where they must.
    fn threads(&mut self, env: &Env, ths: &mut Vec<Th>, shared: &mut [u8]) {
        loop {
            for t in ths.iter_mut().filter(|t| !t.done && t.at.is_none()) {
                match self.step(t, env, shared) {
                    Ev::Exit => t.done = true,
                    ev => t.at = Some(ev),
                }
            }
            if ths.iter().all(|t| t.done) {
                return;
            }
            let mut moved = raster::neighbours(ths);
            // Shuffles, warp by warp.
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let live: Vec<usize> = (0..warp.len()).filter(|&i| !warp[i].done).collect();
                let Some(&first) = live.first() else { continue };
                let Some(Ev::Shfl { pc, .. }) = warp[first].at else { continue };
                if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Shfl { pc: q, .. }) if q == pc)) {
                    continue;
                }
                let vals: Vec<Option<u32>> = warp.iter().map(|t| match t.at {
                    Some(Ev::Shfl { val, .. }) if !t.done => Some(val),
                    _ => None,
                }).collect();
                for &i in &live {
                    let Some(Ev::Shfl { d, lane, mode, clamp, val, .. }) = warp[i].at else { unreachable!() };
                    // The PTX ISA's shfl.sync with a whole-warp mask: clamp 0x1f bounds
                    // IDX/DOWN/BFLY at lane 31, clamp 0 bounds UP at lane 0.
                    let me = i as i64;
                    let (j, ok) = match mode {
                        0 => ((lane & 31) as i64, true),
                        1 => (me - lane as i64, me - lane as i64 >= clamp as i64),
                        2 => (me + lane as i64, me + lane as i64 <= clamp as i64),
                        _ => (me ^ lane as i64, (me ^ lane as i64) <= clamp as i64),
                    };
                    let src = j as usize;
                    let v = if ok { vals.get(src).copied().flatten().unwrap_or_else(|| panic!("SHFL from inactive lane {src}")) } else { val };
                    if d != 255 {
                        warp[i].r[d as usize] = v;
                    }
                    warp[i].at = None;
                }
                moved = true;
            }
            // Votes, warp by warp.
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let live: Vec<usize> = (0..warp.len()).filter(|&i| !warp[i].done).collect();
                let Some(&first) = live.first() else { continue };
                let Some(Ev::Vote { pc, .. }) = warp[first].at else { continue };
                if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Vote { pc: q, .. }) if q == pc)) {
                    continue;
                }
                let mut ballot = 0u32;
                for &i in &live {
                    if let Some(Ev::Vote { val: true, .. }) = warp[i].at {
                        ballot |= 1 << i;
                    }
                }
                let all_mask = live.iter().fold(0u32, |m, &i| m | 1 << i);
                for &i in &live {
                    let Some(Ev::Vote { d, p, mode, .. }) = warp[i].at else { unreachable!() };
                    if d != 255 {
                        warp[i].r[d as usize] = ballot;
                    }
                    if p != 7 {
                        warp[i].p[p as usize] = if mode == 1 { ballot != 0 } else { ballot == all_mask };
                    }
                    warp[i].at = None;
                }
                moved = true;
            }
            // IMMA.16832.S8.S8, warp by warp: the PTX ISA's m16n8k32 fragments
            // (group g = lane / 4, t = lane % 4): A a0/a2 row g, a1/a3 row g + 8,
            // k = 4t + byte (+16 for a2/a3); B b0/b1 col g, k = 4t + byte (+16 for b1);
            // C/D c0/c1 row g, c2/c3 row g + 8, col 2t + (i & 1).
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let Some(Ev::Imma { pc, .. }) = warp.first().and_then(|t| t.at) else { continue };
                if warp.len() != 32 || !warp.iter().all(|t| !t.done && matches!(t.at, Some(Ev::Imma { pc: q, .. }) if q == pc)) {
                    continue;
                }
                let (mut am, mut bm, mut cm) = ([[0i32; 32]; 16], [[0i32; 8]; 32], [[0i32; 8]; 16]);
                let sb = |w: u32, j: usize| (w >> (8 * j)) as u8 as i8 as i32;
                for (l, t) in warp.iter().enumerate() {
                    let Some(Ev::Imma { a, b, c, .. }) = t.at else { unreachable!() };
                    let (g, q) = (l / 4, l % 4);
                    for j in 0..4 {
                        am[g][4 * q + j] = sb(a[0], j);
                        am[g + 8][4 * q + j] = sb(a[1], j);
                        am[g][4 * q + j + 16] = sb(a[2], j);
                        am[g + 8][4 * q + j + 16] = sb(a[3], j);
                        bm[4 * q + j][g] = sb(b[0], j);
                        bm[4 * q + j + 16][g] = sb(b[1], j);
                    }
                    cm[g][2 * q] = c[0] as i32;
                    cm[g][2 * q + 1] = c[1] as i32;
                    cm[g + 8][2 * q] = c[2] as i32;
                    cm[g + 8][2 * q + 1] = c[3] as i32;
                }
                for i in 0..16 {
                    for jn in 0..8 {
                        let dot: i32 = (0..32).map(|k| am[i][k] * bm[k][jn]).fold(0i32, |x, y| x.wrapping_add(y));
                        cm[i][jn] = cm[i][jn].wrapping_add(dot);
                    }
                }
                for (l, t) in warp.iter_mut().enumerate() {
                    let Some(Ev::Imma { d, .. }) = t.at else { unreachable!() };
                    let (g, q) = (l / 4, l % 4);
                    let v = [cm[g][2 * q], cm[g][2 * q + 1], cm[g + 8][2 * q], cm[g + 8][2 * q + 1]];
                    for (k, x) in v.iter().enumerate() {
                        t.r[d as usize + k] = *x as u32;
                    }
                    t.at = None;
                }
                moved = true;
            }
            // HMMA.16816.F32, warp by warp: m16n8k16 f16 fragments (A a0/a2 row g,
            // a1/a3 row g + 8, k = 2t + half (+8 for a2/a3); B b0/b1 col g, k = 2t + half
            // (+8 for b1); C as for IMMA). Products of halves are exact in f32; sums go
            // in k order (tests use values whose sums are exact).
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let Some(Ev::Hmma { pc, .. }) = warp.first().and_then(|t| t.at) else { continue };
                if warp.len() != 32 || !warp.iter().all(|t| !t.done && matches!(t.at, Some(Ev::Hmma { pc: q, .. }) if q == pc)) {
                    continue;
                }
                let (mut am, mut bm, mut cm) = ([[0f32; 16]; 16], [[0f32; 8]; 16], [[0f32; 8]; 16]);
                let hf = |w: u32, j: usize| half_bits_to_f32((w >> (16 * j)) as u16);
                for (l, t) in warp.iter().enumerate() {
                    let Some(Ev::Hmma { a, b, c, .. }) = t.at else { unreachable!() };
                    let (g, q) = (l / 4, l % 4);
                    for j in 0..2 {
                        am[g][2 * q + j] = hf(a[0], j);
                        am[g + 8][2 * q + j] = hf(a[1], j);
                        am[g][2 * q + j + 8] = hf(a[2], j);
                        am[g + 8][2 * q + j + 8] = hf(a[3], j);
                        bm[2 * q + j][g] = hf(b[0], j);
                        bm[2 * q + j + 8][g] = hf(b[1], j);
                    }
                    cm[g][2 * q] = f32::from_bits(c[0]);
                    cm[g][2 * q + 1] = f32::from_bits(c[1]);
                    cm[g + 8][2 * q] = f32::from_bits(c[2]);
                    cm[g + 8][2 * q + 1] = f32::from_bits(c[3]);
                }
                for i in 0..16 {
                    for jn in 0..8 {
                        cm[i][jn] += (0..16).map(|k| am[i][k] * bm[k][jn]).sum::<f32>();
                    }
                }
                for (l, t) in warp.iter_mut().enumerate() {
                    let Some(Ev::Hmma { d, .. }) = t.at else { unreachable!() };
                    let (g, q) = (l / 4, l % 4);
                    let v = [cm[g][2 * q], cm[g][2 * q + 1], cm[g + 8][2 * q], cm[g + 8][2 * q + 1]];
                    for (k, x) in v.iter().enumerate() {
                        t.r[d as usize + k] = x.to_bits();
                    }
                    t.at = None;
                }
                moved = true;
            }
            // The workgroup barrier.
            let live: Vec<usize> = (0..ths.len()).filter(|&i| !ths[i].done).collect();
            if !moved && live.iter().all(|&i| matches!(ths[i].at, Some(Ev::Bar))) {
                assert!(env.uses_bar, "BAR.SYNC without BARRIER_COUNT in the QMD");
                for &i in &live {
                    ths[i].at = None;
                }
                moved = true;
            }
            assert!(moved, "workgroup deadlock: threads wait on different barriers or shuffles");
        }
    }

    fn step(&mut self, th: &mut Th, env: &Env, shared: &mut [u8]) -> Ev {
        let (prog, cb0, cb0_size, regs, ctaid, tid) = (env.prog, env.cb0, env.cb0_size, env.regs, env.ctaid, th.tid);
        let _ = prog;
        let mut r = th.r;
        let mut p = th.p;
        let mut pc = th.pc;
        macro_rules! out {
            ($e:expr) => {{
                th.r = r;
                th.p = p;
                th.pc = pc;
                return $e;
            }};
        }
        for _ in 0..2_000_000 {
            let lo = self.r32(pc) as u64 | (self.r32(pc + 4) as u64) << 32;
            let hi = self.r32(pc + 8) as u64 | (self.r32(pc + 12) as u64) << 32;
            let w = (hi as u128) << 64 | lo as u128;
            let f = |lo: u32, n: u32| ((w >> lo) & ((1u128 << n) - 1)) as u64;
            let bit = |b: u32| f(b, 1) == 1;
            pc += 16;
            self.instrs += 1;
            let guard = p[f(12, 3) as usize] != bit(15);
            let opc = f(0, 12) as u32;
            let base = opc & 0x1ff;
            let form = opc >> 9;
            let reg = |r: &[u32; 256], n: u64| if n >= 255 { 0 } else { r[n as usize] };
            let cbuf = |gpu: &Gpu| -> u32 {
                let off = f(38, 16) as u32;
                assert_eq!(f(54, 5), 0, "only c[0x0]");
                assert!(off + 4 <= cb0_size, "cbuf read past the root table");
                gpu.r32(cb0 + off as u64)
            };
            let src_b = |r: &[u32; 256], gpu: &Gpu| -> u32 {
                match (form, base == 0x021) {
                    (1, _) => reg(r, f(32, 8)),
                    (4, false) => f(32, 32) as u32,
                    // FADD uses the c-slot forms: immediate 2, constant 3.
                    (2, true) => f(32, 32) as u32,
                    (3, true) | (5, false) => cbuf(gpu),
                    _ => panic!("form {form} of {opc:#x}"),
                }
            };
            let (d, a, c) = (f(16, 8), reg(&r, f(24, 8)), reg(&r, f(64, 8)));
            let set = |r: &mut [u32; 256], n: u64, v: u32| {
                assert!((n as u32) < regs || n == 255, "R{n} beyond REGISTER_COUNT_V {regs}");
                if n != 255 {
                    r[n as usize] = v
                }
            };
            if !guard {
                if opc == 0x947 && f(34, 48) == (1 << 48) - 4 {
                    panic!("ran into the trailing self-branch");
                }
                continue;
            }
            let fl = f32::from_bits;
            match (base, opc) {
                (_, 0x94d) => out!(Ev::Exit),
                (_, 0x321) => {
                    assert_eq!((f(24, 8), f(32, 8), f(74, 2), bit(79)), (255, 255, 0, false), "ALD.32 of this vertex");
                    set(&mut r, d, env.header.as_ref().expect("a header").input(&th.pixel, f(40, 10) as u32));
                }
                (_, 0x322) => {
                    assert_eq!((f(24, 8), f(64, 8)), (255, 255), "AST without an offset");
                    let (at, first) = (f(40, 10) as u32, f(32, 8));
                    for k in 0..f(74, 2) + 1 {
                        env.header.as_ref().expect("a header").output(&mut th.pixel, at + 4 * k as u32, reg(&r, first + k));
                    }
                }
                (_, 0x326) => {
                    // IPA.PASS, or IPA.CONSTANT, at the pixel's middle; no offset.
                    assert_eq!((f(32, 8), f(76, 2), f(79, 2), f(81, 3)), (255, 0, 0, 7), "IPA modifiers");
                    let v = env.header.as_ref().expect("a header").spread(&th.pixel, 4 * f(64, 8) as u32, bit(78));
                    set(&mut r, d, v);
                }
                (_, 0x95b) => {
                    assert!(env.header.as_ref().is_some_and(|h| h.kills()), "KIL without its bit in the header");
                    th.pixel.killed = true;
                }
                (_, 0x822) => {
                    let (ops, lane) = (f(32, 8), th.lane & 3);
                    assert!(env.header.is_some(), "FSWZADD outside a pixel shader");
                    let (x, y) = (fl(a), fl(c));
                    set(&mut r, d, match ops >> (2 * (3 - lane)) & 3 {
                        0 => x + y,
                        1 => x - y,
                        2 => y - x,
                        _ => x,
                    }.to_bits());
                }
                (_, 0x237) => {
                    // IMMA.16832.S8.S8 (only the ptxas form: modifier bytes 0x5c, 0x40).
                    assert_eq!((f(72, 8), f(80, 8)), (0x5c, 0x40), "IMMA modifiers");
                    let (an, bn, cn) = (f(24, 8), f(32, 8), f(64, 8));
                    let a4 = [reg(&r, an), reg(&r, an + 1), reg(&r, an + 2), reg(&r, an + 3)];
                    let b2 = [reg(&r, bn), reg(&r, bn + 1)];
                    let c4 = [reg(&r, cn), reg(&r, cn + 1), reg(&r, cn + 2), reg(&r, cn + 3)];
                    assert!(d + 3 < regs as u64, "IMMA D beyond REGISTER_COUNT_V");
                    out!(Ev::Imma { pc: pc - 16, d, a: a4, b: b2, c: c4 })
                }
                (_, 0x23c) => {
                    // HMMA.16816.F32 with f16 inputs (ptxas's modifier byte 0x18 only).
                    assert_eq!(f(72, 8), 0x18, "HMMA modifiers");
                    let (an, bn, cn) = (f(24, 8), f(32, 8), f(64, 8));
                    let a4 = [reg(&r, an), reg(&r, an + 1), reg(&r, an + 2), reg(&r, an + 3)];
                    let b2 = [reg(&r, bn), reg(&r, bn + 1)];
                    let c4 = [reg(&r, cn), reg(&r, cn + 1), reg(&r, cn + 2), reg(&r, cn + 3)];
                    assert!(d + 3 < regs as u64, "HMMA D beyond REGISTER_COUNT_V");
                    out!(Ev::Hmma { pc: pc - 16, d, a: a4, b: b2, c: c4 })
                }
                // Texture unit (bound handles, 2D): TEX, TLD, TLD4, TXQ, SULD.P, SUST.P.
                (_, 0xb60 | 0xb66 | 0xb63 | 0xb6c | 0xb6f | 0xb97 | 0xb9b | 0x394 | 0x396) => {
                    assert!(self.textures_fresh, "texture caches not invalidated before this launch");
                    let handle = if matches!(opc, 0x394 | 0x396) {
                        assert_eq!(f(40, 20), 0, "handle in a register");
                        reg(&r, f(64, 8))
                    } else {
                        let off = f(40, 14) as u32 * 4;
                        assert_eq!(f(54, 5), 0, "handle in c[0x0]");
                        assert!(off + 4 <= cb0_size);
                        self.r32(cb0 + off as u64)
                    };
                    let field = |lo: u32, n: u32| f(lo, n) as u32;
                    let (an, bn) = (f(24, 8), f(32, 8));
                    let texel = match opc {
                        0xb6f => {
                            assert_eq!((f(61, 3), f(64, 8)), (0, 255), "TXQ of TEX_HEADER_DIMENSION");
                            let mask = f(72, 4) as u32;
                            assert!(mask.is_power_of_two(), "TXQ mask {mask}");
                            set(&mut r, d, texture::Image::load(self, handle).query(a, mask.trailing_zeros() as usize));
                            continue;
                        }
                        0x394 | 0x396 => {
                            // SUATOM.D.<op>.STRONG.GPU.IGN / SUATOM.D.CAS, no predicate out.
                            assert_eq!((f(60, 1), f(72, 1), f(74, 10), bit(84)), (0, 0, 0x3b8, true), "surface atomic modifiers");
                            assert_ne!(bn, 255, "the RTX refuses a surface atomic with RZ as its data");
                            let m = texture::Image::load(self, handle);
                            let at = texture::surface(&m, field(61, 3), an as u32, &|n| reg(&r, n as _));
                            let x = reg(&r, bn);
                            let old = if opc == 0x396 {
                                assert_eq!((bn % 2, f(85, 6)), (0, 0), "CAS takes a register pair");
                                let new = reg(&r, bn + 1);
                                m.atomic(self, at, |old| if old == x { new } else { old })
                            } else {
                                m.atomic(self, at, |old| atom_op(field(87, 4), bit(73), old, x))
                            };
                            set(&mut r, d, old);
                            continue;
                        }
                        0xb97 | 0xb9b => {
                            // SU*.P.STRONG.SM.IGN, all four channels.
                            assert_eq!((f(60, 1), f(72, 8), bit(84)), (0, 0xaf, true), "surface modifiers");
                            let m = texture::Image::load(self, handle);
                            let at = texture::surface(&m, field(61, 3), an as u32, &|n| reg(&r, n as _));
                            if opc == 0xb9b {
                                assert_eq!(bn % 4, 0, "register quad");
                                m.store(self, at, [0, 1, 2, 3].map(|k| reg(&r, bn + k)));
                                continue;
                            }
                            assert_eq!(d % 4, 0, "register quad");
                            let v = m.texel(self, 0, at);
                            for k in 0..4 {
                                set(&mut r, d + k, v[k as usize]);
                            }
                            continue;
                        }
                        _ => {
                            assert_eq!((f(72, 4), f(81, 4)), (0xf, 0xf), "texture modifiers");
                            let near = if texture::wants_neighbours(opc, field(87, 2)) {
                                let Some(slopes) = th.pixel.slopes.take() else {
                                    let place = texture::place(field(61, 3), an as u32, &|n| reg(&r, n as _));
                                    // Again, once the neighbours are here too.
                                    pc -= 16;
                                    out!(Ev::Slopes { pc, place })
                                };
                                texture::level_of(self, handle, slopes)
                            } else {
                                0.0
                            };
                            texture::unit(self, opc as u32, handle, near, &field, &|n| reg(&r, n as _))
                        }
                    };
                    let d2 = f(64, 8);
                    assert_eq!((d % 2, d2 % 2), (0, 0), "register pairs");
                    for (n, v) in [d, d + 1, d2, d2 + 1].into_iter().zip(texel) {
                        set(&mut r, n, v);
                    }
                }
                (_, 0x226) => {
                    // IDP.4A.S8.S8: c + the dot product of a and b as four signed bytes.
                    assert_eq!(f(72, 8), 0x06, "IDP modifiers");
                    let bv = reg(&r, f(32, 8));
                    let sb = |w: u32, j: u32| (w >> (8 * j)) as u8 as i8 as i32;
                    let dot = (0..4).map(|j| sb(a, j) * sb(bv, j)).sum::<i32>();
                    set(&mut r, d, c.wrapping_add(dot as u32));
                }
                // NOP, MEMBAR, ERRBAR, CCTL.IVALL: this memory has no caches to order.
                (_, 0x918 | 0x992 | 0x9ab | 0x98f) => {}
                (_, 0x947) => {
                    let rel = ((f(34, 48) as i64) << 16 >> 16) * 4;
                    assert!(rel != -16, "ran into the trailing self-branch");
                    pc = (pc as i64 + rel) as u64;
                }
                (_, 0x945) => {
                    // BSSY: the target must be the matching BSYNC.
                    let rel = ((f(34, 30) as i64) << 34 >> 34) * 4;
                    let t = (pc as i64 + rel) as u64;
                    let tw = self.r32(t) & 0xfff;
                    assert_eq!(tw, 0x941, "BSSY target is not a BSYNC");
                    assert_eq!((self.r32(t) >> 16) & 0xf, f(16, 4) as u32, "BSSY/BSYNC barrier");
                    // Lanes that left without BREAK would keep the others waiting.
                    assert_eq!(th.bars & 1 << f(16, 4), 0, "BSSY of a barrier this thread is still in");
                    th.bars |= 1 << f(16, 4);
                }
                (_, 0x941) => {
                    assert_eq!(th.bars >> f(16, 4), 1, "BSYNC while in an inner barrier, or not in this one");
                    th.bars &= !(1 << f(16, 4));
                }
                (_, 0x942) => {
                    assert_ne!(th.bars & 1 << f(16, 4), 0, "BREAK of a barrier this thread is not in");
                    th.bars &= !(1 << f(16, 4));
                }
                (_, 0xb1d) => out!(Ev::Bar),
                (_, 0xf89) | (_, 0x589) => {
                    let val = reg(&r, f(24, 8));
                    let lane = if opc == 0xf89 { f(53, 5) as u32 } else { reg(&r, f(32, 8)) };
                    out!(Ev::Shfl { pc, d, val, lane, mode: f(58, 2) as u32, clamp: f(40, 13) as u32 })
                }
                (_, 0x806) => {
                    let val = p[f(87, 3) as usize] != bit(90);
                    out!(Ev::Vote { pc, d, p: f(81, 3), val, mode: f(72, 2) as u32 })
                }
                (_, 0x309) => {
                    let v = reg(&r, f(32, 8)).count_ones();
                    set(&mut r, d, v);
                }
                (_, 0x301) => {
                    let v = reg(&r, f(32, 8)).reverse_bits();
                    set(&mut r, d, v);
                }
                (_, 0x300) => {
                    let x = reg(&r, f(32, 8));
                    let msb = if x == 0 { u32::MAX } else { 31 - x.leading_zeros() };
                    let v = if bit(74) { if x == 0 { u32::MAX } else { x.leading_zeros() } } else { msb };
                    set(&mut r, d, v);
                }
                (_, 0x984) | (_, 0x388) => {
                    assert_eq!(f(73, 3), 4, "32-bit shared access");
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let ad = (reg(&r, f(24, 8)) as i64 + off) as usize;
                    assert!(ad % 4 == 0 && ad + 4 <= shared.len(), "shared access {ad:#x} outside {} bytes", shared.len());
                    if opc == 0x984 {
                        let v = u32::from_le_bytes(shared[ad..ad + 4].try_into().unwrap());
                        set(&mut r, d, v);
                    } else {
                        let v = reg(&r, f(32, 8));
                        shared[ad..ad + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                (0x009, _) => {
                    let b = fl(src_b(&r, self));
                    let min = p[f(87, 3) as usize] != bit(90);
                    let v = if min { fl(a).min(b) } else { fl(a).max(b) };
                    set(&mut r, d, v.to_bits());
                }
                (_, 0x919) => {
                    let sr = f(72, 8) as u32;
                    let v = match sr {
                        0x00 => th.lane,
                        0x21..=0x23 => tid[(sr - 0x21) as usize],
                        0x25..=0x27 => ctaid[(sr - 0x25) as usize],
                        _ => panic!("SR {sr:#x}"),
                    };
                    set(&mut r, d, v);
                }
                (0x002, _) => {
                    assert_eq!(f(72, 4), 0xf);
                    let v = src_b(&r, self);
                    set(&mut r, d, v);
                }
                (0x024, _) => {
                    let v = if bit(74) {
                        // IMAD.X: c (or ~c) plus the carry in bits 87..89.
                        let c = if bit(75) { !c } else { c };
                        let ci = p[f(87, 3) as usize] as u32;
                        a.wrapping_mul(src_b(&r, self)).wrapping_add(c).wrapping_add(ci)
                    } else {
                        a.wrapping_mul(src_b(&r, self)).wrapping_add(c)
                    };
                    set(&mut r, d, v);
                }
                (_, 0x625) => {
                    // IMAD.WIDE, c-slot constant form: a * R[64..] + c[0x0][off]:off+4.
                    let b = reg(&r, f(64, 8));
                    let off = f(38, 16) as u32;
                    assert_eq!(f(54, 5), 0, "only c[0x0]");
                    assert!(off + 8 <= cb0_size, "cbuf read past the root table");
                    let cc = self.r32(cb0 + off as u64) as u64 | (self.r32(cb0 + off as u64 + 4) as u64) << 32;
                    let prod = if bit(73) { (a as i32 as i64 * b as i32 as i64) as u64 } else { a as u64 * b as u64 };
                    let v = prod.wrapping_add(cc);
                    set(&mut r, d, v as u32);
                    set(&mut r, d + 1, (v >> 32) as u32);
                }
                (0x025, _) => {
                    let b = src_b(&r, self);
                    let signed = bit(73);
                    let prod = if signed { (a as i32 as i64 * b as i32 as i64) as u64 } else { a as u64 * b as u64 };
                    let cc = reg(&r, f(64, 8)) as u64 | (reg(&r, f(64, 8) + 1) as u64) << 32;
                    let v = prod.wrapping_add(cc);
                    set(&mut r, d, v as u32);
                    set(&mut r, d + 1, (v >> 32) as u32);
                }
                (0x010, _) => {
                    let b = src_b(&r, self);
                    // A negated b is ~b + 1 in 33 bits, so a - b carries when a >= b.
                    let b = if form != 4 && bit(63) { (!b) as u64 + 1 } else { b as u64 };
                    let sum = a as u64 + b + c as u64;
                    set(&mut r, d, sum as u32);
                    let co = f(81, 3) as usize;
                    if co != 7 {
                        p[co] = sum >> 32 != 0;
                    }
                }
                (0x012, _) => {
                    let b = src_b(&r, self);
                    let lut = f(72, 8) as u32;
                    let mut v = 0u32;
                    for i in 0..32 {
                        let idx = ((a >> i & 1) << 2) | ((b >> i & 1) << 1) | (c >> i & 1);
                        v |= (lut >> idx & 1) << i;
                    }
                    set(&mut r, d, v);
                }
                (0x019, _) => {
                    // A funnel shift of {c:a}, the amount clamped (no .W): to 32 for the
                    // 32-bit types (S32 2, U32 3), to 64 for S64 (0) and U64 (1).
                    let ty = f(73, 3);
                    let s = src_b(&r, self).min(if ty < 2 { 64 } else { 32 });
                    let x = (c as u64) << 32 | a as u64;
                    let v: u64 = if bit(76) {
                        if ty == 0 || ty == 2 { ((x as i64 as i128) >> s) as u64 } else { ((x as u128) >> s) as u64 }
                    } else {
                        ((x as u128) << s) as u64
                    };
                    set(&mut r, d, if bit(80) { (v >> 32) as u32 } else { v as u32 });
                }
                (0x021, _) => {
                    let mut b = fl(src_b(&r, self));
                    if (form == 1 || form == 3) && bit(63) {
                        b = -b;
                    }
                    set(&mut r, d, (fl(a) + b).to_bits());
                }
                (0x020, _) => {
                    assert_eq!(f(84, 3), 4, "FMUL without a scale");
                    let v = fl(a) * fl(src_b(&r, self));
                    set(&mut r, d, v.to_bits());
                }
                (0x023, _) => {
                    let v = fl(a).mul_add(fl(src_b(&r, self)), fl(c));
                    set(&mut r, d, v.to_bits());
                }
                (0x00c, _) | (0x00b, _) => {
                    let b = src_b(&r, self);
                    let float = base == 0x00b;
                    let cmp = if float { f(76, 4) } else { f(76, 3) };
                    let ord = if float {
                        fl(a).partial_cmp(&fl(b))
                    } else if bit(73) {
                        Some((a as i32).cmp(&(b as i32)))
                    } else {
                        Some(a.cmp(&b))
                    };
                    use core::cmp::Ordering::*;
                    // .EX: the high word of a 64-bit compare; bits 68..70 carry the low
                    // word's (unsigned) result, which decides when the high words tie.
                    let ex = !float && bit(72);
                    let ci = p[f(68, 3) as usize];
                    let v = match (cmp, ord) {
                        (2, Some(o)) if ex => o == Equal && ci,
                        (5, Some(o)) if ex => o != Equal || ci,
                        (1, Some(o)) if ex => o == Less || (o == Equal && ci),
                        (3, Some(o)) if ex => o == Less || (o == Equal && ci),
                        (4, Some(o)) if ex => o == Greater || (o == Equal && ci),
                        (6, Some(o)) if ex => o == Greater || (o == Equal && ci),
                        (7, o) => o.is_some(),
                        (8, o) => o.is_none(),
                        (9..=14, None) => true,
                        (9..=14, Some(o)) => match cmp - 8 {
                            1 => o == Less,
                            2 => o == Equal,
                            3 => o != Greater,
                            4 => o == Greater,
                            5 => o != Equal,
                            _ => o != Less,
                        },
                        (_, None) => false,
                        (1, Some(o)) => o == Less,
                        (2, Some(o)) => o == Equal,
                        (3, Some(o)) => o != Greater,
                        (4, Some(o)) => o == Greater,
                        (5, Some(o)) => o != Equal,
                        (6, Some(o)) => o != Less,
                        _ => panic!("cmp {cmp}"),
                    };
                    // Combined with the accumulate predicate (`.AND`).
                    let v = v && (p[f(87, 3) as usize] != bit(90));
                    let pd = f(81, 3) as usize;
                    if pd != 7 {
                        p[pd] = v;
                    }
                }
                (0x027, _) => {
                    // IMAD.HI.U32: the high word of a * b + c:c+1.
                    assert!(!bit(73), "signed IMAD.HI");
                    let b = src_b(&r, self) as u64;
                    let cn = f(64, 8);
                    let cc = reg(&r, cn) as u64 | if cn == 255 { 0 } else { (reg(&r, cn + 1) as u64) << 32 };
                    let v = (a as u64 * b).wrapping_add(cc);
                    set(&mut r, d, (v >> 32) as u32);
                }
                (_, 0x23e) => {
                    // F2FP.F16.F32.PACK_AB d, hi, lo: two f32 to halves, nearest even.
                    let h = |x: u32| f64_to_half_bits(f32::from_bits(x) as f64) as u32;
                    let (hi, lo) = (reg(&r, f(24, 8)), reg(&r, f(32, 8)));
                    set(&mut r, d, h(lo) | h(hi) << 16);
                }
                (_, 0x230 | 0x231 | 0x232) if !bit(78) => {
                    // HADD2 / HFMA2 / HMUL2 on two halves, each source swizzled (0 = both
                    // halves, 2 = low half twice, 3 = high half twice), round to nearest.
                    let sw = |x: u32, s: u64| match s {
                        0 => x,
                        2 => (x & 0xffff) * 0x1_0001,
                        3 => (x >> 16) * 0x1_0001,
                        _ => panic!("half swizzle {s}"),
                    };
                    let op = f(0, 12) & 0xff;
                    let av = sw(a, f(74, 2));
                    let bv = sw(reg(&r, f(32, 8)), f(60, 2));
                    let cv = if op == 0x31 { sw(reg(&r, f(64, 8)), f(81, 2)) } else { 0 };
                    let h = |x: u32, j: u32| half_bits_to_f32((x >> (16 * j)) as u16) as f64;
                    let mut out = 0u32;
                    for j in 0..2 {
                        let v = match op {
                            0x30 => h(av, j) + h(bv, j),
                            0x32 => h(av, j) * h(bv, j),
                            _ => h(av, j) * h(bv, j) + h(cv, j),
                        };
                        out |= (f64_to_half_bits(v) as u32) << (16 * j);
                    }
                    set(&mut r, d, out);
                }
                (_, 0x230) => {
                    // HADD2.F32 d, -RZ, b.H0_H0 / .H1_H1: one half of b, exactly, as f32.
                    assert_eq!(f(24, 8), 255, "HADD2.F32 a is -RZ");
                    let sw = f(60, 2);
                    assert!(sw == 2 || sw == 3, "HADD2.F32 swizzle");
                    assert!(bit(72) && bit(78), "HADD2.F32 fields");
                    let x = reg(&r, f(32, 8));
                    let h = if sw == 3 { x >> 16 } else { x & 0xffff };
                    // A NaN comes out as NVIDIA's canonical 0x7fffffff, payload dropped (RTX, x17 v510).
                    let v = half_bits_to_f32(h as u16);
                    set(&mut r, d, if v.is_nan() { 0x7fff_ffff } else { v.to_bits() });
                }
                (_, 0x245) => {
                    // I2FP.F32.U32 / .S32, round to nearest.
                    assert_eq!((f(75, 2), f(84, 2)), (2, 2), "I2FP sizes");
                    let x = reg(&r, f(32, 8));
                    let v = if bit(74) { x as i32 as f32 } else { x as f32 };
                    set(&mut r, d, v.to_bits());
                }
                (_, 0x306) => {
                    // I2F.U32.RP: unsigned to f32, rounded up.
                    assert_eq!((f(74, 1), f(75, 2), f(78, 2), f(84, 2)), (0, 2, 2, 2), "I2F.U32.RP fields");
                    let x = reg(&r, f(32, 8));
                    let mut v = x as f32;
                    if (v as f64) < x as f64 {
                        v = f32::from_bits(v.to_bits() + 1);
                    }
                    set(&mut r, d, v.to_bits());
                }
                (_, 0x305) if bit(72) => {
                    // F2I.TRUNC.NTZ (S32): NaN 0, saturating.
                    assert_eq!((f(76, 2), f(78, 2), f(84, 2)), (3, 3, 2), "F2I.S32.TRUNC fields");
                    let x = fl(reg(&r, f(32, 8)));
                    set(&mut r, d, if x.is_nan() { 0 } else { x as i32 as u32 });
                }
                (_, 0x305) => {
                    // F2I.FTZ.U32.TRUNC.NTZ.
                    assert_eq!((f(76, 2), f(78, 2), f(80, 1), f(84, 2)), (3, 3, 1, 2), "F2I.U32.TRUNC fields");
                    let x = fl(reg(&r, f(32, 8)));
                    let v = if x.is_nan() || x <= 0.0 { 0 } else if x >= 4294967296.0 { u32::MAX } else { x as u32 };
                    set(&mut r, d, v);
                }
                (_, 0x307) => {
                    // FRND (ties to even) / .FLOOR / .CEIL / .TRUNC.
                    let x = fl(reg(&r, f(32, 8)));
                    let v = match f(78, 2) {
                        1 => x.floor(),
                        2 => x.ceil(),
                        3 => x.trunc(),
                        _ => x.round_ties_even(),
                    };
                    set(&mut r, d, v.to_bits());
                }
                (0x007, _) => {
                    // SEL d, a, b, p.
                    let b = src_b(&r, self);
                    let pick = p[f(87, 3) as usize] != bit(90);
                    set(&mut r, d, if pick { a } else { b });
                }
                (0x017, _) => {
                    // IMNMX: !PT picks the larger.
                    let b = src_b(&r, self);
                    let min = p[f(87, 3) as usize] != bit(90);
                    let v = if bit(73) {
                        let (x, y) = (a as i32, b as i32);
                        (if min { x.min(y) } else { x.max(y) }) as u32
                    } else if min {
                        a.min(b)
                    } else {
                        a.max(b)
                    };
                    set(&mut r, d, v);
                }
                (_, 0x81c) => {
                    // PLOP3.LUT p, PT, a, b, c, lut, 0x0.
                    let pr = |at: u32, neg: u32| p[f(at, 3) as usize] != bit(neg);
                    let (x, y, z) = (pr(87, 90), pr(77, 80), pr(68, 71));
                    let lut = (f(64, 3) | f(72, 5) << 3) as u32;
                    let idx = (x as u32) << 2 | (y as u32) << 1 | z as u32;
                    assert_eq!(f(84, 3), 7, "PLOP3 second result is PT");
                    let pd = f(81, 3) as usize;
                    if pd != 7 {
                        p[pd] = lut >> idx & 1 == 1;
                    }
                }
                (_, 0x9a8) | (_, 0x3a9) | (_, 0x98e) => {
                    // ATOMG.E.<op> / ATOMG.E.CAS / RED.E.<op>, 64-bit address.
                    assert!(bit(72), "64-bit address");
                    let an = f(24, 8);
                    let addr = reg(&r, an) as u64 | (reg(&r, an + 1) as u64) << 32;
                    let va = (addr as i64 + ((f(40, 24) as i64) << 40 >> 40)) as u64;
                    assert!(va % 4 == 0, "atomic at {va:#x} not aligned");
                    let old = self.r32(va);
                    let x = reg(&r, f(32, 8));
                    let new = if opc == 0x3a9 {
                        if old == x { reg(&r, f(64, 8)) } else { old }
                    } else {
                        atom_op(f(87, 3) as u32 | if opc == 0x9a8 { (f(90, 1) as u32) << 3 } else { 0 }, bit(73), old, x)
                    };
                    self.w32(va, new);
                    if opc != 0x98e {
                        set(&mut r, d, old);
                    }
                }
                (_, 0x38c) | (_, 0x38d) => {
                    // ATOMS.<op> / ATOMS.CAS: [Ra.Xn + off], scale 1 << bits 78..79 (nvdisasm).
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let ad = (((reg(&r, f(24, 8)) as i64) << f(78, 2)) + off) as usize;
                    assert!(ad % 4 == 0 && ad + 4 <= shared.len(), "shared atomic {ad:#x} outside {} bytes", shared.len());
                    let old = u32::from_le_bytes(shared[ad..ad + 4].try_into().unwrap());
                    let x = reg(&r, f(32, 8));
                    let new = if opc == 0x38d {
                        if old == x { reg(&r, f(64, 8)) } else { old }
                    } else {
                        atom_op(f(87, 4) as u32, bit(73), old, x)
                    };
                    shared[ad..ad + 4].copy_from_slice(&new.to_le_bytes());
                    set(&mut r, d, old);
                }
                (_, 0x983) | (_, 0x387) => {
                    // LDL / STL, 32-bit, within the QMD's local memory per thread.
                    assert_eq!(f(73, 3), 4, "32-bit local access");
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let ad = (reg(&r, f(24, 8)) as i64 + off) as usize;
                    assert!(ad % 4 == 0 && ad + 4 <= env.local_bytes as usize, "local access {ad:#x} outside {} bytes", env.local_bytes);
                    if th.local.len() < ad + 4 {
                        th.local.resize(ad + 4, 0);
                    }
                    if opc == 0x983 {
                        let v = u32::from_le_bytes(th.local[ad..ad + 4].try_into().unwrap());
                        set(&mut r, d, v);
                    } else {
                        let v = reg(&r, f(32, 8));
                        th.local[ad..ad + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                (_, 0x308) => {
                    // MUFU: SIN/COS take revolutions. The hardware is good to about 2^-22;
                    // the simulator computes the ideal value, so tests compare with a tolerance.
                    let x = fl(reg(&r, f(32, 8))) as f64;
                    let tau = core::f64::consts::TAU;
                    let v = match f(74, 4) {
                        0 => (x * tau).cos(),
                        1 => (x * tau).sin(),
                        2 => x.exp2(),
                        3 => x.log2(),
                        4 => 1.0 / x,
                        5 => 1.0 / x.sqrt(),
                        8 => x.sqrt(),
                        m => panic!("MUFU {m}"),
                    };
                    set(&mut r, d, (v as f32).to_bits());
                }
                (_, 0x3d0) => {
                    assert!(th.cores.is_none(), "a session in a session");
                    th.cores = Some(Box::new([[0; 4]; 64]));
                    assert!(bit(72), "slot 0x08 without .DUAL");
                }
                (_, 0x9d4) => {
                    // As many as it says belong to it, and none of them is anything else.
                    for k in 0..f(40, 5) {
                        assert!(matches!(self.r32(pc + 16 * k) & 0xfff, 0x3d1..=0x3d3), "TTUMACROFUSE over something else");
                    }
                    assert_eq!(self.r32(pc + 16 * f(40, 5) - 8) >> 10 & 1, 1, "a session without its end");
                }
                (_, 0x3d1) => {
                    let (a, b) = (f(64, 8), f(32, 8));
                    let next = |n: u64| if n == 255 { 0 } else { reg(&r, n + 1) };
                    let slots = th.cores.as_mut().expect("TTUST outside of a session");
                    slots[f(44, 12) as usize] = [reg(&r, a), next(a), reg(&r, b), next(b)];
                }
                (_, 0x3d3) => cores::go(self, th.cores.as_mut().expect("TTUGO outside of a session")),
                (_, 0x3d2) => {
                    let slot = th.cores.as_ref().expect("TTULD outside of a session")[f(44, 12) as usize];
                    for (k, n) in [d, f(64, 8)].into_iter().enumerate() {
                        if n != 255 {
                            set(&mut r, n, slot[2 * k]);
                            set(&mut r, n + 1, slot[2 * k + 1]);
                        }
                    }
                    if bit(74) {
                        th.cores = None;
                    }
                }
                (_, 0x381) | (_, 0x386) => {
                    assert!(bit(72), "64-bit address");
                    let size = f(73, 3);
                    let half = size < 4;
                    let words = match size {
                        0..=4 => 1,
                        5 => 2,
                        6 if opc == 0x381 => 4,
                        m => panic!("memory size {m}"),
                    };
                    let an = f(24, 8);
                    let addr = reg(&r, an) as u64 | (reg(&r, an + 1) as u64) << 32;
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let va = (addr as i64 + off) as u64;
                    if half {
                        // .U8 .S8 .U16 .S16: one or two bytes, zero- or sign-extended on load.
                        let n = if size < 2 { 1 } else { 2 };
                        assert!(va % n == 0, "{n}-byte access at {va:#x} not aligned");
                        assert!(opc == 0x381 || size % 2 == 0, "signed store size {size}");
                        let i = self.at(va);
                        if opc == 0x381 {
                            let v = match size {
                                0 => self.mem[i] as u32,
                                1 => self.mem[i] as i8 as i32 as u32,
                                2 => u16::from_le_bytes([self.mem[i], self.mem[i + 1]]) as u32,
                                _ => i16::from_le_bytes([self.mem[i], self.mem[i + 1]]) as i32 as u32,
                            };
                            set(&mut r, d, v);
                        } else {
                            let v = reg(&r, f(32, 8)).to_le_bytes();
                            self.mem[i..i + n as usize].copy_from_slice(&v[..n as usize]);
                        }
                    } else if opc == 0x381 {
                        assert!(va % (4 * words) == 0, "LDG at {va:#x} not aligned to its size");
                        for k in 0..words {
                            let v = self.r32(va + 4 * k);
                            set(&mut r, d + k, v);
                        }
                    } else {
                        assert!(va % (4 * words) == 0, "STG at {va:#x} not aligned to its size");
                        for k in 0..words {
                            let v = reg(&r, f(32, 8) + k);
                            self.w32(va + 4 * k, v);
                        }
                    }
                }
                _ => panic!("unknown instruction {opc:#x} at {:#x}", pc - 16),
            }
        }
        panic!("thread ran 2,000,000 instructions without an event");
    }
}

/// An atomic's new value: ADD, MIN, MAX (signed with `.S32`), EXCH.
fn atom_op(op: u32, signed: bool, old: u32, x: u32) -> u32 {
    match op {
        0 => old.wrapping_add(x),
        1 if signed => (old as i32).min(x as i32) as u32,
        1 => old.min(x),
        2 if signed => (old as i32).max(x as i32) as u32,
        2 => old.max(x),
        5 => old & x,
        6 => old | x,
        7 => old ^ x,
        8 => x,
        o => panic!("atomic op {o}"),
    }
}

struct Env {
    /// A graphics shader's header, in front of its code.
    header: Option<raster::Header>,
    local_bytes: u32,
    prog: u64,
    cb0: u64,
    cb0_size: u32,
    regs: u32,
    ctaid: [u32; 3],
    uses_bar: bool,
}

#[derive(Clone, Copy)]
enum Ev {
    Exit,
    Bar,
    /// At a TEX that takes its level from the neighbours: where, and what it samples.
    Slopes { pc: u64, place: [f32; 3] },
    /// At a shuffle: its address, destination register, this lane's value, its lane
    /// operand, the mode (IDX UP DOWN BFLY) and the clamp.
    Shfl { pc: u64, d: u64, val: u32, lane: u32, mode: u32, clamp: u32 },
    /// At a VOTE: destination register and predicate, this lane's vote, ALL (0) or ANY (1).
    Vote { pc: u64, d: u64, p: u64, val: bool, mode: u32 },
    /// At an IMMA.16832.S8.S8: its address, D, and this lane's A (4), B (2), C (4).
    Imma { pc: u64, d: u64, a: [u32; 4], b: [u32; 2], c: [u32; 4] },
    /// At an HMMA.16816.F32 (f16 inputs): the same fields.
    Hmma { pc: u64, d: u64, a: [u32; 4], b: [u32; 2], c: [u32; 4] },
}

struct Th {
    /// What it has told the ray tracing cores and they it, while it talks to them.
    cores: Option<Box<cores::Slots>>,
    pixel: raster::Pixel,
    r: [u32; 256],
    p: [bool; 8],
    pc: u64,
    tid: [u32; 3],
    lane: u32,
    at: Option<Ev>,
    done: bool,
    /// Convergence barriers this thread has joined (BSSY) and not left (BSYNC, BREAK).
    bars: u16,
    /// Local memory (register spills), grown on first touch.
    local: Vec<u8>,
}

/// The channel memory as the simulated GPU sees it: GPFIFO entries pointing at push
/// buffers in its memory; ringing the doorbell runs everything up to GPPut.
struct SimChannel {
    gpu: Gpu,
    gpfifo: Vec<u64>,
    userd: [u32; 64],
    get: u32,
    doorbells: u32,
}

impl Channel for SimChannel {
    fn barrier(&mut self) {} // Single-threaded coherent simulator.
    fn write_entry(&mut self, slot: u32, entry: u64) {
        self.gpfifo[slot as usize] = entry;
    }
    fn write_userd(&mut self, offset: usize, v: u32) {
        self.userd[offset / 4] = v;
    }
    fn read_userd(&mut self, offset: usize) -> Result<u32, ring::Error> {
        Ok(self.userd[offset / 4])
    }
    fn doorbell(&mut self, token: u32) {
        assert_eq!(token, 0x77);
        self.doorbells += 1;
        let put = self.userd[ring::USERD_GP_PUT / 4];
        while self.get != put {
            let e = self.gpfifo[self.get as usize];
            let addr = (e & 0xffff_fffc) | ((e >> 32) & 0xff) << 32;
            let words = ((e >> 42) & 0x1f_ffff) as usize;
            let seg: Vec<u32> = (0..words).map(|i| self.gpu.r32(addr + 4 * i as u64)).collect();
            self.gpu.run_push(&seg);
            self.get = (self.get + 1) % self.gpfifo.len() as u32;
            self.userd[ring::USERD_GP_GET / 4] = self.get;
        }
    }
}

struct Ctx {
    ch: SimChannel,
    ring: Ring,
    vram: Heap,
    fence: Timeline,
    pools: Option<push::TexturePools>,
}

impl Ctx {
    fn new() -> Ctx {
        let mut vram = Heap::new(Kind::Vram, VA, SIZE as u64);
        let fence_va = vram.alloc(256, 256).unwrap();
        Ctx {
            ch: SimChannel { gpu: Gpu::new(), gpfifo: vec![0; 64], userd: [0; 64], get: 0, doorbells: 0 },
            ring: Ring::new(64, 0x77).unwrap(),
            vram,
            fence: Timeline::new(fence_va),
            pools: None,
        }
    }
    fn buffer_f32(&mut self, data: &[f32]) -> u64 {
        let va = self.vram.alloc((data.len() * 4) as u64, 256).unwrap();
        for (i, v) in data.iter().enumerate() {
            self.ch.gpu.w32(va + 4 * i as u64, v.to_bits());
        }
        va
    }
    fn buffer_u32(&mut self, data: &[u32]) -> u64 {
        let va = self.vram.alloc((data.len() * 4) as u64, 256).unwrap();
        for (i, v) in data.iter().enumerate() {
            self.ch.gpu.w32(va + 4 * i as u64, *v);
        }
        va
    }
    fn read(&self, va: u64, n: usize) -> Vec<u32> {
        (0..n).map(|i| self.ch.gpu.r32(va + 4 * i as u64)).collect()
    }
    /// Records setup + upload + dispatch into one push buffer, submits it, waits on the fence.
    fn run(&mut self, k: &Kernel, root: &mut Root, groups: [u32; 3]) {
        let program = self.vram.alloc(k.bytes.len() as u64, 256).unwrap();
        let root_va = self.vram.alloc(sex_bobbin::abi::ROOT_SIZE as u64, 256).unwrap();
        let qmd_va = self.vram.alloc(256, 256).unwrap();
        let scratch = self.vram.alloc(1 << 16, 1 << 16).unwrap();
        let mut words = vec![0u32; 16384];
        let mut p = Push::new(&mut words);
        push::compute_setup(&mut p, &push::ComputeSetup { local_memory: scratch, local_memory_bytes: 1 << 16, local_per_tpc: 0, max_sm_count: 46 }).unwrap();
        if let Some(t) = &self.pools {
            push::texture_pools(&mut p, t).unwrap();
        }
        dispatch::upload_program(&mut p, program, k).unwrap();
        let point = self.fence.advance();
        dispatch::record(&mut p, k, root, Slots { program, root: root_va, qmd: qmd_va }, groups, None).unwrap();
        push::release_semaphore(&mut p, self.fence.address, point).unwrap();
        let n = p.len();
        let pb = self.vram.alloc((n * 4) as u64, 256).unwrap();
        for (i, w) in words[..n].iter().enumerate() {
            self.ch.gpu.w32(pb + 4 * i as u64, *w);
        }
        self.ring.submit_push(&mut self.ch, pb, n as u32).unwrap();
        assert!(Timeline::reached(self.ch.gpu.r32(self.fence.address), point), "fence not released");
    }
}

#[test]
fn vector_add_runs() {
    let k = compile(&samples::vector_add()).unwrap();
    let n = 1000usize;
    let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..1024).map(|i| 3.0 - i as f32).collect();
    let mut cx = Ctx::new();
    let (va, vb) = (cx.buffer_f32(&a), cx.buffer_f32(&b));
    let vc = cx.buffer_u32(&vec![0xdead_beef; 1024]);
    let mut root = Root::default();
    root.set_buffer(0, va, 4096).unwrap();
    root.set_buffer(1, vb, 4096).unwrap();
    root.set_buffer(2, vc, 4096).unwrap();
    root.set_push(0, &[n as u32]).unwrap();
    let groups = [(n as u32).div_ceil(k.local_size[0]), 1, 1];
    cx.run(&k, &mut root, groups);
    let c = cx.read(vc, 1024);
    for i in 0..1024 {
        if i < n {
            assert_eq!(f32::from_bits(c[i]), a[i] + b[i], "c[{i}]");
        } else {
            assert_eq!(c[i], 0xdead_beef, "c[{i}] past n must be untouched");
        }
    }
    assert_eq!(cx.ch.gpu.launches, 1);
    assert_eq!(cx.ch.doorbells, 1);
}

#[test]
fn saxpy_runs() {
    let k = compile(&samples::saxpy()).unwrap();
    let n = 300usize;
    let x: Vec<f32> = (0..384).map(|i| (i as f32).sin()).collect();
    let y: Vec<f32> = (0..384).map(|i| i as f32 / 7.0).collect();
    let alpha = 2.5f32;
    let mut cx = Ctx::new();
    let (vx, vy) = (cx.buffer_f32(&x), cx.buffer_f32(&y));
    let mut root = Root::default();
    root.set_buffer(0, vx, 384 * 4).unwrap();
    root.set_buffer(1, vy, 384 * 4).unwrap();
    root.set_push(0, &[n as u32, alpha.to_bits()]).unwrap();
    cx.run(&k, &mut root, [3, 1, 1]);
    let out = cx.read(vy, 384);
    for i in 0..384 {
        let want = if i < n { alpha.mul_add(x[i], y[i]) } else { y[i] };
        assert_eq!(f32::from_bits(out[i]), want, "y[{i}]");
    }
}

#[test]
fn int_mix_runs() {
    let k = compile(&samples::int_mix()).unwrap();
    let x: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let mut cx = Ctx::new();
    let (vx, vo) = (cx.buffer_u32(&x), cx.buffer_u32(&[0; 256]));
    let mut root = Root::default();
    root.set_buffer(0, vx, 1024).unwrap();
    root.set_buffer(1, vo, 1024).unwrap();
    cx.run(&k, &mut root, [8, 1, 1]);
    let out = cx.read(vo, 256);
    for i in 0..256 {
        let v = x[i];
        let want = ((v << 3) ^ (v >> 1)) & 0xff | v.wrapping_mul(7).wrapping_sub(5);
        assert_eq!(out[i], want, "o[{i}]");
    }
}

/// One Ozaki-II residue slice (`samples::residue_gemm`): 13 x 11 times 11 x 9 signed
/// residues of modulus 251 (|r| <= 125), summed exactly in 32 bits.
#[test]
fn residue_gemm_runs() {
    let k = compile(&samples::residue_gemm()).unwrap();
    let (m, n, kd) = (13usize, 9usize, 11usize);
    let r = |s: usize| ((s.wrapping_mul(2654435761) >> 7) % 251) as i32 - 125;
    let a: Vec<i32> = (0..m * kd).map(|i| r(i)).collect();
    let b: Vec<i32> = (0..kd * n).map(|i| r(i + 1000)).collect();
    let mut cx = Ctx::new();
    let va = cx.buffer_u32(&a.iter().map(|&v| v as u32).collect::<Vec<_>>());
    let vb = cx.buffer_u32(&b.iter().map(|&v| v as u32).collect::<Vec<_>>());
    let vc = cx.buffer_u32(&vec![0xdead_beef; m * n + 64]);
    let mut root = Root::default();
    root.set_buffer(0, va, (m * kd * 4) as u32).unwrap();
    root.set_buffer(1, vb, (kd * n * 4) as u32).unwrap();
    root.set_buffer(2, vc, ((m * n + 64) * 4) as u32).unwrap();
    root.set_push(0, &[(m * n) as u32, n as u32, kd as u32]).unwrap();
    cx.run(&k, &mut root, [((m * n) as u32).div_ceil(k.local_size[0]), 1, 1]);
    let c = cx.read(vc, m * n + 64);
    for i in 0..m {
        for j in 0..n {
            let want: i32 = (0..kd).map(|t| a[i * kd + t] * b[t * n + j]).sum();
            assert_eq!(c[i * n + j] as i32, want, "c[{i},{j}]");
        }
    }
    assert!(c[m * n..].iter().all(|&w| w == 0xdead_beef), "past m*n must be untouched");
}

#[test]
fn ring_wraps_and_backs_off() {
    let mut cx = Ctx::new();
    let mut words = vec![0u32; 64];
    let mut p = Push::new(&mut words);
    let pb = cx.vram.alloc(256, 256).unwrap();
    let point = cx.fence.advance();
    push::release_semaphore(&mut p, cx.fence.address, point).unwrap();
    let n = p.len();
    for (i, w) in words[..n].iter().enumerate() {
        cx.ch.gpu.w32(pb + 4 * i as u64, *w);
    }
    // 200 submissions through a 64-entry ring: GPGet keeps up, so none fail.
    for _ in 0..200 {
        cx.ring.submit_push(&mut cx.ch, pb, n as u32).unwrap();
    }
    assert_eq!(cx.ring.put(), 200 % 64);
    assert_eq!(cx.ch.doorbells, 200);
    // A ring whose GPU never advances fills and then refuses.
    struct Stuck([u32; 64]);
    impl Channel for Stuck {
        fn barrier(&mut self) {}
        fn write_entry(&mut self, _: u32, _: u64) {}
        fn write_userd(&mut self, o: usize, v: u32) {
            self.0[o / 4] = v
        }
        fn read_userd(&mut self, o: usize) -> Result<u32, ring::Error> {
            Ok(self.0[o / 4])
        }
        fn doorbell(&mut self, _: u32) {}
    }
    let mut s = Stuck([0; 64]);
    let mut r = Ring::new(8, 1).unwrap();
    for _ in 0..7 {
        r.submit(&mut s, &[0]).unwrap();
    }
    assert_eq!(r.submit(&mut s, &[0]), Err(ring::Error::Full));
    s.0[ring::USERD_GP_GET / 4] = 3;
    r.submit(&mut s, &[0, 0, 0]).unwrap();
}

/// Zebra's first GPU kernel (xirtus/zebra 92714cc, `kernels/vulkan/dequant_q4k.comp`):
/// Q4_K blocks to f32, compiled by glslang with no optimizer, so it brings function
/// calls, local variables, if/else, `uint -> float` and `unpackHalf2x16`. The expected
/// output is Zebra's CPU reference (checked bit for bit against gguf-py).
#[test]
fn zebra_dequant_q4k_matches_the_cpu_reference() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/dequant_q4k.spv")).unwrap();
    let k = compile(&spv).unwrap();
    let input = include_bytes!("zebra/dequant_q4k.in.bin");
    let want: Vec<u32> = include_bytes!("zebra/dequant_q4k.out.bin").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let words: Vec<u32> = input.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = want.len();
    let mut cx = Ctx::new();
    let src = cx.buffer_u32(&words);
    let dst = cx.buffer_u32(&vec![0; n]);
    let mut root = Root::default();
    root.set_buffer(0, src, input.len() as u32).unwrap();
    root.set_buffer(1, dst, (n * 4) as u32).unwrap();
    root.set_push(0, &[n as u32]).unwrap();
    cx.run(&k, &mut root, [(n as u32).div_ceil(k.local_size[0]), 1, 1]);
    let got = cx.read(dst, n);
    for i in 0..n {
        assert_eq!(got[i], want[i], "y[{i}]: {} vs {}", f32::from_bits(got[i]), f32::from_bits(want[i]));
    }
}

/// Zebra's rotary position embedding (xirtus/zebra ca56499, `kernels/vulkan/rope.comp`),
/// glslang with no optimizer: unsigned division, `?:` as if/else, sin and cos. Both pair
/// layouts against Zebra's CPU reference; MUFU is approximate, so within 1e-5.
#[test]
fn zebra_rope_matches_the_cpu_reference() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/rope.spv")).unwrap();
    let k = compile(&spv).unwrap();
    assert_eq!(k.push_bytes, 20);
    let le = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let x = le(include_bytes!("zebra/rope.x.in.bin"));
    let freq = le(include_bytes!("zebra/rope.freq.bin"));
    let (heads, head_dim, rot, pos) = (4u32, 64u32, 64u32, 37u32);
    assert_eq!(x.len() as u32, heads * head_dim);
    for (mode, want) in [(0u32, le(include_bytes!("zebra/rope.mode0.out.bin"))), (1, le(include_bytes!("zebra/rope.mode1.out.bin")))] {
        let mut cx = Ctx::new();
        let vx = cx.buffer_u32(&x);
        let vf = cx.buffer_u32(&freq);
        let mut root = Root::default();
        root.set_buffer(0, vx, (x.len() * 4) as u32).unwrap();
        root.set_buffer(1, vf, (freq.len() * 4) as u32).unwrap();
        root.set_push(0, &[heads, head_dim, rot, pos, mode]).unwrap();
        let threads = heads * rot / 2;
        cx.run(&k, &mut root, [threads.div_ceil(k.local_size[0]), 1, 1]);
        let got = cx.read(vx, x.len());
        for i in 0..x.len() {
            let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
            assert!((g - w).abs() <= 1e-5, "mode {mode} x[{i}]: {g} vs {w}");
        }
    }
}

#[test]
fn unsigned_division_covers_the_edges() {
    // o[i] = a[i] / b[i] and o[i + 64] = a[i] % b[i], including divisors of 2^31 and up.
    let k = compile(&samples::udiv_umod()).unwrap();
    let pairs: [(u32, u32); 64] = core::array::from_fn(|i| {
        let i = i as u32;
        let a: u32 = [0, 1, 7, 100, 0xffff_ffff, 0x8000_0000, 0xfffe_0001, 12345678][(i % 8) as usize];
        let b = [1, 2, 3, 7, 0x8000_0000, 0xffff_ffff, 0x8000_0001, 65536][(i / 8) as usize];
        (a, b)
    });
    let mut cx = Ctx::new();
    let va = cx.buffer_u32(&pairs.map(|p| p.0));
    let vb = cx.buffer_u32(&pairs.map(|p| p.1));
    let vo = cx.buffer_u32(&[0; 128]);
    let mut root = Root::default();
    root.set_buffer(0, va, 256).unwrap();
    root.set_buffer(1, vb, 256).unwrap();
    root.set_buffer(2, vo, 512).unwrap();
    cx.run(&k, &mut root, [64u32.div_ceil(k.local_size[0]), 1, 1]);
    let o = cx.read(vo, 128);
    for (i, (a, b)) in pairs.iter().enumerate() {
        assert_eq!(o[i], a / b, "{a:#x} / {b:#x}");
        assert_eq!(o[i + 64], a % b, "{a:#x} % {b:#x}");
    }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Reductions add in a different order than the CPU, and MUFU is approximate.
fn assert_close(name: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f32;
    for i in 0..got.len() {
        let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
        let err = (g - w).abs() / w.abs().max(1e-3);
        worst = worst.max(err);
        assert!(err <= 1e-5, "{name}[{i}]: {g} vs {w} (relative {err:e})");
    }
    println!("{name}: {} values, worst relative error {worst:e}", got.len());
}

fn zebra(k: &[u8]) -> Kernel {
    compile(&sex_bobbin::spirv::words_from_bytes(k).unwrap()).unwrap()
}

/// Zebra's RMS norm (xirtus/zebra b921c906): loops, shared memory and barrier().
#[test]
fn zebra_rms_norm_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/rms_norm.spv"));
    assert_eq!((k.shared_bytes, k.barriers), (1024, 1));
    let x = words(include_bytes!("zebra/rms_norm.x.in.bin"));
    let w = words(include_bytes!("zebra/rms_norm.w.in.bin"));
    let want = words(include_bytes!("zebra/rms_norm.out.bin"));
    let mut cx = Ctx::new();
    let (vx, vw, vy) = (cx.buffer_u32(&x), cx.buffer_u32(&w), cx.buffer_u32(&vec![0; x.len()]));
    let mut root = Root::default();
    root.set_buffer(0, vx, (x.len() * 4) as u32).unwrap();
    root.set_buffer(1, vw, (w.len() * 4) as u32).unwrap();
    root.set_buffer(2, vy, (x.len() * 4) as u32).unwrap();
    root.set_push(0, &[1000, 1e-5f32.to_bits()]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    assert_close("rms_norm", &cx.read(vy, x.len()), &want);
}

/// Zebra's softmax: two reductions (max, then sum) through shared memory, exp(), and
/// the row padding past `len` left untouched.
#[test]
fn zebra_softmax_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/softmax.spv"));
    let s = words(include_bytes!("zebra/softmax.in.bin"));
    let want = words(include_bytes!("zebra/softmax.out.bin"));
    let mut cx = Ctx::new();
    let vs = cx.buffer_u32(&s);
    let mut root = Root::default();
    root.set_buffer(0, vs, (s.len() * 4) as u32).unwrap();
    root.set_push(0, &[700, 768]).unwrap();
    cx.run(&k, &mut root, [3, 1, 1]);
    let got = cx.read(vs, s.len());
    for row in 0..3 {
        assert_eq!(&got[row * 768 + 700..row * 768 + 768], &s[row * 768 + 700..row * 768 + 768], "row {row} padding");
    }
    assert_close("softmax", &got, &want);
}

/// Zebra's Q4_K matrix-vector product: nested loops, if/else with calls inside a loop,
/// a 32 x 4 workgroup, and subgroupAdd as a SHFL.BFLY butterfly.
#[test]
fn zebra_matvec_q4k_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/matvec_q4k.spv"));
    assert_eq!(k.local_size, [32, 4, 1]);
    let w = words(include_bytes!("zebra/matvec_q4k.w.in.bin"));
    let x = words(include_bytes!("zebra/matvec_q4k.x.in.bin"));
    let want = words(include_bytes!("zebra/matvec_q4k.out.bin"));
    let mut cx = Ctx::new();
    let (vw, vx, vo) = (cx.buffer_u32(&w), cx.buffer_u32(&x), cx.buffer_u32(&[0; 8]));
    let mut root = Root::default();
    root.set_buffer(0, vw, (w.len() * 4) as u32).unwrap();
    root.set_buffer(1, vx, (x.len() * 4) as u32).unwrap();
    root.set_buffer(2, vo, 24).unwrap();
    root.set_push(0, &[512, 6]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    let got = cx.read(vo, 8);
    assert_close("matvec_q4k", &got[..6], &want);
    assert_eq!(&got[6..], &[0, 0], "rows past 6 untouched");
}

#[test]
fn a_copy_under_an_if_in_a_loop_keeps_its_iteration() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("regress/pred_copy_in_loop.spv")).unwrap();
    let k = compile(&spv).unwrap();
    sex_bobbin::sched::verify(&k.code).unwrap();
    let mut cx = Ctx::new();
    let o = cx.buffer_u32(&[0u32; 32 * 4]);
    let mut root = Root::default();
    root.set_buffer(0, o, 32 * 4 * 4).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);
    let got = cx.read(o, 32 * 4);
    for g in 0..32u32 {
        assert_eq!(got[g as usize], 10 + g, "x for invocation {g}");
        for i in 0..3u32 {
            assert_eq!(got[(32 + g * 3 + i) as usize], i + 10 + g);
        }
    }
}

/// IEEE half to f32, exactly: normals, subnormals, zeros, infinities and NaNs.
/// Nearest-even IEEE half for `v` (overflow to infinity, subnormals kept).
fn f64_to_half_bits(v: f64) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = v.abs();
    if a.is_nan() {
        return 0x7e00;
    }
    // Quantum of the half binade holding `a` (subnormal quantum 2^-24).
    let e = if a < f64::MIN_POSITIVE { -24 } else { (a.log2().floor() as i32).max(-14) - 10 };
    let q = (2f64).powi(e);
    let mut m = (a / q).round_ties_even();
    let mut e = e;
    if m >= 2048.0 {
        m /= 2.0;
        e += 1;
    }
    let v = m * (2f64).powi(e);
    if v >= 65520.0 {
        return sign | 0x7c00;
    }
    sign | sex_bobbin::tensor::f32_to_f16(v as f32)
}

fn half_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: m * 2^-24, exact in f32.
            let v = (m as f32) * f32::from_bits(0x3380_0000);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7f80_0000,
        // Any NaN: NVIDIA's canonical 0x7fffffff, as HADD2.F32 gives it (x17 v510).
        (31, _) => 0x7fff_ffff,
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[test]
fn unrolled_loops_fused_math_and_halves_compute_what_the_shader_says() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("regress/unroll_fold_fuse.spv")).unwrap();
    let k = compile(&spv).unwrap();
    sex_bobbin::sched::verify(&k.code).unwrap();
    // The 4-trip counting loops are straight-line code; the 12-trip one stays a loop,
    // and so does the one whose step comes before its test.
    let bssy = k.code.iter().filter(|i| matches!(i.op, sex_bobbin::sm86::Op::Bssy { .. })).count();
    assert_eq!(bssy, 2, "the 12-trip loop and the step-before-test loop are left");
    assert!(k.code.iter().any(|i| matches!(i.op, sex_bobbin::sm86::Op::Ffma { .. })), "t * 2 + x fuses");
    assert!(k.code.iter().any(|i| matches!(i.op, sex_bobbin::sm86::Op::Hadd2F32 { .. })));

    let xs: Vec<f32> = (0..128).map(|i| (i % 7) as f32 - 3.0).chain([1.0 + 1.0 / 4096.0, 1.0 + 1.0 / 4096.0, -1.0]).collect();
    let halves = [0x3c00u16, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x03ff, 0x7bff, 0x7e00];
    let hs: Vec<u32> = (0..32).map(|g| halves[g % 8] as u32 | (halves[(g + 3) % 8] as u32) << 16).collect();
    let mut cx = Ctx::new();
    let xb = cx.buffer_u32(&xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let hb = cx.buffer_u32(&hs);
    let o = cx.buffer_u32(&[0u32; 32 * 7]);
    let mut root = Root::default();
    root.set_buffer(0, xb, xs.len() as u32 * 4).unwrap();
    root.set_buffer(1, hb, 32 * 4).unwrap();
    root.set_buffer(2, o, 32 * 7 * 4).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);
    let got = cx.read(o, 32 * 7);
    // Small integers: every sum and product is exact, fused or not.
    let p = xs[128] * xs[129] + xs[130];
    assert_ne!(p, xs[128].mul_add(xs[129], xs[130]), "the test needs fusing to show");
    for g in 0..32usize {
        let x = |i: usize| xs[i];
        let s: f32 = (0..4).map(|k| x(g * 4 + k) * (k + 1) as f32).sum();
        let t = (0..4).rev().fold(0.0f32, |t, k| t * 2.0 + x(g * 4 + k));
        let u: f32 = (0..12).map(|k| x((g + k) & 127)).sum();
        let want = [s, t, u, half_bits_to_f32(halves[g % 8]), half_bits_to_f32(halves[(g + 3) % 8]), p, 4.0];
        for (n, w) in want.iter().enumerate() {
            assert_eq!(got[g * 7 + n], w.to_bits(), "invocation {g} output {n}: {} vs {w}", f32::from_bits(got[g * 7 + n]));
        }
    }
}

/// Ozaki-II residue slice on the tensor cores (`imma::residue_gemm_imma`): 32 x 64
/// times 64 x 24 signed residues of modulus 251, IMMA.16832.S8.S8 per 32 of K, against
/// the plain integer product. The simulator plays the PTX ISA's m16n8k32 fragments.
#[test]
fn residue_gemm_imma_runs() {
    let (m, n, kd) = (32usize, 24usize, 64usize);
    let k = sex_bobbin::imma::residue_gemm_imma((kd / 32) as u32).unwrap();
    sex_bobbin::sched::verify(&k.code).unwrap();
    let r = |s: usize| (((s.wrapping_mul(2654435761) >> 7) % 251) as i32 - 125) as i8;
    let a: Vec<i8> = (0..m * kd).map(r).collect(); // row-major
    let bt: Vec<i8> = (0..n * kd).map(|i| r(i + 5000)).collect(); // column-major: bt[col * k + t]
    let pack = |v: &[i8]| -> Vec<u32> { v.chunks(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect() };
    let mut cx = Ctx::new();
    let va = cx.buffer_u32(&pack(&a));
    let vb = cx.buffer_u32(&pack(&bt));
    let vc = cx.buffer_u32(&vec![0xdead_beef; m * n]);
    let mut root = Root::default();
    root.set_buffer(0, va, (m * kd) as u32).unwrap();
    root.set_buffer(1, vb, (n * kd) as u32).unwrap();
    root.set_buffer(2, vc, (m * n * 4) as u32).unwrap();
    root.set_push(0, &[kd as u32, n as u32]).unwrap();
    cx.run(&k, &mut root, [(n / 8) as u32, (m / 16) as u32, 1]);
    let c = cx.read(vc, m * n);
    for i in 0..m {
        for j in 0..n {
            let want: i32 = (0..kd).map(|t| a[i * kd + t] as i32 * bt[j * kd + t] as i32).sum();
            assert_eq!(c[i * n + j] as i32, want, "c[{i},{j}]");
        }
    }
}

/// The same tile kernel on HMMA.16816.F32 (f16 inputs, f32 sums): 32 x 48 times
/// 48 x 16 halves with small integer values, so every sum is exact in any order.
#[test]
fn tile_mma_f16_runs() {
    use sex_bobbin::imma::{tile_mma, Mma};
    let (m, n, kd) = (32usize, 16usize, 48usize); // K = 48 halves = 96 bytes = 3 steps
    let k = tile_mma(Mma::F16, 3).unwrap();
    sex_bobbin::sched::verify(&k.code).unwrap();
    let val = |s: usize| ((s.wrapping_mul(2654435761) >> 9) % 15) as i32 - 7;
    let to_half = |v: i32| -> u16 { if v == 0 { 0 } else { let a = v.unsigned_abs(); let e = 31 - a.leading_zeros(); let man = (a << (10 - e)) & 0x3ff; ((v < 0) as u16) << 15 | ((e + 15) as u16) << 10 | man as u16 } };
    let a: Vec<i32> = (0..m * kd).map(val).collect();
    let bt: Vec<i32> = (0..n * kd).map(|i| val(i + 777)).collect();
    for v in -7..=7 { assert_eq!(half_bits_to_f32(to_half(v)), v as f32); }
    let pack = |v: &[i32]| -> Vec<u32> { v.chunks(2).map(|c| to_half(c[0]) as u32 | (to_half(c[1]) as u32) << 16).collect() };
    let mut cx = Ctx::new();
    let va = cx.buffer_u32(&pack(&a));
    let vb = cx.buffer_u32(&pack(&bt));
    let vc = cx.buffer_u32(&vec![0xdead_beef; m * n]);
    let mut root = Root::default();
    root.set_buffer(0, va, (m * kd * 2) as u32).unwrap();
    root.set_buffer(1, vb, (n * kd * 2) as u32).unwrap();
    root.set_buffer(2, vc, (m * n * 4) as u32).unwrap();
    root.set_push(0, &[(kd * 2) as u32, n as u32]).unwrap();
    cx.run(&k, &mut root, [(n / 8) as u32, (m / 16) as u32, 1]);
    let c = cx.read(vc, m * n);
    for i in 0..m {
        for j in 0..n {
            let want: i32 = (0..kd).map(|t| a[i * kd + t] * bt[j * kd + t]).sum();
            assert_eq!(f32::from_bits(c[i * n + j]), want as f32, "c[{i},{j}]");
        }
    }
}

/// The simulated GA104 as a Satin [`device::Queue`]: CPU writes go straight into its
/// memory, `execute` runs the push words the device wrote there.
pub(crate) struct SimQueue(pub(crate) Gpu);

impl sex_satin::device::Queue for SimQueue {
    fn write(&mut self, va: u64, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.0.w32(va + 4 * i as u64, *w);
        }
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        for (i, w) in out.iter_mut().enumerate() {
            *w = self.0.r32(va + 4 * i as u64);
        }
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        let seg: Vec<u32> = (0..words as u64).map(|i| self.0.r32(va + 4 * i)).collect();
        self.0.run_push(&seg);
        Ok(())
    }
}

#[test]
fn the_compute_api_runs_dependent_dispatches_and_frees_its_memory() {
    use sex_satin::device::Device;
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(SimQueue(Gpu::new()), VA, 4 << 20, setup).unwrap();
    let add = dev.create_pipeline(&samples::vector_add()).unwrap();
    let saxpy = dev.create_pipeline(&samples::saxpy()).unwrap();
    let n = 1000usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..n).map(|i| 7.0 - i as f32).collect();
    let bytes = (n * 4) as u64;
    let (ba, bb, bc, bd) = (dev.create_buffer(bytes).unwrap(), dev.create_buffer(bytes).unwrap(), dev.create_buffer(bytes).unwrap(), dev.create_buffer(bytes).unwrap());
    dev.write(&ba, 0, &a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).unwrap();
    dev.write(&bb, 0, &b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).unwrap();
    dev.write(&bd, 0, &vec![1.5f32.to_bits(); n]).unwrap();
    let before = dev.used();
    for round in 0..3 {
        let mut c = dev.commands();
        // c = a + b, then d = alpha * c + d: the second reads what the first wrote.
        c.dispatch(&mut dev, &add, &[&ba, &bb, &bc], &[n as u32], [(n as u32).div_ceil(add.kernel.local_size[0]), 1, 1]).unwrap();
        c.dispatch(&mut dev, &saxpy, &[&bc, &bd], &[n as u32, 2.0f32.to_bits()], [(n as u32).div_ceil(saxpy.kernel.local_size[0]), 1, 1]).unwrap();
        dev.submit(c).unwrap();
        assert_eq!(dev.used(), before, "round {round}: transient memory freed");
    }
    let mut d = vec![0u32; n];
    dev.read(&bd, 0, &mut d).unwrap();
    for i in 0..n {
        let c = a[i] + b[i];
        let mut want = 1.5f32;
        for _ in 0..3 {
            want = 2.0f32.mul_add(c, want);
        }
        assert_eq!(f32::from_bits(d[i]), want, "d[{i}]");
    }
    assert_eq!(dev.queue.0.launches, 6);
}

/// Descriptor sets through the compute API: each buffer goes to the slot the kernel
/// gave its (set, binding).
#[test]
fn the_compute_api_binds_descriptor_sets() {
    use sex_satin::device::Device;
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(SimQueue(Gpu::new()), VA, 4 << 20, setup).unwrap();
    let p = dev.create_pipeline(&samples::descriptor_sets()).unwrap();
    let a: Vec<u32> = (0..64u32).map(|i| i * 11 + 3).collect();
    let b: Vec<u32> = (0..64u32).map(|i| 1000 - i).collect();
    let bufs: Vec<_> = (0..5).map(|_| dev.create_buffer(256).unwrap()).collect();
    dev.write(&bufs[0], 0, &a).unwrap();
    dev.write(&bufs[1], 0, &b).unwrap();
    let mut c = dev.commands();
    // set 1 binding 1 is unused by the kernel; any buffer may sit there.
    let sets: [&[&sex_satin::device::Buffer]; 3] = [&[&bufs[0]], &[&bufs[1], &bufs[4], &bufs[2]], &[&bufs[4], &bufs[3]]];
    c.dispatch_sets(&mut dev, &p, &sets, &[], [1, 1, 1]).unwrap();
    dev.submit(c).unwrap();
    let (mut o, mut q) = (vec![0u32; 64], vec![0u32; 64]);
    dev.read(&bufs[2], 0, &mut o).unwrap();
    dev.read(&bufs[3], 0, &mut q).unwrap();
    for i in 0..64 {
        assert_eq!(o[i], a[i] * 3 + b[i], "o[{i}]");
        assert_eq!(q[i], a[i] ^ b[i], "p[{i}]");
    }
}

/// Images through the compute API: one dispatch's stores reach the next dispatch's
/// loads and texture fetches, twice over.
#[test]
fn the_compute_api_stores_and_samples_images() {
    use sex_satin::device::Device;
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(SimQueue(Gpu::new()), VA, 4 << 20, setup).unwrap();
    assert_eq!(sex_satin::image_check::run(&mut dev), Ok(0));
    assert_eq!(dev.queue.0.launches, 6);
}

/// Shaders ask the program for pieces of a file and log lines, in rings with room and
/// without; places they take and leave empty are passed over.
#[test]
fn shaders_ask_the_program_for_things() {
    use sex_satin::device::Device;
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(SimQueue(Gpu::new()), VA, 4 << 20, setup).unwrap();
    let before = dev.used();
    let r = sex_satin::request_check::run(&mut dev, false).unwrap();
    eprintln!("{r:?}");
    assert_eq!((r.wrong, r.during, r.waited), (0, 0, None));
    assert!(r.logged >= 64 && r.dropped > 0 && r.served > 576);
    assert_eq!(dev.used(), before);
}

/// A tree of Rust references, walked by a shader through the same references.
#[test]
fn a_shader_walks_the_cpus_own_tree() {
    use sex_satin::{device::Device, shared_check};
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut memory = vec![0u64; shared_check::BYTES.div_ceil(8)];
    let mut gpu = Gpu::new();
    gpu.same = (memory.as_ptr() as u64, shared_check::BYTES as u64);
    let mut dev = Device::new(SimQueue(gpu), VA, 4 << 20, setup).unwrap();
    assert_eq!(shared_check::run(&mut dev, &mut memory), Ok(0));
}

/// Every texture shape through the compute API: filtering, levels, layers and faces, and
/// stores the CPU then finds where the layout says.
#[test]
fn the_compute_api_reads_and_writes_tiled_textures() {
    use sex_satin::device::Device;
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    let before = dev.used();
    let wrong = sex_satin::texture_check::run(&mut dev).unwrap();
    assert!(wrong.none() && wrong.rounded == 0, "{wrong:?}");
    let wrong = sex_satin::texture_check::run_atomics(&mut dev).unwrap();
    assert!(wrong.none(), "{wrong:?}");
    assert_eq!(dev.queue.0.launches, 3 + 2 + 1 + 15 * 3);
    // Only the pools stay.
    assert_eq!(dev.used() - before, 40 << 10);
}

/// std's float math for the stage V4 references.
struct StdMath;
impl sex_bobbin::samples::lang::FloatMath for StdMath {
    fn floor(&self, x: f32) -> f32 { x.floor() }
    fn ceil(&self, x: f32) -> f32 { x.ceil() }
    fn trunc(&self, x: f32) -> f32 { x.trunc() }
    fn fma(&self, a: f32, b: f32, c: f32) -> f32 { a.mul_add(b, c) }
    fn powf(&self, x: f32, y: f32) -> f32 { x.powf(y) }
    fn ln(&self, x: f32) -> f32 { x.ln() }
    fn exp2(&self, x: f32) -> f32 { x.exp2() }
    fn atan2(&self, y: f32, x: f32) -> f32 { y.atan2(x) }
    fn sin(&self, x: f32) -> f32 { x.sin() }
    fn cos(&self, x: f32) -> f32 { x.cos() }
    fn log2(&self, x: f32) -> f32 { x.log2() }
    fn sqrt(&self, x: f32) -> f32 { x.sqrt() }
    fn tanh(&self, x: f32) -> f32 { x.tanh() }
}

/// Stage V4: conditions, selects, phis, nested ifs, break/continue, signed and float
/// math, conversions, comparisons, vectors and atomics, each kernel run on the
/// simulated GPU against plain Rust (the same cases `run bobbinsuite` runs on the RTX).
#[test]
fn shader_language_kernels_run() {
    run_lang(&sex_bobbin::Options::default());
}

/// The same kernels squeezed into 16 registers: values spill to local memory (LDL/STL)
/// and every result must still match.
#[test]
fn shader_language_kernels_run_with_spills() {
    let spilled = run_lang(&sex_bobbin::Options { max_regs: 16, ..Default::default() });
    assert!(spilled >= 3, "only {spilled} kernels spilled");
}

/// Runs every stage-V4 kernel; returns how many used local memory.
fn run_lang(opts: &sex_bobbin::Options) -> usize {
    use sex_bobbin::samples::lang;
    let mut spilled = 0;
    for case in lang::cases(&StdMath) {
        let k = sex_bobbin::compile_with(&case.spirv, opts).unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
        sex_bobbin::sched::verify(&k.code).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert!(k.regs <= opts.max_regs.max(16), "{}: {} registers", case.name, k.regs);
        spilled += (k.local_bytes > 0) as usize;
        let mut cx = Ctx::new();
        let mut root = Root::default();
        let vas: Vec<u64> = case.buffers.iter().map(|b| cx.buffer_u32(b)).collect();
        for (n, (va, b)) in vas.iter().zip(&case.buffers).enumerate() {
            root.set_buffer(n as u32, *va, (b.len() * 4) as u32).unwrap();
        }
        let push: Vec<u32> = case.addresses.iter().flat_map(|&s| [vas[s] as u32, (vas[s] >> 32) as u32]).collect();
        root.set_push(0, &push).unwrap();
        if !case.images.is_empty() {
            let (headers, samplers) = sex_satin::image::case_pools(&case, &k, &mut root, |n| vas[n]).unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
            cx.pools = Some(push::TexturePools {
                header_pool: cx.buffer_u32(&headers),
                headers: headers.len() as u32 / 8,
                sampler_pool: cx.buffer_u32(&samplers),
                samplers: samplers.len() as u32 / 8,
            });
        }
        cx.run(&k, &mut root, [1, 1, 1]);
        for (binding, want, tol) in &case.checks {
            let got = cx.read(vas[*binding], want.len());
            for (i, ((&g, &w), &t)) in got.iter().zip(want).zip(tol).enumerate() {
                assert!(lang::close(g, w, t), "{} (local {} bytes) binding {binding} word {i}: got {g:#010x} ({}) want {w:#010x} ({})", case.name, k.local_bytes, f32::from_bits(g), f32::from_bits(w));
            }
        }
    }
    spilled
}

#[test]
fn half_floats_load_compute_convert_and_store() {
    let k = compile(&samples::half_math()).unwrap();
    assert!(k.code.iter().any(|i| matches!(i.op, sex_bobbin::sm86::Op::Hop2 { op: sex_bobbin::sm86::H2::Fma, .. })));
    let n = 200usize;
    let h = |v: f32| sex_bobbin::tensor::f32_to_f16(v);
    let x: Vec<u16> = (0..256).map(|i| h((i as f32 - 100.0) * 0.125)).collect();
    let y: Vec<u16> = (0..256).map(|i| h(1.5 - (i % 17) as f32 * 0.25)).collect();
    let pack = |v: &[u16]| -> Vec<u32> { v.chunks(2).map(|c| c[0] as u32 | (c[1] as u32) << 16).collect() };
    let mut cx = Ctx::new();
    let (va, vb) = (cx.buffer_u32(&pack(&x)), cx.buffer_u32(&pack(&y)));
    let vo = cx.buffer_u32(&vec![0xdead_beef; 128]);
    let vf = cx.buffer_u32(&vec![0xdead_beef; 256]);
    let mut root = Root::default();
    root.set_buffer(0, va, 512).unwrap();
    root.set_buffer(1, vb, 512).unwrap();
    root.set_buffer(2, vo, 512).unwrap();
    root.set_buffer(3, vf, 1024).unwrap();
    root.set_push(0, &[n as u32]).unwrap();
    cx.run(&k, &mut root, [(n as u32).div_ceil(64), 1, 1]);
    let (o, fo) = (cx.read(vo, 128), cx.read(vf, 256));
    let r16 = |v: f64| f64_to_half_bits(v);
    let f = |b: u16| half_bits_to_f32(b) as f64;
    for i in 0..256 {
        let got_o = (o[i / 2] >> (16 * (i % 2))) as u16;
        if i >= n {
            assert_eq!(got_o, if i % 2 == 0 { 0xbeef } else { 0xdead }, "o[{i}] untouched");
            assert_eq!(fo[i], 0xdead_beef, "f[{i}] untouched");
            continue;
        }
        let s = r16(f(x[i]) + f(y[i]));
        let p = r16(f(s) * f(x[i]));
        let q = r16(f(p) * f(y[i]) + f(s));
        assert_eq!(got_o, q ^ 0x8000, "o[{i}]");
        let d = r16(f(x[i]) - f(y[i]));
        let want = (f(q) as f32) + (f(d) as f32) * 0.5;
        assert_eq!(f32::from_bits(fo[i]), want, "f[{i}]");
    }
}

/// Zebra's decoder-layer kernels (xirtus/zebra kernels/vulkan, fixtures from Zebra's
/// CPU code in tests/kernel_fixtures.rs).
fn halves16(b: &[u8]) -> Vec<u32> {
    // Two halves a word, as the cache buffers hold them.
    words(b)
}

#[test]
fn zebra_matvec_q6k_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/matvec_q6k.spv"));
    let w = words(include_bytes!("zebra/matvec_q6k.w.in.bin"));
    let x = words(include_bytes!("zebra/matvec_q6k.x.in.bin"));
    let want = words(include_bytes!("zebra/matvec_q6k.out.bin"));
    let mut cx = Ctx::new();
    let (vw, vx, vo) = (cx.buffer_u32(&w), cx.buffer_u32(&x), cx.buffer_u32(&[0; 8]));
    let mut root = Root::default();
    root.set_buffer(0, vw, (w.len() * 4) as u32).unwrap();
    root.set_buffer(1, vx, (x.len() * 4) as u32).unwrap();
    root.set_buffer(2, vo, 24).unwrap();
    root.set_push(0, &[512, 6]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    let got = cx.read(vo, 8);
    assert_close("matvec_q6k", &got[..6], &want);
    assert_eq!(&got[6..], &[0, 0], "rows past 6 untouched");
}

#[test]
fn zebra_matvec_a4_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/matvec_a4.spv"));
    let w = words(include_bytes!("zebra/matvec_a4.w.in.bin"));
    let x = words(include_bytes!("zebra/matvec_a4.x.in.bin"));
    let want = words(include_bytes!("zebra/matvec_a4.out.bin"));
    let mut cx = Ctx::new();
    let (vw, vx, vo) = (cx.buffer_u32(&w), cx.buffer_u32(&x), cx.buffer_u32(&[0; 8]));
    let mut root = Root::default();
    root.set_buffer(0, vw, (w.len() * 4) as u32).unwrap();
    root.set_buffer(1, vx, (x.len() * 4) as u32).unwrap();
    root.set_buffer(2, vo, 24).unwrap();
    root.set_push(0, &[512, 6]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    let got = cx.read(vo, 8);
    assert_close("matvec_a4", &got[..6], &want);
    assert_eq!(&got[6..], &[0, 0], "rows past 6 untouched");
}

#[test]
fn zebra_matvec_affine_matches_the_cpu_reference_for_every_layout() {
    let k = zebra(include_bytes!("zebra/matvec_affine.spv"));
    let x = words(include_bytes!("zebra/matvec_affine.x.in.bin"));
    let cases: [(u32, u32, u32, &[u8], &[u8]); 6] = [
        (4, 64, 1, include_bytes!("zebra/matvec_affine.4_64_1.w.in.bin"), include_bytes!("zebra/matvec_affine.4_64_1.out.bin")),
        (6, 64, 0, include_bytes!("zebra/matvec_affine.6_64_0.w.in.bin"), include_bytes!("zebra/matvec_affine.6_64_0.out.bin")),
        (3, 32, 2, include_bytes!("zebra/matvec_affine.3_32_2.w.in.bin"), include_bytes!("zebra/matvec_affine.3_32_2.out.bin")),
        (8, 128, 1, include_bytes!("zebra/matvec_affine.8_128_1.w.in.bin"), include_bytes!("zebra/matvec_affine.8_128_1.out.bin")),
        (2, 32, 0, include_bytes!("zebra/matvec_affine.2_32_0.w.in.bin"), include_bytes!("zebra/matvec_affine.2_32_0.out.bin")),
        (5, 128, 0, include_bytes!("zebra/matvec_affine.5_128_0.w.in.bin"), include_bytes!("zebra/matvec_affine.5_128_0.out.bin")),
    ];
    for (bits, group, head, w, want) in cases {
        let (w, want) = (words(w), words(want));
        let mut cx = Ctx::new();
        let (vw, vx, vo) = (cx.buffer_u32(&w), cx.buffer_u32(&x), cx.buffer_u32(&[0; 8]));
        let mut root = Root::default();
        root.set_buffer(0, vw, (w.len() * 4) as u32).unwrap();
        root.set_buffer(1, vx, (x.len() * 4) as u32).unwrap();
        root.set_buffer(2, vo, 24).unwrap();
        root.set_push(0, &[512, 6, bits, group, head]).unwrap();
        cx.run(&k, &mut root, [2, 1, 1]);
        let got = cx.read(vo, 8);
        // Rows can sum close to zero (bias times sum x against the weights), so the
        // error is measured against the largest row, not each row.
        let scale = want.iter().fold(0f32, |m, v| m.max(f32::from_bits(*v).abs()));
        for i in 0..6 {
            let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
            assert!((g - w).abs() <= 1e-5 * scale, "matvec_affine {bits}/{group}/{head}[{i}]: {g} vs {w}");
        }
        assert_eq!(&got[6..], &[0, 0], "rows past 6 untouched");
    }
}

#[test]
fn zebra_kv_store_rounds_like_the_cpu() {
    let k = zebra(include_bytes!("zebra/kv_store.spv"));
    let kin = words(include_bytes!("zebra/kv_store.k.in.bin"));
    let vin = words(include_bytes!("zebra/kv_store.v.in.bin"));
    let mut cx = Ctx::new();
    let (vk, vv) = (cx.buffer_u32(&kin), cx.buffer_u32(&vin));
    let (kc, vc) = (cx.buffer_u32(&[0; 256]), cx.buffer_u32(&[0; 256]));
    let mut root = Root::default();
    root.set_buffer(0, vk, 512).unwrap();
    root.set_buffer(1, vv, 512).unwrap();
    root.set_buffer(2, kc, 1024).unwrap();
    root.set_buffer(3, vc, 1024).unwrap();
    root.set_push(0, &[128, 256]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    assert_eq!(cx.read(kc, 256), halves16(include_bytes!("zebra/kv_store.kc.exact.bin")), "keys");
    assert_eq!(cx.read(vc, 256), halves16(include_bytes!("zebra/kv_store.vc.exact.bin")), "values");
}

#[test]
fn zebra_attention_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/attention.spv"));
    let q = words(include_bytes!("zebra/attention.q.in.bin"));
    let kc = halves16(include_bytes!("zebra/attention.kc.in.bin"));
    let vc = halves16(include_bytes!("zebra/attention.vc.in.bin"));
    let want = words(include_bytes!("zebra/attention.out.bin"));
    let mut cx = Ctx::new();
    let (vq, vk, vv) = (cx.buffer_u32(&q), cx.buffer_u32(&kc), cx.buffer_u32(&vc));
    let (vs, vo) = (cx.buffer_u32(&vec![0; 4 * 320]), cx.buffer_u32(&vec![0; 256]));
    let mut root = Root::default();
    root.set_buffer(0, vq, 1024).unwrap();
    root.set_buffer(1, vk, (kc.len() * 4) as u32).unwrap();
    root.set_buffer(2, vv, (vc.len() * 4) as u32).unwrap();
    root.set_buffer(3, vs, 4 * 320 * 4).unwrap();
    root.set_buffer(4, vo, 1024).unwrap();
    // head_dim, group, kv_dim, n, stride, scale, off
    root.set_push(0, &[64, 2, 128, 300, 320, 0.125f32.to_bits(), 64]).unwrap();
    cx.run(&k, &mut root, [4, 1, 1]);
    // exp() is MUFU.EX2: allow 1e-4 relative (the outputs are averages near 1e-3).
    let got = cx.read(vo, 256);
    for i in 0..256 {
        let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1e-3), "attention[{i}]: {g} vs {w}");
    }
}

#[test]
fn zebra_silu_mul_matches_the_cpu_reference() {
    let k = zebra(include_bytes!("zebra/silu_mul.spv"));
    let g = words(include_bytes!("zebra/silu_mul.g.in.bin"));
    let u = words(include_bytes!("zebra/silu_mul.u.in.bin"));
    let mut cx = Ctx::new();
    let (vg, vu) = (cx.buffer_u32(&g), cx.buffer_u32(&u));
    let mut root = Root::default();
    root.set_buffer(0, vg, 4000).unwrap();
    root.set_buffer(1, vu, 4000).unwrap();
    root.set_push(0, &[1000]).unwrap();
    cx.run(&k, &mut root, [4, 1, 1]);
    assert_close("silu_mul", &cx.read(vg, 1000), &words(include_bytes!("zebra/silu_mul.out.bin")));
}

#[test]
fn zebra_add_adds_in_place() {
    let k = zebra(include_bytes!("zebra/add.spv"));
    let y: Vec<u32> = (0..300).map(|i| (i as f32 * 0.5).to_bits()).collect();
    let x: Vec<u32> = (0..300).map(|i| (1.0 - i as f32).to_bits()).collect();
    let mut cx = Ctx::new();
    let (vy, vx) = (cx.buffer_u32(&y), cx.buffer_u32(&x));
    let mut root = Root::default();
    root.set_buffer(0, vy, 1200).unwrap();
    root.set_buffer(1, vx, 1200).unwrap();
    root.set_push(0, &[300]).unwrap();
    cx.run(&k, &mut root, [2, 1, 1]);
    let got = cx.read(vy, 300);
    for i in 0..300 {
        assert_eq!(f32::from_bits(got[i]), i as f32 * 0.5 + (1.0 - i as f32), "y[{i}]");
    }
}

/// Self-tuning on Zebra's Q4_K product: every kernel tried gives the same bits, and the
/// one kept is not slower by the simulator's clock (instructions run).
#[test]
fn tuning_keeps_the_fastest_kernel_that_agrees() {
    let spirv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/matvec_q4k.spv")).unwrap();
    let words = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let (w, x) = (words(include_bytes!("zebra/matvec_q4k.w.in.bin")), words(include_bytes!("zebra/matvec_q4k.x.in.bin")));
    let setup = sex_satin::push::ComputeSetup { local_memory: VA + 0x2f_0000, local_memory_bytes: 0x1_0000, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA + 0x1000, 0x2e_0000, setup).unwrap();
    let before = dev.used();
    let [wb, xb, out] = [w.len(), x.len(), 8].map(|n| dev.create_buffer(n as u64 * 4).unwrap());
    dev.write(&wb, 0, &w).unwrap();
    dev.write(&xb, 0, &x).unwrap();
    let (p, r) = sex_satin::tune::tune(
        &mut dev,
        &spirv,
        &mut |c, dev, p| c.dispatch(dev, p, &[&wb, &xb, &out], &[512, 6], [2, 1, 1]),
        &mut |dev| {
            let mut o = vec![0; 8];
            dev.read(&out, 0, &mut o)?;
            Ok(o)
        },
    )
    .unwrap();
    eprintln!("[satin.tune] {} -> {} instructions run, {:?}, {} tried", r.first.ns, r.kept.ns, r.kept.how, r.trials.len());
    assert!(r.trials.len() >= 6 && r.trials.iter().all(|t| t.same), "{:?}", r.trials);
    assert!(r.kept.ns <= r.first.ns);
    dev.destroy_pipeline(p).unwrap();
    for b in [wb, xb, out] {
        dev.destroy_buffer(b).unwrap();
    }
    assert_eq!(dev.used(), before);
}

/// A pipeline that is improved while it is in use: every frame computes the same bits, no
/// swap makes a frame longer, and after a while nothing is measured any more.
#[test]
fn a_running_program_gets_faster_shaders_between_frames() {
    use sex_satin::live::Live;
    let spirv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/matvec_q4k.spv")).unwrap();
    let words = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let (w, x) = (words(include_bytes!("zebra/matvec_q4k.w.in.bin")), words(include_bytes!("zebra/matvec_q4k.x.in.bin")));
    let setup = push::ComputeSetup { local_memory: VA + 0x2f_0000, local_memory_bytes: 0x1_0000, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA + 0x1000, 0x2e_0000, setup).unwrap();
    let before = dev.used();
    let [wb, xb, out] = [w.len(), x.len(), 8].map(|n| dev.create_buffer(n as u64 * 4).unwrap());
    dev.write(&wb, 0, &w).unwrap();
    dev.write(&xb, 0, &x).unwrap();
    let mut live: Live<sex_satin::device::Pipeline> = {
        // A poor start: no loop unrolled.
        let poor = sex_bobbin::Tuning { unroll: 0, ..Default::default() };
        Live::from(&mut dev, spirv.clone(), sex_bobbin::Options { tuning: Some(poor), ..Default::default() }).unwrap()
    };
    let mut first = None;
    let (mut frames, mut swaps) = (0, 0);
    let mut frame = |dev: &mut sex_satin::device::Device<SimQueue>, live: &mut Live<sex_satin::device::Pipeline>| {
        let mut c = dev.commands();
        dev.write(&out, 0, &[0xdead_beef; 8]).unwrap();
        live.record(dev, &mut c, |c, dev, p| c.dispatch(dev, p, &[&wb, &xb, &out], &[512, 6], [2, 1, 1])).unwrap();
        dev.submit(c).unwrap();
        let mut got = [0u32; 8];
        dev.read(&out, 0, &mut got).unwrap();
        assert_eq!(*first.get_or_insert(got), got, "a frame differs");
        live.after(dev).unwrap()
    };
    while !live.settled() {
        assert!(frames < 2000, "never settles");
        live.step(&mut dev).unwrap();
        if let Some(s) = frame(&mut dev, &mut live) {
            assert!(s.after * 1000 <= s.before * 980, "{s:?}");
            swaps += 1;
        }
        frames += 1;
    }
    eprintln!("[satin.live] settled after {frames} frames, {swaps} swaps, {:?}", live.how());
    assert!(swaps > 0);

    // Shaders that do not compile change nothing; new ones start the search again, and a
    // build of the old ones that comes late is not used.
    let how = live.how();
    assert!(live.replace(&mut dev, vec![1, 2, 3]).is_err());
    assert!(live.settled() && live.how() == how);
    live.replace(&mut dev, spirv.clone()).unwrap();
    let late = live.wants().unwrap();
    live.replace(&mut dev, spirv).unwrap();
    live.offer(&mut dev, late.build::<sex_satin::device::Pipeline>()).unwrap();
    assert!(live.wants().is_some(), "a late build is on trial");
    frame(&mut dev, &mut live);
    live.destroy(&mut dev).unwrap();
    for b in [wb, xb, out] {
        dev.destroy_buffer(b).unwrap();
    }
    assert_eq!(dev.used(), before);
}

/// Every ray query instruction, against a walk through the whole scene.
#[test]
fn ray_queries_find_what_the_cpu_finds() {
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    for on_cores in [false, true] {
        let wrong = sex_satin::rays_check::run(&mut dev, on_cores).unwrap();
        println!("cores {on_cores}: {wrong:?}");
        assert_eq!((wrong.rays, wrong.leaks), (0, 0), "cores {on_cores}: {wrong:?}");
        assert!(wrong.close < 100, "{wrong:?}");
    }
}

/// Memory the CPU cannot reach: any word goes there and back, and textures, scenes
/// and code live there.
#[test]
fn the_gpus_own_memory_holds_all_but_what_the_cpu_changes() {
    /// The simulator's queue, but for a CPU that sees only the lower 3 MiB.
    struct Far(SimQueue);
    impl sex_satin::device::Queue for Far {
        fn write(&mut self, va: u64, words: &[u32]) {
            assert!(va + 4 * words.len() as u64 <= VA + (3 << 20), "the CPU wrote to {va:#x}");
            self.0.write(va, words)
        }
        fn read(&mut self, va: u64, out: &mut [u32]) {
            assert!(va + 4 * out.len() as u64 <= VA + (3 << 20), "the CPU read {va:#x}");
            self.0.read(va, out)
        }
        fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
            self.0.execute(va, words)
        }
    }
    let setup = push::ComputeSetup { local_memory: VA + (3 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(Far(SimQueue(Gpu::new())), VA, 3 << 20, setup).unwrap();
    dev.add_local(VA + (4 << 20), 4 << 20).unwrap();
    let used = dev.used();
    let b = dev.create_local_buffer(400).unwrap();
    assert!(b.va >= VA + (4 << 20));
    dev.write(&b, 0, &[7; 100]).unwrap();
    dev.write(&b, 3, &[1, 2, 3, 4, 5, 6]).unwrap();
    let mut back = [0; 9];
    dev.read(&b, 2, &mut back).unwrap();
    assert_eq!(back, [7, 1, 2, 3, 4, 5, 6, 7, 7]);
    dev.destroy_buffer(b).unwrap();
    assert_eq!(dev.used(), used);
    // What does not fit goes where it went before.
    let most = dev.create_local_buffer(3 << 20).unwrap();
    let more = dev.create_local_buffer(2 << 20).unwrap();
    assert!(more.va < VA + (3 << 20));
    dev.destroy_buffer(most).unwrap();
    dev.destroy_buffer(more).unwrap();
    for on_cores in [false, true] {
        let wrong = sex_satin::rays_check::run(&mut dev, on_cores).unwrap();
        assert_eq!((wrong.rays, wrong.leaks), (0, 0), "{:?}", wrong.first);
    }
    assert_eq!(sex_satin::image_check::run(&mut dev), Ok(0));
    let wrong = sex_satin::texture_check::run(&mut dev).unwrap();
    assert!(wrong.none() && wrong.rounded == 0, "{wrong:?}");
    assert!(sex_satin::texture_check::run_atomics(&mut dev).unwrap().none());
    let wrong = sex_satin::draw_check::run(&mut dev).unwrap();
    assert_eq!(wrong, Default::default());
}

/// Everything the drawing check does, into compressed pages. The rasterizer checks that the
/// GPU is told which targets those are.
#[test]
fn draws_into_compressed_pages() {
    let setup = push::ComputeSetup { local_memory: VA + (3 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut gpu = Gpu::new();
    gpu.targets = (VA + (5 << 20), 3 << 20);
    let mut dev = sex_satin::device::Device::new(SimQueue(gpu), VA, 3 << 20, setup).unwrap();
    assert!(dev.add_targets(VA + (5 << 20), 3 << 20).is_err());
    dev.add_local(VA + (4 << 20), 1 << 20).unwrap();
    dev.add_targets(VA + (5 << 20), 3 << 20).unwrap();
    assert_eq!(sex_satin::draw_check::run(&mut dev).unwrap(), Default::default());
    let used = dev.used();
    let plain = sex_satin::place_check::model(&mut dev, 32, 8, &mut |_| false).unwrap();
    assert!(plain.iter().any(|&w| w != 0));
    assert_eq!(dev.used(), used, "targets are given back");
}

/// What `place_check` times gives the same picture wherever the texture and the model lie.
#[test]
fn textures_and_models_are_the_same_in_either_memory() {
    let setup = push::ComputeSetup { local_memory: VA + (3 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let [host, own] = [false, true].map(|own| {
        let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 3 << 20, setup).unwrap();
        if own {
            dev.add_local(VA + (4 << 20), 4 << 20).unwrap();
        }
        let used = dev.used();
        let sums = (sex_satin::place_check::textures(&mut dev, 32, &mut |_| false).unwrap(), sex_satin::place_check::model(&mut dev, 32, 8, &mut |_| false).unwrap());
        // The first image brings the header and sampler pools.
        assert!(dev.used() - used <= 1 << 20);
        sums
    });
    assert_eq!(host, own);
    assert!([&host.0, &host.1].iter().all(|w| w.iter().any(|&w| w != 0)));
}

/// The rays that time the GPU hit the same things in software and on the cores.
#[test]
fn timed_rays_agree() {
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    for kind in 0..4 {
        let [soft, cores] = [false, true].map(|on| sex_satin::rays_check::speed(&mut dev, 16, kind, on, &mut |_| false).unwrap().iter().sum::<u32>());
        assert_eq!(soft == 0, kind == 0, "kind {kind}: {soft}");
        assert!(soft.abs_diff(cores) <= 2, "kind {kind}: {soft} and {cores}");
    }
}

/// The ray traced picture: a floor, balls, sky, and shadows on the floor.
#[test]
fn rays_draw_a_picture() {
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    let size = std::env::var("RAY_PICTURE_SIZE").map_or(48, |s| s.parse().unwrap());
    let p = sex_satin::rays_check::picture(&mut dev, size, 4, false, &mut |_| false).unwrap();
    let cores = sex_satin::rays_check::picture(&mut dev, size, 4, true, &mut |_| false).unwrap();
    // Rounding may send a ray past the other side of an edge.
    let other = p.pixels.iter().zip(&cores.pixels).filter(|(a, b)| a.to_le_bytes().iter().zip(b.to_le_bytes()).any(|(a, b)| a.abs_diff(b) > 8)).count();
    assert!(other * 100 <= p.pixels.len(), "{other} pixels differ");
    if let Ok(path) = std::env::var("RAY_PICTURE") {
        let rgb: Vec<u8> = p.pixels.iter().flat_map(|w| w.to_le_bytes()[..3].to_vec()).collect();
        std::fs::write(path, [format!("P6 {size} {size} 255\n").as_bytes(), &rgb].concat()).unwrap();
    }
    let at = |x: u32, y: u32| p.pixels[(y * size / 48 * size + x * size / 48) as usize].to_le_bytes();
    // Sky is blue; the floor in front is grey, no channel far from the others.
    let (sky, floor) = (at(24, 1), at(24, 46));
    assert!(sky[2] > sky[0] + 20, "{sky:?}");
    assert!(floor[0].abs_diff(floor[2]) < 40 && floor[0] > 60, "{floor:?}");
    let colors: std::collections::BTreeSet<u32> = p.pixels.iter().map(|w| w >> 4 & 0x0f_0f0f).collect();
    assert!(colors.len() > 100, "{}", colors.len());
}

/// Drawing shaders send the same rays as a compute shader, in software and on the cores.
#[test]
fn drawing_shaders_send_rays() {
    use sex_satin::rays_check::{drawn, picture, unlike, By};
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    for on_cores in [false, true] {
        let want = picture(&mut dev, 32, 2, on_cores, &mut |_| false).unwrap().pixels;
        for by in [By::Pixels { across: 1 }, By::Pixels { across: 13 }, By::Vertices] {
            let got = drawn(&mut dev, 32, 2, by, on_cores, &mut |_| false).unwrap();
            // The target rounds a color its own way.
            assert_eq!(unlike(&want, &got, 1), 0, "{by:?} cores {on_cores}");
        }
    }
}

/// The simulator's ray tracing cores and the software walk agree on every scene.
#[test]
fn the_ray_cores_find_what_the_walk_finds() {
    let setup = push::ComputeSetup { local_memory: VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = sex_satin::device::Device::new(SimQueue(Gpu::new()), VA, 6 << 20, setup).unwrap();
    let mut said = String::new();
    let wrong = sex_satin::cores_check::run(&mut dev, &mut |s| said += &format!("{s}\n")).unwrap();
    println!("{said}");
    assert_eq!(wrong, 0);
}
