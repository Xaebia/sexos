// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Simulated NVIDIA Ampere GA104 GPU engine (`no_std` + `alloc`), shared by
//! `v3_adapter::SimV3Backend` and host tests.
//!
//! Decodes Satin's real push buffers (`AMPERE_COMPUTE_B` 0xC7C0 and
//! `AMPERE_DMA_COPY_B` 0xC7B5), QMD v03_00 launch descriptors, and Bobbin's
//! sm_86 machine code across dynamically bound VRAM and host-pinned VA regions.

use alloc::vec;
use alloc::vec::Vec;
use core::slice;

use crate::push;
use crate::qmd::{self, Qmd};

#[derive(Clone, Copy, Debug)]
struct VaRegion {
    va: u64,
    size: u64,
    ptr: *mut u8,
}

pub struct SimGpu {
    regions: Vec<VaRegion>,
    // Inline-to-memory state (0xC7C0)
    line_len: u32,
    dst: u64,
    inline_at: u64,
    inline_left: u32,
    // Compute semaphore state (0xC7C0)
    sem: [u32; 3],
    // Copy engine state (0xC7B5)
    ce_sem: [u32; 3],
    ce_src: u64,
    ce_dst: u64,
    ce_bytes: u32,
    pub launches: u32,
    pub copies: u32,
    pub instrs: u64,
    pub clock_ns: u64,
}

unsafe impl Send for SimGpu {}

impl SimGpu {
    pub fn new() -> Self {
        Self {
            regions: Vec::new(),
            line_len: 0,
            dst: 0,
            inline_at: 0,
            inline_left: 0,
            sem: [0; 3],
            ce_sem: [0; 3],
            ce_src: 0,
            ce_dst: 0,
            ce_bytes: 0,
            launches: 0,
            copies: 0,
            instrs: 0,
            clock_ns: 1_000_000,
        }
    }

    pub fn bind_region(&mut self, va: u64, size: u64, ptr: *mut u8) {
        self.unbind_region(va, size);
        self.regions.push(VaRegion { va, size, ptr });
    }

    pub fn unbind_region(&mut self, va: u64, size: u64) {
        let end = va.saturating_add(size);
        self.regions.retain(|r| {
            let r_end = r.va.saturating_add(r.size);
            r_end <= va || r.va >= end
        });
    }

    fn resolve(&self, va: u64, len: usize) -> *mut u8 {
        let len64 = len as u64;
        for r in &self.regions {
            if va >= r.va && va.checked_add(len64).is_some_and(|e| e <= r.va + r.size) {
                return unsafe { r.ptr.add((va - r.va) as usize) };
            }
        }
        panic!("SimGpu VA fault at {va:#x} (len {len})");
    }

    pub fn r32(&self, va: u64) -> u32 {
        let p = self.resolve(va, 4);
        let bytes = unsafe { slice::from_raw_parts(p, 4) };
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    pub fn w32(&mut self, va: u64, v: u32) {
        let p = self.resolve(va, 4);
        let bytes = unsafe { slice::from_raw_parts_mut(p, 4) };
        bytes.copy_from_slice(&v.to_le_bytes());
    }

    pub fn read_slice(&self, va: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        let p = self.resolve(va, dst.len());
        let src = unsafe { slice::from_raw_parts(p, dst.len()) };
        dst.copy_from_slice(src);
    }

    pub fn write_slice(&mut self, va: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let p = self.resolve(va, src.len());
        let dst = unsafe { slice::from_raw_parts_mut(p, src.len()) };
        dst.copy_from_slice(src);
    }

    /// Execute a push-buffer segment as NVIDIA host + compute + copy engines do.
    pub fn run_push(&mut self, words: &[u32]) {
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let sec = h >> 29;
            let count = (h >> 16) & 0x1fff;
            let subc = (h >> 13) & 0x7;
            let mut method = (h & 0xfff) << 2;
            i += 1;
            if sec == 4 {
                self.method(subc, method, count);
                continue;
            }
            for n in 0..count as usize {
                let v = words[i + n];
                self.method(subc, method, v);
                match sec {
                    1 => method += 4,
                    5 if n == 0 => method += 4,
                    _ => {}
                }
            }
            i += count as usize;
        }
    }

    fn method(&mut self, subc: u32, m: u32, v: u32) {
        if subc == push::SUBC_COPY {
            self.copy_method(m, v);
            return;
        }
        use push::method::*;
        match m {
            LINE_LENGTH_IN => self.line_len = v,
            LINE_COUNT => assert_eq!(v, 1),
            OFFSET_OUT_UPPER => self.dst = ((v as u64) << 32) | (self.dst & 0xffff_ffff),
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
            SET_REPORT_SEMAPHORE_A => self.sem[0] = v,
            SET_REPORT_SEMAPHORE_B => self.sem[1] = v,
            SET_REPORT_SEMAPHORE_C => self.sem[2] = v,
            SET_REPORT_SEMAPHORE_D => {
                assert_eq!(v & 3, 0, "release");
                let a = ((self.sem[0] as u64) << 32) | (self.sem[1] as u64);
                let p = self.sem[2];
                self.w32(a, p);
                self.clock_ns += 50;
            }
            _ => {}
        }
    }

    fn copy_method(&mut self, m: u32, v: u32) {
        match m {
            0x0240 => self.ce_sem[0] = v,
            0x0244 => self.ce_sem[1] = v,
            0x0248 => self.ce_sem[2] = v,
            0x0400 => self.ce_src = ((v as u64) << 32) | (self.ce_src & 0xffff_ffff),
            0x0404 => self.ce_src = (self.ce_src & !0xffff_ffff) | (v as u64),
            0x0408 => self.ce_dst = ((v as u64) << 32) | (self.ce_dst & 0xffff_ffff),
            0x040c => self.ce_dst = (self.ce_dst & !0xffff_ffff) | (v as u64),
            0x0418 => self.ce_bytes = v,
            0x0300 => {
                // LAUNCH_DMA on AMPERE_DMA_COPY_B
                let transfer_type = v & 0x3;
                if transfer_type != 0 && self.ce_bytes > 0 {
                    let src = self.resolve(self.ce_src, self.ce_bytes as usize);
                    let dst = self.resolve(self.ce_dst, self.ce_bytes as usize);
                    unsafe {
                        core::ptr::copy(src, dst, self.ce_bytes as usize);
                    }
                    self.copies += 1;
                    self.clock_ns += 200 + u64::from(self.ce_bytes) / 16;
                }
                if (v & (1 << 3)) != 0 {
                    let a = ((self.ce_sem[0] as u64) << 32) | (self.ce_sem[1] as u64);
                    let p = self.ce_sem[2];
                    self.w32(a, p);
                }
            }
            _ => {}
        }
    }

    fn launch(&mut self, qmd_va: u64) {
        self.launches += 1;
        let mut q = Qmd::default();
        for w in 0..qmd::QMD_WORDS {
            q.0[w] = self.r32(qmd_va + 4 * w as u64);
        }
        assert_eq!(q.get(qmd::QMD_MAJOR_VERSION), 3);
        assert_eq!(q.get(qmd::cb_valid(0)), 1);
        let prog = q.get(qmd::PROGRAM_ADDRESS_LOWER) | (q.get(qmd::PROGRAM_ADDRESS_UPPER) << 32);
        let cb0 = q.get(qmd::cb_addr_lower(0)) | (q.get(qmd::cb_addr_upper(0)) << 32);
        let cb0_size = (q.get(qmd::cb_size_shifted4(0)) << 4) as u32;
        let local = [
            q.get(qmd::CTA_THREAD_DIMENSION0) as u32,
            q.get(qmd::CTA_THREAD_DIMENSION1) as u32,
            q.get(qmd::CTA_THREAD_DIMENSION2) as u32,
        ];
        let groups = [
            q.get(qmd::CTA_RASTER_WIDTH) as u32,
            q.get(qmd::CTA_RASTER_HEIGHT) as u32,
            q.get(qmd::CTA_RASTER_DEPTH) as u32,
        ];
        let regs = q.get(qmd::REGISTER_COUNT_V) as u32;
        let shared_bytes = q.get(qmd::SHARED_MEMORY_SIZE) as usize;
        let uses_bar = q.get(qmd::BARRIER_COUNT) > 0;
        let instr_before = self.instrs;
        for gz in 0..groups[2] {
            for gy in 0..groups[1] {
                for gx in 0..groups[0] {
                    let env = Env {
                        prog,
                        cb0,
                        cb0_size,
                        regs,
                        ctaid: [gx, gy, gz],
                        uses_bar,
                    };
                    self.workgroup(&env, local, shared_bytes);
                }
            }
        }
        let delta = self.instrs - instr_before;
        self.clock_ns += 500 + delta.max(1) * 2;
        if q.get(qmd::RELEASE0_ENABLE) == 1 {
            let a = q.get(qmd::RELEASE0_ADDRESS_LOWER) | (q.get(qmd::RELEASE0_ADDRESS_UPPER) << 32);
            let p = q.get(qmd::RELEASE0_PAYLOAD_LOWER) as u32;
            self.w32(a, p);
        }
    }

    fn workgroup(&mut self, env: &Env, local: [u32; 3], shared_bytes: usize) {
        let mut shared = vec![0u8; shared_bytes];
        let mut ths: Vec<Th> = Vec::new();
        for tz in 0..local[2] {
            for ty in 0..local[1] {
                for tx in 0..local[0] {
                    let n = ths.len() as u32;
                    let mut p = [false; 8];
                    p[7] = true;
                    ths.push(Th {
                        r: [0; 256],
                        p,
                        pc: env.prog,
                        tid: [tx, ty, tz],
                        lane: n % 32,
                        at: None,
                        done: false,
                    });
                }
            }
        }
        loop {
            for t in ths.iter_mut().filter(|t| !t.done && t.at.is_none()) {
                match self.step(t, env, &mut shared) {
                    Ev::Exit => t.done = true,
                    ev => t.at = Some(ev),
                }
            }
            if ths.iter().all(|t| t.done) {
                return;
            }
            let mut moved = false;
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let live: Vec<usize> = (0..warp.len()).filter(|&i| !warp[i].done).collect();
                let Some(&first) = live.first() else { continue };
                let Some(Ev::Shfl { pc, .. }) = warp[first].at else { continue };
                if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Shfl { pc: q, .. }) if q == pc)) {
                    continue;
                }
                let vals: Vec<Option<u32>> = warp
                    .iter()
                    .map(|t| match t.at {
                        Some(Ev::Shfl { val, .. }) if !t.done => Some(val),
                        _ => None,
                    })
                    .collect();
                for &i in &live {
                    let Some(Ev::Shfl { d, lane, .. }) = warp[i].at else { unreachable!() };
                    let src = (i as u32 ^ lane) as usize;
                    let v = vals
                        .get(src)
                        .copied()
                        .flatten()
                        .unwrap_or_else(|| panic!("SHFL from inactive lane {src}"));
                    if d != 255 {
                        warp[i].r[d as usize] = v;
                    }
                    warp[i].at = None;
                }
                moved = true;
            }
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
        let (cb0, cb0_size, regs, ctaid, tid) = (env.cb0, env.cb0_size, env.regs, env.ctaid, th.tid);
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
            let lo = self.r32(pc) as u64 | ((self.r32(pc + 4) as u64) << 32);
            let hi = self.r32(pc + 8) as u64 | ((self.r32(pc + 12) as u64) << 32);
            let w = ((hi as u128) << 64) | (lo as u128);
            let f = |lo: u32, n: u32| ((w >> lo) & ((1u128 << n) - 1)) as u64;
            let bit = |b: u32| f(b, 1) == 1;
            pc += 16;
            self.instrs += 1;
            let guard = p[f(12, 3) as usize] != bit(15);
            let opc = f(0, 12) as u32;
            let base = opc & 0x1ff;
            let form = opc >> 9;
            let reg = |r: &[u32; 256], n: u64| if n == 255 { 0 } else { r[n as usize] };
            let cbuf = |gpu: &SimGpu| -> u32 {
                let off = f(38, 16) as u32;
                assert_eq!(f(54, 5), 0, "only c[0x0]");
                assert!(off + 4 <= cb0_size, "cbuf read past the root table");
                gpu.r32(cb0 + off as u64)
            };
            let src_b = |r: &[u32; 256], gpu: &SimGpu| -> u32 {
                match (form, base == 0x021) {
                    (1, _) => reg(r, f(32, 8)),
                    (4, false) => f(32, 32) as u32,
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
                (_, 0x918) => {}
                (_, 0x947) => {
                    let rel = ((f(34, 48) as i64) << 16 >> 16) * 4;
                    assert!(rel != -16, "ran into the trailing self-branch");
                    pc = (pc as i64 + rel) as u64;
                }
                (_, 0x945) => {
                    let rel = ((f(34, 30) as i64) << 34 >> 34) * 4;
                    let t = (pc as i64 + rel) as u64;
                    let tw = self.r32(t) & 0xfff;
                    assert_eq!(tw, 0x941, "BSSY target is not a BSYNC");
                    assert_eq!((self.r32(t) >> 16) & 0xf, f(16, 4) as u32, "BSSY/BSYNC barrier");
                }
                (_, 0x941) => {}
                (_, 0xb1d) => out!(Ev::Bar),
                (_, 0xf89) => {
                    assert_eq!(f(58, 2), 3, "BFLY only");
                    assert_eq!(f(40, 13), 0x1f, "whole-warp clamp");
                    let val = reg(&r, f(24, 8));
                    out!(Ev::Shfl {
                        pc,
                        d,
                        val,
                        lane: f(53, 5) as u32
                    })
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
                    let v = a.wrapping_mul(src_b(&r, self)).wrapping_add(c);
                    set(&mut r, d, v);
                }
                (_, 0x625) => {
                    let b = reg(&r, f(64, 8));
                    let off = f(38, 16) as u32;
                    assert_eq!(f(54, 5), 0, "only c[0x0]");
                    assert!(off + 8 <= cb0_size, "cbuf read past the root table");
                    let cc = self.r32(cb0 + off as u64) as u64 | ((self.r32(cb0 + off as u64 + 4) as u64) << 32);
                    let prod = if bit(73) {
                        (a as i32 as i64 * b as i32 as i64) as u64
                    } else {
                        a as u64 * b as u64
                    };
                    let v = prod.wrapping_add(cc);
                    set(&mut r, d, v as u32);
                    set(&mut r, d + 1, (v >> 32) as u32);
                }
                (0x025, _) => {
                    let b = src_b(&r, self);
                    let signed = bit(73);
                    let prod = if signed {
                        (a as i32 as i64 * b as i32 as i64) as u64
                    } else {
                        a as u64 * b as u64
                    };
                    let cc = reg(&r, f(64, 8)) as u64 | ((reg(&r, f(64, 8) + 1) as u64) << 32);
                    let v = prod.wrapping_add(cc);
                    set(&mut r, d, v as u32);
                    set(&mut r, d + 1, (v >> 32) as u32);
                }
                (0x010, _) => {
                    let mut b = src_b(&r, self);
                    if form != 4 && bit(63) {
                        b = b.wrapping_neg();
                    }
                    set(&mut r, d, a.wrapping_add(b).wrapping_add(c));
                }
                (0x012, _) => {
                    let b = src_b(&r, self);
                    let lut = f(72, 8) as u32;
                    let mut v = 0u32;
                    for i in 0..32 {
                        let idx = (((a >> i) & 1) << 2) | (((b >> i) & 1) << 1) | ((c >> i) & 1);
                        v |= ((lut >> idx) & 1) << i;
                    }
                    set(&mut r, d, v);
                }
                (0x019, _) => {
                    let s = src_b(&r, self) & 31;
                    let ty = f(73, 3);
                    let v = if bit(76) {
                        assert!(bit(80), ".HI");
                        if ty == 2 { ((c as i32) >> s) as u32 } else { c >> s }
                    } else {
                        a << s
                    };
                    set(&mut r, d, v);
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
                    let v = f32_fma(fl(a), fl(src_b(&r, self)), fl(c));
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
                    let v = match (cmp, ord) {
                        (_, None) => false,
                        (1, Some(o)) => o == Less,
                        (2, Some(o)) => o == Equal,
                        (3, Some(o)) => o != Greater,
                        (4, Some(o)) => o == Greater,
                        (5, Some(o)) => o != Equal,
                        (6, Some(o)) => o != Less,
                        _ => panic!("cmp {cmp}"),
                    };
                    let v = v && (p[f(87, 3) as usize] != bit(90));
                    let pd = f(81, 3) as usize;
                    if pd != 7 {
                        p[pd] = v;
                    }
                }
                (0x027, _) => {
                    assert!(!bit(73), "signed IMAD.HI");
                    let b = src_b(&r, self) as u64;
                    let cn = f(64, 8);
                    let cc = reg(&r, cn) as u64 | if cn == 255 { 0 } else { (reg(&r, cn + 1) as u64) << 32 };
                    let v = (a as u64 * b).wrapping_add(cc);
                    set(&mut r, d, (v >> 32) as u32);
                }
                (_, 0x230) => {
                    assert_eq!(f(24, 8), 255, "HADD2.F32 a is -RZ");
                    let sw = f(60, 2);
                    assert!(sw == 2 || sw == 3, "HADD2.F32 swizzle");
                    assert!(bit(72) && bit(78), "HADD2.F32 fields");
                    let x = reg(&r, f(32, 8));
                    let h = if sw == 3 { x >> 16 } else { x & 0xffff };
                    set(&mut r, d, half_bits_to_f32(h as u16).to_bits());
                }
                (_, 0x245) => {
                    assert_eq!((f(75, 2), f(84, 2)), (2, 2), "I2FP sizes");
                    let x = reg(&r, f(32, 8));
                    let v = if bit(74) { x as i32 as f32 } else { x as f32 };
                    set(&mut r, d, v.to_bits());
                }
                (_, 0x306) => {
                    assert_eq!((f(74, 1), f(75, 2), f(78, 2), f(84, 2)), (0, 2, 2, 2), "I2F.U32.RP fields");
                    let x = reg(&r, f(32, 8));
                    let mut v = x as f32;
                    if (v as f64) < x as f64 {
                        v = f32::from_bits(v.to_bits() + 1);
                    }
                    set(&mut r, d, v.to_bits());
                }
                (_, 0x305) => {
                    assert_eq!((f(76, 2), f(78, 2), f(80, 1), f(84, 2)), (3, 3, 1, 2), "F2I.U32.TRUNC fields");
                    let x = fl(reg(&r, f(32, 8)));
                    let v = if x.is_nan() || x <= 0.0 {
                        0
                    } else if x >= 4294967296.0 {
                        u32::MAX
                    } else {
                        x as u32
                    };
                    set(&mut r, d, v);
                }
                (_, 0x308) => {
                    let x = fl(reg(&r, f(32, 8))) as f64;
                    let v = match f(74, 4) {
                        0 => cos_turns(x),
                        1 => sin_turns(x),
                        2 => exp2_f64(x),
                        3 => log2_f64(x),
                        4 => 1.0 / x,
                        5 => 1.0 / sqrt_f64(x),
                        m => panic!("MUFU {m}"),
                    };
                    set(&mut r, d, (v as f32).to_bits());
                }
                (_, 0x381) | (_, 0x386) => {
                    assert!(bit(72), "64-bit address");
                    let words = match f(73, 3) {
                        4 => 1,
                        6 if opc == 0x381 => 4,
                        m => panic!("memory size {m}"),
                    };
                    let an = f(24, 8);
                    let addr = reg(&r, an) as u64 | ((reg(&r, an + 1) as u64) << 32);
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let va = (addr as i64 + off) as u64;
                    if opc == 0x381 {
                        assert!(va % (4 * words) == 0, "LDG at {va:#x} not aligned to its size");
                        for k in 0..words {
                            let v = self.r32(va + 4 * k);
                            set(&mut r, d + k, v);
                        }
                    } else {
                        let v = reg(&r, f(32, 8));
                        self.w32(va, v);
                    }
                }
                _ => panic!("unknown instruction {opc:#x} at {:#x}", pc - 16),
            }
        }
        panic!("thread ran 2,000,000 instructions without an event");
    }
}

impl Default for SimGpu {
    fn default() -> Self {
        Self::new()
    }
}

struct Env {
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
    Shfl { pc: u64, d: u64, val: u32, lane: u32 },
}

struct Th {
    r: [u32; 256],
    p: [bool; 8],
    pc: u64,
    tid: [u32; 3],
    lane: u32,
    at: Option<Ev>,
    done: bool,
}

/// `no_std` IEEE half-precision float to `f32`.
pub fn half_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            let v = (m as f32) * f32::from_bits(0x3380_0000);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[inline]
fn f32_fma(a: f32, b: f32, c: f32) -> f32 {
    ((a as f64) * (b as f64) + (c as f64)) as f32
}

fn floor_f64(x: f64) -> f64 {
    let t = x as i64 as f64;
    if t > x { t - 1.0 } else { t }
}

fn sqrt_f64(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let guess = f64::from_bits((bits >> 1) + 0x1ff8_0000_0000_0000);
    let mut y = guess;
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

fn sin_cos_rad(mut x: f64) -> (f64, f64) {
    let tau = core::f64::consts::TAU;
    let pi = core::f64::consts::PI;
    let frac = x / tau;
    x -= floor_f64(frac + 0.5) * tau;
    // Quadrant reduction to [-pi/4, pi/4].
    let half_pi = core::f64::consts::FRAC_PI_2;
    let q = floor_f64(x / half_pi + 0.5) as i32;
    let r = x - (q as f64) * half_pi;
    let r2 = r * r;
    let s = r * (1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 * (1.0 / 5040.0 - r2 * (1.0 / 362880.0)))));
    let c = 1.0 - r2 * (0.5 - r2 * (1.0 / 24.0 - r2 * (1.0 / 720.0 - r2 * (1.0 / 40320.0 - r2 * (1.0 / 3628800.0)))));
    let _ = pi;
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

fn sin_turns(turns: f64) -> f64 {
    let frac = turns - floor_f64(turns);
    sin_cos_rad(frac * core::f64::consts::TAU).0
}

fn cos_turns(turns: f64) -> f64 {
    let frac = turns - floor_f64(turns);
    sin_cos_rad(frac * core::f64::consts::TAU).1
}

fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 1024.0 {
        return f64::INFINITY;
    }
    if x <= -1075.0 {
        return 0.0;
    }
    let k = floor_f64(x);
    let f = x - k;
    let u = f * core::f64::consts::LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=12 {
        term *= u / (n as f64);
        sum += term;
    }
    let ki = k as i64;
    if ki >= -1022 && ki <= 1023 {
        let scale = f64::from_bits(((ki + 1023) as u64) << 52);
        sum * scale
    } else {
        // Subnormal edge
        let half_k = ki / 2;
        let s1 = f64::from_bits(((half_k + 1023) as u64) << 52);
        let s2 = f64::from_bits((((ki - half_k) + 1023) as u64) << 52);
        sum * s1 * s2
    }
}

fn log2_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut pow = y;
    let mut ln_m = 0.0;
    for n in 0..8 {
        ln_m += pow / ((2 * n + 1) as f64);
        pow *= y2;
    }
    ln_m *= 2.0;
    (exp as f64) + ln_m * core::f64::consts::LOG2_E
}
