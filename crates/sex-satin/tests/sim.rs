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
mod differential;

const VA: u64 = 0x1_0000_0000;
const SIZE: usize = 8 << 20;

struct Gpu {
    mem: Vec<u8>,
    // inline-to-memory state
    line_len: u32,
    dst: u64,
    inline_at: u64,
    inline_left: u32,
    sem: [u32; 3],
    pub launches: u32,
    pub instrs: u64,
}

impl Gpu {
    fn new() -> Gpu {
        Gpu { mem: vec![0; SIZE], line_len: 0, dst: 0, inline_at: 0, inline_left: 0, sem: [0; 3], launches: 0, instrs: 0 }
    }
    fn at(&self, va: u64) -> usize {
        assert!(va >= VA && va < VA + SIZE as u64, "GPU fault at {va:#x}");
        (va - VA) as usize
    }
    fn r32(&self, va: u64) -> u32 {
        let i = self.at(va);
        u32::from_le_bytes(self.mem[i..i + 4].try_into().unwrap())
    }
    fn w32(&mut self, va: u64, v: u32) {
        let i = self.at(va);
        self.mem[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn r8(&self, va: u64) -> u8 {
        self.mem[self.at(va)]
    }
    fn w8(&mut self, va: u64, v: u8) {
        let i = self.at(va);
        self.mem[i] = v;
    }
    fn r16(&self, va: u64) -> u16 {
        let i = self.at(va);
        u16::from_le_bytes(self.mem[i..i + 2].try_into().unwrap())
    }
    fn w16(&mut self, va: u64, v: u16) {
        let i = self.at(va);
        self.mem[i..i + 2].copy_from_slice(&v.to_le_bytes());
    }

    /// Runs a push-buffer segment as the host and compute front end would.
    fn run_push(&mut self, words: &[u32]) {
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let sec = h >> 29;
            let count = (h >> 16) & 0x1fff;
            let mut method = (h & 0xfff) << 2;
            i += 1;
            if sec == 4 {
                self.method(method, count);
                continue;
            }
            for n in 0..count as usize {
                let v = words[i + n];
                self.method(method, v);
                match sec {
                    1 => method += 4,
                    5 if n == 0 => method += 4,
                    _ => {}
                }
            }
            i += count as usize;
        }
    }

    fn method(&mut self, m: u32, v: u32) {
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
            SET_REPORT_SEMAPHORE_A => self.sem[0] = v,
            SET_REPORT_SEMAPHORE_B => self.sem[1] = v,
            SET_REPORT_SEMAPHORE_C => self.sem[2] = v,
            SET_REPORT_SEMAPHORE_D => {
                assert_eq!(v & 3, 0, "release");
                let a = (self.sem[0] as u64) << 32 | self.sem[1] as u64;
                let p = self.sem[2];
                self.w32(a, p);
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
        let prog = q.get(qmd::PROGRAM_ADDRESS_LOWER) | q.get(qmd::PROGRAM_ADDRESS_UPPER) << 32;
        let cb0 = q.get(qmd::cb_addr_lower(0)) | q.get(qmd::cb_addr_upper(0)) << 32;
        let cb0_size = (q.get(qmd::cb_size_shifted4(0)) << 4) as u32;
        let local = [q.get(qmd::CTA_THREAD_DIMENSION0) as u32, q.get(qmd::CTA_THREAD_DIMENSION1) as u32, q.get(qmd::CTA_THREAD_DIMENSION2) as u32];
        let groups = [q.get(qmd::CTA_RASTER_WIDTH) as u32, q.get(qmd::CTA_RASTER_HEIGHT) as u32, q.get(qmd::CTA_RASTER_DEPTH) as u32];
        let regs = q.get(qmd::REGISTER_COUNT_V) as u32;
        let shared_bytes = q.get(qmd::SHARED_MEMORY_SIZE) as usize;
        let local_bytes = q.get(qmd::SHADER_LOCAL_MEMORY_LOW_SIZE) as usize;
        let uses_bar = q.get(qmd::BARRIER_COUNT) > 0;
        for gz in 0..groups[2] {
            for gy in 0..groups[1] {
                for gx in 0..groups[0] {
                    let env = Env { prog, cb0, cb0_size, regs, ctaid: [gx, gy, gz], uses_bar };
                    self.workgroup(&env, local, shared_bytes, local_bytes);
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
    fn workgroup(&mut self, env: &Env, local: [u32; 3], shared_bytes: usize, local_bytes: usize) {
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
                        local_mem: vec![0u8; local_bytes.max(64)],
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
            // Warp-synchronous operations (SHFL / VOTE / REDUX / MATCH), warp by warp.
            for w in 0..ths.len().div_ceil(32) {
                let n = ths.len();
                let warp = &mut ths[w * 32..((w + 1) * 32).min(n)];
                let live: Vec<usize> = (0..warp.len()).filter(|&i| !warp[i].done).collect();
                let Some(&first) = live.first() else { continue };
                match warp[first].at {
                    Some(Ev::Shfl { pc, .. }) => {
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
                            let Some(Ev::Shfl { d, lane, clamp, mode, .. }) = warp[i].at else { unreachable!() };
                            let src = match mode {
                                0 => (lane & 0x1f).min(clamp & 0x1f) as usize,
                                1 => (i as u32).saturating_sub(lane).max((clamp >> 8) & 0x1f) as usize,
                                2 => ((i as u32) + lane).min(clamp & 0x1f) as usize,
                                _ => (i as u32 ^ lane) as usize,
                            };
                            let v = vals.get(src).copied().flatten().unwrap_or_else(|| panic!("SHFL from inactive lane {src}"));
                            if d != 255 {
                                warp[i].r[d as usize] = v;
                            }
                            warp[i].at = None;
                        }
                        moved = true;
                    }
                    Some(Ev::Vote { pc, .. }) => {
                        if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Vote { pc: q, .. }) if q == pc)) {
                            continue;
                        }
                        let mut ballot = 0u32;
                        for &i in &live {
                            if let Some(Ev::Vote { pred, .. }) = warp[i].at {
                                if pred {
                                    ballot |= 1u32 << i;
                                }
                            }
                        }
                        let all = live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Vote { pred: true, .. })));
                        let any = ballot != 0;
                        let eq = all || !any;
                        for &i in &live {
                            let Some(Ev::Vote { d, p_dst, mode, .. }) = warp[i].at else { unreachable!() };
                            if d != 255 {
                                warp[i].r[d as usize] = ballot;
                            }
                            let pval = match mode {
                                0 => all,
                                1 => any,
                                2 => eq,
                                _ => any,
                            };
                            if p_dst != 7 {
                                warp[i].p[p_dst as usize] = pval;
                            }
                            warp[i].at = None;
                        }
                        moved = true;
                    }
                    Some(Ev::Redux { pc, op, signed, .. }) => {
                        if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Redux { pc: q, .. }) if q == pc)) {
                            continue;
                        }
                        let mut acc = match warp[first].at {
                            Some(Ev::Redux { val, .. }) => val,
                            _ => 0,
                        };
                        for &i in &live[1..] {
                            let Some(Ev::Redux { val, .. }) = warp[i].at else { unreachable!() };
                            acc = match (op, signed) {
                                (0, _) => acc.wrapping_add(val),
                                (1, true) => ((acc as i32).min(val as i32)) as u32,
                                (1, false) => acc.min(val),
                                (2, true) => ((acc as i32).max(val as i32)) as u32,
                                (2, false) => acc.max(val),
                                (3, _) => acc & val,
                                (4, _) => acc | val,
                                _ => acc ^ val,
                            };
                        }
                        for &i in &live {
                            let Some(Ev::Redux { d, .. }) = warp[i].at else { unreachable!() };
                            if d != 255 {
                                warp[i].r[d as usize] = acc;
                            }
                            warp[i].at = None;
                        }
                        moved = true;
                    }
                    Some(Ev::Match { pc, .. }) => {
                        if !live.iter().all(|&i| matches!(warp[i].at, Some(Ev::Match { pc: q, .. }) if q == pc)) {
                            continue;
                        }
                        for i in 0..live.len() {
                            let li = live[i];
                            let Some(Ev::Match { d, p_dst, val, all, .. }) = warp[li].at else { unreachable!() };
                            let mut mask = 0u32;
                            for &lj in &live {
                                if let Some(Ev::Match { val: vj, .. }) = warp[lj].at {
                                    if vj == val {
                                        mask |= 1u32 << lj;
                                    }
                                }
                            }
                            let eq = all && live.iter().all(|&lj| (mask >> lj) & 1 == 1);
                            if d != 255 {
                                warp[li].r[d as usize] = mask;
                            }
                            if p_dst != 7 {
                                warp[li].p[p_dst as usize] = eq;
                            }
                            warp[li].at = None;
                        }
                        moved = true;
                    }
                    _ => {}
                }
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
            let reg = |r: &[u32; 256], n: u64| if n == 255 { 0 } else { r[n as usize] };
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
                (_, 0x918) => {}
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
                }
                (_, 0x941) => {}
                (_, 0xb1d) => out!(Ev::Bar),
                (_, 0xf89) | (_, 0x389) => {
                    let mode = f(58, 2) as u8;
                    let clamp = f(40, 13) as u32;
                    let lane = if form == 7 { f(53, 5) as u32 } else { reg(&r, f(32, 8)) };
                    let val = reg(&r, f(24, 8));
                    out!(Ev::Shfl { pc, d, val, lane, clamp, mode })
                }
                (_, 0x90c) => {
                    let mode = f(72, 2) as u8;
                    let p_dst = f(81, 3) as u8;
                    let pred = p[f(87, 3) as usize] != bit(90);
                    out!(Ev::Vote { pc, d, p_dst, pred, mode })
                }
                (_, 0x927) => {
                    let val = reg(&r, f(24, 8));
                    let op = f(72, 3) as u8;
                    let signed = bit(75);
                    out!(Ev::Redux { pc, d, val, op, signed })
                }
                (_, 0x926) => {
                    let val = reg(&r, f(24, 8));
                    let all = bit(72);
                    let p_dst = f(81, 3) as u8;
                    out!(Ev::Match { pc, d, p_dst, val, all })
                }
                (0x007, _) => {
                    let b = src_b(&r, self);
                    let take_a = p[f(87, 3) as usize] != bit(90);
                    set(&mut r, d, if take_a { a } else { b });
                }
                (0x026, _) => {
                    // IDP4A: 4x 8-bit dot product + c
                    let b = src_b(&r, self);
                    let sa = bit(73);
                    let sb = bit(74);
                    let sat = bit(77);
                    let mut sum = 0i64;
                    for byte in 0..4 {
                        let va = ((a >> (byte * 8)) & 0xff) as u8;
                        let vb = ((b >> (byte * 8)) & 0xff) as u8;
                        let ia = if sa { (va as i8) as i64 } else { va as i64 };
                        let ib = if sb { (vb as i8) as i64 } else { vb as i64 };
                        sum += ia * ib;
                    }
                    let res = if sat {
                        if sa || sb {
                            (sum + (c as i32 as i64)).clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32
                        } else {
                            (sum + (c as i64)).clamp(0, u32::MAX as i64) as u32
                        }
                    } else {
                        sum.wrapping_add(c as i32 as i64) as i32 as u32
                    };
                    set(&mut r, d, res);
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
                    let raw_b = src_b(&r, self);
                    let neg_b = form != 4 && bit(63);
                    let is_x = bit(74);
                    let eff_b = if neg_b { !raw_b } else { raw_b };
                    let cin = if is_x {
                        (p[f(77, 3) as usize] != bit(80)) as u64
                    } else if neg_b {
                        1u64
                    } else {
                        0u64
                    };
                    let wide = (a as u64) + (eff_b as u64) + (c as u64) + cin;
                    set(&mut r, d, wide as u32);
                    let pd = f(81, 3) as usize;
                    if pd != 7 {
                        p[pd] = (wide >> 32) != 0;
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
                (_, 0x230) => {
                    // HADD2.F32 d, -RZ, b.H0_H0 / .H1_H1 vs packed HADD2 d, a, b.
                    let sw = f(60, 2);
                    if bit(72) && bit(78) && (sw == 2 || sw == 3) {
                        assert_eq!(f(24, 8), 255, "HADD2.F32 a is -RZ");
                        let x = reg(&r, f(32, 8));
                        let h = if sw == 3 { x >> 16 } else { x & 0xffff };
                        set(&mut r, d, half_bits_to_f32(h as u16).to_bits());
                    } else {
                        let mut b = src_b(&r, self);
                        if form != 4 && bit(63) {
                            b ^= 0x8000_8000;
                        }
                        let lo = f32_to_half_bits(half_bits_to_f32(a as u16) + half_bits_to_f32(b as u16)) as u32;
                        let hi = f32_to_half_bits(half_bits_to_f32((a >> 16) as u16) + half_bits_to_f32((b >> 16) as u16)) as u32;
                        set(&mut r, d, lo | (hi << 16));
                    }
                }
                (0x030, _) => {
                    let mut b = src_b(&r, self);
                    if form != 4 && bit(63) {
                        b ^= 0x8000_8000;
                    }
                    let lo = f32_to_half_bits(half_bits_to_f32(a as u16) + half_bits_to_f32(b as u16)) as u32;
                    let hi = f32_to_half_bits(half_bits_to_f32((a >> 16) as u16) + half_bits_to_f32((b >> 16) as u16)) as u32;
                    set(&mut r, d, lo | (hi << 16));
                }
                (0x031, _) => {
                    let b = src_b(&r, self);
                    let lo = f32_to_half_bits(half_bits_to_f32(a as u16).mul_add(half_bits_to_f32(b as u16), half_bits_to_f32(c as u16))) as u32;
                    let hi = f32_to_half_bits(half_bits_to_f32((a >> 16) as u16).mul_add(half_bits_to_f32((b >> 16) as u16), half_bits_to_f32((c >> 16) as u16))) as u32;
                    set(&mut r, d, lo | (hi << 16));
                }
                (_, 0x23e) => {
                    let hi_v = fl(a);
                    let lo_v = fl(reg(&r, f(32, 8)));
                    let lo_h = f32_to_half_bits(lo_v) as u32;
                    let hi_h = f32_to_half_bits(hi_v) as u32;
                    set(&mut r, d, lo_h | (hi_h << 16));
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
                (_, 0x305) => {
                    // F2I.FTZ.U32.TRUNC.NTZ.
                    assert_eq!((f(76, 2), f(78, 2), f(80, 1), f(84, 2)), (3, 3, 1, 2), "F2I.U32.TRUNC fields");
                    let x = fl(reg(&r, f(32, 8)));
                    let v = if x.is_nan() || x <= 0.0 { 0 } else if x >= 4294967296.0 { u32::MAX } else { x as u32 };
                    set(&mut r, d, v);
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
                        m => panic!("MUFU {m}"),
                    };
                    set(&mut r, d, (v as f32).to_bits());
                }
                (_, 0x381) | (_, 0x386) => {
                    assert!(bit(72), "64-bit address");
                    let sz = f(73, 3);
                    let an = f(24, 8);
                    let addr = reg(&r, an) as u64 | (reg(&r, an + 1) as u64) << 32;
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let va = (addr as i64 + off) as u64;
                    if opc == 0x381 {
                        match sz {
                            0 => set(&mut r, d, self.r8(va) as u32),
                            1 => set(&mut r, d, (self.r8(va) as i8) as i32 as u32),
                            2 => set(&mut r, d, self.r16(va) as u32),
                            3 => set(&mut r, d, (self.r16(va) as i16) as i32 as u32),
                            4 => set(&mut r, d, self.r32(va)),
                            5 => {
                                set(&mut r, d, self.r32(va));
                                set(&mut r, d + 1, self.r32(va + 4));
                            }
                            6 => {
                                assert!(va % 16 == 0, "LDG.128 at {va:#x} not 16B aligned");
                                for k in 0..4 {
                                    let v = self.r32(va + 4 * k);
                                    set(&mut r, d + k, v);
                                }
                            }
                            m => panic!("LDG memory size {m}"),
                        }
                    } else {
                        let sd = f(32, 8);
                        match sz {
                            0 | 1 => self.w8(va, reg(&r, sd) as u8),
                            2 | 3 => self.w16(va, reg(&r, sd) as u16),
                            4 => self.w32(va, reg(&r, sd)),
                            5 => {
                                self.w32(va, reg(&r, sd));
                                self.w32(va + 4, reg(&r, sd + 1));
                            }
                            6 => {
                                for k in 0..4 {
                                    self.w32(va + 4 * k, reg(&r, sd + k));
                                }
                            }
                            m => panic!("STG memory size {m}"),
                        }
                    }
                }
                (_, 0x983) | (_, 0x387) => {
                    // LDL / STL on thread-private local memory
                    let sz = f(73, 3);
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let ad = (reg(&r, f(24, 8)) as i64 + off) as usize;
                    let words = match sz {
                        4 => 1,
                        5 => 2,
                        6 => 4,
                        _ => 1,
                    };
                    if ad + words * 4 > th.local_mem.len() {
                        th.local_mem.resize(ad + words * 4, 0);
                    }
                    if opc == 0x983 {
                        for k in 0..words {
                            let v = u32::from_le_bytes(th.local_mem[ad + k * 4..ad + k * 4 + 4].try_into().unwrap());
                            set(&mut r, d + k as u64, v);
                        }
                    } else {
                        let sd = f(32, 8);
                        for k in 0..words {
                            let v = reg(&r, sd + k as u64);
                            th.local_mem[ad + k * 4..ad + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                (_, 0x3a8) => {
                    // ATOMG
                    let an = f(24, 8);
                    let addr = reg(&r, an) as u64 | (reg(&r, an + 1) as u64) << 32;
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let va = (addr as i64 + off) as u64;
                    let data = reg(&r, f(32, 8));
                    let cmp = reg(&r, f(64, 8));
                    let aop = f(87, 4);
                    let old = self.r32(va);
                    let new = match aop {
                        0 => old.wrapping_add(data),
                        1 => old.min(data),
                        2 => old.max(data),
                        5 => old & data,
                        6 => old | data,
                        7 => old ^ data,
                        8 => data,
                        9 => if old == cmp { data } else { old },
                        _ => panic!("ATOMG op {aop}"),
                    };
                    self.w32(va, new);
                    set(&mut r, d, old);
                }
                (_, 0x38b) => {
                    // ATOMS
                    let off = ((f(40, 24) as i64) << 40 >> 40) as i64;
                    let ad = (reg(&r, f(24, 8)) as i64 + off) as usize;
                    let data = reg(&r, f(32, 8));
                    let cmp = reg(&r, f(64, 8));
                    let aop = f(87, 4);
                    let old = u32::from_le_bytes(shared[ad..ad + 4].try_into().unwrap());
                    let new = match aop {
                        0 => old.wrapping_add(data),
                        1 => old.min(data),
                        2 => old.max(data),
                        5 => old & data,
                        6 => old | data,
                        7 => old ^ data,
                        8 => data,
                        9 => if old == cmp { data } else { old },
                        _ => panic!("ATOMS op {aop}"),
                    };
                    shared[ad..ad + 4].copy_from_slice(&new.to_le_bytes());
                    set(&mut r, d, old);
                }
                (_, 0x961) | (_, 0x963) | (_, 0x994) => {
                    // TEX / TLD / SULD reading RGBA8 image descriptor via cb0[abi::EXT_PTR] -> ExtRoot[abi::ext::IMAGES + 16*slot]
                    let slot = f(40, 14) as u64;
                    let ext_ptr = cb0 + sex_bobbin::abi::EXT_PTR as u64;
                    let ext_va = self.r32(ext_ptr) as u64 | ((self.r32(ext_ptr + 4) as u64) << 32);
                    let desc_va = ext_va + sex_bobbin::abi::ext::IMAGES as u64 + 16 * slot;
                    let img_va = self.r32(desc_va) as u64 | ((self.r32(desc_va + 4) as u64) << 32);
                    let wh = self.r32(desc_va + 8);
                    let w = (wh & 0xffff).max(1);
                    let h = (wh >> 16).max(1);
                    let pitch = (self.r32(desc_va + 12) & 0x00ff_ffff).max(w * 4);
                    let cn = f(24, 8);
                    let (px, py) = if opc == 0x961 {
                        let u = fl(reg(&r, cn)).clamp(0.0, 0.999999);
                        let v = fl(reg(&r, cn + 1)).clamp(0.0, 0.999999);
                        (((u * w as f32) as u32).min(w - 1), ((v * h as f32) as u32).min(h - 1))
                    } else {
                        (reg(&r, cn).min(w - 1), reg(&r, cn + 1).min(h - 1))
                    };
                    let rgba = self.r32(img_va + (py * pitch + px * 4) as u64);
                    for k in 0..4 {
                        let ch = ((rgba >> (k * 8)) & 0xff) as f32 / 255.0;
                        set(&mut r, d + k, ch.to_bits());
                    }
                }
                (_, 0x396) => {
                    // SUST writing RGBA8 image descriptor
                    let slot = f(40, 14) as u64;
                    let ext_ptr = cb0 + sex_bobbin::abi::EXT_PTR as u64;
                    let ext_va = self.r32(ext_ptr) as u64 | ((self.r32(ext_ptr + 4) as u64) << 32);
                    let desc_va = ext_va + sex_bobbin::abi::ext::IMAGES as u64 + 16 * slot;
                    let img_va = self.r32(desc_va) as u64 | ((self.r32(desc_va + 4) as u64) << 32);
                    let wh = self.r32(desc_va + 8);
                    let w = (wh & 0xffff).max(1);
                    let h = (wh >> 16).max(1);
                    let pitch = (self.r32(desc_va + 12) & 0x00ff_ffff).max(w * 4);
                    let cn = f(24, 8);
                    let dn = f(32, 8);
                    let px = reg(&r, cn).min(w - 1);
                    let py = reg(&r, cn + 1).min(h - 1);
                    let mut packed = 0u32;
                    for k in 0..4 {
                        let c = (fl(reg(&r, dn + k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        packed |= c << (k * 8);
                    }
                    self.w32(img_va + (py * pitch + px * 4) as u64, packed);
                }
                _ => panic!("unknown instruction {opc:#x} at {:#x}", pc - 16),
            }
        }
        panic!("thread ran 2,000,000 instructions without an event");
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
    /// At a shuffle: its address, destination register, this lane's value, lane, clamp, mode.
    Shfl { pc: u64, d: u64, val: u32, lane: u32, clamp: u32, mode: u8 },
    Vote { pc: u64, d: u64, p_dst: u8, pred: bool, mode: u8 },
    Redux { pc: u64, d: u64, val: u32, op: u8, signed: bool },
    Match { pc: u64, d: u64, p_dst: u8, val: u32, all: bool },
}

struct Th {
    r: [u32; 256],
    p: [bool; 8],
    pc: u64,
    tid: [u32; 3],
    lane: u32,
    local_mem: Vec<u8>,
    at: Option<Ev>,
    done: bool,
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
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

fn f32_to_half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x0200 } else { 0 };
    }
    let hexp = exp - 112;
    if hexp >= 31 {
        return sign | 0x7c00;
    }
    if hexp <= 0 {
        return sign;
    }
    sign | ((hexp as u16) << 10) | ((man >> 13) as u16)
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

fn sim_make_buf(b: &mut sex_bobbin::spirv::Builder, elem: u32, stride: u32, set: u32, binding: u32) -> (u32, u32) {
    use sex_bobbin::spirv::{deco, op, storage};
    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, stride]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let var = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, set]);
    b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
    let ptr_elem = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, elem]);
    (var, ptr_elem)
}

#[test]
fn nested_if_phi_switch_loop_break_and_select_run_on_sim() {
    use sex_bobbin::spirv::{builtin, deco, op, storage, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE};
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let ptr_in = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_in, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);
    let (out_var, ptr_u32) = sim_make_buf(&mut b, u32_ty, 4, 0, 0);
    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[gid, out_var]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c3 = b.constant(u32_ty, 3);
    let c4 = b.constant(u32_ty, 4);
    let c10 = b.constant(u32_ty, 10);
    let c20 = b.constant(u32_ty, 20);
    let c30 = b.constant(u32_ty, 30);
    let c100 = b.constant(u32_ty, 100);
    let bt = b.constant_true(bool_ty);
    let bf = b.constant_false(bool_ty);

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let (l0, lt, lti, ltm, le, lm, lh, lb, lc, lbm, ls0, ls1, lsd, lsm) = (
        b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(),
    );
    b.code(op::LABEL, &[l0]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let idx = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);
    let rem = b.val(op::BITWISE_AND, u32_ty, &[idx, c3]);
    let idx_lo = b.val(op::BITWISE_AND, u32_ty, &[idx, c1]);
    let is_even = b.val(op::I_EQUAL, bool_ty, &[idx_lo, c0]);
    let sel_b = b.val(op::SELECT, bool_ty, &[is_even, bt, bf]);
    b.code(op::SELECTION_MERGE, &[lm, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[sel_b, lt, le]);

    b.code(op::LABEL, &[lt]);
    let c8 = b.constant(u32_ty, 8);
    let lt8 = b.val(op::U_LESS_THAN, bool_ty, &[idx, c8]);
    b.code(op::SELECTION_MERGE, &[ltm, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[lt8, lti, ltm]);
    b.code(op::LABEL, &[lti]);
    let vi = b.val(op::I_ADD, u32_ty, &[idx, c10]);
    b.code(op::BRANCH, &[ltm]);
    b.code(op::LABEL, &[ltm]);
    let pt = b.val(op::PHI, u32_ty, &[vi, lti, c20, lt]);
    b.code(op::BRANCH, &[lm]);

    b.code(op::LABEL, &[le]);
    let ve = b.val(op::I_ADD, u32_ty, &[idx, c30]);
    b.code(op::BRANCH, &[lm]);

    b.code(op::LABEL, &[lm]);
    let base_v = b.val(op::PHI, u32_ty, &[pt, ltm, ve, le]);
    b.code(op::BRANCH, &[lh]);

    b.code(op::LABEL, &[lh]);
    let li = b.id();
    let lacc = b.id();
    let next_i_id = b.id();
    let next_acc_id = b.id();
    b.code(op::PHI, &[u32_ty, li, c0, lm, next_i_id, lc]);
    b.code(op::PHI, &[u32_ty, lacc, base_v, lm, next_acc_id, lc]);
    let lcond = b.val(op::U_LESS_THAN, bool_ty, &[li, c4]);
    b.code(op::LOOP_MERGE, &[lbm, lc, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[lcond, lb, lbm]);

    b.code(op::LABEL, &[lb]);
    let hit = b.val(op::I_EQUAL, bool_ty, &[li, rem]);
    let step_acc = b.val(op::I_ADD, u32_ty, &[lacc, c1]);
    b.code(op::BRANCH_CONDITIONAL, &[hit, lbm, lc]);

    b.code(op::LABEL, &[lc]);
    b.code(op::I_ADD, &[u32_ty, next_i_id, li, c1]);
    b.code(op::I_ADD, &[u32_ty, next_acc_id, lacc, c2]);
    b.code(op::BRANCH, &[lh]);

    b.code(op::LABEL, &[lbm]);
    let after_l = b.val(op::PHI, u32_ty, &[lacc, lh, step_acc, lb]);

    b.code(op::SELECTION_MERGE, &[lsm, 0]);
    b.code(op::SWITCH, &[rem, lsd, 0, ls0, 1, ls1]);
    b.code(op::LABEL, &[ls0]);
    let s0 = b.val(op::I_ADD, u32_ty, &[after_l, c100]);
    b.code(op::BRANCH, &[lsm]);
    b.code(op::LABEL, &[ls1]);
    let s1 = b.val(op::I_ADD, u32_ty, &[after_l, c20]);
    b.code(op::BRANCH, &[lsm]);
    b.code(op::LABEL, &[lsd]);
    b.code(op::BRANCH, &[lsm]);

    b.code(op::LABEL, &[lsm]);
    let fin = b.val(op::PHI, u32_ty, &[s0, ls0, s1, ls1, after_l, lsd]);
    let ptr = b.val(op::ACCESS_CHAIN, ptr_u32, &[out_var, c0, idx]);
    b.code(op::STORE, &[ptr, fin]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let k = compile(&b.finish()).unwrap();
    let mut cx = Ctx::new();
    let out = cx.buffer_u32(&[0u32; 32]);
    let mut root = Root::default();
    root.set_buffer(0, out, 32 * 4).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);
    let got = cx.read(out, 32);
    for i in 0..32u32 {
        let base = if i % 2 == 0 { if i < 8 { i + 10 } else { 20 } } else { i + 30 };
        let rem = i & 3;
        // loop runs i=0..rem (continues with +2) then breaks on i==rem with +1
        let after_l = base + rem * 2 + 1;
        let want = match rem { 0 => after_l + 100, 1 => after_l + 20, _ => after_l };
        assert_eq!(got[i as usize], want, "lane {i}");
    }
}

#[test]
fn types_f16_int64_idp4a_u16_and_dyn_local_vec_run_on_sim() {
    use sex_bobbin::spirv::{deco, op, storage, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE};
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::CAPABILITY, &[9]);
    b.head(op::CAPABILITY, &[11]);
    b.head(op::CAPABILITY, &[22]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let i32_ty = b.ty(op::TYPE_INT, &[32, 1]);
    let u16_ty = b.ty(op::TYPE_INT, &[16, 0]);
    let u64_ty = b.ty(op::TYPE_INT, &[64, 0]);
    let f16_ty = b.ty(op::TYPE_FLOAT, &[16]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let vec4_u32 = b.ty(op::TYPE_VECTOR, &[u32_ty, 4]);
    let ptr_fn_vec4 = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, vec4_u32]);
    let ptr_fn_u32 = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, u32_ty]);

    let (b16, ptr_u16) = sim_make_buf(&mut b, u16_ty, 2, 0, 0);
    let (b64, ptr_u64) = sim_make_buf(&mut b, u64_ty, 8, 0, 1);
    let (b32, ptr_u32) = sim_make_buf(&mut b, u32_ty, 4, 0, 2);
    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[b16, b64, b32]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[1, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c10 = b.constant(u32_ty, 10);
    let c20 = b.constant(u32_ty, 20);
    let c30 = b.constant(u32_ty, 30);
    let c40 = b.constant(u32_ty, 40);
    let c64 = b.constant64(u64_ty, 0x0000_0001_8000_0005);
    let fh1 = b.constant(f16_ty, 0x3c00); // 1.0
    let fh2 = b.constant(f16_ty, 0x4000); // 2.0
    let pa = b.constant(u32_ty, 0x01_02_03_04);
    let pb = b.constant(u32_ty, 0x05_ff_02_01); // byte 2 is -1 signed

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);
    // u16 load + dyn vec4 indexing
    let p16 = b.val(op::ACCESS_CHAIN, ptr_u16, &[b16, c0, c1]);
    let v16 = b.val(op::LOAD, u16_ty, &[p16]);
    let idx = b.val(op::U_CONVERT, u32_ty, &[v16]);
    let lv = b.val(op::VARIABLE, ptr_fn_vec4, &[storage::FUNCTION]);
    let init = b.val(op::COMPOSITE_CONSTRUCT, vec4_u32, &[c10, c20, c30, c40]);
    b.code(op::STORE, &[lv, init]);
    let pe = b.val(op::ACCESS_CHAIN, ptr_fn_u32, &[lv, idx]);
    let ev = b.val(op::LOAD, u32_ty, &[pe]);
    let sum_dyn = b.val(op::I_ADD, u32_ty, &[ev, idx]);
    b.code(op::STORE, &[pe, sum_dyn]);
    let ev2 = b.val(op::LOAD, u32_ty, &[pe]);

    // 64-bit add + sub
    let p64a = b.val(op::ACCESS_CHAIN, ptr_u64, &[b64, c0, c0]);
    let v64 = b.val(op::LOAD, u64_ty, &[p64a]);
    let add64 = b.val(op::I_ADD, u64_ty, &[v64, c64]);
    let p64o = b.val(op::ACCESS_CHAIN, ptr_u64, &[b64, c0, c1]);
    b.code(op::STORE, &[p64o, add64]);

    // f16 add + convert to f32
    let hsum = b.val(op::F_ADD, f16_ty, &[fh1, fh2]);
    let hf32 = b.val(op::F_CONVERT, f32_ty, &[hsum]);
    let hbits = b.val(op::BITCAST, u32_ty, &[hf32]);

    // IDP4A signed dot product: 4*1 + 3*2 + 2*(-1) + 1*5 = 4 + 6 - 2 + 5 = 13
    let idp = b.val(op::S_DOT, i32_ty, &[pa, pb, 0]);

    let p32_0 = b.val(op::ACCESS_CHAIN, ptr_u32, &[b32, c0, c0]);
    let p32_1 = b.val(op::ACCESS_CHAIN, ptr_u32, &[b32, c0, c1]);
    let p32_2 = b.val(op::ACCESS_CHAIN, ptr_u32, &[b32, c0, c2]);
    b.code(op::STORE, &[p32_0, ev2]);
    b.code(op::STORE, &[p32_1, hbits]);
    b.code(op::STORE, &[p32_2, idp]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    let _ = deco::OFFSET;

    let k = compile(&b.finish()).unwrap();
    let mut cx = Ctx::new();
    let va16 = cx.buffer_u32(&[0x0002_0007]); // element[1] = 2u16
    let va64 = cx.buffer_u32(&[0xffff_fffd, 0x0000_0001, 0, 0]); // 0x1_ffff_fffd
    let va32 = cx.buffer_u32(&[0; 4]);
    let mut root = Root::default();
    root.set_buffer(0, va16, 4).unwrap();
    root.set_buffer(1, va64, 16).unwrap();
    root.set_buffer(2, va32, 16).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);

    let out64 = cx.read(va64, 4);
    let got64 = out64[2] as u64 | ((out64[3] as u64) << 32);
    assert_eq!(got64, 0x0000_0001_ffff_fffdu64.wrapping_add(0x0000_0001_8000_0005));
    let out32 = cx.read(va32, 3);
    assert_eq!(out32[0], 32); // vec4[2] (30) + 2
    assert_eq!(f32::from_bits(out32[1]), 3.0); // 1.0f16 + 2.0f16
    assert_eq!(out32[2] as i32, 13);
}

#[test]
fn spilled_shader_runs_correctly_with_local_memory() {
    use sex_bobbin::spirv::{op, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE};
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let (buf, ptr_u32) = sim_make_buf(&mut b, u32_ty, 4, 0, 0);
    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[buf]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[1, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);
    let p0 = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, c0]);
    let seed = b.val(op::LOAD, u32_ty, &[p0]);
    let mut live = Vec::new();
    for k in 0..260u32 {
        let ck = b.constant(u32_ty, k + 1);
        let pk = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, ck]);
        let vk = b.val(op::LOAD, u32_ty, &[pk]);
        live.push(b.val(op::I_ADD, u32_ty, &[vk, seed]));
    }
    b.code(op::CONTROL_BARRIER, &[c1, c1, c0]);
    let mut acc = seed;
    for v in live {
        acc = b.val(op::I_ADD, u32_ty, &[acc, v]);
    }
    let pout = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, c0]);
    b.code(op::STORE, &[pout, acc]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let k = compile(&b.finish()).unwrap();
    assert!(k.local_bytes > 0);
    let mut init: Vec<u32> = (0..261u32).map(|i| i + 3).collect();
    let mut cx = Ctx::new();
    let va = cx.buffer_u32(&init);
    let mut root = Root::default();
    root.set_buffer(0, va, init.len() as u32 * 4).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);
    let want: u32 = init[0] + (1..=260).map(|k| init[k] + init[0]).sum::<u32>();
    init[0] = want;
    assert_eq!(cx.read(va, 1)[0], init[0]);
}

#[test]
fn multiset_bda_atomics_subgroups_and_images_execute_on_sim() {
    use sex_bobbin::spirv::{builtin, deco, op, storage, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE};
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::CAPABILITY, &[5348]);
    b.head(op::MEMORY_MODEL, &[2, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let u64_ty = b.ty(op::TYPE_INT, &[64, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let uvec2 = b.ty(op::TYPE_VECTOR, &[u32_ty, 2]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let uvec4 = b.ty(op::TYPE_VECTOR, &[u32_ty, 4]);
    let fvec2 = b.ty(op::TYPE_VECTOR, &[f32_ty, 2]);
    let fvec4 = b.ty(op::TYPE_VECTOR, &[f32_ty, 4]);

    let ptr_in = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_in, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

    // Set 1 binding 0: output/atomic buffer
    let (buf_s1, ptr_u32_s1) = sim_make_buf(&mut b, u32_ty, 4, 1, 0);
    // Push constant carrying BDA u64 address
    let st_push = b.ty(op::TYPE_STRUCT, &[u64_ty]);
    b.deco(op::DECORATE, &[st_push, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 0, deco::OFFSET, 0]);
    let ptr_push = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_push]);
    let push_var = b.var(ptr_push, storage::PUSH_CONSTANT);
    let ptr_push_u64 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, u64_ty]);
    let ptr_bda = b.ty(op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, u32_ty]);

    // Images: slot 0 sampled image, slot 1 storage image
    let img_ty = b.ty(op::TYPE_IMAGE, &[f32_ty, 1, 0, 0, 0, 1, 0]);
    let simg_ty = b.ty(op::TYPE_IMAGE, &[f32_ty, 1, 0, 0, 0, 2, 0]);
    let samp_ty = b.ty(op::TYPE_SAMPLER, &[]);
    let sampled_img_ty = b.ty(op::TYPE_SAMPLED_IMAGE, &[img_ty]);
    let ptr_ivar = b.ty(op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, img_ty]);
    let ivar = b.var(ptr_ivar, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[ivar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[ivar, deco::BINDING, 0]);
    let ptr_svar = b.ty(op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, samp_ty]);
    let svar = b.var(ptr_svar, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[svar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[svar, deco::BINDING, 1]);
    let ptr_wvar = b.ty(op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, simg_ty]);
    let wvar = b.var(ptr_wvar, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[wvar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[wvar, deco::BINDING, 2]);

    let ptr_wg = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, u32_ty]);
    let wg_var = b.var(ptr_wg, storage::WORKGROUP);
    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[gid, buf_s1, ivar, svar, wvar, wg_var]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c3 = b.constant(u32_ty, 3);
    let f0 = b.constant(f32_ty, 0.0f32.to_bits());
    let fh = b.constant(f32_ty, 0.5f32.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let lane = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);

    // Global atomic on set 1 buffer[0] + workgroup atomic on wg_var
    let p_gcnt = b.val(op::ACCESS_CHAIN, ptr_u32_s1, &[buf_s1, c0, c0]);
    let _old_g = b.val(op::ATOMIC_I_ADD, u32_ty, &[p_gcnt, c1, c0, c1]);
    let _old_s = b.val(op::ATOMIC_I_ADD, u32_ty, &[wg_var, c1, c0, lane]);
    b.code(op::CONTROL_BARRIER, &[c2, c2, c0]);
    let wg_sum = b.val(op::LOAD, u32_ty, &[wg_var]);

    // Subgroup REDUX sum & ballot
    let red_sum = b.val(op::GROUP_NON_UNIFORM_I_ADD, u32_ty, &[c3, 0, lane]);
    let lane_bit = b.val(op::BITWISE_AND, u32_ty, &[lane, c1]);
    let odd = b.val(op::I_EQUAL, bool_ty, &[lane_bit, c1]);
    let ballot = b.val(op::GROUP_NON_UNIFORM_BALLOT, uvec4, &[c3, odd]);
    let b0 = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]);

    // Image sample & write back for lane 0
    let iv = b.val(op::LOAD, img_ty, &[ivar]);
    let sv = b.val(op::LOAD, samp_ty, &[svar]);
    let si = b.val(op::SAMPLED_IMAGE, sampled_img_ty, &[iv, sv]);
    let uv = b.val(op::COMPOSITE_CONSTRUCT, fvec2, &[fh, fh]);
    let px = b.val(op::IMAGE_SAMPLE_EXPLICIT_LOD, fvec4, &[si, uv, 2, f0]);
    let wimg = b.val(op::LOAD, simg_ty, &[wvar]);
    let icoord = b.val(op::COMPOSITE_CONSTRUCT, uvec2, &[lane, c0]);
    b.code(op::IMAGE_WRITE, &[wimg, icoord, px]);

    // BDA store at push_addr + lane * 4
    let pp = b.val(op::ACCESS_CHAIN, ptr_push_u64, &[push_var, c0]);
    let base_bda = b.val(op::LOAD, u64_ty, &[pp]);
    let c4 = b.constant(u32_ty, 4);
    let off32 = b.val(op::I_MUL, u32_ty, &[lane, c4]);
    let off64 = b.val(op::U_CONVERT, u64_ty, &[off32]);
    let addr64 = b.val(op::I_ADD, u64_ty, &[base_bda, off64]);
    let ptr_out_bda = b.val(op::CONVERT_U_TO_PTR, ptr_bda, &[addr64]);
    let comb = b.val(op::I_ADD, u32_ty, &[red_sum, wg_sum]);
    let fin_v = b.val(op::I_ADD, u32_ty, &[comb, b0]);
    b.code(op::STORE, &[ptr_out_bda, fin_v]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let k = compile(&b.finish()).unwrap();
    let mut cx = Ctx::new();
    let s1_buf = cx.buffer_u32(&[0; 4]);
    let set1_table = cx.buffer_u32(&[s1_buf as u32, (s1_buf >> 32) as u32, 16, 0]);
    let bda_out = cx.buffer_u32(&[0; 32]);
    let src_img = cx.buffer_u32(&[0xff_80_40_20]); // 1x1 RGBA8 pixel
    let dst_img = cx.buffer_u32(&[0; 32]);

    let mut ext = sex_satin::root::ExtRoot::default();
    ext.set_descriptor_set(1, set1_table).unwrap();
    ext.set_image(0, src_img, 1, 1, 4, 0xd5).unwrap();
    ext.set_image(1, dst_img, 32, 1, 128, 0xd5).unwrap();
    let ext_va = cx.buffer_u32(&ext.0);

    let mut root = Root::default();
    root.set_ext_table(ext_va).unwrap();
    root.set_push(0, &[bda_out as u32, (bda_out >> 32) as u32]).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);

    assert_eq!(cx.read(s1_buf, 1)[0], 32, "global atomic count across 32 threads");
    let got_bda = cx.read(bda_out, 32);
    // sum(0..32) = 496; both red_sum and wg_sum = 496; ballot of odd lanes = 0xaaaa_aaaa
    let want_v = 496u32.wrapping_add(496).wrapping_add(0xaaaa_aaaa);
    for (i, &v) in got_bda.iter().enumerate() {
        assert_eq!(v, want_v, "BDA out[{i}]");
    }
    let got_img = cx.read(dst_img, 32);
    for (i, &px) in got_img.iter().enumerate() {
        assert_eq!(px, 0xff_80_40_20, "image pixel[{i}]");
    }
}

#[test]
fn spirv_bit_ops_atomic_load_store_copy_mem_fmod_classify_and_matrix_sim() {
    use sex_bobbin::spirv::{builtin, deco, op, storage, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE};
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let fvec2 = b.ty(op::TYPE_VECTOR, &[f32_ty, 2]);
    let mat2 = b.ty(op::TYPE_MATRIX, &[fvec2, 2]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let ptr_gid = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_gid, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[u32_ty]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let buf = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[buf, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf, deco::BINDING, 0]);
    let ptr_u32 = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u32_ty]);

    let ptr_wg = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, u32_ty]);
    let wg0 = b.var(ptr_wg, storage::WORKGROUP);
    let wg1 = b.var(ptr_wg, storage::WORKGROUP);

    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[gid, buf, wg0, wg1]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[1, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c3 = b.constant(u32_ty, 3);
    let c4 = b.constant(u32_ty, 4);
    let c5 = b.constant(u32_ty, 5);
    let c6 = b.constant(u32_ty, 6);
    let c7 = b.constant(u32_ty, 7);
    let c8 = b.constant(u32_ty, 8);
    let c9 = b.constant(u32_ty, 9);
    let c10 = b.constant(u32_ty, 10);
    let c_bits = b.constant(u32_ty, 0x5555_aa0f);
    let c_rev = b.constant(u32_ty, 0x1234_5678);
    let c_base = b.constant(u32_ty, 0x1111_1111);
    let c_ins = b.constant(u32_ty, 0x0000_00ab);
    let c_dead = b.constant(u32_ty, 0xdead_beef);
    let f1 = b.constant(f32_ty, 1.0f32.to_bits());
    let f2 = b.constant(f32_ty, 2.0f32.to_bits());
    let f3 = b.constant(f32_ty, 3.0f32.to_bits());
    let f4 = b.constant(f32_ty, 4.0f32.to_bits());
    let f5_5 = b.constant(f32_ty, (-5.5f32).to_bits());
    let f_nan = b.constant(f32_ty, f32::NAN.to_bits());
    let f_inf = b.constant(f32_ty, f32::NEG_INFINITY.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);

    let p0 = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, c0]);
    b.code(op::ATOMIC_STORE, &[p0, c1, c0, c_dead]);
    let aload = b.val(op::ATOMIC_LOAD, u32_ty, &[p0, c1, c0]);

    b.code(op::ATOMIC_STORE, &[wg0, c2, c0, c_rev]);
    b.code(op::COPY_MEMORY, &[wg1, wg0]);
    let wg_loaded = b.val(op::ATOMIC_LOAD, u32_ty, &[wg1, c2, c0]);

    let bcnt = b.val(op::BIT_COUNT, u32_ty, &[c_bits]);
    let brev = b.val(op::BIT_REVERSE, u32_ty, &[c_rev]);
    let bins = b.val(op::BIT_FIELD_INSERT, u32_ty, &[c_base, c_ins, c8, c8]);

    let fm = b.val(op::F_MOD, f32_ty, &[f5_5, f2]);
    let fm_u = b.val(op::BITCAST, u32_ty, &[fm]);
    let is_nan = b.val(op::IS_NAN, bool_ty, &[f_nan]);
    let not_nan = b.val(op::IS_NAN, bool_ty, &[f1]);
    let is_inf = b.val(op::IS_INF, bool_ty, &[f_inf]);
    let not_inf = b.val(op::IS_INF, bool_ty, &[f_nan]);
    let n1 = b.val(op::SELECT, u32_ty, &[is_nan, c1, c0]);
    let n0 = b.val(op::SELECT, u32_ty, &[not_nan, c2, c0]);
    let i1 = b.val(op::SELECT, u32_ty, &[is_inf, c4, c0]);
    let i0 = b.val(op::SELECT, u32_ty, &[not_inf, c8, c0]);
    let flt_mask = b.val(op::BITWISE_OR, u32_ty, &[n1, n0]);
    let flt_mask = b.val(op::BITWISE_OR, u32_ty, &[flt_mask, i1]);
    let flt_mask = b.val(op::BITWISE_OR, u32_ty, &[flt_mask, i0]);

    let col0 = b.val(op::COMPOSITE_CONSTRUCT, fvec2, &[f1, f2]);
    let col1 = b.val(op::COMPOSITE_CONSTRUCT, fvec2, &[f3, f4]);
    let m = b.val(op::COMPOSITE_CONSTRUCT, mat2, &[col0, col1]);
    let m2 = b.val(op::MATRIX_TIMES_SCALAR, mat2, &[m, f2]);
    let mt = b.val(op::TRANSPOSE, mat2, &[m2]);
    let mt0 = b.val(op::COMPOSITE_EXTRACT, fvec2, &[mt, 0]);
    let mt1 = b.val(op::COMPOSITE_EXTRACT, fvec2, &[mt, 1]);
    let mt00 = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[mt0, 0]);
    let mt01 = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[mt0, 1]);
    let mt10 = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[mt1, 0]);
    let mt11 = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[mt1, 1]);

    for (idx, val) in [
        (c0, aload),
        (c1, wg_loaded),
        (c2, bcnt),
        (c3, brev),
        (c4, bins),
        (c5, fm_u),
        (c6, flt_mask),
    ] {
        let p = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, idx]);
        b.code(op::STORE, &[p, val]);
    }
    for (idx, fval) in [(c7, mt00), (c8, mt01), (c9, mt10), (c10, mt11)] {
        let u = b.val(op::BITCAST, u32_ty, &[fval]);
        let p = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, idx]);
        b.code(op::STORE, &[p, u]);
    }
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let k = compile(&b.finish()).unwrap();
    let mut cx = Ctx::new();
    let out = cx.buffer_u32(&[0; 11]);
    let mut root = Root::default();
    root.set_buffer(0, out, 44).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);

    let got = cx.read(out, 11);
    assert_eq!(got[0], 0xdead_beef, "ATOMIC_STORE/ATOMIC_LOAD global");
    assert_eq!(got[1], 0x1234_5678, "ATOMIC_STORE + COPY_MEMORY + ATOMIC_LOAD workgroup");
    assert_eq!(got[2], 16, "BIT_COUNT(0x5555_aa0f)");
    assert_eq!(got[3], 0x1234_5678u32.reverse_bits(), "BIT_REVERSE");
    assert_eq!(got[4], 0x1111_ab11, "BIT_FIELD_INSERT");
    assert_eq!(f32::from_bits(got[5]), 0.5, "F_MOD(-5.5, 2.0)");
    assert_eq!(got[6], 0b0101, "IS_NAN(NaN)=1, IS_NAN(1)=0, IS_INF(-inf)=1, IS_INF(NaN)=0");
    assert_eq!(f32::from_bits(got[7]), 2.0);
    assert_eq!(f32::from_bits(got[8]), 6.0);
    assert_eq!(f32::from_bits(got[9]), 4.0);
    assert_eq!(f32::from_bits(got[10]), 8.0);
}
