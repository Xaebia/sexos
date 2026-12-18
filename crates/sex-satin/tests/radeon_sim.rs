// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Simulated RDNA 3.5 (`gfx1151`, Wave32) GPU that reads Satin's Radeon PM4
//! command ring / Indirect Buffers and executes Bobbin's `gfx1151` machine code
//! bit-for-bit across Wave32 workgroups.

use sex_bobbin::spirv::{
    self, builtin, deco, op, storage, Builder, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE,
    EXEC_MODEL_VERTEX, EXEC_MODE_LOCAL_SIZE, EXEC_MODE_ORIGIN_UPPER_LEFT,
};
use sex_bobbin::{compile_gfx1151, compile_gfx1151_stage, samples, RadeonKernel, ShaderStage};
use sex_satin::heap::{Heap, Kind};
use sex_satin::radeon::dispatch::{self, Slots};
use sex_satin::radeon::pm4::{self, Pm4Buf};
use sex_satin::radeon::reg;
use sex_satin::radeon::ring::{ComputeChannel, ComputeRing, Timeline64};
use sex_satin::root::Root;

const VA: u64 = 0x1_0000_0000;
const SIZE: usize = 8 << 20;
const RING_DWORDS: u32 = 1024;
const RING_VA: u64 = VA + 0x1_0000;

struct RadeonSim {
    mem: Vec<u8>,
    ring: [u32; RING_DWORDS as usize],
    sh: std::collections::HashMap<u32, u32>,
    rptr: u32,
    wptr: u64,
    pub dispatches: u32,
    pub instrs: u64,
    pub last_lds: Vec<u8>,
    pub last_exports: Vec<(u8, u8, [[u32; 4]; 32])>,
}

impl RadeonSim {
    fn new() -> Self {
        Self {
            mem: vec![0; SIZE],
            ring: [0; RING_DWORDS as usize],
            sh: std::collections::HashMap::new(),
            rptr: 0,
            wptr: 0,
            dispatches: 0,
            instrs: 0,
            last_lds: Vec::new(),
            last_exports: Vec::new(),
        }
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

    fn r64(&self, va: u64) -> u64 {
        self.r32(va) as u64 | ((self.r32(va + 4) as u64) << 32)
    }

    fn w64(&mut self, va: u64, v: u64) {
        self.w32(va, v as u32);
        self.w32(va + 4, (v >> 32) as u32);
    }

    fn run_pm4(&mut self, stream: &[u32]) {
        let mut i = 0;
        while i < stream.len() {
            let h = stream[i];
            assert_eq!(h >> 30, 3, "type-3 PM4 packet expected at {i}: {h:#x}");
            let opc = (h >> 8) & 0xff;
            if h == pm4::NOP_FILL {
                i += 1;
                continue;
            }
            let n = ((h >> 16) & 0x3fff) as usize + 1;
            let b = &stream[i + 1..i + 1 + n];
            match opc {
                pm4::op::NOP => {}
                pm4::op::ACQUIRE_MEM => {}
                pm4::op::EVENT_WRITE => {}
                pm4::op::WRITE_DATA => {
                    assert_eq!((b[0] >> 8) & 0xf, 5, "WRITE_DATA DST_MEM");
                    let addr = b[1] as u64 | ((b[2] as u64) << 32);
                    for (k, &v) in b[3..].iter().enumerate() {
                        self.w32(addr + k as u64 * 4, v);
                    }
                }
                pm4::op::SET_SH_REG => {
                    let start = reg::SH_REG_START + b[0];
                    for (k, &v) in b[1..].iter().enumerate() {
                        self.sh.insert(start + k as u32, v);
                    }
                }
                pm4::op::INDIRECT_BUFFER => {
                    let addr = b[0] as u64 | ((b[1] as u64) << 32);
                    let len = b[2] & 0xfffff;
                    assert_ne!(b[2] & pm4::INDIRECT_BUFFER_VALID, 0, "compute IB missing VALID");
                    let ib: Vec<u32> = (0..len).map(|k| self.r32(addr + k as u64 * 4)).collect();
                    self.run_pm4(&ib);
                }
                pm4::op::DISPATCH_DIRECT => {
                    self.launch([b[0], b[1], b[2]], b[3]);
                }
                pm4::op::RELEASE_MEM => {
                    let sel = b[1] >> 29;
                    let addr = b[2] as u64 | ((b[3] as u64) << 32);
                    let val = b[4] as u64 | ((b[5] as u64) << 32);
                    match sel {
                        1 => self.w32(addr, val as u32),
                        2 => self.w64(addr, val),
                        _ => {}
                    }
                }
                other => panic!("unsupported PM4 opcode {other:#x}"),
            }
            i += 1 + n;
        }
    }

    fn sh_reg(&self, off: u32) -> u32 {
        *self.sh.get(&(reg::GC_SEG0_DEFAULT + off)).unwrap_or(&0)
    }

    fn launch(&mut self, groups: [u32; 3], initiator: u32) {
        self.dispatches += 1;
        assert_ne!(initiator & reg::COMPUTE_SHADER_EN, 0);
        assert_ne!(initiator & reg::CS_W32_EN, 0, "expected Wave32");
        let code = ((self.sh_reg(reg::COMPUTE_PGM_LO + 1) as u64) << 32
            | self.sh_reg(reg::COMPUTE_PGM_LO) as u64)
            << 8;
        let threads = [
            self.sh_reg(reg::COMPUTE_NUM_THREAD_X),
            self.sh_reg(reg::COMPUTE_NUM_THREAD_X + 1),
            self.sh_reg(reg::COMPUTE_NUM_THREAD_X + 2),
        ];
        let rsrc1 = self.sh_reg(reg::COMPUTE_PGM_RSRC1);
        let rsrc2 = self.sh_reg(reg::COMPUTE_PGM_RSRC2);
        let user_sgprs = ((rsrc2 >> 1) & 0x1f) as usize;
        let tgid_en = [
            (rsrc2 >> 7) & 1 != 0,
            (rsrc2 >> 8) & 1 != 0,
            (rsrc2 >> 9) & 1 != 0,
        ];
        let lds_bytes = (((rsrc2 >> 15) & 0x1ff) * 512) as usize;
        let max_vgprs = (((rsrc1 & 0x3f) + 1) * 8) as usize;

        let mut user_data = [0u32; 16];
        for i in 0..user_sgprs {
            user_data[i] = self.sh_reg(reg::COMPUTE_USER_DATA_0 + i as u32);
        }

        for gz in 0..groups[2] {
            for gy in 0..groups[1] {
                for gx in 0..groups[0] {
                    self.run_workgroup(
                        code,
                        threads,
                        [gx, gy, gz],
                        &user_data[..user_sgprs],
                        tgid_en,
                        lds_bytes,
                        max_vgprs,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_workgroup(
        &mut self,
        prog: u64,
        local: [u32; 3],
        tgid: [u32; 3],
        user_data: &[u32],
        tgid_en: [bool; 3],
        lds_bytes: usize,
        max_vgprs: usize,
    ) {
        let mut lds = vec![0u8; lds_bytes.max(4)];
        let mut tids: Vec<[u32; 3]> = Vec::new();
        for tz in 0..local[2] {
            for ty in 0..local[1] {
                for tx in 0..local[0] {
                    tids.push([tx, ty, tz]);
                }
            }
        }
        let mut waves: Vec<Wave> = Vec::new();
        for chunk in tids.chunks(32) {
            let mut s = [0u32; 106];
            for (i, &u) in user_data.iter().enumerate() {
                s[i] = u;
            }
            let mut next_s = user_data.len();
            for c in 0..3 {
                if tgid_en[c] {
                    s[next_s] = tgid[c];
                    next_s += 1;
                }
            }
            let mut v = [[0u32; 256]; 32];
            let mut exec = 0u32;
            for (lane, tid) in chunk.iter().enumerate() {
                v[lane][0] = tid[0] | (tid[1] << 10) | (tid[2] << 20);
                exec |= 1 << lane;
            }
            waves.push(Wave {
                s,
                v,
                exec,
                vcc: 0,
                scc: false,
                pc: prog,
                at_barrier: false,
                done: false,
                max_vgprs,
                exports: Vec::new(),
            });
        }

        loop {
            for w in waves.iter_mut().filter(|w| !w.done && !w.at_barrier) {
                self.step_wave(w, &mut lds);
            }
            if waves.iter().all(|w| w.done) {
                self.last_lds = lds;
                if let Some(w0) = waves.first() {
                    self.last_exports = w0.exports.clone();
                }
                return;
            }
            if waves.iter().all(|w| w.done || w.at_barrier) {
                for w in waves.iter_mut().filter(|w| !w.done) {
                    w.at_barrier = false;
                }
            }
        }
    }

    fn step_wave(&mut self, w: &mut Wave, lds: &mut [u8]) {
        self.instrs += 1;
        let pc = w.pc;
        let w0 = self.r32(pc);
        assert!(self.instrs < 500_000, "RadeonSim watchdog at pc={pc:#x} w0={w0:#010x} exec={:#x}", w.exec);
        // SOPP: 0b1011_1111_1xxx_xxxx (0xbf80..0xbfff)
        if (w0 >> 23) == 0b1011_1111_1 {
            let op = (w0 >> 16) & 0x7f;
            let simm16 = (w0 & 0xffff) as i16;
            w.pc += 4;
            match op {
                0x00 | 0x09 | 0x1f => {} // s_nop / s_waitcnt / s_code_end
                0x30 => w.done = true,   // s_endpgm
                0x3d => w.at_barrier = true, // s_barrier
                0x20 => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64), // s_branch
                0x21 if !w.scc => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x22 if w.scc => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x23 if w.vcc == 0 => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x24 if w.vcc != 0 => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x25 if w.exec == 0 => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x26 if w.exec != 0 => w.pc = w.pc.wrapping_add((simm16 as i64 * 4) as u64),
                0x21..=0x26 => {}
                _ => panic!("unknown SOPP {op:#x} at {pc:#x}"),
            }
            return;
        }
        // s_waitcnt_vscnt
        if w0 == 0xbc7c_0000 {
            w.pc += 4;
            return;
        }
        // SOP1: 0b1011_1110_1 (bits 31..23)
        if (w0 >> 23) == 0b1011_1110_1 {
            let d = ((w0 >> 16) & 0x7f) as u8;
            let op = (w0 >> 8) & 0xff;
            let s0_code = (w0 & 0xff) as u16;
            let (s0, extra) = w.read_s_src(s0_code, self.r32(pc + 4));
            w.pc += if extra { 8 } else { 4 };
            match op {
                0x00 => w.write_s(d, s0), // s_mov_b32
                0x1e => {
                    let r = !s0;
                    w.write_s(d, r);
                    w.scc = r != 0;
                }
                0x20 => {
                    // s_and_saveexec_b32
                    let old = w.exec;
                    w.exec = old & s0;
                    w.write_s(d, old);
                    w.scc = w.exec != 0;
                }
                _ => panic!("unknown SOP1 {op:#x}"),
            }
            return;
        }
        // SOP2: bits [31:30] == 0b10 and not SOP1/SOPC/SOPP/SMEM
        if (w0 >> 30) == 0b10 && (w0 >> 23) < 0b1011_1110_0 {
            let op = (w0 >> 23) & 0x3f;
            let d = ((w0 >> 16) & 0x7f) as u8;
            let s1_code = ((w0 >> 8) & 0xff) as u16;
            let s0_code = (w0 & 0xff) as u16;
            let lit = self.r32(pc + 4);
            let (s0, e0) = w.read_s_src(s0_code, lit);
            let (s1, e1) = w.read_s_src(s1_code, lit);
            w.pc += if e0 || e1 { 8 } else { 4 };
            let r = match op {
                0x00 => {
                    let (res, c) = s0.overflowing_add(s1);
                    w.scc = c;
                    res
                }
                0x01 => {
                    let (res, b) = s0.overflowing_sub(s1);
                    w.scc = b;
                    res
                }
                0x02 => {
                    let (res, ov) = (s0 as i32).overflowing_add(s1 as i32);
                    w.scc = ov;
                    res as u32
                }
                0x03 => {
                    let (res, ov) = (s0 as i32).overflowing_sub(s1 as i32);
                    w.scc = ov;
                    res as u32
                }
                0x08 => {
                    let res = s0.wrapping_shl(s1 & 31);
                    w.scc = res != 0;
                    res
                }
                0x09 => {
                    let res = s0.wrapping_shr(s1 & 31);
                    w.scc = res != 0;
                    res
                }
                0x0a => {
                    let res = ((s0 as i32).wrapping_shr(s1 & 31)) as u32;
                    w.scc = res != 0;
                    res
                }
                0x16 => {
                    let res = s0 & s1;
                    w.scc = res != 0;
                    res
                }
                0x18 => {
                    let res = s0 | s1;
                    w.scc = res != 0;
                    res
                }
                0x1a => {
                    let res = s0 ^ s1;
                    w.scc = res != 0;
                    res
                }
                0x22 => {
                    let res = s0 & !s1;
                    w.scc = res != 0;
                    res
                }
                0x2c => s0.wrapping_mul(s1),
                _ => panic!("unknown SOP2 {op:#x}"),
            };
            w.write_s(d, r);
            return;
        }
        // SMEM: 0b111101 (bits 31..26)
        if (w0 >> 26) == 0b111101 {
            let w1 = self.r32(pc + 4);
            w.pc += 8;
            let op = (w0 >> 18) & 0xff;
            let sdata = ((w0 >> 6) & 0x7f) as usize;
            let sbase = ((w0 & 0x3f) * 2) as usize;
            let off_raw = (w1 & 0x00ff_ffff) as i32;
            let off = (off_raw << 8) >> 8;
            let base = w.s[sbase] as u64 | ((w.s[sbase + 1] as u64) << 32);
            let addr = base.wrapping_add(off as i64 as u64);
            let cnt = match op {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => panic!("unknown SMEM op {op:#x}"),
            };
            for k in 0..cnt {
                w.s[sdata + k] = self.r32(addr + k as u64 * 4);
            }
            return;
        }
        // VOP1: 0b0111_111 (bits 31..25)
        if (w0 >> 25) == 0b0111_111 {
            let d = ((w0 >> 17) & 0xff) as usize;
            let op = (w0 >> 9) & 0xff;
            let s0_code = (w0 & 0x1ff) as u16;
            let lit = self.r32(pc + 4);
            let extra = s0_code == 0xff;
            w.pc += if extra { 8 } else { 4 };
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let x = w.read_v_src(s0_code, lane, lit);
                let out = match op {
                    0x01 => x,
                    0x05 => ((x as i32) as f32).to_bits(),
                    0x06 => (x as f32).to_bits(),
                    0x07 => f32::from_bits(x).trunc().max(0.0) as u32,
                    0x08 => (f32::from_bits(x).trunc() as i32) as u32,
                    0x0b => half_bits_to_f32((x & 0xffff) as u16).to_bits(),
                    0x21 => f32::from_bits(x).trunc().to_bits(),
                    0x24 => f32::from_bits(x).floor().to_bits(),
                    0x25 => f32::from_bits(x).exp2().to_bits(),
                    0x27 => f32::from_bits(x).log2().to_bits(),
                    0x2a => (1.0f32 / f32::from_bits(x)).to_bits(),
                    0x2e => (1.0f32 / f32::from_bits(x).sqrt()).to_bits(),
                    0x35 => (f32::from_bits(x) * core::f32::consts::TAU).sin().to_bits(),
                    0x36 => (f32::from_bits(x) * core::f32::consts::TAU).cos().to_bits(),
                    0x37 => !x,
                    _ => panic!("unknown VOP1 {op:#x}"),
                };
                assert!(d < w.max_vgprs, "VGPR v{d} exceeds RSRC1 count {}", w.max_vgprs);
                w.v[lane][d] = out;
            }
            return;
        }
        // VOP2: bit 31 == 0
        if (w0 >> 31) == 0 {
            let op = (w0 >> 25) & 0x3f;
            let d = ((w0 >> 17) & 0xff) as usize;
            let s1 = ((w0 >> 9) & 0xff) as usize;
            let s0_code = (w0 & 0x1ff) as u16;
            let lit = self.r32(pc + 4);
            let extra = s0_code == 0xff;
            w.pc += if extra { 8 } else { 4 };
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let a = w.read_v_src(s0_code, lane, lit);
                let b = w.v[lane][s1];
                let out = exec_vop2(op, a, b, (w.vcc >> lane) & 1 != 0);
                assert!(d < w.max_vgprs, "VGPR v{d} exceeds RSRC1 count {}", w.max_vgprs);
                w.v[lane][d] = out;
            }
            return;
        }
        // VOP3: 0b110101 (bits 31..26)
        if (w0 >> 26) == 0b110101 {
            let w1 = self.r32(pc + 4);
            let op = (w0 >> 16) & 0x3ff;
            let op_sel = (w0 >> 11) & 0xf;
            let d = (w0 & 0xff) as usize;
            let s0_code = (w1 & 0x1ff) as u16;
            let s1_code = ((w1 >> 9) & 0x1ff) as u16;
            let s2_code = ((w1 >> 18) & 0x1ff) as u16;
            let neg = (w1 >> 29) & 0x7;
            let extra = s0_code == 0xff || s1_code == 0xff || s2_code == 0xff;
            let lit = if extra { self.r32(pc + 8) } else { 0 };
            w.pc += if extra { 12 } else { 8 };

            if (0x010..0x050).contains(&op) {
                let mut mask = 0u32;
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v_src(s0_code, lane, lit);
                    let b = w.read_v_src(s1_code, lane, lit);
                    if eval_vcmp(op, a, b) {
                        mask |= 1 << lane;
                    }
                }
                w.write_s(d as u8, mask);
                return;
            }

            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let mut a = w.read_v_src(s0_code, lane, lit);
                let mut b = w.read_v_src(s1_code, lane, lit);
                let mut c = w.read_v_src(s2_code, lane, lit);
                if neg & 1 != 0 {
                    a ^= 0x8000_0000;
                }
                if neg & 2 != 0 {
                    b ^= 0x8000_0000;
                }
                if neg & 4 != 0 {
                    c ^= 0x8000_0000;
                }
                let out = match op {
                    0x100..=0x13f => {
                        let c_bit = if op == 0x101 { (c >> lane) & 1 != 0 } else { false };
                        exec_vop2(op & 0x3f, a, b, c_bit)
                    }
                    0x18b => {
                        let bits = if op_sel & 1 != 0 { (a >> 16) as u16 } else { (a & 0xffff) as u16 };
                        half_bits_to_f32(bits).to_bits()
                    }
                    0x210 => {
                        let off = b & 31;
                        let width = c & 31;
                        if width == 0 { 0 } else { (a >> off) & ((1u32 << width) - 1) }
                    }
                    0x211 => {
                        let off = b & 31;
                        let width = c & 31;
                        if width == 0 {
                            0
                        } else if width >= 32 {
                            (a as i32).wrapping_shr(off) as u32
                        } else {
                            let val = a.wrapping_shr(off);
                            let sh = 32 - width;
                            (((val as i32).wrapping_shl(sh)).wrapping_shr(sh)) as u32
                        }
                    }
                    0x213 => f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(c)).to_bits(),
                    0x255 => a.wrapping_add(b).wrapping_add(c),
                    0x31e => a.count_ones().wrapping_add(b),
                    0x31f => {
                        let lo_mask = if lane == 0 { 0 } else { (1u32 << lane) - 1 };
                        (a & lo_mask).count_ones() + b
                    }
                    0x32c => a.wrapping_mul(b),
                    0x32d => ((a as u64 * b as u64) >> 32) as u32,
                    _ => panic!("unknown VOP3 {op:#x}"),
                };
                assert!(d < w.max_vgprs, "VGPR v{d} exceeds RSRC1 count {}", w.max_vgprs);
                w.v[lane][d] = out;
            }
            return;
        }
        // GLOBAL: 0b110111 (bits 31..26)
        if (w0 >> 26) == 0b110111 {
            let w1 = self.r32(pc + 4);
            w.pc += 8;
            let op = (w0 >> 18) & 0xff;
            let off_raw = (w0 & 0x1fff) as i32;
            let off = ((off_raw << 19) >> 19) as i64;
            let vaddr_r = (w1 & 0xff) as usize;
            let vdata_r = ((w1 >> 8) & 0xff) as usize;
            let saddr_r = ((w1 >> 16) & 0x7f) as usize;
            let vdst_r = ((w1 >> 24) & 0xff) as usize;
            let sbase = if saddr_r == 0x7c {
                0
            } else {
                w.s[saddr_r] as u64 | ((w.s[saddr_r + 1] as u64) << 32)
            };
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let addr = if saddr_r == 0x7c {
                    let lo = w.v[lane][vaddr_r] as u64;
                    let hi = w.v[lane][vaddr_r + 1] as u64;
                    (lo | (hi << 32)).wrapping_add(off as u64)
                } else {
                    sbase.wrapping_add(w.v[lane][vaddr_r] as u64).wrapping_add(off as u64)
                };
                match op {
                    0x14 => w.v[lane][vdst_r] = self.r32(addr),
                    0x15 => {
                        w.v[lane][vdst_r] = self.r32(addr);
                        w.v[lane][vdst_r + 1] = self.r32(addr + 4);
                    }
                    0x17 => {
                        for k in 0..4 {
                            w.v[lane][vdst_r + k] = self.r32(addr + k as u64 * 4);
                        }
                    }
                    0x1a => self.w32(addr, w.v[lane][vdata_r]),
                    0x1b => {
                        self.w32(addr, w.v[lane][vdata_r]);
                        self.w32(addr + 4, w.v[lane][vdata_r + 1]);
                    }
                    0x1d => {
                        for k in 0..4 {
                            self.w32(addr + k as u64 * 4, w.v[lane][vdata_r + k]);
                        }
                    }
                    0x33 | 0x34 | 0x35 | 0x38 | 0x39 | 0x3a | 0x3b | 0x3c | 0x3d | 0x3e => {
                        let old = self.r32(addr);
                        let src = w.v[lane][vdata_r];
                        let next = match op {
                            0x33 => src,
                            0x34 => {
                                let cmp = w.v[lane][vdata_r + 1];
                                if old == cmp { src } else { old }
                            }
                            0x35 => old.wrapping_add(src),
                            0x38 => ((old as i32).min(src as i32)) as u32,
                            0x39 => old.min(src),
                            0x3a => ((old as i32).max(src as i32)) as u32,
                            0x3b => old.max(src),
                            0x3c => old & src,
                            0x3d => old | src,
                            _ => old ^ src,
                        };
                        self.w32(addr, next);
                        if (w0 >> 14) & 1 != 0 {
                            w.v[lane][vdst_r] = old;
                        }
                    }
                    _ => panic!("unknown GLOBAL op {op:#x}"),
                }
            }
            return;
        }
        // DS: 0b110110 (bits 31..26)
        if (w0 >> 26) == 0b110110 {
            let w1 = self.r32(pc + 4);
            w.pc += 8;
            let op = (w0 >> 18) & 0xff;
            let off = (w0 & 0xffff) as usize;
            let addr_r = (w1 & 0xff) as usize;
            let data_r = ((w1 >> 8) & 0xff) as usize;
            let vdst_r = ((w1 >> 24) & 0xff) as usize;
            match op {
                0x36 => {
                    for lane in 0..32usize {
                        if (w.exec >> lane) & 1 == 0 {
                            continue;
                        }
                        let a = w.v[lane][addr_r] as usize + off;
                        w.v[lane][vdst_r] = u32::from_le_bytes(lds[a..a + 4].try_into().unwrap());
                    }
                }
                0x0d => {
                    for lane in 0..32usize {
                        if (w.exec >> lane) & 1 == 0 {
                            continue;
                        }
                        let a = w.v[lane][addr_r] as usize + off;
                        lds[a..a + 4].copy_from_slice(&w.v[lane][data_r].to_le_bytes());
                    }
                }
                0x35 => {
                    // ds_swizzle_b32: QUAD_PERM (bit 15 == 1) or BITMASK_PERM (bit 15 == 0)
                    let mut tmp = [0u32; 32];
                    if off & 0x8000 != 0 {
                        for lane in 0..32usize {
                            let sel = (off >> ((lane & 3) * 2)) & 3;
                            let src_lane = (lane & !3) | sel;
                            tmp[lane] = if (w.exec >> src_lane) & 1 != 0 {
                                w.v[src_lane][addr_r]
                            } else {
                                0
                            };
                        }
                    } else {
                        let and_m = off & 0x1f;
                        let or_m = (off >> 5) & 0x1f;
                        let xor_m = (off >> 10) & 0x1f;
                        for lane in 0..32usize {
                            let src_lane = ((lane & and_m) | or_m) ^ xor_m;
                            tmp[lane] = if (w.exec >> src_lane) & 1 != 0 {
                                w.v[src_lane][addr_r]
                            } else {
                                0
                            };
                        }
                    }
                    for lane in 0..32usize {
                        if (w.exec >> lane) & 1 != 0 {
                            w.v[lane][vdst_r] = tmp[lane];
                        }
                    }
                }
                0x20 | 0x25 | 0x26 | 0x27 | 0x28 | 0x29 | 0x2a | 0x2b | 0x2d | 0x30 => {
                    let vdata2_r = ((w1 >> 16) & 0xff) as usize;
                    for lane in 0..32usize {
                        if (w.exec >> lane) & 1 == 0 {
                            continue;
                        }
                        let a = w.v[lane][addr_r] as usize + off;
                        let old = u32::from_le_bytes(lds[a..a + 4].try_into().unwrap());
                        let src = w.v[lane][data_r];
                        let next = match op {
                            0x20 => old.wrapping_add(src),
                            0x25 => ((old as i32).min(src as i32)) as u32,
                            0x26 => ((old as i32).max(src as i32)) as u32,
                            0x27 => old.min(src),
                            0x28 => old.max(src),
                            0x29 => old & src,
                            0x2a => old | src,
                            0x2b => old ^ src,
                            0x2d => src,
                            _ => if old == src { w.v[lane][vdata2_r] } else { old },
                        };
                        lds[a..a + 4].copy_from_slice(&next.to_le_bytes());
                        w.v[lane][vdst_r] = old;
                    }
                }
                _ => panic!("unknown DS op {op:#x}"),
            }
            return;
        }
        // LDS_PARAM_LOAD: 0b11001110 (bits 31..24) - check before VOP3P
        if (w0 >> 24) == 0b11001110 {
            w.pc += 4;
            let attr = ((w0 >> 10) & 0x3f) as usize;
            let chan = ((w0 >> 8) & 3) as usize;
            let d = (w0 & 0xff) as usize;
            let off = attr * 16 + chan * 4;
            let val = if off + 4 <= lds.len() {
                u32::from_le_bytes(lds[off..off + 4].try_into().unwrap())
            } else {
                0
            };
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 != 0 {
                    w.v[lane][d] = val;
                }
            }
            return;
        }
        // VINTERP: 0b11001101 (bits 31..24) - check before VOP3P
        if (w0 >> 24) == 0b11001101 {
            let w1 = self.r32(pc + 4);
            w.pc += 8;
            let op = (w0 >> 16) & 0x7f;
            let d = (w0 & 0xff) as usize;
            let s0_code = (w1 & 0x1ff) as u16;
            let s1_code = ((w1 >> 9) & 0x1ff) as u16;
            let s2_code = ((w1 >> 18) & 0x1ff) as u16;
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let val = match op {
                    0x00 => w.read_v_src(s1_code, lane, 0),
                    0x01 => w.read_v_src(s2_code, lane, 0),
                    _ => {
                        let _ = s0_code;
                        0
                    }
                };
                w.v[lane][d] = val;
            }
            return;
        }
        // VOP3P: 0b110011 (bits 31..26) - v_dot4_*
        if (w0 >> 26) == 0b110011 {
            let w1 = self.r32(pc + 4);
            let op = (w0 >> 16) & 0x7f;
            let d = (w0 & 0xff) as usize;
            let s0_code = (w1 & 0x1ff) as u16;
            let s1_code = ((w1 >> 9) & 0x1ff) as u16;
            let s2_code = ((w1 >> 18) & 0x1ff) as u16;
            let neg = (w1 >> 29) & 0x7;
            let extra = s0_code == 0xff || s1_code == 0xff || s2_code == 0xff;
            let lit = if extra { self.r32(pc + 8) } else { 0 };
            w.pc += if extra { 12 } else { 8 };
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                let a = w.read_v_src(s0_code, lane, lit);
                let b = w.read_v_src(s1_code, lane, lit);
                let c = w.read_v_src(s2_code, lane, lit);
                let out = match op {
                    0x16 => {
                        let mut sum = c as i32;
                        for k in 0..4 {
                            let ba = ((a >> (k * 8)) & 0xff) as u8 as i8 as i32;
                            let bb = if neg == 3 {
                                ((b >> (k * 8)) & 0xff) as u8 as i8 as i32
                            } else {
                                ((b >> (k * 8)) & 0xff) as i32
                            };
                            sum = sum.wrapping_add(ba * bb);
                        }
                        sum as u32
                    }
                    0x17 => {
                        let mut sum = c;
                        for k in 0..4 {
                            let ba = (a >> (k * 8)) & 0xff;
                            let bb = (b >> (k * 8)) & 0xff;
                            sum = sum.wrapping_add(ba * bb);
                        }
                        sum
                    }
                    _ => panic!("unknown VOP3P op {op:#x}"),
                };
                w.v[lane][d] = out;
            }
            return;
        }
        // EXP: 0b111110 (bits 31..26)
        if (w0 >> 26) == 0b111110 {
            let w1 = self.r32(pc + 4);
            w.pc += 8;
            let en = (w0 & 0xf) as u8;
            let target = ((w0 >> 4) & 0x3f) as u8;
            let mut vals = [[0u32; 4]; 32];
            for lane in 0..32usize {
                if (w.exec >> lane) & 1 == 0 {
                    continue;
                }
                for c in 0..4 {
                    if (en >> c) & 1 != 0 {
                        let r = ((w1 >> (c * 8)) & 0xff) as usize;
                        vals[lane][c] = w.v[lane][r];
                    }
                }
            }
            w.exports.push((target, en, vals));
            return;
        }
        panic!("unknown gfx1151 instruction {w0:#010x} at {pc:#x}");
    }
}

struct Wave {
    s: [u32; 106],
    v: [[u32; 256]; 32],
    exec: u32,
    vcc: u32,
    scc: bool,
    pc: u64,
    at_barrier: bool,
    done: bool,
    max_vgprs: usize,
    exports: Vec<(u8, u8, [[u32; 4]; 32])>,
}

impl Wave {
    fn read_s_src(&self, code: u16, lit: u32) -> (u32, bool) {
        match code {
            0..=105 => (self.s[code as usize], false),
            106 => (self.vcc, false),
            124 => (0, false),
            126 => (self.exec, false),
            128..=192 => ((code - 128) as u32, false),
            193..=208 => ((192 - code as i32) as u32, false),
            240 => (0x3f00_0000, false),
            241 => (0xbf00_0000, false),
            242 => (0x3f80_0000, false),
            243 => (0xbf80_0000, false),
            244 => (0x4000_0000, false),
            245 => (0xc000_0000, false),
            246 => (0x4080_0000, false),
            247 => (0xc080_0000, false),
            248 => (0x3e22_f983, false),
            255 => (lit, true),
            _ => panic!("unsupported scalar src {code}"),
        }
    }

    fn write_s(&mut self, dst: u8, val: u32) {
        match dst {
            0..=105 => self.s[dst as usize] = val,
            106 => self.vcc = val,
            124 => {}
            126 => self.exec = val,
            _ => panic!("unsupported scalar dst {dst}"),
        }
    }

    fn read_v_src(&self, code: u16, lane: usize, lit: u32) -> u32 {
        if code >= 256 {
            self.v[lane][(code - 256) as usize]
        } else {
            self.read_s_src(code, lit).0
        }
    }
}

fn exec_vop2(op: u32, a: u32, b: u32, c_bit: bool) -> u32 {
    match op {
        0x01 => if c_bit { b } else { a },
        0x03 => (f32::from_bits(a) + f32::from_bits(b)).to_bits(),
        0x04 => (f32::from_bits(a) - f32::from_bits(b)).to_bits(),
        0x05 => (f32::from_bits(b) - f32::from_bits(a)).to_bits(),
        0x08 => (f32::from_bits(a) * f32::from_bits(b)).to_bits(),
        0x0f => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            if fa.is_nan() { fb } else if fb.is_nan() { fa } else { fa.min(fb) }.to_bits()
        }
        0x10 => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            if fa.is_nan() { fb } else if fb.is_nan() { fa } else { fa.max(fb) }.to_bits()
        }
        0x18 => b.wrapping_shl(a & 31),
        0x19 => b.wrapping_shr(a & 31),
        0x1a => ((b as i32).wrapping_shr(a & 31)) as u32,
        0x1b => a & b,
        0x1c => a | b,
        0x1d => a ^ b,
        0x25 => a.wrapping_add(b),
        0x26 => a.wrapping_sub(b),
        0x27 => b.wrapping_sub(a),
        _ => panic!("unknown VOP2 op {op:#x}"),
    }
}

fn eval_vcmp(op: u32, a: u32, b: u32) -> bool {
    match op {
        0x10..=0x17 => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            if fa.is_nan() || fb.is_nan() {
                return false;
            }
            match op & 0xf {
                1 => fa < fb,
                2 => fa == fb,
                3 => fa <= fb,
                4 => fa > fb,
                5 => fa != fb,
                6 => fa >= fb,
                7 => true,
                _ => false,
            }
        }
        0x1d => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            fa.is_nan() || fb.is_nan() || fa != fb
        }
        0x18 => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            fa.is_nan() || fb.is_nan()
        }
        0x40..=0x47 => {
            let (ia, ib) = (a as i32, b as i32);
            match op & 0x7 {
                1 => ia < ib,
                2 => ia == ib,
                3 => ia <= ib,
                4 => ia > ib,
                5 => ia != ib,
                6 => ia >= ib,
                _ => false,
            }
        }
        0x48..=0x4f => match op & 0x7 {
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => a > b,
            5 => a != b,
            6 => a >= b,
            _ => false,
        },
        _ => panic!("unknown VCmp op {op:#x}"),
    }
}

fn half_bits_to_f32(h: u16) -> f32 {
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

impl ComputeChannel for RadeonSim {
    fn write_ring(&mut self, idx: u32, word: u32) {
        self.ring[idx as usize] = word;
    }

    fn read_rptr(&mut self) -> Result<u32, sex_satin::radeon::ring::Error> {
        Ok(self.rptr)
    }

    fn write_wptr(&mut self, wptr: u64) {
        self.wptr = wptr;
    }

    fn doorbell(&mut self, wptr: u64) {
        assert_eq!(wptr, self.wptr);
        let mut stream = Vec::new();
        let r = self.rptr as u64;
        let target = wptr;
        // `rptr` tracks ring wrap position; collect words from `(wptr_prev..wptr)`.
        let mut cur = if wptr >= RING_DWORDS as u64 && (r as u64) > (wptr % RING_DWORDS as u64) {
            wptr - ((wptr % RING_DWORDS as u64) + RING_DWORDS as u64 - r)
        } else {
            wptr - ((wptr % RING_DWORDS as u64) - r)
        };
        while cur < target {
            stream.push(self.ring[(cur % RING_DWORDS as u64) as usize]);
            cur += 1;
        }
        self.rptr = (wptr % RING_DWORDS as u64) as u32;
        self.run_pm4(&stream);
    }

    fn barrier(&mut self) {}
}

struct Ctx {
    gpu: RadeonSim,
    heap: Heap,
    ring: ComputeRing,
    timeline: Timeline64,
}

impl Ctx {
    fn new() -> Self {
        Self {
            gpu: RadeonSim::new(),
            heap: Heap::new(Kind::VramMapped, VA + 0x2_0000, (SIZE - 0x2_0000) as u64),
            ring: ComputeRing::new(RING_DWORDS).unwrap(),
            timeline: Timeline64::new(VA + 0x1000),
        }
    }

    fn buffer_u32(&mut self, data: &[u32]) -> u64 {
        let va = self.heap.alloc((data.len() * 4).max(4) as u64, 256).unwrap();
        for (i, &w) in data.iter().enumerate() {
            self.gpu.w32(va + i as u64 * 4, w);
        }
        va
    }

    fn read_u32(&self, va: u64, n: usize) -> Vec<u32> {
        (0..n).map(|i| self.gpu.r32(va + i as u64 * 4)).collect()
    }

    fn run(&mut self, k: &RadeonKernel, root: &mut Root, groups: [u32; 3]) {
        let prog_va = self.heap.alloc(k.bytes.len() as u64, 256).unwrap();
        let root_va = self.heap.alloc(sex_bobbin::abi::ROOT_SIZE as u64, 256).unwrap();
        let ib_va = self.heap.alloc(64 * 1024, 256).unwrap();

        let mut ib_words = vec![0u32; 16384];
        let mut ib = Pm4Buf::new(&mut ib_words);
        dispatch::upload_program(&mut ib, prog_va, k).unwrap();
        let seq = self.timeline.advance();
        dispatch::record(
            &mut ib,
            reg::GC_SEG0_DEFAULT,
            k,
            root,
            Slots { program: prog_va, root: root_va },
            groups,
            Some((self.timeline.address, seq)),
        )
        .unwrap();
        let n = ib.len();
        for (i, &w) in ib.words().iter().enumerate() {
            self.gpu.w32(ib_va + i as u64 * 4, w);
        }
        let _ = RING_VA;
        self.ring
            .submit_ib(&mut self.gpu, ib_va, n as u32, 0, None)
            .unwrap();
        assert!(Timeline64::reached(self.gpu.r64(self.timeline.address), seq));
    }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn assert_close(name: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len());
    for i in 0..got.len() {
        let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
        let err = (g - w).abs() / w.abs().max(1e-3);
        assert!(err <= 1e-5, "{name}[{i}]: {g} vs {w} (rel {err:e})");
    }
}

#[test]
fn vector_add_saxpy_and_int_mix_on_radeon_sim() {
    let mut cx = Ctx::new();
    let k = compile_gfx1151(&samples::vector_add()).unwrap();
    let n = 130u32;
    let a: Vec<u32> = (0..n).map(|i| (i as f32 * 1.25).to_bits()).collect();
    let b: Vec<u32> = (0..n).map(|i| (i as f32 * -0.5 + 3.0).to_bits()).collect();
    let va = cx.buffer_u32(&a);
    let vb = cx.buffer_u32(&b);
    let vc = cx.buffer_u32(&vec![0; n as usize]);
    let mut root = Root::default();
    root.set_buffer(0, va, n * 4).unwrap();
    root.set_buffer(1, vb, n * 4).unwrap();
    root.set_buffer(2, vc, n * 4).unwrap();
    root.set_push(0, &[n]).unwrap();
    cx.run(&k, &mut root, [n.div_ceil(64), 1, 1]);
    let got = cx.read_u32(vc, n as usize);
    for i in 0..n as usize {
        let want = f32::from_bits(a[i]) + f32::from_bits(b[i]);
        assert_eq!(got[i], want.to_bits(), "vector_add[{i}]");
    }

    let ks = compile_gfx1151(&samples::saxpy()).unwrap();
    let alpha = 2.5f32;
    let x: Vec<u32> = (0..n).map(|i| (i as f32).to_bits()).collect();
    let y: Vec<u32> = (0..n).map(|i| (10.0 - i as f32).to_bits()).collect();
    let vx = cx.buffer_u32(&x);
    let vy = cx.buffer_u32(&y);
    let mut root = Root::default();
    root.set_buffer(0, vx, n * 4).unwrap();
    root.set_buffer(1, vy, n * 4).unwrap();
    root.set_push(0, &[n, alpha.to_bits()]).unwrap();
    cx.run(&ks, &mut root, [n.div_ceil(128), 1, 1]);
    let got_y = cx.read_u32(vy, n as usize);
    for i in 0..n as usize {
        let want = alpha.mul_add(f32::from_bits(x[i]), f32::from_bits(y[i]));
        assert_eq!(got_y[i], want.to_bits(), "saxpy[{i}]");
    }

    let ki = compile_gfx1151(&samples::int_mix()).unwrap();
    let xi: Vec<u32> = (0..32).map(|i| i * 0x1234 + 7).collect();
    let vxi = cx.buffer_u32(&xi);
    let voi = cx.buffer_u32(&[0; 32]);
    let mut root = Root::default();
    root.set_buffer(0, vxi, 128).unwrap();
    root.set_buffer(1, voi, 128).unwrap();
    cx.run(&ki, &mut root, [1, 1, 1]);
    let got_i = cx.read_u32(voi, 32);
    for (i, &v) in xi.iter().enumerate() {
        let want = (((v << 3) ^ (v >> 1)) & 0xff) | (v.wrapping_mul(7).wrapping_sub(5));
        assert_eq!(got_i[i], want, "int_mix[{i}]");
    }
}

#[test]
fn udiv_umod_on_radeon_sim() {
    let k = compile_gfx1151(&samples::udiv_umod()).unwrap();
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
    cx.run(&k, &mut root, [1, 1, 1]);
    let o = cx.read_u32(vo, 128);
    for (i, (a, b)) in pairs.iter().enumerate() {
        assert_eq!(o[i], a / b, "{a:#x} / {b:#x}");
        assert_eq!(o[i + 64], a % b, "{a:#x} % {b:#x}");
    }
}

#[test]
fn multidimensional_ids_and_shared_barrier_on_radeon_sim() {
    // Custom shader using 3D LocalInvocationID, 3D WorkgroupID, NumWorkgroups,
    // shared memory, and OpControlBarrier.
    let mut b = spirv::Builder::new();
    let main = b.id();
    let lid = b.id();
    let wid = b.id();
    let nwg = b.id();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![spirv::EXEC_MODEL_GL_COMPUTE, main];
    ep.extend(spirv::string_words("main"));
    ep.extend([lid, wid, nwg]);
    b.head(op::ENTRY_POINT, &ep);
    b.head(op::EXECUTION_MODE, &[main, spirv::EXEC_MODE_LOCAL_SIZE, 4, 2, 2]);
    b.deco(op::DECORATE, &[lid, deco::BUILT_IN, builtin::LOCAL_INVOCATION_ID]);
    b.deco(op::DECORATE, &[wid, deco::BUILT_IN, builtin::WORKGROUP_ID]);
    b.deco(op::DECORATE, &[nwg, deco::BUILT_IN, builtin::NUM_WORKGROUPS]);

    let void = b.ty(op::TYPE_VOID, &[]);
    let fnty = b.ty(op::TYPE_FUNCTION, &[void]);
    let uint = b.ty(op::TYPE_INT, &[32, 0]);
    let v3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
    let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, v3]);
    let ptr_in_u = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
    b.global(op::VARIABLE, &[ptr_in_v3, lid, storage::INPUT]);
    b.global(op::VARIABLE, &[ptr_in_v3, wid, storage::INPUT]);
    b.global(op::VARIABLE, &[ptr_in_v3, nwg, storage::INPUT]);

    let k16 = b.constant(uint, 16);
    let arr16 = b.ty(op::TYPE_ARRAY, &[uint, k16]);
    let ptr_wg_arr = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, arr16]);
    let ptr_wg_u = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, uint]);
    let sh = b.id();
    b.global(op::VARIABLE, &[ptr_wg_arr, sh, storage::WORKGROUP]);

    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_sb_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, uint]);
    let out = b.id();
    b.global(op::VARIABLE, &[ptr_sb_st, out, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[out, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[out, deco::BINDING, 0]);

    let c0 = b.constant(uint, 0);
    let c1 = b.constant(uint, 1);
    let c2 = b.constant(uint, 2);
    let c4 = b.constant(uint, 4);
    let c8 = b.constant(uint, 8);
    let c15 = b.constant(uint, 15);
    let scope_wg = b.constant(uint, 2);
    let sem_acq_rel = b.constant(uint, 0x108);

    b.code(op::FUNCTION, &[void, main, 0, fnty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);

    let comp = |b: &mut spirv::Builder, var: u32, idx: u32| -> u32 {
        let p = b.val(op::ACCESS_CHAIN, ptr_in_u, &[var, idx]);
        b.val(op::LOAD, uint, &[p])
    };
    let lx = comp(&mut b, lid, c0);
    let ly = comp(&mut b, lid, c1);
    let lz = comp(&mut b, lid, c2);
    let wx = comp(&mut b, wid, c0);
    let wy = comp(&mut b, wid, c1);
    let nwx = comp(&mut b, nwg, c0);

    // flat_local = lx + ly * 4 + lz * 8
    let ly4 = b.val(op::I_MUL, uint, &[ly, c4]);
    let lz8 = b.val(op::I_MUL, uint, &[lz, c8]);
    let lxy = b.val(op::I_ADD, uint, &[lx, ly4]);
    let lflat = b.val(op::I_ADD, uint, &[lxy, lz8]);

    let p_sh_w = b.val(op::ACCESS_CHAIN, ptr_wg_u, &[sh, lflat]);
    let tag = b.val(op::I_ADD, uint, &[lflat, wx]);
    b.code(op::STORE, &[p_sh_w, tag]);
    b.code(op::CONTROL_BARRIER, &[scope_wg, scope_wg, sem_acq_rel]);

    let rev = b.val(op::I_SUB, uint, &[c15, lflat]);
    let p_sh_r = b.val(op::ACCESS_CHAIN, ptr_wg_u, &[sh, rev]);
    let loaded = b.val(op::LOAD, uint, &[p_sh_r]);

    let g_off = b.val(op::I_MUL, uint, &[wy, nwx]);
    let w_flat = b.val(op::I_ADD, uint, &[g_off, wx]);
    let w16 = b.val(op::I_MUL, uint, &[w_flat, k16]);
    let idx = b.val(op::I_ADD, uint, &[w16, lflat]);
    let p_out = b.val(op::ACCESS_CHAIN, ptr_sb_u, &[out, c0, idx]);
    b.code(op::STORE, &[p_out, loaded]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let spv = b.finish();
    let k = compile_gfx1151(&spv).unwrap();
    assert_eq!(k.tidig_comp_cnt, 2);
    assert_eq!(k.tgid_mask, 0b011);
    assert_eq!(k.shared_bytes, 64);
    assert_eq!(k.barriers, 1);

    let mut cx = Ctx::new();
    let groups = [3u32, 2, 1];
    let total = (groups[0] * groups[1] * 16) as usize;
    let out_va = cx.buffer_u32(&vec![0; total]);
    let mut root = Root::default();
    root.set_buffer(0, out_va, total as u32 * 4).unwrap();
    cx.run(&k, &mut root, groups);
    let got = cx.read_u32(out_va, total);
    for wy in 0..groups[1] {
        for wx in 0..groups[0] {
            let w_flat = wy * groups[0] + wx;
            for l in 0..16u32 {
                let want = (15 - l) + wx;
                assert_eq!(got[(w_flat * 16 + l) as usize], want, "wg=({wx},{wy}) lane={l}");
            }
        }
    }
}

#[test]
fn zebra_kernels_execute_end_to_end_on_radeon_sim() {
    // 1. dequant_q4k
    let kd = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("zebra/dequant_q4k.spv")).unwrap()).unwrap();
    let input = include_bytes!("zebra/dequant_q4k.in.bin");
    let want_d = words(include_bytes!("zebra/dequant_q4k.out.bin"));
    let mut cx = Ctx::new();
    let src = cx.buffer_u32(&words(input));
    let dst = cx.buffer_u32(&vec![0; want_d.len()]);
    let mut root = Root::default();
    root.set_buffer(0, src, input.len() as u32).unwrap();
    root.set_buffer(1, dst, want_d.len() as u32 * 4).unwrap();
    root.set_push(0, &[want_d.len() as u32]).unwrap();
    cx.run(&kd, &mut root, [(want_d.len() as u32).div_ceil(kd.local_size[0]), 1, 1]);
    assert_eq!(cx.read_u32(dst, want_d.len()), want_d);

    // 2. rope (both modes)
    let kr = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("zebra/rope.spv")).unwrap()).unwrap();
    let x = words(include_bytes!("zebra/rope.x.in.bin"));
    let freq = words(include_bytes!("zebra/rope.freq.bin"));
    let (heads, head_dim, rot, pos) = (4u32, 64u32, 64u32, 37u32);
    for (mode, want) in [
        (0u32, words(include_bytes!("zebra/rope.mode0.out.bin"))),
        (1, words(include_bytes!("zebra/rope.mode1.out.bin"))),
    ] {
        let mut cx = Ctx::new();
        let vx = cx.buffer_u32(&x);
        let vf = cx.buffer_u32(&freq);
        let mut root = Root::default();
        root.set_buffer(0, vx, x.len() as u32 * 4).unwrap();
        root.set_buffer(1, vf, freq.len() as u32 * 4).unwrap();
        root.set_push(0, &[heads, head_dim, rot, pos, mode]).unwrap();
        cx.run(&kr, &mut root, [(heads * rot / 2).div_ceil(kr.local_size[0]), 1, 1]);
        let got = cx.read_u32(vx, x.len());
        for i in 0..x.len() {
            let (g, w) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
            assert!((g - w).abs() <= 1e-5, "rope mode {mode} x[{i}]: {g} vs {w}");
        }
    }

    // 3. rms_norm
    let krms = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("zebra/rms_norm.spv")).unwrap()).unwrap();
    let x = words(include_bytes!("zebra/rms_norm.x.in.bin"));
    let w = words(include_bytes!("zebra/rms_norm.w.in.bin"));
    let want_rms = words(include_bytes!("zebra/rms_norm.out.bin"));
    let mut cx = Ctx::new();
    let (vx, vw, vy) = (cx.buffer_u32(&x), cx.buffer_u32(&w), cx.buffer_u32(&vec![0; x.len()]));
    let mut root = Root::default();
    root.set_buffer(0, vx, x.len() as u32 * 4).unwrap();
    root.set_buffer(1, vw, w.len() as u32 * 4).unwrap();
    root.set_buffer(2, vy, x.len() as u32 * 4).unwrap();
    root.set_push(0, &[1000, 1e-5f32.to_bits()]).unwrap();
    cx.run(&krms, &mut root, [2, 1, 1]);
    assert_close("rms_norm", &cx.read_u32(vy, x.len()), &want_rms);

    // 4. softmax
    let ks = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("zebra/softmax.spv")).unwrap()).unwrap();
    let s = words(include_bytes!("zebra/softmax.in.bin"));
    let want_s = words(include_bytes!("zebra/softmax.out.bin"));
    let mut cx = Ctx::new();
    let vs = cx.buffer_u32(&s);
    let mut root = Root::default();
    root.set_buffer(0, vs, s.len() as u32 * 4).unwrap();
    root.set_push(0, &[700, 768]).unwrap();
    cx.run(&ks, &mut root, [3, 1, 1]);
    let got_s = cx.read_u32(vs, s.len());
    for row in 0..3 {
        assert_eq!(&got_s[row * 768 + 700..row * 768 + 768], &s[row * 768 + 700..row * 768 + 768]);
    }
    assert_close("softmax", &got_s, &want_s);

    // 5. matvec_q4k (32x4 workgroup + ds_swizzle_b32 butterfly subgroupAdd)
    let km = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("zebra/matvec_q4k.spv")).unwrap()).unwrap();
    let w = words(include_bytes!("zebra/matvec_q4k.w.in.bin"));
    let x = words(include_bytes!("zebra/matvec_q4k.x.in.bin"));
    let want_m = words(include_bytes!("zebra/matvec_q4k.out.bin"));
    let mut cx = Ctx::new();
    let (vw, vx, vo) = (cx.buffer_u32(&w), cx.buffer_u32(&x), cx.buffer_u32(&[0; 8]));
    let mut root = Root::default();
    root.set_buffer(0, vw, w.len() as u32 * 4).unwrap();
    root.set_buffer(1, vx, x.len() as u32 * 4).unwrap();
    root.set_buffer(2, vo, 24).unwrap();
    root.set_push(0, &[512, 6]).unwrap();
    cx.run(&km, &mut root, [2, 1, 1]);
    let got_m = cx.read_u32(vo, 8);
    assert_close("matvec_q4k", &got_m[..6], &want_m);
    assert_eq!(&got_m[6..], &[0, 0]);
}

#[test]
fn regress_pred_copy_and_unroll_execute_on_radeon_sim() {
    let k1 = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("regress/pred_copy_in_loop.spv")).unwrap()).unwrap();
    let mut cx = Ctx::new();
    let o = cx.buffer_u32(&[0u32; 32 * 4]);
    let mut root = Root::default();
    root.set_buffer(0, o, 32 * 4 * 4).unwrap();
    cx.run(&k1, &mut root, [1, 1, 1]);
    let got = cx.read_u32(o, 32 * 4);
    for g in 0..32u32 {
        assert_eq!(got[g as usize], 10 + g);
        for i in 0..3u32 {
            assert_eq!(got[(32 + g * 3 + i) as usize], i + 10 + g);
        }
    }

    let k2 = compile_gfx1151(&spirv::words_from_bytes(include_bytes!("regress/unroll_fold_fuse.spv")).unwrap()).unwrap();
    let xs: Vec<f32> = (0..128)
        .map(|i| (i % 7) as f32 - 3.0)
        .chain([1.0 + 1.0 / 4096.0, 1.0 + 1.0 / 4096.0, -1.0])
        .collect();
    let halves = [0x3c00u16, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x03ff, 0x7bff, 0x7e00];
    let hs: Vec<u32> = (0..32)
        .map(|g| halves[g % 8] as u32 | ((halves[(g + 3) % 8] as u32) << 16))
        .collect();
    let xb = cx.buffer_u32(&xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let hb = cx.buffer_u32(&hs);
    let o2 = cx.buffer_u32(&[0u32; 32 * 7]);
    let mut root2 = Root::default();
    root2.set_buffer(0, xb, xs.len() as u32 * 4).unwrap();
    root2.set_buffer(1, hb, 32 * 4).unwrap();
    root2.set_buffer(2, o2, 32 * 7 * 4).unwrap();
    cx.run(&k2, &mut root2, [1, 1, 1]);
    let got2 = cx.read_u32(o2, 32 * 7);
    let p = xs[128] * xs[129] + xs[130];
    for g in 0..32usize {
        let s: f32 = (0..4).map(|k| xs[g * 4 + k] * (k + 1) as f32).sum();
        let t = (0..4).rev().fold(0.0f32, |t, k| t * 2.0 + xs[g * 4 + k]);
        let u: f32 = (0..12).map(|k| xs[(g + k) & 127]).sum();
        let want = [
            s,
            t,
            u,
            half_bits_to_f32(halves[g % 8]),
            half_bits_to_f32(halves[(g + 3) % 8]),
            p,
            4.0,
        ];
        for (n, w) in want.iter().enumerate() {
            assert_eq!(got2[g * 7 + n], w.to_bits(), "unroll[{g}][{n}]");
        }
    }
}

#[test]
fn radeon_descriptor_pm4_and_ring_validation() {
    use sex_satin::radeon::descriptor::{self, Launch};
    use sex_satin::radeon::ring;

    let base = Launch {
        program: 0x1000,
        rsrc: [0xe0af_0000, 0x84, 0],
        local_size: [64, 1, 1],
        groups: [1, 1, 1],
        shared_bytes: 0,
        root: 0x2000,
        wave32: true,
    };
    assert_eq!(descriptor::build(&Launch { program: 0x1080, ..base }).err(), Some(descriptor::Error::Align("program")));
    assert_eq!(descriptor::build(&Launch { root: 0x2008, ..base }).err(), Some(descriptor::Error::Align("root table")));
    assert_eq!(descriptor::build(&Launch { shared_bytes: 65537, ..base }).err(), Some(descriptor::Error::Overflow("LDS_SIZE")));
    assert_eq!(descriptor::build(&Launch { local_size: [32, 32, 2], ..base }).err(), Some(descriptor::Error::Overflow("COMPUTE_NUM_THREAD")));
    assert_eq!(descriptor::build(&Launch { groups: [0, 1, 1], ..base }).err(), Some(descriptor::Error::Overflow("DISPATCH_DIRECT")));

    let mut small = [0u32; 2];
    let mut pb = Pm4Buf::new(&mut small);
    assert_eq!(pb.acquire_mem().err(), Some(pm4::Error::Full));

    assert_eq!(ComputeRing::new(128).err(), Some(ring::Error::BadSize));
    assert_eq!(ComputeRing::new(300).err(), Some(ring::Error::BadSize));

    let mut ring = ComputeRing::new(512).unwrap();
    let mut sim = RadeonSim::new();
    // Submit twice to test 256-dword ring wraparound across 512 dwords.
    let ib_va = VA + 0x2_0000;
    sim.w32(ib_va, pm4::NOP_FILL);
    ring.submit_ib(&mut sim, ib_va, 1, 0, Some((VA + 0x1000, 1))).unwrap();
    assert_eq!(ring.wptr(), 256);
    assert_eq!(sim.r64(VA + 0x1000), 1);
    ring.submit_ib(&mut sim, ib_va, 1, 0, Some((VA + 0x1000, 2))).unwrap();
    assert_eq!(ring.wptr(), 512);
    assert_eq!(sim.r64(VA + 0x1000), 2);
}

#[test]
fn rdna35_full_coverage_executes_on_radeon_sim() {
    // 1) Switch, SpecConstant*, bit ops, signed div/mod/rem, FMod, IsNan/IsInf, Dot4,
    //    multi-set descriptor, BDA, atomics (global + LDS), and image read/write!
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::CAPABILITY, &[5348]);
    b.head(op::MEMORY_MODEL, &[2, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let i32_ty = b.ty(op::TYPE_INT, &[32, 1]);
    let u64_ty = b.ty(op::TYPE_INT, &[64, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let fvec4 = b.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
    let uvec2 = b.ty(op::TYPE_VECTOR, &[u32_ty, 2]);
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
    let out_buf = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[out_buf, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[out_buf, deco::BINDING, 0]);
    let set1_buf = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[set1_buf, deco::DESCRIPTOR_SET, 1]);
    b.deco(op::DECORATE, &[set1_buf, deco::BINDING, 0]);
    let ptr_u32 = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u32_ty]);

    let push_st = b.ty(op::TYPE_STRUCT, &[u64_ty]);
    b.deco(op::DECORATE, &[push_st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[push_st, 0, deco::OFFSET, 0]);
    let ptr_push = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, push_st]);
    let push_var = b.var(ptr_push, storage::PUSH_CONSTANT);
    let ptr_push_u64 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, u64_ty]);
    let ptr_bda = b.ty(op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, u32_ty]);
    b.deco(op::DECORATE, &[ptr_bda, deco::ARRAY_STRIDE, 4]);

    let img_ty = b.ty(op::TYPE_IMAGE, &[f32_ty, 1, 0, 0, 0, 2, 4]);
    let ptr_img = b.ty(op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, img_ty]);
    let src_ivar = b.var(ptr_img, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[src_ivar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[src_ivar, deco::BINDING, 0]);
    let dst_ivar = b.var(ptr_img, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[dst_ivar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[dst_ivar, deco::BINDING, 1]);

    let ptr_wg = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, u32_ty]);
    let wg = b.var(ptr_wg, storage::WORKGROUP);

    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[gid, out_buf, set1_buf, push_var, src_ivar, dst_ivar, wg]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);

    let spec_a = b.val(op::SPEC_CONSTANT, u32_ty, &[7]);
    let spec_b = b.val(op::SPEC_CONSTANT, u32_ty, &[3]);
    let spec_sum = b.val(op::SPEC_CONSTANT_OP, u32_ty, &[op::I_ADD as u32, spec_a, spec_b]); // 10
    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c3 = b.constant(u32_ty, 3);
    let c4 = b.constant(u32_ty, 4);
    let c8 = b.constant(u32_ty, 8);
    let c_neg7 = b.constant(i32_ty, (-7i32) as u32);
    let c_pos3 = b.constant(i32_ty, 3);
    let c_bits = b.constant(u32_ty, 0x5555_aa0f);
    let c_rev = b.constant(u32_ty, 0x1234_5678);
    let c_base = b.constant(u32_ty, 0x1111_1111);
    let c_ins = b.constant(u32_ty, 0x0000_00ab);
    let c_dot_a = b.constant(u32_ty, 0x0102_ff04); // bytes: 4, -1, 2, 1
    let c_dot_b = b.constant(u32_ty, 0x0203_0405); // bytes: 5, 4, 3, 2
    let f2 = b.constant(f32_ty, 2.0f32.to_bits());
    let f5_5 = b.constant(f32_ty, (-5.5f32).to_bits());
    let f_nan = b.constant(f32_ty, f32::NAN.to_bits());
    let f_inf = b.constant(f32_ty, f32::NEG_INFINITY.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let lane = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);

    // Global & LDS atomics
    let p_s1 = b.val(op::ACCESS_CHAIN, ptr_u32, &[set1_buf, c0, c0]);
    let _gadd = b.val(op::ATOMIC_I_ADD, u32_ty, &[p_s1, c1, c0, c1]);
    let p_out0 = b.val(op::ACCESS_CHAIN, ptr_u32, &[out_buf, c0, c0]);
    let p_out1 = b.val(op::ACCESS_CHAIN, ptr_u32, &[out_buf, c0, c1]);
    let _gmax = b.val(op::ATOMIC_U_MAX, u32_ty, &[p_out0, c1, c0, lane]);
    let _dsadd = b.val(op::ATOMIC_I_ADD, u32_ty, &[wg, c2, c0, lane]);
    b.code(op::CONTROL_BARRIER, &[c2, c2, c0]);
    let wg_v = b.val(op::LOAD, u32_ty, &[wg]);

    // Switch over (lane & 3)
    let sw_sel = b.val(op::BITWISE_AND, u32_ty, &[lane, c3]);
    let l_c0 = b.id();
    let l_c1 = b.id();
    let l_def = b.id();
    let l_m = b.id();
    b.code(op::SELECTION_MERGE, &[l_m, 0]);
    b.code(op::SWITCH, &[sw_sel, l_def, 0, l_c0, 1, l_c1]);
    b.code(op::LABEL, &[l_c0]);
    let sw_0 = b.constant(u32_ty, 100);
    b.code(op::BRANCH, &[l_m]);
    b.code(op::LABEL, &[l_c1]);
    let sw_1 = b.constant(u32_ty, 200);
    b.code(op::BRANCH, &[l_m]);
    b.code(op::LABEL, &[l_def]);
    let sw_d = b.constant(u32_ty, 300);
    b.code(op::BRANCH, &[l_m]);
    b.code(op::LABEL, &[l_m]);
    let sw_phi = b.val(op::PHI, u32_ty, &[sw_0, l_c0, sw_1, l_c1, sw_d, l_def]);

    // Math/Bit/Dot4/Classify
    let bcnt = b.val(op::BIT_COUNT, u32_ty, &[c_bits]);
    let brev = b.val(op::BIT_REVERSE, u32_ty, &[c_rev]);
    let bins = b.val(op::BIT_FIELD_INSERT, u32_ty, &[c_base, c_ins, c8, c8]);
    let bfes = b.val(op::BIT_FIELD_S_EXTRACT, i32_ty, &[c_dot_a, c8, c8]); // -1
    let sd = b.val(op::S_DIV, i32_ty, &[c_neg7, c_pos3]); // -2
    let sm = b.val(op::S_MOD, i32_ty, &[c_neg7, c_pos3]); // +2
    let sr = b.val(op::S_REM, i32_ty, &[c_neg7, c_pos3]); // -1
    let fm = b.val(op::F_MOD, f32_ty, &[f5_5, f2]); // +0.5
    let fm_u = b.val(op::BITCAST, u32_ty, &[fm]);
    let dot_iu = b.val(op::S_U_DOT, i32_ty, &[c_dot_a, c_dot_b]); // 4*5 + (-1)*4 + 2*3 + 1*2 = 24
    let is_nan = b.val(op::IS_NAN, bool_ty, &[f_nan]);
    let is_inf = b.val(op::IS_INF, bool_ty, &[f_inf]);
    let nan_u = b.val(op::SELECT, u32_ty, &[is_nan, c1, c0]);
    let inf_u = b.val(op::SELECT, u32_ty, &[is_inf, c2, c0]);
    let cls = b.val(op::BITWISE_OR, u32_ty, &[nan_u, inf_u]);

    // Image read + write
    let simg = b.val(op::LOAD, img_ty, &[src_ivar]);
    let dimg = b.val(op::LOAD, img_ty, &[dst_ivar]);
    let uv0 = b.val(op::COMPOSITE_CONSTRUCT, uvec2, &[c0, c0]);
    let uvl = b.val(op::COMPOSITE_CONSTRUCT, uvec2, &[lane, c0]);
    let px = b.val(op::IMAGE_READ, fvec4, &[simg, uv0]);
    b.code(op::IMAGE_WRITE, &[dimg, uvl, px]);

    // BDA PTR_ACCESS_CHAIN store
    let pp = b.val(op::ACCESS_CHAIN, ptr_push_u64, &[push_var, c0]);
    let base_bda = b.val(op::LOAD, u64_ty, &[pp]);
    let p_base = b.val(op::CONVERT_U_TO_PTR, ptr_bda, &[base_bda]);
    let p_lane = b.val(op::PTR_ACCESS_CHAIN, ptr_bda, &[p_base, lane]);
    b.code(op::STORE, &[p_lane, sw_phi]);

    // Write scalars from lane 0
    b.code(op::STORE, &[p_out1, wg_v]);
    let outputs = [spec_sum, bcnt, brev, bins, bfes, sd, sm, sr, fm_u, dot_iu, cls];
    for (idx, val) in outputs.iter().enumerate() {
        let idx_c = b.constant(u32_ty, (2 + idx) as u32);
        let p = b.val(op::ACCESS_CHAIN, ptr_u32, &[out_buf, c0, idx_c]);
        b.code(op::STORE, &[p, *val]);
    }
    let _ = c4;
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);

    let k = compile_gfx1151(&b.finish()).unwrap();
    let mut cx = Ctx::new();
    let out_va = cx.buffer_u32(&[0; 16]);
    let s1_va = cx.buffer_u32(&[0; 4]);
    let set1_tbl = cx.buffer_u32(&[s1_va as u32, (s1_va >> 32) as u32, 16, 0]);
    let bda_va = cx.buffer_u32(&[0; 32]);
    let src_img = cx.buffer_u32(&[0xff_80_40_20]);
    let dst_img = cx.buffer_u32(&[0; 32]);

    let mut ext = sex_satin::root::ExtRoot::default();
    ext.set_descriptor_set(1, set1_tbl).unwrap();
    ext.set_image(0, src_img, 1, 1, 4, 0xd5).unwrap();
    ext.set_image(1, dst_img, 32, 1, 128, 0xd5).unwrap();
    let ext_va = cx.buffer_u32(&ext.0);

    let mut root = Root::default();
    root.set_buffer(0, out_va, 64).unwrap();
    root.set_ext_table(ext_va).unwrap();
    root.set_push(0, &[bda_va as u32, (bda_va >> 32) as u32]).unwrap();
    cx.run(&k, &mut root, [1, 1, 1]);

    assert_eq!(cx.read_u32(s1_va, 1)[0], 32, "RDNA set 1 global atomic_i_add");
    let got = cx.read_u32(out_va, 16);
    assert_eq!(got[0], 31, "RDNA global_atomic_max_u32");
    assert_eq!(got[1], 496, "RDNA LDS atomic sum 0..31");
    assert_eq!(got[2], 10, "SPEC_CONSTANT_OP 7+3");
    assert_eq!(got[3], 16, "v_bcnt_u32_b32");
    assert_eq!(got[4], 0x1234_5678u32.reverse_bits(), "BIT_REVERSE");
    assert_eq!(got[5], 0x1111_ab11, "BIT_FIELD_INSERT");
    assert_eq!(got[6] as i32, -1, "v_bfe_i32");
    assert_eq!(got[7] as i32, -2, "S_DIV(-7, 3)");
    assert_eq!(got[8] as i32, 2, "S_MOD(-7, 3)");
    assert_eq!(got[9] as i32, -1, "S_REM(-7, 3)");
    assert_eq!(f32::from_bits(got[10]), 0.5, "F_MOD(-5.5, 2.0)");
    assert_eq!(got[11], 24, "S_U_DOT");
    assert_eq!(got[12], 3, "IS_NAN | (IS_INF << 1)");

    let bda_got = cx.read_u32(bda_va, 32);
    for (lane, &v) in bda_got.iter().enumerate() {
        let want = match lane & 3 {
            0 => 100,
            1 => 200,
            _ => 300,
        };
        assert_eq!(v, want, "RDNA Switch + BDA lane {lane}");
    }
    let img_got = cx.read_u32(dst_img, 32);
    for (lane, &px) in img_got.iter().enumerate() {
        assert_eq!(px, 0xff_80_40_20, "RDNA image pixel {lane}");
    }

    // 2) Vertex + Fragment shader execution on RadeonSim (LDS attributes + derivatives + kill)
    let mut vb = Builder::new();
    vb.head(op::CAPABILITY, &[1]);
    vb.head(op::MEMORY_MODEL, &[0, 1]);
    let ventry = vb.id();
    let vvoid = vb.ty(op::TYPE_VOID, &[]);
    let vfn = vb.ty(op::TYPE_FUNCTION, &[vvoid]);
    let vu32 = vb.ty(op::TYPE_INT, &[32, 0]);
    let vf32 = vb.ty(op::TYPE_FLOAT, &[32]);
    let vv4 = vb.ty(op::TYPE_VECTOR, &[vf32, 4]);
    let vpin_u32 = vb.ty(op::TYPE_POINTER, &[storage::INPUT, vu32]);
    let vid_in = vb.var(vpin_u32, storage::INPUT);
    vb.deco(op::DECORATE, &[vid_in, deco::BUILT_IN, builtin::VERTEX_INDEX]);
    let vpout_v4 = vb.ty(op::TYPE_POINTER, &[storage::OUTPUT, vv4]);
    let vpos_out = vb.var(vpout_v4, storage::OUTPUT);
    vb.deco(op::DECORATE, &[vpos_out, deco::BUILT_IN, builtin::POSITION]);
    let vcol_out = vb.var(vpout_v4, storage::OUTPUT);
    vb.deco(op::DECORATE, &[vcol_out, deco::LOCATION, 0]);
    vb.entry_point(EXEC_MODEL_VERTEX, ventry, "vs_main", &[vid_in, vpos_out, vcol_out]);
    let f1 = vb.constant(vf32, 1.0f32.to_bits());
    let f05 = vb.constant(vf32, 0.5f32.to_bits());
    vb.code(op::FUNCTION, &[vvoid, ventry, 0, vfn]);
    let vl = vb.id();
    vb.code(op::LABEL, &[vl]);
    let vid = vb.val(op::LOAD, vu32, &[vid_in]);
    let vf = vb.val(op::CONVERT_U_TO_F, vf32, &[vid]);
    let pos = vb.val(op::COMPOSITE_CONSTRUCT, vv4, &[vf, f05, f05, f1]);
    let col = vb.val(op::COMPOSITE_CONSTRUCT, vv4, &[f05, f1, f05, f1]);
    vb.code(op::STORE, &[vpos_out, pos]);
    vb.code(op::STORE, &[vcol_out, col]);
    vb.code(op::RETURN, &[]);
    vb.code(op::FUNCTION_END, &[]);
    let vk = compile_gfx1151_stage(&vb.finish(), Some(ShaderStage::Vertex)).unwrap();
    assert_eq!(vk.stage, ShaderStage::Vertex);
    assert!(vk.has_position);

    let mut fb = Builder::new();
    fb.head(op::CAPABILITY, &[1]);
    fb.head(op::MEMORY_MODEL, &[0, 1]);
    let fentry = fb.id();
    let fvoid = fb.ty(op::TYPE_VOID, &[]);
    let ffn = fb.ty(op::TYPE_FUNCTION, &[fvoid]);
    let ff32 = fb.ty(op::TYPE_FLOAT, &[32]);
    let fbool = fb.ty(op::TYPE_BOOL, &[]);
    let fv4 = fb.ty(op::TYPE_VECTOR, &[ff32, 4]);
    let fpin = fb.ty(op::TYPE_POINTER, &[storage::INPUT, fv4]);
    let fc_in = fb.var(fpin, storage::INPUT);
    fb.deco(op::DECORATE, &[fc_in, deco::BUILT_IN, builtin::FRAG_COORD]);
    let fin_col = fb.var(fpin, storage::INPUT);
    fb.deco(op::DECORATE, &[fin_col, deco::LOCATION, 0]);
    let fpout = fb.ty(op::TYPE_POINTER, &[storage::OUTPUT, fv4]);
    let fout_rt = fb.var(fpout, storage::OUTPUT);
    fb.deco(op::DECORATE, &[fout_rt, deco::LOCATION, 0]);
    fb.entry_point(EXEC_MODEL_FRAGMENT, fentry, "fs_main", &[fc_in, fin_col, fout_rt]);
    fb.execution_mode(fentry, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
    let f_thr = fb.constant(ff32, 0.25f32.to_bits());
    fb.code(op::FUNCTION, &[fvoid, fentry, 0, ffn]);
    let fl = fb.id();
    let fl_k = fb.id();
    let fl_ok = fb.id();
    fb.code(op::LABEL, &[fl]);
    let fc = fb.val(op::LOAD, fv4, &[fc_in]);
    let fcx = fb.val(op::COMPOSITE_EXTRACT, ff32, &[fc, 0]);
    let dx = fb.val(op::D_PDX, ff32, &[fcx]);
    let icol = fb.val(op::LOAD, fv4, &[fin_col]);
    let r = fb.val(op::COMPOSITE_EXTRACT, ff32, &[icol, 0]);
    let g = fb.val(op::COMPOSITE_EXTRACT, ff32, &[icol, 1]);
    let b_c = fb.val(op::COMPOSITE_EXTRACT, ff32, &[icol, 2]);
    let a = fb.val(op::COMPOSITE_EXTRACT, ff32, &[icol, 3]);
    let kill_cond = fb.val(op::F_ORD_LESS_THAN, fbool, &[fcx, f_thr]);
    fb.code(op::SELECTION_MERGE, &[fl_ok, 0]);
    fb.code(op::BRANCH_CONDITIONAL, &[kill_cond, fl_k, fl_ok]);
    fb.code(op::LABEL, &[fl_k]);
    fb.code(op::KILL, &[]);
    fb.code(op::LABEL, &[fl_ok]);
    let r2 = fb.val(op::F_ADD, ff32, &[r, dx]);
    let out_v = fb.val(op::COMPOSITE_CONSTRUCT, fv4, &[r2, g, b_c, a]);
    fb.code(op::STORE, &[fout_rt, out_v]);
    fb.code(op::RETURN, &[]);
    fb.code(op::FUNCTION_END, &[]);
    let fk = compile_gfx1151_stage(&fb.finish(), Some(ShaderStage::Fragment)).unwrap();
    assert_eq!(fk.stage, ShaderStage::Fragment);
    assert!(fk.uses_kill);

    // Execute VS & FS directly on RadeonSim waves and verify Pos0 + Mrt0 exports!
    let vs_va = cx.heap.alloc(vk.bytes.len() as u64, 256).unwrap();
    for (i, w) in vk.bytes.chunks_exact(4).enumerate() {
        cx.gpu.w32(vs_va + i as u64 * 4, u32::from_le_bytes(w.try_into().unwrap()));
    }
    let mut vs_wave = Wave {
        s: [0; 106],
        v: [[0; 256]; 32],
        exec: 0xf,
        vcc: 0,
        scc: false,
        pc: vs_va,
        at_barrier: false,
        done: false,
        max_vgprs: vk.vgprs.max(8) as usize,
        exports: Vec::new(),
    };
    for lane in 0..4usize {
        vs_wave.v[lane][0] = lane as u32;
    }
    let mut stage_lds = vec![0u8; 256];
    while !vs_wave.done {
        cx.gpu.step_wave(&mut vs_wave, &mut stage_lds);
    }
    assert_eq!(vs_wave.exports.len(), 1);
    assert_eq!(vs_wave.exports[0].0, 12, "VS exp pos0 target=12");
    assert_eq!(f32::from_bits(vs_wave.exports[0].2[2][0]), 2.0, "VertexIndex=2 -> pos.x=2.0");

    let fs_va = cx.heap.alloc(fk.bytes.len() as u64, 256).unwrap();
    for (i, w) in fk.bytes.chunks_exact(4).enumerate() {
        cx.gpu.w32(fs_va + i as u64 * 4, u32::from_le_bytes(w.try_into().unwrap()));
    }
    let mut fs_wave = Wave {
        s: [0; 106],
        v: [[0; 256]; 32],
        exec: 0xf,
        vcc: 0,
        scc: false,
        pc: fs_va,
        at_barrier: false,
        done: false,
        max_vgprs: fk.vgprs.max(8) as usize,
        exports: Vec::new(),
    };
    // Quad pixels x = [0.0, 1.0, 0.0, 1.0] -> lane 0 killed (x < 0.25), lanes 1..3 survive, dx = 1.0!
    for lane in 0..4usize {
        fs_wave.v[lane][0] = ((lane & 1) as f32).to_bits();
    }
    while !fs_wave.done {
        cx.gpu.step_wave(&mut fs_wave, &mut stage_lds);
    }
    assert_eq!(fs_wave.exports.len(), 1);
    assert_eq!(fs_wave.exports[0].0, 0, "FS exp mrt0 target=0");
    assert_eq!(f32::from_bits(fs_wave.exports[0].2[3][0]), 1.5, "attr0.r(0.5) + dFdx(1.0) = 1.5");
}
