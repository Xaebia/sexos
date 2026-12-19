// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Simulated 3D + Compute GPU (`0xC797` AMPERE_A pushbuffer state + `0x80` Ampere SPH +
//! `0xC7C0` QMD compute dispatch) executing Bobbin-compiled RDNA 3.5 (`gfx1151`) SPIR-V
//! shaders (compute cull, vertex shader, depth-tested lit fragment shader with 2x2 quad
//! `DPdx`/`DPdy` + `OpKill`, and compute post/checksum) over a >100,000-vertex multi-mesh
//! indexed + instanced 3D scene!
//!
//! SM86 `ALD`/`AST`/`KIL` SASS stays reference-only until verified against `ptxas`/`nvdisasm 13.5`.

use std::collections::HashMap;

use sex_bobbin::abi;
use sex_bobbin::gfx1151::{
    encode, Cmp, ExpTarget, GlobalAtomicOp, Instr, MemWidth, RadeonKernel, SReg, Sop1Op, Sop2Op,
    Src, VReg, Vop1Op, Vop2Op,
};
use sex_bobbin::scene::{build_heavy_scene, compile_scene_shaders_gfx1151, SceneVertex};
use sex_bobbin::spirv::{
    builtin, deco, op, storage, Builder, EXEC_MODEL_FRAGMENT, EXEC_MODEL_VERTEX,
    EXEC_MODE_ORIGIN_UPPER_LEFT,
};
use sex_bobbin::{compile_gfx1151_stage, ShaderStage, Sph, SPH_BYTES};
use sex_satin::dispatch::Slots;
use sex_satin::graphics::{
    self, method as m3d, ColorTarget, CompareOp, CullMode, DepthTarget, FrontFace, IndexType,
    PrimitiveTopology, ShaderSlot, VertexAttr, Viewport,
};
use sex_satin::heap::{Heap, Kind};
use sex_satin::push::{self, Push, AMPERE_A, SUBC_3D, SUBC_COMPUTE, SUBC_COPY};
use sex_satin::qmd::{self, Qmd};
use sex_satin::ring::{Channel, Ring, Timeline, USERD_GP_PUT};
use sex_satin::root::Root;

const VA: u64 = 0x1_0000_0000;
const VRAM_SIZE: usize = 32 << 20;

#[derive(Clone, Default)]
struct StageState {
    enabled: bool,
    prog_va: u64,
    regs: u32,
    bind_group: u32,
    cb0_va: u64,
    cb0_size: u32,
}

#[derive(Clone, Default)]
struct StreamState {
    enabled: bool,
    stride: u32,
    va: u64,
    instanced: bool,
}

#[derive(Clone)]
struct CompiledProg {
    kernel: RadeonKernel,
    pc_of_idx: Vec<u32>,
    idx_of_byte: HashMap<u32, usize>,
}

impl CompiledProg {
    fn new(kernel: RadeonKernel) -> Self {
        let mut pc_of_idx = Vec::with_capacity(kernel.code.len() + 1);
        let mut idx_of_byte = HashMap::new();
        let mut byte_off = 0u32;
        for (idx, ins) in kernel.code.iter().enumerate() {
            pc_of_idx.push(byte_off);
            idx_of_byte.insert(byte_off, idx);
            byte_off += encode(ins).1 as u32 * 4;
        }
        pc_of_idx.push(byte_off);
        Self { kernel, pc_of_idx, idx_of_byte }
    }
}

struct Gpu3D {
    mem: Vec<u8>,
    programs: HashMap<u64, CompiledProg>,
    // DMA inline upload state
    line_len: u32,
    dst: u64,
    inline_at: u64,
    inline_left: u32,
    sem_compute: [u32; 3],
    sem_3d: [u32; 4],

    // 0xC797 3D graphics pipeline state
    obj_3d: u32,
    ct_va: u64,
    ct_pitch: u32,
    ct_height: u32,
    ct_enable: bool,
    zt_va: u64,
    zt_width: u32,
    zt_height: u32,
    zt_enable: bool,
    clear_rgba: [f32; 4],
    clear_z: f32,
    vp_scale: [f32; 3],
    vp_offset: [f32; 3],
    scissor_rect: [u32; 4],
    depth_test: bool,
    depth_write: bool,
    depth_func: u32,
    cull_enable: bool,
    cull_face: u32,
    front_face: u32,
    streams: [StreamState; 4],
    attrs: [u32; 16],
    ib_va: u64,
    ib_fmt: u32,
    stages: [StageState; 8],
    cb_sel_va: u64,
    cb_sel_size: u32,
    vtx_first: u32,
    vtx_count: u32,
    base_vtx: i32,
    pending_indexed: bool,
    inst_count: u32,
    base_inst: u32,
    topo: u32,
    draws_executed: u32,
    triangles_rasterized: u64,
    fragments_shaded: u64,
    compute_launches: u32,
}

impl Gpu3D {
    fn new() -> Self {
        Self {
            mem: vec![0; VRAM_SIZE],
            programs: HashMap::new(),
            line_len: 0,
            dst: 0,
            inline_at: 0,
            inline_left: 0,
            sem_compute: [0; 3],
            sem_3d: [0; 4],
            obj_3d: 0,
            ct_va: 0,
            ct_pitch: 0,
            ct_height: 0,
            ct_enable: false,
            zt_va: 0,
            zt_width: 0,
            zt_height: 0,
            zt_enable: false,
            clear_rgba: [0.0; 4],
            clear_z: 1.0,
            vp_scale: [1.0, 1.0, 1.0],
            vp_offset: [0.0, 0.0, 0.0],
            scissor_rect: [0, 0, 0, 0],
            depth_test: false,
            depth_write: false,
            depth_func: 0x0201,
            cull_enable: false,
            cull_face: 0x0405,
            front_face: 0x0901,
            streams: core::array::from_fn(|_| StreamState::default()),
            attrs: [0; 16],
            ib_va: 0,
            ib_fmt: 2,
            stages: core::array::from_fn(|_| StageState::default()),
            cb_sel_va: 0,
            cb_sel_size: 0,
            vtx_first: 0,
            vtx_count: 0,
            base_vtx: 0,
            pending_indexed: false,
            inst_count: 1,
            base_inst: 0,
            topo: 0,
            draws_executed: 0,
            triangles_rasterized: 0,
            fragments_shaded: 0,
            compute_launches: 0,
        }
    }

    fn at(&self, va: u64) -> usize {
        assert!(va >= VA && va < VA + VRAM_SIZE as u64, "GPU fault at {va:#x}");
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
    fn wf32(&mut self, va: u64, v: f32) {
        self.w32(va, v.to_bits());
    }
    fn rf32(&self, va: u64) -> f32 {
        f32::from_bits(self.r32(va))
    }

    fn run_push(&mut self, words: &[u32]) {
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let sec = h >> 29;
            let count = (h >> 16) & 0x1fff;
            let subc = (h >> 13) & 0x7;
            let mut method = (h & 0xfff) << 2;
            i += 1;
            if sec == 4 {
                self.dispatch_method(subc, method, count);
                continue;
            }
            for n in 0..count as usize {
                let v = words[i + n];
                self.dispatch_method(subc, method, v);
                match sec {
                    1 => method += 4,
                    5 if n == 0 => method += 4,
                    _ => {}
                }
            }
            i += count as usize;
        }
    }

    fn dispatch_method(&mut self, subc: u32, m: u32, v: u32) {
        if subc == SUBC_3D {
            self.method_3d(m, v);
        } else if subc == SUBC_COMPUTE || subc == SUBC_COPY {
            self.method_compute(m, v);
        }
    }

    fn method_compute(&mut self, m: u32, v: u32) {
        use push::method::*;
        match m {
            LINE_LENGTH_IN => self.line_len = v,
            LINE_COUNT => assert_eq!(v, 1),
            OFFSET_OUT_UPPER => self.dst = ((v as u64) << 32) | (self.dst & 0xffff_ffff),
            OFFSET_OUT => self.dst = (self.dst & !0xffff_ffff) | v as u64,
            LAUNCH_DMA => {
                self.inline_at = self.dst;
                self.inline_left = self.line_len;
            }
            LOAD_INLINE_DATA => {
                assert!(self.inline_left >= 4);
                let at = self.inline_at;
                self.w32(at, v);
                self.inline_at += 4;
                self.inline_left -= 4;
            }
            SEND_PCAS_A => self.launch_compute((v as u64) << 8),
            SET_REPORT_SEMAPHORE_A => self.sem_compute[0] = v,
            SET_REPORT_SEMAPHORE_B => self.sem_compute[1] = v,
            SET_REPORT_SEMAPHORE_C => self.sem_compute[2] = v,
            SET_REPORT_SEMAPHORE_D => {
                let a = ((self.sem_compute[0] as u64) << 32) | self.sem_compute[1] as u64;
                let p = self.sem_compute[2];
                self.w32(a, p);
            }
            _ => {}
        }
    }

    fn method_3d(&mut self, m: u32, v: u32) {
        match m {
            m3d::SET_OBJECT => self.obj_3d = v,
            m3d::LINE_LENGTH_IN => self.line_len = v,
            m3d::LINE_COUNT => assert_eq!(v, 1),
            m3d::OFFSET_OUT_UPPER => self.dst = ((v as u64) << 32) | (self.dst & 0xffff_ffff),
            m3d::OFFSET_OUT => self.dst = (self.dst & !0xffff_ffff) | v as u64,
            m3d::LAUNCH_DMA => {
                self.inline_at = self.dst;
                self.inline_left = self.line_len;
            }
            m3d::LOAD_INLINE_DATA => {
                assert!(self.inline_left >= 4);
                let at = self.inline_at;
                self.w32(at, v);
                self.inline_at += 4;
                self.inline_left -= 4;
            }
            m3d::SET_COLOR_TARGET_A => self.ct_va = ((v as u64) << 32) | (self.ct_va & 0xffff_ffff),
            m3d::SET_COLOR_TARGET_B => self.ct_va = (self.ct_va & !0xffff_ffff) | v as u64,
            m3d::SET_COLOR_TARGET_WIDTH => self.ct_pitch = v,
            m3d::SET_COLOR_TARGET_HEIGHT => self.ct_height = v,
            m3d::SET_CT_SELECT => self.ct_enable = (v & 1) != 0,
            m3d::SET_ZT_A => self.zt_va = ((v as u64) << 32) | (self.zt_va & 0xffff_ffff),
            m3d::SET_ZT_B => self.zt_va = (self.zt_va & !0xffff_ffff) | v as u64,
            m3d::SET_ZT_SIZE_A => self.zt_width = v,
            m3d::SET_ZT_SIZE_B => self.zt_height = v,
            m3d::SET_ZT_SELECT => self.zt_enable = (v & 1) != 0,
            m3d::SET_COLOR_CLEAR_VALUE => self.clear_rgba[0] = f32::from_bits(v),
            val if val == m3d::SET_COLOR_CLEAR_VALUE + 4 => self.clear_rgba[1] = f32::from_bits(v),
            val if val == m3d::SET_COLOR_CLEAR_VALUE + 8 => self.clear_rgba[2] = f32::from_bits(v),
            val if val == m3d::SET_COLOR_CLEAR_VALUE + 12 => self.clear_rgba[3] = f32::from_bits(v),
            m3d::SET_Z_CLEAR_VALUE => self.clear_z = f32::from_bits(v),
            m3d::CLEAR_SURFACE => self.exec_clear(v),
            m3d::SET_VIEWPORT_SCALE_X => self.vp_scale[0] = f32::from_bits(v),
            val if val == m3d::SET_VIEWPORT_SCALE_X + 4 => self.vp_scale[1] = f32::from_bits(v),
            val if val == m3d::SET_VIEWPORT_SCALE_X + 8 => self.vp_scale[2] = f32::from_bits(v),
            m3d::SET_VIEWPORT_OFFSET_X => self.vp_offset[0] = f32::from_bits(v),
            val if val == m3d::SET_VIEWPORT_OFFSET_X + 4 => self.vp_offset[1] = f32::from_bits(v),
            val if val == m3d::SET_VIEWPORT_OFFSET_X + 8 => self.vp_offset[2] = f32::from_bits(v),
            m3d::SET_SCISSOR_HORIZONTAL => {
                self.scissor_rect[0] = v & 0xffff;
                self.scissor_rect[2] = v >> 16;
            }
            m3d::SET_SCISSOR_VERTICAL => {
                self.scissor_rect[1] = v & 0xffff;
                self.scissor_rect[3] = v >> 16;
            }
            m3d::SET_DEPTH_TEST => self.depth_test = (v & 1) != 0,
            m3d::SET_DEPTH_FUNC => self.depth_func = v,
            m3d::SET_DEPTH_WRITE => self.depth_write = (v & 1) != 0,
            m3d::OGL_SET_CULL => self.cull_enable = (v & 1) != 0,
            m3d::OGL_SET_FRONT_FACE => self.front_face = v,
            m3d::OGL_SET_CULL_FACE => self.cull_face = v,
            m3d::SET_INDEX_BUFFER_A => self.ib_va = ((v as u64) << 32) | (self.ib_va & 0xffff_ffff),
            m3d::SET_INDEX_BUFFER_B => self.ib_va = (self.ib_va & !0xffff_ffff) | v as u64,
            m3d::SET_INDEX_BUFFER_E => self.ib_fmt = v & 3,
            m3d::SET_VERTEX_ARRAY_START => {
                self.vtx_first = v;
                self.pending_indexed = false;
            }
            m3d::DRAW_VERTEX_ARRAY => {
                self.vtx_count = v;
                self.pending_indexed = false;
            }
            m3d::SET_INSTANCE_COUNT => self.inst_count = v.max(1),
            m3d::SET_GLOBAL_BASE_VERTEX_INDEX => self.base_vtx = v as i32,
            m3d::SET_GLOBAL_BASE_INSTANCE_INDEX => self.base_inst = v,
            m3d::BEGIN => {
                self.topo = v & 0xffff;
                self.pending_indexed = false;
            }
            m3d::SET_INDEX_BUFFER_F => self.vtx_first = v,
            m3d::DRAW_INDEX_BUFFER => {
                self.vtx_count = v;
                self.pending_indexed = true;
            }
            m3d::END => {
                if self.vtx_count > 0 {
                    self.exec_draw(self.pending_indexed, self.base_vtx);
                }
                self.vtx_count = 0;
                self.pending_indexed = false;
            }
            m3d::SET_CONSTANT_BUFFER_SELECTOR_A => self.cb_sel_size = v,
            m3d::SET_CONSTANT_BUFFER_SELECTOR_B => self.cb_sel_va = ((v as u64) << 32) | (self.cb_sel_va & 0xffff_ffff),
            m3d::SET_CONSTANT_BUFFER_SELECTOR_C => self.cb_sel_va = (self.cb_sel_va & !0xffff_ffff) | v as u64,
            m3d::SET_REPORT_SEMAPHORE_PAYLOAD_LOWER => self.sem_3d[0] = v,
            m3d::SET_REPORT_SEMAPHORE_PAYLOAD_UPPER => self.sem_3d[1] = v,
            m3d::SET_REPORT_SEMAPHORE_ADDRESS_LOWER => self.sem_3d[2] = v,
            m3d::SET_REPORT_SEMAPHORE_ADDRESS_UPPER => self.sem_3d[3] = v,
            val if val == m3d::REPORT_SEMAPHORE_EXECUTE => {
                assert_eq!(v, graphics::ONE_WORD_RELEASE, "3D fence execute must be ONE_WORD_RELEASE");
                let a = ((self.sem_3d[3] as u64) << 32) | self.sem_3d[2] as u64;
                self.w32(a, self.sem_3d[0]);
            }
            val if (m3d::SET_VERTEX_ATTRIBUTE_A..m3d::SET_VERTEX_ATTRIBUTE_A + 64).contains(&val) => {
                let idx = ((val - m3d::SET_VERTEX_ATTRIBUTE_A) / 4) as usize;
                self.attrs[idx] = v;
            }
            val if (m3d::SET_VERTEX_STREAM_A_FORMAT..m3d::SET_VERTEX_STREAM_A_FORMAT + 0x40).contains(&val) => {
                let s = ((val - m3d::SET_VERTEX_STREAM_A_FORMAT) / 0x10) as usize;
                let field = (val - m3d::SET_VERTEX_STREAM_A_FORMAT) % 0x10;
                if s < self.streams.len() {
                    match field {
                        0 => {
                            self.streams[s].stride = v & 0xfff;
                            self.streams[s].enabled = (v & (1 << 12)) != 0;
                        }
                        4 => self.streams[s].va = ((v as u64) << 32) | (self.streams[s].va & 0xffff_ffff),
                        8 => self.streams[s].va = (self.streams[s].va & !0xffff_ffff) | v as u64,
                        _ => {}
                    }
                }
            }
            val if (m3d::SET_VERTEX_STREAM_INSTANCE_A..m3d::SET_VERTEX_STREAM_INSTANCE_A + 16).contains(&val) => {
                let s = ((val - m3d::SET_VERTEX_STREAM_INSTANCE_A) / 4) as usize;
                if s < self.streams.len() {
                    self.streams[s].instanced = (v & 1) != 0;
                }
            }
            val if (m3d::SET_PIPELINE_SHADER..m3d::SET_PIPELINE_SHADER + 0x200).contains(&val) => {
                let st = ((val - m3d::SET_PIPELINE_SHADER) / 0x40) as usize;
                let field = (val - m3d::SET_PIPELINE_SHADER) % 0x40;
                if st < self.stages.len() {
                    match field {
                        0x00 => self.stages[st].enabled = (v & 1) != 0,
                        0x0c => self.stages[st].regs = v,
                        0x10 => self.stages[st].bind_group = v & 7,
                        0x14 => self.stages[st].prog_va = ((v as u64) << 32) | (self.stages[st].prog_va & 0xffff_ffff),
                        0x18 => self.stages[st].prog_va = (self.stages[st].prog_va & !0xffff_ffff) | v as u64,
                        _ => {}
                    }
                }
            }
            val if (m3d::BIND_GROUP_CONSTANT_BUFFER..m3d::BIND_GROUP_CONSTANT_BUFFER + 0x100).contains(&val) => {
                let group = (val - m3d::BIND_GROUP_CONSTANT_BUFFER) / 0x20;
                if (v & 1) != 0 {
                    for st in &mut self.stages {
                        if st.bind_group == group {
                            st.cb0_va = self.cb_sel_va;
                            st.cb0_size = self.cb_sel_size;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn exec_clear(&mut self, flags: u32) {
        if (flags & 0x3c) != 0 && self.ct_enable {
            let mut packed = 0u32;
            for (k, &c) in self.clear_rgba.iter().enumerate() {
                packed |= ((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) << (k * 8);
            }
            let w = self.ct_pitch / 4;
            for y in 0..self.ct_height {
                for x in 0..w {
                    self.w32(self.ct_va + (y * self.ct_pitch + x * 4) as u64, packed);
                }
            }
        }
        if (flags & 0x01) != 0 && self.zt_enable {
            for y in 0..self.zt_height {
                for x in 0..self.zt_width {
                    self.wf32(self.zt_va + ((y * self.zt_width + x) * 4) as u64, self.clear_z);
                }
            }
        }
    }

    fn depth_passes(&self, z: f32, cur: f32) -> bool {
        if !self.depth_test {
            return true;
        }
        match self.depth_func {
            0x0200 => false,
            0x0201 => z < cur,
            0x0202 => z == cur,
            0x0203 => z <= cur,
            0x0204 => z > cur,
            0x0205 => z != cur,
            0x0206 => z >= cur,
            _ => true,
        }
    }

    fn read_sph(&self, prog_va: u64) -> Sph {
        let mut words = [0u32; SPH_BYTES / 4];
        for (i, w) in words.iter_mut().enumerate() {
            *w = self.r32(prog_va + i as u64 * 4);
        }
        Sph(words)
    }

    fn exec_draw(&mut self, indexed: bool, vtx_off: i32) {
        assert_eq!(self.obj_3d, AMPERE_A);
        let vs = self.stages[ShaderSlot::Vertex as usize].clone();
        let fs = self.stages[ShaderSlot::Fragment as usize].clone();
        assert!(vs.enabled && fs.enabled, "VS and FS must be bound");
        let vs_sph = self.read_sph(vs.prog_va);
        assert_eq!(vs_sph.get_bits(4, 0), sex_bobbin::sph::SPH_TYPE_VTG);
        assert_eq!(vs_sph.get_bits(9, 5), sex_bobbin::sph::SPH_VERSION_AMPERE);
        assert_eq!(vs_sph.get_bits(13, 10), sex_bobbin::sph::SHADER_TYPE_VERTEX);
        assert_eq!(vs_sph.get_bits(431, 428), 0xf, "VS SPH must map Position");
        let fs_sph = self.read_sph(fs.prog_va);
        assert_eq!(fs_sph.get_bits(4, 0), sex_bobbin::sph::SPH_TYPE_PS);
        assert_eq!(fs_sph.get_bits(9, 5), sex_bobbin::sph::SPH_VERSION_AMPERE);
        assert_eq!(fs_sph.get_bits(13, 10), sex_bobbin::sph::SHADER_TYPE_PIXEL);
        assert_eq!(fs_sph.get_bits(579, 576), 0xf, "FS SPH must map RT0");
        self.draws_executed += 1;

        let clip_x0 = self.scissor_rect[0] as i32;
        let clip_y0 = self.scissor_rect[1] as i32;
        let clip_x1 = self.scissor_rect[2].min(self.ct_pitch / 4) as i32;
        let clip_y1 = self.scissor_rect[3].min(self.ct_height) as i32;

        for inst in 0..self.inst_count {
            let instance_id = self.base_inst + inst;
            let mut vcache: HashMap<i32, ([f32; 4], [f32; 4], [f32; 4])> = HashMap::new();
            let count = self.vtx_count;
            let mut t = 0u32;
            while t + 2 < count {
                let mut vs_outs = [([0.0f32; 4], [0.0f32; 4], [0.0f32; 4]); 3];
                for k in 0..3 {
                    let iidx = self.vtx_first + t + k as u32;
                    let vid = if indexed {
                        let raw = if self.ib_fmt == IndexType::U16 as u32 {
                            let b = self.r32(self.ib_va + (iidx as u64 / 2) * 4);
                            ((b >> ((iidx & 1) * 16)) & 0xffff) as i32
                        } else {
                            self.r32(self.ib_va + iidx as u64 * 4) as i32
                        };
                        raw + vtx_off
                    } else {
                        iidx as i32
                    };
                    vs_outs[k] = *vcache.entry(vid).or_insert_with(|| self.run_vertex(&vs, vid as u32, instance_id));
                }
                t += 3;

                let (p0, c0, n0) = vs_outs[0];
                let (p1, c1, n1) = vs_outs[1];
                let (p2, c2, n2) = vs_outs[2];
                if p0[3] <= 0.001 || p1[3] <= 0.001 || p2[3] <= 0.001 {
                    continue;
                }
                let iw0 = 1.0 / p0[3];
                let iw1 = 1.0 / p1[3];
                let iw2 = 1.0 / p2[3];
                let s0 = [
                    (p0[0] * iw0) * self.vp_scale[0] + self.vp_offset[0],
                    (p0[1] * iw0) * self.vp_scale[1] + self.vp_offset[1],
                    (p0[2] * iw0) * self.vp_scale[2] + self.vp_offset[2],
                ];
                let s1 = [
                    (p1[0] * iw1) * self.vp_scale[0] + self.vp_offset[0],
                    (p1[1] * iw1) * self.vp_scale[1] + self.vp_offset[1],
                    (p1[2] * iw1) * self.vp_scale[2] + self.vp_offset[2],
                ];
                let s2 = [
                    (p2[0] * iw2) * self.vp_scale[0] + self.vp_offset[0],
                    (p2[1] * iw2) * self.vp_scale[1] + self.vp_offset[1],
                    (p2[2] * iw2) * self.vp_scale[2] + self.vp_offset[2],
                ];

                let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0]);
                if area.abs() < 1e-6 {
                    continue;
                }
                if self.cull_enable {
                    let back = if self.front_face == FrontFace::CounterClockwise as u32 { area > 0.0 } else { area < 0.0 };
                    if (self.cull_face == CullMode::Back as u32 && back) || (self.cull_face == CullMode::Front as u32 && !back) {
                        continue;
                    }
                }
                self.triangles_rasterized += 1;

                let minx = (s0[0].min(s1[0]).min(s2[0]).floor() as i32).max(clip_x0) & !1;
                let maxx = (s0[0].max(s1[0]).max(s2[0]).ceil() as i32).min(clip_x1 - 1);
                let miny = (s0[1].min(s1[1]).min(s2[1]).floor() as i32).max(clip_y0) & !1;
                let maxy = (s0[1].max(s1[1]).max(s2[1]).ceil() as i32).min(clip_y1 - 1);

                let inv_area = 1.0 / area;
                let mut qy = miny;
                while qy <= maxy {
                    let mut qx = minx;
                    while qx <= maxx {
                        let mut covered = [false; 4];
                        let mut z_vals = [1.0f32; 4];
                        let mut w_vals = [1.0f32; 4];
                        let mut cols = [[0.0f32; 4]; 4];
                        let mut nrms = [[0.0f32; 4]; 4];
                        let mut any_visible = false;

                        for q in 0..4 {
                            let px = qx + (q & 1) as i32;
                            let py = qy + (q >> 1) as i32;
                            let cx = px as f32 + 0.5;
                            let cy = py as f32 + 0.5;
                            let l0 = ((s1[0] - cx) * (s2[1] - cy) - (s1[1] - cy) * (s2[0] - cx)) * inv_area;
                            let l1 = ((s2[0] - cx) * (s0[1] - cy) - (s2[1] - cy) * (s0[0] - cx)) * inv_area;
                            let l2 = 1.0 - l0 - l1;
                            let in_tri = px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1 && l0 >= 0.0 && l1 >= 0.0 && l2 >= 0.0;

                            let z = l0 * s0[2] + l1 * s1[2] + l2 * s2[2];
                            let iw = l0 * iw0 + l1 * iw1 + l2 * iw2;
                            let w_safe = if iw.abs() > 1e-8 { 1.0 / iw } else { 1.0 };
                            z_vals[q] = z;
                            w_vals[q] = w_safe;
                            for c in 0..4 {
                                cols[q][c] = (l0 * c0[c] * iw0 + l1 * c1[c] * iw1 + l2 * c2[c] * iw2) * w_safe;
                                nrms[q][c] = (l0 * n0[c] * iw0 + l1 * n1[c] * iw1 + l2 * n2[c] * iw2) * w_safe;
                            }
                            if in_tri && z >= 0.0 && z <= 1.0 {
                                let z_ok = if self.zt_enable {
                                    let cur_z = self.rf32(self.zt_va + ((py as u32 * self.zt_width + px as u32) * 4) as u64);
                                    self.depth_passes(z, cur_z)
                                } else {
                                    true
                                };
                                if z_ok {
                                    covered[q] = true;
                                    any_visible = true;
                                }
                            }
                        }

                        if any_visible {
                            self.fragments_shaded += 4;
                            let res = self.run_fragment_quad(&fs, qx, qy, &z_vals, &w_vals, &cols, &nrms);
                            for q in 0..4 {
                                if covered[q] && !res[q].killed {
                                    let px = (qx + (q & 1) as i32) as u32;
                                    let py = (qy + (q >> 1) as i32) as u32;
                                    if self.zt_enable && self.depth_write {
                                        self.wf32(self.zt_va + ((py * self.zt_width + px) * 4) as u64, z_vals[q]);
                                    }
                                    if self.ct_enable {
                                        let mut packed = 0u32;
                                        for (ch, &val) in res[q].rgba.iter().enumerate() {
                                            packed |= ((val.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) << (ch * 8);
                                        }
                                        self.w32(self.ct_va + (py * self.ct_pitch + px * 4) as u64, packed);
                                    }
                                }
                            }
                        }
                        qx += 2;
                    }
                    qy += 2;
                }
            }
        }
    }

    fn run_vertex(&mut self, st: &StageState, vertex_id: u32, instance_id: u32) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let prog = self.programs.get(&st.prog_va).expect("VS RadeonKernel registered").clone();
        let mut w = GfxWave::new(st.cb0_va, 1, [0, 0, 0]);
        w.v[0][0] = vertex_id;
        w.v[0][1] = instance_id;
        for (loc, &fmt) in self.attrs.iter().enumerate() {
            if fmt == 0 {
                continue;
            }
            let stream_idx = (fmt & 0x1f) as usize;
            let comps = match (fmt >> 21) & 0x3f {
                0x12 => 1,
                0x04 => 2,
                0x02 => 3,
                0x01 | _ => 4,
            };
            let off = (fmt >> 7) & 0x3fff;
            let stream = &self.streams[stream_idx];
            if !stream.enabled {
                continue;
            }
            let elem = if stream.instanced { instance_id } else { vertex_id };
            for c in 0..comps {
                let reg_idx = 2 + loc * 4 + c;
                if reg_idx < 256 {
                    w.v[0][reg_idx] = self.r32(stream.va + (elem * stream.stride + off + c as u32 * 4) as u64);
                }
            }
        }
        let mut lds = [0u8; 256];
        let mut fs_inputs = [[[0.0f32; 4]; 2]; 4];
        while !w.done {
            self.step_gfx_wave(&prog, &mut w, &mut lds, &fs_inputs);
        }
        let mut pos = [0.0f32; 4];
        for (t, en, vals) in &w.exports {
            if *t == 12 {
                for c in 0..4 {
                    if (en >> c) & 1 != 0 {
                        pos[c] = f32::from_bits(vals[0][c]);
                    }
                }
            }
        }
        let rd_lds = |base: usize| -> [f32; 4] {
            core::array::from_fn(|c| f32::from_bits(u32::from_le_bytes(lds[base + c * 4..base + c * 4 + 4].try_into().unwrap())))
        };
        let _ = &mut fs_inputs;
        (pos, rd_lds(0), rd_lds(16))
    }

    fn run_fragment_quad(
        &mut self,
        st: &StageState,
        qx: i32,
        qy: i32,
        z: &[f32; 4],
        w_vals: &[f32; 4],
        cols: &[[f32; 4]; 4],
        nrms: &[[f32; 4]; 4],
    ) -> [FragOut; 4] {
        let prog = self.programs.get(&st.prog_va).expect("FS RadeonKernel registered").clone();
        let mut w = GfxWave::new(st.cb0_va, 0xf, [0, 0, 0]);
        let mut fs_inputs = [[[0.0f32; 4]; 2]; 4];
        for q in 0..4 {
            w.v[q][0] = (qx as f32 + (q & 1) as f32 + 0.5).to_bits();
            w.v[q][1] = (qy as f32 + (q >> 1) as f32 + 0.5).to_bits();
            w.v[q][2] = z[q].to_bits();
            w.v[q][3] = (1.0 / w_vals[q]).to_bits();
            fs_inputs[q][0] = cols[q];
            fs_inputs[q][1] = nrms[q];
        }
        let mut lds = [0u8; 256];
        while !w.done {
            self.step_gfx_wave(&prog, &mut w, &mut lds, &fs_inputs);
        }
        let mut out = [FragOut { killed: true, rgba: [0.0; 4] }; 4];
        for (t, en, vals) in &w.exports {
            if *t == 0 {
                for q in 0..4 {
                    if (w.export_execs[0] >> q) & 1 != 0 {
                        out[q].killed = false;
                        for c in 0..4 {
                            if (en >> c) & 1 != 0 {
                                out[q].rgba[c] = f32::from_bits(vals[q][c]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn launch_compute(&mut self, qmd_va: u64) {
        self.compute_launches += 1;
        let mut q = Qmd::default();
        for w in 0..qmd::QMD_WORDS {
            q.0[w] = self.r32(qmd_va + 4 * w as u64);
        }
        let prog_va = q.get(qmd::PROGRAM_ADDRESS_LOWER) | (q.get(qmd::PROGRAM_ADDRESS_UPPER) << 32);
        let cb0 = q.get(qmd::cb_addr_lower(0)) | (q.get(qmd::cb_addr_upper(0)) << 32);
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
        let prog = self.programs.get(&prog_va).expect("compute RadeonKernel registered").clone();
        let fs_inputs = [[[0.0f32; 4]; 2]; 4];

        for gz in 0..groups[2] {
            for gy in 0..groups[1] {
                for gx in 0..groups[0] {
                    let mut tids = Vec::new();
                    for tz in 0..local[2] {
                        for ty in 0..local[1] {
                            for tx in 0..local[0] {
                                tids.push([tx, ty, tz]);
                            }
                        }
                    }
                    let mut waves: Vec<GfxWave> = Vec::new();
                    for chunk in tids.chunks(32) {
                        let mut exec = 0u32;
                        let mut w = GfxWave::new(cb0, 0, [gx, gy, gz]);
                        let mut next_s = 2usize;
                        for c in 0..3 {
                            if (prog.kernel.tgid_mask >> c) & 1 != 0 {
                                w.s[next_s] = [gx, gy, gz][c];
                                next_s += 1;
                            }
                        }
                        for (lane, tid) in chunk.iter().enumerate() {
                            w.v[lane][0] = tid[0] | (tid[1] << 10) | (tid[2] << 20);
                            exec |= 1 << lane;
                        }
                        w.exec = exec;
                        waves.push(w);
                    }
                    let mut lds = [0u8; 4096];
                    loop {
                        for w in waves.iter_mut().filter(|w| !w.done && !w.at_barrier) {
                            self.step_gfx_wave(&prog, w, &mut lds, &fs_inputs);
                        }
                        if waves.iter().all(|w| w.done) {
                            break;
                        }
                        if waves.iter().all(|w| w.done || w.at_barrier) {
                            for w in waves.iter_mut().filter(|w| !w.done) {
                                w.at_barrier = false;
                            }
                        }
                    }
                }
            }
        }
    }

    fn step_gfx_wave(
        &mut self,
        prog: &CompiledProg,
        w: &mut GfxWave,
        lds: &mut [u8],
        fs_inputs: &[[[f32; 4]; 2]; 4],
    ) {
        w.steps += 1;
        assert!(w.steps < 500_000, "gfx1151 sim watchdog at idx={}", w.idx);
        let idx = w.idx;
        let ins = prog.kernel.code[idx];
        let pc_byte = prog.pc_of_idx[idx];
        let next_byte = prog.pc_of_idx[idx + 1];
        w.idx += 1;

        let branch = |w: &mut GfxWave, simm16: i16| {
            let target = (next_byte as i32 + (simm16 as i32) * 4) as u32;
            w.idx = *prog.idx_of_byte.get(&target).expect("valid branch target");
        };

        match ins {
            Instr::Nop(_) | Instr::CodeEnd | Instr::WaitCnt(_) | Instr::WaitVsCnt0 => {}
            Instr::Barrier => w.at_barrier = true,
            Instr::Endpgm => w.done = true,
            Instr::Branch(off) => branch(w, off),
            Instr::CBranchScc0(off) if !w.scc => branch(w, off),
            Instr::CBranchScc1(off) if w.scc => branch(w, off),
            Instr::CBranchVccz(off) if w.vcc == 0 => branch(w, off),
            Instr::CBranchVccnz(off) if w.vcc != 0 => branch(w, off),
            Instr::CBranchExecz(off) if w.exec == 0 => branch(w, off),
            Instr::CBranchExecnz(off) if w.exec != 0 => branch(w, off),
            Instr::CBranchScc0(_) | Instr::CBranchScc1(_) | Instr::CBranchVccz(_)
            | Instr::CBranchVccnz(_) | Instr::CBranchExecz(_) | Instr::CBranchExecnz(_) => {}
            Instr::Sop1 { op, d, s0 } => {
                let v = w.read_s(s0);
                match op {
                    Sop1Op::MovB32 => w.write_s(d, v),
                    Sop1Op::NotB32 => {
                        w.write_s(d, !v);
                        w.scc = !v != 0;
                    }
                    Sop1Op::AndSaveExecB32 => {
                        let old = w.exec;
                        w.exec = old & v;
                        w.write_s(d, old);
                        w.scc = w.exec != 0;
                    }
                }
            }
            Instr::Sop2 { op, d, s0, s1 } => {
                let a = w.read_s(s0);
                let b = w.read_s(s1);
                let r = match op {
                    Sop2Op::AddU32 => {
                        let (r, c) = a.overflowing_add(b);
                        w.scc = c;
                        r
                    }
                    Sop2Op::SubU32 => {
                        let (r, c) = a.overflowing_sub(b);
                        w.scc = c;
                        r
                    }
                    Sop2Op::AddI32 => {
                        let (r, c) = (a as i32).overflowing_add(b as i32);
                        w.scc = c;
                        r as u32
                    }
                    Sop2Op::SubI32 => {
                        let (r, c) = (a as i32).overflowing_sub(b as i32);
                        w.scc = c;
                        r as u32
                    }
                    Sop2Op::LshlB32 => {
                        let r = a.wrapping_shl(b & 31);
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::LshrB32 => {
                        let r = a.wrapping_shr(b & 31);
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::AshrI32 => {
                        let r = ((a as i32).wrapping_shr(b & 31)) as u32;
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::AndB32 => {
                        let r = a & b;
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::OrB32 => {
                        let r = a | b;
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::XorB32 => {
                        let r = a ^ b;
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::AndNot1B32 => {
                        let r = a & !b;
                        w.scc = r != 0;
                        r
                    }
                    Sop2Op::MulI32 => a.wrapping_mul(b),
                };
                w.write_s(d, r);
            }
            Instr::SCmp { cmp, signed, s0, s1 } => {
                let a = w.read_s(s0);
                let b = w.read_s(s1);
                w.scc = cmp_int(cmp, signed, a, b);
            }
            Instr::SLoad { width, d, sbase, offset } => {
                let base = w.s[sbase.0 as usize] as u64 | ((w.s[sbase.0 as usize + 1] as u64) << 32);
                let va = (base as i64 + offset as i64) as u64;
                let n = match width {
                    MemWidth::B32 => 1,
                    MemWidth::B64 => 2,
                    MemWidth::B128 => 4,
                };
                for k in 0..n {
                    w.s[d.0 as usize + k] = self.r32(va + k as u64 * 4);
                }
            }
            Instr::ReadFirstLane { d, s0 } => {
                let lane = w.exec.trailing_zeros().min(31) as usize;
                w.write_s(d, w.v[lane][s0.0 as usize]);
            }
            Instr::Vop1 { op, d, s0 } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let x = w.read_v(s0, lane);
                    let r = match op {
                        Vop1Op::Mov => x,
                        Vop1Op::CvtF32I32 => (x as i32 as f32).to_bits(),
                        Vop1Op::CvtF32U32 => (x as f32).to_bits(),
                        Vop1Op::CvtU32F32 => {
                            let f = f32::from_bits(x);
                            if f.is_nan() || f <= 0.0 { 0 } else if f >= 4294967296.0 { u32::MAX } else { f as u32 }
                        }
                        Vop1Op::CvtI32F32 => {
                            let f = f32::from_bits(x);
                            if f.is_nan() { 0 } else { (f as i32) as u32 }
                        }
                        Vop1Op::RcpF32 => (1.0f32 / f32::from_bits(x)).to_bits(),
                        Vop1Op::RsqF32 => (1.0f32 / f32::from_bits(x).sqrt()).to_bits(),
                        Vop1Op::SinF32 => (f32::from_bits(x) * core::f32::consts::TAU).sin().to_bits(),
                        Vop1Op::CosF32 => (f32::from_bits(x) * core::f32::consts::TAU).cos().to_bits(),
                        Vop1Op::ExpF32 => f32::from_bits(x).exp2().to_bits(),
                        Vop1Op::LogF32 => f32::from_bits(x).log2().to_bits(),
                        Vop1Op::FloorF32 => f32::from_bits(x).floor().to_bits(),
                        Vop1Op::TruncF32 => f32::from_bits(x).trunc().to_bits(),
                        Vop1Op::CvtF32F16 => 0,
                        Vop1Op::NotB32 => !x,
                    };
                    w.v[lane][d.0 as usize] = r;
                }
            }
            Instr::Vop2 { op, d, s0, s1 } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v(s0, lane);
                    let b = w.v[lane][s1.0 as usize];
                    w.v[lane][d.0 as usize] = eval_vop2(op, a, b, (w.vcc >> lane) & 1 != 0);
                }
            }
            Instr::Vop2E64 { op, d, s0, s1, s2 } => {
                let mask = s2.map(|s| w.read_s(s)).unwrap_or(w.vcc);
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v(s0, lane);
                    let b = w.read_v(s1, lane);
                    w.v[lane][d.0 as usize] = eval_vop2(op, a, b, (mask >> lane) & 1 != 0);
                }
            }
            Instr::VFmaF32 { d, s0, s1, s2, neg } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let mut a = f32::from_bits(w.read_v(s0, lane));
                    let mut b = f32::from_bits(w.read_v(s1, lane));
                    let mut c = f32::from_bits(w.read_v(s2, lane));
                    if neg[0] { a = -a; }
                    if neg[1] { b = -b; }
                    if neg[2] { c = -c; }
                    w.v[lane][d.0 as usize] = a.mul_add(b, c).to_bits();
                }
            }
            Instr::VAdd3U32 { d, s0, s1, s2 } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v(s0, lane);
                    let b = w.read_v(s1, lane);
                    let c = w.read_v(s2, lane);
                    w.v[lane][d.0 as usize] = a.wrapping_add(b).wrapping_add(c);
                }
            }
            Instr::VMulU32 { high, d, s0, s1 } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let p = (w.read_v(s0, lane) as u64) * (w.read_v(s1, lane) as u64);
                    w.v[lane][d.0 as usize] = if high { (p >> 32) as u32 } else { p as u32 };
                }
            }
            Instr::VBfeU32 { d, s0, offset, width } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let x = w.read_v(s0, lane);
                    let off = w.read_v(offset, lane) & 31;
                    let wid = w.read_v(width, lane) & 31;
                    let m = if wid == 0 { 0 } else { (1u32.wrapping_shl(wid)).wrapping_sub(1) };
                    w.v[lane][d.0 as usize] = (x >> off) & m;
                }
            }
            Instr::VBfeI32 { d, s0, offset, width } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let x = w.read_v(s0, lane);
                    let off = w.read_v(offset, lane) & 31;
                    let wid = (w.read_v(width, lane) & 31).min(32 - off);
                    let res = if wid == 0 { 0 } else { (((x << (32 - off - wid)) as i32) >> (32 - wid)) as u32 };
                    w.v[lane][d.0 as usize] = res;
                }
            }
            Instr::VMbcntLo { d, s0, s1 } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v(s0, lane);
                    let b = w.read_v(s1, lane);
                    let mask = (1u32.checked_shl(lane as u32).unwrap_or(0)).wrapping_sub(1);
                    w.v[lane][d.0 as usize] = (a & mask).count_ones().wrapping_add(b);
                }
            }
            Instr::VCmp { cmp, signed, float, d, s0, s1 } => {
                let mut mask = 0u32;
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = w.read_v(s0, lane);
                    let b = w.read_v(s1, lane);
                    let ok = if float {
                        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                        if fa.is_nan() || fb.is_nan() {
                            false
                        } else {
                            match cmp {
                                Cmp::Lt => fa < fb,
                                Cmp::Eq => fa == fb,
                                Cmp::Le => fa <= fb,
                                Cmp::Gt => fa > fb,
                                Cmp::Ne => fa != fb,
                                Cmp::Ge => fa >= fb,
                            }
                        }
                    } else {
                        cmp_int(cmp, signed, a, b)
                    };
                    if ok {
                        mask |= 1 << lane;
                    }
                }
                w.write_s(d, mask);
            }
            Instr::VCmpF32Special { ordered, d, s0, s1 } => {
                let mut mask = 0u32;
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let fa = f32::from_bits(w.read_v(s0, lane));
                    let fb = f32::from_bits(w.read_v(s1, lane));
                    let ok = if ordered { !fa.is_nan() && !fb.is_nan() } else { fa.is_nan() || fb.is_nan() };
                    if ok {
                        mask |= 1 << lane;
                    }
                }
                w.write_s(d, mask);
            }
            Instr::GlobalLoad { width, d, vaddr, saddr, offset } => {
                let n = match width {
                    MemWidth::B32 => 1,
                    MemWidth::B64 => 2,
                    MemWidth::B128 => 4,
                };
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let va = w.global_va(vaddr, saddr, offset, lane);
                    for k in 0..n {
                        w.v[lane][d.0 as usize + k] = self.r32(va + k as u64 * 4);
                    }
                }
            }
            Instr::GlobalStore { width, vaddr, vdata, saddr, offset } => {
                let n = match width {
                    MemWidth::B32 => 1,
                    MemWidth::B64 => 2,
                    MemWidth::B128 => 4,
                };
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let va = w.global_va(vaddr, saddr, offset, lane);
                    for k in 0..n {
                        self.w32(va + k as u64 * 4, w.v[lane][vdata.0 as usize + k]);
                    }
                }
            }
            Instr::GlobalAtomic { op, d, vaddr, vdata, saddr, offset } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let va = w.global_va(vaddr, saddr, offset, lane);
                    let old = self.r32(va);
                    let data = w.v[lane][vdata.0 as usize];
                    let new = match op {
                        GlobalAtomicOp::Swap => data,
                        GlobalAtomicOp::AddU32 => old.wrapping_add(data),
                        GlobalAtomicOp::MinI32 => (old as i32).min(data as i32) as u32,
                        GlobalAtomicOp::MinU32 => old.min(data),
                        GlobalAtomicOp::MaxI32 => (old as i32).max(data as i32) as u32,
                        GlobalAtomicOp::MaxU32 => old.max(data),
                        GlobalAtomicOp::AndB32 => old & data,
                        GlobalAtomicOp::OrB32 => old | data,
                        GlobalAtomicOp::XorB32 => old ^ data,
                        GlobalAtomicOp::CmpSwap => old,
                    };
                    self.w32(va, new);
                    w.v[lane][d.0 as usize] = old;
                }
            }
            Instr::DsStoreB32 { vaddr, vdata, offset } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = (w.v[lane][vaddr.0 as usize] + offset as u32) as usize;
                    lds[a..a + 4].copy_from_slice(&w.v[lane][vdata.0 as usize].to_le_bytes());
                }
            }
            Instr::DsLoadB32 { d, vaddr, offset } => {
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let a = (w.v[lane][vaddr.0 as usize] + offset as u32) as usize;
                    w.v[lane][d.0 as usize] = u32::from_le_bytes(lds[a..a + 4].try_into().unwrap());
                }
            }
            Instr::DsSwizzleSwap { d, vsrc, swap } => {
                let snap: [u32; 32] = core::array::from_fn(|l| w.v[l][vsrc.0 as usize]);
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let sl = lane ^ (swap as usize);
                    w.v[lane][d.0 as usize] = if (w.exec >> sl) & 1 != 0 { snap[sl] } else { 0 };
                }
            }
            Instr::DsSwizzleQuad { d, vsrc, quad } => {
                let snap: [u32; 32] = core::array::from_fn(|l| w.v[l][vsrc.0 as usize]);
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    let sl = (lane & !3) | (quad[lane & 3] as usize & 3);
                    w.v[lane][d.0 as usize] = if (w.exec >> sl) & 1 != 0 { snap[sl] } else { 0 };
                }
            }
            Instr::DsAtomic { .. } | Instr::CvtF32F16High { .. } | Instr::VBcntU32B32 { .. } | Instr::VDot4 { .. } => {
                panic!("unexpected gfx1151 opcode {ins:?} at byte {pc_byte:#x}");
            }
            Instr::LdsParamLoad { d, attr, chan, .. } => {
                for q in 0..4usize {
                    w.v[q][d.0 as usize] = fs_inputs[q][attr as usize][chan as usize].to_bits();
                }
            }
            Instr::VInterpP10F32 { d, attr, .. } => {
                for q in 0..4usize {
                    w.v[q][d.0 as usize] = w.v[q][attr.0 as usize];
                }
            }
            Instr::VInterpP2F32 { d, p10, .. } => {
                for q in 0..4usize {
                    w.v[q][d.0 as usize] = w.v[q][p10.0 as usize];
                }
            }
            Instr::Exp { target, chans, en, .. } => {
                let code = match target {
                    ExpTarget::Mrt(i) => i & 7,
                    ExpTarget::Pos(i) => 12 + (i & 3),
                    ExpTarget::Null => 9,
                };
                let mut vals = [[0u32; 4]; 32];
                for lane in 0..32usize {
                    if (w.exec >> lane) & 1 == 0 {
                        continue;
                    }
                    for c in 0..4 {
                        if (en >> c) & 1 != 0 {
                            vals[lane][c] = w.v[lane][chans[c].0 as usize];
                        }
                    }
                }
                w.exports.push((code, en, vals));
                w.export_execs.push(w.exec);
            }
        }
    }
}

struct GfxWave {
    s: [u32; 106],
    v: [[u32; 256]; 32],
    exec: u32,
    vcc: u32,
    scc: bool,
    idx: usize,
    done: bool,
    at_barrier: bool,
    steps: u64,
    exports: Vec<(u8, u8, [[u32; 4]; 32])>,
    export_execs: Vec<u32>,
}

impl GfxWave {
    fn new(cb0: u64, exec: u32, _tgid: [u32; 3]) -> Self {
        let mut s = [0u32; 106];
        s[0] = cb0 as u32;
        s[1] = (cb0 >> 32) as u32;
        Self {
            s,
            v: [[0; 256]; 32],
            exec,
            vcc: 0,
            scc: false,
            idx: 0,
            done: false,
            at_barrier: false,
            steps: 0,
            exports: Vec::new(),
            export_execs: Vec::new(),
        }
    }

    fn read_s(&self, src: Src) -> u32 {
        match src {
            Src::S(r) => match r {
                SReg::NULL => 0,
                SReg::VCC_LO => self.vcc,
                SReg::EXEC_LO => self.exec,
                r if r.0 < 106 => self.s[r.0 as usize],
                _ => 0,
            },
            Src::Imm(k) => k,
            Src::V(_) => 0,
        }
    }

    fn write_s(&mut self, dst: SReg, val: u32) {
        match dst {
            SReg::NULL => {}
            SReg::VCC_LO => self.vcc = val,
            SReg::EXEC_LO => self.exec = val,
            r if r.0 < 106 => self.s[r.0 as usize] = val,
            _ => {}
        }
    }

    fn read_v(&self, src: Src, lane: usize) -> u32 {
        match src {
            Src::V(r) => self.v[lane][r.0 as usize],
            other => self.read_s(other),
        }
    }

    fn global_va(&self, vaddr: VReg, saddr: SReg, offset: i16, lane: usize) -> u64 {
        let base = if saddr == SReg::NULL {
            self.v[lane][vaddr.0 as usize] as u64 | ((self.v[lane][vaddr.0 as usize + 1] as u64) << 32)
        } else {
            let sbase = self.s[saddr.0 as usize] as u64 | ((self.s[saddr.0 as usize + 1] as u64) << 32);
            sbase.wrapping_add(self.v[lane][vaddr.0 as usize] as u64)
        };
        (base as i64 + offset as i64) as u64
    }
}

fn cmp_int(cmp: Cmp, signed: bool, a: u32, b: u32) -> bool {
    if signed {
        let (ia, ib) = (a as i32, b as i32);
        match cmp {
            Cmp::Lt => ia < ib,
            Cmp::Eq => ia == ib,
            Cmp::Le => ia <= ib,
            Cmp::Gt => ia > ib,
            Cmp::Ne => ia != ib,
            Cmp::Ge => ia >= ib,
        }
    } else {
        match cmp {
            Cmp::Lt => a < b,
            Cmp::Eq => a == b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ne => a != b,
            Cmp::Ge => a >= b,
        }
    }
}

fn eval_vop2(op: Vop2Op, a: u32, b: u32, cond: bool) -> u32 {
    match op {
        Vop2Op::CndMaskB32 => if cond { b } else { a },
        Vop2Op::AddF32 => (f32::from_bits(a) + f32::from_bits(b)).to_bits(),
        Vop2Op::SubF32 => (f32::from_bits(a) - f32::from_bits(b)).to_bits(),
        Vop2Op::SubRevF32 => (f32::from_bits(b) - f32::from_bits(a)).to_bits(),
        Vop2Op::MulF32 => (f32::from_bits(a) * f32::from_bits(b)).to_bits(),
        Vop2Op::MinF32 => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            if fa.is_nan() { fb } else if fb.is_nan() { fa } else { fa.min(fb) }.to_bits()
        }
        Vop2Op::MaxF32 => {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            if fa.is_nan() { fb } else if fb.is_nan() { fa } else { fa.max(fb) }.to_bits()
        }
        Vop2Op::LshlRevB32 => b.wrapping_shl(a & 31),
        Vop2Op::LshrRevB32 => b.wrapping_shr(a & 31),
        Vop2Op::AshrRevI32 => ((b as i32).wrapping_shr(a & 31)) as u32,
        Vop2Op::AndB32 => a & b,
        Vop2Op::OrB32 => a | b,
        Vop2Op::XorB32 => a ^ b,
        Vop2Op::AddNcU32 => a.wrapping_add(b),
        Vop2Op::SubNcU32 => a.wrapping_sub(b),
        Vop2Op::SubRevNcU32 => b.wrapping_sub(a),
    }
}

#[derive(Clone, Copy)]
struct FragOut {
    killed: bool,
    rgba: [f32; 4],
}

struct SimCh {
    gpu: Gpu3D,
    gpfifo: Vec<u64>,
    userd: [u32; 64],
    get: u32,
}

impl Channel for SimCh {
    fn barrier(&mut self) {}
    fn write_entry(&mut self, slot: u32, entry: u64) {
        self.gpfifo[slot as usize] = entry;
    }
    fn write_userd(&mut self, offset: usize, v: u32) {
        self.userd[offset / 4] = v;
    }
    fn read_userd(&mut self, offset: usize) -> Result<u32, sex_satin::ring::Error> {
        Ok(self.userd[offset / 4])
    }
    fn doorbell(&mut self, _: u32) {
        let put = self.userd[USERD_GP_PUT / 4];
        while self.get != put {
            let e = self.gpfifo[self.get as usize];
            let addr = (e & 0xffff_fffc) | (((e >> 32) & 0xff) << 32);
            let words = ((e >> 42) & 0x1f_ffff) as usize;
            let mut pb = Vec::with_capacity(words);
            for k in 0..words {
                pb.push(self.gpu.r32(addr + 4 * k as u64));
            }
            self.gpu.run_push(&pb);
            self.get = (self.get + 1) % self.gpfifo.len() as u32;
            self.userd[sex_satin::ring::USERD_GP_GET / 4] = self.get;
        }
    }
}

struct Sim3DCtx {
    ch: SimCh,
    vram: Heap,
    ring: Ring,
    fence: Timeline,
}

impl Sim3DCtx {
    fn new() -> Self {
        let mut vram = Heap::new(Kind::Vram, VA, VRAM_SIZE as u64);
        let fence_va = vram.alloc(4, 256).unwrap();
        Self {
            ch: SimCh { gpu: Gpu3D::new(), gpfifo: vec![0; 64], userd: [0; 64], get: 0 },
            vram,
            ring: Ring::new(64, 0x77).unwrap(),
            fence: Timeline::new(fence_va),
        }
    }

    fn upload_bytes(&mut self, bytes: &[u8], align: u64) -> u64 {
        let va = self.vram.alloc(bytes.len() as u64, align).unwrap();
        let off = self.ch.gpu.at(va);
        self.ch.gpu.mem[off..off + bytes.len()].copy_from_slice(bytes);
        va
    }

    fn upload_u32s(&mut self, words: &[u32], align: u64) -> u64 {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.upload_bytes(&bytes, align)
    }

    fn upload_compute_rk(&mut self, k: &RadeonKernel) -> u64 {
        let va = self.upload_bytes(&k.bytes, 256);
        self.ch.gpu.programs.insert(va, CompiledProg::new(k.clone()));
        va
    }

    fn upload_gfx_rk(&mut self, p: &mut Push, sph: &Sph, k: &RadeonKernel) -> u64 {
        let va = self.vram.alloc((SPH_BYTES + k.bytes.len()) as u64, 256).unwrap();
        graphics::upload_graphics_program(p, va, sph, &k.bytes).unwrap();
        self.ch.gpu.programs.insert(va, CompiledProg::new(k.clone()));
        va
    }
}

fn dispatch_compute_qmd(
    p: &mut Push,
    k: &RadeonKernel,
    root: &mut Root,
    s: Slots,
    groups: [u32; 3],
) {
    root.set_groups(groups);
    let q = qmd::build(&qmd::Launch {
        program: s.program,
        regs: k.vgprs.max(16),
        local_size: k.local_size,
        groups,
        shared_bytes: k.shared_bytes,
        barriers: 1,
        root: s.root,
        root_bytes: abi::ROOT_SIZE,
        release: None,
    })
    .unwrap();
    push::upload_inline(p, s.root, &root.0).unwrap();
    push::upload_inline(p, s.qmd, &q.0).unwrap();
    push::dispatch(p, s.qmd).unwrap();
}

#[test]
fn heavy_3d_scene_cull_vertex_fragment_depth_and_post_checksum() {
    let scene = build_heavy_scene();
    assert!(scene.total_effective_vertices > 100_000, "scene has {} vertices", scene.total_effective_vertices);

    let shaders = compile_scene_shaders_gfx1151().expect("compile scene shaders");

    let mut cx = Sim3DCtx::new();
    let vbytes: &[u8] = unsafe {
        core::slice::from_raw_parts(
            scene.vertices.as_ptr() as *const u8,
            scene.vertices.len() * core::mem::size_of::<SceneVertex>(),
        )
    };
    let vb_va = cx.upload_bytes(vbytes, 256);
    let ib_va = cx.upload_u32s(&scene.indices, 256);

    let width = 320u32;
    let height = 240u32;
    let n_pixels = (width * height) as usize;
    let color_va = cx.vram.alloc((n_pixels * 4) as u64, 256).unwrap();
    let depth_va = cx.vram.alloc((n_pixels * 4) as u64, 256).unwrap();
    let post_va = cx.vram.alloc((n_pixels * 4) as u64, 256).unwrap();
    let chk_va = cx.upload_u32s(&[0, 0], 256);

    // 1. Compute frustum/radius cull pass over all draws
    let cull_prog = cx.upload_compute_rk(&shaders.cull);
    let cull_root_va = cx.vram.alloc(abi::ROOT_SIZE as u64, 256).unwrap();
    let cull_qmd_va = cx.vram.alloc(256, 256).unwrap();
    let mut meta = Vec::with_capacity(scene.draws.len() * 8);
    for d in &scene.draws {
        meta.extend_from_slice(&[
            d.aabb_center[0].to_bits(),
            d.aabb_center[1].to_bits(),
            d.aabb_center[2].to_bits(),
            d.aabb_radius.to_bits(),
            ((d.vertex_count * d.instance_count) as f32).to_bits(),
            0,
            0,
            0,
        ]);
    }
    let meta_va = cx.upload_u32s(&meta, 256);
    let vis_va = cx.upload_u32s(&vec![0u32; scene.draws.len()], 256);
    let vis_cnt_va = cx.upload_u32s(&[0u32], 256);

    let mut cull_root = Root::default();
    cull_root.set_buffer(0, meta_va, (meta.len() * 4) as u32).unwrap();
    cull_root.set_buffer(1, vis_va, (scene.draws.len() * 4) as u32).unwrap();
    cull_root.set_buffer(2, vis_cnt_va, 4).unwrap();
    cull_root.set_push(0, &[scene.draws.len() as u32]).unwrap();

    let mut pb_words = vec![0u32; 32768];
    let mut p = Push::new(&mut pb_words);
    push::compute_setup(
        &mut p,
        &push::ComputeSetup {
            local_memory: cx.vram.alloc(4096, 4096).unwrap(),
            local_memory_bytes: 4096,
            local_per_tpc: 0,
            max_sm_count: 40,
        },
    )
    .unwrap();
    let point1 = cx.fence.advance();
    dispatch_compute_qmd(
        &mut p,
        &shaders.cull,
        &mut cull_root,
        Slots { program: cull_prog, root: cull_root_va, qmd: cull_qmd_va },
        [1, 1, 1],
    );
    push::release_semaphore(&mut p, cx.fence.address, point1).unwrap();
    let pb1_va = cx.upload_u32s(p.words(), 256);
    cx.ring.submit_push(&mut cx.ch, pb1_va, p.len() as u32).unwrap();
    assert!(Timeline::reached(cx.ch.gpu.r32(cx.fence.address), point1));
    assert_eq!(cx.ch.gpu.r32(vis_cnt_va), scene.total_effective_vertices);
    for d in 0..scene.draws.len() {
        assert_eq!(cx.ch.gpu.r32(vis_va + 4 * d as u64), 1);
    }

    // 2. 3D Graphics pass (`0xC797` AMPERE_A + `0x80` Ampere SPH): bind RT, Z32, clear, draw all 4 meshes (102,162 verts!)
    let vs_sph = Sph::vertex(40, 2, 0b11, true, true, true, false);
    let fs_sph = Sph::fragment(0, 2, 1, true, true, true, false);
    let post_prog = cx.upload_compute_rk(&shaders.post);

    let mut pb3d_words = vec![0u32; 32768];
    let mut p3 = Push::new(&mut pb3d_words);
    graphics::init(&mut p3).unwrap();
    let vs_prog = cx.upload_gfx_rk(&mut p3, &vs_sph, &shaders.vertex);
    let fs_prog = cx.upload_gfx_rk(&mut p3, &fs_sph, &shaders.fragment);
    graphics::set_render_targets(
        &mut p3,
        Some(&ColorTarget {
            va: color_va,
            width,
            height,
            pitch: width * 4,
            format: graphics::RGBA8_UNORM,
        }),
        Some(&DepthTarget { va: depth_va, width, height, format: graphics::Z32_FLOAT }),
    )
    .unwrap();
    let bg_color = [0.06f32, 0.08, 0.14, 1.0];
    graphics::clear_surface(&mut p3, width, height, Some(bg_color), Some(1.0)).unwrap();
    graphics::set_viewport_and_scissor(
        &mut p3,
        &Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 },
    )
    .unwrap();
    graphics::set_raster_depth_blend(
        &mut p3,
        true,
        true,
        CompareOp::Less,
        CullMode::Back,
        FrontFace::CounterClockwise,
        false,
    )
    .unwrap();
    graphics::set_vertex_stream(
        &mut p3,
        0,
        vb_va,
        vbytes.len() as u32,
        core::mem::size_of::<SceneVertex>() as u32,
        false,
    )
    .unwrap();
    graphics::set_vertex_attributes(
        &mut p3,
        &[
            VertexAttr { location: 0, stream: 0, offset: 0, components: 3 },
            VertexAttr { location: 1, stream: 0, offset: 12, components: 3 },
        ],
    )
    .unwrap();
    graphics::set_index_buffer(&mut p3, ib_va, (scene.indices.len() * 4) as u32, IndexType::U32).unwrap();
    graphics::bind_shader(&mut p3, ShaderSlot::Vertex, vs_prog, shaders.vertex.vgprs).unwrap();
    graphics::bind_shader(&mut p3, ShaderSlot::Fragment, fs_prog, shaders.fragment.vgprs).unwrap();

    for draw in &scene.draws {
        let mut draw_root = Root::default();
        let push_data = [
            draw.offset_xyz[0].to_bits(),
            draw.offset_xyz[1].to_bits(),
            draw.offset_xyz[2].to_bits(),
            draw.scale.to_bits(),
            draw.base_color[0].to_bits(),
            draw.base_color[1].to_bits(),
            draw.base_color[2].to_bits(),
            draw.base_color[3].to_bits(),
            draw.instance_step_x.to_bits(),
            1.45f32.to_bits(),
            (1.45f32 * width as f32 / height as f32).to_bits(),
            0,
            0.36f32.to_bits(),
            0.80f32.to_bits(),
            (-0.48f32).to_bits(),
            draw.alpha_cutout.to_bits(),
        ];
        draw_root.set_push(0, &push_data).unwrap();
        let r_va = cx.upload_u32s(&draw_root.0, 256);
        graphics::bind_root_cb(&mut p3, ShaderSlot::Vertex, r_va, abi::ROOT_SIZE).unwrap();
        graphics::bind_root_cb(&mut p3, ShaderSlot::Fragment, r_va, abi::ROOT_SIZE).unwrap();
        graphics::draw_indexed(
            &mut p3,
            PrimitiveTopology::Triangles,
            draw.first_index,
            draw.index_count,
            draw.vertex_offset,
            draw.instance_count,
            0,
        )
        .unwrap();
    }
    let point2 = cx.fence.advance();
    graphics::release_fence(&mut p3, cx.fence.address, point2).unwrap();
    let pb2_va = cx.upload_u32s(p3.words(), 256);
    cx.ring.submit_push(&mut cx.ch, pb2_va, p3.len() as u32).unwrap();
    assert!(Timeline::reached(cx.ch.gpu.r32(cx.fence.address), point2));
    assert_eq!(cx.ch.gpu.draws_executed, scene.draws.len() as u32);
    assert!(cx.ch.gpu.triangles_rasterized > 50_000);
    assert!(cx.ch.gpu.fragments_shaded > 10_000);

    // 3. Compute post-process & checksum over the rendered 320x240 RGBA8 framebuffer
    let mut bg_packed = 0u32;
    for (k, &c) in bg_color.iter().enumerate() {
        bg_packed |= ((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) << (k * 8);
    }
    let post_root_va = cx.vram.alloc(abi::ROOT_SIZE as u64, 256).unwrap();
    let post_qmd_va = cx.vram.alloc(256, 256).unwrap();
    let mut post_root = Root::default();
    post_root.set_buffer(0, color_va, (n_pixels * 4) as u32).unwrap();
    post_root.set_buffer(1, post_va, (n_pixels * 4) as u32).unwrap();
    post_root.set_buffer(2, chk_va, 8).unwrap();
    post_root.set_push(0, &[n_pixels as u32, bg_packed]).unwrap();

    let mut pb_post = vec![0u32; 4096];
    let mut pp = Push::new(&mut pb_post);
    let point3 = cx.fence.advance();
    dispatch_compute_qmd(
        &mut pp,
        &shaders.post,
        &mut post_root,
        Slots { program: post_prog, root: post_root_va, qmd: post_qmd_va },
        [(n_pixels as u32).div_ceil(32), 1, 1],
    );
    push::release_semaphore(&mut pp, cx.fence.address, point3).unwrap();
    let pb3_va = cx.upload_u32s(pp.words(), 256);
    cx.ring.submit_push(&mut cx.ch, pb3_va, pp.len() as u32).unwrap();
    assert!(Timeline::reached(cx.ch.gpu.r32(cx.fence.address), point3));

    // Verify GPU checksum & foreground count against CPU scan of rendered color buffer
    let mut cpu_sum = 0u32;
    let mut cpu_fg = 0u32;
    for i in 0..n_pixels {
        let px = cx.ch.gpu.r32(color_va + 4 * i as u64);
        assert_eq!(cx.ch.gpu.r32(post_va + 4 * i as u64), px);
        cpu_sum = cpu_sum.wrapping_add(px);
        if px != bg_packed {
            cpu_fg += 1;
        }
    }
    assert_eq!(cx.ch.gpu.r32(chk_va), cpu_sum, "GPU checksum must match CPU");
    assert_eq!(cx.ch.gpu.r32(chk_va + 4), cpu_fg, "GPU foreground count must match CPU");
    assert!(cpu_fg > 15_000, "expected substantial 3D scene coverage, got {cpu_fg} pixels");
}

#[test]
fn graphics_depth_occlusion_and_fragment_kill_work_on_3d_sim() {
    // Compile passthrough VS + alpha-cutout FS, test Z-occlusion and OpKill across 0xC797 + SPH
    let mut vb = Builder::new();
    vb.head(op::CAPABILITY, &[1]);
    vb.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = vb.id();
    let void = vb.ty(op::TYPE_VOID, &[]);
    let fn_ty = vb.ty(op::TYPE_FUNCTION, &[void]);
    let f32_ty = vb.ty(op::TYPE_FLOAT, &[32]);
    let vec3_f32 = vb.ty(op::TYPE_VECTOR, &[f32_ty, 3]);
    let vec4_f32 = vb.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
    let p_in_v3 = vb.ty(op::TYPE_POINTER, &[storage::INPUT, vec3_f32]);
    let in_pos = vb.var(p_in_v3, storage::INPUT);
    vb.deco(op::DECORATE, &[in_pos, deco::LOCATION, 0]);
    let p_in_v4 = vb.ty(op::TYPE_POINTER, &[storage::INPUT, vec4_f32]);
    let in_col = vb.var(p_in_v4, storage::INPUT);
    vb.deco(op::DECORATE, &[in_col, deco::LOCATION, 1]);
    let p_out_v4 = vb.ty(op::TYPE_POINTER, &[storage::OUTPUT, vec4_f32]);
    let out_pos = vb.var(p_out_v4, storage::OUTPUT);
    vb.deco(op::DECORATE, &[out_pos, deco::BUILT_IN, builtin::POSITION]);
    let out_col = vb.var(p_out_v4, storage::OUTPUT);
    vb.deco(op::DECORATE, &[out_col, deco::LOCATION, 0]);
    vb.entry_point(EXEC_MODEL_VERTEX, entry, "vs", &[in_pos, in_col, out_pos, out_col]);
    let f1 = vb.constant(f32_ty, 1.0f32.to_bits());
    vb.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let l0 = vb.id();
    vb.code(op::LABEL, &[l0]);
    let p3 = vb.val(op::LOAD, vec3_f32, &[in_pos]);
    let px = vb.val(op::COMPOSITE_EXTRACT, f32_ty, &[p3, 0]);
    let py = vb.val(op::COMPOSITE_EXTRACT, f32_ty, &[p3, 1]);
    let pz = vb.val(op::COMPOSITE_EXTRACT, f32_ty, &[p3, 2]);
    let p4 = vb.val(op::COMPOSITE_CONSTRUCT, vec4_f32, &[px, py, pz, f1]);
    let c4 = vb.val(op::LOAD, vec4_f32, &[in_col]);
    vb.code(op::STORE, &[out_pos, p4]);
    vb.code(op::STORE, &[out_col, c4]);
    vb.code(op::RETURN, &[]);
    vb.code(op::FUNCTION_END, &[]);
    let vk = compile_gfx1151_stage(&vb.finish(), Some(ShaderStage::Vertex)).unwrap();

    let mut fb = Builder::new();
    fb.head(op::CAPABILITY, &[1]);
    fb.head(op::MEMORY_MODEL, &[0, 1]);
    let fe = fb.id();
    let fvoid = fb.ty(op::TYPE_VOID, &[]);
    let ffn = fb.ty(op::TYPE_FUNCTION, &[fvoid]);
    let ff32 = fb.ty(op::TYPE_FLOAT, &[32]);
    let fbool = fb.ty(op::TYPE_BOOL, &[]);
    let fvec4 = fb.ty(op::TYPE_VECTOR, &[ff32, 4]);
    let fp_in = fb.ty(op::TYPE_POINTER, &[storage::INPUT, fvec4]);
    let fin_col = fb.var(fp_in, storage::INPUT);
    fb.deco(op::DECORATE, &[fin_col, deco::LOCATION, 0]);
    let fp_out = fb.ty(op::TYPE_POINTER, &[storage::OUTPUT, fvec4]);
    let fout_col = fb.var(fp_out, storage::OUTPUT);
    fb.deco(op::DECORATE, &[fout_col, deco::LOCATION, 0]);
    fb.entry_point(EXEC_MODEL_FRAGMENT, fe, "fs", &[fin_col, fout_col]);
    fb.execution_mode(fe, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
    let half = fb.constant(ff32, 0.5f32.to_bits());
    fb.code(op::FUNCTION, &[fvoid, fe, 0, ffn]);
    let fl0 = fb.id();
    let flk = fb.id();
    let flm = fb.id();
    fb.code(op::LABEL, &[fl0]);
    let ic = fb.val(op::LOAD, fvec4, &[fin_col]);
    let ia = fb.val(op::COMPOSITE_EXTRACT, ff32, &[ic, 3]);
    let kill_cond = fb.val(op::F_ORD_LESS_THAN, fbool, &[ia, half]);
    fb.code(op::SELECTION_MERGE, &[flm, 0]);
    fb.code(op::BRANCH_CONDITIONAL, &[kill_cond, flk, flm]);
    fb.code(op::LABEL, &[flk]);
    fb.code(op::KILL, &[]);
    fb.code(op::LABEL, &[flm]);
    fb.code(op::STORE, &[fout_col, ic]);
    fb.code(op::RETURN, &[]);
    fb.code(op::FUNCTION_END, &[]);
    let fk = compile_gfx1151_stage(&fb.finish(), Some(ShaderStage::Fragment)).unwrap();

    // Vertices: [x,y,z, r,g,b,a] (stride 28 bytes):
    // Tri 0 (close, Z=0.2, red, opaque)
    // Tri 1 (farther, Z=0.8, blue, opaque) -> occluded by Tri 0!
    // Tri 2 (closest, Z=0.1, yellow, alpha=0.1) -> killed by OpKill!
    let vdata: [f32; 9 * 7] = [
        -0.8, -0.8, 0.2, 1.0, 0.0, 0.0, 1.0,
         0.8, -0.8, 0.2, 1.0, 0.0, 0.0, 1.0,
         0.0,  0.8, 0.2, 1.0, 0.0, 0.0, 1.0,
        -0.8, -0.8, 0.8, 0.0, 0.0, 1.0, 1.0,
         0.8, -0.8, 0.8, 0.0, 0.0, 1.0, 1.0,
         0.0,  0.8, 0.8, 0.0, 0.0, 1.0, 1.0,
        -0.8, -0.8, 0.1, 1.0, 1.0, 0.0, 0.1,
         0.8, -0.8, 0.1, 1.0, 1.0, 0.0, 0.1,
         0.0,  0.8, 0.1, 1.0, 1.0, 0.0, 0.1,
    ];
    let vbytes: &[u8] = unsafe { core::slice::from_raw_parts(vdata.as_ptr() as *const u8, vdata.len() * 4) };
    let mut cx = Sim3DCtx::new();
    let vb_va = cx.upload_bytes(vbytes, 256);
    let (w, h) = (16u32, 16u32);
    let color_va = cx.vram.alloc((w * h * 4) as u64, 256).unwrap();
    let depth_va = cx.vram.alloc((w * h * 4) as u64, 256).unwrap();
    let root_va = cx.upload_u32s(&Root::default().0, 256);

    let vs_sph = Sph::vertex(40, 2, 1, true, false, true, false);
    let fs_sph = Sph::fragment(0, 1, 1, true, false, true, false);
    let mut words = vec![0u32; 2048];
    let mut p = Push::new(&mut words);
    graphics::init(&mut p).unwrap();
    let vs_va = cx.upload_gfx_rk(&mut p, &vs_sph, &vk);
    let fs_va = cx.upload_gfx_rk(&mut p, &fs_sph, &fk);
    graphics::set_render_targets(
        &mut p,
        Some(&ColorTarget { va: color_va, width: w, height: h, pitch: w * 4, format: graphics::RGBA8_UNORM }),
        Some(&DepthTarget { va: depth_va, width: w, height: h, format: graphics::Z32_FLOAT }),
    )
    .unwrap();
    graphics::clear_surface(&mut p, w, h, Some([0.0, 1.0, 0.0, 1.0]), Some(1.0)).unwrap();
    graphics::set_viewport_and_scissor(
        &mut p,
        &Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 },
    )
    .unwrap();
    graphics::set_raster_depth_blend(&mut p, true, true, CompareOp::Less, CullMode::None, FrontFace::CounterClockwise, false).unwrap();
    graphics::set_vertex_stream(&mut p, 0, vb_va, vbytes.len() as u32, 28, false).unwrap();
    graphics::set_vertex_attributes(
        &mut p,
        &[
            VertexAttr { location: 0, stream: 0, offset: 0, components: 3 },
            VertexAttr { location: 1, stream: 0, offset: 12, components: 4 },
        ],
    )
    .unwrap();
    graphics::bind_shader(&mut p, ShaderSlot::Vertex, vs_va, vk.vgprs).unwrap();
    graphics::bind_shader(&mut p, ShaderSlot::Fragment, fs_va, fk.vgprs).unwrap();
    graphics::bind_root_cb(&mut p, ShaderSlot::Vertex, root_va, abi::ROOT_SIZE).unwrap();
    graphics::bind_root_cb(&mut p, ShaderSlot::Fragment, root_va, abi::ROOT_SIZE).unwrap();
    graphics::draw_arrays(&mut p, PrimitiveTopology::Triangles, 0, 9, 1, 0).unwrap();
    let pt = cx.fence.advance();
    graphics::release_fence(&mut p, cx.fence.address, pt).unwrap();
    let pb_va = cx.upload_u32s(p.words(), 256);
    cx.ring.submit_push(&mut cx.ch, pb_va, p.len() as u32).unwrap();
    assert!(Timeline::reached(cx.ch.gpu.r32(cx.fence.address), pt));

    // Center pixel (8, 8) must be RED (Tri 0 Z=0.2 beat Tri 1 Z=0.8, and Tri 2 Z=0.1 was KILLED!)
    assert_eq!(cx.ch.gpu.r32(color_va + ((8 * w + 8) * 4) as u64), 0xff00_00ff);
    // Corner pixel (0, 0) must remain cleared GREEN
    assert_eq!(cx.ch.gpu.r32(color_va), 0xff00_ff00);
}
