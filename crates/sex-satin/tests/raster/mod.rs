// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The simulated GPU's 3D engine: keeps the methods it is sent, and draws triangles with
//! what they say. Everything it needs must have been sent: a method never seen is an
//! error, not a default. The vertex and pixel programs are found through their headers in
//! memory, which are decoded here on their own.
use super::{texture, Env, Ev, Gpu, Th};
use sex_satin::draw::{self, method as m};
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Engine {
    sent: BTreeMap<u32, u32>,
    /// Constant buffers bound to each group's slot 0: address and bytes.
    bound: [Option<(u64, u32)>; 5],
    load_at: u32,
    invalidated: u32,
    pub draws: u32,
}

impl Engine {
    fn get(&self, method: u32) -> u32 {
        *self.sent.get(&method).unwrap_or_else(|| panic!("3D method {method:#x} was never sent"))
    }
    fn float(&self, method: u32) -> f32 {
        f32::from_bits(self.get(method))
    }
    /// A high and a low word.
    fn address(&self, method: u32) -> u64 {
        u64::from(self.get(method)) << 32 | u64::from(self.get(method + 4))
    }
}

pub fn method(gpu: &mut Gpu, at: u32, v: u32) {
    let e = &mut gpu.engine3d;
    if at == m::SET_OBJECT {
        assert_eq!(v, draw::AMPERE_B);
    } else {
        assert!(e.sent.contains_key(&m::SET_OBJECT), "3D methods before the class is bound");
    }
    e.sent.insert(at, v);
    const DATA: u32 = m::LOAD_CONSTANT_BUFFER_OFFSET + 4;
    const DATA_END: u32 = DATA + 60;
    const REPORT_END: u32 = m::SET_REPORT_SEMAPHORE_A + 12;
    const GROUPS: u32 = m::BIND_GROUP_CONSTANT_BUFFER;
    const GROUPS_END: u32 = GROUPS + 32 * 4;
    match at {
        m::LOAD_CONSTANT_BUFFER_OFFSET => e.load_at = v,
        DATA..=DATA_END => {
            assert!(e.load_at + 4 <= e.get(m::SET_CONSTANT_BUFFER_SELECTOR_A), "constant past its buffer");
            let to = e.address(m::SET_CONSTANT_BUFFER_SELECTOR_A + 4) + u64::from(e.load_at);
            e.load_at += 4;
            gpu.w32(to, v);
        }
        GROUPS..=GROUPS_END if (at - GROUPS) % 32 == 0 && v >> 4 == 0 => {
            let buffer = (v & 1 == 1).then(|| (e.address(m::SET_CONSTANT_BUFFER_SELECTOR_A + 4), e.get(m::SET_CONSTANT_BUFFER_SELECTOR_A)));
            assert!(buffer.is_none_or(|b| b.0 % 256 == 0), "a constant buffer's address");
            e.bound[((at - GROUPS) / 32) as usize] = buffer;
        }
        // The compute engine's lie at the same offsets.
        m::SET_REPORT_SEMAPHORE_A..=REPORT_END => gpu.method(at, v),
        m::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI => e.invalidated |= 1,
        m::INVALIDATE_SAMPLER_CACHE_NO_WFI => e.invalidated |= 2,
        m::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI => e.invalidated |= 4,
        m::CLEAR_SURFACE => clear(gpu, v),
        _ if at == m::DRAW_VERTEX_ARRAY_BEGIN_END_A + 4 => draw_all(gpu, false),
        _ if at == m::DRAW_INDEX_BUFFER_BEGIN_END_A + 4 => draw_all(gpu, true),
        _ => {}
    }
}

/// A shader program header (version 4), from memory.
pub struct Header {
    w: [u32; 32],
    fragment: bool,
}

/// What a thread of a graphics shader has besides registers.
#[derive(Clone, Default)]
pub struct Pixel {
    /// Attributes by address / 4. A vertex's own, or none for a pixel.
    pub inputs: BTreeMap<u32, u32>,
    pub outputs: BTreeMap<u32, u32>,
    pub killed: bool,
    /// The place's slopes to the right and down, for one TEX.
    pub slopes: Option<[[f32; 3]; 2]>,
    /// The triangle's vertices, their weights here, and which way it faces.
    corners: [BTreeMap<u32, u32>; 3],
    weights: [f32; 3],
    depth: f32,
    front: bool,
    at: [f32; 2],
}

impl Header {
    fn load(gpu: &Gpu, at: u64, fragment: bool) -> Header {
        assert_eq!(at % 128, 0);
        let h = Header { w: core::array::from_fn(|i| gpu.r32(at + 4 * i as u64)), fragment };
        assert_eq!((h.bits(0, 5), h.bits(5, 5), h.bits(10, 4)), if fragment { (2, 4, 5) } else { (1, 4, 1) }, "SPH type, version, stage");
        assert!(!fragment || h.bits(191, 1) == 1, "SPH error 11: the position's w is not in the header");
        h
    }
    fn bits(&self, at: usize, n: usize) -> u32 {
        self.w[at / 32] >> (at % 32) & ((1u64 << n) - 1) as u32
    }
    pub fn kills(&self) -> bool {
        self.bits(15, 1) == 1
    }
    /// ALD in a vertex shader.
    pub fn input(&self, p: &Pixel, addr: u32) -> u32 {
        assert!(!self.fragment && (0x2c0..0x300).contains(&addr), "vertex attribute {addr:#x}");
        assert_eq!(self.bits(336 + (addr as usize / 4 - 0xb0), 1), 1, "attribute {addr:#x} not in the header");
        p.inputs[&addr]
    }
    pub fn output(&self, p: &mut Pixel, addr: u32, v: u32) {
        let w = addr as usize / 4;
        let bit = match addr {
            0..0x80 => 400 + w,
            0x80..0x280 => 432 + w - 32,
            _ => panic!("output {addr:#x}"),
        };
        assert_eq!(self.bits(bit, 1), 1, "output {addr:#x} not in the header");
        assert!((self.bits(140, 8)..=self.bits(152, 8)).contains(&(w as u32)), "output {addr:#x} outside STORE_REQ");
        p.outputs.insert(addr, v);
    }
    /// IPA in a pixel shader.
    pub fn spread(&self, p: &Pixel, addr: u32, constant: bool) -> u32 {
        let w = addr as usize / 4;
        if addr == 0x3fc {
            assert!(constant);
            return if p.front { u32::MAX } else { 0 };
        }
        if (0x70..0x80).contains(&addr) {
            assert_eq!(self.bits(160 + w, 1), 1, "position not in the header");
            let over_w = (0..3).map(|k| p.weights[k] / f32::from_bits(p.corners[k][&0x7c])).sum();
            return [p.at[0], p.at[1], p.depth, over_w][w - 0x1c].to_bits();
        }
        assert!((0x80..0x280).contains(&addr), "input {addr:#x}");
        let how = self.bits(192 + 2 * (w - 32), 2);
        assert_eq!(how == 1, constant, "IPA.CONSTANT and the header");
        let v = |k: usize| *p.corners[k].get(&addr).unwrap_or_else(|| panic!("input {addr:#x} that no vertex wrote"));
        let f = |k: usize| f32::from_bits(v(k));
        match how {
            // The first vertex decides.
            1 => v(0),
            2 => {
                // Still divided by w: the shader multiplies it back.
                (0..3).map(|k| p.weights[k] / f32::from_bits(p.corners[k][&0x7c]) * f(k)).sum::<f32>().to_bits()
            }
            3 => (0..3).map(|k| p.weights[k] * f(k)).sum::<f32>().to_bits(),
            _ => panic!("input {addr:#x} not in the header"),
        }
    }
}

/// Gives a quad its slopes once all four of its pixels wait for them.
pub fn neighbours(ths: &mut [Th]) -> bool {
    let place = |t: &Th| match t.at {
        Some(Ev::Slopes { pc, place }) => Some((pc, place)),
        _ => None,
    };
    let mut moved = false;
    for quad in ths.chunks_mut(4) {
        let Some((pc, p0)) = quad.first().and_then(place) else { continue };
        let all: Vec<[f32; 3]> = quad.iter().filter_map(place).filter(|p| p.0 == pc).map(|p| p.1).collect();
        if all.len() != 4 {
            continue;
        }
        let less = |a: [f32; 3], b: [f32; 3]| core::array::from_fn(|k| a[k] - b[k]);
        for t in quad {
            t.pixel.slopes = Some([less(all[1], p0), less(all[2], p0)]);
            t.at = None;
        }
        moved = true;
    }
    moved
}

/// Where one pixel of a target is, as its registers say.
struct Target {
    va: u64,
    stride: u64,
    height: u32,
    /// GOBs down a block, or none when linear.
    block: Option<u64>,
    format: u32,
    bytes: u64,
}

impl Target {
    /// The targets the shader's locations go to.
    fn colors(e: &Engine) -> Vec<Option<Target>> {
        let select = e.get(m::SET_CT_SELECT);
        (0..select & 0xf).map(|i| Target::color(e, select >> (4 + 3 * i) & 7)).collect()
    }
    fn color(e: &Engine, i: u32) -> Option<Target> {
        let at = |k: u32| e.get(m::SET_COLOR_TARGET_A + 64 * i + 4 * k);
        let format = at(4);
        if format == 0 {
            return None;
        }
        let bytes = match format {
            0xc0 => 16,
            0xca | 0xcd => 8,
            0xd5 | 0xcf | 0xe5 => 4,
            f => panic!("color format {f:#x} is not simulated"),
        };
        let memory = at(5);
        assert_eq!((memory & 0xffff_e00f, at(6), at(8)), (0, 1, 0), "one plain layer");
        let linear = memory >> 12 & 1 == 1;
        Some(Target {
            va: e.address(m::SET_COLOR_TARGET_A + 64 * i),
            stride: if linear { u64::from(at(2)) } else { u64::from(at(2)) * bytes },
            height: at(3),
            block: (!linear).then_some(1 << (memory >> 4 & 0xf)),
            format,
            bytes,
        })
    }
    fn depth(e: &Engine) -> Option<Target> {
        if e.get(m::SET_ZT_SELECT) == 0 {
            return None;
        }
        let at = |k: u32| e.get(m::SET_ZT_A + 4 * k);
        assert_eq!((at(2), e.get(m::SET_ZT_SIZE_A + 8), e.get(m::SET_ZT_LAYER)), (0xa, 1, 0), "one layer of ZF32");
        Some(Target {
            va: e.address(m::SET_ZT_A),
            stride: u64::from(e.get(m::SET_ZT_SIZE_A)) * 4,
            height: e.get(m::SET_ZT_SIZE_A + 4),
            block: Some(1 << (at(3) >> 4 & 0xf)),
            format: 0,
            bytes: 4,
        })
    }
    fn at(&self, x: u32, y: u32) -> u64 {
        assert!(y < self.height && u64::from(x) * self.bytes < self.stride, "pixel {x}, {y} outside its target");
        let (x, y) = (u64::from(x) * self.bytes, u64::from(y));
        let Some(gobs) = self.block else { return self.va + y * self.stride + x };
        assert_eq!(self.stride % 64, 0);
        let tall = 8 * gobs;
        self.va + y / tall * tall * self.stride + x / 64 * 64 * tall + y % tall / 8 * 512 + texture::in_gob(x, y)
    }
    fn read(&self, gpu: &Gpu, x: u32, y: u32) -> [f32; 4] {
        let at = self.at(x, y);
        let f = |k: u64| f32::from_bits(gpu.r32(at + 4 * k));
        match self.format {
            0xc0 => [f(0), f(1), f(2), f(3)],
            0xe5 => [f(0), 0.0, 0.0, 1.0],
            0xd5 | 0xcf => {
                let [r, g, b, a] = gpu.r32(at).to_le_bytes().map(|b| f32::from(b) / 255.0);
                if self.format == 0xcf { [b, g, r, a] } else { [r, g, b, a] }
            }
            f => panic!("reading color format {f:#x}"),
        }
    }
    fn write(&self, gpu: &mut Gpu, x: u32, y: u32, v: [f32; 4]) {
        let at = self.at(x, y);
        match self.format {
            0xc0 => (0..4).for_each(|k| gpu.w32(at + 4 * k as u64, v[k].to_bits())),
            0xe5 => gpu.w32(at, v[0].to_bits()),
            // Integers come as they are.
            0xcd => (0..2).for_each(|k| gpu.w32(at + 4 * k as u64, v[k].to_bits())),
            0xca => (0..2).for_each(|k| {
                let half = |v: f32| u32::from(sex_bobbin::tensor::f32_to_f16(v));
                gpu.w32(at + 4 * k as u64, half(v[2 * k]) | half(v[2 * k + 1]) << 16);
            }),
            _ => {
                let [r, g, b, a] = v.map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8);
                gpu.w32(at, u32::from_le_bytes(if self.format == 0xcf { [b, g, r, a] } else { [r, g, b, a] }));
            }
        }
    }
}

/// A low and a high half: from, and up to.
fn span(v: u32) -> std::ops::Range<u32> {
    (v & 0xffff)..(v >> 16)
}

fn surface(e: &Engine) -> [std::ops::Range<u32>; 2] {
    [0, 4].map(|k| {
        let v = e.get(m::SET_SURFACE_CLIP_HORIZONTAL + k);
        (v & 0xffff)..(v & 0xffff) + (v >> 16)
    })
}

/// The samples of a pixel: where each is, in 256ths, and its place among the texels.
fn samples(e: &Engine) -> Vec<([i64; 2], [u32; 2])> {
    let count = match e.get(m::SET_ANTI_ALIAS) {
        0 => 1,
        2 => 4,
        mode => panic!("sample layout {mode} is not simulated"),
    };
    let places = e.get(m::SET_ANTI_ALIAS_SAMPLE_POSITIONS);
    assert!((1..4).all(|k| e.get(m::SET_ANTI_ALIAS_SAMPLE_POSITIONS + 4 * k) == places));
    (0..count).map(|n| ([0, 4].map(|b| i64::from(places >> (8 * n + b) & 15) * 16), [n & 1, n >> 1])).collect()
}

fn write_mask(e: &Engine, i: u32) -> u32 {
    let one = e.get(m::SET_SINGLE_CT_WRITE_CONTROL) == 1;
    e.get(m::SET_CT_WRITE + if one { 0 } else { 4 * i })
}

fn clear(gpu: &mut Gpu, what: u32) {
    let e = &gpu.engine3d;
    assert_eq!(e.get(m::SET_CLEAR_SURFACE_CONTROL), 1 << 4, "the clear rectangle, and nothing else, limits it");
    let [xs, ys] = [0, 4].map(|k| span(e.get(m::SET_CLEAR_RECT_HORIZONTAL + k)));
    let color: [f32; 4] = core::array::from_fn(|k| e.float(m::SET_COLOR_CLEAR_VALUE + 4 * k as u32));
    let i = what >> 6 & 0xf;
    let (c, z) = (Target::color(e, i), Target::depth(e));
    let mask = write_mask(e, i);
    // The rectangle counts pixels.
    let side = if samples(e).len() == 4 { 2 } else { 1 };
    let [xs, ys] = [xs, ys].map(|r| r.start * side..r.end * side);
    if what >> 2 & 0xf != 0 {
        assert_eq!((what >> 2 & 0xf, mask), (0xf, 0x1111));
        let c = c.expect("a color to clear");
        ys.clone().for_each(|y| xs.clone().for_each(|x| c.write(gpu, x, y, color)));
    }
    if what & 1 == 1 {
        let (z, v) = (z.expect("a depth to clear"), gpu.engine3d.get(m::SET_Z_CLEAR_VALUE));
        ys.for_each(|y| xs.clone().for_each(|x| gpu.w32(z.at(x, y), v)));
    }
}

/// A stage's program and what it runs with.
fn stage(gpu: &Gpu, slot: draw::Slot, kind: u32) -> Env {
    let e = &gpu.engine3d;
    let j = 64 * slot.shader;
    assert_eq!(e.get(m::SET_PIPELINE_SHADER + j), kind << 4 | 1, "shader enabled, and of its type");
    let at = e.address(m::SET_PIPELINE_PROGRAM_ADDRESS_A + j);
    assert_eq!(e.get(m::SET_PIPELINE_PROGRAM_ADDRESS_A + j - 4), slot.group, "constant buffer group");
    let (cb0, cb0_size) = e.bound[slot.group as usize].expect("constant buffer 0");
    let header = Header::load(gpu, at, kind == 5);
    Env {
        local_bytes: header.bits(32, 24),
        header: Some(header),
        prog: at + 128,
        cb0,
        cb0_size,
        regs: e.get(m::SET_PIPELINE_REGISTER_COUNT + j),
        ctaid: [0; 3],
        uses_bar: false,
    }
}

fn thread(env: &Env, lane: u32, pixel: Pixel) -> Th {
    let mut p = [false; 8];
    p[7] = true;
    Th { pixel, r: [0; 256], p, pc: env.prog, tid: [0; 3], lane, at: None, done: false, bars: 0, local: Vec::new(), cores: None }
}

fn draw_all(gpu: &mut Gpu, indexed: bool) {
    let e = &mut gpu.engine3d;
    e.draws += 1;
    let fresh = std::mem::take(&mut e.invalidated) == 7;
    for (at, want) in [
        (m::SET_RENDER_ENABLE_C, 1),
        (m::SET_RASTER_ENABLE, 1),
        (m::SET_PRIMITIVE_TOPOLOGY, 4),
        (m::SET_STENCIL_TEST, 0),
        (m::SET_ALPHA_TEST, 0),
        (m::SET_LOGIC_OP, 0),
        (m::SET_WINDOW_ORIGIN, 0),
        (m::SET_WINDOW_OFFSET_X, 0),
        (m::SET_ANTI_ALIAS_ENABLE, 1),
        (m::SET_HYBRID_ANTI_ALIAS_CONTROL, 1),
        (m::SET_SAMPLE_MASK_X0_Y0, 0xffff),
        (m::SET_CT_MRT_ENABLE, 1),
        (m::SET_VIEWPORT_SCALE_OFFSET, 1),
        (m::SET_FRONT_POLYGON_MODE, 0x1b02),
        (m::SET_PROVOKING_VERTEX, 0),
        (m::SET_SAMPLER_BINDING, 0),
        (m::SET_DA_OUTPUT, 1 << 12),
        (m::SET_DRAW_CONTROL_A, 1 << 9),
    ] {
        assert_eq!(e.get(at), want, "3D method {at:#x}");
    }
    let from = if indexed { m::DRAW_INDEX_BUFFER_BEGIN_END_A } else { m::DRAW_VERTEX_ARRAY_BEGIN_END_A };
    let (first, count, instances) = (e.get(from), e.get(from + 4), e.get(m::SET_DRAW_CONTROL_A + 4));
    // Its own pools, for as long as the draw runs.
    let pool = |at: u32| e.sent.contains_key(&at).then(|| (e.address(at), e.get(at + 8))).unwrap_or_default();
    let pools = (pool(m::SET_TEX_HEADER_POOL_A), pool(m::SET_TEX_SAMPLER_POOL_A));
    let compute = (gpu.header_pool, gpu.sampler_pool, gpu.textures_fresh);
    (gpu.header_pool, gpu.sampler_pool, gpu.textures_fresh) = (pools.0, pools.1, fresh);

    let vertex = stage(gpu, draw::VERTEX, 1);
    let pixel = stage(gpu, draw::PIXEL, 5);
    for instance in 0..instances {
        let mut corners = Vec::new();
        for n in first..first + count {
            let id = if indexed {
                let e = &gpu.engine3d;
                let size = 1u64 << e.get(m::SET_INDEX_BUFFER_E);
                assert!((u64::from(n) + 1) * size <= e.address(m::SET_INDEX_BUFFER_SIZE_A), "index past its buffer");
                let at = e.address(m::SET_INDEX_BUFFER_A) + size * u64::from(n);
                (u64::from(gpu.r32(at & !3)) >> (8 * (at & 3)) & ((1 << (8 * size)) - 1)) as u32
            } else {
                n
            };
            let inputs = BTreeMap::from([(0x2f8, instance), (0x2fc, id)]);
            let mut ths = vec![thread(&vertex, 0, Pixel { inputs, ..Pixel::default() })];
            gpu.threads(&vertex, &mut ths, &mut []);
            corners.push(ths.remove(0).pixel.outputs);
        }
        for t in corners.chunks_exact(3) {
            triangle(gpu, &pixel, [t[0].clone(), t[1].clone(), t[2].clone()]);
        }
    }
    (gpu.header_pool, gpu.sampler_pool, gpu.textures_fresh) = compute;
}

fn triangle(gpu: &mut Gpu, env: &Env, corners: [BTreeMap<u32, u32>; 3]) {
    let e = &gpu.engine3d;
    let view: [f32; 6] = core::array::from_fn(|k| e.float(m::SET_VIEWPORT_SCALE_X + 4 * k as u32));
    let swizzle = e.get(m::SET_VIEWPORT_COORDINATE_SWIZZLE);
    assert_eq!(swizzle, 0x6420, "x, y, z, w as they come");
    // Places in 256ths of a pixel, and depths.
    let mut at = [[0i64; 2]; 3];
    let mut z = [0f32; 3];
    for (k, c) in corners.iter().enumerate() {
        let p = [0x70u32, 0x74, 0x78, 0x7c].map(|a| f32::from_bits(c[&a]));
        assert!(p[3] > 0.0 && p[2] >= 0.0 && p[2] <= p[3], "clipping is not simulated: {p:?}");
        at[k] = [0, 1].map(|i| ((p[i] / p[3] * view[i] + view[3 + i]) * 256.0).round_ties_even() as i64);
        z[k] = p[2] / p[3] * view[2] + view[5];
    }
    let cross = |a: [i64; 2], b: [i64; 2], c: [i64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let area = cross(at[0], at[1], at[2]);
    if area == 0 {
        return;
    }
    // y goes down: a positive area is clockwise to the eye.
    assert_eq!(e.get(m::OGL_SET_CULL + 4), 0x901, "counterclockwise is the front");
    let front = area < 0;
    if e.get(m::OGL_SET_CULL) == 1 {
        let dropped = match e.get(m::OGL_SET_CULL + 8) {
            0x404 => front,
            0x405 => !front,
            f => panic!("cull face {f:#x}"),
        };
        if dropped {
            return;
        }
    }
    let mut limits = surface(e).to_vec();
    limits.extend([0, 4].map(|k| {
        let v = e.get(m::SET_VIEWPORT_CLIP_HORIZONTAL + k);
        (v & 0xffff)..(v & 0xffff) + (v >> 16)
    }));
    if e.get(m::SET_SCISSOR_ENABLE) == 1 {
        limits.extend([4, 8].map(|k| span(e.get(m::SET_SCISSOR_ENABLE + k))));
    }
    let allowed = |x: i64, y: i64| limits.chunks(2).all(|l| l[0].contains(&(x as u32)) && l[1].contains(&(y as u32))) && x >= 0 && y >= 0;
    let inside = |x: i64, y: i64, at_pixel: [i64; 2]| -> (bool, [f32; 3]) {
        let p = [x * 256 + at_pixel[0], y * 256 + at_pixel[1]];
        let mut all = true;
        let w = core::array::from_fn(|k| {
            let (a, b) = (at[(k + 1) % 3], at[(k + 2) % 3]);
            let side = cross(a, b, p) * area.signum();
            // Going around clockwise, a top edge goes right and a left edge goes up.
            let (dx, dy) = ((b[0] - a[0]) * area.signum(), (b[1] - a[1]) * area.signum());
            all &= side > 0 || side == 0 && (dy < 0 || dy == 0 && dx > 0);
            (side as f64 / area.abs() as f64) as f32
        });
        (all, w)
    };
    let (colors, depth) = (Target::colors(e), Target::depth(e));
    let compressed = |t: &Target| (gpu.targets.0..gpu.targets.0 + gpu.targets.1).contains(&t.va) as u32;
    for (i, c) in colors.iter().enumerate() {
        let to = e.get(m::SET_CT_SELECT) >> (4 + 3 * i) & 7;
        let one = samples(e).len() == 1;
        assert_eq!(e.get(m::SET_COLOR_COMPRESSION + 4 * to), c.as_ref().map_or(0, |c| compressed(c) & one as u32), "compression of color {to}");
    }
    if let Some(z) = &depth {
        assert_eq!(e.get(m::SET_Z_COMPRESSION), compressed(z), "compression of depth");
    }
    let samples = samples(e);
    let scale = if samples.len() == 4 { 2 } else { 1 };
    let bounds = |i: usize| {
        let all = at.map(|p| p[i]);
        let (low, high) = (all.iter().min().unwrap() >> 8, all.iter().max().unwrap() >> 8);
        (low.max(0) & !1..=high.min(0xffff)).step_by(2)
    };
    for y in bounds(1) {
        for x in bounds(0) {
            let places = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
            // Each sample's depth, where the triangle has it.
            let covered = places.map(|(x, y)| -> Vec<Option<f32>> {
                let one = |s: &([i64; 2], [u32; 2])| {
                    let (yes, w) = inside(x, y, s.0);
                    (yes && allowed(x, y)).then(|| (0..3).map(|k| w[k] * z[k]).sum())
                };
                samples.iter().map(one).collect()
            });
            if covered.iter().flatten().all(Option::is_none) {
                continue;
            }
            let mut ths: Vec<Th> = Vec::new();
            for (lane, (x, y)) in places.into_iter().enumerate() {
                let weights = inside(x, y, [128; 2]).1;
                let near = (0..3).map(|k| weights[k] * z[k]).sum();
                let p = Pixel { corners: corners.clone(), weights, depth: near, front, at: [x as f32 + 0.5, y as f32 + 0.5], ..Pixel::default() };
                ths.push(thread(env, lane as u32, p));
            }
            gpu.threads(env, &mut ths, &mut []);
            for (lane, t) in ths.iter().enumerate() {
                let (x, y) = (places[lane].0 as u32, places[lane].1 as u32);
                for (s, near) in samples.iter().zip(&covered[lane]) {
                    if let (Some(near), false) = (near, t.pixel.killed) {
                        output(gpu, env, t, *near, [x * scale + s.1[0], y * scale + s.1[1]], &colors, depth.as_ref());
                    }
                }
            }
        }
    }
}

/// Depth test, blending and the writes of one sample, at a texel of the targets.
fn output(gpu: &mut Gpu, env: &Env, t: &Th, near: f32, [x, y]: [u32; 2], colors: &[Option<Target>], depth: Option<&Target>) {
    let e = &gpu.engine3d;
    let header = env.header.as_ref().unwrap();
    let mask = header.bits(576, 32);
    let own_depth = header.bits(609, 1) == 1;
    assert_eq!(e.get(m::SET_ZCULL_BOUNDS), if own_depth { 0x11 } else { 0 });
    let z = if own_depth { f32::from_bits(t.r[mask.count_ones() as usize + 1]).clamp(0.0, 1.0) } else { near };
    if e.get(m::SET_DEPTH_TEST) == 1 {
        let d = depth.expect("a depth target to test");
        let (at, func, write) = (d.at(x, y), e.get(m::SET_DEPTH_FUNC), e.get(m::SET_DEPTH_WRITE) == 1);
        let old = f32::from_bits(gpu.r32(at));
        let order = z.partial_cmp(&old).expect("a depth that is a number") as i32;
        // NEVER, LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL, ALWAYS.
        if (func - 0x200) >> (order + 1) & 1 == 0 {
            return;
        }
        if write {
            gpu.w32(at, z.to_bits());
        }
    }
    // Registers in fours, for the locations the header names.
    let named = (0..8usize).filter(|i| mask >> (4 * i) & 0xf != 0);
    for (n, i) in named.enumerate() {
        assert_eq!(mask >> (4 * i) & 0xf, 0xf, "colors of four channels");
        let Some(Some(c)) = colors.get(i) else { continue };
        let new: [f32; 4] = core::array::from_fn(|k| f32::from_bits(t.r[4 * n + k]));
        color(gpu, c, i as u32, (x, y), new);
    }
}

fn color(gpu: &mut Gpu, c: &Target, i: u32, (x, y): (u32, u32), new: [f32; 4]) {
    let e = &gpu.engine3d;
    let writes = write_mask(e, i);
    let mut v = if e.get(m::SET_BLEND + 4 * i) == 0 {
        new
    } else {
        let at = |k: u32| e.get(m::SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA + 32 * i + 4 * k);
        assert_eq!((e.get(m::SET_BLEND_STATE_PER_TARGET), at(0), at(1), at(4)), (1, 1, 0x8006, 0x8006), "ADD, alpha apart");
        let old = c.read(gpu, x, y);
        let factor = |f: u32, k: usize| match f {
            0x4000 => 0.0,
            0x4001 => 1.0,
            0x4300 => new[k],
            0x4301 => 1.0 - new[k],
            0x4302 => new[3],
            0x4303 => 1.0 - new[3],
            0x4304 => old[3],
            0x4305 => 1.0 - old[3],
            0x4306 => old[k],
            0x4307 => 1.0 - old[k],
            f => panic!("blend factor {f:#x}"),
        };
        core::array::from_fn(|k| {
            let (s, d) = if k < 3 { (at(2), at(3)) } else { (at(5), at(6)) };
            new[k] * factor(s, k) + old[k] * factor(d, k)
        })
    };
    if writes != 0x1111 {
        let old = c.read(gpu, x, y);
        (0..4).filter(|k| writes >> (4 * k) & 1 == 0).for_each(|k| v[k] = old[k]);
    }
    c.write(gpu, x, y, v);
}

/// Everything [`sex_satin::draw_check`] draws, and compute work before and after it.
#[test]
fn triangles_come_out_as_vulkan_says() {
    use sex_satin::{device::Device, draw_check, push::ComputeSetup};
    let setup = ComputeSetup { local_memory: super::VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(super::SimQueue(Gpu::new()), super::VA, 4 << 20, setup).unwrap();
    let before = {
        // The texture pools stay.
        let s = dev.create_sampler(&sex_satin::image::Sampler::NEAREST).unwrap();
        dev.destroy_sampler(s);
        dev.used()
    };
    for _ in 0..2 {
        assert_eq!(draw_check::run(&mut dev).unwrap(), draw_check::Wrong::default());
        assert_eq!(dev.used(), before, "all memory back");
    }
    assert_eq!(dev.queue.0.engine3d.draws, 14);
}

/// The same for a pipeline that draws.
#[test]
fn a_running_picture_gets_other_shaders_between_frames() {
    use sex_bobbin::samples;
    use sex_satin::{device::Device, draw::State, image::Format, live, push::ComputeSetup, render::*, tiled::Shape};
    let setup = ComputeSetup { local_memory: super::VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(super::SimQueue(Gpu::new()), super::VA, 4 << 20, setup).unwrap();
    let shape = Shape { dim: sex_bobbin::sm86::TexDim::D2, width: 32, height: 32, depth: 1, layers: 1, levels: 1, format: Format::from_vk(37).unwrap() };
    let target = dev.create_texture(shape).unwrap();
    // One triangle over the lower left half.
    let corner = |x: f32, y: f32| [x, y, 0.5, 1.0, 0.25, 0.5, 1.0, 0.0, 0.0].map(f32::to_bits);
    let data: Vec<u32> = [corner(-1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0)].concat();
    let vertices = dev.create_buffer(4 * data.len() as u64).unwrap();
    dev.write(&vertices, 0, &data).unwrap();
    let source = live::Shaders { vertex: samples::scene_vert(), fragment: samples::scene_frag(), state: State::default() };
    let mut it: live::Live<GraphicsPipeline> = live::Live::new(&mut dev, source.clone()).unwrap();
    let mut push = [0u32; 17];
    (0..4).for_each(|k| push[5 * k] = 1f32.to_bits());
    let (mut first, mut frames) = (None, 0);
    while !it.settled() {
        it.step(&mut dev).unwrap();
        let mut c = dev.commands();
        it.record(&mut dev, &mut c, |c, dev, p| {
            c.begin(&Pass { colors: &[Color { target: (&target).into(), clear: Some([0; 4]) }], ..Pass::default() })?;
            c.draw(dev, p, &[&[sex_satin::device::Bound::Buffer(&vertices)]], &push, Draw::vertices(3))?;
            c.end()
        })
        .unwrap();
        dev.submit(c).unwrap();
        it.after(&mut dev).unwrap();
        let mut got = vec![0u8; 32 * 32 * 4];
        dev.read_level(&target, 0, 0, &mut got).unwrap();
        assert_eq!(got[4 * 32 * 31..][..4], [64, 128, 255, 255], "the lower left corner");
        assert_eq!(got[4 * 31..][..4], [0; 4], "the upper right one");
        assert_eq!(*first.get_or_insert(got.clone()), got);
        frames += 1;
        assert!(frames < 2000);
    }
    let broken = live::Shaders { fragment: samples::textured_frag(), ..source };
    assert!(it.replace(&mut dev, broken).is_err() && it.settled());
    it.destroy(&mut dev).unwrap();
}
