// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Test only: many small versions of a refused triangle and of the refused image atomics,
//! each on a device of its own, so one run on the RTX shows which part it refuses.

use alloc::vec;
use alloc::vec::Vec;

use sex_bobbin::{samples, sm86::TexDim, Kernel, Options};

use crate::device::{Bound, Device, Error, Queue};
use crate::draw::{self, method, State, SUBC_3D};
use crate::image::Format;
use crate::push::Push;
use crate::render::{Color, Draw, Pass};
use crate::tiled::{Shape, View};

const SIDE: u32 = 64;

type Shader = fn() -> Vec<u32>;

/// What is different from the plain triangle.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Twist {
    None,
    /// Nothing drawn, only cleared.
    Clear,
    /// Header version of the vertex and of the fragment shader.
    Version(u32, u32),
    /// Bits (word, clear, set) in the vertex shader's header.
    Vertex(usize, u32, u32),
    /// The same for the fragment shader.
    Fragment(usize, u32, u32),
    /// One more method before the draw.
    Method(u32, u32),
    /// Registers of both.
    Regs(u32),
    /// Local memory given to the 3D engine.
    Local,
    /// Wait for idle and drop every shader cache first.
    Fresh,
    /// `Fresh`, and the drawing state in a submission of its own.
    Twice,
}
use Twist::*;

pub struct Triangle {
    pub name: &'static str,
    vertex: Shader,
    fragment: Shader,
    twist: Twist,
}

const fn t(name: &'static str, vertex: Shader, fragment: Shader, twist: Twist) -> Triangle {
    Triangle { name, vertex, fragment, twist }
}
const fn tiny(name: &'static str, twist: Twist) -> Triangle {
    t(name, samples::tiny_vert, samples::tiny_frag, twist)
}

const PREFETCH_V: u32 = method::SET_PIPELINE_PROGRAM_ADDRESS_A + 8 + 64;
const PREFETCH_F: u32 = method::SET_PIPELINE_PROGRAM_ADDRESS_A + 8 + 64 * 5;

pub const TRIANGLES: &[Triangle] = &[
    tiny("clear", Clear),
    tiny("tiny", None),
    t("scene_vertex", samples::scene_vert, samples::tiny_frag, None),
    t("smooth", samples::tint_vert, samples::smooth_frag, None),
    t("flat", samples::tint_vert, samples::flat_frag, None),
    t("place", samples::tint_vert, samples::place_frag, None),
    t("kill", samples::tint_vert, samples::kill_frag, None),
    t("scene", samples::scene_vert, samples::scene_frag, None),
    tiny("fresh", Fresh),
    tiny("twice", Twice),
    tiny("local", Local),
    tiny("version_3_3", Version(3, 3)),
    tiny("version_3_4", Version(3, 4)),
    tiny("version_4_3", Version(4, 3)),
    tiny("check_4_3", Method(method::CHECK_SPH_VERSION, 4 << 16 | 3)),
    tiny("check_4_4", Method(method::CHECK_SPH_VERSION, 4 << 16 | 4)),
    // Start 255, end 0: nothing is to be read back.
    tiny("no_store_req", Vertex(4, 0xff0f_f000, 0xff << 12)),
    tiny("vertex_loads", Vertex(0, 0, 1 << 26)),
    tiny("vertex_sass_0", Vertex(0, 0xf << 17, 0)),
    tiny("vertex_sass_3", Vertex(0, 0xf << 17, 3 << 17)),
    tiny("fragment_one_target", Fragment(0, 1 << 14, 0)),
    tiny("fragment_loads", Fragment(0, 0, 1 << 26)),
    tiny("fragment_sass_3", Fragment(0, 0xf << 17, 3 << 17)),
    tiny("fragment_reads_w", Fragment(5, 0, 1 << 31)),
    tiny("fragment_no_color", Fragment(18, 0xf, 0)),
    tiny("regs_64", Regs(64)),
    tiny("no_prefetch_vertex", Method(PREFETCH_V, 0)),
    tiny("no_prefetch_fragment", Method(PREFETCH_F, 0)),
];

fn both(vertex: Shader, fragment: Shader, twist: Twist) -> Result<(Kernel, Kernel), Error> {
    let (mut v, mut f) = sex_bobbin::compile_pair(&vertex(), &fragment(), &Options::default()).map_err(|_| Error::Compile)?;
    let change = |k: &mut Kernel, word: usize, clear: u32, set: u32| k.header[word] = k.header[word] & !clear | set;
    match twist {
        Version(a, b) => {
            change(&mut v, 0, 31 << 5, a << 5);
            change(&mut f, 0, 31 << 5, b << 5);
        }
        Vertex(word, clear, set) => change(&mut v, word, clear, set),
        Fragment(word, clear, set) => change(&mut f, word, clear, set),
        Regs(n) => (v.regs, f.regs) = (n, n),
        _ => {}
    }
    Ok((v, f))
}

/// Runs one: how many pixels are not the clear color.
pub fn triangle<Q: Queue>(dev: &mut Device<Q>, t: &Triangle) -> Result<u32, Error> {
    let kernels = both(t.vertex, t.fragment, t.twist)?;
    let format = Format::from_vk(37).ok_or(Error::Bindings)?;
    let target = dev.create_texture(Shape { dim: TexDim::D2, width: SIDE, height: SIDE, depth: 1, layers: 1, levels: 1, format })?;
    let vertices = dev.create_buffer(4 * 9 * 3)?;
    let corner = |x: f32, y: f32| [x, y, 0.5, 1.0, 1.0, 0.5, 0.25, 0.0, 0.0].map(f32::to_bits);
    dev.write(&vertices, 0, &[corner(-1.0, 1.0), corner(1.0, 1.0), corner(-1.0, -1.0)].concat())?;
    let pipe = dev.graphics_pipeline_from(kernels, State::default())?;
    let local = dev.create_buffer(3 << 20)?;
    let colors = [Color { target: (&target).into(), clear: Some([1f32.to_bits(), 0, 1f32.to_bits(), 1f32.to_bits()]) }];
    let pass = Pass { colors: &colors, ..Pass::default() };
    let mut push = [0u32; 17];
    for k in 0..4 {
        push[5 * k] = 1f32.to_bits();
    }
    let mut c = dev.commands();
    if t.twist == Twice {
        c.begin(&pass)?;
        c.end()?;
        dev.submit(c)?;
        c = dev.commands();
    }
    c.begin(&pass)?;
    let mut buf = [0u32; 16];
    let mut p = Push::new(&mut buf);
    match t.twist {
        Local => {
            let at = local.va.next_multiple_of(0x2_0000);
            let bytes = 2u64 << 20;
            p.inc(SUBC_3D, method::SET_SHADER_LOCAL_MEMORY_A, &[(at >> 32) as u32, at as u32, 0, bytes as u32, 0x200])?;
        }
        Fresh | Twice => {
            p.inc(SUBC_3D, method::WAIT_FOR_IDLE, &[0])?;
            p.inc(SUBC_3D, method::INVALIDATE_SHADER_CACHES, &[0x1011])?;
        }
        // Not the prefetch: the draw itself sets that.
        Method(m, v) if m != PREFETCH_V && m != PREFETCH_F => p.inc(SUBC_3D, m, &[v])?,
        _ => {}
    }
    c.words.extend_from_slice(p.words());
    if t.twist != Clear {
        c.draw(dev, &pipe, &[&[Bound::Buffer(&vertices)]], &push, Draw::vertices(3))?;
        if let Method(m, v) = t.twist {
            if m == PREFETCH_V || m == PREFETCH_F {
                // The last word of the five that `draw::shader` writes.
                let j = 64 * if m == PREFETCH_V { draw::VERTEX.shader } else { draw::PIXEL.shader };
                let head = {
                    let mut one = [0u32; 8];
                    let mut p = Push::new(&mut one);
                    p.inc(SUBC_3D, method::SET_PIPELINE_REGISTER_COUNT + j, &[0; 5])?;
                    p.words()[0]
                };
                if let Some(at) = c.words.iter().position(|w| *w == head) {
                    c.words[at + 5] = v;
                }
            }
        }
    }
    c.end()?;
    dev.submit(c)?;
    let mut got = vec![0u8; (SIDE * SIDE * 4) as usize];
    dev.read_level(&target, 0, 0, &mut got)?;
    Ok(got.chunks_exact(4).filter(|p| **p != [255, 0, 255, 255]).count() as u32)
}

fn is_atomic(b: &[u8]) -> bool {
    matches!(u16::from_le_bytes([b[0], b[1]]) & 0xfff, 0x394 | 0x396)
}

/// How many image atomics `texture_atomics.comp` has.
pub fn atomics() -> Result<usize, Error> {
    let k = sex_bobbin::compile(&samples::texture_atomics()).map_err(|_| Error::Compile)?;
    Ok(k.bytes.chunks_exact(16).filter(|b| is_atomic(b)).count())
}

#[derive(Clone, Copy, Debug)]
pub struct Atomics {
    /// The only one that runs; past the last, none does.
    pub only: Option<usize>,
    pub groups: u32,
}

/// The atomics' shader with all but one of them switched off (`@!PT`).
pub fn atomic<Q: Queue>(dev: &mut Device<Q>, a: Atomics) -> Result<u32, Error> {
    let mut kernel = sex_bobbin::compile(&samples::texture_atomics()).map_err(|_| Error::Compile)?;
    for (n, b) in kernel.bytes.chunks_exact_mut(16).filter(|b| is_atomic(b)).enumerate() {
        if a.only.is_some_and(|k| k != n) {
            b[1] |= 0xf0;
        }
    }
    let shape = |dim, [width, height, depth]: [u32; 3], layers, vk| Format::from_vk(vk).map(|format| Shape { dim, width, height, depth, layers, levels: 1, format });
    let shapes = [
        shape(TexDim::D2, [16, 8, 1], 1, 98),
        shape(TexDim::D3, [4, 4, 4], 1, 99),
        shape(TexDim::D2Array, [32, 32, 1], 2, 98),
        shape(TexDim::D1, [8, 1, 1], 1, 98),
        shape(TexDim::Cube, [4, 4, 1], 6, 98),
        shape(TexDim::D1Array, [8, 1, 1], 2, 98),
    ];
    let pipeline = dev.pipeline_from(kernel)?;
    let mut views = Vec::new();
    for s in shapes {
        let s = s.ok_or(Error::Bindings)?;
        let image = dev.create_texture(s)?;
        let dim = if s.dim.cube() { TexDim::D2Array } else { s.dim };
        views.push(dev.create_view(&image, &View { dim, ..s.whole() })?);
    }
    let out = dev.create_buffer(1 << 20)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(views.iter().map(Bound::Image));
    let mut c = dev.commands();
    for pass in 0..2 {
        c.dispatch_bound(dev, &pipeline, &[&set], &[pass], [a.groups, 1, 1])?;
    }
    dev.submit(c)?;
    Ok(0)
}
