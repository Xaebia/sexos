// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `AMPERE_A` (`0xC797`) 3D graphics class pushbuffer & state encoding for Satin.
//!
//! Sources (all MIT-licensed and cross-checked in `tests/classes.rs`):
//! - NVIDIA `open-gpu-doc` commit `9fdf5c4062007929d9f4e6cbad9c9771fe61b880`
//!   (`clc797.h`, `clc797sph.h`, committed in `crates/sex-satin/nvidia-classes/`).
//! - Mesa 25.0.3 NVK (`src/nouveau/vulkan/nvk_shader.c`, `nvk_cmd_draw.c`,
//!   `nvk_cmd_clear.c`) for pipeline shader slot/binding-group conventions.

use crate::push::{
    Error, LAUNCH_DMA_PITCH_ONE_WORD, Push, SUBC_3D, AMPERE_A,
};
use sex_bobbin::{Kernel, Sph, SPH_BYTES};

/// `AMPERE_A` (`0xC797`) method byte offsets verified against `nvidia-classes/clc797.h`.
pub mod method {
    pub const SET_OBJECT: u32 = 0x0000;
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u32 = 0x0158;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_UPPER: u32 = 0x015c;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_LOWER: u32 = 0x0160;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_UPPER: u32 = 0x0164;
    pub const REPORT_SEMAPHORE_EXECUTE: u32 = 0x0168;

    // Inline M2M copy on SUBC_3D (`clc797.h`)
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    pub const LINE_COUNT: u32 = 0x0184;
    pub const OFFSET_OUT_UPPER: u32 = 0x0188;
    pub const OFFSET_OUT: u32 = 0x018c;
    pub const LAUNCH_DMA: u32 = 0x01b0;
    pub const LOAD_INLINE_DATA: u32 = 0x01b4;

    pub const SET_INSTANCE_COUNT: u32 = 0x0220;
    pub const SET_INDEX_BUFFER_SIZE_A: u32 = 0x0238;
    pub const SET_INDEX_BUFFER_SIZE_B: u32 = 0x023c;
    pub const SET_VERTEX_STREAM_SIZE_A: u32 = 0x0600;
    pub const SET_VERTEX_STREAM_SIZE_B: u32 = 0x0604;

    // Color target 0 (`0x0800 + j*64`)
    pub const SET_COLOR_TARGET_A: u32 = 0x0800;
    pub const SET_COLOR_TARGET_B: u32 = 0x0804;
    pub const SET_COLOR_TARGET_WIDTH: u32 = 0x0808;
    pub const SET_COLOR_TARGET_HEIGHT: u32 = 0x080c;
    pub const SET_COLOR_TARGET_FORMAT: u32 = 0x0810;
    pub const SET_COLOR_TARGET_MEMORY: u32 = 0x0814;
    pub const SET_COLOR_TARGET_THIRD_DIMENSION: u32 = 0x0818;
    pub const SET_COLOR_TARGET_ARRAY_PITCH: u32 = 0x081c;
    pub const SET_COLOR_TARGET_LAYER: u32 = 0x0820;

    // Viewport 0 (`0x0a00 + j*32`, `0x0c00 + j*16`) & Scissor 0 (`0x0e00 + j*16`)
    pub const SET_VIEWPORT_SCALE_X: u32 = 0x0a00;
    pub const SET_VIEWPORT_OFFSET_X: u32 = 0x0a0c;
    pub const SET_VIEWPORT_CLIP_HORIZONTAL: u32 = 0x0c00;
    pub const SET_VIEWPORT_CLIP_VERTICAL: u32 = 0x0c04;
    pub const SET_VIEWPORT_CLIP_MIN_Z: u32 = 0x0c08;
    pub const SET_VIEWPORT_CLIP_MAX_Z: u32 = 0x0c0c;
    pub const SET_CLEAR_RECT_HORIZONTAL: u32 = 0x0d6c;
    pub const SET_CLEAR_RECT_VERTICAL: u32 = 0x0d70;
    pub const SET_VERTEX_ARRAY_START: u32 = 0x0d74;
    pub const DRAW_VERTEX_ARRAY: u32 = 0x0d78;
    pub const SET_COLOR_CLEAR_VALUE: u32 = 0x0d80;
    pub const SET_Z_CLEAR_VALUE: u32 = 0x0d90;
    pub const SET_SCISSOR_ENABLE: u32 = 0x0e00;
    pub const SET_SCISSOR_HORIZONTAL: u32 = 0x0e04;
    pub const SET_SCISSOR_VERTICAL: u32 = 0x0e08;

    // Depth/stencil target (ZT) & surface clip
    pub const SET_ZT_A: u32 = 0x0fe0;
    pub const SET_ZT_B: u32 = 0x0fe4;
    pub const SET_ZT_FORMAT: u32 = 0x0fe8;
    pub const SET_ZT_BLOCK_SIZE: u32 = 0x0fec;
    pub const SET_ZT_ARRAY_PITCH: u32 = 0x0ff0;
    pub const SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0ff4;
    pub const SET_SURFACE_CLIP_VERTICAL: u32 = 0x0ff8;
    pub const SET_CLEAR_SURFACE_CONTROL: u32 = 0x10f8;

    // Vertex attributes (`0x1160 + i*4`) & RT/ZT select & size
    pub const SET_VERTEX_ATTRIBUTE_A: u32 = 0x1160;
    pub const SET_CT_SELECT: u32 = 0x121c;
    pub const SET_ZT_SIZE_A: u32 = 0x1228;
    pub const SET_ZT_SIZE_B: u32 = 0x122c;
    pub const SET_ZT_SIZE_C: u32 = 0x1230;
    pub const SET_ZT_SELECT: u32 = 0x1538;

    // Depth & Blend state
    pub const SET_DEPTH_TEST: u32 = 0x12cc;
    pub const SET_DEPTH_WRITE: u32 = 0x12e8;
    pub const SET_DEPTH_FUNC: u32 = 0x130c;
    pub const SET_BLEND_SEPARATE_FOR_ALPHA: u32 = 0x133c;
    pub const SET_BLEND_COLOR_OP: u32 = 0x1340;
    pub const SET_BLEND_COLOR_SOURCE_COEFF: u32 = 0x1344;
    pub const SET_BLEND_COLOR_DEST_COEFF: u32 = 0x1348;
    pub const SET_BLEND_ALPHA_OP: u32 = 0x134c;
    pub const SET_BLEND_ALPHA_SOURCE_COEFF: u32 = 0x1350;
    pub const SET_BLEND_ALPHA_DEST_COEFF: u32 = 0x1358;
    pub const SET_BLEND: u32 = 0x1360;

    // Base indices, AA, Begin/End, Index buffer, Stream instancing, Cull/Clear
    pub const SET_GLOBAL_BASE_VERTEX_INDEX: u32 = 0x1434;
    pub const SET_GLOBAL_BASE_INSTANCE_INDEX: u32 = 0x1438;
    pub const SET_ANTI_ALIAS: u32 = 0x15d0;
    pub const END: u32 = 0x1614;
    pub const BEGIN: u32 = 0x1618;
    pub const SET_INDEX_BUFFER_A: u32 = 0x17c8;
    pub const SET_INDEX_BUFFER_B: u32 = 0x17cc;
    pub const SET_INDEX_BUFFER_E: u32 = 0x17d8;
    pub const SET_INDEX_BUFFER_F: u32 = 0x17dc;
    pub const DRAW_INDEX_BUFFER: u32 = 0x17e0;
    pub const SET_VERTEX_STREAM_INSTANCE_A: u32 = 0x1880;
    pub const OGL_SET_CULL: u32 = 0x1918;
    pub const OGL_SET_FRONT_FACE: u32 = 0x191c;
    pub const OGL_SET_CULL_FACE: u32 = 0x1920;
    pub const CLEAR_SURFACE: u32 = 0x19d0;
    pub const SET_COLOR_COMPRESSION: u32 = 0x19e0;

    // Vertex streams (`0x1c00 + j*16`)
    pub const SET_VERTEX_STREAM_A_FORMAT: u32 = 0x1c00;
    pub const SET_VERTEX_STREAM_A_LOCATION_A: u32 = 0x1c04;
    pub const SET_VERTEX_STREAM_A_LOCATION_B: u32 = 0x1c08;
    pub const SET_VERTEX_STREAM_A_FREQUENCY: u32 = 0x1c0c;

    // Pipeline stage program selection (`0x2000 + 64*j`)
    pub const SET_PIPELINE_SHADER: u32 = 0x2000;
    pub const SET_PIPELINE_REGISTER_COUNT: u32 = 0x200c;
    pub const SET_PIPELINE_BINDING: u32 = 0x2010;
    pub const SET_PIPELINE_PROGRAM_ADDRESS_A: u32 = 0x2014;
    pub const SET_PIPELINE_PROGRAM_ADDRESS_B: u32 = 0x2018;
    pub const SET_PIPELINE_PROGRAM_PREFETCH: u32 = 0x201c;

    // Constant buffer selector & per-group binding (`0x2410 + 32*group`)
    pub const SET_CONSTANT_BUFFER_SELECTOR_A: u32 = 0x2380;
    pub const SET_CONSTANT_BUFFER_SELECTOR_B: u32 = 0x2384;
    pub const SET_CONSTANT_BUFFER_SELECTOR_C: u32 = 0x2388;
    pub const BIND_GROUP_CONSTANT_BUFFER: u32 = 0x2410;
}

pub const PITCH_LAYOUT: u32 = 1 << 12;
pub const RGBA8_UNORM: u32 = 0xd5;
pub const Z32_FLOAT: u32 = 0x0a;
/// `NVC797_REPORT_SEMAPHORE_EXECUTE`: `OPERATION_RELEASE` (0), `PIPELINE_LOCATION_ALL` (`0xf << 2`),
/// or single-word release (`1 << 13` / `ONE_WORD_RELEASE`).
pub const ONE_WORD_RELEASE: u32 = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PrimitiveTopology {
    Triangles = 0x0004,
    TriangleStrip = 0x0005,
}

/// `NVC797_SET_DEPTH_FUNC_V_OGL_*` (`clc797.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompareOp {
    Never = 0x0200,
    Less = 0x0201,
    Equal = 0x0202,
    LessOrEqual = 0x0203,
    Greater = 0x0204,
    NotEqual = 0x0205,
    GreaterOrEqual = 0x0206,
    Always = 0x0207,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CullMode {
    None = 0,
    Front = 0x0404,
    Back = 0x0405,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FrontFace {
    Clockwise = 0x0900,
    CounterClockwise = 0x0901,
}

/// `NVC797_SET_INDEX_BUFFER_E_INDEX_SIZE_*` (`clc797.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IndexType {
    U16 = 1,
    U32 = 2,
}

/// Pipeline slot index & `NVC797_SET_PIPELINE_SHADER_TYPE_*` (`clc797.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShaderSlot {
    Vertex = 1,
    Fragment = 5,
}

impl ShaderSlot {
    /// Mesa NVK bind-group index: VTG uses group `0`, Fragment/Pixel uses group `4`.
    pub const fn bind_group(self) -> u32 {
        match self {
            ShaderSlot::Vertex => 0,
            ShaderSlot::Fragment => 4,
        }
    }
}

/// Color target binding descriptor.
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub format: u32,
}

/// Depth target binding descriptor.
#[derive(Clone, Copy, Debug)]
pub struct DepthTarget {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
}

/// Viewport & scissor rectangle.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// Vertex attribute format encoded into `SET_VERTEX_ATTRIBUTE_A(i)` (`clc797.h`).
#[derive(Clone, Copy, Debug)]
pub struct VertexAttr {
    pub location: u32,
    pub stream: u32,
    pub offset: u32,
    /// Size in 32-bit float components (`1..=4`).
    pub components: u32,
}

/// Bind `AMPERE_A` (`0xC797`) onto `SUBC_3D` (subchannel 0).
pub fn init(p: &mut Push) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_OBJECT, &[AMPERE_A])
}

fn begin_inline_sph(p: &mut Push, dst: u64, total_bytes: usize, sph: &Sph) -> Result<(), Error> {
    p.inc(
        SUBC_3D,
        method::LINE_LENGTH_IN,
        &[total_bytes as u32, 1, (dst >> 32) as u32, dst as u32],
    )?;
    p.inc(SUBC_3D, method::LAUNCH_DMA, &[LAUNCH_DMA_PITCH_ONE_WORD])?;
    let sph_bytes = sph.to_bytes();
    let mut sph_words = [0u32; SPH_BYTES / 4];
    for (i, w) in sph_words.iter_mut().enumerate() {
        *w = u32::from_le_bytes(sph_bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    p.non_inc(SUBC_3D, method::LOAD_INLINE_DATA, &sph_words)
}

/// Upload a graphics shader (`0x80`-byte Ampere SPH + SASS code) via inline `SUBC_3D` copy.
/// Works in `#![no_std]` without heap allocation.
pub fn upload_graphics_program(
    p: &mut Push,
    dst: u64,
    sph: &Sph,
    sass: &[u8],
) -> Result<(), Error> {
    let sass_words = (sass.len() + 3) / 4;
    begin_inline_sph(p, dst, SPH_BYTES + sass_words * 4, sph)?;

    let mut chunk = [0u32; 64];
    let mut off = 0usize;
    while off < sass.len() {
        let mut n = 0usize;
        while n < chunk.len() && off < sass.len() {
            let mut b = [0u8; 4];
            let take = (sass.len() - off).min(4);
            b[..take].copy_from_slice(&sass[off..off + take]);
            chunk[n] = u32::from_le_bytes(b);
            n += 1;
            off += take;
        }
        p.non_inc(SUBC_3D, method::LOAD_INLINE_DATA, &chunk[..n])?;
    }
    Ok(())
}

/// Upload a Bobbin compute `Kernel` paired with an explicit `0x80`-byte `Sph` to `dst`.
pub fn upload_kernel(p: &mut Push, dst: u64, sph: &Sph, k: &Kernel) -> Result<(), Error> {
    upload_graphics_program(p, dst, sph, &k.bytes)
}

/// Bind color target 0 (pitch layout) and optional Z32 depth target, plus surface clip.
pub fn set_render_targets(
    p: &mut Push,
    color: Option<&ColorTarget>,
    depth: Option<&DepthTarget>,
) -> Result<(), Error> {
    let mut clip_w = 0u32;
    let mut clip_h = 0u32;
    if let Some(c) = color {
        clip_w = clip_w.max(c.width);
        clip_h = clip_h.max(c.height);
        p.inc(
            SUBC_3D,
            method::SET_COLOR_TARGET_A,
            &[
                (c.va >> 32) as u32,
                c.va as u32,
                c.pitch,
                c.height,
                c.format,
                PITCH_LAYOUT,
                1,
                0,
                0,
            ],
        )?;
        p.inc(SUBC_3D, method::SET_COLOR_COMPRESSION, &[0])?;
        p.inc(SUBC_3D, method::SET_ANTI_ALIAS, &[0])?;
        p.inc(SUBC_3D, method::SET_CT_SELECT, &[1])?;
    } else {
        p.inc(SUBC_3D, method::SET_CT_SELECT, &[0])?;
    }
    if let Some(d) = depth {
        clip_w = clip_w.max(d.width);
        clip_h = clip_h.max(d.height);
        p.inc(
            SUBC_3D,
            method::SET_ZT_A,
            &[(d.va >> 32) as u32, d.va as u32, d.format, 0, 0],
        )?;
        p.inc(
            SUBC_3D,
            method::SET_ZT_SIZE_A,
            &[d.width, d.height, 1 | (1 << 16)],
        )?;
        p.inc(SUBC_3D, method::SET_ZT_SELECT, &[1])?;
    } else {
        p.inc(SUBC_3D, method::SET_ZT_SELECT, &[0])?;
    }
    p.inc(
        SUBC_3D,
        method::SET_SURFACE_CLIP_HORIZONTAL,
        &[clip_w << 16, clip_h << 16],
    )
}

/// Clear color target 0 and/or depth buffer.
pub fn clear_surface(
    p: &mut Push,
    width: u32,
    height: u32,
    color_rgba: Option<[f32; 4]>,
    depth: Option<f32>,
) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_CLEAR_SURFACE_CONTROL, &[1 << 4])?;
    let mut flags = 0u32;
    if let Some(rgba) = color_rgba {
        p.inc(
            SUBC_3D,
            method::SET_COLOR_CLEAR_VALUE,
            &rgba.map(f32::to_bits),
        )?;
        flags |= 0x3c;
    }
    if let Some(z) = depth {
        p.inc(SUBC_3D, method::SET_Z_CLEAR_VALUE, &[z.to_bits()])?;
        flags |= 0x01;
    }
    p.inc(
        SUBC_3D,
        method::SET_CLEAR_RECT_HORIZONTAL,
        &[width << 16, height << 16],
    )?;
    if flags != 0 {
        p.immd(SUBC_3D, method::CLEAR_SURFACE, flags)?;
    }
    Ok(())
}

/// Set viewport 0 and scissor rectangle.
pub fn set_viewport_and_scissor(p: &mut Push, vp: &Viewport) -> Result<(), Error> {
    let sx = (vp.width * 0.5).to_bits();
    let sy = (-vp.height * 0.5).to_bits();
    let sz = (vp.max_depth - vp.min_depth).to_bits();
    let ox = (vp.x + vp.width * 0.5).to_bits();
    let oy = (vp.y + vp.height * 0.5).to_bits();
    let oz = vp.min_depth.to_bits();
    p.inc(SUBC_3D, method::SET_VIEWPORT_SCALE_X, &[sx, sy, sz])?;
    p.inc(SUBC_3D, method::SET_VIEWPORT_OFFSET_X, &[ox, oy, oz])?;
    let w = vp.width as u32;
    let h = vp.height as u32;
    let x0 = vp.x as u32;
    let y0 = vp.y as u32;
    p.inc(
        SUBC_3D,
        method::SET_VIEWPORT_CLIP_HORIZONTAL,
        &[
            x0 | (w << 16),
            y0 | (h << 16),
            vp.min_depth.to_bits(),
            vp.max_depth.to_bits(),
        ],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_SCISSOR_ENABLE,
        &[1, x0 | ((x0 + w) << 16), y0 | ((y0 + h) << 16)],
    )
}

/// Configure depth test/write, face culling, and alpha blending (`clc797.h` offsets).
pub fn set_raster_depth_blend(
    p: &mut Push,
    depth_test: bool,
    depth_write: bool,
    depth_op: CompareOp,
    cull: CullMode,
    front: FrontFace,
    blend_enable: bool,
) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_DEPTH_TEST, &[u32::from(depth_test)])?;
    p.inc(SUBC_3D, method::SET_DEPTH_WRITE, &[u32::from(depth_write)])?;
    p.inc(SUBC_3D, method::SET_DEPTH_FUNC, &[depth_op as u32])?;
    p.inc(
        SUBC_3D,
        method::OGL_SET_CULL,
        &[u32::from(cull != CullMode::None), front as u32, cull as u32],
    )?;
    p.inc(SUBC_3D, method::SET_BLEND_SEPARATE_FOR_ALPHA, &[1])?;
    p.inc(
        SUBC_3D,
        method::SET_BLEND_COLOR_OP,
        &[0x8006, 0x4302, 0x4303, 0x8006, 0x4001], // OGL_FUNC_ADD, SRC_ALPHA, INV_SRC_ALPHA, ADD, ONE
    )?;
    p.inc(SUBC_3D, method::SET_BLEND_ALPHA_DEST_COEFF, &[0x4303])?;
    p.inc(SUBC_3D, method::SET_BLEND, &[u32::from(blend_enable)])
}

/// Bind a vertex stream (`stream` 0..15) with stride and byte size (`clc797.h`).
pub fn set_vertex_stream(
    p: &mut Push,
    stream: u32,
    va: u64,
    bytes: u32,
    stride: u32,
    instanced: bool,
) -> Result<(), Error> {
    let base = stream * 0x10;
    let limit = va.saturating_add(bytes.saturating_sub(1) as u64);
    let format = (stride & 0xfff) | (1 << 12); // STRIDE | ENABLE_TRUE
    p.inc(
        SUBC_3D,
        method::SET_VERTEX_STREAM_A_FORMAT + base,
        &[format, (va >> 32) as u32, va as u32, u32::from(instanced)],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_VERTEX_STREAM_SIZE_A + stream * 8,
        &[(limit >> 32) as u32, limit as u32],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_VERTEX_STREAM_INSTANCE_A + stream * 4,
        &[u32::from(instanced)],
    )
}

/// Encode vertex attribute layout (`location` -> stream, byte offset, float components).
pub fn set_vertex_attributes(p: &mut Push, attrs: &[VertexAttr]) -> Result<(), Error> {
    for a in attrs {
        let bit_widths = match a.components {
            1 => 0x12, // R32
            2 => 0x04, // R32_G32
            3 => 0x02, // R32_G32_B32
            _ => 0x01, // R32_G32_B32_A32
        };
        let word = (a.stream & 0x1f)
            | ((a.offset & 0x3fff) << 7)
            | ((bit_widths & 0x3f) << 21)
            | (7 << 27); // NUM_FLOAT
        p.inc(
            SUBC_3D,
            method::SET_VERTEX_ATTRIBUTE_A + a.location * 4,
            &[word],
        )?;
    }
    Ok(())
}

/// Bind an index buffer (`clc797.h`).
pub fn set_index_buffer(
    p: &mut Push,
    va: u64,
    bytes: u32,
    ty: IndexType,
) -> Result<(), Error> {
    let limit = va.saturating_add(bytes.saturating_sub(1) as u64);
    p.inc(
        SUBC_3D,
        method::SET_INDEX_BUFFER_SIZE_A,
        &[(limit >> 32) as u32, limit as u32],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_INDEX_BUFFER_A,
        &[(va >> 32) as u32, va as u32],
    )?;
    p.inc(SUBC_3D, method::SET_INDEX_BUFFER_E, &[ty as u32])
}

/// Bind a shader stage (`Vertex` or `Fragment`) program VA (pointing at `0x80`-byte SPH) and regs.
pub fn bind_shader(
    p: &mut Push,
    slot: ShaderSlot,
    program_va: u64,
    regs: u32,
) -> Result<(), Error> {
    let off = (slot as u32) * 0x40;
    let shader_word = 1 | (((slot as u32) & 0xf) << 4);
    p.inc(SUBC_3D, method::SET_PIPELINE_SHADER + off, &[shader_word])?;
    p.inc(
        SUBC_3D,
        method::SET_PIPELINE_REGISTER_COUNT + off,
        &[regs, slot.bind_group(), (program_va >> 32) as u32, program_va as u32, 8],
    )
}

/// Bind Satin's root constant buffer (CB0) to a graphics shader stage (`clc797.h`).
pub fn bind_root_cb(p: &mut Push, slot: ShaderSlot, root_va: u64, root_bytes: u32) -> Result<(), Error> {
    p.inc(
        SUBC_3D,
        method::SET_CONSTANT_BUFFER_SELECTOR_A,
        &[(root_bytes + 0xff) & !0xff, (root_va >> 32) as u32, root_va as u32],
    )?;
    p.inc(
        SUBC_3D,
        method::BIND_GROUP_CONSTANT_BUFFER + slot.bind_group() * 0x20,
        &[1], // VALID_TRUE | SHADER_SLOT=0
    )
}

/// Draw non-indexed vertices (`glDrawArraysInstancedBaseInstance`).
pub fn draw_arrays(
    p: &mut Push,
    topo: PrimitiveTopology,
    first: u32,
    count: u32,
    instance_count: u32,
    base_instance: u32,
) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_INSTANCE_COUNT, &[instance_count])?;
    p.inc(SUBC_3D, method::SET_GLOBAL_BASE_INSTANCE_INDEX, &[base_instance])?;
    p.inc(SUBC_3D, method::BEGIN, &[topo as u32])?;
    p.inc(SUBC_3D, method::SET_VERTEX_ARRAY_START, &[first, count])?;
    p.immd(SUBC_3D, method::END, 0)
}

/// Draw indexed vertices (`glDrawElementsInstancedBaseVertexBaseInstance`).
pub fn draw_indexed(
    p: &mut Push,
    topo: PrimitiveTopology,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    instance_count: u32,
    base_instance: u32,
) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_INSTANCE_COUNT, &[instance_count])?;
    p.inc(
        SUBC_3D,
        method::SET_GLOBAL_BASE_VERTEX_INDEX,
        &[vertex_offset as u32, base_instance],
    )?;
    p.inc(SUBC_3D, method::BEGIN, &[topo as u32])?;
    p.inc(
        SUBC_3D,
        method::SET_INDEX_BUFFER_F,
        &[first_index, index_count],
    )?;
    p.immd(SUBC_3D, method::END, 0)
}

/// Emit `WAIT_FOR_IDLE` + `SET_REPORT_SEMAPHORE_*` release token on `SUBC_3D` (`clc797.h`).
/// Order: `0x0158` = payload_lo, `0x015c` = payload_hi, `0x0160` = addr_lo, `0x0164` = addr_hi,
/// `0x0168` = `ONE_WORD_RELEASE` (`1 << 13`).
pub fn release_fence(p: &mut Push, fence_va: u64, token: u32) -> Result<(), Error> {
    p.immd(SUBC_3D, method::WAIT_FOR_IDLE, 0)?;
    p.inc(
        SUBC_3D,
        method::SET_REPORT_SEMAPHORE_PAYLOAD_LOWER,
        &[token, 0, fence_va as u32, (fence_va >> 32) as u32, ONE_WORD_RELEASE],
    )
}
