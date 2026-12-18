// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `AMPERE_A` (`0xC797`) 3D graphics class pushbuffer & state encoding for Satin.
//!
//! Covers target/depth binding, clear surface, viewport & scissor, raster/depth/blend
//! state, vertex stream & attribute descriptors, index buffer, pipeline stage program
//! binding (Vertex + Fragment), root constant buffer binding, draw commands, and
//! render-wait/semaphore release.
//!
//! Method offsets follow NVIDIA 535.113.01 `clc797.h` / Mesa NVK (`nvk_cmd_draw.c`,
//! `nvk_cmd_clear.c`) and match `sex-gpu-nv::graphics_clear_state`.

use crate::push::{AMPERE_A, Error, Push, SUBC_3D};

/// `AMPERE_A` (`0xC797`) method byte offsets.
pub mod method {
    pub const SET_OBJECT: u32 = 0x0000;
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    pub const SET_REPORT_SEMAPHORE_A: u32 = 0x0158;
    pub const SET_REPORT_SEMAPHORE_B: u32 = 0x015c;
    pub const SET_REPORT_SEMAPHORE_C: u32 = 0x0160;
    pub const SET_REPORT_SEMAPHORE_D: u32 = 0x0164;
    pub const SET_REPORT_SEMAPHORE_D_LAUNCH: u32 = 0x0168;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u32 = 0x0158;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_UPPER: u32 = 0x015c;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_LOWER: u32 = 0x0160;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_UPPER: u32 = 0x0164;
    pub const REPORT_SEMAPHORE_EXECUTE: u32 = 0x0168;

    // Color target 0 (stride 0x40 per RT)
    pub const SET_COLOR_TARGET_A: u32 = 0x0800;
    pub const SET_COLOR_TARGET_B: u32 = 0x0804;
    pub const SET_COLOR_TARGET_WIDTH: u32 = 0x0808;
    pub const SET_COLOR_TARGET_HEIGHT: u32 = 0x080c;
    pub const SET_COLOR_TARGET_FORMAT: u32 = 0x0810;
    pub const SET_COLOR_TARGET_MEMORY: u32 = 0x0814;
    pub const SET_COLOR_TARGET_THIRD_DIMENSION: u32 = 0x0818;
    pub const SET_COLOR_TARGET_ARRAY_PITCH: u32 = 0x081c;
    pub const SET_COLOR_TARGET_LAYER: u32 = 0x0820;

    // Depth/stencil target (ZT)
    pub const SET_ZT_A: u32 = 0x0fe0;
    pub const SET_ZT_B: u32 = 0x0fe4;
    pub const SET_ZT_FORMAT: u32 = 0x0fe8;
    pub const SET_ZT_MEMORY: u32 = 0x0fec;
    pub const SET_ZT_SIZE_A: u32 = 0x1238;
    pub const SET_ZT_SIZE_B: u32 = 0x123c;
    pub const SET_ZT_SIZE_C: u32 = 0x1240;
    pub const SET_ZT_SELECT: u32 = 0x1228;

    // Surface clip, clear, CT select
    pub const SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0ff4;
    pub const SET_SURFACE_CLIP_VERTICAL: u32 = 0x0ff8;
    pub const SET_CLEAR_SURFACE_CONTROL: u32 = 0x10f8;
    pub const SET_CT_SELECT: u32 = 0x121c;
    pub const SET_CLEAR_RECT_HORIZONTAL: u32 = 0x0d6c;
    pub const SET_CLEAR_RECT_VERTICAL: u32 = 0x0d70;
    pub const SET_COLOR_CLEAR_VALUE: u32 = 0x0d80;
    pub const SET_Z_CLEAR_VALUE: u32 = 0x0d90;
    pub const CLEAR_SURFACE: u32 = 0x19d0;
    pub const SET_COLOR_COMPRESSION: u32 = 0x19e0;
    pub const SET_ANTI_ALIAS: u32 = 0x15d0;

    // Viewport 0 & Scissor 0
    pub const SET_VIEWPORT_SCALE_X: u32 = 0x0a00;
    pub const SET_VIEWPORT_OFFSET_X: u32 = 0x0a0c;
    pub const SET_VIEWPORT_CLIP_HORIZONTAL: u32 = 0x0c00;
    pub const SET_VIEWPORT_CLIP_VERTICAL: u32 = 0x0c04;
    pub const SET_VIEWPORT_CLIP_MIN_Z: u32 = 0x0c08;
    pub const SET_VIEWPORT_CLIP_MAX_Z: u32 = 0x0c0c;
    pub const SET_SCISSOR_ENABLE: u32 = 0x0e00;
    pub const SET_SCISSOR_HORIZONTAL: u32 = 0x0e04;
    pub const SET_SCISSOR_VERTICAL: u32 = 0x0e08;

    // Vertex attributes (0x1160 + 4*i) and streams (0x1c00 + 16*i)
    pub const SET_VERTEX_ATTRIBUTE_FORMAT: u32 = 0x1160;
    pub const SET_VERTEX_STREAM_SUBSTITUTE_A: u32 = 0x1c00;
    pub const SET_VERTEX_STREAM_ENABLE: u32 = 0x1c04;
    pub const SET_VERTEX_STREAM_STRIDE: u32 = 0x1c08;
    pub const SET_VERTEX_STREAM_A: u32 = 0x1c0c;
    pub const SET_VERTEX_STREAM_B: u32 = 0x1c10;
    pub const SET_VERTEX_STREAM_LIMIT_A: u32 = 0x1c14;
    pub const SET_VERTEX_STREAM_LIMIT_B: u32 = 0x1c18;
    pub const SET_VERTEX_STREAM_INSTANCE: u32 = 0x1c20;
    pub const SET_VERTEX_STREAM_STEP_RATE: u32 = 0x1c24;

    // Raster / Depth / Blend / Topology / Draw
    pub const SET_DEPTH_TEST_ENABLE: u32 = 0x1340;
    pub const SET_DEPTH_FUNC: u32 = 0x1354;
    pub const SET_DEPTH_WRITE_ENABLE: u32 = 0x1358;
    pub const SET_BLEND_ENABLE: u32 = 0x1360;
    pub const SET_BLEND_EQUATION: u32 = 0x1364;
    pub const SET_BLEND_FUNC: u32 = 0x1368;
    pub const SET_CULL_FACE_ENABLE: u32 = 0x1918;
    pub const SET_CULL_FACE: u32 = 0x191c;
    pub const SET_FRONT_FACE: u32 = 0x1920;

    pub const SET_BEGIN: u32 = 0x15e4;
    pub const SET_END: u32 = 0x15e0;
    pub const SET_VERTEX_ARRAY_START: u32 = 0x1600;
    pub const SET_VERTEX_ARRAY_COUNT: u32 = 0x1604;
    pub const SET_VERTEX_INSTANCE_COUNT: u32 = 0x1614;
    pub const SET_VERTEX_BASE_INSTANCE: u32 = 0x1618;

    pub const SET_INDEX_BUFFER_A: u32 = 0x17c8;
    pub const SET_INDEX_BUFFER_B: u32 = 0x17cc;
    pub const SET_INDEX_BUFFER_LIMIT_A: u32 = 0x17d0;
    pub const SET_INDEX_BUFFER_LIMIT_B: u32 = 0x17d4;
    pub const SET_INDEX_BUFFER_FORMAT: u32 = 0x17d8;
    pub const DRAW_INDEXED_FIRST: u32 = 0x17dc;
    pub const DRAW_INDEXED_COUNT: u32 = 0x17e0;
    pub const DRAW_INDEXED_VERTEX_OFFSET: u32 = 0x17e4;

    // Shader stage program selection (0x2000 + 0x40 * stage_idx; VS=1, FS=5)
    pub const SET_PIPELINE_ENABLE: u32 = 0x2000;
    pub const SET_PIPELINE_PROGRAM_A: u32 = 0x2004;
    pub const SET_PIPELINE_PROGRAM_B: u32 = 0x2008;
    pub const SET_PIPELINE_REGISTER_COUNT: u32 = 0x200c;

    // Constant buffer binding for graphics stages
    pub const SET_CONSTANT_BUFFER_SELECTOR_A: u32 = 0x23e0;
    pub const SET_CONSTANT_BUFFER_SELECTOR_B: u32 = 0x23e4;
    pub const SET_CONSTANT_BUFFER_SELECTOR_SIZE: u32 = 0x23e8;
    pub const BIND_GROUP_CONSTANT_BUFFER: u32 = 0x2400;
}

pub const PITCH_LAYOUT: u32 = 1 << 12;
pub const RGBA8_UNORM: u32 = 0xd5;
pub const Z32_FLOAT: u32 = 0x0a;
/// `NVC797_REPORT_SEMAPHORE_EXECUTE`: `OPERATION_RELEASE`, `DATA_SIZE_ONE_WORD`, flushes clear.
pub const ONE_WORD_RELEASE: u32 = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PrimitiveTopology {
    Triangles = 0x0004,
    TriangleStrip = 0x0005,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompareOp {
    Never = 1,
    Less = 2,
    Equal = 3,
    LessOrEqual = 4,
    Greater = 5,
    NotEqual = 6,
    GreaterOrEqual = 7,
    Always = 8,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IndexType {
    U16 = 1,
    U32 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShaderSlot {
    Vertex = 1,
    Fragment = 5,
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

/// Vertex attribute format encoded into `SET_VERTEX_ATTRIBUTE_FORMAT(i)`.
#[derive(Clone, Copy, Debug)]
pub struct VertexAttr {
    pub location: u32,
    pub stream: u32,
    pub offset: u32,
    /// Size in 32-bit components (`1..=4` for f32 vectors).
    pub components: u32,
}

/// Bind `AMPERE_A` (`0xC797`) onto `SUBC_3D` (subchannel 0).
pub fn init(p: &mut Push) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_OBJECT, &[AMPERE_A])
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
            &[(d.va >> 32) as u32, d.va as u32, d.format, PITCH_LAYOUT],
        )?;
        p.inc(
            SUBC_3D,
            method::SET_ZT_SIZE_A,
            &[d.width, d.height, 1],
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

/// Configure depth test/write, face culling, and alpha blending.
pub fn set_raster_depth_blend(
    p: &mut Push,
    depth_test: bool,
    depth_write: bool,
    depth_op: CompareOp,
    cull: CullMode,
    front: FrontFace,
    blend_enable: bool,
) -> Result<(), Error> {
    p.inc(SUBC_3D, method::SET_DEPTH_TEST_ENABLE, &[u32::from(depth_test)])?;
    p.inc(
        SUBC_3D,
        method::SET_DEPTH_FUNC,
        &[depth_op as u32, u32::from(depth_write)],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_CULL_FACE_ENABLE,
        &[u32::from(cull != CullMode::None), cull as u32, front as u32],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_BLEND_ENABLE,
        &[u32::from(blend_enable), 0x8006, 0x0302_0303],
    )
}

/// Bind a vertex stream (`stream` 0..15) with stride and byte size.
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
    p.inc(
        SUBC_3D,
        method::SET_VERTEX_STREAM_ENABLE + base,
        &[
            1,
            stride,
            (va >> 32) as u32,
            va as u32,
            (limit >> 32) as u32,
            limit as u32,
        ],
    )?;
    p.inc(
        SUBC_3D,
        method::SET_VERTEX_STREAM_INSTANCE + stream * 4,
        &[u32::from(instanced)],
    )?;
    if instanced {
        p.inc(SUBC_3D, method::SET_VERTEX_STREAM_STEP_RATE + stream * 4, &[1])?;
    }
    Ok(())
}

/// Encode vertex attribute layout (`location` -> stream, byte offset, components).
pub fn set_vertex_attributes(p: &mut Push, attrs: &[VertexAttr]) -> Result<(), Error> {
    for a in attrs {
        let word = (a.stream & 0x1f)
            | ((a.offset & 0x3fff) << 7)
            | (((a.components - 1) & 0x7) << 21)
            | (2 << 27); // FLOAT32
        p.inc(
            SUBC_3D,
            method::SET_VERTEX_ATTRIBUTE_FORMAT + a.location * 4,
            &[word],
        )?;
    }
    Ok(())
}

/// Bind an index buffer.
pub fn set_index_buffer(
    p: &mut Push,
    va: u64,
    bytes: u32,
    ty: IndexType,
) -> Result<(), Error> {
    let limit = va.saturating_add(bytes.saturating_sub(1) as u64);
    p.inc(
        SUBC_3D,
        method::SET_INDEX_BUFFER_A,
        &[
            (va >> 32) as u32,
            va as u32,
            (limit >> 32) as u32,
            limit as u32,
            ty as u32,
        ],
    )
}

/// Bind a shader stage (`Vertex` or `Fragment`) program VA and register count.
pub fn bind_shader(
    p: &mut Push,
    slot: ShaderSlot,
    program_va: u64,
    regs: u32,
) -> Result<(), Error> {
    let off = (slot as u32) * 0x40;
    p.inc(
        SUBC_3D,
        method::SET_PIPELINE_ENABLE + off,
        &[1, (program_va >> 32) as u32, program_va as u32, regs],
    )
}

/// Bind Satin's root constant buffer (CB0) to a graphics shader stage.
pub fn bind_root_cb(p: &mut Push, slot: ShaderSlot, root_va: u64, root_bytes: u32) -> Result<(), Error> {
    p.inc(
        SUBC_3D,
        method::SET_CONSTANT_BUFFER_SELECTOR_A,
        &[(root_va >> 32) as u32, root_va as u32, (root_bytes + 0xff) & !0xff],
    )?;
    p.inc(
        SUBC_3D,
        method::BIND_GROUP_CONSTANT_BUFFER + (slot as u32) * 0x20,
        &[0x11], // valid | cb index 0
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
    p.inc(SUBC_3D, method::SET_VERTEX_ARRAY_START, &[first, count])?;
    p.inc(SUBC_3D, method::SET_VERTEX_INSTANCE_COUNT, &[instance_count, base_instance])?;
    p.inc(SUBC_3D, method::SET_BEGIN, &[topo as u32])?;
    p.immd(SUBC_3D, method::SET_END, 0)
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
    p.inc(SUBC_3D, method::SET_BEGIN, &[topo as u32])?;
    p.inc(SUBC_3D, method::SET_VERTEX_INSTANCE_COUNT, &[instance_count, base_instance])?;
    p.inc(
        SUBC_3D,
        method::DRAW_INDEXED_FIRST,
        &[first_index, index_count, vertex_offset as u32],
    )?;
    p.immd(SUBC_3D, method::SET_END, 0)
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
