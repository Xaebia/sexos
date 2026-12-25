// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The 3D engine: how a triangle gets from Satin's API to the GPU's `AMPERE_B` class.
//!
//! Method offsets and values are NVIDIA's `clc797.h` (MIT; `tests/classes.rs` checks them
//! against it); which of them a driver sets, and to what, follows Mesa's NVK
//! (`nvk_cmd_draw.c`, `nvk_shader.c`, MIT). NVK runs small programs on the GPU's front end
//! for some of this. Satin knows everything when it records, so it writes the methods
//! itself.
//!
//! Shaders fetch their own vertices from buffers. Each stage has its own root table as
//! constant buffer 0, written through the command stream, so draws need no wait between
//! them.

use alloc::vec::Vec;

use crate::image::{Format, Num, Pack};
use crate::push::{Error, Push};

/// RM class for drawing on GA10x.
pub const AMPERE_B: u32 = 0xc797;
/// The subchannel Satin binds it to, as NVK.
pub const SUBC_3D: u32 = 0;

macro_rules! methods {
    ($($name:ident = $at:literal,)*) => {
        /// Offsets; an array's is its first element's.
        pub mod method {
            $(pub const $name: u32 = $at;)*
            pub const ALL: &[(&str, u32)] = &[$((stringify!($name), $at),)*];
        }
    };
}
methods! {
    SET_OBJECT = 0x0000,
    WAIT_FOR_IDLE = 0x0110,
    SET_ALIASED_LINE_WIDTH_ENABLE = 0x020c,
    SET_API_MANDATED_EARLY_Z = 0x0210,
    SET_L2_CACHE_CONTROL_FOR_ROP_PREFETCH_READ_REQUESTS = 0x0218,
    INVALIDATE_SHADER_CACHES = 0x021c,
    SET_INDEX_BUFFER_SIZE_A = 0x0238,
    SET_ROOT_TABLE_VISIBILITY = 0x0240,
    SET_DRAW_CONTROL_A = 0x0260,
    DRAW_INDEX_BUFFER_BEGIN_END_A = 0x0268,
    DRAW_VERTEX_ARRAY_BEGIN_END_A = 0x0270,
    SET_VARIABLE_PIXEL_RATE_SHADING_TABLE_SELECT = 0x02cc,
    SET_ROOT_TABLE_PREFETCH = 0x02d0,
    SET_PS_OUTPUT_SAMPLE_MASK_USAGE = 0x0300,
    SET_RENDER_ENABLE_CONTROL = 0x030c,
    SET_TESSELLATION_PARAMETERS = 0x0320,
    SET_SUBTILING_PERF_KNOB_A = 0x0360,
    SET_RASTER_ENABLE = 0x037c,
    SET_RASTER_INPUT = 0x0740,
    SET_STREAM_OUTPUT = 0x0744,
    SET_HYBRID_ANTI_ALIAS_CONTROL = 0x0754,
    SET_SHADER_LOCAL_MEMORY_WINDOW = 0x077c,
    SET_SHADER_LOCAL_MEMORY_A = 0x0790,
    SET_COLOR_TARGET_A = 0x0800,
    SET_VIEWPORT_SCALE_X = 0x0a00,
    SET_VIEWPORT_COORDINATE_SWIZZLE = 0x0a18,
    SET_VIEWPORT_CLIP_HORIZONTAL = 0x0c00,
    SET_API_VISIBLE_CALL_LIMIT = 0x0d64,
    SET_STATISTICS_COUNTER = 0x0d68,
    SET_CLEAR_RECT_HORIZONTAL = 0x0d6c,
    SET_VIEWPORT_Z_CLIP = 0x0d7c,
    SET_COLOR_CLEAR_VALUE = 0x0d80,
    SET_Z_CLEAR_VALUE = 0x0d90,
    SET_SHADER_CACHE_CONTROL = 0x0d94,
    SET_REDUCE_COLOR_THRESHOLDS_ENABLE = 0x0d9c,
    INVALIDATE_SHADER_CACHES_NO_WFI = 0x0da4,
    SET_FRONT_POLYGON_MODE = 0x0dac,
    SET_POLY_SMOOTH = 0x0db4,
    SET_POLY_OFFSET_POINT = 0x0dc0,
    SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY = 0x0de8,
    SET_WINDOW_OFFSET_X = 0x0df8,
    SET_SCISSOR_ENABLE = 0x0e00,
    SET_POST_Z_PS_IMASK = 0x0f1c,
    SET_SINGLE_CT_WRITE_CONTROL = 0x0f90,
    SET_CT_MRT_ENABLE = 0x0fac,
    SET_SAMPLE_MASK_X0_Y0 = 0x0fbc,
    SET_BLEND_OPT_CONTROL = 0x0fdc,
    SET_ZT_A = 0x0fe0,
    SET_SURFACE_CLIP_HORIZONTAL = 0x0ff4,
    SET_L2_CACHE_CONTROL_FOR_VAF_REQUESTS = 0x1000,
    SET_CLEAR_SURFACE_CONTROL = 0x10f8,
    SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_READ_REQUESTS = 0x10fc,
    SET_VERTEX_ID_BASE = 0x1118,
    SET_STENCIL_COMPRESSION = 0x111c,
    SET_POST_PS_INITIAL_COVERAGE = 0x1138,
    SET_FILL_VIA_TRIANGLE = 0x113c,
    SET_BLEND_PER_FORMAT_ENABLE = 0x1140,
    FLUSH_PENDING_WRITES = 0x1144,
    SET_CONSERVATIVE_RASTER = 0x1148,
    SET_MESH_CONTROL = 0x114c,
    SET_ANTI_ALIAS_SAMPLE_POSITIONS = 0x11e0,
    SET_OFFSET_RENDER_TARGET_INDEX = 0x11f0,
    SET_ZT_SPARSE = 0x1208,
    SET_CT_SELECT = 0x121c,
    SET_ZT_SIZE_A = 0x1228,
    SET_SAMPLER_BINDING = 0x1234,
    INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI = 0x1288,
    SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_READ_REQUESTS = 0x1290,
    SET_DEPTH_TEST = 0x12cc,
    SET_SHADE_MODE = 0x12d4,
    SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_WRITE_REQUESTS = 0x12d8,
    SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_WRITE_REQUESTS = 0x12dc,
    SET_BLEND_STATE_PER_TARGET = 0x12e4,
    SET_DEPTH_WRITE = 0x12e8,
    SET_ALPHA_TEST = 0x12ec,
    SET_DEPTH_FUNC = 0x130c,
    SET_BLEND_SEPARATE_FOR_ALPHA = 0x133c,
    SET_SINGLE_ROP_CONTROL = 0x135c,
    SET_BLEND = 0x1360,
    SET_STENCIL_TEST = 0x1380,
    SET_PS_SATURATE = 0x13a8,
    SET_WINDOW_ORIGIN = 0x13ac,
    SET_LINE_WIDTH_FLOAT = 0x13b0,
    SET_LINE_MULTISAMPLE_OVERRIDE = 0x1418,
    INVALIDATE_SAMPLER_CACHE_NO_WFI = 0x1424,
    INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI = 0x1428,
    SET_GLOBAL_BASE_VERTEX_INDEX = 0x1434,
    SET_GLOBAL_BASE_INSTANCE_INDEX = 0x1438,
    SET_PS_WARP_WATERMARKS = 0x1450,
    SET_PS_REGISTER_WATERMARKS = 0x1454,
    SET_USER_CLIP_ENABLE = 0x1510,
    SET_ZPASS_PIXEL_COUNT = 0x1514,
    SET_POINT_SIZE = 0x1518,
    SET_POINT_SPRITE = 0x1520,
    SET_ANTI_ALIAS_ENABLE = 0x1534,
    SET_ZT_SELECT = 0x1538,
    SET_ANTI_ALIAS_ALPHA_CONTROL = 0x153c,
    SET_RENDER_ENABLE_C = 0x1558,
    SET_TEX_SAMPLER_POOL_A = 0x155c,
    SET_ANTI_ALIASED_LINE = 0x1570,
    SET_TEX_HEADER_POOL_A = 0x1574,
    SET_ACTIVE_ZCULL_REGION = 0x1590,
    SET_TWO_SIDED_STENCIL_TEST = 0x1594,
    SET_RT_LAYER = 0x15cc,
    SET_ANTI_ALIAS = 0x15d0,
    SET_EDGE_FLAG = 0x15e4,
    SET_POINT_SPRITE_SELECT = 0x1604,
    SET_ATTRIBUTE_DEFAULT = 0x1610,
    SET_DA_PRIMITIVE_RESTART = 0x1644,
    SET_DA_OUTPUT = 0x164c,
    SET_ANTI_ALIASED_POINT = 0x1658,
    SET_POINT_CENTER_MODE = 0x165c,
    SET_LINE_STIPPLE = 0x166c,
    SET_PROVOKING_VERTEX = 0x1684,
    SET_TWO_SIDED_LIGHT = 0x1688,
    CHECK_SPH_VERSION = 0x16a8,
    SET_ALPHA_TO_COVERAGE_OVERRIDE = 0x16b4,
    CHECK_AAM_VERSION = 0x1794,
    SET_ZT_LAYER = 0x179c,
    SET_INDEX_BUFFER_A = 0x17c8,
    SET_INDEX_BUFFER_E = 0x17d8,
    SET_ATTRIBUTE_POINT_SIZE = 0x1910,
    OGL_SET_CULL = 0x1918,
    SET_VIEWPORT_PIXEL = 0x1924,
    SET_VIEWPORT_SCALE_OFFSET = 0x192c,
    SET_VIEWPORT_CLIP_CONTROL = 0x193c,
    SET_PRIMITIVE_TOPOLOGY_CONTROL = 0x1948,
    SET_WINDOW_CLIP_ENABLE = 0x194c,
    SET_ZCULL_BOUNDS = 0x196c,
    SET_ZCULL = 0x1968,
    SET_PRIMITIVE_TOPOLOGY = 0x1970,
    SET_CLIP_ID_TEST = 0x197c,
    SET_DEPTH_BOUNDS_TEST = 0x19bc,
    SET_BLEND_FLOAT_OPTION = 0x19c0,
    SET_LOGIC_OP = 0x19c4,
    SET_Z_COMPRESSION = 0x19cc,
    CLEAR_SURFACE = 0x19d0,
    SET_COLOR_COMPRESSION = 0x19e0,
    SET_CT_WRITE = 0x1a00,
    SET_VERTEX_STREAM_A_FORMAT = 0x1c00,
    SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA = 0x1e00,
    SET_REPORT_SEMAPHORE_A = 0x1b00,
    SET_PIPELINE_SHADER = 0x2000,
    SET_PIPELINE_REGISTER_COUNT = 0x200c,
    SET_PIPELINE_PROGRAM_ADDRESS_A = 0x2014,
    SET_CONSTANT_BUFFER_SELECTOR_A = 0x2380,
    LOAD_CONSTANT_BUFFER_OFFSET = 0x238c,
    BIND_GROUP_CONSTANT_BUFFER = 0x2410,
    SET_COLOR_CLAMP = 0x2600,
    SET_VARIABLE_PIXEL_RATE_SHADING_CONTROL = 0x2a00,
}
use method::*;

/// Pipeline slots, and the constant-buffer group each reads (NVK's choice).
pub const VERTEX: Slot = Slot { shader: 1, group: 0 };
pub const PIXEL: Slot = Slot { shader: 5, group: 4 };

#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub shader: u32,
    pub group: u32,
}

const F1: u32 = 0x3f80_0000;
const POLICY_EVICT_NORMAL: u32 = 1 << 4;
/// Where the samples are, in sixteenths of a pixel, x before y from the lowest bits up.
/// A single one is in the pixel's middle, four where Vulkan's standard has them: (6, 2),
/// (14, 6), (2, 10) and (10, 14).
const CENTERS: u32 = 0x8888_8888;
const FOUR: u32 = 0xeaa2_6e26;

/// State that no Satin draw changes; (method, value).
pub const FIXED: &[(u32, u32)] = &[
    (SET_RENDER_ENABLE_C, 1),
    (SET_RENDER_ENABLE_CONTROL, 0),
    (SET_TESSELLATION_PARAMETERS, 1 << 8),
    (SET_STENCIL_COMPRESSION, 0),
    (SET_ALIASED_LINE_WIDTH_ENABLE, 1),
    (SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, 0),
    (SET_DA_PRIMITIVE_RESTART, 0),
    (SET_BLEND_SEPARATE_FOR_ALPHA, 1),
    (SET_BLEND_STATE_PER_TARGET, 1),
    (SET_SINGLE_ROP_CONTROL, 0),
    (SET_TWO_SIDED_STENCIL_TEST, 1),
    (SET_ALPHA_TO_COVERAGE_OVERRIDE, 1),
    (SET_SHADE_MODE, 0x1d01), // OGL_SMOOTH
    (SET_API_VISIBLE_CALL_LIMIT, 8), // 128
    (SET_REDUCE_COLOR_THRESHOLDS_ENABLE, 0),
    (SET_SHADER_CACHE_CONTROL, 0),
    // CURRENT and OLDEST_SUPPORTED.
    (CHECK_SPH_VERSION, 3 << 16 | 3),
    (CHECK_AAM_VERSION, 2 << 16 | 2),
    (SET_L2_CACHE_CONTROL_FOR_VAF_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_L2_CACHE_CONTROL_FOR_ROP_PREFETCH_READ_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_READ_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_READ_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_WRITE_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_WRITE_REQUESTS, POLICY_EVICT_NORMAL),
    (SET_BLEND_PER_FORMAT_ENABLE, 1 << 4),
    (SET_BLEND_OPT_CONTROL, 1),
    (SET_BLEND_FLOAT_OPTION, 1),
    // Attributes nobody wrote read 0, 0, 0, 1.
    (SET_ATTRIBUTE_DEFAULT, 0xe),
    // gl_VertexIndex starts at the first vertex of the draw, not at 0.
    (SET_DA_OUTPUT, 1 << 12),
    (SET_GLOBAL_BASE_VERTEX_INDEX, 0),
    (SET_GLOBAL_BASE_INSTANCE_INDEX, 0),
    (SET_VERTEX_ID_BASE, 0),
    (SET_PS_OUTPUT_SAMPLE_MASK_USAGE, 3),
    (SET_ALPHA_TEST, 0),
    (SET_TWO_SIDED_LIGHT, 0),
    (SET_COLOR_CLAMP, 1),
    (SET_PS_SATURATE, 0),
    (SET_ZPASS_PIXEL_COUNT, 0),
    (SET_STATISTICS_COUNTER, 0),
    (SET_POINT_SIZE, F1),
    (SET_ATTRIBUTE_POINT_SIZE, 1),
    (SET_POINT_SPRITE, 1),
    (SET_POINT_SPRITE_SELECT, 1 << 2), // ORIGIN_TOP
    (SET_POINT_CENTER_MODE, 0),
    (SET_ANTI_ALIASED_POINT, 0),
    (SET_FILL_VIA_TRIANGLE, 0),
    (SET_POLY_SMOOTH, 0),
    // One pass, whatever the number of samples: the shader runs once a pixel.
    (SET_ANTI_ALIAS_ENABLE, 1),
    (SET_HYBRID_ANTI_ALIAS_CONTROL, 1),
    (SET_ANTI_ALIAS_ALPHA_CONTROL, 0),
    (SET_POST_PS_INITIAL_COVERAGE, 1),
    (SET_POST_Z_PS_IMASK, 0),
    (SET_API_MANDATED_EARLY_Z, 0),
    (SET_OFFSET_RENDER_TARGET_INDEX, 0),
    (SET_WINDOW_ORIGIN, 0), // UPPER_LEFT, no flip
    (SET_WINDOW_CLIP_ENABLE, 0),
    (SET_CLIP_ID_TEST, 0),
    (SET_VIEWPORT_PIXEL, 0), // centers at half integers
    (SET_VIEWPORT_SCALE_OFFSET, 1),
    (SET_VIEWPORT_Z_CLIP, 1), // 0 to w
    // Depth stays within 0 to 1 (0), clipped by the geometry clipper (1, 2), clamped per
    // pixel (3, 4), in all three axes (11).
    (SET_VIEWPORT_CLIP_CONTROL, 1 | 2 << 1 | 1 << 3 | 1 << 4 | 3 << 11),
    (SET_CT_MRT_ENABLE, 1),
    // Constant buffer 0 is all the shaders read; no fast copy of its start in front.
    (SET_ROOT_TABLE_PREFETCH, 0),
    (SET_SHADER_LOCAL_MEMORY_WINDOW, crate::push::LOCAL_WINDOW as u32),
    (SET_RT_LAYER, 0),
    (SET_EDGE_FLAG, 1),
    (SET_SAMPLER_BINDING, 0),
    (SET_PRIMITIVE_TOPOLOGY_CONTROL, 1),
    // Low and high marks; NVK found these in NVIDIA's own driver.
    (SET_PS_WARP_WATERMARKS, 32 << 16 | 8),
    (SET_PS_REGISTER_WATERMARKS, 0x1000 << 16 | 0x80),
    (SET_VARIABLE_PIXEL_RATE_SHADING_TABLE_SELECT, 2),
    (SET_MESH_CONTROL, 0),
    (SET_SUBTILING_PERF_KNOB_A, 0x20 << 24 | 0x16 << 16 | 0x40 << 8 | 0x10),
    (SET_SUBTILING_PERF_KNOB_A + 4, 0x20),
    (SET_STREAM_OUTPUT, 0),
    (SET_USER_CLIP_ENABLE, 0),
    (SET_RASTER_ENABLE, 1),
    (SET_RASTER_INPUT, 0),
    (SET_CONSERVATIVE_RASTER, 0),
    (SET_PROVOKING_VERTEX, 0), // the first
    (SET_LINE_WIDTH_FLOAT, F1),
    (SET_LINE_WIDTH_FLOAT + 4, F1),
    (SET_LINE_MULTISAMPLE_OVERRIDE, 0),
    (SET_ANTI_ALIASED_LINE, 0),
    (SET_LINE_STIPPLE, 0),
    (SET_DEPTH_BOUNDS_TEST, 0),
    (SET_STENCIL_TEST, 0),
    (SET_LOGIC_OP, 0),
    (SET_ZT_SPARSE, 0),
    (SET_ZCULL, 0),
    (SET_ACTIVE_ZCULL_REGION, 0x3f), // none
];

/// Binds the class and gives every state a known value, once per channel. `local` is the
/// shaders' scratch memory: address, bytes, bytes per warp.
pub fn setup(p: &mut Push, local: Option<(u64, u64, u32)>) -> Result<(), Error> {
    let s = SUBC_3D;
    p.inc(s, SET_OBJECT, &[AMPERE_B])?;
    for &(m, v) in FIXED {
        p.inc(s, m, &[v])?;
    }
    p.inc(s, SET_WINDOW_OFFSET_X, &[0, 0])?;
    p.inc(s, SET_FRONT_POLYGON_MODE, &[0x1b02; 2])?; // FILL, front and back
    p.inc(s, SET_POLY_OFFSET_POINT, &[0; 3])?;
    p.inc(s, SET_SAMPLE_MASK_X0_Y0, &[0xffff; 4])?;
    p.inc(s, SET_ROOT_TABLE_VISIBILITY, &[0; 8])?;
    for i in 0..16 {
        p.inc(s, SET_SCISSOR_ENABLE + 16 * i, &[0])?;
        p.inc(s, SET_VARIABLE_PIXEL_RATE_SHADING_CONTROL + 16 * i, &[0])?;
    }
    for i in 0..32 {
        p.inc(s, SET_VERTEX_STREAM_A_FORMAT + 16 * i, &[0])?;
    }
    for group in 0..5 {
        for slot in 0..16 {
            p.inc(s, BIND_GROUP_CONSTANT_BUFFER + 32 * group, &[slot << 4])?;
        }
    }
    // Culling, tessellation and geometry stages: none.
    for kind in [0, 2, 3, 4] {
        p.inc(s, SET_PIPELINE_SHADER + 64 * kind, &[kind << 4])?;
    }
    if let Some((at, bytes, per_warp)) = local {
        p.inc(s, SET_SHADER_LOCAL_MEMORY_A, &[(at >> 32) as u32, at as u32, (bytes >> 32) as u32, bytes as u32, per_warp])?;
    }
    Ok(())
}

/// Binds the texture header and sampler pools for every later draw.
pub fn texture_pools(p: &mut Push, t: &crate::push::TexturePools) -> Result<(), Error> {
    for (method, pool, n) in [(SET_TEX_HEADER_POOL_A, t.header_pool, t.headers), (SET_TEX_SAMPLER_POOL_A, t.sampler_pool, t.samplers)] {
        p.inc(SUBC_3D, method, &[(pool >> 32) as u32, pool as u32, n - 1])?;
    }
    Ok(())
}

/// How a color target's texels lie, as `SET_COLOR_TARGET_FORMAT` numbers them. `None` for
/// formats the GPU cannot draw into.
pub fn color_format(f: Format) -> Option<u32> {
    let pick = |base: u32, order: &[Num]| order.iter().position(|&n| n == f.num).map(|i| base + i as u32);
    const FIVE: &[Num] = &[Num::Unorm, Num::Snorm, Num::Sint, Num::Uint, Num::Float];
    const THREE: &[Num] = &[Num::Float, Num::Sint, Num::Uint];
    match (f.pack, f.channels, f.bits) {
        (Pack::Rgb10a2, ..) => Some(if f.num == Num::Uint { 0xd2 } else { 0xd1 }),
        (Pack::Rg11b10, ..) => Some(0xe0),
        (Pack::Plain, 4, 32) => pick(0xc0, THREE),
        (Pack::Plain, 4, 16) => pick(0xc6, FIVE),
        (Pack::Plain, 2, 32) => pick(0xcb, THREE),
        (Pack::Plain, 4, 8) if f.bgra => Some(0xcf + f.srgb as u32),
        (Pack::Plain, 4, 8) if f.srgb => Some(0xd6),
        (Pack::Plain, 4, 8) if f.num == Num::Unorm => Some(0xd5),
        (Pack::Plain, 4, 8) => pick(0xd6, FIVE),
        (Pack::Plain, 2, 16) => pick(0xda, FIVE),
        (Pack::Plain, 1, 32) => pick(0xe3, &[Num::Sint, Num::Uint, Num::Float]),
        (Pack::Plain, 2, 8) => pick(0xea, FIVE),
        (Pack::Plain, 1, 16) => pick(0xee, FIVE),
        (Pack::Plain, 1, 8) => pick(0xf3, FIVE),
        _ => None,
    }
}

/// One level of one layer to draw into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface {
    pub va: u64,
    /// Texels in memory across (padding included), or bytes when it is linear.
    pub stride: u32,
    pub width: u32,
    pub height: u32,
    pub format: Format,
    /// The block's height as a logarithm of GOBs; `None` for a linear image.
    pub tiled: Option<u32>,
    /// In pages of [`crate::tiled::COMPRESSED_KIND`].
    pub compressed: bool,
}

/// How many color targets there may be.
pub const COLORS: usize = 8;

/// Where draws go, and what is there before them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Targets {
    /// By location.
    pub colors: [Option<Surface>; COLORS],
    pub depth: Option<Surface>,
    /// Words of each color to start from: floats, or integers for integer formats.
    pub clear_colors: [Option<[u32; 4]>; COLORS],
    pub clear_depth: Option<f32>,
    pub samples: Samples,
}

/// How many places of a pixel a triangle's edge and depth are looked at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Samples {
    #[default]
    One,
    /// The targets are twice as wide and twice as high as the picture; sample n of a pixel
    /// is the texel n % 2 to the right and n / 2 down.
    Four,
}

impl Targets {
    /// The area every target covers, in texels.
    pub fn size(&self) -> Option<(u32, u32)> {
        self.colors.iter().flatten().chain(&self.depth).map(|s| (s.width, s.height)).reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
    }
}

/// Points the GPU at its targets and clears them.
pub fn begin(p: &mut Push, t: &Targets) -> Result<(), Error> {
    let s = SUBC_3D;
    let bad = Error::FieldOutOfRange("render target");
    let (width, height) = match (t.size().ok_or(bad)?, t.samples) {
        (all, Samples::One) => all,
        ((w, h), Samples::Four) => {
            // Texels that belong to no pixel would stay as they are.
            let mut each = t.colors.iter().flatten().chain(&t.depth);
            if each.any(|s| s.width % 2 != 0 || s.height % 2 != 0 || s.tiled.is_none()) {
                return Err(bad);
            }
            (w / 2, h / 2)
        }
    };
    // MODE_1X1 or MODE_2X2.
    let (mode, places) = if t.samples == Samples::Four { (2, FOUR) } else { (0, CENTERS) };
    p.inc(s, SET_ANTI_ALIAS, &[mode])?;
    p.inc(s, SET_ANTI_ALIAS_SAMPLE_POSITIONS, &[places; 4])?;
    let count = t.colors.iter().rposition(Option::is_some).map_or(0, |last| last + 1);
    for (i, color) in t.colors.iter().enumerate() {
        let words = match color {
            Some(c) => {
                let format = color_format(c.format).ok_or(bad)?;
                let memory = match c.tiled {
                    Some(gobs) => gobs << 4,
                    // PITCH: 128-byte aligned, and nothing beside it.
                    None if c.va % 128 == 0 && c.stride % 128 == 0 && t.depth.is_none() && t.colors.iter().flatten().count() == 1 => 1 << 12,
                    None => return Err(bad),
                };
                [(c.va >> 32) as u32, c.va as u32, c.stride, c.height, format, memory, 1, 0, 0]
            }
            None => [0, 0, 64, 0, 0, 0, 1, 0, 0],
        };
        p.inc(s, SET_COLOR_TARGET_A + 64 * i as u32, &words)?;
    }
    // Four equal samples would be kept as one, which readers that see plain texels, as
    // `Samples::Four` has them, don't undo (found on the RTX 3070).
    p.inc(s, SET_COLOR_COMPRESSION, &t.colors.map(|c| c.is_some_and(|c| c.compressed && t.samples == Samples::One) as u32))?;
    // Location n goes to target n. Without a color, one that is not there.
    p.inc(s, SET_CT_SELECT, &[(0..8).fold(count.max(1) as u32, |v, i| v | i << (4 + 3 * i))])?;
    match t.depth {
        Some(z) => {
            let gobs = z.tiled.ok_or(bad)?;
            if (z.format.channels, z.format.bits, z.format.num) != (1, 32, Num::Float) {
                return Err(bad);
            }
            const ZF32: u32 = 0x0a;
            p.inc(s, SET_ZT_A, &[(z.va >> 32) as u32, z.va as u32, ZF32, gobs << 4, 0])?;
            p.inc(s, SET_ZT_SIZE_A, &[z.stride, z.height, 1])?;
            p.inc(s, SET_Z_COMPRESSION, &[z.compressed as u32])?;
            p.inc(s, SET_ZT_LAYER, &[0])?;
            p.inc(s, SET_ZT_SELECT, &[1])?;
        }
        None => p.inc(s, SET_ZT_SELECT, &[0])?,
    }
    p.inc(s, SET_SURFACE_CLIP_HORIZONTAL, &[width << 16, height << 16])?;
    viewport(p, Area { x: 0.0, y: 0.0, width: width as f32, height: height as f32, near: 0.0, far: 1.0 })?;
    // An earlier pass may have left one.
    scissor(p, None)?;

    let mut clears = Vec::new();
    for (i, (color, clear)) in t.colors.iter().zip(&t.clear_colors).enumerate() {
        if let (Some(_), Some(words)) = (color, clear) {
            // Red, green, blue and alpha of target i.
            clears.push((0xf << 2 | (i as u32) << 6, SET_COLOR_CLEAR_VALUE, &words[..]));
        }
    }
    let depth = [t.clear_depth.unwrap_or(0.0).to_bits()];
    if t.clear_depth.is_some() && t.depth.is_some() {
        clears.push((1, SET_Z_CLEAR_VALUE, &depth));
    }
    if !clears.is_empty() {
        // The write masks hold for clears too.
        write_masks(p, &[0; COLORS])?;
        p.inc(s, SET_CLEAR_SURFACE_CONTROL, &[1 << 4])?; // USE_CLEAR_RECT
        p.inc(s, SET_CLEAR_RECT_HORIZONTAL, &[width << 16, height << 16])?;
    }
    for (what, value, words) in clears {
        p.inc(s, value, words)?;
        p.inc(s, CLEAR_SURFACE, &[what])?;
    }
    Ok(())
}

/// Which channels of each target draws leave alone: red 1, green 2, blue 4, alpha 8.
fn write_masks(p: &mut Push, keep: &[u8; COLORS]) -> Result<(), Error> {
    if keep.iter().any(|&k| k > 0xf) {
        return Err(Error::FieldOutOfRange("write mask"));
    }
    let masks = keep.map(|k| (0..4).fold(0, |v, c| v | u32::from(!k >> c & 1) << (4 * c)));
    // The first one's holds for all, or each has its own.
    p.inc(SUBC_3D, SET_SINGLE_CT_WRITE_CONTROL, &[masks.iter().all(|m| *m == masks[0]) as u32])?;
    p.inc(SUBC_3D, SET_CT_WRITE, &masks)
}

/// `VkViewport`: where clip space's -1 to 1 lands, in pixels, y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    /// Negative to turn y up.
    pub height: f32,
    pub near: f32,
    pub far: f32,
}

pub fn viewport(p: &mut Push, a: Area) -> Result<(), Error> {
    let s = SUBC_3D;
    let (sx, sy) = (0.5 * a.width, 0.5 * a.height);
    p.inc(s, SET_VIEWPORT_SCALE_X, &[sx, sy, a.far - a.near, a.x + sx, a.y + sy, a.near].map(f32::to_bits))?;
    let pixels = |v: f32| v.clamp(0.0, 65535.0) as u32;
    let across = (pixels(a.x), pixels(a.x + a.width));
    let down = (pixels(a.y.min(a.y + a.height)), pixels(a.y.max(a.y + a.height)));
    let span = |(from, to): (u32, u32)| (to - from) << 16 | from;
    if !(a.width >= 0.0 && a.near.min(a.far) >= 0.0 && a.near.max(a.far) <= 1.0) {
        return Err(Error::FieldOutOfRange("viewport"));
    }
    p.inc(s, SET_VIEWPORT_CLIP_HORIZONTAL, &[span(across), span(down), a.near.min(a.far).to_bits(), a.near.max(a.far).to_bits()])?;
    // x, y, z, w as they come.
    p.inc(s, SET_VIEWPORT_COORDINATE_SWIZZLE, &[6 << 12 | 4 << 8 | 2 << 4])
}

/// `VkRect2D` that nothing is drawn outside of, or no such limit.
pub fn scissor(p: &mut Push, r: Option<[u32; 4]>) -> Result<(), Error> {
    match r {
        Some([x, y, w, h]) => {
            let span = |from: u32, n: u32| from.min(0xffff) | from.saturating_add(n).min(0xffff) << 16;
            p.inc(SUBC_3D, SET_SCISSOR_ENABLE, &[1, span(x, w), span(y, h)])
        }
        None => p.inc(SUBC_3D, SET_SCISSOR_ENABLE, &[0]),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Topology {
    Points = 1,
    Lines = 2,
    LineStrip = 3,
    #[default]
    Triangles = 4,
    TriangleStrip = 5,
}

/// Which triangles go; one seen counterclockwise is a front.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cull {
    #[default]
    None,
    Front = 0x404,
    Back = 0x405,
}

/// Which depths pass against the one that is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    Less = 0x201,
    Equal = 0x202,
    LessEqual = 0x203,
    Greater = 0x204,
    NotEqual = 0x205,
    GreaterEqual = 0x206,
    Always = 0x207,
}

/// What a color is multiplied by before the two are added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    Zero = 0x4000,
    One = 0x4001,
    Color = 0x4300,
    OneMinusColor = 0x4301,
    Alpha = 0x4302,
    OneMinusAlpha = 0x4303,
    TargetAlpha = 0x4304,
    OneMinusTargetAlpha = 0x4305,
    TargetColor = 0x4306,
    OneMinusTargetColor = 0x4307,
}

/// new * `new` + old * `old`, for the color and for alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    pub color: (Factor, Factor),
    pub alpha: (Factor, Factor),
}

impl Blend {
    /// The new color over the old one, as much as its alpha says.
    pub const OVER: Blend = Blend { color: (Factor::Alpha, Factor::OneMinusAlpha), alpha: (Factor::One, Factor::OneMinusAlpha) };
    pub const ADD: Blend = Blend { color: (Factor::One, Factor::One), alpha: (Factor::One, Factor::One) };
}

/// Everything about a pipeline besides its shaders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub topology: Topology,
    pub cull: Cull,
    /// `None` draws whatever the depth.
    pub depth: Option<Compare>,
    /// Leaves the depth target as it was.
    pub depth_read_only: bool,
    /// By color target; integer formats have none.
    pub blend: [Option<Blend>; COLORS],
    /// Channels of each target that stay as they were: red 1, green 2, blue 4, alpha 8.
    pub keep: [u8; COLORS],
}

/// `makes_depth`: the fragment shader decides the depth itself.
pub fn state(p: &mut Push, st: &State, has_depth: bool, makes_depth: bool) -> Result<(), Error> {
    let s = SUBC_3D;
    // The coarse depth test cannot know such depths (both bounds unbounded).
    p.inc(s, SET_ZCULL_BOUNDS, &[if makes_depth { 0x11 } else { 0 }])?;
    p.inc(s, SET_PRIMITIVE_TOPOLOGY, &[st.topology as u32])?;
    // Enable, the front's winding (CCW) and the face to drop.
    p.inc(s, OGL_SET_CULL, &[(st.cull != Cull::None) as u32, 0x901, if st.cull == Cull::Front { 0x404 } else { 0x405 }])?;
    let depth = st.depth.filter(|_| has_depth);
    p.inc(s, SET_DEPTH_TEST, &[depth.is_some() as u32])?;
    p.inc(s, SET_DEPTH_WRITE, &[(depth.is_some() && !st.depth_read_only) as u32])?;
    p.inc(s, SET_DEPTH_FUNC, &[depth.unwrap_or(Compare::Always) as u32])?;
    write_masks(p, &st.keep)?;
    p.inc(s, SET_BLEND, &st.blend.map(|b| b.is_some() as u32))?;
    for (i, b) in st.blend.iter().enumerate() {
        const ADD: u32 = 0x8006;
        let Some(b) = b else { continue };
        p.inc(
            s,
            SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA + 32 * i as u32,
            &[1, ADD, b.color.0 as u32, b.color.1 as u32, ADD, b.alpha.0 as u32, b.alpha.1 as u32],
        )?;
    }
    Ok(())
}

/// One stage's program: its header at `at` (128-byte aligned) with the code after it.
pub fn shader(p: &mut Push, slot: Slot, at: u64, regs: u32, bytes: u32) -> Result<(), Error> {
    if at % 128 != 0 || at >= 1 << 40 || regs > 255 {
        return Err(Error::FieldOutOfRange("shader program"));
    }
    let (s, j) = (SUBC_3D, 64 * slot.shader);
    p.inc(s, SET_PIPELINE_SHADER + j, &[slot.shader << 4 | 1])?;
    // Register count and group; address and how many 256-byte blocks to fetch ahead.
    p.inc(s, SET_PIPELINE_REGISTER_COUNT + j, &[regs, slot.group, (at >> 32) as u32, at as u32, bytes.div_ceil(256).min(127)])
}

/// Makes `words` constant buffer 0 of a stage, kept at `at` (256-byte aligned). Earlier
/// draws still see what they were given.
pub fn constants(p: &mut Push, slot: Slot, at: u64, words: &[u32]) -> Result<(), Error> {
    let s = SUBC_3D;
    p.inc(s, SET_CONSTANT_BUFFER_SELECTOR_A, &[4 * words.len() as u32, (at >> 32) as u32, at as u32])?;
    let mut all = Vec::with_capacity(words.len() + 1);
    all.push(0);
    all.extend_from_slice(words);
    p.one_inc(s, LOAD_CONSTANT_BUFFER_OFFSET, &all)?;
    p.inc(s, BIND_GROUP_CONSTANT_BUFFER + 32 * slot.group, &[1])
}

/// Before a draw that reads images: forget cached headers, samplers and texels.
pub fn invalidate_textures(p: &mut Push) -> Result<(), Error> {
    for m in [INVALIDATE_SAMPLER_CACHE_NO_WFI, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI] {
        p.inc(SUBC_3D, m, &[0])?;
    }
    Ok(())
}

/// How wide the numbers in an index buffer are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    U8 = 0,
    U16 = 1,
    U32 = 2,
}

pub fn index_buffer(p: &mut Push, at: u64, bytes: u64, width: Index) -> Result<(), Error> {
    p.inc(SUBC_3D, SET_INDEX_BUFFER_A, &[(at >> 32) as u32, at as u32])?;
    p.inc(SUBC_3D, SET_INDEX_BUFFER_SIZE_A, &[(bytes >> 32) as u32, bytes as u32])?;
    p.inc(SUBC_3D, SET_INDEX_BUFFER_E, &[width as u32])
}

/// `count` vertices (or indices) from `first` on, `instances` times.
pub fn draw(p: &mut Push, indexed: bool, first: u32, count: u32, instances: u32) -> Result<(), Error> {
    const INSTANCE_ITERATE: u32 = 1 << 9;
    p.inc(SUBC_3D, SET_DRAW_CONTROL_A, &[INSTANCE_ITERATE, instances])?;
    p.inc(SUBC_3D, if indexed { DRAW_INDEX_BUFFER_BEGIN_END_A } else { DRAW_VERTEX_ARRAY_BEGIN_END_A }, &[first, count])
}

/// Forgets vertices, constants and code that the CPU or a dispatch may have changed.
pub fn invalidate(p: &mut Push) -> Result<(), Error> {
    p.inc(SUBC_3D, INVALIDATE_SHADER_CACHES_NO_WFI, &[crate::push::INVALIDATE_NO_WFI_ALL])
}

pub fn wait_for_idle(p: &mut Push) -> Result<(), Error> {
    p.inc(SUBC_3D, WAIT_FOR_IDLE, &[0])
}

/// [`crate::push::release_semaphore`], or [`crate::push::write_timestamp`] with `clock`,
/// after every draw before it.
pub fn release_semaphore(p: &mut Push, addr: u64, payload: u32, clock: bool) -> Result<(), Error> {
    // RELEASE, AFTER_ALL_PRECEEDING_WRITES_COMPLETE, PIPELINE_LOCATION_ALL.
    let d = 1 << 4 | 0xf << 12 | if clock { 0 } else { crate::push::REPORT_SEMAPHORE_D_ONE_WORD };
    p.inc(SUBC_3D, FLUSH_PENDING_WRITES, &[0])?;
    p.inc(SUBC_3D, SET_REPORT_SEMAPHORE_A, &[(addr >> 32) as u32, addr as u32, payload, d])
}

/// Waits for every draw and hands what the shaders stored to whoever reads next.
pub fn end(p: &mut Push) -> Result<(), Error> {
    // DATA and FLUSH_DATA; it waits for idle by itself.
    p.inc(SUBC_3D, INVALIDATE_SHADER_CACHES, &[1 << 4 | 1 << 2])
}
