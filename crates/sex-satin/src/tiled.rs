// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Tiled images: 1D, 2D, 3D and cube textures, arrays and mip levels, in NVIDIA's
//! block-linear layout. The texture unit takes anything but a plain 2D image only this
//! way. Every page holding one must be mapped with the generic page kind ([`PTE_KIND`]).
//!
//! A GOB is 64 bytes by 8 rows, 512 bytes. A block is one GOB wide, `2^y` high and `2^z`
//! deep; its GOBs run down, then back. Blocks fill a level across, down, then back;
//! levels follow each other, each with blocks no larger than it needs, and layers repeat
//! the whole stack. Block sizes and packing follow Mesa's NIL (MIT); the header's fields
//! are clc797tex.h's (checked in tests/classes.rs).

use sex_bobbin::sm86::TexDim;

use crate::image::{fields, put, Error, Field, Format, MAX_SIDE};

/// `NV_MMU_PTE_KIND_GENERIC_MEMORY`: right for tiled images, linear ones and buffers.
/// `nvk_ring::OP_BIND` takes it in the record's `flags`.
pub const PTE_KIND: u32 = 0x06;

/// `NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE`: the GPU keeps what it draws there
/// compressed where that works, which saves memory traffic, not memory. For VRAM in pages
/// of [`COMPRESSED_PAGE`] or larger. Whatever is read or written through such a page sees
/// plain texels; the same memory through a page of another kind does not.
pub const COMPRESSED_KIND: u32 = 0x08;
pub const COMPRESSED_PAGE: u64 = 1 << 16;

const GOB_WIDTH: u32 = 64;
const GOB_ROWS: u32 = 8;
const GOB_BYTES: u64 = 512;
/// Every page size the driver maps with is at least this.
pub const ALIGN: u64 = 4096;
/// `maxImageDimension3D` and `maxImageArrayLayers`.
pub const MAX_DEPTH: u32 = 16384;
pub const MAX_LAYERS: u32 = 2048;

fields! { HEADER_FIELDS:
    ADDRESS_BITS31TO9 = 63:41;
    ADDRESS_BITS48TO32 = 80:64;
    HEADER_VERSION = 87:85;
    GOBS_PER_BLOCK_HEIGHT = 101:99;
    GOBS_PER_BLOCK_DEPTH = 104:102;
    LOD_ANISO_QUALITY2 = 112:112;
    LOD_ANISO_QUALITY = 113:113;
    LOD_ISO_QUALITY = 114:114;
    MAX_MIP_LEVEL = 127:124;
    WIDTH_MINUS_ONE = 144:128;
    S_R_G_B_CONVERSION = 150:150;
    TEXTURE_TYPE = 154:151;
    BORDER_SIZE = 159:157;
    HEIGHT_MINUS_ONE = 175:160;
    DEPTH_MINUS_ONE = 189:176;
    NORMALIZED_COORDS = 191:191;
    ANISO_FINE_SPREAD_FUNC = 216:215;
    ANISO_COARSE_SPREAD_FUNC = 218:217;
    RES_VIEW_MIN_MIP_LEVEL = 227:224;
    RES_VIEW_MAX_MIP_LEVEL = 231:228;
}

const SELECT_BLOCKLINEAR: u32 = 3;
const BORDER_SAMPLER_COLOR: u32 = 7;
const CUBEMAP_ARRAY: u32 = 8;

pub const HEADER_VALUES: &[(&str, u32)] = &[
    ("HEADER_VERSION_SELECT_BLOCKLINEAR", SELECT_BLOCKLINEAR),
    ("GOBS_PER_BLOCK_WIDTH_ONE_GOB", 0),
    ("ANISO_COARSE_SPREAD_MODIFIER_SPREAD_MODIFIER_NONE", 0),
    ("SECTOR_PROMOTION_NO_PROMOTION", 0),
    ("BORDER_SIZE_BORDER_SAMPLER_COLOR", BORDER_SAMPLER_COLOR),
    ("ANISO_FINE_SPREAD_FUNC_SPREAD_FUNC_TWO", 2),
    ("ANISO_COARSE_SPREAD_FUNC_SPREAD_FUNC_ONE", 1),
    ("TEXTURE_TYPE_ONE_D", TexDim::D1 as u32),
    ("TEXTURE_TYPE_TWO_D", TexDim::D2 as u32),
    ("TEXTURE_TYPE_THREE_D", TexDim::D3 as u32),
    ("TEXTURE_TYPE_CUBEMAP", TexDim::Cube as u32),
    ("TEXTURE_TYPE_ONE_D_ARRAY", TexDim::D1Array as u32),
    ("TEXTURE_TYPE_TWO_D_ARRAY", TexDim::D2Array as u32),
    ("TEXTURE_TYPE_CUBEMAP_ARRAY", CUBEMAP_ARRAY),
    ("MULTI_SAMPLE_COUNT_MODE_1X1", 0),
];

/// An image's shape and format (`VkImageCreateInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// How the first view reads it; a view may read it otherwise ([`View`]).
    pub dim: TexDim,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Array layers; a cube's six faces are layers.
    pub layers: u32,
    pub levels: u32,
    pub format: Format,
}

/// A tiled image in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiled {
    pub va: u64,
    pub shape: Shape,
    /// In pages of [`COMPRESSED_KIND`].
    pub compressed: bool,
}

/// The part of an image a texture header shows (`VkImageViewCreateInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub dim: TexDim,
    pub first_level: u32,
    pub levels: u32,
    pub first_layer: u32,
    pub layers: u32,
}

/// Where one mip level lies within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub offset: u64,
    pub bytes: u64,
    /// In texels, or in blocks of a compressed format.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    y_log2: u32,
    z_log2: u32,
    /// Blocks across and down.
    across: u32,
    down: u32,
}

impl Shape {
    pub fn check(&self) -> Result<(), Error> {
        let within = |n: u32, max: u32| (1..=max).contains(&n);
        let flat = self.dim != TexDim::D3;
        let good = within(self.width, MAX_SIDE)
            && within(self.height, MAX_SIDE)
            && within(self.depth, if flat { 1 } else { MAX_DEPTH })
            && (flat || self.width.max(self.height) <= MAX_DEPTH)
            && within(self.layers, if self.dim == TexDim::D3 { 1 } else { MAX_LAYERS })
            && (self.dim.coords() > 1 || self.height == 1 && self.format.block_side() == 1)
            && within(self.levels, 32 - (self.width | self.height | self.depth).leading_zeros());
        if good { Ok(()) } else { Err(Error::Size) }
    }

    /// The block size, as logarithms of its GOBs down and back, before any level's own
    /// clamping.
    fn block(&self) -> (u32, u32) {
        let step = |n: u32, steps: [u32; 4]| steps.iter().filter(|&&s| n >= s).count() as u32;
        match self.dim {
            TexDim::D1 | TexDim::D1Array => (0, 0),
            TexDim::D3 => (0, step(self.depth, [2, 3, 6, 11])),
            _ => (step(self.height, [11, 22, 43, 86]), 0),
        }
    }

    fn sized(&self, l: u32, offset: u64) -> Level {
        let side = |n: u32| (n >> l).max(1);
        let block = self.format.block_side();
        let (width, height, depth) = (side(self.width).div_ceil(block), side(self.height).div_ceil(block), side(self.depth));
        let log2 = |n: u32| n.next_power_of_two().trailing_zeros();
        let rows = height.div_ceil(GOB_ROWS);
        let (y, z) = self.block();
        let (y_log2, z_log2) = (y.min(log2(rows)), z.min(log2(depth)));
        let across = (width * self.format.block_bytes()).div_ceil(GOB_WIDTH);
        let down = rows.div_ceil(1 << y_log2);
        let back = depth.div_ceil(1 << z_log2);
        let bytes = (u64::from(across) * u64::from(down) * u64::from(back) * GOB_BYTES) << (y_log2 + z_log2);
        Level { offset, bytes, width, height, depth, y_log2, z_log2, across, down }
    }

    /// Mip level `l`, counted from the largest.
    pub fn level(&self, l: u32) -> Level {
        let offset = (0..l).map(|k| self.sized(k, 0).bytes).sum();
        self.sized(l, offset)
    }

    /// Bytes from one array layer to the next.
    pub fn layer_bytes(&self) -> u64 {
        let first = self.sized(0, 0);
        self.level(self.levels).offset.next_multiple_of(GOB_BYTES << (first.y_log2 + first.z_log2))
    }

    pub fn bytes(&self) -> u64 {
        self.layer_bytes() * u64::from(self.layers)
    }

    /// The view of the whole image.
    pub fn whole(&self) -> View {
        View { dim: self.dim, first_level: 0, levels: self.levels, first_layer: 0, layers: self.layers }
    }
}

impl Level {
    /// Bytes from one row of texels to the next, padding included, as the engine that
    /// draws counts them.
    pub fn row_bytes(&self) -> u32 {
        self.across * GOB_WIDTH
    }

    /// The logarithm of the GOBs down a block.
    pub fn block_gobs(&self) -> u32 {
        self.y_log2
    }

    /// Bytes from the level's start to byte `x` of row `y` of slice `z`. Sixteen bytes
    /// from a multiple of 16 on are together in memory.
    pub fn at(&self, x: u32, y: u32, z: u32) -> u64 {
        let (gob_x, gob_y) = (x / GOB_WIDTH, y / GOB_ROWS);
        let (block_y, block_z) = (gob_y >> self.y_log2, z >> self.z_log2);
        let block = (u64::from(block_z) * u64::from(self.down) + u64::from(block_y)) * u64::from(self.across) + u64::from(gob_x);
        let (in_y, in_z) = (gob_y & ((1 << self.y_log2) - 1), z & ((1 << self.z_log2) - 1));
        let gob = (block << (self.y_log2 + self.z_log2)) + u64::from(in_z << self.y_log2 | in_y);
        // Within a GOB: x's low four bits, y's low two, x's bit 4, y's bit 2, x's bit 5.
        let (x, y) = (x % GOB_WIDTH, y % GOB_ROWS);
        gob * GOB_BYTES + u64::from(x & 15 | (y & 3) << 4 | (x >> 4 & 1) << 6 | (y >> 2) << 7 | (x >> 5) << 8)
    }
}

impl Tiled {
    /// The 32-byte texture header of a view.
    pub fn header(&self, v: &View) -> Result<[u32; 8], Error> {
        let s = &self.shape;
        s.check()?;
        let va = self.va + u64::from(v.first_layer) * s.layer_bytes();
        if self.va % ALIGN != 0 || self.va + s.bytes() > 1 << 49 {
            return Err(Error::Align);
        }
        let inside = |first: u32, n: u32, all: u32| n > 0 && first.checked_add(n).is_some_and(|end| end <= all);
        let layers = match v.dim {
            TexDim::D3 | TexDim::D1 | TexDim::D2 => v.layers == 1,
            TexDim::Cube => v.layers == 6,
            TexDim::CubeArray => v.layers % 6 == 0,
            _ => true,
        };
        // 1D, 2D and 3D images keep their kind; a cube view needs square faces.
        let sides = |d: TexDim| if d.cube() { 2 } else { d.coords() };
        let kind = sides(v.dim) == sides(s.dim);
        let square = !v.dim.cube() || s.width == s.height;
        if !inside(v.first_level, v.levels, s.levels) || !inside(v.first_layer, v.layers, s.layers) || !layers || !kind || !square {
            return Err(Error::View);
        }
        let first = s.level(0);
        let mut h = [0u32; 8];
        s.format.describe(&mut h);
        let mut set = |(name, hi, lo): Field, v: u32| put(&mut h, name, hi, lo, v);
        set(ADDRESS_BITS31TO9, va as u32 >> 9);
        set(ADDRESS_BITS48TO32, (va >> 32) as u32);
        set(HEADER_VERSION, SELECT_BLOCKLINEAR);
        set(GOBS_PER_BLOCK_HEIGHT, first.y_log2);
        set(GOBS_PER_BLOCK_DEPTH, first.z_log2);
        set(LOD_ANISO_QUALITY2, 1);
        set(LOD_ANISO_QUALITY, 1);
        set(LOD_ISO_QUALITY, 1);
        // The unit finds the layers' stride from the number of levels. A view of one
        // layer and level needs neither, and unnormalized coordinates work only without.
        let plain = v.dim != TexDim::D3 && v.layers == 1 && v.first_level == 0 && v.levels == 1;
        set(MAX_MIP_LEVEL, if plain { 0 } else { s.levels - 1 });
        set(WIDTH_MINUS_ONE, s.width - 1);
        set(HEIGHT_MINUS_ONE, s.height - 1);
        set(DEPTH_MINUS_ONE, match v.dim {
            TexDim::D3 => s.depth,
            d if d.cube() => v.layers / 6,
            _ => v.layers,
        } - 1);
        set(S_R_G_B_CONVERSION, s.format.srgb as u32);
        set(TEXTURE_TYPE, if v.dim == TexDim::CubeArray { CUBEMAP_ARRAY } else { v.dim as u32 });
        set(BORDER_SIZE, BORDER_SAMPLER_COLOR);
        set(NORMALIZED_COORDS, 1);
        set(ANISO_FINE_SPREAD_FUNC, 2);
        set(ANISO_COARSE_SPREAD_FUNC, 1);
        set(RES_VIEW_MIN_MIP_LEVEL, v.first_level);
        set(RES_VIEW_MAX_MIP_LEVEL, v.first_level + v.levels - 1);
        Ok(h)
    }
}
