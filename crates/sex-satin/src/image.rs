// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Images as the GPU's texture unit sees them: 32-byte texture headers and samplers, in
//! two pools the channel is told about once ([`crate::push::texture_pools`]), and the
//! handles that index them.
//!
//! [`Image2d`] is linear (`VK_IMAGE_TILING_LINEAR`): rows of texels at a fixed pitch in
//! an ordinary buffer, which the CPU and any kernel can also read. The hardware takes
//! such images as plain 2D without mip levels only; [`crate::tiled`] has the rest. Fields and values are clc797tex.h's
//! (checked in tests/classes.rs); the choices follow Mesa's NIL and NVK (MIT).

use alloc::vec;
use alloc::vec::Vec;

use sex_bobbin::samples::lang::Case;
use sex_bobbin::{ImageKind, Kernel};

use crate::root::{self, Root};

/// (name, high bit, low bit) of every header field used, for the check against NVIDIA's
/// class header.
pub type Field = (&'static str, u32, u32);

macro_rules! fields {
    ($all:ident: $($name:ident = $hi:literal : $lo:literal;)*) => {
        $(const $name: Field = (stringify!($name), $hi, $lo);)*
        pub const $all: &[Field] = &[$($name),*];
    };
}
pub(crate) use fields;

fields! { HEADER_FIELDS:
    COMPONENTS = 6:0;
    R_DATA_TYPE = 9:7;
    G_DATA_TYPE = 12:10;
    B_DATA_TYPE = 15:13;
    A_DATA_TYPE = 18:16;
    X_SOURCE = 21:19;
    Y_SOURCE = 24:22;
    Z_SOURCE = 27:25;
    W_SOURCE = 30:28;
    ADDRESS_BITS31TO5 = 63:37;
    ADDRESS_BITS48TO32 = 80:64;
    HEADER_VERSION = 87:85;
    PITCH_BITS20TO5 = 111:96;
    LOD_ANISO_QUALITY2 = 112:112;
    LOD_ANISO_QUALITY = 113:113;
    LOD_ISO_QUALITY = 114:114;
    WIDTH_MINUS_ONE = 144:128;
    S_R_G_B_CONVERSION = 150:150;
    TEXTURE_TYPE = 154:151;
    BORDER_SIZE = 159:157;
    HEIGHT_MINUS_ONE = 175:160;
    NORMALIZED_COORDS = 191:191;
    ANISO_FINE_SPREAD_FUNC = 216:215;
    ANISO_COARSE_SPREAD_FUNC = 218:217;
}

const SELECT_PITCH: u32 = 2;
const TWO_D_NO_MIPMAP: u32 = 7;
const BORDER_SAMPLER_COLOR: u32 = 7;
const SPREAD_FUNC_ONE: u32 = 1;
const SPREAD_FUNC_TWO: u32 = 2;

/// The enum values above and in the format table, for the same check: (name, value).
pub const HEADER_VALUES: &[(&str, u32)] = &[
    ("HEADER_VERSION_SELECT_PITCH", SELECT_PITCH),
    ("TEXTURE_TYPE_TWO_D_NO_MIPMAP", TWO_D_NO_MIPMAP),
    ("BORDER_SIZE_BORDER_SAMPLER_COLOR", BORDER_SAMPLER_COLOR),
    ("ANISO_FINE_SPREAD_FUNC_SPREAD_FUNC_TWO", SPREAD_FUNC_TWO),
    ("ANISO_COARSE_SPREAD_FUNC_SPREAD_FUNC_ONE", SPREAD_FUNC_ONE),
    ("COMPONENTS_SIZES_R32_G32_B32_A32", RGBA32),
    ("COMPONENTS_SIZES_R16_G16_B16_A16", RGBA16),
    ("COMPONENTS_SIZES_R32_G32", RG32),
    ("COMPONENTS_SIZES_A8B8G8R8", RGBA8),
    ("COMPONENTS_SIZES_R16_G16", RG16),
    ("COMPONENTS_SIZES_R32", R32),
    ("COMPONENTS_SIZES_G8R8", RG8),
    ("COMPONENTS_SIZES_R16", R16),
    ("COMPONENTS_SIZES_R8", R8),
    ("COMPONENTS_SIZES_A2B10G10R10", RGB10A2),
    ("COMPONENTS_SIZES_BF10GF11RF11", RG11B10),
    ("COMPONENTS_SIZES_E5B9G9R9_SHAREDEXP", RGB9E5),
    ("COMPONENTS_SIZES_DXT1", BC1),
    ("COMPONENTS_SIZES_DXT23", BC2),
    ("COMPONENTS_SIZES_DXT45", BC3),
    ("COMPONENTS_SIZES_DXN1", BC4),
    ("COMPONENTS_SIZES_DXN2", BC5),
    ("COMPONENTS_SIZES_BC6H_SF16", BC6S),
    ("COMPONENTS_SIZES_BC6H_UF16", BC6U),
    ("COMPONENTS_SIZES_BC7U", BC7),
    ("R_DATA_TYPE_NUM_SNORM", Num::Snorm as u32),
    ("R_DATA_TYPE_NUM_UNORM", Num::Unorm as u32),
    ("R_DATA_TYPE_NUM_SINT", Num::Sint as u32),
    ("R_DATA_TYPE_NUM_UINT", Num::Uint as u32),
    ("R_DATA_TYPE_NUM_FLOAT", Num::Float as u32),
    ("X_SOURCE_IN_ZERO", IN_ZERO),
    ("X_SOURCE_IN_R", IN_R),
    ("X_SOURCE_IN_ONE_INT", IN_ONE_INT),
    ("X_SOURCE_IN_ONE_FLOAT", IN_ONE_FLOAT),
];

const RGBA32: u32 = 0x01;
const RGBA16: u32 = 0x03;
const RG32: u32 = 0x04;
const RGBA8: u32 = 0x08;
const RG16: u32 = 0x0c;
const R32: u32 = 0x0f;
const RG8: u32 = 0x18;
const R16: u32 = 0x1b;
const R8: u32 = 0x1d;
const RGB10A2: u32 = 0x09;
const RG11B10: u32 = 0x21;
const RGB9E5: u32 = 0x20;
const BC1: u32 = 0x24;
const BC2: u32 = 0x25;
const BC3: u32 = 0x26;
const BC4: u32 = 0x27;
const BC5: u32 = 0x28;
const BC6S: u32 = 0x10;
const BC6U: u32 = 0x11;
const BC7: u32 = 0x17;
const IN_ZERO: u32 = 0;
/// Green, blue and alpha follow.
const IN_R: u32 = 2;
const IN_ONE_INT: u32 = 6;
const IN_ONE_FLOAT: u32 = 7;

/// How a texel's bits become numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    Snorm = 1,
    Unorm = 2,
    Sint = 3,
    Uint = 4,
    Float = 7,
}

/// How texels are laid out in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pack {
    /// Every channel has `Format::bits` bits of its own.
    Plain,
    /// 32 bits: red lowest, two bits of alpha on top.
    Rgb10a2,
    /// 32 bits: red lowest, unsigned floats of 11, 11 and 10 bits.
    Rg11b10,
    /// 32 bits: red lowest, 9 bits each and one exponent for all three.
    Rgb9e5,
    /// Compressed blocks of 4 by 4 texels; BC1 and BC4 take 8 bytes, the others 16.
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6 { signed: bool },
    Bc7,
}

/// A texel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub channels: u32,
    /// Bits per channel: 8, 16 or 32; 0 for the packed and compressed formats.
    pub bits: u32,
    pub pack: Pack,
    pub num: Num,
    /// Red, green and blue are sRGB-encoded (sampled images only).
    pub srgb: bool,
    /// Blue comes first in memory (sampled images only).
    pub bgra: bool,
}

impl Format {
    /// From a `VkFormat` number: the 1, 2 and 4 channel formats of 8, 16 and 32 bits,
    /// 10:10:10:2, 11:11:10 and shared-exponent floats, and BC1 to BC7.
    pub fn from_vk(f: u32) -> Option<Format> {
        let by = |base: u32, order: &[Num]| order.get((f - base) as usize).copied();
        // Vulkan's order within a group; the scaled forms have no hardware type here.
        const N8: [Option<Num>; 7] = [Some(Num::Unorm), Some(Num::Snorm), None, None, Some(Num::Uint), Some(Num::Sint), None];
        const N16: [Option<Num>; 7] = [Some(Num::Unorm), Some(Num::Snorm), None, None, Some(Num::Uint), Some(Num::Sint), Some(Num::Float)];
        const N32: [Num; 3] = [Num::Uint, Num::Sint, Num::Float];
        let packed = |channels, num, pack| Some(Format { channels, bits: 0, pack, num, srgb: matches!(f, 132 | 134 | 136 | 138 | 146), bgra: false });
        match f {
            64 => return packed(4, Num::Unorm, Pack::Rgb10a2),
            68 => return packed(4, Num::Uint, Pack::Rgb10a2),
            122 => return packed(3, Num::Float, Pack::Rg11b10),
            123 => return packed(3, Num::Float, Pack::Rgb9e5),
            // The first pair has no alpha: it reads 1.
            131 | 132 => return packed(3, Num::Unorm, Pack::Bc1),
            133 | 134 => return packed(4, Num::Unorm, Pack::Bc1),
            135 | 136 => return packed(4, Num::Unorm, Pack::Bc2),
            137 | 138 => return packed(4, Num::Unorm, Pack::Bc3),
            139 => return packed(1, Num::Unorm, Pack::Bc4),
            140 => return packed(1, Num::Snorm, Pack::Bc4),
            141 => return packed(2, Num::Unorm, Pack::Bc5),
            142 => return packed(2, Num::Snorm, Pack::Bc5),
            143 | 144 => return packed(3, Num::Float, Pack::Bc6 { signed: f == 144 }),
            145 | 146 => return packed(4, Num::Unorm, Pack::Bc7),
            _ => {}
        }
        let (channels, bits, num) = match f {
            9..=15 => (1, 8, N8[(f - 9) as usize]),
            16..=22 => (2, 8, N8[(f - 16) as usize]),
            37..=43 => (4, 8, N8[(f - 37) as usize]),
            44 | 50 => (4, 8, None),
            70..=76 => (1, 16, N16[(f - 70) as usize]),
            77..=83 => (2, 16, N16[(f - 77) as usize]),
            91..=97 => (4, 16, N16[(f - 91) as usize]),
            98..=100 => (1, 32, by(98, &N32)),
            101..=103 => (2, 32, by(101, &N32)),
            107..=109 => (4, 32, by(107, &N32)),
            _ => return None,
        };
        // VK_FORMAT_R8G8B8A8_SRGB, _B8G8R8A8_UNORM, _B8G8R8A8_SRGB.
        let (srgb, bgra) = (matches!(f, 43 | 50), matches!(f, 44 | 50));
        let num = if srgb || bgra { Num::Unorm } else { num? };
        Some(Format { channels, bits, pack: Pack::Plain, num, srgb, bgra })
    }

    /// Bytes of a texel, or of a compressed block.
    pub fn block_bytes(self) -> u32 {
        match self.pack {
            Pack::Plain => self.channels * self.bits / 8,
            Pack::Rgb10a2 | Pack::Rg11b10 | Pack::Rgb9e5 => 4,
            Pack::Bc1 | Pack::Bc4 => 8,
            _ => 16,
        }
    }

    /// Texels on a compressed block's side, else 1.
    pub fn block_side(self) -> u32 {
        if matches!(self.pack, Pack::Plain | Pack::Rgb10a2 | Pack::Rg11b10 | Pack::Rgb9e5) { 1 } else { 4 }
    }

    /// Whether imageLoad and imageStore can use it.
    pub fn storage(self) -> bool {
        !self.srgb && !self.bgra && self.block_side() == 1 && self.pack != Pack::Rgb9e5
    }

    /// The header words' format fields, the same in every kind of header.
    pub(crate) fn describe(self, h: &mut [u32; 8]) {
        let f = self;
        let mut set = |(name, hi, lo): Field, v: u32| put(h, name, hi, lo, v);
        set(COMPONENTS, f.components());
        for t in [R_DATA_TYPE, G_DATA_TYPE, B_DATA_TYPE, A_DATA_TYPE] {
            set(t, f.num as u32);
        }
        // Channels the format lacks read 0, 0, 1.
        let one = if matches!(f.num, Num::Sint | Num::Uint) { IN_ONE_INT } else { IN_ONE_FLOAT };
        for (c, s) in [X_SOURCE, Y_SOURCE, Z_SOURCE, W_SOURCE].into_iter().enumerate() {
            let c = c as u32;
            let from = if f.bgra && c < 3 { 2 - c } else { c };
            set(s, if c < f.channels { IN_R + from } else if c == 3 { one } else { IN_ZERO });
        }
    }

    fn components(self) -> u32 {
        match self.pack {
            Pack::Plain => {}
            Pack::Rgb10a2 => return RGB10A2,
            Pack::Rg11b10 => return RG11B10,
            Pack::Rgb9e5 => return RGB9E5,
            Pack::Bc1 => return BC1,
            Pack::Bc2 => return BC2,
            Pack::Bc3 => return BC3,
            Pack::Bc4 => return BC4,
            Pack::Bc5 => return BC5,
            Pack::Bc6 { signed: true } => return BC6S,
            Pack::Bc6 { signed: false } => return BC6U,
            Pack::Bc7 => return BC7,
        }
        match (self.channels, self.bits) {
            (4, 32) => RGBA32,
            (4, 16) => RGBA16,
            (4, _) => RGBA8,
            (2, 32) => RG32,
            (2, 16) => RG16,
            (2, _) => RG8,
            (_, 32) => R32,
            (_, 16) => R16,
            _ => R8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The address and the pitch are multiples of 32 bytes.
    Align,
    /// Empty, more than 32768 texels a side, or a pitch narrower than a row.
    Size,
    Root(root::Error),
    /// A slot the kernel reads has no image or no sampler.
    Unbound(u32),
    /// Compressed formats need a tiled image.
    Format,
    /// The view is not a part of the image, or shows it as something it is not.
    View,
    /// The image bound to this slot has another shape than the shader reads.
    Dim(u32),
}

/// A linear 2D image in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image2d {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    /// Bytes from one row to the next.
    pub pitch: u32,
    pub format: Format,
}

/// `maxImageDimension2D`.
pub const MAX_SIDE: u32 = 32768;
/// Pitch granularity for new images: also what copies and render targets want.
pub const PITCH_ALIGN: u32 = 256;

impl Image2d {
    /// The pitch a new image of this width gets.
    pub fn pitch_for(width: u32, format: Format) -> u32 {
        (width * format.block_bytes()).next_multiple_of(PITCH_ALIGN)
    }

    /// The 32-byte texture header (TIC entry).
    pub fn header(&self) -> Result<[u32; 8], Error> {
        if self.va % 32 != 0 || self.va >= 1 << 49 || self.pitch % 32 != 0 {
            return Err(Error::Align);
        }
        if self.format.block_side() != 1 {
            return Err(Error::Format);
        }
        let side = |n: u32| (1..=MAX_SIDE).contains(&n);
        if !side(self.width) || !side(self.height) || self.pitch < self.width * self.format.block_bytes() || self.pitch >= 1 << 21 {
            return Err(Error::Size);
        }
        let f = self.format;
        let mut h = [0u32; 8];
        f.describe(&mut h);
        let mut set = |(name, hi, lo): Field, v: u32| put(&mut h, name, hi, lo, v);
        set(ADDRESS_BITS31TO5, (self.va as u32) >> 5);
        set(ADDRESS_BITS48TO32, (self.va >> 32) as u32);
        set(HEADER_VERSION, SELECT_PITCH);
        set(PITCH_BITS20TO5, self.pitch >> 5);
        set(LOD_ANISO_QUALITY2, 1);
        set(LOD_ANISO_QUALITY, 1);
        set(LOD_ISO_QUALITY, 1);
        set(WIDTH_MINUS_ONE, self.width - 1);
        set(HEIGHT_MINUS_ONE, self.height - 1);
        set(S_R_G_B_CONVERSION, f.srgb as u32);
        set(TEXTURE_TYPE, TWO_D_NO_MIPMAP);
        set(BORDER_SIZE, BORDER_SAMPLER_COLOR);
        set(NORMALIZED_COORDS, 1);
        set(ANISO_FINE_SPREAD_FUNC, SPREAD_FUNC_TWO);
        set(ANISO_COARSE_SPREAD_FUNC, SPREAD_FUNC_ONE);
        Ok(h)
    }
}

/// Writes a field of at most 32 bits that may cross a word boundary.
pub(crate) fn put(h: &mut [u32; 8], name: &str, hi: u32, lo: u32, v: u32) {
    let bits = hi - lo + 1;
    debug_assert!(bits == 32 || v < 1 << bits, "{name} = {v:#x}");
    let _ = (name, bits);
    let (w, s) = ((lo / 32) as usize, lo % 32);
    let v = u64::from(v) << s;
    h[w] |= v as u32;
    if v >> 32 != 0 {
        h[w + 1] |= (v >> 32) as u32;
    }
}

/// `VkSamplerAddressMode`, in Vulkan's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Address {
    Repeat = 0,
    MirroredRepeat = 1,
    ClampToEdge = 2,
    ClampToBorder = 3,
}

impl Address {
    pub fn from_vk(m: u32) -> Option<Address> {
        [Address::Repeat, Address::MirroredRepeat, Address::ClampToEdge, Address::ClampToBorder].get(m as usize).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// Linear filtering (else nearest).
    pub linear: bool,
    /// Linear filtering between mip levels (else the nearest).
    pub mip_linear: bool,
    /// Across, down and back.
    pub address: [Address; 3],
    /// The least and the greatest mip level used, counted from the view's first.
    pub levels: [f32; 2],
    /// Border colour bits (float or integer, as the image's format).
    pub border: [u32; 4],
    /// Coordinates count texels instead of running from 0 to 1.
    pub unnormalized: bool,
}

/// Fields of the sampler's words, as (name, high, low), by word.
pub const SAMPLER_FIELDS: &[(usize, Field)] = &[
    (0, ("ADDRESS_U", 2, 0)),
    (0, ("ADDRESS_V", 5, 3)),
    (0, ("ADDRESS_P", 8, 6)),
    (0, ("S_R_G_B_CONVERSION", 13, 13)),
    (1, ("MAG_FILTER", 2, 0)),
    (1, ("MIN_FILTER", 5, 4)),
    (1, ("MIP_FILTER", 7, 6)),
    (1, ("CUBEMAP_INTERFACE_FILTERING", 9, 8)),
    (1, ("FLOAT_COORD_NORMALIZATION", 25, 25)),
    (2, ("MIN_LOD_CLAMP", 11, 0)),
    (2, ("MAX_LOD_CLAMP", 23, 12)),
    (4, ("BORDER_COLOR_R", 31, 0)),
    (5, ("BORDER_COLOR_G", 31, 0)),
    (6, ("BORDER_COLOR_B", 31, 0)),
    (7, ("BORDER_COLOR_A", 31, 0)),
];
/// (name, value) of the enums used; [`Address`] has the hardware's order too.
pub const SAMPLER_VALUES: &[(&str, u32)] = &[
    ("TEXSAMP0_ADDRESS_U_WRAP", Address::Repeat as u32),
    ("TEXSAMP0_ADDRESS_U_MIRROR", Address::MirroredRepeat as u32),
    ("TEXSAMP0_ADDRESS_U_CLAMP_TO_EDGE", Address::ClampToEdge as u32),
    ("TEXSAMP0_ADDRESS_U_BORDER", Address::ClampToBorder as u32),
    ("TEXSAMP1_MAG_FILTER_MAG_POINT", POINT),
    ("TEXSAMP1_MAG_FILTER_MAG_LINEAR", LINEAR),
    ("TEXSAMP1_MIN_FILTER_MIN_POINT", POINT),
    ("TEXSAMP1_MIN_FILTER_MIN_LINEAR", LINEAR),
    ("TEXSAMP1_MIP_FILTER_MIP_POINT", MIP_POINT),
    ("TEXSAMP1_MIP_FILTER_MIP_LINEAR", MIP_LINEAR),
    ("TEXSAMP1_CUBEMAP_INTERFACE_FILTERING_AUTO_SPAN_SEAM", AUTO_SPAN_SEAM),
    ("TEXSAMP1_FLOAT_COORD_NORMALIZATION_FORCE_UNNORMALIZED_COORDS", 1),
];
const POINT: u32 = 1;
const LINEAR: u32 = 2;
const MIP_POINT: u32 = 2;
const MIP_LINEAR: u32 = 3;
/// Filters reach across a cube's edges.
const AUTO_SPAN_SEAM: u32 = 2;

impl Sampler {
    pub const NEAREST: Sampler = Sampler { linear: false, mip_linear: false, address: [Address::ClampToEdge; 3], levels: [0.0, 16.0], border: [0; 4], unnormalized: false };

    /// The 32-byte sampler (TSC entry).
    pub fn entry(&self) -> [u32; 8] {
        let [u, v, w] = self.address.map(|a| a as u32);
        let f = if self.linear { LINEAR } else { POINT };
        let mip = if self.mip_linear { MIP_LINEAR } else { MIP_POINT };
        // Four bits of level, eight of fraction.
        let [least, most] = self.levels.map(|l| (l * 256.0).clamp(0.0, 4095.0) as u32);
        let [r, g, b, a] = self.border;
        [
            u | v << 3 | w << 6 | 1 << 13,
            f | f << 4 | mip << 6 | AUTO_SPAN_SEAM << 8 | (self.unnormalized as u32) << 25,
            least | most << 12,
            0,
            r,
            g,
            b,
            a,
        ]
    }
}

/// What an instruction's constant operand holds: texture header and sampler index.
pub fn handle(header: u32, sampler: u32) -> u32 {
    debug_assert!(header < 1 << 20 && sampler < 1 << 12);
    header | sampler << 20
}

/// Fills the root-table slots of every image, sampler, and image and sampler pair the
/// kernel uses. `header(slot)` and `sampler(slot)` name the pool entries bound there.
pub fn bind(k: &Kernel, root: &mut Root, header: impl Fn(u32) -> Option<u32>, sampler: impl Fn(u32) -> Option<u32>) -> Result<(), Error> {
    let h = |s: u32| header(s).ok_or(Error::Unbound(s));
    let t = |s: u32| sampler(s).ok_or(Error::Unbound(s));
    for i in &k.images {
        let v = match i.kind {
            ImageKind::Combined => handle(h(i.slot)?, t(i.slot)?),
            ImageKind::Sampled | ImageKind::Storage => handle(h(i.slot)?, 0),
            // Read only through a pair's slot.
            ImageKind::Sampler => continue,
        };
        root.set_image(i.slot, v).map_err(Error::Root)?;
    }
    for p in &k.pairs {
        root.set_image(p.slot, handle(h(p.image)?, t(p.sampler)?)).map_err(Error::Root)?;
    }
    Ok(())
}

/// The pool entries for one of Bobbin's image test cases, and its handles in `root`:
/// images and samplers from entry 1 on. `texels(n)` is buffer `n`'s address.
pub fn case_pools(c: &Case, k: &Kernel, root: &mut Root, texels: impl Fn(usize) -> u64) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let (mut headers, mut samplers) = (vec![0u32; 8], vec![0u32; 8]);
    for i in &c.images {
        let format = Format::from_vk(i.format).ok_or(Error::Size)?;
        headers.extend(Image2d { va: texels(i.texels), width: i.width, height: i.height, pitch: i.pitch, format }.header()?);
    }
    for s in &c.samplers {
        let mode = |n: usize| Address::from_vk(s.address[n]).ok_or(Error::Size);
        let address = [mode(0)?, mode(1)?, Address::ClampToEdge];
        samplers.extend(Sampler { linear: s.linear, address, border: s.border, ..Sampler::NEAREST }.entry());
    }
    let entry = |n: Option<usize>| n.map(|n| n as u32 + 1);
    bind(k, root, |slot| entry(c.images.iter().position(|i| i.slot == slot)), |slot| entry(c.samplers.iter().position(|s| s.slot == slot)))?;
    Ok((headers, samplers))
}
