// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Images and samplers: 1D, 2D, 3D and cube sampled images (combined or with a separate
//! sampler), their arrays and mip levels, and storage images.
//!
//! An image or combined image sampler takes one root-table slot, as a buffer does. The
//! low word of its slot is the 32-bit handle the texture unit wants (texture header
//! index | sampler index << 20), which instructions name directly as `c[0x0][slot]`.
//! A separate texture and sampler that the shader puts together get one more slot, listed
//! in `Kernel::pairs`, for the driver to fill with the two indices combined.

use super::*;
use crate::sm86::{TexDim, TexOp};

/// What a descriptor that is not a buffer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageKind {
    /// Combined image sampler (`sampler2D`).
    Combined,
    /// Sampled image without its sampler (`texture2D`).
    Sampled,
    /// `sampler`.
    Sampler,
    /// Storage image (`image2D`).
    Storage,
}

/// An image or sampler descriptor the kernel uses, and its root-table slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub set: u32,
    pub binding: u32,
    pub slot: u32,
    pub kind: ImageKind,
    /// The shape the shader reads it as, which its texture header must agree with. A
    /// storage cube is a 2D array of faces. Meaningless for a sampler.
    pub dim: TexDim,
}

/// A separate texture and sampler used together: the slots of both, and the slot whose
/// handle must combine them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePair {
    pub image: u32,
    pub sampler: u32,
    pub slot: u32,
}

/// The descriptor kind of a variable's type, and its shape.
pub(super) fn kind_of(l: &Lower, ty: u32) -> Result<(ImageKind, TexDim), Error> {
    let shape = |t: u32| match l.tys.get(&t) {
        Some(Ty::Image { multisampled: true, .. }) => Err(Error::Shape("multisampled image")),
        Some(Ty::Image { dim, arrayed, storage, .. }) => Ok((*storage, match (dim, arrayed) {
            (0, false) => TexDim::D1,
            (0, true) => TexDim::D1Array,
            (1, false) => TexDim::D2,
            (1, true) => TexDim::D2Array,
            (2, false) => TexDim::D3,
            (3, false) => TexDim::Cube,
            (3, true) => TexDim::CubeArray,
            _ => return Err(Error::Shape("rectangle, buffer or subpass image")),
        })),
        _ => Err(Error::Shape("array of images, or another opaque type")),
    };
    match l.tys.get(&ty) {
        Some(Ty::Sampler) => Ok((ImageKind::Sampler, TexDim::D2)),
        Some(Ty::SampledImage { image }) => shape(*image).map(|(_, dim)| (ImageKind::Combined, dim)),
        _ => shape(ty).map(|(storage, dim)| (if storage { ImageKind::Storage } else { ImageKind::Sampled }, dim)),
    }
}

/// Image operand bits (SPIR-V 3.14).
const BIAS: u32 = 1;
const LOD: u32 = 2;
const GRAD: u32 = 4;
const CONST_OFFSET: u32 = 8;
const OFFSET: u32 = 0x10;
const CONST_OFFSETS: u32 = 0x20;
/// NonPrivateTexel, VolatileTexel, SignExtend, ZeroExtend: no operand, no effect here.
const FLAGS: u32 = 0x400 | 0x800 | 0x1000 | 0x2000;
/// MakeTexelAvailable / MakeTexelVisible, each with a scope: every access is already
/// `.STRONG.SM`, and `barrier()` waits for them.
const SCOPED: u32 = 0x100 | 0x200;

pub(super) fn handle(slot: u32) -> u16 {
    abi::BUFFERS + 8 * slot as u16
}

/// Lowers `opc` when it is about images; false when it is not.
pub(super) fn lower(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
        op::LOAD => {
            let Ok(Val::ImgPtr { slot, dim }) = l.get(arg(2)?) else { return Ok(false) };
            l.vals.insert(arg(1)?, Val::Img { slot, dim });
        }
        op::SAMPLED_IMAGE => {
            let ((image, dim), (sampler, _)) = (image_of(l, arg(2)?)?, image_of(l, arg(3)?)?);
            let slot = match l.pairs.iter().find(|p| p.image == image && p.sampler == sampler) {
                Some(p) => p.slot,
                None => {
                    let slot = l.next_slot;
                    if slot >= abi::MAX_BINDINGS {
                        return Err(Error::Shape("more than 32 descriptors"));
                    }
                    l.next_slot += 1;
                    l.pairs.push(ImagePair { image, sampler, slot });
                    slot
                }
            };
            l.vals.insert(arg(1)?, Val::Img { slot, dim });
        }
        op::IMAGE => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            l.vals.insert(arg(1)?, Val::Img { slot, dim });
        }
        op::IMAGE_SAMPLE_EXPLICIT_LOD => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let p = Place::sampled(l, arg(3)?, dim)?;
            let o = Operands::parse(l, &a[4..])?;
            if let Some((dx, dy)) = o.grad {
                gradient(l, a, slot, dim, p, dx, dy, o.offset)?;
            } else {
                let lod = o.lod.ok_or(Error::Shape("sampling without an explicit level"))?;
                // Level 0 has the same bits as an integer and as a float.
                let (op, lod) = if matches!(lod, Val::K(0)) { (TexOp::Sample, None) } else { (TexOp::SampleLod, Some(lod)) };
                let offset = o.packed(l, 4)?;
                texture(l, a, slot, dim, p, lod, offset, op)?;
            }
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let p = Place::sampled(l, arg(3)?, dim)?;
            let o = Operands::parse(l, a.get(4..).unwrap_or(&[]))?;
            let offset = o.packed(l, 4)?;
            // Only fragment shaders have neighbours to choose a level by.
            let (op, bias) = match (l.stage, o.bias) {
                (Stage::Fragment, None) => (TexOp::SampleAuto, None),
                (Stage::Fragment, bias) => (TexOp::SampleBias, bias),
                _ => (TexOp::Sample, None),
            };
            texture(l, a, slot, dim, p, bias, offset, op)?;
        }
        op::IMAGE_FETCH => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let mut p = Place::texel(l, arg(3)?, dim)?;
            let o = Operands::parse(l, &a[4..])?;
            for (c, d) in p.coords.iter_mut().zip(o.offset.unwrap_or([Val::K(0); 3])) {
                *c = binop_int(l, op::I_ADD, a[0], *c, d)?;
            }
            if let Some(layer) = p.layer {
                p.layer = Some(iminmax(l, layer, Val::K(0xffff), false, false)?);
            }
            let (op, lod) = match o.lod {
                None | Some(Val::K(0)) => (TexOp::Fetch, None),
                lod => (TexOp::FetchLod, lod),
            };
            texture(l, a, slot, dim, p, lod, None, op)?;
        }
        op::IMAGE_GATHER => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let p = Place::sampled(l, arg(3)?, dim)?;
            let comp = match l.get(arg(4)?)? {
                Val::K(k @ 0..=3) => k as u8,
                _ => return Err(Error::Shape("gather component is not a constant 0..3")),
            };
            let o = Operands::parse(l, &a[5..])?;
            if o.lod.is_some() || o.grad.is_some() {
                return Err(Error::Shape("gather with a level"));
            }
            if let Some(offsets) = o.offsets {
                // Four gathers, each for the texel at the footprint's own corner: the last
                // of the four it answers.
                let mut r = [VRZ; 4];
                for (r, offset) in r.iter_mut().zip(offsets) {
                    let one = Operands { offset: Some(offset), ..Operands::default() }.packed(l, 8)?;
                    *r = texels(l, slot, dim, p.clone(), None, one, TexOp::Gather(comp))?[3];
                }
                result(l, a, r)?;
                return Ok(true);
            }
            let offset = o.packed(l, 8)?;
            texture(l, a, slot, dim, p, None, offset, TexOp::Gather(comp))?;
        }
        op::IMAGE_READ => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            Operands::parse(l, &a[4..])?;
            let addr = Place::address(l, arg(3)?, dim)?;
            let d = l.val(4);
            l.emit(OpR::Suld { d: (d, 0), addr, cb: handle(slot), dim });
            result(l, a, [(d, 0), (d, 1), (d, 2), (d, 3)])?;
        }
        op::IMAGE_WRITE => {
            let (slot, dim) = image_of(l, arg(0)?)?;
            Operands::parse(l, &a[3..])?;
            let texel = l.get(arg(2)?)?;
            let n = if let Val::Vec { n, .. } = texel { n as usize } else { 1 };
            let addr = Place::address(l, arg(1)?, dim)?;
            let v: Vec<Val> = (0..4).map(|k| if k < n { Lower::comp(texel, k) } else { Val::K(0) }).collect();
            let data = run(l, &v)?;
            l.emit(OpR::Sust { addr, data, cb: handle(slot), dim });
        }
        op::IMAGE_TEXEL_POINTER => {
            let Val::ImgPtr { slot, dim } = l.get(arg(2)?)? else { return Err(Error::Shape("texel pointer into something else than an image")) };
            let addr = Place::address(l, arg(3)?, dim)?;
            l.vals.insert(arg(1)?, Val::TexelPtr { slot, dim, addr });
        }
        op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_SIZE_LOD => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let lod = if opc == op::IMAGE_QUERY_SIZE_LOD { l.get(arg(3)?)? } else { Val::K(0) };
            let lod = solid(l, lod)?;
            let n = l.scalars(arg(0)?)? as usize;
            // The unit answers in the shader's order: the sides, then the layers.
            let mut r = [VRZ; 4];
            for (comp, x) in r.iter_mut().enumerate().take(n) {
                *x = (l.val(1), 0);
                l.emit(OpR::Txq { d: *x, lod, cb: handle(slot), comp: comp as u8 });
            }
            // A storage cube array is an array of faces. x * 43691 >> 18 = x / 6 for the
            // layers an image can have (2048).
            if opc == op::IMAGE_QUERY_SIZE && dim == TexDim::CubeArray {
                let (t, d) = ((l.val(1), 0), (l.val(1), 0));
                l.emit(OpR::Imad { d: t, a: r[2], b: SrcR::Imm(43691), c: VRZ, signed: false });
                l.emit(OpR::Shf { d, a: t, s: SrcR::Imm(18), right: true, signed: false });
                r[2] = d;
            }
            l.vals.insert(arg(1)?, if n == 1 { Val::R(r[0]) } else { Val::Vec { n: n as u8, r } });
        }
        op::IMAGE_QUERY_LEVELS => {
            let (slot, _) = image_of(l, arg(2)?)?;
            let lod = solid(l, Val::K(0))?;
            let d = (l.val(1), 0);
            l.emit(OpR::Txq { d, lod, cb: handle(slot), comp: 3 });
            l.vals.insert(arg(1)?, Val::R(d));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn image_of(l: &Lower, id: u32) -> Result<(u32, TexDim), Error> {
    match l.get(id)? {
        Val::Img { slot, dim } => Ok((slot, dim)),
        _ => Err(Error::Shape("image operand is not an image")),
    }
}

/// Where in the image an instruction looks.
#[derive(Clone)]
struct Place {
    layer: Option<Val>,
    coords: Vec<Val>,
    /// What a cube's direction was multiplied by.
    scale: Val,
}

impl Place {
    /// The coordinate `id` as SPIR-V packs it: the coordinates, then the layer.
    fn of(l: &mut Lower, id: u32, dim: TexDim) -> Result<Place, Error> {
        let v = l.get(id)?;
        let (n, want) = (dim.coords() as usize, dim.coords() as usize + dim.arrayed() as usize);
        let have = if let Val::Vec { n, .. } = v { n as usize } else { 1 };
        if have < want {
            return Err(Error::Shape("image coordinate"));
        }
        let part = |k: usize| if have == 1 { v } else { Lower::comp(v, k) };
        Ok(Place { layer: dim.arrayed().then(|| part(n)), coords: (0..n).map(part).collect(), scale: Val::K(0) })
    }

    /// Integer texel coordinates.
    fn texel(l: &mut Lower, id: u32, dim: TexDim) -> Result<Place, Error> {
        if dim.cube() {
            return Err(Error::Shape("texel fetch from a cube"));
        }
        Place::of(l, id, dim)
    }

    /// Float coordinates, as the unit wants them: the layer rounded to an integer, and a
    /// cube's direction scaled until its longest side is 1 (NVIDIA's compiler and Mesa's
    /// both do; the unit only picks the face).
    fn sampled(l: &mut Lower, id: u32, dim: TexDim) -> Result<Place, Error> {
        let mut p = Place::of(l, id, dim)?;
        if let Some(layer) = p.layer {
            let even = unary(l, layer, |d, s| OpR::Frnd { d, s, mode: Round::Even })?;
            let whole = unary(l, Val::R(even), |d, s| OpR::F2iU32 { d, s })?;
            p.layer = Some(iminmax(l, Val::R(whole), Val::K(0xffff), false, false)?);
        }
        if dim.cube() {
            let mut long = Val::K(0);
            for (k, &c) in p.coords.iter().enumerate() {
                let side = Val::R(unary(l, c, |d, s| OpR::Lop3 { d, a: s, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 })?);
                long = if k == 0 { side } else { fminmax(l, long, side, true)? };
            }
            let scale = unary(l, long, |d, s| OpR::Mufu { d, s, f: Mufu::Rcp })?;
            p.scale = Val::R(scale);
            for c in &mut p.coords {
                *c = Val::R(unary(l, *c, |d, s| OpR::Fmul { d, a: s, b: SrcR::Reg(scale) })?);
            }
        }
        Ok(p)
    }

    /// The register run a SULD or SUST takes its address from.
    fn address(l: &mut Lower, id: u32, dim: TexDim) -> Result<VReg, Error> {
        // x, y and the face counted through all cubes.
        let dim = if dim.cube() { TexDim::D2Array } else { dim };
        let p = Place::of(l, id, dim)?;
        let v: Vec<Val> = p.coords.into_iter().chain(p.layer).collect();
        run(l, &v)
    }
}

/// A real register, zero included: NVIDIA's compilers never give the texture unit RZ for
/// a first operand.
fn solid(l: &mut Lower, v: Val) -> Result<VReg, Error> {
    match v {
        Val::R(r) if r != VRZ => Ok(r),
        v => {
            let v = if matches!(v, Val::R(_)) { Val::K(0) } else { v };
            let (s, d) = (l.src(v)?, (l.val(1), 0));
            l.emit(OpR::Mov { d, s });
            Ok(d)
        }
    }
}

/// Values in neighbouring registers; three get a zero for company. None is RZ.
pub(super) fn run(l: &mut Lower, v: &[Val]) -> Result<VReg, Error> {
    if let &[one] = v {
        return solid(l, one);
    }
    let width = v.len().next_power_of_two();
    let mut from = Vec::with_capacity(width);
    for &x in v {
        from.push(l.src(x)?);
    }
    from.resize(width, SrcR::Imm(0));
    let p = l.val(width as u8);
    for (k, s) in from.into_iter().enumerate() {
        l.emit(OpR::Mov { d: (p, k as u8), s });
    }
    Ok((p, 0))
}

/// One texture instruction and its result.
#[allow(clippy::too_many_arguments)]
fn texture(l: &mut Lower, a: &[u32], slot: u32, dim: TexDim, p: Place, lod: Option<Val>, offset: Option<Val>, op: TexOp) -> Result<(), Error> {
    let r = texels(l, slot, dim, p, lod, offset, op)?;
    result(l, a, r)
}

/// One texture instruction, its values in the unit's order: layer, coordinates, level,
/// offsets.
fn texels(l: &mut Lower, slot: u32, dim: TexDim, p: Place, lod: Option<Val>, offset: Option<Val>, op: TexOp) -> Result<[VReg; 4], Error> {
    let v: Vec<Val> = p.layer.into_iter().chain(p.coords).chain(lod).chain(offset).collect();
    let first = if op.scalar(dim, offset.is_some()) { v.len().div_ceil(2) } else { dim.arrayed() as usize + dim.coords() as usize };
    issue(l, slot, dim, &v[..first], &v[first..], offset.is_some(), op)
}

/// `textureGrad`. TXD takes the coordinates then the layer, and each coordinate's two
/// derivatives. It has no form for 3D and cube images, and packs an offset with the layer
/// in a way no public compiler shows: those get the level worked out here (as Mesa does
/// for 3D and cubes).
#[allow(clippy::too_many_arguments)]
fn gradient(l: &mut Lower, a: &[u32], slot: u32, dim: TexDim, p: Place, dx: u32, dy: u32, offset: Option<[Val; 3]>) -> Result<(), Error> {
    let part = |v: Val, k: usize| if let Val::Vec { .. } = v { Lower::comp(v, k) } else { v };
    let (dx, dy) = (l.get(dx)?, l.get(dy)?);
    let n = dim.coords() as usize;
    if n == 3 || offset.is_some() {
        let slopes = [dx, dy].map(|d| (0..n).map(|k| part(d, k)).collect::<Vec<Val>>());
        let lod = level(l, slot, dim, &p, slopes)?;
        let offset = Operands { offset, ..Operands::default() }.packed(l, 4)?;
        return texture(l, a, slot, dim, p, Some(lod), offset, TexOp::SampleLod);
    }
    let v: Vec<Val> = p.coords.into_iter().chain(p.layer).collect();
    let slopes: Vec<Val> = (0..n).flat_map(|k| [part(dx, k), part(dy, k)]).collect();
    let r = issue(l, slot, dim, &v, &slopes, false, TexOp::Grad)?;
    result(l, a, r)
}

/// The mip level where the longer of two steps through the image is one texel long
/// (Vulkan 16.5.7, with the exact lengths).
fn level(l: &mut Lower, slot: u32, dim: TexDim, p: &Place, slopes: [Vec<Val>; 2]) -> Result<Val, Error> {
    let zero = solid(l, Val::K(0))?;
    let mut size = Vec::new();
    for comp in 0..if dim.cube() { 1 } else { dim.coords() } {
        let t = (l.val(1), 0);
        l.emit(OpR::Txq { d: t, lod: zero, cb: handle(slot), comp });
        size.push(Val::R(unary(l, Val::R(t), |d, s| OpR::I2fp { d, s, signed: false })?));
    }
    // A cube's direction: its longest side, with its sign, and that side's own number
    // (z before y before x, as faces are picked).
    let mut major = None;
    if dim.cube() {
        size[0] = binop_float(l, op::F_MUL, size[0], Val::K(0.5f32.to_bits()))?;
        let mut side = Vec::new();
        for &c in &p.coords {
            side.push(Val::R(unary(l, c, |d, s| OpR::Lop3 { d, a: s, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 })?));
        }
        let xy = fminmax(l, side[0], side[1], true)?;
        let ge = |l: &mut Lower, x: Val, y: Val| -> Result<Cond, Error> {
            let (a, b) = l.ab(x, y)?;
            let p = l.new_pred()?;
            l.emit(OpR::Fsetp { p, a, b, cmp: Cmp::Ge });
            Ok((p, false))
        };
        major = Some((ge(l, side[2], xy)?, ge(l, side[1], side[0])?));
    }
    let mut longest = None;
    for d in slopes {
        let mut d = d;
        if let Some((z, y)) = major {
            // The step over the direction's longest side, then what is left of it once
            // the point is back on the cube: s = x / m, so ds = dx / m - s * dm / m.
            for c in &mut d {
                *c = binop_float(l, op::F_MUL, *c, p.scale)?;
            }
            let pick = |l: &mut Lower, v: &[Val]| {
                let xy = select(l, y, v[1], v[0])?;
                select(l, z, v[2], xy)
            };
            let (step, sign) = (pick(l, &d)?, pick(l, &p.coords)?);
            let along = binop_float(l, op::F_MUL, step, sign)?;
            for (c, &q) in d.iter_mut().zip(&p.coords) {
                let back = binop_float(l, op::F_MUL, q, along)?;
                *c = binop_float(l, op::F_SUB, *c, back)?;
            }
        }
        let mut sum = None;
        for (k, c) in d.into_iter().enumerate() {
            let t = binop_float(l, op::F_MUL, c, size[k % size.len()])?;
            let t = l.reg(t)?;
            let square = (l.val(1), 0);
            l.emit(match sum {
                None => OpR::Fmul { d: square, a: t, b: SrcR::Reg(t) },
                Some(c) => OpR::Ffma { d: square, a: t, b: SrcR::Reg(t), c },
            });
            sum = Some(square);
        }
        let sum = Val::R(sum.ok_or(Error::Shape("gradient"))?);
        longest = Some(match longest {
            None => sum,
            Some(x) => fminmax(l, x, sum, true)?,
        });
    }
    let log = unary(l, longest.ok_or(Error::Shape("gradient"))?, |d, s| OpR::Mufu { d, s, f: Mufu::Lg2 })?;
    binop_float(l, op::F_MUL, Val::R(log), Val::K(0.5f32.to_bits()))
}

fn issue(l: &mut Lower, slot: u32, dim: TexDim, first: &[Val], second: &[Val], offset: bool, op: TexOp) -> Result<[VReg; 4], Error> {
    let ra = run(l, first)?;
    let rb = if second.is_empty() { VRZ } else { run(l, second)? };
    let (d, d2) = (l.val(2), l.val(2));
    l.emit(OpR::Tex { d: (d, 0), d2: (d2, 0), a: ra, b: rb, cb: handle(slot), op, dim, offset });
    Ok([(d, 0), (d, 1), (d2, 0), (d2, 1)])
}

/// Names the four result registers, as many as the result type has.
fn result(l: &mut Lower, a: &[u32], r: [VReg; 4]) -> Result<(), Error> {
    let (ty, id) = (a[0], a[1]);
    let n = l.scalars(ty)?;
    if l.scalar_bytes(ty) != 4 {
        return Err(Error::Shape("image texels that are not 32-bit in the shader"));
    }
    let v = if n == 1 { Val::R(r[0]) } else { Val::Vec { n: n as u8, r } };
    l.vals.insert(id, v);
    Ok(())
}

#[derive(Default)]
struct Operands {
    bias: Option<Val>,
    lod: Option<Val>,
    /// Ids of the derivatives across and down.
    grad: Option<(u32, u32)>,
    offset: Option<[Val; 3]>,
    /// `textureGatherOffsets`: one offset for each of the four texels.
    offsets: Option<[[Val; 3]; 4]>,
}

impl Operands {
    /// The optional image operands: a mask, then its operands in bit order.
    fn parse(l: &Lower, a: &[u32]) -> Result<Operands, Error> {
        let mut o = Operands::default();
        let Some((&mask, mut rest)) = a.split_first() else { return Ok(o) };
        if mask & !(BIAS | LOD | GRAD | CONST_OFFSET | OFFSET | CONST_OFFSETS | FLAGS | SCOPED) != 0 {
            return Err(Error::Shape("image operand (sample or least level)"));
        }
        let mut next = || {
            let (&id, r) = rest.split_first().ok_or(Error::Truncated)?;
            rest = r;
            Ok::<u32, Error>(id)
        };
        if mask & BIAS != 0 {
            o.bias = Some(l.get(next()?)?);
        }
        if mask & LOD != 0 {
            o.lod = Some(l.get(next()?)?);
        }
        if mask & GRAD != 0 {
            o.grad = Some((next()?, next()?));
        }
        let fixed = |id: u32| {
            let k = |id: &u32| l.consts.get(id).map(|&k| Val::K(k)).ok_or(Error::Shape("image offset is not a constant"));
            let mut offset = [Val::K(0); 3];
            match l.cconsts.get(&id) {
                Some(c) => {
                    for (o, c) in offset.iter_mut().zip(c) {
                        *o = k(c)?;
                    }
                }
                None => offset[0] = k(&id)?,
            }
            Ok::<_, Error>(offset)
        };
        if mask & CONST_OFFSET != 0 {
            o.offset = Some(fixed(next()?)?);
        }
        if mask & OFFSET != 0 {
            o.offset = Some(match l.get(next()?)? {
                Val::Vec { n, r } => core::array::from_fn(|k| if k < n as usize { Val::R(r[k]) } else { Val::K(0) }),
                v => [v, Val::K(0), Val::K(0)],
            });
        }
        if mask & CONST_OFFSETS != 0 {
            let four = l.cconsts.get(&next()?).filter(|c| c.len() == 4).ok_or(Error::Shape("gather offsets are not four constants"))?;
            let mut offsets = [[Val::K(0); 3]; 4];
            for (o, &id) in offsets.iter_mut().zip(four) {
                *o = fixed(id)?;
            }
            o.offsets = Some(offsets);
        }
        Ok(o)
    }

    /// The offset the way AOFFI wants it, in fields of `step` bits: 4-bit numbers for a
    /// sample, 6-bit ones in bytes for a gather.
    fn packed(&self, l: &mut Lower, step: u32) -> Result<Option<Val>, Error> {
        let Some(offset) = self.offset else { return Ok(None) };
        let mask = if step == 4 { 0xf } else { 0x3f };
        let mut word = Val::K(0);
        for (k, v) in (0..).zip(offset) {
            let field = match v {
                Val::K(v) => Val::K((v & mask) << (k * step)),
                v => {
                    let low = unary(l, v, |d, s| OpR::Lop3 { d, a: s, b: SrcR::Imm(mask), c: VRZ, lut: 0xc0 })?;
                    if k == 0 { Val::R(low) } else { Val::R(unary(l, Val::R(low), |d, a| OpR::Shf { d, a, s: SrcR::Imm(k * step), right: false, signed: false })?) }
                }
            };
            word = match (word, field) {
                (Val::K(a), Val::K(b)) => Val::K(a | b),
                (Val::K(0), v) | (v, Val::K(0)) => v,
                (a, b) => {
                    let (a, b) = l.ab(a, b)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d, a, b, c: VRZ, lut: 0xfc });
                    Val::R(d)
                }
            };
        }
        Ok(Some(word))
    }
}
