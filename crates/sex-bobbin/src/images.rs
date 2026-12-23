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
const LOD: u32 = 2;
const GRAD: u32 = 4;
const CONST_OFFSET: u32 = 8;
/// NonPrivateTexel, VolatileTexel, SignExtend, ZeroExtend: no operand, no effect here.
const FLAGS: u32 = 0x400 | 0x800 | 0x1000 | 0x2000;
/// MakeTexelAvailable / MakeTexelVisible, each with a scope: every access is already
/// `.STRONG.SM`, and `barrier()` waits for them.
const SCOPED: u32 = 0x100 | 0x200;

fn handle(slot: u32) -> u16 {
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
                gradient(l, a, slot, dim, p, dx, dy, o.offset.is_some())?;
            } else {
                let lod = o.lod.ok_or(Error::Shape("sampling without an explicit level"))?;
                // Level 0 has the same bits as an integer and as a float.
                let (op, lod) = if matches!(lod, Val::K(0)) { (TexOp::Sample, None) } else { (TexOp::SampleLod, Some(lod)) };
                texture(l, a, slot, dim, p, lod, o.offset.map(|o| packed(o, 4)), op)?;
            }
        }
        op::IMAGE_FETCH => {
            let (slot, dim) = image_of(l, arg(2)?)?;
            let mut p = Place::texel(l, arg(3)?, dim)?;
            let o = Operands::parse(l, &a[4..])?;
            for (c, d) in p.coords.iter_mut().zip(o.offset.unwrap_or_default()) {
                *c = add(l, *c, d)?;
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
            texture(l, a, slot, dim, p, None, o.offset.map(|o| packed(o, 8)), TexOp::Gather(comp))?;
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
struct Place {
    layer: Option<Val>,
    coords: Vec<Val>,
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
        Ok(Place { layer: dim.arrayed().then(|| part(n)), coords: (0..n).map(part).collect() })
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

/// `offset` in fields of `step` bits, the way AOFFI wants it: 4-bit numbers for a
/// sample, 6-bit ones in bytes for a gather.
fn packed(offset: [u32; 3], step: u32) -> Val {
    let mask = if step == 4 { 0xf } else { 0x3f };
    Val::K(offset.iter().rev().fold(0, |w, &o| w << step | (o & mask)))
}

fn add(l: &mut Lower, x: Val, k: u32) -> Result<Val, Error> {
    if k == 0 {
        return Ok(x);
    }
    let (a, d) = (l.reg(x)?, (l.val(1), 0));
    l.emit(OpR::Iadd3 { d, a, b: SrcR::Imm(k), c: VRZ, neg_b: false });
    Ok(Val::R(d))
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
fn run(l: &mut Lower, v: &[Val]) -> Result<VReg, Error> {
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

/// One texture instruction, its values in the unit's order: layer, coordinates, level,
/// offsets.
#[allow(clippy::too_many_arguments)]
fn texture(l: &mut Lower, a: &[u32], slot: u32, dim: TexDim, p: Place, lod: Option<Val>, offset: Option<Val>, op: TexOp) -> Result<(), Error> {
    let v: Vec<Val> = p.layer.into_iter().chain(p.coords).chain(lod).chain(offset).collect();
    let first = if op.scalar(dim, offset.is_some()) { v.len().div_ceil(2) } else { dim.arrayed() as usize + dim.coords() as usize };
    issue(l, a, slot, dim, &v[..first], &v[first..], offset.is_some(), op)
}

/// `textureGrad`: coordinates then layer, and each coordinate's two derivatives.
#[allow(clippy::too_many_arguments)]
fn gradient(l: &mut Lower, a: &[u32], slot: u32, dim: TexDim, p: Place, dx: u32, dy: u32, offset: bool) -> Result<(), Error> {
    if dim.coords() == 3 || offset {
        return Err(Error::Shape("gradient of a 3D or cube image, or with an offset"));
    }
    let v: Vec<Val> = p.coords.into_iter().chain(p.layer).collect();
    let (dx, dy) = (l.get(dx)?, l.get(dy)?);
    let part = |v: Val, k: usize| if let Val::Vec { .. } = v { Lower::comp(v, k) } else { v };
    let slopes: Vec<Val> = (0..dim.coords() as usize).flat_map(|k| [part(dx, k), part(dy, k)]).collect();
    issue(l, a, slot, dim, &v, &slopes, false, TexOp::Grad)
}

#[allow(clippy::too_many_arguments)]
fn issue(l: &mut Lower, a: &[u32], slot: u32, dim: TexDim, first: &[Val], second: &[Val], offset: bool, op: TexOp) -> Result<(), Error> {
    let ra = run(l, first)?;
    let rb = if second.is_empty() { VRZ } else { run(l, second)? };
    let (d, d2) = (l.val(2), l.val(2));
    l.emit(OpR::Tex { d: (d, 0), d2: (d2, 0), a: ra, b: rb, cb: handle(slot), op, dim, offset });
    result(l, a, [(d, 0), (d, 1), (d2, 0), (d2, 1)])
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
    lod: Option<Val>,
    /// Ids of the derivatives across and down.
    grad: Option<(u32, u32)>,
    offset: Option<[u32; 3]>,
}

impl Operands {
    /// The optional image operands: a mask, then its operands in bit order.
    fn parse(l: &Lower, a: &[u32]) -> Result<Operands, Error> {
        let mut o = Operands::default();
        let Some((&mask, mut rest)) = a.split_first() else { return Ok(o) };
        if mask & !(LOD | GRAD | CONST_OFFSET | FLAGS | SCOPED) != 0 {
            return Err(Error::Shape("image operand (bias, run-time offset or sample)"));
        }
        let mut next = || {
            let (&id, r) = rest.split_first().ok_or(Error::Truncated)?;
            rest = r;
            Ok::<u32, Error>(id)
        };
        if mask & LOD != 0 {
            o.lod = Some(l.get(next()?)?);
        }
        if mask & GRAD != 0 {
            o.grad = Some((next()?, next()?));
        }
        if mask & CONST_OFFSET != 0 {
            let id = next()?;
            let mut offset = [0; 3];
            match l.cconsts.get(&id) {
                Some(c) => {
                    for (o, c) in offset.iter_mut().zip(c) {
                        *o = l.consts.get(c).copied().ok_or(Error::Shape("image offset is not a constant"))?;
                    }
                }
                None => offset[0] = l.consts.get(&id).copied().ok_or(Error::Shape("image offset is not a constant"))?,
            }
            o.offset = Some(offset);
        }
        Ok(o)
    }
}
