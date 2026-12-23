// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Images and samplers: 2D sampled images (combined or with a separate sampler) and 2D
//! storage images.
//!
//! An image or combined image sampler takes one root-table slot, as a buffer does. The
//! low word of its slot is the 32-bit handle the texture unit wants (texture header
//! index | sampler index << 20), which instructions name directly as `c[0x0][slot]`.
//! A separate texture and sampler that the shader puts together get one more slot, listed
//! in `Kernel::pairs`, for the driver to fill with the two indices combined.

use super::*;
use crate::sm86::TexOp;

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
}

/// A separate texture and sampler used together: the slots of both, and the slot whose
/// handle must combine them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePair {
    pub image: u32,
    pub sampler: u32,
    pub slot: u32,
}

/// The descriptor kind of a variable's type. Only plain 2D images: a linear (pitch)
/// texture header describes nothing else.
pub(super) fn kind_of(l: &Lower, ty: u32) -> Result<ImageKind, Error> {
    let plain = |t: u32| match l.tys.get(&t) {
        Some(Ty::Image { dim: DIM_2D, arrayed: false, multisampled: false, storage }) => Ok(*storage),
        Some(Ty::Image { .. }) => Err(Error::Shape("image that is not plain 2D")),
        _ => Err(Error::Shape("array of images, or another opaque type")),
    };
    match l.tys.get(&ty) {
        Some(Ty::Sampler) => Ok(ImageKind::Sampler),
        Some(Ty::SampledImage { image }) => plain(*image).map(|_| ImageKind::Combined),
        _ => plain(ty).map(|storage| if storage { ImageKind::Storage } else { ImageKind::Sampled }),
    }
}

const DIM_2D: u32 = 1;
/// Image operand bits (SPIR-V 3.14).
const LOD: u32 = 2;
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
            let Ok(Val::ImgPtr { slot }) = l.get(arg(2)?) else { return Ok(false) };
            l.vals.insert(arg(1)?, Val::Img { slot });
        }
        op::SAMPLED_IMAGE => {
            let (image, sampler) = (slot_of(l, arg(2)?)?, slot_of(l, arg(3)?)?);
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
            l.vals.insert(arg(1)?, Val::Img { slot });
        }
        op::IMAGE => {
            let slot = slot_of(l, arg(2)?)?;
            l.vals.insert(arg(1)?, Val::Img { slot });
        }
        op::IMAGE_SAMPLE_EXPLICIT_LOD => {
            let (slot, x, y) = (slot_of(l, arg(2)?)?, coord(l, arg(3)?, 0)?, coord(l, arg(3)?, 1)?);
            let o = Operands::parse(l, &a[4..])?;
            if o.offset.is_some() {
                return Err(Error::Shape("sampling with an offset"));
            }
            let lod = o.lod.ok_or(Error::Shape("sampling without an explicit level"))?;
            texture(l, a, slot, x, y, Some(lod), TexOp::Sample, TexOp::SampleLod)?;
        }
        op::IMAGE_FETCH => {
            let (slot, mut x, mut y) = (slot_of(l, arg(2)?)?, coord(l, arg(3)?, 0)?, coord(l, arg(3)?, 1)?);
            let o = Operands::parse(l, &a[4..])?;
            if let Some((dx, dy)) = o.offset {
                x = add(l, x, dx)?;
                y = add(l, y, dy)?;
            }
            texture(l, a, slot, x, y, o.lod, TexOp::Fetch, TexOp::FetchLod)?;
        }
        op::IMAGE_GATHER => {
            let (slot, x, y) = (slot_of(l, arg(2)?)?, coord(l, arg(3)?, 0)?, coord(l, arg(3)?, 1)?);
            let comp = match l.get(arg(4)?)? {
                Val::K(k @ 0..=3) => k as u8,
                _ => return Err(Error::Shape("gather component is not a constant 0..3")),
            };
            let o = Operands::parse(l, &a[5..])?;
            if o.offset.is_some() || o.lod.is_some() {
                return Err(Error::Shape("gather with an offset or a level"));
            }
            texture(l, a, slot, x, y, None, TexOp::Gather(comp), TexOp::Gather(comp))?;
        }
        op::IMAGE_READ => {
            let (slot, x, y) = (slot_of(l, arg(2)?)?, coord(l, arg(3)?, 0)?, coord(l, arg(3)?, 1)?);
            Operands::parse(l, &a[4..])?;
            let addr = pair(l, x, y)?;
            let d = l.val(4);
            l.emit(OpR::Suld { d: (d, 0), addr, cb: handle(slot) });
            result(l, a, [(d, 0), (d, 1), (d, 2), (d, 3)])?;
        }
        op::IMAGE_WRITE => {
            let (slot, x, y) = (slot_of(l, arg(0)?)?, coord(l, arg(1)?, 0)?, coord(l, arg(1)?, 1)?);
            Operands::parse(l, &a[3..])?;
            let texel = l.get(arg(2)?)?;
            let n = if let Val::Vec { n, .. } = texel { n as usize } else { 1 };
            let addr = pair(l, x, y)?;
            let d = l.val(4);
            for k in 0..4 {
                let v = if k < n { Lower::comp(texel, k) } else { Val::K(0) };
                let s = l.src(v)?;
                l.emit(OpR::Mov { d: (d, k as u8), s });
            }
            l.emit(OpR::Sust { addr, data: (d, 0), cb: handle(slot) });
        }
        op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_SIZE_LOD => {
            let slot = slot_of(l, arg(2)?)?;
            let lod = if opc == op::IMAGE_QUERY_SIZE_LOD { l.get(arg(3)?)? } else { Val::K(0) };
            let lod = solid(l, lod)?;
            let mut r = [VRZ; 4];
            for (comp, x) in r.iter_mut().enumerate().take(2) {
                *x = (l.val(1), 0);
                l.emit(OpR::Txq { d: *x, lod, cb: handle(slot), comp: comp as u8 });
            }
            l.vals.insert(arg(1)?, Val::Vec { n: 2, r });
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn slot_of(l: &Lower, id: u32) -> Result<u32, Error> {
    match l.get(id)? {
        Val::Img { slot } => Ok(slot),
        _ => Err(Error::Shape("image operand is not an image")),
    }
}

/// One coordinate of a vec2 or ivec2.
fn coord(l: &mut Lower, id: u32, k: usize) -> Result<Val, Error> {
    match l.get(id)? {
        v @ Val::Vec { n, .. } if (n as usize) > k => Ok(Lower::comp(v, k)),
        _ => Err(Error::Shape("image coordinate")),
    }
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

/// Two values in neighbouring registers.
fn pair(l: &mut Lower, x: Val, y: Val) -> Result<VReg, Error> {
    let (sx, sy) = (l.src(x)?, l.src(y)?);
    let p = l.val(2);
    l.emit(OpR::Mov { d: (p, 0), s: sx });
    l.emit(OpR::Mov { d: (p, 1), s: sy });
    Ok((p, 0))
}

/// One texture instruction: `base` for level 0 (or no level), `level` for another.
fn texture(l: &mut Lower, a: &[u32], slot: u32, x: Val, y: Val, lod: Option<Val>, base: TexOp, level: TexOp) -> Result<(), Error> {
    let (op, ra, rb) = match lod {
        // Level 0 has the same bits as an integer and as a float.
        None | Some(Val::K(0)) => (base, solid(l, x)?, solid(l, y)?),
        Some(lod) => {
            let a = pair(l, x, y)?;
            (level, a, solid(l, lod)?)
        }
    };
    let (d, d2) = (l.val(2), l.val(2));
    l.emit(OpR::Tex { d: (d, 0), d2: (d2, 0), a: ra, b: rb, cb: handle(slot), op });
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
    offset: Option<(u32, u32)>,
}

impl Operands {
    /// The optional image operands: a mask, then its operands in bit order.
    fn parse(l: &Lower, a: &[u32]) -> Result<Operands, Error> {
        let mut o = Operands::default();
        let Some((&mask, mut rest)) = a.split_first() else { return Ok(o) };
        if mask & !(LOD | CONST_OFFSET | FLAGS | SCOPED) != 0 {
            return Err(Error::Shape("image operand (bias, gradient, run-time offset or sample)"));
        }
        let mut next = || {
            let (&id, r) = rest.split_first().ok_or(Error::Truncated)?;
            rest = r;
            Ok::<u32, Error>(id)
        };
        if mask & LOD != 0 {
            o.lod = Some(l.get(next()?)?);
        }
        if mask & CONST_OFFSET != 0 {
            let id = next()?;
            let c = l.cconsts.get(&id).ok_or(Error::Shape("image offset is not a constant"))?;
            let k = |n: usize| c.get(n).and_then(|c| l.consts.get(c)).copied().ok_or(Error::Shape("image offset is not a constant"));
            o.offset = Some((k(0)?, k(1)?));
        }
        Ok(o)
    }
}
