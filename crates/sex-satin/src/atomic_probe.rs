// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Test only: which forms of an image atomic the RTX takes. One small shader does one
//! compare-and-swap on a texel; each variant rewrites that instruction's fields.

use alloc::vec;

use sex_bobbin::sm86::TexDim;

use crate::device::{Bound, Device, Error, Queue};
use crate::image::Format;
use crate::tiled::{Shape, View};

pub struct Variant {
    pub name: &'static str,
    /// Low 12 bits of the instruction.
    pub op: u32,
    pub dim: TexDim,
    pub atom: u32,
    pub ty: u32,
    pub order: u32,
}

const fn v(name: &'static str, op: u32, dim: TexDim, atom: u32, ty: u32, order: u32) -> Variant {
    Variant { name, op, dim, atom, ty, order }
}

const ATOM: u32 = 0x394;
const CAS: u32 = 0x396;
const GPU: u32 = 7;
const SYS: u32 = 10;
/// ptxas' `sured`: no result, the handle from the constant buffer.
const RED_CB: u32 = 0x59f;
/// NAK's for a result nobody reads.
const RED: u32 = 0x3a0;

pub const VARIANTS: [Variant; 14] = [
    v("cas_2d_array", CAS, TexDim::D2Array, 0, 0, GPU),
    v("add_2d_array", ATOM, TexDim::D2Array, 0, 0, GPU),
    v("add_2d", ATOM, TexDim::D2, 0, 0, GPU),
    v("add_2d_sys", ATOM, TexDim::D2, 0, 0, SYS),
    v("add_2d_weak", ATOM, TexDim::D2, 0, 0, 0),
    v("red_cb_2d_sys", RED_CB, TexDim::D2, 0, 0, SYS),
    v("red_2d", RED, TexDim::D2, 0, 0, GPU),
    v("exch_2d", ATOM, TexDim::D2, 8, 0, GPU),
    v("or_2d", ATOM, TexDim::D2, 6, 0, GPU),
    v("min_s32_2d", ATOM, TexDim::D2, 1, 1, GPU),
    v("add_1d", ATOM, TexDim::D1, 0, 0, GPU),
    v("add_1d_array", ATOM, TexDim::D1Array, 0, 0, GPU),
    v("add_3d", ATOM, TexDim::D3, 0, 0, GPU),
    v("cas_2d", CAS, TexDim::D2, 0, 0, GPU),
];

impl Variant {
    /// The texel starts at 6, the instruction's operands are 5 and 9.
    fn texel(&self) -> u32 {
        match (self.op, self.atom) {
            (CAS, _) => 6,
            (_, 0) => 11,
            (_, 8) => 5,
            (_, 6) => 7,
            _ => 5,
        }
    }

    /// `got` = the old value, the word stored after it, the texel.
    pub fn right(&self, got: [u32; 3]) -> bool {
        let silent = matches!(self.op, RED | RED_CB);
        (silent || got[0] == 6) && got[1] == 77 && got[2] == self.texel()
    }

    fn patch(&self, w: u128) -> u128 {
        let mut w = w;
        let mut set = |at: u32, bits: u32, v: u32| w = w & !(((1u128 << bits) - 1) << at) | (v as u128) << at;
        set(0, 12, self.op);
        set(61, 3, match self.dim {
            TexDim::D1 => 0,
            TexDim::D1Array => 2,
            TexDim::D2 => 3,
            TexDim::D3 => 5,
            _ => 4,
        });
        set(73, 3, self.ty);
        set(77, 4, self.order);
        match self.op {
            CAS => {}
            ATOM => set(87, 4, self.atom),
            RED => {
                set(16, 8, 0xff);
                set(87, 3, self.atom);
                set(110, 3, 7);
            }
            // As ptxas writes it: no result, no fault predicate.
            _ => {
                set(16, 8, 0);
                set(40, 21, 0);
                // Binding 1's handle, in words.
                set(40, 14, (sex_bobbin::abi::BUFFERS as u32 + 8) / 4);
                set(64, 8, 0);
                set(81, 3, 0);
                set(87, 3, self.atom);
                set(110, 3, 7);
            }
        }
        w
    }
}

pub fn run<Q: Queue>(dev: &mut Device<Q>, v: &Variant) -> Result<[u32; 3], Error> {
    let mut kernel = sex_bobbin::compile(&sex_bobbin::samples::atomic_probe()).map_err(|_| Error::Compile)?;
    for i in kernel.images.iter_mut() {
        i.dim = v.dim;
    }
    for b in kernel.bytes.chunks_exact_mut(16) {
        let w = u128::from_le_bytes(b.try_into().unwrap_or_default());
        if w & 0xfff == CAS as u128 {
            b.copy_from_slice(&v.patch(w).to_le_bytes());
        }
    }
    let pipeline = dev.pipeline_from(kernel)?;
    let format = Format::from_vk(98).ok_or(Error::Bindings)?;
    let s = Shape { dim: v.dim, width: 4, height: if matches!(v.dim, TexDim::D1 | TexDim::D1Array) { 1 } else { 4 }, depth: if v.dim == TexDim::D3 { 4 } else { 1 }, layers: 1, levels: 1, format };
    let image = dev.create_texture(s)?;
    let bytes = s.width as usize * s.height as usize * s.depth as usize * 4;
    let mut texels = vec![0u8; bytes];
    texels[0] = 6;
    dev.write_level(&image, 0, 0, &texels)?;
    let view = dev.create_view(&image, &View { dim: v.dim, ..s.whole() })?;
    let out = dev.create_buffer(16)?;
    let mut c = dev.commands();
    c.dispatch_bound(dev, &pipeline, &[&[Bound::Buffer(&out), Bound::Image(&view)]], &[], [1, 1, 1])?;
    dev.submit(c)?;
    let mut got = [0u32; 2];
    dev.read(&out, 0, &mut got)?;
    dev.read_level(&image, 0, 0, &mut texels)?;
    Ok([got[0], got[1], u32::from_le_bytes([texels[0], texels[1], texels[2], texels[3]])])
}

/// The variant's instruction, to look at.
pub fn word(v: &Variant) -> u128 {
    let kernel = sex_bobbin::compile(&sex_bobbin::samples::atomic_probe()).unwrap();
    kernel.bytes.chunks_exact(16).map(|b| u128::from_le_bytes(b.try_into().unwrap())).find(|w| w & 0xfff == CAS as u128).map(|w| v.patch(w)).unwrap()
}

/// Parts of `texture_atomics.comp`, whose forms all pass alone while the whole faults.
/// Every atomic but compare-and-swap becomes an unsigned ADD, except the kinds kept.
pub struct Step {
    pub name: &'static str,
    /// (operation, signed) that stay as they are; `None` keeps all.
    pub keep: Option<&'static [(u32, u32)]>,
    pub passes: &'static [u32],
    pub groups: u32,
    /// The signed image gets the unsigned format.
    pub plain_format: bool,
}

const fn step(name: &'static str, keep: Option<&'static [(u32, u32)]>, passes: &'static [u32]) -> Step {
    Step { name, keep, passes, groups: 32, plain_format: false }
}

pub const STEPS: [Step; 14] = [
    step("all_add", Some(&[]), &[0, 1]),
    step("all_add_pass0", Some(&[]), &[0]),
    step("all_add_pass1", Some(&[]), &[1]),
    step("real_pass0", None, &[0]),
    step("real_pass1", None, &[1]),
    step("and", Some(&[(5, 0)]), &[0, 1]),
    step("xor", Some(&[(7, 0)]), &[0, 1]),
    step("or", Some(&[(6, 0)]), &[0, 1]),
    step("max_u32", Some(&[(2, 0)]), &[0, 1]),
    step("min_u32", Some(&[(1, 0)]), &[0, 1]),
    step("minmax_s32", Some(&[(1, 1), (2, 1)]), &[0, 1]),
    step("exch", Some(&[(8, 0)]), &[0, 1]),
    Step { plain_format: true, ..step("real_uint_format", None, &[0, 1]) },
    Step { groups: 1, ..step("real_one_group", None, &[0, 1]) },
];

/// Runs one step: that the GPU finished is the answer.
pub fn run_step<Q: Queue>(dev: &mut Device<Q>, s: &Step) -> Result<(), Error> {
    let mut kernel = sex_bobbin::compile(&sex_bobbin::samples::texture_atomics()).map_err(|_| Error::Compile)?;
    for b in kernel.bytes.chunks_exact_mut(16) {
        let w = u128::from_le_bytes(b.try_into().unwrap_or_default());
        let what = ((w >> 87) as u32 & 15, (w >> 73) as u32 & 7);
        if w & 0xfff == ATOM as u128 && s.keep.is_some_and(|k| !k.contains(&what)) {
            b.copy_from_slice(&(w & !(15 << 87) & !(7 << 73)).to_le_bytes());
        }
    }
    let shape = |dim, [width, height, depth]: [u32; 3], layers, vk| Format::from_vk(vk).map(|format| Shape { dim, width, height, depth, layers, levels: 1, format });
    let solid = if s.plain_format { 98 } else { 99 };
    let shapes = [
        shape(TexDim::D2, [16, 8, 1], 1, 98),
        shape(TexDim::D3, [4, 4, 4], 1, solid),
        shape(TexDim::D2Array, [32, 32, 1], 2, 98),
        shape(TexDim::D1, [8, 1, 1], 1, 98),
        shape(TexDim::Cube, [4, 4, 1], 6, 98),
        shape(TexDim::D1Array, [8, 1, 1], 2, 98),
    ];
    let pipeline = dev.pipeline_from(kernel)?;
    let mut views = alloc::vec::Vec::new();
    for s in shapes {
        let s = s.ok_or(Error::Bindings)?;
        let image = dev.create_texture(s)?;
        let dim = if s.dim.cube() { TexDim::D2Array } else { s.dim };
        views.push(dev.create_view(&image, &View { dim, ..s.whole() })?);
    }
    // Tickets go up to a thread each, or higher when other atomics became ADD.
    let out = dev.create_buffer(1 << 20)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(views.iter().map(Bound::Image));
    let mut c = dev.commands();
    for &pass in s.passes {
        c.dispatch_bound(dev, &pipeline, &[&set], &[pass], [s.groups, 1, 1])?;
    }
    dev.submit(c)
}
