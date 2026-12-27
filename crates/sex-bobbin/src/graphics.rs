// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Vertex and fragment shaders for Ampere's 3D engine: how a shader's inputs and outputs
//! reach the pipeline, and the shader program header in front of its code. Attribute
//! addresses, header fields and the instructions follow Mesa's NAK (`nak_private.h`,
//! `sph.rs`, `sm70_encode.rs`; MIT).
//!
//! Inputs are read once, at the top, into registers; outputs are ordinary variables until
//! the shader ends. Vertex shaders fetch their own vertices from buffers, so the only
//! inputs they have are the vertex and instance index.

use alloc::vec::Vec;

use crate::sm86::OpR;
use crate::spirv::{builtin, Error};

/// Words of a header in front of a graphics shader's code.
pub const HEADER_WORDS: usize = 32;

const POINT_SIZE: u16 = 0x6c;
const POSITION: u16 = 0x70;
/// What a fragment shader reads as the position's w: 1/w.
pub(crate) const OVER_W: u16 = POSITION + 12;
const GENERIC: u16 = 0x80;
const CLIP_DISTANCE: u16 = 0x2c0;
const INSTANCE_ID: u16 = 0x2f8;
const VERTEX_ID: u16 = 0x2fc;
const FRONT_FACE: u16 = 0x3fc;
/// `location` goes up to this.
const LOCATIONS: u32 = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Compute,
    Vertex,
    Fragment,
}

impl Stage {
    pub(crate) fn of(model: u32) -> Option<Stage> {
        match model {
            0 => Some(Stage::Vertex),
            4 => Some(Stage::Fragment),
            crate::spirv::EXEC_MODEL_GL_COMPUTE => Some(Stage::Compute),
            _ => None,
        }
    }
}

/// How the rasterizer spreads an input over a triangle; the header's 2-bit codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    Constant = 1,
    Perspective = 2,
    Screen = 3,
}

/// What a shader reads from and writes to the fixed pipeline, by attribute word
/// (address / 4).
#[derive(Clone, Debug, Default)]
pub struct Io {
    pub inputs: Vec<(u16, Spread)>,
    pub outputs: Vec<u16>,
    /// Fragment shaders: which locations a color goes out to, a bit each. They leave in
    /// R0..R3, R4..R7 and so on, whatever their locations; a depth comes after them.
    pub colors: u8,
    pub depth: bool,
    pub discards: bool,
}

/// Where a variable lives in attribute space: its first word's address, if it has one.
pub(crate) fn address(stage: Stage, output: bool, kind: Option<u32>, location: Option<u32>, component: u32) -> Result<u16, Error> {
    match (stage, output, kind) {
        (Stage::Vertex, false, Some(builtin::VERTEX_INDEX)) => Ok(VERTEX_ID),
        (Stage::Vertex, false, Some(builtin::INSTANCE_INDEX)) => Ok(INSTANCE_ID),
        (Stage::Vertex, true, Some(builtin::POSITION)) | (Stage::Fragment, false, Some(builtin::FRAG_COORD)) => Ok(POSITION),
        (Stage::Vertex, true, Some(builtin::POINT_SIZE)) => Ok(POINT_SIZE),
        (Stage::Vertex, true, Some(builtin::CLIP_DISTANCE)) => Ok(CLIP_DISTANCE),
        (Stage::Fragment, false, Some(builtin::FRONT_FACING)) => Ok(FRONT_FACE),
        (Stage::Vertex, false, None) => Err(Error::Shape("vertex attribute (read the vertices from a buffer)")),
        (_, _, None) => match location {
            Some(l) if l < LOCATIONS && component < 4 => Ok(GENERIC + 16 * l as u16 + 4 * component as u16),
            _ => Err(Error::Shape("input or output without a location below 32")),
        },
        _ => Err(Error::Shape("built-in of a graphics shader")),
    }
}

/// Is `addr` one that `location` names?
pub(crate) fn is_generic(addr: u16) -> bool {
    (GENERIC..GENERIC + 16 * LOCATIONS as u16).contains(&addr)
}

/// The instruction that reads one word of a stage's input.
pub(crate) fn read<R>(stage: Stage, d: R, addr: u16, spread: Spread) -> OpR<R> {
    match stage {
        Stage::Vertex => OpR::Ald { d, addr },
        _ => OpR::Ipa { d, addr, constant: spread == Spread::Constant },
    }
}

/// The header (version 4, for sm_75 and later), from what the shader turned out to use.
pub fn header(stage: Stage, io: &Io, local_bytes: u32, loads: bool, stores: bool) -> [u32; HEADER_WORDS] {
    let mut h = [0u32; HEADER_WORDS];
    let mut set = |at: usize, bits: usize, v: u32| {
        debug_assert!(at % 32 + bits <= 32 && (bits == 32 || v < 1 << bits));
        h[at / 32] |= v << (at % 32);
    };
    let fragment = stage == Stage::Fragment;
    set(0, 5, if fragment { 2 } else { 1 });
    set(5, 5, 4);
    set(10, 4, if fragment { 5 } else { 1 });
    // MRT_ENABLE: every color has its own target.
    set(14, 1, fragment as u32);
    set(15, 1, io.discards as u32);
    set(16, 1, stores as u32);
    set(17, 4, 1);
    set(26, 1, loads as u32);
    set(32, 24, local_bytes.next_multiple_of(16));
    for &(addr, spread) in &io.inputs {
        let w = (addr / 4) as usize;
        match addr {
            0..0x80 => set(160 + w, 1, 1),
            GENERIC..0x280 if fragment => set(192 + 2 * (w - 32), 2, spread as u32),
            GENERIC..0x280 => set(192 + (w - 32), 1, 1),
            0x2c0..0x300 => set((if fragment { 464 } else { 336 }) + (w - 0xb0), 1, 1),
            // FRONT_FACE has no bit.
            _ => {}
        }
    }
    if fragment {
        // The position's w, read or not: without it every triangle is refused with
        // "Shader Program Header 11 Error" (x17 v628).
        set(191, 1, 1);
        for at in (0..8).filter(|at| io.colors >> at & 1 == 1) {
            set(576 + 4 * at, 4, 0xf);
        }
        set(609, 1, io.depth as u32);
        return h;
    }
    let (mut first, mut last) = (0xff, 0);
    for &addr in &io.outputs {
        let w = (addr / 4) as usize;
        match addr {
            0..0x80 => set(400 + w, 1, 1),
            GENERIC..0x280 => set(432 + (w - 32), 1, 1),
            0x2c0..0x300 => set(576 + (w - 0xb0), 1, 1),
            _ => {}
        }
        (first, last) = (first.min(w as u32), last.max(w as u32));
    }
    // STORE_REQ_START and _END.
    set(140, 8, first);
    set(152, 8, last);
    h
}
