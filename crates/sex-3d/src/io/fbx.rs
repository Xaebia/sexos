// SPDX-License-Identifier: GPL-3.0-only
//! Autodesk FBX (7.x), binary and ASCII.
//!
//! Import reads the `Objects`/`Connections` graph:
//! - `Model` nodes (Mesh, Null, Camera, Light, LimbNode) with the full FBX
//!   transform (`Lcl` TRS, rotation order, pre/post rotation, pivots and
//!   offsets; geometric transforms are baked into the mesh) and their parent
//!   links;
//! - `Geometry` meshes: n-gons, `LayerElementUV`, `LayerElementMaterial`,
//!   `LayerElementSmoothing` (by polygon or by edge) and, without a smoothing
//!   layer, smooth/flat shading guessed from `LayerElementNormal`, plus
//!   `LayerElementColor` as a corner colour attribute;
//! - `Material` (Phong/Lambert properties mapped to Principled the way
//!   Blender does) and diffuse `Texture`s, embedded (`Video` `Content`) or
//!   fetched through the resolver;
//! - camera and light `NodeAttribute`s;
//! - `Skin` deformers: `LimbNode`s become one armature per skeleton, clusters
//!   become vertex groups and an Armature modifier.
//!
//! `GlobalSettings` axes and `UnitScaleFactor` are honoured: the file is
//! converted to the scene's Z-up metres by conjugating every local matrix
//! (so objects keep plain rotations and unit scale) and transforming the
//! geometry. FBX cameras look down their +X (up +Y) and lights shine down
//! their -Y; scene cameras and lights use -Z, so those nodes get a fixed turn.
//!
//! Export writes binary FBX 7.4, Y-up in metres (`UnitScaleFactor` 100) like
//! Blender's exporter with its default axes: meshes after their modifier
//! stack (except Armature), materials, embedded PNG textures, cameras,
//! lights, armatures as `LimbNode` skeletons and skinned meshes as `Skin`
//! clusters with a bind pose. Animation is not read or written yet.
pub mod tree;

use super::{decode_image, encode_png, Format, IoError, Resolver};
use crate::armature::{mat3_vec_to_roll, Armature, Bone, PoseBone};
use crate::math::{EulerOrder, Mat3, Mat4, Quat, Vec2, Vec3};
use crate::mesh::{AttrDomain, ColorAttribute, Face, Mesh};
use crate::modifiers::Modifier;
use crate::scene::{Camera, Light, LightKind, Material, Object, ObjectData, ParentType, Scene, Transform};
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write as _};
use tree::object_name;

const F: Format = Format::Fbx;

/// Security caps matching `tree.rs`.
const MAX_ARRAY: usize = 16_000_000;
const MAX_ARRAY_BYTES: usize = 128 << 20;
const MAX_TOTAL_ARRAY_BYTES: usize = 256 << 20;
const COMPRESS_MIN: usize = 128;

const FOOT_ID: [u8; 16] = [0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e];
const FOOT_MAGIC: [u8; 16] = [0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b];

fn perr(m: impl Into<String>) -> IoError {
    IoError::Parse { format: F, line: None, message: m.into() }
}

// ---------------------------------------------------------------- fast hashing

#[derive(Default, Clone, Copy)]
struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let mut tail = 0u64;
        for &b in chunks.remainder() {
            tail = (tail << 8) | b as u64;
        }
        self.add(tail ^ ((bytes.len() as u64) << 56));
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

// ---------------------------------------------------------------- borrowed FBX tree

#[derive(Clone, Copy)]
struct BinArr<'a> {
    ty: u8,
    len: usize,
    enc: u32,
    raw: &'a [u8],
}

enum FProp<'a> {
    Bool(bool),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Str(Cow<'a, str>),
    Raw(&'a [u8]),
    BinArr(BinArr<'a>),
    ArrI64(Vec<i64>),
    ArrF64(Vec<f64>),
}

impl<'a> FProp<'a> {
    #[inline]
    fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            FProp::Bool(b) => b as i32 as f64,
            FProp::I16(v) => v as f64,
            FProp::I32(v) => v as f64,
            FProp::I64(v) => v as f64,
            FProp::F32(v) => v as f64,
            FProp::F64(v) => v,
            _ => return None,
        })
    }
    #[inline]
    fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            FProp::Bool(b) => b as i64,
            FProp::I16(v) => v as i64,
            FProp::I32(v) => v as i64,
            FProp::I64(v) => v,
            FProp::F32(v) => v as i64,
            FProp::F64(v) => v as i64,
            _ => return None,
        })
    }
    #[inline]
    fn as_str(&self) -> Option<&str> {
        match self {
            FProp::Str(s) => Some(s.as_ref()),
            _ => None,
        }
    }
}

#[derive(Default)]
struct FNode<'a> {
    name: Cow<'a, str>,
    props: Vec<FProp<'a>>,
    children: Vec<FNode<'a>>,
}

impl<'a> FNode<'a> {
    #[inline]
    fn child(&self, name: &str) -> Option<&FNode<'a>> {
        self.children.iter().find(|c| c.name == name)
    }
    #[inline]
    fn children_named<'b>(&'b self, name: &'b str) -> impl Iterator<Item = &'b FNode<'a>> + 'b {
        self.children.iter().filter(move |c| c.name == name)
    }
    #[inline]
    fn prop(&self, i: usize) -> Option<&FProp<'a>> {
        self.props.get(i)
    }
    #[inline]
    fn str(&self, i: usize) -> Option<&str> {
        self.props.get(i).and_then(FProp::as_str)
    }
    #[inline]
    fn i64(&self, i: usize) -> Option<i64> {
        self.props.get(i).and_then(FProp::as_i64)
    }
    #[inline]
    fn child_prop(&self, name: &str) -> Option<&FProp<'a>> {
        self.child(name)?.props.first()
    }
    #[inline]
    fn child_str(&self, name: &str) -> Option<&str> {
        self.child(name)?.str(0)
    }
}

struct FDoc<'a> {
    version: u32,
    nodes: Vec<FNode<'a>>,
}

impl<'a> FDoc<'a> {
    #[inline]
    fn get(&self, name: &str) -> Option<&FNode<'a>> {
        self.nodes.iter().find(|n| n.name == name)
    }
}

#[inline]
fn bytes_to_cow(b: &[u8]) -> Cow<'_, str> {
    match std::str::from_utf8(b) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => String::from_utf8_lossy(b),
    }
}

fn parse_fast(bytes: &[u8]) -> Result<FDoc<'_>, String> {
    if bytes.starts_with(tree::BINARY_MAGIC) {
        parse_binary_fast(bytes)
    } else {
        parse_ascii_fast(bytes)
    }
}

struct BinParser<'a> {
    b: &'a [u8],
    pos: usize,
    wide: bool,
    array_bytes_budget: usize,
}

impl<'a> BinParser<'a> {
    #[inline]
    fn take(&mut self, n: usize, limit: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= limit).ok_or_else(|| format!("truncated at byte {}", self.pos))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    #[inline]
    fn u8(&mut self, limit: usize) -> Result<u8, String> {
        Ok(self.take(1, limit)?[0])
    }
    #[inline]
    fn u32(&mut self, limit: usize) -> Result<u32, String> {
        let s = self.take(4, limit)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    #[inline]
    fn u64(&mut self, limit: usize) -> Result<u64, String> {
        let s = self.take(8, limit)?;
        Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }
    #[inline]
    fn off(&mut self, limit: usize) -> Result<u64, String> {
        if self.wide {
            self.u64(limit)
        } else {
            self.u32(limit).map(u64::from)
        }
    }

    fn node(&mut self, depth: usize, limit: usize) -> Result<Option<FNode<'a>>, String> {
        if depth > 64 {
            return Err("nodes nested too deeply".into());
        }
        let start = self.pos;
        let end = self.off(limit)?;
        let nprops = self.off(limit)?;
        let _plen = self.off(limit)?;
        let nlen = self.u8(limit)? as usize;
        if end == 0 && nprops == 0 && nlen == 0 {
            return Ok(None);
        }
        let name = bytes_to_cow(self.take(nlen, limit)?);
        let end = usize::try_from(end).map_err(|_| "bad node offset")?;
        if end < self.pos || end > limit {
            return Err(format!("node at byte {start} has invalid end offset {end}"));
        }
        if nprops > ((end - self.pos) / 2) as u64 {
            return Err(format!("node {name}: too many properties"));
        }
        let mut props = Vec::with_capacity((nprops as usize).min(4096));
        for _ in 0..nprops {
            props.push(self.prop(end)?);
        }
        let mut children = Vec::new();
        while self.pos < end {
            match self.node(depth + 1, end)? {
                Some(c) => children.push(c),
                None => break,
            }
        }
        if self.pos > end {
            return Err(format!("node {name}: payload overruns end offset {end}"));
        }
        self.pos = end;
        Ok(Some(FNode { name, props, children }))
    }

    fn prop(&mut self, limit: usize) -> Result<FProp<'a>, String> {
        let t = self.u8(limit)?;
        Ok(match t {
            b'C' => FProp::Bool(self.u8(limit)? != 0),
            b'Y' => {
                let s = self.take(2, limit)?;
                FProp::I16(i16::from_le_bytes([s[0], s[1]]))
            }
            b'I' => FProp::I32(self.u32(limit)? as i32),
            b'L' => FProp::I64(self.u64(limit)? as i64),
            b'F' => FProp::F32(f32::from_bits(self.u32(limit)?)),
            b'D' => FProp::F64(f64::from_bits(self.u64(limit)?)),
            b'S' => {
                let n = self.u32(limit)? as usize;
                FProp::Str(bytes_to_cow(self.take(n, limit)?))
            }
            b'R' => {
                let n = self.u32(limit)? as usize;
                FProp::Raw(self.take(n, limit)?)
            }
            b'b' | b'c' | b'i' | b'l' | b'f' | b'd' => {
                let len = self.u32(limit)? as usize;
                let enc = self.u32(limit)?;
                let clen = self.u32(limit)? as usize;
                let elem = match t {
                    b'b' | b'c' => 1,
                    b'i' | b'f' => 4,
                    _ => 8,
                };
                if len > MAX_ARRAY {
                    return Err(format!("array of {len} elements is too large"));
                }
                let expected = len.checked_mul(elem).ok_or_else(|| format!("array of {len} elements overflows size"))?;
                if expected > MAX_ARRAY_BYTES {
                    return Err(format!("array of {expected} bytes exceeds limit ({MAX_ARRAY_BYTES})"));
                }
                let raw = self.take(clen, limit)?;
                match enc {
                    0 => {
                        if raw.len() != expected {
                            return Err(format!("array holds {} bytes, expected {expected}", raw.len()));
                        }
                        if expected > self.array_bytes_budget {
                            return Err(format!("array data exceeds total document limit ({MAX_TOTAL_ARRAY_BYTES} bytes)"));
                        }
                        self.array_bytes_budget -= expected;
                    }
                    1 => {
                        if expected > self.array_bytes_budget {
                            return Err(format!("array data exceeds total document limit ({MAX_TOTAL_ARRAY_BYTES} bytes)"));
                        }
                        self.array_bytes_budget -= expected;
                    }
                    e => return Err(format!("unknown array encoding {e}")),
                }
                FProp::BinArr(BinArr { ty: t, len, enc, raw })
            }
            t => return Err(format!("unknown property type {:?} at byte {}", t as char, self.pos - 1)),
        })
    }
}

fn parse_binary_fast(bytes: &[u8]) -> Result<FDoc<'_>, String> {
    if bytes.len() < 27 {
        return Err("file too short".into());
    }
    let version = u32::from_le_bytes([bytes[23], bytes[24], bytes[25], bytes[26]]);
    let mut r = BinParser { b: bytes, pos: 27, wide: version >= 7500, array_bytes_budget: MAX_TOTAL_ARRAY_BYTES };
    let mut nodes = Vec::new();
    while r.pos < bytes.len() {
        match r.node(0, bytes.len())? {
            Some(n) => nodes.push(n),
            None => break,
        }
    }
    Ok(FDoc { version, nodes })
}

// ---------------------------------------------------------------- streaming binary array decoders

#[inline]
fn arr_elem_size(ty: u8) -> usize {
    match ty {
        b'b' | b'c' => 1,
        b'i' | b'f' => 4,
        _ => 8,
    }
}

/// Stream raw or zlib-compressed binary FBX array bytes in exact `group_bytes`
/// chunks (for `group_bytes <= 32`), enforcing exact decompressed byte count.
fn stream_bin_arr<F>(arr: BinArr<'_>, group_bytes: usize, mut on_group: F) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let elem = arr_elem_size(arr.ty);
    let expected = arr.len.checked_mul(elem).ok_or_else(|| format!("array of {} elements overflows size", arr.len))?;
    if arr.enc == 0 {
        if arr.raw.len() != expected {
            return Err(format!("array holds {} bytes, expected {expected}", arr.raw.len()));
        }
        for c in arr.raw.chunks_exact(group_bytes) {
            on_group(c)?;
        }
        return Ok(());
    }
    let mut dec = flate2::read::ZlibDecoder::new(arr.raw);
    let mut buf = [0u8; 32768];
    let mut carry = [0u8; 32];
    let mut carry_len = 0usize;
    let mut total_read = 0usize;
    loop {
        let n = dec.read(&mut buf).map_err(|e| format!("bad compressed array: {e}"))?;
        if n == 0 {
            break;
        }
        total_read = total_read.checked_add(n).ok_or("compressed array size overflow")?;
        if total_read > expected {
            return Err(format!("array holds more than expected {expected} bytes"));
        }
        let mut slice = &buf[..n];
        if carry_len > 0 {
            let need = group_bytes - carry_len;
            if slice.len() < need {
                carry[carry_len..carry_len + slice.len()].copy_from_slice(slice);
                carry_len += slice.len();
                continue;
            }
            carry[carry_len..group_bytes].copy_from_slice(&slice[..need]);
            on_group(&carry[..group_bytes])?;
            carry_len = 0;
            slice = &slice[need..];
        }
        let chunks = slice.chunks_exact(group_bytes);
        let rem = chunks.remainder();
        for c in chunks {
            on_group(c)?;
        }
        if !rem.is_empty() {
            carry[..rem.len()].copy_from_slice(rem);
            carry_len = rem.len();
        }
    }
    if total_read != expected {
        return Err(format!("array holds {total_read} bytes, expected {expected}"));
    }
    Ok(())
}

#[inline]
fn init_arr_cap(arr: BinArr<'_>, group_elems: usize) -> usize {
    let elem = arr_elem_size(arr.ty);
    let items = arr.len / group_elems.max(1);
    if arr.enc == 0 {
        items
    } else {
        items.min(arr.raw.len().saturating_mul(8) / (elem * group_elems).max(1)).min(65_536)
    }
}

fn decode_vertices(prop: &FProp<'_>) -> Result<Vec<Vec3>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 3));
            match arr.ty {
                b'd' => stream_bin_arr(*arr, 24, |c| {
                    let x = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    let y = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]) as f32;
                    let z = f64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]) as f32;
                    out.push(Vec3::new(x, y, z));
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 12, |c| {
                    let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let y = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    let z = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
                    out.push(Vec3::new(x, y, z));
                    Ok(())
                })
                .map_err(perr)?,
                b'i' => stream_bin_arr(*arr, 12, |c| {
                    let x = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32;
                    let y = i32::from_le_bytes([c[4], c[5], c[6], c[7]]) as f32;
                    let z = i32::from_le_bytes([c[8], c[9], c[10], c[11]]) as f32;
                    out.push(Vec3::new(x, y, z));
                    Ok(())
                })
                .map_err(perr)?,
                b'l' => stream_bin_arr(*arr, 24, |c| {
                    let x = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    let y = i64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]) as f32;
                    let z = i64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]) as f32;
                    out.push(Vec3::new(x, y, z));
                    Ok(())
                })
                .map_err(perr)?,
                _ => stream_bin_arr(*arr, 3, |c| {
                    out.push(Vec3::new((c[0] != 0) as i32 as f32, (c[1] != 0) as i32 as f32, (c[2] != 0) as i32 as f32));
                    Ok(())
                })
                .map_err(perr)?,
            }
            Ok(out)
        }
        FProp::ArrF64(v) => Ok(v.chunks_exact(3).map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32)).collect()),
        FProp::ArrI64(v) => Ok(v.chunks_exact(3).map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32)).collect()),
        _ => Ok(Vec::new()),
    }
}

fn decode_pvi(prop: &FProp<'_>, nverts: usize, gname: &str) -> Result<(Vec<std::ops::Range<usize>>, Vec<u32>, Vec<u32>), IoError> {
    let cap = match prop {
        FProp::BinArr(arr) => init_arr_cap(*arr, 1),
        FProp::ArrI64(v) => v.len(),
        FProp::ArrF64(v) => v.len(),
        _ => 0,
    };
    let mut polys: Vec<std::ops::Range<usize>> = Vec::with_capacity(cap / 4);
    let mut corner_vert = Vec::with_capacity(cap);
    let mut corner_poly = Vec::with_capacity(cap);
    let mut start = 0usize;
    let mut idx = 0usize;

    let mut push_raw = |raw: i64| -> Result<(), String> {
        let (v, end) = if raw < 0 { (!raw, true) } else { (raw, false) };
        if v as usize >= nverts {
            return Err(format!("{gname}: polygon vertex {v} out of range"));
        }
        corner_vert.push(v as u32);
        corner_poly.push(polys.len() as u32);
        idx += 1;
        if end {
            polys.push(start..idx);
            start = idx;
        }
        Ok(())
    };

    match prop {
        FProp::BinArr(arr) => match arr.ty {
            b'i' => stream_bin_arr(*arr, 4, |c| push_raw(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)).map_err(perr)?,
            b'l' => stream_bin_arr(*arr, 8, |c| push_raw(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))).map_err(perr)?,
            b'd' => stream_bin_arr(*arr, 8, |c| push_raw(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i64)).map_err(perr)?,
            b'f' => stream_bin_arr(*arr, 4, |c| push_raw(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)).map_err(perr)?,
            _ => stream_bin_arr(*arr, 1, |c| push_raw((c[0] != 0) as i64)).map_err(perr)?,
        },
        FProp::ArrI64(v) => {
            for &raw in v {
                push_raw(raw).map_err(perr)?;
            }
        }
        FProp::ArrF64(v) => {
            for &raw in v {
                push_raw(raw as i64).map_err(perr)?;
            }
        }
        p => {
            if let Some(raw) = p.as_i64() {
                push_raw(raw).map_err(perr)?;
            }
        }
    }
    if start < corner_vert.len() {
        corner_poly.truncate(start);
        corner_vert.truncate(start);
    }
    Ok((polys, corner_vert, corner_poly))
}

fn decode_i64s(prop: &FProp<'_>) -> Result<Vec<i64>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 1));
            match arr.ty {
                b'i' => stream_bin_arr(*arr, 4, |c| {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64);
                    Ok(())
                })
                .map_err(perr)?,
                b'l' => stream_bin_arr(*arr, 8, |c| {
                    out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                    Ok(())
                })
                .map_err(perr)?,
                b'd' => stream_bin_arr(*arr, 8, |c| {
                    out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i64);
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 4, |c| {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64);
                    Ok(())
                })
                .map_err(perr)?,
                _ => stream_bin_arr(*arr, 1, |c| {
                    out.push((c[0] != 0) as i64);
                    Ok(())
                })
                .map_err(perr)?,
            }
            Ok(out)
        }
        FProp::ArrI64(v) => Ok(v.clone()),
        FProp::ArrF64(v) => Ok(v.iter().map(|&x| x as i64).collect()),
        p => Ok(p.as_i64().map_or_else(Vec::new, |v| vec![v])),
    }
}

fn decode_i32s(prop: &FProp<'_>) -> Result<Vec<i32>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 1));
            match arr.ty {
                b'i' => stream_bin_arr(*arr, 4, |c| {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    Ok(())
                })
                .map_err(perr)?,
                b'l' => stream_bin_arr(*arr, 8, |c| {
                    out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i32);
                    Ok(())
                })
                .map_err(perr)?,
                b'd' => stream_bin_arr(*arr, 8, |c| {
                    out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i32);
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 4, |c| {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32);
                    Ok(())
                })
                .map_err(perr)?,
                _ => stream_bin_arr(*arr, 1, |c| {
                    out.push((c[0] != 0) as i32);
                    Ok(())
                })
                .map_err(perr)?,
            }
            Ok(out)
        }
        FProp::ArrI64(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        FProp::ArrF64(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        p => Ok(p.as_i64().map_or_else(Vec::new, |v| vec![v as i32])),
    }
}

fn decode_f32s(prop: &FProp<'_>) -> Result<Vec<f32>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 1));
            match arr.ty {
                b'd' => stream_bin_arr(*arr, 8, |c| {
                    out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 4, |c| {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    Ok(())
                })
                .map_err(perr)?,
                b'i' => stream_bin_arr(*arr, 4, |c| {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32);
                    Ok(())
                })
                .map_err(perr)?,
                b'l' => stream_bin_arr(*arr, 8, |c| {
                    out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                    Ok(())
                })
                .map_err(perr)?,
                _ => stream_bin_arr(*arr, 1, |c| {
                    out.push((c[0] != 0) as i32 as f32);
                    Ok(())
                })
                .map_err(perr)?,
            }
            Ok(out)
        }
        FProp::ArrF64(v) => Ok(v.iter().map(|&x| x as f32).collect()),
        FProp::ArrI64(v) => Ok(v.iter().map(|&x| x as f32).collect()),
        p => Ok(p.as_f64().map_or_else(Vec::new, |v| vec![v as f32])),
    }
}

fn decode_vec2s(prop: &FProp<'_>) -> Result<Vec<Vec2>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 2));
            match arr.ty {
                b'd' => stream_bin_arr(*arr, 16, |c| {
                    let x = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    let y = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]) as f32;
                    out.push(Vec2::new(x, y));
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 8, |c| {
                    let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let y = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    out.push(Vec2::new(x, y));
                    Ok(())
                })
                .map_err(perr)?,
                _ => {
                    let fs = decode_f32s(prop)?;
                    return Ok(fs.chunks_exact(2).map(|c| Vec2::new(c[0], c[1])).collect());
                }
            }
            Ok(out)
        }
        FProp::ArrF64(v) => Ok(v.chunks_exact(2).map(|c| Vec2::new(c[0] as f32, c[1] as f32)).collect()),
        FProp::ArrI64(v) => Ok(v.chunks_exact(2).map(|c| Vec2::new(c[0] as f32, c[1] as f32)).collect()),
        _ => Ok(Vec::new()),
    }
}

fn decode_rgba(prop: &FProp<'_>) -> Result<Vec<[f32; 4]>, IoError> {
    match prop {
        FProp::BinArr(arr) => {
            let mut out = Vec::with_capacity(init_arr_cap(*arr, 4));
            match arr.ty {
                b'd' => stream_bin_arr(*arr, 32, |c| {
                    let r = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    let g = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]) as f32;
                    let b = f64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]) as f32;
                    let a = f64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]) as f32;
                    out.push([r, g, b, a]);
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 16, |c| {
                    let r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let g = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    let b = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
                    let a = f32::from_le_bytes([c[12], c[13], c[14], c[15]]);
                    out.push([r, g, b, a]);
                    Ok(())
                })
                .map_err(perr)?,
                _ => {
                    let fs = decode_f32s(prop)?;
                    return Ok(fs.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect());
                }
            }
            Ok(out)
        }
        FProp::ArrF64(v) => Ok(v.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]).collect()),
        FProp::ArrI64(v) => Ok(v.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]).collect()),
        _ => Ok(Vec::new()),
    }
}

fn decode_mat4(prop: &FProp<'_>) -> Result<Option<Mat4>, IoError> {
    match prop {
        FProp::BinArr(arr) if arr.len == 16 => {
            let mut a = [0f32; 16];
            let mut k = 0usize;
            match arr.ty {
                b'd' => stream_bin_arr(*arr, 8, |c| {
                    a[k] = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                    k += 1;
                    Ok(())
                })
                .map_err(perr)?,
                b'f' => stream_bin_arr(*arr, 4, |c| {
                    a[k] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    k += 1;
                    Ok(())
                })
                .map_err(perr)?,
                _ => {
                    let fs = decode_f32s(prop)?;
                    if fs.len() != 16 {
                        return Ok(None);
                    }
                    a.copy_from_slice(&fs);
                }
            }
            Ok(Some(Mat4::from_cols_array(a)))
        }
        FProp::ArrF64(v) if v.len() == 16 => Ok(mat_from(v)),
        FProp::ArrI64(v) if v.len() == 16 => {
            let mut a = [0f32; 16];
            for (dst, &src) in a.iter_mut().zip(v) {
                *dst = src as f32;
            }
            Ok(Some(Mat4::from_cols_array(a)))
        }
        _ => Ok(None),
    }
}

fn decode_first_i64(prop: &FProp<'_>) -> Option<i64> {
    match prop {
        FProp::ArrI64(v) => v.first().copied(),
        FProp::ArrF64(v) => v.first().map(|&x| x as i64),
        FProp::BinArr(arr) if arr.len >= 1 => decode_i64s(prop).ok()?.first().copied(),
        p => p.as_i64(),
    }
}

// ---------------------------------------------------------------- zero-copy streaming ASCII parser

#[inline]
fn parse_i64_fast(b: &[u8]) -> Option<i64> {
    if b.is_empty() {
        return None;
    }
    let (neg, digits) = match b[0] {
        b'-' => (true, &b[1..]),
        b'+' => (false, &b[1..]),
        _ => (false, b),
    };
    if digits.is_empty() {
        return None;
    }
    if neg {
        let mut acc: i64 = 0;
        for &c in digits {
            if !c.is_ascii_digit() {
                return None;
            }
            acc = acc.checked_mul(10)?.checked_sub((c - b'0') as i64)?;
        }
        Some(acc)
    } else {
        let mut acc: i64 = 0;
        for &c in digits {
            if !c.is_ascii_digit() {
                return None;
            }
            acc = acc.checked_mul(10)?.checked_add((c - b'0') as i64)?;
        }
        Some(acc)
    }
}

#[inline]
fn parse_ascii_num(w: &str) -> Option<FProp<'static>> {
    if let Some(v) = parse_i64_fast(w.as_bytes()) {
        return Some(FProp::I64(v));
    }
    w.parse::<f64>().ok().map(FProp::F64)
}

struct AsciiParser<'a> {
    s: &'a str,
    b: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> AsciiParser<'a> {
    #[inline]
    fn err(&self, m: &str) -> String {
        format!("line {}: {m}", self.line)
    }

    #[inline]
    fn skip_ws(&mut self) {
        let b = self.b;
        let mut i = self.pos;
        while i < b.len() {
            match b[i] {
                b'\n' => {
                    self.line += 1;
                    i += 1;
                }
                b' ' | b'\t' | b'\r' | 0x0b | 0x0c => i += 1,
                b';' => {
                    while i < b.len() && b[i] != b'\n' {
                        i += 1;
                    }
                }
                _ => break,
            }
        }
        self.pos = i;
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.pos).copied()
    }

    #[inline]
    fn is_word_byte(c: u8) -> bool {
        !c.is_ascii_whitespace() && !matches!(c, b',' | b'{' | b'}' | b'"' | b';' | b':')
    }

    fn parse_string(&mut self) -> Result<Cow<'a, str>, String> {
        self.pos += 1; // skip opening '"'
        let start = self.pos;
        let mut i = start;
        let b = self.b;
        let mut has_amp = false;
        while i < b.len() && b[i] != b'"' {
            if b[i] == b'\n' {
                self.line += 1;
            } else if b[i] == b'&' {
                has_amp = true;
            }
            i += 1;
        }
        if i >= b.len() {
            return Err(self.err("unterminated string"));
        }
        let raw = &self.s[start..i];
        self.pos = i + 1;
        if !has_amp {
            Ok(Cow::Borrowed(raw))
        } else {
            Ok(Cow::Owned(raw.replace("&quot;", "\"").replace("&cr;", "\r").replace("&lf;", "\n")))
        }
    }

    fn parse_word(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        let b = self.b;
        let mut i = start;
        while i < b.len() && Self::is_word_byte(b[i]) {
            i += 1;
        }
        if i == start {
            return Err(self.err(&format!("unexpected character {:?}", b[start] as char)));
        }
        self.pos = i;
        Ok(&self.s[start..i])
    }

    fn parse_array(&mut self) -> Result<FProp<'a>, String> {
        self.pos += 1; // skip '*'
        let start = self.pos;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let n = self.s[start..self.pos].parse::<usize>().map_err(|_| self.err("bad array count"))?;
        if self.peek() != Some(b'{') {
            return Err(self.err("expected { after array count"));
        }
        self.pos += 1;
        // Expect `a:` (any key followed by `:`).
        self.skip_ws();
        let kstart = self.pos;
        while self.pos < self.b.len() && Self::is_word_byte(self.b[self.pos]) {
            self.pos += 1;
        }
        if self.pos == kstart || self.b.get(self.pos) != Some(&b':') {
            return Err(self.err("expected a: in array"));
        }
        self.pos += 1;
        if n > MAX_ARRAY {
            return Err(self.err(&format!("array of {n} elements is too large")));
        }
        let rem = self.b.len().saturating_sub(self.pos);
        let init_cap = n.min(rem / 2).min(65_536);
        let mut ints: Vec<i64> = Vec::with_capacity(init_cap);
        let mut floats: Option<Vec<f64>> = None;
        loop {
            self.skip_ws();
            let Some(&c) = self.b.get(self.pos) else {
                return Err(self.err("unterminated array"));
            };
            match c {
                b',' => {
                    self.pos += 1;
                }
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let w = self.parse_word()?;
                    if let Some(v) = parse_i64_fast(w.as_bytes()) {
                        match &mut floats {
                            Some(f) => f.push(v as f64),
                            None => ints.push(v),
                        }
                    } else if let Ok(v) = w.parse::<f64>() {
                        let f = floats.get_or_insert_with(|| {
                            let mut fv = Vec::with_capacity(ints.len().max(init_cap));
                            fv.extend(ints.iter().map(|&i| i as f64));
                            fv
                        });
                        f.push(v);
                    } else {
                        return Err(self.err(&format!("bad number {w:?} in array")));
                    }
                }
            }
        }
        Ok(match floats {
            Some(f) => FProp::ArrF64(f),
            None => FProp::ArrI64(ints),
        })
    }

    fn parse_value(&mut self) -> Result<FProp<'a>, String> {
        let Some(c) = self.peek() else {
            return Err(self.err("expected a value"));
        };
        match c {
            b'"' => Ok(FProp::Str(self.parse_string()?)),
            b'*' => self.parse_array(),
            c if Self::is_word_byte(c) => {
                let w = self.parse_word()?;
                if self.b.get(self.pos) == Some(&b':') {
                    return Err(self.err("expected a value"));
                }
                Ok(parse_ascii_num(w).unwrap_or(FProp::Str(Cow::Borrowed(w))))
            }
            _ => Err(self.err("expected a value")),
        }
    }

    #[inline]
    fn starts_value(&mut self) -> bool {
        let Some(c) = self.peek() else { return false };
        match c {
            b'"' | b'*' => true,
            c if Self::is_word_byte(c) => {
                // Distinguish a word value from `Key:` (which starts the next node).
                let mut i = self.pos;
                while i < self.b.len() && Self::is_word_byte(self.b[i]) {
                    i += 1;
                }
                self.b.get(i) != Some(&b':')
            }
            _ => false,
        }
    }

    fn parse_nodes(&mut self, nested: bool, depth: usize) -> Result<Vec<FNode<'a>>, String> {
        if depth > 64 {
            return Err(self.err("nodes nested too deeply"));
        }
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None if !nested => return Ok(out),
                None => return Err("unexpected end of file (missing })".into()),
                Some(b'}') if nested => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(c) if Self::is_word_byte(c) => {
                    let key = self.parse_word()?;
                    if self.b.get(self.pos) != Some(&b':') {
                        return Err(self.err(&format!("unexpected {key:?}")));
                    }
                    self.pos += 1;
                    let mut node = FNode { name: Cow::Borrowed(key), props: Vec::new(), children: Vec::new() };
                    if self.starts_value() {
                        node.props.push(self.parse_value()?);
                        while self.peek() == Some(b',') {
                            self.pos += 1;
                            if self.starts_value() {
                                node.props.push(self.parse_value()?);
                            }
                        }
                    }
                    if self.peek() == Some(b'{') {
                        self.pos += 1;
                        node.children = self.parse_nodes(true, depth + 1)?;
                    }
                    out.push(node);
                }
                Some(c) => return Err(self.err(&format!("unexpected {:?}", c as char))),
            }
        }
    }
}

fn parse_ascii_fast(bytes: &[u8]) -> Result<FDoc<'_>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "neither a binary FBX nor UTF-8 text".to_string())?;
    let mut p = AsciiParser { s: text, b: text.as_bytes(), pos: 0, line: 1 };
    let nodes = p.parse_nodes(false, 0)?;
    let version = nodes
        .iter()
        .find(|n| n.name == "FBXHeaderExtension")
        .and_then(|h| h.child("FBXVersion"))
        .and_then(|v| v.i64(0))
        .unwrap_or(7400) as u32;
    if nodes.is_empty() {
        return Err("no FBX nodes".into());
    }
    Ok(FDoc { version, nodes })
}

// ---------------------------------------------------------------- shared

/// The `Properties70` entries of a node, borrowed without allocation for typical nodes.
enum Props<'a> {
    Empty,
    Slice(&'a [FNode<'a>]),
    Map(FxHashMap<&'a str, &'a FNode<'a>>),
}

impl<'a> Props<'a> {
    fn of(n: &'a FNode<'a>) -> Props<'a> {
        let Some(p) = n.child("Properties70") else {
            return Props::Empty;
        };
        if p.children.is_empty() {
            Props::Empty
        } else if p.children.len() <= 32 {
            Props::Slice(&p.children)
        } else {
            let mut m = FxHashMap::with_capacity_and_hasher(p.children.len(), FxBuildHasher);
            for c in &p.children {
                if c.name == "P" {
                    if let Some(k) = c.str(0) {
                        m.insert(k, c);
                    }
                }
            }
            Props::Map(m)
        }
    }
    #[inline]
    fn get_node(&self, k: &str) -> Option<&'a FNode<'a>> {
        match self {
            Props::Empty => None,
            Props::Slice(s) => s.iter().rev().find(|c| c.name == "P" && c.str(0) == Some(k)),
            Props::Map(m) => m.get(k).copied(),
        }
    }
    /// Values start after name, type, label and flags.
    #[inline]
    fn values(&self, k: &str) -> &'a [FProp<'a>] {
        self.get_node(k).map_or(&[], |n| n.props.get(4..).unwrap_or(&[]))
    }
    #[inline]
    fn num(&self, k: &str, d: f64) -> f64 {
        self.values(k).first().and_then(FProp::as_f64).unwrap_or(d)
    }
    #[inline]
    fn vec3(&self, k: &str, d: [f64; 3]) -> [f64; 3] {
        let v = self.values(k);
        if v.len() >= 3 {
            [v[0].as_f64().unwrap_or(d[0]), v[1].as_f64().unwrap_or(d[1]), v[2].as_f64().unwrap_or(d[2])]
        } else {
            d
        }
    }
    #[inline]
    fn opt_vec3(&self, k: &str) -> Option<[f64; 3]> {
        let v = self.values(k);
        (v.len() >= 3).then(|| [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0), v[2].as_f64().unwrap_or(0.0)])
    }
    #[inline]
    fn has(&self, k: &str) -> bool {
        self.get_node(k).is_some()
    }
}

#[inline]
fn v3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32)
}

#[inline]
fn mat3_to_mat4(m: Mat3) -> Mat4 {
    m.to_mat4()
}

/// FBX `RotationOrder` (XYZ, XZY, YZX, YXZ, ZXY, ZYX, SphericXYZ).
#[inline]
fn euler_order(fbx: i64) -> EulerOrder {
    match fbx {
        1 => EulerOrder::XZY,
        2 => EulerOrder::YZX,
        3 => EulerOrder::YXZ,
        4 => EulerOrder::ZXY,
        5 => EulerOrder::ZYX,
        _ => EulerOrder::XYZ,
    }
}

#[inline]
fn euler_deg(d: [f64; 3], order: EulerOrder) -> Mat4 {
    mat3_to_mat4(Mat3::from_euler([d[0].to_radians() as f32, d[1].to_radians() as f32, d[2].to_radians() as f32], order))
}

/// A Model's local matrix, in file axes and units:
/// `T Roff Rp Rpre R Rpost⁻¹ Rp⁻¹ Soff Sp S Sp⁻¹`.
fn model_local(p: &Props<'_>) -> Mat4 {
    let order = euler_order(p.num("RotationOrder", 0.0) as i64);
    let t = Mat4::translation(v3(p.vec3("Lcl Translation", [0.0; 3])));
    let r = euler_deg(p.vec3("Lcl Rotation", [0.0; 3]), order);
    let s_v = v3(p.vec3("Lcl Scaling", [1.0; 3]));
    let s = Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, s_v);
    let roff = p.opt_vec3("RotationOffset");
    let rp = p.opt_vec3("RotationPivot");
    let soff = p.opt_vec3("ScalingOffset");
    let sp = p.opt_vec3("ScalingPivot");
    let pre = p.opt_vec3("PreRotation");
    let post = p.opt_vec3("PostRotation");
    if roff.is_none() && rp.is_none() && soff.is_none() && sp.is_none() && pre.is_none() && post.is_none() {
        return t * r * s;
    }
    let mut m = t;
    if let Some(v) = roff {
        m = m * Mat4::translation(v3(v));
    }
    if let Some(v) = rp {
        m = m * Mat4::translation(v3(v));
    }
    if let Some(v) = pre {
        m = m * euler_deg(v, EulerOrder::XYZ);
    }
    m = m * r;
    if let Some(v) = post {
        m = m * euler_deg(v, EulerOrder::XYZ).inverse();
    }
    if let Some(v) = rp {
        m = m * Mat4::translation(-v3(v));
    }
    if let Some(v) = soff {
        m = m * Mat4::translation(v3(v));
    }
    if let Some(v) = sp {
        let spv = v3(v);
        m = m * Mat4::translation(spv) * s * Mat4::translation(-spv);
    } else {
        m = m * s;
    }
    m
}

/// The geometric transform (object offset applied to the geometry only).
fn geometric(p: &Props<'_>) -> Option<Mat4> {
    let gt = p.opt_vec3("GeometricTranslation");
    let gr = p.opt_vec3("GeometricRotation");
    let gs = p.opt_vec3("GeometricScaling");
    if gt.is_none() && gr.is_none() && gs.is_none() {
        return None;
    }
    let t = v3(gt.unwrap_or([0.0; 3]));
    let r = euler_deg(gr.unwrap_or([0.0; 3]), EulerOrder::XYZ);
    let s = v3(gs.unwrap_or([1.0; 3]));
    Some(Mat4::translation(t) * r * Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, s))
}

/// Rotation turning scene camera axes (look -Z, up +Y) into FBX camera axes
/// (look +X, up +Y): -90° about Y.
#[inline]
fn cam_fix() -> Mat4 {
    Mat4::from_trs(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2), Vec3::ONE)
}

/// Rotation turning scene light axes (-Z) into FBX light axes (-Y): -90° about X.
#[inline]
fn light_fix() -> Mat4 {
    Mat4::from_trs(Vec3::ZERO, Quat::from_axis_angle(Vec3::X, -core::f32::consts::FRAC_PI_2), Vec3::ONE)
}

/// Column-major 4×4 of doubles (FBX matrices) to `Mat4`.
fn mat_from(v: &[f64]) -> Option<Mat4> {
    (v.len() == 16).then(|| {
        let mut a = [0f32; 16];
        for (o, x) in a.iter_mut().zip(v) {
            *o = *x as f32;
        }
        Mat4::from_cols_array(a)
    })
}

// ---------------------------------------------------------------- import

/// The file-to-scene axis change as a signed permutation, from GlobalSettings.
fn axis_matrix(gs: &Props<'_>) -> Mat3 {
    let axis = |k: &str, d: f64| (gs.num(k, d) as i64).clamp(0, 2) as usize;
    let sign = |k: &str| if gs.num(k, 1.0) < 0.0 { -1.0f32 } else { 1.0 };
    let (up, front, coord) = (axis("UpAxis", 1.0), axis("FrontAxis", 2.0), axis("CoordAxis", 0.0));
    let (us, fs, cs) = (sign("UpAxisSign"), sign("FrontAxisSign"), sign("CoordAxisSign"));
    if up == front || up == coord || front == coord {
        return axis_matrix(&Props::Empty);
    }
    let mut cols = [Vec3::ZERO; 3];
    cols[coord] = Vec3::X * cs;
    cols[up] = Vec3::Z * us;
    cols[front] = Vec3::Y * -fs;
    Mat3::from_cols(cols[0], cols[1], cols[2])
}

struct ModelInfo<'a> {
    id: i64,
    node: &'a FNode<'a>,
    name: &'a str,
    kind: &'a str,
    props: Props<'a>,
}

struct Ctx<'a> {
    objects: FxHashMap<i64, &'a FNode<'a>>,
    /// child -> [(parent, property)] in file order.
    parents: FxHashMap<i64, Vec<(i64, Option<&'a str>)>>,
    /// parent -> [(child, property)] in file order.
    children: FxHashMap<i64, Vec<(i64, Option<&'a str>)>>,
}

impl<'a> Ctx<'a> {
    #[inline]
    fn class(&self, id: i64) -> Option<&'a str> {
        self.objects.get(&id).map(|n| n.name.as_ref())
    }
    #[inline]
    fn kids<'b>(&'b self, id: i64, class: &'b str) -> impl Iterator<Item = i64> + 'b {
        self.children
            .get(&id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .filter(move |(c, _)| self.class(*c) == Some(class))
            .map(|(c, _)| *c)
    }
    #[inline]
    fn kids_prop<'b>(&'b self, id: i64, class: &'b str) -> impl Iterator<Item = (i64, Option<&'a str>)> + 'b {
        self.children
            .get(&id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .filter(move |(c, _)| self.class(*c) == Some(class))
            .copied()
    }
    #[inline]
    fn parents_of<'b>(&'b self, id: i64, class: &'b str) -> impl Iterator<Item = i64> + 'b {
        self.parents
            .get(&id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .filter(move |(p, _)| self.class(*p) == Some(class))
            .map(|(p, _)| *p)
    }
}

#[derive(Clone, Copy)]
enum LayerMap {
    ByPolygonVertex,
    ByVertex,
    ByPolygon,
    AllSame,
}

impl LayerMap {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "ByPolygonVertex" => Some(Self::ByPolygonVertex),
            "ByVertice" | "ByVertex" | "ByControlPoint" => Some(Self::ByVertex),
            "ByPolygon" => Some(Self::ByPolygon),
            "AllSame" => Some(Self::AllSame),
            _ => None,
        }
    }
}

struct LayerBuf<T> {
    data: Vec<T>,
    index: Option<Vec<i32>>,
    mapping: LayerMap,
}

impl<T: Copy> LayerBuf<T> {
    #[inline]
    fn resolve(&self, i: usize, zero: T) -> T {
        let j = match &self.index {
            Some(ix) => ix.get(i).copied().unwrap_or(-1),
            None => i as i32,
        };
        if j >= 0 && (j as usize) < self.data.len() {
            self.data[j as usize]
        } else {
            zero
        }
    }
    #[inline]
    fn at_corner(&self, corner: usize, vert: u32, poly: usize, nverts: usize, zero: T) -> T {
        match self.mapping {
            LayerMap::ByPolygonVertex => self.resolve(corner, zero),
            LayerMap::ByVertex => {
                if (vert as usize) < nverts {
                    self.resolve(vert as usize, zero)
                } else {
                    zero
                }
            }
            LayerMap::ByPolygon => self.resolve(poly, zero),
            LayerMap::AllSame => self.resolve(0, zero),
        }
    }
}

fn read_layer<T: Copy>(
    le: &FNode<'_>,
    data_name: &str,
    index_name: &str,
    decode_data: impl FnOnce(&FProp<'_>) -> Result<Vec<T>, IoError>,
) -> Result<Option<LayerBuf<T>>, IoError> {
    let Some(dp) = le.child_prop(data_name) else { return Ok(None) };
    let Some(mapping) = LayerMap::parse(le.child_str("MappingInformationType").unwrap_or("ByPolygonVertex")) else {
        return Ok(None);
    };
    let reference = le.child_str("ReferenceInformationType").unwrap_or("Direct");
    let data = decode_data(dp)?;
    let index = if reference == "IndexToDirect" || reference == "Index" {
        match le.child_prop(index_name) {
            Some(ip) => Some(decode_i32s(ip)?),
            None => None,
        }
    } else {
        None
    };
    Ok(Some(LayerBuf { data, index, mapping }))
}

enum MatLayer {
    AllSame(u16),
    PerPoly(Vec<i32>),
}

/// A geometry converted to a mesh in file axes (the caller transforms it).
fn read_geometry(g: &FNode<'_>) -> Result<Mesh, IoError> {
    let positions = match g.child_prop("Vertices") {
        Some(p) => decode_vertices(p)?,
        None => Vec::new(),
    };
    let nverts = positions.len();
    let gname = object_name(g.str(1).unwrap_or("Geometry"));
    let (polys, corner_vert, corner_poly) = match g.child_prop("PolygonVertexIndex") {
        Some(p) => decode_pvi(p, nverts, gname)?,
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    let mut mesh = Mesh { positions, ..Default::default() };

    let layer = |name: &'static str| g.children_named(name).next();
    let uvs = match layer("LayerElementUV") {
        Some(le) => read_layer(le, "UV", "UVIndex", decode_vec2s)?,
        None => None,
    };
    let mats = match layer("LayerElementMaterial") {
        Some(le) => match le.child_prop("Materials") {
            Some(mp) => {
                let mapping = le.child_str("MappingInformationType").unwrap_or("AllSame");
                if mapping == "AllSame" {
                    let m0 = decode_first_i64(mp).unwrap_or(0).clamp(0, u16::MAX as i64) as u16;
                    Some(MatLayer::AllSame(m0))
                } else {
                    Some(MatLayer::PerPoly(decode_i32s(mp)?))
                }
            }
            None => None,
        },
        None => None,
    };
    let smoothing = match layer("LayerElementSmoothing") {
        Some(le) => match le.child_prop("Smoothing") {
            Some(sp) => {
                let mapping = le.child_str("MappingInformationType").unwrap_or("ByPolygon");
                if mapping == "ByPolygon" || mapping == "ByEdge" {
                    Some((decode_i32s(sp)?, mapping))
                } else {
                    None
                }
            }
            None => None,
        },
        None => None,
    };

    mesh.faces.reserve(polys.len());
    for (pi, r) in polys.iter().enumerate() {
        let len = r.len();
        if len < 3 {
            for w in corner_vert[r.clone()].windows(2) {
                mesh.loose_edges.push([w[0], w[1]]);
            }
            continue;
        }
        let mut f = Face::new(corner_vert[r.clone()].to_vec());
        if let Some(uv) = &uvs {
            if matches!(uv.mapping, LayerMap::ByPolygonVertex) && uv.index.is_none() && r.end <= uv.data.len() {
                f.uvs = uv.data[r.clone()].to_vec();
            } else {
                let mut fuv = Vec::with_capacity(len);
                for c in r.clone() {
                    fuv.push(uv.at_corner(c, corner_vert[c], pi, nverts, Vec2::ZERO));
                }
                f.uvs = fuv;
            }
        }
        if let Some(m) = &mats {
            f.material = match m {
                MatLayer::AllSame(v) => *v,
                MatLayer::PerPoly(v) => v.get(pi).copied().unwrap_or(0).clamp(0, u16::MAX as i32) as u16,
            };
        }
        mesh.faces.push(f);
    }

    // Shading: only decode `LayerElementNormal` when smoothing is absent!
    match smoothing {
        Some((s, "ByPolygon")) => {
            let mut k = 0;
            for (pi, r) in polys.iter().enumerate() {
                if r.len() >= 3 {
                    mesh.faces[k].smooth = s.get(pi).copied().unwrap_or(0) != 0;
                    k += 1;
                }
            }
        }
        Some((s, "ByEdge")) => {
            for f in &mut mesh.faces {
                f.smooth = true;
            }
            let edges = match g.child_prop("Edges") {
                Some(ep) => decode_i32s(ep)?,
                None => Vec::new(),
            };
            for (e, &pv) in edges.iter().enumerate() {
                if s.get(e).copied().unwrap_or(1) != 0 || pv < 0 || pv as usize >= corner_vert.len() {
                    continue;
                }
                let pv = pv as usize;
                let r = &polys[corner_poly[pv] as usize];
                let next = if pv + 1 < r.end { pv + 1 } else { r.start };
                let (a, b) = (corner_vert[pv], corner_vert[next]);
                mesh.sharp_edges.insert((a.min(b), a.max(b)));
            }
        }
        _ => {
            if let Some(le) = layer("LayerElementNormal") {
                if let Some(n) = read_layer(le, "Normals", "NormalsIndex", decode_vertices)? {
                    let mut k = 0;
                    for (pi, r) in polys.iter().enumerate() {
                        if r.len() < 3 {
                            continue;
                        }
                        let fnorm = mesh.face_normal(k);
                        mesh.faces[k].smooth = r.clone().any(|c| {
                            let v = n.at_corner(c, corner_vert[c], pi, nverts, Vec3::ZERO);
                            v.length() > 1e-6 && v.normalize().dot(fnorm) < 0.9999
                        });
                        k += 1;
                    }
                }
            }
        }
    }

    if let Some(le) = layer("LayerElementColor") {
        if let Some(col) = read_layer(le, "Colors", "ColorIndex", decode_rgba)? {
            let total_face_corners: usize = polys.iter().filter(|r| r.len() >= 3).map(|r| r.len()).sum();
            let mut data = Vec::with_capacity(total_face_corners);
            for (pi, r) in polys.iter().enumerate() {
                if r.len() < 3 {
                    continue;
                }
                for c in r.clone() {
                    data.push(col.at_corner(c, corner_vert[c], pi, nverts, [0.0; 4]));
                }
            }
            mesh.color_attributes.push(ColorAttribute { name: "Col".into(), domain: AttrDomain::Corner, data, byte: true });
        }
    }
    Ok(mesh)
}

fn read_material(n: &FNode<'_>) -> Material {
    let p = Props::of(n);
    let mut m = Material { name: object_name(n.str(1).unwrap_or("Material")).to_string(), ..Default::default() };
    if m.name.is_empty() {
        m.name = "Material".into();
    }
    let dc = p.vec3("DiffuseColor", p.vec3("Diffuse", [0.8; 3]));
    let df = if p.has("DiffuseFactor") { p.num("DiffuseFactor", 1.0) } else { 1.0 };
    m.base_color = [(dc[0] * df) as f32, (dc[1] * df) as f32, (dc[2] * df) as f32, 1.0];
    let ec = p.vec3("EmissiveColor", p.vec3("Emissive", [0.0; 3]));
    let ef = p.num("EmissiveFactor", 1.0);
    m.emission = v3(ec);
    m.emission_strength = if m.emission == Vec3::ZERO { 0.0 } else { ef as f32 };
    let alpha = if p.has("Opacity") {
        p.num("Opacity", 1.0)
    } else {
        let tc = p.vec3("TransparentColor", [1.0; 3]);
        let tf = p.num("TransparencyFactor", 0.0);
        if tc.iter().any(|&c| c > 0.0) {
            1.0 - tf * (tc[0] + tc[1] + tc[2]) / 3.0
        } else {
            1.0
        }
    };
    m.base_color[3] = alpha.clamp(0.0, 1.0) as f32;
    let shininess = p.num("ShininessExponent", p.num("Shininess", 20.0)).clamp(0.0, 100.0);
    m.roughness = (1.0 - shininess.sqrt() / 10.0).clamp(0.0, 1.0) as f32;
    m.metallic = p.num("ReflectionFactor", 0.0).clamp(0.0, 1.0) as f32;
    m
}

/// A camera attribute; `unit` converts file distances to metres.
fn read_camera(attr: Option<&FNode<'_>>, unit: f32) -> Camera {
    let mut c = Camera::default();
    let Some(a) = attr else { return c };
    let p = Props::of(a);
    if p.has("FilmWidth") {
        c.sensor_width = (p.num("FilmWidth", 1.417) * 25.4) as f32;
        c.sensor_height = (p.num("FilmHeight", 0.945) * 25.4) as f32;
    }
    let aspect = {
        let (w, h) = (p.num("AspectWidth", 0.0), p.num("AspectHeight", 0.0));
        if w > 0.0 && h > 0.0 {
            (w / h) as f32
        } else {
            16.0 / 9.0
        }
    };
    if p.has("FocalLength") {
        c.set_focal_length(p.num("FocalLength", 50.0) as f32, aspect);
    } else if p.has("FieldOfView") {
        let fx = (p.num("FieldOfView", 40.0).to_radians() * 0.5).tan() as f32;
        c.fov_y = 2.0 * (fx / aspect).atan();
    }
    c.near = p.num("NearPlane", 10.0) as f32 * unit;
    c.far = p.num("FarPlane", 4000.0) as f32 * unit;
    if p.num("CameraProjectionType", 0.0) as i64 == 1 {
        c.ortho_scale = Some(p.num("OrthoZoom", 1.0).max(1e-3) as f32 * 2.0);
    }
    c
}

fn read_light(attr: Option<&FNode<'_>>) -> Light {
    let mut l = Light::default();
    let Some(a) = attr else { return l };
    let p = Props::of(a);
    l.color = v3(p.vec3("Color", [1.0; 3]));
    let intensity = p.num("Intensity", 100.0) as f32;
    l.kind = match p.num("LightType", 0.0) as i64 {
        1 => LightKind::Sun,
        2 => {
            let outer = p.num("OuterAngle", p.num("ConeAngle", 45.0)) as f32;
            let inner = p.num("InnerAngle", outer as f64) as f32;
            LightKind::Spot {
                angle: outer.to_radians().clamp(1e-3, core::f32::consts::PI),
                blend: if outer > 0.0 { (1.0 - inner / outer).clamp(0.0, 1.0) } else { 0.0 },
            }
        }
        3 => LightKind::Area { size: 1.0 },
        _ => LightKind::Point,
    };
    l.power = match l.kind {
        LightKind::Sun => intensity / 100.0,
        _ => intensity * 10.0,
    };
    l.cast_shadow = p.num("CastShadows", 1.0) != 0.0;
    l
}

fn resolve_texture<'a>(ctx: &Ctx<'a>, tex: i64, resolver: Resolver) -> Option<(String, Cow<'a, [u8]>)> {
    let tnode = ctx.objects.get(&tex)?;
    let mut names: Vec<&'a str> = Vec::new();
    for v in ctx.kids(tex, "Video") {
        let vn = ctx.objects[&v];
        if let Some(FProp::Raw(bytes)) = vn.child("Content").and_then(|c| c.prop(0)) {
            if !bytes.is_empty() {
                return Some((vn.child_str("RelativeFilename").or(vn.child_str("Filename")).unwrap_or("texture").to_string(), Cow::Borrowed(bytes)));
            }
        }
        if let Some(s) = vn.child_str("RelativeFilename") {
            names.push(s);
        }
        if let Some(s) = vn.child_str("Filename") {
            names.push(s);
        }
    }
    if let Some(s) = tnode.child_str("RelativeFilename") {
        names.push(s);
    }
    if let Some(s) = tnode.child_str("FileName") {
        names.push(s);
    }
    for n in names {
        if n.is_empty() {
            continue;
        }
        let norm: Cow<'_, str> = if n.contains('\\') { Cow::Owned(n.replace('\\', "/")) } else { Cow::Borrowed(n) };
        if let Some(b) = resolver(&norm) {
            return Some((norm.into_owned(), Cow::Owned(b)));
        }
        let base = norm.rsplit('/').next().unwrap_or(&norm);
        if let Some(b) = resolver(base) {
            return Some((base.to_string(), Cow::Owned(b)));
        }
    }
    None
}

pub fn import_into(scene: &mut Scene, bytes: &[u8], resolver: Resolver) -> Result<Vec<usize>, IoError> {
    let doc = parse_fast(bytes).map_err(perr)?;
    import_doc(scene, &doc, resolver)
}

fn import_doc(scene: &mut Scene, doc: &FDoc<'_>, resolver: Resolver) -> Result<Vec<usize>, IoError> {
    if doc.version < 7000 {
        return Err(IoError::Unsupported {
            format: F,
            message: format!("FBX {}.{} (only 7.x files are read; re-save as FBX 2011 or newer)", doc.version / 1000, doc.version % 1000 / 100),
        });
    }
    let objects_node = doc.get("Objects").ok_or_else(|| perr("no Objects section"))?;
    let mut ctx = Ctx {
        objects: FxHashMap::with_capacity_and_hasher(objects_node.children.len(), FxBuildHasher),
        parents: FxHashMap::with_capacity_and_hasher(objects_node.children.len(), FxBuildHasher),
        children: FxHashMap::with_capacity_and_hasher(objects_node.children.len(), FxBuildHasher),
    };
    for o in &objects_node.children {
        if let Some(id) = o.i64(0) {
            ctx.objects.insert(id, o);
        }
    }
    if let Some(conns) = doc.get("Connections") {
        for c in conns.children_named("C") {
            let (Some(child), Some(parent)) = (c.i64(1), c.i64(2)) else { continue };
            let prop = if c.str(0) == Some("OP") { c.str(3) } else { None };
            ctx.parents.entry(child).or_default().push((parent, prop));
            ctx.children.entry(parent).or_default().push((child, prop));
        }
    }

    // Axes and units.
    let gs_node = doc.get("GlobalSettings");
    let empty = FNode::default();
    let gs = Props::of(gs_node.unwrap_or(&empty));
    let a3 = axis_matrix(&gs);
    let a = a3.to_mat4();
    let unit = (gs.num("UnitScaleFactor", 1.0) / 100.0) as f32;
    let unit = if unit.is_finite() && unit > 0.0 { unit } else { 0.01 };
    let m = a * Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(unit));
    let m_inv = m.inverse();
    let mirrored = a3.determinant() < 0.0;
    let conj = |l: &Mat4| m * *l * m_inv;

    // Models, in file order.
    let models: Vec<ModelInfo<'_>> = objects_node
        .children_named("Model")
        .filter_map(|n| {
            Some(ModelInfo {
                id: n.i64(0)?,
                node: n,
                name: object_name(n.str(1).unwrap_or("Object")),
                kind: n.str(2).unwrap_or("Null"),
                props: Props::of(n),
            })
        })
        .collect();
    let mut model_index = FxHashMap::with_capacity_and_hasher(models.len(), FxBuildHasher);
    for (i, mi) in models.iter().enumerate() {
        model_index.insert(mi.id, i);
    }
    let model_parent: Vec<Option<usize>> = models
        .iter()
        .map(|mi| ctx.parents_of(mi.id, "Model").next().and_then(|p| model_index.get(&p).copied()))
        .collect();
    // File-axis world matrices of every model (current pose).
    let locals: Vec<Mat4> = models.iter().map(|mi| model_local(&mi.props)).collect();
    let mut world_f: Vec<Option<Mat4>> = vec![None; models.len()];
    fn world_of(i: usize, locals: &[Mat4], parent: &[Option<usize>], memo: &mut Vec<Option<Mat4>>, depth: usize) -> Mat4 {
        if let Some(w) = memo[i] {
            return w;
        }
        let w = match parent[i] {
            Some(p) if depth < locals.len() => world_of(p, locals, parent, memo, depth + 1) * locals[i],
            _ => locals[i],
        };
        memo[i] = Some(w);
        w
    }
    for i in 0..models.len() {
        world_of(i, &locals, &model_parent, &mut world_f, 0);
    }
    let world_f: Vec<Mat4> = world_f.into_iter().map(|w| w.unwrap_or_default()).collect();

    // Materials and textures.
    let mut material_ids: FxHashMap<i64, usize> = FxHashMap::with_hasher(FxBuildHasher);
    let mut image_cache: FxHashMap<String, usize> = FxHashMap::with_hasher(FxBuildHasher);
    for n in objects_node.children_named("Material") {
        let Some(id) = n.i64(0) else { continue };
        let mut mat = read_material(n);
        for (tex, prop) in ctx.kids_prop(id, "Texture") {
            let p = prop.unwrap_or("");
            if !(p == "DiffuseColor" || p == "Diffuse" || p.eq_ignore_ascii_case("Maya|baseColor") || p == "3dsMax|Parameters|base_color_map" || p.is_empty()) {
                continue;
            }
            if let Some((name, data)) = resolve_texture(&ctx, tex, resolver) {
                let idx = match image_cache.get(&name) {
                    Some(&i) => Some(i),
                    None => decode_image(&name, &data).ok().map(|img| {
                        scene.images.push(img);
                        let i = scene.images.len() - 1;
                        image_cache.insert(name, i);
                        i
                    }),
                };
                if idx.is_some() {
                    mat.base_color_texture = idx;
                    mat.base_color = [1.0, 1.0, 1.0, mat.base_color[3]];
                    break;
                }
            }
        }
        material_ids.insert(id, scene.add_material(mat));
    }

    // Skeletons: LimbNodes and every model a skin cluster links to.
    let mut is_bone = vec![false; models.len()];
    // geometry id -> [(bone model, indexes, weights, Transform, TransformLink)]
    type ClusterEntry = (usize, Vec<i32>, Vec<f32>, Option<Mat4>, Option<Mat4>);
    let mut clusters: FxHashMap<i64, Vec<ClusterEntry>> = FxHashMap::with_hasher(FxBuildHasher);
    for (i, mi) in models.iter().enumerate() {
        if mi.kind == "LimbNode" || mi.kind == "Root" {
            is_bone[i] = true;
        }
    }
    for n in objects_node.children_named("Deformer") {
        if n.str(2) != Some("Skin") {
            continue;
        }
        let Some(skin) = n.i64(0) else { continue };
        let geoms: Vec<i64> = ctx.parents_of(skin, "Geometry").collect();
        if geoms.is_empty() {
            continue;
        }
        for cl in ctx.kids(skin, "Deformer") {
            let cn = ctx.objects[&cl];
            let Some(&bone) = ctx.kids(cl, "Model").next().and_then(|b| model_index.get(&b)) else { continue };
            is_bone[bone] = true;
            let idx = match cn.child_prop("Indexes") {
                Some(p) => decode_i32s(p)?,
                None => Vec::new(),
            };
            let w = match cn.child_prop("Weights") {
                Some(p) => decode_f32s(p)?,
                None => Vec::new(),
            };
            let t = match cn.child_prop("Transform") {
                Some(p) => decode_mat4(p)?,
                None => None,
            };
            let tl = match cn.child_prop("TransformLink") {
                Some(p) => decode_mat4(p)?,
                None => None,
            };
            if geoms.len() == 1 {
                clusters.entry(geoms[0]).or_default().push((bone, idx, w, t, tl));
            } else {
                for &g in &geoms {
                    clusters.entry(g).or_default().push((bone, idx.clone(), w.clone(), t, tl));
                }
            }
        }
    }
    // Bind poses from the Pose node, for bones without a cluster.
    let mut bind_pose: Vec<Option<Mat4>> = vec![None; models.len()];
    for pose in objects_node.children_named("Pose") {
        for pn in pose.children_named("PoseNode") {
            let Some(node) = pn.child_prop("Node").and_then(decode_first_i64) else { continue };
            let Some(&i) = model_index.get(&node) else { continue };
            if bind_pose[i].is_some() {
                continue;
            }
            if let Some(mat) = pn.child_prop("Matrix").and_then(|p| decode_mat4(p).ok().flatten()) {
                bind_pose[i] = Some(mat);
            }
        }
    }
    for cl in clusters.values() {
        for (b, _, _, _, tl) in cl {
            if let Some(tl) = tl {
                bind_pose[*b] = Some(*tl);
            }
        }
    }

    // One armature per group of skeleton roots sharing a parent.
    let bone_parent = |i: usize| model_parent[i].filter(|&p| is_bone[p]);
    let mut arm_of_root: FxHashMap<Option<usize>, usize> = FxHashMap::with_hasher(FxBuildHasher);
    struct Group {
        host: Option<usize>,
        members: Vec<usize>,
    }
    let mut groups: Vec<Group> = Vec::new();
    for i in 0..models.len() {
        if !is_bone[i] {
            continue;
        }
        let mut root = i;
        let mut guard = 0;
        while let Some(p) = bone_parent(root) {
            root = p;
            guard += 1;
            if guard > models.len() {
                break;
            }
        }
        let host = model_parent[root];
        let g = *arm_of_root.entry(host).or_insert_with(|| {
            groups.push(Group { host, members: Vec::new() });
            groups.len() - 1
        });
        groups[g].members.push(i);
    }

    // Scene objects for non-bone models.
    let mut added = Vec::with_capacity(models.len());
    let mut model_object: Vec<Option<usize>> = vec![None; models.len()];
    let model_attr = |mi: &ModelInfo<'_>| ctx.kids(mi.id, "NodeAttribute").next().map(|a| ctx.objects[&a]);
    let model_geom = |mi: &ModelInfo<'_>| ctx.kids(mi.id, "Geometry").find(|g| ctx.objects[g].str(2).is_none_or(|t| t == "Mesh"));
    let fix_of: Vec<Option<Mat4>> = models
        .iter()
        .enumerate()
        .map(|(i, mi)| {
            if is_bone[i] || model_geom(mi).is_some() {
                return None;
            }
            match (mi.kind, model_attr(mi).and_then(|a| a.str(2))) {
                ("Camera", _) | (_, Some("Camera")) => Some(a * cam_fix()),
                ("Light", _) | (_, Some("Light")) => Some(a * light_fix()),
                _ => None,
            }
        })
        .collect();
    let mut geom_mesh: FxHashMap<i64, usize> = FxHashMap::with_hasher(FxBuildHasher);
    let mut mesh_object_geom: Vec<(usize, i64, usize)> = Vec::new();
    for (i, mi) in models.iter().enumerate() {
        if is_bone[i] {
            continue;
        }
        let attr = model_attr(mi);
        let geom = model_geom(mi);
        let fix = fix_of[i];
        let data = if let Some(gid) = geom {
            let gm_opt = geometric(&mi.props);
            let plain = gm_opt.as_ref().map_or(true, |gm| gm.approx_eq(&Mat4::IDENTITY, 1e-6));
            let mesh_idx = match geom_mesh.get(&gid) {
                Some(&mi_) if plain => mi_,
                _ => {
                    let gnode = ctx.objects[&gid];
                    let mut mesh = read_geometry(gnode)?;
                    let xform = match gm_opt {
                        Some(gm) => m * gm,
                        None => m,
                    };
                    mesh.transform(&xform);
                    if mirrored {
                        mesh.flip_normals();
                    }
                    let name = object_name(gnode.str(1).unwrap_or("Mesh"));
                    let idx = scene.add_mesh(if name.is_empty() { mi.name } else { name }, mesh);
                    if plain {
                        geom_mesh.insert(gid, idx);
                    }
                    idx
                }
            };
            ObjectData::Mesh(mesh_idx)
        } else {
            match (mi.kind, attr.and_then(|a| a.str(2))) {
                ("Camera", _) | (_, Some("Camera")) => ObjectData::Camera(read_camera(attr, unit)),
                ("Light", _) | (_, Some("Light")) => ObjectData::Light(read_light(attr)),
                _ => ObjectData::Empty,
            }
        };
        let mut o = Object::new(mi.name, data);
        let parent_fix = model_parent[i].and_then(|p| fix_of[p]).map(|f| f.inverse()).unwrap_or(Mat4::IDENTITY);
        let mut local = parent_fix * conj(&locals[i]);
        if let Some(f) = &fix {
            local = local * *f;
        }
        o.transform = Transform::from_matrix(&local);
        o.visible = mi.props.num("Visibility", 1.0) != 0.0
            && mi.node.child("Visibility").and_then(|v| v.prop(0)).and_then(FProp::as_f64).unwrap_or(1.0) != 0.0;
        if let ObjectData::Mesh(_) = o.data {
            o.materials = ctx.kids(mi.id, "Material").filter_map(|mid| material_ids.get(&mid).copied()).collect();
        }
        let oi = scene.add_object(o);
        added.push(oi);
        model_object[i] = Some(oi);
        if let Some(g) = geom {
            mesh_object_geom.push((oi, g, i));
        }
    }

    // Armatures.
    let mut group_object: Vec<Option<usize>> = vec![None; groups.len()];
    let mut model_bone: Vec<Option<(usize, String, f32)>> = vec![None; models.len()];
    if !groups.is_empty() {
        let mut done = vec![false; models.len()];
        let mut heads = vec![Vec3::ZERO; models.len()];
        let mut bone_idx: Vec<Option<usize>> = vec![None; models.len()];
        let mut lengths = vec![0.0f32; models.len()];
        for (g, grp) in groups.iter().enumerate() {
            let host_world = grp.host.map_or(Mat4::IDENTITY, |h| conj(&world_f[h]));
            let host_inv = host_world.inverse();
            let rest_of = |j: usize| host_inv * conj(bind_pose[j].as_ref().unwrap_or(&world_f[j]));
            let pose_of = |j: usize| host_inv * conj(&world_f[j]);
            let mut order = Vec::with_capacity(grp.members.len());
            while order.len() < grp.members.len() {
                let before = order.len();
                for &j in &grp.members {
                    if !done[j] && bone_parent(j).is_none_or(|p| done[p]) {
                        done[j] = true;
                        order.push(j);
                    }
                }
                if order.len() == before {
                    break;
                }
            }
            for &j in &order {
                heads[j] = rest_of(j).translation_part();
            }
            let mut arm = Armature::default();
            for &j in &order {
                let (head, r, _) = rest_of(j).to_loc_mat3_scale();
                let child = order.iter().filter(|&&c| bone_parent(c) == Some(j)).map(|&c| heads[c].distance(head)).find(|&d| d > 1e-5);
                let len = child.or_else(|| bone_parent(j).map(|p| lengths[p])).unwrap_or(0.1 * unit / 0.01).max(1e-4);
                lengths[j] = len;
                let v = r.mul_vec(Vec3::Y) * len;
                let mut b = Bone::new(models[j].name, head, head + v);
                b.roll = mat3_vec_to_roll(&r, v);
                b.parent = bone_parent(j).and_then(|p| bone_idx[p]);
                let bi = arm.add_bone(b);
                bone_idx[j] = Some(bi);
                model_bone[j] = Some((g, arm.bones[bi].name.clone(), len));
            }
            let mut pose_mats = vec![Mat4::IDENTITY; arm.bones.len()];
            let mut pose = Vec::new();
            for &j in &order {
                let bi = bone_idx[j].unwrap();
                let target = pose_of(j);
                let pp = arm.parent(bi).map(|p| pose_mats[p]);
                let chan = arm.parent_transform(bi, pp.as_ref()).inverse().apply(&target);
                pose_mats[bi] = target;
                if !chan.approx_eq(&Mat4::IDENTITY, 1e-5) {
                    let mut pb = PoseBone::new(&arm.bones[bi].name);
                    pb.set_from_matrix(&chan);
                    pose.push(pb);
                }
            }
            let host_obj = grp
                .host
                .and_then(|h| model_object[h])
                .filter(|&o| matches!(scene.objects[o].data, ObjectData::Empty) && !groups.iter().enumerate().any(|(g2, x)| g2 < g && x.host == grp.host));
            let name = grp.host.map_or("Armature", |h| models[h].name);
            let ai = scene.add_armature(name, arm);
            let oi = match host_obj {
                Some(o) => {
                    scene.objects[o].data = ObjectData::Armature(ai);
                    scene.objects[o].pose = pose;
                    o
                }
                None => {
                    let mut o = Object::new(name, ObjectData::Armature(ai));
                    o.pose = pose;
                    o.parent = grp.host.and_then(|h| model_object[h]);
                    let oi = scene.add_object(o);
                    added.push(oi);
                    oi
                }
            };
            group_object[g] = Some(oi);
        }
    }

    // Parents: plain models, or bones (object hangs at the bone's tail).
    for (i, oi) in model_object.iter().enumerate() {
        let Some(oi) = *oi else { continue };
        let Some(p) = model_parent[i] else { continue };
        if let Some(po) = model_object[p] {
            if po != oi {
                scene.objects[oi].parent = Some(po);
            }
        } else if let Some((g, name, len)) = model_bone[p].as_ref() {
            let ob = &mut scene.objects[oi];
            ob.parent = group_object[*g];
            ob.parent_type = ParentType::Bone;
            ob.parent_bone = name.clone();
            ob.transform.location -= Vec3::Y * *len;
        }
    }

    // Skinned meshes: weights, Armature modifier, parented to the armature.
    let mut weighted = vec![false; scene.meshes.len()];
    for (oi, gid, mi) in mesh_object_geom {
        let Some(cl) = clusters.get(&gid) else { continue };
        let Some((g, _, _)) = cl.first().and_then(|c| model_bone[c.0].as_ref()) else { continue };
        let Some(ao) = group_object[*g] else { continue };
        let ObjectData::Mesh(mesh_i) = scene.objects[oi].data else { continue };
        if !weighted[mesh_i] {
            weighted[mesh_i] = true;
            let mesh = &mut scene.meshes[mesh_i];
            let nv = mesh.positions.len();
            for (bone, idx, w, _, _) in cl {
                let Some((_, name, _)) = model_bone[*bone].as_ref() else { continue };
                let vg = mesh.ensure_vertex_group(name);
                for (k, &v) in idx.iter().enumerate() {
                    if v >= 0 && (v as usize) < nv {
                        mesh.set_weight(v as usize, vg, w.get(k).copied().unwrap_or(0.0));
                    }
                }
            }
        }
        let near = |m: &Mat4| m.to_cols_array().iter().zip(world_f[mi].to_cols_array()).map(|(a, b)| (a - b).abs()).sum::<f32>();
        let bind = cl
            .iter()
            .find_map(|c| {
                let t = c.3?;
                Some(match c.4 {
                    Some(tl) if near(&(tl * t)) < near(&t) => tl * t,
                    _ => t,
                })
            })
            .unwrap_or(world_f[mi]);
        let arm_world = scene.world_matrix(ao);
        let arm_name = scene.objects[ao].name.clone();
        let o = &mut scene.objects[oi];
        o.parent = Some(ao);
        o.parent_type = ParentType::Armature;
        o.transform = Transform::from_matrix(&(arm_world.inverse() * conj(&bind)));
        let mut md = Modifier::with_defaults("Armature").expect("armature modifier");
        if let Modifier::Armature { object, .. } = &mut md {
            *object = arm_name;
        }
        o.modifiers.insert(0, md);
    }
    Ok(added)
}

// ---------------------------------------------------------------- export (direct binary FBX 7.4 streaming writer)

struct Ids(i64);
impl Ids {
    #[inline]
    fn next(&mut self) -> i64 {
        self.0 += 1;
        self.0
    }
}

struct NodeMark {
    start: usize,
    pstart: usize,
    nprops: u32,
    plen: u32,
}

struct BinWriter {
    out: Vec<u8>,
    scratch: Vec<u8>,
    patch_offsets: Vec<usize>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { out: Vec::with_capacity(cap), scratch: Vec::new(), patch_offsets: Vec::with_capacity(256) }
    }

    #[inline]
    fn begin_node(&mut self, name: &str) -> NodeMark {
        let start = self.out.len();
        self.patch_offsets.push(start);
        self.out.extend_from_slice(&[0u8; 12]);
        self.out.push(name.len() as u8);
        self.out.extend_from_slice(name.as_bytes());
        let pstart = self.out.len();
        NodeMark { start, pstart, nprops: 0, plen: 0 }
    }

    #[inline]
    fn finish_props(&mut self, mark: &mut NodeMark) {
        mark.plen = (self.out.len() - mark.pstart) as u32;
    }

    #[inline]
    fn end_node(&mut self, mut mark: NodeMark, has_children: bool) {
        if !has_children {
            mark.plen = (self.out.len() - mark.pstart) as u32;
        }
        if has_children || mark.nprops == 0 {
            self.out.extend_from_slice(&[0u8; 13]);
        }
        let end = self.out.len() as u32;
        self.out[mark.start..mark.start + 4].copy_from_slice(&end.to_le_bytes());
        self.out[mark.start + 4..mark.start + 8].copy_from_slice(&mark.nprops.to_le_bytes());
        self.out[mark.start + 8..mark.start + 12].copy_from_slice(&mark.plen.to_le_bytes());
    }

    #[inline]
    fn prop_bool(&mut self, mark: &mut NodeMark, v: bool) {
        mark.nprops += 1;
        self.out.extend_from_slice(&[b'C', v as u8]);
    }
    #[inline]
    fn prop_i32(&mut self, mark: &mut NodeMark, v: i32) {
        mark.nprops += 1;
        self.out.push(b'I');
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn prop_i64(&mut self, mark: &mut NodeMark, v: i64) {
        mark.nprops += 1;
        self.out.push(b'L');
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn prop_f64(&mut self, mark: &mut NodeMark, v: f64) {
        mark.nprops += 1;
        self.out.push(b'D');
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn prop_str(&mut self, mark: &mut NodeMark, s: &str) {
        mark.nprops += 1;
        self.out.push(b'S');
        self.out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        self.out.extend_from_slice(s.as_bytes());
    }
    #[inline]
    fn prop_named(&mut self, mark: &mut NodeMark, name: &str, class: &str) {
        mark.nprops += 1;
        let len = (name.len() + 2 + class.len()) as u32;
        self.out.push(b'S');
        self.out.extend_from_slice(&len.to_le_bytes());
        self.out.extend_from_slice(name.as_bytes());
        self.out.extend_from_slice(b"\0\x01");
        self.out.extend_from_slice(class.as_bytes());
    }
    #[inline]
    fn prop_raw(&mut self, mark: &mut NodeMark, r: &[u8]) {
        mark.nprops += 1;
        self.out.push(b'R');
        self.out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        self.out.extend_from_slice(r);
    }

    fn prop_arr_from_slice(&mut self, mark: &mut NodeMark, ty: u8, count: usize, data: &[u8]) {
        mark.nprops += 1;
        self.out.push(ty);
        self.out.extend_from_slice(&(count as u32).to_le_bytes());
        if data.len() >= COMPRESS_MIN {
            self.out.extend_from_slice(&1u32.to_le_bytes());
            let clen_pos = self.out.len();
            self.out.extend_from_slice(&0u32.to_le_bytes());
            let start = self.out.len();
            let mut z = flate2::write::ZlibEncoder::new(&mut self.out, flate2::Compression::fast());
            z.write_all(data).expect("in-memory zlib");
            z.finish().expect("in-memory zlib");
            let clen = (self.out.len() - start) as u32;
            self.out[clen_pos..clen_pos + 4].copy_from_slice(&clen.to_le_bytes());
        } else {
            self.out.extend_from_slice(&0u32.to_le_bytes());
            self.out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            self.out.extend_from_slice(data);
        }
    }

    fn prop_arr_from_scratch(&mut self, mark: &mut NodeMark, ty: u8, count: usize) {
        mark.nprops += 1;
        self.out.push(ty);
        self.out.extend_from_slice(&(count as u32).to_le_bytes());
        if self.scratch.len() >= COMPRESS_MIN {
            self.out.extend_from_slice(&1u32.to_le_bytes());
            let clen_pos = self.out.len();
            self.out.extend_from_slice(&0u32.to_le_bytes());
            let start = self.out.len();
            let mut z = flate2::write::ZlibEncoder::new(&mut self.out, flate2::Compression::fast());
            z.write_all(&self.scratch).expect("in-memory zlib");
            z.finish().expect("in-memory zlib");
            let clen = (self.out.len() - start) as u32;
            self.out[clen_pos..clen_pos + 4].copy_from_slice(&clen.to_le_bytes());
        } else {
            self.out.extend_from_slice(&0u32.to_le_bytes());
            self.out.extend_from_slice(&(self.scratch.len() as u32).to_le_bytes());
            self.out.extend_from_slice(&self.scratch);
        }
    }

    fn leaf_i32(&mut self, name: &str, v: i32) {
        let mut m = self.begin_node(name);
        self.prop_i32(&mut m, v);
        self.end_node(m, false);
    }
    fn leaf_i64(&mut self, name: &str, v: i64) {
        let mut m = self.begin_node(name);
        self.prop_i64(&mut m, v);
        self.end_node(m, false);
    }
    fn leaf_f64(&mut self, name: &str, v: f64) {
        let mut m = self.begin_node(name);
        self.prop_f64(&mut m, v);
        self.end_node(m, false);
    }
    fn leaf_bool(&mut self, name: &str, v: bool) {
        let mut m = self.begin_node(name);
        self.prop_bool(&mut m, v);
        self.end_node(m, false);
    }
    fn leaf_str(&mut self, name: &str, s: &str) {
        let mut m = self.begin_node(name);
        self.prop_str(&mut m, s);
        self.end_node(m, false);
    }
    fn leaf_named(&mut self, name: &str, obj: &str, class: &str) {
        let mut m = self.begin_node(name);
        self.prop_named(&mut m, obj, class);
        self.end_node(m, false);
    }
    fn leaf_raw(&mut self, name: &str, r: &[u8]) {
        let mut m = self.begin_node(name);
        self.prop_raw(&mut m, r);
        self.end_node(m, false);
    }
    fn leaf_mat4(&mut self, name: &str, mat: &Mat4) {
        self.scratch.clear();
        for x in mat.to_cols_array() {
            self.scratch.extend_from_slice(&(x as f64).to_le_bytes());
        }
        let mut m = self.begin_node(name);
        self.prop_arr_from_scratch(&mut m, b'd', 16);
        self.end_node(m, false);
    }

    fn p_int(&mut self, name: &str, v: i32) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, "int");
        self.prop_str(&mut m, "Integer");
        self.prop_str(&mut m, "");
        self.prop_i32(&mut m, v);
        self.end_node(m, false);
    }
    fn p_enum(&mut self, name: &str, v: i32) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, "enum");
        self.prop_str(&mut m, "");
        self.prop_str(&mut m, "");
        self.prop_i32(&mut m, v);
        self.end_node(m, false);
    }
    fn p_num(&mut self, name: &str, v: f64) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, "double");
        self.prop_str(&mut m, "Number");
        self.prop_str(&mut m, "");
        self.prop_f64(&mut m, v);
        self.end_node(m, false);
    }
    fn p_anim_num(&mut self, name: &str, v: f64) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, "Number");
        self.prop_str(&mut m, "");
        self.prop_str(&mut m, "A");
        self.prop_f64(&mut m, v);
        self.end_node(m, false);
    }
    fn p_vec(&mut self, name: &str, ty: &str, label: &str, flags: &str, v: [f64; 3]) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, ty);
        self.prop_str(&mut m, label);
        self.prop_str(&mut m, flags);
        self.prop_f64(&mut m, v[0]);
        self.prop_f64(&mut m, v[1]);
        self.prop_f64(&mut m, v[2]);
        self.end_node(m, false);
    }
    fn p_color(&mut self, name: &str, v: [f64; 3]) {
        self.p_vec(name, "Color", "", "A", v);
    }
    fn p_str(&mut self, name: &str, v: &str) {
        let mut m = self.begin_node("P");
        self.prop_str(&mut m, name);
        self.prop_str(&mut m, "KString");
        self.prop_str(&mut m, "");
        self.prop_str(&mut m, "");
        self.prop_str(&mut m, v);
        self.end_node(m, false);
    }
    fn conn(&mut self, child: i64, parent: i64) {
        let mut m = self.begin_node("C");
        self.prop_str(&mut m, "OO");
        self.prop_i64(&mut m, child);
        self.prop_i64(&mut m, parent);
        self.end_node(m, false);
    }
    fn conn_prop(&mut self, child: i64, parent: i64, prop: &str) {
        let mut m = self.begin_node("C");
        self.prop_str(&mut m, "OP");
        self.prop_i64(&mut m, child);
        self.prop_i64(&mut m, parent);
        self.prop_str(&mut m, prop);
        self.end_node(m, false);
    }

    fn append_shifted(&mut self, mut sub: BinWriter) {
        let base = self.out.len() as u32;
        for &p in &sub.patch_offsets {
            let old = u32::from_le_bytes([sub.out[p], sub.out[p + 1], sub.out[p + 2], sub.out[p + 3]]);
            let new = old + base;
            sub.out[p..p + 4].copy_from_slice(&new.to_le_bytes());
        }
        self.out.extend_from_slice(&sub.out);
    }
}

/// Scene (Z-up metres) to file (Y-up) axes: (x, y, z) -> (x, z, -y).
fn export_axes() -> Mat4 {
    Mat3::from_cols(Vec3::X, Vec3::new(0.0, 0.0, -1.0), Vec3::Y).to_mat4()
}

fn write_model(w: &mut BinWriter, id: i64, name: &str, kind: &str, local_f: &Mat4) {
    let mut m = w.begin_node("Model");
    w.prop_i64(&mut m, id);
    w.prop_named(&mut m, name, "Model");
    w.prop_str(&mut m, kind);
    w.finish_props(&mut m);
    w.leaf_i32("Version", 232);
    {
        let (t, r, sc) = local_f.to_loc_mat3_scale();
        let e = r.to_euler(EulerOrder::XYZ);
        let mut pm = w.begin_node("Properties70");
        w.finish_props(&mut pm);
        w.p_enum("RotationOrder", 0);
        w.p_int("DefaultAttributeIndex", 0);
        w.p_enum("InheritType", 1);
        w.p_vec("Lcl Translation", "Lcl Translation", "", "A", [t.x as f64, t.y as f64, t.z as f64]);
        w.p_vec("Lcl Rotation", "Lcl Rotation", "", "A", e.map(|x| (x as f64).to_degrees()));
        w.p_vec("Lcl Scaling", "Lcl Scaling", "", "A", [sc.x as f64, sc.y as f64, sc.z as f64]);
        w.end_node(pm, true);
    }
    w.leaf_bool("Shading", true);
    w.leaf_str("Culling", "CullingOff");
    w.end_node(m, true);
}

fn write_geometry(w: &mut BinWriter, id: i64, name: &str, mesh: &Mesh) {
    let mut gm = w.begin_node("Geometry");
    w.prop_i64(&mut gm, id);
    w.prop_named(&mut gm, name, "Geometry");
    w.prop_str(&mut gm, "Mesh");
    w.finish_props(&mut gm);

    // Empty Properties70.
    let pm = w.begin_node("Properties70");
    w.end_node(pm, false);
    w.leaf_i32("GeometryVersion", 124);

    // Vertices: (x, y, z) -> (x, z, -y) directly into scratch.
    let nverts = mesh.positions.len();
    w.scratch.clear();
    w.scratch.reserve(nverts * 24);
    for p in &mesh.positions {
        w.scratch.extend_from_slice(&(p.x as f64).to_le_bytes());
        w.scratch.extend_from_slice(&(p.z as f64).to_le_bytes());
        w.scratch.extend_from_slice(&(-(p.y as f64)).to_le_bytes());
    }
    {
        let mut vm = w.begin_node("Vertices");
        w.prop_arr_from_scratch(&mut vm, b'd', nverts * 3);
        w.end_node(vm, false);
    }

    let total_corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
    let pvi_len = total_corners + mesh.loose_edges.len() * 2;
    w.scratch.clear();
    w.scratch.reserve(pvi_len * 4);
    for f in &mesh.faces {
        let last = f.verts.len().saturating_sub(1);
        for (k, &v) in f.verts.iter().enumerate() {
            let idx = if k == last { -(v as i32) - 1 } else { v as i32 };
            w.scratch.extend_from_slice(&idx.to_le_bytes());
        }
    }
    for e in &mesh.loose_edges {
        w.scratch.extend_from_slice(&(e[0] as i32).to_le_bytes());
        w.scratch.extend_from_slice(&(-(e[1] as i32) - 1).to_le_bytes());
    }
    {
        let mut pm = w.begin_node("PolygonVertexIndex");
        w.prop_arr_from_scratch(&mut pm, b'i', pvi_len);
        w.end_node(pm, false);
    }

    // Normals: skip computing vertex_normals() if all faces are flat.
    let has_smooth = mesh.faces.iter().any(|f| f.smooth);
    let vnorm = if has_smooth { mesh.vertex_normals() } else { Vec::new() };
    w.scratch.clear();
    w.scratch.reserve(total_corners * 24);
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.smooth {
            let mut fnorm_cache = None;
            for &v in &f.verts {
                let n = match vnorm.get(v as usize) {
                    Some(&vn) => vn,
                    None => *fnorm_cache.get_or_insert_with(|| mesh.face_normal(fi)),
                };
                w.scratch.extend_from_slice(&(n.x as f64).to_le_bytes());
                w.scratch.extend_from_slice(&(n.z as f64).to_le_bytes());
                w.scratch.extend_from_slice(&(-(n.y as f64)).to_le_bytes());
            }
        } else {
            let n = mesh.face_normal(fi);
            let nx = (n.x as f64).to_le_bytes();
            let ny = (n.z as f64).to_le_bytes();
            let nz = (-(n.y as f64)).to_le_bytes();
            for _ in 0..f.verts.len() {
                w.scratch.extend_from_slice(&nx);
                w.scratch.extend_from_slice(&ny);
                w.scratch.extend_from_slice(&nz);
            }
        }
    }
    {
        let mut nm = w.begin_node("LayerElementNormal");
        w.prop_i32(&mut nm, 0);
        w.finish_props(&mut nm);
        w.leaf_i32("Version", 101);
        w.leaf_str("Name", "");
        w.leaf_str("MappingInformationType", "ByPolygonVertex");
        w.leaf_str("ReferenceInformationType", "Direct");
        {
            let mut am = w.begin_node("Normals");
            w.prop_arr_from_scratch(&mut am, b'd', total_corners * 3);
            w.end_node(am, false);
        }
        w.end_node(nm, true);
    }

    // Smoothing.
    let nfaces = mesh.faces.len();
    w.scratch.clear();
    w.scratch.reserve(nfaces * 4);
    for f in &mesh.faces {
        w.scratch.extend_from_slice(&(f.smooth as i32).to_le_bytes());
    }
    {
        let mut sm = w.begin_node("LayerElementSmoothing");
        w.prop_i32(&mut sm, 0);
        w.finish_props(&mut sm);
        w.leaf_i32("Version", 102);
        w.leaf_str("Name", "");
        w.leaf_str("MappingInformationType", "ByPolygon");
        w.leaf_str("ReferenceInformationType", "Direct");
        {
            let mut am = w.begin_node("Smoothing");
            w.prop_arr_from_scratch(&mut am, b'i', nfaces);
            w.end_node(am, false);
        }
        w.end_node(sm, true);
    }

    // UVs (if any).
    let has_uv = mesh.faces.iter().any(|f| !f.uvs.is_empty());
    if has_uv {
        let mut uv_map: FxHashMap<[u32; 2], i32> = FxHashMap::with_capacity_and_hasher(nverts.min(total_corners), FxBuildHasher);
        let mut uv_idx_bytes = Vec::with_capacity(total_corners * 4);
        let mut uv_count = 0usize;
        w.scratch.clear();
        w.scratch.reserve(nverts.min(total_corners) * 16);
        for f in &mesh.faces {
            for k in 0..f.verts.len() {
                let uv = f.uvs.get(k).copied().unwrap_or(Vec2::ZERO);
                let key = [uv.x.to_bits(), uv.y.to_bits()];
                let ix = *uv_map.entry(key).or_insert_with(|| {
                    w.scratch.extend_from_slice(&(uv.x as f64).to_le_bytes());
                    w.scratch.extend_from_slice(&(uv.y as f64).to_le_bytes());
                    let i = uv_count as i32;
                    uv_count += 1;
                    i
                });
                uv_idx_bytes.extend_from_slice(&ix.to_le_bytes());
            }
        }
        let mut uvm = w.begin_node("LayerElementUV");
        w.prop_i32(&mut uvm, 0);
        w.finish_props(&mut uvm);
        w.leaf_i32("Version", 101);
        w.leaf_str("Name", "UVMap");
        w.leaf_str("MappingInformationType", "ByPolygonVertex");
        w.leaf_str("ReferenceInformationType", "IndexToDirect");
        {
            let mut am = w.begin_node("UV");
            w.prop_arr_from_scratch(&mut am, b'd', uv_count * 2);
            w.end_node(am, false);
        }
        {
            let mut im = w.begin_node("UVIndex");
            w.prop_arr_from_slice(&mut im, b'i', total_corners, &uv_idx_bytes);
            w.end_node(im, false);
        }
        w.end_node(uvm, true);
    }

    // Materials.
    w.scratch.clear();
    w.scratch.reserve(nfaces * 4);
    for f in &mesh.faces {
        w.scratch.extend_from_slice(&(f.material as i32).to_le_bytes());
    }
    {
        let mut mm = w.begin_node("LayerElementMaterial");
        w.prop_i32(&mut mm, 0);
        w.finish_props(&mut mm);
        w.leaf_i32("Version", 101);
        w.leaf_str("Name", "");
        w.leaf_str("MappingInformationType", "ByPolygon");
        w.leaf_str("ReferenceInformationType", "IndexToDirect");
        {
            let mut am = w.begin_node("Materials");
            w.prop_arr_from_scratch(&mut am, b'i', nfaces);
            w.end_node(am, false);
        }
        w.end_node(mm, true);
    }

    // Layer references.
    let write_le_ref = |w: &mut BinWriter, ty: &str| {
        let mut lm = w.begin_node("LayerElement");
        w.finish_props(&mut lm);
        w.leaf_str("Type", ty);
        w.leaf_i32("TypedIndex", 0);
        w.end_node(lm, true);
    };
    let mut lm = w.begin_node("Layer");
    w.prop_i32(&mut lm, 0);
    w.finish_props(&mut lm);
    w.leaf_i32("Version", 100);
    write_le_ref(w, "LayerElementNormal");
    write_le_ref(w, "LayerElementSmoothing");
    if has_uv {
        write_le_ref(w, "LayerElementUV");
    }
    write_le_ref(w, "LayerElementMaterial");
    w.end_node(lm, true);

    w.end_node(gm, true);
}

fn write_material(w: &mut BinWriter, id: i64, m: &Material) {
    let c = [m.base_color[0] as f64, m.base_color[1] as f64, m.base_color[2] as f64];
    let e = m.emission * m.emission_strength;
    let shin = ((1.0 - m.roughness as f64).clamp(0.0, 1.0) * 10.0).powi(2);
    let mut mm = w.begin_node("Material");
    w.prop_i64(&mut mm, id);
    w.prop_named(&mut mm, &m.name, "Material");
    w.prop_str(&mut mm, "");
    w.finish_props(&mut mm);
    w.leaf_i32("Version", 102);
    w.leaf_str("ShadingModel", "Phong");
    w.leaf_i32("MultiLayer", 0);
    {
        let mut pm = w.begin_node("Properties70");
        w.finish_props(&mut pm);
        w.p_str("ShadingModel", "Phong");
        w.p_color("DiffuseColor", c);
        w.p_anim_num("DiffuseFactor", 1.0);
        w.p_color("EmissiveColor", [e.x as f64, e.y as f64, e.z as f64]);
        w.p_anim_num("EmissiveFactor", 1.0);
        w.p_color("SpecularColor", [1.0; 3]);
        w.p_anim_num("SpecularFactor", 0.5);
        w.p_anim_num("ShininessExponent", shin);
        w.p_anim_num("ReflectionFactor", m.metallic as f64);
        w.p_color("TransparentColor", [1.0; 3]);
        w.p_anim_num("TransparencyFactor", 1.0 - m.base_color[3] as f64);
        w.p_anim_num("Opacity", m.base_color[3] as f64);
        w.end_node(pm, true);
    }
    w.end_node(mm, true);
}

fn write_camera_attr(w: &mut BinWriter, id: i64, name: &str, c: &Camera, aspect: f32) {
    let mut am = w.begin_node("NodeAttribute");
    w.prop_i64(&mut am, id);
    w.prop_named(&mut am, name, "NodeAttribute");
    w.prop_str(&mut am, "Camera");
    w.finish_props(&mut am);
    {
        let mut pm = w.begin_node("Properties70");
        w.finish_props(&mut pm);
        w.p_vec("Position", "Vector", "", "A", [0.0; 3]);
        w.p_vec("UpVector", "Vector", "", "A", [0.0, 1.0, 0.0]);
        w.p_vec("InterestPosition", "Vector", "", "A", [0.0; 3]);
        w.p_num("FilmWidth", c.sensor_width as f64 / 25.4);
        w.p_num("FilmHeight", c.sensor_height as f64 / 25.4);
        w.p_enum("ApertureMode", 3);
        w.p_num("FocalLength", c.focal_length(aspect) as f64);
        w.p_num("NearPlane", c.near as f64);
        w.p_num("FarPlane", c.far as f64);
        w.p_num("AspectWidth", aspect as f64);
        w.p_num("AspectHeight", 1.0);
        if let Some(o) = c.ortho_scale {
            w.p_enum("CameraProjectionType", 1);
            w.p_num("OrthoZoom", o as f64 / 2.0);
        }
        w.end_node(pm, true);
    }
    w.leaf_str("TypeFlags", "Camera");
    w.leaf_i32("GeometryVersion", 124);
    w.end_node(am, true);
}

fn write_light_attr(w: &mut BinWriter, id: i64, name: &str, l: &Light) {
    let (ty, intensity) = match l.kind {
        LightKind::Point => (0, l.power / 10.0),
        LightKind::Sun => (1, l.power * 100.0),
        LightKind::Spot { .. } => (2, l.power / 10.0),
        LightKind::Area { .. } => (3, l.power / 10.0),
    };
    let mut am = w.begin_node("NodeAttribute");
    w.prop_i64(&mut am, id);
    w.prop_named(&mut am, name, "NodeAttribute");
    w.prop_str(&mut am, "Light");
    w.finish_props(&mut am);
    {
        let mut pm = w.begin_node("Properties70");
        w.finish_props(&mut pm);
        w.p_enum("LightType", ty);
        w.p_color("Color", [l.color.x as f64, l.color.y as f64, l.color.z as f64]);
        w.p_anim_num("Intensity", intensity as f64);
        w.p_int("CastShadows", l.cast_shadow as i32);
        if let LightKind::Spot { angle, blend } = l.kind {
            let outer = (angle as f64).to_degrees();
            w.p_anim_num("OuterAngle", outer);
            w.p_anim_num("InnerAngle", outer * (1.0 - blend as f64));
        }
        w.end_node(pm, true);
    }
    w.leaf_str("TypeFlags", "Light");
    w.leaf_i32("GeometryVersion", 124);
    w.end_node(am, true);
}

pub fn export(scene: &Scene) -> Vec<u8> {
    let axes = export_axes();
    let axes_inv = axes.inverse();
    let conj = |l: &Mat4| axes * *l * axes_inv;
    let mut ids = Ids(1_000_000);
    let mut obj_w = BinWriter::with_capacity(65_536);
    let mut conn_w = BinWriter::with_capacity(4_096);
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    let count = |c: &mut Vec<(&'static str, usize)>, k: &'static str| match c.iter_mut().find(|x| x.0 == k) {
        Some(x) => x.1 += 1,
        None => c.push((k, 1)),
    };
    let aspect = 16.0 / 9.0;

    let mut obj_root = obj_w.begin_node("Objects");
    obj_w.finish_props(&mut obj_root);
    let mut conn_root = conn_w.begin_node("Connections");
    conn_w.finish_props(&mut conn_root);

    // Materials (by scene index) and their textures.
    let mut mat_id: Vec<Option<i64>> = vec![None; scene.materials.len()];
    let used: Vec<usize> = {
        let mut u: Vec<usize> = scene
            .objects
            .iter()
            .filter(|o| matches!(o.data, ObjectData::Mesh(_)))
            .flat_map(|o| o.materials.iter().copied())
            .filter(|&m| m < scene.materials.len())
            .collect();
        u.sort_unstable();
        u.dedup();
        u
    };
    let mut tex_of_image: Vec<Option<i64>> = vec![None; scene.images.len()];
    for &mi in &used {
        let m = &scene.materials[mi];
        let id = ids.next();
        write_material(&mut obj_w, id, m);
        count(&mut counts, "Material");
        mat_id[mi] = Some(id);
        if let Some(img) = m.base_color_texture.filter(|&i| i < scene.images.len()) {
            let tid = match tex_of_image[img] {
                Some(t) => t,
                None => {
                    let image = &scene.images[img];
                    let file: Cow<'_, str> = if image.name.to_ascii_lowercase().ends_with(".png") {
                        Cow::Borrowed(&image.name)
                    } else {
                        Cow::Owned(format!("{}.png", image.name))
                    };
                    let (vid, tid) = (ids.next(), ids.next());
                    {
                        let mut vm = obj_w.begin_node("Video");
                        obj_w.prop_i64(&mut vm, vid);
                        obj_w.prop_named(&mut vm, &image.name, "Video");
                        obj_w.prop_str(&mut vm, "Clip");
                        obj_w.finish_props(&mut vm);
                        obj_w.leaf_str("Type", "Clip");
                        {
                            let mut pm = obj_w.begin_node("Properties70");
                            obj_w.finish_props(&mut pm);
                            let mut pp = obj_w.begin_node("P");
                            obj_w.prop_str(&mut pp, "Path");
                            obj_w.prop_str(&mut pp, "KString");
                            obj_w.prop_str(&mut pp, "XRefUrl");
                            obj_w.prop_str(&mut pp, "");
                            obj_w.prop_str(&mut pp, &file);
                            obj_w.end_node(pp, false);
                            obj_w.end_node(pm, true);
                        }
                        obj_w.leaf_i32("UseMipMap", 0);
                        obj_w.leaf_str("Filename", &file);
                        obj_w.leaf_str("RelativeFilename", &file);
                        let png = encode_png(image);
                        obj_w.leaf_raw("Content", &png);
                        obj_w.end_node(vm, true);
                    }
                    {
                        let mut tm = obj_w.begin_node("Texture");
                        obj_w.prop_i64(&mut tm, tid);
                        obj_w.prop_named(&mut tm, &image.name, "Texture");
                        obj_w.prop_str(&mut tm, "");
                        obj_w.finish_props(&mut tm);
                        obj_w.leaf_str("Type", "TextureVideoClip");
                        obj_w.leaf_i32("Version", 202);
                        obj_w.leaf_named("TextureName", &image.name, "Texture");
                        obj_w.leaf_named("Media", &image.name, "Video");
                        obj_w.leaf_str("FileName", &file);
                        obj_w.leaf_str("RelativeFilename", &file);
                        {
                            let mut um = obj_w.begin_node("ModelUVTranslation");
                            obj_w.prop_f64(&mut um, 0.0);
                            obj_w.prop_f64(&mut um, 0.0);
                            obj_w.end_node(um, false);
                        }
                        {
                            let mut sm = obj_w.begin_node("ModelUVScaling");
                            obj_w.prop_f64(&mut sm, 1.0);
                            obj_w.prop_f64(&mut sm, 1.0);
                            obj_w.end_node(sm, false);
                        }
                        obj_w.leaf_str("Texture_Alpha_Source", "None");
                        {
                            let mut cm = obj_w.begin_node("Cropping");
                            for _ in 0..4 {
                                obj_w.prop_i32(&mut cm, 0);
                            }
                            obj_w.end_node(cm, false);
                        }
                        obj_w.end_node(tm, true);
                    }
                    count(&mut counts, "Video");
                    count(&mut counts, "Texture");
                    conn_w.conn(vid, tid);
                    tex_of_image[img] = Some(tid);
                    tid
                }
            };
            conn_w.conn_prop(tid, id, "DiffuseColor");
        }
    }

    // Models.
    let n_objs = scene.objects.len();
    let mut obj_id: Vec<i64> = Vec::with_capacity(n_objs);
    let mut fix_of: Vec<Option<Mat4>> = vec![None; n_objs];
    let mut bones_of: Vec<Option<Vec<(i64, Mat4)>>> = vec![None; n_objs];
    let mut pose_entries: Vec<(i64, Mat4)> = Vec::new();
    for (oi, o) in scene.objects.iter().enumerate() {
        obj_id.push(ids.next());
        match o.data {
            ObjectData::Camera(_) => {
                fix_of[oi] = Some(axes_inv * cam_fix());
            }
            ObjectData::Light(_) => {
                fix_of[oi] = Some(axes_inv * light_fix());
            }
            ObjectData::Armature(ai) => {
                let w = scene.world_matrix(oi);
                ensure_bones(&mut bones_of, oi, &scene.armatures[ai], &w, &mut ids, &conj);
            }
            _ => {}
        }
    }
    for (oi, o) in scene.objects.iter().enumerate() {
        let id = obj_id[oi];
        let mut local = o.transform.matrix();
        if o.parent_type != ParentType::Bone {
            if let Some(f) = o.parent.and_then(|p| fix_of.get(p).copied().flatten()) {
                local = f * local;
            }
        }
        if o.parent_type == ParentType::Bone && !o.parent_bone.is_empty() {
            if let Some(ObjectData::Armature(ai)) = o.parent.map(|p| &scene.objects[p].data) {
                if let Some(b) = scene.armatures.get(*ai).and_then(|a| a.find(&o.parent_bone).map(|bi| &a.bones[bi])) {
                    local = Mat4::translation(Vec3::Y * b.length()) * local;
                }
            }
        }
        if let Some(f) = fix_of[oi] {
            local = local * f.inverse();
        }
        let local_f = conj(&local);
        let kind = match o.data {
            ObjectData::Mesh(_) => "Mesh",
            ObjectData::Camera(_) => "Camera",
            ObjectData::Light(_) => "Light",
            _ => "Null",
        };
        write_model(&mut obj_w, id, &o.name, kind, &local_f);
        count(&mut counts, "Model");
        let parent_id = match (o.parent_type, o.parent) {
            (ParentType::Bone, Some(p)) => match (&scene.objects[p].data, bones_of.get(p).and_then(|b| b.as_ref())) {
                (ObjectData::Armature(ai), Some(b)) => scene.armatures[*ai].find(&o.parent_bone).map_or(obj_id[p], |bi| b[bi].0),
                _ => obj_id.get(p).copied().unwrap_or(0),
            },
            (_, Some(p)) => obj_id.get(p).copied().unwrap_or(0),
            _ => 0,
        };
        conn_w.conn(id, parent_id);
        match &o.data {
            ObjectData::Mesh(mi) => {
                let mi = *mi;
                let has_non_arm_mod = o.modifiers.iter().any(|m| !matches!(m, Modifier::Armature { .. }));
                let owned_mesh;
                let mesh: &Mesh = if !has_non_arm_mod && scene.meshes[mi].shape_keys.len() <= 1 {
                    &scene.meshes[mi]
                } else {
                    let stack: Vec<Modifier> = o.modifiers.iter().filter(|m| !matches!(m, Modifier::Armature { .. })).cloned().collect();
                    owned_mesh = scene.apply_modifiers(oi, &scene.meshes[mi], &stack);
                    &owned_mesh
                };
                let gid = ids.next();
                let gname = scene.mesh_names.get(mi).map(String::as_str).unwrap_or(o.name.as_str());
                write_geometry(&mut obj_w, gid, gname, mesh);
                count(&mut counts, "Geometry");
                conn_w.conn(gid, id);
                for &m in &o.materials {
                    if let Some(mid) = mat_id.get(m).copied().flatten() {
                        conn_w.conn(mid, id);
                    }
                }
                // Skin (single-pass vertex weight bucketing).
                if let Some(ao) = o.modifiers.iter().find_map(|m| match m {
                    Modifier::Armature { object, .. } => scene.find_object(object),
                    _ => None,
                }) {
                    if let ObjectData::Armature(ai) = scene.objects[ao].data {
                        let arm = &scene.armatures[ai];
                        let arm_world = scene.world_matrix(ao);
                        let mesh_world = scene.world_matrix(oi);
                        let mesh_world_f = conj(&mesh_world);
                        let bone_ids = ensure_bones(&mut bones_of, ao, arm, &arm_world, &mut ids, &conj).clone();
                        let skin = ids.next();
                        {
                            let mut dm = obj_w.begin_node("Deformer");
                            obj_w.prop_i64(&mut dm, skin);
                            obj_w.prop_named(&mut dm, &o.name, "Deformer");
                            obj_w.prop_str(&mut dm, "Skin");
                            obj_w.finish_props(&mut dm);
                            obj_w.leaf_i32("Version", 101);
                            obj_w.leaf_f64("Link_DeformAcuracy", 50.0);
                            obj_w.end_node(dm, true);
                        }
                        count(&mut counts, "Deformer");
                        conn_w.conn(skin, gid);
                        pose_entries.push((id, mesh_world_f));

                        let mut vg_to_slot: Vec<Option<usize>> = vec![None; mesh.vertex_groups.len()];
                        let mut active_bones: Vec<usize> = Vec::new();
                        for (bi, b) in arm.bones.iter().enumerate() {
                            if let Some(vg) = mesh.vertex_group_index(&b.name) {
                                let slot = active_bones.len();
                                active_bones.push(bi);
                                if vg < vg_to_slot.len() {
                                    vg_to_slot[vg] = Some(slot);
                                }
                            }
                        }
                        let mut ix_buckets: Vec<Vec<u8>> = vec![Vec::new(); active_bones.len()];
                        let mut ws_buckets: Vec<Vec<u8>> = vec![Vec::new(); active_bones.len()];
                        let mut cnt_buckets: Vec<usize> = vec![0; active_bones.len()];
                        let mut last_v: Vec<usize> = vec![usize::MAX; active_bones.len()];
                        for (v, vw) in mesh.weights.iter().take(mesh.positions.len()).enumerate() {
                            for &(g, w) in vw {
                                let gi = g as usize;
                                if let Some(slot) = vg_to_slot.get(gi).copied().flatten() {
                                    if last_v[slot] != v {
                                        last_v[slot] = v;
                                        if w > 0.0 {
                                            ix_buckets[slot].extend_from_slice(&(v as i32).to_le_bytes());
                                            ws_buckets[slot].extend_from_slice(&(w as f64).to_le_bytes());
                                            cnt_buckets[slot] += 1;
                                        }
                                    }
                                }
                            }
                        }
                        for (slot, &bi) in active_bones.iter().enumerate() {
                            let b = &arm.bones[bi];
                            let cl = ids.next();
                            let (bid, bworld) = bone_ids[bi];
                            let mut cm = obj_w.begin_node("Deformer");
                            obj_w.prop_i64(&mut cm, cl);
                            obj_w.prop_named(&mut cm, &b.name, "SubDeformer");
                            obj_w.prop_str(&mut cm, "Cluster");
                            obj_w.finish_props(&mut cm);
                            obj_w.leaf_i32("Version", 100);
                            obj_w.leaf_str("UserData", "");
                            {
                                let mut im = obj_w.begin_node("Indexes");
                                obj_w.prop_arr_from_slice(&mut im, b'i', cnt_buckets[slot], &ix_buckets[slot]);
                                obj_w.end_node(im, false);
                            }
                            {
                                let mut wm = obj_w.begin_node("Weights");
                                obj_w.prop_arr_from_slice(&mut wm, b'd', cnt_buckets[slot], &ws_buckets[slot]);
                                obj_w.end_node(wm, false);
                            }
                            obj_w.leaf_mat4("Transform", &(bworld.inverse() * mesh_world_f));
                            obj_w.leaf_mat4("TransformLink", &bworld);
                            obj_w.end_node(cm, true);
                            count(&mut counts, "Deformer");
                            conn_w.conn(cl, skin);
                            conn_w.conn(bid, cl);
                        }
                    }
                }
            }
            ObjectData::Camera(c) => {
                let aid = ids.next();
                write_camera_attr(&mut obj_w, aid, &o.name, c, aspect);
                count(&mut counts, "NodeAttribute");
                conn_w.conn(aid, id);
            }
            ObjectData::Light(l) => {
                let aid = ids.next();
                write_light_attr(&mut obj_w, aid, &o.name, l);
                count(&mut counts, "NodeAttribute");
                conn_w.conn(aid, id);
            }
            _ => {}
        }
    }

    // Bone models (rest pose), parented bone to bone, roots to the armature.
    for (ao, bones_opt) in bones_of.iter().enumerate() {
        let Some(bones) = bones_opt.as_ref() else { continue };
        let ObjectData::Armature(ai) = scene.objects[ao].data else { continue };
        let arm = &scene.armatures[ai];
        let arm_world_f = conj(&scene.world_matrix(ao));
        for (bi, b) in arm.bones.iter().enumerate() {
            let (bid, world) = bones[bi];
            let parent_world = b.parent.map_or(arm_world_f, |p| bones[p].1);
            let local = parent_world.inverse() * world;
            write_model(&mut obj_w, bid, &b.name, "LimbNode", &local);
            count(&mut counts, "Model");
            let aid = ids.next();
            {
                let mut am = obj_w.begin_node("NodeAttribute");
                obj_w.prop_i64(&mut am, aid);
                obj_w.prop_named(&mut am, &b.name, "NodeAttribute");
                obj_w.prop_str(&mut am, "LimbNode");
                obj_w.finish_props(&mut am);
                {
                    let mut pm = obj_w.begin_node("Properties70");
                    obj_w.finish_props(&mut pm);
                    obj_w.p_num("Size", (b.length() * 100.0) as f64);
                    obj_w.end_node(pm, true);
                }
                obj_w.leaf_str("TypeFlags", "Skeleton");
                obj_w.end_node(am, true);
            }
            count(&mut counts, "NodeAttribute");
            conn_w.conn(aid, bid);
            conn_w.conn(bid, b.parent.map_or(obj_id[ao], |p| bones[p].0));
            pose_entries.push((bid, world));
        }
    }
    if !pose_entries.is_empty() {
        let pid = ids.next();
        let n = pose_entries.len();
        let mut pm = obj_w.begin_node("Pose");
        obj_w.prop_i64(&mut pm, pid);
        obj_w.prop_named(&mut pm, "BindPose", "Pose");
        obj_w.prop_str(&mut pm, "BindPose");
        obj_w.finish_props(&mut pm);
        obj_w.leaf_str("Type", "BindPose");
        obj_w.leaf_i32("Version", 100);
        obj_w.leaf_i32("NbPoseNodes", n as i32);
        for (nid, mat) in &pose_entries {
            let mut pn = obj_w.begin_node("PoseNode");
            obj_w.finish_props(&mut pn);
            obj_w.leaf_i64("Node", *nid);
            obj_w.leaf_mat4("Matrix", mat);
            obj_w.end_node(pn, true);
        }
        obj_w.end_node(pm, true);
        count(&mut counts, "Pose");
    }

    let obj_has_children = obj_w.out.len() > obj_root.pstart;
    obj_w.end_node(obj_root, obj_has_children);
    let conn_has_children = conn_w.out.len() > conn_root.pstart;
    conn_w.end_node(conn_root, conn_has_children);

    // Assemble final FBX 7.4 binary file.
    let version = 7400u32;
    let mut main = BinWriter::with_capacity(obj_w.out.len() + conn_w.out.len() + 4096);
    main.out.extend_from_slice(tree::BINARY_MAGIC);
    main.out.extend_from_slice(&version.to_le_bytes());

    // FBXHeaderExtension.
    {
        let mut hm = main.begin_node("FBXHeaderExtension");
        main.finish_props(&mut hm);
        main.leaf_i32("FBXHeaderVersion", 1003);
        main.leaf_i32("FBXVersion", 7400);
        main.leaf_i32("EncryptionType", 0);
        {
            let mut ts = main.begin_node("CreationTimeStamp");
            main.finish_props(&mut ts);
            main.leaf_i32("Version", 1000);
            main.leaf_i32("Year", 1970);
            main.leaf_i32("Month", 1);
            main.leaf_i32("Day", 1);
            main.leaf_i32("Hour", 10);
            main.leaf_i32("Minute", 0);
            main.leaf_i32("Second", 0);
            main.leaf_i32("Millisecond", 0);
            main.end_node(ts, true);
        }
        main.leaf_str("Creator", "Polyamour (SexOS) FBX 7.4 writer");
        main.end_node(hm, true);
    }
    if let tree::Prop::Raw(fid) = tree::file_id() {
        main.leaf_raw("FileId", &fid);
    }
    main.leaf_str("CreationTime", "1970-01-01 10:00:00:000");
    main.leaf_str("Creator", "Polyamour (SexOS) FBX 7.4 writer");

    // GlobalSettings.
    let fps = if scene.fps > 0.0 { scene.fps as f64 } else { 24.0 };
    let ticks = |f: i32| (f as f64 / fps * 46_186_158_000.0) as i64;
    {
        let mut gsm = main.begin_node("GlobalSettings");
        main.finish_props(&mut gsm);
        main.leaf_i32("Version", 1000);
        {
            let mut pm = main.begin_node("Properties70");
            main.finish_props(&mut pm);
            main.p_int("UpAxis", 1);
            main.p_int("UpAxisSign", 1);
            main.p_int("FrontAxis", 2);
            main.p_int("FrontAxisSign", 1);
            main.p_int("CoordAxis", 0);
            main.p_int("CoordAxisSign", 1);
            main.p_int("OriginalUpAxis", 2);
            main.p_int("OriginalUpAxisSign", 1);
            main.p_num("UnitScaleFactor", 100.0);
            main.p_num("OriginalUnitScaleFactor", 100.0);
            main.p_enum("TimeMode", 14);
            {
                let mut pp = main.begin_node("P");
                main.prop_str(&mut pp, "TimeSpanStart");
                main.prop_str(&mut pp, "KTime");
                main.prop_str(&mut pp, "Time");
                main.prop_str(&mut pp, "");
                main.prop_i64(&mut pp, ticks(scene.frame_start));
                main.end_node(pp, false);
            }
            {
                let mut pp = main.begin_node("P");
                main.prop_str(&mut pp, "TimeSpanStop");
                main.prop_str(&mut pp, "KTime");
                main.prop_str(&mut pp, "Time");
                main.prop_str(&mut pp, "");
                main.prop_i64(&mut pp, ticks(scene.frame_end));
                main.end_node(pp, false);
            }
            main.p_num("CustomFrameRate", fps);
            main.end_node(pm, true);
        }
        main.end_node(gsm, true);
    }

    // Documents.
    let doc_id = ids.next();
    {
        let mut dm = main.begin_node("Documents");
        main.finish_props(&mut dm);
        main.leaf_i32("Count", 1);
        {
            let mut d = main.begin_node("Document");
            main.prop_i64(&mut d, doc_id);
            main.prop_str(&mut d, "Scene");
            main.prop_str(&mut d, "Scene");
            main.finish_props(&mut d);
            {
                let mut pm = main.begin_node("Properties70");
                main.finish_props(&mut pm);
                {
                    let mut pp = main.begin_node("P");
                    main.prop_str(&mut pp, "SourceObject");
                    main.prop_str(&mut pp, "object");
                    main.prop_str(&mut pp, "");
                    main.prop_str(&mut pp, "");
                    main.end_node(pp, false);
                }
                main.p_str("ActiveAnimStackName", "");
                main.end_node(pm, true);
            }
            main.leaf_i64("RootNode", 0);
            main.end_node(d, true);
        }
        main.end_node(dm, true);
    }

    // References.
    {
        let rm = main.begin_node("References");
        main.end_node(rm, false);
    }

    // Definitions.
    let total: usize = counts.iter().map(|c| c.1).sum::<usize>() + 1;
    {
        let mut defm = main.begin_node("Definitions");
        main.finish_props(&mut defm);
        main.leaf_i32("Version", 100);
        main.leaf_i32("Count", total as i32);
        {
            let mut ot = main.begin_node("ObjectType");
            main.prop_str(&mut ot, "GlobalSettings");
            main.finish_props(&mut ot);
            main.leaf_i32("Count", 1);
            main.end_node(ot, true);
        }
        for &(k, n) in &counts {
            let mut ot = main.begin_node("ObjectType");
            main.prop_str(&mut ot, k);
            main.finish_props(&mut ot);
            main.leaf_i32("Count", n as i32);
            main.end_node(ot, true);
        }
        main.end_node(defm, true);
    }

    // Objects & Connections (shifted to final file offsets).
    main.append_shifted(obj_w);
    main.append_shifted(conn_w);

    // Takes.
    {
        let mut tm = main.begin_node("Takes");
        main.finish_props(&mut tm);
        main.leaf_str("Current", "");
        main.end_node(tm, true);
    }

    // Footer.
    main.out.extend_from_slice(&[0u8; 13]);
    main.out.extend_from_slice(&FOOT_ID);
    main.out.extend_from_slice(&[0u8; 4]);
    let pad = (16 - main.out.len() % 16) % 16;
    main.out.extend(std::iter::repeat_n(0u8, if pad == 0 { 16 } else { pad }));
    main.out.extend_from_slice(&version.to_le_bytes());
    main.out.extend_from_slice(&[0u8; 120]);
    main.out.extend_from_slice(&FOOT_MAGIC);
    main.out
}

fn ensure_bones<'a>(
    bones_of: &'a mut [Option<Vec<(i64, Mat4)>>],
    ao: usize,
    arm: &Armature,
    arm_world: &Mat4,
    ids: &mut Ids,
    conj: &dyn Fn(&Mat4) -> Mat4,
) -> &'a Vec<(i64, Mat4)> {
    if bones_of[ao].is_none() {
        bones_of[ao] = Some(arm.bones.iter().map(|b| (ids.next(), conj(&(*arm_world * b.rest_matrix())))).collect());
    }
    bones_of[ao].as_ref().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{self, no_files};

    fn approx_m(a: &Mat4, b: &Mat4, eps: f32) -> bool {
        a.to_cols_array().iter().zip(b.to_cols_array()).all(|(x, y)| (x - y).abs() < eps)
    }

    fn sample_scene() -> Scene {
        let mut sc = Scene::default();
        sc.objects.clear();
        let red = sc.add_material(Material { name: "Red".into(), base_color: [0.8, 0.1, 0.1, 1.0], metallic: 0.25, roughness: 0.4, ..Default::default() });
        let mut img = crate::scene::Image::new("checker", 2, 2);
        img.pixels = vec![[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]];
        sc.images.push(img);
        let tex = sc.add_material(Material { name: "Checker".into(), base_color_texture: Some(sc.images.len() - 1), ..Default::default() });
        let mut cube = crate::primitives::cube(2.0);
        for (i, f) in cube.faces.iter_mut().enumerate() {
            f.material = (i % 2) as u16;
            f.smooth = i < 3;
        }
        let c = sc.add_mesh_object("Cube", cube);
        sc.objects[c].materials = vec![red, tex];
        sc.objects[c].transform = Transform { location: Vec3::new(1.0, 2.0, 3.0), rotation: Quat::from_euler_xyz(0.3, -0.2, 0.9), scale: Vec3::new(1.0, 2.0, 0.5) };
        let mut e = Object::new("Empty", ObjectData::Empty);
        e.parent = Some(c);
        e.transform.location = Vec3::new(0.0, 0.0, 1.5);
        e.transform.rotation = Quat::from_euler_xyz(0.0, 0.0, 0.7);
        sc.add_object(e);
        let mut cam = Object::new("Camera", ObjectData::Camera(Camera::default()));
        cam.transform.location = Vec3::new(7.0, -6.0, 5.0);
        cam.transform.rotation = Quat::from_euler_xyz(1.1, 0.0, 0.8);
        let cam_i = sc.add_object(cam);
        let mut tag = Object::new("CamTag", ObjectData::Empty);
        tag.parent = Some(cam_i);
        tag.transform.location = Vec3::new(0.0, 0.5, -1.0);
        sc.add_object(tag);
        let mut l = Object::new("Spot", ObjectData::Light(Light { kind: LightKind::Spot { angle: 0.8, blend: 0.25 }, power: 500.0, color: Vec3::new(1.0, 0.9, 0.7), ..Default::default() }));
        l.transform.location = Vec3::new(-3.0, 1.0, 4.0);
        l.transform.rotation = Quat::from_euler_xyz(0.4, 0.2, -0.3);
        sc.add_object(l);
        sc
    }

    #[test]
    fn round_trip_scene() {
        let sc = sample_scene();
        let bytes = export(&sc);
        assert_eq!(Format::sniff(&bytes), Some(Format::Fbx));
        let back = io::import(&bytes, Format::Fbx, &no_files).unwrap();
        assert_eq!(back.objects.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["Cube", "Empty", "Camera", "CamTag", "Spot"]);
        for (i, o) in sc.objects.iter().enumerate() {
            let j = back.find_object(&o.name).unwrap();
            assert!(approx_m(&sc.world_matrix(i), &back.world_matrix(j), 1e-4), "{} moved:\n{:?}\n{:?}", o.name, sc.world_matrix(i), back.world_matrix(j));
        }
        let cube = back.find_object("Cube").unwrap();
        let ObjectData::Mesh(m) = back.objects[cube].data else { panic!() };
        let (a, b) = (&sc.meshes[0], &back.meshes[m]);
        assert_eq!((a.positions.len(), a.faces.len()), (b.positions.len(), b.faces.len()));
        for (fa, fb) in a.faces.iter().zip(&b.faces) {
            assert_eq!(fa.verts, fb.verts);
            assert_eq!(fa.material, fb.material);
            assert_eq!(fa.smooth, fb.smooth);
            for (ua, ub) in fa.uvs.iter().zip(&fb.uvs) {
                assert!((ua.x - ub.x).abs() < 1e-6 && (ua.y - ub.y).abs() < 1e-6);
            }
        }
        for (pa, pb) in a.positions.iter().zip(&b.positions) {
            assert!(pa.approx_eq(*pb, 1e-5));
        }
        let mats: Vec<&Material> = back.objects[cube].materials.iter().map(|&i| &back.materials[i]).collect();
        assert_eq!(mats[0].name, "Red");
        assert!((mats[0].base_color[0] - 0.8).abs() < 1e-5 && (mats[0].metallic - 0.25).abs() < 1e-5 && (mats[0].roughness - 0.4).abs() < 1e-3);
        let img = mats[1].base_color_texture.expect("embedded texture");
        assert_eq!((back.images[img].width, back.images[img].height), (2, 2));
        let ObjectData::Camera(c) = &back.objects[back.find_object("Camera").unwrap()].data else { panic!() };
        assert!((c.fov_y - Camera::default().fov_y).abs() < 1e-4);
        let ObjectData::Light(l) = &back.objects[back.find_object("Spot").unwrap()].data else { panic!() };
        assert!(matches!(l.kind, LightKind::Spot { angle, blend } if (angle - 0.8).abs() < 1e-4 && (blend - 0.25).abs() < 1e-4));
        assert!((l.power - 500.0).abs() < 1e-2);
    }

    fn skin_scene() -> (Scene, usize) {
        let mut sc = Scene::default();
        sc.objects.clear();
        let mut arm = Armature::default();
        let root = arm.add_bone(Bone::new("Root", Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)));
        let mut tip = Bone::new("Tip", Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 2.0));
        tip.parent = Some(root);
        arm.add_bone(tip);
        let ai = sc.add_armature("Rig", arm);
        let mut ao = Object::new("Rig", ObjectData::Armature(ai));
        ao.transform.location = Vec3::new(2.0, 0.0, 0.0);
        let ao = sc.add_object(ao);
        let mut mesh = crate::primitives::cylinder(8, 0.3, 2.0);
        mesh.transform(&Mat4::translation(Vec3::new(0.0, 0.0, 1.0)));
        let (g0, g1) = (mesh.add_vertex_group("Root"), mesh.add_vertex_group("Tip"));
        for v in 0..mesh.positions.len() {
            let w = (mesh.positions[v].z / 2.0).clamp(0.0, 1.0);
            mesh.set_weight(v, g0, 1.0 - w);
            mesh.set_weight(v, g1, w);
        }
        let mo = sc.add_mesh_object("Body", mesh);
        let mut md = Modifier::with_defaults("Armature").unwrap();
        if let Modifier::Armature { object, .. } = &mut md {
            *object = "Rig".into();
        }
        sc.objects[mo].modifiers.push(md);
        sc.objects[mo].parent = Some(ao);
        sc.objects[mo].parent_type = ParentType::Armature;
        sc.objects[mo].transform.location = Vec3::new(-2.0, 0.0, 0.0);

        (sc, mo)
    }

    #[test]
    fn round_trip_skin() {
        let (sc, mo) = skin_scene();
        let back = io::import(&export(&sc), Format::Fbx, &no_files).unwrap();
        let rig = back.find_object("Rig").unwrap();
        let ObjectData::Armature(bai) = back.objects[rig].data else { panic!("Rig is not an armature") };
        let barm = &back.armatures[bai];
        assert_eq!(barm.bones.len(), 2);
        let tipb = &barm.bones[barm.find("Tip").unwrap()];
        assert_eq!(tipb.parent, barm.find("Root"));
        let world = back.world_matrix(rig);
        assert!(world.transform_point(tipb.head).approx_eq(Vec3::new(2.0, 0.0, 1.0), 1e-4), "{:?}", world.transform_point(tipb.head));
        let body = back.find_object("Body").unwrap();
        assert_eq!(back.objects[body].parent, Some(rig));
        assert!(back.objects[body].modifiers.iter().any(|m| matches!(m, Modifier::Armature { object, .. } if object == "Rig")));
        assert!(approx_m(&sc.world_matrix(mo), &back.world_matrix(body), 1e-4));
        let ObjectData::Mesh(bm) = back.objects[body].data else { panic!() };
        let (a, b) = (&sc.meshes[0], &back.meshes[bm]);
        for v in 0..a.positions.len() {
            for name in ["Root", "Tip"] {
                let wa = a.weight(v, a.vertex_group_index(name).unwrap());
                let wb = b.vertex_group_index(name).map_or(0.0, |g| b.weight(v, g));
                assert!((wa - wb).abs() < 1e-5, "vertex {v} {name}: {wa} vs {wb}");
            }
        }
    }

    #[test]
    fn ascii_z_up_centimetres_with_pivots() {
        // Z-up, centimetres, a PreRotation and a geometric offset.
        let text = r#"; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7400
}
GlobalSettings:  {
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",2
		P: "UpAxisSign", "int", "Integer", "",1
		P: "FrontAxis", "int", "Integer", "",1
		P: "FrontAxisSign", "int", "Integer", "",-1
		P: "CoordAxis", "int", "Integer", "",0
		P: "CoordAxisSign", "int", "Integer", "",1
		P: "UnitScaleFactor", "double", "Number", "",1
	}
}
Objects:  {
	Geometry: 10, "Geometry::Tri", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,100,0,0,0,100,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		LayerElementUV: 0 {
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *4 {
				a: 0,0,1,1
			}
			UVIndex: *3 {
				a: 0,1,0
			}
		}
	}
	Model: 20, "Model::Tri", "Mesh" {
		Properties70:  {
			P: "PreRotation", "Vector3D", "Vector", "",0,0,90
			P: "Lcl Translation", "Lcl Translation", "", "A",100,0,0
			P: "GeometricTranslation", "Vector3D", "Vector", "",0,0,50
		}
	}
}
Connections:  {
	C: "OO",20,0
	C: "OO",10,20
}
"#;
        let sc = io::import(text.as_bytes(), Format::Fbx, &no_files).unwrap();
        assert_eq!(sc.objects.len(), 1);
        let (m, _) = sc.world_mesh(0).unwrap();
        // Metres; the +90° Z pre-rotation turns file +X into scene +Y.
        assert!(m.positions[0].approx_eq(Vec3::new(1.0, 0.0, 0.5), 1e-5), "{:?}", m.positions[0]);
        assert!(m.positions[1].approx_eq(Vec3::new(1.0, 1.0, 0.5), 1e-5), "{:?}", m.positions[1]);
        assert!(m.positions[2].approx_eq(Vec3::new(0.0, 0.0, 0.5), 1e-5), "{:?}", m.positions[2]);
        assert_eq!(m.faces[0].uvs[1], Vec2::new(1.0, 1.0));
    }

    #[test]
    fn child_listed_before_its_camera_and_cm_clip_planes() {
        // The child Model comes before its camera parent in Objects.
        let text = r#"; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7400
}
Objects:  {
	Model: 2, "Model::Tag", "Null" {
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",100,0,0
		}
	}
	NodeAttribute: 3, "NodeAttribute::Cam", "Camera" {
		Properties70:  {
			P: "NearPlane", "double", "Number", "",10
			P: "FarPlane", "double", "Number", "",5000
		}
	}
	Model: 1, "Model::Cam", "Camera" {
	}
}
Connections:  {
	C: "OO",1,0
	C: "OO",3,1
	C: "OO",2,1
}
"#;
        let sc = io::import(text.as_bytes(), Format::Fbx, &no_files).unwrap();
        let tag = sc.find_object("Tag").unwrap();
        let cam = sc.find_object("Cam").unwrap();
        // File +X (camera look axis, Y-up file) at 1 m is scene +X at 1 m.
        assert!(sc.world_matrix(tag).translation_part().approx_eq(Vec3::new(1.0, 0.0, 0.0), 1e-5), "{:?}", sc.world_matrix(tag).translation_part());
        let ObjectData::Camera(c) = &sc.objects[cam].data else { panic!() };
        assert!((c.near - 0.1).abs() < 1e-6 && (c.far - 50.0).abs() < 1e-4);
    }

    /// Set FBX_OUT to a folder to write sample exports there (for checking with other tools).
    #[test]
    #[ignore]
    fn write_samples() {
        let Ok(dir) = std::env::var("FBX_OUT") else { return };
        std::fs::write(format!("{dir}/scene.fbx"), export(&sample_scene())).unwrap();
        let mut sc = sample_scene();
        sc.objects.truncate(1);
        sc.add_mesh_object("Monkey", crate::primitives::monkey());
        std::fs::write(format!("{dir}/mesh.fbx"), export(&sc)).unwrap();
        std::fs::write(format!("{dir}/skin.fbx"), export(&skin_scene().0)).unwrap();
    }

    #[test]
    fn rejects_fbx6() {
        let text = "; FBX 6.1.0 project file\nFBXHeaderExtension:  {\n\tFBXVersion: 6100\n}\nObjects:  {\n}\n";
        assert!(matches!(io::import(text.as_bytes(), Format::Fbx, &no_files), Err(IoError::Unsupported { .. })));
    }

    /// Set FBX_SAMPLES to a folder of .fbx files to print what import makes of them.
    #[test]
    #[ignore]
    fn probe_samples() {
        let Ok(dir) = std::env::var("FBX_SAMPLES") else { return };
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            let bytes = std::fs::read(&p).unwrap();
            let doc = tree::parse(&bytes);
            match io::import(&bytes, Format::Fbx, &no_files) {
                Ok(sc) => {
                    eprintln!("{}: v{} {} objects, {} meshes, {} materials, {} images, {} armatures", p.display(), doc.as_ref().map_or(0, |d| d.version), sc.objects.len(), sc.meshes.len(), sc.materials.len(), sc.images.len(), sc.armatures.len());
                    for (i, o) in sc.objects.iter().enumerate().take(12) {
                        let w = sc.world_matrix(i).translation_part();
                        let extra = match o.data {
                            ObjectData::Mesh(m) => format!("mesh v={} f={} groups={}", sc.meshes[m].positions.len(), sc.meshes[m].faces.len(), sc.meshes[m].vertex_groups.len()),
                            ObjectData::Armature(a) => format!("armature bones={}", sc.armatures[a].bones.len()),
                            ObjectData::Camera(_) | ObjectData::Light(_) => {
                                let d = sc.world_matrix(i).transform_vector(Vec3::new(0.0, 0.0, -1.0)).normalize();
                                let to0 = (Vec3::ZERO - w).normalize();
                                format!("look·to_origin={:.3}", d.dot(to0))
                            }
                            _ => "empty".into(),
                        };
                        eprintln!("   {} parent={:?} world=({:.3},{:.3},{:.3}) scale={:?} {}", o.name, o.parent, w.x, w.y, w.z, o.transform.scale, extra);
                    }
                    if let Ok(d) = &doc {
                        // Cluster Transform convention check.
                        let objs = d.get("Objects").unwrap();
                        for c in objs.children_named("Deformer").filter(|n| n.str(2) == Some("Cluster")).take(2) {
                            let t = c.child_f64s("Transform").and_then(|v| mat_from(&v));
                            let tl = c.child_f64s("TransformLink").and_then(|v| mat_from(&v));
                            eprintln!("   cluster T={:?}\n           TL={:?}", t.map(|m| m.translation_part()), tl.map(|m| m.translation_part()));
                        }
                    }
                }
                Err(e) => eprintln!("{}: ERROR {e}", p.display()),
            }
        }
    }
}
