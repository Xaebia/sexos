// SPDX-License-Identifier: GPL-3.0-only
//! Native reader for Blender `.blend` files.
//!
//! A clean-room reader written from the publicly documented structure of the
//! format (the "blend file" chapter of Blender's developer docs, the
//! `mystery of the blend` write-up and observation of the files themselves).
//! No Blender source code is used (the modifier mapping only relies on the
//! DNA member names and flag values noted below). Everything is bounds-checked: corrupt or
//! truncated input yields `Err`, never a panic.
//!
//! [`export_blend`] writes Blender 4.2 files (`blend/write.rs` documents the
//! format, what is written and what is left out); its struct tables are
//! generated from Blender 4.2's GPL DNA headers, which the reader does not use.
//!
//! # Format knowledge this reader relies on
//!
//! **Container.** A file is either raw, gzip-compressed (magic `1f 8b`, Blender
//! before 3.0) or zstd-compressed (magic `28 b5 2f fd`, Blender 3.0+). Blender's
//! zstd files are a sequence of ordinary frames followed by a skippable frame
//! (magic `0x184D2A5?`) holding a seek table; all frames are concatenated.
//!
//! **Header.** Classic layout, 12 bytes: `BLENDER`, a pointer-size char (`_` =
//! 4 bytes, `-` = 8 bytes), an endianness char (`v` = little, `V` = big) and a
//! three-digit version (`279`, `402`, ...). Blender 5.0 introduced a longer
//! header: `BLENDER`, a two-digit header size (`17`), `-`, a two-digit file
//! format version (`01`), the endianness char and a four-digit version
//! (`0500`). Pointers are always 8 bytes there, and format version 1 uses the
//! "large" block header below.
//!
//! **Blocks.** After the header comes a sequence of blocks, ending with one whose
//! code is `ENDB`. Each block header (BHead) is, in the file's endianness:
//! - classic: `code[4]`, `i32 len`, `old pointer` (4 or 8 bytes), `i32 SDNAnr`,
//!   `i32 nr` (20 or 24 bytes);
//! - large (5.0+): `code[4]`, `i32 SDNAnr`, `u64 old pointer`, `i64 len`,
//!   `i64 nr` (32 bytes).
//!
//! `len` bytes of payload follow: `nr` consecutive instances of the struct
//! numbered `SDNAnr` (or raw arrays). The old pointer is the address the data
//! had when it was saved; other blocks refer to it by that value, so a map from
//! old pointer to block resolves every pointer. ID blocks use a two-letter code
//! (`OB`, `ME`, `MA`, `LA`, `CA`, `SC`), the rest are `DATA`; `GLOB` holds the
//! `FileGlobal` struct (current scene) and `DNA1` the type catalogue.
//!
//! **SDNA (`DNA1`).** `SDNA`, then `NAME` + `i32` count + NUL-terminated member
//! names, padded to 4 bytes; `TYPE` + count + NUL-terminated type names, padded;
//! `TLEN` + one `u16` size per type, padded; `STRC` + count + per struct a `u16`
//! type index, a `u16` member count and that many (`u16` type, `u16` name)
//! pairs. Member names carry their declarator: `*next` (pointer), `**mat`,
//! `(*func)()` (function pointer), `co[3]`, `obmat[4][4]`. Members are laid out
//! back to back with no implicit padding (Blender's DNA requires explicit `_pad`
//! members), so offsets are running sums of `size × array length`. This reader
//! looks every member up by name, so it does not care where fields are, which
//! padding exists or which unrelated fields were added between versions.
//!
//! **Data model** (names as they appear in SDNA; aliases from renames listed):
//! - `ID`: `name[66]` (`[258]` in 5.0) whose first two chars are the ID code.
//! - `Object`: `id`, `type` (0 empty, 1 mesh, 10 light, 11 camera, ...),
//!   `data`, `parent`, `parentinv[4][4]`, `loc`, `dloc`, `rot`, `drot`,
//!   `quat`, `dquat`, `rotAxis`, `rotAngle`, `rotmode` (0 quaternion, 1..6 Euler
//!   XYZ XZY YXZ YZX ZXY ZYX, -1 axis-angle), `scale` (`size` before 2.8 rename),
//!   `dscale`, `obmat`/`object_to_world` (4.2+ keeps it only at runtime, so the
//!   loc/rot/scale basis is preferred), `mat` (Material**), `matbits` (char*,
//!   nonzero = slot linked to the object rather than the mesh), `totcol`.
//!   Local transform = `parentinv × T × R × S`.
//! - `Mesh`: element counts `totvert`/`verts_num`, `totedge`/`edges_num`,
//!   `totpoly`/`faces_num`, `totloop`/`corners_num`, `totface` (tessfaces);
//!   `CustomData vdata, edata, pdata, ldata, fdata` (4.0+: `vert_data`,
//!   `edge_data`, `face_data`, `corner_data`, `fdata_legacy`), each with `layers`
//!   (CustomDataLayer*: `type`, `name`, `active_rnd`, `data`) and `totlayer`;
//!   `mat`, `totcol`.
//!   - Legacy layout (up to 3.4): `MVert {co[3], ...}` (type 0), `MEdge {v1,
//!     v2, ...}` (3), `MPoly {loopstart, totloop, mat_nr, flag}` (25, flag bit 1
//!     = smooth), `MLoop {v, e}` (26), `MLoopUV {uv[2], flag}` (16); older files
//!     also have direct `mvert`/`medge`/`mpoly`/`mloop`/`mloopuv` pointers, and
//!     pre-2.63 files only `MFace {v1..v4, mat_nr, flag}` tessfaces.
//!   - Attribute layout (3.5 .. 5.x): generic layers by name: `position` (float3,
//!     type 48) on points, `.edge_verts` (int2, 46) and `sharp_edge` (bool) on edges, `.corner_vert`
//!     (int, 11) on corners, `material_index` (int) and `sharp_face` (bool, 50)
//!     on faces, UV maps as float2 (49) corner layers whose names do not start
//!     with `.`; face sizes come from the `face_offset_indices` /
//!     `poly_offset_indices` int array of `faces + 1` offsets.
//!   The pieces are read independently with fallbacks, so transitional files
//!   (e.g. 3.5: `position` attribute plus `MPoly`/`MLoop`) also load.
//! - `Material` (`Material`): `r g b a`, `metallic`, `roughness`, and, when it
//!   has one, an embedded `nodetree` (`bNodeTree.nodes` ListBase of `bNode` with
//!   `idname`, `inputs` ListBase of `bNodeSocket` with `name`, `identifier` and
//!   `default_value` pointing at `bNodeSocketValueRGBA {value[4]}` or
//!   `bNodeSocketValueFloat {..., value, ...}`). The `ShaderNodeBsdfPrincipled`
//!   inputs win over the viewport colour unless `use_nodes` is 0.
//! - `Light` (`Lamp` before 2.8): `type` (0 point, 1 sun, 2 spot, 3 hemi, 4
//!   area), `r g b`, `energy` (W), `spotsize` (full cone angle, radians),
//!   `spotblend`, `area_size`, `radius` (4.x; `area_size` doubled as the point
//!   radius before), `sun_angle`.
//! - `Camera`: `type` (0 perspective, 1 orthographic), `lens` (mm), `sensor_x`,
//!   `sensor_y`, `sensor_fit` (0 auto, 1 horizontal, 2 vertical), `ortho_scale`
//!   (along the fitted axis), `clip_start`/`clipsta`, `clip_end`/`clipend`.
//! - `Scene`: `id`, `camera`, `world`, `master_collection` (2.8+), `r`
//!   (`RenderData`: `xsch`, `ysch`, `xasp`, `yasp`, `sfra`, `efra`, `frs_sec`,
//!   `frs_sec_base`), and when `use_nodes` is set the embedded compositing
//!   tree `nodetree` (node settings in `blend/compnodes.rs`). The current
//!   scene is `FileGlobal.curscene` in the `GLOB` block, else the first `SC`
//!   block.
//! - `World`: `horr horg horb` (viewport colour) and, when `use_nodes` is set,
//!   the `ShaderNodeBackground` node's `Color` and `Strength` inputs.
//! - `Collection` (2.8+): `id`, `gobject` (ListBase of `CollectionObject {ob}`),
//!   `children` (ListBase of `CollectionChild {collection}`), `flag` (bit 0 =
//!   disabled in viewports). Objects: `visibility_flag` (2.9+) or
//!   `restrictflag` (2.8 and older), bit 0 = disabled in viewports.
//! - Modifiers: `Object.modifiers` is a ListBase of blocks whose SDNA struct is
//!   the concrete type (`MirrorModifierData`, `SubsurfModifierData`, ...), each
//!   starting with `ModifierData modifier {next, prev, type, mode, name}`;
//!   `mode` bit 0 = shown in the viewport. The concrete struct is taken from
//!   each block's own SDNA index, so no modifier type numbers are hard-coded.
//!   Settings read: Mirror `flag` (axis bits 3..5, bit 7 = no merge),
//!   `tolerance`; Subsurf `subdivType` (1 = simple), `levels`; Array `count`,
//!   `offset_type` (bit 0 constant, bit 1 relative), `offset`, `scale`,
//!   `flags` (bit 0 merge); Solidify `offset` (thickness), `offset_fac`; Bevel
//!   `value`, `res`, `lim_flags` (bit 3 angle, 4 weight, 5 vertex group),
//!   `bevel_angle`, `affect_type` (0 vertices) or `flags` bit 1 before 2.90;
//!   Weld `merge_dist`; Displace `strength`, `midlevel`, `direction` (3 normal,
//!   5 custom normal), `texture`; Smooth `fac`, `repeat`.
//! - Animation: `Object.adt` -> `AnimData {action, slot_handle}` -> `bAction`.
//!   Up to 4.3 the F-curves are the `curves` ListBase of `FCurve {bezt, fpt,
//!   totvert, array_index, rna_path}`; 4.4+ "slotted" actions keep them in
//!   `strip_keyframe_data_array[] -> channelbag_array[] -> fcurve_array[]`,
//!   picking the channelbag whose `slot_handle` matches the AnimData's.
//!   `BezTriple {vec[3][3], ipo}`: `vec[1]` is the (frame, value) key.
//!
//! - Modifiers: `Object.modifiers` is a ListBase of per-type structs
//!   (`SubsurfModifierData`, `DecimateModifierData`, ...), each starting with
//!   a `ModifierData modifier` header (`next`, `type`, `mode`, `name`); the
//!   block's SDNA struct name says which type it is. Field names and flag
//!   bits are those of Blender's `DNA_modifier_types.h` (GPL-2+); types
//!   Polyamour has no equivalent for are skipped, as are entries switched off
//!   in the viewport (`mode` bit 0 clear).
//!
//! - Vertex groups: names from `Mesh.vertex_group_names` (3.0+) or
//!   `Object.defbase` (ListBase of `bDeformGroup {name}`); weights from
//!   `Mesh.dvert` or the `CD_MDEFORMVERT` (2) vertex layer: `MDeformVert {dw,
//!   totweight}` with `MDeformWeight {def_nr, weight}`.
//! - Shape keys: `Mesh.key` -> `Key {block, type (1 relative), ctime}` with a
//!   ListBase of `KeyBlock {name, data (float[3] x totelem), curval, pos,
//!   slidermin, slidermax, relative, flag (bit 0 mute), vgroup, type (0
//!   linear, 1 cardinal, 2 B-spline, 3 Catmull-Rom)}`.
//! - Armatures (object type 25): `bArmature {bonebase, collection_array,
//!   collection_array_num}`, nested `Bone {name, childbase, arm_head,
//!   arm_tail, arm_roll, arm_mat, flag, inherit_scale_mode, dist, weight,
//!   rad_head, rad_tail, segments}` (flag bits: 4 connected, 9 no inherit
//!   rotation, 11 envelope multiply, 12 no deform, 15 legacy no scale, 22 no
//!   local location, 23 relative parenting); `BoneCollection {name, bones}`
//!   of `BoneCollectionMember {bone}`. `Object.pose` -> `bPose {chanbase}` of
//!   `bPoseChannel {name, loc, size, eul, quat, rotAxis, rotAngle, rotmode,
//!   ikflag (bits 0-2 lock, 3-5 limit), limitmin, limitmax, stiffness,
//!   ikstretch, constraints}`. Bone parenting: `Object.partype` 7 with
//!   `parsubstr`; 4 is armature (deform) parenting.
//! - Constraints: `Object.constraints` / `bPoseChannel.constraints`, ListBase
//!   of `bConstraint {data, name, flag (bit 9 muted), ownspace, tarspace,
//!   enforce, headtail, space_object, space_subtarget}`; `data`'s struct says
//!   the type: `bLocateLikeConstraint`, `bRotateLikeConstraint`,
//!   `bSizeLikeConstraint`, `bTransLikeConstraint`, `bDistLimitConstraint`,
//!   `bLocLimitConstraint`, `bRotLimitConstraint`, `bSizeLimitConstraint`,
//!   `bSameVolumeConstraint`, `bTransformConstraint`, `bChildOfConstraint`,
//!   `bTrackToConstraint`, `bDampTrackConstraint`, `bLockTrackConstraint`,
//!   `bStretchToConstraint`, `bMinMaxConstraint` (Floor),
//!   `bArmatureConstraint` and `bKinematicConstraint` (IK), each with `tar` and
//!   `subtarget` plus its own members (see `blend/rig.rs`).
//! - Lattices (object type 22): `Lattice {pntsu, pntsv, pntsw, typeu, typev,
//!   typew, flag (bit 1 outside), def}` with `BPoint {vec[4]}`.
//! - Rigging modifiers: `ArmatureModifierData {object, deformflag (1 groups, 2
//!   envelopes, 4 preserve volume, 16 invert), multi, defgrp_name}`,
//!   `HookModifierData {object, subtarget, flag, falloff_type, falloff,
//!   parentinv, cent, indexar, indexar_num/totindex, force, name}`,
//!   `LatticeModifierData {object, name, strength, flag}`, `WarpModifierData
//!   {object_from, object_to, strength, falloff_radius, falloff_type, flag,
//!   defgrp_name}` and `WeightVGEdit/Mix/ProximityModifierData`; the deform
//!   modifiers' `defgrp_name`/`vgroup_name` and invert flags.
//! - Geometry nodes: `NodesModifierData {node_group, settings.properties}`
//!   and `GeometryNodeTree` groups with their nodes' settings (see
//!   `blend/geonodes.rs`).
//!
//! Not imported yet: textures/images, view-layer visibility (the eye icon),
//! drivers, NLA, library links, custom split normals, modifier textures,
//! custom falloff curves, B-Bone shape settings and lattice vertex groups.
use crate::math::{Mat4, Quat, Vec2, Vec3};
use crate::mesh::{Face, Mesh};
use crate::modifiers::{BooleanOp, CastType, DecimateMode, Modifier, RemeshMode, ShrinkwrapMethod, SimpleDeformMode};
use crate::scene::{AreaShape, Camera, Light, LightKind, Material, Object, ObjectData, PanoramaType, ParentType, RayVisibility, Scene, SensorFit, Transform};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::io::Read;

/// Fast non-cryptographic hasher (FxHash) for internal SDNA, pointer, and edge tables.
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
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<K> = HashSet<K, FxBuildHasher>;
mod compnodes;
mod geonodes;
mod export;
mod gpencil;
mod nodes;
mod physics;

mod rig;
mod sdna42;
mod write;
mod write_geonodes;
mod write_gpencil;
mod write_nodes;
mod write_physics;
mod write_rig;

pub use export::{export_blend, BlendExport};

/// Largest decompressed file accepted (guards against decompression bombs).
const MAX_DECOMPRESSED: u64 = 256 << 20;

// CustomData layer types (eCustomDataType values stored in files).
const CD_MVERT: i64 = 0;
const CD_MEDGE: i64 = 3;
const CD_MFACE: i64 = 4;
const CD_MLOOPUV: i64 = 16;
const CD_MPOLY: i64 = 25;
const CD_MLOOP: i64 = 26;
const CD_PROP_FLOAT2: i64 = 49;

/// Read a `.blend` file (raw, gzip or zstd) into a [`Scene`].
pub fn import_blend(bytes: &[u8]) -> Result<Scene, String> {
    import_blend_full(bytes).map(|(scene, _)| scene)
}

/// Like [`import_blend`], also returning the transform animation of every
/// object whose action animates `location`, `rotation_euler` or `scale`.
pub fn import_blend_full(bytes: &[u8]) -> Result<(Scene, Vec<BlendAction>), String> {
    let raw = decompress(bytes)?;
    let file = BlendFile::parse(&raw)?;
    Importer::new(&file).run()
}

/// Constant interpolation (Blender's `BEZT_IPO_CONST`).
pub const INTERP_CONSTANT: u8 = 0;
/// Linear interpolation (`BEZT_IPO_LIN`); also used for baked sample points.
pub const INTERP_LINEAR: u8 = 1;
/// Bezier interpolation (`BEZT_IPO_BEZ`), Blender's default. Larger values
/// are the easing curves (sine, quad, ..., elastic) in Blender's order.
pub const INTERP_BEZIER: u8 = 2;

/// F-curve properties of an object that are imported.
const ANIMATED_PATHS: [&str; 3] = ["location", "rotation_euler", "scale"];

/// One keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendKey {
    pub frame: f32,
    pub value: f32,
    /// Interpolation towards the next key: [`INTERP_CONSTANT`],
    /// [`INTERP_LINEAR`], [`INTERP_BEZIER`] or a Blender easing mode.
    pub interpolation: u8,
    /// Bezier handles as absolute (frame, value) points, left then right;
    /// `None` for sampled points, and when writing, for handles the writer
    /// should place itself (auto-clamped).
    pub handles: Option<[[f32; 2]; 2]>,
}

/// One animated channel: element `index` of the property `path`.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendFCurve {
    /// RNA path, e.g. `"location"`.
    pub path: String,
    /// Array element (0 = X, 1 = Y, 2 = Z).
    pub index: usize,
    /// Keys in file order (Blender keeps them sorted by frame).
    pub keys: Vec<BlendKey>,
}

/// The transform F-curves an object's action holds.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendAction {
    /// Name of the object in the imported [`Scene`].
    pub object: String,
    /// Name of the Blender action.
    pub action: String,
    pub curves: Vec<BlendFCurve>,
    /// The object's parent inverse matrix (column-major) when it has a parent
    /// and the matrix is not identity. The imported transform already has it
    /// folded in; animated channel values do not, so a user of the curves
    /// applies it to each evaluated pose.
    pub parent_inverse: Option<[f32; 16]>,
}

// ---------------------------------------------------------------------------
// Decompression

fn decompress(bytes: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if bytes.starts_with(b"BLENDER") {
        return Ok(Cow::Borrowed(bytes));
    }
    let out = if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::with_capacity(bytes.len().saturating_mul(2).min(MAX_DECOMPRESSED as usize));
        flate2::read::MultiGzDecoder::new(bytes)
            .take(MAX_DECOMPRESSED + 1)
            .read_to_end(&mut out)
            .map_err(|e| format!("blend: gzip: {e}"))?;
        out
    } else if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        zstd_decode(bytes)?
    } else {
        return Err("blend: not a .blend file (unknown magic)".into());
    };
    if out.len() as u64 > MAX_DECOMPRESSED {
        return Err("blend: decompressed file too large".into());
    }
    if !out.starts_with(b"BLENDER") {
        return Err("blend: compressed data is not a .blend file".into());
    }
    Ok(Cow::Owned(out))
}

/// Decode every zstd frame in `input`, skipping skippable frames.
fn zstd_decode(mut input: &[u8]) -> Result<Vec<u8>, String> {
    use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    let err = |e: FrameDecoderError| format!("blend: zstd: {e}");
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(MAX_DECOMPRESSED as usize));
    let mut dec = FrameDecoder::new();
    while !input.is_empty() {
        match dec.init(&mut input) {
            Ok(()) => {}
            Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame { length, .. })) => {
                input = input.get(length as usize..).ok_or("blend: zstd: truncated skippable frame")?;
                continue;
            }
            Err(e) => return Err(err(e)),
        }
        loop {
            let before = input.len();
            dec.decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(1 << 20)).map_err(err)?;
            let got = dec.collect().unwrap_or_default();
            if (out.len() as u64).saturating_add(got.len() as u64) > MAX_DECOMPRESSED {
                return Err("blend: decompressed file too large".into());
            }
            let progressed = !got.is_empty() || input.len() != before;
            out.extend_from_slice(&got);
            if dec.is_finished() {
                break;
            }
            if !progressed {
                return Err("blend: zstd: truncated frame".into());
            }
        }
        let tail = dec.collect().unwrap_or_default();
        if (out.len() as u64).saturating_add(tail.len() as u64) > MAX_DECOMPRESSED {
            return Err("blend: decompressed file too large".into());
        }
        out.extend_from_slice(&tail);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Byte reading

/// Endian-aware, bounds-checked primitive reads.
#[derive(Clone, Copy)]
struct Endian {
    big: bool,
}

impl Endian {
    #[inline]
    fn u16(&self, d: &[u8], off: usize) -> Option<u16> {
        let s = d.get(off..off.checked_add(2)?)?;
        let a = [s[0], s[1]];
        Some(if self.big { u16::from_be_bytes(a) } else { u16::from_le_bytes(a) })
    }
    #[inline]
    fn i16(&self, d: &[u8], off: usize) -> Option<i16> {
        let s = d.get(off..off.checked_add(2)?)?;
        let a = [s[0], s[1]];
        Some(if self.big { i16::from_be_bytes(a) } else { i16::from_le_bytes(a) })
    }
    #[inline]
    fn i32(&self, d: &[u8], off: usize) -> Option<i32> {
        let s = d.get(off..off.checked_add(4)?)?;
        let a = [s[0], s[1], s[2], s[3]];
        Some(if self.big { i32::from_be_bytes(a) } else { i32::from_le_bytes(a) })
    }
    #[inline]
    fn u32(&self, d: &[u8], off: usize) -> Option<u32> {
        let s = d.get(off..off.checked_add(4)?)?;
        let a = [s[0], s[1], s[2], s[3]];
        Some(if self.big { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
    }
    #[inline]
    fn i64(&self, d: &[u8], off: usize) -> Option<i64> {
        let s = d.get(off..off.checked_add(8)?)?;
        let a = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Some(if self.big { i64::from_be_bytes(a) } else { i64::from_le_bytes(a) })
    }
    #[inline]
    fn u64(&self, d: &[u8], off: usize) -> Option<u64> {
        let s = d.get(off..off.checked_add(8)?)?;
        let a = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Some(if self.big { u64::from_be_bytes(a) } else { u64::from_le_bytes(a) })
    }
    #[inline]
    fn f32(&self, d: &[u8], off: usize) -> Option<f32> {
        let s = d.get(off..off.checked_add(4)?)?;
        let a = [s[0], s[1], s[2], s[3]];
        Some(if self.big { f32::from_be_bytes(a) } else { f32::from_le_bytes(a) })
    }
    #[inline]
    fn f64(&self, d: &[u8], off: usize) -> Option<f64> {
        let s = d.get(off..off.checked_add(8)?)?;
        let a = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Some(if self.big { f64::from_be_bytes(a) } else { f64::from_le_bytes(a) })
    }
    #[inline]
    fn prim(&self, d: &[u8], off: usize, p: Prim) -> Option<f64> {
        Some(match p {
            Prim::I8 => *d.get(off)? as i8 as f64,
            Prim::U8 => *d.get(off)? as f64,
            Prim::I16 => self.i16(d, off)? as f64,
            Prim::U16 => self.u16(d, off)? as f64,
            Prim::I32 => self.i32(d, off)? as f64,
            Prim::U32 => self.u32(d, off)? as f64,
            Prim::I64 => self.i64(d, off)? as f64,
            Prim::U64 => self.u64(d, off)? as f64,
            Prim::F32 => self.f32(d, off)? as f64,
            Prim::F64 => self.f64(d, off)?,
            Prim::Other => return None,
        })
    }
}

/// NUL-terminated string from a byte slice (lossy UTF-8).
fn c_string(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// A count read from the file: non-negative and finite, else 0.
fn count(v: f64) -> usize {
    if v.is_finite() && v > 0.0 && v < 1e12 {
        v as usize
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// SDNA

/// Primitive kind of a member's type, for numeric reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prim {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    Other,
}

fn prim_of(ty: &str) -> Prim {
    match ty {
        // `char` holds both text and small enums/flags in DNA; unsigned reads suit both.
        "char" | "uchar" | "uint8_t" | "bool" => Prim::U8,
        "int8_t" => Prim::I8,
        "short" | "int16_t" => Prim::I16,
        "ushort" | "uint16_t" => Prim::U16,
        "int" | "int32_t" => Prim::I32,
        "uint" | "uint32_t" => Prim::U32,
        "long" | "int64_t" => Prim::I64,
        "ulong" | "uint64_t" => Prim::U64,
        "float" => Prim::F32,
        "double" => Prim::F64,
        _ => Prim::Other,
    }
}

#[derive(Debug)]
struct Member {
    /// Type index into [`Sdna::types`].
    ty: usize,
    prim: Prim,
    is_ptr: bool,
    /// Product of the array dimensions (1 for scalars).
    len: usize,
    /// Size of one element (the pointer size for pointers).
    elem: usize,
    offset: usize,
}

#[derive(Debug)]
struct StructDef {
    name: String,
    size: usize,
    members: FxHashMap<String, Member>,
}

#[derive(Debug)]
struct Sdna {
    structs: Vec<StructDef>,
    /// Type index -> struct index, for nested struct members.
    struct_of_type: Vec<Option<usize>>,
    by_name: FxHashMap<String, usize>,
}

/// Cursor over the DNA1 payload.
struct Cursor<'a> {
    d: &'a [u8],
    pos: usize,
    e: Endian,
}

impl<'a> Cursor<'a> {
    fn tag(&mut self, t: &[u8; 4]) -> Result<(), String> {
        if self.d.get(self.pos..self.pos + 4) != Some(&t[..]) {
            return Err(format!("blend: SDNA: expected {}", String::from_utf8_lossy(t)));
        }
        self.pos += 4;
        Ok(())
    }
    #[inline]
    fn u32(&mut self) -> Result<usize, String> {
        let v = self.e.u32(self.d, self.pos).ok_or("blend: SDNA truncated")?;
        self.pos += 4;
        Ok(v as usize)
    }
    #[inline]
    fn u16(&mut self) -> Result<usize, String> {
        let v = self.e.u16(self.d, self.pos).ok_or("blend: SDNA truncated")?;
        self.pos += 2;
        Ok(v as usize)
    }
    #[inline]
    fn cstr_cow(&mut self) -> Result<Cow<'a, str>, String> {
        let rest = self.d.get(self.pos..).ok_or("blend: SDNA truncated")?;
        let end = rest.iter().position(|&c| c == 0).ok_or("blend: SDNA unterminated string")?;
        self.pos += end + 1;
        Ok(match std::str::from_utf8(&rest[..end]) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(&rest[..end]),
        })
    }
    #[inline]
    fn align4(&mut self) {
        self.pos = (self.pos + 3) & !3;
    }
    /// Read a count that must fit in the remaining bytes (each item >= `min` bytes).
    fn count(&mut self, min: usize) -> Result<usize, String> {
        let n = self.u32()?;
        if n.saturating_mul(min) > self.d.len().saturating_sub(self.pos) {
            return Err("blend: SDNA count exceeds data".into());
        }
        Ok(n)
    }
}

/// Split a DNA member declarator into borrowed `(base name, is pointer, array length)`.
fn parse_decl_borrowed(decl: &str) -> Option<(&str, bool, usize)> {
    let is_ptr = decl.starts_with('*') || decl.starts_with("(*");
    let core = if let Some(rest) = decl.strip_prefix("(*") {
        rest.split(')').next().unwrap_or(rest)
    } else {
        decl.trim_start_matches('*')
    };
    let base = core.split('[').next().unwrap_or(core);
    let mut len: usize = 1;
    // Array dimensions only matter outside a function-pointer's argument list.
    if !decl.starts_with("(*") && core.as_bytes().contains(&b'[') {
        for part in core.split('[').skip(1) {
            let n: usize = part.trim_end_matches(']').trim().parse().ok()?;
            len = len.checked_mul(n)?;
        }
    }
    if base.is_empty() || len > 1 << 28 {
        return None;
    }
    Some((base, is_ptr, len))
}

/// Split a DNA member declarator into (base name, is pointer, array length).
#[cfg(test)]
fn parse_decl(decl: &str) -> Option<(String, bool, usize)> {
    parse_decl_borrowed(decl).map(|(b, p, l)| (b.to_string(), p, l))
}

impl Sdna {
    fn parse(d: &[u8], e: Endian, ptr_size: usize) -> Result<Sdna, String> {
        let mut c = Cursor { d, pos: 0, e };
        c.tag(b"SDNA")?;
        c.tag(b"NAME")?;
        let n_names = c.count(1)?;
        let mut names = Vec::with_capacity(n_names);
        for _ in 0..n_names {
            names.push(c.cstr_cow()?);
        }
        // Pre-parse each declarator once into (base slice range, is_ptr, len).
        let parsed_names: Vec<Option<(usize, usize, bool, usize)>> = names
            .iter()
            .map(|decl| {
                let (base, is_ptr, len) = parse_decl_borrowed(decl)?;
                let start = base.as_ptr() as usize - decl.as_ptr() as usize;
                Some((start, start + base.len(), is_ptr, len))
            })
            .collect();
        c.align4();
        c.tag(b"TYPE")?;
        let n_types = c.count(1)?;
        let mut types = Vec::with_capacity(n_types);
        let mut type_prims = Vec::with_capacity(n_types);
        for _ in 0..n_types {
            let t = c.cstr_cow()?;
            type_prims.push(prim_of(&t));
            types.push(t);
        }
        c.align4();
        c.tag(b"TLEN")?;
        let tlen_bytes = c
            .d
            .get(c.pos..c.pos.checked_add(types.len().saturating_mul(2)).ok_or("blend: SDNA truncated")?)
            .ok_or("blend: SDNA truncated")?;
        c.pos += tlen_bytes.len();
        let mut tlen = Vec::with_capacity(types.len());
        if !e.big {
            for ch in tlen_bytes.chunks_exact(2) {
                tlen.push(u16::from_le_bytes([ch[0], ch[1]]) as usize);
            }
        } else {
            for ch in tlen_bytes.chunks_exact(2) {
                tlen.push(u16::from_be_bytes([ch[0], ch[1]]) as usize);
            }
        }
        c.align4();
        c.tag(b"STRC")?;
        let n = c.count(4)?;
        let mut structs = Vec::with_capacity(n);
        let mut struct_of_type = vec![None; types.len()];
        let mut by_name = FxHashMap::with_capacity_and_hasher(n, FxBuildHasher);
        for si in 0..n {
            let ty = c.u16()?;
            let nm = c.u16()?;
            let size = *tlen.get(ty).ok_or("blend: SDNA struct type out of range")?;
            let pairs_bytes = c
                .d
                .get(c.pos..c.pos.checked_add(nm.saturating_mul(4)).ok_or("blend: SDNA truncated")?)
                .ok_or("blend: SDNA truncated")?;
            c.pos += pairs_bytes.len();
            let mut members = FxHashMap::with_capacity_and_hasher(nm, FxBuildHasher);
            let mut offset = 0usize;
            for ch in pairs_bytes.chunks_exact(4) {
                let (mty, mname) = if !e.big {
                    (u16::from_le_bytes([ch[0], ch[1]]) as usize, u16::from_le_bytes([ch[2], ch[3]]) as usize)
                } else {
                    (u16::from_be_bytes([ch[0], ch[1]]) as usize, u16::from_be_bytes([ch[2], ch[3]]) as usize)
                };
                if mname >= names.len() {
                    return Err("blend: SDNA member name out of range".into());
                }
                if mty >= types.len() {
                    return Err("blend: SDNA member type out of range".into());
                }
                let (bstart, bend, is_ptr, len) = parsed_names[mname].ok_or("blend: SDNA bad member name")?;
                let base = &names[mname][bstart..bend];
                let elem = if is_ptr { ptr_size } else { tlen[mty] };
                let total = elem.checked_mul(len).ok_or("blend: SDNA member too large")?;
                let prim = if is_ptr { Prim::Other } else { type_prims[mty] };
                if !members.contains_key(base) {
                    members.insert(base.to_owned(), Member { ty: mty, prim, is_ptr, len, elem, offset });
                }
                offset = offset.checked_add(total).ok_or("blend: SDNA struct too large")?;
            }
            if offset > size {
                return Err(format!("blend: SDNA struct {} larger than its declared size", types[ty]));
            }
            struct_of_type[ty] = Some(si);
            let sname = types[ty].as_ref();
            if !by_name.contains_key(sname) {
                by_name.insert(sname.to_owned(), si);
            }
            structs.push(StructDef { name: sname.to_owned(), size, members });
        }
        Ok(Sdna { structs, struct_of_type, by_name })
    }
}

// ---------------------------------------------------------------------------
// File and blocks

struct Block<'a> {
    code: [u8; 4],
    sdna: usize,
    old: u64,
    nr: usize,
    data: &'a [u8],
}

struct BlendFile<'a> {
    e: Endian,
    ptr_size: usize,
    blocks: Vec<Block<'a>>,
    sdna: Sdna,
    by_ptr: FxHashMap<u64, usize>,
}

/// Parse an ASCII decimal field.
fn digits(b: &[u8]) -> Option<usize> {
    if b.is_empty() || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(b).ok()?.parse().ok()
}

impl<'a> BlendFile<'a> {
    fn parse(d: &'a [u8]) -> Result<BlendFile<'a>, String> {
        let bad = || "blend: bad file header".to_string();
        if !d.starts_with(b"BLENDER") || d.len() < 12 {
            return Err(bad());
        }
        // (pointer size, big endian, large bheads, header length)
        let (ptr_size, big, large, mut pos) = match d[7] {
            b'_' | b'-' => {
                digits(&d[9..12]).ok_or_else(bad)?;
                (if d[7] == b'_' { 4 } else { 8 }, endian_char(d[8]).ok_or_else(bad)?, false, 12)
            }
            _ => {
                // Blender 5.0+: BLENDER + "17" + '-' + "01" + endianness + "0500".
                let hs = digits(d.get(7..9).ok_or_else(bad)?).ok_or_else(bad)?;
                let h = d.get(..hs.max(17)).ok_or_else(bad)?;
                if hs < 17 || h[9] != b'-' {
                    return Err(bad());
                }
                let fmt = digits(&h[10..12]).ok_or_else(bad)?;
                let big = endian_char(h[12]).ok_or_else(bad)?;
                digits(&h[13..17]).ok_or_else(bad)?;
                match fmt {
                    0 => (8, big, false, hs),
                    1 => (8, big, true, hs),
                    _ => return Err(format!("blend: unsupported file format version {fmt}")),
                }
            }
        };
        let e = Endian { big };
        let mut blocks = Vec::with_capacity((d.len() / 512).min(4096));
        let mut dna = None;
        loop {
            let trunc = || "blend: truncated file (no ENDB block)".to_string();
            let code: [u8; 4] = d.get(pos..pos + 4).ok_or_else(trunc)?.try_into().map_err(|_| trunc())?;
            let (sdna, old, len, nr, hlen) = if large {
                let sdna = e.i32(d, pos + 4).ok_or_else(trunc)? as i64;
                let old = e.u64(d, pos + 8).ok_or_else(trunc)?;
                let len = e.i64(d, pos + 16).ok_or_else(trunc)?;
                let nr = e.i64(d, pos + 24).ok_or_else(trunc)?;
                (sdna, old, len, nr, 32)
            } else {
                let len = e.i32(d, pos + 4).ok_or_else(trunc)? as i64;
                let old = if ptr_size == 4 { e.u32(d, pos + 8).map(u64::from) } else { e.u64(d, pos + 8) }.ok_or_else(trunc)?;
                let sdna = e.i32(d, pos + 8 + ptr_size).ok_or_else(trunc)? as i64;
                let nr = e.i32(d, pos + 12 + ptr_size).ok_or_else(trunc)? as i64;
                (sdna, old, len, nr, 16 + ptr_size)
            };
            pos += hlen;
            if &code == b"ENDB" {
                break;
            }
            if len < 0 || sdna < 0 || nr < 0 {
                return Err("blend: corrupt block header".into());
            }
            let end = pos.checked_add(usize::try_from(len).map_err(|_| trunc())?).ok_or_else(trunc)?;
            let data = d.get(pos..end).ok_or_else(trunc)?;
            pos = end;
            if &code == b"DNA1" {
                dna = Some(data);
            }
            blocks.push(Block { code, sdna: sdna as usize, old, nr: nr as usize, data });
        }
        let sdna = Sdna::parse(dna.ok_or("blend: no DNA1 block")?, e, ptr_size)?;
        let mut by_ptr = FxHashMap::with_capacity_and_hasher(blocks.len(), FxBuildHasher);
        for (i, b) in blocks.iter().enumerate() {
            if b.old != 0 && &b.code != b"DNA1" {
                by_ptr.entry(b.old).or_insert(i);
            }
        }
        Ok(BlendFile { e, ptr_size, blocks, sdna, by_ptr })
    }

    #[inline]
    fn block(&self, ptr: u64) -> Option<&Block<'a>> {
        if ptr == 0 {
            return None;
        }
        self.by_ptr.get(&ptr).map(|&i| &self.blocks[i])
    }

    /// First of `names` that the file's SDNA defines.
    #[inline]
    fn struct_idx(&self, names: &[&str]) -> Option<usize> {
        names.iter().find_map(|n| self.sdna.by_name.get(*n).copied())
    }

    #[inline]
    fn view(&self, s: usize, data: &'a [u8]) -> Option<View<'_, 'a>> {
        let size = self.sdna.structs.get(s)?.size;
        Some(View { f: self, s, data: data.get(..size)? })
    }

    /// View of block `b` as its own SDNA struct (element 0).
    #[inline]
    fn block_view(&self, b: &Block<'a>) -> Option<View<'_, 'a>> {
        self.view(b.sdna, b.data)
    }

    /// The struct a pointer refers to, read as the first known type of `names`.
    #[inline]
    fn view_ptr(&self, ptr: u64, names: &[&str]) -> Option<View<'_, 'a>> {
        self.view(self.struct_idx(names)?, self.block(ptr)?.data)
    }

    /// The block at `ptr` read as its own SDNA struct, whatever that is.
    #[inline]
    fn view_own(&self, ptr: u64) -> Option<View<'_, 'a>> {
        self.block_view(self.block(ptr)?)
    }

    /// The NUL-terminated string a `char *` points at.
    fn cstr_at(&self, ptr: u64) -> Option<String> {
        self.block(ptr).map(|b| c_string(b.data))
    }

    /// `n` consecutive structs of type `names` at `ptr`.
    fn view_array(&self, ptr: u64, names: &[&str], n: usize) -> Option<Vec<View<'_, 'a>>> {
        let s = self.struct_idx(names)?;
        let size = self.sdna.structs[s].size;
        if size == 0 {
            return None;
        }
        let data = self.raw_array(ptr, size, n)?;
        let mut out = Vec::with_capacity(n);
        for chunk in data.chunks_exact(size) {
            out.push(View { f: self, s, data: chunk });
        }
        Some(out)
    }

    /// `n * elem` bytes at `ptr`, if the block is large enough.
    #[inline]
    fn raw_array(&self, ptr: u64, elem: usize, n: usize) -> Option<&'a [u8]> {
        let need = elem.checked_mul(n)?;
        self.block(ptr)?.data.get(..need)
    }

    #[inline]
    fn read_ptr(&self, d: &[u8], off: usize) -> Option<u64> {
        if self.ptr_size == 4 {
            self.e.u32(d, off).map(u64::from)
        } else {
            self.e.u64(d, off)
        }
    }

    /// An array of `n` pointers stored at `ptr`.
    fn ptr_array(&self, ptr: u64, n: usize) -> Vec<u64> {
        let Some(d) = self.raw_array(ptr, self.ptr_size, n) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(n);
        if self.ptr_size == 8 {
            if !self.e.big {
                for c in d.chunks_exact(8) {
                    out.push(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                }
            } else {
                for c in d.chunks_exact(8) {
                    out.push(u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                }
            }
        } else if !self.e.big {
            for c in d.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64);
            }
        } else {
            for c in d.chunks_exact(4) {
                out.push(u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as u64);
            }
        }
        out
    }

    /// Follow a `ListBase` (`first` pointer, `next` links) of structs `names`.
    fn list(&self, lb: Option<View<'_, 'a>>, names: &[&str]) -> Vec<View<'_, 'a>> {
        let mut out = Vec::new();
        let Some(s) = self.struct_idx(names) else { return out };
        let sd = &self.sdna.structs[s];
        let size = sd.size;
        let next_off = sd.members.get("next").filter(|m| m.is_ptr).map(|m| m.offset);
        let mut seen = FxHashSet::with_hasher(FxBuildHasher);
        let mut p = lb.map_or(0, |l| l.ptr("first"));
        while p != 0 && seen.insert(p) && out.len() < 100_000 {
            let Some(blk) = self.block(p) else { break };
            let Some(data) = blk.data.get(..size) else { break };
            p = next_off.and_then(|off| self.read_ptr(data, off)).unwrap_or(0);
            out.push(View { f: self, s, data });
        }
        out
    }
}

fn endian_char(c: u8) -> Option<bool> {
    match c {
        b'v' => Some(false),
        b'V' => Some(true),
        _ => None,
    }
}

/// One struct instance, with members found by name.
#[derive(Clone, Copy)]
struct View<'f, 'a> {
    f: &'f BlendFile<'a>,
    s: usize,
    data: &'a [u8],
}

impl<'f, 'a> View<'f, 'a> {
    #[inline]
    fn member(&self, name: &str) -> Option<&'f Member> {
        self.f.sdna.structs[self.s].members.get(name)
    }
    #[inline]
    fn has(&self, name: &str) -> bool {
        self.member(name).is_some()
    }
    /// Element `i` of a numeric member.
    #[inline]
    fn num_at(&self, name: &str, i: usize) -> Option<f64> {
        let m = self.member(name)?;
        if m.is_ptr || i >= m.len {
            return None;
        }
        self.f.e.prim(self.data, m.offset + i * m.elem, m.prim)
    }
    #[inline]
    fn num(&self, name: &str) -> Option<f64> {
        self.num_at(name, 0)
    }
    /// First of several alternative member names.
    #[inline]
    fn num_any(&self, names: &[&str]) -> Option<f64> {
        names.iter().find_map(|n| self.num(n))
    }
    #[inline]
    fn f32(&self, name: &str) -> Option<f32> {
        self.num(name).map(|v| v as f32)
    }
    #[inline]
    fn vec<const N: usize>(&self, name: &str) -> Option<[f32; N]> {
        let m = self.member(name)?;
        if m.is_ptr || N > m.len {
            return None;
        }
        let mut a = [0.0f32; N];
        if m.prim == Prim::F32 && m.elem == 4 {
            let s = self.data.get(m.offset..m.offset.checked_add(N * 4)?)?;
            if !self.f.e.big {
                for (dst, c) in a.iter_mut().zip(s.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            } else {
                for (dst, c) in a.iter_mut().zip(s.chunks_exact(4)) {
                    *dst = f32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            return Some(a);
        }
        for (i, x) in a.iter_mut().enumerate() {
            *x = self.f.e.prim(self.data, m.offset + i * m.elem, m.prim)? as f32;
        }
        Some(a)
    }
    #[inline]
    fn vec3(&self, name: &str) -> Option<Vec3> {
        self.vec::<3>(name).map(Vec3::from_array)
    }
    #[inline]
    fn ptr(&self, name: &str) -> u64 {
        match self.member(name) {
            Some(m) if m.is_ptr => self.f.read_ptr(self.data, m.offset).unwrap_or(0),
            _ => 0,
        }
    }
    fn string(&self, name: &str) -> Option<String> {
        let m = self.member(name)?;
        if m.is_ptr || m.elem != 1 {
            return None;
        }
        Some(c_string(self.data.get(m.offset..m.offset + m.len)?))
    }
    /// A nested (by-value) struct member.
    fn sub(&self, name: &str) -> Option<View<'f, 'a>> {
        let m = self.member(name)?;
        if m.is_ptr {
            return None;
        }
        let s = (*self.f.sdna.struct_of_type.get(m.ty)?)?;
        self.f.view(s, self.data.get(m.offset..)?)
    }
    /// Name of this view's SDNA struct.
    fn struct_name(&self) -> &'f str {
        &self.f.sdna.structs[self.s].name
    }
    /// The ID name without its two-letter type code.
    fn id_name(&self) -> String {
        let n = self.sub("id").and_then(|id| id.string("name")).unwrap_or_default();
        n.chars().skip(2).collect()
    }
}

// ---------------------------------------------------------------------------
// Scene building

/// Render settings that camera FOVs depend on.
struct Render {
    width: f32,
    height: f32,
}

struct Importer<'f, 'a> {
    f: &'f BlendFile<'a>,
    scene: Scene,
    materials: FxHashMap<u64, usize>,
    meshes: FxHashMap<u64, usize>,
    armatures: FxHashMap<u64, usize>,
    lattices: FxHashMap<u64, usize>,
    gpencils: FxHashMap<u64, usize>,
    /// Imported `IM` and `NT` blocks by old address.
    images: FxHashMap<u64, usize>,
    groups: FxHashMap<u64, usize>,
    render: Render,
    actions: Vec<BlendAction>,
}

impl<'f, 'a> Importer<'f, 'a> {
    fn new(f: &'f BlendFile<'a>) -> Self {
        Importer {
            f,
            scene: Scene::new(),
            materials: FxHashMap::with_hasher(FxBuildHasher),
            meshes: FxHashMap::with_hasher(FxBuildHasher),
            armatures: FxHashMap::with_hasher(FxBuildHasher),
            images: FxHashMap::with_hasher(FxBuildHasher),
            groups: FxHashMap::with_hasher(FxBuildHasher),
            lattices: FxHashMap::with_hasher(FxBuildHasher),
            gpencils: FxHashMap::with_hasher(FxBuildHasher),
            render: Render { width: 1920.0, height: 1080.0 },
            actions: Vec::new(),
        }
    }

    fn run(mut self) -> Result<(Scene, Vec<BlendAction>), String> {
        let f = self.f;
        // Single pass over BHead blocks to collect GLOB, first SC, MA, and OB blocks.
        let mut glob_block = None;
        let mut first_sc = None;
        let mut ma_blocks = Vec::new();
        let mut ob_blocks = Vec::new();
        for b in &f.blocks {
            if &b.code == b"GLOB" {
                if glob_block.is_none() {
                    glob_block = Some(b);
                }
            } else if b.code[2] == 0 && b.nr >= 1 {
                match [b.code[0], b.code[1]] {
                    [b'S', b'C'] => {
                        if first_sc.is_none() {
                            first_sc = f.block_view(b);
                        }
                    }
                    [b'M', b'A'] => {
                        if let Some(v) = f.block_view(b) {
                            ma_blocks.push((b.old, v));
                        }
                    }
                    [b'O', b'B'] => {
                        if let Some(v) = f.block_view(b) {
                            ob_blocks.push((b.old, v));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Current scene: FileGlobal.curscene, else the first SC block.
        let glob = glob_block.and_then(|b| f.view(f.struct_idx(&["FileGlobal"])?, b.data));
        let sc = f.view_ptr(glob.map_or(0, |g| g.ptr("curscene")), &["Scene"]).or(first_sc);
        let mut camera_ptr = 0;
        if let Some(sc) = sc {
            self.scene.name = sc.id_name();
            camera_ptr = sc.ptr("camera");
            if let Some(r) = sc.sub("r") {
                let (xs, ys) = (r.num("xsch").unwrap_or(0.0), r.num("ysch").unwrap_or(0.0));
                let (xa, ya) = (r.num("xasp").unwrap_or(1.0), r.num("yasp").unwrap_or(1.0));
                let (w, h) = ((xs * xa) as f32, (ys * ya) as f32);
                if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 {
                    self.render = Render { width: w, height: h };
                }
                if let (Some(s), Some(e)) = (r.num("sfra"), r.num("efra")) {
                    self.scene.frame_start = s as i32;
                    self.scene.frame_end = e as i32;
                    self.scene.frame_current = r.num("cfra").map_or(s as i32, |c| c as i32);
                }
                if let Some(fps) = r.num("frs_sec") {
                    let base = r.num("frs_sec_base").filter(|b| *b > 0.0).unwrap_or(1.0);
                    let fps = (fps / base) as f32;
                    if fps.is_finite() && fps > 0.0 {
                        self.scene.fps = fps;
                    }
                }
            }
        }

        for (old, ma) in ma_blocks {
            // Grease Pencil materials belong to their bGPdata.
            if ma.ptr("gp_style") != 0 {
                continue;
            }
            let m = self.material(&ma);
            let idx = self.scene.add_material(m);
            self.materials.insert(old, idx);
        }

        // Objects, then parents once every object has an index.
        let mut by_ptr = HashMap::with_capacity(ob_blocks.len());
        let mut pending = Vec::with_capacity(ob_blocks.len());
        for (old, ob) in ob_blocks {
            let idx = self.object(&ob)?;
            by_ptr.insert(old, idx);
            pending.push((idx, ob));
        }
        for (idx, ob) in pending {
            let Some(&p) = by_ptr.get(&ob.ptr("parent")) else { continue };
            if p == idx {
                continue;
            }
            self.scene.objects[idx].parent = Some(p);
            // partype (low 4 bits): 4 armature (deform), 7 bone (parsubstr).
            match ob.num("partype").unwrap_or(0.0) as i64 & 15 {
                4 => self.scene.objects[idx].parent_type = ParentType::Armature,
                7 => {
                    let bone = ob.string("parsubstr").unwrap_or_default();
                    if !bone.is_empty() {
                        let o = &mut self.scene.objects[idx];
                        o.parent_type = ParentType::Bone;
                        o.parent_bone = bone;
                    }
                }
                _ => {}
            }
            if let Some(inv) = ob.vec::<16>("parentinv") {
                let inv = Mat4::from_cols_array(inv);
                if inv != Mat4::IDENTITY && inv.to_cols_array().iter().all(|v| v.is_finite()) {
                    let local = inv * self.scene.objects[idx].transform.matrix();
                    self.scene.objects[idx].transform = Transform::from_matrix(&local);
                    let name = &self.scene.objects[idx].name;
                    for a in self.actions.iter_mut().filter(|a| &a.object == name) {
                        a.parent_inverse = Some(inv.to_cols_array());
                    }
                }
            }
        }
        self.scene.active_camera = by_ptr.get(&camera_ptr).copied();
        if self.scene.active_camera.is_none() {
            self.scene.active_camera = self.scene.objects.iter().position(|o| matches!(o.data, ObjectData::Camera(_)));
        }
        if let Some(sc) = sc {
            self.collections(&sc, &by_ptr);
            self.world(&sc);
            physics::scene(f, &sc, &mut self.scene.physics);
            self.compositor(&sc);
        }
        self.resolve_object_refs(&by_ptr);
        Ok((self.scene, self.actions))
    }

    /// The scene's collection tree (master collection = collection 0), in
    /// depth-first order. An object linked into several collections is placed
    /// in the first one met.
    fn collections(&mut self, sc: &View<'f, 'a>, objects: &HashMap<u64, usize>) {
        let f = self.f;
        let master_ptr = sc.ptr("master_collection");
        let Some(master) = f.view_ptr(master_ptr, &["Collection"]) else { return };
        let name = master.id_name();
        self.scene.collections[0].name = if name.is_empty() { "Scene Collection".into() } else { name };
        self.scene.collections[0].visible = collection_visible(&master);
        let mut placed = HashSet::new();
        let mut seen = HashSet::from([master_ptr]);
        let mut stack = vec![(master, 0usize)];
        while let Some((col, ci)) = stack.pop() {
            for co in f.list(col.sub("gobject"), &["CollectionObject"]) {
                if let Some(&oi) = objects.get(&co.ptr("ob")) {
                    if placed.insert(oi) {
                        self.scene.objects[oi].collection = ci;
                    }
                }
            }
            let mut children = Vec::new();
            for cc in f.list(col.sub("children"), &["CollectionChild"]) {
                let cp = cc.ptr("collection");
                if !seen.insert(cp) {
                    continue;
                }
                let Some(child) = f.view_ptr(cp, &["Collection"]) else { continue };
                let idx = self.scene.add_collection(&child.id_name(), Some(ci));
                self.scene.collections[idx].visible = collection_visible(&child);
                children.push((child, idx));
            }
            // Reversed so the first child is visited next (pre-order).
            stack.extend(children.into_iter().rev());
        }
    }

    /// World colour and strength: the Background node when nodes are used,
    /// else the viewport horizon colour.
    fn world(&mut self, sc: &View<'f, 'a>) {
        let f = self.f;
        let Some(wo) = f.view_ptr(sc.ptr("world"), &["World"]) else { return };
        if let (Some(r), Some(g), Some(b)) = (wo.f32("horr"), wo.f32("horg"), wo.f32("horb")) {
            self.scene.world.color = Vec3::new(r, g, b);
            self.scene.world.strength = 1.0;
        }
        if wo.num("use_nodes").unwrap_or(0.0) == 0.0 {
            return;
        }
        if let Some(tree) = f.view_ptr(wo.ptr("nodetree"), &["bNodeTree"]) {
            self.scene.world.node_tree = self.node_tree(&tree);
        }
        for (name, s) in self.node_inputs(&wo, "ShaderNodeBackground") {
            match name.as_str() {
                "Color" => {
                    if let Some(c) = socket_rgba(f, &s) {
                        self.scene.world.color = Vec3::new(c[0], c[1], c[2]);
                    }
                }
                "Strength" => {
                    if let Some(v) = socket_float(f, &s) {
                        self.scene.world.strength = v;
                    }
                }
                _ => {}
            }
        }
    }

    /// The compositing tree (`Scene.nodetree`, used when `Scene.use_nodes`).
    fn compositor(&mut self, sc: &View<'f, 'a>) {
        if sc.num("use_nodes").unwrap_or(0.0) == 0.0 {
            return;
        }
        if let Some(tree) = self.f.view_ptr(sc.ptr("nodetree"), &["bNodeTree"]) {
            if let Some(mut t) = self.node_tree(&tree) {
                t.kind = crate::nodes::TreeKind::Compositor;
                if t.name.is_empty() || t.name == "Shader Nodetree" {
                    t.name = "Compositing Nodetree".into();
                }
                self.scene.compositor = Some(t);
            }
        }
    }

    /// Name and socket of each input of the first `idname` node in the
    /// embedded node tree of `owner` (a material or world).
    fn node_inputs(&self, owner: &View<'f, 'a>, idname: &str) -> Vec<(String, View<'f, 'a>)> {
        let f = self.f;
        let Some(tree) = f.view_ptr(owner.ptr("nodetree"), &["bNodeTree"]) else { return Vec::new() };
        let Some(node) = f.list(tree.sub("nodes"), &["bNode"]).into_iter().find(|n| n.string("idname").as_deref() == Some(idname)) else { return Vec::new() };
        f.list(node.sub("inputs"), &["bNodeSocket"]).into_iter().map(|s| {
            // By identifier: 4.x Principled panels reuse short names (the
            // coat's "Roughness", the emission's "Color").
            let id = s.string("identifier").filter(|i| !i.is_empty()).or_else(|| s.string("name")).unwrap_or_default();
            (id, s)
        })
        .collect()
    }

    /// Transform F-curves of the object's active action.
    fn action(&self, ob: &View<'f, 'a>, object: &str) -> Option<BlendAction> {
        let f = self.f;
        let adt = f.view_ptr(ob.ptr("adt"), &["AnimData"])?;
        let act = f.view_ptr(adt.ptr("action"), &["bAction"])?;
        let mut fcurves = Vec::new();
        // 4.4+ slotted actions.
        let slot = adt.num("slot_handle");
        let kd_n = count(act.num("strip_keyframe_data_array_num").unwrap_or(0.0));
        for kd in f.ptr_array(act.ptr("strip_keyframe_data_array"), kd_n).into_iter().filter_map(|p| f.view_own(p)) {
            let cb_n = count(kd.num("channelbag_array_num").unwrap_or(0.0));
            for cb in f.ptr_array(kd.ptr("channelbag_array"), cb_n).into_iter().filter_map(|p| f.view_own(p)) {
                if slot.is_some() && cb.num("slot_handle") != slot {
                    continue;
                }
                let n = count(cb.num("fcurve_array_num").unwrap_or(0.0));
                fcurves.extend(f.ptr_array(cb.ptr("fcurve_array"), n).into_iter().filter_map(|p| f.view_ptr(p, &["FCurve"])));
            }
        }
        // Up to 4.3 (and 4.4's forward-compatible copy): the `curves` list.
        if fcurves.is_empty() {
            fcurves = f.list(act.sub("curves"), &["FCurve"]);
        }
        let curves: Vec<BlendFCurve> = fcurves.iter().filter_map(|fc| fcurve(f, fc)).collect();
        (!curves.is_empty()).then(|| BlendAction { object: object.to_string(), action: act.id_name(), curves, parent_inverse: None })
    }

    fn object(&mut self, ob: &View<'f, 'a>) -> Result<usize, String> {
        let f = self.f;
        let data = ob.ptr("data");
        let ty = ob.num("type").unwrap_or(0.0) as i64;
        let mut mesh_view = None;
        let od = match ty {
            1 => match f.view_ptr(data, &["Mesh"]) {
                Some(me) => {
                    mesh_view = Some(me);
                    ObjectData::Mesh(self.mesh(data, &me)?)
                }
                None => ObjectData::Empty,
            },
            10 => f.view_ptr(data, &["Light", "Lamp"]).map_or(ObjectData::Empty, |la| ObjectData::Light(light(&la))),
            11 => f.view_ptr(data, &["Camera"]).map_or(ObjectData::Empty, |ca| ObjectData::Camera(self.camera(&ca))),
            22 => f.view_ptr(data, &["Lattice"]).map_or(ObjectData::Empty, |lt| {
                let name = lt.id_name();
                let i = *self.lattices.entry(data).or_insert_with(|| self.scene.add_lattice(&name, rig::lattice(f, &lt)));
                ObjectData::Lattice(i)
            }),
            // OB_GPENCIL_LEGACY: bGPdata (2.8 to 4.2).
            26 => f.view_ptr(data, &["bGPdata"]).map_or(ObjectData::Empty, |gd| {
                let name = gd.id_name();
                let n = count(ob.num("totcol").unwrap_or(0.0)).min(32767);
                let mats = f.ptr_array(ob.ptr("mat"), n);
                let groups = rig::group_names(f, ob.sub("defbase"));
                let i = *self.gpencils.entry(data).or_insert_with(|| self.scene.add_grease_pencil(&name, gpencil::legacy(f, &gd, &mats, groups)));
                ObjectData::GreasePencil(i)
            }),
            25 => f.view_ptr(data, &["bArmature"]).map_or(ObjectData::Empty, |ar| {
                let name = ar.id_name();
                let i = *self.armatures.entry(data).or_insert_with(|| self.scene.add_armature(&name, rig::armature(f, &ar)));
                ObjectData::Armature(i)
            }),
            _ => ObjectData::Empty,
        };
        // Vertex group names lived on the object before 3.0.
        if let ObjectData::Mesh(mi) = od {
            let m = &mut self.scene.meshes[mi];
            if m.vertex_groups.is_empty() {
                m.vertex_groups = rig::group_names(f, ob.sub("defbase"));
            }
        }
        let mut o = Object::new(&ob.id_name(), od);
        o.transform = basis(ob);
        // visibility_flag: OB_HIDE_CAMERA 1<<3 .. OB_HIDE_SHADOW 1<<8, OB_HOLDOUT 1<<9.
        // `visibility_flag` is the runtime name of the file's `restrictflag`.
        if let Some(v) = ob.num_any(&["visibility_flag", "restrictflag"]) {
            let v = v as i64;
            let shown = |bit: i64| v & (1 << bit) == 0;
            o.visibility = sex_vis(shown(3), shown(4), shown(5), shown(6), shown(7), shown(8));
            o.holdout = v & (1 << 9) != 0;
        }
        if let Some(i) = ob.num("index") {
            o.pass_index = i.max(0.0) as u32;
        }
        o.materials = self.slots(ob, mesh_view.as_ref());
        o.physics = physics::object(f, ob);
        if mesh_view.is_some() {
            let groups = match o.data {
                ObjectData::Mesh(mi) => self.scene.meshes[mi].vertex_groups.clone(),
                _ => Vec::new(),
            };
            o.modifiers = modifiers(f, ob, &groups);
            self.modifier_groups(ob);
        }
        o.constraints = rig::constraints(f, ob.sub("constraints"));
        if matches!(o.data, ObjectData::Armature(_)) {
            o.pose = rig::pose(f, ob);
        }
        let hide = ob.num_any(&["visibility_flag", "restrictflag"]).unwrap_or(0.0) as i64;
        o.visible = hide & 1 == 0;
        let idx = self.scene.add_object(o);
        if let Some(a) = self.action(ob, &self.scene.objects[idx].name) {
            self.actions.push(a);
        }
        Ok(idx)
    }

    /// Material slots: the object's own link where `matbits` says so, else the mesh's.
    fn slots(&self, ob: &View<'f, 'a>, me: Option<&View<'f, 'a>>) -> Vec<usize> {
        let f = self.f;
        let ob_n = count(ob.num("totcol").unwrap_or(0.0)).min(32767);
        let me_n = me.map_or(0, |m| count(m.num("totcol").unwrap_or(0.0)).min(32767));
        let n = ob_n.max(me_n);
        let ob_mat = f.ptr_array(ob.ptr("mat"), ob_n);
        let me_mat = me.map_or_else(Vec::new, |m| f.ptr_array(m.ptr("mat"), me_n));
        let bits = f.raw_array(ob.ptr("matbits"), 1, ob_n).unwrap_or(&[]);
        (0..n)
            .map(|i| {
                let on_object = bits.get(i).is_some_and(|&b| b != 0);
                let p = if on_object { ob_mat.get(i) } else { me_mat.get(i).or(ob_mat.get(i)) };
                p.and_then(|p| self.materials.get(p)).copied().unwrap_or(usize::MAX)
            })
            .collect()
    }

    fn camera(&self, ca: &View<'f, 'a>) -> Camera {
        let mut c = Camera::default();
        let (w, h) = (self.render.width, self.render.height);
        let lens = ca.f32("lens").filter(|l| *l > 0.0).unwrap_or(50.0);
        let sx = ca.f32("sensor_x").filter(|s| *s > 0.0).unwrap_or(36.0);
        let sy = ca.f32("sensor_y").filter(|s| *s > 0.0).unwrap_or(24.0);
        // Fit: 0 auto (sensor_x spans the larger side), 1 horizontal, 2 vertical.
        let fit = match ca.num("sensor_fit").unwrap_or(0.0) as i64 {
            1 => Fit::Horizontal(sx),
            2 => Fit::Vertical(sy),
            _ if w >= h => Fit::Horizontal(sx),
            _ => Fit::Vertical(sx),
        };
        let half = |size: f32| (size * 0.5 / lens).atan();
        c.fov_y = match fit {
            Fit::Vertical(s) => 2.0 * half(s),
            Fit::Horizontal(s) => 2.0 * (half(s).tan() * h / w).atan(),
        };
        if ca.num("type").unwrap_or(0.0) as i64 == 1 {
            let os = ca.f32("ortho_scale").unwrap_or(6.0);
            c.ortho_scale = Some(match fit {
                Fit::Vertical(_) => os,
                Fit::Horizontal(_) => os * h / w,
            });
        }
        if let Some(n) = ca.num_any(&["clip_start", "clipsta"]) {
            c.near = n as f32;
        }
        if let Some(n) = ca.num_any(&["clip_end", "clipend"]) {
            c.far = n as f32;
        }
        c.sensor_width = sx;
        c.sensor_height = sy;
        c.sensor_fit = match ca.num("sensor_fit").unwrap_or(0.0) as i64 {
            1 => SensorFit::Horizontal,
            2 => SensorFit::Vertical,
            _ => SensorFit::Auto,
        };
        c.shift_x = ca.f32("shiftx").unwrap_or(0.0);
        c.shift_y = ca.f32("shifty").unwrap_or(0.0);
        if ca.num("type").unwrap_or(0.0) as i64 == 2 {
            c.panorama = Some(match ca.num("panorama_type").unwrap_or(0.0) as i64 {
                1 => PanoramaType::FisheyeEquidistant,
                2 => PanoramaType::FisheyeEquisolid,
                _ => PanoramaType::Equirectangular,
            });
            c.ortho_scale = None;
            for (name, dst) in [("fisheye_fov", &mut c.fisheye_fov), ("fisheye_lens", &mut c.fisheye_lens), ("latitude_min", &mut c.latitude_min), ("latitude_max", &mut c.latitude_max), ("longitude_min", &mut c.longitude_min), ("longitude_max", &mut c.longitude_max)] {
                if let Some(v) = ca.f32(name) {
                    *dst = v;
                }
            }
        }
        if let Some(dof) = ca.sub("dof") {
            c.dof.enabled = dof.num("flag").unwrap_or(0.0) as i64 & 1 != 0;
            c.dof.focus_distance = dof.f32("focus_distance").unwrap_or(c.dof.focus_distance);
            c.dof.fstop = dof.f32("aperture_fstop").unwrap_or(c.dof.fstop);
            c.dof.rotation = dof.f32("aperture_rotation").unwrap_or(0.0);
            c.dof.ratio = dof.f32("aperture_ratio").unwrap_or(1.0);
            c.dof.blades = dof.num("aperture_blades").unwrap_or(0.0).max(0.0) as u32;
        }
        c
    }

    fn material(&mut self, ma: &View<'f, 'a>) -> Material {
        let mut m = Material { name: ma.id_name(), ..Material::default() };
        if let Some(i) = ma.num("index") {
            m.pass_index = i.max(0.0) as u32;
        }
        if let (Some(r), Some(g), Some(b)) = (ma.f32("r"), ma.f32("g"), ma.f32("b")) {
            m.base_color = [r, g, b, ma.f32("a").unwrap_or(1.0)];
        }
        if let Some(v) = ma.f32("metallic") {
            m.metallic = v;
        }
        if let Some(v) = ma.f32("roughness") {
            m.roughness = v;
        }
        // EEVEE settings (4.2 DNA; see export.rs).
        if let Some(v) = ma.num("surface_render_method") {
            m.eevee.render_method = if v == 1.0 { crate::scene::RenderMethod::Blended } else { crate::scene::RenderMethod::Dithered };
        }
        if let Some(b) = ma.num("blend_flag").map(|b| b as i64) {
            m.eevee.backface_culling = b & 1 != 0;
            m.eevee.screen_refraction = b & 4 != 0;
            m.eevee.backface_culling_shadow = b & 8 != 0;
            m.eevee.transparent_shadows = b & 16 != 0;
        }
        if let Some(v) = ma.f32("refract_depth").filter(|v| v.is_finite()) {
            m.eevee.refraction_depth = v;
        }
        if ma.num("use_nodes") != Some(0.0) {
            self.principled(ma, &mut m);
            if let Some(tree) = self.f.view_ptr(ma.ptr("nodetree"), &["bNodeTree"]) {
                m.node_tree = self.node_tree(&tree);
                // An image on the Principled base colour shows in the viewport.
                if let Some(t) = &m.node_tree {
                    let mut probe = Material { node_tree: Some(t.clone()), ..m.clone() };
                    if probe.sync_from_tree() && probe.base_color_texture.is_some() {
                        m.base_color_texture = probe.base_color_texture;
                        m.base_color = probe.base_color;
                    }
                }
            }
        }
        m
    }

    /// Overlay the inputs of the first Principled BSDF node, if any.
    fn principled(&self, ma: &View<'f, 'a>, m: &mut Material) {
        let f = self.f;
        let mut emission_color = None;
        let mut emission_strength = None;
        for (name, s) in self.node_inputs(ma, "ShaderNodeBsdfPrincipled") {
            let rgba = || socket_rgba(f, &s);
            let float = || socket_float(f, &s);
            match name.as_str() {
                "Base Color" => {
                    if let Some(c) = rgba() {
                        m.base_color = [c[0], c[1], c[2], m.base_color[3]];
                    }
                }
                "Alpha" => m.base_color[3] = float().unwrap_or(m.base_color[3]),
                "Metallic" => m.metallic = float().unwrap_or(m.metallic),
                "Roughness" => m.roughness = float().unwrap_or(m.roughness),
                "IOR" => m.ior = float().unwrap_or(m.ior),
                "Transmission" | "Transmission Weight" => m.transmission = float().unwrap_or(m.transmission),
                "Emission" | "Emission Color" => emission_color = rgba(),
                "Emission Strength" => emission_strength = float(),
                _ => {}
            }
        }
        if let Some(c) = emission_color {
            m.emission = Vec3::new(c[0], c[1], c[2]);
            // Before 2.91 there was no strength input: the colour was the radiance.
            m.emission_strength = emission_strength.unwrap_or(1.0);
        }
    }

    /// Build the mesh at `ptr` once; objects sharing it share the scene mesh.
    fn mesh(&mut self, ptr: u64, me: &View<'f, 'a>) -> Result<usize, String> {
        if let Some(&i) = self.meshes.get(&ptr) {
            return Ok(i);
        }
        let name = me.id_name();
        let mesh = read_mesh(self.f, me).map_err(|e| format!("blend: mesh {name:?}: {e}"))?;
        let idx = self.scene.add_mesh(&name, mesh);
        self.meshes.insert(ptr, idx);
        Ok(idx)
    }
}

enum Fit {
    Horizontal(f32),
    Vertical(f32),
}

fn socket_rgba(f: &BlendFile<'_>, s: &View<'_, '_>) -> Option<[f32; 4]> {
    f.view_ptr(s.ptr("default_value"), &["bNodeSocketValueRGBA"]).and_then(|v| v.vec::<4>("value"))
}

fn socket_float(f: &BlendFile<'_>, s: &View<'_, '_>) -> Option<f32> {
    f.view_ptr(s.ptr("default_value"), &["bNodeSocketValueFloat"]).and_then(|v| v.f32("value"))
}

/// `Collection.flag` bit 0: disabled in viewports.
fn collection_visible(c: &View<'_, '_>) -> bool {
    c.num("flag").unwrap_or(0.0) as i64 & 1 == 0
}

/// A non-negative integer setting, clamped to `max`.
fn setting_u32(v: &View<'_, '_>, name: &str, default: u32, max: u32) -> u32 {
    match v.num(name) {
        Some(x) if x.is_finite() => x.clamp(0.0, max as f64) as u32,
        _ => default,
    }
}

/// A finite float setting.
fn setting_f32(v: &View<'_, '_>, name: &str, default: f32) -> f32 {
    v.f32(name).filter(|x| x.is_finite()).unwrap_or(default)
}

/// An imported transform F-curve, or `None` for other properties.
fn fcurve(f: &BlendFile<'_>, fc: &View<'_, '_>) -> Option<BlendFCurve> {
    let path = f.cstr_at(fc.ptr("rna_path"))?;
    if !ANIMATED_PATHS.contains(&path.as_str()) {
        return None;
    }
    let index = count(fc.num("array_index").unwrap_or(0.0));
    if index >= 4 {
        return None;
    }
    let n = count(fc.num("totvert").unwrap_or(0.0));
    let mut keys = Vec::new();
    let bezt_ptr = fc.ptr("bezt");
    if let Some((size, vec_m, ipo_m)) = f.struct_idx(&["BezTriple"]).and_then(|s| {
        let sd = &f.sdna.structs[s];
        let vm = sd.members.get("vec").filter(|m| !m.is_ptr && m.len >= 8)?;
        let im = sd.members.get("ipo").filter(|m| !m.is_ptr);
        (sd.size > 0).then_some((sd.size, vm, im))
    }) {
        if let Some(raw) = f.raw_array(bezt_ptr, size, n) {
            keys.reserve(n);
            let e = f.e;
            for ch in raw.chunks_exact(size) {
                let (v0, v1, v3, v4, v6, v7) = if vec_m.prim == Prim::F32 && vec_m.elem == 4 {
                    let base = vec_m.offset;
                    let (Some(v3), Some(v4)) = (e.f32(ch, base + 12), e.f32(ch, base + 16)) else { continue };
                    (e.f32(ch, base), e.f32(ch, base + 4), v3, v4, e.f32(ch, base + 24), e.f32(ch, base + 28))
                } else {
                    let v = |k: usize| e.prim(ch, vec_m.offset + k * vec_m.elem, vec_m.prim).map(|x| x as f32);
                    let (Some(v3), Some(v4)) = (v(3), v(4)) else { continue };
                    (v(0), v(1), v3, v4, v(6), v(7))
                };
                if !v3.is_finite() || !v4.is_finite() {
                    continue;
                }
                let handles = match (v0, v1, v6, v7) {
                    (Some(a), Some(b), Some(c), Some(d)) => Some([[a, b], [c, d]]),
                    _ => None,
                };
                let ipo = ipo_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(2.0) as u8;
                keys.push(BlendKey { frame: v3, value: v4, interpolation: ipo, handles });
            }
        }
    }
    if keys.is_empty() {
        let fpt_ptr = fc.ptr("fpt");
        if let Some((size, vec_m)) = f.struct_idx(&["FPoint"]).and_then(|s| {
            let sd = &f.sdna.structs[s];
            let vm = sd.members.get("vec").filter(|m| !m.is_ptr && m.len >= 2)?;
            (sd.size > 0).then_some((sd.size, vm))
        }) {
            if let Some(raw) = f.raw_array(fpt_ptr, size, n) {
                keys.reserve(n);
                let e = f.e;
                for ch in raw.chunks_exact(size) {
                    let (Some(frame), Some(value)) = (
                        e.prim(ch, vec_m.offset, vec_m.prim).map(|x| x as f32),
                        e.prim(ch, vec_m.offset + vec_m.elem, vec_m.prim).map(|x| x as f32),
                    ) else {
                        continue;
                    };
                    if frame.is_finite() && value.is_finite() {
                        keys.push(BlendKey { frame, value, interpolation: INTERP_LINEAR, handles: None });
                    }
                }
            }
        }
    }
    (!keys.is_empty()).then_some(BlendFCurve { path, index, keys })
}

/// The object's modifier stack (`Object.modifiers`, a ListBase of
/// `*ModifierData` structs, each starting with a `ModifierData modifier`
/// header). Stack entries switched off in the viewport (`mode` bit 0) and
/// types Polyamour lacks are skipped.
fn modifiers(f: &BlendFile<'_>, ob: &View<'_, '_>, groups: &[String]) -> Vec<Modifier> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut p = ob.sub("modifiers").map_or(0, |l| l.ptr("first"));
    while p != 0 && seen.insert(p) && out.len() < 1000 {
        let Some(v) = f.block(p).and_then(|b| f.block_view(b)) else { break };
        let Some(md) = v.sub("modifier") else { break };
        p = md.ptr("next");
        if md.num("mode").is_some_and(|m| (m as i64) & 1 == 0) {
            continue;
        }
        if let Some(m) = physics::modifier(f, ob, &v, groups).or_else(|| modifier(f, &v)) {
            out.push(m);
        }
    }
    out
}

/// Map one modifier block (read as its concrete SDNA struct) to a
/// [`Modifier`]; `None` for types or settings sex-3d cannot evaluate.
fn modifier_classic(md: &View<'_, '_>) -> Option<Modifier> {
    let flags = |name: &str| md.num(name).unwrap_or(0.0) as i64;
    Some(match md.struct_name() {
        "MirrorModifierData" => {
            let fl = flags("flag");
            Modifier::Mirror { x: fl & 1 << 3 != 0, y: fl & 1 << 4 != 0, z: fl & 1 << 5 != 0, merge: fl & 1 << 7 == 0, merge_distance: setting_f32(md, "tolerance", 0.001).max(0.0) }
        }
        "SubsurfModifierData" => Modifier::Subdivision { levels: setting_u32(md, "levels", 1, crate::modifiers::MAX_SUBDIVISION_LEVELS), simple: flags("subdivType") == 1 },
        "ArrayModifierData" => {
            let ot = md.num("offset_type").map_or(2, |v| v as i64);
            let vec = |name: &str, on: bool| if on { md.vec::<3>(name).filter(|v| v.iter().all(|x| x.is_finite())).unwrap_or([0.0; 3]) } else { [0.0; 3] };
            Modifier::Array { count: setting_u32(md, "count", 2, 10_000).max(1), relative: vec("scale", ot & 2 != 0), constant: vec("offset", ot & 1 != 0), merge: flags("flags") & 1 != 0 }
        }
        "SolidifyModifierData" => Modifier::Solidify { thickness: setting_f32(md, "offset", 0.01), offset: setting_f32(md, "offset_fac", -1.0) },
        "BevelModifierData" => {
            let vertex_only = if md.has("affect_type") { flags("affect_type") == 0 } else { flags("flags") & 1 << 1 != 0 };
            let lim = flags("lim_flags");
            if vertex_only || lim & (1 << 4 | 1 << 5) != 0 {
                return None; // vertex bevels and weight / vertex-group limits
            }
            let angle = if lim & 1 << 3 != 0 { setting_f32(md, "bevel_angle", 30f32.to_radians()) } else { 0.0 };
            Modifier::Bevel { width: setting_f32(md, "value", 0.1), segments: setting_u32(md, "res", 1, 1000).max(1), angle }
        }
        "TriangulateModifierData" => Modifier::Triangulate,
        "WeldModifierData" => Modifier::Weld { distance: setting_f32(md, "merge_dist", 0.001).max(0.0) },
        "DisplaceModifierData" => {
            // Without a texture Blender offsets by (1 - midlevel) * strength.
            let dir = md.num("direction").map_or(3, |v| v as i64);
            if md.ptr("texture") != 0 || !(dir == 3 || dir == 5) {
                return None;
            }
            Modifier::Displace { strength: (1.0 - setting_f32(md, "midlevel", 0.5)) * setting_f32(md, "strength", 1.0), vertex_group: None, invert_vertex_group: false }
        }
        "SmoothModifierData" => Modifier::Smooth { factor: setting_f32(md, "fac", 0.5), iterations: setting_u32(md, "repeat", 1, 10_000), vertex_group: None, invert_vertex_group: false },
        _ => return None,
    })
}

/// One `*ModifierData` struct as a [`Modifier`], with its vertex group.
fn modifier(f: &BlendFile<'_>, v: &View<'_, '_>) -> Option<Modifier> {
    let mut m = rig::modifier(f, v).or_else(|| modifier_base(f, v))?;
    if let (Some((g, inv)), Some((mg, minv))) = (rig::modifier_vertex_group(v), m.vertex_group_mut()) {
        *mg = (!g.is_empty()).then_some(g);
        *minv = inv;
    }
    Some(m)
}

/// One `*ModifierData` struct as a [`Modifier`], by its DNA struct name.
/// Member names and flag bits follow Blender's `DNA_modifier_types.h`.
fn modifier_base(f: &BlendFile<'_>, v: &View<'_, '_>) -> Option<Modifier> {
    let flag = |name: &str| v.num(name).unwrap_or(0.0) as i64;
    let fl = |name: &str, d: f32| v.f32(name).filter(|x| x.is_finite()).unwrap_or(d);
    let int = |name: &str, d: u32| v.num(name).filter(|x| x.is_finite() && *x >= 0.0).map_or(d, |x| x.min(u32::MAX as f64) as u32);
    let bit = |name: &str, b: i64| flag(name) & b != 0;
    let object_name = |name: &str| f.view_ptr(v.ptr(name), &["Object"]).map(|o| o.id_name()).unwrap_or_default();
    // The nine original types keep their stricter mapping (vertex bevels,
    // textured or axis displaces and weight limits are skipped).
    if matches!(
        v.struct_name(),
        "MirrorModifierData" | "SubsurfModifierData" | "ArrayModifierData" | "SolidifyModifierData" | "BevelModifierData" | "TriangulateModifierData" | "WeldModifierData" | "DisplaceModifierData" | "SmoothModifierData"
    ) {
        return modifier_classic(v);
    }
    let mut m = match f.sdna.structs[v.s].name.as_str() {
        "SubsurfModifierData" => Modifier::Subdivision { levels: int("levels", 1).min(6), simple: flag("subdivType") == 1 },
        "MirrorModifierData" => {
            let fg = flag("flag");
            let (mut x, y, z) = (fg & (1 << 3) != 0, fg & (1 << 4) != 0, fg & (1 << 5) != 0);
            if !(x || y || z) {
                x = true;
            }
            Modifier::Mirror { x, y, z, merge: fg & (1 << 7) == 0, merge_distance: fl("tolerance", 0.001) }
        }
        "ArrayModifierData" => {
            let ot = flag("offset_type");
            let rel = if ot & 2 != 0 { v.vec::<3>("scale").unwrap_or([1.0, 0.0, 0.0]) } else { [0.0; 3] };
            let con = if ot & 1 != 0 { v.vec::<3>("offset").unwrap_or([0.0; 3]) } else { [0.0; 3] };
            Modifier::Array { count: int("count", 2).clamp(1, 10_000), relative: rel, constant: con, merge: bit("flags", 1) }
        }
        "SolidifyModifierData" => Modifier::Solidify { thickness: fl("offset", 0.01), offset: fl("offset_fac", -1.0) },
        "BevelModifierData" => Modifier::Bevel { width: fl("value", 0.1), segments: int("res", 1).max(1), angle: if bit("lim_flags", 1 << 3) { fl("bevel_angle", 0.5236) } else { 0.0 } },
        "TriangulateModifierData" => Modifier::Triangulate,
        "WeldModifierData" => Modifier::Weld { distance: fl("merge_dist", 0.001) },
        "DisplaceModifierData" => Modifier::Displace { strength: fl("strength", 1.0), vertex_group: None, invert_vertex_group: false },
        "SmoothModifierData" => Modifier::Smooth { factor: fl("fac", 0.5), iterations: int("repeat", 1), vertex_group: None, invert_vertex_group: false },
        "DecimateModifierData" => Modifier::Decimate {
            mode: match flag("mode") {
                1 => DecimateMode::Unsubdivide,
                2 => DecimateMode::Planar,
                _ => DecimateMode::Collapse,
            },
            ratio: fl("percent", 1.0),
            iterations: int("iter", 0),
            angle: fl("angle", 0.0873),
            triangulate: bit("flag", 1 << 1),
        },
        "RemeshModifierData" => Modifier::Remesh {
            mode: match flag("mode") {
                0 => RemeshMode::Blocks,
                1 | 2 => RemeshMode::Smooth,
                _ => RemeshMode::Voxel,
            },
            voxel_size: fl("voxel_size", 0.1),
            octree_depth: int("depth", 4).clamp(1, 12),
            scale: fl("scale", 0.9),
            smooth_shade: bit("flag", 1 << 1),
        },
        "ScrewModifierData" => Modifier::Screw {
            axis: int("axis", 2).min(2) as u8,
            angle: fl("angle", std::f32::consts::TAU),
            steps: int("steps", 16).clamp(1, 10_000),
            screw_offset: fl("screw_ofs", 0.0),
            iterations: int("iter", 1).clamp(1, 10_000),
            merge: bit("flag", 1 << 8),
            merge_distance: fl("merge_dist", 0.01),
            flip: bit("flag", 1),
            smooth_shade: bit("flag", 1 << 5),
        },
        "WireframeModifierData" => Modifier::Wireframe {
            thickness: fl("offset", 0.02),
            offset: fl("offset_fac", -1.0),
            even: bit("flag", 1 << 3),
            relative: bit("flag", 1 << 4),
            boundary: bit("flag", 1 << 2),
            replace: bit("flag", 1 << 1),
        },
        "EdgeSplitModifierData" => Modifier::EdgeSplit { angle: fl("split_angle", 0.5236), use_angle: bit("flags", 1 << 1) },
        "NodesModifierData" => {
            // The group itself is imported by `Importer::modifier_groups`.
            let (group, inputs) = geonodes::nodes_modifier(f, v);
            Modifier::Nodes { group: f.view_ptr(group, &["bNodeTree"]).map(|t| t.id_name()).unwrap_or_default(), inputs }
        }
        "BuildModifierData" => Modifier::Build { start: fl("start", 1.0), length: fl("length", 100.0), reverse: bit("flag", 1 << 1), random: bit("flag", 1), seed: int("seed", 0) },
        "BooleanModifierData" => Modifier::Boolean {
            object: object_name("object"),
            operation: match flag("operation") {
                0 => BooleanOp::Intersect,
                1 => BooleanOp::Union,
                _ => BooleanOp::Difference,
            },
        },
        "SimpleDeformModifierData" => Modifier::SimpleDeform {
            mode: match flag("mode") {
                2 => SimpleDeformMode::Bend,
                3 => SimpleDeformMode::Taper,
                4 => SimpleDeformMode::Stretch,
                _ => SimpleDeformMode::Twist,
            },
            axis: int("deform_axis", 2).min(2) as u8,
            factor: fl("factor", 0.7854),
            limits: v.vec::<2>("limit").unwrap_or([0.0, 1.0]),
            lock: [bit("axis", 1), bit("axis", 2), bit("axis", 4)],
            vertex_group: None,
            invert_vertex_group: false,
        },
        "CastModifierData" => Modifier::Cast {
            kind: match flag("type") {
                1 => CastType::Cylinder,
                2 => CastType::Cuboid,
                _ => CastType::Sphere,
            },
            factor: fl("fac", 0.5),
            radius: fl("radius", 0.0),
            size: fl("size", 0.0),
            axes: [bit("flag", 1 << 1), bit("flag", 1 << 2), bit("flag", 1 << 3)],
            size_from_radius: bit("flag", 1 << 5),
            vertex_group: None,
            invert_vertex_group: false,
        },
        "WaveModifierData" => Modifier::Wave {
            x: bit("flag", 1 << 1),
            y: bit("flag", 1 << 2),
            cyclic: bit("flag", 1 << 3),
            normals: bit("flag", 1 << 4),
            falloff: fl("falloff", 0.0),
            height: fl("height", 0.5),
            width: fl("width", 1.5),
            narrowness: fl("narrow", 1.5),
            speed: fl("speed", 0.25),
            time_offset: fl("timeoffs", 0.0),
            lifetime: fl("lifetime", 0.0),
            damping: fl("damp", 10.0),
            start: [fl("startx", 0.0), fl("starty", 0.0)],
            vertex_group: None,
            invert_vertex_group: false,
        },
        "ShrinkwrapModifierData" => Modifier::Shrinkwrap {
            target: object_name("target"),
            method: match flag("shrinkType") {
                1 | 3 => ShrinkwrapMethod::Project,
                2 => ShrinkwrapMethod::NearestVertex,
                _ => ShrinkwrapMethod::NearestSurfacePoint,
            },
            offset: fl("keepDist", 0.0),
            axes: [bit("projAxis", 1), bit("projAxis", 2), bit("projAxis", 4)],
            positive: bit("shrinkOpts", 1),
            negative: bit("shrinkOpts", 2),
            vertex_group: None,
            invert_vertex_group: false,
        },
        "LaplacianSmoothModifierData" => Modifier::LaplacianSmooth {
            iterations: int("repeat", 1),
            factor: fl("lambda", 0.01),
            border: fl("lambda_border", 0.01),
            axes: [bit("flag", 1 << 1), bit("flag", 1 << 2), bit("flag", 1 << 3)],
            preserve_volume: bit("flag", 1 << 4),
            normalized: bit("flag", 1 << 5),
            vertex_group: None,
            invert_vertex_group: false,
        },
        "CorrectiveSmoothModifierData" => Modifier::CorrectiveSmooth {
            factor: fl("lambda", 0.5),
            iterations: int("repeat", 5),
            scale: fl("scale", 1.0),
            length_weighted: flag("smooth_type") == 1,
            only_smooth: bit("flag", 1 << 1),
            vertex_group: None,
            invert_vertex_group: false,
        },
        "WeightedNormalModifierData" => Modifier::WeightedNormal { keep_sharp: bit("flag", 1) },
        _ => return None,
    };
    // Keep counts in the ranges the UI and polyops accept.
    if let Modifier::Smooth { iterations, .. } | Modifier::LaplacianSmooth { iterations, .. } | Modifier::CorrectiveSmooth { iterations, .. } = &mut m {
        *iterations = (*iterations).min(10_000);
    }
    Some(m)
}

fn light(la: &View<'_, '_>) -> Light {
    let mut l = Light::default();
    let ty = la.num("type").unwrap_or(0.0) as i64;
    l.kind = match ty {
        1 | 3 => LightKind::Sun,
        2 => LightKind::Spot { angle: la.f32("spotsize").unwrap_or(std::f32::consts::FRAC_PI_4), blend: la.f32("spotblend").unwrap_or(0.15) },
        4 => LightKind::Area { size: la.f32("area_size").unwrap_or(1.0) },
        _ => LightKind::Point,
    };
    if let (Some(r), Some(g), Some(b)) = (la.f32("r"), la.f32("g"), la.f32("b")) {
        l.color = Vec3::new(r, g, b);
    }
    // 4.x files keep the power in `energy_new` (`energy` is the deprecated copy).
    if let Some(e) = la.f32("energy_new").or_else(|| la.f32("energy")) {
        l.power = e;
    }
    match l.kind {
        LightKind::Sun => {
            if let Some(a) = la.f32("sun_angle") {
                l.radius = a;
            }
        }
        LightKind::Point | LightKind::Spot { .. } => {
            let r = if la.has("radius") { la.f32("radius") } else { la.f32("area_size") };
            if let Some(r) = r {
                l.radius = r;
            }
        }
        LightKind::Area { .. } => {
            // Square 0, Rectangle 1, Disk 4, Ellipse 5.
            l.shape = match la.num("area_shape").unwrap_or(0.0) as i64 {
                1 => AreaShape::Rectangle,
                4 => AreaShape::Disk,
                5 => AreaShape::Ellipse,
                _ => AreaShape::Square,
            };
            l.size_y = la.f32("area_sizey").unwrap_or(l.size_y);
            l.spread = la.f32("area_spread").unwrap_or(l.spread);
        }
    }
    // LA_SHADOW.
    if let Some(m) = la.num("mode") {
        l.cast_shadow = m as i64 & 1 != 0;
    }
    l
}

#[allow(clippy::fn_params_excessive_bools)]
fn sex_vis(camera: bool, diffuse: bool, glossy: bool, transmission: bool, volume_scatter: bool, shadow: bool) -> RayVisibility {
    RayVisibility { camera, diffuse, glossy, transmission, volume_scatter, shadow }
}

/// Euler rotation with Blender's rotation-mode axis order (first letter applied first).
fn euler(r: Vec3, mode: i64) -> Quat {
    let ax = |i: usize| match i {
        0 => Quat::from_axis_angle(Vec3::X, r.x),
        1 => Quat::from_axis_angle(Vec3::Y, r.y),
        _ => Quat::from_axis_angle(Vec3::Z, r.z),
    };
    let order: [usize; 3] = match mode {
        2 => [0, 2, 1], // XZY
        3 => [1, 0, 2], // YXZ
        4 => [1, 2, 0], // YZX
        5 => [2, 0, 1], // ZXY
        6 => [2, 1, 0], // ZYX
        _ => [0, 1, 2], // XYZ
    };
    ax(order[2]) * ax(order[1]) * ax(order[0])
}

/// The object's local basis from loc/rot/scale (plus deltas), falling back to its stored matrix.
fn basis(ob: &View<'_, '_>) -> Transform {
    let Some(loc) = ob.vec3("loc") else {
        let m = ob.vec::<16>("object_to_world").or_else(|| ob.vec::<16>("obmat"));
        return m.map_or_else(Transform::default, |m| Transform::from_matrix(&Mat4::from_cols_array(m)));
    };
    let location = loc + ob.vec3("dloc").unwrap_or(Vec3::ZERO);
    let mut scale = ob.vec3("scale").or_else(|| ob.vec3("size")).unwrap_or(Vec3::ONE);
    if let Some(ds) = ob.vec3("dscale").filter(|d| *d != Vec3::ZERO) {
        scale = scale.mul_elem(ds);
    }
    let mode = ob.num("rotmode").unwrap_or(1.0) as i64;
    let rotation = match mode {
        0 => {
            let q = |n: &str| ob.vec::<4>(n).map(|q| Quat { w: q[0], x: q[1], y: q[2], z: q[3] }.normalize());
            q("dquat").unwrap_or(Quat::IDENTITY) * q("quat").unwrap_or(Quat::IDENTITY)
        }
        -1 => {
            let axis = ob.vec3("rotAxis").unwrap_or(Vec3::Y);
            let angle = ob.f32("rotAngle").unwrap_or(0.0);
            let dq = euler(ob.vec3("drot").unwrap_or(Vec3::ZERO), 1);
            if axis.length_squared() > 0.0 { dq * Quat::from_axis_angle(axis, angle) } else { dq }
        }
        _ => {
            let rot = ob.vec3("rot").unwrap_or(Vec3::ZERO);
            let drot = ob.vec3("drot").unwrap_or(Vec3::ZERO);
            euler(drot, mode) * euler(rot, mode)
        }
    };
    Transform { location, rotation, scale }
}

// ---------------------------------------------------------------------------
// Meshes

/// One CustomData layer.
struct Layer {
    ty: i64,
    name: String,
    active_rnd: usize,
    data: u64,
}

/// The layers of the first CustomData member of `names` (4.0 renamed `vdata` to `vert_data`, ...).
fn layers(f: &BlendFile<'_>, me: &View<'_, '_>, names: &[&str]) -> Vec<Layer> {
    let Some(cd) = names.iter().find_map(|n| me.sub(n)) else { return Vec::new() };
    let n = count(cd.num("totlayer").unwrap_or(0.0));
    let Some(s) = f.struct_idx(&["CustomDataLayer"]) else { return Vec::new() };
    let sd = &f.sdna.structs[s];
    let size = sd.size;
    if size == 0 {
        return Vec::new();
    }
    let ptr = cd.ptr("layers");
    let Some(block) = f.block(ptr) else { return Vec::new() };
    let n = n.min(block.data.len() / size);
    let ty_m = sd.members.get("type").filter(|m| !m.is_ptr);
    let name_m = sd.members.get("name").filter(|m| !m.is_ptr && m.elem == 1);
    let ar_m = sd.members.get("active_rnd").filter(|m| !m.is_ptr);
    let data_m = sd.members.get("data").filter(|m| m.is_ptr);
    let e = f.e;
    let mut out = Vec::with_capacity(n);
    for ch in block.data[..n * size].chunks_exact(size) {
        out.push(Layer {
            ty: ty_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0) as i64,
            name: name_m.and_then(|m| ch.get(m.offset..m.offset + m.len)).map(c_string).unwrap_or_default(),
            active_rnd: count(ar_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(0.0)),
            data: data_m.and_then(|m| f.read_ptr(ch, m.offset)).unwrap_or(0),
        });
    }
    out
}

fn named<'l>(ls: &'l [Layer], name: &str) -> Option<&'l Layer> {
    ls.iter().find(|l| l.name == name && l.data != 0)
}
fn typed(ls: &[Layer], ty: i64) -> Option<&Layer> {
    ls.iter().find(|l| l.ty == ty && l.data != 0)
}

/// Compact open-addressed edge set keyed by packed `(min(a,b), max(a,b))`.
struct EdgeSet {
    slots: Vec<u64>,
    len: usize,
    mask: usize,
}

impl EdgeSet {
    fn with_capacity(cap: usize) -> Self {
        let size = cap.saturating_mul(2).max(16).next_power_of_two();
        Self { slots: vec![u64::MAX; size], len: 0, mask: size - 1 }
    }
    #[inline]
    fn pack(a: u32, b: u32) -> u64 {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        ((lo as u64) << 32) | (hi as u64)
    }
    #[inline]
    fn hash(key: u64, mask: usize) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize & mask
    }
    fn grow(&mut self) {
        let new_size = self.slots.len() * 2;
        let new_mask = new_size - 1;
        let mut new_slots = vec![u64::MAX; new_size];
        for &k in &self.slots {
            if k != u64::MAX {
                let mut idx = Self::hash(k, new_mask);
                while new_slots[idx] != u64::MAX {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = k;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
    #[inline]
    fn insert(&mut self, a: u32, b: u32) {
        let key = Self::pack(a, b);
        if key == u64::MAX {
            return;
        }
        if (self.len + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let mut idx = Self::hash(key, self.mask);
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return;
            }
            if cur == u64::MAX {
                self.slots[idx] = key;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
    #[inline]
    fn contains(&self, a: u32, b: u32) -> bool {
        let key = Self::pack(a, b);
        if key == u64::MAX {
            return false;
        }
        let mut idx = Self::hash(key, self.mask);
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return true;
            }
            if cur == u64::MAX {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Bulk-decode `n` tightly packed `f32x3` vertices.
fn decode_vec3_packed(e: Endian, d: &[u8], n: usize) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(n);
    if !e.big {
        for c in d.chunks_exact(12) {
            out.push(Vec3::new(
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            ));
        }
    } else {
        for c in d.chunks_exact(12) {
            out.push(Vec3::new(
                f32::from_be_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_be_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_be_bytes([c[8], c[9], c[10], c[11]]),
            ));
        }
    }
    out
}

/// Direct raw-byte source for per-corner vertex indices (avoids intermediate `Vec<i64>`).
enum CornerVertSource<'a> {
    RawI32(&'a [u8]),
    StructI32 { data: &'a [u8], size: usize, offset: usize },
    StructGeneric { data: &'a [u8], size: usize, offset: usize, prim: Prim },
}

impl<'a> CornerVertSource<'a> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            CornerVertSource::RawI32(d) => d.len() / 4,
            CornerVertSource::StructI32 { data, size, .. } | CornerVertSource::StructGeneric { data, size, .. } => data.len() / size,
        }
    }
    #[inline]
    fn read_range(&self, e: Endian, start: usize, end: usize, nv: usize) -> Result<Vec<u32>, String> {
        let len = end - start;
        let mut out = Vec::with_capacity(len);
        match *self {
            CornerVertSource::RawI32(d) => {
                let slice = &d[start * 4..end * 4];
                if !e.big {
                    for c in slice.chunks_exact(4) {
                        let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if v >= 0 && (v as usize) < nv {
                            out.push(v as u32);
                        } else {
                            return Err(format!("vertex index {v} out of range"));
                        }
                    }
                } else {
                    for c in slice.chunks_exact(4) {
                        let v = i32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                        if v >= 0 && (v as usize) < nv {
                            out.push(v as u32);
                        } else {
                            return Err(format!("vertex index {v} out of range"));
                        }
                    }
                }
            }
            CornerVertSource::StructI32 { data, size, offset } => {
                let slice = &data[start * size..end * size];
                if !e.big {
                    for c in slice.chunks_exact(size) {
                        let v = i32::from_le_bytes([c[offset], c[offset + 1], c[offset + 2], c[offset + 3]]);
                        if v >= 0 && (v as usize) < nv {
                            out.push(v as u32);
                        } else {
                            return Err(format!("vertex index {v} out of range"));
                        }
                    }
                } else {
                    for c in slice.chunks_exact(size) {
                        let v = i32::from_be_bytes([c[offset], c[offset + 1], c[offset + 2], c[offset + 3]]);
                        if v >= 0 && (v as usize) < nv {
                            out.push(v as u32);
                        } else {
                            return Err(format!("vertex index {v} out of range"));
                        }
                    }
                }
            }
            CornerVertSource::StructGeneric { data, size, offset, prim } => {
                let slice = &data[start * size..end * size];
                for c in slice.chunks_exact(size) {
                    let v = e.prim(c, offset, prim).ok_or("missing or short face corners")? as i64;
                    if v >= 0 && (v as usize) < nv {
                        out.push(v as u32);
                    } else {
                        return Err(format!("vertex index {v} out of range"));
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Direct raw-byte source for per-corner UVs (avoids intermediate `Vec<Vec2>`).
enum CornerUvSource<'a> {
    None,
    RawF32x2(&'a [u8]),
    StructF32x2 { data: &'a [u8], size: usize, offset: usize },
    StructGeneric { data: &'a [u8], size: usize, offset: usize, prim: Prim, elem: usize },
}

impl<'a> CornerUvSource<'a> {
    #[inline]
    fn read_range(&self, e: Endian, start: usize, end: usize) -> Vec<Vec2> {
        let len = end - start;
        match *self {
            CornerUvSource::None => Vec::new(),
            CornerUvSource::RawF32x2(d) => {
                let mut out = Vec::with_capacity(len);
                let slice = &d[start * 8..end * 8];
                if !e.big {
                    for c in slice.chunks_exact(8) {
                        out.push(Vec2::new(
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        ));
                    }
                } else {
                    for c in slice.chunks_exact(8) {
                        out.push(Vec2::new(
                            f32::from_be_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_be_bytes([c[4], c[5], c[6], c[7]]),
                        ));
                    }
                }
                out
            }
            CornerUvSource::StructF32x2 { data, size, offset } => {
                let mut out = Vec::with_capacity(len);
                let slice = &data[start * size..end * size];
                if !e.big {
                    for c in slice.chunks_exact(size) {
                        out.push(Vec2::new(
                            f32::from_le_bytes([c[offset], c[offset + 1], c[offset + 2], c[offset + 3]]),
                            f32::from_le_bytes([c[offset + 4], c[offset + 5], c[offset + 6], c[offset + 7]]),
                        ));
                    }
                } else {
                    for c in slice.chunks_exact(size) {
                        out.push(Vec2::new(
                            f32::from_be_bytes([c[offset], c[offset + 1], c[offset + 2], c[offset + 3]]),
                            f32::from_be_bytes([c[offset + 4], c[offset + 5], c[offset + 6], c[offset + 7]]),
                        ));
                    }
                }
                out
            }
            CornerUvSource::StructGeneric { data, size, offset, prim, elem } => {
                let mut out = Vec::with_capacity(len);
                let slice = &data[start * size..end * size];
                for c in slice.chunks_exact(size) {
                    let u = e.prim(c, offset, prim).unwrap_or(0.0) as f32;
                    let v = e.prim(c, offset + elem, prim).unwrap_or(0.0) as f32;
                    out.push(Vec2::new(u, v));
                }
                out
            }
        }
    }
}

fn read_mesh(f: &BlendFile<'_>, me: &View<'_, '_>) -> Result<Mesh, String> {
    let e = f.e;
    let nv = count(me.num_any(&["verts_num", "totvert"]).unwrap_or(0.0));
    let ne = count(me.num_any(&["edges_num", "totedge"]).unwrap_or(0.0));
    let nf = count(me.num_any(&["faces_num", "totpoly", "polys_num"]).unwrap_or(0.0));
    let nl = count(me.num_any(&["corners_num", "totloop"]).unwrap_or(0.0));
    let ntess = count(me.num_any(&["totface_legacy", "totface"]).unwrap_or(0.0));
    let (vd, ed, pd, ld) = (
        layers(f, me, &["vert_data", "vdata"]),
        layers(f, me, &["edge_data", "edata"]),
        layers(f, me, &["face_data", "pdata"]),
        layers(f, me, &["corner_data", "ldata"]),
    );

    // Positions (direct bulk chunks_exact for both 4.x `position` and legacy `MVert`).
    let positions = if let Some(l) = named(&vd, "position") {
        f.raw_array(l.data, 12, nv).map(|d| decode_vec3_packed(e, d, nv))
    } else {
        let p = typed(&vd, CD_MVERT).map_or(me.ptr("mvert"), |l| l.data);
        f.struct_idx(&["MVert"]).and_then(|s| {
            let sd = &f.sdna.structs[s];
            let co = sd.members.get("co").filter(|m| !m.is_ptr && m.len >= 3)?;
            if sd.size == 0 {
                return None;
            }
            let raw = f.raw_array(p, sd.size, nv)?;
            let mut out = Vec::with_capacity(nv);
            if co.prim == Prim::F32 && co.elem == 4 && co.offset.checked_add(12).is_some_and(|e| e <= sd.size) {
                let off = co.offset;
                if !e.big {
                    for c in raw.chunks_exact(sd.size) {
                        out.push(Vec3::new(
                            f32::from_le_bytes([c[off], c[off + 1], c[off + 2], c[off + 3]]),
                            f32::from_le_bytes([c[off + 4], c[off + 5], c[off + 6], c[off + 7]]),
                            f32::from_le_bytes([c[off + 8], c[off + 9], c[off + 10], c[off + 11]]),
                        ));
                    }
                } else {
                    for c in raw.chunks_exact(sd.size) {
                        out.push(Vec3::new(
                            f32::from_be_bytes([c[off], c[off + 1], c[off + 2], c[off + 3]]),
                            f32::from_be_bytes([c[off + 4], c[off + 5], c[off + 6], c[off + 7]]),
                            f32::from_be_bytes([c[off + 8], c[off + 9], c[off + 10], c[off + 11]]),
                        ));
                    }
                }
            } else {
                for c in raw.chunks_exact(sd.size) {
                    let x = e.prim(c, co.offset, co.prim)? as f32;
                    let y = e.prim(c, co.offset + co.elem, co.prim)? as f32;
                    let z = e.prim(c, co.offset + co.elem * 2, co.prim)? as f32;
                    out.push(Vec3::new(x, y, z));
                }
            }
            Some(out)
        })
    }
    .ok_or("missing or short vertex positions")?;

    let vert = |v: i64| -> Result<u32, String> {
        if v >= 0 && (v as usize) < nv {
            Ok(v as u32)
        } else {
            Err(format!("vertex index {v} out of range"))
        }
    };

    // Faces: stream directly from raw attribute / SDNA struct arrays without
    // intermediate `Vec<View>`, `Vec<i64>`, or `Vec<Vec2>` buffers.
    let mut faces = Vec::new();
    if nf > 0 {
        let offsets_ptr = [me.ptr("face_offset_indices"), me.ptr("poly_offset_indices")].into_iter().find(|&p| p != 0);
        let mpoly_ptr = typed(&pd, CD_MPOLY).map_or(me.ptr("mpoly"), |l| l.data);

        let resolve_corners = || -> Option<CornerVertSource<'_>> {
            if let Some(l) = named(&ld, ".corner_vert") {
                return f.raw_array(l.data, 4, nl).map(CornerVertSource::RawI32);
            }
            let p = typed(&ld, CD_MLOOP).map_or(me.ptr("mloop"), |l| l.data);
            let s = f.struct_idx(&["MLoop"])?;
            let sd = &f.sdna.structs[s];
            let vm = sd.members.get("v").filter(|m| !m.is_ptr)?;
            if sd.size == 0 || vm.offset + vm.elem > sd.size {
                return None;
            }
            let raw = f.raw_array(p, sd.size, nl)?;
            if vm.prim == Prim::I32 && vm.elem == 4 && vm.offset.checked_add(4).is_some_and(|e| e <= sd.size) {
                Some(CornerVertSource::StructI32 { data: raw, size: sd.size, offset: vm.offset })
            } else {
                Some(CornerVertSource::StructGeneric { data: raw, size: sd.size, offset: vm.offset, prim: vm.prim })
            }
        };

        let resolve_uvs = || -> CornerUvSource<'_> {
            let uv_layers: Vec<&Layer> = ld.iter().filter(|l| l.ty == CD_PROP_FLOAT2 && !l.name.starts_with('.') && l.data != 0).collect();
            if let Some(first) = uv_layers.first() {
                let l = uv_layers.get(first.active_rnd).unwrap_or(first);
                if let Some(d) = f.raw_array(l.data, 8, nl) {
                    return CornerUvSource::RawF32x2(d);
                }
            } else {
                let p = ld.iter().filter(|l| l.ty == CD_MLOOPUV && l.data != 0).collect::<Vec<_>>();
                let p = p.first().map_or(me.ptr("mloopuv"), |first| p.get(first.active_rnd).unwrap_or(first).data);
                if let Some(s) = f.struct_idx(&["MLoopUV"]) {
                    let sd = &f.sdna.structs[s];
                    if let Some(uvm) = sd.members.get("uv").filter(|m| !m.is_ptr && m.len >= 2) {
                        if sd.size > 0 {
                            if let Some(raw) = f.raw_array(p, sd.size, nl) {
                                if uvm.prim == Prim::F32 && uvm.elem == 4 && uvm.offset.checked_add(8).is_some_and(|e| e <= sd.size) {
                                    return CornerUvSource::StructF32x2 { data: raw, size: sd.size, offset: uvm.offset };
                                }
                                if uvm.elem.checked_mul(2).and_then(|n| uvm.offset.checked_add(n)).is_some_and(|e| e <= sd.size) {
                                    return CornerUvSource::StructGeneric { data: raw, size: sd.size, offset: uvm.offset, prim: uvm.prim, elem: uvm.elem };
                                }
                            }
                        }
                    }
                }
            }
            CornerUvSource::None
        };

        let mat_raw = named(&pd, "material_index").and_then(|l| f.raw_array(l.data, 4, nf));
        let sharp = named(&pd, "sharp_face").and_then(|l| f.raw_array(l.data, 1, nf));

        if let Some(op) = offsets_ptr {
            let offs_raw = f.raw_array(op, 4, nf + 1).ok_or("short face offsets")?;
            let corners = match resolve_corners() {
                Some(c) => c,
                None => {
                    // Preserve exact error precedence if offsets themselves are bad.
                    let mut prev = e.i32(offs_raw, 0).ok_or("short face offsets")?;
                    for c in offs_raw[4..].chunks_exact(4) {
                        let cur = if !e.big { i32::from_le_bytes([c[0], c[1], c[2], c[3]]) } else { i32::from_be_bytes([c[0], c[1], c[2], c[3]]) };
                        if prev < 0 || cur < prev {
                            return Err("bad face offsets".into());
                        }
                        prev = cur;
                    }
                    return Err("missing or short face corners".into());
                }
            };
            let uvs = resolve_uvs();
            let corner_len = corners.len();
            faces.reserve(nf);
            let mut prev = if !e.big {
                i32::from_le_bytes([offs_raw[0], offs_raw[1], offs_raw[2], offs_raw[3]])
            } else {
                i32::from_be_bytes([offs_raw[0], offs_raw[1], offs_raw[2], offs_raw[3]])
            };
            for (i, c) in offs_raw[4..].chunks_exact(4).enumerate() {
                let cur = if !e.big {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                if prev < 0 || cur < prev {
                    return Err("bad face offsets".into());
                }
                let start = prev as usize;
                let end = cur as usize;
                prev = cur;
                if end > corner_len {
                    return Err("face corners out of range".into());
                }
                let verts = corners.read_range(e, start, end, nv)?;
                let uv = uvs.read_range(e, start, end);
                let material = match mat_raw {
                    Some(mr) => {
                        let o = i * 4;
                        let m = if !e.big {
                            i32::from_le_bytes([mr[o], mr[o + 1], mr[o + 2], mr[o + 3]]) as i64
                        } else {
                            i32::from_be_bytes([mr[o], mr[o + 1], mr[o + 2], mr[o + 3]]) as i64
                        };
                        m.clamp(0, u16::MAX as i64) as u16
                    }
                    None => 0,
                };
                let smooth = match sharp {
                    Some(s) => s[i] == 0,
                    None => true,
                };
                faces.push(Face { verts, uvs: uv, material, smooth });
            }
        } else if let Some((size, raw, ls_m, tl_m, mat_m, flag_m)) = f.struct_idx(&["MPoly"]).and_then(|s| {
            let sd = &f.sdna.structs[s];
            if sd.size == 0 {
                return None;
            }
            let raw = f.raw_array(mpoly_ptr, sd.size, nf)?;
            Some((
                sd.size,
                raw,
                sd.members.get("loopstart").filter(|m| !m.is_ptr),
                sd.members.get("totloop").filter(|m| !m.is_ptr),
                sd.members.get("mat_nr").filter(|m| !m.is_ptr),
                sd.members.get("flag").filter(|m| !m.is_ptr),
            ))
        }) {
            let corners = match resolve_corners() {
                Some(c) => c,
                None => {
                    for ch in raw.chunks_exact(size) {
                        let start = ls_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0);
                        let len = tl_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0);
                        if start < 0.0 || len < 0.0 {
                            return Err("bad polygon".into());
                        }
                    }
                    return Err("missing or short face corners".into());
                }
            };
            let uvs = resolve_uvs();
            let corner_len = corners.len();
            faces.reserve(nf);
            let fast_ls = ls_m.filter(|m| m.prim == Prim::I32 && m.elem == 4 && m.offset.checked_add(4).is_some_and(|e| e <= size)).map(|m| m.offset);
            let fast_tl = tl_m.filter(|m| m.prim == Prim::I32 && m.elem == 4 && m.offset.checked_add(4).is_some_and(|e| e <= size)).map(|m| m.offset);
            let fast_mat = mat_m.filter(|m| m.prim == Prim::I16 && m.elem == 2 && m.offset.checked_add(2).is_some_and(|e| e <= size)).map(|m| m.offset);
            let fast_flag_i16 = flag_m.filter(|m| m.prim == Prim::I16 && m.elem == 2 && m.offset.checked_add(2).is_some_and(|e| e <= size)).map(|m| m.offset);
            let fast_flag_u8 = flag_m.filter(|m| m.prim == Prim::U8 && m.elem == 1 && m.offset.checked_add(1).is_some_and(|e| e <= size)).map(|m| m.offset);
            for (i, ch) in raw.chunks_exact(size).enumerate() {
                let (start_i, len_i) = match (fast_ls, fast_tl) {
                    (Some(lo), Some(to)) => {
                        let (s, l) = if !e.big {
                            (
                                i32::from_le_bytes([ch[lo], ch[lo + 1], ch[lo + 2], ch[lo + 3]]) as i64,
                                i32::from_le_bytes([ch[to], ch[to + 1], ch[to + 2], ch[to + 3]]) as i64,
                            )
                        } else {
                            (
                                i32::from_be_bytes([ch[lo], ch[lo + 1], ch[lo + 2], ch[lo + 3]]) as i64,
                                i32::from_be_bytes([ch[to], ch[to + 1], ch[to + 2], ch[to + 3]]) as i64,
                            )
                        };
                        if s < 0 || l < 0 {
                            return Err("bad polygon".into());
                        }
                        (s as usize, l as usize)
                    }
                    _ => {
                        let start = ls_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0);
                        let len = tl_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0);
                        if start < 0.0 || len < 0.0 {
                            return Err("bad polygon".into());
                        }
                        (start as usize, len as usize)
                    }
                };
                let end = start_i.checked_add(len_i).filter(|&end| end <= corner_len).ok_or("face corners out of range")?;
                let verts = corners.read_range(e, start_i, end, nv)?;
                let uv = uvs.read_range(e, start_i, end);
                let material = match mat_raw {
                    Some(mr) => {
                        let o = i * 4;
                        let m = if !e.big {
                            i32::from_le_bytes([mr[o], mr[o + 1], mr[o + 2], mr[o + 3]]) as i64
                        } else {
                            i32::from_be_bytes([mr[o], mr[o + 1], mr[o + 2], mr[o + 3]]) as i64
                        };
                        m.clamp(0, u16::MAX as i64) as u16
                    }
                    None => {
                        let mat_nr = if let Some(mo) = fast_mat {
                            if !e.big {
                                i16::from_le_bytes([ch[mo], ch[mo + 1]]) as i64
                            } else {
                                i16::from_be_bytes([ch[mo], ch[mo + 1]]) as i64
                            }
                        } else {
                            mat_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(0.0) as i64
                        };
                        mat_nr.clamp(0, u16::MAX as i64) as u16
                    }
                };
                let smooth = match sharp {
                    Some(s) => s[i] == 0,
                    None => {
                        if let Some(fo) = fast_flag_i16 {
                            let fl = if !e.big { i16::from_le_bytes([ch[fo], ch[fo + 1]]) } else { i16::from_be_bytes([ch[fo], ch[fo + 1]]) };
                            fl & 1 != 0
                        } else if let Some(fo) = fast_flag_u8 {
                            ch[fo] & 1 != 0
                        } else {
                            flag_m.and_then(|m| e.prim(ch, m.offset, m.prim)).map_or(true, |fl| fl as i64 & 1 != 0)
                        }
                    }
                };
                faces.push(Face { verts, uvs: uv, material, smooth });
            }
        } else {
            return Err("missing faces".into());
        }
    } else if ntess > 0 {
        // Pre-2.63 meshes: only tessellated triangles and quads.
        let p = typed(&layers(f, me, &["fdata_legacy", "fdata"]), CD_MFACE).map_or(me.ptr("mface"), |l| l.data);
        let (size, raw, v1_m, v2_m, v3_m, v4_m, mat_m, flag_m) = f
            .struct_idx(&["MFace"])
            .and_then(|s| {
                let sd = &f.sdna.structs[s];
                if sd.size == 0 {
                    return None;
                }
                let raw = f.raw_array(p, sd.size, ntess)?;
                Some((
                    sd.size,
                    raw,
                    sd.members.get("v1").filter(|m| !m.is_ptr),
                    sd.members.get("v2").filter(|m| !m.is_ptr),
                    sd.members.get("v3").filter(|m| !m.is_ptr),
                    sd.members.get("v4").filter(|m| !m.is_ptr),
                    sd.members.get("mat_nr").filter(|m| !m.is_ptr),
                    sd.members.get("flag").filter(|m| !m.is_ptr),
                ))
            })
            .ok_or("missing tessfaces")?;
        faces.reserve(ntess);
        let vm = [v1_m, v2_m, v3_m, v4_m];
        for ch in raw.chunks_exact(size) {
            let ids = vm.map(|m| m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(-1.0) as i64);
            let k = if ids[3] == 0 { 3 } else { 4 };
            let mut verts = Vec::with_capacity(k);
            for &id in &ids[..k] {
                verts.push(vert(id)?);
            }
            let material = mat_m.and_then(|m| e.prim(ch, m.offset, m.prim)).unwrap_or(0.0).clamp(0.0, u16::MAX as f64) as u16;
            let smooth = flag_m.and_then(|m| e.prim(ch, m.offset, m.prim)).is_some_and(|fl| fl as i64 & 1 != 0);
            faces.push(Face { verts, uvs: Vec::new(), material, smooth });
        }
    }

    let mut mesh = Mesh { positions, faces, ..Default::default() };
    rig::mesh_extras(f, me, &vd, &mut mesh);
    // Sharp edges and loose (wire) edges, streamed directly from `.edge_verts` or `MEdge`.
    let sharp_edge = named(&ed, "sharp_edge").and_then(|l| f.raw_array(l.data, 1, ne));
    let build_used = |faces: &[Face]| -> EdgeSet {
        let cap = faces.iter().map(|fc| fc.verts.len()).sum::<usize>() / 2;
        let mut set = EdgeSet::with_capacity(cap);
        for fc in faces {
            for (a, b) in fc.edges() {
                set.insert(a, b);
            }
        }
        set
    };
    if let Some(l) = named(&ed, ".edge_verts") {
        if let Some(raw) = f.raw_array(l.data, 8, ne) {
            let used = if mesh.faces.is_empty() { None } else { Some(build_used(&mesh.faces)) };
            if !e.big {
                for (k, c) in raw.chunks_exact(8).enumerate() {
                    let a = vert(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)?;
                    let b = vert(i32::from_le_bytes([c[4], c[5], c[6], c[7]]) as i64)?;
                    if a != b {
                        if sharp_edge.is_some_and(|sh| sh.get(k).is_some_and(|&x| x != 0)) {
                            mesh.sharp_edges.insert((a.min(b), a.max(b)));
                        }
                        if used.as_ref().map_or(true, |u| !u.contains(a, b)) {
                            mesh.loose_edges.push([a, b]);
                        }
                    }
                }
            } else {
                for (k, c) in raw.chunks_exact(8).enumerate() {
                    let a = vert(i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as i64)?;
                    let b = vert(i32::from_be_bytes([c[4], c[5], c[6], c[7]]) as i64)?;
                    if a != b {
                        if sharp_edge.is_some_and(|sh| sh.get(k).is_some_and(|&x| x != 0)) {
                            mesh.sharp_edges.insert((a.min(b), a.max(b)));
                        }
                        if used.as_ref().map_or(true, |u| !u.contains(a, b)) {
                            mesh.loose_edges.push([a, b]);
                        }
                    }
                }
            }
        }
    } else {
        let p = typed(&ed, CD_MEDGE).map_or(me.ptr("medge"), |l| l.data);
        if let Some((size, raw, v1_m, v2_m)) = f.struct_idx(&["MEdge"]).and_then(|s| {
            let sd = &f.sdna.structs[s];
            if sd.size == 0 {
                return None;
            }
            let v1 = sd.members.get("v1").filter(|m| !m.is_ptr)?;
            let v2 = sd.members.get("v2").filter(|m| !m.is_ptr)?;
            let raw = f.raw_array(p, sd.size, ne)?;
            Some((sd.size, raw, v1, v2))
        }) {
            let used = if mesh.faces.is_empty() { None } else { Some(build_used(&mesh.faces)) };
            if matches!(v1_m.prim, Prim::I32 | Prim::U32)
                && v1_m.elem == 4
                && matches!(v2_m.prim, Prim::I32 | Prim::U32)
                && v2_m.elem == 4
                && v1_m.offset.checked_add(4).is_some_and(|e| e <= size)
                && v2_m.offset.checked_add(4).is_some_and(|e| e <= size)
            {
                let (o1, o2) = (v1_m.offset, v2_m.offset);
                let (u1, u2) = (v1_m.prim == Prim::U32, v2_m.prim == Prim::U32);
                let dec = |b: [u8; 4], is_u: bool| -> i64 {
                    if !e.big {
                        if is_u { u32::from_le_bytes(b) as i64 } else { i32::from_le_bytes(b) as i64 }
                    } else if is_u {
                        u32::from_be_bytes(b) as i64
                    } else {
                        i32::from_be_bytes(b) as i64
                    }
                };
                for (k, c) in raw.chunks_exact(size).enumerate() {
                    let a = vert(dec([c[o1], c[o1 + 1], c[o1 + 2], c[o1 + 3]], u1))?;
                    let b = vert(dec([c[o2], c[o2 + 1], c[o2 + 2], c[o2 + 3]], u2))?;
                    if a != b {
                        if sharp_edge.is_some_and(|sh| sh.get(k).is_some_and(|&x| x != 0)) {
                            mesh.sharp_edges.insert((a.min(b), a.max(b)));
                        }
                        if used.as_ref().map_or(true, |u| !u.contains(a, b)) {
                            mesh.loose_edges.push([a, b]);
                        }
                    }
                }
            } else {
                for (k, c) in raw.chunks_exact(size).enumerate() {
                    let (Some(a), Some(b)) = (e.prim(c, v1_m.offset, v1_m.prim), e.prim(c, v2_m.offset, v2_m.prim)) else {
                        break;
                    };
                    let (a, b) = (vert(a as i64)?, vert(b as i64)?);
                    if a != b {
                        if sharp_edge.is_some_and(|sh| sh.get(k).is_some_and(|&x| x != 0)) {
                            mesh.sharp_edges.insert((a.min(b), a.max(b)));
                        }
                        if used.as_ref().map_or(true, |u| !u.contains(a, b)) {
                            mesh.loose_edges.push([a, b]);
                        }
                    }
                }
            }
        }
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_modes() {
        let r = Vec3::new(0.3, -0.5, 0.7);
        let q = |a: Vec3, b: Quat| (0..3).all(|i| (a[i] - b.rotate(Vec3::X)[i]).abs() < 1e-5);
        // XYZ is Blender's default order, which the math module already matches.
        assert!(q(Quat::from_euler_xyz(r.x, r.y, r.z).rotate(Vec3::X), euler(r, 1)));
        // ZYX applies Z first, so X is outermost.
        let zyx = Quat::from_axis_angle(Vec3::X, r.x) * Quat::from_axis_angle(Vec3::Y, r.y) * Quat::from_axis_angle(Vec3::Z, r.z);
        assert!(q(zyx.rotate(Vec3::X), euler(r, 6)));
    }

    #[test]
    fn member_declarators() {
        assert_eq!(parse_decl("*next"), Some(("next".into(), true, 1)));
        assert_eq!(parse_decl("**mat"), Some(("mat".into(), true, 1)));
        assert_eq!(parse_decl("obmat[4][4]"), Some(("obmat".into(), false, 16)));
        assert_eq!(parse_decl("(*func)(void *, int)"), Some(("func".into(), true, 1)));
        assert_eq!(parse_decl("*mtex[18]"), Some(("mtex".into(), true, 18)));
        assert_eq!(parse_decl("bad[x]"), None);
    }
}
