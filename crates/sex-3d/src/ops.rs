// SPDX-License-Identifier: GPL-3.0-only
//! Destructive modelling operations on a mesh: what Polyamour's edit mode
//! runs on the selected faces, edges or vertices.
//!
//! Every operation edits the [`Mesh`] in place and keeps it valid: faces stay
//! wound counter-clockwise seen from outside, closed meshes stay closed, and
//! UVs are carried along (interpolated inside the source face where a new
//! corner lies in it, otherwise guessed from neighbouring corners).
//! Selections are plain index lists: faces and vertices as `u32`, edges as
//! `[a, b]` vertex pairs in either order.
//!
//! Face indices of untouched faces are stable unless an operation documents
//! otherwise; vertex indices may be compacted by operations that remove
//! geometry.
use crate::math::{Quat, Vec2, Vec3};
use crate::mesh::{Face, Mesh, NONE};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Fast open-addressed u64 tables and inline-2 edge incidence (shared with print_prep)

pub(crate) const EMPTY_KEY: u64 = u64::MAX;
const TOMB_KEY: u64 = u64::MAX - 1;

#[inline]
pub(crate) fn pack_dir(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
pub(crate) fn pack_undir(a: u32, b: u32) -> u64 {
    if a < b {
        ((a as u64) << 32) | (b as u64)
    } else {
        ((b as u64) << 32) | (a as u64)
    }
}

#[inline]
pub(crate) fn unpack_edge(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, k as u32)
}

#[inline]
fn mix64(mut k: u64) -> usize {
    k ^= k >> 30;
    k = k.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k ^= k >> 27;
    k as usize
}

/// Open-addressed `u64` set with linear probing and tombstone deletion.
/// Keys must not be `u64::MAX` or `u64::MAX - 1`.
pub(crate) struct FlatU64Set {
    keys: Vec<u64>,
    len: usize,
    filled: usize,
}

impl FlatU64Set {
    pub(crate) fn new() -> Self {
        Self { keys: Vec::new(), len: 0, filled: 0 }
    }

    pub(crate) fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let n = (cap.saturating_mul(2)).max(16).next_power_of_two();
        Self { keys: vec![EMPTY_KEY; n], len: 0, filled: 0 }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn clear(&mut self) {
        if !self.keys.is_empty() {
            self.keys.fill(EMPTY_KEY);
        }
        self.len = 0;
        self.filled = 0;
    }

    fn grow(&mut self, min_cap: usize) {
        let new_n = min_cap.max(16).next_power_of_two();
        let mask = new_n - 1;
        let mut next = vec![EMPTY_KEY; new_n];
        for &k in &self.keys {
            if k < TOMB_KEY {
                let mut i = mix64(k) & mask;
                while next[i] != EMPTY_KEY {
                    i = (i + 1) & mask;
                }
                next[i] = k;
            }
        }
        self.keys = next;
        self.filled = self.len;
    }

    #[inline]
    pub(crate) fn contains(&self, k: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.keys.len() - 1;
        let mut i = mix64(k) & mask;
        loop {
            let cur = self.keys[i];
            if cur == k {
                return true;
            }
            if cur == EMPTY_KEY {
                return false;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, k: u64) -> bool {
        if self.keys.is_empty() || (self.filled + 1) * 10 >= self.keys.len() * 6 {
            let target = if self.len * 4 < self.keys.len() && !self.keys.is_empty() {
                self.keys.len()
            } else {
                (self.keys.len() * 2).max(16)
            };
            self.grow(target);
        }
        let mask = self.keys.len() - 1;
        let mut i = mix64(k) & mask;
        let mut first_tomb = usize::MAX;
        loop {
            let cur = self.keys[i];
            if cur == k {
                return false;
            }
            if cur == EMPTY_KEY {
                let dst = if first_tomb != usize::MAX {
                    first_tomb
                } else {
                    self.filled += 1;
                    i
                };
                self.keys[dst] = k;
                self.len += 1;
                return true;
            }
            if cur == TOMB_KEY && first_tomb == usize::MAX {
                first_tomb = i;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn remove(&mut self, k: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.keys.len() - 1;
        let mut i = mix64(k) & mask;
        loop {
            let cur = self.keys[i];
            if cur == k {
                self.keys[i] = TOMB_KEY;
                self.len -= 1;
                return true;
            }
            if cur == EMPTY_KEY {
                return false;
            }
            i = (i + 1) & mask;
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.keys.iter().copied().filter(|&k| k < TOMB_KEY)
    }
}

/// Open-addressed `u64 -> V` flat map (insertion/update only, no deletions).
pub(crate) struct FlatU64Map<V: Copy + Default> {
    slots: Vec<(u64, V)>,
    len: usize,
}

impl<V: Copy + Default> FlatU64Map<V> {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }

    pub(crate) fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let n = (cap.saturating_mul(2)).max(16).next_power_of_two();
        Self { slots: vec![(EMPTY_KEY, V::default()); n], len: 0 }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn clear(&mut self) {
        if !self.slots.is_empty() {
            for s in &mut self.slots {
                s.0 = EMPTY_KEY;
            }
        }
        self.len = 0;
    }

    fn grow(&mut self, min_cap: usize) {
        let new_n = min_cap.max(16).next_power_of_two();
        let mask = new_n - 1;
        let mut next = vec![(EMPTY_KEY, V::default()); new_n];
        for &(k, v) in &self.slots {
            if k != EMPTY_KEY {
                let mut i = mix64(k) & mask;
                while next[i].0 != EMPTY_KEY {
                    i = (i + 1) & mask;
                }
                next[i] = (k, v);
            }
        }
        self.slots = next;
    }

    #[inline]
    pub(crate) fn get(&self, k: u64) -> Option<V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = mix64(k) & mask;
        loop {
            let s = self.slots[i];
            if s.0 == k {
                return Some(s.1);
            }
            if s.0 == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, k: u64, v: V) -> Option<V> {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 6 {
            self.grow((self.slots.len() * 2).max(16));
        }
        let mask = self.slots.len() - 1;
        let mut i = mix64(k) & mask;
        loop {
            let cur = self.slots[i].0;
            if cur == k {
                let prev = self.slots[i].1;
                self.slots[i].1 = v;
                return Some(prev);
            }
            if cur == EMPTY_KEY {
                self.slots[i] = (k, v);
                self.len += 1;
                return None;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, k: u64, f: impl FnOnce() -> V) -> &mut V {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 6 {
            self.grow((self.slots.len() * 2).max(16));
        }
        let mask = self.slots.len() - 1;
        let mut i = mix64(k) & mask;
        loop {
            let cur = self.slots[i].0;
            if cur == k {
                return &mut self.slots[i].1;
            }
            if cur == EMPTY_KEY {
                self.slots[i] = (k, f());
                self.len += 1;
                return &mut self.slots[i].1;
            }
            i = (i + 1) & mask;
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (u64, V)> + '_ {
        self.slots.iter().copied().filter(|&(k, _)| k != EMPTY_KEY)
    }
}

pub(crate) const EDGE_SINGLE: u32 = u32::MAX;
pub(crate) const EDGE_OVERFLOW: u32 = u32::MAX - 1;

#[derive(Clone, Copy)]
pub(crate) struct EdgeSlot {
    pub(crate) key: u64,
    pub(crate) f0: u32,
    pub(crate) f1: u32,
}

/// Compact edge-to-incident-face table: stores up to 2 incident entries inline
/// in a single 16-byte slot (zero per-edge heap allocs for all manifold/boundary
/// edges) and spills only >2-face non-manifold edges into `overflow`.
pub(crate) struct EdgeIncidence {
    pub(crate) slots: Vec<EdgeSlot>,
    pub(crate) overflow: Vec<Vec<u32>>,
    pub(crate) len: usize,
}

impl EdgeIncidence {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let n = (cap.saturating_mul(2)).max(16).next_power_of_two();
        Self {
            slots: vec![EdgeSlot { key: EMPTY_KEY, f0: EDGE_SINGLE, f1: EDGE_SINGLE }; n],
            overflow: Vec::new(),
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_n = (self.slots.len() * 2).max(16);
        let mask = new_n - 1;
        let mut next = vec![EdgeSlot { key: EMPTY_KEY, f0: EDGE_SINGLE, f1: EDGE_SINGLE }; new_n];
        for &s in &self.slots {
            if s.key != EMPTY_KEY {
                let mut i = mix64(s.key) & mask;
                while next[i].key != EMPTY_KEY {
                    i = (i + 1) & mask;
                }
                next[i] = s;
            }
        }
        self.slots = next;
    }

    #[inline]
    pub(crate) fn push(&mut self, key: u64, val: u32) {
        if (self.len + 1) * 10 >= self.slots.len() * 6 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = mix64(key) & mask;
        loop {
            let cur = self.slots[i].key;
            if cur == EMPTY_KEY {
                self.slots[i] = EdgeSlot { key, f0: val, f1: EDGE_SINGLE };
                self.len += 1;
                return;
            }
            if cur == key {
                let f1 = self.slots[i].f1;
                if f1 == EDGE_SINGLE {
                    self.slots[i].f1 = val;
                } else if f1 == EDGE_OVERFLOW {
                    self.overflow[self.slots[i].f0 as usize].push(val);
                } else {
                    let idx = self.overflow.len() as u32;
                    self.overflow.push(vec![self.slots[i].f0, f1, val]);
                    self.slots[i].f0 = idx;
                    self.slots[i].f1 = EDGE_OVERFLOW;
                }
                return;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn find_slot(&self, key: u64) -> Option<EdgeSlot> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = mix64(key) & mask;
        loop {
            let s = self.slots[i];
            if s.key == key {
                return Some(s);
            }
            if s.key == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn for_each_val(&self, slot: EdgeSlot, mut f: impl FnMut(u32)) {
        if slot.f1 == EDGE_SINGLE {
            f(slot.f0);
        } else if slot.f1 == EDGE_OVERFLOW {
            for &v in &self.overflow[slot.f0 as usize] {
                f(v);
            }
        } else {
            f(slot.f0);
            f(slot.f1);
        }
    }
}

/// Lightweight half-edge view backed by `FlatU64Map` (avoids SipHash and
/// avoids rebuilding a second directed-edge HashMap in `loop_cut`/`bevel_edges`).
struct FastHalfEdges {
    origin: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    twin: Vec<u32>,
    face: Vec<u32>,
    face_start: Vec<u32>,
    vertex_out: Vec<u32>,
    dir: FlatU64Map<u32>,
}

impl FastHalfEdges {
    fn build(m: &Mesh) -> Self {
        let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
        let mut origin = Vec::with_capacity(total_corners);
        let mut next = Vec::with_capacity(total_corners);
        let mut prev = Vec::with_capacity(total_corners);
        let mut face = Vec::with_capacity(total_corners);
        let mut face_start = Vec::with_capacity(m.faces.len());
        let mut vertex_out = vec![NONE; m.positions.len()];
        let mut dir = FlatU64Map::with_capacity(total_corners);

        for (fi, f) in m.faces.iter().enumerate() {
            let start = origin.len() as u32;
            face_start.push(start);
            let n = f.verts.len() as u32;
            for c in 0..n {
                let h = start + c;
                let a = f.verts[c as usize];
                let b = f.verts[((c + 1) % n) as usize];
                origin.push(a);
                next.push(start + (c + 1) % n);
                prev.push(start + (c + n - 1) % n);
                face.push(fi as u32);
                dir.insert(pack_dir(a, b), h);
                if (a as usize) < vertex_out.len() && vertex_out[a as usize] == NONE {
                    vertex_out[a as usize] = h;
                }
            }
        }
        let mut twin = vec![NONE; origin.len()];
        for h in 0..origin.len() {
            let a = origin[h];
            let b = origin[next[h] as usize];
            if let Some(t) = dir.get(pack_dir(b, a)) {
                twin[h] = t;
            } else if (a as usize) < vertex_out.len() {
                vertex_out[a as usize] = h as u32;
            }
        }
        Self { origin, next, prev, twin, face, face_start, vertex_out, dir }
    }

    #[inline]
    fn dest(&self, h: u32) -> u32 {
        self.origin[self.next[h as usize] as usize]
    }
}

/// Fused Newell normal, fan area, and centroid of a face in one pass.
#[inline]
pub(crate) fn face_normal_area_center(positions: &[Vec3], verts: &[u32]) -> (Vec3, f32, Vec3) {
    let k = verts.len();
    if k < 3 {
        return (Vec3::ZERO, 0.0, Vec3::ZERO);
    }
    let nv = positions.len();
    if k == 3 {
        let (v0, v1, v2) = (verts[0] as usize, verts[1] as usize, verts[2] as usize);
        if v0 >= nv || v1 >= nv || v2 >= nv {
            return (Vec3::ZERO, 0.0, Vec3::ZERO);
        }
        let (p0, p1, p2) = (positions[v0], positions[v1], positions[v2]);
        let cr = (p1 - p0).cross(p2 - p0);
        let len = cr.length();
        let n = if len > 1e-20 { cr / len } else { Vec3::ZERO };
        return (n, len * 0.5, (p0 + p1 + p2) * (1.0 / 3.0));
    }
    let v0 = verts[0] as usize;
    if v0 >= nv {
        return (Vec3::ZERO, 0.0, Vec3::ZERO);
    }
    let p0 = positions[v0];
    let mut newell = Vec3::ZERO;
    let mut fan = Vec3::ZERO;
    let mut c = Vec3::ZERO;
    for i in 0..k {
        let va = verts[i] as usize;
        let vb = verts[(i + 1) % k] as usize;
        if va >= nv || vb >= nv {
            return (Vec3::ZERO, 0.0, Vec3::ZERO);
        }
        let (p, q) = (positions[va], positions[vb]);
        c += p;
        newell.x += (p.y - q.y) * (p.z + q.z);
        newell.y += (p.z - q.z) * (p.x + q.x);
        newell.z += (p.x - q.x) * (p.y + q.y);
        if i >= 1 && i + 1 < k {
            fan += (p - p0).cross(q - p0);
        }
    }
    (newell.normalize(), fan.length() * 0.5, c / k as f32)
}

/// Fused `(area * normal, center)` for orientation tests (sqrt-free on triangles).
#[inline]
pub(crate) fn face_area_normal_center(positions: &[Vec3], verts: &[u32]) -> (Vec3, Vec3) {
    let k = verts.len();
    if k < 3 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let nv = positions.len();
    if k == 3 {
        let (v0, v1, v2) = (verts[0] as usize, verts[1] as usize, verts[2] as usize);
        if v0 >= nv || v1 >= nv || v2 >= nv {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let (p0, p1, p2) = (positions[v0], positions[v1], positions[v2]);
        let cr = (p1 - p0).cross(p2 - p0);
        return (cr * 0.5, (p0 + p1 + p2) * (1.0 / 3.0));
    }
    let (n, area, c) = face_normal_area_center(positions, verts);
    (n * area, c)
}

#[inline]
fn is_finite_vec3(p: Vec3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// A length scale for tolerances: the bounding box diagonal (at least 1).
fn scale_of(m: &Mesh) -> f32 {
    let b = m.bounds();
    if b.is_empty() {
        1.0
    } else {
        let l = b.size().length();
        if l.is_finite() { l.max(1.0) } else { 1.0 }
    }
}

/// UV at point `p` inside face `face`, extrapolated from corner `c`.
fn uv_in_face_ref(positions: &[Vec3], face: &Face, c: usize, p: Vec3) -> Vec2 {
    let n = face.verts.len();
    if face.uvs.len() != n || n < 3 {
        return Vec2::ZERO;
    }
    let (inx, ipr) = ((c + 1) % n, (c + n - 1) % n);
    let o = positions[face.verts[c] as usize];
    let e1 = positions[face.verts[inx] as usize] - o;
    let e2 = positions[face.verts[ipr] as usize] - o;
    let d = p - o;
    let (a11, a12, a22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
    let det = a11 * a22 - a12 * a12;
    if !(det.abs() > 1e-20) {
        return face.uvs[c];
    }
    let (b1, b2) = (d.dot(e1), d.dot(e2));
    let inv = 1.0 / det;
    let s = (b1 * a22 - b2 * a12) * inv;
    let t = (a11 * b2 - a12 * b1) * inv;
    let u0 = face.uvs[c];
    u0 + (face.uvs[inx] - u0) * s + (face.uvs[ipr] - u0) * t
}

/// Give UVs to faces that lack them when the rest of the mesh has some: each
/// corner takes the average UV its vertex has in the faces that do. Keeps
/// [`Mesh::has_uvs`] true after operations that add faces.
pub fn fill_missing_uvs(m: &mut Mesh) {
    let mut any_uv = false;
    let mut any_missing = false;
    for f in &m.faces {
        if !f.uvs.is_empty() {
            any_uv = true;
        }
        if f.uvs.len() != f.verts.len() {
            any_missing = true;
        }
        if any_uv && any_missing {
            break;
        }
    }
    if !any_uv || !any_missing {
        return;
    }
    let nv = m.positions.len();
    let mut sum = vec![Vec2::ZERO; nv];
    let mut cnt = vec![0u32; nv];
    for f in &m.faces {
        if f.uvs.len() == f.verts.len() {
            for (&v, &uv) in f.verts.iter().zip(&f.uvs) {
                if (v as usize) < nv {
                    sum[v as usize] = sum[v as usize] + uv;
                    cnt[v as usize] += 1;
                }
            }
        }
    }
    for f in &mut m.faces {
        if f.uvs.len() != f.verts.len() {
            f.uvs = f
                .verts
                .iter()
                .map(|&v| {
                    let vi = v as usize;
                    if vi < nv && cnt[vi] > 0 {
                        sum[vi] * (1.0 / cnt[vi] as f32)
                    } else {
                        Vec2::ZERO
                    }
                })
                .collect();
        }
    }
}

/// Sort up to 4 vertex indices on the stack for zero-alloc duplicate-face detection.
#[inline]
pub(crate) fn sort_small_verts(verts: &[u32]) -> [u32; 4] {
    let mut k = [u32::MAX; 4];
    for (i, &v) in verts.iter().enumerate() {
        k[i] = v;
    }
    // 4-element sorting network (5 compare-swaps).
    if k[0] > k[1] { k.swap(0, 1); }
    if k[2] > k[3] { k.swap(2, 3); }
    if k[0] > k[2] { k.swap(0, 2); }
    if k[1] > k[3] { k.swap(1, 3); }
    if k[1] > k[2] { k.swap(1, 2); }
    k
}

/// Remove pairs of faces using the same vertex set (back-to-back duplicates,
/// as left between welded array copies or mirrored halves). Returns how many
/// faces were removed.
pub fn remove_doubled_faces(m: &mut Mesh) -> usize {
    let nf = m.faces.len();
    if nf < 2 {
        return 0;
    }
    let mut small: Vec<([u32; 4], u32)> = Vec::with_capacity(nf);
    let mut large: Vec<(Vec<u32>, u32)> = Vec::new();
    for (fi, f) in m.faces.iter().enumerate() {
        if f.verts.len() <= 4 {
            small.push((sort_small_verts(&f.verts), fi as u32));
        } else {
            let mut k = f.verts.clone();
            k.sort_unstable();
            large.push((k, fi as u32));
        }
    }
    let mut kill = vec![false; nf];
    let mut killed = 0usize;

    small.sort_unstable();
    let mut s = 0;
    while s < small.len() {
        let key = small[s].0;
        let mut e = s + 1;
        while e < small.len() && small[e].0 == key {
            e += 1;
        }
        let pairs = (e - s) & !1;
        for item in &small[s..s + pairs] {
            kill[item.1 as usize] = true;
            killed += 1;
        }
        s = e;
    }

    if large.len() >= 2 {
        large.sort_unstable();
        let mut s = 0;
        while s < large.len() {
            let mut e = s + 1;
            while e < large.len() && large[e].0 == large[s].0 {
                e += 1;
            }
            let pairs = (e - s) & !1;
            for item in &large[s..s + pairs] {
                kill[item.1 as usize] = true;
                killed += 1;
            }
            s = e;
        }
    }

    if killed == 0 {
        return 0;
    }
    let mut i = 0;
    m.faces.retain(|_| {
        let keep = !kill[i];
        i += 1;
        keep
    });
    killed
}

// ---------------------------------------------------------------------------
// Extrude and inset

/// Result of detaching a face region from the rest of the mesh.
struct RegionSplit {
    /// Original vertex -> its copy, for vertices on the region's border.
    dup: FlatU64Map<u32>,
    /// Border edges (a, b) in the region faces' winding, original indices.
    border: Vec<(u32, u32)>,
    /// Indices of the side faces created along the border.
    sides: Vec<u32>,
    /// Every vertex the region faces use after the split.
    verts: Vec<u32>,
}

/// Detach `faces` along their border: border vertices are duplicated, the
/// region faces move onto the copies and a quad joins each border edge to its
/// copy. With the copies still in place the shape is unchanged; callers then
/// move them (extrude) or pull them inwards (inset).
fn split_region(m: &mut Mesh, faces: &[u32]) -> RegionSplit {
    let nf = m.faces.len();
    let mut sel_sorted: Vec<u32> = faces.iter().copied().filter(|&f| (f as usize) < nf).collect();
    sel_sorted.sort_unstable();
    sel_sorted.dedup();
    if sel_sorted.is_empty() {
        return RegionSplit {
            dup: FlatU64Map::new(),
            border: Vec::new(),
            sides: Vec::new(),
            verts: Vec::new(),
        };
    }

    // Only edges belonging to selected faces can be interior to the selection.
    let sel_edge_cap: usize = sel_sorted.iter().map(|&f| m.faces[f as usize].verts.len()).sum();
    let mut sel_dir = FlatU64Set::with_capacity(sel_edge_cap);
    for &f in &sel_sorted {
        for (a, b) in m.faces[f as usize].edges() {
            sel_dir.insert(pack_dir(a, b));
        }
    }

    let mut border = Vec::new();
    let mut border_corner = Vec::new();
    for &f in &sel_sorted {
        let face = &m.faces[f as usize];
        let n = face.verts.len();
        for c in 0..n {
            let (a, b) = (face.verts[c], face.verts[(c + 1) % n]);
            if !sel_dir.contains(pack_dir(b, a)) {
                border.push((a, b));
                border_corner.push((f, c));
            }
        }
    }

    let mut dup: FlatU64Map<u32> = FlatU64Map::with_capacity(border.len());
    for &(a, b) in &border {
        for v in [a, b] {
            if dup.get(v as u64).is_none() {
                let nv = m.copy_vertex(v);
                dup.insert(v as u64, nv);
            }
        }
    }

    let mut sides = Vec::with_capacity(border.len());
    m.faces.reserve(border.len());
    for (&(a, b), &(f, c)) in border.iter().zip(&border_corner) {
        let face = &m.faces[f as usize];
        let n = face.verts.len();
        let uvs = if face.uvs.len() == n {
            let (ua, ub) = (face.uvs[c], face.uvs[(c + 1) % n]);
            vec![ua, ub, ub, ua]
        } else {
            Vec::new()
        };
        let (material, smooth) = (face.material, face.smooth);
        let da = dup.get(a as u64).unwrap();
        let db = dup.get(b as u64).unwrap();
        m.faces.push(Face { verts: vec![a, b, db, da], uvs, material, smooth });
        sides.push((m.faces.len() - 1) as u32);
    }

    let mut verts = Vec::with_capacity(sel_edge_cap);
    for &f in &sel_sorted {
        for v in &mut m.faces[f as usize].verts {
            if let Some(d) = dup.get(*v as u64) {
                *v = d;
            }
            verts.push(*v);
        }
    }
    verts.sort_unstable();
    verts.dedup();
    RegionSplit { dup, border, sides, verts }
}

/// Area-weighted average normal of a set of faces.
fn region_normal(m: &Mesh, faces: &[u32]) -> Vec3 {
    let nf = m.faces.len();
    let mut acc = Vec3::ZERO;
    for &f in faces {
        let fi = f as usize;
        if fi < nf {
            let (n, area, _) = face_normal_area_center(&m.positions, &m.faces[fi].verts);
            acc += n * area;
        }
    }
    acc.normalize()
}

/// Region extrude: the selected faces are lifted by `distance` along their
/// average normal and joined to the rest of the mesh by side quads along the
/// region border, keeping connectivity (shared edges inside the region stay
/// shared). The selected faces keep their indices and become the top; returns
/// the new side faces.
pub fn extrude_faces(m: &mut Mesh, faces: &[u32], distance: f32) -> Vec<u32> {
    if faces.is_empty() || !distance.is_finite() {
        return Vec::new();
    }
    let n = region_normal(m, faces);
    let split = split_region(m, faces);
    let delta = n * distance;
    for &v in &split.verts {
        m.positions[v as usize] += delta;
    }
    split.sides
}

/// Extrude each selected face on its own along its own normal.
pub fn extrude_faces_individual(m: &mut Mesh, faces: &[u32], distance: f32) -> Vec<u32> {
    if faces.is_empty() || !distance.is_finite() {
        return Vec::new();
    }
    let est_sides: usize = faces
        .iter()
        .filter_map(|&f| m.faces.get(f as usize).map(|face| face.verts.len()))
        .sum();
    let mut sides = Vec::with_capacity(est_sides);
    m.faces.reserve(est_sides);
    let mut old_verts: Vec<u32> = Vec::with_capacity(8);
    let mut dup_verts: Vec<u32> = Vec::with_capacity(8);

    for &f in faces {
        let fi = f as usize;
        if fi >= m.faces.len() {
            continue;
        }
        let k = m.faces[fi].verts.len();
        if k == 0 {
            continue;
        }
        // Check if face has duplicate vertices (self-opposite edge edge-case); fall back if so.
        let mut simple = true;
        if k <= 4 {
            'dup: for i in 0..k {
                for j in (i + 1)..k {
                    if m.faces[fi].verts[i] == m.faces[fi].verts[j] {
                        simple = false;
                        break 'dup;
                    }
                }
            }
        } else {
            old_verts.clear();
            old_verts.extend_from_slice(&m.faces[fi].verts);
            old_verts.sort_unstable();
            if old_verts.windows(2).any(|w| w[0] == w[1]) {
                simple = false;
            }
        }
        if !simple {
            sides.extend(extrude_faces(m, &[f], distance));
            continue;
        }

        let (n_raw, area, _) = face_normal_area_center(&m.positions, &m.faces[fi].verts);
        let delta = (n_raw * area).normalize() * distance;

        old_verts.clear();
        old_verts.extend_from_slice(&m.faces[fi].verts);
        dup_verts.clear();
        for &v in &old_verts {
            dup_verts.push(m.copy_vertex(v));
        }
        let (material, smooth) = (m.faces[fi].material, m.faces[fi].smooth);
        let has_uv = m.faces[fi].uvs.len() == k;
        for c in 0..k {
            let nx = (c + 1) % k;
            let uvs = if has_uv {
                let (ua, ub) = (m.faces[fi].uvs[c], m.faces[fi].uvs[nx]);
                vec![ua, ub, ub, ua]
            } else {
                Vec::new()
            };
            m.faces.push(Face {
                verts: vec![old_verts[c], old_verts[nx], dup_verts[nx], dup_verts[c]],
                uvs,
                material,
                smooth,
            });
            sides.push((m.faces.len() - 1) as u32);
        }
        m.faces[fi].verts.clear();
        m.faces[fi].verts.extend_from_slice(&dup_verts);
        for &dv in &dup_verts {
            m.positions[dv as usize] += delta;
        }
    }
    sides
}

/// Where a corner moves when its two edges (unit directions `e_in` into the
/// corner and `e_out` out of it, in a face with normal `n`) are both offset
/// inwards by `t`.
fn inset_offset(n: Vec3, e_in: Vec3, e_out: Vec3, t: f32) -> Vec3 {
    let n1 = n.cross(e_in);
    let n2 = n.cross(e_out);
    let dir = (n1 + n2).normalize();
    if dir.length_squared() < 0.5 {
        return n1 * t;
    }
    let c = dir.dot(n1).max(0.25);
    dir * (t / c)
}

/// Region inset: the border of the selected region is pulled inwards by
/// `thickness` (within the faces) and the region lifted by `depth` along its
/// vertex normals; a ring of quads fills the gap. The selected faces keep
/// their indices; returns the new ring faces.
pub fn inset_region(m: &mut Mesh, faces: &[u32], thickness: f32, depth: f32) -> Vec<u32> {
    if faces.is_empty() || !thickness.is_finite() || !depth.is_finite() {
        return Vec::new();
    }
    let nf = m.faces.len();
    // Region normals per vertex, from the faces before the split.
    let mut vnorm: FlatU64Map<Vec3> = FlatU64Map::with_capacity(faces.len() * 3);
    for &f in faces {
        let fi = f as usize;
        if fi >= nf {
            continue;
        }
        let (fn_, area, _) = face_normal_area_center(&m.positions, &m.faces[fi].verts);
        let n = fn_ * area;
        for &v in &m.faces[fi].verts {
            *vnorm.get_or_insert_with(v as u64, || Vec3::ZERO) += n;
        }
    }
    let split = split_region(m, faces);
    let mut out_of: FlatU64Map<u32> = FlatU64Map::with_capacity(split.border.len());
    let mut into: FlatU64Map<u32> = FlatU64Map::with_capacity(split.border.len());
    for &(a, b) in &split.border {
        out_of.get_or_insert_with(a as u64, || b);
        into.get_or_insert_with(b as u64, || a);
    }
    let mut moves = Vec::with_capacity(split.dup.len());
    for (vk, copy) in split.dup.iter() {
        let v = vk as u32;
        let (Some(nx), Some(pv)) = (out_of.get(vk), into.get(vk)) else { continue };
        let p = m.positions[v as usize];
        let n = vnorm.get(vk).unwrap_or(Vec3::Z).normalize();
        let e_in = (p - m.positions[pv as usize]).normalize();
        let e_out = (m.positions[nx as usize] - p).normalize();
        moves.push((copy, inset_offset(n, e_in, e_out, thickness)));
    }
    for (copy, d) in moves {
        m.positions[copy as usize] += d;
    }
    if depth != 0.0 {
        let mut inv: FlatU64Map<u32> = FlatU64Map::with_capacity(split.dup.len());
        for (a, b) in split.dup.iter() {
            inv.insert(b as u64, a as u32);
        }
        for &v in &split.verts {
            let orig = inv.get(v as u64).unwrap_or(v);
            let n = vnorm.get(orig as u64).unwrap_or(Vec3::ZERO).normalize();
            m.positions[v as usize] += n * depth;
        }
    }
    split.sides
}

/// Inset each selected face on its own: a smaller copy of the face, offset
/// `thickness` from every edge and lifted `depth` along the face normal, with
/// a ring of quads around it. The face keeps its index; returns the ring.
pub fn inset_faces_individual(m: &mut Mesh, faces: &[u32], thickness: f32, depth: f32) -> Vec<u32> {
    if faces.is_empty() || !thickness.is_finite() || !depth.is_finite() {
        return Vec::new();
    }
    let est: usize = faces
        .iter()
        .filter_map(|&f| m.faces.get(f as usize).map(|face| face.verts.len()))
        .sum();
    let mut ring = Vec::with_capacity(est);
    m.positions.reserve(est);
    m.faces.reserve(est);

    let mut verts_buf: Vec<u32> = Vec::with_capacity(8);
    let mut inner: Vec<Vec3> = Vec::with_capacity(8);
    let mut inner_uv: Vec<Vec2> = Vec::with_capacity(8);

    for &f in faces {
        let fi = f as usize;
        if fi >= m.faces.len() {
            continue;
        }
        let k = m.faces[fi].verts.len();
        if k < 3 {
            continue;
        }
        let n = m.face_normal(fi);
        verts_buf.clear();
        verts_buf.extend_from_slice(&m.faces[fi].verts);
        inner.clear();
        inner_uv.clear();
        let has_uv = m.faces[fi].uvs.len() == k;
        let lift = n * depth;
        for c in 0..k {
            let p = m.positions[verts_buf[c] as usize];
            let pp = m.positions[verts_buf[(c + k - 1) % k] as usize];
            let pn = m.positions[verts_buf[(c + 1) % k] as usize];
            let q = p + inset_offset(n, (p - pp).normalize(), (pn - p).normalize(), thickness) + lift;
            if has_uv {
                inner_uv.push(uv_in_face_ref(&m.positions, &m.faces[fi], c, q));
            }
            inner.push(q);
        }
        let first_new = m.positions.len() as u32;
        m.positions.extend_from_slice(&inner);
        let (material, smooth) = (m.faces[fi].material, m.faces[fi].smooth);
        for c in 0..k {
            let d = (c + 1) % k;
            let uvs = if has_uv {
                vec![m.faces[fi].uvs[c], m.faces[fi].uvs[d], inner_uv[d], inner_uv[c]]
            } else {
                Vec::new()
            };
            m.faces.push(Face {
                verts: vec![verts_buf[c], verts_buf[d], first_new + d as u32, first_new + c as u32],
                uvs,
                material,
                smooth,
            });
            ring.push((m.faces.len() - 1) as u32);
        }
        let face = &mut m.faces[fi];
        face.verts.clear();
        face.verts.extend((0..k as u32).map(|c| first_new + c));
        if has_uv {
            face.uvs.clear();
            face.uvs.extend_from_slice(&inner_uv);
        }
    }
    ring
}

// ---------------------------------------------------------------------------
// Delete, merge, normals

/// Delete faces (and any vertices only they used). Vertex indices are compacted.
pub fn delete_faces(m: &mut Mesh, faces: &[u32]) {
    if faces.is_empty() || m.faces.is_empty() {
        return;
    }
    let nf = m.faces.len();
    let mut kill = vec![false; nf];
    let mut any = false;
    for &f in faces {
        if let Some(k) = kill.get_mut(f as usize) {
            *k = true;
            any = true;
        }
    }
    if !any {
        return;
    }
    let mut i = 0;
    m.faces.retain(|_| {
        let keep = !kill[i];
        i += 1;
        keep
    });
    m.remove_unused_vertices();
}

/// Delete vertices together with every face and edge using them. Other
/// vertices are kept (they may become loose); indices are compacted.
pub fn delete_verts(m: &mut Mesh, verts: &[u32]) {
    if verts.is_empty() || m.positions.is_empty() {
        return;
    }
    let mut dead = vec![false; m.positions.len()];
    let mut any = false;
    for &v in verts {
        if let Some(d) = dead.get_mut(v as usize) {
            *d = true;
            any = true;
        }
    }
    if !any {
        return;
    }
    m.faces.retain(|f| !f.verts.iter().any(|&v| dead[v as usize]));
    m.loose_edges.retain(|e| !dead[e[0] as usize] && !dead[e[1] as usize]);
    let mut remap = vec![NONE; m.positions.len()];
    let mut kept = Vec::with_capacity(m.positions.len());
    for (i, &p) in m.positions.iter().enumerate() {
        if !dead[i] {
            remap[i] = kept.len() as u32;
            kept.push(p);
        }
    }
    m.positions = kept;
    m.remap_vertices(&remap);
}

/// Merge the vertices into one at their centroid ("Merge at Center"). Faces
/// that collapse are removed; vertex indices are compacted. Returns the
/// merged vertex's new index.
pub fn merge_at_center(m: &mut Mesh, verts: &[u32]) -> Option<u32> {
    let nv = m.positions.len();
    let mut target = NONE;
    let mut sum = Vec3::ZERO;
    let mut count = 0u32;
    for &v in verts {
        if (v as usize) < nv {
            if target == NONE {
                target = v;
            }
            sum += m.positions[v as usize];
            count += 1;
        }
    }
    if target == NONE {
        return None;
    }
    m.positions[target as usize] = sum / count as f32;
    let mut remap: Vec<u32> = (0..nv as u32).collect();
    for &v in verts {
        if (v as usize) < nv {
            remap[v as usize] = target;
        }
    }
    m.remap_vertices(&remap);
    // Compact, tracking where the target went.
    let mut used = vec![false; m.positions.len()];
    used[target as usize] = true;
    for f in &m.faces {
        for &v in &f.verts {
            used[v as usize] = true;
        }
    }
    for e in &m.loose_edges {
        used[e[0] as usize] = true;
        used[e[1] as usize] = true;
    }
    let mut remap = vec![NONE; m.positions.len()];
    let mut kept = Vec::with_capacity(m.positions.len());
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = kept.len() as u32;
            kept.push(m.positions[i]);
        }
    }
    m.positions = kept;
    m.remap_vertices(&remap);
    Some(remap[target as usize])
}

/// Reverse the winding of the given faces.
pub fn flip_normals(m: &mut Mesh, faces: &[u32]) {
    for &f in faces {
        if let Some(face) = m.faces.get_mut(f as usize) {
            face.verts.reverse();
            face.uvs.reverse();
        }
    }
}

/// Make normals consistent and outward ("Recalculate Outside"). Each connected
/// patch is walked breadth-first, flipping faces whose winding disagrees with
/// the neighbour they were reached from; then a patch whose faces point
/// inwards overall (negative `sum(area * n . (centre - centroid))`, which is
/// three times the signed volume for closed patches) is flipped as a whole.
/// Returns how many faces were flipped.
pub fn recalc_normals_outside(m: &mut Mesh) -> usize {
    let nf = m.faces.len();
    if nf == 0 {
        return 0;
    }
    let nv = m.positions.len();
    let total_edges: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    // Undirected edge -> packed `(face << 1) | (a < b) as u32`.
    let mut by_edge = EdgeIncidence::with_capacity(total_edges / 2 + 16);
    for (fi, f) in m.faces.iter().enumerate() {
        let base = (fi as u32) << 1;
        for (a, b) in f.edges() {
            by_edge.push(pack_undir(a, b), base | u32::from(a < b));
        }
    }

    let mut flip = vec![false; nf];
    let mut seen = vec![false; nf];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    for seed in 0..nf {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        queue.push_back(seed);
        comp.clear();
        while let Some(f) = queue.pop_front() {
            comp.push(f);
            let f_flip = flip[f];
            for (a, b) in m.faces[f].edges() {
                let fwd = (a < b) != f_flip;
                if let Some(slot) = by_edge.find_slot(pack_undir(a, b)) {
                    by_edge.for_each_val(slot, |packed| {
                        let g = (packed >> 1) as usize;
                        if !seen[g] {
                            seen[g] = true;
                            let gfwd = (packed & 1) != 0;
                            // Consistent neighbours run the shared edge the other way.
                            flip[g] = fwd == gfwd;
                            queue.push_back(g);
                        }
                    });
                }
            }
        }
        // Orientation test for the patch.
        let mut centroid = Vec3::ZERO;
        let mut cnt = 0usize;
        for &f in &comp {
            for &v in &m.faces[f].verts {
                if (v as usize) < nv {
                    centroid += m.positions[v as usize];
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            continue;
        }
        centroid = centroid / cnt as f32;
        let mut s = 0.0f32;
        for &f in &comp {
            let (an, fc) = face_area_normal_center(&m.positions, &m.faces[f].verts);
            let sign = if flip[f] { -1.0 } else { 1.0 };
            s += sign * an.dot(fc - centroid);
        }
        if s < 0.0 {
            for &f in &comp {
                flip[f] = !flip[f];
            }
        }
    }
    let mut count = 0;
    for (f, &fl) in flip.iter().enumerate() {
        if fl {
            m.faces[f].verts.reverse();
            m.faces[f].uvs.reverse();
            count += 1;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// Holes and bridges

/// Boundary loops: chains of directed face edges (a, b) whose reverse is not
/// in any face, in the faces' winding. Filling a loop means adding the
/// reversed loop as a face.
pub fn boundary_loops(m: &Mesh) -> Vec<Vec<u32>> {
    if m.faces.is_empty() {
        return Vec::new();
    }
    let total_edges: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    let mut dir = FlatU64Set::with_capacity(total_edges);
    for f in &m.faces {
        for (a, b) in f.edges() {
            dir.insert(pack_dir(a, b));
        }
    }
    let mut order: Vec<(u32, u32)> = Vec::new();
    for f in &m.faces {
        for (a, b) in f.edges() {
            if !dir.contains(pack_dir(b, a)) {
                order.push((a, b));
            }
        }
    }
    if order.is_empty() {
        return Vec::new();
    }

    // Build compact CSR outgoing list indexed only by vertices on the boundary,
    // preserving exact `order` order for deterministic greedy loop tracing.
    let mut v_to_id: FlatU64Map<u32> = FlatU64Map::with_capacity(order.len());
    let mut deg: Vec<u32> = Vec::with_capacity(order.len());
    for &(a, _) in &order {
        let next_id = deg.len() as u32;
        let id = *v_to_id.get_or_insert_with(a as u64, || next_id);
        if id == next_id {
            deg.push(1);
        } else {
            deg[id as usize] += 1;
        }
    }
    let mut off = Vec::with_capacity(deg.len() + 1);
    let mut acc = 0u32;
    for &d in &deg {
        off.push(acc);
        acc += d;
    }
    off.push(acc);
    let mut cursor = off[..deg.len()].to_vec();
    let mut out_edge_idx = vec![0u32; order.len()];
    for (ei, &(a, _)) in order.iter().enumerate() {
        let id = v_to_id.get(a as u64).unwrap() as usize;
        out_edge_idx[cursor[id] as usize] = ei as u32;
        cursor[id] += 1;
    }

    let mut used = vec![false; order.len()];
    let mut loops = Vec::new();
    for (ei, &(a0, b0)) in order.iter().enumerate() {
        if used[ei] {
            continue;
        }
        used[ei] = true;
        let mut lp = vec![a0];
        let mut cur = b0;
        let mut closed = false;
        while lp.len() <= total_edges {
            if cur == a0 {
                closed = true;
                break;
            }
            lp.push(cur);
            let Some(id) = v_to_id.get(cur as u64) else { break };
            let start = off[id as usize] as usize;
            let end = off[id as usize + 1] as usize;
            let mut picked = None;
            for &cand_ei in &out_edge_idx[start..end] {
                if !used[cand_ei as usize] {
                    used[cand_ei as usize] = true;
                    picked = Some(order[cand_ei as usize].1);
                    break;
                }
            }
            let Some(next) = picked else { break };
            cur = next;
        }
        if closed && lp.len() >= 3 {
            loops.push(lp);
        }
    }
    loops
}

/// Fill every boundary loop with an n-gon. Returns the new faces.
pub fn fill_holes(m: &mut Mesh) -> Vec<u32> {
    let loops = boundary_loops(m);
    let mut out = Vec::with_capacity(loops.len());
    for mut lp in loops {
        lp.reverse();
        out.push(m.add_face(&lp));
    }
    fill_missing_uvs(m);
    out
}

/// Fill the boundary loop through vertex `v` with an n-gon.
pub fn fill_hole(m: &mut Mesh, v: u32) -> Option<u32> {
    let mut lp = boundary_loops(m).into_iter().find(|l| l.contains(&v))?;
    lp.reverse();
    let f = m.add_face(&lp);
    fill_missing_uvs(m);
    Some(f)
}

/// Bridge two boundary loops with a band of faces. Each loop is given by any
/// vertex on it. Loops of equal length are joined by quads, starting from
/// the rotation that pairs the closest vertices; unequal loops get triangles
/// spread evenly. Returns the new faces, or an error if a vertex is not on a
/// boundary or both are on the same loop.
pub fn bridge_edge_loops(m: &mut Mesh, va: u32, vb: u32) -> Result<Vec<u32>, String> {
    let loops = boundary_loops(m);
    let la = loops.iter().position(|l| l.contains(&va)).ok_or("first vertex is not on a boundary loop")?;
    let lb = loops.iter().position(|l| l.contains(&vb)).ok_or("second vertex is not on a boundary loop")?;
    if la == lb {
        return Err("both vertices are on the same boundary loop".into());
    }
    // A runs in its boundary direction; C is B reversed, so a quad
    // [a(i+1), a(i), c(i), c(i+1)] runs both boundary edges backwards.
    let a = &loops[la];
    let mut c: Vec<u32> = loops[lb].iter().rev().copied().collect();
    let (n, k) = (a.len(), c.len());
    let pa: Vec<Vec3> = a.iter().map(|&v| m.positions[v as usize]).collect();
    let pc: Vec<Vec3> = c.iter().map(|&v| m.positions[v as usize]).collect();
    let shift = if n == k {
        let mut best_s = 0usize;
        let mut best_cost = f32::INFINITY;
        for s in 0..k {
            let mut cost = 0.0f32;
            for i in 0..n {
                cost += (pa[i] - pc[(i + s) % k]).length_squared();
            }
            if cost.total_cmp(&best_cost) == core::cmp::Ordering::Less {
                best_cost = cost;
                best_s = s;
            }
        }
        best_s
    } else {
        let p0 = pa[0];
        let mut best_s = 0usize;
        let mut best_d2 = f32::INFINITY;
        for s in 0..k {
            let d2 = (p0 - pc[s]).length_squared();
            if d2.total_cmp(&best_d2) == core::cmp::Ordering::Less {
                best_d2 = d2;
                best_s = s;
            }
        }
        best_s
    };
    c.rotate_left(shift);
    let mut faces = Vec::with_capacity(if n == k { n } else { n + k });
    if n == k {
        for i in 0..n {
            let j = (i + 1) % n;
            faces.push(m.add_face(&[a[j], a[i], c[i], c[j]]));
        }
    } else {
        let (mut i, mut j) = (0usize, 0usize);
        while i < n || j < k {
            // Advance whichever loop lags behind in normalised arc position.
            let advance_a = j >= k || (i < n && (i as f32 + 0.5) / n as f32 <= (j as f32 + 0.5) / k as f32);
            if advance_a {
                faces.push(m.add_face(&[a[(i + 1) % n], a[i % n], c[j % k]]));
                i += 1;
            } else {
                faces.push(m.add_face(&[a[i % n], c[j % k], c[(j + 1) % k]]));
                j += 1;
            }
        }
    }
    fill_missing_uvs(m);
    Ok(faces)
}

/// Spin (lathe) a chain of vertices `profile` around the axis through
/// `center`, sweeping `angle` radians in `steps` steps; `advance` moves each
/// step along the axis for a screw. A full turn without advance reuses the
/// first ring. Faces are wound so that a profile on +X with increasing Z,
/// spun counter-clockwise about +Z, faces outwards. Returns the new faces.
pub fn spin(m: &mut Mesh, profile: &[u32], center: Vec3, axis: Vec3, angle: f32, steps: u32, advance: f32) -> Vec<u32> {
    if profile.is_empty() || !angle.is_finite() || !advance.is_finite() || !is_finite_vec3(center) {
        return Vec::new();
    }
    let nv = m.positions.len();
    if profile.iter().any(|&v| v as usize >= nv) {
        return Vec::new();
    }
    let steps = steps.max(1);
    let axis = axis.normalize();
    if axis == Vec3::ZERO {
        return Vec::new();
    }
    let full = (angle.abs() - core::f32::consts::TAU).abs() < 1e-4 && advance == 0.0;
    let made = if full { steps - 1 } else { steps };
    let offsets: Vec<Vec3> = profile.iter().map(|&v| m.positions[v as usize] - center).collect();
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(steps as usize + 1);
    rings.push(profile.to_vec());
    m.positions.reserve(made as usize * profile.len());
    for s in 1..=made {
        let t = s as f32 / steps as f32;
        let q = Quat::from_axis_angle(axis, angle * t);
        let shift = center + axis * (advance * t);
        let ring = offsets.iter().map(|&p| m.add_vertex(shift + q.rotate(p))).collect();
        rings.push(ring);
    }
    if full {
        rings.push(profile.to_vec());
    }
    let mut faces = Vec::with_capacity((rings.len() - 1) * profile.len().saturating_sub(1));
    m.faces.reserve(faces.capacity());
    for s in 0..rings.len() - 1 {
        let (r0, r1) = (&rings[s], &rings[s + 1]);
        for i in 0..profile.len().saturating_sub(1) {
            let f = [r0[i], r1[i], r1[i + 1], r0[i + 1]];
            faces.push(m.add_face(&f));
        }
    }
    fill_missing_uvs(m);
    faces
}

// ---------------------------------------------------------------------------
// Loop cut

/// Insert `cuts` evenly spaced edge loops across the ring of quads through
/// `edge` (Blender's Loop Cut). The ring is walked with the half-edge
/// structure from the edge's faces to the opposite edge of each quad until it
/// closes, reaches a boundary or reaches a non-quad, which then gets the new
/// vertices inserted into its edge. Returns the new vertices.
pub fn loop_cut(m: &mut Mesh, edge: [u32; 2], cuts: u32) -> Vec<u32> {
    if m.faces.is_empty() {
        return Vec::new();
    }
    let cuts = cuts.max(1);
    let he = FastHalfEdges::build(m);
    let [a, b] = edge;
    let Some(h0) = he.dir.get(pack_dir(a, b)).or_else(|| he.dir.get(pack_dir(b, a))) else {
        return Vec::new();
    };

    // Ring edges with an orientation (side 0 -> side 1), and ring quads with
    // the half-edge they were entered through.
    let mut orient: FlatU64Map<(u32, u32)> = FlatU64Map::with_capacity(32);
    orient.insert(pack_undir(a, b), (a, b));
    let mut ring_face_he = vec![NONE; m.faces.len()];
    let mut starts = [h0, NONE];
    let mut start_len = 1usize;
    if he.twin[h0 as usize] != NONE {
        starts[1] = he.twin[h0 as usize];
        start_len = 2;
    }
    for &start in &starts[..start_len] {
        let mut h = start;
        loop {
            let f = he.face[h as usize] as usize;
            if m.faces[f].verts.len() != 4 || ring_face_he[f] != NONE {
                break;
            }
            ring_face_he[f] = h;
            let (x, y) = (he.origin[h as usize], he.dest(h));
            let opp = he.next[he.next[h as usize] as usize];
            let (z, w) = (he.origin[opp as usize], he.dest(opp));
            // Quad [x, y, z, w]: w faces x and z faces y across the quad.
            let o = orient.get(pack_undir(x, y)).unwrap();
            let oo = if o == (x, y) { (w, z) } else { (z, w) };
            orient.get_or_insert_with(pack_undir(z, w), || oo);
            let t = he.twin[opp as usize];
            if t == NONE {
                break;
            }
            h = t;
        }
    }

    // New vertices on every ring edge, stored contiguously in `new_verts`
    // in sorted undirected-edge order.
    let mut keys: Vec<u64> = orient.iter().map(|(k, _)| k).collect();
    keys.sort_unstable();
    let cuts_usize = cuts as usize;
    let mut new_verts = Vec::with_capacity(keys.len() * cuts_usize);
    // Maps undirected edge key -> start offset into `new_verts`.
    let mut point_start: FlatU64Map<u32> = FlatU64Map::with_capacity(keys.len());
    let inv_cuts = 1.0 / (cuts + 1) as f32;
    for k in keys {
        let (s, e) = orient.get(k).unwrap();
        let (ps, pe) = (m.positions[s as usize], m.positions[e as usize]);
        let start = new_verts.len() as u32;
        point_start.insert(k, start);
        for i in 1..=cuts {
            let t = i as f32 * inv_cuts;
            new_verts.push(m.add_vertex_interp(ps.lerp(pe, t), &[(s, 1.0 - t), (e, t)]));
        }
    }

    let old = std::mem::take(&mut m.faces);
    m.faces.reserve(old.len() + orient.len() * cuts_usize);
    let mut left: Vec<(u32, Vec2)> = Vec::with_capacity(cuts_usize + 2);
    let mut right: Vec<(u32, Vec2)> = Vec::with_capacity(cuts_usize + 2);

    for (fi, f) in old.into_iter().enumerate() {
        let n = f.verts.len();
        let has_uv = f.uvs.len() == n;
        let h = ring_face_he[fi];
        if h != NONE {
            let c = (h - he.face_start[fi]) as usize;
            let (i0, i1, i2, i3) = (c, (c + 1) & 3, (c + 2) & 3, (c + 3) & 3);
            let (x, y, z, w) = (f.verts[i0], f.verts[i1], f.verts[i2], f.verts[i3]);
            let (ux, uy, uz, uw) = if has_uv {
                (f.uvs[i0], f.uvs[i1], f.uvs[i2], f.uvs[i3])
            } else {
                (Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO)
            };
            left.clear();
            left.push((x, ux));
            let kxy = pack_undir(x, y);
            if let Some(st) = point_start.get(kxy) {
                let fwd = orient.get(kxy).unwrap().0 == x;
                let st = st as usize;
                for i in 0..cuts_usize {
                    let v = new_verts[if fwd { st + i } else { st + cuts_usize - 1 - i }];
                    let t = (i + 1) as f32 * inv_cuts;
                    left.push((v, ux.lerp(uy, t)));
                }
            }
            left.push((y, uy));

            right.clear();
            right.push((w, uw));
            let kwz = pack_undir(w, z);
            if let Some(st) = point_start.get(kwz) {
                let fwd = orient.get(kwz).unwrap().0 == w;
                let st = st as usize;
                for i in 0..cuts_usize {
                    let v = new_verts[if fwd { st + i } else { st + cuts_usize - 1 - i }];
                    let t = (i + 1) as f32 * inv_cuts;
                    right.push((v, uw.lerp(uz, t)));
                }
            }
            right.push((z, uz));

            let segs = left.len().min(right.len()) - 1;
            for k in 0..segs {
                let (l0, l1, r1, r0) = (left[k], left[k + 1], right[k + 1], right[k]);
                m.faces.push(Face {
                    verts: vec![l0.0, l1.0, r1.0, r0.0],
                    uvs: if has_uv { vec![l0.1, l1.1, r1.1, r0.1] } else { Vec::new() },
                    material: f.material,
                    smooth: f.smooth,
                });
            }
        } else {
            // Fast path: untouched face (no edge in ring) moves with zero reallocation.
            let mut touches = false;
            for c in 0..n {
                let (u, v) = (f.verts[c], f.verts[(c + 1) % n]);
                if point_start.get(pack_undir(u, v)).is_some() {
                    touches = true;
                    break;
                }
            }
            if !touches {
                m.faces.push(f);
                continue;
            }
            let mut nf = Face {
                verts: Vec::with_capacity(n + cuts_usize),
                uvs: if has_uv { Vec::with_capacity(n + cuts_usize) } else { Vec::new() },
                material: f.material,
                smooth: f.smooth,
            };
            for c in 0..n {
                let nx = (c + 1) % n;
                let (u, v) = (f.verts[c], f.verts[nx]);
                nf.verts.push(u);
                if has_uv {
                    nf.uvs.push(f.uvs[c]);
                }
                let kuv = pack_undir(u, v);
                if let Some(st) = point_start.get(kuv) {
                    let fwd = orient.get(kuv).unwrap().0 == u;
                    let st = st as usize;
                    for i in 0..cuts_usize {
                        nf.verts.push(new_verts[if fwd { st + i } else { st + cuts_usize - 1 - i }]);
                        if has_uv {
                            let t = (i + 1) as f32 * inv_cuts;
                            nf.uvs.push(f.uvs[c].lerp(f.uvs[nx], t));
                        }
                    }
                }
            }
            m.faces.push(nf);
        }
    }
    new_verts
}

// ---------------------------------------------------------------------------
// Bisect (knife along a plane)

/// Cut every face along the plane through `co` with normal `no` (Blender's
/// Bisect, the knife's plane mode). Faces crossing the plane are split;
/// `clear_inner` / `clear_outer` delete the part behind / in front of the
/// plane, and `fill` closes the cut with n-gons when one side is cleared.
/// Faces crossing the plane more than twice (strongly concave) are split by
/// side, which keeps the mesh valid but may not match the exact cut.
/// Returns the vertices lying on the plane afterwards (the cut loop).
pub fn bisect(m: &mut Mesh, co: Vec3, no: Vec3, fill: bool, clear_inner: bool, clear_outer: bool) -> Vec<u32> {
    if m.faces.is_empty() || !is_finite_vec3(co) || !is_finite_vec3(no) {
        return Vec::new();
    }
    let n = no.normalize();
    if n == Vec3::ZERO {
        return Vec::new();
    }
    let eps = 1e-5 * scale_of(m);
    let dist: Vec<f32> = m.positions.iter().map(|&p| (p - co).dot(n)).collect();
    let mut sides: Vec<i8> = dist
        .iter()
        .map(|&d| {
            if d > eps {
                1
            } else if d < -eps {
                -1
            } else {
                0
            }
        })
        .collect();
    let mut cut_vert: FlatU64Map<u32> = FlatU64Map::new();
    let old = std::mem::take(&mut m.faces);
    m.faces.reserve(old.len());
    let mut poly: Vec<(u32, Vec2)> = Vec::with_capacity(16);

    for f in old {
        let k = f.verts.len();
        if k < 3 {
            continue;
        }
        let mut has_pos = false;
        let mut has_neg = false;
        for &v in &f.verts {
            let s = sides[v as usize];
            if s > 0 {
                has_pos = true;
            } else if s < 0 {
                has_neg = true;
            }
        }
        // Fast path: non-crossing face avoids all allocations and moves directly.
        if !(has_pos && has_neg) {
            if (has_pos && clear_outer) || (has_neg && clear_inner) {
                continue;
            }
            m.faces.push(f);
            continue;
        }

        let has_uv = f.uvs.len() == k;
        poly.clear();
        for c in 0..k {
            let nx = (c + 1) % k;
            let (a, b) = (f.verts[c], f.verts[nx]);
            let ua = if has_uv { f.uvs[c] } else { Vec2::ZERO };
            poly.push((a, ua));
            if sides[a as usize] * sides[b as usize] == -1 {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let denom = dist[lo as usize] - dist[hi as usize];
                let t = if denom.abs() > 1e-20 { dist[lo as usize] / denom } else { 0.5 };
                let key = pack_dir(lo, hi);
                let v = *cut_vert.get_or_insert_with(key, || {
                    let p = m.positions[lo as usize].lerp(m.positions[hi as usize], t);
                    m.positions.push(p);
                    sides.push(0);
                    (m.positions.len() - 1) as u32
                });
                let ub = if has_uv { f.uvs[nx] } else { Vec2::ZERO };
                let ta = if a == lo { t } else { 1.0 - t };
                poly.push((v, ua.lerp(ub, ta)));
            }
        }
        if !clear_outer {
            let mut verts = Vec::with_capacity(poly.len());
            let mut uvs = if has_uv { Vec::with_capacity(poly.len()) } else { Vec::new() };
            for &(v, uv) in &poly {
                if sides[v as usize] >= 0 {
                    verts.push(v);
                    if has_uv {
                        uvs.push(uv);
                    }
                }
            }
            if verts.len() >= 3 {
                m.faces.push(Face { verts, uvs, material: f.material, smooth: f.smooth });
            }
        }
        if !clear_inner {
            let mut verts = Vec::with_capacity(poly.len());
            let mut uvs = if has_uv { Vec::with_capacity(poly.len()) } else { Vec::new() };
            for &(v, uv) in &poly {
                if sides[v as usize] <= 0 {
                    verts.push(v);
                    if has_uv {
                        uvs.push(uv);
                    }
                }
            }
            if verts.len() >= 3 {
                m.faces.push(Face { verts, uvs, material: f.material, smooth: f.smooth });
            }
        }
    }
    if fill && clear_inner != clear_outer {
        for mut lp in boundary_loops(m) {
            if lp.iter().all(|&v| sides[v as usize] == 0) {
                lp.reverse();
                m.add_face(&lp);
            }
        }
        fill_missing_uvs(m);
    }
    m.remove_unused_vertices();
    (0..m.positions.len() as u32)
        .filter(|&v| (m.positions[v as usize] - co).dot(n).abs() <= eps)
        .collect()
}

// ---------------------------------------------------------------------------
// Bevel

/// Compact corner replacement: avoids a heap `Vec<u32>` per corner for the
/// 99% single-vertex case.
#[derive(Clone, Copy, Default)]
struct CornerSeq {
    start: u32,
    len: u32, // 0 => single vertex stored directly in `start`!
}

impl CornerSeq {
    #[inline]
    fn single(v: u32) -> Self {
        Self { start: v, len: 0 }
    }
    #[inline]
    fn first(self, pool: &[u32]) -> u32 {
        if self.len == 0 { self.start } else { pool[self.start as usize] }
    }
}

/// Bevel `edges` by `width` with `segments` faces across each bevel.
///
/// Works on manifold edges whose two vertices are interior (closed fan of
/// faces); others in the selection are ignored. At a vertex with two or more
/// bevelled edges, each run of faces between two bevelled edges shares one
/// new vertex, placed `width` from both edges (inside the face when the run
/// is a single face, on the shared edge otherwise). At a vertex with a single
/// bevelled edge the two new vertices slide along the neighbouring edges, so
/// the bevel tapers out like Blender's. With several segments the profile is
/// a circular arc (rational quadratic Bezier). Vertex caps are filled with an
/// n-gon (one segment) or a fan around a point on the rounded corner.
/// Returns the new faces (bevel strips and caps).
pub fn bevel_edges(m: &mut Mesh, edges: &[[u32; 2]], width: f32, segments: u32) -> Vec<u32> {
    let segments = segments.max(1);
    if !width.is_finite() || width <= 0.0 || edges.is_empty() || m.faces.is_empty() {
        return Vec::new();
    }
    let nv = m.positions.len();
    let he = FastHalfEdges::build(m);
    let mut corner_count = vec![0u32; nv];
    for f in &m.faces {
        for &v in &f.verts {
            if (v as usize) < nv {
                corner_count[v as usize] += 1;
            }
        }
    }

    // Ordered fan of outgoing half-edges around an interior vertex.
    let mut fan_pool: Vec<u32> = Vec::new();
    // Maps vertex -> (start, len) inside `fan_pool`, or (NONE, 0) if rejected.
    let mut fan_ranges: FlatU64Map<(u32, u32)> = FlatU64Map::with_capacity(edges.len() * 2);
    let mut sel = FlatU64Set::with_capacity(edges.len());
    let mut sel_list: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    let mut tmp_fan: Vec<u32> = Vec::with_capacity(16);

    for &[a, b] in edges {
        if a == b || (a as usize) >= nv || (b as usize) >= nv {
            continue;
        }
        let k = pack_undir(a, b);
        if sel.contains(k) || he.dir.get(pack_dir(a, b)).is_none() || he.dir.get(pack_dir(b, a)).is_none() {
            continue;
        }
        let mut ok = true;
        for v in [a, b] {
            let range = match fan_ranges.get(v as u64) {
                Some(r) => r,
                None => {
                    let start = he.vertex_out[v as usize];
                    let cc = corner_count[v as usize] as usize;
                    let computed = if start == NONE || cc < 3 {
                        (NONE, 0)
                    } else {
                        tmp_fan.clear();
                        tmp_fan.push(start);
                        let mut h = start;
                        let mut valid = true;
                        loop {
                            let t = he.twin[he.prev[h as usize] as usize];
                            if t == NONE {
                                valid = false;
                                break;
                            }
                            if t == start {
                                break;
                            }
                            tmp_fan.push(t);
                            h = t;
                            if tmp_fan.len() > cc {
                                valid = false;
                                break;
                            }
                        }
                        if valid && tmp_fan.len() == cc {
                            let st = fan_pool.len() as u32;
                            fan_pool.extend_from_slice(&tmp_fan);
                            (st, tmp_fan.len() as u32)
                        } else {
                            (NONE, 0)
                        }
                    };
                    fan_ranges.insert(v as u64, computed);
                    computed
                }
            };
            if range.0 == NONE {
                ok = false;
            }
        }
        if ok {
            sel.insert(k);
            sel_list.push(unpack_edge(k));
        }
    }
    if sel_list.is_empty() {
        return Vec::new();
    }

    // Lazily cached face normals (only computed for faces touched by bevelled vertices).
    let mut cached_normals: Vec<Vec3> = vec![Vec3::ZERO; m.faces.len()];
    let mut normal_valid: Vec<bool> = vec![false; m.faces.len()];
    let mut face_touched: Vec<bool> = vec![false; m.faces.len()];

    let mut corner: FlatU64Map<CornerSeq> = FlatU64Map::with_capacity(sel_list.len() * 4);
    let mut corner_pool: Vec<u32> = Vec::new();
    let mut bv_normal: FlatU64Map<Vec3> = FlatU64Map::with_capacity(sel_list.len() * 4);
    let mut profiles: FlatU64Map<(u32, u32)> = FlatU64Map::new();
    let mut profile_pool: Vec<u32> = Vec::new();

    let mut verts: Vec<u32> = fan_ranges
        .iter()
        .filter_map(|(vk, (st, _))| (st != NONE).then_some(vk as u32))
        .collect();
    verts.sort_unstable();

    let mut nbr: Vec<u32> = Vec::with_capacity(16);
    let mut unit: Vec<Vec3> = Vec::with_capacity(16);
    let mut lens: Vec<f32> = Vec::with_capacity(16);
    let mut bev: Vec<usize> = Vec::with_capacity(16);
    let mut prof_scratch: Vec<u32> = Vec::with_capacity(segments as usize + 2);

    for &v in &verts {
        let (fs, flen) = fan_ranges.get(v as u64).unwrap();
        let hs = &fan_pool[fs as usize..(fs + flen) as usize];
        let n = hs.len();
        let pv = m.positions[v as usize];
        nbr.clear();
        unit.clear();
        lens.clear();
        bev.clear();
        for (i, &h) in hs.iter().enumerate() {
            let u = he.dest(h);
            nbr.push(u);
            let d = m.positions[u as usize] - pv;
            let l = d.length();
            lens.push(l);
            unit.push(if l > 1e-20 { d / l } else { Vec3::ZERO });
            if sel.contains(pack_undir(v, u)) {
                bev.push(i);
            }
            let fi = he.face[h as usize] as usize;
            face_touched[fi] = true;
            if !normal_valid[fi] {
                cached_normals[fi] = m.face_normal(fi);
                normal_valid[fi] = true;
            }
        }
        if bev.is_empty() {
            continue;
        }
        let face_of = |i: usize| he.face[hs[i % n] as usize];
        let slide = |i: usize, j: usize| -> f32 {
            let s = unit[i].cross(unit[j]).length().max(1e-4);
            (width / s).min(0.5 * lens[j])
        };
        if bev.len() >= 2 {
            for (bi, &s) in bev.iter().enumerate() {
                let e = bev[(bi + 1) % bev.len()];
                let count = (e + n - s) % n;
                let p = if count == 1 {
                    let (i, j) = (s, (s + 1) % n);
                    let sn = unit[i].cross(unit[j]).length();
                    if sn < 1e-4 {
                        pv + cached_normals[face_of(s) as usize].cross(unit[i]) * width
                    } else {
                        let k = (width / sn).min(0.5 * lens[i].min(lens[j]));
                        pv + (unit[i] + unit[j]) * k
                    }
                } else {
                    let first = (s + 1) % n;
                    let last = (e + n - 1) % n;
                    let d1 = slide(s, first);
                    let d2 = slide(e, last);
                    if first == last {
                        pv + unit[first] * ((d1 + d2) * 0.5)
                    } else {
                        (pv + unit[first] * d1 + pv + unit[last] * d2) * 0.5
                    }
                };
                let bv = m.add_vertex(p);
                bv_normal.insert(bv as u64, cached_normals[face_of(s) as usize]);
                for i in 0..count {
                    corner.insert(pack_dir(face_of(s + i), v), CornerSeq::single(bv));
                }
            }
        } else {
            let b = bev[0];
            let (bn, bp) = ((b + 1) % n, (b + n - 1) % n);
            let sa = m.add_vertex(pv + unit[bn] * slide(b, bn));
            let sc = m.add_vertex(pv + unit[bp] * slide(b, bp));
            corner.insert(pack_dir(face_of(b), v), CornerSeq::single(sa));
            corner.insert(pack_dir(face_of(bp), v), CornerSeq::single(sc));
            for step in 1..n - 1 {
                let i = (b + step) % n;
                let st = corner_pool.len() as u32;
                if n == 3 {
                    profile_path_into(m, &mut profiles, &mut profile_pool, v, sc, sa, unit[b], segments, &mut prof_scratch);
                    corner_pool.extend_from_slice(&prof_scratch);
                } else {
                    if (i + 1) % n == bp {
                        corner_pool.push(sc);
                    }
                    corner_pool.push(v);
                    if i == bn {
                        corner_pool.push(sa);
                    }
                }
                let seq_len = corner_pool.len() as u32 - st;
                let cseq = if seq_len == 1 {
                    let only = corner_pool.pop().unwrap();
                    CornerSeq::single(only)
                } else {
                    CornerSeq { start: st, len: seq_len }
                };
                corner.insert(pack_dir(face_of(i), v), cseq);
            }
        }
    }

    // Collect original edges and rebuild touched faces without cloning untouched ones.
    let old_faces = std::mem::take(&mut m.faces);
    let total_orig_edges: usize = old_faces.iter().map(|f| f.verts.len()).sum();
    let mut orig_edges = FlatU64Set::with_capacity(total_orig_edges / 2 + 16);
    let mut faces = Vec::with_capacity(old_faces.len() + sel_list.len() * segments as usize);

    for (fi, f) in old_faces.into_iter().enumerate() {
        for (a, b) in f.edges() {
            orig_edges.insert(pack_undir(a, b));
        }
        if !face_touched[fi] {
            faces.push(f);
            continue;
        }
        let k = f.verts.len();
        let has_uv = f.uvs.len() == k;
        let mut nf = Face {
            verts: Vec::with_capacity(k + 2),
            uvs: if has_uv { Vec::with_capacity(k + 2) } else { Vec::new() },
            material: f.material,
            smooth: f.smooth,
        };
        for c in 0..k {
            let v = f.verts[c];
            match corner.get(pack_dir(fi as u32, v)) {
                Some(seq) => {
                    if seq.len == 0 {
                        let x = seq.start;
                        nf.verts.push(x);
                        if has_uv {
                            nf.uvs.push(if x == v {
                                f.uvs[c]
                            } else {
                                uv_in_face_ref(&m.positions, &f, c, m.positions[x as usize])
                            });
                        }
                    } else {
                        for &x in &corner_pool[seq.start as usize..(seq.start + seq.len) as usize] {
                            nf.verts.push(x);
                            if has_uv {
                                nf.uvs.push(if x == v {
                                    f.uvs[c]
                                } else {
                                    uv_in_face_ref(&m.positions, &f, c, m.positions[x as usize])
                                });
                            }
                        }
                    }
                }
                None => {
                    nf.verts.push(v);
                    if has_uv {
                        nf.uvs.push(f.uvs[c]);
                    }
                }
            }
        }
        faces.push(nf);
    }

    // Bevel strips.
    let mut new_faces = Vec::with_capacity(sel_list.len() * segments as usize);
    let mut p_buf: Vec<u32> = Vec::with_capacity(segments as usize + 2);
    let mut q_buf: Vec<u32> = Vec::with_capacity(segments as usize + 2);
    for &(v, w) in &sel_list {
        let (hl, hr) = (he.dir.get(pack_dir(v, w)).unwrap(), he.dir.get(pack_dir(w, v)).unwrap());
        let (fl, fr) = (he.face[hl as usize], he.face[hr as usize]);
        let cv = |f: u32, x: u32| corner.get(pack_dir(f, x)).unwrap().first(&corner_pool);
        let d = (m.positions[w as usize] - m.positions[v as usize]).normalize();
        let (lv, rv, lw, rw) = (cv(fl, v), cv(fr, v), cv(fl, w), cv(fr, w));
        profile_path_into(m, &mut profiles, &mut profile_pool, v, lv, rv, d, segments, &mut p_buf);
        profile_path_into(m, &mut profiles, &mut profile_pool, w, lw, rw, -d, segments, &mut q_buf);
        let (material, smooth) = (faces[fl as usize].material, faces[fl as usize].smooth || segments > 1);
        let strip_n = p_buf.len().min(q_buf.len()) - 1;
        for j in 0..strip_n {
            faces.push(Face {
                verts: vec![q_buf[j], p_buf[j], p_buf[j + 1], q_buf[j + 1]],
                uvs: Vec::new(),
                material,
                smooth,
            });
            new_faces.push((faces.len() - 1) as u32);
        }
    }
    m.faces = faces;

    // Caps: holes made only of new edges.
    for mut lp in boundary_loops(m) {
        let k = lp.len();
        if (0..k).any(|i| orig_edges.contains(pack_undir(lp[i], lp[(i + 1) % k]))) {
            continue;
        }
        lp.reverse();
        let material = 0;
        if segments > 1 && k > 4 {
            let center = cap_center(m, &lp, &bv_normal, width);
            let c = m.add_vertex(center);
            for i in 0..k {
                m.faces.push(Face {
                    verts: vec![lp[i], lp[(i + 1) % k], c],
                    uvs: Vec::new(),
                    material,
                    smooth: true,
                });
                new_faces.push((m.faces.len() - 1) as u32);
            }
        } else {
            m.faces.push(Face { verts: lp, uvs: Vec::new(), material, smooth: segments > 1 });
            new_faces.push((m.faces.len() - 1) as u32);
        }
    }
    fill_missing_uvs(m);
    m.remove_unused_vertices();
    new_faces
}

#[inline]
fn profile_key(v: u32, lo: u32, hi: u32) -> u64 {
    // Mix (v, lo, hi) with exact pair key since (lo, hi) uniquely identifies
    // the pair of newly created sector vertices around `v`.
    let _ = v;
    pack_dir(lo, hi)
}

/// Write the vertex path from `a` to `b` (both included) across the bevel
/// profile at vertex `v` into `out`, creating the inner points the first time.
#[allow(clippy::too_many_arguments)]
fn profile_path_into(
    m: &mut Mesh,
    profiles: &mut FlatU64Map<(u32, u32)>,
    pool: &mut Vec<u32>,
    v: u32,
    a: u32,
    b: u32,
    d: Vec3,
    segments: u32,
    out: &mut Vec<u32>,
) {
    out.clear();
    if segments <= 1 || a == b {
        out.push(a);
        out.push(b);
        return;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let key = profile_key(v, lo, hi);
    let (st, len) = match profiles.get(key) {
        Some(r) => r,
        None => {
            let pv = m.positions[v as usize];
            let (pa, pb) = (m.positions[lo as usize], m.positions[hi as usize]);
            let c = pv + d * (((pa - pv).dot(d) + (pb - pv).dot(d)) * 0.5);
            let (ca, cb) = ((pa - c).normalize(), (pb - c).normalize());
            let theta = ca.dot(cb).clamp(-1.0, 1.0).acos();
            let wgt = (theta * 0.5).sin();
            let st = pool.len() as u32;
            let inv_seg = 1.0 / segments as f32;
            for i in 1..segments {
                let t = i as f32 * inv_seg;
                let omt = 1.0 - t;
                let (b0, b1, b2) = (omt * omt, 2.0 * t * omt * wgt, t * t);
                let nv = m.add_vertex((pa * b0 + c * b1 + pb * b2) / (b0 + b1 + b2));
                pool.push(nv);
            }
            let r = (st, segments - 1);
            profiles.insert(key, r);
            r
        }
    };
    let inner = &pool[st as usize..(st + len) as usize];
    out.push(a);
    if a == lo {
        out.extend_from_slice(inner);
    } else {
        out.extend(inner.iter().rev().copied());
    }
    out.push(b);
}

/// A point for the middle of a rounded vertex cap: the estimated centre of
/// the rounding sphere (each sector vertex minus `width` along its face
/// normal) pushed out to the cap's average radius, towards the loop centroid.
fn cap_center(m: &Mesh, lp: &[u32], normals: &FlatU64Map<Vec3>, width: f32) -> Vec3 {
    let centroid = lp.iter().fold(Vec3::ZERO, |a, &v| a + m.positions[v as usize]) / lp.len() as f32;
    let mut est_sum = Vec3::ZERO;
    let mut est_cnt = 0u32;
    for &v in lp {
        if let Some(n) = normals.get(v as u64) {
            est_sum += m.positions[v as usize] - n * width;
            est_cnt += 1;
        }
    }
    if est_cnt == 0 {
        return centroid;
    }
    let o = est_sum / est_cnt as f32;
    let r = lp.iter().map(|&v| m.positions[v as usize].distance(o)).sum::<f32>() / lp.len() as f32;
    let dir = (centroid - o).normalize();
    if dir.length_squared() < 0.5 {
        centroid
    } else {
        o + dir * r
    }
}

// ---------------------------------------------------------------------------
// Limited dissolve

/// Merge adjacent faces that lie in one plane (normals within `angle`
/// radians, same material) into single n-gons, then remove vertices left in
/// the middle of a straight edge between two faces. Regions that would form
/// a face with a hole are left alone. Returns how many faces were removed.
pub fn dissolve_coplanar(m: &mut Mesh, angle: f32) -> usize {
    let nf = m.faces.len();
    if nf < 2 {
        return 0;
    }
    let before = nf;
    let mut normals = Vec::with_capacity(nf);
    let mut centers = Vec::with_capacity(nf);
    let mut total_edges = 0usize;
    for f in &m.faces {
        let (n, _, c) = face_normal_area_center(&m.positions, &f.verts);
        normals.push(n);
        centers.push(c);
        total_edges += f.verts.len();
    }
    let scale = scale_of(m);
    let cos_lim = angle.cos();
    let off_lim = 1e-5 * scale;

    let mut by_edge = EdgeIncidence::with_capacity(total_edges / 2 + 16);
    for (fi, f) in m.faces.iter().enumerate() {
        for (a, b) in f.edges() {
            by_edge.push(pack_undir(a, b), fi as u32);
        }
    }

    // Union-find over faces; always union higher root into lower root so each
    // component root is deterministically its minimum face index.
    let mut parent: Vec<u32> = (0..nf as u32).collect();
    #[inline]
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }

    for &slot in &by_edge.slots {
        if slot.key == EMPTY_KEY || slot.f1 == EDGE_SINGLE || slot.f1 == EDGE_OVERFLOW {
            continue;
        }
        let (f, g) = (slot.f0 as usize, slot.f1 as usize);
        if m.faces[f].material != m.faces[g].material || normals[f].dot(normals[g]) < cos_lim {
            continue;
        }
        let off = (centers[g] - centers[f]).dot(normals[f]).abs();
        if off > off_lim {
            continue;
        }
        let (rf, rg) = (find(&mut parent, f as u32), find(&mut parent, g as u32));
        if rf != rg {
            if rf < rg {
                parent[rg as usize] = rf;
            } else {
                parent[rf as usize] = rg;
            }
        }
    }

    // Group faces by root in flat CSR (preserving ascending face order per group).
    let mut group_size = vec![0u32; nf];
    for f in 0..nf as u32 {
        let r = find(&mut parent, f);
        parent[f as usize] = r;
        group_size[r as usize] += 1;
    }
    let mut multi_roots: Vec<u32> = Vec::new();
    let mut group_off = vec![0u32; nf];
    let mut total_grouped = 0u32;
    for r in 0..nf {
        if group_size[r] >= 2 {
            multi_roots.push(r as u32);
            group_off[r] = total_grouped;
            total_grouped += group_size[r];
        }
    }
    if multi_roots.is_empty() {
        dissolve_straight_vertices(m);
        m.remove_unused_vertices();
        return before - m.faces.len();
    }

    let mut group_cursor = group_off.clone();
    let mut group_faces = vec![0u32; total_grouped as usize];
    for f in 0..nf as u32 {
        let r = parent[f as usize] as usize;
        if group_size[r] >= 2 {
            let pos = group_cursor[r] as usize;
            group_faces[pos] = f;
            group_cursor[r] += 1;
        }
    }

    let mut remove = vec![false; nf];
    let mut added = Vec::with_capacity(multi_roots.len());
    let mut directed = FlatU64Set::new();
    let mut uv_of: FlatU64Map<Vec2> = FlatU64Map::new();
    let mut next_v: FlatU64Map<u32> = FlatU64Map::new();

    for r in multi_roots {
        let start_idx = group_off[r as usize] as usize;
        let fs = &group_faces[start_idx..start_idx + group_size[r as usize] as usize];
        directed.clear();
        uv_of.clear();
        next_v.clear();
        let mut has_uv = true;
        for &f in fs {
            let face = &m.faces[f as usize];
            for (a, b) in face.edges() {
                directed.insert(pack_dir(a, b));
            }
            let f_has_uv = face.uvs.len() == face.verts.len();
            has_uv &= f_has_uv;
            if f_has_uv {
                for (&v, &uv) in face.verts.iter().zip(&face.uvs) {
                    uv_of.get_or_insert_with(v as u64, || uv);
                }
            }
        }
        let mut pinched = false;
        let mut min_start = u32::MAX;
        for k in directed.iter() {
            let (a, b) = unpack_edge(k);
            if !directed.contains(pack_dir(b, a)) {
                if next_v.insert(a as u64, b).is_some() {
                    pinched = true;
                    break;
                }
                if a < min_start {
                    min_start = a;
                }
            }
        }
        if pinched || next_v.is_empty() {
            continue;
        }
        let boundary_len = next_v.len();
        let mut lp = Vec::with_capacity(boundary_len);
        lp.push(min_start);
        let mut cur = next_v.get(min_start as u64).unwrap();
        while cur != min_start && lp.len() <= boundary_len {
            lp.push(cur);
            match next_v.get(cur as u64) {
                Some(n) => cur = n,
                None => break,
            }
        }
        if cur != min_start || lp.len() != boundary_len {
            continue; // several loops: the region has a hole
        }
        let src = &m.faces[fs[0] as usize];
        let uvs = if has_uv {
            lp.iter().map(|&v| uv_of.get(v as u64).unwrap_or(Vec2::ZERO)).collect()
        } else {
            Vec::new()
        };
        added.push(Face { verts: lp, uvs, material: src.material, smooth: src.smooth });
        for &f in fs {
            remove[f as usize] = true;
        }
    }
    if !added.is_empty() {
        let mut i = 0;
        m.faces.retain(|_| {
            let keep = !remove[i];
            i += 1;
            keep
        });
        m.faces.extend(added);
    }
    dissolve_straight_vertices(m);
    m.remove_unused_vertices();
    before - m.faces.len()
}

/// Remove vertices that sit in the middle of a straight edge between exactly
/// two faces (valence 2), as left behind by dissolving and by booleans.
fn dissolve_straight_vertices(m: &mut Mesh) {
    let nv = m.positions.len();
    if nv == 0 || m.faces.is_empty() {
        return;
    }
    let mut uses = vec![0u32; nv];
    let mut nbrs: Vec<[u32; 2]> = vec![[NONE; 2]; nv];
    // 0, 1, 2 unique neighbours; 3 = overflow (>2 unique neighbours).
    let mut nbr_count = vec![0u8; nv];

    #[inline]
    fn add_nbr(nbrs: &mut [[u32; 2]], nbr_count: &mut [u8], x: usize, y: u32) {
        let c = nbr_count[x];
        if c == 0 {
            nbrs[x][0] = y;
            nbr_count[x] = 1;
        } else if c == 1 {
            if nbrs[x][0] != y {
                nbrs[x][1] = y;
                nbr_count[x] = 2;
            }
        } else if c == 2 && nbrs[x][0] != y && nbrs[x][1] != y {
            nbr_count[x] = 3;
        }
    }

    for f in &m.faces {
        let k = f.verts.len();
        for c in 0..k {
            let a = f.verts[c];
            let b = f.verts[(c + 1) % k];
            if (a as usize) < nv {
                uses[a as usize] += 1;
            }
            if a != b && (a as usize) < nv && (b as usize) < nv {
                add_nbr(&mut nbrs, &mut nbr_count, a as usize, b);
                add_nbr(&mut nbrs, &mut nbr_count, b as usize, a);
            }
        }
    }
    for &[a, b] in &m.loose_edges {
        if a != b && (a as usize) < nv && (b as usize) < nv {
            add_nbr(&mut nbrs, &mut nbr_count, a as usize, b);
            add_nbr(&mut nbrs, &mut nbr_count, b as usize, a);
        }
    }

    let tol = 1e-6 * scale_of(m);
    let mut any_removable = false;
    let removable: Vec<bool> = (0..nv)
        .map(|v| {
            if uses[v] != 2 || nbr_count[v] != 2 {
                return false;
            }
            let p = m.positions[v];
            let (a, b) = (m.positions[nbrs[v][0] as usize], m.positions[nbrs[v][1] as usize]);
            let ab = b - a;
            let len = ab.length();
            let rm = len > 0.0 && (p - a).cross(ab).length() / len <= tol && (p - a).dot(b - p) > 0.0;
            if rm {
                any_removable = true;
            }
            rm
        })
        .collect();
    if !any_removable {
        return;
    }
    for f in &mut m.faces {
        let k = f.verts.len();
        let drop = f.verts.iter().filter(|&&v| (v as usize) < nv && removable[v as usize]).count();
        if drop == 0 || k - drop < 3 {
            continue;
        }
        let has_uv = f.uvs.len() == k;
        let mut verts = Vec::with_capacity(k - drop);
        let mut uvs = if has_uv { Vec::with_capacity(k - drop) } else { Vec::new() };
        for i in 0..k {
            let v = f.verts[i];
            if (v as usize) >= nv || !removable[v as usize] {
                verts.push(v);
                if has_uv {
                    uvs.push(f.uvs[i]);
                }
            }
        }
        f.verts = verts;
        f.uvs = uvs;
    }
}

// ---------------------------------------------------------------------------
// Booleans

/// Which boolean to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Difference,
    Intersect,
}

type D3 = [f64; 3];

#[inline]
fn d_sub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn d_dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn d_lerp(a: D3, b: D3, t: f64) -> D3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[derive(Clone, Copy, Debug)]
struct BPlane {
    n: D3,
    w: f64,
}

#[derive(Clone, Copy, Debug)]
struct BVert {
    p: D3,
    uv: Vec2,
}

/// A convex polygon of a BSP solid.
#[derive(Clone, Debug)]
struct BPoly {
    verts: Vec<BVert>,
    plane: BPlane,
    material: u16,
    smooth: bool,
}

impl BPoly {
    /// Build from vertices, computing the plane (Newell); None if degenerate.
    fn new(verts: Vec<BVert>, material: u16, smooth: bool) -> Option<BPoly> {
        let mut n = [0.0f64; 3];
        let k = verts.len();
        if k < 3 {
            return None;
        }
        for i in 0..k {
            let (p, q) = (verts[i].p, verts[(i + 1) % k].p);
            n[0] += (p[1] - q[1]) * (p[2] + q[2]);
            n[1] += (p[2] - q[2]) * (p[0] + q[0]);
            n[2] += (p[0] - q[0]) * (p[1] + q[1]);
        }
        let len = d_dot(n, n).sqrt();
        if !(len > 1e-18) || !len.is_finite() {
            return None;
        }
        let inv = 1.0 / len;
        let n = [n[0] * inv, n[1] * inv, n[2] * inv];
        let w = d_dot(n, verts[0].p);
        if !w.is_finite() {
            return None;
        }
        Some(BPoly { verts, plane: BPlane { n, w }, material, smooth })
    }
    #[inline]
    fn flip(&mut self) {
        self.verts.reverse();
        self.plane = BPlane {
            n: [-self.plane.n[0], -self.plane.n[1], -self.plane.n[2]],
            w: -self.plane.w,
        };
    }
}

/// Split `poly` by `plane` into coplanar/front/back lists using stack storage
/// for vertex classifications (zero heap alloc per split for <= 16 corners).
fn split_poly(
    plane: &BPlane,
    poly: BPoly,
    eps: f64,
    cop_front: &mut Vec<BPoly>,
    cop_back: &mut Vec<BPoly>,
    front: &mut Vec<BPoly>,
    back: &mut Vec<BPoly>,
    types_spill: &mut Vec<u8>,
) {
    const FRONT: u8 = 1;
    const BACK: u8 = 2;
    let k = poly.verts.len();
    let mut stack_types = [0u8; 16];
    let types: &mut [u8] = if k <= 16 {
        &mut stack_types[..k]
    } else {
        types_spill.resize(k, 0);
        &mut types_spill[..k]
    };
    let mut kind = 0u8;
    for i in 0..k {
        let t = d_dot(plane.n, poly.verts[i].p) - plane.w;
        let ty = if t < -eps {
            BACK
        } else if t > eps {
            FRONT
        } else {
            0
        };
        types[i] = ty;
        kind |= ty;
    }
    match kind {
        0 => {
            if d_dot(plane.n, poly.plane.n) > 0.0 {
                cop_front.push(poly);
            } else {
                cop_back.push(poly);
            }
        }
        FRONT => front.push(poly),
        BACK => back.push(poly),
        _ => {
            let mut f = Vec::with_capacity(k + 1);
            let mut b = Vec::with_capacity(k + 1);
            for i in 0..k {
                let j = if i + 1 == k { 0 } else { i + 1 };
                let (ti, tj) = (types[i], types[j]);
                let (vi, vj) = (poly.verts[i], poly.verts[j]);
                if ti != BACK {
                    f.push(vi);
                }
                if ti != FRONT {
                    b.push(vi);
                }
                if (ti | tj) == (FRONT | BACK) {
                    let denom = d_dot(plane.n, d_sub(vj.p, vi.p));
                    let t = if denom.abs() > 1e-30 {
                        (plane.w - d_dot(plane.n, vi.p)) / denom
                    } else {
                        0.5
                    };
                    let v = BVert { p: d_lerp(vi.p, vj.p, t), uv: vi.uv.lerp(vj.uv, t as f32) };
                    f.push(v);
                    b.push(v);
                }
            }
            if f.len() >= 3 {
                front.push(BPoly { verts: f, plane: poly.plane, material: poly.material, smooth: poly.smooth });
            }
            if b.len() >= 3 {
                back.push(BPoly { verts: b, plane: poly.plane, material: poly.material, smooth: poly.smooth });
            }
        }
    }
}

/// Classification of a single polygon against a BSP plane.
enum ClipSplit {
    Front(BPoly),
    Back(BPoly),
    Both(Option<BPoly>, Option<BPoly>),
}

/// Classify/split a single polygon against `plane` without allocating any
/// surrounding `Vec<BPoly>` containers.
#[inline]
fn clip_split_one(plane: &BPlane, poly: BPoly, eps: f64, types_spill: &mut Vec<u8>) -> ClipSplit {
    const FRONT: u8 = 1;
    const BACK: u8 = 2;
    let k = poly.verts.len();
    let mut stack_types = [0u8; 16];
    let types: &mut [u8] = if k <= 16 {
        &mut stack_types[..k]
    } else {
        types_spill.resize(k, 0);
        &mut types_spill[..k]
    };
    let mut kind = 0u8;
    for i in 0..k {
        let t = d_dot(plane.n, poly.verts[i].p) - plane.w;
        let ty = if t < -eps {
            BACK
        } else if t > eps {
            FRONT
        } else {
            0
        };
        types[i] = ty;
        kind |= ty;
    }
    match kind {
        0 => {
            if d_dot(plane.n, poly.plane.n) > 0.0 {
                ClipSplit::Front(poly)
            } else {
                ClipSplit::Back(poly)
            }
        }
        FRONT => ClipSplit::Front(poly),
        BACK => ClipSplit::Back(poly),
        _ => {
            let mut f = Vec::with_capacity(k + 1);
            let mut b = Vec::with_capacity(k + 1);
            for i in 0..k {
                let j = if i + 1 == k { 0 } else { i + 1 };
                let (ti, tj) = (types[i], types[j]);
                let (vi, vj) = (poly.verts[i], poly.verts[j]);
                if ti != BACK {
                    f.push(vi);
                }
                if ti != FRONT {
                    b.push(vi);
                }
                if (ti | tj) == (FRONT | BACK) {
                    let denom = d_dot(plane.n, d_sub(vj.p, vi.p));
                    let t = if denom.abs() > 1e-30 {
                        (plane.w - d_dot(plane.n, vi.p)) / denom
                    } else {
                        0.5
                    };
                    let v = BVert { p: d_lerp(vi.p, vj.p, t), uv: vi.uv.lerp(vj.uv, t as f32) };
                    f.push(v);
                    b.push(v);
                }
            }
            let fp = (f.len() >= 3).then(|| BPoly { verts: f, plane: poly.plane, material: poly.material, smooth: poly.smooth });
            let bp = (b.len() >= 3).then(|| BPoly { verts: b, plane: poly.plane, material: poly.material, smooth: poly.smooth });
            ClipSplit::Both(fp, bp)
        }
    }
}

#[derive(Default)]
struct BspNode {
    plane: Option<BPlane>,
    front: Option<usize>,
    back: Option<usize>,
    polys: Vec<BPoly>,
}

/// A BSP tree stored in an arena; every traversal is iterative so deep trees
/// cannot overflow the stack.
struct Bsp {
    nodes: Vec<BspNode>,
    eps: f64,
}

impl Bsp {
    fn new(polys: Vec<BPoly>, eps: f64) -> Bsp {
        let mut t = Bsp { nodes: vec![BspNode::default()], eps };
        t.build(polys);
        t
    }

    fn child(&mut self, node: usize, front: bool) -> usize {
        let existing = if front { self.nodes[node].front } else { self.nodes[node].back };
        if let Some(c) = existing {
            return c;
        }
        self.nodes.push(BspNode::default());
        let c = self.nodes.len() - 1;
        if front {
            self.nodes[node].front = Some(c);
        } else {
            self.nodes[node].back = Some(c);
        }
        c
    }

    fn build(&mut self, polys: Vec<BPoly>) {
        if polys.is_empty() {
            return;
        }
        let mut stack = vec![(0usize, polys)];
        let mut types_spill = Vec::new();
        let mut cf = Vec::new();
        let mut cb = Vec::new();
        while let Some((ni, mut polys)) = stack.pop() {
            if polys.is_empty() {
                continue;
            }
            // Fast leaf path: single polygon on a fresh node needs no split buffers.
            if polys.len() == 1 && self.nodes[ni].plane.is_none() {
                let p = polys.pop().unwrap();
                self.nodes[ni].plane = Some(p.plane);
                self.nodes[ni].polys.push(p);
                continue;
            }
            let plane = *self.nodes[ni].plane.get_or_insert(polys[0].plane);
            cf.clear();
            cb.clear();
            let mut f = Vec::new();
            let mut b = Vec::new();
            for p in polys {
                split_poly(&plane, p, self.eps, &mut cf, &mut cb, &mut f, &mut b, &mut types_spill);
            }
            self.nodes[ni].polys.append(&mut cf);
            self.nodes[ni].polys.append(&mut cb);
            if !f.is_empty() {
                let c = self.child(ni, true);
                stack.push((c, f));
            }
            if !b.is_empty() {
                let c = self.child(ni, false);
                stack.push((c, b));
            }
        }
    }

    /// Clip `polys` against this solid one polygon at a time using a tail-call
    /// loop and a single reusable stack (zero per-node `Vec<BPoly>` allocs).
    fn clip_polygons_into(
        &self,
        polys: Vec<BPoly>,
        out: &mut Vec<BPoly>,
        clip_stack: &mut Vec<(usize, BPoly)>,
        types_spill: &mut Vec<u8>,
    ) {
        out.clear();
        if polys.is_empty() {
            return;
        }
        for p in polys {
            clip_stack.push((0, p));
            while let Some((mut ni, mut poly)) = clip_stack.pop() {
                loop {
                    let node = &self.nodes[ni];
                    let Some(plane) = node.plane else {
                        out.push(poly);
                        break;
                    };
                    match clip_split_one(&plane, poly, self.eps, types_spill) {
                        ClipSplit::Front(p) => match node.front {
                            Some(c) => {
                                ni = c;
                                poly = p;
                            }
                            None => {
                                out.push(p);
                                break;
                            }
                        },
                        ClipSplit::Back(p) => match node.back {
                            Some(c) => {
                                ni = c;
                                poly = p;
                            }
                            None => break,
                        },
                        ClipSplit::Both(fp, bp) => {
                            if let (Some(b), Some(cb)) = (bp, node.back) {
                                clip_stack.push((cb, b));
                            }
                            match (fp, node.front) {
                                (Some(f), Some(cf)) => {
                                    ni = cf;
                                    poly = f;
                                }
                                (Some(f), None) => {
                                    out.push(f);
                                    break;
                                }
                                (None, _) => break,
                            }
                        }
                    }
                }
            }
        }
    }

    fn clip_to(&mut self, other: &Bsp) {
        let mut types_spill = Vec::new();
        let mut clip_stack = Vec::with_capacity(64);
        let mut out = Vec::new();
        for i in 0..self.nodes.len() {
            if self.nodes[i].polys.is_empty() {
                continue;
            }
            let polys = std::mem::take(&mut self.nodes[i].polys);
            other.clip_polygons_into(polys, &mut out, &mut clip_stack, &mut types_spill);
            std::mem::swap(&mut self.nodes[i].polys, &mut out);
        }
    }

    /// Turn the solid inside out.
    fn invert(&mut self) {
        for n in &mut self.nodes {
            for p in &mut n.polys {
                p.flip();
            }
            if let Some(pl) = &mut n.plane {
                *pl = BPlane { n: [-pl.n[0], -pl.n[1], -pl.n[2]], w: -pl.w };
            }
            std::mem::swap(&mut n.front, &mut n.back);
        }
    }

    fn into_polygons(self) -> Vec<BPoly> {
        let total: usize = self.nodes.iter().map(|n| n.polys.len()).sum();
        let mut out = Vec::with_capacity(total);
        for n in self.nodes {
            out.extend(n.polys);
        }
        out
    }
}

/// Convert a mesh to convex BSP polygons: planar convex faces as they are,
/// anything else as its triangles (triangulating lazily only when needed).
fn mesh_to_polys(m: &Mesh, keep_uv: bool) -> Vec<BPoly> {
    if m.faces.is_empty() {
        return Vec::new();
    }
    let to_d = |p: Vec3| [p.x as f64, p.y as f64, p.z as f64];
    let nv = m.positions.len();
    let eps = 1e-5 * scale_of(m);
    let mut out = Vec::with_capacity(m.faces.len());
    let mut fallback_faces: Vec<usize> = Vec::new();
    let mut pts_buf: Vec<Vec3> = Vec::with_capacity(8);

    for (fi, f) in m.faces.iter().enumerate() {
        let k = f.verts.len();
        if k < 3 || f.verts.iter().any(|&v| v as usize >= nv) {
            continue;
        }
        let has_uv = keep_uv && f.uvs.len() == k;
        pts_buf.clear();
        let mut finite = true;
        for &v in &f.verts {
            let p = m.positions[v as usize];
            if !is_finite_vec3(p) {
                finite = false;
                break;
            }
            pts_buf.push(p);
        }
        if !finite {
            continue;
        }
        if k == 3 {
            let verts = (0..3)
                .map(|c| BVert { p: to_d(pts_buf[c]), uv: if has_uv { f.uvs[c] } else { Vec2::ZERO } })
                .collect();
            out.extend(BPoly::new(verts, f.material, f.smooth));
            continue;
        }
        let n = m.face_normal(fi);
        let p0 = pts_buf[0];
        let planar = pts_buf.iter().all(|&p| (p - p0).dot(n).abs() <= eps);
        let convex = planar
            && (0..k).all(|i| {
                (pts_buf[(i + 1) % k] - pts_buf[i])
                    .cross(pts_buf[(i + 2) % k] - pts_buf[(i + 1) % k])
                    .dot(n)
                    >= -1e-9
            });
        if convex {
            let verts = (0..k)
                .map(|c| BVert { p: to_d(pts_buf[c]), uv: if has_uv { f.uvs[c] } else { Vec2::ZERO } })
                .collect();
            out.extend(BPoly::new(verts, f.material, f.smooth));
        } else {
            fallback_faces.push(fi);
        }
    }

    if !fallback_faces.is_empty() {
        let tris = m.triangulate();
        let mut tri_start = vec![usize::MAX; m.faces.len()];
        for (i, t) in tris.iter().enumerate().rev() {
            tri_start[t.face as usize] = i;
        }
        for fi in fallback_faces {
            let st = tri_start[fi];
            if st == usize::MAX {
                continue;
            }
            let f = &m.faces[fi];
            let has_uv = keep_uv && f.uvs.len() == f.verts.len();
            for t in tris[st..].iter().take_while(|t| t.face == fi as u32) {
                let verts = t
                    .corners
                    .iter()
                    .map(|&c| {
                        let v = f.verts[c as usize];
                        BVert {
                            p: to_d(m.positions[v as usize]),
                            uv: if has_uv { f.uvs[c as usize] } else { Vec2::ZERO },
                        }
                    })
                    .collect();
                out.extend(BPoly::new(verts, f.material, f.smooth));
            }
        }
    }
    out
}

/// Flat open-addressed 3D integer cell -> CSR range `(start, len)` map for T-junction queries.
struct FlatCellGrid {
    keys: Vec<[i64; 3]>,
    ranges: Vec<(u32, u32)>,
    verts: Vec<u32>,
    mask: usize,
}

impl FlatCellGrid {
    #[inline]
    fn hash_cell(c: [i64; 3]) -> usize {
        let h = (c[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (c[1] as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (c[2] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        mix64(h)
    }

    fn build(bverts: &[u32], positions: &[Vec3], inv_cell: f32) -> Self {
        let cap = (bverts.len().saturating_mul(2)).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut keys = vec![[0i64; 3]; cap];
        let mut counts = vec![0u32; cap];
        let mut cell_of = Vec::with_capacity(bverts.len());

        for &v in bverts {
            let p = positions[v as usize];
            if !is_finite_vec3(p) {
                cell_of.push(usize::MAX);
                continue;
            }
            let c = [
                (p.x * inv_cell).floor() as i64,
                (p.y * inv_cell).floor() as i64,
                (p.z * inv_cell).floor() as i64,
            ];
            let mut i = Self::hash_cell(c) & mask;
            loop {
                if counts[i] == 0 {
                    keys[i] = c;
                    counts[i] = 1;
                    cell_of.push(i);
                    break;
                }
                if keys[i] == c {
                    counts[i] += 1;
                    cell_of.push(i);
                    break;
                }
                i = (i + 1) & mask;
            }
        }

        let mut ranges = vec![(0u32, 0u32); cap];
        let mut total = 0u32;
        for i in 0..cap {
            if counts[i] > 0 {
                ranges[i] = (total, counts[i]);
                counts[i] = total; // reuse as write cursor
                total += ranges[i].1;
            }
        }
        let mut verts = vec![0u32; total as usize];
        for (&v, &slot) in bverts.iter().zip(&cell_of) {
            if slot != usize::MAX {
                let dst = counts[slot] as usize;
                verts[dst] = v;
                counts[slot] += 1;
            }
        }
        Self { keys, ranges, verts, mask }
    }

    #[inline]
    fn get(&self, c: [i64; 3]) -> &[u32] {
        let mut i = Self::hash_cell(c) & self.mask;
        loop {
            let (st, len) = self.ranges[i];
            if len == 0 {
                return &[];
            }
            if self.keys[i] == c {
                return &self.verts[st as usize..(st + len) as usize];
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Insert vertices lying on the inside of an unmatched (boundary) edge into
/// that edge, so the polygon soup from the BSP becomes a connected surface.
fn fix_t_junctions(m: &mut Mesh, eps: f32) {
    let eps2 = eps * eps;
    let nv = m.positions.len();
    let mut directed = FlatU64Set::new();
    let mut is_bvert = vec![false; nv];
    let mut bverts: Vec<u32> = Vec::new();
    let mut found: Vec<(f32, u32)> = Vec::new();

    for _ in 0..8 {
        directed.clear();
        for f in &m.faces {
            for (a, b) in f.edges() {
                directed.insert(pack_dir(a, b));
            }
        }
        bverts.clear();
        is_bvert.fill(false);
        let mut total_len = 0.0f32;
        let mut count = 0usize;
        for k in directed.iter() {
            let (a, b) = unpack_edge(k);
            if !directed.contains(pack_dir(b, a)) {
                if !is_bvert[a as usize] {
                    is_bvert[a as usize] = true;
                    bverts.push(a);
                }
                if !is_bvert[b as usize] {
                    is_bvert[b as usize] = true;
                    bverts.push(b);
                }
                total_len += m.positions[a as usize].distance(m.positions[b as usize]);
                count += 1;
            }
        }
        if count == 0 {
            return;
        }
        let cell = (total_len / count as f32).max(eps * 4.0);
        if !cell.is_finite() || cell <= 0.0 {
            return;
        }
        let inv_cell = 1.0 / cell;
        let grid = FlatCellGrid::build(&bverts, &m.positions, inv_cell);
        let key = |p: Vec3| [
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        ];
        let mut changed = false;
        let pos = &m.positions;
        for f in &mut m.faces {
            let k = f.verts.len();
            // Fast check: skip faces with no boundary edges altogether.
            let mut has_boundary = false;
            for c in 0..k {
                let (a, b) = (f.verts[c], f.verts[(c + 1) % k]);
                if !directed.contains(pack_dir(b, a)) {
                    has_boundary = true;
                    break;
                }
            }
            if !has_boundary {
                continue;
            }

            let has_uv = f.uvs.len() == k;
            let mut face_changed = false;
            let mut verts = Vec::new();
            let mut uvs = Vec::new();

            for c in 0..k {
                let nx = (c + 1) % k;
                let (a, b) = (f.verts[c], f.verts[nx]);
                if face_changed {
                    verts.push(a);
                    if has_uv {
                        uvs.push(f.uvs[c]);
                    }
                }
                if directed.contains(pack_dir(b, a)) {
                    continue;
                }
                let (pa, pb) = (pos[a as usize], pos[b as usize]);
                if !is_finite_vec3(pa) || !is_finite_vec3(pb) {
                    continue;
                }
                let ab = pb - pa;
                let l2 = ab.length_squared();
                if l2 <= 0.0 {
                    continue;
                }
                let lo = key(pa.min(pb) - Vec3::splat(eps));
                let hi = key(pa.max(pb) + Vec3::splat(eps));
                let dx = hi[0] as i128 - lo[0] as i128 + 1;
                let dy = hi[1] as i128 - lo[1] as i128 + 1;
                let dz = hi[2] as i128 - lo[2] as i128 + 1;
                let use_grid = dx > 0
                    && dy > 0
                    && dz > 0
                    && (dx as u128)
                        .saturating_mul(dy as u128)
                        .saturating_mul(dz as u128)
                        <= bverts.len() as u128;
                found.clear();
                let inv_l2 = 1.0 / l2;
                let mut test_vert = |v: u32| {
                    if v == a || v == b {
                        return;
                    }
                    let pv = pos[v as usize];
                    let t = (pv - pa).dot(ab) * inv_l2;
                    if t <= 1e-6 || t >= 1.0 - 1e-6 {
                        return;
                    }
                    if (pa + ab * t - pv).length_squared() <= eps2 {
                        found.push((t, v));
                    }
                };
                if use_grid {
                    for x in lo[0]..=hi[0] {
                        for y in lo[1]..=hi[1] {
                            for z in lo[2]..=hi[2] {
                                for &v in grid.get([x, y, z]) {
                                    test_vert(v);
                                }
                            }
                        }
                    }
                } else {
                    for &v in &bverts {
                        test_vert(v);
                    }
                }
                if !found.is_empty() {
                    if !face_changed {
                        face_changed = true;
                        verts.reserve(k + found.len());
                        verts.extend_from_slice(&f.verts[..=c]);
                        if has_uv {
                            uvs.reserve(k + found.len());
                            uvs.extend_from_slice(&f.uvs[..=c]);
                        }
                    }
                    found.sort_by(|x, y| x.0.total_cmp(&y.0));
                    found.dedup_by_key(|x| x.1);
                    for &(t, v) in &found {
                        verts.push(v);
                        if has_uv {
                            uvs.push(f.uvs[c].lerp(f.uvs[nx], t));
                        }
                    }
                    changed = true;
                }
            }
            if face_changed {
                f.verts = verts;
                f.uvs = uvs;
            }
        }
        if !changed {
            return;
        }
    }
}

/// Boolean of two closed meshes with a BSP tree (in f64). The polygon soup
/// the tree produces is welded, its T-junctions are stitched and coplanar
/// fragments are merged back into n-gons, so closed manifold inputs in
/// general position give a closed manifold result. UVs are kept when both
/// inputs have them; materials and smooth flags come from the source faces.
pub fn boolean(a: &Mesh, b: &Mesh, op: BooleanOp) -> Mesh {
    let scale = scale_of(a).max(scale_of(b));
    let eps = 1e-6 * scale as f64;
    let keep_uv = a.has_uvs() && b.has_uvs();
    let mut ta = Bsp::new(mesh_to_polys(a, keep_uv), eps);
    let mut tb = Bsp::new(mesh_to_polys(b, keep_uv), eps);
    match op {
        BooleanOp::Union => {
            ta.clip_to(&tb);
            tb.clip_to(&ta);
            tb.invert();
            tb.clip_to(&ta);
            tb.invert();
            ta.build(tb.into_polygons());
        }
        BooleanOp::Difference => {
            ta.invert();
            ta.clip_to(&tb);
            tb.clip_to(&ta);
            tb.invert();
            tb.clip_to(&ta);
            tb.invert();
            ta.build(tb.into_polygons());
            ta.invert();
        }
        BooleanOp::Intersect => {
            ta.invert();
            tb.clip_to(&ta);
            tb.invert();
            ta.clip_to(&tb);
            tb.clip_to(&ta);
            ta.build(tb.into_polygons());
            ta.invert();
        }
    }
    let polys = ta.into_polygons();
    if polys.is_empty() {
        return Mesh::new();
    }
    let total_verts: usize = polys.iter().map(|p| p.verts.len()).sum();
    let mut out = Mesh::new();
    out.positions.reserve(total_verts);
    out.faces.reserve(polys.len());
    for p in polys {
        let first = out.positions.len() as u32;
        for v in &p.verts {
            out.positions.push(Vec3::new(v.p[0] as f32, v.p[1] as f32, v.p[2] as f32));
        }
        let k = p.verts.len() as u32;
        out.faces.push(Face {
            verts: (first..first + k).collect(),
            uvs: if keep_uv { p.verts.iter().map(|v| v.uv).collect() } else { Vec::new() },
            material: p.material,
            smooth: p.smooth,
        });
    }
    let weld = 1e-5 * scale;
    out.weld(weld);
    fix_t_junctions(&mut out, weld);
    dissolve_coplanar(&mut out, 1e-4);
    out.remove_unused_vertices();
    out
}
