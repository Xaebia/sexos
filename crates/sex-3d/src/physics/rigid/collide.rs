// SPDX-License-Identifier: GPL-3.0-only
//! Narrowphase: contact manifolds between shapes.
//!
//! * Polytope against polytope (boxes, hulls, cylinders and cones, and the
//!   triangles of a passive Mesh shape): the separating axis test over face
//!   normals and edge pairs (pruned on the Gauss map), then face clipping
//!   (Sutherland-Hodgman) for up to four contacts, or the closest points of
//!   the two edges.
//! * Spheres and capsules: analytical closest-segment fast path for
//!   core-vs-core pairs and zero-allocation stack GJK against polytopes,
//!   inflated by the radius, with the capsule's end points as extra
//!   contacts; when the cores overlap the polytope's faces give the axis
//!   (a SAT fallback in place of EPA).
use super::shape::{PolyEdge, PolyFace, Polytope, Shape};
use crate::math::{Aabb, Mat3, Quat, Vec3};
use std::sync::OnceLock;

/// A body's placement.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub pos: Vec3,
    pub rot: Quat,
    pub m: Mat3,
}

impl Pose {
    pub fn new(pos: Vec3, rot: Quat) -> Pose {
        Pose { pos, rot, m: Mat3::from_quat(rot) }
    }
    #[inline]
    pub fn point(&self, p: Vec3) -> Vec3 {
        self.pos + self.m.mul_vec(p)
    }
    #[inline]
    pub fn vector(&self, v: Vec3) -> Vec3 {
        self.m.mul_vec(v)
    }
    #[inline]
    pub fn inv_point(&self, p: Vec3) -> Vec3 {
        self.m.transpose().mul_vec(p - self.pos)
    }
}

#[inline]
fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// One contact: world point, normal from A to B, penetration depth (> 0
/// when overlapping) and a feature id for warm starting.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub p: Vec3,
    pub n: Vec3,
    pub depth: f32,
}

/// A polytope placed in the world.
pub struct WPoly<'a> {
    pub v: Vec<Vec3>,
    pub n: Vec<Vec3>,
    pub d: Vec<f32>,
    pub faces: &'a [PolyFace],
    pub edges: &'a [PolyEdge],
    pub c: Vec3,
    /// A single triangle (its edges have opposite face normals).
    pub flat: bool,
}

/// Pre-extracted oriented bounding box metadata for fast OBB-OBB SAT.
#[derive(Clone, Copy)]
pub(crate) struct Obb {
    pub c: Vec3,
    pub u: [Vec3; 3],
    pub e: [f32; 3],
    /// Face indices `[pos_face, neg_face]` along each axis `u[0..3]`.
    pub faces: [[u8; 2]; 3],
}

impl Obb {
    /// Detect if a placed polytope is an exact rectangular box (8 verts, 6 faces
    /// in 3 mutually orthogonal opposite-normal pairs) and extract its OBB frame.
    pub(crate) fn from_poly(v_len: usize, n: &[Vec3], d: &[f32], edges_len: usize, flat: bool) -> Option<Obb> {
        if flat || v_len != 8 || n.len() != 6 || edges_len != 12 {
            return None;
        }
        let mut used = [false; 6];
        let mut u = [Vec3::ZERO; 3];
        let mut e = [0.0f32; 3];
        let mut c_proj = [0.0f32; 3];
        let mut faces = [[0u8; 2]; 3];
        let mut axis_count = 0usize;
        for i in 0..6 {
            if used[i] {
                continue;
            }
            if axis_count >= 3 {
                return None;
            }
            let ni = n[i];
            if (ni.length_squared() - 1.0).abs() > 1e-3 {
                return None;
            }
            let mut opp = None;
            for j in (i + 1)..6 {
                if !used[j] && (n[j].length_squared() - 1.0).abs() <= 1e-3 && ni.dot(n[j]) < -0.9999 {
                    opp = Some(j);
                    break;
                }
            }
            let j = opp?;
            used[i] = true;
            used[j] = true;
            let half = 0.5 * (d[i] + d[j]);
            if !half.is_finite() || half <= 0.0 {
                return None;
            }
            u[axis_count] = ni;
            e[axis_count] = half;
            c_proj[axis_count] = 0.5 * (d[i] - d[j]);
            faces[axis_count] = [i as u8, j as u8];
            axis_count += 1;
        }
        if axis_count != 3 {
            return None;
        }
        if u[0].dot(u[1]).abs() > 1e-4 || u[0].dot(u[2]).abs() > 1e-4 || u[1].dot(u[2]).abs() > 1e-4 {
            return None;
        }
        if u[0].cross(u[1]).dot(u[2]) < 0.0 {
            u[2] = -u[2];
            c_proj[2] = -c_proj[2];
            faces[2].swap(0, 1);
        }
        let c = u[0] * c_proj[0] + u[1] * c_proj[1] + u[2] * c_proj[2];
        if !finite_vec3(c) {
            return None;
        }
        Some(Obb { c, u, e, faces })
    }
}

/// Zero-allocation borrowed view of a world-space polytope (either a `WPoly`,
/// a slice into a flat solver arena, or a stack-allocated mesh triangle).
#[derive(Clone, Copy)]
pub(crate) struct PolyRef<'a> {
    pub v: &'a [Vec3],
    pub n: &'a [Vec3],
    pub d: &'a [f32],
    pub faces: &'a [PolyFace],
    pub edges: &'a [PolyEdge],
    pub c: Vec3,
    pub flat: bool,
    pub obb: Option<Obb>,
}

impl<'a> WPoly<'a> {
    pub fn new(p: &'a Polytope, pose: &Pose) -> WPoly<'a> {
        let mut v = Vec::with_capacity(p.verts.len());
        for &x in &p.verts {
            v.push(pose.point(x));
        }
        let mut n = Vec::with_capacity(p.faces.len());
        let mut d = Vec::with_capacity(p.faces.len());
        for f in &p.faces {
            let nn = pose.vector(f.normal);
            let dd = f.verts.first().map_or(0.0, |&vi| nn.dot(v[vi]));
            n.push(nn);
            d.push(dd);
        }
        WPoly { v, n, d, faces: &p.faces, edges: &p.edges, c: pose.point(p.center), flat: false }
    }

    pub fn triangle(t: [Vec3; 3]) -> WPoly<'static> {
        let topo = tri_topology();
        let nn = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
        let d0 = nn.dot(t[0]);
        WPoly { v: t.to_vec(), n: vec![nn, -nn], d: vec![d0, -d0], faces: &topo.0, edges: &topo.1, c: (t[0] + t[1] + t[2]) * (1.0 / 3.0), flat: true }
    }

    #[inline]
    pub(crate) fn as_ref(&'a self) -> PolyRef<'a> {
        let obb = Obb::from_poly(self.v.len(), &self.n, &self.d, self.edges.len(), self.flat);
        PolyRef { v: &self.v, n: &self.n, d: &self.d, faces: self.faces, edges: self.edges, c: self.c, flat: self.flat, obb }
    }
}

impl<'a> PolyRef<'a> {
    #[inline]
    fn support(&self, dir: Vec3) -> Vec3 {
        if self.v.is_empty() {
            return Vec3::ZERO;
        }
        let mut best = self.v[0];
        let mut bd = best.dot(dir);
        for &x in &self.v[1..] {
            let t = x.dot(dir);
            if t > bd {
                bd = t;
                best = x;
            }
        }
        best
    }

    #[inline]
    fn min_dot(&self, dir: Vec3) -> f32 {
        if let Some(o) = self.obb {
            return o.c.dot(dir) - (o.u[0].dot(dir).abs() * o.e[0] + o.u[1].dot(dir).abs() * o.e[1] + o.u[2].dot(dir).abs() * o.e[2]);
        }
        if self.v.is_empty() {
            return f32::INFINITY;
        }
        let mut best = self.v[0].dot(dir);
        for &x in &self.v[1..] {
            let t = x.dot(dir);
            if t < best {
                best = t;
            }
        }
        best
    }

    #[inline]
    fn max_dot(&self, dir: Vec3) -> f32 {
        if self.v.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut best = self.v[0].dot(dir);
        for &x in &self.v[1..] {
            let t = x.dot(dir);
            if t > best {
                best = t;
            }
        }
        best
    }

    fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for &x in self.v {
            b.grow(x);
        }
        b
    }
}

fn tri_topology() -> &'static (Vec<PolyFace>, Vec<PolyEdge>) {
    static T: OnceLock<(Vec<PolyFace>, Vec<PolyEdge>)> = OnceLock::new();
    T.get_or_init(|| {
        let faces = vec![PolyFace { verts: vec![0, 1, 2], normal: Vec3::Z, d: 0.0 }, PolyFace { verts: vec![0, 2, 1], normal: -Vec3::Z, d: 0.0 }];
        let edges = vec![PolyEdge { a: 0, b: 1, f0: 0, f1: 1 }, PolyEdge { a: 1, b: 2, f0: 0, f1: 1 }, PolyEdge { a: 0, b: 2, f0: 0, f1: 1 }];
        (faces, edges)
    })
}

#[inline]
fn query_faces(a: PolyRef<'_>, b: PolyRef<'_>, margin: f32) -> (f32, usize) {
    let mut best = (f32::NEG_INFINITY, 0);
    for i in 0..a.n.len() {
        let s = b.min_dot(a.n[i]) - a.d[i];
        if s > margin {
            return (s, i);
        }
        if s > best.0 {
            best = (s, i);
        }
    }
    best
}

#[inline]
fn is_minkowski_face(a: Vec3, b: Vec3, bxa: Vec3, c: Vec3, d: Vec3, dxc: Vec3) -> bool {
    let cba = c.dot(bxa);
    let dba = d.dot(bxa);
    if cba * dba >= 0.0 {
        return false;
    }
    let adc = a.dot(dxc);
    let bdc = b.dot(dxc);
    adc * bdc < 0.0 && cba * bdc > 0.0
}

#[derive(Clone, Copy)]
struct EdgeCache {
    p: Vec3,
    d: Vec3,
    len_sq: f32,
    v1: Vec3,
    v2: Vec3,
    dxc: Vec3,
}

impl EdgeCache {
    const ZERO: EdgeCache = EdgeCache { p: Vec3::ZERO, d: Vec3::ZERO, len_sq: 0.0, v1: Vec3::ZERO, v2: Vec3::ZERO, dxc: Vec3::ZERO };
}

#[inline]
fn build_edge_cache(b: PolyRef<'_>, eb: PolyEdge, exact: bool) -> EdgeCache {
    let p = b.v[eb.a];
    let d = b.v[eb.b] - p;
    let len_sq = d.length_squared();
    if exact {
        EdgeCache { p, d, len_sq, v1: Vec3::ZERO, v2: Vec3::ZERO, dxc: Vec3::ZERO }
    } else {
        let v1 = -b.n[eb.f0];
        let v2 = -b.n[eb.f1];
        EdgeCache { p, d, len_sq, v1, v2, dxc: v2.cross(v1) }
    }
}

/// Best edge-edge axis: (separation, edge of A, edge of B, axis A->B).
fn query_edges(a: PolyRef<'_>, b: PolyRef<'_>, margin: f32) -> (f32, usize, usize, Vec3) {
    let mut best = (f32::NEG_INFINITY, 0, 0, Vec3::Z);
    if a.edges.is_empty() || b.edges.is_empty() {
        return best;
    }
    let exact = a.flat || b.flat;
    const STACK_EDGES: usize = 64;
    let mut stack_b = [EdgeCache::ZERO; STACK_EDGES];
    let mut heap_b = Vec::new();
    let b_cache: &[EdgeCache] = if b.edges.len() <= STACK_EDGES {
        for (i, &eb) in b.edges.iter().enumerate() {
            stack_b[i] = build_edge_cache(b, eb, exact);
        }
        &stack_b[..b.edges.len()]
    } else {
        heap_b.reserve(b.edges.len());
        for &eb in b.edges {
            heap_b.push(build_edge_cache(b, eb, exact));
        }
        &heap_b
    };

    for (ia, ea) in a.edges.iter().enumerate() {
        let pa = a.v[ea.a];
        let da = a.v[ea.b] - pa;
        let da_len_sq = da.length_squared();
        let (u1, u2, bxa) = if exact {
            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
        } else {
            let u1 = a.n[ea.f0];
            let u2 = a.n[ea.f1];
            (u1, u2, u2.cross(u1))
        };
        for (ib, be) in b_cache.iter().enumerate() {
            if !exact && !is_minkowski_face(u1, u2, bxa, be.v1, be.v2, be.dxc) {
                continue;
            }
            let x = da.cross(be.d);
            let l_sq = x.length_squared();
            if l_sq < 2.5e-5 * (da_len_sq * be.len_sq) || l_sq < 1e-24 {
                continue;
            }
            let mut nrm = x / l_sq.sqrt();
            let sep = if exact {
                if nrm.dot(b.c - a.c) < 0.0 {
                    nrm = -nrm;
                }
                b.min_dot(nrm) - a.max_dot(nrm)
            } else {
                if nrm.dot(pa - a.c) < 0.0 {
                    nrm = -nrm;
                }
                nrm.dot(be.p - pa)
            };
            if sep > margin {
                return (sep, ia, ib, nrm);
            }
            if sep > best.0 {
                best = (sep, ia, ib, nrm);
            }
        }
    }
    best
}

fn closest_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t);
    if a <= 1e-12 && e <= 1e-12 {
        return (p1, p2);
    }
    if a <= 1e-12 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let den = a * e - b * b;
            let mut ss = if den > 1e-12 { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.0 };
            let mut tt = (b * ss + f) / e;
            if tt < 0.0 {
                tt = 0.0;
                ss = (-c / a).clamp(0.0, 1.0);
            } else if tt > 1.0 {
                tt = 1.0;
                ss = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = ss;
            t = tt;
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Clip polygon `src` to the half space `n.x <= d`, writing into `dst` (stack).
/// Returns `None` if output would overflow `dst.len()`.
#[inline]
fn clip_stack(src: &[Vec3], n: Vec3, d: f32, dst: &mut [Vec3]) -> Option<usize> {
    let len = src.len();
    if len == 0 {
        return Some(0);
    }
    let mut out_len = 0usize;
    for i in 0..len {
        let a = src[i];
        let b = src[if i + 1 < len { i + 1 } else { 0 }];
        let da = n.dot(a) - d;
        let db = n.dot(b) - d;
        let a_in = da <= 0.0;
        let b_in = db <= 0.0;
        if a_in {
            if out_len >= dst.len() {
                return None;
            }
            dst[out_len] = a;
            out_len += 1;
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-30 { da / denom } else { 0.0 };
            if out_len >= dst.len() {
                return None;
            }
            dst[out_len] = a + (b - a) * t;
            out_len += 1;
        }
    }
    Some(out_len)
}

/// Fallback heap clipper for polygons exceeding the stack buffer.
fn clip_vec(src: &[Vec3], n: Vec3, d: f32, dst: &mut Vec<Vec3>) {
    dst.clear();
    let len = src.len();
    if len == 0 {
        return;
    }
    for i in 0..len {
        let a = src[i];
        let b = src[if i + 1 < len { i + 1 } else { 0 }];
        let da = n.dot(a) - d;
        let db = n.dot(b) - d;
        let a_in = da <= 0.0;
        let b_in = db <= 0.0;
        if a_in {
            dst.push(a);
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-30 { da / denom } else { 0.0 };
            dst.push(a + (b - a) * t);
        }
    }
}

/// Keep at most four contacts: the deepest, then the ones spanning the
/// largest area, writing directly into `out`.
fn reduce_into(c: &[Contact], out: &mut Vec<Contact>) {
    if c.len() <= 4 {
        out.extend_from_slice(c);
        return;
    }
    let mut i0 = 0usize;
    let mut max_depth = c[0].depth;
    for (i, ct) in c.iter().enumerate().skip(1) {
        if ct.depth > max_depth {
            max_depth = ct.depth;
            i0 = i;
        }
    }
    let a = c[i0];
    let mut i1 = if i0 == 0 { 1 } else { 0 };
    let mut max_d2 = -1.0f32;
    for (i, ct) in c.iter().enumerate() {
        if i == i0 {
            continue;
        }
        let d2 = (ct.p - a.p).length_squared();
        if d2 >= max_d2 {
            max_d2 = d2;
            i1 = i;
        }
    }
    let b = c[i1];
    let n = a.n;
    let ab = b.p - a.p;
    let mut i2 = usize::MAX;
    let mut max_area = f32::NEG_INFINITY;
    for (i, ct) in c.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let area = ab.cross(ct.p - a.p).dot(n);
        if area >= max_area || i2 == usize::MAX {
            max_area = area;
            i2 = i;
        }
    }
    let mut i3 = usize::MAX;
    let mut min_area = f32::INFINITY;
    for (i, ct) in c.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let area = ab.cross(ct.p - a.p).dot(n);
        if area < min_area || i3 == usize::MAX {
            min_area = area;
            i3 = i;
        }
    }
    out.push(a);
    out.push(b);
    if i2 != usize::MAX {
        out.push(c[i2]);
    }
    if i3 != usize::MAX {
        out.push(c[i3]);
    }
}

/// Contacts between two placed polytopes (normal from A to B).
pub fn poly_poly(a: &WPoly, b: &WPoly, margin: f32, out: &mut Vec<Contact>) {
    poly_poly_ref(a.as_ref(), b.as_ref(), margin, out);
}

/// Exact Gottschalk OBB-OBB SAT (3+3 face axes + 9 edge-edge axes instead of 6+6+144).
fn obb_obb_sat(oa: Obb, ob: Obb, a: PolyRef<'_>, b: PolyRef<'_>, margin: f32, out: &mut Vec<Contact>) {
    let t = ob.c - oa.c;
    let ta = [t.dot(oa.u[0]), t.dot(oa.u[1]), t.dot(oa.u[2])];
    let mut r = [[0.0f32; 3]; 3];
    let mut ar = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let v = oa.u[i].dot(ob.u[j]);
            r[i][j] = v;
            ar[i][j] = v.abs();
        }
    }

    // 3 face axes of A.
    let mut fa = (f32::NEG_INFINITY, 0usize);
    for i in 0..3 {
        let proj_b = ob.e[0] * ar[i][0] + ob.e[1] * ar[i][1] + ob.e[2] * ar[i][2];
        let sep = ta[i].abs() - (oa.e[i] + proj_b);
        if !sep.is_finite() || sep > margin {
            return;
        }
        let fi = if ta[i] > 0.0 {
            oa.faces[i][0]
        } else if ta[i] < 0.0 {
            oa.faces[i][1]
        } else {
            oa.faces[i][0].min(oa.faces[i][1])
        } as usize;
        if sep > fa.0 || (sep == fa.0 && fi < fa.1) {
            fa = (sep, fi);
        }
    }

    // 3 face axes of B.
    let mut fb = (f32::NEG_INFINITY, 0usize);
    for j in 0..3 {
        let tb_j = t.dot(ob.u[j]);
        let proj_a = oa.e[0] * ar[0][j] + oa.e[1] * ar[1][j] + oa.e[2] * ar[2][j];
        let sep = tb_j.abs() - (ob.e[j] + proj_a);
        if !sep.is_finite() || sep > margin {
            return;
        }
        let fi = if tb_j < 0.0 {
            ob.faces[j][0]
        } else if tb_j > 0.0 {
            ob.faces[j][1]
        } else {
            ob.faces[j][0].min(ob.faces[j][1])
        } as usize;
        if sep > fb.0 || (sep == fb.0 && fi < fb.1) {
            fb = (sep, fi);
        }
    }

    // 9 edge-edge cross axes (A_i x B_j).
    let mut eq = (f32::NEG_INFINITY, 0usize, 0usize, 1.0f32);
    const NEXT: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];
    for i in 0..3 {
        let (i1, i2) = NEXT[i];
        for j in 0..3 {
            let len_sq = 1.0 - r[i][j] * r[i][j];
            if len_sq < 2.5e-5 {
                continue;
            }
            let (j1, j2) = NEXT[j];
            let ra = oa.e[i1] * ar[i2][j] + oa.e[i2] * ar[i1][j];
            let rb = ob.e[j1] * ar[i][j2] + ob.e[j2] * ar[i][j1];
            let dist = (ta[i2] * r[i1][j] - ta[i1] * r[i2][j]).abs();
            let inv_l = 1.0 / len_sq.sqrt();
            let sep = (dist - (ra + rb)) * inv_l;
            if sep > margin || sep.is_nan() {
                return;
            }
            if sep > eq.0 {
                eq = (sep, i, j, inv_l);
            }
        }
    }

    let max_face = fa.0.max(fb.0);
    if eq.0 > 0.9 * max_face + 0.0025 && eq.0 > f32::NEG_INFINITY {
        let (ei, ej, inv_l) = (eq.1, eq.2, eq.3);
        let mut nrm = oa.u[ei].cross(ob.u[ej]) * inv_l;
        if nrm.dot(t) < 0.0 {
            nrm = -nrm;
        }
        let mut ca = oa.c;
        for k in 0..3 {
            if k != ei {
                ca += oa.u[k] * if nrm.dot(oa.u[k]) >= 0.0 { oa.e[k] } else { -oa.e[k] };
            }
        }
        let mut cb = ob.c;
        for k in 0..3 {
            if k != ej {
                cb += ob.u[k] * if nrm.dot(ob.u[k]) <= 0.0 { ob.e[k] } else { -ob.e[k] };
            }
        }
        let ea_v = oa.u[ei] * oa.e[ei];
        let eb_v = ob.u[ej] * ob.e[ej];
        let (c1, c2) = closest_segments(ca - ea_v, ca + ea_v, cb - eb_v, cb + eb_v);
        let p = (c1 + c2) * 0.5;
        if finite_vec3(p) && finite_vec3(nrm) {
            out.push(Contact { p, n: nrm, depth: -eq.0 });
        }
        return;
    }

    let (rf, inc, ri, flip) = if fb.0 > 0.98 * fa.0 + 0.0025 { (b, a, fb.1, true) } else { (a, b, fa.1, false) };
    clip_face_contacts(rf, inc, ri, flip, margin, out);
}

pub(crate) fn poly_poly_ref(a: PolyRef<'_>, b: PolyRef<'_>, margin: f32, out: &mut Vec<Contact>) {
    if a.v.is_empty() || b.v.is_empty() || a.faces.is_empty() || b.faces.is_empty() || !margin.is_finite() {
        return;
    }
    if let (Some(oa), Some(ob)) = (a.obb, b.obb) {
        obb_obb_sat(oa, ob, a, b, margin, out);
        return;
    }
    let fa = query_faces(a, b, margin);
    if !fa.0.is_finite() || fa.0 > margin {
        return;
    }
    let fb = query_faces(b, a, margin);
    if !fb.0.is_finite() || fb.0 > margin {
        return;
    }
    let eq = query_edges(a, b, margin);
    if eq.0 > margin || eq.0.is_nan() {
        return;
    }
    let max_face = fa.0.max(fb.0);
    if eq.0 > 0.9 * max_face + 0.0025 && eq.0 > f32::NEG_INFINITY {
        let ea = a.edges[eq.1];
        let eb = b.edges[eq.2];
        let (c1, c2) = closest_segments(a.v[ea.a], a.v[ea.b], b.v[eb.a], b.v[eb.b]);
        let p = (c1 + c2) * 0.5;
        if finite_vec3(p) && finite_vec3(eq.3) {
            out.push(Contact { p, n: eq.3, depth: -eq.0 });
        }
        return;
    }
    let (rf, inc, ri, flip) = if fb.0 > 0.98 * fa.0 + 0.0025 { (b, a, fb.1, true) } else { (a, b, fa.1, false) };
    clip_face_contacts(rf, inc, ri, flip, margin, out);
}

fn clip_face_contacts(rf: PolyRef<'_>, inc: PolyRef<'_>, ri: usize, flip: bool, margin: f32, out: &mut Vec<Contact>) {
    let n = rf.n[ri];
    if !finite_vec3(n) {
        return;
    }
    let mut ii = 0usize;
    let mut min_dot = inc.n[0].dot(n);
    for (i, &inrm) in inc.n.iter().enumerate().skip(1) {
        let d = inrm.dot(n);
        if d < min_dot {
            min_dot = d;
            ii = i;
        }
    }
    let inc_verts = &inc.faces[ii].verts;
    let rv = &rf.faces[ri].verts;
    if inc_verts.is_empty() || rv.is_empty() {
        return;
    }

    const STACK_POLY: usize = 64;
    let mut buf_a = [Vec3::ZERO; STACK_POLY];
    let mut buf_b = [Vec3::ZERO; STACK_POLY];
    let mut use_heap = inc_verts.len() > STACK_POLY;
    let mut poly_len = 0usize;
    let mut heap_a = Vec::new();
    let mut heap_b = Vec::new();

    if !use_heap {
        poly_len = inc_verts.len();
        for (k, &v) in inc_verts.iter().enumerate() {
            buf_a[k] = inc.v[v];
        }
        for k in 0..rv.len() {
            let p = rf.v[rv[k]];
            let q = rf.v[rv[(k + 1) % rv.len()]];
            let s = (q - p).cross(n);
            let l_sq = s.length_squared();
            if l_sq < 1e-24 {
                continue;
            }
            let s = s / l_sq.sqrt();
            let d = s.dot(p);
            match clip_stack(&buf_a[..poly_len], s, d, &mut buf_b) {
                Some(new_len) => {
                    buf_a[..new_len].copy_from_slice(&buf_b[..new_len]);
                    poly_len = new_len;
                    if poly_len == 0 {
                        break;
                    }
                }
                None => {
                    heap_a.extend_from_slice(&buf_a[..poly_len]);
                    clip_vec(&heap_a, s, d, &mut heap_b);
                    std::mem::swap(&mut heap_a, &mut heap_b);
                    use_heap = true;
                    // Finish remaining clip planes on heap.
                    for kk in (k + 1)..rv.len() {
                        if heap_a.is_empty() {
                            break;
                        }
                        let pp = rf.v[rv[kk]];
                        let qq = rf.v[rv[(kk + 1) % rv.len()]];
                        let ss = (qq - pp).cross(n);
                        let ls = ss.length_squared();
                        if ls < 1e-24 {
                            continue;
                        }
                        let ss = ss / ls.sqrt();
                        clip_vec(&heap_a, ss, ss.dot(pp), &mut heap_b);
                        std::mem::swap(&mut heap_a, &mut heap_b);
                    }
                    break;
                }
            }
        }
    } else {
        heap_a.reserve(inc_verts.len());
        for &v in inc_verts {
            heap_a.push(inc.v[v]);
        }
        for k in 0..rv.len() {
            if heap_a.is_empty() {
                break;
            }
            let p = rf.v[rv[k]];
            let q = rf.v[rv[(k + 1) % rv.len()]];
            let s = (q - p).cross(n);
            let l_sq = s.length_squared();
            if l_sq < 1e-24 {
                continue;
            }
            let s = s / l_sq.sqrt();
            clip_vec(&heap_a, s, s.dot(p), &mut heap_b);
            std::mem::swap(&mut heap_a, &mut heap_b);
        }
    }

    let clipped: &[Vec3] = if use_heap { &heap_a } else { &buf_a[..poly_len] };
    if clipped.is_empty() {
        return;
    }

    let nn = if flip { -n } else { n };
    let rd = rf.d[ri];
    let mut stack_cs = [Contact { p: Vec3::ZERO, n: Vec3::ZERO, depth: 0.0 }; STACK_POLY];
    let mut cs_len = 0usize;
    let mut heap_cs = Vec::new();
    for &x in clipped {
        let sep = n.dot(x) - rd;
        if sep <= margin && sep.is_finite() {
            let ct = Contact { p: x - n * (sep * 0.5), n: nn, depth: -sep };
            if heap_cs.is_empty() && cs_len < STACK_POLY {
                stack_cs[cs_len] = ct;
                cs_len += 1;
            } else {
                if heap_cs.is_empty() {
                    heap_cs.extend_from_slice(&stack_cs[..cs_len]);
                }
                heap_cs.push(ct);
            }
        }
    }
    if !heap_cs.is_empty() {
        reduce_into(&heap_cs, out);
    } else if cs_len > 0 {
        reduce_into(&stack_cs[..cs_len], out);
    }
}

// ---------------------------------------------------------------------------
// GJK (zero-allocation stack simplex)

#[derive(Clone, Copy)]
struct SV {
    w: Vec3,
    a: Vec3,
    b: Vec3,
}

impl SV {
    const ZERO: SV = SV { w: Vec3::ZERO, a: Vec3::ZERO, b: Vec3::ZERO };
}

/// Closest point to the origin on the stack simplex; reduces `s[..*len]` in
/// place and writes barycentric weights to `lambda[..*len]`.
/// Returns `false` when the origin is inside the simplex.
fn simplex_closest_stack(s: &mut [SV; 4], len: &mut usize, lambda: &mut [f32; 4]) -> bool {
    match *len {
        1 => {
            lambda[0] = 1.0;
            true
        }
        2 => {
            let (a, b) = (s[0].w, s[1].w);
            let ab = b - a;
            let t = (-a).dot(ab) / ab.dot(ab).max(1e-30);
            if t <= 0.0 {
                *len = 1;
                lambda[0] = 1.0;
            } else if t >= 1.0 {
                s[0] = s[1];
                *len = 1;
                lambda[0] = 1.0;
            } else {
                lambda[0] = 1.0 - t;
                lambda[1] = t;
            }
            true
        }
        3 => {
            let (bc, keep, klen) = tri_closest_stack(s[0].w, s[1].w, s[2].w);
            let orig = [s[0], s[1], s[2]];
            for i in 0..klen {
                let idx = keep[i];
                s[i] = orig[idx];
                lambda[i] = bc[idx];
            }
            *len = klen;
            true
        }
        _ => {
            let pts = [s[0].w, s[1].w, s[2].w, s[3].w];
            let faces = [[0usize, 1, 2, 3], [0, 3, 1, 2], [0, 2, 3, 1], [1, 3, 2, 0]];
            let mut has_best = false;
            let mut best_dist = f32::INFINITY;
            let mut best_idx = [0usize; 3];
            let mut best_w = [0.0f32; 3];
            let mut best_len = 0usize;
            let mut inside = true;
            for f in faces {
                let (a, b, c, d) = (pts[f[0]], pts[f[1]], pts[f[2]], pts[f[3]]);
                let n = (b - a).cross(c - a);
                let so = n.dot(-a);
                let sd = n.dot(d - a);
                if so * sd < 0.0 {
                    inside = false;
                    let (bc, keep, klen) = tri_closest_stack(a, b, c);
                    let p = a * bc[0] + b * bc[1] + c * bc[2];
                    let dist = p.length_squared();
                    if !has_best || dist < best_dist {
                        has_best = true;
                        best_dist = dist;
                        best_len = klen;
                        let fidx = [f[0], f[1], f[2]];
                        for i in 0..klen {
                            best_idx[i] = fidx[keep[i]];
                            best_w[i] = bc[keep[i]];
                        }
                    }
                }
            }
            if inside || !has_best {
                return false;
            }
            let orig = *s;
            for i in 0..best_len {
                s[i] = orig[best_idx[i]];
                lambda[i] = best_w[i];
            }
            *len = best_len;
            true
        }
    }
}

/// Barycentric coordinates of the point of triangle `abc` closest to the
/// origin (Ericson), and the kept vertex indices + count (stack only).
#[inline]
fn tri_closest_stack(a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], [usize; 3], usize) {
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], [0, 0, 0], 1);
    }
    let bp = -b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], [1, 0, 0], 1);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let den = d1 - d3;
        let v = if den > 1e-30 { d1 / den } else { 0.0 };
        return ([1.0 - v, v, 0.0], [0, 1, 0], 2);
    }
    let cp = -c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], [2, 0, 0], 1);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let den = d2 - d6;
        let w = if den > 1e-30 { d2 / den } else { 0.0 };
        return ([1.0 - w, 0.0, w], [0, 2, 0], 2);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        let w = if den > 1e-30 { (d4 - d3) / den } else { 0.0 };
        return ([0.0, 1.0 - w, w], [1, 2, 0], 2);
    }
    let sum = va + vb + vc;
    if sum <= 1e-30 {
        return ([1.0, 0.0, 0.0], [0, 0, 0], 1);
    }
    let den = 1.0 / sum;
    let v = vb * den;
    let w = vc * den;
    ([1.0 - v - w, v, w], [0, 1, 2], 3)
}

#[inline]
fn gjk_inline<FA, FB>(sa: FA, sb: FB, guess: Vec3) -> Option<(Vec3, Vec3)>
where
    FA: Fn(Vec3) -> Vec3,
    FB: Fn(Vec3) -> Vec3,
{
    let d0 = if guess.length_squared() > 1e-12 && finite_vec3(guess) { guess } else { Vec3::X };
    let a0 = sa(-d0);
    let b0 = sb(d0);
    let w0 = a0 - b0;
    if !finite_vec3(w0) {
        return None;
    }
    let mut s = [SV::ZERO; 4];
    s[0] = SV { w: w0, a: a0, b: b0 };
    let mut slen = 1usize;
    let mut lambda = [1.0f32, 0.0, 0.0, 0.0];
    let mut v = w0;
    for _ in 0..64 {
        let vv = v.length_squared();
        if !vv.is_finite() || vv < 1e-14 {
            return None;
        }
        let a = sa(-v);
        let b = sb(v);
        let w = a - b;
        if vv - v.dot(w) <= 1e-6 * vv.max(1e-6) {
            break;
        }
        let mut dup = false;
        for i in 0..slen {
            if (s[i].w - w).length_squared() < 1e-14 {
                dup = true;
                break;
            }
        }
        if dup {
            break;
        }
        s[slen] = SV { w, a, b };
        slen += 1;
        if !simplex_closest_stack(&mut s, &mut slen, &mut lambda) {
            return None;
        }
        v = Vec3::ZERO;
        for i in 0..slen {
            v += s[i].w * lambda[i];
        }
        if slen == 4 {
            return None;
        }
    }
    let mut pa = Vec3::ZERO;
    let mut pb = Vec3::ZERO;
    for i in 0..slen {
        pa += s[i].a * lambda[i];
        pb += s[i].b * lambda[i];
    }
    Some((pa, pb))
}

/// Closest points between two convex sets given by support functions;
/// `None` when they overlap.
pub fn gjk(sa: &dyn Fn(Vec3) -> Vec3, sb: &dyn Fn(Vec3) -> Vec3, guess: Vec3) -> Option<(Vec3, Vec3)> {
    gjk_inline(|d| sa(d), |d| sb(d), guess)
}

// ---------------------------------------------------------------------------
// Rounded shapes

/// The core of a rounded shape: segment end points (equal for a sphere)
/// and radius.
#[inline]
fn core(shape: &Shape, pose: &Pose) -> Option<(Vec3, Vec3, f32)> {
    match *shape {
        Shape::Sphere(r) => Some((pose.pos, pose.pos, r)),
        Shape::Capsule(r, h) => {
            let hz = pose.m.cols[2] * h;
            Some((pose.pos - hz, pose.pos + hz, r))
        }
        _ => None,
    }
}

#[inline]
fn seg_support_pt(p: Vec3, q: Vec3, d: Vec3) -> Vec3 {
    if q.dot(d) > p.dot(d) { q } else { p }
}

enum Other<'a> {
    Poly(PolyRef<'a>),
    Core(Vec3, Vec3, f32),
}

/// Contacts of a rounded shape (core `p..q`, radius `r`) against `other`,
/// normal from the rounded shape to the other.
fn rounded(p: Vec3, q: Vec3, r: f32, other: &Other<'_>, margin: f32, out: &mut Vec<Contact>) {
    if !finite_vec3(p) || !finite_vec3(q) || !r.is_finite() || r < 0.0 || !margin.is_finite() {
        return;
    }
    let mut pts = [(p, q); 3];
    let pts_len = if (p - q).length_squared() > 1e-12 {
        pts[1] = (p, p);
        pts[2] = (q, q);
        3
    } else {
        1
    };
    let mut found = [Contact { p: Vec3::ZERO, n: Vec3::ZERO, depth: 0.0 }; 3];
    let mut found_len = 0usize;
    let dedup_sq = (0.01 * (r + 0.01)) * (0.01 * (r + 0.01));

    match *other {
        Other::Core(x, y, ro) => {
            if !finite_vec3(x) || !finite_vec3(y) || !ro.is_finite() || ro < 0.0 {
                return;
            }
            let max_d = r + ro + margin;
            let max_d_sq = if max_d > 0.0 { max_d * max_d } else { 0.0 };
            let mut skip_p = false;
            let mut skip_q = false;
            for k in 0..pts_len {
                if (k == 1 && skip_p) || (k == 2 && skip_q) {
                    continue;
                }
                let (a, b) = pts[k];
                let (pa, pb) = closest_segments(a, b, x, y);
                let diff = pb - pa;
                let d_sq = diff.length_squared();
                if d_sq < 1e-14 {
                    if k == 0 {
                        found[found_len] = Contact { p: a, n: Vec3::Z, depth: r + ro };
                        found_len += 1;
                        break;
                    }
                    continue;
                }
                if d_sq >= max_d_sq {
                    if k == 0 {
                        break;
                    }
                    continue;
                }
                if d_sq > 1e-18 {
                    if k == 0 && pts_len == 3 {
                        if (pa - p).length_squared() < 1e-10 {
                            skip_p = true;
                        } else if (pa - q).length_squared() < 1e-10 {
                            skip_q = true;
                        }
                    }
                    let d = d_sq.sqrt();
                    let n = diff / d;
                    let depth = r + ro - d;
                    let c = Contact { p: (pa + n * r + pb - n * ro) * 0.5, n, depth };
                    if found[..found_len].iter().all(|f| (f.p - c.p).length_squared() > dedup_sq) {
                        found[found_len] = c;
                        found_len += 1;
                    }
                }
            }
        }
        Other::Poly(w) => {
            if w.v.is_empty() || w.n.is_empty() {
                return;
            }
            let max_d = r + margin;
            let max_d_sq = if max_d > 0.0 { max_d * max_d } else { 0.0 };
            let mut skip_p = false;
            let mut skip_q = false;
            for k in 0..pts_len {
                if (k == 1 && skip_p) || (k == 2 && skip_q) {
                    continue;
                }
                let (a, b) = pts[k];
                let guess = (a + b) * 0.5 - w.c;
                match gjk_inline(|d| seg_support_pt(a, b, d), |d| w.support(d), guess) {
                    Some((pa, pb)) => {
                        let diff = pb - pa;
                        let d_sq = diff.length_squared();
                        if d_sq >= max_d_sq {
                            if k == 0 {
                                break;
                            }
                            continue;
                        }
                        if d_sq > 1e-18 {
                            if k == 0 && pts_len == 3 {
                                if (pa - p).length_squared() < 1e-10 {
                                    skip_p = true;
                                } else if (pa - q).length_squared() < 1e-10 {
                                    skip_q = true;
                                }
                            }
                            let d = d_sq.sqrt();
                            let n = diff / d;
                            let depth = r - d;
                            let c = Contact { p: (pa + n * r + pb) * 0.5, n, depth };
                            if found[..found_len].iter().all(|f| (f.p - c.p).length_squared() > dedup_sq) {
                                found[found_len] = c;
                                found_len += 1;
                            }
                        }
                    }
                    None if k == 0 => {
                        let mut best = (f32::NEG_INFINITY, 0usize);
                        for i in 0..w.n.len() {
                            let wn = w.n[i];
                            let s = wn.dot(seg_support_pt(a, b, -wn)) - w.d[i];
                            if s > best.0 {
                                best = (s, i);
                            }
                        }
                        if best.0.is_finite() {
                            let wn = w.n[best.1];
                            let deep = seg_support_pt(a, b, -wn);
                            found[found_len] = Contact { p: deep, n: -wn, depth: r - best.0 };
                            found_len += 1;
                        }
                        break;
                    }
                    None => {}
                }
            }
        }
    }
    out.extend_from_slice(&found[..found_len]);
}

/// Contacts between shape `a` at `pa` and shape `b` at `pb`, normal from A to
/// B. `wa` / `wb`: the placed polytopes, when the shapes are polytopes.
pub fn collide(a: &Shape, pa: &Pose, wa: Option<&WPoly>, b: &Shape, pb: &Pose, wb: Option<&WPoly>, margin: f32, out: &mut Vec<Contact>) {
    let mut tri_scratch = Vec::new();
    collide_ref(a, pa, wa.map(WPoly::as_ref), b, pb, wb.map(WPoly::as_ref), margin, out, &mut tri_scratch);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collide_ref(
    a: &Shape,
    pa: &Pose,
    wa: Option<PolyRef<'_>>,
    b: &Shape,
    pb: &Pose,
    wb: Option<PolyRef<'_>>,
    margin: f32,
    out: &mut Vec<Contact>,
    tri_scratch: &mut Vec<usize>,
) {
    match (a, b) {
        (Shape::Mesh(_), Shape::Mesh(_)) => {}
        (Shape::Mesh(m), _) => {
            // collide_mesh emits normals from the mesh (A) to the other shape (B).
            collide_mesh(m, pa, b, pb, wb, margin, out, tri_scratch);
        }
        (_, Shape::Mesh(m)) => {
            let start = out.len();
            collide_mesh(m, pb, a, pa, wa, margin, out, tri_scratch);
            for c in &mut out[start..] {
                c.n = -c.n;
            }
        }
        _ => {
            if let Some((p, q, r)) = core(a, pa) {
                let other = match core(b, pb) {
                    Some((x, y, rr)) => Other::Core(x, y, rr),
                    None => match wb {
                        Some(w) => Other::Poly(w),
                        None => return,
                    },
                };
                rounded(p, q, r, &other, margin, out);
            } else if let Some((p, q, r)) = core(b, pb) {
                let Some(w) = wa else { return };
                let start = out.len();
                rounded(p, q, r, &Other::Poly(w), margin, out);
                for c in &mut out[start..] {
                    c.n = -c.n;
                }
            } else if let (Some(x), Some(y)) = (wa, wb) {
                poly_poly_ref(x, y, margin, out);
            }
        }
    }
}

/// Transform a world-space AABB into local space via Arvo's method.
#[inline]
fn inv_aabb(pm: &Pose, wb: Aabb) -> Aabb {
    let c = wb.center();
    let e = wb.size() * 0.5;
    let lc = pm.inv_point(c);
    let mt = pm.m.transpose();
    let le = mt.cols[0].abs() * e.x + mt.cols[1].abs() * e.y + mt.cols[2].abs() * e.z;
    Aabb { min: lc - le, max: lc + le }
}

/// Contacts of shape `o` against the triangles of a static mesh, normal
/// from the mesh to `o`.
#[allow(clippy::too_many_arguments)]
fn collide_mesh(
    m: &super::shape::TriMesh,
    pm: &Pose,
    o: &Shape,
    po: &Pose,
    wo: Option<PolyRef<'_>>,
    margin: f32,
    out: &mut Vec<Contact>,
    tri_scratch: &mut Vec<usize>,
) {
    if !margin.is_finite() {
        return;
    }
    let wb = match wo {
        Some(w) => w.bounds(),
        None => {
            let lb = o.local_bounds();
            if lb.is_empty() {
                return;
            }
            let c = lb.center();
            let e = lb.size() * 0.5;
            let wc = po.point(c);
            let we = po.m.cols[0].abs() * e.x + po.m.cols[1].abs() * e.y + po.m.cols[2].abs() * e.z;
            Aabb { min: wc - we, max: wc + we }
        }
    };
    if wb.is_empty() {
        return;
    }
    let mut lb = inv_aabb(pm, wb);
    lb.min = lb.min - Vec3::splat(margin);
    lb.max = lb.max + Vec3::splat(margin);
    tri_scratch.clear();
    m.query(&lb, tri_scratch);
    if tri_scratch.is_empty() {
        return;
    }

    let topo = tri_topology();
    let rounded_core = core(o, po);
    let mut all = Vec::with_capacity(tri_scratch.len().min(32) * 2);
    for &t in tri_scratch.iter() {
        let raw = m.tri(t);
        let w = [pm.point(raw[0]), pm.point(raw[1]), pm.point(raw[2])];
        let cross = (w[1] - w[0]).cross(w[2] - w[0]);
        let area_sq = cross.length_squared();
        if area_sq < 1e-16 || !area_sq.is_finite() {
            continue;
        }
        let nn = cross / area_sq.sqrt();
        let d0 = nn.dot(w[0]);
        let n_arr = [nn, -nn];
        let d_arr = [d0, -d0];
        let tp = PolyRef {
            v: &w,
            n: &n_arr,
            d: &d_arr,
            faces: &topo.0,
            edges: &topo.1,
            c: (w[0] + w[1] + w[2]) * (1.0 / 3.0),
            flat: true,
            obb: None,
        };
        if let Some((p, q, r)) = rounded_core {
            let start = all.len();
            rounded(p, q, r, &Other::Poly(tp), margin, &mut all);
            for c in &mut all[start..] {
                c.n = -c.n;
            }
        } else if let Some(wo) = wo {
            poly_poly_ref(tp, wo, margin, &mut all);
        }
    }
    // Several triangles: keep a manifold of at most eight points.
    if all.len() > 8 {
        all.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        let start = out.len();
        for c in all {
            if out[start..].iter().all(|k| (k.p - c.p).length_squared() > 1e-6) {
                out.push(c);
                if out.len() - start == 8 {
                    break;
                }
            }
        }
    } else {
        out.extend_from_slice(&all);
    }
}
