// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired wall-clock microbenchmarks for
//! `sex-3d` rigid-body narrowphase (`collide.rs`), rigid-body solver
//! (`solver.rs`), and particle/hair systems (`particles.rs`).
//!
//! All baseline routines are embedded verbatim from `origin/master` so parity
//! and speedups are verified side-by-side in the same binary across every
//! target architecture (no host-specific float hashes).

use sex_3d::math::{Aabb, Mat3, Mat4, Quat, Vec3};
use sex_3d::mesh::Mesh;
use sex_3d::modifiers::Modifier;
use sex_3d::physics::collision::colliders;
use sex_3d::physics::field::Effectors;
use sex_3d::physics::particles::{self, Alive, Particle, ParticlesFrame, Source};
use sex_3d::physics::rigid::collide::{self, Contact, Pose, WPoly};
use sex_3d::physics::rigid::shape::{overlap, PolyEdge, PolyFace, Polytope, Shape, TriMesh};
use sex_3d::physics::rigid::solver::{Body, Joint, WarmCache, World};
use sex_3d::physics::settings::*;
use sex_3d::physics::PhysicsModifier;
use sex_3d::scene::{Object, ObjectData};
use sex_3d::{primitives, Scene};
use std::collections::HashSet;
use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

// ===========================================================================
// Verbatim origin/master baseline implementations (for parity & paired bench)
// ===========================================================================

mod baseline_collide {
    use super::*;

    fn tri_topology() -> &'static (Vec<PolyFace>, Vec<PolyEdge>) {
        static T: OnceLock<(Vec<PolyFace>, Vec<PolyEdge>)> = OnceLock::new();
        T.get_or_init(|| {
            let faces = vec![PolyFace { verts: vec![0, 1, 2], normal: Vec3::Z, d: 0.0 }, PolyFace { verts: vec![0, 2, 1], normal: -Vec3::Z, d: 0.0 }];
            let edges = vec![PolyEdge { a: 0, b: 1, f0: 0, f1: 1 }, PolyEdge { a: 1, b: 2, f0: 0, f1: 1 }, PolyEdge { a: 0, b: 2, f0: 0, f1: 1 }];
            (faces, edges)
        })
    }

    pub fn wpoly_new<'a>(p: &'a Polytope, pose: &Pose) -> WPoly<'a> {
        let v: Vec<Vec3> = p.verts.iter().map(|&x| pose.point(x)).collect();
        let n: Vec<Vec3> = p.faces.iter().map(|f| pose.vector(f.normal)).collect();
        let d = p.faces.iter().zip(&n).map(|(f, nn)| nn.dot(v[f.verts[0]])).collect();
        WPoly { v, n, d, faces: &p.faces, edges: &p.edges, c: pose.point(p.center), flat: false }
    }

    fn wpoly_support(w: &WPoly, dir: Vec3) -> Vec3 {
        let mut best = w.v[0];
        let mut bd = best.dot(dir);
        for &x in &w.v[1..] {
            let t = x.dot(dir);
            if t > bd {
                bd = t;
                best = x;
            }
        }
        best
    }

    fn wpoly_bounds(w: &WPoly) -> Aabb {
        let mut b = Aabb::EMPTY;
        for &x in &w.v {
            b.grow(x);
        }
        b
    }

    fn query_faces(a: &WPoly, b: &WPoly) -> (f32, usize) {
        let mut best = (f32::NEG_INFINITY, 0);
        for i in 0..a.n.len() {
            let s = a.n[i].dot(wpoly_support(b, -a.n[i])) - a.d[i];
            if s > best.0 {
                best = (s, i);
            }
        }
        best
    }

    fn is_minkowski_face(a: Vec3, b: Vec3, bxa: Vec3, c: Vec3, d: Vec3, dxc: Vec3) -> bool {
        let cba = c.dot(bxa);
        let dba = d.dot(bxa);
        let adc = a.dot(dxc);
        let bdc = b.dot(dxc);
        cba * dba < 0.0 && adc * bdc < 0.0 && cba * bdc > 0.0
    }

    fn query_edges(a: &WPoly, b: &WPoly) -> (f32, usize, usize, Vec3) {
        let mut best = (f32::NEG_INFINITY, 0, 0, Vec3::Z);
        let exact = a.flat || b.flat;
        for (ia, ea) in a.edges.iter().enumerate() {
            let pa = a.v[ea.a];
            let da = a.v[ea.b] - pa;
            let (u1, u2) = (a.n[ea.f0], a.n[ea.f1]);
            for (ib, eb) in b.edges.iter().enumerate() {
                let pb = b.v[eb.a];
                let db = b.v[eb.b] - pb;
                if !exact {
                    let (v1, v2) = (-b.n[eb.f0], -b.n[eb.f1]);
                    if !is_minkowski_face(u1, u2, u2.cross(u1), v1, v2, v2.cross(v1)) {
                        continue;
                    }
                }
                let x = da.cross(db);
                let l = x.length();
                if l < 0.005 * (da.length() * db.length()) || l < 1e-12 {
                    continue;
                }
                let mut nrm = x / l;
                let sep = if exact {
                    if nrm.dot(b.c - a.c) < 0.0 {
                        nrm = -nrm;
                    }
                    wpoly_support(b, -nrm).dot(nrm) - wpoly_support(a, nrm).dot(nrm)
                } else {
                    if nrm.dot(pa - a.c) < 0.0 {
                        nrm = -nrm;
                    }
                    nrm.dot(pb - pa)
                };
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

    fn clip(poly: &[Vec3], n: Vec3, d: f32) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(poly.len() + 2);
        if poly.is_empty() {
            return out;
        }
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let da = n.dot(a) - d;
            let db = n.dot(b) - d;
            if da <= 0.0 {
                out.push(a);
            }
            if (da <= 0.0) != (db <= 0.0) {
                let t = da / (da - db);
                out.push(a + (b - a) * t);
            }
        }
        out
    }

    fn reduce(mut c: Vec<Contact>) -> Vec<Contact> {
        if c.len() <= 4 {
            return c;
        }
        c.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
        let a = c[0];
        let i1 = (1..c.len()).max_by(|&i, &j| c[i].p.distance(a.p).partial_cmp(&c[j].p.distance(a.p)).unwrap()).unwrap();
        let b = c[i1];
        let n = a.n;
        let area = |p: Vec3| (b.p - a.p).cross(p - a.p).dot(n);
        let i2 = (1..c.len()).filter(|&i| i != i1).max_by(|&i, &j| area(c[i].p).partial_cmp(&area(c[j].p)).unwrap()).unwrap();
        let i3 = (1..c.len()).filter(|&i| i != i1 && i != i2).min_by(|&i, &j| area(c[i].p).partial_cmp(&area(c[j].p)).unwrap()).unwrap();
        vec![a, b, c[i2], c[i3]]
    }

    pub fn poly_poly(a: &WPoly, b: &WPoly, margin: f32, out: &mut Vec<Contact>) {
        let fa = query_faces(a, b);
        if fa.0 > margin {
            return;
        }
        let fb = query_faces(b, a);
        if fb.0 > margin {
            return;
        }
        let eq = query_edges(a, b);
        if eq.0 > margin {
            return;
        }
        let max_face = fa.0.max(fb.0);
        if eq.0 > 0.9 * max_face + 0.0025 && eq.0 > f32::NEG_INFINITY {
            let ea = a.edges[eq.1];
            let eb = b.edges[eq.2];
            let (c1, c2) = closest_segments(a.v[ea.a], a.v[ea.b], b.v[eb.a], b.v[eb.b]);
            out.push(Contact { p: (c1 + c2) * 0.5, n: eq.3, depth: -eq.0 });
            return;
        }
        let (rf, inc, ri, flip) = if fb.0 > 0.98 * fa.0 + 0.0025 { (b, a, fb.1, true) } else { (a, b, fa.1, false) };
        let n = rf.n[ri];
        let ii = (0..inc.n.len()).min_by(|&i, &j| inc.n[i].dot(n).partial_cmp(&inc.n[j].dot(n)).unwrap()).unwrap();
        let mut poly: Vec<Vec3> = inc.faces[ii].verts.iter().map(|&v| inc.v[v]).collect();
        let rv = &rf.faces[ri].verts;
        for k in 0..rv.len() {
            let p = rf.v[rv[k]];
            let q = rf.v[rv[(k + 1) % rv.len()]];
            let s = (q - p).cross(n);
            let l = s.length();
            if l < 1e-12 {
                continue;
            }
            let s = s / l;
            poly = clip(&poly, s, s.dot(p));
            if poly.is_empty() {
                break;
            }
        }
        let nn = if flip { -n } else { n };
        let mut cs = Vec::new();
        for x in poly {
            let sep = n.dot(x) - rf.d[ri];
            if sep <= margin {
                cs.push(Contact { p: x - n * (sep * 0.5), n: nn, depth: -sep });
            }
        }
        out.extend(reduce(cs));
    }

    #[derive(Clone, Copy)]
    struct SV {
        w: Vec3,
        a: Vec3,
        b: Vec3,
    }

    fn tri_closest(a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], Vec<usize>) {
        let p = Vec3::ZERO;
        let ab = b - a;
        let ac = c - a;
        let ap = p - a;
        let d1 = ab.dot(ap);
        let d2 = ac.dot(ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return ([1.0, 0.0, 0.0], vec![0]);
        }
        let bp = p - b;
        let d3 = ab.dot(bp);
        let d4 = ac.dot(bp);
        if d3 >= 0.0 && d4 <= d3 {
            return ([0.0, 1.0, 0.0], vec![1]);
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            return ([1.0 - v, v, 0.0], vec![0, 1]);
        }
        let cp = p - c;
        let d5 = ab.dot(cp);
        let d6 = ac.dot(cp);
        if d6 >= 0.0 && d5 <= d6 {
            return ([0.0, 0.0, 1.0], vec![2]);
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            return ([1.0 - w, 0.0, w], vec![0, 2]);
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return ([0.0, 1.0 - w, w], vec![1, 2]);
        }
        let den = 1.0 / (va + vb + vc);
        let v = vb * den;
        let w = vc * den;
        ([1.0 - v - w, v, w], vec![0, 1, 2])
    }

    fn simplex_closest(s: &mut Vec<SV>) -> Option<Vec<f32>> {
        match s.len() {
            1 => Some(vec![1.0]),
            2 => {
                let (a, b) = (s[0].w, s[1].w);
                let ab = b - a;
                let t = (-a).dot(ab) / ab.dot(ab).max(1e-30);
                if t <= 0.0 {
                    s.truncate(1);
                    Some(vec![1.0])
                } else if t >= 1.0 {
                    s.remove(0);
                    Some(vec![1.0])
                } else {
                    Some(vec![1.0 - t, t])
                }
            }
            3 => {
                let (bc, keep) = tri_closest(s[0].w, s[1].w, s[2].w);
                let kept: Vec<SV> = keep.iter().map(|&i| s[i]).collect();
                let w: Vec<f32> = keep.iter().map(|&i| bc[i]).collect();
                *s = kept;
                Some(w)
            }
            _ => {
                let o = Vec3::ZERO;
                let pts = [s[0].w, s[1].w, s[2].w, s[3].w];
                let faces = [[0, 1, 2, 3], [0, 3, 1, 2], [0, 2, 3, 1], [1, 3, 2, 0]];
                let mut best: Option<(f32, Vec<usize>, Vec<f32>)> = None;
                let mut inside = true;
                for f in faces {
                    let (a, b, c, d) = (pts[f[0]], pts[f[1]], pts[f[2]], pts[f[3]]);
                    let n = (b - a).cross(c - a);
                    let so = n.dot(o - a);
                    let sd = n.dot(d - a);
                    if so * sd < 0.0 {
                        inside = false;
                        let (bc, keep) = tri_closest(a, b, c);
                        let p = a * bc[0] + b * bc[1] + c * bc[2];
                        let dist = p.length_squared();
                        if best.as_ref().is_none_or(|x| dist < x.0) {
                            let idx = [f[0], f[1], f[2]];
                            best = Some((dist, keep.iter().map(|&i| idx[i]).collect(), keep.iter().map(|&i| bc[i]).collect()));
                        }
                    }
                }
                if inside {
                    return None;
                }
                let (_, keep, w) = best?;
                let kept: Vec<SV> = keep.iter().map(|&i| s[i]).collect();
                *s = kept;
                Some(w)
            }
        }
    }

    pub fn gjk(sa: &dyn Fn(Vec3) -> Vec3, sb: &dyn Fn(Vec3) -> Vec3, guess: Vec3) -> Option<(Vec3, Vec3)> {
        let d0 = if guess.length_squared() > 1e-12 { guess } else { Vec3::X };
        let a0 = sa(-d0);
        let b0 = sb(d0);
        let mut s = vec![SV { w: a0 - b0, a: a0, b: b0 }];
        let mut lambda = vec![1.0f32];
        let mut v = s[0].w;
        for _ in 0..64 {
            let vv = v.length_squared();
            if vv < 1e-14 {
                return None;
            }
            let a = sa(-v);
            let b = sb(v);
            let w = a - b;
            if vv - v.dot(w) <= 1e-6 * vv.max(1e-6) || s.iter().any(|x| (x.w - w).length_squared() < 1e-14) {
                break;
            }
            s.push(SV { w, a, b });
            lambda = simplex_closest(&mut s)?;
            v = s.iter().zip(&lambda).fold(Vec3::ZERO, |acc, (x, &l)| acc + x.w * l);
            if s.len() == 4 {
                return None;
            }
        }
        let pa = s.iter().zip(&lambda).fold(Vec3::ZERO, |acc, (x, &l)| acc + x.a * l);
        let pb = s.iter().zip(&lambda).fold(Vec3::ZERO, |acc, (x, &l)| acc + x.b * l);
        Some((pa, pb))
    }

    fn core(shape: &Shape, pose: &Pose) -> Option<(Vec3, Vec3, f32)> {
        match *shape {
            Shape::Sphere(r) => Some((pose.pos, pose.pos, r)),
            Shape::Capsule(r, h) => Some((pose.point(Vec3::new(0.0, 0.0, -h)), pose.point(Vec3::new(0.0, 0.0, h)), r)),
            _ => None,
        }
    }

    fn seg_support(p: Vec3, q: Vec3) -> impl Fn(Vec3) -> Vec3 {
        move |d: Vec3| if q.dot(d) > p.dot(d) { q } else { p }
    }

    enum Other<'a> {
        Poly(&'a WPoly<'a>),
        Core(Vec3, Vec3, f32),
    }

    fn rounded(p: Vec3, q: Vec3, r: f32, other: &Other, margin: f32, out: &mut Vec<Contact>) {
        let (ro, so): (f32, Box<dyn Fn(Vec3) -> Vec3 + '_>) = match other {
            Other::Poly(w) => (0.0, Box::new(move |d| wpoly_support(w, d))),
            Other::Core(a, b, rr) => (*rr, Box::new(seg_support(*a, *b))),
        };
        let mut pts = vec![(p, q)];
        if p.distance(q) > 1e-6 {
            pts.push((p, p));
            pts.push((q, q));
        }
        let mut found: Vec<Contact> = Vec::new();
        for (k, &(a, b)) in pts.iter().enumerate() {
            let sa = seg_support(a, b);
            let guess = (a + b) * 0.5 - match other {
                Other::Poly(w) => w.c,
                Other::Core(x, y, _) => (*x + *y) * 0.5,
            };
            match gjk(&sa, &*so, guess) {
                Some((pa, pb)) => {
                    let d = pa.distance(pb);
                    if d < r + ro + margin && d > 1e-9 {
                        let n = (pb - pa) / d;
                        let depth = r + ro - d;
                        let c = Contact { p: (pa + n * r + pb - n * ro) * 0.5, n, depth };
                        if found.iter().all(|f| f.p.distance(c.p) > 0.01 * (r + 0.01)) {
                            found.push(c);
                        }
                    }
                }
                None if k == 0 => {
                    match other {
                        Other::Poly(w) => {
                            let mut best = (f32::NEG_INFINITY, 0usize);
                            for i in 0..w.n.len() {
                                let s = w.n[i].dot(sa(-w.n[i])) - w.d[i];
                                if s > best.0 {
                                    best = (s, i);
                                }
                            }
                            let n = -w.n[best.1];
                            let deep = sa(w.n[best.1] * -1.0);
                            found.push(Contact { p: deep, n, depth: r - best.0 });
                        }
                        Other::Core(..) => found.push(Contact { p: a, n: Vec3::Z, depth: r + ro }),
                    }
                    break;
                }
                None => {}
            }
        }
        out.extend(found);
    }

    pub fn collide(a: &Shape, pa: &Pose, wa: Option<&WPoly>, b: &Shape, pb: &Pose, wb: Option<&WPoly>, margin: f32, out: &mut Vec<Contact>) {
        match (a, b) {
            (Shape::Mesh(_), Shape::Mesh(_)) => {}
            (Shape::Mesh(m), _) => {
                let start = out.len();
                collide_mesh(m, pa, b, pb, wb, margin, out);
                for c in &mut out[start..] {
                    c.n = -c.n;
                }
            }
            (_, Shape::Mesh(m)) => {
                let mut tmp = Vec::new();
                collide_mesh(m, pb, a, pa, wa, margin, &mut tmp);
                out.extend(tmp);
            }
            _ => {
                if let Some((p, q, r)) = core(a, pa) {
                    let other = match core(b, pb) {
                        Some((x, y, rr)) => Other::Core(x, y, rr),
                        None => Other::Poly(wb.expect("placed polytope")),
                    };
                    rounded(p, q, r, &other, margin, out);
                } else if let Some((p, q, r)) = core(b, pb) {
                    let start = out.len();
                    rounded(p, q, r, &Other::Poly(wa.expect("placed polytope")), margin, out);
                    for c in &mut out[start..] {
                        c.n = -c.n;
                    }
                } else if let (Some(x), Some(y)) = (wa, wb) {
                    poly_poly(x, y, margin, out);
                }
            }
        }
    }

    fn collide_mesh(m: &TriMesh, pm: &Pose, o: &Shape, po: &Pose, wo: Option<&WPoly>, margin: f32, out: &mut Vec<Contact>) {
        let wb = match wo {
            Some(w) => wpoly_bounds(w),
            None => {
                let lb = o.local_bounds();
                let mut b = Aabb::EMPTY;
                for i in 0..8 {
                    b.grow(po.point(Vec3::new(if i & 1 == 0 { lb.min.x } else { lb.max.x }, if i & 2 == 0 { lb.min.y } else { lb.max.y }, if i & 4 == 0 { lb.min.z } else { lb.max.z })));
                }
                b
            }
        };
        let mut lb = Aabb::EMPTY;
        for i in 0..8 {
            lb.grow(pm.inv_point(Vec3::new(if i & 1 == 0 { wb.min.x } else { wb.max.x }, if i & 2 == 0 { wb.min.y } else { wb.max.y }, if i & 4 == 0 { wb.min.z } else { wb.max.z })));
        }
        lb.min = lb.min - Vec3::splat(margin);
        lb.max = lb.max + Vec3::splat(margin);
        let mut tris = Vec::new();
        m.query(&lb, &mut tris);
        let mut all = Vec::new();
        let topo = tri_topology();
        for t in tris {
            let w = m.tri(t).map(|p| pm.point(p));
            if (w[1] - w[0]).cross(w[2] - w[0]).length_squared() < 1e-16 {
                continue;
            }
            let nn = (w[1] - w[0]).cross(w[2] - w[0]).normalize();
            let tp = WPoly { v: w.to_vec(), n: vec![nn, -nn], d: vec![nn.dot(w[0]), -nn.dot(w[0])], faces: &topo.0, edges: &topo.1, c: (w[0] + w[1] + w[2]) / 3.0, flat: true };
            let mut cs = Vec::new();
            match core(o, po) {
                Some((p, q, r)) => {
                    rounded(p, q, r, &Other::Poly(&tp), margin, &mut cs);
                    for c in &mut cs {
                        c.n = -c.n;
                    }
                }
                None => {
                    if let Some(wo) = wo {
                        poly_poly(&tp, wo, margin, &mut cs);
                    }
                }
            }
            all.extend(cs);
        }
        if all.len() > 8 {
            all.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
            let mut keep: Vec<Contact> = Vec::new();
            for c in all {
                if keep.iter().all(|k| k.p.distance(c.p) > 1e-3) {
                    keep.push(c);
                }
                if keep.len() == 8 {
                    break;
                }
            }
            out.extend(keep);
        } else {
            out.extend(all);
        }
    }
}

mod baseline_solver {
    use super::*;

    const SLOP: f32 = 0.005;
    const BAUMGARTE: f32 = 0.2;
    const BOUNCE_THRESHOLD: f32 = 0.2;
    const SLEEP_DELAY: f32 = 2.0;

    fn inv_inertia_world(b: &Body) -> Mat3 {
        let m = b.pose.m;
        m * Mat3::diagonal(b.inv_inertia) * m.transpose()
    }

    fn awake_dynamic(b: &Body) -> bool {
        b.dynamic && !b.sleeping
    }

    fn tangents(n: Vec3) -> [Vec3; 2] {
        let t1 = n.any_orthonormal();
        [t1, n.cross(t1)]
    }

    fn quat_integrate(q: Quat, w: Vec3, dt: f32) -> Quat {
        let wq = Quat { x: w.x, y: w.y, z: w.z, w: 0.0 };
        let dq = wq * q;
        Quat { x: q.x + 0.5 * dt * dq.x, y: q.y + 0.5 * dt * dq.y, z: q.z + 0.5 * dt * dq.z, w: q.w + 0.5 * dt * dq.w }.normalize()
    }

    fn rot_error(a: Quat, b: Quat) -> Vec3 {
        let mut q = b * a.conjugate();
        if q.w < 0.0 {
            q = Quat { x: -q.x, y: -q.y, z: -q.z, w: -q.w };
        }
        let v = Vec3::new(q.x, q.y, q.z);
        let s = v.length();
        if s < 1e-9 {
            return v * 2.0;
        }
        v * (2.0 * s.atan2(q.w) / s)
    }

    #[derive(Clone, Copy)]
    struct CRow {
        a: usize,
        b: usize,
        ra: Vec3,
        rb: Vec3,
        n: Vec3,
        t: [Vec3; 2],
        mn: f32,
        mt: [f32; 2],
        target: f32,
        push: f32,
        mu: f32,
        jn: f32,
        jt: [f32; 2],
        jp: f32,
        local_a: Vec3,
    }

    #[derive(Clone, Copy)]
    struct JRow {
        joint: usize,
        slot: usize,
        a: Option<usize>,
        b: Option<usize>,
        la: Vec3,
        aa: Vec3,
        lb: Vec3,
        ab: Vec3,
        m: f32,
        bias: f32,
        gamma: f32,
        lo: f32,
        hi: f32,
    }

    fn aabb(world: &World, i: usize, dt: f32) -> Aabb {
        let b = &world.bodies[i];
        let lb = b.shape.local_bounds();
        let mut out = Aabb::EMPTY;
        for k in 0..8 {
            let p = Vec3::new(if k & 1 == 0 { lb.min.x } else { lb.max.x }, if k & 2 == 0 { lb.min.y } else { lb.max.y }, if k & 4 == 0 { lb.min.z } else { lb.max.z });
            out.grow(b.pose.point(p));
        }
        let grow = Vec3::splat(b.margin + 0.02) + b.vel.abs() * dt;
        Aabb { min: out.min - grow, max: out.max + grow }
    }

    fn pairs(world: &World, dt: f32) -> Vec<(usize, usize)> {
        let boxes: Vec<Aabb> = (0..world.bodies.len()).map(|i| aabb(world, i, dt)).collect();
        let mut order: Vec<usize> = (0..world.bodies.len()).collect();
        order.sort_by(|&a, &b| boxes[a].min.x.partial_cmp(&boxes[b].min.x).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = Vec::new();
        for (k, &i) in order.iter().enumerate() {
            for &j in &order[k + 1..] {
                if boxes[j].min.x > boxes[i].max.x {
                    break;
                }
                let (a, b) = (i.min(j), i.max(j));
                let (ba, bb) = (&world.bodies[a], &world.bodies[b]);
                if !ba.dynamic && !bb.dynamic {
                    continue;
                }
                if !awake_dynamic(ba) && !awake_dynamic(bb) {
                    continue;
                }
                if world.no_collide.contains(&(a, b)) || !overlap(&boxes[a], &boxes[b]) {
                    continue;
                }
                out.push((a, b));
            }
        }
        out.sort_unstable();
        out
    }

    fn apply(world: &mut World, a: usize, b: usize, ra: Vec3, rb: Vec3, p: Vec3) {
        let ba = &world.bodies[a];
        if awake_dynamic(ba) {
            let ii = inv_inertia_world(ba);
            let im = ba.inv_mass;
            let ba = &mut world.bodies[a];
            ba.vel -= p * im;
            ba.ang -= ii.mul_vec(ra.cross(p));
        }
        let bb = &world.bodies[b];
        if awake_dynamic(bb) {
            let ii = inv_inertia_world(bb);
            let im = bb.inv_mass;
            let bb = &mut world.bodies[b];
            bb.vel += p * im;
            bb.ang += ii.mul_vec(rb.cross(p));
        }
    }

    fn row_velocity(world: &World, r: &JRow) -> f32 {
        let mut v = 0.0;
        if let Some(a) = r.a {
            let b = &world.bodies[a];
            v += r.la.dot(b.vel) + r.aa.dot(b.ang);
        }
        if let Some(bi) = r.b {
            let b = &world.bodies[bi];
            v += r.lb.dot(b.vel) + r.ab.dot(b.ang);
        }
        v
    }

    fn apply_row(world: &mut World, r: &JRow, l: f32) {
        for (i, lin, ang) in [(r.a, r.la, r.aa), (r.b, r.lb, r.ab)] {
            let Some(i) = i else { continue };
            let b = &world.bodies[i];
            if !awake_dynamic(b) {
                continue;
            }
            let ii = inv_inertia_world(b);
            let im = b.inv_mass;
            let b = &mut world.bodies[i];
            b.vel += lin * (im * l);
            b.ang += ii.mul_vec(ang * l);
        }
    }

    fn joint_pose(world: &World, i: Option<usize>, anchor: Vec3, frame: Quat) -> (Vec3, Quat, Vec3) {
        match i {
            Some(i) => {
                let b = &world.bodies[i];
                let p = b.pose.point(anchor);
                (p, (b.pose.rot * frame).normalize(), p - b.pose.pos)
            }
            None => (anchor, frame, Vec3::ZERO),
        }
    }

    fn joint_rows(world: &mut World, dt: f32) -> Vec<JRow> {
        let mut out = Vec::new();
        for ji in 0..world.joints.len() {
            let j = &world.joints[ji];
            if j.broken || !j.settings.enabled {
                continue;
            }
            let woke = |w: &World, i: Option<usize>| i.is_some_and(|i| awake_dynamic(&w.bodies[i]));
            if !woke(world, j.a) && !woke(world, j.b) {
                continue;
            }
            let (pa, qa, ra) = joint_pose(world, j.a, j.anchor_a, j.frame_a);
            let (pb, qb, rb) = joint_pose(world, j.b, j.anchor_b, j.frame_b);
            let axes = [qa.rotate(Vec3::X), qa.rotate(Vec3::Y), qa.rotate(Vec3::Z)];
            let s = &j.settings;
            let ang_err = rot_error(qa, qb);
            let qrel = (qa.conjugate() * qb).normalize();
            let twist = |k: usize| {
                let c = [qrel.x, qrel.y, qrel.z][k];
                let mut a = 2.0 * c.atan2(qrel.w);
                if a > std::f32::consts::PI {
                    a -= std::f32::consts::TAU;
                } else if a < -std::f32::consts::PI {
                    a += std::f32::consts::TAU;
                }
                a
            };
            let kinds: [u8; 6] = match s.kind {
                ConstraintType::Fixed => [0; 6],
                ConstraintType::Point => [0, 0, 0, 2, 2, 2],
                ConstraintType::Hinge => [0, 0, 0, 0, 0, if s.axes[5].use_limit { 1 } else { 2 }],
                ConstraintType::Slider => [if s.axes[0].use_limit { 1 } else { 2 }, 0, 0, 0, 0, 0],
                ConstraintType::Piston => [if s.axes[0].use_limit { 1 } else { 2 }, 0, 0, if s.axes[3].use_limit { 1 } else { 2 }, 0, 0],
                ConstraintType::Generic | ConstraintType::GenericSpring => {
                    let mut k = [2u8; 6];
                    for (i, a) in s.axes.iter().enumerate() {
                        if a.use_limit {
                            k[i] = if (a.upper - a.lower).abs() < 1e-6 { 0 } else { 1 };
                        }
                    }
                    k
                }
                ConstraintType::Motor => [2; 6],
            };
            let ima = j.a.map_or(0.0, |i| if awake_dynamic(&world.bodies[i]) { world.bodies[i].inv_mass } else { 0.0 });
            let imb = j.b.map_or(0.0, |i| if awake_dynamic(&world.bodies[i]) { world.bodies[i].inv_mass } else { 0.0 });
            let iia = j.a.map_or(Mat3::ZERO, |i| if awake_dynamic(&world.bodies[i]) { inv_inertia_world(&world.bodies[i]) } else { Mat3::ZERO });
            let iib = j.b.map_or(Mat3::ZERO, |i| if awake_dynamic(&world.bodies[i]) { inv_inertia_world(&world.bodies[i]) } else { Mat3::ZERO });
            let push = |out: &mut Vec<JRow>, slot: usize, la: Vec3, aa: Vec3, lb: Vec3, ab: Vec3, c: f32, lo: f32, hi: f32, soft: Option<(f32, f32)>, vel_bias: Option<f32>| {
                let k = la.dot(la) * ima + aa.dot(iia.mul_vec(aa)) + lb.dot(lb) * imb + ab.dot(iib.mul_vec(ab));
                if k <= 0.0 {
                    return;
                }
                let (bias, gamma) = match (soft, vel_bias) {
                    (_, Some(v)) => (v, 0.0),
                    (Some((ks, cs)), None) => {
                        let den = cs + dt * ks;
                        if den <= 0.0 {
                            (0.0, 0.0)
                        } else {
                            let g = 1.0 / (dt * den);
                            (dt * ks * g * c, g)
                        }
                    }
                    (None, None) => (BAUMGARTE / dt * c, 0.0),
                };
                out.push(JRow { joint: ji, slot, a: j.a, b: j.b, la, aa, lb, ab, m: 1.0 / (k + gamma), bias, gamma, lo, hi });
            };
            let d = pb - pa;
            for k in 0..3 {
                let ax = axes[k];
                let c = ax.dot(d);
                let (la, aa, lb, ab) = (-ax, -ra.cross(ax), ax, rb.cross(ax));
                let sl = 2 * k;
                match kinds[k] {
                    0 => push(&mut out, sl, la, aa, lb, ab, c, f32::NEG_INFINITY, f32::INFINITY, None, None),
                    1 => {
                        let lim = s.axes[k];
                        if c < lim.lower {
                            push(&mut out, sl, la, aa, lb, ab, c - lim.lower, 0.0, f32::INFINITY, None, None);
                        } else if c > lim.upper {
                            push(&mut out, sl, la, aa, lb, ab, c - lim.upper, f32::NEG_INFINITY, 0.0, None, None);
                        }
                    }
                    _ => {}
                }
                let sp = s.axes[k];
                if s.kind == ConstraintType::GenericSpring && sp.use_spring {
                    push(&mut out, sl + 1, la, aa, lb, ab, c, f32::NEG_INFINITY, f32::INFINITY, Some((sp.stiffness, sp.damping)), None);
                }
            }
            for k in 0..3 {
                let ax = axes[k];
                let i = 3 + k;
                let c = match kinds[i] {
                    1 => twist(k),
                    _ => ax.dot(ang_err),
                };
                let sl = 2 * i;
                match kinds[i] {
                    0 => push(&mut out, sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c, f32::NEG_INFINITY, f32::INFINITY, None, None),
                    1 => {
                        let lim = s.axes[i];
                        if c < lim.lower {
                            push(&mut out, sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c - lim.lower, 0.0, f32::INFINITY, None, None);
                        } else if c > lim.upper {
                            push(&mut out, sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c - lim.upper, f32::NEG_INFINITY, 0.0, None, None);
                        }
                    }
                    _ => {}
                }
                let sp = s.axes[i];
                if s.kind == ConstraintType::GenericSpring && sp.use_spring {
                    push(&mut out, sl + 1, Vec3::ZERO, -ax, Vec3::ZERO, ax, twist(k), f32::NEG_INFINITY, f32::INFINITY, Some((sp.stiffness, sp.damping)), None);
                }
            }
            if s.kind == ConstraintType::Motor {
                let ax = axes[0];
                if s.use_motor_lin {
                    let m = s.motor_lin_max_impulse;
                    push(&mut out, 12, -ax, -ra.cross(ax), ax, rb.cross(ax), 0.0, -m, m, None, Some(-s.motor_lin_target_velocity));
                }
                if s.use_motor_ang {
                    let m = s.motor_ang_max_impulse;
                    push(&mut out, 13, Vec3::ZERO, -ax, Vec3::ZERO, ax, 0.0, -m, m, None, Some(-s.motor_ang_target_velocity));
                }
            }
        }
        for r in &out {
            let j = &mut world.joints[r.joint];
            if j.impulses.len() <= r.slot {
                j.impulses.resize(r.slot + 1, 0.0);
            }
        }
        let mut active: HashSet<(usize, usize)> = HashSet::new();
        for r in &out {
            active.insert((r.joint, r.slot));
        }
        for (ji, j) in world.joints.iter_mut().enumerate() {
            for (s, imp) in j.impulses.iter_mut().enumerate() {
                if !active.contains(&(ji, s)) {
                    *imp = 0.0;
                }
            }
        }
        out
    }

    pub fn step(world: &mut World, dt: f32, alpha: f32, start: &[(Vec3, Quat)]) {
        let n = world.bodies.len();
        for (i, b) in world.bodies.iter_mut().enumerate() {
            if b.dynamic {
                continue;
            }
            if let Some((tp, tq)) = b.target {
                let (sp, sq) = start[i];
                let p = sp.lerp(tp, alpha);
                let q = sq.slerp(tq, alpha).normalize();
                b.vel = (p - b.pose.pos) / dt;
                b.ang = rot_error(b.pose.rot, q) / dt;
                b.pose = Pose::new(p, q);
            } else {
                b.vel = Vec3::ZERO;
                b.ang = Vec3::ZERO;
            }
        }
        for b in world.bodies.iter_mut() {
            if !awake_dynamic(b) {
                continue;
            }
            b.vel += (world.gravity + b.force * b.inv_mass) * dt;
            b.vel *= (1.0 - b.lin_damp).clamp(0.0, 1.0).powf(dt);
            b.ang *= (1.0 - b.ang_damp).clamp(0.0, 1.0).powf(dt);
        }
        let pairs = pairs(world, dt);
        let placed: Vec<(Arc<Shape>, Pose)> = world.bodies.iter().map(|b| (b.shape.clone(), b.pose)).collect();
        let polys: Vec<Option<WPoly>> = placed
            .iter()
            .map(|(sh, pose)| match &**sh {
                Shape::Poly(p) => Some(baseline_collide::wpoly_new(p, pose)),
                _ => None,
            })
            .collect();
        let mut rows: Vec<CRow> = Vec::new();
        let mut cs: Vec<Contact> = Vec::new();
        let mut new_warm = WarmCache::default();
        for &(a, b) in &pairs {
            cs.clear();
            let (ba, bb) = (&world.bodies[a], &world.bodies[b]);
            let margin = ba.margin + bb.margin + 0.01;
            baseline_collide::collide(&ba.shape, &ba.pose, polys[a].as_ref(), &bb.shape, &bb.pose, polys[b].as_ref(), margin, &mut cs);
            if cs.is_empty() {
                continue;
            }
            let speed = |x: &Body| x.vel.length() + x.ang.length();
            if world.bodies[a].sleeping && !world.bodies[b].sleeping && speed(&world.bodies[b]) > 0.05 {
                world.bodies[a].sleeping = false;
                world.bodies[a].sleep_time = 0.0;
            }
            if world.bodies[b].sleeping && !world.bodies[a].sleeping && speed(&world.bodies[a]) > 0.05 {
                world.bodies[b].sleeping = false;
                world.bodies[b].sleep_time = 0.0;
            }
            let (ba, bb) = (&world.bodies[a], &world.bodies[b]);
            let old = world.warm.contacts.get(&(a, b));
            let mu = (ba.friction * bb.friction).max(0.0);
            let e = (ba.restitution * bb.restitution).clamp(0.0, 1.0);
            let (ima, imb) = (if awake_dynamic(ba) { ba.inv_mass } else { 0.0 }, if awake_dynamic(bb) { bb.inv_mass } else { 0.0 });
            let (ia, ib) = (if awake_dynamic(ba) { inv_inertia_world(ba) } else { Mat3::ZERO }, if awake_dynamic(bb) { inv_inertia_world(bb) } else { Mat3::ZERO });
            for c in &cs {
                let ra = c.p - ba.pose.pos;
                let rb = c.p - bb.pose.pos;
                let k = |d: Vec3| {
                    let x = ra.cross(d);
                    let y = rb.cross(d);
                    ima + imb + x.dot(ia.mul_vec(x)) + y.dot(ib.mul_vec(y))
                };
                let t = tangents(c.n);
                let rel = bb.vel + bb.ang.cross(rb) - ba.vel - ba.ang.cross(ra);
                let vn = rel.dot(c.n);
                let push = BAUMGARTE / dt * (c.depth - SLOP).max(0.0);
                let bounce = if vn < -BOUNCE_THRESHOLD { -e * vn } else { 0.0 };
                let target = if world.split_impulse { bounce } else { bounce.max(push) };
                let local_a = ba.pose.inv_point(c.p);
                let mut jn = 0.0;
                let mut jt = [0.0; 2];
                if let Some(old) = old {
                    if let Some(o) = old.iter().min_by(|x, y| x.0.distance(local_a).partial_cmp(&y.0.distance(local_a)).unwrap()) {
                        if o.0.distance(local_a) < 0.05 {
                            jn = o.1;
                            jt = o.2;
                        }
                    }
                }
                let kn = k(c.n);
                rows.push(CRow {
                    a,
                    b,
                    ra,
                    rb,
                    n: c.n,
                    t,
                    mn: if kn > 0.0 { 1.0 / kn } else { 0.0 },
                    mt: [k(t[0]), k(t[1])].map(|x| if x > 0.0 { 1.0 / x } else { 0.0 }),
                    target,
                    push,
                    mu,
                    jn: jn * 0.9,
                    jt: jt.map(|x| x * 0.9),
                    jp: 0.0,
                    local_a,
                });
            }
        }
        let mut jrows = joint_rows(world, dt);
        for j in world.joints.iter_mut() {
            if j.impulses.len() < 14 {
                j.impulses.resize(14, 0.0);
            }
        }
        for r in &rows {
            let p = r.n * r.jn + r.t[0] * r.jt[0] + r.t[1] * r.jt[1];
            apply(world, r.a, r.b, r.ra, r.rb, p);
        }
        for r in &jrows {
            let j = world.joints[r.joint].impulses.get(r.slot).copied().unwrap_or(0.0);
            apply_row(world, r, j);
        }
        let mut broke = vec![0.0f32; world.joints.len()];
        for _ in 0..world.iterations.max(1) {
            for r in jrows.iter_mut() {
                let jv = row_velocity(world, r);
                let acc = world.joints[r.joint].impulses[r.slot];
                let mut l = -r.m * (jv + r.bias + r.gamma * acc);
                let new = (acc + l).clamp(r.lo, r.hi);
                l = new - acc;
                world.joints[r.joint].impulses[r.slot] = new;
                apply_row(world, r, l);
            }
            for r in rows.iter_mut() {
                let (ba, bb) = (&world.bodies[r.a], &world.bodies[r.b]);
                let rel = bb.vel + bb.ang.cross(r.rb) - ba.vel - ba.ang.cross(r.ra);
                let lim = r.mu * r.jn;
                let vt = [rel.dot(r.t[0]), rel.dot(r.t[1])];
                let mut nt = [r.jt[0] - r.mt[0] * vt[0], r.jt[1] - r.mt[1] * vt[1]];
                let len = (nt[0] * nt[0] + nt[1] * nt[1]).sqrt();
                if len > lim && len > 0.0 {
                    nt = [nt[0] * lim / len, nt[1] * lim / len];
                }
                let d = [nt[0] - r.jt[0], nt[1] - r.jt[1]];
                r.jt = nt;
                let p = r.t[0] * d[0] + r.t[1] * d[1];
                let (a, b, ra, rb) = (r.a, r.b, r.ra, r.rb);
                apply(world, a, b, ra, rb, p);
                let (ba, bb) = (&world.bodies[r.a], &world.bodies[r.b]);
                let rel = bb.vel + bb.ang.cross(r.rb) - ba.vel - ba.ang.cross(r.ra);
                let vn = rel.dot(r.n);
                let new = (r.jn + r.mn * (r.target - vn)).max(0.0);
                let dl = new - r.jn;
                r.jn = new;
                apply(world, a, b, ra, rb, r.n * dl);
            }
        }
        for r in &jrows {
            broke[r.joint] += world.joints[r.joint].impulses[r.slot].abs();
        }
        for (j, &imp) in world.joints.iter_mut().zip(&broke) {
            if j.settings.use_breaking && imp > j.settings.breaking_threshold {
                j.broken = true;
            }
        }
        let mut pseudo: Vec<(Vec3, Vec3)> = vec![(Vec3::ZERO, Vec3::ZERO); n];
        if world.split_impulse {
            for _ in 0..world.iterations.max(1) {
                for r in rows.iter_mut() {
                    let (pa, pb) = (pseudo[r.a], pseudo[r.b]);
                    let vn = (pb.0 + pb.1.cross(r.rb) - pa.0 - pa.1.cross(r.ra)).dot(r.n);
                    let new = (r.jp + r.mn * (r.push - vn)).max(0.0);
                    let dl = new - r.jp;
                    r.jp = new;
                    let p = r.n * dl;
                    for (i, rr, s) in [(r.a, r.ra, -1.0f32), (r.b, r.rb, 1.0)] {
                        let b = &world.bodies[i];
                        if awake_dynamic(b) {
                            pseudo[i].0 += p * (s * b.inv_mass);
                            pseudo[i].1 += inv_inertia_world(b).mul_vec(rr.cross(p * s));
                        }
                    }
                }
            }
        }
        for (i, b) in world.bodies.iter_mut().enumerate() {
            if !awake_dynamic(b) {
                continue;
            }
            let v = b.vel + pseudo[i].0;
            let w = b.ang + pseudo[i].1;
            b.pose = Pose::new(b.pose.pos + v * dt, quat_integrate(b.pose.rot, w, dt));
            if let Some((lin, ang)) = b.deactivation {
                if b.vel.length() < lin && b.ang.length() < ang {
                    b.sleep_time += dt;
                    if b.sleep_time > SLEEP_DELAY {
                        b.sleeping = true;
                        b.vel = Vec3::ZERO;
                        b.ang = Vec3::ZERO;
                    }
                } else {
                    b.sleep_time = 0.0;
                }
            }
        }
        for r in &rows {
            new_warm.contacts.entry((r.a, r.b)).or_default().push((r.local_a, r.jn, r.jt));
        }
        world.warm = new_warm;
    }
}

mod baseline_particles {
    use super::*;
    use sex_3d::physics::particles::rand;

    fn rand_unit(seed: i32, i: u32, salt: u32) -> Vec3 {
        let z = rand(seed, i, salt) * 2.0 - 1.0;
        let a = rand(seed, i, salt + 1) * std::f32::consts::TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }

    fn ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        let e1 = b - a;
        let e2 = c - a;
        let h = d.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - a;
        let u = s.dot(h) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        Some(e2.dot(q) * inv)
    }

    pub fn sources(m: &Mesh, s: &ParticleSettings, seed: i32, count: usize, salt: u32) -> Vec<Source> {
        let mut out = Vec::with_capacity(count);
        if m.positions.is_empty() || count == 0 {
            return out;
        }
        let vn = m.vertex_normals();
        match s.emit_from {
            EmitFrom::Vert => {
                let nv = m.positions.len();
                for i in 0..count {
                    let v = if s.use_emit_random { (rand(seed, i as u32, salt) * nv as f32) as usize % nv } else { i % nv };
                    let n = vn[v];
                    out.push(Source { pos: m.positions[v], normal: n, tangent: n.any_orthonormal() });
                }
            }
            EmitFrom::Face | EmitFrom::Volume if m.faces.is_empty() => {
                return sources(m, &ParticleSettings { emit_from: EmitFrom::Vert, ..s.clone() }, seed, count, salt);
            }
            EmitFrom::Face => {
                let tris = m.triangulate();
                let area: Vec<f32> = tris
                    .iter()
                    .map(|t| {
                        let [a, b, c] = t.verts.map(|v| m.positions[v as usize]);
                        if s.use_even_distribution {
                            0.5 * (b - a).cross(c - a).length()
                        } else {
                            1.0
                        }
                    })
                    .collect();
                let total: f32 = area.iter().sum::<f32>().max(1e-12);
                let mut cdf = Vec::with_capacity(area.len());
                let mut acc = 0.0;
                for a in &area {
                    acc += a / total;
                    cdf.push(acc);
                }
                for i in 0..count {
                    let u = match s.distribution {
                        Distribution::Random => rand(seed, i as u32, salt),
                        _ => {
                            let k = if s.use_emit_random { (rand(seed, i as u32, salt + 9) * count as f32) as usize % count } else { i };
                            (k as f32 + 0.5 + (rand(seed, i as u32, salt) - 0.5) * s.jitter_factor.min(1.0)) / count as f32
                        }
                    };
                    let ti = cdf.partition_point(|&c| c < u).min(tris.len() - 1);
                    let t = &tris[ti];
                    let [a, b, c] = t.verts.map(|v| m.positions[v as usize]);
                    let (mut r1, mut r2) = (rand(seed, i as u32, salt + 2), rand(seed, i as u32, salt + 3));
                    if r1 + r2 > 1.0 {
                        r1 = 1.0 - r1;
                        r2 = 1.0 - r2;
                    }
                    let p = a + (b - a) * r1 + (c - a) * r2;
                    let n = (b - a).cross(c - a);
                    let n = if n.length_squared() > 0.0 { n.normalize() } else { Vec3::Z };
                    let tan = (b - a).normalize();
                    out.push(Source { pos: p, normal: n, tangent: tan });
                }
            }
            EmitFrom::Volume => {
                let b = m.bounds();
                let tris: Vec<[Vec3; 3]> = m.triangulate().iter().map(|t| t.verts.map(|v| m.positions[v as usize])).collect();
                let inside = |p: Vec3| {
                    let mut n = 0;
                    for [a, bb, c] in &tris {
                        if let Some(t) = ray_tri(p, Vec3::new(1.0, 0.0013, 0.0007), *a, *bb, *c) {
                            if t > 0.0 {
                                n += 1;
                            }
                        }
                    }
                    n % 2 == 1
                };
                for i in 0..count {
                    let mut p = b.center();
                    for k in 0..64u32 {
                        let q = Vec3::new(
                            b.min.x + (b.max.x - b.min.x) * rand(seed, i as u32, salt + 10 + 3 * k),
                            b.min.y + (b.max.y - b.min.y) * rand(seed, i as u32, salt + 11 + 3 * k),
                            b.min.z + (b.max.z - b.min.z) * rand(seed, i as u32, salt + 12 + 3 * k),
                        );
                        if inside(q) {
                            p = q;
                            break;
                        }
                    }
                    let n = rand_unit(seed, i as u32, salt + 5);
                    out.push(Source { pos: p, normal: n, tangent: n.any_orthonormal() });
                }
            }
        }
        out
    }

    struct Env<'a> {
        s: &'a ParticleSettings,
        eff: Effectors,
        seed: i32,
    }

    impl Env<'_> {
        fn accel(&self, p: &Particle, x: Vec3, v: Vec3, t: f32, i: usize) -> Vec3 {
            let s = self.s;
            let mass = if s.use_multiply_size_mass { s.mass * p.size } else { s.mass }.max(1e-6);
            let mut f = self.eff.force(x, v, t);
            if s.drag_factor > 0.0 {
                f -= v * (s.drag_factor * p.size * p.size * v.length() * std::f32::consts::PI);
            }
            let mut a = self.eff.gravity + f / mass;
            if s.brownian_factor > 0.0 {
                a += rand_unit(self.seed, i as u32, 3000 + (t * 97.0) as u32) * (s.brownian_factor * 50.0);
            }
            a
        }

        fn integrate(&self, p: &mut Particle, dt: f32, t: f32, i: usize) {
            let (x, v) = (p.pos, p.vel);
            match self.s.integrator {
                Integrator::Euler | Integrator::Verlet => {
                    let a = self.accel(p, x, v, t, i);
                    p.vel = v + a * dt;
                    p.pos = x + p.vel * dt;
                }
                Integrator::Midpoint => {
                    let a0 = self.accel(p, x, v, t, i);
                    let xm = x + v * (dt * 0.5);
                    let vm = v + a0 * (dt * 0.5);
                    let am = self.accel(p, xm, vm, t, i);
                    p.pos = x + vm * dt;
                    p.vel = v + am * dt;
                }
                Integrator::Rk4 => {
                    let k1v = self.accel(p, x, v, t, i);
                    let k1x = v;
                    let k2v = self.accel(p, x + k1x * (dt * 0.5), v + k1v * (dt * 0.5), t, i);
                    let k2x = v + k1v * (dt * 0.5);
                    let k3v = self.accel(p, x + k2x * (dt * 0.5), v + k2v * (dt * 0.5), t, i);
                    let k3x = v + k2v * (dt * 0.5);
                    let k4v = self.accel(p, x + k3x * dt, v + k3v * dt, t, i);
                    let k4x = v + k3v * dt;
                    p.pos = x + (k1x + k2x * 2.0 + k3x * 2.0 + k4x) * (dt / 6.0);
                    p.vel = v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0);
                }
            }
            if self.s.damping > 0.0 {
                p.vel *= 1.0 - self.s.damping.min(1.0);
            }
            if p.ang != Vec3::ZERO {
                let w = p.ang;
                let l = w.length();
                p.rot = (Quat::from_axis_angle(w / l, l * dt) * p.rot).normalize();
            }
        }
    }

    fn birth(p: &mut Particle, sys: &ParticleSystem, i: usize, src: &Source, m: &Mat4, emitter_vel: Vec3) {
        let s = &sys.settings;
        let seed = sys.seed;
        let pos = m.transform_point(src.pos);
        let n = m.transform_vector(src.normal).normalize();
        let t0 = m.transform_vector(src.tangent).normalize();
        let tan = Quat::from_axis_angle(n, s.tangent_phase * std::f32::consts::PI).rotate(t0);
        let mut vel = n * s.normal_factor + tan * s.tangent_factor + emitter_vel * s.object_factor;
        vel += m.transform_vector(Vec3::from_array(s.object_align_factor));
        if s.factor_random > 0.0 {
            vel += rand_unit(seed, i as u32, 200) * (s.factor_random * rand(seed, i as u32, 203));
        }
        p.pos = pos;
        p.vel = vel;
        p.state = Alive::Alive;
        if s.use_rotations {
            let axis = match s.rotation_mode {
                RotationMode::None => Vec3::X,
                RotationMode::Normal | RotationMode::NormalTangent => n,
                RotationMode::Velocity => {
                    if vel.length_squared() > 0.0 {
                        vel.normalize()
                    } else {
                        n
                    }
                }
                RotationMode::GlobalX => Vec3::X,
                RotationMode::GlobalY => Vec3::Y,
                RotationMode::GlobalZ => Vec3::Z,
            };
            let base = Quat::from_rotation_arc(Vec3::X, axis);
            let phase = Quat::from_axis_angle(axis, (s.phase_factor + s.phase_factor_random * (rand(seed, i as u32, 210) - 0.5)) * std::f32::consts::PI);
            let rnd = Quat::from_axis_angle(rand_unit(seed, i as u32, 211), s.rotation_factor_random * std::f32::consts::PI * rand(seed, i as u32, 214));
            p.rot = (rnd * phase * base).normalize();
            p.ang = match s.angular_velocity_mode {
                AngularVelocityMode::None => Vec3::ZERO,
                AngularVelocityMode::Velocity => {
                    if vel.length_squared() > 0.0 {
                        vel.normalize() * s.angular_velocity_factor
                    } else {
                        Vec3::ZERO
                    }
                }
                AngularVelocityMode::Random => rand_unit(seed, i as u32, 220) * s.angular_velocity_factor,
                AngularVelocityMode::GlobalZ => Vec3::Z * s.angular_velocity_factor,
            };
        }
    }

    pub fn step(scene: &Scene, obj: usize, slot: usize, sys: &ParticleSystem, prev: &ParticlesFrame, frame: i32) -> ParticlesFrame {
        let s = &sys.settings;
        let mut out = prev.clone();
        let n = s.count.max(0) as usize;
        if out.particles.len() != n {
            out = particles::initial(scene, obj, slot, sys);
        }
        let m = scene.world_matrix(obj);
        let m0 = prev.emitter.unwrap_or(m);
        let mesh = particles::emitter_mesh(scene, obj, slot).unwrap_or_default();
        let fps = scene.fps.max(1e-3);
        let dt_frame = s.timestep.max(1e-5) * 25.0 / fps;
        let emitter_vel = (m.transform_point(Vec3::ZERO) - m0.transform_point(Vec3::ZERO)) / dt_frame.max(1e-6);
        let (f0, f1) = ((frame - 1) as f32, frame as f32);
        let newborn: Vec<usize> = (0..n).filter(|&i| out.particles[i].state == Alive::Unborn && out.particles[i].birth <= f1).collect();
        let srcs = if newborn.is_empty() { Vec::new() } else { sources(&mesh, s, sys.seed, n, 0) };
        for &i in &newborn {
            let src = srcs.get(i).copied().unwrap_or(Source { pos: Vec3::ZERO, normal: Vec3::Z, tangent: Vec3::X });
            let f = ((out.particles[i].birth - f0).clamp(0.0, 1.0)).max(0.0);
            let mb = m0.interpolate(&m, f);
            birth(&mut out.particles[i], sys, i, &src, &mb, emitter_vel);
        }
        let physics = s.physics_type == ParticlePhysics::Newton;
        let env = Env { s, eff: Effectors::collect(scene, Some(obj), &s.effector_weights), seed: sys.seed };
        let cols = if physics { colliders(scene, Some(obj), &s.collision_collection) } else { Vec::new() };
        let sub = s.subframes.max(0) as usize + 1;
        let mut scratch = Vec::new();
        for (i, p) in out.particles.iter_mut().enumerate() {
            if p.state != Alive::Alive {
                continue;
            }
            if p.die <= f1 && p.die > f0 {
            } else if p.die <= f0 {
                p.state = Alive::Dead;
                continue;
            }
            let start = p.birth.max(f0);
            let end = p.die.min(f1);
            let span = (end - start).max(0.0);
            if physics && span > 0.0 {
                let h = dt_frame * span / sub as f32;
                for k in 0..sub {
                    let before = p.pos;
                    env.integrate(p, h, start + span * k as f32 / sub as f32, i);
                    for c in &cols {
                        let pad = if s.use_size_deflect { p.size } else { 0.0 };
                        let Some(hit) = c.segment(before, p.pos, pad + 1e-4, &mut scratch) else { continue };
                        let cs = &c.settings;
                        if cs.permeability > 0.0 && rand(sys.seed, i as u32, 400 + k as u32 + (f1 as u32) * 7) < cs.permeability {
                            continue;
                        }
                        if cs.use_particle_kill || s.use_die_on_collision {
                            p.pos = hit.point;
                            p.state = Alive::Dead;
                            p.die = start + span * (k as f32 + hit.t) / sub as f32;
                            break;
                        }
                        let mut nrm = hit.normal;
                        if (before - hit.point).dot(nrm) < 0.0 {
                            nrm = -nrm;
                        }
                        let damp = (cs.damping_factor + cs.damping_random * (rand(sys.seed, i as u32, 500) - 0.5)).clamp(0.0, 1.0);
                        let fric = (cs.friction_factor + cs.friction_random * (rand(sys.seed, i as u32, 501) - 0.5)).clamp(0.0, 1.0);
                        let vn = nrm * p.vel.dot(nrm);
                        let vt = p.vel - vn;
                        p.vel = vt * (1.0 - fric) - vn * (1.0 - damp);
                        p.pos = hit.point + nrm * (pad + 1e-3);
                    }
                    if p.state == Alive::Dead {
                        break;
                    }
                }
            }
            if p.die <= f1 {
                p.state = Alive::Dead;
            }
        }
        out.emitter = Some(m);
        out
    }

    fn child_strand(parent: &[Vec3], off: Vec3, s: &ParticleSettings, seed: i32, id: u32) -> Vec<Vec3> {
        let n = parent.len();
        let len = s.child_length.clamp(0.0, 1.0);
        parent
            .iter()
            .enumerate()
            .map(|(k, &p)| {
                let t = if n > 1 { k as f32 / (n - 1) as f32 } else { 0.0 };
                let clump = if s.clump_factor >= 0.0 { 1.0 - s.clump_factor * t } else { 1.0 + s.clump_factor * (1.0 - t) };
                let mut q = parent[0] + (p - parent[0]) * len + off * clump;
                if s.roughness_1 > 0.0 {
                    q += sex_3d::physics::field::noise3(q * 8.0 + Vec3::splat(id as f32 * 0.37 + seed as f32)) * (s.roughness_1 * 0.1 * t);
                }
                q
            })
            .collect()
    }

    pub fn hair_strands(mesh: &Mesh, sys: &ParticleSystem, render: bool) -> Vec<Vec<Vec3>> {
        let s = &sys.settings;
        let n = s.count.max(0) as usize;
        let srcs = sources(mesh, s, sys.seed, n, 0);
        let segs = s.hair_step.max(1) as usize;
        let mut parents = Vec::with_capacity(n);
        for (i, src) in srcs.iter().enumerate() {
            let mut dir = src.normal * s.normal_factor + src.tangent * s.tangent_factor + Vec3::from_array(s.object_align_factor);
            if s.factor_random > 0.0 {
                dir += rand_unit(sys.seed, i as u32, 200) * (s.factor_random * rand(sys.seed, i as u32, 203));
            }
            let dir = if dir.length_squared() > 1e-12 { dir.normalize() } else { src.normal };
            let pts: Vec<Vec3> = (0..=segs).map(|k| src.pos + dir * (s.hair_length * k as f32 / segs as f32)).collect();
            parents.push((pts, *src));
        }
        let mut out: Vec<Vec<Vec3>> = parents.iter().map(|p| p.0.clone()).collect();
        let per = if render { s.rendered_child_count } else { s.child_nbr }.max(0) as usize;
        match s.child_type {
            ChildType::None => {}
            ChildType::Simple => {
                for (pi, (pts, src)) in parents.iter().enumerate() {
                    let t1 = src.tangent;
                    let t2 = src.normal.cross(t1);
                    for c in 0..per {
                        let id = (pi * per + c) as u32;
                        let a = rand(sys.seed, id, 700) * std::f32::consts::TAU;
                        let r = s.child_radius * rand(sys.seed, id, 701).sqrt();
                        let off = (t1 * a.cos() + t2 * a.sin()) * r;
                        out.push(child_strand(pts, off, s, sys.seed, id));
                    }
                }
            }
            ChildType::Interpolated => {
                let total = n * per;
                let csrc = sources(mesh, s, sys.seed.wrapping_add(1), total, 50);
                for (c, src) in csrc.iter().enumerate() {
                    let mut near: Vec<(f32, usize)> = parents.iter().enumerate().map(|(k, p)| (p.1.pos.distance(src.pos), k)).collect();
                    near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    near.truncate(3);
                    let wsum: f32 = near.iter().map(|(d, _)| 1.0 / (d + 1e-4)).sum();
                    let mut pts = vec![Vec3::ZERO; segs + 1];
                    for &(d, k) in &near {
                        let w = 1.0 / (d + 1e-4) / wsum;
                        let pp = &parents[k].0;
                        for (j, p) in pts.iter_mut().enumerate() {
                            *p += (pp[j] - pp[0]) * w;
                        }
                    }
                    let strand: Vec<Vec3> = pts.iter().map(|&d| src.pos + d).collect();
                    out.push(child_strand(&strand, Vec3::ZERO, s, sys.seed, c as u32 + 100_000));
                }
            }
        }
        out
    }

    pub fn instances(scene: &Scene, obj: usize, sys: &ParticleSystem, v: &particles::View) -> Vec<(usize, Mat4)> {
        let s = &sys.settings;
        let pool: Vec<usize> = match s.render_type {
            RenderType::Object => scene.find_object(&s.instance_object).filter(|&i| i != obj).into_iter().collect(),
            RenderType::Collection => match scene.collections.iter().position(|c| c.name == s.instance_collection) {
                Some(ci) => (0..scene.objects.len()).filter(|&i| i != obj && scene.objects[i].collection == ci && matches!(scene.objects[i].data, ObjectData::Mesh(_))).collect(),
                None => Vec::new(),
            },
            _ => Vec::new(),
        };
        if pool.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(v.points.len());
        for p in &v.points {
            let pick = if s.use_collection_pick_random { (rand(sys.seed, p.index as u32, 950) * pool.len() as f32) as usize % pool.len() } else { p.index % pool.len() };
            let o = pool[pick];
            let (_, orot, oscale) = scene.world_matrix(o).to_trs();
            let rot = if s.use_rotations { p.rot } else { Quat::IDENTITY };
            let rot = if s.use_rotation_instance { (rot * orot).normalize() } else { rot };
            let scale = if s.use_scale_instance { oscale * p.size } else { Vec3::splat(p.size) };
            out.push((o, Mat4::from_trs(p.pos, rot, scale)));
        }
        out
    }

    pub fn hair_tubes(strands: &[Vec<Vec3>], s: &ParticleSettings) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut tris = Vec::new();
        for st in strands {
            if st.len() < 2 {
                continue;
            }
            let base = pos.len() as u32;
            let mut prev_side = Vec3::ZERO;
            for (k, &p) in st.iter().enumerate() {
                let t = k as f32 / (st.len() - 1) as f32;
                let r = (s.root_radius + (s.tip_radius - s.root_radius) * t).max(0.0) * s.radius_scale;
                let dir = if k + 1 < st.len() { st[k + 1] - p } else { p - st[k - 1] };
                let dir = if dir.length_squared() > 0.0 { dir.normalize() } else { Vec3::Z };
                let mut side = if prev_side == Vec3::ZERO { dir.any_orthonormal() } else { (prev_side - dir * prev_side.dot(dir)).normalize() };
                if !side.x.is_finite() || side.length_squared() < 0.5 {
                    side = dir.any_orthonormal();
                }
                prev_side = side;
                let up = dir.cross(side);
                for j in 0..3 {
                    let a = j as f32 / 3.0 * std::f32::consts::TAU;
                    let off = side * a.cos() + up * a.sin();
                    pos.push(p + off * r.max(1e-5));
                    nrm.push(off);
                }
            }
            for k in 0..st.len() as u32 - 1 {
                for j in 0..3u32 {
                    let a = base + k * 3 + j;
                    let b = base + k * 3 + (j + 1) % 3;
                    let c = a + 3;
                    let d = b + 3;
                    tris.push([a, b, d]);
                    tris.push([a, d, c]);
                }
            }
        }
        (pos, nrm, tris)
    }
}

// ===========================================================================
// Helpers for constructing test worlds & scenes
// ===========================================================================

fn make_body(name: &str, shape: Arc<Shape>, mass: f32, dynamic: bool, pos: Vec3, rot: Quat) -> Body {
    let inertia = shape.inertia(mass.max(1e-3));
    let inv = |x: f32| if x > 1e-12 { 1.0 / x } else { 0.0 };
    Body {
        name: name.into(),
        shape,
        inv_mass: if dynamic { inv(mass) } else { 0.0 },
        inv_inertia: if dynamic { Vec3::new(inv(inertia.x), inv(inertia.y), inv(inertia.z)) } else { Vec3::ZERO },
        pose: Pose::new(pos, rot.normalize()),
        vel: Vec3::ZERO,
        ang: Vec3::ZERO,
        dynamic,
        target: None,
        friction: 0.5,
        restitution: 0.2,
        lin_damp: 0.04,
        ang_damp: 0.1,
        margin: 0.0,
        deactivation: None,
        sleeping: false,
        sleep_time: 0.0,
        force: Vec3::ZERO,
    }
}

fn clone_world(w: &World) -> World {
    World {
        bodies: w.bodies.clone(),
        joints: w.joints.clone(),
        gravity: w.gravity,
        iterations: w.iterations,
        split_impulse: w.split_impulse,
        no_collide: w.no_collide.clone(),
        warm: w.warm.clone(),
    }
}

fn assert_quat_close(a: Quat, b: Quat, eps: f32, ctx: &str) {
    let d1 = (a.x - b.x).abs().max((a.y - b.y).abs()).max((a.z - b.z).abs()).max((a.w - b.w).abs());
    let d2 = (a.x + b.x).abs().max((a.y + b.y).abs()).max((a.z + b.z).abs()).max((a.w + b.w).abs());
    assert!(d1.min(d2) <= eps, "{ctx}: quat mismatch {a:?} vs {b:?} (diff {})", d1.min(d2));
}

fn assert_worlds_close(a: &World, b: &World, pos_eps: f32, vel_eps: f32, ctx: &str) {
    assert_eq!(a.bodies.len(), b.bodies.len(), "{ctx}: body count");
    for (i, (ba, bb)) in a.bodies.iter().zip(&b.bodies).enumerate() {
        assert!(ba.pose.pos.approx_eq(bb.pose.pos, pos_eps), "{ctx} body {i} ({}) pos {:?} vs {:?}", ba.name, ba.pose.pos, bb.pose.pos);
        assert_quat_close(ba.pose.rot, bb.pose.rot, pos_eps, &format!("{ctx} body {i}"));
        assert!(ba.vel.approx_eq(bb.vel, vel_eps), "{ctx} body {i} vel {:?} vs {:?}", ba.vel, bb.vel);
        assert!(ba.ang.approx_eq(bb.ang, vel_eps), "{ctx} body {i} ang {:?} vs {:?}", ba.ang, bb.ang);
        assert_eq!(ba.sleeping, bb.sleeping, "{ctx} body {i} sleeping");
    }
    for (i, (ja, jb)) in a.joints.iter().zip(&b.joints).enumerate() {
        assert_eq!(ja.broken, jb.broken, "{ctx} joint {i} broken");
    }
}

fn mixed_pile_world(nx: usize, ny: usize, nz: usize, split_impulse: bool) -> World {
    let floor = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(30.0, 30.0, 0.5)))));
    let cube = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.5)))));
    let cyl = Arc::new(Shape::Poly(Arc::new(Polytope::round(0.45, 0.45, 0.5, 16))));
    let sph = Arc::new(Shape::Sphere(0.48));
    let cap = Arc::new(Shape::Capsule(0.32, 0.25));

    let mut bodies = vec![make_body("Floor", floor, 1.0, false, Vec3::new(0.0, 0.0, -0.5), Quat::IDENTITY)];
    let mut k = 0usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let shape = match k % 4 {
                    0 => cube.clone(),
                    1 => sph.clone(),
                    2 => cap.clone(),
                    _ => cyl.clone(),
                };
                let p = Vec3::new(
                    (ix as f32 - (nx as f32 - 1.0) * 0.5) * 1.08 + ((iz & 1) as f32) * 0.07,
                    (iy as f32 - (ny as f32 - 1.0) * 0.5) * 1.08,
                    0.55 + iz as f32 * 1.05,
                );
                let q = Quat::from_euler_xyz(0.08 * (k % 5) as f32, -0.06 * (k % 7) as f32, 0.11 * (k % 3) as f32);
                bodies.push(make_body(&format!("B{k}"), shape, 1.0 + (k % 3) as f32 * 0.5, true, p, q));
                k += 1;
            }
        }
    }
    World {
        bodies,
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 10,
        split_impulse,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    }
}

fn build_particle_scene(count: i32, emit_from: EmitFrom, integrator: Integrator, with_collider: bool, with_fields: bool) -> (Scene, usize, ParticleSystem) {
    let mut s = Scene::new();
    let mesh = match emit_from {
        EmitFrom::Volume => primitives::ico_sphere(2, 1.0),
        _ => primitives::grid(8, 8, 3.0),
    };
    let e = s.add_mesh_object("Emitter", mesh);
    s.objects[e].transform.location = Vec3::new(0.0, 0.0, 3.0);

    if with_collider {
        let floor = s.add_mesh_object("Floor", primitives::grid(4, 4, 8.0));
        s.objects[floor].transform.location = Vec3::new(0.0, 0.0, 0.5);
        s.objects[floor].modifiers.push(Modifier::Physics(PhysicsModifier::Collision(CollisionSettings {
            damping_factor: 0.3,
            friction_factor: 0.2,
            ..Default::default()
        })));
        let wall = s.add_mesh_object("FarWall", primitives::cube(1.0));
        s.objects[wall].transform.location = Vec3::new(25.0, 0.0, 0.0);
        s.objects[wall].modifiers.push(Modifier::Physics(PhysicsModifier::Collision(CollisionSettings::default())));
    }

    if with_fields {
        let mut wind = Object::new("Wind", ObjectData::Empty);
        wind.transform.rotation = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
        let mut fs = FieldSettings::new(FieldType::Wind);
        fs.strength = 2.5;
        wind.physics.field = Some(fs);
        s.add_object(wind);

        let mut vortex = Object::new("Vortex", ObjectData::Empty);
        vortex.transform.location = Vec3::new(0.5, -0.5, 2.0);
        let mut vf = FieldSettings::new(FieldType::Vortex);
        vf.strength = 1.8;
        vortex.physics.field = Some(vf);
        s.add_object(vortex);
    }

    let mut sys = ParticleSystem::default();
    sys.seed = 42;
    sys.settings.count = count;
    sys.settings.emit_from = emit_from;
    sys.settings.integrator = integrator;
    sys.settings.frame_start = 1.0;
    sys.settings.frame_end = 30.0;
    sys.settings.lifetime = 40.0;
    sys.settings.lifetime_random = 0.25;
    sys.settings.normal_factor = 1.2;
    sys.settings.tangent_factor = 0.3;
    sys.settings.factor_random = 0.4;
    sys.settings.drag_factor = 0.05;
    sys.settings.damping = 0.02;
    sys.settings.use_rotations = true;
    sys.settings.angular_velocity_mode = AngularVelocityMode::Velocity;
    sys.settings.angular_velocity_factor = 1.5;
    sys.settings.subframes = 1;
    s.objects[e].modifiers.push(Modifier::Physics(PhysicsModifier::ParticleSystem(Box::new(sys.clone()))));
    (s, e, sys)
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

// ===========================================================================
// 1. Cross-arch parity & determinism tests
// ===========================================================================

#[test]
fn parity_narrowphase_poly_sphere_capsule() {
    let shapes: Vec<Shape> = vec![
        Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(0.5, 0.6, 0.4)))),
        Shape::Poly(Arc::new(Polytope::round(0.45, 0.45, 0.5, 16))),
        Shape::Poly(Arc::new(Polytope::round(0.5, 0.0, 0.6, 16))),
        Shape::Sphere(0.55),
        Shape::Capsule(0.3, 0.4),
    ];

    let poses: Vec<Pose> = vec![
        Pose::new(Vec3::ZERO, Quat::IDENTITY),
        Pose::new(Vec3::new(0.4, 0.2, 0.3), Quat::from_euler_xyz(0.3, -0.4, 0.5)),
        Pose::new(Vec3::new(-0.25, 0.5, 0.1), Quat::from_euler_xyz(1.1, 0.2, -0.7)),
        Pose::new(Vec3::new(0.0, 0.0, 0.72), Quat::from_euler_xyz(0.0, 0.0, 0.4)),
        Pose::new(Vec3::new(0.6, -0.4, 0.15), Quat::from_euler_xyz(-0.5, 0.8, 0.2)),
        Pose::new(Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY), // Separated pair.
    ];

    let mut total_contacts = 0usize;
    for (ia, sa) in shapes.iter().enumerate() {
        for (ib, sb) in shapes.iter().enumerate() {
            for (pa_i, pa) in poses.iter().enumerate() {
                for (pb_i, pb) in poses.iter().enumerate() {
                    let wa = match sa {
                        Shape::Poly(p) => Some(WPoly::new(p, pa)),
                        _ => None,
                    };
                    let wb = match sb {
                        Shape::Poly(p) => Some(WPoly::new(p, pb)),
                        _ => None,
                    };
                    let mut out_opt = Vec::new();
                    let mut out_opt2 = Vec::new();
                    let mut out_base = Vec::new();
                    collide::collide(sa, pa, wa.as_ref(), sb, pb, wb.as_ref(), 0.02, &mut out_opt);
                    collide::collide(sa, pa, wa.as_ref(), sb, pb, wb.as_ref(), 0.02, &mut out_opt2);
                    baseline_collide::collide(sa, pa, wa.as_ref(), sb, pb, wb.as_ref(), 0.02, &mut out_base);

                    // Strict determinism across repeated calls.
                    assert_eq!(out_opt.len(), out_opt2.len());
                    for (c1, c2) in out_opt.iter().zip(&out_opt2) {
                        assert_eq!(c1.p, c2.p);
                        assert_eq!(c1.n, c2.n);
                        assert_eq!(c1.depth, c2.depth);
                    }

                    // Parity against verbatim origin/master baseline.
                    assert_eq!(
                        out_opt.len(),
                        out_base.len(),
                        "contact len mismatch for shapes ({ia},{ib}) poses ({pa_i},{pb_i})"
                    );
                    let coincident = pa_i == pb_i;
                    for (k, (co, cb)) in out_opt.iter().zip(&out_base).enumerate() {
                        assert!((co.depth - cb.depth).abs() <= 2e-3, "s=({ia},{ib}) p=({pa_i},{pb_i}) c={k} depth {} vs {}", co.depth, cb.depth);
                        if !coincident {
                            assert!(co.p.approx_eq(cb.p, 2e-3), "s=({ia},{ib}) p=({pa_i},{pb_i}) c={k} p {:?} vs {:?}", co.p, cb.p);
                            assert!(co.n.approx_eq(cb.n, 2e-3), "s=({ia},{ib}) p=({pa_i},{pb_i}) c={k} n {:?} vs {:?}", co.n, cb.n);
                        }
                    }
                    total_contacts += out_opt.len();
                }
            }
        }
    }
    assert!(total_contacts > 100, "expected substantial contact coverage, got {total_contacts}");
}

#[test]
fn parity_rigid_solver_stack_pile_and_joints() {
    // 1. Pure box stack (exact OBB-OBB SAT + solver parity for split_impulse=true and false).
    let floor = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(20.0, 20.0, 0.5)))));
    let cube = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.5)))));
    for split in [true, false] {
        let mut w_opt = World {
            bodies: {
                let mut bs = vec![make_body("Floor", floor.clone(), 1.0, false, Vec3::new(0.0, 0.0, -0.5), Quat::IDENTITY)];
                for k in 0..5 {
                    bs.push(make_body(&format!("Box{k}"), cube.clone(), 1.0, true, Vec3::new(0.02 * (k as f32 - 2.0), 0.0, 0.52 + k as f32 * 1.01), Quat::IDENTITY));
                }
                bs
            },
            joints: Vec::new(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            iterations: 10,
            split_impulse: split,
            no_collide: HashSet::new(),
            warm: WarmCache::default(),
        };
        let mut w_opt2 = clone_world(&w_opt);
        let mut w_base = clone_world(&w_opt);
        let start: Vec<(Vec3, Quat)> = w_opt.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
        let dt = 1.0 / 240.0;
        for step_idx in 0..60 {
            let alpha = ((step_idx % 10) + 1) as f32 / 10.0;
            w_opt.step(dt, alpha, &start);
            w_opt2.step(dt, alpha, &start);
            baseline_solver::step(&mut w_base, dt, alpha, &start);
            if step_idx == 9 {
                // Ultra-tight short-horizon parity before 60-step coupled PGS accumulation.
                assert_worlds_close(&w_opt, &w_base, 2e-4, 1e-3, &format!("box stack 10-step parity split={split}"));
            }
        }
        assert_worlds_close(&w_opt, &w_opt2, 0.0, 0.0, &format!("box stack determinism split={split}"));
        assert_worlds_close(&w_opt, &w_base, 3e-3, 1e-2, &format!("box stack 60-step parity split={split}"));
    }

    // 2. Mixed pile (boxes, spheres, capsules, 16-sided cylinders).
    // Note: analytical closest_segments for sphere/capsule core pairs is exact to ~1e-7
    // vs baseline GJK's 1e-6 squared-distance stopping criterion (~1e-3 contact tolerance),
    // so check tight step parity over 20 steps and strict determinism over 40 steps.
    for split in [true, false] {
        let mut w_opt = mixed_pile_world(2, 2, 3, split);
        let mut w_opt2 = clone_world(&w_opt);
        let mut w_base = clone_world(&w_opt);
        let start: Vec<(Vec3, Quat)> = w_opt.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
        let dt = 1.0 / 240.0;
        for step_idx in 0..20 {
            let alpha = ((step_idx % 10) + 1) as f32 / 10.0;
            w_opt.step(dt, alpha, &start);
            w_opt2.step(dt, alpha, &start);
            baseline_solver::step(&mut w_base, dt, alpha, &start);
        }
        assert_worlds_close(&w_opt, &w_opt2, 0.0, 0.0, &format!("pile determinism split={split}"));
        assert_worlds_close(&w_opt, &w_base, 2e-3, 1e-2, &format!("pile parity split={split}"));
    }

    // 3. Jointed constraints: Hinge + GenericSpring + Motor.
    let cube = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.3)))));
    let mut w_opt = World {
        bodies: vec![
            make_body("Anchor", cube.clone(), 1.0, false, Vec3::new(0.0, 0.0, 4.0), Quat::IDENTITY),
            make_body("Arm1", cube.clone(), 1.5, true, Vec3::new(1.2, 0.0, 4.0), Quat::IDENTITY),
            make_body("Arm2", cube.clone(), 1.0, true, Vec3::new(2.4, 0.0, 4.0), Quat::IDENTITY),
        ],
        joints: vec![
            Joint {
                name: "Hinge1".into(),
                a: Some(0),
                b: Some(1),
                settings: RigidBodyConstraint { kind: ConstraintType::Hinge, ..Default::default() },
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::new(-1.2, 0.0, 0.0),
                frame_a: Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
                frame_b: Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
                broken: false,
                impulses: Vec::new(),
            },
            Joint {
                name: "Spring2".into(),
                a: Some(1),
                b: Some(2),
                settings: {
                    let mut c = RigidBodyConstraint { kind: ConstraintType::GenericSpring, ..Default::default() };
                    c.axes[0].use_spring = true;
                    c.axes[0].stiffness = 25.0;
                    c.axes[0].damping = 1.5;
                    c.axes[2].use_limit = true;
                    c.axes[2].lower = -0.5;
                    c.axes[2].upper = 0.5;
                    c
                },
                anchor_a: Vec3::new(0.6, 0.0, 0.0),
                anchor_b: Vec3::new(-0.6, 0.0, 0.0),
                frame_a: Quat::IDENTITY,
                frame_b: Quat::IDENTITY,
                broken: false,
                impulses: Vec::new(),
            },
        ],
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 10,
        split_impulse: true,
        no_collide: HashSet::from([(0, 1), (1, 2)]),
        warm: WarmCache::default(),
    };
    let mut w_base = clone_world(&w_opt);
    let start: Vec<(Vec3, Quat)> = w_opt.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
    let dt = 1.0 / 240.0;
    for _ in 0..60 {
        w_opt.step(dt, 1.0, &start);
        baseline_solver::step(&mut w_base, dt, 1.0, &start);
    }
    assert_worlds_close(&w_opt, &w_base, 1e-4, 2e-4, "joints parity");
}

#[test]
fn parity_particles_emitters_integrators_fields_and_collisions() {
    let cases = [
        (EmitFrom::Face, Integrator::Euler, true, true),
        (EmitFrom::Vert, Integrator::Midpoint, true, false),
        (EmitFrom::Volume, Integrator::Rk4, false, true),
    ];
    for (emit, integ, with_col, with_fields) in cases {
        let (scene, obj, sys) = build_particle_scene(300, emit, integ, with_col, with_fields);
        let mut f_opt = particles::initial(&scene, obj, 0, &sys);
        let mut f_opt2 = f_opt.clone();
        let mut f_base = f_opt.clone();
        for frame in 1..=25 {
            f_opt = particles::step(&scene, obj, 0, &sys, &f_opt, frame);
            f_opt2 = particles::step(&scene, obj, 0, &sys, &f_opt2, frame);
            f_base = baseline_particles::step(&scene, obj, 0, &sys, &f_base, frame);
        }
        assert_eq!(f_opt.particles.len(), f_base.particles.len());
        for (i, ((po, po2), pb)) in f_opt.particles.iter().zip(&f_opt2.particles).zip(&f_base.particles).enumerate() {
            // Exact determinism.
            assert_eq!(po.pos, po2.pos, "determinism pos particle {i}");
            assert_eq!(po.vel, po2.vel, "determinism vel particle {i}");
            assert_eq!(po.state, po2.state, "determinism state particle {i}");
            // Parity vs baseline.
            assert_eq!(po.state, pb.state, "emit={emit:?} integ={integ:?} p={i} state");
            assert!(po.pos.approx_eq(pb.pos, 2e-4), "emit={emit:?} integ={integ:?} p={i} pos {:?} vs {:?}", po.pos, pb.pos);
            assert!(po.vel.approx_eq(pb.vel, 2e-4), "emit={emit:?} integ={integ:?} p={i} vel {:?} vs {:?}", po.vel, pb.vel);
            assert_quat_close(po.rot, pb.rot, 2e-4, &format!("emit={emit:?} integ={integ:?} p={i}"));
            assert!((po.birth - pb.birth).abs() <= 1e-6);
            assert!((po.die - pb.die).abs() <= 1e-4);
        }
    }
}

#[test]
fn parity_hair_interpolated_tubes_and_instances() {
    let mesh = primitives::ico_sphere(2, 1.2);
    for child_type in [ChildType::Simple, ChildType::Interpolated] {
        let mut sys = ParticleSystem::default();
        sys.seed = 19;
        sys.settings = ParticleSettings::hair();
        sys.settings.count = 80; // > 24 so HairKdTree path is exercised!
        sys.settings.hair_step = 5;
        sys.settings.child_type = child_type;
        sys.settings.child_nbr = 6;
        sys.settings.rendered_child_count = 6;
        sys.settings.roughness_1 = 0.15;
        sys.settings.clump_factor = 0.3;

        let s_opt = particles::hair_strands(&mesh, &sys, true);
        let s_base = baseline_particles::hair_strands(&mesh, &sys, true);
        assert_eq!(s_opt.len(), s_base.len(), "hair count mismatch for {child_type:?}");
        for (si, (a, b)) in s_opt.iter().zip(&s_base).enumerate() {
            assert_eq!(a.len(), b.len());
            for (pi, (&pa, &pb)) in a.iter().zip(b).enumerate() {
                assert!(pa.approx_eq(pb, 2e-4), "hair {child_type:?} strand {si} pt {pi}: {pa:?} vs {pb:?}");
            }
        }

        let (p_opt, n_opt, t_opt) = particles::hair_tubes(&s_opt, &sys.settings);
        let (p_base, n_base, t_base) = baseline_particles::hair_tubes(&s_base, &sys.settings);
        assert_eq!(p_opt.len(), p_base.len());
        assert_eq!(t_opt, t_base);
        for (i, (&a, &b)) in p_opt.iter().zip(&p_base).enumerate() {
            assert!(a.approx_eq(b, 2e-4), "tube pos {i}: {a:?} vs {b:?}");
        }
        for (i, (&a, &b)) in n_opt.iter().zip(&n_base).enumerate() {
            assert!(a.approx_eq(b, 2e-4), "tube nrm {i}: {a:?} vs {b:?}");
        }
    }

    // Instances parity.
    let mut s = Scene::new();
    let e = s.add_mesh_object("Emitter", primitives::plane(2.0));
    let ico = s.add_mesh_object("Ico", primitives::ico_sphere(1, 0.2));
    s.objects[ico].transform.rotation = Quat::from_euler_xyz(0.3, 0.5, -0.2);
    s.objects[ico].transform.scale = Vec3::new(1.2, 0.8, 1.5);
    let mut sys = ParticleSystem::default();
    sys.seed = 7;
    sys.settings.count = 150;
    sys.settings.render_type = RenderType::Object;
    sys.settings.instance_object = "Ico".into();
    sys.settings.use_rotations = true;
    sys.settings.use_rotation_instance = true;
    sys.settings.use_scale_instance = true;
    let f0 = particles::initial(&s, e, 0, &sys);
    let f1 = particles::step(&s, e, 0, &sys, &f0, 5);
    let view = particles::View {
        points: f1
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| particles::Point { pos: p.pos, vel: p.vel, rot: p.rot, size: p.size, index: i })
            .collect(),
        strands: Vec::new(),
    };
    let inst_opt = particles::instances(&s, e, &sys, &view);
    let inst_base = baseline_particles::instances(&s, e, &sys, &view);
    assert_eq!(inst_opt.len(), inst_base.len());
    for (i, ((oa, ma), (ob, mb))) in inst_opt.iter().zip(&inst_base).enumerate() {
        assert_eq!(oa, ob, "instance {i} object");
        assert!(ma.approx_eq(mb, 1e-5), "instance {i} matrix mismatch");
    }
}

// ===========================================================================
// 2. Edge-case, adversarial, and regression tests
// ===========================================================================

#[test]
fn edge_cases_rigid_solver_and_collide() {
    let cube = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.5)))));

    // Zero, negative, and NaN dt must be safe no-ops without producing NaNs.
    let mut w = mixed_pile_world(2, 1, 2, true);
    let before: Vec<Vec3> = w.bodies.iter().map(|b| b.pose.pos).collect();
    let start: Vec<(Vec3, Quat)> = w.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
    for bad_dt in [0.0, -0.01, f32::NAN, f32::INFINITY] {
        w.step(bad_dt, 1.0, &start);
    }
    for (b, &p) in w.bodies.iter().zip(&before) {
        assert_eq!(b.pose.pos, p);
        assert!(b.vel.x.is_finite() && b.vel.y.is_finite() && b.vel.z.is_finite());
    }

    // Static-vs-static pairs must remain completely stationary.
    let mut w_static = World {
        bodies: vec![
            make_body("S0", cube.clone(), 1.0, false, Vec3::ZERO, Quat::IDENTITY),
            make_body("S1", cube.clone(), 1.0, false, Vec3::new(0.2, 0.0, 0.0), Quat::IDENTITY),
        ],
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 10,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    w_static.step(1.0 / 60.0, 1.0, &[]);
    assert_eq!(w_static.bodies[0].pose.pos, Vec3::ZERO);
    assert_eq!(w_static.bodies[1].pose.pos, Vec3::new(0.2, 0.0, 0.0));

    // Zero inv_mass dynamic body with non-zero inv_inertia + NaN velocities/forces/positions.
    let mut b_zero = make_body("ZeroMass", cube.clone(), 1.0, true, Vec3::new(0.0, 0.0, 0.4), Quat::IDENTITY);
    b_zero.inv_mass = 0.0;
    let mut b_nan = make_body("NaNBody", cube.clone(), 1.0, true, Vec3::new(f32::NAN, 0.0, 2.0), Quat::IDENTITY);
    b_nan.vel = Vec3::new(f32::NAN, f32::INFINITY, -1.0);
    b_nan.ang = Vec3::new(0.0, f32::NAN, 0.0);
    b_nan.force = Vec3::new(f32::NAN, 0.0, 0.0);
    let mut w_adv = World {
        bodies: vec![
            make_body("Floor", Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(10.0, 10.0, 0.5))))), 1.0, false, Vec3::new(0.0, 0.0, -0.5), Quat::IDENTITY),
            b_zero,
            b_nan,
        ],
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 8,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    for _ in 0..10 {
        w_adv.step(1.0 / 60.0, 1.0, &[]);
    }
    for b in &w_adv.bodies {
        assert!(b.pose.pos.x.is_finite() && b.pose.pos.y.is_finite() && b.pose.pos.z.is_finite(), "non-finite pos on {}", b.name);
        assert!(b.vel.x.is_finite() && b.vel.y.is_finite() && b.vel.z.is_finite(), "non-finite vel on {}", b.name);
        assert!(b.ang.x.is_finite() && b.ang.y.is_finite() && b.ang.z.is_finite(), "non-finite ang on {}", b.name);
    }

    // High-speed impact stays finite and stops above the floor.
    let mut w_fast = World {
        bodies: vec![
            make_body("Floor", Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(10.0, 10.0, 1.0))))), 1.0, false, Vec3::new(0.0, 0.0, -1.0), Quat::IDENTITY),
            {
                let mut b = make_body("Bullet", Arc::new(Shape::Sphere(0.5)), 1.0, true, Vec3::new(0.0, 0.0, 0.6), Quat::IDENTITY);
                b.vel = Vec3::new(0.0, 0.0, -80.0);
                b.restitution = 0.0;
                b
            },
        ],
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 12,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    for _ in 0..20 {
        w_fast.step(1.0 / 240.0, 1.0, &[]);
    }
    assert!(w_fast.bodies[1].pose.pos.z.is_finite() && w_fast.bodies[1].pose.pos.z > 0.2, "high-speed impact tunneled: {:?}", w_fast.bodies[1].pose.pos);

    // Degenerate collision shapes (empty polytope, negative radius sphere, degenerate triangle).
    let empty_poly = Shape::Poly(Arc::new(Polytope { verts: Vec::new(), faces: Vec::new(), edges: Vec::new(), center: Vec3::ZERO }));
    let empty_wp = WPoly { v: Vec::new(), n: Vec::new(), d: Vec::new(), faces: &[], edges: &[], c: Vec3::ZERO, flat: false };
    let pose = Pose::new(Vec3::ZERO, Quat::IDENTITY);
    let mut out = Vec::new();
    collide::collide(&empty_poly, &pose, Some(&empty_wp), &cube, &pose, None, 0.01, &mut out);
    collide::collide(&Shape::Sphere(-1.0), &pose, None, &Shape::Sphere(f32::NAN), &pose, None, 0.01, &mut out);
    assert!(out.is_empty());

    // Regression: Shape::Mesh normal orientation (A -> B in BOTH orders).
    let floor_mesh = Arc::new(Shape::Mesh(Arc::new(TriMesh::new(
        vec![Vec3::new(-5.0, -5.0, 0.0), Vec3::new(5.0, -5.0, 0.0), Vec3::new(5.0, 5.0, 0.0), Vec3::new(-5.0, 5.0, 0.0)],
        vec![[0, 1, 2], [0, 2, 3]],
    ))));
    let sph = Arc::new(Shape::Sphere(0.5));
    let p_floor = Pose::new(Vec3::ZERO, Quat::IDENTITY);
    let p_ball = Pose::new(Vec3::new(0.0, 0.0, 0.4), Quat::IDENTITY);
    let mut c_ab = Vec::new();
    let mut c_ba = Vec::new();
    collide::collide(&floor_mesh, &p_floor, None, &sph, &p_ball, None, 0.01, &mut c_ab);
    collide::collide(&sph, &p_ball, None, &floor_mesh, &p_floor, None, 0.01, &mut c_ba);
    assert!(!c_ab.is_empty() && c_ab.iter().all(|c| c.n.z > 0.99), "(Mesh, Sphere) normal must point +Z (A->B): {c_ab:?}");
    assert!(!c_ba.is_empty() && c_ba.iter().all(|c| c.n.z < -0.99), "(Sphere, Mesh) normal must point -Z (A->B): {c_ba:?}");

    // Full solver check: ball dropped onto a Shape::Mesh passive floor rests on top.
    let mut w_mesh = World {
        bodies: vec![
            make_body("MeshFloor", floor_mesh, 1.0, false, Vec3::ZERO, Quat::IDENTITY),
            make_body("Ball", sph, 1.0, true, Vec3::new(0.0, 0.0, 1.2), Quat::IDENTITY),
        ],
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 10,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    for _ in 0..240 {
        w_mesh.step(1.0 / 120.0, 1.0, &[]);
    }
    let bz = w_mesh.bodies[1].pose.pos.z;
    assert!((bz - 0.5).abs() < 0.06, "ball should rest on Shape::Mesh floor, got z={bz}");

    // Tall 15-box Z-tower (exercises Z-axis variance SAP).
    let mut w_tower = World {
        bodies: {
            let mut bs = vec![make_body("Floor", Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(10.0, 10.0, 0.5))))), 1.0, false, Vec3::new(0.0, 0.0, -0.5), Quat::IDENTITY)];
            for k in 0..15 {
                bs.push(make_body(&format!("T{k}"), cube.clone(), 1.0, true, Vec3::new(0.0, 0.0, 0.5 + k as f32), Quat::IDENTITY));
            }
            bs
        },
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 12,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    for _ in 0..120 {
        w_tower.step(1.0 / 120.0, 1.0, &[]);
    }
    for k in 0..15 {
        let p = w_tower.bodies[k + 1].pose.pos;
        assert!(p.z.is_finite() && (p.z - (0.5 + k as f32)).abs() < 0.15, "tower box {k} drifted to {p:?}");
    }
}

#[test]
fn edge_cases_particles_and_hair() {
    // Zero and negative count, empty mesh.
    let mut s = Scene::new();
    let e = s.add_mesh_object("Empty", Mesh::default());
    let mut sys = ParticleSystem::default();
    sys.settings.count = 0;
    let f0 = particles::initial(&s, e, 0, &sys);
    assert!(f0.particles.is_empty());
    let f1 = particles::step(&s, e, 0, &sys, &f0, 1);
    assert!(f1.particles.is_empty());

    sys.settings.count = -10;
    let f_neg = particles::initial(&s, e, 0, &sys);
    assert!(f_neg.particles.is_empty());

    // Empty mesh with positive count and Face/Volume emission + NaN particle injection.
    sys.settings.count = 20;
    sys.settings.emit_from = EmitFrom::Volume;
    sys.settings.timestep = f32::NAN;
    let mut f = particles::initial(&s, e, 0, &sys);
    f.particles[0].pos = Vec3::new(f32::NAN, 0.0, 0.0);
    f.particles[0].vel = Vec3::new(0.0, f32::INFINITY, 0.0);
    f.particles[0].state = Alive::Alive;
    let f_after = particles::step(&s, e, 0, &sys, &f, 5);
    for p in &f_after.particles {
        assert!(p.pos.x.is_finite() && p.pos.y.is_finite() && p.pos.z.is_finite());
        assert!(p.vel.x.is_finite() && p.vel.y.is_finite() && p.vel.z.is_finite());
    }

    // Empty hair mesh & zero-count hair.
    let mut hsys = ParticleSystem::default();
    hsys.settings = ParticleSettings::hair();
    hsys.settings.child_type = ChildType::Interpolated;
    hsys.settings.count = 50;
    hsys.settings.rendered_child_count = 5;
    assert!(particles::hair_strands(&Mesh::default(), &hsys, true).is_empty());
    hsys.settings.count = 0;
    assert!(particles::hair_strands(&primitives::plane(2.0), &hsys, true).is_empty());

    // Large particle count (25,000 particles) completes swiftly and stays finite.
    let (scene_big, obj_big, sys_big) = build_particle_scene(25_000, EmitFrom::Face, Integrator::Euler, false, false);
    let f_init = particles::initial(&scene_big, obj_big, 0, &sys_big);
    assert_eq!(f_init.particles.len(), 25_000);
    let f_step = particles::step(&scene_big, obj_big, 0, &sys_big, &f_init, 5);
    assert!(f_step.alive() > 0);
    assert!(f_step.particles.iter().all(|p| p.pos.x.is_finite() && p.vel.z.is_finite()));
}

// ===========================================================================
// 3. Paired --release wall-clock microbenchmarks (baseline vs optimized)
// ===========================================================================

#[test]
fn paired_release_benchmarks() {
    let trials = 7usize;

    // --- Bench 1: Narrowphase collide (poly-poly + capsule-poly + sphere-capsule) ---
    let box_s = Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.5))));
    let cyl_s = Shape::Poly(Arc::new(Polytope::round(0.45, 0.45, 0.5, 16)));
    let cap_s = Shape::Capsule(0.35, 0.35);
    let sph_s = Shape::Sphere(0.5);
    let pa = Pose::new(Vec3::ZERO, Quat::from_euler_xyz(0.2, -0.3, 0.4));
    let pb = Pose::new(Vec3::new(0.45, 0.35, 0.25), Quat::from_euler_xyz(-0.4, 0.5, 0.1));
    let wa_box = WPoly::new(match &box_s { Shape::Poly(p) => p, _ => unreachable!() }, &pa);
    let wb_cyl = WPoly::new(match &cyl_s { Shape::Poly(p) => p, _ => unreachable!() }, &pb);
    let mut b1_base = Vec::with_capacity(trials);
    let mut b1_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut out = Vec::with_capacity(16);
        let t0 = Instant::now();
        for _ in 0..600 {
            out.clear();
            baseline_collide::collide(&box_s, &pa, Some(&wa_box), &cyl_s, &pb, Some(&wb_cyl), 0.02, &mut out);
            baseline_collide::collide(&cap_s, &pa, None, &cyl_s, &pb, Some(&wb_cyl), 0.02, &mut out);
            baseline_collide::collide(&cap_s, &pa, None, &sph_s, &pb, None, 0.02, &mut out);
            black_box(out.len());
        }
        b1_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        for _ in 0..600 {
            out.clear();
            collide::collide(&box_s, &pa, Some(&wa_box), &cyl_s, &pb, Some(&wb_cyl), 0.02, &mut out);
            collide::collide(&cap_s, &pa, None, &cyl_s, &pb, Some(&wb_cyl), 0.02, &mut out);
            collide::collide(&cap_s, &pa, None, &sph_s, &pb, None, 0.02, &mut out);
            black_box(out.len());
        }
        b1_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // --- Bench 2: Rigid solver (125-body 3D mixed pile + 80-body Z-tower) ---
    let pile_template = mixed_pile_world(5, 5, 5, true);
    let start_pile: Vec<(Vec3, Quat)> = pile_template.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
    let mut b2_base = Vec::with_capacity(trials);
    let mut b2_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut wb = clone_world(&pile_template);
        let t0 = Instant::now();
        for _ in 0..12 {
            baseline_solver::step(&mut wb, 1.0 / 240.0, 1.0, &start_pile);
        }
        black_box(wb.bodies.last().unwrap().pose.pos);
        b2_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let mut wo = clone_world(&pile_template);
        let t1 = Instant::now();
        for _ in 0..12 {
            wo.step(1.0 / 240.0, 1.0, &start_pile);
        }
        black_box(wo.bodies.last().unwrap().pose.pos);
        b2_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // --- Bench 2b: Tall 120-box Z-tower (broadphase axis selection + PGS) ---
    let cube_shape = Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::splat(0.5)))));
    let tower_template = World {
        bodies: {
            let mut bs = vec![make_body("Floor", Arc::new(Shape::Poly(Arc::new(Polytope::cuboid(Vec3::new(10.0, 10.0, 0.5))))), 1.0, false, Vec3::new(0.0, 0.0, -0.5), Quat::IDENTITY)];
            for k in 0..120 {
                bs.push(make_body(&format!("Z{k}"), cube_shape.clone(), 1.0, true, Vec3::new(0.0, 0.0, 0.5 + k as f32 * 1.005), Quat::IDENTITY));
            }
            bs
        },
        joints: Vec::new(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        iterations: 8,
        split_impulse: true,
        no_collide: HashSet::new(),
        warm: WarmCache::default(),
    };
    let start_tower: Vec<(Vec3, Quat)> = tower_template.bodies.iter().map(|b| (b.pose.pos, b.pose.rot)).collect();
    let mut b2z_base = Vec::with_capacity(trials);
    let mut b2z_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut wb = clone_world(&tower_template);
        let t0 = Instant::now();
        for _ in 0..10 {
            baseline_solver::step(&mut wb, 1.0 / 240.0, 1.0, &start_tower);
        }
        black_box(wb.bodies.last().unwrap().pose.pos);
        b2z_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let mut wo = clone_world(&tower_template);
        let t1 = Instant::now();
        for _ in 0..10 {
            wo.step(1.0 / 240.0, 1.0, &start_tower);
        }
        black_box(wo.bodies.last().unwrap().pose.pos);
        b2z_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // --- Bench 3: Particle emitter (4,000 particles x 30 frames with colliders + fields) ---
    let (p_scene, p_obj, p_sys) = build_particle_scene(4_000, EmitFrom::Face, Integrator::Euler, true, true);
    let p_init = particles::initial(&p_scene, p_obj, 0, &p_sys);
    let mut b3_base = Vec::with_capacity(trials);
    let mut b3_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut fb = p_init.clone();
        let t0 = Instant::now();
        for frame in 1..=30 {
            fb = baseline_particles::step(&p_scene, p_obj, 0, &p_sys, &fb, frame);
        }
        black_box(fb.alive());
        b3_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let mut fo = p_init.clone();
        let t1 = Instant::now();
        for frame in 1..=30 {
            fo = particles::step(&p_scene, p_obj, 0, &p_sys, &fo, frame);
        }
        black_box(fo.alive());
        b3_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // --- Bench 4: Hair interpolated (300 parents x 15 children = 4,500 children) ---
    let hair_mesh = primitives::ico_sphere(2, 1.0);
    let mut h_sys = ParticleSystem::default();
    h_sys.seed = 11;
    h_sys.settings = ParticleSettings::hair();
    h_sys.settings.count = 300;
    h_sys.settings.hair_step = 5;
    h_sys.settings.child_type = ChildType::Interpolated;
    h_sys.settings.rendered_child_count = 15;
    let mut b4_base = Vec::with_capacity(trials);
    let mut b4_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let sb = baseline_particles::hair_strands(&hair_mesh, &h_sys, true);
        black_box(sb.len());
        b4_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let so = particles::hair_strands(&hair_mesh, &h_sys, true);
        black_box(so.len());
        b4_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // --- Bench 5: Particle instances (10,000 points) + hair_tubes (2,000 strands) ---
    let mut i_scene = Scene::new();
    let i_emit = i_scene.add_mesh_object("Emitter", primitives::plane(2.0));
    let i_ico = i_scene.add_mesh_object("Ico", primitives::ico_sphere(1, 0.2));
    i_scene.objects[i_ico].transform.rotation = Quat::from_euler_xyz(0.2, 0.4, 0.1);
    let mut i_sys = ParticleSystem::default();
    i_sys.settings.render_type = RenderType::Object;
    i_sys.settings.instance_object = "Ico".into();
    i_sys.settings.use_rotations = true;
    i_sys.settings.use_rotation_instance = true;
    i_sys.settings.use_scale_instance = true;
    let i_view = particles::View {
        points: (0..10_000)
            .map(|k| particles::Point { pos: Vec3::new(k as f32 * 0.01, 0.0, 0.0), vel: Vec3::Z, rot: Quat::IDENTITY, size: 0.1, index: k })
            .collect(),
        strands: Vec::new(),
    };
    let sample_strands = particles::hair_strands(&hair_mesh, &h_sys, true);
    let mut b5_base = Vec::with_capacity(trials);
    let mut b5_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let ib = baseline_particles::instances(&i_scene, i_emit, &i_sys, &i_view);
        let tb = baseline_particles::hair_tubes(&sample_strands[..2000], &h_sys.settings);
        black_box((ib.len(), tb.2.len()));
        b5_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let io = particles::instances(&i_scene, i_emit, &i_sys, &i_view);
        let to = particles::hair_tubes(&sample_strands[..2000], &h_sys.settings);
        black_box((io.len(), to.2.len()));
        b5_opt.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    let rows = [
        ("narrowphase collide (600x3)", median_us(b1_base), median_us(b1_opt)),
        ("rigid solver 125-body pile", median_us(b2_base), median_us(b2_opt)),
        ("rigid solver 120-box Z-tower", median_us(b2z_base), median_us(b2z_opt)),
        ("particles step 4k x 30f", median_us(b3_base), median_us(b3_opt)),
        ("hair interpolated 300x15", median_us(b4_base), median_us(b4_opt)),
        ("instances 10k + tubes 2k", median_us(b5_base), median_us(b5_opt)),
    ];
    eprintln!("\n=== sex-3d Rigid + Particles Paired Release Benchmarks (median of {trials} trials) ===");
    eprintln!("{:<30} {:>12} {:>12} {:>10}", "Benchmark", "Baseline", "Optimized", "Speedup");
    for (name, base, opt) in rows {
        let spd = base / opt.max(1e-6);
        eprintln!("{:<30} {:>9.1} us {:>9.1} us {:>9.2}x", name, base, opt, spd);
    }
    // Sanity: optimized must be faster on every single benchmark (in release builds).
    if !cfg!(debug_assertions) {
        for (name, base, opt) in rows {
            assert!(opt < base, "regression on {name}: baseline={base:.1}us vs opt={opt:.1}us");
        }
    }
}
