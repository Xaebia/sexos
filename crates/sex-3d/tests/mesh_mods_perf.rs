// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired release benchmark suite for
//! `crates/sex-3d` core mesh (`mesh.rs`), modifiers (`modifiers.rs`),
//! edit-mode operators (`ops2/misc.rs`), and geometry node meshops
//! (`geometry/meshops.rs`).

use sex_3d::geometry::{self, EvalOptions, SocketValue};
use sex_3d::math::{Vec2, Vec3};
use sex_3d::mesh::{AttrDomain, Face, HalfEdge, HalfEdgeMesh, Mesh, Tri, NONE};
use sex_3d::modifiers::{self, apply_stack, Modifier};
use sex_3d::nodes::{Prop, Value};
use sex_3d::ops2::{self, Selection};
use sex_3d::primitives;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim origin/master baseline implementations for cross-arch parity & bench
// ---------------------------------------------------------------------------

mod baseline {
    use super::*;

    fn ekey(a: u32, b: u32) -> (u32, u32) {
        if a < b { (a, b) } else { (b, a) }
    }

    fn ek(a: u32, b: u32) -> [u32; 2] {
        if a < b { [a, b] } else { [b, a] }
    }

    pub fn edges(m: &Mesh) -> Vec<[u32; 2]> {
        let mut seen = HashMap::new();
        let mut out = Vec::new();
        let mut push = |a: u32, b: u32| {
            let k = if a < b { (a, b) } else { (b, a) };
            if a != b && seen.insert(k, ()).is_none() {
                out.push([k.0, k.1]);
            }
        };
        for f in &m.faces {
            for (a, b) in f.edges() {
                push(a, b);
            }
        }
        for e in &m.loose_edges {
            push(e[0], e[1]);
        }
        out
    }

    fn face_normal(m: &Mesh, f: usize) -> Vec3 {
        let face = &m.faces[f];
        let mut n = Vec3::ZERO;
        for (a, b) in face.edges() {
            let (p, q) = (m.positions[a as usize], m.positions[b as usize]);
            n.x += (p.y - q.y) * (p.z + q.z);
            n.y += (p.z - q.z) * (p.x + q.x);
            n.z += (p.x - q.x) * (p.y + q.y);
        }
        n.normalize()
    }

    fn ear_clip(pos: &[Vec3], verts: &[u32], normal: Vec3) -> Vec<[u16; 3]> {
        let n = verts.len();
        let u = normal.any_orthonormal();
        let v = normal.cross(u);
        let pts: Vec<Vec2> = verts.iter().map(|&i| Vec2::new(pos[i as usize].dot(u), pos[i as usize].dot(v))).collect();
        let cross = |a: Vec2, b: Vec2, c: Vec2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        let mut idx: Vec<u16> = (0..n as u16).collect();
        let mut out = Vec::with_capacity(n - 2);
        let mut guard = 0;
        while idx.len() > 3 && guard < n * n {
            guard += 1;
            let m = idx.len();
            let mut clipped = false;
            for i in 0..m {
                let (ia, ib, ic) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
                let (a, b, c) = (pts[ia as usize], pts[ib as usize], pts[ic as usize]);
                if cross(a, b, c) <= 1e-12 {
                    continue;
                }
                let inside = idx.iter().any(|&j| {
                    if j == ia || j == ib || j == ic {
                        return false;
                    }
                    let p = pts[j as usize];
                    cross(a, b, p) > 0.0 && cross(b, c, p) > 0.0 && cross(c, a, p) > 0.0
                });
                if !inside {
                    out.push([ia, ib, ic]);
                    idx.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                break;
            }
        }
        for i in 1..idx.len().saturating_sub(1) {
            out.push([idx[0], idx[i], idx[i + 1]]);
        }
        out
    }

    pub fn triangulate(m: &Mesh) -> Vec<Tri> {
        let mut out = Vec::with_capacity(m.faces.len() * 2);
        for (fi, f) in m.faces.iter().enumerate() {
            let n = f.verts.len();
            if n < 3 {
                continue;
            }
            if n == 3 {
                out.push(Tri { verts: [f.verts[0], f.verts[1], f.verts[2]], face: fi as u32, corners: [0, 1, 2] });
                continue;
            }
            if n == 4 {
                let p: Vec<Vec3> = f.verts.iter().map(|&v| m.positions[v as usize]).collect();
                let (c0, c1, c2, c3) = if p[0].distance(p[2]) <= p[1].distance(p[3]) { (0, 1, 2, 3) } else { (1, 2, 3, 0) };
                out.push(Tri { verts: [f.verts[c0], f.verts[c1], f.verts[c2]], face: fi as u32, corners: [c0 as u16, c1 as u16, c2 as u16] });
                out.push(Tri { verts: [f.verts[c0], f.verts[c2], f.verts[c3]], face: fi as u32, corners: [c0 as u16, c2 as u16, c3 as u16] });
                continue;
            }
            for c in ear_clip(&m.positions, &f.verts, face_normal(m, fi)) {
                out.push(Tri { verts: c.map(|i| f.verts[i as usize]), face: fi as u32, corners: c });
            }
        }
        out
    }

    pub fn volume(m: &Mesh) -> f32 {
        let mut v = 0.0;
        for t in triangulate(m) {
            let [a, b, c] = t.verts.map(|i| m.positions[i as usize]);
            v += a.dot(b.cross(c));
        }
        v / 6.0
    }

    pub fn vertex_normals(m: &Mesh) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; m.positions.len()];
        for t in triangulate(m) {
            let [a, b, c] = t.verts.map(|i| m.positions[i as usize]);
            let fn_ = (b - a).cross(c - a);
            for &v in &t.verts {
                n[v as usize] += fn_;
            }
        }
        n.into_iter().map(Vec3::normalize).collect()
    }

    pub fn weld(m: &mut Mesh, dist: f32) -> usize {
        let cell = dist.max(1e-12);
        let key = |p: Vec3| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64, (p.z / cell).floor() as i64);
        let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        let mut remap = vec![0u32; m.positions.len()];
        let mut kept: Vec<Vec3> = Vec::new();
        for (i, &p) in m.positions.iter().enumerate() {
            let k = key(p);
            let mut found = None;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(list) = grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                            for &j in list {
                                if kept[j as usize].distance(p) <= dist {
                                    found = Some(j);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            remap[i] = match found {
                Some(j) => j,
                None => {
                    kept.push(p);
                    let j = (kept.len() - 1) as u32;
                    grid.entry(k).or_default().push(j);
                    j
                }
            };
        }
        let removed = m.positions.len() - kept.len();
        m.positions = kept;
        m.remap_vertices(&remap);
        removed
    }

    pub fn half_edges_build(m: &Mesh) -> HalfEdgeMesh {
        let mut hes = Vec::new();
        let mut face_start = Vec::with_capacity(m.faces.len());
        let mut vertex_out = vec![NONE; m.positions.len()];
        let mut dir: HashMap<(u32, u32), u32> = HashMap::new();
        let mut non_manifold = 0;
        for (fi, f) in m.faces.iter().enumerate() {
            let start = hes.len() as u32;
            face_start.push(start);
            let n = f.verts.len() as u32;
            for c in 0..n {
                let h = start + c;
                hes.push(HalfEdge {
                    origin: f.verts[c as usize],
                    twin: NONE,
                    next: start + (c + 1) % n,
                    prev: start + (c + n - 1) % n,
                    face: fi as u32,
                });
                let a = f.verts[c as usize];
                let b = f.verts[((c + 1) % n) as usize];
                if dir.insert((a, b), h).is_some() {
                    non_manifold += 1;
                }
                if vertex_out[a as usize] == NONE {
                    vertex_out[a as usize] = h;
                }
            }
        }
        for h in 0..hes.len() {
            let a = hes[h].origin;
            let b = hes[hes[h].next as usize].origin;
            if let Some(&t) = dir.get(&(b, a)) {
                hes[h].twin = t;
            }
        }
        for h in 0..hes.len() {
            if hes[h].twin == NONE {
                vertex_out[hes[h].origin as usize] = h as u32;
            }
        }
        HalfEdgeMesh { half_edges: hes, face_start, vertex_out, non_manifold_edges: non_manifold }
    }

    struct SubEdge {
        v: [u32; 2],
        faces: [u32; 2],
        count: u32,
    }

    pub fn subdivide_once(m: &Mesh, simple: bool) -> Mesh {
        let nv = m.positions.len();
        let pos = &m.positions;
        let mut edge_index: HashMap<(u32, u32), u32> = HashMap::with_capacity(m.faces.len() * 2);
        let mut edges: Vec<SubEdge> = Vec::with_capacity(m.faces.len() * 2);
        let mut corner_edge: Vec<u32> = Vec::new();
        let mut face_offset: Vec<usize> = Vec::with_capacity(m.faces.len());
        let mut edge_of = |a: u32, b: u32, edges: &mut Vec<SubEdge>| -> u32 {
            *edge_index.entry(ekey(a, b)).or_insert_with(|| {
                edges.push(SubEdge { v: [a, b], faces: [u32::MAX; 2], count: 0 });
                (edges.len() - 1) as u32
            })
        };
        for (fi, f) in m.faces.iter().enumerate() {
            face_offset.push(corner_edge.len());
            for (a, b) in f.edges() {
                let e = edge_of(a, b, &mut edges);
                let se = &mut edges[e as usize];
                if se.count < 2 {
                    se.faces[se.count as usize] = fi as u32;
                }
                se.count += 1;
                corner_edge.push(e);
            }
        }
        let loose: Vec<u32> = m.loose_edges.iter().map(|e| edge_of(e[0], e[1], &mut edges)).collect();
        let face_pts: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_center(f)).collect();
        let edge_pts: Vec<Vec3> = edges
            .iter()
            .map(|e| {
                let mid = (pos[e.v[0] as usize] + pos[e.v[1] as usize]) * 0.5;
                if !simple && e.count == 2 {
                    (mid * 2.0 + face_pts[e.faces[0] as usize] + face_pts[e.faces[1] as usize]) * 0.25
                } else {
                    mid
                }
            })
            .collect();
        let vert_pts: Vec<Vec3> = if simple {
            pos.clone()
        } else {
            let mut face_sum = vec![Vec3::ZERO; nv];
            let mut face_n = vec![0u32; nv];
            let mut mid_sum = vec![Vec3::ZERO; nv];
            let mut edge_n = vec![0u32; nv];
            let mut sharp_sum = vec![Vec3::ZERO; nv];
            let mut sharp_n = vec![0u32; nv];
            for (fi, f) in m.faces.iter().enumerate() {
                for &v in &f.verts {
                    face_sum[v as usize] += face_pts[fi];
                    face_n[v as usize] += 1;
                }
            }
            for e in &edges {
                let [a, b] = [e.v[0] as usize, e.v[1] as usize];
                let mid = (pos[a] + pos[b]) * 0.5;
                mid_sum[a] += mid;
                mid_sum[b] += mid;
                edge_n[a] += 1;
                edge_n[b] += 1;
                if e.count != 2 {
                    sharp_sum[a] += pos[b];
                    sharp_sum[b] += pos[a];
                    sharp_n[a] += 1;
                    sharp_n[b] += 1;
                }
            }
            (0..nv)
                .map(|v| {
                    let p = pos[v];
                    if face_n[v] == 0 {
                        p
                    } else if sharp_n[v] == 0 {
                        let n = face_n[v] as f32;
                        let f = face_sum[v] / n;
                        let r = mid_sum[v] / edge_n[v] as f32;
                        (f + r * 2.0 + p * (n - 3.0)) / n
                    } else if sharp_n[v] == 2 && face_n[v] >= 2 {
                        (p * 6.0 + sharp_sum[v]) / 8.0
                    } else {
                        p
                    }
                })
                .collect()
        };
        let ne = edges.len() as u32;
        let mut out = Mesh::new();
        out.positions = vert_pts;
        out.positions.extend_from_slice(&edge_pts);
        out.positions.extend_from_slice(&face_pts);
        out.faces.reserve(corner_edge.len());
        for (fi, f) in m.faces.iter().enumerate() {
            let n = f.verts.len();
            if n < 3 {
                continue;
            }
            let fp = nv as u32 + ne + fi as u32;
            let ce = &corner_edge[face_offset[fi]..face_offset[fi] + n];
            let has_uv = f.uvs.len() == n;
            let face_uv = if has_uv { f.uvs.iter().fold(Vec2::ZERO, |a, &b| a + b) * (1.0 / n as f32) } else { Vec2::ZERO };
            for i in 0..n {
                let ip = (i + n - 1) % n;
                let verts = vec![f.verts[i], nv as u32 + ce[i], fp, nv as u32 + ce[ip]];
                let uvs = if has_uv {
                    let (u, un, up) = (f.uvs[i], f.uvs[(i + 1) % n], f.uvs[ip]);
                    vec![u, u.lerp(un, 0.5), face_uv, up.lerp(u, 0.5)]
                } else {
                    Vec::new()
                };
                out.faces.push(Face { verts, uvs, material: f.material, smooth: f.smooth });
            }
        }
        for e in loose {
            let [a, b] = edges[e as usize].v;
            let mid = nv as u32 + e;
            out.loose_edges.push([a, mid]);
            out.loose_edges.push([mid, b]);
        }
        out
    }

    pub fn subdivide_catmull_clark(m: &Mesh, levels: u32) -> Mesh {
        let mut out = m.clone();
        for _ in 0..levels.min(modifiers::MAX_SUBDIVISION_LEVELS) {
            out = subdivide_once(&out, false);
        }
        out
    }

    pub fn solidify(m: &Mesh, thickness: f32, offset: f32) -> Mesh {
        let o = offset.clamp(-1.0, 1.0);
        let outer = thickness * (o + 1.0) * 0.5;
        let inner = thickness * (o - 1.0) * 0.5;
        let normals = vertex_normals(m);
        let n = m.positions.len() as u32;
        let mut out = Mesh::new();
        out.positions.reserve(2 * n as usize);
        out.positions.extend(m.positions.iter().zip(&normals).map(|(&p, &nr)| p + nr * outer));
        out.positions.extend(m.positions.iter().zip(&normals).map(|(&p, &nr)| p + nr * inner));
        let directed: HashSet<(u32, u32)> = m.faces.iter().flat_map(|f| f.edges()).collect();
        out.faces.extend(m.faces.iter().cloned());
        for f in &m.faces {
            let mut nf = f.clone();
            nf.verts = f.verts.iter().rev().map(|&v| v + n).collect();
            nf.uvs.reverse();
            out.faces.push(nf);
        }
        for f in &m.faces {
            let k = f.verts.len();
            for i in 0..k {
                let (a, b) = (f.verts[i], f.verts[(i + 1) % k]);
                if directed.contains(&(b, a)) {
                    continue;
                }
                let uvs = if f.uvs.len() == k {
                    let (ua, ub) = (f.uvs[i], f.uvs[(i + 1) % k]);
                    vec![ub, ua, ua, ub]
                } else {
                    Vec::new()
                };
                out.faces.push(Face { verts: vec![b, a, a + n, b + n], uvs, material: f.material, smooth: f.smooth });
            }
        }
        out.loose_edges = m.loose_edges.clone();
        if thickness < 0.0 {
            out.flip_normals();
        }
        out
    }

    pub fn array(m: &Mesh, count: u32, relative: Vec3, constant: Vec3) -> Mesh {
        let count = count.max(1);
        let b = m.bounds();
        let size = if b.is_empty() { Vec3::ZERO } else { b.size() };
        let step = relative.mul_elem(size) + constant;
        let mut out = Mesh::new();
        for i in 0..count {
            let mut c = m.clone();
            c.translate(step * i as f32);
            out.append(&c);
        }
        out
    }

    pub fn smooth(m: &Mesh, factor: f32, iterations: u32) -> Mesh {
        let mut out = m.clone();
        let nv = m.positions.len();
        let es = edges(m);
        let mut start = vec![0usize; nv + 1];
        for e in &es {
            start[e[0] as usize + 1] += 1;
            start[e[1] as usize + 1] += 1;
        }
        for i in 0..nv {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut adj = vec![0u32; start[nv]];
        for e in &es {
            adj[fill[e[0] as usize]] = e[1];
            fill[e[0] as usize] += 1;
            adj[fill[e[1] as usize]] = e[0];
            fill[e[1] as usize] += 1;
        }
        for _ in 0..iterations {
            let prev = out.positions.clone();
            for v in 0..nv {
                let nb = &adj[start[v]..start[v + 1]];
                if nb.is_empty() {
                    continue;
                }
                let avg = nb.iter().fold(Vec3::ZERO, |a, &u| a + prev[u as usize]) / nb.len() as f32;
                out.positions[v] = prev[v] + (avg - prev[v]) * factor;
            }
        }
        out
    }

    fn set_axis(p: &mut Vec3, axis: usize, v: f32) {
        match axis {
            0 => p.x = v,
            1 => p.y = v,
            _ => p.z = v,
        }
    }

    pub fn symmetry_snap(m: &mut Mesh, verts: &[u32], axis: usize, negative_to_positive: bool, threshold: f32, factor: f32, use_center: bool) -> Selection {
        let sel: Vec<u32> = verts.iter().copied().filter(|&v| (v as usize) < m.positions.len()).collect();
        let mirror = |p: Vec3| {
            let mut q = p;
            set_axis(&mut q, axis, -p[axis]);
            q
        };
        let src_side = |p: Vec3| if negative_to_positive { p[axis] < 0.0 } else { p[axis] > 0.0 };
        let mut paired: HashSet<u32> = HashSet::new();
        for &v in &sel {
            let pv = m.positions[v as usize];
            if !src_side(pv) || pv[axis].abs() <= threshold * 0.5 || paired.contains(&v) {
                continue;
            }
            let target = mirror(pv);
            let best = sel
                .iter()
                .copied()
                .filter(|&w| w != v && !paired.contains(&w) && !src_side(m.positions[w as usize]))
                .map(|w| (w, m.positions[w as usize].distance(target)))
                .filter(|&(_, d)| d <= threshold)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((w, _)) = best {
                let mixed = mirror(m.positions[w as usize]).lerp(pv, factor);
                m.positions[v as usize] = mixed;
                m.positions[w as usize] = mirror(mixed);
                paired.insert(v);
                paired.insert(w);
            }
        }
        if use_center {
            for &v in &sel {
                if !paired.contains(&v) && m.positions[v as usize][axis].abs() <= threshold {
                    set_axis(&mut m.positions[v as usize], axis, 0.0);
                }
            }
        }
        Selection::verts(sel)
    }

    pub fn smooth_laplacian(m: &mut Mesh, verts: &[u32], repeat: u32, lambda: f32, lambda_border: f32, preserve_volume: bool) {
        let nv = m.positions.len();
        let sel: Vec<u32> = verts.iter().copied().filter(|&v| (v as usize) < nv).collect();
        if sel.is_empty() {
            return;
        }
        let v0 = volume(m);
        let mut ef: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(m.faces.len() * 4);
        for (fi, f) in m.faces.iter().enumerate() {
            for (a, b) in f.edges() {
                ef.entry(ekey(a, b)).or_default().push(fi as u32);
            }
        }
        let boundary: HashSet<u32> = ef.iter().filter(|(_, f)| f.len() == 1).flat_map(|(k, _)| [k.0, k.1]).collect();
        for _ in 0..repeat.max(1) {
            let mut w: HashMap<(u32, u32), f32> = HashMap::new();
            for t in triangulate(m) {
                let p = t.verts.map(|v| m.positions[v as usize]);
                for k in 0..3 {
                    let (i, j, o) = (t.verts[k], t.verts[(k + 1) % 3], p[(k + 2) % 3]);
                    let (a, b) = (p[k] - o, p[(k + 1) % 3] - o);
                    let s = a.cross(b).length();
                    let cot = if s > 1e-12 { a.dot(b) / s } else { 0.0 };
                    *w.entry(ekey(i, j)).or_insert(0.0) += (cot * 0.5).max(1e-4);
                }
            }
            for e in &m.loose_edges {
                w.entry(ekey(e[0], e[1])).or_insert(1.0);
            }
            let mut nbrs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); nv];
            for (&(a, b), &x) in &w {
                nbrs[a as usize].push((b, x));
                nbrs[b as usize].push((a, x));
            }
            let x0 = m.positions.clone();
            for _ in 0..40 {
                for &v in &sel {
                    let nb = &nbrs[v as usize];
                    let tw: f32 = nb.iter().map(|n| n.1).sum();
                    if nb.is_empty() || tw <= 0.0 {
                        continue;
                    }
                    let lam = if boundary.contains(&v) { lambda_border } else { lambda };
                    let avg = nb.iter().fold(Vec3::ZERO, |a, &(u, x)| a + m.positions[u as usize] * (x / tw));
                    m.positions[v as usize] = (x0[v as usize] + avg * lam) / (1.0 + lam);
                }
            }
        }
        if preserve_volume {
            let v1 = volume(m);
            if v0.abs() > 1e-12 && v1.abs() > 1e-12 && v0.signum() == v1.signum() {
                let s = (v0 / v1).cbrt();
                let c = sel.iter().fold(Vec3::ZERO, |a, &v| a + m.positions[v as usize]) / sel.len() as f32;
                for &v in &sel {
                    let p = m.positions[v as usize];
                    m.positions[v as usize] = c + (p - c) * s;
                }
            }
        }
    }

    pub fn offset_edge_loops(m: &mut Mesh, edges: &[[u32; 2]], t: f32) -> Selection {
        let sel: HashSet<(u32, u32)> = edges.iter().map(|e| ekey(e[0], e[1])).collect();
        let mut points: HashMap<(u32, u32), u32> = HashMap::new();
        let mut new_edges = Vec::new();
        let mut point = |m: &mut Mesh, v: u32, u: u32| -> u32 {
            *points.entry((v, u)).or_insert_with(|| {
                let p = m.positions[v as usize].lerp(m.positions[u as usize], t);
                m.add_vertex(p)
            })
        };
        let nf = m.faces.len();
        let mut rungs: Vec<(u32, u32, u32)> = Vec::new();
        for fi in 0..nf {
            let f = m.faces[fi].clone();
            let n = f.verts.len();
            let hits: Vec<usize> = (0..n).filter(|&i| sel.contains(&ekey(f.verts[i], f.verts[(i + 1) % n]))).collect();
            if hits.len() != 1 {
                continue;
            }
            let i = hits[0];
            let (a, b) = (f.verts[i], f.verts[(i + 1) % n]);
            let (after_b, before_a) = (f.verts[(i + 2) % n], f.verts[(i + n - 1) % n]);
            let has_uv = f.uvs.len() == n;
            let cs: Vec<(u32, Vec2)> = f.verts.iter().enumerate().map(|(k, &v)| (v, if has_uv { f.uvs[k] } else { Vec2::ZERO })).collect();
            let na = point(m, a, before_a);
            let nb = point(m, b, after_b);
            rungs.push((a, before_a, na));
            rungs.push((b, after_b, nb));
            let (ua, ub) = (cs[i].1, cs[(i + 1) % n].1);
            let (ua2, ub2) = (ua.lerp(cs[(i + n - 1) % n].1, t), ub.lerp(cs[(i + 2) % n].1, t));
            let face_from = |src: &Face, c: &[(u32, Vec2)]| Face {
                verts: c.iter().map(|x| x.0).collect(),
                uvs: if has_uv { c.iter().map(|x| x.1).collect() } else { Vec::new() },
                material: src.material,
                smooth: src.smooth,
            };
            let p1 = vec![cs[i], cs[(i + 1) % n], (nb, ub2), (na, ua2)];
            let mut p2 = vec![(na, ua2), (nb, ub2)];
            for k in 2..n {
                p2.push(cs[(i + k) % n]);
            }
            m.faces[fi] = face_from(&f, &p1);
            m.faces.push(face_from(&f, &p2));
            new_edges.push(ek(na, nb));
        }
        let mut done = HashSet::new();
        for (v, u, x) in rungs {
            if done.insert((v, u)) {
                for f in &mut m.faces {
                    let n = f.verts.len();
                    let Some(i) = (0..n).find(|&i| {
                        let (a, b) = (f.verts[i], f.verts[(i + 1) % n]);
                        (a == v && b == u) || (a == u && b == v)
                    }) else {
                        continue;
                    };
                    let j = (i + 1) % n;
                    if !f.uvs.is_empty() {
                        let tt = if f.verts[i] == v { t } else { 1.0 - t };
                        let uv = f.uvs[i].lerp(f.uvs[j], tt);
                        f.uvs.insert(i + 1, uv);
                    }
                    f.verts.insert(i + 1, x);
                }
                m.loose_edges.retain(|e| ekey(e[0], e[1]) != ekey(v, u));
            }
        }
        Selection::edges(new_edges)
    }

    pub fn face_make_planar(m: &mut Mesh, faces: &[u32], factor: f32, repeat: u32) {
        for _ in 0..repeat.max(1) {
            let mut acc: HashMap<u32, (Vec3, f32)> = HashMap::new();
            for &f in faces {
                let fi = f as usize;
                if fi >= m.faces.len() || m.faces[fi].verts.len() < 4 {
                    continue;
                }
                let (n, c) = (face_normal(m, fi), m.face_center(fi));
                for &v in &m.faces[fi].verts {
                    let p = m.positions[v as usize];
                    let e = acc.entry(v).or_insert((Vec3::ZERO, 0.0));
                    e.0 += p - n * (p - c).dot(n);
                    e.1 += 1.0;
                }
            }
            for (v, (s, c)) in acc {
                let p = m.positions[v as usize];
                m.positions[v as usize] = p.lerp(s / c, factor);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn assert_mesh_parity(label: &str, got: &Mesh, expected: &Mesh, eps: f32) {
    assert_eq!(got.positions.len(), expected.positions.len(), "{label}: position count mismatch");
    assert_eq!(got.faces.len(), expected.faces.len(), "{label}: face count mismatch");
    assert_eq!(got.loose_edges, expected.loose_edges, "{label}: loose_edges mismatch");
    for (i, (&a, &b)) in got.positions.iter().zip(&expected.positions).enumerate() {
        assert!(
            a.approx_eq(b, eps),
            "{label}: pos[{i}] mismatch: got={a:?} expected={b:?} (eps={eps})"
        );
    }
    for (fi, (fa, fb)) in got.faces.iter().zip(&expected.faces).enumerate() {
        assert_eq!(fa.verts, fb.verts, "{label}: face[{fi}].verts mismatch");
        assert_eq!(fa.material, fb.material, "{label}: face[{fi}].material mismatch");
        assert_eq!(fa.smooth, fb.smooth, "{label}: face[{fi}].smooth mismatch");
        assert_eq!(fa.uvs.len(), fb.uvs.len(), "{label}: face[{fi}].uvs len mismatch");
        for (ci, (&ua, &ub)) in fa.uvs.iter().zip(&fb.uvs).enumerate() {
            assert!(
                (ua.x - ub.x).abs() <= eps && (ua.y - ub.y).abs() <= eps,
                "{label}: face[{fi}].uvs[{ci}] mismatch: got={ua:?} expected={ub:?}"
            );
        }
    }
}

fn add_planar_uvs(m: &mut Mesh) {
    for f in &mut m.faces {
        f.uvs = f
            .verts
            .iter()
            .map(|&v| {
                let p = m.positions[v as usize];
                Vec2::new(p.x * 0.25 + 0.5, p.y * 0.25 + 0.5)
            })
            .collect();
    }
}

fn make_split_grid(nx: u32, ny: u32) -> Mesh {
    let g = primitives::grid(nx, ny, 4.0);
    let mut out = Mesh::new();
    for f in &g.faces {
        let base = out.positions.len() as u32;
        for &v in &f.verts {
            out.positions.push(g.positions[v as usize]);
        }
        out.add_face(&(0..f.verts.len() as u32).map(|k| base + k).collect::<Vec<_>>());
    }
    out
}

fn make_perturbed_symmetric_sphere(seg: u32, ring: u32) -> Mesh {
    let mut m = primitives::uv_sphere(seg, ring, 2.0);
    for (i, p) in m.positions.iter_mut().enumerate() {
        if p.x > 0.01 {
            let jitter = ((i % 7) as f32 - 3.0) * 0.002;
            p.x += jitter;
            p.y += jitter * 0.5;
        }
    }
    m
}

// ---------------------------------------------------------------------------
// 1. Cross-arch Parity Tests (exact counts + topology + tight float tolerance)
// ---------------------------------------------------------------------------

#[test]
fn parity_core_mesh_ops() {
    let mut sphere = primitives::uv_sphere(24, 16, 1.5);
    add_planar_uvs(&mut sphere);
    // Add an n-gon cap face and a loose edge to exercise all paths.
    let base = sphere.positions.len() as u32;
    let ngon_pts = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
    for &(x, y) in &ngon_pts {
        sphere.positions.push(Vec3::new(x + 5.0, y, 0.0));
    }
    sphere.faces.push(Face {
        verts: (0..6).map(|k| base + k).collect(),
        uvs: ngon_pts.iter().map(|&(x, y)| Vec2::new(x, y)).collect(),
        material: 1,
        smooth: true,
    });
    sphere.loose_edges.push([0, base]);

    // edges() exact order parity
    assert_eq!(sphere.edges(), baseline::edges(&sphere));

    // triangulate() exact parity on both symmetric sphere and asymmetric quads + concave n-gon
    assert_eq!(sphere.triangulate(), baseline::triangulate(&sphere));

    // volume() tight float parity
    let v_opt = sphere.volume();
    let v_base = baseline::volume(&sphere);
    assert!((v_opt - v_base).abs() <= 1e-4, "volume mismatch: {v_opt} vs {v_base}");

    // vertex_normals() tight float parity
    let vn_opt = sphere.vertex_normals();
    let vn_base = baseline::vertex_normals(&sphere);
    assert_eq!(vn_opt.len(), vn_base.len());
    for (i, (&a, &b)) in vn_opt.iter().zip(&vn_base).enumerate() {
        assert!(a.approx_eq(b, 1e-5), "normal[{i}] mismatch: {a:?} vs {b:?}");
    }

    // HalfEdgeMesh::build exact parity
    let he_opt = sphere.half_edges();
    let he_base = baseline::half_edges_build(&sphere);
    assert_eq!(he_opt.half_edges, he_base.half_edges);
    assert_eq!(he_opt.face_start, he_base.face_start);
    assert_eq!(he_opt.vertex_out, he_base.vertex_out);
    assert_eq!(he_opt.non_manifold_edges, he_base.non_manifold_edges);

    // edge_loop parity on sphere equator
    let eq = (0..he_opt.half_edges.len() as u32)
        .find(|&h| {
            let a = sphere.positions[he_opt.half_edges[h as usize].origin as usize];
            let b = sphere.positions[he_opt.dest(h) as usize];
            a.z.abs() < 1e-4 && b.z.abs() < 1e-4 && a.x < 3.0
        })
        .unwrap();
    assert_eq!(he_opt.edge_loop(eq, &sphere).len(), 24);

    // weld() parity on split grid
    let mut m_opt = make_split_grid(12, 12);
    let mut m_base = m_opt.clone();
    let rem_opt = m_opt.weld(1e-4);
    let rem_base = baseline::weld(&mut m_base, 1e-4);
    assert_eq!(rem_opt, rem_base);
    assert_mesh_parity("weld", &m_opt, &m_base, 1e-6);
}

#[test]
fn parity_modifiers() {
    let mut grid = primitives::grid(8, 8, 2.0);
    add_planar_uvs(&mut grid);
    grid.loose_edges.push([0, 8]);

    // Catmull-Clark & Simple Subdivision
    let cc_opt = modifiers::subdivide_catmull_clark(&grid, 2);
    let cc_base = baseline::subdivide_catmull_clark(&grid, 2);
    assert_mesh_parity("subdivide_catmull_clark", &cc_opt, &cc_base, 1e-5);

    let simp_opt = modifiers::subdivide_simple(&grid, 2);
    let simp_base = baseline::subdivide_once(&baseline::subdivide_once(&grid, true), true);
    assert_mesh_parity("subdivide_simple", &simp_opt, &simp_base, 1e-5);

    // Solidify (open surface with rim quads + UVs)
    let sol_opt = modifiers::solidify(&grid, 0.25, -0.5);
    let sol_base = baseline::solidify(&grid, 0.25, -0.5);
    assert_mesh_parity("solidify", &sol_opt, &sol_base, 1e-5);

    // Array
    let cube = primitives::cube(1.0);
    let arr_opt = Modifier::Array { count: 6, relative: [1.0, 0.0, 0.0], constant: [0.1, 0.0, 0.0], merge: false }.apply(&cube);
    let arr_base = baseline::array(&cube, 6, Vec3::X, Vec3::new(0.1, 0.0, 0.0));
    assert_mesh_parity("array", &arr_opt, &arr_base, 1e-5);

    // Smooth (multi-iteration double buffer)
    let sphere = primitives::uv_sphere(16, 12, 1.0);
    let sm_opt = Modifier::Smooth { factor: 0.4, iterations: 5, vertex_group: None, invert_vertex_group: false }.apply(&sphere);
    let sm_base = baseline::smooth(&sphere, 0.4, 5);
    assert_mesh_parity("smooth", &sm_opt, &sm_base, 1e-5);

    // Triangulate modifier with UVs
    let tri_opt = Modifier::Triangulate.apply(&grid);
    assert_eq!(tri_opt.faces.len(), grid.faces.len() * 2);
    assert!(tri_opt.has_uvs());
    assert!(tri_opt.validate().is_ok());

    // Mirror with vertex groups, shape keys, and merge (remove plane-lying cap face so result is closed manifold)
    let mut shifted = primitives::cube(1.0);
    shifted.translate(Vec3::new(0.5, 0.0, 0.0));
    shifted.faces.retain(|f| !f.verts.iter().all(|&v| shifted.positions[v as usize].x.abs() < 1e-4));
    let gl = shifted.add_vertex_group("Arm.L");
    let gr = shifted.add_vertex_group("Arm.R");
    let off_plane = shifted.positions.iter().position(|p| p.x > 0.5).unwrap();
    shifted.set_weight(off_plane, gl, 0.8);
    shifted.add_shape_key("Basis", false);
    shifted.add_shape_key("Smile", false);
    shifted.shape_keys[1].positions[off_plane] += Vec3::new(0.2, 0.1, 0.0);
    let mir = Modifier::Mirror { x: true, y: false, z: false, merge: true, merge_distance: 0.01 }.apply(&shifted);
    assert!(mir.validate().is_ok());
    assert!(mir.half_edges().is_closed_manifold());
    assert!(mir.weights.iter().any(|w| w.iter().any(|&(g, _)| g as usize == gr)));
}

#[test]
fn parity_ops2_misc() {
    // symmetry_snap parity
    let mut s_opt = make_perturbed_symmetric_sphere(20, 12);
    let mut s_base = s_opt.clone();
    let all_v: Vec<u32> = (0..s_opt.positions.len() as u32).collect();
    let sel_opt = ops2::symmetry_snap(&mut s_opt, &all_v, 0, true, 0.05, 0.5, true);
    let sel_base = baseline::symmetry_snap(&mut s_base, &all_v, 0, true, 0.05, 0.5, true);
    assert_eq!(sel_opt, sel_base);
    assert_mesh_parity("symmetry_snap", &s_opt, &s_base, 1e-6);

    // offset_edge_loops parity
    let mut g_opt = primitives::grid(8, 8, 2.0);
    add_planar_uvs(&mut g_opt);
    let mut g_base = g_opt.clone();
    let loop_edges: Vec<[u32; 2]> = g_opt
        .edges()
        .into_iter()
        .filter(|e| {
            let a = g_opt.positions[e[0] as usize];
            let b = g_opt.positions[e[1] as usize];
            a.x.abs() < 1e-4 && b.x.abs() < 1e-4
        })
        .collect();
    let o_opt = ops2::offset_edge_loops(&mut g_opt, &loop_edges, 0.25);
    let o_base = baseline::offset_edge_loops(&mut g_base, &loop_edges, 0.25);
    assert_eq!(o_opt, o_base);
    assert_mesh_parity("offset_edge_loops", &g_opt, &g_base, 1e-5);

    // smooth_laplacian parity (converged implicit linear solve)
    let mut l_opt = primitives::uv_sphere(16, 10, 1.5);
    for (i, p) in l_opt.positions.iter_mut().enumerate() {
        if i % 3 == 0 {
            *p *= 1.05;
        }
    }
    let mut l_base = l_opt.clone();
    let verts: Vec<u32> = (0..l_opt.positions.len() as u32).collect();
    ops2::smooth_laplacian(&mut l_opt, &verts, 2, 0.5, 0.01, true);
    baseline::smooth_laplacian(&mut l_base, &verts, 2, 0.5, 0.01, true);
    assert_mesh_parity("smooth_laplacian", &l_opt, &l_base, 2e-4);

    // face_make_planar parity
    let mut p_opt = primitives::grid(6, 6, 2.0);
    for (i, p) in p_opt.positions.iter_mut().enumerate() {
        p.z = ((i * 37) % 11) as f32 * 0.03;
    }
    let mut p_base = p_opt.clone();
    let all_f: Vec<u32> = (0..p_opt.faces.len() as u32).collect();
    ops2::face_make_planar(&mut p_opt, &all_f, 0.8, 3);
    baseline::face_make_planar(&mut p_base, &all_f, 0.8, 3);
    assert_mesh_parity("face_make_planar", &p_opt, &p_base, 1e-5);

    // poke, edge_rotate, edge_split, split
    let mut c = primitives::cube(2.0);
    add_planar_uvs(&mut c);
    let sel_poke = ops2::poke(&mut c, &[0, 1], 0.2);
    assert_eq!(sel_poke.faces.len(), 8);
    assert!(c.validate().is_ok());

    let mut g2 = primitives::grid(4, 4, 2.0);
    add_planar_uvs(&mut g2);
    let mid_edge = g2.edges().into_iter().find(|e| {
        let a = g2.positions[e[0] as usize];
        let b = g2.positions[e[1] as usize];
        a.x.abs() < 0.6 && b.x.abs() < 0.6 && a.y.abs() < 0.6 && b.y.abs() < 0.6
    }).unwrap();
    let rot_sel = ops2::edge_rotate(&mut g2, &[mid_edge], false);
    assert_eq!(rot_sel.edges.len(), 1);
    assert!(g2.validate().is_ok());

    let mut g3 = primitives::grid(4, 4, 2.0);
    let seam_row: Vec<[u32; 2]> = g3
        .edges()
        .into_iter()
        .filter(|e| {
            let a = g3.positions[e[0] as usize];
            let b = g3.positions[e[1] as usize];
            a.x.abs() < 1e-4 && b.x.abs() < 1e-4
        })
        .collect();
    assert!(!seam_row.is_empty());
    let es_sel = ops2::edge_split(&mut g3, &seam_row);
    assert_eq!(es_sel.edges.len(), seam_row.len() * 2);
    assert!(g3.validate().is_ok());

    let mut g4 = primitives::grid(4, 4, 2.0);
    let before_v = g4.vertex_count();
    let sp_sel = ops2::split(&mut g4, &[0, 1]);
    assert_eq!(sp_sel.faces, vec![0, 1]);
    assert!(g4.vertex_count() > before_v);
    assert!(g4.validate().is_ok());
}

#[test]
fn parity_geometry_nodes_meshops_pipeline() {
    // End-to-end Geometry Nodes graph exercising ExtrudeMesh, SplitEdges,
    // Triangulate, MergeByDistance, ScaleElements, DualMesh, FlipFaces, DeleteGeometry.
    let mut g = primitives::grid(6, 6, 2.0);
    add_planar_uvs(&mut g);

    let run_node = |mesh: &Mesh, node_type: &str, setup: &dyn Fn(&mut sex_3d::nodes::Node)| -> Mesh {
        let mut t = geometry::new_group("Test");
        t.links.clear();
        let n = t.add(node_type, [0.0, 0.0]).expect("node");
        setup(&mut t.nodes[n]);
        let (in_sock, out_sock) = match node_type {
            "GeometryNodeExtrudeMesh" | "GeometryNodeFlipFaces" | "GeometryNodeSplitEdges" | "GeometryNodeTriangulate" => ("Mesh", "Mesh"),
            "GeometryNodeDualMesh" => ("Mesh", "Dual Mesh"),
            _ => ("Geometry", "Geometry"),
        };
        t.link(0, "Geometry", n, in_sock).unwrap();
        t.link(n, out_sock, 1, "Geometry").unwrap();
        let mut geo = geometry::Geometry::default();
        geo.mesh = Some(mesh.clone());
        let outs = geometry::evaluate_group(&t, vec![SocketValue::Geometry(geo)], &EvalOptions::default());
        outs[0].geometry().mesh.unwrap_or_default()
    };

    let ext = run_node(&g, "GeometryNodeExtrudeMesh", &|n| {
        n.set_prop("mode", Prop::Enum("FACES".into()));
    });
    assert!(ext.faces.len() > g.faces.len());
    assert!(ext.has_uvs());
    assert!(ext.validate().is_ok());

    let tri = run_node(&g, "GeometryNodeTriangulate", &|_| {});
    assert_eq!(tri.faces.len(), g.faces.len() * 2);
    assert!(tri.has_uvs());
    assert!(tri.validate().is_ok());

    let split_m = run_node(&g, "GeometryNodeSplitEdges", &|_| {});
    assert_eq!(split_m.faces.len(), g.faces.len());
    assert!(split_m.vertex_count() > g.vertex_count());

    let merged = run_node(&split_m, "GeometryNodeMergeByDistance", &|n| {
        n.set_input("Distance", Value::Float(1e-3));
    });
    assert_eq!(merged.vertex_count(), g.vertex_count());
    assert_eq!(merged.faces.len(), g.faces.len());

    let flipped = run_node(&g, "GeometryNodeFlipFaces", &|_| {});
    assert_eq!(flipped.faces.len(), g.faces.len());
    assert!((flipped.face_normal(0).dot(g.face_normal(0)) + 1.0).abs() < 1e-4);

    let scaled = run_node(&g, "GeometryNodeScaleElements", &|n| {
        n.set_prop("domain", Prop::Enum("FACE".into()));
        n.set_input("Scale", Value::Float(0.5));
    });
    assert_eq!(scaled.faces.len(), g.faces.len());
    assert!(scaled.surface_area() < g.surface_area());

    let cube = primitives::cube(2.0);
    let dual = run_node(&cube, "GeometryNodeDualMesh", &|_| {});
    assert_eq!(dual.vertex_count(), 6);
    assert_eq!(dual.face_count(), 8);
    assert!(dual.validate().is_ok());

    let deleted = run_node(&cube, "GeometryNodeDeleteGeometry", &|n| {
        n.set_prop("domain", Prop::Enum("FACE".into()));
        n.set_input("Selection", Value::Bool(true));
    });
    assert_eq!(deleted.face_count(), 0);
}

// ---------------------------------------------------------------------------
// 2. Adversarial & Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn adversarial_edge_cases() {
    // (a) Empty mesh everywhere: zero panics
    let mut empty = Mesh::new();
    assert_eq!(empty.edges().len(), 0);
    assert_eq!(empty.triangulate().len(), 0);
    assert_eq!(empty.vertex_normals().len(), 0);
    assert_eq!(empty.volume(), 0.0);
    assert_eq!(empty.weld(0.01), 0);
    assert_eq!(empty.remove_unused_vertices(), 0);
    assert_eq!(empty.half_edges().half_edges.len(), 0);
    assert_eq!(modifiers::subdivide_catmull_clark(&empty, 3).face_count(), 0);
    assert_eq!(modifiers::subdivide_simple(&empty, 3).face_count(), 0);
    assert_eq!(modifiers::solidify(&empty, 0.2, -1.0).face_count(), 0);
    assert_eq!(Modifier::Mirror { x: true, y: true, z: true, merge: true, merge_distance: 0.01 }.apply(&empty).face_count(), 0);
    assert_eq!(Modifier::Array { count: 0, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: true }.apply(&empty).face_count(), 0);
    assert_eq!(Modifier::Smooth { factor: 0.5, iterations: 5, vertex_group: None, invert_vertex_group: false }.apply(&empty).face_count(), 0);
    assert_eq!(Modifier::Bevel { width: 0.1, segments: 2, angle: 0.5 }.apply(&empty).face_count(), 0);
    assert_eq!(Modifier::Triangulate.apply(&empty).face_count(), 0);
    let _ = ops2::poke(&mut empty, &[0], 0.1);
    let _ = ops2::edge_rotate(&mut empty, &[[0, 1]], false);
    let _ = ops2::edge_split(&mut empty, &[[0, 1]]);
    let _ = ops2::split(&mut empty, &[0]);
    let _ = ops2::symmetry_snap(&mut empty, &[0], 0, true, 0.1, 0.5, true);
    ops2::face_make_planar(&mut empty, &[0], 1.0, 2);
    let _ = ops2::offset_edge_loops(&mut empty, &[[0, 1]], 0.25);
    ops2::smooth_laplacian(&mut empty, &[0], 2, 1.0, 0.01, true);

    // (b) Single triangle & degenerate faces (0-vert, 2-vert, collinear)
    let mut degen = Mesh::from_faces(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(2.0, 0.0, 0.0)],
        vec![vec![0, 1, 2], vec![], vec![0, 1], vec![0, 1, 3]],
    );
    assert_eq!(degen.face_area(1), 0.0);
    assert_eq!(degen.face_area(2), 0.0);
    assert_eq!(degen.face_normal(1), Vec3::ZERO);
    assert_eq!(degen.face_normal(2), Vec3::ZERO);
    assert_eq!(degen.face_normal(3), Vec3::ZERO);
    assert_eq!(degen.triangulate().len(), 2);
    let _ = degen.half_edges();
    let _ = ops2::poke(&mut degen, &[0, 1, 2, 3], 0.0);

    // (c) Non-manifold fan (3 faces sharing one edge 0-1)
    let mut fan = Mesh::from_faces(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, -1.0, 0.0),
            Vec3::new(0.5, 0.0, 1.0),
        ],
        vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]],
    );
    let he_fan = fan.half_edges();
    assert_eq!(he_fan.non_manifold_edges, 2);
    assert!(!he_fan.is_closed_manifold());
    let sub_fan = modifiers::subdivide_catmull_clark(&fan, 1);
    assert_eq!(sub_fan.face_count(), 9);
    assert!(sub_fan.validate().is_ok());
    let sol_fan = modifiers::solidify(&fan, 0.1, 0.0);
    assert!(sol_fan.validate().is_ok());
    let _ = ops2::edge_split(&mut fan, &[[0, 1]]);
    assert!(fan.validate().is_ok());

    // (d) NaN / Inf / huge coordinates + negative / NaN tolerances (no panics, no overflows)
    let mut nan_mesh = primitives::cube(1.0);
    nan_mesh.positions.push(Vec3::new(f32::NAN, 0.0, 0.0));
    nan_mesh.positions.push(Vec3::new(1e25, -1e25, 1e25));
    nan_mesh.positions.push(Vec3::new(f32::INFINITY, 0.0, 0.0));
    assert_eq!(nan_mesh.weld(-1.0), 0);
    assert_eq!(nan_mesh.weld(f32::NAN), 0);
    let _ = nan_mesh.weld(1e-5);
    let all_v: Vec<u32> = (0..nan_mesh.positions.len() as u32).collect();
    let _ = ops2::symmetry_snap(&mut nan_mesh, &all_v, 0, true, 0.05, 0.5, true);
    let _ = ops2::symmetry_snap(&mut nan_mesh, &all_v, 0, true, -1.0, 0.5, true);
    let _ = ops2::symmetry_snap(&mut nan_mesh, &all_v, 0, true, f32::NAN, 0.5, true);
    let _ = Modifier::Bevel { width: f32::NAN, segments: 1, angle: 0.5 }.apply(&nan_mesh);

    // (e) Zero / clamped modifier levels & multi-level stack with attributes
    let mut cube = primitives::cube(2.0);
    add_planar_uvs(&mut cube);
    cube.add_color_attribute("Col", AttrDomain::Point, [0.5, 0.25, 0.75, 1.0]);
    assert_eq!(modifiers::subdivide_catmull_clark(&cube, 0), cube);
    assert_eq!(Modifier::Smooth { factor: 0.5, iterations: 0, vertex_group: None, invert_vertex_group: false }.apply(&cube), cube);
    assert_eq!(Modifier::Array { count: 0, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false }.apply(&cube).face_count(), 6);
    let stack = vec![
        Modifier::Subdivision { levels: 2, simple: false },
        Modifier::Solidify { thickness: 0.1, offset: -1.0 },
        Modifier::Smooth { factor: 0.25, iterations: 2, vertex_group: None, invert_vertex_group: false },
        Modifier::Displace { strength: 0.05, vertex_group: None, invert_vertex_group: false },
    ];
    let stacked = apply_stack(&cube, &stack);
    assert!(stacked.validate().is_ok());
    assert!(stacked.half_edges().is_closed_manifold());
}

// ---------------------------------------------------------------------------
// 3. Paired Wall-Clock Microbenchmarks (Baseline vs Optimized, median of trials)
//    Note: NO brittle wall-clock speedup threshold assertions!
// ---------------------------------------------------------------------------

fn median_us(trials: usize, mut f: impl FnMut()) -> f64 {
    // Warmup
    f();
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
fn bench_mesh_and_modifiers_paired() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 1 } else { 5 };
    let grid_n: u32 = if is_debug { 12 } else { 80 };
    let sphere_seg: u32 = if is_debug { 16 } else { 64 };
    let sphere_ring: u32 = if is_debug { 10 } else { 40 };
    let subdiv_levels: u32 = if is_debug { 1 } else { 4 };
    let snap_seg: u32 = if is_debug { 14 } else { 56 };
    let snap_ring: u32 = if is_debug { 8 } else { 36 };

    let mut grid = primitives::grid(grid_n, grid_n, 4.0);
    add_planar_uvs(&mut grid);
    let sphere = primitives::uv_sphere(sphere_seg, sphere_ring, 2.0);
    let split_grid = make_split_grid(if is_debug { 10 } else { 60 }, if is_debug { 10 } else { 60 });
    let cube = primitives::cube(2.0);
    let sym_sphere = make_perturbed_symmetric_sphere(snap_seg, snap_ring);
    let sym_verts: Vec<u32> = (0..sym_sphere.positions.len() as u32).collect();

    let mut lap_mesh = primitives::uv_sphere(if is_debug { 12 } else { 40 }, if is_debug { 8 } else { 28 }, 2.0);
    for (i, p) in lap_mesh.positions.iter_mut().enumerate() {
        p.x += (p.y * 2.1 + i as f32 * 0.17).sin() * 0.03;
        p.y += (p.z * 2.7 + i as f32 * 0.23).cos() * 0.025;
        if i % 3 == 0 {
            *p *= 1.03;
        }
    }
    let lap_verts: Vec<u32> = (0..lap_mesh.positions.len() as u32).collect();

    let loop_edges: Vec<[u32; 2]> = grid
        .edges()
        .into_iter()
        .filter(|e| {
            let a = grid.positions[e[0] as usize];
            let b = grid.positions[e[1] as usize];
            a.x.abs() < 1e-4 && b.x.abs() < 1e-4
        })
        .collect();

    struct Row {
        name: &'static str,
        base_us: f64,
        opt_us: f64,
    }
    let mut rows = Vec::new();

    // 1. Mesh::edges
    let mut e_base_len = 0;
    let mut e_opt_len = 0;
    let b = median_us(trials, || e_base_len = baseline::edges(&grid).len());
    let o = median_us(trials, || e_opt_len = grid.edges().len());
    assert_eq!(e_base_len, e_opt_len);
    rows.push(Row { name: "mesh::edges (quad grid)", base_us: b, opt_us: o });

    // 2. Mesh::triangulate
    let mut t_base_len = 0;
    let mut t_opt_len = 0;
    let b = median_us(trials, || t_base_len = baseline::triangulate(&grid).len());
    let o = median_us(trials, || t_opt_len = grid.triangulate().len());
    assert_eq!(t_base_len, t_opt_len);
    rows.push(Row { name: "mesh::triangulate (quad grid)", base_us: b, opt_us: o });

    // 3. Mesh::vertex_normals
    let mut vn_base = Vec::new();
    let mut vn_opt = Vec::new();
    let b = median_us(trials, || vn_base = baseline::vertex_normals(&sphere));
    let o = median_us(trials, || vn_opt = sphere.vertex_normals());
    assert_eq!(vn_base.len(), vn_opt.len());
    assert!(vn_base[0].approx_eq(vn_opt[0], 1e-5));
    rows.push(Row { name: "mesh::vertex_normals (sphere)", base_us: b, opt_us: o });

    // 4. Mesh::volume
    let mut vol_b = 0.0f32;
    let mut vol_o = 0.0f32;
    let b = median_us(trials, || vol_b = baseline::volume(&sphere));
    let o = median_us(trials, || vol_o = sphere.volume());
    assert!((vol_b - vol_o).abs() < 1e-3);
    rows.push(Row { name: "mesh::volume (sphere)", base_us: b, opt_us: o });

    // 5. Mesh::weld
    let mut rem_b = 0;
    let mut rem_o = 0;
    let b = median_us(trials, || {
        let mut m = split_grid.clone();
        rem_b = baseline::weld(&mut m, 1e-4);
    });
    let o = median_us(trials, || {
        let mut m = split_grid.clone();
        rem_o = m.weld(1e-4);
    });
    assert_eq!(rem_b, rem_o);
    rows.push(Row { name: "mesh::weld (split grid)", base_us: b, opt_us: o });

    // 6. HalfEdgeMesh::build
    let mut he_b_len = 0;
    let mut he_o_len = 0;
    let b = median_us(trials, || he_b_len = baseline::half_edges_build(&grid).half_edges.len());
    let o = median_us(trials, || he_o_len = grid.half_edges().half_edges.len());
    assert_eq!(he_b_len, he_o_len);
    rows.push(Row { name: "mesh::HalfEdgeMesh::build", base_us: b, opt_us: o });

    // 7. modifiers::subdivide_catmull_clark
    let mut cc_b = Mesh::new();
    let mut cc_o = Mesh::new();
    let b = median_us(trials, || cc_b = baseline::subdivide_catmull_clark(&cube, subdiv_levels));
    let o = median_us(trials, || cc_o = modifiers::subdivide_catmull_clark(&cube, subdiv_levels));
    assert_mesh_parity("bench_cc", &cc_o, &cc_b, 1e-5);
    rows.push(Row { name: "modifiers::subdivide_catmull_clark", base_us: b, opt_us: o });

    // 8. modifiers::solidify
    let mut sol_b = Mesh::new();
    let mut sol_o = Mesh::new();
    let b = median_us(trials, || sol_b = baseline::solidify(&grid, 0.2, -1.0));
    let o = median_us(trials, || sol_o = modifiers::solidify(&grid, 0.2, -1.0));
    assert_mesh_parity("bench_solidify", &sol_o, &sol_b, 1e-5);
    rows.push(Row { name: "modifiers::solidify (open grid)", base_us: b, opt_us: o });

    // 9. modifiers::array
    let arr_count = if is_debug { 8 } else { 40 };
    let mut arr_b = Mesh::new();
    let mut arr_o = Mesh::new();
    let b = median_us(trials, || arr_b = baseline::array(&sphere, arr_count, Vec3::X, Vec3::ZERO));
    let o = median_us(trials, || {
        arr_o = Modifier::Array { count: arr_count, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false }.apply(&sphere);
    });
    assert_eq!(arr_b.face_count(), arr_o.face_count());
    assert_eq!(arr_b.vertex_count(), arr_o.vertex_count());
    rows.push(Row { name: "modifiers::array (no-merge)", base_us: b, opt_us: o });

    // 10. modifiers::smooth
    let sm_iters = if is_debug { 3 } else { 20 };
    let mut sm_b = Mesh::new();
    let mut sm_o = Mesh::new();
    let b = median_us(trials, || sm_b = baseline::smooth(&sphere, 0.4, sm_iters));
    let o = median_us(trials, || {
        sm_o = Modifier::Smooth { factor: 0.4, iterations: sm_iters, vertex_group: None, invert_vertex_group: false }.apply(&sphere);
    });
    assert_mesh_parity("bench_smooth", &sm_o, &sm_b, 1e-5);
    rows.push(Row { name: "modifiers::smooth (20 iters)", base_us: b, opt_us: o });

    // 11. ops2::symmetry_snap
    let mut snap_b = Mesh::new();
    let mut snap_o = Mesh::new();
    let b = median_us(trials, || {
        let mut m = sym_sphere.clone();
        baseline::symmetry_snap(&mut m, &sym_verts, 0, true, 0.05, 0.5, true);
        snap_b = m;
    });
    let o = median_us(trials, || {
        let mut m = sym_sphere.clone();
        ops2::symmetry_snap(&mut m, &sym_verts, 0, true, 0.05, 0.5, true);
        snap_o = m;
    });
    assert_mesh_parity("bench_symmetry_snap", &snap_o, &snap_b, 1e-6);
    rows.push(Row { name: "ops2::symmetry_snap", base_us: b, opt_us: o });

    // 12. ops2::offset_edge_loops
    let mut oel_b = Mesh::new();
    let mut oel_o = Mesh::new();
    let b = median_us(trials, || {
        let mut m = grid.clone();
        baseline::offset_edge_loops(&mut m, &loop_edges, 0.25);
        oel_b = m;
    });
    let o = median_us(trials, || {
        let mut m = grid.clone();
        ops2::offset_edge_loops(&mut m, &loop_edges, 0.25);
        oel_o = m;
    });
    assert_mesh_parity("bench_offset_edge_loops", &oel_o, &oel_b, 1e-5);
    rows.push(Row { name: "ops2::offset_edge_loops", base_us: b, opt_us: o });

    // 13. ops2::smooth_laplacian
    let mut lap_b = Mesh::new();
    let mut lap_o = Mesh::new();
    let b = median_us(trials, || {
        let mut m = lap_mesh.clone();
        baseline::smooth_laplacian(&mut m, &lap_verts, 1, 0.5, 0.01, true);
        lap_b = m;
    });
    let o = median_us(trials, || {
        let mut m = lap_mesh.clone();
        ops2::smooth_laplacian(&mut m, &lap_verts, 1, 0.5, 0.01, true);
        lap_o = m;
    });
    assert_mesh_parity("bench_smooth_laplacian", &lap_o, &lap_b, 2e-4);
    rows.push(Row { name: "ops2::smooth_laplacian", base_us: b, opt_us: o });

    // 14. ops2::face_make_planar
    let planar_faces: Vec<u32> = (0..grid.faces.len() as u32).collect();
    let mut pl_b = Mesh::new();
    let mut pl_o = Mesh::new();
    let b = median_us(trials, || {
        let mut m = grid.clone();
        baseline::face_make_planar(&mut m, &planar_faces, 0.8, 3);
        pl_b = m;
    });
    let o = median_us(trials, || {
        let mut m = grid.clone();
        ops2::face_make_planar(&mut m, &planar_faces, 0.8, 3);
        pl_o = m;
    });
    assert_mesh_parity("bench_face_make_planar", &pl_o, &pl_b, 1e-5);
    rows.push(Row { name: "ops2::face_make_planar (3 iters)", base_us: b, opt_us: o });

    if !is_debug {
        println!("\n=== sex-3d Wave 10 Mesh / Modifiers / Ops2 Paired Benchmarks (release median of {trials}) ===");
        println!("{:<38} {:>12} {:>12} {:>10}", "Benchmark", "Baseline us", "Opt us", "Speedup");
        println!("{:-<76}", "");
        for r in &rows {
            let sp = r.base_us / r.opt_us.max(0.001);
            println!("{:<38} {:>12.1} {:>12.1} {:>9.2}x", r.name, r.base_us, r.opt_us, sp);
        }
    }
}
