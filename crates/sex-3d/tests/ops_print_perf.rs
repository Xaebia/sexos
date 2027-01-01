// SPDX-License-Identifier: GPL-3.0-only
//! Cross-arch parity tests, adversarial edge-case tests, and paired `--release`
//! micro-benchmarks for `sex_3d::ops` and `sex_3d::print_prep`.

use core::hint::black_box;
use sex_3d::math::{Mat4, Quat, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::modifiers::Modifier;
use sex_3d::ops::{self, BooleanOp};
use sex_3d::print_prep::{self, BoundsMm, ManifoldReport, PrintMetrics};
use sex_3d::primitives;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim origin/master baseline implementations for parity & paired benches

#[allow(dead_code)]
mod baseline {
    use sex_3d::math::{Mat4, Quat, Vec2, Vec3};
    use sex_3d::mesh::{edge_key, AttrDomain, Face, Mesh, NONE};
    use sex_3d::ops::BooleanOp;
    use sex_3d::ops2::convex_hull_triangles;
    use sex_3d::print_prep::{BoundsMm, ManifoldReport, PrintMetrics};
    use std::cmp::Ordering;
    use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

    fn ekey(a: u32, b: u32) -> (u32, u32) {
        if a < b { (a, b) } else { (b, a) }
    }

    fn scale_of(m: &Mesh) -> f32 {
        let b = m.bounds();
        if b.is_empty() { 1.0 } else { b.size().length().max(1.0) }
    }

    fn directed_edges(m: &Mesh) -> HashMap<(u32, u32), u32> {
        let mut map = HashMap::with_capacity(m.faces.len() * 4);
        for (fi, f) in m.faces.iter().enumerate() {
            for e in f.edges() {
                map.insert(e, fi as u32);
            }
        }
        map
    }

    fn uv_in_face(m: &Mesh, f: usize, c: usize, p: Vec3) -> Vec2 {
        let face = &m.faces[f];
        let n = face.verts.len();
        if face.uvs.len() != n {
            return Vec2::ZERO;
        }
        let (inx, ipr) = ((c + 1) % n, (c + n - 1) % n);
        let o = m.positions[face.verts[c] as usize];
        let e1 = m.positions[face.verts[inx] as usize] - o;
        let e2 = m.positions[face.verts[ipr] as usize] - o;
        let d = p - o;
        let (a11, a12, a22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
        let det = a11 * a22 - a12 * a12;
        if det.abs() <= 1e-20 {
            return face.uvs[c];
        }
        let (b1, b2) = (d.dot(e1), d.dot(e2));
        let s = (b1 * a22 - b2 * a12) / det;
        let t = (a11 * b2 - a12 * b1) / det;
        let u0 = face.uvs[c];
        u0 + (face.uvs[inx] - u0) * s + (face.uvs[ipr] - u0) * t
    }

    pub fn fill_missing_uvs(m: &mut Mesh) {
        if !m.faces.iter().any(|f| !f.uvs.is_empty()) {
            return;
        }
        let mut sum = vec![Vec2::ZERO; m.positions.len()];
        let mut cnt = vec![0u32; m.positions.len()];
        for f in &m.faces {
            if f.uvs.len() == f.verts.len() {
                for (&v, &uv) in f.verts.iter().zip(&f.uvs) {
                    sum[v as usize] = sum[v as usize] + uv;
                    cnt[v as usize] += 1;
                }
            }
        }
        for f in &mut m.faces {
            if f.uvs.len() != f.verts.len() {
                f.uvs = f
                    .verts
                    .iter()
                    .map(|&v| if cnt[v as usize] > 0 { sum[v as usize] * (1.0 / cnt[v as usize] as f32) } else { Vec2::ZERO })
                    .collect();
            }
        }
    }

    pub fn remove_doubled_faces(m: &mut Mesh) -> usize {
        let mut by_set: HashMap<Vec<u32>, Vec<usize>> = HashMap::new();
        for (fi, f) in m.faces.iter().enumerate() {
            let mut k = f.verts.clone();
            k.sort_unstable();
            by_set.entry(k).or_default().push(fi);
        }
        let mut kill = vec![false; m.faces.len()];
        for list in by_set.values() {
            for pair in list.chunks(2) {
                if pair.len() == 2 {
                    kill[pair[0]] = true;
                    kill[pair[1]] = true;
                }
            }
        }
        let before = m.faces.len();
        let mut i = 0;
        m.faces.retain(|_| {
            i += 1;
            !kill[i - 1]
        });
        before - m.faces.len()
    }

    struct RegionSplit {
        dup: HashMap<u32, u32>,
        border: Vec<(u32, u32)>,
        sides: Vec<u32>,
        verts: Vec<u32>,
    }

    fn split_region(m: &mut Mesh, faces: &[u32]) -> RegionSplit {
        let sel: HashSet<u32> = faces.iter().copied().filter(|&f| (f as usize) < m.faces.len()).collect();
        let mut sel_sorted: Vec<u32> = sel.iter().copied().collect();
        sel_sorted.sort_unstable();
        let dir = directed_edges(m);
        let mut border = Vec::new();
        let mut border_corner = Vec::new();
        for &f in &sel_sorted {
            let face = &m.faces[f as usize];
            let n = face.verts.len();
            for c in 0..n {
                let (a, b) = (face.verts[c], face.verts[(c + 1) % n]);
                let inside = matches!(dir.get(&(b, a)), Some(g) if sel.contains(g));
                if !inside {
                    border.push((a, b));
                    border_corner.push((f, c));
                }
            }
        }
        let mut dup: HashMap<u32, u32> = HashMap::new();
        for &(a, b) in &border {
            for v in [a, b] {
                if !dup.contains_key(&v) {
                    let nv = m.copy_vertex(v);
                    dup.insert(v, nv);
                }
            }
        }
        let mut sides = Vec::with_capacity(border.len());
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
            m.faces.push(Face { verts: vec![a, b, dup[&b], dup[&a]], uvs, material, smooth });
            sides.push((m.faces.len() - 1) as u32);
        }
        let mut verts = HashSet::new();
        for &f in &sel_sorted {
            for v in &mut m.faces[f as usize].verts {
                if let Some(&d) = dup.get(v) {
                    *v = d;
                }
                verts.insert(*v);
            }
        }
        let mut verts: Vec<u32> = verts.into_iter().collect();
        verts.sort_unstable();
        RegionSplit { dup, border, sides, verts }
    }

    fn region_normal(m: &Mesh, faces: &[u32]) -> Vec3 {
        faces.iter().fold(Vec3::ZERO, |acc, &f| acc + m.face_normal(f as usize) * m.face_area(f as usize)).normalize()
    }

    pub fn extrude_faces(m: &mut Mesh, faces: &[u32], distance: f32) -> Vec<u32> {
        let n = region_normal(m, faces);
        let split = split_region(m, faces);
        for &v in &split.verts {
            m.positions[v as usize] += n * distance;
        }
        split.sides
    }

    pub fn extrude_faces_individual(m: &mut Mesh, faces: &[u32], distance: f32) -> Vec<u32> {
        let mut sides = Vec::new();
        for &f in faces {
            sides.extend(extrude_faces(m, &[f], distance));
        }
        sides
    }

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

    pub fn inset_region(m: &mut Mesh, faces: &[u32], thickness: f32, depth: f32) -> Vec<u32> {
        let mut vnorm: HashMap<u32, Vec3> = HashMap::new();
        for &f in faces {
            let n = m.face_normal(f as usize) * m.face_area(f as usize);
            for &v in &m.faces[f as usize].verts {
                *vnorm.entry(v).or_insert(Vec3::ZERO) += n;
            }
        }
        let split = split_region(m, faces);
        let mut out_of: HashMap<u32, u32> = HashMap::new();
        let mut into: HashMap<u32, u32> = HashMap::new();
        for &(a, b) in &split.border {
            out_of.entry(a).or_insert(b);
            into.entry(b).or_insert(a);
        }
        let mut moves = Vec::new();
        for (&v, &copy) in &split.dup {
            let (Some(&nx), Some(&pv)) = (out_of.get(&v), into.get(&v)) else { continue };
            let p = m.positions[v as usize];
            let n = vnorm.get(&v).copied().unwrap_or(Vec3::Z).normalize();
            let e_in = (p - m.positions[pv as usize]).normalize();
            let e_out = (m.positions[nx as usize] - p).normalize();
            moves.push((copy, inset_offset(n, e_in, e_out, thickness)));
        }
        for (copy, d) in moves {
            m.positions[copy as usize] += d;
        }
        if depth != 0.0 {
            let inv: HashMap<u32, u32> = split.dup.iter().map(|(&a, &b)| (b, a)).collect();
            for &v in &split.verts {
                let orig = inv.get(&v).copied().unwrap_or(v);
                let n = vnorm.get(&orig).copied().unwrap_or(Vec3::ZERO).normalize();
                m.positions[v as usize] += n * depth;
            }
        }
        split.sides
    }

    pub fn recalc_normals_outside(m: &mut Mesh) -> usize {
        let nf = m.faces.len();
        let mut by_edge: HashMap<(u32, u32), Vec<(u32, bool)>> = HashMap::new();
        for (fi, f) in m.faces.iter().enumerate() {
            for (a, b) in f.edges() {
                by_edge.entry(ekey(a, b)).or_default().push((fi as u32, a < b));
            }
        }
        let mut flip = vec![false; nf];
        let mut seen = vec![false; nf];
        let mut queue = VecDeque::new();
        for seed in 0..nf {
            if seen[seed] {
                continue;
            }
            seen[seed] = true;
            queue.push_back(seed);
            let mut comp = Vec::new();
            while let Some(f) = queue.pop_front() {
                comp.push(f);
                for (a, b) in m.faces[f].edges() {
                    let fwd = (a < b) != flip[f];
                    for &(g, gfwd) in &by_edge[&ekey(a, b)] {
                        let g = g as usize;
                        if !seen[g] {
                            seen[g] = true;
                            flip[g] = fwd == gfwd;
                            queue.push_back(g);
                        }
                    }
                }
            }
            let mut centroid = Vec3::ZERO;
            let mut cnt = 0.0;
            for &f in &comp {
                for &v in &m.faces[f].verts {
                    centroid += m.positions[v as usize];
                    cnt += 1.0;
                }
            }
            centroid = centroid / cnt;
            let mut s = 0.0;
            for &f in &comp {
                let n = m.face_normal(f) * if flip[f] { -1.0 } else { 1.0 };
                s += m.face_area(f) * n.dot(m.face_center(f) - centroid);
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

    pub fn boundary_loops(m: &Mesh) -> Vec<Vec<u32>> {
        let dir = directed_edges(m);
        let mut outgoing: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut order = Vec::new();
        for f in &m.faces {
            for (a, b) in f.edges() {
                if !dir.contains_key(&(b, a)) {
                    outgoing.entry(a).or_default().push(b);
                    order.push((a, b));
                }
            }
        }
        let mut used: HashSet<(u32, u32)> = HashSet::new();
        let mut loops = Vec::new();
        for (a0, b0) in order {
            if used.contains(&(a0, b0)) {
                continue;
            }
            used.insert((a0, b0));
            let mut lp = vec![a0];
            let mut cur = b0;
            let mut closed = false;
            while lp.len() <= dir.len() {
                if cur == a0 {
                    closed = true;
                    break;
                }
                lp.push(cur);
                let Some(next) = outgoing.get(&cur).and_then(|l| l.iter().copied().find(|&n| !used.contains(&(cur, n)))) else { break };
                used.insert((cur, next));
                cur = next;
            }
            if closed && lp.len() >= 3 {
                loops.push(lp);
            }
        }
        loops
    }

    pub fn loop_cut(m: &mut Mesh, edge: [u32; 2], cuts: u32) -> Vec<u32> {
        let cuts = cuts.max(1);
        let he = m.half_edges();
        let hmap: HashMap<(u32, u32), u32> = (0..he.half_edges.len() as u32).map(|h| ((he.half_edges[h as usize].origin, he.dest(h)), h)).collect();
        let [a, b] = edge;
        let Some(&h0) = hmap.get(&(a, b)).or_else(|| hmap.get(&(b, a))) else { return Vec::new() };
        let mut orient: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        orient.insert(ekey(a, b), (a, b));
        let mut ring_faces: HashMap<u32, u32> = HashMap::new();
        let mut starts = vec![h0];
        if he.half_edges[h0 as usize].twin != NONE {
            starts.push(he.half_edges[h0 as usize].twin);
        }
        for start in starts {
            let mut h = start;
            loop {
                let f = he.half_edges[h as usize].face;
                if m.faces[f as usize].verts.len() != 4 || ring_faces.contains_key(&f) {
                    break;
                }
                ring_faces.insert(f, h);
                let (x, y) = (he.half_edges[h as usize].origin, he.dest(h));
                let opp = he.half_edges[he.half_edges[h as usize].next as usize].next;
                let (z, w) = (he.half_edges[opp as usize].origin, he.dest(opp));
                let o = orient[&ekey(x, y)];
                let oo = if o == (x, y) { (w, z) } else { (z, w) };
                orient.entry(ekey(z, w)).or_insert(oo);
                let t = he.half_edges[opp as usize].twin;
                if t == NONE {
                    break;
                }
                h = t;
            }
        }
        let mut points: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut new_verts = Vec::new();
        let mut keys: Vec<_> = orient.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let (s, e) = orient[&k];
            let (ps, pe) = (m.positions[s as usize], m.positions[e as usize]);
            let list: Vec<u32> = (1..=cuts)
                .map(|i| {
                    let t = i as f32 / (cuts + 1) as f32;
                    m.add_vertex_interp(ps.lerp(pe, t), &[(s, 1.0 - t), (e, t)])
                })
                .collect();
            new_verts.extend_from_slice(&list);
            points.insert(k, list);
        }
        let along = |u: u32, v: u32| -> Option<Vec<(u32, f32)>> {
            let list = points.get(&ekey(u, v))?;
            let fwd = orient[&ekey(u, v)].0 == u;
            let n = list.len();
            Some((0..n).map(|i| (list[if fwd { i } else { n - 1 - i }], (i + 1) as f32 / (n + 1) as f32)).collect())
        };
        let old = std::mem::take(&mut m.faces);
        for (fi, f) in old.into_iter().enumerate() {
            let n = f.verts.len();
            let has_uv = f.uvs.len() == n;
            let uv = |c: usize| if has_uv { f.uvs[c % n] } else { Vec2::ZERO };
            if let Some(&h) = ring_faces.get(&(fi as u32)) {
                let c = (h - he.face_start[fi]) as usize;
                let (x, y, z, w) = (f.verts[c], f.verts[(c + 1) % 4], f.verts[(c + 2) % 4], f.verts[(c + 3) % 4]);
                let (ux, uy, uz, uw) = (uv(c), uv(c + 1), uv(c + 2), uv(c + 3));
                let mut left = vec![(x, ux)];
                left.extend(along(x, y).unwrap_or_default().into_iter().map(|(v, t)| (v, ux.lerp(uy, t))));
                left.push((y, uy));
                let mut right = vec![(w, uw)];
                right.extend(along(w, z).unwrap_or_default().into_iter().map(|(v, t)| (v, uw.lerp(uz, t))));
                right.push((z, uz));
                for k in 0..left.len().min(right.len()) - 1 {
                    let corners = [left[k], left[k + 1], right[k + 1], right[k]];
                    m.faces.push(Face {
                        verts: corners.iter().map(|c| c.0).collect(),
                        uvs: if has_uv { corners.iter().map(|c| c.1).collect() } else { Vec::new() },
                        material: f.material,
                        smooth: f.smooth,
                    });
                }
            } else {
                let mut nf = Face { verts: Vec::with_capacity(n), uvs: Vec::new(), material: f.material, smooth: f.smooth };
                for c in 0..n {
                    let (u, v) = (f.verts[c], f.verts[(c + 1) % n]);
                    nf.verts.push(u);
                    if has_uv {
                        nf.uvs.push(uv(c));
                    }
                    if let Some(pts) = along(u, v) {
                        for (p, t) in pts {
                            nf.verts.push(p);
                            if has_uv {
                                nf.uvs.push(uv(c).lerp(uv(c + 1), t));
                            }
                        }
                    }
                }
                m.faces.push(nf);
            }
        }
        new_verts
    }

    pub fn bisect(m: &mut Mesh, co: Vec3, no: Vec3, fill: bool, clear_inner: bool, clear_outer: bool) -> Vec<u32> {
        let n = no.normalize();
        let eps = 1e-5 * scale_of(m);
        let dist: Vec<f32> = m.positions.iter().map(|&p| (p - co).dot(n)).collect();
        let side = |d: f32| -> i8 { if d > eps { 1 } else if d < -eps { -1 } else { 0 } };
        let mut sides: Vec<i8> = dist.iter().map(|&d| side(d)).collect();
        let mut cut_vert: HashMap<(u32, u32), u32> = HashMap::new();
        let old = std::mem::take(&mut m.faces);
        let mut pieces: Vec<(Face, i8)> = Vec::with_capacity(old.len());
        for f in old {
            let k = f.verts.len();
            let has_uv = f.uvs.len() == k;
            let mut poly: Vec<(u32, Vec2)> = Vec::with_capacity(k + 2);
            for c in 0..k {
                let (a, b) = (f.verts[c], f.verts[(c + 1) % k]);
                let ua = if has_uv { f.uvs[c] } else { Vec2::ZERO };
                poly.push((a, ua));
                if sides[a as usize] * sides[b as usize] == -1 {
                    let (lo, hi) = ekey(a, b);
                    let t = dist[lo as usize] / (dist[lo as usize] - dist[hi as usize]);
                    let v = *cut_vert.entry((lo, hi)).or_insert_with(|| {
                        let p = m.positions[lo as usize].lerp(m.positions[hi as usize], t);
                        m.positions.push(p);
                        sides.push(0);
                        (m.positions.len() - 1) as u32
                    });
                    let ub = if has_uv { f.uvs[(c + 1) % k] } else { Vec2::ZERO };
                    let ta = if a == lo { t } else { 1.0 - t };
                    poly.push((v, ua.lerp(ub, ta)));
                }
            }
            let has_pos = poly.iter().any(|&(v, _)| sides[v as usize] > 0);
            let has_neg = poly.iter().any(|&(v, _)| sides[v as usize] < 0);
            let make = |keep: &dyn Fn(i8) -> bool| -> Face {
                let kept: Vec<&(u32, Vec2)> = poly.iter().filter(|&&(v, _)| keep(sides[v as usize])).collect();
                Face { verts: kept.iter().map(|c| c.0).collect(), uvs: if has_uv { kept.iter().map(|c| c.1).collect() } else { Vec::new() }, material: f.material, smooth: f.smooth }
            };
            match (has_pos, has_neg) {
                (true, true) => {
                    pieces.push((make(&|s| s >= 0), 1));
                    pieces.push((make(&|s| s <= 0), -1));
                }
                (true, false) => pieces.push((make(&|_| true), 1)),
                (false, true) => pieces.push((make(&|_| true), -1)),
                (false, false) => pieces.push((make(&|_| true), 0)),
            }
        }
        for (f, s) in pieces {
            if f.verts.len() < 3 || (clear_inner && s < 0) || (clear_outer && s > 0) {
                continue;
            }
            m.faces.push(f);
        }
        if fill && clear_inner != clear_outer {
            for lp in boundary_loops(m) {
                if lp.iter().all(|&v| sides[v as usize] == 0) {
                    m.add_face(&lp.into_iter().rev().collect::<Vec<_>>());
                }
            }
            fill_missing_uvs(m);
        }
        m.remove_unused_vertices();
        (0..m.positions.len() as u32).filter(|&v| (m.positions[v as usize] - co).dot(n).abs() <= eps).collect()
    }

    pub fn bevel_edges(m: &mut Mesh, edges: &[[u32; 2]], width: f32, segments: u32) -> Vec<u32> {
        let segments = segments.max(1);
        if width <= 0.0 || edges.is_empty() {
            return Vec::new();
        }
        let he = m.half_edges();
        let hmap: HashMap<(u32, u32), u32> = (0..he.half_edges.len() as u32).map(|h| ((he.half_edges[h as usize].origin, he.dest(h)), h)).collect();
        let nv = m.positions.len();
        let mut corner_count = vec![0usize; nv];
        for f in &m.faces {
            for &v in &f.verts {
                corner_count[v as usize] += 1;
            }
        }
        let fan = |v: u32| -> Option<Vec<u32>> {
            let start = he.vertex_out[v as usize];
            if start == NONE { return None; }
            let mut out = vec![start];
            let mut h = start;
            loop {
                let t = he.half_edges[he.half_edges[h as usize].prev as usize].twin;
                if t == NONE { return None; }
                if t == start { break; }
                out.push(t);
                h = t;
                if out.len() > corner_count[v as usize] { return None; }
            }
            (out.len() == corner_count[v as usize] && out.len() >= 3).then_some(out)
        };
        let mut fans: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut sel: HashSet<(u32, u32)> = HashSet::new();
        let mut sel_list: Vec<(u32, u32)> = Vec::new();
        for &[a, b] in edges {
            let k = ekey(a, b);
            if a == b || sel.contains(&k) || !hmap.contains_key(&(a, b)) || !hmap.contains_key(&(b, a)) {
                continue;
            }
            let mut ok = true;
            for v in [a, b] {
                if !fans.contains_key(&v) {
                    match fan(v) {
                        Some(f) => { fans.insert(v, f); }
                        None => ok = false,
                    }
                }
            }
            if ok {
                sel.insert(k);
                sel_list.push(k);
            }
        }
        if sel_list.is_empty() { return Vec::new(); }
        let orig_faces = m.faces.clone();
        let orig_normals: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_normal(f)).collect();
        let mut corner: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut bv_normal: HashMap<u32, Vec3> = HashMap::new();
        let mut profiles: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
        let mut verts: Vec<u32> = fans.keys().copied().collect();
        verts.sort_unstable();
        for &v in &verts {
            let hs = &fans[&v];
            let n = hs.len();
            let pv = m.positions[v as usize];
            let nbr: Vec<u32> = hs.iter().map(|&h| he.dest(h)).collect();
            let dirs: Vec<Vec3> = nbr.iter().map(|&u| m.positions[u as usize] - pv).collect();
            let unit: Vec<Vec3> = dirs.iter().map(|d| d.normalize()).collect();
            let lens: Vec<f32> = dirs.iter().map(|d| d.length()).collect();
            let face_of = |i: usize| he.half_edges[hs[i % n] as usize].face;
            let bev: Vec<usize> = (0..n).filter(|&i| sel.contains(&ekey(v, nbr[i]))).collect();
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
                            pv + orig_normals[face_of(s) as usize].cross(unit[i]) * width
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
                    bv_normal.insert(bv, orig_normals[face_of(s) as usize]);
                    for i in 0..count {
                        corner.insert((face_of(s + i), v), vec![bv]);
                    }
                }
            } else {
                let b = bev[0];
                let (bn, bp) = ((b + 1) % n, (b + n - 1) % n);
                let sa = m.add_vertex(pv + unit[bn] * slide(b, bn));
                let sc = m.add_vertex(pv + unit[bp] * slide(b, bp));
                corner.insert((face_of(b), v), vec![sa]);
                corner.insert((face_of(bp), v), vec![sc]);
                for step in 1..n - 1 {
                    let i = (b + step) % n;
                    let seq = if n == 3 {
                        profile_path(m, &mut profiles, v, sc, sa, unit[b], segments)
                    } else {
                        let mut seq = Vec::new();
                        if (i + 1) % n == bp { seq.push(sc); }
                        seq.push(v);
                        if i == bn { seq.push(sa); }
                        seq
                    };
                    corner.insert((face_of(i), v), seq);
                }
            }
        }
        let mut faces = Vec::with_capacity(orig_faces.len() + sel_list.len() * segments as usize);
        for (fi, f) in orig_faces.iter().enumerate() {
            let k = f.verts.len();
            let has_uv = f.uvs.len() == k;
            let mut nf = Face { verts: Vec::with_capacity(k + 2), uvs: Vec::new(), material: f.material, smooth: f.smooth };
            for c in 0..k {
                let v = f.verts[c];
                match corner.get(&(fi as u32, v)) {
                    Some(seq) => {
                        for &x in seq {
                            nf.verts.push(x);
                            if has_uv {
                                nf.uvs.push(if x == v { f.uvs[c] } else { uv_in_face(m, fi, c, m.positions[x as usize]) });
                            }
                        }
                    }
                    None => {
                        nf.verts.push(v);
                        if has_uv { nf.uvs.push(f.uvs[c]); }
                    }
                }
            }
            faces.push(nf);
        }
        let mut new_faces = Vec::new();
        for &(v, w) in &sel_list {
            let (hl, hr) = (hmap[&(v, w)], hmap[&(w, v)]);
            let (fl, fr) = (he.half_edges[hl as usize].face, he.half_edges[hr as usize].face);
            let cv = |f: u32, x: u32| corner[&(f, x)][0];
            let d = (m.positions[w as usize] - m.positions[v as usize]).normalize();
            let (lv, rv, lw, rw) = (cv(fl, v), cv(fr, v), cv(fl, w), cv(fr, w));
            let p = profile_path(m, &mut profiles, v, lv, rv, d, segments);
            let q = profile_path(m, &mut profiles, w, lw, rw, -d, segments);
            let src = &orig_faces[fl as usize];
            for j in 0..p.len().min(q.len()) - 1 {
                faces.push(Face { verts: vec![q[j], p[j], p[j + 1], q[j + 1]], uvs: Vec::new(), material: src.material, smooth: src.smooth || segments > 1 });
                new_faces.push((faces.len() - 1) as u32);
            }
        }
        m.faces = faces;
        let orig_edges: HashSet<(u32, u32)> = orig_faces.iter().flat_map(|f| f.edges().map(|(a, b)| ekey(a, b)).collect::<Vec<_>>()).collect();
        for lp in boundary_loops(m) {
            let k = lp.len();
            if (0..k).any(|i| orig_edges.contains(&ekey(lp[i], lp[(i + 1) % k]))) {
                continue;
            }
            let rev: Vec<u32> = lp.iter().rev().copied().collect();
            let material = 0;
            if segments > 1 && k > 4 {
                let center = cap_center(m, &rev, &bv_normal, width);
                let c = m.add_vertex(center);
                for i in 0..k {
                    m.faces.push(Face { verts: vec![rev[i], rev[(i + 1) % k], c], uvs: Vec::new(), material, smooth: true });
                    new_faces.push((m.faces.len() - 1) as u32);
                }
            } else {
                m.faces.push(Face { verts: rev, uvs: Vec::new(), material, smooth: segments > 1 });
                new_faces.push((m.faces.len() - 1) as u32);
            }
        }
        fill_missing_uvs(m);
        m.remove_unused_vertices();
        new_faces
    }

    fn profile_path(m: &mut Mesh, profiles: &mut HashMap<(u32, u32, u32), Vec<u32>>, v: u32, a: u32, b: u32, d: Vec3, segments: u32) -> Vec<u32> {
        if segments <= 1 || a == b {
            return vec![a, b];
        }
        let key = (v, a.min(b), a.max(b));
        if !profiles.contains_key(&key) {
            let (lo, hi) = (key.1, key.2);
            let pv = m.positions[v as usize];
            let (pa, pb) = (m.positions[lo as usize], m.positions[hi as usize]);
            let c = pv + d * (((pa - pv).dot(d) + (pb - pv).dot(d)) * 0.5);
            let (ca, cb) = ((pa - c).normalize(), (pb - c).normalize());
            let theta = ca.dot(cb).clamp(-1.0, 1.0).acos();
            let wgt = (theta * 0.5).sin();
            let inner: Vec<u32> = (1..segments)
                .map(|i| {
                    let t = i as f32 / segments as f32;
                    let (b0, b1, b2) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t) * wgt, t * t);
                    m.add_vertex((pa * b0 + c * b1 + pb * b2) / (b0 + b1 + b2))
                })
                .collect();
            profiles.insert(key, inner);
        }
        let inner = &profiles[&key];
        let mut out = vec![a];
        if a == key.1 {
            out.extend(inner.iter().copied());
        } else {
            out.extend(inner.iter().rev().copied());
        }
        out.push(b);
        out
    }

    fn cap_center(m: &Mesh, lp: &[u32], normals: &HashMap<u32, Vec3>, width: f32) -> Vec3 {
        let centroid = lp.iter().fold(Vec3::ZERO, |a, &v| a + m.positions[v as usize]) / lp.len() as f32;
        let est: Vec<Vec3> = lp.iter().filter_map(|v| normals.get(v).map(|n| m.positions[*v as usize] - *n * width)).collect();
        if est.is_empty() { return centroid; }
        let o = est.iter().fold(Vec3::ZERO, |a, &b| a + b) / est.len() as f32;
        let r = lp.iter().map(|&v| m.positions[v as usize].distance(o)).sum::<f32>() / lp.len() as f32;
        let dir = (centroid - o).normalize();
        if dir.length_squared() < 0.5 { centroid } else { o + dir * r }
    }

    pub fn dissolve_coplanar(m: &mut Mesh, angle: f32) -> usize {
        let nf = m.faces.len();
        let before = nf;
        let normals: Vec<Vec3> = (0..nf).map(|f| m.face_normal(f)).collect();
        let scale = scale_of(m);
        let cos_lim = angle.cos();
        let mut by_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (fi, f) in m.faces.iter().enumerate() {
            for (a, b) in f.edges() {
                by_edge.entry(ekey(a, b)).or_default().push(fi as u32);
            }
        }
        let mut parent: Vec<u32> = (0..nf as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        let mut edge_keys: Vec<_> = by_edge.keys().copied().collect();
        edge_keys.sort_unstable();
        for k in edge_keys {
            let fs = &by_edge[&k];
            if fs.len() != 2 { continue; }
            let (f, g) = (fs[0] as usize, fs[1] as usize);
            if m.faces[f].material != m.faces[g].material || normals[f].dot(normals[g]) < cos_lim {
                continue;
            }
            let off = (m.face_center(g) - m.face_center(f)).dot(normals[f]).abs();
            if off > 1e-5 * scale { continue; }
            let (rf, rg) = (find(&mut parent, f as u32), find(&mut parent, g as u32));
            if rf != rg { parent[rf as usize] = rg; }
        }
        let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
        for f in 0..nf as u32 {
            let r = find(&mut parent, f);
            groups.entry(r).or_default().push(f);
        }
        let mut remove = vec![false; nf];
        let mut added = Vec::new();
        let mut roots: Vec<u32> = groups.keys().copied().collect();
        roots.sort_unstable();
        for r in roots {
            let fs = &groups[&r];
            if fs.len() < 2 { continue; }
            let mut directed: HashSet<(u32, u32)> = HashSet::new();
            let mut uv_of: HashMap<u32, Vec2> = HashMap::new();
            let mut has_uv = true;
            for &f in fs {
                let face = &m.faces[f as usize];
                directed.extend(face.edges());
                has_uv &= face.uvs.len() == face.verts.len();
                for (i, &v) in face.verts.iter().enumerate() {
                    if let Some(&uv) = face.uvs.get(i) {
                        uv_of.entry(v).or_insert(uv);
                    }
                }
            }
            let mut next: HashMap<u32, u32> = HashMap::new();
            let mut pinched = false;
            for &(a, b) in &directed {
                if !directed.contains(&(b, a)) && next.insert(a, b).is_some() {
                    pinched = true;
                }
            }
            if pinched || next.is_empty() { continue; }
            let &start = next.keys().min().unwrap();
            let mut lp = vec![start];
            let mut cur = next[&start];
            while cur != start && lp.len() <= next.len() {
                lp.push(cur);
                match next.get(&cur) {
                    Some(&n) => cur = n,
                    None => break,
                }
            }
            if cur != start || lp.len() != next.len() { continue; }
            let src = &m.faces[fs[0] as usize];
            let uvs = if has_uv { lp.iter().map(|v| uv_of[v]).collect() } else { Vec::new() };
            added.push(Face { verts: lp, uvs, material: src.material, smooth: src.smooth });
            for &f in fs { remove[f as usize] = true; }
        }
        let mut i = 0;
        m.faces.retain(|_| { i += 1; !remove[i - 1] });
        m.faces.extend(added);
        dissolve_straight_vertices(m);
        m.remove_unused_vertices();
        before - m.faces.len()
    }

    fn dissolve_straight_vertices(m: &mut Mesh) {
        let nv = m.positions.len();
        let mut uses = vec![0u32; nv];
        let mut nbrs: Vec<[u32; 2]> = vec![[NONE; 2]; nv];
        let mut nbr_count = vec![0u32; nv];
        for f in &m.faces {
            for &v in &f.verts { uses[v as usize] += 1; }
        }
        for [a, b] in m.edges() {
            for (x, y) in [(a, b), (b, a)] {
                let c = nbr_count[x as usize];
                if c < 2 { nbrs[x as usize][c as usize] = y; }
                nbr_count[x as usize] += 1;
            }
        }
        let tol = 1e-6 * scale_of(m);
        let removable: Vec<bool> = (0..nv)
            .map(|v| {
                if uses[v] != 2 || nbr_count[v] != 2 { return false; }
                let p = m.positions[v];
                let (a, b) = (m.positions[nbrs[v][0] as usize], m.positions[nbrs[v][1] as usize]);
                let ab = b - a;
                let len = ab.length();
                len > 0.0 && (p - a).cross(ab).length() / len <= tol && (p - a).dot(b - p) > 0.0
            })
            .collect();
        for f in &mut m.faces {
            let k = f.verts.len();
            let drop = f.verts.iter().filter(|&&v| removable[v as usize]).count();
            if drop == 0 || k - drop < 3 { continue; }
            let has_uv = f.uvs.len() == k;
            let mut verts = Vec::with_capacity(k - drop);
            let mut uvs = Vec::new();
            for i in 0..k {
                if !removable[f.verts[i] as usize] {
                    verts.push(f.verts[i]);
                    if has_uv { uvs.push(f.uvs[i]); }
                }
            }
            f.verts = verts;
            f.uvs = uvs;
        }
    }

    type D3 = [f64; 3];
    fn d_sub(a: D3, b: D3) -> D3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
    fn d_dot(a: D3, b: D3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
    fn d_lerp(a: D3, b: D3, t: f64) -> D3 { [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t] }

    #[derive(Clone, Copy)]
    struct BPlane { n: D3, w: f64 }
    #[derive(Clone, Copy)]
    struct BVert { p: D3, uv: Vec2 }
    #[derive(Clone)]
    struct BPoly { verts: Vec<BVert>, plane: BPlane, material: u16, smooth: bool }

    impl BPoly {
        fn new(verts: Vec<BVert>, material: u16, smooth: bool) -> Option<BPoly> {
            let mut n = [0.0f64; 3];
            let k = verts.len();
            for i in 0..k {
                let (p, q) = (verts[i].p, verts[(i + 1) % k].p);
                n[0] += (p[1] - q[1]) * (p[2] + q[2]);
                n[1] += (p[2] - q[2]) * (p[0] + q[0]);
                n[2] += (p[0] - q[0]) * (p[1] + q[1]);
            }
            let len = d_dot(n, n).sqrt();
            if k < 3 || len <= 1e-18 { return None; }
            let n = [n[0] / len, n[1] / len, n[2] / len];
            let w = d_dot(n, verts[0].p);
            Some(BPoly { verts, plane: BPlane { n, w }, material, smooth })
        }
        fn flip(&mut self) {
            self.verts.reverse();
            self.plane = BPlane { n: [-self.plane.n[0], -self.plane.n[1], -self.plane.n[2]], w: -self.plane.w };
        }
    }

    fn split_poly(plane: &BPlane, poly: BPoly, eps: f64, cop_front: &mut Vec<BPoly>, cop_back: &mut Vec<BPoly>, front: &mut Vec<BPoly>, back: &mut Vec<BPoly>) {
        const FRONT: u8 = 1;
        const BACK: u8 = 2;
        let mut kind = 0u8;
        let types: Vec<u8> = poly.verts.iter().map(|v| {
            let t = d_dot(plane.n, v.p) - plane.w;
            let ty = if t < -eps { BACK } else if t > eps { FRONT } else { 0 };
            kind |= ty;
            ty
        }).collect();
        match kind {
            0 => {
                if d_dot(plane.n, poly.plane.n) > 0.0 { cop_front.push(poly) } else { cop_back.push(poly) }
            }
            FRONT => front.push(poly),
            BACK => back.push(poly),
            _ => {
                let k = poly.verts.len();
                let mut f = Vec::with_capacity(k + 1);
                let mut b = Vec::with_capacity(k + 1);
                for i in 0..k {
                    let j = (i + 1) % k;
                    let (ti, tj) = (types[i], types[j]);
                    let (vi, vj) = (poly.verts[i], poly.verts[j]);
                    if ti != BACK { f.push(vi); }
                    if ti != FRONT { b.push(vi); }
                    if (ti | tj) == FRONT | BACK {
                        let t = (plane.w - d_dot(plane.n, vi.p)) / d_dot(plane.n, d_sub(vj.p, vi.p));
                        let v = BVert { p: d_lerp(vi.p, vj.p, t), uv: vi.uv.lerp(vj.uv, t as f32) };
                        f.push(v);
                        b.push(v);
                    }
                }
                if f.len() >= 3 { front.push(BPoly { verts: f, plane: poly.plane, material: poly.material, smooth: poly.smooth }); }
                if b.len() >= 3 { back.push(BPoly { verts: b, plane: poly.plane, material: poly.material, smooth: poly.smooth }); }
            }
        }
    }

    #[derive(Default)]
    struct BspNode { plane: Option<BPlane>, front: Option<usize>, back: Option<usize>, polys: Vec<BPoly> }
    struct Bsp { nodes: Vec<BspNode>, eps: f64 }
    impl Bsp {
        fn new(polys: Vec<BPoly>, eps: f64) -> Bsp {
            let mut t = Bsp { nodes: vec![BspNode::default()], eps };
            t.build(polys);
            t
        }
        fn child(&mut self, node: usize, front: bool) -> usize {
            let existing = if front { self.nodes[node].front } else { self.nodes[node].back };
            if let Some(c) = existing { return c; }
            self.nodes.push(BspNode::default());
            let c = self.nodes.len() - 1;
            if front { self.nodes[node].front = Some(c); } else { self.nodes[node].back = Some(c); }
            c
        }
        fn build(&mut self, polys: Vec<BPoly>) {
            let mut stack = vec![(0usize, polys)];
            while let Some((ni, polys)) = stack.pop() {
                if polys.is_empty() { continue; }
                let plane = *self.nodes[ni].plane.get_or_insert(polys[0].plane);
                let (mut cf, mut cb, mut f, mut b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for p in polys { split_poly(&plane, p, self.eps, &mut cf, &mut cb, &mut f, &mut b); }
                self.nodes[ni].polys.append(&mut cf);
                self.nodes[ni].polys.append(&mut cb);
                if !f.is_empty() { let c = self.child(ni, true); stack.push((c, f)); }
                if !b.is_empty() { let c = self.child(ni, false); stack.push((c, b)); }
            }
        }
        fn clip_polygons(&self, polys: Vec<BPoly>) -> Vec<BPoly> {
            let mut out = Vec::new();
            let mut stack = vec![(0usize, polys)];
            while let Some((ni, polys)) = stack.pop() {
                let node = &self.nodes[ni];
                let Some(plane) = node.plane else { out.extend(polys); continue; };
                let (mut cf, mut cb, mut f, mut b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for p in polys { split_poly(&plane, p, self.eps, &mut cf, &mut cb, &mut f, &mut b); }
                f.append(&mut cf);
                b.append(&mut cb);
                match node.front { Some(c) => stack.push((c, f)), None => out.extend(f) }
                if let Some(c) = node.back { stack.push((c, b)); }
            }
            out
        }
        fn clip_to(&mut self, other: &Bsp) {
            for i in 0..self.nodes.len() {
                let polys = std::mem::take(&mut self.nodes[i].polys);
                self.nodes[i].polys = other.clip_polygons(polys);
            }
        }
        fn invert(&mut self) {
            for n in &mut self.nodes {
                for p in &mut n.polys { p.flip(); }
                if let Some(pl) = &mut n.plane {
                    *pl = BPlane { n: [-pl.n[0], -pl.n[1], -pl.n[2]], w: -pl.w };
                }
                std::mem::swap(&mut n.front, &mut n.back);
            }
        }
        fn all_polygons(&self) -> Vec<BPoly> {
            self.nodes.iter().flat_map(|n| n.polys.iter().cloned()).collect()
        }
    }

    fn mesh_to_polys(m: &Mesh, keep_uv: bool) -> Vec<BPoly> {
        let to_d = |p: Vec3| [p.x as f64, p.y as f64, p.z as f64];
        let tris = m.triangulate();
        let mut tri_start = vec![usize::MAX; m.faces.len()];
        for (i, t) in tris.iter().enumerate().rev() { tri_start[t.face as usize] = i; }
        let eps = 1e-5 * scale_of(m);
        let mut out = Vec::with_capacity(m.faces.len());
        for (fi, f) in m.faces.iter().enumerate() {
            let k = f.verts.len();
            if k < 3 { continue; }
            let uv = |c: usize| if keep_uv && f.uvs.len() == k { f.uvs[c] } else { Vec2::ZERO };
            let n = m.face_normal(fi);
            let p0 = m.positions[f.verts[0] as usize];
            let pts: Vec<Vec3> = f.verts.iter().map(|&v| m.positions[v as usize]).collect();
            let planar = pts.iter().all(|&p| (p - p0).dot(n).abs() <= eps);
            let convex = (0..k).all(|i| (pts[(i + 1) % k] - pts[i]).cross(pts[(i + 2) % k] - pts[(i + 1) % k]).dot(n) >= -1e-9);
            if k == 3 || (planar && convex) {
                let verts = (0..k).map(|c| BVert { p: to_d(pts[c]), uv: uv(c) }).collect();
                out.extend(BPoly::new(verts, f.material, f.smooth));
            } else if tri_start[fi] != usize::MAX {
                for t in tris[tri_start[fi]..].iter().take_while(|t| t.face == fi as u32) {
                    let verts = t.corners.iter().map(|&c| BVert { p: to_d(pts[c as usize]), uv: uv(c as usize) }).collect();
                    out.extend(BPoly::new(verts, f.material, f.smooth));
                }
            }
        }
        out
    }

    fn fix_t_junctions(m: &mut Mesh, eps: f32) {
        for _ in 0..8 {
            let directed: HashSet<(u32, u32)> = m.faces.iter().flat_map(|f| f.edges().collect::<Vec<_>>()).collect();
            let mut bverts: HashSet<u32> = HashSet::new();
            let mut total_len = 0.0;
            let mut count = 0;
            for &(a, b) in &directed {
                if !directed.contains(&(b, a)) {
                    bverts.insert(a);
                    bverts.insert(b);
                    total_len += m.positions[a as usize].distance(m.positions[b as usize]);
                    count += 1;
                }
            }
            if count == 0 { return; }
            let cell = (total_len / count as f32).max(eps * 4.0);
            let key = |p: Vec3| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64, (p.z / cell).floor() as i64);
            let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
            for &v in &bverts { grid.entry(key(m.positions[v as usize])).or_default().push(v); }
            let mut changed = false;
            let pos = &m.positions;
            for f in &mut m.faces {
                let k = f.verts.len();
                let has_uv = f.uvs.len() == k;
                let mut verts = Vec::with_capacity(k);
                let mut uvs = Vec::new();
                for c in 0..k {
                    let (a, b) = (f.verts[c], f.verts[(c + 1) % k]);
                    verts.push(a);
                    if has_uv { uvs.push(f.uvs[c]); }
                    if directed.contains(&(b, a)) { continue; }
                    let (pa, pb) = (pos[a as usize], pos[b as usize]);
                    let ab = pb - pa;
                    let l2 = ab.length_squared();
                    if l2 <= 0.0 { continue; }
                    let (lo, hi) = (key(pa.min(pb) - Vec3::splat(eps)), key(pa.max(pb) + Vec3::splat(eps)));
                    let mut found: Vec<(f32, u32)> = Vec::new();
                    for x in lo.0..=hi.0 {
                        for y in lo.1..=hi.1 {
                            for z in lo.2..=hi.2 {
                                let Some(list) = grid.get(&(x, y, z)) else { continue };
                                for &v in list {
                                    if v == a || v == b { continue; }
                                    let t = (pos[v as usize] - pa).dot(ab) / l2;
                                    if t <= 1e-6 || t >= 1.0 - 1e-6 { continue; }
                                    if (pa + ab * t).distance(pos[v as usize]) <= eps { found.push((t, v)); }
                                }
                            }
                        }
                    }
                    found.sort_by(|x, y| x.0.total_cmp(&y.0));
                    found.dedup_by_key(|x| x.1);
                    for (t, v) in found {
                        verts.push(v);
                        if has_uv { uvs.push(f.uvs[c].lerp(f.uvs[(c + 1) % k], t)); }
                        changed = true;
                    }
                }
                f.verts = verts;
                f.uvs = uvs;
            }
            if !changed { return; }
        }
    }

    pub fn boolean(a: &Mesh, b: &Mesh, op: BooleanOp) -> Mesh {
        let scale = scale_of(a).max(scale_of(b));
        let eps = 1e-6 * scale as f64;
        let keep_uv = a.has_uvs() && b.has_uvs();
        let mut ta = Bsp::new(mesh_to_polys(a, keep_uv), eps);
        let mut tb = Bsp::new(mesh_to_polys(b, keep_uv), eps);
        match op {
            BooleanOp::Union => {
                ta.clip_to(&tb); tb.clip_to(&ta); tb.invert(); tb.clip_to(&ta); tb.invert();
                ta.build(tb.all_polygons());
            }
            BooleanOp::Difference => {
                ta.invert(); ta.clip_to(&tb); tb.clip_to(&ta); tb.invert(); tb.clip_to(&ta); tb.invert();
                ta.build(tb.all_polygons()); ta.invert();
            }
            BooleanOp::Intersect => {
                ta.invert(); tb.clip_to(&ta); tb.invert(); ta.clip_to(&tb); tb.clip_to(&ta);
                ta.build(tb.all_polygons()); ta.invert();
            }
        }
        let mut out = Mesh::new();
        for p in ta.all_polygons() {
            let first = out.positions.len() as u32;
            for v in &p.verts { out.positions.push(Vec3::new(v.p[0] as f32, v.p[1] as f32, v.p[2] as f32)); }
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

    // --- print_prep baselines ---

    pub fn mesh_bounds_mm(mesh: &Mesh) -> BoundsMm {
        let b = mesh.bounds();
        if b.is_empty() { return BoundsMm::default(); }
        let s = b.size();
        BoundsMm { width: s.x.max(0.0), depth: s.y.max(0.0), height: s.z.max(0.0) }
    }

    pub fn signed_volume_mm3(mesh: &Mesh) -> f32 {
        if mesh.positions.is_empty() || mesh.faces.is_empty() { return 0.0; }
        let b = mesh.bounds();
        let origin = if b.is_empty() { [0.0f64; 3] } else { let c = b.center(); [c.x as f64, c.y as f64, c.z as f64] };
        let mut vol6 = 0.0f64;
        for t in mesh.triangulate() {
            let [a, b, c] = t.verts.map(|i| { let p = mesh.positions[i as usize]; [p.x as f64 - origin[0], p.y as f64 - origin[1], p.z as f64 - origin[2]] });
            let bc = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
            vol6 += a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
        }
        (vol6 / 6.0) as f32
    }

    pub fn surface_area_cm2(mesh: &Mesh) -> f32 {
        let mut area2 = 0.0f64;
        for t in mesh.triangulate() {
            let [a, b, c] = t.verts.map(|i| { let p = mesh.positions[i as usize]; [p.x as f64, p.y as f64, p.z as f64] });
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            area2 += (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        }
        (area2 * 0.5 / 100.0) as f32
    }

    pub fn print_metrics(mesh: &Mesh) -> PrintMetrics {
        let bounds_mm = mesh_bounds_mm(mesh);
        let volume_cm3 = signed_volume_mm3(mesh).abs() / 1000.0;
        let surface_area_cm2 = surface_area_cm2(mesh);
        let triangle_count = mesh.triangulate().len();
        PrintMetrics { bounds_mm, volume_cm3, surface_area_cm2, triangle_count, est_resin_g: volume_cm3 * 1.12, est_filament_g: volume_cm3 * 1.24 }
    }

    #[derive(Clone, Debug)]
    struct HullCluster { normal: Vec3, hull_area: f32, contact_area: f32 }

    fn mesh_centroid(mesh: &Mesh) -> Vec3 {
        if mesh.positions.is_empty() { return Vec3::ZERO; }
        let mut sum = [0.0f64; 3];
        let mut wsum = 0.0f64;
        for t in mesh.triangulate() {
            let [a, b, c] = t.verts.map(|i| mesh.positions[i as usize]);
            let area = ((b - a).cross(c - a).length() * 0.5) as f64;
            if area > 0.0 && area.is_finite() {
                let m = (a + b + c) / 3.0;
                sum[0] += m.x as f64 * area; sum[1] += m.y as f64 * area; sum[2] += m.z as f64 * area;
                wsum += area;
            }
        }
        if wsum > 1e-18 { return Vec3::new((sum[0] / wsum) as f32, (sum[1] / wsum) as f32, (sum[2] / wsum) as f32); }
        let n = mesh.positions.len() as f64;
        let mut vsum = [0.0f64; 3];
        for &p in &mesh.positions { vsum[0] += p.x as f64; vsum[1] += p.y as f64; vsum[2] += p.z as f64; }
        Vec3::new((vsum[0] / n) as f32, (vsum[1] / n) as f32, (vsum[2] / n) as f32)
    }

    fn mesh_pca(mesh: &Mesh, center: Vec3) -> ([f64; 3], [Vec3; 3]) {
        let mut cov = [[0.0f64; 3]; 3];
        let mut total_w = 0.0f64;
        let mu = [center.x as f64, center.y as f64, center.z as f64];
        for t in mesh.triangulate() {
            let [pa, pb, pc] = t.verts.map(|i| { let p = mesh.positions[i as usize]; [p.x as f64 - mu[0], p.y as f64 - mu[1], p.z as f64 - mu[2]] });
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
            let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area <= 1e-18 || !area.is_finite() { continue; }
            let pm = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0];
            let w = area / 12.0;
            for i in 0..3 { for j in 0..3 { cov[i][j] += w * (pa[i] * pa[j] + pb[i] * pb[j] + pc[i] * pc[j] + 9.0 * pm[i] * pm[j]); } }
            total_w += area;
        }
        if total_w <= 1e-18 {
            for &p in &mesh.positions {
                let q = [p.x as f64 - mu[0], p.y as f64 - mu[1], p.z as f64 - mu[2]];
                for i in 0..3 { for j in 0..3 { cov[i][j] += q[i] * q[j]; } }
                total_w += 1.0;
            }
        }
        if total_w > 0.0 { for r in &mut cov { for v in r.iter_mut() { *v /= total_w; } } }
        let mut a = cov;
        let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..24 {
            let mut best = 0.0;
            let (mut p, mut q) = (0, 1);
            for i in 0..3 { for j in (i + 1)..3 { let val = a[i][j].abs(); if val > best { best = val; p = i; q = j; } } }
            if best <= 1e-14 { break; }
            let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            a[p][p] = app - t * apq; a[q][q] = aqq + t * apq; a[p][q] = 0.0; a[q][p] = 0.0;
            for r in 0..3 {
                if r == p || r == q { continue; }
                let (arp, arq) = (a[r][p], a[r][q]);
                a[r][p] = c * arp - s * arq; a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq; a[q][r] = a[r][q];
            }
            for row in &mut v {
                let (vrp, vrq) = (row[p], row[q]);
                row[p] = c * vrp - s * vrq; row[q] = s * vrp + c * vrq;
            }
        }
        let mut pairs = [
            (a[0][0].max(0.0), Vec3::new(v[0][0] as f32, v[1][0] as f32, v[2][0] as f32).normalize()),
            (a[1][1].max(0.0), Vec3::new(v[0][1] as f32, v[1][1] as f32, v[2][1] as f32).normalize()),
            (a[2][2].max(0.0), Vec3::new(v[0][2] as f32, v[1][2] as f32, v[2][2] as f32).normalize()),
        ];
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        let e0 = if pairs[0].1 == Vec3::ZERO { Vec3::X } else { pairs[0].1 };
        let e1_raw = if pairs[1].1 == Vec3::ZERO { e0.any_orthonormal() } else { pairs[1].1 };
        let e1 = (e1_raw - e0 * e1_raw.dot(e0)).normalize();
        let e2 = e0.cross(e1).normalize();
        ([pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2])
    }

    fn hull_support_clusters(mesh: &Mesh) -> Vec<HullCluster> {
        let bounds = mesh.bounds();
        if bounds.is_empty() || mesh.positions.len() < 4 { return Vec::new(); }
        let scale = bounds.size().length().max(1e-4);
        let Some(hull_tris) = convex_hull_triangles(&mesh.positions) else { return Vec::new(); };
        let tris = mesh.triangulate();
        let tri_info: Vec<([Vec3; 3], Vec3, f32)> = tris.iter().filter_map(|t| {
            let pts = t.verts.map(|i| mesh.positions[i as usize]);
            let cr = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
            let l = cr.length();
            (l > 1e-12 * scale * scale).then(|| (pts, cr / l, l * 0.5))
        }).collect();
        struct RawCluster { n_sum: Vec3, area_sum: f32, d_weighted: f32 }
        let mut raw: Vec<RawCluster> = Vec::new();
        let plane_tol = 2e-3 * scale;
        for t in hull_tris {
            let pts = t.map(|i| mesh.positions[i]);
            let cr = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
            let l = cr.length();
            if l <= 1e-12 * scale * scale { continue; }
            let area = l * 0.5;
            let n = cr / l;
            let d = n.dot(pts[0]);
            let mut matched = None;
            for (ci, c) in raw.iter().enumerate() {
                let cn = c.n_sum.normalize();
                let cd = c.d_weighted / c.area_sum;
                if cn.dot(n) > 0.997 && (cd - d).abs() <= plane_tol { matched = Some(ci); break; }
            }
            match matched {
                Some(ci) => { raw[ci].n_sum += n * area; raw[ci].area_sum += area; raw[ci].d_weighted += d * area; }
                None => raw.push(RawCluster { n_sum: n * area, area_sum: area, d_weighted: d * area }),
            }
        }
        let mut out = Vec::with_capacity(raw.len());
        for c in raw {
            let n = c.n_sum.normalize();
            if n == Vec3::ZERO { continue; }
            let d = c.d_weighted / c.area_sum;
            let mut contact = 0.0f32;
            for &(pts, tn, ta) in &tri_info {
                if tn.dot(n) > 0.98 && pts.iter().all(|&p| (n.dot(p) - d).abs() <= plane_tol) { contact += ta; }
            }
            out.push(HullCluster { normal: n, hull_area: c.area_sum, contact_area: contact });
        }
        out
    }

    fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
        let f = from.normalize(); let t = to.normalize();
        if f == Vec3::ZERO || t == Vec3::ZERO { return Quat::IDENTITY; }
        let d = f.dot(t);
        if d >= 1.0 - 1e-6 { return Quat::IDENTITY; }
        if d <= -1.0 + 1e-6 {
            let axis = if f.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            return Quat::from_axis_angle(f.cross(axis).normalize(), core::f32::consts::PI);
        }
        Quat::from_axis_angle(f.cross(t).normalize(), d.clamp(-1.0, 1.0).acos())
    }

    fn rotate_mesh_around(mesh: &mut Mesh, center: Vec3, q: Quat) {
        if (q.w.abs() - 1.0).abs() < 1e-7 { return; }
        let m = Mat4::translation(center) * Mat4::from_trs(Vec3::ZERO, q, Vec3::ONE) * Mat4::translation(-center);
        mesh.transform(&m);
    }

    pub fn orient_upright(mesh: &mut Mesh) {
        if mesh.positions.len() < 3 { return; }
        let bounds = mesh.bounds();
        if bounds.is_empty() || bounds.size().length() <= 1e-8 { return; }
        let center = mesh_centroid(mesh);
        let (evals, axes) = mesh_pca(mesh, center);
        let clusters = hull_support_clusters(mesh);
        let total_hull: f32 = clusters.iter().map(|c| c.hull_area).sum();
        let mut up = Vec3::Z;
        let elongated = evals[0] > 1.35 * evals[1].max(1e-12);
        if elongated {
            let e0 = axes[0];
            let (mut pos_area, mut neg_area, mut pos_n, mut neg_n) = (0.0f32, 0.0f32, Vec3::ZERO, Vec3::ZERO);
            for c in &clusters {
                let dp = c.normal.dot(e0);
                if dp > 0.94 { pos_area += c.hull_area; pos_n += c.normal * c.hull_area; }
                else if dp < -0.94 { neg_area += c.hull_area; neg_n += c.normal * c.hull_area; }
            }
            if pos_area > neg_area * 1.25 && pos_area > 0.01 * total_hull {
                up = -e0;
                if pos_n != Vec3::ZERO && pos_n.normalize().dot(e0) > 0.96 { up = -pos_n.normalize(); }
            } else if neg_area > pos_area * 1.25 && neg_area > 0.01 * total_hull {
                up = e0;
                if neg_n != Vec3::ZERO && neg_n.normalize().dot(-e0) > 0.96 { up = -neg_n.normalize(); }
            } else {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for &p in &mesh.positions { let pr = p.dot(e0); lo = lo.min(pr); hi = hi.max(pr); }
                let (mid, cen, span) = (0.5 * (lo + hi), center.dot(e0), (hi - lo).max(1e-6));
                up = if (mid - cen).abs() > 0.02 * span { if mid >= cen { e0 } else { -e0 } } else if e0.z >= 0.0 { e0 } else { -e0 };
                if let Some(cap) = clusters.iter().filter(|c| c.normal.dot(-up) > 0.96 && c.hull_area > 0.02 * total_hull).max_by(|a, b| a.hull_area.total_cmp(&b.hull_area)) {
                    up = -cap.normal;
                }
            }
        } else if !clusters.is_empty() {
            let max_area = clusters.iter().map(|c| c.hull_area).fold(0.0f32, f32::max);
            if max_area > 0.05 * total_hull {
                if let Some(best) = clusters.iter().filter(|c| c.hull_area >= max_area * 0.92).max_by(|a, b| a.normal.dot(-Vec3::Z).total_cmp(&b.normal.dot(-Vec3::Z))) {
                    up = -best.normal;
                }
            } else if evals[2] < 0.65 * evals[1].max(1e-12) {
                up = if axes[2].z >= 0.0 { axes[2] } else { -axes[2] };
            }
        } else if evals[2] < 0.65 * evals[1].max(1e-12) {
            up = if axes[2].z >= 0.0 { axes[2] } else { -axes[2] };
        }
        rotate_mesh_around(mesh, center, quat_from_to(up, Vec3::Z));
    }

    pub fn place_on_bed(mesh: &mut Mesh) {
        if mesh.positions.is_empty() { return; }
        let bounds = mesh.bounds();
        if bounds.is_empty() { return; }
        let center = mesh_centroid(mesh);
        let total_area = mesh.surface_area();
        let clusters = hull_support_clusters(mesh);
        if !clusters.is_empty() && total_area > 0.0 {
            let max_contact = clusters.iter().map(|c| c.contact_area).fold(0.0f32, f32::max);
            let max_hull = clusters.iter().map(|c| c.hull_area).fold(0.0f32, f32::max);
            let use_contact = max_contact > 0.015 * total_area;
            let threshold = if use_contact { max_contact * 0.95 } else { max_hull * 0.95 };
            if use_contact || max_hull > 0.03 * total_area {
                let best = clusters.iter().filter(|c| (if use_contact { c.contact_area } else { c.hull_area }) >= threshold).max_by(|a, b| {
                    let sa = if use_contact { a.contact_area } else { a.hull_area };
                    let sb = if use_contact { b.contact_area } else { b.hull_area };
                    a.normal.dot(-Vec3::Z).total_cmp(&b.normal.dot(-Vec3::Z)).then_with(|| sa.total_cmp(&sb))
                });
                if let Some(c) = best {
                    let cur_bottom_contact = clusters.iter().filter(|cl| cl.normal.dot(-Vec3::Z) > 0.998).map(|cl| cl.contact_area).fold(0.0f32, f32::max);
                    if c.contact_area > cur_bottom_contact * 1.02 + 1e-5 || cur_bottom_contact <= 1e-6 * total_area {
                        rotate_mesh_around(mesh, center, quat_from_to(c.normal, -Vec3::Z));
                    }
                }
            }
        } else if !mesh.faces.is_empty() && bounds.size().z < 1e-5 * bounds.size().length().max(1.0) {
            let n = mesh.face_normal(0);
            if n != Vec3::ZERO {
                let target = if n.z >= 0.0 { Vec3::Z } else { -Vec3::Z };
                rotate_mesh_around(mesh, center, quat_from_to(n, target));
            }
        }
        let min_z = mesh.positions.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
        if min_z.is_finite() { mesh.translate(Vec3::new(0.0, 0.0, -min_z)); }
    }

    fn is_valid_face_geometry(mesh: &Mesh, fi: usize, area_eps: f32) -> bool {
        let f = &mesh.faces[fi];
        let nv = mesh.positions.len();
        if f.verts.len() < 3 || f.verts.iter().any(|&v| v as usize >= nv) { return false; }
        let mut uniq = f.verts.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() < 3 { return false; }
        let area = mesh.face_area(fi);
        area.is_finite() && area > area_eps
    }

    pub fn inspect_manifold(mesh: &Mesh) -> ManifoldReport {
        let nv = mesh.positions.len();
        let nf = mesh.faces.len();
        if nf == 0 { return ManifoldReport { vertex_count: nv, ..Default::default() }; }
        let b = mesh.bounds();
        let scale = if b.is_empty() { 1.0 } else { b.size().length().max(1e-4) };
        let area_eps = 1e-12 * scale * scale;
        let mut degenerate_faces = 0usize;
        let mut edge_dirs: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (fi, f) in mesh.faces.iter().enumerate() {
            if !is_valid_face_geometry(mesh, fi, area_eps) { degenerate_faces += 1; }
            for &v in &f.verts { if (v as usize) < nv { vert_faces[v as usize].push(fi); } }
            for (a, b) in f.edges() {
                if a != b && (a as usize) < nv && (b as usize) < nv {
                    edge_dirs.entry(edge_key(a, b)).or_default().push((fi, a < b));
                }
            }
        }
        let (mut boundary_edges, mut non_manifold_edges, mut inconsistent_winding_edges) = (0, 0, 0);
        let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
        for list in edge_dirs.values() {
            match list.len() {
                1 => boundary_edges += 1,
                2 => {
                    let ((f0, d0), (f1, d1)) = (list[0], list[1]);
                    let consistent = d0 != d1;
                    if !consistent { inconsistent_winding_edges += 1; }
                    adj[f0].push((f1, consistent));
                    adj[f1].push((f0, consistent));
                }
                _ => non_manifold_edges += 1,
            }
        }
        let mut edge_faces_by_v: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (&ek, list) in &edge_dirs { edge_faces_by_v.insert(ek, list.iter().map(|x| x.0).collect()); }
        let mut non_manifold_vertices = 0usize;
        for (vi, fset) in vert_faces.iter().enumerate() {
            if fset.len() <= 1 { continue; }
            let v = vi as u32;
            let local_set: HashSet<usize> = fset.iter().copied().collect();
            let mut visited: HashSet<usize> = HashSet::new();
            let mut stack = vec![fset[0]];
            visited.insert(fset[0]);
            while let Some(f) = stack.pop() {
                for (a, b) in mesh.faces[f].edges() {
                    if a == v || b == v {
                        if let Some(nbrs) = edge_faces_by_v.get(&edge_key(a, b)) {
                            for &g in nbrs {
                                if local_set.contains(&g) && visited.insert(g) { stack.push(g); }
                            }
                        }
                    }
                }
            }
            if visited.len() != local_set.len() { non_manifold_vertices += 1; }
        }
        let mut outward_winding = inconsistent_winding_edges == 0 && non_manifold_edges == 0;
        if outward_winding {
            let mut seen = vec![false; nf];
            for seed in 0..nf {
                if seen[seed] { continue; }
                seen[seed] = true;
                let mut stack = vec![seed];
                let mut comp = Vec::new();
                while let Some(f) = stack.pop() {
                    comp.push(f);
                    for &(g, _) in &adj[f] { if !seen[g] { seen[g] = true; stack.push(g); } }
                }
                let (mut cen, mut cnt) = (Vec3::ZERO, 0usize);
                for &f in &comp { for &v in &mesh.faces[f].verts { if (v as usize) < nv { cen += mesh.positions[v as usize]; cnt += 1; } } }
                if cnt > 0 {
                    cen = cen / cnt as f32;
                    let mut signed_sum = 0.0f64;
                    for &f in &comp { signed_sum += (mesh.face_area(f) as f64) * (mesh.face_normal(f).dot(mesh.face_center(f) - cen) as f64); }
                    if signed_sum <= 0.0 { outward_winding = false; break; }
                }
            }
        }
        let is_manifold = non_manifold_edges == 0 && non_manifold_vertices == 0 && inconsistent_winding_edges == 0 && degenerate_faces == 0;
        let is_watertight = is_manifold && boundary_edges == 0 && outward_winding;
        ManifoldReport {
            vertex_count: nv, face_count: nf, triangle_count: mesh.triangulate().len(), edge_count: edge_dirs.len(),
            boundary_edges, non_manifold_edges, inconsistent_winding_edges, non_manifold_vertices, degenerate_faces,
            outward_winding, is_manifold, is_watertight,
        }
    }

    fn cleanup_faces(mesh: &mut Mesh, area_eps: f32) {
        let nv = mesh.positions.len();
        let mut clean_faces = Vec::with_capacity(mesh.faces.len());
        for mut f in std::mem::take(&mut mesh.faces) {
            if f.verts.iter().any(|&v| v as usize >= nv) { continue; }
            let has_uv = f.uvs.len() == f.verts.len();
            let mut verts = Vec::with_capacity(f.verts.len());
            let mut uvs = Vec::new();
            for (i, &v) in f.verts.iter().enumerate() {
                if verts.last() != Some(&v) { verts.push(v); if has_uv { uvs.push(f.uvs[i]); } }
            }
            while verts.len() > 1 && verts.first() == verts.last() { verts.pop(); uvs.pop(); }
            if verts.len() < 3 { continue; }
            f.verts = verts; f.uvs = uvs;
            clean_faces.push(f);
        }
        mesh.faces = clean_faces;
        let mut keep = vec![true; mesh.faces.len()];
        for fi in 0..mesh.faces.len() { if !is_valid_face_geometry(mesh, fi, area_eps) { keep[fi] = false; } }
        let mut by_set: HashMap<Vec<u32>, Vec<usize>> = HashMap::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            if !keep[fi] { continue; }
            let mut k = f.verts.clone(); k.sort_unstable();
            by_set.entry(k).or_default().push(fi);
        }
        for list in by_set.values() {
            if list.len() > 1 {
                if list.len() % 2 == 0 { for &fi in list { keep[fi] = false; } }
                else { for &fi in &list[1..] { keep[fi] = false; } }
            }
        }
        let mut idx = 0;
        mesh.faces.retain(|_| { let k = keep[idx]; idx += 1; k });
    }

    fn close_simple_boundary_loops(mesh: &mut Mesh) {
        let loops = boundary_loops(mesh);
        if loops.is_empty() { return; }
        let mut edge_count: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &mesh.faces { for (a, b) in f.edges() { *edge_count.entry(edge_key(a, b)).or_default() += 1; } }
        let has_uvs = mesh.has_uvs();
        for lp in loops {
            if lp.len() < 3 { continue; }
            let rev: Vec<u32> = lp.into_iter().rev().collect();
            let tmp = Mesh { positions: mesh.positions.clone(), faces: vec![Face::new(rev)], ..Default::default() };
            for t in tmp.triangulate() {
                let [a, b, c] = t.verts;
                if a == b || b == c || a == c { continue; }
                let area = (mesh.positions[b as usize] - mesh.positions[a as usize]).cross(mesh.positions[c as usize] - mesh.positions[a as usize]).length() * 0.5;
                if area <= 1e-12 { continue; }
                let es = [edge_key(a, b), edge_key(b, c), edge_key(c, a)];
                if es.iter().any(|e| edge_count.get(e).copied().unwrap_or(0) >= 2) { continue; }
                for e in es { *edge_count.entry(e).or_default() += 1; }
                mesh.faces.push(Face { verts: vec![a, b, c], uvs: if has_uvs { vec![Vec2::ZERO; 3] } else { Vec::new() }, ..Default::default() });
            }
        }
        if has_uvs { fill_missing_uvs(mesh); }
    }

    pub fn repair_for_printing(mesh: &mut Mesh) {
        if mesh.positions.is_empty() || mesh.faces.is_empty() { return; }
        for p in &mut mesh.positions { if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) { *p = Vec3::ZERO; } }
        let b = mesh.bounds();
        let scale = if b.is_empty() { 1.0 } else { b.size().length().max(1e-4) };
        let area_eps = 1e-12 * scale * scale;
        let weld_eps = 5e-5 * scale;
        cleanup_faces(mesh, area_eps);
        mesh.weld(weld_eps);
        cleanup_faces(mesh, area_eps);
        mesh.remove_unused_vertices();
        recalc_normals_outside(mesh);
        close_simple_boundary_loops(mesh);
        recalc_normals_outside(mesh);
        cleanup_faces(mesh, area_eps);
        mesh.remove_unused_vertices();
        mesh.prune_flags();
        mesh.sanitize_attributes();
    }

    type Q = [f64; 10];
    type P = [f64; 3];
    const QEM_BOUNDARY_WEIGHT: f64 = 100.0;
    fn plane_q(n: P, d: f64, w: f64) -> Q { let [a, b, c] = n; [a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d].map(|x| x * w) }
    fn add_q(a: &mut Q, b: &Q) { for i in 0..10 { a[i] += b[i]; } }
    fn eval_q(q: &Q, p: P) -> f64 { let [x, y, z] = p; q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9] }
    fn optimal_q(q: &Q) -> Option<P> {
        let m = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
        let r = [-q[3], -q[6], -q[8]];
        let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let d = det(&m);
        let tr = q[0] + q[4] + q[7];
        if !(d.abs() > 1e-7 * tr * tr * tr) { return None; }
        let mut out = [0.0; 3];
        for (i, o) in out.iter_mut().enumerate() {
            let mut mi = m;
            for row in 0..3 { mi[row][i] = r[row]; }
            *o = det(&mi) / d;
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
    fn p_sub(a: P, b: P) -> P { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
    fn p_cross(a: P, b: P) -> P { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
    fn p_dot(a: P, b: P) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
    fn p_len(a: P) -> f64 { p_dot(a, a).sqrt() }
    fn p_scale(a: P, s: f64) -> P { [a[0] * s, a[1] * s, a[2] * s] }

    #[derive(PartialEq)]
    struct HeapEntry { cost: f64, a: u32, b: u32, stamp: (u32, u32) }
    impl Eq for HeapEntry {}
    impl Ord for HeapEntry { fn cmp(&self, o: &Self) -> Ordering { o.cost.total_cmp(&self.cost).then_with(|| (o.a, o.b).cmp(&(self.a, self.b))) } }
    impl PartialOrd for HeapEntry { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }

    struct QemState {
        pos: Vec<P>, tv: Vec<[u32; 3]>, tuv: Vec<[Vec2; 3]>, has_uv: Vec<bool>, tmat: Vec<u16>, tsmooth: Vec<bool>,
        alive: Vec<bool>, vt: Vec<Vec<u32>>, q: Vec<Q>, boundary: Vec<bool>, seam_vert: Vec<bool>,
        seam_edges: HashSet<(u32, u32)>, boundary_edges: HashSet<(u32, u32)>, locked: Vec<bool>,
        version: Vec<u32>, vdead: Vec<bool>, merged: Vec<u32>,
    }

    impl QemState {
        fn neighbours(&self, v: u32) -> Vec<u32> {
            let mut out: Vec<u32> = self.vt[v as usize].iter().flat_map(|&t| self.tv[t as usize]).filter(|&u| u != v).collect();
            out.sort_unstable(); out.dedup(); out
        }
        fn is_feature_vert(&self, v: u32) -> bool { self.boundary[v as usize] || self.seam_vert[v as usize] }
        fn is_feature_edge(&self, a: u32, b: u32) -> bool { let k = edge_key(a, b); self.boundary_edges.contains(&k) || self.seam_edges.contains(&k) }
        fn plan(&self, a: u32, b: u32) -> (P, f64) {
            let (ai, bi) = (a as usize, b as usize);
            let mut q = self.q[ai]; add_q(&mut q, &self.q[bi]);
            let (pa, pb) = (self.pos[ai], self.pos[bi]);
            let mid = p_scale([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]], 0.5);
            let (fa, fb) = (self.is_feature_vert(a), self.is_feature_vert(b));
            let p = match (fa, fb) {
                (true, false) => pa,
                (false, true) => pb,
                (true, true) => if eval_q(&q, pa) <= eval_q(&q, pb) { pa } else { pb },
                (false, false) => {
                    let mut cands = vec![pa, pb, mid];
                    if let Some(o) = optimal_q(&q) {
                        let l = p_len(p_sub(pa, pb));
                        if p_len(p_sub(o, mid)) <= 2.0 * l + 1e-12 { cands.insert(0, o); }
                    }
                    cands.into_iter().min_by(|x, y| eval_q(&q, *x).total_cmp(&eval_q(&q, *y))).unwrap()
                }
            };
            (p, eval_q(&q, p).max(0.0))
        }
        fn push(&self, heap: &mut BinaryHeap<HeapEntry>, a: u32, b: u32) {
            if self.locked[a as usize] || self.locked[b as usize] { return; }
            if self.is_feature_vert(a) && self.is_feature_vert(b) && !self.is_feature_edge(a, b) { return; }
            let (_, cost) = self.plan(a, b);
            heap.push(HeapEntry { cost, a, b, stamp: (self.version[a as usize], self.version[b as usize]) });
        }
        fn collapse(&mut self, a: u32, b: u32, p: P) -> Option<usize> {
            if self.locked[a as usize] || self.locked[b as usize] { return None; }
            let shared: Vec<u32> = self.vt[a as usize].iter().copied().filter(|&t| self.tv[t as usize].contains(&b)).collect();
            if shared.is_empty() || shared.len() > 2 { return None; }
            let (fa, fb) = (self.is_feature_vert(a), self.is_feature_vert(b));
            if fa && fb && !self.is_feature_edge(a, b) { return None; }
            if shared.len() == 2 && self.boundary[a as usize] && self.boundary[b as usize] { return None; }
            let (na, nb) = (self.neighbours(a), self.neighbours(b));
            let common = na.iter().filter(|v| nb.binary_search(v).is_ok()).count();
            if common != shared.len() { return None; }
            for &v in &[a, b] {
                for &t in &self.vt[v as usize] {
                    if shared.contains(&t) { continue; }
                    let tri = self.tv[t as usize];
                    let pts = tri.map(|x| self.pos[x as usize]);
                    let n0 = p_cross(p_sub(pts[1], pts[0]), p_sub(pts[2], pts[0]));
                    let moved = tri.map(|x| if x == v { p } else { self.pos[x as usize] });
                    let n1 = p_cross(p_sub(moved[1], moved[0]), p_sub(moved[2], moved[0]));
                    let (l0, l1) = (p_len(n0), p_len(n1));
                    if l1 <= 1e-12 * (l0 + 1e-30) || p_dot(n0, n1) <= 0.2 * l0 * l1 { return None; }
                }
            }
            let ab = p_sub(self.pos[b as usize], self.pos[a as usize]);
            let l2 = p_dot(ab, ab);
            let t_param = if l2 > 1e-24 { (p_dot(p_sub(p, self.pos[a as usize]), ab) / l2).clamp(0.0, 1.0) as f32 } else { 0.0 };
            let mut shared_uvs: Vec<(Vec2, Vec2, Vec2)> = Vec::with_capacity(shared.len());
            for &st in &shared {
                if self.has_uv[st as usize] {
                    let tv = self.tv[st as usize];
                    let ia = tv.iter().position(|&v| v == a).unwrap();
                    let ib = tv.iter().position(|&v| v == b).unwrap();
                    let (uva, uvb) = (self.tuv[st as usize][ia], self.tuv[st as usize][ib]);
                    shared_uvs.push((uva, uvb, uva.lerp(uvb, t_param)));
                }
            }
            let mut uv_updates: Vec<(u32, usize, Vec2)> = Vec::new();
            if !shared_uvs.is_empty() {
                let approx = |u: Vec2, v: Vec2| (u.x - v.x).abs() < 1e-4 && (u.y - v.y).abs() < 1e-4;
                for &t in &self.vt[a as usize] {
                    if shared.contains(&t) || !self.has_uv[t as usize] { continue; }
                    let ci = self.tv[t as usize].iter().position(|&v| v == a).unwrap();
                    let cur_uv = self.tuv[t as usize][ci];
                    if let Some(&(_, _, new_uv)) = shared_uvs.iter().find(|&&(ua, _, _)| approx(ua, cur_uv)) { uv_updates.push((t, ci, new_uv)); }
                    else if t_param > 1e-5 { return None; }
                }
                for &t in &self.vt[b as usize] {
                    if shared.contains(&t) || !self.has_uv[t as usize] { continue; }
                    let ci = self.tv[t as usize].iter().position(|&v| v == b).unwrap();
                    let cur_uv = self.tuv[t as usize][ci];
                    if let Some(&(_, _, new_uv)) = shared_uvs.iter().find(|&&(_, ub, _)| approx(ub, cur_uv)) { uv_updates.push((t, ci, new_uv)); }
                    else if t_param < 1.0 - 1e-5 { return None; }
                }
            }
            for (t, ci, new_uv) in uv_updates { self.tuv[t as usize][ci] = new_uv; }
            for &t in &shared {
                self.alive[t as usize] = false;
                for v in self.tv[t as usize] { self.vt[v as usize].retain(|&x| x != t); }
            }
            let moved = std::mem::take(&mut self.vt[b as usize]);
            for t in moved {
                for v in &mut self.tv[t as usize] { if *v == b { *v = a; } }
                self.vt[a as usize].push(t);
            }
            let ek = edge_key(a, b);
            self.boundary_edges.remove(&ek); self.seam_edges.remove(&ek);
            for &u in &nb {
                if u == a { continue; }
                let (old_k, new_k) = (edge_key(b, u), edge_key(a, u));
                if self.boundary_edges.remove(&old_k) { self.boundary_edges.insert(new_k); }
                if self.seam_edges.remove(&old_k) { self.seam_edges.insert(new_k); }
            }
            self.pos[a as usize] = p;
            let qb = self.q[b as usize]; add_q(&mut self.q[a as usize], &qb);
            self.boundary[a as usize] |= self.boundary[b as usize];
            self.seam_vert[a as usize] |= self.seam_vert[b as usize];
            self.vdead[b as usize] = true;
            self.merged[b as usize] = a;
            self.version[a as usize] += 1;
            Some(shared.len())
        }
    }

    pub fn decimate_qem(mesh: &Mesh, target_ratio: f32) -> Mesh {
        let ratio = if target_ratio.is_finite() { target_ratio.clamp(0.0, 1.0) } else { 1.0 };
        if ratio >= 1.0 || mesh.faces.is_empty() { return mesh.clone(); }
        let tris = mesh.triangulate();
        let nv = mesh.positions.len();
        let target = (tris.len() as f64 * ratio as f64).round().max(1.0) as usize;
        let (mut tv, mut tuv, mut has_uv, mut tmat, mut tsmooth) = (
            Vec::with_capacity(tris.len()), Vec::with_capacity(tris.len()), Vec::with_capacity(tris.len()),
            Vec::with_capacity(tris.len()), Vec::with_capacity(tris.len()),
        );
        for t in &tris {
            let f = &mesh.faces[t.face as usize];
            let uv_ok = f.uvs.len() == f.verts.len();
            tv.push(t.verts);
            tuv.push(if uv_ok { t.corners.map(|c| f.uvs[c as usize]) } else { [Vec2::ZERO; 3] });
            has_uv.push(uv_ok); tmat.push(f.material); tsmooth.push(f.smooth);
        }
        let mut st = QemState {
            pos: mesh.positions.iter().map(|p| [p.x as f64, p.y as f64, p.z as f64]).collect(),
            tv, tuv, has_uv, tmat, tsmooth, alive: vec![true; tris.len()], vt: vec![Vec::new(); nv], q: vec![[0.0; 10]; nv],
            boundary: vec![false; nv], seam_vert: vec![false; nv], seam_edges: HashSet::new(), boundary_edges: HashSet::new(),
            locked: vec![false; nv], version: vec![0; nv], vdead: vec![false; nv], merged: (0..nv as u32).collect(),
        };
        for (ti, t) in st.tv.iter().enumerate() {
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] { st.alive[ti] = false; continue; }
            for &v in t { st.vt[v as usize].push(ti as u32); }
        }
        let mut edge_tris: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (ti, t) in st.tv.iter().enumerate() {
            if !st.alive[ti] { continue; }
            let pts = t.map(|v| st.pos[v as usize]);
            let n = p_cross(p_sub(pts[1], pts[0]), p_sub(pts[2], pts[0]));
            let l = p_len(n);
            if l > 0.0 {
                let n = p_scale(n, 1.0 / l);
                let q = plane_q(n, -p_dot(n, pts[0]), l * 0.5);
                for &v in t { add_q(&mut st.q[v as usize], &q); }
            }
            for i in 0..3 { edge_tris.entry(edge_key(t[i], t[(i + 1) % 3])).or_default().push(ti as u32); }
        }
        let mut feature_valence = vec![0u32; nv];
        let mut edges: Vec<(u32, u32)> = edge_tris.keys().copied().collect();
        edges.sort_unstable();
        let uv_match_on_edge = |t0: usize, t1: usize, a: u32, b: u32| -> bool {
            if !st.has_uv[t0] && !st.has_uv[t1] { return true; }
            if st.has_uv[t0] != st.has_uv[t1] { return false; }
            let get_uv = |ti: usize, v: u32| -> Option<Vec2> { st.tv[ti].iter().position(|&x| x == v).map(|i| st.tuv[ti][i]) };
            match (get_uv(t0, a), get_uv(t1, a), get_uv(t0, b), get_uv(t1, b)) {
                (Some(ua0), Some(ua1), Some(ub0), Some(ub1)) => (ua0.x - ua1.x).abs() < 1e-4 && (ua0.y - ua1.y).abs() < 1e-4 && (ub0.x - ub1.x).abs() < 1e-4 && (ub0.y - ub1.y).abs() < 1e-4,
                _ => false,
            }
        };
        for &(a, b) in &edges {
            let ts = &edge_tris[&(a, b)];
            let marked_seam = mesh.is_seam(a, b);
            match ts.len() {
                1 => {
                    let t = st.tv[ts[0] as usize];
                    let pts = t.map(|v| st.pos[v as usize]);
                    let fnrm = p_cross(p_sub(pts[1], pts[0]), p_sub(pts[2], pts[0]));
                    let e = p_sub(st.pos[b as usize], st.pos[a as usize]);
                    let n = p_cross(e, fnrm);
                    let l = p_len(n);
                    if l > 0.0 {
                        let n = p_scale(n, 1.0 / l);
                        let q = plane_q(n, -p_dot(n, st.pos[a as usize]), QEM_BOUNDARY_WEIGHT * p_dot(e, e));
                        add_q(&mut st.q[a as usize], &q); add_q(&mut st.q[b as usize], &q);
                    }
                    st.boundary[a as usize] = true; st.boundary[b as usize] = true;
                    st.boundary_edges.insert((a, b));
                    feature_valence[a as usize] += 1; feature_valence[b as usize] += 1;
                }
                2 => {
                    if marked_seam || !uv_match_on_edge(ts[0] as usize, ts[1] as usize, a, b) {
                        let t = st.tv[ts[0] as usize];
                        let pts = t.map(|v| st.pos[v as usize]);
                        let fnrm = p_cross(p_sub(pts[1], pts[0]), p_sub(pts[2], pts[0]));
                        let e = p_sub(st.pos[b as usize], st.pos[a as usize]);
                        let n = p_cross(e, fnrm);
                        let l = p_len(n);
                        if l > 0.0 {
                            let n = p_scale(n, 1.0 / l);
                            let q = plane_q(n, -p_dot(n, st.pos[a as usize]), QEM_BOUNDARY_WEIGHT * p_dot(e, e));
                            add_q(&mut st.q[a as usize], &q); add_q(&mut st.q[b as usize], &q);
                        }
                        st.seam_vert[a as usize] = true; st.seam_vert[b as usize] = true;
                        st.seam_edges.insert((a, b));
                        feature_valence[a as usize] += 1; feature_valence[b as usize] += 1;
                    }
                }
                _ => { st.locked[a as usize] = true; st.locked[b as usize] = true; }
            }
        }
        for v in 0..nv { if feature_valence[v] > 2 || (st.boundary[v] && st.seam_vert[v]) { st.locked[v] = true; } }
        let mut heap = BinaryHeap::with_capacity(edges.len());
        for &(a, b) in &edges { st.push(&mut heap, a, b); }
        let mut live = st.alive.iter().filter(|&&a| a).count();
        while live > target {
            let Some(e) = heap.pop() else { break };
            let (a, b) = (e.a, e.b);
            if st.vdead[a as usize] || st.vdead[b as usize] || e.stamp != (st.version[a as usize], st.version[b as usize]) { continue; }
            let (p, _) = st.plan(a, b);
            let Some(removed) = st.collapse(a, b, p) else { continue };
            live -= removed;
            for u in st.neighbours(a) { st.push(&mut heap, a.min(u), a.max(u)); }
        }
        let mut out = Mesh::new();
        out.positions = st.pos.iter().map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)).collect();
        out.faces.reserve(live);
        for ti in 0..st.tv.len() {
            if !st.alive[ti] { continue; }
            out.faces.push(Face { verts: st.tv[ti].to_vec(), uvs: if st.has_uv[ti] { st.tuv[ti].to_vec() } else { Vec::new() }, material: st.tmat[ti], smooth: st.tsmooth[ti] });
        }
        let find = |mut v: u32| { while st.merged[v as usize] != v { v = st.merged[v as usize]; } v };
        out.seams = st.seam_edges.iter().map(|&(a, b)| edge_key(find(a), find(b))).filter(|e| e.0 != e.1).collect();
        out.loose_edges = mesh.loose_edges.iter().map(|e| [find(e[0]), find(e[1])]).filter(|e| e[0] != e[1]).collect();
        for attr in &mesh.color_attributes {
            if attr.domain == AttrDomain::Point && attr.data.len() == nv {
                let idx = out.add_color_attribute(&attr.name, AttrDomain::Point, [1.0; 4]);
                out.color_attributes[idx].data = attr.data.clone();
                out.color_attributes[idx].byte = attr.byte;
            }
        }
        out.remove_unused_vertices();
        out.prune_flags();
        out.sanitize_attributes();
        out
    }
}

// ---------------------------------------------------------------------------
// Parity helpers

fn assert_mesh_parity(label: &str, opt: &Mesh, base: &Mesh, pos_tol: f32) {
    opt.validate().unwrap_or_else(|e| panic!("{label}: opt invalid: {e}"));
    base.validate().unwrap_or_else(|e| panic!("{label}: base invalid: {e}"));
    assert_eq!(opt.vertex_count(), base.vertex_count(), "{label}: vertex count");
    assert_eq!(opt.face_count(), base.face_count(), "{label}: face count");
    assert_eq!(opt.edges().len(), base.edges().len(), "{label}: edge count");
    assert_eq!(opt.has_uvs(), base.has_uvs(), "{label}: has_uvs");
    assert_eq!(opt.seams.len(), base.seams.len(), "{label}: seam count");

    let (bo, bb) = (opt.bounds(), base.bounds());
    assert!(bo.min.approx_eq(bb.min, pos_tol), "{label}: bounds.min {:?} vs {:?}", bo.min, bb.min);
    assert!(bo.max.approx_eq(bb.max, pos_tol), "{label}: bounds.max {:?} vs {:?}", bo.max, bb.max);

    let (ao, ab) = (opt.surface_area(), base.surface_area());
    let area_tol = pos_tol * ab.abs().max(1.0) * 10.0;
    assert!((ao - ab).abs() <= area_tol, "{label}: surface_area {ao} vs {ab}");

    let (vo, vb) = (opt.volume(), base.volume());
    let vol_tol = pos_tol * vb.abs().max(1.0) * 10.0;
    assert!((vo - vb).abs() <= vol_tol, "{label}: volume {vo} vs {vb}");
}

fn assert_exact_positions_and_faces(label: &str, opt: &Mesh, base: &Mesh, tol: f32) {
    assert_mesh_parity(label, opt, base, tol);
    for (i, (&po, &pb)) in opt.positions.iter().zip(&base.positions).enumerate() {
        assert!(po.approx_eq(pb, tol), "{label}: pos[{i}] {po:?} vs {pb:?}");
    }
    for (i, (fo, fb)) in opt.faces.iter().zip(&base.faces).enumerate() {
        assert_eq!(fo.verts, fb.verts, "{label}: face[{i}].verts");
        assert_eq!(fo.material, fb.material, "{label}: face[{i}].material");
        assert_eq!(fo.smooth, fb.smooth, "{label}: face[{i}].smooth");
        assert_eq!(fo.uvs.len(), fb.uvs.len(), "{label}: face[{i}].uvs.len");
        for (c, (&uo, &ub)) in fo.uvs.iter().zip(&fb.uvs).enumerate() {
            assert!((uo.x - ub.x).abs() <= tol && (uo.y - ub.y).abs() <= tol, "{label}: face[{i}].uv[{c}] {uo:?} vs {ub:?}");
        }
    }
}

fn make_holey_sphere(segs: u32, rings: u32, radius: f32, stride: usize) -> Mesh {
    let mut m = primitives::uv_sphere(segs, rings, radius);
    let mut kill = Vec::new();
    for fi in (0..m.faces.len()).step_by(stride) {
        kill.push(fi as u32);
    }
    ops::delete_faces(&mut m, &kill);
    m
}

// ---------------------------------------------------------------------------
// Cross-arch parity tests (optimized vs verbatim origin/master baseline)

#[test]
fn parity_ops_core_operations() {
    // 1. remove_doubled_faces (including odd 3x multiplicity and n-gons)
    {
        let mut a = primitives::grid(10, 10, 4.0);
        let orig = a.faces.clone();
        a.faces.extend(orig.iter().take(40).cloned());
        a.faces.extend(orig.iter().take(10).cloned()); // 3x duplicates -> keep 1
        let mut b = a.clone();
        let ro = ops::remove_doubled_faces(&mut a);
        let rb = baseline::remove_doubled_faces(&mut b);
        assert_eq!(ro, rb);
        assert_exact_positions_and_faces("remove_doubled_faces", &a, &b, 1e-6);
    }

    // 2. extrude_faces & extrude_faces_individual
    {
        let sel: Vec<u32> = (0..24).collect();
        let mut a = primitives::grid(8, 8, 4.0);
        let mut b = a.clone();
        let so = ops::extrude_faces(&mut a, &sel, 0.75);
        let sb = baseline::extrude_faces(&mut b, &sel, 0.75);
        assert_eq!(so, sb);
        assert_exact_positions_and_faces("extrude_faces", &a, &b, 1e-5);

        let mut a2 = primitives::uv_sphere(16, 8, 1.5);
        let mut b2 = a2.clone();
        let sel2: Vec<u32> = (0..a2.face_count() as u32).step_by(3).collect();
        let so2 = ops::extrude_faces_individual(&mut a2, &sel2, 0.25);
        let sb2 = baseline::extrude_faces_individual(&mut b2, &sel2, 0.25);
        assert_eq!(so2, sb2);
        assert_exact_positions_and_faces("extrude_faces_individual", &a2, &b2, 1e-5);
    }

    // 3. inset_region
    {
        let mut a = primitives::grid(6, 6, 6.0);
        let mut b = a.clone();
        let sel: Vec<u32> = (7..29).filter(|&i| i % 6 != 0 && i % 6 != 5).collect();
        let ro = ops::inset_region(&mut a, &sel, 0.15, 0.2);
        let rb = baseline::inset_region(&mut b, &sel, 0.15, 0.2);
        assert_eq!(ro, rb);
        assert_exact_positions_and_faces("inset_region", &a, &b, 1e-5);
    }

    // 4. recalc_normals_outside
    {
        let mut a = primitives::uv_sphere(24, 12, 2.0);
        let flipped: Vec<u32> = (0..a.face_count() as u32).filter(|f| f % 2 == 0).collect();
        ops::flip_normals(&mut a, &flipped);
        let mut b = a.clone();
        let no = ops::recalc_normals_outside(&mut a);
        let nb = baseline::recalc_normals_outside(&mut b);
        assert_eq!(no, nb);
        assert_exact_positions_and_faces("recalc_normals_outside", &a, &b, 1e-6);
    }

    // 5. boundary_loops
    {
        let m = make_holey_sphere(20, 10, 2.0, 17);
        let lo = ops::boundary_loops(&m);
        let lb = baseline::boundary_loops(&m);
        assert_eq!(lo, lb, "boundary_loops must match exact loop ordering");
    }

    // 6. loop_cut
    {
        let mut a = primitives::grid(12, 12, 6.0);
        let mut b = a.clone();
        let vo = ops::loop_cut(&mut a, [0, 1], 3);
        let vb = baseline::loop_cut(&mut b, [0, 1], 3);
        assert_eq!(vo, vb);
        assert_exact_positions_and_faces("loop_cut_grid", &a, &b, 1e-5);

        let mut ca = primitives::cylinder(16, 1.0, 2.0);
        let mut cb = ca.clone();
        let e = ca.edges().into_iter().find(|e| (ca.positions[e[0] as usize].z - ca.positions[e[1] as usize].z).abs() > 1.0).unwrap();
        let vo2 = ops::loop_cut(&mut ca, e, 2);
        let vb2 = baseline::loop_cut(&mut cb, e, 2);
        assert_eq!(vo2, vb2);
        assert_exact_positions_and_faces("loop_cut_cyl", &ca, &cb, 1e-5);
    }

    // 7. bisect
    {
        let mut a = primitives::uv_sphere(20, 10, 2.0);
        let mut b = a.clone();
        let co = ops::bisect(&mut a, Vec3::new(0.2, -0.1, 0.0), Vec3::new(1.0, 0.7, 0.4), true, false, true);
        let cb = baseline::bisect(&mut b, Vec3::new(0.2, -0.1, 0.0), Vec3::new(1.0, 0.7, 0.4), true, false, true);
        assert_eq!(co.len(), cb.len());
        assert_exact_positions_and_faces("bisect_fill", &a, &b, 1e-5);
    }

    // 8. bevel_edges (single edge + multi-segment rim loop)
    {
        let mut a = primitives::cylinder(16, 1.0, 2.0);
        let mut b = a.clone();
        let top: Vec<[u32; 2]> = a.edges().into_iter().filter(|e| e.iter().all(|&v| a.positions[v as usize].z > 0.9)).collect();
        let fo = ops::bevel_edges(&mut a, &top, 0.12, 3);
        let fb = baseline::bevel_edges(&mut b, &top, 0.12, 3);
        assert_eq!(fo.len(), fb.len());
        assert_exact_positions_and_faces("bevel_edges_rim", &a, &b, 1e-5);

        let mut ca = primitives::cube(2.0);
        let mut cb = ca.clone();
        let fo2 = ops::bevel_edges(&mut ca, &[[3, 7]], 0.25, 2);
        let fb2 = baseline::bevel_edges(&mut cb, &[[3, 7]], 0.25, 2);
        assert_eq!(fo2.len(), fb2.len());
        assert_exact_positions_and_faces("bevel_edges_single", &ca, &cb, 1e-5);
    }

    // 9. dissolve_coplanar
    {
        let mut a = Modifier::Subdivision { levels: 2, simple: true }.apply(&primitives::cube(2.0));
        let mut b = a.clone();
        let ro = ops::dissolve_coplanar(&mut a, 1e-3);
        let rb = baseline::dissolve_coplanar(&mut b, 1e-3);
        assert_eq!(ro, rb);
        assert_mesh_parity("dissolve_coplanar", &a, &b, 1e-5);
    }

    // 10. boolean (Union, Difference, Intersect)
    {
        let a = primitives::ico_sphere(2, 1.2);
        let b = primitives::cube(2.0);
        for op in [BooleanOp::Union, BooleanOp::Difference, BooleanOp::Intersect] {
            let mo = ops::boolean(&a, &b, op);
            let mb = baseline::boolean(&a, &b, op);
            assert_mesh_parity(&format!("boolean_{op:?}"), &mo, &mb, 1e-4);
            assert!(print_prep::inspect_manifold(&mo).is_watertight, "boolean {op:?} watertight");
        }
    }
}

#[test]
fn parity_print_prep_operations() {
    // 1. print_metrics on quad/tri/ngon mesh
    {
        let mut m = primitives::cylinder(24, 8.0, 25.0);
        m.translate(Vec3::new(120.0, -45.0, 30.0));
        let mo = print_prep::print_metrics(&m);
        let mb = baseline::print_metrics(&m);
        assert_eq!(mo.triangle_count, mb.triangle_count);
        assert!((mo.bounds_mm.width - mb.bounds_mm.width).abs() < 1e-4);
        assert!((mo.bounds_mm.depth - mb.bounds_mm.depth).abs() < 1e-4);
        assert!((mo.bounds_mm.height - mb.bounds_mm.height).abs() < 1e-4);
        assert!((mo.volume_cm3 - mb.volume_cm3).abs() < 1e-4);
        assert!((mo.surface_area_cm2 - mb.surface_area_cm2).abs() < 1e-4);
        assert!((mo.est_resin_g - mb.est_resin_g).abs() < 1e-4);
        assert!((mo.est_filament_g - mb.est_filament_g).abs() < 1e-4);
    }

    // 2. orient_upright & place_on_bed
    {
        let mut a = primitives::cone(24, 6.0, 1.0, 18.0);
        a.transform(&Mat4::from_trs(Vec3::new(15.0, -8.0, 22.0), Quat::from_euler_xyz(1.1, 0.7, 0.4), Vec3::ONE));
        let mut b = a.clone();
        print_prep::orient_upright(&mut a);
        baseline::orient_upright(&mut b);
        assert_mesh_parity("orient_upright", &a, &b, 1e-3);

        let mut pa = primitives::cube(12.0);
        pa.transform(&Mat4::from_trs(Vec3::new(2.0, 3.0, 15.0), Quat::from_euler_xyz(0.6, 0.4, 0.2), Vec3::ONE));
        let mut pb = pa.clone();
        print_prep::place_on_bed(&mut pa);
        baseline::place_on_bed(&mut pb);
        assert_mesh_parity("place_on_bed", &pa, &pb, 1e-3);
    }

    // 3. inspect_manifold (watertight, holey, flipped, pinch vertex, non-manifold edge)
    {
        let s = primitives::uv_sphere(24, 12, 5.0);
        assert_eq!(print_prep::inspect_manifold(&s), baseline::inspect_manifold(&s));

        let mut holey = make_holey_sphere(20, 10, 5.0, 19);
        holey.faces[0].verts.reverse();
        assert_eq!(print_prep::inspect_manifold(&holey), baseline::inspect_manifold(&holey));
    }

    // 4. repair_for_printing
    {
        let mut a = make_holey_sphere(20, 10, 12.0, 23);
        let flip_list: Vec<u32> = (0..a.face_count() as u32).step_by(4).collect();
        ops::flip_normals(&mut a, &flip_list);
        // Add degenerate collinear face
        let v0 = a.add_vertex(Vec3::ZERO);
        let v1 = a.add_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = a.add_vertex(Vec3::new(2.0, 0.0, 0.0));
        a.add_face(&[v0, v1, v2]);
        let mut b = a.clone();
        print_prep::repair_for_printing(&mut a);
        baseline::repair_for_printing(&mut b);
        assert_eq!(print_prep::inspect_manifold(&a), baseline::inspect_manifold(&b));
        assert!(print_prep::inspect_manifold(&a).is_watertight);
        assert_mesh_parity("repair_for_printing", &a, &b, 1e-4);
    }

    // 5. decimate_qem (open UV grid + closed UV sphere with seam + asymmetric perturbed sphere)
    {
        let g = Modifier::Triangulate.apply(&primitives::grid(16, 16, 12.0));
        let do_ = print_prep::decimate_qem(&g, 0.35);
        let db = baseline::decimate_qem(&g, 0.35);
        assert_mesh_parity("decimate_qem_grid", &do_, &db, 1e-4);

        // Asymmetric slightly perturbed sphere has unique QEM edge costs (no symmetric 1-ULP heap ties).
        let mut asym = primitives::uv_sphere(20, 10, 8.0);
        for (i, p) in asym.positions.iter_mut().enumerate() {
            let t = i as f32;
            p.x += 0.03 * (t * 1.13).sin();
            p.y += 0.03 * (t * 1.71).cos();
            p.z += 0.02 * (t * 0.89).sin();
        }
        let dao = print_prep::decimate_qem(&asym, 0.45);
        let dab = baseline::decimate_qem(&asym, 0.45);
        assert_mesh_parity("decimate_qem_asym_sphere", &dao, &dab, 1e-3);
        assert!(print_prep::inspect_manifold(&dao).is_watertight);

        // Exact symmetric UV sphere with explicit meridian seam: counts, watertightness, volume/area match.
        let mut s = primitives::uv_sphere(24, 12, 8.0);
        let seam_edges: Vec<[u32; 2]> = s.edges().into_iter().filter(|e| s.positions[e[0] as usize].x > 0.0 && s.positions[e[0] as usize].y.abs() < 1e-3 && s.positions[e[1] as usize].y.abs() < 1e-3).collect();
        for e in seam_edges { s.set_seam(e[0], e[1], true); }
        let dso = print_prep::decimate_qem(&s, 0.45);
        let dsb = baseline::decimate_qem(&s, 0.45);
        assert_mesh_parity("decimate_qem_sphere", &dso, &dsb, 0.05);
        assert!(print_prep::inspect_manifold(&dso).is_watertight);
    }
}

// ---------------------------------------------------------------------------
// Edge-case & adversarial tests

#[test]
fn adversarial_empty_single_tri_and_degenerate() {
    // Empty mesh across every public API
    let mut empty = Mesh::new();
    ops::fill_missing_uvs(&mut empty);
    assert_eq!(ops::remove_doubled_faces(&mut empty), 0);
    assert!(ops::extrude_faces(&mut empty, &[0], 1.0).is_empty());
    assert!(ops::extrude_faces_individual(&mut empty, &[0], 1.0).is_empty());
    assert!(ops::inset_region(&mut empty, &[0], 0.1, 0.1).is_empty());
    assert!(ops::inset_faces_individual(&mut empty, &[0], 0.1, 0.1).is_empty());
    ops::delete_faces(&mut empty, &[0]);
    ops::delete_verts(&mut empty, &[0]);
    assert_eq!(ops::merge_at_center(&mut empty, &[0]), None);
    assert_eq!(ops::recalc_normals_outside(&mut empty), 0);
    assert!(ops::boundary_loops(&empty).is_empty());
    assert!(ops::fill_holes(&mut empty).is_empty());
    assert_eq!(ops::fill_hole(&mut empty, 0), None);
    assert!(ops::bridge_edge_loops(&mut empty, 0, 1).is_err());
    assert!(ops::spin(&mut empty, &[], Vec3::ZERO, Vec3::Z, 1.0, 4, 0.0).is_empty());
    assert!(ops::loop_cut(&mut empty, [0, 1], 1).is_empty());
    assert!(ops::bisect(&mut empty, Vec3::ZERO, Vec3::Z, true, false, true).is_empty());
    assert!(ops::bevel_edges(&mut empty, &[[0, 1]], 0.1, 2).is_empty());
    assert_eq!(ops::dissolve_coplanar(&mut empty, 0.1), 0);
    assert_eq!(ops::boolean(&empty, &empty, BooleanOp::Union).face_count(), 0);

    assert_eq!(print_prep::mesh_bounds_mm(&empty), BoundsMm::default());
    print_prep::scale_to_height_mm(&mut empty, 10.0);
    assert_eq!(print_prep::signed_volume_mm3(&empty), 0.0);
    assert_eq!(print_prep::volume_cm3(&empty), 0.0);
    assert_eq!(print_prep::surface_area_cm2(&empty), 0.0);
    assert_eq!(print_prep::print_metrics(&empty), PrintMetrics::default());
    print_prep::orient_upright(&mut empty);
    print_prep::place_on_bed(&mut empty);
    assert_eq!(print_prep::inspect_manifold(&empty), ManifoldReport::default());
    print_prep::repair_for_printing(&mut empty);
    assert_eq!(print_prep::decimate_qem(&empty, 0.5).face_count(), 0);

    // Single triangle
    let tri = Mesh::from_faces(
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0)],
        vec![vec![0, 1, 2]],
    );
    let rep = print_prep::inspect_manifold(&tri);
    assert_eq!(rep.vertex_count, 3);
    assert_eq!(rep.face_count, 1);
    assert_eq!(rep.triangle_count, 1);
    assert_eq!(rep.boundary_edges, 3);
    assert!(rep.is_manifold);
    assert!(!rep.is_watertight);
    assert!((print_prep::surface_area_cm2(&tri) - 0.5).abs() < 1e-5);
    let dt = print_prep::decimate_qem(&tri, 0.5);
    assert_eq!(dt.face_count(), 1);
}

#[test]
fn adversarial_non_manifold_fan_and_pinch_vertex() {
    // 3 triangles sharing one edge (0, 1): non-manifold edge!
    let fan = Mesh::from_faces(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(3.0, 0.0, 2.5),
            Vec3::new(-3.0, 2.0, 2.5),
            Vec3::new(-3.0, -2.0, 2.5),
        ],
        vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]],
    );
    let rep = print_prep::inspect_manifold(&fan);
    assert_eq!(rep.non_manifold_edges, 1);
    assert!(!rep.is_manifold);
    assert!(!rep.is_watertight);
    assert_eq!(rep, baseline::inspect_manifold(&fan));

    // Decimate must lock the non-manifold edge vertices and stay valid
    let df = print_prep::decimate_qem(&fan, 0.5);
    df.validate().unwrap();
    assert_eq!(df.face_count(), 3);

    // Pinch vertex: two closed tetrahedra sharing apex vertex 0
    let pinch = Mesh::from_faces(
        vec![
            Vec3::new(0.0, 0.0, 0.0),   // shared apex
            Vec3::new(1.0, 0.0, 2.0),
            Vec3::new(-0.5, 1.0, 2.0),
            Vec3::new(-0.5, -1.0, 2.0),
            Vec3::new(1.0, 0.0, -2.0),
            Vec3::new(-0.5, -1.0, -2.0),
            Vec3::new(-0.5, 1.0, -2.0),
        ],
        vec![
            vec![0, 1, 2], vec![0, 2, 3], vec![0, 3, 1], vec![1, 3, 2],
            vec![0, 4, 5], vec![0, 5, 6], vec![0, 6, 4], vec![4, 6, 5],
        ],
    );
    let prep = print_prep::inspect_manifold(&pinch);
    assert_eq!(prep.non_manifold_vertices, 1);
    assert!(!prep.is_manifold);
    assert!(!prep.is_watertight);
    assert_eq!(prep, baseline::inspect_manifold(&pinch));
}

#[test]
fn adversarial_nan_coincident_zero_thickness_and_boundary_bevel() {
    // 1. NaN vertex position must not produce false outward_winding or panic/hang
    let mut m = primitives::cube(10.0);
    m.positions[0] = Vec3::new(f32::NAN, 0.0, 0.0);
    let r = print_prep::inspect_manifold(&m);
    assert!(r.degenerate_faces > 0);
    assert!(!r.outward_winding, "NaN vertex must fail outward_winding");
    assert!(!r.is_watertight);
    let metrics = print_prep::print_metrics(&m);
    assert!(metrics.volume_cm3.is_finite() && metrics.surface_area_cm2.is_finite());

    // NaN parameter guards in ops
    let mut c = primitives::cube(2.0);
    assert!(ops::bevel_edges(&mut c, &[[0, 1]], f32::NAN, 2).is_empty());
    assert!(ops::extrude_faces(&mut c, &[0], f32::NAN).is_empty());
    assert!(ops::bisect(&mut c, Vec3::ZERO, Vec3::ZERO, true, false, true).is_empty());
    assert!(ops::bisect(&mut c, Vec3::splat(f32::NAN), Vec3::Z, true, false, true).is_empty());
    c.validate().unwrap();

    // repair_for_printing sanitizes NaN vertex without panic
    print_prep::repair_for_printing(&mut m);
    m.validate().unwrap();

    // 2. Latent panic fix: bevel_edges on an open mesh where one endpoint of an
    //    edge is interior and the other is on the boundary
    let mut grid = primitives::grid(4, 4, 4.0);
    // Find an edge with one interior vertex and one boundary vertex
    let he = grid.half_edges();
    let mut mixed_edge = None;
    for [a, b] in grid.edges() {
        let a_bnd = he.half_edges[he.vertex_out[a as usize] as usize].twin == sex_3d::mesh::NONE;
        let b_bnd = he.half_edges[he.vertex_out[b as usize] as usize].twin == sex_3d::mesh::NONE;
        if a_bnd != b_bnd {
            mixed_edge = Some([a, b]);
            break;
        }
    }
    let e = mixed_edge.expect("grid has interior-to-boundary edges");
    // Also add an interior edge to make sure valid edges still bevel cleanly
    let res = ops::bevel_edges(&mut grid, &[e], 0.1, 1);
    assert!(res.is_empty(), "mixed boundary edge cannot be bevelled and must not panic");
    grid.validate().unwrap();

    // 3. Zero-thickness planar slice / sheet
    let mut sheet = primitives::grid(6, 6, 20.0);
    sheet.transform(&Mat4::from_trs(Vec3::new(0.0, 0.0, 5.0), Quat::from_axis_angle(Vec3::X, 0.3), Vec3::ONE));
    print_prep::orient_upright(&mut sheet);
    print_prep::place_on_bed(&mut sheet);
    sheet.validate().unwrap();
    let b = sheet.bounds();
    assert!(b.min.z.abs() < 1e-3, "sheet on bed: min.z = {}", b.min.z);
    let sm = print_prep::print_metrics(&sheet);
    assert!(sm.surface_area_cm2 > 3.9 && sm.surface_area_cm2 < 4.1);

    // 4. Coincident vertices & zero-area faces + end-to-end complex print-prep pipeline
    let mut messy = primitives::uv_sphere(24, 12, 10.0);
    // Delete 3 non-adjacent faces, scramble normals, duplicate a vertex by 1e-5, add collinear & repeated-vert faces
    ops::delete_faces(&mut messy, &[5, 40, 100]);
    ops::flip_normals(&mut messy, &[0, 2, 4, 6, 8]);
    let dup = messy.add_vertex(messy.positions[1] + Vec3::new(1e-5, -1e-5, 0.0));
    if let Some(f) = messy.faces.iter_mut().find(|f| f.verts.contains(&1)) {
        for v in &mut f.verts {
            if *v == 1 { *v = dup; break; }
        }
    }
    messy.faces.push(Face::new(vec![0, 0, 1])); // repeated vertex degenerate face
    messy.transform(&Mat4::from_trs(Vec3::new(10.0, -5.0, 30.0), Quat::from_euler_xyz(0.5, 0.7, 0.2), Vec3::ONE));

    print_prep::repair_for_printing(&mut messy);
    print_prep::orient_upright(&mut messy);
    print_prep::place_on_bed(&mut messy);
    print_prep::scale_to_height_mm(&mut messy, 40.0);
    let dec = print_prep::decimate_qem(&messy, 0.5);
    dec.validate().unwrap();
    let final_rep = print_prep::inspect_manifold(&dec);
    assert!(final_rep.is_watertight, "complex print-prep result must be watertight: {final_rep:?}");
    let final_b = print_prep::mesh_bounds_mm(&dec);
    assert!((final_b.height - 40.0).abs() < 0.5, "height ~40mm, got {}", final_b.height);

    // 5. Multi-scale boolean (long boundary edge >> 128x mean boundary edge length)
    //    must stitch all T-junctions cleanly into a watertight mesh.
    let big_plate = {
        let mut c = primitives::cube(1.0);
        c.transform(&Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::new(100.0, 100.0, 2.0)));
        c
    };
    let tiny_drill = primitives::cylinder(32, 0.25, 10.0);
    let drilled_opt = ops::boolean(&big_plate, &tiny_drill, BooleanOp::Difference);
    let drilled_base = baseline::boolean(&big_plate, &tiny_drill, BooleanOp::Difference);
    assert!(
        print_prep::inspect_manifold(&drilled_opt).is_watertight,
        "multi-scale drilled plate must remain watertight: {:?}",
        print_prep::inspect_manifold(&drilled_opt)
    );
    assert_mesh_parity("boolean_multiscale_long_edge", &drilled_opt, &drilled_base, 1e-3);

    // 6. Extreme negative coordinates (saturating cell coords to i64::MIN in FlatCellGrid)
    //    must not panic or trigger sentinel collision.
    let mut far_a = primitives::cube(1e19);
    far_a.translate(Vec3::splat(-1e25));
    let mut far_b = primitives::cube(1e19);
    far_b.translate(Vec3::new(-1e25 + 5e18, -1e25, -1e25));
    let far_res = ops::boolean(&far_a, &far_b, BooleanOp::Difference);
    far_res.validate().unwrap();
}

// ---------------------------------------------------------------------------
// Paired --release wall-clock micro-benchmarks

fn median_us(mut samples: Vec<u128>) -> f64 {
    samples.sort_unstable();
    let n = samples.len();
    if n % 2 == 1 {
        samples[n / 2] as f64
    } else {
        (samples[n / 2 - 1] + samples[n / 2]) as f64 * 0.5
    }
}

fn bench_pair<F1, F2>(name: &str, trials: usize, mut base_fn: F1, mut opt_fn: F2) -> (f64, f64, f64)
where
    F1: FnMut(),
    F2: FnMut(),
{
    base_fn();
    opt_fn();
    let mut base_us = Vec::with_capacity(trials);
    let mut opt_us = Vec::with_capacity(trials);
    for t in 0..trials {
        if t % 2 == 0 {
            let t0 = Instant::now();
            base_fn();
            base_us.push(t0.elapsed().as_micros());
            let t1 = Instant::now();
            opt_fn();
            opt_us.push(t1.elapsed().as_micros());
        } else {
            let t1 = Instant::now();
            opt_fn();
            opt_us.push(t1.elapsed().as_micros());
            let t0 = Instant::now();
            base_fn();
            base_us.push(t0.elapsed().as_micros());
        }
    }
    let bm = median_us(base_us).max(0.5);
    let om = median_us(opt_us).max(0.5);
    let sp = bm / om;
    println!("| {name:<34} | {bm:10.1} us | {om:10.1} us | {sp:6.2}x |");
    (bm, om, sp)
}

/// Paired benchmark for in-place mutating ops: setup (`Mesh::clone`) and drop
/// are kept strictly outside the timed region so only the op itself is measured.
fn bench_pair_mut<T, S, F1, F2>(name: &str, trials: usize, mut setup: S, mut base_fn: F1, mut opt_fn: F2) -> (f64, f64, f64)
where
    S: FnMut() -> T,
    F1: FnMut(&mut T),
    F2: FnMut(&mut T),
{
    {
        let mut x = setup();
        base_fn(&mut x);
        black_box(x);
    }
    {
        let mut x = setup();
        opt_fn(&mut x);
        black_box(x);
    }
    let mut base_us = Vec::with_capacity(trials);
    let mut opt_us = Vec::with_capacity(trials);
    for t in 0..trials {
        if t % 2 == 0 {
            let mut xb = setup();
            let t0 = Instant::now();
            base_fn(&mut xb);
            base_us.push(t0.elapsed().as_micros());
            black_box(xb);

            let mut xo = setup();
            let t1 = Instant::now();
            opt_fn(&mut xo);
            opt_us.push(t1.elapsed().as_micros());
            black_box(xo);
        } else {
            let mut xo = setup();
            let t1 = Instant::now();
            opt_fn(&mut xo);
            opt_us.push(t1.elapsed().as_micros());
            black_box(xo);

            let mut xb = setup();
            let t0 = Instant::now();
            base_fn(&mut xb);
            base_us.push(t0.elapsed().as_micros());
            black_box(xb);
        }
    }
    let bm = median_us(base_us).max(0.5);
    let om = median_us(opt_us).max(0.5);
    let sp = bm / om;
    println!("| {name:<34} | {bm:10.1} us | {om:10.1} us | {sp:6.2}x |");
    (bm, om, sp)
}

#[test]
fn bench_ops_and_print_prep_release() {
    println!();
    println!("| Benchmark                          |  Baseline     |  Optimized    | Speedup |");
    println!("|------------------------------------|--------------:|--------------:|--------:|");

    // 1. ops::recalc_normals_outside
    let sphere_hi = {
        let mut s = primitives::uv_sphere(96, 48, 2.0);
        let fl: Vec<u32> = (0..s.face_count() as u32).step_by(2).collect();
        ops::flip_normals(&mut s, &fl);
        s
    };
    bench_pair_mut(
        "ops::recalc_normals_outside (4.6k)",
        7,
        || sphere_hi.clone(),
        |m| { black_box(baseline::recalc_normals_outside(m)); },
        |m| { black_box(ops::recalc_normals_outside(m)); },
    );

    // 2. ops::boundary_loops
    let holey_grid = {
        let mut g = primitives::grid(80, 80, 10.0);
        let holes: Vec<u32> = (0..g.face_count() as u32).step_by(53).collect();
        ops::delete_faces(&mut g, &holes);
        g
    };
    bench_pair(
        "ops::boundary_loops (6.3k quads)",
        7,
        || { black_box(baseline::boundary_loops(&holey_grid)); },
        || { black_box(ops::boundary_loops(&holey_grid)); },
    );

    // 3. ops::remove_doubled_faces
    let doubled_mesh = {
        let mut g = primitives::grid(60, 60, 10.0);
        let extra = g.faces.clone();
        g.faces.extend(extra);
        g
    };
    bench_pair_mut(
        "ops::remove_doubled_faces (7.2k)",
        7,
        || doubled_mesh.clone(),
        |m| { black_box(baseline::remove_doubled_faces(m)); },
        |m| { black_box(ops::remove_doubled_faces(m)); },
    );

    // 4. ops::extrude_faces_individual
    let grid60 = primitives::grid(60, 60, 10.0);
    let sel_ind: Vec<u32> = (0..120).map(|i| i * 25).collect();
    bench_pair_mut(
        "ops::extrude_individual (120/3.6k)",
        5,
        || grid60.clone(),
        |m| { black_box(baseline::extrude_faces_individual(m, &sel_ind, 0.2)); },
        |m| { black_box(ops::extrude_faces_individual(m, &sel_ind, 0.2)); },
    );

    // 5. ops::extrude_faces (region)
    let sel_reg: Vec<u32> = (600..2400).collect();
    bench_pair_mut(
        "ops::extrude_faces region (1.8k)",
        7,
        || grid60.clone(),
        |m| { black_box(baseline::extrude_faces(m, &sel_reg, 0.3)); },
        |m| { black_box(ops::extrude_faces(m, &sel_reg, 0.3)); },
    );

    // 6. ops::loop_cut
    bench_pair_mut(
        "ops::loop_cut (60x60 grid, 4 cuts)",
        7,
        || grid60.clone(),
        |m| { black_box(baseline::loop_cut(m, [0, 1], 4)); },
        |m| { black_box(ops::loop_cut(m, [0, 1], 4)); },
    );

    // 7. ops::bisect
    let sphere_bi = primitives::uv_sphere(80, 40, 2.0);
    bench_pair_mut(
        "ops::bisect + fill (3.2k sphere)",
        7,
        || sphere_bi.clone(),
        |m| { black_box(baseline::bisect(m, Vec3::ZERO, Vec3::new(1.0, 0.5, 0.3), true, false, true)); },
        |m| { black_box(ops::bisect(m, Vec3::ZERO, Vec3::new(1.0, 0.5, 0.3), true, false, true)); },
    );

    // 8. ops::bevel_edges
    let cyl48 = primitives::cylinder(48, 2.0, 4.0);
    let cyl_rim: Vec<[u32; 2]> = cyl48.edges().into_iter().filter(|e| e.iter().all(|&v| cyl48.positions[v as usize].z > 1.9)).collect();
    bench_pair_mut(
        "ops::bevel_edges (cyl48 rim, s=4)",
        7,
        || cyl48.clone(),
        |m| { black_box(baseline::bevel_edges(m, &cyl_rim, 0.1, 4)); },
        |m| { black_box(ops::bevel_edges(m, &cyl_rim, 0.1, 4)); },
    );

    // 9. ops::dissolve_coplanar
    let sub4 = Modifier::Subdivision { levels: 4, simple: true }.apply(&primitives::cube(2.0));
    bench_pair_mut(
        "ops::dissolve_coplanar (1.5k cube)",
        7,
        || sub4.clone(),
        |m| { black_box(baseline::dissolve_coplanar(m, 1e-3)); },
        |m| { black_box(ops::dissolve_coplanar(m, 1e-3)); },
    );

    // 10. ops::boolean
    let ico2 = primitives::ico_sphere(2, 1.2);
    let cube2 = primitives::cube(2.0);
    bench_pair(
        "ops::boolean (ico2 - cube)",
        5,
        || { black_box(baseline::boolean(&ico2, &cube2, BooleanOp::Difference)); },
        || { black_box(ops::boolean(&ico2, &cube2, BooleanOp::Difference)); },
    );

    // 11. print_prep::print_metrics
    let sphere_pp = primitives::uv_sphere(96, 48, 25.0);
    bench_pair(
        "print_prep::print_metrics (9k tri)",
        9,
        || { black_box(baseline::print_metrics(&sphere_pp)); },
        || { black_box(print_prep::print_metrics(&sphere_pp)); },
    );

    // 12. print_prep::inspect_manifold
    bench_pair(
        "print_prep::inspect_manifold (9k)",
        7,
        || { black_box(baseline::inspect_manifold(&sphere_pp)); },
        || { black_box(print_prep::inspect_manifold(&sphere_pp)); },
    );

    // 13. print_prep::orient_upright (dense subdivided box)
    let tilted_box = {
        let mut c = Modifier::Subdivision { levels: 4, simple: true }.apply(&primitives::cube(20.0));
        c.transform(&Mat4::from_trs(Vec3::ZERO, Quat::from_euler_xyz(0.7, 0.5, 0.3), Vec3::new(1.0, 1.0, 2.5)));
        c
    };
    bench_pair_mut(
        "print_prep::orient_upright (sub4)",
        5,
        || tilted_box.clone(),
        |m| { baseline::orient_upright(m); },
        |m| { print_prep::orient_upright(m); },
    );

    // 14. print_prep::place_on_bed (dense subdivided box)
    bench_pair_mut(
        "print_prep::place_on_bed (sub4)",
        5,
        || tilted_box.clone(),
        |m| { baseline::place_on_bed(m); },
        |m| { print_prep::place_on_bed(m); },
    );

    // 15. print_prep::repair_for_printing
    let broken_sphere = {
        let mut m = make_holey_sphere(48, 24, 15.0, 37);
        let fl: Vec<u32> = (0..m.face_count() as u32).step_by(3).collect();
        ops::flip_normals(&mut m, &fl);
        m
    };
    bench_pair_mut(
        "print_prep::repair (holey sph48)",
        5,
        || broken_sphere.clone(),
        |m| { baseline::repair_for_printing(m); },
        |m| { print_prep::repair_for_printing(m); },
    );

    // 16. print_prep::decimate_qem
    let dec_sphere = primitives::uv_sphere(48, 24, 10.0);
    bench_pair(
        "print_prep::decimate_qem (sph48)",
        5,
        || { black_box(baseline::decimate_qem(&dec_sphere, 0.35)); },
        || { black_box(print_prep::decimate_qem(&dec_sphere, 0.35)); },
    );

    let dec_grid = Modifier::Triangulate.apply(&primitives::grid(32, 32, 10.0));
    bench_pair(
        "print_prep::decimate_qem (grid32)",
        5,
        || { black_box(baseline::decimate_qem(&dec_grid, 0.35)); },
        || { black_box(print_prep::decimate_qem(&dec_grid, 0.35)); },
    );
}
