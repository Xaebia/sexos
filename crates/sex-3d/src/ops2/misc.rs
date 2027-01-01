// SPDX-License-Identifier: GPL-3.0-only
//! Poke, edge rotate/split, split, extrude variants, spin and screw,
//! symmetrize, make planar, boolean intersect, offset edge loops and
//! Laplacian smoothing.
use super::*;
use crate::math::Quat;
use crate::mesh::ear_clip_into;
use crate::mesh::flat_table::{cell_key, pack_directed, pack_undirected, SpatialGrid, U64Map, U64Set};
use crate::ops::{self, BooleanOp};

/// Poke Faces (Blender's defaults: offset 0, centre "median weighted"): a
/// vertex at each selected face's centre, weighted by the lengths of the
/// edges at each corner, joined to every corner by a fan of triangles.
/// Leaves the triangles selected.
pub fn poke(m: &mut Mesh, faces: &[u32], offset: f32) -> Selection {
    let mut out = Vec::with_capacity(faces.len() * 4);
    m.positions.reserve(faces.len());
    let mut cs: Vec<Corner> = Vec::new();
    let mut edge_lens: Vec<f32> = Vec::new();
    for &f in faces {
        let fi = f as usize;
        if fi >= m.faces.len() {
            continue;
        }
        let src = m.faces[fi].clone();
        let n = src.verts.len();
        if n < 3 {
            continue;
        }
        cs.clear();
        let has_uv = src.uvs.len() == n;
        for i in 0..n {
            cs.push((src.verts[i], if has_uv { src.uvs[i] } else { Vec2::ZERO }));
        }
        edge_lens.clear();
        for i in 0..n {
            let next_i = if i + 1 == n { 0 } else { i + 1 };
            edge_lens.push(m.positions[cs[i].0 as usize].distance(m.positions[cs[next_i].0 as usize]));
        }
        let mut tw = 0.0f32;
        let mut prev_i = n - 1;
        for i in 0..n {
            tw += (edge_lens[prev_i] + edge_lens[i]) * 0.5;
            prev_i = i;
        }
        let (mut c, mut uv) = (Vec3::ZERO, Vec2::ZERO);
        let inv_n = 1.0 / n as f32;
        prev_i = n - 1;
        for i in 0..n {
            let w = (edge_lens[prev_i] + edge_lens[i]) * 0.5;
            let k = if tw > 0.0 { w / tw } else { inv_n };
            c += m.positions[cs[i].0 as usize] * k;
            uv = uv + cs[i].1 * k;
            prev_i = i;
        }
        let c = c + m.face_normal(fi) * offset;
        let cv = m.add_vertex(c);
        for i in 0..n {
            let next_i = if i + 1 == n { 0 } else { i + 1 };
            let tri = face_from(&src, &[cs[i], cs[next_i], (cv, uv)]);
            if i == 0 {
                m.faces[fi] = tri;
                out.push(f);
            } else {
                m.faces.push(tri);
                out.push(m.faces.len() as u32 - 1);
            }
        }
    }
    Selection::faces(m, out)
}

/// Rotate Edge: each selected edge between two faces is removed and the two
/// faces re-split one corner further round, clockwise by default (Blender's
/// `use_ccw` off). Leaves the rotated edges selected.
pub fn edge_rotate(m: &mut Mesh, edges: &[[u32; 2]], ccw: bool) -> Selection {
    let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    let mut dir: U64Map<u32> = U64Map::with_capacity(total_corners);
    let mut existing = U64Set::with_capacity(total_corners / 2 + m.loose_edges.len() + 8);
    for (fi, f) in m.faces.iter().enumerate() {
        let verts = &f.verts;
        let n = verts.len();
        if n >= 2 {
            for i in 0..n {
                let a = verts[i];
                let b = if i + 1 == n { verts[0] } else { verts[i + 1] };
                dir.insert(pack_directed(a, b), fi as u32);
                if a != b {
                    existing.insert(pack_undirected(a, b));
                }
            }
        }
    }
    for e in &m.loose_edges {
        if e[0] != e[1] {
            existing.insert(pack_undirected(e[0], e[1]));
        }
    }
    let mut out = Vec::with_capacity(edges.len());
    let mut fc: Vec<Corner> = Vec::new();
    let mut gc: Vec<Corner> = Vec::new();
    let mut l: Vec<Corner> = Vec::new();
    let mut arc_buf: Vec<Corner> = Vec::new();
    for e in edges {
        let (a, b) = (e[0], e[1]);
        let (Some(f), Some(g)) = (dir.get(pack_directed(a, b)), dir.get(pack_directed(b, a))) else { continue };
        if f == g {
            continue;
        }
        let rot = |face: &Face, first: u32, dst: &mut Vec<Corner>| {
            dst.clear();
            let n = face.verts.len();
            let has_uv = face.uvs.len() == n;
            let start = face.verts.iter().position(|&v| v == first).unwrap_or(0);
            for k in 0..n {
                let idx = (start + k) % n;
                dst.push((face.verts[idx], if has_uv { face.uvs[idx] } else { Vec2::ZERO }));
            }
        };
        rot(&m.faces[f as usize], a, &mut fc); // a, b, x...
        rot(&m.faces[g as usize], b, &mut gc); // b, a, y...
        if fc.len() < 3 || gc.len() < 3 {
            continue;
        }
        l.clear();
        l.push(fc[0]);
        l.extend_from_slice(&gc[2..]);
        let ib = l.len();
        l.push(fc[1]);
        l.extend_from_slice(&fc[2..]);
        let n = l.len();
        let (ia2, ib2) = if ccw { (1, (ib + 1) % n) } else { (n - 1, ib - 1) };
        let (na, nb) = (l[ia2].0, l[ib2].0);
        if na == nb || existing.contains(pack_undirected(na, nb)) || (ia2 + 1) % n == ib2 || (ib2 + 1) % n == ia2 {
            continue;
        }
        let fill_arc = |from: usize, to: usize, dst: &mut Vec<Corner>| {
            dst.clear();
            let mut i = from;
            loop {
                dst.push(l[i]);
                if i == to {
                    break;
                }
                i = if i + 1 == n { 0 } else { i + 1 };
            }
        };
        for fi in [f, g] {
            let verts = &m.faces[fi as usize].verts;
            let vn = verts.len();
            if vn >= 2 {
                for i in 0..vn {
                    let u = verts[i];
                    let v = if i + 1 == vn { verts[0] } else { verts[i + 1] };
                    dir.remove(pack_directed(u, v));
                }
            }
        }
        fill_arc(ia2, ib2, &mut arc_buf);
        let nf = face_from(&m.faces[f as usize], &arc_buf);
        fill_arc(ib2, ia2, &mut arc_buf);
        let ng = face_from(&m.faces[g as usize], &arc_buf);
        m.faces[f as usize] = nf;
        m.faces[g as usize] = ng;
        for fi in [f, g] {
            let verts = &m.faces[fi as usize].verts;
            let vn = verts.len();
            if vn >= 2 {
                for i in 0..vn {
                    let u = verts[i];
                    let v = if i + 1 == vn { verts[0] } else { verts[i + 1] };
                    dir.insert(pack_directed(u, v), fi);
                }
            }
        }
        existing.remove(pack_undirected(a, b));
        existing.insert(pack_undirected(na, nb));
        out.push(ek(na, nb));
    }
    Selection::edges(out)
}

/// Edge Split: the faces on either side of each selected edge stop sharing
/// it. Every vertex on a selected edge is split into one copy per fan of
/// faces still joined through unselected edges. Leaves the split edges (both
/// copies) selected.
pub fn edge_split(m: &mut Mesh, edges: &[[u32; 2]]) -> Selection {
    let nv = m.positions.len();
    let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    let est_edges = total_corners / 2 + 8;
    // Flat edge index + CSR edge->faces adjacency (eliminates HashMap<_, Vec<u32>>).
    let mut edge_id: U64Map<u32> = U64Map::with_capacity(est_edges);
    let mut edge_verts: Vec<[u32; 2]> = Vec::with_capacity(est_edges);
    let mut edge_deg: Vec<u32> = Vec::with_capacity(est_edges);
    let mut corner_edge: Vec<(u32, u32)> = Vec::with_capacity(total_corners);
    for (fi, f) in m.faces.iter().enumerate() {
        let verts = &f.verts;
        let n = verts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let a = verts[i];
            let b = if i + 1 == n { verts[0] } else { verts[i + 1] };
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let id = edge_id.get_or_insert_with(pack_directed(lo, hi), || {
                let next = edge_verts.len() as u32;
                edge_verts.push([lo, hi]);
                edge_deg.push(0);
                next
            });
            edge_deg[id as usize] += 1;
            corner_edge.push((id, fi as u32));
        }
    }
    let ne = edge_verts.len();
    let mut ef_start = vec![0usize; ne + 1];
    for i in 0..ne {
        ef_start[i + 1] = ef_start[i] + edge_deg[i] as usize;
    }
    let mut ef_fill = ef_start.clone();
    let mut ef_data = vec![0u32; ef_start[ne]];
    for (eid, fi) in corner_edge {
        let slot = ef_fill[eid as usize];
        ef_data[slot] = fi;
        ef_fill[eid as usize] = slot + 1;
    }

    let mut is_sel = vec![false; ne];
    let mut sel_edges: Vec<u32> = Vec::with_capacity(edges.len());
    for e in edges {
        if let Some(id) = edge_id.get(pack_undirected(e[0], e[1])) {
            if !is_sel[id as usize] {
                is_sel[id as usize] = true;
                sel_edges.push(id);
            }
        }
    }
    if sel_edges.is_empty() {
        return Selection::edges(Vec::new());
    }

    // Corners of each selected edge in each of its faces.
    let mut records: Vec<(u32, usize, usize)> = Vec::with_capacity(sel_edges.len() * 2);
    let mut verts: Vec<u32> = Vec::with_capacity(sel_edges.len() * 2);
    for &eid in &sel_edges {
        let [a, b] = edge_verts[eid as usize];
        verts.push(a);
        verts.push(b);
        for &f in &ef_data[ef_start[eid as usize]..ef_start[eid as usize + 1]] {
            let fv = &m.faces[f as usize].verts;
            if let (Some(i), Some(j)) = (fv.iter().position(|&v| v == a), fv.iter().position(|&v| v == b)) {
                records.push((f, i, j));
            }
        }
    }
    verts.sort_unstable();
    verts.dedup();

    let vf = vert_faces(m);
    // Vertex -> incident face-edge IDs (only needed for edges that have faces).
    let mut vert_edges: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (eid, &[a, b]) in edge_verts.iter().enumerate() {
        vert_edges[a as usize].push(eid as u32);
        vert_edges[b as usize].push(eid as u32);
    }

    let mut group_vert: Vec<u32> = Vec::new();
    for v in verts {
        let fs = &vf[v as usize];
        let deg = fs.len();
        if deg < 2 {
            continue;
        }
        let mut dsu = Dsu::new(deg);
        for &eid in &vert_edges[v as usize] {
            if is_sel[eid as usize] {
                continue;
            }
            let list = &ef_data[ef_start[eid as usize]..ef_start[eid as usize + 1]];
            if list.len() < 2 {
                continue;
            }
            let first = fs.iter().position(|&x| x == list[0]).unwrap() as u32;
            for &f in &list[1..] {
                let cur = fs.iter().position(|&x| x == f).unwrap() as u32;
                dsu.union(first, cur);
            }
        }
        // Dsu::union keeps the lower index as root, so iterating 0..deg visits
        // roots in strictly ascending order: root 0 keeps `v`, later roots copy.
        group_vert.clear();
        group_vert.resize(deg, NONE);
        let mut first = true;
        for (i, &f) in fs.iter().enumerate() {
            let r = dsu.find(i as u32) as usize;
            let mut nv_id = group_vert[r];
            if nv_id == NONE {
                nv_id = if std::mem::replace(&mut first, false) { v } else { m.copy_vertex(v) };
                group_vert[r] = nv_id;
            }
            if nv_id != v {
                for x in &mut m.faces[f as usize].verts {
                    if *x == v {
                        *x = nv_id;
                    }
                }
            }
        }
    }
    let out: Vec<[u32; 2]> = records.iter().map(|&(f, i, j)| ek(m.faces[f as usize].verts[i], m.faces[f as usize].verts[j])).collect();
    Selection::edges(out)
}

/// Split (Y): the selected faces stop sharing vertices with the rest of the
/// mesh (their border vertices are duplicated). Leaves them selected.
pub fn split(m: &mut Mesh, faces: &[u32]) -> Selection {
    let nf = m.faces.len();
    let nv = m.positions.len();
    let mut is_sel = vec![false; nf];
    let mut sorted: Vec<u32> = Vec::with_capacity(faces.len());
    for &f in faces {
        if (f as usize) < nf && !is_sel[f as usize] {
            is_sel[f as usize] = true;
            sorted.push(f);
        }
    }
    let mut outside = vec![false; nv];
    for (fi, f) in m.faces.iter().enumerate() {
        if !is_sel[fi] {
            for &v in &f.verts {
                outside[v as usize] = true;
            }
        }
    }
    for e in &m.loose_edges {
        outside[e[0] as usize] = true;
        outside[e[1] as usize] = true;
    }
    let mut copy = vec![NONE; nv];
    sorted.sort_unstable();
    for &f in &sorted {
        let len = m.faces[f as usize].verts.len();
        for c in 0..len {
            let v = m.faces[f as usize].verts[c];
            if outside[v as usize] {
                let mut nv_id = copy[v as usize];
                if nv_id == NONE {
                    nv_id = m.copy_vertex(v);
                    copy[v as usize] = nv_id;
                }
                m.faces[f as usize].verts[c] = nv_id;
            }
        }
    }
    Selection::faces(m, sorted)
}

/// Extrude the given faces (as one region), wire edges and lone vertices
/// with zero offset, the way Blender's Extrude starts before the move:
/// region faces move onto copies of their border vertices with side quads
/// along the border; other edges get a quad to their copy; other vertices an
/// edge. Returns the extruded copy (moved faces, copied edges and vertices).
pub fn extrude_geometry(m: &mut Mesh, faces: &[u32], edges: &[[u32; 2]], verts: &[u32]) -> Selection {
    let orig_nv = m.positions.len();
    let faces: Vec<u32> = faces.iter().copied().filter(|&f| (f as usize) < m.faces.len()).collect();
    let before: Vec<Vec<u32>> = faces.iter().map(|&f| m.faces[f as usize].verts.clone()).collect();
    let mut region_verts = if !verts.is_empty() { vec![false; orig_nv] } else { Vec::new() };
    if !verts.is_empty() {
        for fv in &before {
            for &v in fv {
                region_verts[v as usize] = true;
            }
        }
    }
    let mut region_edges = if !edges.is_empty() {
        let mut s = U64Set::with_capacity(before.iter().map(Vec::len).sum::<usize>() / 2 + 8);
        for fv in &before {
            let n = fv.len();
            if n >= 2 {
                for w in fv.windows(2) {
                    s.insert(pack_undirected(w[0], w[1]));
                }
                s.insert(pack_undirected(fv[n - 1], fv[0]));
            }
        }
        s
    } else {
        U64Set::with_capacity(0)
    };
    let mut copy = vec![NONE; orig_nv];
    let mut copied_vals: Vec<u32> = Vec::new();
    if !faces.is_empty() {
        ops::extrude_faces(m, &faces, 0.0);
        for (k, &f) in faces.iter().enumerate() {
            for (i, &v) in before[k].iter().enumerate() {
                let nv = m.faces[f as usize].verts[i];
                if nv != v && copy[v as usize] == NONE {
                    copy[v as usize] = nv;
                    copied_vals.push(nv);
                }
            }
        }
    }
    let mut new_edges = Vec::new();
    let mut in_edge = if !edges.is_empty() && !verts.is_empty() { vec![false; orig_nv] } else { Vec::new() };
    if !edges.is_empty() {
        let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
        let mut dir = U64Set::with_capacity(total_corners);
        for f in &m.faces {
            let fv = &f.verts;
            let n = fv.len();
            if n >= 2 {
                for w in fv.windows(2) {
                    dir.insert(pack_directed(w[0], w[1]));
                }
                dir.insert(pack_directed(fv[n - 1], fv[0]));
            }
        }
        let mut removed_loose = U64Set::with_capacity(edges.len());
        new_edges.reserve(edges.len());
        for e in edges {
            let (a, b) = (e[0], e[1]);
            if a == b || region_edges.contains(pack_undirected(a, b)) {
                continue;
            }
            if !in_edge.is_empty() {
                if (a as usize) < orig_nv {
                    in_edge[a as usize] = true;
                }
                if (b as usize) < orig_nv {
                    in_edge[b as usize] = true;
                }
            }
            let na = if (a as usize) < copy.len() && copy[a as usize] != NONE {
                copy[a as usize]
            } else {
                let nv = m.copy_vertex(a);
                if (a as usize) < copy.len() {
                    copy[a as usize] = nv;
                }
                copied_vals.push(nv);
                nv
            };
            let nb = if (b as usize) < copy.len() && copy[b as usize] != NONE {
                copy[b as usize]
            } else {
                let nv = m.copy_vertex(b);
                if (b as usize) < copy.len() {
                    copy[b as usize] = nv;
                }
                copied_vals.push(nv);
                nv
            };
            if dir.contains(pack_directed(a, b)) {
                m.add_face(&[b, a, na, nb]);
            } else {
                m.add_face(&[a, b, nb, na]);
            }
            removed_loose.insert(pack_undirected(a, b));
            new_edges.push(ek(na, nb));
        }
        if !m.loose_edges.is_empty() && !removed_loose.is_empty() {
            m.loose_edges.retain(|le| !removed_loose.contains(pack_undirected(le[0], le[1])));
        }
    }
    // Silence unused-mut lint on region_edges when empty.
    let _ = &mut region_edges;
    for &v in verts {
        let vi = v as usize;
        if vi >= orig_nv || region_verts[vi] || (!in_edge.is_empty() && in_edge[vi]) {
            continue;
        }
        let nv = m.copy_vertex(v);
        m.loose_edges.push([v, nv]);
        copy[vi] = nv;
        copied_vals.push(nv);
    }
    ops::fill_missing_uvs(m);
    let mut s = Selection::faces(m, faces);
    s.verts.extend(copied_vals);
    s.verts.sort_unstable();
    s.verts.dedup();
    s.edges.extend(new_edges);
    s.edges.sort_unstable();
    s.edges.dedup();
    s
}

/// Extrude Repeat (Blender's defaults: 10 steps): extrude the selection
/// `steps` times, moving each copy by `offset`. Returns the last copy.
pub fn extrude_repeat(m: &mut Mesh, faces: &[u32], edges: &[[u32; 2]], verts: &[u32], offset: Vec3, steps: u32) -> Selection {
    let mut cur = Selection { verts: verts.to_vec(), edges: edges.to_vec(), faces: faces.to_vec() };
    for _ in 0..steps {
        let next = extrude_geometry(m, &cur.faces, &cur.edges, &cur.verts);
        for &v in &next.verts {
            m.positions[v as usize] += offset;
        }
        cur = next;
    }
    cur
}

/// Extrude Manifold: a region extrude where a side wall that would lie in
/// the plane of the face next to it (that face is at right angles to the
/// region) is merged into that face instead, and the border vertices left
/// in a straight line along the extrusion are dissolved, so pushing or
/// pulling a face lengthens the shape without adding loops. Leaves the
/// region selected, ready to move along `normal`.
pub fn extrude_manifold(m: &mut Mesh, faces: &[u32]) -> Selection {
    let n = faces.iter().fold(Vec3::ZERO, |a, &f| a + m.face_normal(f as usize) * m.face_area(f as usize)).normalize();
    let first_side = m.faces.len() as u32;
    let mut region = vec![false; first_side as usize];
    for &f in faces {
        if (f as usize) < region.len() {
            region[f as usize] = true;
        }
    }
    let sides = ops::extrude_faces(m, faces, 0.0);
    let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    let mut dir: U64Map<u32> = U64Map::with_capacity(total_corners);
    for (fi, f) in m.faces.iter().enumerate() {
        let fv = &f.verts;
        let len = fv.len();
        if len >= 2 {
            for i in 0..len {
                let u = fv[i];
                let v = if i + 1 == len { fv[0] } else { fv[i + 1] };
                dir.insert(pack_directed(u, v), fi as u32);
            }
        }
    }
    let mut remove = vec![false; m.faces.len()];
    let mut border: Vec<u32> = Vec::new();
    for &s in &sides {
        let (a, b) = (m.faces[s as usize].verts[0], m.faces[s as usize].verts[1]);
        let Some(g) = dir.get(pack_directed(b, a)) else { continue };
        if g >= first_side || region[g as usize] || remove[g as usize] {
            continue;
        }
        if m.face_normal(g as usize).dot(n).abs() > 1e-3 {
            continue;
        }
        if let Some(lp) = region_outline(m, &[g, s]) {
            m.faces[g as usize] = face_from(&m.faces[g as usize], &lp);
            remove[s as usize] = true;
            border.push(a);
            border.push(b);
        }
    }
    retain_faces(m, &remove);
    // Border vertices now between the copy and one straight edge along n.
    let adj = adjacency(m);
    let straight: Vec<u32> = border
        .into_iter()
        .filter(|&v| {
            let nb = &adj[v as usize];
            nb.len() == 2 && nb.iter().all(|&u| {
                let d = m.positions[u as usize] - m.positions[v as usize];
                d.length() < 1e-9 || (d.normalize().dot(n)).abs() > 0.999
            })
        })
        .collect();
    dissolve_valence2(m, &straight);
    ops::fill_missing_uvs(m);
    let remap = compact(m);
    let _ = remap;
    Selection::faces(m, faces.to_vec())
}

/// Spin: extrude the selection `steps` times, rotating each copy by
/// `angle / steps` about `axis` through `center` (and moving it
/// `advance / steps` along the axis, for Screw). Wire edges are oriented so
/// the new faces point away from the axis. A full turn without advance
/// merges the last copy into the start (Blender's auto merge). Returns the
/// last copy.
pub fn spin(m: &mut Mesh, faces: &[u32], edges: &[[u32; 2]], verts: &[u32], center: Vec3, axis: Vec3, angle: f32, steps: u32, advance: f32) -> Selection {
    let steps = steps.max(1);
    let axis = axis.normalize();
    if axis == Vec3::ZERO {
        return Selection::default();
    }
    let q = Quat::from_axis_angle(axis, angle / steps as f32);
    let step_adv = axis * (advance / steps as f32);
    let oriented: Vec<[u32; 2]> = if edges.is_empty() {
        Vec::new()
    } else {
        let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
        let mut face_edges = U64Set::with_capacity(total_corners / 2 + 8);
        for f in &m.faces {
            let fv = &f.verts;
            let n = fv.len();
            if n >= 2 {
                for w in fv.windows(2) {
                    face_edges.insert(pack_undirected(w[0], w[1]));
                }
                face_edges.insert(pack_undirected(fv[n - 1], fv[0]));
            }
        }
        // Orient wire edges for outward faces: quad [a, b, b', a'] has normal d x t.
        edges
            .iter()
            .map(|e| {
                if face_edges.contains(pack_undirected(e[0], e[1])) {
                    return *e;
                }
                let (pa, pb) = (m.positions[e[0] as usize], m.positions[e[1] as usize]);
                let mid = (pa + pb) * 0.5 - center;
                let radial = mid - axis * mid.dot(axis);
                let t = axis.cross(radial) * angle.signum();
                let nrm = (pb - pa).cross(t);
                let s = if nrm.dot(radial).abs() > 1e-6 * nrm.length() * radial.length() { nrm.dot(radial) } else { nrm.dot(axis) * angle.signum() };
                if s < 0.0 {
                    [e[1], e[0]]
                } else {
                    *e
                }
            })
            .collect()
    };
    let first_faces = m.faces.len();
    let mut start_verts: Vec<u32> = verts.to_vec();
    start_verts.extend(oriented.iter().flat_map(|e| [e[0], e[1]]));
    start_verts.extend(faces.iter().flat_map(|&f| m.faces[f as usize].verts.iter().copied()));
    let region_dir = if faces.is_empty() {
        0.0
    } else {
        let c = faces.iter().fold(Vec3::ZERO, |a, &f| a + m.face_center(f as usize)) / faces.len() as f32;
        let nrm = faces.iter().fold(Vec3::ZERO, |a, &f| a + m.face_normal(f as usize));
        let motion = axis.cross(c - center) * angle.signum() + axis * advance;
        nrm.dot(motion)
    };
    let mut cur = Selection { verts: verts.to_vec(), edges: oriented, faces: faces.to_vec() };
    for _ in 0..steps {
        let next = extrude_geometry(m, &cur.faces, &cur.edges, &cur.verts);
        for &v in &next.verts {
            let p = m.positions[v as usize] - center;
            m.positions[v as usize] = center + q.rotate(p) + step_adv;
        }
        cur = next;
    }
    // Region extrude winds side walls for a move along the region normal.
    if region_dir < 0.0 {
        let mut is_region = vec![false; m.faces.len()];
        for &f in faces {
            if (f as usize) < is_region.len() {
                is_region[f as usize] = true;
            }
        }
        for f in first_faces..m.faces.len() {
            if !is_region[f] {
                m.faces[f].verts.reverse();
                m.faces[f].uvs.reverse();
            }
        }
    }
    let full = (angle.abs() - core::f32::consts::TAU).abs() < 1e-4 && advance == 0.0;
    if full {
        let mut cand = start_verts;
        cand.extend(cur.verts.iter().copied());
        let tol = 1e-5 * scale_of(m);
        weld_subset(m, &cand, tol);
        if !faces.is_empty() {
            // The region came back to where it started: it is now an inner wall.
            let mut remove = vec![false; m.faces.len()];
            for &f in faces {
                if (f as usize) < remove.len() {
                    remove[f as usize] = true;
                }
            }
            retain_faces(m, &remove);
        }
        compact(m);
        return Selection::default();
    }
    cur
}

/// Screw (Blender's defaults: 9 steps, 1 turn): spin an open chain of
/// selected edges about `axis` through `center`, advancing each turn by the
/// distance between the chain's two ends along the axis, and merging the
/// ends of consecutive turns.
pub fn screw(m: &mut Mesh, edges: &[[u32; 2]], center: Vec3, axis: Vec3, steps: u32, turns: u32) -> Result<Selection, String> {
    let mut deg_map: U64Map<u32> = U64Map::with_capacity(edges.len() * 2);
    let mut degs: Vec<(u32, u32)> = Vec::with_capacity(edges.len() * 2);
    for e in edges {
        for &v in e {
            let idx = deg_map.get_or_insert_with(v as u64, || {
                let id = degs.len() as u32;
                degs.push((v, 0));
                id
            });
            degs[idx as usize].1 += 1;
        }
    }
    let mut ends = [0u32; 2];
    let mut end_count = 0usize;
    for &(v, d) in &degs {
        if d > 2 {
            return Err("Screw needs one open chain of selected edges".into());
        }
        if d == 1 {
            if end_count < 2 {
                ends[end_count] = v;
            }
            end_count += 1;
        }
    }
    if end_count != 2 {
        return Err("Screw needs one open chain of selected edges".into());
    }
    let axis = axis.normalize();
    let pitch = (m.positions[ends[1] as usize] - m.positions[ends[0] as usize]).dot(axis).abs();
    let turns = turns.max(1);
    let before = m.positions.len() as u32;
    let s = spin(m, &[], edges, &[], center, axis, core::f32::consts::TAU * turns as f32, steps.max(1) * turns, pitch * turns as f32);
    let mut cand: Vec<u32> = Vec::with_capacity((m.positions.len() - before as usize) + degs.len());
    cand.extend(before..m.positions.len() as u32);
    cand.extend(degs.iter().map(|&(v, _)| v));
    let tol = 1e-5 * scale_of(m);
    weld_subset(m, &cand, tol);
    let remap = compact(m);
    Ok(Selection::verts(remap_list(&s.verts, &remap)))
}

/// A mesh of just the given faces (vertices renumbered).
fn submesh(m: &Mesh, faces: &[u32]) -> Mesh {
    let mut out = Mesh::new();
    out.faces.reserve(faces.len());
    if faces.len() * 16 >= m.positions.len() {
        let mut map = vec![NONE; m.positions.len()];
        for &f in faces {
            let src = &m.faces[f as usize];
            let mut verts = Vec::with_capacity(src.verts.len());
            for &v in &src.verts {
                let mut nv = map[v as usize];
                if nv == NONE {
                    nv = out.positions.len() as u32;
                    out.positions.push(m.positions[v as usize]);
                    map[v as usize] = nv;
                }
                verts.push(nv);
            }
            out.faces.push(Face { verts, uvs: src.uvs.clone(), material: src.material, smooth: src.smooth });
        }
    } else {
        let mut map: U64Map<u32> = U64Map::with_capacity(faces.len() * 4);
        for &f in faces {
            let src = &m.faces[f as usize];
            let mut verts = Vec::with_capacity(src.verts.len());
            for &v in &src.verts {
                let nv = map.get_or_insert_with(v as u64, || {
                    let id = out.positions.len() as u32;
                    out.positions.push(m.positions[v as usize]);
                    id
                });
                verts.push(nv);
            }
            out.faces.push(Face { verts, uvs: src.uvs.clone(), material: src.material, smooth: src.smooth });
        }
    }
    out
}

fn axis_vec(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}
fn set_axis(p: &mut Vec3, axis: usize, v: f32) {
    match axis {
        0 => p.x = v,
        1 => p.y = v,
        _ => p.z = v,
    }
}

/// Symmetrize (Blender's default direction -X to +X): the selected faces
/// are cut at the mirror plane, the half on the `negative_to_positive`
/// side's far side is replaced by a mirrored copy of the other half, and the
/// halves are welded at the plane (and to the unselected mesh around them).
/// Leaves the symmetric faces selected.
pub fn symmetrize(m: &mut Mesh, faces: &[u32], axis: usize, negative_to_positive: bool, threshold: f32) -> Selection {
    let mut sel: Vec<u32> = faces.iter().copied().filter(|&f| (f as usize) < m.faces.len()).collect();
    sel.sort_unstable();
    sel.dedup();
    if sel.is_empty() {
        return Selection::default();
    }
    let n = axis_vec(axis);
    let mut sub = submesh(m, &sel);
    ops::bisect(&mut sub, Vec3::ZERO, n, false, !negative_to_positive, negative_to_positive);
    for p in &mut sub.positions {
        if p[axis].abs() <= threshold {
            set_axis(p, axis, 0.0);
        }
    }
    let mut mir = sub.clone();
    for p in &mut mir.positions {
        let v = -p[axis];
        set_axis(p, axis, v);
    }
    mir.flip_normals();
    sub.append(&mir);
    let on_plane: Vec<u32> = (0..sub.positions.len() as u32).filter(|&v| sub.positions[v as usize][axis] == 0.0).collect();
    weld_subset(&mut sub, &on_plane, threshold.max(1e-6));
    ops::remove_doubled_faces(&mut sub);
    compact(&mut sub);
    let old_verts: Vec<u32> = sel.iter().flat_map(|&f| m.faces[f as usize].verts.iter().copied()).collect();
    let mut remove = vec![false; m.faces.len()];
    for &f in &sel {
        remove[f as usize] = true;
    }
    retain_faces(m, &remove);
    let base = m.faces.len() as u32;
    let off = m.append(&sub);
    let new_faces: Vec<u32> = (base..m.faces.len() as u32).collect();
    let mut cand = old_verts;
    cand.extend(off..m.positions.len() as u32);
    weld_subset(m, &cand, threshold.max(1e-6 * scale_of(m)));
    compact(m);
    Selection::faces(m, new_faces)
}

/// Snap to Symmetry (Blender's defaults: -X to +X, threshold 0.05, factor
/// 0.5, centre on): each selected vertex on the source side finds the
/// selected vertex nearest its mirror image (within `threshold`); the pair
/// is moved to mirror each other exactly, mixed by `factor` (1 keeps the
/// source). Unpaired vertices within `threshold` of the plane snap onto it.
pub fn symmetry_snap(m: &mut Mesh, verts: &[u32], axis: usize, negative_to_positive: bool, threshold: f32, factor: f32, use_center: bool) -> Selection {
    let nv = m.positions.len();
    let sel: Vec<u32> = verts.iter().copied().filter(|&v| (v as usize) < nv).collect();
    if sel.is_empty() || threshold < 0.0 || threshold.is_nan() {
        return Selection::verts(sel);
    }
    let mirror = |p: Vec3| {
        let mut q = p;
        set_axis(&mut q, axis, -p[axis]);
        q
    };
    let src_side = |p: Vec3| if negative_to_positive { p[axis] < 0.0 } else { p[axis] > 0.0 };
    let mut paired = vec![false; nv];
    // Index target-side selected vertices in a 3D spatial grid for O(N) lookup
    // while preserving exact tie-breaking (closest distance, then earliest in `sel`).
    let mut targets: Vec<(u32, usize)> = Vec::new();
    for (pos_idx, &w) in sel.iter().enumerate() {
        let pw = m.positions[w as usize];
        if !src_side(pw) && pw.x.is_finite() && pw.y.is_finite() && pw.z.is_finite() {
            targets.push((w, pos_idx));
        }
    }
    if !targets.is_empty() {
        let cell = (threshold as f64).max(1e-12);
        let inv_cell = 1.0 / cell;
        let use_sq = threshold < 1e18;
        let thresh_sq = threshold * threshold;
        let mut grid = SpatialGrid::with_capacity(targets.len());
        for (ti, &(w, _)) in targets.iter().enumerate() {
            let ck = cell_key(m.positions[w as usize], inv_cell);
            grid.insert(ck, ti as u32);
        }
        for &v in &sel {
            let pv = m.positions[v as usize];
            if !src_side(pv) || pv[axis].abs() <= threshold * 0.5 || paired[v as usize] {
                continue;
            }
            if !(pv.x.is_finite() && pv.y.is_finite() && pv.z.is_finite()) {
                continue;
            }
            let target = mirror(pv);
            let ck = cell_key(target, inv_cell);
            let mut best_w = NONE;
            let mut best_d = f32::INFINITY;
            let mut best_pos = usize::MAX;
            for dx in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dz in -1..=1i64 {
                        let nk = [ck[0] + dx, ck[1] + dy, ck[2] + dz];
                        grid.for_each_in_cell(nk, |ti| {
                            let (w, pos_idx) = targets[ti as usize];
                            if w == v || paired[w as usize] {
                                return false;
                            }
                            let pw = m.positions[w as usize];
                            let d = if use_sq {
                                let d2 = (pw - target).length_squared();
                                if d2 > thresh_sq {
                                    return false;
                                }
                                d2
                            } else {
                                let d1 = pw.distance(target);
                                if d1 > threshold {
                                    return false;
                                }
                                d1
                            };
                            if d < best_d || (d == best_d && pos_idx < best_pos) {
                                best_d = d;
                                best_w = w;
                                best_pos = pos_idx;
                            }
                            false
                        });
                    }
                }
            }
            if best_w != NONE {
                let mixed = mirror(m.positions[best_w as usize]).lerp(pv, factor);
                m.positions[v as usize] = mixed;
                m.positions[best_w as usize] = mirror(mixed);
                paired[v as usize] = true;
                paired[best_w as usize] = true;
            }
        }
    }
    if use_center {
        for &v in &sel {
            if !paired[v as usize] && m.positions[v as usize][axis].abs() <= threshold {
                set_axis(&mut m.positions[v as usize], axis, 0.0);
            }
        }
    }
    Selection::verts(sel)
}

/// Make Planar Faces (Blender's defaults: factor 1, one iteration): each
/// selected face's vertices are projected onto its plane; vertices shared by
/// several faces take the average.
pub fn face_make_planar(m: &mut Mesh, faces: &[u32], factor: f32, repeat: u32) {
    let nv = m.positions.len();
    if nv == 0 || faces.is_empty() {
        return;
    }
    let mut acc = vec![(Vec3::ZERO, 0.0f32); nv];
    let mut touched: Vec<u32> = Vec::new();
    for _ in 0..repeat.max(1) {
        touched.clear();
        for &f in faces {
            let fi = f as usize;
            if fi >= m.faces.len() || m.faces[fi].verts.len() < 4 {
                continue;
            }
            let (n, c) = (m.face_normal(fi), m.face_center(fi));
            for &v in &m.faces[fi].verts {
                let vi = v as usize;
                let p = m.positions[vi];
                let e = &mut acc[vi];
                if e.1 == 0.0 {
                    touched.push(v);
                }
                e.0 += p - n * (p - c).dot(n);
                e.1 += 1.0;
            }
        }
        for &v in &touched {
            let vi = v as usize;
            let (s, c) = acc[vi];
            acc[vi] = (Vec3::ZERO, 0.0);
            let p = m.positions[vi];
            m.positions[vi] = p.lerp(s / c, factor);
        }
    }
}

/// Intersect (Boolean) (Blender's default: Difference): the unselected
/// faces are combined with the selected ones as two solids, unselected
/// `op` selected. The mesh is replaced by the result (wire edges kept);
/// nothing stays selected.
pub fn intersect_boolean(m: &mut Mesh, faces: &[u32], op: BooleanOp) -> Result<(), String> {
    let nf = m.faces.len();
    let mut is_sel = vec![false; nf];
    for &f in faces {
        if (f as usize) < nf {
            is_sel[f as usize] = true;
        }
    }
    let mut a_faces = Vec::with_capacity(nf);
    let mut b_faces = Vec::with_capacity(faces.len().min(nf));
    for f in 0..nf {
        if is_sel[f] {
            b_faces.push(f as u32);
        } else {
            a_faces.push(f as u32);
        }
    }
    if a_faces.is_empty() || b_faces.is_empty() {
        return Err("Select the cutting faces; the unselected faces are cut".into());
    }
    let mut out = ops::boolean(&submesh(m, &a_faces), &submesh(m, &b_faces), op);
    for e in &m.loose_edges {
        let a = out.add_vertex(m.positions[e[0] as usize]);
        let b = out.add_vertex(m.positions[e[1] as usize]);
        out.loose_edges.push([a, b]);
    }
    *m = out;
    Ok(())
}

/// Merge the selected vertices at the position of `target` (Blender's
/// Merge At First / At Last). Returns the merged vertex.
pub fn merge_at_vertex(m: &mut Mesh, verts: &[u32], target: u32) -> Option<u32> {
    let p = *m.positions.get(target as usize)?;
    let v = ops::merge_at_center(m, verts)?;
    m.positions[v as usize] = p;
    Some(v)
}

/// Offset Edge Loops: a new edge loop either side of the selected edges,
/// a fraction `t` of the way along the edges leading away from them (the
/// selected loop stays). Each face next to the loop is cut in two; faces
/// further out gain the new vertex on their shared edge. Leaves the new
/// loops selected.
pub fn offset_edge_loops(m: &mut Mesh, edges: &[[u32; 2]], t: f32) -> Selection {
    let mut sel = U64Set::with_capacity(edges.len());
    for e in edges {
        sel.insert(pack_undirected(e[0], e[1]));
    }
    let mut points: U64Map<u32> = U64Map::with_capacity(edges.len() * 4);
    let mut new_edges = Vec::with_capacity(edges.len() * 2);
    let nf = m.faces.len();
    let mut rung_map: U64Map<u32> = U64Map::with_capacity(edges.len() * 4);
    let mut unique_rungs: Vec<(u32, u32, u32)> = Vec::with_capacity(edges.len() * 4);
    let mut cs: Vec<Corner> = Vec::new();
    for fi in 0..nf {
        let n = m.faces[fi].verts.len();
        if n < 3 {
            continue;
        }
        let mut hit_idx = usize::MAX;
        let mut hit_count = 0usize;
        for i in 0..n {
            let next_i = if i + 1 == n { 0 } else { i + 1 };
            if sel.contains(pack_undirected(m.faces[fi].verts[i], m.faces[fi].verts[next_i])) {
                hit_idx = i;
                hit_count += 1;
                if hit_count > 1 {
                    break;
                }
            }
        }
        if hit_count != 1 {
            continue;
        }
        let f = m.faces[fi].clone();
        let i = hit_idx;
        let next_i = if i + 1 == n { 0 } else { i + 1 };
        let after_i = (i + 2) % n;
        let prev_i = if i == 0 { n - 1 } else { i - 1 };
        let (a, b) = (f.verts[i], f.verts[next_i]);
        let (after_b, before_a) = (f.verts[after_i], f.verts[prev_i]);
        cs.clear();
        let has_uv = f.uvs.len() == n;
        for k in 0..n {
            cs.push((f.verts[k], if has_uv { f.uvs[k] } else { Vec2::ZERO }));
        }
        let na = points.get_or_insert_with(pack_directed(a, before_a), || {
            let p = m.positions[a as usize].lerp(m.positions[before_a as usize], t);
            m.add_vertex(p)
        });
        let nb = points.get_or_insert_with(pack_directed(b, after_b), || {
            let p = m.positions[b as usize].lerp(m.positions[after_b as usize], t);
            m.add_vertex(p)
        });
        // Keep the first rung per undirected edge, matching sequential insert_edge_vertex.
        rung_map.get_or_insert_with(pack_undirected(a, before_a), || {
            let id = unique_rungs.len() as u32;
            unique_rungs.push((a, before_a, na));
            id
        });
        rung_map.get_or_insert_with(pack_undirected(b, after_b), || {
            let id = unique_rungs.len() as u32;
            unique_rungs.push((b, after_b, nb));
            id
        });
        let (ua, ub) = (cs[i].1, cs[next_i].1);
        let (ua2, ub2) = (ua.lerp(cs[prev_i].1, t), ub.lerp(cs[after_i].1, t));
        let p1 = [cs[i], cs[next_i], (nb, ub2), (na, ua2)];
        let mut p2 = Vec::with_capacity(n);
        p2.push((na, ua2));
        p2.push((nb, ub2));
        for k in 2..n {
            p2.push(cs[(i + k) % n]);
        }
        m.faces[fi] = face_from(&f, &p1);
        m.faces.push(face_from(&f, &p2));
        new_edges.push(ek(na, nb));
    }
    // Faces further out share the cut edges: single O(F) pass instead of O(R * F).
    if !unique_rungs.is_empty() {
        let mut new_verts: Vec<u32> = Vec::new();
        let mut new_uvs: Vec<Vec2> = Vec::new();
        for f in &mut m.faces {
            let n = f.verts.len();
            if n < 2 {
                continue;
            }
            let mut has_hit = false;
            for i in 0..n {
                let j = if i + 1 == n { 0 } else { i + 1 };
                if rung_map.get(pack_undirected(f.verts[i], f.verts[j])).is_some() {
                    has_hit = true;
                    break;
                }
            }
            if !has_hit {
                continue;
            }
            let has_uv = !f.uvs.is_empty();
            new_verts.clear();
            new_uvs.clear();
            for i in 0..n {
                let j = if i + 1 == n { 0 } else { i + 1 };
                let a = f.verts[i];
                let b = f.verts[j];
                new_verts.push(a);
                if has_uv {
                    new_uvs.push(f.uvs[i]);
                }
                if let Some(rid) = rung_map.get(pack_undirected(a, b)) {
                    let (p, _q, x) = unique_rungs[rid as usize];
                    new_verts.push(x);
                    if has_uv {
                        let tt = if a == p { t } else { 1.0 - t };
                        new_uvs.push(f.uvs[i].lerp(f.uvs[j], tt));
                    }
                }
            }
            f.verts.clear();
            f.verts.extend_from_slice(&new_verts);
            if has_uv {
                f.uvs.clear();
                f.uvs.extend_from_slice(&new_uvs);
            }
        }
        if !m.loose_edges.is_empty() {
            m.loose_edges.retain(|e| rung_map.get(pack_undirected(e[0], e[1])).is_none());
        }
    }
    Selection::edges(new_edges)
}

/// Laplacian Smooth (Blender's defaults: 1 repeat, lambda 1, border lambda
/// 5e-5, volume preserved): implicit smoothing with cotangent weights solved
/// by Gauss-Seidel; unselected vertices stay fixed, boundary vertices use
/// the border lambda, and the selection is rescaled about its centre to keep
/// the mesh volume.
pub fn smooth_laplacian(m: &mut Mesh, verts: &[u32], repeat: u32, lambda: f32, lambda_border: f32, preserve_volume: bool) {
    let nv = m.positions.len();
    let sel: Vec<u32> = verts.iter().copied().filter(|&v| (v as usize) < nv).collect();
    if sel.is_empty() {
        return;
    }
    let v0 = if preserve_volume { m.volume() } else { 0.0 };
    let total_corners: usize = m.faces.iter().map(|f| f.verts.len()).sum();
    let est_edges = total_corners / 2 + m.loose_edges.len() + 8;

    // Boundary vertices: endpoints of edges incident to exactly 1 face.
    let mut is_boundary = vec![false; nv];
    {
        let mut edge_id: U64Map<u32> = U64Map::with_capacity(est_edges);
        let mut edge_info: Vec<(u32, u32, u32)> = Vec::with_capacity(est_edges);
        for f in &m.faces {
            let fv = &f.verts;
            let n = fv.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = fv[i];
                let b = if i + 1 == n { fv[0] } else { fv[i + 1] };
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let id = edge_id.get_or_insert_with(pack_directed(lo, hi), || {
                    let next = edge_info.len() as u32;
                    edge_info.push((lo, hi, 0));
                    next
                });
                edge_info[id as usize].2 += 1;
            }
        }
        for &(a, b, cnt) in &edge_info {
            if cnt == 1 {
                is_boundary[a as usize] = true;
                is_boundary[b as usize] = true;
            }
        }
    }

    let mut w_map: U64Map<u32> = U64Map::with_capacity(est_edges);
    let mut w_edges: Vec<(u32, u32, f32)> = Vec::with_capacity(est_edges);
    let mut deg = vec![0usize; nv];
    let mut nbr_start = vec![0usize; nv + 1];
    let mut nbr_fill = vec![0usize; nv];
    let mut nbr_data: Vec<(u32, f32)> = Vec::new();
    let mut pts_scratch = Vec::new();
    let mut idx_scratch = Vec::new();
    let mut tris_scratch = Vec::new();

    #[inline(always)]
    fn add_tri_cot(pos: &[Vec3], v0: u32, v1: u32, v2: u32, w_map: &mut U64Map<u32>, w_edges: &mut Vec<(u32, u32, f32)>) {
        let p = [pos[v0 as usize], pos[v1 as usize], pos[v2 as usize]];
        let vs = [v0, v1, v2];
        for k in 0..3 {
            let kn = if k == 2 { 0 } else { k + 1 };
            let ko = if k == 0 { 2 } else { k - 1 };
            let (i, j) = (vs[k], vs[kn]);
            let o = p[ko];
            let (a, b) = (p[k] - o, p[kn] - o);
            let s = a.cross(b).length();
            let cot = if s > 1e-12 { a.dot(b) / s } else { 0.0 };
            let w_val = (cot * 0.5).max(1e-4);
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            let id = w_map.get_or_insert_with(pack_directed(lo, hi), || {
                let next = w_edges.len() as u32;
                w_edges.push((lo, hi, 0.0));
                next
            });
            w_edges[id as usize].2 += w_val;
        }
    }

    for _ in 0..repeat.max(1) {
        w_map.clear();
        w_edges.clear();
        let pos = &m.positions;
        for (fi, f) in m.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            if n < 3 {
                continue;
            }
            if n == 3 {
                add_tri_cot(pos, fv[0], fv[1], fv[2], &mut w_map, &mut w_edges);
                continue;
            }
            if n == 4 {
                let p0 = pos[fv[0] as usize];
                let p1 = pos[fv[1] as usize];
                let p2 = pos[fv[2] as usize];
                let p3 = pos[fv[3] as usize];
                if p0.distance(p2) <= p1.distance(p3) {
                    add_tri_cot(pos, fv[0], fv[1], fv[2], &mut w_map, &mut w_edges);
                    add_tri_cot(pos, fv[0], fv[2], fv[3], &mut w_map, &mut w_edges);
                } else {
                    add_tri_cot(pos, fv[1], fv[2], fv[3], &mut w_map, &mut w_edges);
                    add_tri_cot(pos, fv[1], fv[3], fv[0], &mut w_map, &mut w_edges);
                }
                continue;
            }
            tris_scratch.clear();
            ear_clip_into(pos, fv, m.face_normal(fi), &mut pts_scratch, &mut idx_scratch, &mut tris_scratch);
            for &c in &tris_scratch {
                add_tri_cot(pos, fv[c[0] as usize], fv[c[1] as usize], fv[c[2] as usize], &mut w_map, &mut w_edges);
            }
        }
        for e in &m.loose_edges {
            let (lo, hi) = if e[0] < e[1] { (e[0], e[1]) } else { (e[1], e[0]) };
            w_map.get_or_insert_with(pack_directed(lo, hi), || {
                let next = w_edges.len() as u32;
                w_edges.push((lo, hi, 1.0));
                next
            });
        }
        // Build CSR adjacency with pre-normalized weights.
        deg.fill(0);
        for &(a, b, _) in &w_edges {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
        nbr_start[0] = 0;
        for i in 0..nv {
            nbr_start[i + 1] = nbr_start[i] + deg[i];
            nbr_fill[i] = nbr_start[i];
        }
        nbr_data.resize(nbr_start[nv], (0, 0.0));
        for &(a, b, x) in &w_edges {
            let sa = nbr_fill[a as usize];
            nbr_data[sa] = (b, x);
            nbr_fill[a as usize] = sa + 1;
            let sb = nbr_fill[b as usize];
            nbr_data[sb] = (a, x);
            nbr_fill[b as usize] = sb + 1;
        }
        // Pre-normalize neighbor weights once outside the 40 Gauss-Seidel sweeps.
        let mut active = vec![false; nv];
        for v in 0..nv {
            let s = nbr_start[v];
            let e = nbr_start[v + 1];
            if s == e {
                continue;
            }
            let mut tw = 0.0f32;
            for &(_, x) in &nbr_data[s..e] {
                tw += x;
            }
            if tw > 0.0 {
                let inv_tw = 1.0 / tw;
                for item in &mut nbr_data[s..e] {
                    item.1 *= inv_tw;
                }
                active[v] = true;
            }
        }
        let inv_1_lam = 1.0 / (1.0 + lambda);
        let inv_1_lam_b = 1.0 / (1.0 + lambda_border);
        let x0 = m.positions.clone();
        let pos_mut = &mut m.positions;
        for _ in 0..40 {
            for &v in &sel {
                let vi = v as usize;
                if !active[vi] {
                    continue;
                }
                let nb = &nbr_data[nbr_start[vi]..nbr_start[vi + 1]];
                let mut avg = Vec3::ZERO;
                for &(u, wn) in nb {
                    avg += pos_mut[u as usize] * wn;
                }
                let (lam, inv_d) = if is_boundary[vi] { (lambda_border, inv_1_lam_b) } else { (lambda, inv_1_lam) };
                pos_mut[vi] = (x0[vi] + avg * lam) * inv_d;
            }
        }
    }
    if preserve_volume {
        let v1 = m.volume();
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
