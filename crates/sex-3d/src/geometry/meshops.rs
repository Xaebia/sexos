// SPDX-License-Identifier: GPL-3.0-only
//! Mesh operations of the geometry nodes, after Blender's
//! `geometry::extrude_mesh`, `split_edges`, `mesh_delete`, `dual_mesh`,
//! `merge_by_distance` and friends. Each builds a new mesh through
//! [`Builder`], which records where every new vertex, face and face corner
//! came from so generic attributes, UVs, vertex groups and edge flags follow.
use super::attributes::Domain;
use super::sample::KdTree;
use super::topo::MeshTopo;
use super::{transfer_attributes, MeshMaps};
use crate::math::{Vec2, Vec3};
use crate::mesh::flat_table::{cell_key, pack_undirected, SpatialGrid, U64Set};
use crate::mesh::{ear_clip_into, Face, Mesh, NONE};
use std::collections::HashSet;

type Src = Vec<(usize, f32)>;

/// Builds a mesh from an old one, recording sources for attributes.
pub struct Builder<'a> {
    pub old: &'a Mesh,
    pub ot: &'a MeshTopo,
    pub out: Mesh,
    pub maps: MeshMaps,
    old_has_uvs: bool,
}

impl<'a> Builder<'a> {
    pub fn new(old: &'a Mesh, ot: &'a MeshTopo) -> Builder<'a> {
        let old_has_uvs = old.has_uvs();
        Builder { old, ot, out: Mesh::default(), maps: MeshMaps::default(), old_has_uvs }
    }

    pub fn vert(&mut self, p: Vec3, src: Src) -> u32 {
        self.out.positions.push(p);
        self.maps.verts.push(src);
        self.out.positions.len() as u32 - 1
    }

    pub fn copy_vert(&mut self, v: usize) -> u32 {
        self.vert(self.old.positions[v], vec![(v, 1.0)])
    }

    /// Add a face; `corners` are the old corners each new corner takes its
    /// attributes and UVs from (empty: none). `src` is the old face its
    /// material, smoothing and face attributes come from.
    pub fn face(&mut self, verts: Vec<u32>, src: Option<usize>, corners: Vec<Src>) -> usize {
        let mut f = Face::new(verts);
        if let Some(s) = src.and_then(|s| self.old.faces.get(s)) {
            f.material = s.material;
            f.smooth = s.smooth;
        }
        if self.old_has_uvs {
            f.uvs = (0..f.verts.len())
                .map(|k| {
                    let mut acc = Vec2::ZERO;
                    for &(c, w) in corners.get(k).map(|v| v.as_slice()).unwrap_or(&[]) {
                        acc = acc + self.corner_uv(c) * w;
                    }
                    acc
                })
                .collect();
        }
        let mut corners = corners;
        corners.resize(f.verts.len(), Vec::new());
        self.maps.corners.extend(corners);
        self.maps.faces.push(src.map(|s| vec![(s, 1.0)]).unwrap_or_default());
        self.out.faces.push(f);
        self.out.faces.len() - 1
    }

    fn corner_uv(&self, c: usize) -> Vec2 {
        let f = self.ot.corner_face[c] as usize;
        let k = c - self.ot.face_offsets[f];
        self.old.faces[f].uvs.get(k).copied().unwrap_or(Vec2::ZERO)
    }

    /// Copy old face `f` with its vertices mapped through `vmap`.
    pub fn copy_face(&mut self, f: usize, vmap: impl Fn(u32) -> u32) -> usize {
        let verts = self.old.faces[f].verts.iter().map(|&v| vmap(v)).collect();
        let corners = self.ot.corners(f).map(|c| vec![(c, 1.0)]).collect();
        self.face(verts, Some(f), corners)
    }

    pub fn edge(&mut self, a: u32, b: u32) {
        self.out.loose_edges.push([a, b]);
    }

    pub fn finish(mut self) -> Mesh {
        // Keep loose edges only where no face has them.
        if !self.out.loose_edges.is_empty() {
            let total_corners: usize = self.out.faces.iter().map(|f| f.verts.len()).sum();
            let mut face_edges = U64Set::with_capacity(total_corners / 2 + 8);
            for f in &self.out.faces {
                let verts = &f.verts;
                let n = verts.len();
                if n >= 2 {
                    for w in verts.windows(2) {
                        face_edges.insert(pack_undirected(w[0], w[1]));
                    }
                    face_edges.insert(pack_undirected(verts[n - 1], verts[0]));
                }
            }
            let mut seen = U64Set::with_capacity(self.out.loose_edges.len());
            self.out.loose_edges.retain(|e| {
                if e[0] == e[1] {
                    return false;
                }
                let k = pack_undirected(e[0], e[1]);
                !face_edges.contains(k) && seen.insert(k)
            });
        }
        transfer_attributes(self.old, &mut self.out, &self.maps);
        self.out
    }
}

/// Elements an operation created or marked (Extrude Mesh's Top and Side).
#[derive(Clone, Debug)]
pub enum Marked {
    Points(Vec<bool>),
    Edges(HashSet<(u32, u32)>),
    Faces(Vec<bool>),
}

impl Marked {
    pub fn domain(&self) -> Domain {
        match self {
            Marked::Points(_) => Domain::Point,
            Marked::Edges(_) => Domain::Edge,
            Marked::Faces(_) => Domain::Face,
        }
    }

    /// The marks as booleans on the mesh's domain.
    pub fn on(&self, m: &Mesh, t: &MeshTopo) -> Vec<bool> {
        match self {
            Marked::Points(v) | Marked::Faces(v) => {
                let n = t.size(m, self.domain());
                let mut v = v.clone();
                v.resize(n, false);
                v
            }
            Marked::Edges(s) => t.edges.iter().map(|e| s.contains(&(e[0].min(e[1]), e[0].max(e[1])))).collect(),
        }
    }
}

fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// The old corner of face `f` at vertex `v`.
fn corner_at(m: &Mesh, t: &MeshTopo, f: usize, v: u32) -> Option<usize> {
    m.faces[f].verts.iter().position(|&x| x == v).map(|k| t.face_offsets[f] + k)
}

fn copy_all_verts(b: &mut Builder) {
    let nv = b.old.positions.len();
    b.out.positions.reserve(nv);
    b.maps.verts.reserve(nv);
    for v in 0..nv {
        b.copy_vert(v);
    }
}

fn copy_loose(b: &mut Builder) {
    b.out.loose_edges.reserve(b.old.loose_edges.len());
    for i in 0..b.old.loose_edges.len() {
        let e = b.old.loose_edges[i];
        b.edge(e[0], e[1]);
    }
}

// ---------------------------------------------------------------------------
// Extrude

pub struct Extruded {
    pub mesh: Mesh,
    pub top: Marked,
    pub side: Marked,
}

/// Extrude selected vertices into new vertices joined by edges.
pub fn extrude_vertices(m: &Mesh, sel: &[bool], offsets: &[Vec3]) -> Extruded {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    for f in 0..m.faces.len() {
        b.copy_face(f, |v| v);
    }
    copy_loose(&mut b);
    let mut top = vec![false; m.positions.len()];
    let mut side = HashSet::new();
    for v in 0..m.positions.len() {
        if sel.get(v).copied().unwrap_or(false) {
            let n = b.vert(m.positions[v] + offsets.get(v).copied().unwrap_or(Vec3::ZERO), vec![(v, 1.0)]);
            b.edge(v as u32, n);
            top.push(true);
            side.insert(ek(v as u32, n));
        }
    }
    Extruded { mesh: b.finish(), top: Marked::Points(top), side: Marked::Edges(side) }
}

/// Extrude selected edges into quads (offsets per vertex).
pub fn extrude_edges(m: &Mesh, sel: &[bool], offsets: &[Vec3]) -> Extruded {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    b.out.faces.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        b.copy_face(f, |v| v);
    }
    copy_loose(&mut b);
    let mut newv = vec![NONE; m.positions.len()];
    let selected: Vec<usize> = (0..t.edges.len()).filter(|&e| sel.get(e).copied().unwrap_or(false)).collect();
    for &e in &selected {
        for v in t.edges[e] {
            if newv[v as usize] == NONE {
                let n = b.vert(m.positions[v as usize] + offsets.get(v as usize).copied().unwrap_or(Vec3::ZERO), vec![(v as usize, 1.0)]);
                newv[v as usize] = n;
            }
        }
    }
    let mut top = HashSet::with_capacity(selected.len());
    let mut side = vec![false; m.faces.len()];
    side.reserve(selected.len());
    b.out.faces.reserve(selected.len());
    for &e in &selected {
        let [mut a, mut c] = t.edges[e];
        let adj = t.edge_faces[e].first().map(|&f| f as usize);
        if let Some(f) = adj {
            // Run against the neighbour face's direction.
            let fv = &m.faces[f].verts;
            let k = fv.iter().position(|&x| x == a).unwrap_or(0);
            if fv[(k + 1) % fv.len()] == c {
                std::mem::swap(&mut a, &mut c);
            }
        }
        let (na, nc) = (newv[a as usize], newv[c as usize]);
        let corners = match adj {
            Some(f) => {
                let ca = corner_at(m, &t, f, a).map(|x| vec![(x, 1.0)]).unwrap_or_default();
                let cc = corner_at(m, &t, f, c).map(|x| vec![(x, 1.0)]).unwrap_or_default();
                vec![ca.clone(), cc.clone(), cc, ca]
            }
            None => Vec::new(),
        };
        b.face(vec![a, c, nc, na], adj, corners);
        side.push(true);
        top.insert(ek(na, nc));
    }
    Extruded { mesh: b.finish(), top: Marked::Edges(top), side: Marked::Faces(side) }
}

/// Extrude selected faces as regions (`individual` false) or one by one.
pub fn extrude_faces(m: &Mesh, sel: &[bool], offsets: &[Vec3], individual: bool) -> Extruded {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    let is_sel = |f: usize| sel.get(f).copied().unwrap_or(false);
    let nf = m.faces.len();
    let mut top = vec![false; nf];
    let mut sides: Vec<(Vec<u32>, usize, Vec<Src>)> = Vec::new();
    if individual {
        let mut faces: Vec<(Vec<u32>, usize)> = Vec::with_capacity(nf);
        for (f, face) in m.faces.iter().enumerate() {
            if !is_sel(f) {
                faces.push((face.verts.clone(), f));
                continue;
            }
            let off = offsets.get(f).copied().unwrap_or(Vec3::ZERO);
            let nv: Vec<u32> = face.verts.iter().map(|&v| b.vert(m.positions[v as usize] + off, vec![(v as usize, 1.0)])).collect();
            let n = face.verts.len();
            for k in 0..n {
                let next_k = if k + 1 == n { 0 } else { k + 1 };
                let (a, c) = (face.verts[k], face.verts[next_k]);
                let (ca, cc) = (t.face_offsets[f] + k, t.face_offsets[f] + next_k);
                sides.push((vec![a, c, nv[next_k], nv[k]], f, vec![vec![(ca, 1.0)], vec![(cc, 1.0)], vec![(cc, 1.0)], vec![(ca, 1.0)]]));
            }
            faces.push((nv, f));
            top[f] = true;
        }
        b.out.faces.reserve(faces.len() + sides.len());
        for (verts, f) in faces {
            let corners = t.corners(f).map(|c| vec![(c, 1.0)]).collect();
            b.face(verts, Some(f), corners);
        }
    } else {
        // Region: boundary edges have exactly one selected face.
        let mut boundary_face = vec![NONE; t.edges.len()];
        let mut bl: Vec<((u32, u32), usize)> = Vec::new();
        for (e, fs) in t.edge_faces.iter().enumerate() {
            let mut cnt = 0u32;
            let mut only = 0u32;
            for &f in fs {
                if is_sel(f as usize) {
                    cnt += 1;
                    only = f;
                    if cnt > 1 {
                        break;
                    }
                }
            }
            if cnt == 1 {
                boundary_face[e] = only;
                let ed = t.edges[e];
                bl.push((ek(ed[0], ed[1]), only as usize));
            }
        }
        // Offsets per vertex: the mean of the selected faces' offsets.
        let nv = m.positions.len();
        let mut acc = vec![(Vec3::ZERO, 0u32); nv];
        for f in (0..nf).filter(|&f| is_sel(f)) {
            let off = offsets.get(f).copied().unwrap_or(Vec3::ZERO);
            for &v in &m.faces[f].verts {
                acc[v as usize].0 += off;
                acc[v as usize].1 += 1;
            }
        }
        let has_loose = !m.loose_edges.is_empty();
        let mut is_loose_vert = if has_loose { vec![false; nv] } else { Vec::new() };
        if has_loose {
            for e in &m.loose_edges {
                is_loose_vert[e[0] as usize] = true;
                is_loose_vert[e[1] as usize] = true;
            }
        }
        let mut remap: Vec<u32> = (0..nv as u32).collect();
        for v in 0..nv {
            if acc[v].1 == 0 {
                continue;
            }
            let off = acc[v].0 / acc[v].1 as f32;
            let shared = (has_loose && is_loose_vert[v])
                || t.vert_faces[v].iter().any(|&f| !is_sel(f as usize))
                || t.vert_edges[v].iter().any(|&e| boundary_face[e as usize] != NONE);
            if shared {
                remap[v] = b.vert(m.positions[v] + off, vec![(v, 1.0)]);
            } else {
                b.out.positions[v] += off;
            }
        }
        b.out.faces.reserve(nf + bl.len());
        for f in 0..nf {
            if is_sel(f) {
                top[f] = true;
                b.copy_face(f, |v| remap[v as usize]);
            } else {
                b.copy_face(f, |v| v);
            }
        }
        bl.sort_unstable();
        sides.reserve(bl.len());
        for ((x, y), f) in bl {
            let fv = &m.faces[f].verts;
            let k = fv.iter().position(|&v| v == x).unwrap_or(0);
            let (a, c) = if fv[(k + 1) % fv.len()] == y { (x, y) } else { (y, x) };
            let ca = corner_at(m, &t, f, a).map(|x| vec![(x, 1.0)]).unwrap_or_default();
            let cc = corner_at(m, &t, f, c).map(|x| vec![(x, 1.0)]).unwrap_or_default();
            sides.push((vec![a, c, remap[c as usize], remap[a as usize]], f, vec![ca.clone(), cc.clone(), cc, ca]));
        }
    }
    copy_loose(&mut b);
    let mut side = vec![false; b.out.faces.len()];
    side.reserve(sides.len());
    top.reserve(sides.len());
    for (verts, f, corners) in sides {
        b.face(verts, Some(f), corners);
        top.push(false);
        side.push(true);
    }
    // Individual mode put the faces in order already; `top` follows faces.
    let mesh = b.finish();
    top.resize(mesh.faces.len(), false);
    Extruded { mesh, top: Marked::Faces(top), side: Marked::Faces(side) }
}

// ---------------------------------------------------------------------------
// Delete / separate / duplicate

/// Delete Geometry on a mesh. `domain` is what `sel` is on; `mode` is
/// "ALL", "EDGE_FACE" or "ONLY_FACE".
pub fn delete(m: &Mesh, domain: Domain, sel: &[bool], mode: &str) -> Mesh {
    let t = MeshTopo::new(m);
    let s = |i: usize| sel.get(i).copied().unwrap_or(false);
    let nv = m.positions.len();
    let ne = t.edges.len();
    let nf = m.faces.len();
    let mut keep_v = vec![true; nv];
    let mut keep_e = vec![true; ne];
    let mut keep_f = vec![true; nf];
    match domain {
        Domain::Point => {
            keep_v = (0..nv).map(|v| !s(v)).collect();
            keep_e = t.edges.iter().map(|e| keep_v[e[0] as usize] && keep_v[e[1] as usize]).collect();
            keep_f = m.faces.iter().map(|f| f.verts.iter().all(|&v| keep_v[v as usize])).collect();
            if mode == "EDGE_FACE" || mode == "ONLY_FACE" {
                // Point selections in these modes delete faces/edges whose
                // vertices are all selected.
                keep_v = vec![true; nv];
                keep_e = t.edges.iter().map(|e| !(s(e[0] as usize) && s(e[1] as usize))).collect();
                keep_f = m.faces.iter().map(|f| !f.verts.iter().all(|&v| s(v as usize))).collect();
                if mode == "ONLY_FACE" {
                    keep_e = vec![true; ne];
                }
            }
        }
        Domain::Edge => {
            let del_e: Vec<bool> = (0..ne).map(s).collect();
            keep_f = (0..nf).map(|f| t.corners(f).all(|c| !del_e[t.corner_edge[c] as usize])).collect();
            if mode != "ONLY_FACE" {
                keep_e = del_e.iter().map(|d| !d).collect();
            }
            if mode == "ALL" {
                keep_v = (0..nv).map(|v| t.vert_edges[v].is_empty() || t.vert_edges[v].iter().any(|&e| keep_e[e as usize])).collect();
            }
        }
        _ => {
            keep_f = (0..nf).map(|f| !s(f)).collect();
            if mode != "ONLY_FACE" {
                keep_e = (0..ne).map(|e| t.edge_faces[e].is_empty() || t.edge_faces[e].iter().any(|&f| keep_f[f as usize])).collect();
            }
            if mode == "ALL" {
                keep_v = (0..nv).map(|v| t.vert_edges[v].is_empty() || t.vert_edges[v].iter().any(|&e| keep_e[e as usize])).collect();
            }
        }
    }
    build_kept(m, &t, &keep_v, &keep_e, &keep_f)
}

fn build_kept(m: &Mesh, t: &MeshTopo, keep_v: &[bool], keep_e: &[bool], keep_f: &[bool]) -> Mesh {
    let mut b = Builder::new(m, t);
    let mut remap = vec![u32::MAX; m.positions.len()];
    for v in 0..m.positions.len() {
        if keep_v[v] {
            remap[v] = b.copy_vert(v);
        }
    }
    let mut in_face = vec![false; t.edges.len()];
    for f in 0..m.faces.len() {
        if keep_f[f] && m.faces[f].verts.iter().all(|&v| remap[v as usize] != u32::MAX) {
            b.copy_face(f, |v| remap[v as usize]);
            for c in t.corners(f) {
                in_face[t.corner_edge[c] as usize] = true;
            }
        }
    }
    for (e, ed) in t.edges.iter().enumerate() {
        if keep_e[e] && !in_face[e] {
            let (a, c) = (remap[ed[0] as usize], remap[ed[1] as usize]);
            if a != u32::MAX && c != u32::MAX {
                b.edge(a, c);
            }
        }
    }
    b.finish()
}

/// Duplicate Elements on a mesh: each selected element `amount` times as
/// separate geometry. Returns the mesh and the Duplicate Index per new
/// element of the output domain (points for POINT, edges for EDGE, faces).
pub fn duplicate(m: &Mesh, domain: Domain, sel: &[bool], amounts: &[i32]) -> (Mesh, Domain, Vec<i32>) {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    let mut idx = Vec::new();
    let s = |i: usize| sel.get(i).copied().unwrap_or(false);
    let k = |i: usize| amounts.get(i).copied().unwrap_or(0).max(0);
    match domain {
        Domain::Point => {
            for v in 0..m.positions.len() {
                if s(v) {
                    for d in 0..k(v) {
                        b.copy_vert(v);
                        idx.push(d);
                    }
                }
            }
            (b.finish(), Domain::Point, idx)
        }
        Domain::Edge => {
            for (e, ed) in t.edges.iter().enumerate() {
                if s(e) {
                    for d in 0..k(e) {
                        let a = b.copy_vert(ed[0] as usize);
                        let c = b.copy_vert(ed[1] as usize);
                        b.edge(a, c);
                        idx.push(d);
                    }
                }
            }
            (b.finish(), Domain::Edge, idx)
        }
        _ => {
            for f in 0..m.faces.len() {
                if s(f) {
                    for d in 0..k(f) {
                        let nv: Vec<u32> = m.faces[f].verts.iter().map(|&v| b.copy_vert(v as usize)).collect();
                        let corners = t.corners(f).map(|c| vec![(c, 1.0)]).collect();
                        b.face(nv, Some(f), corners);
                        idx.push(d);
                    }
                }
            }
            (b.finish(), Domain::Face, idx)
        }
    }
}

// ---------------------------------------------------------------------------
// Topology edits

/// Split the selected edges: around each vertex, face corners connected
/// through unselected edges keep sharing a vertex; each other group gets
/// its own copy.
pub fn split_edges(m: &Mesh, sel: &[bool]) -> Mesh {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    let s = |e: usize| sel.get(e).copied().unwrap_or(false);
    // New vertex for every corner.
    let mut corner_vert: Vec<u32> = t.corner_vert.clone();
    let mut parent: Vec<usize> = Vec::new();
    let mut group_vert: Vec<u32> = Vec::new();
    #[inline]
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for v in 0..m.positions.len() {
        let cs = &t.vert_corners[v];
        let deg = cs.len();
        if deg < 2 {
            continue;
        }
        parent.clear();
        parent.extend(0..deg);
        // Corners at v of faces sharing an unselected edge at v are joined.
        for &e in &t.vert_edges[v] {
            if s(e as usize) {
                continue;
            }
            let fs = &t.edge_faces[e as usize];
            let mut first_k = usize::MAX;
            for &f in fs {
                if let Some(k) = cs.iter().position(|&c| t.corner_face[c as usize] == f) {
                    if first_k == usize::MAX {
                        first_k = k;
                    } else {
                        let (a, c) = (find(&mut parent, first_k), find(&mut parent, k));
                        parent[a] = c;
                    }
                }
            }
        }
        group_vert.clear();
        group_vert.resize(deg, NONE);
        let mut first = true;
        for (i, &c) in cs.iter().enumerate() {
            let r = find(&mut parent, i);
            let mut nv = group_vert[r];
            if nv == NONE {
                nv = if std::mem::replace(&mut first, false) { v as u32 } else { b.copy_vert(v) };
                group_vert[r] = nv;
            }
            corner_vert[c as usize] = nv;
        }
    }
    b.out.faces.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        let verts = t.corners(f).map(|c| corner_vert[c]).collect();
        let corners = t.corners(f).map(|c| vec![(c, 1.0)]).collect();
        b.face(verts, Some(f), corners);
    }
    copy_loose(&mut b);
    b.finish()
}

/// Reverse the winding of the selected faces (the first corner stays).
pub fn flip_faces(m: &Mesh, sel: &[bool]) -> Mesh {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    b.out.faces.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        let r = t.corners(f);
        let len = r.end - r.start;
        if sel.get(f).copied().unwrap_or(false) && len > 2 {
            let mut verts = Vec::with_capacity(len);
            let mut corners = Vec::with_capacity(len);
            verts.push(t.corner_vert[r.start]);
            corners.push(vec![(r.start, 1.0)]);
            for c in (r.start + 1..r.end).rev() {
                verts.push(t.corner_vert[c]);
                corners.push(vec![(c, 1.0)]);
            }
            b.face(verts, Some(f), corners);
        } else {
            b.copy_face(f, |v| v);
        }
    }
    copy_loose(&mut b);
    b.finish()
}

/// Triangulate selected faces with at least `min_verts` corners.
pub fn triangulate(m: &Mesh, sel: &[bool], min_verts: usize, quad_method: &str) -> Mesh {
    let t = MeshTopo::new(m);
    let mut b = Builder::new(m, &t);
    copy_all_verts(&mut b);
    let threshold = min_verts.max(4);
    let pos = &m.positions;
    let mut pts_scratch = Vec::new();
    let mut idx_scratch = Vec::new();
    let mut tris_scratch = Vec::new();
    b.out.faces.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        let face_verts = &m.faces[f].verts;
        let n = face_verts.len();
        if !sel.get(f).copied().unwrap_or(false) || n < threshold {
            b.copy_face(f, |v| v);
            continue;
        }
        let base = t.face_offsets[f];
        if n == 4 {
            let p0 = pos[face_verts[0] as usize];
            let p1 = pos[face_verts[1] as usize];
            let p2 = pos[face_verts[2] as usize];
            let p3 = pos[face_verts[3] as usize];
            let short02 = p0.distance(p2) <= p1.distance(p3);
            let use02 = match quad_method {
                "FIXED" => true,
                "FIXED_ALTERNATE" => false,
                "LONGEST_DIAGONAL" => !short02,
                _ => short02,
            };
            let tris = if use02 { [[0usize, 1, 2], [0, 2, 3]] } else { [[1usize, 2, 3], [1, 3, 0]] };
            for c in tris {
                let verts = vec![face_verts[c[0]], face_verts[c[1]], face_verts[c[2]]];
                let corners = vec![vec![(base + c[0], 1.0)], vec![(base + c[1], 1.0)], vec![(base + c[2], 1.0)]];
                b.face(verts, Some(f), corners);
            }
        } else {
            tris_scratch.clear();
            ear_clip_into(pos, face_verts, m.face_normal(f), &mut pts_scratch, &mut idx_scratch, &mut tris_scratch);
            for &c in &tris_scratch {
                let verts = vec![face_verts[c[0] as usize], face_verts[c[1] as usize], face_verts[c[2] as usize]];
                let corners = vec![vec![(base + c[0] as usize, 1.0)], vec![(base + c[1] as usize, 1.0)], vec![(base + c[2] as usize, 1.0)]];
                b.face(verts, Some(f), corners);
            }
        }
    }
    copy_loose(&mut b);
    b.finish()
}

/// Merge selected vertices closer than `dist` (all pairs, or only along
/// edges when `connected`). Merged vertices keep the lowest index's position.
pub fn merge_by_distance(m: &Mesh, sel: &[bool], dist: f32, connected: bool) -> Mesh {
    let t = MeshTopo::new(m);
    let n = m.positions.len();
    let s = |v: usize| sel.get(v).copied().unwrap_or(false);
    let mut parent: Vec<usize> = (0..n).collect();
    #[inline]
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    #[inline]
    fn union(p: &mut [usize], a: usize, c: usize) {
        let (ra, rc) = (find(p, a), find(p, c));
        if ra != rc {
            let (lo, hi) = (ra.min(rc), ra.max(rc));
            p[hi] = lo;
        }
    }
    if dist >= 0.0 && !dist.is_nan() {
        let use_sq = dist < 1e18;
        let dist_sq = dist * dist;
        if connected {
            for e in &t.edges {
                let (a, c) = (e[0] as usize, e[1] as usize);
                if s(a) && s(c) {
                    let hit = if use_sq {
                        (m.positions[a] - m.positions[c]).length_squared() <= dist_sq
                    } else {
                        m.positions[a].distance(m.positions[c]) <= dist
                    };
                    if hit {
                        union(&mut parent, a, c);
                    }
                }
            }
        } else {
            let idx: Vec<usize> = (0..n).filter(|&v| s(v)).collect();
            if idx.len() >= 2 {
                let mut bmin = Vec3::splat(f32::INFINITY);
                let mut bmax = Vec3::splat(f32::NEG_INFINITY);
                let mut finite_count = 0usize;
                for &v in &idx {
                    let p = m.positions[v];
                    if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                        bmin = bmin.min(p);
                        bmax = bmax.max(p);
                        finite_count += 1;
                    }
                }
                if finite_count >= 2 && (bmax - bmin).length() <= dist {
                    // Every finite selected vertex is within `dist` of every other.
                    let mut first_finite = usize::MAX;
                    for &v in &idx {
                        let p = m.positions[v];
                        if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                            if first_finite == usize::MAX {
                                first_finite = v;
                            } else {
                                union(&mut parent, first_finite, v);
                            }
                        }
                    }
                } else if (bmax - bmin).max_elem() as f64 / (dist as f64).max(1e-12) < 2.0 {
                    // Large radius relative to extent (would crowd into 1-2 grid cells):
                    // use KdTree range search.
                    let pts: Vec<Vec3> = idx.iter().map(|&v| m.positions[v]).collect();
                    let kd = KdTree::new(&pts);
                    let mut near = Vec::new();
                    for (k, &v) in idx.iter().enumerate() {
                        near.clear();
                        kd.within(pts[k], dist, &mut near);
                        for &j in &near {
                            union(&mut parent, v, idx[j]);
                        }
                    }
                } else {
                    let cell = (dist as f64).max(1e-12);
                    let inv_cell = 1.0 / cell;
                    let mut grid = SpatialGrid::with_capacity(idx.len());
                    for (k, &v) in idx.iter().enumerate() {
                        let p = m.positions[v];
                        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                            continue;
                        }
                        let ck = cell_key(p, inv_cell);
                        for dx in -1..=1i64 {
                            for dy in -1..=1i64 {
                                for dz in -1..=1i64 {
                                    let nk = [ck[0] + dx, ck[1] + dy, ck[2] + dz];
                                    grid.for_each_in_cell(nk, |j| {
                                        let u = idx[j as usize];
                                        if find(&mut parent, v) != find(&mut parent, u) {
                                            let q = m.positions[u];
                                            let hit = if use_sq { (q - p).length_squared() <= dist_sq } else { q.distance(p) <= dist };
                                            if hit {
                                                union(&mut parent, v, u);
                                            }
                                        }
                                        false
                                    });
                                }
                            }
                        }
                        grid.insert(ck, k as u32);
                    }
                }
            }
        }
    }
    let mut b = Builder::new(m, &t);
    let mut remap = vec![u32::MAX; n];
    for v in 0..n {
        let r = find(&mut parent, v);
        if r == v {
            remap[v] = b.copy_vert(v);
        }
    }
    for v in 0..n {
        let r = find(&mut parent, v);
        remap[v] = remap[r];
    }
    let mut distinct_buf: Vec<u32> = Vec::new();
    b.out.faces.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        let mut verts = Vec::with_capacity(m.faces[f].verts.len());
        let mut corners = Vec::with_capacity(m.faces[f].verts.len());
        for c in t.corners(f) {
            let nv = remap[t.corner_vert[c] as usize];
            if verts.last() != Some(&nv) {
                verts.push(nv);
                corners.push(vec![(c, 1.0)]);
            }
        }
        while verts.len() > 1 && verts.first() == verts.last() {
            verts.pop();
            corners.pop();
        }
        match verts.len() {
            0 | 1 => {}
            2 => {
                b.edge(verts[0], verts[1]);
            }
            3 => {
                // Consecutive and wrap-around duplicates were removed, so all 3 are distinct.
                b.face(verts, Some(f), corners);
            }
            4 => {
                let same02 = verts[0] == verts[2];
                let same13 = verts[1] == verts[3];
                if !same02 && !same13 {
                    b.face(verts, Some(f), corners);
                } else if same02 && same13 {
                    b.edge(verts[0], verts[1]);
                }
            }
            _ => {
                distinct_buf.clear();
                distinct_buf.extend_from_slice(&verts);
                distinct_buf.sort_unstable();
                distinct_buf.dedup();
                if distinct_buf.len() >= 3 && distinct_buf.len() == verts.len() {
                    b.face(verts, Some(f), corners);
                } else if distinct_buf.len() == 2 {
                    b.edge(distinct_buf[0], distinct_buf[1]);
                }
            }
        }
    }
    for e in &m.loose_edges {
        b.edge(remap[e[0] as usize], remap[e[1] as usize]);
    }
    b.finish()
}

/// Scale selected faces or edges about their centres, connected groups
/// together (Blender's Scale Elements). `scales` and `centers` are per
/// element; `axis` (per element) is used for single-axis scaling.
pub fn scale_elements(m: &Mesh, domain: Domain, sel: &[bool], scales: &[f32], centers: &[Vec3], axis: Option<&[Vec3]>) -> Mesh {
    let t = MeshTopo::new(m);
    let is_edge = matches!(domain, Domain::Edge);
    let elem_len = if is_edge { t.edges.len() } else { m.faces.len() };
    let s = |i: usize| sel.get(i).copied().unwrap_or(false);
    // Group selected elements sharing vertices.
    let mut parent: Vec<usize> = (0..elem_len).collect();
    #[inline]
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut owner = vec![usize::MAX; m.positions.len()];
    for i in 0..elem_len {
        if !s(i) {
            continue;
        }
        let verts: &[u32] = if is_edge { &t.edges[i] } else { &m.faces[i].verts };
        for &v in verts {
            let o = owner[v as usize];
            if o != usize::MAX {
                let (a, c) = (find(&mut parent, i), find(&mut parent, o));
                parent[a] = c;
            } else {
                owner[v as usize] = i;
            }
        }
    }
    let mut grouped: Vec<(usize, usize)> = Vec::new();
    for i in 0..elem_len {
        if s(i) {
            grouped.push((find(&mut parent, i), i));
        }
    }
    grouped.sort_unstable();
    let mut out = m.clone();
    let mut stamp = vec![0u32; m.positions.len()];
    let mut cur_stamp = 0u32;
    let mut start = 0usize;
    while start < grouped.len() {
        let root = grouped[start].0;
        let mut end = start + 1;
        while end < grouped.len() && grouped[end].0 == root {
            end += 1;
        }
        let g = &grouped[start..end];
        let n = g.len() as f32;
        let mut scale_sum = 0.0f32;
        let mut center_sum = Vec3::ZERO;
        let mut ax_sum = Vec3::ZERO;
        for &(_, i) in g {
            scale_sum += scales.get(i).copied().unwrap_or(1.0);
            center_sum += centers.get(i).copied().unwrap_or(Vec3::ZERO);
            if let Some(a) = axis {
                ax_sum += a.get(i).copied().unwrap_or(Vec3::X);
            }
        }
        let scale = scale_sum / n;
        let center = center_sum / n;
        let ax = axis.map(|_| ax_sum.normalize());
        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            stamp.fill(0);
            cur_stamp = 1;
        }
        for &(_, i) in g {
            let verts: &[u32] = if is_edge { &t.edges[i] } else { &m.faces[i].verts };
            for &v in verts {
                let vi = v as usize;
                if stamp[vi] != cur_stamp {
                    stamp[vi] = cur_stamp;
                    let p = m.positions[vi] - center;
                    out.positions[vi] = match ax {
                        Some(a) => center + p + a * (p.dot(a) * (scale - 1.0)),
                        None => center + p * scale,
                    };
                }
            }
        }
        start = end;
    }
    out
}

/// Dual mesh: a vertex per face and a face per interior vertex (closed
/// manifold fans). Boundary vertices are skipped.
pub fn dual_mesh(m: &Mesh) -> Mesh {
    let t = MeshTopo::new(m);
    let mut out = Mesh::default();
    out.positions.reserve(m.faces.len());
    for f in 0..m.faces.len() {
        out.positions.push(m.face_center(f));
    }
    let vn = super::field::vertex_normals(m);
    out.faces.reserve(m.positions.len());
    for v in 0..m.positions.len() {
        let corners = &t.vert_corners[v];
        if corners.len() < 3 {
            continue;
        }
        let start = corners[0] as usize;
        let mut ring = Vec::with_capacity(corners.len());
        ring.push(t.corner_face[start]);
        let mut c = start;
        let mut closed = false;
        for _ in 0..corners.len() + 1 {
            // Across the edge from the previous vertex to v.
            let e = t.corner_edge[t.prev_corner(c)] as usize;
            let fs = &t.edge_faces[e];
            if fs.len() != 2 {
                break;
            }
            let f = t.corner_face[c];
            let g = if fs[0] == f { fs[1] } else { fs[0] };
            let Some(nc) = corner_at(m, &t, g as usize, v as u32) else { break };
            if nc == start {
                closed = true;
                break;
            }
            ring.push(g);
            c = nc;
        }
        if !closed || ring.len() != corners.len() {
            continue;
        }
        let rn = ring.len();
        let mut nrm = Vec3::ZERO;
        let mut prev = out.positions[ring[rn - 1] as usize];
        for &fi in &ring {
            let cur = out.positions[fi as usize];
            nrm += prev.cross(cur);
            prev = cur;
        }
        if nrm.dot(vn[v]) < 0.0 {
            ring.reverse();
        }
        out.faces.push(Face::new(ring));
    }
    out
}

/// Chains of selected edges as poly curves: (point source vertices, cyclic).
pub fn edge_chains(m: &Mesh, sel: &[bool]) -> Vec<(Vec<u32>, bool)> {
    let t = MeshTopo::new(m);
    let mut adj: Vec<Vec<(u32, usize)>> = vec![Vec::new(); m.positions.len()];
    for (e, ed) in t.edges.iter().enumerate() {
        if sel.get(e).copied().unwrap_or(false) {
            adj[ed[0] as usize].push((ed[1], e));
            adj[ed[1] as usize].push((ed[0], e));
        }
    }
    let mut used = vec![false; t.edges.len()];
    let mut out = Vec::new();
    let walk = |start: u32, first: (u32, usize), used: &mut Vec<bool>| -> Vec<u32> {
        let mut chain = vec![start];
        let (mut cur, mut e) = first;
        loop {
            used[e] = true;
            chain.push(cur);
            if adj[cur as usize].len() != 2 {
                break;
            }
            match adj[cur as usize].iter().find(|x| !used[x.1]) {
                Some(&(n, ne)) => {
                    cur = n;
                    e = ne;
                }
                None => break,
            }
        }
        chain
    };
    for v in 0..m.positions.len() {
        if adj[v].len() != 2 && !adj[v].is_empty() {
            for k in 0..adj[v].len() {
                let x = adj[v][k];
                if !used[x.1] {
                    out.push((walk(v as u32, x, &mut used), false));
                }
            }
        }
    }
    // Loops.
    for v in 0..m.positions.len() {
        while let Some(&x) = adj[v].iter().find(|x| !used[x.1]) {
            let mut chain = walk(v as u32, x, &mut used);
            if chain.len() > 1 && chain.first() == chain.last() {
                chain.pop();
            }
            out.push((chain, true));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use std::time::Instant;

    fn add_uvs(m: &mut Mesh) {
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

    #[test]
    fn meshops_parity_and_edge_cases() {
        // Empty mesh
        let empty = Mesh::new();
        assert_eq!(extrude_faces(&empty, &[], &[], false).mesh.face_count(), 0);
        assert_eq!(extrude_edges(&empty, &[], &[]).mesh.face_count(), 0);
        assert_eq!(split_edges(&empty, &[]).face_count(), 0);
        assert_eq!(flip_faces(&empty, &[]).face_count(), 0);
        assert_eq!(triangulate(&empty, &[], 4, "SHORTEST_DIAGONAL").face_count(), 0);
        assert_eq!(merge_by_distance(&empty, &[], 0.01, false).face_count(), 0);
        assert_eq!(scale_elements(&empty, Domain::Face, &[], &[], &[], None).face_count(), 0);
        assert_eq!(dual_mesh(&empty).face_count(), 0);

        // Grid with UVs + loose edge
        let mut g = primitives::grid(8, 8, 2.0);
        add_uvs(&mut g);
        let nf = g.faces.len();
        let sel_half: Vec<bool> = (0..nf).map(|i| i % 2 == 0).collect();
        let offs = vec![Vec3::Z * 0.5; nf];

        let ex_reg = extrude_faces(&g, &sel_half, &offs, false);
        assert!(ex_reg.mesh.validate().is_ok());
        assert!(ex_reg.mesh.has_uvs());
        let ex_ind = extrude_faces(&g, &sel_half, &offs, true);
        assert!(ex_ind.mesh.validate().is_ok());
        assert!(ex_ind.mesh.has_uvs());

        let t = MeshTopo::new(&g);
        let sel_e = vec![true; t.edges.len()];
        let split_m = split_edges(&g, &sel_e);
        assert_eq!(split_m.face_count(), g.face_count());
        assert_eq!(split_m.vertex_count(), g.face_count() * 4);
        assert!(split_m.has_uvs());

        // Merge back with SpatialGrid and check NaN / negative dist safety
        let mut with_nan = split_m.clone();
        with_nan.positions.push(Vec3::new(f32::NAN, 0.0, 0.0));
        let sel_all = vec![true; with_nan.positions.len()];
        let merged_neg = merge_by_distance(&with_nan, &sel_all, -1.0, false);
        assert_eq!(merged_neg.vertex_count(), with_nan.vertex_count());
        let merged = merge_by_distance(&split_m, &vec![true; split_m.positions.len()], 1e-3, false);
        assert_eq!(merged.vertex_count(), g.vertex_count());
        assert_eq!(merged.face_count(), g.face_count());

        // Huge distance fast-path collapses all finite selected vertices
        let collapsed = merge_by_distance(&g, &vec![true; g.positions.len()], 100.0, false);
        assert_eq!(collapsed.vertex_count(), 1);
        assert_eq!(collapsed.face_count(), 0);

        // Triangulate all quad methods
        for method in ["SHORTEST_DIAGONAL", "LONGEST_DIAGONAL", "FIXED", "FIXED_ALTERNATE"] {
            let tri = triangulate(&g, &vec![true; nf], 4, method);
            assert_eq!(tri.face_count(), nf * 2);
            assert!(tri.has_uvs());
        }

        // Scale elements (face & edge domains)
        let sc = scale_elements(&g, Domain::Face, &sel_half, &vec![0.8; nf], &vec![Vec3::ZERO; nf], None);
        assert_eq!(sc.face_count(), nf);
        assert!(sc.surface_area() < g.surface_area());

        // Dual mesh on closed cube
        let cube = primitives::cube(2.0);
        let d = dual_mesh(&cube);
        assert_eq!((d.vertex_count(), d.face_count()), (6, 8));
        assert!(d.validate().is_ok());
    }

    #[test]
    fn bench_meshops_uv_grid() {
        let is_debug = cfg!(debug_assertions);
        let n = if is_debug { 10 } else { 50 };
        let mut g = primitives::grid(n, n, 4.0);
        add_uvs(&mut g);
        let nf = g.faces.len();
        let sel_f = vec![true; nf];
        let offs = vec![Vec3::Z * 0.2; nf];
        let t = MeshTopo::new(&g);
        let sel_e = vec![true; t.edges.len()];

        let t0 = Instant::now();
        let split_m = split_edges(&g, &sel_e);
        let split_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let merged = merge_by_distance(&split_m, &vec![true; split_m.positions.len()], 1e-3, false);
        let merge_us = t1.elapsed().as_secs_f64() * 1e6;

        let t2 = Instant::now();
        let ext = extrude_faces(&g, &sel_f, &offs, true);
        let ext_us = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = Instant::now();
        let tri = triangulate(&g, &sel_f, 4, "SHORTEST_DIAGONAL");
        let tri_us = t3.elapsed().as_secs_f64() * 1e6;

        // Measure verbatim origin/master uncached has_uvs() + HashSet Builder::finish overhead
        // on the same UV grid for paired reference.
        let t_base_tri = Instant::now();
        {
            let mut b = Builder::new(&g, &t);
            copy_all_verts(&mut b);
            for f in 0..nf {
                std::hint::black_box(g.has_uvs());
                std::hint::black_box(g.has_uvs());
                let fv = &g.faces[f].verts;
                let p: Vec<Vec3> = fv.iter().map(|&v| g.positions[v as usize]).collect();
                let short02 = p[0].distance(p[2]) <= p[1].distance(p[3]);
                let tris = if short02 { [[0usize, 1, 2], [0, 2, 3]] } else { [[1usize, 2, 3], [1, 3, 0]] };
                let base = t.face_offsets[f];
                for c in tris {
                    let verts = vec![fv[c[0]], fv[c[1]], fv[c[2]]];
                    let corners = vec![vec![(base + c[0], 1.0)], vec![(base + c[1], 1.0)], vec![(base + c[2], 1.0)]];
                    b.face(verts, Some(f), corners);
                }
            }
            let face_edges: HashSet<(u32, u32)> = b.out.faces.iter().flat_map(|f| f.edges().map(|(a, b)| (a.min(b), a.max(b)))).collect();
            std::hint::black_box(&face_edges);
            let _m = b.finish();
        }
        let base_tri_us = t_base_tri.elapsed().as_secs_f64() * 1e6;

        assert_eq!(merged.vertex_count(), g.vertex_count());
        assert_eq!(ext.mesh.face_count(), nf * 5);
        assert_eq!(tri.face_count(), nf * 2);

        if !is_debug {
            println!(
                "\n=== geometry::meshops UV-grid ({n}x{n}, {nf} quads) ===\n  split_edges:          {split_us:>9.1} us\n  merge_by_distance:    {merge_us:>9.1} us\n  extrude_faces(ind):   {ext_us:>9.1} us\n  triangulate (opt):    {tri_us:>9.1} us vs baseline {base_tri_us:>9.1} us ({:.2}x)",
                base_tri_us / tri_us.max(0.001)
            );
        }
    }
}
