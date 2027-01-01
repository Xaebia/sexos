// SPDX-License-Identifier: GPL-3.0-only
//! 3D-printing preparation, physical scaling, manifold validation/repair, and
//! seam-preserving QEM decimation.
//!
//! Units follow the 3D-printing convention where `1.0` mesh unit equals `1 mm`
//! (matching binary/ASCII STL slicers), so `1 cm³ = 1,000 mm³` and
//! `1 cm² = 100 mm²`.
use crate::math::{Mat4, Quat, Vec2, Vec3};
use crate::mesh::{edge_key, AttrDomain, Face, Mesh};
use crate::ops::{
    self, face_area_normal_center, face_normal_area_center, pack_undir, sort_small_verts,
    unpack_edge, EdgeIncidence, FlatU64Map, FlatU64Set, EDGE_OVERFLOW, EDGE_SINGLE, EMPTY_KEY,
};
use crate::ops2::convex_hull_triangles;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Physical bounding box extents in millimetres (Z-up: X width, Y depth, Z height).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundsMm {
    pub width: f32,
    pub depth: f32,
    pub height: f32,
}

impl BoundsMm {
    pub fn is_empty(&self) -> bool {
        self.width <= 0.0 && self.depth <= 0.0 && self.height <= 0.0
    }
}

/// Summary of 3D-printing metrics for resin/filament estimation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrintMetrics {
    pub bounds_mm: BoundsMm,
    pub volume_cm3: f32,
    pub surface_area_cm2: f32,
    pub triangle_count: usize,
    /// Estimated photopolymer resin mass in grams (density ~1.12 g/cm³).
    pub est_resin_g: f32,
    /// Estimated solid-wall PLA filament mass in grams (density ~1.24 g/cm³).
    pub est_filament_g: f32,
}

/// Watertight and 2-manifold diagnostic report for a [`Mesh`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManifoldReport {
    pub vertex_count: usize,
    pub face_count: usize,
    pub triangle_count: usize,
    pub edge_count: usize,
    /// Undirected edges incident to only 1 face.
    pub boundary_edges: usize,
    /// Undirected edges shared by more than 2 faces.
    pub non_manifold_edges: usize,
    /// Shared 2-face edges where adjacent faces traverse the edge in the same
    /// direction (flipped winding between neighbours).
    pub inconsistent_winding_edges: usize,
    /// Vertices with multiple disconnected face fans (pinch vertices).
    pub non_manifold_vertices: usize,
    /// Faces with invalid vertex counts, repeated vertices, or near-zero area.
    pub degenerate_faces: usize,
    /// True when every connected face shell has consistent outward winding.
    pub outward_winding: bool,
    /// True when the mesh is 2-manifold (allows open boundaries).
    pub is_manifold: bool,
    /// True when closed, 2-manifold, free of degenerate faces, and wound outward.
    pub is_watertight: bool,
}

// ---------------------------------------------------------------------------
// Zero-allocation triangle streaming & ear-clipping helpers

#[inline]
fn is_finite_v3(p: Vec3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// Ear-clip a single n-gon (`n > 4`) projected onto its plane, reusing scratch
/// buffers to avoid per-face allocations. Matches `Mesh::triangulate` exactly.
fn ear_clip_scratch(
    positions: &[Vec3],
    verts: &[u32],
    normal: Vec3,
    pts: &mut Vec<Vec2>,
    idx: &mut Vec<u16>,
    mut emit: impl FnMut([u16; 3]),
) {
    let n = verts.len();
    let u = normal.any_orthonormal();
    let v = normal.cross(u);
    pts.clear();
    for &vi in verts {
        let p = positions[vi as usize];
        pts.push(Vec2::new(p.dot(u), p.dot(v)));
    }
    #[inline]
    fn cross2(a: Vec2, b: Vec2, c: Vec2) -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }
    idx.clear();
    idx.extend(0..n as u16);
    let mut guard = 0;
    let limit = n * n;
    while idx.len() > 3 && guard < limit {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let (ia, ib, ic) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (a, b, c) = (pts[ia as usize], pts[ib as usize], pts[ic as usize]);
            if cross2(a, b, c) <= 1e-12 {
                continue;
            }
            let mut inside = false;
            for &j in idx.iter() {
                if j == ia || j == ib || j == ic {
                    continue;
                }
                let p = pts[j as usize];
                if cross2(a, b, p) > 0.0 && cross2(b, c, p) > 0.0 && cross2(c, a, p) > 0.0 {
                    inside = true;
                    break;
                }
            }
            if !inside {
                emit([ia, ib, ic]);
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
        emit([idx[0], idx[i], idx[i + 1]]);
    }
}

/// Stream every triangle of `mesh` as `(face_idx, [v0, v1, v2], [c0, c1, c2])`
/// with zero heap allocation for triangles and quads.
fn for_each_mesh_tri(mesh: &Mesh, mut emit: impl FnMut(u32, [u32; 3], [u16; 3])) {
    let nv = mesh.positions.len();
    let mut pts_buf: Vec<Vec2> = Vec::new();
    let mut idx_buf: Vec<u16> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            continue;
        }
        if n == 3 {
            let (v0, v1, v2) = (f.verts[0], f.verts[1], f.verts[2]);
            if (v0 as usize) < nv && (v1 as usize) < nv && (v2 as usize) < nv {
                emit(fi as u32, [v0, v1, v2], [0, 1, 2]);
            }
            continue;
        }
        if n == 4 {
            let (v0, v1, v2, v3) = (f.verts[0], f.verts[1], f.verts[2], f.verts[3]);
            if (v0 as usize) >= nv || (v1 as usize) >= nv || (v2 as usize) >= nv || (v3 as usize) >= nv {
                continue;
            }
            let (p0, p1, p2, p3) = (
                mesh.positions[v0 as usize],
                mesh.positions[v1 as usize],
                mesh.positions[v2 as usize],
                mesh.positions[v3 as usize],
            );
            if (p0 - p2).length_squared() <= (p1 - p3).length_squared() {
                emit(fi as u32, [v0, v1, v2], [0, 1, 2]);
                emit(fi as u32, [v0, v2, v3], [0, 2, 3]);
            } else {
                emit(fi as u32, [v1, v2, v3], [1, 2, 3]);
                emit(fi as u32, [v1, v3, v0], [1, 3, 0]);
            }
            continue;
        }
        if f.verts.iter().any(|&v| v as usize >= nv) {
            continue;
        }
        let normal = mesh.face_normal(fi);
        ear_clip_scratch(&mesh.positions, &f.verts, normal, &mut pts_buf, &mut idx_buf, |c| {
            emit(
                fi as u32,
                [f.verts[c[0] as usize], f.verts[c[1] as usize], f.verts[c[2] as usize]],
                c,
            );
        });
    }
}

/// Finite bounding box of `mesh` (ignoring any non-finite coordinates).
fn finite_bounds(mesh: &Mesh) -> (Vec3, Vec3, bool) {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for &p in &mesh.positions {
        if is_finite_v3(p) {
            mn = mn.min(p);
            mx = mx.max(p);
            any = true;
        }
    }
    (mn, mx, any)
}

// ---------------------------------------------------------------------------
// Real-world physical scaling (mm) & volume / surface area

/// Compute the physical bounding-box dimensions (`width`, `depth`, `height`) in mm.
pub fn mesh_bounds_mm(mesh: &Mesh) -> BoundsMm {
    let (mn, mx, any) = finite_bounds(mesh);
    if !any {
        return BoundsMm::default();
    }
    let s = mx - mn;
    BoundsMm {
        width: s.x.max(0.0),
        depth: s.y.max(0.0),
        height: s.z.max(0.0),
    }
}

/// Uniformly scale `mesh` so its Z-height equals `target_height_mm`.
/// Preserves the mesh origin (so a bed-aligned `min.z == 0.0` remains at `0.0`).
pub fn scale_to_height_mm(mesh: &mut Mesh, target_height_mm: f32) {
    if !target_height_mm.is_finite() || target_height_mm <= 0.0 {
        return;
    }
    let (mn, mx, any) = finite_bounds(mesh);
    if !any {
        return;
    }
    let h = mx.z - mn.z;
    if !h.is_finite() || h <= 1e-8 {
        return;
    }
    let s = target_height_mm / h;
    for p in &mut mesh.positions {
        *p *= s;
    }
    for k in &mut mesh.shape_keys {
        for p in &mut k.positions {
            *p *= s;
        }
    }
}

/// Signed volume in mm³ computed via signed tetrahedra around the mesh centroid
/// (minimizing floating-point cancellation for meshes far from the origin).
pub fn signed_volume_mm3(mesh: &Mesh) -> f32 {
    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return 0.0;
    }
    let (mn, mx, any) = finite_bounds(mesh);
    let origin = if any {
        let c = (mn + mx) * 0.5;
        [c.x as f64, c.y as f64, c.z as f64]
    } else {
        [0.0f64; 3]
    };
    let mut vol6 = 0.0f64;
    for_each_mesh_tri(mesh, |_, tv, _| {
        let (pa, pb, pc) = (
            mesh.positions[tv[0] as usize],
            mesh.positions[tv[1] as usize],
            mesh.positions[tv[2] as usize],
        );
        if !(is_finite_v3(pa) && is_finite_v3(pb) && is_finite_v3(pc)) {
            return;
        }
        let a = [pa.x as f64 - origin[0], pa.y as f64 - origin[1], pa.z as f64 - origin[2]];
        let b = [pb.x as f64 - origin[0], pb.y as f64 - origin[1], pb.z as f64 - origin[2]];
        let c = [pc.x as f64 - origin[0], pc.y as f64 - origin[1], pc.z as f64 - origin[2]];
        let bc0 = b[1] * c[2] - b[2] * c[1];
        let bc1 = b[2] * c[0] - b[0] * c[2];
        let bc2 = b[0] * c[1] - b[1] * c[0];
        vol6 += a[0] * bc0 + a[1] * bc1 + a[2] * bc2;
    });
    (vol6 / 6.0) as f32
}

/// Physical enclosed volume in cm³ (`|signed_volume_mm3| / 1000`).
pub fn volume_cm3(mesh: &Mesh) -> f32 {
    signed_volume_mm3(mesh).abs() / 1000.0
}

/// Physical total surface area in cm² (`area_mm2 / 100`).
pub fn surface_area_cm2(mesh: &Mesh) -> f32 {
    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return 0.0;
    }
    let mut area2 = 0.0f64;
    for_each_mesh_tri(mesh, |_, tv, _| {
        let (pa, pb, pc) = (
            mesh.positions[tv[0] as usize],
            mesh.positions[tv[1] as usize],
            mesh.positions[tv[2] as usize],
        );
        if !(is_finite_v3(pa) && is_finite_v3(pb) && is_finite_v3(pc)) {
            return;
        }
        let ux = pb.x as f64 - pa.x as f64;
        let uy = pb.y as f64 - pa.y as f64;
        let uz = pb.z as f64 - pa.z as f64;
        let vx = pc.x as f64 - pa.x as f64;
        let vy = pc.y as f64 - pa.y as f64;
        let vz = pc.z as f64 - pa.z as f64;
        let cx = uy * vz - uz * vy;
        let cy = uz * vx - ux * vz;
        let cz = ux * vy - uy * vx;
        area2 += (cx * cx + cy * cy + cz * cz).sqrt();
    });
    (area2 * 0.5 / 100.0) as f32
}

/// Compute full 3D-printing metrics (dimensions, volume, area, material estimates)
/// in a single zero-allocation triangle pass.
pub fn print_metrics(mesh: &Mesh) -> PrintMetrics {
    let (mn, mx, any) = finite_bounds(mesh);
    if !any {
        return PrintMetrics::default();
    }
    let s = mx - mn;
    let bounds_mm = BoundsMm {
        width: s.x.max(0.0),
        depth: s.y.max(0.0),
        height: s.z.max(0.0),
    };
    if mesh.faces.is_empty() {
        return PrintMetrics { bounds_mm, ..Default::default() };
    }
    let c = (mn + mx) * 0.5;
    let origin = [c.x as f64, c.y as f64, c.z as f64];
    let mut vol6 = 0.0f64;
    let mut area2 = 0.0f64;
    let mut triangle_count = 0usize;
    for_each_mesh_tri(mesh, |_, tv, _| {
        triangle_count += 1;
        let (pa, pb, pc) = (
            mesh.positions[tv[0] as usize],
            mesh.positions[tv[1] as usize],
            mesh.positions[tv[2] as usize],
        );
        if !(is_finite_v3(pa) && is_finite_v3(pb) && is_finite_v3(pc)) {
            return;
        }
        let ax = pa.x as f64 - origin[0];
        let ay = pa.y as f64 - origin[1];
        let az = pa.z as f64 - origin[2];
        let bx = pb.x as f64 - origin[0];
        let by = pb.y as f64 - origin[1];
        let bz = pb.z as f64 - origin[2];
        let cx = pc.x as f64 - origin[0];
        let cy = pc.y as f64 - origin[1];
        let cz = pc.z as f64 - origin[2];

        vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);

        let ux = bx - ax;
        let uy = by - ay;
        let uz = bz - az;
        let vx = cx - ax;
        let vy = cy - ay;
        let vz = cz - az;
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        area2 += (nx * nx + ny * ny + nz * nz).sqrt();
    });
    let volume_cm3 = ((vol6 / 6.0) as f32).abs() / 1000.0;
    let surface_area_cm2 = (area2 * 0.5 / 100.0) as f32;
    PrintMetrics {
        bounds_mm,
        volume_cm3,
        surface_area_cm2,
        triangle_count,
        est_resin_g: volume_cm3 * 1.12,
        est_filament_g: volume_cm3 * 1.24,
    }
}

// ---------------------------------------------------------------------------
// Auto-upright & print bed alignment

#[derive(Clone, Debug)]
struct HullCluster {
    normal: Vec3,
    hull_area: f32,
    contact_area: f32,
}

/// Fused surface-area-weighted centroid and 3x3 covariance PCA in a single
/// zero-allocation triangle pass (shifted by bounding-box center for numerical
/// stability before applying the exact parallel-axis shift).
fn mesh_centroid_and_pca(mesh: &Mesh, origin_v: Vec3) -> (Vec3, [f64; 3], [Vec3; 3]) {
    let origin = [origin_v.x as f64, origin_v.y as f64, origin_v.z as f64];
    let mut cov = [[0.0f64; 3]; 3];
    let mut m_sum = [0.0f64; 3];
    let mut total_w = 0.0f64;

    for_each_mesh_tri(mesh, |_, tv, _| {
        let (p0, p1, p2) = (
            mesh.positions[tv[0] as usize],
            mesh.positions[tv[1] as usize],
            mesh.positions[tv[2] as usize],
        );
        if !(is_finite_v3(p0) && is_finite_v3(p1) && is_finite_v3(p2)) {
            return;
        }
        let pa = [p0.x as f64 - origin[0], p0.y as f64 - origin[1], p0.z as f64 - origin[2]];
        let pb = [p1.x as f64 - origin[0], p1.y as f64 - origin[1], p1.z as f64 - origin[2]];
        let pc = [p2.x as f64 - origin[0], p2.y as f64 - origin[1], p2.z as f64 - origin[2]];
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if area <= 1e-18 || !area.is_finite() {
            return;
        }
        let pm = [
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        ];
        m_sum[0] += pm[0] * area;
        m_sum[1] += pm[1] * area;
        m_sum[2] += pm[2] * area;
        let w = area / 12.0;
        for i in 0..3 {
            for j in i..3 {
                cov[i][j] += w * (pa[i] * pa[j] + pb[i] * pb[j] + pc[i] * pc[j] + 9.0 * pm[i] * pm[j]);
            }
        }
        total_w += area;
    });

    let center;
    if total_w > 1e-18 {
        let delta = [m_sum[0] / total_w, m_sum[1] / total_w, m_sum[2] / total_w];
        center = Vec3::new(
            (origin[0] + delta[0]) as f32,
            (origin[1] + delta[1]) as f32,
            (origin[2] + delta[2]) as f32,
        );
        for i in 0..3 {
            for j in i..3 {
                let v = cov[i][j] / total_w - delta[i] * delta[j];
                cov[i][j] = v;
                cov[j][i] = v;
            }
        }
    } else {
        let mut vsum = [0.0f64; 3];
        let mut vcnt = 0.0f64;
        for &p in &mesh.positions {
            if is_finite_v3(p) {
                let q = [p.x as f64 - origin[0], p.y as f64 - origin[1], p.z as f64 - origin[2]];
                vsum[0] += q[0];
                vsum[1] += q[1];
                vsum[2] += q[2];
                for i in 0..3 {
                    for j in i..3 {
                        cov[i][j] += q[i] * q[j];
                    }
                }
                vcnt += 1.0;
            }
        }
        if vcnt > 0.0 {
            let delta = [vsum[0] / vcnt, vsum[1] / vcnt, vsum[2] / vcnt];
            center = Vec3::new(
                (origin[0] + delta[0]) as f32,
                (origin[1] + delta[1]) as f32,
                (origin[2] + delta[2]) as f32,
            );
            for i in 0..3 {
                for j in i..3 {
                    let v = cov[i][j] / vcnt - delta[i] * delta[j];
                    cov[i][j] = v;
                    cov[j][i] = v;
                }
            }
        } else {
            center = Vec3::ZERO;
        }
    }

    // Jacobi eigensolver on symmetric 3x3 matrix.
    let mut a = cov;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut best = 0.0;
        let (mut p, mut q) = (0, 1);
        for i in 0..3 {
            for j in (i + 1)..3 {
                let val = a[i][j].abs();
                if val > best {
                    best = val;
                    p = i;
                    q = j;
                }
            }
        }
        if best <= 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r == p || r == q {
                continue;
            }
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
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
    (center, [pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2])
}

/// Group convex-hull triangles into coplanar support planes.
fn hull_support_planes(mesh: &Mesh, scale: f32) -> (Vec<HullCluster>, Vec<(Vec3, f32)>) {
    if mesh.positions.len() < 4 {
        return (Vec::new(), Vec::new());
    }
    let Some(hull_tris) = convex_hull_triangles(&mesh.positions) else {
        return (Vec::new(), Vec::new());
    };

    struct RawCluster {
        n_sum: Vec3,
        cn: Vec3,
        area_sum: f32,
        d_weighted: f32,
        cd: f32,
    }
    let mut raw: Vec<RawCluster> = Vec::new();
    let plane_tol = 2e-3 * scale;
    let area_thresh = 1e-12 * scale * scale;

    for t in hull_tris {
        let (p0, p1, p2) = (mesh.positions[t[0]], mesh.positions[t[1]], mesh.positions[t[2]]);
        let cr = (p1 - p0).cross(p2 - p0);
        let l = cr.length();
        if !(l > area_thresh) {
            continue;
        }
        let area = l * 0.5;
        let n = cr / l;
        let d = n.dot(p0);
        let mut matched = None;
        for (ci, c) in raw.iter().enumerate() {
            if c.cn.dot(n) > 0.997 && (c.cd - d).abs() <= plane_tol {
                matched = Some(ci);
                break;
            }
        }
        match matched {
            Some(ci) => {
                let c = &mut raw[ci];
                c.n_sum += n * area;
                c.area_sum += area;
                c.d_weighted += d * area;
                c.cn = c.n_sum.normalize();
                c.cd = c.d_weighted / c.area_sum;
            }
            None => raw.push(RawCluster {
                n_sum: n * area,
                cn: n,
                area_sum: area,
                d_weighted: d * area,
                cd: d,
            }),
        }
    }

    let mut out = Vec::with_capacity(raw.len());
    let mut planes = Vec::with_capacity(raw.len());
    for c in raw {
        let n = c.cn;
        if n == Vec3::ZERO {
            continue;
        }
        planes.push((n, c.cd));
        out.push(HullCluster {
            normal: n,
            hull_area: c.area_sum,
            contact_area: 0.0,
        });
    }
    (out, planes)
}

/// Fused single-pass computation of surface centroid, total surface area, and
/// per-support-plane contact area (eliminating repeated triangulations and
/// per-triangle normal divisions).
fn mesh_centroid_area_and_contacts(
    mesh: &Mesh,
    scale: f32,
    clusters: &mut [HullCluster],
    planes: &[(Vec3, f32)],
) -> (Vec3, f32) {
    if mesh.positions.is_empty() {
        return (Vec3::ZERO, 0.0);
    }
    let plane_tol = 2e-3 * scale;
    let area_thresh = 1e-12 * scale * scale;
    let check_contacts = !planes.is_empty();
    let mut sum = [0.0f64; 3];
    let mut wsum = 0.0f64;

    for_each_mesh_tri(mesh, |_, tv, _| {
        let (p0, p1, p2) = (
            mesh.positions[tv[0] as usize],
            mesh.positions[tv[1] as usize],
            mesh.positions[tv[2] as usize],
        );
        if !(is_finite_v3(p0) && is_finite_v3(p1) && is_finite_v3(p2)) {
            return;
        }
        let cr = (p1 - p0).cross(p2 - p0);
        let l = cr.length();
        let area = l * 0.5;
        if area > 0.0 && area.is_finite() {
            let a64 = area as f64;
            let m = (p0 + p1 + p2) * (1.0 / 3.0);
            sum[0] += m.x as f64 * a64;
            sum[1] += m.y as f64 * a64;
            sum[2] += m.z as f64 * a64;
            wsum += a64;
            if check_contacts && l > area_thresh {
                let dot_thresh = 0.98 * l;
                for (ci, &(n, d)) in planes.iter().enumerate() {
                    if cr.dot(n) > dot_thresh
                        && (n.dot(p0) - d).abs() <= plane_tol
                        && (n.dot(p1) - d).abs() <= plane_tol
                        && (n.dot(p2) - d).abs() <= plane_tol
                    {
                        clusters[ci].contact_area += area;
                    }
                }
            }
        }
    });

    if wsum > 1e-18 {
        return (
            Vec3::new((sum[0] / wsum) as f32, (sum[1] / wsum) as f32, (sum[2] / wsum) as f32),
            wsum as f32,
        );
    }
    let mut vsum = [0.0f64; 3];
    let mut vcnt = 0usize;
    for &p in &mesh.positions {
        if is_finite_v3(p) {
            vsum[0] += p.x as f64;
            vsum[1] += p.y as f64;
            vsum[2] += p.z as f64;
            vcnt += 1;
        }
    }
    if vcnt == 0 {
        return (Vec3::ZERO, 0.0);
    }
    let inv = 1.0 / vcnt as f64;
    (Vec3::new((vsum[0] * inv) as f32, (vsum[1] * inv) as f32, (vsum[2] * inv) as f32), 0.0)
}

/// Shortest-arc quaternion mapping unit vector `from` to `to`.
fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
    let f = from.normalize();
    let t = to.normalize();
    if f == Vec3::ZERO || t == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let d = f.dot(t);
    if d >= 1.0 - 1e-6 {
        return Quat::IDENTITY;
    }
    if d <= -1.0 + 1e-6 {
        // Flip 180 degrees around X (or any orthonormal if parallel to X).
        let axis = if f.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let ortho = f.cross(axis).normalize();
        return Quat::from_axis_angle(ortho, core::f32::consts::PI);
    }
    let axis = f.cross(t).normalize();
    Quat::from_axis_angle(axis, d.clamp(-1.0, 1.0).acos())
}

fn rotate_mesh_around(mesh: &mut Mesh, center: Vec3, q: Quat) {
    if (q.w.abs() - 1.0).abs() < 1e-7 {
        return;
    }
    let m = Mat4::translation(center) * Mat4::from_trs(Vec3::ZERO, q, Vec3::ONE) * Mat4::translation(-center);
    mesh.transform(&m);
}

/// Orient `mesh` upright along `+Z` using surface-area-weighted PCA and convex-hull
/// support plane alignment.
pub fn orient_upright(mesh: &mut Mesh) {
    if mesh.positions.len() < 3 {
        return;
    }
    let (mn, mx, any) = finite_bounds(mesh);
    if !any {
        return;
    }
    let size = mx - mn;
    let diag = size.length();
    if !diag.is_finite() || diag <= 1e-8 {
        return;
    }
    let (center, evals, axes) = mesh_centroid_and_pca(mesh, (mn + mx) * 0.5);
    let (clusters, _) = hull_support_planes(mesh, diag.max(1e-4));
    let total_hull: f32 = clusters.iter().map(|c| c.hull_area).sum();

    let mut up = Vec3::Z;
    let elongated = evals[0] > 1.35 * evals[1].max(1e-12);

    if elongated {
        let e0 = axes[0];
        let mut pos_area = 0.0f32;
        let mut neg_area = 0.0f32;
        let mut pos_n = Vec3::ZERO;
        let mut neg_n = Vec3::ZERO;
        for c in &clusters {
            let dp = c.normal.dot(e0);
            if dp > 0.94 {
                pos_area += c.hull_area;
                pos_n += c.normal * c.hull_area;
            } else if dp < -0.94 {
                neg_area += c.hull_area;
                neg_n += c.normal * c.hull_area;
            }
        }
        // Choose sign so the heavier/wider support base points to -Z.
        if pos_area > neg_area * 1.25 && pos_area > 0.01 * total_hull {
            up = -e0;
            if pos_n != Vec3::ZERO && pos_n.normalize().dot(e0) > 0.96 {
                up = -pos_n.normalize();
            }
        } else if neg_area > pos_area * 1.25 && neg_area > 0.01 * total_hull {
            up = e0;
            if neg_n != Vec3::ZERO && neg_n.normalize().dot(-e0) > 0.96 {
                up = -neg_n.normalize();
            }
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &p in &mesh.positions {
                if is_finite_v3(p) {
                    let pr = p.dot(e0);
                    lo = lo.min(pr);
                    hi = hi.max(pr);
                }
            }
            let mid = 0.5 * (lo + hi);
            let cen = center.dot(e0);
            let span = (hi - lo).max(1e-6);
            up = if (mid - cen).abs() > 0.02 * span {
                if mid >= cen { e0 } else { -e0 }
            } else if e0.z >= 0.0 {
                e0
            } else {
                -e0
            };
            // Snap to flat support cap aligned with -up if present.
            if let Some(cap) = clusters
                .iter()
                .filter(|c| c.normal.dot(-up) > 0.96 && c.hull_area > 0.02 * total_hull)
                .max_by(|a, b| a.hull_area.total_cmp(&b.hull_area))
            {
                up = -cap.normal;
            }
        }
    } else if !clusters.is_empty() {
        let max_area = clusters.iter().map(|c| c.hull_area).fold(0.0f32, f32::max);
        if max_area > 0.05 * total_hull {
            // Among near-tied largest flat faces (e.g. rotated cube), pick closest to -Z.
            if let Some(best) = clusters
                .iter()
                .filter(|c| c.hull_area >= max_area * 0.92)
                .max_by(|a, b| a.normal.dot(-Vec3::Z).total_cmp(&b.normal.dot(-Vec3::Z)))
            {
                up = -best.normal;
            }
        } else if evals[2] < 0.65 * evals[1].max(1e-12) {
            up = if axes[2].z >= 0.0 { axes[2] } else { -axes[2] };
        }
    } else if evals[2] < 0.65 * evals[1].max(1e-12) {
        up = if axes[2].z >= 0.0 { axes[2] } else { -axes[2] };
    }

    let q = quat_from_to(up, Vec3::Z);
    rotate_mesh_around(mesh, center, q);
}

/// Drop `mesh` onto the `Z = 0` print bed while orienting onto the flat
/// convex-hull support plane that maximizes bed contact area.
pub fn place_on_bed(mesh: &mut Mesh) {
    if mesh.positions.is_empty() {
        return;
    }
    let (mn, mx, any) = finite_bounds(mesh);
    if !any {
        return;
    }
    let size = mx - mn;
    let diag = size.length();
    let scale = diag.max(1e-4);
    let (mut clusters, planes) = hull_support_planes(mesh, scale);
    let (center, total_area) = mesh_centroid_area_and_contacts(mesh, scale, &mut clusters, &planes);

    if !clusters.is_empty() && total_area > 0.0 {
        let max_contact = clusters.iter().map(|c| c.contact_area).fold(0.0f32, f32::max);
        let max_hull = clusters.iter().map(|c| c.hull_area).fold(0.0f32, f32::max);
        let use_contact = max_contact > 0.015 * total_area;
        let threshold = if use_contact { max_contact * 0.95 } else { max_hull * 0.95 };

        // Check whether a clear planar support exists (avoid tilting smooth spheres).
        if use_contact || max_hull > 0.03 * total_area {
            let best = clusters
                .iter()
                .filter(|c| {
                    let score = if use_contact { c.contact_area } else { c.hull_area };
                    score >= threshold
                })
                .max_by(|a, b| {
                    let sa = if use_contact { a.contact_area } else { a.hull_area };
                    let sb = if use_contact { b.contact_area } else { b.hull_area };
                    let da = (a.normal.dot(-Vec3::Z), sa);
                    let db = (b.normal.dot(-Vec3::Z), sb);
                    da.0.total_cmp(&db.0).then_with(|| da.1.total_cmp(&db.1))
                });
            if let Some(c) = best {
                // Only rotate if it improves flat contact meaningfully or differs from -Z.
                let cur_bottom_contact = clusters
                    .iter()
                    .filter(|cl| cl.normal.dot(-Vec3::Z) > 0.998)
                    .map(|cl| cl.contact_area)
                    .fold(0.0f32, f32::max);
                if c.contact_area > cur_bottom_contact * 1.02 + 1e-5 || cur_bottom_contact <= 1e-6 * total_area {
                    let q = quat_from_to(c.normal, -Vec3::Z);
                    rotate_mesh_around(mesh, center, q);
                }
            }
        }
    } else if !mesh.faces.is_empty() && size.z < 1e-5 * diag.max(1.0) {
        // Planar mesh: align normal closest to +Z.
        let n = mesh.face_normal(0);
        if n != Vec3::ZERO {
            let target = if n.z >= 0.0 { Vec3::Z } else { -Vec3::Z };
            rotate_mesh_around(mesh, center, quat_from_to(n, target));
        }
    }

    let min_z = mesh
        .positions
        .iter()
        .filter(|p| p.z.is_finite())
        .map(|p| p.z)
        .fold(f32::INFINITY, f32::min);
    if min_z.is_finite() {
        mesh.translate(Vec3::new(0.0, 0.0, -min_z));
    }
}

// ---------------------------------------------------------------------------
// Manifold inspection & auto-repair

#[inline]
fn has_at_least_3_unique_verts(verts: &[u32]) -> bool {
    let k = verts.len();
    if k < 3 {
        return false;
    }
    if k == 3 {
        return verts[0] != verts[1] && verts[1] != verts[2] && verts[0] != verts[2];
    }
    if k == 4 {
        let s = sort_small_verts(verts);
        let uniq = 1 + usize::from(s[1] != s[0]) + usize::from(s[2] != s[1]) + usize::from(s[3] != s[2]);
        return uniq >= 3;
    }
    // General n-gon: find 3 distinct vertex indices in O(k) without allocating.
    let v0 = verts[0];
    let mut v1 = u32::MAX;
    for &v in &verts[1..] {
        if v != v0 {
            if v1 == u32::MAX {
                v1 = v;
            } else if v != v1 {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_valid_face_geometry(positions: &[Vec3], verts: &[u32], area_eps: f32) -> bool {
    let nv = positions.len();
    if verts.len() < 3 || verts.iter().any(|&v| v as usize >= nv) {
        return false;
    }
    if !has_at_least_3_unique_verts(verts) {
        return false;
    }
    let (_, area, _) = face_normal_area_center(positions, verts);
    area.is_finite() && area > area_eps
}

/// Inspect `mesh` for boundary edges, non-manifold edges/vertices, degenerate
/// faces, and consistent outward winding.
pub fn inspect_manifold(mesh: &Mesh) -> ManifoldReport {
    let nv = mesh.positions.len();
    let nf = mesh.faces.len();
    if nf == 0 {
        return ManifoldReport {
            vertex_count: nv,
            ..Default::default()
        };
    }

    let (mn, mx, any) = finite_bounds(mesh);
    let scale = if any { (mx - mn).length().max(1e-4) } else { 1.0 };
    let area_eps = 1e-12 * scale * scale;

    let mut degenerate_faces = 0usize;
    let mut triangle_count = 0usize;
    let mut total_corners = 0usize;
    let mut vf_deg = vec![0u32; nv];

    for f in &mesh.faces {
        let k = f.verts.len();
        total_corners += k;
        if k >= 3 {
            triangle_count += k - 2;
        }
        if !is_valid_face_geometry(&mesh.positions, &f.verts, area_eps) {
            degenerate_faces += 1;
        }
        for &v in &f.verts {
            if (v as usize) < nv {
                vf_deg[v as usize] += 1;
            }
        }
    }

    // Build flat vertex->face CSR and single-table EdgeIncidence in one pass.
    let mut vf_off = Vec::with_capacity(nv + 1);
    let mut acc = 0u32;
    for &d in &vf_deg {
        vf_off.push(acc);
        acc += d;
    }
    vf_off.push(acc);
    let mut vf_cursor = vf_off[..nv].to_vec();
    let mut vf_data = vec![0u32; acc as usize];

    let mut edge_dirs = EdgeIncidence::with_capacity(total_corners / 2 + 16);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fi32 = fi as u32;
        for &v in &f.verts {
            if (v as usize) < nv {
                let pos = vf_cursor[v as usize] as usize;
                vf_data[pos] = fi32;
                vf_cursor[v as usize] += 1;
            }
        }
        let base = fi32 << 1;
        for (a, b) in f.edges() {
            if a != b && (a as usize) < nv && (b as usize) < nv {
                edge_dirs.push(pack_undir(a, b), base | u32::from(a < b));
            }
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut inconsistent_winding_edges = 0usize;

    for &slot in &edge_dirs.slots {
        if slot.key == EMPTY_KEY {
            continue;
        }
        if slot.f1 == EDGE_SINGLE {
            boundary_edges += 1;
        } else if slot.f1 == EDGE_OVERFLOW {
            non_manifold_edges += 1;
        } else {
            let d0 = slot.f0 & 1;
            let d1 = slot.f1 & 1;
            if d0 == d1 {
                inconsistent_winding_edges += 1;
            }
        }
    }

    // Pinch-vertex check using generation-stamped arrays (zero per-vertex allocations).
    let mut stamp = vec![0u32; nf];
    let mut gen = 0u32;
    let mut stack: Vec<u32> = Vec::with_capacity(16);
    let mut non_manifold_vertices = 0usize;

    for vi in 0..nv {
        let start = vf_off[vi] as usize;
        let end = vf_off[vi + 1] as usize;
        if end - start <= 1 {
            continue;
        }
        if gen >= u32::MAX - 4 {
            stamp.fill(0);
            gen = 0;
        }
        gen += 2;
        let in_local = gen;
        let visited = gen + 1;
        let mut unique_cnt = 0usize;
        for &f in &vf_data[start..end] {
            let s = &mut stamp[f as usize];
            if *s != in_local {
                *s = in_local;
                unique_cnt += 1;
            }
        }
        if unique_cnt <= 1 {
            continue;
        }
        let v = vi as u32;
        let f0 = vf_data[start];
        stack.clear();
        stack.push(f0);
        stamp[f0 as usize] = visited;
        let mut visited_cnt = 1usize;
        while let Some(f) = stack.pop() {
            for (a, b) in mesh.faces[f as usize].edges() {
                if a == v || b == v {
                    if let Some(slot) = edge_dirs.find_slot(pack_undir(a, b)) {
                        edge_dirs.for_each_val(slot, |packed| {
                            let g = (packed >> 1) as usize;
                            if stamp[g] == in_local {
                                stamp[g] = visited;
                                visited_cnt += 1;
                                stack.push(g as u32);
                            }
                        });
                    }
                }
            }
        }
        if visited_cnt != unique_cnt {
            non_manifold_vertices += 1;
        }
    }

    // Outward winding check per connected component (only needed when 2-manifold & consistent).
    let mut outward_winding = inconsistent_winding_edges == 0 && non_manifold_edges == 0;
    if outward_winding {
        // Build flat face-adjacency CSR only when needed.
        let mut adj_deg = vec![0u32; nf];
        for &slot in &edge_dirs.slots {
            if slot.key != EMPTY_KEY && slot.f1 != EDGE_SINGLE && slot.f1 != EDGE_OVERFLOW {
                adj_deg[(slot.f0 >> 1) as usize] += 1;
                adj_deg[(slot.f1 >> 1) as usize] += 1;
            }
        }
        let mut adj_off = Vec::with_capacity(nf + 1);
        let mut adj_acc = 0u32;
        for &d in &adj_deg {
            adj_off.push(adj_acc);
            adj_acc += d;
        }
        adj_off.push(adj_acc);
        let mut adj_cursor = adj_off[..nf].to_vec();
        let mut adj_data = vec![0u32; adj_acc as usize];
        for &slot in &edge_dirs.slots {
            if slot.key != EMPTY_KEY && slot.f1 != EDGE_SINGLE && slot.f1 != EDGE_OVERFLOW {
                let f0 = slot.f0 >> 1;
                let f1 = slot.f1 >> 1;
                adj_data[adj_cursor[f0 as usize] as usize] = f1;
                adj_cursor[f0 as usize] += 1;
                adj_data[adj_cursor[f1 as usize] as usize] = f0;
                adj_cursor[f1 as usize] += 1;
            }
        }

        let mut seen = vec![false; nf];
        let mut comp: Vec<u32> = Vec::new();
        for seed in 0..nf {
            if seen[seed] {
                continue;
            }
            seen[seed] = true;
            stack.clear();
            comp.clear();
            stack.push(seed as u32);
            while let Some(f) = stack.pop() {
                comp.push(f);
                let s = adj_off[f as usize] as usize;
                let e = adj_off[f as usize + 1] as usize;
                for &g in &adj_data[s..e] {
                    if !seen[g as usize] {
                        seen[g as usize] = true;
                        stack.push(g);
                    }
                }
            }
            let mut cen = Vec3::ZERO;
            let mut cnt = 0usize;
            for &f in &comp {
                for &v in &mesh.faces[f as usize].verts {
                    if (v as usize) < nv {
                        cen += mesh.positions[v as usize];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                cen = cen / cnt as f32;
                let mut signed_sum = 0.0f64;
                for &f in &comp {
                    let (an, fc) = face_area_normal_center(&mesh.positions, &mesh.faces[f as usize].verts);
                    signed_sum += an.dot(fc - cen) as f64;
                }
                if !(signed_sum > 0.0) {
                    outward_winding = false;
                    break;
                }
            }
        }
    }

    let is_manifold = non_manifold_edges == 0
        && non_manifold_vertices == 0
        && inconsistent_winding_edges == 0
        && degenerate_faces == 0;
    let is_watertight = is_manifold && boundary_edges == 0 && outward_winding;

    ManifoldReport {
        vertex_count: nv,
        face_count: nf,
        triangle_count,
        edge_count: edge_dirs.len,
        boundary_edges,
        non_manifold_edges,
        inconsistent_winding_edges,
        non_manifold_vertices,
        degenerate_faces,
        outward_winding,
        is_manifold,
        is_watertight,
    }
}

/// Remove degenerate faces (`< 3` unique verts, out-of-range indices, or zero area)
/// and exact/back-to-back duplicate faces.
fn cleanup_faces(mesh: &mut Mesh, area_eps: f32) {
    let nv = mesh.positions.len();
    let mut clean_faces = Vec::with_capacity(mesh.faces.len());
    for mut f in std::mem::take(&mut mesh.faces) {
        if f.verts.iter().any(|&v| v as usize >= nv) {
            continue;
        }
        let has_uv = f.uvs.len() == f.verts.len();
        // Fast path: check if face has no consecutive duplicates (99.9% of faces).
        let k = f.verts.len();
        let has_consec_dup = k > 1 && (f.verts[0] == f.verts[k - 1] || f.verts.windows(2).any(|w| w[0] == w[1]));
        if has_consec_dup {
            let mut verts = Vec::with_capacity(k);
            let mut uvs = if has_uv { Vec::with_capacity(k) } else { Vec::new() };
            for (i, &v) in f.verts.iter().enumerate() {
                if verts.last() != Some(&v) {
                    verts.push(v);
                    if has_uv {
                        uvs.push(f.uvs[i]);
                    }
                }
            }
            while verts.len() > 1 && verts.first() == verts.last() {
                verts.pop();
                uvs.pop();
            }
            if verts.len() < 3 {
                continue;
            }
            f.verts = verts;
            f.uvs = uvs;
        } else if k < 3 {
            continue;
        }
        if is_valid_face_geometry(&mesh.positions, &f.verts, area_eps) {
            clean_faces.push(f);
        }
    }
    mesh.faces = clean_faces;

    let nf = mesh.faces.len();
    if nf < 2 {
        return;
    }
    let mut keep = vec![true; nf];
    let mut any_dropped = false;
    let mut small: Vec<([u32; 4], u32)> = Vec::with_capacity(nf);
    let mut large: Vec<(Vec<u32>, u32)> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() <= 4 {
            small.push((sort_small_verts(&f.verts), fi as u32));
        } else {
            let mut k = f.verts.clone();
            k.sort_unstable();
            large.push((k, fi as u32));
        }
    }

    small.sort_unstable();
    let mut s = 0;
    while s < small.len() {
        let key = small[s].0;
        let mut e = s + 1;
        while e < small.len() && small[e].0 == key {
            e += 1;
        }
        let len = e - s;
        if len > 1 {
            any_dropped = true;
            let start_drop = if len % 2 == 0 { s } else { s + 1 };
            for item in &small[start_drop..e] {
                keep[item.1 as usize] = false;
            }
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
            let len = e - s;
            if len > 1 {
                any_dropped = true;
                let start_drop = if len % 2 == 0 { s } else { s + 1 };
                for item in &large[start_drop..e] {
                    keep[item.1 as usize] = false;
                }
            }
            s = e;
        }
    }

    if any_dropped {
        let mut idx = 0;
        mesh.faces.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }
}

/// Close simple boundary loops using ear-clipped triangles that do not introduce
/// non-manifold edges (ear-clips directly against `&mesh.positions` with zero
/// vertex-array cloning).
fn close_simple_boundary_loops(mesh: &mut Mesh) {
    let loops = ops::boundary_loops(mesh);
    if loops.is_empty() {
        return;
    }
    let total_edges: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
    let mut edge_count: FlatU64Map<u32> = FlatU64Map::with_capacity(total_edges / 2 + 16);
    for f in &mesh.faces {
        for (a, b) in f.edges() {
            *edge_count.get_or_insert_with(pack_undir(a, b), || 0) += 1;
        }
    }
    let has_uvs = mesh.has_uvs();
    let mut pts_buf: Vec<Vec2> = Vec::new();
    let mut idx_buf: Vec<u16> = Vec::new();
    let mut tri_buf: Vec<[u32; 3]> = Vec::new();

    for mut lp in loops {
        let n = lp.len();
        if n < 3 {
            continue;
        }
        // Reversed boundary loop closes the hole with outward-matching winding.
        lp.reverse();
        tri_buf.clear();
        if n == 3 {
            tri_buf.push([lp[0], lp[1], lp[2]]);
        } else if n == 4 {
            let (p0, p1, p2, p3) = (
                mesh.positions[lp[0] as usize],
                mesh.positions[lp[1] as usize],
                mesh.positions[lp[2] as usize],
                mesh.positions[lp[3] as usize],
            );
            if (p0 - p2).length_squared() <= (p1 - p3).length_squared() {
                tri_buf.push([lp[0], lp[1], lp[2]]);
                tri_buf.push([lp[0], lp[2], lp[3]]);
            } else {
                tri_buf.push([lp[1], lp[2], lp[3]]);
                tri_buf.push([lp[1], lp[3], lp[0]]);
            }
        } else {
            let (normal, _, _) = face_normal_area_center(&mesh.positions, &lp);
            ear_clip_scratch(&mesh.positions, &lp, normal, &mut pts_buf, &mut idx_buf, |c| {
                tri_buf.push([lp[c[0] as usize], lp[c[1] as usize], lp[c[2] as usize]]);
            });
        }

        for &[a, b, c] in &tri_buf {
            if a == b || b == c || a == c {
                continue;
            }
            let area = (mesh.positions[b as usize] - mesh.positions[a as usize])
                .cross(mesh.positions[c as usize] - mesh.positions[a as usize])
                .length()
                * 0.5;
            if !(area > 1e-12) {
                continue;
            }
            let es = [pack_undir(a, b), pack_undir(b, c), pack_undir(c, a)];
            if es.iter().any(|&e| edge_count.get(e).unwrap_or(0) >= 2) {
                continue;
            }
            for e in es {
                *edge_count.get_or_insert_with(e, || 0) += 1;
            }
            mesh.faces.push(Face {
                verts: vec![a, b, c],
                uvs: if has_uvs { vec![Vec2::ZERO; 3] } else { Vec::new() },
                ..Default::default()
            });
        }
    }
    if has_uvs {
        ops::fill_missing_uvs(mesh);
    }
}

/// Repair a mesh for 3D printing: welds near-coincident vertices, removes
/// degenerate triangles/faces, makes face normals consistent, closes simple
/// boundary loops, and recalculates outward winding.
pub fn repair_for_printing(mesh: &mut Mesh) {
    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return;
    }
    // Replace any non-finite positions cleanly before bounds calculations.
    for p in &mut mesh.positions {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            *p = Vec3::ZERO;
        }
    }
    let b = mesh.bounds();
    let scale = if b.is_empty() { 1.0 } else { b.size().length().max(1e-4) };
    let area_eps = 1e-12 * scale * scale;
    let weld_eps = 5e-5 * scale;

    cleanup_faces(mesh, area_eps);
    mesh.weld(weld_eps);
    cleanup_faces(mesh, area_eps);
    mesh.remove_unused_vertices();

    // Fix normals before filling loops so boundary_loops sees consistent edges.
    ops::recalc_normals_outside(mesh);
    close_simple_boundary_loops(mesh);
    ops::recalc_normals_outside(mesh);

    cleanup_faces(mesh, area_eps);
    mesh.remove_unused_vertices();
    mesh.prune_flags();
    mesh.sanitize_attributes();
}

// ---------------------------------------------------------------------------
// Boundary & UV-seam-preserving QEM Decimator

type Q = [f64; 10];
type P = [f64; 3];

const QEM_BOUNDARY_WEIGHT: f64 = 100.0;

#[inline]
fn plane_q(n: P, d: f64, w: f64) -> Q {
    let [a, b, c] = n;
    [a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d].map(|x| x * w)
}

#[inline]
fn add_q(a: &mut Q, b: &Q) {
    for i in 0..10 {
        a[i] += b[i];
    }
}

#[inline]
fn eval_q(q: &Q, p: P) -> f64 {
    let [x, y, z] = p;
    q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
}

/// Solve symmetric 3x3 linear system via symmetric cofactors (3x fewer flops than 4x Cramer).
#[inline]
fn optimal_q(q: &Q) -> Option<P> {
    let (a, b, c, e, f, i) = (q[0], q[1], q[2], q[4], q[5], q[7]);
    let c00 = e * i - f * f;
    let c01 = c * f - b * i;
    let c02 = b * f - c * e;
    let d = a * c00 + b * c01 + c * c02;
    let tr = a + e + i;
    if !(d.abs() > 1e-7 * tr * tr * tr) {
        return None;
    }
    let c11 = a * i - c * c;
    let c12 = b * c - a * f;
    let c22 = a * e - b * b;
    let (r0, r1, r2) = (-q[3], -q[6], -q[8]);
    let inv_d = 1.0 / d;
    let out = [
        (c00 * r0 + c01 * r1 + c02 * r2) * inv_d,
        (c01 * r0 + c11 * r1 + c12 * r2) * inv_d,
        (c02 * r0 + c12 * r1 + c22 * r2) * inv_d,
    ];
    (out[0].is_finite() && out[1].is_finite() && out[2].is_finite()).then_some(out)
}

#[inline]
fn p_sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn p_cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn p_dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn p_len(a: P) -> f64 {
    p_dot(a, a).sqrt()
}
#[inline]
fn p_scale(a: P, s: f64) -> P {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[derive(PartialEq)]
struct HeapEntry {
    cost: f64,
    a: u32,
    b: u32,
    stamp: (u32, u32),
}
impl Eq for HeapEntry {}
impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost).then_with(|| (o.a, o.b).cmp(&(self.a, self.b)))
    }
}
impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct QemState {
    pos: Vec<P>,
    tv: Vec<[u32; 3]>,
    tuv: Vec<[Vec2; 3]>,
    has_uv: Vec<bool>,
    tmat: Vec<u16>,
    tsmooth: Vec<bool>,
    alive: Vec<bool>,
    vt: Vec<Vec<u32>>,
    q: Vec<Q>,
    boundary: Vec<bool>,
    seam_vert: Vec<bool>,
    seam_edges: FlatU64Set,
    boundary_edges: FlatU64Set,
    locked: Vec<bool>,
    version: Vec<u32>,
    vdead: Vec<bool>,
    merged: Vec<u32>,
    // Generation-stamped neighbour table (O(deg) link check & push with zero sorting).
    nbr_stamp: Vec<u32>,
    nbr_gen: u32,
    nb_buf: Vec<u32>,
    uv_updates: Vec<(u32, usize, Vec2)>,
}

impl QemState {
    #[inline]
    fn next_nbr_gen(&mut self, delta: u32) -> u32 {
        if self.nbr_gen >= u32::MAX - delta - 2 {
            self.nbr_stamp.fill(0);
            self.nbr_gen = 0;
        }
        let g = self.nbr_gen + 1;
        self.nbr_gen = g + delta - 1;
        g
    }

    #[inline]
    fn is_feature_vert(&self, v: u32) -> bool {
        self.boundary[v as usize] || self.seam_vert[v as usize]
    }

    #[inline]
    fn is_feature_edge(&self, a: u32, b: u32) -> bool {
        let k = pack_undir(a, b);
        self.boundary_edges.contains(k) || self.seam_edges.contains(k)
    }

    #[inline]
    fn plan(&self, a: u32, b: u32) -> (P, f64) {
        let (ai, bi) = (a as usize, b as usize);
        let mut q = self.q[ai];
        add_q(&mut q, &self.q[bi]);
        let (pa, pb) = (self.pos[ai], self.pos[bi]);
        let fa = self.is_feature_vert(a);
        let fb = self.is_feature_vert(b);
        let (p, cost) = match (fa, fb) {
            (true, false) => (pa, eval_q(&q, pa)),
            (false, true) => (pb, eval_q(&q, pb)),
            (true, true) => {
                let ca = eval_q(&q, pa);
                let cb = eval_q(&q, pb);
                if ca <= cb { (pa, ca) } else { (pb, cb) }
            }
            (false, false) => {
                let mid = p_scale([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]], 0.5);
                let mut best_p = pa;
                let mut best_c = eval_q(&q, pa);
                if let Some(o) = optimal_q(&q) {
                    let l2 = p_dot(p_sub(pa, pb), p_sub(pa, pb));
                    let d2 = p_dot(p_sub(o, mid), p_sub(o, mid));
                    let within = d2 <= 4.0 * l2 || {
                        let bound = 2.0 * l2.sqrt() + 1e-12;
                        d2 <= bound * bound
                    };
                    if within {
                        let co = eval_q(&q, o);
                        if co.total_cmp(&best_c) != Ordering::Greater {
                            best_p = o;
                            best_c = co;
                        }
                    }
                }
                let cb = eval_q(&q, pb);
                if cb.total_cmp(&best_c) == Ordering::Less {
                    best_p = pb;
                    best_c = cb;
                }
                let cm = eval_q(&q, mid);
                if cm.total_cmp(&best_c) == Ordering::Less {
                    best_p = mid;
                    best_c = cm;
                }
                (best_p, best_c)
            }
        };
        (p, cost.max(0.0))
    }

    #[inline]
    fn make_entry(&self, a: u32, b: u32) -> Option<HeapEntry> {
        if self.locked[a as usize] || self.locked[b as usize] {
            return None;
        }
        if self.is_feature_vert(a) && self.is_feature_vert(b) && !self.is_feature_edge(a, b) {
            return None;
        }
        let (_, cost) = self.plan(a, b);
        Some(HeapEntry {
            cost,
            a,
            b,
            stamp: (self.version[a as usize], self.version[b as usize]),
        })
    }

    fn push_incident_edges(&mut self, heap: &mut BinaryHeap<HeapEntry>, a: u32) {
        let g = self.next_nbr_gen(1);
        self.nbr_stamp[a as usize] = g;
        let vt_len = self.vt[a as usize].len();
        for idx in 0..vt_len {
            let t = self.vt[a as usize][idx];
            let tri = self.tv[t as usize];
            for u in tri {
                if self.nbr_stamp[u as usize] != g {
                    self.nbr_stamp[u as usize] = g;
                    let (lo, hi) = if a < u { (a, u) } else { (u, a) };
                    if let Some(entry) = self.make_entry(lo, hi) {
                        heap.push(entry);
                    }
                }
            }
        }
    }

    fn collapse(&mut self, a: u32, b: u32, p: P) -> Option<usize> {
        if self.locked[a as usize] || self.locked[b as usize] {
            return None;
        }
        let fa = self.is_feature_vert(a);
        let fb = self.is_feature_vert(b);
        if fa && fb && !self.is_feature_edge(a, b) {
            return None;
        }

        // Stack-collected shared triangles (at most 2 for manifold collapse).
        let mut shared = [0u32; 2];
        let mut shared_len = 0usize;
        for &t in &self.vt[a as usize] {
            let tri = self.tv[t as usize];
            if tri[0] == b || tri[1] == b || tri[2] == b {
                if shared_len == 2 {
                    return None;
                }
                shared[shared_len] = t;
                shared_len += 1;
            }
        }
        if shared_len == 0 {
            return None;
        }
        if shared_len == 2 && self.boundary[a as usize] && self.boundary[b as usize] {
            return None;
        }
        let is_shared = |t: u32| -> bool {
            (shared_len >= 1 && shared[0] == t) || (shared_len == 2 && shared[1] == t)
        };

        // O(deg_a + deg_b) link condition via generation stamping (zero sorting, early exit).
        let g_a = self.next_nbr_gen(2);
        let g_both = g_a + 1;
        for &t in &self.vt[a as usize] {
            let tri = self.tv[t as usize];
            self.nbr_stamp[tri[0] as usize] = g_a;
            self.nbr_stamp[tri[1] as usize] = g_a;
            self.nbr_stamp[tri[2] as usize] = g_a;
        }
        self.nbr_stamp[a as usize] = 0;
        self.nbr_stamp[b as usize] = 0;
        let has_feature_edges = !self.boundary_edges.is_empty() || !self.seam_edges.is_empty();
        if has_feature_edges {
            self.nb_buf.clear();
        }
        let mut common = 0usize;
        for &t in &self.vt[b as usize] {
            let tri = self.tv[t as usize];
            for u in tri {
                if u == b {
                    continue;
                }
                let st = self.nbr_stamp[u as usize];
                if st == g_a {
                    self.nbr_stamp[u as usize] = g_both;
                    common += 1;
                    if common > shared_len {
                        return None;
                    }
                    if has_feature_edges && u != a {
                        self.nb_buf.push(u);
                    }
                } else if has_feature_edges && st != g_both && u != a {
                    self.nbr_stamp[u as usize] = g_both;
                    self.nb_buf.push(u);
                }
            }
        }
        if common != shared_len {
            return None;
        }

        // Reject triangle normal flips, slivers, or NaN geometry (sqrt-free fast path).
        for &v in &[a, b] {
            for &t in &self.vt[v as usize] {
                if is_shared(t) {
                    continue;
                }
                let tri = self.tv[t as usize];
                let p0 = self.pos[tri[0] as usize];
                let p1 = self.pos[tri[1] as usize];
                let p2 = self.pos[tri[2] as usize];
                let n0 = p_cross(p_sub(p1, p0), p_sub(p2, p0));
                let m0 = if tri[0] == v { p } else { p0 };
                let m1 = if tri[1] == v { p } else { p1 };
                let m2 = if tri[2] == v { p } else { p2 };
                let n1 = p_cross(p_sub(m1, m0), p_sub(m2, m0));
                let dot = p_dot(n0, n1);
                if !(dot > 0.0) {
                    return None;
                }
                let l0_sq = p_dot(n0, n0);
                let l1_sq = p_dot(n1, n1);
                // Reject if l1 <= 1e-12 * (l0 + 1e-30) or dot <= 0.2 * l0 * l1.
                if !(dot * dot > 0.04 * l0_sq * l1_sq) || !(l1_sq > 1e-24 * l0_sq && l1_sq > 1e-84) {
                    return None;
                }
            }
        }

        // Compute UV interpolation along edge (a -> b) for each side of the shared triangles.
        let ab = p_sub(self.pos[b as usize], self.pos[a as usize]);
        let l2 = p_dot(ab, ab);
        let t_param = if l2 > 1e-24 {
            (p_dot(p_sub(p, self.pos[a as usize]), ab) / l2).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let mut shared_uvs = [(Vec2::ZERO, Vec2::ZERO, Vec2::ZERO); 2];
        let mut shared_uv_len = 0usize;
        for &st in &shared[..shared_len] {
            if self.has_uv[st as usize] {
                let tv = self.tv[st as usize];
                let ia = if tv[0] == a { 0 } else if tv[1] == a { 1 } else { 2 };
                let ib = if tv[0] == b { 0 } else if tv[1] == b { 1 } else { 2 };
                let uva = self.tuv[st as usize][ia];
                let uvb = self.tuv[st as usize][ib];
                shared_uvs[shared_uv_len] = (uva, uvb, uva.lerp(uvb, t_param));
                shared_uv_len += 1;
            }
        }

        // Verify and precompute UV updates for incident triangles before mutating.
        self.uv_updates.clear();
        if shared_uv_len > 0 {
            let suvs = &shared_uvs[..shared_uv_len];
            let approx = |u: Vec2, v: Vec2| (u.x - v.x).abs() < 1e-4 && (u.y - v.y).abs() < 1e-4;
            for &t in &self.vt[a as usize] {
                if is_shared(t) || !self.has_uv[t as usize] {
                    continue;
                }
                let tv = self.tv[t as usize];
                let ci = if tv[0] == a { 0 } else if tv[1] == a { 1 } else { 2 };
                let cur_uv = self.tuv[t as usize][ci];
                if let Some(&(_, _, new_uv)) = suvs.iter().find(|&&(ua, _, _)| approx(ua, cur_uv)) {
                    self.uv_updates.push((t, ci, new_uv));
                } else if t_param > 1e-5 {
                    return None;
                }
            }
            for &t in &self.vt[b as usize] {
                if is_shared(t) || !self.has_uv[t as usize] {
                    continue;
                }
                let tv = self.tv[t as usize];
                let ci = if tv[0] == b { 0 } else if tv[1] == b { 1 } else { 2 };
                let cur_uv = self.tuv[t as usize][ci];
                if let Some(&(_, _, new_uv)) = suvs.iter().find(|&&(_, ub, _)| approx(ub, cur_uv)) {
                    self.uv_updates.push((t, ci, new_uv));
                } else if t_param < 1.0 - 1e-5 {
                    return None;
                }
            }
        }

        for &(t, ci, new_uv) in &self.uv_updates {
            self.tuv[t as usize][ci] = new_uv;
        }
        for &t in &shared[..shared_len] {
            self.alive[t as usize] = false;
            for v in self.tv[t as usize] {
                let list = &mut self.vt[v as usize];
                if let Some(pos) = list.iter().position(|&x| x == t) {
                    list.swap_remove(pos);
                }
            }
        }
        let moved = std::mem::take(&mut self.vt[b as usize]);
        self.vt[a as usize].reserve(moved.len());
        for t in moved {
            let tri = &mut self.tv[t as usize];
            for v in tri.iter_mut() {
                if *v == b {
                    *v = a;
                }
            }
            self.vt[a as usize].push(t);
        }

        // Update feature-edge sets for edges moving from `b` to `a`.
        if !self.boundary_edges.is_empty() || !self.seam_edges.is_empty() {
            let ek = pack_undir(a, b);
            self.boundary_edges.remove(ek);
            self.seam_edges.remove(ek);
            for &u in &self.nb_buf {
                if u == a {
                    continue;
                }
                let old_k = pack_undir(b, u);
                let new_k = pack_undir(a, u);
                if self.boundary_edges.remove(old_k) {
                    self.boundary_edges.insert(new_k);
                }
                if self.seam_edges.remove(old_k) {
                    self.seam_edges.insert(new_k);
                }
            }
        }

        self.pos[a as usize] = p;
        let qb = self.q[b as usize];
        add_q(&mut self.q[a as usize], &qb);
        self.boundary[a as usize] |= self.boundary[b as usize];
        self.seam_vert[a as usize] |= self.seam_vert[b as usize];
        self.vdead[b as usize] = true;
        self.merged[b as usize] = a;
        self.version[a as usize] += 1;
        Some(shared_len)
    }
}

/// Quadric Error Metric mesh decimator preserving boundary contours and UV seams.
///
/// `target_ratio` in `0.0..=1.0` specifies the desired fraction of triangles to keep.
pub fn decimate_qem(mesh: &Mesh, target_ratio: f32) -> Mesh {
    let ratio = if target_ratio.is_finite() {
        target_ratio.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if ratio >= 1.0 || mesh.faces.is_empty() {
        return mesh.clone();
    }

    let nv = mesh.positions.len();
    let est_tris: usize = mesh.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum();
    if est_tris == 0 {
        return mesh.clone();
    }

    let mut tv = Vec::with_capacity(est_tris);
    let mut tuv = Vec::with_capacity(est_tris);
    let mut has_uv = Vec::with_capacity(est_tris);
    let mut tmat = Vec::with_capacity(est_tris);
    let mut tsmooth = Vec::with_capacity(est_tris);

    for_each_mesh_tri(mesh, |fi, verts, corners| {
        let f = &mesh.faces[fi as usize];
        let uv_ok = f.uvs.len() == f.verts.len();
        tv.push(verts);
        tuv.push(if uv_ok {
            [f.uvs[corners[0] as usize], f.uvs[corners[1] as usize], f.uvs[corners[2] as usize]]
        } else {
            [Vec2::ZERO; 3]
        });
        has_uv.push(uv_ok);
        tmat.push(f.material);
        tsmooth.push(f.smooth);
    });

    let n_tris = tv.len();
    if n_tris == 0 {
        return mesh.clone();
    }
    let target = (n_tris as f64 * ratio as f64).round().max(1.0) as usize;

    let mut st = QemState {
        pos: mesh.positions.iter().map(|p| [p.x as f64, p.y as f64, p.z as f64]).collect(),
        tv,
        tuv,
        has_uv,
        tmat,
        tsmooth,
        alive: vec![true; n_tris],
        vt: vec![Vec::new(); nv],
        q: vec![[0.0; 10]; nv],
        boundary: vec![false; nv],
        seam_vert: vec![false; nv],
        seam_edges: FlatU64Set::new(),
        boundary_edges: FlatU64Set::new(),
        locked: vec![false; nv],
        version: vec![0; nv],
        vdead: vec![false; nv],
        merged: (0..nv as u32).collect(),
        nbr_stamp: vec![0u32; nv],
        nbr_gen: 0,
        nb_buf: Vec::with_capacity(16),
        uv_updates: Vec::with_capacity(16),
    };

    let mut edge_tris = EdgeIncidence::with_capacity(n_tris * 3 / 2 + 16);
    let mut live = 0usize;
    for ti in 0..n_tris {
        let t = st.tv[ti];
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            st.alive[ti] = false;
            continue;
        }
        live += 1;
        let ti32 = ti as u32;
        st.vt[t[0] as usize].push(ti32);
        st.vt[t[1] as usize].push(ti32);
        st.vt[t[2] as usize].push(ti32);

        let p0 = st.pos[t[0] as usize];
        let p1 = st.pos[t[1] as usize];
        let p2 = st.pos[t[2] as usize];
        let n = p_cross(p_sub(p1, p0), p_sub(p2, p0));
        let l = p_len(n);
        if l > 0.0 && l.is_finite() {
            let n = p_scale(n, 1.0 / l);
            let q = plane_q(n, -p_dot(n, p0), l * 0.5);
            add_q(&mut st.q[t[0] as usize], &q);
            add_q(&mut st.q[t[1] as usize], &q);
            add_q(&mut st.q[t[2] as usize], &q);
        }
        edge_tris.push(pack_undir(t[0], t[1]), ti32);
        edge_tris.push(pack_undir(t[1], t[2]), ti32);
        edge_tris.push(pack_undir(t[2], t[0]), ti32);
    }

    let mut feature_valence = vec![0u32; nv];
    let uv_match_on_edge = |t0: usize, t1: usize, a: u32, b: u32| -> bool {
        if !st.has_uv[t0] && !st.has_uv[t1] {
            return true;
        }
        if st.has_uv[t0] != st.has_uv[t1] {
            return false;
        }
        let get_uv = |ti: usize, v: u32| -> Option<Vec2> {
            let tv = st.tv[ti];
            if tv[0] == v {
                Some(st.tuv[ti][0])
            } else if tv[1] == v {
                Some(st.tuv[ti][1])
            } else if tv[2] == v {
                Some(st.tuv[ti][2])
            } else {
                None
            }
        };
        match (get_uv(t0, a), get_uv(t1, a), get_uv(t0, b), get_uv(t1, b)) {
            (Some(ua0), Some(ua1), Some(ub0), Some(ub1)) => {
                (ua0.x - ua1.x).abs() < 1e-4
                    && (ua0.y - ua1.y).abs() < 1e-4
                    && (ub0.x - ub1.x).abs() < 1e-4
                    && (ub0.y - ub1.y).abs() < 1e-4
            }
            _ => false,
        }
    };

    // Only boundary/seam edges add quadrics; collect and sort just those for deterministic order.
    let mut feature_edges: Vec<(u64, u32, bool)> = Vec::new();
    for &slot in &edge_tris.slots {
        if slot.key == EMPTY_KEY {
            continue;
        }
        let (a, b) = unpack_edge(slot.key);
        if slot.f1 == EDGE_SINGLE {
            feature_edges.push((slot.key, slot.f0, true));
        } else if slot.f1 == EDGE_OVERFLOW {
            st.locked[a as usize] = true;
            st.locked[b as usize] = true;
        } else if mesh.is_seam(a, b) || !uv_match_on_edge(slot.f0 as usize, slot.f1 as usize, a, b) {
            feature_edges.push((slot.key, slot.f0, false));
        }
    }
    feature_edges.sort_unstable_by_key(|&(k, _, _)| k);

    for &(ek, f0, is_boundary) in &feature_edges {
        let (a, b) = unpack_edge(ek);
        let t = st.tv[f0 as usize];
        let p0 = st.pos[t[0] as usize];
        let p1 = st.pos[t[1] as usize];
        let p2 = st.pos[t[2] as usize];
        let fnrm = p_cross(p_sub(p1, p0), p_sub(p2, p0));
        let e = p_sub(st.pos[b as usize], st.pos[a as usize]);
        let n = p_cross(e, fnrm);
        let l = p_len(n);
        if l > 0.0 && l.is_finite() {
            let n = p_scale(n, 1.0 / l);
            let q = plane_q(n, -p_dot(n, st.pos[a as usize]), QEM_BOUNDARY_WEIGHT * p_dot(e, e));
            add_q(&mut st.q[a as usize], &q);
            add_q(&mut st.q[b as usize], &q);
        }
        if is_boundary {
            st.boundary[a as usize] = true;
            st.boundary[b as usize] = true;
            st.boundary_edges.insert(ek);
        } else {
            st.seam_vert[a as usize] = true;
            st.seam_vert[b as usize] = true;
            st.seam_edges.insert(ek);
        }
        feature_valence[a as usize] += 1;
        feature_valence[b as usize] += 1;
    }
    // Lock feature corners/junctions where more than 2 seam/boundary edges meet.
    for v in 0..nv {
        if feature_valence[v] > 2 || (st.boundary[v] && st.seam_vert[v]) {
            st.locked[v] = true;
        }
    }

    // Build initial heap in O(E) via Floyd's heapify.
    let mut heap_vec = Vec::with_capacity(edge_tris.len);
    for &slot in &edge_tris.slots {
        if slot.key == EMPTY_KEY {
            continue;
        }
        let (a, b) = unpack_edge(slot.key);
        if let Some(entry) = st.make_entry(a, b) {
            heap_vec.push(entry);
        }
    }
    let mut heap = BinaryHeap::from(heap_vec);

    while live > target {
        let Some(e) = heap.pop() else { break };
        let (a, b) = (e.a, e.b);
        if st.vdead[a as usize]
            || st.vdead[b as usize]
            || e.stamp != (st.version[a as usize], st.version[b as usize])
        {
            continue;
        }
        let (p, _) = st.plan(a, b);
        let Some(removed) = st.collapse(a, b, p) else { continue };
        live -= removed;
        st.push_incident_edges(&mut heap, a);
    }

    let mut out = Mesh::new();
    out.positions = st
        .pos
        .iter()
        .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
        .collect();
    out.faces.reserve(live);
    for ti in 0..st.tv.len() {
        if !st.alive[ti] {
            continue;
        }
        out.faces.push(Face {
            verts: st.tv[ti].to_vec(),
            uvs: if st.has_uv[ti] { st.tuv[ti].to_vec() } else { Vec::new() },
            material: st.tmat[ti],
            smooth: st.tsmooth[ti],
        });
    }
    let find = |mut v: u32| {
        while st.merged[v as usize] != v {
            v = st.merged[v as usize];
        }
        v
    };
    out.seams = st
        .seam_edges
        .iter()
        .map(|ek| {
            let (a, b) = unpack_edge(ek);
            edge_key(find(a), find(b))
        })
        .filter(|e| e.0 != e.1)
        .collect();
    out.loose_edges = mesh
        .loose_edges
        .iter()
        .map(|e| [find(e[0]), find(e[1])])
        .filter(|e| e[0] != e[1])
        .collect();
    // Preserve point color attributes along merged vertices.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn bounds_scale_and_volume_metrics() {
        let mut c = primitives::cube(2.0);
        scale_to_height_mm(&mut c, 50.0);
        let b = mesh_bounds_mm(&c);
        assert!((b.width - 50.0).abs() < 1e-3);
        assert!((b.depth - 50.0).abs() < 1e-3);
        assert!((b.height - 50.0).abs() < 1e-3);
        // 50 mm cube = 5 cm cube => 125 cm^3 volume, 150 cm^2 surface area.
        assert!((volume_cm3(&c) - 125.0).abs() < 1e-2);
        assert!((surface_area_cm2(&c) - 150.0).abs() < 1e-2);
        let metrics = print_metrics(&c);
        assert_eq!(metrics.triangle_count, 12);
        assert!(metrics.est_resin_g > 130.0 && metrics.est_filament_g > 150.0);
    }

    #[test]
    fn orient_upright_stands_tilted_and_inverted_shapes() {
        // Tilted cylinder (lying on X axis).
        let mut cyl = primitives::cylinder(16, 0.5, 4.0);
        cyl.transform(&Mat4::from_trs(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2), Vec3::ONE));
        assert!(cyl.bounds().size().x > cyl.bounds().size().z);
        orient_upright(&mut cyl);
        let s = cyl.bounds().size();
        assert!(s.z > s.x * 2.0 && s.z > s.y * 2.0, "cylinder should be upright: {s:?}");

        // Inverted cone (base at +Z, tip at -Z).
        let mut cone = primitives::cone(16, 1.0, 0.0, 3.0);
        cone.transform(&Mat4::from_trs(Vec3::ZERO, Quat::from_axis_angle(Vec3::X, core::f32::consts::PI), Vec3::ONE));
        orient_upright(&mut cone);
        // Tip should point toward +Z, so max.z vertex count is 1 (apex) and min.z has the ring.
        let b = cone.bounds();
        let top_verts = cone.positions.iter().filter(|p| (p.z - b.max.z).abs() < 1e-3).count();
        let bot_verts = cone.positions.iter().filter(|p| (p.z - b.min.z).abs() < 1e-3).count();
        assert_eq!(top_verts, 1, "apex at +Z");
        assert!(bot_verts >= 16, "flat circular base at -Z");
    }

    #[test]
    fn place_on_bed_drops_to_zero_and_maximizes_contact() {
        // Tilted cube sitting on a corner above Z=5.
        let mut c = primitives::cube(10.0);
        c.transform(&Mat4::from_trs(Vec3::new(0.0, 0.0, 8.0), Quat::from_euler_xyz(0.5, 0.4, 0.1), Vec3::ONE));
        place_on_bed(&mut c);
        let b = c.bounds();
        assert!(b.min.z.abs() < 1e-4, "min.z = {}", b.min.z);
        assert!((b.size().z - 10.0).abs() < 1e-2, "cube flat on bed: {:?}", b.size());
        let on_bed = c.positions.iter().filter(|p| p.z.abs() < 1e-3).count();
        assert_eq!(on_bed, 4, "4 corners resting flat on bed");
    }

    #[test]
    fn inspect_and_repair_for_printing_closes_cube_and_fixes_normals() {
        let mut m = primitives::cube(10.0);
        // Remove one face, invert another, add a degenerate triangle, and split vertices.
        m.faces.pop();
        m.faces[0].verts.reverse();
        let a = m.add_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = m.add_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = m.add_vertex(Vec3::new(0.5, 0.0, 0.0));
        m.add_face(&[a, b, c]);
        // Duplicate vertex 0 very slightly offset on face 2 ([0, 1, 5, 4]).
        let dup = m.add_vertex(m.positions[0] + Vec3::new(1e-5, 0.0, 0.0));
        m.faces[2].verts[0] = dup;

        let bad = inspect_manifold(&m);
        assert!(!bad.is_watertight);
        assert!(bad.boundary_edges > 0);
        assert!(bad.degenerate_faces > 0);

        repair_for_printing(&mut m);
        let good = inspect_manifold(&m);
        assert!(good.is_watertight, "repaired report: {good:?}");
        assert_eq!(good.boundary_edges, 0);
        assert_eq!(good.non_manifold_edges, 0);
        assert_eq!(good.degenerate_faces, 0);
        assert!(good.outward_winding);
        assert!((volume_cm3(&m) - 1.0).abs() < 1e-2);
    }

    #[test]
    fn decimate_qem_preserves_boundary_and_uv_seams() {
        let g = crate::modifiers::Modifier::Triangulate.apply(&primitives::grid(12, 12, 10.0));
        let d = decimate_qem(&g, 0.35);
        d.validate().unwrap();
        assert!(d.face_count() < g.face_count() / 2);
        let b = d.bounds();
        assert!((b.size().x - 10.0).abs() < 1e-3 && (b.size().y - 10.0).abs() < 1e-3);
        assert!(d.has_uvs());

        // UV sphere preserves closed manifold and UVs.
        let s = primitives::uv_sphere(24, 12, 5.0);
        let ds = decimate_qem(&s, 0.5);
        ds.validate().unwrap();
        assert!(ds.has_uvs());
        let rep = inspect_manifold(&ds);
        assert!(rep.is_watertight, "decimated sphere must stay watertight: {rep:?}");
    }
}
