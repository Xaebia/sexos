// SPDX-License-Identifier: GPL-3.0-only
//! Cross-arch parity tests, adversarial edge-case tests, and paired `--release`
//! microbenchmarks for `geometry::nodes_curve`, `geometry::eval`,
//! `compositor::filter`, and `photo_to_mesh`.

use core::hint::black_box;
use sex_3d::compositor::{composite, Buf, Context, Px};
use sex_3d::geometry::attributes::{interp, AttrType, Domain, Val as GeoVal};
use sex_3d::geometry::curves::{Curves, BEZIER, POLY};
use sex_3d::geometry::eval::{
    clear_simulation_cache, evaluate_group, geometry_to_mesh, EvalOptions, SocketValue,
};
use sex_3d::geometry::{primitives as geo_prim, Geometry};
use sex_3d::math::{Quat, Vec2, Vec3};

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
use sex_3d::mesh::{edge_key, AttrDomain, Face, Mesh};
use sex_3d::nodes::{edit, InterfaceSocket, Link, NodeTree, Prop, SocketType, TreeKind, Value};
use sex_3d::photo_to_mesh::{photo_to_mesh, PhotoMeshOptions, PhotoMeshQuality, PhotoMeshResult};
use sex_3d::print_prep;
use sex_3d::scene::{Image, Scene};
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic synthetic data generators (cross-arch identical)

struct Lcg(u32);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32) / ((1u32 << 24) as f32)
    }
    fn next_u8(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

fn make_test_image(w: usize, h: usize, seed: u32) -> Image {
    let mut rng = Lcg(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let checker = (((x / 8) + (y / 8)) & 1) as f32;
            let r = (0.15 + 0.65 * fx + 0.15 * checker + 0.05 * rng.next_f32()).clamp(0.0, 2.0);
            let g = (0.10 + 0.70 * fy + 0.10 * (1.0 - checker) + 0.05 * rng.next_f32()).clamp(0.0, 2.0);
            let b = (0.20 + 0.50 * (fx * fy) + 0.12 * rng.next_f32()).clamp(0.0, 2.0);
            let a = if (x + y) % 19 == 0 { 0.4 } else { 1.0 };
            pixels.push([r, g, b, a]);
        }
    }
    Image { name: "TestImg".into(), width: w as u32, height: h as u32, pixels }
}

fn make_photo_rgba(w: u32, h: u32, transparent_bg: bool, seed: u32) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let r = w.min(h) as f32 * 0.34;
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let wobble = 1.0 + 0.12 * (dx.atan2(dy) * 5.0).sin();
            if dist <= r * wobble {
                let shade = (1.0 - dist / (r * wobble).max(1.0)).clamp(0.0, 1.0);
                let n = (rng.next_u8() % 11) as f32 - 5.0;
                rgba[i] = (120.0 + 115.0 * shade + n).clamp(0.0, 255.0) as u8;
                rgba[i + 1] = (65.0 + 95.0 * shade + n).clamp(0.0, 255.0) as u8;
                rgba[i + 2] = (45.0 + 70.0 * shade + n).clamp(0.0, 255.0) as u8;
                rgba[i + 3] = 255;
            } else {
                rgba[i] = 224;
                rgba[i + 1] = 232;
                rgba[i + 2] = 240;
                rgba[i + 3] = if transparent_bg { 0 } else { 255 };
            }
        }
    }
    rgba
}

fn make_multi_curves(n_curves: usize, pts_per_curve: usize, ty: i32, cyclic: bool) -> Curves {
    let mut c = Curves::default();
    for ci in 0..n_curves {
        let mut pts = Vec::with_capacity(pts_per_curve);
        let z0 = ci as f32 * 0.35;
        for pi in 0..pts_per_curve {
            let a = pi as f32 / pts_per_curve.max(1) as f32 * 2.0 * PI;
            let rad = 1.5 + 0.3 * (a * 3.0 + ci as f32 * 0.5).sin();
            pts.push(Vec3::new(rad * a.cos(), rad * a.sin(), z0 + 0.25 * (a * 2.0).cos()));
        }
        c.add_curve(&pts, ty, cyclic);
    }
    let np = c.points_num();
    let radii: Vec<f32> = (0..np).map(|i| 0.5 + 0.5 * ((i as f32) * 0.37).sin().abs()).collect();
    c.attributes.set("radius", Domain::Point, sex_3d::geometry::AttrData::Float(radii));
    c
}

fn median_ms(mut samples_ns: Vec<u128>) -> f64 {
    samples_ns.sort_unstable();
    let mid = samples_ns.len() / 2;
    let ns = if samples_ns.len() % 2 == 1 {
        samples_ns[mid] as f64
    } else {
        (samples_ns[mid - 1] + samples_ns[mid]) as f64 * 0.5
    };
    ns / 1_000_000.0
}

fn bench_pair<T, F1, F2>(trials: usize, mut base_fn: F1, mut opt_fn: F2) -> (f64, f64)
where
    F1: FnMut() -> T,
    F2: FnMut() -> T,
{
    black_box(base_fn());
    black_box(opt_fn());
    let mut b_ns = Vec::with_capacity(trials);
    let mut o_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        black_box(base_fn());
        b_ns.push(t0.elapsed().as_nanos());
        let t1 = Instant::now();
        black_box(opt_fn());
        o_ns.push(t1.elapsed().as_nanos());
    }
    (median_ms(b_ns), median_ms(o_ns))
}

fn geo_iface(name: &str, ty: SocketType) -> InterfaceSocket {
    InterfaceSocket { name: name.into(), ty, default: Value::None, min: f32::MIN, max: f32::MAX }
}

fn geo_tree(inputs: &[(&str, SocketType)], outputs: &[(&str, SocketType)]) -> NodeTree {
    let mut t = NodeTree::new("PerfTree", TreeKind::Geometry);
    t.inputs = inputs.iter().map(|(n, ty)| geo_iface(n, *ty)).collect();
    t.outputs = outputs.iter().map(|(n, ty)| geo_iface(n, *ty)).collect();
    let gi = edit::group_input_node(&t);
    let go = edit::group_output_node(&t);
    t.nodes.push(gi);
    t.nodes.push(go);
    t
}

fn run_comp_node(img: Image, build: impl FnOnce(&mut NodeTree, usize, usize)) -> Image {
    let mut scene = Scene::new();
    let (w, h) = (img.width as usize, img.height as usize);
    scene.images.push(img);
    let mut tree = NodeTree::new("Comp", TreeKind::Compositor);
    let im = tree.add("CompositorNodeImage", [0.0, 0.0]).unwrap();
    tree.nodes[im].set_prop("image", Prop::Id(Some(0)));
    tree.nodes[im].set_prop("use_straight_alpha_output", Prop::Bool(true));
    let co = tree.add("CompositorNodeComposite", [400.0, 0.0]).unwrap();
    build(&mut tree, im, co);
    let mut ctx = Context::new(&scene, None, (w, h));
    ctx.threads = 1;
    composite(&tree, &ctx).composite.expect("composite output")
}

// ---------------------------------------------------------------------------
// Verbatim origin/master baselines for parity & paired benchmarks

fn ref_curve_to_mesh(c: &Curves, profile: Option<&Curves>, scale: &[f32], caps: bool) -> Mesh {
    let mut m = Mesh::default();
    let profiles: Vec<(Vec<Vec3>, bool)> = match profile {
        Some(p) if p.points_num() > 0 => (0..p.curves_num())
            .map(|i| {
                let e = p.evaluate(i);
                (e.positions, e.cyclic)
            })
            .collect(),
        _ => vec![(vec![Vec3::ZERO], false)],
    };
    for ci in 0..c.curves_num() {
        let ev = c.evaluate(ci);
        let rad: Vec<f32> = {
            let r = c.point_vals("radius", GeoVal::Float(1.0));
            let s: Vec<GeoVal> = (0..c.points_num())
                .map(|i| GeoVal::Float(r[i].f() * scale.get(i).copied().unwrap_or(1.0)))
                .collect();
            c.interp_evaluated(&ev, &s).iter().map(|v| v.f()).collect()
        };
        let ne = ev.positions.len();
        if ne == 0 {
            continue;
        }
        let main_segs = if ev.cyclic { ne } else { ne - 1 };
        for (prof, pcyc) in &profiles {
            let np = prof.len();
            let base = m.positions.len() as u32;
            for i in 0..ne {
                let (t, n) = (ev.tangents[i], ev.normals[i]);
                let b = t.cross(n);
                for q in prof {
                    m.positions.push(ev.positions[i] + (n * q.x + b * q.y + t * q.z) * rad[i]);
                }
            }
            let id = |i: usize, j: usize| base + ((i % ne) * np + (j % np)) as u32;
            if np == 1 {
                for i in 0..main_segs {
                    m.loose_edges.push([id(i, 0), id(i + 1, 0)]);
                }
                continue;
            }
            let prof_segs = if *pcyc { np } else { np - 1 };
            if ne == 1 {
                for j in 0..prof_segs {
                    m.loose_edges.push([id(0, j), id(0, j + 1)]);
                }
                continue;
            }
            for i in 0..main_segs {
                for j in 0..prof_segs {
                    m.faces.push(Face::new(vec![id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)]));
                }
            }
            if caps && *pcyc && !ev.cyclic && np > 2 {
                m.faces.push(Face::new((0..np).map(|j| id(0, j)).collect()));
                m.faces.push(Face::new((0..np).rev().map(|j| id(ne - 1, j)).collect()));
            }
        }
    }
    m
}

fn ref_sample_curve_all(c: &Curves, vals: &[GeoVal], factors: &[f32]) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>, Vec<f32>) {
    let mut pos = Vec::with_capacity(factors.len());
    let mut tan = Vec::with_capacity(factors.len());
    let mut nor = Vec::with_capacity(factors.len());
    let mut out_v = Vec::with_capacity(factors.len());
    // Verbatim origin/master: each output re-evaluates all curves twice + linear scan.
    for which in 0..4usize {
        let lens: Vec<f32> = (0..c.curves_num()).map(|i| c.length(i)).collect();
        let total: f32 = lens.iter().sum();
        let evs: Vec<_> = (0..c.curves_num()).map(|i| c.evaluate(i)).collect();
        for &fk in factors {
            let mut l = fk * total;
            let mut cur = 0;
            while cur + 1 < lens.len() && l > lens[cur] {
                l -= lens[cur];
                cur += 1;
            }
            let e = &evs[cur];
            let (p, t, n) = e.sample(l);
            match which {
                0 => {
                    let w: Vec<(GeoVal, f32)> = e.sample_src(l).into_iter().filter(|x| x.0 < vals.len()).map(|(i, w)| (vals[i], w)).collect();
                    out_v.push(if w.is_empty() { 0.0 } else { AttrType::Float.convert(interp(&w)).f() });
                }
                1 => pos.push(p),
                2 => tan.push(t),
                _ => nor.push(n),
            }
        }
    }
    (pos, tan, nor, out_v)
}

fn ref_bezier_part(p: [Vec3; 4], t0: f32, t1: f32) -> [Vec3; 4] {
    let split = |p: [Vec3; 4], t: f32| -> ([Vec3; 4], [Vec3; 4]) {
        let a = p[0].lerp(p[1], t);
        let b = p[1].lerp(p[2], t);
        let c = p[2].lerp(p[3], t);
        let d = a.lerp(b, t);
        let e = b.lerp(c, t);
        let f = d.lerp(e, t);
        ([p[0], a, d, f], [f, e, c, p[3]])
    };
    let (_, right) = split(p, t0);
    let s = if t0 < 1.0 { (t1 - t0) / (1.0 - t0) } else { 0.0 };
    split(right, s).0
}

fn ref_subdivide_bezier_positions(c: &Curves, cuts: usize) -> Vec<Vec3> {
    let mut out = Vec::new();
    for ci in 0..c.curves_num() {
        let r = c.points(ci);
        let n = r.len();
        let cyc = c.cyclic(ci);
        let (hl, hr) = c.handles(ci);
        let segs = if cyc { n } else { n.saturating_sub(1) };
        for j in 0..n {
            out.push(c.positions[r.start + j]);
            if j >= segs || cuts == 0 {
                continue;
            }
            let jn = (j + 1) % n;
            let ctrl = [c.positions[r.start + j], hr[j], hl[jn], c.positions[r.start + jn]];
            for s in 1..=cuts {
                let part = ref_bezier_part(ctrl, s as f32 / (cuts + 1) as f32, (s + 1) as f32 / (cuts + 1) as f32);
                out.push(part[0]);
            }
        }
    }
    out
}

fn ref_fillet_positions(c: &Curves, rad: f32, count: usize, limit: bool) -> Vec<Vec3> {
    let mut out = Vec::new();
    for ci in 0..c.curves_num() {
        let r = c.points(ci);
        let n = r.len();
        let cyc = c.cyclic(ci);
        let p = &c.positions[r];
        if n < 3 {
            out.extend_from_slice(p);
            continue;
        }
        for j in 0..n {
            let interior = cyc || (j > 0 && j + 1 < n);
            if !interior || rad <= 0.0 {
                out.push(p[j]);
                continue;
            }
            let (a, b) = (p[(j + n - 1) % n], p[(j + 1) % n]);
            let (d1, d2) = ((a - p[j]).normalize(), (b - p[j]).normalize());
            let theta = d1.dot(d2).clamp(-1.0, 1.0).acos();
            if theta < 1e-4 || (PI - theta) < 1e-4 {
                out.push(p[j]);
                continue;
            }
            let mut t = rad / (theta * 0.5).tan();
            if limit {
                t = t.min(a.distance(p[j]) * 0.5).min(b.distance(p[j]) * 0.5);
            }
            let rad_eff = t * (theta * 0.5).tan();
            let center = p[j] + (d1 + d2).normalize() * (rad_eff / (theta * 0.5).sin());
            let (s, e) = (p[j] + d1 * t, p[j] + d2 * t);
            let (u, v) = ((s - center).normalize(), (e - center).normalize());
            let ang = u.dot(v).clamp(-1.0, 1.0).acos();
            let axis = u.cross(v).normalize();
            for q in 0..=count {
                let f = q as f32 / count as f32;
                out.push(center + Quat::from_axis_angle(axis, ang * f).rotate(u) * rad_eff);
            }
        }
    }
    out
}

fn ref_lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn ref_filter_value(kind: &str, x: f32) -> f32 {
    const GAUSSFAC: f32 = 1.6;
    let x = x.abs();
    match kind {
        "FLAT" => if x > 1.0 { 0.0 } else { 1.0 },
        "TENT" => (1.0 - x).max(0.0),
        _ => {
            if x > 1.0 {
                return 0.0;
            }
            let x = x * 3.0 * GAUSSFAC;
            (-x * x / (2.0 * GAUSSFAC * GAUSSFAC)).exp()
        }
    }
}

fn ref_kernel(kind: &str, radius: f32) -> Vec<f32> {
    let r = radius.ceil() as isize;
    if r <= 0 || radius <= 0.0 {
        return vec![1.0];
    }
    let mut k: Vec<f32> = (-r..=r).map(|i| ref_filter_value(kind, i as f32 / radius)).collect();
    let s: f32 = k.iter().sum();
    if s > 0.0 {
        for v in &mut k {
            *v /= s;
        }
    }
    k
}

fn ref_convolve(b: &Buf, kx: &[f32], ky: &[f32]) -> Buf {
    let (w, h) = (b.w, b.h);
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let mut tmp = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut s = [0.0; 4];
            for (i, k) in kx.iter().enumerate() {
                let p = b.clamped(x as isize + i as isize - rx, y as isize);
                for c in 0..4 {
                    s[c] += p[c] * k;
                }
            }
            tmp.px[y * w + x] = s;
        }
    }
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut s = [0.0; 4];
            for (i, k) in ky.iter().enumerate() {
                let p = tmp.clamped(x as isize, y as isize + i as isize - ry);
                for c in 0..4 {
                    s[c] += p[c] * k;
                }
            }
            out.px[y * w + x] = s;
        }
    }
    out
}

fn ref_kuwahara(src: &Buf, r: isize) -> Buf {
    let (w, h) = (src.w, src.h);
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut best = (f32::MAX, [0.0; 4]);
            for (qx, qy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let mut s = [0.0; 4];
                let mut l2 = 0.0;
                let mut l1 = 0.0;
                let mut n = 0.0;
                for j in 0..=r {
                    for i in 0..=r {
                        let p = src.clamped(x as isize + i * qx, y as isize + j * qy);
                        let l = ref_lum([p[0], p[1], p[2]]);
                        for c in 0..4 {
                            s[c] += p[c];
                        }
                        l1 += l;
                        l2 += l * l;
                        n += 1.0;
                    }
                }
                let var = l2 / n - (l1 / n).powi(2);
                if var < best.0 {
                    best = (var, s.map(|v| v / n));
                }
            }
            out.px[y * w + x] = best.1;
        }
    }
    out
}

fn ref_dilate_step(src: &Buf, d: i32) -> Buf {
    let (w, h) = (src.w, src.h);
    let r = d.unsigned_abs() as isize;
    let dilate = d > 0;
    let pick = |a: f32, b: f32| if dilate { a.max(b) } else { a.min(b) };
    let mut tmp = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut m = src.px[y * w + x][0];
            for dx in -r..=r {
                m = pick(m, src.clamped(x as isize + dx, y as isize)[0]);
            }
            tmp.px[y * w + x] = [m, m, m, 1.0];
        }
    }
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut m = tmp.px[y * w + x][0];
            for dy in -r..=r {
                m = pick(m, tmp.clamped(x as isize, y as isize + dy)[0]);
            }
            out.px[y * w + x] = [m, m, m, 1.0];
        }
    }
    out
}

fn ref_bilateral(src: &Buf, iters: i32, sc: f32, ss: f32) -> Buf {
    let (w, h) = (src.w, src.h);
    let r = (ss + iters.max(1) as f32).ceil() as isize;
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let c0 = src.px[y * w + x];
            let mut s = [0.0; 4];
            let mut ws = 0.0;
            for dy in -r..=r {
                for dx in -r..=r {
                    let d = src.clamped(x as isize + dx, y as isize + dy);
                    let cd = ((d[0] - c0[0]).powi(2) + (d[1] - c0[1]).powi(2) + (d[2] - c0[2]).powi(2)).sqrt();
                    let k = (-((dx * dx + dy * dy) as f32) / (2.0 * ss * ss)).exp() * (-(cd * cd) / (2.0 * sc * sc)).exp();
                    for c in 0..4 {
                        s[c] += d[c] * k;
                    }
                    ws += k;
                }
            }
            out.px[y * w + x] = s.map(|v| v / ws.max(1e-12));
        }
    }
    out
}

fn ref_in_shape(u: f32, v: f32, sides: u32, rot: f32) -> bool {
    let d = (u * u + v * v).sqrt();
    if sides < 3 {
        return d <= 1.0;
    }
    let ext = 2.0 * PI / sides as f32;
    let a = (v.atan2(u) - rot).rem_euclid(ext) - ext / 2.0;
    d <= (ext / 2.0).cos() / a.cos()
}

fn ref_defocus(src: &Buf, z_buf: &Buf, blur_max: f32, zscale: f32, sides: u32, rot: f32) -> Buf {
    let (w, h) = (src.w, src.h);
    let radius: Vec<f32> = z_buf.px.iter().map(|p| (p[0] * zscale).clamp(0.0, blur_max)).collect();
    let rr = blur_max.ceil() as isize;
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut s = [0.0; 4];
            let mut ws = 0.0;
            for dy in -rr..=rr {
                for dx in -rr..=rr {
                    let (qx, qy) = (x as isize + dx, y as isize + dy);
                    if qx < 0 || qy < 0 || qx as usize >= w || qy as usize >= h {
                        continue;
                    }
                    let qi = qy as usize * w + qx as usize;
                    let r = radius[qi].max(0.5);
                    if !ref_in_shape(dx as f32 / r, -dy as f32 / r, sides, rot) {
                        continue;
                    }
                    let k = 1.0 / (r * r);
                    let p = src.px[qi];
                    for c in 0..4 {
                        s[c] += p[c] * k;
                    }
                    ws += k;
                }
            }
            out.px[y * w + x] = if ws > 0.0 { s.map(|v| v / ws) } else { src.px[y * w + x] };
        }
    }
    out
}

fn ref_directional_blur(src: &Buf, iters: i32, dist_fac: f32, angle: f32, zoom: f32, spin: f32) -> Buf {
    let (w, h) = (src.w, src.h);
    let steps = 1usize << iters.clamp(1, 16);
    let itsc = 1.0 / steps as f32;
    let diag = ((w * w + h * h) as f32).sqrt();
    let dist = dist_fac * diag;
    let (cx, cy) = (0.5 * w as f32, 0.5 * h as f32);
    let tx = itsc * dist * angle.cos();
    let ty = itsc * dist * angle.sin();
    let sc = itsc * zoom;
    let rot = itsc * spin;
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut s = [0.0; 4];
            for i in 0..steps {
                let fi = i as f32;
                let (ss, cs) = (fi * rot).sin_cos();
                let isc = 1.0 / (1.0 + fi * sc);
                let u = isc * (px - cx) - fi * tx;
                let vv = isc * (py - cy) + fi * ty;
                let p = src.bilinear_clamped(cs * u + ss * vv + cx, cs * vv - ss * u + cy);
                for c in 0..4 {
                    s[c] += p[c];
                }
            }
            out.px[y * w + x] = s.map(|v| v / steps as f32);
        }
    }
    out
}

fn ref_filter3x3(src: &Buf, kind: &str, fac: f32) -> Buf {
    let (w, h) = (src.w, src.h);
    let k: [f32; 9] = match kind {
        "SHARPEN" => [-1.0, -1.0, -1.0, -1.0, 9.0, -1.0, -1.0, -1.0, -1.0],
        "SOBEL" => [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -1.0],
        _ => [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0, 2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    };
    let edge = kind == "SOBEL";
    let mut out = Buf::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let mut a = [0.0; 3];
            let mut b = [0.0; 3];
            for j in 0..3 {
                for i in 0..3 {
                    let p = src.clamped(x as isize + i as isize - 1, y as isize + j as isize - 1);
                    for c in 0..3 {
                        a[c] += p[c] * k[j * 3 + i];
                        b[c] += p[c] * k[i * 3 + j];
                    }
                }
            }
            let org = src.px[y * w + x];
            let r = if edge {
                [(a[0] * a[0] + b[0] * b[0]).sqrt(), (a[1] * a[1] + b[1] * b[1]).sqrt(), (a[2] * a[2] + b[2] * b[2]).sqrt()]
            } else {
                a
            };
            out.px[y * w + x] = [org[0] + (r[0] - org[0]) * fac, org[1] + (r[1] - org[1]) * fac, org[2] + (r[2] - org[2]) * fac, org[3]];
        }
    }
    out
}

fn ref_photo_to_mesh(width: u32, height: u32, rgba: &[u8], options: PhotoMeshOptions) -> PhotoMeshResult {
    let max_dim = match options.quality {
        PhotoMeshQuality::Draft => 40,
        PhotoMeshQuality::Standard => 80,
        PhotoMeshQuality::High => 136,
    };
    let scale = max_dim as f32 / width.max(height) as f32;
    let gw = ((width as f32 * scale).round() as usize).clamp(8, max_dim);
    let gh = ((height as f32 * scale).round() as usize).clamp(8, max_dim);
    let (w, h) = (width as usize, height as usize);

    // 1. Verbatim resample_rgba
    let mut grid = vec![[0u8; 4]; gw * gh];
    for gy in 0..gh {
        let fy = (gy as f32 + 0.5) * h as f32 / gh as f32 - 0.5;
        let y0 = fy.floor().clamp(0.0, (h - 1) as f32) as usize;
        let y1 = (y0 + 1).min(h - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for gx in 0..gw {
            let fx = (gx as f32 + 0.5) * w as f32 / gw as f32 - 0.5;
            let x0 = fx.floor().clamp(0.0, (w - 1) as f32) as usize;
            let x1 = (x0 + 1).min(w - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let px = |x: usize, y: usize| -> [f32; 4] {
                let i = (y * w + x) * 4;
                [rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32, rgba[i + 3] as f32]
            };
            let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
            let mut dst = [0u8; 4];
            for k in 0..4 {
                let v = (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty;
                dst[k] = v.round().clamp(0.0, 255.0) as u8;
            }
            grid[gy * gw + gx] = dst;
        }
    }

    // 2. Verbatim segment_foreground
    let color_dist = |a: [u8; 4], b: [u8; 4]| -> f32 {
        let dr = a[0] as f32 - b[0] as f32;
        let dg = a[1] as f32 - b[1] as f32;
        let db = a[2] as f32 - b[2] as f32;
        (0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db).sqrt()
    };
    let mut fg: Vec<bool> = if grid.iter().any(|p| p[3] < 128) {
        grid.iter().map(|p| p[3] >= 128).collect()
    } else {
        let mut border_coords = Vec::new();
        for x in 0..gw {
            border_coords.push((x, 0));
            if gh > 1 {
                border_coords.push((x, gh - 1));
            }
        }
        for y in 1..gh.saturating_sub(1) {
            border_coords.push((0, y));
            if gw > 1 {
                border_coords.push((gw - 1, y));
            }
        }
        let mut palette = vec![grid[0]];
        for _ in 0..7 {
            let mut best_c = None;
            let mut best_d = 12.0f32;
            for &(x, y) in &border_coords {
                let p = grid[y * gw + x];
                let d = palette.iter().map(|&c| color_dist(p, c)).fold(f32::INFINITY, f32::min);
                if d > best_d {
                    best_d = d;
                    best_c = Some(p);
                }
            }
            match best_c {
                Some(c) => palette.push(c),
                None => break,
            }
        }
        let palette_dist = |p: [u8; 4]| palette.iter().map(|&c| color_dist(p, c)).fold(f32::INFINITY, f32::min);
        let mut border_dists: Vec<f32> = border_coords.iter().map(|&(x, y)| palette_dist(grid[y * gw + x])).collect();
        border_dists.sort_by(|a, b| a.total_cmp(b));
        let spread = border_dists[(border_dists.len() * 85 / 100).min(border_dists.len() - 1)];
        let thresh = (spread * 2.4 + 22.0).clamp(18.0, 68.0);
        let lum = |x: usize, y: usize| -> f32 {
            let p = grid[y * gw + x];
            0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
        };
        let mut grad = vec![0.0f32; gw * gh];
        for y in 1..gh.saturating_sub(1) {
            for x in 1..gw.saturating_sub(1) {
                let gx = -lum(x - 1, y - 1) + lum(x + 1, y - 1) - 2.0 * lum(x - 1, y) + 2.0 * lum(x + 1, y) - lum(x - 1, y + 1) + lum(x + 1, y + 1);
                let gy = -lum(x - 1, y - 1) - 2.0 * lum(x, y - 1) - lum(x + 1, y - 1) + lum(x - 1, y + 1) + 2.0 * lum(x, y + 1) + lum(x + 1, y + 1);
                grad[y * gw + x] = (gx * gx + gy * gy).sqrt() * 0.25;
            }
        }
        let mut visited_bg = vec![false; gw * gh];
        let mut q = VecDeque::new();
        for &(x, y) in &border_coords {
            let idx = y * gw + x;
            if palette_dist(grid[idx]) <= thresh * 1.15 && !visited_bg[idx] {
                visited_bg[idx] = true;
                q.push_back((x, y));
            }
        }
        while let Some((x, y)) = q.pop_front() {
            let cur_px = grid[y * gw + x];
            for (nx, ny) in [(x > 0).then(|| (x - 1, y)), (x + 1 < gw).then(|| (x + 1, y)), (y > 0).then(|| (x, y - 1)), (y + 1 < gh).then(|| (x, y + 1))].into_iter().flatten() {
                let ni = ny * gw + nx;
                if visited_bg[ni] {
                    continue;
                }
                let np = grid[ni];
                let pd = palette_dist(np);
                let step = color_dist(cur_px, np);
                if pd <= thresh || (step <= 14.0 && grad[ni] <= 34.0 && pd <= thresh * 1.45) {
                    visited_bg[ni] = true;
                    q.push_back((nx, ny));
                }
            }
        }
        let mut fg: Vec<bool> = visited_bg.iter().map(|&b| !b).collect();
        if fg.iter().filter(|&&b| b).count() < (gw * gh) / 40 {
            let mut max_d = 0.0f32;
            let dists: Vec<f32> = grid.iter().map(|&p| { let d = palette_dist(p); max_d = max_d.max(d); d }).collect();
            if max_d >= 12.0 {
                let cut = max_d * 0.35;
                fg = dists.iter().map(|&d| d > cut).collect();
            } else {
                for y in 0..gh {
                    let ny = (y as f32 + 0.5) / gh as f32 * 2.0 - 1.0;
                    for x in 0..gw {
                        let nx = (x as f32 + 0.5) / gw as f32 * 2.0 - 1.0;
                        fg[y * gw + x] = nx * nx + ny * ny <= 0.64;
                    }
                }
            }
        }
        fg
    };

    // 3. Verbatim morphological_cleanup
    let dilate = |src: &[bool]| -> Vec<bool> {
        let mut dst = src.to_vec();
        for y in 0..gh {
            for x in 0..gw {
                if src[y * gw + x] { continue; }
                let hit = (x > 0 && src[y * gw + x - 1]) || (x + 1 < gw && src[y * gw + x + 1]) || (y > 0 && src[(y - 1) * gw + x]) || (y + 1 < gh && src[(y + 1) * gw + x]);
                if hit { dst[y * gw + x] = true; }
            }
        }
        dst
    };
    let erode = |src: &[bool]| -> Vec<bool> {
        let mut dst = vec![false; gw * gh];
        for y in 0..gh {
            for x in 0..gw {
                if !src[y * gw + x] { continue; }
                dst[y * gw + x] = (x == 0 || src[y * gw + x - 1]) && (x + 1 == gw || src[y * gw + x + 1]) && (y == 0 || src[(y - 1) * gw + x]) && (y + 1 == gh || src[(y + 1) * gw + x]);
            }
        }
        dst
    };
    let initial = fg.iter().filter(|&&b| b).count();
    let closed = erode(&dilate(&fg));
    let opened = dilate(&erode(&closed));
    fg = if opened.iter().filter(|&&b| b).count() >= (initial / 4).max(4) { opened } else { closed };
    let mut comp_id = vec![0usize; gw * gh];
    let mut sizes = vec![0usize];
    let mut q = VecDeque::new();
    for start in 0..(gw * gh) {
        if !fg[start] || comp_id[start] != 0 { continue; }
        let cid = sizes.len();
        comp_id[start] = cid;
        let mut sz = 0usize;
        q.push_back((start % gw, start / gw));
        while let Some((x, y)) = q.pop_front() {
            sz += 1;
            for (nx, ny) in [(x > 0).then(|| (x - 1, y)), (x + 1 < gw).then(|| (x + 1, y)), (y > 0).then(|| (x, y - 1)), (y + 1 < gh).then(|| (x, y + 1))].into_iter().flatten() {
                let ni = ny * gw + nx;
                if fg[ni] && comp_id[ni] == 0 { comp_id[ni] = cid; q.push_back((nx, ny)); }
            }
        }
        sizes.push(sz);
    }
    let min_keep = (sizes.iter().copied().max().unwrap_or(0) / 16).max(4);
    for (i, &cid) in comp_id.iter().enumerate() {
        if cid > 0 && sizes[cid] < min_keep { fg[i] = false; }
    }
    for _ in 0..8 {
        let mut changed = false;
        let mut in_2x2 = vec![false; gw * gh];
        for y in 0..gh.saturating_sub(1) {
            for x in 0..gw.saturating_sub(1) {
                if fg[y * gw + x] && fg[y * gw + x + 1] && fg[(y + 1) * gw + x] && fg[(y + 1) * gw + x + 1] {
                    in_2x2[y * gw + x] = true; in_2x2[y * gw + x + 1] = true; in_2x2[(y + 1) * gw + x] = true; in_2x2[(y + 1) * gw + x + 1] = true;
                }
            }
        }
        for i in 0..(gw * gh) { if fg[i] && !in_2x2[i] { fg[i] = false; changed = true; } }
        for y in 0..gh.saturating_sub(1) {
            for x in 0..gw.saturating_sub(1) {
                let (a, b, c, d) = (fg[y * gw + x], fg[y * gw + x + 1], fg[(y + 1) * gw + x], fg[(y + 1) * gw + x + 1]);
                if a && d && !b && !c { fg[y * gw + x + 1] = true; fg[(y + 1) * gw + x] = true; changed = true; }
                else if !a && !d && b && c { fg[y * gw + x] = true; fg[(y + 1) * gw + x + 1] = true; changed = true; }
            }
        }
        if !changed { break; }
    }
    let fg_count = fg.iter().filter(|&&b| b).count();
    let foreground_coverage = fg_count as f32 / (gw * gh) as f32;

    // 4. Verbatim distance transform + smooth_masked
    fn edt1(f: &[f32], d: &mut [f32]) {
        let n = f.len();
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        let mut k = 0usize;
        z[0] = f32::NEG_INFINITY; z[1] = f32::INFINITY;
        for q in 1..n {
            let mut s;
            loop {
                let r = v[k];
                s = ((f[q] + (q * q) as f32) - (f[r] + (r * r) as f32)) / (2.0 * (q as f32 - r as f32));
                if s <= z[k] { if k == 0 { break; } k -= 1; } else { break; }
            }
            k += 1; v[k] = q; z[k] = s; z[k + 1] = f32::INFINITY;
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 { k += 1; }
            let dq = q as f32 - v[k] as f32;
            d[q] = dq * dq + f[v[k]];
        }
    }
    let (pw, ph) = (gw + 2, gh + 2);
    let mut buf = vec![0.0f32; pw * ph];
    for y in 0..gh { for x in 0..gw { if fg[y * gw + x] { buf[(y + 1) * pw + (x + 1)] = 1e12; } } }
    let mut col_in = vec![0.0f32; ph]; let mut col_out = vec![0.0f32; ph];
    for x in 0..pw {
        for y in 0..ph { col_in[y] = buf[y * pw + x]; }
        edt1(&col_in, &mut col_out);
        for y in 0..ph { buf[y * pw + x] = col_out[y]; }
    }
    let mut row_out = vec![0.0f32; pw];
    for y in 0..ph {
        edt1(&buf[y * pw..(y + 1) * pw], &mut row_out);
        buf[y * pw..(y + 1) * pw].copy_from_slice(&row_out);
    }
    let mut dist = vec![0.0f32; gw * gh];
    for y in 0..gh { for x in 0..gw { dist[y * gw + x] = buf[(y + 1) * pw + (x + 1)].max(0.0).sqrt(); } }
    let max_dist = dist.iter().copied().fold(0.0f32, f32::max).max(1.0);
    let mut norm_dist: Vec<f32> = dist.iter().zip(&fg).map(|(&d, &in_fg)| if in_fg { (d / max_dist).clamp(0.0, 1.0) } else { 0.0 }).collect();
    let smooth = |field: &mut [f32], passes: usize| {
        let mut tmp = field.to_vec();
        for _ in 0..passes {
            for y in 0..gh {
                for x in 0..gw {
                    let i = y * gw + x;
                    if !fg[i] { tmp[i] = 0.0; continue; }
                    let mut sum = field[i] * 2.0; let mut wt = 2.0;
                    for (nx, ny) in [(x > 0).then(|| (x - 1, y)), (x + 1 < gw).then(|| (x + 1, y)), (y > 0).then(|| (x, y - 1)), (y + 1 < gh).then(|| (x, y + 1))].into_iter().flatten() {
                        if fg[ny * gw + nx] { sum += field[ny * gw + nx]; }
                        wt += 1.0;
                    }
                    tmp[i] = sum / wt;
                }
            }
            field.copy_from_slice(&tmp);
        }
    };
    smooth(&mut norm_dist, 2);
    let lum: Vec<f32> = grid.iter().map(|p| (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0).collect();
    let mut low_pass = lum.clone();
    smooth(&mut low_pass, 4);

    // 5. Verbatim vertex grid, HashMap contour smoothing, mesh build
    let aspect = width as f32 / height as f32;
    let (base_h, base_w) = (2.0f32, 2.0f32 * aspect);
    let thick_ratio = if options.thickness_ratio.is_finite() { options.thickness_ratio.clamp(0.02, 2.0) } else { 0.25 };
    let max_depth = 0.5 * thick_ratio * base_h.max(base_w);
    let (vw, vh) = (gw + 1, gh + 1);
    let mut is_boundary = vec![false; vw * vh];
    let mut is_used = vec![false; vw * vh];
    for vy in 0..vh {
        for vx in 0..vw {
            let mut occ = 0u8;
            for dy in [0isize, -1] { for dx in [0isize, -1] {
                let (cx, cy) = (vx as isize + dx, vy as isize + dy);
                if cx >= 0 && cy >= 0 && (cx as usize) < gw && (cy as usize) < gh && fg[cy as usize * gw + cx as usize] { occ += 1; }
            }}
            let vi = vy * vw + vx;
            if occ > 0 { is_used[vi] = true; if occ < 4 { is_boundary[vi] = true; } }
        }
    }
    let mut vx_pos = vec![0.0f32; vw * vh];
    let mut vz_pos = vec![0.0f32; vw * vh];
    for vy in 0..vh { for vx in 0..vw { let vi = vy * vw + vx; vx_pos[vi] = (vx as f32 / gw as f32 - 0.5) * base_w; vz_pos[vi] = (0.5 - vy as f32 / gh as f32) * base_h; } }
    let cidx = |x: usize, y: usize| y * vw + x;
    let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
    for cy in 0..gh { for cx in 0..gw {
        if !fg[cy * gw + cx] { continue; }
        for (rim, a, b) in [
            (cx == 0 || !fg[cy * gw + cx - 1], cidx(cx, cy), cidx(cx, cy + 1)),
            (cx + 1 == gw || !fg[cy * gw + cx + 1], cidx(cx + 1, cy), cidx(cx + 1, cy + 1)),
            (cy == 0 || !fg[(cy - 1) * gw + cx], cidx(cx, cy), cidx(cx + 1, cy)),
            (cy + 1 == gh || !fg[(cy + 1) * gw + cx], cidx(cx, cy + 1), cidx(cx + 1, cy + 1)),
        ] { if rim { adj.entry(a).or_default().push(b); adj.entry(b).or_default().push(a); } }
    }}
    for lambda in [0.45f32, -0.32f32, 0.45f32, -0.32f32] {
        let old_x = vx_pos.to_vec(); let old_z = vz_pos.to_vec();
        for (&vi, nbrs) in &adj {
            if !is_boundary[vi] || nbrs.len() != 2 { continue; }
            vx_pos[vi] = old_x[vi] + lambda * (0.5 * (old_x[nbrs[0]] + old_x[nbrs[1]]) - old_x[vi]);
            vz_pos[vi] = old_z[vi] + lambda * (0.5 * (old_z[nbrs[0]] + old_z[nbrs[1]]) - old_z[vi]);
        }
    }
    let seeded_mod = |u: f32, v: f32, seed: u32| -> f32 {
        let hash2 = |ix: i32, iy: i32, s: u32| -> f32 {
            let mut h = (ix as u32).wrapping_mul(0x27d4_eb2d) ^ (iy as u32).wrapping_mul(0x1656_67b1) ^ s.wrapping_mul(0x9e37_79b9);
            h ^= h >> 15; h = h.wrapping_mul(0x85eb_ca6b); h ^= h >> 13;
            ((h & 0xffff) as f32 / 32767.5) - 1.0
        };
        let noise = |x: f32, y: f32, s: u32| -> f32 {
            let (ix, iy) = (x.floor() as i32, y.floor() as i32);
            let (fx, fy) = (x - ix as f32, y - iy as f32);
            let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
            let (a, b, c, d) = (hash2(ix, iy, s), hash2(ix + 1, iy, s), hash2(ix, iy + 1, s), hash2(ix + 1, iy + 1, s));
            (a * (1.0 - sx) + b * sx) * (1.0 - sy) + (c * (1.0 - sx) + d * sx) * sy
        };
        0.10 * noise(u * 3.5, v * 3.5, seed) + 0.05 * noise(u * 7.0 + 13.0, v * 7.0 + 7.0, seed.wrapping_add(101))
    };
    let mut front_depth = vec![0.0f32; vw * vh];
    let mut back_depth = vec![0.0f32; vw * vh];
    let mut vert_color = vec![[1.0f32; 4]; vw * vh];
    for vy in 0..vh { for vx in 0..vw {
        let vi = vy * vw + vx;
        if !is_used[vi] { continue; }
        let (mut d_sum, mut l_sum, mut lp_sum, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut rgb_sum = [0.0f32; 3];
        for dy in [0isize, -1] { for dx in [0isize, -1] {
            let (cx, cy) = (vx as isize + dx, vy as isize + dy);
            if cx >= 0 && cy >= 0 && (cx as usize) < gw && (cy as usize) < gh {
                let ci = cy as usize * gw + cx as usize;
                if fg[ci] {
                    d_sum += norm_dist[ci]; l_sum += lum[ci]; lp_sum += low_pass[ci];
                    let p = grid[ci];
                    rgb_sum[0] += p[0] as f32 / 255.0; rgb_sum[1] += p[1] as f32 / 255.0; rgb_sum[2] += p[2] as f32 / 255.0;
                    cnt += 1.0;
                }
            }
        }}
        if cnt > 0.0 { for c in 0..3 { vert_color[vi][c] = srgb_to_linear((rgb_sum[c] / cnt).clamp(0.0, 1.0)); } }
        let rim_depth = (max_depth * 0.035).max(1e-3);
        if is_boundary[vi] { front_depth[vi] = rim_depth; back_depth[vi] = rim_depth * 0.75; continue; }
        let dn = (d_sum / cnt.max(1.0)).clamp(0.0, 1.0);
        let l = l_sum / cnt.max(1.0);
        let lp = lp_sum / cnt.max(1.0);
        let hp = (l - lp).clamp(-0.5, 0.5);
        let inflate = (2.0 * dn - dn * dn).max(0.0).sqrt();
        let seed_mod = seeded_mod(vx as f32 / gw as f32, 1.0 - vy as f32 / gh as f32, options.take_seed);
        let sfs = 0.14 * (l - 0.5) + 0.22 * hp;
        front_depth[vi] = (inflate * max_depth * (1.0 + sfs + seed_mod).clamp(0.45, 1.55)).max(rim_depth * 1.1);
        back_depth[vi] = (inflate * max_depth * (0.70 + 0.35 * sfs - 0.5 * seed_mod).clamp(0.35, 1.25)).max(rim_depth * 0.85);
    }}
    let mut mesh = Mesh::new();
    let mut front_id = vec![u32::MAX; vw * vh];
    let mut back_id = vec![u32::MAX; vw * vh];
    let mut point_colors = Vec::new();
    let mut vert_uv = vec![Vec2::ZERO; vw * vh];
    for vy in 0..vh { for vx in 0..vw {
        let vi = vy * vw + vx;
        if !is_used[vi] { continue; }
        let (x, z) = (vx_pos[vi], vz_pos[vi]);
        vert_uv[vi] = Vec2::new((x / base_w + 0.5).clamp(0.0, 1.0), (z / base_h + 0.5).clamp(0.0, 1.0));
        front_id[vi] = mesh.add_vertex(Vec3::new(x, -front_depth[vi], z)); point_colors.push(vert_color[vi]);
        back_id[vi] = mesh.add_vertex(Vec3::new(x, back_depth[vi], z)); point_colors.push(vert_color[vi]);
    }}
    for cy in 0..gh { for cx in 0..gw {
        if !fg[cy * gw + cx] { continue; }
        let (tl, tr, bl, br) = (cidx(cx, cy), cidx(cx + 1, cy), cidx(cx, cy + 1), cidx(cx + 1, cy + 1));
        let f_tris = if (cx + cy) % 2 == 0 { [[bl, br, tr], [bl, tr, tl]] } else { [[bl, br, tl], [br, tr, tl]] };
        for tri in f_tris { mesh.faces.push(Face { verts: tri.map(|i| front_id[i]).to_vec(), uvs: tri.map(|i| vert_uv[i]).to_vec(), material: 0, smooth: true }); }
        let b_tris = if (cx + cy) % 2 == 0 { [[bl, tr, br], [bl, tl, tr]] } else { [[bl, tl, br], [tl, tr, br]] };
        for tri in b_tris { mesh.faces.push(Face { verts: tri.map(|i| back_id[i]).to_vec(), uvs: tri.map(|i| vert_uv[i]).to_vec(), material: 0, smooth: true }); }
        for (is_rim, a, b) in [
            (cy + 1 == gh || !fg[(cy + 1) * gw + cx], bl, br),
            (cx + 1 == gw || !fg[cy * gw + cx + 1], br, tr),
            (cy == 0 || !fg[(cy - 1) * gw + cx], tr, tl),
            (cx == 0 || !fg[cy * gw + cx - 1], tl, bl),
        ] {
            if !is_rim { continue; }
            let (fa, fb, ba, bb) = (front_id[a], front_id[b], back_id[a], back_id[b]);
            mesh.faces.push(Face { verts: vec![fa, ba, bb], uvs: vec![vert_uv[a], vert_uv[a], vert_uv[b]], material: 0, smooth: false });
            mesh.faces.push(Face { verts: vec![fa, bb, fb], uvs: vec![vert_uv[a], vert_uv[b], vert_uv[b]], material: 0, smooth: false });
            mesh.seams.insert(edge_key(fa, fb)); mesh.seams.insert(edge_key(ba, bb));
        }
    }}
    let col_idx = mesh.add_color_attribute("Col", AttrDomain::Point, [1.0; 4]);
    mesh.color_attributes[col_idx].data = point_colors;
    let b = mesh.bounds();
    if !b.is_empty() { let cen = b.center(); mesh.translate(Vec3::new(-cen.x, -cen.y, -b.min.z)); }
    if let Some(mm) = options.real_height_mm { print_prep::scale_to_height_mm(&mut mesh, mm); }

    // Verbatim build_bleed_texture (full-res powf + 6 full clones)
    let mut pixels = vec![[0.0f32; 4]; w * h];
    let mut valid = vec![false; w * h];
    for y in 0..h {
        let gy = (y * gh / h).min(gh - 1);
        for x in 0..w {
            let gx = (x * gw / w).min(gw - 1);
            let i = (y * w + x) * 4;
            pixels[y * w + x] = [srgb_to_linear(rgba[i] as f32 / 255.0), srgb_to_linear(rgba[i + 1] as f32 / 255.0), srgb_to_linear(rgba[i + 2] as f32 / 255.0), 1.0];
            valid[y * w + x] = fg[gy * gw + gx] && rgba[i + 3] >= 64;
        }
    }
    for _ in 0..6 {
        let prev_px = pixels.clone();
        let prev_ok = valid.clone();
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                let pi = y * w + x;
                if prev_ok[pi] { continue; }
                let mut sum = [0.0f32; 3]; let mut cnt = 0.0f32;
                for (nx, ny) in [(x > 0).then(|| (x - 1, y)), (x + 1 < w).then(|| (x + 1, y)), (y > 0).then(|| (x, y - 1)), (y + 1 < h).then(|| (x, y + 1))].into_iter().flatten() {
                    let ni = ny * w + nx;
                    if prev_ok[ni] { for c in 0..3 { sum[c] += prev_px[ni][c]; } cnt += 1.0; }
                }
                if cnt > 0.0 { pixels[pi] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt, 1.0]; valid[pi] = true; any = true; }
            }
        }
        if !any { break; }
    }
    PhotoMeshResult {
        mesh,
        texture: Image { name: "PhotoAlbedo".into(), width, height, pixels },
        foreground_coverage,
    }
}

/// Verbatim origin/master `eval.rs` semantics (O(N^2*L) `zone_nodes`, O(L) linear
/// `tree.links` scan + `Vec` alloc per socket, `HashMap` memo/overrides, per-call
/// `func::node_fn`, `fields`/`defaults`/`args` allocs) for apples-to-apples paired benchmark.
fn ref_eval_repeat_dag_math(tree: &NodeTree, zin: usize, zout: usize, out_si: usize, iters: i32) -> f32 {
    use sex_3d::geometry::field::{konst, Field};
    use sex_3d::geometry::func::{self, convert_to, value_to_val};

    let body: Vec<usize> = (0..tree.nodes.len())
        .filter(|&n| n != zin && tree.depends_on(n, zin))
        .collect();
    let mut memo: HashMap<usize, Vec<SocketValue>> = HashMap::new();
    let mut overrides: HashMap<usize, Vec<SocketValue>> = HashMap::new();
    fn eval_sock(
        tree: &NodeTree,
        ni: usize,
        si: usize,
        memo: &mut HashMap<usize, Vec<SocketValue>>,
        overrides: &HashMap<usize, Vec<SocketValue>>,
    ) -> SocketValue {
        let links: Vec<(usize, usize)> = tree
            .links
            .iter()
            .filter(|l| l.to_node == ni && l.to_socket == si && !l.muted)
            .map(|l| (l.from_node, l.from_socket))
            .collect();
        if let Some(&(fnode, fs)) = links.last() {
            if let Some(o) = overrides.get(&fnode) {
                return o.get(fs).cloned().unwrap_or_default();
            }
            if let Some(o) = memo.get(&fnode) {
                return o.get(fs).cloned().unwrap_or_default();
            }
            let node = &tree.nodes[fnode];
            let vals: Vec<SocketValue> = (0..node.inputs.len())
                .map(|k| eval_sock(tree, fnode, k, memo, overrides))
                .collect();
            let out = if let Some(f) = func::node_fn(node) {
                let fields: Vec<Field> = vals
                    .iter()
                    .zip(&node.inputs)
                    .map(|(v, s)| if matches!(v, SocketValue::Field(_)) { v.field() } else { konst(value_to_val(&s.value, s.ty)) })
                    .collect();
                let defaults: Vec<GeoVal> = node.outputs.iter().map(|s| value_to_val(&s.value, s.ty)).collect();
                let args: Vec<GeoVal> = fields.iter().map(|x| x.default_val()).collect();
                let res = f(&args);
                node.outputs
                    .iter()
                    .enumerate()
                    .map(|(k, s)| SocketValue::single(convert_to(res.get(k).copied().unwrap_or(defaults[k]), s.ty)))
                    .collect()
            } else {
                vec![SocketValue::None; node.outputs.len()]
            };
            let v = out.get(fs).cloned().unwrap_or_default();
            memo.insert(fnode, out);
            v
        } else {
            let s = &tree.nodes[ni].inputs[si];
            SocketValue::single(value_to_val(&s.value, s.ty))
        }
    }
    let mut state = SocketValue::single(GeoVal::Float(0.0));
    for it in 0..iters {
        let ov = vec![
            SocketValue::single(GeoVal::Int(it)),
            SocketValue::Geometry(Geometry::default()),
            state.clone(),
        ];
        overrides.insert(zin, ov);
        for n in &body {
            memo.remove(n);
        }
        state = eval_sock(tree, zout, out_si, &mut memo, &overrides);
    }
    state.val().f()
}

fn assert_img_close(label: &str, got: &[Px], want: &[Px], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut worst = 0usize;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        for c in 0..4 {
            let e = (a[c] - b[c]).abs();
            if e > max_err {
                max_err = e;
                worst = i;
            }
        }
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err} > {tol} at pixel {worst}: got={:?} want={:?}",
        got[worst],
        want[worst]
    );
}

// ---------------------------------------------------------------------------
// 1. Parity tests: Geometry Curves (`nodes_curve.rs`)

#[test]
fn parity_geometry_curves_nodes() {
    // A. CurveToMesh with multi-curve Bezier + cyclic profile + fill caps
    let curves = make_multi_curves(6, 8, BEZIER, false);
    let profile = geo_prim::curve_circle(10, 0.08);
    let mut t = geo_tree(
        &[("Curve", SocketType::Geometry), ("Profile", SocketType::Geometry)],
        &[("Mesh", SocketType::Geometry)],
    );
    let c2m = t.add("GeometryNodeCurveToMesh", [0.0, 0.0]).unwrap();
    t.nodes[c2m].set_input("Fill Caps", Value::Bool(true));
    t.link(0, "Curve", c2m, "Curve").unwrap();
    t.link(0, "Profile", c2m, "Profile Curve").unwrap();
    t.link(c2m, "Mesh", 1, "Mesh").unwrap();
    let got_mesh = evaluate_group(
        &t,
        vec![
            SocketValue::Geometry(Geometry::from_curves(curves.clone())),
            SocketValue::Geometry(Geometry::from_curves(profile.clone())),
        ],
        &EvalOptions::default(),
    )[0]
    .geometry()
    .mesh
    .unwrap();
    let ref_mesh = ref_curve_to_mesh(&curves, Some(&profile), &vec![1.0; curves.points_num()], true);
    assert_eq!(got_mesh.positions.len(), ref_mesh.positions.len());
    assert_eq!(got_mesh.faces.len(), ref_mesh.faces.len());
    assert_eq!(got_mesh.loose_edges, ref_mesh.loose_edges);
    for (a, b) in got_mesh.positions.iter().zip(&ref_mesh.positions) {
        assert!((*a - *b).length() < 1e-5, "CurveToMesh pos mismatch: {a:?} vs {b:?}");
    }
    for (fa, fb) in got_mesh.faces.iter().zip(&ref_mesh.faces) {
        assert_eq!(fa.verts, fb.verts);
    }

    // B. SampleCurve (use_all_curves = true, Value/Position/Tangent/Normal)
    let mut ts = geo_tree(&[("Curves", SocketType::Geometry)], &[("Points", SocketType::Geometry)]);
    let pts = ts.add("GeometryNodePoints", [0.0, 0.0]).unwrap();
    ts.nodes[pts].set_input("Count", Value::Int(64));
    let idx = ts.add("GeometryNodeInputIndex", [0.0, 0.0]).unwrap();
    let div = ts.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    ts.nodes[div].set_prop("operation", Prop::Enum("DIVIDE".into()));
    ts.nodes[div].set_input("Value_001", Value::Float(63.0));
    let sc = ts.add("GeometryNodeSampleCurve", [0.0, 0.0]).unwrap();
    ts.nodes[sc].set_prop("use_all_curves", Prop::Bool(true));
    let rad_in = ts.add("GeometryNodeInputRadius", [0.0, 0.0]).unwrap();
    let sp = ts.add("GeometryNodeSetPosition", [0.0, 0.0]).unwrap();
    let st_t = ts.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    ts.nodes[st_t].set_prop("data_type", Prop::Enum("FLOAT_VECTOR".into()));
    sex_3d::nodes::update_sockets(&mut ts.nodes[st_t]);
    ts.nodes[st_t].set_input("Name", Value::String("tan".into()));
    let st_n = ts.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    ts.nodes[st_n].set_prop("data_type", Prop::Enum("FLOAT_VECTOR".into()));
    sex_3d::nodes::update_sockets(&mut ts.nodes[st_n]);
    ts.nodes[st_n].set_input("Name", Value::String("nor".into()));
    let st_v = ts.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    ts.nodes[st_v].set_input("Name", Value::String("val".into()));
    ts.link(idx, "Index", div, "Value").unwrap();
    ts.link(0, "Curves", sc, "Curves").unwrap();
    ts.link(rad_in, "Radius", sc, "Value").unwrap();
    ts.link(div, "Value", sc, "Factor").unwrap();
    ts.link(pts, "Geometry", sp, "Geometry").unwrap();
    ts.link(sc, "Position", sp, "Position").unwrap();
    ts.link(sp, "Geometry", st_t, "Geometry").unwrap();
    ts.link(sc, "Tangent", st_t, "Value").unwrap();
    ts.link(st_t, "Geometry", st_n, "Geometry").unwrap();
    ts.link(sc, "Normal", st_n, "Value").unwrap();
    ts.link(st_n, "Geometry", st_v, "Geometry").unwrap();
    ts.link(sc, "Value", st_v, "Value").unwrap();
    ts.link(st_v, "Geometry", 1, "Points").unwrap();
    let out_pc = evaluate_group(
        &ts,
        vec![SocketValue::Geometry(Geometry::from_curves(curves.clone()))],
        &EvalOptions::default(),
    )[0]
    .geometry()
    .points
    .unwrap();
    let factors: Vec<f32> = (0..64).map(|i| i as f32 / 63.0).collect();
    let rad_vals = curves.point_vals("radius", GeoVal::Float(1.0));
    let (r_pos, r_tan, r_nor, r_val) = ref_sample_curve_all(&curves, &rad_vals, &factors);
    let got_tan = out_pc.attributes.get("tan").unwrap().data.to_vals();
    let got_nor = out_pc.attributes.get("nor").unwrap().data.to_vals();
    let got_val = out_pc.attributes.get("val").unwrap().data.to_vals();
    for i in 0..64 {
        assert!((out_pc.positions[i] - r_pos[i]).length() < 1e-4, "SampleCurve pos[{i}]");
        assert!((got_tan[i].v() - r_tan[i]).length() < 1e-4, "SampleCurve tan[{i}]");
        assert!((got_nor[i].v() - r_nor[i]).length() < 1e-4, "SampleCurve nor[{i}]");
        assert!((got_val[i].f() - r_val[i]).abs() < 1e-4, "SampleCurve val[{i}]");
    }

    // C. SubdivideCurve (Bezier sequential split parity)
    let bez = make_multi_curves(3, 6, BEZIER, true);
    let mut tsub = geo_tree(&[("Curve", SocketType::Geometry)], &[("Curve", SocketType::Geometry)]);
    let sub = tsub.add("GeometryNodeSubdivideCurve", [0.0, 0.0]).unwrap();
    tsub.nodes[sub].set_input("Cuts", Value::Int(4));
    tsub.link(0, "Curve", sub, "Curve").unwrap();
    tsub.link(sub, "Curve", 1, "Curve").unwrap();
    let sub_out = evaluate_group(
        &tsub,
        vec![SocketValue::Geometry(Geometry::from_curves(bez.clone()))],
        &EvalOptions::default(),
    )[0]
    .geometry()
    .curves
    .unwrap();
    let ref_sub_pos = ref_subdivide_bezier_positions(&bez, 4);
    assert_eq!(sub_out.positions.len(), ref_sub_pos.len());
    for (a, b) in sub_out.positions.iter().zip(&ref_sub_pos) {
        assert!((*a - *b).length() < 1e-5, "Subdivide Bezier mismatch: {a:?} vs {b:?}");
    }

    // D. FilletCurve (orthonormal arc plane parity)
    let poly = make_multi_curves(3, 8, POLY, true);
    let mut tfil = geo_tree(&[("Curve", SocketType::Geometry)], &[("Curve", SocketType::Geometry)]);
    let fil = tfil.add("GeometryNodeFilletCurve", [0.0, 0.0]).unwrap();
    tfil.nodes[fil].set_prop("mode", Prop::Enum("POLY".into()));
    tfil.nodes[fil].set_input("Radius", Value::Float(0.2));
    tfil.nodes[fil].set_input("Count", Value::Int(5));
    tfil.nodes[fil].set_input("Limit Radius", Value::Bool(true));
    tfil.link(0, "Curve", fil, "Curve").unwrap();
    tfil.link(fil, "Curve", 1, "Curve").unwrap();
    let fil_out = evaluate_group(
        &tfil,
        vec![SocketValue::Geometry(Geometry::from_curves(poly.clone()))],
        &EvalOptions::default(),
    )[0]
    .geometry()
    .curves
    .unwrap();
    let ref_fil_pos = ref_fillet_positions(&poly, 0.2, 5, true);
    assert_eq!(fil_out.positions.len(), ref_fil_pos.len());
    for (a, b) in fil_out.positions.iter().zip(&ref_fil_pos) {
        assert!((*a - *b).length() < 1e-4, "Fillet pos mismatch: {a:?} vs {b:?}");
    }

    // E. ResampleCurve + TrimCurve + CurveToPoints + PointsOfCurve
    let mut tr = geo_tree(&[("Curve", SocketType::Geometry)], &[("Curve", SocketType::Geometry)]);
    let rs = tr.add("GeometryNodeResampleCurve", [0.0, 0.0]).unwrap();
    tr.nodes[rs].set_input("Count", Value::Int(20));
    let trim = tr.add("GeometryNodeTrimCurve", [0.0, 0.0]).unwrap();
    tr.nodes[trim].set_input("Start", Value::Float(0.15));
    tr.nodes[trim].set_input("End", Value::Float(0.85));
    tr.link(0, "Curve", rs, "Curve").unwrap();
    tr.link(rs, "Curve", trim, "Curve").unwrap();
    tr.link(trim, "Curve", 1, "Curve").unwrap();
    let trimmed = evaluate_group(
        &tr,
        vec![SocketValue::Geometry(Geometry::from_curves(curves.clone()))],
        &EvalOptions::default(),
    )[0]
    .geometry()
    .curves
    .unwrap();
    assert_eq!(trimmed.curves_num(), curves.curves_num());
    for ci in 0..trimmed.curves_num() {
        let len_orig = curves.length(ci);
        let len_trim = trimmed.length(ci);
        assert!(len_trim > 0.55 * len_orig && len_trim < 0.80 * len_orig, "Trim length {len_trim} vs {len_orig}");
    }
}

// ---------------------------------------------------------------------------
// 2. Parity & Edge-Case tests: Geometry Node-Graph Eval (`eval.rs`)

#[test]
fn parity_and_edge_cases_geometry_eval() {
    // A. Repeat zone + Switch lazy branch skipping + multi-output mesh
    let mut t = geo_tree(&[], &[("Value", SocketType::Float), ("Geometry", SocketType::Geometry)]);
    let rin = t.add("GeometryNodeRepeatInput", [0.0, 0.0]).unwrap();
    let rout = t.add("GeometryNodeRepeatOutput", [0.0, 0.0]).unwrap();
    let id = sex_3d::nodes::geo_registry::add_zone_item(&mut t, rin, rout, "Acc", SocketType::Float);
    t.nodes[rin].set_input("Iterations", Value::Int(25));
    let add = t.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    t.link(rin, &id, add, "Value").unwrap();
    t.link(rin, "Iteration", add, "Value_001").unwrap();
    t.link(add, "Value", rout, &id).unwrap();
    t.link(rout, &id, 1, "Value").unwrap();

    // Switch selects a simple cube over a dense UV sphere (untaken branch should never matter).
    let cube = t.add("GeometryNodeMeshCube", [0.0, 0.0]).unwrap();
    let sphere = t.add("GeometryNodeMeshUVSphere", [0.0, 0.0]).unwrap();
    t.nodes[sphere].set_input("Segments", Value::Int(64));
    t.nodes[sphere].set_input("Rings", Value::Int(32));
    let sw = t.add("GeometryNodeSwitch", [0.0, 0.0]).unwrap();
    t.nodes[sw].set_prop("input_type", Prop::Enum("GEOMETRY".into()));
    sex_3d::nodes::update_sockets(&mut t.nodes[sw]);
    t.nodes[sw].set_input("Switch", Value::Bool(false));
    t.link(cube, "Mesh", sw, "False").unwrap();
    t.link(sphere, "Mesh", sw, "True").unwrap();
    t.link(sw, "Output", 1, "Geometry").unwrap();

    let out = evaluate_group(&t, Vec::new(), &EvalOptions::default());
    assert_eq!(out[0].val().f(), (0..25).sum::<i32>() as f32);
    let m = geometry_to_mesh(&out[1].geometry(), &|_| None);
    assert_eq!(m.positions.len(), 8);
    assert_eq!(m.faces.len(), 6);

    // B. Adversarial: Cyclic node graphs (2-node cycle + self-loop + out-of-bounds link)
    let mut cyc = geo_tree(&[], &[("Value", SocketType::Float)]);
    let a = cyc.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    let b = cyc.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    cyc.links.push(Link { from_node: a, from_socket: 0, to_node: b, to_socket: 0, muted: false });
    cyc.links.push(Link { from_node: b, from_socket: 0, to_node: a, to_socket: 0, muted: false });
    cyc.links.push(Link { from_node: a, from_socket: 0, to_node: a, to_socket: 1, muted: false });
    cyc.links.push(Link { from_node: 999, from_socket: 0, to_node: b, to_socket: 1, muted: false });
    cyc.links.push(Link { from_node: b, from_socket: 0, to_node: 1, to_socket: 0, muted: false });
    let cyc_out = evaluate_group(&cyc, Vec::new(), &EvalOptions::default());
    assert_eq!(cyc_out.len(), 1);
    assert!(cyc_out[0].val().f().is_finite());

    // C. Disconnected & empty node tree
    let empty = NodeTree::new("Empty", TreeKind::Geometry);
    assert!(evaluate_group(&empty, Vec::new(), &EvalOptions::default()).is_empty());

    // D. Simulation zone reset + scrub cache
    clear_simulation_cache();
    let mut sim = geo_tree(&[], &[("Val", SocketType::Float)]);
    sim.name = "ParitySim".into();
    let sin = sim.add("GeometryNodeSimulationInput", [0.0, 0.0]).unwrap();
    let sout = sim.add("GeometryNodeSimulationOutput", [0.0, 0.0]).unwrap();
    let sid = sex_3d::nodes::geo_registry::add_zone_item(&mut sim, sin, sout, "X", SocketType::Float);
    let m1 = sim.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    sim.nodes[m1].set_input("Value_001", Value::Float(1.0));
    sim.link(sin, &sid, m1, "Value").unwrap();
    sim.link(m1, "Value", sout, &sid).unwrap();
    sim.link(sout, &sid, 1, "Val").unwrap();
    let v5 = evaluate_group(&sim, Vec::new(), &EvalOptions { frame: 5.0, ..Default::default() })[0].val().f();
    let v3 = evaluate_group(&sim, Vec::new(), &EvalOptions { frame: 3.0, ..Default::default() })[0].val().f();
    assert!((v5 - 5.0).abs() < 1e-5 && (v3 - 3.0).abs() < 1e-5, "{v5} {v3}");
    clear_simulation_cache();
}

// ---------------------------------------------------------------------------
// 3. Parity tests: Compositor Filters (`compositor/filter.rs`)

#[test]
fn parity_compositor_filters() {
    let img = make_test_image(48, 36, 0xC0FFEE);
    let buf = Buf::from_image(&img);

    // 1. Gaussian blur
    let got_blur = run_comp_node(img.clone(), |t, im, co| {
        let bl = t.add("CompositorNodeBlur", [200.0, 0.0]).unwrap();
        t.nodes[bl].set_prop("filter_type", Prop::Enum("GAUSS".into()));
        t.nodes[bl].set_prop("size_x", Prop::Int(5));
        t.nodes[bl].set_prop("size_y", Prop::Int(3));
        t.link(im, "Image", bl, "Image").unwrap();
        t.link(bl, "Image", co, "Image").unwrap();
    });
    let want_blur = ref_convolve(&buf, &ref_kernel("GAUSS", 5.0), &ref_kernel("GAUSS", 3.0));
    assert_img_close("Blur GAUSS", &got_blur.pixels, &want_blur.px, 1e-5);

    // 2. Kuwahara (O(WH) f64 SAT vs O(WH r^2) reference)
    let got_kuw = run_comp_node(img.clone(), |t, im, co| {
        let k = t.add("CompositorNodeKuwahara", [200.0, 0.0]).unwrap();
        t.nodes[k].set_input("Size", Value::Float(4.0));
        t.link(im, "Image", k, "Image").unwrap();
        t.link(k, "Image", co, "Image").unwrap();
    });
    let want_kuw = ref_kuwahara(&buf, 4);
    assert_img_close("Kuwahara r=4", &got_kuw.pixels, &want_kuw.px, 2e-5);

    // 3. Dilate/Erode STEP (O(WH) van Herk vs O(WH r) reference) — both dilate and erode!
    for dist in [6i32, -5i32] {
        let got_de = run_comp_node(img.clone(), |t, im, co| {
            let de = t.add("CompositorNodeDilateErode", [200.0, 0.0]).unwrap();
            t.nodes[de].set_prop("mode", Prop::Enum("STEP".into()));
            t.nodes[de].set_prop("distance", Prop::Int(dist));
            t.link(im, "Image", de, "Mask").unwrap();
            t.link(de, "Mask", co, "Image").unwrap();
        });
        let want_de = ref_dilate_step(&buf, dist);
        // Compositor converts Color -> Float mask (average RGB) before Dilate/Erode
        let mask_buf = Buf {
            w: buf.w,
            h: buf.h,
            px: buf.px.iter().map(|p| { let m = (p[0] + p[1] + p[2]) / 3.0; [m, m, m, 1.0] }).collect(),
        };
        let want_de_mask = ref_dilate_step(&mask_buf, dist);
        let _ = want_de;
        assert_img_close(&format!("DilateErode STEP d={dist}"), &got_de.pixels, &want_de_mask.px, 1e-6);
    }

    // 4. Bilateral blur
    let got_bi = run_comp_node(img.clone(), |t, im, co| {
        let bi = t.add("CompositorNodeBilateralblur", [200.0, 0.0]).unwrap();
        t.nodes[bi].set_prop("iterations", Prop::Int(1));
        t.nodes[bi].set_prop("sigma_color", Prop::Float(0.25));
        t.nodes[bi].set_prop("sigma_space", Prop::Float(3.0));
        t.link(im, "Image", bi, "Image").unwrap();
        t.link(im, "Image", bi, "Determinator").unwrap();
        t.link(bi, "Image", co, "Image").unwrap();
    });
    let want_bi = ref_bilateral(&buf, 1, 0.25, 3.0);
    assert_img_close("Bilateral", &got_bi.pixels, &want_bi.px, 1e-5);

    // 5. Defocus (Circle + Hexagon)
    for (shape, sides) in [("CIRCLE", 0u32), ("HEXAGON", 6u32)] {
        let got_def = run_comp_node(img.clone(), |t, im, co| {
            let df = t.add("CompositorNodeDefocus", [200.0, 0.0]).unwrap();
            t.nodes[df].set_prop("bokeh", Prop::Enum(shape.into()));
            t.nodes[df].set_prop("use_zbuffer", Prop::Bool(false));
            t.nodes[df].set_prop("z_scale", Prop::Float(4.0));
            t.nodes[df].set_prop("blur_max", Prop::Float(5.0));
            t.nodes[df].set_prop("angle", Prop::Float(0.3));
            t.link(im, "Image", df, "Image").unwrap();
            t.link(im, "Image", df, "Z").unwrap();
            t.link(df, "Image", co, "Image").unwrap();
        });
        let z_buf = Buf {
            w: buf.w,
            h: buf.h,
            px: buf.px.iter().map(|p| { let m = (p[0] + p[1] + p[2]) / 3.0; [m, m, m, 1.0] }).collect(),
        };
        let want_def = ref_defocus(&buf, &z_buf, 5.0, 4.0, sides, 0.3);
        assert_img_close(&format!("Defocus {shape}"), &got_def.pixels, &want_def.px, 2e-5);
    }

    // 6. Directional blur (distance + zoom + spin)
    let got_dir = run_comp_node(img.clone(), |t, im, co| {
        let db = t.add("CompositorNodeDBlur", [200.0, 0.0]).unwrap();
        t.nodes[db].set_prop("iterations", Prop::Int(3));
        t.nodes[db].set_prop("distance", Prop::Float(0.08));
        t.nodes[db].set_prop("angle", Prop::Float(0.7));
        t.nodes[db].set_prop("zoom", Prop::Float(0.15));
        t.nodes[db].set_prop("spin", Prop::Float(0.25));
        t.link(im, "Image", db, "Image").unwrap();
        t.link(db, "Image", co, "Image").unwrap();
    });
    let want_dir = ref_directional_blur(&buf, 3, 0.08, 0.7, 0.15, 0.25);
    assert_img_close("DirectionalBlur", &got_dir.pixels, &want_dir.px, 2e-5);

    // 7. Filter 3x3 (SHARPEN + SOBEL)
    for kind in ["SHARPEN", "SOBEL"] {
        let got_f = run_comp_node(img.clone(), |t, im, co| {
            let fl = t.add("CompositorNodeFilter", [200.0, 0.0]).unwrap();
            t.nodes[fl].set_prop("filter_type", Prop::Enum(kind.into()));
            t.nodes[fl].set_input("Fac", Value::Float(0.75));
            t.link(im, "Image", fl, "Image").unwrap();
            t.link(fl, "Image", co, "Image").unwrap();
        });
        let want_f = ref_filter3x3(&buf, kind, 0.75);
        assert_img_close(&format!("Filter3x3 {kind}"), &got_f.pixels, &want_f.px, 1e-5);
    }
}

// ---------------------------------------------------------------------------
// 4. Parity tests: Photo-to-Mesh (`photo_to_mesh.rs`)

#[test]
fn parity_photo_to_mesh() {
    for (transparent, quality, seed) in [
        (false, PhotoMeshQuality::Draft, 11),
        (false, PhotoMeshQuality::Standard, 42),
        (true, PhotoMeshQuality::Standard, 7),
    ] {
        let (w, h) = (96u32, 72u32);
        let rgba = make_photo_rgba(w, h, transparent, seed);
        let opts = PhotoMeshOptions {
            quality,
            take_seed: seed,
            thickness_ratio: 0.28,
            real_height_mm: Some(60.0),
        };
        let got = photo_to_mesh(w, h, &rgba, opts).expect("optimized photo_to_mesh");
        let want = ref_photo_to_mesh(w, h, &rgba, opts);

        assert_eq!(got.mesh.positions.len(), want.mesh.positions.len());
        assert_eq!(got.mesh.faces.len(), want.mesh.faces.len());
        assert_eq!(got.mesh.seams.len(), want.mesh.seams.len());
        assert!((got.foreground_coverage - want.foreground_coverage).abs() < 1e-6);
        for (a, b) in got.mesh.positions.iter().zip(&want.mesh.positions) {
            assert!((*a - *b).length() < 1e-5, "pos mismatch: {a:?} vs {b:?}");
        }
        for (fa, fb) in got.mesh.faces.iter().zip(&want.mesh.faces) {
            assert_eq!(fa.verts, fb.verts);
        }
        assert_img_close("photo_to_mesh texture", &got.texture.pixels, &want.texture.pixels, 1e-6);
        let rep = print_prep::inspect_manifold(&got.mesh);
        assert!(rep.is_watertight, "must remain watertight: {rep:?}");
    }
}

// ---------------------------------------------------------------------------
// 5. Adversarial & Edge-case tests across all 4 modules

#[test]
fn edge_cases_curves_compositor_and_photo_to_mesh() {
    // --- Curves edge cases ---
    let mut empty_c = Curves::default();
    empty_c.offsets.push(0); // 1 curve with 0 points
    let mut two_pt = Curves::default();
    two_pt.add_curve(&[Vec3::ZERO, Vec3::X], POLY, false);
    two_pt.add_curve(&[Vec3::ZERO, Vec3::ZERO, Vec3::X], POLY, true); // degenerate repeated point!

    for c_in in [Curves::default(), empty_c.clone(), two_pt.clone()] {
        // CurveToMesh with empty profile curve (used to divide-by-zero panic!)
        let mut t = geo_tree(&[("C", SocketType::Geometry), ("P", SocketType::Geometry)], &[("M", SocketType::Geometry)]);
        let c2m = t.add("GeometryNodeCurveToMesh", [0.0, 0.0]).unwrap();
        t.nodes[c2m].set_input("Fill Caps", Value::Bool(true));
        t.link(0, "C", c2m, "Curve").unwrap();
        t.link(0, "P", c2m, "Profile Curve").unwrap();
        t.link(c2m, "Mesh", 1, "M").unwrap();
        let _ = evaluate_group(
            &t,
            vec![
                SocketValue::Geometry(Geometry::from_curves(c_in.clone())),
                SocketValue::Geometry(Geometry::from_curves(empty_c.clone())),
            ],
            &EvalOptions::default(),
        );

        // Fillet with NaN radius + degenerate repeated vertex
        let mut tf = geo_tree(&[("C", SocketType::Geometry)], &[("C", SocketType::Geometry)]);
        let fil = tf.add("GeometryNodeFilletCurve", [0.0, 0.0]).unwrap();
        tf.nodes[fil].set_input("Radius", Value::Float(f32::NAN));
        tf.link(0, "C", fil, "Curve").unwrap();
        tf.link(fil, "Curve", 1, "C").unwrap();
        let fout = evaluate_group(&tf, vec![SocketValue::Geometry(Geometry::from_curves(c_in.clone()))], &EvalOptions::default())[0].geometry().curves.unwrap();
        assert!(fout.positions.iter().all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite()));

        // Trim with NaN Start/End
        let mut tt = geo_tree(&[("C", SocketType::Geometry)], &[("C", SocketType::Geometry)]);
        let tr = tt.add("GeometryNodeTrimCurve", [0.0, 0.0]).unwrap();
        tt.nodes[tr].set_input("Start", Value::Float(f32::NAN));
        tt.nodes[tr].set_input("End", Value::Float(f32::INFINITY));
        tt.link(0, "C", tr, "Curve").unwrap();
        tt.link(tr, "Curve", 1, "C").unwrap();
        let tout = evaluate_group(&tt, vec![SocketValue::Geometry(Geometry::from_curves(c_in.clone()))], &EvalOptions::default())[0].geometry().curves.unwrap();
        assert!(tout.positions.iter().all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite()));
    }

    // --- Compositor edge cases: 0x0, 1x1, and NaN/Inf pixels & params ---
    let img_0x0 = Image { name: "Empty".into(), width: 0, height: 0, pixels: Vec::new() };
    let img_1x1 = Image { name: "One".into(), width: 1, height: 1, pixels: vec![[0.5, 0.25, 0.75, 1.0]] };
    let mut img_nan = make_test_image(12, 10, 99);
    img_nan.pixels[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    img_nan.pixels[17] = [f32::NAN, 0.5, 0.5, 0.0];

    for test_img in [img_0x0, img_1x1, img_nan] {
        for idname in [
            "CompositorNodeBlur",
            "CompositorNodeBilateralblur",
            "CompositorNodeKuwahara",
            "CompositorNodeDilateErode",
            "CompositorNodeDefocus",
            "CompositorNodeDBlur",
            "CompositorNodeFilter",
            "CompositorNodeDespeckle",
            "CompositorNodeAntiAliasing",
            "CompositorNodeTonemap",
            "CompositorNodeKeying",
            "CompositorNodeSunBeams",
            "CompositorNodeInpaint",
            "CompositorNodeNormalize",
        ] {
            let mut scene = Scene::new();
            let (w, h) = (test_img.width as usize, test_img.height as usize);
            scene.images.push(test_img.clone());
            let mut tree = NodeTree::new("EdgeComp", TreeKind::Compositor);
            let im = tree.add("CompositorNodeImage", [0.0, 0.0]).unwrap();
            tree.nodes[im].set_prop("image", Prop::Id(Some(0)));
            let nd = tree.add(idname, [200.0, 0.0]).unwrap();
            if idname == "CompositorNodeDilateErode" {
                tree.nodes[nd].set_prop("distance", Prop::Int(3));
            } else if idname == "CompositorNodeKuwahara" {
                tree.nodes[nd].set_input("Size", Value::Float(2.0));
            } else if idname == "CompositorNodeInpaint" {
                tree.nodes[nd].set_prop("distance", Prop::Int(3));
            } else if idname == "CompositorNodeSunBeams" {
                tree.nodes[nd].set_prop("ray_length", Prop::Float(0.2));
            }
            let co = tree.add("CompositorNodeComposite", [400.0, 0.0]).unwrap();
            let in_sock = if idname == "CompositorNodeDilateErode" {
                "Mask"
            } else if idname == "CompositorNodeNormalize" {
                "Value"
            } else {
                "Image"
            };
            let out_sock = if idname == "CompositorNodeDilateErode" {
                "Mask"
            } else if idname == "CompositorNodeNormalize" {
                "Value"
            } else {
                "Image"
            };
            tree.link(im, "Image", nd, in_sock).unwrap();
            tree.link(nd, out_sock, co, "Image").unwrap();
            let mut ctx = Context::new(&scene, None, (w.max(1), h.max(1)));
            ctx.threads = 1;
            let res = composite(&tree, &ctx);
            assert!(res.composite.is_some(), "failed on {idname} ({w}x{h})");
        }
    }

    // --- Photo-to-mesh edge cases ---
    // 1x1 opaque photo (uniform color fallback)
    let r1 = photo_to_mesh(1, 1, &[120, 80, 60, 255], PhotoMeshOptions {
        quality: PhotoMeshQuality::Draft,
        take_seed: 0,
        thickness_ratio: f32::NAN,
        real_height_mm: Some(f32::NAN),
    })
    .expect("1x1 photo");
    assert!(print_prep::inspect_manifold(&r1.mesh).is_watertight);

    // Extreme aspect ratio (12 x 64)
    let tall = make_photo_rgba(12, 64, false, 123);
    let rt = photo_to_mesh(12, 64, &tall, PhotoMeshOptions { quality: PhotoMeshQuality::Draft, ..Default::default() }).expect("tall photo");
    assert!(print_prep::inspect_manifold(&rt.mesh).is_watertight);

    // Noisy checkerboard alpha (tests 2x2 manifold pinch resolution)
    let mut chk = vec![0u8; 32 * 32 * 4];
    for y in 0..32 {
        for x in 0..32 {
            let i = (y * 32 + x) * 4;
            let on = ((x / 2) + (y / 2)) % 2 == 0 || (x >= 8 && x < 24 && y >= 8 && y < 24);
            chk[i] = 180;
            chk[i + 1] = 120;
            chk[i + 2] = 90;
            chk[i + 3] = if on { 255 } else { 0 };
        }
    }
    let rc = photo_to_mesh(32, 32, &chk, PhotoMeshOptions { quality: PhotoMeshQuality::Draft, ..Default::default() }).expect("noisy checkerboard");
    assert!(print_prep::inspect_manifold(&rc.mesh).is_watertight);
}

// ---------------------------------------------------------------------------
// 6. Paired `--release` Wall-Clock Microbenchmarks (no brittle speedup asserts!)

#[test]
fn bench_nodes_comp_photo_suite() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 1 } else { 5 };

    // 1. CurveToMesh (many curves x profile sweep)
    let (n_curves, n_pts, prof_res) = if is_debug { (8, 8, 6) } else { (80, 16, 12) };
    let curves = make_multi_curves(n_curves, n_pts, BEZIER, false);
    let profile = geo_prim::curve_circle(prof_res, 0.05);
    let scale_ones = vec![1.0f32; curves.points_num()];
    let mut tc2m = geo_tree(&[("C", SocketType::Geometry), ("P", SocketType::Geometry)], &[("M", SocketType::Geometry)]);
    let c2m = tc2m.add("GeometryNodeCurveToMesh", [0.0, 0.0]).unwrap();
    tc2m.nodes[c2m].set_input("Fill Caps", Value::Bool(true));
    tc2m.link(0, "C", c2m, "Curve").unwrap();
    tc2m.link(0, "P", c2m, "Profile Curve").unwrap();
    tc2m.link(c2m, "Mesh", 1, "M").unwrap();
    let c2m_in = vec![
        SocketValue::Geometry(Geometry::from_curves(curves.clone())),
        SocketValue::Geometry(Geometry::from_curves(profile.clone())),
    ];
    let (b_c2m, o_c2m) = bench_pair(
        trials,
        || ref_curve_to_mesh(&curves, Some(&profile), &scale_ones, true).positions.len(),
        || evaluate_group(&tc2m, c2m_in.clone(), &EvalOptions::default())[0].geometry().mesh.unwrap().positions.len(),
    );

    // 2. SampleCurve (multi-curve use_all_curves, 4 outputs)
    let n_samp = if is_debug { 32 } else { 2048 };
    let samp_factors: Vec<f32> = (0..n_samp).map(|i| i as f32 / (n_samp - 1).max(1) as f32).collect();
    let rad_vals = curves.point_vals("radius", GeoVal::Float(1.0));
    let mut tsc = geo_tree(&[("C", SocketType::Geometry)], &[("P", SocketType::Geometry)]);
    let pts = tsc.add("GeometryNodePoints", [0.0, 0.0]).unwrap();
    tsc.nodes[pts].set_input("Count", Value::Int(n_samp as i32));
    let idx = tsc.add("GeometryNodeInputIndex", [0.0, 0.0]).unwrap();
    let div = tsc.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    tsc.nodes[div].set_prop("operation", Prop::Enum("DIVIDE".into()));
    tsc.nodes[div].set_input("Value_001", Value::Float((n_samp - 1).max(1) as f32));
    let sc = tsc.add("GeometryNodeSampleCurve", [0.0, 0.0]).unwrap();
    tsc.nodes[sc].set_prop("use_all_curves", Prop::Bool(true));
    let rad_in = tsc.add("GeometryNodeInputRadius", [0.0, 0.0]).unwrap();
    let sp = tsc.add("GeometryNodeSetPosition", [0.0, 0.0]).unwrap();
    let st_t = tsc.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    tsc.nodes[st_t].set_prop("data_type", Prop::Enum("FLOAT_VECTOR".into()));
    sex_3d::nodes::update_sockets(&mut tsc.nodes[st_t]);
    tsc.nodes[st_t].set_input("Name", Value::String("t".into()));
    let st_n = tsc.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    tsc.nodes[st_n].set_prop("data_type", Prop::Enum("FLOAT_VECTOR".into()));
    sex_3d::nodes::update_sockets(&mut tsc.nodes[st_n]);
    tsc.nodes[st_n].set_input("Name", Value::String("n".into()));
    let st_v = tsc.add("GeometryNodeStoreNamedAttribute", [0.0, 0.0]).unwrap();
    tsc.nodes[st_v].set_input("Name", Value::String("v".into()));
    tsc.link(idx, "Index", div, "Value").unwrap();
    tsc.link(0, "C", sc, "Curves").unwrap();
    tsc.link(rad_in, "Radius", sc, "Value").unwrap();
    tsc.link(div, "Value", sc, "Factor").unwrap();
    tsc.link(pts, "Geometry", sp, "Geometry").unwrap();
    tsc.link(sc, "Position", sp, "Position").unwrap();
    tsc.link(sp, "Geometry", st_t, "Geometry").unwrap();
    tsc.link(sc, "Tangent", st_t, "Value").unwrap();
    tsc.link(st_t, "Geometry", st_n, "Geometry").unwrap();
    tsc.link(sc, "Normal", st_n, "Value").unwrap();
    tsc.link(st_n, "Geometry", st_v, "Geometry").unwrap();
    tsc.link(sc, "Value", st_v, "Value").unwrap();
    tsc.link(st_v, "Geometry", 1, "P").unwrap();
    let sc_in = vec![SocketValue::Geometry(Geometry::from_curves(curves.clone()))];
    let (b_sc, o_sc) = bench_pair(
        trials,
        || ref_sample_curve_all(&curves, &rad_vals, &samp_factors).0.len(),
        || evaluate_group(&tsc, sc_in.clone(), &EvalOptions::default())[0].geometry().points.unwrap().positions.len(),
    );

    // 3. Compositor filters (Scene + NodeTree hoisted out of timed loop)
    let (cw, ch) = if is_debug { (32, 32) } else { (256, 256) };
    let cimg = make_test_image(cw, ch, 0xBEEF);
    let cbuf = Buf::from_image(&cimg);
    let mut cscene = Scene::new();
    cscene.images.push(cimg.clone());
    let mut cctx = Context::new(&cscene, None, (cw, ch));
    cctx.threads = 1;
    let build_comp = |setup: &dyn Fn(&mut NodeTree, usize, usize)| -> NodeTree {
        let mut t = NodeTree::new("BenchComp", TreeKind::Compositor);
        let im = t.add("CompositorNodeImage", [0.0, 0.0]).unwrap();
        t.nodes[im].set_prop("image", Prop::Id(Some(0)));
        t.nodes[im].set_prop("use_straight_alpha_output", Prop::Bool(true));
        let co = t.add("CompositorNodeComposite", [400.0, 0.0]).unwrap();
        setup(&mut t, im, co);
        t
    };

    let t_kuw = build_comp(&|t, im, co| {
        let k = t.add("CompositorNodeKuwahara", [200.0, 0.0]).unwrap();
        t.nodes[k].set_input("Size", Value::Float(8.0));
        t.link(im, "Image", k, "Image").unwrap();
        t.link(k, "Image", co, "Image").unwrap();
    });
    let (b_kuw, o_kuw) = bench_pair(
        trials,
        || ref_kuwahara(&cbuf, 8).px[0][0],
        || composite(&t_kuw, &cctx).composite.unwrap().pixels[0][0],
    );

    let t_de = build_comp(&|t, im, co| {
        let de = t.add("CompositorNodeDilateErode", [200.0, 0.0]).unwrap();
        t.nodes[de].set_prop("mode", Prop::Enum("STEP".into()));
        t.nodes[de].set_prop("distance", Prop::Int(16));
        t.link(im, "Image", de, "Mask").unwrap();
        t.link(de, "Mask", co, "Image").unwrap();
    });
    let (b_de, o_de) = bench_pair(
        trials,
        || ref_dilate_step(&cbuf, 16).px[0][0],
        || composite(&t_de, &cctx).composite.unwrap().pixels[0][0],
    );

    let t_blur = build_comp(&|t, im, co| {
        let bl = t.add("CompositorNodeBlur", [200.0, 0.0]).unwrap();
        t.nodes[bl].set_prop("filter_type", Prop::Enum("GAUSS".into()));
        t.nodes[bl].set_prop("size_x", Prop::Int(12));
        t.nodes[bl].set_prop("size_y", Prop::Int(12));
        t.link(im, "Image", bl, "Image").unwrap();
        t.link(bl, "Image", co, "Image").unwrap();
    });
    let (b_blur, o_blur) = bench_pair(
        trials,
        || ref_convolve(&cbuf, &ref_kernel("GAUSS", 12.0), &ref_kernel("GAUSS", 12.0)).px[0][0],
        || composite(&t_blur, &cctx).composite.unwrap().pixels[0][0],
    );

    let t_bi = build_comp(&|t, im, co| {
        let bi = t.add("CompositorNodeBilateralblur", [200.0, 0.0]).unwrap();
        t.nodes[bi].set_prop("iterations", Prop::Int(1));
        t.nodes[bi].set_prop("sigma_color", Prop::Float(0.3));
        t.nodes[bi].set_prop("sigma_space", Prop::Float(4.0));
        t.link(im, "Image", bi, "Image").unwrap();
        t.link(im, "Image", bi, "Determinator").unwrap();
        t.link(bi, "Image", co, "Image").unwrap();
    });
    let (b_bi, o_bi) = bench_pair(
        trials,
        || ref_bilateral(&cbuf, 1, 0.3, 4.0).px[0][0],
        || composite(&t_bi, &cctx).composite.unwrap().pixels[0][0],
    );

    let t_def = build_comp(&|t, im, co| {
        let df = t.add("CompositorNodeDefocus", [200.0, 0.0]).unwrap();
        t.nodes[df].set_prop("bokeh", Prop::Enum("HEXAGON".into()));
        t.nodes[df].set_prop("use_zbuffer", Prop::Bool(false));
        t.nodes[df].set_prop("z_scale", Prop::Float(8.0));
        t.nodes[df].set_prop("blur_max", Prop::Float(8.0));
        t.nodes[df].set_prop("angle", Prop::Float(0.2));
        t.link(im, "Image", df, "Image").unwrap();
        t.link(im, "Image", df, "Z").unwrap();
        t.link(df, "Image", co, "Image").unwrap();
    });
    let (b_def, o_def) = bench_pair(
        trials,
        || ref_defocus(&cbuf, &cbuf, 8.0, 8.0, 6, 0.2).px[0][0],
        || composite(&t_def, &cctx).composite.unwrap().pixels[0][0],
    );

    // 4. Node-graph Repeat Zone + DAG evaluation (eval.rs)
    let (chain_len, rep_iters) = if is_debug { (8usize, 10i32) } else { (64usize, 200i32) };
    let mut trep = geo_tree(&[], &[("Value", SocketType::Float)]);
    let rin = trep.add("GeometryNodeRepeatInput", [0.0, 0.0]).unwrap();
    let rout = trep.add("GeometryNodeRepeatOutput", [0.0, 0.0]).unwrap();
    let rid = sex_3d::nodes::geo_registry::add_zone_item(&mut trep, rin, rout, "Sum", SocketType::Float);
    trep.nodes[rin].set_input("Iterations", Value::Int(rep_iters));
    let mut prev = rin;
    let mut prev_sock = rid.clone();
    for _ in 0..chain_len {
        let m = trep.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
        trep.nodes[m].set_input("Value_001", Value::Float(1.0));
        trep.link(prev, &prev_sock, m, "Value").unwrap();
        prev = m;
        prev_sock = "Value".into();
    }
    trep.link(prev, &prev_sock, rout, &rid).unwrap();
    trep.link(rout, &rid, 1, "Value").unwrap();
    let out_si = trep.nodes[rout].input(&rid).unwrap();
    let ref_rep_val = ref_eval_repeat_dag_math(&trep, rin, rout, out_si, rep_iters);
    let opt_rep_val = evaluate_group(&trep, Vec::new(), &EvalOptions::default())[0].val().f();
    assert!((opt_rep_val - ref_rep_val).abs() < 1e-3, "Repeat DAG parity: {opt_rep_val} vs {ref_rep_val}");
    let (b_ev, o_ev) = bench_pair(
        trials,
        || ref_eval_repeat_dag_math(&trep, rin, rout, out_si, rep_iters),
        || evaluate_group(&trep, Vec::new(), &EvalOptions::default())[0].val().f(),
    );

    // 5. Photo-to-Mesh (512x512 in release, 48x48 in debug)
    let (pw, ph, pqual) = if is_debug {
        (48u32, 48u32, PhotoMeshQuality::Draft)
    } else {
        (512u32, 512u32, PhotoMeshQuality::Standard)
    };
    let prgba = make_photo_rgba(pw, ph, false, 77);
    let popts = PhotoMeshOptions { quality: pqual, take_seed: 7, ..Default::default() };
    let (b_p2m, o_p2m) = bench_pair(
        trials,
        || ref_photo_to_mesh(pw, ph, &prgba, popts).mesh.faces.len(),
        || photo_to_mesh(pw, ph, &prgba, popts).unwrap().mesh.faces.len(),
    );

    println!("\n=== Wave 11 sex-3d nodes_curve / eval / compositor::filter / photo_to_mesh ({}) ===", if is_debug { "debug" } else { "release" });
    println!("| Benchmark | Baseline (ms) | Optimized (ms) | Speedup |");
    println!("|---|---:|---:|---:|");
    for (name, b, o) in [
        ("CurveToMesh (sweep)", b_c2m, o_c2m),
        ("SampleCurve (all curves, 4 outs)", b_sc, o_sc),
        ("Eval RepeatZone DAG (64 nodes x 200)", b_ev, o_ev),
        ("Compositor Kuwahara r=8", b_kuw, o_kuw),
        ("Compositor Dilate/Erode STEP r=16", b_de, o_de),
        ("Compositor Gaussian Blur r=12", b_blur, o_blur),
        ("Compositor Bilateral r=5", b_bi, o_bi),
        ("Compositor Defocus HEXAGON r=8", b_def, o_def),
        ("PhotoToMesh (Standard 512x512)", b_p2m, o_p2m),
    ] {
        println!("| {name} | {b:.3} | {o:.3} | {:.2}x |", b / o.max(1e-6));
    }
}
