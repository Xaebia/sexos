// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The ray tracing cores (NVIDIA's TTU) as the simulator has them: they walk the tree that
//! `rays.rs` writes, in the layout seen on the RTX 3070. What a session goes on with is
//! this model's own business, as the shader only hands it back.

use super::Gpu;

pub(crate) type Slots = [[u32; 4]; 64];

/// Something a ray meets: what the cores report for it.
struct Met {
    t: f64,
    /// Slot 0x30 but for the bit that asks the shader.
    hit: [u32; 4],
    instance: u32,
    is_box: bool,
}

struct Ray {
    o: [f64; 3],
    d: [f64; 3],
    tmin: f64,
    tmax: f64,
    /// Control bits: 0x10 skips back faces, 0x20 front ones.
    skip: u32,
}

/// How far down a tree may go.
const DEPTH: u32 = 40;

pub(crate) fn go(gpu: &Gpu, s: &mut Slots) {
    let f = |w: u32| f64::from(f32::from_bits(w));
    let xyz = |w: [u32; 4]| [f(w[0]), f(w[1]), f(w[2])];
    let (control, how) = (s[0][0], s[8][1]);
    let ray = Ray { o: xyz(s[4]), d: xyz(s[5]), tmin: f(s[4][3]), tmax: f(s[5][3]), skip: control & 0x30 };
    assert_eq!((control & 0xff_ff0f, how & !0x33), (0x0003_0207, 0x5040_0400), "control words");
    assert_eq!((s[8][0], s[0][1]), (control ^ 0x600, how | 0x5_5000), "control words");
    // Going on: the root and how many answers have gone out.
    let started = s[0x20] != [0; 4];
    let (root, skip) = if started { (s[0x20], 0) } else { (s[0x18], s[0x10][0] as usize) };
    assert_eq!(root[1] >> 28, 1, "the root's tag");
    let root_at = u64::from(root[1] & 0xfff_ffff) << 32 | u64::from(root[0]);
    let mut met = Vec::new();
    node(gpu, root_at, &ray, None, 0, &mut met);
    s[0x30] = [!0; 4];
    s[0x38] = [0; 4];
    let ask = how & 2 != 0;
    let far = |m: &&(usize, Met)| m.1.t > ray.tmin && m.1.t < ray.tmax || m.1.is_box;
    let mut left = met.into_iter().enumerate().collect::<Vec<_>>();
    left.retain(|m| m.0 >= skip && far(&m));
    // Boxes are always the shader's; triangles too if it asked for them, and otherwise
    // only the nearest one comes out, or the first.
    let pick = left.iter().position(|m| m.1.is_box || ask || control & 0x80 != 0);
    let pick = pick.or_else(|| (0..left.len()).min_by(|&a, &b| left[a].1.t.total_cmp(&left[b].1.t)));
    let Some(k) = pick else { return };
    let (n, m) = &left[k];
    let mut hit = m.hit;
    if ask && !m.is_box {
        hit[1] |= 1 << 31;
    }
    s[0x30] = hit;
    s[0x32] = [0, m.instance, 0, 0];
    // An RTX 3070 has nothing left to go on with once it has settled a triangle itself.
    if ask || m.is_box {
        s[0x38] = [*n as u32 + 1, 0x0240_0800, 0, 0];
        s[0x3c] = root;
    }
}

fn node(gpu: &Gpu, at: u64, ray: &Ray, inside: Option<(u32, &Ray)>, depth: u32, met: &mut Vec<Met>) {
    assert!(at % 128 == 0 && depth < DEPTH, "node at {at:#x}, {depth} down");
    let w: Vec<u32> = (0..32).map(|k| gpu.r32(at + 4 * k)).collect();
    assert_ne!(w[7], 0, "0xe0000034");
    let (o, d) = inside.map_or((ray.o, ray.d), |i| (i.1.o, i.1.d));
    let kind = w[0] & 0xff;
    let (mut leaf, mut child) = (0u64, at + u64::from(w[7]) * 128);
    let relative = at.wrapping_add_signed((((u64::from(w[5]) << 32 | u64::from(w[4])) << 15) as i64) >> 15);
    let absolute = (u64::from(w[5] & 0x1_ffff) << 32 | u64::from(w[4])) << 3;
    for c in w[8..].chunks(2) {
        if c == [0, 0] {
            continue;
        }
        let q = [c[0] & 0xff, c[0] >> 8 & 0xff, c[0] >> 16 & 0xff, c[0] >> 24, c[1] & 0xff, c[1] >> 8 & 0xff];
        // All along the ray, so that a shorter one counts the same answers.
        let (mut t0, mut t1, mut out) = (ray.tmin, f64::MAX, false);
        for k in 0..3 {
            let step = 2f64.powi((w[0] >> (8 + 8 * k) & 0xff) as i32 - 135);
            let start = f64::from(f32::from_bits(w[1 + k]));
            let (lo, hi) = (start + f64::from(q[2 * k]) * step - o[k], start + f64::from(q[2 * k + 1] + 1) * step - o[k]);
            if d[k] == 0.0 {
                out |= lo > 0.0 || hi < 0.0;
            } else {
                t0 = t0.max((lo / d[k]).min(hi / d[k]));
                t1 = t1.min((lo / d[k]).max(hi / d[k]));
            }
        }
        let hit = !out && t0 <= t1 + 1e-6 * t1.abs();
        let me = leaf;
        match c[1] >> 24 {
            0 => {
                if hit {
                    // A parent and a place among its children that lead back here.
                    assert_eq!(child.wrapping_add_signed(i64::from(gpu.r32(child + 24) as i32) * 128), at, "a child's parent");
                    node(gpu, child, ray, inside, depth + 1, met);
                }
                child += 128;
                continue;
            }
            0x01 => assert_eq!(kind, 0x60, "a block of triangles"),
            0x41 => assert!(matches!(kind, 0 | 0xa0), "a leaf"),
            t => panic!("child of type {t:#x}"),
        }
        leaf += 1;
        if !hit {
            continue;
        }
        let instance = inside.map_or(0, |i| i.0);
        match kind {
            0x60 => triangle(gpu, relative + me * 128, inside.expect("an instance around it"), met),
            0 => met.push(Met { t: 0.0, hit: { let a = absolute / 8 + me; [a as u32, (a >> 32) as u32, 0, 0xa000_0001] }, instance, is_box: true }),
            _ => {
                assert!(inside.is_none(), "an instance in an instance");
                let l: Vec<u32> = (0..16).map(|k| gpu.r32(relative + me * 64 + 4 * k)).collect();
                let m = |r: usize, k: usize| f64::from(f32::from_bits(l[4 + 4 * r + k]));
                let turn = |v: [f64; 3], w: f64| [0, 1, 2].map(|r| m(r, 0) * v[0] + m(r, 1) * v[1] + m(r, 2) * v[2] + m(r, 3) * w);
                let there = Ray { o: turn(ray.o, 1.0), d: turn(ray.d, 0.0), ..*ray };
                let before = met.len();
                node(gpu, u64::from(l[3] & 0xff_ffff) << 32 | u64::from(l[2]), ray, Some((l[1], &there)), depth + 1, met);
                // Faces are skipped where the instance does not forbid it.
                assert_eq!(l[3] >> 24 & !0x10, 0x04, "the shape's tag");
                let mut k = 0;
                met.retain(|m| {
                    k += 1;
                    let face = if m.hit[2] >> 31 != 0 { 0x10 } else { 0x20 };
                    k <= before || m.is_box || l[3] >> 28 & 1 != 0 || ray.skip & face == 0
                });
            }
        }
    }
}

fn triangle(gpu: &Gpu, at: u64, (instance, ray): (u32, &Ray), met: &mut Vec<Met>) {
    let w: Vec<u32> = (0..32).map(|k| gpu.r32(at + 4 * k)).collect();
    assert_eq!((w[31], &w[9..30]), (0x2000_7fff, &[0; 21][..]), "one whole triangle");
    let v = |k: usize| [0, 1, 2].map(|c| f64::from(f32::from_bits(w[3 * k + c])) - ray.o[c]);
    let (a, b, c) = (v(0), v(1), v(2));
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // Volumes with the ray, the same from both sides of an edge.
    let edge = |a: [f64; 3], b: [f64; 3]| dot(ray.d, cross(a, b));
    let (u, v, w0) = (edge(c, a), edge(a, b), edge(b, c));
    let sum = u + v + w0;
    let inside = u.min(v).min(w0) >= 0.0 || u.max(v).max(w0) <= 0.0;
    if !inside || sum == 0.0 {
        return;
    }
    let t = (w0 * dot(a, ray.d) + u * dot(b, ray.d) + v * dot(c, ray.d)) / sum / dot(ray.d, ray.d);
    let back = sum > 0.0;
    let bits = |x: f64| ((x as f32) + 0.0).to_bits();
    met.push(Met { t, hit: [w[30], bits(t), bits((u / sum).abs()) | (back as u32) << 31, bits((v / sum).abs())], instance, is_box: false });
}
