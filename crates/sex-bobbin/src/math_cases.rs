// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `lang_matrices` and `lang_math`: what `shaders/matrices.comp` and `shaders/math.comp`
//! give, worked out on the CPU.

use alloc::vec;
use alloc::vec::Vec;

use super::lang::{Case, FloatMath, EXACT, FLOAT};

/// Within 1e-5 of the larger of the value and 1.
const NEAR: f32 = 1.0;

fn case(name: &'static str, spirv: Vec<u32>, buffers: Vec<Vec<u32>>, checks: Vec<(usize, Vec<u32>, Vec<f32>)>) -> Case {
    Case { name, spirv, buffers, checks, addresses: Vec::new(), images: Vec::new(), samplers: Vec::new() }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// det of a 3x3 by columns.
fn det(m: &[[f32; 3]; 3]) -> f32 {
    let two = |r: usize, s: usize| m[1][r] * m[2][s] - m[1][s] * m[2][r];
    m[0][0] * two(1, 2) - m[0][1] * two(0, 2) + m[0][2] * two(0, 1)
}

pub fn matrices() -> Case {
    let (mut bones, mut pairs) = (Vec::new(), Vec::new());
    let (mut want, mut near, mut after) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..64u32 {
        let f = |k: u32| ((i * 7 + k * 13) % 17) as f32 - 8.0;
        let m: [[f32; 4]; 4] = core::array::from_fn(|c| core::array::from_fn(|r| f((c * 4 + r) as u32)));
        let n: [[f32; 3]; 3] = core::array::from_fn(|c| core::array::from_fn(|r| f((40 + c * 3 + r) as u32)));
        bones.extend(m.iter().flatten().map(|x| x.to_bits()));
        for c in n {
            bones.extend(c.iter().map(|x| x.to_bits()));
            bones.push(0x7fc0_0000);
        }
        let v = [1.0, 2.0, 3.0, i as f32];
        let row = |r: usize| [m[0][r], m[1][r], m[2][r], m[3][r]];
        let mut put = |x: &[f32], tol: f32| {
            want.extend(x.iter().map(|x| x.to_bits()));
            near.extend(vec![tol; x.len()]);
        };
        let mv: [f32; 4] = core::array::from_fn(|r| dot(&row(r), &v));
        put(&mv, FLOAT);
        put(&m.map(|c| dot(&c, &v)), FLOAT);
        let k = (i & 3) as usize;
        put(&core::array::from_fn::<_, 4, _>(|r| dot(&row(r), &row(k))), FLOAT);
        put(&core::array::from_fn::<_, 3, _>(|r| 2.0 * dot(&[n[0][r], n[1][r], n[2][r]], &v[..3])), FLOAT);
        put(&[det(&core::array::from_fn(|c| core::array::from_fn(|r| m[c][r])))], FLOAT);
        put(&[v[3] * 10.0, 20.0, 12.0, 32.0], FLOAT);
        // The columns of the inverse are cross products over the determinant.
        let mut a = n;
        for (k, c) in a.iter_mut().enumerate() {
            c[k] += 40.0;
        }
        let d = det(&a);
        let c = (i % 3) as usize;
        let but = |k: usize| [(k + 1) % 3, (k + 2) % 3];
        let ([r0, r1], line) = (but(c), |k: usize| but(k));
        put(&core::array::from_fn::<_, 3, _>(|k| {
            let [c0, c1] = line(k);
            (a[c0][r0] * a[c1][r1] - a[c0][r1] * a[c1][r0]) / d
        }), NEAR);
        put(&[0.0], FLOAT);
        put(&core::array::from_fn::<_, 4, _>(|k| if mv[k] < v[3] { -v[k] } else { v[k] }), FLOAT);
        let odd: [bool; 4] = core::array::from_fn(|k| i >> k & 1 == 1);
        let same = [odd[1], odd[0], odd[3]] == [true, false, true];
        let one = |b: bool| b as u32 as f32;
        put(&[one(odd.contains(&true)), one(odd[..3] == [true; 3]), one(same), if odd[2] { 4.0 } else { 3.0 }], FLOAT);

        // at, turn (two columns), tag.
        let p = [f(60), f(61), f(62), f(63), f(64), f(65)];
        let tag = [i % 7, i];
        pairs.extend(p.iter().map(|x| x.to_bits()).chain(tag));
        let quarter = |x: f32, y: f32| [-y, x];
        if tag[0] == 3 {
            after.extend(p.iter().map(|x| x.to_bits()).chain(tag));
        } else {
            after.extend(p.chunks(2).flat_map(|c| quarter(c[0], c[1])).map(|x| x.to_bits()).chain([tag[0], tag[0] + 5]));
        }
    }
    let floats: Vec<f32> = (0..64).flat_map(|_| [FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, EXACT, EXACT]).collect();
    case("lang_matrices", super::matrices(), vec![bones, vec![0; 64 * 32], pairs], vec![(1, want, near), (2, after, floats)])
}

pub fn math(m: &dyn FloatMath) -> Case {
    let a: Vec<[f32; 4]> = (0..64u32).map(|i| core::array::from_fn(|k| ((i * 7 + k as u32 * 13) % 17) as f32 - 7.5)).collect();
    let (mut want, mut near, mut ints) = (Vec::new(), Vec::new(), Vec::new());
    let round = |x: f32| m.floor(x + 0.5);
    let asin = |x: f32| m.atan2(x, m.sqrt((1.0 - x) * (1.0 + x)));
    let acos = |x: f32| m.atan2(m.sqrt((1.0 - x) * (1.0 + x)), x);
    let exp = |x: f32| m.powf(core::f32::consts::E, x);
    for i in 0..64u32 {
        let (v, w) = (a[i as usize], a[63 - i as usize]);
        let mut put = |x: &[f32], tol: f32| {
            want.extend(x.iter().map(|x| x.to_bits()));
            near.extend(vec![tol; x.len()]);
        };
        let unit = |x: &[f32]| -> Vec<f32> { x.iter().map(|c| c / m.sqrt(dot(x, x))).collect() };
        let gap: [f32; 4] = core::array::from_fn(|k| v[k] - w[k]);
        put(&[m.sqrt(dot(&v[..3], &v[..3])), m.sqrt(dot(&gap, &gap)), dot(&unit(&v[..3]), &[1.0, 2.0, 4.0])], NEAR);
        put(&[if v[0] > 0.0 { 1.0 } else { -1.0 }], FLOAT);
        let (x, y) = (&v[..3], &w[1..]);
        put(&[x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0], (w[1] >= v[1]) as u32 as f32], FLOAT);
        let n = unit(&w[..3]);
        let d = 2.0 * dot(&n, x);
        put(&[x[0] - d * n[0], x[1] - d * n[1], x[2] - d * n[2]], NEAR);
        let t = ((v[2] + 2.0) / 7.0).clamp(0.0, 1.0);
        put(&[t * t * (3.0 - 2.0 * t)], NEAR);
        let (x, n) = (unit(&v[..2]), unit(&w[..2]));
        let d = dot(&n, &x);
        let k = 0.7 * d + m.sqrt(1.0 - 0.49 * (1.0 - d * d));
        put(&[0.7 * x[0] - k * n[0], 0.7 * x[1] - k * n[1]], NEAR);
        let s = if dot(&v[2..], &w[..2]) < 0.0 { 1.0 } else { -1.0 };
        put(&[s * v[0], s * v[1]], FLOAT);
        put(&[m.atan2(v[0], 1.0), m.atan2(v[1], v[2]), m.atan2(v[0], w[2]), m.atan2(v[1], w[3])], NEAR);
        let c = [v[0] / 9.0, v[1] / 9.0];
        put(&[asin(c[0]), asin(c[1]), acos(c[0]), acos(c[1])], NEAR);
        let ash = m.ln(v[3].abs() + m.sqrt(v[3] * v[3] + 1.0));
        put(&[m.sin(c[0]) / m.cos(c[0]), (exp(c[1]) - exp(-c[1])) / 2.0, (exp(c[0]) + exp(-c[0])) / 2.0, if v[3] < 0.0 { -ash } else { ash }], NEAR);
        let (x, t) = (1.0 + v[0].abs(), c[0] * 0.9);
        put(&[m.ln(x + m.sqrt(x * x - 1.0)), m.ln((1.0 + t) / (1.0 - t)) / 2.0, v[2].to_radians(), v[3].to_degrees()], NEAR);
        let q = [v[2] * 1.25, v[3] * 1.25];
        put(&[q[0] - m.trunc(q[0]), q[1] - m.trunc(q[1]), m.trunc(q[0]), m.trunc(q[1])], FLOAT);
        put(&[v[0] - 3.0 * m.floor(v[0] / 3.0), v[1] - 3.0 * m.floor(v[1] / 3.0), v[2] * m.exp2(i as f32 - 30.0), v[3] * 32.0], FLOAT);
        let norm = |x: f32, low: f32, top: f32| round(x.clamp(low, 1.0) * top);
        put(&core::array::from_fn::<_, 4, _>(|k| norm(v[k] / 8.0, -1.0, 127.0) / 127.0 + norm(w[k] / 8.0, 0.0, 255.0) / 255.0), NEAR);
        put(&[norm(v[0] / 8.0, -1.0, 32767.0) / 32767.0, norm(v[1] / 8.0, -1.0, 32767.0) / 32767.0, norm((v[2] / 8.0).abs(), 0.0, 65535.0) / 65535.0, norm((v[3] / 8.0).abs(), 0.0, 65535.0) / 65535.0], NEAR);

        let x = i.wrapping_mul(2654435769);
        let y = x ^ 0xf0f0_f0f0;
        let at = i % 29;
        let bits = i % (33 - at);
        let (p, s) = (x as u64 * y as u64, (x as i32 as i64 * y as i32 as i64) as u64);
        ints.extend([(p >> 32) as u32, p as u32, (s >> 32) as u32, s as u32]);
        let ((sum, c), (left, b)) = (x.overflowing_add(y), x.overflowing_sub(y));
        ints.extend([sum, c as u32, left, b as u32]);
        let mask = ((1u64 << bits) - 1) as u32;
        let field = x >> at & mask;
        let signed = if bits > 0 && field >> (bits - 1) & 1 == 1 { field | !mask } else { field };
        let packed = (0..4).fold(0, |r, k| r | (norm(v[k] / 8.0, -1.0, 127.0) as i32 as u32 & 0xff) << (8 * k));
        ints.extend([field, signed, x & !(mask << at) | (y & mask) << at, packed]);
        ints.extend([x, y, sum, left].map(|x| x >> 3 & 0x7ff));
    }
    let input = a.iter().flatten().map(|x| x.to_bits()).collect();
    case("lang_math", super::math(), vec![input, vec![0; 64 * 48], vec![0; 64 * 16]], vec![(1, want, near), (2, ints, vec![EXACT; 64 * 16])])
}
