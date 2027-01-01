// SPDX-License-Identifier: GPL-3.0-only
//! Exact parity tests, adversarial edge-case tests, and paired `--release`
//! micro-benchmarks for `script` and `script::bpy`.

use base64::Engine;
use core::hint::black_box;
use serde_json::{json, Value as J};
use sex_3d::armature::{Armature, Bone};
use sex_3d::math::{Quat, Vec2, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::nodes::NodeTree;
use sex_3d::primitives;
use sex_3d::scene::{Image, Material, Object, ObjectData, Scene};
use sex_3d::script::bpy::{self, Action, FCurve, Key, Sel, State};
use sex_3d::script::{mesh_from_options, mesh_to_options, quote, run, run_with_limits, scene_to_polyops, Session, SessionLimits};
use std::collections::BTreeSet;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim `origin/master` baseline reference functions for parity & paired benches

fn ref_quote(s: &str) -> String {
    let bare = !s.is_empty()
        && s != "none"
        && !s.starts_with(['$', '#', '@'])
        && s.chars().all(|c| c.is_alphanumeric() || "_-.+:/!?%&*<>^~'[]()".contains(c));
    if bare {
        return s.to_string();
    }
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            '\r' => o.push_str("\\r"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn ref_fmt_f(v: f32) -> String {
    format!("{v}")
}

fn ref_fmt_list(v: &[f32]) -> String {
    v.iter().map(|x| ref_fmt_f(*x)).collect::<Vec<_>>().join(",")
}

fn ref_b64_f32(v: &[f32]) -> String {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    format!("b64:{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn ref_b64_u32(v: &[u32]) -> String {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    format!("b64:{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn ref_write_pairs(o: &mut String, key: &str, pairs: &[[u32; 2]], b64: bool) {
    use std::fmt::Write as _;
    if pairs.is_empty() {
        return;
    }
    let flat: Vec<u32> = pairs.iter().flat_map(|e| e.iter().copied()).collect();
    let text = if b64 {
        ref_b64_u32(&flat)
    } else {
        pairs.iter().map(|e| format!("{},{}", e[0], e[1])).collect::<Vec<_>>().join(";")
    };
    let _ = write!(o, " {key}={text}");
}

fn ref_mesh_to_options(m: &Mesh) -> String {
    use std::fmt::Write as _;
    let b64 = m.positions.len() > 64;
    let mut o = String::new();
    let pos: Vec<f32> = m.positions.iter().flat_map(|p| p.to_array()).collect();
    let _ = write!(o, " verts={}", if b64 { ref_b64_f32(&pos) } else { ref_fmt_list(&pos) });
    if !m.faces.is_empty() {
        let faces = if b64 {
            ref_b64_u32(
                &m.faces
                    .iter()
                    .flat_map(|f| std::iter::once(f.verts.len() as u32).chain(f.verts.iter().copied()))
                    .collect::<Vec<_>>(),
            )
        } else {
            m.faces
                .iter()
                .map(|f| f.verts.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
                .collect::<Vec<_>>()
                .join(";")
        };
        let _ = write!(o, " faces={faces}");
    }
    ref_write_pairs(&mut o, "edges", &m.loose_edges, b64);
    let n = m.positions.len() as u32;
    let valid = |set: &BTreeSet<(u32, u32)>| set.iter().filter(|e| e.0 < n && e.1 < n).map(|e| [e.0, e.1]).collect::<Vec<_>>();
    ref_write_pairs(&mut o, "seams", &valid(&m.seams), b64);
    ref_write_pairs(&mut o, "sharp", &valid(&m.sharp_edges), b64);
    if m.has_uvs() {
        let uv: Vec<f32> = m.faces.iter().flat_map(|f| f.uvs.iter().flat_map(|u| [u.x, u.y])).collect();
        let _ = write!(o, " uvs={}", if b64 { ref_b64_f32(&uv) } else { ref_fmt_list(&uv) });
    }
    if m.faces.iter().any(|f| f.smooth) {
        if m.faces.iter().all(|f| f.smooth) {
            o.push_str(" smooth=1");
        } else {
            let s: String = m.faces.iter().map(|f| if f.smooth { '1' } else { '0' }).collect();
            let _ = write!(o, " smooth={s}");
        }
    }
    if m.faces.iter().any(|f| f.material != 0) {
        let _ = write!(o, " mat={}", m.faces.iter().map(|f| f.material.to_string()).collect::<Vec<_>>().join(","));
    }
    o
}

fn ref_fcurve_recalc(c: &mut FCurve) {
    c.keys.sort_by(|a, b| a.co[0].total_cmp(&b.co[0]));
    let n = c.keys.len();
    for i in 0..n {
        if c.keys[i].handle_type == "FREE" {
            continue;
        }
        let k = c.keys[i].co;
        let prev = (i > 0).then(|| c.keys[i - 1].co);
        let next = (i + 1 < n).then(|| c.keys[i + 1].co);
        let dl = prev.map_or(0.0, |p| (k[0] - p[0]) / 3.0);
        let dr = next.map_or(0.0, |q| (q[0] - k[0]) / 3.0);
        let mut slope = 0.0;
        if let (Some(p), Some(q)) = (prev, next) {
            let extreme = (k[1] >= p[1] && k[1] >= q[1]) || (k[1] <= p[1] && k[1] <= q[1]);
            if !extreme && q[0] > p[0] {
                slope = (q[1] - p[1]) / (q[0] - p[0]);
                let lim_l = if dl > 0.0 { (k[1] - p[1]).abs() / dl } else { f32::INFINITY };
                let lim_r = if dr > 0.0 { (q[1] - k[1]).abs() / dr } else { f32::INFINITY };
                let lim = lim_l.min(lim_r);
                if slope.abs() > lim {
                    slope = lim * slope.signum();
                }
            }
        }
        let dl = if prev.is_some() { dl } else { dr.max(1.0 / 3.0) };
        let dr = if next.is_some() { dr } else { dl.max(1.0 / 3.0) };
        c.keys[i].handle_left = [k[0] - dl, k[1] - slope * dl];
        c.keys[i].handle_right = [k[0] + dr, k[1] + slope * dr];
    }
}

fn ref_fcurve_insert(c: &mut FCurve, frame: f32, value: f32, interpolation: &str) -> usize {
    if let Some(i) = c.keys.iter().position(|k| (k.co[0] - frame).abs() < 0.01) {
        c.keys[i].co[1] = value;
        ref_fcurve_recalc(c);
        return i;
    }
    c.keys.push(Key {
        co: [frame, value],
        interpolation: interpolation.into(),
        handle_left: [frame - 1.0, value],
        handle_right: [frame + 1.0, value],
        handle_type: "AUTO_CLAMPED".into(),
        select: true,
    });
    ref_fcurve_recalc(c);
    c.keys.iter().position(|k| (k.co[0] - frame).abs() < 0.01).unwrap_or(0)
}

fn ref_fcurve_evaluate(c: &FCurve, frame: f32) -> f32 {
    let keys = &c.keys;
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else { return 0.0 };
    if frame <= first.co[0] {
        return first.co[1];
    }
    if frame >= last.co[0] {
        return last.co[1];
    }
    let i = keys.partition_point(|k| k.co[0] <= frame).saturating_sub(1);
    let (a, b) = (&keys[i], &keys[i + 1]);
    match a.interpolation.as_str() {
        "CONSTANT" => a.co[1],
        "LINEAR" => a.co[1] + (b.co[1] - a.co[1]) * (frame - a.co[0]) / (b.co[0] - a.co[0]),
        _ => {
            let x1 = a.handle_right[0].clamp(a.co[0], b.co[0]);
            let x2 = b.handle_left[0].clamp(a.co[0], b.co[0]);
            let bez = |p0: f32, p1: f32, p2: f32, p3: f32, t: f32| {
                let u = 1.0 - t;
                u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3
            };
            let (mut lo, mut hi) = (0.0f32, 1.0f32);
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                if bez(a.co[0], x1, x2, b.co[0], mid) < frame {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            bez(a.co[1], a.handle_right[1], b.handle_left[1], b.co[1], 0.5 * (lo + hi))
        }
    }
}

fn ref_state_evaluate(st: &mut State, scene: &mut Scene, frame: f32) -> bool {
    let mut changed = false;
    let assigned: Vec<(String, String)> = st.anim.iter().map(|(o, a)| (o.clone(), a.clone())).collect();
    for (obj, act) in assigned {
        let (Some(oi), Some(a)) = (scene.find_object(&obj), st.action(&act).cloned()) else { continue };
        let order = st.euler_order(&obj);
        let o = &mut scene.objects[oi];
        let before = o.transform;
        let mut euler = st
            .eulers
            .get(&obj)
            .copied()
            .filter(|e| Quat::from_euler(*e, order).dot(o.transform.rotation).abs() > 0.9999)
            .unwrap_or_else(|| o.transform.rotation.to_euler(order));
        let mut quat = o.transform.rotation;
        let (mut e_set, mut q_set) = (false, false);
        for c in a.fcurves.iter().filter(|c| !c.mute && !c.keys.is_empty()) {
            let v = ref_fcurve_evaluate(c, frame);
            let i = c.index as usize;
            match (c.data_path.as_str(), i) {
                ("location", 0) => o.transform.location.x = v,
                ("location", 1) => o.transform.location.y = v,
                ("location", 2) => o.transform.location.z = v,
                ("scale", 0) => o.transform.scale.x = v,
                ("scale", 1) => o.transform.scale.y = v,
                ("scale", 2) => o.transform.scale.z = v,
                ("rotation_euler", 0..=2) => {
                    euler[i] = v;
                    e_set = true;
                }
                ("rotation_quaternion", 0..=3) => {
                    match i {
                        0 => quat.w = v,
                        1 => quat.x = v,
                        2 => quat.y = v,
                        _ => quat.z = v,
                    }
                    q_set = true;
                }
                _ => {}
            }
        }
        let mode = st.rotation_modes.get(&obj).map(String::as_str).unwrap_or("XYZ");
        if q_set && mode == "QUATERNION" {
            o.transform.rotation = quat.normalize();
        } else if e_set {
            o.transform.rotation = Quat::from_euler(euler, order);
            st.eulers.insert(obj.clone(), euler);
        }
        changed |= o.transform != before;
    }
    changed
}

fn ref_sel_faces(s: &Sel, m: &Mesh) -> Vec<u32> {
    (0..m.faces.len() as u32)
        .filter(|&f| s.faces.contains(&f) || (!m.faces[f as usize].verts.is_empty() && m.faces[f as usize].verts.iter().all(|v| s.verts.contains(v))))
        .collect()
}

fn ref_sel_edges(s: &Sel, m: &Mesh) -> Vec<[u32; 2]> {
    m.edges()
        .into_iter()
        .filter(|e| s.edges.contains(&(e[0].min(e[1]), e[0].max(e[1]))) || (s.verts.contains(&e[0]) && s.verts.contains(&e[1])))
        .collect()
}

fn ref_sel_verts(s: &Sel, m: &Mesh) -> Vec<u32> {
    let mut v: BTreeSet<u32> = s.verts.clone();
    for &(a, b) in &s.edges {
        v.insert(a);
        v.insert(b);
    }
    for &f in &s.faces {
        if let Some(face) = m.faces.get(f as usize) {
            v.extend(face.verts.iter().copied());
        }
    }
    v.into_iter().filter(|&i| (i as usize) < m.positions.len()).collect()
}

fn ref_mesh_json_str(m: &Mesh, name: &str, sel: Option<&Sel>, extra: Option<(&[&str], bool)>) -> String {
    let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let f32s = |v: Vec<f32>| b64(&v.into_iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let u32s = |v: Vec<u32>| b64(&v.into_iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let edges = m.edges();
    let mut j = json!({
        "name": name,
        "verts": f32s(m.positions.iter().flat_map(|p| p.to_array()).collect()),
        "loop_totals": u32s(m.faces.iter().map(|f| f.verts.len() as u32).collect()),
        "loops": u32s(m.faces.iter().flat_map(|f| f.verts.iter().copied()).collect()),
        "edges": u32s(edges.iter().flat_map(|e| [e[0], e[1]]).collect()),
        "smooth": m.faces.iter().map(|f| if f.smooth { '1' } else { '0' }).collect::<String>(),
        "mat": m.faces.iter().map(|f| f.material).collect::<Vec<_>>(),
        "seams": m.seams.iter().map(|e| [e.0, e.1]).collect::<Vec<_>>(),
        "sharp": m.sharp_edges.iter().map(|e| [e.0, e.1]).collect::<Vec<_>>(),
        "vertex_groups": m.vertex_groups,
        "uvs": J::Null,
    });
    if m.has_uvs() {
        j["uvs"] = J::String(f32s(
            m.faces
                .iter()
                .flat_map(|f| {
                    let n = f.verts.len();
                    (0..n).flat_map(move |c| f.uvs.get(c).map_or([0.0, 0.0], |u| [u.x, u.y]))
                })
                .collect(),
        ));
    }
    if !m.vertex_groups.is_empty() {
        let mut w = Vec::new();
        for (v, list) in m.weights.iter().enumerate() {
            for &(g, x) in list {
                w.extend([v as f32, g as f32, x]);
            }
        }
        j["weights"] = J::String(f32s(w));
    }
    if !m.shape_keys.is_empty() {
        let n = m.positions.len();
        let keys: Vec<J> = m
            .shape_keys
            .iter()
            .map(|k| {
                let mut pos = k.positions.clone();
                pos.truncate(n);
                pos.extend_from_slice(&m.positions[pos.len()..]);
                json!({
                    "name": k.name, "co": f32s(pos.iter().flat_map(|p| p.to_array()).collect()), "value": k.value,
                    "slider_min": k.slider_min, "slider_max": k.slider_max,
                    "relative_key": m.shape_keys.get(k.relative_key).map(|r| r.name.clone()).unwrap_or_default(),
                    "vertex_group": k.vertex_group.clone().unwrap_or_default(), "mute": k.mute,
                    "interpolation": format!("KEY_{}", k.interpolation.name().to_ascii_uppercase()), "frame": k.frame,
                })
            })
            .collect();
        j["shape_keys"] = J::Array(keys);
        j["use_relative"] = J::Bool(m.shape_key_settings.use_relative);
        j["eval_time"] = json!(m.shape_key_settings.eval_time);
    }
    if let Some(s) = sel {
        j["sel_v"] = json!(ref_sel_verts(s, m));
        j["sel_e"] = json!(ref_sel_edges(s, m).iter().map(|e| [e[0].min(e[1]), e[0].max(e[1])]).collect::<Vec<_>>());
        j["sel_f"] = json!(ref_sel_faces(s, m));
    }
    if let Some((users, is_edit)) = extra {
        j["users"] = json!(users);
        j["is_editmode"] = json!(is_edit);
    }
    format!("=json {j}")
}

fn ref_weld_selected_verts(m: &mut Mesh, verts: &[u32], d: f32) -> usize {
    let set: BTreeSet<u32> = verts.iter().copied().collect();
    let mut remap: Vec<u32> = (0..m.positions.len() as u32).collect();
    let list: Vec<u32> = set.iter().copied().collect();
    let mut n = 0;
    for (k, &a) in list.iter().enumerate() {
        if remap[a as usize] != a {
            continue;
        }
        for &b in &list[k + 1..] {
            if remap[b as usize] == b && m.positions[a as usize].distance(m.positions[b as usize]) <= d {
                remap[b as usize] = a;
                n += 1;
            }
        }
    }
    m.remap_vertices(&remap);
    m.remove_unused_vertices();
    n
}

fn ref_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

fn ref_tokenize_and_count(line: &str) -> Result<Vec<(Option<String>, String, bool)>, String> {
    let is_ident = |s: &str| {
        let mut c = s.chars();
        matches!(c.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_') && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    };
    let mut out = Vec::new();
    let mut it = line.chars().peekable();
    loop {
        while it.peek().is_some_and(|c| c.is_whitespace()) {
            it.next();
        }
        match it.peek() {
            None | Some('#') => break,
            _ => {}
        }
        let mut key: Option<String> = None;
        let mut text = String::new();
        let mut quoted = false;
        while let Some(&c) = it.peek() {
            if c.is_whitespace() {
                break;
            }
            it.next();
            match c {
                '"' => {
                    quoted = true;
                    loop {
                        match it.next() {
                            None => return Err("unterminated quoted string".into()),
                            Some('"') => break,
                            Some('\\') => match it.next() {
                                Some('"') => text.push('"'),
                                Some('\\') => text.push('\\'),
                                Some('n') => text.push('\n'),
                                Some('t') => text.push('\t'),
                                Some('r') => text.push('\r'),
                                Some(e) => return Err(format!("unknown escape \\{e} in a quoted string")),
                                None => return Err("unterminated quoted string".into()),
                            },
                            Some(ch) => text.push(ch),
                        }
                    }
                }
                '=' if key.is_none() && !quoted && is_ident(&text) => key = Some(std::mem::take(&mut text)),
                '=' if key.is_none() && text.starts_with("input:") => {
                    key = Some(std::mem::take(&mut text));
                    quoted = false;
                }
                c => text.push(c),
            }
        }
        out.push((key, text, quoted));
    }
    Ok(out)
}

fn median_us(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    }
}

fn make_rich_mesh(seg: u32, ring: u32) -> Mesh {
    let mut m = primitives::uv_sphere(seg, ring, 1.5);
    for (i, f) in m.faces.iter_mut().enumerate() {
        f.smooth = i % 3 != 0;
        f.material = (i % 4) as u16;
        f.uvs = (0..f.verts.len()).map(|c| Vec2::new(c as f32 * 0.25, (i % 16) as f32 / 16.0)).collect();
    }
    let edges = m.edges();
    for (i, e) in edges.iter().enumerate() {
        if i % 7 == 0 {
            m.set_seam(e[0], e[1], true);
        }
        if i % 11 == 0 {
            m.set_sharp(e[0], e[1], true);
        }
    }
    m.add_vertex_group("Spine");
    m.add_vertex_group("Head");
    for v in (0..m.positions.len()).step_by(3) {
        m.set_weight(v, 0, 0.75);
        m.set_weight(v, 1, 0.25);
    }
    m.add_shape_key("Basis", false);
    let k1 = m.add_shape_key("Stretch", false);
    for p in &mut m.shape_keys[k1].positions {
        p.z *= 1.3;
    }
    m
}

// ---------------------------------------------------------------------------
// 1. Exact Parity Tests

#[test]
fn parity_quote_and_mesh_options() {
    let words = [
        "",
        "Cube",
        "none",
        "$1",
        "#comment",
        "@req",
        "a b",
        "line\nbreak\t\r\"\\",
        "Cube.001",
        "input:Color",
        "日本語_Mesh",
        "with=equals",
        "foo#bar",
        "a[0]+b(1)",
    ];
    for w in words {
        assert_eq!(quote(w), ref_quote(w), "quote parity mismatch for {w:?}");
    }

    // Small text-encoded mesh (<= 64 verts) and large b64-encoded mesh (> 64 verts)
    for (seg, ring) in [(6, 4), (24, 16)] {
        let m = make_rich_mesh(seg, ring);
        let opt = mesh_to_options(&m);
        let baseline = ref_mesh_to_options(&m);
        assert_eq!(opt, baseline, "mesh_to_options byte parity for ({seg}, {ring})");
        let decoded = mesh_from_options(&opt).expect("mesh_from_options");
        assert_eq!(decoded.positions, m.positions);
        assert_eq!(decoded.faces.len(), m.faces.len());
        for (a, b) in decoded.faces.iter().zip(&m.faces) {
            assert_eq!(a.verts, b.verts);
            assert_eq!(a.smooth, b.smooth);
            assert_eq!(a.material, b.material);
            assert_eq!(a.uvs, b.uvs);
        }
        assert_eq!(decoded.seams, m.seams);
        assert_eq!(decoded.sharp_edges, m.sharp_edges);
    }
}

#[test]
fn parity_fcurve_insert_and_evaluate() {
    let mut opt_c = FCurve { data_path: "location".into(), index: 0, group: "Object Transforms".into(), keys: Vec::new(), mute: false };
    let mut ref_c = opt_c.clone();

    // Chronological inserts + replacements + out-of-order inserts across all interpolation types
    let ops: &[(f32, f32, &str)] = &[
        (1.0, 0.0, "BEZIER"),
        (10.0, 5.0, "BEZIER"),
        (25.0, -3.5, "LINEAR"),
        (40.0, 8.2, "CONSTANT"),
        (60.0, 2.0, "BEZIER"),
        (100.0, 12.0, "BEZIER"),
        (10.0, 6.25, "BEZIER"),  // replace existing
        (17.5, 9.0, "BEZIER"),   // middle insert
        (0.0, -1.0, "BEZIER"),   // prepend
        (150.0, -4.0, "BEZIER"), // append
        (60.005, 3.0, "BEZIER"), // replace within 0.01 threshold
    ];
    for &(f, v, ipo) in ops {
        let idx_opt = opt_c.insert(f, v, ipo);
        let idx_ref = ref_fcurve_insert(&mut ref_c, f, v, ipo);
        assert_eq!(idx_opt, idx_ref, "insert index parity at frame {f}");
        assert_eq!(opt_c.keys.len(), ref_c.keys.len());
        for (ko, kr) in opt_c.keys.iter().zip(&ref_c.keys) {
            assert_eq!(ko.co, kr.co);
            assert_eq!(ko.interpolation, kr.interpolation);
            assert!((ko.handle_left[0] - kr.handle_left[0]).abs() < 1e-6);
            assert!((ko.handle_left[1] - kr.handle_left[1]).abs() < 1e-6);
            assert!((ko.handle_right[0] - kr.handle_right[0]).abs() < 1e-6);
            assert!((ko.handle_right[1] - kr.handle_right[1]).abs() < 1e-6);
        }
    }

    // Evaluate densely across [-5.0, 160.0]
    for step in -50..=1600 {
        let frame = step as f32 * 0.1;
        let vo = opt_c.evaluate(frame);
        let vr = ref_fcurve_evaluate(&ref_c, frame);
        assert!((vo - vr).abs() < 1e-4, "FCurve::evaluate mismatch at frame {frame}: opt={vo} ref={vr}");
    }

    // Regression 1: large f32 frames (>= 524289.0 where `frame - 0.02 == frame`) replace instead of duplicating
    for large_frame in [524_289.0_f32, 1_000_000.0_f32, 16_777_216.0_f32] {
        let mut fc_opt = FCurve { data_path: "location".into(), index: 0, group: String::new(), keys: Vec::new(), mute: false };
        let mut fc_ref = fc_opt.clone();
        assert_eq!(fc_opt.insert(large_frame, 1.0, "BEZIER"), ref_fcurve_insert(&mut fc_ref, large_frame, 1.0, "BEZIER"));
        assert_eq!(fc_opt.insert(large_frame, 2.0, "BEZIER"), ref_fcurve_insert(&mut fc_ref, large_frame, 2.0, "BEZIER"));
        assert_eq!(fc_opt.keys.len(), 1, "large frame {large_frame} must replace, not duplicate");
        assert_eq!(fc_opt.keys[0].co[1], 2.0);
        assert_eq!(fc_opt.keys, fc_ref.keys);
    }

    // Regression 2: externally-unsorted `pub keys` followed by `insert` matches baseline sort + replace
    let make_key = |f: f32, v: f32| Key {
        co: [f, v],
        interpolation: "BEZIER".into(),
        handle_left: [f - 1.0, v],
        handle_right: [f + 1.0, v],
        handle_type: "AUTO_CLAMPED".into(),
        select: true,
    };
    let mut uns_opt = FCurve {
        data_path: "location".into(),
        index: 0,
        group: String::new(),
        keys: vec![make_key(0.0, 0.0), make_key(30.0, 3.0), make_key(5.0, 1.0), make_key(20.0, 2.0)],
        mute: false,
    };
    let mut uns_ref = uns_opt.clone();
    let io = uns_opt.insert(30.0, 99.0, "BEZIER");
    let ir = ref_fcurve_insert(&mut uns_ref, 30.0, 99.0, "BEZIER");
    assert_eq!(io, ir);
    assert_eq!(uns_opt.keys, uns_ref.keys);

    // Regression 3: vertical-tangent / flat-X FREE Bezier handles (both left and right triple roots)
    let vt_left = FCurve {
        data_path: "location".into(),
        index: 0,
        group: String::new(),
        keys: vec![
            Key { co: [0.0, 0.0], interpolation: "BEZIER".into(), handle_left: [0.0, 0.0], handle_right: [0.0, 100.0], handle_type: "FREE".into(), select: true },
            Key { co: [100.0, 100.0], interpolation: "BEZIER".into(), handle_left: [0.0, 100.0], handle_right: [100.0, 100.0], handle_type: "FREE".into(), select: true },
        ],
        mute: false,
    };
    let vt_right = FCurve {
        data_path: "location".into(),
        index: 0,
        group: String::new(),
        keys: vec![
            Key { co: [0.0, 0.0], interpolation: "BEZIER".into(), handle_left: [0.0, 0.0], handle_right: [100.0, 0.0], handle_type: "FREE".into(), select: true },
            Key { co: [100.0, 100.0], interpolation: "BEZIER".into(), handle_left: [100.0, 0.0], handle_right: [100.0, 100.0], handle_type: "FREE".into(), select: true },
        ],
        mute: false,
    };
    for probe in [1e-7_f32, 1e-5, 1e-4, 1e-3, 0.01, 1.0, 50.0, 99.99, 99.9999] {
        let p64 = probe as f64;
        let t_left = (p64 / 100.0).cbrt();
        let y_left_exact = (100.0 * (1.0 - (1.0 - t_left).powi(3))) as f32;
        let lo_opt = vt_left.evaluate(probe);
        let lo_ref = ref_fcurve_evaluate(&vt_left, probe);
        assert!((lo_opt - y_left_exact).abs() < 1e-4, "vt_left analytical mismatch at {probe}: opt={lo_opt} exact={y_left_exact}");
        assert!((lo_opt - lo_ref).abs() < 1e-4, "vt_left ref mismatch at {probe}: opt={lo_opt} ref={lo_ref}");

        let t_right = 1.0 - ((100.0 - p64) / 100.0).cbrt();
        let y_right_exact = (100.0 * t_right.powi(3)) as f32;
        let ro_opt = vt_right.evaluate(probe);
        assert!((ro_opt - y_right_exact).abs() < 1e-4, "vt_right analytical mismatch at {probe}: opt={ro_opt} exact={y_right_exact}");
        if probe <= 99.99 {
            let ro_ref = ref_fcurve_evaluate(&vt_right, probe);
            assert!((ro_opt - ro_ref).abs() < 1e-4, "vt_right ref mismatch at {probe}: opt={ro_opt} ref={ro_ref}");
        }
    }
}

#[test]
fn parity_state_evaluate_multi_object_actions() {
    let mut scene_opt = Scene::new();
    let mut st_opt = State::default();
    let n_obj = 32;
    for i in 0..n_obj {
        let name = format!("Obj_{i:02}");
        scene_opt.add_mesh_object(&name, primitives::cube(1.0));
        let act_name = format!("Act_{i:02}");
        let mut act = Action { name: act_name.clone(), fcurves: Vec::new() };
        for axis in 0..3u32 {
            let fc = act.fcurve_mut("location", axis, "Object Transforms");
            fc.insert(1.0, (i as f32) * 0.1 + axis as f32, "BEZIER");
            fc.insert(30.0, -(i as f32) * 0.2 + axis as f32 * 2.0, "BEZIER");
            fc.insert(60.0, (i as f32) * 0.3 - axis as f32, "LINEAR");
        }
        if i % 2 == 0 {
            st_opt.rotation_modes.insert(name.clone(), "YXZ".into());
            for axis in 0..3u32 {
                let fc = act.fcurve_mut("rotation_euler", axis, "Object Transforms");
                fc.insert(1.0, 0.0, "BEZIER");
                fc.insert(60.0, 0.5 * (axis + 1) as f32, "BEZIER");
            }
        } else {
            st_opt.rotation_modes.insert(name.clone(), "QUATERNION".into());
            for axis in 0..4u32 {
                let fc = act.fcurve_mut("rotation_quaternion", axis, "Object Transforms");
                fc.insert(1.0, if axis == 0 { 1.0 } else { 0.0 }, "BEZIER");
                fc.insert(60.0, if axis == 0 { 0.7071 } else if axis == 3 { 0.7071 } else { 0.0 }, "BEZIER");
            }
        }
        st_opt.actions.push(act);
        st_opt.anim.insert(name, act_name);
    }

    let mut scene_ref = scene_opt.clone();
    let mut st_ref = st_opt.clone();

    for frame in [1.0, 12.5, 30.0, 47.25, 60.0, 75.0] {
        let ch_opt = st_opt.evaluate(&mut scene_opt, frame);
        let ch_ref = ref_state_evaluate(&mut st_ref, &mut scene_ref, frame);
        assert_eq!(ch_opt, ch_ref);
        for (a, b) in scene_opt.objects.iter().zip(&scene_ref.objects) {
            assert!((a.transform.location - b.transform.location).length() < 1e-4);
            assert!((a.transform.scale - b.transform.scale).length() < 1e-4);
            assert!(a.transform.rotation.dot(b.transform.rotation).abs() > 0.9999);
        }
    }
}

#[test]
fn parity_sel_and_dump_mesh_json() {
    let m = make_rich_mesh(16, 10);
    let mut sel = Sel::default();
    for v in (0..m.positions.len() as u32).step_by(2) {
        sel.verts.insert(v);
    }
    for f in (0..m.faces.len() as u32).step_by(5) {
        sel.faces.insert(f);
    }
    let all_edges = m.edges();
    for (i, e) in all_edges.iter().enumerate() {
        if i % 9 == 0 {
            sel.edges.insert((e[0].min(e[1]), e[0].max(e[1])));
        }
    }

    assert_eq!(sel.verts(&m), ref_sel_verts(&sel, &m));
    assert_eq!(sel.edges(&m), ref_sel_edges(&sel, &m));
    assert_eq!(sel.faces(&m), ref_sel_faces(&sel, &m));

    // Verify `dump_mesh` direct JSON serializer produces identical parsed JSON to verbatim baseline.
    let mut scene = Scene::new();
    let oi = scene.add_mesh_object("HeroMesh", m.clone());
    let ObjectData::Mesh(mi) = scene.objects[oi].data else { unreachable!() };
    let mut sess = Session::new();
    sess.bpy.sel.insert(mi, sel.clone());
    sess.exec_line(&mut scene, "polyops 1").unwrap();
    sess.exec_line(&mut scene, "@1 dump_mesh HeroMesh").unwrap();
    let replies = sess.take_replies();
    assert_eq!(replies.len(), 1);
    let opt_json_str = replies[0].strip_prefix("@1 ok =json ").expect("json prefix");
    let ref_str = ref_mesh_json_str(&m, &scene.mesh_names[mi], Some(&sel), Some((&["HeroMesh"], false)));
    let ref_json_str = ref_str.strip_prefix("=json ").expect("ref json prefix");
    let opt_val: J = serde_json::from_str(opt_json_str).expect("valid opt json");
    let ref_val: J = serde_json::from_str(ref_json_str).expect("valid ref json");
    assert_eq!(opt_val, ref_val, "dump_mesh direct JSON parity mismatch");

    // Also verify public `bpy::mesh_json` matches reference directly.
    let pub_val = bpy::mesh_json(&m, &scene.mesh_names[mi], Some(&sel));
    let ref_pub_str = ref_mesh_json_str(&m, &scene.mesh_names[mi], Some(&sel), None);
    let ref_pub_val: J = serde_json::from_str(ref_pub_str.strip_prefix("=json ").unwrap()).unwrap();
    assert_eq!(pub_val, ref_pub_val);
}

#[test]
fn parity_dump_scene_armature_tree_image_noise() {
    let mut scene = Scene::new();
    let c1 = scene.add_collection("Props", Some(0));
    let c2 = scene.add_collection("SubProps", Some(c1));
    for i in 0..12 {
        let oi = scene.add_mesh_object(&format!("Prop_{i}"), primitives::cube(1.0));
        scene.objects[oi].collection = if i % 3 == 0 { c2 } else if i % 2 == 0 { c1 } else { 0 };
    }
    let mut arm = Armature::default();
    let root = arm.add_bone(Bone::new("Root", Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)));
    let mut spine = Bone::new("Spine", Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 2.0));
    spine.parent = Some(root);
    let spine_i = arm.add_bone(spine);
    let mut head = Bone::new("Head", Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, 2.8));
    head.parent = Some(spine_i);
    arm.add_bone(head);
    scene.armatures.push(arm);
    scene.armature_names.push("Rig".into());
    scene.add_object(Object::new("RigObj", ObjectData::Armature(0)));

    let mut tree = NodeTree::default_material("Shader Nodetree");
    let tex = tree.add("ShaderNodeTexNoise", [-400.0, 0.0]).unwrap();
    let bsdf = tree.nodes.iter().position(|n| n.idname == "ShaderNodeBsdfPrincipled").unwrap();
    let _ = tree.link_sockets(tex, 0, bsdf, 0);
    let mut mat = Material { name: "Mat".into(), ..Material::default() };
    mat.node_tree = Some(tree);
    scene.add_material(mat);

    let mut img = Image::new("Tex", 8, 6);
    for (i, p) in img.pixels.iter_mut().enumerate() {
        let v = (i as f32) / 48.0;
        *p = [v, 1.0 - v, 0.5 * v, 1.0];
    }
    scene.images.push(img);

    let mut sess = Session::new();
    sess.exec_line(&mut scene, "polyops 1").unwrap();
    sess.exec_line(&mut scene, "@s dump_scene").unwrap();
    sess.exec_line(&mut scene, "@a dump_armature Rig").unwrap();
    sess.exec_line(&mut scene, "@t dump_tree material Mat").unwrap();
    sess.exec_line(&mut scene, "@i dump_image Tex pixels=1").unwrap();
    sess.exec_line(&mut scene, "@n noise multi_fractal 0.1,0.2,0.3,1.1,1.2,1.3 octaves=3").unwrap();
    let replies = sess.take_replies();
    assert_eq!(replies.len(), 5);

    let js: J = serde_json::from_str(replies[0].strip_prefix("@s ok =json ").unwrap()).unwrap();
    assert_eq!(js["collections"].as_array().unwrap().len(), 3);
    assert_eq!(js["collections"][1]["children"], json!(["SubProps"]));

    let ja: J = serde_json::from_str(replies[1].strip_prefix("@a ok =json ").unwrap()).unwrap();
    assert_eq!(ja["bones"][0]["children"], json!(["Spine"]));
    assert_eq!(ja["bones"][1]["children"], json!(["Head"]));

    let jt: J = serde_json::from_str(replies[2].strip_prefix("@t ok =json ").unwrap()).unwrap();
    let bsdf_j = jt["nodes"].as_array().unwrap().iter().find(|n| n["bl_idname"] == "ShaderNodeBsdfPrincipled").unwrap();
    assert_eq!(bsdf_j["inputs"][0]["is_linked"], J::Bool(true));

    let ji: J = serde_json::from_str(replies[3].strip_prefix("@i ok =json ").unwrap()).unwrap();
    assert_eq!(ji["name"], json!("Tex"));
    assert_eq!(ji["size"], json!([8, 6]));
    let pix_bytes = base64::engine::general_purpose::STANDARD.decode(ji["pixels"].as_str().unwrap()).unwrap();
    assert_eq!(pix_bytes.len(), 8 * 6 * 16);
    // First pixel in Blender bottom-up order is row y=5, x=0 (index 5*8=40).
    let r0 = f32::from_le_bytes([pix_bytes[0], pix_bytes[1], pix_bytes[2], pix_bytes[3]]);
    assert!((r0 - 40.0 / 48.0).abs() < 1e-6);

    let jn: J = serde_json::from_str(replies[4].strip_prefix("@n ok =json ").unwrap()).unwrap();
    assert_eq!(jn.as_array().unwrap().len(), 2);
}

#[test]
fn parity_remove_doubles_spatial_hash() {
    // Build a mesh with clustered near-duplicate vertices and weld a selected subset.
    let mut m_opt = primitives::grid(20, 20, 4.0);
    // Duplicate a subset with tiny jitter
    let orig_n = m_opt.positions.len();
    for i in 0..120 {
        let p = m_opt.positions[i];
        m_opt.positions.push(p + Vec3::new(0.004, -0.003, 0.002));
    }
    let mut m_ref = m_opt.clone();

    let sel_verts: Vec<u32> = (0..(orig_n as u32 + 120)).filter(|&v| v % 2 == 0 || v >= orig_n as u32).collect();
    let mut scene = Scene::new();
    let oi = scene.add_mesh_object("Grid", m_opt);
    scene.active_object = Some(oi);
    let ObjectData::Mesh(mi) = scene.objects[oi].data else { unreachable!() };
    let mut sess = Session::new();
    sess.exec_line(&mut scene, "polyops 1").unwrap();
    sess.exec_line(&mut scene, "mode_set EDIT").unwrap();
    let mut sel = Sel::default();
    sel.verts = sel_verts.iter().copied().collect();
    sess.bpy.sel.insert(mi, sel);
    sess.exec_line(&mut scene, "op mesh.remove_doubles threshold=0.01").unwrap();

    let removed_ref = ref_weld_selected_verts(&mut m_ref, &sel_verts, 0.01);
    assert_eq!(scene.meshes[mi].positions, m_ref.positions);
    assert_eq!(scene.meshes[mi].faces.len(), m_ref.faces.len());
    assert!(sess.bpy.reports.iter().any(|(_, msg)| msg.contains(&format!("Removed {removed_ref}"))));
}

#[test]
fn parity_write_png_srgb_exact() {
    // Construct a test image spanning negatives, 0.0, linear ramp, threshold boundary 0.0031308,
    // dense [0, 1] curve, >1.0, and NaN/Inf.
    let mut pixels = Vec::new();
    let specials = [-1.0f32, -0.0, 0.0, 0.0001, 0.003_130_7, 0.003_130_8, 0.003_130_9, 0.5, 0.9999, 1.0, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for &s in &specials {
        pixels.push([s, s, s, s]);
    }
    for i in 0..4096 {
        let a = i as f32 / 4095.0;
        let b = (i as f32 / 4095.0).powi(2);
        let c = (i as f32 / 4095.0).powi(3);
        pixels.push([a, b, c, a]);
    }
    let w = 64u32;
    let h = ((pixels.len() + 63) / 64) as u32;
    pixels.resize((w * h) as usize, [0.0, 0.0, 0.0, 1.0]);
    let img = Image { name: "Test".into(), width: w, height: h, pixels: pixels.clone() };

    let tmp_path = std::env::temp_dir().join(format!("sex3d_srgb_parity_{}.png", std::process::id()));
    let path_str = tmp_path.to_str().unwrap();
    bpy::write_png(&img, path_str).expect("write_png");

    let file = std::fs::File::open(&tmp_path).unwrap();
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().expect("png output buffer size")];
    let info = reader.next_frame(&mut buf).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    let out = &buf[..info.buffer_size()];
    assert_eq!(out.len(), pixels.len() * 4);
    for (idx, p) in pixels.iter().enumerate() {
        let exp = [
            ref_srgb_u8(p[0]),
            ref_srgb_u8(p[1]),
            ref_srgb_u8(p[2]),
            (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];
        let got = [out[idx * 4], out[idx * 4 + 1], out[idx * 4 + 2], out[idx * 4 + 3]];
        assert_eq!(got, exp, "write_png sRGB bit parity mismatch at pixel {idx} ({p:?})");
    }
}

#[test]
fn parity_scene_roundtrip_and_op_anim_transform() {
    let mut scene = Scene::new();
    let script = "\
polyops 1
scene name=\"Test Scene\" frame_start=1 frame_end=50 fps=30
collection_new Props
material_new Gold base_color=1,0.8,0.2,1 metallic=1 roughness=0.2
add_primitive cube name=Box1 location=1,2,3 as=$b1
add_primitive uv_sphere name=Ball1 segments=12 rings=8 location=-2,0,1 as=$s1
material_assign $b1 Gold
modifier_add $b1 subdivision levels=1
select Box1 Ball1
op transform.translate value=1,2,3 constraint_axis=1,0,1
op transform.rotate value=0.5 orient_axis=Z
op anim.keyframe_insert type=LOCROTSCALE
frame_set 25
op transform.translate value=4,5,6
op anim.keyframe_insert type=LOCATION
frame_set 12.5
end
";
    let rep = run(&mut scene, script).expect("run");
    assert!(rep.complete);
    assert_eq!(scene.objects.len(), 2);

    // Scene round-trip via scene_to_polyops
    let dump = scene_to_polyops(&scene);
    let mut scene2 = Scene::new();
    let rep2 = run(&mut scene2, &dump).expect("roundtrip");
    assert!(rep2.complete);
    assert_eq!(scene_to_polyops(&scene2), dump);
}

// ---------------------------------------------------------------------------
// 2. Edge-Case & Adversarial Tests

#[test]
fn edge_cases_and_regression_fixes() {
    // 1. Empty / comment-only script fails cleanly with missing header
    let mut scene = Scene::new();
    let err = run(&mut scene, "   \n# just a comment\n").unwrap_err();
    assert!(err.message.contains("header"));

    // 2. Unterminated quote, unknown escape, duplicate option, text after end
    assert!(run(&mut scene, "polyops 1\nscene name=\"unterminated\n").is_err());
    assert!(run(&mut scene, "polyops 1\nscene name=\"bad\\q\"\n").is_err());
    assert!(run(&mut scene, "polyops 1\nadd_primitive cube size=1 size=2\n").is_err());
    assert!(run(&mut scene, "polyops 1\nend\nping\n").is_err());
    assert!(run(&mut scene, "polyops 1\n@bad!id ping\n").is_err());

    // 3. Unicode names, mixed quotes, and `input:"Name"=val`
    let mut u_scene = Scene::new();
    let rep = run(
        &mut u_scene,
        "polyops 1\n\
         add_primitive cube name=\"キューブ 1\" location=1,2,3\n\
         set \"キューブ 1.scale\" 2,2,2\n\
         @q get \"キューブ 1.location\"\n\
         end\n",
    )
    .expect("unicode script");
    assert_eq!(rep.replies, vec!["@q ok 1 2 3"]);

    // 4. FCurve::evaluate with NaN, Inf, single key, duplicate-frame keys (no panic / no NaN!)
    let mut fc = FCurve { data_path: "location".into(), index: 0, group: String::new(), keys: Vec::new(), mute: false };
    assert_eq!(fc.evaluate(0.0), 0.0);
    assert_eq!(fc.evaluate(f32::NAN), 0.0);
    fc.insert(10.0, 4.5, "BEZIER");
    assert_eq!(fc.evaluate(f32::NAN), 4.5);
    assert_eq!(fc.evaluate(f32::INFINITY), 4.5);
    assert_eq!(fc.evaluate(f32::NEG_INFINITY), 4.5);
    // Manually push duplicate frame key to verify division-by-zero guard
    fc.keys.push(Key {
        co: [10.0, 9.0],
        interpolation: "LINEAR".into(),
        handle_left: [9.0, 9.0],
        handle_right: [11.0, 9.0],
        handle_type: "AUTO_CLAMPED".into(),
        select: true,
    });
    let v_dup = fc.evaluate(10.0);
    assert!(v_dup.is_finite());

    // 5. key_set with empty handle_left= / handle_right= returns Err instead of panicking
    let mut s = Scene::new();
    let err_hl = run(
        &mut s,
        "polyops 1\nadd_primitive cube name=C\nkeyframe C location 0 1 2\nkey_set CAction location 0 0 handle_left=\"\"\n",
    );
    assert!(err_hl.is_err());

    // 6. prop_set scene.frame_current rejects NaN/Inf
    assert!(run(&mut s, "polyops 1\nprop_set scene.frame_current NaN\n").is_err());
    assert!(run(&mut s, "polyops 1\nprop_set scene.frame_current inf\n").is_err());

    // 7. noise turbulence with huge octaves is bounded and does not hang
    let mut ns = Scene::new();
    let nrep = run(&mut ns, "polyops 1\n@n noise turbulence 0.1,0.2,0.3 octaves=1000000000\nend\n").expect("bounded noise");
    let vals: Vec<f32> = serde_json::from_str(nrep.replies[0].strip_prefix("@n ok =json ").unwrap()).unwrap();
    assert_eq!(vals.len(), 1);
    assert!(vals[0].is_finite());

    // 8. Malicious b64 faces count overflow returns clean Err (no panic)
    let bad_face_b64 = base64::engine::general_purpose::STANDARD.encode(u32::MAX.to_le_bytes());
    let res = mesh_from_options(&format!("verts=0,0,0,1,0,0,0,1,0 faces=b64:{bad_face_b64}"));
    assert!(res.is_err());

    // 9. SessionLimits enforcement
    let mut ls = Scene::new();
    let limits = SessionLimits { max_commands: Some(3), ..SessionLimits::sandboxed() };
    assert!(run_with_limits(&mut ls, "polyops 1\nping\nping\nping\nping\n", limits).is_err());

    // 10. Validated O(1) lookup cache stays 100% sound under external Scene mutations between exec_line calls
    let mut cs = Scene::new();
    let mut sess = Session::new();
    sess.exec_line(&mut cs, "polyops 1").unwrap();
    sess.exec_line(&mut cs, "add_primitive cube name=Alpha").unwrap();
    sess.exec_line(&mut cs, "add_primitive cube name=Beta").unwrap();
    sess.exec_line(&mut cs, "add_primitive cube name=Gamma").unwrap();
    sess.exec_line(&mut cs, "set Gamma.location 5,6,7").unwrap();
    // External caller deletes Alpha directly from Scene without telling Session!
    cs.remove_object(0);
    // Gamma moved from index 2 -> index 1; Session must validate and resolve Gamma cleanly!
    sess.exec_line(&mut cs, "@g get Gamma.location").unwrap();
    assert_eq!(sess.take_replies(), vec!["@g ok 5 6 7"]);
    sess.exec_line(&mut cs, "set Gamma.location 9,8,7").unwrap();
    assert_eq!(cs.objects[cs.find_object("Gamma").unwrap()].transform.location, Vec3::new(9.0, 8.0, 7.0));
}

// ---------------------------------------------------------------------------
// 3. Paired Micro-Benchmarks (Debug-safe parity + Release wall-clock table)

fn ref_mesh_from_options(src: &str) -> Result<Mesh, String> {
    let toks = ref_tokenize_and_count(src)?;
    let mut m = Mesh::new();
    let ref_floats = |t: &str| -> Result<Vec<f32>, String> {
        if let Some(b) = t.strip_prefix("b64:") {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b.trim()).map_err(|e| format!("{e}"))?;
            let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            return Ok(v);
        }
        if t.trim().is_empty() {
            return Ok(Vec::new());
        }
        t.split(',').map(|s| s.trim().parse::<f32>().map_err(|e| format!("{e}"))).collect()
    };
    let ref_uints = |t: &str| -> Result<Vec<u32>, String> {
        if let Some(b) = t.strip_prefix("b64:") {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b.trim()).map_err(|e| format!("{e}"))?;
            return Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }
        if t.trim().is_empty() {
            return Ok(Vec::new());
        }
        t.split(',').map(|s| s.trim().parse::<u32>().map_err(|e| format!("{e}"))).collect()
    };
    for (k, text, _) in toks {
        match k.as_deref() {
            Some("verts") => {
                let v = ref_floats(&text)?;
                m.positions = v.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
            }
            Some("faces") => {
                let flat = ref_uints(&text)?;
                let mut i = 0;
                while i < flat.len() {
                    let n = flat[i] as usize;
                    let end = i + 1 + n;
                    m.faces.push(Face::new(flat[i + 1..end].to_vec()));
                    i = end;
                }
            }
            Some("uvs") => {
                let uv = ref_floats(&text)?;
                let mut k = 0;
                for f in &mut m.faces {
                    f.uvs = (0..f.verts.len()).map(|c| Vec2::new(uv[k + 2 * c], uv[k + 2 * c + 1])).collect();
                    k += 2 * f.verts.len();
                }
            }
            Some("smooth") => {
                let s = text.trim();
                for (f, b) in m.faces.iter_mut().zip(s.bytes()) {
                    f.smooth = b == b'1';
                }
            }
            Some("mat") => {
                let mat = ref_uints(&text)?;
                for (f, s) in m.faces.iter_mut().zip(mat) {
                    f.material = s as u16;
                }
            }
            Some("seams") => {
                let e = ref_uints(&text)?;
                m.seams = e.chunks_exact(2).map(|c| sex_3d::mesh::edge_key(c[0], c[1])).collect();
            }
            Some("sharp") => {
                let e = ref_uints(&text)?;
                m.sharp_edges = e.chunks_exact(2).map(|c| sex_3d::mesh::edge_key(c[0], c[1])).collect();
            }
            _ => {}
        }
    }
    m.validate()?;
    Ok(m)
}

#[test]
fn perf_script_bpy_benchmarks() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 9 };

    // --- Bench 1: Tokenize + parse large b64 mesh (`mesh_from_options`) ---
    let big_mesh = make_rich_mesh(if is_debug { 12 } else { 64 }, if is_debug { 8 } else { 32 });
    let big_mesh_opts = mesh_to_options(&big_mesh);
    let mut tok_base = Vec::with_capacity(trials);
    let mut tok_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let m0 = ref_mesh_from_options(black_box(&big_mesh_opts)).unwrap();
        tok_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let m1 = mesh_from_options(black_box(&big_mesh_opts)).unwrap();
        tok_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert_eq!(m0.positions.len(), m1.positions.len());
        assert_eq!(m0.faces.len(), m1.faces.len());
    }

    // --- Bench 2: mesh_to_options serialization (b64 + text) ---
    let mut ser_base = Vec::with_capacity(trials);
    let mut ser_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let a = ref_mesh_to_options(black_box(&big_mesh));
        ser_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let b = mesh_to_options(black_box(&big_mesh));
        ser_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert_eq!(a, b);
    }

    // --- Bench 3: FCurve chronological insert (N keys) ---
    let n_keys = if is_debug { 80 } else { 600 };
    let mut fci_base = Vec::with_capacity(trials);
    let mut fci_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut c0 = FCurve { data_path: "location".into(), index: 0, group: String::new(), keys: Vec::new(), mute: false };
        for k in 0..n_keys {
            ref_fcurve_insert(&mut c0, k as f32 * 2.0, (k as f32 * 0.1).sin(), "BEZIER");
        }
        fci_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let mut c1 = FCurve { data_path: "location".into(), index: 0, group: String::new(), keys: Vec::new(), mute: false };
        for k in 0..n_keys {
            c1.insert(k as f32 * 2.0, (k as f32 * 0.1).sin(), "BEZIER");
        }
        fci_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert_eq!(c0.keys.len(), c1.keys.len());
        assert_eq!(c0.keys.last().unwrap().handle_left, c1.keys.last().unwrap().handle_left);
    }

    // --- Bench 4: FCurve Bezier evaluate (N evaluations) ---
    let mut eval_curve = FCurve { data_path: "location".into(), index: 0, group: String::new(), keys: Vec::new(), mute: false };
    for k in 0..100 {
        eval_curve.insert(k as f32 * 10.0, (k as f32 * 0.37).sin() * 5.0, "BEZIER");
    }
    let n_eval = if is_debug { 500 } else { 50_000 };
    let mut fce_base = Vec::with_capacity(trials);
    let mut fce_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc0 = 0.0f64;
        for i in 0..n_eval {
            let f = (i as f32) * (990.0 / n_eval as f32);
            acc0 += ref_fcurve_evaluate(black_box(&eval_curve), black_box(f)) as f64;
        }
        fce_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let mut acc1 = 0.0f64;
        for i in 0..n_eval {
            let f = (i as f32) * (990.0 / n_eval as f32);
            acc1 += eval_curve.evaluate(black_box(f)) as f64;
        }
        fce_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert!((acc0 - acc1).abs() / (n_eval as f64) < 1e-4);
    }

    // --- Bench 5: State::evaluate across animated objects & frames ---
    let n_anim = if is_debug { 16 } else { 128 };
    let n_frames = if is_debug { 5 } else { 60 };
    let mut anim_scene_base = Scene::new();
    let mut anim_state_base = State::default();
    for i in 0..n_anim {
        let name = format!("AnimObj_{i:03}");
        anim_scene_base.add_mesh_object(&name, primitives::cube(1.0));
        let an = format!("Act_{i:03}");
        let mut act = Action { name: an.clone(), fcurves: Vec::new() };
        for axis in 0..3u32 {
            let fc = act.fcurve_mut("location", axis, "Object Transforms");
            for k in 0..10 {
                fc.insert(k as f32 * 10.0, ((i + k) as f32 * 0.2).sin(), "BEZIER");
            }
            let rfc = act.fcurve_mut("rotation_euler", axis, "Object Transforms");
            for k in 0..10 {
                rfc.insert(k as f32 * 10.0, ((i + k) as f32 * 0.15).cos(), "BEZIER");
            }
        }
        anim_state_base.actions.push(act);
        anim_state_base.anim.insert(name, an);
    }
    let mut ste_base = Vec::with_capacity(trials);
    let mut ste_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut sb = anim_scene_base.clone();
        let mut stb = anim_state_base.clone();
        let t0 = Instant::now();
        for f in 0..n_frames {
            black_box(ref_state_evaluate(&mut stb, &mut sb, f as f32 * 1.5));
        }
        ste_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let mut so = anim_scene_base.clone();
        let mut sto = anim_state_base.clone();
        let t1 = Instant::now();
        for f in 0..n_frames {
            black_box(sto.evaluate(&mut so, f as f32 * 1.5));
        }
        ste_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert!((sb.objects[n_anim - 1].transform.location - so.objects[n_anim - 1].transform.location).length() < 1e-4);
    }

    // --- Bench 6: dump_mesh JSON serialization with selection ---
    let mut sel = Sel::default();
    for v in (0..big_mesh.positions.len() as u32).step_by(2) {
        sel.verts.insert(v);
    }
    let mut dm_scene = Scene::new();
    let oi = dm_scene.add_mesh_object("Hero", big_mesh.clone());
    let ObjectData::Mesh(mi) = dm_scene.objects[oi].data else { unreachable!() };
    let mut dm_sess = Session::new();
    dm_sess.bpy.sel.insert(mi, sel.clone());
    dm_sess.exec_line(&mut dm_scene, "polyops 1").unwrap();
    let mut dm_base = Vec::with_capacity(trials);
    let mut dm_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let r0 = ref_mesh_json_str(black_box(&big_mesh), &dm_scene.mesh_names[mi], Some(&sel), Some((&["Hero"], false)));
        dm_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        dm_sess.exec_line(&mut dm_scene, "@d dump_mesh Hero").unwrap();
        let r1 = dm_sess.take_replies().pop().unwrap();
        dm_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert!(r1.starts_with("@d ok =json "));
        if is_debug {
            let v0: J = serde_json::from_str(r0.strip_prefix("=json ").unwrap()).unwrap();
            let v1: J = serde_json::from_str(r1.strip_prefix("@d ok =json ").unwrap()).unwrap();
            assert_eq!(v0, v1);
        }
    }

    // --- Bench 7: Selected-vertex remove_doubles (O(V^2) vs spatial hash O(V)) ---
    let grid_n = if is_debug { 12 } else { 50 };
    let mut weld_mesh = primitives::grid(grid_n, grid_n, 10.0);
    let wn = weld_mesh.positions.len();
    for i in (0..wn).step_by(3) {
        weld_mesh.positions.push(weld_mesh.positions[i] + Vec3::new(0.002, 0.001, -0.001));
    }
    let weld_sel: Vec<u32> = (0..weld_mesh.positions.len() as u32 - 1).collect();
    let mut wd_base = Vec::with_capacity(trials);
    let mut wd_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut mb = weld_mesh.clone();
        let t0 = Instant::now();
        let nb = ref_weld_selected_verts(&mut mb, &weld_sel, 0.01);
        wd_base.push(t0.elapsed().as_secs_f64() * 1e6);

        let mut sc = Scene::new();
        let oi = sc.add_mesh_object("G", weld_mesh.clone());
        sc.active_object = Some(oi);
        let ObjectData::Mesh(mi) = sc.objects[oi].data else { unreachable!() };
        let mut sess = Session::new();
        sess.exec_line(&mut sc, "polyops 1").unwrap();
        sess.exec_line(&mut sc, "mode_set EDIT").unwrap();
        sess.bpy.sel.insert(mi, Sel { verts: weld_sel.iter().copied().collect(), ..Default::default() });
        let t1 = Instant::now();
        sess.exec_line(&mut sc, "op mesh.remove_doubles threshold=0.01").unwrap();
        wd_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert_eq!(sc.meshes[mi].positions.len(), mb.positions.len());
        assert!(sess.bpy.reports.iter().any(|(_, msg)| msg.contains(&format!("Removed {nb}"))));
    }

    // --- Bench 8: Scripted scene lookup & property mutation (N objects * M sets) ---
    let n_objs = if is_debug { 30 } else { 300 };
    let mut script_lines = Vec::with_capacity(n_objs * 3 + 2);
    script_lines.push("polyops 1".to_string());
    for i in 0..n_objs {
        script_lines.push(format!("add_empty Obj_{i:04}"));
    }
    for i in 0..n_objs {
        script_lines.push(format!("set Obj_{i:04}.location 1,2,3"));
        script_lines.push(format!("set Obj_{i:04}.scale 2,2,2"));
    }
    script_lines.push("end".to_string());
    let script_src = script_lines.join("\n");
    let mut sc_opt = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut sc = Scene::new();
        let t1 = Instant::now();
        let rep = run(&mut sc, black_box(&script_src)).unwrap();
        sc_opt.push(t1.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rep.created.len(), n_objs);
    }

    if !is_debug {
        println!("\n=== sex-3d script / bpy Paired Micro-Benchmarks (median of {trials} trials, --release) ===");
        println!("{:<42} {:>12} {:>12} {:>10}", "Benchmark", "Baseline us", "Optimized us", "Speedup");
        let rows: [(&str, f64, f64); 7] = [
            ("tokenize + parse large b64 mesh", median_us(&mut tok_base), median_us(&mut tok_opt)),
            ("mesh_to_options (large b64 mesh)", median_us(&mut ser_base), median_us(&mut ser_opt)),
            ("FCurve::insert (600 chronological keys)", median_us(&mut fci_base), median_us(&mut fci_opt)),
            ("FCurve::evaluate (50k Bezier evals)", median_us(&mut fce_base), median_us(&mut fce_opt)),
            ("State::evaluate (128 objs x 60 frames)", median_us(&mut ste_base), median_us(&mut ste_opt)),
            ("dump_mesh JSON (large mesh + sel)", median_us(&mut dm_base), median_us(&mut dm_opt)),
            ("remove_doubles selected (3.3k verts)", median_us(&mut wd_base), median_us(&mut wd_opt)),
        ];
        for (name, b, o) in rows {
            println!("{:<42} {:>12.1} {:>12.1} {:>9.2}x", name, b, o, b / o.max(0.001));
        }
        println!("{:<42} {:>12} {:>12.1} {:>10}", "script::run (300 objs + 600 sets)", "-", median_us(&mut sc_opt), "-");
    }
}
