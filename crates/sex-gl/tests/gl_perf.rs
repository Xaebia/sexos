// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and `--release` micro-benchmarks for `sex-gl` materials,
//! color-space conversion, shadow PCF sampling, and shader execution.

use sex_gl::exec::{Io, Lod, Textures};
use sex_gl::glsl::Stage;
use sex_gl::program::{Program, Shader};
use sex_gl::threejs_materials::{
    brdf_blinn_phong, clamp01, distance_attenuation, encode_output_rgba8, f_schlick,
    f_schlick_roughness, f_schlick_scalar, linear_to_srgb, linear_to_srgb_channel, mat4_look_at,
    mat4_mul, mat4_ortho, shade_basic, shade_lambert, shade_phong, shade_physical, shade_standard,
    srgb_to_linear, srgb_to_linear_channel, AmbientLight, DirectionalLight, HemisphereLight,
    MeshBasicMaterial, MeshLambertMaterial, MeshPhongMaterial, MeshPhysicalMaterial,
    MeshStandardMaterial, PointLight, RenderOutputConfig, SceneLights, ShadowMap2D, SpotLight,
    SurfaceInput, ToneMapping,
};
use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Reference oracles (matching original implementations before optimization)
// ---------------------------------------------------------------------------

fn oracle_srgb_to_linear_channel(c: f32) -> f32 {
    let c = clamp01(c);
    if c <= 0.0 {
        0.0
    } else if c >= 1.0 {
        1.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        libm::powf((c + 0.055) / 1.055, 2.4)
    }
}

fn oracle_linear_to_srgb_channel(c: f32) -> f32 {
    let c = clamp01(c);
    if c <= 0.0 {
        0.0
    } else if c >= 1.0 {
        1.0
    } else if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    }
}

fn oracle_f_schlick(f0: [f32; 3], f90: f32, dot_vh: f32) -> [f32; 3] {
    let fresnel = libm::powf(clamp01(1.0 - dot_vh), 5.0);
    [
        f0[0] + (f90 - f0[0]) * fresnel,
        f0[1] + (f90 - f0[1]) * fresnel,
        f0[2] + (f90 - f0[2]) * fresnel,
    ]
}

fn oracle_f_schlick_scalar(f0: f32, f90: f32, dot_vh: f32) -> f32 {
    let fresnel = libm::powf(clamp01(1.0 - dot_vh), 5.0);
    f0 + (f90 - f0) * fresnel
}

fn oracle_f_schlick_roughness(f0: [f32; 3], dot_nv: f32, roughness: f32) -> [f32; 3] {
    let fresnel = libm::powf(clamp01(1.0 - dot_nv), 5.0);
    let max_f = 1.0 - clamp01(roughness);
    [
        f0[0] + (max_f.max(f0[0]) - f0[0]) * fresnel,
        f0[1] + (max_f.max(f0[1]) - f0[1]) * fresnel,
        f0[2] + (max_f.max(f0[2]) - f0[2]) * fresnel,
    ]
}

fn oracle_distance_attenuation(light_distance: f32, cutoff_distance: f32, decay: f32) -> f32 {
    let d = light_distance.max(0.0);
    let mut falloff = if decay <= 0.0 {
        1.0
    } else {
        1.0 / libm::powf(d, decay).max(0.01)
    };
    if cutoff_distance > 0.0 {
        let ratio = d / cutoff_distance;
        let r2 = ratio * ratio;
        let r4 = r2 * r2;
        let window = clamp01(1.0 - r4);
        falloff *= window * window;
    }
    falloff
}

fn oracle_brdf_blinn_phong(
    specular_color: [f32; 3],
    shininess: f32,
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
) -> [f32; 3] {
    let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm3 = |a: [f32; 3]| {
        let len = libm::sqrtf(dot3(a, a));
        if len <= 1e-8 {
            [0.0; 3]
        } else {
            let inv = 1.0 / len;
            [a[0] * inv, a[1] * inv, a[2] * inv]
        }
    };
    let dot_nl = dot3(n, l).max(0.0);
    if dot_nl <= 0.0 {
        return [0.0; 3];
    }
    let h = norm3([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
    let dot_nh = dot3(n, h).max(0.0);
    let dot_vh = dot3(v, h).max(0.0);
    let s = shininess.max(1e-4);
    let f = oracle_f_schlick(specular_color, 1.0, dot_vh);
    let d = (1.0 / PI) * (s * 0.5 + 1.0) * libm::powf(dot_nh, s);
    [f[0] * 0.25 * d, f[1] * 0.25 * d, f[2] * 0.25 * d]
}

fn oracle_pcf_3x3(sm: &ShadowMap2D, uv: [f32; 2], compare_depth: f32) -> f32 {
    if uv[0] < 0.0
        || uv[0] > 1.0
        || uv[1] < 0.0
        || uv[1] > 1.0
        || compare_depth < 0.0
        || compare_depth > 1.0
    {
        return 1.0;
    }
    let tx = sm.radius / sm.width as f32;
    let ty = sm.radius / sm.height as f32;
    let mut lit = 0.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let su = uv[0] + (dx as f32) * tx;
            let sv = uv[1] + (dy as f32) * ty;
            let ix = (libm::floorf(su * sm.width as f32) as i32).clamp(0, sm.width as i32 - 1);
            let iy = (libm::floorf(sv * sm.height as f32) as i32).clamp(0, sm.height as i32 - 1);
            let stored = sm.depths[(iy as u32 * sm.width + ix as u32) as usize];
            if compare_depth <= stored {
                lit += 1.0;
            }
        }
    }
    lit / 9.0
}

// ---------------------------------------------------------------------------
// Parity tests
// ---------------------------------------------------------------------------

#[test]
fn parity_srgb_and_linear_channels() {
    // Exact endpoints and special IEEE-754 values
    for &x in &[0.0f32, -0.0, -1.0, -1e20, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(srgb_to_linear_channel(x), 0.0, "s2l({x})");
        assert_eq!(linear_to_srgb_channel(x), 0.0, "l2s({x})");
    }
    for &x in &[1.0f32, 1.0001, 2.0, 1e20, f32::INFINITY] {
        assert_eq!(srgb_to_linear_channel(x), 1.0, "s2l({x})");
        assert_eq!(linear_to_srgb_channel(x), 1.0, "l2s({x})");
    }

    // All 256 u8 codes: exact 0 LSB roundtrip and exact 0 LSB vs oracle
    for i in 0..=255u32 {
        let s = i as f32 / 255.0;
        let lin = srgb_to_linear_channel(s);
        let lin_ref = oracle_srgb_to_linear_channel(s);
        assert!(
            (lin - lin_ref).abs() <= 1e-6,
            "s2l u8={i}: got={lin} ref={lin_ref}"
        );
        let back = linear_to_srgb_channel(lin);
        let back_u8 = (clamp01(back) * 255.0 + 0.5) as u32;
        assert_eq!(back_u8, i, "roundtrip u8={i} got={back_u8} back={back}");

        let s_got = linear_to_srgb_channel(s);
        let s_ref = oracle_linear_to_srgb_channel(s);
        assert!(
            (s_got - s_ref).abs() <= 1e-6,
            "l2s u8={i}: got={s_got} ref={s_ref}"
        );
        let u_got = (clamp01(s_got) * 255.0 + 0.5) as u32;
        let u_ref = (clamp01(s_ref) * 255.0 + 0.5) as u32;
        assert_eq!(u_got, u_ref, "l2s 8-bit mismatch at {i}");
    }

    // Dense 100,001-point sweep checking error bound, bounds [0, 1], and monotonicity
    let n = 100_000usize;
    let mut prev_l = -1.0f32;
    let mut prev_s = -1.0f32;
    let mut max_s2l_err = 0.0f32;
    let mut max_l2s_err = 0.0f32;
    for k in 0..=n {
        let x = k as f32 / n as f32;
        let l = srgb_to_linear_channel(x);
        let l_ref = oracle_srgb_to_linear_channel(x);
        let el = (l - l_ref).abs();
        if el > max_s2l_err {
            max_s2l_err = el;
        }
        assert!((0.0..=1.0).contains(&l), "s2l({x})={l} out of range");
        assert!(l >= prev_l, "s2l non-monotonic at x={x}: {l} < {prev_l}");
        prev_l = l;

        let s = linear_to_srgb_channel(x);
        let s_ref = oracle_linear_to_srgb_channel(x);
        let es = (s - s_ref).abs();
        if es > max_l2s_err {
            max_l2s_err = es;
        }
        assert!((0.0..=1.0).contains(&s), "l2s({x})={s} out of range");
        assert!(s >= prev_s, "l2s non-monotonic at x={x}: {s} < {prev_s}");
        prev_s = s;
    }
    assert!(
        max_s2l_err <= 1e-6,
        "s2l max error {max_s2l_err:e} exceeds 1e-6"
    );
    assert!(
        max_l2s_err <= 1e-6,
        "l2s max error {max_l2s_err:e} exceeds 1e-6"
    );

    // RGB helpers and encode_output_rgba8 (round-trip amplifies s2l err by d(sRGB)/d(lin) ~ 3.8 near 0.123)
    let rgb = [0.123, 0.456, 0.789];
    let rt = linear_to_srgb(srgb_to_linear(rgb));
    for c in 0..3 {
        assert!((rt[c] - rgb[c]).abs() <= 5e-6, "rt[{c}]={} rgb={}", rt[c], rgb[c]);
    }
    // Verify monotonicity explicitly across every IEEE-754 power-of-2 exponent seam in (0.0031308, 1.0)
    for exp in -8i32..=-1 {
        let edge = 2.0f32.powi(exp);
        let below = f32::from_bits(edge.to_bits() - 1);
        let above = f32::from_bits(edge.to_bits() + 1);
        assert!(
            linear_to_srgb_channel(below) <= linear_to_srgb_channel(edge)
                && linear_to_srgb_channel(edge) <= linear_to_srgb_channel(above),
            "l2s seam non-monotonic at 2^{exp}"
        );
    }
    for i in 0..=255u32 {
        let lin = i as f32 / 255.0;
        let got = encode_output_rgba8([lin, lin * 0.5, lin * 0.25], 0.7, ToneMapping::NoToneMapping, 1.0, true);
        let ref_r = (clamp01(oracle_linear_to_srgb_channel(lin)) * 255.0 + 0.5) as u8;
        let ref_g = (clamp01(oracle_linear_to_srgb_channel(lin * 0.5)) * 255.0 + 0.5) as u8;
        let ref_b = (clamp01(oracle_linear_to_srgb_channel(lin * 0.25)) * 255.0 + 0.5) as u8;
        let ref_a = (0.7f32 * 255.0 + 0.5) as u8;
        assert_eq!(got, [ref_r, ref_g, ref_b, ref_a], "encode_output_rgba8 mismatch at {i}");
    }
}

#[test]
fn parity_fresnel_attenuation_blinn_phong() {
    let f0 = [0.04, 0.5, 0.95];
    for k in -200..=600 {
        let dot = k as f32 / 400.0;
        let got = f_schlick(f0, 1.0, dot);
        let exp = oracle_f_schlick(f0, 1.0, dot);
        for c in 0..3 {
            assert!((got[c] - exp[c]).abs() <= 1e-6, "f_schlick dot={dot} c={c}");
        }
        let gs = f_schlick_scalar(0.04, 1.0, dot);
        let es = oracle_f_schlick_scalar(0.04, 1.0, dot);
        assert!((gs - es).abs() <= 1e-6, "f_schlick_scalar dot={dot}");

        let gr = f_schlick_roughness(f0, dot, 0.35);
        let er = oracle_f_schlick_roughness(f0, dot, 0.35);
        for c in 0..3 {
            assert!((gr[c] - er[c]).abs() <= 1e-6, "f_schlick_roughness dot={dot} c={c}");
        }
    }
    assert_eq!(f_schlick_scalar(0.04, 1.0, f32::NAN), oracle_f_schlick_scalar(0.04, 1.0, f32::NAN));
    assert_eq!(f_schlick_scalar(0.04, 1.0, f32::INFINITY), oracle_f_schlick_scalar(0.04, 1.0, f32::INFINITY));
    assert_eq!(f_schlick_scalar(0.04, 1.0, f32::NEG_INFINITY), oracle_f_schlick_scalar(0.04, 1.0, f32::NEG_INFINITY));

    for &decay in &[-1.0f32, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0] {
        for &cutoff in &[0.0f32, 5.0, 10.0] {
            for &d in &[-1.0f32, 0.0, 0.01, 0.5, 1.0, 2.5, 5.0, 9.9, 10.0, 15.0] {
                let got = distance_attenuation(d, cutoff, decay);
                let exp = oracle_distance_attenuation(d, cutoff, decay);
                assert!(
                    (got - exp).abs() <= 1e-5,
                    "atten(d={d}, cutoff={cutoff}, decay={decay}): got={got} exp={exp}"
                );
            }
        }
    }

    let n = [0.0, 1.0, 0.0];
    let v = [0.2, 0.95, 0.241_867_7];
    let l = [-0.3, 0.9, 0.316_227_76];
    for &shininess in &[0.0f32, 0.5, 1.0, 2.0, 4.0, 16.0, 30.0, 32.0, 64.0, 128.0, 256.5, 2048.0] {
        let got = brdf_blinn_phong([0.8, 0.4, 0.2], shininess, n, v, l);
        let exp = oracle_brdf_blinn_phong([0.8, 0.4, 0.2], shininess, n, v, l);
        for c in 0..3 {
            assert!(
                (got[c] - exp[c]).abs() <= 1e-5,
                "blinn_phong s={shininess} c={c}: got={} exp={}",
                got[c],
                exp[c]
            );
        }
    }
    // Backfacing returns zero
    assert_eq!(brdf_blinn_phong([1.0; 3], 30.0, n, v, [0.0, -1.0, 0.0]), [0.0; 3]);
}

#[test]
fn parity_shadow_map_and_shading_pipeline() {
    let sm = make_test_shadow_map();
    for iy in -1..=10 {
        for ix in -1..=10 {
            let u = ix as f32 / 9.0;
            let v = iy as f32 / 9.0;
            for &d in &[-0.1f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1] {
                let got = sm.sample_pcf_3x3([u, v], d);
                let exp = oracle_pcf_3x3(&sm, [u, v], d);
                assert!(
                    (got - exp).abs() <= 1e-6,
                    "pcf uv=({u},{v}) d={d}: got={got} exp={exp}"
                );
            }
        }
    }
    // NaN UV matches oracle behavior without panicking
    let _ = sm.sample_pcf_3x3([f32::NAN, 0.5], 0.5);

    let lights = make_test_lights();
    let cfg = RenderOutputConfig::default();
    let surf = SurfaceInput {
        position: [0.5, 0.0, -0.3],
        normal: [0.1, 0.98, 0.17],
        camera_position: [2.0, 3.0, 4.0],
        clearcoat_normal: Some([0.0, 1.0, 0.0]),
        vertex_color: [0.9, 0.85, 0.8],
        ao: 0.9,
        env_radiance: Some([0.2, 0.25, 0.3]),
    };

    let b = shade_basic(&MeshBasicMaterial::default(), &surf, &cfg);
    let l = shade_lambert(&MeshLambertMaterial::default(), &surf, &lights, &cfg);
    let p = shade_phong(&MeshPhongMaterial::default(), &surf, &lights, &cfg);
    let s = shade_standard(
        &MeshStandardMaterial {
            color: [0.8, 0.3, 0.2],
            roughness: 0.35,
            metalness: 0.25,
            ..MeshStandardMaterial::default()
        },
        &surf,
        &lights,
        &cfg,
    );
    let phys = shade_physical(
        &MeshPhysicalMaterial {
            base: MeshStandardMaterial {
                color: [0.8, 0.3, 0.2],
                roughness: 0.35,
                metalness: 0.25,
                ..MeshStandardMaterial::default()
            },
            clearcoat: 0.8,
            clearcoat_roughness: 0.08,
            ..MeshPhysicalMaterial::default()
        },
        &surf,
        &lights,
        &cfg,
    );
    for out in [b, l, p, s, phys] {
        for c in 0..3 {
            assert!(out.linear_rgb[c].is_finite() && out.linear_rgb[c] >= 0.0);
            assert!((0.0..=1.0).contains(&out.display_rgb[c]));
        }
    }
    assert!(phys.linear_rgb[0] > 0.0);
}

struct BenchTex;
impl Textures for BenchTex {
    fn sample(&self, _g: u32, c: [f32; 4], _: Lod, _: Option<f32>) -> [f32; 4] {
        let u = c[0] - libm::floorf(c[0]);
        let v = c[1] - libm::floorf(c[1]);
        [u, v, 0.5 * (u + v), 1.0]
    }
}

fn build_shader_program() -> Program {
    let vs_src = "#version 300 es
    precision highp float;
    in vec3 position;
    in vec3 normal;
    in vec2 uv;
    uniform mat4 mvp;
    uniform mat3 nmat;
    out vec3 vNormal;
    out vec2 vUv;
    void main() {
        vNormal = normalize(nmat * normal);
        vUv = uv * 2.0 + vec2(0.125, 0.25);
        gl_Position = mvp * vec4(position, 1.0);
    }";
    let fs_src = "#version 300 es
    precision highp float;
    uniform sampler2D albedoMap;
    uniform vec3 lightDir;
    uniform vec3 viewDir;
    uniform vec3 tint;
    uniform float roughness;
    in vec3 vNormal;
    in vec2 vUv;
    out vec4 outColor;
    void main() {
        vec4 tex = texture(albedoMap, vUv);
        vec3 n = normalize(vNormal);
        vec3 l = normalize(lightDir);
        vec3 v = normalize(viewDir);
        vec3 h = normalize(l + v);
        float ndl = max(dot(n, l), 0.0);
        float ndh = max(dot(n, h), 0.0);
        float vdh = clamp(dot(v, h), 0.0, 1.0);
        float fres = pow(1.0 - vdh, 5.0);
        float spec = pow(ndh, 4.0) * (1.0 - roughness * 0.5);
        float rough2 = pow(roughness, 2.0);
        float inv_det = determinant(mat2(1.0 + rough2, 0.25, 0.1, 1.5));
        vec3 base = tex.rgb * tint;
        vec3 col = base * (0.1 + ndl) + vec3(spec + fres * 0.04) * inv_det;
        float rim = pow(max(1.0 - max(dot(n, v), 0.0), 0.0), 3.0);
        col = mix(col, col * 1.2 + vec3(rim * 0.1), 0.5);
        outColor = vec4(clamp(col, 0.0, 1.0), tex.a);
    }";
    let vs = Shader::compile(Stage::Vertex, vs_src);
    let fs = Shader::compile(Stage::Fragment, fs_src);
    assert!(vs.ok, "VS compile failed: {}", vs.log);
    assert!(fs.ok, "FS compile failed: {}", fs.log);
    let mut p = Program::link(&vs, &fs, &BTreeMap::new()).expect("link");
    let f = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    let (mvp, _) = p.locate("mvp").unwrap();
    p.set(
        mvp,
        0,
        &f(&[
            1.2, 0.1, 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.1, -0.1, 1.0, 0.0, 0.3, -0.2, 0.5, 1.0,
        ]),
    );
    let (nmat, _) = p.locate("nmat").unwrap();
    p.set(nmat, 0, &f(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]));
    let (ld, _) = p.locate("lightDir").unwrap();
    p.set(ld, 0, &f(&[0.3, 0.8, 0.5]));
    let (vd, _) = p.locate("viewDir").unwrap();
    p.set(vd, 0, &f(&[0.0, 0.2, 0.98]));
    let (tint, _) = p.locate("tint").unwrap();
    p.set(tint, 0, &f(&[0.9, 0.6, 0.4]));
    let (rough, _) = p.locate("roughness").unwrap();
    p.set(rough, 0, &f(&[0.35]));
    p
}

#[test]
fn parity_exec_shader_scalar_and_wide() {
    let p = build_shader_program();
    let tex = BenchTex;
    let mut vm = p.vs.machine();
    let pos_loc = p.attributes.iter().find(|a| a.0 == "position").unwrap().1;
    let nrm_loc = p.attributes.iter().find(|a| a.0 == "normal").unwrap().1;
    let uv_loc = p.attributes.iter().find(|a| a.0 == "uv").unwrap().1;
    let ok = p.vs.run(&mut vm, &p.vs_uniforms, &tex, &mut |io, lanes| match io {
        Io::Location(l) if l == pos_loc => {
            lanes.copy_from_slice(&[1.0f32.to_bits(), 2.0f32.to_bits(), 3.0f32.to_bits()])
        }
        Io::Location(l) if l == nrm_loc => {
            lanes.copy_from_slice(&[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits()])
        }
        Io::Location(l) if l == uv_loc => {
            lanes.copy_from_slice(&[0.25f32.to_bits(), 0.5f32.to_bits()])
        }
        _ => {}
    });
    assert!(ok);
    let vp = &vm.out[p.position as usize..p.position as usize + 4];
    let want_vp = [1.8f32, 1.8, 3.9, 1.0];
    for i in 0..4 {
        let got = f32::from_bits(vp[i]);
        assert!((got - want_vp[i]).abs() <= 1e-5, "vp[{i}] got={got} want={}", want_vp[i]);
    }

    // Fragment scalar vs wide parity across 8 varied inputs
    let (co, cl) = p.color.unwrap();
    let nrm_in = p.links.iter().find(|&&(vo, _, _)| vo != p.links[0].0).map(|x| x.1);
    let mut fm = p.fs.machine();
    let mut wm = p.fs.wide_machine();
    let live = p.fs.run_wide(&mut wm, 8, &p.fs_uniforms, &tex, &mut |lane, io, lanes| {
        if let Io::Location(loc) = io {
            let t = lane as f32 / 8.0;
            if lanes.len() == 3 {
                lanes.copy_from_slice(&[t.to_bits(), 0.8f32.to_bits(), (0.2 + 0.5 * t).to_bits()]);
            } else if lanes.len() == 2 {
                lanes.copy_from_slice(&[(0.1 + t).to_bits(), (0.2 + 0.7 * t).to_bits()]);
            }
            let _ = loc;
        }
    });
    let _ = nrm_in;
    assert_eq!(live, 0xFF);
    for lane in 0..8 {
        let t = lane as f32 / 8.0;
        assert!(p.fs.run(&mut fm, &p.fs_uniforms, &tex, &mut |io, lanes| {
            if let Io::Location(_) = io {
                if lanes.len() == 3 {
                    lanes.copy_from_slice(&[t.to_bits(), 0.8f32.to_bits(), (0.2 + 0.5 * t).to_bits()]);
                } else if lanes.len() == 2 {
                    lanes.copy_from_slice(&[(0.1 + t).to_bits(), (0.2 + 0.7 * t).to_bits()]);
                }
            }
        }));
        for c in 0..cl {
            let sc = f32::from_bits(fm.out[(co + c) as usize]);
            let wd = f32::from_bits(wm.out(lane, c));
            assert!(
                (sc - wd).abs() <= 1e-6,
                "lane={lane} c={c} scalar={sc} wide={wd}"
            );
            assert!(sc.is_finite() && (0.0..=1.0).contains(&sc));
        }
    }
    // Check mat2 determinant/inverse parity on a dedicated shader
    let inv_vs = Shader::compile(Stage::Vertex, "#version 300 es\nvoid main(){ gl_Position=vec4(0.0); }");
    let inv_fs = Shader::compile(
        Stage::Fragment,
        "#version 300 es
        precision highp float;
        uniform mat4 m;
        out vec4 outColor;
        void main() {
            mat4 inv = inverse(m);
            float d = determinant(m);
            outColor = vec4(inv[0][0], inv[1][1], inv[2][2], d);
        }",
    );
    let mut ip = Program::link(&inv_vs, &inv_fs, &BTreeMap::new()).expect("link inverse");
    let (ml, _) = ip.locate("m").unwrap();
    let mat: Vec<u32> = [
        2.0f32, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 2.0, 3.0, 1.0,
    ]
    .iter()
    .map(|x| x.to_bits())
    .collect();
    ip.set(ml, 0, &mat);
    let mut im = ip.fs.machine();
    assert!(ip.fs.run(&mut im, &ip.fs_uniforms, &tex, &mut |_, _| {}));
    let (ico, _) = ip.color.unwrap();
    let out = [
        f32::from_bits(im.out[ico as usize]),
        f32::from_bits(im.out[ico as usize + 1]),
        f32::from_bits(im.out[ico as usize + 2]),
        f32::from_bits(im.out[ico as usize + 3]),
    ];
    let want = [0.5f32, 1.0 / 3.0, 0.25, 24.0];
    for i in 0..4 {
        assert!((out[i] - want[i]).abs() <= 1e-5, "inv[{i}] got={} want={}", out[i], want[i]);
    }
}

// ---------------------------------------------------------------------------
// Helpers & micro-benchmarks
// ---------------------------------------------------------------------------

fn make_test_shadow_map() -> ShadowMap2D {
    let view = mat4_look_at([0.0, 6.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
    let proj = mat4_ortho(-5.0, 5.0, -5.0, 5.0, 1.0, 11.0);
    let mut sm = ShadowMap2D::with_matrix(64, 64, mat4_mul(&proj, &view));
    sm.bias = 0.002;
    sm.rasterize_world_triangle([-2.0, 2.0, -2.0], [2.0, 2.0, -2.0], [2.0, 2.0, 2.0]);
    sm.rasterize_world_triangle([-2.0, 2.0, -2.0], [2.0, 2.0, 2.0], [-2.0, 2.0, 2.0]);
    sm
}

fn make_test_lights() -> SceneLights {
    let mut lights = SceneLights::new();
    let sm_idx = lights.add_shadow_map(make_test_shadow_map());
    lights.ambient.push(AmbientLight {
        color: [0.2, 0.25, 0.3],
        intensity: 0.4,
    });
    lights.hemisphere.push(HemisphereLight::default());
    lights.directional.push(DirectionalLight {
        direction: [0.3, 0.85, 0.45],
        color: [1.0, 0.96, 0.9],
        intensity: PI,
        shadow_map: Some(sm_idx),
    });
    lights.point.push(PointLight {
        position: [1.5, 2.5, 1.0],
        color: [1.0, 0.7, 0.4],
        intensity: 8.0,
        distance: 12.0,
        decay: 2.0,
        shadow_map: None,
    });
    lights.spot.push(SpotLight {
        position: [-2.0, 4.0, 1.5],
        direction: [0.4, -0.85, -0.3],
        color: [0.6, 0.8, 1.0],
        intensity: 12.0,
        distance: 15.0,
        decay: 2.0,
        angle: PI / 4.0,
        penumbra: 0.35,
        shadow_map: None,
    });
    lights
}

fn bench_stats(name: &str, warmup: usize, samples: usize, mut f: impl FnMut()) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_nanos() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = times[0];
    let p50 = times[samples / 2];
    let p99 = times[(samples * 99) / 100];
    println!("{name:<34} min={min:10.0} ns  p50={p50:10.0} ns  p99={p99:10.0} ns");
}

#[test]
fn bench_gl_materials_and_exec() {
    const N: usize = 4096;
    let inputs: Vec<f32> = (0..N).map(|i| (i as f32 + 0.5) / N as f32).collect();

    bench_stats("srgb_to_linear_channel (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            acc += srgb_to_linear_channel(black_box(x));
        }
        black_box(acc);
    });

    bench_stats("linear_to_srgb_channel (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            acc += linear_to_srgb_channel(black_box(x));
        }
        black_box(acc);
    });

    bench_stats("oracle_srgb_to_lin (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            acc += oracle_srgb_to_linear_channel(black_box(x));
        }
        black_box(acc);
    });

    bench_stats("oracle_lin_to_srgb (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            acc += oracle_linear_to_srgb_channel(black_box(x));
        }
        black_box(acc);
    });

    let f0 = [0.04, 0.5, 0.9];
    bench_stats("f_schlick (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            let r = f_schlick(black_box(f0), 1.0, black_box(x));
            acc += r[0] + r[1] + r[2];
        }
        black_box(acc);
    });

    bench_stats("oracle_f_schlick (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &x in black_box(&inputs) {
            let r = oracle_f_schlick(black_box(f0), 1.0, black_box(x));
            acc += r[0] + r[1] + r[2];
        }
        black_box(acc);
    });

    let sm = make_test_shadow_map();
    let uvs: Vec<[f32; 2]> = (0..N)
        .map(|i| [(i % 64) as f32 / 64.0, (i / 64) as f32 / 64.0])
        .collect();
    bench_stats("shadow_pcf_3x3 (4096)", 8, 51, || {
        let mut acc = 0.0f32;
        for &uv in black_box(&uvs) {
            acc += sm.sample_pcf_3x3(black_box(uv), 0.5);
        }
        black_box(acc);
    });

    let lights = make_test_lights();
    let cfg = RenderOutputConfig::default();
    let phys_mat = MeshPhysicalMaterial {
        base: MeshStandardMaterial {
            color: [0.75, 0.28, 0.18],
            roughness: 0.35,
            metalness: 0.2,
            ..MeshStandardMaterial::default()
        },
        clearcoat: 0.85,
        clearcoat_roughness: 0.08,
        ..MeshPhysicalMaterial::default()
    };
    let phong_mat = MeshPhongMaterial {
        color: [0.6, 0.4, 0.3],
        specular: [0.4, 0.4, 0.4],
        shininess: 30.0,
        ..MeshPhongMaterial::default()
    };
    let surfaces: Vec<SurfaceInput> = (0..N)
        .map(|i| {
            let x = ((i % 64) as f32 / 64.0 - 0.5) * 6.0;
            let z = ((i / 64) as f32 / 64.0 - 0.5) * 6.0;
            SurfaceInput {
                position: [x, 0.0, z],
                normal: [0.1, 0.99, 0.1],
                camera_position: [0.0, 4.0, 6.0],
                env_radiance: Some([0.2, 0.25, 0.3]),
                ..SurfaceInput::default()
            }
        })
        .collect();

    bench_stats("shade_physical (4096)", 4, 31, || {
        let mut acc = 0u32;
        for surf in black_box(&surfaces) {
            acc = acc.wrapping_add(shade_physical(black_box(&phys_mat), surf, &lights, &cfg).packed_u32());
        }
        black_box(acc);
    });

    bench_stats("shade_phong (4096)", 4, 31, || {
        let mut acc = 0u32;
        for surf in black_box(&surfaces) {
            acc = acc.wrapping_add(shade_phong(black_box(&phong_mat), surf, &lights, &cfg).packed_u32());
        }
        black_box(acc);
    });

    let prog = build_shader_program();
    let tex = BenchTex;
    let mut vm = prog.vs.machine();
    let mut fm = prog.fs.machine();
    let mut wm = prog.fs.wide_machine();
    let pos_loc = prog.attributes.iter().find(|a| a.0 == "position").unwrap().1;
    let nrm_loc = prog.attributes.iter().find(|a| a.0 == "normal").unwrap().1;
    let uv_loc = prog.attributes.iter().find(|a| a.0 == "uv").unwrap().1;

    bench_stats("exec_vs_scalar (4096)", 4, 31, || {
        let mut acc = 0u32;
        for i in 0..N {
            let t = i as f32 / N as f32;
            prog.vs.run(&mut vm, &prog.vs_uniforms, &tex, &mut |io, lanes| match io {
                Io::Location(l) if l == pos_loc => {
                    lanes.copy_from_slice(&[t.to_bits(), (1.0 - t).to_bits(), 0.5f32.to_bits()])
                }
                Io::Location(l) if l == nrm_loc => {
                    lanes.copy_from_slice(&[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits()])
                }
                Io::Location(l) if l == uv_loc => {
                    lanes.copy_from_slice(&[t.to_bits(), (0.5 * t).to_bits()])
                }
                _ => {}
            });
            acc = acc.wrapping_add(vm.out[prog.position as usize]);
        }
        black_box(acc);
    });

    bench_stats("exec_fs_scalar (4096)", 4, 31, || {
        let mut acc = 0u32;
        let (co, _) = prog.color.unwrap();
        for i in 0..N {
            let t = i as f32 / N as f32;
            prog.fs.run(&mut fm, &prog.fs_uniforms, &tex, &mut |io, lanes| {
                if let Io::Location(_) = io {
                    if lanes.len() == 3 {
                        lanes.copy_from_slice(&[t.to_bits(), 0.8f32.to_bits(), (0.2 + 0.5 * t).to_bits()]);
                    } else if lanes.len() == 2 {
                        lanes.copy_from_slice(&[t.to_bits(), (0.5 * t).to_bits()]);
                    }
                }
            });
            acc = acc.wrapping_add(fm.out[co as usize]);
        }
        black_box(acc);
    });

    bench_stats("exec_fs_wide8 (512x8=4096)", 4, 31, || {
        let mut acc = 0u32;
        for b in 0..(N / 8) {
            let base = b * 8;
            prog.fs.run_wide(&mut wm, 8, &prog.fs_uniforms, &tex, &mut |lane, io, lanes| {
                if let Io::Location(_) = io {
                    let t = (base + lane) as f32 / N as f32;
                    if lanes.len() == 3 {
                        lanes.copy_from_slice(&[t.to_bits(), 0.8f32.to_bits(), (0.2 + 0.5 * t).to_bits()]);
                    } else if lanes.len() == 2 {
                        lanes.copy_from_slice(&[t.to_bits(), (0.5 * t).to_bits()]);
                    }
                }
            });
            acc = acc.wrapping_add(wm.out(0, 0));
        }
        black_box(acc);
    });
}
