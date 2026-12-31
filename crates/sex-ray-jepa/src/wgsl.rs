// SPDX-License-Identifier: Apache-2.0 OR MIT
//! WGSL struct declarations and drop-in adaptive-SPP helper module matching the Rust POD layouts
//! in [`crate`] (`TileBudgetOut` 16 B, `TileGbufferSummary` 32 B, `FrameAction` 32 B,
//! `PluckerRayQuery` 32 B).

macro_rules! wgsl_tile_budget_struct {
    () => {
        "struct TileBudgetOut {
    spp: u32,
    surprise_q16: u32,
    blind_spot_mask: u32,
    pad: u32,
};"
    };
}

macro_rules! wgsl_tile_gbuffer_summary_struct {
    () => {
        "struct TileGbufferSummary {
    albedo_mean: f32,
    normal_var: f32,
    depth_var: f32,
    edge_factor: f32,
    disocclusion_flag: u32,
    prev_lum_mean: f32,
    prev_aces_var: f32,
    depth_mean: f32,
};"
    };
}

macro_rules! wgsl_frame_action_struct {
    () => {
        "struct FrameAction {
    dx: f32,
    dy: f32,
    dz: f32,
    dyaw: f32,
    dpitch: f32,
    delta_light_flux: f32,
    pulse_state: u32,
    pad: u32,
};"
    };
}

macro_rules! wgsl_plucker_ray_query_struct {
    () => {
        "struct PluckerRayQuery {
    dir_t: vec4<f32>,
    moment_flags: vec4<f32>,
};"
    };
}

/// Exact WGSL struct declaration matching [`crate::TileBudgetOut`] (16 bytes, `array<TileBudgetOut>`).
pub const WGSL_TILE_BUDGET_STRUCT: &str = wgsl_tile_budget_struct!();

/// Exact WGSL struct declaration matching [`crate::TileGbufferSummary`] (32 bytes).
pub const WGSL_TILE_GBUFFER_SUMMARY_STRUCT: &str = wgsl_tile_gbuffer_summary_struct!();

/// Exact WGSL struct declaration matching [`crate::FrameAction`] (32 bytes).
pub const WGSL_FRAME_ACTION_STRUCT: &str = wgsl_frame_action_struct!();

/// Exact WGSL struct declaration matching [`crate::PluckerRayQuery`] (32 bytes, Memor §5.4 Fig. 10).
pub const WGSL_PLUCKER_RAY_QUERY_STRUCT: &str = wgsl_plucker_ray_query_struct!();

/// Complete, standalone WGSL helper module ready to `#include` directly into `foreplay-render`
/// ray-query shaders consuming `@group(2) @binding(0) var<storage, read> tile_budgets`.
pub const WGSL_RAY_JEPA_ADAPTIVE_SPP: &str = concat!(
    "// SPDX-License-Identifier: Apache-2.0 OR MIT\n",
    "// Auto-matched Ray-JEPA adaptive-SPP shader helper (`sex-ray-jepa`).\n\n",
    wgsl_tile_budget_struct!(),
    "\n\n",
    wgsl_tile_gbuffer_summary_struct!(),
    "\n\n",
    wgsl_frame_action_struct!(),
    "\n\n",
    wgsl_plucker_ray_query_struct!(),
    "\n\n",
    "const RAY_JEPA_BLIND_SPOT_FIREFLY: u32 = 1u;\n",
    "const RAY_JEPA_BLIND_SPOT_CLAMPED: u32 = 2u;\n",
    "const RAY_JEPA_BLIND_SPOT_DISOCCLUSION: u32 = 4u;\n",
    "const RAY_JEPA_BLIND_SPOT_ENERGY_DRIFT: u32 = 8u;\n",
    "const RAY_JEPA_BLIND_SPOT_LIGHT_PULSE_SURGE: u32 = 16u;\n",
    "const RAY_JEPA_BLIND_SPOT_LIGHT_PULSE_DECAY: u32 = 32u;\n\n",
    "@group(2) @binding(0) var<storage, read> tile_budgets: array<TileBudgetOut>;\n\n",
    "fn ray_jepa_tile_index(pixel: vec2<u32>, grid_w: u32, tile_size: u32) -> u32 {\n",
    "    let n = arrayLength(&tile_budgets);\n",
    "    let ts = max(tile_size, 1u);\n",
    "    let tx = pixel.x / ts;\n",
    "    if (n == 0u || grid_w == 0u || tx >= grid_w || tx >= n) {\n",
    "        return n;\n",
    "    }\n",
    "    let ty = pixel.y / ts;\n",
    "    if (ty > (n - 1u - tx) / grid_w) {\n",
    "        return n;\n",
    "    }\n",
    "    return ty * grid_w + tx;\n",
    "}\n\n",
    "fn ray_jepa_tile_spp(pixel: vec2<u32>, grid_w: u32, tile_size: u32) -> u32 {\n",
    "    let idx = ray_jepa_tile_index(pixel, grid_w, tile_size);\n",
    "    if (idx >= arrayLength(&tile_budgets)) {\n",
    "        return 1u;\n",
    "    }\n",
    "    return max(tile_budgets[idx].spp, 1u);\n",
    "}\n\n",
    "fn ray_jepa_is_blind_spot(pixel: vec2<u32>, grid_w: u32, tile_size: u32) -> bool {\n",
    "    let idx = ray_jepa_tile_index(pixel, grid_w, tile_size);\n",
    "    if (idx >= arrayLength(&tile_budgets)) {\n",
    "        return false;\n",
    "    }\n",
    "    return tile_budgets[idx].blind_spot_mask != 0u;\n",
    "}\n\n",
    "fn ray_jepa_sanitize_f32(x: f32) -> f32 {\n",
    "    let finite = (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;\n",
    "    return select(0.0, clamp(x, -1.0e6, 1.0e6), finite);\n",
    "}\n\n",
    "fn ray_jepa_sanitize_vec3(v: vec3<f32>) -> vec3<f32> {\n",
    "    let finite = (bitcast<vec3<u32>>(v) & vec3<u32>(0x7F800000u)) != vec3<u32>(0x7F800000u);\n",
    "    return select(vec3<f32>(0.0), clamp(v, vec3<f32>(-1.0e6), vec3<f32>(1.0e6)), finite);\n",
    "}\n\n",
    "fn ray_jepa_plucker_from_ray(o: vec3<f32>, d: vec3<f32>, delta_t: f32, tile_idx: u32) -> PluckerRayQuery {\n",
    "    let os = ray_jepa_sanitize_vec3(o);\n",
    "    let ds = ray_jepa_sanitize_vec3(d);\n",
    "    let dt = ray_jepa_sanitize_f32(delta_t);\n",
    "    let len_sq = dot(ds, ds);\n",
    "    let valid = len_sq > 1.0e-24 && ((bitcast<u32>(len_sq) & 0x7F800000u) != 0x7F800000u);\n",
    "    let safe_len_sq = select(1.0, len_sq, valid);\n",
    "    let dn = select(vec3<f32>(0.0, 0.0, -1.0), ds * inverseSqrt(safe_len_sq), valid);\n",
    "    let m = cross(os, dn);\n",
    "    return PluckerRayQuery(\n",
    "        vec4<f32>(dn, dt),\n",
    "        vec4<f32>(m, bitcast<f32>(tile_idx)),\n",
    "    );\n",
    "}\n"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FrameAction, PluckerRayQuery, TileBudgetOut, TileGbufferSummary, BLIND_SPOT_CLAMPED,
        BLIND_SPOT_DISOCCLUSION, BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY,
        BLIND_SPOT_LIGHT_PULSE_DECAY, BLIND_SPOT_LIGHT_PULSE_SURGE,
    };
    use core::mem::{align_of, offset_of, size_of};

    const MAX_FIELDS: usize = 16;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct WgslField<'a> {
        name: &'a str,
        ty: &'a str,
        offset: usize,
    }

    fn parse_wgsl_struct_layout<'a>(
        wgsl: &'a str,
        struct_name: &str,
        out: &mut [WgslField<'a>; MAX_FIELDS],
    ) -> (usize, usize, usize) {
        let mut cursor = 0usize;
        let mut field_count = 0usize;
        let mut max_align = 1usize;

        let mut lines = wgsl.lines();
        let mut in_struct = false;
        for line in &mut lines {
            let trimmed = line.trim();
            if !in_struct {
                if let Some(rest) = trimmed.strip_prefix("struct ") {
                    let name = rest.split(|c: char| c.is_whitespace() || c == '{').next().unwrap_or("");
                    if name == struct_name {
                        in_struct = true;
                    }
                }
                continue;
            }
            if trimmed.starts_with('}') {
                break;
            }
            if trimmed.is_empty() || trimmed.starts_with("//") {
                continue;
            }
            let entry = trimmed.trim_end_matches(',').trim();
            let (name, ty) = entry.split_once(':').expect("wgsl field must be `name: type`");
            let name = name.trim();
            let ty = ty.trim();
            let (sz, al) = match ty {
                "f32" | "u32" | "i32" => (4usize, 4usize),
                "vec4<f32>" | "vec4<u32>" | "vec4<i32>" => (16usize, 16usize),
                other => panic!("unsupported WGSL type in test parser: {other}"),
            };
            cursor = (cursor + al - 1) & !(al - 1);
            if al > max_align {
                max_align = al;
            }
            out[field_count] = WgslField {
                name,
                ty,
                offset: cursor,
            };
            field_count += 1;
            cursor += sz;
        }
        assert!(in_struct, "missing WGSL struct `{struct_name}`");
        let total_size = (cursor + max_align - 1) & !(max_align - 1);
        (field_count, total_size, max_align)
    }

    #[test]
    fn wgsl_struct_offsets_match_rust_pod_layouts() {
        let empty = WgslField {
            name: "",
            ty: "",
            offset: 0,
        };

        let mut budget_fields = [empty; MAX_FIELDS];
        let (n_b, sz_b, al_b) =
            parse_wgsl_struct_layout(WGSL_RAY_JEPA_ADAPTIVE_SPP, "TileBudgetOut", &mut budget_fields);
        assert_eq!(sz_b, 16);
        assert_eq!(sz_b, size_of::<TileBudgetOut>());
        assert_eq!(al_b, align_of::<TileBudgetOut>());
        assert_eq!(
            &budget_fields[..n_b],
            &[
                WgslField { name: "spp", ty: "u32", offset: offset_of!(TileBudgetOut, spp) },
                WgslField { name: "surprise_q16", ty: "u32", offset: offset_of!(TileBudgetOut, surprise_q16) },
                WgslField { name: "blind_spot_mask", ty: "u32", offset: offset_of!(TileBudgetOut, blind_spot_mask) },
                WgslField { name: "pad", ty: "u32", offset: offset_of!(TileBudgetOut, pad) },
            ]
        );

        let mut gbuf_fields = [empty; MAX_FIELDS];
        let (n_g, sz_g, al_g) = parse_wgsl_struct_layout(
            WGSL_RAY_JEPA_ADAPTIVE_SPP,
            "TileGbufferSummary",
            &mut gbuf_fields,
        );
        assert_eq!(sz_g, 32);
        assert_eq!(sz_g, size_of::<TileGbufferSummary>());
        assert_eq!(al_g, align_of::<TileGbufferSummary>());
        assert_eq!(
            &gbuf_fields[..n_g],
            &[
                WgslField { name: "albedo_mean", ty: "f32", offset: offset_of!(TileGbufferSummary, albedo_mean) },
                WgslField { name: "normal_var", ty: "f32", offset: offset_of!(TileGbufferSummary, normal_var) },
                WgslField { name: "depth_var", ty: "f32", offset: offset_of!(TileGbufferSummary, depth_var) },
                WgslField { name: "edge_factor", ty: "f32", offset: offset_of!(TileGbufferSummary, edge_factor) },
                WgslField { name: "disocclusion_flag", ty: "u32", offset: offset_of!(TileGbufferSummary, disocclusion_flag) },
                WgslField { name: "prev_lum_mean", ty: "f32", offset: offset_of!(TileGbufferSummary, prev_lum_mean) },
                WgslField { name: "prev_aces_var", ty: "f32", offset: offset_of!(TileGbufferSummary, prev_aces_var) },
                WgslField { name: "depth_mean", ty: "f32", offset: offset_of!(TileGbufferSummary, depth_mean) },
            ]
        );

        let mut act_fields = [empty; MAX_FIELDS];
        let (n_a, sz_a, al_a) =
            parse_wgsl_struct_layout(WGSL_RAY_JEPA_ADAPTIVE_SPP, "FrameAction", &mut act_fields);
        assert_eq!(sz_a, 32);
        assert_eq!(sz_a, size_of::<FrameAction>());
        assert_eq!(al_a, align_of::<FrameAction>());
        assert_eq!(
            &act_fields[..n_a],
            &[
                WgslField { name: "dx", ty: "f32", offset: offset_of!(FrameAction, dx) },
                WgslField { name: "dy", ty: "f32", offset: offset_of!(FrameAction, dy) },
                WgslField { name: "dz", ty: "f32", offset: offset_of!(FrameAction, dz) },
                WgslField { name: "dyaw", ty: "f32", offset: offset_of!(FrameAction, dyaw) },
                WgslField { name: "dpitch", ty: "f32", offset: offset_of!(FrameAction, dpitch) },
                WgslField { name: "delta_light_flux", ty: "f32", offset: offset_of!(FrameAction, delta_light_flux) },
                WgslField { name: "pulse_state", ty: "u32", offset: offset_of!(FrameAction, pulse_state) },
                WgslField { name: "pad", ty: "u32", offset: offset_of!(FrameAction, pad) },
            ]
        );

        let mut plucker_fields = [empty; MAX_FIELDS];
        let (n_p, sz_p, al_p) = parse_wgsl_struct_layout(
            WGSL_RAY_JEPA_ADAPTIVE_SPP,
            "PluckerRayQuery",
            &mut plucker_fields,
        );
        assert_eq!(sz_p, 32);
        assert_eq!(sz_p, size_of::<PluckerRayQuery>());
        assert_eq!(al_p, 16);
        assert_eq!(al_p, align_of::<PluckerRayQuery>());
        assert_eq!(
            &plucker_fields[..n_p],
            &[
                WgslField {
                    name: "dir_t",
                    ty: "vec4<f32>",
                    offset: offset_of!(PluckerRayQuery, dir_t),
                },
                WgslField {
                    name: "moment_flags",
                    ty: "vec4<f32>",
                    offset: offset_of!(PluckerRayQuery, moment_flags),
                },
            ]
        );
    }

    #[test]
    fn wgsl_adaptive_spp_module_has_binding_helpers_and_matching_flags() {
        let m = WGSL_RAY_JEPA_ADAPTIVE_SPP;
        assert!(m.contains(WGSL_TILE_BUDGET_STRUCT));
        assert!(m.contains(WGSL_TILE_GBUFFER_SUMMARY_STRUCT));
        assert!(m.contains(WGSL_FRAME_ACTION_STRUCT));
        assert!(m.contains(WGSL_PLUCKER_RAY_QUERY_STRUCT));
        assert!(m.contains("@group(2) @binding(0) var<storage, read> tile_budgets: array<TileBudgetOut>;"));
        assert!(m.contains("fn ray_jepa_tile_spp(pixel: vec2<u32>, grid_w: u32, tile_size: u32) -> u32"));
        assert!(m.contains("fn ray_jepa_is_blind_spot(pixel: vec2<u32>, grid_w: u32, tile_size: u32) -> bool"));
        assert!(m.contains(
            "fn ray_jepa_plucker_from_ray(o: vec3<f32>, d: vec3<f32>, delta_t: f32, tile_idx: u32) -> PluckerRayQuery"
        ));
        assert!(m.contains("vec3<f32>(0.0, 0.0, -1.0)"));
        assert!(m.contains("0x7F800000u"));
        assert!(m.contains("clamp(x, -1.0e6, 1.0e6)"));
        assert!(m.contains("arrayLength(&tile_budgets)"));
        assert!(m.contains("n == 0u || grid_w == 0u || tx >= grid_w || tx >= n"));
        assert!(m.contains("ty > (n - 1u - tx) / grid_w"));

        // Verify balanced braces and parens across the whole module.
        let mut braces = 0i32;
        let mut parens = 0i32;
        for ch in m.chars() {
            match ch {
                '{' => braces += 1,
                '}' => braces -= 1,
                '(' => parens += 1,
                ')' => parens -= 1,
                _ => {}
            }
            assert!(braces >= 0 && parens >= 0);
        }
        assert_eq!(braces, 0);
        assert_eq!(parens, 0);

        // Verify WGSL blind-spot constants match Rust constants verbatim.
        let checks = [
            ("RAY_JEPA_BLIND_SPOT_FIREFLY", BLIND_SPOT_FIREFLY),
            ("RAY_JEPA_BLIND_SPOT_CLAMPED", BLIND_SPOT_CLAMPED),
            ("RAY_JEPA_BLIND_SPOT_DISOCCLUSION", BLIND_SPOT_DISOCCLUSION),
            ("RAY_JEPA_BLIND_SPOT_ENERGY_DRIFT", BLIND_SPOT_ENERGY_DRIFT),
            ("RAY_JEPA_BLIND_SPOT_LIGHT_PULSE_SURGE", BLIND_SPOT_LIGHT_PULSE_SURGE),
            ("RAY_JEPA_BLIND_SPOT_LIGHT_PULSE_DECAY", BLIND_SPOT_LIGHT_PULSE_DECAY),
        ];
        for (name, expected) in checks {
            let mut matched = false;
            for line in m.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("const ") {
                    if let Some(after) = rest.strip_prefix(name) {
                        let rhs = after
                            .split('=')
                            .nth(1)
                            .expect("const value")
                            .trim()
                            .trim_end_matches(';')
                            .trim_end_matches('u');
                        let parsed: u32 = rhs.parse().expect("u32 const literal");
                        assert_eq!(parsed, expected, "{name} mismatch");
                        matched = true;
                    }
                }
            }
            assert!(matched, "missing WGSL const {name}");
        }
    }
}
