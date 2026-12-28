// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Multi-bounce unbiased Monte Carlo path tracer with NEE + power-heuristic MIS,
//! GGX microfacet metallic reflection, and dielectric Fresnel refraction.

use crate::math::{
    cosine_sample_hemisphere, ggx_d, ggx_pdf_wi, mis_power_heuristic, sample_ggx_half,
    schlick_fresnel_rgb, schlick_fresnel_scalar, smith_g1, Ray, Vec3, INV_PI,
};
use crate::rng::Rng;
use crate::scene::{AreaLight, FrameState, Material, Scene};

pub const MAX_DEPTH: usize = 6;
/// Generous firefly ceiling shared identically by all 4 modes; clamping sets `clamped = true`
/// so the mandatory energy-conservation verifier sees clipped energy explicitly.
pub const FIREFLY_CLAMP: f32 = 40.0;
/// Standard unbiased-friendly indirect clamp applied only after a diffuse bounce
/// (`seen_diffuse == true`) so diffuse->specular->light caustics don't snow flat walls across
/// every mode equally, while keeping primary lights, direct NEE, and camera->glass/metal crisp.
pub const INDIRECT_DIFFUSE_CLAMP: f32 = 8.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct PathSample {
    pub radiance: Vec3,
    pub raw_luminance: f32,
    pub clamped_energy_loss: f32,
    pub albedo: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub roughness: f32,
    pub is_specular: bool,
    pub is_light: bool,
    pub clamped: bool,
}

/// Evaluate one complete Monte Carlo path sample for pixel `(px, py)` at sample index `sample_idx`.
pub fn trace_pixel_sample(
    scene: &Scene,
    frame: &FrameState,
    width: usize,
    height: usize,
    px: usize,
    py: usize,
    sample_idx: u32,
) -> PathSample {
    let mut rng = Rng::for_sample(frame.frame_idx, px, py, sample_idx);
    let (jx, jy) = rng.next_f32_2();
    let ndc_x = (px as f32 + jx) / width as f32;
    let ndc_y = (py as f32 + jy) / height as f32;
    let mut ray = frame.camera.primary_ray(ndc_x, ndc_y);
    let light = &frame.light;

    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut prev_bsdf_pdf = 0.0f32;
    let mut prev_was_specular = true; // camera ray behaves like delta for MIS emitter hit
    let mut seen_diffuse = false;
    let mut clamped_energy_loss = 0.0f32;

    let mut primary_albedo = Vec3::ZERO;
    let mut primary_normal = Vec3::ZERO;
    let mut primary_depth = 1.0f32;
    let mut primary_roughness = 1.0f32;
    let mut primary_specular = false;
    let mut primary_is_light = false;

    for depth in 0..MAX_DEPTH {
        let Some(hit) = scene.intersect(&ray, light, 1e-4, 1e4) else {
            break;
        };

        if depth == 0 {
            primary_depth = (hit.t / 10.0).clamp(0.0, 1.0);
            primary_normal = hit.normal;
            if hit.is_light {
                primary_albedo = Vec3::ONE;
                primary_roughness = 0.0;
                primary_specular = true;
                primary_is_light = true;
            } else {
                primary_albedo = scene.eval_albedo(hit.mat_id, hit.pos);
                match scene.materials[hit.mat_id as usize] {
                    Material::Diffuse { .. } => {
                        primary_roughness = 1.0;
                        primary_specular = false;
                    }
                    Material::Metal { roughness, .. } => {
                        primary_roughness = roughness;
                        primary_specular = true;
                    }
                    Material::Glass { .. } => {
                        primary_roughness = 0.02;
                        primary_specular = true;
                    }
                }
            }
        }

        if hit.is_light {
            let mut emit = if hit.front_face {
                light.emission
            } else {
                light.emission * 0.25
            };
            let weight = if prev_was_specular {
                1.0
            } else {
                let cos_l = (-ray.dir).dot(hit.normal).max(0.0);
                if cos_l > 1e-5 {
                    let pdf_l = (hit.t * hit.t) / (light.area * cos_l).max(1e-6);
                    mis_power_heuristic(prev_bsdf_pdf, pdf_l)
                } else {
                    0.0
                }
            };
            if weight > 0.0 {
                if seen_diffuse {
                    let m = emit.max_component();
                    if m > INDIRECT_DIFFUSE_CLAMP {
                        let scaled = emit * (INDIRECT_DIFFUSE_CLAMP / m);
                        clamped_energy_loss +=
                            throughput.hadamard(emit - scaled).luminance().max(0.0) * weight;
                        emit = scaled;
                    }
                }
                radiance += throughput.hadamard(emit) * weight;
            }
            break;
        }

        let mat = scene.materials[hit.mat_id as usize];
        let wo = -ray.dir;

        match mat {
            Material::Diffuse { .. } => {
                let albedo = scene.eval_albedo(hit.mat_id, hit.pos);
                // NEE direct area-light sample.
                if let Some((mut nee, _)) = eval_nee_diffuse(scene, light, hit.pos, hit.normal, albedo, &mut rng) {
                    if seen_diffuse {
                        let m = nee.max_component();
                        if m > INDIRECT_DIFFUSE_CLAMP {
                            let scaled = nee * (INDIRECT_DIFFUSE_CLAMP / m);
                            clamped_energy_loss +=
                                throughput.hadamard(nee - scaled).luminance().max(0.0);
                            nee = scaled;
                        }
                    }
                    radiance += throughput.hadamard(nee);
                }

                // Indirect cosine-weighted hemisphere bounce.
                let (u1, u2) = rng.next_f32_2();
                let (wi, pdf) = cosine_sample_hemisphere(hit.normal, u1, u2);
                throughput = throughput.hadamard(albedo); // (albedo/pi)*cos / (cos/pi) = albedo
                prev_bsdf_pdf = pdf;
                prev_was_specular = false;
                seen_diffuse = true;
                ray = Ray::new(hit.pos + hit.normal * 1e-4, wi);
            }
            Material::Metal { albedo, roughness } => {
                let alpha = (roughness * roughness).max(0.002);
                let ndv = hit.normal.dot(wo).max(1e-4);

                // NEE direct lighting with GGX MIS.
                if let Some(nee) = eval_nee_ggx(scene, light, hit.pos, hit.normal, wo, albedo, alpha, &mut rng) {
                    radiance += throughput.hadamard(nee);
                }

                // GGX indirect reflection sample.
                let (u1, u2) = rng.next_f32_2();
                let h = sample_ggx_half(hit.normal, alpha, u1, u2);
                let wi = ray.dir.reflect(h).normalize();
                let ndl = hit.normal.dot(wi);
                if ndl <= 1e-4 {
                    break;
                }
                let ndh = hit.normal.dot(h).max(1e-5);
                let vdh = wo.dot(h).max(1e-5);
                let f = schlick_fresnel_rgb(vdh, albedo);
                let g = smith_g1(ndv, alpha) * smith_g1(ndl, alpha);
                let weight = (g * vdh) / (ndv * ndh).max(1e-5);
                throughput = throughput.hadamard(f) * weight.clamp(0.0, 4.0);
                prev_bsdf_pdf = ggx_pdf_wi(hit.normal, wo, wi, alpha);
                prev_was_specular = roughness < 0.05;
                ray = Ray::new(hit.pos + hit.normal * 1e-4, wi);
            }
            Material::Glass { tint, ior } => {
                let etai_over_etat = if hit.front_face { 1.0 / ior } else { ior };
                let cos_theta = wo.dot(hit.normal).clamp(0.0, 1.0);
                let sin_theta_sq = (1.0 - cos_theta * cos_theta).max(0.0);
                let cannot_refract = etai_over_etat * etai_over_etat * sin_theta_sq > 1.0;
                let refl_prob = schlick_fresnel_scalar(cos_theta, ior);

                if !hit.front_face {
                    // Subtle Beer-Lambert glass tint attenuation.
                    let absorb = (Vec3::ONE - tint) * hit.t * 1.4;
                    throughput = throughput.hadamard(Vec3::new(
                        (-absorb.x).exp(),
                        (-absorb.y).exp(),
                        (-absorb.z).exp(),
                    ));
                }

                let pick = rng.next_f32();
                if cannot_refract || pick < refl_prob {
                    let wi = ray.dir.reflect(hit.normal).normalize();
                    ray = Ray::new(hit.pos + hit.normal * 1.5e-4, wi);
                } else if let Some(wi) = Vec3::refract(ray.dir, hit.normal, etai_over_etat) {
                    ray = Ray::new(hit.pos - hit.normal * 1.5e-4, wi);
                } else {
                    let wi = ray.dir.reflect(hit.normal).normalize();
                    ray = Ray::new(hit.pos + hit.normal * 1.5e-4, wi);
                }
                prev_was_specular = true;
                prev_bsdf_pdf = 1.0;
            }
        }

        // Russian roulette after depth 3 to keep unbiased low cost.
        if depth >= 3 {
            let p = throughput.max_component().clamp(0.10, 0.95);
            if rng.next_f32() > p {
                break;
            }
            throughput = throughput / p;
        }
    }

    if !radiance.is_finite() {
        radiance = Vec3::ZERO;
    }
    let raw_luminance = radiance.luminance();
    let max_c = radiance.max_component();
    let mut clamped = clamped_energy_loss > 0.0;
    if max_c > FIREFLY_CLAMP {
        let scaled = radiance * (FIREFLY_CLAMP / max_c);
        clamped_energy_loss += (radiance - scaled).luminance().max(0.0);
        radiance = scaled;
        clamped = true;
    }

    PathSample {
        radiance,
        raw_luminance,
        clamped_energy_loss,
        albedo: primary_albedo,
        normal: primary_normal,
        depth: primary_depth,
        roughness: primary_roughness,
        is_specular: primary_specular,
        is_light: primary_is_light,
        clamped,
    }
}

#[inline]
fn eval_nee_diffuse(
    scene: &Scene,
    light: &AreaLight,
    pos: Vec3,
    normal: Vec3,
    albedo: Vec3,
    rng: &mut Rng,
) -> Option<(Vec3, f32)> {
    let (u1, u2) = rng.next_f32_2();
    let lp = light.sample_point(u1, u2);
    let to_l = lp - pos;
    let dist_sq = to_l.len_sq();
    let dist = dist_sq.sqrt();
    if dist < 1e-4 {
        return None;
    }
    let wi = to_l / dist;
    let ndl = normal.dot(wi);
    if ndl <= 0.0 {
        return None;
    }
    let cos_l = (-wi).dot(light.normal);
    if cos_l <= 1e-5 {
        return None;
    }
    let orig = pos + normal * 1e-4;
    if !scene.visible_to_light(orig, wi, dist) {
        return None;
    }
    let pdf_l = dist_sq / (light.area * cos_l);
    let pdf_bsdf = ndl * INV_PI;
    let w = mis_power_heuristic(pdf_l, pdf_bsdf);
    let contrib = albedo * (INV_PI * ndl * w / pdf_l.max(1e-6));
    Some((contrib.hadamard(light.emission), pdf_l))
}

#[inline]
fn eval_nee_ggx(
    scene: &Scene,
    light: &AreaLight,
    pos: Vec3,
    normal: Vec3,
    wo: Vec3,
    albedo: Vec3,
    alpha: f32,
    rng: &mut Rng,
) -> Option<Vec3> {
    let (u1, u2) = rng.next_f32_2();
    let lp = light.sample_point(u1, u2);
    let to_l = lp - pos;
    let dist_sq = to_l.len_sq();
    let dist = dist_sq.sqrt();
    if dist < 1e-4 {
        return None;
    }
    let wi = to_l / dist;
    let ndl = normal.dot(wi);
    let ndv = normal.dot(wo);
    if ndl <= 1e-4 || ndv <= 1e-4 {
        return None;
    }
    let cos_l = (-wi).dot(light.normal);
    if cos_l <= 1e-5 {
        return None;
    }
    let orig = pos + normal * 1e-4;
    if !scene.visible_to_light(orig, wi, dist) {
        return None;
    }
    let h = (wo + wi).normalize();
    let ndh = normal.dot(h).max(0.0);
    let vdh = wo.dot(h).max(1e-5);
    let d = ggx_d(ndh, alpha);
    let g = smith_g1(ndv, alpha) * smith_g1(ndl, alpha);
    let f = schlick_fresnel_rgb(vdh, albedo);
    let pdf_l = dist_sq / (light.area * cos_l);
    let pdf_bsdf = (d * ndh) / (4.0 * vdh).max(1e-6);
    let w = mis_power_heuristic(pdf_l, pdf_bsdf);
    let brdf_cos = f * ((d * g) / (4.0 * ndv).max(1e-5));
    Some(brdf_cos.hadamard(light.emission) * (w / pdf_l.max(1e-6)))
}
