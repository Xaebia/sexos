// SPDX-License-Identifier: GPL-3.0-only
//! Driver probes for the gates that fail on the RTX but pass on lavapipe (the denoiser, the
//! full renderer and FPRD, which all go through the denoiser's temporal + U-Net dispatches).
//!
//! - `barrier`: one dispatch writes a storage buffer, the next one reads other workgroups'
//!   words. Run in the same compute pass, in two passes, and in two submits. A wrong word
//!   means a missing or weak barrier/cache flush between dispatches.
//! - `halo`: the U-Net's shared-memory pattern (10x10 tile, `workgroupBarrier`, neighbour reads).
//! - `math`: `unpack2x16float`, `pack4x8unorm`, the signed int8 unpack the U-Net uses, and
//!   `pack2x16float` with one constant half (NAK 25.0.3 swapped the halves: blue = 1.0).
//! - `denoiser`: the A/B 4 scene from the gate, frame by frame (mean and RMSE vs the clean
//!   value), so the RTX numbers can be put next to lavapipe's.
//!
//! Prints `[rayshouse.probe] ...` lines; returns true when every probe matched.
use foreplay_render::WgpuRenderDevice;
use foreplay_render::gpu_pathtracer::GpuPathCamera;
use foreplay_render::rays_house::denoiser::{DenoiserPixelInput, ForeplayDenoiser, ForeplayDenoiserConfig};
use foreplay_render::rays_house::{DenoiserGuideAux, RaysHouseSurface};
use bevy_math::Vec3;
use wgpu::util::DeviceExt;

const N: u32 = 1 << 20;

const WRITE: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x + g.y * 65535u * 64u;
    if (i < arrayLength(&x)) { x[i] = i * 3u + 1u; }
}
"#;

const READ: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> y: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = arrayLength(&x);
    let i = g.x + g.y * 65535u * 64u;
    if (i < n) { y[i] = x[(i * 7919u + 104729u) % n]; }
}
"#;

const HALO: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
var<workgroup> tile: array<f32, 100>;
const W: u32 = 64u;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let ox = i32(wg.x * 8u) - 1;
    let oy = i32(wg.y * 8u) - 1;
    let li = lid.y * 8u + lid.x;
    for (var k: u32 = li; k < 100u; k = k + 64u) {
        let tx = clamp(ox + i32(k % 10u), 0, i32(W) - 1);
        let ty = clamp(oy + i32(k / 10u), 0, i32(W) - 1);
        tile[k] = src[u32(ty) * W + u32(tx)];
    }
    workgroupBarrier();
    var s = 0.0;
    for (var dy = 0u; dy < 3u; dy++) { for (var dx = 0u; dx < 3u; dx++) {
        s = s + tile[(lid.y + dy) * 10u + lid.x + dx] * f32(dy * 3u + dx + 1u);
    } }
    dst[gid.y * W + gid.x] = s;
}
"#;

const MATH: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> p: array<u32>;
@group(0) @binding(3) var<storage, read_write> hc: array<u32>;
fn i8lane(word: u32, lane: u32) -> f32 { return f32((i32((word >> (lane * 8u)) & 0xFFu) << 24) >> 24); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= arrayLength(&w)) { return; }
    let h = unpack2x16float(w[i]);
    o[i * 2u] = vec4<f32>(h.x, h.y, i8lane(w[i], 0u), i8lane(w[i], 3u));
    o[i * 2u + 1u] = vec4<f32>(i8lane(w[i], 1u), i8lane(w[i], 2u), 0.0, 0.0);
    let f = vec4<f32>(f32(i & 255u) / 255.0, f32((i >> 3u) & 255u) / 255.0, 0.5, -0.25);
    p[i] = pack4x8unorm(f);
    // The denoiser's last line: one half a constant (NAK 25.0.3 swapped the halves here).
    let x = f32(i) * 0.125;
    hc[i * 2u] = pack2x16float(vec2<f32>(x, 1.0));
    hc[i * 2u + 1u] = pack2x16float(vec2<f32>(-2.0, x));
}
"#;

fn pipe(dev: &wgpu::Device, src: &str) -> wgpu::ComputePipeline {
    let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &m,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn bind(dev: &wgpu::Device, p: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<_> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries })
}

fn storage(dev: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn read_back(dev: &wgpu::Device, q: &wgpu::Queue, b: &wgpu::Buffer) -> Vec<u8> {
    let stg = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: b.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = dev.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(b, 0, &stg, 0, b.size());
    q.submit([e.finish()]);
    stg.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let v = stg.slice(..).get_mapped_range().expect("mapped").to_vec();
    v
}

fn barrier(dev: &wgpu::Device, q: &wgpu::Queue, mode: &str) -> bool {
    let pw = pipe(dev, WRITE);
    let pr = pipe(dev, READ);
    let x = storage(dev, u64::from(N) * 4);
    let y = storage(dev, u64::from(N) * 4);
    let bw = bind(dev, &pw, &[&x]);
    let br = bind(dev, &pr, &[&x, &y]);
    let groups = N / 64;
    match mode {
        "same_pass" => {
            let mut e = dev.create_command_encoder(&Default::default());
            {
                let mut p = e.begin_compute_pass(&Default::default());
                p.set_pipeline(&pw);
                p.set_bind_group(0, &bw, &[]);
                p.dispatch_workgroups(groups, 1, 1);
                p.set_pipeline(&pr);
                p.set_bind_group(0, &br, &[]);
                p.dispatch_workgroups(groups, 1, 1);
            }
            q.submit([e.finish()]);
        }
        "two_passes" => {
            let mut e = dev.create_command_encoder(&Default::default());
            {
                let mut p = e.begin_compute_pass(&Default::default());
                p.set_pipeline(&pw);
                p.set_bind_group(0, &bw, &[]);
                p.dispatch_workgroups(groups, 1, 1);
            }
            {
                let mut p = e.begin_compute_pass(&Default::default());
                p.set_pipeline(&pr);
                p.set_bind_group(0, &br, &[]);
                p.dispatch_workgroups(groups, 1, 1);
            }
            q.submit([e.finish()]);
        }
        _ => {
            for (pl, bg) in [(&pw, &bw), (&pr, &br)] {
                let mut e = dev.create_command_encoder(&Default::default());
                {
                    let mut p = e.begin_compute_pass(&Default::default());
                    p.set_pipeline(pl);
                    p.set_bind_group(0, bg, &[]);
                    p.dispatch_workgroups(groups, 1, 1);
                }
                q.submit([e.finish()]);
            }
        }
    }
    let got: Vec<u32> = bytemuck::cast_slice(&read_back(dev, q, &y)).to_vec();
    let mut wrong = 0u32;
    let mut first = None;
    for (i, &v) in got.iter().enumerate() {
        let j = ((i as u64 * 7919 + 104_729) % u64::from(N)) as u32;
        if v != j * 3 + 1 {
            wrong += 1;
            first.get_or_insert((i, v));
        }
    }
    println!("[rayshouse.probe] barrier mode={mode} words={N} wrong={wrong} first={first:?}");
    wrong == 0
}

fn halo(dev: &wgpu::Device, q: &wgpu::Queue) -> bool {
    let w = 64usize;
    let src: Vec<f32> = (0..w * w).map(|i| ((i * 37) % 101) as f32 * 0.125).collect();
    let sb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&src),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let db = storage(dev, (w * w * 4) as u64);
    let p = pipe(dev, HALO);
    let bg = bind(dev, &p, &[&sb, &db]);
    let mut e = dev.create_command_encoder(&Default::default());
    {
        let mut c = e.begin_compute_pass(&Default::default());
        c.set_pipeline(&p);
        c.set_bind_group(0, &bg, &[]);
        c.dispatch_workgroups(8, 8, 1);
    }
    q.submit([e.finish()]);
    let got: Vec<f32> = bytemuck::cast_slice(&read_back(dev, q, &db)).to_vec();
    let at = |x: i64, y: i64| src[(y.clamp(0, 63) * 64 + x.clamp(0, 63)) as usize];
    let mut wrong = 0;
    let mut first = None;
    for y in 0..64i64 {
        for x in 0..64i64 {
            let mut s = 0.0f32;
            for dy in 0..3i64 {
                for dx in 0..3i64 {
                    s += at(x + dx - 1, y + dy - 1) * (dy * 3 + dx + 1) as f32;
                }
            }
            let g = got[(y * 64 + x) as usize];
            if (g - s).abs() > 1e-3 * s.abs().max(1.0) {
                wrong += 1;
                first.get_or_insert((x, y, g, s));
            }
        }
    }
    println!("[rayshouse.probe] halo pixels=4096 wrong={wrong} first={first:?}");
    wrong == 0
}

fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn math(dev: &wgpu::Device, q: &wgpu::Queue) -> bool {
    let words: Vec<u32> = (0..4096u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9) ^ (i << 7))
        .map(|w| {
            // Keep the halves finite (exponent < 31): NaN/Inf compare badly.
            let fix = |h: u32| if (h >> 10) & 0x1f == 0x1f { h & !0x4000 } else { h };
            fix(w & 0xffff) | (fix(w >> 16) << 16)
        })
        .collect();
    let wb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let ob = storage(dev, (words.len() * 32) as u64);
    let pb = storage(dev, (words.len() * 4) as u64);
    let hb = storage(dev, (words.len() * 8) as u64);
    let p = pipe(dev, MATH);
    let bg = bind(dev, &p, &[&wb, &ob, &pb, &hb]);
    let mut e = dev.create_command_encoder(&Default::default());
    {
        let mut c = e.begin_compute_pass(&Default::default());
        c.set_pipeline(&p);
        c.set_bind_group(0, &bg, &[]);
        c.dispatch_workgroups(words.len() as u32 / 64, 1, 1);
    }
    q.submit([e.finish()]);
    let o: Vec<[f32; 4]> = bytemuck::cast_slice(&read_back(dev, q, &ob)).to_vec();
    let pk: Vec<u32> = bytemuck::cast_slice(&read_back(dev, q, &pb)).to_vec();
    let hc: Vec<u32> = bytemuck::cast_slice(&read_back(dev, q, &hb)).to_vec();
    let (mut bad_h, mut bad_i8, mut bad_pack, mut bad_hc) = (0, 0, 0, 0);
    let mut first = None;
    for (i, &w) in words.iter().enumerate() {
        let lo = f16_to_f32((w & 0xffff) as u16);
        let hi = f16_to_f32((w >> 16) as u16);
        let a = o[i * 2];
        let b = o[i * 2 + 1];
        // Denormal halves may flush to zero on some GPUs; that is allowed.
        let ok = |g: f32, e: f32| g == e || (e.abs() < 6.2e-5 && g == 0.0);
        if !ok(a[0], lo) || !ok(a[1], hi) {
            bad_h += 1;
            first.get_or_insert(("unpack2x16float", i, w, a[0], lo));
        }
        let lane = |l: u32| f32::from(((w >> (l * 8)) & 0xff) as u8 as i8);
        if a[2] != lane(0) || a[3] != lane(3) || b[0] != lane(1) || b[1] != lane(2) {
            bad_i8 += 1;
            first.get_or_insert(("i8lane", i, w, a[2], lane(0)));
        }
        let iu = i as u32;
        let f = [f32::from((iu & 255) as u8) / 255.0, f32::from(((iu >> 3) & 255) as u8) / 255.0, 0.5, 0.0];
        let exp = f.iter().enumerate().fold(0u32, |acc, (k, v)| acc | (((v * 255.0).round() as u32) << (k * 8)));
        if pk[i] != exp {
            bad_pack += 1;
            first.get_or_insert(("pack4x8unorm", i, pk[i], 0.0, exp as f32));
        }
        let x = i as f32 * 0.125;
        let lo0 = f16_to_f32((hc[i * 2] & 0xffff) as u16);
        let hi0 = f16_to_f32((hc[i * 2] >> 16) as u16);
        let lo1 = f16_to_f32((hc[i * 2 + 1] & 0xffff) as u16);
        let hi1 = f16_to_f32((hc[i * 2 + 1] >> 16) as u16);
        // x is exact in f16 below 2048 with 1/8 steps up to 256; compare with f16 tolerance.
        let near = |g: f32, e: f32| (g - e).abs() <= e.abs() * 1e-3 + 1e-3;
        if !near(lo0, x) || hi0 != 1.0 || lo1 != -2.0 || !near(hi1, x) {
            bad_hc += 1;
            first.get_or_insert(("pack2x16float_const", i, hc[i * 2], lo0, x));
        }
    }
    println!("[rayshouse.probe] math words=4096 unpack2x16float_wrong={bad_h} i8_wrong={bad_i8} pack4x8unorm_wrong={bad_pack} pack2x16float_const_wrong={bad_hc} first={first:?}");
    bad_h + bad_i8 + bad_pack + bad_hc == 0
}

fn denoiser(rd: &WgpuRenderDevice) {
    let (w, h) = (32u32, 32u32);
    let n = (w * h) as usize;
    let surfaces = vec![
        RaysHouseSurface {
            pos_depth: [0.0, 0.0, -3.0, 4.0],
            normal_roughness: [0.0, 0.0, 1.0, 0.65],
            albedo_metallic: [0.7, 0.7, 0.7, 0.0],
            motion_flags_id: [0.05, -0.05, 0.0, 1.0],
        };
        n
    ];
    let guides = vec![
        DenoiserGuideAux { diffuse_factor_fog: [0.7, 0.7, 0.7, 1.0], specular_factor_glass: [0.04, 0.04, 0.04, 0.0] };
        n
    ];
    let cam = GpuPathCamera {
        origin: Vec3::new(0.0, 2.2, 4.2),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_radians: 50.0_f32.to_radians(),
        aspect_ratio: 1.0,
        aperture: 0.0,
        focus_dist: 4.5,
    };
    let mut d = ForeplayDenoiser::new(w, h, ForeplayDenoiserConfig::default());
    for f in 0..8u32 {
        let noisy: Vec<DenoiserPixelInput> = (0..n)
            .map(|px| {
                let j = if ((px as u32 + f) & 1) == 0 { 0.35 } else { -0.35 };
                DenoiserPixelInput {
                    diffuse_rgb_refl_dist: [(0.65f32 + j).max(0.05), (0.62f32 + j).max(0.05), (0.58f32 + j).max(0.05), 2.0],
                    specular_rgb_reactive: [0.02, 0.02, 0.02, 0.0],
                    emissive_pad: [0.0; 4],
                }
            })
            .collect();
        let out = d.denoise_frame(rd, &surfaces, &guides, &noisy, &cam, [0.05, -0.05]);
        let px = &out.denoised_hdr;
        let mean: [f64; 3] = std::array::from_fn(|c| px.iter().map(|p| f64::from(p[c])).sum::<f64>() / n as f64);
        let clean = [0.65, 0.62, 0.58];
        let rmse = (px
            .iter()
            .map(|p| (0..3).map(|c| (f64::from(p[c]) - clean[c]).powi(2)).sum::<f64>() / 3.0)
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let (lo, hi) = px.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[0]), hi.max(p[0])));
        println!(
            "[rayshouse.probe] denoiser frame={f} mean=({:.4},{:.4},{:.4}) rmse={rmse:.4} r_min={lo:.4} r_max={hi:.4} px0=({:.4},{:.4},{:.4}) px1=({:.4},{:.4},{:.4})",
            mean[0], mean[1], mean[2], px[0][0], px[0][1], px[0][2], px[1][0], px[1][1], px[1][2]
        );
    }
}

pub fn run(rd: &WgpuRenderDevice) -> bool {
    let (Some(dev), Some(q)) = (rd.device(), rd.queue()) else { return false };
    let mut ok = true;
    for mode in ["same_pass", "two_passes", "two_submits"] {
        ok &= barrier(dev, q, mode);
    }
    ok &= halo(dev, q);
    ok &= math(dev, q);
    denoiser(rd);
    println!("[rayshouse.probe] {}", if ok { "driver probes PASS" } else { "driver probes FAIL" });
    ok
}
