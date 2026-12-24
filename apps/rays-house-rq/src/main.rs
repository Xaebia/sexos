// SPDX-License-Identifier: GPL-3.0-only
//! Rays House ray-query check through wgpu, on SexOS over NVK (and on any Vulkan host).
//!
//! The scene is fp-engine's `ray_query_driver_check_scene_matches_across_backends`
//! (crates/foreplay-render/src/rays_house/backend.rs), exported to `scene.json` with the
//! answers fp-engine's compute BVH and Vulkan ray query agreed on. This program builds the
//! same BLAS/TLAS with wgpu, traces the 192 rays with WGSL `ray_query`, moves instance 1 by a
//! TLAS update and checks every answer. Lines start with `[rayshouse.rq]`.
//! Exit: 0 pass, 1 wrong answers, 10 no GPU, 11 no ray query.
use std::time::Instant;

use wgpu::util::DeviceExt;

#[cfg(target_os = "hermit")]
mod sexos;

const SHADER: &str = r#"
enable wgpu_ray_query;

struct Ray { o_tmin: vec4<f32>, d_tmax: vec4<f32>, flags: vec4<u32> };
struct Hit { t: f32, inst: i32, prim: i32, pad: f32 };

@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<storage, read> rays: array<Ray>;
@group(0) @binding(2) var<storage, read_write> hits: array<Hit>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&rays)) { return; }
    let r = rays[i];
    var flags = 0u;
    if (r.flags.x != 0u) { flags = RAY_FLAG_TERMINATE_ON_FIRST_HIT; }
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(flags, 0xFFu, r.o_tmin.w, r.d_tmax.w, r.o_tmin.xyz, r.d_tmax.xyz));
    rayQueryProceed(&rq);
    let c = rayQueryGetCommittedIntersection(&rq);
    if (c.kind == RAY_QUERY_INTERSECTION_NONE) {
        hits[i] = Hit(-1.0, -1, -1, 0.0);
    } else {
        hits[i] = Hit(c.t, i32(c.instance_custom_data), i32(c.primitive_index), 0.0);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRay {
    o_tmin: [f32; 4],
    d_tmax: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuHit {
    t: f32,
    inst: i32,
    prim: i32,
    pad: f32,
}

struct Scene {
    floor: Vec<[f32; 3]>,
    plate: Vec<[f32; 3]>,
    /// (blas is floor, custom index, row-major 3x4)
    instances: Vec<(bool, u32, [f32; 12])>,
    step2: (u32, [f32; 12]),
    rays: Vec<GpuRay>,
    expected: [Vec<Option<(f32, u32)>>; 2],
}

fn f32s(v: &serde_json::Value) -> Vec<f32> {
    v.as_array().expect("array").iter().map(|x| x.as_f64().expect("number") as f32).collect()
}

fn tris(v: &serde_json::Value) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for t in v.as_array().expect("tris") {
        for p in t.as_array().expect("tri") {
            let p = f32s(p);
            out.push([p[0], p[1], p[2]]);
        }
    }
    out
}

fn m34(v: &serde_json::Value) -> [f32; 12] {
    f32s(v).try_into().expect("3x4")
}

fn load_scene() -> Scene {
    let j: serde_json::Value = serde_json::from_str(include_str!("scene.json")).expect("scene.json");
    let instances = j["instances_step1"]
        .as_array()
        .expect("instances")
        .iter()
        .map(|i| (i["blas"] == "floor", i["custom_index"].as_u64().expect("index") as u32, m34(&i["transform"])))
        .collect();
    let rays = j["rays"]
        .as_array()
        .expect("rays")
        .iter()
        .map(|r| {
            let (o, d) = (f32s(&r["o"]), f32s(&r["d"]));
            GpuRay {
                o_tmin: [o[0], o[1], o[2], r["tmin"].as_f64().expect("tmin") as f32],
                d_tmax: [d[0], d[1], d[2], r["tmax"].as_f64().expect("tmax") as f32],
                flags: [u32::from(r["terminate_on_first_hit"].as_bool().expect("flag")), 0, 0, 0],
            }
        })
        .collect();
    let exp = |k: &str| {
        j[k].as_array()
            .expect("expected")
            .iter()
            .map(|h| (!h.is_null()).then(|| (h["t"].as_f64().expect("t") as f32, h["instance"].as_u64().expect("inst") as u32)))
            .collect()
    };
    Scene {
        floor: tris(&j["blas"]["floor"]),
        plate: tris(&j["blas"]["plate"]),
        instances,
        step2: (j["instances_step2_change"]["custom_index"].as_u64().expect("i") as u32, m34(&j["instances_step2_change"]["transform"])),
        rays,
        expected: [exp("expected_step1"), exp("expected_step2")],
    }
}

fn instance() -> wgpu::Instance {
    #[cfg(target_os = "hermit")]
    {
        sexos::instance()
    }
    #[cfg(not(target_os = "hermit"))]
    {
        wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() })
    }
}

fn run() -> i32 {
    let t_start = Instant::now();
    let scene = load_scene();
    let inst = instance();
    let Some(adapter) = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok() else {
        println!("[rayshouse.rq] no GPU adapter");
        return 10;
    };
    let info = adapter.get_info();
    println!("[rayshouse.rq] adapter name=\"{}\" driver=\"{}\" {}", info.name, info.driver, info.driver_info);
    if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        println!("[rayshouse.rq] no ray query on this adapter");
        return 11;
    }
    let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rayshouse_rq"),
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        required_limits: wgpu::Limits::default().using_minimum_supported_acceleration_structure_values(),
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    })) {
        Ok(p) => p,
        Err(e) => {
            println!("[rayshouse.rq] device refused: {e}");
            return 11;
        }
    };
    println!("[rayshouse.rq] device ready ms={}", t_start.elapsed().as_millis());

    let mk_blas = |name: &str, verts: &[[f32; 3]]| {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(name),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: verts.len() as u32,
            index_format: None,
            index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some(name),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
        );
        (blas, vb, size)
    };
    let floor = mk_blas("floor", &scene.floor);
    let plate = mk_blas("plate", &scene.plate);

    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("rayshouse_tlas"),
        max_instances: scene.instances.len() as u32,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
        update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
    });
    for (slot, (is_floor, idx, xf)) in scene.instances.iter().enumerate() {
        let b = if *is_floor { &floor.0 } else { &plate.0 };
        tlas[slot] = Some(wgpu::TlasInstance::new(b, *xf, *idx, 0xFF));
    }

    let ray_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("rays"),
        contents: bytemuck::cast_slice(&scene.rays),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_bytes = (scene.rays.len() * std::mem::size_of::<GpuHit>()) as u64;
    let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hits"),
        size: hit_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hits_read"),
        size: hit_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rayshouse_rq"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("rayshouse_rq"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    println!("[rayshouse.rq] pipeline ready ms={}", t_start.elapsed().as_millis());

    let mut failures = 0u32;
    for step in 0..2 {
        if step == 1 {
            let (idx, xf) = scene.step2;
            let slot = scene.instances.iter().position(|i| i.1 == idx).expect("step2 instance");
            tlas[slot] = Some(wgpu::TlasInstance::new(&plate.0, xf, idx, 0xFF));
        }
        let t_build = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        let blas_entries: Vec<wgpu::BlasBuildEntry> = if step == 0 {
            [&floor, &plate]
                .iter()
                .map(|(blas, vb, size)| wgpu::BlasBuildEntry {
                    blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                        size,
                        vertex_buffer: vb,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: None,
                        first_index: None,
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    }]),
                })
                .collect()
        } else {
            Vec::new()
        };
        enc.build_acceleration_structures(blas_entries.iter(), std::iter::once(&tlas));
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rayshouse_rq"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ray_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: hit_buf.as_entire_binding() },
            ],
        });
        let t_trace = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((scene.rays.len() as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&hit_buf, 0, &read_buf, 0, hit_bytes);
        queue.submit(Some(enc.finish()));
        read_buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let trace_ms = t_trace.elapsed().as_secs_f64() * 1e3;
        let hits: Vec<GpuHit> = bytemuck::cast_slice(&read_buf.slice(..).get_mapped_range().expect("map hits")).to_vec();
        read_buf.unmap();

        let mut n_hits = 0;
        let mut wrong = 0;
        for (i, (h, e)) in hits.iter().zip(&scene.expected[step]).enumerate() {
            let any_hit = scene.rays[i].flags[0] != 0;
            n_hits += usize::from(h.inst >= 0);
            let ok = match e {
                None => h.inst < 0,
                Some((t, inst)) => h.inst >= 0 && (any_hit || ((h.t - t).abs() < 1e-3 && h.inst as u32 == *inst)),
            };
            if !ok {
                wrong += 1;
                if wrong <= 8 {
                    println!("[rayshouse.rq] step={} ray={i} got t={:.5} inst={} want {:?}", step + 1, h.t, h.inst, e);
                }
            }
        }
        let want = scene.expected[step].iter().filter(|e| e.is_some()).count();
        println!(
            "[rayshouse.rq] step={} {} hits={n_hits}/{want} wrong={wrong} build_ms={build_ms:.2} trace_ms={trace_ms:.2}",
            step + 1,
            if step == 0 { "opaque" } else { "tlas_update" },
        );
        failures += wrong;
    }
    let verdict = if failures == 0 { "PASS" } else { "FAIL" };
    println!("[rayshouse.rq] {verdict} total_ms={}", t_start.elapsed().as_millis());
    i32::from(failures != 0)
}

fn main() {
    std::process::exit(run());
}
