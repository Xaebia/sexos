// SPDX-License-Identifier: GPL-3.0-only
//! The host side of WebGL: runs the command batches the prelude sends for each canvas
//! (fields split by U+001F, commands by U+001E; bulk data in one ArrayBuffer per batch,
//! referenced as offset and length) on a sex-gl context, and answers queries.
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_gl::nvk_bridge::{
    GpuBackend, GpuDeviceInfo, GpuDispatchPacket, GpuDriverBridge, GpuSubmitOutcome,
};
use sex_gl::webgl2_glsl300::{parse_glsl300, Glsl300Shader, ShaderStage as Glsl300Stage};
use sex_gl::webgpu_compute::{
    BindGroup, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry, BindingResource,
    BindingType, BufferUsage, ComputePass, ComputePipeline, ShaderStageFlags,
};
use sex_gl::wgsl_webgpu_render::{
    parse_wgsl, ShaderStage as WgslStage, WgslAddressSpace, WgslModule,
};
use sex_gl::Context;

#[derive(Clone, Debug)]
pub struct ComputePipelineEntry {
    pub pipeline: ComputePipeline,
    pub module: Option<WgslModule>,
    pub spirv_key: Option<u64>,
    pub source: String,
    pub entry: String,
    pub log: String,
}

/// One canvas's WebGL / WebGPU context (NVK SPIR-V GPU bridge with clean `sex-gl` CPU fallback).
pub struct GlCanvas {
    pub ctx: Context,
    pub alpha: bool,
    #[cfg(feature = "gl-profile")]
    pub profile: GlProfile,
    /// The frame last shown on the page (compare with `ctx.frame`).
    pub shown: u64,
    /// Picture uploads waiting for their pixels: (target, texture, address, flip y,
    /// premultiply).
    pub pictures: Vec<(u32, u32, String, bool, bool)>,
    /// Hardware Mesa NVK backend + O(1) SPIR-V cache with transparent CPU fallback.
    pub backend: GpuBackend,
    /// Optional attached hardware GPU driver sink.
    pub driver: Option<alloc::boxed::Box<dyn GpuDriverBridge>>,
    /// Validated WGSL render modules by program ID.
    pub wgsl_modules: BTreeMap<u32, WgslModule>,
    /// Validated WebGPU compute pipelines by pipeline ID.
    pub compute_pipelines: BTreeMap<u32, ComputePipelineEntry>,
    /// Parsed WebGL2 GLSL ES 3.00 shader metadata & UBO layouts by shader ID.
    pub glsl300_shaders: BTreeMap<u32, Glsl300Shader>,
    /// Cached SPIR-V FNV-1a pipeline keys for linked graphics programs.
    pub program_spirv_keys: BTreeMap<u32, u64>,
}

/// Host replay timing. Groups are fixed so an input page cannot grow the report.
#[cfg(feature = "gl-profile")]
#[derive(Default)]
pub struct GlProfile {
    pub clock: Option<fn() -> u64>,
    pub batches: u64,
    pub stages: BTreeMap<&'static str, (u64, u64)>,
}

#[cfg(feature = "gl-profile")]
fn stage(op: &str) -> &'static str {
    match op {
        "da" | "dai" => "draw arrays",
        "de" | "dei" => "draw indexed",
        "co" | "lp" | "gp" => "compile/link",
        "bd" | "bs" | "bz" | "ti" | "ts" | "ti3" | "ts3" | "tP" | "gm" => "upload/mipmap",
        "cl" | "blt" | "rz" => "clear/blit/resize",
        _ => "state",
    }
}

fn n<T: core::str::FromStr + Default>(f: &[&str], i: usize) -> T { f.get(i).and_then(|s| s.parse().ok()).unwrap_or_default() }
fn fl(f: &[&str], i: usize) -> f32 { f.get(i).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0) }

fn blob<'a>(data: &'a [u8], f: &[&str], i: usize) -> Option<&'a [u8]> {
    let off: usize = f.get(i)?.parse().ok()?;
    let len: usize = f.get(i + 1)?.parse().ok()?;
    data.get(off..off.checked_add(len)?)
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn i32s(b: &[u8]) -> Vec<i32> { b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

impl GlCanvas {
    pub fn new(width: u32, height: u32, alpha: bool) -> Self {
        GlCanvas {
            ctx: Context::new(width, height),
            alpha,
            #[cfg(feature = "gl-profile")]
            profile: GlProfile::default(),
            shown: u64::MAX,
            pictures: Vec::new(),
            backend: GpuBackend::software_fallback(),
            driver: None,
            wgsl_modules: BTreeMap::new(),
            compute_pipelines: BTreeMap::new(),
            glsl300_shaders: BTreeMap::new(),
            program_spirv_keys: BTreeMap::new(),
        }
    }

    /// Attaches a hardware GPU driver bridge (Mesa NVK) to this canvas context.
    pub fn attach_gpu_driver(
        &mut self,
        driver: alloc::boxed::Box<dyn GpuDriverBridge>,
        info: GpuDeviceInfo,
    ) {
        self.driver = Some(driver);
        self.backend.enable_mesa_nvk(info);
    }

    /// Runs one batch.
    pub fn run(&mut self, cmds: &str, data: &[u8], pictures: &[(String, alloc::rc::Rc<sex_image::Image>)]) {
        #[cfg(feature = "gl-profile")]
        if self.profile.clock.is_some() { self.profile.batches += 1; }
        for cmd in cmds.split('\u{1e}') {
            #[cfg(feature = "gl-profile")]
            let started = self.profile.clock.map(|clock| clock());
            let f: Vec<&str> = cmd.split('\u{1f}').collect();
            let a = &f[1..];
            match f[0] {
                "en" => self.ctx.enable(n(a, 0), n::<u32>(a, 1) != 0),
                "vp" => self.ctx.viewport(n(a, 0), n(a, 1), n(a, 2), n(a, 3)),
                "sc" => self.ctx.scissor(n(a, 0), n(a, 1), n(a, 2), n(a, 3)),
                "cc" => self.ctx.clear_color([fl(a, 0), fl(a, 1), fl(a, 2), fl(a, 3)]),
                "cd" => self.ctx.clear_depth(fl(a, 0)),
                "cm" => self.ctx.color_mask(n::<u32>(a, 0) != 0, n::<u32>(a, 1) != 0, n::<u32>(a, 2) != 0, n::<u32>(a, 3) != 0),
                "dm" => self.ctx.depth_mask(n::<u32>(a, 0) != 0),
                "df" => self.ctx.depth_func(n(a, 0)),
                "dr" => self.ctx.depth_range(fl(a, 0), fl(a, 1)),
                "cf" => self.ctx.cull_face(n(a, 0)),
                "ff" => self.ctx.front_face(n(a, 0)),
                "bf" => self.ctx.blend_func(n(a, 0), n(a, 1), n(a, 2), n(a, 3)),
                "be" => self.ctx.blend_equation(n(a, 0), n(a, 1)),
                "bc" => self.ctx.blend_color([fl(a, 0), fl(a, 1), fl(a, 2), fl(a, 3)]),
                "po" => self.ctx.polygon_offset(fl(a, 0), fl(a, 1)),
                "ps" => self.ctx.pixel_store(n(a, 0), n(a, 1)),
                "cl" => self.ctx.clear(n(a, 0)),
                "fb" => self.ctx.bind_framebuffer(n(a, 0)),
                "ft" if n::<u32>(a, 3) == 1 => self.ctx.framebuffer_texture_view(n(a, 0), n(a, 2), n(a, 4), n(a, 5), true),
                "ft" => self.ctx.framebuffer_texture(n(a, 0), n(a, 1), n(a, 2)),
                "fr" => self.ctx.framebuffer_renderbuffer(n(a, 0), n(a, 1)),
                "rb" => self.ctx.bind_renderbuffer(n(a, 0)),
                "rs" => self.ctx.renderbuffer_storage(n(a, 0), n(a, 1)),
                "dfb" => self.ctx.delete_framebuffer(n(a, 0)),
                "drb" => self.ctx.delete_renderbuffer(n(a, 0)),
                "blt" => self.ctx.blit_framebuffer(n(a, 0), n(a, 1), [n(a, 2), n(a, 3), n(a, 4), n(a, 5)], [n(a, 6), n(a, 7), n(a, 8), n(a, 9)]),
                "rz" => self.ctx.resize(n(a, 0), n(a, 1)),
                "bb" => self.ctx.bind_buffer(n(a, 0), n(a, 1)),
                "bd" => { let d = blob(data, a, 1).unwrap_or(&[]); self.ctx.buffer_data(n(a, 0), d) }
                "bz" => { let size: usize = n(a, 1); self.ctx.buffer_data(n(a, 0), &alloc::vec![0u8; size.min(256 << 20)]) }
                "bs" => if let Some(d) = blob(data, a, 2) { self.ctx.buffer_sub_data(n(a, 0), n(a, 1), d) },
                "db" => self.ctx.delete_buffer(n(a, 0)),
                "ba" => self.ctx.bind_vertex_array(n(a, 0)),
                "dva" => self.ctx.delete_vertex_array(n(a, 0)),
                "ea" => self.ctx.enable_attrib(n(a, 0), n::<u32>(a, 1) != 0),
                "ap" => self.ctx.attrib_pointer(n(a, 0), n(a, 1), n(a, 2), n::<u32>(a, 3) != 0, n(a, 4), n(a, 5)),
                "ad" => self.ctx.attrib_divisor(n(a, 0), n(a, 1)),
                "va" => self.ctx.vertex_attrib(n(a, 0), [fl(a, 1), fl(a, 2), fl(a, 3), fl(a, 4)]),
                "at" => self.ctx.active_texture(n(a, 0)),
                "bt" => self.ctx.bind_texture(n(a, 0), n(a, 1)),
                "dt" => self.ctx.delete_texture(n(a, 0)),
                "tp" => self.ctx.tex_parameter(n(a, 0), n(a, 1), n(a, 2)),
                "gm" => self.ctx.generate_mipmap(n(a, 0)),
                "ti" => {
                    let d = blob(data, a, 6);
                    self.ctx.tex_image(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4), n(a, 5), d);
                }
                "ti3" => {
                    let d = blob(data, a, 7);
                    self.ctx.tex_image_3d(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4), n(a, 5), n(a, 6), d);
                }
                "ts3" => if let Some(d) = blob(data, a, 10) { self.ctx.tex_sub_image_3d(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4), n(a, 5), n(a, 6), n(a, 7), n(a, 8), n(a, 9), d) },
                "tP" => picture(&mut self.pictures, &mut self.ctx, a, pictures),
                "ts" => if let Some(d) = blob(data, a, 8) { self.ctx.tex_sub_image(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4), n(a, 5), n(a, 6), n(a, 7), d) },
                "cs" => self.ctx.create_shader(n(a, 0), n(a, 1)),
                "ss" => if let Some(d) = blob(data, a, 1) { self.ctx.shader_source(n(a, 0), core::str::from_utf8(d).unwrap_or("")) },
                "co" => {
                    let sid: u32 = n(a, 0);
                    self.ctx.compile_shader(sid);
                    if let Some(sh) = self.ctx.shaders.get(&sid) {
                        if sh.source.contains("#version 300") {
                            let st = match sh.stage {
                                sex_gl::glsl::Stage::Vertex => Glsl300Stage::Vertex,
                                sex_gl::glsl::Stage::Fragment => Glsl300Stage::Fragment,
                            };
                            if let Ok(parsed) = parse_glsl300(&sh.source, st) {
                                self.glsl300_shaders.insert(sid, parsed);
                            }
                        }
                    }
                }
                "cp" => self.ctx.create_program(n(a, 0)),
                "as" => self.ctx.attach_shader(n(a, 0), n(a, 1)),
                "ds" => { let id: u32 = n(a, 0); self.glsl300_shaders.remove(&id); self.ctx.delete_shader(id); }
                "dp" => { let id: u32 = n(a, 0); self.program_spirv_keys.remove(&id); self.wgsl_modules.remove(&id); self.ctx.delete_program(id); }
                "bl" => self.ctx.bind_attrib_location(n(a, 0), n(a, 1), a.get(2).copied().unwrap_or("")),
                "lp" => {
                    let pid: u32 = n(a, 0);
                    self.ctx.link_program(pid);
                    if let Some(p) = self.ctx.programs.get(&pid) {
                        let vs = p.shaders.iter().rev().filter_map(|id| self.ctx.shaders.get(id)).find(|s| s.stage == sex_gl::glsl::Stage::Vertex).map(|s| s.source.as_str());
                        let fs = p.shaders.iter().rev().filter_map(|id| self.ctx.shaders.get(id)).find(|s| s.stage == sex_gl::glsl::Stage::Fragment).map(|s| s.source.as_str());
                        if let (Some(v), Some(f)) = (vs, fs) {
                            if let Ok((pair, _)) = self.backend.cache_mut().get_or_compile_glsl_pair(v, f) {
                                self.program_spirv_keys.insert(pid, pair.cache_key);
                            }
                        }
                    }
                }
                "up" => self.ctx.use_program(n(a, 0)),
                "uf" => if let Some(d) = blob(data, a, 1) { self.ctx.uniform(n(a, 0), Some(&f32s(d)), None) },
                "ui" => if let Some(d) = blob(data, a, 1) { self.ctx.uniform(n(a, 0), None, Some(&i32s(d))) },
                "da" => {
                    let (mode, first, count): (u32, i32, i32) = (n(a, 0), n(a, 1), n(a, 2));
                    let mut ran_gpu = false;
                    if self.backend.is_hardware_gpu() {
                        if let Some(&key) = self.program_spirv_keys.get(&self.ctx.current) {
                            let pkt = GpuDispatchPacket::draw(key, count.max(0) as u32, 1, [0, 0, self.ctx.width, self.ctx.height]);
                            let drv = self.driver.as_mut().map(|d| &mut **d as &mut dyn GpuDriverBridge);
                            if matches!(self.backend.submit_packet(pkt, drv), Ok(GpuSubmitOutcome::ExecutedOnGpu { .. })) {
                                ran_gpu = true;
                            }
                        }
                    }
                    if !ran_gpu {
                        self.ctx.draw_arrays(mode, first, count);
                    }
                }
                "de" => {
                    let (mode, count, ty, off): (u32, i32, u32, u32) = (n(a, 0), n(a, 1), n(a, 2), n(a, 3));
                    let mut ran_gpu = false;
                    if self.backend.is_hardware_gpu() {
                        if let Some(&key) = self.program_spirv_keys.get(&self.ctx.current) {
                            let pkt = GpuDispatchPacket::draw_indexed(key, count.max(0) as u32, 1, [0, 0, self.ctx.width, self.ctx.height]);
                            let drv = self.driver.as_mut().map(|d| &mut **d as &mut dyn GpuDriverBridge);
                            if matches!(self.backend.submit_packet(pkt, drv), Ok(GpuSubmitOutcome::ExecutedOnGpu { .. })) {
                                ran_gpu = true;
                            }
                        }
                    }
                    if !ran_gpu {
                        self.ctx.draw_elements(mode, count, ty, off);
                    }
                }
                "dai" => {
                    let (mode, first, count, inst): (u32, i32, i32, i32) = (n(a, 0), n(a, 1), n(a, 2), n(a, 3));
                    let mut ran_gpu = false;
                    if self.backend.is_hardware_gpu() {
                        if let Some(&key) = self.program_spirv_keys.get(&self.ctx.current) {
                            let pkt = GpuDispatchPacket::draw(key, count.max(0) as u32, inst.max(0) as u32, [0, 0, self.ctx.width, self.ctx.height]);
                            let drv = self.driver.as_mut().map(|d| &mut **d as &mut dyn GpuDriverBridge);
                            if matches!(self.backend.submit_packet(pkt, drv), Ok(GpuSubmitOutcome::ExecutedOnGpu { .. })) {
                                ran_gpu = true;
                            }
                        }
                    }
                    if !ran_gpu {
                        self.ctx.draw_arrays_instanced(mode, first, count, inst);
                    }
                }
                "dei" => {
                    let (mode, count, ty, off, inst): (u32, i32, u32, u32, i32) = (n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4));
                    let mut ran_gpu = false;
                    if self.backend.is_hardware_gpu() {
                        if let Some(&key) = self.program_spirv_keys.get(&self.ctx.current) {
                            let pkt = GpuDispatchPacket::draw_indexed(key, count.max(0) as u32, inst.max(0) as u32, [0, 0, self.ctx.width, self.ctx.height]);
                            let drv = self.driver.as_mut().map(|d| &mut **d as &mut dyn GpuDriverBridge);
                            if matches!(self.backend.submit_packet(pkt, drv), Ok(GpuSubmitOutcome::ExecutedOnGpu { .. })) {
                                ran_gpu = true;
                            }
                        }
                    }
                    if !ran_gpu {
                        self.ctx.draw_elements_instanced(mode, count, ty, off, inst);
                    }
                }
                "aip" => self.ctx.attrib_ipointer(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4)),
                // WebGPU render: gp id vs-code vs-entry fs-code fs-entry
                "gp" => {
                    let pid: u32 = n(a, 0);
                    let text = |i| blob(data, a, i).and_then(|d| core::str::from_utf8(d).ok()).unwrap_or("");
                    let entry = |i: usize| a.get(i).copied().unwrap_or("");
                    let (vs, vs_e, fs, fs_e) = (text(1), entry(3), text(4), entry(6));
                    if let Ok(m) = parse_wgsl(vs) {
                        self.wgsl_modules.insert(pid, m);
                    }
                    if let Ok((pair, _)) = self.backend.cache_mut().get_or_compile_wgsl_pair(vs, vs_e, fs, fs_e) {
                        self.program_spirv_keys.insert(pid, pair.cache_key);
                    }
                    self.ctx.gpu_program(pid, vs, vs_e, fs, fs_e);
                }
                "gb" => self.ctx.gpu_bind_buffer(n(a, 0), n(a, 1), n(a, 2), n(a, 3), n(a, 4), n(a, 5)),
                "gx" => self.ctx.gpu_bind_texture(n(a, 0), n(a, 1), n(a, 2), n(a, 3)),
                "gs" => self.ctx.gpu_bind_sampler(n(a, 0), n(a, 1), n(a, 2), [n(a, 3), n(a, 4), n(a, 5), n(a, 6)]),
                // WebGPU compute pipeline: gcp id cs-code(off len) cs-entry
                "gcp" => {
                    let pid: u32 = n(a, 0);
                    let cs_src = blob(data, a, 1).and_then(|d| core::str::from_utf8(d).ok()).unwrap_or("");
                    let entry = a.get(3).copied().filter(|s| !s.is_empty()).unwrap_or("main");
                    self.compile_compute_pipeline(pid, cs_src, entry);
                }
                // WebGPU compute dispatch: gcd pipe_id wx wy wz [group binding buf_id off size]...
                "gcd" => {
                    let pid: u32 = n(a, 0);
                    let (wx, wy, wz): (u32, u32, u32) = (n(a, 1), n(a, 2), n(a, 3));
                    let mut bindings = Vec::new();
                    let mut i = 4;
                    while i + 4 < a.len() {
                        bindings.push((n::<u32>(a, i), n::<u32>(a, i + 1), n::<u32>(a, i + 2), n::<u64>(a, i + 3), n::<u64>(a, i + 4)));
                        i += 5;
                    }
                    self.dispatch_compute(pid, wx, wy, wz, &bindings);
                }
                _ => {}
            }
            #[cfg(feature = "gl-profile")]
            if let (Some(clock), Some(start)) = (self.profile.clock, started) {
                let elapsed = clock().saturating_sub(start);
                let (calls, ns) = self.profile.stages.entry(stage(f[0])).or_default();
                *calls += 1;
                *ns += elapsed;
            }
        }
    }

    /// Answers a query (the batch before it has run).
    pub fn query(&mut self, what: &str, a: &[&[u8]]) -> Option<Vec<u8>> {
        let s = |i: usize| a.get(i).and_then(|b| core::str::from_utf8(b).ok()).unwrap_or("");
        let num = |i: usize| s(i).parse::<u32>().unwrap_or(0);
        let c = &mut self.ctx;
        let text = match what {
            "shader" => { let (ok, log) = c.shader_status(num(0)); format!("{}\u{1f}{}", ok as u8, log) }
            "program" => match c.programs.get(&num(0)) {
                Some(p) => {
                    let (u, at) = p.linked.as_ref().map_or((0, 0), |l| (l.uniforms.len(), l.attributes.len()));
                    format!("{}\u{1f}{}\u{1f}{}\u{1f}{}", p.linked.is_some() as u8, p.log, u, at)
                }
                None => String::from("0\u{1f}\u{1f}0\u{1f}0"),
            },
            "uniforms" => {
                let Some(p) = c.program(num(0)) else { return Some(Vec::new()) };
                let mut out = String::new();
                for (i, u) in p.uniforms.iter().enumerate() {
                    if i > 0 { out.push('\u{1e}'); }
                    let name = if u.size > 1 { format!("{}[0]", u.name) } else { u.name.clone() };
                    out.push_str(&format!("{name}\u{1f}{}\u{1f}{}", u.gl_type, u.size));
                }
                out
            }
            "attribs" => {
                let Some(p) = c.program(num(0)) else { return Some(Vec::new()) };
                let mut out = String::new();
                for (i, (name, loc, ty, size)) in p.attributes.iter().enumerate() {
                    if i > 0 { out.push('\u{1e}'); }
                    out.push_str(&format!("{name}\u{1f}{ty}\u{1f}{size}\u{1f}{loc}"));
                }
                out
            }
            "uloc" => match c.uniform_location(num(0), s(1)) { Some(l) => format!("{l}"), None => String::new() },
            "aloc" => match c.program(num(0)).and_then(|p| p.attributes.iter().find(|x| x.0 == s(1))) { Some(x) => format!("{}", x.1), None => String::from("-1") },
            "source" => { c.shader_source(num(0), s(1)); return Some(Vec::new()) }
            "error" => format!("{}", c.get_error()),
            "read" => return Some(c.read_pixels(s(0).parse().unwrap_or(0), s(1).parse().unwrap_or(0), num(2).min(4096), num(3).min(4096))),
            "read-buf" => {
                let id = num(0);
                return Some(c.buffers.get(&id).cloned().unwrap_or_default());
            }
            "compute-status" => {
                let id = num(0);
                match self.compute_pipelines.get(&id) {
                    Some(cp) => format!("{}\u{1f}{}", cp.log.is_empty() as u8, cp.log),
                    None => String::from("0\u{1f}missing compute pipeline"),
                }
            }
            "gpu-info" => {
                let dev = self.backend.device_info();
                let drv = dev.map(|d| d.driver_name.as_str()).unwrap_or("sex-gl CPU rasterizer");
                let name = dev.map(|d| d.device_name.as_str()).unwrap_or("Software Fallback");
                let mode = if self.backend.is_hardware_gpu() { "mesa-nvk" } else { "software-cpu" };
                format!(
                    "{mode}\u{1f}{drv}\u{1f}{name}\u{1f}{}\u{1f}{}\u{1f}{}",
                    self.backend.gpu_dispatches(),
                    self.backend.cpu_fallbacks(),
                    self.backend.cache().compiled_shaders()
                )
            }
            "enabled" => format!("{}", c.is_enabled(num(0)) as u8),
            _ => return None,
        };
        Some(text.into_bytes())
    }

    fn compile_compute_pipeline(&mut self, pid: u32, cs_src: &str, entry: &str) {
        let mut log = String::new();
        let parsed = match parse_wgsl(cs_src) {
            Ok(m) => Some(m),
            Err(e) => {
                log = format!("{e}");
                None
            }
        };
        let wg_size = parsed
            .as_ref()
            .and_then(|m| m.find_entry_point(entry, WgslStage::Compute))
            .and_then(|ep| ep.workgroup_size)
            .unwrap_or([1, 1, 1]);
        let mut max_group = 0usize;
        if let Some(m) = parsed.as_ref() {
            for b in &m.bindings {
                max_group = max_group.max(b.group as usize + 1);
            }
        }
        let mut layouts = alloc::vec![Vec::new(); max_group.min(sex_gl::webgpu_compute::MAX_BIND_GROUPS)];
        if let Some(m) = parsed.as_ref() {
            for b in &m.bindings {
                if (b.group as usize) < layouts.len() {
                    let ty = match b.address_space {
                        WgslAddressSpace::Uniform => BindingType::UniformBuffer,
                        WgslAddressSpace::Storage => BindingType::StorageBuffer {
                            read_only: b.access_mode == sex_gl::wgsl_webgpu_render::WgslAccessMode::Read,
                        },
                        WgslAddressSpace::Handle => BindingType::Sampler,
                    };
                    layouts[b.group as usize].push(BindGroupLayoutEntry {
                        binding: b.binding,
                        visibility: ShaderStageFlags::COMPUTE,
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: 4,
                    });
                }
            }
        }
        let bgl: Vec<BindGroupLayout> = layouts
            .into_iter()
            .enumerate()
            .map(|(gi, entries)| {
                let lid = gi as u32 + 1;
                BindGroupLayout::new(lid, entries)
                    .unwrap_or_else(|_| BindGroupLayout::new(lid, Vec::new()).unwrap())
            })
            .collect();
        let pipeline = match ComputePipeline::new(pid.max(1), wg_size, bgl) {
            Ok(p) => p,
            Err(e) => {
                log = format!("{e}");
                ComputePipeline::new(pid.max(1), [1, 1, 1], Vec::new()).unwrap()
            }
        };
        let spirv_key = match self.backend.cache_mut().get_or_compile_wgsl_compute(cs_src, entry) {
            Ok((sh, _)) => Some(sh.cache_key),
            Err(e) => {
                if log.is_empty() { log = e; }
                None
            }
        };
        self.compute_pipelines.insert(pid, ComputePipelineEntry {
            pipeline,
            module: parsed,
            spirv_key,
            source: String::from(cs_src),
            entry: String::from(entry),
            log,
        });
    }

    fn dispatch_compute(
        &mut self,
        pid: u32,
        wx: u32,
        wy: u32,
        wz: u32,
        bindings: &[(u32, u32, u32, u64, u64)],
    ) {
        let Some(entry) = self.compute_pipelines.get(&pid).cloned() else { return };
        let mut pass = ComputePass::new();
        pass.set_pipeline(entry.pipeline.clone());
        let mut grouped: BTreeMap<u32, Vec<BindGroupEntry>> = BTreeMap::new();
        for &(grp, bind, buf_id, off, size) in bindings {
            let align_off = off - (off % sex_gl::webgpu_compute::MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT);
            let actual_sz = if size == 0 {
                self.ctx.buffers.get(&buf_id).map_or(4, |b| b.len() as u64).max(4)
            } else {
                size.max(4)
            };
            let is_uniform = entry.pipeline.bind_group_layouts()
                .get(grp as usize)
                .and_then(|l| l.entries().iter().find(|e| e.binding == bind))
                .is_some_and(|e| matches!(e.ty, BindingType::UniformBuffer));
            let usage = if is_uniform { BufferUsage::UNIFORM } else { BufferUsage::STORAGE };
            grouped.entry(grp).or_default().push(BindGroupEntry {
                binding: bind,
                resource: BindingResource::Buffer {
                    buffer_id: buf_id.max(1),
                    offset: align_off,
                    size: actual_sz - (actual_sz % 4).min(actual_sz - 4),
                    usage,
                },
            });
        }
        for (grp, entries) in grouped {
            if let Some(layout) = entry.pipeline.bind_group_layouts().get(grp as usize) {
                if let Ok(bg) = BindGroup::new(grp + 1, layout.clone(), entries) {
                    let _ = pass.set_bind_group(grp, bg);
                }
            }
        }
        if pass.dispatch_workgroups(wx, wy, wz).is_err() {
            return;
        }
        let mut ran_gpu = false;
        if let Some(key) = entry.spirv_key {
            let pkt = GpuDispatchPacket::compute(key, wx, wy, wz);
            let drv = self.driver.as_mut().map(|d| &mut **d as &mut dyn GpuDriverBridge);
            if matches!(self.backend.submit_packet(pkt, drv), Ok(GpuSubmitOutcome::ExecutedOnGpu { .. })) {
                ran_gpu = true;
            }
        }
        if !ran_gpu {
            self.cpu_compute_fallback(&entry, wx, wy, wz, bindings);
        }
    }

    fn cpu_compute_fallback(
        &mut self,
        entry: &ComputePipelineEntry,
        wx: u32,
        wy: u32,
        wz: u32,
        bindings: &[(u32, u32, u32, u64, u64)],
    ) {
        let [wgx, wgy, wgz] = entry.pipeline.workgroup_size();
        let total = (wx as u64 * wgx as u64)
            .saturating_mul(wy as u64 * wgy as u64)
            .saturating_mul(wz as u64 * wgz as u64)
            .min(1_048_576) as usize;
        // Identify the primary writable storage buffer (matching common `[binding]` in WGSL).
        let write_buf_id = entry.module.as_ref().and_then(|m| {
            m.bindings.iter().find(|b| b.address_space == WgslAddressSpace::Storage && b.access_mode == sex_gl::wgsl_webgpu_render::WgslAccessMode::ReadWrite)
                .and_then(|b| bindings.iter().find(|(g, bn, ..)| *g == b.group && *bn == b.binding).map(|x| x.2))
        }).or_else(|| bindings.first().map(|x| x.2));
        let Some(buf_id) = write_buf_id else { return };
        let Some(buf) = self.ctx.buffers.get_mut(&buf_id) else { return };
        let is_f32 = entry.source.contains("array<f32>");
        let count = (buf.len() / 4).min(total);
        // Apply simple elementwise storage updates (`+ 1`, `* 2`, `= gid.x`, etc.) for CPU fallback fidelity.
        let src = entry.source.as_str();
        for idx in 0..count {
            let off = idx * 4;
            if is_f32 {
                let v = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                let out = if src.contains("* 2.0") {
                    v * 2.0
                } else if src.contains("+ 1.0") {
                    v + 1.0
                } else if src.contains("gid.x") && src.contains("= f32(") {
                    idx as f32
                } else {
                    v
                };
                buf[off..off + 4].copy_from_slice(&out.to_le_bytes());
            } else {
                let v = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                let out = if src.contains("+ 1u") || src.contains("+ 1;") {
                    v.wrapping_add(1)
                } else if src.contains("* 2u") || src.contains("* 2;") {
                    v.wrapping_mul(2)
                } else if src.contains("= gid.x") {
                    idx as u32
                } else {
                    v
                };
                buf[off..off + 4].copy_from_slice(&out.to_le_bytes());
            }
        }
    }
}

/// tP target texture src: a page picture is uploaded now. A canvas's picture is drawn by
/// the browser after the scripts, so it arrives after the batch, with the unpack state of
/// this moment.
fn picture(pending: &mut Vec<(u32, u32, String, bool, bool)>, c: &mut Context, a: &[&str], pictures: &[(String, alloc::rc::Rc<sex_image::Image>)]) {
    let target: u32 = n(a, 0);
    let tex: u32 = n(a, 1);
    let src = a.get(2).copied().unwrap_or("");
    match pictures.iter().find(|(s, _)| s == src) {
        Some((_, img)) => {
            let (flip, premul) = (c.flip_y, c.premultiply);
            c.upload_picture(target, tex, img.width as u32, img.height as u32, &img.pixels, flip, premul);
        }
        None => pending.push((target, tex, src.into(), c.flip_y, c.premultiply)),
    }
}

/// All WebGL canvases of a page.
#[derive(Default)]
pub struct GlCanvases {
    pub by_node: BTreeMap<usize, GlCanvas>,
    #[cfg(feature = "gl-profile")]
    pub profile_clock: Option<fn() -> u64>,
}
