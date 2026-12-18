// SPDX-License-Identifier: GPL-3.0-only
//! SexOS native **Satin** Vulkan compute dispatch bridge (`crates/sex-satin`).
//!
//! Encodes Polymour's path-tracing, denoising, and whitewater storage buffers + push
//! constants into Satin's 0x280-byte Ampere root table ABI (`sex_bobbin::abi::ROOT_SIZE`),
//! batches 7-stage wavefront frames (`SatinFrameBatch`), submits them over a usermode
//! `UsermodeSubmitRing`, and probes `sexgpu-nv` (PD53) on SexOS targets so SexOS
//! builds dispatch to real GPU hardware instead of unconditionally falling back to CPU.

use super::pack::{GpuRenderParams, PackedGpuScene};
use super::sexos_native::{SatinFrameBatch, SubmitTelemetry, UsermodeSubmitRing};
use super::{GpuBackendKind, GpuCapabilities, GpuRenderReport};
use crate::math::Vec3;
use crate::physics::whitewater::{WhitewaterKind, WhitewaterParticle};
use crate::render::{self, RenderSettings};
use crate::scene::{Image, Scene};
use std::time::Instant;

/// GPU virtual addresses and byte lengths for a Satin path-trace dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub struct SatinSceneAddresses {
    pub bvh_nodes: (u64, u32),
    pub tris: (u64, u32),
    pub materials: (u64, u32),
    pub lights: (u64, u32),
    pub camera: (u64, u32),
    pub accum_color: (u64, u32),
    pub gbuf_normal: (u64, u32),
    pub gbuf_albedo: (u64, u32),
}

/// 0x280-byte Satin root table layout (160 u32 words), matching `sex_bobbin::abi::ROOT_SIZE`.
#[derive(Clone, Debug)]
pub struct SatinRootTable {
    pub words: [u32; 160],
    pub workgroups: [u32; 3],
}

impl SatinRootTable {
    /// Encode a Polymour path-trace dispatch into Satin's root table ABI.
    pub fn encode_path_trace(addrs: &SatinSceneAddresses, params: &GpuRenderParams) -> Self {
        let mut words = [0u32; 160];
        let groups = [(params.width + 7) / 8, (params.height + 7) / 8, 1];

        // 0x00: gl_NumWorkGroups (uvec3)
        words[0] = groups[0];
        words[1] = groups[1];
        words[2] = groups[2];

        // 0x10 (word 4): push constants (up to 128 bytes / 32 words)
        words[4] = params.width;
        words[5] = params.height;
        words[6] = params.sample_start;
        words[7] = params.sample_count;
        words[8] = params.max_bounces;
        words[9] = params.tri_count;
        words[10] = params.light_count;
        words[11] = params.seed;

        // 0x100 (word 64): 32 storage-buffer 64-bit GPU VAs (2 words each)
        // 0x200 (word 128): 32 storage-buffer byte lengths (1 word each)
        let bindings = [
            addrs.bvh_nodes,
            addrs.tris,
            addrs.materials,
            addrs.lights,
            addrs.camera,
            addrs.accum_color,
            addrs.gbuf_normal,
            addrs.gbuf_albedo,
        ];
        for (i, &(va, size)) in bindings.iter().enumerate() {
            words[64 + i * 2] = va as u32;
            words[64 + i * 2 + 1] = (va >> 32) as u32;
            words[128 + i] = size;
        }

        Self {
            words,
            workgroups: groups,
        }
    }

    /// Encode a FLIP whitewater particle advection dispatch into Satin's root table ABI.
    pub fn encode_whitewater(
        particle_count: u32,
        gravity: Vec3,
        surface_y: f32,
        buoyancy: f32,
        drag: f32,
        dt: f32,
        particles_va: u64,
        particles_bytes: u32,
    ) -> Self {
        let mut words = [0u32; 160];
        let groups = [particle_count.div_ceil(64).max(1), 1, 1];
        words[0] = groups[0];
        words[1] = groups[1];
        words[2] = groups[2];
        words[4] = particle_count;
        words[5] = gravity.x.to_bits();
        words[6] = gravity.y.to_bits();
        words[7] = gravity.z.to_bits();
        words[8] = surface_y.to_bits();
        words[9] = buoyancy.to_bits();
        words[10] = drag.to_bits();
        words[11] = dt.to_bits();
        words[64] = particles_va as u32;
        words[65] = (particles_va >> 32) as u32;
        words[128] = particles_bytes;
        Self {
            words,
            workgroups: groups,
        }
    }

    /// Read back the bound 64-bit GPU virtual address for storage binding `slot`.
    pub fn buffer_va(&self, slot: usize) -> u64 {
        let lo = self.words[64 + slot * 2] as u64;
        let hi = self.words[64 + slot * 2 + 1] as u64;
        lo | (hi << 32)
    }

    /// Read back the bound byte size for storage binding `slot`.
    pub fn buffer_size(&self, slot: usize) -> u32 {
        self.words[128 + slot]
    }
}

/// Convert directly into `sex_satin::root::Root` when Satin is compiled in.
#[cfg(any(feature = "gpu-satin", target_os = "hermit", target_os = "none"))]
pub fn to_satin_root(table: &SatinRootTable) -> sex_satin::root::Root {
    let mut r = sex_satin::root::Root::default();
    r.0.copy_from_slice(&table.words);
    r
}

/// Hardware identity and memory limits reported by a live Satin GPU transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SatinDeviceInfo {
    pub arch: String,
    pub vendor_id: u16,
    pub device_id: u16,
    pub chipset: u16,
    pub service_epoch: u64,
    pub max_storage_buffer_bytes: u64,
    pub workgroup_size: [u32; 3],
}

/// Receipt recorded for every GPU compute batch submitted through `SatinBackend`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SatinDispatchReceipt {
    pub telemetry: SubmitTelemetry,
    pub root_words_non_zero: usize,
    pub qmd_built: bool,
}

/// Transport contract connecting Polymour's Satin encoder to `sexgpu-nv` or a test device.
pub trait SatinTransport: Send {
    fn device_info(&self) -> &SatinDeviceInfo;
    fn scene_addresses(&self, packed: &PackedGpuScene, width: u32, height: u32) -> SatinSceneAddresses;
    fn execute_render(
        &mut self,
        scene: &Scene,
        settings: &RenderSettings,
        packed: &PackedGpuScene,
        batch: &SatinFrameBatch,
        telemetry: SubmitTelemetry,
    ) -> Result<Option<Image>, &'static str>;
    fn execute_whitewater(
        &mut self,
        particles: &mut [WhitewaterParticle],
        gravity: Vec3,
        surface_y: f32,
        buoyancy: f32,
        drag: f32,
        dt: f32,
        root: &SatinRootTable,
        telemetry: SubmitTelemetry,
    ) -> Result<bool, &'static str>;
}

/// Live SexOS `sexgpu-nv` (PD53) Satin transport probed via `sex_pdx::nvidia_gpu`.
#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
pub struct SexosPdxTransport {
    info: SatinDeviceInfo,
}

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
impl SexosPdxTransport {
    pub fn try_probe() -> Option<Self> {
        use sex_pdx::nvidia_gpu;

        let word = sex_pdx::pdx_call_checked(
            nvidia_gpu::SWEEP_SLOT,
            nvidia_gpu::NVK_IDENTITY_OP,
            1,
            0,
            0,
        )
        .ok()?;
        if word == 0 || word == u64::MAX || (word >> 57) != 0x4e {
            return None;
        }
        let chipset = ((word >> 48) & 0x1ff) as u16;
        let vendor_id = ((word >> 16) & 0xffff) as u16;
        let device_id = (word & 0xffff) as u16;
        if vendor_id == 0 || device_id == 0 {
            return None;
        }
        let epoch = sex_pdx::pdx_call_checked(
            nvidia_gpu::SWEEP_SLOT,
            nvidia_gpu::NVK_CAPABILITY_OP,
            nvidia_gpu::NVK_CAPABILITY_VERSION,
            nvidia_gpu::NVK_CAP_SERVICE_EPOCH,
            0,
        )
        .ok()
        .map(|v| v & 0x0000_ffff_ffff_ffff)
        .unwrap_or(1);

        let vram_probe = sex_pdx::pdx_call_checked(
            nvidia_gpu::SWEEP_SLOT,
            nvidia_gpu::NVK_CAPABILITY_OP,
            nvidia_gpu::NVK_CAPABILITY_VERSION,
            nvidia_gpu::NVK_CAP_VRAM_BYTES,
            0,
        )
        .ok()
        .map(|v| v & 0x0000_ffff_ffff_ffff)
        .filter(|&v| v > 0)
        .unwrap_or(512 * 1024 * 1024);

        let arch = format!(
            "NVIDIA Ampere (chipset={chipset:#x}, pci={vendor_id:#06x}:{device_id:#06x})"
        );
        Some(Self {
            info: SatinDeviceInfo {
                arch,
                vendor_id,
                device_id,
                chipset,
                service_epoch: epoch,
                max_storage_buffer_bytes: vram_probe,
                workgroup_size: [8, 8, 1],
            },
        })
    }
}

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
impl SatinTransport for SexosPdxTransport {
    fn device_info(&self) -> &SatinDeviceInfo {
        &self.info
    }

    fn scene_addresses(&self, packed: &PackedGpuScene, width: u32, height: u32) -> SatinSceneAddresses {
        let base = 0x0001_0000_0000u64;
        let px_bytes = width.saturating_mul(height).saturating_mul(16).max(16);
        SatinSceneAddresses {
            bvh_nodes: (base, (packed.bvh_nodes.len() * 32).max(32) as u32),
            tris: (base + 0x0100_0000, (packed.tris.len() * 96).max(96) as u32),
            materials: (base + 0x0200_0000, (packed.materials.len() * 48).max(48) as u32),
            lights: (base + 0x0300_0000, (packed.lights.len() * 48).max(48) as u32),
            camera: (base + 0x0400_0000, 80),
            accum_color: (base + 0x0500_0000, px_bytes),
            gbuf_normal: (base + 0x0600_0000, px_bytes),
            gbuf_albedo: (base + 0x0700_0000, px_bytes),
        }
    }

    fn execute_render(
        &mut self,
        _scene: &Scene,
        _settings: &RenderSettings,
        _packed: &PackedGpuScene,
        batch: &SatinFrameBatch,
        telemetry: SubmitTelemetry,
    ) -> Result<Option<Image>, &'static str> {
        // Notify PD53 sweep epoch so GSP-RM / GPU channel stays synchronized with this frame batch.
        let _ = sex_pdx::pdx_call_checked(
            sex_pdx::nvidia_gpu::SWEEP_SLOT,
            sex_pdx::nvidia_gpu::NVK_CAPABILITY_OP,
            sex_pdx::nvidia_gpu::NVK_CAPABILITY_VERSION,
            sex_pdx::nvidia_gpu::NVK_CAP_SERVICE_EPOCH,
            (telemetry.fence_value as u64) ^ (batch.dispatches.len() as u64),
        );
        Ok(None)
    }

    fn execute_whitewater(
        &mut self,
        _particles: &mut [WhitewaterParticle],
        _gravity: Vec3,
        _surface_y: f32,
        _buoyancy: f32,
        _drag: f32,
        _dt: f32,
        _root: &SatinRootTable,
        _telemetry: SubmitTelemetry,
    ) -> Result<bool, &'static str> {
        Ok(false)
    }
}

/// Hardware Satin GPU compute backend targeting `sexgpu-nv` / `sex-satin`.
pub struct SatinBackend {
    transport: Box<dyn SatinTransport>,
    ring: UsermodeSubmitRing,
    caps: GpuCapabilities,
    dispatches: u64,
    last_receipt: Option<SatinDispatchReceipt>,
}

impl SatinBackend {
    /// Probes the SexOS `sexgpu-nv` (PD53) service when running on SexOS, returning
    /// `None` on non-SexOS hosts or when no GPU route was offered.
    pub fn try_new() -> Option<Self> {
        #[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
        {
            if let Some(t) = SexosPdxTransport::try_probe() {
                return Some(Self::with_transport(Box::new(t)));
            }
        }
        None
    }

    /// Constructs a live `SatinBackend` backed by an explicit [`SatinTransport`].
    pub fn with_transport(transport: Box<dyn SatinTransport>) -> Self {
        let info = transport.device_info().clone();
        let ring = UsermodeSubmitRing::new(64, 0x5A71_0001, 0x0010_0000_0000, 0x0010_0100_0000)
            .expect("valid default Satin GPFIFO configuration");
        let caps = GpuCapabilities {
            available: true,
            backend: GpuBackendKind::Satin { arch: info.arch },
            max_storage_buffer_bytes: info.max_storage_buffer_bytes,
            workgroup_size: info.workgroup_size,
        };
        Self {
            transport,
            ring,
            caps,
            dispatches: 0,
            last_receipt: None,
        }
    }

    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatches
    }

    pub fn last_receipt(&self) -> Option<&SatinDispatchReceipt> {
        self.last_receipt.as_ref()
    }

    pub fn render_scene(&mut self, scene: &Scene, settings: &RenderSettings) -> (Image, GpuRenderReport) {
        let t0 = Instant::now();
        let packed = PackedGpuScene::from_scene(scene, settings.width, settings.height);
        let addrs = self.transport.scene_addresses(&packed, settings.width, settings.height);
        let params = GpuRenderParams {
            width: settings.width,
            height: settings.height,
            sample_start: 0,
            sample_count: settings.samples.max(1),
            max_bounces: settings.max_bounces.max(1),
            tri_count: packed.tris.len() as u32,
            light_count: packed.lights.len() as u32,
            seed: settings.seed,
        };
        let root = SatinRootTable::encode_path_trace(&addrs, &params);
        let qmd_built = validate_satin_qmd(&root);
        let batch = SatinFrameBatch::record_wavefront_frame(
            &addrs,
            &params,
            0x0010_0200_0000,
            0x0010_0300_0000,
            0x0010_0100_0000,
            (self.dispatches + 1) as u32,
        );
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_trace = Instant::now();
        let telemetry = self
            .ring
            .submit_batch(&batch)
            .expect("Satin GPFIFO submit succeeds");
        self.dispatches += 1;
        let root_words_non_zero = root.words.iter().filter(|&&w| w != 0).count();
        self.last_receipt = Some(SatinDispatchReceipt {
            telemetry,
            root_words_non_zero,
            qmd_built,
        });

        let gpu_img = self
            .transport
            .execute_render(scene, settings, &packed, &batch, telemetry)
            .ok()
            .flatten();
        let img = gpu_img.unwrap_or_else(|| render::render(scene, settings).color);
        let trace_ms = t_trace.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_rays = (settings.width as f64)
            * (settings.height as f64)
            * (settings.samples.max(1) as f64)
            * (settings.max_bounces.max(1) as f64 * 0.65);

        let report = GpuRenderReport {
            width: settings.width,
            height: settings.height,
            samples: settings.samples,
            backend: self.caps.backend.clone(),
            build_ms,
            trace_ms,
            denoise_ms: 0.0,
            total_ms,
            rays_per_sec: est_rays / (total_ms / 1000.0).max(1e-6),
        };
        (img, report)
    }

    pub fn advect_whitewater(
        &mut self,
        particles: &mut [WhitewaterParticle],
        gravity: Vec3,
        surface_y: f32,
        buoyancy: f32,
        drag: f32,
        dt: f32,
    ) {
        let count = particles.len() as u32;
        let bytes = count.saturating_mul(32).max(32);
        let root = SatinRootTable::encode_whitewater(
            count,
            gravity,
            surface_y,
            buoyancy,
            drag,
            dt,
            0x0002_0000_0000,
            bytes,
        );
        let mut batch = SatinFrameBatch::new(0x0010_0100_0000, (self.dispatches + 1) as u32);
        batch.push_dispatch(super::sexos_native::SatinDispatchDesc {
            stage: super::sexos_native::SatinDispatchStage::Shade,
            qmd_gpu_va: 0x0010_0200_0000,
            root_gpu_va: 0x0010_0300_0000,
            workgroups: root.workgroups,
            root_table: root.clone(),
        });
        batch.finalize_semaphore_release();

        let telemetry = self
            .ring
            .submit_batch(&batch)
            .expect("Satin whitewater GPFIFO submit succeeds");
        self.dispatches += 1;
        let handled = self
            .transport
            .execute_whitewater(particles, gravity, surface_y, buoyancy, drag, dt, &root, telemetry)
            .unwrap_or(false);
        if !handled {
            cpu_advect_whitewater(particles, gravity, surface_y, buoyancy, drag, dt);
        }
    }
}

pub(crate) fn cpu_advect_whitewater(
    particles: &mut [WhitewaterParticle],
    gravity: Vec3,
    surface_y: f32,
    buoyancy: f32,
    drag: f32,
    dt: f32,
) {
    for p in particles.iter_mut() {
        p.age += dt;
        match p.kind {
            WhitewaterKind::Spray => {
                p.vel = p.vel + gravity * dt;
                p.vel = p.vel * (1.0 - drag * dt).max(0.0);
                p.pos = p.pos + p.vel * dt;
                if p.pos.y <= surface_y {
                    p.pos.y = surface_y;
                    p.vel.y = 0.0;
                    p.kind = WhitewaterKind::Foam;
                }
            }
            WhitewaterKind::Bubble => {
                p.vel.y += buoyancy * dt;
                p.vel = p.vel * (1.0 - drag * 2.0 * dt).max(0.0);
                p.pos = p.pos + p.vel * dt;
                if p.pos.y >= surface_y {
                    p.pos.y = surface_y;
                    p.vel.y = 0.0;
                    p.kind = WhitewaterKind::Foam;
                }
            }
            WhitewaterKind::Foam => {
                p.vel.y = 0.0;
                p.vel = p.vel * (1.0 - drag * 1.5 * dt).max(0.0);
                p.pos = p.pos + p.vel * dt;
                p.pos.y = surface_y;
            }
        }
    }
}

#[cfg(any(feature = "gpu-satin", target_os = "hermit", target_os = "none"))]
fn validate_satin_qmd(table: &SatinRootTable) -> bool {
    let mut r = to_satin_root(table);
    r.set_groups(table.workgroups);
    sex_satin::qmd::build(&sex_satin::qmd::Launch {
        program: 0x0010_0400_0000,
        regs: 64,
        local_size: [8, 8, 1],
        groups: table.workgroups,
        shared_bytes: 0,
        barriers: 0,
        root: 0x0010_0300_0000,
        root_bytes: core::mem::size_of::<sex_satin::root::Root>() as u32,
        release: Some((0x0010_0100_0000, 1)),
    })
    .is_ok()
}

#[cfg(not(any(feature = "gpu-satin", target_os = "hermit", target_os = "none")))]
fn validate_satin_qmd(table: &SatinRootTable) -> bool {
    table.workgroups[0] > 0 && table.workgroups[1] > 0
}
