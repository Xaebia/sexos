// SPDX-License-Identifier: GPL-3.0-only
//! SexOS native **Satin** Vulkan compute dispatch bridge (`crates/sex-satin`).
//!
//! Encodes Polymour's path-tracing, denoising, and whitewater storage buffers + push
//! constants into Satin's 0x280-byte Ampere root table ABI (`sex_bobbin::abi::ROOT_SIZE`),
//! batches 7-stage wavefront frames (`SatinFrameBatch`), submits them over a usermode
//! `UsermodeSubmitRing`, and probes `sexgpu-nv` (PD53) on SexOS targets so SexOS
//! builds dispatch to real GPU hardware instead of unconditionally falling back to CPU.

use super::pack::{GpuCamera, GpuRenderParams, GpuWhitewaterParams, GpuWhitewaterParticle, PackedGpuScene};
use super::sexos_native::{SatinFrameBatch, SubmitTelemetry, UsermodeSubmitRing};
use super::{GpuBackendKind, GpuCapabilities, GpuRenderReport};
use crate::math::Vec3;
use crate::physics::whitewater::{WhitewaterKind, WhitewaterParticle};
use crate::render::{self, RenderSettings};
use crate::scene::{Image, Scene};
use core::mem::{offset_of, size_of};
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

pub const PDX_RING_RECORDS: usize = 63;
pub const PDX_RING_OP_EXEC: u32 = 1;
pub const PDX_RING_OP_BIND: u32 = 2;
pub const PDX_RING_OP_UNBIND: u32 = 3;
pub const PDX_RING_OP_SEAL: u32 = 6;
const PDX_PAGE_BYTES: usize = 4096;
const SATIN_ARENA_GPU_VA: u64 = 0x0001_0000_0000;

/// Exact ABI mirror of `sex_pdx::nvidia_gpu::ring_v3::Record` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PdxRingRecord {
    pub op: u32,
    pub flags: u32,
    pub w: [u64; 7],
}

/// Exact ABI mirror of `sex_pdx::nvidia_gpu::ring_v3::Ring` (4096 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PdxRingPage {
    pub tail: u32,
    pub reserved: [u32; 15],
    pub records: [PdxRingRecord; PDX_RING_RECORDS],
}

impl Default for PdxRingPage {
    fn default() -> Self {
        Self {
            tail: 0,
            reserved: [0; 15],
            records: [PdxRingRecord::default(); PDX_RING_RECORDS],
        }
    }
}

/// Exact ABI mirror of `sex_pdx::nvidia_gpu::ring_v3::Status` inside a 4 KiB page.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PdxStatusPage {
    pub magic: u32,
    pub version: u32,
    pub epoch: u64,
    pub context: u64,
    pub head: u32,
    pub awake: u32,
    pub completed: u64,
    pub lost: u32,
    pub reserved: u32,
    pub release_va: u64,
}

const _: () = {
    assert!(size_of::<PdxRingRecord>() == 64);
    assert!(size_of::<PdxRingPage>() == PDX_PAGE_BYTES);
    assert!(offset_of!(PdxRingPage, records) == 64);
    assert!(size_of::<PdxStatusPage>() == 56);
    assert!(offset_of!(PdxStatusPage, head) == 24);
    assert!(offset_of!(PdxStatusPage, awake) == 28);
    assert!(offset_of!(PdxStatusPage, completed) == 32);
    assert!(offset_of!(PdxStatusPage, lost) == 40);
};

/// Active `nvk_v3` GPU compute channel handle and lent control pages.
#[derive(Clone, Copy, Debug)]
pub struct PdxChannel {
    pub epoch: u64,
    pub context: u64,
    pub ring_ptr: *mut PdxRingPage,
    pub status_ptr: *const PdxStatusPage,
}

// Safety: lent ring/status page pointers belong exclusively to `SexosPdxTransport`
// and are only accessed sequentially via `&mut self`.
unsafe impl Send for PdxChannel {}

/// Kernel / simulated PD53 (`sexgpu-nv`) command bridge used by [`SexosPdxTransport`].
pub trait PdxComputeBridge: Send {
    fn probe_identity(&self) -> Option<SatinDeviceInfo>;
    fn open_channel(&mut self) -> Result<PdxChannel, &'static str>;
    fn pin_host_pages(&mut self, epoch: u64, ptr: *mut u8, pages: u64) -> Result<u64, &'static str>;
    fn unpin_host_pages(&mut self, epoch: u64, object: u64);
    fn kick_and_wait(&mut self, channel: &PdxChannel, point: u64) -> Result<(), &'static str>;
    fn close_channel(&mut self, channel: &PdxChannel);
}

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
fn dma_offer_to_pd53(va: u64, bytes: u64) -> Result<(), &'static str> {
    use sex_pdx::dma_lend::{DEVICE_READ, DEVICE_WRITE, OP_OFFER, SYS_DMA};
    let access = DEVICE_READ | DEVICE_WRITE;
    let lender = u64::from(sex_pdx::nvidia_gpu::GPU_PD);
    let status: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_DMA => status,
            in("rdi") OP_OFFER,
            inlateout("rsi") va => _,
            inlateout("rdx") bytes => _,
            inlateout("r10") lender => _,
            inlateout("r8") access => _,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    if status == 0 {
        Ok(())
    } else {
        Err("SYS_DMA OP_OFFER to PD53 failed")
    }
}

/// Live SexOS `sexgpu-nv` (PD53) `nvk_v3` bridge using real PDX IPC and `SYS_DMA` loans.
#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
pub struct SexosKernelPdxBridge;

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
impl SexosKernelPdxBridge {
    fn call_v3(call: sex_pdx::nvidia_gpu::v3::Call) -> Result<u64, &'static str> {
        let wire = call.wire();
        let reply = sex_pdx::pdx_call_checked(
            sex_pdx::nvidia_gpu::SWEEP_SLOT,
            wire.opcode,
            wire.args[0],
            wire.args[1],
            wire.args[2],
        )
        .map_err(|_| "PD53 nvk_v3 IPC transport failed")?;
        if sex_pdx::nvidia_gpu::v3::is_error(reply) {
            return Err("PD53 nvk_v3 returned error status");
        }
        Ok(reply)
    }
}

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
impl PdxComputeBridge for SexosKernelPdxBridge {
    fn probe_identity(&self) -> Option<SatinDeviceInfo> {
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
        Some(SatinDeviceInfo {
            arch,
            vendor_id,
            device_id,
            chipset,
            service_epoch: epoch,
            max_storage_buffer_bytes: vram_probe,
            workgroup_size: [8, 8, 1],
        })
    }

    fn open_channel(&mut self) -> Result<PdxChannel, &'static str> {
        use sex_pdx::nvidia_gpu::v3::{self, Call};
        let epoch = Self::call_v3(Call::Open)?;
        let engines = v3::ENGINE_COMPUTE | v3::ENGINE_COPY | v3::ENGINE_BIND;
        let context = match Self::call_v3(Call::CtxCreate { epoch, engines }) {
            Ok(c) => c,
            Err(e) => {
                let _ = Self::call_v3(Call::Close { epoch });
                return Err(e);
            }
        };
        let ring_va = match Self::call_v3(Call::CtxPage {
            context,
            which: v3::PAGE_RING,
        }) {
            Ok(va) if va != 0 => va,
            _ => {
                let _ = Self::call_v3(Call::CtxDestroy { context });
                let _ = Self::call_v3(Call::Close { epoch });
                return Err("PD53 CtxPage(PAGE_RING) failed");
            }
        };
        let status_va = match Self::call_v3(Call::CtxPage {
            context,
            which: v3::PAGE_STATUS,
        }) {
            Ok(va) if va != 0 => va,
            _ => {
                let _ = Self::call_v3(Call::CtxDestroy { context });
                let _ = Self::call_v3(Call::Close { epoch });
                return Err("PD53 CtxPage(PAGE_STATUS) failed");
            }
        };
        Ok(PdxChannel {
            epoch,
            context,
            ring_ptr: ring_va as *mut PdxRingPage,
            status_ptr: status_va as *const PdxStatusPage,
        })
    }

    fn pin_host_pages(&mut self, epoch: u64, ptr: *mut u8, pages: u64) -> Result<u64, &'static str> {
        let addr = ptr as u64;
        if addr % PDX_PAGE_BYTES as u64 != 0 || pages == 0 {
            return Err("pin_host_pages requires page-aligned non-zero range");
        }
        dma_offer_to_pd53(addr, pages * PDX_PAGE_BYTES as u64)?;
        Self::call_v3(sex_pdx::nvidia_gpu::v3::Call::MemPin {
            epoch,
            address: addr,
            pages,
        })
    }

    fn unpin_host_pages(&mut self, epoch: u64, object: u64) {
        let _ = Self::call_v3(sex_pdx::nvidia_gpu::v3::Call::MemUnpin { epoch, object });
    }

    fn kick_and_wait(&mut self, channel: &PdxChannel, point: u64) -> Result<(), &'static str> {
        use sex_pdx::nvidia_gpu::v3::{Call, WAIT_AGAIN, WAIT_DONE};
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let awake = unsafe { core::ptr::read_volatile(&(*channel.status_ptr).awake) };
        if awake == 0 {
            Self::call_v3(Call::Kick {
                context: channel.context,
            })?;
        }
        for _ in 0..64 {
            let status = unsafe { core::ptr::read_volatile(channel.status_ptr) };
            if status.lost != 0 {
                return Err("PD53 GPU context lost");
            }
            if status.completed >= point {
                return Ok(());
            }
            match Self::call_v3(Call::WaitPoint {
                context: channel.context,
                point,
            })? {
                WAIT_DONE => return Ok(()),
                WAIT_AGAIN => continue,
                _ => return Err("PD53 WaitPoint unexpected reply"),
            }
        }
        Err("PD53 WaitPoint timed out")
    }

    fn close_channel(&mut self, channel: &PdxChannel) {
        use sex_pdx::nvidia_gpu::v3::Call;
        let _ = Self::call_v3(Call::CtxDestroy {
            context: channel.context,
        });
        let _ = Self::call_v3(Call::Close {
            epoch: channel.epoch,
        });
    }
}

struct PageAlignedArena {
    _backing: Vec<u8>,
    aligned_offset: usize,
    pages: u64,
}

impl PageAlignedArena {
    fn new(payload_bytes: usize) -> Self {
        let pages = payload_bytes.max(PDX_PAGE_BYTES).div_ceil(PDX_PAGE_BYTES) as u64;
        let backing_len = (pages as usize) * PDX_PAGE_BYTES + PDX_PAGE_BYTES;
        let mut backing = vec![0u8; backing_len];
        let base_addr = backing.as_ptr() as usize;
        let rem = base_addr % PDX_PAGE_BYTES;
        let aligned_offset = if rem == 0 { 0 } else { PDX_PAGE_BYTES - rem };
        let _ = &mut backing[aligned_offset];
        Self {
            _backing: backing,
            aligned_offset,
            pages,
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        unsafe { self._backing.as_mut_ptr().add(self.aligned_offset) }
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        let len = (self.pages as usize) * PDX_PAGE_BYTES;
        unsafe { core::slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn write_bytes_at(dst: &mut [u8], off: usize, src: &[u8]) {
    dst[off..off + src.len()].copy_from_slice(src);
}

fn write_struct_slice_bytes<T>(dst: &mut [u8], off: usize, items: &[T]) {
    let bytes_len = core::mem::size_of_val(items);
    if bytes_len == 0 {
        return;
    }
    let src = unsafe { core::slice::from_raw_parts(items.as_ptr() as *const u8, bytes_len) };
    dst[off..off + bytes_len].copy_from_slice(src);
}

fn build_qmd_bytes(table: &SatinRootTable, root_va: u64, release_va: u64, release_val: u32) -> [u8; 256] {
    #[cfg(any(feature = "gpu-satin", target_os = "hermit", target_os = "none"))]
    {
        let mut r = to_satin_root(table);
        r.set_groups(table.workgroups);
        if let Ok(qmd) = sex_satin::qmd::build(&sex_satin::qmd::Launch {
            program: SATIN_ARENA_GPU_VA,
            regs: 64,
            local_size: [8, 8, 1],
            groups: table.workgroups,
            shared_bytes: 0,
            barriers: 0,
            root: root_va,
            root_bytes: size_of::<sex_satin::root::Root>() as u32,
            release: Some((release_va, release_val)),
        }) {
            return qmd.bytes();
        }
    }
    let mut words = [0u32; 64];
    words[0] = 0x514d_4433; // fallback metadata tag when compiled without gpu-satin
    words[1] = table.workgroups[0];
    words[2] = table.workgroups[1];
    words[3] = table.workgroups[2];
    words[4] = root_va as u32;
    words[5] = (root_va >> 32) as u32;
    words[6] = release_va as u32;
    words[7] = (release_va >> 32) as u32;
    words[8] = release_val;
    let mut out = [0u8; 256];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Live or test-simulated SexOS `sexgpu-nv` (PD53) Satin `nvk_v3` compute transport.
pub struct SexosPdxTransport<B: PdxComputeBridge> {
    info: SatinDeviceInfo,
    bridge: B,
    channel: Option<PdxChannel>,
    next_point: u64,
}

#[cfg(all(target_arch = "x86_64", any(target_os = "hermit", target_os = "none")))]
impl SexosPdxTransport<SexosKernelPdxBridge> {
    pub fn try_probe() -> Option<Self> {
        Self::with_bridge_probe(SexosKernelPdxBridge)
    }
}

impl<B: PdxComputeBridge> SexosPdxTransport<B> {
    pub fn with_bridge_probe(bridge: B) -> Option<Self> {
        let info = bridge.probe_identity()?;
        Some(Self {
            info,
            bridge,
            channel: None,
            next_point: 1,
        })
    }

    pub fn with_bridge(info: SatinDeviceInfo, bridge: B) -> Self {
        Self {
            info,
            bridge,
            channel: None,
            next_point: 1,
        }
    }

    pub fn bridge(&self) -> &B {
        &self.bridge
    }

    fn ensure_channel(&mut self) -> Result<PdxChannel, &'static str> {
        if let Some(ch) = self.channel {
            let lost = unsafe { core::ptr::read_volatile(&(*ch.status_ptr).lost) };
            if lost == 0 {
                return Ok(ch);
            }
            self.bridge.close_channel(&ch);
            self.channel = None;
        }
        let ch = self.bridge.open_channel()?;
        self.channel = Some(ch);
        Ok(ch)
    }

    fn push_ring_records(channel: &PdxChannel, recs: &[PdxRingRecord]) {
        unsafe {
            let ring = &mut *channel.ring_ptr;
            let mut tail = core::ptr::read_volatile(&ring.tail);
            for rec in recs {
                let slot = (tail as usize) % PDX_RING_RECORDS;
                core::ptr::write_volatile(&mut ring.records[slot], *rec);
                tail = tail.wrapping_add(1);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::write_volatile(&mut ring.tail, tail);
        }
    }

    fn submit_arena(
        &mut self,
        arena: &mut PageAlignedArena,
        pushbuf_offset: usize,
        pushbuf_bytes: u32,
    ) -> Result<(), &'static str> {
        let ch = self.ensure_channel()?;
        let object = self
            .bridge
            .pin_host_pages(ch.epoch, arena.as_mut_ptr(), arena.pages)?;
        let total_bytes = arena.pages * PDX_PAGE_BYTES as u64;
        let point = self.next_point.max(1);
        self.next_point = point.wrapping_add(1).max(1);

        let bind_rec = PdxRingRecord {
            op: PDX_RING_OP_BIND,
            flags: 0,
            w: [SATIN_ARENA_GPU_VA, object, 0, total_bytes, 0, 0, 0],
        };
        let exec_rec = PdxRingRecord {
            op: PDX_RING_OP_EXEC,
            flags: 0,
            w: [
                SATIN_ARENA_GPU_VA + pushbuf_offset as u64,
                u64::from(pushbuf_bytes.max(4)),
                0,
                0,
                0,
                0,
                0,
            ],
        };
        let seal_rec = PdxRingRecord {
            op: PDX_RING_OP_SEAL,
            flags: 0,
            w: [point, 0, 0, 0, 0, 0, 0],
        };
        Self::push_ring_records(&ch, &[bind_rec, exec_rec, seal_rec]);
        let wait_res = self.bridge.kick_and_wait(&ch, point);

        let unbind_rec = PdxRingRecord {
            op: PDX_RING_OP_UNBIND,
            flags: 0,
            w: [SATIN_ARENA_GPU_VA, 0, 0, total_bytes, 0, 0, 0],
        };
        let unbind_point = self.next_point.max(1);
        self.next_point = unbind_point.wrapping_add(1).max(1);
        let unbind_seal = PdxRingRecord {
            op: PDX_RING_OP_SEAL,
            flags: 0,
            w: [unbind_point, 0, 0, 0, 0, 0, 0],
        };
        Self::push_ring_records(&ch, &[unbind_rec, unbind_seal]);
        let _ = self.bridge.kick_and_wait(&ch, unbind_point);
        self.bridge.unpin_host_pages(ch.epoch, object);
        wait_res
    }
}

impl<B: PdxComputeBridge> Drop for SexosPdxTransport<B> {
    fn drop(&mut self) {
        if let Some(ch) = self.channel.take() {
            self.bridge.close_channel(&ch);
        }
    }
}

impl<B: PdxComputeBridge> SatinTransport for SexosPdxTransport<B> {
    fn device_info(&self) -> &SatinDeviceInfo {
        &self.info
    }

    fn scene_addresses(&self, packed: &PackedGpuScene, width: u32, height: u32) -> SatinSceneAddresses {
        let base = SATIN_ARENA_GPU_VA + 0x0010_0000;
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
        settings: &RenderSettings,
        packed: &PackedGpuScene,
        batch: &SatinFrameBatch,
        telemetry: SubmitTelemetry,
    ) -> Result<Option<Image>, &'static str> {
        let width = settings.width.max(1);
        let height = settings.height.max(1);
        let px_count = (width as usize).saturating_mul(height as usize);
        let px_bytes = px_count.saturating_mul(16).max(16);

        let push_bytes = (batch.pushbuf_words.len() * 4).max(4);
        let num_dispatches = batch.dispatches.len().max(1);
        let roots_off = align_up(push_bytes, 256);
        let roots_bytes = num_dispatches * 0x280;
        let qmds_off = align_up(roots_off + roots_bytes, 256);
        let qmds_bytes = num_dispatches * 256;

        let bvh_off = align_up(qmds_off + qmds_bytes, 256);
        let bvh_bytes = (packed.bvh_nodes.len() * 32).max(32);
        let tris_off = align_up(bvh_off + bvh_bytes, 256);
        let tris_bytes = (packed.tris.len() * 96).max(96);
        let mats_off = align_up(tris_off + tris_bytes, 256);
        let mats_bytes = (packed.materials.len() * 48).max(48);
        let lights_off = align_up(mats_off + mats_bytes, 256);
        let lights_bytes = (packed.lights.len() * 48).max(48);
        let cam_off = align_up(lights_off + lights_bytes, 256);
        let cam_bytes = size_of::<GpuCamera>();

        let fb_off = align_up(cam_off + cam_bytes, 256);
        let normal_off = align_up(fb_off + px_bytes, 256);
        let albedo_off = align_up(normal_off + px_bytes, 256);
        let sem_off = align_up(albedo_off + px_bytes, 256);
        let total_bytes = sem_off + 64;

        let arena_addrs = SatinSceneAddresses {
            bvh_nodes: (SATIN_ARENA_GPU_VA + bvh_off as u64, bvh_bytes as u32),
            tris: (SATIN_ARENA_GPU_VA + tris_off as u64, tris_bytes as u32),
            materials: (SATIN_ARENA_GPU_VA + mats_off as u64, mats_bytes as u32),
            lights: (SATIN_ARENA_GPU_VA + lights_off as u64, lights_bytes as u32),
            camera: (SATIN_ARENA_GPU_VA + cam_off as u64, cam_bytes as u32),
            accum_color: (SATIN_ARENA_GPU_VA + fb_off as u64, px_bytes as u32),
            gbuf_normal: (SATIN_ARENA_GPU_VA + normal_off as u64, px_bytes as u32),
            gbuf_albedo: (SATIN_ARENA_GPU_VA + albedo_off as u64, px_bytes as u32),
        };
        let params = GpuRenderParams {
            width,
            height,
            sample_start: 0,
            sample_count: settings.samples.max(1),
            max_bounces: settings.max_bounces.max(1),
            tri_count: packed.tris.len() as u32,
            light_count: packed.lights.len() as u32,
            seed: settings.seed,
        };
        let rebased_root = SatinRootTable::encode_path_trace(&arena_addrs, &params);

        let mut arena = PageAlignedArena::new(total_bytes);
        let buf = arena.slice_mut();
        write_struct_slice_bytes(buf, 0, &batch.pushbuf_words);
        for idx in 0..num_dispatches {
            let root_src = if let Some(d) = batch.dispatches.get(idx) {
                let mut r = d.root_table.clone();
                if idx == 0 || r.buffer_va(5) != 0 {
                    r.words[64..80].copy_from_slice(&rebased_root.words[64..80]);
                    r.words[128..136].copy_from_slice(&rebased_root.words[128..136]);
                }
                r
            } else {
                rebased_root.clone()
            };
            let r_off = roots_off + idx * 0x280;
            write_struct_slice_bytes(buf, r_off, &root_src.words);
            let qmd = build_qmd_bytes(
                &root_src,
                SATIN_ARENA_GPU_VA + r_off as u64,
                SATIN_ARENA_GPU_VA + sem_off as u64,
                telemetry.fence_value,
            );
            write_bytes_at(buf, qmds_off + idx * 256, &qmd);
        }
        write_struct_slice_bytes(buf, bvh_off, &packed.bvh_nodes);
        write_struct_slice_bytes(buf, tris_off, &packed.tris);
        write_struct_slice_bytes(buf, mats_off, &packed.materials);
        write_struct_slice_bytes(buf, lights_off, &packed.lights);
        write_struct_slice_bytes(buf, cam_off, &[packed.camera]);

        // Sentinel NaN alpha so we only adopt GPU output if hardware/kernel actually wrote pixels.
        let nan_px = [0.0f32, 0.0, 0.0, f32::NAN];
        for i in 0..px_count {
            let p_off = fb_off + i * 16;
            for (c, f) in nan_px.iter().enumerate() {
                buf[p_off + c * 4..p_off + c * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
        }

        if self.submit_arena(&mut arena, 0, push_bytes as u32).is_err() {
            return Ok(None);
        }

        let buf = arena.slice_mut();
        let mut pixels = Vec::with_capacity(px_count);
        for i in 0..px_count {
            let p_off = fb_off + i * 16;
            let mut px = [0.0f32; 4];
            for (c, slot) in px.iter_mut().enumerate() {
                let b: [u8; 4] = buf[p_off + c * 4..p_off + c * 4 + 4]
                    .try_into()
                    .map_err(|_| "short framebuffer slice")?;
                *slot = f32::from_le_bytes(b);
            }
            if !px[3].is_finite() {
                return Ok(None);
            }
            pixels.push(px);
        }

        Ok(Some(Image {
            name: "SatinGPU".into(),
            width,
            height,
            pixels,
        }))
    }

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
    ) -> Result<bool, &'static str> {
        if particles.is_empty() {
            return Ok(true);
        }
        let count = particles.len();
        let packed_particles: Vec<GpuWhitewaterParticle> = particles
            .iter()
            .map(|p| GpuWhitewaterParticle::from_cpu(p, buoyancy, drag))
            .collect();
        let ww_params = GpuWhitewaterParams {
            gravity: [gravity.x, gravity.y, gravity.z],
            surface_y,
            dt,
            count: count as u32,
            _pad0: 0,
            _pad1: 0,
        };

        let mut push_words = vec![0u32; 16];
        push_words[0] = telemetry.fence_value;
        push_words[1] = count as u32;
        let push_bytes = push_words.len() * 4;
        let root_off = align_up(push_bytes, 256);
        let qmd_off = align_up(root_off + 0x280, 256);
        let params_off = align_up(qmd_off + 256, 256);
        let parts_off = align_up(params_off + size_of::<GpuWhitewaterParams>(), 256);
        let parts_bytes = count * size_of::<GpuWhitewaterParticle>();
        let sem_off = align_up(parts_off + parts_bytes, 256);
        let total_bytes = sem_off + 64;

        let rebased_root = SatinRootTable::encode_whitewater(
            count as u32,
            gravity,
            surface_y,
            buoyancy,
            drag,
            dt,
            SATIN_ARENA_GPU_VA + parts_off as u64,
            parts_bytes as u32,
        );
        let mut combined_root = root.clone();
        combined_root.words[64..66].copy_from_slice(&rebased_root.words[64..66]);
        combined_root.words[128] = rebased_root.words[128];

        let mut arena = PageAlignedArena::new(total_bytes);
        let buf = arena.slice_mut();
        write_struct_slice_bytes(buf, 0, &push_words);
        write_struct_slice_bytes(buf, root_off, &combined_root.words);
        let qmd = build_qmd_bytes(
            &combined_root,
            SATIN_ARENA_GPU_VA + root_off as u64,
            SATIN_ARENA_GPU_VA + sem_off as u64,
            telemetry.fence_value,
        );
        write_bytes_at(buf, qmd_off, &qmd);
        write_struct_slice_bytes(buf, params_off, &[ww_params]);
        write_struct_slice_bytes(buf, parts_off, &packed_particles);

        if self.submit_arena(&mut arena, 0, push_bytes as u32).is_err() {
            return Ok(false);
        }

        let buf = arena.slice_mut();
        let sem_val = u32::from_le_bytes(buf[sem_off..sem_off + 4].try_into().unwrap_or([0; 4]));
        if sem_val != telemetry.fence_value {
            return Ok(false);
        }

        let out_slice = unsafe {
            core::slice::from_raw_parts(
                buf.as_ptr().add(parts_off) as *const GpuWhitewaterParticle,
                count,
            )
        };
        for (dst, src) in particles.iter_mut().zip(out_slice.iter()) {
            src.write_back(dst);
        }
        Ok(true)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Clone, Copy)]
    struct PinnedRange {
        ptr: *mut u8,
        bytes: usize,
    }
    unsafe impl Send for PinnedRange {}

    #[derive(Clone, Copy)]
    struct MappedGpuVa {
        gpu_va: u64,
        ptr: *mut u8,
        bytes: usize,
    }
    unsafe impl Send for MappedGpuVa {}

    struct SimPdxBridge {
        info: SatinDeviceInfo,
        ring: Box<PdxRingPage>,
        status: Box<PdxStatusPage>,
        next_obj: u64,
        pinned: HashMap<u64, PinnedRange>,
        mapped: Option<MappedGpuVa>,
        fail_kicks: bool,
        executed_ops: Vec<u32>,
        exec_byte_lengths: Vec<u64>,
        whitewater_mode: bool,
    }

    impl SimPdxBridge {
        fn new(fail_kicks: bool) -> Self {
            Self {
                info: SatinDeviceInfo {
                    arch: "NVIDIA RTX Sim (GA102)".into(),
                    vendor_id: 0x10de,
                    device_id: 0x2204,
                    chipset: 0x172,
                    service_epoch: 42,
                    max_storage_buffer_bytes: 1024 * 1024 * 1024,
                    workgroup_size: [8, 8, 1],
                },
                ring: Box::new(PdxRingPage::default()),
                status: Box::new(PdxStatusPage::default()),
                next_obj: 100,
                pinned: HashMap::new(),
                mapped: None,
                fail_kicks,
                executed_ops: Vec::new(),
                exec_byte_lengths: Vec::new(),
                whitewater_mode: false,
            }
        }

        fn process_exec_on_mapped(&mut self, exec_gpu_va: u64, exec_bytes: u64) {
            let Some(m) = self.mapped else { return; };
            let off = (exec_gpu_va - m.gpu_va) as usize;
            assert!(off + exec_bytes as usize <= m.bytes);
            let arena = unsafe { core::slice::from_raw_parts_mut(m.ptr, m.bytes) };
            let roots_off = align_up(exec_bytes as usize, 256);

            if self.whitewater_mode {
                let fence_val = u32::from_le_bytes(arena[0..4].try_into().unwrap());
                let count = u32::from_le_bytes(arena[4..8].try_into().unwrap()) as usize;
                let parts_gpu_va = u64::from_le_bytes([
                    arena[roots_off + 64 * 4],
                    arena[roots_off + 64 * 4 + 1],
                    arena[roots_off + 64 * 4 + 2],
                    arena[roots_off + 64 * 4 + 3],
                    arena[roots_off + 65 * 4],
                    arena[roots_off + 65 * 4 + 1],
                    arena[roots_off + 65 * 4 + 2],
                    arena[roots_off + 65 * 4 + 3],
                ]);
                let parts_off = (parts_gpu_va - m.gpu_va) as usize;
                let parts_bytes = count * size_of::<GpuWhitewaterParticle>();
                let sem_off = align_up(parts_off + parts_bytes, 256);
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        arena.as_mut_ptr().add(parts_off) as *mut GpuWhitewaterParticle,
                        count,
                    )
                };
                for p in out_slice.iter_mut() {
                    p.pos_age[1] += 0.25; // simulated GPU upward displacement
                    p.pos_age[3] += 0.016; // dt
                }
                arena[sem_off..sem_off + 4].copy_from_slice(&fence_val.to_le_bytes());
                return;
            }

            // Path-tracing root table inspection at `roots_off`
            let w = u32::from_le_bytes(arena[roots_off + 4 * 4..roots_off + 4 * 4 + 4].try_into().unwrap());
            let h = u32::from_le_bytes(arena[roots_off + 5 * 4..roots_off + 5 * 4 + 4].try_into().unwrap());
            let fb_gpu_va = u64::from_le_bytes([
                arena[roots_off + (64 + 5 * 2) * 4],
                arena[roots_off + (64 + 5 * 2) * 4 + 1],
                arena[roots_off + (64 + 5 * 2) * 4 + 2],
                arena[roots_off + (64 + 5 * 2) * 4 + 3],
                arena[roots_off + (64 + 5 * 2 + 1) * 4],
                arena[roots_off + (64 + 5 * 2 + 1) * 4 + 1],
                arena[roots_off + (64 + 5 * 2 + 1) * 4 + 2],
                arena[roots_off + (64 + 5 * 2 + 1) * 4 + 3],
            ]);
            let fb_off = (fb_gpu_va - m.gpu_va) as usize;
            let px_count = (w as usize) * (h as usize);
            for i in 0..px_count {
                let p_off = fb_off + i * 16;
                let px = [0.25f32, 0.50, 0.75, 1.0];
                for (c, val) in px.iter().enumerate() {
                    arena[p_off + c * 4..p_off + c * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }

    impl PdxComputeBridge for SimPdxBridge {
        fn probe_identity(&self) -> Option<SatinDeviceInfo> {
            Some(self.info.clone())
        }

        fn open_channel(&mut self) -> Result<PdxChannel, &'static str> {
            self.status.magic = 0x334b_564e;
            self.status.version = 3;
            self.status.epoch = 42;
            self.status.context = 7;
            Ok(PdxChannel {
                epoch: 42,
                context: 7,
                ring_ptr: (&mut *self.ring) as *mut PdxRingPage,
                status_ptr: (&*self.status) as *const PdxStatusPage,
            })
        }

        fn pin_host_pages(&mut self, _epoch: u64, ptr: *mut u8, pages: u64) -> Result<u64, &'static str> {
            assert_eq!((ptr as usize) % PDX_PAGE_BYTES, 0);
            assert!(pages > 0);
            let obj = self.next_obj;
            self.next_obj += 1;
            self.pinned.insert(
                obj,
                PinnedRange {
                    ptr,
                    bytes: (pages as usize) * PDX_PAGE_BYTES,
                },
            );
            Ok(obj)
        }

        fn unpin_host_pages(&mut self, _epoch: u64, object: u64) {
            self.pinned.remove(&object);
        }

        fn kick_and_wait(&mut self, _channel: &PdxChannel, point: u64) -> Result<(), &'static str> {
            if self.fail_kicks {
                return Err("simulated PD53 busy/lost");
            }
            while self.status.head != self.ring.tail {
                let slot = (self.status.head as usize) % PDX_RING_RECORDS;
                let rec = self.ring.records[slot];
                self.executed_ops.push(rec.op);
                match rec.op {
                    PDX_RING_OP_BIND => {
                        let pinned = self.pinned.get(&rec.w[1]).copied().expect("pinned obj");
                        assert_eq!(pinned.bytes as u64, rec.w[3]);
                        self.mapped = Some(MappedGpuVa {
                            gpu_va: rec.w[0],
                            ptr: pinned.ptr,
                            bytes: pinned.bytes,
                        });
                    }
                    PDX_RING_OP_EXEC => {
                        self.exec_byte_lengths.push(rec.w[1]);
                        self.process_exec_on_mapped(rec.w[0], rec.w[1]);
                    }
                    PDX_RING_OP_UNBIND => {
                        self.mapped = None;
                    }
                    PDX_RING_OP_SEAL => {
                        self.status.completed = rec.w[0];
                    }
                    other => panic!("unexpected ring op {other}"),
                }
                self.status.head = self.status.head.wrapping_add(1);
            }
            assert!(self.status.completed >= point);
            Ok(())
        }

        fn close_channel(&mut self, _channel: &PdxChannel) {}
    }

    #[test]
    fn simulated_pd53_ring_round_trip_renders_pixels_and_advects_whitewater() {
        let bridge = SimPdxBridge::new(false);
        let transport = SexosPdxTransport::with_bridge_probe(bridge).expect("probe succeeds");
        let mut backend = SatinBackend::with_transport(Box::new(transport));

        let scene = Scene::default();
        let settings = RenderSettings {
            width: 8,
            height: 6,
            samples: 2,
            max_bounces: 2,
            seed: 9,
            ..RenderSettings::default()
        };
        let (img, report) = backend.render_scene(&scene, &settings);
        assert_eq!(img.width, 8);
        assert_eq!(img.height, 6);
        assert_eq!(img.pixels.len(), 48);
        assert_eq!(img.pixels[0], [0.25, 0.50, 0.75, 1.0]);
        assert!(matches!(report.backend, GpuBackendKind::Satin { .. }));
        assert!(backend.last_receipt().unwrap().qmd_built);

        // Now verify whitewater GPU dispatch + pinned DMA readback
        let mut ww_bridge = SimPdxBridge::new(false);
        ww_bridge.whitewater_mode = true;
        let ww_transport = SexosPdxTransport::with_bridge_probe(ww_bridge).unwrap();
        let mut ww_backend = SatinBackend::with_transport(Box::new(ww_transport));
        let mut particles = vec![WhitewaterParticle {
            pos: Vec3::new(1.0, 2.0, 3.0),
            vel: Vec3::ZERO,
            age: 0.0,
            max_age: 2.0,
            kind: WhitewaterKind::Foam,
            size: 0.05,
        }];
        ww_backend.advect_whitewater(&mut particles, Vec3::new(0.0, -9.8, 0.0), 0.0, 2.0, 0.1, 0.016);
        assert!((particles[0].pos.y - 2.25).abs() < 1e-5);
        assert!((particles[0].age - 0.016).abs() < 1e-5);
    }

    #[test]
    fn pd53_kick_failure_falls_back_cleanly_to_cpu_render_and_physics() {
        let bridge = SimPdxBridge::new(true);
        let transport = SexosPdxTransport::with_bridge_probe(bridge).unwrap();
        let mut backend = SatinBackend::with_transport(Box::new(transport));

        let scene = Scene::default();
        let settings = RenderSettings {
            width: 4,
            height: 4,
            samples: 1,
            max_bounces: 1,
            seed: 1,
            ..RenderSettings::default()
        };
        let (img, _report) = backend.render_scene(&scene, &settings);
        assert_eq!(img.pixels.len(), 16);
        assert!(img.pixels[0][3].is_finite());

        let mut particles = vec![WhitewaterParticle {
            pos: Vec3::new(0.0, 5.0, 0.0),
            vel: Vec3::new(0.0, 1.0, 0.0),
            age: 0.0,
            max_age: 2.0,
            kind: WhitewaterKind::Spray,
            size: 0.05,
        }];
        backend.advect_whitewater(&mut particles, Vec3::new(0.0, -9.8, 0.0), 0.0, 2.0, 0.0, 0.1);
        assert!((particles[0].age - 0.1).abs() < 1e-5);
        assert!(particles[0].pos.y > 5.0);
    }
}
