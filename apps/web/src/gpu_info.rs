// SPDX-License-Identifier: GPL-3.0-only
//! Built-in `about:gpu` diagnostics page for Kaleidoscope.
//!
//! Probes live NVIDIA RTX / Mesa 25.0.3 NVK hardware telemetry via
//! `sex_pdx::nvidia_gpu` (PD53 + `nvk_v3`) on SexOS `x86_64`, falling back
//! cleanly to software CPU rasterizer telemetry when no hardware GPU is
//! offered, and renders the interactive SPIR-V 1.3 / `NvkPipelineCache` /
//! `Canvas3dStats` report.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{fence, Ordering};

use sex_gl::{
    render_about_gpu_html, run_spirv_selftest_probe, AboutGpuReport, Canvas3dAttributes,
    Canvas3dContext, CanvasContextKind, GpuComputeShader, GpuDeviceInfo, GpuDispatchKind,
    GpuDispatchPacket, GpuDriverBridge, GpuHardwareTelemetry, GpuShaderPair, NvkHardwareIdentity,
};
use sex_pdx::nvidia_gpu::{self, ring_v3, v3};

/// Tag placed in the upper 16 bits of a valid `NVK_CAPABILITY_OP` reply for selector 0.
const NVK_CAP_EPOCH_TAG: u64 = 0x4b10_0000_0000_0000;
const NVK_CAP_VALUE_MASK: u64 = 0x0000_ffff_ffff_ffff;

/// Persistent 3D / SPIR-V diagnostics state owned by [`super::Browser`].
pub(super) struct GpuDiagnostics {
    ctx: Canvas3dContext,
}

impl GpuDiagnostics {
    pub(super) fn new() -> Self {
        let ctx = Canvas3dContext::new(
            CanvasContextKind::WebGl2,
            16,
            16,
            1.0,
            Canvas3dAttributes::default(),
        )
        .expect("16x16 diagnostics Canvas3dContext is always valid");
        Self { ctx }
    }

    /// Probes live GPU hardware, processes optional `about:gpu?...` actions,
    /// and renders the interactive `about:gpu` HTML report.
    pub(super) fn render_page(&mut self, url: &str) -> String {
        let telemetry = probe_nvidia_hardware();
        if let Some(info) = telemetry.to_device_info() {
            self.ctx.enable_mesa_nvk(info);
        } else {
            self.ctx.fallback_to_software_gpu();
        }

        let action_banner = if url == "about:gpu?probe=1" {
            match run_spirv_selftest_probe(&mut self.ctx) {
                Ok(summary) => Some(summary),
                Err(err) => Some(format!("SPIR-V 1.3 probe failed: {}", err)),
            }
        } else if url == "about:gpu?clear=1" {
            self.ctx.gpu_backend_mut().cache_mut().clear();
            Some(String::from(
                "Cleared NvkPipelineCache entries (cumulative Canvas3dStats counters retained).",
            ))
        } else {
            None
        };

        let report = AboutGpuReport::from_context(&self.ctx, telemetry, action_banner);
        render_about_gpu_html(&report)
    }
}

/// Probes SexOS's `sexgpu-nv` (PD53) service for live NVIDIA RTX / NVK v3 telemetry.
///
/// On SexOS `x86_64`, queries `NVK_IDENTITY_OP` and `NVK_CAPABILITY_OP` over
/// `SWEEP_SLOT`; if PD53 is absent or the route is not granted to Kaleidoscope,
/// returns clean software CPU fallback telemetry without panicking.
pub(super) fn probe_nvidia_hardware() -> GpuHardwareTelemetry {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let id_reply = sex_pdx::pdx_call_checked(
            nvidia_gpu::SWEEP_SLOT,
            nvidia_gpu::NVK_IDENTITY_OP,
            1,
            0,
            0,
        );
        if let Ok(word) = id_reply {
            if let Some(identity) = NvkHardwareIdentity::decode_nvk_identity_word(word) {
                let epoch = sex_pdx::pdx_call_checked(
                    nvidia_gpu::SWEEP_SLOT,
                    nvidia_gpu::NVK_CAPABILITY_OP,
                    nvidia_gpu::NVK_CAPABILITY_VERSION,
                    nvidia_gpu::NVK_CAP_SERVICE_EPOCH,
                    0,
                )
                .ok()
                .and_then(|reply| {
                    if (reply & !NVK_CAP_VALUE_MASK) == NVK_CAP_EPOCH_TAG {
                        let val = reply & NVK_CAP_VALUE_MASK;
                        (val != 0).then_some(val)
                    } else {
                        None
                    }
                });
                return GpuHardwareTelemetry::mesa_nvk_live(
                    identity,
                    epoch,
                    nvidia_gpu::v3::VERSION,
                    nvidia_gpu::v3::ENGINES,
                );
            }
        }
        GpuHardwareTelemetry::software_fallback(
            "sexgpu-nv (PD53) not offered to this process; using transparent CPU software rasterizer",
        )
    }

    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (
            nvidia_gpu::GPU_PD,
            nvidia_gpu::v3::VERSION,
            nvidia_gpu::v3::ENGINES,
            NVK_CAP_EPOCH_TAG,
            NVK_CAP_VALUE_MASK,
            NvkHardwareIdentity::decode_nvk_identity_word,
        );
        GpuHardwareTelemetry::software_fallback(
            "Host build without SexOS PD53; using transparent CPU software rasterizer",
        )
    }
}

const CMD_GPU_VA: u64 = 0x1_0000_0000;
const NVK_PUSHBUF_MAGIC: u32 = 0x4E56_4B50; // "NVKP"

/// Abstract NVK v3 ring/IPC transport (`Pd53SyscallTransport` in SexOS, mockable in unit tests).
trait NvkV3Transport: core::fmt::Debug {
    fn call(&mut self, wire: v3::Wire) -> Result<u64, u64>;
    fn pin_command_page(&mut self, epoch: u64, ptr: *mut u8) -> Result<u64, u64>;
    fn unpin_command_page(&mut self, epoch: u64, object: u64);
    /// Resolves `(ring_va, status_va)` returned by `CTX_PAGE` into mutable `Ring` and read-only `Status`.
    /// # Safety
    /// Pointers come directly from PD53 `CTX_PAGE` (or test memory).
    unsafe fn map_pages(&mut self, ring_va: u64, status_va: u64) -> (*mut ring_v3::Ring, *const ring_v3::Status);
}

#[derive(Debug)]
struct Pd53SyscallTransport;

impl NvkV3Transport for Pd53SyscallTransport {
    fn call(&mut self, wire: v3::Wire) -> Result<u64, u64> {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let reply = sex_pdx::pdx_call_checked(
                nvidia_gpu::SWEEP_SLOT,
                wire.opcode,
                wire.args[0],
                wire.args[1],
                wire.args[2],
            )?;
            if v3::is_error(reply) {
                return Err(reply);
            }
            return Ok(reply);
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = wire;
            Err(v3::UNSUPPORTED)
        }
    }

    fn pin_command_page(&mut self, epoch: u64, ptr: *mut u8) -> Result<u64, u64> {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let va = ptr as u64;
            sex_pdx::dma_lend::offer(va, ring_v3::PAGE as u64)?;
            self.call(v3::Call::MemPin {
                epoch,
                address: va,
                pages: 1,
            }.wire())
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = (epoch, ptr);
            Err(v3::UNSUPPORTED)
        }
    }

    fn unpin_command_page(&mut self, epoch: u64, object: u64) {
        let _ = self.call(v3::Call::MemUnpin { epoch, object }.wire());
    }

    unsafe fn map_pages(&mut self, ring_va: u64, status_va: u64) -> (*mut ring_v3::Ring, *const ring_v3::Status) {
        (ring_va as *mut ring_v3::Ring, status_va as *const ring_v3::Status)
    }
}

#[derive(Debug)]
struct NvkV3Channel<T: NvkV3Transport> {
    transport: T,
    epoch: u64,
    context: u64,
    ring_va: u64,
    status_va: u64,
    cmd_ptr: *mut u8,
    cmd_obj: u64,
    next_point: u64,
    bound_cmd: bool,
}

impl<T: NvkV3Transport> NvkV3Channel<T> {
    fn open(mut transport: T) -> Result<Self, String> {
        let epoch = transport
            .call(v3::Call::Open.wire())
            .map_err(|e| format!("PD53 v3 OPEN failed: 0x{:x}", e))?;
        let engines = v3::ENGINE_3D | v3::ENGINE_COMPUTE | v3::ENGINE_COPY | v3::ENGINE_BIND;
        let context = match transport.call(v3::Call::CtxCreate { epoch, engines }.wire()) {
            Ok(c) => c,
            Err(e) => {
                let _ = transport.call(v3::Call::Close { epoch }.wire());
                return Err(format!("PD53 v3 CTX_CREATE failed: 0x{:x}", e));
            }
        };
        let ring_va = match transport.call(v3::Call::CtxPage { context, which: v3::PAGE_RING }.wire()) {
            Ok(v) if v != 0 => v,
            _ => {
                let _ = transport.call(v3::Call::CtxDestroy { context }.wire());
                let _ = transport.call(v3::Call::Close { epoch }.wire());
                return Err(String::from("PD53 v3 CTX_PAGE(RING) failed"));
            }
        };
        let status_va = match transport.call(v3::Call::CtxPage { context, which: v3::PAGE_STATUS }.wire()) {
            Ok(v) if v != 0 => v,
            _ => {
                let _ = transport.call(v3::Call::CtxDestroy { context }.wire());
                let _ = transport.call(v3::Call::Close { epoch }.wire());
                return Err(String::from("PD53 v3 CTX_PAGE(STATUS) failed"));
            }
        };

        let layout = Layout::from_size_align(ring_v3::PAGE, ring_v3::PAGE)
            .map_err(|_| String::from("Invalid command page layout"))?;
        let cmd_ptr = unsafe { alloc_zeroed(layout) };
        if cmd_ptr.is_null() {
            let _ = transport.call(v3::Call::CtxDestroy { context }.wire());
            let _ = transport.call(v3::Call::Close { epoch }.wire());
            return Err(String::from("Command page allocation failed"));
        }
        let cmd_obj = match transport.pin_command_page(epoch, cmd_ptr) {
            Ok(obj) if obj != 0 => obj,
            _ => {
                unsafe { dealloc(cmd_ptr, layout); }
                let _ = transport.call(v3::Call::CtxDestroy { context }.wire());
                let _ = transport.call(v3::Call::Close { epoch }.wire());
                return Err(String::from("PD53 v3 MEM_PIN failed"));
            }
        };

        Ok(Self {
            transport,
            epoch,
            context,
            ring_va,
            status_va,
            cmd_ptr,
            cmd_obj,
            next_point: 1,
            bound_cmd: false,
        })
    }

    fn encode_pushbuf(&mut self, packet: &GpuDispatchPacket) -> u32 {
        let (kind_word, a, b, c) = match packet.kind {
            GpuDispatchKind::Draw { vertex_count, instance_count, .. } => (1u32, vertex_count, instance_count, 0u32),
            GpuDispatchKind::DrawIndexed { index_count, instance_count, .. } => (2u32, index_count, instance_count, 0u32),
            GpuDispatchKind::Compute { workgroups_x, workgroups_y, workgroups_z } => (3u32, workgroups_x, workgroups_y, workgroups_z),
        };
        let words: [u32; 12] = [
            NVK_PUSHBUF_MAGIC,
            kind_word,
            packet.pipeline_key as u32,
            (packet.pipeline_key >> 32) as u32,
            a,
            b,
            c,
            packet.viewport[0],
            packet.viewport[1],
            packet.viewport[2],
            packet.viewport[3],
            12 * 4,
        ];
        unsafe {
            let dst = self.cmd_ptr as *mut u32;
            for (i, w) in words.iter().enumerate() {
                core::ptr::write_volatile(dst.add(i), *w);
            }
        }
        (words.len() * 4) as u32
    }

    fn submit_and_wait(&mut self, packet: &GpuDispatchPacket) -> Result<(), String> {
        let (ring_ptr, status_ptr) = unsafe { self.transport.map_pages(self.ring_va, self.status_va) };
        let status = unsafe { &*status_ptr };
        let magic = unsafe { core::ptr::read_volatile(&status.magic) };
        let version = unsafe { core::ptr::read_volatile(&status.version) };
        if magic != ring_v3::MAGIC || version != ring_v3::VERSION {
            return Err(String::from("PD53 NVK status page magic/version mismatch"));
        }
        let lost = unsafe { core::ptr::read_volatile(&status.lost) };
        if lost != 0 {
            return Err(format!("PD53 NVK DeviceLost (code={})", lost));
        }

        let cmd_bytes = self.encode_pushbuf(packet);
        let head = unsafe { core::ptr::read_volatile(&status.head) };
        let mut tail = unsafe { core::ptr::read_volatile(&(*ring_ptr).tail) };
        let need_slots = if self.bound_cmd { 2u32 } else { 3u32 };
        if tail.wrapping_sub(head).saturating_add(need_slots) >= ring_v3::RECORDS as u32 {
            return Err(String::from("PD53 NVK ring NotReady (full)"));
        }

        let write_rec = |ring: *mut ring_v3::Ring, slot_tail: u32, rec: ring_v3::Record| unsafe {
            let idx = (slot_tail as usize) % ring_v3::RECORDS;
            core::ptr::write_volatile(&mut (*ring).records[idx], rec);
        };

        if !self.bound_cmd {
            write_rec(
                ring_ptr,
                tail,
                ring_v3::Record {
                    op: ring_v3::OP_BIND,
                    flags: 0,
                    w: [CMD_GPU_VA, self.cmd_obj, 0, ring_v3::PAGE as u64, 0, 0, 0],
                },
            );
            tail = tail.wrapping_add(1);
            self.bound_cmd = true;
        }

        write_rec(
            ring_ptr,
            tail,
            ring_v3::Record {
                op: ring_v3::OP_EXEC,
                flags: 0,
                w: [CMD_GPU_VA, u64::from(cmd_bytes), 0, 0, 0, 0, 0],
            },
        );
        tail = tail.wrapping_add(1);

        let point = self.next_point;
        self.next_point = self.next_point.wrapping_add(1).max(1);
        write_rec(
            ring_ptr,
            tail,
            ring_v3::Record {
                op: ring_v3::OP_SEAL,
                flags: 0,
                w: [point, 0, 0, 0, 0, 0, 0],
            },
        );
        tail = tail.wrapping_add(1);

        fence(Ordering::Release);
        unsafe { core::ptr::write_volatile(&mut (*ring_ptr).tail, tail); }
        fence(Ordering::SeqCst);

        let awake = unsafe { core::ptr::read_volatile(&status.awake) };
        if awake == 0 {
            self.transport
                .call(v3::Call::Kick { context: self.context }.wire())
                .map_err(|e| format!("PD53 v3 KICK failed: 0x{:x}", e))?;
        }

        for _ in 0..8 {
            match self.transport.call(v3::Call::WaitPoint { context: self.context, point }.wire()) {
                Ok(v3::WAIT_DONE) => {
                    let completed = unsafe { core::ptr::read_volatile(&status.completed) };
                    let post_lost = unsafe { core::ptr::read_volatile(&status.lost) };
                    if post_lost != 0 {
                        return Err(format!("PD53 NVK DeviceLost after fence (code={})", post_lost));
                    }
                    if completed >= point {
                        return Ok(());
                    }
                    return Err(String::from("PD53 NVK fence readback incomplete (NotReady)"));
                }
                Ok(v3::WAIT_AGAIN) => continue,
                Err(e) if e == v3::LOST => return Err(String::from("PD53 NVK DeviceLost")),
                Err(e) if e == v3::BUSY => return Err(String::from("PD53 NVK NotReady (busy)")),
                Err(e) => return Err(format!("PD53 v3 WAIT_POINT error: 0x{:x}", e)),
                Ok(other) => return Err(format!("PD53 v3 WAIT_POINT unexpected reply: {}", other)),
            }
        }
        Err(String::from("PD53 NVK fence wait timed out (NotReady)"))
    }
}

impl<T: NvkV3Transport> Drop for NvkV3Channel<T> {
    fn drop(&mut self) {
        if self.bound_cmd {
            let (ring_ptr, status_ptr) = unsafe { self.transport.map_pages(self.ring_va, self.status_va) };
            let tail = unsafe { core::ptr::read_volatile(&(*ring_ptr).tail) };
            let head = unsafe { core::ptr::read_volatile(&(*status_ptr).head) };
            if tail.wrapping_sub(head) < ring_v3::RECORDS as u32 {
                let idx = (tail as usize) % ring_v3::RECORDS;
                unsafe {
                    core::ptr::write_volatile(
                        &mut (*ring_ptr).records[idx],
                        ring_v3::Record {
                            op: ring_v3::OP_UNBIND,
                            flags: 0,
                            w: [CMD_GPU_VA, 0, 0, ring_v3::PAGE as u64, 0, 0, 0],
                        },
                    );
                    core::ptr::write_volatile(&mut (*ring_ptr).tail, tail.wrapping_add(1));
                }
            }
        }
        self.transport.unpin_command_page(self.epoch, self.cmd_obj);
        if let Ok(layout) = Layout::from_size_align(ring_v3::PAGE, ring_v3::PAGE) {
            unsafe { dealloc(self.cmd_ptr, layout); }
        }
        let _ = self.transport.call(v3::Call::CtxDestroy { context: self.context }.wire());
        let _ = self.transport.call(v3::Call::Close { epoch: self.epoch }.wire());
    }
}

/// Live SexOS PD53 (`sexgpu-nv`) NVK v3 driver bridge used by `Document.gpu_driver_factory`.
#[derive(Debug)]
struct Pd53NvkBridge<T: NvkV3Transport = Pd53SyscallTransport> {
    info: GpuDeviceInfo,
    channel: Option<NvkV3Channel<T>>,
    unavailable: bool,
}

impl Pd53NvkBridge<Pd53SyscallTransport> {
    fn new(info: GpuDeviceInfo) -> Self {
        let channel = NvkV3Channel::open(Pd53SyscallTransport).ok();
        let unavailable = channel.is_none();
        Self { info, channel, unavailable }
    }
}

impl<T: NvkV3Transport> GpuDriverBridge for Pd53NvkBridge<T> {
    fn device_info(&self) -> GpuDeviceInfo {
        self.info.clone()
    }

    fn upload_graphics_shaders(&mut self, pair: &GpuShaderPair) -> Result<(), String> {
        if pair.vs_spirv.first().copied() != Some(0x0723_0203)
            || pair.fs_spirv.first().copied() != Some(0x0723_0203)
        {
            return Err(String::from("Invalid SPIR-V magic word"));
        }
        Ok(())
    }

    fn upload_compute_shader(&mut self, shader: &GpuComputeShader) -> Result<(), String> {
        if shader.cs_spirv.first().copied() != Some(0x0723_0203) {
            return Err(String::from("Invalid SPIR-V compute magic word"));
        }
        Ok(())
    }

    fn submit_packet(&mut self, packet: &GpuDispatchPacket) -> Result<(), String> {
        if self.unavailable {
            return Err(String::from("PD53 NVK v3 channel unavailable; CPU fallback active"));
        }
        let Some(chan) = self.channel.as_mut() else {
            self.unavailable = true;
            return Err(String::from("PD53 NVK v3 channel closed (DeviceLost); CPU fallback active"));
        };
        match chan.submit_and_wait(packet) {
            Ok(()) => Ok(()),
            Err(why) => {
                if why.contains("DeviceLost") {
                    self.channel = None;
                    self.unavailable = true;
                }
                Err(why)
            }
        }
    }
}

/// Probing factory wired into `sex_js::Document.gpu_driver_factory`.
/// Returns `Some((driver, device_info))` when PD53 NVK hardware is active, or `None` for software fallback.
pub(super) fn create_nvk_driver_bridge(
) -> Option<(alloc::boxed::Box<dyn GpuDriverBridge>, GpuDeviceInfo)> {
    let telemetry = probe_nvidia_hardware();
    let info = telemetry.to_device_info()?;
    Some((
        alloc::boxed::Box::new(Pd53NvkBridge::new(info.clone())),
        info,
    ))
}

impl super::Browser {
    /// `about:gpu`: interactive SPIR-V 1.3, `NvkPipelineCache`, `Canvas3dStats`,
    /// and live NVIDIA RTX / Mesa NVK hardware telemetry report.
    pub(super) fn gpu_page(&mut self, url: &str) -> String {
        self.gpu_diag.render_page(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn about_gpu_page_renders_spirv_and_telemetry() {
        let mut diag = GpuDiagnostics::new();
        let html = diag.render_page("about:gpu?probe=1");
        assert!(html.contains("about:gpu"));
        assert!(html.contains("SPIR-V 1.3"));
        assert!(html.contains("0x07230203"));
        assert!(html.contains("NvkPipelineCache"));
        assert!(html.contains("spirv_compiled_shaders"));
        assert!(html.contains("spirv_cache_hits"));
        assert!(html.contains("Software CPU Fallback"));
    }

    #[derive(Debug)]
    struct MockV3Transport {
        ring: alloc::boxed::Box<ring_v3::Ring>,
        status: alloc::boxed::Box<ring_v3::Status>,
        kicks: usize,
        fail_busy: bool,
        simulate_lost: bool,
    }

    impl MockV3Transport {
        fn new() -> Self {
            let ring = alloc::boxed::Box::new(unsafe { core::mem::zeroed::<ring_v3::Ring>() });
            let mut status = alloc::boxed::Box::new(unsafe { core::mem::zeroed::<ring_v3::Status>() });
            status.magic = ring_v3::MAGIC;
            status.version = ring_v3::VERSION;
            status.epoch = 42;
            status.context = 99;
            Self { ring, status, kicks: 0, fail_busy: false, simulate_lost: false }
        }
    }

    impl NvkV3Transport for MockV3Transport {
        fn call(&mut self, wire: v3::Wire) -> Result<u64, u64> {
            match v3::Call::decode(wire)? {
                v3::Call::Open => Ok(42),
                v3::Call::CtxCreate { .. } => Ok(99),
                v3::Call::CtxPage { which: v3::PAGE_RING, .. } => Ok(&mut *self.ring as *mut _ as u64),
                v3::Call::CtxPage { which: v3::PAGE_STATUS, .. } => Ok(&*self.status as *const _ as u64),
                v3::Call::Kick { .. } => { self.kicks += 1; Ok(0) }
                v3::Call::WaitPoint { point, .. } => {
                    if self.simulate_lost { self.status.lost = ring_v3::LOST_FAULT; return Err(v3::LOST); }
                    if self.fail_busy { return Err(v3::BUSY); }
                    self.status.head = self.ring.tail;
                    self.status.completed = point;
                    Ok(v3::WAIT_DONE)
                }
                v3::Call::CtxDestroy { .. } | v3::Call::Close { .. } => Ok(0),
                v3::Call::MemPin { .. } | v3::Call::MemUnpin { .. } | v3::Call::Timestamp { .. } => Ok(777),
            }
        }
        fn pin_command_page(&mut self, _epoch: u64, _ptr: *mut u8) -> Result<u64, u64> { Ok(777) }
        fn unpin_command_page(&mut self, _epoch: u64, _object: u64) {}
        unsafe fn map_pages(&mut self, ring_va: u64, status_va: u64) -> (*mut ring_v3::Ring, *const ring_v3::Status) {
            (ring_va as *mut ring_v3::Ring, status_va as *const ring_v3::Status)
        }
    }

    #[test]
    fn nvk_v3_bridge_submits_exec_seal_fence_and_handles_not_ready_or_lost() {
        let info = GpuHardwareTelemetry::mesa_nvk_live(
            NvkHardwareIdentity::decode_nvk_identity_word(0x0001_10de_2684_0010).unwrap(),
            Some(42),
            v3::VERSION as u32,
            v3::ENGINES as u32,
        ).to_device_info().unwrap();
        let chan = NvkV3Channel::open(MockV3Transport::new()).unwrap();
        let mut bridge = Pd53NvkBridge { info, channel: Some(chan), unavailable: false };
        let pkt = GpuDispatchPacket::draw(0x1234_5678_9abc_def0, 6, 1, [0, 0, 800, 600]);
        assert_eq!(bridge.submit_packet(&pkt), Ok(()));
        {
            let ch = bridge.channel.as_ref().unwrap();
            assert_eq!(ch.transport.kicks, 1);
            assert_eq!(ch.ring.records[0].op, ring_v3::OP_BIND);
            assert_eq!(ch.ring.records[1].op, ring_v3::OP_EXEC);
            assert_eq!(ch.ring.records[2].op, ring_v3::OP_SEAL);
            assert_eq!(ch.status.completed, 1);
        }
        bridge.channel.as_mut().unwrap().transport.fail_busy = true;
        assert!(bridge.submit_packet(&pkt).is_err());
        assert!(!bridge.unavailable);
        bridge.channel.as_mut().unwrap().transport.fail_busy = false;
        bridge.channel.as_mut().unwrap().transport.simulate_lost = true;
        assert!(bridge.submit_packet(&pkt).is_err());
        assert!(bridge.unavailable);
    }
}
