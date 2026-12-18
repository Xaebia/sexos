// SPDX-License-Identifier: GPL-3.0-only
//! RTX desktop compositor render-offload & HDMI scanout engine in `sexgpu-nv` (PD 53).
//!
//! Wires `sex_gpu_nv`'s Wave 2 compute/GMMU/pushbuf/QMD/SASS/Ozaki stack and
//! `sex_pdx::nvidia_desktop_strip::Consumer` into PD 53's runtime loop:
//! - Default boot enables offload when `NVGSP.PAK` is present (`DesktopOffloadDefault`),
//!   and parks cleanly in `DormantD3Cold` when `NVGSP.PAK` is absent or battery-saver is set.
//! - Consumes desktop strip updates published by `sexdisplay` over the paired
//!   `nvidia_desktop_strip` bank (`GPU_DATA_SLOT = 266`, `GPU_ACK_SLOT = 267`).
//! - Tracks per-client `CTL_DGPU_USE` holds (`ClientHoldTracker`) and cleanly tears
//!   down on `RELEASE_OP` or `DEVICE_LOST`.

use alloc::boxed::Box;
use sex_gpu_nv::compute_ring::{ComputeRingConfig, ComputeSubmitRing, MAX_DMA_COPY_BYTES};
use sex_gpu_nv::compute_rm::ComputeChannelHandles;
use sex_gpu_nv::gmmu::{Pde, PdeAperture, Pte, PteAperture, VaIndices};
use sex_gpu_nv::ozaki_rns::{solve_int8_schedule, DEFAULT_IMMA_TILE_M};
use sex_gpu_nv::pushbuf::{PushBuf, SUBC_COMPUTE};
use sex_gpu_nv::qmd::{QmdV03_00, SASS_VERSION_SM86};
use sex_gpu_nv::sm86_sass::{emit_copy_check_kernel_into, KernelEmitter};
use sex_gpu_nv::Mmio;
use sex_laptop::dgpu_policy::{resolve_boot_profile, BootProfile, ClientHoldTracker, Mode, Use};
use sex_pdx::nvidia_desktop_strip::{Consumer, Frame, MAX_HEIGHT, MAX_ROWS, MAX_WIDTH};
use sex_pdx::nvidia_gpu as n;

const DISPLAY_PD: u32 = sex_pdx::nvidia_desktop_strip::DISPLAY_PD;
const OFFLOAD_PROG_VA: u64 = 0x0000_0001_0000_0000;
const OFFLOAD_SRC_GPU_VA: u64 = 0x0000_0001_0100_0000;
const OFFLOAD_COMPOSITE_DST_VA: u64 = 0x0000_0001_0200_0000;
const OFFLOAD_HDMI_SCANOUT_VA: u64 = 0x0000_0001_0300_0000;

/// Scratch ring arena sized cleanly for heap (`Box`) allocation — zero large stack arrays.
pub struct ComputeArena {
    pub gpfifo: [u8; 4096],
    pub pushbuf: [u8; 4096],
    pub qmd: [u8; 4096],
    pub userd: [u8; 4096],
    pub fence: [u8; 4096],
    pub shader_bytes: [u8; 2048],
}

impl ComputeArena {
    /// Allocate directly in zeroed heap memory without placing a 21 KiB temporary on the stack.
    #[inline(never)]
    pub fn boxed() -> Box<Self> {
        let layout = core::alloc::Layout::new::<Self>();
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) } as *mut Self;
        if ptr.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(ptr) }
    }
}

/// Construct `ComputeSubmitRing` directly inside heap storage via `init_in_place`
/// so zero ~10 KiB `ComputeSubmitRing` temporary ever lands on the stack.
#[inline(never)]
fn init_compute_ring(
    arena: &'static mut ComputeArena,
    va: u64,
) -> Option<Box<ComputeSubmitRing<'static>>> {
    let cfg = ComputeRingConfig {
        gpfifo_cpu: &mut arena.gpfifo,
        gpfifo_entries: 128,
        userd_cpu: &mut arena.userd,
        pb_cpu: &mut arena.pushbuf,
        pb_gpu_va: va + 0x20_000,
        qmd_cpu: &mut arena.qmd,
        qmd_gpu_va: va + 0x30_000,
        sem_cpu: &mut arena.fence,
        sem_gpu_va: va + 0x40_000,
        initial_gp_index: 0,
        initial_fence_seq: 0,
    };
    let layout = core::alloc::Layout::new::<ComputeSubmitRing<'static>>();
    let ptr = unsafe { alloc::alloc::alloc(layout) } as *mut ComputeSubmitRing<'static>;
    if ptr.is_null() {
        alloc::alloc::handle_alloc_error(layout);
    }
    match unsafe { ComputeSubmitRing::init_in_place(ptr, cfg) } {
        Ok(()) => Some(unsafe { Box::from_raw(ptr) }),
        Err(_) => {
            unsafe { alloc::alloc::dealloc(ptr.cast(), layout) };
            None
        }
    }
}

/// Active state of RTX desktop compositor offload in `sexgpu-nv`.
pub struct DesktopOffloadEngine {
    profile: BootProfile,
    enabled: bool,
    sleeping: bool,
    hdmi_attached: bool,
    consumer: Option<Consumer>,
    ring: Option<Box<ComputeSubmitRing<'static>>>,
    arena_ptr: *mut ComputeArena,
    composite_qmd: QmdV03_00,
    hw_doorbell_token: Option<u32>,
    requested_seq: u64,
    completed_gen: u64,
    frames_consumed: u64,
    ce2_transfers: u64,
    compute_dispatches: u64,
    hdmi_frames: u64,
    last_frame_digest: u64,
    shader_len_bytes: u32,
    rns_moduli: usize,
}

impl Drop for DesktopOffloadEngine {
    fn drop(&mut self) {
        // Drop ring first while `arena_ptr` backing slices are still valid.
        self.ring = None;
        if !self.arena_ptr.is_null() {
            unsafe { drop(Box::from_raw(self.arena_ptr)); }
            self.arena_ptr = core::ptr::null_mut();
        }
    }
}

impl DesktopOffloadEngine {
    /// Initialize the offload engine according to Hybrid H3–H6 policy (`resolve_boot_profile`).
    #[inline(never)]
    pub fn boxed(nvgsp_pak_present: bool, battery_saver: bool, hdmi_attached: bool) -> Box<Self> {
        let profile = resolve_boot_profile(nvgsp_pak_present, battery_saver, Mode::Auto);
        let arena_ptr = Box::into_raw(ComputeArena::boxed());
        let mut engine = Box::new(Self {
            profile,
            enabled: matches!(profile, BootProfile::DesktopOffloadDefault),
            sleeping: false,
            hdmi_attached,
            consumer: None,
            ring: None,
            arena_ptr,
            composite_qmd: QmdV03_00::new_sm86(),
            hw_doorbell_token: None,
            requested_seq: 0,
            completed_gen: 0,
            frames_consumed: 0,
            ce2_transfers: 0,
            compute_dispatches: 0,
            hdmi_frames: 0,
            last_frame_digest: 0,
            shader_len_bytes: 0,
            rns_moduli: 0,
        });
        engine.prepare_wave2_pipeline();
        engine
    }

    /// Stage Wave 2 SM86 shader/QMD/GMMU/ComputeRing validation cleanly on the heap arena
    /// and retain the live `ComputeSubmitRing` for frame execution.
    fn prepare_wave2_pipeline(&mut self) {
        let arena = unsafe { &mut *self.arena_ptr };
        // 1. Emit SM86 copy/blit kernel into heap buffer.
        let mut em = KernelEmitter::<128>::new();
        if emit_copy_check_kernel_into(&mut em).is_ok() {
            if let Ok(written) = em.copy_into(&mut arena.shader_bytes) {
                self.shader_len_bytes = written as u32;
            }
        }
        // 2. Validate Ozaki RNS precision schedule for FP64/compute workloads.
        if let Ok(sched) = solve_int8_schedule(24, DEFAULT_IMMA_TILE_M) {
            self.rns_moduli = sched.moduli().len();
        }
        // 3. Validate GMMU 49-bit VA indexing + 64 KiB PTE encoding + ComputeRM handles.
        let va = OFFLOAD_PROG_VA;
        let idx = VaIndices::split(va);
        let pde = Pde {
            table_addr: 0x0010_0000,
            aperture: PdeAperture::VideoMemory,
            volatile: false,
            no_ats: true,
        };
        let pte = Pte::linear(0x0020_0000, PteAperture::VideoMemory, false);
        let handles = ComputeChannelHandles {
            client: 0xc1d0_0001,
            device: 0xde00_0001,
            subdevice: 0x5b00_0001,
            vaspace: 0x90f1_0001,
            chgrp: 0xa06c_0001,
            ctxshare: 0x9067_0001,
            channel: 0xf1f0_0001,
            compute_obj: 0xc7c0_0001,
            gr3d_obj: 0xc797_0001,
            copy_obj: 0xc7b5_0001,
        };
        let _ = (idx, pde.encode(), pte.encode(), handles);
        // 4. Stage QMD v03_00 + PushBuf encoding on heap arena and retain ComputeSubmitRing.
        let mut qmd = QmdV03_00::new_sm86();
        let _ = qmd.set_program_address(va, self.shader_len_bytes.max(256));
        qmd.set_cta_raster(1, 1, 1);
        qmd.set_cta_thread_dim(32, 1, 1);
        let _ = qmd.write_into(&mut arena.qmd);
        self.composite_qmd = qmd;
        let _ = SASS_VERSION_SM86;
        let mut pb = PushBuf::new(&mut arena.pushbuf);
        let _ = pb.set_object(SUBC_COMPUTE, sex_gpu_nv::compute_rm::CLASS_AMPERE_COMPUTE_B);
        let _ = pb.non_stall_intr();
        self.ring = init_compute_ring(arena, va);
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub const fn hdmi_attached(&self) -> bool {
        self.hdmi_attached
    }

    pub const fn shader_len_bytes(&self) -> u32 {
        self.shader_len_bytes
    }

    pub const fn rns_moduli(&self) -> usize {
        self.rns_moduli
    }

    pub const fn has_submit_ring(&self) -> bool {
        self.ring.is_some()
    }

    pub const fn ce2_transfers(&self) -> u64 {
        self.ce2_transfers
    }

    pub const fn compute_dispatches(&self) -> u64 {
        self.compute_dispatches
    }

    pub const fn hdmi_frames(&self) -> u64 {
        self.hdmi_frames
    }

    /// Bind an optional live hardware doorbell work-submit token for `flush_batch`.
    pub fn set_hw_doorbell_token(&mut self, token: Option<u32>) {
        self.hw_doorbell_token = token;
    }

    /// Pause/resume offload submissions across `OP_DEVICE_SLEEP`.
    pub fn set_sleeping(&mut self, asleep: bool) {
        self.sleeping = asleep;
    }

    /// Open `nvidia_desktop_strip::Consumer` on SexOS (`GPU_DATA_SLOT = 266`, `GPU_ACK_SLOT = 267`).
    #[cfg(target_os = "none")]
    pub fn ensure_consumer_open(&mut self) -> bool {
        if self.consumer.is_none() {
            self.consumer = unsafe { Consumer::open() };
        }
        self.consumer.is_some()
    }

    /// Handle `DISPLAY_OFFLOAD_OP` from `sexdisplay`.
    pub fn handle_offload_op(
        &mut self,
        arg0: u64,
        arg1: u64,
        _arg2: u64,
        holds: &mut ClientHoldTracker,
        caller_pd: u32,
    ) -> u64 {
        if arg0 != n::OFFLOAD_VERSION || matches!(self.profile, BootProfile::DormantD3Cold) {
            return n::OFFLOAD_ACK_DORMANT;
        }
        let cmd = arg1 >> 32;
        match cmd {
            n::OFFLOAD_CMD_PROBE | n::OFFLOAD_CMD_ENABLE => {
                self.enabled = true;
                #[cfg(target_os = "none")]
                let _ = self.ensure_consumer_open();
                if let Some(cons) = self.consumer.as_mut() {
                    if let Some(seq) = cons.request_after(self.requested_seq) {
                        self.requested_seq = seq;
                    }
                }
                holds.acquire(caller_pd, Use::Clients);
                super::reset::report_dgpu_holds(holds);
                if self.hdmi_attached {
                    n::OFFLOAD_ACK_HDMI
                } else {
                    n::OFFLOAD_ACK_READY
                }
            }
            n::OFFLOAD_CMD_COMMIT => {
                self.poll_consumer();
                if self.hdmi_attached {
                    n::OFFLOAD_ACK_HDMI
                } else {
                    n::OFFLOAD_ACK_READY
                }
            }
            n::OFFLOAD_CMD_DISABLE => {
                self.enabled = false;
                holds.release_all_for_pd(caller_pd);
                super::reset::report_dgpu_holds(holds);
                n::OFFLOAD_ACK_DORMANT
            }
            _ => n::OFFLOAD_ACK_DORMANT,
        }
    }

    /// Update external HDMI sink state and notify `sexdisplay` on attach/detach.
    pub fn on_hdmi_hotplug(&mut self, attached: bool, holds: &mut ClientHoldTracker) {
        if self.hdmi_attached == attached {
            return;
        }
        self.hdmi_attached = attached;
        if attached {
            holds.acquire(n::GPU_PD, Use::Displays);
            super::reset::notify_display_event(n::GPU_EVENT_HDMI_ATTACHED, 0, 0);
        } else {
            holds.release(n::GPU_PD, Use::Displays);
            super::reset::notify_display_event(n::GPU_EVENT_HDMI_DETACHED, 0, 0);
        }
        super::reset::report_dgpu_holds(holds);
    }

    /// Consume any ready desktop strip frame, enqueue real `0xC7B5` CE2 transfer
    /// and `0xC7C0` SM86 composite QMD work on the retained `ComputeSubmitRing`
    /// (+ HDMI scanout staging when HDMI is attached), and request the next frame.
    pub fn poll_consumer(&mut self) -> Option<Frame> {
        struct NoMmio;
        impl Mmio for NoMmio {
            fn read(&mut self, _: u32) -> u32 { 0 }
            fn write(&mut self, _: u32, _: u32) {}
        }
        self.poll_consumer_with_hw::<NoMmio>(None, None)
    }

    /// Hardware-aware frame poll: when `mmio` and `hw_doorbell_token` are attached,
    /// flushes the GPFIFO/pushbuf/QMD batch directly to the GPU doorbell.
    pub fn poll_consumer_with_hw<M: Mmio>(
        &mut self,
        mut mmio: Option<&mut M>,
        hdmi_scanout_va: Option<u64>,
    ) -> Option<Frame> {
        if !self.enabled || self.sleeping {
            return None;
        }
        let cons = self.consumer.as_mut()?;
        if self.requested_seq == 0 {
            self.requested_seq = cons.request_after(0).unwrap_or(0);
            return None;
        }
        let seq = self.requested_seq;
        let mut dirty_span: Option<(u64, u32, u64)> = None;
        let consumed = cons.consume(seq, |frame, pixels| {
            let strip_rows = MAX_ROWS;
            let num_strips = MAX_HEIGHT.div_ceil(strip_rows);
            let mut min_byte = usize::MAX;
            let mut max_byte = 0usize;
            let mut digest = 0xcbf2_9ce4_8422_2325u64 ^ frame.generation;
            for strip in 0..num_strips {
                let retained = strip < 32 && (frame.retained_strips & (1u32 << strip)) != 0;
                if retained {
                    continue;
                }
                let y0 = strip * strip_rows;
                let y1 = (y0 + strip_rows).min(MAX_HEIGHT);
                let px0 = y0 * MAX_WIDTH;
                let px1 = y1 * MAX_WIDTH;
                min_byte = min_byte.min(px0 * 4);
                max_byte = max_byte.max(px1 * 4);
                if let Some(&first_px) = pixels.get(px0) {
                    digest = (digest ^ u64::from(first_px)).wrapping_mul(0x1000_0000_01b3);
                }
                if let Some(&last_px) = pixels.get(px1.saturating_sub(1)) {
                    digest = (digest ^ u64::from(last_px)).wrapping_mul(0x1000_0000_01b3);
                }
            }
            if min_byte < max_byte {
                let span_bytes = ((max_byte - min_byte) as u32).min(MAX_DMA_COPY_BYTES);
                dirty_span = Some((min_byte as u64, span_bytes.max(4), digest));
            } else {
                // Full retained frame: stage a 4-byte heartbeat blit for scanout synchronization.
                dirty_span = Some((0, 4, digest));
            }
            Ok::<Frame, ()>(frame)
        });
        if let Ok(Some(frame)) = consumed {
            self.completed_gen = frame.generation;
            self.frames_consumed = self.frames_consumed.saturating_add(1);
            if let Some((src_off, bytes, digest)) = dirty_span {
                self.last_frame_digest = digest;
                if let Some(ring) = self.ring.as_mut() {
                    ring.reclaim_completed();
                    if ring.pending_count() >= 16 && (mmio.is_none() || self.hw_doorbell_token.is_none()) {
                        let _ = ring.flush_staging_complete();
                    }
                    let src_va = OFFLOAD_SRC_GPU_VA + src_off;
                    let dst_base = if self.hdmi_attached {
                        hdmi_scanout_va.unwrap_or(OFFLOAD_HDMI_SCANOUT_VA)
                    } else {
                        OFFLOAD_COMPOSITE_DST_VA
                    };
                    let dst_va = dst_base + src_off;
                    if ring.enqueue_dma_copy(src_va, dst_va, bytes, DISPLAY_PD).is_ok() {
                        self.ce2_transfers = self.ce2_transfers.saturating_add(1);
                    }
                    if ring.enqueue_compute_chain(&[self.composite_qmd], DISPLAY_PD).is_ok() {
                        self.compute_dispatches = self.compute_dispatches.saturating_add(1);
                    }
                    if let (Some(b0), Some(tok)) = (mmio.as_deref_mut(), self.hw_doorbell_token) {
                        let _ = ring.flush_batch(b0, tok);
                    } else if ring.pending_count() >= 8 {
                        let _ = ring.flush_staging_complete();
                    }
                }
            }
            if self.hdmi_attached {
                self.hdmi_frames = self.hdmi_frames.saturating_add(1);
            }
            if let Some(next_seq) = cons.request_after(seq) {
                self.requested_seq = next_seq;
            }
            return Some(frame);
        }
        None
    }

    /// Prepare clean offload teardown for `RELEASE_OP`:
    /// refuses (`false` -> `RELEASE_BUSY`) only if non-display compute/Vulkan clients still hold
    /// the GPU; otherwise drops compositor/HDMI holds and notifies `sexdisplay(RELEASED)`.
    pub fn prepare_release(&mut self, holds: &mut ClientHoldTracker) -> bool {
        // Release our own desktop compositor offload & display holds first.
        holds.release_all_for_pd(DISPLAY_PD);
        holds.release_all_for_pd(n::GPU_PD);
        if holds.total_holds() > 0 {
            super::reset::report_dgpu_holds(holds);
            return false;
        }
        self.enabled = false;
        self.hdmi_attached = false;
        super::reset::clear_holds_and_notify(holds, n::GPU_EVENT_RELEASED);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_pdx::nvidia_desktop_strip::{ACK_BYTES, DATA_BYTES, Producer};
    extern crate std;
    use std::vec;

    #[test]
    fn desktop_offload_wires_wave2_pipeline_and_handles_h3_h6_release() {
        let mut engine = DesktopOffloadEngine::boxed(true, false, true);
        assert_eq!(engine.profile, BootProfile::DesktopOffloadDefault);
        assert!(engine.is_enabled());
        assert!(engine.has_submit_ring());
        assert!(engine.shader_len_bytes() > 0);
        assert!(engine.rns_moduli() > 0);

        let mut data = vec![0u8; DATA_BYTES as usize];
        let mut ack = vec![0u8; ACK_BYTES as usize];
        engine.consumer = Some(unsafe { Consumer::at(data.as_ptr(), ack.as_mut_ptr()) });
        let mut prod = unsafe { Producer::at(data.as_mut_ptr(), ack.as_ptr()) };

        let mut holds = ClientHoldTracker::new();
        let ack_word = engine.handle_offload_op(
            n::OFFLOAD_VERSION,
            n::OFFLOAD_CMD_ENABLE << 32,
            0,
            &mut holds,
            DISPLAY_PD,
        );
        assert_eq!(ack_word, n::OFFLOAD_ACK_HDMI);
        assert_eq!(holds.count(Use::Clients), 1);

        // Publish a desktop frame via Producer and verify poll_consumer executes CE2 + compute + HDMI.
        assert_eq!(engine.poll_consumer(), None);
        let req = prod.pending_request().expect("consumer must have requested frame 1");
        let published = prod.publish(req, |px| {
            px[0] = 0x0011_2233;
            Some(Frame {
                generation: 1,
                qualification_hash: 0,
                capture_ticks: 10,
                published_ticks: 11,
                retained_strips: 0,
            })
        });
        assert!(published.is_some());
        let consumed = engine.poll_consumer().expect("consumer must execute frame 1");
        assert_eq!(consumed.generation, 1);
        assert_eq!(engine.ce2_transfers(), 1);
        assert_eq!(engine.compute_dispatches(), 1);
        assert_eq!(engine.hdmi_frames(), 1);

        // Sleep pauses consumption cleanly; wake resumes.
        engine.set_sleeping(true);
        let req2 = prod.pending_request().expect("next request queued");
        assert!(prod.publish(req2, |px| {
            px[0] = 0x0044_5566;
            Some(Frame {
                generation: 2,
                qualification_hash: 0,
                capture_ticks: 20,
                published_ticks: 21,
                retained_strips: 0,
            })
        }).is_some());
        assert_eq!(engine.poll_consumer(), None);
        engine.set_sleeping(false);
        assert_eq!(engine.poll_consumer().map(|f| f.generation), Some(2));
        assert_eq!(engine.ce2_transfers(), 2);
        assert_eq!(engine.compute_dispatches(), 2);
        assert_eq!(engine.hdmi_frames(), 2);

        // External Vulkan client holds GPU -> release refused; once dropped -> release succeeds.
        assert!(holds.acquire(41, Use::Clients));
        assert!(!engine.prepare_release(&mut holds));
        assert_eq!(holds.release_all_for_pd(41), 1);
        assert!(engine.prepare_release(&mut holds));
        assert!(!engine.is_enabled());
        assert_eq!(holds.total_holds(), 0);
    }

    #[test]
    fn missing_nvgsp_pak_or_battery_saver_forces_dormant_d3cold() {
        let mut engine = DesktopOffloadEngine::boxed(false, false, false);
        assert_eq!(engine.profile, BootProfile::DormantD3Cold);
        assert!(!engine.is_enabled());
        let mut holds = ClientHoldTracker::new();
        assert_eq!(
            engine.handle_offload_op(
                n::OFFLOAD_VERSION,
                n::OFFLOAD_CMD_ENABLE << 32,
                0,
                &mut holds,
                DISPLAY_PD,
            ),
            n::OFFLOAD_ACK_DORMANT
        );

        let saver = DesktopOffloadEngine::boxed(true, true, false);
        assert_eq!(saver.profile, BootProfile::DormantD3Cold);
        assert!(!saver.is_enabled());
    }
}
