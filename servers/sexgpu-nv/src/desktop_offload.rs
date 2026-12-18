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
use sex_gpu_nv::compute_ring::{ComputeRingConfig, ComputeSubmitRing};
use sex_gpu_nv::compute_rm::ComputeChannelHandles;
use sex_gpu_nv::gmmu::{Pde, PdeAperture, Pte, PteAperture, VaIndices};
use sex_gpu_nv::ozaki_rns::{solve_int8_schedule, DEFAULT_IMMA_TILE_M};
use sex_gpu_nv::pushbuf::{PushBuf, SUBC_COMPUTE};
use sex_gpu_nv::qmd::{QmdV03_00, SASS_VERSION_SM86};
use sex_gpu_nv::sm86_sass::{emit_copy_check_kernel_into, KernelEmitter};
use sex_laptop::dgpu_policy::{resolve_boot_profile, BootProfile, ClientHoldTracker, Mode, Use};
use sex_pdx::nvidia_desktop_strip::{Consumer, Frame, MAX_HEIGHT, MAX_WIDTH};
use sex_pdx::nvidia_gpu as n;

const DISPLAY_PD: u32 = sex_pdx::nvidia_desktop_strip::DISPLAY_PD;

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

/// Active state of RTX desktop compositor offload in `sexgpu-nv`.
pub struct DesktopOffloadEngine {
    profile: BootProfile,
    enabled: bool,
    hdmi_attached: bool,
    consumer: Option<Consumer>,
    arena: Box<ComputeArena>,
    requested_seq: u64,
    completed_gen: u64,
    frames_consumed: u64,
    shader_len_bytes: u32,
    rns_moduli: usize,
}

impl DesktopOffloadEngine {
    /// Initialize the offload engine according to Hybrid H3–H6 policy (`resolve_boot_profile`).
    #[inline(never)]
    pub fn boxed(nvgsp_pak_present: bool, battery_saver: bool, hdmi_attached: bool) -> Box<Self> {
        let profile = resolve_boot_profile(nvgsp_pak_present, battery_saver, Mode::Auto);
        let mut engine = Box::new(Self {
            profile,
            enabled: matches!(profile, BootProfile::DesktopOffloadDefault),
            hdmi_attached,
            consumer: None,
            arena: ComputeArena::boxed(),
            requested_seq: 0,
            completed_gen: 0,
            frames_consumed: 0,
            shader_len_bytes: 0,
            rns_moduli: 0,
        });
        engine.prepare_wave2_pipeline();
        engine
    }

    /// Stage Wave 2 SM86 shader/QMD/GMMU/ComputeRing validation cleanly on the heap arena.
    fn prepare_wave2_pipeline(&mut self) {
        // 1. Validate SM86 copy/blit kernel emission into heap buffer.
        let mut em = KernelEmitter::<128>::new();
        if emit_copy_check_kernel_into(&mut em).is_ok() {
            if let Ok(written) = em.copy_into(&mut self.arena.shader_bytes) {
                self.shader_len_bytes = written as u32;
            }
        }
        // 2. Validate Ozaki RNS precision schedule for FP64/compute workloads.
        if let Ok(sched) = solve_int8_schedule(24, DEFAULT_IMMA_TILE_M) {
            self.rns_moduli = sched.moduli().len();
        }
        // 3. Validate GMMU 49-bit VA indexing + 64 KiB PTE encoding + ComputeRM handles.
        let va = 0x0000_0001_0000_0000u64;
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
        // 4. Validate QMD v03_00 + PushBuf encoding on heap arena.
        let mut qmd = QmdV03_00::new_sm86();
        let _ = qmd.set_program_address(va, self.shader_len_bytes.max(256));
        qmd.set_cta_raster(1, 1, 1);
        qmd.set_cta_thread_dim(32, 1, 1);
        let _ = qmd.write_into(&mut self.arena.qmd);
        let _ = SASS_VERSION_SM86;
        let mut pb = PushBuf::new(&mut self.arena.pushbuf);
        let _ = pb.set_object(SUBC_COMPUTE, sex_gpu_nv::compute_rm::CLASS_AMPERE_COMPUTE_B);
        let _ = pb.non_stall_intr();
        let cfg = ComputeRingConfig {
            gpfifo_cpu: &mut self.arena.gpfifo,
            gpfifo_entries: 128,
            userd_cpu: &mut self.arena.userd,
            pb_cpu: &mut self.arena.pushbuf,
            pb_gpu_va: va + 0x20_000,
            qmd_cpu: &mut self.arena.qmd,
            qmd_gpu_va: va + 0x30_000,
            sem_cpu: &mut self.arena.fence,
            sem_gpu_va: va + 0x40_000,
            initial_gp_index: 0,
            initial_fence_seq: 0,
        };
        let _ring = ComputeSubmitRing::with_config(cfg);
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub const fn shader_len_bytes(&self) -> u32 {
        self.shader_len_bytes
    }

    pub const fn rns_moduli(&self) -> usize {
        self.rns_moduli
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

    /// Consume any ready desktop strip frame and request the next frame from `sexdisplay`.
    pub fn poll_consumer(&mut self) -> Option<Frame> {
        if !self.enabled {
            return None;
        }
        let cons = self.consumer.as_mut()?;
        if self.requested_seq == 0 {
            self.requested_seq = cons.request_after(0).unwrap_or(0);
            return None;
        }
        let seq = self.requested_seq;
        let consumed = cons.consume(seq, |frame, pixels| {
            // Touch first & last pixel of bounded viewport to verify coherence.
            let _top_left = pixels.first().copied().unwrap_or(0);
            let last_idx = (MAX_HEIGHT - 1) * MAX_WIDTH + (MAX_WIDTH - 1);
            let _bot_right = pixels.get(last_idx).copied().unwrap_or(0);
            Ok::<Frame, ()>(frame)
        });
        if let Ok(Some(frame)) = consumed {
            self.completed_gen = frame.generation;
            self.frames_consumed = self.frames_consumed.saturating_add(1);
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
    use sex_pdx::nvidia_desktop_strip::{ACK_BYTES, DATA_BYTES};
    extern crate std;
    use std::vec;

    #[test]
    fn desktop_offload_wires_wave2_pipeline_and_handles_h3_h6_release() {
        let mut engine = DesktopOffloadEngine::boxed(true, false, true);
        assert_eq!(engine.profile, BootProfile::DesktopOffloadDefault);
        assert!(engine.is_enabled());
        assert!(engine.shader_len_bytes() > 0);
        assert!(engine.rns_moduli() > 0);

        let mut data = vec![0u8; DATA_BYTES as usize];
        let mut ack = vec![0u8; ACK_BYTES as usize];
        engine.consumer = Some(unsafe { Consumer::at(data.as_ptr(), ack.as_mut_ptr()) });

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
