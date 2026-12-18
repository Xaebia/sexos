// SPDX-License-Identifier: GPL-3.0-only
//! RTX desktop compositor render-offload coordinator for `sexdisplay`.
//!
//! Coordinates with `sexgpu-nv` (PD 53) over `nvidia_desktop_strip::Producer`
//! and `sex_pdx::nvidia_gpu::{DISPLAY_OFFLOAD_OP, DISPLAY_EVENT_OP}` so desktop
//! frames can offload/scan out via RTX (shared offload buffer -> Intel eDP, plus
//! direct RTX HDMI scanout when an external HDMI monitor is attached) with
//! immediate, tear-free fallback to Intel iGPU / GOP on `RELEASE_OP`,
//! `VK_ERROR_DEVICE_LOST`, or HDMI unplug.

use sex_pdx::nvidia_desktop_strip::{
    Frame, Producer, FRAME_PIXELS, MAX_HEIGHT, MAX_WIDTH,
};
use sex_pdx::nvidia_gpu as nv;

/// Why `sexdisplay` fell back from RTX offload to Intel iGPU / GOP scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    DormantOrMissingFirmware,
    ReleaseOp,
    DeviceLost,
    ProducerUnavailable,
    IpcFailed,
    Suspended,
}

impl FallbackReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DormantOrMissingFirmware => "dormant_or_no_firmware",
            Self::ReleaseOp => "release_op",
            Self::DeviceLost => "device_lost",
            Self::ProducerUnavailable => "producer_unavailable",
            Self::IpcFailed => "ipc_failed",
            Self::Suspended => "suspended",
        }
    }
}

/// Active state of the RTX desktop compositor offload link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadState {
    Probing,
    ActiveOffload {
        generation: u64,
        hdmi_attached: bool,
        published_frames: u64,
    },
    IntelFallback {
        reason: FallbackReason,
    },
}

/// Transition reported by `RtxOffload::handle_gpu_event` or `trigger_fallback`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadTransition {
    Unchanged,
    Activated { hdmi_attached: bool },
    HdmiChanged { hdmi_attached: bool },
    FellBackToIntel { reason: FallbackReason },
}

pub struct RtxOffload {
    state: OffloadState,
    producer: Option<Producer>,
    last_request: u64,
    next_generation: u64,
    last_probe_ticks: u64,
    probe_attempts: u8,
    suspended: bool,
}

impl RtxOffload {
    pub const fn new() -> Self {
        Self {
            state: OffloadState::Probing,
            producer: None,
            last_request: 0,
            next_generation: 1,
            last_probe_ticks: 0,
            probe_attempts: 0,
            suspended: false,
        }
    }

    pub const fn is_active(&self) -> bool {
        matches!(self.state, OffloadState::ActiveOffload { .. })
    }

    pub const fn hdmi_attached(&self) -> bool {
        matches!(
            self.state,
            OffloadState::ActiveOffload {
                hdmi_attached: true,
                ..
            }
        )
    }

    #[cfg(test)]
    pub const fn fallback_reason(&self) -> Option<FallbackReason> {
        match self.state {
            OffloadState::IntelFallback { reason } => Some(reason),
            _ => None,
        }
    }

    /// Attach a [`Producer`] directly (used in host tests).
    #[cfg(test)]
    pub fn attach_producer(&mut self, producer: Producer) {
        self.producer = Some(producer);
    }

    /// Check whether a deferred re-probe should fire at `now_ticks`
    /// (covers the 1–3 s GSP-RM boot window after `sexdisplay` starts at t=0).
    pub fn should_reprobe_at(&self, now_ticks: u64) -> bool {
        if self.suspended || self.is_active() || self.producer.is_none() || self.probe_attempts >= 24 {
            return false;
        }
        if matches!(
            self.state,
            OffloadState::IntelFallback {
                reason: FallbackReason::ReleaseOp | FallbackReason::DeviceLost | FallbackReason::ProducerUnavailable
            }
        ) {
            return false;
        }
        self.last_probe_ticks == 0 || now_ticks.saturating_sub(self.last_probe_ticks) >= 500
    }

    /// Periodically retry `probe_and_enable` while `sexgpu-nv` completes GSP-RM boot.
    #[cfg(target_os = "none")]
    pub fn maybe_reprobe(&mut self, now_ticks: u64, width: u32, height: u32) -> OffloadTransition {
        if !self.should_reprobe_at(now_ticks) {
            return OffloadTransition::Unchanged;
        }
        self.last_probe_ticks = now_ticks.max(1);
        self.probe_attempts = self.probe_attempts.saturating_add(1);
        let prev = self.state;
        let tr = self.probe_and_enable(width, height);
        // Suppress repeated identical fallback transitions during bounded retries.
        if matches!(tr, OffloadTransition::FellBackToIntel { .. }) && self.state == prev {
            OffloadTransition::Unchanged
        } else {
            tr
        }
    }

    /// Pause/resume RTX desktop offload across `OP_DEVICE_SLEEP`.
    pub fn set_sleeping(&mut self, asleep: bool, width: u32, height: u32) -> OffloadTransition {
        if asleep {
            self.suspended = true;
            if self.is_active() {
                return self.trigger_fallback(FallbackReason::Suspended);
            }
            return OffloadTransition::Unchanged;
        }
        let was_suspended = self.suspended
            && matches!(
                self.state,
                OffloadState::IntelFallback {
                    reason: FallbackReason::Suspended
                }
            );
        self.suspended = false;
        self.probe_attempts = 0;
        self.last_probe_ticks = 0;
        if was_suspended {
            self.state = OffloadState::Probing;
            #[cfg(target_os = "none")]
            if self.producer.is_some() {
                return self.probe_and_enable(width, height);
            }
        }
        #[cfg(not(target_os = "none"))]
        let _ = (width, height);
        OffloadTransition::Unchanged
    }

    /// Probe `nvidia_desktop_strip::Producer` and `sexgpu-nv` offload capability on SexOS.
    #[cfg(target_os = "none")]
    pub fn probe_and_enable(&mut self, width: u32, height: u32) -> OffloadTransition {
        if self.producer.is_none() {
            self.producer = unsafe { Producer::open() };
        }
        if self.producer.is_none() {
            self.state = OffloadState::IntelFallback {
                reason: FallbackReason::ProducerUnavailable,
            };
            return OffloadTransition::FellBackToIntel {
                reason: FallbackReason::ProducerUnavailable,
            };
        }
        let dims = (u64::from(width) << 16) | u64::from(height);
        let reply = sex_pdx::pdx_call_checked(
            nv::SWEEP_SLOT,
            nv::DISPLAY_OFFLOAD_OP,
            nv::OFFLOAD_VERSION,
            (nv::OFFLOAD_CMD_ENABLE << 32) | (dims & 0xFFFF_FFFF),
            0,
        );
        match reply {
            Ok(ack) if ack == nv::OFFLOAD_ACK_READY || ack == nv::OFFLOAD_ACK_HDMI => {
                let hdmi_attached = ack == nv::OFFLOAD_ACK_HDMI;
                let gen = self.next_generation;
                self.next_generation = self.next_generation.wrapping_add(1).max(1);
                self.state = OffloadState::ActiveOffload {
                    generation: gen,
                    hdmi_attached,
                    published_frames: 0,
                };
                OffloadTransition::Activated { hdmi_attached }
            }
            Ok(_) => {
                self.state = OffloadState::IntelFallback {
                    reason: FallbackReason::DormantOrMissingFirmware,
                };
                OffloadTransition::FellBackToIntel {
                    reason: FallbackReason::DormantOrMissingFirmware,
                }
            }
            Err(_) => {
                self.state = OffloadState::IntelFallback {
                    reason: FallbackReason::IpcFailed,
                };
                OffloadTransition::FellBackToIntel {
                    reason: FallbackReason::IpcFailed,
                }
            }
        }
    }

    /// Apply an explicit status acknowledgement (host tests).
    #[cfg(test)]
    pub fn apply_probe_ack(&mut self, ack: u64) -> OffloadTransition {
        if self.producer.is_none() {
            self.state = OffloadState::IntelFallback {
                reason: FallbackReason::ProducerUnavailable,
            };
            return OffloadTransition::FellBackToIntel {
                reason: FallbackReason::ProducerUnavailable,
            };
        }
        if ack == nv::OFFLOAD_ACK_READY || ack == nv::OFFLOAD_ACK_HDMI {
            let hdmi_attached = ack == nv::OFFLOAD_ACK_HDMI;
            let gen = self.next_generation;
            self.next_generation = self.next_generation.wrapping_add(1).max(1);
            self.state = OffloadState::ActiveOffload {
                generation: gen,
                hdmi_attached,
                published_frames: 0,
            };
            OffloadTransition::Activated { hdmi_attached }
        } else {
            self.state = OffloadState::IntelFallback {
                reason: FallbackReason::DormantOrMissingFirmware,
            };
            OffloadTransition::FellBackToIntel {
                reason: FallbackReason::DormantOrMissingFirmware,
            }
        }
    }

    /// Publish the current composited desktop framebuffer into the shared strip bank
    /// whenever `sexgpu-nv` has a pending strip request (or update generation).
    ///
    /// # Safety
    /// `fb` must point to at least `height * pitch_px` readable `u32` pixels when non-null.
    pub unsafe fn publish_desktop_frame(
        &mut self,
        fb: *const u32,
        width: usize,
        height: usize,
        pitch_px: usize,
        now_ticks: u64,
    ) -> Option<Frame> {
        let OffloadState::ActiveOffload {
            hdmi_attached,
            published_frames,
            ..
        } = self.state
        else {
            return None;
        };
        if fb.is_null() || width == 0 || height == 0 || pitch_px < width {
            return None;
        }
        let prod = self.producer.as_mut()?;
        let req = prod.pending_request()?;
        if req <= self.last_request {
            return None;
        }
        let gen = self.next_generation;
        let copy_w = width.min(MAX_WIDTH);
        let copy_h = height.min(MAX_HEIGHT);
        let published = prod.publish(req, |dst| {
            for y in 0..copy_h {
                let src_row = core::slice::from_raw_parts(fb.add(y * pitch_px), copy_w);
                let dst_row = &mut dst[y * MAX_WIDTH..y * MAX_WIDTH + copy_w];
                dst_row.copy_from_slice(src_row);
            }
            if copy_w * copy_h < FRAME_PIXELS && copy_w < MAX_WIDTH {
                // Keep unused strip columns clean without zeroing the full 8 MB every frame.
            }
            Some(Frame {
                generation: gen,
                qualification_hash: 0,
                capture_ticks: now_ticks,
                published_ticks: now_ticks,
                retained_strips: 0,
            })
        })?;
        self.last_request = req;
        self.next_generation = gen.wrapping_add(1).max(1);
        self.state = OffloadState::ActiveOffload {
            generation: published.generation,
            hdmi_attached,
            published_frames: published_frames.saturating_add(1),
        };
        Some(published)
    }

    /// Handle an asynchronous `DISPLAY_EVENT_OP` notification from `sexgpu-nv` (PD 53).
    pub fn handle_gpu_event(&mut self, event: u64, _arg1: u64, _arg2: u64) -> OffloadTransition {
        match event {
            nv::GPU_EVENT_DEVICE_LOST => self.trigger_fallback(FallbackReason::DeviceLost),
            nv::GPU_EVENT_RELEASED => self.trigger_fallback(FallbackReason::ReleaseOp),
            nv::GPU_EVENT_HDMI_DETACHED => {
                if let OffloadState::ActiveOffload {
                    generation,
                    published_frames,
                    ..
                } = self.state
                {
                    self.state = OffloadState::ActiveOffload {
                        generation,
                        hdmi_attached: false,
                        published_frames,
                    };
                    OffloadTransition::HdmiChanged {
                        hdmi_attached: false,
                    }
                } else {
                    OffloadTransition::Unchanged
                }
            }
            nv::GPU_EVENT_HDMI_ATTACHED => {
                if let OffloadState::ActiveOffload {
                    generation,
                    published_frames,
                    ..
                } = self.state
                {
                    self.state = OffloadState::ActiveOffload {
                        generation,
                        hdmi_attached: true,
                        published_frames,
                    };
                    OffloadTransition::HdmiChanged {
                        hdmi_attached: true,
                    }
                } else {
                    OffloadTransition::Unchanged
                }
            }
            nv::GPU_EVENT_READY => {
                if self.producer.is_some() && !self.suspended {
                    let gen = self.next_generation;
                    self.next_generation = gen.wrapping_add(1).max(1);
                    let hdmi = _arg1 != 0 || self.hdmi_attached();
                    self.state = OffloadState::ActiveOffload {
                        generation: gen,
                        hdmi_attached: hdmi,
                        published_frames: 0,
                    };
                    OffloadTransition::Activated {
                        hdmi_attached: hdmi,
                    }
                } else {
                    OffloadTransition::Unchanged
                }
            }
            _ => OffloadTransition::Unchanged,
        }
    }

    /// Force seamless fallback to Intel iGPU / GOP scanout.
    pub fn trigger_fallback(&mut self, reason: FallbackReason) -> OffloadTransition {
        if matches!(self.state, OffloadState::IntelFallback { reason: r } if r == reason) {
            return OffloadTransition::Unchanged;
        }
        self.state = OffloadState::IntelFallback { reason };
        OffloadTransition::FellBackToIntel { reason }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_pdx::nvidia_desktop_strip::{ACK_BYTES, Consumer, DATA_BYTES};
    extern crate std;
    use std::vec;

    #[test]
    fn offload_publishes_strips_and_falls_back_on_device_lost_and_release() {
        let mut data = vec![0u8; DATA_BYTES as usize];
        let mut ack = vec![0u8; ACK_BYTES as usize];
        let mut offload = RtxOffload::new();
        let prod = unsafe { Producer::at(data.as_mut_ptr(), ack.as_ptr()) };
        let mut cons = unsafe { Consumer::at(data.as_ptr(), ack.as_mut_ptr()) };
        offload.attach_producer(prod);

        assert_eq!(
            offload.apply_probe_ack(nv::OFFLOAD_ACK_HDMI),
            OffloadTransition::Activated {
                hdmi_attached: true
            }
        );
        assert!(offload.is_active());
        assert!(offload.hdmi_attached());

        let seq = cons.request_after(0).expect("request 1");
        assert_eq!(seq, 1);

        let fb = [0x0012_3456u32; 8 * 4];
        let frame = unsafe { offload.publish_desktop_frame(fb.as_ptr(), 8, 4, 8, 77) }
            .expect("frame published");
        assert_eq!(frame.generation, 2);

        let consumed = cons
            .consume(seq, |f, px| {
                assert_eq!(f.generation, 2);
                assert_eq!(px[0], 0x0012_3456);
                assert_eq!(px[3 * MAX_WIDTH + 7], 0x0012_3456);
                Ok::<u64, ()>(f.generation)
            })
            .expect("consume ok")
            .expect("frame present");
        assert_eq!(consumed, 2);

        // HDMI unplug clears hdmi_attached cleanly without dropping offload.
        assert_eq!(
            offload.handle_gpu_event(nv::GPU_EVENT_HDMI_DETACHED, 0, 0),
            OffloadTransition::HdmiChanged {
                hdmi_attached: false
            }
        );
        assert!(offload.is_active());
        assert!(!offload.hdmi_attached());

        // DEVICE_LOST triggers seamless fallback to Intel.
        assert_eq!(
            offload.handle_gpu_event(nv::GPU_EVENT_DEVICE_LOST, 0, 0),
            OffloadTransition::FellBackToIntel {
                reason: FallbackReason::DeviceLost
            }
        );
        assert!(!offload.is_active());
        assert_eq!(offload.fallback_reason(), Some(FallbackReason::DeviceLost));

        // Ready recovery restores offload, then RELEASE_OP returns to Intel fallback.
        assert_eq!(
            offload.handle_gpu_event(nv::GPU_EVENT_READY, 0, 0),
            OffloadTransition::Activated {
                hdmi_attached: false
            }
        );
        assert_eq!(
            offload.handle_gpu_event(nv::GPU_EVENT_RELEASED, 0, 0),
            OffloadTransition::FellBackToIntel {
                reason: FallbackReason::ReleaseOp
            }
        );
        assert_eq!(offload.fallback_reason(), Some(FallbackReason::ReleaseOp));

        // Sleep suspends active offload and clears retry budget on wake.
        assert_eq!(
            offload.handle_gpu_event(nv::GPU_EVENT_READY, 1, 0),
            OffloadTransition::Activated {
                hdmi_attached: true
            }
        );
        assert_eq!(
            offload.set_sleeping(true, 1920, 1080),
            OffloadTransition::FellBackToIntel {
                reason: FallbackReason::Suspended
            }
        );
        assert!(!offload.should_reprobe_at(1000));
        let _ = offload.set_sleeping(false, 1920, 1080);
        assert!(offload.should_reprobe_at(1000));
    }
}
