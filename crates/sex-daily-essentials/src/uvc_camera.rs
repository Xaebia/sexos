//! USB Video Class (UVC) webcam stream state machine and hardware privacy-shutter
//! fail-closed enforcement.
//!
//! Guarantees two strict hardware/UI invariants:
//! 1. **Fail-closed privacy shutter**: whenever `hw_shutter_closed == true`,
//!    `start_stream` is refused, any active stream is immediately forced to
//!    [`UvcStreamState::ShutterBlocked`] with `frames_delivered == 0` and
//!    `privacy_led_on == false`, and frame delivery is rejected. Re-opening the
//!    shutter transitions back to [`UvcStreamState::Idle`] rather than silently
//!    resuming capture.
//! 2. **Privacy LED / SilkBar indicator invariant**: `privacy_led_on` is `true`
//!    if and only if the stream state is [`UvcStreamState::Streaming`].

/// Supported USB Video Class pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvcPixelFormat {
    Mjpeg,
    Yuy2,
    Nv12,
}

/// UVC webcam stream state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvcStreamState {
    /// Camera is idle and unclaimed.
    Idle,
    /// Camera is actively streaming exclusively to `owner_pd`.
    Streaming {
        width: u16,
        height: u16,
        fps: u8,
        format: UvcPixelFormat,
        owner_pd: u32,
    },
    /// Active stream was forcibly halted because the hardware privacy shutter closed.
    ShutterBlocked,
}

/// Requested UVC stream configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcStreamConfig {
    pub width: u16,
    pub height: u16,
    pub fps: u8,
    pub format: UvcPixelFormat,
}

/// Errors returned by [`UvcCameraShutterController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvcError {
    /// Hardware privacy shutter is closed (fail-closed refusal).
    HardwareShutterClosed,
    /// Another protection domain currently holds exclusive camera ownership.
    Busy { current_owner_pd: u32 },
    /// The caller is already streaming and must stop before renegotiating.
    AlreadyStreaming,
    /// Caller does not own the active stream.
    NotOwner { owner_pd: u32 },
    /// No active stream exists to stop or deliver frames to.
    NotStreaming,
    /// Requested resolution or frame rate is invalid (zero dimension/fps) or frame is empty.
    InvalidParameters,
}

/// Exclusive-ownership UVC camera controller with hardware privacy-shutter enforcement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvcCameraShutterController {
    state: UvcStreamState,
    hw_shutter_closed: bool,
    privacy_led_on: bool,
    frames_delivered: u64,
    frames_dropped_shutter: u64,
}

impl Default for UvcCameraShutterController {
    fn default() -> Self {
        Self::new(false)
    }
}

impl UvcCameraShutterController {
    /// Create a new UVC camera controller with the initial hardware shutter state.
    pub const fn new(hw_shutter_closed: bool) -> Self {
        Self {
            state: UvcStreamState::Idle,
            hw_shutter_closed,
            privacy_led_on: false,
            frames_delivered: 0,
            frames_dropped_shutter: 0,
        }
    }

    /// Current UVC stream state.
    pub const fn state(&self) -> UvcStreamState {
        self.state
    }

    /// Whether the hardware privacy shutter is currently closed.
    pub const fn hw_shutter_closed(&self) -> bool {
        self.hw_shutter_closed
    }

    /// Whether the hardware / SilkBar camera privacy indicator LED is lit.
    ///
    /// Invariant: `true` if and only if [`Self::state`] is [`UvcStreamState::Streaming`].
    pub const fn privacy_led_on(&self) -> bool {
        self.privacy_led_on
    }

    /// Number of frames delivered in the current stream session (`0` when `ShutterBlocked`).
    pub const fn frames_delivered(&self) -> u64 {
        self.frames_delivered
    }

    /// Total frames dropped due to the hardware privacy shutter being closed.
    pub const fn frames_dropped_shutter(&self) -> u64 {
        self.frames_dropped_shutter
    }

    /// Verify all safety and indicator invariants hold.
    pub const fn invariants_hold(&self) -> bool {
        match self.state {
            UvcStreamState::Streaming { .. } => self.privacy_led_on && !self.hw_shutter_closed,
            UvcStreamState::ShutterBlocked => !self.privacy_led_on && self.frames_delivered == 0,
            UvcStreamState::Idle => !self.privacy_led_on,
        }
    }

    /// Request exclusive ownership and start a UVC video stream.
    pub fn start_stream(
        &mut self,
        owner_pd: u32,
        config: UvcStreamConfig,
    ) -> Result<UvcStreamState, UvcError> {
        if self.hw_shutter_closed {
            self.privacy_led_on = false;
            self.frames_delivered = 0;
            return Err(UvcError::HardwareShutterClosed);
        }

        if config.width == 0 || config.height == 0 || config.fps == 0 {
            return Err(UvcError::InvalidParameters);
        }

        match self.state {
            UvcStreamState::Streaming {
                owner_pd: current_owner_pd,
                ..
            } => {
                if current_owner_pd == owner_pd {
                    return Err(UvcError::AlreadyStreaming);
                }
                return Err(UvcError::Busy { current_owner_pd });
            }
            UvcStreamState::Idle | UvcStreamState::ShutterBlocked => {}
        }

        let new_state = UvcStreamState::Streaming {
            width: config.width,
            height: config.height,
            fps: config.fps,
            format: config.format,
            owner_pd,
        };
        self.state = new_state;
        self.privacy_led_on = true;
        self.frames_delivered = 0;
        Ok(new_state)
    }

    /// Stop the active stream. Only the owning protection domain may stop it.
    pub fn stop_stream(&mut self, caller_pd: u32) -> Result<(), UvcError> {
        match self.state {
            UvcStreamState::Streaming { owner_pd, .. } => {
                if caller_pd != owner_pd {
                    return Err(UvcError::NotOwner { owner_pd });
                }
                self.state = UvcStreamState::Idle;
                self.privacy_led_on = false;
                Ok(())
            }
            UvcStreamState::Idle | UvcStreamState::ShutterBlocked => Err(UvcError::NotStreaming),
        }
    }

    /// Update the hardware privacy shutter switch state.
    ///
    /// - Closing the shutter (`true`) while `Streaming` immediately forces
    ///   [`UvcStreamState::ShutterBlocked`], turns `privacy_led_on` OFF, and
    ///   resets `frames_delivered` to `0`.
    /// - Opening the shutter (`false`) while `ShutterBlocked` transitions to
    ///   [`UvcStreamState::Idle`] (fail-closed: never auto-resumes capture).
    pub fn set_hw_shutter_closed(&mut self, closed: bool) {
        self.hw_shutter_closed = closed;
        if closed {
            if matches!(self.state, UvcStreamState::Streaming { .. }) {
                self.state = UvcStreamState::ShutterBlocked;
            }
            self.privacy_led_on = false;
            self.frames_delivered = 0;
        } else if self.state == UvcStreamState::ShutterBlocked {
            self.state = UvcStreamState::Idle;
            self.privacy_led_on = false;
        }
    }

    /// Attempt to deliver a captured UVC frame to `caller_pd`.
    ///
    /// Fails closed whenever the hardware shutter is closed or state is not `Streaming`.
    pub fn deliver_frame(&mut self, caller_pd: u32, frame_bytes: usize) -> Result<u64, UvcError> {
        if self.hw_shutter_closed || self.state == UvcStreamState::ShutterBlocked {
            self.frames_dropped_shutter = self.frames_dropped_shutter.saturating_add(1);
            self.frames_delivered = 0;
            self.privacy_led_on = false;
            return Err(UvcError::HardwareShutterClosed);
        }

        if frame_bytes == 0 {
            return Err(UvcError::InvalidParameters);
        }

        match self.state {
            UvcStreamState::Streaming { owner_pd, .. } => {
                if caller_pd != owner_pd {
                    return Err(UvcError::NotOwner { owner_pd });
                }
                self.frames_delivered = self.frames_delivered.saturating_add(1);
                Ok(self.frames_delivered)
            }
            UvcStreamState::Idle | UvcStreamState::ShutterBlocked => Err(UvcError::NotStreaming),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD_MJPEG: UvcStreamConfig = UvcStreamConfig {
        width: 1280,
        height: 720,
        fps: 30,
        format: UvcPixelFormat::Mjpeg,
    };

    const FHD_NV12: UvcStreamConfig = UvcStreamConfig {
        width: 1920,
        height: 1080,
        fps: 60,
        format: UvcPixelFormat::Nv12,
    };

    #[test]
    fn start_deliver_stop_lifecycle_enforces_privacy_led_invariant() {
        let mut cam = UvcCameraShutterController::new(false);
        assert_eq!(cam.state(), UvcStreamState::Idle);
        assert!(!cam.privacy_led_on());
        assert!(cam.invariants_hold());

        let state = cam.start_stream(42, HD_MJPEG).unwrap();
        assert_eq!(
            state,
            UvcStreamState::Streaming {
                width: 1280,
                height: 720,
                fps: 30,
                format: UvcPixelFormat::Mjpeg,
                owner_pd: 42,
            }
        );
        assert!(cam.privacy_led_on());
        assert!(cam.invariants_hold());

        assert_eq!(cam.deliver_frame(42, 65_536), Ok(1));
        assert_eq!(cam.deliver_frame(42, 65_536), Ok(2));
        assert_eq!(cam.frames_delivered(), 2);

        cam.stop_stream(42).unwrap();
        assert_eq!(cam.state(), UvcStreamState::Idle);
        assert!(!cam.privacy_led_on());
        assert!(cam.invariants_hold());
    }

    #[test]
    fn exclusive_ownership_blocks_second_protection_domain() {
        let mut cam = UvcCameraShutterController::new(false);
        cam.start_stream(10, HD_MJPEG).unwrap();

        // Different protection domain cannot hijack stream, deliver frames, or stop it.
        assert_eq!(
            cam.start_stream(20, FHD_NV12),
            Err(UvcError::Busy {
                current_owner_pd: 10
            })
        );
        assert_eq!(
            cam.deliver_frame(20, 4096),
            Err(UvcError::NotOwner { owner_pd: 10 })
        );
        assert_eq!(
            cam.stop_stream(20),
            Err(UvcError::NotOwner { owner_pd: 10 })
        );

        // Same owner must stop before renegotiating format.
        assert_eq!(cam.start_stream(10, FHD_NV12), Err(UvcError::AlreadyStreaming));
        assert!(cam.privacy_led_on());
        assert!(cam.invariants_hold());
    }

    #[test]
    fn start_stream_refused_when_hw_shutter_closed() {
        let mut cam = UvcCameraShutterController::new(true);
        assert_eq!(
            cam.start_stream(7, HD_MJPEG),
            Err(UvcError::HardwareShutterClosed)
        );
        assert_eq!(cam.state(), UvcStreamState::Idle);
        assert!(!cam.privacy_led_on());
        assert_eq!(cam.frames_delivered(), 0);
        assert!(cam.invariants_hold());
    }

    #[test]
    fn closing_hw_shutter_mid_stream_forces_shutter_blocked_and_led_off() {
        let mut cam = UvcCameraShutterController::new(false);
        cam.start_stream(99, HD_MJPEG).unwrap();
        assert_eq!(cam.deliver_frame(99, 32_768), Ok(1));
        assert!(cam.privacy_led_on());

        // Hardware privacy shutter slides closed while streaming.
        cam.set_hw_shutter_closed(true);
        assert_eq!(cam.state(), UvcStreamState::ShutterBlocked);
        assert!(!cam.privacy_led_on());
        assert_eq!(cam.frames_delivered(), 0);
        assert!(cam.invariants_hold());

        // Subsequent frame deliveries fail closed and stay at 0 delivered.
        assert_eq!(
            cam.deliver_frame(99, 32_768),
            Err(UvcError::HardwareShutterClosed)
        );
        assert_eq!(cam.frames_delivered(), 0);
        assert_eq!(cam.frames_dropped_shutter(), 1);
        assert!(!cam.privacy_led_on());
        assert!(cam.invariants_hold());
    }

    #[test]
    fn reopening_hw_shutter_transitions_to_idle_without_auto_resuming() {
        let mut cam = UvcCameraShutterController::new(false);
        cam.start_stream(5, FHD_NV12).unwrap();
        cam.set_hw_shutter_closed(true);
        assert_eq!(cam.state(), UvcStreamState::ShutterBlocked);

        // Opening the physical shutter must NOT silently resume streaming.
        cam.set_hw_shutter_closed(false);
        assert_eq!(cam.state(), UvcStreamState::Idle);
        assert!(!cam.privacy_led_on());
        assert_eq!(cam.deliver_frame(5, 1024), Err(UvcError::NotStreaming));

        // Explicit start_stream now succeeds (including for YUY2).
        let yuy2 = UvcStreamConfig {
            width: 640,
            height: 480,
            fps: 30,
            format: UvcPixelFormat::Yuy2,
        };
        assert!(cam.start_stream(5, yuy2).is_ok());
        assert!(cam.privacy_led_on());
        assert!(cam.invariants_hold());
    }

    #[test]
    fn rejects_invalid_zero_dimensions_fps_and_empty_frames() {
        let mut cam = UvcCameraShutterController::new(false);
        let zero_w = UvcStreamConfig {
            width: 0,
            height: 720,
            fps: 30,
            format: UvcPixelFormat::Mjpeg,
        };
        let zero_h = UvcStreamConfig {
            width: 1280,
            height: 0,
            fps: 30,
            format: UvcPixelFormat::Yuy2,
        };
        let zero_fps = UvcStreamConfig {
            width: 1280,
            height: 720,
            fps: 0,
            format: UvcPixelFormat::Nv12,
        };

        assert_eq!(cam.start_stream(1, zero_w), Err(UvcError::InvalidParameters));
        assert_eq!(cam.start_stream(1, zero_h), Err(UvcError::InvalidParameters));
        assert_eq!(
            cam.start_stream(1, zero_fps),
            Err(UvcError::InvalidParameters)
        );
        assert!(!cam.privacy_led_on());

        cam.start_stream(1, HD_MJPEG).unwrap();
        assert_eq!(cam.deliver_frame(1, 0), Err(UvcError::InvalidParameters));
        assert_eq!(cam.frames_delivered(), 0);
    }
}
