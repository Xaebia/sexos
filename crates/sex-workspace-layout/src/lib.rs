//! Mixed-DPI multi-monitor layout manager and deterministic audio sink/mic
//! auto-router for SexOS daily-driver desktop sessions.
//!
//! Designed for `#![no_std]` + `alloc` environments with `#![forbid(unsafe_code)]`
//! and pure integer fixed-point arithmetic (Q16.16 display scaling, Q1.15 audio
//! gain) so it is safe under `+soft-float` targets with zero external crates.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod audio_routing;
pub mod monitors;

pub use audio_routing::{
    AudioDeviceId, AudioRouteError, AudioRouteManager, AudioSink, AudioSinkKind, AudioSource,
    AudioSourceKind, CaptureStream, PlaybackStream, StreamId, GAIN_MUTE_Q15, GAIN_UNITY_Q15,
};
pub use monitors::{
    logical_to_physical_scalar, physical_to_logical_scalar, EdidPairKey, LayoutError, LayoutMode,
    LogicalRect, MonitorLayoutManager, MonitorOutput, OutputId, OutputKind, SavedLayoutProfile,
    WindowRect, SCALE_100_Q16, SCALE_125_Q16, SCALE_150_Q16, SCALE_175_Q16, SCALE_200_Q16,
    SCALE_MAX_Q16, SCALE_MIN_Q16,
};
