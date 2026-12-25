// SPDX-License-Identifier: GPL-3.0-only
//! SexOS platform runtime and launcher bridge for Foreplay (`fpkit`) games.
//!
//! Mirrors the platform boundaries defined in Foreplay's `foreplay-platform`,
//! `foreplay-kit`, and `foreplay-showcase::launch` without introducing POSIX
//! syscalls, external crate dependencies, or `unsafe` code:
//!
//! * [`manifest`] — `Game.fpproject`, `*.fplugin`, `island_config.json`, Sexshop
//!   package manifest conversion (`sex-pkg` compatible), and confined bundle mounting.
//! * [`input`] — `StickCalibration`, `InputMap`, `InputServer`, `UsermodeHidRing`,
//!   `RumbleEffect`, `ControllerBinding` (`controls.cfg`), and SDL gamepad packet codec.
//! * [`display`] — `HostTarget`, `DisplaySettings`, `SexOsScanoutSurface` with dirty
//!   rects and Silk resize handshake, `FramePacer` driven by actual display refresh rate,
//!   and `LaunchArgs`.
//! * [`audio`] — `AudioSink`, `AudioRingPump` (stereo `i16`, `8_000..=192_000 Hz`,
//!   NaN-safe clamped `f32 -> i16` with sink-side volume scaling), and `MemoryAudioSink` for deterministic host testing.
//! * [`sdl_bridge`] — shared `SEX_SDL_*` event wire constants, PS/2 set-1 scancode
//!   translator (matching `crates/sex-sdl/c/SDL_sexosvideo.c`), and `SdlPlatformAdapter`.
//! * [`runtime`] — `CorePinningPlan`, `PdxPartnerChannel`, `HostDirectStorageLend`,
//!   `PlatformBackend`, `FpkitSession`, `SessionReceipt`, and `FernbankVerifyScene`.
//! * [`launcher`] — confined bundle discovery, launch argument builder, gamepad-to-Sexport
//!   navigation mapping, and focused-app routing guards for `apps/sexport`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod audio;
pub mod display;
pub mod input;
pub mod launcher;
pub mod manifest;
pub mod runtime;
pub mod sdl_bridge;

/// Levels currently supported by the Foreplay SexOS runtime bridge.
pub const HOSTED_LEVELS: &[&str] = &["fernbank-island"];

/// Canonical default audio sample rate matching Bell's native mixer rate.
pub const DEFAULT_AUDIO_HZ: u32 = 48_000;

/// Minimum accepted audio sample rate (`sex_pdx::sound_ring` / `SDL_sexosaudio.c`).
pub const MIN_AUDIO_HZ: u32 = 8_000;

/// Maximum accepted audio sample rate (`sex_pdx::sound_ring` / `SDL_sexosaudio.c`).
pub const MAX_AUDIO_HZ: u32 = 192_000;

/// Maximum manifest file size parsed from a bundle (256 KiB).
pub const MAX_MANIFEST_BYTES: usize = 256 * 1024;
