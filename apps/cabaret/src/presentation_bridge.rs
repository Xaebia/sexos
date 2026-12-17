// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end zero-copy **Burlesque** -> **Cabaret** live slide bridge
//! (`LivePresentationBridge`).
//!
//! Connects `burlesque_core::PresentationArena` double-buffered, RO-sealed PKU
//! slide frame publications directly into Cabaret's [`RoFrameBank`], linear FP32
//! [`FrameBuffer`] compositor, and [`SasosControlEndpoint`] automation ring:
//! - **Zero-copy arena reads**: acquires RAII [`SlideFrameLease`] handles with
//!   0 pixel copies from `PresentationArena` (`bytes_copied_from_arena == 0`).
//! - **RAII reader-lease safety**: pins active leases so Burlesque can write
//!   into the inactive back slot without tearing and refuses to clobber a
//!   slot still pinned by Cabaret; drops leases deterministically on update,
//!   revocation, `release_active_lease`, or `Drop`.
//! - **Strict epoch monotonicity & O(1) revocation**: enforces strictly
//!   increasing publication epochs within a `revocation_generation`, rejects
//!   regressed/stale epochs, validates x86_64 `PKRU` RO-seal masks (`WD=1, AD=0`)
//!   and optional BLAKE3-256 + FNV-1a-64 payload digests, and surfaces O(1)
//!   membrane revocations cleanly.
//! - **`SasosControlEndpoint` scene-switch triggers**: evaluates slide, build-step,
//!   and overlay-mode trigger rules on every ingested slide publication and
//!   dispatches `SetCurrentProgramScene` / `SetCurrentPreviewScene` /
//!   `TriggerStudioModeTransition` over the same-host SASOS control ring.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use burlesque_core::{
    pkru_is_ro_sealed, ArenaError, PixelEncoding, PresentationArena, PresentationOverlayMode,
    SlideFrameDescriptor, SlideFrameLease,
};
use cabaret_core::compositor::{CompositorError, FrameBuffer, MAX_COMPOSITOR_DIM};
use cabaret_core::frame_bank::{
    FrameBankError, FrameBankMeta, FramePixelFormat, PresentationOverlayKind, RoFrameBank,
    SealedFrameHandle,
};
use cabaret_proto::obs_ws::{ObsRequest, ObsResponse};
use cabaret_proto::sasos_ring::{SasosControlEndpoint, SasosControlError, SasosControlReply};

use crate::control::drain_sasos_control_ring;
use crate::studio::CabaretStudio;

/// Errors produced by [`LivePresentationBridge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BridgeError {
    Arena(ArenaError),
    FrameBank(FrameBankError),
    SasosControl(SasosControlError),
    Compositor(CompositorError),
    /// The connected `PresentationArena` has not published a frame yet.
    Unpublished,
    /// The `PresentationArena` has been revoked via O(1) generation bump.
    ArenaRevoked,
    /// A held [`SlideFrameLease`] is no longer valid or RO-sealed.
    LeaseRevoked,
    /// Descriptor or lease `PKRU` word does not enforce RO-seal (`WD=1, AD=0`, `WD0=1`).
    UnsafePkuSeal {
        pku_key: u8,
        pkru: u32,
    },
    /// BLAKE3-256 or FNV-1a-64 payload integrity check failed for `epoch`.
    IntegrityMismatch {
        epoch: u64,
    },
    /// Unrecognized overlay discriminant in [`SlideFrameDescriptor`].
    InvalidOverlayMode(u8),
    /// Unrecognized pixel encoding discriminant in [`SlideFrameDescriptor`].
    InvalidPixelEncoding(u8),
    /// Received frame epoch regressed below the bridge's monotonic high-water mark.
    EpochRegressed {
        last_epoch: u64,
        received_epoch: u64,
    },
    /// Arena `revocation_generation` regressed below the last observed generation.
    GenerationRegressed {
        last_generation: u64,
        received_generation: u64,
    },
    /// Arena was revoked and re-armed to a newer `revocation_generation`; call
    /// [`LivePresentationBridge::resync_session`] to accept the new session cleanly.
    GenerationChanged {
        expected: u64,
        found: u64,
    },
    /// No active [`SlideFrameLease`] is currently pinned in the bridge.
    NoActiveLease,
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arena(e) => write!(f, "presentation arena error: {e}"),
            Self::FrameBank(e) => write!(f, "cabaret RO frame bank error: {e}"),
            Self::SasosControl(e) => write!(f, "SASOS control endpoint error: {e}"),
            Self::Compositor(e) => write!(f, "compositor error: {e:?}"),
            Self::Unpublished => f.write_str("presentation arena has no published slide frame"),
            Self::ArenaRevoked => f.write_str("presentation arena has been revoked"),
            Self::LeaseRevoked => f.write_str("active slide frame lease has been revoked"),
            Self::UnsafePkuSeal { pku_key, pkru } => write!(
                f,
                "unsafe PKU RO-seal for key {pku_key}: PKRU=0x{pkru:08x}"
            ),
            Self::IntegrityMismatch { epoch } => {
                write!(f, "slide frame integrity mismatch at epoch {epoch}")
            }
            Self::InvalidOverlayMode(v) => write!(f, "invalid overlay mode discriminant {v}"),
            Self::InvalidPixelEncoding(v) => write!(f, "invalid pixel encoding discriminant {v}"),
            Self::EpochRegressed {
                last_epoch,
                received_epoch,
            } => write!(
                f,
                "presentation epoch regressed: last={last_epoch}, received={received_epoch}"
            ),
            Self::GenerationRegressed {
                last_generation,
                received_generation,
            } => write!(
                f,
                "arena revocation generation regressed: last={last_generation}, received={received_generation}"
            ),
            Self::GenerationChanged { expected, found } => write!(
                f,
                "arena revocation generation changed from {expected} to {found}; call resync_session()"
            ),
            Self::NoActiveLease => f.write_str("no active slide frame lease pinned"),
        }
    }
}

impl From<ArenaError> for BridgeError {
    fn from(err: ArenaError) -> Self {
        match err {
            ArenaError::Unpublished => Self::Unpublished,
            ArenaError::Revoked => Self::ArenaRevoked,
            other => Self::Arena(other),
        }
    }
}

impl From<FrameBankError> for BridgeError {
    fn from(err: FrameBankError) -> Self {
        Self::FrameBank(err)
    }
}

impl From<SasosControlError> for BridgeError {
    fn from(err: SasosControlError) -> Self {
        Self::SasosControl(err)
    }
}

impl From<CompositorError> for BridgeError {
    fn from(err: CompositorError) -> Self {
        Self::Compositor(err)
    }
}

/// Target Cabaret scene action issued over [`SasosControlEndpoint`] when a slide trigger fires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneSwitchTarget {
    /// Switch Program directly (`ObsRequest::SetCurrentProgramScene`).
    Program(String),
    /// Stage a scene into Preview (`ObsRequest::SetCurrentPreviewScene`), optionally
    /// firing `ObsRequest::TriggerStudioModeTransition` (`TAKE`).
    Preview {
        scene_name: String,
        trigger_take: bool,
    },
}

/// Condition evaluated against an ingested [`SlideFrameDescriptor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlideTriggerMatch {
    /// Fires when the presentation lands on `slide_index` (and optional `step_index`).
    Slide {
        slide_index: u32,
        step_index: Option<u16>,
    },
    /// Fires when the slide's [`PresentationOverlayMode`] matches `mode`.
    OverlayMode(PresentationOverlayMode),
    /// Fires on any slide index transition (`slide_index != previous_slide_index`).
    AnySlideChange,
}

/// Declarative Burlesque -> Cabaret scene-switch automation rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlideSceneTrigger {
    pub rule_id: u32,
    pub matcher: SlideTriggerMatch,
    pub target: SceneSwitchTarget,
    /// When `true`, only triggers on state entry / transitions (suppressing repeated
    /// commands during intra-slide build steps or animations).
    pub edge_triggered: bool,
}

impl SlideSceneTrigger {
    /// Triggers an immediate Program scene switch when entering `slide_index`.
    pub fn on_slide(rule_id: u32, slide_index: u32, scene_name: impl Into<String>) -> Self {
        Self {
            rule_id,
            matcher: SlideTriggerMatch::Slide {
                slide_index,
                step_index: None,
            },
            target: SceneSwitchTarget::Program(scene_name.into()),
            edge_triggered: true,
        }
    }

    /// Triggers a Program scene switch on an exact `(slide_index, step_index)` build cue.
    pub fn on_slide_step(
        rule_id: u32,
        slide_index: u32,
        step_index: u16,
        scene_name: impl Into<String>,
    ) -> Self {
        Self {
            rule_id,
            matcher: SlideTriggerMatch::Slide {
                slide_index,
                step_index: Some(step_index),
            },
            target: SceneSwitchTarget::Program(scene_name.into()),
            edge_triggered: true,
        }
    }

    /// Stages `scene_name` in Preview and triggers Studio Mode `TAKE` on `slide_index`.
    pub fn on_slide_take(rule_id: u32, slide_index: u32, scene_name: impl Into<String>) -> Self {
        Self {
            rule_id,
            matcher: SlideTriggerMatch::Slide {
                slide_index,
                step_index: None,
            },
            target: SceneSwitchTarget::Preview {
                scene_name: scene_name.into(),
                trigger_take: true,
            },
            edge_triggered: true,
        }
    }

    /// Switches Program when Burlesque switches to `mode` (e.g., `LowerThird` or `TransparentSlide`).
    pub fn on_overlay_mode(
        rule_id: u32,
        mode: PresentationOverlayMode,
        scene_name: impl Into<String>,
    ) -> Self {
        Self {
            rule_id,
            matcher: SlideTriggerMatch::OverlayMode(mode),
            target: SceneSwitchTarget::Program(scene_name.into()),
            edge_triggered: true,
        }
    }

    /// Fires `target` whenever the active slide index changes.
    pub fn on_any_slide_change(rule_id: u32, target: SceneSwitchTarget) -> Self {
        Self {
            rule_id,
            matcher: SlideTriggerMatch::AnySlideChange,
            target,
            edge_triggered: true,
        }
    }

    /// Configures whether this rule is edge-triggered (`true`) or level-triggered (`false`).
    pub fn with_edge_triggered(mut self, edge_triggered: bool) -> Self {
        self.edge_triggered = edge_triggered;
        self
    }

    fn matches(&self, desc: &SlideFrameDescriptor, prev: Option<&SlideFrameDescriptor>) -> bool {
        let cur_overlay = desc.overlay();
        let prev_overlay = prev.and_then(SlideFrameDescriptor::overlay);
        match &self.matcher {
            SlideTriggerMatch::Slide {
                slide_index,
                step_index,
            } => {
                let cur_match = desc.slide_index == *slide_index
                    && step_index.is_none_or(|s| desc.step_index == s);
                if !cur_match {
                    return false;
                }
                if !self.edge_triggered {
                    return true;
                }
                match prev {
                    None => true,
                    Some(p) => {
                        let prev_match = p.slide_index == *slide_index
                            && step_index.is_none_or(|s| p.step_index == s);
                        !prev_match
                    }
                }
            }
            SlideTriggerMatch::OverlayMode(mode) => {
                if cur_overlay != Some(*mode) {
                    return false;
                }
                if !self.edge_triggered {
                    return true;
                }
                prev_overlay != Some(*mode)
            }
            SlideTriggerMatch::AnySlideChange => match prev {
                None => true,
                Some(p) => p.slide_index != desc.slide_index,
            },
        }
    }
}

/// Record of a scene-switch trigger submitted over [`SasosControlEndpoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct TriggeredSceneSwitch {
    pub rule_id: u32,
    pub correlation_ids: Vec<u64>,
    pub target: SceneSwitchTarget,
    pub slide_index: u32,
    pub step_index: u16,
    pub epoch: u64,
    /// Verified completion replies when executed synchronously against [`CabaretStudio`].
    pub responses: Vec<ObsResponse>,
}

/// Configuration knobs for [`LivePresentationBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeConfig {
    /// Verify full BLAKE3-256 + FNV-1a-64 digest on every ingested lease.
    pub verify_integrity: bool,
    /// Retain the latest RAII [`SlideFrameLease`] inside the bridge until the next
    /// epoch flips or [`LivePresentationBridge::release_active_lease`] is called.
    pub retain_active_lease: bool,
    /// Mirror ingested frames into Cabaret's [`RoFrameBank`] during studio sync.
    pub mirror_to_frame_bank: bool,
    /// Initial correlation ID for `SasosControlEndpoint` scene-switch descriptors.
    pub initial_correlation_id: u64,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            verify_integrity: true,
            retain_active_lease: true,
            mirror_to_frame_bank: true,
            initial_correlation_id: 1000,
        }
    }
}

/// Runtime telemetry snapshot for [`LivePresentationBridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BridgeStats {
    pub frames_ingested: u64,
    pub unchanged_polls: u64,
    pub epoch_regressions_rejected: u64,
    pub integrity_failures: u64,
    pub revocations_observed: u64,
    pub scene_switches_submitted: u64,
    pub scene_switches_dispatched: u64,
    pub bank_publications: u64,
    /// Always `0` for zero-copy [`SlideFrameLease`] acquisitions from [`PresentationArena`].
    pub bytes_copied_from_arena: u64,
    pub last_epoch: u64,
    pub last_slot_index: Option<usize>,
    pub last_buffer_ptr_addr: usize,
    pub last_frame_bank_seq: u64,
}

/// Outcome returned when polling or syncing [`LivePresentationBridge`].
#[derive(Clone, Debug)]
pub enum BridgeSyncOutcome {
    /// Arena epoch matched the bridge's `last_epoch`; no new frame was ingested.
    Unchanged { epoch: u64 },
    /// A strictly newer RO-sealed slide frame was ingested with zero-copy lease semantics.
    Ingested {
        descriptor: SlideFrameDescriptor,
        /// Safe numeric address of the arena slot pixel buffer (proves 0-copy identity).
        arena_buffer_ptr: usize,
        /// Optional `RoFrameBank` sealed handle if mirrored into [`RoFrameBank`].
        frame_bank_handle: Option<SealedFrameHandle>,
        /// Scene-switch rules submitted onto [`SasosControlEndpoint`].
        triggered_switches: Vec<TriggeredSceneSwitch>,
        /// Count of `SasosControlEndpoint` commands executed against [`CabaretStudio`].
        dispatched_control_cmds: usize,
    },
}

impl BridgeSyncOutcome {
    #[inline]
    pub fn was_ingested(&self) -> bool {
        matches!(self, Self::Ingested { .. })
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        match self {
            Self::Unchanged { epoch } => *epoch,
            Self::Ingested { descriptor, .. } => descriptor.epoch,
        }
    }
}

/// RAII reader-lease guard wrapping a validated, RO-sealed [`SlideFrameLease`].
///
/// While alive, the backing `PresentationArena` slot is guaranteed non-reclaimable
/// by Burlesque (preventing frame tearing); dropping this guard immediately releases
/// the atomic slot lease counter so the producer can reclaim the slot with zero allocations.
#[derive(Debug)]
pub struct ScopedPresentationFrame {
    lease: SlideFrameLease,
}

impl ScopedPresentationFrame {
    /// Access the underlying zero-copy [`SlideFrameLease`].
    #[inline]
    pub fn lease(&self) -> &SlideFrameLease {
        &self.lease
    }

    /// 64-byte cache-line-aligned slide frame descriptor.
    #[inline]
    pub fn descriptor(&self) -> &SlideFrameDescriptor {
        self.lease.descriptor()
    }

    /// Safe numeric address of the RO-sealed arena buffer (`bytes_copied == 0`).
    #[inline]
    pub fn buffer_ptr_addr(&self) -> usize {
        self.lease.buffer_ptr_addr()
    }

    /// Active bank slot index (`0` or `1`) pinned by this guard.
    #[inline]
    pub fn slot_index(&self) -> usize {
        self.lease.slot_index()
    }

    /// Publication epoch of this frame.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.lease.epoch()
    }

    /// Returns `true` iff the underlying arena has not been revoked.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.lease.is_valid()
    }

    /// Decodes this RO-sealed frame directly into `fb` without intermediate pixel buffers.
    pub fn decode_into_frame_buffer(&self, fb: &mut FrameBuffer) -> Result<(), BridgeError> {
        decode_lease_into_frame_buffer(&self.lease, fb)
    }

    /// Seals this leased slide frame into Cabaret's [`RoFrameBank`] in-place.
    pub fn publish_to_frame_bank(
        &self,
        bank: &mut RoFrameBank,
    ) -> Result<SealedFrameHandle, BridgeError> {
        publish_lease_to_frame_bank(&self.lease, bank)
    }
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = (v as f32 / 255.0).max(0.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        libm::powf((c + 0.055) / 1.055, 2.4)
    }
}

#[inline]
fn argb_premul_word_to_rgba8(word: u32) -> [u8; 4] {
    let a = (word >> 24) & 0xFF;
    if a == 0 {
        [0, 0, 0, 0]
    } else if a == 255 {
        [
            ((word >> 16) & 0xFF) as u8,
            ((word >> 8) & 0xFF) as u8,
            (word & 0xFF) as u8,
            255,
        ]
    } else {
        let pr = (word >> 16) & 0xFF;
        let pg = (word >> 8) & 0xFF;
        let pb = word & 0xFF;
        let half = a / 2;
        [
            ((pr * 255 + half) / a).min(255) as u8,
            ((pg * 255 + half) / a).min(255) as u8,
            ((pb * 255 + half) / a).min(255) as u8,
            a as u8,
        ]
    }
}

#[inline]
fn map_overlay_mode(mode: PresentationOverlayMode) -> PresentationOverlayKind {
    match mode {
        PresentationOverlayMode::FullSlide => PresentationOverlayKind::FullSlide,
        PresentationOverlayMode::TransparentSlide => PresentationOverlayKind::TransparentSlide,
        PresentationOverlayMode::LowerThird => PresentationOverlayKind::LowerThird,
    }
}

fn validate_lease(lease: &SlideFrameLease, verify_integrity: bool) -> Result<SlideFrameDescriptor, BridgeError> {
    if !lease.is_valid() || !lease.is_ro_sealed() {
        return Err(BridgeError::LeaseRevoked);
    }
    let desc = *lease.descriptor();
    let pkru = lease.pku_pkru_word();
    if !desc.is_ro_sealed() || !pkru_is_ro_sealed(pkru, desc.pku_key) {
        return Err(BridgeError::UnsafePkuSeal {
            pku_key: desc.pku_key,
            pkru,
        });
    }
    if desc.overlay().is_none() {
        return Err(BridgeError::InvalidOverlayMode(desc.overlay_mode));
    }
    if desc.encoding().is_none() {
        return Err(BridgeError::InvalidPixelEncoding(desc.pixel_encoding));
    }
    if verify_integrity && !lease.verify_integrity() {
        return Err(BridgeError::IntegrityMismatch { epoch: desc.epoch });
    }
    Ok(desc)
}

/// Zero-copy decode of a RO-sealed [`SlideFrameLease`] directly into a linear FP32
/// [`FrameBuffer`], reusing `fb`'s existing allocation with zero intermediate buffers.
pub fn decode_lease_into_frame_buffer(
    lease: &SlideFrameLease,
    fb: &mut FrameBuffer,
) -> Result<(), BridgeError> {
    if !lease.is_valid() || !lease.is_ro_sealed() {
        return Err(BridgeError::LeaseRevoked);
    }
    let desc = lease.descriptor();
    let (w, h) = lease.dimensions();
    if w == 0 || h == 0 {
        return Err(BridgeError::Compositor(CompositorError::ZeroDimensions));
    }
    if w > MAX_COMPOSITOR_DIM || h > MAX_COMPOSITOR_DIM {
        return Err(BridgeError::Compositor(
            CompositorError::DimensionsExceedLimit {
                width: w,
                height: h,
            },
        ));
    }
    match desc.encoding() {
        Some(PixelEncoding::Rgba8888Straight) => {
            let bytes = lease.rgba_bytes().ok_or(BridgeError::LeaseRevoked)?;
            fb.fill_from_srgb_rgba8(w, h, bytes)?;
            Ok(())
        }
        Some(PixelEncoding::Argb8888Premul) => {
            let px = lease.argb_pixels();
            let count = (w as usize)
                .checked_mul(h as usize)
                .ok_or(CompositorError::DimensionsExceedLimit {
                    width: w,
                    height: h,
                })?;
            if px.len() != count {
                return Err(BridgeError::Compositor(
                    CompositorError::PixelCountMismatch {
                        expected: count,
                        actual: px.len(),
                    },
                ));
            }
            fb.width = w;
            fb.height = h;
            fb.pixels.clear();
            if fb.pixels.capacity() < count {
                fb.pixels.reserve(count - fb.pixels.capacity());
            }
            for &word in px {
                let [r, g, b, a] = argb_premul_word_to_rgba8(word);
                fb.pixels.push([
                    srgb_u8_to_linear(r),
                    srgb_u8_to_linear(g),
                    srgb_u8_to_linear(b),
                    a as f32 / 255.0,
                ]);
            }
            Ok(())
        }
        None => Err(BridgeError::InvalidPixelEncoding(desc.pixel_encoding)),
    }
}

/// Publishes a RO-sealed [`SlideFrameLease`] into Cabaret's [`RoFrameBank`] in-place
/// (zero intermediate heap allocation), sealing the bank slot with IEEE 802.3 CRC-32,
/// `PKRU AD=0, WD=1`, and a 64-byte [`FrameRingDescriptor`].
pub fn publish_lease_to_frame_bank(
    lease: &SlideFrameLease,
    bank: &mut RoFrameBank,
) -> Result<SealedFrameHandle, BridgeError> {
    if !lease.is_valid() || !lease.is_ro_sealed() {
        return Err(BridgeError::LeaseRevoked);
    }
    let desc = lease.descriptor();
    let overlay_mode = desc
        .overlay()
        .ok_or(BridgeError::InvalidOverlayMode(desc.overlay_mode))?;
    let encoding = desc
        .encoding()
        .ok_or(BridgeError::InvalidPixelEncoding(desc.pixel_encoding))?;
    let (width, height) = lease.dimensions();
    let needed = FramePixelFormat::Rgba8.byte_len(width, height)?;
    if needed > bank.max_slot_bytes() {
        *bank = RoFrameBank::for_presentation(width, height)?;
    }
    let meta = FrameBankMeta {
        pixel_format: FramePixelFormat::Rgba8,
        overlay_mode: map_overlay_mode(overlay_mode),
        slide_index: desc.slide_index.min(u16::MAX as u32) as u16,
        total_slides: desc.total_slides.min(u8::MAX as u32) as u8,
        step_index: desc.step_index,
        total_steps: desc.total_steps.min(u8::MAX as u16) as u8,
        flags: (desc.flags & 0xFF) as u8,
    };

    let handle = match encoding {
        PixelEncoding::Rgba8888Straight => {
            let src = lease.rgba_bytes().ok_or(BridgeError::LeaseRevoked)?;
            bank.publish_in_place(width, height, meta, |dst| {
                if dst.len() != src.len() {
                    return false;
                }
                dst.copy_from_slice(src);
                true
            })?
        }
        PixelEncoding::Argb8888Premul => {
            let src = lease.argb_pixels();
            bank.publish_in_place(width, height, meta, |dst| {
                if dst.len() != src.len() * 4 {
                    return false;
                }
                for (&word, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
                    let rgba = argb_premul_word_to_rgba8(word);
                    chunk.copy_from_slice(&rgba);
                }
                true
            })?
        }
    };
    Ok(handle)
}

/// End-to-end zero-copy slide bridge from `burlesque_core::PresentationArena` into
/// Cabaret's [`RoFrameBank`], compositor, and [`SasosControlEndpoint`].
#[derive(Debug)]
pub struct LivePresentationBridge {
    config: BridgeConfig,
    active_lease: Option<SlideFrameLease>,
    last_epoch: u64,
    last_generation: Option<u64>,
    last_descriptor: Option<SlideFrameDescriptor>,
    triggers: Vec<SlideSceneTrigger>,
    next_correlation_id: u64,
    stats: BridgeStats,
}

impl Default for LivePresentationBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl LivePresentationBridge {
    /// Creates a new [`LivePresentationBridge`] with default strict integrity,
    /// RAII lease pinning, and `RoFrameBank` mirroring enabled.
    pub fn new() -> Self {
        Self::with_config(BridgeConfig::default())
    }

    /// Creates a new [`LivePresentationBridge`] with explicit [`BridgeConfig`].
    pub fn with_config(config: BridgeConfig) -> Self {
        Self {
            config,
            active_lease: None,
            last_epoch: 0,
            last_generation: None,
            last_descriptor: None,
            triggers: Vec::new(),
            next_correlation_id: config.initial_correlation_id.max(1),
            stats: BridgeStats::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> &BridgeConfig {
        &self.config
    }

    #[inline]
    pub fn stats(&self) -> BridgeStats {
        self.stats
    }

    #[inline]
    pub fn last_epoch(&self) -> u64 {
        self.last_epoch
    }

    #[inline]
    pub fn last_generation(&self) -> Option<u64> {
        self.last_generation
    }

    #[inline]
    pub fn last_descriptor(&self) -> Option<SlideFrameDescriptor> {
        self.last_descriptor
    }

    /// Borrows the currently pinned RAII [`SlideFrameLease`], if any.
    #[inline]
    pub fn active_lease(&self) -> Option<&SlideFrameLease> {
        self.active_lease.as_ref()
    }

    /// Returns `true` iff an active [`SlideFrameLease`] is pinned and unrevoked.
    #[inline]
    pub fn active_lease_valid(&self) -> bool {
        self.active_lease
            .as_ref()
            .is_some_and(|l| l.is_valid() && l.is_ro_sealed())
    }

    /// Immediately drops any pinned RAII [`SlideFrameLease`], decrementing the
    /// arena slot's atomic lease counter so the producer can reclaim or re-arm.
    pub fn release_active_lease(&mut self) -> bool {
        self.active_lease.take().is_some()
    }

    /// Releases any active lease and resets epoch/generation tracking so the bridge
    /// can cleanly attach to a re-armed [`PresentationArena`] session.
    pub fn resync_session(&mut self) {
        self.active_lease = None;
        self.last_epoch = 0;
        self.last_generation = None;
        self.last_descriptor = None;
    }

    /// Registers a slide/overlay-driven scene-switch rule dispatched over [`SasosControlEndpoint`].
    pub fn add_trigger(&mut self, trigger: SlideSceneTrigger) {
        self.triggers.push(trigger);
    }

    /// Removes the first trigger with matching `rule_id`.
    pub fn remove_trigger(&mut self, rule_id: u32) -> bool {
        if let Some(idx) = self.triggers.iter().position(|t| t.rule_id == rule_id) {
            self.triggers.remove(idx);
            true
        } else {
            false
        }
    }

    /// Removes all configured scene-switch triggers.
    pub fn clear_triggers(&mut self) {
        self.triggers.clear();
    }

    /// Returns configured scene-switch triggers.
    #[inline]
    pub fn triggers(&self) -> &[SlideSceneTrigger] {
        &self.triggers
    }

    fn check_arena_session(&mut self, arena: &PresentationArena) -> Result<(u64, u64), BridgeError> {
        let ctrl = arena.control_block();
        if ctrl.is_revoked() {
            self.active_lease = None;
            self.stats.revocations_observed += 1;
            return Err(BridgeError::ArenaRevoked);
        }
        let gen = ctrl.revocation_generation();
        if let Some(prev_gen) = self.last_generation {
            if gen < prev_gen {
                return Err(BridgeError::GenerationRegressed {
                    last_generation: prev_gen,
                    received_generation: gen,
                });
            }
            if gen > prev_gen {
                self.active_lease = None;
                return Err(BridgeError::GenerationChanged {
                    expected: prev_gen,
                    found: gen,
                });
            }
        }
        let epoch = ctrl.published_epoch();
        if epoch == 0 {
            return Err(BridgeError::Unpublished);
        }
        if epoch < self.last_epoch {
            self.stats.epoch_regressions_rejected += 1;
            return Err(BridgeError::EpochRegressed {
                last_epoch: self.last_epoch,
                received_epoch: epoch,
            });
        }
        Ok((gen, epoch))
    }

    /// Acquires a validated, RAII-guarded [`ScopedPresentationFrame`] from `arena`
    /// if a strictly newer epoch has been published. Returns `Ok(None)` when unchanged.
    ///
    /// Dropping the returned [`ScopedPresentationFrame`] immediately releases the
    /// underlying [`SlideFrameLease`].
    pub fn acquire_scoped(
        &mut self,
        arena: &PresentationArena,
    ) -> Result<Option<ScopedPresentationFrame>, BridgeError> {
        let (gen, cur_epoch) = self.check_arena_session(arena)?;
        if cur_epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(None);
        }
        let lease = arena.acquire_front()?;
        let desc = match validate_lease(&lease, self.config.verify_integrity) {
            Ok(d) => d,
            Err(e @ BridgeError::IntegrityMismatch { .. }) => {
                self.stats.integrity_failures += 1;
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if desc.epoch < self.last_epoch {
            self.stats.epoch_regressions_rejected += 1;
            return Err(BridgeError::EpochRegressed {
                last_epoch: self.last_epoch,
                received_epoch: desc.epoch,
            });
        }
        if desc.epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(None);
        }

        self.last_generation = Some(gen);
        self.last_epoch = desc.epoch;
        self.last_descriptor = Some(desc);
        self.stats.frames_ingested += 1;
        self.stats.last_epoch = desc.epoch;
        self.stats.last_slot_index = Some(lease.slot_index());
        self.stats.last_buffer_ptr_addr = lease.buffer_ptr_addr();
        Ok(Some(ScopedPresentationFrame { lease }))
    }

    /// Polls `arena` and bridges any strictly newer RO-sealed slide frame into `bank`
    /// and submits matching scene-switch triggers onto `endpoint` (without draining
    /// `endpoint`, allowing cross-PD consumers to drain and inspect completions).
    pub fn sync_to_bank_and_endpoint(
        &mut self,
        arena: &PresentationArena,
        bank: &mut RoFrameBank,
        endpoint: &mut SasosControlEndpoint,
    ) -> Result<BridgeSyncOutcome, BridgeError> {
        let (gen, cur_epoch) = self.check_arena_session(arena)?;
        if cur_epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(BridgeSyncOutcome::Unchanged { epoch: cur_epoch });
        }
        let lease = arena.acquire_front()?;
        let desc = match validate_lease(&lease, self.config.verify_integrity) {
            Ok(d) => d,
            Err(e @ BridgeError::IntegrityMismatch { .. }) => {
                self.stats.integrity_failures += 1;
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if desc.epoch < self.last_epoch {
            self.stats.epoch_regressions_rejected += 1;
            return Err(BridgeError::EpochRegressed {
                last_epoch: self.last_epoch,
                received_epoch: desc.epoch,
            });
        }
        if desc.epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(BridgeSyncOutcome::Unchanged { epoch: desc.epoch });
        }

        let arena_buffer_ptr = lease.buffer_ptr_addr();
        let frame_bank_handle = if self.config.mirror_to_frame_bank {
            let handle = publish_lease_to_frame_bank(&lease, bank)?;
            self.stats.bank_publications += 1;
            self.stats.last_frame_bank_seq = handle.descriptor.sequence;
            Some(handle)
        } else {
            None
        };

        let triggered_switches = self.submit_matching_triggers(&desc, endpoint)?;

        self.commit_ingested_state(lease, desc, Some(gen), arena_buffer_ptr);

        Ok(BridgeSyncOutcome::Ingested {
            descriptor: desc,
            arena_buffer_ptr,
            frame_bank_handle,
            triggered_switches,
            dispatched_control_cmds: 0,
        })
    }

    /// End-to-end sync from `arena` into [`CabaretStudio`]:
    /// 1. Acquires a zero-copy RAII [`SlideFrameLease`] from `arena`.
    /// 2. Enforces O(1) revocation, `PKRU` RO-seal, BLAKE3/FNV-1a integrity, and epoch monotonicity.
    /// 3. Decodes pixels directly into `studio.presentation_fb_cache` and (if enabled) mirrors into
    ///    `studio.presentation_frame_bank` (`RoFrameBank`).
    /// 4. Evaluates configured [`SlideSceneTrigger`] rules, submits matching scene-switch commands
    ///    onto `studio.sasos_control`, drains the ring, and verifies completion replies.
    /// 5. Pins the new RAII lease (atomically releasing the previous slot's lease on swap).
    pub fn sync_to_studio(
        &mut self,
        arena: &PresentationArena,
        studio: &mut CabaretStudio,
    ) -> Result<BridgeSyncOutcome, BridgeError> {
        let (gen, cur_epoch) = self.check_arena_session(arena)?;
        if cur_epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(BridgeSyncOutcome::Unchanged { epoch: cur_epoch });
        }
        let lease = arena.acquire_front()?;
        self.ingest_lease_internal(lease, Some(gen), studio)
    }

    /// Ingests an already-acquired [`SlideFrameLease`] directly into [`CabaretStudio`],
    /// applying the exact same RO-seal, integrity, epoch monotonicity, `RoFrameBank` /
    /// compositor wiring, and `SasosControlEndpoint` trigger pipeline.
    pub fn ingest_lease_into_studio(
        &mut self,
        lease: SlideFrameLease,
        studio: &mut CabaretStudio,
    ) -> Result<BridgeSyncOutcome, BridgeError> {
        self.ingest_lease_internal(lease, None, studio)
    }

    /// Re-decodes the currently pinned RAII [`SlideFrameLease`] directly into
    /// `studio.presentation_fb_cache` with zero copies, rejecting revoked leases.
    pub fn composite_active_into_studio(
        &self,
        studio: &mut CabaretStudio,
    ) -> Result<SlideFrameDescriptor, BridgeError> {
        let lease = self.active_lease.as_ref().ok_or(BridgeError::NoActiveLease)?;
        let desc = validate_lease(lease, false)?;
        decode_lease_into_frame_buffer(lease, &mut studio.presentation_fb_cache)?;
        studio.apply_presentation_bridge_meta(desc.slide_index, desc.step_index, desc.epoch, false);
        Ok(desc)
    }

    fn ingest_lease_internal(
        &mut self,
        lease: SlideFrameLease,
        generation: Option<u64>,
        studio: &mut CabaretStudio,
    ) -> Result<BridgeSyncOutcome, BridgeError> {
        let desc = match validate_lease(&lease, self.config.verify_integrity) {
            Ok(d) => d,
            Err(e @ BridgeError::IntegrityMismatch { .. }) => {
                self.stats.integrity_failures += 1;
                return Err(e);
            }
            Err(e @ BridgeError::LeaseRevoked) => {
                self.stats.revocations_observed += 1;
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if desc.epoch == 0 {
            return Err(BridgeError::Unpublished);
        }
        if desc.epoch < self.last_epoch {
            self.stats.epoch_regressions_rejected += 1;
            return Err(BridgeError::EpochRegressed {
                last_epoch: self.last_epoch,
                received_epoch: desc.epoch,
            });
        }
        if desc.epoch == self.last_epoch {
            self.stats.unchanged_polls += 1;
            return Ok(BridgeSyncOutcome::Unchanged { epoch: desc.epoch });
        }

        let arena_buffer_ptr = lease.buffer_ptr_addr();

        // 1. Direct zero-copy decode into Cabaret compositor frame cache.
        decode_lease_into_frame_buffer(&lease, &mut studio.presentation_fb_cache)?;

        // 2. Optional RO-sealed RoFrameBank mirror for frame-ring consumers & render pipeline.
        let frame_bank_handle = if self.config.mirror_to_frame_bank {
            let handle = publish_lease_to_frame_bank(&lease, &mut studio.presentation_frame_bank)?;
            self.stats.bank_publications += 1;
            self.stats.last_frame_bank_seq = handle.descriptor.sequence;
            Some(handle)
        } else {
            None
        };

        // 3. Synchronize Cabaret scene metadata & mark external presentation bridge active.
        studio.apply_presentation_bridge_meta(
            desc.slide_index,
            desc.step_index,
            desc.epoch,
            frame_bank_handle.is_some(),
        );

        // 4. Evaluate scene-switch triggers and dispatch via SasosControlEndpoint.
        let mut triggered_switches =
            self.submit_matching_triggers(&desc, &mut studio.sasos_control)?;
        let dispatched_control_cmds = if triggered_switches.is_empty() {
            0
        } else {
            let count = drain_sasos_control_ring(studio);
            self.stats.scene_switches_dispatched += count as u64;
            // Drain completion responses matching our submitted correlation IDs so the
            // completion ring never fills across long live broadcasts.
            while let Ok(Some((resp_desc, reply))) = studio.sasos_control.poll_response() {
                if let SasosControlReply::Obs(obs_resp) = reply {
                    for sw in &mut triggered_switches {
                        if sw.correlation_ids.contains(&resp_desc.correlation_id) {
                            sw.responses.push(obs_resp.clone());
                            break;
                        }
                    }
                }
            }
            count
        };

        // 5. Commit monotonic high-water mark & atomically swap RAII active lease.
        self.commit_ingested_state(lease, desc, generation, arena_buffer_ptr);

        Ok(BridgeSyncOutcome::Ingested {
            descriptor: desc,
            arena_buffer_ptr,
            frame_bank_handle,
            triggered_switches,
            dispatched_control_cmds,
        })
    }

    fn alloc_correlation_id(&mut self) -> u64 {
        let id = self.next_correlation_id;
        self.next_correlation_id = self.next_correlation_id.wrapping_add(1).max(1);
        id
    }

    fn submit_matching_triggers(
        &mut self,
        desc: &SlideFrameDescriptor,
        endpoint: &mut SasosControlEndpoint,
    ) -> Result<Vec<TriggeredSceneSwitch>, BridgeError> {
        let prev = self.last_descriptor.as_ref();
        let matched: Vec<(u32, SceneSwitchTarget)> = self
            .triggers
            .iter()
            .filter(|rule| rule.matches(desc, prev))
            .map(|rule| (rule.rule_id, rule.target.clone()))
            .collect();

        let mut submitted = Vec::with_capacity(matched.len());
        for (rule_id, target) in matched {
            let mut corr_ids = Vec::new();
            match &target {
                SceneSwitchTarget::Program(scene_name) => {
                    let cid = self.alloc_correlation_id();
                    endpoint.submit_obs_request(
                        cid,
                        &ObsRequest::SetCurrentProgramScene {
                            scene_name: scene_name.clone(),
                        },
                    )?;
                    corr_ids.push(cid);
                    self.stats.scene_switches_submitted += 1;
                }
                SceneSwitchTarget::Preview {
                    scene_name,
                    trigger_take,
                } => {
                    let cid_prev = self.alloc_correlation_id();
                    endpoint.submit_obs_request(
                        cid_prev,
                        &ObsRequest::SetCurrentPreviewScene {
                            scene_name: scene_name.clone(),
                        },
                    )?;
                    corr_ids.push(cid_prev);
                    self.stats.scene_switches_submitted += 1;
                    if *trigger_take {
                        let cid_take = self.alloc_correlation_id();
                        endpoint.submit_obs_request(
                            cid_take,
                            &ObsRequest::TriggerStudioModeTransition,
                        )?;
                        corr_ids.push(cid_take);
                        self.stats.scene_switches_submitted += 1;
                    }
                }
            }
            submitted.push(TriggeredSceneSwitch {
                rule_id,
                correlation_ids: corr_ids,
                target,
                slide_index: desc.slide_index,
                step_index: desc.step_index,
                epoch: desc.epoch,
                responses: Vec::new(),
            });
        }
        Ok(submitted)
    }

    fn commit_ingested_state(
        &mut self,
        lease: SlideFrameLease,
        desc: SlideFrameDescriptor,
        generation: Option<u64>,
        arena_buffer_ptr: usize,
    ) {
        if let Some(gen) = generation {
            self.last_generation = Some(gen);
        }
        let slot_index = lease.slot_index();
        self.last_epoch = desc.epoch;
        self.last_descriptor = Some(desc);
        self.stats.frames_ingested += 1;
        self.stats.last_epoch = desc.epoch;
        self.stats.last_slot_index = Some(slot_index);
        self.stats.last_buffer_ptr_addr = arena_buffer_ptr;

        if self.config.retain_active_lease {
            // Atomically replaces the previous slot's SlideFrameLease, dropping it via RAII.
            self.active_lease = Some(lease);
        } else {
            self.active_lease = None;
            drop(lease);
        }
    }
}
