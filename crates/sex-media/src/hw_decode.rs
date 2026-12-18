// SPDX-License-Identifier: GPL-3.0-only
//! Honest hardware video decode capability probing & fast zero-alloc NV12->RGBA/BGR0
//! surface conversion for `sex-media`.
//!
//! Never mislabels software decoding as Intel Quick Sync or NVIDIA NVDEC:
//! ring-3 callers without a verified VDBox/NVDEC hardware lease receive
//! [`HwDecodeBackend::SoftwareFallback`].

pub use sex_scanout_pacing::{
    nv12_downscale_2x2_to_pixel, nv12_to_bgr0_fast, nv12_to_rgba_fast, HwDecodeBackend,
    HwDecodeProbe, CODEC_AV1, CODEC_H264, CODEC_HEVC, CODEC_VP8, CODEC_VP9,
};

/// Per-frame hardware decode hang threshold before seamlessly falling back to software decode.
pub const HW_DECODE_HANG_BUDGET_US: u64 = 250_000;

/// Safe hardware-decode runtime gate enforcing:
/// 1. Software fallback as the unconditional default until an x17-validated probe succeeds.
/// 2. Immediate, non-fatal fallback to software decoding on any hardware decode error or hang.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwDecodeGate {
    pub active: HwDecodeProbe,
    pub x17_validated: bool,
    pub fallback_count: u32,
}

impl HwDecodeGate {
    /// Default software decoder path (used unless an explicit x17-validated HW probe succeeds).
    pub const fn default_software() -> Self {
        Self {
            active: probe_hw_decode(),
            x17_validated: false,
            fallback_count: 0,
        }
    }

    /// Select hardware decode ONLY when both `probe.hw_available` and `x17_validated` hold;
    /// otherwise stays strictly on [`HwDecodeBackend::SoftwareFallback`].
    pub const fn select(probe: HwDecodeProbe, x17_validated: bool) -> Self {
        if probe.hw_available && x17_validated {
            Self {
                active: probe,
                x17_validated: true,
                fallback_count: 0,
            }
        } else {
            Self {
                active: HwDecodeProbe::software_fallback(if !x17_validated {
                    "hw_decode_requires_x17_validation"
                } else {
                    probe.reason
                }),
                x17_validated: false,
                fallback_count: 0,
            }
        }
    }

    /// Seamlessly fall back to software decode when a hardware decoder fails or is not ready.
    pub fn on_decode_error(&mut self, reason: &'static str) -> bool {
        if self.active.backend.is_hardware() {
            self.active = HwDecodeProbe::software_fallback(reason);
            self.fallback_count = self.fallback_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Seamlessly fall back to software decode if a hardware decode frame exceeds `budget_us`.
    pub fn check_decode_hang(&mut self, elapsed_us: u64, budget_us: u64) -> bool {
        if elapsed_us > budget_us {
            self.on_decode_error("hw_decode_hang_fallback")
        } else {
            false
        }
    }
}

impl Default for HwDecodeGate {
    fn default() -> Self {
        Self::default_software()
    }
}

/// Probe the current ring-3 media execution environment.
///
/// Ring-3 programs decode through FFmpeg inside their own confinement unless a
/// hardware VDBox/NVDEC decode lease is bound; this probe honestly reports
/// [`HwDecodeBackend::SoftwareFallback`].
pub const fn probe_hw_decode() -> HwDecodeProbe {
    HwDecodeProbe::software_fallback("ring3_ffmpeg_software_fallback")
}

/// Construct an honest probe from Intel Quick Sync VDBox (`crates/sex-gpu-intel`)
/// hardware capability readout.
pub const fn from_intel_vdbox(
    available: bool,
    avc: bool,
    hevc: bool,
    vp9: bool,
    av1: bool,
) -> HwDecodeProbe {
    if !available {
        return HwDecodeProbe::software_fallback("intel_vdbox_unavailable");
    }
    let mut mask = 0u32;
    if avc {
        mask |= CODEC_H264;
    }
    if hevc {
        mask |= CODEC_HEVC;
    }
    if vp9 {
        mask |= CODEC_VP9;
    }
    if av1 {
        mask |= CODEC_AV1;
    }
    HwDecodeProbe::intel_vdbox(mask, "intel_vdbox_gen12_vcs0")
}

/// Construct an honest probe from NVIDIA NVDEC (`crates/sex-gpu-nv`)
/// R535 device class capability readout (`0xC7B0` / `0xC4B0`).
pub const fn from_nvidia_nvdec(available: bool, supports_av1: bool) -> HwDecodeProbe {
    if !available {
        return HwDecodeProbe::software_fallback("nvidia_nvdec_unavailable");
    }
    let mut mask = CODEC_H264 | CODEC_HEVC | CODEC_VP8 | CODEC_VP9;
    if supports_av1 {
        mask |= CODEC_AV1;
    }
    HwDecodeProbe::nvidia_nvdec(mask, "nvidia_nvdec_c7b0")
}

/// Borrowed NV12 (8-bit 4:2:0 semi-planar Y + interleaved UV) surface produced by
/// VDBox, NVDEC, or FFmpeg software decode.
pub struct Nv12FrameView<'a> {
    pub y_plane: &'a [u8],
    pub y_stride: usize,
    pub uv_plane: &'a [u8],
    pub uv_stride: usize,
    pub width: usize,
    pub height: usize,
}

impl<'a> Nv12FrameView<'a> {
    /// Convert this NV12 frame directly into pre-allocated `0x00RRGGBB` scanout pixels.
    pub fn convert_to_bgr0(&self, dst: &mut [u32], dst_stride: usize) {
        nv12_to_bgr0_fast(
            self.y_plane,
            self.y_stride,
            self.uv_plane,
            self.uv_stride,
            self.width,
            self.height,
            dst,
            dst_stride,
        );
    }

    /// Convert this NV12 frame directly into opaque `0xFFRRGGBB` pixels.
    pub fn convert_to_rgba(&self, dst: &mut [u32], dst_stride: usize) {
        nv12_to_rgba_fast(
            self.y_plane,
            self.y_stride,
            self.uv_plane,
            self.uv_stride,
            self.width,
            self.height,
            dst,
            dst_stride,
        );
    }

    /// Fused 2x2 downscale + BT.709 NV12 -> BGR0 (e.g. `3840x2160` -> `1920x1080`).
    pub fn downscale_2x2_to_bgr0(&self, dst: &mut [u32], dst_stride: usize) {
        nv12_downscale_2x2_to_pixel(
            self.y_plane,
            self.y_stride,
            self.uv_plane,
            self.uv_stride,
            self.width,
            self.height,
            dst,
            dst_stride,
            0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_software_and_falls_back_on_error_or_hang() {
        // Default must unconditionally use software decode.
        let def = HwDecodeGate::default_software();
        assert_eq!(def.active.backend, HwDecodeBackend::SoftwareFallback);
        assert!(!def.active.hw_available);
        assert!(!def.x17_validated);

        // Even a positive VDBox probe MUST stay on software decode unless x17 validation holds.
        let vdbox = from_intel_vdbox(true, true, true, true, true);
        let unvalidated = HwDecodeGate::select(vdbox, false);
        assert_eq!(unvalidated.active.backend, HwDecodeBackend::SoftwareFallback);
        assert!(!unvalidated.active.hw_available);

        // Once x17-validated, VDBox can be armed, and seamlessly falls back on decode error or hang.
        let mut active = HwDecodeGate::select(vdbox, true);
        assert_eq!(active.active.backend, HwDecodeBackend::IntelQuickSyncVdbox);
        assert!(active.on_decode_error("vdbox_slice_err"));
        assert_eq!(active.active.backend, HwDecodeBackend::SoftwareFallback);
        assert_eq!(active.fallback_count, 1);

        let mut hang_gate = HwDecodeGate::select(vdbox, true);
        assert!(!hang_gate.check_decode_hang(10_000, HW_DECODE_HANG_BUDGET_US));
        assert!(hang_gate.check_decode_hang(HW_DECODE_HANG_BUDGET_US + 1, HW_DECODE_HANG_BUDGET_US));
        assert_eq!(hang_gate.active.backend, HwDecodeBackend::SoftwareFallback);
        assert_eq!(hang_gate.fallback_count, 1);
    }
}
