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
