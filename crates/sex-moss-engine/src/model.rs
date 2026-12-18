// SPDX-License-Identifier: GPL-3.0-only
//! MOSS-TTS model architecture specifications, quantization policies, VRAM
//! budgeting, and Residual Vector Quantization (RVQ) quality profiles.

/// Supported MOSS-TTS model architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MossModelArch {
    /// MOSS-TTS Local v1.5:
    /// - Qwen3-4B backbone (36 layers, hidden=2560, GQA 32Q/8KV, head_dim=128)
    /// - 200M Local Transformer for acoustic codebook refinement
    /// - 12-codebook 48 kHz stereo CAT-v2 vocoder at 12.5 Hz frame rate (80 ms / 3840 frames)
    LocalV15,
    /// MOSS-TTS Delay v1.5:
    /// - Qwen3-8B backbone (36 layers, hidden=4096, GQA 32Q/8KV, head_dim=128)
    /// - 33 parallel prediction heads
    /// - 32-codebook 24 kHz mono CAT-v1 vocoder at 12.5 Hz frame rate (80 ms / 1920 frames)
    DelayV15,
    /// MOSS-TTS VoiceGenerator (prompted speaker timbre synthesis):
    /// - Qwen3-4B backbone (36 layers, hidden=2560, GQA 32Q/8KV, head_dim=128)
    /// - 8-codebook 24 kHz mono CAT-v1 vocoder at 12.5 Hz frame rate (80 ms / 1920 frames)
    VoiceGenerator,
}

/// Static architectural constants for a [`MossModelArch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub layers: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub parallel_heads: u32,
    pub backbone_params: u64,
    pub local_transformer_params: u64,
    pub vocoder_params: u64,
    pub max_codebooks: u8,
    pub sample_rate_hz: u32,
    pub channels: u8,
    /// Frame rate in tenths of Hz (`125` == 12.5 Hz == 80 ms per frame).
    pub frame_rate_tenths_hz: u32,
    /// PCM frames per channel emitted for each 80 ms acoustic frame
    /// (`3840` @ 48 kHz, `1920` @ 24 kHz).
    pub samples_per_frame_per_channel: u32,
}

impl MossModelArch {
    /// Return the exact architectural specification for this MOSS-TTS variant.
    pub const fn spec(self) -> ModelSpec {
        match self {
            Self::LocalV15 => ModelSpec {
                layers: 36,
                hidden_dim: 2560,
                intermediate_dim: 9728,
                q_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                parallel_heads: 1,
                backbone_params: 4_000_000_000,
                local_transformer_params: 200_000_000,
                vocoder_params: 180_000_000,
                max_codebooks: 12,
                sample_rate_hz: 48_000,
                channels: 2,
                frame_rate_tenths_hz: 125,
                samples_per_frame_per_channel: 3_840,
            },
            Self::DelayV15 => ModelSpec {
                layers: 36,
                hidden_dim: 4096,
                intermediate_dim: 12288,
                q_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                parallel_heads: 33,
                backbone_params: 8_000_000_000,
                local_transformer_params: 0,
                vocoder_params: 160_000_000,
                max_codebooks: 32,
                sample_rate_hz: 24_000,
                channels: 1,
                frame_rate_tenths_hz: 125,
                samples_per_frame_per_channel: 1_920,
            },
            Self::VoiceGenerator => ModelSpec {
                layers: 36,
                hidden_dim: 2560,
                intermediate_dim: 9728,
                q_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                parallel_heads: 9,
                backbone_params: 4_000_000_000,
                local_transformer_params: 120_000_000,
                vocoder_params: 160_000_000,
                max_codebooks: 8,
                sample_rate_hz: 24_000,
                channels: 1,
                frame_rate_tenths_hz: 125,
                samples_per_frame_per_channel: 1_920,
            },
        }
    }

    /// Bytes of FP16 KV-cache required per single context token/frame across
    /// all layers (`layers * 2(K+V) * kv_heads * head_dim * 2 bytes`).
    pub const fn kv_bytes_per_frame(self) -> u64 {
        let s = self.spec();
        (s.layers as u64) * 2 * (s.kv_heads as u64) * (s.head_dim as u64) * 2
    }

    /// Total interleaved `f32` PCM samples emitted per 80 ms frame across all channels.
    pub const fn interleaved_samples_per_frame(self) -> usize {
        let s = self.spec();
        (s.samples_per_frame_per_channel as usize) * (s.channels as usize)
    }
}

/// Weight quantization policy balancing fidelity and VRAM footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantPolicy {
    /// Q4_K_M (~4.85 bpw) for the Qwen3 backbone + FP16 for the Local Transformer,
    /// RVQ heads, and CAT vocoder. Fits `LocalV15` comfortably in 8 GiB VRAM
    /// (e.g. RTX 3070) while preserving studio acoustic clarity.
    HybridQ4kFp16,
    /// Q4_K_M across backbone, local transformer, and vocoder (minimum VRAM).
    AllQ4k,
    /// Full FP16 weights across every component (for 16+ GiB / Strix Halo unified RAM).
    AllFp16,
}

/// Effective bytes for `params` weights stored in GGUF `Q4_K_M` format.
///
/// A Q4_K super-block encodes 256 weights in 144 bytes (4.5 bpw); Q4_K_M mixes
/// Q6_K on attention/output tensors for an effective average of ~4.85 bpw
/// (`155` bytes per 256 weights).
pub const fn q4km_bytes(params: u64) -> u64 {
    let blocks = params.div_ceil(256);
    blocks.saturating_mul(155)
}

/// Effective bytes for `params` weights stored in IEEE FP16 (2 bytes/weight).
pub const fn fp16_bytes(params: u64) -> u64 {
    params.saturating_mul(2)
}

/// Exact VRAM footprint breakdown for a MOSS-TTS configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudget {
    pub backbone_bytes: u64,
    pub local_transformer_bytes: u64,
    pub vocoder_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

impl VramBudget {
    /// Fixed scratchpad, QMD/pushbuffer ring, and double-buffered audio staging
    /// budget (256 MiB for 4B-class models, 384 MiB for 8B-class models).
    pub const fn estimate_scratch_bytes(arch: MossModelArch) -> u64 {
        match arch {
            MossModelArch::LocalV15 | MossModelArch::VoiceGenerator => 256 * 1024 * 1024,
            MossModelArch::DelayV15 => 384 * 1024 * 1024,
        }
    }

    /// Compute the exact VRAM budget for `(arch, quant, max_context_frames)`.
    pub const fn calculate(
        arch: MossModelArch,
        quant: QuantPolicy,
        max_context_frames: u32,
    ) -> Self {
        let s = arch.spec();
        let (backbone_bytes, local_transformer_bytes, vocoder_bytes) = match quant {
            QuantPolicy::HybridQ4kFp16 => (
                q4km_bytes(s.backbone_params),
                fp16_bytes(s.local_transformer_params),
                fp16_bytes(s.vocoder_params),
            ),
            QuantPolicy::AllQ4k => (
                q4km_bytes(s.backbone_params),
                q4km_bytes(s.local_transformer_params),
                q4km_bytes(s.vocoder_params),
            ),
            QuantPolicy::AllFp16 => (
                fp16_bytes(s.backbone_params),
                fp16_bytes(s.local_transformer_params),
                fp16_bytes(s.vocoder_params),
            ),
        };
        let kv_cache_bytes = arch.kv_bytes_per_frame().saturating_mul(max_context_frames as u64);
        let scratch_bytes = Self::estimate_scratch_bytes(arch);
        Self {
            backbone_bytes,
            local_transformer_bytes,
            vocoder_bytes,
            kv_cache_bytes,
            scratch_bytes,
        }
    }

    /// Total static weights (backbone + local transformer + vocoder) in bytes.
    pub const fn static_weight_bytes(&self) -> u64 {
        self.backbone_bytes
            .saturating_add(self.local_transformer_bytes)
            .saturating_add(self.vocoder_bytes)
    }

    /// Total VRAM required in bytes (weights + KV-cache + scratch).
    pub const fn total_bytes(&self) -> u64 {
        self.static_weight_bytes()
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }

    /// Returns `true` if `total_bytes() <= vram_bytes`.
    pub const fn fits_in_vram(&self, vram_bytes: u64) -> bool {
        self.total_bytes() <= vram_bytes
    }

    /// Remaining VRAM headroom in bytes (saturates at 0 if over budget).
    pub const fn headroom_bytes(&self, vram_bytes: u64) -> u64 {
        vram_bytes.saturating_sub(self.total_bytes())
    }

    /// Compute the maximum number of FP16 KV-cache context frames that fit
    /// inside `vram_bytes` after accounting for weights and scratch buffers.
    pub const fn max_context_frames_for_vram(
        arch: MossModelArch,
        quant: QuantPolicy,
        vram_bytes: u64,
    ) -> u32 {
        let base = Self::calculate(arch, quant, 0);
        let base_bytes = base.total_bytes();
        if base_bytes >= vram_bytes {
            return 0;
        }
        let avail = vram_bytes - base_bytes;
        let per_frame = arch.kv_bytes_per_frame();
        if per_frame == 0 {
            return 0;
        }
        let frames = avail / per_frame;
        if frames > u32::MAX as u64 {
            u32::MAX
        } else {
            frames as u32
        }
    }
}

/// Residual Vector Quantization (RVQ) codebook depth profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RvqProfile {
    /// 4 codebooks — ultra-fast live preview and timeline scrubbing.
    Draft,
    /// 8 codebooks — balanced latency and voice naturalness.
    Balanced,
    /// Full studio depth (12 codebooks on `LocalV15`, 32 on `DelayV15`, 8 on `VoiceGenerator`).
    Studio,
}

impl RvqProfile {
    /// Resolve the active codebook count, clamped to `arch.spec().max_codebooks`.
    pub const fn effective_codebooks(self, arch: MossModelArch) -> u8 {
        let max_cb = arch.spec().max_codebooks;
        let requested = match self {
            Self::Draft => 4,
            Self::Balanced => 8,
            Self::Studio => max_cb,
        };
        if requested > max_cb {
            max_cb
        } else {
            requested
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_8: u64 = 8 * 1024 * 1024 * 1024;
    const GIB_16: u64 = 16 * 1024 * 1024 * 1024;

    #[test]
    fn local_v15_hybrid_fits_in_8gib_rtx3070_with_generous_kv_headroom() {
        let budget = VramBudget::calculate(MossModelArch::LocalV15, QuantPolicy::HybridQ4kFp16, 4096);
        assert!(
            budget.fits_in_vram(GIB_8),
            "LocalV15 HybridQ4kFp16 must fit 8 GiB, got {} bytes",
            budget.total_bytes()
        );
        // Should have > 3.5 GiB headroom even with 4096 KV-cache frames (~327 seconds of audio!).
        assert!(budget.headroom_bytes(GIB_8) > 3 * 1024 * 1024 * 1024);

        // Max context frames on 8 GiB should be well over 20,000 frames.
        let max_ctx = VramBudget::max_context_frames_for_vram(
            MossModelArch::LocalV15,
            QuantPolicy::HybridQ4kFp16,
            GIB_8,
        );
        assert!(max_ctx > 20_000, "expected >20k KV frames headroom, got {max_ctx}");
    }

    #[test]
    fn local_v15_all_fp16_exceeds_8gib_but_fits_16gib() {
        let budget = VramBudget::calculate(MossModelArch::LocalV15, QuantPolicy::AllFp16, 2048);
        assert!(!budget.fits_in_vram(GIB_8));
        assert_eq!(budget.headroom_bytes(GIB_8), 0);
        assert!(budget.fits_in_vram(GIB_16));
    }

    #[test]
    fn delay_v15_specs_and_rvq_clamping() {
        let spec = MossModelArch::DelayV15.spec();
        assert_eq!(spec.layers, 36);
        assert_eq!(spec.hidden_dim, 4096);
        assert_eq!(spec.parallel_heads, 33);
        assert_eq!(spec.max_codebooks, 32);
        assert_eq!(spec.sample_rate_hz, 24_000);
        assert_eq!(spec.samples_per_frame_per_channel, 1920);

        assert_eq!(RvqProfile::Draft.effective_codebooks(MossModelArch::DelayV15), 4);
        assert_eq!(RvqProfile::Balanced.effective_codebooks(MossModelArch::DelayV15), 8);
        assert_eq!(RvqProfile::Studio.effective_codebooks(MossModelArch::DelayV15), 32);

        assert_eq!(RvqProfile::Draft.effective_codebooks(MossModelArch::LocalV15), 4);
        assert_eq!(RvqProfile::Balanced.effective_codebooks(MossModelArch::LocalV15), 8);
        assert_eq!(RvqProfile::Studio.effective_codebooks(MossModelArch::LocalV15), 12);

        assert_eq!(RvqProfile::Studio.effective_codebooks(MossModelArch::VoiceGenerator), 8);
    }

    #[test]
    fn local_v15_stereo_48khz_frame_geometry() {
        let spec = MossModelArch::LocalV15.spec();
        assert_eq!(spec.layers, 36);
        assert_eq!(spec.hidden_dim, 2560);
        assert_eq!(spec.q_heads, 32);
        assert_eq!(spec.kv_heads, 8);
        assert_eq!(spec.sample_rate_hz, 48_000);
        assert_eq!(spec.channels, 2);
        assert_eq!(spec.samples_per_frame_per_channel, 3840);
        assert_eq!(MossModelArch::LocalV15.interleaved_samples_per_frame(), 7680);
    }
}
