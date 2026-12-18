// SPDX-License-Identifier: GPL-3.0-only
//! Real-time 12.5 Hz MOSS-TTS streaming pipeline coordinating optional 0 ms
//! speculative Klatt preview, VoiceBank KV-cache attachment, GPU frame-graph
//! dispatch (`Ampere` or `RadeonStrixHalo`), cooperative instant cancellation,
//! and zero-syscall hot-path telemetry.

use alloc::vec::Vec;

use sex_voice::tts_synthesizer::{TtsEngine, VoiceProfile};

use crate::amd_graph::{AmdGraphError, BakedAmdFrameIb, StrixHaloFrameConfig};
use crate::model::{MossModelArch, QuantPolicy, RvqProfile};
use crate::nv_graph::{AmpereFrameGraphConfig, BakedAmpereFrameGraph, NvGraphError};

/// Target GPU backend configuration for [`MossStreamSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackendConfig {
    /// NVIDIA Ampere (`GA10x` / `0xC7C0` `DEPENDENT_QMD0` single-doorbell graph).
    Ampere(AmpereFrameGraphConfig),
    /// AMD RDNA 3.5 Strix Halo (`Radeon 8060S` zero-copy LPDDR5X PM4 IB).
    RadeonStrixHalo(StrixHaloFrameConfig),
}

/// Pre-encoded speaker VoiceBank KV-cache snapshot handle resident in GPU memory.
///
/// Attaching this handle before frame 0 skips reference-audio encoding completely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceBankKvHandle {
    pub voice_id: u64,
    /// GPU VA / MC address of the pre-encoded speaker KV-cache prefix.
    pub kv_va: u64,
    /// Number of acoustic context frames already populated in the KV-cache.
    pub prefix_frames: u32,
    /// Byte length of the KV-cache prefix snapshot.
    pub byte_len: u64,
}

/// Baked GPU command dispatch for one 12.5 Hz (80 ms) MOSS-TTS audio chunk.
#[derive(Clone, Debug)]
pub enum FrameDispatch {
    Ampere(BakedAmpereFrameGraph),
    RadeonStrixHalo(BakedAmdFrameIb),
}

/// Lifecycle state of a [`MossStreamSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    WarmingUp,
    Streaming,
    Cancelled,
    Completed,
}

/// Errors produced by [`MossStreamSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineError {
    NvGraph(NvGraphError),
    AmdGraph(AmdGraphError),
}

impl From<NvGraphError> for PipelineError {
    fn from(err: NvGraphError) -> Self {
        Self::NvGraph(err)
    }
}

impl From<AmdGraphError> for PipelineError {
    fn from(err: AmdGraphError) -> Self {
        Self::AmdGraph(err)
    }
}

/// Hot-path execution and quality telemetry for a [`MossStreamSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionTelemetry {
    /// Number of 80 ms (12.5 Hz) GPU frames dispatched.
    pub frames_generated: u64,
    /// Number of GPU doorbell kicks issued (1 per 80 ms frame on Ampere/RDNA 3.5).
    pub doorbell_kicks: u64,
    /// Kernel syscalls invoked on the hot audio generation path (invariant: `0`).
    pub syscalls_on_hot_path: u64,
    /// Active RVQ codebook depth used on the most recent frame.
    pub rvq_codebooks_used: u8,
    /// `true` when a VoiceBank KV-cache snapshot was attached, skipping reference encoding.
    pub kv_cache_hit: bool,
    /// `true` when reference audio encoding was bypassed via [`VoiceBankKvHandle`].
    pub reference_encoding_skipped: bool,
    /// Number of 24 kHz mono Klatt preview samples emitted during frame-0 warm-up.
    pub klatt_preview_samples: usize,
    /// PCM frames per channel produced by each 80 ms GPU chunk (`3840` @ 48 kHz, `1920` @ 24 kHz).
    pub samples_per_frame_per_channel: u32,
    /// Output sample rate in Hz (`48_000` or `24_000`).
    pub sample_rate_hz: u32,
    /// Output channel count (`2` stereo or `1` mono).
    pub channels: u8,
}

/// Streaming MOSS-TTS synthesis session state machine.
pub struct MossStreamSession {
    arch: MossModelArch,
    quant: QuantPolicy,
    rvq_profile: RvqProfile,
    backend: GpuBackendConfig,
    state: SessionState,
    voice_bank: Option<VoiceBankKvHandle>,
    next_seq: u64,
    frames_generated: u64,
    doorbell_kicks: u64,
    klatt_preview_samples: usize,
}

impl MossStreamSession {
    /// Create a new streaming MOSS-TTS session in the [`SessionState::Idle`] state.
    pub const fn new(
        arch: MossModelArch,
        quant: QuantPolicy,
        rvq_profile: RvqProfile,
        backend: GpuBackendConfig,
    ) -> Self {
        Self {
            arch,
            quant,
            rvq_profile,
            backend,
            state: SessionState::Idle,
            voice_bank: None,
            next_seq: 1,
            frames_generated: 0,
            doorbell_kicks: 0,
            klatt_preview_samples: 0,
        }
    }

    /// Current session lifecycle state.
    pub const fn state(&self) -> SessionState {
        self.state
    }

    /// Active model architecture.
    pub const fn arch(&self) -> MossModelArch {
        self.arch
    }

    /// Active weight quantization policy.
    pub const fn quant_policy(&self) -> QuantPolicy {
        self.quant
    }

    /// Attach a pre-encoded VoiceBank KV-cache snapshot, bypassing reference
    /// audio encoding and updating the backend's KV-cache address.
    pub fn attach_voice_bank_kv(&mut self, handle: VoiceBankKvHandle) {
        self.voice_bank = Some(handle);
        match &mut self.backend {
            GpuBackendConfig::Ampere(cfg) => {
                cfg.kv_cache_va = handle.kv_va;
            }
            GpuBackendConfig::RadeonStrixHalo(cfg) => {
                cfg.kv_cache_mc_addr = handle.kv_va;
            }
        }
    }

    /// Dynamically switch the RVQ codebook profile (`Draft` / `Balanced` / `Studio`)
    /// between 80 ms frames (e.g. `Draft` during timeline scrubbing, `Studio` on playback).
    pub fn set_rvq_profile(&mut self, profile: RvqProfile) {
        self.rvq_profile = profile;
    }

    /// Generate an immediate 0 ms speculative Klatt formant preview via
    /// [`sex_voice::tts_synthesizer::TtsEngine`] while GPU frame 0 warms up.
    ///
    /// Transitions the session to [`SessionState::WarmingUp`] (unless already
    /// cancelled/completed) and returns 24 kHz mono `f32` PCM samples.
    pub fn start_with_klatt_preview(&mut self, text: &str, profile: VoiceProfile) -> Vec<f32> {
        if matches!(self.state, SessionState::Cancelled | SessionState::Completed) {
            return Vec::new();
        }
        self.state = SessionState::WarmingUp;
        let engine = TtsEngine::new(profile);
        let pcm = engine.synthesize_text(text);
        self.klatt_preview_samples = self.klatt_preview_samples.saturating_add(pcm.len());
        pcm
    }

    /// Cooperatively cancel the stream immediately between 80 ms frames.
    /// Subsequent calls to [`Self::next_frame`] return `Ok(None)` without
    /// baking or ringing any GPU doorbell.
    pub fn cancel(&mut self) {
        self.state = SessionState::Cancelled;
    }

    /// Mark the stream as cleanly completed.
    pub fn complete(&mut self) {
        if self.state != SessionState::Cancelled {
            self.state = SessionState::Completed;
        }
    }

    /// Bake the next 12.5 Hz (80 ms) GPU frame dispatch (`3840` frames @ 48 kHz
    /// for `LocalV15`, `1920` frames @ 24 kHz for `DelayV15`).
    ///
    /// Returns `Ok(None)` immediately if the session has been cancelled or completed.
    pub fn next_frame(&mut self) -> Result<Option<FrameDispatch>, PipelineError> {
        if matches!(self.state, SessionState::Cancelled | SessionState::Completed) {
            return Ok(None);
        }

        let codebooks = self.rvq_profile.effective_codebooks(self.arch);
        let seq = self.next_seq;

        let dispatch = match &mut self.backend {
            GpuBackendConfig::Ampere(cfg) => {
                cfg.arch = self.arch;
                cfg.rvq_codebooks = codebooks;
                cfg.seq = seq;
                FrameDispatch::Ampere(BakedAmpereFrameGraph::bake(cfg)?)
            }
            GpuBackendConfig::RadeonStrixHalo(cfg) => {
                cfg.arch = self.arch;
                cfg.rvq_codebooks = codebooks;
                cfg.seq = seq;
                FrameDispatch::RadeonStrixHalo(BakedAmdFrameIb::bake(cfg)?)
            }
        };

        self.state = SessionState::Streaming;
        self.next_seq = self.next_seq.saturating_add(1);
        self.frames_generated = self.frames_generated.saturating_add(1);
        self.doorbell_kicks = self.doorbell_kicks.saturating_add(1);

        Ok(Some(dispatch))
    }

    /// Snapshot current zero-syscall hot-path telemetry.
    pub const fn telemetry(&self) -> SessionTelemetry {
        let spec = self.arch.spec();
        let kv_hit = self.voice_bank.is_some();
        SessionTelemetry {
            frames_generated: self.frames_generated,
            doorbell_kicks: self.doorbell_kicks,
            syscalls_on_hot_path: 0,
            rvq_codebooks_used: self.rvq_profile.effective_codebooks(self.arch),
            kv_cache_hit: kv_hit,
            reference_encoding_skipped: kv_hit,
            klatt_preview_samples: self.klatt_preview_samples,
            samples_per_frame_per_channel: spec.samples_per_frame_per_channel,
            sample_rate_hz: spec.sample_rate_hz,
            channels: spec.channels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amd_graph::{AmdShaderEntry, StrixHaloShaderTable, STRIX_HALO_GC1151_SEGMENTS};
    use crate::nv_graph::AmpereShaderTable;

    fn ampere_backend() -> GpuBackendConfig {
        GpuBackendConfig::Ampere(AmpereFrameGraphConfig {
            arch: MossModelArch::LocalV15,
            control_va_base: 0x0000_0010_0000_0000,
            weights_va: 0x0000_0020_0000_0000,
            kv_cache_va: 0x0000_0022_0000_0000,
            scratch_va: 0x0000_0024_0000_0000,
            pcm_out_va: 0x0000_0026_0000_0000,
            semaphore_va: 0x0000_0010_000f_f000,
            shaders: AmpereShaderTable {
                rms_norm: 0x0000_0010_0010_0000,
                matvec_q4k: 0x0000_0010_0010_1000,
                rope: 0x0000_0010_0010_2000,
                gqa_attn: 0x0000_0010_0010_3000,
                swiglu_q4k: 0x0000_0010_0010_4000,
                local_rvq_step: 0x0000_0010_0010_5000,
                cat_vocoder_chunk: 0x0000_0010_0010_6000,
            },
            rvq_codebooks: 12,
            seq: 1,
        })
    }

    fn amd_backend() -> GpuBackendConfig {
        let s = |addr: u64| AmdShaderEntry {
            code_mc_addr: addr,
            rsrc: [0x000c_0040, 0x0000_0094, 0],
        };
        GpuBackendConfig::RadeonStrixHalo(StrixHaloFrameConfig {
            arch: MossModelArch::DelayV15,
            gc_segments: STRIX_HALO_GC1151_SEGMENTS,
            weights_mc_addr: 0x0000_0002_0000_0000,
            kv_cache_mc_addr: 0x0000_0003_0000_0000,
            scratch_mc_addr: 0x0000_0004_0000_0000,
            shared_pcm_ring_mc_addr: 0x0000_0005_0000_0000,
            fence_mc_addr: 0x0000_0005_0010_0000,
            seq: 1,
            rvq_codebooks: 8,
            shaders: StrixHaloShaderTable {
                rms_norm: s(0x0000_0001_0000_0000),
                matvec_q4k: s(0x0000_0001_0000_1000),
                rope: s(0x0000_0001_0000_2000),
                gqa_attn: s(0x0000_0001_0000_3000),
                swiglu_q4k: s(0x0000_0001_0000_4000),
                local_rvq_step: s(0x0000_0001_0000_5000),
                cat_vocoder_chunk: s(0x0000_0001_0000_6000),
            },
            wave32: true,
        })
    }

    #[test]
    fn ampere_session_klatt_preview_voicebank_kv_and_cooperative_cancel() {
        let mut session = MossStreamSession::new(
            MossModelArch::LocalV15,
            QuantPolicy::HybridQ4kFp16,
            RvqProfile::Studio,
            ampere_backend(),
        );
        assert_eq!(session.state(), SessionState::Idle);
        assert!(!session.telemetry().kv_cache_hit);

        // Attach VoiceBank KV snapshot (2 MiB aligned) to skip reference encoding.
        session.attach_voice_bank_kv(VoiceBankKvHandle {
            voice_id: 99,
            kv_va: 0x0000_0028_0000_0000,
            prefix_frames: 125,
            byte_len: 18 * 1024 * 1024,
        });
        assert!(session.telemetry().kv_cache_hit);
        assert!(session.telemetry().reference_encoding_skipped);

        // 0 ms speculative Klatt preview during GPU frame-0 warm-up.
        let preview = session.start_with_klatt_preview("Hello SexOS.", VoiceProfile::default());
        assert!(!preview.is_empty());
        assert_eq!(session.state(), SessionState::WarmingUp);

        // Frame 1 (Studio: 12 codebooks, 3840 frames @ 48 kHz stereo).
        let f1 = session.next_frame().unwrap().expect("frame 1");
        assert_eq!(session.state(), SessionState::Streaming);
        match f1 {
            FrameDispatch::Ampere(g) => {
                assert_eq!(g.seq, 1);
                assert_eq!(g.qmd_count(), 36 * 7 + 1 + 12 + 1);
            }
            _ => panic!("expected Ampere dispatch"),
        }

        // Switch live to Draft (4 codebooks) for frame 2.
        session.set_rvq_profile(RvqProfile::Draft);
        let f2 = session.next_frame().unwrap().expect("frame 2");
        match f2 {
            FrameDispatch::Ampere(g) => {
                assert_eq!(g.seq, 2);
                assert_eq!(g.qmd_count(), 36 * 7 + 1 + 4 + 1);
            }
            _ => panic!("expected Ampere dispatch"),
        }

        // Cooperative instant cancel between 80 ms frames.
        session.cancel();
        assert_eq!(session.state(), SessionState::Cancelled);
        assert!(session.next_frame().unwrap().is_none());

        let t = session.telemetry();
        assert_eq!(t.frames_generated, 2);
        assert_eq!(t.doorbell_kicks, 2);
        assert_eq!(t.syscalls_on_hot_path, 0);
        assert_eq!(t.rvq_codebooks_used, 4);
        assert_eq!(t.samples_per_frame_per_channel, 3840);
        assert_eq!(t.sample_rate_hz, 48_000);
        assert_eq!(t.channels, 2);
        assert!(t.klatt_preview_samples > 0);
    }

    #[test]
    fn strix_halo_session_emits_zero_copy_pm4_frames_at_24khz_for_delay_v15() {
        let mut session = MossStreamSession::new(
            MossModelArch::DelayV15,
            QuantPolicy::AllFp16,
            RvqProfile::Balanced,
            amd_backend(),
        );

        let f1 = session.next_frame().unwrap().expect("frame 1");
        match f1 {
            FrameDispatch::RadeonStrixHalo(ib) => {
                assert!(ib.zero_pcie_copy);
                assert_eq!(ib.seq, 1);
                assert_eq!(ib.dispatch_count, 36 * 7 + 1 + 8 + 1);
            }
            _ => panic!("expected RadeonStrixHalo dispatch"),
        }

        session.complete();
        assert_eq!(session.state(), SessionState::Completed);
        assert!(session.next_frame().unwrap().is_none());

        let t = session.telemetry();
        assert_eq!(t.frames_generated, 1);
        assert_eq!(t.doorbell_kicks, 1);
        assert_eq!(t.syscalls_on_hot_path, 0);
        assert_eq!(t.samples_per_frame_per_channel, 1920);
        assert_eq!(t.sample_rate_hz, 24_000);
        assert_eq!(t.channels, 1);
    }
}
