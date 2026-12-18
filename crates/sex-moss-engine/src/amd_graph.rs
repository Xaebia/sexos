// SPDX-License-Identifier: GPL-3.0-only
//! RDNA 3.5 Strix Halo (Radeon 8060S, GC 11.5.1) unified-memory PM4 compute
//! indirect buffer builder for zero-PCIe-copy 12.5 Hz MOSS-TTS synthesis.

use alloc::vec;
use alloc::vec::Vec;

use sex_gpu_amd_accel::compute::{emit_dispatch, Dispatch};
use sex_gpu_amd_accel::pm4::Pm4;
use sex_gpu_amd_accel::{Error as AmdError, Segments};

use crate::model::MossModelArch;

/// Default GC 11.5.1 (Strix Halo / Radeon 8060S) register segment bases:
/// - segment 0 (`0x1260`): maps `COMPUTE_START_X (0x1ba4)` into SH_REG window `0x2c00..0x3000`
/// - segment 1 (`0xa000`): context register window
pub const STRIX_HALO_GC1151_SEGMENTS: Segments = Segments([0x1260, 0xa000, 0, 0, 0, 0]);

/// Errors returned while baking an RDNA 3.5 PM4 compute indirect buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmdGraphError {
    /// A shader address, audio ring address, or fence address broke alignment rules.
    MisalignedAddress,
    /// Requested RVQ codebook count was 0 or exceeded the model's maximum.
    InvalidCodebookCount,
    /// Underlying `sex-gpu-amd-accel` PM4 / dispatch encoding error.
    Pm4(AmdError),
}

impl From<AmdError> for AmdGraphError {
    fn from(err: AmdError) -> Self {
        Self::Pm4(err)
    }
}

/// Compiled RDNA 3.5 (`gfx1151`) compute shader descriptor (256-byte-aligned code
/// address + `COMPUTE_PGM_RSRC1/2/3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdShaderEntry {
    pub code_mc_addr: u64,
    pub rsrc: [u32; 3],
}

/// Complete shader table for one MOSS-TTS frame on Radeon 8060S (Strix Halo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrixHaloShaderTable {
    pub rms_norm: AmdShaderEntry,
    pub matvec_q4k: AmdShaderEntry,
    pub rope: AmdShaderEntry,
    pub gqa_attn: AmdShaderEntry,
    pub swiglu_q4k: AmdShaderEntry,
    pub local_rvq_step: AmdShaderEntry,
    pub cat_vocoder_chunk: AmdShaderEntry,
}

impl StrixHaloShaderTable {
    /// Verify all shader code pointers are non-zero and 256-byte aligned.
    pub const fn validate(&self) -> Result<(), AmdGraphError> {
        let entries = [
            self.rms_norm.code_mc_addr,
            self.matvec_q4k.code_mc_addr,
            self.rope.code_mc_addr,
            self.gqa_attn.code_mc_addr,
            self.swiglu_q4k.code_mc_addr,
            self.local_rvq_step.code_mc_addr,
            self.cat_vocoder_chunk.code_mc_addr,
        ];
        let mut i = 0;
        while i < entries.len() {
            if entries[i] == 0 || (entries[i] & 0xff) != 0 {
                return Err(AmdGraphError::MisalignedAddress);
            }
            i += 1;
        }
        Ok(())
    }
}

/// Configuration for one 12.5 Hz (80 ms) MOSS-TTS frame on Strix Halo unified LPDDR5X.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrixHaloFrameConfig {
    pub arch: MossModelArch,
    pub gc_segments: Segments,
    /// Unified LPDDR5X GPU MC address for model weights.
    pub weights_mc_addr: u64,
    /// Unified LPDDR5X GPU MC address for the KV-cache.
    pub kv_cache_mc_addr: u64,
    /// Unified LPDDR5X GPU MC address for scratch activations.
    pub scratch_mc_addr: u64,
    /// Shared LPDDR5X audio ring buffer MC address written directly by the CAT
    /// vocoder kernel (zero PCIe copy — CPU audio daemon reads directly!).
    pub shared_pcm_ring_mc_addr: u64,
    /// 8-byte-aligned 64-bit EOP fence MC address.
    pub fence_mc_addr: u64,
    /// Monotonic frame sequence number written by `RELEASE_MEM`.
    pub seq: u64,
    /// Active RVQ codebook count (`1..=arch.spec().max_codebooks`).
    pub rvq_codebooks: u8,
    /// Compiled `gfx1151` shader table.
    pub shaders: StrixHaloShaderTable,
    /// Enable Wave32 (`CS_W32_EN`) execution mode (recommended on RDNA 3.5).
    pub wave32: bool,
}

/// A baked PM4 compute indirect buffer for one 80 ms MOSS-TTS frame on RDNA 3.5.
#[derive(Clone, Debug)]
pub struct BakedAmdFrameIb {
    /// Raw PM4 type-3 command stream dwords.
    pub dwords: Vec<u32>,
    /// Number of compute dispatches encoded inside the IB.
    pub dispatch_count: usize,
    /// Shared LPDDR5X audio ring address written directly by the tail vocoder dispatch.
    pub shared_pcm_ring_mc_addr: u64,
    /// EOP fence address signaled when the entire 80 ms frame completes.
    pub fence_mc_addr: u64,
    /// Frame sequence payload written to `fence_mc_addr`.
    pub seq: u64,
    /// Always `true` on Strix Halo unified memory (no PCIe staging copy).
    pub zero_pcie_copy: bool,
}

impl BakedAmdFrameIb {
    /// Bake all transformer, RVQ, and CAT-vocoder dispatches into a single PM4
    /// indirect buffer terminating in a 64-bit EOP fence.
    pub fn bake(cfg: &StrixHaloFrameConfig) -> Result<Self, AmdGraphError> {
        let spec = cfg.arch.spec();
        if cfg.rvq_codebooks == 0 || cfg.rvq_codebooks > spec.max_codebooks {
            return Err(AmdGraphError::InvalidCodebookCount);
        }
        cfg.shaders.validate()?;
        if (cfg.shared_pcm_ring_mc_addr & 0xf) != 0 || (cfg.fence_mc_addr & 0x7) != 0 {
            return Err(AmdGraphError::MisalignedAddress);
        }

        let dispatch_count = (spec.layers as usize) * 7 + 1 + (cfg.rvq_codebooks as usize) + 1;
        // Each emit_dispatch writes ~42 dwords (with 6 user_data SGPRs); allocate generously.
        let cap_dwords = 16 + dispatch_count * 48 + 16;
        let mut storage = vec![0u32; cap_dwords];

        let hidden_groups = spec.hidden_dim.div_ceil(256).max(1);
        let inter_groups = spec.intermediate_dim.div_ceil(256).max(1);
        let vocoder_groups = spec.samples_per_frame_per_channel.div_ceil(128).max(1);

        let used_dwords = {
            let mut p = Pm4::new(&mut storage);
            p.mem_sync()?;

            let mut emit_stage = |shader: AmdShaderEntry,
                                  groups_x: u32,
                                  threads_x: u32,
                                  arg0_addr: u64,
                                  arg1_addr: u64,
                                  param0: u32,
                                  param1: u32|
             -> Result<(), AmdGraphError> {
                let user_data = [
                    arg0_addr as u32,
                    (arg0_addr >> 32) as u32,
                    arg1_addr as u32,
                    (arg1_addr >> 32) as u32,
                    param0,
                    param1,
                ];
                let d = Dispatch {
                    code: shader.code_mc_addr,
                    rsrc: shader.rsrc,
                    threads: [threads_x, 1, 1],
                    groups: [groups_x, 1, 1],
                    user_data: &user_data,
                    wave32: cfg.wave32,
                };
                emit_dispatch(&mut p, cfg.gc_segments, &d)?;
                Ok(())
            };

            // 1. Backbone layers.
            for layer in 0..spec.layers {
                emit_stage(cfg.shaders.rms_norm, 1, 256, cfg.scratch_mc_addr, cfg.weights_mc_addr, layer, spec.hidden_dim)?;
                emit_stage(cfg.shaders.matvec_q4k, hidden_groups, 256, cfg.weights_mc_addr, cfg.scratch_mc_addr, layer, 0)?;
                emit_stage(cfg.shaders.rope, spec.q_heads, 128, cfg.scratch_mc_addr, cfg.kv_cache_mc_addr, layer, cfg.seq as u32)?;
                emit_stage(cfg.shaders.gqa_attn, spec.q_heads, 128, cfg.kv_cache_mc_addr, cfg.scratch_mc_addr, layer, spec.kv_heads)?;
                emit_stage(cfg.shaders.matvec_q4k, hidden_groups, 256, cfg.weights_mc_addr, cfg.scratch_mc_addr, layer, 1)?;
                emit_stage(cfg.shaders.rms_norm, 1, 256, cfg.scratch_mc_addr, cfg.weights_mc_addr, layer, spec.hidden_dim)?;
                emit_stage(cfg.shaders.swiglu_q4k, inter_groups, 256, cfg.weights_mc_addr, cfg.scratch_mc_addr, layer, spec.intermediate_dim)?;
            }

            // 2. Final RMSNorm.
            emit_stage(cfg.shaders.rms_norm, 1, 256, cfg.scratch_mc_addr, cfg.weights_mc_addr, spec.layers, spec.hidden_dim)?;

            // 3. RVQ codebook steps.
            for cb in 0..cfg.rvq_codebooks {
                emit_stage(
                    cfg.shaders.local_rvq_step,
                    hidden_groups,
                    256,
                    cfg.weights_mc_addr,
                    cfg.scratch_mc_addr,
                    cb as u32,
                    cfg.rvq_codebooks as u32,
                )?;
            }

            // 4. Tail CAT vocoder writing directly to the shared LPDDR5X audio ring.
            emit_stage(
                cfg.shaders.cat_vocoder_chunk,
                vocoder_groups,
                128,
                cfg.weights_mc_addr,
                cfg.shared_pcm_ring_mc_addr,
                spec.samples_per_frame_per_channel,
                spec.channels as u32,
            )?;

            // End-of-pipe 64-bit fence with cache flush/invalidate and interrupt.
            p.fence(cfg.fence_mc_addr, cfg.seq, true, true)?;
            p.len()
        };

        storage.truncate(used_dwords);

        Ok(Self {
            dwords: storage,
            dispatch_count,
            shared_pcm_ring_mc_addr: cfg.shared_pcm_ring_mc_addr,
            fence_mc_addr: cfg.fence_mc_addr,
            seq: cfg.seq,
            zero_pcie_copy: true,
        })
    }

    /// Emit the MEC1 kernel compute ring submission packets (`ACQUIRE_MEM`,
    /// `INDIRECT_BUFFER`, `RELEASE_MEM`) pointing to this IB at `ib_mc_addr`.
    pub fn emit_ring_submission(
        &self,
        ib_mc_addr: u64,
        out_ring_words: &mut [u32],
    ) -> Result<usize, AmdGraphError> {
        let mut p = Pm4::new(out_ring_words);
        p.mem_sync()?
            .indirect_buffer(ib_mc_addr, self.dwords.len() as u32, 0, true)?
            .fence(self.fence_mc_addr, self.seq, true, true)?;
        Ok(p.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_gpu_amd_accel::pm4::op;

    fn sample_amd_shaders() -> StrixHaloShaderTable {
        let entry = |addr: u64| AmdShaderEntry {
            code_mc_addr: addr,
            rsrc: [0x000c_0040, 0x0000_0094, 0x0000_0000],
        };
        StrixHaloShaderTable {
            rms_norm: entry(0x0000_0001_0000_0000),
            matvec_q4k: entry(0x0000_0001_0000_1000),
            rope: entry(0x0000_0001_0000_2000),
            gqa_attn: entry(0x0000_0001_0000_3000),
            swiglu_q4k: entry(0x0000_0001_0000_4000),
            local_rvq_step: entry(0x0000_0001_0000_5000),
            cat_vocoder_chunk: entry(0x0000_0001_0000_6000),
        }
    }

    fn sample_amd_config() -> StrixHaloFrameConfig {
        StrixHaloFrameConfig {
            arch: MossModelArch::LocalV15,
            gc_segments: STRIX_HALO_GC1151_SEGMENTS,
            weights_mc_addr: 0x0000_0002_0000_0000,
            kv_cache_mc_addr: 0x0000_0003_0000_0000,
            scratch_mc_addr: 0x0000_0004_0000_0000,
            shared_pcm_ring_mc_addr: 0x0000_0005_0000_0000,
            fence_mc_addr: 0x0000_0005_0010_0000,
            seq: 7,
            rvq_codebooks: 12,
            shaders: sample_amd_shaders(),
            wave32: true,
        }
    }

    #[test]
    fn bake_strix_halo_pm4_ib_for_local_v15_zero_pcie_copy() {
        let cfg = sample_amd_config();
        let ib = BakedAmdFrameIb::bake(&cfg).expect("PM4 IB bake must succeed");

        assert!(ib.zero_pcie_copy);
        assert_eq!(ib.dispatch_count, 36 * 7 + 1 + 12 + 1);
        assert_eq!(ib.shared_pcm_ring_mc_addr, cfg.shared_pcm_ring_mc_addr);
        assert_eq!(ib.seq, 7);
        assert!(!ib.dwords.is_empty());

        // First packet must be ACQUIRE_MEM (mem_sync).
        assert_eq!((ib.dwords[0] >> 8) & 0xff, op::ACQUIRE_MEM);

        // Ring submission wrapper must emit ACQUIRE_MEM + INDIRECT_BUFFER + RELEASE_MEM (20 dwords).
        let mut ring_words = [0u32; 24];
        let n = ib
            .emit_ring_submission(0x0000_0006_0000_0000, &mut ring_words)
            .expect("ring submission emit must succeed");
        assert_eq!(n, 20);
        assert_eq!((ring_words[0] >> 8) & 0xff, op::ACQUIRE_MEM);
        assert_eq!((ring_words[8] >> 8) & 0xff, op::INDIRECT_BUFFER);
        assert_eq!((ring_words[12] >> 8) & 0xff, op::RELEASE_MEM);
    }

    #[test]
    fn rejects_misaligned_shader_and_fence_addresses() {
        let mut cfg = sample_amd_config();
        cfg.fence_mc_addr += 4; // 64-bit wide fence requires 8-byte alignment
        assert_eq!(
            BakedAmdFrameIb::bake(&cfg).unwrap_err(),
            AmdGraphError::MisalignedAddress
        );

        let mut cfg2 = sample_amd_config();
        cfg2.shaders.cat_vocoder_chunk.code_mc_addr += 64; // requires 256-byte alignment
        assert_eq!(
            BakedAmdFrameIb::bake(&cfg2).unwrap_err(),
            AmdGraphError::MisalignedAddress
        );
    }
}
