// SPDX-License-Identifier: GPL-3.0-only
//! Ampere (`GA10x` / `0xC7C0`) `DEPENDENT_QMD0` hardware frame graph, M1 NVMe→BAR1
//! P2P weight staging planner, and T1 GA104 Tensor Core unlock specification.

use alloc::vec;
use alloc::vec::Vec;

use sex_gpu_nv::gmmu::PAGE_SIZE_2M;
use sex_gpu_nv::pushbuf::{
    nvc7c0, GpFifoEntry, PushBuf, BAR0_USERMODE_DOORBELL, SUBC_COMPUTE, SUBC_COPY,
    USERD_GP_PUT_OFFSET,
};
use sex_gpu_nv::qmd::{QmdV03_00, QMD_SIZE, SASS_VERSION_SM86};
use sex_gpu_nv::Error as NvError;

use crate::model::{MossModelArch, QuantPolicy, VramBudget};

/// Strict 40-bit GPU virtual address upper bound (`1 TiB`) required by Ampere
/// `SEND_PCAS_A`, `DEPENDENT_QMD0`, `GPFIFO`, and `RELEASE0` semaphore fields.
pub const CONTROL_VA_LIMIT: u64 = 1u64 << 40;

/// 2 MiB huge-page alignment (`PAGE_SIZE_2M`) for VRAM weight/KV/scratch arenas.
pub const VRAM_ALIGN_2M: u64 = PAGE_SIZE_2M as u64;

/// Maximum single linear DMA copy chunk size on `0xC7B5` (256 MiB, fits in `u32`).
pub const MAX_DMA_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

/// Errors returned while validating or baking an Ampere frame graph or load plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvGraphError {
    /// A control-plane VA (QMD, pushbuffer, or semaphore) exceeded the 40-bit (< 1 TiB) window.
    ControlVaExceeds40Bits,
    /// A GPU VA did not meet its required alignment (256 B for QMD, 2 MiB for VRAM arenas, 8 B for semaphore).
    MisalignedVa,
    /// Requested RVQ codebook count was 0 or exceeded the model's maximum.
    InvalidCodebookCount,
    /// Underlying `sex-gpu-nv` descriptor or pushbuffer error.
    GpuNv(NvError),
    /// Generated pushbuffer did not produce a valid `GpFifoEntry`.
    InvalidGpFifoEntry,
    /// Arithmetic overflow computing VA offsets or aligned sizes.
    AddressOverflow,
}

impl From<NvError> for NvGraphError {
    fn from(err: NvError) -> Self {
        Self::GpuNv(err)
    }
}

/// 49-bit SM86 SASS shader program GPU VAs for a MOSS-TTS inference frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmpereShaderTable {
    pub rms_norm: u64,
    pub matvec_q4k: u64,
    pub rope: u64,
    pub gqa_attn: u64,
    pub swiglu_q4k: u64,
    pub local_rvq_step: u64,
    pub cat_vocoder_chunk: u64,
}

impl AmpereShaderTable {
    /// Validate that every shader address is 256-byte aligned and fits in 49 bits.
    pub const fn validate(&self) -> Result<(), NvGraphError> {
        let addrs = [
            self.rms_norm,
            self.matvec_q4k,
            self.rope,
            self.gqa_attn,
            self.swiglu_q4k,
            self.local_rvq_step,
            self.cat_vocoder_chunk,
        ];
        let mut i = 0;
        while i < addrs.len() {
            let a = addrs[i];
            if a == 0 || (a & 0xff) != 0 || (a >> 49) != 0 {
                return Err(NvGraphError::MisalignedVa);
            }
            i += 1;
        }
        Ok(())
    }
}

/// Configuration for baking a single 12.5 Hz (80 ms) Ampere `DEPENDENT_QMD0` frame graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmpereFrameGraphConfig {
    pub arch: MossModelArch,
    /// 40-bit control-plane GPU VA base (`< 1 TiB`, 256-byte aligned).
    /// Hosts the contiguous QMD array followed by the single-doorbell pushbuffer.
    pub control_va_base: u64,
    /// 2 MiB-aligned VRAM VA for quantized backbone + FP16 local/vocoder weights.
    pub weights_va: u64,
    /// 2 MiB-aligned VRAM VA for the FP16 KV-cache (including VoiceBank prefix).
    pub kv_cache_va: u64,
    /// 2 MiB-aligned VRAM VA for scratch activations.
    pub scratch_va: u64,
    /// 256-byte-aligned GPU VA for the 80 ms PCM output buffer.
    pub pcm_out_va: u64,
    /// 40-bit (`< 1 TiB`), 8-byte-aligned completion semaphore GPU VA.
    pub semaphore_va: u64,
    /// SM86 SASS kernel entry VAs.
    pub shaders: AmpereShaderTable,
    /// Active RVQ codebook count (`1..=arch.spec().max_codebooks`).
    pub rvq_codebooks: u8,
    /// Monotonic 64-bit frame sequence number written to `semaphore_va` by the tail QMD.
    pub seq: u64,
}

/// A baked, zero-syscall, single-doorbell Ampere `0xC7C0` hardware frame graph.
#[derive(Clone, Debug)]
pub struct BakedAmpereFrameGraph {
    /// Ordered `QMD_V03_00` descriptors linked via `DEPENDENT_QMD0`.
    pub qmds: Vec<QmdV03_00>,
    /// Corresponding 40-bit GPU VAs for each QMD (`control_va_base + i * 256`).
    pub qmd_vas: Vec<u64>,
    /// Single-doorbell pushbuffer bytes (`launch_qmd` targeting `qmd_vas[0]`).
    pub pushbuf_bytes: Vec<u8>,
    /// 40-bit GPU VA where `pushbuf_bytes` resides.
    pub pushbuf_va: u64,
    /// Pre-encoded GPFIFO entry ready for `USERD.GP_PUT` + `BAR0_USERMODE_DOORBELL`.
    pub gpfifo_entry: GpFifoEntry,
    /// BAR0 MMIO offset of the Ampere usermode doorbell (`0x00BB_0090`).
    pub doorbell_mmio_offset: u32,
    /// Byte offset of `GP_PUT` inside the 512-byte USERD control page (`140`).
    pub userd_gp_put_offset: usize,
    /// Tail completion semaphore GPU VA.
    pub semaphore_va: u64,
    /// Frame completion sequence payload written by the tail QMD's `RELEASE0`.
    pub seq: u64,
}

impl BakedAmpereFrameGraph {
    /// Bake the full 12.5 Hz MOSS-TTS frame into a single `DEPENDENT_QMD0` chain
    /// and a single-doorbell `PushBuf` + `GpFifoEntry`.
    pub fn bake(cfg: &AmpereFrameGraphConfig) -> Result<Self, NvGraphError> {
        let spec = cfg.arch.spec();
        if cfg.rvq_codebooks == 0 || cfg.rvq_codebooks > spec.max_codebooks {
            return Err(NvGraphError::InvalidCodebookCount);
        }
        cfg.shaders.validate()?;

        // Strict 40-bit control VA & alignment checks.
        if cfg.control_va_base >= CONTROL_VA_LIMIT || (cfg.control_va_base & 0xff) != 0 {
            return Err(NvGraphError::ControlVaExceeds40Bits);
        }
        if cfg.semaphore_va >= CONTROL_VA_LIMIT || (cfg.semaphore_va & 0x7) != 0 {
            return Err(NvGraphError::ControlVaExceeds40Bits);
        }
        if (cfg.weights_va % VRAM_ALIGN_2M) != 0
            || (cfg.kv_cache_va % VRAM_ALIGN_2M) != 0
            || (cfg.scratch_va % VRAM_ALIGN_2M) != 0
            || (cfg.pcm_out_va & 0xff) != 0
        {
            return Err(NvGraphError::MisalignedVa);
        }

        // Kernel count per 12.5 Hz frame:
        //   layers * 7 (rms_norm, qkv matvec, rope, gqa_attn, o matvec, ffn rms_norm, swiglu)
        // + 1 final rms_norm
        // + rvq_codebooks local_rvq_step dispatches
        // + 1 tail cat_vocoder_chunk dispatch
        let total_qmds = (spec.layers as usize) * 7 + 1 + (cfg.rvq_codebooks as usize) + 1;
        let qmd_region_bytes = (total_qmds as u64)
            .checked_mul(QMD_SIZE as u64)
            .ok_or(NvGraphError::AddressOverflow)?;

        // Place the single-doorbell pushbuffer right after the QMD array (256-byte aligned).
        let pushbuf_va = cfg
            .control_va_base
            .checked_add(qmd_region_bytes)
            .ok_or(NvGraphError::AddressOverflow)?;
        let pushbuf_cap_bytes: usize = 64;
        let control_end = pushbuf_va
            .checked_add(pushbuf_cap_bytes as u64)
            .ok_or(NvGraphError::AddressOverflow)?;
        if control_end >= CONTROL_VA_LIMIT {
            return Err(NvGraphError::ControlVaExceeds40Bits);
        }

        let mut qmds = Vec::with_capacity(total_qmds);
        let mut qmd_vas = Vec::with_capacity(total_qmds);

        let hidden_blocks = spec.hidden_dim.div_ceil(256).max(1);
        let inter_blocks = spec.intermediate_dim.div_ceil(256).max(1);

        let mut push_kernel = |prog_va: u64,
                               grid_x: u32,
                               threads_x: u16,
                               cb0_va: u64,
                               cb1_va: u64,
                               regs: u16,
                               shmem: u32|
         -> Result<(), NvGraphError> {
            let idx = qmds.len() as u64;
            let qmd_va = cfg.control_va_base + idx * (QMD_SIZE as u64);
            let mut q = QmdV03_00::new_sm86();
            q.set_sass_version(SASS_VERSION_SM86)
                .set_cta_raster(grid_x, 1, 1)
                .set_cta_thread_dim(threads_x, 1, 1);
            q.set_program_address(prog_va, 2048)?;
            q.set_register_count(regs)?;
            q.set_shared_memory_size(shmem)?;
            q.set_constant_buffer(0, cb0_va, 256, false)?;
            q.set_constant_buffer(1, cb1_va, 256, false)?;
            qmds.push(q);
            qmd_vas.push(qmd_va);
            Ok(())
        };

        // 1. Backbone transformer layers (36 layers for LocalV15 / DelayV15 / VoiceGenerator).
        for _layer in 0..spec.layers {
            push_kernel(cfg.shaders.rms_norm, 1, 256, cfg.scratch_va, cfg.weights_va, 32, 4096)?;
            push_kernel(cfg.shaders.matvec_q4k, hidden_blocks, 256, cfg.weights_va, cfg.scratch_va, 48, 8192)?;
            push_kernel(cfg.shaders.rope, spec.q_heads, 128, cfg.scratch_va, cfg.kv_cache_va, 32, 2048)?;
            push_kernel(cfg.shaders.gqa_attn, spec.q_heads, 128, cfg.kv_cache_va, cfg.scratch_va, 64, 16384)?;
            push_kernel(cfg.shaders.matvec_q4k, hidden_blocks, 256, cfg.weights_va, cfg.scratch_va, 48, 8192)?;
            push_kernel(cfg.shaders.rms_norm, 1, 256, cfg.scratch_va, cfg.weights_va, 32, 4096)?;
            push_kernel(cfg.shaders.swiglu_q4k, inter_blocks, 256, cfg.weights_va, cfg.scratch_va, 48, 8192)?;
        }

        // 2. Final RMSNorm.
        push_kernel(cfg.shaders.rms_norm, 1, 256, cfg.scratch_va, cfg.weights_va, 32, 4096)?;

        // 3. Local Transformer / RVQ codebook refinement steps.
        for _cb in 0..cfg.rvq_codebooks {
            push_kernel(
                cfg.shaders.local_rvq_step,
                hidden_blocks,
                256,
                cfg.weights_va,
                cfg.scratch_va,
                48,
                8192,
            )?;
        }

        // 4. Tail CAT vocoder chunk (emits 80 ms PCM to `pcm_out_va`).
        let vocoder_blocks = spec.samples_per_frame_per_channel.div_ceil(128).max(1);
        push_kernel(
            cfg.shaders.cat_vocoder_chunk,
            vocoder_blocks,
            128,
            cfg.weights_va,
            cfg.pcm_out_va,
            64,
            16384,
        )?;

        // Link every QMD[i] -> QMD[i + 1] via hardware DEPENDENT_QMD0 chaining.
        for i in 0..(qmds.len() - 1) {
            let next_va = qmd_vas[i + 1];
            qmds[i].set_dependent_qmd0(next_va)?;
        }

        // Configure RELEASE0 completion semaphore on the TAIL QMD ONLY so the CPU
        // wakes up exactly once per 80 ms acoustic frame.
        if let Some(tail) = qmds.last_mut() {
            tail.clear_dependent_qmd0();
            tail.set_release0(cfg.semaphore_va, cfg.seq, true)?;
        }

        // Emit single-doorbell pushbuffer launching QMD[0].
        let mut pb_storage = vec![0u8; pushbuf_cap_bytes];
        let (pb_len_bytes, gpfifo_entry) = {
            let mut pb = PushBuf::new(&mut pb_storage);
            pb.launch_qmd(SUBC_COMPUTE, qmd_vas[0], nvc7c0::INV_ALL_CACHES)?;
            let entry = pb
                .gpfifo_entry(pushbuf_va, false)
                .ok_or(NvGraphError::InvalidGpFifoEntry)?;
            (pb.len_bytes(), entry)
        };
        pb_storage.truncate(pb_len_bytes);

        Ok(Self {
            qmds,
            qmd_vas,
            pushbuf_bytes: pb_storage,
            pushbuf_va,
            gpfifo_entry,
            doorbell_mmio_offset: BAR0_USERMODE_DOORBELL,
            userd_gp_put_offset: USERD_GP_PUT_OFFSET,
            semaphore_va: cfg.semaphore_va,
            seq: cfg.seq,
        })
    }

    /// Number of QMDs chained in this 80 ms frame graph.
    pub fn qmd_count(&self) -> usize {
        self.qmds.len()
    }
}

/// Align `size` up to the next 2 MiB (`PAGE_SIZE_2M`) boundary.
pub const fn align_up_2m(size: u64) -> Option<u64> {
    let rem = size % VRAM_ALIGN_2M;
    if rem == 0 {
        Some(size)
    } else {
        size.checked_add(VRAM_ALIGN_2M - rem)
    }
}

/// A single 2 MiB-aligned VRAM allocation region planned for M1 NVMe→BAR1 P2P load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramRegion {
    pub label: &'static str,
    pub gpu_va: u64,
    pub size_bytes: u64,
    pub aligned_size_bytes: u64,
    pub pages_2m: u32,
}

/// M1 NVMe → BAR1 P2P weight & VoiceBank KV-cache staging planner with `0xC7B5`
/// linear DMA copy fallback pushbuffer generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P2pWeightLoadPlan {
    pub base_vram_va: u64,
    pub regions: Vec<VramRegion>,
    pub total_aligned_bytes: u64,
}

impl P2pWeightLoadPlan {
    /// Plan 2 MiB-aligned VRAM regions for all static model weights plus an optional
    /// pre-encoded VoiceBank KV-cache snapshot (`voice_bank_kv_bytes`).
    pub fn plan(
        base_vram_va: u64,
        arch: MossModelArch,
        quant: QuantPolicy,
        voice_bank_kv_bytes: u64,
    ) -> Result<Self, NvGraphError> {
        if (base_vram_va % VRAM_ALIGN_2M) != 0 {
            return Err(NvGraphError::MisalignedVa);
        }
        let budget = VramBudget::calculate(arch, quant, 0);
        let mut cursor = base_vram_va;
        let mut regions = Vec::with_capacity(4);

        let entries = [
            ("backbone_weights", budget.backbone_bytes),
            ("local_transformer_weights", budget.local_transformer_bytes),
            ("cat_vocoder_weights", budget.vocoder_bytes),
            ("voice_bank_kv_snapshot", voice_bank_kv_bytes),
        ];

        for (label, size_bytes) in entries {
            if size_bytes == 0 {
                continue;
            }
            let aligned = align_up_2m(size_bytes).ok_or(NvGraphError::AddressOverflow)?;
            let pages_2m = u32::try_from(aligned / VRAM_ALIGN_2M)
                .map_err(|_| NvGraphError::AddressOverflow)?;
            regions.push(VramRegion {
                label,
                gpu_va: cursor,
                size_bytes,
                aligned_size_bytes: aligned,
                pages_2m,
            });
            cursor = cursor
                .checked_add(aligned)
                .ok_or(NvGraphError::AddressOverflow)?;
        }

        let total_aligned_bytes = cursor - base_vram_va;
        Ok(Self {
            base_vram_va,
            regions,
            total_aligned_bytes,
        })
    }

    /// Emit `0xC7B5` (`SUBC_COPY`) `dma_copy_linear` fallback commands copying each
    /// planned region from a contiguous host/staging VA into its 2 MiB-aligned VRAM VA.
    ///
    /// Returns the number of pushbuffer dwords written into `out_buf`.
    pub fn emit_dma_fallback_pushbuf(
        &self,
        staging_src_va: u64,
        out_buf: &mut [u8],
    ) -> Result<usize, NvGraphError> {
        let mut pb = PushBuf::new(out_buf);
        let mut src_cursor = staging_src_va;
        for region in &self.regions {
            let mut remaining = region.size_bytes;
            let mut dst_cursor = region.gpu_va;
            while remaining > 0 {
                let chunk = remaining.min(MAX_DMA_CHUNK_BYTES);
                pb.dma_copy_linear(SUBC_COPY, dst_cursor, src_cursor, chunk as u32)?;
                dst_cursor = dst_cursor
                    .checked_add(chunk)
                    .ok_or(NvGraphError::AddressOverflow)?;
                src_cursor = src_cursor
                    .checked_add(chunk)
                    .ok_or(NvGraphError::AddressOverflow)?;
                remaining -= chunk;
            }
        }
        Ok(pb.len_dwords())
    }
}

/// T1 GA104 (RTX 3070) FP16/BF16 Tensor Core speed-selector state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeedSelectorState {
    /// Stock consumer GeForce half-rate FP16 accumulate selector.
    StockHalfRate,
    /// T1 unlocked full-rate FP16/BF16 Tensor Core selector on GA104.
    UnlockedFullRate,
}

/// T1 structured metadata describing GA104 Tensor Core unlock state and
/// expected prefill / CAT-vocoder throughput multipliers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorCoreUnlockSpec {
    pub state: SpeedSelectorState,
    /// Effective FP16 Tensor TFLOPS (tenths, e.g. `812` == 81.2 TFLOPS).
    pub fp16_tflops_tenths: u32,
    /// Expected prefill throughput multiplier in tenths (`10` == 1.0x, `19` == 1.9x).
    pub prefill_speedup_tenths: u16,
    /// Expected CAT-v2 vocoder conv/GEMM throughput multiplier in tenths (`17` == 1.7x).
    pub vocoder_speedup_tenths: u16,
}

impl TensorCoreUnlockSpec {
    /// Return GA104 (RTX 3070) Tensor Core metadata for the given unlock state.
    pub const fn ga104(state: SpeedSelectorState) -> Self {
        match state {
            SpeedSelectorState::StockHalfRate => Self {
                state,
                fp16_tflops_tenths: 406,
                prefill_speedup_tenths: 10,
                vocoder_speedup_tenths: 10,
            },
            SpeedSelectorState::UnlockedFullRate => Self {
                state,
                fp16_tflops_tenths: 812,
                prefill_speedup_tenths: 19,
                vocoder_speedup_tenths: 17,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_shaders() -> AmpereShaderTable {
        AmpereShaderTable {
            rms_norm: 0x0000_0010_0010_0000,
            matvec_q4k: 0x0000_0010_0010_1000,
            rope: 0x0000_0010_0010_2000,
            gqa_attn: 0x0000_0010_0010_3000,
            swiglu_q4k: 0x0000_0010_0010_4000,
            local_rvq_step: 0x0000_0010_0010_5000,
            cat_vocoder_chunk: 0x0000_0010_0010_6000,
        }
    }

    fn sample_config() -> AmpereFrameGraphConfig {
        AmpereFrameGraphConfig {
            arch: MossModelArch::LocalV15,
            control_va_base: 0x0000_0010_0000_0000, // < 1 TiB (40-bit)
            weights_va: 0x0000_0020_0000_0000,      // 2 MiB aligned
            kv_cache_va: 0x0000_0022_0000_0000,     // 2 MiB aligned
            scratch_va: 0x0000_0024_0000_0000,      // 2 MiB aligned
            pcm_out_va: 0x0000_0026_0000_0000,
            semaphore_va: 0x0000_0010_000f_f000,    // < 1 TiB, 8B aligned
            shaders: sample_shaders(),
            rvq_codebooks: 12,
            seq: 42,
        }
    }

    #[test]
    fn bake_ampere_frame_graph_links_all_qmds_and_releases_tail_only() {
        let cfg = sample_config();
        let graph = BakedAmpereFrameGraph::bake(&cfg).expect("bake must succeed");

        // 36 layers * 7 + 1 final norm + 12 RVQ + 1 vocoder = 266 QMDs.
        assert_eq!(graph.qmd_count(), 36 * 7 + 1 + 12 + 1);
        assert_eq!(graph.qmd_vas.len(), graph.qmd_count());

        for i in 0..(graph.qmd_count() - 1) {
            // Every QMD[i] chains to QMD[i+1].
            assert_eq!(graph.qmds[i].dependent_qmd0(), Some(graph.qmd_vas[i + 1]));
            // Intermediate QMDs must NOT signal RELEASE0 (CPU wakes only once per 80 ms frame).
            assert!(!graph.qmds[i].release0().enabled);
        }

        // Tail QMD has no dependent child and signals RELEASE0 with (sem_va, seq, sysmembar=true).
        let tail = graph.qmds.last().unwrap();
        assert_eq!(tail.dependent_qmd0(), None);
        let rel = tail.release0();
        assert!(rel.enabled);
        assert!(rel.sysmembar);
        assert_eq!(rel.gpu_va, cfg.semaphore_va);
        assert_eq!(rel.payload, 42);

        // Single-doorbell pushbuffer + valid GPFIFO entry.
        assert_eq!(graph.doorbell_mmio_offset, BAR0_USERMODE_DOORBELL);
        assert_eq!(graph.userd_gp_put_offset, USERD_GP_PUT_OFFSET);
        assert!(graph.gpfifo_entry.encode_u64().is_some());
        assert_eq!(graph.gpfifo_entry.pushbuf_va, graph.pushbuf_va);
        assert_eq!(graph.gpfifo_entry.num_dwords as usize, graph.pushbuf_bytes.len() / 4);
    }

    #[test]
    fn rejects_control_va_exceeding_40_bits() {
        let mut cfg = sample_config();
        cfg.control_va_base = CONTROL_VA_LIMIT; // 1 TiB == invalid for 40-bit control VA
        assert_eq!(
            BakedAmpereFrameGraph::bake(&cfg).unwrap_err(),
            NvGraphError::ControlVaExceeds40Bits
        );
    }

    #[test]
    fn rejects_non_2m_aligned_vram_arena() {
        let mut cfg = sample_config();
        cfg.weights_va += 4096;
        assert_eq!(
            BakedAmpereFrameGraph::bake(&cfg).unwrap_err(),
            NvGraphError::MisalignedVa
        );
    }

    #[test]
    fn p2p_weight_load_plan_aligns_2m_and_emits_c7b5_dma_fallback() {
        let plan = P2pWeightLoadPlan::plan(
            0x0000_0020_0000_0000,
            MossModelArch::LocalV15,
            QuantPolicy::HybridQ4kFp16,
            64 * 1024 * 1024, // 64 MiB VoiceBank KV snapshot
        )
        .expect("plan must succeed");

        assert_eq!(plan.regions.len(), 4);
        for r in &plan.regions {
            assert_eq!(r.gpu_va % VRAM_ALIGN_2M, 0);
            assert_eq!(r.aligned_size_bytes % VRAM_ALIGN_2M, 0);
            assert!(r.pages_2m >= 1);
        }

        let mut pb_buf = vec![0u8; 4096];
        let dwords = plan
            .emit_dma_fallback_pushbuf(0x0000_0008_0000_0000, &mut pb_buf)
            .expect("dma fallback emit must succeed");
        assert!(dwords > 0);
    }

    #[test]
    fn tensor_core_unlock_spec_doubles_ga104_fp16_rate() {
        let stock = TensorCoreUnlockSpec::ga104(SpeedSelectorState::StockHalfRate);
        let unlocked = TensorCoreUnlockSpec::ga104(SpeedSelectorState::UnlockedFullRate);
        assert_eq!(unlocked.fp16_tflops_tenths, stock.fp16_tflops_tenths * 2);
        assert!(unlocked.prefill_speedup_tenths > stock.prefill_speedup_tenths);
        assert!(unlocked.vocoder_speedup_tenths > stock.vocoder_speedup_tenths);
    }
}
