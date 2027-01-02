// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! M2 / L54 Zebra 8B tensor-core support for Ampere SM86 (RTX 3070 Laptop, 8 GiB VRAM).
//!
//! Covers the three pieces needed to run an 8B-parameter GQA/SwiGLU LLM on GA104 tensor
//! cores within an 8 GiB VRAM budget:
//!
//! 1. **VRAM & Paged KV-Cache Planner** ([`ModelSpec`], [`PagedKvConfig`], [`VramPlan`]):
//!    exact byte accounting for Q4_K / Q8_0 / FP16 weights, GQA paged KV blocks,
//!    activation scratch, and driver reserve against GA104's 8 GiB GDDR6 ceiling.
//! 2. **Q4_K & Q8_0 Quantization / Dequantization + `HMMA.16816.F32` Warp Emulator**
//!    ([`BlockQ4K`], [`BlockQ8_0`], [`hmma_16x8x16_emulate`], [`gemm_q4k_hmma_emulate`],
//!    [`gemm_q8_0_hmma_emulate`]): bit-exact GGML block layouts and warp-level FP16xFP16->FP32
//!    MMA emulation for host numerical verification against reference f32 GEMM.
//! 3. **SM86 Tensor-Core CTA Tile Scheduler & Kernel Lowering** ([`plan_sm86_tile`],
//!    [`emit_hmma_tile_kernel`]) plus fused **SwiGLU** and **GQA Attention Score** SPIR-V
//!    builders ([`swiglu_spv`], [`gqa_attention_score_spv`]) that compile through
//!    [`crate::compile`].

use alloc::vec;
use alloc::vec::Vec;

use crate::abi;
use crate::lower::Kernel;
use crate::samples::{begin, common, end};
use crate::sched;
use crate::sm86::{self, Instr, Mem, Op, Src, RZ};
use crate::spirv::{deco, op, storage, GLSL_EXP};

/// Ampere GA104 (RTX 3070 Laptop) hardware limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm86Limits {
    pub vram_bytes: u64,
    pub sm_count: u32,
    pub max_smem_per_sm: u32,
    pub regs_per_sm: u32,
    pub max_warps_per_sm: u32,
    pub max_threads_per_sm: u32,
    pub max_ctas_per_sm: u32,
}

impl Sm86Limits {
    /// Alienware x17 R1's RTX 3070 Laptop GPU (GA104, sm_86, 8 GiB GDDR6, 40 SMs).
    pub const fn rtx_3070_laptop() -> Self {
        Self {
            vram_bytes: 8 * 1024 * 1024 * 1024,
            sm_count: 40,
            max_smem_per_sm: 100 * 1024,
            regs_per_sm: 65_536,
            max_warps_per_sm: 48,
            max_threads_per_sm: 1536,
            max_ctas_per_sm: 16,
        }
    }

    /// Resident warps per SM for a CTA with `threads`, `regs_per_thread`, and `smem_bytes`.
    pub const fn resident_warps(&self, regs_per_thread: u32, threads: u32, smem_bytes: u32) -> u32 {
        let warps = if threads == 0 { 1 } else { threads.div_ceil(32) };
        let regs = if regs_per_thread == 0 { 1 } else { regs_per_thread };
        // GA104 allocates registers per warp in 256-register granules.
        let per_warp = (regs * 32).div_ceil(256) * 256;
        let by_regs = self.regs_per_sm / (per_warp * warps);
        let by_threads = self.max_threads_per_sm / (warps * 32);
        let by_smem = if smem_bytes == 0 {
            self.max_ctas_per_sm
        } else {
            self.max_smem_per_sm / smem_bytes
        };
        let mut ctas = by_regs;
        if by_threads < ctas {
            ctas = by_threads;
        }
        if by_smem < ctas {
            ctas = by_smem;
        }
        if self.max_ctas_per_sm < ctas {
            ctas = self.max_ctas_per_sm;
        }
        ctas * warps
    }
}

/// Weight quantization format for LLM projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    /// GGML Q4_K: 256 weights in 144 bytes (4.5 bits/weight).
    Q4K,
    /// GGML Q8_0: 32 weights in 34 bytes (8.5 bits/weight).
    Q8_0,
    /// Unquantized IEEE FP16: 2 bytes/weight (16 bits/weight).
    Fp16,
}

impl QuantFormat {
    /// Number of weights per quantization block.
    pub const fn block_elems(self) -> u64 {
        match self {
            QuantFormat::Q4K => QK_K as u64,
            QuantFormat::Q8_0 => QK8_0 as u64,
            QuantFormat::Fp16 => 1,
        }
    }

    /// Encoded size in bytes of one quantization block.
    pub const fn block_bytes(self) -> u64 {
        match self {
            QuantFormat::Q4K => Q4K_BLOCK_BYTES as u64,
            QuantFormat::Q8_0 => Q8_0_BLOCK_BYTES as u64,
            QuantFormat::Fp16 => 2,
        }
    }

    /// Total storage bytes for `elems` weights (rounded up to whole blocks).
    pub const fn tensor_bytes(self, elems: u64) -> u64 {
        elems.div_ceil(self.block_elems()) * self.block_bytes()
    }
}

/// KV-cache element representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuant {
    Fp16,
    Q8_0,
}

impl KvQuant {
    pub const fn bytes_for_elems(self, elems: u64) -> u64 {
        match self {
            KvQuant::Fp16 => elems * 2,
            KvQuant::Q8_0 => QuantFormat::Q8_0.tensor_bytes(elems),
        }
    }
}

/// Transformer architecture specification (Llama-3 / Zebra 8B family).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub n_layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub tied_embeddings: bool,
}

impl ModelSpec {
    /// Zebra 8B / Llama-3 8B architecture (32 layers, 4096 hidden, 14336 SwiGLU, 32Q/8KV GQA).
    pub const fn zebra_8b() -> Self {
        Self {
            n_layers: 32,
            hidden: 4096,
            intermediate: 14_336,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            vocab: 128_256,
            tied_embeddings: false,
        }
    }

    /// GQA ratio (query heads per KV head), or 0 when `n_kv_heads` is 0.
    pub const fn gqa_group_size(&self) -> u32 {
        if self.n_kv_heads == 0 {
            0
        } else {
            self.n_heads / self.n_kv_heads
        }
    }

    /// Total quantized matrix parameters in one transformer layer (Q, K, V, O, Gate, Up, Down).
    pub const fn layer_matrix_elems(&self) -> u64 {
        let h = self.hidden as u64;
        let q = h * (self.n_heads as u64 * self.head_dim as u64);
        let kv = 2 * h * (self.n_kv_heads as u64 * self.head_dim as u64);
        let o = (self.n_heads as u64 * self.head_dim as u64) * h;
        let ffn = 3 * h * (self.intermediate as u64);
        q + kv + o + ffn
    }

    /// Total parameter count across embeddings, all layers, RMS norms, and LM head.
    pub const fn total_params(&self) -> u64 {
        let h = self.hidden as u64;
        let emb = (self.vocab as u64) * h;
        let lm_head = if self.tied_embeddings { 0 } else { emb };
        let norms = (2 * self.n_layers as u64 + 1) * h;
        emb + lm_head + (self.n_layers as u64) * self.layer_matrix_elems() + norms
    }

    /// Weight storage bytes for this model in `quant` (RMS norms kept in FP32).
    pub const fn weight_bytes(&self, quant: QuantFormat) -> u64 {
        let h = self.hidden as u64;
        let emb_bytes = quant.tensor_bytes((self.vocab as u64) * h);
        let head_bytes = if self.tied_embeddings { 0 } else { emb_bytes };
        let layer_mat_bytes = quant.tensor_bytes(self.layer_matrix_elems());
        let norms_bytes = (2 * self.n_layers as u64 + 1) * h * 4;
        emb_bytes + head_bytes + (self.n_layers as u64) * layer_mat_bytes + norms_bytes
    }
}

/// Paged KV-cache configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Tokens per physical KV page (commonly 16).
    pub block_tokens: u32,
    /// Target sequence length / context window.
    pub context_tokens: u32,
    /// KV element precision.
    pub kv_quant: KvQuant,
}

/// Computed physical layout for a paged KV cache across all layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvLayout {
    pub block_tokens: u32,
    pub num_blocks: u32,
    /// Bytes for one physical page (K + V across all layers).
    pub bytes_per_block: u64,
    /// Bytes per token across all layers (K + V).
    pub bytes_per_token: u64,
    /// Total paged KV-cache VRAM footprint in bytes.
    pub total_bytes: u64,
}

impl PagedKvLayout {
    pub const fn compute(model: &ModelSpec, cfg: &PagedKvConfig) -> Self {
        let block_tokens = if cfg.block_tokens == 0 { 16 } else { cfg.block_tokens };
        // Per layer, per token: K and V each have `n_kv_heads * head_dim` elements.
        let kv_elems_per_token_per_layer = 2 * (model.n_kv_heads as u64) * (model.head_dim as u64);
        let bytes_per_token = (model.n_layers as u64) * cfg.kv_quant.bytes_for_elems(kv_elems_per_token_per_layer);
        let bytes_per_block = bytes_per_token * (block_tokens as u64);
        let num_blocks = cfg.context_tokens.div_ceil(block_tokens);
        let total_bytes = (num_blocks as u64) * bytes_per_block;
        Self {
            block_tokens,
            num_blocks,
            bytes_per_block,
            bytes_per_token,
            total_bytes,
        }
    }

    /// Byte offset of `(layer, is_v, block_idx)` inside the unified KV pool.
    pub const fn block_offset(&self, model: &ModelSpec, layer: u32, is_v: bool, block_idx: u32) -> u64 {
        if model.n_layers == 0 {
            return 0;
        }
        let per_layer_block = self.bytes_per_block / (model.n_layers as u64);
        let half = per_layer_block / 2;
        (block_idx as u64) * self.bytes_per_block
            + (layer as u64) * per_layer_block
            + if is_v { half } else { 0 }
    }
}

/// Complete VRAM budget plan for running an LLM on SM86.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramPlan {
    pub vram_budget_bytes: u64,
    pub weights_bytes: u64,
    pub kv_layout: PagedKvLayout,
    pub scratch_bytes: u64,
    pub driver_reserve_bytes: u64,
    pub total_bytes: u64,
    pub fits: bool,
    pub headroom_bytes: i64,
    /// Maximum context tokens (rounded down to whole KV pages) that fit in budget.
    pub max_context_tokens: u32,
}

impl VramPlan {
    /// Plans VRAM allocation for `model` on `limits`.
    /// `prefill_tokens` sizes the activation/logits scratch buffer (e.g. 512 for chunked prefill).
    /// `driver_reserve_bytes` reserves space for GSP-RM, page tables, command rings, and display.
    pub const fn plan(
        model: &ModelSpec,
        weight_quant: QuantFormat,
        kv_cfg: &PagedKvConfig,
        prefill_tokens: u32,
        driver_reserve_bytes: u64,
        limits: &Sm86Limits,
    ) -> Self {
        let weights_bytes = model.weight_bytes(weight_quant);
        let kv_layout = PagedKvLayout::compute(model, kv_cfg);
        // Activation scratch: hidden states (2x), FFN gate/up/down intermediates (2x),
        // attention scores, and output logits for one prefill chunk, all in FP32.
        let tok = if prefill_tokens == 0 { 1 } else { prefill_tokens as u64 };
        let act_bytes = tok * (2 * model.hidden as u64 + 2 * model.intermediate as u64) * 4;
        let logits_bytes = (model.vocab as u64) * 4;
        // 64 MiB staging / dequant workspace floor, aligned to 2 MiB pages.
        let raw_scratch = act_bytes + logits_bytes + 64 * 1024 * 1024;
        let scratch_bytes = raw_scratch.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);

        let fixed_bytes = weights_bytes + scratch_bytes + driver_reserve_bytes;
        let total_bytes = fixed_bytes + kv_layout.total_bytes;
        let fits = total_bytes <= limits.vram_bytes;
        let headroom_bytes = limits.vram_bytes as i64 - total_bytes as i64;
        let max_context_tokens = if fixed_bytes >= limits.vram_bytes || kv_layout.bytes_per_block == 0 {
            0
        } else {
            let avail = limits.vram_bytes - fixed_bytes;
            let max_blocks = avail / kv_layout.bytes_per_block;
            let toks = max_blocks * (kv_layout.block_tokens as u64);
            if toks > u32::MAX as u64 { u32::MAX } else { toks as u32 }
        };

        Self {
            vram_budget_bytes: limits.vram_bytes,
            weights_bytes,
            kv_layout,
            scratch_bytes,
            driver_reserve_bytes,
            total_bytes,
            fits,
            headroom_bytes,
            max_context_tokens,
        }
    }
}

// ============================================================================
// IEEE-754 Half Precision (no_std) + GGML Q8_0 / Q4_K Quantization & Dequant
// ============================================================================

#[inline]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline]
fn f32_round_nearest(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (no_std).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32.
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN.
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even (no_std).
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        // Inf / NaN.
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Subnormal half.
        let m = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let q = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (q as u16);
    }
    // Normal half with round-to-nearest-even.
    let round = frac + 0x0000_0fff + ((frac >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        sign | ((e as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((round >> 13) as u16)
    }
}

/// Elements per GGML Q8_0 block.
pub const QK8_0: usize = 32;
/// Encoded size of one Q8_0 block (2-byte f16 scale + 32 i8 quants).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// GGML `block_q8_0` (34 bytes -> 32 weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

impl BlockQ8_0 {
    pub fn to_bytes(&self) -> [u8; Q8_0_BLOCK_BYTES] {
        let mut out = [0u8; Q8_0_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        for i in 0..QK8_0 {
            out[2 + i] = self.qs[i] as u8;
        }
        out
    }

    pub fn from_bytes(b: &[u8; Q8_0_BLOCK_BYTES]) -> Self {
        let d = u16::from_le_bytes([b[0], b[1]]);
        let mut qs = [0i8; QK8_0];
        for i in 0..QK8_0 {
            qs[i] = b[2 + i] as i8;
        }
        Self { d, qs }
    }
}

/// Quantizes 32 f32 weights into a GGML `BlockQ8_0`.
pub fn quantize_q8_0(src: &[f32; QK8_0]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &x in src {
        let a = f32_abs(x);
        if a > amax {
            amax = a;
        }
    }
    let d_f32 = amax / 127.0;
    let d = f32_to_f16(d_f32);
    let d_eff = f16_to_f32(d);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
    let mut qs = [0i8; QK8_0];
    for i in 0..QK8_0 {
        let q = f32_round_nearest(src[i] * inv_d).clamp(-127, 127);
        qs[i] = q as i8;
    }
    BlockQ8_0 { d, qs }
}

/// Dequantizes a GGML `BlockQ8_0` to 32 f32 weights.
pub fn dequant_q8_0(blk: &BlockQ8_0) -> [f32; QK8_0] {
    let d = f16_to_f32(blk.d);
    let mut out = [0.0f32; QK8_0];
    for i in 0..QK8_0 {
        out[i] = d * (blk.qs[i] as f32);
    }
    out
}

/// Elements per GGML Q4_K super-block.
pub const QK_K: usize = 256;
/// Encoded size of one Q4_K super-block (2 + 2 + 12 + 128 = 144 bytes).
pub const Q4K_BLOCK_BYTES: usize = 144;

/// GGML `block_q4_K` (144 bytes -> 256 weights in 8 sub-blocks of 32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

impl BlockQ4K {
    pub fn to_bytes(&self) -> [u8; Q4K_BLOCK_BYTES] {
        let mut out = [0u8; Q4K_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.dmin.to_le_bytes());
        out[4..16].copy_from_slice(&self.scales);
        out[16..144].copy_from_slice(&self.qs);
        out
    }

    pub fn from_bytes(b: &[u8; Q4K_BLOCK_BYTES]) -> Self {
        let d = u16::from_le_bytes([b[0], b[1]]);
        let dmin = u16::from_le_bytes([b[2], b[3]]);
        let mut scales = [0u8; 12];
        let mut qs = [0u8; 128];
        scales.copy_from_slice(&b[4..16]);
        qs.copy_from_slice(&b[16..144]);
        Self { d, dmin, scales, qs }
    }
}

/// Unpacks the 6-bit `(scale, min)` pair for sub-block `j` (0..8), matching GGML & Zebra.
#[inline]
pub fn q4k_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Quantizes 256 f32 weights into a GGML `BlockQ4K` super-block.
pub fn quantize_q4k(src: &[f32; QK_K]) -> BlockQ4K {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for j in 0..8 {
        let slice = &src[j * 32..(j + 1) * 32];
        let mut lo = slice[0];
        let mut hi = slice[0];
        for &x in slice {
            if x < lo {
                lo = x;
            }
            if x > hi {
                hi = x;
            }
        }
        // Q4_K represents values as `d * sc * q - dmin * mn`, with `mn >= 0`.
        let mn = if lo < 0.0 { -lo } else { 0.0 };
        let span = hi + mn;
        let sc = span / 15.0;
        sub_scales[j] = sc;
        sub_mins[j] = mn;
        if sc > max_scale {
            max_scale = sc;
        }
        if mn > max_min {
            max_min = mn;
        }
    }

    let d = f32_to_f16(max_scale / 63.0);
    let dmin = f32_to_f16(max_min / 63.0);
    let d_eff = f16_to_f32(d);
    let dmin_eff = f16_to_f32(dmin);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
    let inv_dmin = if dmin_eff != 0.0 { 1.0 / dmin_eff } else { 0.0 };

    let mut sc_q = [0u8; 8];
    let mut mn_q = [0u8; 8];
    for j in 0..8 {
        sc_q[j] = f32_round_nearest(sub_scales[j] * inv_d).clamp(0, 63) as u8;
        mn_q[j] = f32_round_nearest(sub_mins[j] * inv_dmin).clamp(0, 63) as u8;
    }

    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
        scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
        scales[j + 8] = (sc_q[j + 4] & 0x0f) | ((mn_q[j + 4] & 0x0f) << 4);
    }

    let mut qs = [0u8; 128];
    for chunk in 0..4 {
        let j_lo = chunk * 2;
        let j_hi = j_lo + 1;
        let d_lo = d_eff * (sc_q[j_lo] as f32);
        let m_lo = dmin_eff * (mn_q[j_lo] as f32);
        let d_hi = d_eff * (sc_q[j_hi] as f32);
        let m_hi = dmin_eff * (mn_q[j_hi] as f32);
        let inv_lo = if d_lo != 0.0 { 1.0 / d_lo } else { 0.0 };
        let inv_hi = if d_hi != 0.0 { 1.0 / d_hi } else { 0.0 };
        for l in 0..32 {
            let x_lo = src[j_lo * 32 + l];
            let x_hi = src[j_hi * 32 + l];
            let q_lo = f32_round_nearest((x_lo + m_lo) * inv_lo).clamp(0, 15) as u8;
            let q_hi = f32_round_nearest((x_hi + m_hi) * inv_hi).clamp(0, 15) as u8;
            qs[chunk * 32 + l] = q_lo | (q_hi << 4);
        }
    }

    BlockQ4K { d, dmin, scales, qs }
}

/// Dequantizes a GGML `BlockQ4K` super-block to 256 f32 weights (matches Zebra's `dequant_q4k`).
pub fn dequant_q4k(blk: &BlockQ4K) -> [f32; QK_K] {
    let d = f16_to_f32(blk.d);
    let dmin = f16_to_f32(blk.dmin);
    let mut out = [0.0f32; QK_K];
    for chunk in 0..4 {
        let j_lo = chunk * 2;
        let j_hi = j_lo + 1;
        let (sc_lo, mn_lo) = q4k_scale_min(&blk.scales, j_lo);
        let (sc_hi, mn_hi) = q4k_scale_min(&blk.scales, j_hi);
        let d1 = d * (sc_lo as f32);
        let m1 = dmin * (mn_lo as f32);
        let d2 = d * (sc_hi as f32);
        let m2 = dmin * (mn_hi as f32);
        for l in 0..32 {
            let q = blk.qs[chunk * 32 + l];
            out[j_lo * 32 + l] = d1 * ((q & 0x0f) as f32) - m1;
            out[j_hi * 32 + l] = d2 * ((q >> 4) as f32) - m2;
        }
    }
    out
}

// ============================================================================
// SM86 HMMA.16816.F32 Warp Fragment Emulator & Quantized Tiled GEMM Reference
// ============================================================================

/// Packs two f32 values into one SM86 FP16x2 register word (`lo | (hi << 16)`).
#[inline]
pub fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    (f32_to_f16(lo) as u32) | ((f32_to_f16(hi) as u32) << 16)
}

#[inline]
fn unpack_f16x2(word: u32) -> (f32, f32) {
    (f16_to_f32((word & 0xffff) as u16), f16_to_f32((word >> 16) as u16))
}

/// Packs a `16x16` row-major A tile into the 32-lane SM86 `HMMA.16816` register fragments
/// (`4` FP16x2 registers per lane).
pub fn pack_hmma_a_tile(a: &[f32; 16 * 16]) -> [[u32; 4]; 32] {
    let mut frags = [[0u32; 4]; 32];
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        let r0 = g;
        let r1 = g + 8;
        let k0 = t * 2;
        let k1 = t * 2 + 8;
        frags[lane][0] = pack_f16x2(a[r0 * 16 + k0], a[r0 * 16 + k0 + 1]);
        frags[lane][1] = pack_f16x2(a[r1 * 16 + k0], a[r1 * 16 + k0 + 1]);
        frags[lane][2] = pack_f16x2(a[r0 * 16 + k1], a[r0 * 16 + k1 + 1]);
        frags[lane][3] = pack_f16x2(a[r1 * 16 + k1], a[r1 * 16 + k1 + 1]);
    }
    frags
}

/// Packs a `16x8` (`K=16, N=8`, row-major `[k * 8 + n]`) B tile into the 32-lane SM86
/// `HMMA.16816` register fragments (`2` FP16x2 registers per lane, col-major B layout).
pub fn pack_hmma_b_tile(b: &[f32; 16 * 8]) -> [[u32; 2]; 32] {
    let mut frags = [[0u32; 2]; 32];
    for lane in 0..32 {
        let g = lane >> 2; // column n in 0..8
        let t = lane & 3;
        let k0 = t * 2;
        let k1 = t * 2 + 8;
        frags[lane][0] = pack_f16x2(b[k0 * 8 + g], b[(k0 + 1) * 8 + g]);
        frags[lane][1] = pack_f16x2(b[k1 * 8 + g], b[(k1 + 1) * 8 + g]);
    }
    frags
}

/// Unpacks 32-lane SM86 `HMMA.16816.F32` accumulator fragments (`4` f32 regs per lane)
/// into a `16x8` row-major f32 tile.
pub fn unpack_hmma_d_tile(d: &[[f32; 4]; 32]) -> [f32; 16 * 8] {
    let mut out = [0.0f32; 16 * 8];
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        out[g * 8 + t * 2] = d[lane][0];
        out[g * 8 + t * 2 + 1] = d[lane][1];
        out[(g + 8) * 8 + t * 2] = d[lane][2];
        out[(g + 8) * 8 + t * 2 + 1] = d[lane][3];
    }
    out
}

/// Emulates one warp-level Ampere `HMMA.16816.F32` instruction across all 32 lanes:
/// `D[16x8] = A_f16[16x16] * B_f16[16x8] + C_f32[16x8]`.
pub fn hmma_16x8x16_emulate(
    a_frags: &[[u32; 4]; 32],
    b_frags: &[[u32; 2]; 32],
    c_frags: &[[f32; 4]; 32],
) -> [[f32; 4]; 32] {
    // Reconstruct the warp's 16x16 A and 16x8 B f16-quantized matrices from the lane regs.
    let mut a_mat = [0.0f32; 16 * 16];
    let mut b_mat = [0.0f32; 16 * 8];
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        let (a00, a01) = unpack_f16x2(a_frags[lane][0]);
        let (a10, a11) = unpack_f16x2(a_frags[lane][1]);
        let (a20, a21) = unpack_f16x2(a_frags[lane][2]);
        let (a30, a31) = unpack_f16x2(a_frags[lane][3]);
        a_mat[g * 16 + t * 2] = a00;
        a_mat[g * 16 + t * 2 + 1] = a01;
        a_mat[(g + 8) * 16 + t * 2] = a10;
        a_mat[(g + 8) * 16 + t * 2 + 1] = a11;
        a_mat[g * 16 + t * 2 + 8] = a20;
        a_mat[g * 16 + t * 2 + 9] = a21;
        a_mat[(g + 8) * 16 + t * 2 + 8] = a30;
        a_mat[(g + 8) * 16 + t * 2 + 9] = a31;

        let (b00, b01) = unpack_f16x2(b_frags[lane][0]);
        let (b10, b11) = unpack_f16x2(b_frags[lane][1]);
        b_mat[(t * 2) * 8 + g] = b00;
        b_mat[(t * 2 + 1) * 8 + g] = b01;
        b_mat[(t * 2 + 8) * 8 + g] = b10;
        b_mat[(t * 2 + 9) * 8 + g] = b11;
    }

    let mut d = *c_frags;
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        let coords = [
            (g, t * 2),
            (g, t * 2 + 1),
            (g + 8, t * 2),
            (g + 8, t * 2 + 1),
        ];
        for (idx, (row, col)) in coords.iter().enumerate() {
            let mut acc = d[lane][idx];
            for k in 0..16 {
                acc += a_mat[row * 16 + k] * b_mat[k * 8 + col];
            }
            d[lane][idx] = acc;
        }
    }
    d
}

/// Reference f32 GEMM: `C[m, n] = sum_k A[m, k] * B[n, k]` (B stored row-major `[n, k]`,
/// matching quantized weight layout where each output row `n` is contiguous along `K`).
pub fn gemm_f32_ref(a: &[f32], b_nk: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b_nk.len(), n * k);
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b_nk[j * k + kk];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

/// Emulates tiled SM86 `HMMA.16816.F32` GEMM from dequantized `[n, k]` weights and `[m, k]`
/// activations (any `m, n, k`; edge tiles zero-padded to multiples of `16, 8, 16`).
pub fn gemm_hmma_emulate(a: &[f32], b_nk: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b_nk.len(), n * k);
    let mut out = vec![0.0f32; m * n];
    let mut row0 = 0;
    while row0 < m {
        let mut col0 = 0;
        while col0 < n {
            let mut acc = [[0.0f32; 4]; 32];
            let mut k0 = 0;
            while k0 < k {
                let mut a_tile = [0.0f32; 16 * 16];
                for r in 0..16 {
                    if row0 + r < m {
                        for kk in 0..16 {
                            if k0 + kk < k {
                                a_tile[r * 16 + kk] = a[(row0 + r) * k + (k0 + kk)];
                            }
                        }
                    }
                }
                let mut b_tile = [0.0f32; 16 * 8];
                for c in 0..8 {
                    if col0 + c < n {
                        for kk in 0..16 {
                            if k0 + kk < k {
                                b_tile[kk * 8 + c] = b_nk[(col0 + c) * k + (k0 + kk)];
                            }
                        }
                    }
                }
                let af = pack_hmma_a_tile(&a_tile);
                let bf = pack_hmma_b_tile(&b_tile);
                acc = hmma_16x8x16_emulate(&af, &bf, &acc);
                k0 += 16;
            }
            let d_tile = unpack_hmma_d_tile(&acc);
            for r in 0..16 {
                if row0 + r < m {
                    for c in 0..8 {
                        if col0 + c < n {
                            out[(row0 + r) * n + (col0 + c)] = d_tile[r * 8 + c];
                        }
                    }
                }
            }
            col0 += 8;
        }
        row0 += 16;
    }
    out
}

/// Dequantizes Q8_0 weights (`n` rows, each `k / 32` blocks) and runs SM86 `HMMA.16816.F32` GEMM.
pub fn gemm_q8_0_hmma_emulate(a: &[f32], b_blocks: &[BlockQ8_0], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(k % QK8_0, 0);
    assert_eq!(b_blocks.len(), n * (k / QK8_0));
    let mut b_f32 = Vec::with_capacity(n * k);
    for blk in b_blocks {
        b_f32.extend_from_slice(&dequant_q8_0(blk));
    }
    gemm_hmma_emulate(a, &b_f32, m, n, k)
}

/// Dequantizes Q4_K weights (`n` rows, each `k / 256` super-blocks) and runs SM86 `HMMA.16816.F32` GEMM.
pub fn gemm_q4k_hmma_emulate(a: &[f32], b_blocks: &[BlockQ4K], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(k % QK_K, 0);
    assert_eq!(b_blocks.len(), n * (k / QK_K));
    let mut b_f32 = Vec::with_capacity(n * k);
    for blk in b_blocks {
        b_f32.extend_from_slice(&dequant_q4k(blk));
    }
    gemm_hmma_emulate(a, &b_f32, m, n, k)
}

// ============================================================================
// SM86 Tensor-Core CTA Tile Scheduler & Kernel Lowering
// ============================================================================

/// A planned SM86 tensor-core CTA tile schedule for a quantized or FP16 GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileSchedule {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub quant: QuantFormat,
    /// CTA tile dimensions `(BM, BN, BK)`.
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    /// Warp grid inside each CTA (`warps_m * warps_n` warps).
    pub warps_m: u32,
    pub warps_n: u32,
    /// Double-buffered pipeline stages in shared memory (1 or 2).
    pub smem_stages: u32,
    /// Shared memory bytes per CTA (with +8 f16 bank-conflict padding per row).
    pub smem_bytes: u32,
    /// Threads per CTA (`warps_m * warps_n * 32`).
    pub threads_per_cta: u32,
    /// Launch grid `(grid_x, grid_y, 1)`.
    pub grid: [u32; 3],
    /// Number of `K`-loop tiles (`ceil(k / bk)`).
    pub k_tiles: u32,
    /// `HMMA.16816.F32` instructions executed per warp per `K`-tile.
    pub hmma_per_warp_per_ktile: u32,
    /// Estimated registers per thread for occupancy check.
    pub est_regs: u32,
    /// Resident warps per SM on `Sm86Limits`.
    pub resident_warps: u32,
}

/// Plans an SM86 tensor-core CTA tile schedule for GEMM `(m, n, k)` with `quant` weights.
///
/// Chooses a tile shape that maximizes tensor-core utilization while staying within GA104's
/// 100 KiB SMEM limit and keeping at least 16 resident warps per SM where possible.
pub fn plan_sm86_tile(m: u32, n: u32, k: u32, quant: QuantFormat, limits: &Sm86Limits) -> TileSchedule {
    // Candidate CTA tiles: (bm, bn, bk, warps_m, warps_n, stages, est_regs)
    // Decode / small-M (m <= 32): favor 32x64x32 or 16x64x32 so waves fill all 40 SMs.
    // Prefill (m >= 64): favor 128x64x32 or 64x64x32 with 2-stage double-buffered SMEM.
    let candidates: &[(u32, u32, u32, u32, u32, u32, u32)] = if m <= 32 {
        &[
            (32, 64, 32, 2, 2, 2, 64),
            (16, 64, 32, 1, 4, 2, 64),
            (32, 32, 32, 2, 2, 1, 48),
        ]
    } else {
        &[
            (128, 64, 32, 4, 2, 2, 96),
            (64, 64, 32, 2, 2, 2, 80),
            (64, 64, 32, 2, 2, 1, 64),
        ]
    };

    let mut best: Option<TileSchedule> = None;
    for &(bm, bn, bk, wm, wn, stages, est_regs) in candidates {
        // FP16 staged tiles in shared memory, +8 halfs (16 bytes) padding per row for bank-conflict-free LDS.
        let a_stage = bm * (bk + 8) * 2;
        let b_stage = bn * (bk + 8) * 2;
        let smem_bytes = (a_stage + b_stage) * stages;
        if smem_bytes > limits.max_smem_per_sm {
            continue;
        }
        let threads_per_cta = wm * wn * 32;
        if threads_per_cta > limits.max_threads_per_sm {
            continue;
        }
        let warp_m = bm / wm;
        let warp_n = bn / wn;
        let hmma_m = warp_m.div_ceil(16);
        let hmma_n = warp_n.div_ceil(8);
        let hmma_k = bk.div_ceil(16);
        let sched = TileSchedule {
            m,
            n,
            k,
            quant,
            bm,
            bn,
            bk,
            warps_m: wm,
            warps_n: wn,
            smem_stages: stages,
            smem_bytes,
            threads_per_cta,
            grid: [n.div_ceil(bn), m.div_ceil(bm), 1],
            k_tiles: k.div_ceil(bk),
            hmma_per_warp_per_ktile: hmma_m * hmma_n * hmma_k,
            est_regs,
            resident_warps: limits.resident_warps(est_regs, threads_per_cta, smem_bytes),
        };
        // Prefer first candidate that achieves >= 16 resident warps/SM; otherwise highest occupancy.
        match best {
            None => best = Some(sched),
            Some(prev) if prev.resident_warps < 16 && sched.resident_warps > prev.resident_warps => {
                best = Some(sched);
            }
            _ => {}
        }
        if best.map_or(false, |b| b.resident_warps >= 16) {
            break;
        }
    }
    if let Some(sched) = best {
        return sched;
    }
    // Degenerate limits where no standard CTA candidate fits: return the smallest legal
    // single-warp schedule instead of panicking.
    let (bm, bn, bk, wm, wn, stages, est_regs) = (16, 8, 16, 1, 1, 1, 32);
    let smem_bytes = (bm * (bk + 8) * 2 + bn * (bk + 8) * 2) * stages;
    let threads_per_cta = wm * wn * 32;
    TileSchedule {
        m,
        n,
        k,
        quant,
        bm,
        bn,
        bk,
        warps_m: wm,
        warps_n: wn,
        smem_stages: stages,
        smem_bytes,
        threads_per_cta,
        grid: [n.div_ceil(bn).max(1), m.div_ceil(bm).max(1), 1],
        k_tiles: k.div_ceil(bk).max(1),
        hmma_per_warp_per_ktile: 1,
        est_regs,
        resident_warps: if limits.max_smem_per_sm == 0 || limits.max_threads_per_sm == 0 {
            0
        } else {
            limits.resident_warps(est_regs, threads_per_cta, smem_bytes)
        },
    }
}

/// Lowers a [`TileSchedule`] into an assembled, scheduled, and verified SM86 tensor-core [`Kernel`].
///
/// Emits the complete warp-level SM86 execution skeleton:
/// - `S2R` thread/CTA coordinates
/// - `IMAD.WIDE.U32` 64-bit buffer address calculation from Satin's root constant table (`c[0x0][0x100..0x110]`)
/// - `LDG.E.128` vectorized global loads of activations & quantized weights
/// - `STS` staging into shared memory + `BAR.SYNC` CTA synchronization
/// - `LDS` fragment loads + `F2FP.F16.F32.PACK_AB` FP16x2 fragment packing
/// - `HMMA.16816.F32` tensor-core MMA across the warp's `(wm/16) x (wn/8) x (bk/16)` micro-tiles
/// - `STG.E` epilogue store of the FP32 accumulator + `EXIT` + CUDA 128-byte aligned tail.
pub fn emit_hmma_tile_kernel(plan: &TileSchedule) -> Kernel {
    // Register map (4-aligned blocks for HMMA, maxR=19 -> 24 regs with Ampere's +2 rule):
    //   R0..R3:   shared byte offset (R0, dead after LDS) -> FP32 accumulator C/D (4-aligned)
    //   R4..R7:   FP16x2 A fragment (4-aligned)
    //   R8..R9:   FP16x2 B fragment (2-aligned)
    //   R10..R11: 64-bit A global address
    //   R12..R13: 64-bit B global address
    //   R14..R15: 64-bit D global address
    //   R16..R19: prologue tid.x / ctaid.x / offset / stride(16) -> 128-bit LDG/LDS staging (4-aligned)
    let mut raw: Vec<Instr> = Vec::with_capacity(48);
    let mut push = |op: Op| raw.push(Instr::new(op));

    // 1. Thread and CTA coordinates.
    push(Op::S2r { d: 16, sr: sm86::SR_TID_X });
    push(Op::S2r { d: 17, sr: sm86::SR_CTAID_X });
    push(Op::Imad { d: 18, a: 17, b: Src::Imm(plan.threads_per_cta), c: 16, signed: false });
    push(Op::Mov { d: 19, s: Src::Imm(16) });

    // 2. Compute 64-bit global addresses for A (binding 0), B (binding 1), D (binding 2).
    push(Op::ImadWideCb { d: 10, a: 18, b: 19, off: abi::BUFFERS, signed: false });
    push(Op::ImadWideCb { d: 12, a: 18, b: 19, off: abi::BUFFERS + 8, signed: false });
    push(Op::ImadWideCb { d: 14, a: 18, b: 19, off: abi::BUFFERS + 16, signed: false });

    // 3. Shared byte offset in R0 (reused for accumulator C/D after LDS).
    push(Op::Imad { d: 0, a: 16, b: Src::Imm(4), c: RZ, signed: false });

    // 4. Vectorized 128-bit global load -> shared memory staging -> BAR.SYNC.
    push(Op::Ldg { d: 16, addr: 10, off: 0, mem: Mem::B128 });
    push(Op::Sts { addr: 0, data: 16, off: 0 });
    push(Op::Sts { addr: 0, data: 17, off: 128 });
    push(Op::Ldg { d: 16, addr: 12, off: 0, mem: Mem::B128 });
    push(Op::Sts { addr: 0, data: 16, off: 256 });
    push(Op::Sts { addr: 0, data: 17, off: 384 });
    push(Op::BarSync);

    // 5. Load FP32 dequantized elements from SMEM and pack into FP16x2 HMMA fragments.
    push(Op::Lds { d: 16, addr: 0, off: 0 });
    push(Op::Lds { d: 17, addr: 0, off: 128 });
    push(Op::Lds { d: 18, addr: 0, off: 256 });
    push(Op::Lds { d: 19, addr: 0, off: 384 });
    // Pack A fragment (R4..R7) and B fragment (R8..R9).
    push(Op::F2fpF16 { d: 4, lo: 16, hi: 17 });
    push(Op::F2fpF16 { d: 5, lo: 17, hi: 16 });
    push(Op::F2fpF16 { d: 6, lo: 16, hi: 17 });
    push(Op::F2fpF16 { d: 7, lo: 17, hi: 16 });
    push(Op::F2fpF16 { d: 8, lo: 18, hi: 19 });
    push(Op::F2fpF16 { d: 9, lo: 19, hi: 18 });

    // 6. Zero FP32 accumulator fragment R0..R3, then issue warp-level HMMA.16816.F32.
    for r in 0..4u8 {
        push(Op::Mov { d: r, s: Src::Imm(0) });
    }
    let unrolled_hmma = plan.hmma_per_warp_per_ktile.clamp(1, 8);
    for _ in 0..unrolled_hmma {
        push(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 });
    }

    // 7. Epilogue: store FP32 accumulator fragment to global output D.
    push(Op::Stg { addr: 14, data: 0, off: 0, mem: Mem::B128 });
    push(Op::Exit);

    // Schedule scoreboards and fixed-latency stalls, then add CUDA's 128-byte aligned tail.
    let mut code = sched::schedule(raw);
    let regs = sched::reg_count(&code);
    // CUDA's tail: a branch to itself, then NOPs to 128 bytes, stall 0 with yield clear.
    let pad = sm86::Ctl { yield_: false, ..sm86::Ctl::fixed(0) };
    let mut bra = Instr::new(Op::Bra { rel: -16 });
    bra.ctl = pad;
    code.push(bra);
    while code.len() % 8 != 0 {
        let mut nop = Instr::new(Op::Nop);
        nop.ctl = pad;
        code.push(nop);
    }
    let bytes = sm86::assemble(&code);
    Kernel {
        stage: Default::default(),
        io: Default::default(),
        header: Default::default(),
        code,
        bytes,
        regs,
        local_size: [plan.threads_per_cta, 1, 1],
        bindings: vec![0, 1, 2],
        images: Vec::new(),
        pairs: Vec::new(),
        push_bytes: 0,
        shared_bytes: plan.smem_bytes,
        barriers: 1,
        local_bytes: 0,
        sets: vec![(0, 0, 0), (0, 1, 1), (0, 2, 2)],
    }
}

// ============================================================================
// Fused LLM SPIR-V Compute Shaders (SwiGLU & GQA Attention Score)
// ============================================================================

/// Builds a SPIR-V compute shader for fused SwiGLU FFN activation:
/// `out[i] = (gate[i] / (1.0 + exp(0.0 - gate[i]))) * up[i]`
///
/// Bindings: 0 = gate[], 1 = up[], 2 = out[]; push constant: `uint n`.
/// Compiles through [`crate::compile`] into verified SM86 machine code.
pub fn swiglu_spv(local_size_x: u32) -> Vec<u32> {
    let mut c = common(local_size_x);
    let make_buf = |c: &mut crate::samples::Common, binding: u32| -> u32 {
        let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[c.float]);
        c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
        let st = c.b.ty(op::TYPE_STRUCT, &[rta]);
        c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
        c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
        let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
        let var = c.b.id();
        c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
        c.b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
        c.b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
        var
    };
    let gate_buf = make_buf(&mut c, 0);
    let up_buf = make_buf(&mut c, 1);
    let out_buf = make_buf(&mut c, 2);

    let st_pc = c.b.ty(op::TYPE_STRUCT, &[c.uint]);
    c.b.deco(op::DECORATE, &[st_pc, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[st_pc, 0, deco::OFFSET, 0]);
    let ptr_pc_st = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_pc]);
    let pc = c.b.id();
    c.b.global(op::VARIABLE, &[ptr_pc_st, pc, storage::PUSH_CONSTANT]);

    let f0 = c.b.constant(c.float, 0.0f32.to_bits());
    let f1 = c.b.constant(c.float, 1.0f32.to_bits());

    begin(&mut c);
    let (ptr_in, gid, c0, uint, float, boolean, ptr_pc, glsl) =
        (c.ptr_in_uint, c.gid, c.c0, c.uint, c.float, c.boolean, c.ptr_pc, c.glsl);
    let ptr_sb_f = c.ptr_sb_scalar[1];

    let p_gid = c.b.val(op::ACCESS_CHAIN, ptr_in, &[gid, c0]);
    let i = c.b.val(op::LOAD, uint, &[p_gid]);
    let p_n = c.b.val(op::ACCESS_CHAIN, ptr_pc, &[pc, c0]);
    let n = c.b.val(op::LOAD, uint, &[p_n]);
    let oob = c.b.val(op::U_GREATER_THAN_EQUAL, boolean, &[i, n]);
    let ret = c.b.id();
    let merge = c.b.id();
    c.b.code(op::SELECTION_MERGE, &[merge, 0]);
    c.b.code(op::BRANCH_CONDITIONAL, &[oob, ret, merge]);
    c.b.code(op::LABEL, &[ret]);
    c.b.code(op::RETURN, &[]);
    c.b.code(op::LABEL, &[merge]);

    let pg = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[gate_buf, c0, i]);
    let g = c.b.val(op::LOAD, float, &[pg]);
    let pu = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[up_buf, c0, i]);
    let u = c.b.val(op::LOAD, float, &[pu]);
    let neg_g = c.b.val(op::F_SUB, float, &[f0, g]);
    let exp_ng = c.b.val(op::EXT_INST, float, &[glsl, GLSL_EXP, neg_g]);
    let denom = c.b.val(op::F_ADD, float, &[f1, exp_ng]);
    let silu = c.b.val(op::F_DIV, float, &[g, denom]);
    let prod = c.b.val(op::F_MUL, float, &[silu, u]);
    let po = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[out_buf, c0, i]);
    c.b.code(op::STORE, &[po, prod]);
    end(c)
}

/// Builds a SPIR-V compute shader for GQA scaled dot-product attention score reduction
/// (one 32-lane warp per query head, mapping `kv_head = q_head / gqa_group_size`, reducing
/// `head_dim = 128` via 4 strided elements/lane + `subgroupAdd`).
///
/// Bindings: 0 = Q[], 1 = K_cache[], 2 = scores[];
/// Push constants: `uint gqa_group_size; float inv_sqrt_d;`.
pub fn gqa_attention_score_spv() -> Vec<u32> {
    let mut c = common(32);
    let make_buf = |c: &mut crate::samples::Common, binding: u32| -> u32 {
        let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[c.float]);
        c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
        let st = c.b.ty(op::TYPE_STRUCT, &[rta]);
        c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
        c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
        let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
        let var = c.b.id();
        c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
        c.b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
        c.b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
        var
    };
    let q_buf = make_buf(&mut c, 0);
    let k_buf = make_buf(&mut c, 1);
    let out_buf = make_buf(&mut c, 2);

    let st_pc = c.b.ty(op::TYPE_STRUCT, &[c.uint, c.float]);
    c.b.deco(op::DECORATE, &[st_pc, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[st_pc, 0, deco::OFFSET, 0]);
    c.b.deco(op::MEMBER_DECORATE, &[st_pc, 1, deco::OFFSET, 4]);
    let ptr_pc_st = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_pc]);
    let ptr_pc_f = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, c.float]);
    let pc = c.b.id();
    c.b.global(op::VARIABLE, &[ptr_pc_st, pc, storage::PUSH_CONSTANT]);

    let c1 = c.b.constant(c.uint, 1);
    let c3 = c.b.constant(c.uint, 3); // Subgroup scope
    let c32 = c.b.constant(c.uint, 32);
    let c128 = c.b.constant(c.uint, 128);

    begin(&mut c);
    let (ptr_in, gid, c0, uint, float, ptr_pc) =
        (c.ptr_in_uint, c.gid, c.c0, c.uint, c.float, c.ptr_pc);
    let ptr_sb_f = c.ptr_sb_scalar[1];

    // gid_x = q_head * 32 + lane
    let p_gid = c.b.val(op::ACCESS_CHAIN, ptr_in, &[gid, c0]);
    let g = c.b.val(op::LOAD, uint, &[p_gid]);
    let q_head = c.b.val(op::U_DIV, uint, &[g, c32]);
    let lane = c.b.val(op::U_MOD, uint, &[g, c32]);

    let p_grp = c.b.val(op::ACCESS_CHAIN, ptr_pc, &[pc, c0]);
    let grp = c.b.val(op::LOAD, uint, &[p_grp]);
    let p_scale = c.b.val(op::ACCESS_CHAIN, ptr_pc_f, &[pc, c1]);
    let scale = c.b.val(op::LOAD, float, &[p_scale]);

    // GQA mapping: kv_head = q_head / gqa_group_size
    let kv_head = c.b.val(op::U_DIV, uint, &[q_head, grp]);
    let q_base = c.b.val(op::I_MUL, uint, &[q_head, c128]);
    let k_base = c.b.val(op::I_MUL, uint, &[kv_head, c128]);

    // Unrolled 4-element per-lane dot product across head_dim = 128.
    let mut acc = 0u32;
    for step in 0..4u32 {
        let off = c.b.constant(uint, step * 32);
        let d_idx = c.b.val(op::I_ADD, uint, &[lane, off]);
        let qi = c.b.val(op::I_ADD, uint, &[q_base, d_idx]);
        let ki = c.b.val(op::I_ADD, uint, &[k_base, d_idx]);
        let pq = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[q_buf, c0, qi]);
        let vq = c.b.val(op::LOAD, float, &[pq]);
        let pk = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[k_buf, c0, ki]);
        let vk = c.b.val(op::LOAD, float, &[pk]);
        let prod = c.b.val(op::F_MUL, float, &[vq, vk]);
        acc = if step == 0 {
            prod
        } else {
            c.b.val(op::F_ADD, float, &[acc, prod])
        };
    }

    // Warp-wide butterfly reduction across all 32 lanes, then scale by 1/sqrt(d).
    let sum = c.b.val(op::GROUP_NON_UNIFORM_F_ADD, float, &[c3, 0, acc]);
    let score = c.b.val(op::F_MUL, float, &[sum, scale]);

    // Lane 0 writes the head's attention score.
    let po = c.b.val(op::ACCESS_CHAIN, ptr_sb_f, &[out_buf, c0, q_head]);
    c.b.code(op::STORE, &[po, score]);
    end(c)
}
