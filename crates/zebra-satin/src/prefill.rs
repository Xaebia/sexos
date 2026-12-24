// SPDX-License-Identifier: GPL-3.0-only
//! Pure `no_std`-compatible batched prompt prefill tile/chunk planner and fused
//! host reference equivalence kernels.
//!
//! Partitions a prompt of `P` tokens starting at `start_pos` into bounded GPU
//! prefill batches respecting:
//! - maximum batch token limit (`max_batch_tokens`),
//! - VRAM / command-heap scratch budget (`vram_budget`, `scratch_bytes_per_token`, `min_tile_bytes`),
//! - KV-cache page boundaries (`kv_page_tokens`),
//! - tensor-core / matmul tile alignment (`16`, `32`, or `64`),
//! while leaving single-token decode (`P == 1`) completely untouched.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Supported tensor-core / matmul tile alignments for batched prefill.
pub const TILE_ALIGNS: [u32; 3] = [16, 32, 64];

/// Typed errors returned by [`PrefillPlanner::plan`] (zero panics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillError {
    ZeroPromptLen,
    ZeroBatchSize,
    ZeroScratchPerToken,
    ZeroKvPageTokens,
    InvalidTileAlign(u32),
    InsufficientVram { vram_budget: u64, min_tile_bytes: u64 },
    ContextOverflow { start_pos: u64, prompt_len: u64, max_ctx: u64 },
    ArithmeticOverflow,
    AllocationFailed,
}

impl fmt::Display for PrefillError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPromptLen => write!(f, "prompt length must be > 0"),
            Self::ZeroBatchSize => write!(f, "max_batch_tokens must be > 0"),
            Self::ZeroScratchPerToken => write!(f, "scratch_bytes_per_token must be > 0"),
            Self::ZeroKvPageTokens => write!(f, "kv_page_tokens must be > 0"),
            Self::InvalidTileAlign(a) => write!(f, "invalid tile_align {a} (expected 1, 16, 32, or 64)"),
            Self::InsufficientVram { vram_budget, min_tile_bytes } => {
                write!(f, "vram_budget ({vram_budget} B) < min_tile_bytes ({min_tile_bytes} B)")
            }
            Self::ContextOverflow { start_pos, prompt_len, max_ctx } => {
                write!(f, "context overflow: start_pos={start_pos} + prompt_len={prompt_len} > max_ctx={max_ctx}")
            }
            Self::ArithmeticOverflow => write!(f, "u64 arithmetic overflow in prefill planner"),
            Self::AllocationFailed => write!(f, "failed to reserve prefill chunk vector"),
        }
    }
}

/// Configuration for partitioning prompt prefill into bounded GPU batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillConfig {
    /// Maximum tokens per GPU submit (e.g. 64).
    pub max_batch_tokens: u32,
    /// Tensor-core / matmul tile alignment (`16`, `32`, `64`, or `1` for scalar decode).
    pub tile_align: u32,
    /// KV-cache page granularity in tokens (e.g. 16, 32, 64).
    pub kv_page_tokens: u32,
    /// Available VRAM/command scratch budget in bytes.
    pub vram_budget: u64,
    /// Scratch bytes needed per token in a batched submit.
    pub scratch_bytes_per_token: u64,
    /// Minimum VRAM scratch bytes required for a single tile/batch.
    pub min_tile_bytes: u64,
    /// Maximum context length of the KV cache.
    pub max_ctx: u64,
    /// Split chunks so full-page runs align cleanly to `kv_page_tokens` boundaries.
    pub align_kv_pages: bool,
}

impl PrefillConfig {
    /// Validates configuration invariants and returns the effective maximum tokens per batch.
    pub fn validate(&self) -> Result<u32, PrefillError> {
        if self.max_batch_tokens == 0 {
            return Err(PrefillError::ZeroBatchSize);
        }
        if self.scratch_bytes_per_token == 0 {
            return Err(PrefillError::ZeroScratchPerToken);
        }
        if self.kv_page_tokens == 0 {
            return Err(PrefillError::ZeroKvPageTokens);
        }
        if !matches!(self.tile_align, 1 | 16 | 32 | 64) {
            return Err(PrefillError::InvalidTileAlign(self.tile_align));
        }
        let min_req = self.min_tile_bytes.max(self.scratch_bytes_per_token);
        if self.vram_budget < min_req {
            return Err(PrefillError::InsufficientVram {
                vram_budget: self.vram_budget,
                min_tile_bytes: min_req,
            });
        }
        let by_vram = self.vram_budget / self.scratch_bytes_per_token;
        let raw_cap = by_vram.min(self.max_batch_tokens as u64).max(1);
        let aligned_cap = if self.tile_align > 1 && raw_cap >= self.tile_align as u64 {
            (raw_cap / self.tile_align as u64) * self.tile_align as u64
        } else {
            raw_cap
        };
        u32::try_from(aligned_cap).map_err(|_| PrefillError::ArithmeticOverflow)
    }
}

/// One scheduled GPU batch chunk inside a [`PrefillPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunk {
    /// Offset in tokens from the start of the prompt slice `[0..prompt_len)`.
    pub token_offset: usize,
    /// Absolute KV-cache position of the first token in this chunk.
    pub start_pos: u64,
    /// Number of real tokens in this chunk (`1..=effective_batch_tokens`).
    pub token_count: u32,
    /// Padded M dimension for tensor-core / matmul tiles (`next_multiple_of(tile_align)` when within budget).
    pub padded_tokens: u32,
    /// First KV page index touched by this chunk (`start_pos / kv_page_tokens`).
    pub kv_page_start: u64,
    /// Last KV page index touched by this chunk (`(start_pos + token_count - 1) / kv_page_tokens`).
    pub kv_page_end: u64,
    /// Total scratch bytes reserved for this chunk (`padded_tokens * scratch_bytes_per_token`).
    pub scratch_bytes: u64,
    /// True when this is the untouched single-token decode path (`prompt_len == 1`).
    pub is_decode: bool,
}

/// Complete batch schedule for a prompt of `prompt_len` tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub start_pos: u64,
    pub prompt_len: u64,
    pub effective_batch_tokens: u32,
    pub chunks: Vec<PrefillChunk>,
}

impl PrefillPlan {
    /// Number of sequential 1-token submits that would have been required without batching.
    pub fn sequential_submits(&self) -> u64 {
        self.prompt_len
    }

    /// Number of batched GPU submits scheduled (`ceil(P / B)` when aligned).
    pub fn batched_submits(&self) -> u64 {
        self.chunks.len() as u64
    }

    /// Number of GPU submits avoided by batching (`sequential - batched`).
    pub fn submits_saved(&self) -> u64 {
        self.sequential_submits().saturating_sub(self.batched_submits())
    }
}

/// Cumulative submit / dispatch reduction counter across decode and prefill calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchStats {
    pub sequential_submits: u64,
    pub batched_submits: u64,
    pub tokens_processed: u64,
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
}

impl DispatchStats {
    /// Records one `SatinSeq::run` invocation.
    pub fn record(&mut self, tokens: u64, submits: u64, is_decode: bool) {
        self.sequential_submits = self.sequential_submits.saturating_add(tokens);
        self.batched_submits = self.batched_submits.saturating_add(submits);
        self.tokens_processed = self.tokens_processed.saturating_add(tokens);
        if is_decode {
            self.decode_tokens = self.decode_tokens.saturating_add(tokens);
        } else {
            self.prefill_tokens = self.prefill_tokens.saturating_add(tokens);
        }
    }

    /// Speedup in submit count (`sequential_submits / batched_submits`).
    pub fn submit_reduction_ratio(&self) -> f64 {
        if self.batched_submits == 0 {
            1.0
        } else {
            self.sequential_submits as f64 / self.batched_submits as f64
        }
    }
}

/// Pure, bounded tile/chunk planner for batched GPU prompt prefill.
pub struct PrefillPlanner;

impl PrefillPlanner {
    /// Plans how `prompt_len` tokens starting at `start_pos` are partitioned into
    /// optimal GPU prefill batches (keeping `prompt_len == 1` on the untouched decode path).
    pub fn plan(cfg: &PrefillConfig, start_pos: u64, prompt_len: u64) -> Result<PrefillPlan, PrefillError> {
        if prompt_len == 0 {
            return Err(PrefillError::ZeroPromptLen);
        }
        usize::try_from(prompt_len).map_err(|_| PrefillError::ArithmeticOverflow)?;
        let end_pos = start_pos.checked_add(prompt_len).ok_or(PrefillError::ArithmeticOverflow)?;
        if end_pos > cfg.max_ctx {
            return Err(PrefillError::ContextOverflow {
                start_pos,
                prompt_len,
                max_ctx: cfg.max_ctx,
            });
        }

        let effective_batch_tokens = cfg.validate()?;

        // Keep single-token decode path 100% intact.
        if prompt_len == 1 {
            let page = start_pos / cfg.kv_page_tokens as u64;
            let mut chunks = Vec::new();
            chunks.try_reserve_exact(1).map_err(|_| PrefillError::AllocationFailed)?;
            chunks.push(PrefillChunk {
                token_offset: 0,
                start_pos,
                token_count: 1,
                padded_tokens: 1,
                kv_page_start: page,
                kv_page_end: page,
                scratch_bytes: cfg.scratch_bytes_per_token,
                is_decode: true,
            });
            return Ok(PrefillPlan {
                start_pos,
                prompt_len,
                effective_batch_tokens,
                chunks,
            });
        }

        let cap = effective_batch_tokens as u64;
        let page_tokens = cfg.kv_page_tokens as u64;
        let est_chunks = usize::try_from(prompt_len.div_ceil(cap))
            .map_err(|_| PrefillError::ArithmeticOverflow)?
            .saturating_add(2);
        let mut chunks = Vec::new();
        chunks.try_reserve_exact(est_chunks).map_err(|_| PrefillError::AllocationFailed)?;
        let mut cursor = start_pos;
        let mut offset = 0usize;

        while cursor < end_pos {
            let rem = end_pos - cursor;
            let mut take = rem.min(cap);

            if cfg.align_kv_pages {
                let page_off = cursor % page_tokens;
                if page_off != 0 {
                    let to_boundary = page_tokens - page_off;
                    if take > to_boundary {
                        take = to_boundary;
                    }
                } else if take > page_tokens && rem > take {
                    let aligned = (take / page_tokens) * page_tokens;
                    if aligned > 0 {
                        take = aligned;
                    }
                }
            }

            let take_u32 = u32::try_from(take).map_err(|_| PrefillError::ArithmeticOverflow)?;
            let padded_u32 = if cfg.tile_align > 1 && cap >= cfg.tile_align as u64 {
                let p = take_u32
                    .checked_next_multiple_of(cfg.tile_align)
                    .ok_or(PrefillError::ArithmeticOverflow)?;
                p.min(effective_batch_tokens)
            } else {
                take_u32
            };

            let scratch_bytes = (padded_u32 as u64)
                .checked_mul(cfg.scratch_bytes_per_token)
                .ok_or(PrefillError::ArithmeticOverflow)?;
            if scratch_bytes > cfg.vram_budget {
                return Err(PrefillError::InsufficientVram {
                    vram_budget: cfg.vram_budget,
                    min_tile_bytes: scratch_bytes,
                });
            }

            let kv_page_start = cursor / page_tokens;
            let kv_page_end = (cursor + take - 1) / page_tokens;
            chunks.push(PrefillChunk {
                token_offset: offset,
                start_pos: cursor,
                token_count: take_u32,
                padded_tokens: padded_u32,
                kv_page_start,
                kv_page_end,
                scratch_bytes,
                is_decode: false,
            });

            cursor = cursor.checked_add(take).ok_or(PrefillError::ArithmeticOverflow)?;
            offset = offset
                .checked_add(take_u32 as usize)
                .ok_or(PrefillError::ArithmeticOverflow)?;
        }

        Ok(PrefillPlan {
            start_pos,
            prompt_len,
            effective_batch_tokens,
            chunks,
        })
    }
}

// --- Pure no_std host reference batched matmul & causal attention-mask equivalence ---

#[inline]
fn inv_sqrt_f32(x: f32) -> f32 {
    // Fast portable sqrt via Newton-Raphson in pure core (zero libm/std dependency).
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = f32::from_bits((0x5f37_5a86u32).wrapping_sub(x.to_bits() >> 1));
    for _ in 0..4 {
        g = g * (1.5 - 0.5 * x * g * g);
    }
    g
}

#[inline]
fn exp_f32(x: f32) -> f32 {
    // Range-reduced exp(x) = 2^k * exp(r) in pure core for causal softmax reference.
    let xc = x.clamp(-88.0, 88.0);
    const LN2: f32 = core::f32::consts::LN_2;
    const INV_LN2: f32 = 1.442_695_04;
    let k_f = (xc * INV_LN2 + if xc >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let r = xc - (k_f as f32) * LN2;
    // Degree-6 Horner polynomial for exp(r), |r| <= ln(2)/2.
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let scale_bits = ((k_f + 127) as u32) << 23;
    p * f32::from_bits(scale_bits)
}

/// Host reference RMSNorm across `rows` vectors of length `dim`.
pub fn ref_rmsnorm_rows(out: &mut [f32], x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in row {
            ss += v * v;
        }
        let scale = inv_sqrt_f32(ss / dim as f32 + eps);
        let dst = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] = row[i] * scale * weight[i];
        }
    }
}

/// Tiled batched GEMM: `out[m, n] = a[m, k] * w^T[n, k]` where `w` is `[n, k]` row-major.
/// Processes `a` in tiles of `tile_m` rows (16/32/64) to match GPU tensor-core tile scheduling.
pub fn ref_matmul_tiled(out: &mut [f32], a: &[f32], w: &[f32], m: usize, k: usize, n: usize, tile_m: usize) {
    let tm = tile_m.max(1);
    for t0 in (0..m).step_by(tm) {
        let t_end = (t0 + tm).min(m);
        for row_w in 0..n {
            let w_row = &w[row_w * k..(row_w + 1) * k];
            for tok in t0..t_end {
                let a_row = &a[tok * k..(tok + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += a_row[c] * w_row[c];
                }
                out[tok * n + row_w] = acc;
            }
        }
    }
}

/// Causal multi-head GQA attention for `seq_len` batched tokens starting at `start_pos`.
/// `q`: `[seq_len, heads * head_dim]`, `k_cache`/`v_cache`: `[ctx, kv_heads * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn ref_causal_attention(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_pos: usize,
    seq_len: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let qd = heads * head_dim;
    let kvd = kv_heads * head_dim;
    let group = (heads / kv_heads).max(1);
    let max_attend = start_pos + seq_len;
    let mut scores = vec![0.0f32; max_attend];

    for t in 0..seq_len {
        let pos = start_pos + t;
        let q_tok = &q[t * qd..(t + 1) * qd];
        let o_tok = &mut out[t * qd..(t + 1) * qd];
        for h in 0..heads {
            let kv_h = h / group;
            let qh = &q_tok[h * head_dim..(h + 1) * head_dim];
            // Causal mask: strictly attend to positions 0..=pos.
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..=pos {
                let kh = &k_cache[p * kvd + kv_h * head_dim..p * kvd + (kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * kh[d];
                }
                let s = dot * scale;
                scores[p] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in scores.iter_mut().take(pos + 1) {
                let e = exp_f32(*s - max_s);
                *s = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e;
            let oh = &mut o_tok[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                oh[d] = 0.0;
            }
            for (p, &prob) in scores.iter().enumerate().take(pos + 1) {
                let w = prob * inv_sum;
                let vh = &v_cache[p * kvd + kv_h * head_dim..p * kvd + (kv_h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += w * vh[d];
                }
            }
        }
    }
}

/// Layer weights for fused host reference batched vs sequential equivalence verification.
pub struct RefLayerWeights<'a> {
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub eps: f32,
    pub attn_scale: f32,
    pub attn_norm: &'a [f32],
    pub wq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub wo: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

/// Runs one transformer layer in batched prefill tiles (`plan`) over `x: [P, dim]` starting at `start_pos`.
pub fn ref_layer_batched(
    w: &RefLayerWeights<'_>,
    plan: &PrefillPlan,
    x: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    let d = w.dim;
    let qd = w.heads * w.head_dim;
    let kvd = w.kv_heads * w.head_dim;

    for chunk in &plan.chunks {
        let n = chunk.token_count as usize;
        let tm = chunk.padded_tokens as usize;
        let x_slice = &mut x[chunk.token_offset * d..(chunk.token_offset + n) * d];
        let mut xb = vec![0.0f32; n * d];
        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * kvd];
        let mut v = vec![0.0f32; n * kvd];
        let mut att = vec![0.0f32; n * qd];
        let mut xb2 = vec![0.0f32; n * d];
        let mut hb = vec![0.0f32; n * w.ff];
        let mut hb2 = vec![0.0f32; n * w.ff];

        ref_rmsnorm_rows(&mut xb, x_slice, w.attn_norm, n, d, w.eps);
        ref_matmul_tiled(&mut q, &xb, w.wq, n, d, qd, tm);
        ref_matmul_tiled(&mut k, &xb, w.wk, n, d, kvd, tm);
        ref_matmul_tiled(&mut v, &xb, w.wv, n, d, kvd, tm);

        let p0 = chunk.start_pos as usize;
        k_cache[p0 * kvd..(p0 + n) * kvd].copy_from_slice(&k);
        v_cache[p0 * kvd..(p0 + n) * kvd].copy_from_slice(&v);

        ref_causal_attention(
            &mut att,
            &q,
            k_cache,
            v_cache,
            p0,
            n,
            w.heads,
            w.kv_heads,
            w.head_dim,
            w.attn_scale,
        );
        ref_matmul_tiled(&mut xb2, &att, w.wo, n, qd, d, tm);
        for i in 0..n * d {
            x_slice[i] += xb2[i];
        }

        ref_rmsnorm_rows(&mut xb, x_slice, w.ffn_norm, n, d, w.eps);
        ref_matmul_tiled(&mut hb, &xb, w.gate, n, d, w.ff, tm);
        ref_matmul_tiled(&mut hb2, &xb, w.up, n, d, w.ff, tm);
        for i in 0..n * w.ff {
            let g = hb[i];
            let silu = g / (1.0 + exp_f32(-g));
            hb[i] = silu * hb2[i];
        }
        ref_matmul_tiled(&mut xb2, &hb, w.down, n, w.ff, d, tm);
        for i in 0..n * d {
            x_slice[i] += xb2[i];
        }
    }
}

/// Runs the identical transformer layer strictly 1 token at a time (sequential baseline).
pub fn ref_layer_sequential(
    w: &RefLayerWeights<'_>,
    start_pos: usize,
    prompt_len: usize,
    x: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    let single_cfg = PrefillConfig {
        max_batch_tokens: 1,
        tile_align: 1,
        kv_page_tokens: 1,
        vram_budget: 1024,
        scratch_bytes_per_token: 4,
        min_tile_bytes: 4,
        max_ctx: (start_pos + prompt_len) as u64,
        align_kv_pages: false,
    };
    let d = w.dim;
    for i in 0..prompt_len {
        let plan = PrefillPlanner::plan(&single_cfg, (start_pos + i) as u64, 1)
            .expect("single-token decode plan cannot fail");
        ref_layer_batched(
            w,
            &plan,
            &mut x[i * d..(i + 1) * d],
            k_cache,
            v_cache,
        );
    }
}
