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
        let steady_step = if cfg.align_kv_pages && cap > page_tokens {
            ((cap / page_tokens) * page_tokens).max(1)
        } else {
            cap
        };
        let est_chunks = usize::try_from(prompt_len.div_ceil(steady_step))
            .map_err(|_| PrefillError::ArithmeticOverflow)?
            .checked_add(2)
            .ok_or(PrefillError::ArithmeticOverflow)?;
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
            let kv_page_end = (cursor + (take - 1)) / page_tokens;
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
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let mut g = f32::from_bits((0x5f37_5a86u32).wrapping_sub(x.to_bits() >> 1));
    for _ in 0..4 {
        g = g * (1.5 - 0.5 * x * g * g);
    }
    if g.is_finite() { g } else { 0.0 }
}

#[inline]
fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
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
    if rows == 0 || dim == 0 {
        return;
    }
    let Some(total) = rows.checked_mul(dim) else {
        return;
    };
    if x.len() < total || out.len() < total || weight.len() < dim {
        return;
    }
    let eps_safe = if eps.is_finite() && eps >= 0.0 { eps } else { 0.0 };
    let inv_dim = 1.0 / (dim as f32);
    let weight = &weight[..dim];
    for r in 0..rows {
        let base = r * dim;
        let row = &x[base..base + dim];
        let mut ss = 0.0f32;
        for &v in row {
            ss += v * v;
        }
        let scale = inv_sqrt_f32(ss * inv_dim + eps_safe);
        let dst = &mut out[base..base + dim];
        for ((d, &xv), &wv) in dst.iter_mut().zip(row).zip(weight) {
            *d = xv * scale * wv;
        }
    }
}

/// Tiled batched GEMM: `out[m, n] = a[m, k] * w^T[n, k]` where `w` is `[n, k]` row-major.
/// Processes `a` in tiles of `tile_m` rows (16/32/64) to match GPU tensor-core tile scheduling,
/// using a 4x4 register-blocked microkernel that preserves exact `c = 0..k` summation order.
pub fn ref_matmul_tiled(out: &mut [f32], a: &[f32], w: &[f32], m: usize, k: usize, n: usize, tile_m: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let (Some(a_len), Some(w_len), Some(o_len)) = (m.checked_mul(k), n.checked_mul(k), m.checked_mul(n)) else {
        return;
    };
    if a.len() < a_len || w.len() < w_len || out.len() < o_len {
        return;
    }
    let tm = tile_m.max(1);
    for t0 in (0..m).step_by(tm) {
        let t_end = (t0 + tm).min(m);
        let mut tok = t0;
        // 4 tokens x 4 output rows register-blocked inner loop (exact c = 0..k order).
        while tok + 4 <= t_end {
            let a0 = &a[tok * k..(tok + 1) * k];
            let a1 = &a[(tok + 1) * k..(tok + 2) * k];
            let a2 = &a[(tok + 2) * k..(tok + 3) * k];
            let a3 = &a[(tok + 3) * k..(tok + 4) * k];
            let mut row_w = 0;
            while row_w + 4 <= n {
                let w0 = &w[row_w * k..(row_w + 1) * k];
                let w1 = &w[(row_w + 1) * k..(row_w + 2) * k];
                let w2 = &w[(row_w + 2) * k..(row_w + 3) * k];
                let w3 = &w[(row_w + 3) * k..(row_w + 4) * k];
                let mut c0 = [0.0f32; 4];
                let mut c1 = [0.0f32; 4];
                let mut c2 = [0.0f32; 4];
                let mut c3 = [0.0f32; 4];
                for c in 0..k {
                    let av0 = a0[c];
                    let av1 = a1[c];
                    let av2 = a2[c];
                    let av3 = a3[c];
                    let wv = [w0[c], w1[c], w2[c], w3[c]];
                    for j in 0..4 {
                        c0[j] += av0 * wv[j];
                        c1[j] += av1 * wv[j];
                        c2[j] += av2 * wv[j];
                        c3[j] += av3 * wv[j];
                    }
                }
                let o0 = tok * n + row_w;
                out[o0..o0 + 4].copy_from_slice(&c0);
                let o1 = (tok + 1) * n + row_w;
                out[o1..o1 + 4].copy_from_slice(&c1);
                let o2 = (tok + 2) * n + row_w;
                out[o2..o2 + 4].copy_from_slice(&c2);
                let o3 = (tok + 3) * n + row_w;
                out[o3..o3 + 4].copy_from_slice(&c3);
                row_w += 4;
            }
            while row_w < n {
                let w0 = &w[row_w * k..(row_w + 1) * k];
                let (mut c0, mut c1, mut c2, mut c3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for c in 0..k {
                    let wv = w0[c];
                    c0 += a0[c] * wv;
                    c1 += a1[c] * wv;
                    c2 += a2[c] * wv;
                    c3 += a3[c] * wv;
                }
                out[tok * n + row_w] = c0;
                out[(tok + 1) * n + row_w] = c1;
                out[(tok + 2) * n + row_w] = c2;
                out[(tok + 3) * n + row_w] = c3;
                row_w += 1;
            }
            tok += 4;
        }
        // Remaining 1..3 tokens: 4-row weight blocking.
        while tok < t_end {
            let a0 = &a[tok * k..(tok + 1) * k];
            let o_row = &mut out[tok * n..(tok + 1) * n];
            let mut row_w = 0;
            while row_w + 4 <= n {
                let w0 = &w[row_w * k..(row_w + 1) * k];
                let w1 = &w[(row_w + 1) * k..(row_w + 2) * k];
                let w2 = &w[(row_w + 2) * k..(row_w + 3) * k];
                let w3 = &w[(row_w + 3) * k..(row_w + 4) * k];
                let (mut c0, mut c1, mut c2, mut c3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for c in 0..k {
                    let av = a0[c];
                    c0 += av * w0[c];
                    c1 += av * w1[c];
                    c2 += av * w2[c];
                    c3 += av * w3[c];
                }
                o_row[row_w] = c0;
                o_row[row_w + 1] = c1;
                o_row[row_w + 2] = c2;
                o_row[row_w + 3] = c3;
                row_w += 4;
            }
            while row_w < n {
                let w0 = &w[row_w * k..(row_w + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += a0[c] * w0[c];
                }
                o_row[row_w] = acc;
                row_w += 1;
            }
            tok += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_causal_attention_into(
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
    scores: &mut Vec<f32>,
) {
    if seq_len == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 {
        return;
    }
    let (Some(qd), Some(kvd), Some(max_attend)) = (
        heads.checked_mul(head_dim),
        kv_heads.checked_mul(head_dim),
        start_pos.checked_add(seq_len),
    ) else {
        return;
    };
    let (Some(q_need), Some(kv_need)) = (seq_len.checked_mul(qd), max_attend.checked_mul(kvd)) else {
        return;
    };
    if q.len() < q_need || out.len() < q_need || k_cache.len() < kv_need || v_cache.len() < kv_need {
        return;
    }
    let scale = if scale.is_finite() { scale } else { 0.0 };
    let group = (heads / kv_heads).max(1);
    if scores.len() < max_attend {
        scores.resize(max_attend, 0.0f32);
    }

    for t in 0..seq_len {
        let pos = start_pos + t;
        let q_tok = &q[t * qd..(t + 1) * qd];
        let o_tok = &mut out[t * qd..(t + 1) * qd];
        for h in 0..heads {
            let kv_h = (h / group).min(kv_heads - 1);
            let qh = &q_tok[h * head_dim..(h + 1) * head_dim];
            let kv_head_off = kv_h * head_dim;
            let attend = pos + 1;
            let sc = &mut scores[..attend];
            // Causal mask: strictly attend to positions 0..=pos (4-way unrolled Q.K for ILP).
            let mut max_s = f32::NEG_INFINITY;
            let mut any_non_finite = false;
            let mut p = 0usize;
            while p + 4 <= attend {
                let k0 = &k_cache[p * kvd + kv_head_off..p * kvd + kv_head_off + head_dim];
                let k1 = &k_cache[(p + 1) * kvd + kv_head_off..(p + 1) * kvd + kv_head_off + head_dim];
                let k2 = &k_cache[(p + 2) * kvd + kv_head_off..(p + 2) * kvd + kv_head_off + head_dim];
                let k3 = &k_cache[(p + 3) * kvd + kv_head_off..(p + 3) * kvd + kv_head_off + head_dim];
                let mut dots = [0.0f32; 4];
                for d in 0..head_dim {
                    let qv = qh[d];
                    dots[0] += qv * k0[d];
                    dots[1] += qv * k1[d];
                    dots[2] += qv * k2[d];
                    dots[3] += qv * k3[d];
                }
                for j in 0..4 {
                    let s = dots[j] * scale;
                    if s.is_finite() {
                        sc[p + j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    } else {
                        sc[p + j] = f32::NEG_INFINITY;
                        any_non_finite = true;
                    }
                }
                p += 4;
            }
            while p < attend {
                let k_base = p * kvd + kv_head_off;
                let kh = &k_cache[k_base..k_base + head_dim];
                let mut dot = 0.0f32;
                for (&qv, &kv) in qh.iter().zip(kh) {
                    dot += qv * kv;
                }
                let s = dot * scale;
                if s.is_finite() {
                    sc[p] = s;
                    if s > max_s {
                        max_s = s;
                    }
                } else {
                    sc[p] = f32::NEG_INFINITY;
                    any_non_finite = true;
                }
                p += 1;
            }
            let oh = &mut o_tok[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            if !max_s.is_finite() {
                continue;
            }
            let mut sum_e = 0.0f32;
            if !any_non_finite {
                for s in sc.iter_mut() {
                    let e = exp_f32(*s - max_s);
                    *s = e;
                    sum_e += e;
                }
            } else {
                for s in sc.iter_mut() {
                    let e = if s.is_finite() { exp_f32(*s - max_s) } else { 0.0 };
                    *s = e;
                    sum_e += e;
                }
            }
            let inv_sum = if sum_e > 0.0 && sum_e.is_finite() {
                1.0 / sum_e
            } else {
                0.0
            };
            if inv_sum == 0.0 {
                continue;
            }
            let mut pv = 0usize;
            while pv + 4 <= attend {
                let w0 = sc[pv] * inv_sum;
                let w1 = sc[pv + 1] * inv_sum;
                let w2 = sc[pv + 2] * inv_sum;
                let w3 = sc[pv + 3] * inv_sum;
                let v0 = &v_cache[pv * kvd + kv_head_off..pv * kvd + kv_head_off + head_dim];
                let v1 = &v_cache[(pv + 1) * kvd + kv_head_off..(pv + 1) * kvd + kv_head_off + head_dim];
                let v2 = &v_cache[(pv + 2) * kvd + kv_head_off..(pv + 2) * kvd + kv_head_off + head_dim];
                let v3 = &v_cache[(pv + 3) * kvd + kv_head_off..(pv + 3) * kvd + kv_head_off + head_dim];
                for d in 0..head_dim {
                    oh[d] += w0 * v0[d] + w1 * v1[d] + w2 * v2[d] + w3 * v3[d];
                }
                pv += 4;
            }
            while pv < attend {
                let w = sc[pv] * inv_sum;
                let v_base = pv * kvd + kv_head_off;
                let vh = &v_cache[v_base..v_base + head_dim];
                for (o, &vv) in oh.iter_mut().zip(vh) {
                    *o += w * vv;
                }
                pv += 1;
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
    let mut scores = Vec::new();
    ref_causal_attention_into(
        out,
        q,
        k_cache,
        v_cache,
        start_pos,
        seq_len,
        heads,
        kv_heads,
        head_dim,
        scale,
        &mut scores,
    );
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

struct RefLayerScratch {
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    xb2: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    scores: Vec<f32>,
}

impl RefLayerScratch {
    fn new(max_n: usize, d: usize, qd: usize, kvd: usize, ff: usize, max_attend: usize) -> Option<Self> {
        Some(Self {
            xb: vec![0.0f32; max_n.checked_mul(d)?],
            q: vec![0.0f32; max_n.checked_mul(qd)?],
            k: vec![0.0f32; max_n.checked_mul(kvd)?],
            v: vec![0.0f32; max_n.checked_mul(kvd)?],
            att: vec![0.0f32; max_n.checked_mul(qd)?],
            xb2: vec![0.0f32; max_n.checked_mul(d)?],
            hb: vec![0.0f32; max_n.checked_mul(ff)?],
            hb2: vec![0.0f32; max_n.checked_mul(ff)?],
            scores: vec![0.0f32; max_attend],
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_layer_chunk(
    w: &RefLayerWeights<'_>,
    scratch: &mut RefLayerScratch,
    x_slice: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    p0: usize,
    n: usize,
    tm: usize,
    qd: usize,
    kvd: usize,
) {
    let d = w.dim;
    let nd = n * d;
    let nqd = n * qd;
    let nkvd = n * kvd;
    let nff = n * w.ff;

    let xb = &mut scratch.xb[..nd];
    let q = &mut scratch.q[..nqd];
    let k = &mut scratch.k[..nkvd];
    let v = &mut scratch.v[..nkvd];
    let att = &mut scratch.att[..nqd];
    let xb2 = &mut scratch.xb2[..nd];
    let hb = &mut scratch.hb[..nff];
    let hb2 = &mut scratch.hb2[..nff];

    ref_rmsnorm_rows(xb, x_slice, w.attn_norm, n, d, w.eps);
    ref_matmul_tiled(q, xb, w.wq, n, d, qd, tm);
    ref_matmul_tiled(k, xb, w.wk, n, d, kvd, tm);
    ref_matmul_tiled(v, xb, w.wv, n, d, kvd, tm);

    let kv_off = p0 * kvd;
    k_cache[kv_off..kv_off + nkvd].copy_from_slice(k);
    v_cache[kv_off..kv_off + nkvd].copy_from_slice(v);

    ref_causal_attention_into(
        att,
        q,
        k_cache,
        v_cache,
        p0,
        n,
        w.heads,
        w.kv_heads,
        w.head_dim,
        w.attn_scale,
        &mut scratch.scores,
    );
    ref_matmul_tiled(xb2, att, w.wo, n, qd, d, tm);
    for (xi, &dx) in x_slice.iter_mut().zip(xb2.iter()) {
        *xi += dx;
    }

    ref_rmsnorm_rows(xb, x_slice, w.ffn_norm, n, d, w.eps);
    ref_matmul_tiled(hb, xb, w.gate, n, d, w.ff, tm);
    ref_matmul_tiled(hb2, xb, w.up, n, d, w.ff, tm);
    for (g, &u) in hb.iter_mut().zip(hb2.iter()) {
        let gv = *g;
        let silu = gv / (1.0 + exp_f32(-gv));
        *g = silu * u;
    }
    ref_matmul_tiled(xb2, hb, w.down, n, w.ff, d, tm);
    for (xi, &dx) in x_slice.iter_mut().zip(xb2.iter()) {
        *xi += dx;
    }
}

/// Runs one transformer layer in batched prefill tiles (`plan`) over `x: [P, dim]` starting at `start_pos`.
pub fn ref_layer_batched(
    w: &RefLayerWeights<'_>,
    plan: &PrefillPlan,
    x: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    if plan.chunks.is_empty()
        || w.dim == 0
        || w.heads == 0
        || w.kv_heads == 0
        || w.head_dim == 0
        || w.ff == 0
    {
        return;
    }
    let d = w.dim;
    let (Some(qd), Some(kvd)) = (w.heads.checked_mul(w.head_dim), w.kv_heads.checked_mul(w.head_dim)) else {
        return;
    };
    let max_n = plan.chunks.iter().map(|c| c.token_count as usize).max().unwrap_or(0);
    let max_attend = plan
        .chunks
        .iter()
        .filter_map(|c| usize::try_from(c.start_pos).ok()?.checked_add(c.token_count as usize))
        .max()
        .unwrap_or(0);
    let Some(mut scratch) = RefLayerScratch::new(max_n, d, qd, kvd, w.ff, max_attend) else {
        return;
    };

    for chunk in &plan.chunks {
        let n = chunk.token_count as usize;
        if n == 0 {
            continue;
        }
        let tm = chunk.padded_tokens as usize;
        let (Some(x_start), Some(x_end), Some(p0)) = (
            chunk.token_offset.checked_mul(d),
            chunk.token_offset.checked_add(n).and_then(|e| e.checked_mul(d)),
            usize::try_from(chunk.start_pos).ok(),
        ) else {
            return;
        };
        let Some(kv_end) = p0.checked_add(n).and_then(|e| e.checked_mul(kvd)) else {
            return;
        };
        if x_end > x.len() || kv_end > k_cache.len() || kv_end > v_cache.len() {
            return;
        }
        let x_slice = &mut x[x_start..x_end];
        ref_layer_chunk(w, &mut scratch, x_slice, k_cache, v_cache, p0, n, tm, qd, kvd);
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
    if prompt_len == 0
        || w.dim == 0
        || w.heads == 0
        || w.kv_heads == 0
        || w.head_dim == 0
        || w.ff == 0
    {
        return;
    }
    let d = w.dim;
    let (Some(qd), Some(kvd), Some(max_attend)) = (
        w.heads.checked_mul(w.head_dim),
        w.kv_heads.checked_mul(w.head_dim),
        start_pos.checked_add(prompt_len),
    ) else {
        return;
    };
    let (Some(x_need), Some(kv_need)) = (prompt_len.checked_mul(d), max_attend.checked_mul(kvd)) else {
        return;
    };
    if x.len() < x_need || k_cache.len() < kv_need || v_cache.len() < kv_need {
        return;
    }
    let Some(mut scratch) = RefLayerScratch::new(1, d, qd, kvd, w.ff, max_attend) else {
        return;
    };
    for i in 0..prompt_len {
        let x_slice = &mut x[i * d..(i + 1) * d];
        ref_layer_chunk(w, &mut scratch, x_slice, k_cache, v_cache, start_pos + i, 1, 1, qd, kvd);
    }
}
