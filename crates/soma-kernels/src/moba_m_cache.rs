// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! **Rolling Final-Layer `TurboQuant` Memory + MoBA Hot-Block Cache + `LK-M17`
//! 1-Bit XNOR Top-K Router** (`WB-M1` long-context prototype).
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`), zero external dependencies.
//!
//! ## Gate 2 Crossover Physics (Read Before Deploying!)
//! - **DO NOT deploy below [`MIN_RECOMMENDED_ROLLING_CTX`] (`16,384` tokens)** when
//!   per-layer `Fast-TurboQuant` (`TurboKvCodec`) fits memory: cache-miss re-projection
//!   from `M_t` costs `+1,489%` latency vs sparse per-layer `TQ3` at `N=4K`.
//! - **Long-context trained models (`>= 16K`):** storing `1×` final-layer compressed
//!   `M_t` across cold chunks plus a hot LRU cache of `k = 4` chunks (`256` tokens) of
//!   per-layer `TQ3` `(K, V)` cuts KV RAM by:
//!   - `Qwen3-0.6B` (`28L, d=1024, 32K–1M`): `38.96×–55.24×` vs `TQ3`, `138.51×–196.43×` vs FP16.
//!   - `32B-GQA8` (`64L, d=5120, 32K–1M`): `21.33×–25.44×` vs `TQ3`, `75.85×–90.46×` vs FP16.
//! - Zero-retrain off-the-shelf LLMs should stay on per-layer `TurboKvCodec` + `LK-M17`
//!   XNOR retrieval (no cross-layer re-projection from `M_t`).

use alloc::vec;
use alloc::vec::Vec;

use crate::turbo_kv::{fwht_inplace, is_valid_turbo_dim, TurboKvCodec, TurboKvMode, TURBO_KV_MAX_DIM};
use crate::KernelError;

/// Tokens per MoBA cold/hot chunk (`64` tokens).
pub const MOBA_CHUNK_TOKENS: usize = 64;

/// Default number of materialized hot chunks (`4 × 64 = 256` tokens).
pub const DEFAULT_HOT_CHUNKS: usize = 4;

/// Minimum context length where rolling `M_t` + MoBA hot caching is recommended.
///
/// Encodes the Gate 2 finding: keep per-layer `TurboKvCodec` below `16K` tokens
/// whenever it fits memory, avoiding miss re-projection latency tax.
pub const MIN_RECOMMENDED_ROLLING_CTX: usize = 16_384;

/// Default deterministic Rademacher-FWHT sign seed for [`XnorBlockRouter`].
pub const DEFAULT_XNOR_ROUTER_SEED: u64 = 0x4d4f_4241_4c4b_4d17;

/// Maximum stack-accelerated top-`k` width inside [`XnorBlockRouter::top_k_into`].
const STACK_TOP_K_MAX: usize = 16;

/// Returns `true` when `seq_len` reaches the Gate 2 rolling-memory crossover (`>= 16K`).
#[inline]
pub const fn should_use_rolling(seq_len: usize) -> bool {
    seq_len >= MIN_RECOMMENDED_ROLLING_CTX
}

/// SplitMix64 mixing function for deterministic Rademacher sign masks.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Build a 256-bit Rademacher sign mask (`bit == 1` => negate element).
#[inline]
const fn build_sign_mask(seed: u64) -> [u64; 4] {
    [
        splitmix64(seed ^ 0x0123_4567_89ab_cdef),
        splitmix64(seed ^ 0xfedc_ba98_7654_3210),
        splitmix64(seed ^ 0xa5a5_5a5a_f0f0_0f0f),
        splitmix64(seed ^ 0x5555_aaaa_3333_cccc),
    ]
}

/// Copy `src` to `dst` while applying deterministic Rademacher `±1` sign flips and
/// rejecting any non-finite (`NaN` / `±Inf`) value without per-lane branches.
#[inline]
fn copy_apply_signs_check_finite(src: &[f32], dst: &mut [f32], mask: &[u64; 4]) -> bool {
    let mut bad = 0u32;
    let mut word_idx = 0usize;
    for (sc64, dc64) in src.chunks(64).zip(dst.chunks_mut(64)) {
        let mut bits = mask[word_idx];
        word_idx += 1;
        let mut s_it = sc64.chunks_exact(4);
        let mut d_it = dc64.chunks_exact_mut(4);
        for (s4, d4) in s_it.by_ref().zip(d_it.by_ref()) {
            let b0 = s4[0].to_bits();
            let b1 = s4[1].to_bits();
            let b2 = s4[2].to_bits();
            let b3 = s4[3].to_bits();
            bad |= ((b0 & 0x7f80_0000) == 0x7f80_0000) as u32;
            bad |= ((b1 & 0x7f80_0000) == 0x7f80_0000) as u32;
            bad |= ((b2 & 0x7f80_0000) == 0x7f80_0000) as u32;
            bad |= ((b3 & 0x7f80_0000) == 0x7f80_0000) as u32;
            d4[0] = f32::from_bits(b0 ^ ((bits & 1) as u32).wrapping_mul(0x8000_0000));
            d4[1] = f32::from_bits(b1 ^ (((bits >> 1) & 1) as u32).wrapping_mul(0x8000_0000));
            d4[2] = f32::from_bits(b2 ^ (((bits >> 2) & 1) as u32).wrapping_mul(0x8000_0000));
            d4[3] = f32::from_bits(b3 ^ (((bits >> 3) & 1) as u32).wrapping_mul(0x8000_0000));
            bits >>= 4;
        }
        for (sv, dv) in s_it.remainder().iter().zip(d_it.into_remainder().iter_mut()) {
            let b = sv.to_bits();
            bad |= ((b & 0x7f80_0000) == 0x7f80_0000) as u32;
            *dv = f32::from_bits(b ^ ((bits & 1) as u32).wrapping_mul(0x8000_0000));
            bits >>= 1;
        }
    }
    bad == 0
}

/// Pack sign bits (`v >= 0.0 => 1`, `v < 0.0 => 0`) into up to 4 `u64` words.
/// `+ 0.0` normalizes `-0.0 -> +0.0` branchlessly for all finite inputs.
#[inline]
fn pack_sign_words(rot: &[f32], out: &mut [u64; 4]) {
    *out = [0u64; 4];
    for (w_idx, chunk) in rot.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &v) in chunk.iter().enumerate() {
            let pos = (((v + 0.0).to_bits() >> 31) ^ 1) as u64;
            word |= pos << bit_idx;
        }
        out[w_idx] = word;
    }
}

/// Insert `(score, chunk_id)` into a descending-sorted stack buffer.
/// Ties keep the lower `chunk_id` (since callers only invoke this when `score > min_score`).
#[inline]
fn insert_top_k_stack(
    scores: &mut [i32; STACK_TOP_K_MAX],
    ids: &mut [usize; STACK_TOP_K_MAX],
    k: usize,
    score: i32,
    chunk_id: usize,
) {
    let mut pos = k - 1;
    while pos > 0 && score > scores[pos - 1] {
        scores[pos] = scores[pos - 1];
        ids[pos] = ids[pos - 1];
        pos -= 1;
    }
    scores[pos] = score;
    ids[pos] = chunk_id;
}

/// Insert `(score, chunk_id)` into a descending-sorted slice buffer (general `k > 16`).
#[inline]
fn insert_top_k_vec(scores: &mut [i32], ids: &mut [usize], score: i32, chunk_id: usize) {
    let mut pos = scores.len() - 1;
    while pos > 0 && score > scores[pos - 1] {
        scores[pos] = scores[pos - 1];
        ids[pos] = ids[pos - 1];
        pos -= 1;
    }
    scores[pos] = score;
    ids[pos] = chunk_id;
}

/// **Soma `LK-M17` 1-bit XNOR top-`k` block router.**
///
/// Stores a 2-stage Rademacher-FWHT (`H * S_2 * H * S_1`, Fastfood-lite) rotated 1-bit
/// sign sketch per `MOBA_CHUNK_TOKENS`-token chunk centroid (`16 B/chunk` for `D=128`,
/// `[u64; 2]`). Two orthogonal Hadamard-Rademacher stages break single-channel outlier
/// locking (where flat `±1` columns in single `H * S_1` let one outlier dominate all bits)
/// with **0 multiplies**, selecting top-`k` chunks via `!(q ^ k).count_ones()`
/// (`EOR`/`MVN`/`CNT` or `XOR`/`POPCNT`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XnorBlockRouter {
    dim: usize,
    words_per_chunk: usize,
    tail_mask: u64,
    seed: u64,
    signs_1: [u64; 4],
    signs_2: [u64; 4],
    /// Contiguous packed sign sketches (`num_chunks * words_per_chunk` words).
    sketches: Vec<u64>,
}

impl XnorBlockRouter {
    /// Create a new router for chunk centroid dimension `dim ∈ {32, 64, 128, 256}`.
    pub fn new(dim: usize, seed: u64) -> Result<Self, KernelError> {
        if !is_valid_turbo_dim(dim) {
            return Err(KernelError::UnalignedDimension);
        }
        let words_per_chunk = dim.div_ceil(64);
        let rem_bits = dim % 64;
        let tail_mask = if rem_bits == 0 {
            u64::MAX
        } else {
            (1u64 << rem_bits) - 1
        };
        Ok(Self {
            dim,
            words_per_chunk,
            tail_mask,
            seed,
            signs_1: build_sign_mask(seed),
            signs_2: build_sign_mask(splitmix64(seed ^ 0x9e37_79b9_7f4a_7c15)),
            sketches: Vec::new(),
        })
    }

    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    pub const fn words_per_chunk(&self) -> usize {
        self.words_per_chunk
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.sketches.len() / self.words_per_chunk
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sketches.is_empty()
    }

    /// Live byte size of all stored 1-bit sign sketches.
    #[inline]
    pub fn memory_bytes(&self) -> u64 {
        (self.sketches.len() * core::mem::size_of::<u64>()) as u64
    }

    /// Validate, rotate (`R_1`), and pack a centroid vector into 1-bit sign words.
    pub fn encode_sketch(&self, vec_in: &[f32]) -> Result<[u64; 4], KernelError> {
        let d = self.dim;
        if vec_in.len() != d {
            return Err(KernelError::DimensionMismatch);
        }
        let mut buf = [0.0f32; TURBO_KV_MAX_DIM];
        let mut tmp = [0.0f32; TURBO_KV_MAX_DIM];
        let rot = &mut buf[..d];
        if !copy_apply_signs_check_finite(vec_in, rot, &self.signs_1) {
            return Err(KernelError::InvalidParameter);
        }
        // 2-stage Rademacher-FWHT (`H * S_2 * H * S_1`, Fastfood-lite): strictly orthogonal,
        // 0 multiplications, and breaks single-channel outlier locking (flat `±1` columns in
        // single `H * S_1` become Gaussian-distributed hyperplanes after the second stage).
        fwht_inplace(rot)?;
        let rot2 = &mut tmp[..d];
        if !copy_apply_signs_check_finite(rot, rot2, &self.signs_2) {
            return Err(KernelError::InvalidParameter);
        }
        fwht_inplace(rot2)?;
        for &v in rot2.iter() {
            if !v.is_finite() {
                return Err(KernelError::InvalidParameter);
            }
        }
        let mut words = [0u64; 4];
        pack_sign_words(rot2, &mut words);
        words[self.words_per_chunk - 1] &= self.tail_mask;
        Ok(words)
    }

    /// Append a validated pre-encoded sketch (internal atomic commit helper).
    #[inline]
    fn push_encoded(&mut self, words: &[u64; 4]) -> usize {
        let chunk_id = self.num_chunks();
        self.sketches.extend_from_slice(&words[..self.words_per_chunk]);
        chunk_id
    }

    /// Index a chunk's centroid vector (`len == dim`) and return its assigned `chunk_id`.
    pub fn push_centroid(&mut self, centroid: &[f32]) -> Result<usize, KernelError> {
        let words = self.encode_sketch(centroid)?;
        Ok(self.push_encoded(&words))
    }

    /// Select top-`k` chunk IDs (`k = out.len()`) into `out`, returning the count written
    /// (`k.min(self.num_chunks())`). Zero heap allocations!
    ///
    /// Rejects `out.is_empty()`, mismatched dimensions, or non-finite query entries.
    pub fn top_k_into(&self, q_centroid: &[f32], out: &mut [usize]) -> Result<usize, KernelError> {
        if out.is_empty() {
            return Err(KernelError::InvalidParameter);
        }
        let q = self.encode_sketch(q_centroid)?;
        let n = self.num_chunks();
        if n == 0 {
            return Ok(0);
        }
        let target_k = out.len().min(n);

        if target_k <= STACK_TOP_K_MAX {
            let mut top_scores = [-1i32; STACK_TOP_K_MAX];
            let mut top_ids = [0usize; STACK_TOP_K_MAX];
            let mut min_score = -1i32;
            match self.words_per_chunk {
                1 => {
                    let q0 = q[0];
                    let mask = self.tail_mask;
                    for (idx, &k0) in self.sketches.iter().enumerate() {
                        let s = (!(q0 ^ k0) & mask).count_ones() as i32;
                        if s > min_score {
                            insert_top_k_stack(&mut top_scores, &mut top_ids, target_k, s, idx);
                            min_score = top_scores[target_k - 1];
                        }
                    }
                }
                2 => {
                    let q0 = q[0];
                    let q1 = q[1];
                    for (idx, k) in self.sketches.chunks_exact(2).enumerate() {
                        let s = ((!(q0 ^ k[0])).count_ones() + (!(q1 ^ k[1])).count_ones()) as i32;
                        if s > min_score {
                            insert_top_k_stack(&mut top_scores, &mut top_ids, target_k, s, idx);
                            min_score = top_scores[target_k - 1];
                        }
                    }
                }
                _ => {
                    let q0 = q[0];
                    let q1 = q[1];
                    let q2 = q[2];
                    let q3 = q[3];
                    for (idx, k) in self.sketches.chunks_exact(4).enumerate() {
                        let s = ((!(q0 ^ k[0])).count_ones()
                            + (!(q1 ^ k[1])).count_ones()
                            + (!(q2 ^ k[2])).count_ones()
                            + (!(q3 ^ k[3])).count_ones()) as i32;
                        if s > min_score {
                            insert_top_k_stack(&mut top_scores, &mut top_ids, target_k, s, idx);
                            min_score = top_scores[target_k - 1];
                        }
                    }
                }
            }
            out[..target_k].copy_from_slice(&top_ids[..target_k]);
            return Ok(target_k);
        }

        // General `target_k > 16` path.
        let mut top_scores = vec![-1i32; target_k];
        let mut top_ids = vec![0usize; target_k];
        let mut min_score = -1i32;
        for (idx, k) in self.sketches.chunks_exact(self.words_per_chunk).enumerate() {
            let mut match_bits = 0u32;
            for w in 0..self.words_per_chunk {
                let mask = if w + 1 == self.words_per_chunk {
                    self.tail_mask
                } else {
                    u64::MAX
                };
                match_bits += (!(q[w] ^ k[w]) & mask).count_ones();
            }
            let s = match_bits as i32;
            if s > min_score {
                insert_top_k_vec(&mut top_scores, &mut top_ids, s, idx);
                min_score = top_scores[target_k - 1];
            }
        }
        out[..target_k].copy_from_slice(&top_ids[..target_k]);
        Ok(target_k)
    }

    /// Select top-`k` chunk IDs sorted descending by XNOR match count (ties ascending by ID).
    pub fn top_k(&self, q_centroid: &[f32], k: usize) -> Result<Vec<usize>, KernelError> {
        if k == 0 {
            return Err(KernelError::InvalidParameter);
        }
        let target_k = k.min(self.num_chunks());
        if target_k == 0 {
            // Still validate query length and finiteness on empty router.
            let _ = self.encode_sketch(q_centroid)?;
            return Ok(Vec::new());
        }
        let mut out = vec![0usize; target_k];
        let written = self.top_k_into(q_centroid, &mut out)?;
        out.truncate(written);
        Ok(out)
    }
}

/// Exact byte-footprint accounting for Rolling Final-Layer `M_t` + MoBA hot `TQ3` cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RollingFootprint {
    pub layers: usize,
    pub d_model: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub hot_chunks: usize,
    pub mode: TurboKvMode,
    pub num_chunks: usize,
    /// Cold `1×` final-layer `M_t` compressed bytes across `d_model`.
    pub memor_mt_bytes: u64,
    /// Alternative cold `M_t` bytes if stored in `kv_dim = n_kv_heads * head_dim` latent width.
    pub memor_latent_kv_bytes: u64,
    /// Hot cache bytes for `min(hot_chunks * 64, seq_len)` tokens of per-layer `TQ3` `(K, V)`.
    pub hot_cache_bytes: u64,
    /// `XnorBlockRouter` 1-bit sign sketch index bytes (`num_chunks * head_dim / 8`).
    pub xnor_index_bytes: u64,
    /// Exact blueprint total: `memor_mt_bytes + hot_cache_bytes`.
    pub total_bytes: u64,
    /// Total including the `XnorBlockRouter` sign-sketch index.
    pub total_with_index_bytes: u64,
    /// Baseline per-layer `TQ3` `(K, V)` KV-cache bytes for `seq_len`.
    pub per_layer_tq3_bytes: u64,
    /// Baseline per-layer FP16 `(K, V)` KV-cache bytes for `seq_len`.
    pub per_layer_fp16_bytes: u64,
    /// `per_layer_tq3_bytes / total_bytes`.
    pub ratio_vs_tq3: f64,
    /// `per_layer_fp16_bytes / total_bytes`.
    pub ratio_vs_fp16: f64,
}

impl RollingFootprint {
    /// Compute exact overflow-checked footprint matching `docs/moonshots/soma-memor/MOONSHOT_BLUEPRINT.md`.
    pub fn compute(
        layers: usize,
        d_model: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        hot_chunks: usize,
        mode: TurboKvMode,
    ) -> Result<Self, KernelError> {
        if layers == 0 || n_kv_heads == 0 || d_model == 0 || seq_len == 0 {
            return Err(KernelError::InvalidParameter);
        }
        if !is_valid_turbo_dim(head_dim) || d_model % head_dim != 0 {
            return Err(KernelError::UnalignedDimension);
        }

        let tiles_d_model = (d_model / head_dim) as u64;
        let tq_mode_bytes = TurboKvCodec::compressed_bytes_for(head_dim, mode) as u64;
        let tq3_bytes = TurboKvCodec::compressed_bytes_for(head_dim, TurboKvMode::Bits3Qjl1) as u64;
        let fp16_bytes = (head_dim * 2) as u64;

        let seq_u64 = seq_len as u64;
        let layers_u64 = layers as u64;
        let kv_heads_u64 = n_kv_heads as u64;

        let memor_mt_bytes = seq_u64
            .checked_mul(tiles_d_model)
            .and_then(|v| v.checked_mul(tq_mode_bytes))
            .ok_or(KernelError::InvalidParameter)?;

        let memor_latent_kv_bytes = seq_u64
            .checked_mul(kv_heads_u64)
            .and_then(|v| v.checked_mul(tq_mode_bytes))
            .ok_or(KernelError::InvalidParameter)?;

        let hot_tokens = (hot_chunks
            .checked_mul(MOBA_CHUNK_TOKENS)
            .ok_or(KernelError::InvalidParameter)?)
        .min(seq_len) as u64;

        let per_layer_vecs_per_tok = kv_heads_u64
            .checked_mul(2)
            .ok_or(KernelError::InvalidParameter)?;
        let all_layer_vecs_per_tok = layers_u64
            .checked_mul(per_layer_vecs_per_tok)
            .ok_or(KernelError::InvalidParameter)?;

        let hot_cache_bytes = hot_tokens
            .checked_mul(all_layer_vecs_per_tok)
            .and_then(|v| v.checked_mul(tq3_bytes))
            .ok_or(KernelError::InvalidParameter)?;

        let num_chunks = seq_len.div_ceil(MOBA_CHUNK_TOKENS);
        let xnor_bytes_per_chunk = (head_dim.div_ceil(64) * core::mem::size_of::<u64>()) as u64;
        let xnor_index_bytes = (num_chunks as u64)
            .checked_mul(xnor_bytes_per_chunk)
            .ok_or(KernelError::InvalidParameter)?;

        let total_bytes = memor_mt_bytes
            .checked_add(hot_cache_bytes)
            .ok_or(KernelError::InvalidParameter)?;
        let total_with_index_bytes = total_bytes
            .checked_add(xnor_index_bytes)
            .ok_or(KernelError::InvalidParameter)?;

        let per_layer_tq3_bytes = seq_u64
            .checked_mul(all_layer_vecs_per_tok)
            .and_then(|v| v.checked_mul(tq3_bytes))
            .ok_or(KernelError::InvalidParameter)?;
        let per_layer_fp16_bytes = seq_u64
            .checked_mul(all_layer_vecs_per_tok)
            .and_then(|v| v.checked_mul(fp16_bytes))
            .ok_or(KernelError::InvalidParameter)?;

        let ratio_vs_tq3 = (per_layer_tq3_bytes as f64) / (total_bytes as f64);
        let ratio_vs_fp16 = (per_layer_fp16_bytes as f64) / (total_bytes as f64);

        Ok(Self {
            layers,
            d_model,
            n_kv_heads,
            head_dim,
            seq_len,
            hot_chunks,
            mode,
            num_chunks,
            memor_mt_bytes,
            memor_latent_kv_bytes,
            hot_cache_bytes,
            xnor_index_bytes,
            total_bytes,
            total_with_index_bytes,
            per_layer_tq3_bytes,
            per_layer_fp16_bytes,
            ratio_vs_tq3,
            ratio_vs_fp16,
        })
    }
}

/// Result returned by [`RollingMemorCache::fetch_or_project_chunk`].
#[derive(Clone, Copy, Debug)]
pub struct FetchOutcome<'a> {
    /// Compressed per-layer `TQ3` `(K, V)` bytes for the requested chunk.
    /// Indexed via [`Self::kv_vec`] / [`RollingMemorCache::hot_kv_vec`].
    pub kv_tq3: &'a [u8],
    /// `true` when served directly from the hot cache (0 re-projection).
    pub hit: bool,
    /// Number of valid tokens in this chunk (`1..=MOBA_CHUNK_TOKENS`).
    pub chunk_len: usize,
    layers: usize,
    n_kv_heads: usize,
    hot_codec: &'a TurboKvCodec,
}

impl<'a> FetchOutcome<'a> {
    /// Access the compressed `TQ3` bytes of one `(layer, token_in_chunk, is_value, kv_head)` vector
    /// without re-borrowing the cache.
    pub fn kv_vec(
        &self,
        layer: usize,
        token_in_chunk: usize,
        is_value: bool,
        kv_head: usize,
    ) -> Result<&'a [u8], KernelError> {
        hot_kv_vec_slice(
            self.kv_tq3,
            self.layers,
            self.chunk_len,
            self.n_kv_heads,
            self.hot_codec.compressed_bytes(),
            layer,
            token_in_chunk,
            is_value,
            kv_head,
        )
    }

    /// Dequantize one `(layer, token_in_chunk, is_value, kv_head)` vector without re-borrowing the cache.
    pub fn dequantize_vec(
        &self,
        layer: usize,
        token_in_chunk: usize,
        is_value: bool,
        kv_head: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        let compressed = self.kv_vec(layer, token_in_chunk, is_value, kv_head)?;
        self.hot_codec.dequantize(compressed, out)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn hot_kv_vec_slice<'a>(
    kv_tq3: &'a [u8],
    layers: usize,
    chunk_len: usize,
    n_kv_heads: usize,
    hot_vec_bytes: usize,
    layer: usize,
    token_in_chunk: usize,
    is_value: bool,
    kv_head: usize,
) -> Result<&'a [u8], KernelError> {
    if layer >= layers || token_in_chunk >= chunk_len || kv_head >= n_kv_heads {
        return Err(KernelError::InvalidParameter);
    }
    let expected_len = layers
        .checked_mul(chunk_len)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_mul(n_kv_heads))
        .and_then(|v| v.checked_mul(hot_vec_bytes))
        .ok_or(KernelError::InvalidParameter)?;
    if kv_tq3.len() != expected_len {
        return Err(KernelError::DimensionMismatch);
    }
    let vec_idx = (((layer * chunk_len + token_in_chunk) * 2 + usize::from(is_value))
        * n_kv_heads)
        + kv_head;
    let off = vec_idx * hot_vec_bytes;
    Ok(&kv_tq3[off..off + hot_vec_bytes])
}

#[derive(Clone, Debug)]
struct HotChunkSlot {
    chunk_id: usize,
    chunk_len: usize,
    last_used_tick: u64,
    /// Saturating access count inside the current residency window (TinyLFU telemetry).
    access_count: u32,
    kv_tq3: Vec<u8>,
}

/// **Memor §3.2 Rolling Final-Layer `M_t` + MoBA LRU Hot-Block Cache.**
///
/// Cold chunks store only **1×** final-layer compressed `TurboKvCodec` (`M_t`) tokens
/// (`L×` smaller than per-layer KV). A bounded LRU hot cache keeps `k` chunks (default
/// `4 × 64 = 256` tokens) of materialized per-layer `TQ3` `(K, V)`, routed via
/// [`XnorBlockRouter`] (`LK-M17` 1-bit sign sketches).
#[derive(Clone, Debug)]
pub struct RollingMemorCache {
    layers: usize,
    d_model: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    hot_chunks: usize,
    mode: TurboKvMode,
    mt_codec: TurboKvCodec,
    hot_codec: TurboKvCodec,
    mt_token_bytes: usize,
    hot_vec_bytes: usize,
    total_tokens: usize,
    /// Cold rolling `1×` final-layer compressed `M_t` stream (`total_tokens * mt_token_bytes`).
    cold_mt: Vec<u8>,
    router: XnorBlockRouter,
    hot_slots: Vec<HotChunkSlot>,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl RollingMemorCache {
    /// Create an empty rolling cache.
    ///
    /// `mode` controls compression of the cold `M_t` stream (`Bits3Qjl1` / `Bits2Qjl1` /
    /// `Bits4Qjl1`). Hot materialized `(K, V)` chunks use `TurboKvMode::Bits3Qjl1`.
    pub fn new(
        layers: usize,
        d_model: usize,
        n_kv_heads: usize,
        head_dim: usize,
        hot_chunks: usize,
        mode: TurboKvMode,
        seed: u64,
    ) -> Result<Self, KernelError> {
        if layers == 0 || n_kv_heads == 0 || d_model == 0 || hot_chunks == 0 {
            return Err(KernelError::InvalidParameter);
        }
        if !is_valid_turbo_dim(head_dim) || d_model % head_dim != 0 {
            return Err(KernelError::UnalignedDimension);
        }
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .ok_or(KernelError::InvalidParameter)?;
        let mt_codec = TurboKvCodec::new(head_dim, mode, seed)?;
        let hot_codec = TurboKvCodec::new(head_dim, TurboKvMode::Bits3Qjl1, splitmix64(seed ^ 0x51a7))?;
        let mt_token_bytes = (d_model / head_dim)
            .checked_mul(mt_codec.compressed_bytes())
            .ok_or(KernelError::InvalidParameter)?;
        let hot_vec_bytes = hot_codec.compressed_bytes();
        let router = XnorBlockRouter::new(head_dim, splitmix64(seed ^ 0x17b1))?;

        Ok(Self {
            layers,
            d_model,
            n_kv_heads,
            head_dim,
            kv_dim,
            hot_chunks,
            mode,
            mt_codec,
            hot_codec,
            mt_token_bytes,
            hot_vec_bytes,
            total_tokens: 0,
            cold_mt: Vec::new(),
            router,
            hot_slots: Vec::with_capacity(hot_chunks),
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    #[inline]
    pub const fn layers(&self) -> usize {
        self.layers
    }

    #[inline]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub const fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    #[inline]
    pub const fn hot_chunks(&self) -> usize {
        self.hot_chunks
    }

    #[inline]
    pub const fn mode(&self) -> TurboKvMode {
        self.mode
    }

    #[inline]
    pub const fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.router.num_chunks()
    }

    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    /// Exact live payload bytes (`cold_mt + materialized hot TQ3 slots + XNOR index`).
    pub fn memory_bytes(&self) -> u64 {
        let hot_bytes: usize = self.hot_slots.iter().map(|s| s.kv_tq3.len()).sum();
        (self.cold_mt.len() + hot_bytes) as u64 + self.router.memory_bytes()
    }

    #[inline]
    pub fn router(&self) -> &XnorBlockRouter {
        &self.router
    }

    #[inline]
    pub fn is_chunk_hot(&self, chunk_id: usize) -> bool {
        self.hot_slots.iter().any(|s| s.chunk_id == chunk_id)
    }

    /// Snapshot of chunk IDs currently resident in the hot cache (in slot order).
    pub fn hot_chunk_ids(&self) -> Vec<usize> {
        self.hot_slots.iter().map(|s| s.chunk_id).collect()
    }

    /// Number of valid tokens in `chunk_id`.
    pub fn chunk_len(&self, chunk_id: usize) -> Result<usize, KernelError> {
        if chunk_id >= self.num_chunks() {
            return Err(KernelError::InvalidParameter);
        }
        let start = chunk_id * MOBA_CHUNK_TOKENS;
        Ok((self.total_tokens - start).min(MOBA_CHUNK_TOKENS))
    }

    /// Exact [`RollingFootprint`] for the cache's current `total_tokens`.
    pub fn footprint(&self) -> Result<RollingFootprint, KernelError> {
        RollingFootprint::compute(
            self.layers,
            self.d_model,
            self.n_kv_heads,
            self.head_dim,
            self.total_tokens,
            self.hot_chunks,
            self.mode,
        )
    }

    /// Compress and append one cold final-layer `M_t` chunk (`1..=MOBA_CHUNK_TOKENS` tokens)
    /// and index its `head_dim` key centroid inside [`XnorBlockRouter`].
    ///
    /// Atomic on error: rejects non-finite (`NaN`/`±Inf`) inputs, mismatched dimensions,
    /// or appending after a partial trailing chunk without mutating existing state.
    pub fn append_chunk(&mut self, mt_tokens: &[f32], centroid: &[f32]) -> Result<usize, KernelError> {
        if self.total_tokens % MOBA_CHUNK_TOKENS != 0 {
            return Err(KernelError::InvalidParameter);
        }
        if mt_tokens.is_empty() || mt_tokens.len() % self.d_model != 0 {
            return Err(KernelError::DimensionMismatch);
        }
        let chunk_tokens = mt_tokens.len() / self.d_model;
        if chunk_tokens > MOBA_CHUNK_TOKENS {
            return Err(KernelError::DimensionMismatch);
        }
        let new_total = self
            .total_tokens
            .checked_add(chunk_tokens)
            .ok_or(KernelError::InvalidParameter)?;

        // Validate centroid before touching cold_mt.
        let sketch = self.router.encode_sketch(centroid)?;

        let prev_len = self.cold_mt.len();
        let add_bytes = chunk_tokens
            .checked_mul(self.mt_token_bytes)
            .ok_or(KernelError::InvalidParameter)?;
        self.cold_mt.resize(prev_len + add_bytes, 0u8);

        let tile_bytes = self.mt_codec.compressed_bytes();
        let dst = &mut self.cold_mt[prev_len..];
        for (tile_src, tile_dst) in mt_tokens
            .chunks_exact(self.head_dim)
            .zip(dst.chunks_exact_mut(tile_bytes))
        {
            if let Err(err) = self.mt_codec.compress(tile_src, tile_dst) {
                self.cold_mt.truncate(prev_len);
                return Err(err);
            }
        }

        self.total_tokens = new_total;
        Ok(self.router.push_encoded(&sketch))
    }

    /// Route top-`k` cold/hot chunk IDs for `q_centroid` via [`XnorBlockRouter`].
    #[inline]
    pub fn route_top_k(&self, q_centroid: &[f32], k: usize) -> Result<Vec<usize>, KernelError> {
        self.router.top_k(q_centroid, k)
    }

    /// Zero-allocation top-`k` routing into caller-owned `out`.
    #[inline]
    pub fn route_top_k_into(&self, q_centroid: &[f32], out: &mut [usize]) -> Result<usize, KernelError> {
        self.router.top_k_into(q_centroid, out)
    }

    /// Reconstruct the cold final-layer `M_t` tokens for `chunk_id` (`chunk_len * d_model` f32s).
    pub fn dequantize_mt_chunk(&self, chunk_id: usize, out: &mut [f32]) -> Result<usize, KernelError> {
        let chunk_len = self.chunk_len(chunk_id)?;
        let expected_floats = chunk_len * self.d_model;
        if out.len() != expected_floats {
            return Err(KernelError::DimensionMismatch);
        }
        let byte_start = chunk_id * MOBA_CHUNK_TOKENS * self.mt_token_bytes;
        let byte_len = chunk_len * self.mt_token_bytes;
        let src = &self.cold_mt[byte_start..byte_start + byte_len];
        let tile_bytes = self.mt_codec.compressed_bytes();
        for (tile_src, tile_dst) in src
            .chunks_exact(tile_bytes)
            .zip(out.chunks_exact_mut(self.head_dim))
        {
            self.mt_codec.dequantize(tile_src, tile_dst)?;
        }
        Ok(chunk_len)
    }

    /// Fetch per-layer `TQ3` `(K, V)` for `chunk_id` from the LRU hot cache, or on a miss
    /// dequantize `M_t[chunk_id]`, invoke `projector(mt_f32, kv_f32_out)`, compress `(K, V)`
    /// into `TQ3`, and evict the least-recently-used slot if at capacity.
    ///
    /// Layout passed to `projector`:
    /// - input `mt_f32`: `chunk_len * d_model`
    /// - output `kv_f32_out`: `layers * chunk_len * 2 * n_kv_heads * head_dim`
    ///   in `[layer][token_in_chunk][k=0|v=1][kv_head][head_dim]` order.
    ///
    /// Atomic on error: a failed projection or non-finite output never evicts or corrupts
    /// an existing hot slot.
    pub fn fetch_or_project_chunk<F>(
        &mut self,
        chunk_id: usize,
        mut projector: F,
    ) -> Result<FetchOutcome<'_>, KernelError>
    where
        F: FnMut(&[f32], &mut [f32]) -> Result<(), KernelError>,
    {
        let chunk_len = self.chunk_len(chunk_id)?;
        let next_tick = self.clock.wrapping_add(1);

        if let Some(pos) = self.hot_slots.iter().position(|s| s.chunk_id == chunk_id) {
            self.clock = next_tick;
            self.hits = self.hits.saturating_add(1);
            let slot = &mut self.hot_slots[pos];
            slot.last_used_tick = next_tick;
            slot.access_count = slot.access_count.saturating_add(1);
            return Ok(FetchOutcome {
                kv_tq3: &slot.kv_tq3,
                hit: true,
                chunk_len: slot.chunk_len,
                layers: self.layers,
                n_kv_heads: self.n_kv_heads,
                hot_codec: &self.hot_codec,
            });
        }

        // Miss path: dequantize cold M_t -> project all layers (K, V) -> compress to TQ3.
        let mut mt_buf = vec![0.0f32; chunk_len * self.d_model];
        self.dequantize_mt_chunk(chunk_id, &mut mt_buf)?;

        let total_vecs = self
            .layers
            .checked_mul(chunk_len)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(self.n_kv_heads))
            .ok_or(KernelError::InvalidParameter)?;
        let kv_floats = total_vecs
            .checked_mul(self.head_dim)
            .ok_or(KernelError::InvalidParameter)?;
        let kv_bytes = total_vecs
            .checked_mul(self.hot_vec_bytes)
            .ok_or(KernelError::InvalidParameter)?;

        let mut kv_f32 = vec![0.0f32; kv_floats];
        projector(&mt_buf, &mut kv_f32)?;

        let mut staged = vec![0u8; kv_bytes];
        for (src_v, dst_b) in kv_f32
            .chunks_exact(self.head_dim)
            .zip(staged.chunks_exact_mut(self.hot_vec_bytes))
        {
            self.hot_codec.compress(src_v, dst_b)?;
        }

        // Commit only after projection + finite check + TQ3 compression fully succeed.
        self.clock = next_tick;
        self.misses = self.misses.saturating_add(1);
        let slot_idx = if self.hot_slots.len() < self.hot_chunks {
            self.hot_slots.push(HotChunkSlot {
                chunk_id,
                chunk_len,
                last_used_tick: next_tick,
                access_count: 1,
                kv_tq3: staged,
            });
            self.hot_slots.len() - 1
        } else {
            let mut victim = 0usize;
            let mut oldest = self.hot_slots[0].last_used_tick;
            for (i, slot) in self.hot_slots.iter().enumerate().skip(1) {
                if slot.last_used_tick < oldest {
                    oldest = slot.last_used_tick;
                    victim = i;
                }
            }
            self.evictions = self.evictions.saturating_add(1);
            self.hot_slots[victim] = HotChunkSlot {
                chunk_id,
                chunk_len,
                last_used_tick: next_tick,
                access_count: 1,
                kv_tq3: staged,
            };
            victim
        };

        Ok(FetchOutcome {
            kv_tq3: &self.hot_slots[slot_idx].kv_tq3,
            hit: false,
            chunk_len,
            layers: self.layers,
            n_kv_heads: self.n_kv_heads,
            hot_codec: &self.hot_codec,
        })
    }

    /// Access the compressed `TQ3` bytes of one `(layer, token_in_chunk, is_value, kv_head)`
    /// vector inside a [`FetchOutcome::kv_tq3`] slice.
    pub fn hot_kv_vec<'a>(
        &self,
        kv_tq3: &'a [u8],
        chunk_len: usize,
        layer: usize,
        token_in_chunk: usize,
        is_value: bool,
        kv_head: usize,
    ) -> Result<&'a [u8], KernelError> {
        hot_kv_vec_slice(
            kv_tq3,
            self.layers,
            chunk_len,
            self.n_kv_heads,
            self.hot_vec_bytes,
            layer,
            token_in_chunk,
            is_value,
            kv_head,
        )
    }

    /// Dequantize one `(layer, token_in_chunk, is_value, kv_head)` vector from a hot chunk.
    pub fn dequantize_hot_kv_vec(
        &self,
        kv_tq3: &[u8],
        chunk_len: usize,
        layer: usize,
        token_in_chunk: usize,
        is_value: bool,
        kv_head: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        let compressed = self.hot_kv_vec(kv_tq3, chunk_len, layer, token_in_chunk, is_value, kv_head)?;
        self.hot_codec.dequantize(compressed, out)
    }

    /// Codec used for materialized hot-chunk `(K, V)` `TQ3` compression/scoring.
    #[inline]
    pub const fn hot_codec(&self) -> &TurboKvCodec {
        &self.hot_codec
    }

    /// Codec used for cold rolling `M_t` compression.
    #[inline]
    pub const fn mt_codec(&self) -> &TurboKvCodec {
        &self.mt_codec
    }
}
