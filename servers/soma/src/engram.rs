// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` 16 KB Block-Sparse Holographic Reduced Representation (HRR)
//! Engram Bank (`#![forbid(unsafe_code)]`, zero external dependencies).
//!
//! Layout:
//! - [`NUM_BLOCKS`] (`16`) sparse blocks × [`BLOCK_DIM`] (`256`) dimensions =
//!   [`ENGRAM_DIM`] (`4,096`) `f32` elements = exact [`ENGRAM_PAYLOAD_BYTES`] (`16,384` bytes).
//! - Deterministic BLAKE3-256 bipolar hypervectors (`±1/16`, exact unit L2 norm in `256`
//!   dims) via [`crate::crypto::blake3_hash`] using the canonical `soma.hrr/256:` domain
//!   separator — one cryptographic bit per dimension, zero PRNG, zero heap allocation.
//! - Exact `O(D log D)` precomputed-twiddle `f32` radix-2 real FFT (128-point complex FFT
//!   for 256-dim real vectors) powering [`rfft_256_f32`], [`irfft_256_f32`], [`bind_256`],
//!   [`unbind_256`], and single-FFT [`unbind_block_f32`] with zero trig/sqrt per query.
//! - Cached block spectra inside [`HolographicEngramBank`] and [`PrecomputedCandidates`]
//!   eliminate redundant BLAKE3 hashing and FFTs across repeated OS recall queries.
//! - Contrastive trap subtraction, incremental orthogonalized residual superposition, and
//!   iterative orthogonal projection cleanup for high recall@1 under shared-block packing.
//! - Lightweight [`EngramLifecycle`] metadata table for labile reconsolidation and archiving.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use crate::crypto::{blake3_hash, Blake3Hasher};

/// Number of sparse HRR blocks in a packed engram bank.
pub const NUM_BLOCKS: usize = 16;

/// Dimensionality of each sparse HRR block (power of two for radix-2 FFT).
pub const BLOCK_DIM: usize = 256;

/// Packed half-spectrum length (`BLOCK_DIM / 2 = 128` complex bins).
pub const RFFT_HALF_DIM: usize = BLOCK_DIM / 2;

/// Total `f32` element count (`16 × 256 = 4,096`).
pub const ENGRAM_DIM: usize = NUM_BLOCKS * BLOCK_DIM;

/// Exact byte size of the `4,096 × f32` tensor payload (`16,384` bytes).
pub const ENGRAM_PAYLOAD_BYTES: usize = ENGRAM_DIM * size_of::<f32>();

/// Default contrastive subtraction coefficient for `rejected_trap`.
pub const DEFAULT_CONTRASTIVE_ALPHA: f32 = 0.35;

/// Default number of iterative orthogonal cleanup passes per block.
pub const DEFAULT_CLEANUP_ITERS: usize = 4;

/// Default multiplicative surprise decay per verified pass.
pub const DEFAULT_SURPRISE_DECAY: f32 = 0.5;

const HRR_SEED_PREFIX: &[u8] = b"soma.hrr/256:";
const STACK_SEED_MAX_LABEL: usize = 64 - HRR_SEED_PREFIX.len();
const BIPOLAR_SCALE: f32 = 1.0 / 16.0; // 1.0 / sqrt(256.0), exact in IEEE-754 f32.
const INV_BLOCK_DIM_F32: f32 = 1.0 / (BLOCK_DIM as f32);
const INV_SQRT_BLOCK_DIM_F32: f32 = 1.0 / 16.0;
const FRAC_1_SQRT_2_F32: f32 = core::f32::consts::FRAC_1_SQRT_2;

/// 16-entry nibble lookup table unpacking 4 bipolar bits (`±1/16`) with zero branches.
const NIBBLE_BIPOLAR: [[f32; 4]; 16] = {
    let mut t = [[0.0_f32; 4]; 16];
    let mut n = 0usize;
    while n < 16 {
        t[n] = [
            if n & 1 != 0 { BIPOLAR_SCALE } else { -BIPOLAR_SCALE },
            if n & 2 != 0 { BIPOLAR_SCALE } else { -BIPOLAR_SCALE },
            if n & 4 != 0 { BIPOLAR_SCALE } else { -BIPOLAR_SCALE },
            if n & 8 != 0 { BIPOLAR_SCALE } else { -BIPOLAR_SCALE },
        ];
        n += 1;
    }
    t
};

/// Precomputed `exp(-2πi k / 256)` for `k = 1..64` (exact IEEE-754 `f32` from `f64`).
const W256_Q_RE: [f32; 63] = [
    9.996988187e-01_f32, 9.987954562e-01_f32, 9.972904567e-01_f32, 9.951847267e-01_f32,
    9.924795346e-01_f32, 9.891765100e-01_f32, 9.852776424e-01_f32, 9.807852804e-01_f32,
    9.757021300e-01_f32, 9.700312532e-01_f32, 9.637760658e-01_f32, 9.569403357e-01_f32,
    9.495281806e-01_f32, 9.415440652e-01_f32, 9.329927988e-01_f32, 9.238795325e-01_f32,
    9.142097557e-01_f32, 9.039892931e-01_f32, 8.932243012e-01_f32, 8.819212643e-01_f32,
    8.700869911e-01_f32, 8.577286100e-01_f32, 8.448535652e-01_f32, 8.314696123e-01_f32,
    8.175848132e-01_f32, 8.032075315e-01_f32, 7.883464276e-01_f32, 7.730104534e-01_f32,
    7.572088465e-01_f32, 7.409511254e-01_f32, 7.242470830e-01_f32, 7.071067812e-01_f32,
    6.895405447e-01_f32, 6.715589548e-01_f32, 6.531728430e-01_f32, 6.343932842e-01_f32,
    6.152315906e-01_f32, 5.956993045e-01_f32, 5.758081914e-01_f32, 5.555702330e-01_f32,
    5.349976199e-01_f32, 5.141027442e-01_f32, 4.928981922e-01_f32, 4.713967368e-01_f32,
    4.496113297e-01_f32, 4.275550934e-01_f32, 4.052413140e-01_f32, 3.826834324e-01_f32,
    3.598950365e-01_f32, 3.368898534e-01_f32, 3.136817404e-01_f32, 2.902846773e-01_f32,
    2.667127575e-01_f32, 2.429801799e-01_f32, 2.191012402e-01_f32, 1.950903220e-01_f32,
    1.709618888e-01_f32, 1.467304745e-01_f32, 1.224106752e-01_f32, 9.801714033e-02_f32,
    7.356456360e-02_f32, 4.906767433e-02_f32, 2.454122852e-02_f32,
];

const W256_Q_IM: [f32; 63] = [
    -2.454122852e-02_f32, -4.906767433e-02_f32, -7.356456360e-02_f32, -9.801714033e-02_f32,
    -1.224106752e-01_f32, -1.467304745e-01_f32, -1.709618888e-01_f32, -1.950903220e-01_f32,
    -2.191012402e-01_f32, -2.429801799e-01_f32, -2.667127575e-01_f32, -2.902846773e-01_f32,
    -3.136817404e-01_f32, -3.368898534e-01_f32, -3.598950365e-01_f32, -3.826834324e-01_f32,
    -4.052413140e-01_f32, -4.275550934e-01_f32, -4.496113297e-01_f32, -4.713967368e-01_f32,
    -4.928981922e-01_f32, -5.141027442e-01_f32, -5.349976199e-01_f32, -5.555702330e-01_f32,
    -5.758081914e-01_f32, -5.956993045e-01_f32, -6.152315906e-01_f32, -6.343932842e-01_f32,
    -6.531728430e-01_f32, -6.715589548e-01_f32, -6.895405447e-01_f32, -7.071067812e-01_f32,
    -7.242470830e-01_f32, -7.409511254e-01_f32, -7.572088465e-01_f32, -7.730104534e-01_f32,
    -7.883464276e-01_f32, -8.032075315e-01_f32, -8.175848132e-01_f32, -8.314696123e-01_f32,
    -8.448535652e-01_f32, -8.577286100e-01_f32, -8.700869911e-01_f32, -8.819212643e-01_f32,
    -8.932243012e-01_f32, -9.039892931e-01_f32, -9.142097557e-01_f32, -9.238795325e-01_f32,
    -9.329927988e-01_f32, -9.415440652e-01_f32, -9.495281806e-01_f32, -9.569403357e-01_f32,
    -9.637760658e-01_f32, -9.700312532e-01_f32, -9.757021300e-01_f32, -9.807852804e-01_f32,
    -9.852776424e-01_f32, -9.891765100e-01_f32, -9.924795346e-01_f32, -9.951847267e-01_f32,
    -9.972904567e-01_f32, -9.987954562e-01_f32, -9.996988187e-01_f32,
];

/// Contiguous precomputed stage twiddles for the 128-point complex radix-2 FFT.
const TW128_RE_8: [f32; 8] = [
    1.000000000e+00_f32, 9.238795325e-01_f32, 7.071067812e-01_f32, 3.826834324e-01_f32,
    6.123233996e-17_f32, -3.826834324e-01_f32, -7.071067812e-01_f32, -9.238795325e-01_f32,
];
const TW128_IM_8: [f32; 8] = [
    -0.000000000e+00_f32, -3.826834324e-01_f32, -7.071067812e-01_f32, -9.238795325e-01_f32,
    -1.000000000e+00_f32, -9.238795325e-01_f32, -7.071067812e-01_f32, -3.826834324e-01_f32,
];
const TW128_RE_16: [f32; 16] = [
    1.000000000e+00_f32, 9.807852804e-01_f32, 9.238795325e-01_f32, 8.314696123e-01_f32,
    7.071067812e-01_f32, 5.555702330e-01_f32, 3.826834324e-01_f32, 1.950903220e-01_f32,
    6.123233996e-17_f32, -1.950903220e-01_f32, -3.826834324e-01_f32, -5.555702330e-01_f32,
    -7.071067812e-01_f32, -8.314696123e-01_f32, -9.238795325e-01_f32, -9.807852804e-01_f32,
];
const TW128_IM_16: [f32; 16] = [
    -0.000000000e+00_f32, -1.950903220e-01_f32, -3.826834324e-01_f32, -5.555702330e-01_f32,
    -7.071067812e-01_f32, -8.314696123e-01_f32, -9.238795325e-01_f32, -9.807852804e-01_f32,
    -1.000000000e+00_f32, -9.807852804e-01_f32, -9.238795325e-01_f32, -8.314696123e-01_f32,
    -7.071067812e-01_f32, -5.555702330e-01_f32, -3.826834324e-01_f32, -1.950903220e-01_f32,
];
const TW128_RE_32: [f32; 32] = [
    1.000000000e+00_f32, 9.951847267e-01_f32, 9.807852804e-01_f32, 9.569403357e-01_f32,
    9.238795325e-01_f32, 8.819212643e-01_f32, 8.314696123e-01_f32, 7.730104534e-01_f32,
    7.071067812e-01_f32, 6.343932842e-01_f32, 5.555702330e-01_f32, 4.713967368e-01_f32,
    3.826834324e-01_f32, 2.902846773e-01_f32, 1.950903220e-01_f32, 9.801714033e-02_f32,
    6.123233996e-17_f32, -9.801714033e-02_f32, -1.950903220e-01_f32, -2.902846773e-01_f32,
    -3.826834324e-01_f32, -4.713967368e-01_f32, -5.555702330e-01_f32, -6.343932842e-01_f32,
    -7.071067812e-01_f32, -7.730104534e-01_f32, -8.314696123e-01_f32, -8.819212643e-01_f32,
    -9.238795325e-01_f32, -9.569403357e-01_f32, -9.807852804e-01_f32, -9.951847267e-01_f32,
];
const TW128_IM_32: [f32; 32] = [
    -0.000000000e+00_f32, -9.801714033e-02_f32, -1.950903220e-01_f32, -2.902846773e-01_f32,
    -3.826834324e-01_f32, -4.713967368e-01_f32, -5.555702330e-01_f32, -6.343932842e-01_f32,
    -7.071067812e-01_f32, -7.730104534e-01_f32, -8.314696123e-01_f32, -8.819212643e-01_f32,
    -9.238795325e-01_f32, -9.569403357e-01_f32, -9.807852804e-01_f32, -9.951847267e-01_f32,
    -1.000000000e+00_f32, -9.951847267e-01_f32, -9.807852804e-01_f32, -9.569403357e-01_f32,
    -9.238795325e-01_f32, -8.819212643e-01_f32, -8.314696123e-01_f32, -7.730104534e-01_f32,
    -7.071067812e-01_f32, -6.343932842e-01_f32, -5.555702330e-01_f32, -4.713967368e-01_f32,
    -3.826834324e-01_f32, -2.902846773e-01_f32, -1.950903220e-01_f32, -9.801714033e-02_f32,
];
const TW128_RE_64: [f32; 64] = [
    1.000000000e+00_f32, 9.987954562e-01_f32, 9.951847267e-01_f32, 9.891765100e-01_f32,
    9.807852804e-01_f32, 9.700312532e-01_f32, 9.569403357e-01_f32, 9.415440652e-01_f32,
    9.238795325e-01_f32, 9.039892931e-01_f32, 8.819212643e-01_f32, 8.577286100e-01_f32,
    8.314696123e-01_f32, 8.032075315e-01_f32, 7.730104534e-01_f32, 7.409511254e-01_f32,
    7.071067812e-01_f32, 6.715589548e-01_f32, 6.343932842e-01_f32, 5.956993045e-01_f32,
    5.555702330e-01_f32, 5.141027442e-01_f32, 4.713967368e-01_f32, 4.275550934e-01_f32,
    3.826834324e-01_f32, 3.368898534e-01_f32, 2.902846773e-01_f32, 2.429801799e-01_f32,
    1.950903220e-01_f32, 1.467304745e-01_f32, 9.801714033e-02_f32, 4.906767433e-02_f32,
    6.123233996e-17_f32, -4.906767433e-02_f32, -9.801714033e-02_f32, -1.467304745e-01_f32,
    -1.950903220e-01_f32, -2.429801799e-01_f32, -2.902846773e-01_f32, -3.368898534e-01_f32,
    -3.826834324e-01_f32, -4.275550934e-01_f32, -4.713967368e-01_f32, -5.141027442e-01_f32,
    -5.555702330e-01_f32, -5.956993045e-01_f32, -6.343932842e-01_f32, -6.715589548e-01_f32,
    -7.071067812e-01_f32, -7.409511254e-01_f32, -7.730104534e-01_f32, -8.032075315e-01_f32,
    -8.314696123e-01_f32, -8.577286100e-01_f32, -8.819212643e-01_f32, -9.039892931e-01_f32,
    -9.238795325e-01_f32, -9.415440652e-01_f32, -9.569403357e-01_f32, -9.700312532e-01_f32,
    -9.807852804e-01_f32, -9.891765100e-01_f32, -9.951847267e-01_f32, -9.987954562e-01_f32,
];
const TW128_IM_64: [f32; 64] = [
    -0.000000000e+00_f32, -4.906767433e-02_f32, -9.801714033e-02_f32, -1.467304745e-01_f32,
    -1.950903220e-01_f32, -2.429801799e-01_f32, -2.902846773e-01_f32, -3.368898534e-01_f32,
    -3.826834324e-01_f32, -4.275550934e-01_f32, -4.713967368e-01_f32, -5.141027442e-01_f32,
    -5.555702330e-01_f32, -5.956993045e-01_f32, -6.343932842e-01_f32, -6.715589548e-01_f32,
    -7.071067812e-01_f32, -7.409511254e-01_f32, -7.730104534e-01_f32, -8.032075315e-01_f32,
    -8.314696123e-01_f32, -8.577286100e-01_f32, -8.819212643e-01_f32, -9.039892931e-01_f32,
    -9.238795325e-01_f32, -9.415440652e-01_f32, -9.569403357e-01_f32, -9.700312532e-01_f32,
    -9.807852804e-01_f32, -9.891765100e-01_f32, -9.951847267e-01_f32, -9.987954562e-01_f32,
    -1.000000000e+00_f32, -9.987954562e-01_f32, -9.951847267e-01_f32, -9.891765100e-01_f32,
    -9.807852804e-01_f32, -9.700312532e-01_f32, -9.569403357e-01_f32, -9.415440652e-01_f32,
    -9.238795325e-01_f32, -9.039892931e-01_f32, -8.819212643e-01_f32, -8.577286100e-01_f32,
    -8.314696123e-01_f32, -8.032075315e-01_f32, -7.730104534e-01_f32, -7.409511254e-01_f32,
    -7.071067812e-01_f32, -6.715589548e-01_f32, -6.343932842e-01_f32, -5.956993045e-01_f32,
    -5.555702330e-01_f32, -5.141027442e-01_f32, -4.713967368e-01_f32, -4.275550934e-01_f32,
    -3.826834324e-01_f32, -3.368898534e-01_f32, -2.902846773e-01_f32, -2.429801799e-01_f32,
    -1.950903220e-01_f32, -1.467304745e-01_f32, -9.801714033e-02_f32, -4.906767433e-02_f32,
];

const BIT_REV_128: [u8; 128] = [
    0, 64, 32, 96, 16, 80, 48, 112, 8, 72, 40, 104, 24, 88, 56, 120,
    4, 68, 36, 100, 20, 84, 52, 116, 12, 76, 44, 108, 28, 92, 60, 124,
    2, 66, 34, 98, 18, 82, 50, 114, 10, 74, 42, 106, 26, 90, 58, 122,
    6, 70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62, 126,
    1, 65, 33, 97, 17, 81, 49, 113, 9, 73, 41, 105, 25, 89, 57, 121,
    5, 69, 37, 101, 21, 85, 53, 117, 13, 77, 45, 109, 29, 93, 61, 125,
    3, 67, 35, 99, 19, 83, 51, 115, 11, 75, 43, 107, 27, 91, 59, 123,
    7, 71, 39, 103, 23, 87, 55, 119, 15, 79, 47, 111, 31, 95, 63, 127,
];

/// Packed 128-bin real FFT spectrum of a 256-dim `f32` block (exact 1,024 bytes):
/// - `re[0]`: real DC bin `X[0]`
/// - `im[0]`: real Nyquist bin `X[128]`
/// - `re[k]`, `im[k]` for `k = 1..128`: positive frequencies `X[k]`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSpectrum256 {
    pub re: [f32; RFFT_HALF_DIM],
    pub im: [f32; RFFT_HALF_DIM],
}

impl BlockSpectrum256 {
    pub const ZERO: Self = Self {
        re: [0.0; RFFT_HALF_DIM],
        im: [0.0; RFFT_HALF_DIM],
    };
}

impl Default for BlockSpectrum256 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Precomputed candidate vectors and half-spectra (plus optional cached cues) so
/// repeated OS recall queries execute zero redundant BLAKE3 hashes and at most one
/// half-size 128-pt complex FFT (or zero FFTs for Parseval pair scoring).
#[derive(Debug, Clone)]
pub struct PrecomputedCandidates {
    labels: Vec<String>,
    vecs: Vec<[f32; BLOCK_DIM]>,
    spectra: Vec<BlockSpectrum256>,
    cue_cache: BTreeMap<String, (usize, BlockSpectrum256)>,
}

impl PrecomputedCandidates {
    /// Precompute BLAKE3 bipolar vectors and packed real FFT spectra once for `candidates`.
    pub fn new(candidates: &[&str]) -> Self {
        let mut labels = Vec::with_capacity(candidates.len());
        let mut vecs = Vec::with_capacity(candidates.len());
        let mut spectra = Vec::with_capacity(candidates.len());
        for &cand in candidates {
            let v = seed_block_vec(cand);
            let s = rfft_256_f32(&v);
            labels.push(String::from(cand));
            vecs.push(v);
            spectra.push(s);
        }
        Self {
            labels,
            vecs,
            spectra,
            cue_cache: BTreeMap::new(),
        }
    }

    /// Also precompute block indices and real FFT spectra for frequently queried `cues`.
    pub fn with_cues(mut self, cues: &[&str]) -> Self {
        for &cue in cues {
            self.cache_cue(cue);
        }
        self
    }

    /// Cache `cue`'s block index and FFT spectrum if not already present.
    pub fn cache_cue(&mut self, cue: &str) -> (usize, &BlockSpectrum256) {
        if !self.cue_cache.contains_key(cue) {
            let block_idx = block_for_cue(cue);
            let spec = rfft_256_f32(&seed_block_vec(cue));
            self.cue_cache.insert(String::from(cue), (block_idx, spec));
        }
        let (block_idx, spec) = self
            .cue_cache
            .get(cue)
            .unwrap_or_else(|| unreachable!());
        (*block_idx, spec)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    #[inline]
    pub fn label(&self, idx: usize) -> Option<&str> {
        self.labels.get(idx).map(String::as_str)
    }

    #[inline]
    pub fn candidate_vec(&self, idx: usize) -> Option<&[f32; BLOCK_DIM]> {
        self.vecs.get(idx)
    }

    #[inline]
    pub fn candidate_spectrum(&self, idx: usize) -> Option<&BlockSpectrum256> {
        self.spectra.get(idx)
    }

    #[inline]
    pub fn cue_cached(&self, cue: &str) -> Option<(usize, &BlockSpectrum256)> {
        self.cue_cache.get(cue).map(|(b, s)| (*b, s))
    }
}

/// Lifecycle state of an engram inside [`HolographicEngramBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EngramLifecycle {
    #[default]
    Active,
    Labile,
    Crystallized,
    Archived,
}

/// Lightweight epistemic metadata row for a fact stored in [`HolographicEngramBank`].
#[derive(Debug, Clone, PartialEq)]
pub struct EngramEntry {
    pub cue: String,
    pub value: String,
    pub rejected_trap: Option<String>,
    pub contrastive_alpha: f32,
    pub block_idx: usize,
    pub surprise: f32,
    pub pass_streak: u32,
    pub fail_count: u32,
    pub lifecycle: EngramLifecycle,
    pub version: u64,
    pub merge_count: u32,
}

/// Deterministically select the sparse block index in `[0, 16)` via `blake3(cue)[0] % 16`.
#[inline]
pub fn block_for_cue(cue: &str) -> usize {
    let digest = blake3_hash(cue.as_bytes());
    (digest[0] as usize) & (NUM_BLOCKS - 1)
}

/// Generate a deterministic BLAKE3-seeded unit-norm 256-dim bipolar hypervector (`±1/16`)
/// for `label` using one `soma.hrr/256:`-domain-separated BLAKE3-256 digest (one cryptographic
/// bit per dimension, exact L2 norm `1.0`, zero PRNG, zero heap allocation).
pub fn seed_block_vec(label: &str) -> [f32; BLOCK_DIM] {
    let label_bytes = label.as_bytes();
    let digest = if label_bytes.len() <= STACK_SEED_MAX_LABEL {
        let mut buf = [0u8; 64];
        buf[..HRR_SEED_PREFIX.len()].copy_from_slice(HRR_SEED_PREFIX);
        let total_len = HRR_SEED_PREFIX.len() + label_bytes.len();
        buf[HRR_SEED_PREFIX.len()..total_len].copy_from_slice(label_bytes);
        blake3_hash(&buf[..total_len])
    } else {
        let mut hasher = Blake3Hasher::new();
        hasher.update(HRR_SEED_PREFIX);
        hasher.update(label_bytes);
        hasher.finalize()
    };

    let mut out = [0.0_f32; BLOCK_DIM];
    for (byte_idx, &byte) in digest.iter().enumerate() {
        let base = byte_idx * 8;
        out[base..base + 4].copy_from_slice(&NIBBLE_BIPOLAR[(byte & 0x0F) as usize]);
        out[base + 4..base + 8].copy_from_slice(&NIBBLE_BIPOLAR[(byte >> 4) as usize]);
    }
    out
}

/// Circular convolution binding (`a ⊛ b`) over 256 dimensions via precomputed-twiddle
/// `f32` radix-2 real FFT.
pub fn bind_256(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
    let sa = rfft_256_f32(a);
    let sb = rfft_256_f32(b);
    bind_spectra_f32(&sa, &sb)
}

/// Circular correlation unbinding (`bound ★ key`) over 256 dimensions via precomputed-twiddle
/// `f32` radix-2 real FFT.
///
/// Approximate inverse of [`bind_256`] and exact adjoint: `dot(unbind_256(bound, a), b) ==
/// dot(bound, bind_256(a, b))`.
pub fn unbind_256(bound: &[f32; BLOCK_DIM], key: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
    let sb = rfft_256_f32(bound);
    let sk = rfft_256_f32(key);
    unbind_block_f32(&sb, &sk)
}

/// Single-FFT circular convolution from two precomputed packed real spectra
/// (fused directly into the inverse 128-pt FFT input; zero intermediate spectrum or memset).
#[inline]
fn bind_spectra_f32(a: &BlockSpectrum256, b: &BlockSpectrum256) -> [f32; BLOCK_DIM] {
    let mut p_re = [0.0_f32; RFFT_HALF_DIM];
    let mut p_im = [0.0_f32; RFFT_HALF_DIM];

    let x0 = a.re[0] * b.re[0];
    let xh = a.im[0] * b.im[0];
    p_re[0] = x0 + xh;
    p_im[0] = xh - x0;

    let a64r = a.re[64];
    let a64i = a.im[64];
    let b64r = b.re[64];
    let b64i = b.im[64];
    p_re[64] = 2.0 * (a64r * b64r - a64i * b64i);
    p_im[64] = 2.0 * (a64r * b64i + a64i * b64r);

    for k in 1..64 {
        let kc = RFFT_HALF_DIM - k;
        let xkr = a.re[k] * b.re[k] - a.im[k] * b.im[k];
        let xki = a.re[k] * b.im[k] + a.im[k] * b.re[k];
        let xcr = a.re[kc] * b.re[kc] - a.im[kc] * b.im[kc];
        let xci = a.re[kc] * b.im[kc] + a.im[kc] * b.re[kc];

        let sr = xkr + xcr;
        let si = xki - xci;
        let dr = xkr - xcr;
        let di = xki + xci;

        let wr = W256_Q_RE[k - 1];
        let wi = W256_Q_IM[k - 1];
        let o2r = wr * dr + wi * di;
        let o2i = wr * di - wi * dr;

        p_re[k] = sr - o2i;
        p_im[k] = -(si + o2r);
        p_re[kc] = sr + o2i;
        p_im[kc] = si - o2r;
    }

    irfft_from_packed_p(&p_re, &p_im)
}

/// Single-FFT circular correlation unbinding (`bound ★ key`) from precomputed packed
/// real spectra (`1 × 128`-pt complex FFT, fused Hermitian product, zero memset, zero BLAKE3).
#[inline]
pub fn unbind_block_f32(
    bound: &BlockSpectrum256,
    key: &BlockSpectrum256,
) -> [f32; BLOCK_DIM] {
    let mut p_re = [0.0_f32; RFFT_HALF_DIM];
    let mut p_im = [0.0_f32; RFFT_HALF_DIM];

    let x0 = bound.re[0] * key.re[0];
    let xh = bound.im[0] * key.im[0];
    p_re[0] = x0 + xh;
    p_im[0] = xh - x0;

    let a64r = bound.re[64];
    let a64i = bound.im[64];
    let b64r = key.re[64];
    let b64i = key.im[64];
    p_re[64] = 2.0 * (a64r * b64r + a64i * b64i);
    p_im[64] = 2.0 * (a64i * b64r - a64r * b64i);

    for k in 1..64 {
        let kc = RFFT_HALF_DIM - k;
        let xkr = bound.re[k] * key.re[k] + bound.im[k] * key.im[k];
        let xki = bound.im[k] * key.re[k] - bound.re[k] * key.im[k];
        let xcr = bound.re[kc] * key.re[kc] + bound.im[kc] * key.im[kc];
        let xci = bound.im[kc] * key.re[kc] - bound.re[kc] * key.im[kc];

        let sr = xkr + xcr;
        let si = xki - xci;
        let dr = xkr - xcr;
        let di = xki + xci;

        let wr = W256_Q_RE[k - 1];
        let wi = W256_Q_IM[k - 1];
        let o2r = wr * dr + wi * di;
        let o2i = wr * di - wi * dr;

        p_re[k] = sr - o2i;
        p_im[k] = -(si + o2r);
        p_re[kc] = sr + o2i;
        p_im[kc] = si - o2r;
    }

    irfft_from_packed_p(&p_re, &p_im)
}

/// Forward 256-point real FFT using one 128-point complex FFT with precomputed twiddles.
pub fn rfft_256_f32(x: &[f32; BLOCK_DIM]) -> BlockSpectrum256 {
    let mut z_re = [0.0_f32; RFFT_HALF_DIM];
    let mut z_im = [0.0_f32; RFFT_HALF_DIM];

    // Fuse 7-bit bit-reversal + stage 0 (half=1) + stage 1 (half=2) into a radix-4 load.
    for g in 0..(RFFT_HALF_DIM / 4) {
        let o = g * 4;
        let i0 = (BIT_REV_128[o] as usize) * 2;
        let i1 = (BIT_REV_128[o + 1] as usize) * 2;
        let i2 = (BIT_REV_128[o + 2] as usize) * 2;
        let i3 = (BIT_REV_128[o + 3] as usize) * 2;

        let z0r = x[i0];
        let z0i = x[i0 + 1];
        let z1r = x[i1];
        let z1i = x[i1 + 1];
        let z2r = x[i2];
        let z2i = x[i2 + 1];
        let z3r = x[i3];
        let z3i = x[i3 + 1];

        let t0r = z0r + z1r;
        let t0i = z0i + z1i;
        let t1r = z0r - z1r;
        let t1i = z0i - z1i;
        let t2r = z2r + z3r;
        let t2i = z2i + z3i;
        let t3r = z2r - z3r;
        let t3i = z2i - z3i;

        z_re[o] = t0r + t2r;
        z_im[o] = t0i + t2i;
        z_re[o + 2] = t0r - t2r;
        z_im[o + 2] = t0i - t2i;
        z_re[o + 1] = t1r + t3i;
        z_im[o + 1] = t1i - t3r;
        z_re[o + 3] = t1r - t3i;
        z_im[o + 3] = t1i + t3r;
    }

    fft_128_stages_from_4(&mut z_re, &mut z_im);

    let mut out = BlockSpectrum256::ZERO;
    out.re[0] = z_re[0] + z_im[0];
    out.im[0] = z_re[0] - z_im[0];
    out.re[64] = z_re[64];
    out.im[64] = -z_im[64];

    for k in 1..64 {
        let kc = RFFT_HALF_DIM - k;
        let zkr = z_re[k];
        let zki = z_im[k];
        let zcr = z_re[kc];
        let zci = z_im[kc];

        let er = 0.5 * (zkr + zcr);
        let ei = 0.5 * (zki - zci);
        let or_ = 0.5 * (zki + zci);
        let oi = 0.5 * (zcr - zkr);

        let wr = W256_Q_RE[k - 1];
        let wi = W256_Q_IM[k - 1];
        let tr = wr * or_ - wi * oi;
        let ti = wr * oi + wi * or_;

        out.re[k] = er + tr;
        out.im[k] = ei + ti;
        out.re[kc] = er - tr;
        out.im[kc] = ti - ei;
    }
    out
}

/// Inverse 256-point real FFT from a packed half-spectrum using one 128-point complex FFT.
pub fn irfft_256_f32(spec: &BlockSpectrum256) -> [f32; BLOCK_DIM] {
    let mut p_re = [0.0_f32; RFFT_HALF_DIM];
    let mut p_im = [0.0_f32; RFFT_HALF_DIM];

    p_re[0] = spec.re[0] + spec.im[0];
    p_im[0] = spec.im[0] - spec.re[0];
    p_re[64] = 2.0 * spec.re[64];
    p_im[64] = 2.0 * spec.im[64];

    for k in 1..64 {
        let kc = RFFT_HALF_DIM - k;
        let xkr = spec.re[k];
        let xki = spec.im[k];
        let xcr = spec.re[kc];
        let xci = spec.im[kc];

        let sr = xkr + xcr;
        let si = xki - xci;
        let dr = xkr - xcr;
        let di = xki + xci;

        let wr = W256_Q_RE[k - 1];
        let wi = W256_Q_IM[k - 1];
        let o2r = wr * dr + wi * di;
        let o2i = wr * di - wi * dr;

        p_re[k] = sr - o2i;
        p_im[k] = -(si + o2r);
        p_re[kc] = sr + o2i;
        p_im[kc] = si - o2r;
    }

    irfft_from_packed_p(&p_re, &p_im)
}

#[inline]
fn irfft_from_packed_p(
    p_re: &[f32; RFFT_HALF_DIM],
    p_im: &[f32; RFFT_HALF_DIM],
) -> [f32; BLOCK_DIM] {
    let mut w_re = [0.0_f32; RFFT_HALF_DIM];
    let mut w_im = [0.0_f32; RFFT_HALF_DIM];
    // Fuse 7-bit bit-reversal + stage 0 + stage 1 directly into w_re/w_im.
    for g in 0..(RFFT_HALF_DIM / 4) {
        let o = g * 4;
        let i0 = BIT_REV_128[o] as usize;
        let i1 = BIT_REV_128[o + 1] as usize;
        let i2 = BIT_REV_128[o + 2] as usize;
        let i3 = BIT_REV_128[o + 3] as usize;

        let z0r = p_re[i0];
        let z0i = p_im[i0];
        let z1r = p_re[i1];
        let z1i = p_im[i1];
        let z2r = p_re[i2];
        let z2i = p_im[i2];
        let z3r = p_re[i3];
        let z3i = p_im[i3];

        let t0r = z0r + z1r;
        let t0i = z0i + z1i;
        let t1r = z0r - z1r;
        let t1i = z0i - z1i;
        let t2r = z2r + z3r;
        let t2i = z2i + z3i;
        let t3r = z2r - z3r;
        let t3i = z2i - z3i;

        w_re[o] = t0r + t2r;
        w_im[o] = t0i + t2i;
        w_re[o + 2] = t0r - t2r;
        w_im[o + 2] = t0i - t2i;
        w_re[o + 1] = t1r + t3i;
        w_im[o + 1] = t1i - t3r;
        w_re[o + 3] = t1r - t3i;
        w_im[o + 3] = t1i + t3r;
    }

    fft_128_stages_from_4(&mut w_re, &mut w_im);

    let mut out = [0.0_f32; BLOCK_DIM];
    for n in 0..RFFT_HALF_DIM {
        out[2 * n] = w_re[n] * INV_BLOCK_DIM_F32;
        out[2 * n + 1] = -w_im[n] * INV_BLOCK_DIM_F32;
    }
    out
}

/// Complete stages `half = 4, 8, 16, 32, 64` of a 128-point complex forward FFT using
/// contiguous precomputed twiddle arrays (auto-vectorizable, zero branching).
#[inline]
fn fft_128_stages_from_4(re: &mut [f32; RFFT_HALF_DIM], im: &mut [f32; RFFT_HALF_DIM]) {
    // Stage half=4: constant twiddles (1,0), (c,-c), (0,-1), (-c,-c).
    let c = FRAC_1_SQRT_2_F32;
    let mut base = 0usize;
    while base < RFFT_HALF_DIM {
        // k = 0: tw = (1, 0)
        let (ur0, ui0) = (re[base], im[base]);
        let (tr0, ti0) = (re[base + 4], im[base + 4]);
        re[base] = ur0 + tr0;
        im[base] = ui0 + ti0;
        re[base + 4] = ur0 - tr0;
        im[base + 4] = ui0 - ti0;

        // k = 1: tw = (c, -c)
        let (ur1, ui1) = (re[base + 1], im[base + 1]);
        let (vr1, vi1) = (re[base + 5], im[base + 5]);
        let tr1 = (vr1 + vi1) * c;
        let ti1 = (vi1 - vr1) * c;
        re[base + 1] = ur1 + tr1;
        im[base + 1] = ui1 + ti1;
        re[base + 5] = ur1 - tr1;
        im[base + 5] = ui1 - ti1;

        // k = 2: tw = (0, -1)
        let (ur2, ui2) = (re[base + 2], im[base + 2]);
        let (vr2, vi2) = (re[base + 6], im[base + 6]);
        re[base + 2] = ur2 + vi2;
        im[base + 2] = ui2 - vr2;
        re[base + 6] = ur2 - vi2;
        im[base + 6] = ui2 + vr2;

        // k = 3: tw = (-c, -c)
        let (ur3, ui3) = (re[base + 3], im[base + 3]);
        let (vr3, vi3) = (re[base + 7], im[base + 7]);
        let tr3 = (vi3 - vr3) * c;
        let ti3 = -(vr3 + vi3) * c;
        re[base + 3] = ur3 + tr3;
        im[base + 3] = ui3 + ti3;
        re[base + 7] = ur3 - tr3;
        im[base + 7] = ui3 - ti3;

        base += 8;
    }

    fft_stage_slice(re, im, 8, &TW128_RE_8, &TW128_IM_8);
    fft_stage_slice(re, im, 16, &TW128_RE_16, &TW128_IM_16);
    fft_stage_slice(re, im, 32, &TW128_RE_32, &TW128_IM_32);
    fft_stage_slice(re, im, 64, &TW128_RE_64, &TW128_IM_64);
}

#[inline]
fn fft_stage_slice(
    re: &mut [f32; RFFT_HALF_DIM],
    im: &mut [f32; RFFT_HALF_DIM],
    half: usize,
    tw_re: &[f32],
    tw_im: &[f32],
) {
    let size = half << 1;
    let mut base = 0usize;
    while base < RFFT_HALF_DIM {
        for k in 0..half {
            let u = base + k;
            let v = u + half;
            let vr = re[v];
            let vi = im[v];
            let wr = tw_re[k];
            let wi = tw_im[k];
            let tr = vr * wr - vi * wi;
            let ti = vr * wi + vi * wr;
            let ur = re[u];
            let ui = im[u];
            re[u] = ur + tr;
            im[u] = ui + ti;
            re[v] = ur - tr;
            im[v] = ui - ti;
        }
        base += size;
    }
}

/// Exact `16,384`-byte (`16` blocks × `256` dims × `f32`) block-sparse HRR engram bank
/// with cached packed real spectra (`16 KiB`), contrastive trap suppression, iterative
/// orthogonal cleanup, and lightweight [`EngramLifecycle`] metadata tracking.
#[derive(Debug, Clone)]
pub struct HolographicEngramBank {
    blocks: Box<[f32; ENGRAM_DIM]>,
    block_ffts: Box<[BlockSpectrum256; NUM_BLOCKS]>,
    block_scales: [f64; NUM_BLOCKS],
    entries: Vec<EngramEntry>,
    by_cue: BTreeMap<String, usize>,
}

impl Default for HolographicEngramBank {
    fn default() -> Self {
        Self::new()
    }
}

impl HolographicEngramBank {
    /// Allocate an empty zeroed `16,384`-byte bank directly on the heap.
    pub fn new() -> Self {
        Self {
            blocks: boxed_zeroed_blocks(),
            block_ffts: boxed_zeroed_spectra(),
            block_scales: [0.0; NUM_BLOCKS],
            entries: Vec::new(),
            by_cue: BTreeMap::new(),
        }
    }

    /// Read-only access to the cached packed real FFT spectrum for `block_idx`.
    #[inline]
    pub fn block_spectrum(&self, block_idx: usize) -> Option<&BlockSpectrum256> {
        self.block_ffts.get(block_idx)
    }

    /// Number of tracked metadata entries in the bank.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` when the bank holds no metadata entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return all tracked metadata entries.
    pub fn entries(&self) -> &[EngramEntry] {
        &self.entries
    }

    /// Look up lifecycle metadata for `cue`.
    pub fn entry(&self, cue: &str) -> Option<&EngramEntry> {
        self.by_cue.get(cue).map(|&idx| &self.entries[idx])
    }

    /// Return a read-only view of all `4,096` packed `f32` weights.
    pub fn blocks(&self) -> &[f32; ENGRAM_DIM] {
        &self.blocks
    }

    /// Count how many of the 16 sparse blocks currently hold non-zero energy.
    pub fn active_block_count(&self) -> usize {
        self.block_scales.iter().filter(|&&s| s > 1.0e-12).count()
    }

    /// Bind `(cue, value)` with optional contrastive subtraction of `rejected_trap`
    /// weighted by `contrastive_alpha`, and superpose it into `cue`'s BLAKE3-selected
    /// block using incremental orthogonalized residual accumulation followed by unit-L2
    /// normalization.
    ///
    /// If `cue` already exists in the metadata table, its entry is updated in place
    /// (incrementing `version` and `merge_count`, preserving `fail_count` and `surprise`,
    /// resetting `pass_streak` to `0`, and transitioning `Crystallized`, `Labile`, or
    /// `Archived` entries to [`EngramLifecycle::Labile`] for reconsolidation while keeping
    /// `Active` entries `Active`) and only its target block is cleanly rebuilt so stale
    /// values leave no residual ghosting.
    pub fn insert_fact(
        &mut self,
        cue: &str,
        value: &str,
        rejected_trap: Option<&str>,
        contrastive_alpha: f32,
    ) {
        let block_idx = block_for_cue(cue);
        let alpha = sanitize_nonneg(contrastive_alpha);

        if let Some(&idx) = self.by_cue.get(cue) {
            let entry = &mut self.entries[idx];
            entry.value = String::from(value);
            entry.rejected_trap = rejected_trap.map(String::from);
            entry.contrastive_alpha = alpha;
            entry.block_idx = block_idx;
            entry.pass_streak = 0;
            entry.lifecycle = match entry.lifecycle {
                EngramLifecycle::Crystallized
                | EngramLifecycle::Labile
                | EngramLifecycle::Archived => EngramLifecycle::Labile,
                EngramLifecycle::Active => EngramLifecycle::Active,
            };
            entry.merge_count = entry.merge_count.saturating_add(1);
            entry.version = entry.version.saturating_add(1);
            self.rebuild_block(block_idx, DEFAULT_CLEANUP_ITERS);
            return;
        }

        let idx = self.entries.len();
        let entry = EngramEntry {
            cue: String::from(cue),
            value: String::from(value),
            rejected_trap: rejected_trap.map(String::from),
            contrastive_alpha: alpha,
            block_idx,
            surprise: 0.0,
            pass_streak: 0,
            fail_count: 0,
            lifecycle: EngramLifecycle::Active,
            version: 1,
            merge_count: 0,
        };
        let weight = entry_weight(&entry);
        self.entries.push(entry);
        self.by_cue.insert(String::from(cue), idx);

        let cue_vec = seed_block_vec(cue);
        let cue_spec = rfft_256_f32(&cue_vec);
        let val_vec = seed_block_vec(value);
        let pos = normalize_f32_to_f64(&bind_spectra_f32(&cue_spec, &rfft_256_f32(&val_vec)));
        let neg = rejected_trap.map(|trap| {
            let trap_vec = seed_block_vec(trap);
            normalize_f32_to_f64(&bind_spectra_f32(&cue_spec, &rfft_256_f32(&trap_vec)))
        });

        let base = block_idx * BLOCK_DIM;
        let prev_scale = self.block_scales[block_idx];
        let mut acc = [0.0_f64; BLOCK_DIM];
        if prev_scale > 1.0e-12 {
            for d in 0..BLOCK_DIM {
                acc[d] = (self.blocks[base + d] as f64) * prev_scale;
            }
        }

        // Incremental orthogonalized residual accumulation preserves equal weight across
        // early and late inserts in the same block.
        let mut delta = [0.0_f64; BLOCK_DIM];
        let alpha_f64 = alpha as f64;
        for d in 0..BLOCK_DIM {
            delta[d] = weight * pos[d];
            if let Some(ref neg_vec) = neg {
                delta[d] -= alpha_f64 * weight * neg_vec[d];
            }
        }

        let acc_norm_sq = dot_f64(&acc, &acc);
        if acc_norm_sq > 1.0e-12 {
            let proj = dot_f64(&delta, &acc) / acc_norm_sq;
            for d in 0..BLOCK_DIM {
                delta[d] -= proj * acc[d];
            }
        }

        for d in 0..BLOCK_DIM {
            acc[d] += delta[d];
        }

        self.store_normalized_block(block_idx, &acc);
    }

    /// Run `iters` passes of iterative orthogonal projection cleanup across all active
    /// (non-`Archived`) entries in every block, sharpening positive recall targets and
    /// suppressing contrastive traps under heavy shared-block superposition.
    ///
    /// No-op when metadata `entries` is empty (e.g., on a weights-only bank restored via
    /// [`Self::from_bytes`]) so restored holographic blocks are never wiped silently.
    pub fn cleanup(&mut self, iters: usize) {
        if self.entries.is_empty() {
            return;
        }
        for block_idx in 0..NUM_BLOCKS {
            self.rebuild_block(block_idx, iters);
        }
    }

    /// Transition `cue` to [`EngramLifecycle::Labile`], demote its previous `value` to
    /// `rejected_trap`, install `repair_value`, and rebuild its block cleanly.
    pub fn mark_labile_and_patch(
        &mut self,
        cue: &str,
        repair_value: &str,
        new_surprise: f32,
    ) -> bool {
        let Some(&idx) = self.by_cue.get(cue) else {
            return false;
        };
        let block_idx = {
            let rec = &mut self.entries[idx];
            rec.lifecycle = EngramLifecycle::Labile;
            rec.fail_count = rec.fail_count.saturating_add(1);
            rec.pass_streak = 0;
            let old_val = core::mem::replace(&mut rec.value, String::from(repair_value));
            rec.rejected_trap = Some(old_val);
            rec.surprise = clamp_unit(new_surprise);
            rec.version = rec.version.saturating_add(1);
            rec.block_idx
        };
        self.rebuild_block(block_idx, DEFAULT_CLEANUP_ITERS);
        true
    }

    /// Record a verified pass for `cue`, decay `surprise` by [`DEFAULT_SURPRISE_DECAY`],
    /// and graduate non-archived entries to [`EngramLifecycle::Crystallized`] when
    /// `pass_streak >= required_streak && surprise <= max_surprise_to_graduate`.
    pub fn record_verified_pass(
        &mut self,
        cue: &str,
        max_surprise_to_graduate: f32,
        required_streak: u32,
    ) -> Option<EngramLifecycle> {
        let &idx = self.by_cue.get(cue)?;
        let rec = &mut self.entries[idx];
        rec.pass_streak = rec.pass_streak.saturating_add(1);
        rec.surprise = clamp_unit(rec.surprise * DEFAULT_SURPRISE_DECAY);

        let max_surprise = clamp_unit(max_surprise_to_graduate);
        if rec.lifecycle != EngramLifecycle::Archived
            && rec.pass_streak >= required_streak
            && rec.surprise <= max_surprise
        {
            rec.lifecycle = EngramLifecycle::Crystallized;
        }
        rec.version = rec.version.saturating_add(1);
        Some(rec.lifecycle)
    }

    /// Update the lifecycle state for `cue`, rebuilding its block when archiving or
    /// unarchiving so archived facts no longer occupy holographic capacity.
    pub fn set_lifecycle(&mut self, cue: &str, lifecycle: EngramLifecycle) -> bool {
        let Some(&idx) = self.by_cue.get(cue) else {
            return false;
        };
        let (prev, block_idx) = {
            let rec = &mut self.entries[idx];
            let prev = rec.lifecycle;
            rec.lifecycle = lifecycle;
            rec.version = rec.version.saturating_add(1);
            (prev, rec.block_idx)
        };
        if (prev == EngramLifecycle::Archived) != (lifecycle == EngramLifecycle::Archived) {
            self.rebuild_block(block_idx, DEFAULT_CLEANUP_ITERS);
        }
        true
    }

    /// Query the cosine similarity score between `cue`'s unbound block vector and
    /// `candidate` via Parseval's identity on the cached block spectrum (zero inverse FFT).
    /// Works identically after [`Self::from_bytes`] without metadata.
    pub fn query_score(&self, cue: &str, candidate: &str) -> f32 {
        let block_idx = block_for_cue(cue);
        if self.block_scales[block_idx] <= 1.0e-12 {
            return 0.0;
        }
        let cue_spec = rfft_256_f32(&seed_block_vec(cue));
        let cand_spec = rfft_256_f32(&seed_block_vec(candidate));
        cosine_parseval_unit_f32(&self.block_ffts[block_idx], &cue_spec, &cand_spec)
    }

    /// Zero-FFT Parseval cosine query using precomputed `candidates` (zero BLAKE3 hashes
    /// when `cue` is also cached in `candidates`).
    pub fn query_score_cached(
        &self,
        cue: &str,
        candidate_idx: usize,
        candidates: &PrecomputedCandidates,
    ) -> Option<f32> {
        let cand_spec = candidates.candidate_spectrum(candidate_idx)?;
        let (block_idx, owned_spec);
        let cue_spec = if let Some((b, s)) = candidates.cue_cached(cue) {
            block_idx = b;
            s
        } else {
            block_idx = block_for_cue(cue);
            owned_spec = rfft_256_f32(&seed_block_vec(cue));
            &owned_spec
        };
        if self.block_scales[block_idx] <= 1.0e-12 {
            return Some(0.0);
        }
        Some(cosine_parseval_unit_f32(
            &self.block_ffts[block_idx],
            cue_spec,
            cand_spec,
        ))
    }

    /// Fastest zero-FFT, zero-BLAKE3, zero-lookup Parseval score for a pre-resolved
    /// `(block_idx, cue_spec, candidate_idx)` triple.
    #[inline]
    pub fn score_cached_pair(
        &self,
        block_idx: usize,
        cue_spec: &BlockSpectrum256,
        candidate_idx: usize,
        candidates: &PrecomputedCandidates,
    ) -> Option<f32> {
        let block_spec = self.block_ffts.get(block_idx)?;
        let cand_spec = candidates.candidate_spectrum(candidate_idx)?;
        if self.block_scales[block_idx] <= 1.0e-12 {
            return Some(0.0);
        }
        Some(cosine_parseval_unit_f32(block_spec, cue_spec, cand_spec))
    }

    /// Recall the highest-scoring candidate for `cue`, unbinding `cue`'s cached block
    /// spectrum with a single 128-pt complex FFT and scoring all candidates in one pass.
    /// Returns `None` if `candidates` is empty or the target block has zero energy.
    pub fn recall<'a>(&self, cue: &str, candidates: &[&'a str]) -> Option<(&'a str, f32)> {
        if candidates.is_empty() {
            return None;
        }
        let block_idx = block_for_cue(cue);
        if self.block_scales[block_idx] <= 1.0e-12 {
            return None;
        }
        let cue_spec = rfft_256_f32(&seed_block_vec(cue));
        let unbound = unbind_block_f32(&self.block_ffts[block_idx], &cue_spec);
        let inv_unbound_norm = inv_norm_f32_256(&unbound)?;

        let mut best: Option<(&'a str, f32)> = None;
        for &cand in candidates {
            let cand_vec = seed_block_vec(cand);
            // Every BLAKE3 bipolar seed vector has exact unit L2 norm (1.0).
            let score = dot_f32_256(&unbound, &cand_vec) * inv_unbound_norm;
            if score.is_finite() && best.is_none_or(|(_, s)| score > s) {
                best = Some((cand, score));
            }
        }
        best
    }

    /// Cached recall executing zero redundant BLAKE3 hashes and one half-size FFT
    /// (`unbind_block_f32`) when `cue` is cached in `candidates`.
    pub fn recall_cached<'a>(
        &self,
        cue: &str,
        candidates: &'a PrecomputedCandidates,
    ) -> Option<(&'a str, f32)> {
        if candidates.is_empty() {
            return None;
        }
        let (block_idx, owned_spec);
        let cue_spec = if let Some((b, s)) = candidates.cue_cached(cue) {
            block_idx = b;
            s
        } else {
            block_idx = block_for_cue(cue);
            owned_spec = rfft_256_f32(&seed_block_vec(cue));
            &owned_spec
        };
        self.recall_cached_with_spectrum(block_idx, cue_spec, candidates)
    }

    /// Single-FFT cached recall for callers holding a precomputed `(block_idx, cue_spec)`.
    pub fn recall_cached_with_spectrum<'a>(
        &self,
        block_idx: usize,
        cue_spec: &BlockSpectrum256,
        candidates: &'a PrecomputedCandidates,
    ) -> Option<(&'a str, f32)> {
        if candidates.is_empty() || block_idx >= NUM_BLOCKS {
            return None;
        }
        if self.block_scales[block_idx] <= 1.0e-12 {
            return None;
        }
        let unbound = unbind_block_f32(&self.block_ffts[block_idx], cue_spec);
        let inv_unbound_norm = inv_norm_f32_256(&unbound)?;

        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, cand_vec) in candidates.vecs.iter().enumerate() {
            let score = dot_f32_256(&unbound, cand_vec) * inv_unbound_norm;
            if score.is_finite() && score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_score
            .is_finite()
            .then(|| (candidates.labels[best_idx].as_str(), best_score))
    }

    /// Serialize the exact `4,096 × f32` holographic payload into `16,384` little-endian bytes.
    pub fn to_bytes(&self) -> [u8; ENGRAM_PAYLOAD_BYTES] {
        let mut out = [0u8; ENGRAM_PAYLOAD_BYTES];
        for (i, &val) in self.blocks.iter().enumerate() {
            let off = i * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Reconstruct a bank bit-for-bit from an exact `16,384`-byte little-endian payload.
    /// Metadata starts empty; [`Self::query_score`], [`Self::recall`], and cached queries
    /// operate directly on the restored holographic weights and recomputed block spectra.
    ///
    /// Corrupted blocks containing non-finite values (`NaN`/`±Inf`) or sub-threshold energy
    /// (`norm_sq <= 1e-12`) are zeroed cleanly so `blocks`, `block_scales`, and `block_ffts`
    /// remain consistent. Extreme finite blocks whose magnitude could overflow `f32` squared
    /// sums during FFT/Parseval scoring (`max |v| > 1e15`) are normalized to unit L2 norm.
    pub fn from_bytes(bytes: &[u8; ENGRAM_PAYLOAD_BYTES]) -> Self {
        /// Safe per-element magnitude threshold ensuring `(BLOCK_DIM * max_abs)^2 << f32::MAX`
        /// (`(256 * 1e15)^2 = 6.55e34 < 3.40e38`) so FFT/Parseval `f32` `norm_sum` cannot overflow.
        const F32_SAFE_MAX_ABS: f64 = 1.0e15;

        let mut blocks = boxed_zeroed_blocks();
        for (i, dst) in blocks.iter_mut().enumerate() {
            let off = i * 4;
            *dst = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
        }

        let mut block_ffts = boxed_zeroed_spectra();
        let mut block_scales = [0.0_f64; NUM_BLOCKS];
        for b in 0..NUM_BLOCKS {
            let base = b * BLOCK_DIM;
            let mut norm_sq = 0.0_f64;
            let mut max_abs = 0.0_f64;
            let mut all_finite = true;
            let mut block = [0.0_f32; BLOCK_DIM];
            block.copy_from_slice(&blocks[base..base + BLOCK_DIM]);
            for &v in &block {
                if !v.is_finite() {
                    all_finite = false;
                    break;
                }
                let vf = v as f64;
                let a = if vf < 0.0 { -vf } else { vf };
                if a > max_abs {
                    max_abs = a;
                }
                norm_sq += vf * vf;
            }
            if !all_finite || norm_sq <= 1.0e-12 || !norm_sq.is_finite() {
                blocks[base..base + BLOCK_DIM].fill(0.0);
                continue;
            }
            if max_abs > F32_SAFE_MAX_ABS {
                let norm = sqrt_f64(norm_sq);
                let inv = 1.0 / norm;
                for d in 0..BLOCK_DIM {
                    block[d] = ((block[d] as f64) * inv) as f32;
                }
                blocks[base..base + BLOCK_DIM].copy_from_slice(&block);
                block_scales[b] = 1.0;
                block_ffts[b] = rfft_256_f32(&block);
            } else {
                block_scales[b] = sqrt_f64(norm_sq);
                block_ffts[b] = rfft_256_f32(&block);
            }
        }

        Self {
            blocks,
            block_ffts,
            block_scales,
            entries: Vec::new(),
            by_cue: BTreeMap::new(),
        }
    }

    fn rebuild_block(&mut self, block_idx: usize, cleanup_iters: usize) {
        let mut items: Vec<BlockItem> = Vec::new();
        for entry in &self.entries {
            if entry.block_idx != block_idx || entry.lifecycle == EngramLifecycle::Archived {
                continue;
            }
            let cue_vec = seed_block_vec(&entry.cue);
            let cue_spec = rfft_256_f32(&cue_vec);
            let val_vec = seed_block_vec(&entry.value);
            let pos = normalize_f32_to_f64(&bind_spectra_f32(&cue_spec, &rfft_256_f32(&val_vec)));
            let neg = entry.rejected_trap.as_deref().map(|trap| {
                let trap_vec = seed_block_vec(trap);
                (
                    trap == entry.value.as_str(),
                    normalize_f32_to_f64(&bind_spectra_f32(&cue_spec, &rfft_256_f32(&trap_vec))),
                )
            });
            items.push(BlockItem {
                pos,
                neg,
                alpha: sanitize_nonneg(entry.contrastive_alpha) as f64,
                weight: entry_weight(entry),
            });
        }

        if items.is_empty() {
            let base = block_idx * BLOCK_DIM;
            self.blocks[base..base + BLOCK_DIM].fill(0.0);
            self.block_ffts[block_idx] = BlockSpectrum256::ZERO;
            self.block_scales[block_idx] = 0.0;
            return;
        }

        let mut acc = [0.0_f64; BLOCK_DIM];

        // Phase 1: Incremental orthogonalized residual accumulation.
        for item in &items {
            let mut delta = [0.0_f64; BLOCK_DIM];
            for d in 0..BLOCK_DIM {
                delta[d] = item.weight * item.pos[d];
                if let Some((_, ref neg_vec)) = item.neg {
                    delta[d] -= item.alpha * item.weight * neg_vec[d];
                }
            }
            let acc_norm_sq = dot_f64(&acc, &acc);
            if acc_norm_sq > 1.0e-12 {
                let proj = dot_f64(&delta, &acc) / acc_norm_sq;
                for d in 0..BLOCK_DIM {
                    delta[d] -= proj * acc[d];
                }
            }
            for d in 0..BLOCK_DIM {
                acc[d] += delta[d];
            }
        }

        // Phase 2: Iterative orthogonal projection cleanup.
        let step = 0.5_f64;
        for _ in 0..cleanup_iters {
            for item in &items {
                match item.neg {
                    Some((false, ref neg_vec)) => {
                        let cur_pos = dot_f64(&acc, &item.pos);
                        let err_pos = item.weight - cur_pos;
                        for d in 0..BLOCK_DIM {
                            acc[d] += step * err_pos * item.pos[d];
                        }

                        let cur_neg = dot_f64(&acc, neg_vec);
                        let err_neg = (-item.alpha * item.weight) - cur_neg;
                        for d in 0..BLOCK_DIM {
                            acc[d] += step * err_neg * neg_vec[d];
                        }
                    }
                    Some((true, _)) => {
                        let target = item.weight * (1.0 - item.alpha);
                        let cur_pos = dot_f64(&acc, &item.pos);
                        let err_pos = target - cur_pos;
                        for d in 0..BLOCK_DIM {
                            acc[d] += step * err_pos * item.pos[d];
                        }
                    }
                    None => {
                        let cur_pos = dot_f64(&acc, &item.pos);
                        let err_pos = item.weight - cur_pos;
                        for d in 0..BLOCK_DIM {
                            acc[d] += step * err_pos * item.pos[d];
                        }
                    }
                }
            }
        }

        self.store_normalized_block(block_idx, &acc);
    }

    fn store_normalized_block(&mut self, block_idx: usize, acc: &[f64; BLOCK_DIM]) {
        let base = block_idx * BLOCK_DIM;
        let norm_sq = dot_f64(acc, acc);
        if norm_sq > 1.0e-12 && norm_sq.is_finite() {
            let norm = sqrt_f64(norm_sq);
            let inv = 1.0 / norm;
            let mut block = [0.0_f32; BLOCK_DIM];
            for d in 0..BLOCK_DIM {
                block[d] = (acc[d] * inv) as f32;
            }
            self.blocks[base..base + BLOCK_DIM].copy_from_slice(&block);
            self.block_ffts[block_idx] = rfft_256_f32(&block);
            self.block_scales[block_idx] = norm;
        } else {
            self.blocks[base..base + BLOCK_DIM].fill(0.0);
            self.block_ffts[block_idx] = BlockSpectrum256::ZERO;
            self.block_scales[block_idx] = 0.0;
        }
    }
}

struct BlockItem {
    pos: [f64; BLOCK_DIM],
    neg: Option<(bool, [f64; BLOCK_DIM])>,
    alpha: f64,
    weight: f64,
}

#[inline]
fn entry_weight(entry: &EngramEntry) -> f64 {
    1.0_f64 + 0.5_f64 * (clamp_unit(entry.surprise) as f64)
}

#[inline]
fn clamp_unit(val: f32) -> f32 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(val: f32) -> f32 {
    if val.is_finite() {
        val.max(0.0)
    } else {
        0.0
    }
}

fn boxed_zeroed_blocks() -> Box<[f32; ENGRAM_DIM]> {
    vec![0.0_f32; ENGRAM_DIM]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

fn boxed_zeroed_spectra() -> Box<[BlockSpectrum256; NUM_BLOCKS]> {
    vec![BlockSpectrum256::ZERO; NUM_BLOCKS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[inline]
fn dot_f64(a: &[f64; BLOCK_DIM], b: &[f64; BLOCK_DIM]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..BLOCK_DIM {
        sum += a[i] * b[i];
    }
    sum
}

#[inline(always)]
fn dot_f32_256(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> f32 {
    let mut s = [0.0_f32; 8];
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for j in 0..8 {
            s[j] += ca[j] * cb[j];
        }
    }
    s.iter().copied().sum()
}

#[inline]
fn inv_norm_f32_256(a: &[f32; BLOCK_DIM]) -> Option<f32> {
    let norm_sq = dot_f32_256(a, a);
    if norm_sq <= 1.0e-12 || !norm_sq.is_finite() {
        None
    } else {
        Some(1.0 / sqrt_f32(norm_sq))
    }
}

/// Cosine similarity between `block ★ cue` and a unit-norm candidate directly in the
/// packed 128-bin real FFT domain via Parseval's identity (zero inverse FFT).
#[inline]
fn cosine_parseval_unit_f32(
    block: &BlockSpectrum256,
    cue: &BlockSpectrum256,
    cand: &BlockSpectrum256,
) -> f32 {
    let u0 = block.re[0] * cue.re[0];
    let uh = block.im[0] * cue.im[0];
    let mut dot_sum = u0 * cand.re[0] + uh * cand.im[0];
    let mut norm_sum = u0 * u0 + uh * uh;
    let mut k_dot0 = 0.0_f32;
    let mut k_dot1 = 0.0_f32;
    let mut k_norm0 = 0.0_f32;
    let mut k_norm1 = 0.0_f32;
    let mut k = 1usize;
    while k + 1 < RFFT_HALF_DIM {
        let br0 = block.re[k];
        let bi0 = block.im[k];
        let cr0 = cue.re[k];
        let ci0 = cue.im[k];
        let rr0 = br0 * cr0 + bi0 * ci0;
        let ri0 = bi0 * cr0 - br0 * ci0;
        k_dot0 += rr0 * cand.re[k] + ri0 * cand.im[k];
        k_norm0 += rr0 * rr0 + ri0 * ri0;

        let br1 = block.re[k + 1];
        let bi1 = block.im[k + 1];
        let cr1 = cue.re[k + 1];
        let ci1 = cue.im[k + 1];
        let rr1 = br1 * cr1 + bi1 * ci1;
        let ri1 = bi1 * cr1 - br1 * ci1;
        k_dot1 += rr1 * cand.re[k + 1] + ri1 * cand.im[k + 1];
        k_norm1 += rr1 * rr1 + ri1 * ri1;
        k += 2;
    }
    if k < RFFT_HALF_DIM {
        let br = block.re[k];
        let bi = block.im[k];
        let cr = cue.re[k];
        let ci = cue.im[k];
        let rr = br * cr + bi * ci;
        let ri = bi * cr - br * ci;
        k_dot0 += rr * cand.re[k] + ri * cand.im[k];
        k_norm0 += rr * rr + ri * ri;
    }
    dot_sum += 2.0 * (k_dot0 + k_dot1);
    norm_sum += 2.0 * (k_norm0 + k_norm1);
    if norm_sum <= 1.0e-10 || !norm_sum.is_finite() {
        0.0
    } else {
        dot_sum * (INV_SQRT_BLOCK_DIM_F32 / sqrt_f32(norm_sum))
    }
}

fn normalize_f32_to_f64(raw: &[f32; BLOCK_DIM]) -> [f64; BLOCK_DIM] {
    let mut norm_sq = 0.0_f64;
    for &x in raw {
        let xf = x as f64;
        norm_sq += xf * xf;
    }
    let mut out = [0.0_f64; BLOCK_DIM];
    if norm_sq > 1.0e-12 && norm_sq.is_finite() {
        let inv = 1.0 / sqrt_f64(norm_sq);
        for (dst, &src) in out.iter_mut().zip(raw.iter()) {
            *dst = (src as f64) * inv;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

/// Pure-Rust `#![no_std]` IEEE-754 `f32` square root.
#[inline]
fn sqrt_f32(mut x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut scale = 1.0_f32;
    if x < 1.175_494_4e-38_f32 {
        x *= 16_777_216.0;
        scale = 1.0 / 4_096.0;
    }
    let mut g = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g * scale
}

/// Pure-Rust `#![no_std]` IEEE-754 `f64` square root (handles subnormals via scaling).
#[inline]
fn sqrt_f64(mut x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut scale = 1.0_f64;
    if x < 1.0e-300 {
        const TWO_POW_54: f64 = 1.801_439_850_948_198_4e16;
        x *= TWO_POW_54 * TWO_POW_54;
        scale = 1.0 / TWO_POW_54;
    }
    let mut g = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..6 {
        g = 0.5 * (g + x / g);
    }
    g * scale
}
