// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` Soma agent dispatch gate, `Fast-TurboQuant` KV budget
//! calculator, and advisory `DvfsPhase` emitter.
//!
//! Zero external dependencies: mirrors the integer constants and enums from
//! `crates/sex-soma-abi` (`VERIFY_*`, `JepaDomain`, `BurstClass`, `DvfsPhase`)
//! and the exact byte layout of `crates/soma-kernels/src/turbo_kv.rs`
//! (`Fast-TurboQuant`) so `sex-agent` never links `servers/soma` or `kernel/`.

/// Deterministic blind-spot verifier bitmask mirrors matching `sex-soma-abi` verbatim.
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;
/// Bitmask covering all defined `sex-soma-abi::VERIFY_*` verifier flags (`0x3F`).
pub const VERIFY_ALL_KNOWN: u16 = VERIFY_COMPILER_OR_KANI
    | VERIFY_AUDIO_ECHOGRAM
    | VERIFY_AUDIO_PHASE_PLV
    | VERIFY_RAY_ENERGY_CONSERVED
    | VERIFY_SCHED_DEADLINE
    | VERIFY_PKU_BOUNDS;

/// Exact header size in bytes of a serialized `Fast-TurboQuant` vector
/// (`k_scale: f32` + `r_scale: f32`).
pub const TURBO_KV_HEADER_BYTES: u64 = 8;

/// Byte constants for binary storage budgets.
pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;

/// Default high-surprise threshold in Q16.16 fixed point (`0.50`).
pub const DEFAULT_HIGH_SURPRISE_Q16: u32 = 32_768;

/// Default consecutive local failures before automatic escalation to a provider.
pub const DEFAULT_MAX_CONSECUTIVE_LOCAL_FAILURES: u32 = 3;

/// Default GPU thermal ceiling (°C) at or above which local runs escalate.
pub const DEFAULT_MAX_DEVICE_TEMP_C: u8 = 85;

/// Default UTF-8 bytes per token heuristic for `body_bytes` sizing.
pub const DEFAULT_BYTES_PER_INPUT_TOKEN: u64 = 4;

/// Default prompt tokens reserved per attached craft header.
pub const DEFAULT_TOKENS_PER_CRAFT: u64 = 64;

/// Tokens per MoBA cold/hot chunk (`WB-M1` rolling final-layer memory).
pub const MOBA_CHUNK_TOKENS: u64 = 64;

/// Default materialized hot chunks (`4 × 64 = 256` tokens) of per-layer `TQ3` `(K, V)`.
pub const DEFAULT_HOT_CHUNKS: u64 = 4;

/// Gate 2 crossover threshold (`16K` tokens): never use rolling `M_t` re-projection
/// below this context length when per-layer `Fast-TurboQuant` fits memory.
pub const MIN_RECOMMENDED_ROLLING_CTX: u64 = 16_384;

/// Default GQA head geometry used by [`recommend_kv_strategy`] (matches `Qwen3-0.6B` & `32B-GQA8`).
pub const DEFAULT_MEMOR_HEAD_DIM: u64 = 128;
pub const DEFAULT_MEMOR_MAX_KV_HEADS: u64 = 8;

/// KV-cache memory strategy encoding the `WB-M1` Gate 2 crossover physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMemoryStrategy {
    /// Per-layer `Fast-TurboQuant` KV cache (optimal below `16K` or whenever `TQ3` fits budget).
    PerLayerTurboKv,
    /// Rolling `1×` final-layer `M_t` (`TurboQuant`) + `k=4×64` hot per-layer `TQ3` MoBA cache
    /// (unlocks `1M+` tokens inside 8 GiB RTX 3070 VRAM when per-layer `TQ3` exceeds budget).
    RollingMemorMoba,
}

/// Exact overflow-checked byte footprint for rolling final-layer `M_t` (`format`) +
/// `min(hot_chunks * 64, seq_len)` hot per-layer `TQ3` `(K, V)` tokens.
pub const fn estimate_rolling_memor_bytes(
    seq_len: u64,
    layers: u64,
    d_model: u64,
    n_kv_heads: u64,
    head_dim: u64,
    hot_chunks: u64,
    mt_format: KvFormat,
) -> Result<u64, KvBudgetError> {
    if layers == 0 || d_model == 0 || n_kv_heads == 0 || !is_valid_turbo_dim(head_dim) {
        return Err(KvBudgetError::InvalidGeometry);
    }
    if d_model % head_dim != 0 {
        return Err(KvBudgetError::InvalidGeometry);
    }
    let tiles = d_model / head_dim;
    let Some(mt_vec_bytes) = mt_format.bytes_per_vec(head_dim) else {
        return Err(KvBudgetError::InvalidGeometry);
    };
    let Some(mt_bytes_per_tok) = tiles.checked_mul(mt_vec_bytes) else {
        return Err(KvBudgetError::Overflow);
    };
    let Some(memor_mt_bytes) = seq_len.checked_mul(mt_bytes_per_tok) else {
        return Err(KvBudgetError::Overflow);
    };
    let Some(hot_cap) = hot_chunks.checked_mul(MOBA_CHUNK_TOKENS) else {
        return Err(KvBudgetError::Overflow);
    };
    let hot_tokens = if seq_len < hot_cap { seq_len } else { hot_cap };
    let geom = KvGeometry::new(layers, n_kv_heads, head_dim);
    let hot_bytes = match geom.estimate_kv_bytes(hot_tokens, KvFormat::Bits3Qjl1) {
        Ok(b) => b,
        Err(e) => return Err(e),
    };
    match memor_mt_bytes.checked_add(hot_bytes) {
        Some(total) => Ok(total),
        None => Err(KvBudgetError::Overflow),
    }
}

/// Maximum whole context tokens fitting inside `vram_bytes` under rolling `M_t` + MoBA hot `TQ3`.
///
/// Exact inverse of [`estimate_rolling_memor_bytes`]: for `max_tok >= hot_chunks * 64`,
/// `estimate_rolling_memor_bytes(max_tok) <= vram_bytes < estimate_rolling_memor_bytes(max_tok + 1)`.
pub const fn estimate_rolling_memor_tokens(
    layers: u64,
    d_model: u64,
    n_kv_heads: u64,
    head_dim: u64,
    hot_chunks: u64,
    mt_format: KvFormat,
    vram_bytes: u64,
) -> Result<u64, KvBudgetError> {
    if layers == 0 || d_model == 0 || n_kv_heads == 0 || !is_valid_turbo_dim(head_dim) {
        return Err(KvBudgetError::InvalidGeometry);
    }
    if d_model % head_dim != 0 {
        return Err(KvBudgetError::InvalidGeometry);
    }
    let tiles = d_model / head_dim;
    let Some(mt_vec_bytes) = mt_format.bytes_per_vec(head_dim) else {
        return Err(KvBudgetError::InvalidGeometry);
    };
    let Some(mt_bytes_per_tok) = tiles.checked_mul(mt_vec_bytes) else {
        return Err(KvBudgetError::Overflow);
    };
    let Some(hot_cap) = hot_chunks.checked_mul(MOBA_CHUNK_TOKENS) else {
        return Err(KvBudgetError::Overflow);
    };
    let geom = KvGeometry::new(layers, n_kv_heads, head_dim);
    let per_tok_hot = match geom.bytes_per_token(KvFormat::Bits3Qjl1) {
        Ok(b) => b,
        Err(e) => return Err(e),
    };
    let Some(hot_cap_bytes) = hot_cap.checked_mul(per_tok_hot) else {
        return Err(KvBudgetError::Overflow);
    };
    match vram_bytes.checked_sub(hot_cap_bytes) {
        Some(rem) => {
            let max_tokens = rem / mt_bytes_per_tok;
            if max_tokens >= hot_cap {
                Ok(max_tokens)
            } else {
                // Below `hot_cap`, every token occupies both `M_t` and one hot slot.
                let Some(both) = mt_bytes_per_tok.checked_add(per_tok_hot) else {
                    return Err(KvBudgetError::Overflow);
                };
                Ok(vram_bytes / both)
            }
        }
        None => {
            let Some(both) = mt_bytes_per_tok.checked_add(per_tok_hot) else {
                return Err(KvBudgetError::Overflow);
            };
            Ok(vram_bytes / both)
        }
    }
}

/// Recommend [`KvMemoryStrategy`] from the `WB-M1` Gate 2 crossover physics:
/// - `seq_len < 16K` -> [`KvMemoryStrategy::PerLayerTurboKv`] (never pay miss re-projection tax).
/// - `layers == 0 || d_model == 0` (or [`KvBudgetError::InvalidGeometry`]) -> conservative
///   fallback [`KvMemoryStrategy::PerLayerTurboKv`] (never enables rolling re-projection
///   without valid model geometry).
/// - `seq_len >= 16K` and per-layer `TQ3` fits `vram_bytes` -> [`KvMemoryStrategy::PerLayerTurboKv`].
/// - `seq_len >= 16K` and per-layer `TQ3` exceeds `vram_bytes` (or overflows) ->
///   [`KvMemoryStrategy::RollingMemorMoba`].
pub const fn recommend_kv_strategy(
    seq_len: u64,
    layers: u64,
    d_model: u64,
    vram_bytes: u64,
) -> KvMemoryStrategy {
    if seq_len < MIN_RECOMMENDED_ROLLING_CTX {
        return KvMemoryStrategy::PerLayerTurboKv;
    }
    if layers == 0 || d_model == 0 {
        return KvMemoryStrategy::PerLayerTurboKv;
    }
    let raw_heads = d_model / DEFAULT_MEMOR_HEAD_DIM;
    let kv_heads = if raw_heads == 0 {
        1
    } else if raw_heads > DEFAULT_MEMOR_MAX_KV_HEADS {
        DEFAULT_MEMOR_MAX_KV_HEADS
    } else {
        raw_heads
    };
    let geom = KvGeometry::new(layers, kv_heads, DEFAULT_MEMOR_HEAD_DIM);
    match geom.estimate_kv_bytes(seq_len, KvFormat::Bits3Qjl1) {
        Ok(tq3_bytes) if tq3_bytes <= vram_bytes => KvMemoryStrategy::PerLayerTurboKv,
        Ok(_) | Err(KvBudgetError::Overflow) => KvMemoryStrategy::RollingMemorMoba,
        Err(KvBudgetError::InvalidGeometry) => KvMemoryStrategy::PerLayerTurboKv,
    }
}

/// Domain identifier mirror matching `sex-soma-abi::JepaDomain` verbatim.
///
/// `VoiceUrsula (4)` is strictly isolated from `AudioPms (3)` — data-only boundary.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JepaDomain {
    Unknown = 0,
    OsKernel = 1,
    CodeAst = 2,
    AudioPms = 3,
    VoiceUrsula = 4,
    FaceGenny = 5,
    RayHouse = 6,
    ThermalDvfs = 7,
}

impl JepaDomain {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::OsKernel),
            2 => Some(Self::CodeAst),
            3 => Some(Self::AudioPms),
            4 => Some(Self::VoiceUrsula),
            5 => Some(Self::FaceGenny),
            6 => Some(Self::RayHouse),
            7 => Some(Self::ThermalDvfs),
            _ => None,
        }
    }
}

/// Task burst class hint mirror matching `sex-soma-abi::BurstClass` verbatim.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstClass {
    Unknown = 0,
    Interactive = 1,
    SteadyStream = 2,
    BatchCompute = 3,
    RealTimeMedia = 4,
}

impl BurstClass {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Interactive),
            2 => Some(Self::SteadyStream),
            3 => Some(Self::BatchCompute),
            4 => Some(Self::RealTimeMedia),
            _ => None,
        }
    }
}

/// Power/DVFS phase hint mirror matching `sex-soma-abi::DvfsPhase` verbatim.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DvfsPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}

impl DvfsPhase {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::Decode),
            2 => Some(Self::Prefill),
            3 => Some(Self::Burst),
            _ => None,
        }
    }
}

/// Returns `true` for supported `Fast-TurboQuant` head dimensions (`32 | 64 | 128 | 256`).
#[inline]
pub const fn is_valid_turbo_dim(dim: u64) -> bool {
    matches!(dim, 32 | 64 | 128 | 256)
}

/// KV-cache vector storage format matching `FP16` and `Fast-TurboQuant` modes.
///
/// At `head_dim = 128`:
/// - `Fp16`: `256 B/vec` (`1.00x`)
/// - `Bits4Qjl1`: `8 + 64 + 16 = 88 B/vec` (`2.91x` vs FP16)
/// - `Bits3Qjl1`: `8 + 48 + 16 = 72 B/vec` (`3.56x` vs FP16)
/// - `Bits2Qjl1`: `8 + 32 + 16 = 56 B/vec` (`4.57x` vs FP16)
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    Fp16 = 0,
    Bits2Qjl1 = 2,
    Bits3Qjl1 = 3,
    Bits4Qjl1 = 4,
}

impl KvFormat {
    /// Exact serialized bytes per KV vector for `head_dim`.
    ///
    /// Returns `None` on invalid head dimensions or `u64` overflow.
    #[inline]
    pub const fn bytes_per_vec(self, head_dim: u64) -> Option<u64> {
        match self {
            Self::Fp16 => {
                if head_dim == 0 {
                    return None;
                }
                head_dim.checked_mul(2)
            }
            Self::Bits2Qjl1 | Self::Bits3Qjl1 | Self::Bits4Qjl1 => {
                if !is_valid_turbo_dim(head_dim) {
                    return None;
                }
                let mse_bits = self as u64;
                let mse_bytes = match head_dim.checked_mul(mse_bits) {
                    Some(bits) => bits / 8,
                    None => return None,
                };
                let qjl_bytes = head_dim / 8;
                match TURBO_KV_HEADER_BYTES.checked_add(mse_bytes) {
                    Some(sum) => sum.checked_add(qjl_bytes),
                    None => None,
                }
            }
        }
    }

    /// Integer compression ratio relative to `FP16` scaled by `100` (rounded half-up).
    ///
    /// For `head_dim = 128`: `Fp16 = 100`, `Bits4Qjl1 = 291`, `Bits3Qjl1 = 356`, `Bits2Qjl1 = 457`.
    #[inline]
    pub const fn compression_ratio_x100(self, head_dim: u64) -> Option<u32> {
        let Some(fp16) = Self::Fp16.bytes_per_vec(head_dim) else {
            return None;
        };
        let Some(comp) = self.bytes_per_vec(head_dim) else {
            return None;
        };
        if comp == 0 {
            return None;
        }
        let Some(scaled) = fp16.checked_mul(100) else {
            return None;
        };
        let Some(rounded) = scaled.checked_add(comp / 2) else {
            return None;
        };
        let ratio = rounded / comp;
        if ratio > u32::MAX as u64 {
            None
        } else {
            Some(ratio as u32)
        }
    }

    /// Stable wire/log identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Bits2Qjl1 => "turbo-2b-qjl1",
            Self::Bits3Qjl1 => "turbo-3b-qjl1",
            Self::Bits4Qjl1 => "turbo-4b-qjl1",
        }
    }
}

/// Errors produced by overflow-checked KV-cache sizing calculations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvBudgetError {
    /// Zero layers, zero KV heads, zero vectors/token, or unsupported head dimension.
    InvalidGeometry,
    /// Arithmetic exceeded `u64::MAX`.
    Overflow,
}

/// Model KV-cache geometry used for exact per-token byte accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    pub num_layers: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    /// Typically `2` (one K vector + one V vector per head per layer per token).
    pub vectors_per_token: u64,
}

impl KvGeometry {
    #[inline]
    pub const fn new(num_layers: u64, num_kv_heads: u64, head_dim: u64) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            vectors_per_token: 2,
        }
    }

    /// Exact KV-cache bytes consumed per token under `format`.
    pub const fn bytes_per_token(&self, format: KvFormat) -> Result<u64, KvBudgetError> {
        if self.num_layers == 0 || self.num_kv_heads == 0 || self.vectors_per_token == 0 {
            return Err(KvBudgetError::InvalidGeometry);
        }
        let Some(vec_bytes) = format.bytes_per_vec(self.head_dim) else {
            return Err(KvBudgetError::InvalidGeometry);
        };
        let Some(per_layer) = self.num_kv_heads.checked_mul(self.vectors_per_token) else {
            return Err(KvBudgetError::Overflow);
        };
        let Some(total_vecs) = self.num_layers.checked_mul(per_layer) else {
            return Err(KvBudgetError::Overflow);
        };
        match total_vecs.checked_mul(vec_bytes) {
            Some(bytes) => Ok(bytes),
            None => Err(KvBudgetError::Overflow),
        }
    }

    /// Exact KV-cache bytes required for `tokens` tokens under `format`.
    pub const fn estimate_kv_bytes(
        &self,
        tokens: u64,
        format: KvFormat,
    ) -> Result<u64, KvBudgetError> {
        let bpt = match self.bytes_per_token(format) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match tokens.checked_mul(bpt) {
            Some(bytes) => Ok(bytes),
            None => Err(KvBudgetError::Overflow),
        }
    }

    /// Maximum whole context tokens that fit inside `kv_budget_bytes` under `format`.
    pub const fn max_context_tokens(
        &self,
        kv_budget_bytes: u64,
        format: KvFormat,
    ) -> Result<u64, KvBudgetError> {
        match self.bytes_per_token(format) {
            Ok(bpt) => Ok(kv_budget_bytes / bpt),
            Err(e) => Err(e),
        }
    }
}

/// Device VRAM/unified-RAM envelope used to guard local agents against OOM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareBudget {
    pub total_bytes: u64,
    pub reserved_bytes: u64,
    pub model_weights_bytes: u64,
}

impl HardwareBudget {
    /// Preset for an 8 GiB RTX 3070 (`X17`) with 512 MiB driver/desktop headroom.
    #[inline]
    pub const fn rtx_3070_8gb(model_weights_bytes: u64) -> Self {
        Self {
            total_bytes: 8 * GIB,
            reserved_bytes: 512 * MIB,
            model_weights_bytes,
        }
    }

    /// Preset for a 16 GiB unified-memory laptop with 4 GiB OS/display headroom.
    #[inline]
    pub const fn unified_16gb_laptop(model_weights_bytes: u64) -> Self {
        Self {
            total_bytes: 16 * GIB,
            reserved_bytes: 4 * GIB,
            model_weights_bytes,
        }
    }

    /// Returns `true` when device memory after `reserved_bytes` can hold `model_weights_bytes`.
    #[inline]
    pub const fn fits_model_weights(&self) -> bool {
        self.total_bytes.saturating_sub(self.reserved_bytes) >= self.model_weights_bytes
    }

    /// Remaining bytes safely allocatable to KV cache (`saturating_sub`, never wraps).
    #[inline]
    pub const fn available_kv_bytes(&self) -> u64 {
        self.total_bytes
            .saturating_sub(self.reserved_bytes)
            .saturating_sub(self.model_weights_bytes)
    }
}

/// Execution tier selected by [`SomaAgentRouter::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteTier {
    /// Low surprise and no mandatory verifier: fast local Zebra spine.
    FastLocal,
    /// Code/repair, mandatory deterministic check, high surprise, or domain verifier:
    /// Zebra spine + mandatory verifier gate (`VERIFY_COMPILER_OR_KANI` for code,
    /// deterministic verify, `CodeAst`, high surprise, or undefined verifier bits;
    /// known domain-only bits within [`VERIFY_ALL_KNOWN`] are preserved verbatim).
    VerifiedLocal,
    /// Local KV budget exceeded (even with `Fast-TurboQuant`) or repeated local failures.
    EscalateProvider,
}

impl RouteTier {
    /// Steady-state advisory `DvfsPhase` hint matching `sex-soma-abi::DvfsPhase`:
    /// - `FastLocal` -> `Decode (1)`
    /// - `VerifiedLocal` -> `Burst (3)`
    /// - `EscalateProvider` -> `Idle (0)`
    #[inline]
    pub const fn dvfs_phase(self) -> DvfsPhase {
        match self {
            Self::FastLocal => DvfsPhase::Decode,
            Self::VerifiedLocal => DvfsPhase::Burst,
            Self::EscalateProvider => DvfsPhase::Idle,
        }
    }

    /// Advisory `DvfsPhase` hint for prompt prefill before decode/verification:
    /// local tiers report `Prefill (2)`, escalated runs keep local GPU `Idle (0)`.
    #[inline]
    pub const fn prefill_dvfs_phase(self) -> DvfsPhase {
        match self {
            Self::FastLocal | Self::VerifiedLocal => DvfsPhase::Prefill,
            Self::EscalateProvider => DvfsPhase::Idle,
        }
    }

    /// Advisory `BurstClass` hint matching `sex-soma-abi::BurstClass`.
    #[inline]
    pub const fn burst_class(self) -> BurstClass {
        match self {
            Self::FastLocal => BurstClass::Interactive,
            Self::VerifiedLocal => BurstClass::BatchCompute,
            Self::EscalateProvider => BurstClass::Unknown,
        }
    }
}

/// Why [`SomaAgentRouter::route`] selected a given [`RouteTier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteReason {
    LowSurpriseLocal,
    CodeRepair,
    DeterministicVerifyRequired,
    HighSurprise,
    DomainVerifierRequired,
    KvBudgetExceeded,
    KvBudgetOverflow,
    InvalidKvGeometry,
    ConsecutiveLocalFailures,
    DeviceUnhealthy,
    DeviceOverheated,
}

/// Result reported after an agent run completes or fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Run completed; resets `consecutive_local_failures` ONLY when `verified == true`.
    Complete,
    /// Run failed; increments `consecutive_local_failures` for local tiers.
    Failed,
}

/// Incoming agent dispatch request metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentRunSpec<'a> {
    pub crafts: &'a [&'a str],
    pub body_bytes: u64,
    pub is_code_repair: bool,
    pub requires_deterministic_verify: bool,
    pub domain: JepaDomain,
    /// `||P(z_{t-1}, du) - z_t||_2` in Q16.16 fixed point.
    pub surprise_q16: u32,
    pub expected_output_tokens: u64,
    /// Additional domain verifier flags (`sex-soma-abi::VERIFY_*`).
    pub extra_verifier_flags: u16,
}

impl<'a> AgentRunSpec<'a> {
    /// Constructs a run spec from the 4 core classification inputs.
    #[inline]
    pub const fn new(
        crafts: &'a [&'a str],
        body_bytes: u64,
        is_code_repair: bool,
        requires_deterministic_verify: bool,
    ) -> Self {
        Self {
            crafts,
            body_bytes,
            is_code_repair,
            requires_deterministic_verify,
            domain: if is_code_repair {
                JepaDomain::CodeAst
            } else {
                JepaDomain::Unknown
            },
            surprise_q16: 0,
            expected_output_tokens: 1_024,
            extra_verifier_flags: VERIFY_NONE,
        }
    }

    #[inline]
    pub const fn with_surprise_q16(mut self, surprise_q16: u32) -> Self {
        self.surprise_q16 = surprise_q16;
        self
    }

    #[inline]
    pub const fn with_domain(mut self, domain: JepaDomain) -> Self {
        self.domain = domain;
        self
    }

    #[inline]
    pub const fn with_expected_output_tokens(mut self, tokens: u64) -> Self {
        self.expected_output_tokens = tokens;
        self
    }

    #[inline]
    pub const fn with_verifier_flags(mut self, flags: u16) -> Self {
        self.extra_verifier_flags = flags;
        self
    }
}

/// Complete routing verdict emitted by [`SomaAgentRouter::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteDecision {
    pub tier: RouteTier,
    pub reason: RouteReason,
    pub verifier_flags: u16,
    pub dvfs_phase: DvfsPhase,
    pub burst_class: BurstClass,
    pub domain: JepaDomain,
    pub estimated_tokens: u64,
    pub selected_kv_format: Option<KvFormat>,
    pub kv_bytes_required: u64,
    pub kv_budget_bytes: u64,
}

impl RouteDecision {
    /// True when the run must pass a deterministic verifier gate before committing.
    #[inline]
    pub const fn requires_verifier(&self) -> bool {
        self.verifier_flags != VERIFY_NONE
    }
}

/// Static configuration for [`SomaAgentRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaRouterConfig {
    pub hardware: HardwareBudget,
    pub kv_geometry: KvGeometry,
    pub high_surprise_q16: u32,
    pub max_consecutive_local_failures: u32,
    pub bytes_per_input_token: u64,
    pub tokens_per_craft: u64,
    /// When `true`, allows `Bits2Qjl1` (`4.57x` vs FP16) before escalating;
    /// when `false`, stops at `Bits3Qjl1` (`3.56x` vs FP16).
    pub allow_2bit_fallback: bool,
}

impl SomaRouterConfig {
    #[inline]
    pub const fn new(hardware: HardwareBudget, kv_geometry: KvGeometry) -> Self {
        Self {
            hardware,
            kv_geometry,
            high_surprise_q16: DEFAULT_HIGH_SURPRISE_Q16,
            max_consecutive_local_failures: DEFAULT_MAX_CONSECUTIVE_LOCAL_FAILURES,
            bytes_per_input_token: DEFAULT_BYTES_PER_INPUT_TOKEN,
            tokens_per_craft: DEFAULT_TOKENS_PER_CRAFT,
            allow_2bit_fallback: true,
        }
    }
}

/// Pure `#![no_std]` Soma agent dispatch gate tracking local failure streaks
/// and enforcing `Fast-TurboQuant` KV VRAM budgets without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaAgentRouter {
    config: SomaRouterConfig,
    consecutive_local_failures: u32,
}

impl SomaAgentRouter {
    #[inline]
    pub const fn new(config: SomaRouterConfig) -> Self {
        Self {
            config,
            consecutive_local_failures: 0,
        }
    }

    #[inline]
    pub const fn config(&self) -> &SomaRouterConfig {
        &self.config
    }

    #[inline]
    pub const fn consecutive_local_failures(&self) -> u32 {
        self.consecutive_local_failures
    }

    #[inline]
    pub const fn is_failure_escalated(&self) -> bool {
        self.consecutive_local_failures >= self.config.max_consecutive_local_failures
    }

    /// Estimates total prompt + craft + expected output tokens with checked `u64` math.
    pub fn estimate_tokens(&self, spec: &AgentRunSpec<'_>) -> Result<u64, KvBudgetError> {
        let bpt = self.config.bytes_per_input_token;
        if bpt == 0 {
            return Err(KvBudgetError::InvalidGeometry);
        }
        // Divide first so `spec.body_bytes == u64::MAX` never overflows.
        let body_tokens = (spec.body_bytes / bpt)
            .checked_add(u64::from(spec.body_bytes % bpt != 0))
            .ok_or(KvBudgetError::Overflow)?;
        let craft_tokens = (spec.crafts.len() as u64)
            .checked_mul(self.config.tokens_per_craft)
            .ok_or(KvBudgetError::Overflow)?;
        body_tokens
            .checked_add(craft_tokens)
            .and_then(|sum| sum.checked_add(spec.expected_output_tokens))
            .ok_or(KvBudgetError::Overflow)
    }

    /// Classifies an incoming agent run into `FastLocal`, `VerifiedLocal`, or
    /// `EscalateProvider`, guaranteeing:
    /// - Code repair, mandatory deterministic verify, `CodeAst`, extra verifier bits
    ///   (including any undefined bits above [`VERIFY_ALL_KNOWN`]), and high surprise
    ///   NEVER take `FastLocal`.
    /// - Code repair, mandatory deterministic verify, `CodeAst`, high surprise, and
    ///   undefined verifier bits above [`VERIFY_ALL_KNOWN`] always carry
    ///   `VERIFY_COMPILER_OR_KANI`; known domain-only `extra_verifier_flags` within
    ///   [`VERIFY_ALL_KNOWN`] are preserved verbatim without forcing
    ///   `VERIFY_COMPILER_OR_KANI`.
    /// - Undefined verifier flag bits above [`VERIFY_ALL_KNOWN`] (`0x3F`) are masked out
    ///   of `RouteDecision::verifier_flags` (never propagated) and fail closed to
    ///   `VerifiedLocal` with `VERIFY_COMPILER_OR_KANI`.
    /// - Overflow or KV budget exhaustion always escalates cleanly instead of wrapping.
    /// - Repeated local failures auto-escalate until a verified `Outcome::Complete`.
    pub fn route(&self, spec: &AgentRunSpec<'_>) -> RouteDecision {
        self.route_with_kv_budget(
            spec,
            self.config.hardware.available_kv_bytes(),
            self.config.hardware.fits_model_weights(),
        )
    }

    /// Routes `spec` against a live device's exact free VRAM bytes, health, and temperature.
    ///
    /// - Unhealthy devices escalate immediately with [`RouteReason::DeviceUnhealthy`].
    /// - Devices at or above [`DEFAULT_MAX_DEVICE_TEMP_C`] (`85°C`) escalate immediately
    ///   with [`RouteReason::DeviceOverheated`].
    /// - Otherwise uses `available_vram_bytes` minus `config.hardware.model_weights_bytes`
    ///   (without double-subtracting `config.hardware.reserved_bytes`, which live device
    ///   budgets already exclude).
    pub fn route_with_device(
        &self,
        spec: &AgentRunSpec<'_>,
        available_vram_bytes: u64,
        healthy: bool,
        temperature_c: u8,
    ) -> RouteDecision {
        let weights = self.config.hardware.model_weights_bytes;
        let kv_budget_bytes = available_vram_bytes.saturating_sub(weights);
        let (_, _, verifier_flags) = self.classify_verification(spec);
        if !healthy {
            return self.make_decision(
                RouteTier::EscalateProvider,
                RouteReason::DeviceUnhealthy,
                verifier_flags,
                spec.domain,
                0,
                None,
                0,
                kv_budget_bytes,
            );
        }
        if temperature_c >= DEFAULT_MAX_DEVICE_TEMP_C {
            return self.make_decision(
                RouteTier::EscalateProvider,
                RouteReason::DeviceOverheated,
                verifier_flags,
                spec.domain,
                0,
                None,
                0,
                kv_budget_bytes,
            );
        }
        self.route_with_kv_budget(spec, kv_budget_bytes, available_vram_bytes >= weights)
    }

    fn route_with_kv_budget(
        &self,
        spec: &AgentRunSpec<'_>,
        kv_budget_bytes: u64,
        weights_fit: bool,
    ) -> RouteDecision {
        let (needs_verify, verify_reason, verifier_flags) = self.classify_verification(spec);

        let estimated_tokens = match self.estimate_tokens(spec) {
            Ok(t) => t,
            Err(KvBudgetError::InvalidGeometry) => {
                return self.make_decision(
                    RouteTier::EscalateProvider,
                    RouteReason::InvalidKvGeometry,
                    verifier_flags,
                    spec.domain,
                    0,
                    None,
                    0,
                    kv_budget_bytes,
                );
            }
            Err(KvBudgetError::Overflow) => {
                return self.make_decision(
                    RouteTier::EscalateProvider,
                    RouteReason::KvBudgetOverflow,
                    verifier_flags,
                    spec.domain,
                    0,
                    None,
                    0,
                    kv_budget_bytes,
                );
            }
        };

        if self.is_failure_escalated() {
            return self.make_decision(
                RouteTier::EscalateProvider,
                RouteReason::ConsecutiveLocalFailures,
                verifier_flags,
                spec.domain,
                estimated_tokens,
                None,
                0,
                kv_budget_bytes,
            );
        }

        let (selected_kv_format, kv_bytes_required) =
            match self.fit_kv_format(estimated_tokens, kv_budget_bytes) {
                Ok(pair) => pair,
                Err(KvFitFailure::BudgetExceeded { min_required_bytes }) => {
                    return self.make_decision(
                        RouteTier::EscalateProvider,
                        RouteReason::KvBudgetExceeded,
                        verifier_flags,
                        spec.domain,
                        estimated_tokens,
                        None,
                        min_required_bytes,
                        kv_budget_bytes,
                    );
                }
                Err(KvFitFailure::Overflow) => {
                    return self.make_decision(
                        RouteTier::EscalateProvider,
                        RouteReason::KvBudgetOverflow,
                        verifier_flags,
                        spec.domain,
                        estimated_tokens,
                        None,
                        0,
                        kv_budget_bytes,
                    );
                }
                Err(KvFitFailure::InvalidGeometry) => {
                    return self.make_decision(
                        RouteTier::EscalateProvider,
                        RouteReason::InvalidKvGeometry,
                        verifier_flags,
                        spec.domain,
                        estimated_tokens,
                        None,
                        0,
                        kv_budget_bytes,
                    );
                }
            };

        if !weights_fit {
            return self.make_decision(
                RouteTier::EscalateProvider,
                RouteReason::KvBudgetExceeded,
                verifier_flags,
                spec.domain,
                estimated_tokens,
                None,
                kv_bytes_required,
                kv_budget_bytes,
            );
        }

        if needs_verify {
            self.make_decision(
                RouteTier::VerifiedLocal,
                verify_reason,
                verifier_flags,
                spec.domain,
                estimated_tokens,
                Some(selected_kv_format),
                kv_bytes_required,
                kv_budget_bytes,
            )
        } else {
            self.make_decision(
                RouteTier::FastLocal,
                RouteReason::LowSurpriseLocal,
                VERIFY_NONE,
                spec.domain,
                estimated_tokens,
                Some(selected_kv_format),
                kv_bytes_required,
                kv_budget_bytes,
            )
        }
    }

    /// Records the result of a dispatched run.
    ///
    /// - A **verified** `Outcome::Complete` (`verified == true`) resets
    ///   `consecutive_local_failures` to `0`.
    /// - An unverified `Outcome::Complete` (`verified == false`) never resets the streak.
    /// - A local `Outcome::Failed` saturating-increments `consecutive_local_failures`.
    pub fn record_outcome(&mut self, tier: RouteTier, outcome: Outcome, verified: bool) {
        match outcome {
            Outcome::Complete if verified => {
                self.consecutive_local_failures = 0;
            }
            Outcome::Complete => {}
            Outcome::Failed => {
                if !matches!(tier, RouteTier::EscalateProvider) {
                    self.consecutive_local_failures =
                        self.consecutive_local_failures.saturating_add(1);
                }
            }
        }
    }

    fn classify_verification(&self, spec: &AgentRunSpec<'_>) -> (bool, RouteReason, u16) {
        let known_extra = spec.extra_verifier_flags & VERIFY_ALL_KNOWN;
        let has_unknown_extra = (spec.extra_verifier_flags & !VERIFY_ALL_KNOWN) != 0;
        if spec.is_code_repair {
            return (
                true,
                RouteReason::CodeRepair,
                known_extra | VERIFY_COMPILER_OR_KANI,
            );
        }
        if spec.requires_deterministic_verify {
            return (
                true,
                RouteReason::DeterministicVerifyRequired,
                known_extra | VERIFY_COMPILER_OR_KANI,
            );
        }
        if spec.domain == JepaDomain::CodeAst {
            return (
                true,
                RouteReason::DomainVerifierRequired,
                known_extra | VERIFY_COMPILER_OR_KANI,
            );
        }
        if spec.surprise_q16 >= self.config.high_surprise_q16 {
            return (
                true,
                RouteReason::HighSurprise,
                known_extra | VERIFY_COMPILER_OR_KANI,
            );
        }
        if has_unknown_extra {
            // Mask undefined bits above VERIFY_ALL_KNOWN (0x3F) and fail closed.
            return (
                true,
                RouteReason::DomainVerifierRequired,
                known_extra | VERIFY_COMPILER_OR_KANI,
            );
        }
        if known_extra != VERIFY_NONE {
            return (true, RouteReason::DomainVerifierRequired, known_extra);
        }
        (false, RouteReason::LowSurpriseLocal, VERIFY_NONE)
    }

    fn fit_kv_format(&self, tokens: u64, budget: u64) -> Result<(KvFormat, u64), KvFitFailure> {
        let geom = &self.config.kv_geometry;
        if geom.num_layers == 0 || geom.num_kv_heads == 0 || geom.vectors_per_token == 0 {
            return Err(KvFitFailure::InvalidGeometry);
        }
        let fp16_vec = KvFormat::Fp16
            .bytes_per_vec(geom.head_dim)
            .ok_or(KvFitFailure::InvalidGeometry)?;
        let total_vecs = geom
            .num_kv_heads
            .checked_mul(geom.vectors_per_token)
            .and_then(|per_layer| geom.num_layers.checked_mul(per_layer))
            .ok_or(KvFitFailure::Overflow)?;

        let fp16_bytes = total_vecs
            .checked_mul(fp16_vec)
            .and_then(|bpt| tokens.checked_mul(bpt))
            .ok_or(KvFitFailure::Overflow)?;
        if fp16_bytes <= budget {
            return Ok((KvFormat::Fp16, fp16_bytes));
        }

        let mut min_required = fp16_bytes;
        let turbo_candidates: &[KvFormat] = if self.config.allow_2bit_fallback {
            &[KvFormat::Bits4Qjl1, KvFormat::Bits3Qjl1, KvFormat::Bits2Qjl1]
        } else {
            &[KvFormat::Bits4Qjl1, KvFormat::Bits3Qjl1]
        };

        for &fmt in turbo_candidates {
            let vec_bytes = fmt
                .bytes_per_vec(geom.head_dim)
                .ok_or(KvFitFailure::InvalidGeometry)?;
            let bytes = total_vecs
                .checked_mul(vec_bytes)
                .and_then(|bpt| tokens.checked_mul(bpt))
                .ok_or(KvFitFailure::Overflow)?;
            if bytes < min_required {
                min_required = bytes;
            }
            if bytes <= budget {
                return Ok((fmt, bytes));
            }
        }
        Err(KvFitFailure::BudgetExceeded {
            min_required_bytes: min_required,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn make_decision(
        &self,
        tier: RouteTier,
        reason: RouteReason,
        verifier_flags: u16,
        domain: JepaDomain,
        estimated_tokens: u64,
        selected_kv_format: Option<KvFormat>,
        kv_bytes_required: u64,
        kv_budget_bytes: u64,
    ) -> RouteDecision {
        RouteDecision {
            tier,
            reason,
            verifier_flags,
            dvfs_phase: tier.dvfs_phase(),
            burst_class: tier.burst_class(),
            domain,
            estimated_tokens,
            selected_kv_format,
            kv_bytes_required,
            kv_budget_bytes,
        }
    }
}

enum KvFitFailure {
    BudgetExceeded { min_required_bytes: u64 },
    Overflow,
    InvalidGeometry,
}

// Compile-time ABI parity checks matching `crates/sex-soma-abi` and `Fast-TurboQuant`.
const _: () = assert!(VERIFY_NONE == 0);
const _: () = assert!(VERIFY_COMPILER_OR_KANI == 1 << 0);
const _: () = assert!(VERIFY_AUDIO_ECHOGRAM == 1 << 1);
const _: () = assert!(VERIFY_AUDIO_PHASE_PLV == 1 << 2);
const _: () = assert!(VERIFY_RAY_ENERGY_CONSERVED == 1 << 3);
const _: () = assert!(VERIFY_SCHED_DEADLINE == 1 << 4);
const _: () = assert!(VERIFY_PKU_BOUNDS == 1 << 5);
const _: () = assert!(VERIFY_ALL_KNOWN == 0x3F);

const _: () = assert!(JepaDomain::Unknown as u16 == 0);
const _: () = assert!(JepaDomain::OsKernel as u16 == 1);
const _: () = assert!(JepaDomain::CodeAst as u16 == 2);
const _: () = assert!(JepaDomain::AudioPms as u16 == 3);
const _: () = assert!(JepaDomain::VoiceUrsula as u16 == 4);
const _: () = assert!(JepaDomain::FaceGenny as u16 == 5);
const _: () = assert!(JepaDomain::RayHouse as u16 == 6);
const _: () = assert!(JepaDomain::ThermalDvfs as u16 == 7);

const _: () = assert!(BurstClass::Unknown as u8 == 0);
const _: () = assert!(BurstClass::Interactive as u8 == 1);
const _: () = assert!(BurstClass::SteadyStream as u8 == 2);
const _: () = assert!(BurstClass::BatchCompute as u8 == 3);
const _: () = assert!(BurstClass::RealTimeMedia as u8 == 4);

const _: () = assert!(DvfsPhase::Idle as u8 == 0);
const _: () = assert!(DvfsPhase::Decode as u8 == 1);
const _: () = assert!(DvfsPhase::Prefill as u8 == 2);
const _: () = assert!(DvfsPhase::Burst as u8 == 3);

const _: () = assert!(matches!(KvFormat::Fp16.bytes_per_vec(128), Some(256)));
const _: () = assert!(matches!(KvFormat::Bits2Qjl1.bytes_per_vec(128), Some(56)));
const _: () = assert!(matches!(KvFormat::Bits3Qjl1.bytes_per_vec(128), Some(72)));
const _: () = assert!(DEFAULT_MAX_DEVICE_TEMP_C == 85);
const _: () = assert!(matches!(KvFormat::Bits4Qjl1.bytes_per_vec(128), Some(88)));

#[cfg(test)]
mod rolling_memor_tests {
    use super::*;

    #[test]
    fn recommend_strategy_encodes_gate2_crossover_and_1m_rtx3070() {
        // Below 16K: always PerLayerTurboKv even under tiny budget.
        assert_eq!(
            recommend_kv_strategy(4_096, 64, 5_120, 64 * MIB),
            KvMemoryStrategy::PerLayerTurboKv
        );
        assert_eq!(
            recommend_kv_strategy(16_383, 64, 5_120, 64 * MIB),
            KvMemoryStrategy::PerLayerTurboKv
        );

        // At 32K for 32B-GQA8 (2.25 GiB TQ3): fits 3 GiB KV budget -> PerLayerTurboKv,
        // exceeds 2 GiB KV budget -> RollingMemorMoba.
        assert_eq!(
            recommend_kv_strategy(32_768, 64, 5_120, 3 * GIB),
            KvMemoryStrategy::PerLayerTurboKv
        );
        assert_eq!(
            recommend_kv_strategy(32_768, 64, 5_120, 2 * GIB),
            KvMemoryStrategy::RollingMemorMoba
        );
        // At 64K for 32B-GQA8 (4.50 GiB TQ3): exceeds 3 GiB -> RollingMemorMoba.
        assert_eq!(
            recommend_kv_strategy(65_536, 64, 5_120, 3 * GIB),
            KvMemoryStrategy::RollingMemorMoba
        );

        // Exact byte parity with WB-M1 blueprint:
        // Qwen3-0.6B (28L, d=1024, 8 KV, 128) at 1M = 583.875 MiB.
        assert_eq!(
            estimate_rolling_memor_bytes(1_048_576, 28, 1_024, 8, 128, 4, KvFormat::Bits3Qjl1),
            Ok(583 * MIB + 896 * 1024)
        );
        // 32B-GQA8 (64L, d=5120, 8 KV, 128) at 1M = 2,898 MiB (fits 3 GiB KV budget on RTX 3070 8 GiB!).
        assert_eq!(
            estimate_rolling_memor_bytes(1_048_576, 64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1),
            Ok(2_898 * MIB)
        );

        // Exact inverse: 32B-GQA8 unlocks > 1M tokens inside 3 GiB KV budget (8 GiB RTX 3070).
        let max_tok_3g =
            estimate_rolling_memor_tokens(64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1, 3 * GIB)
                .unwrap();
        assert!(max_tok_3g > 1_048_576, "max_tok_3g={max_tok_3g}");
        assert!(
            estimate_rolling_memor_bytes(max_tok_3g, 64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1)
                .unwrap()
                <= 3 * GIB
        );
        assert!(
            estimate_rolling_memor_bytes(max_tok_3g + 1, 64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1)
                .unwrap()
                > 3 * GIB
        );

        // Below hot_cap edge case: exact round-trip inequality.
        let tiny_budget = 10 * MIB;
        let tiny_tok =
            estimate_rolling_memor_tokens(64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1, tiny_budget)
                .unwrap();
        assert!(tiny_tok < 256);
        assert!(
            estimate_rolling_memor_bytes(tiny_tok, 64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1)
                .unwrap()
                <= tiny_budget
        );
        assert!(
            estimate_rolling_memor_bytes(tiny_tok + 1, 64, 5_120, 8, 128, 4, KvFormat::Bits3Qjl1)
                .unwrap()
                > tiny_budget
        );

        // Geometry / overflow guards.
        assert_eq!(
            estimate_rolling_memor_bytes(1024, 0, 1024, 8, 128, 4, KvFormat::Bits3Qjl1),
            Err(KvBudgetError::InvalidGeometry)
        );
        assert_eq!(
            estimate_rolling_memor_bytes(1024, 28, 1000, 8, 128, 4, KvFormat::Bits3Qjl1),
            Err(KvBudgetError::InvalidGeometry)
        );
        assert_eq!(
            estimate_rolling_memor_bytes(u64::MAX, 28, 1024, 8, 128, 4, KvFormat::Bits3Qjl1),
            Err(KvBudgetError::Overflow)
        );
        assert_eq!(
            recommend_kv_strategy(u64::MAX, 64, 5_120, 8 * GIB),
            KvMemoryStrategy::RollingMemorMoba
        );
        // Zero geometry falls back conservatively to PerLayerTurboKv even above 16K.
        assert_eq!(
            recommend_kv_strategy(65_536, 0, 5_120, 1 * MIB),
            KvMemoryStrategy::PerLayerTurboKv
        );
        assert_eq!(
            recommend_kv_strategy(65_536, 64, 0, 1 * MIB),
            KvMemoryStrategy::PerLayerTurboKv
        );
        assert_eq!(
            recommend_kv_strategy(65_536, 0, 0, 0),
            KvMemoryStrategy::PerLayerTurboKv
        );
    }
}
