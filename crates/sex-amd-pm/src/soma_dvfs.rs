// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Zero-calibration `SIMPLE Law` analytical energy estimator and `GreenLLM`
//! phase-aware DVFS governor for Soma neural workloads.
//!
//! All arithmetic is pure integer `#![no_std]` (`u128`/`i64` intermediates with
//! saturating and checked operations), zero-dependency, and `#![forbid(unsafe_code)]`.
//! Phase discriminants mirror `sex-soma-abi::DvfsPhase` (`Idle = 0`, `Decode = 1`,
//! `Prefill = 2`, `Burst = 3`).

#![forbid(unsafe_code)]

/// Power/DVFS workload phase (layout-mirrored with `sex-soma-abi::DvfsPhase`).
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

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Attention KV topology for [`SimpleEnergyModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    /// Multi-head attention (`eff_kv_heads = q_heads`).
    Mha,
    /// Grouped-query attention (`eff_kv_heads = kv_heads`).
    Gqa,
    /// Multi-head latent attention compressing each token's KV entry to `latent_dim` elements.
    Mla { latent_dim: u32 },
}

/// Transformer geometry and quantization parameters for analytical FLOPs/bytes modeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelArchParams {
    pub layers: u32,
    pub d_model: u32,
    pub d_ff: u32,
    pub kv_heads: u32,
    pub q_heads: u32,
    pub head_dim: u32,
    pub bits_per_weight: u8,
    pub bits_per_kv: u8,
    pub context_len: u32,
}

/// First-principles hardware energy spec (`SIMPLE Law`, `arXiv:2611.03330`-inspired).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwarePowerSpec {
    /// Dynamic energy per FLOP in picojoules.
    pub pj_per_flop: u64,
    /// Dynamic energy per DRAM/VRAM byte transferred in picojoules.
    pub pj_per_byte: u64,
    /// Baseline idle/static package power in milliwatts.
    pub idle_mw: u32,
    /// Maximum sustained TGP/package power limit in milliwatts.
    pub max_tgp_mw: u32,
}

impl HardwarePowerSpec {
    /// Conservative reference spec for Alienware x17 R1 RTX 3070 Laptop (GA104M, 115 W TGP).
    pub const RTX_3070_LAPTOP: Self = Self {
        pj_per_flop: 2,
        pj_per_byte: 40,
        idle_mw: 12_000,
        max_tgp_mw: 115_000,
    };
}

/// Per-token analytical FLOPs, DRAM/VRAM bytes, and energy breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenEnergy {
    pub flops_per_token: u128,
    pub bytes_per_token: u128,
    pub compute_energy_pj: u128,
    pub memory_energy_pj: u128,
    pub idle_energy_pj: u128,
    /// Total estimated energy per token in microjoules (`ceil(total_pj / 10^6)`).
    pub total_energy_uj: u64,
    /// Total estimated energy per token in millijoules (`ceil(total_pj / 10^9)`).
    pub total_energy_mj: u64,
    /// Arithmetic intensity scaled by 100 (`flops * 100 / bytes`, 0 if `bytes == 0`).
    pub arithmetic_intensity_x100: u64,
    /// Percentage of dynamic energy spent in memory traffic (`0..=100`).
    pub memory_share_pct: u8,
    /// True when memory energy dominates compute energy.
    pub memory_bound: bool,
}

/// Zero-calibration closed-form FLOPs + memory traffic energy estimator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimpleEnergyModel {
    pub arch: ModelArchParams,
    pub hw: HardwarePowerSpec,
}

impl SimpleEnergyModel {
    #[inline]
    pub const fn new(arch: ModelArchParams, hw: HardwarePowerSpec) -> Self {
        Self { arch, hw }
    }

    /// Infer [`AttentionKind::Mha`] when `kv_heads == q_heads`, else [`AttentionKind::Gqa`].
    #[inline]
    pub const fn default_attention(&self) -> AttentionKind {
        if self.arch.kv_heads == self.arch.q_heads {
            AttentionKind::Mha
        } else {
            AttentionKind::Gqa
        }
    }

    /// Estimate single-token decode energy (batch = 1) using inferred MHA/GQA topology.
    #[inline]
    pub fn estimate_decode(&self) -> Option<TokenEnergy> {
        self.estimate(self.default_attention(), DvfsPhase::Decode)
    }

    /// Estimate amortized per-token prefill energy across `context_len` prompt tokens.
    #[inline]
    pub fn estimate_prefill(&self) -> Option<TokenEnergy> {
        self.estimate(self.default_attention(), DvfsPhase::Prefill)
    }

    /// Estimate per-token energy for an explicit attention topology and workload phase.
    ///
    /// Returns `None` on zero/invalid geometry (`layers == 0`, `d_model == 0`, `q_heads == 0`,
    /// `kv_heads == 0`, `kv_heads > q_heads`, `head_dim == 0`, `context_len == 0`, zero
    /// bit-width, or `latent_dim == 0`).
    /// `DvfsPhase::Idle` returns a zero-traffic idle estimate (`step_ms = 1 ms` default).
    pub fn estimate(&self, attn: AttentionKind, phase: DvfsPhase) -> Option<TokenEnergy> {
        self.estimate_with_step_ms(attn, phase, None)
    }

    /// Same as [`Self::estimate`], adding static idle energy over an explicit `step_ms`.
    pub fn estimate_with_step_ms(
        &self,
        attn: AttentionKind,
        phase: DvfsPhase,
        step_ms: Option<u32>,
    ) -> Option<TokenEnergy> {
        let a = &self.arch;
        if a.layers == 0
            || a.d_model == 0
            || a.q_heads == 0
            || a.kv_heads == 0
            || a.kv_heads > a.q_heads
            || a.head_dim == 0
            || a.context_len == 0
            || a.bits_per_weight == 0
            || a.bits_per_kv == 0
        {
            return None;
        }
        if let AttentionKind::Mla { latent_dim: 0 } = attn {
            return None;
        }

        if phase == DvfsPhase::Idle {
            let ms = step_ms.unwrap_or(1) as u128;
            // 1 mW * 1 ms = 1 uJ = 1_000_000 pJ.
            let idle_pj = (self.hw.idle_mw as u128)
                .saturating_mul(ms)
                .saturating_mul(1_000_000);
            return Some(TokenEnergy {
                flops_per_token: 0,
                bytes_per_token: 0,
                compute_energy_pj: 0,
                memory_energy_pj: 0,
                idle_energy_pj: idle_pj,
                total_energy_uj: u128_to_u64_sat(div_ceil_u128(idle_pj, 1_000_000)),
                total_energy_mj: u128_to_u64_sat(div_ceil_u128(idle_pj, 1_000_000_000)),
                arithmetic_intensity_x100: 0,
                memory_share_pct: 0,
                memory_bound: false,
            });
        }

        let layers = a.layers as u128;
        let d_model = a.d_model as u128;
        let d_ff = a.d_ff as u128;
        let q_heads = a.q_heads as u128;
        let head_dim = a.head_dim as u128;
        let ctx = a.context_len as u128;
        let d_q = q_heads.saturating_mul(head_dim);

        // Attention projection weights + KV elements stored per token per layer.
        let (attn_params_per_layer, kv_elems_per_tok_layer, attn_decode_flops_per_layer) =
            match attn {
                AttentionKind::Mha => {
                    let d_kv = d_q;
                    let params = d_model
                        .saturating_mul(d_q.saturating_add(d_kv))
                        .saturating_mul(2);
                    let kv_elems = d_kv.saturating_mul(2);
                    let attn_flops = d_q.saturating_mul(ctx).saturating_mul(4);
                    (params, kv_elems, attn_flops)
                }
                AttentionKind::Gqa => {
                    let eff_kv_heads = a.kv_heads as u128;
                    let d_kv = eff_kv_heads.saturating_mul(head_dim);
                    let params = d_model
                        .saturating_mul(d_q.saturating_add(d_kv))
                        .saturating_mul(2);
                    let kv_elems = d_kv.saturating_mul(2);
                    let attn_flops = d_q.saturating_mul(ctx).saturating_mul(4);
                    (params, kv_elems, attn_flops)
                }
                AttentionKind::Mla { latent_dim } => {
                    let dc = latent_dim as u128;
                    let eff_kv_heads = a.kv_heads as u128;
                    let d_kv = eff_kv_heads.saturating_mul(head_dim);
                    // W_Q (d_model * d_q) + W_O (d_q * d_model) + W_DKV (d_model * dc)
                    // + absorbed up-projections W_UK, W_UV (2 * dc * d_kv).
                    let params = d_model
                        .saturating_mul(d_q)
                        .saturating_mul(2)
                        .saturating_add(d_model.saturating_mul(dc))
                        .saturating_add(dc.saturating_mul(d_kv).saturating_mul(2));
                    let kv_elems = dc;
                    // Absorbed MLA scores & value readout over shared compressed latent cache.
                    let attn_flops = q_heads.saturating_mul(dc).saturating_mul(ctx).saturating_mul(4);
                    (params, kv_elems, attn_flops)
                }
            };

        // SwiGLU FFN: gate, up, and down projections (3 * d_model * d_ff).
        let ffn_params_per_layer = d_model.saturating_mul(d_ff).saturating_mul(3);
        let params_per_layer = attn_params_per_layer.saturating_add(ffn_params_per_layer);
        let total_params = layers.saturating_mul(params_per_layer);

        let weight_bytes = div_ceil_u128(
            total_params.saturating_mul(a.bits_per_weight as u128),
            8,
        );
        let kv_bytes_per_token = div_ceil_u128(
            layers
                .saturating_mul(kv_elems_per_tok_layer)
                .saturating_mul(a.bits_per_kv as u128),
            8,
        );

        let linear_flops = total_params.saturating_mul(2);
        let (flops_per_token, bytes_per_token) = if matches!(phase, DvfsPhase::Decode) {
            let attn_flops = layers.saturating_mul(attn_decode_flops_per_layer);
            // Read all weights + full KV cache for `context_len`, write 1 new KV entry.
            let kv_traffic = kv_bytes_per_token.saturating_mul(ctx.saturating_add(1));
            (
                linear_flops.saturating_add(attn_flops),
                weight_bytes.saturating_add(kv_traffic),
            )
        } else {
            // Prefill | Burst: causal triangular attention averages (context_len + 1) / 2 keys per token.
            let attn_flops = match attn {
                AttentionKind::Mla { latent_dim } => layers
                    .saturating_mul(q_heads)
                    .saturating_mul(latent_dim as u128)
                    .saturating_mul(ctx.saturating_add(1))
                    .saturating_mul(2),
                AttentionKind::Mha | AttentionKind::Gqa => layers
                    .saturating_mul(d_q)
                    .saturating_mul(ctx.saturating_add(1))
                    .saturating_mul(2),
            };
            // Weights amortize across all `context_len` prompt tokens; FlashAttention keeps
            // quadratic tiles on-chip so DRAM traffic is amortized weights + 1 KV write.
            let amortized_weights = div_ceil_u128(weight_bytes, ctx);
            (
                linear_flops.saturating_add(attn_flops),
                amortized_weights.saturating_add(kv_bytes_per_token),
            )
        };

        let compute_energy_pj = flops_per_token.saturating_mul(self.hw.pj_per_flop as u128);
        let memory_energy_pj = bytes_per_token.saturating_mul(self.hw.pj_per_byte as u128);
        let dynamic_pj = compute_energy_pj.saturating_add(memory_energy_pj);

        // Estimate active time for static idle energy when caller did not specify `step_ms`.
        // Note: 1 pJ / 1 mW = 1 ns.
        let idle_energy_pj = match step_ms {
            Some(ms) => (self.hw.idle_mw as u128)
                .saturating_mul(ms as u128)
                .saturating_mul(1_000_000),
            None => match self.hw.max_tgp_mw.checked_sub(self.hw.idle_mw) {
                Some(active_mw) if active_mw > 0 => {
                    let est_ns = dynamic_pj / (active_mw as u128);
                    (self.hw.idle_mw as u128).saturating_mul(est_ns)
                }
                // Without positive active headroom above idle, avoid fabricating a 1 mW divisor
                // that would inflate idle_energy_pj by idle_mw * dynamic_pj.
                _ => 0,
            },
        };

        let total_pj = dynamic_pj.saturating_add(idle_energy_pj);
        let arithmetic_intensity_x100 = if bytes_per_token == 0 {
            0
        } else {
            u128_to_u64_sat(flops_per_token.saturating_mul(100) / bytes_per_token)
        };
        let memory_share_pct = if dynamic_pj == 0 {
            0
        } else {
            ((memory_energy_pj.saturating_mul(100)) / dynamic_pj).min(100) as u8
        };

        Some(TokenEnergy {
            flops_per_token,
            bytes_per_token,
            compute_energy_pj,
            memory_energy_pj,
            idle_energy_pj,
            total_energy_uj: u128_to_u64_sat(div_ceil_u128(total_pj, 1_000_000)),
            total_energy_mj: u128_to_u64_sat(div_ceil_u128(total_pj, 1_000_000_000)),
            arithmetic_intensity_x100,
            memory_share_pct,
            memory_bound: memory_energy_pj >= compute_energy_pj && dynamic_pj > 0,
        })
    }
}

/// Deterministic DVFS target emitted by [`GreenLlmGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerEnvelope {
    pub target_mw: u32,
    pub clock_cap_pct: u8,
    pub sm_partition_pct: u8,
}

/// Phase-aware `GreenLLM` DVFS governor.
///
/// Downclocks memory-bound [`DvfsPhase::Decode`] (targeting ~25–35% lower power under TBT SLO)
/// while allocating full power headroom to compute-bound [`DvfsPhase::Prefill`] and
/// [`DvfsPhase::Burst`], bounded by thermal headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreenLlmGovernor {
    pub hw: HardwarePowerSpec,
    /// Energy-per-token threshold (mJ) above which decode aggressively targets the 35% cap.
    pub high_energy_mj: u32,
    /// TBT SLO (ms) at or above which decode has ample slack to sit at the lowest power point.
    pub relaxed_tbt_slo_ms: u32,
}

impl GreenLlmGovernor {
    pub const fn new(hw: HardwarePowerSpec) -> Self {
        Self {
            hw,
            high_energy_mj: 150,
            relaxed_tbt_slo_ms: 30,
        }
    }

    pub const fn rtx_3070_default() -> Self {
        Self::new(HardwarePowerSpec::RTX_3070_LAPTOP)
    }

    /// Select a deterministic [`PowerEnvelope`] for the active phase and constraints.
    ///
    /// - `tbt_slo_ms == 0` means zero timing slack: never cuts `Decode` clock/power/SM cap
    ///   (thermal derating still applies).
    /// - `thermal_headroom_mc <= 0` applies a monotonic thermal derate without overflowing.
    pub fn decide(
        &self,
        phase: DvfsPhase,
        tbt_slo_ms: u32,
        j_per_token_mj: u32,
        thermal_headroom_mc: i32,
    ) -> PowerEnvelope {
        let max_mw = self.hw.max_tgp_mw;
        let idle_mw = self.hw.idle_mw.min(max_mw);
        if max_mw == 0 {
            return PowerEnvelope {
                target_mw: 0,
                clock_cap_pct: 0,
                sm_partition_pct: 0,
            };
        }

        let (base_power_pct, base_clock_pct, base_sm_pct): (u32, u32, u32) = match phase {
            DvfsPhase::Idle => {
                return PowerEnvelope {
                    target_mw: idle_mw,
                    clock_cap_pct: 25,
                    sm_partition_pct: 25,
                };
            }
            DvfsPhase::Decode if tbt_slo_ms == 0 => (100, 100, 100),
            DvfsPhase::Decode => {
                // Target ~25–35% lower watts vs static max-clock baseline (65%–75% of TGP).
                let slack_savings = if tbt_slo_ms >= self.relaxed_tbt_slo_ms {
                    10
                } else {
                    let denom = self.relaxed_tbt_slo_ms.max(1);
                    ((tbt_slo_ms as u64).saturating_mul(10) / denom as u64) as u32
                };
                let energy_savings = if self.high_energy_mj > 0 && j_per_token_mj >= self.high_energy_mj
                {
                    2
                } else {
                    0
                };
                let total_savings = (25 + slack_savings + energy_savings).min(35);
                let power_pct = 100 - total_savings; // 65..=75%
                let clock_pct = 72 + (power_pct.saturating_sub(65) * 8) / 10; // 72..=80%
                let sm_pct = 70 + (power_pct.saturating_sub(65) * 10) / 10; // 70..=80%
                (power_pct, clock_pct, sm_pct)
            }
            DvfsPhase::Prefill | DvfsPhase::Burst => (100, 100, 100),
        };

        let thermal_scale_pct = thermal_scale_pct(thermal_headroom_mc);
        let eff_power_pct = (base_power_pct.saturating_mul(thermal_scale_pct) / 100).max(25);
        let eff_clock_pct = (base_clock_pct.saturating_mul(thermal_scale_pct) / 100).max(25);
        let eff_sm_pct = (base_sm_pct.saturating_mul(thermal_scale_pct) / 100).max(25);

        let scaled_mw = ((max_mw as u64).saturating_mul(eff_power_pct as u64) / 100) as u32;
        let target_mw = scaled_mw.clamp(idle_mw, max_mw);

        PowerEnvelope {
            target_mw,
            clock_cap_pct: eff_clock_pct.min(100) as u8,
            sm_partition_pct: eff_sm_pct.min(100) as u8,
        }
    }

    /// Simulated energy (mJ) for `tokens` executing at `envelope.target_mw` for `step_ms` each.
    #[inline]
    pub const fn simulate_energy_mj(target_mw: u32, tokens: u32, step_ms: u32) -> u64 {
        // 1 mW * 1 ms = 1 uJ => divide by 1000 for mJ. Use u128 intermediate so
        // large sessions cannot saturate before the division.
        let total_uj = (target_mw as u128)
            .saturating_mul(tokens as u128)
            .saturating_mul(step_ms as u128);
        u128_to_u64_sat(total_uj / 1_000)
    }
}

/// Monotonic thermal headroom scale (`40..=100%`), completely overflow-safe across `i32`.
const fn thermal_scale_pct(headroom_mc: i32) -> u32 {
    if headroom_mc >= 10_000 {
        100
    } else if headroom_mc >= 5_000 {
        // 5_000 mC -> 85%, 10_000 mC -> 100%.
        let delta = (headroom_mc as i64 - 5_000) as u32;
        85 + (delta * 15) / 5_000
    } else if headroom_mc >= 0 {
        // 0 mC -> 55%, 5_000 mC -> 85%.
        let delta = headroom_mc as u32;
        55 + (delta * 30) / 5_000
    } else {
        40
    }
}

#[inline]
const fn div_ceil_u128(n: u128, d: u128) -> u128 {
    if d == 0 {
        0
    } else {
        n / d + if n % d != 0 { 1 } else { 0 }
    }
}

#[inline]
const fn u128_to_u64_sat(v: u128) -> u64 {
    if v > u64::MAX as u128 {
        u64::MAX
    } else {
        v as u64
    }
}
