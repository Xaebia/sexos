// SPDX-License-Identifier: GPL-3.0-only
//! Native SexOS SOMA Daemon Library (`servers/soma`).
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) daemon managing:
//! - [`SomaDaemon`]: active base model + PKU `.craft` epoch table and `SXP9` IPC dispatch.
//! - [`StagingCompartment`]: hardware-isolated verifier staging (`NO_NET`, `NO_IDENTITY_WRITE`,
//!   `RO_BASE_WEIGHTS`) requiring a valid passing `soma.receipt/0.1` before epoch flip.
//! - [`ClusterSyncEngine`]: 2-node X9 cluster coordination between `AlienwareX17` (RTX 3070)
//!   and `AmdTufA14` (32 GiB unified memory) over `X9MS` v1 frames & `hash://blake3:` deltas.
//! - [`NightlyLoop`]: `sexacpi` thermal/power-budget-aware Fnords & EGM recovery loop with
//!   immediate user-activity preemption.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub use sex_soma_abi as abi_layout;
pub mod cluster;
pub mod continuum_memory;
pub mod crypto;
pub mod curvature;
pub mod daemon;
pub mod engram;
pub mod error;
pub mod handbook;
pub mod homeostasis;
pub mod jepa_bus;
pub mod pku;
pub mod proof_certificate;
pub mod retro_ring;
pub mod sleep_consolidation;
pub mod spectral_craft;
pub mod spindle_bridge;
pub mod staging;
pub mod stratum0_jepa;
pub mod sxp9;
pub mod thermal;

pub use cluster::{
    AntiReplayWindow, ClusterNode, ClusterSyncEngine, CraftSyncMessage, NodeRole,
    PeerClusterState, X9MsHeader, X9PacketKind, X9ServiceKind, X9MS_HEADER_LEN, X9MS_MAC_LEN,
    X9MS_MAGIC, X9MS_OVERHEAD, X9MS_VERSION,
};
pub use continuum_memory::{
    ClockBandKind, ConflictEviction, ContinuumMemorySystem, ContinuumStepStats,
    EvictionBoundaryMicroSleep, KvSpanToken, MemoryClockBand, MemoryTier, MemoryTrace,
    MicroSleepReport, RrrRenormalizer, RrrSleepReport, SleepGate, TemporalFact, TierEntry,
    TierPolicy, TieredContinuumMemory, DEFAULT_SLEEP_GATE_MAX_FACTS, DEFAULT_SLEEP_GATE_MAX_LOG,
    PERIOD_FAST, PERIOD_MID, PERIOD_SLEEP, PERIOD_SLOW,
};
pub use crypto::{
    blake3_hash, blake3_of, ct_eq_32, format_blake3, format_hash_uri, hash_uri_of,
    hash_uris_equal, hmac_sha256, normalize_hash_uri, parse_hash_uri, sha256, Blake3Hasher,
    Sha256,
};
pub use curvature::{DiagonalCurvature, DEFAULT_CURVATURE_DECAY, DEFAULT_CURVATURE_EPS};
pub use daemon::{InferOutputFormat, SomaDaemon, SomaDaemonConfig};
pub use engram::{
    bind_256, block_for_cue, irfft_256_f32, rfft_256_f32, seed_block_vec, unbind_256,
    unbind_block_f32, BlockSpectrum256, EngramEntry, EngramLifecycle, HolographicEngramBank,
    PrecomputedCandidates, BLOCK_DIM, DEFAULT_CLEANUP_ITERS, DEFAULT_CONTRASTIVE_ALPHA,
    DEFAULT_SURPRISE_DECAY, ENGRAM_DIM, ENGRAM_PAYLOAD_BYTES, NUM_BLOCKS, RFFT_HALF_DIM,
};
pub use error::SomaDaemonError;
pub use handbook::{
    HandbookEntry, HandbookError, HandbookStore, WoodshopRoute, WoodshopRouter,
    HANDBOOK_DIGEST_LEN, HANDBOOK_HEADER_LEN, HANDBOOK_MAGIC, HANDBOOK_VERSION,
};
pub use homeostasis::{
    HomeostasisAction, HomeostasisGuard, HomeostasisPolicy, HomeostasisVerdict,
    ADVISORY_FLAG_HOMEOSTASIS_DAMPEN, ADVISORY_FLAG_HOMEOSTASIS_ROLLBACK,
    DEFAULT_DAMPEN_SURPRISE_THRESHOLD, DEFAULT_EWMA_ALPHA, DEFAULT_MAX_DELTA_L2,
    DEFAULT_MAX_INSTABILITY_TICKS, DEFAULT_MAX_TOTAL_DRIFT_L2, DEFAULT_ROLLBACK_SURPRISE_THRESHOLD,
};
pub use jepa_bus::{
    derive_domain_salt, dvfs_phase_from_thermal, AdvisoryHint, DispatchOutcome, DomainStats,
    JepaBusDispatcher, VerifierPriority, ADVISORY_FLAG_THERMAL_THROTTLE, DOMAIN_COUNT,
    MAX_DOMAIN_SALT_LEN, STAGING_DENY_MASK, STRICT_ISOLATED_DENY_MASK,
};
pub use pku::{
    owner_rw_pkru_mask, pkru_allows_write, pkru_is_read_only, reader_pkru_mask, validate_pku_key,
    BaseModelSlot, CraftSlot, EpochAction, EpochJournalEntry, EpochSnapshot, EpochTable,
    HostProfile, UnifiedMemoryRegionDesc, HUGE_PAGE_2MIB, MAX_EPOCH_FLIP_NS, MAX_PKU_KEY,
    MIN_PKU_KEY, TUF_A14_UNIFIED_MEMORY_BYTES, X17_RTX3070_VRAM_BYTES,
};
pub use proof_certificate::{
    CertificateChain, ProofCertificate, GENESIS_PREV_HASH, PROOF_CERT_DOMAIN_TAG,
    PROOF_CERT_SEAL_INPUT_LEN, PROOF_CERT_WIRE_LEN,
};
pub use retro_ring::{
    LoopClosureReport, RetroEntry, RetroWindowIter, RetroactiveLoopRing, RETRO_DIM, RETRO_RING_CAP,
};
pub use sleep_consolidation::{
    LoopClosureObservation, SleepConsolidationReport, SleepEpisode, SleepLoopClosureReport,
    DEFAULT_PROTECTED_TOP_K, SLEEP_CERT_DOMAIN, SLEEP_VERIFIED_FLAG,
};
pub use spectral_craft::{
    pack_ternary, quantize_absmean_ternary, unpack_ternary, unpack_ternary_at, SkillCode,
    SpectralCraftBank, SKILL_CODE_BYTES, SKILL_M, SKILL_PACKED_BYTES,
};
pub use spindle_bridge::{
    crc32_ieee, SpindleControlRequest, SpindleControlResponse, SpindleDaemonStatus,
    SpindleEpochRow, SpindleEpochSwitch, SpindleInferenceAnswer, SpindleResponsePayload,
    SpindleSomaOp, SpindleWireError, SPINDLE_SXP9_MAGIC, SPINDLE_SXP9_MIN_FRAME_LEN,
    SPINDLE_SXP9_VERSION, SXP9_CHANNEL_SOMA,
};
pub use staging::{
    AttestationLevel, CompartmentPolicy, CompartmentSandbox, SomaReceipt, StagedCraft,
    StagingCompartment, CAP_BASE_WEIGHTS_READ, CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE,
    CAP_NET, CAP_STAGING_SCRATCH_RW, ISOLATED_STAGING_CAPS, SCHEMA_RECEIPT_V01,
};
pub use stratum0_jepa::{
    tanh_approx, tanh_approx_and_deriv, JepaError, JepaStepReceipt, Stratum0Jepa,
    DEFAULT_GRAD_CLIP, DEFAULT_MIN_VAR_FLOOR, DEFAULT_SEED, DEFAULT_VAR_REG_WEIGHT, D_A, D_H, D_Z,
    JEPA_FORMAT_VERSION, JEPA_MAGIC, JEPA_SNAPSHOT_BYTES, Q16_ONE, WEIGHT_BYTES,
    WEIGHT_FLOAT_COUNT,
};
pub use sxp9::{
    ClusterSyncAction, Sxp9ErrorCode, Sxp9Op, Sxp9Request, Sxp9Response, SXP9_FLAG_ERROR,
    SXP9_HEADER_LEN, SXP9_MAGIC, SXP9_VERSION,
};
pub use thermal::{
    decikelvin_to_mc, AcpiPowerProfile, AcpiThermalTelemetry, NightlyJob, NightlyJobKind,
    NightlyLoop, NightlyState, NightlyThermalPolicy, NightlyTickOutcome, YieldReason,
    DEFAULT_MIN_IDLE_MS, DEFAULT_MIN_THERMAL_BUDGET_MW, DEFAULT_NIGHTLY_THERMAL_CEILING_MC,
};
