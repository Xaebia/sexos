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
pub mod crypto;
pub mod daemon;
pub mod engram;
pub mod error;
pub mod jepa_bus;
pub mod pku;
pub mod retro_ring;
pub mod staging;
pub mod sxp9;
pub mod thermal;

pub use cluster::{
    AntiReplayWindow, ClusterNode, ClusterSyncEngine, CraftSyncMessage, NodeRole,
    PeerClusterState, X9MsHeader, X9PacketKind, X9ServiceKind, X9MS_HEADER_LEN, X9MS_MAC_LEN,
    X9MS_MAGIC, X9MS_OVERHEAD, X9MS_VERSION,
};
pub use crypto::{
    blake3_hash, blake3_of, ct_eq_32, format_blake3, format_hash_uri, hash_uri_of,
    hash_uris_equal, hmac_sha256, normalize_hash_uri, parse_hash_uri, sha256, Blake3Hasher,
    Sha256,
};
pub use daemon::{SomaDaemon, SomaDaemonConfig};
pub use engram::{
    bind_256, block_for_cue, irfft_256_f32, rfft_256_f32, seed_block_vec, unbind_256,
    unbind_block_f32, BlockSpectrum256, EngramEntry, EngramLifecycle, HolographicEngramBank,
    PrecomputedCandidates, BLOCK_DIM, DEFAULT_CLEANUP_ITERS, DEFAULT_CONTRASTIVE_ALPHA,
    DEFAULT_SURPRISE_DECAY, ENGRAM_DIM, ENGRAM_PAYLOAD_BYTES, NUM_BLOCKS, RFFT_HALF_DIM,
};
pub use error::SomaDaemonError;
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
pub use retro_ring::{
    LoopClosureReport, RetroEntry, RetroWindowIter, RetroactiveLoopRing, RETRO_DIM, RETRO_RING_CAP,
};
pub use staging::{
    AttestationLevel, CompartmentPolicy, CompartmentSandbox, SomaReceipt, StagedCraft,
    StagingCompartment, CAP_BASE_WEIGHTS_READ, CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE,
    CAP_NET, CAP_STAGING_SCRATCH_RW, ISOLATED_STAGING_CAPS, SCHEMA_RECEIPT_V01,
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
