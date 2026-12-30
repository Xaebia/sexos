// SPDX-License-Identifier: Apache-2.0
#![no_std]
#![forbid(unsafe_code)]

//! Native Rust SOMA Engine (`sex-soma`) for SexOS.
//!
//! Provides a zero-external-dependency, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`
//! implementation of:
//! - Frozen `soma-contract` v0.1 schemas (`soma.manifest/0.1`, `soma.epoch/0.1`,
//!   `soma.craft/0.1`, `soma.eval_report/0.1`, `soma.receipt/0.1`) & strict validators
//! - RFC 8785 (JCS) canonical JSON serializer & parser
//! - Pure-Rust BLAKE3-256 content, file, and directory tree hashing (`blake3:<64-hex>`)
//! - Pure-Rust Ed25519 verification/signing & `soma-sig-v0.1:` preimage builder
//! - Strict TOML parser rejecting native TOML datetimes
//! - [`SomaEpochArena`]: SASOS unified-memory base-weight RO PKU arena (`WD=1, AD=0`,
//!   2 MiB huge-page alignment metadata, 0 CPU<->GPU copies on 32 GiB AMD TUF A14),
//!   hot-swappable `.craft` delta arenas, strict staging verifier gate, and atomic
//!   `< 10 us` epoch flip & rollback journal.

extern crate alloc;

pub mod arena;
pub mod blake3;
pub mod capsule;
pub mod contract;
pub mod ed25519;
pub mod egm_port;
pub mod error;
pub mod jcs;
pub mod odp_kv_pager;
pub mod policy;
pub mod strata_pager;
pub mod toml;

pub use arena::{
    ActiveEpochView, BaseSpineArena, CraftDeltaArena, EpochJournalEntry, HostProfile,
    ImmutableEpochSlot, JournalAction, SomaEpochArena, StagedEpochCandidate, StagingGatePolicy,
    UnifiedMemoryRegionDesc, CACHE_LINE_BYTES, HUGE_PAGE_2MIB, MAX_EPOCH_FLIP_NS, MAX_PKU_KEY,
    MIN_PKU_KEY, TUF_A14_UNIFIED_MEMORY_BYTES,
};
pub use blake3::{
    format_blake3, hash_bytes, hash_raw, parse_blake3, tree_hash_entries, Blake3Hasher,
    TreeFileEntry,
};
pub use capsule::{
    evaluate_quorum_stage, PromotionStage, ReplayWitness, TensionTicket, TraceProof,
    VerifiedKnowledgeCapsule, CAPSULE_SCHEMA, TENSION_TICKET_SCHEMA, WITNESS_SCHEMA,
};
pub use contract::{
    content_digest_raw, content_hash, evaluate_gate, kind_of, parse_and_validate_json,
    parse_and_validate_toml, sign_document_value, validate_value, verify_craft_bundle,
    verify_document_signature, verify_receipt_for_promotion, AttestationLevel, BaseModelRef,
    CraftDoc, CraftKind, DocumentKind, EpochDoc, EvalReportDoc, ManifestDoc, MountPolicy,
    ReceiptDoc, SignatureBlock, SomaDocument, CONTRACT_VERSION, SCHEMA_CRAFT, SCHEMA_EPOCH,
    SCHEMA_EVAL_REPORT, SCHEMA_MANIFEST, SCHEMA_RECEIPT,
};
pub use ed25519::{build_signing_preimage, format_public_key, format_signature_hex};
pub use egm_port::{EgmError, EgmPort, EgmTensor, ModalityId, RelativityCoords};
pub use error::SomaError;
pub use jcs::{canonical_json, canonical_json_string, parse_json, JsonObject, JsonValue};
pub use odp_kv_pager::{
    plan_integrated_odp_pass, ChunkAlignment, CoalesceReport, CoalescedNvmeBurst, EvictionPolicy,
    IntegratedOdpPlan, KvChunkEntry, KvTier, LayerKvRequest, LayerScheduleStep, LayerWorkload,
    NvmeChunkAddr, OdpPipelinePlan, OdpPipelinePlanner, PagerError, PagerStats, PinPairSlot,
    PrecisionMode, PrefixHash, PrefixLookupResult, SparseKvPageTable, ATTENTION_SCORE_ONE_Q16,
    DEFAULT_MAX_COALESCE_BYTES, NVME_CHUNK_4KIB, NVME_CHUNK_64KIB,
};
pub use policy::{
    ApprovalTier, CapsuleMetadata, CuriosityTicket, MutationScope, PolicyDecision, PolicyGate,
    SimVerdict, SourceTier, VerifierKind,
};
pub use strata_pager::{
    align_down_4k, align_up_4k, plan_coalesced_reads, schedule_expert_centric_prefill,
    AdmitResult, CoalescedRead, ExpertBlockRequest, ExpertKey, ExpertPrefillGroup, KvBudgetHint,
    TinyLfuExpertCache, TokenExpertRoute, TokenWeight, DEFAULT_MAX_GAP_BYTES, PAGE_BYTES,
};
pub use toml::parse_toml;
