// SPDX-License-Identifier: GPL-3.0-only
//! SASOS PKU protection-key descriptors, RO base-model lock, and `.craft` epoch table.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) model matching SexOS
//! x86-64 PKU (`WD=1, AD=0` read-only sealing) and `2 MiB` huge-page alignment.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::crypto::{blake3_hash, format_hash_uri, hash_uris_equal, parse_hash_uri};
use crate::error::SomaDaemonError;

/// 2 MiB huge-page alignment for SASOS base-weight & `.craft` delta arenas.
pub const HUGE_PAGE_2MIB: usize = 2 * 1024 * 1024;
/// Cache-line alignment (64 bytes) for zero-false-sharing region descriptors.
pub const CACHE_LINE_BYTES: usize = 64;
/// 32 GiB unified memory on the AMD TUF A14 (Strix Halo Radeon 8060S).
pub const TUF_A14_UNIFIED_MEMORY_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// 8 GiB discrete VRAM on the Alienware x17 (NVIDIA RTX 3070).
pub const X17_RTX3070_VRAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Maximum allowed atomic epoch pointer flip latency (10 microseconds).
pub const MAX_EPOCH_FLIP_NS: u64 = 10_000;
/// Minimum assignable x86-64 PKU key (`0` is kernel/shared).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU key (`0..=15`).
pub const MAX_PKU_KEY: u8 = 15;

/// Hardware memory profile of the host executing `SomaDaemon`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostProfile {
    /// AMD TUF A14 Strix Halo (32 GiB unified memory, 0 CPU<->GPU copies).
    AmdTufA14Unified32G,
    /// Alienware x17 R1 (discrete RTX 3070 8 GiB VRAM).
    AlienwareX17Discrete { vram_bytes: u64 },
}

impl HostProfile {
    /// Returns `true` when CPU and GPU share physical pages with 0 DMA copies.
    pub const fn is_unified_zero_copy(self) -> bool {
        matches!(self, Self::AmdTufA14Unified32G)
    }
}

/// Validates that `pku_key` is in `1..=15` (`0` is reserved for kernel/shared).
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, SomaDaemonError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(SomaDaemonError::PkuViolation(format!(
            "PKU key {pku_key} out of assignable range 1..=15"
        )))
    }
}

/// Computes an x86-64 `PKRU` bitmask granting strictly read-only (`AD=0, WD=1`)
/// access to `pku_key` while denying all access (`AD=1, WD=1`) to every other key.
#[inline]
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, SomaDaemonError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    Ok(u32::MAX & !ad_bit)
}

/// Computes an owner read-write (`AD=0, WD=0`) `PKRU` bitmask for `pku_key`.
#[inline]
pub fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, SomaDaemonError> {
    let key = validate_pku_key(pku_key)?;
    let pair = 0b11u32 << ((key as u32) * 2);
    Ok(u32::MAX & !pair)
}

/// Returns `true` iff `pkru` enforces strictly read-only (`AD == 0 && WD == 1`)
/// access for `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    let ad = (pkru >> shift) & 1;
    let wd = (pkru >> (shift + 1)) & 1;
    ad == 0 && wd == 1
}

/// Returns `true` iff `pkru` permits writes (`AD == 0 && WD == 0`) for `pku_key`.
#[inline]
pub fn pkru_allows_write(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let pair = 0b11u32 << ((pku_key as u32) * 2);
    (pkru & pair) == 0
}

/// Cache-line-aligned (`64B`) SASOS unified-memory region descriptor with
/// `2 MiB` huge-page alignment metadata and x86-64 PKU (`WD=1, AD=0`) seal state.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedMemoryRegionDesc {
    /// SASOS virtual base address (must be 2 MiB aligned).
    pub base_va: u64,
    /// Exact byte length of payload.
    pub byte_len: u64,
    /// Span rounded up to whole `2 MiB` huge pages.
    pub aligned_span_bytes: u64,
    /// Number of `2 MiB` huge pages backing this region.
    pub huge_page_count: u64,
    /// Assigned x86-64 PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// `1` once sealed RO (`WD=1, AD=0`).
    pub sealed_ro: u8,
    /// `1` when GPU directly shares physical pages with CPU (TUF A14 unified).
    pub zero_copy_gpu_visible: u8,
    pub _pad: u8,
    /// Hardware `PKRU` bitmask enforced for reader domains.
    pub reader_pkru: u32,
    /// Total CPU<->GPU copies performed (`0` on unified memory).
    pub cpu_gpu_copies: u64,
}

impl UnifiedMemoryRegionDesc {
    /// Creates a `2 MiB`-aligned, RO-sealed (`WD=1, AD=0`) PKU region descriptor.
    pub fn new_sealed_ro(
        base_va: u64,
        byte_len: u64,
        pku_key: u8,
        profile: HostProfile,
    ) -> Result<Self, SomaDaemonError> {
        if base_va == 0 || !base_va.is_multiple_of(HUGE_PAGE_2MIB as u64) {
            return Err(SomaDaemonError::PkuViolation(format!(
                "base_va 0x{base_va:x} is not 2 MiB aligned"
            )));
        }
        let reader_pkru = reader_pkru_mask(pku_key)?;
        if !pkru_is_read_only(reader_pkru, pku_key) {
            return Err(SomaDaemonError::PkuViolation(String::from(
                "PKRU mask failed WD=1, AD=0 verification",
            )));
        }
        let huge = HUGE_PAGE_2MIB as u64;
        let huge_page_count = byte_len.max(1).div_ceil(huge);
        let aligned_span_bytes = huge_page_count * huge;
        let zero_copy = u8::from(profile.is_unified_zero_copy());
        let cpu_gpu_copies = if profile.is_unified_zero_copy() { 0 } else { 1 };
        Ok(Self {
            base_va,
            byte_len,
            aligned_span_bytes,
            huge_page_count,
            pku_key,
            sealed_ro: 1,
            zero_copy_gpu_visible: zero_copy,
            _pad: 0,
            reader_pkru,
            cpu_gpu_copies,
        })
    }

    /// Verifies that this region remains strictly RO-sealed (`WD=1, AD=0`).
    pub fn assert_sealed_ro(&self) -> Result<(), SomaDaemonError> {
        if self.sealed_ro != 1 || !pkru_is_read_only(self.reader_pkru, self.pku_key) {
            return Err(SomaDaemonError::ReadOnlyBaseWeights(String::from(
                "region is not sealed read-only under PKU WD=1, AD=0",
            )));
        }
        Ok(())
    }
}

/// Immutable base model spine sealed into a read-only PKU arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseModelSlot {
    pub model_id: String,
    pub hash_uri: String,
    pub quantization: String,
    pub parameter_billions: u16,
    pub region: UnifiedMemoryRegionDesc,
    pub weights_preview: Vec<u8>,
}

impl BaseModelSlot {
    /// Seals a base model into an immutable RO PKU region (`WD=1, AD=0`).
    pub fn seal_ro(
        model_id: impl Into<String>,
        quantization: impl Into<String>,
        parameter_billions: u16,
        base_va: u64,
        pku_key: u8,
        profile: HostProfile,
        weights_bytes: Vec<u8>,
    ) -> Result<Self, SomaDaemonError> {
        let model_id = model_id.into();
        let quantization = quantization.into();
        if model_id.is_empty() {
            return Err(SomaDaemonError::PkuViolation(String::from(
                "empty base model_id",
            )));
        }
        let digest = blake3_hash(&weights_bytes);
        let hash_uri = format_hash_uri(&digest);
        let region = UnifiedMemoryRegionDesc::new_sealed_ro(
            base_va,
            weights_bytes.len() as u64,
            pku_key,
            profile,
        )?;
        Ok(Self {
            model_id,
            hash_uri,
            quantization,
            parameter_billions,
            region,
            weights_preview: weights_bytes,
        })
    }

    /// Reads base weights strictly read-only, enforcing PKU `WD=1, AD=0`.
    pub fn read_weights_ro(&self) -> Result<&[u8], SomaDaemonError> {
        self.region.assert_sealed_ro()?;
        Ok(&self.weights_preview)
    }

    /// Any attempt to mutate base model weights is unconditionally denied.
    pub fn try_write_weights(&mut self) -> Result<&mut [u8], SomaDaemonError> {
        Err(SomaDaemonError::ReadOnlyBaseWeights(format!(
            "base model '{}' (PKU key {}) is hardware-sealed RO_BASE_WEIGHTS",
            self.model_id, self.region.pku_key
        )))
    }
}

/// A mounted `.craft` LoRA/delta adapter bound to an epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraftSlot {
    pub craft_id: String,
    pub version: String,
    pub hash_uri: String,
    pub base_hash_uri: String,
    pub exclusive_group: Option<String>,
    pub delta_bytes: Vec<u8>,
    pub region: UnifiedMemoryRegionDesc,
    pub receipt_hash_uri: String,
}

impl CraftSlot {
    /// Verifies content hash (`hash://blake3:...`) and seals the `.craft` delta into
    /// a `2 MiB`-aligned RO PKU region.
    #[allow(clippy::too_many_arguments)]
    pub fn seal_ro(
        craft_id: impl Into<String>,
        version: impl Into<String>,
        declared_hash_uri: &str,
        base_hash_uri: &str,
        exclusive_group: Option<String>,
        delta_bytes: Vec<u8>,
        base_va: u64,
        pku_key: u8,
        profile: HostProfile,
        receipt_hash_uri: impl Into<String>,
    ) -> Result<Self, SomaDaemonError> {
        let craft_id = craft_id.into();
        let version = version.into();
        if craft_id.is_empty() || version.is_empty() {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "craft_id and version must be non-empty",
            )));
        }
        let expected_digest = parse_hash_uri(declared_hash_uri)?;
        let actual_digest = blake3_hash(&delta_bytes);
        if actual_digest != expected_digest {
            return Err(SomaDaemonError::InvalidHashUri(format!(
                "craft '{craft_id}' BLAKE3 mismatch: declared {declared_hash_uri}, actual {}",
                format_hash_uri(&actual_digest)
            )));
        }
        let canonical_hash = format_hash_uri(&actual_digest);
        let base_raw = parse_hash_uri(base_hash_uri)?;
        let canonical_base = format_hash_uri(&base_raw);
        let receipt_uri = receipt_hash_uri.into();
        let _ = parse_hash_uri(&receipt_uri)?;

        let region = UnifiedMemoryRegionDesc::new_sealed_ro(
            base_va,
            delta_bytes.len() as u64,
            pku_key,
            profile,
        )?;
        Ok(Self {
            craft_id,
            version,
            hash_uri: canonical_hash,
            base_hash_uri: canonical_base,
            exclusive_group,
            delta_bytes,
            region,
            receipt_hash_uri: receipt_uri,
        })
    }
}

/// Snapshot of a committed `.craft` epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub epoch_id: u64,
    pub crafts: Vec<CraftSlot>,
    pub reason: String,
    pub timestamp_ms: u64,
    pub flip_latency_ns: u64,
}

/// Journal entry kind for auditability across promotions & rollbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochAction {
    Genesis,
    Promote,
    Rollback,
}

impl EpochAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Genesis => "genesis",
            Self::Promote => "promote",
            Self::Rollback => "rollback",
        }
    }
}

/// Append-only journal record of epoch transitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochJournalEntry {
    pub epoch_id: u64,
    pub prev_epoch_id: Option<u64>,
    pub action: EpochAction,
    pub craft_hashes: Vec<String>,
    pub receipt_hash_uri: Option<String>,
    pub flip_latency_ns: u64,
    pub reason: String,
    pub timestamp_ms: u64,
}

/// Atomic PKU `.craft` epoch table with rollback stack and append-only journal.
pub struct EpochTable {
    profile: HostProfile,
    base_model: BaseModelSlot,
    active_epoch_id: AtomicU64,
    active_generation: AtomicUsize,
    active_crafts: Vec<CraftSlot>,
    history: Vec<EpochSnapshot>,
    journal: Vec<EpochJournalEntry>,
    next_va_cursor: u64,
    next_pku_key: u8,
}

impl EpochTable {
    /// Initializes an epoch table at epoch 0 (genesis) with an RO-sealed base model.
    pub fn new_genesis(
        profile: HostProfile,
        base_model: BaseModelSlot,
        timestamp_ms: u64,
    ) -> Result<Self, SomaDaemonError> {
        base_model.region.assert_sealed_ro()?;
        let next_va = base_model.region.base_va + base_model.region.aligned_span_bytes;
        let next_pku = if base_model.region.pku_key >= MAX_PKU_KEY {
            MIN_PKU_KEY + 1
        } else {
            base_model.region.pku_key + 1
        };
        let genesis_snapshot = EpochSnapshot {
            epoch_id: 0,
            crafts: Vec::new(),
            reason: String::from("genesis"),
            timestamp_ms,
            flip_latency_ns: 0,
        };
        let genesis_journal = EpochJournalEntry {
            epoch_id: 0,
            prev_epoch_id: None,
            action: EpochAction::Genesis,
            craft_hashes: Vec::new(),
            receipt_hash_uri: None,
            flip_latency_ns: 0,
            reason: String::from("genesis"),
            timestamp_ms,
        };
        Ok(Self {
            profile,
            base_model,
            active_epoch_id: AtomicU64::new(0),
            active_generation: AtomicUsize::new(0),
            active_crafts: Vec::new(),
            history: alloc::vec![genesis_snapshot],
            journal: alloc::vec![genesis_journal],
            next_va_cursor: next_va,
            next_pku_key: next_pku,
        })
    }

    pub fn profile(&self) -> HostProfile {
        self.profile
    }

    pub fn base_model(&self) -> &BaseModelSlot {
        &self.base_model
    }

    pub fn base_model_mut(&mut self) -> &mut BaseModelSlot {
        &mut self.base_model
    }

    pub fn active_epoch_id(&self) -> u64 {
        self.active_epoch_id.load(Ordering::Acquire)
    }

    pub fn active_generation(&self) -> usize {
        self.active_generation.load(Ordering::Acquire)
    }

    pub fn active_crafts(&self) -> &[CraftSlot] {
        &self.active_crafts
    }

    pub fn history(&self) -> &[EpochSnapshot] {
        &self.history
    }

    pub fn journal(&self) -> &[EpochJournalEntry] {
        &self.journal
    }

    /// Total CPU<->GPU copies across base model + active `.craft` adapters.
    pub fn total_cpu_gpu_copies(&self) -> u64 {
        let mut total = self.base_model.region.cpu_gpu_copies;
        for c in &self.active_crafts {
            total += c.region.cpu_gpu_copies;
        }
        total
    }

    /// Allocates the next `2 MiB`-aligned SASOS VA and PKU key (`2..=15`, reserving key 1 for base).
    pub fn alloc_craft_slot_layout(&mut self, byte_len: usize) -> (u64, u8) {
        let va = self.next_va_cursor;
        let pages = (byte_len.max(1) as u64).div_ceil(HUGE_PAGE_2MIB as u64);
        self.next_va_cursor += pages * (HUGE_PAGE_2MIB as u64);
        let key = self.next_pku_key;
        self.next_pku_key = if self.next_pku_key >= MAX_PKU_KEY {
            MIN_PKU_KEY + 1
        } else {
            self.next_pku_key + 1
        };
        (va, key)
    }

    /// Atomically flips a verified `.craft` delta into the active epoch table.
    ///
    /// Replaces any existing craft with the same `craft_id` or `exclusive_group`
    /// if `replace_conflicts` is true, or rejects conflicting `exclusive_group` mounts
    /// otherwise. Enforces `< 10 us` (`MAX_EPOCH_FLIP_NS`) atomic flip SLA.
    pub fn flip_craft_atomic(
        &mut self,
        craft: CraftSlot,
        reason: impl Into<String>,
        timestamp_ms: u64,
        flip_latency_ns: u64,
        replace_same_id: bool,
    ) -> Result<u64, SomaDaemonError> {
        self.base_model.region.assert_sealed_ro()?;
        craft.region.assert_sealed_ro()?;

        if !hash_uris_equal(&craft.base_hash_uri, &self.base_model.hash_uri) {
            return Err(SomaDaemonError::CraftConflict(format!(
                "craft '{}' base {} does not match active base {}",
                craft.craft_id, craft.base_hash_uri, self.base_model.hash_uri
            )));
        }
        if flip_latency_ns > MAX_EPOCH_FLIP_NS {
            return Err(SomaDaemonError::EpochTransitionFailed(format!(
                "flip latency {flip_latency_ns} ns exceeds {MAX_EPOCH_FLIP_NS} ns SLA"
            )));
        }

        let mut next_crafts = Vec::with_capacity(self.active_crafts.len() + 1);
        let mut seen_groups: BTreeSet<String> = BTreeSet::new();
        if let Some(ref grp) = craft.exclusive_group {
            seen_groups.insert(grp.clone());
        }

        for existing in &self.active_crafts {
            if existing.craft_id == craft.craft_id {
                if replace_same_id {
                    continue;
                }
                return Err(SomaDaemonError::CraftConflict(format!(
                    "craft '{}' is already active",
                    craft.craft_id
                )));
            }
            if let Some(ref grp) = existing.exclusive_group {
                if !seen_groups.insert(grp.clone()) {
                    return Err(SomaDaemonError::CraftConflict(format!(
                        "exclusive_group '{grp}' already occupied by active craft '{}'",
                        existing.craft_id
                    )));
                }
            }
            next_crafts.push(existing.clone());
        }
        let receipt_hash_uri = craft.receipt_hash_uri.clone();
        next_crafts.push(craft);

        let prev_epoch = self.active_epoch_id();
        let new_epoch = prev_epoch + 1;
        let reason_str = reason.into();
        let craft_hashes: Vec<String> = next_crafts.iter().map(|c| c.hash_uri.clone()).collect();

        // Atomic pointer/epoch swap.
        self.active_crafts = next_crafts.clone();
        self.active_epoch_id.store(new_epoch, Ordering::Release);
        self.active_generation.fetch_add(1, Ordering::AcqRel);

        self.history.push(EpochSnapshot {
            epoch_id: new_epoch,
            crafts: next_crafts,
            reason: reason_str.clone(),
            timestamp_ms,
            flip_latency_ns,
        });
        self.journal.push(EpochJournalEntry {
            epoch_id: new_epoch,
            prev_epoch_id: Some(prev_epoch),
            action: EpochAction::Promote,
            craft_hashes,
            receipt_hash_uri: Some(receipt_hash_uri),
            flip_latency_ns,
            reason: reason_str,
            timestamp_ms,
        });

        Ok(new_epoch)
    }

    /// Atomically rolls back to `target_epoch_id` (or the immediately previous snapshot if `None`).
    pub fn rollback(
        &mut self,
        target_epoch_id: Option<u64>,
        reason: impl Into<String>,
        timestamp_ms: u64,
        flip_latency_ns: u64,
    ) -> Result<u64, SomaDaemonError> {
        if flip_latency_ns > MAX_EPOCH_FLIP_NS {
            return Err(SomaDaemonError::EpochTransitionFailed(format!(
                "rollback latency {flip_latency_ns} ns exceeds {MAX_EPOCH_FLIP_NS} ns SLA"
            )));
        }
        let current_epoch = self.active_epoch_id();
        if self.history.len() <= 1 && target_epoch_id.is_none() {
            return Err(SomaDaemonError::EpochTransitionFailed(String::from(
                "cannot rollback past genesis epoch 0",
            )));
        }

        let target_snapshot = match target_epoch_id {
            Some(eid) => self
                .history
                .iter()
                .rev()
                .find(|snap| snap.epoch_id == eid)
                .cloned()
                .ok_or_else(|| {
                    SomaDaemonError::NotFound(format!("epoch {eid} not found in rollback history"))
                })?,
            None => {
                // Step back to the snapshot before the current one.
                if self.history.len() < 2 {
                    return Err(SomaDaemonError::EpochTransitionFailed(String::from(
                        "no prior epoch snapshot available",
                    )));
                }
                self.history[self.history.len() - 2].clone()
            }
        };

        let restored_epoch = target_snapshot.epoch_id;
        let restored_crafts = target_snapshot.crafts;
        let craft_hashes: Vec<String> = restored_crafts.iter().map(|c| c.hash_uri.clone()).collect();
        let reason_str = reason.into();

        // Atomic restore.
        self.active_crafts = restored_crafts.clone();
        self.active_epoch_id.store(restored_epoch, Ordering::Release);
        self.active_generation.fetch_add(1, Ordering::AcqRel);

        self.history.push(EpochSnapshot {
            epoch_id: restored_epoch,
            crafts: restored_crafts,
            reason: reason_str.clone(),
            timestamp_ms,
            flip_latency_ns,
        });
        self.journal.push(EpochJournalEntry {
            epoch_id: restored_epoch,
            prev_epoch_id: Some(current_epoch),
            action: EpochAction::Rollback,
            craft_hashes,
            receipt_hash_uri: None,
            flip_latency_ns,
            reason: reason_str,
            timestamp_ms,
        });

        Ok(restored_epoch)
    }
}
