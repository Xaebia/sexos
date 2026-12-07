//! L1/L2 Cache-Hot Fused Data-Plane Pipeline & Whole-OS PGO / 2 MiB Code Huge-Page Planner.
//!
//! Solves two fundamental microkernel performance bottlenecks in SexOS:
//!
//! 1. **Multi-hop cache thrashing** (`App -> VFS -> Crypto -> NVMe`,
//!    `Video -> Damage -> Display`): [`FusedPipeline`] chains up to [`MAX_STAGES`] (8)
//!    PKU-isolated stages pinned to a single physical core via timeslice donation
//!    (`cross_core_migrations == 0`). Large payloads are automatically tiled into
//!    L1-resident strips ([`L1_TILE_BYTES`] = 16 KiB) and processed vertically across
//!    every stage so data stays cache-hot in L1d (32 KiB) / L2 (1280 KiB Tiger Lake)
//!    without spilling to DRAM.
//! 2. **Instruction TLB (iTLB) misses across core OS servers**: [`HotCodeLayoutPlanner`]
//!    ingests `sex-perf` execution counts across `sex-kernel`, `sexdisplay`, `sexfiles`,
//!    `sexnet`, `sexgpu-nv`, and `silk-shell`, packs the hottest functions into contiguous
//!    2 MiB ([`HUGE_PAGE_2M`]) `.text` huge pages, computes exact integer iTLB entry
//!    reduction (up to `512x`), and emits a deterministic linker symbol-ordering list.
//!
//! Strictly `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! and pure integer arithmetic (`+soft-float` safe).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::Write as _;

// ============================================================================
// Architecture & Cache Hierarchy Constants (Tiger Lake / x86_64)
// ============================================================================

/// Maximum number of PKU-isolated stages in a single [`FusedPipeline`].
pub const MAX_STAGES: usize = 8;

/// L1 data cache capacity per physical core (32 KiB).
pub const L1D_CACHE_BYTES: usize = 32 * 1024;

/// L2 unified cache capacity per physical core (1280 KiB, Intel Tiger Lake).
pub const L2_CACHE_BYTES: usize = 1280 * 1024;

/// Default L1-resident tile strip size (16 KiB), leaving 16 KiB of L1d headroom
/// for stage scratchpad, ring descriptors, and stack frames.
pub const L1_TILE_BYTES: usize = 16_384;

/// CPU cache line size in bytes (64 B).
pub const CACHE_LINE_BYTES: usize = 64;

/// Maximum valid x86_64 MPK / PKU protection key index (keys `0..=15`).
pub const MAX_PKU_DOMAIN: u8 = 15;

/// Standard 4 KiB base instruction page size.
pub const PAGE_SIZE_4K: usize = 4_096;

/// x86_64 2 MiB instruction huge-page size (`2_097_152` bytes).
pub const HUGE_PAGE_2M: usize = 2_097_152;

/// Number of 4 KiB pages covered by a single 2 MiB huge page (`512`).
pub const PAGES_PER_HUGE_PAGE: u64 = (HUGE_PAGE_2M / PAGE_SIZE_4K) as u64;

// ============================================================================
// Part 1: L1/L2-Hot Fused Data-Plane Pipeline Executor
// ============================================================================

/// Functional role of a PKU-isolated data-plane stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageKind {
    /// VFS page-cache lookup / copy-on-write staging (`sexfiles`).
    VfsCache,
    /// Authenticated encryption / decryption (AEAD ChaCha20-Poly1305 / AES-GCM).
    AeadCrypto,
    /// Zstandard block compression / decompression.
    ZstdCompress,
    /// Real-time audio EQ and multi-stream mixing.
    AudioEqMix,
    /// Compositor damage-region alpha blending (`sexdisplay`).
    DamageBlend,
    /// NVMe submission queue doorbell & DMA descriptor commit.
    NvmeSubmit,
}

/// Fine-grained capability bitmask enforced across pipeline stages.
///
/// Capabilities are strictly attenuated (non-amplifying): stage `i` may only hold
/// a subset of the capabilities held by stage `i - 1` (and stage `0` must be a
/// subset of the pipeline's `root_caps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CapabilitySet(u64);

impl CapabilitySet {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const VFS: Self = Self(1 << 2);
    pub const CRYPTO: Self = Self(1 << 3);
    pub const COMPRESS: Self = Self(1 << 4);
    pub const AUDIO: Self = Self(1 << 5);
    pub const DISPLAY: Self = Self(1 << 6);
    pub const NVME_SUBMIT: Self = Self(1 << 7);
    pub const ALL: Self = Self(0xFF);

    /// Creates a capability set from a raw bitmask.
    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the raw capability bitmask.
    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns the union of two capability sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two capability sets.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `true` if `self` contains all capability bits in `required`.
    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns `true` if every capability bit in `self` is also present in `superset`.
    #[inline]
    pub const fn is_subset_of(self, superset: Self) -> bool {
        (self.0 & !superset.0) == 0
    }

    /// Returns the bits present in `self` that are NOT present in `allowed`.
    #[inline]
    pub const fn excess_over(self, allowed: Self) -> Self {
        Self(self.0 & !allowed.0)
    }
}

/// Cache hierarchy tier achieved for a tile-stage execution step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheTier {
    /// Working set fits entirely within 32 KiB L1d.
    L1d,
    /// Working set exceeds L1d but fits within 1280 KiB Tiger Lake L2.
    L2,
    /// Working set exceeds L2 and spills to LLC / DRAM.
    DramSpill,
}

/// Configuration for a single stage inside a [`FusedPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineStage {
    /// Data-plane stage kind.
    pub kind: StageKind,
    /// x86_64 PKU protection key (`0..=15`) isolating this stage's memory domain.
    pub pku_domain: u8,
    /// Capabilities delegated to this stage (must be non-amplifying).
    pub caps: CapabilitySet,
    /// Scratchpad / state working-set footprint in bytes used by this stage.
    pub scratch_bytes: usize,
    /// Human-readable static stage label.
    pub label: &'static str,
}

impl PipelineStage {
    /// Creates a new stage specification.
    pub const fn new(
        kind: StageKind,
        pku_domain: u8,
        caps: CapabilitySet,
        scratch_bytes: usize,
        label: &'static str,
    ) -> Self {
        Self {
            kind,
            pku_domain,
            caps,
            scratch_bytes,
            label,
        }
    }
}

/// Execution context passed to each stage invocation on an L1-resident tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageContext {
    /// Zero-based tile index within the current payload.
    pub tile_index: usize,
    /// Total number of tiles in the current payload.
    pub total_tiles: usize,
    /// Byte offset of this tile from the start of the payload.
    pub tile_offset: usize,
    /// Zero-based stage index within the pipeline.
    pub stage_index: usize,
    /// Stage functional kind.
    pub kind: StageKind,
    /// Active PKU protection domain for this stage.
    pub pku_domain: u8,
    /// Capabilities granted to this stage.
    pub caps: CapabilitySet,
    /// Physical CPU core pinned for this pipeline's timeslice donation chain.
    pub pinned_core: u32,
}

/// Error returned by an individual stage handler, triggering immediate fail-closed abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageError {
    /// Authentication tag or checksum verification failed.
    AuthFailed,
    /// Compressed or structured input stream is malformed.
    CorruptPayload,
    /// Stage lacked a required capability at runtime.
    MissingCapability(CapabilitySet),
    /// Device submission queue is full or hardware reported an I/O fault.
    DeviceFault(u32),
    /// Stage-specific numeric error code.
    Custom(u32),
}

/// Errors returned by [`FusedPipeline`] construction or execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineError {
    /// Attempted to add more than [`MAX_STAGES`] stages.
    TooManyStages { max: usize },
    /// PKU domain exceeded [`MAX_PKU_DOMAIN`] (`15`).
    InvalidPkuDomain { domain: u8, max: u8 },
    /// Stage attempted to amplify capabilities beyond its predecessor or root ceiling.
    CapabilityAmplification {
        stage_index: usize,
        attempted: CapabilitySet,
        allowed: CapabilitySet,
        excess: CapabilitySet,
    },
    /// Pipeline has zero stages registered.
    EmptyPipeline,
    /// Configured tile size was zero.
    InvalidTileSize,
    /// A core migration was observed, violating the zero cross-core migration invariant.
    CoreMigrationViolation {
        expected_core: u32,
        observed_core: u32,
        tile_index: usize,
        stage_index: usize,
    },
    /// A stage returned an error; execution aborted fail-closed immediately.
    StageAborted {
        tile_index: usize,
        stage_index: usize,
        kind: StageKind,
        error: StageError,
        completed_tiles: usize,
        completed_stage_steps: usize,
    },
}

/// Telemetry and invariant report produced by a successful [`FusedPipeline`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineReport {
    /// Physical core on which every stage executed via timeslice donation.
    pub pinned_core: u32,
    /// Total payload bytes processed across the pipeline.
    pub total_bytes: usize,
    /// Effective tile strip size in bytes chosen to maintain cache residency.
    pub effective_tile_bytes: usize,
    /// Total number of tiles processed.
    pub tiles_processed: usize,
    /// Total stage invocations (`tiles_processed * stage_count`).
    pub total_stage_steps: usize,
    /// Same-core timeslice-donation handoffs between consecutive stages.
    pub same_core_handoffs: u64,
    /// Cross-core migrations observed (invariant: always `0` on success).
    pub cross_core_migrations: u64,
    /// Number of PKU protection-key (`WRPKRU`) domain switches performed.
    pub pku_switches: u64,
    /// Peak working-set footprint (`tile_len + stage.scratch_bytes`) observed in bytes.
    pub peak_working_set_bytes: usize,
    /// Number of tile-stage steps whose working set fit in 32 KiB L1d.
    pub l1_resident_steps: u64,
    /// Number of tile-stage steps whose working set spilled L1d but fit in 1280 KiB L2.
    pub l2_resident_steps: u64,
    /// Number of tile-stage steps whose working set exceeded L2 (DRAM spill).
    pub dram_spill_steps: u64,
    /// Estimated inter-stage DRAM spill traffic avoided compared to unfused full-buffer hops.
    pub dram_spills_avoided_bytes: u64,
}

/// L1/L2 cache-hot fused data-plane pipeline executor.
///
/// Chains up to [`MAX_STAGES`] PKU-isolated stages pinned to a single physical core
/// (`pinned_core`) using timeslice donation. Large buffers are automatically tiled into
/// L1-resident strips so every stage processes each strip while it remains hot in L1d/L2.
#[derive(Debug, Clone)]
pub struct FusedPipeline {
    pinned_core: u32,
    root_caps: CapabilitySet,
    configured_tile_bytes: usize,
    scrub_on_abort: bool,
    stages: Vec<PipelineStage>,
    total_runs: u64,
    aborted_runs: u64,
}

impl FusedPipeline {
    /// Creates a new fused pipeline pinned to `pinned_core` with `root_caps` as the
    /// maximum capability ceiling. Uses [`L1_TILE_BYTES`] (16 KiB) as the default tile size.
    pub fn new(pinned_core: u32, root_caps: CapabilitySet) -> Self {
        Self {
            pinned_core,
            root_caps,
            configured_tile_bytes: L1_TILE_BYTES,
            scrub_on_abort: true,
            stages: Vec::with_capacity(MAX_STAGES),
            total_runs: 0,
            aborted_runs: 0,
        }
    }

    /// Overrides the target tile strip size (capped automatically to maintain L1 residency
    /// whenever stage scratchpad allows).
    pub fn with_tile_bytes(mut self, tile_bytes: usize) -> Result<Self, PipelineError> {
        if tile_bytes == 0 {
            return Err(PipelineError::InvalidTileSize);
        }
        self.configured_tile_bytes = tile_bytes;
        Ok(self)
    }

    /// Configures whether the currently active tile is zeroized on fail-closed stage abort.
    /// Enabled by default.
    pub fn with_scrub_on_abort(mut self, scrub: bool) -> Self {
        self.scrub_on_abort = scrub;
        self
    }

    /// Returns the pinned physical core ID.
    #[inline]
    pub fn pinned_core(&self) -> u32 {
        self.pinned_core
    }

    /// Returns the root capability ceiling.
    #[inline]
    pub fn root_caps(&self) -> CapabilitySet {
        self.root_caps
    }

    /// Returns the currently registered stages.
    #[inline]
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }

    /// Returns the number of completed + aborted executions attempted on this pipeline.
    #[inline]
    pub fn total_runs(&self) -> u64 {
        self.total_runs
    }

    /// Returns the number of executions that aborted fail-closed due to a stage error.
    #[inline]
    pub fn aborted_runs(&self) -> u64 {
        self.aborted_runs
    }

    /// Appends a PKU-isolated stage to the pipeline, enforcing:
    /// - `stages.len() < MAX_STAGES`
    /// - `stage.pku_domain <= MAX_PKU_DOMAIN`
    /// - Strict capability non-amplification (`stage.caps ⊆ prev_caps ⊆ root_caps`).
    pub fn add_stage(&mut self, stage: PipelineStage) -> Result<usize, PipelineError> {
        let stage_index = self.stages.len();
        if stage_index >= MAX_STAGES {
            return Err(PipelineError::TooManyStages { max: MAX_STAGES });
        }
        if stage.pku_domain > MAX_PKU_DOMAIN {
            return Err(PipelineError::InvalidPkuDomain {
                domain: stage.pku_domain,
                max: MAX_PKU_DOMAIN,
            });
        }

        let allowed = match self.stages.last() {
            Some(prev) => prev.caps,
            None => self.root_caps,
        };
        if !stage.caps.is_subset_of(allowed) {
            return Err(PipelineError::CapabilityAmplification {
                stage_index,
                attempted: stage.caps,
                allowed,
                excess: stage.caps.excess_over(allowed),
            });
        }

        self.stages.push(stage);
        Ok(stage_index)
    }

    /// Computes the effective tile strip size in bytes for the currently registered stages.
    ///
    /// Automatically shrinks the tile size (aligned down to [`CACHE_LINE_BYTES`], minimum
    /// [`CACHE_LINE_BYTES`]) if `configured_tile_bytes + max_scratch > L1D_CACHE_BYTES`
    /// and `max_scratch + CACHE_LINE_BYTES <= L1D_CACHE_BYTES`, keeping data 100% L1d-hot.
    pub fn compute_effective_tile_bytes(&self) -> usize {
        let max_scratch = self
            .stages
            .iter()
            .map(|s| s.scratch_bytes)
            .max()
            .unwrap_or(0);

        let base_tile = self.configured_tile_bytes.min(L1_TILE_BYTES).max(1);
        if base_tile.saturating_add(max_scratch) <= L1D_CACHE_BYTES {
            return base_tile;
        }

        // If scratch fits inside L1d with room for at least one cache line, shrink tile to fit L1d.
        if max_scratch.saturating_add(CACHE_LINE_BYTES) <= L1D_CACHE_BYTES {
            let available = L1D_CACHE_BYTES - max_scratch;
            let aligned = (available / CACHE_LINE_BYTES) * CACHE_LINE_BYTES;
            return aligned.max(CACHE_LINE_BYTES).min(base_tile);
        }

        // Otherwise stage scratch itself requires L2 residency; keep base L1 tile size.
        base_tile
    }

    /// Classifies a working-set footprint into L1d, L2, or DRAM spill.
    #[inline]
    pub const fn classify_working_set(working_set_bytes: usize) -> CacheTier {
        if working_set_bytes <= L1D_CACHE_BYTES {
            CacheTier::L1d
        } else if working_set_bytes <= L2_CACHE_BYTES {
            CacheTier::L2
        } else {
            CacheTier::DramSpill
        }
    }

    /// Executes the fused pipeline over `payload` using `handler` for each `(StageContext, tile)`.
    ///
    /// Assumes the scheduler honors timeslice donation on `self.pinned_core`. For explicit
    /// core-observation verification, use [`Self::execute_with_core_probe`].
    pub fn execute_with<F>(
        &mut self,
        payload: &mut [u8],
        handler: F,
    ) -> Result<PipelineReport, PipelineError>
    where
        F: FnMut(&StageContext, &mut [u8]) -> Result<(), StageError>,
    {
        let pinned = self.pinned_core;
        self.execute_with_core_probe(payload, handler, |_, _| pinned)
    }

    /// Executes the fused pipeline over `payload` with both a stage `handler` and a `core_probe`
    /// callback that reports the observed physical core ID at every tile-stage handoff.
    ///
    /// If `core_probe` ever reports a core other than `self.pinned_core`, execution fails closed
    /// with [`PipelineError::CoreMigrationViolation`], preserving `cross_core_migrations == 0`.
    pub fn execute_with_core_probe<F, P>(
        &mut self,
        payload: &mut [u8],
        mut handler: F,
        mut core_probe: P,
    ) -> Result<PipelineReport, PipelineError>
    where
        F: FnMut(&StageContext, &mut [u8]) -> Result<(), StageError>,
        P: FnMut(usize, usize) -> u32,
    {
        if self.stages.is_empty() {
            return Err(PipelineError::EmptyPipeline);
        }

        self.total_runs = self.total_runs.saturating_add(1);

        let effective_tile_bytes = self.compute_effective_tile_bytes();
        let stage_count = self.stages.len();

        let mut report = PipelineReport {
            pinned_core: self.pinned_core,
            total_bytes: payload.len(),
            effective_tile_bytes,
            ..PipelineReport::default()
        };

        if payload.is_empty() {
            return Ok(report);
        }

        let total_tiles = payload.len().div_ceil(effective_tile_bytes);
        let mut active_pku_domain: Option<u8> = None;
        let mut completed_tiles: usize = 0;
        let mut completed_stage_steps: usize = 0;

        for (tile_index, tile) in payload.chunks_mut(effective_tile_bytes).enumerate() {
            let tile_offset = tile_index.saturating_mul(effective_tile_bytes);

            for (stage_index, stage) in self.stages.iter().enumerate() {
                let observed_core = core_probe(tile_index, stage_index);
                if observed_core != self.pinned_core {
                    self.aborted_runs = self.aborted_runs.saturating_add(1);
                    if self.scrub_on_abort {
                        tile.fill(0);
                    }
                    return Err(PipelineError::CoreMigrationViolation {
                        expected_core: self.pinned_core,
                        observed_core,
                        tile_index,
                        stage_index,
                    });
                }

                // Count same-core timeslice-donation handoffs between consecutive stages.
                if stage_index > 0 {
                    report.same_core_handoffs = report.same_core_handoffs.saturating_add(1);
                }

                // Count PKU protection-key transitions (WRPKRU).
                match active_pku_domain {
                    Some(prev) if prev != stage.pku_domain => {
                        report.pku_switches = report.pku_switches.saturating_add(1);
                        active_pku_domain = Some(stage.pku_domain);
                    }
                    None => {
                        report.pku_switches = report.pku_switches.saturating_add(1);
                        active_pku_domain = Some(stage.pku_domain);
                    }
                    _ => {}
                }

                // Account for working-set cache residency on this tile-stage step.
                let working_set = tile.len().saturating_add(stage.scratch_bytes);
                if working_set > report.peak_working_set_bytes {
                    report.peak_working_set_bytes = working_set;
                }
                match Self::classify_working_set(working_set) {
                    CacheTier::L1d => {
                        report.l1_resident_steps = report.l1_resident_steps.saturating_add(1);
                    }
                    CacheTier::L2 => {
                        report.l2_resident_steps = report.l2_resident_steps.saturating_add(1);
                    }
                    CacheTier::DramSpill => {
                        report.dram_spill_steps = report.dram_spill_steps.saturating_add(1);
                    }
                }

                let ctx = StageContext {
                    tile_index,
                    total_tiles,
                    tile_offset,
                    stage_index,
                    kind: stage.kind,
                    pku_domain: stage.pku_domain,
                    caps: stage.caps,
                    pinned_core: self.pinned_core,
                };

                if let Err(error) = handler(&ctx, tile) {
                    self.aborted_runs = self.aborted_runs.saturating_add(1);
                    if self.scrub_on_abort {
                        tile.fill(0);
                    }
                    return Err(PipelineError::StageAborted {
                        tile_index,
                        stage_index,
                        kind: stage.kind,
                        error,
                        completed_tiles,
                        completed_stage_steps,
                    });
                }

                completed_stage_steps = completed_stage_steps.saturating_add(1);
            }

            completed_tiles = completed_tiles.saturating_add(1);
        }

        report.tiles_processed = completed_tiles;
        report.total_stage_steps = completed_stage_steps;
        report.cross_core_migrations = 0;

        // If the full payload exceeds L2 (or L1d) and has multiple stages, an unfused
        // multi-hop pipeline would write and re-read the full payload between every
        // consecutive stage pair. Fused L1/L2 tiling avoids those inter-stage spills.
        if stage_count > 1 && report.dram_spill_steps == 0 && payload.len() > L1D_CACHE_BYTES {
            let hops = (stage_count - 1) as u64;
            // Read + write traffic avoided per inter-stage hop = 2 * payload.len().
            report.dram_spills_avoided_bytes = hops
                .saturating_mul(payload.len() as u64)
                .saturating_mul(2);
        }

        Ok(report)
    }

    /// Executes the pipeline using a deterministic built-in pure-integer kernel for each
    /// [`StageKind`], useful for self-tests and dry-run validation.
    pub fn execute_builtin(&mut self, payload: &mut [u8]) -> Result<PipelineReport, PipelineError> {
        self.execute_with(payload, builtin_stage_kernel)
    }
}

/// Deterministic, `+soft-float`-safe reference kernel for each [`StageKind`].
pub fn builtin_stage_kernel(ctx: &StageContext, tile: &mut [u8]) -> Result<(), StageError> {
    match ctx.kind {
        StageKind::VfsCache => {
            if !ctx.caps.contains(CapabilitySet::READ) {
                return Err(StageError::MissingCapability(CapabilitySet::READ));
            }
            // Touch every cache line in the tile (simulating VFS cache-line validation).
            let mut acc: u8 = 0;
            for b in tile.iter() {
                acc = acc.wrapping_add(*b);
            }
            let _ = acc;
            Ok(())
        }
        StageKind::AeadCrypto => {
            if !ctx.caps.contains(CapabilitySet::CRYPTO) {
                return Err(StageError::MissingCapability(CapabilitySet::CRYPTO));
            }
            // Lightweight deterministic stream XOR mask keyed by tile offset.
            let key_base = (ctx.tile_offset as u8).wrapping_mul(31).wrapping_add(0xA5);
            for (i, b) in tile.iter_mut().enumerate() {
                *b ^= key_base.wrapping_add(i as u8);
            }
            Ok(())
        }
        StageKind::ZstdCompress => {
            if !ctx.caps.contains(CapabilitySet::COMPRESS) {
                return Err(StageError::MissingCapability(CapabilitySet::COMPRESS));
            }
            // Deterministic byte-level delta pass (in-place, pure integer).
            let mut prev = 0u8;
            for b in tile.iter_mut() {
                let cur = *b;
                *b = cur.wrapping_sub(prev);
                prev = cur;
            }
            Ok(())
        }
        StageKind::AudioEqMix => {
            if !ctx.caps.contains(CapabilitySet::AUDIO) {
                return Err(StageError::MissingCapability(CapabilitySet::AUDIO));
            }
            // Pure integer Q0.7 attenuation (multiply by 3, shift right by 2 = 0.75x).
            for b in tile.iter_mut() {
                let v = (*b as u16).saturating_mul(3) >> 2;
                *b = v as u8;
            }
            Ok(())
        }
        StageKind::DamageBlend => {
            if !ctx.caps.contains(CapabilitySet::DISPLAY) {
                return Err(StageError::MissingCapability(CapabilitySet::DISPLAY));
            }
            // Integer 50/50 blend with a constant compositor surface value (0x80).
            for b in tile.iter_mut() {
                *b = ((*b as u16 + 0x80) >> 1) as u8;
            }
            Ok(())
        }
        StageKind::NvmeSubmit => {
            if !ctx.caps.contains(CapabilitySet::NVME_SUBMIT) {
                return Err(StageError::MissingCapability(CapabilitySet::NVME_SUBMIT));
            }
            // Compute integer checksum over submitted tile.
            let mut csum: u32 = 0;
            for b in tile.iter() {
                csum = csum.wrapping_add(*b as u32);
            }
            let _ = csum;
            Ok(())
        }
    }
}

// ============================================================================
// Part 2: Whole-OS ThinLTO + PGO & 2 MiB `.text` Huge-Page Layout Planner
// ============================================================================

/// Core SexOS binaries covered by whole-OS ThinLTO + PGO layout planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OsBinary {
    SexKernel,
    SexDisplay,
    SexFiles,
    SexNet,
    SexGpuNv,
    SilkShell,
}

impl OsBinary {
    /// Returns the canonical ELF binary name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SexKernel => "sex-kernel",
            Self::SexDisplay => "sexdisplay",
            Self::SexFiles => "sexfiles",
            Self::SexNet => "sexnet",
            Self::SexGpuNv => "sexgpu-nv",
            Self::SilkShell => "silk-shell",
        }
    }

    /// All core OS binaries in canonical order.
    pub const ALL: [Self; 6] = [
        Self::SexKernel,
        Self::SexDisplay,
        Self::SexFiles,
        Self::SexNet,
        Self::SexGpuNv,
        Self::SilkShell,
    ];
}

/// Function execution sample emitted by `sex-perf` for ThinLTO + PGO layout planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfFunctionSample {
    /// Owning core OS binary.
    pub binary: OsBinary,
    /// Mangled or canonical linker symbol name.
    pub symbol: String,
    /// Total execution / PMU sample count recorded by `sex-perf`.
    pub exec_count: u64,
    /// Compiled `.text` machine code size in bytes.
    pub code_size_bytes: u32,
    /// Required power-of-two symbol alignment in bytes (0 defaults to 16).
    pub alignment: u32,
    /// Number of hot ThinLTO cross-module callers (used as tie-breaker / affinity weight).
    pub thinlto_hot_callers: u32,
}

impl PerfFunctionSample {
    /// Convenience constructor with default 16-byte instruction alignment.
    pub fn new(
        binary: OsBinary,
        symbol: impl Into<String>,
        exec_count: u64,
        code_size_bytes: u32,
    ) -> Self {
        Self {
            binary,
            symbol: symbol.into(),
            exec_count,
            code_size_bytes,
            alignment: 16,
            thinlto_hot_callers: 0,
        }
    }

    /// Sets explicit alignment and ThinLTO hot caller count.
    pub fn with_thinlto(mut self, alignment: u32, thinlto_hot_callers: u32) -> Self {
        self.alignment = alignment;
        self.thinlto_hot_callers = thinlto_hot_callers;
        self
    }

    /// Computes pure-integer hotness density (`(exec_count * 1024) / max(code_size_bytes, 1)`).
    #[inline]
    pub fn density_score(&self) -> u128 {
        let denom = (self.code_size_bytes.max(1)) as u128;
        ((self.exec_count as u128).saturating_mul(1024)) / denom
    }
}

/// Strategy used to rank functions for 2 MiB `.text.hot` huge-page packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankingPolicy {
    /// Rank by execution density (`exec_count / code_size_bytes`) — maximizes iTLB hit rate per byte.
    ExecDensity,
    /// Rank by raw `sex-perf` execution count.
    RawExecCount,
}

/// Configuration for [`HotCodeLayoutPlanner::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutConfig {
    /// Maximum number of 2 MiB `.text.hot` huge pages to allocate.
    pub max_huge_pages: usize,
    /// Minimum `sex-perf` execution count required for a function to be eligible for `.text.hot`.
    pub min_exec_count: u64,
    /// Target hot execution coverage in basis points (`0..=10_000`; `10_000` packs all eligible
    /// functions until `max_huge_pages` is exhausted).
    pub target_hot_coverage_bps: u16,
    /// Minimum inter-function alignment in bytes (power of two, e.g. 16 or 64).
    pub inter_function_align: u32,
    /// Ranking policy for ordering hot functions.
    pub ranking: RankingPolicy,
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            max_huge_pages: 8,
            min_exec_count: 1,
            target_hot_coverage_bps: 10_000,
            inter_function_align: 16,
            ranking: RankingPolicy::ExecDensity,
        }
    }
}

/// Errors returned by [`HotCodeLayoutPlanner::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// `max_huge_pages` was zero.
    ZeroHugePageBudget,
    /// `target_hot_coverage_bps` exceeded `10_000` (100.00%).
    InvalidCoverageBps(u16),
    /// `inter_function_align` was zero or not a power of two.
    InvalidAlignment(u32),
    /// A single hot function's size exceeded [`HUGE_PAGE_2M`].
    FunctionExceedsHugePage {
        binary: OsBinary,
        symbol: String,
        code_size_bytes: u32,
    },
}

/// A function placed inside a contiguous 2 MiB `.text.hot` huge-page segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedFunction {
    pub binary: OsBinary,
    pub symbol: String,
    pub exec_count: u64,
    pub code_size_bytes: u32,
    pub alignment: u32,
    /// Byte offset within the 2 MiB huge page (`0..HUGE_PAGE_2M`).
    pub offset_in_page: usize,
    /// Zero-based 2 MiB huge-page index.
    pub huge_page_index: usize,
}

/// A single contiguous 2 MiB (`2_097_152 B`) `.text.hot` instruction huge page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HugePageSegment {
    /// Zero-based huge-page index.
    pub page_index: usize,
    /// Total bytes occupied (including internal alignment padding).
    pub used_bytes: usize,
    /// Unused tail bytes remaining in this 2 MiB huge page.
    pub remaining_bytes: usize,
    /// Sum of `exec_count` of all functions packed into this huge page (saturating).
    pub total_exec_count: u64,
    /// Functions placed contiguously in this huge page.
    pub functions: Vec<PlacedFunction>,
}

/// Target ELF code section assigned in the linker ordering list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextSection {
    /// Packed into a 2 MiB instruction huge page.
    TextHot2M,
    /// Cold / overflow function placed in standard 4 KiB `.text.cold`.
    TextCold4K,
}

/// Single entry in the deterministic linker symbol-ordering list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkerOrderEntry {
    pub binary: OsBinary,
    pub symbol: String,
    pub section: TextSection,
    pub huge_page_index: Option<usize>,
    pub offset_in_page: usize,
    pub code_size_bytes: u32,
}

/// Per-binary summary of hot `.text` placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryHotSummary {
    pub binary: OsBinary,
    pub hot_functions: usize,
    pub cold_functions: usize,
    pub hot_code_bytes: u64,
    pub hot_exec_count: u64,
    pub total_exec_count: u64,
}

/// Pure-integer iTLB entry savings and coverage report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ItlbSavingsReport {
    /// Total packed hot `.text` bytes across all allocated 2 MiB huge pages.
    pub total_hot_bytes: u64,
    /// Minimum 4 KiB iTLB entries required for the packed hot `.text` footprint
    /// (`ceil(total_hot_bytes / 4096)`).
    pub baseline_4k_pages: u64,
    /// Worst-case 4 KiB iTLB entries if every hot function were scattered on separate 4 KiB pages.
    pub scattered_4k_pages: u64,
    /// Number of 2 MiB huge-page iTLB entries actually used.
    pub huge_pages_used: u64,
    /// Exact iTLB entries saved (`baseline_4k_pages - huge_pages_used`).
    pub itlb_entries_saved: u64,
    /// Integer reduction factor scaled by 100 (e.g., `51_200` == `512.00x`).
    pub reduction_factor_x100: u64,
    /// Floored integer reduction factor (`baseline_4k_pages / huge_pages_used`, up to `512`).
    pub reduction_factor_floor: u64,
    /// Total execution counts covered by 2 MiB huge pages (saturating).
    pub covered_exec_count: u64,
    /// Total execution counts across all sampled functions (saturating).
    pub total_exec_count: u64,
    /// Execution coverage in basis points (`0..=10_000`, pure `u128` integer math).
    pub hot_exec_coverage_bps: u16,
}

/// Complete output of [`HotCodeLayoutPlanner::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeLayoutPlan {
    pub hot_segments: Vec<HugePageSegment>,
    pub cold_functions: Vec<PerfFunctionSample>,
    pub linker_order_list: Vec<LinkerOrderEntry>,
    pub itlb_stats: ItlbSavingsReport,
    pub per_binary_summary: Vec<BinaryHotSummary>,
}

impl CodeLayoutPlan {
    /// Renders an LLD-compatible `--symbol-ordering-file` listing for a specific binary,
    /// or all binaries when `filter_binary` is `None`.
    pub fn render_linker_order_file(&self, filter_binary: Option<OsBinary>) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# SexOS Whole-OS ThinLTO + PGO 2 MiB .text.hot Linker Order");
        let _ = writeln!(
            out,
            "# huge_pages_2m={} baseline_4k={} saved_itlb={} reduction={}x ({}.{:02}x)",
            self.itlb_stats.huge_pages_used,
            self.itlb_stats.baseline_4k_pages,
            self.itlb_stats.itlb_entries_saved,
            self.itlb_stats.reduction_factor_floor,
            self.itlb_stats.reduction_factor_x100 / 100,
            self.itlb_stats.reduction_factor_x100 % 100,
        );
        for entry in &self.linker_order_list {
            if let Some(bin) = filter_binary {
                if entry.binary != bin {
                    continue;
                }
            }
            match entry.section {
                TextSection::TextHot2M => {
                    let page = entry.huge_page_index.unwrap_or(0);
                    let _ = writeln!(
                        out,
                        "{} # {} .text.hot page={} off=0x{:x} size={}",
                        entry.symbol,
                        entry.binary.as_str(),
                        page,
                        entry.offset_in_page,
                        entry.code_size_bytes,
                    );
                }
                TextSection::TextCold4K => {
                    let _ = writeln!(
                        out,
                        "{} # {} .text.cold size={}",
                        entry.symbol,
                        entry.binary.as_str(),
                        entry.code_size_bytes,
                    );
                }
            }
        }
        out
    }
}

/// Whole-OS ThinLTO + PGO 2 MiB `.text` huge-page layout planner.
#[derive(Debug, Clone, Default)]
pub struct HotCodeLayoutPlanner {
    /// Deduplicated samples keyed by `(OsBinary, symbol)`.
    samples: BTreeMap<(OsBinary, String), PerfFunctionSample>,
}

impl HotCodeLayoutPlanner {
    /// Creates an empty layout planner.
    pub fn new() -> Self {
        Self {
            samples: BTreeMap::new(),
        }
    }

    /// Returns the number of distinct `(binary, symbol)` records ingested.
    #[inline]
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Records a single `sex-perf` function sample. Duplicate `(binary, symbol)` entries
    /// are aggregated using saturating addition on `exec_count`.
    pub fn record_sample(&mut self, sample: PerfFunctionSample) {
        let key = (sample.binary, sample.symbol.clone());
        match self.samples.get_mut(&key) {
            Some(existing) => {
                existing.exec_count = existing.exec_count.saturating_add(sample.exec_count);
                if sample.code_size_bytes > existing.code_size_bytes {
                    existing.code_size_bytes = sample.code_size_bytes;
                }
                if sample.alignment > existing.alignment {
                    existing.alignment = sample.alignment;
                }
                existing.thinlto_hot_callers = existing
                    .thinlto_hot_callers
                    .saturating_add(sample.thinlto_hot_callers);
            }
            None => {
                self.samples.insert(key, sample);
            }
        }
    }

    /// Records multiple `sex-perf` samples.
    pub fn record_samples<I>(&mut self, samples: I)
    where
        I: IntoIterator<Item = PerfFunctionSample>,
    {
        for sample in samples {
            self.record_sample(sample);
        }
    }

    /// Produces a deterministic 2 MiB `.text.hot` huge-page layout plan and iTLB savings report.
    pub fn plan(&self, config: LayoutConfig) -> Result<CodeLayoutPlan, LayoutError> {
        if config.max_huge_pages == 0 {
            return Err(LayoutError::ZeroHugePageBudget);
        }
        if config.target_hot_coverage_bps > 10_000 {
            return Err(LayoutError::InvalidCoverageBps(
                config.target_hot_coverage_bps,
            ));
        }
        if config.inter_function_align == 0 || !config.inter_function_align.is_power_of_two() {
            return Err(LayoutError::InvalidAlignment(config.inter_function_align));
        }

        let mut all_samples: Vec<PerfFunctionSample> = self.samples.values().cloned().collect();
        let total_exec_u128: u128 = all_samples
            .iter()
            .fold(0u128, |acc, s| acc.saturating_add(s.exec_count as u128));

        // Sort deterministically according to ranking policy.
        all_samples.sort_by(|a, b| compare_samples(a, b, config.ranking));

        let target_exec_u128: u128 = if config.target_hot_coverage_bps == 10_000 {
            u128::MAX
        } else {
            // ceil(total_exec * bps / 10_000)
            total_exec_u128
                .saturating_mul(config.target_hot_coverage_bps as u128)
                .saturating_add(9_999)
                / 10_000
        };

        let mut hot_segments: Vec<HugePageSegment> = Vec::new();
        let mut cold_functions: Vec<PerfFunctionSample> = Vec::new();
        let mut linker_order_list: Vec<LinkerOrderEntry> = Vec::with_capacity(all_samples.len());
        let mut covered_exec_u128: u128 = 0;
        let mut scattered_4k_pages: u64 = 0;

        for sample in all_samples {
            if sample.code_size_bytes as usize > HUGE_PAGE_2M {
                return Err(LayoutError::FunctionExceedsHugePage {
                    binary: sample.binary,
                    symbol: sample.symbol,
                    code_size_bytes: sample.code_size_bytes,
                });
            }

            let eligible = sample.code_size_bytes > 0
                && sample.exec_count >= config.min_exec_count
                && (config.target_hot_coverage_bps == 10_000
                    || covered_exec_u128 < target_exec_u128);

            if !eligible {
                cold_functions.push(sample);
                continue;
            }

            let fn_align = sanitize_align(sample.alignment, config.inter_function_align);
            let fn_size = sample.code_size_bytes as usize;

            // Try placing in the current (last) huge page; otherwise open a new one if budget allows.
            let placed = try_place_in_segments(
                &mut hot_segments,
                config.max_huge_pages,
                &sample,
                fn_size,
                fn_align,
            );

            if let Some(pf) = placed {
                covered_exec_u128 = covered_exec_u128.saturating_add(pf.exec_count as u128);
                let fn_4k = (pf.code_size_bytes as u64).div_ceil(PAGE_SIZE_4K as u64);
                scattered_4k_pages = scattered_4k_pages.saturating_add(fn_4k);
                linker_order_list.push(LinkerOrderEntry {
                    binary: pf.binary,
                    symbol: pf.symbol,
                    section: TextSection::TextHot2M,
                    huge_page_index: Some(pf.huge_page_index),
                    offset_in_page: pf.offset_in_page,
                    code_size_bytes: pf.code_size_bytes,
                });
            } else {
                cold_functions.push(sample);
            }
        }

        // Append cold functions to the linker order list after all `.text.hot` entries.
        for cold in &cold_functions {
            linker_order_list.push(LinkerOrderEntry {
                binary: cold.binary,
                symbol: cold.symbol.clone(),
                section: TextSection::TextCold4K,
                huge_page_index: None,
                offset_in_page: 0,
                code_size_bytes: cold.code_size_bytes,
            });
        }

        // Compute exact iTLB savings using pure integer math.
        let total_hot_bytes: u64 = hot_segments
            .iter()
            .fold(0u64, |acc, seg| acc.saturating_add(seg.used_bytes as u64));
        let baseline_4k_pages: u64 = total_hot_bytes.div_ceil(PAGE_SIZE_4K as u64);
        let huge_pages_used: u64 = hot_segments.len() as u64;
        let itlb_entries_saved: u64 = baseline_4k_pages.saturating_sub(huge_pages_used);

        let (reduction_factor_floor, reduction_factor_x100) = if huge_pages_used > 0 {
            let floor = baseline_4k_pages / huge_pages_used;
            let x100 = ((baseline_4k_pages as u128).saturating_mul(100) / (huge_pages_used as u128))
                .min(u64::MAX as u128) as u64;
            (floor, x100)
        } else {
            (0, 0)
        };

        let hot_exec_coverage_bps: u16 = if total_exec_u128 > 0 {
            let bps = covered_exec_u128.saturating_mul(10_000) / total_exec_u128;
            bps.min(10_000) as u16
        } else {
            0
        };

        let itlb_stats = ItlbSavingsReport {
            total_hot_bytes,
            baseline_4k_pages,
            scattered_4k_pages,
            huge_pages_used,
            itlb_entries_saved,
            reduction_factor_x100,
            reduction_factor_floor,
            covered_exec_count: covered_exec_u128.min(u64::MAX as u128) as u64,
            total_exec_count: total_exec_u128.min(u64::MAX as u128) as u64,
            hot_exec_coverage_bps,
        };

        let per_binary_summary = build_per_binary_summary(&hot_segments, &cold_functions);

        Ok(CodeLayoutPlan {
            hot_segments,
            cold_functions,
            linker_order_list,
            itlb_stats,
            per_binary_summary,
        })
    }
}

fn sanitize_align(sample_align: u32, min_align: u32) -> usize {
    let valid_sample = if sample_align > 0 && sample_align.is_power_of_two() {
        sample_align
    } else {
        16
    };
    valid_sample.max(min_align).min(PAGE_SIZE_4K as u32) as usize
}

#[inline]
fn align_up(offset: usize, align: usize) -> Option<usize> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    offset.checked_add(mask).map(|v| v & !mask)
}

fn compare_samples(
    a: &PerfFunctionSample,
    b: &PerfFunctionSample,
    policy: RankingPolicy,
) -> Ordering {
    let primary = match policy {
        RankingPolicy::ExecDensity => b.density_score().cmp(&a.density_score()),
        RankingPolicy::RawExecCount => b.exec_count.cmp(&a.exec_count),
    };
    primary
        .then_with(|| b.exec_count.cmp(&a.exec_count))
        .then_with(|| b.thinlto_hot_callers.cmp(&a.thinlto_hot_callers))
        .then_with(|| a.binary.cmp(&b.binary))
        .then_with(|| a.symbol.cmp(&b.symbol))
}

fn try_place_in_segments(
    segments: &mut Vec<HugePageSegment>,
    max_huge_pages: usize,
    sample: &PerfFunctionSample,
    fn_size: usize,
    fn_align: usize,
) -> Option<PlacedFunction> {
    // Attempt placement in the active (last) 2 MiB huge page first.
    if let Some(seg) = segments.last_mut() {
        if let Some(aligned_off) = align_up(seg.used_bytes, fn_align) {
            if let Some(end_off) = aligned_off.checked_add(fn_size) {
                if end_off <= HUGE_PAGE_2M {
                    let placed = PlacedFunction {
                        binary: sample.binary,
                        symbol: sample.symbol.clone(),
                        exec_count: sample.exec_count,
                        code_size_bytes: sample.code_size_bytes,
                        alignment: fn_align as u32,
                        offset_in_page: aligned_off,
                        huge_page_index: seg.page_index,
                    };
                    seg.used_bytes = end_off;
                    seg.remaining_bytes = HUGE_PAGE_2M - end_off;
                    seg.total_exec_count = seg.total_exec_count.saturating_add(sample.exec_count);
                    seg.functions.push(placed.clone());
                    return Some(placed);
                }
            }
        }
    }

    // Need a fresh 2 MiB huge page; check budget.
    if segments.len() >= max_huge_pages {
        return None;
    }

    let page_index = segments.len();
    let placed = PlacedFunction {
        binary: sample.binary,
        symbol: sample.symbol.clone(),
        exec_count: sample.exec_count,
        code_size_bytes: sample.code_size_bytes,
        alignment: fn_align as u32,
        offset_in_page: 0,
        huge_page_index: page_index,
    };
    let seg = HugePageSegment {
        page_index,
        used_bytes: fn_size,
        remaining_bytes: HUGE_PAGE_2M - fn_size,
        total_exec_count: sample.exec_count,
        functions: alloc::vec![placed.clone()],
    };
    segments.push(seg);
    Some(placed)
}

fn build_per_binary_summary(
    hot_segments: &[HugePageSegment],
    cold_functions: &[PerfFunctionSample],
) -> Vec<BinaryHotSummary> {
    let mut summaries: Vec<BinaryHotSummary> = OsBinary::ALL
        .iter()
        .map(|&binary| BinaryHotSummary {
            binary,
            hot_functions: 0,
            cold_functions: 0,
            hot_code_bytes: 0,
            hot_exec_count: 0,
            total_exec_count: 0,
        })
        .collect();

    let idx_of = |bin: OsBinary| -> usize {
        match bin {
            OsBinary::SexKernel => 0,
            OsBinary::SexDisplay => 1,
            OsBinary::SexFiles => 2,
            OsBinary::SexNet => 3,
            OsBinary::SexGpuNv => 4,
            OsBinary::SilkShell => 5,
        }
    };

    for seg in hot_segments {
        for pf in &seg.functions {
            let s = &mut summaries[idx_of(pf.binary)];
            s.hot_functions = s.hot_functions.saturating_add(1);
            s.hot_code_bytes = s.hot_code_bytes.saturating_add(pf.code_size_bytes as u64);
            s.hot_exec_count = s.hot_exec_count.saturating_add(pf.exec_count);
            s.total_exec_count = s.total_exec_count.saturating_add(pf.exec_count);
        }
    }

    for cold in cold_functions {
        let s = &mut summaries[idx_of(cold.binary)];
        s.cold_functions = s.cold_functions.saturating_add(1);
        s.total_exec_count = s.total_exec_count.saturating_add(cold.exec_count);
    }

    summaries
}

/// Formats a human-readable summary string for a [`PipelineReport`] (pure integer).
pub fn format_pipeline_summary(report: &PipelineReport) -> String {
    format!(
        "core={} bytes={} tile={} tiles={} handoffs={} migrations={} pku_sw={} peak_ws={}B l1={} l2={} spill={}",
        report.pinned_core,
        report.total_bytes,
        report.effective_tile_bytes,
        report.tiles_processed,
        report.same_core_handoffs,
        report.cross_core_migrations,
        report.pku_switches,
        report.peak_working_set_bytes,
        report.l1_resident_steps,
        report.l2_resident_steps,
        report.dram_spill_steps,
    )
}

/// Helper to create a `String` from `&str` without importing `ToString` at call sites.
#[inline]
pub fn sym(name: &str) -> String {
    name.to_string()
}

// ============================================================================
// Unit Tests (20+ tests covering L1-tiled execution, invariants, PGO & 2 MiB)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn storage_root_caps() -> CapabilitySet {
        CapabilitySet::READ
            .union(CapabilitySet::WRITE)
            .union(CapabilitySet::VFS)
            .union(CapabilitySet::CRYPTO)
            .union(CapabilitySet::COMPRESS)
            .union(CapabilitySet::NVME_SUBMIT)
    }

    #[test]
    fn test_four_stage_storage_l1_tiled_execution() {
        // App -> VFS -> Compress -> Crypto -> NVMe (4 stages) over 128 KiB buffer
        let root = storage_root_caps();
        let mut pipe = FusedPipeline::new(3, root);

        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            1,
            root,
            4_096,
            "vfs-cache",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::ZstdCompress,
            2,
            CapabilitySet::READ
                .union(CapabilitySet::COMPRESS)
                .union(CapabilitySet::CRYPTO)
                .union(CapabilitySet::NVME_SUBMIT),
            8_192,
            "zstd-compress",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::AeadCrypto,
            3,
            CapabilitySet::CRYPTO.union(CapabilitySet::NVME_SUBMIT),
            4_096,
            "aead-crypto",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::NvmeSubmit,
            4,
            CapabilitySet::NVME_SUBMIT,
            2_048,
            "nvme-submit",
        ))
        .unwrap();

        let mut payload = vec![0x5Au8; 128 * 1024]; // 8 x 16 KiB L1 tiles
        let report = pipe.execute_builtin(&mut payload).unwrap();

        assert_eq!(report.pinned_core, 3);
        assert_eq!(report.total_bytes, 128 * 1024);
        assert_eq!(report.effective_tile_bytes, L1_TILE_BYTES);
        assert_eq!(report.tiles_processed, 8);
        assert_eq!(report.total_stage_steps, 32);
        // 3 inter-stage handoffs per tile * 8 tiles = 24 same-core handoffs
        assert_eq!(report.same_core_handoffs, 24);
        assert_eq!(report.cross_core_migrations, 0);
        // All 32 steps stay 100% L1d-resident (16 KiB + max 8 KiB = 24 KiB <= 32 KiB)
        assert_eq!(report.peak_working_set_bytes, L1_TILE_BYTES + 8_192);
        assert_eq!(report.l1_resident_steps, 32);
        assert_eq!(report.l2_resident_steps, 0);
        assert_eq!(report.dram_spill_steps, 0);
        // 3 inter-stage hops * 128 KiB * 2 (R+W) avoided
        assert_eq!(report.dram_spills_avoided_bytes, 3 * (128 * 1024) * 2);
        assert!(!format_pipeline_summary(&report).is_empty());
    }

    #[test]
    fn test_vertical_tile_order_stays_cache_hot() {
        // Verify each tile completes ALL stages before the next tile starts.
        let caps = CapabilitySet::READ.union(CapabilitySet::DISPLAY);
        let mut pipe = FusedPipeline::new(1, caps);
        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            1,
            caps,
            2_048,
            "video-decode",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::DamageBlend,
            2,
            CapabilitySet::DISPLAY,
            4_096,
            "damage-blend",
        ))
        .unwrap();

        let mut payload = vec![0x11u8; L1_TILE_BYTES * 3];
        let mut trace: Vec<(usize, usize)> = Vec::new();
        let report = pipe
            .execute_with(&mut payload, |ctx, _tile| {
                trace.push((ctx.tile_index, ctx.stage_index));
                Ok(())
            })
            .unwrap();

        assert_eq!(
            trace,
            vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
        );
        assert_eq!(report.cross_core_migrations, 0);
        assert_eq!(report.same_core_handoffs, 3);
    }

    #[test]
    fn test_zero_cross_core_migration_violation_fails_closed() {
        let caps = CapabilitySet::READ.union(CapabilitySet::CRYPTO);
        let mut pipe = FusedPipeline::new(5, caps);
        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            1,
            caps,
            1_024,
            "vfs",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::AeadCrypto,
            2,
            CapabilitySet::CRYPTO,
            1_024,
            "crypto",
        ))
        .unwrap();

        let mut payload = vec![0xCCu8; L1_TILE_BYTES * 2];
        let err = pipe
            .execute_with_core_probe(
                &mut payload,
                |_ctx, _tile| Ok(()),
                |tile_idx, stage_idx| {
                    // Simulate illegal scheduler migration on tile 1, stage 1
                    if tile_idx == 1 && stage_idx == 1 {
                        6
                    } else {
                        5
                    }
                },
            )
            .unwrap_err();

        assert_eq!(
            err,
            PipelineError::CoreMigrationViolation {
                expected_core: 5,
                observed_core: 6,
                tile_index: 1,
                stage_index: 1,
            }
        );
        assert_eq!(pipe.aborted_runs(), 1);
        // Active tile (tile 1) must be scrubbed fail-closed.
        assert!(payload[L1_TILE_BYTES..].iter().all(|&b| b == 0));
    }

    #[test]
    fn test_capability_non_amplification_refuses_root_exceed() {
        let root = CapabilitySet::READ.union(CapabilitySet::VFS);
        let mut pipe = FusedPipeline::new(0, root);

        let attempted = root.union(CapabilitySet::NVME_SUBMIT);
        let err = pipe
            .add_stage(PipelineStage::new(
                StageKind::VfsCache,
                1,
                attempted,
                1_024,
                "escalated-vfs",
            ))
            .unwrap_err();

        assert_eq!(
            err,
            PipelineError::CapabilityAmplification {
                stage_index: 0,
                attempted,
                allowed: root,
                excess: CapabilitySet::NVME_SUBMIT,
            }
        );
        assert_eq!(pipe.stages().len(), 0);
    }

    #[test]
    fn test_capability_non_amplification_refuses_inter_stage_escalation() {
        let root = CapabilitySet::ALL;
        let mut pipe = FusedPipeline::new(0, root);

        // Stage 0 attenuates down to READ | CRYPTO
        let stage0_caps = CapabilitySet::READ.union(CapabilitySet::CRYPTO);
        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            1,
            stage0_caps,
            1_024,
            "vfs",
        ))
        .unwrap();

        // Stage 1 tries to re-acquire NVME_SUBMIT (which root had, but stage 0 dropped!)
        let attempted = CapabilitySet::CRYPTO.union(CapabilitySet::NVME_SUBMIT);
        let err = pipe
            .add_stage(PipelineStage::new(
                StageKind::NvmeSubmit,
                2,
                attempted,
                1_024,
                "nvme",
            ))
            .unwrap_err();

        assert_eq!(
            err,
            PipelineError::CapabilityAmplification {
                stage_index: 1,
                attempted,
                allowed: stage0_caps,
                excess: CapabilitySet::NVME_SUBMIT,
            }
        );
        assert_eq!(pipe.stages().len(), 1);
    }

    #[test]
    fn test_fail_closed_stage_abort_halts_immediately_and_scrubs_tile() {
        let caps = CapabilitySet::ALL;
        let mut pipe = FusedPipeline::new(2, caps);
        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            1,
            caps,
            1_024,
            "vfs",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::AeadCrypto,
            2,
            caps,
            1_024,
            "aead",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::NvmeSubmit,
            3,
            caps,
            1_024,
            "nvme",
        ))
        .unwrap();

        let mut payload = vec![0x77u8; L1_TILE_BYTES * 3];
        let mut nvme_seen_tiles: Vec<usize> = Vec::new();

        let err = pipe
            .execute_with(&mut payload, |ctx, tile| {
                if ctx.kind == StageKind::AeadCrypto && ctx.tile_index == 1 {
                    return Err(StageError::AuthFailed);
                }
                if ctx.kind == StageKind::NvmeSubmit {
                    nvme_seen_tiles.push(ctx.tile_index);
                }
                tile[0] = tile[0].wrapping_add(1);
                Ok(())
            })
            .unwrap_err();

        assert_eq!(
            err,
            PipelineError::StageAborted {
                tile_index: 1,
                stage_index: 1,
                kind: StageKind::AeadCrypto,
                error: StageError::AuthFailed,
                completed_tiles: 1,
                completed_stage_steps: 4, // 3 stages on tile 0 + stage 0 on tile 1
            }
        );
        // Tile 1 and tile 2 must NEVER reach NVMe!
        assert_eq!(nvme_seen_tiles, vec![0]);
        // Failed tile 1 is zeroized fail-closed; untouched tile 2 still has original 0x77.
        assert!(payload[L1_TILE_BYTES..L1_TILE_BYTES * 2]
            .iter()
            .all(|&b| b == 0));
        assert!(payload[L1_TILE_BYTES * 2..].iter().all(|&b| b == 0x77));
        assert_eq!(pipe.total_runs(), 1);
        assert_eq!(pipe.aborted_runs(), 1);
    }

    #[test]
    fn test_max_stages_limit_and_pku_domain_validation() {
        let mut pipe = FusedPipeline::new(0, CapabilitySet::ALL);

        // Invalid PKU domain 16 (> MAX_PKU_DOMAIN = 15) must be rejected.
        let bad_pku = pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            16,
            CapabilitySet::ALL,
            512,
            "bad-pku",
        ));
        assert_eq!(
            bad_pku,
            Err(PipelineError::InvalidPkuDomain {
                domain: 16,
                max: MAX_PKU_DOMAIN,
            })
        );

        // Register MAX_STAGES (8) valid stages.
        for i in 0..MAX_STAGES {
            pipe.add_stage(PipelineStage::new(
                StageKind::AudioEqMix,
                i as u8,
                CapabilitySet::AUDIO,
                512,
                "eq",
            ))
            .unwrap();
        }
        assert_eq!(pipe.stages().len(), MAX_STAGES);

        // 9th stage must be rejected.
        let overflow = pipe.add_stage(PipelineStage::new(
            StageKind::AudioEqMix,
            8,
            CapabilitySet::AUDIO,
            512,
            "eq-overflow",
        ));
        assert_eq!(overflow, Err(PipelineError::TooManyStages { max: MAX_STAGES }));
    }

    #[test]
    fn test_auto_tile_shrink_maintains_l1_residency_with_large_scratch() {
        // Stage scratch = 24 KiB -> L1d (32 KiB) leaves 8 KiB for tile.
        // Auto-tiler must shrink tile from 16 KiB down to 8 KiB so working set == 32 KiB (L1d)!
        let mut pipe = FusedPipeline::new(0, CapabilitySet::ALL);
        pipe.add_stage(PipelineStage::new(
            StageKind::ZstdCompress,
            1,
            CapabilitySet::COMPRESS,
            24 * 1024,
            "zstd-24k-scratch",
        ))
        .unwrap();

        assert_eq!(pipe.compute_effective_tile_bytes(), 8 * 1024);

        let mut payload = vec![0x42u8; 64 * 1024];
        let report = pipe.execute_builtin(&mut payload).unwrap();
        assert_eq!(report.effective_tile_bytes, 8 * 1024);
        assert_eq!(report.tiles_processed, 8);
        assert_eq!(report.peak_working_set_bytes, L1D_CACHE_BYTES);
        assert_eq!(report.l1_resident_steps, 8);
        assert_eq!(report.l2_resident_steps, 0);
        assert_eq!(report.dram_spill_steps, 0);
    }

    #[test]
    fn test_l2_tier_classification_when_scratch_exceeds_l1d() {
        // Stage scratch = 64 KiB (> 32 KiB L1d, <= 1280 KiB Tiger Lake L2).
        let mut pipe = FusedPipeline::new(0, CapabilitySet::ALL);
        pipe.add_stage(PipelineStage::new(
            StageKind::ZstdCompress,
            1,
            CapabilitySet::COMPRESS,
            64 * 1024,
            "zstd-64k-window",
        ))
        .unwrap();

        let mut payload = vec![0x33u8; 32 * 1024];
        let report = pipe.execute_builtin(&mut payload).unwrap();
        assert_eq!(report.effective_tile_bytes, L1_TILE_BYTES);
        assert_eq!(report.l1_resident_steps, 0);
        assert_eq!(report.l2_resident_steps, 2);
        assert_eq!(report.dram_spill_steps, 0);
    }

    #[test]
    fn test_empty_pipeline_and_empty_payload_edge_cases() {
        let mut empty_pipe = FusedPipeline::new(0, CapabilitySet::ALL);
        let mut buf = vec![1u8; 64];
        assert_eq!(
            empty_pipe.execute_builtin(&mut buf),
            Err(PipelineError::EmptyPipeline)
        );
        assert_eq!(
            FusedPipeline::new(0, CapabilitySet::ALL).with_tile_bytes(0).unwrap_err(),
            PipelineError::InvalidTileSize
        );

        empty_pipe
            .add_stage(PipelineStage::new(
                StageKind::VfsCache,
                0,
                CapabilitySet::READ,
                256,
                "vfs",
            ))
            .unwrap();
        let mut empty_buf: Vec<u8> = Vec::new();
        let report = empty_pipe.execute_builtin(&mut empty_buf).unwrap();
        assert_eq!(report.total_bytes, 0);
        assert_eq!(report.tiles_processed, 0);
        assert_eq!(report.cross_core_migrations, 0);
    }

    #[test]
    fn test_pku_switch_counting_skips_redundant_same_domain() {
        let mut pipe = FusedPipeline::new(0, CapabilitySet::ALL);
        pipe.add_stage(PipelineStage::new(
            StageKind::VfsCache,
            2,
            CapabilitySet::ALL,
            1_024,
            "s0",
        ))
        .unwrap();
        pipe.add_stage(PipelineStage::new(
            StageKind::DamageBlend,
            2, // same PKU domain as s0 -> no WRPKRU needed
            CapabilitySet::DISPLAY,
            1_024,
            "s1",
        ))
        .unwrap();

        let mut payload = vec![0x20u8; L1_TILE_BYTES];
        let report = pipe.execute_builtin(&mut payload).unwrap();
        // Initial enter into domain 2 = 1 switch; s0 -> s1 same domain = 0 additional switches.
        assert_eq!(report.pku_switches, 1);
    }

    #[test]
    fn test_hot_code_planner_exact_512x_itlb_reduction() {
        // Pack 512 functions of 4 KiB each = exactly 2 MiB (2_097_152 bytes) into 1 huge page.
        // Baseline 4 KiB pages = 512, huge pages = 1 -> exact 512x iTLB reduction!
        let mut planner = HotCodeLayoutPlanner::new();
        for i in 0..512u32 {
            let bin = OsBinary::ALL[(i as usize) % OsBinary::ALL.len()];
            planner.record_sample(PerfFunctionSample::new(
                bin,
                format!("hot_fn_{i:03}"),
                100_000 + (512 - i) as u64,
                PAGE_SIZE_4K as u32,
            ));
        }

        let plan = planner.plan(LayoutConfig::default()).unwrap();
        assert_eq!(plan.hot_segments.len(), 1);
        assert_eq!(plan.hot_segments[0].used_bytes, HUGE_PAGE_2M);
        assert_eq!(plan.hot_segments[0].remaining_bytes, 0);
        assert_eq!(plan.hot_segments[0].functions.len(), 512);
        assert_eq!(plan.cold_functions.len(), 0);

        assert_eq!(plan.itlb_stats.total_hot_bytes, HUGE_PAGE_2M as u64);
        assert_eq!(plan.itlb_stats.baseline_4k_pages, 512);
        assert_eq!(plan.itlb_stats.huge_pages_used, 1);
        assert_eq!(plan.itlb_stats.itlb_entries_saved, 511);
        assert_eq!(plan.itlb_stats.reduction_factor_floor, 512);
        assert_eq!(plan.itlb_stats.reduction_factor_x100, 51_200);
        assert_eq!(plan.itlb_stats.hot_exec_coverage_bps, 10_000);
    }

    #[test]
    fn test_hot_code_planner_all_six_core_os_binaries_and_linker_order() {
        let mut planner = HotCodeLayoutPlanner::new();
        planner.record_samples([
            PerfFunctionSample::new(OsBinary::SexKernel, "syscall_fastpath", 9_000_000, 512),
            PerfFunctionSample::new(OsBinary::SexDisplay, "compositor_damage_blit", 6_000_000, 1_024),
            PerfFunctionSample::new(OsBinary::SexFiles, "vfs_dentry_lookup", 4_500_000, 768),
            PerfFunctionSample::new(OsBinary::SexNet, "tcp_rx_gro_batch", 3_000_000, 1_024),
            PerfFunctionSample::new(OsBinary::SexGpuNv, "gsp_cmdq_submit", 2_000_000, 512),
            PerfFunctionSample::new(OsBinary::SilkShell, "silk_layout_frame", 1_500_000, 2_048),
            PerfFunctionSample::new(OsBinary::SexKernel, "cold_panic_dump", 0, 8_192),
        ]);

        let plan = planner.plan(LayoutConfig::default()).unwrap();
        assert_eq!(plan.hot_segments.len(), 1);
        assert_eq!(plan.hot_segments[0].functions.len(), 6);
        assert_eq!(plan.cold_functions.len(), 1);
        assert_eq!(plan.cold_functions[0].symbol, "cold_panic_dump");

        // Highest density function (9_000_000 / 512) must be first in the linker order list.
        assert_eq!(plan.linker_order_list[0].symbol, "syscall_fastpath");
        assert_eq!(plan.linker_order_list[0].section, TextSection::TextHot2M);
        assert_eq!(plan.linker_order_list[0].offset_in_page, 0);
        // Cold function must appear last in `.text.cold`.
        assert_eq!(
            plan.linker_order_list.last().unwrap().symbol,
            "cold_panic_dump"
        );
        assert_eq!(
            plan.linker_order_list.last().unwrap().section,
            TextSection::TextCold4K
        );

        // Verify per-binary summary covers all 6 core OS binaries.
        assert_eq!(plan.per_binary_summary.len(), 6);
        for summary in &plan.per_binary_summary {
            assert_eq!(summary.hot_functions, 1);
            assert!(summary.hot_code_bytes > 0);
        }

        // Verify LLD symbol-ordering file output.
        let order_file = plan.render_linker_order_file(None);
        assert!(order_file.contains("syscall_fastpath # sex-kernel .text.hot"));
        assert!(order_file.contains("compositor_damage_blit # sexdisplay .text.hot"));
        assert!(order_file.contains("cold_panic_dump # sex-kernel .text.cold"));

        let kernel_only = plan.render_linker_order_file(Some(OsBinary::SexKernel));
        assert!(kernel_only.contains("syscall_fastpath"));
        assert!(!kernel_only.contains("compositor_damage_blit"));
    }

    #[test]
    fn test_hot_code_planner_never_straddles_2m_boundary() {
        // Two 1.5 MiB functions cannot share one 2 MiB huge page; second must start at offset 0 of page 1.
        let mut planner = HotCodeLayoutPlanner::new();
        let size_1_5m: u32 = 1_536 * 1024;
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexGpuNv,
            "shader_jit_hot_a",
            5_000_000,
            size_1_5m,
        ));
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexGpuNv,
            "shader_jit_hot_b",
            4_000_000,
            size_1_5m,
        ));

        let plan = planner.plan(LayoutConfig::default()).unwrap();
        assert_eq!(plan.hot_segments.len(), 2);
        assert_eq!(plan.hot_segments[0].functions[0].offset_in_page, 0);
        assert_eq!(plan.hot_segments[0].used_bytes, size_1_5m as usize);
        assert_eq!(plan.hot_segments[1].functions[0].offset_in_page, 0);
        assert_eq!(plan.hot_segments[1].page_index, 1);
        assert_eq!(plan.itlb_stats.huge_pages_used, 2);
        assert_eq!(plan.itlb_stats.baseline_4k_pages, 768);
        assert_eq!(plan.itlb_stats.reduction_factor_floor, 384);
    }

    #[test]
    fn test_hot_code_planner_respects_huge_page_budget() {
        let mut planner = HotCodeLayoutPlanner::new();
        let size_1_2m: u32 = 1_200 * 1024;
        for i in 0..3u32 {
            planner.record_sample(PerfFunctionSample::new(
                OsBinary::SexFiles,
                format!("big_fn_{i}"),
                1_000_000 - i as u64 * 100,
                size_1_2m,
            ));
        }

        let cfg = LayoutConfig {
            max_huge_pages: 2,
            ..LayoutConfig::default()
        };
        let plan = planner.plan(cfg).unwrap();
        assert_eq!(plan.hot_segments.len(), 2);
        assert_eq!(plan.cold_functions.len(), 1);
        assert_eq!(plan.cold_functions[0].symbol, "big_fn_2");
    }

    #[test]
    fn test_hot_code_planner_alignment_padding_and_determinism() {
        let mut planner = HotCodeLayoutPlanner::new();
        planner.record_sample(
            PerfFunctionSample::new(OsBinary::SexKernel, "fn_a", 10_000, 100).with_thinlto(64, 5),
        );
        planner.record_sample(
            PerfFunctionSample::new(OsBinary::SexKernel, "fn_b", 10_000, 100).with_thinlto(64, 10),
        );

        let cfg = LayoutConfig {
            inter_function_align: 64,
            ..LayoutConfig::default()
        };
        let plan = planner.plan(cfg).unwrap();
        let fns = &plan.hot_segments[0].functions;
        // Same density & exec_count -> higher thinlto_hot_callers (fn_b) wins deterministically.
        assert_eq!(fns[0].symbol, "fn_b");
        assert_eq!(fns[0].offset_in_page, 0);
        // fn_a starts at align_up(100, 64) == 128.
        assert_eq!(fns[1].symbol, "fn_a");
        assert_eq!(fns[1].offset_in_page, 128);
        assert_eq!(plan.hot_segments[0].used_bytes, 228);
    }

    #[test]
    fn test_hot_code_planner_target_coverage_stops_early() {
        let mut planner = HotCodeLayoutPlanner::new();
        // fn_hot accounts for 96% of all executions; fn_warm is 4%.
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexNet,
            "fn_hot",
            96_000,
            1_024,
        ));
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexNet,
            "fn_warm",
            4_000,
            1_024,
        ));

        let cfg = LayoutConfig {
            target_hot_coverage_bps: 9_500, // 95.00%
            ..LayoutConfig::default()
        };
        let plan = planner.plan(cfg).unwrap();
        assert_eq!(plan.hot_segments[0].functions.len(), 1);
        assert_eq!(plan.hot_segments[0].functions[0].symbol, "fn_hot");
        assert_eq!(plan.cold_functions.len(), 1);
        assert_eq!(plan.itlb_stats.hot_exec_coverage_bps, 9_600);
    }

    #[test]
    fn test_hot_code_planner_sample_dedup_and_u64_max_overflow_safety() {
        let mut planner = HotCodeLayoutPlanner::new();
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexKernel,
            "irq_entry",
            u64::MAX - 10,
            256,
        ));
        // Recording duplicate symbol must saturate without panicking or wrapping.
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexKernel,
            "irq_entry",
            1_000,
            512,
        ));
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SexDisplay,
            "vblank_handler",
            u64::MAX,
            512,
        ));

        assert_eq!(planner.sample_count(), 2);
        let plan = planner.plan(LayoutConfig::default()).unwrap();
        assert_eq!(plan.hot_segments.len(), 1);
        assert_eq!(plan.hot_segments[0].functions.len(), 2);
        assert_eq!(plan.itlb_stats.covered_exec_count, u64::MAX);
        assert_eq!(plan.itlb_stats.total_exec_count, u64::MAX);
        assert_eq!(plan.itlb_stats.hot_exec_coverage_bps, 10_000);
    }

    #[test]
    fn test_hot_code_planner_validation_errors() {
        let mut planner = HotCodeLayoutPlanner::new();
        planner.record_sample(PerfFunctionSample::new(
            OsBinary::SilkShell,
            "oversized_blob",
            50_000,
            (HUGE_PAGE_2M as u32) + 64,
        ));

        assert_eq!(
            planner.plan(LayoutConfig {
                max_huge_pages: 0,
                ..LayoutConfig::default()
            }),
            Err(LayoutError::ZeroHugePageBudget)
        );
        assert_eq!(
            planner.plan(LayoutConfig {
                target_hot_coverage_bps: 10_001,
                ..LayoutConfig::default()
            }),
            Err(LayoutError::InvalidCoverageBps(10_001))
        );
        assert_eq!(
            planner.plan(LayoutConfig {
                inter_function_align: 24,
                ..LayoutConfig::default()
            }),
            Err(LayoutError::InvalidAlignment(24))
        );
        assert_eq!(
            planner.plan(LayoutConfig::default()),
            Err(LayoutError::FunctionExceedsHugePage {
                binary: OsBinary::SilkShell,
                symbol: sym("oversized_blob"),
                code_size_bytes: (HUGE_PAGE_2M as u32) + 64,
            })
        );
    }

    #[test]
    fn test_hot_code_planner_empty_planner_is_safe() {
        let planner = HotCodeLayoutPlanner::new();
        let plan = planner.plan(LayoutConfig::default()).unwrap();
        assert!(plan.hot_segments.is_empty());
        assert!(plan.cold_functions.is_empty());
        assert!(plan.linker_order_list.is_empty());
        assert_eq!(plan.itlb_stats.huge_pages_used, 0);
        assert_eq!(plan.itlb_stats.reduction_factor_floor, 0);
        assert_eq!(plan.itlb_stats.hot_exec_coverage_bps, 0);
    }
}
