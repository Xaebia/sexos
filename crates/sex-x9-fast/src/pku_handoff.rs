// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy PKU domain validation, `PKRU` mask computation, and O(1)
//! generation-revoked asset/frame arena registry (`PkuArenaRegistry`).

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use sex_pku_arena::{pkru_is_read_only, reader_pkru_mask};
use sex_pku_callgate::{
    cycles_to_ns, pkru_allows_read, pkru_allows_write, pkru_key0_write_protected,
    DEFAULT_CPU_FREQ_MHZ, NORMAL_ROUNDTRIP_CYCLES,
};
use sxp_cap::{CapError, CapToken, Rights};
use sxp_wire::compress::decompress_block;
use sxp_wire::payload::CondReadReq;
use sxp_wire::{FrameHeader, FrameView, WireError, FRAME_HEADER_LEN};

use crate::ring::RingErr;

/// PKRU Access-Disable bit (bit 0 of each 2-bit protection key field).
pub const PKU_AD_BIT: u32 = 0b01;

/// PKRU Write-Disable bit (bit 1 of each 2-bit protection key field).
pub const PKU_WD_BIT: u32 = 0b10;

/// Protection key used to seal shared read-only content-addressed arenas (`AD=0, WD=1`).
pub const SHARED_ARENA_PKU_KEY: u8 = 1;

/// Asset categories stored in the global content-addressed [`PkuArenaRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    Glb,
    Ktx2,
    Font,
    Sxui,
    Wasm,
    Sx3d,
    Sxmsh,
    Sxbv,
    Sxtex,
    Sxsk,
    Sxgs,
}

/// Result of a conditional zero-copy arena read ([`PkuArenaRegistry::cond_read_arena`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CondReadOutcome<'a> {
    /// Caller's 32-byte BLAKE3 ETag matched (`0 B` payload transferred).
    NotModified,
    /// Borrowed zero-copy slice directly out of the sealed arena.
    Hit(&'a [u8]),
}

/// Errors returned by PKU handoff, validation, and arena operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffErr {
    UnalignedFrame,
    Wire(WireError),
    Cap(CapError),
    PkuMismatch { expected: u32, got: u32 },
    ReservedKeyZero,
    KeyOutOfRange,
    GenerationRevoked,
    OutOfBounds,
    Ring(RingErr),
    InvalidStride,
    ReadOnlyArena,
    HashMismatch,
    Wd0Violation,
    PkuFault { key: u8, is_write: bool },
}

impl From<WireError> for HandoffErr {
    #[inline]
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<CapError> for HandoffErr {
    #[inline]
    fn from(err: CapError) -> Self {
        Self::Cap(err)
    }
}

impl From<RingErr> for HandoffErr {
    #[inline]
    fn from(err: RingErr) -> Self {
        Self::Ring(err)
    }
}

/// Compute the 32-bit x86_64 `PKRU` register value for `owned_key` (`1..=15`)
/// plus optional read-only shared keys given by `shared_ro_mask`.
///
/// Invariants:
/// - Key `0` is reserved for kernel / BOOT read-only data: `owned_key == 0` is
///   rejected with [`HandoffErr::ReservedKeyZero`] and `WD0 == 1` is always set.
/// - Keys `> 15` are rejected with [`HandoffErr::KeyOutOfRange`].
/// - `owned_key` gets `0b00` (read/write); keys in `shared_ro_mask` get `PKU_WD_BIT`
///   (read-only); all other keys get `PKU_AD_BIT | PKU_WD_BIT` (no access).
pub fn compute_pkru_for_domain(owned_key: u8, shared_ro_mask: u16) -> Result<u32, HandoffErr> {
    if owned_key == 0 {
        return Err(HandoffErr::ReservedKeyZero);
    }
    if owned_key > 15 {
        return Err(HandoffErr::KeyOutOfRange);
    }

    let mut pkru: u32 = 0;
    let mut k: u8 = 0;
    while k < 16 {
        let bits = if k == owned_key {
            0b00
        } else if (shared_ro_mask & (1u16 << k)) != 0 {
            PKU_WD_BIT
        } else {
            PKU_AD_BIT | PKU_WD_BIT
        };
        pkru |= bits << (u32::from(k) * 2);
        k += 1;
    }

    debug_assert!((pkru & PKU_WD_BIT) != 0, "WD0 must always be 1");
    Ok(pkru)
}

/// Hardware PKU domain handoff grant produced by [`validate_frame_for_pku`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuArenaGrant {
    pub target_domain: u32,
    pub pkru_value: u32,
    pub session_id: u64,
    pub seq: u64,
    pub op_count: u16,
    pub frame_offset: usize,
    pub frame_len: usize,
    pub payload_ptr_addr: usize,
}

/// Zero-copy capability-tagged handle into a [`PkuArenaRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyAssetHandle {
    pub arena_id: u32,
    pub offset: u32,
    pub len: u32,
    pub blake3_etag: [u8; 32],
    pub pku_domain: u32,
    pub generation: u64,
}

/// Validate an incoming `SXP9` frame at `buf[frame_offset..]` in-place with zero copies
/// and authorize a PKU domain handoff grant.
pub fn validate_frame_for_pku<'a>(
    buf: &'a [u8],
    frame_offset: usize,
    cap: &CapToken,
    target_pku: u32,
    now_secs: u64,
) -> Result<(FrameView<'a>, PkuArenaGrant), HandoffErr> {
    if frame_offset > buf.len() {
        return Err(HandoffErr::OutOfBounds);
    }
    let align = core::mem::align_of::<FrameHeader>();
    if frame_offset % align != 0 {
        return Err(HandoffErr::UnalignedFrame);
    }

    let slice = &buf[frame_offset..];
    let slice_addr = slice.as_ptr() as usize;
    if slice_addr % align != 0 {
        return Err(HandoffErr::UnalignedFrame);
    }

    let view = FrameView::parse_and_validate(slice)?;
    if view.header.pku_domain != target_pku {
        return Err(HandoffErr::PkuMismatch {
            expected: target_pku,
            got: view.header.pku_domain,
        });
    }

    cap.authorize(cap.prefix_str(), Rights::READ, target_pku, now_secs)?;

    let owned_key = if target_pku == 0 {
        return Err(HandoffErr::ReservedKeyZero);
    } else {
        u8::try_from(target_pku).map_err(|_| HandoffErr::KeyOutOfRange)?
    };
    let pkru_value = compute_pkru_for_domain(owned_key, 0b1)?;

    let frame_len = FRAME_HEADER_LEN
        .checked_add(view.header.payload_len as usize)
        .ok_or(HandoffErr::OutOfBounds)?;
    if frame_len > slice.len() {
        return Err(HandoffErr::OutOfBounds);
    }

    // Prove zero-copy provenance: every op body slice resides directly inside `slice`.
    let frame_start = slice_addr;
    let frame_end = frame_start + frame_len;
    for op in view.ops() {
        let body_start = op.body.as_ptr() as usize;
        let body_end = body_start + op.body.len();
        if body_start < frame_start || body_end > frame_end {
            return Err(HandoffErr::OutOfBounds);
        }
    }

    let payload_ptr_addr = slice_addr + FRAME_HEADER_LEN;
    let grant = PkuArenaGrant {
        target_domain: target_pku,
        pkru_value,
        session_id: view.header.session_id,
        seq: view.header.seq,
        op_count: view.header.op_count,
        frame_offset,
        frame_len,
        payload_ptr_addr,
    };

    Ok((view, grant))
}

struct ArenaEntry {
    data: Vec<u8>,
    blake3_etag: [u8; 32],
    pku_domain: u32,
    generation: u64,
    sealed_generation: u64,
    kind: Option<AssetKind>,
    pkru_mask: u32,
    revoked: bool,
}

/// Registry of sealed immutable multi-MiB asset/frame buffers supporting O(1)
/// generation revocation, global content-addressed deduplication (`hash://blake3:`),
/// conditional ETag reads, and zero-copy borrowed slice resolution.
pub struct PkuArenaRegistry {
    arenas: Vec<ArenaEntry>,
    free_ids: Vec<u32>,
    content_index: BTreeMap<([u8; 32], u32), u32>,
    global_epoch: u64,
    dedup_hits: u64,
    live_arenas: usize,
    live_bytes: usize,
}

impl Default for PkuArenaRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PkuArenaRegistry {
    /// Create an empty [`PkuArenaRegistry`].
    pub fn new() -> Self {
        Self {
            arenas: Vec::new(),
            free_ids: Vec::new(),
            content_index: BTreeMap::new(),
            global_epoch: 1,
            dedup_hits: 0,
            live_arenas: 0,
            live_bytes: 0,
        }
    }

    fn alloc_slot(
        &mut self,
        data: Vec<u8>,
        blake3_etag: [u8; 32],
        pku_domain: u32,
        kind: Option<AssetKind>,
        pkru_mask: u32,
    ) -> Result<(u32, u64), HandoffErr> {
        let byte_len = data.len();
        if let Some(free_id) = self.free_ids.pop() {
            let entry = &mut self.arenas[free_id as usize];
            let generation = self.global_epoch.max(entry.generation);
            *entry = ArenaEntry {
                data,
                blake3_etag,
                pku_domain,
                generation,
                sealed_generation: generation,
                kind,
                pkru_mask,
                revoked: false,
            };
            self.live_arenas = self.live_arenas.saturating_add(1);
            self.live_bytes = self.live_bytes.saturating_add(byte_len);
            return Ok((free_id, generation));
        }

        let arena_id = u32::try_from(self.arenas.len()).map_err(|_| HandoffErr::OutOfBounds)?;
        let generation = self.global_epoch;
        self.arenas.push(ArenaEntry {
            data,
            blake3_etag,
            pku_domain,
            generation,
            sealed_generation: generation,
            kind,
            pkru_mask,
            revoked: false,
        });
        self.live_arenas = self.live_arenas.saturating_add(1);
        self.live_bytes = self.live_bytes.saturating_add(byte_len);
        Ok((arena_id, generation))
    }

    /// Seal an immutable buffer into the arena, computing its BLAKE3 ETag once
    /// and returning a generation-tagged [`ZeroCopyAssetHandle`].
    pub fn register_asset(
        &mut self,
        data: Vec<u8>,
        pku_domain: u32,
    ) -> Result<ZeroCopyAssetHandle, HandoffErr> {
        let len = u32::try_from(data.len()).map_err(|_| HandoffErr::OutOfBounds)?;
        let blake3_etag = *blake3::hash(&data).as_bytes();
        let pkru_mask = reader_pkru_mask(SHARED_ARENA_PKU_KEY)
            .map_err(|_| HandoffErr::KeyOutOfRange)?;
        let (arena_id, generation) = self.alloc_slot(data, blake3_etag, pku_domain, None, pkru_mask)?;

        Ok(ZeroCopyAssetHandle {
            arena_id,
            offset: 0,
            len,
            blake3_etag,
            pku_domain,
            generation,
        })
    }

    fn is_live_content_entry(
        &self,
        arena_id: u32,
        blake3_etag: &[u8; 32],
        expected_len: Option<usize>,
    ) -> bool {
        let Some(entry) = self.arenas.get(arena_id as usize) else {
            return false;
        };
        !entry.revoked
            && entry.generation == entry.sealed_generation
            && entry.generation >= self.global_epoch
            && &entry.blake3_etag == blake3_etag
            && expected_len.map_or(true, |len| entry.data.len() == len)
    }

    /// Seal a shared read-only content-addressed asset (`Glb`, `Ktx2`, `Font`, `Sxui`, `Wasm`,
    /// `Sx3d`, `Sxmsh`, `Sxbv`, `Sxtex`, `Sxsk`, `Sxgs`), deduplicating identical `(blake3_etag, len)` payloads across all tabs
    /// (`pku_domain = 0`, `WD=1` read-only PKU metadata).
    ///
    /// On a deduplication hit, increments `dedup_hits()` and returns the existing
    /// [`ZeroCopyAssetHandle`] with `0` bytes copied and identical backing `as_ptr()`.
    pub fn register_content_addressed(
        &mut self,
        kind: AssetKind,
        data: Vec<u8>,
    ) -> Result<ZeroCopyAssetHandle, HandoffErr> {
        let len = u32::try_from(data.len()).map_err(|_| HandoffErr::OutOfBounds)?;
        let blake3_etag = *blake3::hash(&data).as_bytes();

        if let Some(&existing_id) = self.content_index.get(&(blake3_etag, len)) {
            if self.is_live_content_entry(existing_id, &blake3_etag, Some(len as usize)) {
                let entry = &self.arenas[existing_id as usize];
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                return Ok(ZeroCopyAssetHandle {
                    arena_id: existing_id,
                    offset: 0,
                    len,
                    blake3_etag,
                    pku_domain: entry.pku_domain,
                    generation: entry.generation,
                });
            }
        }

        let pkru_mask = reader_pkru_mask(SHARED_ARENA_PKU_KEY)
            .map_err(|_| HandoffErr::KeyOutOfRange)?;
        debug_assert!(pkru_is_read_only(pkru_mask, SHARED_ARENA_PKU_KEY));
        let (arena_id, generation) = self.alloc_slot(data, blake3_etag, 0, Some(kind), pkru_mask)?;
        self.content_index.insert((blake3_etag, len), arena_id);

        Ok(ZeroCopyAssetHandle {
            arena_id,
            offset: 0,
            len,
            blake3_etag,
            pku_domain: 0,
            generation,
        })
    }

    /// Verifies `data` against `expected_blake3` at seal time before deduplicating
    /// and sealing it read-only.
    pub fn register_content_addressed_verified(
        &mut self,
        kind: AssetKind,
        expected_blake3: [u8; 32],
        data: Vec<u8>,
    ) -> Result<ZeroCopyAssetHandle, HandoffErr> {
        let actual = *blake3::hash(&data).as_bytes();
        if actual != expected_blake3 {
            return Err(HandoffErr::HashMismatch);
        }
        self.register_content_addressed(kind, data)
    }

    /// Returns `true` if a live unrevoked content-addressed asset matching `(blake3_etag, len)`
    /// is currently sealed in the registry.
    pub fn contains_content(&self, blake3_etag: &[u8; 32], len: u32) -> bool {
        self.content_index
            .get(&(*blake3_etag, len))
            .is_some_and(|&id| self.is_live_content_entry(id, blake3_etag, Some(len as usize)))
    }

    /// Returns `true` if any live unrevoked content-addressed asset with `blake3_etag`
    /// is currently sealed in the registry.
    pub fn contains_digest(&self, blake3_etag: &[u8; 32]) -> bool {
        self.content_index
            .range((*blake3_etag, 0)..=(*blake3_etag, u32::MAX))
            .any(|((_, len), &id)| self.is_live_content_entry(id, blake3_etag, Some(*len as usize)))
    }

    /// Number of content-addressed deduplication hits served without copying.
    #[inline]
    pub const fn dedup_hits(&self) -> u64 {
        self.dedup_hits
    }

    /// Number of live (unrevoked) sealed entries stored in the registry.
    #[inline]
    pub const fn arena_count(&self) -> usize {
        self.live_arenas
    }

    /// Total resident payload bytes across all live unrevoked arenas.
    #[inline]
    pub const fn resident_bytes(&self) -> usize {
        self.live_bytes
    }

    /// Total internal slot count (including recycled free slots), bounded across cycles.
    #[inline]
    pub fn arena_slot_capacity(&self) -> usize {
        self.arenas.len()
    }

    /// Returns the read-only PKRU mask (`AD=0, WD=1`) assigned at seal time.
    pub fn arena_pkru_mask(&self, arena_id: u32) -> Result<u32, HandoffErr> {
        let entry = self
            .arenas
            .get(arena_id as usize)
            .ok_or(HandoffErr::OutOfBounds)?;
        Ok(entry.pkru_mask)
    }

    /// Returns the [`AssetKind`] of a content-addressed arena entry, if tagged.
    pub fn arena_asset_kind(&self, arena_id: u32) -> Option<AssetKind> {
        self.arenas.get(arena_id as usize).and_then(|e| e.kind)
    }

    /// Attempts to write into a sealed read-only arena (`WD=1`): always fails with
    /// [`HandoffErr::ReadOnlyArena`] once handle/bounds validity is checked.
    pub fn write_sealed_arena(
        &mut self,
        handle: &ZeroCopyAssetHandle,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), HandoffErr> {
        let entry = self
            .arenas
            .get(handle.arena_id as usize)
            .ok_or(HandoffErr::OutOfBounds)?;
        if entry.revoked || handle.generation != entry.generation || handle.generation < self.global_epoch {
            return Err(HandoffErr::GenerationRevoked);
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or(HandoffErr::OutOfBounds)?;
        if end > entry.data.len() {
            return Err(HandoffErr::OutOfBounds);
        }
        if pkru_is_read_only(entry.pkru_mask, SHARED_ARENA_PKU_KEY) {
            return Err(HandoffErr::ReadOnlyArena);
        }
        Err(HandoffErr::ReadOnlyArena)
    }

    /// Conditional zero-copy read against a sealed arena using a 40-byte [`CondReadReq`]:
    /// returns [`CondReadOutcome::NotModified`] (`0 B` payload) when `if_none_match`
    /// matches `handle.blake3_etag`, or [`CondReadOutcome::Hit`] borrowing directly from the arena.
    pub fn cond_read_arena(
        &self,
        req: &CondReadReq,
        handle: &ZeroCopyAssetHandle,
        caller_pku: u32,
    ) -> Result<CondReadOutcome<'_>, HandoffErr> {
        let full = self.resolve_slice(handle, caller_pku)?;
        if req.if_none_match == handle.blake3_etag {
            return Ok(CondReadOutcome::NotModified);
        }
        let start = (req.offset as usize).min(full.len());
        let avail = full.len() - start;
        let take = (req.max_len as usize).min(avail);
        Ok(CondReadOutcome::Hit(&full[start..start + take]))
    }

    /// Decompresses an LZ4-block-compressed asset stored in the arena directly into
    /// `dst` using `#![no_std]` `sxp_wire::compress::decompress_block` with zero intermediate copies.
    pub fn decompress_lz4_from_arena(
        &self,
        handle: &ZeroCopyAssetHandle,
        caller_pku: u32,
        dst: &mut [u8],
    ) -> Result<usize, HandoffErr> {
        let src = self.resolve_slice(handle, caller_pku)?;
        Ok(decompress_block(src, dst)?)
    }

    /// Resolve a [`ZeroCopyAssetHandle`] to a borrowed `&[u8]` with zero heap
    /// allocation and zero `memcpy`.
    pub fn resolve_slice(
        &self,
        handle: &ZeroCopyAssetHandle,
        caller_pku: u32,
    ) -> Result<&[u8], HandoffErr> {
        let entry = self
            .arenas
            .get(handle.arena_id as usize)
            .ok_or(HandoffErr::OutOfBounds)?;

        if entry.revoked || handle.generation != entry.generation || handle.generation < self.global_epoch {
            return Err(HandoffErr::GenerationRevoked);
        }

        if handle.pku_domain != entry.pku_domain {
            return Err(HandoffErr::PkuMismatch {
                expected: entry.pku_domain,
                got: handle.pku_domain,
            });
        }

        if entry.pku_domain != 0 && entry.pku_domain != caller_pku {
            return Err(HandoffErr::PkuMismatch {
                expected: entry.pku_domain,
                got: caller_pku,
            });
        }

        if handle.blake3_etag != entry.blake3_etag {
            return Err(HandoffErr::OutOfBounds);
        }

        let start = handle.offset as usize;
        let len = handle.len as usize;
        let end = start.checked_add(len).ok_or(HandoffErr::OutOfBounds)?;
        if end > entry.data.len() {
            return Err(HandoffErr::OutOfBounds);
        }

        Ok(&entry.data[start..end])
    }

    /// Bump the generation of `arena_id` in O(1), invalidating all prior handles for that arena,
    /// freeing its backing buffer immediately and recycling `arena_id` on future allocations.
    pub fn revoke_generation(&mut self, arena_id: u32) {
        if let Some(entry) = self.arenas.get_mut(arena_id as usize) {
            let old_len = entry.data.len();
            if let Ok(len) = u32::try_from(old_len) {
                if self.content_index.get(&(entry.blake3_etag, len)) == Some(&arena_id) {
                    self.content_index.remove(&(entry.blake3_etag, len));
                }
            }
            if !entry.revoked {
                self.live_arenas = self.live_arenas.saturating_sub(1);
                self.live_bytes = self.live_bytes.saturating_sub(old_len);
                self.free_ids.push(arena_id);
            }
            entry.revoked = true;
            entry.generation = entry.generation.saturating_add(1);
            entry.data = Vec::new();
            entry.kind = None;
        }
    }

    /// Bump the global arena epoch in O(1), invalidating all prior handles across every arena
    /// and reclaiming backing memory while recycling freed slot indices.
    pub fn revoke_epoch(&mut self) {
        self.global_epoch = self.global_epoch.saturating_add(1);
        self.content_index.clear();
        self.live_arenas = 0;
        self.live_bytes = 0;
        for (idx, entry) in self.arenas.iter_mut().enumerate() {
            if !entry.revoked {
                entry.revoked = true;
                entry.data = Vec::new();
                entry.kind = None;
                entry.generation = entry.generation.max(self.global_epoch);
                if let Ok(id) = u32::try_from(idx) {
                    self.free_ids.push(id);
                }
            } else {
                entry.generation = entry.generation.max(self.global_epoch);
            }
        }
    }
}

// ============================================================================
// `HostPkuMachine` — Deterministic Host Hardware PKU Simulator
// ============================================================================

/// Fault raised by [`HostPkuMachine`] when a memory access violates `AD`/`WD` or `WD0=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkuFault {
    ReadViolation { key: u8, pkru: u32 },
    WriteViolation { key: u8, pkru: u32 },
    Wd0Cleared { attempted_pkru: u32 },
    KeyOutOfRange { key: u8 },
}

/// Receipt returned by [`HostPkuMachine::wrpkru`] / [`HostPkuMachine::switch_domain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrpkruReceipt {
    pub from_pkru: u32,
    pub to_pkru: u32,
    pub cycles: u64,
    pub modeled_hw_ns: u64,
}

/// Deterministic host simulator for x86_64 PKU (`WRPKRU`, `AD`/`WD` fault enforcement,
/// `WD0 = 1` invariant, sealed read-only arena write rejection, and `84`-cycle / `28 ns`
/// hardware call-gate projection).
#[derive(Clone, Debug)]
pub struct HostPkuMachine {
    current_pkru: u32,
    transitions: u64,
    total_modeled_cycles: u64,
    total_modeled_ns: u64,
    fault_count: u64,
    last_fault: Option<PkuFault>,
}

impl Default for HostPkuMachine {
    fn default() -> Self {
        Self::host_default()
    }
}

impl HostPkuMachine {
    /// Creates a [`HostPkuMachine`] starting in host shell mode (`Key 0 = RO (WD0=1)`,
    /// `Key 1 = RW`, `Keys 2..=15 = NoAccess`).
    pub const fn host_default() -> Self {
        Self {
            current_pkru: sex_pku_compartment::PKRU_HOST_MODE,
            transitions: 0,
            total_modeled_cycles: 0,
            total_modeled_ns: 0,
            fault_count: 0,
            last_fault: None,
        }
    }

    /// Creates a [`HostPkuMachine`] with an explicit initial `PKRU` value, enforcing `WD0 == 1`.
    pub fn new(initial_pkru: u32) -> Result<Self, HandoffErr> {
        if !pkru_key0_write_protected(initial_pkru) {
            return Err(HandoffErr::Wd0Violation);
        }
        Ok(Self {
            current_pkru: initial_pkru,
            transitions: 0,
            total_modeled_cycles: 0,
            total_modeled_ns: 0,
            fault_count: 0,
            last_fault: None,
        })
    }

    #[inline]
    pub const fn current_pkru(&self) -> u32 {
        self.current_pkru
    }

    #[inline]
    pub const fn transitions(&self) -> u64 {
        self.transitions
    }

    #[inline]
    pub const fn total_modeled_cycles(&self) -> u64 {
        self.total_modeled_cycles
    }

    #[inline]
    pub const fn total_modeled_ns(&self) -> u64 {
        self.total_modeled_ns
    }

    #[inline]
    pub const fn fault_count(&self) -> u64 {
        self.fault_count
    }

    #[inline]
    pub const fn last_fault(&self) -> Option<PkuFault> {
        self.last_fault
    }

    /// Executes a simulated `WRPKRU` instruction, enforcing `WD0 == 1` and recording
    /// the `84`-cycle / `28 ns` (`@ 3 GHz`) hardware round-trip projection.
    pub fn wrpkru(&mut self, next_pkru: u32) -> Result<WrpkruReceipt, HandoffErr> {
        if !pkru_key0_write_protected(next_pkru) {
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(PkuFault::Wd0Cleared {
                attempted_pkru: next_pkru,
            });
            return Err(HandoffErr::Wd0Violation);
        }
        let from_pkru = self.current_pkru;
        self.current_pkru = next_pkru;
        let cycles = NORMAL_ROUNDTRIP_CYCLES;
        let modeled_hw_ns = cycles_to_ns(cycles, DEFAULT_CPU_FREQ_MHZ);
        self.transitions = self.transitions.saturating_add(1);
        self.total_modeled_cycles = self.total_modeled_cycles.saturating_add(cycles);
        self.total_modeled_ns = self.total_modeled_ns.saturating_add(modeled_hw_ns);
        Ok(WrpkruReceipt {
            from_pkru,
            to_pkru: next_pkru,
            cycles,
            modeled_hw_ns,
        })
    }

    /// Switches PKRU to `owned_key` (`1..=15`) plus `shared_ro_mask` (always keeping Key 0 RO).
    pub fn switch_domain(
        &mut self,
        owned_key: u8,
        shared_ro_mask: u16,
    ) -> Result<WrpkruReceipt, HandoffErr> {
        let pkru = compute_pkru_for_domain(owned_key, shared_ro_mask | 0b1)?;
        self.wrpkru(pkru)
    }

    /// Checks whether a read access to `key` (`0..=15`) is allowed under `current_pkru`.
    pub fn check_read(&mut self, key: u8) -> Result<(), PkuFault> {
        if key > 15 {
            let f = PkuFault::KeyOutOfRange { key };
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(f);
            return Err(f);
        }
        if !pkru_allows_read(self.current_pkru, key) {
            let f = PkuFault::ReadViolation {
                key,
                pkru: self.current_pkru,
            };
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(f);
            return Err(f);
        }
        Ok(())
    }

    /// Checks whether a write access to `key` (`0..=15`) is allowed under `current_pkru`.
    pub fn check_write(&mut self, key: u8) -> Result<(), PkuFault> {
        if key > 15 {
            let f = PkuFault::KeyOutOfRange { key };
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(f);
            return Err(f);
        }
        if key == 0 || !pkru_allows_write(self.current_pkru, key) {
            let f = PkuFault::WriteViolation {
                key,
                pkru: self.current_pkru,
            };
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(f);
            return Err(f);
        }
        Ok(())
    }

    /// Verifies a write attempt against a sealed arena protected by `arena_pkru_mask`.
    /// Rejects writes whenever `arena_pkru_mask` marks `key` read-only (`WD=1`) or `current_pkru` denies write.
    pub fn check_sealed_arena_write(
        &mut self,
        arena_pkru_mask: u32,
        key: u8,
    ) -> Result<(), PkuFault> {
        if pkru_is_read_only(arena_pkru_mask, key) || !pkru_allows_write(self.current_pkru, key) {
            let f = PkuFault::WriteViolation {
                key,
                pkru: arena_pkru_mask,
            };
            self.fault_count = self.fault_count.saturating_add(1);
            self.last_fault = Some(f);
            return Err(f);
        }
        Ok(())
    }
}

// ============================================================================
// `HostDmaLendSimulator` — Deterministic `SYS_DMA = 90` IOMMU Loan Simulator
// ============================================================================

/// Kernel syscall number matching `sex_pdx::dma_lend::SYS_DMA`.
pub const SYS_DMA: u64 = 90;
pub const OP_INFO: u64 = 0;
pub const OP_LEND: u64 = 1;
pub const OP_RETURN: u64 = 2;
pub const OP_LEND_CLIENT: u64 = 3;
pub const OP_RETURN_CLIENT: u64 = 4;
pub const OP_OFFER: u64 = 5;
pub const DEVICE_READ: u64 = 1;
pub const DEVICE_WRITE: u64 = 2;
pub const MAX_DMA_LOANS: usize = 64;
pub const DMA_WINDOW_BYTES: u64 = 128 * 1024 * 1024;
pub const DMA_PAGE_BYTES: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaInfo {
    pub active: bool,
    pub domain: u64,
    pub faults: u64,
    pub pages_lent: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaLoan {
    pub device_address: u64,
    pub pages: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaErr {
    Denied,
    NoIommu,
    Exhausted,
    Unaligned,
    InvalidAccess,
    NotFound,
    IommuFault,
    NoOffer,
}

#[derive(Clone, Copy, Debug)]
struct LoanSlot {
    active: bool,
    client_slot: Option<u64>,
    _region_slot: u64,
    _offset: u64,
    device_address: u64,
    bytes: u64,
    pages: u64,
    access: u64,
}

impl LoanSlot {
    const EMPTY: Self = Self {
        active: false,
        client_slot: None,
        _region_slot: 0,
        _offset: 0,
        device_address: 0,
        bytes: 0,
        pages: 0,
        access: 0,
    };
}

/// Deterministic host simulator for SexOS `SYS_DMA = 90` IOMMU DMA lending
/// (`OP_INFO`, `OP_LEND`, `OP_RETURN`, `OP_LEND_CLIENT`, `OP_RETURN_CLIENT`, `OP_OFFER`,
/// `MAX_LOANS = 64`, `WINDOW_BYTES = 128 MiB`) with stale-access fault enforcement
/// after `OP_RETURN`.
pub struct HostDmaLendSimulator {
    active: bool,
    domain: u64,
    faults: u64,
    pages_lent: u64,
    next_iova: u64,
    window_base: u64,
    loans: [LoanSlot; MAX_DMA_LOANS],
    offered: Option<(u64, u64)>,
}

impl Default for HostDmaLendSimulator {
    fn default() -> Self {
        Self::new(1)
    }
}

impl HostDmaLendSimulator {
    pub const fn new(domain: u64) -> Self {
        Self {
            active: true,
            domain,
            faults: 0,
            pages_lent: 0,
            next_iova: 0x1000_0000,
            window_base: 0x1000_0000,
            loans: [LoanSlot::EMPTY; MAX_DMA_LOANS],
            offered: None,
        }
    }

    pub const fn op_info(&self) -> DmaInfo {
        DmaInfo {
            active: self.active,
            domain: self.domain,
            faults: self.faults,
            pages_lent: self.pages_lent,
        }
    }

    pub fn active_loans(&self) -> usize {
        self.loans.iter().filter(|l| l.active).count()
    }

    pub fn op_lend(
        &mut self,
        region_slot: u64,
        offset: u64,
        bytes: u64,
        access: u64,
    ) -> Result<DmaLoan, DmaErr> {
        if !self.active {
            return Err(DmaErr::NoIommu);
        }
        if bytes == 0 || offset % DMA_PAGE_BYTES != 0 || bytes % DMA_PAGE_BYTES != 0 {
            return Err(DmaErr::Unaligned);
        }
        if access == 0 || (access & !(DEVICE_READ | DEVICE_WRITE)) != 0 {
            return Err(DmaErr::InvalidAccess);
        }
        let end_iova = self
            .next_iova
            .checked_add(bytes)
            .ok_or(DmaErr::Exhausted)?;
        if end_iova - self.window_base > DMA_WINDOW_BYTES {
            return Err(DmaErr::Exhausted);
        }
        let slot = self
            .loans
            .iter_mut()
            .find(|l| !l.active)
            .ok_or(DmaErr::Exhausted)?;

        let device_address = self.next_iova;
        self.next_iova = end_iova;
        let pages = bytes / DMA_PAGE_BYTES;
        *slot = LoanSlot {
            active: true,
            client_slot: None,
            _region_slot: region_slot,
            _offset: offset,
            device_address,
            bytes,
            pages,
            access,
        };
        self.pages_lent = self.pages_lent.saturating_add(pages);
        Ok(DmaLoan {
            device_address,
            pages,
        })
    }

    pub fn op_return(&mut self, device_address: u64) -> Result<u64, DmaErr> {
        let slot = self
            .loans
            .iter_mut()
            .find(|l| l.active && l.device_address == device_address)
            .ok_or(DmaErr::NotFound)?;
        let pages = slot.pages;
        slot.active = false;
        self.pages_lent = self.pages_lent.saturating_sub(pages);
        Ok(pages)
    }

    pub fn op_offer(&mut self, va: u64, bytes: u64) -> Result<(), DmaErr> {
        if bytes == 0 {
            self.offered = None;
            return Ok(());
        }
        if va == 0 || va % DMA_PAGE_BYTES != 0 || bytes % DMA_PAGE_BYTES != 0 {
            return Err(DmaErr::Unaligned);
        }
        self.offered = Some((va, bytes));
        Ok(())
    }

    pub fn op_lend_client(
        &mut self,
        region_slot: u64,
        client: u32,
        va: u64,
        bytes: u64,
    ) -> Result<DmaLoan, DmaErr> {
        let Some((off_va, off_bytes)) = self.offered else {
            return Err(DmaErr::NoOffer);
        };
        if va == 0 || va % DMA_PAGE_BYTES != 0 || bytes == 0 || bytes % DMA_PAGE_BYTES != 0 {
            return Err(DmaErr::Unaligned);
        }
        let va_end = va.checked_add(bytes).ok_or(DmaErr::Denied)?;
        let off_end = off_va.checked_add(off_bytes).ok_or(DmaErr::Denied)?;
        if va < off_va || va_end > off_end {
            return Err(DmaErr::Denied);
        }
        let mut loan = self.op_lend(region_slot, 0, bytes, DEVICE_WRITE)?;
        if let Some(slot) = self
            .loans
            .iter_mut()
            .find(|l| l.active && l.device_address == loan.device_address)
        {
            slot.client_slot = Some(client as u64);
        }
        self.offered = None;
        loan.pages = bytes / DMA_PAGE_BYTES;
        Ok(loan)
    }

    pub fn op_return_client(&mut self, _region_slot: u64, device_address: u64) -> Result<u64, DmaErr> {
        self.op_return(device_address)
    }

    /// Simulates a NIC/device DMA read or write at `device_address + offset`.
    /// Any access after `OP_RETURN` (unmapped IOVA) or violating `DEVICE_READ`/`DEVICE_WRITE`
    /// increments `faults` and returns `Err(DmaErr::IommuFault)`.
    pub fn simulate_device_access(
        &mut self,
        device_address: u64,
        offset: u64,
        len: u64,
        is_write: bool,
    ) -> Result<(), DmaErr> {
        let need_flag = if is_write { DEVICE_WRITE } else { DEVICE_READ };
        let Some(slot) = self
            .loans
            .iter()
            .find(|l| l.active && l.device_address == device_address)
        else {
            self.faults = self.faults.saturating_add(1);
            return Err(DmaErr::IommuFault);
        };
        let Some(end) = offset.checked_add(len) else {
            self.faults = self.faults.saturating_add(1);
            return Err(DmaErr::IommuFault);
        };
        if end > slot.bytes || (slot.access & need_flag) == 0 {
            self.faults = self.faults.saturating_add(1);
            return Err(DmaErr::IommuFault);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use sxp_cap::NodeId;
    use sxp_wire::{flags, FrameWriter, Opcode, Status};

    #[repr(align(8))]
    struct AlignedBuf<const N: usize>([u8; N]);

    fn build_test_frame(pku_domain: u32, session_id: u64, seq: u64) -> (AlignedBuf<256>, usize) {
        let mut buf = AlignedBuf([0u8; 256]);
        let mut w =
            FrameWriter::new(&mut buf.0, session_id, seq, pku_domain, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Walk, 1, Status::Ok, b"/gpu0/temp")
            .unwrap();
        w.push_op(Opcode::Read, 1, Status::Ok, &[0u8; 8]).unwrap();
        let len = w.finish().unwrap();
        (buf, len)
    }

    #[test]
    fn pkru_computation_enforces_reserved_key_zero_and_wd0_invariant() {
        assert_eq!(
            compute_pkru_for_domain(0, 0b1),
            Err(HandoffErr::ReservedKeyZero)
        );
        assert_eq!(
            compute_pkru_for_domain(16, 0b1),
            Err(HandoffErr::KeyOutOfRange)
        );
        assert_eq!(
            compute_pkru_for_domain(255, 0),
            Err(HandoffErr::KeyOutOfRange)
        );

        for key in 1..=15u8 {
            for mask in [0u16, 0b0001u16, 0b1010_0101_0001u16, u16::MAX] {
                let pkru = compute_pkru_for_domain(key, mask).unwrap();
                // WD0 must ALWAYS be 1.
                assert_ne!(pkru & PKU_WD_BIT, 0, "WD0 must be 1 for key {key}");
                // Owned key must have AD=0, WD=0.
                let owned_bits = (pkru >> (u32::from(key) * 2)) & 0b11;
                assert_eq!(owned_bits, 0b00);
                // Key 0 must have WD=1 and AD=(mask & 1 == 0).
                let k0_bits = pkru & 0b11;
                if (mask & 1) != 0 {
                    assert_eq!(k0_bits, PKU_WD_BIT);
                } else {
                    assert_eq!(k0_bits, PKU_AD_BIT | PKU_WD_BIT);
                }
            }
        }
    }

    #[test]
    fn validate_frame_for_pku_proves_zero_copy_and_rejects_invalid_inputs() {
        let (mut buf, len) = build_test_frame(5, 0xABCD_1234, 77);
        let cap = CapToken::mint(
            NodeId([1u8; 32]),
            NodeId([2u8; 32]),
            Rights::READ,
            5,
            1_000,
            "/gpu0",
        )
        .unwrap();

        let (view, grant) = validate_frame_for_pku(&buf.0[..len], 0, &cap, 5, 500).unwrap();
        assert_eq!(grant.target_domain, 5);
        assert_eq!(grant.session_id, 0xABCD_1234);
        assert_eq!(grant.seq, 77);
        assert_eq!(grant.op_count, 2);
        assert_eq!(grant.frame_offset, 0);
        assert_eq!(grant.frame_len, len);
        assert_eq!(grant.pkru_value, compute_pkru_for_domain(5, 0b1).unwrap());
        assert_eq!(
            grant.payload_ptr_addr,
            buf.0.as_ptr() as usize + FRAME_HEADER_LEN
        );

        let base = buf.0.as_ptr() as usize;
        let end = base + len;
        for op in view.ops() {
            let ptr = op.body.as_ptr() as usize;
            assert!(ptr >= base && ptr + op.body.len() <= end);
        }

        // Unaligned offset & unaligned slice pointer.
        assert_eq!(
            validate_frame_for_pku(&buf.0[..len], 4, &cap, 5, 500).unwrap_err(),
            HandoffErr::UnalignedFrame
        );
        assert_eq!(
            validate_frame_for_pku(&buf.0[1..len], 0, &cap, 5, 500).unwrap_err(),
            HandoffErr::UnalignedFrame
        );

        // Domain 0 rejected as reserved PKU domain.
        let (buf0, len0) = build_test_frame(0, 1, 1);
        let cap0 =
            CapToken::mint(NodeId([1; 32]), NodeId([2; 32]), Rights::READ, 0, 0, "/").unwrap();
        assert_eq!(
            validate_frame_for_pku(&buf0.0[..len0], 0, &cap0, 0, 0).unwrap_err(),
            HandoffErr::ReservedKeyZero
        );

        // PKU domain mismatch.
        assert_eq!(
            validate_frame_for_pku(&buf.0[..len], 0, &cap, 9, 500).unwrap_err(),
            HandoffErr::PkuMismatch {
                expected: 9,
                got: 5
            }
        );

        // Expired token.
        assert_eq!(
            validate_frame_for_pku(&buf.0[..len], 0, &cap, 5, 1_001).unwrap_err(),
            HandoffErr::Cap(CapError::Expired)
        );

        // Corrupted SXP9 magic.
        buf.0[0] ^= 0xFF;
        assert_eq!(
            validate_frame_for_pku(&buf.0[..len], 0, &cap, 5, 500).unwrap_err(),
            HandoffErr::Wire(WireError::BadMagic)
        );
    }

    #[test]
    fn arena_registry_zero_copy_slice_and_o1_revocation() {
        let mut reg = PkuArenaRegistry::new();
        let payload = vec![0x5Au8; 64 * 1024];
        let expected_ptr = payload.as_ptr() as usize;
        let handle = reg.register_asset(payload, 4).unwrap();

        // Full slice resolves with zero copy (identical pointer address).
        let resolved = reg.resolve_slice(&handle, 4).unwrap();
        assert_eq!(resolved.len(), 64 * 1024);
        assert_eq!(resolved.as_ptr() as usize, expected_ptr);

        // Sub-slice resolution.
        let sub = ZeroCopyAssetHandle {
            offset: 1024,
            len: 512,
            ..handle
        };
        let sub_slice = reg.resolve_slice(&sub, 4).unwrap();
        assert_eq!(sub_slice.len(), 512);
        assert_eq!(sub_slice.as_ptr() as usize, expected_ptr + 1024);

        // Wrong caller PKU domain rejected.
        assert_eq!(
            reg.resolve_slice(&handle, 7).unwrap_err(),
            HandoffErr::PkuMismatch {
                expected: 4,
                got: 7
            }
        );

        // Forged ETag rejected.
        let mut bad_etag = handle;
        bad_etag.blake3_etag[0] ^= 1;
        assert_eq!(
            reg.resolve_slice(&bad_etag, 4).unwrap_err(),
            HandoffErr::OutOfBounds
        );

        // Out-of-bounds sub-slice rejected.
        let oob = ZeroCopyAssetHandle {
            offset: 64 * 1024 - 16,
            len: 32,
            ..handle
        };
        assert_eq!(
            reg.resolve_slice(&oob, 4).unwrap_err(),
            HandoffErr::OutOfBounds
        );

        // Wildcard pku_domain == 0 accepts any caller PKU.
        let shared = reg.register_asset(vec![1, 2, 3, 4], 0).unwrap();
        assert_eq!(reg.resolve_slice(&shared, 9).unwrap(), &[1, 2, 3, 4]);

        // O(1) generation revocation invalidates arena 0 without touching arena 1
        // and immediately reclaims its resident bytes + recycles slot indices.
        assert_eq!(reg.resident_bytes(), 64 * 1024 + 4);
        assert_eq!(reg.arena_count(), 2);
        reg.revoke_generation(handle.arena_id);
        assert_eq!(reg.resident_bytes(), 4);
        assert_eq!(reg.arena_count(), 1);
        assert_eq!(
            reg.resolve_slice(&handle, 4).unwrap_err(),
            HandoffErr::GenerationRevoked
        );
        assert_eq!(reg.resolve_slice(&shared, 9).unwrap(), &[1, 2, 3, 4]);

        // Reusing freed slots keeps internal slot vector bounded across open/close cycles.
        for cycle in 0..16u8 {
            let recycled = reg.register_asset(vec![cycle; 1024], 4).unwrap();
            assert_eq!(reg.resolve_slice(&recycled, 4).unwrap().len(), 1024);
            assert_eq!(reg.resident_bytes(), 4 + 1024);
            reg.revoke_generation(recycled.arena_id);
            assert_eq!(reg.resident_bytes(), 4);
            // Prior handle to the recycled slot remains invalidated.
            assert_eq!(
                reg.resolve_slice(&handle, 4).unwrap_err(),
                HandoffErr::GenerationRevoked
            );
        }
        assert!(reg.arena_slot_capacity() <= 2);

        // O(1) epoch revocation invalidates all remaining handles and drops resident bytes to 0.
        reg.revoke_epoch();
        assert_eq!(reg.resident_bytes(), 0);
        assert_eq!(reg.arena_count(), 0);
        assert_eq!(
            reg.resolve_slice(&shared, 9).unwrap_err(),
            HandoffErr::GenerationRevoked
        );
    }

    #[test]
    fn content_addressed_dedup_cond_read_lz4_and_readonly_seal() {
        let mut reg = PkuArenaRegistry::new();
        let raw_glb = vec![0x47u8; 4096];
        let raw_glb_dup = raw_glb.clone();
        let ptr_first = raw_glb.as_ptr() as usize;

        let h1 = reg
            .register_content_addressed(AssetKind::Glb, raw_glb)
            .unwrap();
        let h2 = reg
            .register_content_addressed(AssetKind::Glb, raw_glb_dup)
            .unwrap();
        assert_eq!(h1, h2);
        assert_eq!(reg.dedup_hits(), 1);
        assert_eq!(reg.arena_count(), 1);

        let s1 = reg.resolve_slice(&h1, 2).unwrap();
        let s2 = reg.resolve_slice(&h2, 14).unwrap();
        assert_eq!(s1.as_ptr() as usize, ptr_first);
        assert_eq!(s2.as_ptr() as usize, ptr_first);

        let pkru_mask = reg.arena_pkru_mask(h1.arena_id).unwrap();
        assert!(pkru_is_read_only(pkru_mask, SHARED_ARENA_PKU_KEY));
        assert_eq!(
            reg.write_sealed_arena(&h1, 0, &[1, 2, 3]).unwrap_err(),
            HandoffErr::ReadOnlyArena
        );

        // CondReadReq: matching ETag returns NotModified (0 B), mismatched returns Hit(&[u8]).
        let req_hit = CondReadReq {
            offset: 0,
            max_len: 1024,
            if_none_match: [0u8; 32],
        };
        match reg.cond_read_arena(&req_hit, &h1, 3).unwrap() {
            CondReadOutcome::Hit(slice) => assert_eq!(slice.len(), 1024),
            CondReadOutcome::NotModified => panic!("expected Hit"),
        }
        let req_304 = CondReadReq {
            offset: 0,
            max_len: 1024,
            if_none_match: h1.blake3_etag,
        };
        assert_eq!(
            reg.cond_read_arena(&req_304, &h1, 3).unwrap(),
            CondReadOutcome::NotModified
        );

        // LZ4 block decompression directly from sealed arena.
        let plain = b"Kintsugi-SXUI-Font-Slab-Repeated-Data-".repeat(8);
        let mut comp_buf = vec![0u8; 1024];
        let comp_len = sxp_wire::compress::compress_block(&plain, &mut comp_buf).unwrap();
        comp_buf.truncate(comp_len);
        let h_lz4 = reg
            .register_content_addressed(AssetKind::Sxui, comp_buf)
            .unwrap();
        let mut decomp = vec![0u8; plain.len()];
        let out_len = reg.decompress_lz4_from_arena(&h_lz4, 5, &mut decomp).unwrap();
        assert_eq!(&decomp[..out_len], plain.as_slice());
    }

    #[test]
    fn host_pku_machine_and_dma_lend_simulator_enforce_faults() {
        let mut machine = HostPkuMachine::host_default();
        assert!(pkru_key0_write_protected(machine.current_pkru()));

        // Clearing WD0 is rejected.
        assert_eq!(machine.wrpkru(0).unwrap_err(), HandoffErr::Wd0Violation);
        assert_eq!(machine.fault_count(), 1);

        // Switch to tab key 4: key 4 RW, key 5 NoAccess, key 0 RO.
        let receipt = machine.switch_domain(4, 0b1).unwrap();
        assert_eq!(receipt.cycles, 84);
        assert_eq!(receipt.modeled_hw_ns, 28);
        assert!(machine.check_read(4).is_ok());
        assert!(machine.check_write(4).is_ok());
        assert!(machine.check_read(0).is_ok());
        assert!(machine.check_write(0).is_err());
        assert!(machine.check_read(5).is_err());
        assert!(machine.check_write(5).is_err());

        let ro_mask = reader_pkru_mask(SHARED_ARENA_PKU_KEY).unwrap();
        assert!(machine
            .check_sealed_arena_write(ro_mask, SHARED_ARENA_PKU_KEY)
            .is_err());

        // HostDmaLendSimulator: OP_LEND -> device access ok -> OP_RETURN -> stale access faults.
        let mut dma = HostDmaLendSimulator::new(7);
        let loan = dma.op_lend(1, 0, 8192, DEVICE_READ | DEVICE_WRITE).unwrap();
        assert_eq!(loan.pages, 2);
        assert_eq!(dma.op_info().pages_lent, 2);
        assert!(dma
            .simulate_device_access(loan.device_address, 0, 4096, true)
            .is_ok());
        assert_eq!(dma.op_return(loan.device_address).unwrap(), 2);
        assert_eq!(dma.op_info().pages_lent, 0);
        assert_eq!(
            dma.simulate_device_access(loan.device_address, 0, 64, false)
                .unwrap_err(),
            DmaErr::IommuFault
        );
        assert_eq!(dma.op_info().faults, 1);
    }

    #[test]
    fn sx3d_and_sxmsh_content_addressed_dedup_and_residency_queries() {
        let mut reg = PkuArenaRegistry::new();
        let mut sx3d = vec![0x33u8; 4096];
        sx3d[0..4].copy_from_slice(b"SX3D");
        let ptr_sx3d = sx3d.as_ptr() as usize;
        let h_scene1 = reg
            .register_content_addressed(AssetKind::Sx3d, sx3d.clone())
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_scene1.arena_id), Some(AssetKind::Sx3d));
        // Note: first allocation moved `sx3d` clone; verify second matches first's backing ptr.
        let backing_ptr = reg.resolve_slice(&h_scene1, 2).unwrap().as_ptr() as usize;
        let _ = ptr_sx3d;
        let h_scene2 = reg.register_content_addressed(AssetKind::Sx3d, sx3d).unwrap();
        assert_eq!(h_scene1, h_scene2);
        assert_eq!(
            reg.resolve_slice(&h_scene2, 15).unwrap().as_ptr() as usize,
            backing_ptr
        );

        let mut sxmsh = vec![0x44u8; 2048];
        sxmsh[0..4].copy_from_slice(b"SXMS");
        let h_mesh = reg
            .register_content_addressed(AssetKind::Sxmsh, sxmsh)
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_mesh.arena_id), Some(AssetKind::Sxmsh));

        assert!(reg.contains_digest(&h_scene1.blake3_etag));
        assert!(reg.contains_content(&h_scene1.blake3_etag, 4096));
        assert!(reg.contains_digest(&h_mesh.blake3_etag));
        assert!(!reg.contains_digest(&[0xEE; 32]));

        reg.revoke_generation(h_scene1.arena_id);
        assert!(!reg.contains_digest(&h_scene1.blake3_etag));
        assert!(reg.contains_digest(&h_mesh.blake3_etag));
    }

    #[test]
    fn sxbv_and_sxtex_content_addressed_dedup_across_tabs() {
        let mut reg = PkuArenaRegistry::new();
        let mut sxbv = vec![0x5Au8; 4096];
        sxbv[0..4].copy_from_slice(b"SXBV");
        let h_bvh1 = reg
            .register_content_addressed(AssetKind::Sxbv, sxbv.clone())
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_bvh1.arena_id), Some(AssetKind::Sxbv));
        let bvh_ptr = reg.resolve_slice(&h_bvh1, 2).unwrap().as_ptr() as usize;

        let h_bvh2 = reg.register_content_addressed(AssetKind::Sxbv, sxbv).unwrap();
        assert_eq!(h_bvh1, h_bvh2);
        assert_eq!(
            reg.resolve_slice(&h_bvh2, 15).unwrap().as_ptr() as usize,
            bvh_ptr
        );

        let mut sxtex = vec![0x7Cu8; 8192];
        sxtex[0..4].copy_from_slice(b"SXTX");
        let h_tex1 = reg
            .register_content_addressed(AssetKind::Sxtex, sxtex.clone())
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_tex1.arena_id), Some(AssetKind::Sxtex));
        let tex_ptr = reg.resolve_slice(&h_tex1, 3).unwrap().as_ptr() as usize;
        let h_tex2 = reg
            .register_content_addressed(AssetKind::Sxtex, sxtex)
            .unwrap();
        assert_eq!(h_tex1, h_tex2);
        assert_eq!(
            reg.resolve_slice(&h_tex2, 14).unwrap().as_ptr() as usize,
            tex_ptr
        );

        assert_eq!(reg.dedup_hits(), 2);
        assert_eq!(reg.arena_count(), 2);
        assert!(reg.contains_digest(&h_bvh1.blake3_etag));
        assert!(reg.contains_digest(&h_tex1.blake3_etag));
    }

    #[test]
    fn sxsk_and_sxgs_100_tab_content_addressed_wd1_dedup() {
        let mut reg = PkuArenaRegistry::new();

        // Build a synthetic SXSK skeletal rig + clip slab.
        let mut sxsk = vec![0x6Bu8; 4096];
        sxsk[0..4].copy_from_slice(b"SXSK");
        sxsk[4] = 1;
        let h_sxsk = reg
            .register_content_addressed(AssetKind::Sxsk, sxsk.clone())
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_sxsk.arena_id), Some(AssetKind::Sxsk));
        let sxsk_ptr = reg.resolve_slice(&h_sxsk, 1).unwrap().as_ptr() as usize;
        let sxsk_pkru = reg.arena_pkru_mask(h_sxsk.arena_id).unwrap();
        assert!(pkru_is_read_only(sxsk_pkru, SHARED_ARENA_PKU_KEY));
        assert_eq!(
            reg.write_sealed_arena(&h_sxsk, 0, &[0xAA; 4]).unwrap_err(),
            HandoffErr::ReadOnlyArena
        );

        // Build a synthetic SXGS 16B Gaussian splat slab.
        let mut sxgs = vec![0x73u8; 8192];
        sxgs[0..4].copy_from_slice(b"SXGS");
        sxgs[4] = 1;
        let h_sxgs = reg
            .register_content_addressed(AssetKind::Sxgs, sxgs.clone())
            .unwrap();
        assert_eq!(reg.arena_asset_kind(h_sxgs.arena_id), Some(AssetKind::Sxgs));
        let sxgs_ptr = reg.resolve_slice(&h_sxgs, 1).unwrap().as_ptr() as usize;
        let sxgs_pkru = reg.arena_pkru_mask(h_sxgs.arena_id).unwrap();
        assert!(pkru_is_read_only(sxgs_pkru, SHARED_ARENA_PKU_KEY));
        assert_eq!(
            reg.write_sealed_arena(&h_sxgs, 0, &[0xBB; 4]).unwrap_err(),
            HandoffErr::ReadOnlyArena
        );

        // Simulate tabs 2..=100 registering the exact same SXSK & SXGS slabs (100 tabs total).
        for tab in 2..=100u32 {
            let caller_pku = ((tab - 1) % 15) + 1;
            let h_sk = reg
                .register_content_addressed(AssetKind::Sxsk, sxsk.clone())
                .unwrap();
            assert_eq!(h_sk, h_sxsk);
            assert_eq!(
                reg.resolve_slice(&h_sk, caller_pku).unwrap().as_ptr() as usize,
                sxsk_ptr
            );

            let h_gs = reg
                .register_content_addressed(AssetKind::Sxgs, sxgs.clone())
                .unwrap();
            assert_eq!(h_gs, h_sxgs);
            assert_eq!(
                reg.resolve_slice(&h_gs, caller_pku).unwrap().as_ptr() as usize,
                sxgs_ptr
            );
        }

        assert_eq!(reg.arena_count(), 2);
        assert_eq!(reg.dedup_hits(), 198);
        assert_eq!(reg.resident_bytes(), sxsk.len() + sxgs.len());
        assert!(reg.contains_content(&h_sxsk.blake3_etag, sxsk.len() as u32));
        assert!(reg.contains_content(&h_sxgs.blake3_etag, sxgs.len() as u32));
    }
}
