//! In-process hardware PKU (Memory Protection Keys) compartments for isolating
//! untrusted browser tabs (Kaleidoscope/WebKit) and media decoders
//! (`dav1d`/AV1, VP9, HEVC, image codecs, WASM sandboxes) inside a single
//! address space.
//!
//! # Key Allocation Layout
//! - Key `0` ([`PKU_KEY_KERNEL_SHARED_RO`]): Kernel / shared read-only code and
//!   immutable tables (always `AD=0, WD=1` — readable, never writable).
//! - Key `1` ([`PKU_KEY_HOST_UI_SHELL`]): Host UI shell, browser chrome,
//!   compositor, and compartment control plane (`ReadWrite` in host mode,
//!   `NoAccess` inside every untrusted compartment).
//! - Keys `2..=15` ([`MAX_CONCURRENT_HW_KEYS`] = 14): Concurrent hardware PKU
//!   sub-domains assigned to active compartments, backed by an LRU overflow
//!   multiplexing pool when more than 14 compartments exist simultaneously.
//!
//! # Guarantees
//! - `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crates.
//! - Pure integer arithmetic (`+soft-float` safe).
//! - Zero cross-tab or compartment-to-host read/write leakage in generated
//!   `u32` PKRU masks.
//! - Deterministic fault containment with zero leaked pages and generation-tagged
//!   [`CompartmentId`] handles preventing stale-key ABA reuse.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;

/// Standard 4 KiB memory page size in bytes.
pub const PAGE_SIZE_BYTES: usize = 4096;

/// Total hardware protection keys on x86_64 PKU (`0..=15`).
pub const TOTAL_PKU_KEYS: u8 = 16;

/// Reserved PKU key 0: kernel and shared read-only code/data.
pub const PKU_KEY_KERNEL_SHARED_RO: u8 = 0;

/// Reserved PKU key 1: host UI shell and compartment control plane.
pub const PKU_KEY_HOST_UI_SHELL: u8 = 1;

/// First hardware PKU key available for untrusted compartments.
pub const FIRST_COMPARTMENT_PKU_KEY: u8 = 2;

/// Last hardware PKU key available for untrusted compartments.
pub const LAST_COMPARTMENT_PKU_KEY: u8 = 15;

/// Number of concurrent hardware PKU keys available (`2..=15`).
pub const MAX_CONCURRENT_HW_KEYS: usize = 14;

/// Estimated CPU cycles per hardware `WRPKRU` domain transition.
pub const WRPKRU_ESTIMATED_CYCLES: u64 = 20;

/// PKRU value denying all access (`AD=1, WD=1`) to all 16 protection keys.
pub const PKRU_ALL_DENIED: u32 = 0xFFFF_FFFF;

/// PKRU value for host UI shell execution:
/// - Key 0 (kernel/shared-RO): `ReadOnly` (`AD=0, WD=1` -> `0b10`)
/// - Key 1 (host UI shell): `ReadWrite` (`AD=0, WD=0` -> `0b00`)
/// - Keys 2..=15 (compartments): `NoAccess` (`AD=1, WD=1` -> `0b11`)
pub const PKRU_HOST_MODE: u32 = 0xFFFF_FFF2;

/// Default maximum call-gate nesting depth per compartment manager.
pub const DEFAULT_MAX_CALL_DEPTH: u32 = 4;

/// Maximum stack pages allowed per compartment (16 MiB = 4096 pages).
pub const MAX_STACK_PAGES: usize = 4096;

/// Hardware PKU access permission for a single protection key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyAccess {
    /// Reads and writes permitted (`AD=0, WD=0`).
    ReadWrite,
    /// Reads permitted, writes fault (`AD=0, WD=1`).
    ReadOnly,
    /// Both reads and writes fault (`AD=1`, `WD=0` or `WD=1`).
    NoAccess,
}

/// Returns the `AD` (Access Disable) bit mask in PKRU for `key` (`0..16`).
#[inline]
pub const fn pku_ad_bit(key: u8) -> u32 {
    1u32 << ((key as u32) * 2)
}

/// Returns the `WD` (Write Disable) bit mask in PKRU for `key` (`0..16`).
#[inline]
pub const fn pku_wd_bit(key: u8) -> u32 {
    1u32 << ((key as u32) * 2 + 1)
}

/// Returns the 2-bit `(WD|AD)` field mask in PKRU for `key` (`0..16`).
#[inline]
pub const fn pku_key_mask(key: u8) -> u32 {
    0b11u32 << ((key as u32) * 2)
}

/// Computes the exact 32-bit `PKRU` register mask for executing inside an
/// untrusted compartment owning hardware `pku_key` (`2..=15`).
///
/// Isolation guarantees:
/// - Key 0 (kernel/shared-RO): `ReadOnly` (`AD=0, WD=1`)
/// - Key 1 (host UI shell): `NoAccess` (`AD=1, WD=1`)
/// - `pku_key`: `ReadWrite` (`AD=0, WD=0`)
/// - All other keys `2..=15` (`!= pku_key`): `NoAccess` (`AD=1, WD=1`)
pub const fn pkru_for_compartment(pku_key: u8) -> Result<u32, CompartmentError> {
    if pku_key < FIRST_COMPARTMENT_PKU_KEY || pku_key > LAST_COMPARTMENT_PKU_KEY {
        return Err(CompartmentError::InvalidPkuKey(pku_key));
    }
    // Start with Key 0 = ReadOnly (0b10), Keys 1..=15 = NoAccess (0b11).
    let base = 0xFFFF_FFFEu32;
    // Clear both AD and WD bits for the target compartment key -> ReadWrite (0b00).
    Ok(base & !pku_key_mask(pku_key))
}

/// Returns `true` if `pkru` allows reading memory tagged with `key`.
#[inline]
pub const fn pkru_can_read(pkru: u32, key: u8) -> bool {
    if key >= TOTAL_PKU_KEYS {
        return false;
    }
    (pkru & pku_ad_bit(key)) == 0
}

/// Returns `true` if `pkru` allows writing memory tagged with `key`.
///
/// On x86_64 PKU, writes require both `AD == 0` and `WD == 0`.
#[inline]
pub const fn pkru_can_write(pkru: u32, key: u8) -> bool {
    if key >= TOTAL_PKU_KEYS {
        return false;
    }
    (pkru & pku_key_mask(key)) == 0
}

/// Decodes the effective [`KeyAccess`] for `key` under a given `pkru` value.
#[inline]
pub const fn pkru_key_access(pkru: u32, key: u8) -> KeyAccess {
    if key >= TOTAL_PKU_KEYS {
        return KeyAccess::NoAccess;
    }
    if !pkru_can_read(pkru, key) {
        KeyAccess::NoAccess
    } else if pkru_can_write(pkru, key) {
        KeyAccess::ReadWrite
    } else {
        KeyAccess::ReadOnly
    }
}

/// Category of untrusted in-process compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompartmentKind {
    /// Browser renderer tab (Kaleidoscope / WebKit).
    BrowserTab,
    /// AV1 video decoder (`dav1d` / libaom).
    Av1Decoder,
    /// VP9 video decoder.
    Vp9Decoder,
    /// HEVC / H.265 video decoder.
    HevcDecoder,
    /// Untrusted image decoder (PNG/JPEG/WebP/AVIF/JXL).
    ImageDecoder,
    /// WebAssembly sandbox instance.
    WasmSandbox,
}

impl CompartmentKind {
    /// Default heap quota in 4 KiB pages for this compartment kind.
    pub const fn default_heap_quota_pages(self) -> usize {
        match self {
            Self::BrowserTab => 16_384,   // 64 MiB
            Self::Av1Decoder => 8_192,    // 32 MiB
            Self::Vp9Decoder => 6_144,    // 24 MiB
            Self::HevcDecoder => 8_192,   // 32 MiB
            Self::ImageDecoder => 4_096,  // 16 MiB
            Self::WasmSandbox => 8_192,   // 32 MiB
        }
    }

    /// Default private stack size in 4 KiB pages for this compartment kind.
    pub const fn default_stack_pages(self) -> usize {
        match self {
            Self::BrowserTab => 64,   // 256 KiB
            Self::Av1Decoder => 32,   // 128 KiB
            Self::Vp9Decoder => 32,   // 128 KiB
            Self::HevcDecoder => 32,  // 128 KiB
            Self::ImageDecoder => 16, // 64 KiB
            Self::WasmSandbox => 32,  // 128 KiB
        }
    }

    /// Fixed per-compartment in-process PKU overhead in bytes (guard pages,
    /// call-gate trampoline metadata, and PKU key bookkeeping).
    pub const fn pku_overhead_bytes(self) -> u64 {
        match self {
            Self::BrowserTab => 256 * 1024,   // 256 KiB
            Self::Av1Decoder => 128 * 1024,   // 128 KiB
            Self::Vp9Decoder => 128 * 1024,   // 128 KiB
            Self::HevcDecoder => 128 * 1024,  // 128 KiB
            Self::ImageDecoder => 64 * 1024,  // 64 KiB
            Self::WasmSandbox => 128 * 1024,  // 128 KiB
        }
    }

    /// Conservative multi-process OS baseline overhead in bytes for running
    /// this workload in a separate process (Chromium-style renderer/utility
    /// process: private page tables, dynamic linker, allocator arenas,
    /// runtime metadata, IPC channels, kernel task/mm structs).
    pub const fn multi_process_overhead_bytes(self) -> u64 {
        match self {
            Self::BrowserTab => 48 * 1024 * 1024,   // 48 MiB
            Self::Av1Decoder => 24 * 1024 * 1024,   // 24 MiB
            Self::Vp9Decoder => 20 * 1024 * 1024,   // 20 MiB
            Self::HevcDecoder => 24 * 1024 * 1024,  // 24 MiB
            Self::ImageDecoder => 16 * 1024 * 1024, // 16 MiB
            Self::WasmSandbox => 32 * 1024 * 1024,  // 32 MiB
        }
    }
}

/// Generation-tagged handle uniquely identifying a compartment instance.
///
/// Even when an internal slot or hardware PKU key is recycled, the monotonic
/// `generation` ensures stale handles are deterministically rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompartmentId {
    slot: u32,
    generation: u32,
}

impl CompartmentId {
    /// Returns the internal slot index.
    #[inline]
    pub const fn slot(self) -> u32 {
        self.slot
    }

    /// Returns the monotonic generation counter for this slot.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Packs `(generation, slot)` into a single 64-bit identifier.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.slot as u64)
    }
}

/// Configuration for creating a new compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompartmentConfig {
    /// Workload category.
    pub kind: CompartmentKind,
    /// Maximum heap pages (`4 KiB` each) the compartment may allocate.
    pub heap_quota_pages: usize,
    /// Private stack pages (`4 KiB` each) pre-allocated for the compartment.
    pub stack_pages: usize,
}

impl CompartmentConfig {
    /// Creates a configuration using recommended defaults for `kind`.
    pub const fn for_kind(kind: CompartmentKind) -> Self {
        Self {
            kind,
            heap_quota_pages: kind.default_heap_quota_pages(),
            stack_pages: kind.default_stack_pages(),
        }
    }
}

/// Current hardware PKU key residency of a compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyPlacement {
    /// Directly bound to hardware PKU key `2..=15` with a key-recycle epoch.
    Hardware { key: u8, key_epoch: u64 },
    /// Parked in the overflow multiplexing pool; promoted to a hardware key on entry.
    OverflowPooled,
    /// Released (compartment destroyed or fault-contained).
    Released,
}

/// Lifecycle state of a compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompartmentState {
    /// Active and eligible for execution.
    Active,
    /// Terminated and isolated due to a contained fault.
    Faulted(FaultReason),
    /// Cleanly shut down and reclaimed.
    Destroyed,
}

/// Reason a compartment faulted and required immediate containment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaultReason {
    /// Hardware PKU access violation (`#PF` with `PK` error bit).
    PkuAccessViolation { attempted_key: u8, is_write: bool },
    /// Out-of-bounds memory access inside compartment buffer/codec bitstream.
    OutOfBoundsAccess,
    /// Compartment attempted to exceed its heap quota.
    HeapQuotaExceeded,
    /// Compartment private stack overflow.
    StackOverflow,
    /// Execution time or instruction budget overrun.
    BudgetOverrun,
    /// Attempted unauthorized cross-compartment call.
    IllegalCrossCompartmentCall,
    /// Media codec internal decode trap (corrupt bitstream / arithmetic trap).
    CodecDecodeTrap,
}

/// Errors returned by [`CompartmentManager`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompartmentError {
    /// Slot index does not exist.
    InvalidCompartmentId,
    /// Generation mismatch (stale or recycled handle).
    StaleGeneration { expected: u32, provided: u32 },
    /// Compartment is no longer active (already faulted or destroyed).
    CompartmentNotActive,
    /// Refused unauthorized nested cross-compartment call.
    UnauthorizedNestedCall {
        current: CompartmentId,
        target: CompartmentId,
    },
    /// Call-gate nesting depth limit exceeded.
    MaxCallDepthExceeded { max_depth: u32 },
    /// Attempted to exit a compartment when currently in host mode.
    NotInCompartment,
    /// Attempted to exit a compartment other than the top of the call stack.
    MismatchedExitCompartment {
        expected: CompartmentId,
        provided: CompartmentId,
    },
    /// Requested heap allocation exceeds the compartment's configured quota.
    HeapQuotaExceeded {
        requested_pages: usize,
        remaining_pages: usize,
    },
    /// Requested stack size exceeds [`MAX_STACK_PAGES`] or is zero.
    InvalidStackPages { requested_pages: usize },
    /// Heap quota must be at least 1 page.
    ZeroHeapQuota,
    /// Attempted to free more heap pages than currently allocated.
    FreeExceedsAllocated {
        requested_free: usize,
        allocated: usize,
    },
    /// All 14 hardware PKU keys are currently pinned on the active call stack.
    NoEvictableHardwareKey,
    /// Hardware PKU key is outside the compartment range `2..=15`.
    InvalidPkuKey(u8),
    /// Cannot cleanly destroy a compartment that still has active frames on the call stack.
    CompartmentCurrentlyExecuting,
    /// Cannot authorize a call gate from a compartment to itself.
    SelfCallGateNotAllowed,
}

/// Result of entering a compartment via [`CompartmentManager::enter_compartment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnterTransition {
    pub compartment_id: CompartmentId,
    pub pku_key: u8,
    pub key_epoch: u64,
    pub previous_pkru: u32,
    pub active_pkru: u32,
    pub call_depth: u32,
    pub was_multiplexed: bool,
    pub evicted_compartment: Option<CompartmentId>,
}

/// Result of exiting a compartment via [`CompartmentManager::exit_compartment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExitTransition {
    pub compartment_id: CompartmentId,
    pub restored_pkru: u32,
    pub remaining_depth: u32,
}

/// Audit report produced by [`CompartmentManager::contain_fault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultContainmentReport {
    pub compartment_id: CompartmentId,
    pub kind: CompartmentKind,
    pub reason: FaultReason,
    pub reclaimed_pages: usize,
    pub zeroed_pages: usize,
    pub leaked_pages: usize,
    pub recycled_pku_key: Option<u8>,
    pub unwound_frames: u32,
    pub restored_pkru: u32,
    pub host_ui_unaffected: bool,
    pub surviving_compartments: usize,
}

/// Read-only snapshot of a compartment's live state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompartmentInfo {
    pub id: CompartmentId,
    pub kind: CompartmentKind,
    pub state: CompartmentState,
    pub placement: KeyPlacement,
    pub heap_quota_pages: usize,
    pub heap_allocated_pages: usize,
    pub stack_pages: usize,
    pub call_depth: u32,
    pub enter_count: u64,
}

/// Pure-integer RAM savings report comparing in-process PKU compartments
/// against a multi-process browser/codec architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySavingsReport {
    pub active_compartments: usize,
    pub live_compartment_pages: usize,
    pub pku_in_process_bytes: u64,
    pub multi_process_baseline_bytes: u64,
    pub saved_bytes: u64,
    /// Memory savings in basis points (`0..=10_000`, where `9500` = `95.00%`).
    pub savings_bps: u32,
    /// Integer memory savings percentage (`0..=100`).
    pub savings_percent: u32,
    /// Must always be `0`.
    pub leaked_pages: usize,
}

/// Aggregate operational statistics for [`CompartmentManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompartmentStats {
    pub active_compartments: usize,
    pub hw_keys_in_use: usize,
    pub hw_keys_free: usize,
    pub overflow_pooled_compartments: usize,
    pub total_created: u64,
    pub total_destroyed: u64,
    pub faults_contained: u64,
    pub call_gate_transitions: u64,
    pub estimated_wrpkru_cycles: u64,
    pub blocked_cross_calls: u64,
    pub key_multiplex_evictions: u64,
    pub total_live_pages: usize,
    pub total_allocated_pages_ever: u64,
    pub total_reclaimed_pages_ever: u64,
    pub total_zeroed_pages_ever: u64,
    pub leaked_pages: usize,
}

#[derive(Debug, Clone)]
struct CompartmentSlot {
    generation: u32,
    occupied: bool,
    kind: CompartmentKind,
    state: CompartmentState,
    placement: KeyPlacement,
    heap_quota_pages: usize,
    heap_allocated_pages: usize,
    stack_pages: usize,
    call_depth: u32,
    enter_count: u64,
    last_used_tick: u64,
}

#[derive(Debug, Clone, Copy)]
struct HwKeySlot {
    owner_slot: Option<usize>,
    recycle_epoch: u64,
}

#[derive(Debug, Clone, Copy)]
struct CallFrame {
    compartment_id: CompartmentId,
    pku_key: u8,
    previous_pkru: u32,
}

/// Manages in-process hardware PKU compartments (`keys 2..=15`) with an LRU
/// overflow multiplexing pool, call-gate enforcement, fault containment, and
/// zero-leak memory accounting.
#[derive(Debug)]
pub struct CompartmentManager {
    slots: Vec<CompartmentSlot>,
    free_slots: Vec<usize>,
    hw_keys: [HwKeySlot; MAX_CONCURRENT_HW_KEYS],
    call_stack: Vec<CallFrame>,
    authorized_call_gates: Vec<(CompartmentId, CompartmentId)>,
    current_pkru: u32,
    max_call_depth: u32,
    host_alive: bool,
    lru_tick: u64,
    total_created: u64,
    total_destroyed: u64,
    faults_contained: u64,
    call_gate_transitions: u64,
    blocked_cross_calls: u64,
    key_multiplex_evictions: u64,
    total_live_pages: usize,
    total_allocated_pages_ever: u64,
    total_reclaimed_pages_ever: u64,
    total_zeroed_pages_ever: u64,
}

impl Default for CompartmentManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CompartmentManager {
    /// Creates a new manager initialized in host UI shell mode ([`PKRU_HOST_MODE`]).
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            hw_keys: [HwKeySlot {
                owner_slot: None,
                recycle_epoch: 1,
            }; MAX_CONCURRENT_HW_KEYS],
            call_stack: Vec::new(),
            authorized_call_gates: Vec::new(),
            current_pkru: PKRU_HOST_MODE,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            host_alive: true,
            lru_tick: 0,
            total_created: 0,
            total_destroyed: 0,
            faults_contained: 0,
            call_gate_transitions: 0,
            blocked_cross_calls: 0,
            key_multiplex_evictions: 0,
            total_live_pages: 0,
            total_allocated_pages_ever: 0,
            total_reclaimed_pages_ever: 0,
            total_zeroed_pages_ever: 0,
        }
    }

    /// Configures the maximum allowed call-gate nesting depth (clamped to `>= 1`).
    pub fn set_max_call_depth(&mut self, max_depth: u32) {
        self.max_call_depth = if max_depth == 0 { 1 } else { max_depth };
    }

    /// Returns the current hardware `PKRU` register value.
    #[inline]
    pub const fn current_pkru(&self) -> u32 {
        self.current_pkru
    }

    /// Returns `true` if the host UI shell (key 1) is healthy and unaffected.
    #[inline]
    pub const fn host_alive(&self) -> bool {
        self.host_alive
    }

    /// Returns the currently executing compartment, or `None` when in host mode.
    pub fn active_compartment(&self) -> Option<CompartmentId> {
        self.call_stack.last().map(|f| f.compartment_id)
    }

    /// Returns the current call-gate nesting depth (`0` = host mode).
    #[inline]
    pub fn call_depth(&self) -> u32 {
        self.call_stack.len() as u32
    }

    /// Creates a new compartment with default quotas for `kind`.
    pub fn create_compartment(
        &mut self,
        kind: CompartmentKind,
    ) -> Result<CompartmentId, CompartmentError> {
        self.create_compartment_with_config(CompartmentConfig::for_kind(kind))
    }

    /// Creates a new compartment with explicit heap and stack quotas.
    ///
    /// Assigns a free hardware PKU key (`2..=15`) when available, or places
    /// the compartment in the overflow multiplexing pool when all 14 hardware
    /// keys are already occupied.
    pub fn create_compartment_with_config(
        &mut self,
        config: CompartmentConfig,
    ) -> Result<CompartmentId, CompartmentError> {
        if config.heap_quota_pages == 0 {
            return Err(CompartmentError::ZeroHeapQuota);
        }
        if config.stack_pages == 0 || config.stack_pages > MAX_STACK_PAGES {
            return Err(CompartmentError::InvalidStackPages {
                requested_pages: config.stack_pages,
            });
        }

        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(CompartmentSlot {
                generation: 0,
                occupied: false,
                kind: config.kind,
                state: CompartmentState::Destroyed,
                placement: KeyPlacement::Released,
                heap_quota_pages: 0,
                heap_allocated_pages: 0,
                stack_pages: 0,
                call_depth: 0,
                enter_count: 0,
                last_used_tick: 0,
            });
            idx
        };

        let next_gen = self.slots[slot_idx].generation.wrapping_add(1).max(1);
        let tick = self.next_tick();

        let placement = if let Some(hw_idx) = self.find_free_hw_key_index() {
            let key = FIRST_COMPARTMENT_PKU_KEY + (hw_idx as u8);
            self.hw_keys[hw_idx].owner_slot = Some(slot_idx);
            let key_epoch = self.hw_keys[hw_idx].recycle_epoch;
            KeyPlacement::Hardware { key, key_epoch }
        } else {
            KeyPlacement::OverflowPooled
        };

        let slot = &mut self.slots[slot_idx];
        slot.generation = next_gen;
        slot.occupied = true;
        slot.kind = config.kind;
        slot.state = CompartmentState::Active;
        slot.placement = placement;
        slot.heap_quota_pages = config.heap_quota_pages;
        slot.heap_allocated_pages = 0;
        slot.stack_pages = config.stack_pages;
        slot.call_depth = 0;
        slot.enter_count = 0;
        slot.last_used_tick = tick;

        // Account for pre-allocated private stack pages.
        self.total_live_pages = self.total_live_pages.saturating_add(config.stack_pages);
        self.total_allocated_pages_ever = self
            .total_allocated_pages_ever
            .saturating_add(config.stack_pages as u64);
        self.total_created = self.total_created.saturating_add(1);

        Ok(CompartmentId {
            slot: slot_idx as u32,
            generation: next_gen,
        })
    }

    /// Explicitly authorizes a host-mediated call gate from `caller` into `callee`.
    ///
    /// Without an explicit authorization, nested cross-compartment calls are
    /// always refused by [`Self::enter_compartment`].
    pub fn authorize_call_gate(
        &mut self,
        caller: CompartmentId,
        callee: CompartmentId,
    ) -> Result<(), CompartmentError> {
        if caller == callee {
            return Err(CompartmentError::SelfCallGateNotAllowed);
        }
        self.validate_active_slot(caller)?;
        self.validate_active_slot(callee)?;
        let edge = (caller, callee);
        if !self.authorized_call_gates.contains(&edge) {
            self.authorized_call_gates.push(edge);
        }
        Ok(())
    }

    /// Revokes a previously authorized cross-compartment call gate.
    pub fn revoke_call_gate(&mut self, caller: CompartmentId, callee: CompartmentId) {
        self.authorized_call_gates
            .retain(|&(a, b)| !(a == caller && b == callee));
    }

    /// Enters `id`, computing the exact `u32` `PKRU` isolation mask for its
    /// hardware PKU key and recording the call-gate transition.
    ///
    /// - Refuses unauthorized nested cross-compartment calls without mutating `PKRU`.
    /// - Promotes `OverflowPooled` compartments to a hardware key via LRU eviction
    ///   of an inactive compartment (`call_depth == 0`).
    /// - Guarantees the returned `active_pkru` denies all access to host UI (key 1)
    ///   and all sibling compartment keys.
    pub fn enter_compartment(
        &mut self,
        id: CompartmentId,
    ) -> Result<EnterTransition, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;

        // Check call-stack nesting policy before touching hardware keys or PKRU.
        if let Some(top) = self.call_stack.last() {
            let current = top.compartment_id;
            if current != id && !self.authorized_call_gates.contains(&(current, id)) {
                self.blocked_cross_calls = self.blocked_cross_calls.saturating_add(1);
                return Err(CompartmentError::UnauthorizedNestedCall {
                    current,
                    target: id,
                });
            }
            if (self.call_stack.len() as u32) >= self.max_call_depth {
                return Err(CompartmentError::MaxCallDepthExceeded {
                    max_depth: self.max_call_depth,
                });
            }
        }

        // Ensure compartment holds a hardware PKU key (multiplex via LRU if pooled).
        let (pku_key, key_epoch, was_multiplexed, evicted_compartment) =
            match self.slots[slot_idx].placement {
                KeyPlacement::Hardware { key, key_epoch } => (key, key_epoch, false, None),
                KeyPlacement::OverflowPooled => {
                    let (key, key_epoch, evicted) = self.promote_from_overflow(slot_idx)?;
                    (key, key_epoch, true, evicted)
                }
                KeyPlacement::Released => return Err(CompartmentError::CompartmentNotActive),
            };

        let active_pkru = pkru_for_compartment(pku_key)?;
        let previous_pkru = self.current_pkru;
        let tick = self.next_tick();

        self.call_stack.push(CallFrame {
            compartment_id: id,
            pku_key,
            previous_pkru,
        });
        let call_depth = self.call_stack.len() as u32;

        let slot = &mut self.slots[slot_idx];
        slot.call_depth = slot.call_depth.saturating_add(1);
        slot.enter_count = slot.enter_count.saturating_add(1);
        slot.last_used_tick = tick;

        self.current_pkru = active_pkru;
        self.call_gate_transitions = self.call_gate_transitions.saturating_add(1);

        Ok(EnterTransition {
            compartment_id: id,
            pku_key,
            key_epoch,
            previous_pkru,
            active_pkru,
            call_depth,
            was_multiplexed,
            evicted_compartment,
        })
    }

    /// Exits the currently executing compartment `id`, restoring the previous
    /// `PKRU` mask (either [`PKRU_HOST_MODE`] or the parent compartment's PKRU).
    pub fn exit_compartment(
        &mut self,
        id: CompartmentId,
    ) -> Result<ExitTransition, CompartmentError> {
        let top = match self.call_stack.last() {
            Some(frame) => *frame,
            None => return Err(CompartmentError::NotInCompartment),
        };
        if top.compartment_id != id {
            return Err(CompartmentError::MismatchedExitCompartment {
                expected: top.compartment_id,
                provided: id,
            });
        }

        let slot_idx = self.validate_active_slot(id)?;
        self.call_stack.pop();

        let slot = &mut self.slots[slot_idx];
        slot.call_depth = slot.call_depth.saturating_sub(1);

        self.current_pkru = top.previous_pkru;
        self.call_gate_transitions = self.call_gate_transitions.saturating_add(1);

        Ok(ExitTransition {
            compartment_id: id,
            restored_pkru: self.current_pkru,
            remaining_depth: self.call_stack.len() as u32,
        })
    }

    /// Allocates `pages` (`4 KiB` each) from `id`'s heap quota.
    pub fn alloc_heap_pages(
        &mut self,
        id: CompartmentId,
        pages: usize,
    ) -> Result<usize, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;
        let slot = &mut self.slots[slot_idx];
        let remaining = slot.heap_quota_pages.saturating_sub(slot.heap_allocated_pages);
        if pages > remaining {
            return Err(CompartmentError::HeapQuotaExceeded {
                requested_pages: pages,
                remaining_pages: remaining,
            });
        }

        slot.heap_allocated_pages += pages;
        let new_total = slot.heap_allocated_pages;
        self.total_live_pages = self.total_live_pages.saturating_add(pages);
        self.total_allocated_pages_ever = self
            .total_allocated_pages_ever
            .saturating_add(pages as u64);
        Ok(new_total)
    }

    /// Frees and zeroes `pages` (`4 KiB` each) from `id`'s heap.
    pub fn free_heap_pages(
        &mut self,
        id: CompartmentId,
        pages: usize,
    ) -> Result<usize, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;
        let slot = &mut self.slots[slot_idx];
        if pages > slot.heap_allocated_pages {
            return Err(CompartmentError::FreeExceedsAllocated {
                requested_free: pages,
                allocated: slot.heap_allocated_pages,
            });
        }

        slot.heap_allocated_pages -= pages;
        let new_total = slot.heap_allocated_pages;
        self.total_live_pages = self.total_live_pages.saturating_sub(pages);
        self.total_reclaimed_pages_ever = self
            .total_reclaimed_pages_ever
            .saturating_add(pages as u64);
        self.total_zeroed_pages_ever = self.total_zeroed_pages_ever.saturating_add(pages as u64);
        Ok(new_total)
    }

    /// Immediately isolates and terminates ONLY the faulting compartment `id`:
    /// - Unwinds any active call frames belonging to `id` and restores the
    ///   surviving caller's `PKRU` (host UI or parent compartment).
    /// - Zeroes and reclaims 100% of `id`'s heap + stack pages (0 leaked pages).
    /// - Recycles `id`'s hardware PKU key with a bumped key epoch.
    /// - Leaves the host UI shell and all sibling compartments completely alive.
    pub fn contain_fault(
        &mut self,
        id: CompartmentId,
        reason: FaultReason,
    ) -> Result<FaultContainmentReport, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;

        // Unwind any active call frames belonging to the faulting compartment.
        let mut unwound_frames: u32 = 0;
        let mut i = self.call_stack.len();
        while i > 0 {
            i -= 1;
            if self.call_stack[i].compartment_id == id {
                self.call_stack.remove(i);
                unwound_frames = unwound_frames.saturating_add(1);
            }
        }

        // Recompute active PKRU strictly from the surviving top of stack (or host mode).
        self.current_pkru = match self.call_stack.last() {
            Some(frame) => pkru_for_compartment(frame.pku_key).unwrap_or(PKRU_HOST_MODE),
            None => PKRU_HOST_MODE,
        };

        // Remove any call-gate authorizations referencing the killed compartment.
        self.authorized_call_gates
            .retain(|&(a, b)| a != id && b != id);

        let kind = self.slots[slot_idx].kind;
        let reclaimed_pages =
            self.slots[slot_idx].heap_allocated_pages + self.slots[slot_idx].stack_pages;
        let recycled_pku_key = self.release_hw_key_for_slot(slot_idx);

        // Zero and reclaim all pages.
        let slot = &mut self.slots[slot_idx];
        slot.heap_allocated_pages = 0;
        slot.stack_pages = 0;
        slot.call_depth = 0;
        slot.placement = KeyPlacement::Released;
        slot.state = CompartmentState::Faulted(reason);
        slot.occupied = false;

        self.free_slots.push(slot_idx);
        self.total_live_pages = self.total_live_pages.saturating_sub(reclaimed_pages);
        self.total_reclaimed_pages_ever = self
            .total_reclaimed_pages_ever
            .saturating_add(reclaimed_pages as u64);
        self.total_zeroed_pages_ever = self
            .total_zeroed_pages_ever
            .saturating_add(reclaimed_pages as u64);
        self.faults_contained = self.faults_contained.saturating_add(1);

        let surviving_compartments = self.active_compartment_count();
        let leaked_pages = self.compute_leaked_pages();

        Ok(FaultContainmentReport {
            compartment_id: id,
            kind,
            reason,
            reclaimed_pages,
            zeroed_pages: reclaimed_pages,
            leaked_pages,
            recycled_pku_key,
            unwound_frames,
            restored_pkru: self.current_pkru,
            host_ui_unaffected: self.host_alive,
            surviving_compartments,
        })
    }

    /// Cleanly destroys an idle compartment, zeroing and reclaiming all its
    /// heap and stack pages and recycling its hardware PKU key.
    pub fn destroy_compartment(&mut self, id: CompartmentId) -> Result<usize, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;
        if self.slots[slot_idx].call_depth > 0 {
            return Err(CompartmentError::CompartmentCurrentlyExecuting);
        }

        self.authorized_call_gates
            .retain(|&(a, b)| a != id && b != id);

        let reclaimed_pages =
            self.slots[slot_idx].heap_allocated_pages + self.slots[slot_idx].stack_pages;
        let _ = self.release_hw_key_for_slot(slot_idx);

        let slot = &mut self.slots[slot_idx];
        slot.heap_allocated_pages = 0;
        slot.stack_pages = 0;
        slot.placement = KeyPlacement::Released;
        slot.state = CompartmentState::Destroyed;
        slot.occupied = false;

        self.free_slots.push(slot_idx);
        self.total_live_pages = self.total_live_pages.saturating_sub(reclaimed_pages);
        self.total_reclaimed_pages_ever = self
            .total_reclaimed_pages_ever
            .saturating_add(reclaimed_pages as u64);
        self.total_zeroed_pages_ever = self
            .total_zeroed_pages_ever
            .saturating_add(reclaimed_pages as u64);
        self.total_destroyed = self.total_destroyed.saturating_add(1);

        Ok(reclaimed_pages)
    }

    /// Returns a read-only snapshot of `id` if the handle is valid and current.
    pub fn compartment_info(&self, id: CompartmentId) -> Result<CompartmentInfo, CompartmentError> {
        let slot_idx = self.validate_slot_generation(id)?;
        let slot = &self.slots[slot_idx];
        Ok(CompartmentInfo {
            id,
            kind: slot.kind,
            state: slot.state,
            placement: slot.placement,
            heap_quota_pages: slot.heap_quota_pages,
            heap_allocated_pages: slot.heap_allocated_pages,
            stack_pages: slot.stack_pages,
            call_depth: slot.call_depth,
            enter_count: slot.enter_count,
        })
    }

    /// Returns the hardware PKU key currently assigned to `id`, if resident.
    pub fn hardware_key_of(&self, id: CompartmentId) -> Result<Option<u8>, CompartmentError> {
        let slot_idx = self.validate_active_slot(id)?;
        match self.slots[slot_idx].placement {
            KeyPlacement::Hardware { key, .. } => Ok(Some(key)),
            KeyPlacement::OverflowPooled | KeyPlacement::Released => Ok(None),
        }
    }

    /// Returns the current recycle epoch for hardware PKU `key` (`2..=15`).
    pub fn hardware_key_epoch(&self, key: u8) -> Result<u64, CompartmentError> {
        if key < FIRST_COMPARTMENT_PKU_KEY || key > LAST_COMPARTMENT_PKU_KEY {
            return Err(CompartmentError::InvalidPkuKey(key));
        }
        Ok(self.hw_keys[(key - FIRST_COMPARTMENT_PKU_KEY) as usize].recycle_epoch)
    }

    /// Computes pure-integer RAM savings of active in-process PKU compartments
    /// relative to an equivalent multi-process browser/codec architecture.
    pub fn memory_savings(&self) -> MemorySavingsReport {
        let mut active_compartments: usize = 0;
        let mut pku_in_process_bytes: u64 = 0;
        let mut multi_process_baseline_bytes: u64 = 0;

        for slot in &self.slots {
            if slot.occupied && slot.state == CompartmentState::Active {
                active_compartments += 1;
                let payload_pages = (slot.heap_allocated_pages + slot.stack_pages) as u64;
                let payload_bytes = payload_pages.saturating_mul(PAGE_SIZE_BYTES as u64);
                pku_in_process_bytes = pku_in_process_bytes
                    .saturating_add(slot.kind.pku_overhead_bytes())
                    .saturating_add(payload_bytes);
                multi_process_baseline_bytes = multi_process_baseline_bytes
                    .saturating_add(slot.kind.multi_process_overhead_bytes())
                    .saturating_add(payload_bytes);
            }
        }

        let saved_bytes = multi_process_baseline_bytes.saturating_sub(pku_in_process_bytes);
        let savings_bps = if multi_process_baseline_bytes == 0 {
            0
        } else {
            ((saved_bytes.saturating_mul(10_000)) / multi_process_baseline_bytes) as u32
        };

        MemorySavingsReport {
            active_compartments,
            live_compartment_pages: self.total_live_pages,
            pku_in_process_bytes,
            multi_process_baseline_bytes,
            saved_bytes,
            savings_bps,
            savings_percent: savings_bps / 100,
            leaked_pages: self.compute_leaked_pages(),
        }
    }

    /// Returns aggregate operational statistics for the manager.
    pub fn stats(&self) -> CompartmentStats {
        let active_compartments = self.active_compartment_count();
        let hw_keys_in_use = self.hw_keys.iter().filter(|k| k.owner_slot.is_some()).count();
        let overflow_pooled_compartments = self
            .slots
            .iter()
            .filter(|s| {
                s.occupied
                    && s.state == CompartmentState::Active
                    && s.placement == KeyPlacement::OverflowPooled
            })
            .count();

        CompartmentStats {
            active_compartments,
            hw_keys_in_use,
            hw_keys_free: MAX_CONCURRENT_HW_KEYS - hw_keys_in_use,
            overflow_pooled_compartments,
            total_created: self.total_created,
            total_destroyed: self.total_destroyed,
            faults_contained: self.faults_contained,
            call_gate_transitions: self.call_gate_transitions,
            estimated_wrpkru_cycles: self
                .call_gate_transitions
                .saturating_mul(WRPKRU_ESTIMATED_CYCLES),
            blocked_cross_calls: self.blocked_cross_calls,
            key_multiplex_evictions: self.key_multiplex_evictions,
            total_live_pages: self.total_live_pages,
            total_allocated_pages_ever: self.total_allocated_pages_ever,
            total_reclaimed_pages_ever: self.total_reclaimed_pages_ever,
            total_zeroed_pages_ever: self.total_zeroed_pages_ever,
            leaked_pages: self.compute_leaked_pages(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.lru_tick = self.lru_tick.saturating_add(1);
        self.lru_tick
    }

    fn find_free_hw_key_index(&self) -> Option<usize> {
        self.hw_keys.iter().position(|k| k.owner_slot.is_none())
    }

    fn release_hw_key_for_slot(&mut self, slot_idx: usize) -> Option<u8> {
        if let KeyPlacement::Hardware { key, .. } = self.slots[slot_idx].placement {
            let hw_idx = (key - FIRST_COMPARTMENT_PKU_KEY) as usize;
            if self.hw_keys[hw_idx].owner_slot == Some(slot_idx) {
                self.hw_keys[hw_idx].owner_slot = None;
                self.hw_keys[hw_idx].recycle_epoch =
                    self.hw_keys[hw_idx].recycle_epoch.saturating_add(1);
                return Some(key);
            }
        }
        None
    }

    fn promote_from_overflow(
        &mut self,
        target_slot_idx: usize,
    ) -> Result<(u8, u64, Option<CompartmentId>), CompartmentError> {
        // First try a free hardware key (e.g. freed after a previous destroy/fault).
        if let Some(hw_idx) = self.find_free_hw_key_index() {
            let key = FIRST_COMPARTMENT_PKU_KEY + (hw_idx as u8);
            self.hw_keys[hw_idx].owner_slot = Some(target_slot_idx);
            let epoch = self.hw_keys[hw_idx].recycle_epoch;
            self.slots[target_slot_idx].placement = KeyPlacement::Hardware {
                key,
                key_epoch: epoch,
            };
            return Ok((key, epoch, None));
        }

        // Otherwise evict the least-recently-used inactive hardware-key owner.
        let mut victim: Option<(usize, usize, u64)> = None;
        for (hw_idx, hw_slot) in self.hw_keys.iter().enumerate() {
            if let Some(owner_idx) = hw_slot.owner_slot {
                let owner = &self.slots[owner_idx];
                if owner.occupied
                    && owner.state == CompartmentState::Active
                    && owner.call_depth == 0
                {
                    let tick = owner.last_used_tick;
                    match victim {
                        None => victim = Some((hw_idx, owner_idx, tick)),
                        Some((_, _, best_tick)) if tick < best_tick => {
                            victim = Some((hw_idx, owner_idx, tick));
                        }
                        _ => {}
                    }
                }
            }
        }

        let (hw_idx, victim_slot_idx, _) = victim.ok_or(CompartmentError::NoEvictableHardwareKey)?;
        let evicted_id = CompartmentId {
            slot: victim_slot_idx as u32,
            generation: self.slots[victim_slot_idx].generation,
        };

        // Demote victim to overflow pool and bump key epoch.
        self.slots[victim_slot_idx].placement = KeyPlacement::OverflowPooled;
        self.hw_keys[hw_idx].recycle_epoch = self.hw_keys[hw_idx].recycle_epoch.saturating_add(1);
        self.hw_keys[hw_idx].owner_slot = Some(target_slot_idx);

        let key = FIRST_COMPARTMENT_PKU_KEY + (hw_idx as u8);
        let epoch = self.hw_keys[hw_idx].recycle_epoch;
        self.slots[target_slot_idx].placement = KeyPlacement::Hardware {
            key,
            key_epoch: epoch,
        };
        self.key_multiplex_evictions = self.key_multiplex_evictions.saturating_add(1);

        Ok((key, epoch, Some(evicted_id)))
    }

    fn validate_slot_generation(&self, id: CompartmentId) -> Result<usize, CompartmentError> {
        let slot_idx = id.slot as usize;
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(CompartmentError::InvalidCompartmentId)?;
        if slot.generation != id.generation {
            return Err(CompartmentError::StaleGeneration {
                expected: slot.generation,
                provided: id.generation,
            });
        }
        Ok(slot_idx)
    }

    fn validate_active_slot(&self, id: CompartmentId) -> Result<usize, CompartmentError> {
        let slot_idx = self.validate_slot_generation(id)?;
        let slot = &self.slots[slot_idx];
        if !slot.occupied || slot.state != CompartmentState::Active {
            return Err(CompartmentError::CompartmentNotActive);
        }
        Ok(slot_idx)
    }

    fn active_compartment_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.occupied && s.state == CompartmentState::Active)
            .count()
    }

    fn compute_leaked_pages(&self) -> usize {
        let accounted = self
            .total_reclaimed_pages_ever
            .saturating_add(self.total_live_pages as u64);
        self.total_allocated_pages_ever.saturating_sub(accounted) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn host_pkru_mask_isolates_all_compartments() {
        // Key 0 (kernel/shared-RO): ReadOnly
        assert_eq!(
            pkru_key_access(PKRU_HOST_MODE, PKU_KEY_KERNEL_SHARED_RO),
            KeyAccess::ReadOnly
        );
        assert!(pkru_can_read(PKRU_HOST_MODE, 0));
        assert!(!pkru_can_write(PKRU_HOST_MODE, 0));

        // Key 1 (host UI shell): ReadWrite
        assert_eq!(
            pkru_key_access(PKRU_HOST_MODE, PKU_KEY_HOST_UI_SHELL),
            KeyAccess::ReadWrite
        );
        assert!(pkru_can_read(PKRU_HOST_MODE, 1));
        assert!(pkru_can_write(PKRU_HOST_MODE, 1));

        // Keys 2..=15: NoAccess by default in host mode
        for key in FIRST_COMPARTMENT_PKU_KEY..=LAST_COMPARTMENT_PKU_KEY {
            assert_eq!(pkru_key_access(PKRU_HOST_MODE, key), KeyAccess::NoAccess);
            assert!(!pkru_can_read(PKRU_HOST_MODE, key));
            assert!(!pkru_can_write(PKRU_HOST_MODE, key));
        }
    }

    #[test]
    fn pkru_for_compartment_rejects_reserved_and_oob_keys() {
        assert_eq!(
            pkru_for_compartment(PKU_KEY_KERNEL_SHARED_RO),
            Err(CompartmentError::InvalidPkuKey(0))
        );
        assert_eq!(
            pkru_for_compartment(PKU_KEY_HOST_UI_SHELL),
            Err(CompartmentError::InvalidPkuKey(1))
        );
        assert_eq!(
            pkru_for_compartment(16),
            Err(CompartmentError::InvalidPkuKey(16))
        );
        assert_eq!(
            pkru_for_compartment(255),
            Err(CompartmentError::InvalidPkuKey(255))
        );
    }

    #[test]
    fn create_all_six_compartment_kinds_with_distinct_hw_keys() {
        let mut mgr = CompartmentManager::new();
        let kinds = [
            CompartmentKind::BrowserTab,
            CompartmentKind::Av1Decoder,
            CompartmentKind::Vp9Decoder,
            CompartmentKind::HevcDecoder,
            CompartmentKind::ImageDecoder,
            CompartmentKind::WasmSandbox,
        ];

        let mut seen_keys = Vec::new();
        for kind in kinds {
            let id = mgr.create_compartment(kind).expect("create compartment");
            let info = mgr.compartment_info(id).expect("info");
            assert_eq!(info.kind, kind);
            assert_eq!(info.state, CompartmentState::Active);
            assert_eq!(info.heap_quota_pages, kind.default_heap_quota_pages());
            assert_eq!(info.stack_pages, kind.default_stack_pages());
            let hw_key = mgr.hardware_key_of(id).expect("hw key").expect("resident");
            assert!((FIRST_COMPARTMENT_PKU_KEY..=LAST_COMPARTMENT_PKU_KEY).contains(&hw_key));
            assert!(!seen_keys.contains(&hw_key));
            seen_keys.push(hw_key);
        }

        let stats = mgr.stats();
        assert_eq!(stats.active_compartments, 6);
        assert_eq!(stats.hw_keys_in_use, 6);
        assert_eq!(stats.hw_keys_free, 8);
        assert_eq!(stats.leaked_pages, 0);
    }

    #[test]
    fn pkru_cross_tab_isolation_matrix_for_all_14_hardware_keys() {
        let mut mgr = CompartmentManager::new();
        let mut tabs = Vec::new();
        for _ in 0..MAX_CONCURRENT_HW_KEYS {
            tabs.push(mgr.create_compartment(CompartmentKind::BrowserTab).unwrap());
        }

        for &tab_a in &tabs {
            let enter = mgr.enter_compartment(tab_a).unwrap();
            let pkru = enter.active_pkru;
            let key_a = enter.pku_key;

            // Key 0 (shared-RO) is readable, never writable.
            assert_eq!(pkru_key_access(pkru, 0), KeyAccess::ReadOnly);
            // Key 1 (host UI shell) is completely inaccessible (zero read/write).
            assert_eq!(pkru_key_access(pkru, 1), KeyAccess::NoAccess);
            assert!(!pkru_can_read(pkru, 1));
            assert!(!pkru_can_write(pkru, 1));

            // Own key is ReadWrite; every sibling key is NoAccess.
            for k in FIRST_COMPARTMENT_PKU_KEY..=LAST_COMPARTMENT_PKU_KEY {
                if k == key_a {
                    assert_eq!(pkru_key_access(pkru, k), KeyAccess::ReadWrite);
                    assert!(pkru_can_read(pkru, k));
                    assert!(pkru_can_write(pkru, k));
                } else {
                    assert_eq!(pkru_key_access(pkru, k), KeyAccess::NoAccess);
                    assert!(!pkru_can_read(pkru, k));
                    assert!(!pkru_can_write(pkru, k));
                }
            }

            let exit = mgr.exit_compartment(tab_a).unwrap();
            assert_eq!(exit.restored_pkru, PKRU_HOST_MODE);
        }

        assert_eq!(mgr.current_pkru(), PKRU_HOST_MODE);
        assert_eq!(mgr.stats().call_gate_transitions, 28);
        assert_eq!(
            mgr.stats().estimated_wrpkru_cycles,
            28 * WRPKRU_ESTIMATED_CYCLES
        );
    }

    #[test]
    fn enter_and_exit_tracks_call_depth_and_restores_host_pkru() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();

        assert_eq!(mgr.call_depth(), 0);
        assert_eq!(mgr.active_compartment(), None);

        let enter = mgr.enter_compartment(tab).unwrap();
        assert_eq!(enter.call_depth, 1);
        assert_eq!(enter.previous_pkru, PKRU_HOST_MODE);
        assert_eq!(mgr.current_pkru(), enter.active_pkru);
        assert_eq!(mgr.active_compartment(), Some(tab));
        assert!(!enter.was_multiplexed);

        let exit = mgr.exit_compartment(tab).unwrap();
        assert_eq!(exit.remaining_depth, 0);
        assert_eq!(exit.restored_pkru, PKRU_HOST_MODE);
        assert_eq!(mgr.current_pkru(), PKRU_HOST_MODE);
        assert_eq!(mgr.active_compartment(), None);
    }

    #[test]
    fn refuses_unauthorized_nested_cross_compartment_calls() {
        let mut mgr = CompartmentManager::new();
        let tab_a = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let tab_b = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();

        let enter_a = mgr.enter_compartment(tab_a).unwrap();
        let err = mgr.enter_compartment(tab_b).unwrap_err();
        assert_eq!(
            err,
            CompartmentError::UnauthorizedNestedCall {
                current: tab_a,
                target: tab_b
            }
        );

        // PKRU and call stack must be untouched after refused call.
        assert_eq!(mgr.current_pkru(), enter_a.active_pkru);
        assert_eq!(mgr.call_depth(), 1);
        assert_eq!(mgr.stats().blocked_cross_calls, 1);

        mgr.exit_compartment(tab_a).unwrap();
    }

    #[test]
    fn authorized_call_gate_allows_tab_to_av1_decoder_with_strict_isolation() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let av1 = mgr.create_compartment(CompartmentKind::Av1Decoder).unwrap();
        mgr.authorize_call_gate(tab, av1).unwrap();

        let enter_tab = mgr.enter_compartment(tab).unwrap();
        let enter_av1 = mgr.enter_compartment(av1).unwrap();

        assert_eq!(enter_av1.call_depth, 2);
        assert_eq!(enter_av1.previous_pkru, enter_tab.active_pkru);
        // While in AV1 decoder: AV1 key is RW, Tab key is NoAccess, Host key 1 is NoAccess!
        assert_eq!(
            pkru_key_access(enter_av1.active_pkru, enter_av1.pku_key),
            KeyAccess::ReadWrite
        );
        assert_eq!(
            pkru_key_access(enter_av1.active_pkru, enter_tab.pku_key),
            KeyAccess::NoAccess
        );
        assert_eq!(
            pkru_key_access(enter_av1.active_pkru, PKU_KEY_HOST_UI_SHELL),
            KeyAccess::NoAccess
        );

        // Exiting AV1 restores Tab's PKRU, then exiting Tab restores Host PKRU.
        let exit_av1 = mgr.exit_compartment(av1).unwrap();
        assert_eq!(exit_av1.restored_pkru, enter_tab.active_pkru);
        assert_eq!(exit_av1.remaining_depth, 1);

        let exit_tab = mgr.exit_compartment(tab).unwrap();
        assert_eq!(exit_tab.restored_pkru, PKRU_HOST_MODE);
        assert_eq!(exit_tab.remaining_depth, 0);
    }

    #[test]
    fn revoke_call_gate_blocks_subsequent_nested_calls() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let vp9 = mgr.create_compartment(CompartmentKind::Vp9Decoder).unwrap();

        mgr.authorize_call_gate(tab, vp9).unwrap();
        mgr.revoke_call_gate(tab, vp9);

        mgr.enter_compartment(tab).unwrap();
        assert_eq!(
            mgr.enter_compartment(vp9),
            Err(CompartmentError::UnauthorizedNestedCall {
                current: tab,
                target: vp9
            })
        );
        mgr.exit_compartment(tab).unwrap();
    }

    #[test]
    fn fault_containment_kills_crashing_av1_decoder_while_host_and_siblings_survive() {
        let mut mgr = CompartmentManager::new();
        let tab_a = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let tab_b = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let av1 = mgr.create_compartment(CompartmentKind::Av1Decoder).unwrap();

        mgr.alloc_heap_pages(tab_a, 128).unwrap();
        mgr.alloc_heap_pages(tab_b, 64).unwrap();
        mgr.alloc_heap_pages(av1, 512).unwrap();

        let av1_key = mgr.hardware_key_of(av1).unwrap().unwrap();
        let av1_epoch_before = mgr.hardware_key_epoch(av1_key).unwrap();
        let av1_stack = CompartmentKind::Av1Decoder.default_stack_pages();

        // Enter AV1 decoder and simulate an OOB bitstream crash.
        mgr.enter_compartment(av1).unwrap();
        let report = mgr
            .contain_fault(av1, FaultReason::CodecDecodeTrap)
            .unwrap();

        assert_eq!(report.compartment_id, av1);
        assert_eq!(report.kind, CompartmentKind::Av1Decoder);
        assert_eq!(report.reason, FaultReason::CodecDecodeTrap);
        assert_eq!(report.reclaimed_pages, 512 + av1_stack);
        assert_eq!(report.zeroed_pages, 512 + av1_stack);
        assert_eq!(report.leaked_pages, 0);
        assert_eq!(report.recycled_pku_key, Some(av1_key));
        assert_eq!(report.unwound_frames, 1);
        assert_eq!(report.restored_pkru, PKRU_HOST_MODE);
        assert!(report.host_ui_unaffected);
        assert_eq!(report.surviving_compartments, 2);

        // Key epoch bumped on recycle.
        assert_eq!(
            mgr.hardware_key_epoch(av1_key).unwrap(),
            av1_epoch_before + 1
        );

        // Host UI and sibling tabs are completely alive and functional.
        assert!(mgr.host_alive());
        assert_eq!(mgr.current_pkru(), PKRU_HOST_MODE);
        assert_eq!(mgr.call_depth(), 0);
        assert_eq!(
            mgr.compartment_info(tab_a).unwrap().heap_allocated_pages,
            128
        );
        assert_eq!(
            mgr.compartment_info(tab_b).unwrap().heap_allocated_pages,
            64
        );

        // Sibling tab A can still enter and exit normally.
        mgr.enter_compartment(tab_a).unwrap();
        mgr.exit_compartment(tab_a).unwrap();

        // Killed AV1 decoder cannot be re-entered.
        assert_eq!(
            mgr.enter_compartment(av1),
            Err(CompartmentError::CompartmentNotActive)
        );
        assert_eq!(mgr.stats().leaked_pages, 0);
    }

    #[test]
    fn fault_in_nested_av1_decoder_unwinds_cleanly_to_surviving_parent_tab() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let av1 = mgr.create_compartment(CompartmentKind::Av1Decoder).unwrap();
        mgr.authorize_call_gate(tab, av1).unwrap();

        let enter_tab = mgr.enter_compartment(tab).unwrap();
        mgr.enter_compartment(av1).unwrap();
        assert_eq!(mgr.call_depth(), 2);

        // AV1 triggers a PKU violation trying to touch Host UI key 1.
        let report = mgr
            .contain_fault(
                av1,
                FaultReason::PkuAccessViolation {
                    attempted_key: PKU_KEY_HOST_UI_SHELL,
                    is_write: true,
                },
            )
            .unwrap();

        assert_eq!(report.unwound_frames, 1);
        assert_eq!(report.restored_pkru, enter_tab.active_pkru);
        assert_eq!(mgr.current_pkru(), enter_tab.active_pkru);
        assert_eq!(mgr.call_depth(), 1);
        assert_eq!(mgr.active_compartment(), Some(tab));
        assert_eq!(report.leaked_pages, 0);

        // Parent tab exits cleanly back to host.
        let exit_tab = mgr.exit_compartment(tab).unwrap();
        assert_eq!(exit_tab.restored_pkru, PKRU_HOST_MODE);
    }

    #[test]
    fn pku_key_reuse_and_generation_safety_rejects_stale_handles() {
        let mut mgr = CompartmentManager::new();
        let old_id = mgr.create_compartment(CompartmentKind::HevcDecoder).unwrap();
        let old_key = mgr.hardware_key_of(old_id).unwrap().unwrap();
        let old_epoch = mgr.hardware_key_epoch(old_key).unwrap();

        mgr.contain_fault(old_id, FaultReason::OutOfBoundsAccess)
            .unwrap();

        // Creating a new compartment reuses the freed slot and freed PKU key
        // with a strictly higher slot generation and hardware key epoch.
        let new_id = mgr.create_compartment(CompartmentKind::ImageDecoder).unwrap();
        assert_eq!(new_id.slot(), old_id.slot());
        assert!(new_id.generation() > old_id.generation());
        assert_ne!(new_id.as_u64(), old_id.as_u64());

        let new_key = mgr.hardware_key_of(new_id).unwrap().unwrap();
        assert_eq!(new_key, old_key);
        assert_eq!(mgr.hardware_key_epoch(new_key).unwrap(), old_epoch + 1);

        // Stale handle is deterministically rejected across all APIs.
        let expected_err = CompartmentError::StaleGeneration {
            expected: new_id.generation(),
            provided: old_id.generation(),
        };
        assert_eq!(mgr.enter_compartment(old_id), Err(expected_err));
        assert_eq!(mgr.alloc_heap_pages(old_id, 1), Err(expected_err));
        assert_eq!(mgr.destroy_compartment(old_id), Err(expected_err));
        assert_eq!(
            mgr.contain_fault(old_id, FaultReason::BudgetOverrun),
            Err(expected_err)
        );
    }

    #[test]
    fn overflow_multiplexing_pool_handles_more_than_14_compartments() {
        let mut mgr = CompartmentManager::new();
        let mut ids = Vec::new();
        for _ in 0..18 {
            ids.push(mgr.create_compartment(CompartmentKind::BrowserTab).unwrap());
        }

        let stats = mgr.stats();
        assert_eq!(stats.active_compartments, 18);
        assert_eq!(stats.hw_keys_in_use, MAX_CONCURRENT_HW_KEYS);
        assert_eq!(stats.hw_keys_free, 0);
        assert_eq!(stats.overflow_pooled_compartments, 4);

        // First 14 are resident in hardware keys; last 4 are overflow-pooled.
        for &id in &ids[..14] {
            assert!(mgr.hardware_key_of(id).unwrap().is_some());
        }
        for &id in &ids[14..] {
            assert_eq!(mgr.hardware_key_of(id).unwrap(), None);
        }

        // Entering an overflow-pooled compartment promotes it via LRU eviction.
        let pooled = ids[14];
        let enter = mgr.enter_compartment(pooled).unwrap();
        assert!(enter.was_multiplexed);
        assert_eq!(enter.evicted_compartment, Some(ids[0]));
        assert_eq!(mgr.hardware_key_of(pooled).unwrap(), Some(enter.pku_key));
        assert_eq!(mgr.hardware_key_of(ids[0]).unwrap(), None);
        assert_eq!(mgr.stats().key_multiplex_evictions, 1);

        mgr.exit_compartment(pooled).unwrap();

        // Re-entering evicted ids[0] promotes it again by evicting next LRU (ids[1]).
        let reenter = mgr.enter_compartment(ids[0]).unwrap();
        assert!(reenter.was_multiplexed);
        assert_eq!(reenter.evicted_compartment, Some(ids[1]));
        mgr.exit_compartment(ids[0]).unwrap();
        assert_eq!(mgr.stats().key_multiplex_evictions, 2);
    }

    #[test]
    fn heap_quota_enforcement_prevents_over_allocation_and_tracks_frees() {
        let mut mgr = CompartmentManager::new();
        let cfg = CompartmentConfig {
            kind: CompartmentKind::WasmSandbox,
            heap_quota_pages: 100,
            stack_pages: 16,
        };
        let id = mgr.create_compartment_with_config(cfg).unwrap();

        assert_eq!(mgr.alloc_heap_pages(id, 60).unwrap(), 60);
        assert_eq!(mgr.alloc_heap_pages(id, 40).unwrap(), 100);
        assert_eq!(
            mgr.alloc_heap_pages(id, 1),
            Err(CompartmentError::HeapQuotaExceeded {
                requested_pages: 1,
                remaining_pages: 0
            })
        );

        // Free 25 pages -> 75 allocated, 25 remaining.
        assert_eq!(mgr.free_heap_pages(id, 25).unwrap(), 75);
        assert_eq!(mgr.alloc_heap_pages(id, 25).unwrap(), 100);

        // Cannot free more than allocated.
        assert_eq!(
            mgr.free_heap_pages(id, 101),
            Err(CompartmentError::FreeExceedsAllocated {
                requested_free: 101,
                allocated: 100
            })
        );
        assert_eq!(mgr.stats().leaked_pages, 0);
    }

    #[test]
    fn rejects_invalid_zero_or_oversized_quotas() {
        let mut mgr = CompartmentManager::new();
        assert_eq!(
            mgr.create_compartment_with_config(CompartmentConfig {
                kind: CompartmentKind::ImageDecoder,
                heap_quota_pages: 0,
                stack_pages: 16,
            }),
            Err(CompartmentError::ZeroHeapQuota)
        );
        assert_eq!(
            mgr.create_compartment_with_config(CompartmentConfig {
                kind: CompartmentKind::ImageDecoder,
                heap_quota_pages: 64,
                stack_pages: 0,
            }),
            Err(CompartmentError::InvalidStackPages { requested_pages: 0 })
        );
        assert_eq!(
            mgr.create_compartment_with_config(CompartmentConfig {
                kind: CompartmentKind::ImageDecoder,
                heap_quota_pages: 64,
                stack_pages: MAX_STACK_PAGES + 1,
            }),
            Err(CompartmentError::InvalidStackPages {
                requested_pages: MAX_STACK_PAGES + 1
            })
        );
    }

    #[test]
    fn ram_savings_calculation_uses_pure_integer_math_and_beats_multiprocess() {
        let mut mgr = CompartmentManager::new();
        let empty = mgr.memory_savings();
        assert_eq!(empty.active_compartments, 0);
        assert_eq!(empty.saved_bytes, 0);
        assert_eq!(empty.savings_bps, 0);
        assert_eq!(empty.leaked_pages, 0);

        // Spawn 10 browser tabs + 2 AV1 decoders + 2 image decoders (14 total).
        for _ in 0..10 {
            let id = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
            mgr.alloc_heap_pages(id, 512).unwrap(); // 2 MiB live heap each
        }
        for _ in 0..2 {
            let id = mgr.create_compartment(CompartmentKind::Av1Decoder).unwrap();
            mgr.alloc_heap_pages(id, 256).unwrap(); // 1 MiB live heap each
        }
        for _ in 0..2 {
            let id = mgr.create_compartment(CompartmentKind::ImageDecoder).unwrap();
            mgr.alloc_heap_pages(id, 64).unwrap(); // 256 KiB live heap each
        }

        let report = mgr.memory_savings();
        assert_eq!(report.active_compartments, 14);
        assert!(report.multi_process_baseline_bytes > report.pku_in_process_bytes);
        assert_eq!(
            report.saved_bytes,
            report.multi_process_baseline_bytes - report.pku_in_process_bytes
        );
        // Should save > 85% RAM compared to 14 separate OS processes.
        assert!(report.savings_percent >= 85);
        assert!(report.savings_bps >= 8500 && report.savings_bps <= 10_000);
        assert_eq!(report.leaked_pages, 0);
    }

    #[test]
    fn clean_destroy_reclaims_all_pages_and_prevents_destroy_while_executing() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        mgr.alloc_heap_pages(tab, 200).unwrap();

        mgr.enter_compartment(tab).unwrap();
        assert_eq!(
            mgr.destroy_compartment(tab),
            Err(CompartmentError::CompartmentCurrentlyExecuting)
        );
        mgr.exit_compartment(tab).unwrap();

        let expected_pages = 200 + CompartmentKind::BrowserTab.default_stack_pages();
        let reclaimed = mgr.destroy_compartment(tab).unwrap();
        assert_eq!(reclaimed, expected_pages);

        let stats = mgr.stats();
        assert_eq!(stats.active_compartments, 0);
        assert_eq!(stats.hw_keys_in_use, 0);
        assert_eq!(stats.hw_keys_free, MAX_CONCURRENT_HW_KEYS);
        assert_eq!(stats.total_live_pages, 0);
        assert_eq!(stats.total_destroyed, 1);
        assert_eq!(stats.leaked_pages, 0);
    }

    #[test]
    fn exit_compartment_validates_stack_top_and_host_mode() {
        let mut mgr = CompartmentManager::new();
        let tab_a = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let tab_b = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();

        assert_eq!(
            mgr.exit_compartment(tab_a),
            Err(CompartmentError::NotInCompartment)
        );

        mgr.enter_compartment(tab_a).unwrap();
        assert_eq!(
            mgr.exit_compartment(tab_b),
            Err(CompartmentError::MismatchedExitCompartment {
                expected: tab_a,
                provided: tab_b
            })
        );
        mgr.exit_compartment(tab_a).unwrap();
    }

    #[test]
    fn max_call_depth_limit_is_enforced() {
        let mut mgr = CompartmentManager::new();
        mgr.set_max_call_depth(2);

        let a = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        let b = mgr.create_compartment(CompartmentKind::Av1Decoder).unwrap();
        let c = mgr.create_compartment(CompartmentKind::ImageDecoder).unwrap();

        mgr.authorize_call_gate(a, b).unwrap();
        mgr.authorize_call_gate(b, c).unwrap();

        mgr.enter_compartment(a).unwrap();
        mgr.enter_compartment(b).unwrap();
        assert_eq!(
            mgr.enter_compartment(c),
            Err(CompartmentError::MaxCallDepthExceeded { max_depth: 2 })
        );

        mgr.exit_compartment(b).unwrap();
        mgr.exit_compartment(a).unwrap();
    }

    #[test]
    fn self_call_gate_authorization_is_rejected() {
        let mut mgr = CompartmentManager::new();
        let tab = mgr.create_compartment(CompartmentKind::BrowserTab).unwrap();
        assert_eq!(
            mgr.authorize_call_gate(tab, tab),
            Err(CompartmentError::SelfCallGateNotAllowed)
        );
    }

    #[test]
    fn no_evictable_hardware_key_when_all_14_are_pinned_on_call_stack() {
        let mut mgr = CompartmentManager::new();
        mgr.set_max_call_depth(16);

        let mut ids = Vec::new();
        for _ in 0..15 {
            ids.push(mgr.create_compartment(CompartmentKind::WasmSandbox).unwrap());
        }

        // Chain authorized call gates across all 14 hardware-resident compartments + 15th pooled.
        for pair in ids.windows(2) {
            mgr.authorize_call_gate(pair[0], pair[1]).unwrap();
        }

        // Pin all 14 hardware keys on the call stack.
        for &id in &ids[..14] {
            mgr.enter_compartment(id).unwrap();
        }

        // Entering the 15th (overflow-pooled) must fail cleanly since all 14 HW keys are pinned.
        assert_eq!(
            mgr.enter_compartment(ids[14]),
            Err(CompartmentError::NoEvictableHardwareKey)
        );

        // Unwind cleanly.
        for &id in ids[..14].iter().rev() {
            mgr.exit_compartment(id).unwrap();
        }
        assert_eq!(mgr.current_pkru(), PKRU_HOST_MODE);
    }

    #[test]
    fn stress_churn_create_fault_destroy_has_zero_leaked_pages() {
        let mut mgr = CompartmentManager::new();
        let kinds = vec![
            CompartmentKind::BrowserTab,
            CompartmentKind::Av1Decoder,
            CompartmentKind::Vp9Decoder,
            CompartmentKind::HevcDecoder,
            CompartmentKind::ImageDecoder,
            CompartmentKind::WasmSandbox,
        ];

        for round in 0..40usize {
            let kind = kinds[round % kinds.len()];
            let id = mgr.create_compartment(kind).unwrap();
            mgr.alloc_heap_pages(id, 32 + (round % 17)).unwrap();
            mgr.enter_compartment(id).unwrap();
            if round % 3 == 0 {
                let rep = mgr.contain_fault(id, FaultReason::BudgetOverrun).unwrap();
                assert_eq!(rep.leaked_pages, 0);
            } else {
                mgr.exit_compartment(id).unwrap();
                mgr.destroy_compartment(id).unwrap();
            }
        }

        let stats = mgr.stats();
        assert_eq!(stats.active_compartments, 0);
        assert_eq!(stats.total_live_pages, 0);
        assert_eq!(stats.leaked_pages, 0);
        assert_eq!(
            stats.total_allocated_pages_ever,
            stats.total_reclaimed_pages_ever
        );
        assert_eq!(
            stats.total_reclaimed_pages_ever,
            stats.total_zeroed_pages_ever
        );
    }
}
