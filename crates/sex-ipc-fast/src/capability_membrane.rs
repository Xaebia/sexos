// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! O(1) Revocable Capability Membrane Proxy.
//!
//! Provides deterministic, zero-heap, `#![no_std]`-compatible capability
//! membranes with constant-time subtree revocation, strict monotonic rights
//! attenuation, and generation-tagged slot-reuse safety for SexOS IPC fast
//! paths:
//!
//! - **Membrane Registry ([`MembraneRegistry`], [`Membrane`], [`MembraneId`]):**
//!   Manages a fixed-capacity table of revocable capability membranes
//!   (`MAX_MEMBRANES = 128`) organized into bounded-depth trees
//!   (`depth: u8` up to `MAX_MEMBRANE_DEPTH = 8`). Each membrane records its
//!   `generation: u64`, `active: bool`, `parent_membrane: Option<MembraneId>`,
//!   `parent_generation: u64`, `max_rights_mask: u64`, and `depth: u8`.
//! - **O(1) Subtree Revocation (`revoke_membrane`, `validate_cap`):**
//!   Revoking a membrane increments its `generation` and sets `active = false`
//!   in strict `O(1)` time without walking delegated capabilities or child
//!   membranes. Validating a [`DelegatedCap`] walks only the bounded
//!   (`<= MAX_MEMBRANE_DEPTH`) ancestor membrane chain, checking
//!   `active && generation == recorded_gen` at every hop and
//!   `(effective_rights & required_rights) == required_rights`.
//! - **Strict Monotonic Attenuation (`derive_sub_membrane`, `delegate_cap`, `attenuate_cap`):**
//!   Enforces zero privilege escalation (`(child_rights & !parent_rights) == 0`),
//!   refuses chains exceeding `MAX_MEMBRANE_DEPTH`, and makes cycles
//!   structurally impossible.
//! - **Instant Re-use Safety:**
//!   Recycling a revoked slot always increments its `generation` monotonically
//!   and each child membrane binds to its parent's exact `parent_generation`,
//!   so stale [`DelegatedCap`]s—and descendants of a revoked parent whose slot
//!   was later reused—can never validate again.
//!
//! Pure `#![no_std]` (no `alloc` required), `#![forbid(unsafe_code)]`, zero
//! external dependencies, and pure integer arithmetic (`+soft-float` safe).

use core::fmt;

/// Maximum depth of a derived sub-membrane (`0` = root, `1..=8` = sub-membranes).
///
/// Ancestor walks during capability validation are bounded to at most
/// `MAX_MEMBRANE_DEPTH` ancestor hops (`O(1)` constant-time upper bound).
pub const MAX_MEMBRANE_DEPTH: u8 = 8;

/// Fixed capacity of membranes tracked in a [`MembraneRegistry`].
pub const MAX_MEMBRANES: usize = 128;

/// Capability right bitmask: no rights.
pub const RIGHT_NONE: u64 = 0;
/// Capability right bitmask: read access.
pub const RIGHT_READ: u64 = 1 << 0;
/// Capability right bitmask: write access.
pub const RIGHT_WRITE: u64 = 1 << 1;
/// Capability right bitmask: execute / invoke access.
pub const RIGHT_EXEC: u64 = 1 << 2;
/// Capability right bitmask: delegate / grant capability to another membrane.
pub const RIGHT_GRANT: u64 = 1 << 3;
/// Capability right bitmask: IPC send right.
pub const RIGHT_SEND: u64 = 1 << 4;
/// Capability right bitmask: IPC receive right.
pub const RIGHT_RECV: u64 = 1 << 5;
/// Capability right bitmask: memory / DMA mapping right.
pub const RIGHT_MAP: u64 = 1 << 6;
/// Capability right bitmask: revoke right.
pub const RIGHT_REVOKE: u64 = 1 << 7;
/// Capability right bitmask: all 64 right bits set.
pub const RIGHT_ALL: u64 = u64::MAX;

/// Opaque membrane slot identifier within a [`MembraneRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MembraneId(pub u32);

/// Monotonically assigned delegated capability identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CapId(pub u64);

/// Opaque target kernel / IPC object identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u64);

/// A revocable capability membrane node in a bounded-depth hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Membrane {
    /// Slot identifier of this membrane.
    pub id: MembraneId,
    /// Monotonically increasing generation counter for this slot.
    pub generation: u64,
    /// Whether this membrane is currently active (`false` once revoked).
    pub active: bool,
    /// Optional parent membrane (`None` for root membranes).
    pub parent_membrane: Option<MembraneId>,
    /// Parent's exact generation at the moment this sub-membrane was derived.
    ///
    /// Ensures that if the parent is revoked and its slot is later recycled for
    /// a new membrane, this sub-membrane remains permanently invalidated.
    pub parent_generation: u64,
    /// Maximum capability rights bitmask allowed within this membrane.
    pub max_rights_mask: u64,
    /// Depth in the membrane tree (`0` for root, up to [`MAX_MEMBRANE_DEPTH`]).
    pub depth: u8,
}

impl Membrane {
    const fn empty(id: u32) -> Self {
        Self {
            id: MembraneId(id),
            generation: 0,
            active: false,
            parent_membrane: None,
            parent_generation: 0,
            max_rights_mask: 0,
            depth: 0,
        }
    }
}

/// A delegated capability bound to a specific membrane and generation.
///
/// Capabilities are lightweight value tokens; revoking the owning membrane (or
/// any of its ancestors) invalidates every delegated capability beneath it in
/// `O(1)` time without tracking or iterating over capability instances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DelegatedCap {
    /// Unique capability identifier.
    pub cap_id: CapId,
    /// Owning membrane slot.
    pub membrane_id: MembraneId,
    /// Owning membrane's generation when this capability was minted.
    pub membrane_gen: u64,
    /// Attenuated rights bitmask granted by this capability.
    pub rights_mask: u64,
    /// Target kernel / IPC object referenced by this capability.
    pub target_object_id: ObjectId,
}

/// Telemetry counters recorded by [`MembraneRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MembraneTelemetry {
    /// Total membranes created (roots + derived sub-membranes).
    pub membranes_created: u64,
    /// Total derived sub-membranes created.
    pub sub_membranes_derived: u64,
    /// Total delegated capabilities minted.
    pub caps_delegated: u64,
    /// Total capability validations that succeeded.
    pub validations_ok: u64,
    /// Total membrane revocations performed.
    pub revocations: u64,
    /// Total operations denied due to a revoked membrane, revoked ancestor,
    /// or stale generation replay.
    pub denied_revoked: u64,
    /// Total capability validations denied due to insufficient rights.
    pub denied_rights: u64,
    /// Total derivation or delegation attempts denied due to privilege
    /// escalation (`(requested & !allowed) != 0`).
    pub denied_escalation: u64,
    /// Total sub-membrane derivations denied due to exceeding
    /// [`MAX_MEMBRANE_DEPTH`].
    pub denied_depth: u64,
    /// Total previously revoked membrane slots recycled for new membranes.
    pub slots_recycled: u64,
}

/// Errors returned by [`MembraneRegistry`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MembraneError {
    /// All [`MAX_MEMBRANES`] slots are currently active.
    RegistryFull,
    /// The given membrane ID is out of bounds or has never been allocated.
    InvalidMembrane(MembraneId),
    /// The target membrane has been revoked.
    MembraneRevoked(MembraneId),
    /// The capability's recorded generation does not match the slot's current
    /// generation (e.g. stale replay after slot reuse).
    GenerationMismatch {
        membrane_id: MembraneId,
        expected: u64,
        actual: u64,
    },
    /// An ancestor membrane in the chain has been revoked or recycled.
    AncestorRevoked {
        cap_membrane: MembraneId,
        revoked_ancestor: MembraneId,
    },
    /// Requested rights exceed the allowed parent or membrane rights mask.
    PrivilegeEscalation { requested: u64, allowed: u64 },
    /// Deriving a child would exceed [`MAX_MEMBRANE_DEPTH`].
    MaxDepthExceeded { parent_depth: u8, max_depth: u8 },
    /// Ancestor chain exceeded bounded depth or violated strict depth ordering.
    CycleDetected(MembraneId),
    /// Capability is live, but lacks one or more required right bits.
    InsufficientRights { required: u64, held: u64 },
    /// Membrane is already inactive / revoked.
    AlreadyRevoked(MembraneId),
    /// Slot generation counter reached `u64::MAX` and cannot be bumped safely.
    GenerationOverflow(MembraneId),
}

impl fmt::Display for MembraneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RegistryFull => write!(f, "membrane registry is full"),
            Self::InvalidMembrane(id) => write!(f, "invalid membrane id {}", id.0),
            Self::MembraneRevoked(id) => write!(f, "membrane {} is revoked", id.0),
            Self::GenerationMismatch {
                membrane_id,
                expected,
                actual,
            } => write!(
                f,
                "membrane {} generation mismatch: cap has {}, slot has {}",
                membrane_id.0, expected, actual
            ),
            Self::AncestorRevoked {
                cap_membrane,
                revoked_ancestor,
            } => write!(
                f,
                "membrane {} invalidated by revoked ancestor {}",
                cap_membrane.0, revoked_ancestor.0
            ),
            Self::PrivilegeEscalation { requested, allowed } => write!(
                f,
                "privilege escalation denied: requested {:#x}, allowed {:#x}",
                requested, allowed
            ),
            Self::MaxDepthExceeded {
                parent_depth,
                max_depth,
            } => write!(
                f,
                "max membrane depth {} exceeded (parent depth {})",
                max_depth, parent_depth
            ),
            Self::CycleDetected(id) => write!(f, "cycle detected at membrane {}", id.0),
            Self::InsufficientRights { required, held } => write!(
                f,
                "insufficient rights: required {:#x}, held {:#x}",
                required, held
            ),
            Self::AlreadyRevoked(id) => write!(f, "membrane {} is already revoked", id.0),
            Self::GenerationOverflow(id) => {
                write!(f, "membrane {} generation counter overflow", id.0)
            }
        }
    }
}

/// Structural invariant violations detected by [`MembraneRegistry::verify_invariants`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantViolation {
    /// Slot index does not match `membrane.id`.
    SlotIdMismatch(u32),
    /// Active membrane has zero generation.
    ZeroGenerationActive(MembraneId),
    /// Active root membrane has non-zero depth.
    RootNonZeroDepth(MembraneId),
    /// Active membrane exceeds [`MAX_MEMBRANE_DEPTH`].
    DepthOutOfRange(MembraneId),
    /// Active child membrane has invalid parent ID.
    InvalidParent(MembraneId),
    /// Live child depth is not `parent.depth + 1`.
    NonMonotonicDepth(MembraneId),
    /// Live child holds rights not present in its live parent.
    NonMonotonicRights(MembraneId),
    /// Cycle detected while walking an active membrane's ancestors.
    Cycle(MembraneId),
}

#[derive(Debug, Clone, Copy)]
struct MembraneSlot {
    membrane: Membrane,
    allocated: bool,
}

impl MembraneSlot {
    const fn empty(id: u32) -> Self {
        Self {
            membrane: Membrane::empty(id),
            allocated: false,
        }
    }
}

/// O(1) Revocable Capability Membrane Registry.
///
/// Stores up to [`MAX_MEMBRANES`] membrane slots with monotonic per-slot
/// generation counters and bounded-depth (`<= MAX_MEMBRANE_DEPTH`) parent links.
#[derive(Debug, Clone)]
pub struct MembraneRegistry {
    slots: [MembraneSlot; MAX_MEMBRANES],
    next_cap_id: u64,
    telemetry: MembraneTelemetry,
}

impl Default for MembraneRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MembraneRegistry {
    /// Creates an empty [`MembraneRegistry`].
    pub const fn new() -> Self {
        let mut slots = [MembraneSlot::empty(0); MAX_MEMBRANES];
        let mut i = 0;
        while i < MAX_MEMBRANES {
            slots[i] = MembraneSlot::empty(i as u32);
            i += 1;
        }
        Self {
            slots,
            next_cap_id: 1,
            telemetry: MembraneTelemetry {
                membranes_created: 0,
                sub_membranes_derived: 0,
                caps_delegated: 0,
                validations_ok: 0,
                revocations: 0,
                denied_revoked: 0,
                denied_rights: 0,
                denied_escalation: 0,
                denied_depth: 0,
                slots_recycled: 0,
            },
        }
    }

    /// Returns a snapshot of registry telemetry counters.
    #[inline]
    pub const fn telemetry(&self) -> MembraneTelemetry {
        self.telemetry
    }

    /// Returns an immutable view of a membrane slot if allocated.
    #[inline]
    pub fn membrane(&self, id: MembraneId) -> Option<&Membrane> {
        let slot = self.slots.get(id.0 as usize)?;
        if slot.allocated {
            Some(&slot.membrane)
        } else {
            None
        }
    }

    /// Counts how many membrane slots are currently marked `active`.
    pub fn active_membrane_count(&self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < MAX_MEMBRANES {
            if self.slots[i].membrane.active {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Returns `true` if `id` is allocated, active, and every ancestor up to
    /// its root is active with matching generation.
    pub fn is_membrane_live(&self, id: MembraneId) -> bool {
        self.verify_chain(id, None).is_ok()
    }

    /// Creates a new root membrane (`depth = 0`, `parent_membrane = None`)
    /// with the specified `max_rights_mask`.
    ///
    /// If a previously revoked slot is recycled, its `generation` is
    /// monotonically incremented so stale capabilities from earlier lifetimes
    /// can never validate.
    pub fn create_root_membrane(&mut self, max_rights_mask: u64) -> Result<MembraneId, MembraneError> {
        let slot_idx = self.find_available_slot()?;
        let id = MembraneId(slot_idx as u32);
        let slot = &mut self.slots[slot_idx];

        let next_gen = slot
            .membrane
            .generation
            .checked_add(1)
            .ok_or(MembraneError::GenerationOverflow(id))?;
        let was_allocated = slot.allocated;

        slot.membrane = Membrane {
            id,
            generation: next_gen,
            active: true,
            parent_membrane: None,
            parent_generation: 0,
            max_rights_mask,
            depth: 0,
        };
        slot.allocated = true;

        self.telemetry.membranes_created = self.telemetry.membranes_created.saturating_add(1);
        if was_allocated {
            self.telemetry.slots_recycled = self.telemetry.slots_recycled.saturating_add(1);
        }

        Ok(id)
    }

    /// Derives a child sub-membrane under `parent_id` with strictly attenuated
    /// `max_rights_mask`.
    ///
    /// Enforces:
    /// 1. `parent_id` and its entire ancestor chain are live.
    /// 2. Strict monotonic attenuation: `(max_rights_mask & !parent_effective_rights) == 0`.
    /// 3. Depth bound: `parent.depth < MAX_MEMBRANE_DEPTH`.
    /// 4. Structural acyclicity (only inactive slots are allocated, so a child
    ///    can never alias its parent or any active ancestor).
    pub fn derive_sub_membrane(
        &mut self,
        parent_id: MembraneId,
        max_rights_mask: u64,
    ) -> Result<MembraneId, MembraneError> {
        let parent_effective_rights = match self.verify_chain(parent_id, None) {
            Ok(rights) => rights,
            Err(err) => {
                if Self::is_revocation_error(&err) {
                    self.telemetry.denied_revoked = self.telemetry.denied_revoked.saturating_add(1);
                }
                return Err(err);
            }
        };

        let parent = self.slots[parent_id.0 as usize].membrane;

        if (max_rights_mask & !parent_effective_rights) != 0 {
            self.telemetry.denied_escalation = self.telemetry.denied_escalation.saturating_add(1);
            return Err(MembraneError::PrivilegeEscalation {
                requested: max_rights_mask,
                allowed: parent_effective_rights,
            });
        }

        if parent.depth >= MAX_MEMBRANE_DEPTH {
            self.telemetry.denied_depth = self.telemetry.denied_depth.saturating_add(1);
            return Err(MembraneError::MaxDepthExceeded {
                parent_depth: parent.depth,
                max_depth: MAX_MEMBRANE_DEPTH,
            });
        }

        let slot_idx = self.find_available_slot()?;
        let id = MembraneId(slot_idx as u32);
        // Defensive cycle check: an active parent can never be selected as an inactive slot.
        if id == parent_id {
            return Err(MembraneError::CycleDetected(id));
        }

        let slot = &mut self.slots[slot_idx];
        let next_gen = slot
            .membrane
            .generation
            .checked_add(1)
            .ok_or(MembraneError::GenerationOverflow(id))?;
        let was_allocated = slot.allocated;

        slot.membrane = Membrane {
            id,
            generation: next_gen,
            active: true,
            parent_membrane: Some(parent_id),
            parent_generation: parent.generation,
            max_rights_mask,
            depth: parent.depth + 1,
        };
        slot.allocated = true;

        self.telemetry.membranes_created = self.telemetry.membranes_created.saturating_add(1);
        self.telemetry.sub_membranes_derived =
            self.telemetry.sub_membranes_derived.saturating_add(1);
        if was_allocated {
            self.telemetry.slots_recycled = self.telemetry.slots_recycled.saturating_add(1);
        }

        Ok(id)
    }

    /// Mints a [`DelegatedCap`] inside `membrane_id` for `target_object_id`
    /// with `rights_mask`.
    ///
    /// Enforces liveness of the full ancestor chain and strict monotonic
    /// attenuation (`(rights_mask & !effective_membrane_rights) == 0`).
    pub fn delegate_cap(
        &mut self,
        membrane_id: MembraneId,
        target_object_id: ObjectId,
        rights_mask: u64,
    ) -> Result<DelegatedCap, MembraneError> {
        let effective_rights = match self.verify_chain(membrane_id, None) {
            Ok(rights) => rights,
            Err(err) => {
                if Self::is_revocation_error(&err) {
                    self.telemetry.denied_revoked = self.telemetry.denied_revoked.saturating_add(1);
                }
                return Err(err);
            }
        };

        if (rights_mask & !effective_rights) != 0 {
            self.telemetry.denied_escalation = self.telemetry.denied_escalation.saturating_add(1);
            return Err(MembraneError::PrivilegeEscalation {
                requested: rights_mask,
                allowed: effective_rights,
            });
        }

        let membrane_gen = self.slots[membrane_id.0 as usize].membrane.generation;
        let cap_id = CapId(self.next_cap_id);
        self.next_cap_id = self.next_cap_id.saturating_add(1);
        self.telemetry.caps_delegated = self.telemetry.caps_delegated.saturating_add(1);

        Ok(DelegatedCap {
            cap_id,
            membrane_id,
            membrane_gen,
            rights_mask,
            target_object_id,
        })
    }

    /// Attenuates an existing [`DelegatedCap`] into a new capability bound to
    /// `target_membrane_id` with `new_rights_mask`.
    ///
    /// Enforces that `parent_cap` is live, `target_membrane_id` is live, and
    /// `new_rights_mask` is a subset of both `parent_cap.rights_mask` and
    /// `target_membrane_id`'s effective rights mask.
    pub fn attenuate_cap(
        &mut self,
        parent_cap: &DelegatedCap,
        target_membrane_id: MembraneId,
        new_rights_mask: u64,
    ) -> Result<DelegatedCap, MembraneError> {
        let parent_effective = match self.verify_chain(
            parent_cap.membrane_id,
            Some(parent_cap.membrane_gen),
        ) {
            Ok(rights) => rights & parent_cap.rights_mask,
            Err(err) => {
                if Self::is_revocation_error(&err) {
                    self.telemetry.denied_revoked = self.telemetry.denied_revoked.saturating_add(1);
                }
                return Err(err);
            }
        };

        let target_effective = match self.verify_chain(target_membrane_id, None) {
            Ok(rights) => rights,
            Err(err) => {
                if Self::is_revocation_error(&err) {
                    self.telemetry.denied_revoked = self.telemetry.denied_revoked.saturating_add(1);
                }
                return Err(err);
            }
        };

        let allowed = parent_effective & target_effective;
        if (new_rights_mask & !allowed) != 0 {
            self.telemetry.denied_escalation = self.telemetry.denied_escalation.saturating_add(1);
            return Err(MembraneError::PrivilegeEscalation {
                requested: new_rights_mask,
                allowed,
            });
        }

        let membrane_gen = self.slots[target_membrane_id.0 as usize]
            .membrane
            .generation;
        let cap_id = CapId(self.next_cap_id);
        self.next_cap_id = self.next_cap_id.saturating_add(1);
        self.telemetry.caps_delegated = self.telemetry.caps_delegated.saturating_add(1);

        Ok(DelegatedCap {
            cap_id,
            membrane_id: target_membrane_id,
            membrane_gen,
            rights_mask: new_rights_mask,
            target_object_id: parent_cap.target_object_id,
        })
    }

    /// Revokes `id` in strict `O(1)` time without walking delegated
    /// capabilities or descendant membranes.
    ///
    /// Increments `generation` and sets `active = false`. Returns the new
    /// post-revocation generation.
    pub fn revoke_membrane(&mut self, id: MembraneId) -> Result<u64, MembraneError> {
        let slot = self
            .slots
            .get_mut(id.0 as usize)
            .ok_or(MembraneError::InvalidMembrane(id))?;
        if !slot.allocated {
            return Err(MembraneError::InvalidMembrane(id));
        }
        if !slot.membrane.active {
            return Err(MembraneError::AlreadyRevoked(id));
        }

        let next_gen = slot
            .membrane
            .generation
            .checked_add(1)
            .ok_or(MembraneError::GenerationOverflow(id))?;

        slot.membrane.active = false;
        slot.membrane.generation = next_gen;
        self.telemetry.revocations = self.telemetry.revocations.saturating_add(1);

        Ok(next_gen)
    }

    /// Pure read-only validation of `cap` against `required_rights` in bounded
    /// `O(1)` time (`<= MAX_MEMBRANE_DEPTH` ancestor hops).
    ///
    /// Does not modify telemetry counters; use [`Self::validate_cap`] on the
    /// live enforcement path.
    pub fn check_cap(
        &self,
        cap: &DelegatedCap,
        required_rights: u64,
    ) -> Result<(), MembraneError> {
        let chain_rights = self.verify_chain(cap.membrane_id, Some(cap.membrane_gen))?;
        let effective_rights = cap.rights_mask & chain_rights;

        if (effective_rights & required_rights) != required_rights {
            return Err(MembraneError::InsufficientRights {
                required: required_rights,
                held: effective_rights,
            });
        }

        Ok(())
    }

    /// Validates `cap` against `required_rights` in bounded `O(1)` time
    /// (`<= MAX_MEMBRANE_DEPTH` ancestor hops) and updates registry telemetry.
    ///
    /// Revocation and generation checks run strictly before rights checks so a
    /// revoked capability is always accounted under `telemetry.denied_revoked`.
    pub fn validate_cap(
        &mut self,
        cap: &DelegatedCap,
        required_rights: u64,
    ) -> Result<(), MembraneError> {
        match self.check_cap(cap, required_rights) {
            Ok(()) => {
                self.telemetry.validations_ok = self.telemetry.validations_ok.saturating_add(1);
                Ok(())
            }
            Err(err) => {
                if Self::is_revocation_error(&err) {
                    self.telemetry.denied_revoked = self.telemetry.denied_revoked.saturating_add(1);
                } else if matches!(err, MembraneError::InsufficientRights { .. }) {
                    self.telemetry.denied_rights = self.telemetry.denied_rights.saturating_add(1);
                }
                Err(err)
            }
        }
    }

    /// Verifies structural invariants across all allocated membrane slots.
    pub fn verify_invariants(&self) -> Result<(), InvariantViolation> {
        for (idx, slot) in self.slots.iter().enumerate() {
            let m = &slot.membrane;
            if m.id.0 as usize != idx {
                return Err(InvariantViolation::SlotIdMismatch(idx as u32));
            }
            if !slot.allocated || !m.active {
                continue;
            }
            if m.generation == 0 {
                return Err(InvariantViolation::ZeroGenerationActive(m.id));
            }
            if m.depth > MAX_MEMBRANE_DEPTH {
                return Err(InvariantViolation::DepthOutOfRange(m.id));
            }
            match m.parent_membrane {
                None => {
                    if m.depth != 0 {
                        return Err(InvariantViolation::RootNonZeroDepth(m.id));
                    }
                }
                Some(parent_id) => {
                    let parent_slot = self
                        .slots
                        .get(parent_id.0 as usize)
                        .ok_or(InvariantViolation::InvalidParent(m.id))?;
                    if !parent_slot.allocated {
                        return Err(InvariantViolation::InvalidParent(m.id));
                    }
                    let parent = &parent_slot.membrane;
                    // Only enforce parent-child depth/rights monotonicity when the parent
                    // still represents the same live generation (revoked/recycled parents
                    // intentionally leave descendants unreachable via parent_generation).
                    if parent.active && parent.generation == m.parent_generation {
                        if m.depth != parent.depth.saturating_add(1) {
                            return Err(InvariantViolation::NonMonotonicDepth(m.id));
                        }
                        if (m.max_rights_mask & !parent.max_rights_mask) != 0 {
                            return Err(InvariantViolation::NonMonotonicRights(m.id));
                        }
                    }
                }
            }

            // Walk ancestor links with bounded hop counter to prove acyclicity.
            let mut curr = m;
            let mut hops: u8 = 0;
            while let Some(pid) = curr.parent_membrane {
                let pslot = self
                    .slots
                    .get(pid.0 as usize)
                    .ok_or(InvariantViolation::InvalidParent(curr.id))?;
                let p = &pslot.membrane;
                if !p.active || p.generation != curr.parent_generation {
                    break;
                }
                hops = hops.saturating_add(1);
                if hops > MAX_MEMBRANE_DEPTH || p.depth >= curr.depth {
                    return Err(InvariantViolation::Cycle(m.id));
                }
                curr = p;
            }
        }
        Ok(())
    }

    /// Walks the bounded (`<= MAX_MEMBRANE_DEPTH`) ancestor chain from
    /// `membrane_id` to its root, returning the intersection of all ancestor
    /// `max_rights_mask` values if every membrane along the chain is live and
    /// generation-matched.
    fn verify_chain(
        &self,
        membrane_id: MembraneId,
        expected_gen: Option<u64>,
    ) -> Result<u64, MembraneError> {
        let leaf_slot = self
            .slots
            .get(membrane_id.0 as usize)
            .ok_or(MembraneError::InvalidMembrane(membrane_id))?;
        if !leaf_slot.allocated {
            return Err(MembraneError::InvalidMembrane(membrane_id));
        }

        let leaf = &leaf_slot.membrane;
        if let Some(exp) = expected_gen {
            if !leaf.active {
                return Err(MembraneError::MembraneRevoked(membrane_id));
            }
            if leaf.generation != exp {
                return Err(MembraneError::GenerationMismatch {
                    membrane_id,
                    expected: exp,
                    actual: leaf.generation,
                });
            }
        } else if !leaf.active {
            return Err(MembraneError::MembraneRevoked(membrane_id));
        }

        let mut effective_rights = leaf.max_rights_mask;
        let mut curr = leaf;
        let mut hops: u8 = 0;

        while let Some(parent_id) = curr.parent_membrane {
            hops = hops.saturating_add(1);
            if hops > MAX_MEMBRANE_DEPTH {
                return Err(MembraneError::CycleDetected(parent_id));
            }

            let parent_slot = self
                .slots
                .get(parent_id.0 as usize)
                .ok_or(MembraneError::InvalidMembrane(parent_id))?;
            if !parent_slot.allocated {
                return Err(MembraneError::InvalidMembrane(parent_id));
            }

            let parent = &parent_slot.membrane;
            if !parent.active || parent.generation != curr.parent_generation {
                return Err(MembraneError::AncestorRevoked {
                    cap_membrane: membrane_id,
                    revoked_ancestor: parent_id,
                });
            }
            if parent.depth >= curr.depth {
                return Err(MembraneError::CycleDetected(parent_id));
            }

            effective_rights &= parent.max_rights_mask;
            curr = parent;
        }

        Ok(effective_rights)
    }

    /// Finds the first inactive slot with headroom to increment `generation`.
    fn find_available_slot(&self) -> Result<usize, MembraneError> {
        let mut i = 0;
        while i < MAX_MEMBRANES {
            let slot = &self.slots[i];
            if !slot.membrane.active && slot.membrane.generation < u64::MAX {
                return Ok(i);
            }
            i += 1;
        }
        Err(MembraneError::RegistryFull)
    }

    #[inline]
    const fn is_revocation_error(err: &MembraneError) -> bool {
        matches!(
            err,
            MembraneError::MembraneRevoked(_)
                | MembraneError::GenerationMismatch { .. }
                | MembraneError::AncestorRevoked { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_o1_revocation_invalidates_150_delegated_caps_instantly() {
        let mut reg = MembraneRegistry::new();
        let root = reg
            .create_root_membrane(RIGHT_READ | RIGHT_WRITE | RIGHT_SEND)
            .expect("create root");

        let mut caps = [DelegatedCap {
            cap_id: CapId(0),
            membrane_id: MembraneId(0),
            membrane_gen: 0,
            rights_mask: 0,
            target_object_id: ObjectId(0),
        }; 150];

        for (i, slot) in caps.iter_mut().enumerate() {
            *slot = reg
                .delegate_cap(root, ObjectId(1000 + i as u64), RIGHT_READ | RIGHT_SEND)
                .expect("delegate cap");
        }

        // All 150 caps validate prior to revocation.
        for cap in &caps {
            assert_eq!(reg.validate_cap(cap, RIGHT_READ), Ok(()));
        }
        assert_eq!(reg.telemetry().validations_ok, 150);

        // Single O(1) revocation invalidates all 150 caps immediately.
        let post_gen = reg.revoke_membrane(root).expect("revoke root");
        assert_eq!(post_gen, 2);
        assert_eq!(reg.telemetry().revocations, 1);

        for cap in &caps {
            assert_eq!(
                reg.validate_cap(cap, RIGHT_READ),
                Err(MembraneError::MembraneRevoked(root))
            );
        }
        assert_eq!(reg.telemetry().denied_revoked, 150);
    }

    #[test]
    fn test_nested_membrane_hierarchy_root_app_filter_child() {
        let mut reg = MembraneRegistry::new();
        let root = reg
            .create_root_membrane(RIGHT_READ | RIGHT_WRITE | RIGHT_EXEC | RIGHT_SEND)
            .expect("root");
        let app = reg
            .derive_sub_membrane(root, RIGHT_READ | RIGHT_WRITE | RIGHT_SEND)
            .expect("app");
        let filter = reg
            .derive_sub_membrane(app, RIGHT_READ | RIGHT_SEND)
            .expect("filter");
        let child = reg.derive_sub_membrane(filter, RIGHT_READ).expect("child");

        assert_eq!(reg.membrane(root).unwrap().depth, 0);
        assert_eq!(reg.membrane(app).unwrap().depth, 1);
        assert_eq!(reg.membrane(filter).unwrap().depth, 2);
        assert_eq!(reg.membrane(child).unwrap().depth, 3);

        let cap_root = reg.delegate_cap(root, ObjectId(1), RIGHT_EXEC).unwrap();
        let cap_app = reg.delegate_cap(app, ObjectId(2), RIGHT_WRITE).unwrap();
        let cap_filter = reg.delegate_cap(filter, ObjectId(3), RIGHT_SEND).unwrap();
        let cap_child = reg.delegate_cap(child, ObjectId(4), RIGHT_READ).unwrap();

        assert_eq!(reg.validate_cap(&cap_root, RIGHT_EXEC), Ok(()));
        assert_eq!(reg.validate_cap(&cap_app, RIGHT_WRITE), Ok(()));
        assert_eq!(reg.validate_cap(&cap_filter, RIGHT_SEND), Ok(()));
        assert_eq!(reg.validate_cap(&cap_child, RIGHT_READ), Ok(()));

        // Revoke `app` in O(1): `app`, `filter`, and `child` all fail, while `root` remains live.
        reg.revoke_membrane(app).expect("revoke app");

        assert_eq!(reg.validate_cap(&cap_root, RIGHT_EXEC), Ok(()));
        assert_eq!(
            reg.validate_cap(&cap_app, RIGHT_WRITE),
            Err(MembraneError::MembraneRevoked(app))
        );
        assert_eq!(
            reg.validate_cap(&cap_filter, RIGHT_SEND),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: filter,
                revoked_ancestor: app,
            })
        );
        assert_eq!(
            reg.validate_cap(&cap_child, RIGHT_READ),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: child,
                revoked_ancestor: app,
            })
        );
        assert_eq!(reg.telemetry().revocations, 1);
        assert_eq!(reg.telemetry().denied_revoked, 3);
    }

    #[test]
    fn test_monotonic_attenuation_and_privilege_escalation_refusal() {
        let mut reg = MembraneRegistry::new();
        let root = reg
            .create_root_membrane(RIGHT_READ | RIGHT_SEND)
            .expect("root");

        // Escalation via derive_sub_membrane must be refused.
        assert_eq!(
            reg.derive_sub_membrane(root, RIGHT_READ | RIGHT_WRITE),
            Err(MembraneError::PrivilegeEscalation {
                requested: RIGHT_READ | RIGHT_WRITE,
                allowed: RIGHT_READ | RIGHT_SEND,
            })
        );

        // Escalation via delegate_cap must be refused.
        assert_eq!(
            reg.delegate_cap(root, ObjectId(42), RIGHT_READ | RIGHT_EXEC),
            Err(MembraneError::PrivilegeEscalation {
                requested: RIGHT_READ | RIGHT_EXEC,
                allowed: RIGHT_READ | RIGHT_SEND,
            })
        );
        assert_eq!(reg.telemetry().denied_escalation, 2);

        // Equal or narrower rights succeed.
        let sub = reg.derive_sub_membrane(root, RIGHT_READ).expect("sub");
        let cap = reg
            .delegate_cap(sub, ObjectId(42), RIGHT_READ)
            .expect("cap");
        assert_eq!(reg.validate_cap(&cap, RIGHT_READ), Ok(()));

        // Sub-membrane cannot re-acquire parent's dropped RIGHT_SEND.
        assert_eq!(
            reg.delegate_cap(sub, ObjectId(42), RIGHT_SEND),
            Err(MembraneError::PrivilegeEscalation {
                requested: RIGHT_SEND,
                allowed: RIGHT_READ,
            })
        );
        assert_eq!(reg.telemetry().denied_escalation, 3);
    }

    #[test]
    fn test_attenuate_cap_monotonic_and_escalation_refusal() {
        let mut reg = MembraneRegistry::new();
        let root = reg
            .create_root_membrane(RIGHT_READ | RIGHT_WRITE | RIGHT_SEND)
            .unwrap();
        let sub = reg
            .derive_sub_membrane(root, RIGHT_READ | RIGHT_WRITE)
            .unwrap();

        let parent_cap = reg
            .delegate_cap(root, ObjectId(77), RIGHT_READ | RIGHT_SEND)
            .unwrap();

        // Trying to gain RIGHT_WRITE (allowed by `sub`, not by `parent_cap`) must fail.
        assert_eq!(
            reg.attenuate_cap(&parent_cap, sub, RIGHT_READ | RIGHT_WRITE),
            Err(MembraneError::PrivilegeEscalation {
                requested: RIGHT_READ | RIGHT_WRITE,
                allowed: RIGHT_READ,
            })
        );

        // Trying to keep RIGHT_SEND (allowed by `parent_cap`, not by `sub`) must fail.
        assert_eq!(
            reg.attenuate_cap(&parent_cap, sub, RIGHT_READ | RIGHT_SEND),
            Err(MembraneError::PrivilegeEscalation {
                requested: RIGHT_READ | RIGHT_SEND,
                allowed: RIGHT_READ,
            })
        );

        // Intersection (RIGHT_READ) succeeds and preserves target_object_id.
        let child_cap = reg.attenuate_cap(&parent_cap, sub, RIGHT_READ).unwrap();
        assert_eq!(child_cap.target_object_id, ObjectId(77));
        assert_eq!(child_cap.membrane_id, sub);
        assert_eq!(reg.validate_cap(&child_cap, RIGHT_READ), Ok(()));
    }

    #[test]
    fn test_max_depth_boundary_and_refusal() {
        let mut reg = MembraneRegistry::new();
        let mut current = reg.create_root_membrane(RIGHT_ALL).expect("depth 0");
        assert_eq!(reg.membrane(current).unwrap().depth, 0);

        for expected_depth in 1..=MAX_MEMBRANE_DEPTH {
            current = reg
                .derive_sub_membrane(current, RIGHT_READ | RIGHT_SEND)
                .expect("derive within max depth");
            assert_eq!(reg.membrane(current).unwrap().depth, expected_depth);
        }

        // Capability at depth == MAX_MEMBRANE_DEPTH validates cleanly.
        let deep_cap = reg
            .delegate_cap(current, ObjectId(99), RIGHT_READ)
            .expect("deep cap");
        assert_eq!(reg.validate_cap(&deep_cap, RIGHT_READ), Ok(()));

        // Attempting depth MAX_MEMBRANE_DEPTH + 1 is refused.
        assert_eq!(
            reg.derive_sub_membrane(current, RIGHT_READ),
            Err(MembraneError::MaxDepthExceeded {
                parent_depth: MAX_MEMBRANE_DEPTH,
                max_depth: MAX_MEMBRANE_DEPTH,
            })
        );
        assert_eq!(reg.telemetry().denied_depth, 1);
    }

    #[test]
    fn test_stale_generation_replay_after_slot_reuse() {
        let mut reg = MembraneRegistry::new();
        let m1 = reg.create_root_membrane(RIGHT_READ | RIGHT_WRITE).unwrap();
        assert_eq!(m1, MembraneId(0));
        assert_eq!(reg.membrane(m1).unwrap().generation, 1);

        let stale_cap = reg
            .delegate_cap(m1, ObjectId(500), RIGHT_READ | RIGHT_WRITE)
            .unwrap();
        assert_eq!(stale_cap.membrane_gen, 1);

        // Revoke slot 0 (generation 1 -> 2).
        assert_eq!(reg.revoke_membrane(m1), Ok(2));

        // Create a new root membrane: immediately recycles slot 0 with generation 3.
        let m2 = reg.create_root_membrane(RIGHT_READ | RIGHT_WRITE).unwrap();
        assert_eq!(m2, MembraneId(0));
        assert_eq!(reg.membrane(m2).unwrap().generation, 3);
        assert_eq!(reg.telemetry().slots_recycled, 1);

        // New cap in recycled slot validates.
        let fresh_cap = reg.delegate_cap(m2, ObjectId(500), RIGHT_READ).unwrap();
        assert_eq!(reg.validate_cap(&fresh_cap, RIGHT_READ), Ok(()));

        // Stale cap from generation 1 MUST NEVER validate against recycled slot 0 (gen 3).
        assert_eq!(
            reg.validate_cap(&stale_cap, RIGHT_READ),
            Err(MembraneError::GenerationMismatch {
                membrane_id: MembraneId(0),
                expected: 1,
                actual: 3,
            })
        );
        assert_eq!(reg.telemetry().denied_revoked, 1);
    }

    #[test]
    fn test_child_of_recycled_parent_slot_stays_revoked() {
        let mut reg = MembraneRegistry::new();
        let root1 = reg.create_root_membrane(RIGHT_READ | RIGHT_SEND).unwrap();
        let child = reg.derive_sub_membrane(root1, RIGHT_READ).unwrap();
        let child_cap = reg.delegate_cap(child, ObjectId(12), RIGHT_READ).unwrap();

        // Revoke root1 (slot 0: gen 1 -> 2).
        reg.revoke_membrane(root1).unwrap();

        // Recycle slot 0 for an unrelated root2 (slot 0: gen 2 -> 3, active = true).
        let root2 = reg.create_root_membrane(RIGHT_ALL).unwrap();
        assert_eq!(root2, root1);
        assert_eq!(reg.membrane(root2).unwrap().generation, 3);

        // Even though slot 0 is active again, `child` recorded `parent_generation = 1`,
        // so `child_cap` MUST remain permanently invalidated.
        assert_eq!(
            reg.validate_cap(&child_cap, RIGHT_READ),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: child,
                revoked_ancestor: root1,
            })
        );
        assert!(!reg.is_membrane_live(child));
        assert!(reg.is_membrane_live(root2));
        assert_eq!(reg.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_insufficient_rights_telemetry() {
        let mut reg = MembraneRegistry::new();
        let m = reg.create_root_membrane(RIGHT_READ | RIGHT_WRITE).unwrap();
        let ro_cap = reg.delegate_cap(m, ObjectId(7), RIGHT_READ).unwrap();

        assert_eq!(reg.validate_cap(&ro_cap, RIGHT_READ), Ok(()));
        assert_eq!(
            reg.validate_cap(&ro_cap, RIGHT_WRITE),
            Err(MembraneError::InsufficientRights {
                required: RIGHT_WRITE,
                held: RIGHT_READ,
            })
        );
        assert_eq!(
            reg.validate_cap(&ro_cap, RIGHT_READ | RIGHT_WRITE),
            Err(MembraneError::InsufficientRights {
                required: RIGHT_READ | RIGHT_WRITE,
                held: RIGHT_READ,
            })
        );

        let t = reg.telemetry();
        assert_eq!(t.validations_ok, 1);
        assert_eq!(t.denied_rights, 2);
        assert_eq!(t.denied_revoked, 0);
    }

    #[test]
    fn test_revocation_takes_precedence_over_rights_check() {
        let mut reg = MembraneRegistry::new();
        let m = reg.create_root_membrane(RIGHT_READ).unwrap();
        let cap = reg.delegate_cap(m, ObjectId(9), RIGHT_READ).unwrap();
        reg.revoke_membrane(m).unwrap();

        // Asking for RIGHT_WRITE on a revoked RIGHT_READ cap must report revocation,
        // not InsufficientRights.
        assert_eq!(
            reg.validate_cap(&cap, RIGHT_WRITE),
            Err(MembraneError::MembraneRevoked(m))
        );
        assert_eq!(reg.telemetry().denied_revoked, 1);
        assert_eq!(reg.telemetry().denied_rights, 0);
    }

    #[test]
    fn test_derive_and_delegate_refused_under_revoked_ancestor() {
        let mut reg = MembraneRegistry::new();
        let root = reg.create_root_membrane(RIGHT_ALL).unwrap();
        let app = reg.derive_sub_membrane(root, RIGHT_READ | RIGHT_SEND).unwrap();
        let filter = reg.derive_sub_membrane(app, RIGHT_READ).unwrap();

        reg.revoke_membrane(root).unwrap();

        assert_eq!(
            reg.derive_sub_membrane(filter, RIGHT_READ),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: filter,
                revoked_ancestor: root,
            })
        );
        assert_eq!(
            reg.delegate_cap(filter, ObjectId(55), RIGHT_READ),
            Err(MembraneError::AncestorRevoked {
                cap_membrane: filter,
                revoked_ancestor: root,
            })
        );
        assert_eq!(reg.telemetry().denied_revoked, 2);
    }

    #[test]
    fn test_registry_capacity_full_and_slot_recycling() {
        let mut reg = MembraneRegistry::new();
        let mut ids = [MembraneId(0); MAX_MEMBRANES];
        for slot in &mut ids {
            *slot = reg.create_root_membrane(RIGHT_READ).expect("allocate slot");
        }
        assert_eq!(reg.active_membrane_count(), MAX_MEMBRANES);

        // Next creation must fail with RegistryFull.
        assert_eq!(
            reg.create_root_membrane(RIGHT_READ),
            Err(MembraneError::RegistryFull)
        );

        // Revoke a middle slot and verify immediate safe recycling.
        let target = ids[MAX_MEMBRANES / 2];
        reg.revoke_membrane(target).unwrap();
        assert_eq!(reg.active_membrane_count(), MAX_MEMBRANES - 1);

        let recycled = reg.create_root_membrane(RIGHT_WRITE).unwrap();
        assert_eq!(recycled, target);
        assert_eq!(reg.membrane(recycled).unwrap().generation, 3);
        assert_eq!(reg.telemetry().slots_recycled, 1);
    }

    #[test]
    fn test_double_revoke_and_invalid_membrane_handling() {
        let mut reg = MembraneRegistry::new();

        // Out-of-bounds and never-allocated IDs.
        assert_eq!(
            reg.revoke_membrane(MembraneId(MAX_MEMBRANES as u32 + 5)),
            Err(MembraneError::InvalidMembrane(MembraneId(
                MAX_MEMBRANES as u32 + 5
            )))
        );
        assert_eq!(
            reg.revoke_membrane(MembraneId(0)),
            Err(MembraneError::InvalidMembrane(MembraneId(0)))
        );

        let m = reg.create_root_membrane(RIGHT_READ).unwrap();
        assert_eq!(reg.revoke_membrane(m), Ok(2));
        assert_eq!(reg.revoke_membrane(m), Err(MembraneError::AlreadyRevoked(m)));
        assert_eq!(reg.telemetry().revocations, 1);
    }

    #[test]
    fn test_telemetry_end_to_end_accounting() {
        let mut reg = MembraneRegistry::new();
        let r = reg.create_root_membrane(RIGHT_READ | RIGHT_SEND).unwrap();
        let c = reg.derive_sub_membrane(r, RIGHT_READ).unwrap();
        let cap = reg.delegate_cap(c, ObjectId(1), RIGHT_READ).unwrap();

        assert_eq!(reg.validate_cap(&cap, RIGHT_READ), Ok(()));
        assert!(reg.validate_cap(&cap, RIGHT_WRITE).is_err());
        assert!(reg.derive_sub_membrane(c, RIGHT_WRITE).is_err());

        reg.revoke_membrane(r).unwrap();
        assert!(reg.validate_cap(&cap, RIGHT_READ).is_err());

        // Recycle slot 0.
        let _r2 = reg.create_root_membrane(RIGHT_ALL).unwrap();

        let t = reg.telemetry();
        assert_eq!(t.membranes_created, 3);
        assert_eq!(t.sub_membranes_derived, 1);
        assert_eq!(t.caps_delegated, 1);
        assert_eq!(t.validations_ok, 1);
        assert_eq!(t.revocations, 1);
        assert_eq!(t.denied_revoked, 1);
        assert_eq!(t.denied_rights, 1);
        assert_eq!(t.denied_escalation, 1);
        assert_eq!(t.denied_depth, 0);
        assert_eq!(t.slots_recycled, 1);
    }

    #[test]
    fn test_registry_invariants_hold_across_complex_lifecycle() {
        let mut reg = MembraneRegistry::new();
        assert_eq!(reg.verify_invariants(), Ok(()));

        let r1 = reg
            .create_root_membrane(RIGHT_READ | RIGHT_WRITE | RIGHT_SEND | RIGHT_RECV)
            .unwrap();
        let a1 = reg
            .derive_sub_membrane(r1, RIGHT_READ | RIGHT_WRITE | RIGHT_SEND)
            .unwrap();
        let b1 = reg.derive_sub_membrane(a1, RIGHT_READ | RIGHT_SEND).unwrap();
        let c1 = reg.derive_sub_membrane(b1, RIGHT_READ).unwrap();
        assert_eq!(reg.verify_invariants(), Ok(()));

        // Revoke middle node and recycle its slot into a new independent tree.
        reg.revoke_membrane(a1).unwrap();
        assert_eq!(reg.verify_invariants(), Ok(()));

        let r2 = reg.create_root_membrane(RIGHT_EXEC | RIGHT_MAP).unwrap();
        assert_eq!(r2, a1);
        let a2 = reg.derive_sub_membrane(r2, RIGHT_EXEC).unwrap();
        assert_eq!(reg.verify_invariants(), Ok(()));

        // Descendants of old `a1` remain dead; new tree under `r2` is live.
        assert!(!reg.is_membrane_live(b1));
        assert!(!reg.is_membrane_live(c1));
        assert!(reg.is_membrane_live(r1));
        assert!(reg.is_membrane_live(r2));
        assert!(reg.is_membrane_live(a2));
    }
}
