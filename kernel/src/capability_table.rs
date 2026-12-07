//! Per-domain capability table (authority v2, plan #405 Phase 3, D1).
//!
//! Every slot is 32 bytes stored inline, no `Box` per capability. A slot holds
//! either a v2 object capability (Endpoint, Notification, Reply: object,
//! generation, rights, badge, all inline) or a pointer to one immutable record
//! of a BOOT-wired resource kind (PCI lease, region, grants), allocated once by
//! BOOT before the seal and never freed.
//!
//! BOOT populates the table and seals it. After the seal the legacy `insert`
//! paths still refuse, so resource authority stays exactly what BOOT wired. The
//! one runtime path that adds authority is `install` of an object capability
//! derived with `derive` from a capability the minter already holds with the
//! GRANT right; the chain always starts at a BOOT-held root, so nothing exists
//! without BOOT sanction.
//!
//! Revocation: removing a slot (`revoke`) or bumping an object's generation
//! (`OBJECTS.revoke`), which kills every copy in every table at once, because
//! an object capability is honoured only while its generation is live.
//! A domain's death bumps its incarnation and destroys the objects it owned
//! (`end_incarnation`), so no new call and no pending reply survives it.

pub use crate::cap_gate_rules::{
    next_generation, rights, MintError, ObjectCap, MAX_INCARNATIONS, MAX_OBJECTS, SLOT_COUNT,
};
use crate::cap_gate_rules::{
    pack_object_cap, unpack_object_cap, Generations as RawGenerations, RawCapTable, TAG_RECORD,
};
use crate::capability::{Capability, CapabilityData};

// ---------------------------------------------------------------------------
// Object and incarnation generations.

/// The live generation of every kernel object and of every domain's current
/// incarnation. Generation 0 is never live, so a zeroed capability is dead.
/// The words are kernel-written only and readable without a lock, so a
/// server can check a reply's liveness with one load.
#[repr(transparent)]
pub struct Generations(RawGenerations);

impl Generations {
    pub const fn new() -> Self {
        Self(RawGenerations::new())
    }
}

impl core::ops::Deref for Generations {
    type Target = RawGenerations;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub static OBJECTS: Generations = Generations::new();

// ---------------------------------------------------------------------------
// The table.

/// A lock-free capability table of 1,024 inline slots (32 KiB).
#[repr(transparent)]
pub struct CapabilityTable {
    raw: RawCapTable,
}

impl CapabilityTable {
    /// A new empty table straight on the heap. All-zero bytes are an empty,
    /// unsealed table, so the 32 KiB never pass through a kernel stack.
    pub fn new_boxed() -> *mut Self {
        let layout = core::alloc::Layout::new::<Self>();
        let table = unsafe { alloc::alloc::alloc_zeroed(layout) } as *mut Self;
        if table.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        table
    }

    pub fn seal(&self) {
        self.raw.seal();
    }

    pub fn is_sealed(&self) -> bool {
        self.raw.is_sealed()
    }

    /// BOOT only: place `data` in the next slot (wrapping, as before).
    pub fn insert(&self, data: CapabilityData) -> u32 {
        if self.is_sealed() {
            panic!("CAP: Attempted to insert capability into sealed table");
        }
        let id = self.raw.next_boot_slot();
        self.store(id, data);
        id
    }

    /// BOOT only: leave the next slot empty, keeping later slot numbers.
    pub fn skip(&self) {
        if self.is_sealed() {
            panic!("CAP: Attempted to skip a slot in a sealed table");
        }
        self.raw.skip_boot_slot();
    }

    /// BOOT only: place `data` in slot `id`, replacing what was there.
    pub fn insert_at(&self, id: u32, data: CapabilityData) {
        if self.is_sealed() {
            panic!("CAP: Attempted to insert_at into sealed table");
        }
        if self.raw.slot(id).is_some() {
            self.store(id, data);
        }
    }

    fn store(&self, id: u32, data: CapabilityData) {
        match data.object_tag() {
            Some((tag, cap)) => {
                self.raw
                    .store_raw(id, tag as u64, pack_object_cap(&cap), cap.rights as u64, cap.badge);
            }
            None => {
                // One immutable record per BOOT grant. A replaced or revoked
                // record is retained, never freed, so a racing copy is safe.
                let record = alloc::boxed::Box::leak(alloc::boxed::Box::new(Capability { id, data }));
                self.raw
                    .store_raw(id, TAG_RECORD, record as *const Capability as u64, 0, 0);
            }
        }
    }

    fn decode(id: u32, tag: u64, a: u64, b: u64, c: u64) -> Option<Capability> {
        if tag == TAG_RECORD {
            return Some(unsafe { *(a as *const Capability) });
        }
        CapabilityData::from_object_tag(tag as u8, unpack_object_cap(a, b, c))
            .map(|data| Capability { id, data })
    }

    pub fn find(&self, id: u32) -> Option<Capability> {
        let (tag, a, b, c) = self.raw.read_raw(id)?;
        Self::decode(id, tag, a, b, c)
    }

    /// The object capability in slot `id`, whatever its kind. Liveness is the
    /// caller's check (`OBJECTS.live`), made at the moment of use.
    pub fn object(&self, id: u32) -> Option<ObjectCap> {
        self.raw.read_object(id)
    }

    /// Derive a capability from the live object capability in slot `id`
    /// (see `ObjectCap::derive`), ready to `install` in a receiving table.
    /// A reply capability is one-shot and never derives.
    pub fn derive(
        &self,
        id: u32,
        rights: u32,
        badge: u64,
        objects: &Generations,
    ) -> Result<CapabilityData, MintError> {
        let (tag, cap) = self
            .raw
            .derive_raw(id, rights, badge, CapabilityData::REPLY_TAG, &objects.0)?;
        CapabilityData::from_object_tag(tag, cap).ok_or(MintError::NotHeld)
    }

    /// Runtime grant (D1): put an object capability in the first free slot,
    /// sealed or not. Only object kinds are accepted, so a BOOT-wired resource
    /// can never be minted after the seal.
    pub fn install(&self, data: CapabilityData) -> Result<u32, MintError> {
        let (tag, cap) = data.object_tag().ok_or(MintError::NotHeld)?;
        self.raw.install_object(tag, &cap)
    }

    /// Remove one capability. A lookup that read it before the removal is
    /// ordered before it; every later lookup sees an empty slot. Before the
    /// seal BOOT may refill the slot; after it only `install` can, and only
    /// with a newly derived object capability.
    pub fn revoke(&self, id: u32) -> Option<Capability> {
        let (tag, a, b, c) = self.raw.revoke_raw(id)?;
        Self::decode(id, tag, a, b, c)
    }

    /// Revoke everything a terminal incarnation held; returns the count.
    pub fn revoke_all(&self) -> u32 {
        (1..=SLOT_COUNT as u32)
            .filter(|&id| self.revoke(id).is_some())
            .count() as u32
    }

    /// True when no held capability satisfies `covers`. This inspects the
    /// actual slots; it is a check, not an assertion that revocation happened.
    pub fn holds_none(&self, covers: impl Fn(&CapabilityData) -> bool) -> bool {
        (1..=SLOT_COUNT as u32)
            .filter_map(|id| self.find(id))
            .all(|cap| !covers(&cap.data))
    }
}
