// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free rules for capability slots/generations/rights, PKU gates,
//! and x86-64 paging leaf transitions.
//!
//! Extracted from `kernel/src/{capability_table,gate,paging}.rs` so all policy,
//! encoding, atomic generation/slot tables, gate state tables, and PTE math run
//! directly in host unit tests while the kernel retains only Ring-0 HHDM writes,
//! `invlpg`/`CR3`/`PKRU`/`MSR` instructions, and static locks.

use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::paging_state::{
    Binding, CleanupRecord, CommitRecord, FramePoolGrant, MappingLedger, PagerMappingGrant,
    CLIENTS, DENIED, INVALID, PAGE, PAGES, READ, WRITE,
};

// ===========================================================================
// Capability rights, object caps, generation registry, and inline slot table
// ===========================================================================

/// Rights bits carried by every v2 object capability. A derived capability
/// holds a subset of its parent's rights.
pub mod rights {
    pub const READ: u32 = 1 << 0;
    pub const WRITE: u32 = 1 << 1;
    /// May derive and grant a capability with a subset of these rights.
    pub const GRANT: u32 = 1 << 2;
    /// Endpoint: may Call it. Notification: may signal it.
    pub const CALL: u32 = 1 << 3;
    /// Endpoint: may receive on it. Notification: may wait on it.
    pub const RECEIVE: u32 = 1 << 4;
    pub const ALL: u32 = READ | WRITE | GRANT | CALL | RECEIVE;
}

/// A v2 kernel-object capability: which object, which generation of it, what
/// the holder may do and the badge the kernel delivers with each use. Valid
/// only while `generation` equals the object's live generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectCap {
    pub object: u32,
    pub generation: u32,
    pub rights: u32,
    pub badge: u64,
}

/// Why a derivation or install was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MintError {
    /// No such slot, or the slot holds no object capability.
    NotHeld,
    /// The source lacks GRANT, or asked for rights it does not hold.
    Rights,
    /// The source is badged and the derivation tried to change the badge.
    Badge,
    /// The source's object generation is no longer live.
    Stale,
    /// The destination table has no free slot.
    Full,
}

impl ObjectCap {
    /// A child of `self` with `rights` narrowed and, for an unbadged parent
    /// only, a fresh `badge`. A badged parent can only pass its own badge on,
    /// so a server can tell its clients apart and a client cannot pose as
    /// another. Deriving never widens rights and never revives a dead object.
    pub fn derive(&self, rights: u32, badge: u64) -> Result<ObjectCap, MintError> {
        if self.rights & rights::GRANT == 0 || rights & !self.rights != 0 {
            return Err(MintError::Rights);
        }
        if self.badge != 0 && badge != self.badge {
            return Err(MintError::Badge);
        }
        Ok(ObjectCap {
            rights,
            badge,
            ..*self
        })
    }

    pub fn allows(&self, needed: u32) -> bool {
        self.rights & needed == needed
    }
}

/// Kernel objects (endpoints, notifications) that capabilities can name.
pub const MAX_OBJECTS: usize = 4096;
/// Domain ids whose incarnations are counted (matches `ipc::MAX_DOMAINS`).
pub const MAX_INCARNATIONS: usize = 1024;
/// Sentinel value for an unowned object slot.
pub const FREE_OWNER: u32 = u32::MAX;
/// Number of inline capability slots per domain table.
pub const SLOT_COUNT: usize = 1024;

pub const TAG_EMPTY: u64 = 0;
pub const TAG_RECORD: u64 = 1;
/// Low byte of `Slot::head` holds the tag.
pub const TAG_MASK: u64 = 0xff;
/// The high half of `Slot::head` is a write sequence: odd while a writer owns it.
pub const SEQ_ONE: u64 = 1 << 32;

const _: () = assert!(
    SLOT_COUNT.is_power_of_two()
        && MAX_OBJECTS.is_power_of_two()
        && MAX_INCARNATIONS.is_power_of_two()
);

/// The generation after `g`, skipping 0 on wrap so a zeroed capability
/// stays dead.
pub fn next_generation(g: u32) -> u32 {
    if g == u32::MAX {
        1
    } else {
        g + 1
    }
}

/// Spectre v1 (audit S10): an index from a register is bounds-checked by a
/// branch, which can be mispredicted. After the check the index is ANDed with
/// a mask computed by `cmp`+`sbb` (all ones when in range, else zero), so even
/// a speculative load stays inside the array. Plain Rust masking would be
/// folded away by the optimizer, which already knows the index is in range.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn spec_clamp(index: usize, len: usize) -> usize {
    let mask: usize;
    // SAFETY: register-only arithmetic, no memory or stack access.
    unsafe {
        core::arch::asm!(
            "cmp {i}, {l}", "sbb {m}, {m}",
            i = in(reg) index,
            l = in(reg) len,
            m = out(reg) mask,
            options(pure, nomem, nostack)
        );
    }
    index & mask
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub fn spec_clamp(index: usize, len: usize) -> usize {
    index & (len - 1)
}

/// The live generation of every kernel object and of every domain's current
/// incarnation. Generation 0 is never live, so a zeroed capability is dead.
/// The words are kernel-written only and readable without a lock, so a
/// server can check a reply's liveness with one load.
pub struct Generations {
    object_generation: [AtomicU32; MAX_OBJECTS],
    object_owner: [AtomicU32; MAX_OBJECTS],
    incarnation: [AtomicU32; MAX_INCARNATIONS],
}

impl Generations {
    pub const fn new() -> Self {
        Self {
            object_generation: [const { AtomicU32::new(1) }; MAX_OBJECTS],
            object_owner: [const { AtomicU32::new(FREE_OWNER) }; MAX_OBJECTS],
            incarnation: [const { AtomicU32::new(1) }; MAX_INCARNATIONS],
        }
    }

    /// Allocate an object owned by domain `owner`. Returns the root
    /// capability with every right and no badge; the owner hands out
    /// derived copies of it.
    pub fn create(&self, owner: u32) -> Option<ObjectCap> {
        if owner == FREE_OWNER {
            return None;
        }
        for (object, slot) in self.object_owner.iter().enumerate() {
            if slot
                .compare_exchange(FREE_OWNER, owner, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let generation = self.object_generation[object].load(Ordering::Acquire);
                return Some(ObjectCap {
                    object: object as u32,
                    generation,
                    rights: rights::ALL,
                    badge: 0,
                });
            }
        }
        None
    }

    pub fn owner(&self, object: u32) -> Option<u32> {
        if object as usize >= MAX_OBJECTS {
            return None;
        }
        let owner = self.object_owner[spec_clamp(object as usize, MAX_OBJECTS)]
            .load(Ordering::Acquire);
        (owner != FREE_OWNER).then_some(owner)
    }

    /// True while `cap` names a live object at its current generation.
    pub fn live(&self, cap: &ObjectCap) -> bool {
        let object = spec_clamp(cap.object as usize, MAX_OBJECTS);
        (cap.object as usize) < MAX_OBJECTS
            && self.object_owner[object].load(Ordering::Acquire) != FREE_OWNER
            && self.object_generation[object].load(Ordering::Acquire) == cap.generation
    }

    /// Revoke every capability to `object` at once; the object lives on at a
    /// new generation and its owner mints fresh roots from the returned one.
    pub fn revoke(&self, object: u32) -> Option<ObjectCap> {
        self.owner(object)?;
        let generation =
            self.bump(&self.object_generation[spec_clamp(object as usize, MAX_OBJECTS)]);
        Some(ObjectCap {
            object,
            generation,
            rights: rights::ALL,
            badge: 0,
        })
    }

    /// Revoke every capability to `object` and free it for reuse.
    pub fn destroy(&self, object: u32) -> bool {
        if self.owner(object).is_none() {
            return false;
        }
        let index = spec_clamp(object as usize, MAX_OBJECTS);
        self.bump(&self.object_generation[index]);
        self.object_owner[index].store(FREE_OWNER, Ordering::Release);
        true
    }

    /// The current incarnation generation of domain `pd`; reply capabilities
    /// to a caller carry it.
    pub fn incarnation(&self, pd: u32) -> u32 {
        if pd as usize >= MAX_INCARNATIONS {
            return 0;
        }
        self.incarnation[spec_clamp(pd as usize, MAX_INCARNATIONS)].load(Ordering::Acquire)
    }

    /// True while a reply capability's caller incarnation is still alive.
    pub fn caller_live(&self, pd: u32, generation: u32) -> bool {
        generation != 0 && self.incarnation(pd) == generation
    }

    /// A domain incarnation ended: every reply owed to it dies, and every
    /// object it owned is destroyed, so every capability naming one, in any
    /// table, is dead. Returns how many objects were destroyed.
    pub fn end_incarnation(&self, pd: u32) -> u32 {
        if (pd as usize) < MAX_INCARNATIONS {
            self.bump(&self.incarnation[spec_clamp(pd as usize, MAX_INCARNATIONS)]);
        }
        if pd == FREE_OWNER {
            return 0;
        }
        let mut destroyed = 0;
        for (object, owner) in self.object_owner.iter().enumerate() {
            if owner.load(Ordering::Acquire) == pd && self.destroy(object as u32) {
                destroyed += 1;
            }
        }
        destroyed
    }

    fn bump(&self, word: &AtomicU32) -> u32 {
        let mut current = word.load(Ordering::Acquire);
        loop {
            let next = next_generation(current);
            match word.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return next,
                Err(seen) => current = seen,
            }
        }
    }
}

/// Pack an object capability's `(generation, object)` pair into slot word `a`.
pub fn pack_object_cap(cap: &ObjectCap) -> u64 {
    ((cap.generation as u64) << 32) | (cap.object as u64)
}

/// Unpack an inline slot's `(a, b, c)` words back into an `ObjectCap`.
pub fn unpack_object_cap(a: u64, b: u64, c: u64) -> ObjectCap {
    ObjectCap {
        object: a as u32,
        generation: (a >> 32) as u32,
        rights: b as u32,
        badge: c,
    }
}

/// True while a seqlock writer owns the slot (odd sequence number).
pub fn slot_is_locked(head: u64) -> bool {
    head & SEQ_ONE != 0
}

/// Extract the tag byte from a slot header word.
pub fn slot_tag(head: u64) -> u64 {
    head & TAG_MASK
}

/// Advance the seqlock sequence to odd when acquiring a slot for writing.
pub fn slot_lock_head(head: u64) -> u64 {
    head.wrapping_add(SEQ_ONE)
}

/// Advance the seqlock sequence to even and install `tag` when publishing a slot.
pub fn slot_publish_head(locked: u64, tag: u64) -> u64 {
    (locked.wrapping_add(SEQ_ONE) & !TAG_MASK) | tag
}

/// True when `id` is a valid 1-based slot index in `1..=SLOT_COUNT`.
pub fn slot_is_valid_id(id: u32) -> bool {
    id != 0 && (id as usize) <= SLOT_COUNT
}

/// Convert a monotonic boot counter into a wrapping 1-based slot id.
pub fn slot_next_boot_id(counter: u32) -> u32 {
    counter % (SLOT_COUNT as u32) + 1
}

/// Validate that a slot's tag is a derivable object capability (not empty, not a
/// BOOT record, and not a one-shot reply capability).
pub fn validate_derive_tag(tag: u64, reply_tag: u8) -> Result<(), MintError> {
    if tag <= TAG_RECORD {
        return Err(MintError::NotHeld);
    }
    if tag as u8 == reply_tag {
        return Err(MintError::Rights);
    }
    Ok(())
}

/// One inline 32-byte slot: `head` = sequence << 32 | tag. For an object
/// capability `a` = generation << 32 | object, `b` = rights, `c` = badge; for
/// a BOOT record `a` is the record's address.
#[repr(C, align(32))]
pub struct RawSlot {
    head: AtomicU64,
    a: AtomicU64,
    b: AtomicU64,
    c: AtomicU64,
}

impl RawSlot {
    /// Seqlock read: a consistent `(tag, a, b, c)`, or `None` when empty.
    pub fn read(&self) -> Option<(u64, u64, u64, u64)> {
        loop {
            let head = self.head.load(Ordering::Acquire);
            if slot_is_locked(head) {
                core::hint::spin_loop();
                continue;
            }
            if slot_tag(head) == TAG_EMPTY {
                return None;
            }
            let (a, b, c) = (
                self.a.load(Ordering::Relaxed),
                self.b.load(Ordering::Relaxed),
                self.c.load(Ordering::Relaxed),
            );
            fence(Ordering::Acquire);
            if self.head.load(Ordering::Relaxed) == head {
                return Some((slot_tag(head), a, b, c));
            }
        }
    }

    /// Own the slot for writing if `accept(tag)`; returns the head to publish
    /// from. Writers to one slot are serialised by this CAS.
    pub fn lock(&self, accept: impl Fn(u64) -> bool) -> Option<u64> {
        loop {
            let head = self.head.load(Ordering::Acquire);
            if slot_is_locked(head) {
                core::hint::spin_loop();
                continue;
            }
            if !accept(slot_tag(head)) {
                return None;
            }
            let locked = slot_lock_head(head);
            if self
                .head
                .compare_exchange_weak(head, locked, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                // Seqlock writer: the odd head is ordered before the data stores.
                fence(Ordering::Release);
                return Some(locked);
            }
        }
    }

    pub fn publish(&self, locked: u64, tag: u64, a: u64, b: u64, c: u64) {
        self.a.store(a, Ordering::Relaxed);
        self.b.store(b, Ordering::Relaxed);
        self.c.store(c, Ordering::Relaxed);
        self.head
            .store(slot_publish_head(locked, tag), Ordering::Release);
    }

    fn clear_locked(&self, locked: u64) -> (u64, u64, u64, u64) {
        let (a, b, c) = (
            self.a.load(Ordering::Relaxed),
            self.b.load(Ordering::Relaxed),
            self.c.load(Ordering::Relaxed),
        );
        self.publish(locked, TAG_EMPTY, 0, 0, 0);
        (slot_tag(locked), a, b, c)
    }
}

/// Lock-free storage of `SLOT_COUNT` inline 32-byte capability slots (32 KiB),
/// page-aligned so all-zero bytes form an empty unsealed table.
#[repr(align(4096))]
pub struct RawCapTable {
    slots: [RawSlot; SLOT_COUNT],
    next_slot: AtomicU32,
    sealed: AtomicBool,
}

impl RawCapTable {
    pub fn seal(&self) {
        self.sealed.store(true, Ordering::SeqCst);
    }

    pub fn is_sealed(&self) -> bool {
        self.sealed.load(Ordering::Acquire)
    }

    pub fn slot(&self, id: u32) -> Option<&RawSlot> {
        if !slot_is_valid_id(id) {
            return None;
        }
        Some(&self.slots[spec_clamp((id as usize).wrapping_sub(1), SLOT_COUNT)])
    }

    pub fn next_boot_slot(&self) -> u32 {
        slot_next_boot_id(self.next_slot.fetch_add(1, Ordering::SeqCst))
    }

    pub fn skip_boot_slot(&self) {
        self.next_slot.fetch_add(1, Ordering::SeqCst);
    }

    pub fn store_raw(&self, id: u32, tag: u64, a: u64, b: u64, c: u64) {
        let Some(slot) = self.slot(id) else { return };
        let locked = slot.lock(|_| true).expect("accepts any tag");
        slot.publish(locked, tag, a, b, c);
    }

    pub fn read_raw(&self, id: u32) -> Option<(u64, u64, u64, u64)> {
        self.slot(id)?.read()
    }

    pub fn read_object(&self, id: u32) -> Option<ObjectCap> {
        let (tag, a, b, c) = self.slot(id)?.read()?;
        (tag > TAG_RECORD).then(|| unpack_object_cap(a, b, c))
    }

    pub fn derive_raw(
        &self,
        id: u32,
        rights: u32,
        badge: u64,
        reply_tag: u8,
        objects: &Generations,
    ) -> Result<(u8, ObjectCap), MintError> {
        let (tag, a, b, c) = self
            .slot(id)
            .and_then(RawSlot::read)
            .ok_or(MintError::NotHeld)?;
        validate_derive_tag(tag, reply_tag)?;
        let cap = unpack_object_cap(a, b, c);
        if !objects.live(&cap) {
            return Err(MintError::Stale);
        }
        Ok((tag as u8, cap.derive(rights, badge)?))
    }

    pub fn install_object(&self, tag: u8, cap: &ObjectCap) -> Result<u32, MintError> {
        for (index, slot) in self.slots.iter().enumerate() {
            if let Some(locked) = slot.lock(|t| t == TAG_EMPTY) {
                slot.publish(
                    locked,
                    tag as u64,
                    pack_object_cap(cap),
                    cap.rights as u64,
                    cap.badge,
                );
                return Ok(index as u32 + 1);
            }
        }
        Err(MintError::Full)
    }

    pub fn revoke_raw(&self, id: u32) -> Option<(u64, u64, u64, u64)> {
        let slot = self.slot(id)?;
        let locked = slot.lock(|t| t != TAG_EMPTY)?;
        Some(slot.clear_locked(locked))
    }
}

// ===========================================================================
// PKU Gate layout, policy, page-table walk, state table, and unwind frame
// ===========================================================================

pub const GATE_TSC_AUX: u32 = 0xC000_0103;
/// The gate frame key.
pub const GATE_FRAME_KEY: u8 = 5;
pub const GATE_PAGE: u64 = 4096;
pub const GATE_MATRIX: u64 = 0x3EFF_F000;
pub const GATE_STUBS: u64 = 0x3F00_0000;
pub const GATE_STUB_BYTES: u64 = 1024;
pub const GATE_MAX_STUBS: usize = 1024;
pub const GATE_MAX_AREAS: u64 = 1024;
pub const GATE_CALLEE_STACK_PAGES: u64 = 4;

/// Physical address mask for x86-64 4-level page-table entries (bits 51:12).
pub const PT_PHYS_MASK: u64 = 0x000F_FFFF_FFFF_F000;
/// Present (bit 0) + User (bit 2).
pub const PT_PRESENT_USER: u64 = 0b101;
/// Huge page bit (bit 7, PS) in PDPT/PD entries.
pub const PT_HUGE: u64 = 1 << 7;

/// Domain key configuration used to decide whether a protection domain is a
/// trusted service permitted to create or bind PKU gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateKeyConfig {
    pub max_domain: u32,
    pub frame_key: u8,
    pub record_key: u8,
    pub shared_program_key: u8,
    pub prog0_key: u8,
    pub prog2_key: u8,
    pub untrusted_key: u8,
}

/// Gates join trusted services only: never a program row, a record or the browser.
pub fn is_trusted_gate_domain(pd_id: u32, pku_key: u8, cfg: &GateKeyConfig) -> bool {
    pd_id >= 1
        && pd_id <= cfg.max_domain
        && pku_key != 0
        && pku_key != cfg.frame_key
        && pku_key != cfg.record_key
        && pku_key != cfg.shared_program_key
        && pku_key != cfg.prog0_key
        && pku_key != cfg.prog2_key
        && pku_key != cfg.untrusted_key
}

/// Validate a gate entry's PTE flags: must be user-accessible, executable, and
/// tagged with the owning domain's PKU key (bits 62:59).
pub fn valid_gate_entry_pte(pte: u64, user_bit: u64, nx_bit: u64, expected_pkey: u8) -> bool {
    pte & user_bit != 0 && pte & nx_bit == 0 && ((pte >> 59) & 0xF) as u8 == expected_pkey
}

/// Validate that caller and callee are distinct-key trusted domains.
pub fn valid_gate_bind_pair(
    caller_trusted: bool,
    callee_trusted: bool,
    caller_pkey: u8,
    callee_pkey: u8,
) -> bool {
    caller_trusted && callee_trusted && callee_pkey != caller_pkey
}

/// Virtual address of stub `id` (1-based).
pub fn gate_stub_va(id: u32) -> u64 {
    GATE_STUBS + (id as u64 - 1) * GATE_STUB_BYTES
}

/// Stub-page index for stub virtual address `at`.
pub fn gate_stub_page_index(at: u64) -> usize {
    ((at - GATE_STUBS) / GATE_PAGE) as usize
}

/// Byte offset within its 4 KiB page for stub virtual address `at`.
pub fn gate_stub_page_offset(at: u64) -> u64 {
    at % GATE_PAGE
}

/// Virtual address of stub backing page `page_index`.
pub fn gate_stub_page_va(page_index: usize) -> u64 {
    GATE_STUBS + page_index as u64 * GATE_PAGE
}

/// Virtual address of gate area `index`.
pub fn gate_area_va(areas: u64, index: u64, area_shift: u32) -> u64 {
    areas + (index << area_shift)
}

/// Total VA reservation size for all gate areas (`index 0..=GATE_MAX_AREAS`).
pub fn gate_areas_alloc_bytes(area_shift: u32) -> usize {
    ((GATE_MAX_AREAS + 1) << area_shift) as usize
}

/// Total VA reservation size for a callee stack plus its unmapped guard page.
pub fn gate_callee_stack_alloc_bytes() -> usize {
    ((GATE_CALLEE_STACK_PAGES + 1) * GATE_PAGE) as usize
}

/// Initial RSP (top of stack) for a callee stack allocated at `va`.
pub fn gate_callee_stack_top(va: u64) -> u64 {
    va + (GATE_CALLEE_STACK_PAGES + 1) * GATE_PAGE
}

/// True when `rip` lies inside the kernel-owned gate stub region.
pub fn is_in_gate_stub_range(rip: u64) -> bool {
    (GATE_STUBS..GATE_STUBS + GATE_MAX_STUBS as u64 * GATE_STUB_BYTES).contains(&rip)
}

/// True when a preempted task must preserve its live PKRU rather than
/// reverting to its owning domain's base PKRU.
pub fn should_keep_live_pkru(cs: u16, rip: u64, depth: u64) -> bool {
    cs & 3 == 3 && (is_in_gate_stub_range(rip) || depth != 0)
}

/// Decode `SYS_GATE` `rdi` into `(op, slot)`.
pub fn decode_gate_syscall(rdi: u64) -> (u64, u32) {
    (rdi & 0xFF, (rdi >> 8) as u32)
}

/// Encode a `SYS_GATE` result into `(rax_status, rsi_value)`.
pub fn encode_gate_syscall_result(result: Result<u64, u64>) -> (u64, u64) {
    match result {
        Ok(v) => (0, v),
        Err(e) => (e, 0),
    }
}

/// Byte offset into a 4-level x86-64 page table at `level` (3=PML4, 2=PDPT, 1=PD, 0=PT).
pub fn pt_level_offset(va: u64, level: u32) -> u64 {
    ((va >> (12 + 9 * level)) & 511) * 8
}

/// Result of inspecting one x86-64 page-table entry while walking user VA `va`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtWalkStep {
    /// Entry is not present or not user-accessible.
    Invalid,
    /// Descend into the next-level table at this physical address.
    NextTable(u64),
    /// Reached a leaf (4 KiB, 2 MiB, or 1 GiB): read 8-byte aligned word at `phys_base + word_offset`.
    Leaf { phys_base: u64, word_offset: u64 },
}

/// Evaluate one x86-64 page-table walk step for a user-mode read at `va`.
pub fn pt_walk_step(entry: u64, va: u64, level: u32) -> PtWalkStep {
    if entry & PT_PRESENT_USER != PT_PRESENT_USER {
        return PtWalkStep::Invalid;
    }
    let span = 1u64 << (12 + 9 * level);
    if level == 0 || (level < 3 && entry & PT_HUGE != 0) {
        let phys_base = entry & PT_PHYS_MASK & !(span - 1);
        let word_offset = (va & (span - 1)) & !7;
        PtWalkStep::Leaf {
            phys_base,
            word_offset,
        }
    } else {
        PtWalkStep::NextTable(entry & PT_PHYS_MASK)
    }
}

/// Walk a 4-level x86-64 page table rooted at `cr3_phys` to read the 8-byte
/// aligned user word at `va`.
pub fn pt_walk_user_word(
    cr3_phys: u64,
    va: u64,
    read_phys: impl Fn(u64, u64) -> u64,
) -> Option<u64> {
    let mut table = cr3_phys;
    for level in [3u32, 2, 1, 0] {
        let entry = read_phys(table, pt_level_offset(va, level));
        match pt_walk_step(entry, va, level) {
            PtWalkStep::Invalid => return None,
            PtWalkStep::NextTable(next) => table = next,
            PtWalkStep::Leaf {
                phys_base,
                word_offset,
            } => return Some(read_phys(phys_base, word_offset)),
        }
    }
    None
}

/// A registered PKU gate entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateRecord {
    pub object: u32,
    pub generation: u32,
    pub callee: u32,
    pub entry: u64,
    pub export: u64,
}

/// A bound stub connecting one caller domain to a gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundStub {
    pub object: u32,
    pub generation: u32,
    pub caller: u32,
    pub callee: u32,
}

/// One task's gate area: its slot-page bitmask (one bit per domain), frame page,
/// slot frames, and owning task pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateArea {
    pub mask: u64,
    pub frame: u64,
    pub slots: [u64; 64],
    pub task: usize,
}

/// Resolved target metadata for unwinding a callee fault back to its caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindTarget {
    pub caller: u32,
    pub callee: u32,
    pub slot_frame: u64,
    pub top_offset: u64,
}

/// Pure in-memory registry of PKU gates, bound stubs, stub backing pages,
/// matrix frame, and per-task gate areas.
pub struct GateState {
    pub gates: Vec<GateRecord>,
    /// By stub id - 1.
    pub stubs: Vec<BoundStub>,
    /// Frames of the stub pages, in VA order from `GATE_STUBS`.
    pub pages: Vec<u64>,
    pub matrix: u64,
    /// By area index (index 0 unused).
    pub areas: Vec<GateArea>,
}

impl GateState {
    pub const fn new() -> Self {
        Self {
            gates: Vec::new(),
            stubs: Vec::new(),
            pages: Vec::new(),
            matrix: 0,
            areas: Vec::new(),
        }
    }

    /// Drop dead gates and notify `on_dead_stub` with each 0-based stub index
    /// whose gate is no longer live.
    pub fn sweep(
        &mut self,
        is_live: impl Fn(u32, u32) -> bool,
        mut on_dead_stub: impl FnMut(usize),
    ) {
        self.gates.retain(|g| is_live(g.object, g.generation));
        if self.matrix == 0 {
            return;
        }
        for (i, b) in self.stubs.iter().enumerate() {
            if !is_live(b.object, b.generation) {
                on_dead_stub(i);
            }
        }
    }

    /// Register a new gate unless `export != 0` collides with an existing gate
    /// owned by the same callee.
    pub fn register_gate(&mut self, gate: GateRecord) -> Result<(), ()> {
        if gate.export != 0
            && self
                .gates
                .iter()
                .any(|g| g.callee == gate.callee && g.export == gate.export)
        {
            return Err(());
        }
        self.gates.push(gate);
        Ok(())
    }

    /// Look up a gate by `(object, generation)`.
    pub fn find_gate_by_cap(&self, object: u32, generation: u32) -> Option<GateRecord> {
        self.gates
            .iter()
            .find(|g| g.object == object && g.generation == generation)
            .copied()
    }

    /// Look up an exported gate by `(callee, export)` (export 0 is never exported).
    pub fn find_gate_by_export(&self, callee: u32, export: u64) -> Option<GateRecord> {
        if export == 0 {
            return None;
        }
        self.gates
            .iter()
            .find(|g| g.callee == callee && g.export == export)
            .copied()
    }

    /// Find an existing 1-based stub id for `(object, generation, caller)`.
    pub fn find_stub(&self, object: u32, generation: u32, caller: u32) -> Option<u32> {
        self.stubs
            .iter()
            .position(|b| b.object == object && b.generation == generation && b.caller == caller)
            .map(|i| i as u32 + 1)
    }

    /// Compute the next 1-based stub id, its VA, and its stub-page index, or
    /// `None` if `GATE_MAX_STUBS` has been reached.
    pub fn next_stub_slot(&self) -> Option<(u32, u64, usize)> {
        if self.stubs.len() >= GATE_MAX_STUBS {
            return None;
        }
        let id = self.stubs.len() as u32 + 1;
        let at = gate_stub_va(id);
        Some((id, at, gate_stub_page_index(at)))
    }

    /// Ensure sentinel area 0 exists so real area indices start at 1.
    pub fn ensure_area_zero(&mut self) {
        if self.areas.is_empty() {
            self.areas.push(GateArea {
                mask: !0,
                frame: 0,
                slots: [0; 64],
                task: 0,
            });
        }
    }

    /// Find a detached area whose previous task no longer references it, and
    /// reassign it to `task`. Returns `(area_index, frame_phys)`.
    pub fn reuse_area(
        &mut self,
        task: usize,
        is_detached: impl Fn(usize, usize) -> bool,
    ) -> Option<(u64, u64)> {
        let index = (1..self.areas.len()).find(|&i| is_detached(self.areas[i].task, i))?;
        self.areas[index].task = task;
        Some((index as u64, self.areas[index].frame))
    }

    /// Return the next area index if below `GATE_MAX_AREAS`.
    pub fn next_area_index(&self) -> Option<u64> {
        let index = self.areas.len() as u64;
        (index <= GATE_MAX_AREAS).then_some(index)
    }

    /// Append a newly allocated gate area.
    pub fn push_area(&mut self, frame: u64, task: usize) {
        self.areas.push(GateArea {
            mask: 0,
            frame,
            slots: [0; 64],
            task,
        });
    }

    /// True if area `index` already has a slot page for `pd_id`.
    pub fn area_has_slot(&self, index: usize, pd_id: u32) -> bool {
        self.areas[index].mask & (1u64 << pd_id) != 0
    }

    /// Record a newly mapped slot page for `pd_id` in area `index`.
    pub fn record_area_slot(&mut self, index: usize, pd_id: u32, slot_frame: u64) {
        self.areas[index].mask |= 1u64 << pd_id;
        self.areas[index].slots[pd_id as usize] = slot_frame;
    }

    /// Validate area `aux` and active call depth, then resolve the top call's
    /// caller, callee, and caller slot frame for unwinding.
    pub fn resolve_unwind(
        &self,
        aux: usize,
        depth: u64,
        max_depth: u64,
        frames_offset: u64,
        top_stub_id: impl FnOnce(u64, u64) -> u64,
    ) -> Option<(u64, UnwindTarget)> {
        let area = self.areas.get(aux).filter(|_| aux != 0)?;
        if depth == 0 || depth > max_depth {
            return None;
        }
        let top_offset = frames_offset + (depth - 1) * 8;
        let bound = (top_stub_id(area.frame, top_offset) as usize)
            .checked_sub(1)
            .and_then(|i| self.stubs.get(i))?;
        let slot_frame = area.slots[bound.caller as usize & 63];
        if slot_frame == 0 {
            return None;
        }
        Some((
            area.frame,
            UnwindTarget {
                caller: bound.caller,
                callee: bound.callee,
                slot_frame,
                top_offset,
            },
        ))
    }
}

/// Build the 15 `(frame_word_offset, value)` GPR writes placed below the IRETQ
/// interrupt frame when unwinding a callee fault back to its caller.
///
/// Layout below the frame: `-2 r15`, `-3 r14`, `-4 r13`, `-5 r12`,
/// `-6..-9 r11..r8`, `-10 rdi`, `-11 rsi`, `-12 rbp`, `-13 rdx`, `-14 rcx`,
/// `-15 rbx`, `-16 rax`.
pub fn unwind_gpr_writes(saved: [u64; 6], peer_died: u64) -> [(isize, u64); 15] {
    [
        (-2, saved[5]),
        (-3, saved[4]),
        (-4, saved[3]),
        (-5, saved[2]),
        (-6, 0),
        (-7, 0),
        (-8, 0),
        (-9, 0),
        (-10, 0),
        (-11, 0),
        (-12, saved[1]),
        (-13, 0),
        (-14, 0),
        (-15, saved[0]),
        (-16, peer_died),
    ]
}

// ===========================================================================
// x86-64 Paging leaf PTE calculation, grant validation, and controller
// ===========================================================================

/// x86-64 leaf PTE bit constants for demand-paged user mappings.
pub const PTE_PRESENT: u64 = 1 << 0;
pub const PTE_WRITABLE: u64 = 1 << 1;
pub const PTE_USER: u64 = 1 << 2;
pub const PTE_ACCESSED_DIRTY_MASK: u64 = 0x60;
pub const PTE_NO_EXECUTE: u64 = 1 << 63;

/// Compute the physical address of frame `frame` within a pool rooted at `physical_base`.
pub fn paging_frame_phys(physical_base: u64, frame: u64) -> u64 {
    physical_base + frame * PAGE
}

/// Compute the virtual address of `page_index` within a mapping rooted at `base_va`.
pub fn paging_page_va(base_va: u64, page_index: usize) -> u64 {
    base_va + page_index as u64 * PAGE
}

/// Convert a 1-based `range_id` into a 0-based client index.
pub fn paging_range_index(range_id: u32) -> usize {
    range_id as usize - 1
}

/// Build the exact x86-64 leaf PTE value for a demand-paged user leaf.
pub fn paging_leaf_pte(physical_base: u64, frame: u64, pkey: u8, rights: u8) -> u64 {
    let physical = paging_frame_phys(physical_base, frame);
    let flags = PTE_PRESENT
        | PTE_USER
        | PTE_NO_EXECUTE
        | ((pkey as u64) << 59)
        | if rights & WRITE != 0 {
            PTE_WRITABLE
        } else {
            0
        };
    physical | flags
}

/// True when `actual` matches `expected` ignoring processor-owned Accessed/Dirty bits.
pub fn paging_leaf_pte_matches(actual: u64, expected: u64) -> bool {
    actual & !PTE_ACCESSED_DIRTY_MASK == expected
}

/// Format the 5-word `paging::info` response for a frame pool grant.
pub fn paging_info_frame_pool(pool: FramePoolGrant) -> [u64; 5] {
    [0, pool.base_va, pool.length, 0, (READ | WRITE) as u64]
}

/// Format the 5-word `paging::info` response for a pager mapping grant.
pub fn paging_info_mapping(map: PagerMappingGrant) -> [u64; 5] {
    [
        0,
        map.base_va,
        map.length,
        map.target_pd as u64,
        map.rights as u64,
    ]
}

/// Format the 5-word `paging::info` response for a demand region grant.
pub fn paging_info_demand_region(base_va: u64, length: u64, pd_id: u32, rights: u8) -> [u64; 5] {
    [0, base_va, length, pd_id as u64, rights as u64]
}

/// Format the 5-word `paging::info` error response.
pub fn paging_info_invalid() -> [u64; 5] {
    [INVALID, 0, 0, 0, 0]
}

/// Hardware seam for `PagingController`: volatile HHDM/PTE reads & writes and TLB flush.
pub trait PagingHw {
    fn read_u64(&self, addr: u64) -> u64;
    fn write_u64(&self, addr: u64, value: u64);
    fn flush_tlb(&self, va: u64);
}

/// Pure decision for `PagingController::reclaim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimOutcome {
    /// Exact replay of the last retired tuple: succeed without touching the leaf.
    AlreadyRetired,
    /// Detached leaf at `page` for `binding`.
    Detached { page: u64, binding: Binding },
}

/// Pure controller for boot-allocated demand-paged leaf transitions.
pub struct PagingController {
    pub pool: FramePoolGrant,
    pub mappings: [PagerMappingGrant; CLIENTS],
    pub pager_pd: u32,
    pub target_pkeys: [u8; CLIENTS],
    pub physical: u64,
    pub hhdm: u64,
    pub leaf_addresses: [[u64; PAGES]; CLIENTS],
    pub ledger: MappingLedger,
}

impl PagingController {
    pub fn new(
        pool: FramePoolGrant,
        mappings: [PagerMappingGrant; CLIENTS],
        pager_pd: u32,
        target_pkeys: [u8; CLIENTS],
        physical: u64,
        hhdm: u64,
        leaf_addresses: [[u64; PAGES]; CLIENTS],
    ) -> Self {
        Self {
            pool,
            mappings,
            pager_pd,
            target_pkeys,
            physical,
            hhdm,
            leaf_addresses,
            ledger: MappingLedger::new(),
        }
    }

    pub fn check_query(&self, map: &PagerMappingGrant, pd_id: u32) -> Result<(), u64> {
        if !self.mappings.contains(map)
            || pd_id != self.pager_pd
            || self.ledger.cleanup_record(map.range_id).is_some()
        {
            return Err(DENIED);
        }
        Ok(())
    }

    pub fn check_grants(
        &self,
        map: &PagerMappingGrant,
        pool: &FramePoolGrant,
        pd_id: u32,
    ) -> Result<(), u64> {
        if !self.mappings.contains(map) || pool != &self.pool || pd_id != self.pager_pd {
            return Err(DENIED);
        }
        Ok(())
    }

    /// Validate pager grants and check for an existing/idempotent or retired
    /// commit before claiming a fault.
    pub fn check_commit_preexisting(
        &self,
        map: &PagerMappingGrant,
        pool: &FramePoolGrant,
        pd_id: u32,
        frame: u64,
        token: u64,
        rights: u64,
    ) -> Result<Option<CommitRecord>, u64> {
        self.check_grants(map, pool, pd_id)?;
        if self.ledger.cleanup_record(map.range_id).is_some() {
            return Err(DENIED);
        }
        let record = self.ledger.token(token);
        if let Some(record) = record {
            let binding = record.binding;
            if binding.frame_index as u64 != frame
                || binding.rights as u64 != rights
                || binding.target_pd != map.target_pd
                || binding.pager_pd != pd_id
                || binding.range_id != map.range_id
            {
                return Err(DENIED);
            }
        }
        if record.is_none() && self.ledger.is_retired(map.range_id, token) {
            return Err(DENIED);
        }
        Ok(record)
    }

    /// Verify zeroed frame, install ledger entry, publish leaf PTE, and flush TLB.
    /// Returns the target pkey used for logging.
    pub fn publish_commit(
        &mut self,
        hw: &impl PagingHw,
        map: PagerMappingGrant,
        binding: Binding,
        frame: u64,
        fault_page: u64,
    ) -> Result<u8, u64> {
        self.ledger.check_new(binding, map.quota)?;
        let range = paging_range_index(binding.range_id);
        let leaf = self.leaf_addresses[range][binding.page_index];
        if hw.read_u64(leaf) != 0 {
            return Err(DENIED);
        }
        let physical = paging_frame_phys(self.physical, frame);
        let contents = self.hhdm + physical;
        for word in 0..512u64 {
            if hw.read_u64(contents + word * 8) != 0 {
                return Err(DENIED);
            }
        }
        let pkey = self.target_pkeys[range];
        let pte = paging_leaf_pte(self.physical, frame, pkey, binding.rights);
        self.ledger.install(binding, map.quota)?;
        hw.write_u64(leaf, pte);
        hw.flush_tlb(fault_page);
        Ok(pkey)
    }

    /// Verify grants, ledger identity, and leaf PTE; clear leaf, flush TLB, and retire.
    pub fn reclaim(
        &mut self,
        hw: &impl PagingHw,
        map: &PagerMappingGrant,
        pool: &FramePoolGrant,
        pd_id: u32,
        frame: u64,
        token: u64,
    ) -> Result<ReclaimOutcome, u64> {
        if frame >= PAGES as u64 || token == 0 {
            return Err(DENIED);
        }
        self.check_grants(map, pool, pd_id)?;
        let exact = |b: Binding| {
            b.token == token
                && b.target_pd == map.target_pd
                && b.pager_pd == pd_id
                && b.range_id == map.range_id
                && b.frame_index as u64 == frame
        };
        if self.ledger.retired(frame as usize).is_some_and(exact) {
            return Ok(ReclaimOutcome::AlreadyRetired);
        }
        let Some(record) = self.ledger.entries[frame as usize] else {
            return Err(DENIED);
        };
        if !exact(record.binding) || !record.finalized {
            return Err(DENIED);
        }
        let binding = record.binding;
        let range = paging_range_index(binding.range_id);
        let leaf = self.leaf_addresses[range][binding.page_index];
        let expected = paging_leaf_pte(self.physical, frame, self.target_pkeys[range], binding.rights);
        if !paging_leaf_pte_matches(hw.read_u64(leaf), expected) {
            return Err(DENIED);
        }
        let page = paging_page_va(map.base_va, binding.page_index);
        hw.write_u64(leaf, 0);
        hw.flush_tlb(page);
        self.ledger.retire(binding).expect("PAGING_RETIRE_IDENTITY");
        Ok(ReclaimOutcome::Detached { page, binding })
    }

    /// Preflight every leaf in `map.range_id` against `plan` before mutating any PTE.
    pub fn preflight_cleanup(
        &self,
        hw: &impl PagingHw,
        range_id: u32,
        plan: &[Option<Binding>; PAGES],
    ) -> Result<(), u64> {
        let range = paging_range_index(range_id);
        let pkey = self.target_pkeys[range];
        for page in 0..PAGES {
            let binding = plan.iter().flatten().find(|b| b.page_index == page);
            let actual = hw.read_u64(self.leaf_addresses[range][page]);
            let Some(binding) = binding else {
                if actual != 0 {
                    return Err(DENIED);
                }
                continue;
            };
            let expected = paging_leaf_pte(self.physical, binding.frame_index as u64, pkey, binding.rights);
            if !paging_leaf_pte_matches(actual, expected) {
                return Err(DENIED);
            }
        }
        Ok(())
    }

    /// Clear and flush every planned leaf, invoke `on_cleared` for logging, and
    /// close the exited range in the ledger.
    pub fn execute_cleanup(
        &mut self,
        hw: &impl PagingHw,
        map: &PagerMappingGrant,
        pd_id: u32,
        dead_task_id: u32,
        plan: [Option<Binding>; PAGES],
        mut on_cleared: impl FnMut(Binding, u64, bool),
    ) -> (CleanupRecord, usize) {
        let range = paging_range_index(map.range_id);
        let mut count = 0;
        for binding in plan.into_iter().flatten() {
            let page = paging_page_va(map.base_va, binding.page_index);
            hw.write_u64(self.leaf_addresses[range][binding.page_index], 0);
            hw.flush_tlb(page);
            count += 1;
            let finalized = self.ledger.entries[binding.frame_index].unwrap().finalized;
            on_cleared(binding, page, finalized);
        }
        let done = self
            .ledger
            .close_exited_range(map.range_id, map.target_pd, pd_id, dead_task_id)
            .expect("PAGING_CLEANUP_IDENTITY");
        (done, count)
    }

    /// True when every demand mapping belonging to `target` has been closed.
    pub fn target_cleanup_complete(&self, target: u32) -> bool {
        self.mappings
            .iter()
            .filter(|map| map.target_pd == target)
            .all(|map| self.ledger.cleanup_record(map.range_id).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paging_state::{validate, FaultView};
    use core::cell::RefCell;

    fn test_key_cfg() -> GateKeyConfig {
        GateKeyConfig {
            max_domain: 63,
            frame_key: GATE_FRAME_KEY,
            record_key: 12,
            shared_program_key: 13,
            prog0_key: 14,
            prog2_key: 15,
            untrusted_key: 11,
        }
    }

    fn sample_grants() -> (FramePoolGrant, [PagerMappingGrant; CLIENTS]) {
        let pool = FramePoolGrant {
            pool_id: 1,
            base_va: 0x5000_0000,
            length: PAGE * PAGES as u64,
        };
        let m1 = PagerMappingGrant {
            range_id: 1,
            pool_id: 1,
            target_pd: 15,
            base_va: 0x4000_0000,
            length: PAGE * PAGES as u64,
            rights: READ | WRITE,
            quota: 4,
        };
        let m2 = PagerMappingGrant {
            range_id: 2,
            target_pd: 10,
            base_va: 0x6000_0000,
            ..m1
        };
        (pool, [m1, m2])
    }

    struct MockPagingHw {
        mem: RefCell<std::collections::BTreeMap<u64, u64>>,
        flushes: RefCell<Vec<u64>>,
    }

    impl MockPagingHw {
        fn new() -> Self {
            Self {
                mem: RefCell::new(std::collections::BTreeMap::new()),
                flushes: RefCell::new(Vec::new()),
            }
        }
    }

    impl PagingHw for MockPagingHw {
        fn read_u64(&self, addr: u64) -> u64 {
            *self.mem.borrow().get(&addr).unwrap_or(&0)
        }
        fn write_u64(&self, addr: u64, value: u64) {
            self.mem.borrow_mut().insert(addr, value);
        }
        fn flush_tlb(&self, va: u64) {
            self.flushes.borrow_mut().push(va);
        }
    }

    #[test]
    fn object_cap_derive_narrows_rights_and_locks_badge() {
        let root = ObjectCap {
            object: 7,
            generation: 3,
            rights: rights::ALL,
            badge: 0,
        };
        let badged = root.derive(rights::CALL | rights::GRANT, 42).unwrap();
        assert_eq!(badged.badge, 42);
        assert!(badged.allows(rights::CALL));
        assert!(!badged.allows(rights::RECEIVE));
        assert_eq!(badged.derive(rights::ALL, 42), Err(MintError::Rights));
        assert_eq!(badged.derive(rights::CALL, 99), Err(MintError::Badge));
        let leaf = badged.derive(rights::CALL, 42).unwrap();
        assert_eq!(leaf.derive(rights::CALL, 42), Err(MintError::Rights));
    }

    #[test]
    fn next_generation_skips_zero_on_wrap() {
        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(u32::MAX - 1), u32::MAX);
        assert_eq!(next_generation(u32::MAX), 1);
    }

    #[test]
    fn generations_create_revoke_destroy_and_end_incarnation() {
        let gens = alloc::boxed::Box::new(Generations::new());
        let cap = gens.create(5).unwrap();
        assert_eq!(gens.owner(cap.object), Some(5));
        assert!(gens.live(&cap));
        let fresh = gens.revoke(cap.object).unwrap();
        assert!(!gens.live(&cap));
        assert!(gens.live(&fresh));
        let inc = gens.incarnation(5);
        assert!(gens.caller_live(5, inc));
        assert_eq!(gens.end_incarnation(5), 1);
        assert!(!gens.live(&fresh));
        assert!(!gens.caller_live(5, inc));
        assert_eq!(gens.owner(cap.object), None);
    }

    #[test]
    fn raw_cap_table_install_derive_and_revoke() {
        let gens = alloc::boxed::Box::new(Generations::new());
        let layout = core::alloc::Layout::new::<RawCapTable>();
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut RawCapTable };
        let tbl = unsafe { alloc::boxed::Box::from_raw(ptr) };
        let cap = gens.create(2).unwrap();
        let slot = tbl.install_object(2, &cap).unwrap();
        assert_eq!(slot, 1);
        assert_eq!(tbl.read_object(slot), Some(cap));
        let (tag, child) = tbl.derive_raw(slot, rights::CALL, 77, 4, &gens).unwrap();
        assert_eq!(tag, 2);
        assert_eq!(child.badge, 77);
        assert!(tbl.revoke_raw(slot).is_some());
        assert_eq!(tbl.read_object(slot), None);
    }

    #[test]
    fn slot_pack_unpack_and_seqlock_transitions() {
        let cap = ObjectCap {
            object: 0x1234_5678,
            generation: 0xdead_beef,
            rights: rights::READ | rights::CALL,
            badge: 0xfeed_face_cafe_babe,
        };
        let a = pack_object_cap(&cap);
        assert_eq!(unpack_object_cap(a, cap.rights as u64, cap.badge), cap);

        let initial = TAG_EMPTY;
        assert!(!slot_is_locked(initial));
        assert_eq!(slot_tag(initial), TAG_EMPTY);
        let locked = slot_lock_head(initial);
        assert!(slot_is_locked(locked));
        let published = slot_publish_head(locked, 2);
        assert!(!slot_is_locked(published));
        assert_eq!(slot_tag(published), 2);
        assert_eq!(published >> 32, 2);
    }

    #[test]
    fn slot_id_and_derive_tag_validation() {
        assert!(!slot_is_valid_id(0));
        assert!(slot_is_valid_id(1));
        assert!(slot_is_valid_id(SLOT_COUNT as u32));
        assert!(!slot_is_valid_id(SLOT_COUNT as u32 + 1));
        assert_eq!(slot_next_boot_id(0), 1);
        assert_eq!(slot_next_boot_id(SLOT_COUNT as u32), 1);

        assert_eq!(validate_derive_tag(TAG_EMPTY, 4), Err(MintError::NotHeld));
        assert_eq!(validate_derive_tag(TAG_RECORD, 4), Err(MintError::NotHeld));
        assert_eq!(validate_derive_tag(4, 4), Err(MintError::Rights));
        assert_eq!(validate_derive_tag(2, 4), Ok(()));
    }

    #[test]
    fn gate_trusted_domain_policy() {
        let cfg = test_key_cfg();
        assert!(is_trusted_gate_domain(1, 2, &cfg));
        assert!(is_trusted_gate_domain(63, 7, &cfg));
        assert!(!is_trusted_gate_domain(0, 2, &cfg));
        assert!(!is_trusted_gate_domain(64, 2, &cfg));
        for forbidden_key in [0, GATE_FRAME_KEY, 12, 13, 14, 15, 11] {
            assert!(!is_trusted_gate_domain(5, forbidden_key, &cfg));
        }
        assert!(valid_gate_bind_pair(true, true, 2, 3));
        assert!(!valid_gate_bind_pair(true, true, 2, 2));
        assert!(!valid_gate_bind_pair(false, true, 2, 3));
    }

    #[test]
    fn gate_entry_pte_validation() {
        let user = PTE_USER;
        let nx = PTE_NO_EXECUTE;
        let good = PTE_PRESENT | user | (3u64 << 59);
        assert!(valid_gate_entry_pte(good, user, nx, 3));
        assert!(!valid_gate_entry_pte(good | nx, user, nx, 3));
        assert!(!valid_gate_entry_pte(good & !user, user, nx, 3));
        assert!(!valid_gate_entry_pte(good, user, nx, 4));
    }

    #[test]
    fn gate_address_and_syscall_helpers() {
        assert_eq!(gate_stub_va(1), GATE_STUBS);
        assert_eq!(gate_stub_va(5), GATE_STUBS + 4 * GATE_STUB_BYTES);
        assert_eq!(gate_stub_page_index(gate_stub_va(5)), 1);
        assert_eq!(gate_stub_page_offset(gate_stub_va(6)), GATE_STUB_BYTES);
        assert_eq!(gate_stub_page_va(2), GATE_STUBS + 2 * GATE_PAGE);
        assert_eq!(gate_area_va(0x1000_0000, 3, 18), 0x1000_0000 + (3 << 18));
        assert_eq!(gate_callee_stack_top(0x2000_0000), 0x2000_0000 + 5 * GATE_PAGE);
        assert_eq!(decode_gate_syscall((0x55u64 << 8) | 3), (3, 0x55));
        assert_eq!(encode_gate_syscall_result(Ok(0x1234)), (0, 0x1234));
        assert_eq!(encode_gate_syscall_result(Err(9)), (9, 0));
    }

    #[test]
    fn gate_keep_live_pkru_checks_cpl_stub_range_and_depth() {
        assert!(!should_keep_live_pkru(0x08, GATE_STUBS, 1));
        assert!(!should_keep_live_pkru(0x23, 0x4000_0000, 0));
        assert!(should_keep_live_pkru(0x23, GATE_STUBS + 16, 0));
        assert!(should_keep_live_pkru(0x23, 0x4000_0000, 1));
    }

    #[test]
    fn pt_walk_user_word_walks_4_levels_and_rejects_supervisor() {
        let va = 0x0000_0000_0000_1238u64;
        let word = pt_walk_user_word(0x1000, va, |table, off| match (table, off) {
            (0x1000, 0) => 0x2000 | PT_PRESENT_USER,
            (0x2000, 0) => 0x3000 | PT_PRESENT_USER,
            (0x3000, 0) => 0x4000 | PT_PRESENT_USER,
            (0x4000, 8) => 0x5000 | PT_PRESENT_USER,
            (0x5000, 0x238) => 0xCAFE_BABE_1234_5678,
            _ => 0,
        });
        assert_eq!(word, Some(0xCAFE_BABE_1234_5678));
        // Supervisor-only PML4 entry fails walk.
        assert_eq!(pt_walk_user_word(0x1000, va, |_, _| 0x2000 | 1), None);
    }

    #[test]
    fn pt_walk_step_handles_4k_2m_and_non_user_entries() {
        let va = 0x0000_0040_0020_1234u64;
        assert_eq!(pt_level_offset(va, 0), ((va >> 12) & 511) * 8);
        assert_eq!(pt_walk_step(0x1000 | 1, va, 3), PtWalkStep::Invalid);
        assert_eq!(
            pt_walk_step(0x0002_0000 | PT_PRESENT_USER, va, 3),
            PtWalkStep::NextTable(0x0002_0000)
        );
        assert_eq!(
            pt_walk_step(0x0040_0000 | PT_PRESENT_USER | PT_HUGE, va, 1),
            PtWalkStep::Leaf {
                phys_base: 0x0040_0000,
                word_offset: 0x1230,
            }
        );
        assert_eq!(
            pt_walk_step(0x0005_5000 | PT_PRESENT_USER, va, 0),
            PtWalkStep::Leaf {
                phys_base: 0x0005_5000,
                word_offset: 0x230,
            }
        );
    }

    #[test]
    fn gate_state_register_export_sweep_and_stub_lookup() {
        let mut st = GateState::new();
        st.matrix = 0x9000;
        let g1 = GateRecord {
            object: 10,
            generation: 1,
            callee: 4,
            entry: 0x4000_1000,
            export: 7,
        };
        assert_eq!(st.register_gate(g1), Ok(()));
        assert_eq!(st.register_gate(g1), Err(()));
        assert_eq!(st.find_gate_by_cap(10, 1), Some(g1));
        assert_eq!(st.find_gate_by_export(4, 7), Some(g1));
        assert_eq!(st.find_gate_by_export(4, 0), None);

        let (id, at, page_idx) = st.next_stub_slot().unwrap();
        assert_eq!((id, at, page_idx), (1, GATE_STUBS, 0));
        st.stubs.push(BoundStub {
            object: 10,
            generation: 1,
            caller: 2,
            callee: 4,
        });
        assert_eq!(st.find_stub(10, 1, 2), Some(1));

        let mut dead = Vec::new();
        st.sweep(|obj, gen| !(obj == 10 && gen == 1), |idx| dead.push(idx));
        assert!(st.gates.is_empty());
        assert_eq!(dead, alloc::vec![0]);
    }

    #[test]
    fn gate_state_area_reuse_and_unwind_resolution() {
        let mut st = GateState::new();
        st.ensure_area_zero();
        assert_eq!(st.next_area_index(), Some(1));
        st.push_area(0xA000, 0x1111);
        assert!(!st.area_has_slot(1, 2));
        st.record_area_slot(1, 2, 0xB000);
        assert!(st.area_has_slot(1, 2));

        let reused = st.reuse_area(0x2222, |task, idx| task == 0x1111 && idx == 1);
        assert_eq!(reused, Some((1, 0xA000)));
        assert_eq!(st.areas[1].task, 0x2222);

        st.stubs.push(BoundStub {
            object: 10,
            generation: 1,
            caller: 2,
            callee: 4,
        });
        let (frame, target) = st
            .resolve_unwind(1, 1, 4, 0x40, |f, off| {
                assert_eq!((f, off), (0xA000, 0x40));
                1
            })
            .unwrap();
        assert_eq!(frame, 0xA000);
        assert_eq!(
            target,
            UnwindTarget {
                caller: 2,
                callee: 4,
                slot_frame: 0xB000,
                top_offset: 0x40,
            }
        );

        let writes = unwind_gpr_writes([10, 20, 30, 40, 50, 60], 0xDEAD);
        assert_eq!(writes[0], (-2, 60));
        assert_eq!(writes[10], (-12, 20));
        assert_eq!(writes[13], (-15, 10));
        assert_eq!(writes[14], (-16, 0xDEAD));
    }

    #[test]
    fn paging_leaf_pte_and_accessed_dirty_matching() {
        let pte_rw = paging_leaf_pte(0x0100_0000, 3, 7, READ | WRITE);
        let expected_phys = 0x0100_0000 + 3 * PAGE;
        assert_eq!(
            pte_rw,
            expected_phys | PTE_PRESENT | PTE_USER | PTE_WRITABLE | PTE_NO_EXECUTE | (7u64 << 59)
        );
        assert!(paging_leaf_pte_matches(pte_rw | 0x60, pte_rw));
        assert!(!paging_leaf_pte_matches(pte_rw ^ PTE_WRITABLE, pte_rw));
        let pte_ro = paging_leaf_pte(0x0100_0000, 3, 7, READ);
        assert_eq!(pte_ro & PTE_WRITABLE, 0);
    }

    #[test]
    fn paging_controller_commit_reclaim_and_cleanup_lifecycle() {
        let (pool, mappings) = sample_grants();
        let mut leaves = [[0u64; PAGES]; CLIENTS];
        for c in 0..CLIENTS {
            for p in 0..PAGES {
                leaves[c][p] = 0xF000_0000 + (c as u64) * 0x1000 + (p as u64) * 8;
            }
        }
        let mut ctrl = PagingController::new(pool, mappings, 14, [4, 5], 0x0200_0000, 0x8000_0000, leaves);
        let hw = MockPagingHw::new();
        let map = mappings[0];

        assert_eq!(ctrl.check_query(&map, 14), Ok(()));
        assert_eq!(ctrl.check_query(&map, 99), Err(DENIED));

        let binding = validate(
            map,
            pool,
            14,
            FaultView {
                task_id: 1,
                token: 100,
                target_pd: map.target_pd,
                pager_pd: 14,
                page: map.base_va + 2 * PAGE,
                error: 6,
            },
            1,
            (READ | WRITE) as u64,
        )
        .unwrap();

        // Non-zero frame content is rejected before installing.
        hw.write_u64(ctrl.hhdm + paging_frame_phys(ctrl.physical, 1) + 64, 1);
        assert_eq!(ctrl.publish_commit(&hw, map, binding, 1, map.base_va + 2 * PAGE), Err(DENIED));
        hw.write_u64(ctrl.hhdm + paging_frame_phys(ctrl.physical, 1) + 64, 0);

        // Clean zeroed frame publishes PTE and flushes TLB.
        assert_eq!(ctrl.publish_commit(&hw, map, binding, 1, map.base_va + 2 * PAGE), Ok(4));
        let expected_pte = paging_leaf_pte(ctrl.physical, 1, 4, READ | WRITE);
        assert_eq!(hw.read_u64(leaves[0][2]), expected_pte);
        assert_eq!(*hw.flushes.borrow(), alloc::vec![map.base_va + 2 * PAGE]);

        // Preexisting check returns the unfinalized record and denies mismatched frame.
        assert_eq!(
            ctrl.check_commit_preexisting(&map, &pool, 14, 1, 100, (READ | WRITE) as u64),
            Ok(Some(CommitRecord { binding, finalized: false }))
        );
        assert_eq!(
            ctrl.check_commit_preexisting(&map, &pool, 14, 2, 100, (READ | WRITE) as u64),
            Err(DENIED)
        );

        // Finalize, set Accessed/Dirty bits on leaf, and reclaim.
        ctrl.ledger.finalize(binding).unwrap();
        hw.write_u64(leaves[0][2], expected_pte | 0x60);
        assert_eq!(
            ctrl.reclaim(&hw, &map, &pool, 14, 1, 100),
            Ok(ReclaimOutcome::Detached { page: map.base_va + 2 * PAGE, binding })
        );
        assert_eq!(hw.read_u64(leaves[0][2]), 0);
        // Exact replay succeeds as AlreadyRetired.
        assert_eq!(
            ctrl.reclaim(&hw, &map, &pool, 14, 1, 100),
            Ok(ReclaimOutcome::AlreadyRetired)
        );

        // Cleanup closes the exited range.
        let plan = ctrl.ledger.cleanup_plan(map.range_id, map.target_pd, 14, 1).unwrap();
        assert_eq!(ctrl.preflight_cleanup(&hw, map.range_id, &plan), Ok(()));
        let (done, cleared) = ctrl.execute_cleanup(&hw, &map, 14, 1, plan, |_, _, _| {});
        assert_eq!((done.frames, cleared), (0, 0));
        assert!(ctrl.target_cleanup_complete(map.target_pd));
    }

    #[test]
    fn paging_info_formatters_preserve_abi_layout() {
        let (pool, mappings) = sample_grants();
        assert_eq!(
            paging_info_frame_pool(pool),
            [0, pool.base_va, pool.length, 0, (READ | WRITE) as u64]
        );
        assert_eq!(
            paging_info_mapping(mappings[0]),
            [
                0,
                mappings[0].base_va,
                mappings[0].length,
                mappings[0].target_pd as u64,
                mappings[0].rights as u64
            ]
        );
        assert_eq!(
            paging_info_demand_region(0x7000_0000, PAGE, 15, READ),
            [0, 0x7000_0000, PAGE, 15, READ as u64]
        );
        assert_eq!(paging_info_invalid(), [INVALID, 0, 0, 0, 0]);
    }
}
