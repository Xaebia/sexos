// SPDX-License-Identifier: GPL-3.0-only
//! WebAssembly Component Model Canonical ABI core (`#![no_std]` + `alloc`).
//!
//! Implements the two foundational safety-critical pillars of the Component Model:
//! 1. **Resource Handle Lifecycle (`ResourceTable`, `ResourceRep`, `OwnHandle`, `BorrowHandle`)**:
//!    Tracks per-owner active borrow counts (`lend_count`) and unconditionally refuses
//!    `drop_own` (or `transfer_own`) while any active `BorrowHandle` still borrows the
//!    resource — eliminating cross-component use-after-free bugs.
//! 2. **Canonical ABI `lift` / `lower` Codec (`CanonType`, `CanonVal`, `CanonMemory`)**:
//!    Exact alignment, bounds, UTF-8, Unicode scalar, and discriminant validation for
//!    primitives, UTF-8 `string`, `list<T>`, `option<T>`, `result<T, E>`, `record`,
//!    `variant`, and resource handles (`own<R>` / `borrow<R>`).

use alloc::{
    boxed::Box,
    string::String,
    vec::Vec,
};
use core::fmt;

/// Maximum nesting depth allowed during recursive Canonical ABI `lift`/`lower`.
pub const MAX_CANON_DEPTH: usize = 32;

/// Maximum number of elements allowed in a single Canonical ABI `list<T>`.
pub const MAX_LIST_ELEMENTS: usize = 65_536;

/// Maximum cumulative number of [`CanonVal`] nodes allowed across a single
/// Canonical ABI `lift` or `lower` operation (prevents exponential blowup from
/// aliased nested `list<list<...>>` or `list<record<...>>` descriptors).
pub const MAX_CANON_VALUES: usize = 131_072;

/// Maximum cumulative string byte payload allowed across a single Canonical ABI
/// `lift` or `lower` operation (prevents OOM from `list<string>` aliasing a
/// single large linear-memory slice).
pub const MAX_CANON_BYTES: usize = 16 * 1024 * 1024;

/// Resource limits enforced during Canonical ABI `lift` and `lower`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonLimits {
    /// Maximum recursion depth for nested types (`MAX_CANON_DEPTH`).
    pub max_depth: usize,
    /// Maximum elements in any single `list<T>` (`MAX_LIST_ELEMENTS`).
    pub max_list_elements: usize,
    /// Maximum cumulative `CanonVal` nodes across the entire operation (`MAX_CANON_VALUES`).
    pub max_values: usize,
    /// Maximum cumulative string bytes across the entire operation (`MAX_CANON_BYTES`).
    pub max_bytes: usize,
}

impl Default for CanonLimits {
    fn default() -> Self {
        Self {
            max_depth: MAX_CANON_DEPTH,
            max_list_elements: MAX_LIST_ELEMENTS,
            max_values: MAX_CANON_VALUES,
            max_bytes: MAX_CANON_BYTES,
        }
    }
}

struct CanonBudget {
    limits: CanonLimits,
    values_used: usize,
    bytes_used: usize,
}

impl CanonBudget {
    const fn new(limits: CanonLimits) -> Self {
        Self {
            limits,
            values_used: 0,
            bytes_used: 0,
        }
    }

    #[inline]
    fn remaining_values(&self) -> usize {
        self.limits.max_values.saturating_sub(self.values_used)
    }

    #[inline]
    fn charge_value(&mut self) -> Result<(), CanonError> {
        let next = self
            .values_used
            .checked_add(1)
            .ok_or(CanonError::MaxElementsExceeded {
                count: usize::MAX,
                max: self.limits.max_values,
            })?;
        if next > self.limits.max_values {
            return Err(CanonError::MaxElementsExceeded {
                count: next,
                max: self.limits.max_values,
            });
        }
        self.values_used = next;
        Ok(())
    }

    #[inline]
    fn charge_values(&mut self, count: usize) -> Result<(), CanonError> {
        let next = self
            .values_used
            .checked_add(count)
            .ok_or(CanonError::MaxElementsExceeded {
                count: usize::MAX,
                max: self.limits.max_values,
            })?;
        if next > self.limits.max_values {
            return Err(CanonError::MaxElementsExceeded {
                count: next,
                max: self.limits.max_values,
            });
        }
        self.values_used = next;
        Ok(())
    }

    #[inline]
    fn ensure_remaining_values(&self, count: usize) -> Result<(), CanonError> {
        if count > self.remaining_values() {
            return Err(CanonError::MaxElementsExceeded {
                count: self.values_used.saturating_add(count),
                max: self.limits.max_values,
            });
        }
        Ok(())
    }

    #[inline]
    fn charge_bytes(&mut self, len: usize) -> Result<(), CanonError> {
        let next = self
            .bytes_used
            .checked_add(len)
            .ok_or(CanonError::MaxBytesExceeded {
                bytes: usize::MAX,
                max: self.limits.max_bytes,
            })?;
        if next > self.limits.max_bytes {
            return Err(CanonError::MaxBytesExceeded {
                bytes: next,
                max: self.limits.max_bytes,
            });
        }
        self.bytes_used = next;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Resource Table & Own/Borrow Lifecycle
// ---------------------------------------------------------------------------

/// Identifies a component resource type (e.g. `wasi:io/streams.input-stream`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceTypeId(pub u32);

/// Underlying 32-bit representation (`rep`) stored in a component resource table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceRep(pub u32);

/// Owned resource handle (`own<T>`). Dropping it destroys the underlying resource
/// only when its active borrow count (`lend_count`) is zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnHandle {
    pub id: u32,
    pub ty: ResourceTypeId,
}

/// Borrowed resource handle (`borrow<T>`). Keeps its owner alive until dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BorrowHandle {
    pub id: u32,
    pub ty: ResourceTypeId,
}

/// Errors returned by [`ResourceTable`] handle operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceError {
    /// Handle ID does not exist (never allocated or already dropped).
    InvalidHandle,
    /// Handle exists as the wrong kind (e.g., `borrow` passed where `own` expected).
    WrongHandleKind,
    /// Resource type ID does not match the handle's recorded type.
    TypeMismatch {
        expected: ResourceTypeId,
        actual: ResourceTypeId,
    },
    /// Refused `drop_own` / `transfer_own` because active `BorrowHandle`s still exist.
    ActiveBorrowsRemain { own_id: u32, borrow_count: u32 },
    /// Handle table reached its configured capacity or counter limit.
    TableFull,
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => f.write_str("invalid or already-dropped resource handle"),
            Self::WrongHandleKind => f.write_str("wrong resource handle kind (own vs borrow)"),
            Self::TypeMismatch { .. } => f.write_str("resource handle type mismatch"),
            Self::ActiveBorrowsRemain { .. } => {
                f.write_str("cannot drop owned resource while active borrows exist")
            }
            Self::TableFull => f.write_str("resource handle table full"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Slot {
    Empty,
    Own {
        id: u32,
        ty: ResourceTypeId,
        rep: ResourceRep,
        lend_count: u32,
    },
    Borrow {
        id: u32,
        ty: ResourceTypeId,
        rep: ResourceRep,
        owner_id: u32,
    },
}

impl Slot {
    #[inline]
    const fn id(self) -> u32 {
        match self {
            Self::Empty => 0,
            Self::Own { id, .. } | Self::Borrow { id, .. } => id,
        }
    }
}

#[inline]
const fn hash_handle_id(id: u32) -> usize {
    (id.wrapping_mul(0x9E37_79B9) ^ (id >> 16)) as usize
}

/// Component Model resource table with strict Own/Borrow use-after-free protection.
///
/// Backed by a flat open-addressed hash table with backward-shift deletion for O(1)
/// cache-friendly handle operations without tombstones or per-handle node allocations.
#[derive(Clone, Debug)]
pub struct ResourceTable {
    slots: Vec<Slot>,
    live: usize,
    next_id: u32,
    max_entries: usize,
}

impl Default for ResourceTable {
    fn default() -> Self {
        Self::new(4096)
    }
}

impl ResourceTable {
    /// Creates a new `ResourceTable` bounded to `max_entries` live handles.
    pub const fn new(max_entries: usize) -> Self {
        Self {
            slots: Vec::new(),
            live: 0,
            next_id: 1,
            max_entries,
        }
    }

    /// Number of currently live handles (both `own` and `borrow`).
    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` if no handles are currently live.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    fn find_slot(&self, id: u32) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = hash_handle_id(id) & mask;
        loop {
            match self.slots[idx] {
                Slot::Empty => return None,
                Slot::Own { id: sid, .. } | Slot::Borrow { id: sid, .. } if sid == id => {
                    return Some(idx);
                }
                _ => idx = (idx + 1) & mask,
            }
        }
    }

    #[inline]
    fn insert_raw(slots: &mut [Slot], entry: Slot) {
        let mask = slots.len() - 1;
        let mut idx = hash_handle_id(entry.id()) & mask;
        while !matches!(slots[idx], Slot::Empty) {
            idx = (idx + 1) & mask;
        }
        slots[idx] = entry;
    }

    fn grow_if_needed(&mut self) {
        let cap = self.slots.len();
        if cap > 0 && self.live.saturating_add(1).saturating_mul(10) <= cap.saturating_mul(7) {
            return;
        }
        let new_cap = if cap == 0 { 16 } else { cap * 2 };
        let mut new_slots = alloc::vec![Slot::Empty; new_cap];
        for slot in self.slots.iter().copied() {
            if !matches!(slot, Slot::Empty) {
                Self::insert_raw(&mut new_slots, slot);
            }
        }
        self.slots = new_slots;
    }

    #[inline]
    fn remove_at(&mut self, mut hole: usize) {
        let mask = self.slots.len() - 1;
        let mut curr = (hole + 1) & mask;
        loop {
            let slot = self.slots[curr];
            if matches!(slot, Slot::Empty) {
                break;
            }
            let home = hash_handle_id(slot.id()) & mask;
            let dist_curr = curr.wrapping_sub(home) & mask;
            let dist_hole = curr.wrapping_sub(hole) & mask;
            if dist_curr >= dist_hole {
                self.slots[hole] = slot;
                hole = curr;
            }
            curr = (curr + 1) & mask;
        }
        self.slots[hole] = Slot::Empty;
        self.live -= 1;
    }

    fn alloc_id(&mut self) -> Result<u32, ResourceError> {
        if self.live >= self.max_entries {
            return Err(ResourceError::TableFull);
        }
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1).ok_or(ResourceError::TableFull)?;
        Ok(id)
    }

    /// Allocates a new `own<ty>` handle backed by `rep`.
    pub fn new_own(
        &mut self,
        ty: ResourceTypeId,
        rep: ResourceRep,
    ) -> Result<OwnHandle, ResourceError> {
        let id = self.alloc_id()?;
        self.grow_if_needed();
        Self::insert_raw(
            &mut self.slots,
            Slot::Own {
                id,
                ty,
                rep,
                lend_count: 0,
            },
        );
        self.live += 1;
        Ok(OwnHandle { id, ty })
    }

    /// Creates a `borrow<ty>` handle lending from `own`, incrementing `own`'s borrow count.
    pub fn borrow(&mut self, own: OwnHandle) -> Result<BorrowHandle, ResourceError> {
        let own_idx = self.find_slot(own.id).ok_or(ResourceError::InvalidHandle)?;
        let (owner_ty, rep, next_lend) = match self.slots[own_idx] {
            Slot::Own {
                ty,
                rep,
                lend_count,
                ..
            } => {
                if ty != own.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: own.ty,
                        actual: ty,
                    });
                }
                let next = lend_count.checked_add(1).ok_or(ResourceError::TableFull)?;
                (ty, rep, next)
            }
            Slot::Borrow { .. } => return Err(ResourceError::WrongHandleKind),
            Slot::Empty => return Err(ResourceError::InvalidHandle),
        };

        let borrow_id = self.alloc_id()?;
        if let Slot::Own { lend_count, .. } = &mut self.slots[own_idx] {
            *lend_count = next_lend;
        }
        self.grow_if_needed();
        Self::insert_raw(
            &mut self.slots,
            Slot::Borrow {
                id: borrow_id,
                ty: owner_ty,
                rep,
                owner_id: own.id,
            },
        );
        self.live += 1;
        Ok(BorrowHandle {
            id: borrow_id,
            ty: owner_ty,
        })
    }

    /// Resolves the [`ResourceRep`] of a live `OwnHandle`.
    pub fn rep_own(&self, own: OwnHandle) -> Result<ResourceRep, ResourceError> {
        let idx = self.find_slot(own.id).ok_or(ResourceError::InvalidHandle)?;
        match self.slots[idx] {
            Slot::Own { ty, rep, .. } => {
                if ty != own.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: own.ty,
                        actual: ty,
                    });
                }
                Ok(rep)
            }
            Slot::Borrow { .. } => Err(ResourceError::WrongHandleKind),
            Slot::Empty => Err(ResourceError::InvalidHandle),
        }
    }

    /// Resolves the [`ResourceRep`] of a live `BorrowHandle`.
    pub fn rep_borrow(&self, borrow: BorrowHandle) -> Result<ResourceRep, ResourceError> {
        let idx = self
            .find_slot(borrow.id)
            .ok_or(ResourceError::InvalidHandle)?;
        match self.slots[idx] {
            Slot::Borrow { ty, rep, .. } => {
                if ty != borrow.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: borrow.ty,
                        actual: ty,
                    });
                }
                Ok(rep)
            }
            Slot::Own { .. } => Err(ResourceError::WrongHandleKind),
            Slot::Empty => Err(ResourceError::InvalidHandle),
        }
    }

    /// Returns the number of currently active borrows on `own`.
    pub fn lend_count(&self, own: OwnHandle) -> Result<u32, ResourceError> {
        let idx = self.find_slot(own.id).ok_or(ResourceError::InvalidHandle)?;
        match self.slots[idx] {
            Slot::Own { ty, lend_count, .. } => {
                if ty != own.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: own.ty,
                        actual: ty,
                    });
                }
                Ok(lend_count)
            }
            Slot::Borrow { .. } => Err(ResourceError::WrongHandleKind),
            Slot::Empty => Err(ResourceError::InvalidHandle),
        }
    }

    /// Drops an active `BorrowHandle`, decrementing its owner's `lend_count`.
    pub fn drop_borrow(&mut self, borrow: BorrowHandle) -> Result<(), ResourceError> {
        let idx = self
            .find_slot(borrow.id)
            .ok_or(ResourceError::InvalidHandle)?;
        let owner_id = match self.slots[idx] {
            Slot::Borrow { ty, owner_id, .. } => {
                if ty != borrow.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: borrow.ty,
                        actual: ty,
                    });
                }
                owner_id
            }
            Slot::Own { .. } => return Err(ResourceError::WrongHandleKind),
            Slot::Empty => return Err(ResourceError::InvalidHandle),
        };

        self.remove_at(idx);
        if let Some(owner_idx) = self.find_slot(owner_id) {
            if let Slot::Own { lend_count, .. } = &mut self.slots[owner_idx] {
                *lend_count = lend_count.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Drops an `OwnHandle` and returns its [`ResourceRep`] for destruction.
    ///
    /// **Use-after-free protection**: unconditionally refuses with
    /// [`ResourceError::ActiveBorrowsRemain`] if `lend_count > 0`, leaving the
    /// owner handle intact in the table.
    pub fn drop_own(&mut self, own: OwnHandle) -> Result<ResourceRep, ResourceError> {
        let idx = self.find_slot(own.id).ok_or(ResourceError::InvalidHandle)?;
        let rep = match self.slots[idx] {
            Slot::Own {
                ty,
                rep,
                lend_count,
                ..
            } => {
                if ty != own.ty {
                    return Err(ResourceError::TypeMismatch {
                        expected: own.ty,
                        actual: ty,
                    });
                }
                if lend_count > 0 {
                    return Err(ResourceError::ActiveBorrowsRemain {
                        own_id: own.id,
                        borrow_count: lend_count,
                    });
                }
                rep
            }
            Slot::Borrow { .. } => return Err(ResourceError::WrongHandleKind),
            Slot::Empty => return Err(ResourceError::InvalidHandle),
        };

        self.remove_at(idx);
        Ok(rep)
    }

    /// Transfers ownership out of this table (identical borrow-count guard to [`Self::drop_own`]).
    pub fn transfer_own(&mut self, own: OwnHandle) -> Result<ResourceRep, ResourceError> {
        self.drop_own(own)
    }
}

// ---------------------------------------------------------------------------
// Canonical ABI Types, Values, Memory, and Lift/Lower Codec
// ---------------------------------------------------------------------------

/// Errors returned by Canonical ABI `lift`, `lower`, or memory operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonError {
    /// Memory range `[ptr, ptr + len)` exceeds linear memory bounds.
    OutOfBounds {
        ptr: u32,
        len: u32,
        mem_len: usize,
    },
    /// Pointer is not aligned to the Canonical ABI alignment of its type.
    UnalignedPointer { ptr: u32, align: u32 },
    /// Lifted `string` bytes are not valid UTF-8.
    InvalidUtf8,
    /// Lifted `char` code point is not a valid Unicode scalar value.
    InvalidChar(u32),
    /// Lifted `option`, `result`, or `variant` discriminant is out of range.
    InvalidDiscriminant { discriminant: u32, max: u32 },
    /// Value variant does not match the provided [`CanonType`].
    TypeMismatch,
    /// Guest `cabi_realloc` allocation failed (out of linear memory).
    AllocationFailed,
    /// Integer overflow computing byte offsets or sizes.
    ArithmeticOverflow,
    /// Type nesting exceeded [`MAX_CANON_DEPTH`] (or configured `max_depth`).
    MaxDepthExceeded,
    /// List length or cumulative host-value count exceeded configured bounds.
    MaxElementsExceeded { count: usize, max: usize },
    /// Cumulative string byte payload exceeded configured bounds.
    MaxBytesExceeded { bytes: usize, max: usize },
}

impl fmt::Display for CanonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { .. } => f.write_str("canonical ABI pointer out of bounds"),
            Self::UnalignedPointer { .. } => f.write_str("canonical ABI pointer unaligned"),
            Self::InvalidUtf8 => f.write_str("canonical ABI string is not valid UTF-8"),
            Self::InvalidChar(_) => f.write_str("canonical ABI char is not a valid Unicode scalar"),
            Self::InvalidDiscriminant { .. } => f.write_str("canonical ABI discriminant out of range"),
            Self::TypeMismatch => f.write_str("canonical ABI value does not match type"),
            Self::AllocationFailed => f.write_str("canonical ABI cabi_realloc out of memory"),
            Self::ArithmeticOverflow => f.write_str("canonical ABI offset arithmetic overflow"),
            Self::MaxDepthExceeded => f.write_str("canonical ABI type nesting depth exceeded"),
            Self::MaxElementsExceeded { .. } => {
                f.write_str("canonical ABI element count budget exceeded")
            }
            Self::MaxBytesExceeded { .. } => {
                f.write_str("canonical ABI byte payload budget exceeded")
            }
        }
    }
}

/// Canonical ABI type descriptor for layout calculation and `lift`/`lower` codec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonType {
    Bool,
    U8,
    S8,
    U16,
    S16,
    U32,
    S32,
    U64,
    S64,
    F32,
    F64,
    Char,
    String,
    List(Box<CanonType>),
    Option(Box<CanonType>),
    Result {
        ok: Option<Box<CanonType>>,
        err: Option<Box<CanonType>>,
    },
    Record(Vec<CanonType>),
    Variant(Vec<Option<CanonType>>),
    Own(ResourceTypeId),
    Borrow(ResourceTypeId),
}

/// Canonical ABI value representation.
#[derive(Clone, Debug, PartialEq)]
pub enum CanonVal {
    Bool(bool),
    U8(u8),
    S8(i8),
    U16(u16),
    S16(i16),
    U32(u32),
    S32(i32),
    U64(u64),
    S64(i64),
    F32(f32),
    F64(f64),
    Char(char),
    String(String),
    List(Vec<CanonVal>),
    Option(Option<Box<CanonVal>>),
    Result(Result<Option<Box<CanonVal>>, Option<Box<CanonVal>>>),
    Record(Vec<CanonVal>),
    Variant {
        discriminant: u32,
        payload: Option<Box<CanonVal>>,
    },
    Own(OwnHandle),
    Borrow(BorrowHandle),
}

impl CanonType {
    #[inline]
    fn has_children(&self) -> bool {
        match self {
            Self::List(b) | Self::Option(b) => !matches!(&**b, Self::Bool),
            Self::Result { ok, err } => ok.is_some() || err.is_some(),
            Self::Record(fields) => !fields.is_empty(),
            Self::Variant(cases) => !cases.is_empty(),
            _ => false,
        }
    }
}

impl Drop for CanonType {
    /// Iterative drop so deeply nested `CanonType` trees cannot overflow small thread stacks.
    fn drop(&mut self) {
        if !self.has_children() {
            return;
        }
        let mut stack = Vec::new();
        stack.push(core::mem::replace(self, Self::Bool));
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Self::List(boxed) | Self::Option(boxed) => {
                    if !matches!(&**boxed, Self::Bool) {
                        stack.push(core::mem::replace(&mut **boxed, Self::Bool));
                    }
                }
                Self::Result { ok, err } => {
                    if let Some(mut b) = ok.take() {
                        stack.push(core::mem::replace(&mut *b, Self::Bool));
                    }
                    if let Some(mut b) = err.take() {
                        stack.push(core::mem::replace(&mut *b, Self::Bool));
                    }
                }
                Self::Record(fields) => {
                    stack.extend(fields.drain(..));
                }
                Self::Variant(cases) => {
                    stack.extend(cases.drain(..).flatten());
                }
                Self::Bool
                | Self::U8
                | Self::S8
                | Self::U16
                | Self::S16
                | Self::U32
                | Self::S32
                | Self::U64
                | Self::S64
                | Self::F32
                | Self::F64
                | Self::Char
                | Self::String
                | Self::Own(_)
                | Self::Borrow(_) => {}
            }
        }
    }
}

impl CanonVal {
    #[inline]
    fn has_children(&self) -> bool {
        match self {
            Self::List(items) | Self::Record(items) => !items.is_empty(),
            Self::Option(opt) => opt.is_some(),
            Self::Result(Ok(opt) | Err(opt)) => opt.is_some(),
            Self::Variant { payload, .. } => payload.is_some(),
            _ => false,
        }
    }
}

impl Drop for CanonVal {
    /// Iterative drop so deeply nested `CanonVal` trees cannot overflow small thread stacks.
    fn drop(&mut self) {
        if !self.has_children() {
            return;
        }
        let mut stack = Vec::new();
        stack.push(core::mem::replace(self, Self::Bool(false)));
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Self::List(items) | Self::Record(items) => {
                    stack.extend(items.drain(..));
                }
                Self::Option(opt) => {
                    if let Some(mut b) = opt.take() {
                        stack.push(core::mem::replace(&mut *b, Self::Bool(false)));
                    }
                }
                Self::Result(Ok(opt) | Err(opt)) => {
                    if let Some(mut b) = opt.take() {
                        stack.push(core::mem::replace(&mut *b, Self::Bool(false)));
                    }
                }
                Self::Variant { payload, .. } => {
                    if let Some(mut b) = payload.take() {
                        stack.push(core::mem::replace(&mut *b, Self::Bool(false)));
                    }
                }
                Self::Bool(_)
                | Self::U8(_)
                | Self::S8(_)
                | Self::U16(_)
                | Self::S16(_)
                | Self::U32(_)
                | Self::S32(_)
                | Self::U64(_)
                | Self::S64(_)
                | Self::F32(_)
                | Self::F64(_)
                | Self::Char(_)
                | Self::String(_)
                | Self::Own(_)
                | Self::Borrow(_) => {}
            }
        }
    }
}

/// Rounds `offset` up to the next multiple of power-of-two `align`.
#[inline]
pub fn align_to(offset: u32, align: u32) -> Result<u32, CanonError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(CanonError::UnalignedPointer { ptr: offset, align });
    }
    let mask = align - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(CanonError::ArithmeticOverflow)
}

/// Discriminant byte width for a `variant` with `case_count` cases per the Component Model spec.
#[inline]
pub const fn discriminant_size(case_count: usize) -> u32 {
    if case_count <= 256 {
        1
    } else if case_count <= 65_536 {
        2
    } else {
        4
    }
}

impl CanonType {
    /// Canonical ABI alignment in bytes (always a power of two >= 1).
    ///
    /// Computed iteratively with a stack-allocated fast path so shallow types do zero
    /// heap allocations and arbitrarily deep `CanonType` trees cannot overflow the stack.
    pub fn align(&self) -> u32 {
        match self {
            Self::Bool | Self::U8 | Self::S8 => return 1,
            Self::U16 | Self::S16 => return 2,
            Self::U32
            | Self::S32
            | Self::F32
            | Self::Char
            | Self::String
            | Self::List(_)
            | Self::Own(_)
            | Self::Borrow(_) => return 4,
            Self::U64 | Self::S64 | Self::F64 => return 8,
            _ => {}
        }

        let mut max_align = 1u32;
        let mut inline: [&CanonType; 32] = [self; 32];
        let mut inline_len = 1usize;
        let mut spill: Vec<&CanonType> = Vec::new();

        loop {
            let ty = if let Some(t) = spill.pop() {
                t
            } else if inline_len > 0 {
                inline_len -= 1;
                inline[inline_len]
            } else {
                break;
            };
            match ty {
                Self::Bool | Self::U8 | Self::S8 => {}
                Self::U16 | Self::S16 => max_align = max_align.max(2),
                Self::U32
                | Self::S32
                | Self::F32
                | Self::Char
                | Self::String
                | Self::List(_)
                | Self::Own(_)
                | Self::Borrow(_) => max_align = max_align.max(4),
                Self::U64 | Self::S64 | Self::F64 => return 8,
                Self::Option(inner) => {
                    if inline_len < inline.len() {
                        inline[inline_len] = inner;
                        inline_len += 1;
                    } else {
                        spill.push(inner);
                    }
                }
                Self::Result { ok, err } => {
                    if let Some(t) = ok.as_deref() {
                        if inline_len < inline.len() {
                            inline[inline_len] = t;
                            inline_len += 1;
                        } else {
                            spill.push(t);
                        }
                    }
                    if let Some(t) = err.as_deref() {
                        if inline_len < inline.len() {
                            inline[inline_len] = t;
                            inline_len += 1;
                        } else {
                            spill.push(t);
                        }
                    }
                }
                Self::Record(fields) => {
                    for f in fields {
                        if inline_len < inline.len() {
                            inline[inline_len] = f;
                            inline_len += 1;
                        } else {
                            spill.push(f);
                        }
                    }
                }
                Self::Variant(cases) => {
                    max_align = max_align.max(discriminant_size(cases.len()));
                    for c in cases.iter().flatten() {
                        if inline_len < inline.len() {
                            inline[inline_len] = c;
                            inline_len += 1;
                        } else {
                            spill.push(c);
                        }
                    }
                }
            }
            if max_align == 8 {
                return 8;
            }
        }
        max_align
    }

    fn align_with_depth(&self, depth: usize, max_depth: usize) -> Result<u32, CanonError> {
        if depth > max_depth {
            return Err(CanonError::MaxDepthExceeded);
        }
        match self {
            Self::Bool | Self::U8 | Self::S8 => Ok(1),
            Self::U16 | Self::S16 => Ok(2),
            Self::U32
            | Self::S32
            | Self::F32
            | Self::Char
            | Self::String
            | Self::List(_)
            | Self::Own(_)
            | Self::Borrow(_) => Ok(4),
            Self::U64 | Self::S64 | Self::F64 => Ok(8),
            Self::Option(inner) => Ok(inner.align_with_depth(depth + 1, max_depth)?.max(1)),
            Self::Result { ok, err } => {
                let oa = match ok.as_deref() {
                    Some(t) => t.align_with_depth(depth + 1, max_depth)?,
                    None => 1,
                };
                let ea = match err.as_deref() {
                    Some(t) => t.align_with_depth(depth + 1, max_depth)?,
                    None => 1,
                };
                Ok(oa.max(ea).max(1))
            }
            Self::Record(fields) => {
                let mut max_a = 1u32;
                for f in fields {
                    max_a = max_a.max(f.align_with_depth(depth + 1, max_depth)?);
                }
                Ok(max_a)
            }
            Self::Variant(cases) => {
                let mut max_a = discriminant_size(cases.len());
                for c in cases.iter().flatten() {
                    max_a = max_a.max(c.align_with_depth(depth + 1, max_depth)?);
                }
                Ok(max_a)
            }
        }
    }

    /// Canonical ABI byte size in linear memory.
    pub fn size(&self) -> Result<u32, CanonError> {
        self.size_and_align_with_depth(0, MAX_CANON_DEPTH).map(|(s, _)| s)
    }

    /// Computes Canonical ABI `(size, align)` in a single linear pass over the type tree,
    /// avoiding exponential recomputation on nested `Option`/`Result`/`Record`/`Variant`.
    #[inline]
    fn size_and_align_with_depth(
        &self,
        depth: usize,
        max_depth: usize,
    ) -> Result<(u32, u32), CanonError> {
        if depth > max_depth {
            return Err(CanonError::MaxDepthExceeded);
        }
        match self {
            Self::Bool | Self::U8 | Self::S8 => Ok((1, 1)),
            Self::U16 | Self::S16 => Ok((2, 2)),
            Self::U32 | Self::S32 | Self::F32 | Self::Char | Self::Own(_) | Self::Borrow(_) => {
                Ok((4, 4))
            }
            Self::U64 | Self::S64 | Self::F64 => Ok((8, 8)),
            Self::String | Self::List(_) => Ok((8, 4)),
            Self::Option(inner) => {
                let (inner_size, inner_align) =
                    inner.size_and_align_with_depth(depth + 1, max_depth)?;
                let align = inner_align.max(1);
                let payload_off = align_to(1, inner_align)?;
                let end = payload_off
                    .checked_add(inner_size)
                    .ok_or(CanonError::ArithmeticOverflow)?;
                Ok((align_to(end, align)?, align))
            }
            Self::Result { ok, err } => {
                let (ok_size, ok_align) = match ok.as_deref() {
                    Some(t) => t.size_and_align_with_depth(depth + 1, max_depth)?,
                    None => (0, 1),
                };
                let (err_size, err_align) = match err.as_deref() {
                    Some(t) => t.size_and_align_with_depth(depth + 1, max_depth)?,
                    None => (0, 1),
                };
                let payload_align = ok_align.max(err_align);
                let align = payload_align.max(1);
                let payload_off = align_to(1, payload_align)?;
                let end = payload_off
                    .checked_add(ok_size.max(err_size))
                    .ok_or(CanonError::ArithmeticOverflow)?;
                Ok((align_to(end, align)?, align))
            }
            Self::Record(fields) => {
                let mut align = 1u32;
                let mut off = 0u32;
                for f in fields {
                    let (fs, fa) = f.size_and_align_with_depth(depth + 1, max_depth)?;
                    align = align.max(fa);
                    off = align_to(off, fa)?;
                    off = off
                        .checked_add(fs)
                        .ok_or(CanonError::ArithmeticOverflow)?;
                }
                Ok((align_to(off, align)?, align))
            }
            Self::Variant(cases) => {
                let disc = discriminant_size(cases.len());
                let mut payload_align = 1u32;
                let mut max_payload = 0u32;
                for c in cases.iter().flatten() {
                    let (cs, ca) = c.size_and_align_with_depth(depth + 1, max_depth)?;
                    payload_align = payload_align.max(ca);
                    max_payload = max_payload.max(cs);
                }
                let align = disc.max(payload_align);
                let payload_off = align_to(disc, payload_align)?;
                let end = payload_off
                    .checked_add(max_payload)
                    .ok_or(CanonError::ArithmeticOverflow)?;
                Ok((align_to(end, align)?, align))
            }
        }
    }
}

/// Linear memory buffer with a bump `cabi_realloc` allocator for Canonical ABI lowering/lifting.
#[derive(Clone, Debug)]
pub struct CanonMemory {
    data: Vec<u8>,
    bump: u32,
}

impl CanonMemory {
    /// Allocates a zeroed linear memory buffer of `size` bytes (reserving offset 0 as null).
    pub fn new(size: usize) -> Self {
        Self {
            data: alloc::vec![0u8; size],
            bump: 8.min(u32::try_from(size).unwrap_or(u32::MAX)),
        }
    }

    /// Creates a `CanonMemory` from an existing byte buffer, starting `cabi_realloc` at `bump`.
    pub fn from_bytes(data: Vec<u8>, bump: u32) -> Self {
        Self { data, bump }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Canonical ABI `cabi_realloc(old_ptr, old_size, align, new_size)`.
    pub fn cabi_realloc(
        &mut self,
        old_ptr: u32,
        old_size: u32,
        align: u32,
        new_size: u32,
    ) -> Result<u32, CanonError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(CanonError::UnalignedPointer { ptr: 0, align });
        }
        if old_size > 0 {
            let old_end = old_ptr
                .checked_add(old_size)
                .ok_or(CanonError::ArithmeticOverflow)?;
            if (old_end as usize) > self.data.len() {
                return Err(CanonError::OutOfBounds {
                    ptr: old_ptr,
                    len: old_size,
                    mem_len: self.data.len(),
                });
            }
        }
        if new_size == 0 {
            if (align as usize) > self.data.len() {
                return Err(CanonError::AllocationFailed);
            }
            return Ok(align);
        }
        let start = align_to(self.bump, align)?;
        let end = start
            .checked_add(new_size)
            .ok_or(CanonError::AllocationFailed)?;
        if (end as usize) > self.data.len() {
            return Err(CanonError::AllocationFailed);
        }
        if old_size > 0 {
            let copy_len = (old_size.min(new_size)) as usize;
            self.data
                .copy_within(old_ptr as usize..old_ptr as usize + copy_len, start as usize);
        }
        self.bump = end;
        Ok(start)
    }

    /// Validates alignment and bounds, returning an immutable byte slice.
    pub fn checked_slice(&self, ptr: u32, len: u32, align: u32) -> Result<&[u8], CanonError> {
        if align == 0 || !align.is_power_of_two() || (ptr & (align - 1)) != 0 {
            return Err(CanonError::UnalignedPointer { ptr, align });
        }
        let end = ptr
            .checked_add(len)
            .ok_or(CanonError::OutOfBounds {
                ptr,
                len,
                mem_len: self.data.len(),
            })?;
        if (end as usize) > self.data.len() {
            return Err(CanonError::OutOfBounds {
                ptr,
                len,
                mem_len: self.data.len(),
            });
        }
        Ok(&self.data[ptr as usize..end as usize])
    }

    /// Validates alignment and bounds, returning a mutable byte slice.
    pub fn checked_slice_mut(
        &mut self,
        ptr: u32,
        len: u32,
        align: u32,
    ) -> Result<&mut [u8], CanonError> {
        if align == 0 || !align.is_power_of_two() || (ptr & (align - 1)) != 0 {
            return Err(CanonError::UnalignedPointer { ptr, align });
        }
        let mem_len = self.data.len();
        let end = ptr.checked_add(len).ok_or(CanonError::OutOfBounds {
            ptr,
            len,
            mem_len,
        })?;
        if (end as usize) > mem_len {
            return Err(CanonError::OutOfBounds {
                ptr,
                len,
                mem_len,
            });
        }
        Ok(&mut self.data[ptr as usize..end as usize])
    }
}

/// Allocates an aligned slot via `cabi_realloc` and lowers `val` into `mem`.
pub fn lower_alloc(
    mem: &mut CanonMemory,
    ty: &CanonType,
    val: &CanonVal,
) -> Result<u32, CanonError> {
    lower_alloc_with_limits(mem, ty, val, CanonLimits::default())
}

/// Allocates an aligned slot via `cabi_realloc` and lowers `val` into `mem`
/// under explicit [`CanonLimits`].
pub fn lower_alloc_with_limits(
    mem: &mut CanonMemory,
    ty: &CanonType,
    val: &CanonVal,
    limits: CanonLimits,
) -> Result<u32, CanonError> {
    let (size, align) = ty.size_and_align_with_depth(0, limits.max_depth)?;
    let ptr = mem.cabi_realloc(0, 0, align, size)?;
    let mut budget = CanonBudget::new(limits);
    lower_known(mem, ptr, ty, val, size, align, 0, &mut budget, true)?;
    Ok(ptr)
}

/// Lowers `val` into linear memory `mem` at `ptr` according to `ty`, enforcing
/// exact alignment, bounds, and resource-budget checks.
pub fn lower(
    mem: &mut CanonMemory,
    ptr: u32,
    ty: &CanonType,
    val: &CanonVal,
) -> Result<(), CanonError> {
    lower_with_limits(mem, ptr, ty, val, CanonLimits::default())
}

/// Lowers `val` into linear memory `mem` at `ptr` according to `ty` under explicit [`CanonLimits`].
pub fn lower_with_limits(
    mem: &mut CanonMemory,
    ptr: u32,
    ty: &CanonType,
    val: &CanonVal,
    limits: CanonLimits,
) -> Result<(), CanonError> {
    let mut budget = CanonBudget::new(limits);
    let (size, align) = ty.size_and_align_with_depth(0, limits.max_depth)?;
    lower_known(mem, ptr, ty, val, size, align, 0, &mut budget, false)
}

#[allow(clippy::too_many_arguments)]
fn lower_known(
    mem: &mut CanonMemory,
    ptr: u32,
    ty: &CanonType,
    val: &CanonVal,
    size: u32,
    align: u32,
    depth: usize,
    budget: &mut CanonBudget,
    slot_prevalidated: bool,
) -> Result<(), CanonError> {
    if depth > budget.limits.max_depth {
        return Err(CanonError::MaxDepthExceeded);
    }
    budget.charge_value()?;
    if !slot_prevalidated {
        let _ = mem.checked_slice(ptr, size, align)?;
    }

    let base = ptr as usize;
    match (ty, val) {
        (CanonType::Bool, CanonVal::Bool(v)) => {
            mem.data[base] = u8::from(*v);
            Ok(())
        }
        (CanonType::U8, CanonVal::U8(v)) => {
            mem.data[base] = *v;
            Ok(())
        }
        (CanonType::S8, CanonVal::S8(v)) => {
            mem.data[base] = *v as u8;
            Ok(())
        }
        (CanonType::U16, CanonVal::U16(v)) => {
            mem.data[base..base + 2].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (CanonType::S16, CanonVal::S16(v)) => {
            mem.data[base..base + 2].copy_from_slice(&(*v as u16).to_le_bytes());
            Ok(())
        }
        (CanonType::U32, CanonVal::U32(v)) => {
            mem.data[base..base + 4].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (CanonType::S32, CanonVal::S32(v)) => {
            mem.data[base..base + 4].copy_from_slice(&(*v as u32).to_le_bytes());
            Ok(())
        }
        (CanonType::U64, CanonVal::U64(v)) => {
            mem.data[base..base + 8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (CanonType::S64, CanonVal::S64(v)) => {
            mem.data[base..base + 8].copy_from_slice(&(*v as u64).to_le_bytes());
            Ok(())
        }
        (CanonType::F32, CanonVal::F32(v)) => {
            mem.data[base..base + 4].copy_from_slice(&v.to_bits().to_le_bytes());
            Ok(())
        }
        (CanonType::F64, CanonVal::F64(v)) => {
            mem.data[base..base + 8].copy_from_slice(&v.to_bits().to_le_bytes());
            Ok(())
        }
        (CanonType::Char, CanonVal::Char(c)) => {
            mem.data[base..base + 4].copy_from_slice(&(*c as u32).to_le_bytes());
            Ok(())
        }
        (CanonType::Own(expected_ty), CanonVal::Own(h)) => {
            if h.ty != *expected_ty {
                return Err(CanonError::TypeMismatch);
            }
            mem.data[base..base + 4].copy_from_slice(&h.id.to_le_bytes());
            Ok(())
        }
        (CanonType::Borrow(expected_ty), CanonVal::Borrow(h)) => {
            if h.ty != *expected_ty {
                return Err(CanonError::TypeMismatch);
            }
            mem.data[base..base + 4].copy_from_slice(&h.id.to_le_bytes());
            Ok(())
        }
        (CanonType::String, CanonVal::String(s)) => {
            let bytes = s.as_bytes();
            budget.charge_bytes(bytes.len())?;
            let byte_len = u32::try_from(bytes.len()).map_err(|_| CanonError::ArithmeticOverflow)?;
            let data_ptr = if byte_len == 0 {
                0
            } else {
                let p = mem.cabi_realloc(0, 0, 1, byte_len)?;
                let p_usize = p as usize;
                mem.data[p_usize..p_usize + bytes.len()].copy_from_slice(bytes);
                p
            };
            mem.data[base..base + 4].copy_from_slice(&data_ptr.to_le_bytes());
            mem.data[base + 4..base + 8].copy_from_slice(&byte_len.to_le_bytes());
            Ok(())
        }
        (CanonType::List(elem_ty), CanonVal::List(elems)) => {
            let (elem_size, elem_align) =
                elem_ty.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
            if elems.len() > budget.limits.max_list_elements {
                return Err(CanonError::MaxElementsExceeded {
                    count: elems.len(),
                    max: budget.limits.max_list_elements,
                });
            }
            budget.ensure_remaining_values(elems.len())?;
            let count = u32::try_from(elems.len()).map_err(|_| CanonError::ArithmeticOverflow)?;
            let total_bytes = count
                .checked_mul(elem_size)
                .ok_or(CanonError::ArithmeticOverflow)?;
            let data_ptr = if count == 0 {
                if (elem_align as usize) <= mem.len() {
                    elem_align
                } else {
                    0
                }
            } else {
                let p = mem.cabi_realloc(0, 0, elem_align, total_bytes)?;
                if !lower_primitive_list_fast(mem, p, elem_ty, elems, budget)? {
                    for (i, item) in elems.iter().enumerate() {
                        let elem_off = p + (i as u32) * elem_size;
                        lower_known(
                            mem,
                            elem_off,
                            elem_ty,
                            item,
                            elem_size,
                            elem_align,
                            depth + 1,
                            budget,
                            true,
                        )?;
                    }
                }
                p
            };
            mem.data[base..base + 4].copy_from_slice(&data_ptr.to_le_bytes());
            mem.data[base + 4..base + 8].copy_from_slice(&count.to_le_bytes());
            Ok(())
        }
        (CanonType::Option(inner_ty), CanonVal::Option(opt)) => match opt {
            None => {
                mem.data[base] = 0;
                Ok(())
            }
            Some(inner_val) => {
                mem.data[base] = 1;
                let (inner_size, inner_align) =
                    inner_ty.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                let payload_off = align_to(1, inner_align)?;
                let payload_ptr = ptr
                    .checked_add(payload_off)
                    .ok_or(CanonError::ArithmeticOverflow)?;
                lower_known(
                    mem,
                    payload_ptr,
                    inner_ty,
                    inner_val,
                    inner_size,
                    inner_align,
                    depth + 1,
                    budget,
                    true,
                )
            }
        },
        (CanonType::Result { ok, err }, CanonVal::Result(res)) => {
            let (ok_size, ok_align) = match ok.as_deref() {
                Some(t) => t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?,
                None => (0, 1),
            };
            let (err_size, err_align) = match err.as_deref() {
                Some(t) => t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?,
                None => (0, 1),
            };
            let payload_align = ok_align.max(err_align);
            let payload_off = align_to(1, payload_align)?;
            let payload_ptr = ptr
                .checked_add(payload_off)
                .ok_or(CanonError::ArithmeticOverflow)?;
            match res {
                Ok(val_opt) => {
                    mem.data[base] = 0;
                    match (ok.as_deref(), val_opt.as_deref()) {
                        (Some(t), Some(v)) => lower_known(
                            mem,
                            payload_ptr,
                            t,
                            v,
                            ok_size,
                            ok_align,
                            depth + 1,
                            budget,
                            true,
                        ),
                        (None, None) => Ok(()),
                        _ => Err(CanonError::TypeMismatch),
                    }
                }
                Err(val_opt) => {
                    mem.data[base] = 1;
                    match (err.as_deref(), val_opt.as_deref()) {
                        (Some(t), Some(v)) => lower_known(
                            mem,
                            payload_ptr,
                            t,
                            v,
                            err_size,
                            err_align,
                            depth + 1,
                            budget,
                            true,
                        ),
                        (None, None) => Ok(()),
                        _ => Err(CanonError::TypeMismatch),
                    }
                }
            }
        }
        (CanonType::Record(field_tys), CanonVal::Record(field_vals)) => {
            if field_tys.len() != field_vals.len() {
                return Err(CanonError::TypeMismatch);
            }
            budget.ensure_remaining_values(field_tys.len())?;
            let mut off = 0u32;
            for (ft, fv) in field_tys.iter().zip(field_vals.iter()) {
                let (fs, fa) = ft.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                off = align_to(off, fa)?;
                let field_ptr = ptr
                    .checked_add(off)
                    .ok_or(CanonError::ArithmeticOverflow)?;
                lower_known(
                    mem,
                    field_ptr,
                    ft,
                    fv,
                    fs,
                    fa,
                    depth + 1,
                    budget,
                    true,
                )?;
                off = off
                    .checked_add(fs)
                    .ok_or(CanonError::ArithmeticOverflow)?;
            }
            Ok(())
        }
        (
            CanonType::Variant(cases),
            CanonVal::Variant {
                discriminant,
                payload,
            },
        ) => {
            let idx = *discriminant as usize;
            if idx >= cases.len() {
                return Err(CanonError::InvalidDiscriminant {
                    discriminant: *discriminant,
                    max: u32::try_from(cases.len().saturating_sub(1)).unwrap_or(u32::MAX),
                });
            }
            let disc_size = discriminant_size(cases.len());
            match disc_size {
                1 => mem.data[base] = *discriminant as u8,
                2 => mem.data[base..base + 2].copy_from_slice(&(*discriminant as u16).to_le_bytes()),
                _ => mem.data[base..base + 4].copy_from_slice(&discriminant.to_le_bytes()),
            }
            let mut payload_align = 1u32;
            for c in cases.iter().flatten() {
                payload_align = payload_align.max(c.align_with_depth(depth + 1, budget.limits.max_depth)?);
            }
            let payload_off = align_to(disc_size, payload_align)?;
            let payload_ptr = ptr
                .checked_add(payload_off)
                .ok_or(CanonError::ArithmeticOverflow)?;
            match (&cases[idx], payload.as_deref()) {
                (Some(t), Some(v)) => {
                    let (ts, ta) = t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                    lower_known(mem, payload_ptr, t, v, ts, ta, depth + 1, budget, true)
                }
                (None, None) => Ok(()),
                _ => Err(CanonError::TypeMismatch),
            }
        }
        _ => Err(CanonError::TypeMismatch),
    }
}

/// Bulk-lowers primitive-element lists directly into the pre-allocated linear-memory slice,
/// avoiding per-element recursion, layout recomputation, and redundant bounds checks.
/// Returns `Ok(true)` if handled, `Ok(false)` to fall back to general element lowering.
#[inline]
fn lower_primitive_list_fast(
    mem: &mut CanonMemory,
    data_ptr: u32,
    elem_ty: &CanonType,
    elems: &[CanonVal],
    budget: &mut CanonBudget,
) -> Result<bool, CanonError> {
    let base = data_ptr as usize;
    match elem_ty {
        CanonType::Bool => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len()];
            for (d, item) in dst.iter_mut().zip(elems.iter()) {
                let CanonVal::Bool(v) = item else { return Err(CanonError::TypeMismatch); };
                *d = u8::from(*v);
            }
            Ok(true)
        }
        CanonType::U8 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len()];
            for (d, item) in dst.iter_mut().zip(elems.iter()) {
                let CanonVal::U8(v) = item else { return Err(CanonError::TypeMismatch); };
                *d = *v;
            }
            Ok(true)
        }
        CanonType::S8 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len()];
            for (d, item) in dst.iter_mut().zip(elems.iter()) {
                let CanonVal::S8(v) = item else { return Err(CanonError::TypeMismatch); };
                *d = *v as u8;
            }
            Ok(true)
        }
        CanonType::U16 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 2];
            for (chunk, item) in dst.chunks_exact_mut(2).zip(elems.iter()) {
                let CanonVal::U16(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            Ok(true)
        }
        CanonType::S16 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 2];
            for (chunk, item) in dst.chunks_exact_mut(2).zip(elems.iter()) {
                let CanonVal::S16(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&(*v as u16).to_le_bytes());
            }
            Ok(true)
        }
        CanonType::U32 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::U32(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            Ok(true)
        }
        CanonType::S32 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::S32(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&(*v as u32).to_le_bytes());
            }
            Ok(true)
        }
        CanonType::F32 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::F32(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok(true)
        }
        CanonType::Char => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::Char(c) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&(*c as u32).to_le_bytes());
            }
            Ok(true)
        }
        CanonType::U64 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 8];
            for (chunk, item) in dst.chunks_exact_mut(8).zip(elems.iter()) {
                let CanonVal::U64(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            Ok(true)
        }
        CanonType::S64 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 8];
            for (chunk, item) in dst.chunks_exact_mut(8).zip(elems.iter()) {
                let CanonVal::S64(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&(*v as u64).to_le_bytes());
            }
            Ok(true)
        }
        CanonType::F64 => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 8];
            for (chunk, item) in dst.chunks_exact_mut(8).zip(elems.iter()) {
                let CanonVal::F64(v) = item else { return Err(CanonError::TypeMismatch); };
                chunk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok(true)
        }
        CanonType::Own(expected_ty) => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::Own(h) = item else { return Err(CanonError::TypeMismatch); };
                if h.ty != *expected_ty {
                    return Err(CanonError::TypeMismatch);
                }
                chunk.copy_from_slice(&h.id.to_le_bytes());
            }
            Ok(true)
        }
        CanonType::Borrow(expected_ty) => {
            budget.charge_values(elems.len())?;
            let dst = &mut mem.data[base..base + elems.len() * 4];
            for (chunk, item) in dst.chunks_exact_mut(4).zip(elems.iter()) {
                let CanonVal::Borrow(h) = item else { return Err(CanonError::TypeMismatch); };
                if h.ty != *expected_ty {
                    return Err(CanonError::TypeMismatch);
                }
                chunk.copy_from_slice(&h.id.to_le_bytes());
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Lifts a [`CanonVal`] from linear memory `mem` at `ptr` according to `ty`,
/// enforcing exact alignment, bounds, UTF-8, Unicode scalar, discriminant,
/// element-count, and cumulative host-budget checks.
pub fn lift(mem: &CanonMemory, ptr: u32, ty: &CanonType) -> Result<CanonVal, CanonError> {
    lift_with_limits(mem, ptr, ty, CanonLimits::default())
}

/// Lifts a [`CanonVal`] from linear memory `mem` at `ptr` according to `ty`
/// under explicit [`CanonLimits`].
pub fn lift_with_limits(
    mem: &CanonMemory,
    ptr: u32,
    ty: &CanonType,
    limits: CanonLimits,
) -> Result<CanonVal, CanonError> {
    let mut budget = CanonBudget::new(limits);
    let (size, align) = ty.size_and_align_with_depth(0, limits.max_depth)?;
    lift_known(mem, ptr, ty, size, align, 0, &mut budget, false)
}

#[allow(clippy::too_many_arguments)]
fn lift_known(
    mem: &CanonMemory,
    ptr: u32,
    ty: &CanonType,
    size: u32,
    align: u32,
    depth: usize,
    budget: &mut CanonBudget,
    slot_prevalidated: bool,
) -> Result<CanonVal, CanonError> {
    if depth > budget.limits.max_depth {
        return Err(CanonError::MaxDepthExceeded);
    }
    budget.charge_value()?;
    let slot = if slot_prevalidated {
        let base = ptr as usize;
        &mem.data[base..base + size as usize]
    } else {
        mem.checked_slice(ptr, size, align)?
    };

    match ty {
        CanonType::Bool => Ok(CanonVal::Bool(slot[0] != 0)),
        CanonType::U8 => Ok(CanonVal::U8(slot[0])),
        CanonType::S8 => Ok(CanonVal::S8(slot[0] as i8)),
        CanonType::U16 => Ok(CanonVal::U16(u16::from_le_bytes([slot[0], slot[1]]))),
        CanonType::S16 => Ok(CanonVal::S16(u16::from_le_bytes([slot[0], slot[1]]) as i16)),
        CanonType::U32 => Ok(CanonVal::U32(u32::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3],
        ]))),
        CanonType::S32 => Ok(CanonVal::S32(u32::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3],
        ]) as i32)),
        CanonType::U64 => Ok(CanonVal::U64(u64::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3], slot[4], slot[5], slot[6], slot[7],
        ]))),
        CanonType::S64 => Ok(CanonVal::S64(u64::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3], slot[4], slot[5], slot[6], slot[7],
        ]) as i64)),
        CanonType::F32 => Ok(CanonVal::F32(f32::from_bits(u32::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3],
        ])))),
        CanonType::F64 => Ok(CanonVal::F64(f64::from_bits(u64::from_le_bytes([
            slot[0], slot[1], slot[2], slot[3], slot[4], slot[5], slot[6], slot[7],
        ])))),
        CanonType::Char => {
            let code = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
            let ch = char::from_u32(code).ok_or(CanonError::InvalidChar(code))?;
            Ok(CanonVal::Char(ch))
        }
        CanonType::Own(res_ty) => Ok(CanonVal::Own(OwnHandle {
            id: u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]),
            ty: *res_ty,
        })),
        CanonType::Borrow(res_ty) => Ok(CanonVal::Borrow(BorrowHandle {
            id: u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]),
            ty: *res_ty,
        })),
        CanonType::String => {
            let data_ptr = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
            let byte_len = u32::from_le_bytes([slot[4], slot[5], slot[6], slot[7]]);
            let bytes = mem.checked_slice(data_ptr, byte_len, 1)?;
            budget.charge_bytes(bytes.len())?;
            let s = core::str::from_utf8(bytes).map_err(|_| CanonError::InvalidUtf8)?;
            Ok(CanonVal::String(String::from(s)))
        }
        CanonType::List(elem_ty) => {
            let data_ptr = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
            let count = u32::from_le_bytes([slot[4], slot[5], slot[6], slot[7]]);
            let (elem_size, elem_align) =
                elem_ty.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
            let total_bytes = count
                .checked_mul(elem_size)
                .ok_or(CanonError::ArithmeticOverflow)?;
            // Validate alignment & bounds of the whole contiguous backing array first.
            let backing = mem.checked_slice(data_ptr, total_bytes, elem_align)?;
            let count_usize = count as usize;
            if count_usize > budget.limits.max_list_elements {
                return Err(CanonError::MaxElementsExceeded {
                    count: count_usize,
                    max: budget.limits.max_list_elements,
                });
            }
            // Reject ZST / small-element bombs before allocating or spinning.
            budget.ensure_remaining_values(count_usize)?;

            if let Some(items) = lift_primitive_list_fast(mem, backing, elem_ty, count_usize, budget)? {
                return Ok(CanonVal::List(items));
            }

            let init_cap = if elem_size > 0 {
                count_usize
            } else {
                count_usize.min(1024)
            };
            let mut items = Vec::with_capacity(init_cap);
            for i in 0..count {
                let elem_ptr = data_ptr + i * elem_size;
                items.push(lift_known(
                    mem,
                    elem_ptr,
                    elem_ty,
                    elem_size,
                    elem_align,
                    depth + 1,
                    budget,
                    true,
                )?);
            }
            Ok(CanonVal::List(items))
        }
        CanonType::Option(inner_ty) => {
            let disc = slot[0];
            match disc {
                0 => Ok(CanonVal::Option(None)),
                1 => {
                    let (inner_size, inner_align) =
                        inner_ty.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                    let payload_off = align_to(1, inner_align)?;
                    let payload_ptr = ptr
                        .checked_add(payload_off)
                        .ok_or(CanonError::ArithmeticOverflow)?;
                    let inner = lift_known(
                        mem,
                        payload_ptr,
                        inner_ty,
                        inner_size,
                        inner_align,
                        depth + 1,
                        budget,
                        true,
                    )?;
                    Ok(CanonVal::Option(Some(Box::new(inner))))
                }
                other => Err(CanonError::InvalidDiscriminant {
                    discriminant: other as u32,
                    max: 1,
                }),
            }
        }
        CanonType::Result { ok, err } => {
            let disc = slot[0];
            let (ok_size, ok_align) = match ok.as_deref() {
                Some(t) => t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?,
                None => (0, 1),
            };
            let (err_size, err_align) = match err.as_deref() {
                Some(t) => t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?,
                None => (0, 1),
            };
            let payload_align = ok_align.max(err_align);
            let payload_off = align_to(1, payload_align)?;
            let payload_ptr = ptr
                .checked_add(payload_off)
                .ok_or(CanonError::ArithmeticOverflow)?;
            match disc {
                0 => {
                    let v = match ok.as_deref() {
                        Some(t) => Some(Box::new(lift_known(
                            mem,
                            payload_ptr,
                            t,
                            ok_size,
                            ok_align,
                            depth + 1,
                            budget,
                            true,
                        )?)),
                        None => None,
                    };
                    Ok(CanonVal::Result(Ok(v)))
                }
                1 => {
                    let v = match err.as_deref() {
                        Some(t) => Some(Box::new(lift_known(
                            mem,
                            payload_ptr,
                            t,
                            err_size,
                            err_align,
                            depth + 1,
                            budget,
                            true,
                        )?)),
                        None => None,
                    };
                    Ok(CanonVal::Result(Err(v)))
                }
                other => Err(CanonError::InvalidDiscriminant {
                    discriminant: other as u32,
                    max: 1,
                }),
            }
        }
        CanonType::Record(field_tys) => {
            budget.ensure_remaining_values(field_tys.len())?;
            let mut off = 0u32;
            let mut fields = Vec::with_capacity(field_tys.len().min(1024));
            for ft in field_tys {
                let (fs, fa) = ft.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                off = align_to(off, fa)?;
                let field_ptr = ptr
                    .checked_add(off)
                    .ok_or(CanonError::ArithmeticOverflow)?;
                fields.push(lift_known(
                    mem,
                    field_ptr,
                    ft,
                    fs,
                    fa,
                    depth + 1,
                    budget,
                    true,
                )?);
                off = off
                    .checked_add(fs)
                    .ok_or(CanonError::ArithmeticOverflow)?;
            }
            Ok(CanonVal::Record(fields))
        }
        CanonType::Variant(cases) => {
            if cases.is_empty() {
                return Err(CanonError::InvalidDiscriminant {
                    discriminant: 0,
                    max: 0,
                });
            }
            let disc_size = discriminant_size(cases.len());
            let disc = match disc_size {
                1 => slot[0] as u32,
                2 => u16::from_le_bytes([slot[0], slot[1]]) as u32,
                _ => u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]),
            };
            let idx = disc as usize;
            if idx >= cases.len() {
                return Err(CanonError::InvalidDiscriminant {
                    discriminant: disc,
                    max: u32::try_from(cases.len() - 1).unwrap_or(u32::MAX),
                });
            }
            let mut payload_align = 1u32;
            for c in cases.iter().flatten() {
                payload_align =
                    payload_align.max(c.align_with_depth(depth + 1, budget.limits.max_depth)?);
            }
            let payload_off = align_to(disc_size, payload_align)?;
            let payload_ptr = ptr
                .checked_add(payload_off)
                .ok_or(CanonError::ArithmeticOverflow)?;
            let payload = match &cases[idx] {
                Some(t) => {
                    let (ts, ta) = t.size_and_align_with_depth(depth + 1, budget.limits.max_depth)?;
                    Some(Box::new(lift_known(
                        mem,
                        payload_ptr,
                        t,
                        ts,
                        ta,
                        depth + 1,
                        budget,
                        true,
                    )?))
                }
                None => None,
            };
            Ok(CanonVal::Variant {
                discriminant: disc,
                payload,
            })
        }
    }
}

/// Bulk-lifts primitive and string lists directly from a pre-validated backing slice,
/// eliminating per-element recursion, layout recomputation, and redundant bounds checks.
#[inline]
fn lift_primitive_list_fast(
    mem: &CanonMemory,
    backing: &[u8],
    elem_ty: &CanonType,
    count: usize,
    budget: &mut CanonBudget,
) -> Result<Option<Vec<CanonVal>>, CanonError> {
    match elem_ty {
        CanonType::Bool => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for &b in backing {
                items.push(CanonVal::Bool(b != 0));
            }
            Ok(Some(items))
        }
        CanonType::U8 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for &b in backing {
                items.push(CanonVal::U8(b));
            }
            Ok(Some(items))
        }
        CanonType::S8 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for &b in backing {
                items.push(CanonVal::S8(b as i8));
            }
            Ok(Some(items))
        }
        CanonType::U16 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(2) {
                items.push(CanonVal::U16(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(Some(items))
        }
        CanonType::S16 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(2) {
                items.push(CanonVal::S16(u16::from_le_bytes([c[0], c[1]]) as i16));
            }
            Ok(Some(items))
        }
        CanonType::U32 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                items.push(CanonVal::U32(u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
            Ok(Some(items))
        }
        CanonType::S32 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                items.push(CanonVal::S32(
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32
                ));
            }
            Ok(Some(items))
        }
        CanonType::F32 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                items.push(CanonVal::F32(f32::from_bits(u32::from_le_bytes([
                    c[0], c[1], c[2], c[3],
                ]))));
            }
            Ok(Some(items))
        }
        CanonType::Char => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                let code = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let ch = char::from_u32(code).ok_or(CanonError::InvalidChar(code))?;
                items.push(CanonVal::Char(ch));
            }
            Ok(Some(items))
        }
        CanonType::U64 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(8) {
                items.push(CanonVal::U64(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ])));
            }
            Ok(Some(items))
        }
        CanonType::S64 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(8) {
                items.push(CanonVal::S64(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]) as i64));
            }
            Ok(Some(items))
        }
        CanonType::F64 => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(8) {
                items.push(CanonVal::F64(f64::from_bits(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]))));
            }
            Ok(Some(items))
        }
        CanonType::Own(res_ty) => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                items.push(CanonVal::Own(OwnHandle {
                    id: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    ty: *res_ty,
                }));
            }
            Ok(Some(items))
        }
        CanonType::Borrow(res_ty) => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(4) {
                items.push(CanonVal::Borrow(BorrowHandle {
                    id: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    ty: *res_ty,
                }));
            }
            Ok(Some(items))
        }
        CanonType::String => {
            budget.charge_values(count)?;
            let mut items = Vec::with_capacity(count);
            for c in backing.chunks_exact(8) {
                let s_ptr = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let s_len = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                let s_bytes = mem.checked_slice(s_ptr, s_len, 1)?;
                budget.charge_bytes(s_bytes.len())?;
                let s = core::str::from_utf8(s_bytes).map_err(|_| CanonError::InvalidUtf8)?;
                items.push(CanonVal::String(String::from(s)));
            }
            Ok(Some(items))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn resource_table_refuses_drop_own_while_borrows_exist_preventing_uaf() {
        let mut table = ResourceTable::default();
        let stream_ty = ResourceTypeId(1);
        let dir_ty = ResourceTypeId(2);

        let own = table.new_own(stream_ty, ResourceRep(0xCAFE)).unwrap();
        assert_eq!(table.rep_own(own), Ok(ResourceRep(0xCAFE)));
        assert_eq!(table.lend_count(own), Ok(0));

        // Take two concurrent borrows.
        let b1 = table.borrow(own).unwrap();
        let b2 = table.borrow(own).unwrap();
        assert_eq!(table.lend_count(own), Ok(2));
        assert_eq!(table.rep_borrow(b1), Ok(ResourceRep(0xCAFE)));
        assert_eq!(table.rep_borrow(b2), Ok(ResourceRep(0xCAFE)));

        // Attempting to drop or transfer `own` while borrows are active MUST fail!
        assert_eq!(
            table.drop_own(own),
            Err(ResourceError::ActiveBorrowsRemain {
                own_id: own.id,
                borrow_count: 2,
            })
        );
        assert_eq!(
            table.transfer_own(own),
            Err(ResourceError::ActiveBorrowsRemain {
                own_id: own.id,
                borrow_count: 2,
            })
        );

        // Drop first borrow -> still 1 active borrow, drop_own still refused.
        table.drop_borrow(b1).unwrap();
        assert_eq!(table.rep_borrow(b1), Err(ResourceError::InvalidHandle));
        assert_eq!(table.lend_count(own), Ok(1));
        assert_eq!(
            table.drop_own(own),
            Err(ResourceError::ActiveBorrowsRemain {
                own_id: own.id,
                borrow_count: 1,
            })
        );

        // Wrong type check.
        assert_eq!(
            table.rep_own(OwnHandle {
                id: own.id,
                ty: dir_ty
            }),
            Err(ResourceError::TypeMismatch {
                expected: dir_ty,
                actual: stream_ty,
            })
        );

        // Drop final borrow -> now drop_own succeeds and returns the rep.
        table.drop_borrow(b2).unwrap();
        assert_eq!(table.lend_count(own), Ok(0));
        assert_eq!(table.drop_own(own), Ok(ResourceRep(0xCAFE)));
        // Double-drop is rejected as InvalidHandle.
        assert_eq!(table.drop_own(own), Err(ResourceError::InvalidHandle));
        assert!(table.is_empty());
    }

    #[test]
    fn canonical_abi_lift_lower_roundtrip_string_list_option_result_record_variant() {
        let mut mem = CanonMemory::new(4096);

        // Record { flag: bool, count: u64, label: string, tags: list<string>, opt: option<u32> }
        // Exercises mixed 1-byte, 8-byte, and 4-byte field alignment padding.
        let rec_ty = CanonType::Record(vec![
            CanonType::Bool,
            CanonType::U64,
            CanonType::String,
            CanonType::List(Box::new(CanonType::String)),
            CanonType::Option(Box::new(CanonType::U32)),
        ]);
        assert_eq!(rec_ty.align(), 8);
        // Layout:
        //   0: bool (1) + 7 pad
        //   8: u64 (8)
        //  16: string (8)
        //  24: list<string> (8)
        //  32: option<u32> (8: disc 1 + 3 pad + u32 4)
        //  total = 40
        assert_eq!(rec_ty.size().unwrap(), 40);

        let rec_val = CanonVal::Record(vec![
            CanonVal::Bool(true),
            CanonVal::U64(0x1122_3344_5566_7788),
            CanonVal::String(String::from("hello SexOS")),
            CanonVal::List(vec![
                CanonVal::String(String::from("wasip2")),
                CanonVal::String(String::from("component-model")),
                CanonVal::String(String::from("")),
            ]),
            CanonVal::Option(Some(Box::new(CanonVal::U32(99)))),
        ]);

        let ptr = lower_alloc(&mut mem, &rec_ty, &rec_val).unwrap();
        assert_eq!(ptr % 8, 0);
        let lifted = lift(&mem, ptr, &rec_ty).unwrap();
        assert_eq!(lifted, rec_val);

        // Result<record, string>: test both Ok and Err arms.
        let res_ty = CanonType::Result {
            ok: Some(Box::new(rec_ty.clone())),
            err: Some(Box::new(CanonType::String)),
        };
        let ok_val = CanonVal::Result(Ok(Some(Box::new(rec_val.clone()))));
        let ok_ptr = lower_alloc(&mut mem, &res_ty, &ok_val).unwrap();
        assert_eq!(lift(&mem, ok_ptr, &res_ty).unwrap(), ok_val);

        let err_val = CanonVal::Result(Err(Some(Box::new(CanonVal::String(String::from(
            "permission denied",
        ))))));
        let err_ptr = lower_alloc(&mut mem, &res_ty, &err_val).unwrap();
        assert_eq!(lift(&mem, err_ptr, &res_ty).unwrap(), err_val);

        // Variant: unit case, u16 case, list<u64> case.
        let var_ty = CanonType::Variant(vec![
            None,
            Some(CanonType::U16),
            Some(CanonType::List(Box::new(CanonType::U64))),
        ]);
        let v0 = CanonVal::Variant {
            discriminant: 0,
            payload: None,
        };
        let v2 = CanonVal::Variant {
            discriminant: 2,
            payload: Some(Box::new(CanonVal::List(vec![
                CanonVal::U64(1),
                CanonVal::U64(u64::MAX),
            ]))),
        };
        let p0 = lower_alloc(&mut mem, &var_ty, &v0).unwrap();
        let p2 = lower_alloc(&mut mem, &var_ty, &v2).unwrap();
        assert_eq!(lift(&mem, p0, &var_ty).unwrap(), v0);
        assert_eq!(lift(&mem, p2, &var_ty).unwrap(), v2);
    }

    #[test]
    fn canonical_abi_rejects_unaligned_oob_invalid_utf8_and_bad_discriminant() {
        let mut mem = CanonMemory::new(64);

        // Unaligned pointer for u32 (align 4).
        assert_eq!(
            lift(&mem, 3, &CanonType::U32),
            Err(CanonError::UnalignedPointer { ptr: 3, align: 4 })
        );

        // Out-of-bounds pointer.
        assert_eq!(
            lift(&mem, 60, &CanonType::U64),
            Err(CanonError::UnalignedPointer { ptr: 60, align: 8 })
        );
        assert_eq!(
            lift(&mem, 64, &CanonType::U64),
            Err(CanonError::OutOfBounds {
                ptr: 64,
                len: 8,
                mem_len: 64,
            })
        );

        // Invalid UTF-8 string bytes.
        mem.as_mut_slice()[32..35].copy_from_slice(&[0xFF, 0xFE, 0xFD]);
        mem.as_mut_slice()[8..12].copy_from_slice(&32u32.to_le_bytes());
        mem.as_mut_slice()[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(lift(&mem, 8, &CanonType::String), Err(CanonError::InvalidUtf8));

        // Invalid UTF-16 surrogate char (0xD800).
        mem.as_mut_slice()[16..20].copy_from_slice(&0xD800u32.to_le_bytes());
        assert_eq!(
            lift(&mem, 16, &CanonType::Char),
            Err(CanonError::InvalidChar(0xD800))
        );

        // Invalid option discriminant (2).
        mem.as_mut_slice()[24] = 2;
        assert_eq!(
            lift(&mem, 24, &CanonType::Option(Box::new(CanonType::U32))),
            Err(CanonError::InvalidDiscriminant {
                discriminant: 2,
                max: 1,
            })
        );

        // List with unaligned element backing pointer (u64 requires align 8, point at 12).
        mem.as_mut_slice()[40..44].copy_from_slice(&12u32.to_le_bytes());
        mem.as_mut_slice()[44..48].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            lift(&mem, 40, &CanonType::List(Box::new(CanonType::U64))),
            Err(CanonError::UnalignedPointer { ptr: 12, align: 8 })
        );
    }

    #[test]
    fn zst_list_with_u32_max_count_is_rejected_without_oom() {
        let mut mem = CanonMemory::new(64);
        // Empty record and nested empty record are zero-sized types (size == 0).
        let zst_ty = CanonType::Record(vec![]);
        let nested_zst_ty = CanonType::Record(vec![zst_ty.clone()]);
        assert_eq!(zst_ty.size(), Ok(0));
        assert_eq!(nested_zst_ty.size(), Ok(0));

        // Guest writes (data_ptr = 16, count = u32::MAX) for list<record{}>.
        mem.as_mut_slice()[8..12].copy_from_slice(&16u32.to_le_bytes());
        mem.as_mut_slice()[12..16].copy_from_slice(&u32::MAX.to_le_bytes());

        assert_eq!(
            lift(&mem, 8, &CanonType::List(Box::new(zst_ty.clone()))),
            Err(CanonError::MaxElementsExceeded {
                count: u32::MAX as usize,
                max: MAX_LIST_ELEMENTS,
            })
        );
        assert_eq!(
            lift(&mem, 8, &CanonType::List(Box::new(nested_zst_ty))),
            Err(CanonError::MaxElementsExceeded {
                count: u32::MAX as usize,
                max: MAX_LIST_ELEMENTS,
            })
        );

        // Small valid ZST list still round-trips cleanly.
        let small_zst_list = CanonVal::List(vec![
            CanonVal::Record(vec![]),
            CanonVal::Record(vec![]),
            CanonVal::Record(vec![]),
        ]);
        let list_ty = CanonType::List(Box::new(zst_ty));
        let ptr = lower_alloc(&mut mem, &list_ty, &small_zst_list).unwrap();
        assert_eq!(lift(&mem, ptr, &list_ty).unwrap(), small_zst_list);
    }

    #[test]
    fn nested_aliased_list_and_string_blowups_hit_budget_not_oom() {
        // 1. Nested list<list<list<u8>>> aliasing bomb:
        //    Level 2: 200 u8s at offset 16 (200 bytes)
        //    Level 1: 100 list<u8> descriptors at offset 256 (800 bytes), all pointing to Level 2
        //    Level 0: 100 list<list<u8>> descriptors at offset 1088 (800 bytes), all pointing to Level 1
        //    Total linear memory < 2 KiB, but naive lift would allocate 2,000,000+ CanonVal nodes!
        let mut mem = CanonMemory::new(4096);
        for i in 0..100u32 {
            let l1_off = 256 + (i as usize) * 8;
            mem.as_mut_slice()[l1_off..l1_off + 4].copy_from_slice(&16u32.to_le_bytes());
            mem.as_mut_slice()[l1_off + 4..l1_off + 8].copy_from_slice(&200u32.to_le_bytes());

            let l0_off = 1088 + (i as usize) * 8;
            mem.as_mut_slice()[l0_off..l0_off + 4].copy_from_slice(&256u32.to_le_bytes());
            mem.as_mut_slice()[l0_off + 4..l0_off + 8].copy_from_slice(&100u32.to_le_bytes());
        }
        // Root list descriptor at offset 8 -> (ptr = 1088, count = 100).
        mem.as_mut_slice()[8..12].copy_from_slice(&1088u32.to_le_bytes());
        mem.as_mut_slice()[12..16].copy_from_slice(&100u32.to_le_bytes());

        let ty = CanonType::List(Box::new(CanonType::List(Box::new(CanonType::List(
            Box::new(CanonType::U8),
        )))));
        assert!(matches!(
            lift(&mem, 8, &ty),
            Err(CanonError::MaxElementsExceeded { max: MAX_CANON_VALUES, .. })
        ));

        // 2. Aliased list<string> byte-payload bomb:
        //    All 256 elements point to the same 100 KiB valid UTF-8 string -> 25.6 MiB > MAX_CANON_BYTES.
        let mut str_mem = CanonMemory::new(128 * 1024);
        let str_ptr = 4096u32;
        let str_len = 100 * 1024u32;
        str_mem.as_mut_slice()[str_ptr as usize..(str_ptr + str_len) as usize].fill(b'a');
        let elems_ptr = 64u32;
        let elem_count = 256u32;
        for i in 0..elem_count {
            let off = (elems_ptr + i * 8) as usize;
            str_mem.as_mut_slice()[off..off + 4].copy_from_slice(&str_ptr.to_le_bytes());
            str_mem.as_mut_slice()[off + 4..off + 8].copy_from_slice(&str_len.to_le_bytes());
        }
        str_mem.as_mut_slice()[8..12].copy_from_slice(&elems_ptr.to_le_bytes());
        str_mem.as_mut_slice()[12..16].copy_from_slice(&elem_count.to_le_bytes());

        let str_list_ty = CanonType::List(Box::new(CanonType::String));
        assert!(matches!(
            lift(&str_mem, 8, &str_list_ty),
            Err(CanonError::MaxBytesExceeded { max: MAX_CANON_BYTES, .. })
        ));

        // Lower path also enforces the same budgets.
        let too_many_limits = CanonLimits {
            max_depth: MAX_CANON_DEPTH,
            max_list_elements: 4,
            max_values: 8,
            max_bytes: 16,
        };
        let mut small_mem = CanonMemory::new(256);
        assert_eq!(
            lower_with_limits(
                &mut small_mem,
                8,
                &CanonType::List(Box::new(CanonType::U8)),
                &CanonVal::List(vec![CanonVal::U8(1); 5]),
                too_many_limits,
            ),
            Err(CanonError::MaxElementsExceeded { count: 5, max: 4 })
        );
        assert_eq!(
            lower_with_limits(
                &mut small_mem,
                8,
                &CanonType::String,
                &CanonVal::String(String::from("0123456789abcdef0")),
                too_many_limits,
            ),
            Err(CanonError::MaxBytesExceeded { bytes: 17, max: 16 })
        );
    }

    #[test]
    fn deep_recursion_and_overflow_bounds_never_panic_or_stack_overflow() {
        // 5,000-deep Option<Option<...>> must not overflow the stack in align(), size(), lift(), or lower().
        let mut deep_opt = CanonType::U8;
        let mut deep_val = CanonVal::U8(7);
        for _ in 0..5_000 {
            deep_opt = CanonType::Option(Box::new(deep_opt));
            deep_val = CanonVal::Option(Some(Box::new(deep_val)));
        }
        assert_eq!(deep_opt.align(), 1);
        assert_eq!(deep_opt.size(), Err(CanonError::MaxDepthExceeded));
        let mut mem = CanonMemory::new(1024);
        assert_eq!(lift(&mem, 8, &deep_opt), Err(CanonError::MaxDepthExceeded));
        assert_eq!(
            lower(&mut mem, 8, &deep_opt, &deep_val),
            Err(CanonError::MaxDepthExceeded)
        );

        // Nested List<List<...>> 34 levels deep in linear memory hits MaxDepthExceeded.
        let mut deep_list_ty = CanonType::U8;
        for _ in 0..34 {
            deep_list_ty = CanonType::List(Box::new(deep_list_ty));
        }
        // Self-referential list descriptor at offset 8: ptr = 8, count = 1.
        mem.as_mut_slice()[8..12].copy_from_slice(&8u32.to_le_bytes());
        mem.as_mut_slice()[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            lift(&mem, 8, &deep_list_ty),
            Err(CanonError::MaxDepthExceeded)
        );

        // Overflowing count * elem_size and ptr + len bounds.
        mem.as_mut_slice()[16..20].copy_from_slice(&32u32.to_le_bytes());
        mem.as_mut_slice()[20..24].copy_from_slice(&((u32::MAX / 4) + 1).to_le_bytes());
        assert_eq!(
            lift(&mem, 16, &CanonType::List(Box::new(CanonType::U32))),
            Err(CanonError::ArithmeticOverflow)
        );

        // String ptr + len u32 wraparound.
        mem.as_mut_slice()[24..28].copy_from_slice(&(u32::MAX - 2).to_le_bytes());
        mem.as_mut_slice()[28..32].copy_from_slice(&10u32.to_le_bytes());
        assert_eq!(
            lift(&mem, 24, &CanonType::String),
            Err(CanonError::OutOfBounds {
                ptr: u32::MAX - 2,
                len: 10,
                mem_len: 1024,
            })
        );

        // cabi_realloc bounds on zero-sized memory and overflowing old_ptr + old_size.
        let mut empty_mem = CanonMemory::new(0);
        assert_eq!(
            empty_mem.cabi_realloc(0, 0, 8, 0),
            Err(CanonError::AllocationFailed)
        );
        assert_eq!(
            mem.cabi_realloc(u32::MAX - 2, 10, 4, 0),
            Err(CanonError::ArithmeticOverflow)
        );
    }

    #[test]
    fn iterative_drop_handles_5000_deep_trees_on_128kib_stack() {
        extern crate std;
        let handle = std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let mut opt_ty = CanonType::U8;
                let mut opt_val = CanonVal::U8(1);
                let mut rec_ty = CanonType::U32;
                let mut rec_val = CanonVal::U32(2);
                let mut var_ty = CanonType::U16;
                let mut var_val = CanonVal::U16(3);

                for _ in 0..5_000 {
                    opt_ty = CanonType::Option(Box::new(opt_ty));
                    opt_val = CanonVal::Option(Some(Box::new(opt_val)));
                    rec_ty = CanonType::Record(vec![rec_ty]);
                    rec_val = CanonVal::Record(vec![rec_val]);
                    var_ty = CanonType::Variant(vec![Some(var_ty)]);
                    var_val = CanonVal::Variant {
                        discriminant: 0,
                        payload: Some(Box::new(var_val)),
                    };
                }

                assert_eq!(opt_ty.align(), 1);
                assert_eq!(rec_ty.align(), 4);
                assert_eq!(var_ty.align(), 2);
                assert_eq!(opt_ty.size(), Err(CanonError::MaxDepthExceeded));
                assert_eq!(rec_ty.size(), Err(CanonError::MaxDepthExceeded));
                assert_eq!(var_ty.size(), Err(CanonError::MaxDepthExceeded));

                let mut mem = CanonMemory::new(256);
                assert_eq!(lift(&mem, 8, &opt_ty), Err(CanonError::MaxDepthExceeded));
                assert_eq!(
                    lower(&mut mem, 8, &opt_ty, &opt_val),
                    Err(CanonError::MaxDepthExceeded)
                );

                drop(opt_ty);
                drop(opt_val);
                drop(rec_ty);
                drop(rec_val);
                drop(var_ty);
                drop(var_val);
            })
            .expect("spawn 128 KiB stack thread");
        handle.join().expect("128 KiB stack thread must not overflow");
    }
}
