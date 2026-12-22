// SPDX-License-Identifier: GPL-3.0-only
//! Host-verifiable model of read-only typed-object page mappings.
//!
//! The durable object record (`object.rs`) names immutable content by a
//! content generation and a BLAKE3 digest per 4 KiB page.  This module is the
//! next layer: a caller may map a page-aligned range of that generation into
//! its VAS.  Mapping never exposes a live file page: it reads the bytes once,
//! checks the stored page digest, and records a read-only PTE (`Pte`) that
//! points at a content-addressed frame.  Equal pages share a frame and hold a
//! reference.  `unmap` is the only path that drops references; a frame is
//! reclaimed when the last mapping lets go.
//!
//! A mapping is bound to both object generations.  `validate` re-reads the
//! object head and marks the mapping stale (so its PTE is no longer present)
//! when a content or rights epoch has moved on.  The old pages remain pinned
//! until the caller unmaps them; remapping with a new handle is explicit.
//!
//! This is deliberately a model, not a page-table writer.  It owns portable
//! PTE state and frame references so the policy can be tested without x86.
//! The kernel/Files integration needs a real VAS insertion point (the current
//! one-shot `GLOBAL_VAS` and boot-only region grants do not have one).
//! Read-only is the only protection emitted.  A write through `write_va` is a
//! `ReadOnlyFault`, exactly what an x86 present+read-only user PTE would do.

use super::alloc::vec::Vec;

use super::object::{self, ObjectError, ObjectHandle, RIGHT_READ};
use super::{Device, Fs, BLOCK};

pub const PAGE_BYTES: u64 = BLOCK as u64;
pub const USER_VA_END: u64 = 1 << 47;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    Object(ObjectError),
    /// VA or object offset is not a multiple of `PAGE_BYTES`.
    Unaligned,
    /// `length == 0` (there is no zero-page mapping).
    EmptyRange,
    /// The requested object range is outside the current object size, or the
    /// VA range overflows / is outside the user half.
    OutOfRange,
    /// An existing mapping still owns some of the requested VA pages.
    AddressOverlap,
    /// A write touched a present, read-only mapping.
    ReadOnlyFault,
    /// No valid mapping begins in the address range (or its id is unknown).
    NotMapped,
    /// `validate` observed a different content or rights generation.
    Stale,
    /// The page bytes no longer match the object's stored page digest.
    DigestMismatch,
}

impl From<ObjectError> for MapError {
    fn from(e: ObjectError) -> Self {
        Self::Object(e)
    }
}

/// Portable PTE state for an object page inside this model.  The real kernel
/// would translate it to its present/user/read-only leaf bits; the policy is
/// the same: present and never writable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pte {
    pub frame: u32,
    pub present: bool,
    pub user: bool,
    pub writable: bool,
    pub nxe: bool,
    /// Bytes of this page that are part of the object (the last page may be
    /// partial).  The remaining bytes of the frame are zero and are not
    /// addressable by `read_map`.
    pub valid_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingInfo {
    pub id: u64,
    pub object_id: u64,
    pub va: u64,
    pub bytes: u64,
    pub pages: u32,
    pub content_generation: u64,
    pub rights_generation: u64,
}

struct Frame {
    bytes: [u8; BLOCK],
    digest: [u8; 32],
    /// References from mappings, including sharing between two mappings of
    /// the same immutable page.
    refs: u32,
    /// False after the last reference is dropped; the slot can be reused.
    in_use: bool,
}

struct Mapping {
    info: MappingInfo,
    frames: Vec<u32>,
    /// Per-page object length; equal to `info.bytes` minus the pages before
    /// it, so only the last can be partial.
    valid: Vec<u16>,
    stale: bool,
}

/// A small VAS model with a content-addressed frame table.  One mapper is one
/// address space.  It has no dependency on hardware page tables; the real
/// integration would own one of these per protection view.
pub struct ObjectMapper {
    frames: Vec<Frame>,
    mappings: Vec<Mapping>,
    next_id: u64,
}

impl ObjectMapper {
    pub fn new() -> Self {
        Self {
            frames: Vec::new(),
            mappings: Vec::new(),
            next_id: 1,
        }
    }

    /// Map the whole object content generation at `va` (must be page aligned).
    pub fn map_object<D: Device>(
        &mut self,
        fs: &mut Fs<'_, D>,
        h: &ObjectHandle,
        va: u64,
    ) -> Result<MappingInfo, MapError> {
        let rec = object::checked_record(fs, h, RIGHT_READ, true)?;
        self.map_range(fs, h, 0, rec.size, va)
    }

    /// Map the bytes `[offset, offset + length)` of an object at `va`.
    /// `offset` and `va` must be page-aligned; `length` may end in a partial
    /// page (its unpresent bytes are not part of the mapping).  Only a
    /// read-only PTE is emitted.
    pub fn map_range<D: Device>(
        &mut self,
        fs: &mut Fs<'_, D>,
        h: &ObjectHandle,
        offset: u64,
        length: u64,
        va: u64,
    ) -> Result<MappingInfo, MapError> {
        if offset % PAGE_BYTES != 0 || va % PAGE_BYTES != 0 {
            return Err(MapError::Unaligned);
        }
        if length == 0 {
            return Err(MapError::EmptyRange);
        }
        let rec = object::checked_record(fs, h, RIGHT_READ, true)?;
        let end = offset.checked_add(length).ok_or(MapError::OutOfRange)?;
        if end > rec.size || va == 0 || va >= USER_VA_END {
            return Err(MapError::OutOfRange);
        }
        let pages = length.div_ceil(PAGE_BYTES);
        if pages > u32::MAX as u64 {
            return Err(MapError::OutOfRange);
        }
        let end_va = va
            .checked_add(pages * PAGE_BYTES)
            .ok_or(MapError::OutOfRange)?;
        if end_va > USER_VA_END {
            return Err(MapError::OutOfRange);
        }
        for m in &self.mappings {
            let m_end = m.info.va + m.info.pages as u64 * PAGE_BYTES;
            if va < m_end && m.info.va < end_va {
                return Err(MapError::AddressOverlap);
            }
        }

        // Validate every page before taking any frame reference.  This makes
        // a failed map leave no frame or mapping behind.
        let first_page = offset / PAGE_BYTES;
        let mut staged: Vec<([u8; BLOCK], u16, [u8; 32])> = Vec::new();
        for i in 0..pages {
            let page = first_page + i;
            let page_off = page * PAGE_BYTES;
            let want = (rec.size - page_off).min(PAGE_BYTES) as usize;
            let mut buf = [0u8; BLOCK];
            let got = object::read(fs, h, page_off, &mut buf[..want])?;
            if got != want {
                return Err(MapError::Object(ObjectError::Corrupt));
            }
            let stored = object::page_digest(fs, h.id, rec.content_generation, page)?;
            if stored != object::page_hash(rec.kind, page, &buf[..want]) {
                return Err(MapError::DigestMismatch);
            }
            staged.push((buf, want as u16, stored));
        }

        let mut frame_ids = Vec::with_capacity(pages as usize);
        let mut valid = Vec::with_capacity(pages as usize);
        for (buf, want, digest) in staged {
            let chosen = if let Some(i) = self
                .frames
                .iter()
                .position(|f| f.in_use && f.digest == digest)
            {
                i
            } else if let Some(i) = self.frames.iter().position(|f| !f.in_use) {
                self.frames[i] = Frame {
                    bytes: buf,
                    digest,
                    refs: 0,
                    in_use: true,
                };
                i
            } else {
                self.frames.push(Frame {
                    bytes: buf,
                    digest,
                    refs: 0,
                    in_use: true,
                });
                self.frames.len() - 1
            };
            let frame = &mut self.frames[chosen];
            if !frame.in_use || frame.digest != digest {
                return Err(MapError::DigestMismatch);
            }
            frame.refs = frame.refs.checked_add(1).ok_or(MapError::OutOfRange)?;
            frame_ids.push(chosen as u32);
            valid.push(want);
        }

        let info = MappingInfo {
            id: self.next_id,
            object_id: h.id,
            va,
            bytes: length,
            pages: pages as u32,
            content_generation: rec.content_generation,
            rights_generation: rec.rights_generation,
        };
        self.next_id += 1;
        self.mappings.push(Mapping {
            info,
            frames: frame_ids,
            valid,
            stale: false,
        });
        Ok(info)
    }

    /// Drop a mapping and one reference on each frame it uses.  Returns the
    /// mapping description.  Repeating the id after unmap is `NotMapped`.
    pub fn unmap(&mut self, id: u64) -> Result<MappingInfo, MapError> {
        let i = self
            .mappings
            .iter()
            .position(|m| m.info.id == id)
            .ok_or(MapError::NotMapped)?;
        let m = self.mappings.remove(i);
        for f in &m.frames {
            let frame = &mut self.frames[*f as usize];
            debug_assert!(frame.refs > 0, "object map frame references underflow");
            frame.refs -= 1;
            if frame.refs == 0 {
                frame.in_use = false;
                frame.bytes = [0u8; BLOCK];
            }
        }
        Ok(m.info)
    }

    /// Re-check every live mapping against the durable object head.  Returns
    /// the number of mappings invalidated by a changed content or rights
    /// generation (or a vanished object).  Their pages stay pinned until
    /// `unmap`; `pte` and `read_*` no longer serve a stale mapping.
    pub fn validate<D: Device>(&mut self, fs: &mut Fs<'_, D>) -> usize {
        let mut stale_now = 0;
        for m in &mut self.mappings {
            if m.stale {
                continue;
            }
            let now = object::record(fs, m.info.object_id);
            let live = matches!(now, Ok(Some(rec))
                if rec.content_generation == m.info.content_generation
                    && rec.rights_generation == m.info.rights_generation);
            if !live {
                m.stale = true;
                stale_now += 1;
            }
        }
        stale_now
    }

    pub fn mapping(&self, id: u64) -> Option<MappingInfo> {
        self.mappings
            .iter()
            .find(|m| m.info.id == id)
            .map(|m| m.info)
    }

    pub fn is_stale(&self, id: u64) -> Option<bool> {
        self.mappings
            .iter()
            .find(|m| m.info.id == id)
            .map(|m| m.stale)
    }

    /// Look up the PTE for a VA.  A stale mapping has no present PTE.
    pub fn pte(&self, va: u64) -> Option<Pte> {
        let m = self.mapping_at(va)?;
        if m.stale {
            return None;
        }
        let page = ((va - m.info.va) / PAGE_BYTES) as usize;
        Some(Pte {
            frame: m.frames[page],
            present: true,
            user: true,
            writable: false,
            nxe: true,
            valid_bytes: m.valid[page],
        })
    }

    /// Read bytes at absolute VA from an active mapping.  Returns the number
    /// of bytes copied: never past the end of that mapping.
    pub fn read_va(&self, va: u64, out: &mut [u8]) -> Result<usize, MapError> {
        let (m, base_off) = self.mapping_at_with_offset(va).ok_or(MapError::NotMapped)?;
        self.read_mapping(m, base_off, out)
    }

    /// Read `offset` bytes into a mapping by mapping id.
    pub fn read_map(&self, id: u64, offset: u64, out: &mut [u8]) -> Result<usize, MapError> {
        let m = self
            .mappings
            .iter()
            .find(|m| m.info.id == id)
            .ok_or(MapError::NotMapped)?;
        self.read_mapping(m, offset, out)
    }

    fn read_mapping(&self, m: &Mapping, offset: u64, out: &mut [u8]) -> Result<usize, MapError> {
        if m.stale {
            return Err(MapError::Stale);
        }
        if offset >= m.info.bytes {
            return Ok(0);
        }
        let want = out.len().min((m.info.bytes - offset) as usize);
        let mut done = 0usize;
        while done < want {
            let logical = offset + done as u64;
            let page = (logical / PAGE_BYTES) as usize;
            let inside = (logical % PAGE_BYTES) as usize;
            let take = (BLOCK - inside).min(want - done);
            let frame = &self.frames[m.frames[page] as usize];
            out[done..done + take].copy_from_slice(&frame.bytes[inside..inside + take]);
            done += take;
        }
        Ok(done)
    }

    /// Attempt a write at a VA.  Every mapping is read-only, so an address
    /// inside one is a fault (the PTE has no write bit); unmapped is
    /// `NotMapped`, and a stale mapping is `Stale`.
    pub fn write_va(&self, va: u64, data: &[u8]) -> Result<(), MapError> {
        let m = self.mapping_at(va).ok_or(MapError::NotMapped)?;
        if m.stale {
            return Err(MapError::Stale);
        }
        if data.is_empty() {
            return Ok(());
        }
        Err(MapError::ReadOnlyFault)
    }

    pub fn frames_in_use(&self) -> usize {
        self.frames.iter().filter(|f| f.in_use).count()
    }

    pub fn frame_refs(&self, frame: u32) -> Option<u32> {
        self.frames
            .get(frame as usize)
            .filter(|f| f.in_use)
            .map(|f| f.refs)
    }

    fn mapping_at(&self, va: u64) -> Option<&Mapping> {
        self.mapping_at_with_offset(va).map(|(m, _)| m)
    }

    fn mapping_at_with_offset(&self, va: u64) -> Option<(&Mapping, u64)> {
        let m = self.mappings.iter().find(|m| {
            let end = m.info.va + m.info.pages as u64 * PAGE_BYTES;
            va >= m.info.va && va < end
        })?;
        Some((m, va - m.info.va))
    }
}

impl Default for ObjectMapper {
    fn default() -> Self {
        Self::new()
    }
}
