// SPDX-License-Identifier: GPL-3.0-only
//! Typed persistent object records in the existing SexFS tree.
//!
//! An object is an inode (its stable identity) plus one `K_OBJECT` record at
//! offset 0.  The record carries the `sex-object-model` kind (as a `u16`),
//! a schema version, flags (the sealed bit is enforced here), the content and
//! rights generations, size, page count and a BLAKE3 content root.
//!
//! Page digests are kept beside it as `K_OBJECT_PAGE` records.  Eight 32-byte
//! BLAKE3 digests fit in one record (256 of SexFS's 271-byte record-value
//! budget); the record's key offset is `(content_generation << 32) | chunk`.
//! The root is BLAKE3 over a domain tag, schema, kind, size, page count and
//! the ordered page digests.  Thus equal content of the same kind has equal
//! roots independent of generation, while a changed page changes the root.
//!
//! Handles are the capability objects `ObjectHandle { id, content_generation,
//! rights_generation, rights }`.  Opening one grants only requested rights;
//! a read or write compares BOTH generations with the current record, so a
//! stale write, an old reader, or a rights bump makes the handle `Stale`.
//! Sealing sets the `sex-object-model` `FLAG_SEALED` bit; further writes
//! return `Sealed`, while reads still work.
//!
//! This is deliberately a slice, not POSIX filesystem semantics.  Paths are
//! names only: records are keyed by inode id and survive rename/unlink from
//! a path (a live handle is not closed by unlink, and a kept version is a
//! new inode with its own record).  Existing Files callers do not use these
//! records until they call this module; ordinary files are unchanged.  A
//! legacy file is adopted with [`attach`] (generation 1) rather than seeded
//! from a separate database.

use super::{Device, Error, Fs, Key, Kind, BLOCK};
use super::blake3::Blake3Hasher;

pub const OBJECT_SCHEMA: u16 = 1;
/// Same bit as `sex_object_model::FLAG_SEALED`.
pub const FLAG_SEALED: u32 = 0x02;
/// Same rights bit positions as `sex_pdx::fs::open::READ` / `WRITE`.
pub const RIGHT_READ: u32 = 1 << 8;
pub const RIGHT_WRITE: u32 = 1 << 9;
pub const RIGHTS_ALL: u32 = RIGHT_READ | RIGHT_WRITE;

const K_OBJECT: u8 = 6;
const K_OBJECT_PAGE: u8 = 7;
const RECORD_BYTES: usize = 80;
const DIGEST_BYTES: usize = 32;
const DIGESTS_PER_RECORD: usize = 8;
const DIGEST_RECORD_BYTES: usize = DIGESTS_PER_RECORD * DIGEST_BYTES;

const ROOT_DOMAIN: &[u8] = b"sexos.object.root.v1\0";
const PAGE_DOMAIN: &[u8] = b"sexos.object.page.v1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectError {
    Fs(Error),
    /// The handle's content or rights generation is not the current record's.
    Stale,
    /// The handle does not hold the right the operation needs.
    Denied,
    /// The record is sealed and cannot take a content write.
    Sealed,
    /// The inode exists but has no typed object record (a legacy file).
    NotObject,
    /// The inode already has a typed object record.
    AlreadyObject,
    InvalidRights,
    /// A record or page-digest record has an impossible byte length.
    Corrupt,
    UnsupportedSchema(u16),
    /// Generation or page index no longer fits the key's 32-bit fields.
    OutOfRange,
}

impl From<Error> for ObjectError {
    fn from(e: Error) -> Self {
        Self::Fs(e)
    }
}

pub type ObjectResult<T> = Result<T, ObjectError>;

/// The durable head record.  Its 80-byte encoding carries all fields the
/// canonical 80-byte `SexObjectHeader` needs except the backend-specific
/// owner/first-block fields, which are not stable for a COW file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectRecord {
    pub schema: u16,
    /// `SexObjectKind::as_u16()` (0 RawBlob, 4 QuilDocument, 11 Package, ...).
    pub kind: u16,
    /// `sex-object-model` flags; this slice enforces `FLAG_SEALED`.
    pub flags: u32,
    pub content_generation: u64,
    pub rights_generation: u64,
    pub metadata_generation: u64,
    pub size: u64,
    pub page_count: u64,
    /// BLAKE3 over the domain, schema, kind, size, page count and page digests.
    pub root: [u8; 32],
}

impl ObjectRecord {
    pub fn sealed(&self) -> bool {
        self.flags & FLAG_SEALED != 0
    }

    fn encode(&self) -> [u8; RECORD_BYTES] {
        let mut b = [0u8; RECORD_BYTES];
        b[0..2].copy_from_slice(&self.schema.to_le_bytes());
        b[2..4].copy_from_slice(&self.kind.to_le_bytes());
        b[4..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.content_generation.to_le_bytes());
        b[16..24].copy_from_slice(&self.rights_generation.to_le_bytes());
        b[24..32].copy_from_slice(&self.metadata_generation.to_le_bytes());
        b[32..40].copy_from_slice(&self.size.to_le_bytes());
        b[40..48].copy_from_slice(&self.page_count.to_le_bytes());
        b[48..80].copy_from_slice(&self.root);
        b
    }

    fn decode(v: &[u8]) -> ObjectResult<Self> {
        if v.len() != RECORD_BYTES {
            return Err(ObjectError::Corrupt);
        }
        let u16_at = |i: usize| u16::from_le_bytes([v[i], v[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes(v[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(v[i..i + 8].try_into().unwrap());
        let schema = u16_at(0);
        if schema != OBJECT_SCHEMA {
            return Err(ObjectError::UnsupportedSchema(schema));
        }
        let mut root = [0u8; 32];
        root.copy_from_slice(&v[48..80]);
        Ok(Self {
            schema,
            kind: u16_at(2),
            flags: u32_at(4),
            content_generation: u64_at(8),
            rights_generation: u64_at(16),
            metadata_generation: u64_at(24),
            size: u64_at(32),
            page_count: u64_at(40),
            root,
        })
    }
}

/// A capability-shaped handle.  `rights` uses the high bits of the existing
/// `sex_pdx::fs::open` rights word; only READ and WRITE are meaningful here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectHandle {
    pub id: u64,
    pub content_generation: u64,
    pub rights_generation: u64,
    pub rights: u32,
}

pub struct SavedVersion {
    pub version: ObjectHandle,
    pub shared_blocks: u64,
}

pub(crate) fn page_hash(kind: u16, page: u64, bytes: &[u8]) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(PAGE_DOMAIN);
    h.update(&kind.to_le_bytes());
    h.update(&page.to_le_bytes());
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
    h.finalize().0
}

fn digest_off(generation: u64, chunk: u64) -> ObjectResult<u64> {
    if generation > u32::MAX as u64 || chunk > u32::MAX as u64 {
        return Err(ObjectError::OutOfRange);
    }
    Ok((generation << 32) | chunk)
}

fn record_key(id: u64) -> Key {
    Key {
        id,
        kind: K_OBJECT,
        off: 0,
    }
}

fn read_record<D: Device>(fs: &mut Fs<'_, D>, id: u64) -> ObjectResult<Option<ObjectRecord>> {
    if !fs.get(record_key(id))? {
        return Ok(None);
    }
    if fs.value_len != RECORD_BYTES {
        return Err(ObjectError::Corrupt);
    }
    let mut raw = [0u8; RECORD_BYTES];
    raw.copy_from_slice(&fs.value[..RECORD_BYTES]);
    Ok(Some(ObjectRecord::decode(&raw)?))
}

fn put_record<D: Device>(fs: &mut Fs<'_, D>, id: u64, rec: &ObjectRecord) -> ObjectResult<()> {
    fs.insert(record_key(id), &rec.encode())?;
    Ok(())
}

pub fn record<D: Device>(fs: &mut Fs<'_, D>, id: u64) -> ObjectResult<Option<ObjectRecord>> {
    read_record(fs, id)
}

/// Write digest records for the current bytes of file `id` at generation
/// `generation`, and return (size, pages, root).  The caller owns the old
/// digest records; use `remove_digest_chunks` when replacing a generation.
fn write_page_digests<D: Device>(
    fs: &mut Fs<'_, D>,
    id: u64,
    kind: u16,
    generation: u64,
) -> ObjectResult<(u64, u64, [u8; 32])> {
    let st = fs.stat(id)?;
    if st.kind != Kind::File {
        return Err(ObjectError::Fs(Error::IsDir));
    }
    let pages = st.size.div_ceil(BLOCK as u64);
    if pages > u32::MAX as u64 {
        return Err(ObjectError::OutOfRange);
    }
    let mut root = Blake3Hasher::new();
    root.update(ROOT_DOMAIN);
    root.update(&OBJECT_SCHEMA.to_le_bytes());
    root.update(&kind.to_le_bytes());
    root.update(&st.size.to_le_bytes());
    root.update(&pages.to_le_bytes());
    let mut buf = [0u8; BLOCK];
    let mut chunk = 0u64;
    while chunk * (DIGESTS_PER_RECORD as u64) < pages {
        let first = chunk * (DIGESTS_PER_RECORD as u64);
        let n = (pages - first).min(DIGESTS_PER_RECORD as u64) as usize;
        let mut vals = [0u8; DIGEST_RECORD_BYTES];
        for j in 0..n {
            let page = first + j as u64;
            let off = page * (BLOCK as u64);
            let want = (st.size - off).min(BLOCK as u64) as usize;
            let got = fs.read(id, off, &mut buf[..want])?;
            if got != want {
                return Err(ObjectError::Corrupt);
            }
            let d = page_hash(kind, page, &buf[..want]);
            vals[j * DIGEST_BYTES..(j + 1) * DIGEST_BYTES].copy_from_slice(&d);
            root.update(&d);
        }
        fs.insert(
            Key {
                id,
                kind: K_OBJECT_PAGE,
                off: digest_off(generation, chunk)?,
            },
            &vals[..n * DIGEST_BYTES],
        )?;
        chunk += 1;
    }
    Ok((st.size, pages, root.finalize().0))
}

fn remove_digest_chunks<D: Device>(
    fs: &mut Fs<'_, D>,
    id: u64,
    generation: u64,
    page_count: u64,
) -> ObjectResult<()> {
    let chunks = page_count.div_ceil(DIGESTS_PER_RECORD as u64);
    for chunk in 0..chunks {
        match fs.remove(Key {
            id,
            kind: K_OBJECT_PAGE,
            off: digest_off(generation, chunk)?,
        }) {
            Ok(()) | Err(Error::NotFound) => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

pub(crate) fn checked_record<D: Device>(
    fs: &mut Fs<'_, D>,
    h: &ObjectHandle,
    need: u32,
    allow_sealed: bool,
) -> ObjectResult<ObjectRecord> {
    if h.rights == 0 || h.rights & !RIGHTS_ALL != 0 {
        return Err(ObjectError::InvalidRights);
    }
    if h.rights & need != need {
        return Err(ObjectError::Denied);
    }
    let rec = read_record(fs, h.id)?.ok_or(ObjectError::NotObject)?;
    if rec.content_generation != h.content_generation
        || rec.rights_generation != h.rights_generation
    {
        return Err(ObjectError::Stale);
    }
    if !allow_sealed && rec.sealed() {
        return Err(ObjectError::Sealed);
    }
    Ok(rec)
}

/// Turn an existing regular file into a typed object at generation 1.  Fails
/// if it already has a record, so callers cannot silently reset a generation.
pub fn attach<D: Device>(fs: &mut Fs<'_, D>, id: u64, kind: u16) -> ObjectResult<ObjectHandle> {
    let st = fs.stat(id)?;
    if st.kind != Kind::File {
        return Err(ObjectError::Fs(Error::IsDir));
    }
    if read_record(fs, id)?.is_some() {
        return Err(ObjectError::AlreadyObject);
    }
    let (size, pages, root) = write_page_digests(fs, id, kind, 1)?;
    let rec = ObjectRecord {
        schema: OBJECT_SCHEMA,
        kind,
        flags: 0,
        content_generation: 1,
        rights_generation: 1,
        metadata_generation: 1,
        size,
        page_count: pages,
        root,
    };
    put_record(fs, id, &rec)?;
    Ok(ObjectHandle {
        id,
        content_generation: 1,
        rights_generation: 1,
        rights: RIGHTS_ALL,
    })
}

/// Create a new empty file and its typed object record (generation 1).
pub fn create<D: Device>(
    fs: &mut Fs<'_, D>,
    path: &[u8],
    kind: u16,
    now: u64,
) -> ObjectResult<ObjectHandle> {
    let id = fs.create(path, now)?;
    attach(fs, id, kind)
}

/// Open a typed object by inode id, narrowing to the requested rights.
pub fn open<D: Device>(fs: &mut Fs<'_, D>, id: u64, rights: u32) -> ObjectResult<ObjectHandle> {
    if rights == 0 || rights & !RIGHTS_ALL != 0 {
        return Err(ObjectError::InvalidRights);
    }
    let rec = read_record(fs, id)?.ok_or(ObjectError::NotObject)?;
    Ok(ObjectHandle {
        id,
        content_generation: rec.content_generation,
        rights_generation: rec.rights_generation,
        rights,
    })
}

/// Resolve a path name to its inode, then open the typed record there.  The
/// path is only a name index; renaming the inode does not change its handle.
pub fn open_path<D: Device>(
    fs: &mut Fs<'_, D>,
    path: &[u8],
    rights: u32,
) -> ObjectResult<ObjectHandle> {
    let st = fs.open(path)?;
    open(fs, st.id, rights)
}

pub fn read<D: Device>(
    fs: &mut Fs<'_, D>,
    h: &ObjectHandle,
    offset: u64,
    out: &mut [u8],
) -> ObjectResult<usize> {
    checked_record(fs, h, RIGHT_READ, true)?;
    Ok(fs.read(h.id, offset, out)?)
}

/// Write through a handle; the write bumps the content generation and moves
/// the caller's handle to it.  Any other copy of the old handle is Stale.
pub fn write<D: Device>(
    fs: &mut Fs<'_, D>,
    h: &mut ObjectHandle,
    offset: u64,
    data: &[u8],
    now: u64,
) -> ObjectResult<usize> {
    let old = checked_record(fs, h, RIGHT_WRITE, false)?;
    let n = fs.write(h.id, offset, data, now)?;
    if !data.is_empty() && n == 0 {
        return Err(ObjectError::Fs(Error::NoSpace));
    }
    let (size, pages, root) = write_page_digests(
        fs,
        h.id,
        old.kind,
        old.content_generation
            .checked_add(1)
            .ok_or(ObjectError::Corrupt)?,
    )?;
    let new = ObjectRecord {
        schema: old.schema,
        kind: old.kind,
        flags: old.flags,
        content_generation: old
            .content_generation
            .checked_add(1)
            .ok_or(ObjectError::Corrupt)?,
        rights_generation: old.rights_generation,
        metadata_generation: old.metadata_generation.saturating_add(1),
        size,
        page_count: pages,
        root,
    };
    put_record(fs, h.id, &new)?;
    remove_digest_chunks(fs, h.id, old.content_generation, old.page_count)?;
    h.content_generation = new.content_generation;
    Ok(n)
}

/// Permanently deny content writes.  Reads continue; metadata-generation
/// advances so the seal is visible.  Content/rights generations do not change.
pub fn seal<D: Device>(fs: &mut Fs<'_, D>, h: &ObjectHandle) -> ObjectResult<()> {
    let old = checked_record(fs, h, RIGHT_WRITE, true)?;
    if old.flags & FLAG_SEALED != 0 {
        return Ok(());
    }
    let mut new = old;
    new.flags |= FLAG_SEALED;
    new.metadata_generation = old.metadata_generation.saturating_add(1);
    put_record(fs, h.id, &new)
}

/// Revoke every handle carrying the old rights generation.  The caller's
/// handle is advanced to the new epoch; all its copies stay stale.
pub fn bump_rights<D: Device>(fs: &mut Fs<'_, D>, h: &mut ObjectHandle) -> ObjectResult<()> {
    let old = checked_record(fs, h, RIGHT_WRITE, true)?;
    let mut new = old;
    new.rights_generation = old
        .rights_generation
        .checked_add(1)
        .ok_or(ObjectError::Corrupt)?;
    new.metadata_generation = old.metadata_generation.saturating_add(1);
    put_record(fs, h.id, &new)?;
    h.rights_generation = new.rights_generation;
    Ok(())
}

/// Return a page's stored BLAKE3 digest for a given (current) generation.
pub fn page_digest<D: Device>(
    fs: &mut Fs<'_, D>,
    id: u64,
    content_generation: u64,
    index: u64,
) -> ObjectResult<[u8; 32]> {
    let rec = read_record(fs, id)?.ok_or(ObjectError::NotObject)?;
    if rec.content_generation != content_generation {
        return Err(ObjectError::Stale);
    }
    if index >= rec.page_count {
        return Err(ObjectError::OutOfRange);
    }
    let chunk = index / (DIGESTS_PER_RECORD as u64);
    let slot = (index % (DIGESTS_PER_RECORD as u64)) as usize;
    let key = Key {
        id,
        kind: K_OBJECT_PAGE,
        off: digest_off(content_generation, chunk)?,
    };
    if !fs.get(key)? {
        return Err(ObjectError::Corrupt);
    }
    let val = &fs.value[..fs.value_len];
    let n = (rec.page_count - chunk * (DIGESTS_PER_RECORD as u64)).min(DIGESTS_PER_RECORD as u64)
        as usize;
    if val.len() != n * DIGEST_BYTES || slot >= n {
        return Err(ObjectError::Corrupt);
    }
    let mut d = [0u8; 32];
    d.copy_from_slice(&val[slot * DIGEST_BYTES..(slot + 1) * DIGEST_BYTES]);
    Ok(d)
}

/// Save the current bytes as a sealed version at `version_path`, replace the
/// original object's bytes with `replacement`, share unchanged blocks with
/// the version, and bump content generation.  This uses the same COW block
/// sharing primitive as `versions::save`; it keeps the original inode id
/// because a typed object's identity is its inode/generation pair.
pub fn save_version<D: Device>(
    fs: &mut Fs<'_, D>,
    h: &mut ObjectHandle,
    version_path: &[u8],
    replacement: &[u8],
    now: u64,
) -> ObjectResult<SavedVersion> {
    let old = checked_record(fs, h, RIGHT_WRITE, false)?;
    let vid = fs.create(version_path, now)?;
    // Copy the old snapshot to the new inode; share_unchanged below turns the
    // equal blocks back into shared references on the live inode.
    let mut buf = [0u8; BLOCK];
    let mut copied = 0u64;
    while copied < old.size {
        let want = (old.size - copied).min(BLOCK as u64) as usize;
        let got = fs.read(h.id, copied, &mut buf[..want])?;
        if got != want {
            return Err(ObjectError::Corrupt);
        }
        let n = fs.write(vid, copied, &buf[..got], now)?;
        if n != got {
            return Err(ObjectError::Fs(Error::NoSpace));
        }
        copied += got as u64;
    }
    let (vsize, vpages, vroot) = write_page_digests(fs, vid, old.kind, old.content_generation)?;
    let vrec = ObjectRecord {
        schema: OBJECT_SCHEMA,
        kind: old.kind,
        flags: old.flags | FLAG_SEALED,
        content_generation: old.content_generation,
        rights_generation: old.rights_generation,
        metadata_generation: old.metadata_generation,
        size: vsize,
        page_count: vpages,
        root: vroot,
    };
    put_record(fs, vid, &vrec)?;

    let want_new = replacement.len() as u64;
    let n = fs.write(h.id, 0, replacement, now)?;
    if n != replacement.len() {
        return Err(ObjectError::Fs(Error::NoSpace));
    }
    let st = fs.stat(h.id)?;
    if st.size != want_new {
        fs.truncate(h.id, want_new, now)?;
    }
    let newgen = old
        .content_generation
        .checked_add(1)
        .ok_or(ObjectError::Corrupt)?;
    let (size, pages, root) = write_page_digests(fs, h.id, old.kind, newgen)?;
    let mut cmp = [0u8; 2 * BLOCK];
    let shared_blocks = fs.share_unchanged(h.id, vid, &mut cmp)?;
    let new = ObjectRecord {
        schema: old.schema,
        kind: old.kind,
        flags: old.flags,
        content_generation: newgen,
        rights_generation: old.rights_generation,
        metadata_generation: old.metadata_generation.saturating_add(1),
        size,
        page_count: pages,
        root,
    };
    put_record(fs, h.id, &new)?;
    remove_digest_chunks(fs, h.id, old.content_generation, old.page_count)?;
    h.content_generation = newgen;
    Ok(SavedVersion {
        version: ObjectHandle {
            id: vid,
            content_generation: old.content_generation,
            rights_generation: old.rights_generation,
            rights: RIGHT_READ,
        },
        shared_blocks,
    })
}

/// Called when an inode is removed: drop its head record and page-digest
/// records before the inode record itself goes.  No-op for ordinary files.
pub(crate) fn remove_records<D: Device>(fs: &mut Fs<'_, D>, id: u64) -> super::Result<()> {
    let rec = match read_record(fs, id) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(ObjectError::Fs(e)) => return Err(e),
        Err(_) => return Err(Error::Corrupt),
    };
    let chunks = rec.page_count.div_ceil(DIGESTS_PER_RECORD as u64);
    for chunk in 0..chunks {
        let off = digest_off(rec.content_generation, chunk).map_err(|_| Error::Corrupt)?;
        match fs.remove(Key {
            id,
            kind: K_OBJECT_PAGE,
            off,
        }) {
            Ok(()) | Err(Error::NotFound) => {}
            Err(e) => return Err(e),
        }
    }
    match fs.remove(record_key(id)) {
        Ok(()) | Err(Error::NotFound) => Ok(()),
        Err(e) => Err(e),
    }
}
