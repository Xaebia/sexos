// SPDX-License-Identifier: GPL-3.0-only
// Host model for Moonshot #8 — one persistent typed object universe. NOT kernel code.
//
// It models the smallest thing that could make SexFS's blocks, Files' object headers and
// the sex-pkg content-addressed index one story:
//
//   * pages are immutable, addressed by SHA-256 (a stand-in for the repo's BLAKE3 index);
//   * an object version is a typed ordered set of page digests (a small Merkle manifest);
//   * a stable object id has generations; every write is copy-on-write to a new
//     generation, and old generations stay readable to handles that pinned them;
//   * a handle is a capability: (object id, generation, READ/WRITE, rights generation);
//   * a path is only an index entry — rename/unlink/link never change the handle's object;
//   * a mapping records page references for a snapshot, costs page-table metadata only,
//     and is invalidated with its rights generation;
//   * a trivial on-disk layout (pages/<sha256>, index) survives reload and refuses a
//     tampered page instead of returning it.
//
// What this does NOT prove is listed in RESULT.md. There is no hardware page table, no
// concurrency, no durability on power loss, and no x17 run. The existing
// sex-object-model types are linked in (the gate compiles that crate to an rlib first)
// so the model's generation/ref view is the real ABI-shaped SexObjectHeader/SexObjectRef.
//
// Run: bash scripts/object_universe_host_gate.sh

use sex_object_model::{SexObjectHeader, SexObjectKind, SexObjectRef, FLAG_SEALED};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const PAGE: usize = 4096;
pub const DIGEST_BYTES: usize = 32;
/// x86-64 PTE: 8 bytes; 512 PTEs fill one 4 KiB leaf table (2 MiB window).
pub const PTE_BYTES: usize = 8;
pub const PTES_PER_LEAF: usize = 512;
pub const LEAF_TABLE_BYTES: usize = 4096;
/// Rights bit positions mirror `crates/sex-pdx/src/fs.rs` (`open::READ`/`open::WRITE`).
pub const RIGHT_READ: u64 = 1 << 8;
pub const RIGHT_WRITE: u64 = 1 << 9;
pub const RIGHTS: u64 = RIGHT_READ | RIGHT_WRITE;

pub type ObjId = u64;
pub type HandleId = u64;
pub type MapId = u64;

const FORMAT_TAG: &str = "SEXOS-OBJUNIVERSE-V1";

// ---------------------------------------------------------------------------
// A small, dependency-free SHA-256 (only to give the model real content addresses)
// ---------------------------------------------------------------------------

mod sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub struct Sha256 {
        h: [u32; 8],
        buf: [u8; 64],
        len: u64,
        fill: usize,
    }

    impl Sha256 {
        pub fn new() -> Self {
            Self {
                h: [
                    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                    0x1f83d9ab, 0x5be0cd19,
                ],
                buf: [0; 64],
                len: 0,
                fill: 0,
            }
        }

        fn compress(&mut self, block: &[u8; 64]) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            self.h[0] = self.h[0].wrapping_add(a);
            self.h[1] = self.h[1].wrapping_add(b);
            self.h[2] = self.h[2].wrapping_add(c);
            self.h[3] = self.h[3].wrapping_add(d);
            self.h[4] = self.h[4].wrapping_add(e);
            self.h[5] = self.h[5].wrapping_add(f);
            self.h[6] = self.h[6].wrapping_add(g);
            self.h[7] = self.h[7].wrapping_add(h);
        }

        pub fn update(&mut self, mut data: &[u8]) {
            self.len = self.len.saturating_add(data.len() as u64);
            if self.fill > 0 {
                let take = (64 - self.fill).min(data.len());
                self.buf[self.fill..self.fill + take].copy_from_slice(&data[..take]);
                self.fill += take;
                data = &data[take..];
                if self.fill == 64 {
                    let block = self.buf;
                    self.compress(&block);
                    self.fill = 0;
                }
            }
            while data.len() >= 64 {
                let mut block = [0u8; 64];
                block.copy_from_slice(&data[..64]);
                self.compress(&block);
                data = &data[64..];
            }
            if !data.is_empty() {
                self.buf[..data.len()].copy_from_slice(data);
                self.fill = data.len();
            }
        }

        pub fn finish(mut self) -> [u8; 32] {
            let bits = self.len.saturating_mul(8);
            self.buf[self.fill] = 0x80;
            self.fill += 1;
            if self.fill > 56 {
                for b in &mut self.buf[self.fill..] {
                    *b = 0;
                }
                let block = self.buf;
                self.compress(&block);
                self.buf = [0; 64];
                self.fill = 0;
            } else {
                for b in &mut self.buf[self.fill..56] {
                    *b = 0;
                }
            }
            self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
            let block = self.buf;
            self.compress(&block);
            let mut out = [0u8; 32];
            for (i, word) in self.h.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
            }
            out
        }
    }
}

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = sha256::Sha256::new();
    h.update(data);
    h.finish()
}

fn hex_of(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use fmt::Write as _;
        write!(&mut s, "{:02x}", b).unwrap();
    }
    s
}

fn bytes_of_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let raw = s.as_bytes();
    for i in (0..raw.len()).step_by(2) {
        let hi = (raw[i] as char).to_digit(16)?;
        let lo = (raw[i + 1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Content addresses
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest(pub [u8; 32]);

impl Digest {
    pub fn to_hex(self) -> String {
        hex_of(&self.0)
    }
    pub fn from_hex(s: &str) -> Option<Self> {
        let bytes = bytes_of_hex(s)?;
        if bytes.len() != DIGEST_BYTES {
            return None;
        }
        let mut d = [0u8; DIGEST_BYTES];
        d.copy_from_slice(&bytes);
        Some(Digest(d))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", &self.to_hex()[..16])
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// One immutable page. SHA-256(domain || bytes). 4 KiB is the kernel's page and sexfs's
/// block; the production design can keep the same page unit or BLAKE3's 1 KiB chunks.
pub fn page_digest(bytes: &[u8]) -> Digest {
    let mut h = sha256::Sha256::new();
    h.update(b"sexos.object.page.v1\0");
    h.update(bytes);
    Digest(h.finish())
}

/// A typed object version's root: SHA-256 over (domain, kind u16, page count, page
/// digests). Kind is in the address, so the same bytes as two types are two roots while
/// the page store below still shares the data pages. This is a model-specific Merkle
/// root, NOT byte-compatible with raw BLAKE3 of the concatenated content.
pub fn root_digest(kind: SexObjectKind, pages: &[Digest]) -> Digest {
    let mut h = sha256::Sha256::new();
    h.update(b"sexos.object.root.v1\0");
    h.update(&kind.as_u16().to_le_bytes());
    h.update(&(pages.len() as u64).to_le_bytes());
    for p in pages {
        h.update(&p.0);
    }
    Digest(h.finish())
}

// ---------------------------------------------------------------------------
// Model state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectRecord {
    pub kind: SexObjectKind,
    pub pages: Vec<Digest>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub kind: SexObjectKind,
    pub generation: u64,
    pub root: Digest,
    pub rights_generation: u64,
    pub sealed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    pub object_id: ObjId,
    pub generation: u64,
    pub rights: u64,
    pub rights_generation: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub va_base: u64,
    pub object_id: ObjId,
    pub generation: u64,
    pub rights_generation: u64,
    pub root: Digest,
    pub pages: Vec<Digest>,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub objects: usize,
    pub versions: usize,
    pub paths: usize,
    pub handles: usize,
    pub mappings: usize,
    pub manifests: usize,
    pub pages: usize,
    pub page_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOutcome {
    pub generation: u64,
    pub digest: Digest,
    pub copied_pages: usize,
    pub shared_pages: usize,
    pub bytes_copied: usize,
    pub unchanged: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingCost {
    pub page_count: usize,
    pub pte_bytes: usize,
    pub leaf_tables: usize,
    pub leaf_table_bytes: usize,
    pub total_bytes: usize,
}

pub fn mapping_cost_for_pages(page_count: usize) -> MappingCost {
    let pte_bytes = page_count * PTE_BYTES;
    let leaf_tables = page_count.div_ceil(PTES_PER_LEAF);
    let leaf_table_bytes = leaf_tables * LEAF_TABLE_BYTES;
    MappingCost {
        page_count,
        pte_bytes,
        leaf_tables,
        leaf_table_bytes,
        total_bytes: pte_bytes + leaf_table_bytes,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    pub versions_removed: usize,
    pub objects_removed: usize,
    pub manifests_removed: usize,
    pub pages_removed: usize,
    pub bytes_freed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NotFound,
    Exists,
    Denied,
    Stale,
    Sealed,
    OutOfRange,
    Invalid,
    Corrupt(String),
    Io(String),
}

fn io_err(e: std::io::Error) -> Error {
    Error::Io(e.to_string())
}

fn valid_path(path: &str) -> bool {
    path.starts_with('/')
        && path.len() > 1
        && !path.ends_with('/')
        && !path.contains("//")
        && !path.bytes().any(|b| b == 0)
}

pub struct Universe {
    pub next_object_id: u64,
    pub next_handle_id: u64,
    pub next_map_id: u64,
    /// Content-addressed immutable page store: the dedup unit and the bytes.
    pub pages: BTreeMap<Digest, Arc<[u8]>>,
    /// Typed manifests: root digest -> kind + ordered page digests.
    pub manifests: BTreeMap<Digest, ObjectRecord>,
    /// Stable object identity -> its mutable head (a generation + typed root).
    pub heads: BTreeMap<ObjId, Head>,
    /// Every retained (object id, generation) -> root. Unpinned old generations are GC'd.
    pub versions: BTreeMap<(ObjId, u64), Digest>,
    /// The file namespace is an index only: path -> object id.
    pub paths: BTreeMap<String, ObjId>,
    pub handles: BTreeMap<HandleId, Handle>,
    pub mappings: BTreeMap<MapId, Mapping>,
}

impl Default for Universe {
    fn default() -> Self {
        Self::new()
    }
}

impl Universe {
    pub fn new() -> Self {
        Self {
            next_object_id: 1,
            next_handle_id: 1,
            next_map_id: 1,
            pages: BTreeMap::new(),
            manifests: BTreeMap::new(),
            heads: BTreeMap::new(),
            versions: BTreeMap::new(),
            paths: BTreeMap::new(),
            handles: BTreeMap::new(),
            mappings: BTreeMap::new(),
        }
    }

    fn intern_page(&mut self, digest: Digest, bytes: &[u8]) {
        self.pages
            .entry(digest)
            .or_insert_with(|| Arc::from(bytes.to_vec().into_boxed_slice()));
    }

    fn page_digests(&mut self, bytes: &[u8]) -> Vec<Digest> {
        let mut out = Vec::with_capacity(bytes.len().div_ceil(PAGE));
        for chunk in bytes.chunks(PAGE) {
            let d = page_digest(chunk);
            self.intern_page(d, chunk);
            out.push(d);
        }
        out
    }

    fn object_size(&self, root: &Digest) -> Result<usize, Error> {
        let rec = self
            .manifests
            .get(root)
            .ok_or_else(|| Error::Corrupt("manifest missing".into()))?;
        let mut n = 0usize;
        for pd in &rec.pages {
            n += self
                .pages
                .get(pd)
                .ok_or_else(|| Error::Corrupt("page missing".into()))?
                .len();
        }
        Ok(n)
    }

    /// Make one typed immutable generation reachable at a path. A path is required to
    /// create an object in this small model; `link` makes more paths to the same object.
    pub fn create_path(
        &mut self,
        path: &str,
        kind: SexObjectKind,
        bytes: &[u8],
    ) -> Result<ObjId, Error> {
        if !valid_path(path) {
            return Err(Error::Invalid);
        }
        if self.paths.contains_key(path) {
            return Err(Error::Exists);
        }
        let pages = self.page_digests(bytes);
        let root = root_digest(kind, &pages);
        self.manifests
            .entry(root)
            .or_insert_with(|| ObjectRecord { kind, pages });
        let id = self.next_object_id;
        self.next_object_id += 1;
        self.heads.insert(
            id,
            Head {
                kind,
                generation: 1,
                root,
                rights_generation: 1,
                sealed: false,
            },
        );
        self.versions.insert((id, 1), root);
        self.paths.insert(path.to_string(), id);
        Ok(id)
    }

    /// A path names an index entry; the returned handle holds (object id, generation).
    pub fn open(&mut self, path: &str, rights: u64) -> Result<HandleId, Error> {
        if rights == 0 || rights & !RIGHTS != 0 {
            return Err(Error::Invalid);
        }
        let id = *self.paths.get(path).ok_or(Error::NotFound)?;
        let head = *self.heads.get(&id).ok_or(Error::NotFound)?;
        Ok(self.make_handle(id, head.generation, rights, head.rights_generation))
    }

    pub fn open_generation(
        &mut self,
        id: ObjId,
        generation: u64,
        rights: u64,
    ) -> Result<HandleId, Error> {
        if rights == 0 || rights & !RIGHTS != 0 {
            return Err(Error::Invalid);
        }
        let head = *self.heads.get(&id).ok_or(Error::NotFound)?;
        if !self.versions.contains_key(&(id, generation)) {
            return Err(Error::NotFound);
        }
        Ok(self.make_handle(id, generation, rights, head.rights_generation))
    }

    fn make_handle(
        &mut self,
        id: ObjId,
        generation: u64,
        rights: u64,
        rights_generation: u64,
    ) -> HandleId {
        let hid = self.next_handle_id;
        self.next_handle_id += 1;
        self.handles.insert(
            hid,
            Handle {
                object_id: id,
                generation,
                rights,
                rights_generation,
            },
        );
        hid
    }

    pub fn close(&mut self, handle: HandleId) -> Result<(), Error> {
        self.handles
            .remove(&handle)
            .map(|_| ())
            .ok_or(Error::NotFound)
    }

    fn live_handle(&self, handle: HandleId) -> Result<(Handle, Head), Error> {
        let h = *self.handles.get(&handle).ok_or(Error::NotFound)?;
        let head = *self.heads.get(&h.object_id).ok_or(Error::NotFound)?;
        if h.rights_generation != head.rights_generation {
            return Err(Error::Stale);
        }
        Ok((h, head))
    }

    fn version_root(&self, h: &Handle) -> Result<Digest, Error> {
        self.versions
            .get(&(h.object_id, h.generation))
            .copied()
            .ok_or(Error::Stale)
    }

    pub fn read_page(&self, handle: HandleId, index: usize) -> Result<&[u8], Error> {
        let (h, _) = self.live_handle(handle)?;
        if h.rights & RIGHT_READ == 0 {
            return Err(Error::Denied);
        }
        let root = self.version_root(&h)?;
        let rec = self
            .manifests
            .get(&root)
            .ok_or_else(|| Error::Corrupt("manifest missing".into()))?;
        let pd = rec.pages.get(index).ok_or(Error::OutOfRange)?;
        self.pages
            .get(pd)
            .map(|p| &p[..])
            .ok_or_else(|| Error::Corrupt("page missing".into()))
    }

    pub fn read_all(&self, handle: HandleId) -> Result<Vec<u8>, Error> {
        let (h, _) = self.live_handle(handle)?;
        if h.rights & RIGHT_READ == 0 {
            return Err(Error::Denied);
        }
        let root = self.version_root(&h)?;
        let rec = self
            .manifests
            .get(&root)
            .ok_or_else(|| Error::Corrupt("manifest missing".into()))?;
        let mut out = Vec::with_capacity(self.object_size(&root)?);
        for pd in &rec.pages {
            out.extend_from_slice(
                self.pages
                    .get(pd)
                    .ok_or_else(|| Error::Corrupt("page missing".into()))?,
            );
        }
        Ok(out)
    }

    /// Replace one 4 KiB page through a writable handle. Only the previous generation's
    /// page list changes; every unchanged page digest is reused. On success this handle
    /// advances to the new generation (like a write(2) cursor); other handles remain at
    /// their old generation and therefore see their snapshot. A writer whose generation
    /// is no longer the head is refused with Stale.
    pub fn write_page(
        &mut self,
        handle: HandleId,
        index: usize,
        data: &[u8],
    ) -> Result<WriteOutcome, Error> {
        if data.len() != PAGE {
            return Err(Error::Invalid);
        }
        let (h, head) = self.live_handle(handle)?;
        if h.rights & RIGHT_WRITE == 0 {
            return Err(Error::Denied);
        }
        if head.sealed {
            return Err(Error::Sealed);
        }
        if h.generation != head.generation {
            return Err(Error::Stale);
        }
        let rec = self
            .manifests
            .get(&head.root)
            .ok_or_else(|| Error::Corrupt("head manifest missing".into()))?
            .clone();
        if index >= rec.pages.len() {
            return Err(Error::OutOfRange);
        }
        let new_pd = page_digest(data);
        if new_pd == rec.pages[index] {
            return Ok(WriteOutcome {
                generation: head.generation,
                digest: head.root,
                copied_pages: 0,
                shared_pages: rec.pages.len(),
                bytes_copied: 0,
                unchanged: true,
            });
        }
        self.intern_page(new_pd, data);
        let mut new_pages = rec.pages.clone();
        new_pages[index] = new_pd;
        let new_root = root_digest(rec.kind, &new_pages);
        self.manifests.insert(
            new_root,
            ObjectRecord {
                kind: rec.kind,
                pages: new_pages,
            },
        );
        let new_gen = head.generation + 1;
        self.versions.insert((h.object_id, new_gen), new_root);
        let head_mut = self.heads.get_mut(&h.object_id).ok_or(Error::NotFound)?;
        head_mut.generation = new_gen;
        head_mut.root = new_root;
        let handle_mut = self.handles.get_mut(&handle).ok_or(Error::NotFound)?;
        handle_mut.generation = new_gen;
        Ok(WriteOutcome {
            generation: new_gen,
            digest: new_root,
            copied_pages: 1,
            shared_pages: rec.pages.len() - 1,
            bytes_copied: PAGE,
            unchanged: false,
        })
    }

    /// Generate a new rights epoch for the object. All handles and mappings holding the
    /// previous epoch are stale at their next use (READ, WRITE, mapping read, or open).
    pub fn bump_rights(&mut self, id: ObjId) -> Result<u64, Error> {
        let h = self.heads.get_mut(&id).ok_or(Error::NotFound)?;
        h.rights_generation = h.rights_generation.wrapping_add(1).max(1);
        Ok(h.rights_generation)
    }

    pub fn seal(&mut self, id: ObjId) -> Result<(), Error> {
        let h = self.heads.get_mut(&id).ok_or(Error::NotFound)?;
        h.sealed = true;
        Ok(())
    }

    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), Error> {
        if !valid_path(to) {
            return Err(Error::Invalid);
        }
        let id = *self.paths.get(from).ok_or(Error::NotFound)?;
        if self.paths.contains_key(to) {
            return Err(Error::Exists);
        }
        self.paths.remove(from);
        self.paths.insert(to.to_string(), id);
        Ok(())
    }

    /// Another index entry for the same stable object. Linking does not copy any byte.
    pub fn link(&mut self, existing: &str, new_path: &str) -> Result<(), Error> {
        if !valid_path(new_path) {
            return Err(Error::Invalid);
        }
        let id = *self.paths.get(existing).ok_or(Error::NotFound)?;
        if self.paths.contains_key(new_path) {
            return Err(Error::Exists);
        }
        self.paths.insert(new_path.to_string(), id);
        Ok(())
    }

    /// Remove one index entry. The object is untouched: live handles still read it,
    /// and GC can reclaim the object once no path/handle/mapping names it.
    pub fn unlink(&mut self, path: &str) -> Result<ObjId, Error> {
        self.paths.remove(path).ok_or(Error::NotFound)
    }

    /// The existing `sex_object_model::SexObjectHeader` view of a head. Legacy
    /// `first_block`, `owner_pd` and `checksum` have no model meaning and stay zero;
    /// `content_generation`/`metadata_generation` are the head generation.
    pub fn header(&self, id: ObjId) -> Result<SexObjectHeader, Error> {
        let h = *self.heads.get(&id).ok_or(Error::NotFound)?;
        let size = self.object_size(&h.root)? as u64;
        Ok(SexObjectHeader {
            object_id: id,
            content_generation: h.generation,
            rights_generation: h.rights_generation,
            metadata_generation: h.generation,
            object_size_bytes: size,
            first_block: 0,
            owner_pd: 0,
            kind: h.kind.as_u16() as u32,
            checksum: 0,
            flags: if h.sealed { FLAG_SEALED } else { 0 },
            reserved0: 0,
            reserved1: 0,
        })
    }

    /// Map a read-only snapshot of the handle's generation. The mapping holds page
    /// digest references (not copied payload); the caller reads via mapped_page.
    pub fn map(&mut self, handle: HandleId, va_base: u64) -> Result<MapId, Error> {
        if va_base == 0 || va_base % PAGE as u64 != 0 {
            return Err(Error::Invalid);
        }
        let (h, _) = self.live_handle(handle)?;
        if h.rights & RIGHT_READ == 0 {
            return Err(Error::Denied);
        }
        let root = self.version_root(&h)?;
        let rec = self
            .manifests
            .get(&root)
            .ok_or_else(|| Error::Corrupt("manifest missing".into()))?;
        let pages = rec.pages.clone();
        let len = self.object_size(&root)?;
        let id = self.next_map_id;
        self.next_map_id += 1;
        self.mappings.insert(
            id,
            Mapping {
                va_base,
                object_id: h.object_id,
                generation: h.generation,
                rights_generation: h.rights_generation,
                root,
                pages,
                len,
            },
        );
        Ok(id)
    }

    pub fn unmap(&mut self, map: MapId) -> Result<(), Error> {
        self.mappings
            .remove(&map)
            .map(|_| ())
            .ok_or(Error::NotFound)
    }

    pub fn mapped_page(&self, map: MapId, index: usize) -> Result<&[u8], Error> {
        let m = self.mappings.get(&map).ok_or(Error::NotFound)?;
        let head = self.heads.get(&m.object_id).ok_or(Error::NotFound)?;
        if head.rights_generation != m.rights_generation {
            return Err(Error::Stale);
        }
        let pd = m.pages.get(index).ok_or(Error::OutOfRange)?;
        self.pages
            .get(pd)
            .map(|p| &p[..])
            .ok_or_else(|| Error::Corrupt("page missing".into()))
    }

    pub fn mapping_cost(&self, map: MapId) -> Result<MappingCost, Error> {
        let m = self.mappings.get(&map).ok_or(Error::NotFound)?;
        Ok(mapping_cost_for_pages(m.pages.len()))
    }

    pub fn stats(&self) -> Stats {
        Stats {
            objects: self.heads.len(),
            versions: self.versions.len(),
            paths: self.paths.len(),
            handles: self.handles.len(),
            mappings: self.mappings.len(),
            manifests: self.manifests.len(),
            pages: self.pages.len(),
            page_bytes: self.pages.values().map(|p| p.len()).sum(),
        }
    }

    /// Reference-count-free tracing GC over explicit roots:
    ///   live object ids  = path targets ∪ open handles ∪ mappings
    ///   pinned versions  = head generation of each live object ∪ handle generations
    ///                      ∪ mapping generations
    /// then manifests and pages are reachable only through retained versions.
    /// Orphan objects (no path, no handle, no mapping) lose their head and all versions.
    pub fn gc(&mut self) -> GcReport {
        let mut report = GcReport::default();

        let mut live_ids: BTreeSet<ObjId> = self.paths.values().copied().collect();
        for h in self.handles.values() {
            live_ids.insert(h.object_id);
        }
        for m in self.mappings.values() {
            live_ids.insert(m.object_id);
        }

        let orphans: Vec<ObjId> = self
            .heads
            .keys()
            .copied()
            .filter(|id| !live_ids.contains(id))
            .collect();
        for id in orphans {
            self.heads.remove(&id);
            report.objects_removed += 1;
            let keys: Vec<(ObjId, u64)> = self
                .versions
                .keys()
                .copied()
                .filter(|(oid, _)| *oid == id)
                .collect();
            for k in keys {
                self.versions.remove(&k);
                report.versions_removed += 1;
            }
        }

        let mut pinned: BTreeSet<(ObjId, u64)> = BTreeSet::new();
        for (id, h) in &self.heads {
            pinned.insert((*id, h.generation));
        }
        for h in self.handles.values() {
            pinned.insert((h.object_id, h.generation));
        }
        for m in self.mappings.values() {
            pinned.insert((m.object_id, m.generation));
        }
        let unpinned: Vec<(ObjId, u64)> = self
            .versions
            .keys()
            .copied()
            .filter(|k| !pinned.contains(k))
            .collect();
        for k in unpinned {
            self.versions.remove(&k);
            report.versions_removed += 1;
        }

        let mut live_roots: BTreeSet<Digest> = self.versions.values().copied().collect();
        for m in self.mappings.values() {
            live_roots.insert(m.root);
        }
        let mut live_pages: BTreeSet<Digest> = BTreeSet::new();
        for root in &live_roots {
            if let Some(rec) = self.manifests.get(root) {
                live_pages.extend(rec.pages.iter().copied());
            }
        }
        let dead_manifests: Vec<Digest> = self
            .manifests
            .keys()
            .copied()
            .filter(|r| !live_roots.contains(r))
            .collect();
        for r in dead_manifests {
            self.manifests.remove(&r);
            report.manifests_removed += 1;
        }
        let dead_pages: Vec<Digest> = self
            .pages
            .keys()
            .copied()
            .filter(|p| !live_pages.contains(p))
            .collect();
        for p in dead_pages {
            if let Some(bytes) = self.pages.remove(&p) {
                report.pages_removed += 1;
                report.bytes_freed += bytes.len();
            }
        }
        report
    }

    // -----------------------------------------------------------------------
    // Persistence: pages/<hex digest> is immutable; index is replaced atomically
    // -----------------------------------------------------------------------

    pub fn encode_index(&self) -> String {
        use fmt::Write as _;
        let mut s = String::new();
        s.push_str(FORMAT_TAG);
        s.push('\n');
        writeln!(&mut s, "next-object {}", self.next_object_id).unwrap();
        for (root, rec) in &self.manifests {
            write!(
                &mut s,
                "object {} {} {}",
                root.to_hex(),
                rec.kind.as_u16(),
                rec.pages.len()
            )
            .unwrap();
            for p in &rec.pages {
                write!(&mut s, " {}", p.to_hex()).unwrap();
            }
            s.push('\n');
        }
        for (id, h) in &self.heads {
            writeln!(
                &mut s,
                "head {} {} {} {} {} {}",
                id,
                h.generation,
                h.kind.as_u16(),
                h.root.to_hex(),
                h.rights_generation,
                h.sealed as u8
            )
            .unwrap();
        }
        for ((id, gen), root) in &self.versions {
            writeln!(&mut s, "version {} {} {}", id, gen, root.to_hex()).unwrap();
        }
        for (path, id) in &self.paths {
            writeln!(&mut s, "path {} {}", hex_of(path.as_bytes()), id).unwrap();
        }
        s
    }

    pub fn publish_pages(&self, dir: &Path) -> Result<(), Error> {
        let pages = dir.join("pages");
        std::fs::create_dir_all(&pages).map_err(io_err)?;
        for (digest, bytes) in &self.pages {
            let dest = pages.join(digest.to_hex());
            if dest.exists() {
                continue;
            }
            let tmp = pages.join(format!("{}.tmp-{}", digest.to_hex(), std::process::id()));
            std::fs::write(&tmp, &bytes[..]).map_err(io_err)?;
            std::fs::rename(&tmp, &dest).map_err(io_err)?;
        }
        Ok(())
    }

    /// Publish the index by rename. In this model there is no fsync and no second
    /// superblock; a crash is simulated by not calling this after publish_pages.
    pub fn publish_index(&self, dir: &Path) -> Result<(), Error> {
        std::fs::create_dir_all(dir).map_err(io_err)?;
        let tmp = dir.join("index.tmp");
        std::fs::write(&tmp, self.encode_index().as_bytes()).map_err(io_err)?;
        std::fs::rename(&tmp, dir.join("index")).map_err(io_err)?;
        Ok(())
    }

    pub fn save(&self, dir: &Path) -> Result<(), Error> {
        self.publish_pages(dir)?;
        self.publish_index(dir)
    }

    pub fn load(dir: &Path) -> Result<Universe, Error> {
        let text = std::fs::read_to_string(dir.join("index")).map_err(io_err)?;
        let mut u = Universe::new();
        let mut lines = text.lines();
        if lines.next() != Some(FORMAT_TAG) {
            return Err(Error::Corrupt("bad index tag".into()));
        }
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let p: Vec<&str> = line.split(' ').collect();
            let bad = || Error::Corrupt(format!("bad index line: {line}"));
            match p.first().copied().unwrap_or("") {
                "next-object" => {
                    u.next_object_id = p.get(1).and_then(|s| s.parse().ok()).ok_or_else(bad)?;
                }
                "object" => {
                    if p.len() < 4 {
                        return Err(bad());
                    }
                    let root = Digest::from_hex(p[1]).ok_or_else(bad)?;
                    let kind_num: u16 = p[2].parse().map_err(|_| bad())?;
                    let kind = SexObjectKind::from_u16(kind_num).ok_or_else(bad)?;
                    let n: usize = p[3].parse().map_err(|_| bad())?;
                    if p.len() != 4 + n {
                        return Err(bad());
                    }
                    let mut pages = Vec::with_capacity(n);
                    for s in &p[4..] {
                        pages.push(Digest::from_hex(s).ok_or_else(bad)?);
                    }
                    if root_digest(kind, &pages) != root {
                        return Err(Error::Corrupt(
                            "manifest root does not match its pages".into(),
                        ));
                    }
                    if u.manifests
                        .insert(root, ObjectRecord { kind, pages })
                        .is_some()
                    {
                        return Err(Error::Corrupt("duplicate manifest".into()));
                    }
                }
                "head" => {
                    if p.len() != 7 {
                        return Err(bad());
                    }
                    let id: u64 = p[1].parse().map_err(|_| bad())?;
                    let generation: u64 = p[2].parse().map_err(|_| bad())?;
                    let kind = SexObjectKind::from_u16(p[3].parse().map_err(|_| bad())?)
                        .ok_or_else(bad)?;
                    let root = Digest::from_hex(p[4]).ok_or_else(bad)?;
                    let rights_generation: u64 = p[5].parse().map_err(|_| bad())?;
                    let sealed = match p[6] {
                        "0" => false,
                        "1" => true,
                        _ => return Err(bad()),
                    };
                    if u.heads
                        .insert(
                            id,
                            Head {
                                kind,
                                generation,
                                root,
                                rights_generation,
                                sealed,
                            },
                        )
                        .is_some()
                    {
                        return Err(Error::Corrupt("duplicate head".into()));
                    }
                }
                "version" => {
                    if p.len() != 4 {
                        return Err(bad());
                    }
                    let id: u64 = p[1].parse().map_err(|_| bad())?;
                    let gen: u64 = p[2].parse().map_err(|_| bad())?;
                    let root = Digest::from_hex(p[3]).ok_or_else(bad)?;
                    if u.versions.insert((id, gen), root).is_some() {
                        return Err(Error::Corrupt("duplicate version".into()));
                    }
                }
                "path" => {
                    if p.len() != 3 {
                        return Err(bad());
                    }
                    let raw = bytes_of_hex(p[1]).ok_or_else(bad)?;
                    let path = String::from_utf8(raw).map_err(|_| bad())?;
                    let id: u64 = p[2].parse().map_err(|_| bad())?;
                    if !valid_path(&path) || u.paths.insert(path.clone(), id).is_some() {
                        return Err(Error::Corrupt("bad or duplicate path".into()));
                    }
                }
                _ => return Err(bad()),
            }
        }

        // Verify every referenced page bytes against its digest before admitting it.
        for rec in u.manifests.values() {
            for pd in &rec.pages {
                if u.pages.contains_key(pd) {
                    continue;
                }
                let path = dir.join("pages").join(pd.to_hex());
                let bytes = std::fs::read(&path)
                    .map_err(|_| Error::Corrupt(format!("missing page {}", pd)))?;
                if page_digest(&bytes) != *pd {
                    return Err(Error::Corrupt(format!("page digest mismatch {}", pd)));
                }
                u.pages.insert(*pd, Arc::from(bytes.into_boxed_slice()));
            }
        }
        for (id, h) in &u.heads {
            let Some(rec) = u.manifests.get(&h.root) else {
                return Err(Error::Corrupt("head manifest missing".into()));
            };
            if rec.kind != h.kind {
                return Err(Error::Corrupt("head kind differs from manifest".into()));
            }
            if u.versions.get(&(*id, h.generation)) != Some(&h.root) {
                return Err(Error::Corrupt(
                    "head generation has no matching version".into(),
                ));
            }
        }
        for root in u.versions.values() {
            if !u.manifests.contains_key(root) {
                return Err(Error::Corrupt("version manifest missing".into()));
            }
        }
        for id in u.paths.values() {
            if !u.heads.contains_key(id) {
                return Err(Error::Corrupt("path names a missing object".into()));
            }
        }
        let max_id = u.heads.keys().copied().max().unwrap_or(0);
        if u.next_object_id <= max_id {
            return Err(Error::Corrupt("next-object behind an existing id".into()));
        }
        Ok(u)
    }
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

fn payload(seed: u8, pages: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(pages * PAGE);
    for p in 0..pages {
        let mut block = vec![0u8; PAGE];
        block[..4].copy_from_slice(&(p as u32).to_le_bytes());
        let s = seed.wrapping_add((p as u8).wrapping_mul(13));
        for (i, b) in block.iter_mut().enumerate().skip(4) {
            *b = s.wrapping_add((i as u8).wrapping_mul(7));
        }
        v.extend_from_slice(&block);
    }
    v
}

fn temp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let p = std::env::temp_dir().join(format!(
        "sexos-objuniverse-{}-{}-{}",
        std::process::id(),
        tag,
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn boot_object_header_types_round_trip_through_the_model() {
    assert_eq!(std::mem::size_of::<SexObjectHeader>(), 80);
    assert_eq!(std::mem::size_of::<SexObjectRef>(), 16);
    assert_eq!(SexObjectKind::from_u16(7), None);

    let mut u = Universe::new();
    let id = u
        .create_path(
            "/home/sex/doc.quill",
            SexObjectKind::QuilDocument,
            &payload(1, 1),
        )
        .unwrap();
    let header = u.header(id).unwrap();
    assert_eq!(header.object_id, id);
    assert_eq!(header.content_generation, 1);
    assert_eq!(header.metadata_generation, 1);
    assert_eq!(header.kind(), Some(SexObjectKind::QuilDocument));
    assert_eq!(header.object_size_bytes as usize, PAGE);
    assert_eq!(
        header.cap_ref(),
        SexObjectRef::new(id, header.rights_generation)
    );
    assert_eq!(header.object_ref(), SexObjectRef::new(id, 1));
    assert!(!header.is_sealed());

    u.seal(id).unwrap();
    let sealed = u.header(id).unwrap();
    assert!(sealed.is_sealed());
    assert_eq!(sealed.object_ref().generation, 1);

    u.bump_rights(id).unwrap();
    let bumped = u.header(id).unwrap();
    assert_eq!(bumped.cap_ref().generation, 2);
    assert_eq!(bumped.object_ref().generation, 1);
    println!("[object.universe.header] SexObjectHeader=80 SexObjectRef=16 kind=QuilDocument gen=1 rights_gen=2 sealed=1");
}

#[test]
fn digest_is_a_real_sha256_and_typed_domains_separate_roots() {
    assert_eq!(
        hex_of(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_of(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let mut u = Universe::new();
    let bytes = payload(3, 2);
    let a = u.create_path("/a", SexObjectKind::RawBlob, &bytes).unwrap();
    let b = u.create_path("/b", SexObjectKind::RawBlob, &bytes).unwrap();
    let c = u
        .create_path("/c", SexObjectKind::AppState, &bytes)
        .unwrap();
    let mut changed = bytes.clone();
    changed[PAGE + 123] ^= 1;
    let d = u
        .create_path("/d", SexObjectKind::RawBlob, &changed)
        .unwrap();

    assert_eq!(
        u.heads[&a].root, u.heads[&b].root,
        "same type + bytes = same root"
    );
    assert_ne!(u.heads[&c].root, u.heads[&a].root, "type is in the address");
    assert_ne!(
        u.heads[&d].root, u.heads[&a].root,
        "one byte changes the root"
    );
    let s = u.stats();
    assert_eq!(
        s.pages, 3,
        "page store is shared across types; only one new page"
    );
    assert_eq!(s.manifests, 3);
    println!(
        "[object.universe.digest] sha256-abc=ok kind_separated=1 pages_for_4_objects=3 manifests=3"
    );
}

#[test]
fn a_path_is_an_index_entry_not_the_object_identity() {
    let mut u = Universe::new();
    let bytes = payload(5, 3);
    let id = u
        .create_path("/home/sex/note", SexObjectKind::QuilDocument, &bytes)
        .unwrap();
    let h = u.open("/home/sex/note", RIGHT_READ | RIGHT_WRITE).unwrap();
    assert_eq!(u.handles[&h].object_id, id);

    u.link("/home/sex/note", "/home/sex/alias").unwrap();
    assert_eq!(u.paths["/home/sex/alias"], id);
    let h2 = u.open("/home/sex/alias", RIGHT_READ).unwrap();
    assert_eq!(u.handles[&h2].object_id, id);

    u.rename("/home/sex/note", "/home/sex/moved").unwrap();
    assert_eq!(u.open("/home/sex/note", RIGHT_READ), Err(Error::NotFound));
    assert_eq!(u.paths["/home/sex/moved"], id, "rename keeps the object id");
    let h3 = u.open("/home/sex/moved", RIGHT_READ).unwrap();
    assert_eq!(u.handles[&h3].object_id, id);
    assert_eq!(
        u.read_all(h).unwrap(),
        bytes,
        "an open handle survives rename"
    );
    assert_eq!(u.read_all(h2).unwrap(), bytes);

    assert_eq!(u.unlink("/home/sex/moved"), Ok(id));
    assert_eq!(u.unlink("/home/sex/alias"), Ok(id));
    assert_eq!(u.open("/home/sex/moved", RIGHT_READ), Err(Error::NotFound));
    assert_eq!(
        u.read_all(h).unwrap(),
        bytes,
        "unlinking all paths leaves the handle's object"
    );

    u.close(h).unwrap();
    u.close(h2).unwrap();
    u.close(h3).unwrap();
    let report = u.gc();
    assert_eq!(report.objects_removed, 1);
    assert_eq!(report.versions_removed, 1);
    assert_eq!(report.pages_removed, 3);
    assert_eq!(u.stats(), Stats::default());
    println!(
        "[object.universe.path] link_and_rename_keep_id=1 unlink_keeps_handle=1 gc_reclaimed=1"
    );
}

#[test]
fn generations_are_immutable_versions_and_stale_writers_are_refused() {
    let mut u = Universe::new();
    let bytes = payload(7, 4);
    let id = u
        .create_path("/doc", SexObjectKind::QuilDocument, &bytes)
        .unwrap();
    let writer = u.open("/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    let reader = u.open("/doc", RIGHT_READ).unwrap();
    let stale_writer = u.open("/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    let old = u.read_all(reader).unwrap();

    let mut next = bytes.clone();
    next[2 * PAGE] ^= 0x5A;
    let out = u.write_page(writer, 2, &next[2 * PAGE..3 * PAGE]).unwrap();
    assert_eq!(out.generation, 2);
    assert_eq!(out.copied_pages, 1);
    assert_eq!(out.shared_pages, 3);
    assert_eq!(u.handles[&writer].generation, 2);
    assert_eq!(u.handles[&reader].generation, 1);
    assert_eq!(u.read_all(writer).unwrap(), next);
    assert_eq!(
        u.read_all(reader).unwrap(),
        old,
        "old generation is still its snapshot"
    );
    assert_eq!(
        u.write_page(stale_writer, 0, &payload(99, 1)),
        Err(Error::Stale)
    );

    let fresh = u.open("/doc", RIGHT_READ).unwrap();
    assert_eq!(u.handles[&fresh].generation, 2);
    assert_eq!(u.read_all(fresh).unwrap(), next);
    assert!(u.versions.contains_key(&(id, 1)));
    assert!(u.versions.contains_key(&(id, 2)));

    u.close(reader).unwrap();
    u.close(stale_writer).unwrap();
    u.close(fresh).unwrap();
    u.close(writer).unwrap();
    let report = u.gc();
    assert_eq!(report.versions_removed, 1, "gen 1 had no remaining pin");
    assert_eq!(u.stats().versions, 1);
    assert!(!u.versions.contains_key(&(id, 1)));
    println!("[object.universe.generation] gen1_readable_after_gen2_write=1 stale_writer=Stale gc_removed_gen1=1");
}

#[test]
fn cow_write_costs_one_page_and_the_rest_is_shared() {
    let mut u = Universe::new();
    let bytes = payload(11, 256); // 1 MiB, 256 pages
    let id = u
        .create_path("/big", SexObjectKind::RawBlob, &bytes)
        .unwrap();
    assert_eq!(u.stats().pages, 256);
    assert_eq!(u.stats().page_bytes, 1024 * 1024);
    let h = u.open("/big", RIGHT_READ | RIGHT_WRITE).unwrap();

    let mut r1 = vec![0u8; PAGE];
    r1[7] = 1;
    let o1 = u.write_page(h, 7, &r1).unwrap();
    assert_eq!(o1.generation, 2);
    assert_eq!(o1.copied_pages, 1);
    assert_eq!(o1.shared_pages, 255);
    assert_eq!(o1.bytes_copied, PAGE);
    assert!(!o1.unchanged);

    let mut r2 = vec![0u8; PAGE];
    r2[7] = 2;
    let o2 = u.write_page(h, 9, &r2).unwrap();
    assert_eq!(o2.generation, 3);
    assert_eq!(o2.copied_pages, 1);
    assert_eq!(o2.shared_pages, 255);
    assert_ne!(o1.digest, o2.digest);

    let s = u.stats();
    assert_eq!(s.pages, 258);
    assert_eq!(s.page_bytes, 258 * PAGE);
    let naive_three_versions = 3 * 1024 * 1024;
    assert_eq!(naive_three_versions - s.page_bytes, 2_088_960);
    println!(
        "[object.universe.cow] object_bytes=1048576 pages=256 writes=2 versions=3 copied_pages=1 shared_pages=255 unique_pages=258 unique_bytes={} naive_3_copies={} saved_bytes={}",
        s.page_bytes, naive_three_versions, naive_three_versions - s.page_bytes
    );

    let out = u.write_page(h, 9, &r2).unwrap();
    assert!(out.unchanged);
    assert_eq!(out.copied_pages, 0);
    assert_eq!(out.bytes_copied, 0);
    assert_eq!(
        out.generation, 3,
        "a no-op write does not bump a generation"
    );
    assert_eq!(u.stats().pages, 258);
    println!("[object.universe.cow.noop] generation=3 pages=258 changed=0");
    let _ = id;
}

#[test]
fn a_mapping_is_a_snapshot_of_page_references_and_costs_only_metadata() {
    let mut u = Universe::new();
    let bytes = payload(13, 256);
    let id = u
        .create_path("/mmap", SexObjectKind::LinenProject, &bytes)
        .unwrap();
    let writer = u.open("/mmap", RIGHT_READ | RIGHT_WRITE).unwrap();
    let reader = u.open("/mmap", RIGHT_READ).unwrap();

    let payload_before = u.stats().page_bytes;
    let m1 = u.map(reader, 0x1000_0000).unwrap();
    assert_eq!(
        u.stats().page_bytes,
        payload_before,
        "mapping copies no payload bytes"
    );
    assert_eq!(u.mappings[&m1].pages.len(), 256);
    assert_eq!(u.mappings[&m1].generation, 1);
    let cost = u.mapping_cost(m1).unwrap();
    assert_eq!(cost.pte_bytes, 2048);
    assert_eq!(cost.leaf_tables, 1);
    assert_eq!(cost.leaf_table_bytes, 4096);
    assert_eq!(cost.total_bytes, 6144);

    let page0 = bytes[..PAGE].to_vec();
    assert!(u.mapped_page(m1, 0).unwrap() == &page0[..]);
    let newpage = vec![0xA5u8; PAGE];
    let out = u.write_page(writer, 0, &newpage).unwrap();
    assert_eq!(out.generation, 2);
    assert!(
        u.mapped_page(m1, 0).unwrap() == &page0[..],
        "old mapping is a stable snapshot"
    );
    let m2 = u.map(writer, 0x2000_0000).unwrap();
    assert!(u.mapped_page(m2, 0).unwrap() == &newpage[..]);

    let id2 = u
        .create_path("/mmap4", SexObjectKind::RawBlob, &payload(17, 1024))
        .unwrap();
    let h2 = u.open("/mmap4", RIGHT_READ).unwrap();
    let m3 = u.map(h2, 0x3000_0000).unwrap();
    let c3 = u.mapping_cost(m3).unwrap();
    assert_eq!(c3.pte_bytes, 8192);
    assert_eq!(c3.leaf_tables, 2);
    assert_eq!(c3.leaf_table_bytes, 8192);
    assert_eq!(c3.total_bytes, 16384);
    println!(
        "[object.universe.map] 1MiB_pages=256 pte_bytes=2048 leaf_tables=1 leaf_bytes=4096 total_bytes=6144 payload_copied=0; 4MiB_pages=1024 pte_bytes=8192 leaf_tables=2 leaf_bytes=8192 total_bytes=16384"
    );

    u.bump_rights(id).unwrap();
    assert_eq!(u.mapped_page(m1, 0), Err(Error::Stale));
    assert_eq!(u.mapped_page(m2, 0), Err(Error::Stale));
    assert!(
        u.mapped_page(m3, 0).is_ok(),
        "other objects keep their epoch"
    );
    let _ = id2;
    let _ = id;
}

#[test]
fn identical_bytes_are_stored_once_and_a_noop_write_does_not_bump_generation() {
    let mut u = Universe::new();
    let bytes = payload(19, 64);
    let a = u.create_path("/a", SexObjectKind::RawBlob, &bytes).unwrap();
    let b = u.create_path("/b", SexObjectKind::RawBlob, &bytes).unwrap();
    assert_ne!(a, b, "two stable ids may name the same content");
    assert_eq!(u.heads[&a].root, u.heads[&b].root);
    let s = u.stats();
    assert_eq!(s.pages, 64);
    assert_eq!(s.page_bytes, 64 * PAGE);
    assert_eq!(s.manifests, 1);
    assert_eq!(s.objects, 2);
    assert_eq!(s.versions, 2);

    let h = u.open("/a", RIGHT_READ | RIGHT_WRITE).unwrap();
    let out = u.write_page(h, 5, &bytes[5 * PAGE..6 * PAGE]).unwrap();
    assert!(out.unchanged);
    assert_eq!(out.generation, 1);
    assert_eq!(out.copied_pages, 0);
    assert_eq!(out.bytes_copied, 0);
    assert_eq!(u.stats().versions, 2);
    println!(
        "[object.universe.dedup] same_content_two_ids=2 pages=64 manifests=1 noop_write_gen=1"
    );
}

#[test]
fn rights_narrow_revocation_and_seal_are_checked_at_every_use() {
    let mut u = Universe::new();
    let id = u
        .create_path("/doc", SexObjectKind::AppState, &payload(23, 2))
        .unwrap();
    let ro = u.open("/doc", RIGHT_READ).unwrap();
    let rw = u.open("/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    assert_eq!(u.write_page(ro, 0, &vec![0u8; PAGE]), Err(Error::Denied));
    assert!(u.read_all(rw).is_ok());
    assert_eq!(u.open("/doc", 0), Err(Error::Invalid));
    assert_eq!(u.open("/doc", 1 << 20), Err(Error::Invalid));

    assert_eq!(u.bump_rights(id), Ok(2));
    assert_eq!(u.read_page(ro, 0), Err(Error::Stale));
    assert_eq!(u.write_page(rw, 0, &vec![0u8; PAGE]), Err(Error::Stale));
    let fresh = u.open("/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    assert_eq!(u.handles[&fresh].rights_generation, 2);
    assert!(u.read_all(fresh).is_ok());

    u.seal(id).unwrap();
    assert_eq!(u.write_page(fresh, 0, &vec![0u8; PAGE]), Err(Error::Sealed));
    let hdr = u.header(id).unwrap();
    assert!(hdr.is_sealed());
    assert_eq!(hdr.rights_generation, 2);
    assert_eq!(hdr.cap_ref().generation, 2);
    println!("[object.universe.rights] readonly_write=Denied revoked_read=Stale revoked_write=Stale sealed_write=Sealed");
}

#[test]
fn the_universe_survives_a_disk_reload_and_refuses_tampered_pages() {
    let dir = temp_dir("persist");
    let mut u = Universe::new();
    let id = u
        .create_path(
            "/home/sex/doc",
            SexObjectKind::QuilDocument,
            &payload(29, 256),
        )
        .unwrap();
    let h = u.open("/home/sex/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    let out = u.write_page(h, 3, &vec![0x5A; PAGE]).unwrap();
    assert_eq!(out.generation, 2);
    let want = u.read_all(h).unwrap();
    u.close(h).unwrap();
    let before = u.stats();
    u.save(&dir).unwrap();

    let mut loaded = Universe::load(&dir).unwrap();
    assert_eq!(loaded.stats(), before);
    let lh = loaded.open("/home/sex/doc", RIGHT_READ).unwrap();
    assert_eq!(loaded.read_all(lh).unwrap(), want);
    assert_eq!(loaded.header(id).unwrap().content_generation, 2);
    let lw = loaded
        .open("/home/sex/doc", RIGHT_READ | RIGHT_WRITE)
        .unwrap();
    let o2 = loaded.write_page(lw, 3, &vec![0x6B; PAGE]).unwrap();
    assert_eq!(o2.generation, 3);

    // Crash window: publish the new immutable pages, then die before the index rename.
    let crash = temp_dir("crash");
    u.save(&crash).unwrap();
    let hh = u.open("/home/sex/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    let o3 = u.write_page(hh, 4, &vec![0x77; PAGE]).unwrap();
    assert_eq!(o3.generation, 3);
    u.publish_pages(&crash).unwrap();
    let mut old = Universe::load(&crash).unwrap();
    assert_eq!(
        old.heads[&id].generation, 2,
        "unpublished index is still the old state"
    );
    let oldh = old.open("/home/sex/doc", RIGHT_READ).unwrap();
    assert_eq!(old.read_all(oldh).unwrap(), want);
    u.publish_index(&crash).unwrap();
    let new = Universe::load(&crash).unwrap();
    assert_eq!(new.heads[&id].generation, 3);

    // A page file that no longer hashes to its name must fail the load.
    let root = u.heads[&id].root;
    let pd = u.manifests[&root].pages[0];
    let file = dir.join("pages").join(pd.to_hex());
    let mut raw = std::fs::read(&file).unwrap();
    raw[10] ^= 1;
    std::fs::write(&file, raw).unwrap();
    match Universe::load(&dir) {
        Err(Error::Corrupt(msg)) => {
            assert!(
                msg.contains("page digest mismatch"),
                "unexpected corrupt message: {msg}"
            );
        }
        other => panic!("tampered page loaded: {:?}", other.map(|x| x.stats())),
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&crash);
    println!("[object.universe.persist] reload_stats_equal=1 crash_old_state=gen2 after_index=gen3 tampered_page=Corrupt");
}

#[test]
fn gc_keeps_only_versions_reachable_from_a_head_handle_or_mapping() {
    let mut u = Universe::new();
    let bytes = payload(31, 8);
    let id = u
        .create_path("/doc", SexObjectKind::QuilDocument, &bytes)
        .unwrap();
    let reader = u.open("/doc", RIGHT_READ).unwrap();
    let writer = u.open("/doc", RIGHT_READ | RIGHT_WRITE).unwrap();
    let m = u.map(reader, 0x4000_0000).unwrap();

    let mut changed = vec![0u8; PAGE];
    changed[0] = 0x11;
    let out = u.write_page(writer, 0, &changed).unwrap();
    assert_eq!(out.generation, 2);
    assert_eq!(u.stats().versions, 2);
    assert_eq!(u.stats().pages, 9);

    u.close(reader).unwrap();
    let g0 = u.gc();
    assert_eq!(g0.versions_removed, 0, "mapping still pins generation 1");
    assert_eq!(u.stats().versions, 2);
    assert!(u.mapped_page(m, 0).unwrap() == &bytes[..PAGE]);
    u.unmap(m).unwrap();

    let g1 = u.gc();
    assert_eq!(g1.versions_removed, 1);
    assert_eq!(u.stats().versions, 1);
    assert_eq!(u.stats().pages, 8);

    u.unlink("/doc").unwrap();
    u.close(writer).unwrap();
    let g2 = u.gc();
    assert_eq!(g2.objects_removed, 1);
    assert_eq!(u.stats(), Stats::default());
    assert_eq!(u.open("/doc", RIGHT_READ), Err(Error::NotFound));
    assert!(!u.heads.contains_key(&id));
    println!("[object.universe.gc] mapping_pin_kept_gen1=1 after_unmap_removed=1 orphan_object_fully_reclaimed=1");
}
