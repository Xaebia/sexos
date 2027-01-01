// SPDX-License-Identifier: GPL-3.0-only
//! Atomic transaction journal and refcounted BLAKE3 content-addressed store engine
//! (`install -> upgrade -> rollback -> prune -> recovery -> orphan GC`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`. Backed by any
//! [`StoreBackend`] implementation — real filesystem directories (`tools/sexpkg`),
//! or in-memory storage (`servers/sexshop` and host tests).
//!
//! Store layout (all paths relative to store root, no leading `/`):
//! - `cas/<64-hex>` — immutable BLAKE3-256 content-addressed blobs
//! - `bin/<program>` — materialized executable copied from verified CAS blob
//! - `data/<program>/<rel>` — materialized package-owned data files (user files are never touched)
//! - `registry/<program>/meta.txt` — live installed package execution metadata
//! - `registry/<program>/prev/meta.txt` — optional previous-version snapshot for rollback
//! - `journal/<tx_id>.wal` — BLAKE3-checksummed write-ahead transaction journal
//! - `journal/next_tx_id` — persisted monotonic transaction ID high-water mark
//! - `epochs/<repo>` — monotonic anti-downgrade catalogue epoch floor per repository
//! - `trust/keys` — trusted Ed25519 publisher public keys (64-hex, one per line)

use crate::blake3_cas::{blake3, Blake3Digest};
use crate::catalogue::{
    check_app_upgrade, verify_catalogue, verify_package_for_entry, CatalogueEntry,
    CatalogueError, CatalogueManifest, TrustPolicy, UpgradeKind,
};
use crate::{valid_name, valid_rel, Manifest, Target, Version, GRANT_MICROPHONE, GRANT_NETWORK};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};

// ============================================================================
// Zero-allocation stack path & decimal helpers (forbid(unsafe_code), no_std)
// ============================================================================

struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) -> bool {
        let Some(end) = self.len.checked_add(bytes.len()) else {
            return false;
        };
        if end > N {
            return false;
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        true
    }

    #[inline]
    fn push_u64(&mut self, val: u64) -> bool {
        let mut digits = [0u8; 20];
        let mut n = val;
        let mut i = 20usize;
        loop {
            i -= 1;
            digits[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.push_bytes(&digits[i..])
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

enum MaybeStackStr<const N: usize> {
    Stack(StackBuf<N>),
    Heap(String),
}

impl<const N: usize> MaybeStackStr<N> {
    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Stack(s) => s.as_str(),
            Self::Heap(s) => s.as_str(),
        }
    }
}

#[inline]
fn cas_path_buf(d: &Blake3Digest) -> StackBuf<68> {
    let mut s = StackBuf::<68>::new();
    let _ = s.push_bytes(b"cas/");
    let hex = crate::hex_encode_32(&d.0);
    let _ = s.push_bytes(&hex);
    s
}

#[inline]
fn wal_path_buf(tx_id: u64) -> StackBuf<32> {
    let mut s = StackBuf::<32>::new();
    let _ = s.push_bytes(b"journal/");
    let _ = s.push_u64(tx_id);
    let _ = s.push_bytes(b".wal");
    s
}

#[inline]
fn u64_line_buf(val: u64) -> StackBuf<24> {
    let mut s = StackBuf::<24>::new();
    let _ = s.push_u64(val);
    let _ = s.push_bytes(b"\n");
    s
}

#[inline]
fn meta_path_buf(program: &str) -> MaybeStackStr<40> {
    let mut s = StackBuf::<40>::new();
    if s.push_bytes(b"registry/") && s.push_bytes(program.as_bytes()) && s.push_bytes(b"/meta.txt")
    {
        MaybeStackStr::Stack(s)
    } else {
        MaybeStackStr::Heap(format!("registry/{program}/meta.txt"))
    }
}

#[inline]
fn prev_meta_path_buf(program: &str) -> MaybeStackStr<48> {
    let mut s = StackBuf::<48>::new();
    if s.push_bytes(b"registry/")
        && s.push_bytes(program.as_bytes())
        && s.push_bytes(b"/prev/meta.txt")
    {
        MaybeStackStr::Stack(s)
    } else {
        MaybeStackStr::Heap(format!("registry/{program}/prev/meta.txt"))
    }
}

#[inline]
fn bin_path_buf(program: &str) -> MaybeStackStr<24> {
    let mut s = StackBuf::<24>::new();
    if s.push_bytes(b"bin/") && s.push_bytes(program.as_bytes()) {
        MaybeStackStr::Stack(s)
    } else {
        MaybeStackStr::Heap(format!("bin/{program}"))
    }
}

#[inline]
fn epoch_path_buf(repo: &str) -> MaybeStackStr<32> {
    let mut s = StackBuf::<32>::new();
    if s.push_bytes(b"epochs/") && s.push_bytes(repo.as_bytes()) {
        MaybeStackStr::Stack(s)
    } else {
        MaybeStackStr::Heap(format!("epochs/{repo}"))
    }
}

#[inline]
fn data_path_buf(program: &str, rel: &str) -> MaybeStackStr<256> {
    let mut s = StackBuf::<256>::new();
    if s.push_bytes(b"data/")
        && s.push_bytes(program.as_bytes())
        && s.push_bytes(b"/")
        && s.push_bytes(rel.as_bytes())
    {
        MaybeStackStr::Stack(s)
    } else {
        MaybeStackStr::Heap(format!("data/{program}/{rel}"))
    }
}

#[inline]
fn push_u64(out: &mut String, val: u64) {
    let mut digits = [0u8; 20];
    let mut n = val;
    let mut i = 20usize;
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn parse_u64_ascii(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(acc)
}

/// Strict canonical decimal u64 parser: rejects leading zeros (except `"0"`), signs, or overflow.
/// Equivalent to `s.parse::<u64>().ok().filter(|&id| s == id.to_string())` with zero allocations.
#[inline]
fn parse_canonical_u64(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    parse_u64_ascii(s)
}

#[inline]
fn push_percent_encoded(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if !(b.is_ascii_graphic() && b != b'%' && b != b'=') {
            if start < i {
                out.push_str(&s[start..i]);
            }
            let esc = [
                b'%',
                crate::HEX_UPPER[(b >> 4) as usize],
                crate::HEX_UPPER[(b & 0x0F) as usize],
            ];
            if let Ok(e) = core::str::from_utf8(&esc) {
                out.push_str(e);
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

#[inline]
fn parse_grant_word(word: &str) -> Option<u32> {
    match word {
        "network" => Some(GRANT_NETWORK),
        "microphone" => Some(GRANT_MICROPHONE),
        _ => None,
    }
}

/// Programs reserved by SexOS; no third-party package may install over them.
pub const RESERVED_PROGRAMS: [&str; 6] =
    ["tatami", "settings", "tether", "spindle", "sexshop", "wink"];

const NEXT_TX_PATH: &str = "journal/next_tx_id";

/// Storage error returned by a [`StoreBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    NotFound,
    Io(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("not found"),
            Self::Io(msg) => f.write_str(msg),
        }
    }
}

/// Abstract atomic key/path storage backing [`StoreEngine`].
///
/// Paths use forward slashes relative to the store root (e.g. `cas/<hex>`, `bin/widget`).
pub trait StoreBackend {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError>;
    /// Writes `data` atomically (temp-write + sync + rename on filesystem backends).
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError>;
    /// Removes `path` if present. Removing a non-existent path returns `Ok(())`.
    fn remove(&mut self, path: &str) -> Result<(), BackendError>;
    fn exists(&self, path: &str) -> bool;
    /// Lists relative file paths strictly under `prefix` (e.g. `"cas/"` or `"registry/"`).
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError>;
}

/// High-level errors returned by [`StoreEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    Catalogue(CatalogueError),
    ReservedProgram(String),
    PackageNotFound(String),
    NotInstalled(String),
    NoPreviousVersion(String),
    UntrustedKey,
    AlreadyClaimed { path: String },
    Backend(String),
    /// Extraction/materialization/removal failed mid-transaction.
    ExtractFailed {
        tx_id: u64,
        reason: String,
        rolled_back: bool,
    },
    /// Journal entry on disk had an invalid BLAKE3 checksum or malformed record.
    CorruptJournal { tx_id: u64 },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Catalogue(e) => write!(f, "{e}"),
            Self::ReservedProgram(p) => write!(f, "refused to overwrite reserved system program '{p}'"),
            Self::PackageNotFound(p) => write!(f, "package '{p}' not found in catalogue"),
            Self::NotInstalled(p) => write!(f, "package '{p}' is not installed"),
            Self::NoPreviousVersion(p) => write!(f, "no previous version recorded for '{p}'"),
            Self::UntrustedKey => f.write_str("signer key is not trusted by this store"),
            Self::AlreadyClaimed { path } => write!(f, "unmanaged file already exists at '{path}'"),
            Self::Backend(msg) => write!(f, "store backend error: {msg}"),
            Self::ExtractFailed { tx_id, reason, rolled_back } => {
                write!(f, "tx {tx_id} failed ({reason}); rolled_back={rolled_back}")
            }
            Self::CorruptJournal { tx_id } => write!(f, "corrupt journal record for tx {tx_id}"),
        }
    }
}

/// Summary returned by [`StoreEngine::recover_pending`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Incomplete `Prepared`/`Applied` WAL records successfully rolled back.
    pub recovered: usize,
    /// Already-`Committed` WAL records cleaned up without rollback.
    pub cleaned_committed: usize,
    /// Corrupt WAL transaction IDs skipped (left intact for operator inspection).
    pub corrupt: Vec<u64>,
    /// Incomplete WALs whose rollback encountered I/O errors (WAL preserved).
    pub failed_rollbacks: Vec<(u64, String)>,
}

/// Recorded execution metadata for an installed package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledMeta {
    pub name: String,
    pub program: String,
    pub version: Version,
    pub repo: String,
    pub publisher: [u8; 32],
    pub grants: u32,
    pub license: String,
    pub summary: String,
    pub icon_uri: Option<String>,
    pub pkg_blake3: Blake3Digest,
    pub bin_blake3: Blake3Digest,
    /// Relative data paths mapped to their verified BLAKE3-256 digests.
    pub data_files: BTreeMap<String, Blake3Digest>,
    pub depends: Vec<String>,
    pub epoch: u64,
}

impl InstalledMeta {
    /// Returns every CAS digest referenced by this installed record.
    pub fn referenced_digests(&self) -> BTreeSet<Blake3Digest> {
        let mut set = BTreeSet::new();
        set.insert(self.pkg_blake3);
        set.insert(self.bin_blake3);
        for &d in self.data_files.values() {
            set.insert(d);
        }
        if let Some(icon) = &self.icon_uri {
            if let Ok(d) = Blake3Digest::parse_uri(icon) {
                set.insert(d);
            }
        }
        set
    }

    pub fn grant_words(&self) -> String {
        crate::index::grant_words(self.grants)
    }

    pub fn bin_path(&self) -> String {
        format!("bin/{}", self.program)
    }

    pub fn entry_count(&self) -> usize {
        1 + self.data_files.len()
    }

    pub fn to_text(&self) -> String {
        let mut s = String::with_capacity(
            320 + self.license.len() + self.summary.len() + self.data_files.len() * 112,
        );
        s.push_str("name=");
        s.push_str(&self.name);
        s.push_str("\nprogram=");
        s.push_str(&self.program);
        let _ = write!(s, "\nversion={}\nrepo={}\npublisher=", self.version, self.repo);
        crate::push_hex_32(&mut s, &self.publisher);
        s.push_str("\ngrants=");
        s.push_str(crate::grant_words_str(self.grants));
        s.push('\n');
        if !self.license.is_empty() {
            s.push_str("license=");
            push_percent_encoded(&mut s, &self.license);
            s.push('\n');
        }
        if !self.summary.is_empty() {
            s.push_str("summary=");
            push_percent_encoded(&mut s, &self.summary);
            s.push('\n');
        }
        if let Some(icon) = &self.icon_uri {
            s.push_str("icon_uri=");
            s.push_str(icon);
            s.push('\n');
        }
        if !self.depends.is_empty() {
            s.push_str("depends=");
            for (idx, dep) in self.depends.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                s.push_str(dep);
            }
            s.push('\n');
        }
        s.push_str("epoch=");
        push_u64(&mut s, self.epoch);
        s.push_str("\npkg_blake3=");
        self.pkg_blake3.push_uri(&mut s);
        s.push_str("\nbin_blake3=");
        self.bin_blake3.push_uri(&mut s);
        s.push('\n');
        for (rel, d) in &self.data_files {
            s.push_str("data=");
            s.push_str(rel);
            s.push('=');
            d.push_uri(&mut s);
            s.push('\n');
        }
        s
    }

    /// Validates an installed metadata record identically to [`Self::parse`] and appends
    /// every referenced CAS digest into `out` without allocating `InstalledMeta` strings/maps.
    /// Guarantees `out` is rolled back to its entry length on any error.
    fn collect_validated_refs(text: &str, out: &mut Vec<Blake3Digest>) -> Result<(), StoreError> {
        let start_len = out.len();
        let res = Self::collect_validated_refs_inner(text, out, start_len);
        if res.is_err() {
            out.truncate(start_len);
        }
        res
    }

    fn collect_validated_refs_inner(
        text: &str,
        out: &mut Vec<Blake3Digest>,
        start_len: usize,
    ) -> Result<(), StoreError> {
        let mut has_name = false;
        let mut has_program = false;
        let mut has_version = false;
        let mut has_repo = false;
        let mut has_publisher = false;
        let mut icon_digest: Option<Blake3Digest> = None;
        let mut has_epoch = false;
        let mut pkg_blake3: Option<Blake3Digest> = None;
        let mut bin_blake3: Option<Blake3Digest> = None;
        let mut prev_data_rel: Option<&str> = None;
        let mut data_unsorted_or_dup = false;

        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| StoreError::Backend("malformed registry meta line".into()))?;
            match k {
                "name" if valid_name(v) && !has_name => has_name = true,
                "program" if valid_name(v) && !has_program => has_program = true,
                "version" if !has_version => {
                    if Version::parse(v).is_none() {
                        return Err(StoreError::Backend("invalid version in registry".into()));
                    }
                    has_version = true;
                }
                "repo" if valid_name(v) && !has_repo => has_repo = true,
                "publisher" if !has_publisher => {
                    if crate::unhex::<32>(v.as_bytes()).is_none() {
                        return Err(StoreError::Backend(
                            "invalid publisher hex in registry".into(),
                        ));
                    }
                    has_publisher = true;
                }
                "grants" => {
                    for g in v.split(',').filter(|g| *g != "none" && !g.is_empty()) {
                        if parse_grant_word(g).is_none() {
                            return Err(StoreError::Backend("unknown grant in registry".into()));
                        }
                    }
                }
                "license" | "summary" => {}
                "icon_uri" if icon_digest.is_none() => {
                    let d = Blake3Digest::parse_uri(v)
                        .map_err(|_| StoreError::Backend("invalid icon_uri in registry".into()))?;
                    icon_digest = Some(d);
                }
                "depends" => {
                    for d in v.split(',').filter(|d| !d.is_empty()) {
                        if !valid_name(d) {
                            return Err(StoreError::Backend(
                                "invalid dependency in registry".into(),
                            ));
                        }
                    }
                }
                "epoch" if !has_epoch => {
                    if parse_u64_ascii(v).is_none() {
                        return Err(StoreError::Backend("invalid epoch in registry".into()));
                    }
                    has_epoch = true;
                }
                "pkg_blake3" if pkg_blake3.is_none() => {
                    pkg_blake3 = Some(Blake3Digest::parse_uri(v).map_err(|_| {
                        StoreError::Backend("invalid pkg_blake3 in registry".into())
                    })?);
                }
                "bin_blake3" if bin_blake3.is_none() => {
                    bin_blake3 = Some(Blake3Digest::parse_uri(v).map_err(|_| {
                        StoreError::Backend("invalid bin_blake3 in registry".into())
                    })?);
                }
                "data" => {
                    let (rel, uri) = v.rsplit_once('=').ok_or_else(|| {
                        StoreError::Backend("malformed data line in registry".into())
                    })?;
                    if !valid_rel(rel) {
                        return Err(StoreError::Backend(
                            "unsafe relative path in registry".into(),
                        ));
                    }
                    let d = Blake3Digest::parse_uri(uri).map_err(|_| {
                        StoreError::Backend("invalid data digest in registry".into())
                    })?;
                    if let Some(prev) = prev_data_rel {
                        if rel <= prev {
                            data_unsorted_or_dup = true;
                        }
                    }
                    prev_data_rel = Some(rel);
                    if !data_unsorted_or_dup {
                        out.push(d);
                    }
                }
                other => {
                    return Err(StoreError::Backend(format!(
                        "unexpected or duplicate registry key '{other}'"
                    )));
                }
            }
        }
        if !has_name {
            return Err(StoreError::Backend("registry meta lacks name".into()));
        }
        if !has_program {
            return Err(StoreError::Backend("registry meta lacks program".into()));
        }
        if !has_version {
            return Err(StoreError::Backend("registry meta lacks version".into()));
        }
        if !has_repo {
            return Err(StoreError::Backend("registry meta lacks repo".into()));
        }
        if !has_publisher {
            return Err(StoreError::Backend("registry meta lacks publisher".into()));
        }
        let pkg_d = pkg_blake3
            .ok_or_else(|| StoreError::Backend("registry meta lacks pkg_blake3".into()))?;
        let bin_d = bin_blake3
            .ok_or_else(|| StoreError::Backend("registry meta lacks bin_blake3".into()))?;
        if !has_epoch {
            return Err(StoreError::Backend("registry meta lacks epoch".into()));
        }
        if data_unsorted_or_dup {
            // Rare fallback for hand-edited metadata with out-of-order or overwritten `data=` keys.
            out.truncate(start_len);
            let meta = Self::parse(text)?;
            out.extend(meta.referenced_digests());
            return Ok(());
        }
        out.push(pkg_d);
        out.push(bin_d);
        if let Some(icon_d) = icon_digest {
            out.push(icon_d);
        }
        Ok(())
    }

    pub fn parse(text: &str) -> Result<Self, StoreError> {
        let mut name = None;
        let mut program = None;
        let mut version = None;
        let mut repo = None;
        let mut publisher = None;
        let mut grants = 0u32;
        let mut license = String::new();
        let mut summary = String::new();
        let mut icon_uri = None;
        let mut depends = Vec::new();
        let mut epoch = None;
        let mut pkg_blake3 = None;
        let mut bin_blake3 = None;
        let mut data_files = BTreeMap::new();

        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| StoreError::Backend("malformed registry meta line".into()))?;
            match k {
                "name" if valid_name(v) && name.is_none() => name = Some(v.to_string()),
                "program" if valid_name(v) && program.is_none() => program = Some(v.to_string()),
                "version" if version.is_none() => {
                    version = Some(
                        Version::parse(v)
                            .ok_or_else(|| StoreError::Backend("invalid version in registry".into()))?,
                    );
                }
                "repo" if valid_name(v) && repo.is_none() => repo = Some(v.to_string()),
                "publisher" if publisher.is_none() => {
                    publisher = Some(
                        crate::unhex::<32>(v.as_bytes())
                            .ok_or_else(|| StoreError::Backend("invalid publisher hex in registry".into()))?,
                    );
                }
                "grants" => {
                    for g in v.split(',').filter(|g| *g != "none" && !g.is_empty()) {
                        let bit = parse_grant_word(g)
                            .ok_or_else(|| StoreError::Backend("unknown grant in registry".into()))?;
                        grants |= bit;
                    }
                }
                "license" => license = crate::index::decode(v),
                "summary" => summary = crate::index::decode(v),
                "icon_uri" if icon_uri.is_none() => {
                    Blake3Digest::parse_uri(v)
                        .map_err(|_| StoreError::Backend("invalid icon_uri in registry".into()))?;
                    icon_uri = Some(v.to_string());
                }
                "depends" => {
                    let mut parsed = Vec::new();
                    for d in v.split(',').filter(|d| !d.is_empty()) {
                        if !valid_name(d) {
                            return Err(StoreError::Backend("invalid dependency in registry".into()));
                        }
                        parsed.push(String::from(d));
                    }
                    depends = parsed;
                }
                "epoch" if epoch.is_none() => {
                    epoch = Some(
                        parse_u64_ascii(v)
                            .ok_or_else(|| StoreError::Backend("invalid epoch in registry".into()))?,
                    );
                }
                "pkg_blake3" if pkg_blake3.is_none() => {
                    pkg_blake3 = Some(
                        Blake3Digest::parse_uri(v)
                            .map_err(|_| StoreError::Backend("invalid pkg_blake3 in registry".into()))?,
                    );
                }
                "bin_blake3" if bin_blake3.is_none() => {
                    bin_blake3 = Some(
                        Blake3Digest::parse_uri(v)
                            .map_err(|_| StoreError::Backend("invalid bin_blake3 in registry".into()))?,
                    );
                }
                "data" => {
                    let (rel, uri) = v
                        .rsplit_once('=')
                        .ok_or_else(|| StoreError::Backend("malformed data line in registry".into()))?;
                    if !valid_rel(rel) {
                        return Err(StoreError::Backend("unsafe relative path in registry".into()));
                    }
                    let d = Blake3Digest::parse_uri(uri)
                        .map_err(|_| StoreError::Backend("invalid data digest in registry".into()))?;
                    data_files.insert(rel.to_string(), d);
                }
                other => {
                    return Err(StoreError::Backend(format!(
                        "unexpected or duplicate registry key '{other}'"
                    )));
                }
            }
        }
        Ok(Self {
            name: name.ok_or_else(|| StoreError::Backend("registry meta lacks name".into()))?,
            program: program.ok_or_else(|| StoreError::Backend("registry meta lacks program".into()))?,
            version: version.ok_or_else(|| StoreError::Backend("registry meta lacks version".into()))?,
            repo: repo.ok_or_else(|| StoreError::Backend("registry meta lacks repo".into()))?,
            publisher: publisher.ok_or_else(|| StoreError::Backend("registry meta lacks publisher".into()))?,
            grants,
            license,
            summary,
            icon_uri,
            pkg_blake3: pkg_blake3.ok_or_else(|| StoreError::Backend("registry meta lacks pkg_blake3".into()))?,
            bin_blake3: bin_blake3.ok_or_else(|| StoreError::Backend("registry meta lacks bin_blake3".into()))?,
            data_files,
            depends,
            epoch: epoch.ok_or_else(|| StoreError::Backend("registry meta lacks epoch".into()))?,
        })
    }
}

/// Kind of atomic store transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxKind {
    Install,
    Upgrade,
    Rollback,
    Prune,
}

impl TxKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Install => "install",
            Self::Upgrade => "upgrade",
            Self::Rollback => "rollback",
            Self::Prune => "prune",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "install" => Some(Self::Install),
            "upgrade" => Some(Self::Upgrade),
            "rollback" => Some(Self::Rollback),
            "prune" => Some(Self::Prune),
            _ => None,
        }
    }
}

/// Lifecycle state persisted in the WAL journal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxState {
    Prepared,
    Applied,
    Committed,
    RolledBack,
}

impl TxState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prepared => "prepared",
            Self::Applied => "applied",
            Self::Committed => "committed",
            Self::RolledBack => "rolled_back",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "prepared" => Some(Self::Prepared),
            "applied" => Some(Self::Applied),
            "committed" => Some(Self::Committed),
            "rolled_back" => Some(Self::RolledBack),
            _ => None,
        }
    }
}

/// BLAKE3-checksummed write-ahead transaction journal entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalRecord {
    pub tx_id: u64,
    pub kind: TxKind,
    pub state: TxState,
    pub program: String,
    pub name: String,
    /// Relative paths created/overwritten/removed by this transaction.
    pub touched_paths: Vec<String>,
    /// Relative path -> backup CAS digest for files overwritten/removed by this transaction.
    pub backup_files: Vec<(String, Blake3Digest)>,
    /// CAS blobs newly created by this transaction (reclaimed on rollback if unreferenced).
    pub added_blobs: Vec<Blake3Digest>,
}

impl JournalRecord {
    pub fn encode(&self) -> Vec<u8> {
        let touch_bytes: usize = self.touched_paths.iter().map(|p| 7 + p.len()).sum();
        let backup_bytes: usize = self.backup_files.iter().map(|(p, _)| 73 + p.len()).sum();
        let blob_bytes = self.added_blobs.len() * 70;
        let cap = 160 + self.program.len() + self.name.len() + touch_bytes + backup_bytes + blob_bytes;
        let mut s = String::with_capacity(cap);
        s.push_str("tx_id=");
        push_u64(&mut s, self.tx_id);
        s.push_str("\nkind=");
        s.push_str(self.kind.as_str());
        s.push_str("\nstate=");
        s.push_str(self.state.as_str());
        s.push_str("\nprogram=");
        s.push_str(&self.program);
        s.push_str("\nname=");
        s.push_str(&self.name);
        s.push('\n');
        for p in &self.touched_paths {
            s.push_str("touch=");
            s.push_str(p);
            s.push('\n');
        }
        for (p, d) in &self.backup_files {
            s.push_str("backup=");
            s.push_str(p);
            s.push('=');
            crate::push_hex_32(&mut s, &d.0);
            s.push('\n');
        }
        for d in &self.added_blobs {
            s.push_str("blob=");
            crate::push_hex_32(&mut s, &d.0);
            s.push('\n');
        }
        let digest = blake3(s.as_bytes());
        s.push_str("checksum=");
        crate::push_hex_32(&mut s, &digest.0);
        s.push('\n');
        s.into_bytes()
    }

    fn verify_checksum<'a>(tx_id_hint: u64, bytes: &'a [u8]) -> Result<&'a str, StoreError> {
        let text = core::str::from_utf8(bytes)
            .map_err(|_| StoreError::CorruptJournal { tx_id: tx_id_hint })?;
        let Some((body, tail)) = text.rsplit_once("checksum=") else {
            return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
        };
        let expected_hex = tail.trim();
        if expected_hex.len() != 64 || expected_hex.bytes().any(|b| b.is_ascii_uppercase()) {
            return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
        }
        let expected = Blake3Digest::from_hex(expected_hex)
            .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
        let actual = blake3(body.as_bytes());
        if !crate::ct_eq_32(&expected.0, &actual.0) {
            return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
        }
        Ok(body)
    }

    /// Validates a WAL record identically to [`Self::decode`] and appends its backup CAS digests
    /// into `out` with zero intermediate `String`/`Vec<String>` allocations. Returns `wal.tx_id`.
    /// Guarantees `out` is rolled back to its entry length on any error.
    fn collect_validated_backup_refs(
        tx_id_hint: u64,
        bytes: &[u8],
        out: &mut Vec<Blake3Digest>,
    ) -> Result<u64, StoreError> {
        let start_len = out.len();
        let res = Self::collect_validated_backup_refs_inner(tx_id_hint, bytes, out);
        if res.is_err() {
            out.truncate(start_len);
        }
        res
    }

    fn collect_validated_backup_refs_inner(
        tx_id_hint: u64,
        bytes: &[u8],
        out: &mut Vec<Blake3Digest>,
    ) -> Result<u64, StoreError> {
        let body = Self::verify_checksum(tx_id_hint, bytes)?;
        let mut tx_id = None;
        let mut has_kind = false;
        let mut has_state = false;
        let mut has_program = false;
        let mut has_name = false;
        for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
            match k {
                "tx_id" if tx_id.is_none() => tx_id = parse_u64_ascii(v),
                "kind" if !has_kind => {
                    if TxKind::parse(v).is_none() {
                        return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
                    }
                    has_kind = true;
                }
                "state" if !has_state => {
                    if TxState::parse(v).is_none() {
                        return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
                    }
                    has_state = true;
                }
                "program" if valid_name(v) && !has_program => has_program = true,
                "name" if valid_name(v) && !has_name => has_name = true,
                "touch" if valid_rel(v) => {}
                "backup" => {
                    let (p, h) = v
                        .rsplit_once('=')
                        .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    if !valid_rel(p) {
                        return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
                    }
                    let d = Blake3Digest::from_hex(h)
                        .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    out.push(d);
                }
                "blob" => {
                    if Blake3Digest::from_hex(v).is_none() {
                        return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
                    }
                }
                _ => return Err(StoreError::CorruptJournal { tx_id: tx_id_hint }),
            }
        }
        match (tx_id, has_kind, has_state, has_program, has_name) {
            (Some(id), true, true, true, true) => Ok(id),
            _ => Err(StoreError::CorruptJournal { tx_id: tx_id_hint }),
        }
    }

    pub fn decode(tx_id_hint: u64, bytes: &[u8]) -> Result<Self, StoreError> {
        let body = Self::verify_checksum(tx_id_hint, bytes)?;
        let mut tx_id = None;
        let mut kind = None;
        let mut state = None;
        let mut program = None;
        let mut name = None;
        let mut touched_paths = Vec::new();
        let mut backup_files = Vec::new();
        let mut added_blobs = Vec::new();
        for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
            match k {
                "tx_id" if tx_id.is_none() => tx_id = parse_u64_ascii(v),
                "kind" if kind.is_none() => kind = TxKind::parse(v),
                "state" if state.is_none() => state = TxState::parse(v),
                "program" if valid_name(v) && program.is_none() => program = Some(v.to_string()),
                "name" if valid_name(v) && name.is_none() => name = Some(v.to_string()),
                "touch" if valid_rel(v) => touched_paths.push(v.to_string()),
                "backup" => {
                    let (p, h) = v
                        .rsplit_once('=')
                        .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    if !valid_rel(p) {
                        return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
                    }
                    let d = Blake3Digest::from_hex(h)
                        .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    backup_files.push((p.to_string(), d));
                }
                "blob" => {
                    let d = Blake3Digest::from_hex(v)
                        .ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    added_blobs.push(d);
                }
                _ => return Err(StoreError::CorruptJournal { tx_id: tx_id_hint }),
            }
        }
        Ok(Self {
            tx_id: tx_id.ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?,
            kind: kind.ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?,
            state: state.ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?,
            program: program.ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?,
            name: name.ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?,
            touched_paths,
            backup_files,
            added_blobs,
        })
    }
}

/// Summary of a completed CAS orphan garbage-collection pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    pub removed_blobs: usize,
    pub freed_bytes: u64,
    pub remaining_blobs: usize,
    pub remaining_bytes: u64,
}

/// Summary of a completed install/upgrade/rollback/prune transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxReceipt {
    pub tx_id: u64,
    pub kind: TxKind,
    pub program: String,
    pub name: String,
    pub version: Version,
    pub previous_version: Option<Version>,
    pub dedup_blobs_reused: usize,
    pub new_blobs_written: usize,
    pub gc: GcReport,
}

/// Atomic store transaction engine operating over any [`StoreBackend`].
pub struct StoreEngine<B: StoreBackend> {
    backend: B,
    next_tx_id: u64,
}

impl<B: StoreBackend> StoreEngine<B> {
    pub fn new(backend: B) -> Self {
        let persisted = backend
            .read(NEXT_TX_PATH)
            .ok()
            .and_then(|b| core::str::from_utf8(&b).ok().and_then(|s| s.trim().parse::<u64>().ok()))
            .unwrap_or(1);
        let max_wal = backend
            .list_prefix("journal/")
            .unwrap_or_default()
            .into_iter()
            .filter_map(|p| {
                p.strip_prefix("journal/")
                    .and_then(|s| s.strip_suffix(".wal"))
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .max()
            .unwrap_or(0);
        Self {
            backend,
            next_tx_id: persisted.max(max_wal.saturating_add(1)).max(1),
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn into_backend(self) -> B {
        self.backend
    }

    fn alloc_tx_id(&mut self) -> Result<u64, StoreError> {
        let id = self.next_tx_id;
        let next = id.saturating_add(1);
        let line = u64_line_buf(next);
        self.backend
            .write_atomic(NEXT_TX_PATH, line.as_bytes())
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        self.next_tx_id = next;
        Ok(id)
    }

    fn stage_cas_with_digest(
        backend: &mut B,
        d: Blake3Digest,
        bytes: &[u8],
        added_blobs: &mut Vec<Blake3Digest>,
        dedup_reused: &mut usize,
        new_written: &mut usize,
    ) -> Result<Blake3Digest, BackendError> {
        let cp = cas_path_buf(&d);
        if backend.exists(cp.as_str()) {
            *dedup_reused += 1;
            return Ok(d);
        }
        backend.write_atomic(cp.as_str(), bytes)?;
        added_blobs.push(d);
        *new_written += 1;
        Ok(d)
    }

    fn stage_cas_if_absent(
        backend: &mut B,
        bytes: &[u8],
        added_blobs: &mut Vec<Blake3Digest>,
        dedup_reused: &mut usize,
        new_written: &mut usize,
    ) -> Result<Blake3Digest, BackendError> {
        let d = blake3(bytes);
        Self::stage_cas_with_digest(backend, d, bytes, added_blobs, dedup_reused, new_written)
    }

    fn backup_existing(
        backend: &mut B,
        rel_path: &str,
        backup_files: &mut Vec<(String, Blake3Digest)>,
        added_blobs: &mut Vec<Blake3Digest>,
        dedup_reused: &mut usize,
        new_written: &mut usize,
    ) -> Result<bool, BackendError> {
        match backend.read(rel_path) {
            Ok(bytes) => {
                let d = Self::stage_cas_if_absent(
                    backend,
                    &bytes,
                    added_blobs,
                    dedup_reused,
                    new_written,
                )?;
                backup_files.push((rel_path.to_string(), d));
                Ok(true)
            }
            Err(BackendError::NotFound) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Reads all trusted Ed25519 keys from `trust/keys`.
    pub fn trusted_keys(&self) -> Vec<[u8; 32]> {
        self.backend
            .read("trust/keys")
            .map(|b| crate::parse_keys(&b))
            .unwrap_or_default()
    }

    /// Adds a trusted Ed25519 publisher key idempotently.
    pub fn trust_key(&mut self, key: [u8; 32]) -> Result<(), StoreError> {
        let mut keys = self.trusted_keys();
        if !keys.contains(&key) {
            keys.push(key);
        }
        let mut out = String::with_capacity(44 + keys.len() * 65);
        out.push_str("# SexOS trusted Ed25519 publisher keys\n");
        for k in keys {
            crate::push_hex_32(&mut out, &k);
            out.push('\n');
        }
        self.backend
            .write_atomic("trust/keys", out.as_bytes())
            .map_err(|e| StoreError::Backend(e.to_string()))
    }

    /// Reads all persisted PQ hybrid (`Ed25519 || ML-DSA-87`) publisher verify keys
    /// from `trust/hybrid_keys` (one hex key per line). Malformed lines are skipped.
    #[cfg(feature = "pq")]
    pub fn trusted_hybrid_keys(&self) -> Vec<Vec<u8>> {
        let Ok(raw) = self.backend.read("trust/hybrid_keys") else {
            return Vec::new();
        };
        raw.split(|b| *b == b'\n')
            .map(|l| l.split(|b| *b == b'#').next().unwrap_or(l).trim_ascii())
            .filter(|l| !l.is_empty() && l.len() % 2 == 0)
            .filter_map(crate::unhex_vec)
            .filter(|vk| sex_crypt::hybrid::HybridVerifyKey::from_bytes(vk).is_ok())
            .collect()
    }

    /// Adds a trusted PQ hybrid publisher verify key idempotently. Its Ed25519 half is
    /// also added to the classical trust root so package signatures from it verify.
    #[cfg(feature = "pq")]
    pub fn trust_hybrid_key(&mut self, vk: &[u8]) -> Result<(), StoreError> {
        sex_crypt::hybrid::HybridVerifyKey::from_bytes(vk)
            .map_err(|_| StoreError::Catalogue(CatalogueError::UntrustedKey))?;
        let ed: [u8; 32] = vk
            .get(..32)
            .and_then(|s| <[u8; 32]>::try_from(s).ok())
            .ok_or(StoreError::Catalogue(CatalogueError::UntrustedKey))?;
        let mut keys = self.trusted_hybrid_keys();
        if !keys.iter().any(|k| k.as_slice() == vk) {
            keys.push(vk.to_vec());
        }
        let mut out = String::from("# SexOS trusted Ed25519+ML-DSA-87 publisher keys\n");
        for k in &keys {
            let _ = writeln!(out, "{}", crate::hex(k));
        }
        self.backend
            .write_atomic("trust/hybrid_keys", out.as_bytes())
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        self.trust_key(ed)
    }

    /// Reads the monotonic minimum epoch recorded for `repo` (0 if unseen).
    pub fn repo_epoch(&self, repo: &str) -> u64 {
        let ep = epoch_path_buf(repo);
        self.backend
            .read(ep.as_str())
            .ok()
            .and_then(|b| core::str::from_utf8(&b).ok().and_then(|s| parse_u64_ascii(s.trim())))
            .unwrap_or(0)
    }

    fn set_repo_epoch(&mut self, repo: &str, epoch: u64) -> Result<(), StoreError> {
        let prev = self.repo_epoch(repo);
        if epoch > prev {
            let ep = epoch_path_buf(repo);
            let line = u64_line_buf(epoch);
            self.backend
                .write_atomic(ep.as_str(), line.as_bytes())
                .map_err(|e| StoreError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    /// Verifies a signed catalogue against trusted keys (plus optional PQ policy) and the
    /// persisted monotonic epoch floor for `expected_repo`.
    pub fn verify_and_record_catalogue(
        &mut self,
        manifest_bytes: &[u8],
        sig_bytes: &[u8],
        mut policy: TrustPolicy,
    ) -> Result<CatalogueManifest, StoreError> {
        let Some(ref repo) = policy.expected_repo else {
            return Err(StoreError::Catalogue(CatalogueError::Malformed(
                "TrustPolicy.expected_repo is required to record repository epochs.",
            )));
        };
        policy.min_epoch = policy.min_epoch.max(self.repo_epoch(repo));
        let manifest = verify_catalogue(manifest_bytes, sig_bytes, &policy)
            .map_err(StoreError::Catalogue)?;
        let stored_floor = self.repo_epoch(&manifest.repo);
        if manifest.epoch < stored_floor {
            return Err(StoreError::Catalogue(CatalogueError::EpochDowngrade {
                seen: manifest.epoch,
                min_required: stored_floor,
            }));
        }
        self.set_repo_epoch(&manifest.repo, manifest.epoch)?;
        Ok(manifest)
    }

    /// Reads installed execution metadata for `program`.
    pub fn execution_metadata(&self, program: &str) -> Option<InstalledMeta> {
        if !valid_name(program) {
            return None;
        }
        let mp = meta_path_buf(program);
        let bytes = self.backend.read(mp.as_str()).ok()?;
        let text = core::str::from_utf8(&bytes).ok()?;
        InstalledMeta::parse(text).ok()
    }

    /// Reads the kept previous-version metadata for `program`, if any.
    pub fn previous_metadata(&self, program: &str) -> Option<InstalledMeta> {
        if !valid_name(program) {
            return None;
        }
        let mp = prev_meta_path_buf(program);
        let bytes = self.backend.read(mp.as_str()).ok()?;
        let text = core::str::from_utf8(&bytes).ok()?;
        InstalledMeta::parse(text).ok()
    }

    /// Lists every installed package's execution metadata (sorted by program name).
    pub fn list_installed(&self) -> Vec<InstalledMeta> {
        let mut paths: Vec<String> = self
            .backend
            .list_prefix("registry/")
            .unwrap_or_default()
            .into_iter()
            .filter(|p| {
                p.strip_prefix("registry/")
                    .and_then(|rest| rest.strip_suffix("/meta.txt"))
                    .is_some_and(|program| !program.contains('/') && valid_name(program))
            })
            .collect();
        paths.sort();
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            if let Ok(bytes) = self.backend.read(&p) {
                if let Ok(text) = core::str::from_utf8(&bytes) {
                    if let Ok(meta) = InstalledMeta::parse(text) {
                        out.push(meta);
                    }
                }
            }
        }
        out
    }

    /// Computes the sorted, deduplicated list of CAS digests pinned by ALL live registry records,
    /// rollback (`prev/meta.txt`) snapshots, and WAL backups, failing closed on any corrupt record.
    fn checked_live_cas_refs_sorted(&self) -> Result<Vec<Blake3Digest>, StoreError> {
        let reg_paths = self
            .backend
            .list_prefix("registry/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut live = Vec::with_capacity(reg_paths.len() * 4);
        for p in reg_paths {
            let Some(rest) = p.strip_prefix("registry/") else { continue };
            if !(rest.ends_with("/meta.txt") || rest.ends_with("/prev/meta.txt")) {
                continue;
            }
            let bytes = self
                .backend
                .read(&p)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
            let text = core::str::from_utf8(&bytes)
                .map_err(|_| StoreError::Backend(format!("non-UTF8 metadata at {p}")))?;
            InstalledMeta::collect_validated_refs(text, &mut live)?;
        }
        let wal_paths = self
            .backend
            .list_prefix("journal/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        for p in wal_paths {
            let Some(stem) = p.strip_prefix("journal/").and_then(|s| s.strip_suffix(".wal")) else {
                continue;
            };
            let tx_id = parse_canonical_u64(stem)
                .ok_or(StoreError::CorruptJournal { tx_id: 0 })?;
            let bytes = self
                .backend
                .read(&p)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
            let wal_tx_id = JournalRecord::collect_validated_backup_refs(tx_id, &bytes, &mut live)?;
            if wal_tx_id != tx_id {
                return Err(StoreError::CorruptJournal { tx_id });
            }
        }
        live.sort_unstable();
        live.dedup();
        Ok(live)
    }

    fn collect_installed_live_refs_sorted(&self) -> Vec<Blake3Digest> {
        let reg_paths = self.backend.list_prefix("registry/").unwrap_or_default();
        let mut live = Vec::with_capacity(reg_paths.len() * 4);
        for p in &reg_paths {
            let Some(rest) = p.strip_prefix("registry/") else {
                continue;
            };
            let Some(program) = rest.strip_suffix("/meta.txt") else {
                continue;
            };
            if program.contains('/') || !valid_name(program) {
                continue;
            }
            let Ok(bytes) = self.backend.read(p) else {
                continue;
            };
            let Ok(text) = core::str::from_utf8(&bytes) else {
                continue;
            };
            if InstalledMeta::collect_validated_refs(text, &mut live).is_ok() {
                let prev_path = prev_meta_path_buf(program);
                if let Ok(prev_bytes) = self.backend.read(prev_path.as_str()) {
                    if let Ok(prev_text) = core::str::from_utf8(&prev_bytes) {
                        let _ = InstalledMeta::collect_validated_refs(prev_text, &mut live);
                    }
                }
            }
        }
        live.sort_unstable();
        live.dedup();
        live
    }

    /// Computes the exact set of CAS digests pinned by ALL live registry records and
    /// rollback (`prev/meta.txt`) snapshots.
    pub fn live_cas_refs(&self) -> BTreeSet<Blake3Digest> {
        self.collect_installed_live_refs_sorted()
            .into_iter()
            .collect()
    }

    /// Reclaims every CAS blob under `cas/` not referenced by any live, `prev/`, or WAL backup record.
    /// Fails closed (deletes nothing) if any registry metadata or WAL record fails to read or parse.
    pub fn gc_orphans(&mut self) -> Result<GcReport, StoreError> {
        let live = self.checked_live_cas_refs_sorted()?;
        let paths = self
            .backend
            .list_prefix("cas/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut report = GcReport::default();
        for p in paths {
            let Some(hex_name) = p.strip_prefix("cas/") else {
                continue;
            };
            let len = self.backend.read(&p).map(|b| b.len() as u64).unwrap_or(0);
            let is_live =
                Blake3Digest::from_hex(hex_name).is_some_and(|d| live.binary_search(&d).is_ok());
            if is_live {
                report.remaining_blobs += 1;
                report.remaining_bytes = report.remaining_bytes.saturating_add(len);
            } else {
                self.backend
                    .remove(&p)
                    .map_err(|e| StoreError::Backend(e.to_string()))?;
                report.removed_blobs += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(len);
            }
        }
        Ok(report)
    }

    /// Returns `(total_cas_blobs, total_cas_bytes, orphan_cas_bytes)`.
    pub fn cas_usage(&self) -> (usize, u64, u64) {
        let live = self.collect_installed_live_refs_sorted();
        let paths = self.backend.list_prefix("cas/").unwrap_or_default();
        let mut count = 0usize;
        let mut total = 0u64;
        let mut orphan = 0u64;
        for p in paths {
            let Some(hex_name) = p.strip_prefix("cas/") else {
                continue;
            };
            let len = self.backend.read(&p).map(|b| b.len() as u64).unwrap_or(0);
            count += 1;
            total = total.saturating_add(len);
            if !Blake3Digest::from_hex(hex_name).is_some_and(|d| live.binary_search(&d).is_ok()) {
                orphan = orphan.saturating_add(len);
            }
        }
        (count, total, orphan)
    }

    /// Verifies a package against its signed [`CatalogueEntry`] AND monotonic epoch floors
    /// (`self.repo_epoch(repo)` and `entry.min_epoch`), stages all blobs in CAS, journals
    /// the transaction atomically BEFORE mutating live paths, extracts `bin/` + `data/`,
    /// and rolls back completely if any write fails.
    #[allow(clippy::too_many_arguments)]
    pub fn install_from_catalogue(
        &mut self,
        repo: &str,
        epoch: u64,
        entry: &CatalogueEntry,
        pkg_bytes: &[u8],
        icon_bytes: Option<&[u8]>,
        trusted_keys: &[[u8; 32]],
        allow_downgrade: bool,
        keep_previous: bool,
    ) -> Result<TxReceipt, StoreError> {
        if !valid_name(repo) {
            return Err(StoreError::Catalogue(CatalogueError::Malformed(
                "Repository name is invalid.",
            )));
        }
        let stored_floor = self.repo_epoch(repo);
        let min_required = stored_floor.max(entry.min_epoch);
        if epoch < min_required {
            return Err(StoreError::Catalogue(CatalogueError::EpochDowngrade {
                seen: epoch,
                min_required,
            }));
        }
        let (layout, pkg_digest, signer) = verify_package_for_entry(pkg_bytes, entry, trusted_keys)
            .map_err(StoreError::Catalogue)?;
        let icon_digest = match (&entry.icon, icon_bytes) {
            (Some(asset), Some(bytes)) => Some((
                crate::catalogue::verify_asset_bytes(bytes, asset).map_err(StoreError::Catalogue)?,
                bytes,
            )),
            _ => None,
        };
        let receipt = self.install_verified_layout_inner(
            repo,
            epoch,
            &layout.manifest,
            &layout.entries,
            pkg_bytes,
            pkg_digest,
            signer,
            icon_digest,
            &entry.depends,
            allow_downgrade,
            keep_previous,
            true,
        )?;
        self.set_repo_epoch(repo, epoch)?;
        Ok(receipt)
    }

    /// Installs or upgrades a verified `.sexpkg` directly. Rejects reserved programs,
    /// repo takeovers, and downgrades.
    #[allow(clippy::too_many_arguments)]
    pub fn install_verified_layout(
        &mut self,
        repo: &str,
        epoch: u64,
        manifest: &Manifest,
        entries: &[crate::Entry],
        pkg_bytes: &[u8],
        pkg_digest: Blake3Digest,
        publisher: [u8; 32],
        icon_blob: Option<(Blake3Digest, &[u8])>,
        depends: &[String],
        allow_downgrade: bool,
        keep_previous: bool,
    ) -> Result<TxReceipt, StoreError> {
        self.install_verified_layout_inner(
            repo,
            epoch,
            manifest,
            entries,
            pkg_bytes,
            pkg_digest,
            publisher,
            icon_blob,
            depends,
            allow_downgrade,
            keep_previous,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn install_verified_layout_inner(
        &mut self,
        repo: &str,
        epoch: u64,
        manifest: &Manifest,
        entries: &[crate::Entry],
        pkg_bytes: &[u8],
        pkg_digest: Blake3Digest,
        publisher: [u8; 32],
        icon_blob: Option<(Blake3Digest, &[u8])>,
        depends: &[String],
        allow_downgrade: bool,
        keep_previous: bool,
        digests_preverified: bool,
    ) -> Result<TxReceipt, StoreError> {
        let program = manifest.program.as_str();
        if !valid_name(repo) || !valid_name(program) {
            return Err(StoreError::Catalogue(CatalogueError::Malformed(
                "Repository or program name is invalid.",
            )));
        }
        for e in entries {
            if let Target::Data(ref rel) = e.target {
                if !valid_rel(rel) {
                    return Err(StoreError::Catalogue(CatalogueError::Malformed(
                        "Package entry has an invalid relative path.",
                    )));
                }
            }
        }
        if RESERVED_PROGRAMS.contains(&program) {
            return Err(StoreError::ReservedProgram(program.to_string()));
        }
        let existing = self.execution_metadata(program);
        let bin_path = bin_path_buf(program);
        if existing.is_none() && self.backend.exists(bin_path.as_str()) {
            return Err(StoreError::AlreadyClaimed {
                path: bin_path.as_str().to_string(),
            });
        }
        for e in entries {
            if let Target::Data(ref rel) = e.target {
                let dp = data_path_buf(program, rel);
                let owned = existing.as_ref().is_some_and(|m| m.data_files.contains_key(rel));
                if !owned && self.backend.exists(dp.as_str()) {
                    return Err(StoreError::AlreadyClaimed {
                        path: dp.as_str().to_string(),
                    });
                }
            }
        }
        let kind = match check_app_upgrade(
            existing.as_ref().map(|e| e.name.as_str()),
            existing.as_ref().map(|e| e.repo.as_str()),
            existing.as_ref().map(|e| e.version),
            manifest,
            repo,
            allow_downgrade,
        )
        .map_err(StoreError::Catalogue)?
        {
            UpgradeKind::Install => TxKind::Install,
            UpgradeKind::Upgrade { .. } | UpgradeKind::Reinstall | UpgradeKind::Downgrade { .. } => {
                TxKind::Upgrade
            }
        };

        // Extract entry payloads and compute BLAKE3 digests strictly in memory first.
        let mut bin_bytes: &[u8] = &[];
        let mut bin_digest = Blake3Digest::default();
        let mut data_payloads: Vec<(&str, Blake3Digest, &[u8])> =
            Vec::with_capacity(entries.len().saturating_sub(1));
        for e in entries {
            let start = usize::try_from(e.offset)
                .map_err(|_| StoreError::Catalogue(CatalogueError::Package(crate::Error::TooLarge)))?;
            let size = usize::try_from(e.size)
                .map_err(|_| StoreError::Catalogue(CatalogueError::Package(crate::Error::TooLarge)))?;
            let end = start
                .checked_add(size)
                .ok_or_else(|| StoreError::Catalogue(CatalogueError::Package(crate::Error::Short)))?;
            let slice = pkg_bytes
                .get(start..end)
                .ok_or_else(|| StoreError::Catalogue(CatalogueError::Package(crate::Error::Short)))?;
            let d = blake3(slice);
            match &e.target {
                Target::Program => {
                    bin_bytes = slice;
                    bin_digest = d;
                }
                Target::Data(rel) => data_payloads.push((rel.as_str(), d, slice)),
            }
        }

        let tx_id = self.alloc_tx_id()?;
        let meta_path = meta_path_buf(program);
        let prev_meta_path = prev_meta_path_buf(program);

        // Pre-compute EVERY target path that will be touched before any live write.
        let will_write_prev = existing
            .as_ref()
            .is_some_and(|old| keep_previous && old.version != manifest.version);
        let mut touched_paths =
            Vec::with_capacity(data_payloads.len() + 2 + usize::from(will_write_prev));
        touched_paths.push(bin_path.as_str().to_string());
        for (rel, _, _) in &data_payloads {
            touched_paths.push(data_path_buf(program, rel).as_str().to_string());
        }
        if will_write_prev {
            touched_paths.push(prev_meta_path.as_str().to_string());
        }
        touched_paths.push(meta_path.as_str().to_string());

        let backup_cap = existing.as_ref().map_or(0, |m| m.data_files.len() + 3);
        let mut wal = JournalRecord {
            tx_id,
            kind,
            state: TxState::Prepared,
            program: program.to_string(),
            name: manifest.name.clone(),
            touched_paths,
            backup_files: Vec::with_capacity(backup_cap),
            added_blobs: Vec::with_capacity(data_payloads.len() + 3),
        };

        // Snapshot ALL existing live + prev files into CAS before persisting WAL.
        let mut dedup_reused = 0usize;
        let mut new_written = 0usize;
        let prep_res: Result<(), BackendError> = (|| {
            if let Some(old_meta) = &existing {
                Self::backup_existing(
                    &mut self.backend,
                    bin_path.as_str(),
                    &mut wal.backup_files,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
                for rel in old_meta.data_files.keys() {
                    let dp = data_path_buf(program, rel);
                    Self::backup_existing(
                        &mut self.backend,
                        dp.as_str(),
                        &mut wal.backup_files,
                        &mut wal.added_blobs,
                        &mut dedup_reused,
                        &mut new_written,
                    )?;
                }
                Self::backup_existing(
                    &mut self.backend,
                    meta_path.as_str(),
                    &mut wal.backup_files,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
                Self::backup_existing(
                    &mut self.backend,
                    prev_meta_path.as_str(),
                    &mut wal.backup_files,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            }
            if digests_preverified {
                Self::stage_cas_with_digest(
                    &mut self.backend,
                    pkg_digest,
                    pkg_bytes,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            } else {
                Self::stage_cas_if_absent(
                    &mut self.backend,
                    pkg_bytes,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            }
            Self::stage_cas_with_digest(
                &mut self.backend,
                bin_digest,
                bin_bytes,
                &mut wal.added_blobs,
                &mut dedup_reused,
                &mut new_written,
            )?;
            for (_, d, bytes) in &data_payloads {
                Self::stage_cas_with_digest(
                    &mut self.backend,
                    *d,
                    bytes,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            }
            if let Some((icon_d, bytes)) = icon_blob {
                if digests_preverified {
                    Self::stage_cas_with_digest(
                        &mut self.backend,
                        icon_d,
                        bytes,
                        &mut wal.added_blobs,
                        &mut dedup_reused,
                        &mut new_written,
                    )?;
                } else {
                    Self::stage_cas_if_absent(
                        &mut self.backend,
                        bytes,
                        &mut wal.added_blobs,
                        &mut dedup_reused,
                        &mut new_written,
                    )?;
                }
            }
            Ok(())
        })();
        if let Err(e) = prep_res {
            let _ = self.gc_orphans();
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: e.to_string(),
                rolled_back: true,
            });
        }

        // Persist complete Prepared WAL (backups + added_blobs + touched_paths) BEFORE live writes!
        self.write_wal(&wal)?;

        // Build new metadata record.
        let mut data_files = BTreeMap::new();
        for &(rel, d, _) in &data_payloads {
            data_files.insert(rel.to_string(), d);
        }
        let new_meta = InstalledMeta {
            name: manifest.name.clone(),
            program: program.to_string(),
            version: manifest.version,
            repo: repo.to_string(),
            publisher,
            grants: manifest.grants,
            license: manifest.license.clone(),
            summary: manifest.summary.clone(),
            icon_uri: icon_blob.map(|(d, _)| d.to_uri()),
            pkg_blake3: pkg_digest,
            bin_blake3: bin_digest,
            data_files,
            depends: depends.to_vec(),
            epoch,
        };

        // Materialize bin/ + data/ + prev/ + registry/ atomically; roll back on ANY error.
        let apply_res: Result<(), BackendError> = (|| {
            self.backend.write_atomic(bin_path.as_str(), bin_bytes)?;
            for (idx, &(_, _, bytes)) in data_payloads.iter().enumerate() {
                self.backend
                    .write_atomic(&wal.touched_paths[1 + idx], bytes)?;
            }
            if will_write_prev {
                if let Some(old_meta) = &existing {
                    self.backend
                        .write_atomic(prev_meta_path.as_str(), old_meta.to_text().as_bytes())?;
                }
            }
            self.backend
                .write_atomic(meta_path.as_str(), new_meta.to_text().as_bytes())?;
            Ok(())
        })();
        if let Err(err) = apply_res {
            let rolled_back = self.rollback_wal(&wal).is_ok();
            if rolled_back { let _ = self.gc_orphans(); }
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: err.to_string(),
                rolled_back,
            });
        }

        // Commit point: persist Committed marker BEFORE cleaning dropped files or deleting WAL so a
        // post-commit crash or WAL-unlink error never rolls back a committed install.
        wal.state = TxState::Committed;
        self.write_wal(&wal)?;

        if let Some(old_meta) = &existing {
            for old_rel in old_meta.data_files.keys() {
                if !new_meta.data_files.contains_key(old_rel) {
                    let dp = data_path_buf(program, old_rel);
                    let _ = self.backend.remove(dp.as_str());
                }
            }
            if !keep_previous {
                let _ = self.backend.remove(prev_meta_path.as_str());
            }
        }
        let wp = wal_path_buf(tx_id);
        let _ = self.backend.remove(wp.as_str());
        let gc = self.gc_orphans()?;
        Ok(TxReceipt {
            tx_id,
            kind,
            program: program.to_string(),
            name: manifest.name.clone(),
            version: manifest.version,
            previous_version: existing.map(|e| e.version),
            dedup_blobs_reused: dedup_reused,
            new_blobs_written: new_written,
            gc,
        })
    }

    /// Rolls back `program` to its recorded `prev/meta.txt` snapshot (verifying every CAS blob
    /// against its BLAKE3 digest before swapping, and persisting full backups + touched paths
    /// before touching any live path).
    pub fn rollback(&mut self, program: &str) -> Result<TxReceipt, StoreError> {
        let cur = self
            .execution_metadata(program)
            .ok_or_else(|| StoreError::NotInstalled(program.to_string()))?;
        let prev = self
            .previous_metadata(program)
            .ok_or_else(|| StoreError::NoPreviousVersion(program.to_string()))?;

        // Load and verify every blob of the previous snapshot before touching live paths.
        let prev_bin = self.read_verified_cas(&prev.bin_blake3)?;
        let mut prev_data: Vec<(&str, Vec<u8>)> = Vec::with_capacity(prev.data_files.len());
        for (rel, d) in &prev.data_files {
            prev_data.push((rel.as_str(), self.read_verified_cas(d)?));
        }

        for &(rel, _) in &prev_data {
            let dp = data_path_buf(program, rel);
            if !cur.data_files.contains_key(rel) && self.backend.exists(dp.as_str()) {
                return Err(StoreError::AlreadyClaimed {
                    path: dp.as_str().to_string(),
                });
            }
        }
        let tx_id = self.alloc_tx_id()?;
        let bin_path = bin_path_buf(program);
        let meta_path = meta_path_buf(program);
        let prev_meta_path = prev_meta_path_buf(program);

        let mut touched_paths = Vec::with_capacity(prev_data.len() + 3);
        touched_paths.push(bin_path.as_str().to_string());
        for &(rel, _) in &prev_data {
            touched_paths.push(data_path_buf(program, rel).as_str().to_string());
        }
        touched_paths.push(prev_meta_path.as_str().to_string());
        touched_paths.push(meta_path.as_str().to_string());

        let mut wal = JournalRecord {
            tx_id,
            kind: TxKind::Rollback,
            state: TxState::Prepared,
            program: program.to_string(),
            name: prev.name.clone(),
            touched_paths,
            backup_files: Vec::with_capacity(cur.data_files.len() + 3),
            added_blobs: Vec::new(),
        };
        let mut dedup_reused = 0usize;
        let mut new_written = 0usize;
        let prep_res: Result<(), BackendError> = (|| {
            Self::backup_existing(
                &mut self.backend,
                bin_path.as_str(),
                &mut wal.backup_files,
                &mut wal.added_blobs,
                &mut dedup_reused,
                &mut new_written,
            )?;
            for rel in cur.data_files.keys() {
                let dp = data_path_buf(program, rel);
                Self::backup_existing(
                    &mut self.backend,
                    dp.as_str(),
                    &mut wal.backup_files,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            }
            Self::backup_existing(
                &mut self.backend,
                meta_path.as_str(),
                &mut wal.backup_files,
                &mut wal.added_blobs,
                &mut dedup_reused,
                &mut new_written,
            )?;
            Self::backup_existing(
                &mut self.backend,
                prev_meta_path.as_str(),
                &mut wal.backup_files,
                &mut wal.added_blobs,
                &mut dedup_reused,
                &mut new_written,
            )?;
            Ok(())
        })();
        if let Err(e) = prep_res {
            let _ = self.gc_orphans();
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: e.to_string(),
                rolled_back: true,
            });
        }
        self.write_wal(&wal)?;

        let apply_res: Result<(), BackendError> = (|| {
            self.backend.write_atomic(bin_path.as_str(), &prev_bin)?;
            for (idx, (_, bytes)) in prev_data.iter().enumerate() {
                self.backend
                    .write_atomic(&wal.touched_paths[1 + idx], bytes)?;
            }
            self.backend
                .write_atomic(prev_meta_path.as_str(), cur.to_text().as_bytes())?;
            self.backend
                .write_atomic(meta_path.as_str(), prev.to_text().as_bytes())?;
            Ok(())
        })();
        if let Err(err) = apply_res {
            let rolled_back = self.rollback_wal(&wal).is_ok();
            if rolled_back { let _ = self.gc_orphans(); }
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: err.to_string(),
                rolled_back,
            });
        }

        wal.state = TxState::Committed;
        self.write_wal(&wal)?;

        for old_rel in cur.data_files.keys() {
            if !prev.data_files.contains_key(old_rel) {
                let dp = data_path_buf(program, old_rel);
                let _ = self.backend.remove(dp.as_str());
            }
        }
        let wp = wal_path_buf(tx_id);
        let _ = self.backend.remove(wp.as_str());
        let gc = self.gc_orphans()?;
        Ok(TxReceipt {
            tx_id,
            kind: TxKind::Rollback,
            program: program.to_string(),
            name: prev.name,
            version: prev.version,
            previous_version: Some(cur.version),
            dedup_blobs_reused: 1 + prev_data.len(),
            new_blobs_written: 0,
            gc,
        })
    }

    /// Atomically prunes `program`, deleting its binary, package-owned data files,
    /// live & `prev/` registry entries, and reclaiming every unreferenced CAS blob
    /// without touching sibling apps or user-saved files.
    pub fn prune(&mut self, name_or_program: &str) -> Result<TxReceipt, StoreError> {
        let meta = self
            .execution_metadata(name_or_program)
            .or_else(|| {
                self.list_installed()
                    .into_iter()
                    .find(|m| m.name == name_or_program)
            })
            .ok_or_else(|| StoreError::NotInstalled(name_or_program.to_string()))?;
        let program = meta.program.clone();
        let prev = self.previous_metadata(&program);
        let bin_path = bin_path_buf(&program);
        let meta_path = meta_path_buf(&program);
        let prev_meta_path = prev_meta_path_buf(&program);

        let mut touched_paths = Vec::with_capacity(
            meta.data_files.len() + prev.as_ref().map_or(0, |p| p.data_files.len() + 1) + 2,
        );
        touched_paths.push(bin_path.as_str().to_string());
        for rel in meta.data_files.keys() {
            touched_paths.push(data_path_buf(&program, rel).as_str().to_string());
        }
        if let Some(ref p) = prev {
            for rel in p.data_files.keys() {
                if !meta.data_files.contains_key(rel) {
                    touched_paths.push(data_path_buf(&program, rel).as_str().to_string());
                }
            }
            touched_paths.push(prev_meta_path.as_str().to_string());
        }
        touched_paths.push(meta_path.as_str().to_string());

        let tx_id = self.alloc_tx_id()?;
        let mut wal = JournalRecord {
            tx_id,
            kind: TxKind::Prune,
            state: TxState::Prepared,
            program: program.clone(),
            name: meta.name.clone(),
            backup_files: Vec::with_capacity(touched_paths.len()),
            touched_paths,
            added_blobs: Vec::new(),
        };
        let mut dedup_reused = 0usize;
        let mut new_written = 0usize;
        let prep_res: Result<(), BackendError> = (|| {
            for p in &wal.touched_paths {
                Self::backup_existing(
                    &mut self.backend,
                    p,
                    &mut wal.backup_files,
                    &mut wal.added_blobs,
                    &mut dedup_reused,
                    &mut new_written,
                )?;
            }
            Ok(())
        })();
        if let Err(e) = prep_res {
            let _ = self.gc_orphans();
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: e.to_string(),
                rolled_back: true,
            });
        }
        self.write_wal(&wal)?;

        // Remove every package-owned path; roll back from CAS backups if ANY remove fails!
        let remove_res: Result<(), BackendError> = (|| {
            for p in &wal.touched_paths {
                self.backend.remove(p)?;
            }
            Ok(())
        })();
        if let Err(err) = remove_res {
            let rolled_back = self.rollback_wal(&wal).is_ok();
            if rolled_back { let _ = self.gc_orphans(); }
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: err.to_string(),
                rolled_back,
            });
        }

        wal.state = TxState::Committed;
        self.write_wal(&wal)?;
        let wp = wal_path_buf(tx_id);
        let _ = self.backend.remove(wp.as_str());
        let gc = self.gc_orphans()?;
        Ok(TxReceipt {
            tx_id,
            kind: TxKind::Prune,
            program,
            name: meta.name,
            version: meta.version,
            previous_version: None,
            dedup_blobs_reused: dedup_reused,
            new_blobs_written: 0,
            gc,
        })
    }

    /// Scans `journal/` and rolls back any incomplete `Prepared`/`Applied` WAL records,
    /// cleans up already-`Committed` WAL files without rollback, and skips corrupt WALs
    /// so remaining valid transactions still recover cleanly.
    pub fn recover_pending(&mut self) -> Result<RecoveryReport, StoreError> {
        let paths = self
            .backend
            .list_prefix("journal/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut report = RecoveryReport::default();
        let mut pending: Vec<(u64, JournalRecord)> = Vec::new();
        for p in paths {
            let Some(stem) = p.strip_prefix("journal/").and_then(|s| s.strip_suffix(".wal")) else {
                continue;
            };
            let Some(tx_id) = parse_canonical_u64(stem) else {
                report.corrupt.push(0);
                continue;
            };
            let bytes = match self.backend.read(&p) {
                Ok(b) => b,
                Err(_) => {
                    report.corrupt.push(tx_id);
                    continue;
                }
            };
            let wal = match JournalRecord::decode(tx_id, &bytes) {
                Ok(w) if w.tx_id == tx_id => w,
                _ => {
                    report.corrupt.push(tx_id);
                    continue;
                }
            };
            if wal.tx_id >= self.next_tx_id {
                let next = wal.tx_id.saturating_add(1);
                let line = u64_line_buf(next);
                if self.backend.write_atomic(NEXT_TX_PATH, line.as_bytes()).is_ok() {
                    self.next_tx_id = next;
                }
            }
            match wal.state {
                TxState::Prepared | TxState::Applied => pending.push((wal.tx_id, wal)),
                TxState::Committed | TxState::RolledBack => {
                    if self.backend.remove(&p).is_ok() {
                        report.cleaned_committed += 1;
                    }
                }
            }
        }
        // Roll back newest incomplete transactions first to restore consistent overlapping state.
        pending.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, wal) in pending {
            match self.rollback_wal(&wal) {
                Ok(()) => report.recovered += 1,
                Err(e) => report.failed_rollbacks.push((wal.tx_id, e.to_string())),
            }
        }
        if report.failed_rollbacks.is_empty() && report.corrupt.is_empty() {
            let _ = self.gc_orphans()?;
        }
        Ok(report)
    }

    fn read_verified_cas(&self, digest: &Blake3Digest) -> Result<Vec<u8>, StoreError> {
        let cp = cas_path_buf(digest);
        let bytes = self
            .backend
            .read(cp.as_str())
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let actual = blake3(&bytes);
        if !crate::ct_eq_32(&actual.0, &digest.0) {
            return Err(StoreError::Catalogue(CatalogueError::Blake3Mismatch));
        }
        Ok(bytes)
    }

    fn write_wal(&mut self, wal: &JournalRecord) -> Result<(), StoreError> {
        let wp = wal_path_buf(wal.tx_id);
        self.backend
            .write_atomic(wp.as_str(), &wal.encode())
            .map_err(|e| StoreError::Backend(e.to_string()))
    }

    /// Restores all backed-up files from CAS (verifying BLAKE3 digests), removes
    /// touched paths that had no backup, and deletes the WAL ONLY when every restore
    /// and removal succeeded. Callers run orphan GC after all pending rollbacks finish.
    fn rollback_wal(&mut self, wal: &JournalRecord) -> Result<(), BackendError> {
        if wal.backup_files.is_empty() {
            for path in &wal.touched_paths {
                self.backend.remove(path)?;
            }
        } else {
            let mut restored = BTreeSet::new();
            for (path, digest) in &wal.backup_files {
                let cp = cas_path_buf(digest);
                let bytes = self.backend.read(cp.as_str())?;
                if !crate::ct_eq_32(&blake3(&bytes).0, &digest.0) {
                    return Err(BackendError::Io(format!(
                        "CAS backup digest mismatch for {path}"
                    )));
                }
                self.backend.write_atomic(path, &bytes)?;
                restored.insert(path.as_str());
            }
            for path in &wal.touched_paths {
                if !restored.contains(path.as_str()) {
                    self.backend.remove(path)?;
                }
            }
        }
        let wp = wal_path_buf(wal.tx_id);
        self.backend.remove(wp.as_str())?;
        Ok(())
    }
}
