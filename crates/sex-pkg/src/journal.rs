// SPDX-License-Identifier: GPL-3.0-only
//! Atomic transaction journal and refcounted BLAKE3 content-addressed store engine
//! (`install -> upgrade -> rollback -> prune -> orphan GC`).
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
//! - `epochs/<repo>` — monotonic anti-downgrade catalogue epoch floor per repository
//! - `trust/keys` — trusted Ed25519 publisher public keys (64-hex, one per line)

use crate::blake3_cas::{blake3, Blake3Digest};
use crate::catalogue::{
    check_app_upgrade, verify_catalogue, verify_package_for_entry, CatalogueEntry,
    CatalogueError, CatalogueManifest, TrustPolicy, UpgradeKind,
};
use crate::{valid_name, valid_rel, Manifest, Target, Version, GRANTS};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};

/// Programs reserved by SexOS; no third-party package may install over them.
pub const RESERVED_PROGRAMS: [&str; 6] =
    ["tatami", "settings", "tether", "spindle", "sexshop", "wink"];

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
    /// Writes `data` atomically (temp-write + rename on filesystem backends).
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
    NotInstalled(String),
    NoPreviousVersion(String),
    AlreadyClaimed { path: String },
    Backend(String),
    /// Extraction/materialization failed mid-transaction and rollback was executed.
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
            Self::NotInstalled(p) => write!(f, "package '{p}' is not installed"),
            Self::NoPreviousVersion(p) => write!(f, "no previous version recorded for '{p}'"),
            Self::AlreadyClaimed { path } => write!(f, "unmanaged file already exists at '{path}'"),
            Self::Backend(msg) => write!(f, "store backend error: {msg}"),
            Self::ExtractFailed { tx_id, reason, rolled_back } => {
                write!(f, "tx {tx_id} extract failed ({reason}); rolled_back={rolled_back}")
            }
            Self::CorruptJournal { tx_id } => write!(f, "corrupt journal record for tx {tx_id}"),
        }
    }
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
        let mut s = String::new();
        let _ = writeln!(s, "name={}", self.name);
        let _ = writeln!(s, "program={}", self.program);
        let _ = writeln!(s, "version={}", self.version);
        let _ = writeln!(s, "repo={}", self.repo);
        let _ = writeln!(s, "publisher={}", crate::hex(&self.publisher));
        let _ = writeln!(s, "grants={}", self.grant_words());
        if !self.license.is_empty() {
            let _ = writeln!(s, "license={}", self.license);
        }
        if !self.summary.is_empty() {
            let _ = writeln!(s, "summary={}", self.summary);
        }
        if let Some(icon) = &self.icon_uri {
            let _ = writeln!(s, "icon_uri={icon}");
        }
        if !self.depends.is_empty() {
            let _ = writeln!(s, "depends={}", self.depends.join(","));
        }
        let _ = writeln!(s, "epoch={}", self.epoch);
        let _ = writeln!(s, "pkg_blake3={}", self.pkg_blake3.to_uri());
        let _ = writeln!(s, "bin_blake3={}", self.bin_blake3.to_uri());
        for (rel, d) in &self.data_files {
            let _ = writeln!(s, "data={rel}={}", d.to_uri());
        }
        s
    }

    pub fn parse(text: &str) -> Result<Self, StoreError> {
        let mut name = None;
        let mut program = None;
        let mut version = None;
        let mut repo = None;
        let mut publisher = [0u8; 32];
        let mut grants = 0u32;
        let mut license = String::new();
        let mut summary = String::new();
        let mut icon_uri = None;
        let mut depends = Vec::new();
        let mut epoch = 0u64;
        let mut pkg_blake3 = None;
        let mut bin_blake3 = None;
        let mut data_files = BTreeMap::new();

        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| StoreError::Backend("malformed registry meta line".into()))?;
            match k {
                "name" if valid_name(v) => name = Some(v.to_string()),
                "program" if valid_name(v) => program = Some(v.to_string()),
                "version" => version = Version::parse(v),
                "repo" if valid_name(v) => repo = Some(v.to_string()),
                "publisher" => {
                    publisher = crate::unhex::<32>(v.as_bytes()).unwrap_or([0u8; 32]);
                }
                "grants" => {
                    for g in v.split(',').filter(|g| *g != "none" && !g.is_empty()) {
                        if let Some((bit, _)) = GRANTS.iter().find(|x| x.1 == g) {
                            grants |= *bit;
                        }
                    }
                }
                "license" => license = v.to_string(),
                "summary" => summary = v.to_string(),
                "icon_uri" => {
                    Blake3Digest::parse_uri(v)
                        .map_err(|_| StoreError::Backend("invalid icon_uri in registry".into()))?;
                    icon_uri = Some(v.to_string());
                }
                "depends" => {
                    depends = v
                        .split(',')
                        .filter(|d| valid_name(d))
                        .map(String::from)
                        .collect();
                }
                "epoch" => epoch = v.parse::<u64>().unwrap_or(0),
                "pkg_blake3" => {
                    pkg_blake3 = Some(
                        Blake3Digest::parse_uri(v)
                            .map_err(|_| StoreError::Backend("invalid pkg_blake3 in registry".into()))?,
                    );
                }
                "bin_blake3" => {
                    bin_blake3 = Some(
                        Blake3Digest::parse_uri(v)
                            .map_err(|_| StoreError::Backend("invalid bin_blake3 in registry".into()))?,
                    );
                }
                "data" => {
                    let (rel, uri) = v
                        .split_once('=')
                        .ok_or_else(|| StoreError::Backend("malformed data line in registry".into()))?;
                    if !valid_rel(rel) {
                        return Err(StoreError::Backend("unsafe relative path in registry".into()));
                    }
                    let d = Blake3Digest::parse_uri(uri)
                        .map_err(|_| StoreError::Backend("invalid data digest in registry".into()))?;
                    data_files.insert(rel.to_string(), d);
                }
                _ => {}
            }
        }
        Ok(Self {
            name: name.ok_or_else(|| StoreError::Backend("registry meta lacks name".into()))?,
            program: program.ok_or_else(|| StoreError::Backend("registry meta lacks program".into()))?,
            version: version.ok_or_else(|| StoreError::Backend("registry meta lacks version".into()))?,
            repo: repo.ok_or_else(|| StoreError::Backend("registry meta lacks repo".into()))?,
            publisher,
            grants,
            license,
            summary,
            icon_uri,
            pkg_blake3: pkg_blake3.ok_or_else(|| StoreError::Backend("registry meta lacks pkg_blake3".into()))?,
            bin_blake3: bin_blake3.ok_or_else(|| StoreError::Backend("registry meta lacks bin_blake3".into()))?,
            data_files,
            depends,
            epoch,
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
    /// Relative paths created/overwritten by this transaction (removed on rollback if no backup).
    pub touched_paths: Vec<String>,
    /// Relative path -> backup CAS digest for files overwritten by this transaction.
    pub backup_files: Vec<(String, Blake3Digest)>,
    /// CAS blobs newly created by this transaction (reclaimed on rollback if unreferenced).
    pub added_blobs: Vec<Blake3Digest>,
}

impl JournalRecord {
    fn body_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "tx_id={}", self.tx_id);
        let _ = writeln!(s, "kind={}", self.kind.as_str());
        let _ = writeln!(s, "state={}", self.state.as_str());
        let _ = writeln!(s, "program={}", self.program);
        let _ = writeln!(s, "name={}", self.name);
        for p in &self.touched_paths {
            let _ = writeln!(s, "touch={p}");
        }
        for (p, d) in &self.backup_files {
            let _ = writeln!(s, "backup={p}={}", d.to_hex());
        }
        for d in &self.added_blobs {
            let _ = writeln!(s, "blob={}", d.to_hex());
        }
        s
    }

    pub fn encode(&self) -> Vec<u8> {
        let body = self.body_text();
        let digest = blake3(body.as_bytes()).to_hex();
        format!("{body}checksum={digest}\n").into_bytes()
    }

    pub fn decode(tx_id_hint: u64, bytes: &[u8]) -> Result<Self, StoreError> {
        let text = core::str::from_utf8(bytes).map_err(|_| StoreError::CorruptJournal { tx_id: tx_id_hint })?;
        let Some((body, tail)) = text.rsplit_once("checksum=") else {
            return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
        };
        let expected_hex = tail.trim();
        let actual_hex = blake3(body.as_bytes()).to_hex();
        if expected_hex != actual_hex {
            return Err(StoreError::CorruptJournal { tx_id: tx_id_hint });
        }
        let mut tx_id = None;
        let mut kind = None;
        let mut state = None;
        let mut program = None;
        let mut name = None;
        let mut touched_paths = Vec::new();
        let mut backup_files = Vec::new();
        let mut added_blobs = Vec::new();
        for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line.split_once('=').ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
            match k {
                "tx_id" => tx_id = v.parse::<u64>().ok(),
                "kind" => kind = TxKind::parse(v),
                "state" => state = TxState::parse(v),
                "program" if valid_name(v) => program = Some(v.to_string()),
                "name" if valid_name(v) => name = Some(v.to_string()),
                "touch" => touched_paths.push(v.to_string()),
                "backup" => {
                    let (p, h) = v.split_once('=').ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    let d = Blake3Digest::from_hex(h).ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
                    backup_files.push((p.to_string(), d));
                }
                "blob" => {
                    let d = Blake3Digest::from_hex(v).ok_or(StoreError::CorruptJournal { tx_id: tx_id_hint })?;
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

/// Summary of a completed install/upgrade/rollback transaction.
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
        let max_existing = backend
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
            next_tx_id: max_existing.saturating_add(1),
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

    fn alloc_tx_id(&mut self) -> u64 {
        let id = self.next_tx_id;
        self.next_tx_id = self.next_tx_id.saturating_add(1);
        id
    }

    fn cas_path(d: &Blake3Digest) -> String {
        format!("cas/{}", d.to_hex())
    }

    fn meta_path(program: &str) -> String {
        format!("registry/{program}/meta.txt")
    }

    fn prev_meta_path(program: &str) -> String {
        format!("registry/{program}/prev/meta.txt")
    }

    fn wal_path(tx_id: u64) -> String {
        format!("journal/{tx_id}.wal")
    }

    fn epoch_path(repo: &str) -> String {
        format!("epochs/{repo}")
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
        let mut out = String::from("# SexOS trusted Ed25519 publisher keys\n");
        for k in keys {
            let _ = writeln!(out, "{}", crate::hex(&k));
        }
        self.backend
            .write_atomic("trust/keys", out.as_bytes())
            .map_err(|e| StoreError::Backend(e.to_string()))
    }

    /// Reads the monotonic minimum epoch recorded for `repo` (0 if unseen).
    pub fn repo_epoch(&self, repo: &str) -> u64 {
        self.backend
            .read(&Self::epoch_path(repo))
            .ok()
            .and_then(|b| core::str::from_utf8(&b).ok().and_then(|s| s.trim().parse::<u64>().ok()))
            .unwrap_or(0)
    }

    fn set_repo_epoch(&mut self, repo: &str, epoch: u64) -> Result<(), StoreError> {
        let prev = self.repo_epoch(repo);
        if epoch > prev {
            self.backend
                .write_atomic(&Self::epoch_path(repo), format!("{epoch}\n").as_bytes())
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
        // Check persisted floor if expected_repo is known before accepting.
        if let Some(ref repo) = policy.expected_repo {
            policy.min_epoch = policy.min_epoch.max(self.repo_epoch(repo));
        }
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
        let bytes = self.backend.read(&Self::meta_path(program)).ok()?;
        let text = core::str::from_utf8(&bytes).ok()?;
        InstalledMeta::parse(text).ok()
    }

    /// Reads the kept previous-version metadata for `program`, if any.
    pub fn previous_metadata(&self, program: &str) -> Option<InstalledMeta> {
        if !valid_name(program) {
            return None;
        }
        let bytes = self.backend.read(&Self::prev_meta_path(program)).ok()?;
        let text = core::str::from_utf8(&bytes).ok()?;
        InstalledMeta::parse(text).ok()
    }

    /// Lists every installed package's execution metadata (sorted by program name).
    pub fn list_installed(&self) -> Vec<InstalledMeta> {
        let mut paths = self.backend.list_prefix("registry/").unwrap_or_default();
        paths.sort();
        let mut out = Vec::new();
        for p in paths {
            if let Some(rest) = p.strip_prefix("registry/") {
                if let Some(program) = rest.strip_suffix("/meta.txt") {
                    if !program.contains('/') {
                        if let Some(meta) = self.execution_metadata(program) {
                            out.push(meta);
                        }
                    }
                }
            }
        }
        out
    }

    /// Computes the exact set of CAS digests pinned by ALL live registry records and
    /// rollback (`prev/meta.txt`) snapshots.
    pub fn live_cas_refs(&self) -> BTreeSet<Blake3Digest> {
        let mut live = BTreeSet::new();
        for meta in self.list_installed() {
            live.extend(meta.referenced_digests());
            if let Some(prev) = self.previous_metadata(&meta.program) {
                live.extend(prev.referenced_digests());
            }
        }
        live
    }

    /// Reclaims every CAS blob under `cas/` not referenced by any live or `prev/` record.
    pub fn gc_orphans(&mut self) -> Result<GcReport, StoreError> {
        let live = self.live_cas_refs();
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
            let is_live = Blake3Digest::from_hex(hex_name).is_some_and(|d| live.contains(&d));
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
        let live = self.live_cas_refs();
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
            if !Blake3Digest::from_hex(hex_name).is_some_and(|d| live.contains(&d)) {
                orphan = orphan.saturating_add(len);
            }
        }
        (count, total, orphan)
    }

    /// Verifies a package against its signed [`CatalogueEntry`], stages all blobs in CAS,
    /// journals the transaction atomically, extracts `bin/` + `data/`, and rolls back
    /// completely (preserving sibling apps and user files) if any write fails.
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
        let (layout, pkg_digest, signer) = verify_package_for_entry(pkg_bytes, entry, trusted_keys)
            .map_err(StoreError::Catalogue)?;
        let icon_digest = match (&entry.icon, icon_bytes) {
            (Some(asset), Some(bytes)) => {
                Some((
                    crate::catalogue::verify_asset_bytes(bytes, asset).map_err(StoreError::Catalogue)?,
                    bytes,
                ))
            }
            _ => None,
        };
        self.install_verified_layout(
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
        )
    }

    /// Installs or upgrades a verified `.sexpkg` directly (when already verified against
    /// trusted keys). Rejects reserved programs, repo takeovers, and downgrades.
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
        let program = manifest.program.as_str();
        if RESERVED_PROGRAMS.contains(&program) {
            return Err(StoreError::ReservedProgram(program.to_string()));
        }
        let existing = self.execution_metadata(program);
        if existing.is_none() && self.backend.exists(&format!("bin/{program}")) {
            return Err(StoreError::AlreadyClaimed {
                path: format!("bin/{program}"),
            });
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

        // Extract entry payloads and compute BLAKE3 digests strictly in memory before any write.
        let mut bin_bytes: &[u8] = &[];
        let mut bin_digest = Blake3Digest::default();
        let mut data_payloads: Vec<(String, Blake3Digest, &[u8])> = Vec::new();
        for e in entries {
            let start = e.offset as usize;
            let end = start + e.size as usize;
            let slice = pkg_bytes
                .get(start..end)
                .ok_or_else(|| StoreError::Catalogue(CatalogueError::Package(crate::Error::Short)))?;
            let d = blake3(slice);
            match &e.target {
                Target::Program => {
                    bin_bytes = slice;
                    bin_digest = d;
                }
                Target::Data(rel) => data_payloads.push((rel.clone(), d, slice)),
            }
        }

        // Build complete transaction journal and stage blobs in CAS.
        let tx_id = self.alloc_tx_id();
        let mut wal = JournalRecord {
            tx_id,
            kind,
            state: TxState::Prepared,
            program: program.to_string(),
            name: manifest.name.clone(),
            touched_paths: Vec::new(),
            backup_files: Vec::new(),
            added_blobs: Vec::new(),
        };

        // Snapshot existing files into CAS as rollback backups (deduplicated against existing CAS!).
        let bin_path = format!("bin/{program}");
        let mut dedup_reused = 0usize;
        let mut new_written = 0usize;
        if let Some(old_meta) = &existing {
            if let Ok(old_bin) = self.backend.read(&bin_path) {
                let d = blake3(&old_bin);
                let cp = Self::cas_path(&d);
                if !self.backend.exists(&cp) {
                    self.backend
                        .write_atomic(&cp, &old_bin)
                        .map_err(|e| StoreError::Backend(e.to_string()))?;
                    wal.added_blobs.push(d);
                    new_written += 1;
                }
                wal.backup_files.push((bin_path.clone(), d));
            }
            for rel in old_meta.data_files.keys() {
                let dp = format!("data/{program}/{rel}");
                if let Ok(old_data) = self.backend.read(&dp) {
                    let d = blake3(&old_data);
                    let cp = Self::cas_path(&d);
                    if !self.backend.exists(&cp) {
                        self.backend
                            .write_atomic(&cp, &old_data)
                            .map_err(|e| StoreError::Backend(e.to_string()))?;
                        wal.added_blobs.push(d);
                        new_written += 1;
                    }
                    wal.backup_files.push((dp, d));
                }
            }
            let mp = Self::meta_path(program);
            if let Ok(old_reg) = self.backend.read(&mp) {
                let d = blake3(&old_reg);
                let cp = Self::cas_path(&d);
                if !self.backend.exists(&cp) {
                    self.backend
                        .write_atomic(&cp, &old_reg)
                        .map_err(|e| StoreError::Backend(e.to_string()))?;
                    wal.added_blobs.push(d);
                    new_written += 1;
                }
                wal.backup_files.push((mp, d));
            }
        }

        // Persist Prepared WAL before touching live store paths.
        self.write_wal(&wal)?;

        // Stage package archive, bin, data, and optional icon blobs into CAS.
        let mut stage_blob = |d: Blake3Digest, bytes: &[u8]| -> Result<(), StoreError> {
            let cp = Self::cas_path(&d);
            if self.backend.exists(&cp) {
                dedup_reused += 1;
                return Ok(());
            }
            if let Err(e) = self.backend.write_atomic(&cp, bytes) {
                return Err(StoreError::Backend(e.to_string()));
            }
            wal.added_blobs.push(d);
            new_written += 1;
            Ok(())
        };

        let stage_res: Result<(), StoreError> = (|| {
            stage_blob(pkg_digest, pkg_bytes)?;
            stage_blob(bin_digest, bin_bytes)?;
            for (_, d, bytes) in &data_payloads {
                stage_blob(*d, bytes)?;
            }
            if let Some((icon_d, bytes)) = icon_blob {
                stage_blob(icon_d, bytes)?;
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            self.rollback_wal(&wal);
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: e.to_string(),
                rolled_back: true,
            });
        }
        // Record staged blobs in WAL before materializing bin/data/registry.
        self.write_wal(&wal)?;

        // Build new metadata record.
        let mut data_files = BTreeMap::new();
        for (rel, d, _) in &data_payloads {
            data_files.insert(rel.clone(), *d);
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

        // Materialize bin/ + data/ + registry/ atomically; on ANY error roll back completely.
        let apply_res: Result<(), BackendError> = (|| {
            wal.touched_paths.push(bin_path.clone());
            self.backend.write_atomic(&bin_path, bin_bytes)?;
            for (rel, _, bytes) in &data_payloads {
                let dp = format!("data/{program}/{rel}");
                wal.touched_paths.push(dp.clone());
                self.backend.write_atomic(&dp, bytes)?;
            }
            if let Some(old_meta) = &existing {
                if keep_previous && old_meta.version != manifest.version {
                    let prev_p = Self::prev_meta_path(program);
                    wal.touched_paths.push(prev_p.clone());
                    self.backend
                        .write_atomic(&prev_p, old_meta.to_text().as_bytes())?;
                }
            }
            let mp = Self::meta_path(program);
            wal.touched_paths.push(mp.clone());
            self.backend
                .write_atomic(&mp, new_meta.to_text().as_bytes())?;
            Ok(())
        })();

        if let Err(err) = apply_res {
            self.rollback_wal(&wal);
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: err.to_string(),
                rolled_back: true,
            });
        }

        // Remove package-owned data files that were dropped in the new version (never user files).
        if let Some(old_meta) = &existing {
            for old_rel in old_meta.data_files.keys() {
                if !new_meta.data_files.contains_key(old_rel) {
                    let _ = self.backend.remove(&format!("data/{program}/{old_rel}"));
                }
            }
            if !keep_previous {
                let _ = self.backend.remove(&Self::prev_meta_path(program));
            }
        }

        // Clean up active WAL and collect unreferenced CAS blobs (e.g. old version when keep_previous=false).
        let _ = self.backend.remove(&Self::wal_path(tx_id));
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
    /// against its BLAKE3 digest before swapping).
    pub fn rollback(&mut self, program: &str) -> Result<TxReceipt, StoreError> {
        let cur = self
            .execution_metadata(program)
            .ok_or_else(|| StoreError::NotInstalled(program.to_string()))?;
        let prev = self
            .previous_metadata(program)
            .ok_or_else(|| StoreError::NoPreviousVersion(program.to_string()))?;

        // Load and verify every blob of the previous snapshot before touching live paths.
        let prev_bin = self.read_verified_cas(&prev.bin_blake3)?;
        let mut prev_data: Vec<(String, Vec<u8>)> = Vec::new();
        for (rel, d) in &prev.data_files {
            prev_data.push((rel.clone(), self.read_verified_cas(d)?));
        }

        let tx_id = self.alloc_tx_id();
        let mut wal = JournalRecord {
            tx_id,
            kind: TxKind::Rollback,
            state: TxState::Prepared,
            program: program.to_string(),
            name: prev.name.clone(),
            touched_paths: Vec::new(),
            backup_files: Vec::new(),
            added_blobs: Vec::new(),
        };
        let bin_path = format!("bin/{program}");
        wal.backup_files.push((bin_path.clone(), cur.bin_blake3));
        for (rel, d) in &cur.data_files {
            wal.backup_files.push((format!("data/{program}/{rel}"), *d));
        }
        self.write_wal(&wal)?;

        let apply_res: Result<(), BackendError> = (|| {
            wal.touched_paths.push(bin_path.clone());
            self.backend.write_atomic(&bin_path, &prev_bin)?;
            for (rel, bytes) in &prev_data {
                let dp = format!("data/{program}/{rel}");
                wal.touched_paths.push(dp.clone());
                self.backend.write_atomic(&dp, bytes)?;
            }
            self.backend
                .write_atomic(&Self::prev_meta_path(program), cur.to_text().as_bytes())?;
            self.backend
                .write_atomic(&Self::meta_path(program), prev.to_text().as_bytes())?;
            Ok(())
        })();
        if let Err(err) = apply_res {
            self.rollback_wal(&wal);
            return Err(StoreError::ExtractFailed {
                tx_id,
                reason: err.to_string(),
                rolled_back: true,
            });
        }
        for old_rel in cur.data_files.keys() {
            if !prev.data_files.contains_key(old_rel) {
                let _ = self.backend.remove(&format!("data/{program}/{old_rel}"));
            }
        }
        let _ = self.backend.remove(&Self::wal_path(tx_id));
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
        let tx_id = self.alloc_tx_id();
        let meta_bytes = meta.to_text().into_bytes();
        let meta_digest = blake3(&meta_bytes);
        let meta_cas = Self::cas_path(&meta_digest);
        if !self.backend.exists(&meta_cas) {
            self.backend
                .write_atomic(&meta_cas, &meta_bytes)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
        }
        let mut backup_files = alloc::vec![
            (format!("bin/{program}"), meta.bin_blake3),
            (Self::meta_path(&program), meta_digest),
        ];
        for (rel, d) in &meta.data_files {
            backup_files.push((format!("data/{program}/{rel}"), *d));
        }
        let mut added_blobs = alloc::vec![meta_digest];
        if let Some(prev) = self.previous_metadata(&program) {
            let prev_bytes = prev.to_text().into_bytes();
            let prev_digest = blake3(&prev_bytes);
            let prev_cas = Self::cas_path(&prev_digest);
            if !self.backend.exists(&prev_cas) {
                self.backend
                    .write_atomic(&prev_cas, &prev_bytes)
                    .map_err(|e| StoreError::Backend(e.to_string()))?;
            }
            backup_files.push((Self::prev_meta_path(&program), prev_digest));
            added_blobs.push(prev_digest);
        }
        let wal = JournalRecord {
            tx_id,
            kind: TxKind::Prune,
            state: TxState::Prepared,
            program: program.clone(),
            name: meta.name.clone(),
            touched_paths: alloc::vec![format!("bin/{program}"), Self::meta_path(&program)],
            backup_files,
            added_blobs,
        };
        self.write_wal(&wal)?;

        self.backend
            .remove(&format!("bin/{program}"))
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        for rel in meta.data_files.keys() {
            let _ = self.backend.remove(&format!("data/{program}/{rel}"));
        }
        if let Some(prev) = self.previous_metadata(&program) {
            for rel in prev.data_files.keys() {
                let _ = self.backend.remove(&format!("data/{program}/{rel}"));
            }
            let _ = self.backend.remove(&Self::prev_meta_path(&program));
        }
        let _ = self.backend.remove(&Self::meta_path(&program));
        let _ = self.backend.remove(&Self::wal_path(tx_id));

        let gc = self.gc_orphans()?;
        Ok(TxReceipt {
            tx_id,
            kind: TxKind::Prune,
            program,
            name: meta.name,
            version: meta.version,
            previous_version: None,
            dedup_blobs_reused: 0,
            new_blobs_written: 0,
            gc,
        })
    }

    /// Scans `journal/` and rolls back any incomplete `Prepared`/`Applied` WAL records.
    pub fn recover_pending(&mut self) -> Result<usize, StoreError> {
        let paths = self
            .backend
            .list_prefix("journal/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut recovered = 0usize;
        for p in paths {
            let Some(stem) = p.strip_prefix("journal/").and_then(|s| s.strip_suffix(".wal")) else {
                continue;
            };
            let tx_id = stem.parse::<u64>().unwrap_or(0);
            let bytes = self
                .backend
                .read(&p)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
            let wal = JournalRecord::decode(tx_id, &bytes)?;
            if matches!(wal.state, TxState::Prepared | TxState::Applied) {
                self.rollback_wal(&wal);
                recovered += 1;
            } else {
                let _ = self.backend.remove(&p);
            }
        }
        let _ = self.gc_orphans()?;
        Ok(recovered)
    }

    fn read_verified_cas(&self, digest: &Blake3Digest) -> Result<Vec<u8>, StoreError> {
        let bytes = self
            .backend
            .read(&Self::cas_path(digest))
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let actual = blake3(&bytes);
        if actual != *digest {
            return Err(StoreError::Catalogue(CatalogueError::Blake3Mismatch));
        }
        Ok(bytes)
    }

    fn write_wal(&mut self, wal: &JournalRecord) -> Result<(), StoreError> {
        self.backend
            .write_atomic(&Self::wal_path(wal.tx_id), &wal.encode())
            .map_err(|e| StoreError::Backend(e.to_string()))
    }

    fn rollback_wal(&mut self, wal: &JournalRecord) {
        // Restore overwritten files from CAS backups first.
        let mut restored = BTreeSet::new();
        for (path, digest) in &wal.backup_files {
            if let Ok(bytes) = self.backend.read(&Self::cas_path(digest)) {
                if blake3(&bytes) == *digest {
                    let _ = self.backend.write_atomic(path, &bytes);
                    restored.insert(path.as_str());
                }
            }
        }
        // Remove newly created files that had no backup.
        for path in &wal.touched_paths {
            if !restored.contains(path.as_str()) {
                let _ = self.backend.remove(path);
            }
        }
        // Remove WAL and reclaim any newly staged CAS blobs not referenced by live records.
        let _ = self.backend.remove(&Self::wal_path(wal.tx_id));
        let _ = self.gc_orphans();
    }
}
