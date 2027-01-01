// SPDX-License-Identifier: GPL-3.0-only
//! Content-addressed multi-mirror package registry, deterministic SemVer lockfile
//! resolver, and offline air-gapped bundle exporter/importer for SexOS (`sex-pkg`).
//!
//! Designed for `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`:
//! - **Pure-Rust FIPS 180-4 SHA-256** verification for every fetched package blob.
//! - **Prioritized Multi-Mirror Failover (`RegistryMirrorPool`)** with automatic
//!   failover on timeout/transport failure and immediate quarantine of tampered mirrors.
//! - **Deterministic SemVer Constraint Solver (`SemVer`, `VersionReq`, `PackageManifest`,
//!   `ResolvedLockfile`)** supporting `^`, `~`, `>=`, `=`, `<`, `<=`, `>`, backtracking
//!   for diamond dependencies, conflict diagnostics, and dependency cycle detection.
//! - **Offline Air-Gapped Bundle (`AirGapBundle`)** for self-contained, integrity-verified
//!   export and import on disconnected SexOS nodes (ready for `graft`, `prune`, and `hotswap`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256
// ============================================================================

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone, Debug)]
pub struct Sha256Hasher(sha2::Sha256);

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    /// Initializes a new FIPS 180-4 SHA-256 hasher.
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::new())
    }

    /// Feeds `data` into the hasher.
    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    /// Finalizes the digest and returns the 32-byte SHA-256 hash.
    pub fn finalize(self) -> [u8; 32] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

/// Computes the pure-Rust FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// Encodes `bytes` as lowercase hexadecimal.
pub fn hex_encode(bytes: &[u8]) -> String {
    crate::hex(bytes)
}

/// Decodes a fixed-size hexadecimal string into `[u8; N]`.
pub fn hex_decode<const N: usize>(s: &str) -> Option<[u8; N]> {
    crate::unhex::<N>(s.as_bytes())
}

// ============================================================================
// Multi-Mirror Prioritized Failover & Quarantine
// ============================================================================

/// Why a mirror was placed in quarantine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuarantineReason {
    /// Mirror served a blob whose SHA-256 digest did not match the signed manifest digest.
    DigestMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    /// Mirror was manually quarantined by the operator.
    Manual,
}

/// Current operational health state of a [`MirrorEndpoint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirrorStatus {
    Healthy,
    Degraded { consecutive_failures: u32 },
    Quarantined { reason: QuarantineReason },
}

/// A single package registry mirror endpoint with priority and health telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorEndpoint {
    pub id: String,
    pub base_url: String,
    /// Lower numeric priority is tried first (e.g. `0` = primary, `10` = secondary).
    pub priority: u16,
    pub region: String,
    pub status: MirrorStatus,
    pub bytes_fetched: u64,
    pub verified_fetches: u64,
    pub timeout_count: u32,
    pub hash_mismatch_count: u32,
}

impl MirrorEndpoint {
    /// Creates a healthy mirror endpoint with the given identifier, base URL, and priority.
    pub fn new(id: impl Into<String>, base_url: impl Into<String>, priority: u16) -> Self {
        Self {
            id: id.into(),
            base_url: base_url.into(),
            priority,
            region: String::from("global"),
            status: MirrorStatus::Healthy,
            bytes_fetched: 0,
            verified_fetches: 0,
            timeout_count: 0,
            hash_mismatch_count: 0,
        }
    }

    /// Sets the geographic or network region label for this mirror.
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = region.into();
        self
    }

    /// Returns `true` if this mirror has been quarantined due to tamper or operator action.
    pub fn is_quarantined(&self) -> bool {
        matches!(self.status, MirrorStatus::Quarantined { .. })
    }

    /// Returns `true` if this mirror is eligible for blob fetch attempts.
    pub fn is_available(&self) -> bool {
        !self.is_quarantined()
    }
}

/// Transport-layer error returned by a mirror fetch callback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirrorFetchError {
    Timeout,
    NotFound,
    Transport(String),
}

/// Outcome of a single mirror fetch attempt recorded in [`VerifiedBlob`] or [`MirrorPoolError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirrorAttemptOutcome {
    Verified,
    TimedOut,
    NotFound,
    TransportError(String),
    DigestMismatch { actual: [u8; 32] },
}

/// Audit trail entry for a single mirror fetch attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorAttempt {
    pub mirror_id: String,
    pub outcome: MirrorAttemptOutcome,
}

/// A downloaded and SHA-256-verified artifact blob together with its failover audit trail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedBlob {
    pub digest: [u8; 32],
    pub mirror_id: String,
    pub payload: Vec<u8>,
    pub attempts: Vec<MirrorAttempt>,
}

/// Errors returned by [`RegistryMirrorPool::fetch_verified_blob`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirrorPoolError {
    NoMirrorsConfigured,
    AllMirrorsQuarantined,
    AllMirrorsExhausted { attempts: Vec<MirrorAttempt> },
}

/// Prioritized pool of content-addressed package registry mirrors with automatic
/// SHA-256 verification, failover, and tamper quarantine.
#[derive(Clone, Debug, Default)]
pub struct RegistryMirrorPool {
    mirrors: Vec<MirrorEndpoint>,
}

impl RegistryMirrorPool {
    /// Creates an empty mirror pool.
    pub fn new() -> Self {
        Self {
            mirrors: Vec::new(),
        }
    }

    /// Registers a mirror endpoint, maintaining deterministic `(priority, id)` order.
    ///
    /// If a mirror with the same `id` already exists, it is replaced.
    pub fn add_mirror(&mut self, endpoint: MirrorEndpoint) {
        if let Some(pos) = self.mirrors.iter().position(|m| m.id == endpoint.id) {
            self.mirrors.remove(pos);
        }
        let idx = self
            .mirrors
            .binary_search_by(|m| {
                m.priority
                    .cmp(&endpoint.priority)
                    .then_with(|| m.id.cmp(&endpoint.id))
            })
            .unwrap_or_else(|i| i);
        self.mirrors.insert(idx, endpoint);
    }

    /// Removes a mirror by `id`, returning it if present.
    pub fn prune_mirror(&mut self, id: &str) -> Option<MirrorEndpoint> {
        let pos = self.mirrors.iter().position(|m| m.id == id)?;
        Some(self.mirrors.remove(pos))
    }

    /// Returns all mirrors in deterministic priority order.
    pub fn mirrors(&self) -> &[MirrorEndpoint] {
        &self.mirrors
    }

    /// Looks up a mirror by `id`.
    pub fn get(&self, id: &str) -> Option<&MirrorEndpoint> {
        self.mirrors.iter().find(|m| m.id == id)
    }

    /// Returns all currently quarantined mirrors.
    pub fn quarantined_mirrors(&self) -> Vec<&MirrorEndpoint> {
        self.mirrors.iter().filter(|m| m.is_quarantined()).collect()
    }

    /// Manually quarantines a mirror by `id`. Returns `true` if found.
    pub fn quarantine_mirror(&mut self, id: &str, reason: QuarantineReason) -> bool {
        if let Some(m) = self.mirrors.iter_mut().find(|m| m.id == id) {
            m.status = MirrorStatus::Quarantined { reason };
            true
        } else {
            false
        }
    }

    /// Rehabilitates a quarantined mirror back to [`MirrorStatus::Healthy`] after operator
    /// verification or mirror `hotswap`. Returns `true` if found.
    pub fn rehabilitate_mirror(&mut self, id: &str) -> bool {
        if let Some(m) = self.mirrors.iter_mut().find(|m| m.id == id) {
            m.status = MirrorStatus::Healthy;
            true
        } else {
            false
        }
    }

    /// Fetches `artifact_path` from mirrors in priority order, verifying the pure-Rust
    /// FIPS 180-4 SHA-256 digest of every candidate payload against `expected_digest`.
    ///
    /// - On timeout, not-found, or transport error: marks the mirror degraded and fails over
    ///   to the next available mirror.
    /// - On SHA-256 digest mismatch: **immediately quarantines** the tampered mirror and
    ///   automatically fails over to the next available mirror.
    pub fn fetch_verified_blob<F>(
        &mut self,
        artifact_path: &str,
        expected_digest: [u8; 32],
        mut fetcher: F,
    ) -> Result<VerifiedBlob, MirrorPoolError>
    where
        F: FnMut(&MirrorEndpoint, &str) -> Result<Vec<u8>, MirrorFetchError>,
    {
        if self.mirrors.is_empty() {
            return Err(MirrorPoolError::NoMirrorsConfigured);
        }

        let mut saw_available = false;
        let mut attempts = Vec::new();

        for mirror in &mut self.mirrors {
            if mirror.is_quarantined() {
                continue;
            }
            if !saw_available {
                saw_available = true;
                attempts.reserve(1);
            }

            match fetcher(mirror, artifact_path) {
                Ok(payload) => {
                    let actual = sha256(&payload);
                    if crate::ct_eq_32(&actual, &expected_digest) {
                        mirror.status = MirrorStatus::Healthy;
                        mirror.verified_fetches += 1;
                        mirror.bytes_fetched =
                            mirror.bytes_fetched.saturating_add(payload.len() as u64);
                        let mirror_id = mirror.id.clone();
                        attempts.push(MirrorAttempt {
                            mirror_id: mirror_id.clone(),
                            outcome: MirrorAttemptOutcome::Verified,
                        });
                        return Ok(VerifiedBlob {
                            digest: expected_digest,
                            mirror_id,
                            payload,
                            attempts,
                        });
                    }

                    // Tampered or corrupted artifact: quarantine this mirror immediately.
                    mirror.hash_mismatch_count += 1;
                    mirror.status = MirrorStatus::Quarantined {
                        reason: QuarantineReason::DigestMismatch {
                            expected: expected_digest,
                            actual,
                        },
                    };
                    attempts.push(MirrorAttempt {
                        mirror_id: mirror.id.clone(),
                        outcome: MirrorAttemptOutcome::DigestMismatch { actual },
                    });
                }
                Err(MirrorFetchError::Timeout) => {
                    mirror.timeout_count += 1;
                    degrade_mirror(mirror);
                    attempts.push(MirrorAttempt {
                        mirror_id: mirror.id.clone(),
                        outcome: MirrorAttemptOutcome::TimedOut,
                    });
                }
                Err(MirrorFetchError::NotFound) => {
                    degrade_mirror(mirror);
                    attempts.push(MirrorAttempt {
                        mirror_id: mirror.id.clone(),
                        outcome: MirrorAttemptOutcome::NotFound,
                    });
                }
                Err(MirrorFetchError::Transport(msg)) => {
                    degrade_mirror(mirror);
                    attempts.push(MirrorAttempt {
                        mirror_id: mirror.id.clone(),
                        outcome: MirrorAttemptOutcome::TransportError(msg),
                    });
                }
            }
        }

        if !saw_available {
            return Err(MirrorPoolError::AllMirrorsQuarantined);
        }

        Err(MirrorPoolError::AllMirrorsExhausted { attempts })
    }
}

#[inline]
fn degrade_mirror(mirror: &mut MirrorEndpoint) {
    let prev = match mirror.status {
        MirrorStatus::Degraded {
            consecutive_failures,
        } => consecutive_failures,
        _ => 0,
    };
    mirror.status = MirrorStatus::Degraded {
        consecutive_failures: prev.saturating_add(1),
    };
}

// ============================================================================
// Deterministic SemVer & Version Constraints
// ============================================================================

/// Error returned while parsing a [`SemVer`] or [`VersionReq`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SemVerError {
    Empty,
    InvalidFormat(String),
    InvalidNumber(String),
    UnknownOperator(String),
}

/// Semantic version (`major.minor.patch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl SemVer {
    /// Constructs a `SemVer` from `(major, minor, patch)`.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parses a strict `major.minor.patch` semantic version string.
    pub fn parse(input: &str) -> Result<Self, SemVerError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(SemVerError::Empty);
        }
        let mut parts = s.split('.');
        let major_s = parts
            .next()
            .ok_or_else(|| SemVerError::InvalidFormat(s.to_string()))?;
        let minor_s = parts
            .next()
            .ok_or_else(|| SemVerError::InvalidFormat(s.to_string()))?;
        let patch_s = parts
            .next()
            .ok_or_else(|| SemVerError::InvalidFormat(s.to_string()))?;
        if parts.next().is_some() {
            return Err(SemVerError::InvalidFormat(s.to_string()));
        }
        Ok(Self {
            major: parse_u32_strict(major_s)?,
            minor: parse_u32_strict(minor_s)?,
            patch: parse_u32_strict(patch_s)?,
        })
    }
}

fn parse_u32_strict(s: &str) -> Result<u32, SemVerError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(SemVerError::InvalidNumber(s.to_string()));
    }
    let mut acc = 0u32;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return Err(SemVerError::InvalidNumber(s.to_string()));
        }
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(d as u32))
            .ok_or_else(|| SemVerError::InvalidNumber(s.to_string()))?;
    }
    Ok(acc)
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Comparison operator for a single SemVer comparator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComparatorOp {
    Caret,
    Tilde,
    GreaterEq,
    Exact,
    Less,
    LessEq,
    Greater,
}

impl ComparatorOp {
    pub fn as_str(self) -> &'static str {
        match self {
            ComparatorOp::Caret => "^",
            ComparatorOp::Tilde => "~",
            ComparatorOp::GreaterEq => ">=",
            ComparatorOp::Exact => "=",
            ComparatorOp::Less => "<",
            ComparatorOp::LessEq => "<=",
            ComparatorOp::Greater => ">",
        }
    }
}

/// A single SemVer constraint predicate (e.g. `^1.2.3`, `~0.4.1`, `>=2.0.0`, `=1.0.0`, `<3.0.0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Comparator {
    pub op: ComparatorOp,
    pub version: SemVer,
}

impl Comparator {
    /// Parses a single comparator string. Bare versions (e.g. `"1.2.3"`) default to `^1.2.3`.
    pub fn parse(input: &str) -> Result<Self, SemVerError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(SemVerError::Empty);
        }

        let (op, rest) = if let Some(r) = s.strip_prefix(">=") {
            (ComparatorOp::GreaterEq, r)
        } else if let Some(r) = s.strip_prefix("<=") {
            (ComparatorOp::LessEq, r)
        } else if let Some(r) = s.strip_prefix('^') {
            (ComparatorOp::Caret, r)
        } else if let Some(r) = s.strip_prefix('~') {
            (ComparatorOp::Tilde, r)
        } else if let Some(r) = s.strip_prefix('=') {
            (ComparatorOp::Exact, r)
        } else if let Some(r) = s.strip_prefix('<') {
            (ComparatorOp::Less, r)
        } else if let Some(r) = s.strip_prefix('>') {
            (ComparatorOp::Greater, r)
        } else if s.as_bytes()[0].is_ascii_digit() {
            (ComparatorOp::Caret, s)
        } else {
            return Err(SemVerError::UnknownOperator(s.to_string()));
        };

        let version = SemVer::parse(rest.trim())?;
        Ok(Self { op, version })
    }

    /// Evaluates whether `candidate` satisfies this comparator.
    pub fn matches(&self, candidate: SemVer) -> bool {
        let v = self.version;
        match self.op {
            ComparatorOp::Caret => {
                if candidate < v {
                    return false;
                }
                if v.major > 0 {
                    candidate.major == v.major
                } else if v.minor > 0 {
                    candidate.major == 0 && candidate.minor == v.minor
                } else {
                    candidate.major == 0 && candidate.minor == 0 && candidate.patch == v.patch
                }
            }
            ComparatorOp::Tilde => {
                candidate >= v && candidate.major == v.major && candidate.minor == v.minor
            }
            ComparatorOp::GreaterEq => candidate >= v,
            ComparatorOp::Exact => candidate == v,
            ComparatorOp::Less => candidate < v,
            ComparatorOp::LessEq => candidate <= v,
            ComparatorOp::Greater => candidate > v,
        }
    }
}

impl fmt::Display for Comparator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.op.as_str(), self.version)
    }
}

/// Conjunction of one or more SemVer [`Comparator`]s (e.g. `">=1.2.0, <2.0.0"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VersionReq {
    pub comparators: Vec<Comparator>,
}

impl VersionReq {
    /// Parses a comma-separated SemVer requirement expression.
    pub fn parse(input: &str) -> Result<Self, SemVerError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(SemVerError::Empty);
        }
        let cap = 1 + s.bytes().filter(|&b| b == b',').count();
        let mut comparators = Vec::with_capacity(cap);
        for part in s.split(',') {
            comparators.push(Comparator::parse(part)?);
        }
        Ok(Self { comparators })
    }

    /// Returns `true` if `candidate` satisfies every comparator in this requirement.
    pub fn matches(&self, candidate: SemVer) -> bool {
        self.comparators.iter().all(|c| c.matches(candidate))
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, comp) in self.comparators.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{comp}")?;
        }
        Ok(())
    }
}

// ============================================================================
// Package Manifests, Deterministic Dependency Resolver & ResolvedLockfile
// ============================================================================

/// A dependency requirement declared by a root request or a [`PackageManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DependencySpec {
    pub name: String,
    pub req: VersionReq,
}

impl DependencySpec {
    pub fn new(name: impl Into<String>, req: VersionReq) -> Self {
        Self {
            name: name.into(),
            req,
        }
    }

    /// Convenience constructor parsing `req_str` into a [`VersionReq`].
    pub fn parse(name: impl Into<String>, req_str: &str) -> Result<Self, SemVerError> {
        Ok(Self {
            name: name.into(),
            req: VersionReq::parse(req_str)?,
        })
    }
}

/// Signed registry metadata for a specific package version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageManifest {
    pub name: String,
    pub version: SemVer,
    /// Expected SHA-256 digest of the signed `.sexpkg` artifact blob.
    pub sha256: [u8; 32],
    /// Relative path on registry mirrors (e.g. `"packages/silk-shell-1.2.0.sexpkg"`).
    pub artifact_path: String,
    pub dependencies: Vec<DependencySpec>,
    pub yanked: bool,
}

impl PackageManifest {
    /// Creates a non-yanked package manifest with default artifact path `"packages/<name>-<version>.sexpkg"`.
    pub fn new(name: impl Into<String>, version: SemVer, sha256: [u8; 32]) -> Self {
        let name = name.into();
        let artifact_path = format!("packages/{name}-{version}.sexpkg");
        Self {
            name,
            version,
            sha256,
            artifact_path,
            dependencies: Vec::new(),
            yanked: false,
        }
    }

    pub fn with_artifact_path(mut self, path: impl Into<String>) -> Self {
        self.artifact_path = path.into();
        self
    }

    pub fn with_dep(mut self, dep: DependencySpec) -> Self {
        self.dependencies.push(dep);
        self
    }

    pub fn with_yanked(mut self, yanked: bool) -> Self {
        self.yanked = yanked;
        self
    }
}

/// A single resolved and SHA-256-pinned package entry inside [`ResolvedLockfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockedPackage {
    pub name: String,
    pub version: SemVer,
    pub sha256: [u8; 32],
    pub artifact_path: String,
    /// Direct dependencies resolved to exact versions, sorted by package name.
    pub dependencies: Vec<(String, SemVer)>,
}

/// Domain separator for canonical lockfile integrity digests.
pub const LOCKFILE_DOMAIN: &[u8] = b"SexPkg resolved-lockfile v1\0";

/// Deterministic, content-addressed lockfile produced by [`RegistryIndex::resolve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedLockfile {
    pub schema_version: u32,
    /// Canonically sorted by `(name, version)`.
    pub packages: Vec<LockedPackage>,
    /// Canonical SHA-256 digest over `schema_version` and every locked package entry.
    pub lockfile_sha256: [u8; 32],
}

impl ResolvedLockfile {
    /// Constructs a canonically sorted lockfile and computes its `lockfile_sha256`.
    pub fn from_packages(mut packages: Vec<LockedPackage>) -> Self {
        for pkg in &mut packages {
            pkg.dependencies
                .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
        packages.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.version.cmp(&b.version)));
        let lockfile_sha256 = compute_lockfile_digest(1, &packages);
        Self {
            schema_version: 1,
            packages,
            lockfile_sha256,
        }
    }

    /// Verifies that `lockfile_sha256` matches the current package entries.
    pub fn verify_integrity(&self) -> bool {
        let computed = compute_lockfile_digest(self.schema_version, &self.packages);
        crate::ct_eq_32(&computed, &self.lockfile_sha256)
    }

    /// Looks up a resolved package by name.
    pub fn get(&self, name: &str) -> Option<&LockedPackage> {
        self.packages.iter().find(|p| p.name == name)
    }

    /// Renders a deterministic human-readable lockfile representation.
    pub fn to_canonical_text(&self) -> String {
        let mut out = String::with_capacity(128 + self.packages.len() * 192);
        let _ = writeln!(out, "schema_version={}", self.schema_version);
        out.push_str("lockfile_sha256=");
        crate::push_hex_32(&mut out, &self.lockfile_sha256);
        out.push('\n');
        for pkg in &self.packages {
            out.push_str("\n[[package]]\nname=");
            out.push_str(&pkg.name);
            let _ = write!(out, "\nversion={}\nsha256=", pkg.version);
            crate::push_hex_32(&mut out, &pkg.sha256);
            out.push_str("\nartifact_path=");
            out.push_str(&pkg.artifact_path);
            out.push('\n');
            for (dep_name, dep_ver) in &pkg.dependencies {
                let _ = writeln!(out, "dep={dep_name}@{dep_ver}");
            }
        }
        out
    }
}

fn hash_len_prefixed(h: &mut Sha256Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn compute_lockfile_digest(schema_version: u32, packages: &[LockedPackage]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(LOCKFILE_DOMAIN);
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&schema_version.to_le_bytes());
    hdr[4..12].copy_from_slice(&(packages.len() as u64).to_le_bytes());
    h.update(&hdr);
    for pkg in packages {
        hash_len_prefixed(&mut h, pkg.name.as_bytes());
        let mut ver_sha = [0u8; 44];
        ver_sha[0..4].copy_from_slice(&pkg.version.major.to_le_bytes());
        ver_sha[4..8].copy_from_slice(&pkg.version.minor.to_le_bytes());
        ver_sha[8..12].copy_from_slice(&pkg.version.patch.to_le_bytes());
        ver_sha[12..44].copy_from_slice(&pkg.sha256);
        h.update(&ver_sha);
        hash_len_prefixed(&mut h, pkg.artifact_path.as_bytes());
        h.update(&(pkg.dependencies.len() as u64).to_le_bytes());
        for (dep_name, dep_ver) in &pkg.dependencies {
            hash_len_prefixed(&mut h, dep_name.as_bytes());
            let mut dv = [0u8; 12];
            dv[0..4].copy_from_slice(&dep_ver.major.to_le_bytes());
            dv[4..8].copy_from_slice(&dep_ver.minor.to_le_bytes());
            dv[8..12].copy_from_slice(&dep_ver.patch.to_le_bytes());
            h.update(&dv);
        }
    }
    h.finalize()
}

/// Errors produced by deterministic SemVer dependency resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveError {
    /// Referenced package does not exist in the registry index.
    MissingPackage { name: String, required_by: String },
    /// No non-yanked version satisfies the declared constraint.
    NoMatchingVersion {
        name: String,
        req: String,
        required_by: String,
    },
    /// Multiple packages impose mutually incompatible constraints on `name`.
    DiamondConflict {
        name: String,
        constraints: Vec<(String, String)>,
    },
    /// Dependency graph contains a cycle (e.g. `["a", "b", "a"]`).
    CycleDetected { cycle: Vec<String> },
}

/// In-memory package registry index supporting deterministic SemVer resolution.
#[derive(Clone, Debug, Default)]
pub struct RegistryIndex {
    packages: BTreeMap<String, Vec<PackageManifest>>,
}

impl RegistryIndex {
    /// Creates an empty registry index.
    pub fn new() -> Self {
        Self {
            packages: BTreeMap::new(),
        }
    }

    /// Registers a [`PackageManifest`] in the index.
    ///
    /// Versions for each package are kept canonically sorted in descending order
    /// (highest SemVer first) so resolution is strictly deterministic.
    pub fn publish(&mut self, manifest: PackageManifest) {
        if let Some(entry) = self.packages.get_mut(&manifest.name) {
            if let Some(last) = entry.last() {
                if manifest.version < last.version {
                    entry.push(manifest);
                    return;
                }
            }
            match entry.binary_search_by(|m| manifest.version.cmp(&m.version)) {
                Ok(pos) => entry[pos] = manifest,
                Err(pos) => entry.insert(pos, manifest),
            }
        } else {
            let name = manifest.name.clone();
            self.packages.insert(name, alloc::vec![manifest]);
        }
    }

    /// Resolves `roots` into a deterministic, acyclic, SHA-256-pinned [`ResolvedLockfile`].
    pub fn resolve(&self, roots: &[DependencySpec]) -> Result<ResolvedLockfile, ResolveError> {
        self.resolve_inner(roots)
    }

    fn resolve_inner<'a>(&'a self, roots: &'a [DependencySpec]) -> Result<ResolvedLockfile, ResolveError> {
        if roots.is_empty() {
            return Ok(ResolvedLockfile::from_packages(Vec::new()));
        }

        let init_cap = roots.len().max(8);
        let mut state = LazySolverState {
            index: self,
            name_to_id: BTreeMap::new(),
            pkg_names: Vec::with_capacity(init_cap),
            pkg_manifests: Vec::with_capacity(init_cap),
            selected: Vec::with_capacity(init_cap),
            active_interval: Vec::with_capacity(init_cap),
            constraint_count: Vec::with_capacity(init_cap),
            version_checked_count: Vec::with_capacity(init_cap),
            trail: Vec::with_capacity(init_cap * 2),
            compiled_deps: Vec::with_capacity(init_cap * 4),
            dfs_order: Vec::new(),
            dfs_state: Vec::new(),
            dfs_stack: Vec::new(),
            best_error: None,
        };

        for root in roots {
            let pkg_id = state.intern(root.name.as_str());
            let iv = VersionInterval::from_req(&root.req);
            state.push_constraint(pkg_id, iv, ConstraintSource::Root, &root.req);
        }

        if state.solve() {
            let mut locked = Vec::with_capacity(state.pkg_names.len());
            for (pkg_id, opt_m) in state.selected.iter().enumerate() {
                let Some(manifest) = *opt_m else {
                    continue;
                };
                let mut resolved_deps = Vec::with_capacity(manifest.dependencies.len());
                for dep in &manifest.dependencies {
                    if let Some(&dep_id) = state.name_to_id.get(dep.name.as_str()) {
                        if let Some(dep_manifest) = state.selected[dep_id] {
                            resolved_deps.push((dep.name.clone(), dep_manifest.version));
                        }
                    }
                }
                locked.push(LockedPackage {
                    name: state.pkg_names[pkg_id].to_string(),
                    version: manifest.version,
                    sha256: manifest.sha256,
                    artifact_path: manifest.artifact_path.clone(),
                    dependencies: resolved_deps,
                });
            }
            return Ok(ResolvedLockfile::from_packages(locked));
        }

        Err(state.best_error.unwrap_or_else(|| ResolveError::NoMatchingVersion {
            name: String::from("unknown"),
            req: String::new(),
            required_by: String::from("root"),
        }))
    }
}

/// Closed inclusive SemVer interval `[lo, hi]`. Empty iff `lo > hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VersionInterval {
    lo: SemVer,
    hi: SemVer,
}

impl VersionInterval {
    const MIN: SemVer = SemVer::new(0, 0, 0);
    const MAX: SemVer = SemVer::new(u32::MAX, u32::MAX, u32::MAX);
    const ALL: Self = Self {
        lo: Self::MIN,
        hi: Self::MAX,
    };
    const EMPTY: Self = Self {
        lo: Self::MAX,
        hi: Self::MIN,
    };

    #[inline]
    fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    #[inline]
    fn contains(self, v: SemVer) -> bool {
        v >= self.lo && v <= self.hi
    }

    #[inline]
    fn intersect(self, other: Self) -> Self {
        Self {
            lo: if self.lo >= other.lo { self.lo } else { other.lo },
            hi: if self.hi <= other.hi { self.hi } else { other.hi },
        }
    }

    #[inline]
    fn next_semver(v: SemVer) -> Option<SemVer> {
        if v.patch < u32::MAX {
            Some(SemVer::new(v.major, v.minor, v.patch + 1))
        } else if v.minor < u32::MAX {
            Some(SemVer::new(v.major, v.minor + 1, 0))
        } else if v.major < u32::MAX {
            Some(SemVer::new(v.major + 1, 0, 0))
        } else {
            None
        }
    }

    #[inline]
    fn prev_semver(v: SemVer) -> Option<SemVer> {
        if v.patch > 0 {
            Some(SemVer::new(v.major, v.minor, v.patch - 1))
        } else if v.minor > 0 {
            Some(SemVer::new(v.major, v.minor - 1, u32::MAX))
        } else if v.major > 0 {
            Some(SemVer::new(v.major - 1, u32::MAX, u32::MAX))
        } else {
            None
        }
    }

    #[inline]
    fn from_comparator(c: &Comparator) -> Self {
        let v = c.version;
        match c.op {
            ComparatorOp::Caret => {
                if v.major > 0 {
                    Self {
                        lo: v,
                        hi: SemVer::new(v.major, u32::MAX, u32::MAX),
                    }
                } else if v.minor > 0 {
                    Self {
                        lo: v,
                        hi: SemVer::new(0, v.minor, u32::MAX),
                    }
                } else {
                    Self { lo: v, hi: v }
                }
            }
            ComparatorOp::Tilde => Self {
                lo: v,
                hi: SemVer::new(v.major, v.minor, u32::MAX),
            },
            ComparatorOp::GreaterEq => Self {
                lo: v,
                hi: Self::MAX,
            },
            ComparatorOp::Exact => Self { lo: v, hi: v },
            ComparatorOp::Less => match Self::prev_semver(v) {
                Some(hi) => Self { lo: Self::MIN, hi },
                None => Self::EMPTY,
            },
            ComparatorOp::LessEq => Self {
                lo: Self::MIN,
                hi: v,
            },
            ComparatorOp::Greater => match Self::next_semver(v) {
                Some(lo) => Self { lo, hi: Self::MAX },
                None => Self::EMPTY,
            },
        }
    }

    #[inline]
    fn from_req(req: &VersionReq) -> Self {
        let mut iv = Self::ALL;
        for c in &req.comparators {
            iv = iv.intersect(Self::from_comparator(c));
        }
        iv
    }
}

struct TrailEntry<'a> {
    pkg_id: usize,
    prev_interval: VersionInterval,
    source: ConstraintSource<'a>,
    req: &'a VersionReq,
}

struct CompiledDep<'a> {
    dep_id: usize,
    interval: VersionInterval,
    req: &'a VersionReq,
}

struct LazySolverState<'a> {
    index: &'a RegistryIndex,
    name_to_id: BTreeMap<&'a str, usize>,
    pkg_names: Vec<&'a str>,
    /// `None` if package does not exist in `index.packages`, else descending slice of manifests.
    pkg_manifests: Vec<Option<&'a [PackageManifest]>>,
    selected: Vec<Option<&'a PackageManifest>>,
    active_interval: Vec<VersionInterval>,
    constraint_count: Vec<u32>,
    version_checked_count: Vec<u32>,
    trail: Vec<TrailEntry<'a>>,
    /// Scratch stack of compiled dependencies for active recursion frames.
    compiled_deps: Vec<CompiledDep<'a>>,
    dfs_order: Vec<usize>,
    dfs_state: Vec<u8>,
    dfs_stack: Vec<usize>,
    best_error: Option<ResolveError>,
}

impl<'a> LazySolverState<'a> {
    #[inline]
    fn intern(&mut self, name: &'a str) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.pkg_names.len();
        self.name_to_id.insert(name, id);
        self.pkg_names.push(name);
        self.pkg_manifests
            .push(self.index.packages.get(name).map(Vec::as_slice));
        self.selected.push(None);
        self.active_interval.push(VersionInterval::ALL);
        self.constraint_count.push(0);
        self.version_checked_count.push(0);
        id
    }

    #[inline]
    fn next_unresolved_lex(&self) -> Option<usize> {
        let mut best: Option<(usize, &str)> = None;
        for (id, (&c_count, sel)) in self
            .constraint_count
            .iter()
            .zip(self.selected.iter())
            .enumerate()
        {
            if c_count > 0 && sel.is_none() {
                let name = self.pkg_names[id];
                if best.is_none_or(|(_, best_name)| name < best_name) {
                    best = Some((id, name));
                }
            }
        }
        best.map(|(id, _)| id)
    }

    #[inline]
    fn push_constraint(
        &mut self,
        pkg_id: usize,
        interval: VersionInterval,
        source: ConstraintSource<'a>,
        req: &'a VersionReq,
    ) {
        let prev_interval = self.active_interval[pkg_id];
        self.trail.push(TrailEntry {
            pkg_id,
            prev_interval,
            source,
            req,
        });
        self.active_interval[pkg_id] = prev_interval.intersect(interval);
        self.constraint_count[pkg_id] += 1;
    }

    #[inline]
    fn pop_constraints_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            if let Some(entry) = self.trail.pop() {
                self.active_interval[entry.pkg_id] = entry.prev_interval;
                self.constraint_count[entry.pkg_id] -= 1;
            }
        }
    }

    fn collect_constraint_pairs(&self, pkg_id: usize) -> Vec<(String, String)> {
        let mut pairs = Vec::with_capacity(self.constraint_count[pkg_id] as usize + 1);
        for entry in &self.trail {
            if entry.pkg_id == pkg_id {
                pairs.push((entry.source.to_label(), entry.req.to_string()));
            }
        }
        pairs
    }

    fn first_constraint_for(&self, pkg_id: usize) -> Option<(ConstraintSource<'a>, &'a VersionReq)> {
        self.trail
            .iter()
            .find(|e| e.pkg_id == pkg_id)
            .map(|e| (e.source, e.req))
    }

    fn solve(&mut self) -> bool {
        let Some(pkg_id) = self.next_unresolved_lex() else {
            if let Some(cycle) = self.detect_cycle() {
                record_error(&mut self.best_error, ResolveError::CycleDetected { cycle });
                return false;
            }
            return true;
        };

        let Some(available) = self.pkg_manifests[pkg_id] else {
            if error_rank(self.best_error.as_ref()) < 2 {
                let required_by = self
                    .first_constraint_for(pkg_id)
                    .map(|(src, _)| src.to_label())
                    .unwrap_or_else(|| String::from("root"));
                self.best_error = Some(ResolveError::MissingPackage {
                    name: self.pkg_names[pkg_id].to_string(),
                    required_by,
                });
            }
            return false;
        };

        // O(log V) range lookup directly on descending `available` manifests via VersionInterval.
        let iv = self.active_interval[pkg_id];
        let (lo_idx, hi_idx) = if iv.is_empty() || available.is_empty() {
            (0usize, 0usize)
        } else {
            let lo = available.partition_point(|m| m.version > iv.hi);
            let hi = lo + available[lo..].partition_point(|m| m.version >= iv.lo);
            (lo, hi)
        };

        let mut saw_candidate = false;
        // Sound Version-Equivalence Pruning: remember up to 8 failed candidates whose
        // version was never inspected in their failed subtree; skip later candidates with
        // identical `(dep.name, dep.req)` slices without even compiling or recursing.
        let mut failed_unconstrained: [&'a [DependencySpec]; 8] = [&[]; 8];
        let mut failed_unconstrained_len = 0usize;

        for cand in &available[lo_idx..hi_idx] {
            if cand.yanked {
                continue;
            }
            saw_candidate = true;

            let cand_deps = cand.dependencies.as_slice();
            if failed_unconstrained_len > 0
                && failed_unconstrained[..failed_unconstrained_len]
                    .iter()
                    .any(|&prev_deps| prev_deps == cand_deps)
            {
                continue;
            }

            let source = ConstraintSource::Pkg(self.pkg_names[pkg_id], cand.version);
            let prev_checked = self.version_checked_count[pkg_id];
            let dep_mark = self.compiled_deps.len();

            // Lazily intern & compile only this candidate's dependencies while checking
            // immediate compatibility against already-selected packages.
            let mut compatible = true;
            for dep in cand_deps {
                let dep_id = self.intern(dep.name.as_str());
                let dep_iv = VersionInterval::from_req(&dep.req);
                if let Some(existing) = self.selected[dep_id] {
                    self.version_checked_count[dep_id] =
                        self.version_checked_count[dep_id].saturating_add(1);
                    if !dep_iv.contains(existing.version) {
                        if error_rank(self.best_error.as_ref()) < 3 {
                            let mut pairs = self.collect_constraint_pairs(dep_id);
                            pairs.push((source.to_label(), dep.req.to_string()));
                            pairs.sort();
                            self.best_error = Some(ResolveError::DiamondConflict {
                                name: dep.name.clone(),
                                constraints: pairs,
                            });
                        }
                        compatible = false;
                        break;
                    }
                }
                self.compiled_deps.push(CompiledDep {
                    dep_id,
                    interval: dep_iv,
                    req: &dep.req,
                });
            }

            if !compatible {
                self.compiled_deps.truncate(dep_mark);
                if self.version_checked_count[pkg_id] == prev_checked
                    && failed_unconstrained_len < failed_unconstrained.len()
                {
                    failed_unconstrained[failed_unconstrained_len] = cand_deps;
                    failed_unconstrained_len += 1;
                }
                continue;
            }

            // Tentatively select this candidate and push its compiled constraints onto the trail.
            self.selected[pkg_id] = Some(cand);
            let trail_mark = self.trail.len();
            let dep_end = self.compiled_deps.len();
            for i in dep_mark..dep_end {
                let dep_id = self.compiled_deps[i].dep_id;
                let dep_iv = self.compiled_deps[i].interval;
                let dep_req = self.compiled_deps[i].req;
                self.push_constraint(dep_id, dep_iv, source, dep_req);
            }
            self.compiled_deps.truncate(dep_mark);

            if self.solve() {
                return true;
            }

            // Backtrack: unwind trail and clear tentative selection.
            self.pop_constraints_to(trail_mark);
            self.selected[pkg_id] = None;

            if self.version_checked_count[pkg_id] == prev_checked
                && failed_unconstrained_len < failed_unconstrained.len()
            {
                failed_unconstrained[failed_unconstrained_len] = cand_deps;
                failed_unconstrained_len += 1;
            }
        }

        if !saw_candidate {
            let c_count = self.constraint_count[pkg_id];
            if c_count > 1 {
                if error_rank(self.best_error.as_ref()) < 3 {
                    let mut pairs = self.collect_constraint_pairs(pkg_id);
                    pairs.sort();
                    self.best_error = Some(ResolveError::DiamondConflict {
                        name: self.pkg_names[pkg_id].to_string(),
                        constraints: pairs,
                    });
                }
            } else if error_rank(self.best_error.as_ref()) < 1 {
                let (required_by, req_str) = self
                    .first_constraint_for(pkg_id)
                    .map(|(src, req)| (src.to_label(), req.to_string()))
                    .unwrap_or_else(|| (String::from("root"), String::new()));
                self.best_error = Some(ResolveError::NoMatchingVersion {
                    name: self.pkg_names[pkg_id].to_string(),
                    req: req_str,
                    required_by,
                });
            }
        }

        false
    }

    /// Deterministic DFS cycle detector over the currently selected packages in lexicographical order.
    fn detect_cycle(&mut self) -> Option<Vec<String>> {
        let n = self.pkg_names.len();
        self.dfs_order.clear();
        for (id, sel) in self.selected.iter().enumerate() {
            if sel.is_some() {
                self.dfs_order.push(id);
            }
        }
        let pkg_names = &self.pkg_names;
        self.dfs_order
            .sort_unstable_by(|&a, &b| pkg_names[a].cmp(pkg_names[b]));
        self.dfs_state.clear();
        self.dfs_state.resize(n, 0);
        self.dfs_stack.clear();

        for pos in 0..self.dfs_order.len() {
            let id = self.dfs_order[pos];
            if self.dfs_state[id] == 0 {
                if let Some(cycle) = self.dfs_visit(id) {
                    return Some(cycle);
                }
            }
        }
        None
    }

    fn dfs_visit(&mut self, id: usize) -> Option<Vec<String>> {
        self.dfs_state[id] = 1;
        self.dfs_stack.push(id);

        if let Some(manifest) = self.selected[id] {
            let deps_slice = &manifest.dependencies;
            if deps_slice.len() <= 1 || deps_slice.windows(2).all(|w| w[0].name <= w[1].name) {
                for dep in deps_slice {
                    if let Some(&dep_id) = self.name_to_id.get(dep.name.as_str()) {
                        if self.selected[dep_id].is_none() {
                            continue;
                        }
                        if self.dfs_state[dep_id] == 1 {
                            let start = self
                                .dfs_stack
                                .iter()
                                .position(|&k| k == dep_id)
                                .unwrap_or(0);
                            let mut cycle: Vec<String> = self.dfs_stack[start..]
                                .iter()
                                .map(|&k| self.pkg_names[k].to_string())
                                .collect();
                            cycle.push(self.pkg_names[dep_id].to_string());
                            return Some(cycle);
                        }
                        if self.dfs_state[dep_id] == 0 {
                            if let Some(cycle) = self.dfs_visit(dep_id) {
                                return Some(cycle);
                            }
                        }
                    }
                }
            } else {
                let mut dep_ids: Vec<usize> = deps_slice
                    .iter()
                    .filter_map(|d| self.name_to_id.get(d.name.as_str()).copied())
                    .filter(|&dep_id| self.selected[dep_id].is_some())
                    .collect();
                let pkg_names = &self.pkg_names;
                dep_ids.sort_unstable_by(|&a, &b| pkg_names[a].cmp(pkg_names[b]));
                for dep_id in dep_ids {
                    if self.dfs_state[dep_id] == 1 {
                        let start = self
                            .dfs_stack
                            .iter()
                            .position(|&k| k == dep_id)
                            .unwrap_or(0);
                        let mut cycle: Vec<String> = self.dfs_stack[start..]
                            .iter()
                            .map(|&k| self.pkg_names[k].to_string())
                            .collect();
                        cycle.push(self.pkg_names[dep_id].to_string());
                        return Some(cycle);
                    }
                    if self.dfs_state[dep_id] == 0 {
                        if let Some(cycle) = self.dfs_visit(dep_id) {
                            return Some(cycle);
                        }
                    }
                }
            }
        }

        self.dfs_stack.pop();
        self.dfs_state[id] = 2;
        None
    }
}

#[derive(Clone, Copy)]
enum ConstraintSource<'a> {
    Root,
    Pkg(&'a str, SemVer),
}

impl ConstraintSource<'_> {
    fn to_label(self) -> String {
        match self {
            Self::Root => String::from("root"),
            Self::Pkg(name, ver) => format!("{name}@{ver}"),
        }
    }
}

#[inline]
fn error_rank(err: Option<&ResolveError>) -> u8 {
    match err {
        None => 0,
        Some(ResolveError::NoMatchingVersion { .. }) => 1,
        Some(ResolveError::MissingPackage { .. }) => 2,
        Some(ResolveError::DiamondConflict { .. }) => 3,
        Some(ResolveError::CycleDetected { .. }) => 4,
    }
}

/// Keeps the most specific diagnostic error encountered during backtracking.
fn record_error(slot: &mut Option<ResolveError>, candidate: ResolveError) {
    if error_rank(Some(&candidate)) > error_rank(slot.as_ref()) {
        *slot = Some(candidate);
    }
}

// ============================================================================
// Offline Air-Gapped Bundle (AirGapBundle)
// ============================================================================

/// Magic header identifying an unsigned integrity-only SexOS air-gapped bundle.
pub const AIRGAP_MAGIC: [u8; 8] = *b"SEXAIR01";
/// Magic header identifying an Ed25519-authenticated SexOS air-gapped bundle.
pub const AIRGAP_SIGNED_MAGIC: [u8; 8] = *b"SEXAIR02";
/// Domain separator for Ed25519 signatures over `SEXAIR02` offline bundles.
pub const AIRGAP_DOMAIN: &[u8] = b"SexPkg airgap bundle v1\0";
/// Trailer tag introducing the 100-byte signature trailer (`SIG1 || pk(32) || sig(64)`).
pub const AIRGAP_SIG_TAG: [u8; 4] = crate::TRAILER_TAG;
/// Exact byte length of the `SEXAIR02` Ed25519 trailer.
pub const AIRGAP_SIG_TRAILER: usize = crate::TRAILER;

/// Maximum packages permitted inside a single [`AirGapBundle`].
pub const AIRGAP_MAX_PACKAGES: usize = crate::ENTRIES_MAX as usize;
/// Maximum direct dependencies permitted per package entry inside an [`AirGapBundle`].
pub const AIRGAP_MAX_DEPS_PER_PACKAGE: usize = 1024;
/// Maximum byte length permitted for package or dependency identifiers inside an [`AirGapBundle`].
pub const AIRGAP_MAX_STR_LEN: usize = 256;
/// Maximum byte length permitted for a single package blob inside an [`AirGapBundle`].
pub const AIRGAP_MAX_BLOB_BYTES: u64 = crate::FILE_MAX;

/// Minimum wire size of one valid package record (u16 len + >=1B name + 3*u32 ver +
/// u16 len + >=1B artifact_path + 32B sha256 + u16 dep_count + u64 payload_len).
const AIRGAP_MIN_PACKAGE_BYTES: usize = 2 + 1 + 12 + 2 + 1 + 32 + 2 + 8;
/// Minimum wire size of one valid dependency record (u16 len + >=1B dep_name + 3*u32 ver).
const AIRGAP_MIN_DEP_BYTES: usize = 2 + 1 + 12;

/// Errors returned during [`AirGapBundle`] export, verification, or import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AirGapError {
    InvalidMagic,
    Truncated,
    TrailingBytes,
    InvalidUtf8,
    LimitExceeded,
    InvalidPackageName(String),
    InvalidArtifactPath(String),
    DuplicatePackage(String),
    LockfileIntegrityFailed,
    SignatureRequired,
    Unsigned,
    InvalidSignature,
    UntrustedPublisher,
    MissingBlob {
        package: String,
    },
    BlobDigestMismatch {
        package: String,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    BundleDigestMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    UnsupportedSchemaVersion(u32),
}

/// Self-contained, SHA-256-verified (and optionally Ed25519-authenticated) package bundle
/// for offline air-gapped SexOS deployments.
///
/// Bundles a [`ResolvedLockfile`] together with every pinned package blob so an offline
/// machine can verify and `graft` or `hotswap` packages with zero network access.
/// Untrusted callers MUST prefer [`AirGapBundle::from_signed_bytes`] (or
/// [`AirGapBundle::import_signed_into_store`]), which enforce Ed25519 authentication
/// against trusted publisher keys and fail closed on unsigned `SEXAIR01` bundles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AirGapBundle {
    pub lockfile: ResolvedLockfile,
    /// Map of `package_name -> verified_blob_bytes`.
    pub blobs: BTreeMap<String, Vec<u8>>,
    /// Whole-bundle SHA-256 trailer digest covering header, lockfile metadata, and all blobs.
    pub bundle_sha256: [u8; 32],
}

impl AirGapBundle {
    /// Exports a verified offline bundle from a [`ResolvedLockfile`] and its package blobs.
    ///
    /// Rejects missing blobs, corrupted lockfiles, invalid names/paths, duplicate packages,
    /// wire-limit overflows, or any blob whose SHA-256 digest does not match the lockfile.
    pub fn export(
        lockfile: ResolvedLockfile,
        blobs: &BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, AirGapError> {
        if !lockfile.verify_integrity() {
            return Err(AirGapError::LockfileIntegrityFailed);
        }
        validate_airgap_lockfile(&lockfile)?;

        let pkg_count =
            u32::try_from(lockfile.packages.len()).map_err(|_| AirGapError::LimitExceeded)?;
        let mut bundle_h = Sha256Hasher::new();
        let mut hdr = [0u8; 48];
        hdr[0..8].copy_from_slice(&AIRGAP_MAGIC);
        hdr[8..12].copy_from_slice(&lockfile.schema_version.to_le_bytes());
        hdr[12..44].copy_from_slice(&lockfile.lockfile_sha256);
        hdr[44..48].copy_from_slice(&pkg_count.to_le_bytes());
        bundle_h.update(&hdr);

        let mut verified_blobs = BTreeMap::new();
        for pkg in &lockfile.packages {
            let Some(payload) = blobs.get(&pkg.name) else {
                return Err(AirGapError::MissingBlob {
                    package: pkg.name.clone(),
                });
            };
            if (payload.len() as u64) > AIRGAP_MAX_BLOB_BYTES {
                return Err(AirGapError::LimitExceeded);
            }
            let actual = sha256(payload);
            if !crate::ct_eq_32(&actual, &pkg.sha256) {
                return Err(AirGapError::BlobDigestMismatch {
                    package: pkg.name.clone(),
                    expected: pkg.sha256,
                    actual,
                });
            }
            hash_airgap_pkg_record(&mut bundle_h, pkg, payload)?;
            verified_blobs.insert(pkg.name.clone(), payload.clone());
        }

        let bundle_sha256 = bundle_h.finalize();
        Ok(Self {
            lockfile,
            blobs: verified_blobs,
            bundle_sha256,
        })
    }

    /// Serializes this bundle into an unsigned `SEXAIR01` binary archive with trailing SHA-256.
    ///
    /// Fails if the bundle was mutated past wire limits.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>, AirGapError> {
        validate_airgap_lockfile(&self.lockfile)?;
        let mut bytes = try_encode_airgap_body(AIRGAP_MAGIC, &self.lockfile, &self.blobs, false)?;
        bytes.extend_from_slice(&self.bundle_sha256);
        Ok(bytes)
    }

    /// Serializes this bundle into an unsigned `SEXAIR01` binary archive with trailing SHA-256.
    ///
    /// Panics if callers manually mutated fields past wire limits; prefer [`Self::try_to_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes()
            .expect("AirGapBundle exceeds wire limits; use try_to_bytes")
    }

    /// Serializes and signs this bundle as an Ed25519-authenticated `SEXAIR02` archive.
    ///
    /// Covers `SHA-256(AIRGAP_DOMAIN || body)` with `SIG1 || pk(32) || sig(64)`.
    pub fn to_signed_bytes(&self, seed: [u8; 32]) -> Result<Vec<u8>, AirGapError> {
        if !self.lockfile.verify_integrity() {
            return Err(AirGapError::LockfileIntegrityFailed);
        }
        validate_airgap_lockfile(&self.lockfile)?;
        if self.blobs.len() != self.lockfile.packages.len() {
            return Err(AirGapError::TrailingBytes);
        }
        // Single pass: verify every blob digest while encoding the wire body.
        let mut body = try_encode_airgap_body(AIRGAP_SIGNED_MAGIC, &self.lockfile, &self.blobs, true)?;
        // Verify bundle_sha256 against the contiguous encoded body (swapping only the 8B magic).
        let mut bh = Sha256Hasher::new();
        bh.update(&AIRGAP_MAGIC);
        bh.update(&body[8..]);
        let actual_bundle = bh.finalize();
        if !crate::ct_eq_32(&actual_bundle, &self.bundle_sha256) {
            return Err(AirGapError::BundleDigestMismatch {
                expected: self.bundle_sha256,
                actual: actual_bundle,
            });
        }

        let digest = airgap_signing_digest(&body);
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
        let sig = kp.sk.sign(digest, None);
        body.extend_from_slice(&AIRGAP_SIG_TAG);
        body.extend_from_slice(kp.pk.as_ref());
        body.extend_from_slice(sig.as_ref());
        Ok(body)
    }

    /// Deserializes and integrity-verifies an unsigned `SEXAIR01` offline bundle from bytes.
    ///
    /// Refuses signed `SEXAIR02` bundles with [`AirGapError::SignatureRequired`] so callers
    /// cannot silently downgrade authentication. For untrusted media, use
    /// [`Self::from_signed_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AirGapError> {
        // Minimum size: magic (8) + schema (4) + lockfile_sha (32) + count (4) + trailer (32)
        if bytes.len() < 8 + 4 + 32 + 4 + 32 {
            return Err(AirGapError::Truncated);
        }
        if bytes[..8] == AIRGAP_SIGNED_MAGIC {
            return Err(AirGapError::SignatureRequired);
        }
        if bytes[..8] != AIRGAP_MAGIC {
            return Err(AirGapError::InvalidMagic);
        }

        let (body, trailer) = bytes.split_at(bytes.len() - 32);
        let mut expected_bundle_sha = [0u8; 32];
        expected_bundle_sha.copy_from_slice(trailer);
        let actual_bundle_sha = sha256(body);
        if !crate::ct_eq_32(&actual_bundle_sha, &expected_bundle_sha) {
            return Err(AirGapError::BundleDigestMismatch {
                expected: expected_bundle_sha,
                actual: actual_bundle_sha,
            });
        }

        let (lockfile, blobs) = parse_airgap_body(&body[8..])?;
        Ok(Self {
            lockfile,
            blobs,
            bundle_sha256: expected_bundle_sha,
        })
    }

    /// Deserializes and cryptographically authenticates a signed `SEXAIR02` offline bundle.
    ///
    /// Fails closed on unsigned `SEXAIR01` bundles, invalid Ed25519 signatures, and untrusted
    /// publisher keys — checking the signature over the raw body BEFORE parsing any untrusted
    /// counts, lengths, or UTF-8 strings. Returns `(bundle, publisher_pubkey)`.
    pub fn from_signed_bytes(
        bytes: &[u8],
        trusted: &[[u8; 32]],
    ) -> Result<(Self, [u8; 32]), AirGapError> {
        let (body, key) = verify_signed_airgap_envelope(bytes, trusted)?;
        let (lockfile, blobs) = parse_airgap_body(&body[8..])?;
        let mut h = Sha256Hasher::new();
        h.update(&AIRGAP_MAGIC);
        h.update(&body[8..]);
        let bundle_sha256 = h.finalize();

        Ok((
            Self {
                lockfile,
                blobs,
                bundle_sha256,
            },
            key,
        ))
    }

    /// Re-verifies lockfile integrity, bounds, every contained blob digest, and the
    /// whole-bundle digest. Rejects extra unreferenced blobs.
    pub fn verify(&self) -> Result<(), AirGapError> {
        if !self.lockfile.verify_integrity() {
            return Err(AirGapError::LockfileIntegrityFailed);
        }
        validate_airgap_lockfile(&self.lockfile)?;
        if self.blobs.len() != self.lockfile.packages.len() {
            return Err(AirGapError::TrailingBytes);
        }
        let pkg_count =
            u32::try_from(self.lockfile.packages.len()).map_err(|_| AirGapError::LimitExceeded)?;
        let mut bundle_h = Sha256Hasher::new();
        let mut hdr = [0u8; 48];
        hdr[0..8].copy_from_slice(&AIRGAP_MAGIC);
        hdr[8..12].copy_from_slice(&self.lockfile.schema_version.to_le_bytes());
        hdr[12..44].copy_from_slice(&self.lockfile.lockfile_sha256);
        hdr[44..48].copy_from_slice(&pkg_count.to_le_bytes());
        bundle_h.update(&hdr);

        for pkg in &self.lockfile.packages {
            let Some(payload) = self.blobs.get(&pkg.name) else {
                return Err(AirGapError::MissingBlob {
                    package: pkg.name.clone(),
                });
            };
            if (payload.len() as u64) > AIRGAP_MAX_BLOB_BYTES {
                return Err(AirGapError::LimitExceeded);
            }
            let actual = sha256(payload);
            if !crate::ct_eq_32(&actual, &pkg.sha256) {
                return Err(AirGapError::BlobDigestMismatch {
                    package: pkg.name.clone(),
                    expected: pkg.sha256,
                    actual,
                });
            }
            hash_airgap_pkg_record(&mut bundle_h, pkg, payload)?;
        }
        let actual_bundle = bundle_h.finalize();
        if !crate::ct_eq_32(&actual_bundle, &self.bundle_sha256) {
            return Err(AirGapError::BundleDigestMismatch {
                expected: self.bundle_sha256,
                actual: actual_bundle,
            });
        }
        Ok(())
    }

    /// Verifies the bundle and returns a content-addressed `sha256 -> blob` store map
    /// ready for offline `graft` or `hotswap` operations.
    pub fn import_into_store(&self) -> Result<BTreeMap<[u8; 32], Vec<u8>>, AirGapError> {
        self.verify()?;
        let mut store = BTreeMap::new();
        for pkg in &self.lockfile.packages {
            if let Some(blob) = self.blobs.get(&pkg.name) {
                store.insert(pkg.sha256, blob.clone());
            }
        }
        Ok(store)
    }

    /// Authenticates a signed `SEXAIR02` bundle against `trusted` keys and returns a
    /// content-addressed `sha256 -> blob` store map plus the verified publisher key.
    pub fn import_signed_into_store(
        bytes: &[u8],
        trusted: &[[u8; 32]],
    ) -> Result<(BTreeMap<[u8; 32], Vec<u8>>, [u8; 32]), AirGapError> {
        // Authenticate signature and parse+verify every blob and lockfile integrity once,
        // moving verified blobs directly into the content-addressed store without re-hashing
        // or cloning every payload a second time.
        let (body, signer) = verify_signed_airgap_envelope(bytes, trusted)?;
        let (lockfile, mut blobs) = parse_airgap_body(&body[8..])?;
        let mut store = BTreeMap::new();
        for pkg in &lockfile.packages {
            if let Some(blob) = blobs.remove(&pkg.name) {
                store.insert(pkg.sha256, blob);
            }
        }
        Ok((store, signer))
    }
}

fn verify_signed_airgap_envelope<'a>(
    bytes: &'a [u8],
    trusted: &[[u8; 32]],
) -> Result<(&'a [u8], [u8; 32]), AirGapError> {
    if bytes.len() < 8 + 4 + 32 + 4 + AIRGAP_SIG_TRAILER {
        return Err(AirGapError::Truncated);
    }
    if bytes[..8] == AIRGAP_MAGIC {
        return Err(AirGapError::Unsigned);
    }
    if bytes[..8] != AIRGAP_SIGNED_MAGIC {
        return Err(AirGapError::InvalidMagic);
    }

    let (body, trailer) = bytes.split_at(bytes.len() - AIRGAP_SIG_TRAILER);
    if trailer[..4] != AIRGAP_SIG_TAG {
        return Err(AirGapError::InvalidSignature);
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&trailer[4..36]);
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&trailer[36..100]);

    let digest = airgap_signing_digest(body);
    ed25519_compact::PublicKey::new(key)
        .verify(digest, &ed25519_compact::Signature::new(sig))
        .map_err(|_| AirGapError::InvalidSignature)?;
    if !crate::ct_contains_key(trusted, &key) {
        return Err(AirGapError::UntrustedPublisher);
    }
    Ok((body, key))
}

fn airgap_signing_digest(body: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(AIRGAP_DOMAIN);
    h.update(body);
    h.finalize()
}

fn is_valid_airgap_ident(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name.len() <= AIRGAP_MAX_STR_LEN
        && !name.contains('/')
        && !name.contains('\\')
        && !name.bytes().any(|b| b.is_ascii_control())
}

fn validate_airgap_lockfile(lockfile: &ResolvedLockfile) -> Result<(), AirGapError> {
    if lockfile.packages.len() > AIRGAP_MAX_PACKAGES {
        return Err(AirGapError::LimitExceeded);
    }
    let strictly_sorted = lockfile
        .packages
        .windows(2)
        .all(|w| w[0].name.as_str() < w[1].name.as_str());
    let mut seen: Option<BTreeSet<&str>> = if strictly_sorted {
        None
    } else {
        Some(BTreeSet::new())
    };
    for pkg in &lockfile.packages {
        if !is_valid_airgap_ident(&pkg.name) {
            return Err(AirGapError::InvalidPackageName(pkg.name.clone()));
        }
        if let Some(ref mut set) = seen {
            if !set.insert(pkg.name.as_str()) {
                return Err(AirGapError::DuplicatePackage(pkg.name.clone()));
            }
        }
        if !crate::valid_rel(&pkg.artifact_path) {
            return Err(AirGapError::InvalidArtifactPath(pkg.artifact_path.clone()));
        }
        if pkg.dependencies.len() > AIRGAP_MAX_DEPS_PER_PACKAGE {
            return Err(AirGapError::LimitExceeded);
        }
        for (dep_name, _) in &pkg.dependencies {
            if !is_valid_airgap_ident(dep_name) {
                return Err(AirGapError::InvalidPackageName(dep_name.clone()));
            }
        }
    }
    Ok(())
}

fn parse_airgap_body(
    body_after_magic: &[u8],
) -> Result<(ResolvedLockfile, BTreeMap<String, Vec<u8>>), AirGapError> {
    let mut cur = ByteCursor::new(body_after_magic);
    let schema_version = cur.read_u32()?;
    if schema_version != 1 {
        return Err(AirGapError::UnsupportedSchemaVersion(schema_version));
    }
    let lockfile_sha256 = cur.read_array::<32>()?;
    let pkg_count = cur.read_u32()? as usize;

    // Enforce both a hard cap and exact remaining-byte minimum BEFORE any allocation.
    if pkg_count > AIRGAP_MAX_PACKAGES {
        return Err(AirGapError::LimitExceeded);
    }
    if pkg_count > cur.remaining() / AIRGAP_MIN_PACKAGE_BYTES {
        return Err(AirGapError::Truncated);
    }

    let mut packages = Vec::with_capacity(pkg_count.min(256));
    let mut blobs = BTreeMap::new();

    for _ in 0..pkg_count {
        let name = cur.read_str_u16_bounded(AIRGAP_MAX_STR_LEN)?;
        if !is_valid_airgap_ident(&name) {
            return Err(AirGapError::InvalidPackageName(name));
        }
        if blobs.contains_key(&name) {
            return Err(AirGapError::DuplicatePackage(name));
        }
        let major = cur.read_u32()?;
        let minor = cur.read_u32()?;
        let patch = cur.read_u32()?;
        let version = SemVer::new(major, minor, patch);
        let artifact_path = cur.read_str_u16_bounded(crate::ENTRY_NAME_MAX)?;
        if !crate::valid_rel(&artifact_path) {
            return Err(AirGapError::InvalidArtifactPath(artifact_path));
        }
        let pkg_sha = cur.read_array::<32>()?;

        let dep_count = cur.read_u16()? as usize;
        if dep_count > AIRGAP_MAX_DEPS_PER_PACKAGE {
            return Err(AirGapError::LimitExceeded);
        }
        if dep_count > cur.remaining() / AIRGAP_MIN_DEP_BYTES {
            return Err(AirGapError::Truncated);
        }
        let mut dependencies = Vec::with_capacity(dep_count.min(64));
        for _ in 0..dep_count {
            let dep_name = cur.read_str_u16_bounded(AIRGAP_MAX_STR_LEN)?;
            if !is_valid_airgap_ident(&dep_name) {
                return Err(AirGapError::InvalidPackageName(dep_name));
            }
            let d_maj = cur.read_u32()?;
            let d_min = cur.read_u32()?;
            let d_pat = cur.read_u32()?;
            dependencies.push((dep_name, SemVer::new(d_maj, d_min, d_pat)));
        }

        let payload_len_u64 = cur.read_u64()?;
        if payload_len_u64 > AIRGAP_MAX_BLOB_BYTES {
            return Err(AirGapError::LimitExceeded);
        }
        if payload_len_u64 > cur.remaining() as u64 {
            return Err(AirGapError::Truncated);
        }
        let payload_len =
            usize::try_from(payload_len_u64).map_err(|_| AirGapError::LimitExceeded)?;
        let payload_slice = cur.read_slice(payload_len)?;

        let actual_pkg_sha = sha256(payload_slice);
        if !crate::ct_eq_32(&actual_pkg_sha, &pkg_sha) {
            return Err(AirGapError::BlobDigestMismatch {
                package: name,
                expected: pkg_sha,
                actual: actual_pkg_sha,
            });
        }

        blobs.insert(name.clone(), payload_slice.to_vec());
        packages.push(LockedPackage {
            name,
            version,
            sha256: pkg_sha,
            artifact_path,
            dependencies,
        });
    }

    if !cur.is_empty() {
        return Err(AirGapError::TrailingBytes);
    }

    let lockfile = ResolvedLockfile {
        schema_version,
        packages,
        lockfile_sha256,
    };
    if !lockfile.verify_integrity() {
        return Err(AirGapError::LockfileIntegrityFailed);
    }

    Ok((lockfile, blobs))
}

fn hash_str_u16(h: &mut Sha256Hasher, s: &str, max_len: usize) -> Result<(), AirGapError> {
    let bytes = s.as_bytes();
    if bytes.len() > max_len {
        return Err(AirGapError::LimitExceeded);
    }
    let len = u16::try_from(bytes.len()).map_err(|_| AirGapError::LimitExceeded)?;
    h.update(&len.to_le_bytes());
    h.update(bytes);
    Ok(())
}

fn hash_airgap_pkg_record(
    h: &mut Sha256Hasher,
    pkg: &LockedPackage,
    payload: &[u8],
) -> Result<(), AirGapError> {
    hash_str_u16(h, &pkg.name, AIRGAP_MAX_STR_LEN)?;
    let mut ver = [0u8; 12];
    ver[0..4].copy_from_slice(&pkg.version.major.to_le_bytes());
    ver[4..8].copy_from_slice(&pkg.version.minor.to_le_bytes());
    ver[8..12].copy_from_slice(&pkg.version.patch.to_le_bytes());
    h.update(&ver);
    hash_str_u16(h, &pkg.artifact_path, crate::ENTRY_NAME_MAX)?;
    if pkg.dependencies.len() > AIRGAP_MAX_DEPS_PER_PACKAGE {
        return Err(AirGapError::LimitExceeded);
    }
    let dep_count =
        u16::try_from(pkg.dependencies.len()).map_err(|_| AirGapError::LimitExceeded)?;
    let mut sha_deps = [0u8; 34];
    sha_deps[0..32].copy_from_slice(&pkg.sha256);
    sha_deps[32..34].copy_from_slice(&dep_count.to_le_bytes());
    h.update(&sha_deps);
    for (dep_name, dep_ver) in &pkg.dependencies {
        hash_str_u16(h, dep_name, AIRGAP_MAX_STR_LEN)?;
        let mut dv = [0u8; 12];
        dv[0..4].copy_from_slice(&dep_ver.major.to_le_bytes());
        dv[4..8].copy_from_slice(&dep_ver.minor.to_le_bytes());
        dv[8..12].copy_from_slice(&dep_ver.patch.to_le_bytes());
        h.update(&dv);
    }
    if (payload.len() as u64) > AIRGAP_MAX_BLOB_BYTES {
        return Err(AirGapError::LimitExceeded);
    }
    h.update(&(payload.len() as u64).to_le_bytes());
    h.update(payload);
    Ok(())
}

fn try_encode_airgap_body(
    magic: [u8; 8],
    lockfile: &ResolvedLockfile,
    blobs: &BTreeMap<String, Vec<u8>>,
    verify_blob_digests: bool,
) -> Result<Vec<u8>, AirGapError> {
    if lockfile.packages.len() > AIRGAP_MAX_PACKAGES {
        return Err(AirGapError::LimitExceeded);
    }
    let pkg_count = u32::try_from(lockfile.packages.len()).map_err(|_| AirGapError::LimitExceeded)?;
    let mut cap = 8usize + 4 + 32 + 4 + AIRGAP_SIG_TRAILER;
    let mut payloads: Vec<&[u8]> = Vec::with_capacity(lockfile.packages.len());
    for pkg in &lockfile.packages {
        let payload = blobs.get(&pkg.name).ok_or_else(|| AirGapError::MissingBlob {
            package: pkg.name.clone(),
        })?;
        if (payload.len() as u64) > AIRGAP_MAX_BLOB_BYTES {
            return Err(AirGapError::LimitExceeded);
        }
        if verify_blob_digests {
            let actual = sha256(payload);
            if !crate::ct_eq_32(&actual, &pkg.sha256) {
                return Err(AirGapError::BlobDigestMismatch {
                    package: pkg.name.clone(),
                    expected: pkg.sha256,
                    actual,
                });
            }
        }
        payloads.push(payload.as_slice());
        let deps_bytes: usize = pkg.dependencies.iter().map(|(n, _)| 2 + n.len() + 12).sum();
        cap = cap.saturating_add(
            2 + pkg.name.len()
                + 12
                + 2
                + pkg.artifact_path.len()
                + 32
                + 2
                + deps_bytes
                + 8
                + payload.len(),
        );
    }
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&lockfile.schema_version.to_le_bytes());
    out.extend_from_slice(&lockfile.lockfile_sha256);
    out.extend_from_slice(&pkg_count.to_le_bytes());

    for (pkg, payload) in lockfile.packages.iter().zip(payloads.into_iter()) {
        try_push_str_u16(&mut out, &pkg.name, AIRGAP_MAX_STR_LEN)?;
        out.extend_from_slice(&pkg.version.major.to_le_bytes());
        out.extend_from_slice(&pkg.version.minor.to_le_bytes());
        out.extend_from_slice(&pkg.version.patch.to_le_bytes());
        try_push_str_u16(&mut out, &pkg.artifact_path, crate::ENTRY_NAME_MAX)?;
        out.extend_from_slice(&pkg.sha256);

        if pkg.dependencies.len() > AIRGAP_MAX_DEPS_PER_PACKAGE {
            return Err(AirGapError::LimitExceeded);
        }
        let dep_count =
            u16::try_from(pkg.dependencies.len()).map_err(|_| AirGapError::LimitExceeded)?;
        out.extend_from_slice(&dep_count.to_le_bytes());
        for (dep_name, dep_ver) in &pkg.dependencies {
            try_push_str_u16(&mut out, dep_name, AIRGAP_MAX_STR_LEN)?;
            out.extend_from_slice(&dep_ver.major.to_le_bytes());
            out.extend_from_slice(&dep_ver.minor.to_le_bytes());
            out.extend_from_slice(&dep_ver.patch.to_le_bytes());
        }

        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
    }

    Ok(out)
}

fn try_push_str_u16(out: &mut Vec<u8>, s: &str, max_len: usize) -> Result<(), AirGapError> {
    let bytes = s.as_bytes();
    if bytes.len() > max_len {
        return Err(AirGapError::LimitExceeded);
    }
    let len = u16::try_from(bytes.len()).map_err(|_| AirGapError::LimitExceeded)?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.data.len()
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], AirGapError> {
        let end = self.pos.checked_add(len).ok_or(AirGapError::Truncated)?;
        if end > self.data.len() {
            return Err(AirGapError::Truncated);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], AirGapError> {
        let slice = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    fn read_u16(&mut self) -> Result<u16, AirGapError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, AirGapError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, AirGapError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_str_u16_bounded(&mut self, max_len: usize) -> Result<String, AirGapError> {
        let len = self.read_u16()? as usize;
        if len > max_len {
            return Err(AirGapError::LimitExceeded);
        }
        let bytes = self.read_slice(len)?;
        core::str::from_utf8(bytes)
            .map(ToString::to_string)
            .map_err(|_| AirGapError::InvalidUtf8)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn pure_rust_sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Multi-chunk streaming produces identical digest to single-shot.
        let mut h = Sha256Hasher::new();
        h.update(b"abcdbcdecdefdefgefghfghighij");
        h.update(b"hijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex_encode(&h.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn mirror_failover_quarantines_tampered_mirror_and_succeeds_on_secondary() {
        let good_blob = b"SEXPKG01-verified-kernel-graft-payload".to_vec();
        let bad_blob = b"SEXPKG01-tampered-evil-payload".to_vec();
        let expected = sha256(&good_blob);
        let bad_digest = sha256(&bad_blob);

        let mut pool = RegistryMirrorPool::new();
        pool.add_mirror(MirrorEndpoint::new("secondary", "https://m2.sexos.org", 10));
        pool.add_mirror(MirrorEndpoint::new("primary", "https://m1.sexos.org", 1));

        let result = pool
            .fetch_verified_blob("packages/silk-1.0.0.sexpkg", expected, |mirror, _path| {
                if mirror.id == "primary" {
                    Ok(bad_blob.clone())
                } else {
                    Ok(good_blob.clone())
                }
            })
            .expect("failover to secondary mirror should succeed");

        assert_eq!(result.mirror_id, "secondary");
        assert_eq!(result.digest, expected);
        assert_eq!(result.payload, good_blob);
        assert_eq!(result.attempts.len(), 2);
        assert_eq!(
            result.attempts[0],
            MirrorAttempt {
                mirror_id: String::from("primary"),
                outcome: MirrorAttemptOutcome::DigestMismatch { actual: bad_digest },
            }
        );
        assert_eq!(
            result.attempts[1],
            MirrorAttempt {
                mirror_id: String::from("secondary"),
                outcome: MirrorAttemptOutcome::Verified,
            }
        );

        // Primary must now be quarantined and skipped on subsequent fetches.
        let primary = pool.get("primary").unwrap();
        assert!(primary.is_quarantined());
        assert_eq!(primary.hash_mismatch_count, 1);
        assert_eq!(
            primary.status,
            MirrorStatus::Quarantined {
                reason: QuarantineReason::DigestMismatch {
                    expected,
                    actual: bad_digest,
                }
            }
        );

        let mut called_ids = Vec::new();
        let second = pool
            .fetch_verified_blob("packages/silk-1.0.0.sexpkg", expected, |mirror, _| {
                called_ids.push(mirror.id.clone());
                Ok(good_blob.clone())
            })
            .expect("second fetch should go straight to secondary");
        assert_eq!(called_ids, vec![String::from("secondary")]);
        assert_eq!(second.mirror_id, "secondary");
        assert_eq!(pool.get("secondary").unwrap().verified_fetches, 2);
    }

    #[test]
    fn mirror_failover_handles_timeouts_degrades_and_rehabilitates() {
        let blob = b"clean-hotswap-artifact".to_vec();
        let expected = sha256(&blob);

        let mut pool = RegistryMirrorPool::new();
        pool.add_mirror(MirrorEndpoint::new("eu-west", "https://eu.sexos.org", 0));
        pool.add_mirror(MirrorEndpoint::new("us-east", "https://us.sexos.org", 5));

        let res = pool
            .fetch_verified_blob("packages/term-2.1.0.sexpkg", expected, |mirror, _| {
                if mirror.id == "eu-west" {
                    Err(MirrorFetchError::Timeout)
                } else {
                    Ok(blob.clone())
                }
            })
            .expect("should fail over after timeout");

        assert_eq!(res.mirror_id, "us-east");
        let eu = pool.get("eu-west").unwrap();
        assert!(!eu.is_quarantined());
        assert_eq!(eu.timeout_count, 1);
        assert_eq!(
            eu.status,
            MirrorStatus::Degraded {
                consecutive_failures: 1
            }
        );

        // Once eu-west recovers, a successful verified fetch restores Healthy status.
        let res2 = pool
            .fetch_verified_blob("packages/term-2.1.0.sexpkg", expected, |_mirror, _| {
                Ok(blob.clone())
            })
            .expect("eu-west should recover");
        assert_eq!(res2.mirror_id, "eu-west");
        assert_eq!(pool.get("eu-west").unwrap().status, MirrorStatus::Healthy);
    }

    #[test]
    fn mirror_pool_reports_all_quarantined_and_rehabilitation() {
        let blob = b"good-pkg".to_vec();
        let expected = sha256(&blob);

        let mut pool = RegistryMirrorPool::new();
        pool.add_mirror(MirrorEndpoint::new("only-mirror", "https://m.sexos.org", 0));

        let err = pool
            .fetch_verified_blob("packages/a.sexpkg", expected, |_, _| {
                Ok(b"corrupted".to_vec())
            })
            .unwrap_err();
        assert!(matches!(err, MirrorPoolError::AllMirrorsExhausted { .. }));

        // Subsequent fetch sees all mirrors quarantined without invoking fetcher.
        let err2 = pool
            .fetch_verified_blob("packages/a.sexpkg", expected, |_, _| {
                panic!("quarantined mirror must not be queried");
            })
            .unwrap_err();
        assert_eq!(err2, MirrorPoolError::AllMirrorsQuarantined);

        // Operator rehabilitates mirror after hotswap.
        assert!(pool.rehabilitate_mirror("only-mirror"));
        let ok = pool
            .fetch_verified_blob("packages/a.sexpkg", expected, |_, _| Ok(blob.clone()))
            .expect("rehabilitated mirror should serve verified blob");
        assert_eq!(ok.payload, blob);
    }

    #[test]
    fn semver_parsing_and_ordering() {
        let v1 = SemVer::parse("1.2.3").unwrap();
        let v2 = SemVer::parse("1.10.0").unwrap();
        let v3 = SemVer::parse("2.0.0").unwrap();
        assert!(v1 < v2);
        assert!(v2 < v3);
        assert_eq!(v1.to_string(), "1.2.3");

        assert!(SemVer::parse("").is_err());
        assert!(SemVer::parse("1.2").is_err());
        assert!(SemVer::parse("1.2.3.4").is_err());
        assert!(SemVer::parse("1.a.3").is_err());
    }

    #[test]
    fn version_req_caret_tilde_gte_exact_and_compound_ranges() {
        // Caret >= 1.0.0
        let caret = VersionReq::parse("^1.2.3").unwrap();
        assert!(!caret.matches(SemVer::new(1, 2, 2)));
        assert!(caret.matches(SemVer::new(1, 2, 3)));
        assert!(caret.matches(SemVer::new(1, 9, 0)));
        assert!(!caret.matches(SemVer::new(2, 0, 0)));

        // Caret 0.x.y and 0.0.z
        let caret_zero_minor = VersionReq::parse("^0.3.1").unwrap();
        assert!(!caret_zero_minor.matches(SemVer::new(0, 3, 0)));
        assert!(caret_zero_minor.matches(SemVer::new(0, 3, 1)));
        assert!(caret_zero_minor.matches(SemVer::new(0, 3, 9)));
        assert!(!caret_zero_minor.matches(SemVer::new(0, 4, 0)));

        let caret_zero_patch = VersionReq::parse("^0.0.4").unwrap();
        assert!(caret_zero_patch.matches(SemVer::new(0, 0, 4)));
        assert!(!caret_zero_patch.matches(SemVer::new(0, 0, 5)));

        // Tilde
        let tilde = VersionReq::parse("~1.4.2").unwrap();
        assert!(!tilde.matches(SemVer::new(1, 4, 1)));
        assert!(tilde.matches(SemVer::new(1, 4, 2)));
        assert!(tilde.matches(SemVer::new(1, 4, 99)));
        assert!(!tilde.matches(SemVer::new(1, 5, 0)));

        // Compound >= and <
        let range = VersionReq::parse(">=1.2.0, <1.5.0").unwrap();
        assert!(!range.matches(SemVer::new(1, 1, 9)));
        assert!(range.matches(SemVer::new(1, 2, 0)));
        assert!(range.matches(SemVer::new(1, 4, 8)));
        assert!(!range.matches(SemVer::new(1, 5, 0)));

        // Exact =
        let exact = VersionReq::parse("=2.0.1").unwrap();
        assert!(exact.matches(SemVer::new(2, 0, 1)));
        assert!(!exact.matches(SemVer::new(2, 0, 2)));
    }

    #[test]
    fn deterministic_diamond_dependency_resolution_with_backtracking() {
        let mut idx = RegistryIndex::new();

        // Package `z` constrains `c` to <1.2.0 while `a` allows ^1.0.0.
        // Because `c` sorts before `z`, the solver first tries `c 1.2.0`, hits
        // `z`'s constraint, backtracks to `c 1.1.0`, and succeeds deterministically.
        idx.publish(
            PackageManifest::new("a", SemVer::new(1, 0, 0), sha256(b"a-1.0.0"))
                .with_dep(DependencySpec::parse("c", "^1.0.0").unwrap()),
        );
        idx.publish(
            PackageManifest::new("z", SemVer::new(1, 0, 0), sha256(b"z-1.0.0"))
                .with_dep(DependencySpec::parse("c", ">=1.0.0, <1.2.0").unwrap()),
        );
        idx.publish(PackageManifest::new(
            "c",
            SemVer::new(1, 2, 0),
            sha256(b"c-1.2.0"),
        ));
        idx.publish(PackageManifest::new(
            "c",
            SemVer::new(1, 1, 0),
            sha256(b"c-1.1.0"),
        ));
        idx.publish(PackageManifest::new(
            "c",
            SemVer::new(1, 0, 0),
            sha256(b"c-1.0.0"),
        ));

        let roots_ab = vec![
            DependencySpec::parse("a", "^1.0.0").unwrap(),
            DependencySpec::parse("z", "^1.0.0").unwrap(),
        ];
        let roots_ba = vec![
            DependencySpec::parse("z", "^1.0.0").unwrap(),
            DependencySpec::parse("a", "^1.0.0").unwrap(),
        ];

        let lock1 = idx.resolve(&roots_ab).expect("diamond should resolve");
        let lock2 = idx.resolve(&roots_ba).expect("reversed roots should resolve");

        assert_eq!(lock1, lock2);
        assert!(lock1.verify_integrity());
        assert_eq!(lock1.get("c").unwrap().version, SemVer::new(1, 1, 0));
        assert_eq!(lock1.get("c").unwrap().sha256, sha256(b"c-1.1.0"));
        assert_eq!(lock1.to_canonical_text(), lock2.to_canonical_text());
    }

    #[test]
    fn diamond_conflict_is_detected_and_reported() {
        let mut idx = RegistryIndex::new();
        idx.publish(
            PackageManifest::new("alpha", SemVer::new(1, 0, 0), sha256(b"alpha"))
                .with_dep(DependencySpec::parse("crypto", "^1.0.0").unwrap()),
        );
        idx.publish(
            PackageManifest::new("beta", SemVer::new(1, 0, 0), sha256(b"beta"))
                .with_dep(DependencySpec::parse("crypto", "^2.0.0").unwrap()),
        );
        idx.publish(PackageManifest::new(
            "crypto",
            SemVer::new(1, 4, 0),
            sha256(b"crypto-1.4.0"),
        ));
        idx.publish(PackageManifest::new(
            "crypto",
            SemVer::new(2, 0, 0),
            sha256(b"crypto-2.0.0"),
        ));

        let err = idx
            .resolve(&[
                DependencySpec::parse("alpha", "^1.0.0").unwrap(),
                DependencySpec::parse("beta", "^1.0.0").unwrap(),
            ])
            .unwrap_err();

        match err {
            ResolveError::DiamondConflict { name, constraints } => {
                assert_eq!(name, "crypto");
                assert!(constraints.len() >= 2);
            }
            other => panic!("expected DiamondConflict, got {other:?}"),
        }
    }

    #[test]
    fn cyclic_selection_backtracks_to_an_acyclic_version() {
        // a@2 -> b -> a is a cycle, but a@1 has no dependencies and satisfies
        // the root, so resolution must fall back to it.
        let mut idx = RegistryIndex::new();
        idx.publish(PackageManifest::new("a", SemVer::new(1, 0, 0), sha256(b"a-1")));
        idx.publish(
            PackageManifest::new("a", SemVer::new(2, 0, 0), sha256(b"a-2"))
                .with_dep(DependencySpec::parse("b", "^1.0.0").unwrap()),
        );
        idx.publish(
            PackageManifest::new("b", SemVer::new(1, 0, 0), sha256(b"b-1"))
                .with_dep(DependencySpec::parse("a", ">=1.0.0").unwrap()),
        );
        let lock = idx
            .resolve(&[DependencySpec::parse("a", ">=1.0.0").unwrap()])
            .unwrap();
        assert_eq!(lock.get("a").unwrap().version, SemVer::new(1, 0, 0));
        assert!(lock.get("b").is_none());
    }

    #[test]
    fn dependency_cycle_is_detected() {
        let mut idx = RegistryIndex::new();
        idx.publish(
            PackageManifest::new("pkg-a", SemVer::new(1, 0, 0), sha256(b"a"))
                .with_dep(DependencySpec::parse("pkg-b", "^1.0.0").unwrap()),
        );
        idx.publish(
            PackageManifest::new("pkg-b", SemVer::new(1, 0, 0), sha256(b"b"))
                .with_dep(DependencySpec::parse("pkg-c", "^1.0.0").unwrap()),
        );
        idx.publish(
            PackageManifest::new("pkg-c", SemVer::new(1, 0, 0), sha256(b"c"))
                .with_dep(DependencySpec::parse("pkg-a", "^1.0.0").unwrap()),
        );

        let err = idx
            .resolve(&[DependencySpec::parse("pkg-a", "^1.0.0").unwrap()])
            .unwrap_err();

        assert_eq!(
            err,
            ResolveError::CycleDetected {
                cycle: vec![
                    String::from("pkg-a"),
                    String::from("pkg-b"),
                    String::from("pkg-c"),
                    String::from("pkg-a"),
                ]
            }
        );
    }

    #[test]
    fn yanked_versions_are_skipped_during_resolution() {
        let mut idx = RegistryIndex::new();
        idx.publish(
            PackageManifest::new("netstack", SemVer::new(1, 2, 0), sha256(b"net-1.2.0"))
                .with_yanked(true),
        );
        idx.publish(PackageManifest::new(
            "netstack",
            SemVer::new(1, 1, 5),
            sha256(b"net-1.1.5"),
        ));

        let lock = idx
            .resolve(&[DependencySpec::parse("netstack", "^1.0.0").unwrap()])
            .expect("should select non-yanked 1.1.5");
        assert_eq!(lock.get("netstack").unwrap().version, SemVer::new(1, 1, 5));
    }

    #[test]
    fn airgap_bundle_export_serialize_verify_and_import_round_trip() {
        let core_blob = b"SEXPKG01-core-lib-bytes-0123456789".to_vec();
        let app_blob = b"SEXPKG01-silk-browser-bytes-abcdef".to_vec();

        let mut idx = RegistryIndex::new();
        idx.publish(PackageManifest::new(
            "core-lib",
            SemVer::new(0, 4, 2),
            sha256(&core_blob),
        ));
        idx.publish(
            PackageManifest::new("silk-browser", SemVer::new(2, 1, 0), sha256(&app_blob))
                .with_dep(DependencySpec::parse("core-lib", "^0.4.0").unwrap()),
        );

        let lockfile = idx
            .resolve(&[DependencySpec::parse("silk-browser", "^2.0.0").unwrap()])
            .expect("resolve should succeed");

        let mut blobs = BTreeMap::new();
        blobs.insert(String::from("core-lib"), core_blob.clone());
        blobs.insert(String::from("silk-browser"), app_blob.clone());

        let bundle = AirGapBundle::export(lockfile.clone(), &blobs).expect("export should succeed");
        bundle.verify().expect("bundle should verify");

        let wire = bundle.to_bytes();
        let imported = AirGapBundle::from_bytes(&wire).expect("from_bytes should succeed");
        assert_eq!(imported, bundle);

        let store = imported
            .import_into_store()
            .expect("import_into_store should succeed");
        assert_eq!(store.len(), 2);
        assert_eq!(store.get(&sha256(&core_blob)), Some(&core_blob));
        assert_eq!(store.get(&sha256(&app_blob)), Some(&app_blob));
    }

    #[test]
    fn airgap_bundle_rejects_tampered_bytes_and_mismatched_blobs() {
        let blob = b"SEXPKG01-trusted-binary".to_vec();
        let mut idx = RegistryIndex::new();
        idx.publish(PackageManifest::new(
            "audit-tool",
            SemVer::new(1, 0, 0),
            sha256(&blob),
        ));
        let lockfile = idx
            .resolve(&[DependencySpec::parse("audit-tool", "=1.0.0").unwrap()])
            .unwrap();

        // Exporting with a wrong blob fails immediately.
        let mut wrong_blobs = BTreeMap::new();
        wrong_blobs.insert(String::from("audit-tool"), b"evil-binary".to_vec());
        assert!(matches!(
            AirGapBundle::export(lockfile.clone(), &wrong_blobs),
            Err(AirGapError::BlobDigestMismatch { .. })
        ));

        // Flipping a single bit in the serialized wire format is caught on import.
        let mut good_blobs = BTreeMap::new();
        good_blobs.insert(String::from("audit-tool"), blob);
        let bundle = AirGapBundle::export(lockfile, &good_blobs).unwrap();
        let mut corrupted_wire = bundle.to_bytes();
        let mid = corrupted_wire.len() / 2;
        corrupted_wire[mid] ^= 0x01;

        assert!(matches!(
            AirGapBundle::from_bytes(&corrupted_wire),
            Err(AirGapError::BundleDigestMismatch { .. })
        ));
    }

    #[test]
    fn airgap_bundle_rejects_oom_bomb_pkg_count() {
        // 80-byte hostile wire input: valid magic, schema=1, dummy lockfile_sha256,
        // pkg_count = u32::MAX, and a valid trailing SHA-256 self-hash over the 48-byte body.
        let mut body = Vec::with_capacity(48);
        body.extend_from_slice(&AIRGAP_MAGIC);
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&[0x42u8; 32]);
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        let trailer = sha256(&body);
        let mut bomb = body;
        bomb.extend_from_slice(&trailer);
        assert_eq!(bomb.len(), 80);

        assert_eq!(
            AirGapBundle::from_bytes(&bomb),
            Err(AirGapError::LimitExceeded)
        );

        // Count within AIRGAP_MAX_PACKAGES but impossible for remaining bytes must fail
        // BEFORE allocating any package entries.
        let mut body2 = Vec::with_capacity(48);
        body2.extend_from_slice(&AIRGAP_MAGIC);
        body2.extend_from_slice(&1u32.to_le_bytes());
        body2.extend_from_slice(&[0x42u8; 32]);
        body2.extend_from_slice(&(AIRGAP_MAX_PACKAGES as u32).to_le_bytes());
        let mut bomb2 = body2.clone();
        bomb2.extend_from_slice(&sha256(&body2));
        assert_eq!(
            AirGapBundle::from_bytes(&bomb2),
            Err(AirGapError::Truncated)
        );
    }

    #[test]
    fn airgap_bundle_rejects_dep_count_bomb_overflow_len_duplicates_and_path_traversal() {
        let wrap = |body: Vec<u8>| {
            let sig = sha256(&body);
            let mut out = body;
            out.extend_from_slice(&sig);
            out
        };
        let push_pkg_prefix = |body: &mut Vec<u8>, name: &str, artifact_path: &str, payload: &[u8]| {
            body.extend_from_slice(&(name.len() as u16).to_le_bytes());
            body.extend_from_slice(name.as_bytes());
            body.extend_from_slice(&1u32.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(&(artifact_path.len() as u16).to_le_bytes());
            body.extend_from_slice(artifact_path.as_bytes());
            body.extend_from_slice(&sha256(payload));
        };

        // 1. dep_count = u16::MAX bomb (exceeds AIRGAP_MAX_DEPS_PER_PACKAGE).
        let mut b = Vec::new();
        b.extend_from_slice(&AIRGAP_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 32]);
        b.extend_from_slice(&1u32.to_le_bytes());
        push_pkg_prefix(&mut b, "app", "packages/app-1.0.0.sexpkg", b"ok");
        b.extend_from_slice(&u16::MAX.to_le_bytes());
        assert_eq!(
            AirGapBundle::from_bytes(&wrap(b)),
            Err(AirGapError::LimitExceeded)
        );

        // 2. dep_count within cap but impossible for remaining bytes.
        let mut b = Vec::new();
        b.extend_from_slice(&AIRGAP_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 32]);
        b.extend_from_slice(&1u32.to_le_bytes());
        push_pkg_prefix(&mut b, "app", "packages/app-1.0.0.sexpkg", b"ok");
        b.extend_from_slice(&50u16.to_le_bytes());
        assert_eq!(
            AirGapBundle::from_bytes(&wrap(b)),
            Err(AirGapError::Truncated)
        );

        // 3. u64 payload_len > u32::MAX (would silently truncate to 2 on 32-bit targets).
        let mut b = Vec::new();
        b.extend_from_slice(&AIRGAP_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 32]);
        b.extend_from_slice(&1u32.to_le_bytes());
        push_pkg_prefix(&mut b, "app", "packages/app-1.0.0.sexpkg", b"ok");
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&(((1u64 << 32) + 2)).to_le_bytes());
        b.extend_from_slice(b"ok");
        assert_eq!(
            AirGapBundle::from_bytes(&wrap(b)),
            Err(AirGapError::LimitExceeded)
        );

        // 4. Path traversal in artifact_path rejected on both export and from_bytes.
        let payload = b"evil-path".to_vec();
        let pkg_bad_path = LockedPackage {
            name: String::from("app"),
            version: SemVer::new(1, 0, 0),
            sha256: sha256(&payload),
            artifact_path: String::from("../../etc/passwd"),
            dependencies: Vec::new(),
        };
        let lf_bad = ResolvedLockfile::from_packages(vec![pkg_bad_path]);
        let mut blobs = BTreeMap::new();
        blobs.insert(String::from("app"), payload.clone());
        assert!(matches!(
            AirGapBundle::export(lf_bad.clone(), &blobs),
            Err(AirGapError::InvalidArtifactPath(_))
        ));

        let mut b = Vec::new();
        b.extend_from_slice(&AIRGAP_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&lf_bad.lockfile_sha256);
        b.extend_from_slice(&1u32.to_le_bytes());
        push_pkg_prefix(&mut b, "app", "../../etc/passwd", &payload);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        b.extend_from_slice(&payload);
        assert!(matches!(
            AirGapBundle::from_bytes(&wrap(b)),
            Err(AirGapError::InvalidArtifactPath(_))
        ));

        // 5. Duplicate package names rejected instead of silently overwriting blobs.
        let p1 = b"first".to_vec();
        let p2 = b"second".to_vec();
        let lf_dup = ResolvedLockfile::from_packages(vec![
            LockedPackage {
                name: String::from("dup"),
                version: SemVer::new(1, 0, 0),
                sha256: sha256(&p1),
                artifact_path: String::from("packages/dup-1.0.0.sexpkg"),
                dependencies: Vec::new(),
            },
            LockedPackage {
                name: String::from("dup"),
                version: SemVer::new(2, 0, 0),
                sha256: sha256(&p2),
                artifact_path: String::from("packages/dup-2.0.0.sexpkg"),
                dependencies: Vec::new(),
            },
        ]);
        let mut dup_blobs = BTreeMap::new();
        dup_blobs.insert(String::from("dup"), p1.clone());
        assert!(matches!(
            AirGapBundle::export(lf_dup.clone(), &dup_blobs),
            Err(AirGapError::DuplicatePackage(_))
        ));

        let mut b = Vec::new();
        b.extend_from_slice(&AIRGAP_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&lf_dup.lockfile_sha256);
        b.extend_from_slice(&2u32.to_le_bytes());
        push_pkg_prefix(&mut b, "dup", "packages/dup-1.0.0.sexpkg", &p1);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&(p1.len() as u64).to_le_bytes());
        b.extend_from_slice(&p1);
        push_pkg_prefix(&mut b, "dup", "packages/dup-2.0.0.sexpkg", &p2);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&(p2.len() as u64).to_le_bytes());
        b.extend_from_slice(&p2);
        assert!(matches!(
            AirGapBundle::from_bytes(&wrap(b)),
            Err(AirGapError::DuplicatePackage(_))
        ));

        // 6. Extra unreferenced blob inserted into AirGapBundle::blobs fails verify().
        let good = b"good-pkg".to_vec();
        let lf_good = ResolvedLockfile::from_packages(vec![LockedPackage {
            name: String::from("ok"),
            version: SemVer::new(1, 0, 0),
            sha256: sha256(&good),
            artifact_path: String::from("packages/ok-1.0.0.sexpkg"),
            dependencies: Vec::new(),
        }]);
        let mut good_blobs = BTreeMap::new();
        good_blobs.insert(String::from("ok"), good);
        let mut bundle = AirGapBundle::export(lf_good, &good_blobs).unwrap();
        bundle.blobs.insert(String::from("smuggled"), b"evil".to_vec());
        assert_eq!(bundle.verify(), Err(AirGapError::TrailingBytes));
    }

    #[test]
    fn airgap_bundle_signed_ed25519_round_trip_and_fail_closed_checks() {
        let seed = [0x5Au8; 32];
        let other_seed = [0x99u8; 32];
        let pk = crate::public_key(seed);
        let other_pk = crate::public_key(other_seed);

        let blob = b"SEXPKG01-authenticated-offline-payload".to_vec();
        let mut idx = RegistryIndex::new();
        idx.publish(PackageManifest::new(
            "kernel-patch",
            SemVer::new(3, 2, 1),
            sha256(&blob),
        ));
        let lockfile = idx
            .resolve(&[DependencySpec::parse("kernel-patch", "=3.2.1").unwrap()])
            .unwrap();
        let mut blobs = BTreeMap::new();
        blobs.insert(String::from("kernel-patch"), blob.clone());

        let bundle = AirGapBundle::export(lockfile, &blobs).unwrap();
        let unsigned = bundle.to_bytes();
        let signed = bundle.to_signed_bytes(seed).unwrap();

        // Valid signed bundle authenticates and round-trips identically.
        let (imported, signer) = AirGapBundle::from_signed_bytes(&signed, &[pk]).unwrap();
        assert_eq!(signer, pk);
        assert_eq!(imported, bundle);
        let (store, store_signer) = AirGapBundle::import_signed_into_store(&signed, &[pk]).unwrap();
        assert_eq!(store_signer, pk);
        assert_eq!(store.get(&sha256(&blob)), Some(&blob));

        // Unsigned SEXAIR01 bundle MUST fail closed in signed verifier.
        assert_eq!(
            AirGapBundle::from_signed_bytes(&unsigned, &[pk]),
            Err(AirGapError::Unsigned)
        );
        // Signed SEXAIR02 bundle MUST NOT silently downgrade through unsigned from_bytes.
        assert_eq!(
            AirGapBundle::from_bytes(&signed),
            Err(AirGapError::SignatureRequired)
        );
        // Valid signature from untrusted publisher MUST be rejected.
        assert_eq!(
            AirGapBundle::from_signed_bytes(&signed, &[other_pk]),
            Err(AirGapError::UntrustedPublisher)
        );
        assert_eq!(
            AirGapBundle::from_signed_bytes(&signed, &[]),
            Err(AirGapError::UntrustedPublisher)
        );
        // Any single-bit flip in body or signature fails BEFORE body parsing.
        let mut tampered_body = signed.clone();
        tampered_body[20] ^= 0x01;
        assert_eq!(
            AirGapBundle::from_signed_bytes(&tampered_body, &[pk]),
            Err(AirGapError::InvalidSignature)
        );
        let mut tampered_sig = signed.clone();
        let last = tampered_sig.len() - 1;
        tampered_sig[last] ^= 0x80;
        assert_eq!(
            AirGapBundle::from_signed_bytes(&tampered_sig, &[pk]),
            Err(AirGapError::InvalidSignature)
        );
    }
}
