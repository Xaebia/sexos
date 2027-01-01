// SPDX-License-Identifier: GPL-3.0-only
//! Signed third-party app catalogue manifest with BLAKE3 CAS verification,
//! monotonic anti-downgrade epochs, and optional dual-mandatory PQ hybrid
//! (`Ed25519 + ML-DSA-87`, FIPS 204) signatures (feature `pq`).
//!
//! Canonical format (`catalogue.txt`):
//! ```text
//! # SexOS signed catalogue v1
//! repo=friends
//! epoch=3
//! publisher=<64-hex-ed25519-pk>
//! entry name=widget version=1.0 program=widget file=widget-1.0.sexpkg bytes=4096 sha256=<64-hex> blake3=hash://blake3:<64-hex> grants=none summary=Widget app
//! ```
//!
//! Detached signature (`catalogue.sig`):
//! - `ED25519:<128-hex>` (or legacy bare `<128-hex>` / raw 64-byte Ed25519)
//! - `HYBRID1:<hex>` (`Ed25519` 64B + `ML-DSA-87` 4627B via `sex-crypt::hybrid`, feature `pq`)
//!
//! Every verification rejects unsigned, tampered, untrusted, downgraded (epoch or
//! signature-suite downgrade), or digest-mismatched payloads before any extraction
//! or filesystem graft can occur.

use crate::blake3_cas::{Blake3CasIndex, Blake3Digest, HASH_URI_PREFIX};
use crate::{hex, unhex, valid_name, valid_rel, Error, Layout, Manifest, Version, GRANTS};
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};
use sha2::{Digest, Sha256};

/// Domain separator for classical Ed25519 catalogue signatures.
pub const CATALOGUE_DOMAIN: &[u8] = b"SexOS third-party catalogue v1\0";
/// Domain separator for hybrid Ed25519 + ML-DSA-87 catalogue signatures (<=200 bytes).
pub const CATALOGUE_HYBRID_DOMAIN: &[u8] = b"sexos.pkg.catalogue.v1";

pub const CATALOGUE_FILE: &str = "catalogue.txt";
pub const CATALOGUE_SIG_FILE: &str = "catalogue.sig";
pub const CATALOGUE_MAX_BYTES: usize = 256 * 1024;
pub const CATALOGUE_ENTRIES_MAX: usize = 1024;
pub const CATALOGUE_SIG_MAX_BYTES: usize = 16 * 1024;
pub const SIG_PREFIX_ED25519: &str = "ED25519:";
pub const SIG_PREFIX_HYBRID: &str = "HYBRID1:";

/// Failure reasons returned when verifying a third-party catalogue or package entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogueError {
    /// Catalogue signature file is empty or missing.
    Unsigned,
    /// Catalogue exceeds [`CATALOGUE_MAX_BYTES`].
    TooLarge,
    /// Signature bytes are malformed or verification failed (tampered content or sig).
    InvalidSignature,
    /// Signature verified cryptographically, but the signer key is not trusted.
    UntrustedKey,
    /// Signature suite is unrecognized or requires the `pq` crate feature.
    UnsupportedSignatureScheme,
    /// Policy requires PQ hybrid signatures, but only a classical Ed25519 signature was given.
    SignatureDowngrade,
    /// Catalogue manifest syntax or required field validation failed.
    Malformed(&'static str),
    /// Manifest `repo` did not match the expected repository name.
    RepoMismatch { expected: String, actual: String },
    /// Catalogue `epoch` is strictly lower than the trusted monotonic floor.
    EpochDowngrade { seen: u64, min_required: u64 },
    /// Package byte length did not match the signed catalogue entry.
    SizeMismatch { expected: u64, actual: u64 },
    /// Package SHA-256 digest did not match the signed catalogue entry.
    Sha256Mismatch,
    /// Package or asset BLAKE3-256 digest did not match its `hash://blake3:<hex>` URI.
    Blake3Mismatch,
    /// Embedded `.sexpkg` manifest disagrees with its signed catalogue entry.
    ManifestMismatch(&'static str),
    /// Underlying `.sexpkg` archive error (magic, layout, signature, untrusted key).
    Package(Error),
    /// Attempted to install a lower version than currently installed without `allow_downgrade`.
    VersionDowngrade { installed: Version, incoming: Version },
    /// Existing `/bin/<program>` belongs to a different package.
    ProgramConflict { program: String, owner: String },
}

impl CatalogueError {
    pub fn why(&self) -> &'static str {
        match self {
            Self::Unsigned => "The catalogue is unsigned.",
            Self::TooLarge => "The catalogue exceeds the maximum allowed size.",
            Self::InvalidSignature => "The catalogue signature is invalid or the manifest was tampered with.",
            Self::UntrustedKey => "The catalogue is signed by a key this system does not trust.",
            Self::UnsupportedSignatureScheme => "The catalogue uses an unsupported signature scheme.",
            Self::SignatureDowngrade => "The catalogue used classical Ed25519 when PQ hybrid signatures are required.",
            Self::Malformed(msg) | Self::ManifestMismatch(msg) => msg,
            Self::RepoMismatch { .. } => "The catalogue repository name does not match the configured repository.",
            Self::EpochDowngrade { .. } => "The catalogue epoch is older than the last trusted epoch (downgrade refused).",
            Self::SizeMismatch { .. } => "The package size does not match the signed catalogue entry.",
            Self::Sha256Mismatch => "The package SHA-256 digest does not match the signed catalogue entry.",
            Self::Blake3Mismatch => "The BLAKE3 content-addressed digest does not match the signed catalogue entry.",
            Self::Package(e) => e.why(),
            Self::VersionDowngrade { .. } => "The incoming package version is older than the installed version (downgrade refused).",
            Self::ProgramConflict { .. } => "The target program name is already owned by another package.",
        }
    }
}

impl fmt::Display for CatalogueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EpochDowngrade { seen, min_required } => {
                write!(f, "catalogue epoch downgrade refused: seen {seen}, need >= {min_required}")
            }
            Self::VersionDowngrade { installed, incoming } => {
                write!(f, "version downgrade refused: installed {installed}, incoming {incoming}")
            }
            Self::RepoMismatch { expected, actual } => {
                write!(f, "repo mismatch: expected '{expected}', got '{actual}'")
            }
            Self::ProgramConflict { program, owner } => {
                write!(f, "program '{program}' is owned by '{owner}'")
            }
            Self::SizeMismatch { expected, actual } => {
                write!(f, "size mismatch: expected {expected} bytes, got {actual}")
            }
            _ => f.write_str(self.why()),
        }
    }
}

/// Content-addressed picture asset declared in a signed catalogue entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogueAsset {
    pub file: String,
    pub sha256: [u8; 32],
    pub blake3_uri: String,
}

impl CatalogueAsset {
    pub fn from_bytes(file: impl Into<String>, bytes: &[u8]) -> Result<Self, CatalogueError> {
        let file = file.into();
        if !valid_rel(&file) || !crate::index::is_picture(&file) {
            return Err(CatalogueError::Malformed("Catalogue icon must be a relative picture path."));
        }
        let sha256: [u8; 32] = Sha256::digest(bytes).into();
        let blake3_uri = Blake3Digest::hash(bytes).to_uri();
        Ok(Self { file, sha256, blake3_uri })
    }

    fn push_encoded(&self, out: &mut String) {
        let b3_hex = self
            .blake3_uri
            .strip_prefix(HASH_URI_PREFIX)
            .unwrap_or(self.blake3_uri.as_str());
        out.push_str(&self.file);
        out.push(':');
        crate::push_hex_32(out, &self.sha256);
        out.push(':');
        out.push_str(b3_hex);
    }

    fn parse(raw: &str) -> Result<Self, CatalogueError> {
        let mut parts = raw.rsplitn(3, ':');
        let b3_hex = parts
            .next()
            .ok_or(CatalogueError::Malformed("Catalogue asset missing BLAKE3 digest."))?;
        let sha_hex = parts
            .next()
            .ok_or(CatalogueError::Malformed("Catalogue asset missing SHA-256 digest."))?;
        let file = parts
            .next()
            .ok_or(CatalogueError::Malformed("Catalogue asset missing file path."))?;
        if !valid_rel(file) || !crate::index::is_picture(file) {
            return Err(CatalogueError::Malformed("Catalogue asset path is not a safe picture path."));
        }
        let sha256 = unhex::<32>(sha_hex.as_bytes())
            .ok_or(CatalogueError::Malformed("Catalogue asset SHA-256 is not 64 hex digits."))?;
        let b3 = Blake3Digest::from_hex(b3_hex)
            .ok_or(CatalogueError::Malformed("Catalogue asset BLAKE3 digest is not 64 hex digits."))?;
        Ok(Self {
            file: file.to_string(),
            sha256,
            blake3_uri: b3.to_uri(),
        })
    }
}

/// One signed package entry inside a [`CatalogueManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogueEntry {
    pub name: String,
    pub program: String,
    pub version: Version,
    pub file: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub blake3_uri: String,
    pub grants: u32,
    pub license: String,
    pub category: String,
    pub depends: Vec<String>,
    pub icon: Option<CatalogueAsset>,
    pub min_epoch: u64,
    pub summary: String,
}

impl CatalogueEntry {
    /// Builds an entry directly from a verified `.sexpkg` archive and its filename.
    pub fn from_package(
        file: impl Into<String>,
        pkg_bytes: &[u8],
        trusted: &[[u8; 32]],
    ) -> Result<Self, CatalogueError> {
        let file = file.into();
        if !valid_rel(&file) || !file.ends_with(".sexpkg") {
            return Err(CatalogueError::Malformed("Entry file must be a relative .sexpkg path."));
        }
        let (layout, _) = crate::verify(pkg_bytes, trusted).map_err(CatalogueError::Package)?;
        let m = layout.manifest;
        Ok(Self {
            name: m.name,
            program: m.program,
            version: m.version,
            file,
            bytes: pkg_bytes.len() as u64,
            sha256: Sha256::digest(pkg_bytes).into(),
            blake3_uri: Blake3Digest::hash(pkg_bytes).to_uri(),
            grants: m.grants,
            license: m.license,
            category: String::new(),
            depends: Vec::new(),
            icon: None,
            min_epoch: 0,
            summary: m.summary,
        })
    }

    fn format_line_into(&self, s: &mut String) {
        let _ = write!(
            s,
            "entry name={} version={} program={} file={} bytes={} sha256=",
            self.name, self.version, self.program, self.file, self.bytes,
        );
        crate::push_hex_32(s, &self.sha256);
        s.push_str(" blake3=");
        s.push_str(&self.blake3_uri);
        s.push_str(" grants=");
        s.push_str(crate::grant_words_str(self.grants));
        if !self.license.is_empty() {
            s.push_str(" license=");
            s.push_str(&crate::index::encode(&self.license));
        }
        if !self.category.is_empty() {
            s.push_str(" category=");
            s.push_str(&self.category);
        }
        if !self.depends.is_empty() {
            s.push_str(" depends=");
            for (idx, dep) in self.depends.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                s.push_str(dep);
            }
        }
        if let Some(icon) = &self.icon {
            s.push_str(" icon=");
            icon.push_encoded(s);
        }
        if self.min_epoch > 0 {
            let _ = write!(s, " min_epoch={}", self.min_epoch);
        }
        s.push_str(" summary=");
        if !self.summary.bytes().any(|b| b < 0x20 || b >= 0x7F) {
            s.push_str(&self.summary);
        } else {
            for c in self.summary.chars().filter(|c| !c.is_control()) {
                s.push(c);
            }
        }
        s.push('\n');
    }

    fn parse_line_into<'a>(
        rest: &'a str,
        kvs: &mut Vec<(&'a str, &'a str)>,
    ) -> Result<(Self, &'a str, &'a str), CatalogueError> {
        let summary = crate::index::fields_into(rest, kvs)
            .map_err(|_| CatalogueError::Malformed("Catalogue entry field lacks '='."))?;
        let mut name = None;
        let mut program = None;
        let mut version = None;
        let mut file = None;
        let mut bytes = None;
        let mut sha256 = None;
        let mut blake3_uri = None;
        let mut grants = 0u32;
        let mut license = String::new();
        let mut category = String::new();
        let mut depends = Vec::new();
        let mut icon = None;
        let mut min_epoch = 0u64;

        for &(k, v) in kvs.iter() {
            match k {
                "name" if valid_name(v) => name = Some(v),
                "program" if valid_name(v) => program = Some(v),
                "version" => {
                    version = Version::parse(v);
                }
                "file" if valid_rel(v) && v.ends_with(".sexpkg") => file = Some(v),
                "bytes" => bytes = v.parse::<u64>().ok().filter(|&n| n > 0),
                "sha256" => sha256 = unhex::<32>(v.as_bytes()),
                "blake3" => {
                    Blake3Digest::parse_uri(v)
                        .map_err(|_| CatalogueError::Malformed("Catalogue entry has invalid hash://blake3: URI."))?;
                    blake3_uri = Some(v);
                }
                "grants" => {
                    for g in v.split(',').filter(|g| *g != "none" && !g.is_empty()) {
                        let bit = GRANTS
                            .iter()
                            .find(|x| x.1 == g)
                            .ok_or(CatalogueError::Malformed("Catalogue entry requests an unknown grant."))?
                            .0;
                        grants |= bit;
                    }
                }
                "license" => license = crate::index::decode(v),
                "category" if valid_name(v) => category = v.to_string(),
                "depends" => {
                    for d in v.split(',').filter(|d| !d.is_empty()) {
                        if !valid_name(d) {
                            return Err(CatalogueError::Malformed("Catalogue dependency name is invalid."));
                        }
                        if !depends.iter().any(|x| x == d) {
                            depends.push(d.to_string());
                        }
                    }
                }
                "icon" => icon = Some(CatalogueAsset::parse(v)?),
                "min_epoch" => {
                    min_epoch = v
                        .parse::<u64>()
                        .map_err(|_| CatalogueError::Malformed("Catalogue min_epoch must be a non-negative integer."))?;
                }
                _ => {
                    return Err(CatalogueError::Malformed("Catalogue entry has an invalid or unknown required field."));
                }
            }
        }

        let (Some(name_ref), Some(version), Some(file_ref), Some(bytes), Some(sha256), Some(b3_ref)) =
            (name, version, file, bytes, sha256, blake3_uri)
        else {
            return Err(CatalogueError::Malformed(
                "Catalogue entry lacks name, version, file, bytes, sha256, or blake3.",
            ));
        };
        let prog_ref = program.unwrap_or(name_ref);
        let summary = if summary.len() <= 120 && !summary.bytes().any(|b| b < 0x20 || b >= 0x7F) {
            summary.to_string()
        } else {
            summary
                .chars()
                .filter(|c| !c.is_control())
                .take(120)
                .collect()
        };
        Ok((
            Self {
                name: name_ref.to_string(),
                program: prog_ref.to_string(),
                version,
                file: file_ref.to_string(),
                bytes,
                sha256,
                blake3_uri: b3_ref.to_string(),
                grants,
                license,
                category,
                depends,
                icon,
                min_epoch,
                summary,
            },
            name_ref,
            prog_ref,
        ))
    }
}

/// Signed third-party app catalogue manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogueManifest {
    pub repo: String,
    pub epoch: u64,
    pub publisher: [u8; 32],
    pub entries: Vec<CatalogueEntry>,
}

impl CatalogueManifest {
    pub fn new(repo: impl Into<String>, epoch: u64, publisher: [u8; 32], mut entries: Vec<CatalogueEntry>) -> Self {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            repo: repo.into(),
            epoch,
            publisher,
            entries,
        }
    }

    /// Looks up a package entry by package name.
    pub fn get(&self, name: &str) -> Option<&CatalogueEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Serializes the manifest in deterministic canonical form (entries sorted by name).
    pub fn to_canonical_text(&self) -> String {
        let mut out = String::with_capacity(128 + self.entries.len() * 256);
        let _ = write!(
            out,
            "# SexOS signed catalogue v1\nrepo={}\nepoch={}\npublisher=",
            self.repo, self.epoch
        );
        crate::push_hex_32(&mut out, &self.publisher);
        out.push('\n');
        let already_sorted = self.entries.windows(2).all(|w| w[0].name <= w[1].name);
        if already_sorted {
            for e in &self.entries {
                e.format_line_into(&mut out);
            }
        } else {
            let mut sorted: Vec<&CatalogueEntry> = self.entries.iter().collect();
            sorted.sort_by(|a, b| a.name.cmp(&b.name));
            for e in sorted {
                e.format_line_into(&mut out);
            }
        }
        out
    }

    /// Parses and validates a canonical catalogue manifest without verifying its signature.
    ///
    /// Callers MUST use [`verify_catalogue`] before trusting any entry.
    pub fn parse(text: &str) -> Result<Self, CatalogueError> {
        if text.len() > CATALOGUE_MAX_BYTES {
            return Err(CatalogueError::TooLarge);
        }
        let mut repo = None;
        let mut epoch = None;
        let mut publisher = None;
        let mut entries: Vec<CatalogueEntry> = Vec::new();
        let mut seen_names: BTreeSet<&str> = BTreeSet::new();
        let mut seen_programs: BTreeSet<&str> = BTreeSet::new();
        let mut kvs: Vec<(&str, &str)> = Vec::with_capacity(16);
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            if let Some(rest) = line.strip_prefix("entry ") {
                if entries.len() >= CATALOGUE_ENTRIES_MAX {
                    return Err(CatalogueError::TooLarge);
                }
                let (entry, name_ref, prog_ref) = CatalogueEntry::parse_line_into(rest, &mut kvs)?;
                if !seen_names.insert(name_ref) || !seen_programs.insert(prog_ref) {
                    return Err(CatalogueError::Malformed("Catalogue names one package or program twice."));
                }
                entries.push(entry);
            } else {
                let (k, v) = line
                    .split_once('=')
                    .ok_or(CatalogueError::Malformed("Catalogue header line has no '='."))?;
                match k.trim() {
                    "repo" if valid_name(v.trim()) => {
                        if repo.is_some() {
                            return Err(CatalogueError::Malformed("Duplicate catalogue 'repo' header."));
                        }
                        repo = Some(v.trim().to_string());
                    }
                    "epoch" => {
                        if epoch.is_some() {
                            return Err(CatalogueError::Malformed("Duplicate catalogue 'epoch' header."));
                        }
                        epoch = Some(
                            v.trim()
                                .parse::<u64>()
                                .map_err(|_| CatalogueError::Malformed("Catalogue 'epoch' header is not a valid u64."))?,
                        );
                    }
                    "publisher" => {
                        if publisher.is_some() {
                            return Err(CatalogueError::Malformed("Duplicate catalogue 'publisher' header."));
                        }
                        publisher = Some(
                            unhex::<32>(v.trim().as_bytes())
                                .ok_or(CatalogueError::Malformed("Catalogue 'publisher' header is not 64 hex chars."))?,
                        );
                    }
                    _ => return Err(CatalogueError::Malformed("Catalogue has an unknown header field.")),
                }
            }
        }
        let (Some(repo), Some(epoch), Some(publisher)) = (repo, epoch, publisher) else {
            return Err(CatalogueError::Malformed("Catalogue lacks repo, epoch, or publisher."));
        };
        Ok(Self { repo, epoch, publisher, entries })
    }
}

/// Trust policy enforced during [`verify_catalogue`].
#[derive(Clone, Debug, Default)]
pub struct TrustPolicy {
    pub expected_repo: Option<String>,
    pub trusted_ed25519: Vec<[u8; 32]>,
    #[cfg(feature = "pq")]
    pub trusted_hybrid: Vec<Vec<u8>>,
    /// When `true`, classical-only `ED25519:` signatures are rejected as [`CatalogueError::SignatureDowngrade`].
    pub require_pq: bool,
    /// Minimum acceptable monotonic catalogue `epoch`.
    pub min_epoch: u64,
}

impl TrustPolicy {
    pub fn ed25519(key: [u8; 32], min_epoch: u64) -> Self {
        Self {
            expected_repo: None,
            trusted_ed25519: alloc::vec![key],
            #[cfg(feature = "pq")]
            trusted_hybrid: Vec::new(),
            require_pq: false,
            min_epoch,
        }
    }

    pub fn with_repo(mut self, repo: impl Into<String>) -> Self {
        self.expected_repo = Some(repo.into());
        self
    }

    #[cfg(feature = "pq")]
    pub fn hybrid(ed_pk: [u8; 32], hybrid_vk_bytes: Vec<u8>, min_epoch: u64) -> Self {
        Self {
            expected_repo: None,
            trusted_ed25519: alloc::vec![ed_pk],
            trusted_hybrid: alloc::vec![hybrid_vk_bytes],
            require_pq: true,
            min_epoch,
        }
    }
}

/// Signs a catalogue manifest with classical Ed25519 and formats `ED25519:<128-hex>\n`.
pub fn sign_catalogue_ed25519(manifest_bytes: &[u8], seed: [u8; 32]) -> String {
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    let mut msg = Vec::with_capacity(CATALOGUE_DOMAIN.len() + manifest_bytes.len());
    msg.extend_from_slice(CATALOGUE_DOMAIN);
    msg.extend_from_slice(manifest_bytes);
    let sig = kp.sk.sign(&msg, None);
    format!("{SIG_PREFIX_ED25519}{}\n", hex(sig.as_ref()))
}

/// Signs a catalogue manifest with dual-mandatory `Ed25519 + ML-DSA-87` (FIPS 204).
#[cfg(feature = "pq")]
pub fn sign_catalogue_hybrid(
    manifest_bytes: &[u8],
    ed_seed: [u8; 32],
    mldsa_seed: [u8; 32],
) -> Result<String, CatalogueError> {
    let sk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed);
    let sig = sk
        .sign(CATALOGUE_HYBRID_DOMAIN, manifest_bytes)
        .map_err(|_| CatalogueError::InvalidSignature)?;
    Ok(format!("{SIG_PREFIX_HYBRID}{}\n", hex(&sig.to_bytes())))
}

/// Verifies a detached catalogue signature, trust root, optional repo binding, and
/// monotonic anti-downgrade epoch BEFORE returning any parsed entries.
pub fn verify_catalogue(
    manifest_bytes: &[u8],
    sig_bytes: &[u8],
    policy: &TrustPolicy,
) -> Result<CatalogueManifest, CatalogueError> {
    if manifest_bytes.len() > CATALOGUE_MAX_BYTES {
        return Err(CatalogueError::TooLarge);
    }
    if sig_bytes.len() > CATALOGUE_SIG_MAX_BYTES {
        return Err(CatalogueError::InvalidSignature);
    }
    let sig_trimmed = sig_bytes.trim_ascii();
    if sig_bytes.is_empty() || (sig_bytes.len() != 64 && sig_trimmed.is_empty()) {
        return Err(CatalogueError::Unsigned);
    }

    let text = core::str::from_utf8(manifest_bytes)
        .map_err(|_| CatalogueError::Malformed("Catalogue manifest is not UTF-8."))?;

    if let Some(hex_body) = core::str::from_utf8(sig_trimmed)
        .ok()
        .and_then(|s| s.strip_prefix(SIG_PREFIX_HYBRID))
    {
        return verify_hybrid_catalogue(text, manifest_bytes, hex_body, policy);
    }

    if policy.require_pq {
        return Err(CatalogueError::SignatureDowngrade);
    }

    let raw_sig: [u8; 64] = if sig_bytes.len() == 64 {
        // Accept exact 64-byte raw binary Ed25519 signature without trimming binary bytes.
        sig_bytes.try_into().unwrap()
    } else if let Some(hex_body) = core::str::from_utf8(sig_trimmed)
        .ok()
        .and_then(|s| s.strip_prefix(SIG_PREFIX_ED25519))
    {
        unhex::<64>(hex_body.as_bytes()).ok_or(CatalogueError::InvalidSignature)?
    } else if sig_trimmed.len() == 128 {
        unhex::<64>(sig_trimmed).ok_or(CatalogueError::InvalidSignature)?
    } else {
        return Err(CatalogueError::UnsupportedSignatureScheme);
    };

    // Parse first only to inspect the declared publisher key; we immediately verify the
    // Ed25519 signature over the exact raw `manifest_bytes` before returning anything.
    let manifest = CatalogueManifest::parse(text)?;
    let mut msg = Vec::with_capacity(CATALOGUE_DOMAIN.len() + manifest_bytes.len());
    msg.extend_from_slice(CATALOGUE_DOMAIN);
    msg.extend_from_slice(manifest_bytes);
    let sig = ed25519_compact::Signature::new(raw_sig);
    ed25519_compact::PublicKey::new(manifest.publisher)
        .verify(&msg, &sig)
        .map_err(|_| CatalogueError::InvalidSignature)?;
    if !crate::ct_contains_key(&policy.trusted_ed25519, &manifest.publisher) {
        return Err(CatalogueError::UntrustedKey);
    }
    enforce_catalogue_policy(manifest, policy)
}

#[cfg(feature = "pq")]
fn verify_hybrid_catalogue(
    text: &str,
    manifest_bytes: &[u8],
    hex_body: &str,
    policy: &TrustPolicy,
) -> Result<CatalogueManifest, CatalogueError> {
    if hex_body.len() != sex_crypt::hybrid::HYBRID_SIG_LEN * 2 {
        return Err(CatalogueError::InvalidSignature);
    }
    let raw = crate::unhex_vec(hex_body.as_bytes()).ok_or(CatalogueError::InvalidSignature)?;
    let sig = sex_crypt::hybrid::HybridSignature::from_bytes(&raw)
        .map_err(|_| CatalogueError::InvalidSignature)?;
    let manifest = CatalogueManifest::parse(text)?;

    // Check against every trusted hybrid key matching the manifest's declared Ed25519 half.
    let mut saw_matching_key = false;
    let mut verified = false;
    for vk_bytes in &policy.trusted_hybrid {
        let Ok(pk_half): Result<[u8; 32], _> = vk_bytes.get(..32).unwrap_or(&[]).try_into() else {
            continue;
        };
        if vk_bytes.len() != sex_crypt::hybrid::HYBRID_VK_LEN
            || !crate::ct_eq_32(&pk_half, &manifest.publisher)
        {
            continue;
        }
        saw_matching_key = true;
        let vk = match sex_crypt::hybrid::HybridVerifyKey::from_bytes(vk_bytes) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if vk.verify(CATALOGUE_HYBRID_DOMAIN, manifest_bytes, &sig).is_ok() {
            verified = true;
            break;
        }
    }
    if !verified {
        return Err(if saw_matching_key {
            CatalogueError::InvalidSignature
        } else {
            CatalogueError::UntrustedKey
        });
    }
    enforce_catalogue_policy(manifest, policy)
}

#[cfg(not(feature = "pq"))]
fn verify_hybrid_catalogue(
    _text: &str,
    _manifest_bytes: &[u8],
    _hex_body: &str,
    _policy: &TrustPolicy,
) -> Result<CatalogueManifest, CatalogueError> {
    Err(CatalogueError::UnsupportedSignatureScheme)
}

fn enforce_catalogue_policy(
    manifest: CatalogueManifest,
    policy: &TrustPolicy,
) -> Result<CatalogueManifest, CatalogueError> {
    if let Some(expected) = &policy.expected_repo {
        if &manifest.repo != expected {
            return Err(CatalogueError::RepoMismatch {
                expected: expected.clone(),
                actual: manifest.repo,
            });
        }
    }
    if manifest.epoch < policy.min_epoch {
        return Err(CatalogueError::EpochDowngrade {
            seen: manifest.epoch,
            min_required: policy.min_epoch,
        });
    }
    for entry in &manifest.entries {
        if manifest.epoch < entry.min_epoch {
            return Err(CatalogueError::EpochDowngrade {
                seen: manifest.epoch,
                min_required: entry.min_epoch,
            });
        }
    }
    Ok(manifest)
}

/// Verifies a `.sexpkg` archive against a signed [`CatalogueEntry`] (size, SHA-256,
/// BLAKE3 CAS URI, Ed25519 signature, trust root, and manifest equality) before any
/// extraction or graft touches the store.
pub fn verify_package_for_entry(
    pkg_bytes: &[u8],
    entry: &CatalogueEntry,
    trusted_keys: &[[u8; 32]],
) -> Result<(Layout, Blake3Digest, [u8; 32]), CatalogueError> {
    let actual_size = pkg_bytes.len() as u64;
    if actual_size != entry.bytes {
        return Err(CatalogueError::SizeMismatch {
            expected: entry.bytes,
            actual: actual_size,
        });
    }
    let actual_sha: [u8; 32] = Sha256::digest(pkg_bytes).into();
    if !crate::ct_eq_32(&actual_sha, &entry.sha256) {
        return Err(CatalogueError::Sha256Mismatch);
    }
    let digest = Blake3CasIndex::verify_bytes_against_uri(&entry.blake3_uri, pkg_bytes)
        .map_err(|_| CatalogueError::Blake3Mismatch)?;
    let (layout, signer) = crate::verify(pkg_bytes, trusted_keys).map_err(CatalogueError::Package)?;
    let m: &Manifest = &layout.manifest;
    if m.name != entry.name {
        return Err(CatalogueError::ManifestMismatch("Package name does not match signed catalogue entry."));
    }
    if m.program != entry.program {
        return Err(CatalogueError::ManifestMismatch("Package program does not match signed catalogue entry."));
    }
    if m.version != entry.version {
        return Err(CatalogueError::ManifestMismatch("Package version does not match signed catalogue entry."));
    }
    if m.grants != entry.grants {
        return Err(CatalogueError::ManifestMismatch("Package requested grants do not match signed catalogue entry."));
    }
    Ok((layout, digest, signer))
}

/// Verifies a catalogue icon/picture payload against both SHA-256 and BLAKE3 CAS URI.
pub fn verify_asset_bytes(bytes: &[u8], asset: &CatalogueAsset) -> Result<Blake3Digest, CatalogueError> {
    let sha: [u8; 32] = Sha256::digest(bytes).into();
    if !crate::ct_eq_32(&sha, &asset.sha256) {
        return Err(CatalogueError::Sha256Mismatch);
    }
    Blake3CasIndex::verify_bytes_against_uri(&asset.blake3_uri, bytes)
        .map_err(|_| CatalogueError::Blake3Mismatch)
}

/// Transition classification for a package install/upgrade check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpgradeKind {
    Install,
    Reinstall,
    Upgrade { from: Version, to: Version },
    Downgrade { from: Version, to: Version },
}

/// Checks repository ownership, program collisions, and version anti-downgrade rules.
pub fn check_app_upgrade(
    existing_name: Option<&str>,
    existing_repo: Option<&str>,
    existing_version: Option<Version>,
    incoming: &Manifest,
    incoming_repo: &str,
    allow_downgrade: bool,
) -> Result<UpgradeKind, CatalogueError> {
    if let Some(owner) = existing_name {
        if owner != incoming.name {
            return Err(CatalogueError::ProgramConflict {
                program: incoming.program.clone(),
                owner: owner.to_string(),
            });
        }
        if let Some(repo) = existing_repo {
            if !crate::repo::may_replace(repo, incoming_repo) {
                return Err(CatalogueError::RepoMismatch {
                    expected: repo.to_string(),
                    actual: incoming_repo.to_string(),
                });
            }
        }
        if let Some(old_v) = existing_version {
            if incoming.version < old_v {
                if !allow_downgrade {
                    return Err(CatalogueError::VersionDowngrade {
                        installed: old_v,
                        incoming: incoming.version,
                    });
                }
                return Ok(UpgradeKind::Downgrade { from: old_v, to: incoming.version });
            }
            if incoming.version == old_v {
                return Ok(UpgradeKind::Reinstall);
            }
            return Ok(UpgradeKind::Upgrade { from: old_v, to: incoming.version });
        }
    }
    Ok(UpgradeKind::Install)
}
