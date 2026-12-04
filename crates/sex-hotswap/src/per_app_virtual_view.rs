// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Per-App Virtualized Server Views (zero-container, zero-root capability-routed overlays).
//!
//! Provides [`VirtualViewRegistry`], which manages per-application ([`AppPdId`])
//! isolated server views across three subsystems without Linux namespaces,
//! containers, or root privileges:
//!
//! 1. **Virtual Filesystem Overlay ([`VfsOverlayView`])**: Mount table mapping
//!    canonical virtual prefixes (`/app`, `/tmp`, `/data`) to shared read-only
//!    base layers plus a per-app copy-on-write (CoW) upper layer with whiteout
//!    tombstones and per-mount byte quotas. Strict canonical path normalization
//!    refuses `..` traversal, NUL bytes, relative paths, prefix-boundary tricks,
//!    and unmounted path escapes with [`ViewError::PathEscapeDenied`].
//! 2. **Virtual Network Namespace ([`NetViewPolicy`])**: Per-app egress/ingress
//!    IPv4 CIDR + port-range + protocol allowlist, per-app isolated loopback
//!    (`127.0.0.0/8` tagged with [`AppPdId`]), and optional
//!    [`NetMode::OfflineAirgap`] mode — default-deny for every packet outside
//!    the app's capability grant.
//! 3. **Virtual Display & Audio Sandbox ([`MediaViewBounds`])**: Clamps window
//!    surface dimensions, enforces `allow_screen_capture: false` and
//!    `allow_mic_capture: false` by default (fail-closed), and scopes clipboard
//!    access via [`ClipboardScope`].
//!
//! Supports live view cloning/forking ([`VirtualViewRegistry::derive_child_view`])
//! enforcing strict monotonic attenuation: a child app can ONLY receive a subset
//! of its parent's mounts, network rules, and media permissions (zero privilege
//! escalation).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Maximum number of mount entries permitted in a single [`VfsOverlayView`].
pub const MAX_MOUNTS_PER_VIEW: usize = 32;

/// Maximum number of network allowlist rules permitted in a single [`NetViewPolicy`].
pub const MAX_NET_RULES_PER_VIEW: usize = 64;

/// Default maximum display surface width in pixels.
pub const DEFAULT_MAX_SURFACE_WIDTH: u32 = 1_920;

/// Default maximum display surface height in pixels.
pub const DEFAULT_MAX_SURFACE_HEIGHT: u32 = 1_080;

/// Default maximum concurrent display surfaces per app.
pub const DEFAULT_MAX_SURFACES: u16 = 4;

/// Protection Domain identifier uniquely identifying an application instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AppPdId(pub u64);

impl AppPdId {
    /// Creates a new [`AppPdId`].
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the raw integer identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for AppPdId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pd:{}", self.0)
    }
}

/// Deterministic error returned by virtual view operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewError {
    /// A view is already registered for this application protection domain.
    ViewAlreadyExists(AppPdId),
    /// No view is registered for this application protection domain.
    ViewNotFound(AppPdId),
    /// The application's view has been revoked and can no longer be used.
    ViewRevoked(AppPdId),
    /// The parent application view does not exist.
    ParentViewNotFound(AppPdId),
    /// The parent application view has been revoked.
    ParentViewRevoked(AppPdId),
    /// Path attempted `..` traversal, NUL injection, relative path, or escaped all mounts.
    PathEscapeDenied,
    /// Mount prefix or base subpath is invalid, non-canonical, or duplicated.
    InvalidMountPrefix,
    /// Mount table exceeds [`MAX_MOUNTS_PER_VIEW`].
    TooManyMounts,
    /// Attempted write or delete on a read-only mount.
    ReadOnlyMount,
    /// Requested file does not exist in either the upper or base layer.
    FileNotFound,
    /// Upper-layer copy-on-write byte quota exceeded.
    QuotaExceeded,
    /// Network packet refused by airgap mode, loopback isolation, or allowlist policy.
    NetworkDenied,
    /// Network rule has an invalid CIDR prefix length (`> 32`) or inverted port range.
    InvalidNetRule,
    /// Network policy exceeds [`MAX_NET_RULES_PER_VIEW`].
    TooManyNetRules,
    /// Requested display, audio, or clipboard action is denied by sandbox bounds.
    MediaPermissionDenied,
    /// Child view derivation attempted to exceed parent capabilities.
    EscalationDenied,
}

impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ViewAlreadyExists(id) => write!(f, "virtual view already exists for {id}"),
            Self::ViewNotFound(id) => write!(f, "virtual view not found for {id}"),
            Self::ViewRevoked(id) => write!(f, "virtual view revoked for {id}"),
            Self::ParentViewNotFound(id) => write!(f, "parent virtual view not found for {id}"),
            Self::ParentViewRevoked(id) => write!(f, "parent virtual view revoked for {id}"),
            Self::PathEscapeDenied => f.write_str("virtual path escape denied"),
            Self::InvalidMountPrefix => f.write_str("invalid or duplicate mount prefix"),
            Self::TooManyMounts => f.write_str("mount table capacity exceeded"),
            Self::ReadOnlyMount => f.write_str("write denied on read-only mount"),
            Self::FileNotFound => f.write_str("file not found in virtual view"),
            Self::QuotaExceeded => f.write_str("copy-on-write upper layer quota exceeded"),
            Self::NetworkDenied => f.write_str("network packet denied by virtual view policy"),
            Self::InvalidNetRule => f.write_str("invalid network allowlist rule"),
            Self::TooManyNetRules => f.write_str("network rule table capacity exceeded"),
            Self::MediaPermissionDenied => {
                f.write_str("media or clipboard action denied by sandbox bounds")
            }
            Self::EscalationDenied => {
                f.write_str("child view privilege escalation denied (monotonic attenuation)")
            }
        }
    }
}

// ============================================================================
// Subsystem 1: Virtual Filesystem Overlay (VfsOverlayView)
// ============================================================================

/// Strictly normalizes a virtual filesystem path.
///
/// Refuses:
/// - empty paths
/// - any embedded NUL (`'\0'`) byte
/// - relative paths (must start with `'/'`)
/// - any `..` path traversal segment (never collapsed; always rejected)
///
/// Collapses redundant `'/'` separators and `'.'` segments, and strips any
/// trailing `'/'` (except for root `"/"`).
pub fn normalize_virtual_path(raw: &str) -> Result<String, ViewError> {
    if raw.is_empty() || raw.as_bytes().contains(&0) || !raw.starts_with('/') {
        return Err(ViewError::PathEscapeDenied);
    }

    let mut segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(ViewError::PathEscapeDenied);
        }
        segments.push(seg);
    }

    if segments.is_empty() {
        return Ok(String::from("/"));
    }

    let mut out = String::new();
    for seg in segments {
        out.push('/');
        out.push_str(seg);
    }
    Ok(out)
}

/// Normalizes a relative path inside a base layer (e.g. `"cfg/app.toml"` or `""`).
///
/// Refuses NUL bytes, leading `'/'`, and any `..` segment.
fn normalize_relative_subpath(raw: &str) -> Result<String, ViewError> {
    if raw.as_bytes().contains(&0) || raw.starts_with('/') {
        return Err(ViewError::InvalidMountPrefix);
    }
    let mut segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(ViewError::InvalidMountPrefix);
        }
        segments.push(seg);
    }
    Ok(segments.join("/"))
}

/// Returns `Some(relative_suffix)` if `path` is equal to `prefix` or a strict
/// directory descendant of `prefix` (boundary-aware: `"/app"` does NOT match `"/apple"`).
fn strip_mount_prefix<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    if prefix == "/" {
        return path.strip_prefix('/');
    }
    if path == prefix {
        return Some("");
    }
    let rest = path.strip_prefix(prefix)?;
    rest.strip_prefix('/')
}

/// Joins two normalized relative subpaths with `'/'` when both are non-empty.
fn join_relative(a: &str, b: &str) -> String {
    match (a.is_empty(), b.is_empty()) {
        (true, true) => String::new(),
        (true, false) => b.to_string(),
        (false, true) => a.to_string(),
        (false, false) => {
            let mut out = String::with_capacity(a.len() + 1 + b.len());
            out.push_str(a);
            out.push('/');
            out.push_str(b);
            out
        }
    }
}

/// Access mode for a virtual filesystem mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountAccess {
    /// Read-only view over the backing base layer.
    ReadOnly,
    /// Read-only base layer overlaid by a per-app copy-on-write upper layer.
    CopyOnWrite,
}

impl MountAccess {
    /// Returns `true` if `self` is no more privileged than `parent`.
    pub const fn is_subset_of(self, parent: Self) -> bool {
        match (self, parent) {
            (Self::ReadOnly, _) => true,
            (Self::CopyOnWrite, Self::CopyOnWrite) => true,
            (Self::CopyOnWrite, Self::ReadOnly) => false,
        }
    }
}

/// A single mount entry mapping a virtual prefix to a read-only base layer
/// and optional per-app copy-on-write upper layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountEntry {
    /// Canonical virtual prefix (e.g. `"/app"`, `"/tmp"`, `"/data"`).
    pub virtual_prefix: String,
    /// Shared read-only base layer identifier (`0` may denote an empty ephemeral layer).
    pub base_layer_id: u64,
    /// Optional relative subpath root within `base_layer_id` (usually `""`).
    pub base_subpath: String,
    /// Read-only or copy-on-write access mode.
    pub access: MountAccess,
    /// Maximum copy-on-write upper-layer bytes permitted under this mount.
    pub max_upper_bytes: u64,
}

impl MountEntry {
    /// Constructs a validated [`MountEntry`] with `base_subpath = ""`.
    pub fn new(
        virtual_prefix: &str,
        base_layer_id: u64,
        access: MountAccess,
        max_upper_bytes: u64,
    ) -> Result<Self, ViewError> {
        Self::with_subpath(virtual_prefix, base_layer_id, "", access, max_upper_bytes)
    }

    /// Constructs a validated [`MountEntry`] rooted at `base_subpath` inside `base_layer_id`.
    pub fn with_subpath(
        virtual_prefix: &str,
        base_layer_id: u64,
        base_subpath: &str,
        access: MountAccess,
        max_upper_bytes: u64,
    ) -> Result<Self, ViewError> {
        let canonical =
            normalize_virtual_path(virtual_prefix).map_err(|_| ViewError::InvalidMountPrefix)?;
        let rel_sub = normalize_relative_subpath(base_subpath)?;
        let effective_quota = match access {
            MountAccess::ReadOnly => 0,
            MountAccess::CopyOnWrite => max_upper_bytes,
        };
        Ok(Self {
            virtual_prefix: canonical,
            base_layer_id,
            base_subpath: rel_sub,
            access,
            max_upper_bytes: effective_quota,
        })
    }

    /// Returns `true` if `self` is a valid monotonic attenuation of `parent`.
    pub fn is_subset_of(&self, parent: &Self) -> bool {
        if self.base_layer_id != parent.base_layer_id {
            return false;
        }
        if !self.access.is_subset_of(parent.access) {
            return false;
        }
        if self.max_upper_bytes > parent.max_upper_bytes {
            return false;
        }
        let Some(prefix_delta) = strip_mount_prefix(&self.virtual_prefix, &parent.virtual_prefix)
        else {
            return false;
        };
        let expected_subpath = join_relative(&parent.base_subpath, prefix_delta);
        self.base_subpath == expected_subpath
    }
}

/// Shared read-only base layer storage indexed by `(base_layer_id, relative_path)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BaseLayerStore {
    files: BTreeMap<(u64, String), Vec<u8>>,
}

impl BaseLayerStore {
    /// Creates an empty base layer store.
    pub fn new() -> Self {
        Self {
            files: BTreeMap::new(),
        }
    }

    /// Inserts or replaces an immutable base-layer file before apps consume it.
    pub fn insert(
        &mut self,
        base_layer_id: u64,
        rel_path: &str,
        data: Vec<u8>,
    ) -> Result<(), ViewError> {
        let norm = normalize_relative_subpath(rel_path)?;
        if norm.is_empty() {
            return Err(ViewError::InvalidMountPrefix);
        }
        self.files.insert((base_layer_id, norm), data);
        Ok(())
    }

    /// Looks up a file in a shared read-only base layer.
    pub fn get(&self, base_layer_id: u64, rel_path: &str) -> Option<&[u8]> {
        self.files
            .get(&(base_layer_id, rel_path.to_string()))
            .map(Vec::as_slice)
    }
}

/// Per-app upper-layer entry for copy-on-write overlays.
#[derive(Clone, Debug, PartialEq, Eq)]
enum UpperEntry {
    /// File created or modified in this app's private upper layer.
    Present(Vec<u8>),
    /// Deletion tombstone hiding an underlying base-layer file from this app only.
    Whiteout,
}

/// Per-app Virtual Filesystem Overlay with mount table and private CoW upper layer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VfsOverlayView {
    mounts: Vec<MountEntry>,
    upper_files: BTreeMap<String, UpperEntry>,
    upper_bytes_by_mount: BTreeMap<String, u64>,
}

impl VfsOverlayView {
    /// Creates an empty VFS overlay view with no mounts.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a validated mount entry, rejecting duplicate prefixes and overflow.
    pub fn add_mount(&mut self, entry: MountEntry) -> Result<(), ViewError> {
        if self.mounts.len() >= MAX_MOUNTS_PER_VIEW {
            return Err(ViewError::TooManyMounts);
        }
        // Re-validate canonical prefix and subpath in case constructed directly.
        let canonical = normalize_virtual_path(&entry.virtual_prefix)
            .map_err(|_| ViewError::InvalidMountPrefix)?;
        let rel_sub = normalize_relative_subpath(&entry.base_subpath)?;
        if self.mounts.iter().any(|m| m.virtual_prefix == canonical) {
            return Err(ViewError::InvalidMountPrefix);
        }
        self.mounts.push(MountEntry {
            virtual_prefix: canonical,
            base_layer_id: entry.base_layer_id,
            base_subpath: rel_sub,
            access: entry.access,
            max_upper_bytes: match entry.access {
                MountAccess::ReadOnly => 0,
                MountAccess::CopyOnWrite => entry.max_upper_bytes,
            },
        });
        Ok(())
    }

    /// Returns the configured mount entries.
    pub fn mounts(&self) -> &[MountEntry] {
        &self.mounts
    }

    /// Returns total CoW upper-layer bytes currently occupied across all mounts.
    pub fn total_upper_bytes(&self) -> u64 {
        self.upper_bytes_by_mount.values().copied().sum()
    }

    /// Clears all per-app upper-layer CoW state (invoked on view revocation).
    pub fn clear_upper_layer(&mut self) {
        self.upper_files.clear();
        self.upper_bytes_by_mount.clear();
    }

    /// Resolves a raw virtual path via strict canonicalization and longest-prefix
    /// mount matching. Returns `(canonical_path, &MountEntry, base_relative_path)`.
    pub fn resolve_path(&self, raw_path: &str) -> Result<(String, &MountEntry, String), ViewError> {
        let canonical = normalize_virtual_path(raw_path)?;
        let mut best: Option<(&MountEntry, &str)> = None;
        for mount in &self.mounts {
            if let Some(rel) = strip_mount_prefix(&canonical, &mount.virtual_prefix) {
                let replace = match best {
                    None => true,
                    Some((cur, _)) => mount.virtual_prefix.len() > cur.virtual_prefix.len(),
                };
                if replace {
                    best = Some((mount, rel));
                }
            }
        }
        let Some((mount, rel)) = best else {
            return Err(ViewError::PathEscapeDenied);
        };
        let base_rel = join_relative(&mount.base_subpath, rel);
        Ok((canonical, mount, base_rel))
    }

    /// Reads a file from this app's overlay (checking private upper layer first,
    /// respecting whiteouts, then falling back to the shared read-only base layer).
    pub fn read<'a>(
        &'a self,
        base: &'a BaseLayerStore,
        raw_path: &str,
    ) -> Result<&'a [u8], ViewError> {
        let (canonical, mount, base_rel) = self.resolve_path(raw_path)?;
        if let Some(entry) = self.upper_files.get(&canonical) {
            return match entry {
                UpperEntry::Present(bytes) => Ok(bytes.as_slice()),
                UpperEntry::Whiteout => Err(ViewError::FileNotFound),
            };
        }
        base.get(mount.base_layer_id, &base_rel)
            .ok_or(ViewError::FileNotFound)
    }

    /// Writes a file into this app's private copy-on-write upper layer.
    pub fn write(&mut self, raw_path: &str, data: Vec<u8>) -> Result<(), ViewError> {
        let (canonical, mount, _) = self.resolve_path(raw_path)?;
        if mount.access == MountAccess::ReadOnly {
            return Err(ViewError::ReadOnlyMount);
        }
        let mount_prefix = mount.virtual_prefix.clone();
        let max_bytes = mount.max_upper_bytes;

        let old_len = match self.upper_files.get(&canonical) {
            Some(UpperEntry::Present(prev)) => prev.len() as u64,
            _ => 0,
        };
        let new_len = data.len() as u64;
        let current_used = self
            .upper_bytes_by_mount
            .get(&mount_prefix)
            .copied()
            .unwrap_or(0);
        let projected = current_used
            .saturating_sub(old_len)
            .saturating_add(new_len);
        if projected > max_bytes {
            return Err(ViewError::QuotaExceeded);
        }

        self.upper_files
            .insert(canonical, UpperEntry::Present(data));
        self.upper_bytes_by_mount.insert(mount_prefix, projected);
        Ok(())
    }

    /// Deletes a file in this app's private upper layer (inserting a whiteout
    /// if the file exists in the shared read-only base layer).
    pub fn delete(&mut self, base: &BaseLayerStore, raw_path: &str) -> Result<(), ViewError> {
        let (canonical, mount, base_rel) = self.resolve_path(raw_path)?;
        if mount.access == MountAccess::ReadOnly {
            return Err(ViewError::ReadOnlyMount);
        }
        let mount_prefix = mount.virtual_prefix.clone();
        let base_layer_id = mount.base_layer_id;

        let in_base = base.get(base_layer_id, &base_rel).is_some();
        let prev = self.upper_files.get(&canonical);

        match prev {
            Some(UpperEntry::Whiteout) => return Err(ViewError::FileNotFound),
            None if !in_base => return Err(ViewError::FileNotFound),
            _ => {}
        }

        let freed = match prev {
            Some(UpperEntry::Present(bytes)) => bytes.len() as u64,
            _ => 0,
        };
        if freed > 0 {
            let used = self
                .upper_bytes_by_mount
                .get(&mount_prefix)
                .copied()
                .unwrap_or(0);
            self.upper_bytes_by_mount
                .insert(mount_prefix, used.saturating_sub(freed));
        }

        if in_base {
            self.upper_files.insert(canonical, UpperEntry::Whiteout);
        } else {
            self.upper_files.remove(&canonical);
        }
        Ok(())
    }

    /// Validates internal mount table invariants.
    pub fn validate(&self) -> Result<(), ViewError> {
        if self.mounts.len() > MAX_MOUNTS_PER_VIEW {
            return Err(ViewError::TooManyMounts);
        }
        for (idx, m) in self.mounts.iter().enumerate() {
            let norm = normalize_virtual_path(&m.virtual_prefix)
                .map_err(|_| ViewError::InvalidMountPrefix)?;
            if norm != m.virtual_prefix {
                return Err(ViewError::InvalidMountPrefix);
            }
            let norm_sub = normalize_relative_subpath(&m.base_subpath)?;
            if norm_sub != m.base_subpath {
                return Err(ViewError::InvalidMountPrefix);
            }
            for other in &self.mounts[idx + 1..] {
                if other.virtual_prefix == m.virtual_prefix {
                    return Err(ViewError::InvalidMountPrefix);
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if every mount in `self` is a valid monotonic attenuation
    /// of `parent` (including preventing shadowed-submount escalation).
    pub fn is_subset_of(&self, parent: &Self) -> bool {
        for child_mount in &self.mounts {
            let Ok((_, parent_mount, _)) = parent.resolve_path(&child_mount.virtual_prefix) else {
                return false;
            };
            if !child_mount.is_subset_of(parent_mount) {
                return false;
            }
            // Prevent shadowing escalation: if parent has any stricter nested mount
            // under `child_mount.virtual_prefix`, child must either explicitly cover
            // that nested prefix with its own mount (checked in this loop) or already
            // be no more privileged than that nested mount.
            for nested in &parent.mounts {
                if nested.virtual_prefix != child_mount.virtual_prefix
                    && strip_mount_prefix(&nested.virtual_prefix, &child_mount.virtual_prefix)
                        .is_some()
                {
                    let child_has_explicit = self
                        .mounts
                        .iter()
                        .any(|cm| cm.virtual_prefix == nested.virtual_prefix);
                    if !child_has_explicit {
                        if !child_mount.access.is_subset_of(nested.access)
                            || child_mount.max_upper_bytes > nested.max_upper_bytes
                            || child_mount.base_layer_id != nested.base_layer_id
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

// ============================================================================
// Subsystem 2: Virtual Network Namespace (NetViewPolicy)
// ============================================================================

/// Traffic direction for a network capability rule or packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetDirection {
    /// Outbound connection or packet initiated by the app.
    Egress,
    /// Inbound connection or packet delivered to the app.
    Ingress,
}

/// Transport protocol matched by a network rule or packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetProtocol {
    /// Transmission Control Protocol.
    Tcp,
    /// User Datagram Protocol.
    Udp,
    /// Matches either TCP or UDP (valid on rules; packets specify concrete protocol).
    Any,
}

impl NetProtocol {
    /// Returns `true` if `self` is no broader than `parent`.
    pub const fn is_subset_of(self, parent: Self) -> bool {
        match (self, parent) {
            (_, Self::Any) => true,
            (Self::Tcp, Self::Tcp) | (Self::Udp, Self::Udp) => true,
            _ => false,
        }
    }

    /// Returns `true` if this rule protocol matches `packet_proto`.
    pub const fn matches(self, packet_proto: Self) -> bool {
        match self {
            Self::Any => true,
            Self::Tcp => matches!(packet_proto, Self::Tcp),
            Self::Udp => matches!(packet_proto, Self::Udp),
        }
    }
}

/// IPv4 CIDR block using pure integer bitmasking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ipv4Cidr {
    /// Network address octets.
    pub addr: [u8; 4],
    /// Prefix length in bits (`0..=32`).
    pub prefix_len: u8,
}

impl Ipv4Cidr {
    /// Constructs a validated IPv4 CIDR block.
    pub const fn new(addr: [u8; 4], prefix_len: u8) -> Result<Self, ViewError> {
        if prefix_len > 32 {
            return Err(ViewError::InvalidNetRule);
        }
        Ok(Self { addr, prefix_len })
    }

    /// Returns the bitmask corresponding to `prefix_len`.
    const fn mask(prefix_len: u8) -> u32 {
        if prefix_len == 0 {
            0
        } else if prefix_len >= 32 {
            u32::MAX
        } else {
            u32::MAX << (32 - prefix_len)
        }
    }

    /// Returns `true` if `ip` falls within this CIDR block.
    pub const fn contains(self, ip: [u8; 4]) -> bool {
        if self.prefix_len > 32 {
            return false;
        }
        let m = Self::mask(self.prefix_len);
        let net = u32::from_be_bytes(self.addr) & m;
        let cand = u32::from_be_bytes(ip) & m;
        net == cand
    }

    /// Returns `true` if `self` is a subset of (or equal to) `parent`.
    pub const fn is_subset_of(self, parent: Self) -> bool {
        if self.prefix_len > 32 || parent.prefix_len > 32 {
            return false;
        }
        self.prefix_len >= parent.prefix_len && parent.contains(self.addr)
    }
}

/// Returns `true` if `ip` belongs to the IPv4 loopback block `127.0.0.0/8`.
pub const fn is_ipv4_loopback(ip: [u8; 4]) -> bool {
    ip[0] == 127
}

/// Single capability allowlist rule for an app's virtual network namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetRule {
    /// Traffic direction.
    pub direction: NetDirection,
    /// Permitted transport protocol.
    pub protocol: NetProtocol,
    /// Remote IPv4 CIDR block.
    pub cidr: Ipv4Cidr,
    /// Inclusive lower bound of permitted port range.
    pub port_start: u16,
    /// Inclusive upper bound of permitted port range.
    pub port_end: u16,
}

impl NetRule {
    /// Constructs a validated [`NetRule`].
    pub const fn new(
        direction: NetDirection,
        protocol: NetProtocol,
        cidr: Ipv4Cidr,
        port_start: u16,
        port_end: u16,
    ) -> Result<Self, ViewError> {
        if cidr.prefix_len > 32 || port_start > port_end {
            return Err(ViewError::InvalidNetRule);
        }
        Ok(Self {
            direction,
            protocol,
            cidr,
            port_start,
            port_end,
        })
    }

    /// Validates rule bounds.
    pub const fn validate(&self) -> Result<(), ViewError> {
        if self.cidr.prefix_len > 32 || self.port_start > self.port_end {
            return Err(ViewError::InvalidNetRule);
        }
        Ok(())
    }

    /// Returns `true` if this rule permits `packet`.
    pub const fn matches(&self, packet: &NetPacket) -> bool {
        matches!(
            (self.direction, packet.direction),
            (NetDirection::Egress, NetDirection::Egress)
                | (NetDirection::Ingress, NetDirection::Ingress)
        ) && self.protocol.matches(packet.protocol)
            && self.cidr.contains(packet.remote_ip)
            && packet.port >= self.port_start
            && packet.port <= self.port_end
    }

    /// Returns `true` if `self` is a strict monotonic subset of `parent`.
    pub const fn is_subset_of(&self, parent: &Self) -> bool {
        let same_dir = matches!(
            (self.direction, parent.direction),
            (NetDirection::Egress, NetDirection::Egress)
                | (NetDirection::Ingress, NetDirection::Ingress)
        );
        same_dir
            && self.protocol.is_subset_of(parent.protocol)
            && self.cidr.is_subset_of(parent.cidr)
            && self.port_start >= parent.port_start
            && self.port_end <= parent.port_end
    }
}

/// Network isolation mode for an application view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetMode {
    /// Completely offline airgap: refuses all egress, ingress, and loopback packets.
    OfflineAirgap,
    /// Default-deny filtered namespace enforcing isolated loopback + explicit allowlist.
    Filtered,
}

/// Packet metadata evaluated against an app's [`NetViewPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetPacket {
    /// Traffic direction.
    pub direction: NetDirection,
    /// Transport protocol.
    pub protocol: NetProtocol,
    /// Remote IPv4 address.
    pub remote_ip: [u8; 4],
    /// Destination (egress) or local service (ingress) port.
    pub port: u16,
    /// For loopback packets (`127.0.0.0/8`), the target protection domain owning
    /// the destination socket. Must match the app's own [`AppPdId`] for loopback isolation.
    pub target_loopback_pd: Option<AppPdId>,
}

/// Per-app Virtual Network Namespace policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetViewPolicy {
    /// Airgap vs filtered allowlist mode.
    pub mode: NetMode,
    /// Whether isolated per-app loopback (`127.0.0.0/8` within own `AppPdId`) is permitted.
    pub allow_loopback: bool,
    /// Explicit egress/ingress allowlist rules (default-deny).
    pub rules: Vec<NetRule>,
}

impl Default for NetViewPolicy {
    /// Fail-closed default: [`NetMode::OfflineAirgap`], loopback disabled, empty allowlist.
    fn default() -> Self {
        Self::offline_airgap()
    }
}

impl NetViewPolicy {
    /// Constructs a completely airgapped network policy (refuses every packet).
    pub fn offline_airgap() -> Self {
        Self {
            mode: NetMode::OfflineAirgap,
            allow_loopback: false,
            rules: Vec::new(),
        }
    }

    /// Constructs a default-deny filtered policy with optional isolated loopback.
    pub fn filtered(allow_loopback: bool) -> Self {
        Self {
            mode: NetMode::Filtered,
            allow_loopback,
            rules: Vec::new(),
        }
    }

    /// Adds a validated allowlist rule to a filtered policy.
    pub fn add_rule(&mut self, rule: NetRule) -> Result<(), ViewError> {
        rule.validate()?;
        if self.rules.len() >= MAX_NET_RULES_PER_VIEW {
            return Err(ViewError::TooManyNetRules);
        }
        self.rules.push(rule);
        Ok(())
    }

    /// Validates all rules and bounds.
    pub fn validate(&self) -> Result<(), ViewError> {
        if self.rules.len() > MAX_NET_RULES_PER_VIEW {
            return Err(ViewError::TooManyNetRules);
        }
        for rule in &self.rules {
            rule.validate()?;
        }
        Ok(())
    }

    /// Evaluates whether `packet` is permitted for `owner_pd`.
    pub fn check_packet(&self, owner_pd: AppPdId, packet: &NetPacket) -> Result<(), ViewError> {
        if self.mode == NetMode::OfflineAirgap {
            return Err(ViewError::NetworkDenied);
        }

        if is_ipv4_loopback(packet.remote_ip) {
            if self.allow_loopback && packet.target_loopback_pd == Some(owner_pd) {
                return Ok(());
            }
            return Err(ViewError::NetworkDenied);
        }

        if self.rules.iter().any(|rule| rule.matches(packet)) {
            Ok(())
        } else {
            Err(ViewError::NetworkDenied)
        }
    }

    /// Returns `true` if `self` is a valid monotonic attenuation of `parent`.
    pub fn is_subset_of(&self, parent: &Self) -> bool {
        match (self.mode, parent.mode) {
            (NetMode::OfflineAirgap, _) => true,
            (NetMode::Filtered, NetMode::OfflineAirgap) => false,
            (NetMode::Filtered, NetMode::Filtered) => {
                if self.allow_loopback && !parent.allow_loopback {
                    return false;
                }
                self.rules
                    .iter()
                    .all(|cr| parent.rules.iter().any(|pr| cr.is_subset_of(pr)))
            }
        }
    }
}

// ============================================================================
// Subsystem 3: Virtual Display & Audio Sandbox (MediaViewBounds)
// ============================================================================

/// Scoped clipboard capability level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipboardScope {
    /// Clipboard access completely denied (fail-closed default).
    Denied,
    /// Clipboard isolated to buffers owned by this app only.
    AppLocalOnly,
    /// App may read host clipboard (paste) and use app-local clipboard, but cannot write host.
    ReadOnlyHost,
    /// App may read and write the host clipboard.
    ReadWriteHost,
}

impl ClipboardScope {
    /// Returns `true` if `self` is no more privileged than `parent`.
    pub const fn is_subset_of(self, parent: Self) -> bool {
        match (self, parent) {
            (Self::Denied, _) => true,
            (Self::AppLocalOnly, Self::AppLocalOnly | Self::ReadOnlyHost | Self::ReadWriteHost) => {
                true
            }
            (Self::ReadOnlyHost, Self::ReadOnlyHost | Self::ReadWriteHost) => true,
            (Self::ReadWriteHost, Self::ReadWriteHost) => true,
            _ => false,
        }
    }
}

/// Virtual Display, Audio, and Clipboard sandbox bounds for an application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaViewBounds {
    /// Maximum display surface width in pixels.
    pub max_surface_width: u32,
    /// Maximum display surface height in pixels.
    pub max_surface_height: u32,
    /// Maximum number of concurrent display surfaces.
    pub max_surfaces: u16,
    /// Screen capture permission (`false` by default — fail-closed).
    pub allow_screen_capture: bool,
    /// Microphone capture permission (`false` by default — fail-closed).
    pub allow_mic_capture: bool,
    /// Audio playback permission (`false` by default — fail-closed).
    pub allow_audio_playback: bool,
    /// Scoped clipboard access (`ClipboardScope::Denied` by default — fail-closed).
    pub clipboard: ClipboardScope,
}

impl Default for MediaViewBounds {
    /// Fail-closed default: screen capture, mic capture, audio playback, and
    /// clipboard are all disabled; surface dimensions are bounded to 1920x1080.
    fn default() -> Self {
        Self::fail_closed(
            DEFAULT_MAX_SURFACE_WIDTH,
            DEFAULT_MAX_SURFACE_HEIGHT,
            DEFAULT_MAX_SURFACES,
        )
    }
}

impl MediaViewBounds {
    /// Constructs fail-closed media bounds with explicit surface limits.
    pub const fn fail_closed(
        max_surface_width: u32,
        max_surface_height: u32,
        max_surfaces: u16,
    ) -> Self {
        Self {
            max_surface_width,
            max_surface_height,
            max_surfaces,
            allow_screen_capture: false,
            allow_mic_capture: false,
            allow_audio_playback: false,
            clipboard: ClipboardScope::Denied,
        }
    }

    /// Clamps requested window surface dimensions `(req_w, req_h)` to sandbox bounds.
    pub const fn clamp_surface_dimensions(&self, req_w: u32, req_h: u32) -> (u32, u32) {
        let w = if req_w > self.max_surface_width {
            self.max_surface_width
        } else {
            req_w
        };
        let h = if req_h > self.max_surface_height {
            self.max_surface_height
        } else {
            req_h
        };
        (w, h)
    }

    /// Checks whether creating a surface when `current_surfaces` already exist is permitted.
    pub const fn check_surface_count(&self, current_surfaces: u16) -> Result<(), ViewError> {
        if current_surfaces < self.max_surfaces {
            Ok(())
        } else {
            Err(ViewError::MediaPermissionDenied)
        }
    }

    /// Checks screen capture permission.
    pub const fn check_screen_capture(&self) -> Result<(), ViewError> {
        if self.allow_screen_capture {
            Ok(())
        } else {
            Err(ViewError::MediaPermissionDenied)
        }
    }

    /// Checks microphone capture permission.
    pub const fn check_mic_capture(&self) -> Result<(), ViewError> {
        if self.allow_mic_capture {
            Ok(())
        } else {
            Err(ViewError::MediaPermissionDenied)
        }
    }

    /// Checks audio playback permission.
    pub const fn check_audio_playback(&self) -> Result<(), ViewError> {
        if self.allow_audio_playback {
            Ok(())
        } else {
            Err(ViewError::MediaPermissionDenied)
        }
    }

    /// Checks whether the app holds at least `requested` clipboard scope.
    pub const fn check_clipboard(&self, requested: ClipboardScope) -> Result<(), ViewError> {
        if requested.is_subset_of(self.clipboard) {
            Ok(())
        } else {
            Err(ViewError::MediaPermissionDenied)
        }
    }

    /// Returns `true` if `self` is a valid monotonic attenuation of `parent`.
    pub const fn is_subset_of(&self, parent: &Self) -> bool {
        self.max_surface_width <= parent.max_surface_width
            && self.max_surface_height <= parent.max_surface_height
            && self.max_surfaces <= parent.max_surfaces
            && (!self.allow_screen_capture || parent.allow_screen_capture)
            && (!self.allow_mic_capture || parent.allow_mic_capture)
            && (!self.allow_audio_playback || parent.allow_audio_playback)
            && self.clipboard.is_subset_of(parent.clipboard)
    }
}

// ============================================================================
// VirtualView & VirtualViewRegistry
// ============================================================================

/// Complete per-app virtualized server view spanning VFS, Network, and Media.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualView {
    /// Owning application protection domain.
    pub app_id: AppPdId,
    /// Optional parent protection domain if derived via [`VirtualViewRegistry::derive_child_view`].
    pub parent_id: Option<AppPdId>,
    /// Monotonic view generation tag assigned at registration.
    pub generation: u64,
    /// Whether this view has been revoked.
    pub revoked: bool,
    /// Virtual filesystem overlay.
    pub vfs: VfsOverlayView,
    /// Virtual network namespace policy.
    pub net: NetViewPolicy,
    /// Virtual display, audio, and clipboard bounds.
    pub media: MediaViewBounds,
}

/// Pure-integer telemetry counters for [`VirtualViewRegistry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewTelemetry {
    /// Total root views registered.
    pub views_created: u64,
    /// Total child views derived via monotonic attenuation.
    pub child_views_derived: u64,
    /// Total views revoked (including cascaded descendants).
    pub views_revoked: u64,
    /// Total VFS path escape attempts refused.
    pub path_escapes_denied: u64,
    /// Total network packets allowed.
    pub net_packets_allowed: u64,
    /// Total network packets denied.
    pub net_packets_denied: u64,
    /// Total display/audio/clipboard actions denied.
    pub media_denials: u64,
    /// Total child-view privilege escalation attempts refused.
    pub escalations_denied: u64,
}

/// Central capability-routed registry managing all per-app virtualized server views.
#[derive(Clone, Debug, Default)]
pub struct VirtualViewRegistry {
    views: BTreeMap<AppPdId, VirtualView>,
    base_layers: BaseLayerStore,
    next_generation: u64,
    telemetry: ViewTelemetry,
}

impl VirtualViewRegistry {
    /// Creates an empty [`VirtualViewRegistry`].
    pub fn new() -> Self {
        Self {
            views: BTreeMap::new(),
            base_layers: BaseLayerStore::new(),
            next_generation: 1,
            telemetry: ViewTelemetry::default(),
        }
    }

    /// Seeds a read-only file into a shared base layer.
    pub fn seed_base_file(
        &mut self,
        base_layer_id: u64,
        rel_path: &str,
        data: Vec<u8>,
    ) -> Result<(), ViewError> {
        self.base_layers.insert(base_layer_id, rel_path, data)
    }

    /// Registers a new root virtual view for `app_id`.
    /// Returns the assigned monotonic generation tag.
    pub fn register_view(
        &mut self,
        app_id: AppPdId,
        vfs: VfsOverlayView,
        net: NetViewPolicy,
        media: MediaViewBounds,
    ) -> Result<u64, ViewError> {
        if self.views.contains_key(&app_id) {
            return Err(ViewError::ViewAlreadyExists(app_id));
        }
        vfs.validate()?;
        net.validate()?;

        let gen = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);

        self.views.insert(
            app_id,
            VirtualView {
                app_id,
                parent_id: None,
                generation: gen,
                revoked: false,
                vfs,
                net,
                media,
            },
        );
        self.telemetry.views_created = self.telemetry.views_created.saturating_add(1);
        Ok(gen)
    }

    /// Derives a child virtual view from an existing active parent view.
    ///
    /// Enforces strict monotonic attenuation across VFS mounts, network rules,
    /// and media bounds: any attempt to exceed the parent's capabilities is
    /// refused with [`ViewError::EscalationDenied`].
    pub fn derive_child_view(
        &mut self,
        parent_id: AppPdId,
        child_id: AppPdId,
        mut child_vfs: VfsOverlayView,
        child_net: NetViewPolicy,
        child_media: MediaViewBounds,
    ) -> Result<u64, ViewError> {
        if self.views.contains_key(&child_id) {
            return Err(ViewError::ViewAlreadyExists(child_id));
        }
        let parent = self
            .views
            .get(&parent_id)
            .ok_or(ViewError::ParentViewNotFound(parent_id))?;
        if parent.revoked {
            return Err(ViewError::ParentViewRevoked(parent_id));
        }

        child_vfs.validate()?;
        child_net.validate()?;

        // Child always starts with an isolated, clean upper layer.
        child_vfs.clear_upper_layer();

        if !child_vfs.is_subset_of(&parent.vfs)
            || !child_net.is_subset_of(&parent.net)
            || !child_media.is_subset_of(&parent.media)
        {
            self.telemetry.escalations_denied = self.telemetry.escalations_denied.saturating_add(1);
            return Err(ViewError::EscalationDenied);
        }

        let gen = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);

        self.views.insert(
            child_id,
            VirtualView {
                app_id: child_id,
                parent_id: Some(parent_id),
                generation: gen,
                revoked: false,
                vfs: child_vfs,
                net: child_net,
                media: child_media,
            },
        );
        self.telemetry.child_views_derived = self.telemetry.child_views_derived.saturating_add(1);
        Ok(gen)
    }

    /// Revokes `app_id`'s view and clears its private CoW upper layer.
    ///
    /// When `cascade_children` is `true`, recursively revokes all descendant
    /// views derived from `app_id`. Returns the number of views newly revoked.
    pub fn revoke_view(
        &mut self,
        app_id: AppPdId,
        cascade_children: bool,
    ) -> Result<usize, ViewError> {
        if !self.views.contains_key(&app_id) {
            return Err(ViewError::ViewNotFound(app_id));
        }

        let mut to_revoke = Vec::new();
        to_revoke.push(app_id);

        if cascade_children {
            let mut cursor = 0;
            while cursor < to_revoke.len() {
                let current_parent = to_revoke[cursor];
                cursor += 1;
                for view in self.views.values() {
                    if view.parent_id == Some(current_parent) && !to_revoke.contains(&view.app_id) {
                        to_revoke.push(view.app_id);
                    }
                }
            }
        }

        let mut newly_revoked = 0usize;
        for id in to_revoke {
            if let Some(view) = self.views.get_mut(&id) {
                if !view.revoked {
                    view.revoked = true;
                    view.vfs.clear_upper_layer();
                    newly_revoked += 1;
                    self.telemetry.views_revoked = self.telemetry.views_revoked.saturating_add(1);
                }
            }
        }
        Ok(newly_revoked)
    }

    /// Returns a reference to an active view, or an error if missing/revoked.
    pub fn get_active_view(&self, app_id: AppPdId) -> Result<&VirtualView, ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        Ok(view)
    }

    /// Returns the number of currently active (non-revoked) views.
    pub fn active_view_count(&self) -> usize {
        self.views.values().filter(|v| !v.revoked).count()
    }

    /// Returns a snapshot of registry telemetry counters.
    pub const fn telemetry(&self) -> ViewTelemetry {
        self.telemetry
    }

    /// Reads a file through `app_id`'s virtual filesystem overlay.
    pub fn vfs_read(&mut self, app_id: AppPdId, raw_path: &str) -> Result<Vec<u8>, ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.vfs.read(&self.base_layers, raw_path) {
            Ok(bytes) => Ok(bytes.to_vec()),
            Err(ViewError::PathEscapeDenied) => {
                self.telemetry.path_escapes_denied =
                    self.telemetry.path_escapes_denied.saturating_add(1);
                Err(ViewError::PathEscapeDenied)
            }
            Err(err) => Err(err),
        }
    }

    /// Writes a file into `app_id`'s private copy-on-write upper layer.
    pub fn vfs_write(
        &mut self,
        app_id: AppPdId,
        raw_path: &str,
        data: Vec<u8>,
    ) -> Result<(), ViewError> {
        let view = self
            .views
            .get_mut(&app_id)
            .ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.vfs.write(raw_path, data) {
            Ok(()) => Ok(()),
            Err(ViewError::PathEscapeDenied) => {
                self.telemetry.path_escapes_denied =
                    self.telemetry.path_escapes_denied.saturating_add(1);
                Err(ViewError::PathEscapeDenied)
            }
            Err(err) => Err(err),
        }
    }

    /// Deletes a file inside `app_id`'s private copy-on-write upper layer.
    pub fn vfs_delete(&mut self, app_id: AppPdId, raw_path: &str) -> Result<(), ViewError> {
        let view = self
            .views
            .get_mut(&app_id)
            .ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.vfs.delete(&self.base_layers, raw_path) {
            Ok(()) => Ok(()),
            Err(ViewError::PathEscapeDenied) => {
                self.telemetry.path_escapes_denied =
                    self.telemetry.path_escapes_denied.saturating_add(1);
                Err(ViewError::PathEscapeDenied)
            }
            Err(err) => Err(err),
        }
    }

    /// Evaluates a network packet against `app_id`'s virtual network namespace.
    pub fn check_net_packet(
        &mut self,
        app_id: AppPdId,
        packet: &NetPacket,
    ) -> Result<(), ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.net.check_packet(app_id, packet) {
            Ok(()) => {
                self.telemetry.net_packets_allowed =
                    self.telemetry.net_packets_allowed.saturating_add(1);
                Ok(())
            }
            Err(err) => {
                self.telemetry.net_packets_denied =
                    self.telemetry.net_packets_denied.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Clamps requested display surface dimensions for `app_id`.
    pub fn clamp_display_surface(
        &self,
        app_id: AppPdId,
        req_w: u32,
        req_h: u32,
    ) -> Result<(u32, u32), ViewError> {
        let view = self.get_active_view(app_id)?;
        Ok(view.media.clamp_surface_dimensions(req_w, req_h))
    }

    /// Checks whether `app_id` is allowed to capture the display screen.
    pub fn check_screen_capture(&mut self, app_id: AppPdId) -> Result<(), ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.media.check_screen_capture() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.telemetry.media_denials = self.telemetry.media_denials.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Checks whether `app_id` is allowed to capture microphone audio.
    pub fn check_mic_capture(&mut self, app_id: AppPdId) -> Result<(), ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.media.check_mic_capture() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.telemetry.media_denials = self.telemetry.media_denials.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Checks whether `app_id` is allowed to play audio.
    pub fn check_audio_playback(&mut self, app_id: AppPdId) -> Result<(), ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.media.check_audio_playback() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.telemetry.media_denials = self.telemetry.media_denials.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Checks whether `app_id` holds at least `requested` clipboard scope.
    pub fn check_clipboard(
        &mut self,
        app_id: AppPdId,
        requested: ClipboardScope,
    ) -> Result<(), ViewError> {
        let view = self.views.get(&app_id).ok_or(ViewError::ViewNotFound(app_id))?;
        if view.revoked {
            return Err(ViewError::ViewRevoked(app_id));
        }
        match view.media.check_clipboard(requested) {
            Ok(()) => Ok(()),
            Err(err) => {
                self.telemetry.media_denials = self.telemetry.media_denials.saturating_add(1);
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_APP_LAYER: u64 = 1;
    const BASE_DATA_LAYER: u64 = 2;
    const BASE_TMP_LAYER: u64 = 0;

    fn standard_vfs() -> VfsOverlayView {
        let mut vfs = VfsOverlayView::new();
        vfs.add_mount(MountEntry::new("/app", BASE_APP_LAYER, MountAccess::ReadOnly, 0).unwrap())
            .unwrap();
        vfs.add_mount(
            MountEntry::new("/data", BASE_DATA_LAYER, MountAccess::CopyOnWrite, 4096).unwrap(),
        )
        .unwrap();
        vfs.add_mount(
            MountEntry::new("/tmp", BASE_TMP_LAYER, MountAccess::CopyOnWrite, 1024).unwrap(),
        )
        .unwrap();
        vfs
    }

    fn seeded_registry() -> VirtualViewRegistry {
        let mut reg = VirtualViewRegistry::new();
        reg.seed_base_file(BASE_APP_LAYER, "bin/viewer", b"ELF-VIEWER".to_vec())
            .unwrap();
        reg.seed_base_file(BASE_DATA_LAYER, "cfg.ini", b"theme=dark".to_vec())
            .unwrap();
        reg.seed_base_file(BASE_DATA_LAYER, "sub/doc.txt", b"hello-sub".to_vec())
            .unwrap();
        reg
    }

    #[test]
    fn test_vfs_overlay_cow_isolation_between_two_apps() {
        let mut reg = seeded_registry();
        let app_a = AppPdId::new(100);
        let app_b = AppPdId::new(200);

        reg.register_view(
            app_a,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();
        reg.register_view(
            app_b,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        // Both apps read identical base layer files.
        assert_eq!(reg.vfs_read(app_a, "/app/bin/viewer").unwrap(), b"ELF-VIEWER");
        assert_eq!(reg.vfs_read(app_b, "/app/bin/viewer").unwrap(), b"ELF-VIEWER");
        assert_eq!(reg.vfs_read(app_a, "/data/cfg.ini").unwrap(), b"theme=dark");
        assert_eq!(reg.vfs_read(app_b, "/data/cfg.ini").unwrap(), b"theme=dark");

        // App A modifies /data/cfg.ini and creates /tmp/scratch.bin in its CoW upper layer.
        reg.vfs_write(app_a, "/data/cfg.ini", b"theme=light".to_vec())
            .unwrap();
        reg.vfs_write(app_a, "/tmp/scratch.bin", b"secret-a".to_vec())
            .unwrap();

        // App A sees its writes; App B remains completely isolated on the unmodified base layer.
        assert_eq!(reg.vfs_read(app_a, "/data/cfg.ini").unwrap(), b"theme=light");
        assert_eq!(reg.vfs_read(app_a, "/tmp/scratch.bin").unwrap(), b"secret-a");
        assert_eq!(reg.vfs_read(app_b, "/data/cfg.ini").unwrap(), b"theme=dark");
        assert_eq!(
            reg.vfs_read(app_b, "/tmp/scratch.bin"),
            Err(ViewError::FileNotFound)
        );
    }

    #[test]
    fn test_vfs_whiteout_delete_isolation() {
        let mut reg = seeded_registry();
        let app_a = AppPdId::new(101);
        let app_b = AppPdId::new(102);

        reg.register_view(
            app_a,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();
        reg.register_view(
            app_b,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        // App A deletes base file /data/cfg.ini -> whiteout hides it from App A only.
        reg.vfs_delete(app_a, "/data/cfg.ini").unwrap();
        assert_eq!(
            reg.vfs_read(app_a, "/data/cfg.ini"),
            Err(ViewError::FileNotFound)
        );
        // Deleting a second time fails cleanly.
        assert_eq!(
            reg.vfs_delete(app_a, "/data/cfg.ini"),
            Err(ViewError::FileNotFound)
        );
        // App B still sees the untouched base file.
        assert_eq!(reg.vfs_read(app_b, "/data/cfg.ini").unwrap(), b"theme=dark");

        // App A can recreate the file later.
        reg.vfs_write(app_a, "/data/cfg.ini", b"recreated".to_vec())
            .unwrap();
        assert_eq!(reg.vfs_read(app_a, "/data/cfg.ini").unwrap(), b"recreated");
    }

    #[test]
    fn test_vfs_readonly_mount_refuses_writes_and_deletes() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(103);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        assert_eq!(
            reg.vfs_write(app, "/app/bin/viewer", b"pwned".to_vec()),
            Err(ViewError::ReadOnlyMount)
        );
        assert_eq!(
            reg.vfs_delete(app, "/app/bin/viewer"),
            Err(ViewError::ReadOnlyMount)
        );
        assert_eq!(reg.vfs_read(app, "/app/bin/viewer").unwrap(), b"ELF-VIEWER");
    }

    #[test]
    fn test_vfs_path_escape_dotdot_refused() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(104);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        let bad_paths = [
            "/app/../etc/passwd",
            "/data/sub/../../secret",
            "/..",
            "/tmp/..",
            "../app/bin/viewer",
        ];
        for path in bad_paths {
            assert_eq!(reg.vfs_read(app, path), Err(ViewError::PathEscapeDenied));
        }
        assert_eq!(reg.telemetry().path_escapes_denied, bad_paths.len() as u64);
    }

    #[test]
    fn test_vfs_path_escape_nul_and_relative_refused() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(105);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        assert_eq!(
            reg.vfs_read(app, "/app/bin/viewer\0.txt"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(
            reg.vfs_write(app, "/tmp/ok\0bad", b"x".to_vec()),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(reg.vfs_read(app, ""), Err(ViewError::PathEscapeDenied));
        assert_eq!(
            reg.vfs_read(app, "data/cfg.ini"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(reg.telemetry().path_escapes_denied, 4);
    }

    #[test]
    fn test_vfs_path_escape_unmounted_and_prefix_boundary_refused() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(106);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        assert_eq!(
            reg.vfs_read(app, "/etc/shadow"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(reg.vfs_read(app, "/"), Err(ViewError::PathEscapeDenied));
        // Boundary check: "/app" mount must NOT match "/apple/bin".
        assert_eq!(
            reg.vfs_read(app, "/apple/bin"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(reg.telemetry().path_escapes_denied, 3);
    }

    #[test]
    fn test_vfs_cow_upper_quota_enforced() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(107);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        // /tmp has a 1024-byte CoW quota.
        reg.vfs_write(app, "/tmp/a", vec![0xAA; 600]).unwrap();
        assert_eq!(
            reg.vfs_write(app, "/tmp/b", vec![0xBB; 500]),
            Err(ViewError::QuotaExceeded)
        );
        // Existing write remains intact and exact remaining budget succeeds.
        assert_eq!(reg.vfs_read(app, "/tmp/a").unwrap().len(), 600);
        reg.vfs_write(app, "/tmp/b", vec![0xBB; 424]).unwrap();
        assert_eq!(reg.get_active_view(app).unwrap().vfs.total_upper_bytes(), 1024);
    }

    #[test]
    fn test_net_offline_airgap_refuses_all_packets() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(201);
        reg.register_view(
            app,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        let egress = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [1, 1, 1, 1],
            port: 443,
            target_loopback_pd: None,
        };
        let loopback = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [127, 0, 0, 1],
            port: 8080,
            target_loopback_pd: Some(app),
        };
        assert_eq!(
            reg.check_net_packet(app, &egress),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(
            reg.check_net_packet(app, &loopback),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(reg.telemetry().net_packets_denied, 2);
        assert_eq!(reg.telemetry().net_packets_allowed, 0);
    }

    #[test]
    fn test_net_cidr_port_protocol_allowlist_and_loopback_isolation() {
        let mut reg = seeded_registry();
        let app_a = AppPdId::new(202);
        let app_b = AppPdId::new(203);

        let mut net = NetViewPolicy::filtered(true);
        net.add_rule(
            NetRule::new(
                NetDirection::Egress,
                NetProtocol::Tcp,
                Ipv4Cidr::new([10, 20, 0, 0], 16).unwrap(),
                443,
                443,
            )
            .unwrap(),
        )
        .unwrap();

        reg.register_view(app_a, standard_vfs(), net, MediaViewBounds::default())
            .unwrap();

        // Permitted egress inside CIDR & port.
        let ok_pkt = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [10, 20, 5, 9],
            port: 443,
            target_loopback_pd: None,
        };
        assert!(reg.check_net_packet(app_a, &ok_pkt).is_ok());

        // Wrong port, wrong protocol, wrong CIDR, and wrong direction are all denied.
        let wrong_port = NetPacket { port: 80, ..ok_pkt };
        let wrong_proto = NetPacket {
            protocol: NetProtocol::Udp,
            ..ok_pkt
        };
        let wrong_ip = NetPacket {
            remote_ip: [10, 21, 0, 1],
            ..ok_pkt
        };
        let wrong_dir = NetPacket {
            direction: NetDirection::Ingress,
            ..ok_pkt
        };
        assert_eq!(
            reg.check_net_packet(app_a, &wrong_port),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(
            reg.check_net_packet(app_a, &wrong_proto),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(
            reg.check_net_packet(app_a, &wrong_ip),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(
            reg.check_net_packet(app_a, &wrong_dir),
            Err(ViewError::NetworkDenied)
        );

        // Own loopback is allowed; cross-app loopback to app_b is denied.
        let own_lo = NetPacket {
            direction: NetDirection::Egress,
            protocol: NetProtocol::Tcp,
            remote_ip: [127, 0, 0, 1],
            port: 9000,
            target_loopback_pd: Some(app_a),
        };
        let cross_lo = NetPacket {
            target_loopback_pd: Some(app_b),
            ..own_lo
        };
        assert!(reg.check_net_packet(app_a, &own_lo).is_ok());
        assert_eq!(
            reg.check_net_packet(app_a, &cross_lo),
            Err(ViewError::NetworkDenied)
        );
        assert_eq!(reg.telemetry().net_packets_allowed, 2);
        assert_eq!(reg.telemetry().net_packets_denied, 5);
    }

    #[test]
    fn test_media_fail_closed_defaults_and_surface_clamping() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(301);
        let bounds = MediaViewBounds::default();

        assert!(!bounds.allow_screen_capture);
        assert!(!bounds.allow_mic_capture);
        assert!(!bounds.allow_audio_playback);
        assert_eq!(bounds.clipboard, ClipboardScope::Denied);

        reg.register_view(app, standard_vfs(), NetViewPolicy::offline_airgap(), bounds)
            .unwrap();

        // Fail-closed denials.
        assert_eq!(
            reg.check_screen_capture(app),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_mic_capture(app),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_audio_playback(app),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(
            reg.check_clipboard(app, ClipboardScope::AppLocalOnly),
            Err(ViewError::MediaPermissionDenied)
        );
        assert_eq!(reg.telemetry().media_denials, 4);

        // Surface clamping.
        assert_eq!(
            reg.clamp_display_surface(app, 7680, 4320).unwrap(),
            (DEFAULT_MAX_SURFACE_WIDTH, DEFAULT_MAX_SURFACE_HEIGHT)
        );
        assert_eq!(
            reg.clamp_display_surface(app, 800, 600).unwrap(),
            (800, 600)
        );
    }

    #[test]
    fn test_media_explicit_grants_and_clipboard_scoping() {
        let mut reg = seeded_registry();
        let app = AppPdId::new(302);
        let bounds = MediaViewBounds {
            max_surface_width: 1280,
            max_surface_height: 720,
            max_surfaces: 2,
            allow_screen_capture: false,
            allow_mic_capture: true,
            allow_audio_playback: true,
            clipboard: ClipboardScope::ReadOnlyHost,
        };
        reg.register_view(app, standard_vfs(), NetViewPolicy::offline_airgap(), bounds)
            .unwrap();

        assert!(reg.check_mic_capture(app).is_ok());
        assert!(reg.check_audio_playback(app).is_ok());
        assert_eq!(
            reg.check_screen_capture(app),
            Err(ViewError::MediaPermissionDenied)
        );
        assert!(reg.check_clipboard(app, ClipboardScope::AppLocalOnly).is_ok());
        assert!(reg.check_clipboard(app, ClipboardScope::ReadOnlyHost).is_ok());
        assert_eq!(
            reg.check_clipboard(app, ClipboardScope::ReadWriteHost),
            Err(ViewError::MediaPermissionDenied)
        );
        assert!(bounds.check_surface_count(1).is_ok());
        assert_eq!(
            bounds.check_surface_count(2),
            Err(ViewError::MediaPermissionDenied)
        );
    }

    #[test]
    fn test_derive_child_view_monotonic_attenuation_succeeds() {
        let mut reg = seeded_registry();
        let parent = AppPdId::new(400);
        let child = AppPdId::new(401);

        let mut parent_net = NetViewPolicy::filtered(true);
        parent_net
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Any,
                    Ipv4Cidr::new([10, 0, 0, 0], 8).unwrap(),
                    80,
                    8443,
                )
                .unwrap(),
            )
            .unwrap();

        let parent_media = MediaViewBounds {
            max_surface_width: 1920,
            max_surface_height: 1080,
            max_surfaces: 4,
            allow_screen_capture: true,
            allow_mic_capture: true,
            allow_audio_playback: true,
            clipboard: ClipboardScope::ReadWriteHost,
        };

        reg.register_view(parent, standard_vfs(), parent_net, parent_media)
            .unwrap();

        // Child attenuates every subsystem: subpath RO mount, narrower CIDR/port/proto, stricter media.
        let mut child_vfs = VfsOverlayView::new();
        child_vfs
            .add_mount(
                MountEntry::with_subpath(
                    "/data/sub",
                    BASE_DATA_LAYER,
                    "sub",
                    MountAccess::ReadOnly,
                    0,
                )
                .unwrap(),
            )
            .unwrap();

        let mut child_net = NetViewPolicy::filtered(false);
        child_net
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 20, 30, 0], 24).unwrap(),
                    443,
                    443,
                )
                .unwrap(),
            )
            .unwrap();

        let child_media = MediaViewBounds {
            max_surface_width: 800,
            max_surface_height: 600,
            max_surfaces: 1,
            allow_screen_capture: false,
            allow_mic_capture: false,
            allow_audio_playback: true,
            clipboard: ClipboardScope::AppLocalOnly,
        };

        reg.derive_child_view(parent, child, child_vfs, child_net, child_media)
            .unwrap();

        // Child can read /data/sub/doc.txt, cannot write it, cannot read parent's /data/cfg.ini.
        assert_eq!(reg.vfs_read(child, "/data/sub/doc.txt").unwrap(), b"hello-sub");
        assert_eq!(
            reg.vfs_write(child, "/data/sub/doc.txt", b"no".to_vec()),
            Err(ViewError::ReadOnlyMount)
        );
        assert_eq!(
            reg.vfs_read(child, "/data/cfg.ini"),
            Err(ViewError::PathEscapeDenied)
        );
        assert_eq!(reg.telemetry().child_views_derived, 1);
    }

    #[test]
    fn test_derive_child_view_vfs_escalation_refused() {
        let mut reg = seeded_registry();
        let parent = AppPdId::new(410);
        reg.register_view(
            parent,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        // 1. Escalate ReadOnly /app to CopyOnWrite.
        let mut esc_rw = VfsOverlayView::new();
        esc_rw
            .add_mount(MountEntry::new("/app", BASE_APP_LAYER, MountAccess::CopyOnWrite, 512).unwrap())
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(411),
                esc_rw,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        // 2. Mount an unmounted prefix /etc.
        let mut esc_prefix = VfsOverlayView::new();
        esc_prefix
            .add_mount(MountEntry::new("/etc", 99, MountAccess::ReadOnly, 0).unwrap())
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(412),
                esc_prefix,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        // 3. Exceed parent's CoW upper quota on /data (parent = 4096, child = 8192).
        let mut esc_quota = VfsOverlayView::new();
        esc_quota
            .add_mount(
                MountEntry::new("/data", BASE_DATA_LAYER, MountAccess::CopyOnWrite, 8192).unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(413),
                esc_quota,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        // 4. Subpath remapping attack: mount /data/sub pointing at base_subpath "" (root of layer).
        let mut esc_remap = VfsOverlayView::new();
        esc_remap
            .add_mount(
                MountEntry::with_subpath("/data/sub", BASE_DATA_LAYER, "", MountAccess::ReadOnly, 0)
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(414),
                esc_remap,
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        assert_eq!(reg.telemetry().escalations_denied, 4);
    }

    #[test]
    fn test_derive_child_view_net_escalation_refused() {
        let mut reg = seeded_registry();
        let airgapped_parent = AppPdId::new(420);
        reg.register_view(
            airgapped_parent,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        // Cannot escape OfflineAirgap into Filtered.
        assert_eq!(
            reg.derive_child_view(
                airgapped_parent,
                AppPdId::new(421),
                standard_vfs(),
                NetViewPolicy::filtered(false),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        let filtered_parent = AppPdId::new(422);
        let mut pnet = NetViewPolicy::filtered(false);
        pnet.add_rule(
            NetRule::new(
                NetDirection::Egress,
                NetProtocol::Tcp,
                Ipv4Cidr::new([10, 20, 0, 0], 16).unwrap(),
                443,
                443,
            )
            .unwrap(),
        )
        .unwrap();
        reg.register_view(
            filtered_parent,
            standard_vfs(),
            pnet,
            MediaViewBounds::default(),
        )
        .unwrap();

        // Cannot enable loopback when parent disabled it.
        assert_eq!(
            reg.derive_child_view(
                filtered_parent,
                AppPdId::new(423),
                standard_vfs(),
                NetViewPolicy::filtered(true),
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        // Cannot widen CIDR (/16 -> /8), widen port (443 -> 443..=444), or widen protocol (Tcp -> Any).
        let mut wide_cidr = NetViewPolicy::filtered(false);
        wide_cidr
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 0, 0, 0], 8).unwrap(),
                    443,
                    443,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                filtered_parent,
                AppPdId::new(424),
                standard_vfs(),
                wide_cidr,
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        let mut wide_port = NetViewPolicy::filtered(false);
        wide_port
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Tcp,
                    Ipv4Cidr::new([10, 20, 1, 0], 24).unwrap(),
                    443,
                    444,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                filtered_parent,
                AppPdId::new(425),
                standard_vfs(),
                wide_port,
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );

        let mut wide_proto = NetViewPolicy::filtered(false);
        wide_proto
            .add_rule(
                NetRule::new(
                    NetDirection::Egress,
                    NetProtocol::Any,
                    Ipv4Cidr::new([10, 20, 1, 0], 24).unwrap(),
                    443,
                    443,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            reg.derive_child_view(
                filtered_parent,
                AppPdId::new(426),
                standard_vfs(),
                wide_proto,
                MediaViewBounds::default(),
            ),
            Err(ViewError::EscalationDenied)
        );
    }

    #[test]
    fn test_derive_child_view_media_escalation_refused() {
        let mut reg = seeded_registry();
        let parent = AppPdId::new(430);
        reg.register_view(
            parent,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::fail_closed(1280, 720, 2),
        )
        .unwrap();

        // Escalate screen capture.
        let mut esc_screen = MediaViewBounds::fail_closed(1280, 720, 2);
        esc_screen.allow_screen_capture = true;
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(431),
                standard_vfs(),
                NetViewPolicy::offline_airgap(),
                esc_screen,
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalate mic capture.
        let mut esc_mic = MediaViewBounds::fail_closed(1280, 720, 2);
        esc_mic.allow_mic_capture = true;
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(432),
                standard_vfs(),
                NetViewPolicy::offline_airgap(),
                esc_mic,
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalate surface width.
        let esc_dim = MediaViewBounds::fail_closed(1920, 720, 2);
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(433),
                standard_vfs(),
                NetViewPolicy::offline_airgap(),
                esc_dim,
            ),
            Err(ViewError::EscalationDenied)
        );

        // Escalate clipboard scope.
        let mut esc_clip = MediaViewBounds::fail_closed(1280, 720, 2);
        esc_clip.clipboard = ClipboardScope::AppLocalOnly;
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(434),
                standard_vfs(),
                NetViewPolicy::offline_airgap(),
                esc_clip,
            ),
            Err(ViewError::EscalationDenied)
        );
    }

    #[test]
    fn test_view_revocation_and_cascade() {
        let mut reg = seeded_registry();
        let parent = AppPdId::new(500);
        let child = AppPdId::new(501);
        let grandchild = AppPdId::new(502);

        reg.register_view(
            parent,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();
        reg.derive_child_view(
            parent,
            child,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();
        reg.derive_child_view(
            child,
            grandchild,
            standard_vfs(),
            NetViewPolicy::offline_airgap(),
            MediaViewBounds::default(),
        )
        .unwrap();

        reg.vfs_write(child, "/tmp/ephemeral", b"data".to_vec())
            .unwrap();
        assert_eq!(reg.active_view_count(), 3);

        // Cascade revocation revokes parent, child, and grandchild.
        let revoked_count = reg.revoke_view(parent, true).unwrap();
        assert_eq!(revoked_count, 3);
        assert_eq!(reg.active_view_count(), 0);
        assert_eq!(reg.telemetry().views_revoked, 3);

        // All subsequent operations on revoked views fail with ViewRevoked.
        assert_eq!(
            reg.vfs_read(parent, "/app/bin/viewer"),
            Err(ViewError::ViewRevoked(parent))
        );
        assert_eq!(
            reg.vfs_read(child, "/tmp/ephemeral"),
            Err(ViewError::ViewRevoked(child))
        );
        assert_eq!(
            reg.clamp_display_surface(grandchild, 800, 600),
            Err(ViewError::ViewRevoked(grandchild))
        );

        // Deriving a new child from a revoked parent is refused.
        assert_eq!(
            reg.derive_child_view(
                parent,
                AppPdId::new(503),
                standard_vfs(),
                NetViewPolicy::offline_airgap(),
                MediaViewBounds::default(),
            ),
            Err(ViewError::ParentViewRevoked(parent))
        );
    }
}
