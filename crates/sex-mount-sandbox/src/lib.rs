// SPDX-License-Identifier: GPL-3.0-only
//! Ring-3 Sandboxed Foreign Filesystem Mount Manager (`sex-mount-sandbox`).
//!
//! Enables USB thumb drives, camera SD cards, and external SSDs to mount safely
//! in ring 3 with zero ring-0 filesystem code:
//!
//! 1. **Superblock Magic Sniffer** ([`probe_filesystem`]): identifies SexFS v2,
//!    exFAT, FAT32, NTFS, and ext4 from the first 2048 bytes with strict bounds
//!    checks and zero panics on truncated or garbage input.
//! 2. **Sandboxed Mount Policy Enforcer** ([`MountSandboxManager`]):
//!    - Forces NTFS mounts to [`MountMode::ReadOnly`] (refuses read-write with
//!      [`MountError::NtfsWriteUnsupported`]).
//!    - Enforces mandatory security flags (`no_exec`, `no_suid`, `no_dev`) on
//!      all foreign and removable mounts.
//!    - Issues generation-tagged [`MountCapToken`] capabilities and sanitizes
//!      mount labels and relative paths (refusing `..`, NUL, control characters,
//!      backslashes, and reserved device names).
//! 3. **Safe-Eject & Surprise-Unplug State Machine**:
//!    - [`MountSandboxManager::request_safe_eject`] refuses while
//!      `open_write_handles > 0`, flushes `dirty_blocks` to `0`, revokes the
//!      [`MountCapToken`] by bumping its generation, and cleanly unmounts.
//!    - [`MountSandboxManager::handle_surprise_unplug`] immediately revokes the
//!      [`MountCapToken`] so subsequent I/O fails cleanly without crashing, and
//!      returns an [`UnsyncedUnplugReport`] for user notification.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Minimum bytes needed to probe every supported filesystem superblock
/// (ext4 magic sits at byte offset 1080..1082; 2048 covers the full header).
pub const PROBE_BYTES_LEN: usize = 2048;

/// Native SexFS superblock magic (`"SEXFSB1\0"` in little-endian u64).
pub const SEXFS_SB_MAGIC: u64 = 0x0031_4253_4658_4553;

/// Native SexFS format 2 version number (stored at offset 8..16 LE).
pub const SEXFS_V2_VERSION: u64 = 2;

/// Alternate compact SexFS v2 header magic (`"SEXFS2\0\0"` at offset 0..8).
pub const SEXFS_V2_ALT_MAGIC: &[u8; 8] = b"SEXFS2\0\0";

/// Boot sector signature (`0x55`, `0xAA`) at offset 510..512 for FAT/exFAT/NTFS.
pub const BOOT_SECTOR_SIG: [u8; 2] = [0x55, 0xAA];

/// ext4 superblock magic (`0xEF53` LE) at byte offset 1080..1082.
pub const EXT4_MAGIC: u16 = 0xEF53;

/// Maximum allowed length in bytes for a sanitized mount label.
pub const MAX_LABEL_LEN: usize = 64;

/// Maximum allowed length in bytes for a single path component.
pub const MAX_COMPONENT_LEN: usize = 255;

/// Maximum allowed length in bytes for a sanitized relative path.
pub const MAX_RELATIVE_PATH_LEN: usize = 4096;

/// Recognized filesystem types for removable and external storage media.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FsKind {
    /// Native SexOS copy-on-write filesystem (format 2).
    SexFsV2,
    /// Microsoft exFAT (SDXC cards, large USB flash drives).
    ExFat,
    /// FAT32 (legacy USB sticks, camera SDHC cards, EFI partitions).
    Fat32,
    /// Microsoft NTFS (external Windows drives; strictly read-only).
    Ntfs,
    /// Linux ext4 (external Linux drives).
    Ext4,
}

impl FsKind {
    /// Returns `true` if this is a foreign (non-SexOS-native) filesystem.
    pub const fn is_foreign(self) -> bool {
        !matches!(self, FsKind::SexFsV2)
    }

    /// Returns `true` if the sandboxed ring-3 mount policy permits writes.
    pub const fn supports_write(self) -> bool {
        !matches!(self, FsKind::Ntfs)
    }

    /// Canonical short name for display and logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            FsKind::SexFsV2 => "sexfs2",
            FsKind::ExFat => "exfat",
            FsKind::Fat32 => "fat32",
            FsKind::Ntfs => "ntfs",
            FsKind::Ext4 => "ext4",
        }
    }
}

/// Sniffs the first up-to-2048 bytes of a block device or partition to identify
/// its filesystem without panicking on truncated, empty, or garbage buffers.
pub fn probe_filesystem(first_2048_bytes: &[u8]) -> Option<FsKind> {
    // 1. Native SexFS v2: either real `SEXFSB1\0` + version 2 LE, or `SEXFS2\0\0`.
    if let Some(magic_slice) = first_2048_bytes.get(0..8) {
        if magic_slice == SEXFS_V2_ALT_MAGIC {
            return Some(FsKind::SexFsV2);
        }
        let magic = u64::from_le_bytes([
            magic_slice[0],
            magic_slice[1],
            magic_slice[2],
            magic_slice[3],
            magic_slice[4],
            magic_slice[5],
            magic_slice[6],
            magic_slice[7],
        ]);
        if magic == SEXFS_SB_MAGIC {
            if let Some(ver_slice) = first_2048_bytes.get(8..16) {
                let version = u64::from_le_bytes([
                    ver_slice[0],
                    ver_slice[1],
                    ver_slice[2],
                    ver_slice[3],
                    ver_slice[4],
                    ver_slice[5],
                    ver_slice[6],
                    ver_slice[7],
                ]);
                if version == SEXFS_V2_VERSION {
                    return Some(FsKind::SexFsV2);
                }
            }
        }
    }

    // 2. Boot-sector filesystems (require 0x55AA signature at offset 510..512).
    if first_2048_bytes.get(510..512) == Some(&BOOT_SECTOR_SIG) {
        if first_2048_bytes.get(3..11) == Some(b"EXFAT   ") {
            return Some(FsKind::ExFat);
        }
        if first_2048_bytes.get(3..11) == Some(b"NTFS    ") {
            return Some(FsKind::Ntfs);
        }
        if first_2048_bytes.get(82..90) == Some(b"FAT32   ") {
            return Some(FsKind::Fat32);
        }
    }

    // 3. ext4 superblock magic (0xEF53 LE at byte offset 1080..1082).
    if let Some(ext_magic) = first_2048_bytes.get(1080..1082) {
        let val = u16::from_le_bytes([ext_magic[0], ext_magic[1]]);
        if val == EXT4_MAGIC {
            return Some(FsKind::Ext4);
        }
    }

    None
}

/// Unique identifier for a mount slot managed by [`MountSandboxManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MountId(pub u32);

/// Generation-tagged capability token authorizing ring-3 I/O against a mount.
///
/// Any safe eject or surprise unplug bumps the mount's generation, instantly
/// invalidating all previously issued tokens for that mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MountCapToken {
    pub mount_id: MountId,
    pub generation: u64,
}

/// Access mode for a mounted volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MountMode {
    ReadOnly,
    ReadWrite,
}

/// Security flags enforced on a mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MountFlags {
    /// Prevent executing binaries from the mounted volume.
    pub no_exec: bool,
    /// Ignore setuid/setgid privilege bits on the mounted volume.
    pub no_suid: bool,
    /// Disallow interpreting character/block special device nodes.
    pub no_dev: bool,
}

impl MountFlags {
    /// Mandatory hardened flag set for all foreign and removable mounts.
    pub const SANDBOXED: Self = Self {
        no_exec: true,
        no_suid: true,
        no_dev: true,
    };

    /// Permissive flag set (only honored for non-removable native SexFS v2).
    pub const PERMISSIVE: Self = Self {
        no_exec: false,
        no_suid: false,
        no_dev: false,
    };
}

/// Parameters for requesting a new sandboxed mount.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountRequest<'a> {
    pub fs_kind: FsKind,
    pub label: &'a str,
    pub requested_mode: MountMode,
    pub requested_flags: MountFlags,
    pub removable: bool,
}

/// Lifecycle state of a mount entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MountState {
    Mounted,
    Unmounted,
    SurpriseUnplugged,
}

/// Reason a mount label or relative path was rejected by sanitization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PathError {
    Empty,
    TooLong,
    AbsolutePath,
    PathTraversal,
    NulByte,
    ControlChar,
    Backslash,
    ReservedDeviceName,
}

/// Errors returned by mount and capability-gated operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MountError {
    UnknownFilesystem,
    NtfsWriteUnsupported,
    InvalidLabel(PathError),
    InvalidPath(PathError),
    DuplicateLabel,
    MountNotFound,
    StaleToken,
    ReadOnlyMount,
    HandleOverflow,
    HandleUnderflow,
}

/// Errors returned by safe-eject and unplug operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EjectError {
    MountNotFound,
    NotMounted,
    BusyOpenWriters { open_write_handles: u32 },
}

/// Summary returned upon a clean safe eject.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SafeEjectReport {
    pub mount_id: MountId,
    pub flushed_dirty_blocks: u64,
    pub revoked_generation: u64,
    pub new_generation: u64,
}

/// Diagnostic report returned when a device is yanked without safe eject.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnsyncedUnplugReport {
    pub mount_id: MountId,
    pub lost_dirty_blocks: u64,
    pub open_writers_aborted: u32,
}

/// Metadata and live accounting for a mount slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountEntry {
    pub id: MountId,
    pub fs_kind: FsKind,
    pub label: String,
    pub mount_point: String,
    pub mode: MountMode,
    pub flags: MountFlags,
    pub removable: bool,
    pub generation: u64,
    pub state: MountState,
    pub open_read_handles: u32,
    pub open_write_handles: u32,
    pub dirty_blocks: u64,
}

/// Checks whether a path segment matches a DOS/Windows reserved device name
/// (case-insensitive, including stems before a `.` extension, e.g. `CON.txt`).
fn is_reserved_device_name(component: &str) -> bool {
    let stem = match component.find('.') {
        Some(idx) => &component[..idx],
        None => component,
    };
    let stem = stem.trim_end_matches(' ');
    let bytes = stem.as_bytes();
    if bytes.len() == 3 {
        let up = [
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
        ];
        return matches!(&up, b"CON" | b"PRN" | b"AUX" | b"NUL");
    }
    if bytes.len() == 4 {
        let prefix = [
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
        ];
        let digit = bytes[3];
        if matches!(&prefix, b"COM" | b"LPT") && (b'1'..=b'9').contains(&digit) {
            return true;
        }
    }
    false
}

/// Scans a string for forbidden control characters, NUL bytes, or backslashes.
fn validate_chars(raw: &str) -> Result<(), PathError> {
    for ch in raw.chars() {
        if ch == '\0' {
            return Err(PathError::NulByte);
        }
        if ch.is_control() {
            return Err(PathError::ControlChar);
        }
        if ch == '\\' {
            return Err(PathError::Backslash);
        }
    }
    Ok(())
}

/// Sanitizes a volume mount label into a single safe directory component.
///
/// Refuses empty/whitespace-only labels, labels exceeding [`MAX_LABEL_LEN`],
/// NUL bytes, control characters, backslashes, forward slashes, `.` / `..`,
/// and reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`,
/// `LPT1`..`LPT9`).
pub fn sanitize_mount_label(raw: &str) -> Result<String, PathError> {
    validate_chars(raw)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(PathError::Empty);
    }
    if trimmed.len() > MAX_LABEL_LEN {
        return Err(PathError::TooLong);
    }
    if trimmed.contains('/') || trimmed == "." || trimmed == ".." {
        return Err(PathError::PathTraversal);
    }
    if is_reserved_device_name(trimmed) {
        return Err(PathError::ReservedDeviceName);
    }
    Ok(String::from(trimmed))
}

/// Sanitizes a relative path within a mounted volume.
///
/// Refuses empty paths, absolute paths, NUL bytes, control characters,
/// backslashes, `.` / `..` traversal segments, oversized paths/components,
/// and reserved device names in any segment.
pub fn sanitize_relative_path(raw: &str) -> Result<String, PathError> {
    validate_chars(raw)?;
    if raw.is_empty() {
        return Err(PathError::Empty);
    }
    if raw.len() > MAX_RELATIVE_PATH_LEN {
        return Err(PathError::TooLong);
    }
    if raw.starts_with('/') {
        return Err(PathError::AbsolutePath);
    }

    let mut clean_segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." {
            return Err(PathError::PathTraversal);
        }
        if seg.len() > MAX_COMPONENT_LEN {
            return Err(PathError::TooLong);
        }
        if is_reserved_device_name(seg) {
            return Err(PathError::ReservedDeviceName);
        }
        clean_segments.push(seg);
    }

    if clean_segments.is_empty() {
        return Err(PathError::Empty);
    }

    Ok(clean_segments.join("/"))
}

/// Ring-3 sandboxed mount policy enforcer and hotplug/eject state machine.
#[derive(Clone, Debug, Default)]
pub struct MountSandboxManager {
    mounts: Vec<MountEntry>,
    next_id: u32,
}

impl MountSandboxManager {
    /// Creates an empty mount sandbox manager.
    pub const fn new() -> Self {
        Self {
            mounts: Vec::new(),
            next_id: 1,
        }
    }

    /// Probes the first 2048 bytes of a device and mounts it under the
    /// sandboxed policy.
    pub fn mount_from_probe(
        &mut self,
        first_2048_bytes: &[u8],
        label: &str,
        requested_mode: MountMode,
        requested_flags: MountFlags,
        removable: bool,
    ) -> Result<MountCapToken, MountError> {
        let fs_kind = probe_filesystem(first_2048_bytes).ok_or(MountError::UnknownFilesystem)?;
        self.mount(MountRequest {
            fs_kind,
            label,
            requested_mode,
            requested_flags,
            removable,
        })
    }

    /// Mounts a volume according to sandbox security policies and returns a
    /// generation-tagged [`MountCapToken`].
    pub fn mount(&mut self, req: MountRequest<'_>) -> Result<MountCapToken, MountError> {
        // Policy 1: NTFS is strictly read-only in ring 3.
        if req.fs_kind == FsKind::Ntfs && req.requested_mode == MountMode::ReadWrite {
            return Err(MountError::NtfsWriteUnsupported);
        }

        // Policy 2: Sanitize label and ensure no active mount uses the same label.
        let clean_label = sanitize_mount_label(req.label).map_err(MountError::InvalidLabel)?;
        if self
            .mounts
            .iter()
            .any(|m| m.state == MountState::Mounted && m.label == clean_label)
        {
            return Err(MountError::DuplicateLabel);
        }

        // Policy 3: Mandatory security flags on all foreign or removable mounts.
        let enforced_flags = if req.fs_kind.is_foreign() || req.removable {
            MountFlags::SANDBOXED
        } else {
            req.requested_flags
        };

        let enforced_mode = if req.fs_kind == FsKind::Ntfs {
            MountMode::ReadOnly
        } else {
            req.requested_mode
        };

        let id = MountId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let initial_generation: u64 = 1;
        let mount_point = format!("/media/{}", clean_label);

        self.mounts.push(MountEntry {
            id,
            fs_kind: req.fs_kind,
            label: clean_label,
            mount_point,
            mode: enforced_mode,
            flags: enforced_flags,
            removable: req.removable,
            generation: initial_generation,
            state: MountState::Mounted,
            open_read_handles: 0,
            open_write_handles: 0,
            dirty_blocks: 0,
        });

        Ok(MountCapToken {
            mount_id: id,
            generation: initial_generation,
        })
    }

    /// Looks up a mount entry by its [`MountId`], regardless of lifecycle state.
    pub fn get_mount(&self, mount_id: MountId) -> Option<&MountEntry> {
        self.mounts.iter().find(|m| m.id == mount_id)
    }

    /// Returns all currently mounted entries.
    pub fn active_mounts(&self) -> Vec<&MountEntry> {
        self.mounts
            .iter()
            .filter(|m| m.state == MountState::Mounted)
            .collect()
    }

    /// Validates a [`MountCapToken`] against live mount state and generation.
    pub fn validate_token(&self, token: MountCapToken) -> Result<&MountEntry, MountError> {
        let entry = self
            .mounts
            .iter()
            .find(|m| m.id == token.mount_id)
            .ok_or(MountError::MountNotFound)?;
        if entry.state != MountState::Mounted || entry.generation != token.generation {
            return Err(MountError::StaleToken);
        }
        Ok(entry)
    }

    fn validate_token_mut(&mut self, token: MountCapToken) -> Result<&mut MountEntry, MountError> {
        let entry = self
            .mounts
            .iter_mut()
            .find(|m| m.id == token.mount_id)
            .ok_or(MountError::MountNotFound)?;
        if entry.state != MountState::Mounted || entry.generation != token.generation {
            return Err(MountError::StaleToken);
        }
        Ok(entry)
    }

    /// Resolves and sanitizes a relative path inside the volume authorized by
    /// `token`, returning an absolute sandboxed path under `/media/<label>/...`.
    pub fn resolve_path(
        &self,
        token: MountCapToken,
        relative_path: &str,
    ) -> Result<String, MountError> {
        let entry = self.validate_token(token)?;
        let clean = sanitize_relative_path(relative_path).map_err(MountError::InvalidPath)?;
        Ok(format!("{}/{}", entry.mount_point, clean))
    }

    /// Opens a read handle against the mount authorized by `token`.
    pub fn open_read_handle(&mut self, token: MountCapToken) -> Result<u32, MountError> {
        let entry = self.validate_token_mut(token)?;
        entry.open_read_handles = entry
            .open_read_handles
            .checked_add(1)
            .ok_or(MountError::HandleOverflow)?;
        Ok(entry.open_read_handles)
    }

    /// Closes a read handle against the mount authorized by `token`.
    pub fn close_read_handle(&mut self, token: MountCapToken) -> Result<u32, MountError> {
        let entry = self.validate_token_mut(token)?;
        entry.open_read_handles = entry
            .open_read_handles
            .checked_sub(1)
            .ok_or(MountError::HandleUnderflow)?;
        Ok(entry.open_read_handles)
    }

    /// Opens a write handle against the mount authorized by `token`.
    /// Refused on [`MountMode::ReadOnly`] mounts.
    pub fn open_write_handle(&mut self, token: MountCapToken) -> Result<u32, MountError> {
        let entry = self.validate_token_mut(token)?;
        if entry.mode == MountMode::ReadOnly {
            return Err(MountError::ReadOnlyMount);
        }
        entry.open_write_handles = entry
            .open_write_handles
            .checked_add(1)
            .ok_or(MountError::HandleOverflow)?;
        Ok(entry.open_write_handles)
    }

    /// Closes a write handle against the mount authorized by `token`.
    pub fn close_write_handle(&mut self, token: MountCapToken) -> Result<u32, MountError> {
        let entry = self.validate_token_mut(token)?;
        entry.open_write_handles = entry
            .open_write_handles
            .checked_sub(1)
            .ok_or(MountError::HandleUnderflow)?;
        Ok(entry.open_write_handles)
    }

    /// Records newly dirtied blocks awaiting writeback on a writable mount.
    pub fn record_dirty_blocks(
        &mut self,
        token: MountCapToken,
        blocks: u64,
    ) -> Result<u64, MountError> {
        let entry = self.validate_token_mut(token)?;
        if entry.mode == MountMode::ReadOnly {
            return Err(MountError::ReadOnlyMount);
        }
        entry.dirty_blocks = entry.dirty_blocks.saturating_add(blocks);
        Ok(entry.dirty_blocks)
    }

    /// Requests a clean safe eject:
    /// - Refuses with [`EjectError::BusyOpenWriters`] if `open_write_handles > 0`.
    /// - Flushes `dirty_blocks` -> `0`.
    /// - Revokes the [`MountCapToken`] by bumping the mount's generation.
    /// - Transitions the mount to [`MountState::Unmounted`].
    pub fn request_safe_eject(
        &mut self,
        mount_id: MountId,
    ) -> Result<SafeEjectReport, EjectError> {
        let entry = self
            .mounts
            .iter_mut()
            .find(|m| m.id == mount_id)
            .ok_or(EjectError::MountNotFound)?;
        if entry.state != MountState::Mounted {
            return Err(EjectError::NotMounted);
        }
        if entry.open_write_handles > 0 {
            return Err(EjectError::BusyOpenWriters {
                open_write_handles: entry.open_write_handles,
            });
        }

        let flushed_dirty_blocks = entry.dirty_blocks;
        entry.dirty_blocks = 0;
        entry.open_read_handles = 0;

        let revoked_generation = entry.generation;
        entry.generation = entry.generation.wrapping_add(1);
        entry.state = MountState::Unmounted;

        Ok(SafeEjectReport {
            mount_id,
            flushed_dirty_blocks,
            revoked_generation,
            new_generation: entry.generation,
        })
    }

    /// Handles an unexpected physical disconnect (USB yanked / SD card pulled):
    /// - Immediately revokes the [`MountCapToken`] by bumping the generation so
    ///   all subsequent I/O fails cleanly with [`MountError::StaleToken`].
    /// - Transitions the mount to [`MountState::SurpriseUnplugged`].
    /// - Returns an [`UnsyncedUnplugReport`] detailing lost dirty blocks and
    ///   aborted writers for user notification.
    pub fn handle_surprise_unplug(
        &mut self,
        mount_id: MountId,
    ) -> Result<UnsyncedUnplugReport, EjectError> {
        let entry = self
            .mounts
            .iter_mut()
            .find(|m| m.id == mount_id)
            .ok_or(EjectError::MountNotFound)?;
        if entry.state != MountState::Mounted {
            return Err(EjectError::NotMounted);
        }

        let lost_dirty_blocks = entry.dirty_blocks;
        let open_writers_aborted = entry.open_write_handles;

        entry.dirty_blocks = 0;
        entry.open_write_handles = 0;
        entry.open_read_handles = 0;
        entry.generation = entry.generation.wrapping_add(1);
        entry.state = MountState::SurpriseUnplugged;

        Ok(UnsyncedUnplugReport {
            mount_id,
            lost_dirty_blocks,
            open_writers_aborted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_boot_sector_buf(offset: usize, magic: &[u8], with_sig: bool) -> Vec<u8> {
        let mut buf = vec![0u8; PROBE_BYTES_LEN];
        buf[offset..offset + magic.len()].copy_from_slice(magic);
        if with_sig {
            buf[510] = 0x55;
            buf[511] = 0xAA;
        }
        buf
    }

    #[test]
    fn probe_sexfs_v2_native_superblock() {
        let mut buf = vec![0u8; PROBE_BYTES_LEN];
        buf[0..8].copy_from_slice(&SEXFS_SB_MAGIC.to_le_bytes());
        buf[8..16].copy_from_slice(&SEXFS_V2_VERSION.to_le_bytes());
        assert_eq!(probe_filesystem(&buf), Some(FsKind::SexFsV2));

        // Format 1 should not match SexFsV2.
        buf[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(probe_filesystem(&buf), None);
    }

    #[test]
    fn probe_sexfs_v2_alt_magic() {
        let mut buf = vec![0u8; 64];
        buf[0..8].copy_from_slice(SEXFS_V2_ALT_MAGIC);
        assert_eq!(probe_filesystem(&buf), Some(FsKind::SexFsV2));
    }

    #[test]
    fn probe_exfat_magic_and_boot_sig() {
        let valid = make_boot_sector_buf(3, b"EXFAT   ", true);
        assert_eq!(probe_filesystem(&valid), Some(FsKind::ExFat));

        let missing_sig = make_boot_sector_buf(3, b"EXFAT   ", false);
        assert_eq!(probe_filesystem(&missing_sig), None);
    }

    #[test]
    fn probe_fat32_magic_and_boot_sig() {
        let valid = make_boot_sector_buf(82, b"FAT32   ", true);
        assert_eq!(probe_filesystem(&valid), Some(FsKind::Fat32));

        let missing_sig = make_boot_sector_buf(82, b"FAT32   ", false);
        assert_eq!(probe_filesystem(&missing_sig), None);
    }

    #[test]
    fn probe_ntfs_magic_and_boot_sig() {
        let valid = make_boot_sector_buf(3, b"NTFS    ", true);
        assert_eq!(probe_filesystem(&valid), Some(FsKind::Ntfs));

        let missing_sig = make_boot_sector_buf(3, b"NTFS    ", false);
        assert_eq!(probe_filesystem(&missing_sig), None);
    }

    #[test]
    fn probe_ext4_magic_at_1080() {
        let mut buf = vec![0u8; PROBE_BYTES_LEN];
        buf[1080..1082].copy_from_slice(&EXT4_MAGIC.to_le_bytes());
        assert_eq!(probe_filesystem(&buf), Some(FsKind::Ext4));
    }

    #[test]
    fn probe_truncated_and_garbage_buffers_never_panic() {
        assert_eq!(probe_filesystem(&[]), None);
        for len in [1, 3, 7, 8, 15, 16, 89, 510, 511, 512, 1080, 1081, 2048] {
            let zeros = vec![0u8; len];
            assert_eq!(probe_filesystem(&zeros), None);
            let ones = vec![0xFFu8; len];
            assert_eq!(probe_filesystem(&ones), None);
        }

        // Truncated right before ext4 magic ends (1081 bytes).
        let mut trunc_ext4 = vec![0u8; 1081];
        trunc_ext4[1080] = 0x53;
        assert_eq!(probe_filesystem(&trunc_ext4), None);

        // Truncated right before 0x55AA signature ends (511 bytes).
        let mut trunc_fat = vec![0u8; 511];
        trunc_fat[3..11].copy_from_slice(b"EXFAT   ");
        trunc_fat[510] = 0x55;
        assert_eq!(probe_filesystem(&trunc_fat), None);
    }

    #[test]
    fn ntfs_refuses_read_write_and_enforces_read_only() {
        let mut mgr = MountSandboxManager::new();
        let err = mgr.mount(MountRequest {
            fs_kind: FsKind::Ntfs,
            label: "WIN_BACKUP",
            requested_mode: MountMode::ReadWrite,
            requested_flags: MountFlags::PERMISSIVE,
            removable: true,
        });
        assert_eq!(err, Err(MountError::NtfsWriteUnsupported));

        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::Ntfs,
                label: "WIN_BACKUP",
                requested_mode: MountMode::ReadOnly,
                requested_flags: MountFlags::PERMISSIVE,
                removable: true,
            })
            .expect("NTFS read-only mount should succeed");

        let entry = mgr.validate_token(token).unwrap();
        assert_eq!(entry.mode, MountMode::ReadOnly);
        assert_eq!(entry.flags, MountFlags::SANDBOXED);
        assert_eq!(mgr.open_write_handle(token), Err(MountError::ReadOnlyMount));
        assert_eq!(
            mgr.record_dirty_blocks(token, 4),
            Err(MountError::ReadOnlyMount)
        );
    }

    #[test]
    fn mandatory_security_flags_enforced_on_foreign_removable_mounts() {
        let mut mgr = MountSandboxManager::new();
        for (kind, label) in [
            (FsKind::ExFat, "CAMERA_SD"),
            (FsKind::Fat32, "THUMB_32G"),
            (FsKind::Ext4, "LINUX_SSD"),
        ] {
            let token = mgr
                .mount(MountRequest {
                    fs_kind: kind,
                    label,
                    requested_mode: MountMode::ReadWrite,
                    requested_flags: MountFlags::PERMISSIVE,
                    removable: true,
                })
                .expect("foreign mount should succeed");
            let entry = mgr.validate_token(token).unwrap();
            assert!(entry.flags.no_exec);
            assert!(entry.flags.no_suid);
            assert!(entry.flags.no_dev);
        }
    }

    #[test]
    fn mount_from_probe_detects_and_mounts_or_rejects_unknown() {
        let mut mgr = MountSandboxManager::new();
        let sd_buf = make_boot_sector_buf(3, b"EXFAT   ", true);
        let token = mgr
            .mount_from_probe(
                &sd_buf,
                "EOS_DIGITAL",
                MountMode::ReadWrite,
                MountFlags::PERMISSIVE,
                true,
            )
            .expect("probed exFAT should mount");
        let entry = mgr.validate_token(token).unwrap();
        assert_eq!(entry.fs_kind, FsKind::ExFat);
        assert_eq!(entry.mount_point, "/media/EOS_DIGITAL");

        let garbage = vec![0xABu8; 512];
        assert_eq!(
            mgr.mount_from_probe(
                &garbage,
                "UNKNOWN",
                MountMode::ReadOnly,
                MountFlags::SANDBOXED,
                true,
            ),
            Err(MountError::UnknownFilesystem)
        );
    }

    #[test]
    fn sanitize_label_rejects_unsafe_inputs() {
        assert_eq!(sanitize_mount_label(""), Err(PathError::Empty));
        assert_eq!(sanitize_mount_label("   "), Err(PathError::Empty));
        assert_eq!(sanitize_mount_label(".."), Err(PathError::PathTraversal));
        assert_eq!(sanitize_mount_label("."), Err(PathError::PathTraversal));
        assert_eq!(
            sanitize_mount_label("foo/bar"),
            Err(PathError::PathTraversal)
        );
        assert_eq!(sanitize_mount_label("usb\0drive"), Err(PathError::NulByte));
        assert_eq!(
            sanitize_mount_label("usb\x1fdrive"),
            Err(PathError::ControlChar)
        );
        assert_eq!(
            sanitize_mount_label("usb\x7fdrive"),
            Err(PathError::ControlChar)
        );
        assert_eq!(
            sanitize_mount_label("usb\\drive"),
            Err(PathError::Backslash)
        );
        for reserved in ["CON", "con", "PRN", "aux", "NUL", "COM1", "com9", "LPT1", "lpt9", "CON.txt"] {
            assert_eq!(
                sanitize_mount_label(reserved),
                Err(PathError::ReservedDeviceName),
                "expected reserved rejection for {}",
                reserved
            );
        }
        let too_long = "A".repeat(MAX_LABEL_LEN + 1);
        assert_eq!(sanitize_mount_label(&too_long), Err(PathError::TooLong));
        assert_eq!(sanitize_mount_label("  MY_USB_01  "), Ok(String::from("MY_USB_01")));
    }

    #[test]
    fn sanitize_relative_path_rejects_traversal_and_bad_chars() {
        assert_eq!(sanitize_relative_path(""), Err(PathError::Empty));
        assert_eq!(
            sanitize_relative_path("/etc/passwd"),
            Err(PathError::AbsolutePath)
        );
        assert_eq!(
            sanitize_relative_path("../secret"),
            Err(PathError::PathTraversal)
        );
        assert_eq!(
            sanitize_relative_path("DCIM/../../etc/shadow"),
            Err(PathError::PathTraversal)
        );
        assert_eq!(
            sanitize_relative_path("./photo.jpg"),
            Err(PathError::PathTraversal)
        );
        assert_eq!(
            sanitize_relative_path("DCIM/bad\0name.jpg"),
            Err(PathError::NulByte)
        );
        assert_eq!(
            sanitize_relative_path("DCIM/bad\nname.jpg"),
            Err(PathError::ControlChar)
        );
        assert_eq!(
            sanitize_relative_path("DCIM\\100CANON\\IMG.JPG"),
            Err(PathError::Backslash)
        );
        assert_eq!(
            sanitize_relative_path("photos/AUX/pic.png"),
            Err(PathError::ReservedDeviceName)
        );
        assert_eq!(
            sanitize_relative_path("photos/lpt4.bin"),
            Err(PathError::ReservedDeviceName)
        );
        assert_eq!(
            sanitize_relative_path("DCIM/100CANON/IMG_0001.JPG"),
            Ok(String::from("DCIM/100CANON/IMG_0001.JPG"))
        );
    }

    #[test]
    fn resolve_path_scopes_under_mount_point_and_refuses_traversal() {
        let mut mgr = MountSandboxManager::new();
        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::Fat32,
                label: "CAM_SD",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        assert_eq!(
            mgr.resolve_path(token, "DCIM/IMG_42.JPG"),
            Ok(String::from("/media/CAM_SD/DCIM/IMG_42.JPG"))
        );
        assert_eq!(
            mgr.resolve_path(token, "../escape"),
            Err(MountError::InvalidPath(PathError::PathTraversal))
        );
    }

    #[test]
    fn safe_eject_refuses_while_open_writers_exist() {
        let mut mgr = MountSandboxManager::new();
        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::ExFat,
                label: "USB_WORK",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        assert_eq!(mgr.open_write_handle(token), Ok(1));
        assert_eq!(mgr.open_write_handle(token), Ok(2));
        assert_eq!(mgr.record_dirty_blocks(token, 12), Ok(12));

        assert_eq!(
            mgr.request_safe_eject(token.mount_id),
            Err(EjectError::BusyOpenWriters {
                open_write_handles: 2
            })
        );

        // Mount remains active and dirty blocks untouched until writers close.
        let entry = mgr.validate_token(token).unwrap();
        assert_eq!(entry.state, MountState::Mounted);
        assert_eq!(entry.dirty_blocks, 12);
    }

    #[test]
    fn safe_eject_flushes_dirty_blocks_and_revokes_token() {
        let mut mgr = MountSandboxManager::new();
        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::Ext4,
                label: "EXT_SSD",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        mgr.open_write_handle(token).unwrap();
        mgr.record_dirty_blocks(token, 48).unwrap();
        mgr.close_write_handle(token).unwrap();

        let report = mgr
            .request_safe_eject(token.mount_id)
            .expect("safe eject should succeed with 0 open writers");
        assert_eq!(
            report,
            SafeEjectReport {
                mount_id: token.mount_id,
                flushed_dirty_blocks: 48,
                revoked_generation: 1,
                new_generation: 2,
            }
        );

        let entry = mgr.get_mount(token.mount_id).unwrap();
        assert_eq!(entry.state, MountState::Unmounted);
        assert_eq!(entry.dirty_blocks, 0);
        assert_eq!(entry.generation, 2);

        // Old token is now rejected.
        assert_eq!(mgr.validate_token(token), Err(MountError::StaleToken));
        // Second eject is rejected cleanly.
        assert_eq!(
            mgr.request_safe_eject(token.mount_id),
            Err(EjectError::NotMounted)
        );
    }

    #[test]
    fn surprise_unplug_revokes_token_and_reports_unsynced_loss() {
        let mut mgr = MountSandboxManager::new();
        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::ExFat,
                label: "YANK_ME",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        mgr.open_write_handle(token).unwrap();
        mgr.open_write_handle(token).unwrap();
        mgr.record_dirty_blocks(token, 137).unwrap();

        let report = mgr
            .handle_surprise_unplug(token.mount_id)
            .expect("surprise unplug should return loss report");
        assert_eq!(
            report,
            UnsyncedUnplugReport {
                mount_id: token.mount_id,
                lost_dirty_blocks: 137,
                open_writers_aborted: 2,
            }
        );

        let entry = mgr.get_mount(token.mount_id).unwrap();
        assert_eq!(entry.state, MountState::SurpriseUnplugged);
        assert_eq!(entry.dirty_blocks, 0);
        assert_eq!(entry.open_write_handles, 0);
        assert_eq!(entry.generation, token.generation + 1);

        // Subsequent I/O with old token fails cleanly without panicking.
        assert_eq!(
            mgr.resolve_path(token, "notes.txt"),
            Err(MountError::StaleToken)
        );
        assert_eq!(
            mgr.open_read_handle(token),
            Err(MountError::StaleToken)
        );
        assert_eq!(
            mgr.record_dirty_blocks(token, 1),
            Err(MountError::StaleToken)
        );
    }

    #[test]
    fn stale_and_forged_tokens_rejected_across_operations() {
        let mut mgr = MountSandboxManager::new();
        let token = mgr
            .mount(MountRequest {
                fs_kind: FsKind::Fat32,
                label: "TOKEN_TEST",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        let wrong_gen = MountCapToken {
            mount_id: token.mount_id,
            generation: token.generation + 99,
        };
        assert_eq!(mgr.validate_token(wrong_gen), Err(MountError::StaleToken));
        assert_eq!(
            mgr.resolve_path(wrong_gen, "a/b.txt"),
            Err(MountError::StaleToken)
        );
        assert_eq!(
            mgr.open_write_handle(wrong_gen),
            Err(MountError::StaleToken)
        );

        let nonexistent = MountCapToken {
            mount_id: MountId(9999),
            generation: 1,
        };
        assert_eq!(
            mgr.validate_token(nonexistent),
            Err(MountError::MountNotFound)
        );
    }

    #[test]
    fn duplicate_active_label_rejected_and_reusable_after_eject() {
        let mut mgr = MountSandboxManager::new();
        let t1 = mgr
            .mount(MountRequest {
                fs_kind: FsKind::SexFsV2,
                label: "ARCHIVE",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .unwrap();

        let dup = mgr.mount(MountRequest {
            fs_kind: FsKind::SexFsV2,
            label: "ARCHIVE",
            requested_mode: MountMode::ReadWrite,
            requested_flags: MountFlags::SANDBOXED,
            removable: true,
        });
        assert_eq!(dup, Err(MountError::DuplicateLabel));

        mgr.request_safe_eject(t1.mount_id).unwrap();

        let t2 = mgr
            .mount(MountRequest {
                fs_kind: FsKind::SexFsV2,
                label: "ARCHIVE",
                requested_mode: MountMode::ReadWrite,
                requested_flags: MountFlags::SANDBOXED,
                removable: true,
            })
            .expect("re-mounting same label after eject should succeed");
        assert_ne!(t1.mount_id, t2.mount_id);
        assert_eq!(mgr.active_mounts().len(), 1);
    }
}
