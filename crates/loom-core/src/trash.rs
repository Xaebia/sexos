// SPDX-License-Identifier: GPL-3.0-only
//! Transactional atomic Trash (`/.Trash/{info,files}`) with original-path & timestamp
//! metadata, conflict-free restore, legacy `.Trash/.info` compatibility, and empty-trash
//! space reclamation.
//!
//! Pure `#![no_std]` + `alloc` engine driven by the [`TrashFs`] trait so both Loom
//! (`apps/files`) and host unit tests execute the exact same transactional state machine.

use alloc::format;
use alloc::vec::Vec;

pub const TRASH_DIR: &[u8] = b".Trash";
pub const TRASH_FILES_SUBDIR: &[u8] = b"files";
pub const TRASH_INFO_SUBDIR: &[u8] = b"info";
pub const LEGACY_INFO_SUBDIR: &[u8] = b".info";
pub const TRASH_INFO_EXT: &[u8] = b".trashinfo";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrashError {
    NotFound,
    InvalidPath,
    InvalidMetadata,
    AlreadyExists,
    Io,
    NoSpace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsEntry {
    pub name: Vec<u8>,
    pub dir: bool,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashInfo {
    pub original_path: Vec<u8>,
    pub deletion_timestamp: u64,
    pub size: u64,
    pub is_dir: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashedEntry {
    pub id: Vec<u8>,
    pub file_path: Vec<u8>,
    pub info_path: Vec<u8>,
    pub info: TrashInfo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashListItem {
    pub id: Vec<u8>,
    pub file_path: Vec<u8>,
    pub size: u64,
    pub is_dir: bool,
    pub info: Option<TrashInfo>,
    pub legacy: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoredEntry {
    pub from_trash: Vec<u8>,
    pub restored_to: Vec<u8>,
    pub conflict_renamed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EmptyReceipt {
    pub items_removed: usize,
    pub files_removed: usize,
    pub bytes_reclaimed: u64,
}

/// Abstract filesystem operations needed for atomic Trash transactions.
pub trait TrashFs {
    fn exists(&mut self, path: &[u8]) -> bool;
    fn stat_size_dir(&mut self, path: &[u8]) -> Result<(u64, bool), TrashError>;
    fn list(&mut self, dir: &[u8]) -> Result<Vec<FsEntry>, TrashError>;
    fn mkdir(&mut self, dir: &[u8]) -> Result<(), TrashError>;
    fn read_all(&mut self, path: &[u8], max_bytes: usize) -> Result<Vec<u8>, TrashError>;
    fn write_all(&mut self, path: &[u8], data: &[u8]) -> Result<(), TrashError>;
    fn rename(&mut self, from: &[u8], to: &[u8]) -> Result<(), TrashError>;
    fn remove(&mut self, path: &[u8]) -> Result<(), TrashError>;
    fn sync(&mut self) -> Result<(), TrashError>;
}

pub fn join_path(dir: &[u8], name: &[u8]) -> Vec<u8> {
    let mut out = dir.to_vec();
    if out.last() != Some(&b'/') {
        out.push(b'/');
    }
    out.extend_from_slice(name);
    out
}

pub fn trash_root(disk_root: &[u8]) -> Vec<u8> {
    join_path(disk_root, TRASH_DIR)
}

pub fn trash_files_dir(disk_root: &[u8]) -> Vec<u8> {
    join_path(&trash_root(disk_root), TRASH_FILES_SUBDIR)
}

pub fn trash_info_dir(disk_root: &[u8]) -> Vec<u8> {
    join_path(&trash_root(disk_root), TRASH_INFO_SUBDIR)
}

pub fn legacy_info_dir(disk_root: &[u8]) -> Vec<u8> {
    join_path(&trash_root(disk_root), LEGACY_INFO_SUBDIR)
}

pub fn valid_canonical_path(path: &[u8]) -> bool {
    if path.len() <= 1 || path.first() != Some(&b'/') {
        return false;
    }
    if path.iter().any(|&b| b == 0 || b == b'\n' || b == b'\r') {
        return false;
    }
    !path[1..]
        .split(|&b| b == b'/')
        .any(|seg| seg.is_empty() || seg == b"." || seg == b"..")
}

/// Encodes Freedesktop-compatible `.trashinfo` metadata with original path, deletion timestamp,
/// size, and directory flag.
pub fn encode_trashinfo(info: &TrashInfo) -> Result<Vec<u8>, TrashError> {
    if !valid_canonical_path(&info.original_path) {
        return Err(TrashError::InvalidPath);
    }
    let path_str = core::str::from_utf8(&info.original_path).map_err(|_| TrashError::InvalidPath)?;
    let s = format!(
        "[Trash Info]\nPath={}\nDeletionDate={}\nSize={}\nIsDir={}\n",
        path_str,
        info.deletion_timestamp,
        info.size,
        if info.is_dir { 1 } else { 0 }
    );
    Ok(s.into_bytes())
}

/// Parses `.trashinfo` metadata, or falls back to legacy raw-path bytes when `allow_legacy` is true.
pub fn parse_trashinfo(raw: &[u8], allow_legacy: bool) -> Option<TrashInfo> {
    if let Ok(text) = core::str::from_utf8(raw) {
        if text.starts_with("[Trash Info]") {
            let mut path: Option<Vec<u8>> = None;
            let mut ts = 0u64;
            let mut size = 0u64;
            let mut is_dir = false;
            for line in text.lines().skip(1) {
                let line = line.trim_end_matches('\r');
                if let Some(p) = line.strip_prefix("Path=") {
                    let b = p.as_bytes();
                    if !valid_canonical_path(b) {
                        return None;
                    }
                    path = Some(b.to_vec());
                } else if let Some(d) = line.strip_prefix("DeletionDate=") {
                    ts = d.trim().parse::<u64>().unwrap_or(0);
                } else if let Some(sz) = line.strip_prefix("Size=") {
                    size = sz.trim().parse::<u64>().unwrap_or(0);
                } else if let Some(d) = line.strip_prefix("IsDir=") {
                    is_dir = d.trim() == "1";
                }
            }
            return path.map(|original_path| TrashInfo {
                original_path,
                deletion_timestamp: ts,
                size,
                is_dir,
            });
        }
    }
    if allow_legacy && valid_canonical_path(raw) {
        return Some(TrashInfo {
            original_path: raw.to_vec(),
            deletion_timestamp: 0,
            size: 0,
            is_dir: false,
        });
    }
    None
}

/// Allocates a conflict-free entry ID inside `.Trash/files` and `.Trash/info`.
pub fn allocate_trash_id<F>(base_name: &[u8], mut collision: F) -> Result<Vec<u8>, TrashError>
where
    F: FnMut(&[u8]) -> bool,
{
    if base_name.is_empty()
        || base_name == b"."
        || base_name == b".."
        || base_name.iter().any(|&b| b == b'/' || b == 0)
    {
        return Err(TrashError::InvalidPath);
    }
    if !collision(base_name) {
        return Ok(base_name.to_vec());
    }
    for n in 2u32..=10_000 {
        let mut candidate = base_name.to_vec();
        candidate.extend_from_slice(format!(".{}", n).as_bytes());
        if !collision(&candidate) {
            return Ok(candidate);
        }
    }
    Err(TrashError::NoSpace)
}

/// Picks a conflict-free restore destination when `original_path` already exists.
/// Preserves extension (e.g. `report.pdf` -> `report (restored).pdf`, `report (restored 2).pdf`).
pub fn conflict_free_restore_path<F>(original_path: &[u8], mut exists: F) -> Result<(Vec<u8>, bool), TrashError>
where
    F: FnMut(&[u8]) -> bool,
{
    if !valid_canonical_path(original_path) {
        return Err(TrashError::InvalidPath);
    }
    if !exists(original_path) {
        return Ok((original_path.to_vec(), false));
    }
    let dir = crate::parent(original_path);
    let base = crate::base_name(original_path);
    let (stem, ext) = match base.iter().rposition(|&b| b == b'.') {
        Some(dot) if dot > 0 => (&base[..dot], &base[dot..]),
        _ => (base, &b""[..]),
    };
    for n in 1u32..=10_000 {
        let mut name = stem.to_vec();
        if n == 1 {
            name.extend_from_slice(b" (restored)");
        } else {
            name.extend_from_slice(format!(" (restored {})", n).as_bytes());
        }
        name.extend_from_slice(ext);
        let candidate = if dir.is_empty() {
            let mut p = alloc::vec![b'/'];
            p.extend_from_slice(&name);
            p
        } else {
            join_path(dir, &name)
        };
        if !exists(&candidate) {
            return Ok((candidate, true));
        }
    }
    Err(TrashError::AlreadyExists)
}

fn info_filename(id: &[u8]) -> Vec<u8> {
    let mut name = id.to_vec();
    name.extend_from_slice(TRASH_INFO_EXT);
    name
}

fn tmp_info_filename(id: &[u8]) -> Vec<u8> {
    let mut name = b".tmp.".to_vec();
    name.extend_from_slice(id);
    name.extend_from_slice(TRASH_INFO_EXT);
    name
}

fn ensure_trash_layout<F: TrashFs>(fs: &mut F, disk_root: &[u8]) -> Result<(), TrashError> {
    let root = trash_root(disk_root);
    let files = trash_files_dir(disk_root);
    let info = trash_info_dir(disk_root);
    for dir in [root, files, info] {
        if !fs.exists(&dir) {
            fs.mkdir(&dir)?;
        }
    }
    Ok(())
}

/// Atomically moves `path` into `<disk_root>/.Trash/files/<id>` and commits metadata at
/// `<disk_root>/.Trash/info/<id>.trashinfo`. Rolls back on any intermediate failure so
/// neither orphaned metadata nor orphaned payloads remain.
pub fn move_to_trash<F: TrashFs>(
    fs: &mut F,
    disk_root: &[u8],
    path: &[u8],
    timestamp_secs: u64,
) -> Result<TrashedEntry, TrashError> {
    if !valid_canonical_path(path) {
        return Err(TrashError::InvalidPath);
    }
    let root_trash = trash_root(disk_root);
    if crate::is_within(path, &root_trash) {
        return Err(TrashError::InvalidPath);
    }
    let (size, is_dir) = fs.stat_size_dir(path)?;
    ensure_trash_layout(fs, disk_root)?;

    let files_dir = trash_files_dir(disk_root);
    let info_dir = trash_info_dir(disk_root);
    let base = crate::base_name(path);
    let id = allocate_trash_id(base, |cand| {
        let f = join_path(&files_dir, cand);
        let i = join_path(&info_dir, &info_filename(cand));
        let t = join_path(&info_dir, &tmp_info_filename(cand));
        fs.exists(&f) || fs.exists(&i) || fs.exists(&t)
    })?;

    let info = TrashInfo {
        original_path: path.to_vec(),
        deletion_timestamp: timestamp_secs,
        size,
        is_dir,
    };
    let encoded = encode_trashinfo(&info)?;
    let tmp_info_path = join_path(&info_dir, &tmp_info_filename(&id));
    let info_path = join_path(&info_dir, &info_filename(&id));
    let file_path = join_path(&files_dir, &id);

    // Phase 1: stage metadata
    fs.write_all(&tmp_info_path, &encoded)?;
    let _ = fs.sync();

    // Phase 2: move payload into `.Trash/files/<id>`
    if let Err(e) = fs.rename(path, &file_path) {
        let _ = fs.remove(&tmp_info_path);
        return Err(e);
    }

    // Phase 3: atomically promote `.tmp.<id>.trashinfo` -> `<id>.trashinfo`
    if let Err(e) = fs.rename(&tmp_info_path, &info_path) {
        // Roll back payload move so source file is untouched.
        let _ = fs.rename(&file_path, path);
        let _ = fs.remove(&tmp_info_path);
        return Err(e);
    }

    let _ = fs.sync();
    Ok(TrashedEntry {
        id,
        file_path,
        info_path,
        info,
    })
}

/// Lists all trashed items under `<disk_root>/.Trash/files`, plus any legacy items
/// directly inside `<disk_root>/.Trash` (excluding `files`, `info`, `.info`).
pub fn list_trash<F: TrashFs>(fs: &mut F, disk_root: &[u8]) -> Vec<TrashListItem> {
    let mut items = Vec::new();
    let files_dir = trash_files_dir(disk_root);
    let info_dir = trash_info_dir(disk_root);
    if let Ok(entries) = fs.list(&files_dir) {
        for e in entries {
            let file_path = join_path(&files_dir, &e.name);
            let info_path = join_path(&info_dir, &info_filename(&e.name));
            let info = fs
                .read_all(&info_path, 4096)
                .ok()
                .and_then(|raw| parse_trashinfo(&raw, false));
            items.push(TrashListItem {
                id: e.name,
                file_path,
                size: e.size,
                is_dir: e.dir,
                info,
                legacy: false,
            });
        }
    }
    // Rule 1 upgrade compatibility: include legacy `.Trash/<item>` + `.Trash/.info/<item>` items.
    let root = trash_root(disk_root);
    let legacy_info = legacy_info_dir(disk_root);
    if let Ok(entries) = fs.list(&root) {
        for e in entries {
            if e.name == TRASH_FILES_SUBDIR
                || e.name == TRASH_INFO_SUBDIR
                || e.name == LEGACY_INFO_SUBDIR
            {
                continue;
            }
            let file_path = join_path(&root, &e.name);
            let note_path = join_path(&legacy_info, &e.name);
            let info = fs
                .read_all(&note_path, 4096)
                .ok()
                .and_then(|raw| parse_trashinfo(&raw, true));
            items.push(TrashListItem {
                id: e.name,
                file_path,
                size: e.size,
                is_dir: e.dir,
                info,
                legacy: true,
            });
        }
    }
    items
}

fn ensure_parent_dirs<F: TrashFs>(fs: &mut F, target: &[u8]) -> Result<(), TrashError> {
    let parent = crate::parent(target);
    if parent.is_empty() || parent == b"/" {
        return Ok(());
    }
    let mut cur = Vec::new();
    for seg in parent[1..].split(|&b| b == b'/').filter(|s| !s.is_empty()) {
        cur.push(b'/');
        cur.extend_from_slice(seg);
        if !fs.exists(&cur) {
            fs.mkdir(&cur)?;
        }
    }
    Ok(())
}

/// Restores a trashed entry to its original path, resolving destination collisions with
/// `(restored)` suffixes and removing the metadata note atomically after the rename.
pub fn restore_from_trash<F: TrashFs>(
    fs: &mut F,
    disk_root: &[u8],
    id: &[u8],
    legacy: bool,
) -> Result<RestoredEntry, TrashError> {
    let (file_path, info_path) = if legacy {
        (
            join_path(&trash_root(disk_root), id),
            join_path(&legacy_info_dir(disk_root), id),
        )
    } else {
        (
            join_path(&trash_files_dir(disk_root), id),
            join_path(&trash_info_dir(disk_root), &info_filename(id)),
        )
    };
    if !fs.exists(&file_path) {
        return Err(TrashError::NotFound);
    }
    let raw = fs.read_all(&info_path, 4096)?;
    let info = parse_trashinfo(&raw, legacy).ok_or(TrashError::InvalidMetadata)?;
    ensure_parent_dirs(fs, &info.original_path)?;
    let (dest, conflict_renamed) =
        conflict_free_restore_path(&info.original_path, |cand| fs.exists(cand))?;
    fs.rename(&file_path, &dest)?;
    let _ = fs.remove(&info_path);
    let _ = fs.sync();
    Ok(RestoredEntry {
        from_trash: file_path,
        restored_to: dest,
        conflict_renamed,
    })
}

fn remove_tree<F: TrashFs>(fs: &mut F, path: &[u8], is_dir: bool, size: u64) -> Result<(usize, u64), TrashError> {
    if !is_dir {
        fs.remove(path)?;
        return Ok((1, size));
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    let children = fs.list(path).unwrap_or_default();
    for c in children {
        let cp = join_path(path, &c.name);
        let (cf, cb) = remove_tree(fs, &cp, c.dir, c.size)?;
        files += cf;
        bytes = bytes.saturating_add(cb);
    }
    fs.remove(path)?;
    Ok((files, bytes))
}

/// Empties `<disk_root>/.Trash` (both `{files,info}` and any legacy entries) and returns
/// the number of top-level items removed, files deleted, and payload bytes reclaimed.
pub fn empty_trash<F: TrashFs>(fs: &mut F, disk_root: &[u8]) -> Result<EmptyReceipt, TrashError> {
    let mut receipt = EmptyReceipt::default();
    let files_dir = trash_files_dir(disk_root);
    let info_dir = trash_info_dir(disk_root);
    let legacy_info = legacy_info_dir(disk_root);
    let root = trash_root(disk_root);

    if let Ok(entries) = fs.list(&files_dir) {
        for e in entries {
            let fp = join_path(&files_dir, &e.name);
            let (f_count, b_count) = remove_tree(fs, &fp, e.dir, e.size)?;
            receipt.items_removed += 1;
            receipt.files_removed += f_count;
            receipt.bytes_reclaimed = receipt.bytes_reclaimed.saturating_add(b_count);
            let ip = join_path(&info_dir, &info_filename(&e.name));
            if fs.exists(&ip) {
                let _ = fs.remove(&ip);
            }
        }
    }
    if let Ok(notes) = fs.list(&info_dir) {
        for n in notes {
            let ip = join_path(&info_dir, &n.name);
            let _ = fs.remove(&ip);
        }
    }
    if let Ok(entries) = fs.list(&root) {
        for e in entries {
            if e.name == TRASH_FILES_SUBDIR
                || e.name == TRASH_INFO_SUBDIR
                || e.name == LEGACY_INFO_SUBDIR
            {
                continue;
            }
            let fp = join_path(&root, &e.name);
            let (f_count, b_count) = remove_tree(fs, &fp, e.dir, e.size)?;
            receipt.items_removed += 1;
            receipt.files_removed += f_count;
            receipt.bytes_reclaimed = receipt.bytes_reclaimed.saturating_add(b_count);
            let np = join_path(&legacy_info, &e.name);
            if fs.exists(&np) {
                let _ = fs.remove(&np);
            }
        }
    }
    if let Ok(notes) = fs.list(&legacy_info) {
        for n in notes {
            let np = join_path(&legacy_info, &n.name);
            let _ = fs.remove(&np);
        }
    }
    let _ = fs.sync();
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::{BTreeMap, BTreeSet};

    struct MemFs {
        dirs: BTreeSet<Vec<u8>>,
        files: BTreeMap<Vec<u8>, Vec<u8>>,
        fail_rename_to: Option<Vec<u8>>,
        capacity: u64,
    }

    impl MemFs {
        fn new(capacity: u64) -> Self {
            let mut dirs = BTreeSet::new();
            dirs.insert(b"/".to_vec());
            Self {
                dirs,
                files: BTreeMap::new(),
                fail_rename_to: None,
                capacity,
            }
        }
        fn used_bytes(&self) -> u64 {
            self.files.values().map(|v| v.len() as u64).sum()
        }
        fn free_bytes(&self) -> u64 {
            self.capacity.saturating_sub(self.used_bytes())
        }
    }

    impl TrashFs for MemFs {
        fn exists(&mut self, path: &[u8]) -> bool {
            self.dirs.contains(path) || self.files.contains_key(path)
        }
        fn stat_size_dir(&mut self, path: &[u8]) -> Result<(u64, bool), TrashError> {
            if self.dirs.contains(path) {
                Ok((0, true))
            } else if let Some(f) = self.files.get(path) {
                Ok((f.len() as u64, false))
            } else {
                Err(TrashError::NotFound)
            }
        }
        fn list(&mut self, dir: &[u8]) -> Result<Vec<FsEntry>, TrashError> {
            if !self.dirs.contains(dir) {
                return Err(TrashError::NotFound);
            }
            let prefix = if dir == b"/" {
                b"/".to_vec()
            } else {
                let mut p = dir.to_vec();
                p.push(b'/');
                p
            };
            let mut out = Vec::new();
            for d in &self.dirs {
                if let Some(rest) = d.strip_prefix(prefix.as_slice()) {
                    if !rest.is_empty() && !rest.contains(&b'/') {
                        out.push(FsEntry {
                            name: rest.to_vec(),
                            dir: true,
                            size: 0,
                        });
                    }
                }
            }
            for (f, data) in &self.files {
                if let Some(rest) = f.strip_prefix(prefix.as_slice()) {
                    if !rest.is_empty() && !rest.contains(&b'/') {
                        out.push(FsEntry {
                            name: rest.to_vec(),
                            dir: false,
                            size: data.len() as u64,
                        });
                    }
                }
            }
            Ok(out)
        }
        fn mkdir(&mut self, dir: &[u8]) -> Result<(), TrashError> {
            self.dirs.insert(dir.to_vec());
            Ok(())
        }
        fn read_all(&mut self, path: &[u8], max_bytes: usize) -> Result<Vec<u8>, TrashError> {
            let data = self.files.get(path).ok_or(TrashError::NotFound)?;
            Ok(data[..data.len().min(max_bytes)].to_vec())
        }
        fn write_all(&mut self, path: &[u8], data: &[u8]) -> Result<(), TrashError> {
            self.files.insert(path.to_vec(), data.to_vec());
            Ok(())
        }
        fn rename(&mut self, from: &[u8], to: &[u8]) -> Result<(), TrashError> {
            if self.fail_rename_to.as_deref() == Some(to) {
                return Err(TrashError::Io);
            }
            if let Some(data) = self.files.remove(from) {
                self.files.insert(to.to_vec(), data);
                return Ok(());
            }
            if self.dirs.contains(from) {
                let mut moved_dirs = Vec::new();
                for d in &self.dirs {
                    if crate::is_within(d, from) {
                        moved_dirs.push(d.clone());
                    }
                }
                for d in &moved_dirs {
                    self.dirs.remove(d);
                    self.dirs.insert(crate::rebase(d, from, to));
                }
                let mut moved_files = Vec::new();
                for f in self.files.keys() {
                    if crate::is_within(f, from) {
                        moved_files.push(f.clone());
                    }
                }
                for f in moved_files {
                    if let Some(data) = self.files.remove(&f) {
                        self.files.insert(crate::rebase(&f, from, to), data);
                    }
                }
                return Ok(());
            }
            Err(TrashError::NotFound)
        }
        fn remove(&mut self, path: &[u8]) -> Result<(), TrashError> {
            if self.files.remove(path).is_some() {
                return Ok(());
            }
            if self.dirs.remove(path) {
                return Ok(());
            }
            Err(TrashError::NotFound)
        }
        fn sync(&mut self) -> Result<(), TrashError> {
            Ok(())
        }
    }

    #[test]
    fn trashinfo_round_trip_and_rejects_traversal() {
        let info = TrashInfo {
            original_path: b"/home/docs/report.pdf".to_vec(),
            deletion_timestamp: 1_735_000_123,
            size: 4096,
            is_dir: false,
        };
        let encoded = encode_trashinfo(&info).unwrap();
        assert_eq!(parse_trashinfo(&encoded, false), Some(info));
        assert!(parse_trashinfo(b"[Trash Info]\nPath=/home/../etc\n", false).is_none());
        assert!(parse_trashinfo(b"/", true).is_none());
    }

    #[test]
    fn transactional_trash_conflict_free_restore_and_empty_reclaim() {
        let mut fs = MemFs::new(100_000);
        fs.mkdir(b"/home").unwrap();
        fs.write_all(b"/home/notes.txt", &alloc::vec![0xAB; 4096]).unwrap();
        let initial_free = fs.free_bytes();

        // Trash first version.
        let t1 = move_to_trash(&mut fs, b"/", b"/home/notes.txt", 1_700_000_001).unwrap();
        assert!(!fs.exists(b"/home/notes.txt"));
        assert!(fs.exists(&t1.file_path));
        assert!(fs.exists(&t1.info_path));

        // Create a conflicting file with the same name and trash it too -> unique ID `notes.txt.2`.
        fs.write_all(b"/home/notes.txt", b"newer").unwrap();
        let t2 = move_to_trash(&mut fs, b"/", b"/home/notes.txt", 1_700_000_002).unwrap();
        assert_eq!(t2.id, b"notes.txt.2");

        // Recreate `/home/notes.txt` before restoring `t1` -> conflict-free restore picks `notes (restored).txt`.
        fs.write_all(b"/home/notes.txt", b"live").unwrap();
        let restored = restore_from_trash(&mut fs, b"/", &t1.id, false).unwrap();
        assert!(restored.conflict_renamed);
        assert_eq!(restored.restored_to, b"/home/notes (restored).txt");
        assert!(!fs.exists(&t1.info_path));
        assert_eq!(fs.read_all(b"/home/notes (restored).txt", 8192).unwrap().len(), 4096);

        // Remove restored copy and empty trash to reclaim remaining bytes.
        fs.remove(b"/home/notes (restored).txt").unwrap();
        fs.remove(b"/home/notes.txt").unwrap();
        let receipt = empty_trash(&mut fs, b"/").unwrap();
        assert_eq!(receipt.items_removed, 1);
        assert_eq!(receipt.bytes_reclaimed, 5);
        assert_eq!(fs.free_bytes(), fs.capacity);
        assert!(initial_free < fs.capacity);
    }

    #[test]
    fn transactional_rollback_on_metadata_commit_failure() {
        let mut fs = MemFs::new(10_000);
        fs.mkdir(b"/docs").unwrap();
        fs.write_all(b"/docs/secret.txt", b"important").unwrap();
        fs.fail_rename_to = Some(b"/.Trash/info/secret.txt.trashinfo".to_vec());

        let err = move_to_trash(&mut fs, b"/", b"/docs/secret.txt", 100).unwrap_err();
        assert_eq!(err, TrashError::Io);
        // Source file must still be intact; no orphan `.trashinfo` or `.tmp.` left behind.
        assert_eq!(fs.read_all(b"/docs/secret.txt", 64).unwrap(), b"important");
        assert!(!fs.exists(b"/.Trash/files/secret.txt"));
        assert!(!fs.exists(b"/.Trash/info/.tmp.secret.txt.trashinfo"));
    }

    #[test]
    fn upgraded_machine_legacy_trash_fixture_restores_without_data_loss() {
        let mut fs = MemFs::new(50_000);
        fs.mkdir(b"/store").unwrap();
        fs.mkdir(b"/.Trash").unwrap();
        fs.mkdir(b"/.Trash/.info").unwrap();
        fs.write_all(b"/.Trash/old.txt", b"legacy payload").unwrap();
        fs.write_all(b"/.Trash/.info/old.txt", b"/store/old.txt").unwrap();

        let list = list_trash(&mut fs, b"/");
        assert_eq!(list.len(), 1);
        assert!(list[0].legacy);
        assert_eq!(list[0].info.as_ref().unwrap().original_path, b"/store/old.txt");

        let restored = restore_from_trash(&mut fs, b"/", b"old.txt", true).unwrap();
        assert_eq!(restored.restored_to, b"/store/old.txt");
        assert_eq!(fs.read_all(b"/store/old.txt", 64).unwrap(), b"legacy payload");
    }
}
