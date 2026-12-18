// SPDX-License-Identifier: GPL-3.0-only
//! Real filesystem-backed atomic [`StoreBackend`] for `tools/sexpkg`.
//!
//! Security properties:
//! - Every path component strictly inside `root` is checked with `symlink_metadata`;
//!   symlinks anywhere inside the store (files or intermediate directories) are refused.
//! - Atomic writes open a unique sibling temp file with `create_new(true)` (never
//!   following pre-planted symlinks or racing collisions), call `sync_all()`, atomically
//!   `rename()` into place, and `sync_all()` the parent directory.
//! - Files under `bin/` receive `0755` executable mode on Unix.
//! - Removing a file prunes empty parent directories up to the store root.

use sex_pkg::journal::{BackendError, StoreBackend};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct FsStoreBackend {
    root: PathBuf,
    seq: u64,
}

impl FsStoreBackend {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, BackendError> {
        let root = root.into();
        if let Ok(meta) = fs::symlink_metadata(&root) {
            if meta.file_type().is_symlink() {
                return Err(BackendError::Io("store root must not be a symlink".into()));
            }
        }
        fs::create_dir_all(&root).map_err(|e| BackendError::Io(e.to_string()))?;
        Ok(Self { root, seq: 0 })
    }

    fn reject_if_symlink(path: &Path) -> Result<(), BackendError> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => Err(BackendError::Io(format!(
                "symlink refused inside store: {}",
                path.display()
            ))),
            Ok(_) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(BackendError::Io(e.to_string())),
        }
    }

    /// Validates `rel` as a safe relative path and rejects symlinks at every existing
    /// component strictly inside `self.root`.
    fn resolve_no_symlink(&self, rel: &str, allow_empty: bool) -> Result<PathBuf, BackendError> {
        if (rel.is_empty() && !allow_empty) || rel.starts_with('/') || rel.contains('\\') {
            return Err(BackendError::Io(format!("invalid store path: {rel}")));
        }
        let mut out = self.root.clone();
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(part) => {
                    out.push(part);
                    Self::reject_if_symlink(&out)?;
                }
                _ => return Err(BackendError::Io(format!("unsafe store path: {rel}"))),
            }
        }
        Ok(out)
    }

    fn ensure_dirs_no_symlink(&self, parent: &Path) -> Result<(), BackendError> {
        let rel = parent
            .strip_prefix(&self.root)
            .map_err(|e| BackendError::Io(e.to_string()))?;
        let mut cur = self.root.clone();
        for comp in rel.components() {
            match comp {
                Component::Normal(part) => {
                    cur.push(part);
                    Self::reject_if_symlink(&cur)?;
                    if !cur.exists() {
                        fs::create_dir(&cur).map_err(|e| BackendError::Io(e.to_string()))?;
                    } else if !cur.is_dir() {
                        return Err(BackendError::Io(format!("not a directory: {}", cur.display())));
                    }
                }
                _ => return Err(BackendError::Io("unsafe directory component".into())),
            }
        }
        Ok(())
    }

    fn sync_parent_dir(parent: &Path) {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }

    fn collect_files(
        dir: &Path,
        root: &Path,
        prefix: &str,
        out: &mut Vec<String>,
    ) -> Result<(), BackendError> {
        match fs::symlink_metadata(dir) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(BackendError::Io(format!(
                    "symlink refused inside store: {}",
                    dir.display()
                )));
            }
            Ok(meta) if !meta.is_dir() => return Ok(()),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(BackendError::Io(e.to_string())),
        }
        for entry in fs::read_dir(dir).map_err(|e| BackendError::Io(e.to_string()))? {
            let entry = entry.map_err(|e| BackendError::Io(e.to_string()))?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).map_err(|e| BackendError::Io(e.to_string()))?;
            if meta.file_type().is_symlink() {
                return Err(BackendError::Io(format!(
                    "symlink refused inside store: {}",
                    path.display()
                )));
            }
            if meta.is_dir() {
                Self::collect_files(&path, root, prefix, out)?;
            } else if meta.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|e| BackendError::Io(e.to_string()))?
                    .to_string_lossy()
                    .replace('\\', "/");
                if rel.starts_with(prefix) && !rel.contains(".sexpkg-tmp-") {
                    out.push(rel);
                }
            }
        }
        Ok(())
    }

    fn prune_empty_parents(&self, mut dir: Option<&Path>) {
        while let Some(d) = dir {
            if d == self.root || !d.starts_with(&self.root) {
                break;
            }
            if fs::read_dir(d).map(|mut it| it.next().is_none()).unwrap_or(false) {
                if fs::remove_dir(d).is_err() {
                    break;
                }
                dir = d.parent();
            } else {
                break;
            }
        }
    }
}

impl StoreBackend for FsStoreBackend {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        let full = self.resolve_no_symlink(path, false)?;
        match fs::read(&full) {
            Ok(bytes) => Ok(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(BackendError::NotFound),
            Err(e) => Err(BackendError::Io(e.to_string())),
        }
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        let full = self.resolve_no_symlink(path, false)?;
        let parent = full
            .parent()
            .ok_or_else(|| BackendError::Io(format!("no parent for {path}")))?;
        self.ensure_dirs_no_symlink(parent)?;
        Self::reject_if_symlink(&full)?;

        let file_name = full
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| BackendError::Io(format!("bad filename for {path}")))?;

        let mut tmp_path: Option<PathBuf> = None;
        let mut tmp_file = None;
        for _ in 0..16 {
            self.seq = self.seq.wrapping_add(1);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let cand = parent.join(format!(
                ".{file_name}.sexpkg-tmp-{}-{}-{nanos}",
                std::process::id(),
                self.seq
            ));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(f) => {
                    tmp_path = Some(cand);
                    tmp_file = Some(f);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(BackendError::Io(e.to_string())),
            }
        }
        let (tmp, mut f) = match (tmp_path, tmp_file) {
            (Some(p), Some(f)) => (p, f),
            _ => return Err(BackendError::Io("failed to allocate unique temp file".into())),
        };

        let write_res = (|| -> Result<(), BackendError> {
            f.write_all(data).map_err(|e| BackendError::Io(e.to_string()))?;
            #[cfg(unix)]
            if path.starts_with("bin/") {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = f
                    .metadata()
                    .map_err(|e| BackendError::Io(e.to_string()))?
                    .permissions();
                perms.set_mode(0o755);
                f.set_permissions(perms)
                    .map_err(|e| BackendError::Io(e.to_string()))?;
            }
            f.sync_all().map_err(|e| BackendError::Io(e.to_string()))?;
            drop(f);
            Self::reject_if_symlink(&full)?;
            fs::rename(&tmp, &full).map_err(|e| BackendError::Io(e.to_string()))?;
            Self::sync_parent_dir(parent);
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        let full = self.resolve_no_symlink(path, false)?;
        match fs::remove_file(&full) {
            Ok(()) => {
                let parent = full.parent();
                if let Some(p) = parent {
                    Self::sync_parent_dir(p);
                }
                self.prune_empty_parents(parent);
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(BackendError::Io(e.to_string())),
        }
    }

    fn exists(&self, path: &str) -> bool {
        self.resolve_no_symlink(path, false)
            .ok()
            .and_then(|p| fs::symlink_metadata(p).ok())
            .is_some_and(|m| m.is_file())
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        let trimmed = prefix.trim_end_matches('/');
        let start = self.resolve_no_symlink(trimmed, true)?;
        let mut out = Vec::new();
        Self::collect_files(&start, &self.root, prefix, &mut out)?;
        out.sort();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_pkg::blake3_cas::blake3;
    use sex_pkg::journal::{JournalRecord, StoreEngine, TxKind, TxState};

    fn tmp(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("sexpkg-fs-{tag}-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn fs_store_rejects_traversal_and_recovers_stale_wal() {
        let dir = tmp("wal");
        let mut backend = FsStoreBackend::open(&dir).unwrap();
        assert!(backend.write_atomic("../escape", b"nope").is_err());
        assert!(backend.write_atomic("/abs", b"nope").is_err());
        assert!(backend.read("a/../b").is_err());
        assert!(backend.list_prefix("../outside").is_err());

        let orphan = b"stray-staged-blob";
        let d = blake3(orphan);
        backend.write_atomic("bin/ghost", b"half-extracted").unwrap();
        backend.write_atomic(&format!("cas/{}", d.to_hex()), orphan).unwrap();
        let wal = JournalRecord {
            tx_id: 7,
            kind: TxKind::Install,
            state: TxState::Prepared,
            program: "ghost".into(),
            name: "ghost".into(),
            touched_paths: vec!["bin/ghost".into()],
            backup_files: vec![],
            added_blobs: vec![d],
        };
        backend.write_atomic("journal/7.wal", &wal.encode()).unwrap();

        let mut engine = StoreEngine::new(backend);
        let report = engine.recover_pending().unwrap();
        assert_eq!(report.recovered, 1);
        assert!(report.corrupt.is_empty());
        assert!(report.failed_rollbacks.is_empty());
        assert!(!engine.backend().exists("bin/ghost"));
        assert_eq!(engine.cas_usage(), (0, 0, 0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn fs_store_refuses_symlinks_inside_store() {
        use std::os::unix::fs::symlink;
        let root = tmp("sym");
        let outside = tmp("outside");
        fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.txt");
        fs::write(&secret, b"do-not-read").unwrap();

        let mut backend = FsStoreBackend::open(&root).unwrap();
        fs::create_dir_all(root.join("data")).unwrap();
        symlink(&secret, root.join("data/link.txt")).unwrap();
        symlink(&outside, root.join("data/escdir")).unwrap();

        assert!(backend.read("data/link.txt").is_err());
        assert!(backend.write_atomic("data/link.txt", b"overwrite").is_err());
        assert!(backend.remove("data/link.txt").is_err());
        assert!(!backend.exists("data/link.txt"));
        assert!(backend.write_atomic("data/escdir/pwn", b"x").is_err());
        assert!(backend.list_prefix("data/").is_err());
        assert_eq!(fs::read(&secret).unwrap(), b"do-not-read");

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }
}
