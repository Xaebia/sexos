// SPDX-License-Identifier: GPL-3.0-only
//! Real filesystem-backed atomic [`StoreBackend`] for `tools/sexpkg`.
//!
//! Writes go to a sibling temporary file, flush to disk (`sync_all`), and atomically
//! `rename` into place. Removing a file also prunes empty parent directories up to the
//! store root so pruning an app leaves zero orphan files or empty package folders.

use sex_pkg::journal::{BackendError, StoreBackend};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

pub struct FsStoreBackend {
    root: PathBuf,
    seq: u64,
}

impl FsStoreBackend {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, BackendError> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(|e| BackendError::Io(e.to_string()))?;
        Ok(Self { root, seq: 0 })
    }

    fn resolve(&self, rel: &str) -> Result<PathBuf, BackendError> {
        if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
            return Err(BackendError::Io(format!("invalid store path: {rel}")));
        }
        let mut out = self.root.clone();
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(part) => out.push(part),
                _ => return Err(BackendError::Io(format!("unsafe store path: {rel}"))),
            }
        }
        Ok(out)
    }

    fn collect_files(dir: &Path, root: &Path, prefix: &str, out: &mut Vec<String>) -> Result<(), BackendError> {
        if !dir.exists() {
            return Ok(());
        }
        for entry in fs::read_dir(dir).map_err(|e| BackendError::Io(e.to_string()))? {
            let entry = entry.map_err(|e| BackendError::Io(e.to_string()))?;
            let path = entry.path();
            if path.is_dir() {
                Self::collect_files(&path, root, prefix, out)?;
            } else if path.is_file() {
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
        let full = self.resolve(path)?;
        match fs::read(&full) {
            Ok(bytes) => Ok(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(BackendError::NotFound),
            Err(e) => Err(BackendError::Io(e.to_string())),
        }
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        let full = self.resolve(path)?;
        let parent = full
            .parent()
            .ok_or_else(|| BackendError::Io(format!("no parent for {path}")))?;
        fs::create_dir_all(parent).map_err(|e| BackendError::Io(e.to_string()))?;
        self.seq = self.seq.wrapping_add(1);
        let file_name = full
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| BackendError::Io(format!("bad filename for {path}")))?;
        let tmp = parent.join(format!(".{file_name}.sexpkg-tmp-{}-{}", std::process::id(), self.seq));
        let write_res = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(data)?;
            #[cfg(unix)]
            if path.starts_with("bin/") {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = f.metadata()?.permissions();
                perms.set_mode(0o755);
                f.set_permissions(perms)?;
            }
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, &full)?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(BackendError::Io(e.to_string()));
        }
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        let full = self.resolve(path)?;
        match fs::remove_file(&full) {
            Ok(()) => {
                self.prune_empty_parents(full.parent());
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(BackendError::Io(e.to_string())),
        }
    }

    fn exists(&self, path: &str) -> bool {
        self.resolve(path).map(|p| p.is_file()).unwrap_or(false)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        let mut out = Vec::new();
        let top = prefix.split('/').next().unwrap_or("");
        let start = if top.is_empty() {
            self.root.clone()
        } else {
            self.root.join(top)
        };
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
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fs_store_rejects_traversal_and_recovers_stale_wal() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("sexpkg-fs-test-{}-{nanos}", std::process::id()));
        let mut backend = FsStoreBackend::open(&dir).unwrap();
        assert!(backend.write_atomic("../escape", b"nope").is_err());
        assert!(backend.write_atomic("/abs", b"nope").is_err());
        assert!(backend.read("a/../b").is_err());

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
        assert_eq!(engine.recover_pending().unwrap(), 1);
        assert!(!engine.backend().exists("bin/ghost"));
        assert_eq!(engine.cas_usage(), (0, 0, 0));
        let _ = fs::remove_dir_all(&dir);
    }
}
