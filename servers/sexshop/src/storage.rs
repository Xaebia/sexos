// SPDX-License-Identifier: GPL-3.0-only
//! In-memory atomic `/store` backend implementing `sex_pkg::journal::StoreBackend`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_pkg::journal::{BackendError, StoreBackend};

/// Atomic in-memory `/store` holding CAS blobs, executables, package data, registry
/// records, epoch floors, trust keys, and BLAKE3-checksummed WAL journals.
#[derive(Clone, Debug, Default)]
pub struct MemoryStore {
    files: BTreeMap<String, Vec<u8>>,
    fail_write_prefix: Option<String>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Causes subsequent writes matching `prefix` to fail with `BackendError::Io`
    /// so rollback behavior can be exercised deterministically.
    pub fn inject_write_failure(&mut self, prefix: impl Into<String>) {
        self.fail_write_prefix = Some(prefix.into());
    }

    pub fn clear_write_failure(&mut self) {
        self.fail_write_prefix = None;
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.files.values().map(|v| v.len() as u64).sum()
    }
}

impl StoreBackend for MemoryStore {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        if let Some(ref prefix) = self.fail_write_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("write rejected on '{path}'")));
            }
        }
        self.files.insert(path.to_string(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        self.files.remove(path);
        Ok(())
    }

    fn exists(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        Ok(self
            .files
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }
}
