// SPDX-License-Identifier: GPL-3.0-only
//! Repository [`Backend`] over any [`loom_remote::Place`] (SFTP or WebDAV on a Zima box).
//!
//! # Supported Protocols & Transport Verification
//! - **`davs://` (WebDAV over HTTPS, port 443) and `dav://` (WebDAV over HTTP, port 80)** via
//!   `loom_remote::webdav::WebDav`: on SexOS (`apps/aftercare/src/store.rs`), TLS connections use
//!   `sex_app::net::Duplex::start(..., tls = true, ...)`, which enforces X.509 chain + hostname
//!   verification (`w::TLS_STAGE` / `w::TLS_FAILED_CERTIFICATE => Err(Error::Certificate)`) in the
//!   network service (`crates/sex-tls/src/verifier.rs`). Server certificate verification is always
//!   active when TLS is used and has no insecure bypass or skip-verify knob.
//! - **`sftp://` (SFTP v3 over SSHv2, port 22)** via `loom_remote::sftp::Sftp`: encrypted SSHv2
//!   transport (`sex_ssh::Client` / `SshChannel`) seeded from hardware RNG (`rdseed`/`rdrand` via
//!   inline `asm!`) with TOFU host-key fingerprint pinning (`known_hosts` algorithm + SHA-256
//!   fingerprint check).
//!
//! # Credential Custody
//! Destination URLs refuse embedded passwords (`RemoteDest::parse` rejects `user:pass@host`).
//! Repository encryption passphrases (`aftercare.repo.*`) and remote transport credentials
//! (`aftercare.remote.*`) are stored **only** in Leeloo Keychain (`sex_app::keychain::{put_own,
//! get_own}`, strictly scoped to `aftercare` on `localhost`) and wiped in memory immediately after
//! opening the session (`leeloo_keychain::wipe`).

use crate::backend::{Backend, FileKind};
use crate::Error;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use loom_remote::{Error as RemoteError, Kind, Place};

/// Adapts any [`loom_remote::Place`] (e.g. `Sftp` or `WebDav`) as an Aftercare [`Backend`].
pub struct PlaceBackend<P: Place> {
    place: P,
    made: BTreeSet<String>,
}

impl<P: Place> PlaceBackend<P> {
    pub fn new(place: P) -> Self {
        Self {
            place,
            made: BTreeSet::new(),
        }
    }

    pub fn into_inner(self) -> P {
        self.place
    }

    pub fn exists(&mut self) -> bool {
        self.place.stat("config").is_ok()
    }

    fn ensure_dirs(&mut self, rel_dir: &str) -> Result<(), Error> {
        let mut cur = String::new();
        for part in rel_dir.split('/').filter(|p| !p.is_empty()) {
            if !cur.is_empty() {
                cur.push('/');
            }
            cur.push_str(part);
            if self.made.contains(&cur) {
                continue;
            }
            match self.place.mkdir(&cur) {
                Ok(()) | Err(RemoteError::Exists) => {}
                Err(e) => {
                    // Some servers report PermissionDenied/Remote when dir already exists; stat confirms.
                    if self.place.stat(&cur).is_err_and(|_| true) {
                        return Err(map_err(e, &cur));
                    }
                }
            }
            self.made.insert(cur.clone());
        }
        Ok(())
    }

    fn read_exact(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(len.min(16 << 20) as usize);
        let mut pos = offset;
        let end = offset.saturating_add(len);
        while pos < end {
            let want = (end - pos).min(512 * 1024);
            let chunk = self.place.read(path, pos, want).map_err(|e| map_err(e, path))?;
            if chunk.is_empty() {
                return Err(Error::Corrupt(format!("{path}: unexpected EOF")));
            }
            pos += chunk.len() as u64;
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}

fn map_err(e: RemoteError, what: &str) -> Error {
    match e {
        RemoteError::NotFound => Error::NotFound(what.to_string()),
        _ => Error::Backend(format!("{what}: {e:?}")),
    }
}

impl<P: Place> Backend for PlaceBackend<P> {
    fn put(&mut self, kind: FileKind, name: &str, data: &[u8]) -> Result<(), Error> {
        let rel = kind.path(name);
        if let Some((dir, _)) = rel.rsplit_once('/') {
            self.ensure_dirs(dir)?;
        }
        let mut slice: &[u8] = data;
        self.place
            .write(&rel, &mut slice, Some(data.len() as u64))
            .map_err(|e| map_err(e, &rel))?;
        Ok(())
    }

    fn get(&mut self, kind: FileKind, name: &str) -> Result<Vec<u8>, Error> {
        let rel = kind.path(name);
        let entry = self.place.stat(&rel).map_err(|e| map_err(e, &rel))?;
        self.read_exact(&rel, 0, entry.size)
    }

    fn get_range(&mut self, kind: FileKind, name: &str, offset: u64, len: u32) -> Result<Vec<u8>, Error> {
        let rel = kind.path(name);
        self.read_exact(&rel, offset, len as u64)
    }

    fn size(&mut self, kind: FileKind, name: &str) -> Result<u64, Error> {
        let rel = kind.path(name);
        self.place
            .stat(&rel)
            .map(|e| e.size)
            .map_err(|e| map_err(e, &rel))
    }

    fn list(&mut self, kind: FileKind) -> Result<Vec<String>, Error> {
        match kind {
            FileKind::Config => match self.place.stat("config") {
                Ok(_) => Ok(alloc::vec!["config".to_string()]),
                Err(RemoteError::NotFound) => Ok(Vec::new()),
                Err(e) => Err(map_err(e, "config")),
            },
            FileKind::Pack => match self.place.list("data") {
                Ok(dirs) => {
                    let mut out = Vec::new();
                    for d in dirs.into_iter().filter(|e| e.kind == Kind::Dir) {
                        let sub = format!("data/{}", d.name);
                        let files = self.place.list(&sub).map_err(|e| map_err(e, &sub))?;
                        for f in files {
                            if f.kind == Kind::File && !f.name.ends_with(".tmp") && !f.name.contains(".tmp.") {
                                out.push(f.name);
                            }
                        }
                    }
                    Ok(out)
                }
                Err(RemoteError::NotFound) => Ok(Vec::new()),
                Err(e) => Err(map_err(e, "data")),
            },
            k => match self.place.list(k.dir()) {
                Ok(entries) => Ok(entries
                    .into_iter()
                    .filter(|e| e.kind == Kind::File && !e.name.ends_with(".tmp") && !e.name.contains(".tmp."))
                    .map(|e| e.name)
                    .collect()),
                Err(RemoteError::NotFound) => Ok(Vec::new()),
                Err(e) => Err(map_err(e, k.dir())),
            },
        }
    }

    fn delete(&mut self, kind: FileKind, name: &str) -> Result<(), Error> {
        let rel = kind.path(name);
        match self.place.delete(&rel) {
            Ok(()) | Err(RemoteError::NotFound) => Ok(()),
            Err(e) => Err(map_err(e, &rel)),
        }
    }
}
