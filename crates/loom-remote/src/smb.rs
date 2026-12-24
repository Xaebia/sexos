// SPDX-License-Identifier: GPL-3.0-only
//! SMB2/3 `Place` adapter over `sex-share` for Loom.

use alloc::vec::Vec;
use sex_share::smb::{SmbClient, SmbConfig};
use sex_share::{EntryKind, ShareEntry, ShareError, ShareStream};

use crate::{Abilities, Entry, Error, Kind, Place, Result, Source, Stream};

struct StreamBridge<S: Stream>(S);

impl<S: Stream> ShareStream for StreamBridge<S> {
    fn write_all(&mut self, bytes: &[u8]) -> sex_share::Result<()> {
        self.0.write_all(bytes).map_err(to_share_err)
    }

    fn read(&mut self, buf: &mut [u8]) -> sex_share::Result<usize> {
        self.0.read(buf).map_err(to_share_err)
    }
}

fn to_share_err(e: Error) -> ShareError {
    match e {
        Error::Transport(m) => ShareError::Transport(m),
        Error::Denied => ShareError::Denied,
        Error::NotFound => ShareError::NotFound,
        Error::BadPath => ShareError::InvalidPath,
        Error::Unsupported => ShareError::Unsupported,
        _ => ShareError::Protocol("stream error"),
    }
}

pub(crate) fn from_share_err(e: ShareError) -> Error {
    match e {
        ShareError::InvalidPath => Error::BadPath,
        ShareError::CredentialsRequired
        | ShareError::GuestRejected
        | ShareError::KeychainDenied
        | ShareError::AuthFailed
        | ShareError::Denied => Error::Denied,
        ShareError::NotFound => Error::NotFound,
        ShareError::Unsupported => Error::Unsupported,
        ShareError::Protocol(m) => Error::Protocol(m),
        ShareError::Transport(m) => Error::Transport(m),
    }
}

pub(crate) fn to_place_entry(e: ShareEntry) -> Entry {
    Entry {
        name: e.name,
        kind: match e.kind {
            EntryKind::Dir => Kind::Dir,
            EntryKind::File => Kind::File,
            EntryKind::Link => Kind::Link,
            EntryKind::Other => Kind::Other,
        },
        size: e.size,
        mtime: e.mtime_secs,
    }
}

pub struct SmbPlace<S: Stream> {
    client: SmbClient<StreamBridge<S>>,
}

impl<S: Stream> SmbPlace<S> {
    pub fn connect(stream: S, config: SmbConfig) -> Result<Self> {
        let client = SmbClient::connect(StreamBridge(stream), config).map_err(from_share_err)?;
        Ok(Self { client })
    }
}

impl<S: Stream> Place for SmbPlace<S> {
    fn abilities(&self) -> Abilities {
        Abilities { atomic_write: false, atomic_dir_rename: false }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<Entry>> {
        let entries = self.client.list(dir).map_err(from_share_err)?;
        Ok(entries.into_iter().map(to_place_entry).collect())
    }

    fn stat(&mut self, path: &str) -> Result<Entry> {
        self.client.stat(path).map(to_place_entry).map_err(from_share_err)
    }

    fn read(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.client.read(path, offset, len).map_err(from_share_err)
    }

    fn write(&mut self, _path: &str, _src: &mut dyn Source, _size: Option<u64>) -> Result<u64> {
        Err(Error::Unsupported)
    }

    fn mkdir(&mut self, _path: &str) -> Result<()> {
        Err(Error::Unsupported)
    }

    fn rename(&mut self, _from: &str, _to: &str) -> Result<()> {
        Err(Error::Unsupported)
    }

    fn delete(&mut self, _path: &str) -> Result<()> {
        Err(Error::Unsupported)
    }
}

pub type DynSmbPlace = SmbPlace<alloc::boxed::Box<dyn Stream>>;
pub fn connect_smb(stream: alloc::boxed::Box<dyn Stream>, config: SmbConfig) -> Result<DynSmbPlace> {
    SmbPlace::connect(stream, config)
}
