// SPDX-License-Identifier: GPL-3.0-only
//! Read-only NFSv3 / NFSv4 `Place` adapter over `sex-share` for Loom.

use alloc::vec::Vec;
use sex_share::nfs::{NfsConfig, NfsV3Client, NfsV4Client, NfsVersion};
use sex_share::{ShareError, ShareStream};

use crate::smb::{from_share_err, to_place_entry};
use crate::{Abilities, Entry, Error, Place, Result, Source, Stream};

struct StreamBridge<S: Stream>(S);

impl<S: Stream> ShareStream for StreamBridge<S> {
    fn write_all(&mut self, bytes: &[u8]) -> sex_share::Result<()> {
        self.0.write_all(bytes).map_err(|e| match e {
            Error::Transport(m) => ShareError::Transport(m),
            _ => ShareError::Protocol("stream write error"),
        })
    }

    fn read(&mut self, buf: &mut [u8]) -> sex_share::Result<usize> {
        self.0.read(buf).map_err(|e| match e {
            Error::Transport(m) => ShareError::Transport(m),
            _ => ShareError::Protocol("stream read error"),
        })
    }
}

enum Client<S: Stream> {
    V3(NfsV3Client<StreamBridge<S>>),
    V4(NfsV4Client<StreamBridge<S>>),
}

pub struct NfsPlace<S: Stream> {
    client: Client<S>,
}

impl<S: Stream> NfsPlace<S> {
    pub fn connect(stream: S, config: &NfsConfig) -> Result<Self> {
        let client = match config.version {
            NfsVersion::V3 => Client::V3(NfsV3Client::mount(StreamBridge(stream), config).map_err(from_share_err)?),
            NfsVersion::V4 => Client::V4(NfsV4Client::connect(StreamBridge(stream), config).map_err(from_share_err)?),
        };
        Ok(Self { client })
    }
}

impl<S: Stream> Place for NfsPlace<S> {
    fn abilities(&self) -> Abilities {
        Abilities { atomic_write: false, atomic_dir_rename: false }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<Entry>> {
        let entries = match &mut self.client {
            Client::V3(c) => c.list(dir),
            Client::V4(c) => c.list(dir),
        }
        .map_err(from_share_err)?;
        Ok(entries.into_iter().map(to_place_entry).collect())
    }

    fn stat(&mut self, path: &str) -> Result<Entry> {
        let entry = match &mut self.client {
            Client::V3(c) => c.stat(path),
            Client::V4(c) => c.stat(path),
        }
        .map_err(from_share_err)?;
        Ok(to_place_entry(entry))
    }

    fn read(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        match &mut self.client {
            Client::V3(c) => c.read(path, offset, len),
            Client::V4(c) => c.read(path, offset, len),
        }
        .map_err(from_share_err)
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
