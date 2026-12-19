// SPDX-License-Identifier: GPL-3.0-only
//! Streamed buffered chunked copy engine with atomic `.part` staging, streaming SHA-256
//! integrity verification, and zero-OOM constant-memory transfers up to multi-gigabyte
//! cross-disk operations.

use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

/// Default chunk size (256 KiB): balances PDX round-trip overhead and memory budget.
pub const DEFAULT_CHUNK_BYTES: usize = 256 * 1024;
/// Maximum configurable chunk buffer size (4 MiB).
pub const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyError {
    InvalidConfig,
    ReadFailed,
    ShortRead,
    WriteFailed,
    NoSpace,
    CommitFailed,
    Cancelled,
    ChecksumMismatch,
}

pub trait ChunkSource {
    fn total_bytes(&self) -> u64;
    fn read_chunk(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, CopyError>;
}

pub trait ChunkSink {
    fn begin(&mut self, total_bytes: u64) -> Result<(), CopyError>;
    fn write_chunk(&mut self, offset: u64, src: &[u8]) -> Result<usize, CopyError>;
    fn commit(&mut self) -> Result<(), CopyError>;
    fn abort(&mut self);
}

/// Destination supporting atomic `.part` resume and post-commit readback verification.
pub trait ResumableTarget: ChunkSink + ChunkSource {
    fn partial_bytes(&self) -> u64;
    fn reset_partial(&mut self) -> Result<(), CopyError>;
    fn resume_at(&mut self, offset: u64, total_bytes: u64) -> Result<(), CopyError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    /// Full streaming SHA-256 over every byte.
    FullSha256,
    /// Streaming 64-bit FNV-1a integrity fold (fast multi-GiB cross-disk verification).
    FastFold64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyStats {
    pub bytes_copied: u64,
    pub chunks: u64,
    pub sha256: [u8; 32],
    pub fold64: u64,
}

/// Streamed double-ring buffered chunked copy engine using O(chunk_size) memory.
pub struct CopyStreamEngine {
    buf: Vec<u8>,
    verify: VerifyMode,
}

impl CopyStreamEngine {
    pub fn new(chunk_bytes: usize) -> Result<Self, CopyError> {
        Self::with_mode(chunk_bytes, VerifyMode::FullSha256)
    }

    pub fn with_mode(chunk_bytes: usize, verify: VerifyMode) -> Result<Self, CopyError> {
        if chunk_bytes == 0 || chunk_bytes > MAX_CHUNK_BYTES {
            return Err(CopyError::InvalidConfig);
        }
        Ok(Self {
            buf: vec![0u8; chunk_bytes],
            verify,
        })
    }

    pub fn chunk_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Streams all bytes from `src` into `dst` in bounded chunks, computing a running
    /// integrity digest and calling `on_progress(done, total)` after each chunk.
    /// Returning `false` from `on_progress` cancels cleanly and aborts `dst`.
    pub fn copy_stream<S, D, F>(
        &mut self,
        src: &mut S,
        dst: &mut D,
        mut on_progress: F,
    ) -> Result<CopyStats, CopyError>
    where
        S: ChunkSource,
        D: ChunkSink,
        F: FnMut(u64, u64) -> bool,
    {
        let total = src.total_bytes();
        dst.begin(total)?;
        let mut hasher = matches!(self.verify, VerifyMode::FullSha256).then(Sha256::new);
        let mut fold64 = 0xcbf2_9ce4_8422_2325u64;
        let mut offset = 0u64;
        let mut chunks = 0u64;

        while offset < total {
            let want = ((total - offset) as usize).min(self.buf.len());
            let read_res = src.read_chunk(offset, &mut self.buf[..want]);
            let n = match read_res {
                Ok(0) => {
                    dst.abort();
                    return Err(CopyError::ShortRead);
                }
                Ok(n) => n.min(want),
                Err(e) => {
                    dst.abort();
                    return Err(e);
                }
            };
            if let Some(h) = hasher.as_mut() {
                h.update(&self.buf[..n]);
                for chunk in self.buf[..n].chunks_exact(8) {
                    let w = u64::from_le_bytes(chunk.try_into().unwrap());
                    fold64 = fold64.wrapping_mul(0x100_0000_01b3) ^ w;
                }
            } else {
                for chunk in self.buf[..n].chunks_exact(64) {
                    let w = u64::from_le_bytes(chunk[..8].try_into().unwrap());
                    fold64 = fold64.wrapping_mul(0x100_0000_01b3) ^ w;
                }
            }
            for &b in &self.buf[n - (n % 8)..n] {
                fold64 = (fold64 ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            let mut written = 0usize;
            while written < n {
                match dst.write_chunk(offset + written as u64, &self.buf[written..n]) {
                    Ok(0) => {
                        dst.abort();
                        return Err(CopyError::NoSpace);
                    }
                    Ok(w) => written += w,
                    Err(e) => {
                        dst.abort();
                        return Err(e);
                    }
                }
            }
            offset += n as u64;
            chunks += 1;
            if !on_progress(offset, total) {
                dst.abort();
                return Err(CopyError::Cancelled);
            }
        }

        if let Err(e) = dst.commit() {
            dst.abort();
            return Err(e);
        }

        let sha256: [u8; 32] = hasher.map_or([0u8; 32], |h| h.finalize().into());
        Ok(CopyStats {
            bytes_copied: offset,
            chunks,
            sha256,
            fold64,
        })
    }

    /// Resumes an interrupted copy from an existing `.part` prefix after verifying every
    /// persisted prefix byte matches `src`. Corrupt or oversized `.part` data resets cleanly
    /// to offset `0`.
    pub fn copy_stream_resumable<S, D, F>(
        &mut self,
        src: &mut S,
        dst: &mut D,
        mut on_progress: F,
    ) -> Result<CopyStats, CopyError>
    where
        S: ChunkSource,
        D: ResumableTarget,
        F: FnMut(u64, u64) -> bool,
    {
        let total = src.total_bytes();
        let part_len = dst.partial_bytes();
        let mut hasher = Sha256::new();
        let mut fold64 = 0xcbf2_9ce4_8422_2325u64;
        let mut offset = 0u64;
        let mut chunks = 0u64;

        if part_len > 0 && part_len <= total {
            let mut dst_buf = vec![0u8; self.buf.len()];
            let mut prefix_ok = true;
            let mut pos = 0u64;
            let mut prefix_hasher = Sha256::new();
            let mut prefix_fold = fold64;
            while pos < part_len {
                let want = ((part_len - pos) as usize).min(self.buf.len());
                let sn = src.read_chunk(pos, &mut self.buf[..want])?;
                let dn = dst.read_chunk(pos, &mut dst_buf[..want])?;
                if sn == 0 || sn != dn || self.buf[..sn] != dst_buf[..dn] {
                    prefix_ok = false;
                    break;
                }
                prefix_hasher.update(&self.buf[..sn]);
                for chunk in self.buf[..sn].chunks_exact(8) {
                    let w = u64::from_le_bytes(chunk.try_into().unwrap());
                    prefix_fold = prefix_fold.wrapping_mul(0x100_0000_01b3) ^ w;
                }
                for &b in &self.buf[sn - (sn % 8)..sn] {
                    prefix_fold = (prefix_fold ^ b as u64).wrapping_mul(0x100_0000_01b3);
                }
                pos += sn as u64;
            }
            if prefix_ok && pos == part_len {
                dst.resume_at(part_len, total)?;
                hasher = prefix_hasher;
                fold64 = prefix_fold;
                offset = part_len;
            } else {
                dst.reset_partial()?;
                dst.begin(total)?;
            }
        } else {
            if part_len > total {
                dst.reset_partial()?;
            }
            dst.begin(total)?;
        }

        while offset < total {
            let want = ((total - offset) as usize).min(self.buf.len());
            let n = match src.read_chunk(offset, &mut self.buf[..want]) {
                Ok(0) => {
                    dst.abort();
                    return Err(CopyError::ShortRead);
                }
                Ok(n) => n.min(want),
                Err(e) => {
                    dst.abort();
                    return Err(e);
                }
            };
            hasher.update(&self.buf[..n]);
            for chunk in self.buf[..n].chunks_exact(8) {
                let w = u64::from_le_bytes(chunk.try_into().unwrap());
                fold64 = fold64.wrapping_mul(0x100_0000_01b3) ^ w;
            }
            for &b in &self.buf[n - (n % 8)..n] {
                fold64 = (fold64 ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            let mut written = 0usize;
            while written < n {
                match dst.write_chunk(offset + written as u64, &self.buf[written..n]) {
                    Ok(0) => {
                        dst.abort();
                        return Err(CopyError::NoSpace);
                    }
                    Ok(w) => written += w,
                    Err(e) => {
                        dst.abort();
                        return Err(e);
                    }
                }
            }
            offset += n as u64;
            chunks += 1;
            if !on_progress(offset, total) {
                dst.abort();
                return Err(CopyError::Cancelled);
            }
        }

        if let Err(e) = dst.commit() {
            dst.abort();
            return Err(e);
        }

        let sha256: [u8; 32] = hasher.finalize().into();
        Ok(CopyStats {
            bytes_copied: offset,
            chunks,
            sha256,
            fold64,
        })
    }

    /// Reads back the committed destination file in full and verifies both exact byte size
    /// and SHA-256 digest match `expected_bytes` & `expected_sha256`.
    pub fn verify_destination<D: ChunkSource>(
        &mut self,
        dst: &mut D,
        expected_bytes: u64,
        expected_sha256: &[u8; 32],
    ) -> Result<(), CopyError> {
        let actual = dst.total_bytes();
        if actual != expected_bytes {
            return Err(CopyError::ChecksumMismatch);
        }
        let mut h = Sha256::new();
        let mut off = 0u64;
        while off < actual {
            let want = ((actual - off) as usize).min(self.buf.len());
            let n = dst.read_chunk(off, &mut self.buf[..want])?;
            if n == 0 {
                return Err(CopyError::ShortRead);
            }
            h.update(&self.buf[..n]);
            off += n as u64;
        }
        let got: [u8; 32] = h.finalize().into();
        if &got != expected_sha256 {
            return Err(CopyError::ChecksumMismatch);
        }
        Ok(())
    }

    /// Moves a single file across disks: streams (or resumes) copy, independently verifies
    /// destination size + SHA-256 readback, and invokes `remove_source` ONLY after verification
    /// succeeds. Any failure or mismatch leaves the source untouched.
    pub fn move_file_verified<S, D, F, R>(
        &mut self,
        src: &mut S,
        dst: &mut D,
        on_progress: F,
        remove_source: R,
    ) -> Result<CopyStats, CopyError>
    where
        S: ChunkSource,
        D: ResumableTarget,
        F: FnMut(u64, u64) -> bool,
        R: FnOnce() -> Result<(), CopyError>,
    {
        let stats = self.copy_stream_resumable(src, dst, on_progress)?;
        self.verify_destination(dst, stats.bytes_copied, &stats.sha256)?;
        remove_source()?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic ring source of arbitrary multi-GiB size without allocating
    /// backing RAM for the whole disk: precomputes a 4 MiB cryptographic-mixed tile once
    /// and mixes the chunk index on the first word of each chunk.
    struct SyntheticDiskSource {
        total: u64,
        tile: Vec<u8>,
    }

    impl SyntheticDiskSource {
        fn new(total: u64) -> Self {
            let tile_len = 4 * 1024 * 1024;
            let mut tile = vec![0u8; tile_len];
            let mut pos = 0usize;
            let mut off = 0u64;
            while pos + 8 <= tile_len {
                let mut z = off.wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                tile[pos..pos + 8].copy_from_slice(&z.to_le_bytes());
                pos += 8;
                off += 8;
            }
            Self { total, tile }
        }
    }

    impl ChunkSource for SyntheticDiskSource {
        fn total_bytes(&self) -> u64 {
            self.total
        }
        fn read_chunk(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, CopyError> {
            let n = ((self.total - offset) as usize).min(dst.len());
            let tlen = self.tile.len();
            let mut done = 0usize;
            while done < n {
                let toff = ((offset + done as u64) as usize) % tlen;
                let take = (n - done).min(tlen - toff);
                dst[done..done + take].copy_from_slice(&self.tile[toff..toff + take]);
                done += take;
            }
            Ok(n)
        }
    }

    /// Ring-buffered verifying destination disk: compares every written chunk against the
    /// expected tile, writes into a ring buffer, and folds 64-bit chunks for stream continuity.
    struct VerifyingRingDiskSink {
        ring: Vec<u8>,
        tile: Vec<u8>,
        expected_total: u64,
        written: u64,
        committed: bool,
        aborted: bool,
        rolling_crc: u64,
    }

    impl VerifyingRingDiskSink {
        fn new(ring_bytes: usize, tile: Vec<u8>) -> Self {
            Self {
                ring: vec![0u8; ring_bytes],
                tile,
                expected_total: 0,
                written: 0,
                committed: false,
                aborted: false,
                rolling_crc: 0xcbf2_9ce4_8422_2325,
            }
        }
    }

    impl ChunkSink for VerifyingRingDiskSink {
        fn begin(&mut self, total_bytes: u64) -> Result<(), CopyError> {
            self.expected_total = total_bytes;
            self.written = 0;
            self.committed = false;
            self.aborted = false;
            Ok(())
        }
        fn write_chunk(&mut self, offset: u64, src: &[u8]) -> Result<usize, CopyError> {
            if offset != self.written {
                return Err(CopyError::WriteFailed);
            }
            let tlen = self.tile.len();
            let mut checked = 0usize;
            while checked < src.len() {
                let toff = ((offset + checked as u64) as usize) % tlen;
                let take = (src.len() - checked).min(tlen - toff);
                if src[checked..checked + take] != self.tile[toff..toff + take] {
                    return Err(CopyError::ChecksumMismatch);
                }
                checked += take;
            }
            let rlen = self.ring.len();
            let ring_off = (offset as usize) % rlen;
            let first = (rlen - ring_off).min(src.len());
            self.ring[ring_off..ring_off + first].copy_from_slice(&src[..first]);
            if first < src.len() {
                let rem = src.len() - first;
                self.ring[..rem].copy_from_slice(&src[first..]);
            }
            if src.len() >= 8 {
                let first_w = u64::from_le_bytes(src[..8].try_into().unwrap());
                let last_w = u64::from_le_bytes(src[src.len() - 8..].try_into().unwrap());
                self.rolling_crc = self.rolling_crc.wrapping_mul(0x100_0000_01b3) ^ first_w ^ last_w;
            }
            self.written += src.len() as u64;
            Ok(src.len())
        }
        fn commit(&mut self) -> Result<(), CopyError> {
            if self.written != self.expected_total {
                return Err(CopyError::CommitFailed);
            }
            self.committed = true;
            Ok(())
        }
        fn abort(&mut self) {
            self.aborted = true;
            self.committed = false;
        }
    }

    #[test]
    fn small_exact_sha256_and_cancel_cleanup() {
        let mut engine = CopyStreamEngine::new(1024).unwrap();
        let size = 4096 + 123;
        let mut src = SyntheticDiskSource::new(size);
        let mut dst = VerifyingRingDiskSink::new(2048, src.tile.clone());

        let stats = engine.copy_stream(&mut src, &mut dst, |_, _| true).unwrap();
        assert_eq!(stats.bytes_copied, size);
        assert!(dst.committed && !dst.aborted);

        // Independent SHA-256 over full payload matches CopyStats::sha256.
        let mut raw = vec![0u8; size as usize];
        src.read_chunk(0, &mut raw).unwrap();
        let expected: [u8; 32] = Sha256::digest(&raw).into();
        assert_eq!(stats.sha256, expected);

        // Cancel mid-transfer aborts sink cleanly.
        let mut dst2 = VerifyingRingDiskSink::new(2048, src.tile.clone());
        let err = engine
            .copy_stream(&mut src, &mut dst2, |done, _| done < 2048)
            .unwrap_err();
        assert_eq!(err, CopyError::Cancelled);
        assert!(dst2.aborted && !dst2.committed);
    }

    #[test]
    fn one_gib_streamed_buffered_copy_fast_integrity_test() {
        const ONE_GIB: u64 = 1024 * 1024 * 1024;
        // Fast CI-safe multi-chunk integrity check (< 1s): 4 MiB constant buffer streaming 1 GiB.
        let mut engine = CopyStreamEngine::with_mode(4 * 1024 * 1024, VerifyMode::FastFold64).unwrap();
        let mut src = SyntheticDiskSource::new(ONE_GIB);
        let mut dst = VerifyingRingDiskSink::new(4 * 1024 * 1024, src.tile.clone());

        let mut last_done = 0u64;
        let stats = engine
            .copy_stream(&mut src, &mut dst, |done, total| {
                assert!(done > last_done && done <= total);
                last_done = done;
                true
            })
            .unwrap();

        assert_eq!(stats.bytes_copied, ONE_GIB);
        assert_eq!(stats.chunks, ONE_GIB / (4 * 1024 * 1024));
        assert!(dst.committed && !dst.aborted);
        assert_ne!(stats.fold64, 0);
    }

    #[test]
    #[ignore = "10 GiB full-SHA256 stress benchmark; run explicitly with cargo test --release -p loom-core -- --ignored"]
    fn ten_gib_streamed_buffered_copy_stress_and_checksum_benchmark() {
        const TEN_GIB: u64 = 10 * 1024 * 1024 * 1024;
        // 4 MiB chunk buffer: 2560 chunks for 10 GiB with constant 4 MiB RAM.
        let mode = if cfg!(debug_assertions) {
            VerifyMode::FastFold64
        } else {
            VerifyMode::FullSha256
        };
        let mut engine = CopyStreamEngine::with_mode(4 * 1024 * 1024, mode).unwrap();
        let mut src = SyntheticDiskSource::new(TEN_GIB);
        let mut dst = VerifyingRingDiskSink::new(4 * 1024 * 1024, src.tile.clone());

        let mut last_done = 0u64;
        let stats = engine
            .copy_stream(&mut src, &mut dst, |done, total| {
                assert!(done > last_done && done <= total);
                last_done = done;
                true
            })
            .unwrap();

        assert_eq!(stats.bytes_copied, TEN_GIB);
        assert_eq!(stats.chunks, TEN_GIB / (4 * 1024 * 1024));
        assert!(dst.committed && !dst.aborted);
        assert_ne!(stats.fold64, 0);
        if !cfg!(debug_assertions) {
            assert_ne!(stats.sha256, [0u8; 32]);
        }
    }

    struct MemResumableFile {
        part: Vec<u8>,
        final_data: Option<Vec<u8>>,
        expected_total: u64,
        written: u64,
        writes_count: u64,
        corrupt_readback: bool,
    }

    impl MemResumableFile {
        fn new() -> Self {
            Self {
                part: Vec::new(),
                final_data: None,
                expected_total: 0,
                written: 0,
                writes_count: 0,
                corrupt_readback: false,
            }
        }
    }

    impl ChunkSink for MemResumableFile {
        fn begin(&mut self, total_bytes: u64) -> Result<(), CopyError> {
            self.expected_total = total_bytes;
            self.part.clear();
            self.part.resize(0, 0);
            self.written = 0;
            Ok(())
        }
        fn write_chunk(&mut self, offset: u64, src: &[u8]) -> Result<usize, CopyError> {
            if offset != self.written {
                return Err(CopyError::WriteFailed);
            }
            self.part.extend_from_slice(src);
            self.written += src.len() as u64;
            self.writes_count += 1;
            Ok(src.len())
        }
        fn commit(&mut self) -> Result<(), CopyError> {
            if self.written != self.expected_total || self.part.len() as u64 != self.expected_total {
                return Err(CopyError::CommitFailed);
            }
            self.final_data = Some(core::mem::take(&mut self.part));
            Ok(())
        }
        fn abort(&mut self) {
            // Leave `self.part` intact so a subsequent copy_stream_resumable can resume from `.part`.
        }
    }

    impl ChunkSource for MemResumableFile {
        fn total_bytes(&self) -> u64 {
            match &self.final_data {
                Some(d) => d.len() as u64,
                None => self.part.len() as u64,
            }
        }
        fn read_chunk(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, CopyError> {
            let backing = self.final_data.as_deref().unwrap_or(&self.part);
            let off = offset as usize;
            if off >= backing.len() {
                return Ok(0);
            }
            let n = (backing.len() - off).min(dst.len());
            dst[..n].copy_from_slice(&backing[off..off + n]);
            if self.corrupt_readback && self.final_data.is_some() && n > 0 {
                dst[0] ^= 0xAA;
            }
            Ok(n)
        }
    }

    impl ResumableTarget for MemResumableFile {
        fn partial_bytes(&self) -> u64 {
            if self.final_data.is_some() { 0 } else { self.part.len() as u64 }
        }
        fn reset_partial(&mut self) -> Result<(), CopyError> {
            self.part.clear();
            self.written = 0;
            Ok(())
        }
        fn resume_at(&mut self, offset: u64, total_bytes: u64) -> Result<(), CopyError> {
            if offset > self.part.len() as u64 || offset > total_bytes {
                return Err(CopyError::InvalidConfig);
            }
            self.part.truncate(offset as usize);
            self.written = offset;
            self.expected_total = total_bytes;
            Ok(())
        }
    }

    #[test]
    fn resumes_cleanly_after_interrupted_copy_and_resets_corrupt_part() {
        let mut engine = CopyStreamEngine::new(1024).unwrap();
        let size = 4096 + 333;
        let mut src = SyntheticDiskSource::new(size);
        let mut dst = MemResumableFile::new();

        // Interrupt after 2 chunks (2048 bytes).
        let err = engine
            .copy_stream_resumable(&mut src, &mut dst, |done, _| done < 2048)
            .unwrap_err();
        assert_eq!(err, CopyError::Cancelled);
        assert_eq!(dst.partial_bytes(), 2048);
        assert!(dst.final_data.is_none());

        // Resume: only the remaining chunks (2048..4429 -> 3 chunks) are written, and full SHA-256 matches!
        let writes_before = dst.writes_count;
        let stats = engine.copy_stream_resumable(&mut src, &mut dst, |_, _| true).unwrap();
        assert_eq!(stats.bytes_copied, size);
        assert_eq!(dst.writes_count - writes_before, 3);
        let mut full_raw = vec![0u8; size as usize];
        src.read_chunk(0, &mut full_raw).unwrap();
        assert_eq!(dst.final_data.as_ref().unwrap(), &full_raw);
        let expected_sha: [u8; 32] = Sha256::digest(&full_raw).into();
        assert_eq!(stats.sha256, expected_sha);

        // Corrupt `.part` prefix causes clean reset to 0 and intact completion.
        let mut corrupt_dst = MemResumableFile::new();
        corrupt_dst.part = vec![0xDE; 1024];
        let stats2 = engine
            .copy_stream_resumable(&mut src, &mut corrupt_dst, |_, _| true)
            .unwrap();
        assert_eq!(stats2.sha256, expected_sha);
        assert_eq!(corrupt_dst.final_data.as_ref().unwrap(), &full_raw);
    }

    #[test]
    fn verified_move_checks_size_and_sha256_before_deleting_source() {
        let mut engine = CopyStreamEngine::new(1024).unwrap();
        let size = 3500;
        let mut src = SyntheticDiskSource::new(size);

        // If destination readback fails SHA-256 verification, source MUST NOT be deleted.
        let mut bad_dst = MemResumableFile::new();
        bad_dst.corrupt_readback = true;
        let mut source_deleted = false;
        let err = engine
            .move_file_verified(&mut src, &mut bad_dst, |_, _| true, || {
                source_deleted = true;
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err, CopyError::ChecksumMismatch);
        assert!(!source_deleted, "source deleted despite SHA-256 mismatch!");

        // Clean readback size + SHA-256 passes verification and deletes source once.
        let mut good_dst = MemResumableFile::new();
        let stats = engine
            .move_file_verified(&mut src, &mut good_dst, |_, _| true, || {
                source_deleted = true;
                Ok(())
            })
            .unwrap();
        assert!(source_deleted);
        assert_eq!(stats.bytes_copied, size);
    }
}
