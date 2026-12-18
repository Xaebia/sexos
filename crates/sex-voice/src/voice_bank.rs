// SPDX-License-Identifier: GPL-3.0-only
//! Persistent VoiceBank KV-cache snapshot format (`SXVB` v1) and bounded LRU index.
//!
//! Stores pre-encoded MOSS-Audio-Tokenizer RVQ tokens alongside prefilled Qwen3
//! KV-cache pages so repeated voice-cloning skips both CAT encoding and prefix prefill.

use alloc::vec::Vec;

pub const MAGIC: &[u8; 4] = b"SXVB";
pub const VERSION: u8 = 1;
pub const HEADER_BYTES: usize = 88;

pub const QUANT_FP16: u8 = 1;
pub const QUANT_Q8_0: u8 = 2;
pub const QUANT_Q4_K_M: u8 = 3;

pub const MODEL_ARCH_MOSS_TTS_LOCAL_V15: u8 = 1;
pub const MODEL_ARCH_MOSS_TTS_DELAY_V15: u8 = 2;
pub const MODEL_ARCH_MOSS_VOICE_GENERATOR: u8 = 3;

pub const DMA_ALIGN_4K: usize = 4_096;
pub const DMA_ALIGN_2M: usize = 2 * 1024 * 1024;

pub const MAX_RVQ_TOKENS_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_KV_CACHE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceBankError {
    Short,
    TooLong,
    Magic,
    Version,
    Value,
    Trailing,
    LengthMismatch,
    Alignment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaAlignment {
    /// KV cache byte length is aligned to 4 KiB pages.
    Page4KiB,
    /// KV cache byte length is aligned to 2 MiB hugepages.
    HugePage2MiB,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceBankHeader {
    pub snapshot_id: u64,
    pub model_arch: u8,
    pub quant_format: u8,
    pub rvq_codebooks: u8,
    pub sample_rate: u32,
    pub rvq_frames: u32,
    pub kv_layers: u16,
    pub kv_heads: u16,
    pub kv_head_dim: u16,
    pub kv_seq_len: u32,
    pub kv_bytes: u64,
    pub prompt_tokens_len: u32,
    pub content_hash: [u8; 32],
}

impl VoiceBankHeader {
    pub fn validate(&self) -> Result<(), VoiceBankError> {
        if self.snapshot_id == 0
            || !(MODEL_ARCH_MOSS_TTS_LOCAL_V15..=MODEL_ARCH_MOSS_VOICE_GENERATOR)
                .contains(&self.model_arch)
            || !(QUANT_FP16..=QUANT_Q4_K_M).contains(&self.quant_format)
            || !(1..=32).contains(&self.rvq_codebooks)
            || !(8_000..=192_000).contains(&self.sample_rate)
            || self.rvq_frames == 0
            || self.kv_layers == 0
            || self.kv_heads == 0
            || self.kv_head_dim == 0
            || self.kv_seq_len == 0
            || self.kv_bytes == 0
        {
            return Err(VoiceBankError::Value);
        }
        if self.kv_bytes > MAX_KV_CACHE_BYTES as u64 {
            return Err(VoiceBankError::TooLong);
        }
        Ok(())
    }

    /// Number of 4 KiB pages required to back `kv_bytes`.
    pub fn kv_pages_4k(&self) -> u32 {
        self.kv_bytes.div_ceil(DMA_ALIGN_4K as u64) as u32
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceBankSnapshot {
    pub header: VoiceBankHeader,
    pub rvq_tokens: Vec<u8>,
    pub kv_cache_pages: Vec<u8>,
}

impl VoiceBankSnapshot {
    pub fn validate(&self) -> Result<(), VoiceBankError> {
        self.header.validate()?;
        if self.rvq_tokens.len() > MAX_RVQ_TOKENS_BYTES {
            return Err(VoiceBankError::TooLong);
        }
        if self.kv_cache_pages.len() as u64 != self.header.kv_bytes {
            return Err(VoiceBankError::LengthMismatch);
        }
        Ok(())
    }

    /// Verify that the KV-cache payload matches `header.kv_bytes` and satisfies
    /// 4 KiB page or 2 MiB hugepage DMA alignment metadata.
    pub fn kv_dma_alignment_check(&self) -> Result<DmaAlignment, VoiceBankError> {
        let kv_len = self.kv_cache_pages.len();
        if kv_len == 0 || kv_len as u64 != self.header.kv_bytes {
            return Err(VoiceBankError::LengthMismatch);
        }
        if kv_len % DMA_ALIGN_2M == 0 {
            Ok(DmaAlignment::HugePage2MiB)
        } else if kv_len % DMA_ALIGN_4K == 0 {
            Ok(DmaAlignment::Page4KiB)
        } else {
            Err(VoiceBankError::Alignment)
        }
    }

    /// Serialize this snapshot into the `SXVB` v1 binary format.
    pub fn encode(&self) -> Vec<u8> {
        let total = HEADER_BYTES
            .saturating_add(self.rvq_tokens.len())
            .saturating_add(self.kv_cache_pages.len());
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.push(self.header.model_arch);
        out.push(self.header.quant_format);
        out.push(self.header.rvq_codebooks);
        out.extend_from_slice(&self.header.snapshot_id.to_le_bytes());
        out.extend_from_slice(&self.header.sample_rate.to_le_bytes());
        out.extend_from_slice(&self.header.rvq_frames.to_le_bytes());
        out.extend_from_slice(&self.header.kv_layers.to_le_bytes());
        out.extend_from_slice(&self.header.kv_heads.to_le_bytes());
        out.extend_from_slice(&self.header.kv_head_dim.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.header.kv_seq_len.to_le_bytes());
        out.extend_from_slice(&self.header.prompt_tokens_len.to_le_bytes());
        out.extend_from_slice(&self.header.kv_bytes.to_le_bytes());
        out.extend_from_slice(&self.header.content_hash);
        out.extend_from_slice(&(self.rvq_tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), HEADER_BYTES);
        out.extend_from_slice(&self.rvq_tokens);
        out.extend_from_slice(&self.kv_cache_pages);
        out
    }

    /// Decode an `SXVB` v1 binary snapshot with strict bounds and trailing-byte checks.
    pub fn decode(bytes: &[u8]) -> Result<Self, VoiceBankError> {
        if bytes.len() < HEADER_BYTES {
            return Err(VoiceBankError::Short);
        }
        if &bytes[..4] != MAGIC {
            return Err(VoiceBankError::Magic);
        }
        if bytes[4] != VERSION {
            return Err(VoiceBankError::Version);
        }
        let mut p = &bytes[5..];
        let model_arch = take(&mut p, 1)?[0];
        let quant_format = take(&mut p, 1)?[0];
        let rvq_codebooks = take(&mut p, 1)?[0];
        let snapshot_id = u64_from(&mut p)?;
        let sample_rate = u32_from(&mut p)?;
        let rvq_frames = u32_from(&mut p)?;
        let kv_layers = u16_from(&mut p)?;
        let kv_heads = u16_from(&mut p)?;
        let kv_head_dim = u16_from(&mut p)?;
        let reserved1 = u16_from(&mut p)?;
        if reserved1 != 0 {
            return Err(VoiceBankError::Value);
        }
        let kv_seq_len = u32_from(&mut p)?;
        let prompt_tokens_len = u32_from(&mut p)?;
        let kv_bytes = u64_from(&mut p)?;
        let content_hash: [u8; 32] = take(&mut p, 32)?.try_into().unwrap();
        let rvq_tokens_len = u32_from(&mut p)? as usize;
        let reserved2 = u32_from(&mut p)?;
        if reserved2 != 0 {
            return Err(VoiceBankError::Value);
        }

        let header = VoiceBankHeader {
            snapshot_id,
            model_arch,
            quant_format,
            rvq_codebooks,
            sample_rate,
            rvq_frames,
            kv_layers,
            kv_heads,
            kv_head_dim,
            kv_seq_len,
            kv_bytes,
            prompt_tokens_len,
            content_hash,
        };
        header.validate()?;

        if rvq_tokens_len > MAX_RVQ_TOKENS_BYTES {
            return Err(VoiceBankError::TooLong);
        }
        let kv_len = usize::try_from(kv_bytes).map_err(|_| VoiceBankError::TooLong)?;
        if kv_len > MAX_KV_CACHE_BYTES {
            return Err(VoiceBankError::TooLong);
        }

        let payload_len = rvq_tokens_len
            .checked_add(kv_len)
            .ok_or(VoiceBankError::TooLong)?;
        if p.len() < payload_len {
            return Err(VoiceBankError::Short);
        }
        if p.len() > payload_len {
            return Err(VoiceBankError::Trailing);
        }

        let rvq_slice = take(&mut p, rvq_tokens_len)?;
        let kv_slice = take(&mut p, kv_len)?;

        Ok(Self {
            header,
            rvq_tokens: rvq_slice.to_vec(),
            kv_cache_pages: kv_slice.to_vec(),
        })
    }
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], VoiceBankError> {
    if src.len() < n {
        return Err(VoiceBankError::Short);
    }
    let (head, tail) = src.split_at(n);
    *src = tail;
    Ok(head)
}

fn u16_from(src: &mut &[u8]) -> Result<u16, VoiceBankError> {
    Ok(u16::from_le_bytes(take(src, 2)?.try_into().unwrap()))
}

fn u32_from(src: &mut &[u8]) -> Result<u32, VoiceBankError> {
    Ok(u32::from_le_bytes(take(src, 4)?.try_into().unwrap()))
}

fn u64_from(src: &mut &[u8]) -> Result<u64, VoiceBankError> {
    Ok(u64::from_le_bytes(take(src, 8)?.try_into().unwrap()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexEntry {
    voice_id: u64,
    header: VoiceBankHeader,
    last_used: u64,
}

/// Bounded in-memory lookup table mapping `voice_id -> VoiceBankHeader`
/// with exact LRU eviction and a KV-cache memory budget cap.
#[derive(Clone, Debug)]
pub struct VoiceBankIndex {
    entries: Vec<IndexEntry>,
    max_entries: usize,
    max_kv_bytes: u64,
    used_kv_bytes: u64,
    clock: u64,
}

impl VoiceBankIndex {
    pub fn new(max_entries: usize, max_kv_bytes: u64) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_kv_bytes,
            used_kv_bytes: 0,
            clock: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn used_kv_bytes(&self) -> u64 {
        self.used_kv_bytes
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn max_kv_bytes(&self) -> u64 {
        self.max_kv_bytes
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Look up `voice_id` and mark it as most-recently-used.
    pub fn get(&mut self, voice_id: u64) -> Option<&VoiceBankHeader> {
        let pos = self.entries.iter().position(|e| e.voice_id == voice_id)?;
        let tick = self.next_tick();
        self.entries[pos].last_used = tick;
        Some(&self.entries[pos].header)
    }

    /// Read-only lookup that does not update LRU recency.
    pub fn peek(&self, voice_id: u64) -> Option<&VoiceBankHeader> {
        self.entries
            .iter()
            .find(|e| e.voice_id == voice_id)
            .map(|e| &e.header)
    }

    /// Insert or replace `voice_id -> header`, evicting least-recently-used entries
    /// as needed to stay within `max_entries` and `max_kv_bytes`.
    ///
    /// Returns the list of evicted `voice_id`s in eviction order.
    pub fn insert(
        &mut self,
        voice_id: u64,
        header: VoiceBankHeader,
    ) -> Result<Vec<u64>, VoiceBankError> {
        if voice_id == 0 {
            return Err(VoiceBankError::Value);
        }
        header.validate()?;
        if self.max_entries == 0 || header.kv_bytes > self.max_kv_bytes {
            return Err(VoiceBankError::TooLong);
        }

        if let Some(pos) = self.entries.iter().position(|e| e.voice_id == voice_id) {
            let old = self.entries.swap_remove(pos);
            self.used_kv_bytes = self.used_kv_bytes.saturating_sub(old.header.kv_bytes);
        }

        let mut evicted = Vec::new();
        while self.entries.len() >= self.max_entries
            || self.used_kv_bytes.saturating_add(header.kv_bytes) > self.max_kv_bytes
        {
            let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                return Err(VoiceBankError::TooLong);
            };
            let removed = self.entries.swap_remove(lru_idx);
            self.used_kv_bytes = self.used_kv_bytes.saturating_sub(removed.header.kv_bytes);
            evicted.push(removed.voice_id);
        }

        let tick = self.next_tick();
        self.entries.push(IndexEntry {
            voice_id,
            header,
            last_used: tick,
        });
        self.used_kv_bytes = self.used_kv_bytes.saturating_add(header.kv_bytes);
        Ok(evicted)
    }

    /// Remove `voice_id` from the index, releasing its accounted KV bytes.
    pub fn remove(&mut self, voice_id: u64) -> Option<VoiceBankHeader> {
        let pos = self.entries.iter().position(|e| e.voice_id == voice_id)?;
        let removed = self.entries.swap_remove(pos);
        self.used_kv_bytes = self.used_kv_bytes.saturating_sub(removed.header.kv_bytes);
        Some(removed.header)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_kv_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_header(snapshot_id: u64, kv_bytes: u64) -> VoiceBankHeader {
        VoiceBankHeader {
            snapshot_id,
            model_arch: MODEL_ARCH_MOSS_TTS_LOCAL_V15,
            quant_format: QUANT_Q4_K_M,
            rvq_codebooks: 32,
            sample_rate: 24_000,
            rvq_frames: 125,
            kv_layers: 28,
            kv_heads: 8,
            kv_head_dim: 128,
            kv_seq_len: 256,
            kv_bytes,
            prompt_tokens_len: 192,
            content_hash: [0xA5; 32],
        }
    }

    #[test]
    fn snapshot_encode_decode_round_trip() {
        let kv_len = DMA_ALIGN_4K * 2;
        let snap = VoiceBankSnapshot {
            header: sample_header(77, kv_len as u64),
            rvq_tokens: vec![0x11, 0x22, 0x33, 0x44],
            kv_cache_pages: vec![0x7E; kv_len],
        };
        assert_eq!(snap.validate(), Ok(()));
        assert_eq!(snap.kv_dma_alignment_check(), Ok(DmaAlignment::Page4KiB));
        assert_eq!(snap.header.kv_pages_4k(), 2);

        let wire = snap.encode();
        assert_eq!(&wire[..4], MAGIC);
        assert_eq!(wire[4], VERSION);

        let decoded = VoiceBankSnapshot::decode(&wire).unwrap();
        assert_eq!(decoded, snap);
    }

    #[test]
    fn dma_alignment_detects_4k_2m_and_unaligned() {
        let huge = VoiceBankSnapshot {
            header: sample_header(1, DMA_ALIGN_2M as u64),
            rvq_tokens: vec![1, 2],
            kv_cache_pages: vec![0; DMA_ALIGN_2M],
        };
        assert_eq!(huge.kv_dma_alignment_check(), Ok(DmaAlignment::HugePage2MiB));

        let unaligned = VoiceBankSnapshot {
            header: sample_header(2, 1000),
            rvq_tokens: vec![1, 2],
            kv_cache_pages: vec![0; 1000],
        };
        assert_eq!(
            unaligned.kv_dma_alignment_check(),
            Err(VoiceBankError::Alignment)
        );

        let mismatch = VoiceBankSnapshot {
            header: sample_header(3, DMA_ALIGN_4K as u64),
            rvq_tokens: vec![],
            kv_cache_pages: vec![0; 512],
        };
        assert_eq!(
            mismatch.kv_dma_alignment_check(),
            Err(VoiceBankError::LengthMismatch)
        );
    }

    #[test]
    fn decode_rejects_corrupt_and_trailing_inputs() {
        let snap = VoiceBankSnapshot {
            header: sample_header(5, DMA_ALIGN_4K as u64),
            rvq_tokens: vec![9, 8, 7],
            kv_cache_pages: vec![0x33; DMA_ALIGN_4K],
        };
        let wire = snap.encode();

        assert_eq!(
            VoiceBankSnapshot::decode(&wire[..HEADER_BYTES - 1]),
            Err(VoiceBankError::Short)
        );
        assert_eq!(
            VoiceBankSnapshot::decode(&wire[..wire.len() - 1]),
            Err(VoiceBankError::Short)
        );

        let mut trailing = wire.clone();
        trailing.push(0);
        assert_eq!(
            VoiceBankSnapshot::decode(&trailing),
            Err(VoiceBankError::Trailing)
        );

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'Z';
        assert_eq!(
            VoiceBankSnapshot::decode(&bad_magic),
            Err(VoiceBankError::Magic)
        );

        let mut bad_ver = wire.clone();
        bad_ver[4] = 9;
        assert_eq!(
            VoiceBankSnapshot::decode(&bad_ver),
            Err(VoiceBankError::Version)
        );

        let mut bad_quant = wire.clone();
        bad_quant[6] = 99;
        assert_eq!(
            VoiceBankSnapshot::decode(&bad_quant),
            Err(VoiceBankError::Value)
        );
    }

    #[test]
    fn index_enforces_lru_and_memory_budget() {
        let mut idx = VoiceBankIndex::new(3, 12_288);
        assert!(idx.is_empty());

        assert_eq!(idx.insert(10, sample_header(1, 4_096)), Ok(vec![]));
        assert_eq!(idx.insert(20, sample_header(2, 4_096)), Ok(vec![]));
        assert_eq!(idx.insert(30, sample_header(3, 4_096)), Ok(vec![]));
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.used_kv_bytes(), 12_288);

        // Touch voice 10 so voice 20 becomes LRU.
        assert_eq!(idx.get(10).unwrap().snapshot_id, 1);

        // Inserting 8_192 bytes must evict LRU entries 20 and 30 to fit within 12_288.
        let evicted = idx.insert(40, sample_header(4, 8_192)).unwrap();
        assert_eq!(evicted, vec![20, 30]);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.used_kv_bytes(), 12_288);
        assert!(idx.peek(10).is_some());
        assert!(idx.peek(40).is_some());
        assert!(idx.peek(20).is_none());
        assert!(idx.peek(30).is_none());

        // Oversized entry exceeding total budget is rejected without corrupting index.
        assert_eq!(
            idx.insert(50, sample_header(5, 16_384)),
            Err(VoiceBankError::TooLong)
        );
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.used_kv_bytes(), 12_288);

        // Removing voice 10 updates used_kv_bytes.
        assert!(idx.remove(10).is_some());
        assert_eq!(idx.used_kv_bytes(), 8_192);
    }

    #[test]
    fn index_replaces_existing_voice_and_evicts_by_entry_cap() {
        let mut idx = VoiceBankIndex::new(2, 100_000);
        assert_eq!(idx.insert(1, sample_header(1, 4_096)), Ok(vec![]));
        assert_eq!(idx.insert(2, sample_header(2, 4_096)), Ok(vec![]));
        // Replace voice 1 with larger snapshot; no eviction needed.
        assert_eq!(idx.insert(1, sample_header(11, 8_192)), Ok(vec![]));
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.used_kv_bytes(), 12_288);
        assert_eq!(idx.peek(1).unwrap().snapshot_id, 11);

        // Inserting voice 3 hits max_entries=2 and evicts LRU voice 2.
        assert_eq!(idx.insert(3, sample_header(3, 4_096)), Ok(vec![2]));
        assert!(idx.peek(2).is_none());
        assert!(idx.peek(1).is_some());
        assert!(idx.peek(3).is_some());
    }
}
