// SPDX-License-Identifier: GPL-3.0-only
//! Exact parity, adversarial edge-case, and paired before/after performance
//! benchmarks for `sex_office::cow_arena` (`CowDocStore`, `Blake3Hasher`,
//! `blake3_hash`, and `SharedDocPreviewArena`).
//!
//! Compares the optimized implementation directly against an embedded verbatim
//! `origin/master` baseline (scalar BLAKE3 + `BTreeMap`/`BTreeSet` block store).

use sex_office::cow_arena::{
    blake3_hash, digest_hex, format_blake3_uri, ArenaError, Blake3Hasher, BlockDigest,
    CompactionPolicy, CowDocStore, CowError, DocKind, PkuKey, PreviewConsumer, PreviewFormat,
    SharedDocPreviewArena, SnapshotId, DEFAULT_BLOCK_SIZE, MAX_BLOCK_SIZE, MAX_DOCUMENT_BYTES,
    MIN_BLOCK_SIZE,
};
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

// ============================================================================
// Embedded Verbatim `origin/master` Baseline (Scalar BLAKE3 + BTreeMap Store)
// ============================================================================

mod baseline {
    use super::*;

    const BLAKE3_OUT_LEN: usize = 32;
    const BLAKE3_BLOCK_LEN: usize = 64;
    const BLAKE3_CHUNK_LEN: usize = 1024;
    const FLAG_CHUNK_START: u8 = 1 << 0;
    const FLAG_CHUNK_END: u8 = 1 << 1;
    const FLAG_PARENT: u8 = 1 << 2;
    const FLAG_ROOT: u8 = 1 << 3;

    const BLAKE3_IV: [u32; 8] = [
        0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
        0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
    ];
    const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    const MSG_SCHEDULE: [[usize; 16]; 7] = {
        let mut sched = [[0usize; 16]; 7];
        let mut i = 0;
        while i < 16 {
            sched[0][i] = i;
            i += 1;
        }
        let mut r = 1;
        while r < 7 {
            let mut j = 0;
            while j < 16 {
                sched[r][j] = sched[r - 1][MSG_PERMUTATION[j]];
                j += 1;
            }
            r += 1;
        }
        sched
    };

    #[inline(always)]
    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    #[inline(always)]
    fn round_sched(state: &mut [u32; 16], m: &[u32; 16], s: &[usize; 16]) {
        g(state, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(state, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(state, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(state, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(state, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(state, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(state, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(state, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }

    #[inline(always)]
    fn words_from_le_bytes(block: &[u8; BLAKE3_BLOCK_LEN]) -> [u32; 16] {
        [
            u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
            u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
            u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
            u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
            u32::from_le_bytes([block[16], block[17], block[18], block[19]]),
            u32::from_le_bytes([block[20], block[21], block[22], block[23]]),
            u32::from_le_bytes([block[24], block[25], block[26], block[27]]),
            u32::from_le_bytes([block[28], block[29], block[30], block[31]]),
            u32::from_le_bytes([block[32], block[33], block[34], block[35]]),
            u32::from_le_bytes([block[36], block[37], block[38], block[39]]),
            u32::from_le_bytes([block[40], block[41], block[42], block[43]]),
            u32::from_le_bytes([block[44], block[45], block[46], block[47]]),
            u32::from_le_bytes([block[48], block[49], block[50], block[51]]),
            u32::from_le_bytes([block[52], block[53], block[54], block[55]]),
            u32::from_le_bytes([block[56], block[57], block[58], block[59]]),
            u32::from_le_bytes([block[60], block[61], block[62], block[63]]),
        ]
    }

    #[inline(always)]
    fn compress_cv(
        chaining_value: &[u32; 8],
        m: &[u32; 16],
        counter: u64,
        block_len: u32,
        flags: u8,
    ) -> [u32; 8] {
        let mut state = [
            chaining_value[0],
            chaining_value[1],
            chaining_value[2],
            chaining_value[3],
            chaining_value[4],
            chaining_value[5],
            chaining_value[6],
            chaining_value[7],
            BLAKE3_IV[0],
            BLAKE3_IV[1],
            BLAKE3_IV[2],
            BLAKE3_IV[3],
            counter as u32,
            (counter >> 32) as u32,
            block_len,
            flags as u32,
        ];
        round_sched(&mut state, m, &MSG_SCHEDULE[0]);
        round_sched(&mut state, m, &MSG_SCHEDULE[1]);
        round_sched(&mut state, m, &MSG_SCHEDULE[2]);
        round_sched(&mut state, m, &MSG_SCHEDULE[3]);
        round_sched(&mut state, m, &MSG_SCHEDULE[4]);
        round_sched(&mut state, m, &MSG_SCHEDULE[5]);
        round_sched(&mut state, m, &MSG_SCHEDULE[6]);
        [
            state[0] ^ state[8],
            state[1] ^ state[9],
            state[2] ^ state[10],
            state[3] ^ state[11],
            state[4] ^ state[12],
            state[5] ^ state[13],
            state[6] ^ state[14],
            state[7] ^ state[15],
        ]
    }

    #[inline(always)]
    fn words_to_hash(words: [u32; 8]) -> [u8; BLAKE3_OUT_LEN] {
        let mut out = [0u8; BLAKE3_OUT_LEN];
        for i in 0..8 {
            let b = words[i].to_le_bytes();
            out[i * 4] = b[0];
            out[i * 4 + 1] = b[1];
            out[i * 4 + 2] = b[2];
            out[i * 4 + 3] = b[3];
        }
        out
    }

    #[derive(Clone)]
    struct Output {
        input_chaining_value: [u32; 8],
        block_words: [u32; 16],
        counter: u64,
        block_len: u32,
        flags: u8,
    }

    impl Output {
        fn chaining_value(&self) -> [u32; 8] {
            compress_cv(
                &self.input_chaining_value,
                &self.block_words,
                self.counter,
                self.block_len,
                self.flags,
            )
        }
        fn root_hash(&self) -> [u8; BLAKE3_OUT_LEN] {
            words_to_hash(compress_cv(
                &self.input_chaining_value,
                &self.block_words,
                0,
                self.block_len,
                self.flags | FLAG_ROOT,
            ))
        }
    }

    fn compress_full_chunk(chunk: &[u8], chunk_counter: u64) -> [u32; 8] {
        let b0: &[u8; BLAKE3_BLOCK_LEN] = chunk[0..BLAKE3_BLOCK_LEN].try_into().unwrap();
        let mut cv = compress_cv(
            &BLAKE3_IV,
            &words_from_le_bytes(b0),
            chunk_counter,
            BLAKE3_BLOCK_LEN as u32,
            FLAG_CHUNK_START,
        );
        for b in 1..15 {
            let block: &[u8; BLAKE3_BLOCK_LEN] = chunk[b * BLAKE3_BLOCK_LEN..(b + 1) * BLAKE3_BLOCK_LEN]
                .try_into()
                .unwrap();
            cv = compress_cv(&cv, &words_from_le_bytes(block), chunk_counter, BLAKE3_BLOCK_LEN as u32, 0);
        }
        let b15: &[u8; BLAKE3_BLOCK_LEN] = chunk[15 * BLAKE3_BLOCK_LEN..16 * BLAKE3_BLOCK_LEN]
            .try_into()
            .unwrap();
        compress_cv(&cv, &words_from_le_bytes(b15), chunk_counter, BLAKE3_BLOCK_LEN as u32, FLAG_CHUNK_END)
    }

    fn chunk_output(mut data: &[u8], chunk_counter: u64) -> Output {
        let mut cv = BLAKE3_IV;
        let mut blocks_compressed = 0u8;
        while data.len() > BLAKE3_BLOCK_LEN {
            let block: &[u8; BLAKE3_BLOCK_LEN] = data[..BLAKE3_BLOCK_LEN].try_into().unwrap();
            let words = words_from_le_bytes(block);
            let flags = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
            cv = compress_cv(&cv, &words, chunk_counter, BLAKE3_BLOCK_LEN as u32, flags);
            blocks_compressed += 1;
            data = &data[BLAKE3_BLOCK_LEN..];
        }
        let mut tail = [0u8; BLAKE3_BLOCK_LEN];
        tail[..data.len()].copy_from_slice(data);
        let block_words = words_from_le_bytes(&tail);
        let flags = (if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 }) | FLAG_CHUNK_END;
        Output {
            input_chaining_value: cv,
            block_words,
            counter: chunk_counter,
            block_len: data.len() as u32,
            flags,
        }
    }

    fn parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> Output {
        let block_words = [
            left_cv[0], left_cv[1], left_cv[2], left_cv[3],
            left_cv[4], left_cv[5], left_cv[6], left_cv[7],
            right_cv[0], right_cv[1], right_cv[2], right_cv[3],
            right_cv[4], right_cv[5], right_cv[6], right_cv[7],
        ];
        Output {
            input_chaining_value: BLAKE3_IV,
            block_words,
            counter: 0,
            block_len: BLAKE3_BLOCK_LEN as u32,
            flags: FLAG_PARENT,
        }
    }

    pub fn blake3_hash(data: &[u8]) -> BlockDigest {
        if data.len() <= BLAKE3_CHUNK_LEN {
            return chunk_output(data, 0).root_hash();
        }
        let mut cv_stack = [[0u32; 8]; 54];
        let mut cv_stack_len = 0usize;
        let mut rem = data;
        let mut chunk_counter = 0u64;
        while rem.len() > BLAKE3_CHUNK_LEN {
            let mut new_cv = compress_full_chunk(&rem[..BLAKE3_CHUNK_LEN], chunk_counter);
            chunk_counter += 1;
            let mut total_chunks = chunk_counter;
            while total_chunks & 1 == 0 {
                cv_stack_len -= 1;
                new_cv = parent_output(cv_stack[cv_stack_len], new_cv).chaining_value();
                total_chunks >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            rem = &rem[BLAKE3_CHUNK_LEN..];
        }
        let mut output = chunk_output(rem, chunk_counter);
        while cv_stack_len > 0 {
            cv_stack_len -= 1;
            output = parent_output(cv_stack[cv_stack_len], output.chaining_value());
        }
        output.root_hash()
    }

    // Verbatim origin/master CowDocStore using BTreeMap + BTreeSet + scalar BLAKE3.
    const WAL_MAGIC: [u8; 4] = *b"SXOW";
    const WAL_VERSION: u16 = 1;
    const WAL_HEADER_LEN: usize = 52;
    const WAL_TRAILER_LEN: usize = 32;

    fn encode_kind(kind: DocKind) -> [u8; 3] {
        match kind {
            DocKind::Assuit => [1, 0, 0],
            DocKind::Abacus => [2, 0, 0],
            DocKind::Spreadeagle => [3, 0, 0],
            DocKind::Custom(id) => {
                let b = id.to_le_bytes();
                [255, b[0], b[1]]
            }
        }
    }

    fn decode_kind(bytes: [u8; 3]) -> Option<DocKind> {
        match bytes[0] {
            1 => Some(DocKind::Assuit),
            2 => Some(DocKind::Abacus),
            3 => Some(DocKind::Spreadeagle),
            255 => Some(DocKind::Custom(u16::from_le_bytes([bytes[1], bytes[2]]))),
            _ => None,
        }
    }

    fn compute_root_hash(
        kind: DocKind,
        byte_len: u64,
        block_size: usize,
        block_hashes: &[BlockDigest],
    ) -> BlockDigest {
        let mut buf = Vec::with_capacity(51 + block_hashes.len() * 32);
        buf.extend_from_slice(b"sexos.office.cow.root.v1");
        buf.extend_from_slice(&encode_kind(kind));
        buf.extend_from_slice(&byte_len.to_le_bytes());
        buf.extend_from_slice(&(block_size as u64).to_le_bytes());
        buf.extend_from_slice(&(block_hashes.len() as u64).to_le_bytes());
        for bh in block_hashes {
            buf.extend_from_slice(bh);
        }
        blake3_hash(&buf)
    }

    #[derive(Clone)]
    struct SnapRec {
        parent: Option<SnapshotId>,
        kind: DocKind,
        byte_len: u64,
        block_size: usize,
        root_hash: BlockDigest,
        label: String,
        blocks: Arc<[BlockDigest]>,
    }

    pub struct BaselineStore {
        kind: DocKind,
        block_size: usize,
        next_snapshot_id: u64,
        head: Option<SnapshotId>,
        blocks: BTreeMap<BlockDigest, Arc<[u8]>>,
        snapshots: BTreeMap<SnapshotId, SnapRec>,
        wal: Vec<u8>,
        wal_seq: u64,
        wal_head_hash: BlockDigest,
    }

    impl BaselineStore {
        pub fn new(kind: DocKind, block_size: usize) -> Self {
            Self {
                kind,
                block_size,
                next_snapshot_id: 1,
                head: None,
                blocks: BTreeMap::new(),
                snapshots: BTreeMap::new(),
                wal: Vec::new(),
                wal_seq: 0,
                wal_head_hash: [0u8; 32],
            }
        }

        pub fn wal_bytes(&self) -> &[u8] {
            &self.wal
        }

        pub fn wal_head_hash(&self) -> BlockDigest {
            self.wal_head_hash
        }

        pub fn stored_block_count(&self) -> usize {
            self.blocks.len()
        }

        pub fn stored_block_bytes(&self) -> usize {
            self.blocks.values().map(|b| b.len()).sum()
        }

        pub fn head(&self) -> Option<SnapshotId> {
            self.head
        }

        fn append_frame<F>(&mut self, kind: u8, payload_len: usize, f: F) -> (u64, BlockDigest, usize)
        where
            F: FnOnce(&mut Vec<u8>),
        {
            let seq = self.wal_seq + 1;
            let prev = self.wal_head_hash;
            let before = self.wal.len();
            self.wal.reserve(WAL_HEADER_LEN + payload_len + WAL_TRAILER_LEN);
            self.wal.extend_from_slice(&WAL_MAGIC);
            self.wal.extend_from_slice(&WAL_VERSION.to_le_bytes());
            self.wal.push(kind);
            self.wal.push(0);
            self.wal.extend_from_slice(&seq.to_le_bytes());
            self.wal.extend_from_slice(&prev);
            self.wal.extend_from_slice(&(payload_len as u32).to_le_bytes());
            f(&mut self.wal);
            let h = blake3_hash(&self.wal[before..]);
            self.wal.extend_from_slice(&h);
            self.wal_seq = seq;
            self.wal_head_hash = h;
            (seq, h, self.wal.len() - before)
        }

        fn append_put_block(&mut self, digest: &BlockDigest, data: &[u8]) -> usize {
            let (_, _, added) = self.append_frame(1, 36 + data.len(), |w| {
                w.extend_from_slice(digest);
                w.extend_from_slice(&(data.len() as u32).to_le_bytes());
                w.extend_from_slice(data);
            });
            added
        }

        #[allow(clippy::too_many_arguments)]
        fn append_commit_snapshot(
            &mut self,
            id: SnapshotId,
            parent: Option<SnapshotId>,
            kind: DocKind,
            byte_len: u64,
            block_size: usize,
            root_hash: &BlockDigest,
            label: &str,
            blocks: &[BlockDigest],
        ) -> (u64, BlockDigest, usize) {
            let lb = label.as_bytes();
            let payload_len = 70 + lb.len() + blocks.len() * 32;
            self.append_frame(2, payload_len, |w| {
                w.extend_from_slice(&id.0.to_le_bytes());
                w.push(if parent.is_some() { 1 } else { 0 });
                w.extend_from_slice(&parent.map_or(0, |p| p.0).to_le_bytes());
                w.extend_from_slice(&encode_kind(kind));
                w.extend_from_slice(&byte_len.to_le_bytes());
                w.extend_from_slice(&(block_size as u32).to_le_bytes());
                w.extend_from_slice(root_hash);
                w.extend_from_slice(&(lb.len() as u16).to_le_bytes());
                w.extend_from_slice(lb);
                w.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
                for b in blocks {
                    w.extend_from_slice(b);
                }
            })
        }

        pub fn commit_full(&mut self, bytes: &[u8], label: &str) -> (SnapshotId, BlockDigest, usize) {
            let mut hashes = Vec::with_capacity(bytes.len().div_ceil(self.block_size));
            let mut wal_added = 0usize;
            for chunk in bytes.chunks(self.block_size) {
                let d = blake3_hash(chunk);
                if !self.blocks.contains_key(&d) {
                    wal_added += self.append_put_block(&d, chunk);
                    self.blocks.insert(d, Arc::from(chunk));
                }
                hashes.push(d);
            }
            self.finish_commit(bytes.len() as u64, hashes, wal_added, label)
        }

        pub fn commit_patch(
            &mut self,
            offset: usize,
            patch: &[u8],
            new_len: Option<usize>,
            label: &str,
        ) -> (SnapshotId, BlockDigest, usize) {
            let (old_len, old_blocks) = match self.head {
                Some(id) => {
                    let r = &self.snapshots[&id];
                    (r.byte_len as usize, Arc::clone(&r.blocks))
                }
                None => (0, Arc::from([])),
            };
            let patch_end = offset + patch.len();
            let target_len = new_len.unwrap_or_else(|| old_len.max(patch_end));
            let bs = self.block_size;
            let old_bc = old_blocks.len();
            let new_bc = target_len.div_ceil(bs);
            let mut next = Vec::with_capacity(new_bc);
            next.extend_from_slice(&old_blocks[..old_bc.min(new_bc)]);
            next.resize(new_bc, [0u8; 32]);

            let (p0, p1) = if patch.is_empty() || new_bc == 0 {
                (new_bc, new_bc)
            } else {
                ((offset / bs).min(new_bc), patch_end.div_ceil(bs).min(new_bc))
            };
            let (t0, t1) = if target_len > old_len {
                (old_bc.saturating_sub(1).min(new_bc), new_bc)
            } else if target_len < old_len && new_bc > 0 {
                (new_bc - 1, new_bc)
            } else {
                (new_bc, new_bc)
            };
            let intervals: [(usize, usize); 2] = if p0 == p1 {
                [(t0, t1), (0, 0)]
            } else if t0 == t1 {
                [(p0, p1), (0, 0)]
            } else if p1 >= t0 && t1 >= p0 {
                [(p0.min(t0), p1.max(t1)), (0, 0)]
            } else if p0 < t0 {
                [(p0, p1), (t0, t1)]
            } else {
                [(t0, t1), (p0, p1)]
            };

            let mut wal_added = 0usize;
            let mut scratch = Vec::new();
            for (s, e) in intervals {
                for blk_idx in s..e {
                    let blk_start = blk_idx * bs;
                    let blk_end = ((blk_idx + 1) * bs).min(target_len);
                    let blk_len = blk_end - blk_start;
                    let touches = !patch.is_empty() && blk_start < patch_end && blk_end > offset;
                    let old_blk_len = if blk_idx < old_bc {
                        if blk_idx + 1 < old_bc { bs } else { old_len - blk_idx * bs }
                    } else {
                        0
                    };
                    if !touches && old_blk_len == blk_len && blk_idx < old_bc {
                        continue;
                    }
                    scratch.clear();
                    scratch.resize(blk_len, 0);
                    if let Some(oh) = old_blocks.get(blk_idx) {
                        if let Some(od) = self.blocks.get(oh) {
                            let cp = od.len().min(blk_len);
                            scratch[..cp].copy_from_slice(&od[..cp]);
                        }
                    }
                    if touches {
                        let os = blk_start.max(offset);
                        let oe = blk_end.min(patch_end);
                        scratch[os - blk_start..oe - blk_start]
                            .copy_from_slice(&patch[os - offset..oe - offset]);
                    }
                    let d = blake3_hash(&scratch);
                    if !self.blocks.contains_key(&d) {
                        wal_added += self.append_put_block(&d, &scratch);
                        self.blocks.insert(d, Arc::from(scratch.as_slice()));
                    }
                    next[blk_idx] = d;
                }
            }
            self.finish_commit(target_len as u64, next, wal_added, label)
        }

        fn finish_commit(
            &mut self,
            byte_len: u64,
            hashes: Vec<BlockDigest>,
            mut wal_added: usize,
            label: &str,
        ) -> (SnapshotId, BlockDigest, usize) {
            let id = SnapshotId(self.next_snapshot_id);
            self.next_snapshot_id += 1;
            let parent = self.head;
            let root_hash = compute_root_hash(self.kind, byte_len, self.block_size, &hashes);
            let (_, _, added) = self.append_commit_snapshot(
                id,
                parent,
                self.kind,
                byte_len,
                self.block_size,
                &root_hash,
                label,
                &hashes,
            );
            wal_added += added;
            self.snapshots.insert(
                id,
                SnapRec {
                    parent,
                    kind: self.kind,
                    byte_len,
                    block_size: self.block_size,
                    root_hash,
                    label: label.to_string(),
                    blocks: Arc::from(hashes),
                },
            );
            self.head = Some(id);
            (id, root_hash, wal_added)
        }

        pub fn checkout(&mut self, id: SnapshotId) {
            assert!(self.snapshots.contains_key(&id));
            self.append_frame(3, 8, |w| w.extend_from_slice(&id.0.to_le_bytes()));
            self.head = Some(id);
        }

        pub fn rollback(&mut self, id: SnapshotId) {
            assert!(self.snapshots.contains_key(&id));
            self.append_frame(4, 8, |w| w.extend_from_slice(&id.0.to_le_bytes()));
            let _ = self.snapshots.split_off(&SnapshotId(id.0 + 1));
            self.head = Some(id);
        }

        pub fn read_document(&self, snap: Option<SnapshotId>) -> Vec<u8> {
            let id = snap.or(self.head).unwrap();
            let rec = &self.snapshots[&id];
            let actual = compute_root_hash(rec.kind, rec.byte_len, rec.block_size, &rec.blocks);
            assert_eq!(actual, rec.root_hash);
            let mut out = Vec::with_capacity(rec.byte_len as usize);
            for d in rec.blocks.iter() {
                out.extend_from_slice(self.blocks[d].as_ref());
            }
            out
        }

        pub fn compact(&mut self, policy: CompactionPolicy) {
            let mut keep_ids = BTreeSet::new();
            if let Some(h) = self.head {
                keep_ids.insert(h);
            }
            match policy {
                CompactionPolicy::KeepHeadOnly => {}
                CompactionPolicy::KeepLatest(n) => {
                    for id in self.snapshots.keys().rev().take(n) {
                        keep_ids.insert(*id);
                    }
                }
                CompactionPolicy::RetainIds(ids) => {
                    for id in ids {
                        if self.snapshots.contains_key(&id) {
                            keep_ids.insert(id);
                        }
                    }
                }
            }
            let mut retained = BTreeMap::new();
            let mut live_hashes = BTreeSet::new();
            for id in &keep_ids {
                if let Some(r) = self.snapshots.get(id) {
                    for bh in r.blocks.iter() {
                        live_hashes.insert(*bh);
                    }
                    retained.insert(*id, r.clone());
                }
            }
            let mut live_blocks = BTreeMap::new();
            for bh in &live_hashes {
                live_blocks.insert(*bh, Arc::clone(&self.blocks[bh]));
            }
            self.wal.clear();
            self.wal_seq = 0;
            self.wal_head_hash = [0u8; 32];
            let kind_enc = encode_kind(self.kind);
            let bs_bytes = (self.block_size as u32).to_le_bytes();
            let next_bytes = self.next_snapshot_id.to_le_bytes();
            let head_flag = if self.head.is_some() { 1u8 } else { 0u8 };
            let head_bytes = self.head.map_or(0, |h| h.0).to_le_bytes();
            self.append_frame(5, 24, |w| {
                w.extend_from_slice(&kind_enc);
                w.extend_from_slice(&bs_bytes);
                w.extend_from_slice(&next_bytes);
                w.push(head_flag);
                w.extend_from_slice(&head_bytes);
            });
            for (d, data) in &live_blocks {
                self.append_put_block(d, data.as_ref());
            }
            let mut last = None;
            for (id, rec) in &mut retained {
                rec.parent = rec.parent.filter(|p| keep_ids.contains(p));
                self.append_commit_snapshot(
                    *id,
                    rec.parent,
                    rec.kind,
                    rec.byte_len,
                    rec.block_size,
                    &rec.root_hash,
                    &rec.label,
                    &rec.blocks,
                );
                last = Some(*id);
            }
            if let Some(h) = self.head {
                if last != Some(h) {
                    self.append_frame(3, 8, |w| w.extend_from_slice(&h.0.to_le_bytes()));
                }
            }
            self.blocks = live_blocks;
            self.snapshots = retained;
        }

        pub fn verify_wal(&self) -> (usize, BlockDigest) {
            let mut offset = 0usize;
            let mut expected_seq = 1u64;
            let mut expected_prev = [0u8; 32];
            while offset < self.wal.len() {
                let hdr = &self.wal[offset..offset + WAL_HEADER_LEN];
                assert_eq!(&hdr[0..4], &WAL_MAGIC);
                let seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                assert_eq!(seq, expected_seq);
                assert_eq!(&hdr[16..48], &expected_prev);
                let payload_len = u32::from_le_bytes(hdr[48..52].try_into().unwrap()) as usize;
                let payload_end = offset + WAL_HEADER_LEN + payload_len;
                let h = blake3_hash(&self.wal[offset..payload_end]);
                assert_eq!(&self.wal[payload_end..payload_end + WAL_TRAILER_LEN], &h);
                expected_prev = h;
                expected_seq += 1;
                offset = payload_end + WAL_TRAILER_LEN;
            }
            ((expected_seq - 1) as usize, expected_prev)
        }

        pub fn recover_from_wal(wal_bytes: &[u8]) -> (Self, usize, usize) {
            let mut offset = 0usize;
            let mut expected_seq = 1u64;
            let mut expected_prev = [0u8; 32];
            let mut valid_records = 0usize;
            let mut kind = DocKind::Assuit;
            let mut block_size = DEFAULT_BLOCK_SIZE;
            let mut next_snapshot_id = 1u64;
            let mut head: Option<SnapshotId> = None;
            let mut blocks: BTreeMap<BlockDigest, Arc<[u8]>> = BTreeMap::new();
            let mut snapshots: BTreeMap<SnapshotId, SnapRec> = BTreeMap::new();

            while offset + WAL_HEADER_LEN + WAL_TRAILER_LEN <= wal_bytes.len() {
                let hdr = &wal_bytes[offset..offset + WAL_HEADER_LEN];
                if hdr[0..4] != WAL_MAGIC {
                    break;
                }
                let op = hdr[6];
                let seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                if seq != expected_seq || &hdr[16..48] != &expected_prev {
                    break;
                }
                let payload_len = u32::from_le_bytes(hdr[48..52].try_into().unwrap()) as usize;
                let payload_start = offset + WAL_HEADER_LEN;
                let payload_end = payload_start + payload_len;
                let frame_end = payload_end + WAL_TRAILER_LEN;
                if frame_end > wal_bytes.len() {
                    break;
                }
                let computed = blake3_hash(&wal_bytes[offset..payload_end]);
                if &wal_bytes[payload_end..frame_end] != &computed {
                    break;
                }
                let payload = &wal_bytes[payload_start..payload_end];
                match op {
                    1 => {
                        let mut d = [0u8; 32];
                        d.copy_from_slice(&payload[..32]);
                        let data = &payload[36..];
                        if blake3_hash(data) != d {
                            break;
                        }
                        blocks.entry(d).or_insert_with(|| Arc::from(data));
                    }
                    2 => {
                        let id = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().unwrap()));
                        let parent = if payload[8] == 1 {
                            Some(SnapshotId(u64::from_le_bytes(payload[9..17].try_into().unwrap())))
                        } else {
                            None
                        };
                        let k = decode_kind([payload[17], payload[18], payload[19]]).unwrap();
                        let byte_len = u64::from_le_bytes(payload[20..28].try_into().unwrap());
                        let bs = u32::from_le_bytes(payload[28..32].try_into().unwrap()) as usize;
                        let mut rh = [0u8; 32];
                        rh.copy_from_slice(&payload[32..64]);
                        let ll = u16::from_le_bytes(payload[64..66].try_into().unwrap()) as usize;
                        let label = std::str::from_utf8(&payload[66..66 + ll]).unwrap().to_string();
                        let bc = u32::from_le_bytes(payload[66 + ll..70 + ll].try_into().unwrap()) as usize;
                        let mut bhs = Vec::with_capacity(bc);
                        for i in 0..bc {
                            let off = 70 + ll + i * 32;
                            let mut h = [0u8; 32];
                            h.copy_from_slice(&payload[off..off + 32]);
                            bhs.push(h);
                        }
                        if compute_root_hash(k, byte_len, bs, &bhs) != rh {
                            break;
                        }
                        kind = k;
                        block_size = bs;
                        next_snapshot_id = next_snapshot_id.max(id.0 + 1);
                        snapshots.insert(
                            id,
                            SnapRec {
                                parent,
                                kind: k,
                                byte_len,
                                block_size: bs,
                                root_hash: rh,
                                label,
                                blocks: Arc::from(bhs),
                            },
                        );
                        head = Some(id);
                    }
                    3 => {
                        let t = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().unwrap()));
                        head = Some(t);
                    }
                    4 => {
                        let t = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().unwrap()));
                        let _ = snapshots.split_off(&SnapshotId(t.0 + 1));
                        head = Some(t);
                    }
                    5 => {
                        kind = decode_kind([payload[0], payload[1], payload[2]]).unwrap();
                        block_size = u32::from_le_bytes(payload[3..7].try_into().unwrap()) as usize;
                        next_snapshot_id = u64::from_le_bytes(payload[7..15].try_into().unwrap());
                        head = if payload[15] == 1 {
                            Some(SnapshotId(u64::from_le_bytes(payload[16..24].try_into().unwrap())))
                        } else {
                            None
                        };
                    }
                    _ => break,
                }
                expected_prev = computed;
                expected_seq += 1;
                valid_records += 1;
                offset = frame_end;
            }
            let mut referenced = BTreeSet::new();
            for r in snapshots.values() {
                for bh in r.blocks.iter() {
                    referenced.insert(*bh);
                }
            }
            let before = blocks.len();
            blocks.retain(|bh, _| referenced.contains(bh));
            let orphans = before - blocks.len();
            let store = Self {
                kind,
                block_size,
                next_snapshot_id,
                head: head.filter(|id| snapshots.contains_key(id)),
                blocks,
                snapshots,
                wal: wal_bytes[..offset].to_vec(),
                wal_seq: expected_seq - 1,
                wal_head_hash: expected_prev,
            };
            (store, valid_records, orphans)
        }
    }
}

fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push((x & 0xFF) as u8);
    }
    out
}

// ============================================================================
// 1. Exact Parity Tests Against Verbatim `origin/master` Baseline
// ============================================================================

#[test]
fn blake3_0_lsb_parity_all_boundaries() {
    let lengths = [
        0usize, 1, 2, 3, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2047, 2048, 2049, 3071,
        3072, 3073, 4095, 4096, 4097, 5120, 6144, 7168, 8191, 8192, 8193, 12288, 16383, 16384,
        16385, 32768, 65536, 131072, 262144,
    ];
    for &len in &lengths {
        let data = deterministic_bytes(len as u64 + 17, len);
        let expected = baseline::blake3_hash(&data);

        // One-shot blake3_hash
        let got = blake3_hash(&data);
        assert_eq!(got, expected, "blake3_hash mismatch at len={len}");

        // Hex & URI formatting
        let hex = digest_hex(&got);
        assert_eq!(hex.len(), 64);
        assert_eq!(format_blake3_uri(&got), format!("hash://blake3:{hex}"));

        // Streaming Blake3Hasher across odd and aligned split sizes
        for &init_step in &[1usize, 13, 64, 1000, 1024, 4096, 5000] {
            let mut h = Blake3Hasher::new();
            let mut pos = 0;
            let mut step = init_step;
            while pos < data.len() {
                let end = (pos + step).min(data.len());
                h.update(&data[pos..end]);
                pos = end;
                step = (step.wrapping_mul(5).wrapping_add(19)) % 9000 + 1;
            }
            assert_eq!(
                h.finalize(),
                expected,
                "Blake3Hasher mismatch at len={len}, init_step={init_step}"
            );
        }

        // PreviewArena CacheLine BLAKE3 parity
        let mut arena = SharedDocPreviewArena::new();
        let slot = arena.allocate_slot(1, 0, PkuKey::new(4).unwrap(), len.max(64), None);
        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(&data).unwrap();
        let receipt = wg.commit();
        assert_eq!(
            receipt.content_hash, expected,
            "PreviewArena CacheLine hash mismatch at len={len}"
        );
        let lease = arena.acquire_lease(slot, PreviewConsumer::SilkShell).unwrap();
        assert!(lease.verify_integrity());
    }
}

#[test]
fn cow_doc_store_exact_wal_and_state_parity() {
    for &bs in &[64usize, 128, 1024, 4096] {
        let mut opt = CowDocStore::new(DocKind::Spreadeagle, bs).unwrap();
        let mut base = baseline::BaselineStore::new(DocKind::Spreadeagle, bs);

        let doc0 = deterministic_bytes(101 + bs as u64, bs * 7 + bs / 3);
        let r0 = opt.commit_full(&doc0, "v0-init").unwrap();
        let (b0_id, b0_root, b0_wal) = base.commit_full(&doc0, "v0-init");
        assert_eq!(r0.snapshot_id, b0_id);
        assert_eq!(r0.root_hash, b0_root);
        assert_eq!(r0.wal_bytes_appended, b0_wal);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());
        assert_eq!(opt.stored_block_count(), base.stored_block_count());
        assert_eq!(opt.stored_block_bytes(), base.stored_block_bytes());

        // Full-block aligned overwrite (exercises zero-copy commit_patch fast path)
        let full_overwrite = deterministic_bytes(202, bs * 3);
        let r1 = opt
            .commit_patch(bs, &full_overwrite, None, "v1-aligned-overwrite")
            .unwrap();
        let (b1_id, b1_root, b1_wal) =
            base.commit_patch(bs, &full_overwrite, None, "v1-aligned-overwrite");
        assert_eq!(r1.snapshot_id, b1_id);
        assert_eq!(r1.root_hash, b1_root);
        assert_eq!(r1.wal_bytes_appended, b1_wal);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());
        assert_eq!(opt.read_document(None).unwrap(), base.read_document(None));

        // Partial unaligned patch spanning blocks + growth
        let grow_patch = deterministic_bytes(303, bs * 2 + 19);
        let grow_off = bs * 6 + 11;
        let r2 = opt.commit_patch(grow_off, &grow_patch, None, "v2-grow").unwrap();
        let (b2_id, b2_root, b2_wal) = base.commit_patch(grow_off, &grow_patch, None, "v2-grow");
        assert_eq!(r2.snapshot_id, b2_id);
        assert_eq!(r2.root_hash, b2_root);
        assert_eq!(r2.wal_bytes_appended, b2_wal);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        // Shrink + partial overwrite
        let shrink_len = bs * 3 + 7;
        let r3 = opt
            .commit_patch(13, b"PATCHED-TAIL-SHRINK", Some(shrink_len), "v3-shrink")
            .unwrap();
        let (b3_id, b3_root, b3_wal) =
            base.commit_patch(13, b"PATCHED-TAIL-SHRINK", Some(shrink_len), "v3-shrink");
        assert_eq!(r3.snapshot_id, b3_id);
        assert_eq!(r3.root_hash, b3_root);
        assert_eq!(r3.wal_bytes_appended, b3_wal);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        // Checkout earlier snapshot, branch with a new commit, rollback
        opt.checkout(r0.snapshot_id).unwrap();
        base.checkout(b0_id);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        let r4 = opt.commit_patch(0, b"BRANCH-HEAD", None, "v4-branch").unwrap();
        let (b4_id, b4_root, _) = base.commit_patch(0, b"BRANCH-HEAD", None, "v4-branch");
        assert_eq!(r4.snapshot_id, b4_id);
        assert_eq!(r4.root_hash, b4_root);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        // Checkout non-latest before compacting so Checkout frame is emitted
        opt.checkout(r2.snapshot_id).unwrap();
        base.checkout(b2_id);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        // Rollback parity (drops r4)
        opt.rollback(r3.snapshot_id).unwrap();
        base.rollback(b3_id);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());
        opt.checkout(r2.snapshot_id).unwrap();
        base.checkout(b2_id);
        assert_eq!(opt.wal_bytes(), base.wal_bytes());

        // Compaction must produce BIT-FOR-BIT identical WAL bytes!
        opt.compact(CompactionPolicy::KeepLatest(3)).unwrap();
        base.compact(CompactionPolicy::KeepLatest(3));
        assert_eq!(opt.wal_bytes(), base.wal_bytes(), "compacted WAL parity mismatch for bs={bs}");
        assert_eq!(opt.wal_head_hash(), base.wal_head_hash());
        assert_eq!(opt.stored_block_count(), base.stored_block_count());
        assert_eq!(opt.stored_block_bytes(), base.stored_block_bytes());
        assert_eq!(opt.read_document(None).unwrap(), base.read_document(None));

        // Verify + recover parity
        let v_opt = opt.verify_wal().unwrap();
        let (v_base_cnt, v_base_hash) = base.verify_wal();
        assert_eq!(v_opt.record_count, v_base_cnt);
        assert_eq!(v_opt.head_hash, v_base_hash);

        let (rec_opt, rep_opt) = CowDocStore::recover_from_wal(opt.wal_bytes()).unwrap();
        let (rec_base, base_valid, base_orphans) = baseline::BaselineStore::recover_from_wal(base.wal_bytes());
        assert_eq!(rep_opt.valid_records, base_valid);
        assert_eq!(rep_opt.uncommitted_orphan_blocks, base_orphans);
        assert_eq!(rec_opt.head(), rec_base.head());
        assert_eq!(rec_opt.read_document(None).unwrap(), rec_base.read_document(None));
        assert_eq!(rec_opt.stored_block_bytes(), rec_base.stored_block_bytes());
    }
}

#[test]
fn preview_arena_exact_parity_and_no_stale_leak() {
    let mut arena = SharedDocPreviewArena::new();
    let key = PkuKey::new(9).unwrap();
    let slot = arena.allocate_slot(777, 1, key, 256, Some(8192));

    // Frame 1: 300 bytes of 0xAA (uses 5 CacheLines; line 4 bytes 44..64 are zero)
    {
        let mut wg = arena.begin_write(slot).unwrap();
        wg.set_geometry(10, 7, 40, PreviewFormat::TextPage);
        wg.write_all(&vec![0xAAu8; 300]).unwrap();
        let r = wg.commit();
        assert_eq!(r.content_hash, baseline::blake3_hash(&vec![0xAAu8; 300]));
    }
    // Frame 2: swap to buffer 0
    {
        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(&vec![0xBBu8; 200]).unwrap();
        wg.commit();
    }
    // Frame 3: reuses buffer 1 (which previously held 300 bytes of 0xAA!)
    // Write a short 10-byte payload, then write at offset 80 leaving a gap [10..80].
    {
        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(b"0123456789").unwrap();
        wg.write_bytes(80, b"AFTER_GAP").unwrap();
        let r = wg.commit();

        let mut expected = vec![0u8; 89];
        expected[..10].copy_from_slice(b"0123456789");
        expected[80..89].copy_from_slice(b"AFTER_GAP");
        assert_eq!(r.content_hash, baseline::blake3_hash(&expected));
    }

    let lease = arena.acquire_lease(slot, PreviewConsumer::Cabaret).unwrap();
    assert!(lease.verify_integrity());
    let mut out = vec![0xFFu8; 89];
    assert_eq!(lease.copy_out(0, &mut out), 89);
    assert_eq!(&out[..10], b"0123456789");
    assert!(out[10..80].iter().all(|&b| b == 0), "gap must be zeroed, not stale 0xAA");
    assert_eq!(&out[80..89], b"AFTER_GAP");
    // Final cache line trailing padding [25..64] must ALSO be zeroed (no stale 0xAA leak!)
    let lines = lease.cache_lines();
    assert_eq!(lines.len(), 2);
    assert!(
        lines[1].as_bytes()[25..].iter().all(|&b| b == 0),
        "trailing cache-line padding must not leak stale bytes from prior generation"
    );

    // Unaligned multi-line copy_out parity across every offset/len
    let big = deterministic_bytes(555, 513);
    drop(lease);
    {
        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(&big).unwrap();
        wg.commit();
    }
    let lease2 = arena.acquire_lease(slot, PreviewConsumer::Files).unwrap();
    for &(off, len) in &[(0, 513), (1, 130), (63, 192), (64, 256), (450, 100), (512, 5)] {
        let mut dst = vec![0u8; len];
        let n = lease2.copy_out(off, &mut dst);
        let exp_n = (big.len().saturating_sub(off)).min(len);
        assert_eq!(n, exp_n);
        assert_eq!(&dst[..n], &big[off..off + n]);
    }
}

// ============================================================================
// 2. Adversarial & Edge-Case Tests
// ============================================================================

#[test]
fn adversarial_corrupt_wal_and_boundary_errors() {
    // Invalid block sizes
    assert_eq!(CowDocStore::new(DocKind::Assuit, MIN_BLOCK_SIZE - 1).err(), Some(CowError::InvalidBlockSize(MIN_BLOCK_SIZE - 1)));
    assert_eq!(CowDocStore::new(DocKind::Assuit, MAX_BLOCK_SIZE + 1).err(), Some(CowError::InvalidBlockSize(MAX_BLOCK_SIZE + 1)));

    // Empty WAL
    assert_eq!(CowDocStore::recover_from_wal(b"").err(), Some(CowError::EmptyWal));

    // Garbage / truncated 1..83 byte WALs
    for len in 1..=83 {
        let junk = deterministic_bytes(len as u64, len);
        assert_eq!(
            CowDocStore::recover_from_wal(&junk).err(),
            Some(CowError::CorruptWalRecord { seq: 1, offset: 0 })
        );
    }

    // Build a 3-snapshot WAL with multiple blocks and test corruption at EVERY structural field
    let mut store = CowDocStore::new(DocKind::Abacus, 64).unwrap();
    let d1 = deterministic_bytes(1, 200);
    let d2 = deterministic_bytes(2, 200);
    let d3 = deterministic_bytes(3, 200);
    let s1 = store.commit_full(&d1, "s1").unwrap().snapshot_id;
    let s2 = store.commit_full(&d2, "s2").unwrap().snapshot_id;
    let _s3 = store.commit_full(&d3, "s3").unwrap().snapshot_id;
    let full_wal = store.wal_bytes().to_vec();

    // Corrupt a single byte in the middle of s3's region -> must cleanly recover s2 (or s1) with zero orphans!
    let s2_prefix_len = {
        let mut probe = CowDocStore::new(DocKind::Abacus, 64).unwrap();
        probe.commit_full(&d1, "s1").unwrap();
        probe.commit_full(&d2, "s2").unwrap();
        probe.wal_len()
    };
    for pos in [
        s2_prefix_len,
        s2_prefix_len + 4,
        s2_prefix_len + 6,
        s2_prefix_len + 10,
        s2_prefix_len + 20,
        s2_prefix_len + 48,
        s2_prefix_len + 52,
        full_wal.len() - 32,
        full_wal.len() - 1,
    ] {
        let mut mutated = full_wal.clone();
        mutated[pos] ^= 0x80;
        let (rec, rep) = CowDocStore::recover_from_wal(&mutated).unwrap();
        assert_eq!(rep.recovered_head, Some(s2));
        assert_eq!(rec.read_document(None).unwrap(), d2);
        assert_eq!(rec.read_document(Some(s1)).unwrap(), d1);
        rec.verify_wal().unwrap();
    }

    // Corrupting byte 0 (magic) rejects entire WAL cleanly without panic
    let mut bad_magic = full_wal.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        CowDocStore::recover_from_wal(&bad_magic).err(),
        Some(CowError::CorruptWalRecord { seq: 1, offset: 0 })
    );

    // Out-of-range patch, missing snapshot IDs, out-of-bounds block index
    let mut empty = CowDocStore::with_default_blocks(DocKind::Assuit);
    assert_eq!(empty.read_document(None).err(), Some(CowError::NoActiveHead));
    assert_eq!(empty.read_block(None, 0).err(), Some(CowError::NoActiveHead));
    assert_eq!(empty.checkout(SnapshotId(99)).err(), Some(CowError::SnapshotNotFound(SnapshotId(99))));
    assert_eq!(empty.rollback(SnapshotId(99)).err(), Some(CowError::SnapshotNotFound(SnapshotId(99))));
    assert_eq!(
        empty.commit_patch(1, b"x", None, "oob").err(),
        Some(CowError::OutOfRangePatch { offset: 1, len: 1, doc_len: 0 })
    );

    let s = empty.commit_full(b"hello", "s1").unwrap().snapshot_id;
    assert_eq!(
        empty.commit_patch(2, b"world", Some(5), "short-len").err(),
        Some(CowError::OutOfRangePatch { offset: 2, len: 5, doc_len: 5 })
    );
    assert_eq!(
        empty.read_block(Some(s), 1).err(),
        Some(CowError::BlockIndexOutOfBounds { index: 1, count: 1 })
    );
    assert_eq!(empty.diff_blocks(s, s).unwrap(), Vec::<usize>::new());
    assert_eq!(
        empty.diff_blocks(s, SnapshotId(404)).err(),
        Some(CowError::SnapshotNotFound(SnapshotId(404)))
    );

    // PreviewArena bounds/slot error paths
    let mut arena = SharedDocPreviewArena::new();
    let bad_slot = sex_office::cow_arena::PreviewSlotId(99);
    assert_eq!(arena.slot_metadata(bad_slot).err(), Some(ArenaError::SlotNotFound(bad_slot)));
    assert_eq!(arena.begin_write(bad_slot).err(), Some(ArenaError::SlotNotFound(bad_slot)));
    assert_eq!(
        arena.acquire_lease(bad_slot, PreviewConsumer::SilkShell).err(),
        Some(ArenaError::SlotNotFound(bad_slot))
    );
    assert_eq!(arena.front_seal(bad_slot).err(), Some(ArenaError::SlotNotFound(bad_slot)));
    assert_eq!(arena.active_leases(bad_slot).err(), Some(ArenaError::SlotNotFound(bad_slot)));
    assert_eq!(MAX_DOCUMENT_BYTES, 256 * 1024 * 1024);
}

#[test]
fn deep_undo_redo_branching_and_duplicate_missing_retain_ids() {
    let mut store = CowDocStore::new(DocKind::Assuit, 128).unwrap();
    let mut history: Vec<(SnapshotId, Vec<u8>)> = Vec::new();
    let mut current = deterministic_bytes(77, 1024);

    let r0 = store.commit_full(&current, "root").unwrap();
    history.push((r0.snapshot_id, current.clone()));

    // Build a 120-step chain with branching checkouts every 15 steps
    for step in 1..=120usize {
        if step % 15 == 0 {
            let branch_idx = step / 3;
            let (target_id, ref target_doc) = history[branch_idx];
            store.checkout(target_id).unwrap();
            current = target_doc.clone();
        }
        let off = (step * 73) % (current.len() - 16);
        let patch = deterministic_bytes(1000 + step as u64, 16);
        current[off..off + 16].copy_from_slice(&patch);
        let rep = store.commit_patch(off, &patch, None, "step").unwrap();
        assert_eq!(store.head_info().unwrap().parent, Some(if step % 15 == 0 { history[step / 3].0 } else { history[step - 1].0 }));
        history.push((rep.snapshot_id, current.clone()));
    }

    // Checkout arbitrary past snapshots (undo/redo) and verify exact bytes
    for &idx in &[0usize, 14, 30, 60, 90, 120, 45, 7] {
        let (sid, ref expected) = history[idx];
        store.checkout(sid).unwrap();
        assert_eq!(store.read_document(None).unwrap(), *expected);
    }

    // Compact with duplicate IDs, missing IDs, and omitting current head (head MUST be kept!)
    let keep_a = history[0].0;
    let keep_b = history[45].0;
    let active_head = store.head().unwrap();
    let rep = store
        .compact(CompactionPolicy::RetainIds(vec![
            keep_a,
            keep_a,
            SnapshotId(999_999),
            keep_b,
            keep_b,
            SnapshotId(0),
        ]))
        .unwrap();
    assert_eq!(rep.snapshots_after, 3);
    assert_eq!(store.snapshot_ids(), vec![keep_a, active_head, keep_b]);
    assert_eq!(store.read_document(Some(keep_a)).unwrap(), history[0].1);
    assert_eq!(store.read_document(Some(keep_b)).unwrap(), history[45].1);
    assert_eq!(store.read_document(None).unwrap(), history[7].1);
    store.verify_wal().unwrap();

    // Recovery after compacted branching store
    let (rec, rrep) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
    assert_eq!(rrep.recovered_head, Some(active_head));
    assert_eq!(rrep.recovered_snapshots, 3);
    assert_eq!(rrep.uncommitted_orphan_blocks, 0);
    assert_eq!(rec.read_document(None).unwrap(), history[7].1);
    assert_eq!(rec.read_document(Some(keep_b)).unwrap(), history[45].1);
}

#[test]
fn large_multi_chunk_commits_and_compaction() {
    let mut store = CowDocStore::with_default_blocks(DocKind::Spreadeagle);
    let doc_len = 256 * DEFAULT_BLOCK_SIZE; // 1 MiB = 256 blocks of 4 KiB
    let doc1 = deterministic_bytes(42, doc_len);
    let r1 = store.commit_full(&doc1, "1mb-base").unwrap();
    assert_eq!(r1.total_blocks, 256);
    assert_eq!(r1.new_blocks, 256);
    assert_eq!(store.stored_block_bytes(), doc_len);

    // Patch 16 full blocks in the middle + 2 unaligned boundary blocks
    let patch_off = 64 * DEFAULT_BLOCK_SIZE + 500;
    let patch = deterministic_bytes(99, 17 * DEFAULT_BLOCK_SIZE);
    let r2 = store.commit_patch(patch_off, &patch, None, "1mb-patch").unwrap();
    assert_eq!(r2.new_blocks, 18);
    assert_eq!(r2.deduplicated_blocks, 256 - 18);

    let mut expected2 = doc1.clone();
    expected2[patch_off..patch_off + patch.len()].copy_from_slice(&patch);
    assert_eq!(store.read_document(None).unwrap(), expected2);
    assert_eq!(store.diff_blocks(r1.snapshot_id, r2.snapshot_id).unwrap().len(), 18);

    // Compact to head-only -> reclaims exactly the 18 superseded blocks!
    let crep = store.compact(CompactionPolicy::KeepHeadOnly).unwrap();
    assert_eq!(crep.blocks_before, 256 + 18);
    assert_eq!(crep.blocks_after, 256);
    assert_eq!(crep.blocks_reclaimed, 18);
    assert_eq!(store.stored_block_bytes(), doc_len);
    store.verify_wal().unwrap();

    let (rec, rrep) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
    assert_eq!(rrep.recovered_head, Some(r2.snapshot_id));
    assert_eq!(rec.read_document(None).unwrap(), expected2);
}

// ============================================================================
// 3. Paired Release Wall-Clock Microbenchmarks (Median of Trials)
// ============================================================================

fn median_duration(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn bench_median<F: FnMut()>(trials: usize, mut f: F) -> Duration {
    // One warm-up run
    f();
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed());
    }
    median_duration(times)
}

#[test]
fn cow_arena_paired_benchmarks() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 1 } else { 5 };

    // 1. BLAKE3-256 on 4 KiB (DEFAULT_BLOCK_SIZE)
    let blk4k = deterministic_bytes(11, 4096);
    let iters_4k = if is_debug { 20 } else { 4_000 };
    let mut h_base_4k = [0u8; 32];
    let dt_b3_4k_base = bench_median(trials, || {
        for _ in 0..iters_4k {
            h_base_4k = baseline::blake3_hash(black_box(&blk4k));
        }
    });
    let mut h_opt_4k = [0u8; 32];
    let dt_b3_4k_opt = bench_median(trials, || {
        for _ in 0..iters_4k {
            h_opt_4k = blake3_hash(black_box(&blk4k));
        }
    });
    assert_eq!(black_box(h_opt_4k), black_box(h_base_4k));

    // 2. BLAKE3-256 on 256 KiB payload
    let blob256k = deterministic_bytes(22, 262_144);
    let iters_256k = if is_debug { 2 } else { 100 };
    let mut h_base_256k = [0u8; 32];
    let dt_b3_256k_base = bench_median(trials, || {
        for _ in 0..iters_256k {
            h_base_256k = baseline::blake3_hash(black_box(&blob256k));
        }
    });
    let mut h_opt_256k = [0u8; 32];
    let dt_b3_256k_opt = bench_median(trials, || {
        for _ in 0..iters_256k {
            h_opt_256k = blake3_hash(black_box(&blob256k));
        }
    });
    assert_eq!(black_box(h_opt_256k), black_box(h_base_256k));

    // 3. CowDocStore::commit_full (1 MiB = 256 blocks)
    let doc1m = deterministic_bytes(33, 256 * DEFAULT_BLOCK_SIZE);
    let iters_full = if is_debug { 1 } else { 10 };
    let dt_full_base = bench_median(trials, || {
        for _ in 0..iters_full {
            let mut s = baseline::BaselineStore::new(DocKind::Abacus, DEFAULT_BLOCK_SIZE);
            black_box(s.commit_full(black_box(&doc1m), "full"));
        }
    });
    let dt_full_opt = bench_median(trials, || {
        for _ in 0..iters_full {
            let mut s = CowDocStore::with_default_blocks(DocKind::Abacus);
            black_box(s.commit_full(black_box(&doc1m), "full").unwrap());
        }
    });

    // 4. CowDocStore::commit_patch (4 MiB = 1024 blocks, 1-block cell patch)
    let doc4m = deterministic_bytes(44, 1024 * DEFAULT_BLOCK_SIZE);
    let iters_patch = if is_debug { 2 } else { 120 };
    let mut base_p = baseline::BaselineStore::new(DocKind::Spreadeagle, DEFAULT_BLOCK_SIZE);
    base_p.commit_full(&doc4m, "base");
    let mut opt_p = CowDocStore::with_default_blocks(DocKind::Spreadeagle);
    opt_p.commit_full(&doc4m, "base").unwrap();

    let dt_patch_base = bench_median(trials, || {
        for i in 0..iters_patch {
            let p = [(i & 0xFF) as u8; 16];
            black_box(base_p.commit_patch(500 * DEFAULT_BLOCK_SIZE + 16, black_box(&p), None, "p"));
        }
    });
    let dt_patch_opt = bench_median(trials, || {
        for i in 0..iters_patch {
            let p = [(i & 0xFF) as u8; 16];
            black_box(opt_p.commit_patch(500 * DEFAULT_BLOCK_SIZE + 16, black_box(&p), None, "p").unwrap());
        }
    });

    // 5. CowDocStore::read_document (4 MiB = 1024 blocks)
    let iters_read = if is_debug { 1 } else { 40 };
    let dt_read_base = bench_median(trials, || {
        for _ in 0..iters_read {
            black_box(base_p.read_document(None));
        }
    });
    let dt_read_opt = bench_median(trials, || {
        for _ in 0..iters_read {
            black_box(opt_p.read_document(None).unwrap());
        }
    });

    // 6. CowDocStore::verify_wal + recover_from_wal (1 MiB doc + 20 patches WAL)
    let mut wal_builder = CowDocStore::with_default_blocks(DocKind::Assuit);
    wal_builder.commit_full(&doc1m, "base").unwrap();
    for i in 0..20usize {
        let p = deterministic_bytes(500 + i as u64, 4096);
        wal_builder.commit_patch(i * 4096, &p, None, "p").unwrap();
    }
    let bench_wal = wal_builder.wal_bytes().to_vec();
    let iters_rec = if is_debug { 1 } else { 8 };

    let dt_rec_base = bench_median(trials, || {
        for _ in 0..iters_rec {
            black_box(baseline::BaselineStore::recover_from_wal(black_box(&bench_wal)));
        }
    });
    let dt_rec_opt = bench_median(trials, || {
        for _ in 0..iters_rec {
            black_box(CowDocStore::recover_from_wal(black_box(&bench_wal)).unwrap());
        }
    });

    // 7. CowDocStore::compact (KeepHeadOnly on 1 MiB + 20 patched versions)
    let iters_cmp = if is_debug { 1 } else { 8 };
    let dt_cmp_base = bench_median(trials, || {
        for _ in 0..iters_cmp {
            let (mut s, _, _) = baseline::BaselineStore::recover_from_wal(&bench_wal);
            s.compact(CompactionPolicy::KeepHeadOnly);
            black_box(s.wal_head_hash());
        }
    });
    let dt_cmp_opt = bench_median(trials, || {
        for _ in 0..iters_cmp {
            let (mut s, _) = CowDocStore::recover_from_wal(&bench_wal).unwrap();
            black_box(s.compact(CompactionPolicy::KeepHeadOnly).unwrap());
        }
    });

    // 8. SharedDocPreviewArena publish + verify_integrity (256 KiB preview frame)
    let mut arena = SharedDocPreviewArena::new();
    let slot = arena.allocate_slot(1, 0, PkuKey::new(6).unwrap(), blob256k.len(), None);
    let iters_prev = if is_debug { 2 } else { 60 };
    let dt_prev_base = bench_median(trials, || {
        for _ in 0..iters_prev {
            // Baseline CacheLine hash + copy cost
            let mut copy = vec![0u8; blob256k.len()];
            copy.copy_from_slice(black_box(&blob256k));
            let h1 = baseline::blake3_hash(&copy);
            let h2 = baseline::blake3_hash(&copy);
            black_box((h1, h2));
        }
    });
    let dt_prev_opt = bench_median(trials, || {
        for _ in 0..iters_prev {
            let mut wg = arena.begin_write(slot).unwrap();
            wg.write_all(black_box(&blob256k)).unwrap();
            let rec = wg.commit();
            let lease = arena.acquire_lease(slot, PreviewConsumer::SilkShell).unwrap();
            assert!(lease.verify_integrity());
            black_box(rec.content_hash);
        }
    });

    let ratio = |b: Duration, a: Duration| b.as_secs_f64() / a.as_secs_f64().max(1e-9);
    eprintln!(
        "\n=== sex-office::cow_arena PERF BENCHMARKS (release={}, trials={trials}) ===\n\
         BLAKE3-256 4 KiB (x{iters_4k}):            BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         BLAKE3-256 256 KiB (x{iters_256k}):           BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         CowDocStore::commit_full 1 MiB (x{iters_full}):   BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         CowDocStore::commit_patch 4 MiB (x{iters_patch}): BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         CowDocStore::read_document 4 MiB (x{iters_read}): BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         CowDocStore::recover_from_wal (x{iters_rec}):     BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         CowDocStore::recover+compact (x{iters_cmp}):      BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n\
         PreviewArena write+seal+verify (x{iters_prev}):   BEFORE={:>9.2?}  AFTER={:>9.2?}  speedup={:.2}x\n",
        !is_debug,
        dt_b3_4k_base, dt_b3_4k_opt, ratio(dt_b3_4k_base, dt_b3_4k_opt),
        dt_b3_256k_base, dt_b3_256k_opt, ratio(dt_b3_256k_base, dt_b3_256k_opt),
        dt_full_base, dt_full_opt, ratio(dt_full_base, dt_full_opt),
        dt_patch_base, dt_patch_opt, ratio(dt_patch_base, dt_patch_opt),
        dt_read_base, dt_read_opt, ratio(dt_read_base, dt_read_opt),
        dt_rec_base, dt_rec_opt, ratio(dt_rec_base, dt_rec_opt),
        dt_cmp_base, dt_cmp_opt, ratio(dt_cmp_base, dt_cmp_opt),
        dt_prev_base, dt_prev_opt, ratio(dt_prev_base, dt_prev_opt),
    );
}
