// SPDX-License-Identifier: GPL-3.0-only
//! Incremental Copy-on-Write slide-delta journal (`CoWSlideJournal`) with
//! BLAKE3-256 + FNV-1a-64 content hashing for crash-safe persistence without
//! full-deck `std::fs` rewrites.
//!
//! Architecture:
//! - Every [`Slide`] and [`DeckHeader`] is deterministically encoded into a
//!   canonical binary representation and addressed by [`ContentDigest`]
//!   (BLAKE3-256 + FNV-1a-64), computed via zero-allocation streaming hashing
//!   without materializing temporary buffers for unchanged slides.
//! - Unmodified slides are shared structurally via `Arc<Slide>` and referenced
//!   by digest; editing 1 slide in an N-slide deck appends only that single
//!   slide's delta rather than re-serializing all N slides.
//! - Duplicate or reverted slides emit zero-payload digest references when their
//!   [`ContentDigest`] already resides in the journal's CoW blob store.
//! - Every commit is hash-chained (`parent_state_hash -> new_state_hash`) and
//!   framed in an append-only WAL (`BCOWJRNL`) with per-record BLAKE3-256 +
//!   FNV-1a-64 checksums and a commit sentinel (`CMT!`) for crash-safe torn-tail
//!   recovery, full replay, historical checkout, rollback, and compaction.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use sex_canvas::{Color, Rect};
use sex_image::Image;

use crate::animation::{BuildEffect, BuildStep, BuildTrigger};
use crate::deck::{AspectRatio, Deck, Metadata, Slide};
use crate::elements::{
    Background, CodeBlock, FitMode, ImageElement, Paragraph, Shape, ShapeKind, SlideElement,
    StrokeStyle, TableCell, TableElement, TextAlign, TextBox, TextRun, Transition,
};
use crate::hash::{Blake3Hasher, ContentDigest, Fnv1a64Hasher};
use crate::layout::SlideLayout;
use crate::morph::ElementMeta;
use crate::theme::{Palette, Theme, Typography};

/// 8-byte WAL container magic (`"BCOWJRNL"`).
pub const WAL_MAGIC: [u8; 8] = *b"BCOWJRNL";
/// Current binary WAL schema version.
pub const WAL_VERSION: u32 = 1;
/// 4-byte WAL commit frame magic (`"COWR"`).
pub const WAL_FRAME_MAGIC: u32 = 0x434F_5752;
/// 4-byte WAL commit frame trailer sentinel (`"CMT!"`).
pub const WAL_COMMIT_SENTINEL: u32 = 0x434D_5421;

const WAL_HEADER_LEN: usize = 16;
const WAL_FRAME_HEADER_LEN: usize = 16; // magic(4) + tx_id(8) + payload_len(4)
const WAL_FRAME_TRAILER_LEN: usize = 44; // blake3(32) + fnv64(8) + sentinel(4)
const MAX_DECODE_ITEMS: usize = 1_000_000;
const MAX_IMAGE_PIXELS: usize = 16_777_216; // 4096x4096 safety cap
const CHECKPOINT_STRIDE: usize = 16;

/// Deck-level metadata, aspect ratio, and theme bundled for CoW header hashing.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckHeader {
    pub metadata: Metadata,
    pub aspect_ratio: AspectRatio,
    pub theme: Theme,
}

impl DeckHeader {
    pub fn from_deck(deck: &Deck) -> Self {
        Self {
            metadata: deck.metadata.clone(),
            aspect_ratio: deck.aspect_ratio,
            theme: deck.theme.clone(),
        }
    }
}

/// Errors returned by [`CoWSlideJournal`] operations and WAL recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JournalError {
    /// WAL header magic or version is invalid.
    InvalidWalHeader,
    /// Transaction ID was not found in committed history.
    UnknownTransaction(u64),
    /// Cannot rollback to `tx_id == 0` when journal is non-empty, or `tx_id > head`.
    InvalidRollbackTarget(u64),
    /// Staged transaction was created against an older head transaction ID.
    StaleTransaction { expected_parent: u64, actual_head: u64 },
    /// Hash chain mismatch between adjacent commits or computed deck state.
    ChainMismatch { tx_id: u64 },
    /// Content digest verification failed for a slide or header blob.
    ContentDigestMismatch,
    /// Per-record BLAKE3 / FNV-1a checksum failed during WAL replay.
    ChecksumMismatch { tx_id: u64 },
    /// Referenced content-addressed blob is missing from the CoW store.
    MissingBlob,
    /// Malformed or truncated binary record / slide encoding.
    CorruptRecord,
    /// Journal has no committed baseline deck yet.
    EmptyJournal,
}

impl fmt::Display for JournalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWalHeader => write!(f, "invalid CoW slide journal WAL header"),
            Self::UnknownTransaction(id) => write!(f, "unknown journal transaction id {}", id),
            Self::InvalidRollbackTarget(id) => write!(f, "invalid rollback target tx {}", id),
            Self::StaleTransaction {
                expected_parent,
                actual_head,
            } => write!(
                f,
                "stale staged transaction (parent tx {}, current head tx {})",
                expected_parent, actual_head
            ),
            Self::ChainMismatch { tx_id } => {
                write!(f, "hash chain mismatch at journal transaction {}", tx_id)
            }
            Self::ContentDigestMismatch => write!(f, "CoW content digest verification failed"),
            Self::ChecksumMismatch { tx_id } => {
                write!(f, "WAL checksum mismatch at transaction {}", tx_id)
            }
            Self::MissingBlob => write!(f, "referenced CoW slide or header blob missing"),
            Self::CorruptRecord => write!(f, "corrupted CoW slide journal binary record"),
            Self::EmptyJournal => write!(f, "CoW slide journal has no committed transactions"),
        }
    }
}

/// Single incremental CoW mutation operation recorded in a [`JournalCommitRecord`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlideDeltaOp {
    /// Update deck-level metadata, aspect ratio, or theme.
    /// `encoded_header` is `None` when `header_digest` already exists in the journal store.
    UpdateDeckHeader {
        header_digest: ContentDigest,
        encoded_header: Option<Vec<u8>>,
    },
    /// Insert a new slide identified by `slide_id` and content `digest`.
    /// `encoded_slide` is `None` when `digest` already exists in the CoW blob store (deduplicated).
    PutSlide {
        slide_id: u64,
        digest: ContentDigest,
        encoded_slide: Option<Vec<u8>>,
    },
    /// Replace an existing slide's content from `old_digest` to `new_digest`.
    /// `encoded_slide` is `None` when `new_digest` already exists in the CoW blob store.
    ReplaceSlide {
        slide_id: u64,
        old_digest: ContentDigest,
        new_digest: ContentDigest,
        encoded_slide: Option<Vec<u8>>,
    },
    /// Remove an existing slide from the deck.
    RemoveSlide {
        slide_id: u64,
        old_digest: ContentDigest,
    },
    /// Reorder the deck's slides to match `slide_ids` (0 slide payload bytes).
    ReorderSlides { slide_ids: Vec<u64> },
}

/// One hash-chained commit record inside [`CoWSlideJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalCommitRecord {
    pub tx_id: u64,
    pub timestamp_us: u64,
    pub parent_tx_id: u64,
    pub parent_state_hash: ContentDigest,
    pub new_state_hash: ContentDigest,
    pub ops: Vec<SlideDeltaOp>,
    pub record_hash: ContentDigest,
}

/// Receipt returned after committing a deck diff or staged transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitReceipt {
    pub tx_id: u64,
    pub changed_slides: usize,
    pub deduplicated_slides: usize,
    pub delta_bytes: usize,
    pub new_state_hash: ContentDigest,
    pub skipped_noop: bool,
}

/// Summary of crash-safe WAL recovery via [`CoWSlideJournal::recover_from_wal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    pub recovered_tx_id: u64,
    pub valid_records: usize,
    pub truncated_tail_bytes: usize,
    pub torn_tail_discarded: bool,
}

/// Aggregate telemetry for a [`CoWSlideJournal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalStats {
    pub commit_count: usize,
    pub head_tx_id: u64,
    pub unique_slide_blobs: usize,
    pub live_slides: usize,
    pub total_wal_bytes: usize,
    pub dedup_hits: u64,
}

/// Uncommitted transactional staging buffer created by [`CoWSlideJournal::begin_tx`].
///
/// Mutations applied here are isolated from committed journal history until
/// [`CoWSlideJournal::commit_staged`] succeeds; calling
/// [`CoWSlideJournal::abort_staged`] (or dropping it) leaves the journal untouched.
#[derive(Clone, Debug)]
pub struct StagedTransaction {
    parent_tx_id: u64,
    working_deck: Deck,
}

impl StagedTransaction {
    /// Transaction ID this staging buffer branched from.
    pub fn parent_tx_id(&self) -> u64 {
        self.parent_tx_id
    }

    /// Read-only view of the staged working deck.
    pub fn deck(&self) -> &Deck {
        &self.working_deck
    }

    /// Mutable view of the staged working deck for editing before commit.
    pub fn deck_mut(&mut self) -> &mut Deck {
        &mut self.working_deck
    }
}

#[derive(Clone, Debug)]
struct MaterializedState {
    header_digest: ContentDigest,
    slides: Vec<(u64, ContentDigest)>,
    state_hash: ContentDigest,
}

impl MaterializedState {
    fn empty() -> Self {
        Self {
            header_digest: ContentDigest::ZERO,
            slides: Vec::new(),
            state_hash: ContentDigest::ZERO,
        }
    }
}

/// Incremental Copy-on-Write slide-delta journal with BLAKE3 + FNV-1a content hashing.
#[derive(Clone, Debug)]
pub struct CoWSlideJournal {
    header_blobs: BTreeMap<ContentDigest, Arc<DeckHeader>>,
    slide_blobs: BTreeMap<ContentDigest, Arc<Slide>>,
    commits: Vec<JournalCommitRecord>,
    wal_frames: Vec<Vec<u8>>,
    /// Periodic checkpoints `(commit_idx, state)` every `CHECKPOINT_STRIDE` commits
    /// for O(1)/O(stride) historical checkout and rollback.
    checkpoints: Vec<(usize, MaterializedState)>,
    head_state: MaterializedState,
    dedup_hits: u64,
}

impl CoWSlideJournal {
    /// Create an empty `CoWSlideJournal`.
    pub fn new() -> Self {
        Self {
            header_blobs: BTreeMap::new(),
            slide_blobs: BTreeMap::new(),
            commits: Vec::new(),
            wal_frames: Vec::new(),
            checkpoints: Vec::new(),
            head_state: MaterializedState::empty(),
            dedup_hits: 0,
        }
    }

    /// Initialize a `CoWSlideJournal` with an initial baseline commit from `deck`.
    pub fn from_deck(deck: &Deck, timestamp_us: u64) -> Result<Self, JournalError> {
        let mut journal = Self::new();
        journal.commit_deck(deck, timestamp_us)?;
        Ok(journal)
    }

    /// Compute the deterministic BLAKE3 + FNV-1a [`ContentDigest`] of a single [`Slide`]
    /// without heap allocation.
    pub fn hash_slide(slide: &Slide) -> ContentDigest {
        let mut w = DigestWriter::new();
        write_slide_fields(&mut w, slide);
        w.finalize()
    }

    /// Compute the deterministic BLAKE3 + FNV-1a [`ContentDigest`] of a [`DeckHeader`]
    /// without heap allocation.
    pub fn hash_header(header: &DeckHeader) -> ContentDigest {
        let mut w = DigestWriter::new();
        write_deck_header_parts(&mut w, &header.metadata, header.aspect_ratio, &header.theme);
        w.finalize()
    }

    /// Compute the deterministic aggregate BLAKE3 + FNV-1a [`ContentDigest`] of an entire [`Deck`]
    /// without heap allocation.
    pub fn hash_deck(deck: &Deck) -> ContentDigest {
        let header_digest = hash_deck_header_ref(deck);
        let mut b3 = Blake3Hasher::new();
        let mut fnv = Fnv1a64Hasher::new();
        hash_state_prefix(&mut b3, &mut fnv, header_digest, deck.slides.len() as u32);
        for slide in &deck.slides {
            let idb = slide.id.to_le_bytes();
            let db = Self::hash_slide(slide).to_bytes();
            b3.update(&idb);
            b3.update(&db);
            fnv.update(&idb);
            fnv.update(&db);
        }
        ContentDigest {
            blake3: b3.finalize(),
            fnv64: fnv.finalize(),
        }
    }

    /// Latest committed transaction ID (`0` if empty).
    #[inline]
    pub fn head_tx_id(&self) -> u64 {
        self.commits.last().map(|c| c.tx_id).unwrap_or(0)
    }

    /// Aggregate content hash of the latest committed deck state.
    #[inline]
    pub fn head_state_hash(&self) -> ContentDigest {
        self.head_state.state_hash
    }

    /// All committed delta records in chronological order.
    #[inline]
    pub fn commits(&self) -> &[JournalCommitRecord] {
        &self.commits
    }

    /// Number of unique content-addressed slide blobs retained in the CoW store.
    #[inline]
    pub fn blob_count(&self) -> usize {
        self.slide_blobs.len()
    }

    /// Look up a structurally shared `Arc<Slide>` by its [`ContentDigest`].
    #[inline]
    pub fn get_slide_blob(&self, digest: &ContentDigest) -> Option<Arc<Slide>> {
        self.slide_blobs.get(digest).map(Arc::clone)
    }

    /// Look up the live `(slide_id, ContentDigest)` directory at head.
    #[inline]
    pub fn head_slide_digests(&self) -> &[(u64, ContentDigest)] {
        &self.head_state.slides
    }

    /// Return aggregate journal statistics.
    pub fn stats(&self) -> JournalStats {
        let wal_bytes = WAL_HEADER_LEN + self.wal_frames.iter().map(|f| f.len()).sum::<usize>();
        JournalStats {
            commit_count: self.commits.len(),
            head_tx_id: self.head_tx_id(),
            unique_slide_blobs: self.slide_blobs.len(),
            live_slides: self.head_state.slides.len(),
            total_wal_bytes: wal_bytes,
            dedup_hits: self.dedup_hits,
        }
    }

    /// Begin an isolated staged transaction cloned from the current committed head.
    pub fn begin_tx(&self) -> Result<StagedTransaction, JournalError> {
        let working_deck = if self.commits.is_empty() {
            Deck::default()
        } else {
            self.materialize_state(&self.head_state)?
        };
        Ok(StagedTransaction {
            parent_tx_id: self.head_tx_id(),
            working_deck,
        })
    }

    /// Abort a staged transaction without touching committed journal history.
    pub fn abort_staged(&self, _tx: StagedTransaction) {
        // Dropping `StagedTransaction` discards uncommitted edits cleanly.
    }

    /// Atomically commit a [`StagedTransaction`], rejecting stale parents.
    pub fn commit_staged(
        &mut self,
        tx: StagedTransaction,
        timestamp_us: u64,
    ) -> Result<CommitReceipt, JournalError> {
        let head = self.head_tx_id();
        if tx.parent_tx_id != head {
            return Err(JournalError::StaleTransaction {
                expected_parent: tx.parent_tx_id,
                actual_head: head,
            });
        }
        self.commit_deck(&tx.working_deck, timestamp_us)
    }

    /// Diff `deck` against the current journal head and append a minimal
    /// incremental CoW slide-delta commit.
    pub fn commit_deck(
        &mut self,
        deck: &Deck,
        timestamp_us: u64,
    ) -> Result<CommitReceipt, JournalError> {
        let header_unchanged = !self.commits.is_empty()
            && self
                .header_blobs
                .get(&self.head_state.header_digest)
                .is_some_and(|old_hdr| header_canon_eq(old_hdr, deck));
        let header_digest = if header_unchanged {
            self.head_state.header_digest
        } else {
            hash_deck_header_ref(deck)
        };

        // Fast check: are the slide IDs identical and in the exact same order?
        let same_ids_and_order = !self.commits.is_empty()
            && deck.slides.len() == self.head_state.slides.len()
            && deck
                .slides
                .iter()
                .zip(&self.head_state.slides)
                .all(|(s, &(oid, _))| s.id == oid);

        let mut new_order_pairs: Vec<(u64, ContentDigest)> = Vec::with_capacity(deck.slides.len());
        let mut any_slide_changed = false;
        let mut cached_old_sorted: Vec<(u64, ContentDigest)> = Vec::new();
        let mut cached_new_ids_sorted: Vec<u64> = Vec::new();

        if same_ids_and_order {
            // Structural CoW fast path: compare each slide against the committed Arc<Slide>
            // before falling back to streaming BLAKE3 + FNV-1a hashing.
            for (slide, &(old_id, old_digest)) in
                deck.slides.iter().zip(&self.head_state.slides)
            {
                let digest = if self
                    .slide_blobs
                    .get(&old_digest)
                    .is_some_and(|old_sl| slide_canon_eq(slide, old_sl))
                {
                    old_digest
                } else {
                    let d = Self::hash_slide(slide);
                    if d != old_digest {
                        any_slide_changed = true;
                    }
                    d
                };
                new_order_pairs.push((old_id, digest));
            }

            // O(1) no-op exit without recomputing state hash or allocating ops.
            if header_unchanged && !any_slide_changed {
                return Ok(CommitReceipt {
                    tx_id: self.head_tx_id(),
                    changed_slides: 0,
                    deduplicated_slides: deck.slides.len(),
                    delta_bytes: 0,
                    new_state_hash: self.head_state.state_hash,
                    skipped_noop: true,
                });
            }
        } else {
            // Validate slide ID uniqueness before hashing or mutating state,
            // preventing un-replayable duplicate PutSlide records from entering the journal.
            if deck.slides.len() > 1 {
                cached_new_ids_sorted = deck.slides.iter().map(|s| s.id).collect();
                cached_new_ids_sorted.sort_unstable();
                if cached_new_ids_sorted.windows(2).any(|w| w[0] == w[1]) {
                    return Err(JournalError::CorruptRecord);
                }
            } else if let Some(s) = deck.slides.first() {
                cached_new_ids_sorted.push(s.id);
            }

            if !self.commits.is_empty() {
                cached_old_sorted = self.head_state.slides.clone();
                cached_old_sorted.sort_unstable_by_key(|&(id, _)| id);
            }

            for slide in &deck.slides {
                let digest = if !cached_old_sorted.is_empty() {
                    if let Ok(idx) =
                        cached_old_sorted.binary_search_by_key(&slide.id, |&(id, _)| id)
                    {
                        let old_digest = cached_old_sorted[idx].1;
                        if self
                            .slide_blobs
                            .get(&old_digest)
                            .is_some_and(|old_sl| slide_canon_eq(slide, old_sl))
                        {
                            old_digest
                        } else {
                            Self::hash_slide(slide)
                        }
                    } else {
                        Self::hash_slide(slide)
                    }
                } else {
                    Self::hash_slide(slide)
                };
                new_order_pairs.push((slide.id, digest));
            }
        }

        let new_state_hash = compute_state_hash(header_digest, &new_order_pairs);

        // No-op detection: skip WAL append when deck state is identical.
        if !self.commits.is_empty() && new_state_hash == self.head_state.state_hash {
            return Ok(CommitReceipt {
                tx_id: self.head_tx_id(),
                changed_slides: 0,
                deduplicated_slides: deck.slides.len(),
                delta_bytes: 0,
                new_state_hash,
                skipped_noop: true,
            });
        }

        let mut ops: Vec<SlideDeltaOp> = Vec::new();
        let mut new_header_to_store: Option<(ContentDigest, DeckHeader)> = None;
        let mut new_slides_to_store: Vec<(ContentDigest, Slide)> = Vec::new();
        let mut staged_slide_digests: BTreeSet<ContentDigest> = BTreeSet::new();
        let mut local_dedup_hits = 0u64;

        // 1. Header delta (only clone DeckHeader & encode if changed and not already stored)
        if self.commits.is_empty() || header_digest != self.head_state.header_digest {
            let encoded_header = if self.header_blobs.contains_key(&header_digest) {
                local_dedup_hits += 1;
                None
            } else {
                let header = DeckHeader::from_deck(deck);
                let header_bytes = encode_deck_header(&header);
                new_header_to_store = Some((header_digest, header));
                Some(header_bytes)
            };
            ops.push(SlideDeltaOp::UpdateDeckHeader {
                header_digest,
                encoded_header,
            });
        }

        let mut changed_slides = 0usize;
        let mut deduplicated_slides = 0usize;

        if same_ids_and_order {
            // Fast path: in-place edits (0 BTreeMap, 0 BTreeSet, 0 reorder simulation).
            for ((slide, &(slide_id, new_digest)), &(_, old_digest)) in deck
                .slides
                .iter()
                .zip(&new_order_pairs)
                .zip(&self.head_state.slides)
            {
                if old_digest == new_digest {
                    deduplicated_slides += 1;
                } else {
                    let payload = if self.slide_blobs.contains_key(&new_digest)
                        || staged_slide_digests.contains(&new_digest)
                    {
                        local_dedup_hits += 1;
                        None
                    } else {
                        staged_slide_digests.insert(new_digest);
                        let encoded = encode_slide(slide);
                        new_slides_to_store.push((new_digest, slide.clone()));
                        Some(encoded)
                    };
                    ops.push(SlideDeltaOp::ReplaceSlide {
                        slide_id,
                        old_digest,
                        new_digest,
                        encoded_slide: payload,
                    });
                    changed_slides += 1;
                }
            }
        } else if self.commits.is_empty() {
            // Fast genesis path: all slides are new PutSlide in exact order
            ops.reserve(deck.slides.len());
            new_slides_to_store.reserve(deck.slides.len());
            for (slide, &(slide_id, new_digest)) in deck.slides.iter().zip(&new_order_pairs) {
                let payload = if self.slide_blobs.contains_key(&new_digest)
                    || staged_slide_digests.contains(&new_digest)
                {
                    local_dedup_hits += 1;
                    None
                } else {
                    staged_slide_digests.insert(new_digest);
                    let encoded = encode_slide(slide);
                    new_slides_to_store.push((new_digest, slide.clone()));
                    Some(encoded)
                };
                ops.push(SlideDeltaOp::PutSlide {
                    slide_id,
                    digest: new_digest,
                    encoded_slide: payload,
                });
                changed_slides += 1;
            }
        } else {
            // General path: reuse sorted ID vectors already built above.
            let old_sorted = &cached_old_sorted;
            let new_ids_sorted = &cached_new_ids_sorted;

            // 2. Removed slides + single-pass simulated_order construction (O(N log N), not O(N^2))
            let mut simulated_order: Vec<u64> = Vec::with_capacity(new_order_pairs.len());
            for &(old_id, old_digest) in &self.head_state.slides {
                if new_ids_sorted.binary_search(&old_id).is_err() {
                    ops.push(SlideDeltaOp::RemoveSlide {
                        slide_id: old_id,
                        old_digest,
                    });
                    changed_slides += 1;
                } else {
                    simulated_order.push(old_id);
                }
            }

            // 3. Added or replaced slides
            for (slide, &(slide_id, new_digest)) in deck.slides.iter().zip(&new_order_pairs) {
                match old_sorted
                    .binary_search_by_key(&slide_id, |&(id, _)| id)
                    .ok()
                    .map(|idx| old_sorted[idx].1)
                {
                    Some(old_digest) if old_digest == new_digest => {
                        deduplicated_slides += 1;
                    }
                    Some(old_digest) => {
                        let payload = if self.slide_blobs.contains_key(&new_digest)
                            || staged_slide_digests.contains(&new_digest)
                        {
                            local_dedup_hits += 1;
                            None
                        } else {
                            staged_slide_digests.insert(new_digest);
                            let encoded = encode_slide(slide);
                            new_slides_to_store.push((new_digest, slide.clone()));
                            Some(encoded)
                        };
                        ops.push(SlideDeltaOp::ReplaceSlide {
                            slide_id,
                            old_digest,
                            new_digest,
                            encoded_slide: payload,
                        });
                        changed_slides += 1;
                    }
                    None => {
                        let payload = if self.slide_blobs.contains_key(&new_digest)
                            || staged_slide_digests.contains(&new_digest)
                        {
                            local_dedup_hits += 1;
                            None
                        } else {
                            staged_slide_digests.insert(new_digest);
                            let encoded = encode_slide(slide);
                            new_slides_to_store.push((new_digest, slide.clone()));
                            Some(encoded)
                        };
                        ops.push(SlideDeltaOp::PutSlide {
                            slide_id,
                            digest: new_digest,
                            encoded_slide: payload,
                        });
                        simulated_order.push(slide_id);
                        changed_slides += 1;
                    }
                }
            }

            // 4. Reorder if needed
            let needs_reorder = simulated_order.len() != new_order_pairs.len()
                || simulated_order
                    .iter()
                    .zip(&new_order_pairs)
                    .any(|(&sim_id, &(tgt_id, _))| sim_id != tgt_id);
            if needs_reorder {
                let target_order: Vec<u64> =
                    new_order_pairs.iter().map(|&(id, _)| id).collect();
                ops.push(SlideDeltaOp::ReorderSlides {
                    slide_ids: target_order,
                });
            }
        }

        let parent_tx_id = self.head_tx_id();
        let parent_state_hash = self.head_state.state_hash;
        let tx_id = parent_tx_id + 1;

        let (wal_frame, record_hash) = encode_framed_commit(
            tx_id,
            timestamp_us,
            parent_tx_id,
            parent_state_hash,
            new_state_hash,
            &ops,
        )?;
        let delta_bytes = wal_frame.len();

        // Commit blobs and record atomically.
        self.dedup_hits += local_dedup_hits;
        if let Some((d, hdr)) = new_header_to_store {
            self.header_blobs.insert(d, Arc::new(hdr));
        }
        for (d, sl) in new_slides_to_store {
            self.slide_blobs.insert(d, Arc::new(sl));
        }

        let record = JournalCommitRecord {
            tx_id,
            timestamp_us,
            parent_tx_id,
            parent_state_hash,
            new_state_hash,
            ops,
            record_hash,
        };
        let commit_idx = self.commits.len();
        self.commits.push(record);
        self.wal_frames.push(wal_frame);
        self.head_state = MaterializedState {
            header_digest,
            slides: new_order_pairs,
            state_hash: new_state_hash,
        };
        if commit_idx % CHECKPOINT_STRIDE == 0 {
            self.checkpoints.push((commit_idx, self.head_state.clone()));
        }

        Ok(CommitReceipt {
            tx_id,
            changed_slides,
            deduplicated_slides,
            delta_bytes,
            new_state_hash,
            skipped_noop: false,
        })
    }

    /// Replay all committed deltas from genesis (`tx 1`) through head,
    /// verifying every hash-chain link and returning the reconstructed [`Deck`].
    pub fn replay_all(&self) -> Result<Deck, JournalError> {
        if self.commits.is_empty() {
            return Err(JournalError::EmptyJournal);
        }
        self.verify_chain_links(self.commits.len() - 1)?;
        self.materialize_state(&self.head_state)
    }

    /// Non-destructively reconstruct the exact historical [`Deck`] at `target_tx_id`
    /// by verifying the hash chain from tx 1 through `target_tx_id`.
    pub fn checkout_tx(&self, target_tx_id: u64) -> Result<Deck, JournalError> {
        if self.commits.is_empty() {
            return Err(JournalError::EmptyJournal);
        }
        let target_pos = self
            .find_commit_pos(target_tx_id)
            .ok_or(JournalError::UnknownTransaction(target_tx_id))?;

        self.verify_chain_links(target_pos)?;

        if target_pos + 1 == self.commits.len() {
            return self.materialize_state(&self.head_state);
        }

        let state = self.reconstruct_state_at(target_pos)?;
        self.materialize_state(&state)
    }

    /// Roll back the journal head to an earlier committed transaction `target_tx_id`,
    /// truncating subsequent transactions and returning the restored [`Deck`].
    pub fn rollback_to(&mut self, target_tx_id: u64) -> Result<Deck, JournalError> {
        if self.commits.is_empty() {
            return Err(JournalError::EmptyJournal);
        }
        let Some(target_pos) = self.find_commit_pos(target_tx_id) else {
            return Err(JournalError::InvalidRollbackTarget(target_tx_id));
        };

        self.verify_chain_links(target_pos)?;

        let state = if target_pos + 1 == self.commits.len() {
            self.head_state.clone()
        } else {
            self.reconstruct_state_at(target_pos)?
        };

        let deck = self.materialize_state(&state)?;
        self.commits.truncate(target_pos + 1);
        self.wal_frames.truncate(target_pos + 1);
        self.checkpoints.retain(|&(idx, _)| idx <= target_pos);
        self.head_state = state;
        Ok(deck)
    }

    /// Compact the journal history into a single clean baseline snapshot of the
    /// current head state, garbage-collecting unreferenced historical blobs.
    pub fn compact(&mut self, timestamp_us: u64) -> Result<CommitReceipt, JournalError> {
        if self.commits.is_empty() {
            return Err(JournalError::EmptyJournal);
        }

        let header_digest = self.head_state.header_digest;
        let header_arc = self
            .header_blobs
            .get(&header_digest)
            .map(Arc::clone)
            .ok_or(JournalError::MissingBlob)?;

        let header_bytes = encode_deck_header(&header_arc);
        let mut ops: Vec<SlideDeltaOp> = Vec::with_capacity(1 + self.head_state.slides.len());
        ops.push(SlideDeltaOp::UpdateDeckHeader {
            header_digest,
            encoded_header: Some(header_bytes),
        });

        let mut new_header_blobs: BTreeMap<ContentDigest, Arc<DeckHeader>> = BTreeMap::new();
        new_header_blobs.insert(header_digest, header_arc);

        let mut new_slide_blobs: BTreeMap<ContentDigest, Arc<Slide>> = BTreeMap::new();
        let mut local_dedup_hits = 0u64;

        for &(slide_id, digest) in &self.head_state.slides {
            let payload = if new_slide_blobs.contains_key(&digest) {
                local_dedup_hits += 1;
                None
            } else {
                let slide_arc = self
                    .slide_blobs
                    .get(&digest)
                    .map(Arc::clone)
                    .ok_or(JournalError::MissingBlob)?;
                let encoded = encode_slide(&slide_arc);
                new_slide_blobs.insert(digest, slide_arc);
                Some(encoded)
            };
            ops.push(SlideDeltaOp::PutSlide {
                slide_id,
                digest,
                encoded_slide: payload,
            });
        }

        let new_state_hash = self.head_state.state_hash;
        let tx_id = 1u64;
        let (wal_frame, record_hash) = encode_framed_commit(
            tx_id,
            timestamp_us,
            0,
            ContentDigest::ZERO,
            new_state_hash,
            &ops,
        )?;
        let delta_bytes = wal_frame.len();
        let changed_slides = self.head_state.slides.len();

        let new_head_state = MaterializedState {
            header_digest,
            slides: self.head_state.slides.clone(),
            state_hash: new_state_hash,
        };
        let record = JournalCommitRecord {
            tx_id,
            timestamp_us,
            parent_tx_id: 0,
            parent_state_hash: ContentDigest::ZERO,
            new_state_hash,
            ops,
            record_hash,
        };

        let mut checkpoints = Vec::with_capacity(1);
        checkpoints.push((0, new_head_state.clone()));

        *self = Self {
            header_blobs: new_header_blobs,
            slide_blobs: new_slide_blobs,
            commits: alloc::vec![record],
            wal_frames: alloc::vec![wal_frame],
            checkpoints,
            head_state: new_head_state,
            dedup_hits: local_dedup_hits,
        };

        Ok(CommitReceipt {
            tx_id,
            changed_slides,
            deduplicated_slides: 0,
            delta_bytes,
            new_state_hash,
            skipped_noop: false,
        })
    }

    /// Return the raw WAL frame bytes for a single committed `tx_id`
    /// (for O(delta) append-only persistence to SexOS `sexstore` / block logs).
    pub fn append_record_wal_bytes(&self, tx_id: u64) -> Option<&[u8]> {
        let pos = self.find_commit_pos(tx_id)?;
        self.wal_frames.get(pos).map(|v| v.as_slice())
    }

    /// Serialize the full append-only WAL (`BCOWJRNL` header + all framed commit records).
    pub fn to_wal_bytes(&self) -> Vec<u8> {
        let total = WAL_HEADER_LEN + self.wal_frames.iter().map(|f| f.len()).sum::<usize>();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&WAL_MAGIC);
        out.extend_from_slice(&WAL_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for frame in &self.wal_frames {
            out.extend_from_slice(frame);
        }
        out
    }

    /// Strictly replay a WAL byte stream, rejecting any corruption, trailing
    /// garbage, checksum mismatch, or hash-chain violation.
    pub fn replay_wal_strict(bytes: &[u8]) -> Result<Self, JournalError> {
        let (journal, report) = Self::parse_wal(bytes, false)?;
        if report.torn_tail_discarded {
            return Err(JournalError::CorruptRecord);
        }
        Ok(journal)
    }

    /// Crash-safe WAL recovery: replays every intact hash-chained commit and
    /// cleanly discards a partially written / torn tail record (e.g. from power
    /// loss during append), while still rejecting mid-log corruption or hash
    /// chain mismatches.
    pub fn recover_from_wal(bytes: &[u8]) -> Result<(Self, RecoveryReport), JournalError> {
        Self::parse_wal(bytes, true)
    }

    fn find_commit_pos(&self, tx_id: u64) -> Option<usize> {
        if tx_id > 0 {
            let guess = (tx_id - 1) as usize;
            if let Some(c) = self.commits.get(guess) {
                if c.tx_id == tx_id {
                    return Some(guess);
                }
            }
        }
        self.commits.binary_search_by_key(&tx_id, |c| c.tx_id).ok()
    }

    fn verify_chain_links(&self, up_to_pos: usize) -> Result<(), JournalError> {
        let mut expected_parent_tx = 0u64;
        let mut expected_parent_hash = ContentDigest::ZERO;
        for rec in &self.commits[..=up_to_pos] {
            if rec.parent_tx_id != expected_parent_tx
                || rec.parent_state_hash != expected_parent_hash
            {
                return Err(JournalError::ChainMismatch { tx_id: rec.tx_id });
            }
            expected_parent_tx = rec.tx_id;
            expected_parent_hash = rec.new_state_hash;
        }
        Ok(())
    }

    fn reconstruct_state_at(&self, target_pos: usize) -> Result<MaterializedState, JournalError> {
        // Start from nearest checkpoint <= target_pos to bound replay work to < CHECKPOINT_STRIDE commits.
        let (mut state, start_pos) = match self
            .checkpoints
            .iter()
            .rev()
            .find(|&&(idx, _)| idx <= target_pos)
        {
            Some((idx, ckpt)) => (ckpt.clone(), *idx + 1),
            None => (MaterializedState::empty(), 0),
        };

        if start_pos > target_pos {
            return Ok(state);
        }

        let mut slide_pos: BTreeMap<u64, usize> = BTreeMap::new();
        for (i, &(id, _)) in state.slides.iter().enumerate() {
            slide_pos.insert(id, i);
        }

        for rec in &self.commits[start_pos..=target_pos] {
            apply_ops_readonly(
                &mut state,
                &mut slide_pos,
                &rec.ops,
                &self.header_blobs,
                &self.slide_blobs,
            )?;
            if state.state_hash != rec.new_state_hash {
                return Err(JournalError::ChainMismatch { tx_id: rec.tx_id });
            }
        }
        Ok(state)
    }

    fn parse_wal(
        bytes: &[u8],
        tolerate_torn_tail: bool,
    ) -> Result<(Self, RecoveryReport), JournalError> {
        if bytes.len() < WAL_HEADER_LEN {
            return Err(JournalError::InvalidWalHeader);
        }
        if bytes[0..8] != WAL_MAGIC {
            return Err(JournalError::InvalidWalHeader);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != WAL_VERSION {
            return Err(JournalError::InvalidWalHeader);
        }

        let mut journal = Self::new();
        let mut slide_pos: BTreeMap<u64, usize> = BTreeMap::new();
        let mut offset = WAL_HEADER_LEN;
        let mut expected_parent_tx = 0u64;
        let mut expected_parent_hash = ContentDigest::ZERO;

        while offset < bytes.len() {
            let remaining = bytes.len() - offset;
            if remaining < WAL_FRAME_HEADER_LEN {
                if tolerate_torn_tail {
                    let report = RecoveryReport {
                        recovered_tx_id: journal.head_tx_id(),
                        valid_records: journal.commits.len(),
                        truncated_tail_bytes: remaining,
                        torn_tail_discarded: true,
                    };
                    return Ok((journal, report));
                }
                return Err(JournalError::CorruptRecord);
            }

            let frame_magic = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            let frame_tx_id = u64::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
                bytes[offset + 8],
                bytes[offset + 9],
                bytes[offset + 10],
                bytes[offset + 11],
            ]);
            let payload_len = u32::from_le_bytes([
                bytes[offset + 12],
                bytes[offset + 13],
                bytes[offset + 14],
                bytes[offset + 15],
            ]) as usize;

            if frame_magic != WAL_FRAME_MAGIC {
                if tolerate_torn_tail && !contains_later_frame_magic(&bytes[offset + 4..]) {
                    let report = RecoveryReport {
                        recovered_tx_id: journal.head_tx_id(),
                        valid_records: journal.commits.len(),
                        truncated_tail_bytes: remaining,
                        torn_tail_discarded: true,
                    };
                    return Ok((journal, report));
                }
                return Err(JournalError::CorruptRecord);
            }

            let Some(frame_total) = WAL_FRAME_HEADER_LEN
                .checked_add(payload_len)
                .and_then(|n| n.checked_add(WAL_FRAME_TRAILER_LEN))
            else {
                if tolerate_torn_tail {
                    let report = RecoveryReport {
                        recovered_tx_id: journal.head_tx_id(),
                        valid_records: journal.commits.len(),
                        truncated_tail_bytes: remaining,
                        torn_tail_discarded: true,
                    };
                    return Ok((journal, report));
                }
                return Err(JournalError::CorruptRecord);
            };

            if frame_total > remaining {
                if tolerate_torn_tail {
                    let report = RecoveryReport {
                        recovered_tx_id: journal.head_tx_id(),
                        valid_records: journal.commits.len(),
                        truncated_tail_bytes: remaining,
                        torn_tail_discarded: true,
                    };
                    return Ok((journal, report));
                }
                return Err(JournalError::CorruptRecord);
            }

            let is_last_frame = offset + frame_total == bytes.len();
            let payload_start = offset + WAL_FRAME_HEADER_LEN;
            let payload_end = payload_start + payload_len;
            let payload = &bytes[payload_start..payload_end];

            let mut stored_b3 = [0u8; 32];
            stored_b3.copy_from_slice(&bytes[payload_end..payload_end + 32]);
            let stored_fnv = u64::from_le_bytes([
                bytes[payload_end + 32],
                bytes[payload_end + 33],
                bytes[payload_end + 34],
                bytes[payload_end + 35],
                bytes[payload_end + 36],
                bytes[payload_end + 37],
                bytes[payload_end + 38],
                bytes[payload_end + 39],
            ]);
            let sentinel = u32::from_le_bytes([
                bytes[payload_end + 40],
                bytes[payload_end + 41],
                bytes[payload_end + 42],
                bytes[payload_end + 43],
            ]);

            let computed_hash = ContentDigest::hash_bytes(payload);
            let stored_hash = ContentDigest {
                blake3: stored_b3,
                fnv64: stored_fnv,
            };

            if sentinel != WAL_COMMIT_SENTINEL || computed_hash != stored_hash {
                if tolerate_torn_tail && is_last_frame {
                    let report = RecoveryReport {
                        recovered_tx_id: journal.head_tx_id(),
                        valid_records: journal.commits.len(),
                        truncated_tail_bytes: remaining,
                        torn_tail_discarded: true,
                    };
                    return Ok((journal, report));
                }
                return Err(JournalError::ChecksumMismatch { tx_id: frame_tx_id });
            }

            let record = decode_commit_payload(payload, stored_hash)?;
            if record.tx_id != frame_tx_id {
                return Err(JournalError::CorruptRecord);
            }
            if record.parent_tx_id != expected_parent_tx
                || record.parent_state_hash != expected_parent_hash
            {
                return Err(JournalError::ChainMismatch { tx_id: record.tx_id });
            }

            // Apply delta operations in-place (on error, `journal` is dropped).
            apply_ops_mut(
                &mut journal.head_state,
                &mut slide_pos,
                &record.ops,
                &mut journal.header_blobs,
                &mut journal.slide_blobs,
                &mut journal.dedup_hits,
            )?;
            if journal.head_state.state_hash != record.new_state_hash {
                return Err(JournalError::ChainMismatch { tx_id: record.tx_id });
            }

            let raw_frame = bytes[offset..offset + frame_total].to_vec();
            expected_parent_tx = record.tx_id;
            expected_parent_hash = record.new_state_hash;
            let commit_idx = journal.commits.len();
            journal.commits.push(record);
            journal.wal_frames.push(raw_frame);
            if commit_idx % CHECKPOINT_STRIDE == 0 {
                journal
                    .checkpoints
                    .push((commit_idx, journal.head_state.clone()));
            }
            offset += frame_total;
        }

        let report = RecoveryReport {
            recovered_tx_id: journal.head_tx_id(),
            valid_records: journal.commits.len(),
            truncated_tail_bytes: 0,
            torn_tail_discarded: false,
        };
        Ok((journal, report))
    }

    fn materialize_state(&self, state: &MaterializedState) -> Result<Deck, JournalError> {
        let header = self
            .header_blobs
            .get(&state.header_digest)
            .ok_or(JournalError::MissingBlob)?;
        let mut deck = Deck::new(header.aspect_ratio).with_theme(header.theme.clone());
        deck.metadata = header.metadata.clone();
        deck.slides.reserve(state.slides.len());
        for &(_, digest) in &state.slides {
            let slide = self
                .slide_blobs
                .get(&digest)
                .ok_or(JournalError::MissingBlob)?;
            deck.insert_slide(deck.slides.len(), (**slide).clone());
        }
        Ok(deck)
    }
}

impl Default for CoWSlideJournal {
    fn default() -> Self {
        Self::new()
    }
}

fn hash_deck_header_ref(deck: &Deck) -> ContentDigest {
    let mut w = DigestWriter::new();
    write_deck_header_parts(&mut w, &deck.metadata, deck.aspect_ratio, &deck.theme);
    w.finalize()
}

/// Returns `true` only when `hdr` and `deck`'s header fields are guaranteed to produce
/// byte-identical `encode_deck_header` output (`write_f32` canonicalizes `-0.0` -> `+0.0`,
/// and `NaN != NaN` forces fallback to hashing).
#[inline]
fn header_canon_eq(hdr: &DeckHeader, deck: &Deck) -> bool {
    hdr.aspect_ratio == deck.aspect_ratio
        && hdr.metadata == deck.metadata
        && hdr.theme == deck.theme
}

#[inline]
fn chart_data_bits_eq(a: &crate::chart::ChartData, b: &crate::chart::ChartData) -> bool {
    a.series.len() == b.series.len()
        && a.series.iter().zip(&b.series).all(|(sa, sb)| {
            sa.values.len() == sb.values.len()
                && sa.x_values.len() == sb.x_values.len()
                && sa
                    .values
                    .iter()
                    .zip(&sb.values)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && sa
                    .x_values
                    .iter()
                    .zip(&sb.x_values)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        })
}

/// Returns `true` only when `a` and `b` are guaranteed to produce byte-identical
/// `encode_slide` output (including bit-exact `f64` values in charts).
fn slide_canon_eq(a: &Slide, b: &Slide) -> bool {
    if a != b {
        return false;
    }
    for (ea, eb) in a.elements.iter().zip(&b.elements) {
        if let (SlideElement::Chart(ca), SlideElement::Chart(cb)) = (ea, eb) {
            if !chart_data_bits_eq(&ca.data, &cb.data) {
                return false;
            }
            if let (Some(sa), Some(sb)) = (&ca.source, &cb.source) {
                if !chart_data_bits_eq(&sa.data, &sb.data) {
                    return false;
                }
            }
        }
    }
    true
}

fn contains_later_frame_magic(haystack: &[u8]) -> bool {
    let needle = WAL_FRAME_MAGIC.to_le_bytes();
    if haystack.len() < 4 {
        return false;
    }
    haystack.windows(4).any(|w| w == needle)
}

#[inline]
fn hash_state_prefix(
    b3: &mut Blake3Hasher,
    fnv: &mut Fnv1a64Hasher,
    header_digest: ContentDigest,
    slide_count: u32,
) {
    let domain = b"burlesque.cow.state.v1";
    b3.update(domain);
    fnv.update(domain);

    let hb = header_digest.to_bytes();
    b3.update(&hb);
    fnv.update(&hb);

    let count = slide_count.to_le_bytes();
    b3.update(&count);
    fnv.update(&count);
}

fn compute_state_hash(
    header_digest: ContentDigest,
    slides: &[(u64, ContentDigest)],
) -> ContentDigest {
    let mut b3 = Blake3Hasher::new();
    let mut fnv = Fnv1a64Hasher::new();

    hash_state_prefix(&mut b3, &mut fnv, header_digest, slides.len() as u32);

    for &(slide_id, digest) in slides {
        let idb = slide_id.to_le_bytes();
        let db = digest.to_bytes();
        b3.update(&idb);
        b3.update(&db);
        fnv.update(&idb);
        fnv.update(&db);
    }

    ContentDigest {
        blake3: b3.finalize(),
        fnv64: fnv.finalize(),
    }
}

fn apply_ops_readonly(
    state: &mut MaterializedState,
    slide_pos: &mut BTreeMap<u64, usize>,
    ops: &[SlideDeltaOp],
    header_blobs: &BTreeMap<ContentDigest, Arc<DeckHeader>>,
    slide_blobs: &BTreeMap<ContentDigest, Arc<Slide>>,
) -> Result<(), JournalError> {
    for op in ops {
        match op {
            SlideDeltaOp::UpdateDeckHeader { header_digest, .. } => {
                if !header_blobs.contains_key(header_digest) {
                    return Err(JournalError::MissingBlob);
                }
                state.header_digest = *header_digest;
            }
            SlideDeltaOp::PutSlide {
                slide_id, digest, ..
            } => {
                if !slide_blobs.contains_key(digest) {
                    return Err(JournalError::MissingBlob);
                }
                if slide_pos.contains_key(slide_id) {
                    return Err(JournalError::CorruptRecord);
                }
                let idx = state.slides.len();
                state.slides.push((*slide_id, *digest));
                slide_pos.insert(*slide_id, idx);
            }
            SlideDeltaOp::ReplaceSlide {
                slide_id,
                old_digest,
                new_digest,
                ..
            } => {
                if !slide_blobs.contains_key(new_digest) {
                    return Err(JournalError::MissingBlob);
                }
                let &idx = slide_pos.get(slide_id).ok_or(JournalError::CorruptRecord)?;
                let entry = &mut state.slides[idx];
                if entry.1 != *old_digest {
                    return Err(JournalError::ContentDigestMismatch);
                }
                entry.1 = *new_digest;
            }
            SlideDeltaOp::RemoveSlide {
                slide_id,
                old_digest,
            } => {
                let pos = slide_pos
                    .remove(slide_id)
                    .ok_or(JournalError::CorruptRecord)?;
                if state.slides[pos].1 != *old_digest {
                    return Err(JournalError::ContentDigestMismatch);
                }
                state.slides.remove(pos);
                for (i, &(id, _)) in state.slides.iter().enumerate().skip(pos) {
                    slide_pos.insert(id, i);
                }
            }
            SlideDeltaOp::ReorderSlides { slide_ids } => {
                if slide_ids.len() != state.slides.len() {
                    return Err(JournalError::CorruptRecord);
                }
                let mut reordered = Vec::with_capacity(slide_ids.len());
                let mut new_pos: BTreeMap<u64, usize> = BTreeMap::new();
                for (new_idx, &id) in slide_ids.iter().enumerate() {
                    let old_idx = slide_pos
                        .remove(&id)
                        .ok_or(JournalError::CorruptRecord)?;
                    reordered.push((id, state.slides[old_idx].1));
                    new_pos.insert(id, new_idx);
                }
                state.slides = reordered;
                *slide_pos = new_pos;
            }
        }
    }
    state.state_hash = compute_state_hash(state.header_digest, &state.slides);
    Ok(())
}

fn apply_ops_mut(
    state: &mut MaterializedState,
    slide_pos: &mut BTreeMap<u64, usize>,
    ops: &[SlideDeltaOp],
    header_blobs: &mut BTreeMap<ContentDigest, Arc<DeckHeader>>,
    slide_blobs: &mut BTreeMap<ContentDigest, Arc<Slide>>,
    dedup_hits: &mut u64,
) -> Result<(), JournalError> {
    for op in ops {
        match op {
            SlideDeltaOp::UpdateDeckHeader {
                header_digest,
                encoded_header,
            } => {
                if let Some(bytes) = encoded_header {
                    if ContentDigest::hash_bytes(bytes) != *header_digest {
                        return Err(JournalError::ContentDigestMismatch);
                    }
                    let hdr = decode_deck_header(bytes)?;
                    header_blobs.insert(*header_digest, Arc::new(hdr));
                } else if header_blobs.contains_key(header_digest) {
                    *dedup_hits += 1;
                } else {
                    return Err(JournalError::MissingBlob);
                }
                state.header_digest = *header_digest;
            }
            SlideDeltaOp::PutSlide {
                slide_id,
                digest,
                encoded_slide,
            } => {
                if let Some(bytes) = encoded_slide {
                    if ContentDigest::hash_bytes(bytes) != *digest {
                        return Err(JournalError::ContentDigestMismatch);
                    }
                    let slide = decode_slide(bytes)?;
                    slide_blobs.insert(*digest, Arc::new(slide));
                } else if slide_blobs.contains_key(digest) {
                    *dedup_hits += 1;
                } else {
                    return Err(JournalError::MissingBlob);
                }
                if slide_pos.contains_key(slide_id) {
                    return Err(JournalError::CorruptRecord);
                }
                let idx = state.slides.len();
                state.slides.push((*slide_id, *digest));
                slide_pos.insert(*slide_id, idx);
            }
            SlideDeltaOp::ReplaceSlide {
                slide_id,
                old_digest,
                new_digest,
                encoded_slide,
            } => {
                if let Some(bytes) = encoded_slide {
                    if ContentDigest::hash_bytes(bytes) != *new_digest {
                        return Err(JournalError::ContentDigestMismatch);
                    }
                    let slide = decode_slide(bytes)?;
                    slide_blobs.insert(*new_digest, Arc::new(slide));
                } else if slide_blobs.contains_key(new_digest) {
                    *dedup_hits += 1;
                } else {
                    return Err(JournalError::MissingBlob);
                }
                let &idx = slide_pos.get(slide_id).ok_or(JournalError::CorruptRecord)?;
                let entry = &mut state.slides[idx];
                if entry.1 != *old_digest {
                    return Err(JournalError::ContentDigestMismatch);
                }
                entry.1 = *new_digest;
            }
            SlideDeltaOp::RemoveSlide {
                slide_id,
                old_digest,
            } => {
                let pos = slide_pos
                    .remove(slide_id)
                    .ok_or(JournalError::CorruptRecord)?;
                if state.slides[pos].1 != *old_digest {
                    return Err(JournalError::ContentDigestMismatch);
                }
                state.slides.remove(pos);
                for (i, &(id, _)) in state.slides.iter().enumerate().skip(pos) {
                    slide_pos.insert(id, i);
                }
            }
            SlideDeltaOp::ReorderSlides { slide_ids } => {
                if slide_ids.len() != state.slides.len() {
                    return Err(JournalError::CorruptRecord);
                }
                let mut reordered = Vec::with_capacity(slide_ids.len());
                let mut new_pos: BTreeMap<u64, usize> = BTreeMap::new();
                for (new_idx, &id) in slide_ids.iter().enumerate() {
                    let old_idx = slide_pos
                        .remove(&id)
                        .ok_or(JournalError::CorruptRecord)?;
                    reordered.push((id, state.slides[old_idx].1));
                    new_pos.insert(id, new_idx);
                }
                state.slides = reordered;
                *slide_pos = new_pos;
            }
        }
    }
    state.state_hash = compute_state_hash(state.header_digest, &state.slides);
    Ok(())
}

// ============================================================================
// WAL frame & canonical binary codec (100% safe `#![no_std]` + `alloc`)
// ============================================================================

fn estimate_commit_payload_len(ops: &[SlideDeltaOp]) -> usize {
    let mut len = 8 + 8 + 8 + 40 + 40 + 4;
    for op in ops {
        len += match op {
            SlideDeltaOp::UpdateDeckHeader { encoded_header, .. } => {
                1 + 40 + 1 + encoded_header.as_ref().map_or(0, |b| 4 + b.len())
            }
            SlideDeltaOp::PutSlide { encoded_slide, .. } => {
                1 + 8 + 40 + 1 + encoded_slide.as_ref().map_or(0, |b| 4 + b.len())
            }
            SlideDeltaOp::ReplaceSlide { encoded_slide, .. } => {
                1 + 8 + 40 + 40 + 1 + encoded_slide.as_ref().map_or(0, |b| 4 + b.len())
            }
            SlideDeltaOp::RemoveSlide { .. } => 1 + 8 + 40,
            SlideDeltaOp::ReorderSlides { slide_ids } => 1 + 4 + slide_ids.len() * 8,
        };
    }
    len
}

/// Encode a WAL commit record directly into a single framed buffer (header + payload + trailer),
/// avoiding a redundant payload copy.
fn encode_framed_commit(
    tx_id: u64,
    timestamp_us: u64,
    parent_tx_id: u64,
    parent_state_hash: ContentDigest,
    new_state_hash: ContentDigest,
    ops: &[SlideDeltaOp],
) -> Result<(Vec<u8>, ContentDigest), JournalError> {
    let est_payload = estimate_commit_payload_len(ops);
    let mut w =
        BinWriter::with_capacity(WAL_FRAME_HEADER_LEN + est_payload + WAL_FRAME_TRAILER_LEN);
    // Write 16-byte WAL frame header with placeholder payload_len
    w.write_u32(WAL_FRAME_MAGIC);
    w.write_u64(tx_id);
    w.write_u32(0); // backfilled below

    // Write payload
    w.write_u64(tx_id);
    w.write_u64(timestamp_us);
    w.write_u64(parent_tx_id);
    w.write_digest(parent_state_hash);
    w.write_digest(new_state_hash);
    w.write_u32(ops.len() as u32);
    for op in ops {
        match op {
            SlideDeltaOp::UpdateDeckHeader {
                header_digest,
                encoded_header,
            } => {
                w.write_u8(0);
                w.write_digest(*header_digest);
                w.write_opt_bytes(encoded_header.as_deref());
            }
            SlideDeltaOp::PutSlide {
                slide_id,
                digest,
                encoded_slide,
            } => {
                w.write_u8(1);
                w.write_u64(*slide_id);
                w.write_digest(*digest);
                w.write_opt_bytes(encoded_slide.as_deref());
            }
            SlideDeltaOp::ReplaceSlide {
                slide_id,
                old_digest,
                new_digest,
                encoded_slide,
            } => {
                w.write_u8(2);
                w.write_u64(*slide_id);
                w.write_digest(*old_digest);
                w.write_digest(*new_digest);
                w.write_opt_bytes(encoded_slide.as_deref());
            }
            SlideDeltaOp::RemoveSlide {
                slide_id,
                old_digest,
            } => {
                w.write_u8(3);
                w.write_u64(*slide_id);
                w.write_digest(*old_digest);
            }
            SlideDeltaOp::ReorderSlides { slide_ids } => {
                w.write_u8(4);
                w.write_u32(slide_ids.len() as u32);
                for &id in slide_ids {
                    w.write_u64(id);
                }
            }
        }
    }

    let mut frame = w.into_bytes();
    let payload_len = frame.len() - WAL_FRAME_HEADER_LEN;
    let payload_len_u32 = u32::try_from(payload_len).map_err(|_| JournalError::CorruptRecord)?;
    frame[12..16].copy_from_slice(&payload_len_u32.to_le_bytes());

    let record_hash = ContentDigest::hash_bytes(&frame[WAL_FRAME_HEADER_LEN..]);
    frame.extend_from_slice(&record_hash.blake3);
    frame.extend_from_slice(&record_hash.fnv64.to_le_bytes());
    frame.extend_from_slice(&WAL_COMMIT_SENTINEL.to_le_bytes());
    Ok((frame, record_hash))
}

fn decode_commit_payload(
    bytes: &[u8],
    record_hash: ContentDigest,
) -> Result<JournalCommitRecord, JournalError> {
    let mut r = BinReader::new(bytes);
    let tx_id = r.read_u64()?;
    let timestamp_us = r.read_u64()?;
    let parent_tx_id = r.read_u64()?;
    let parent_state_hash = r.read_digest()?;
    let new_state_hash = r.read_digest()?;
    let op_count = r.read_len()?;
    let mut ops = Vec::with_capacity(op_count.min(256));
    for _ in 0..op_count {
        let tag = r.read_u8()?;
        let op = match tag {
            0 => SlideDeltaOp::UpdateDeckHeader {
                header_digest: r.read_digest()?,
                encoded_header: r.read_opt_bytes()?,
            },
            1 => SlideDeltaOp::PutSlide {
                slide_id: r.read_u64()?,
                digest: r.read_digest()?,
                encoded_slide: r.read_opt_bytes()?,
            },
            2 => SlideDeltaOp::ReplaceSlide {
                slide_id: r.read_u64()?,
                old_digest: r.read_digest()?,
                new_digest: r.read_digest()?,
                encoded_slide: r.read_opt_bytes()?,
            },
            3 => SlideDeltaOp::RemoveSlide {
                slide_id: r.read_u64()?,
                old_digest: r.read_digest()?,
            },
            4 => {
                let n = r.read_len()?;
                let byte_len = n.checked_mul(8).ok_or(JournalError::CorruptRecord)?;
                let raw = r.take(byte_len)?;
                let mut slide_ids = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(8) {
                    slide_ids.push(u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
                SlideDeltaOp::ReorderSlides { slide_ids }
            }
            _ => return Err(JournalError::CorruptRecord),
        };
        ops.push(op);
    }
    if !r.is_eof() {
        return Err(JournalError::CorruptRecord);
    }
    Ok(JournalCommitRecord {
        tx_id,
        timestamp_us,
        parent_tx_id,
        parent_state_hash,
        new_state_hash,
        ops,
        record_hash,
    })
}

fn write_deck_header_parts<S: BinSink>(
    w: &mut S,
    metadata: &Metadata,
    aspect_ratio: AspectRatio,
    theme: &Theme,
) {
    w.write_str(&metadata.title);
    w.write_str(&metadata.author);
    w.write_str(&metadata.date);
    w.write_str(&metadata.description);

    match aspect_ratio {
        AspectRatio::Ratio16x9 => w.write_u8(0),
        AspectRatio::Ratio16x10 => w.write_u8(1),
        AspectRatio::Ratio4x3 => w.write_u8(2),
        AspectRatio::Custom { width, height } => {
            w.write_u8(3);
            w.write_f32(width);
            w.write_f32(height);
        }
    }

    w.write_str(&theme.name);
    let pal = &theme.palette;
    w.write_color(pal.background);
    w.write_color(pal.foreground);
    w.write_color(pal.primary_accent);
    w.write_color(pal.secondary_accent);
    w.write_color(pal.muted);
    w.write_color(pal.surface);
    w.write_color(pal.border);

    let ty = &theme.typography;
    w.write_str(ty.title_font);
    w.write_str(ty.body_font);
    w.write_str(ty.code_font);
    w.write_f32(ty.title_size);
    w.write_f32(ty.subtitle_size);
    w.write_f32(ty.heading_size);
    w.write_f32(ty.body_size);
    w.write_f32(ty.code_size);
    w.write_f32(ty.caption_size);

    w.write_bool(theme.show_master_chrome);
}

/// Canonical binary encoder for [`DeckHeader`].
pub fn encode_deck_header(header: &DeckHeader) -> Vec<u8> {
    let est = 128
        + header.metadata.title.len()
        + header.metadata.author.len()
        + header.metadata.date.len()
        + header.metadata.description.len()
        + header.theme.name.len()
        + header.theme.typography.title_font.len()
        + header.theme.typography.body_font.len()
        + header.theme.typography.code_font.len();
    let mut w = BinWriter::with_capacity(est);
    write_deck_header_parts(&mut w, &header.metadata, header.aspect_ratio, &header.theme);
    w.into_bytes()
}

/// Canonical binary decoder for [`DeckHeader`].
pub fn decode_deck_header(bytes: &[u8]) -> Result<DeckHeader, JournalError> {
    let mut r = BinReader::new(bytes);
    let metadata = Metadata {
        title: r.read_string()?,
        author: r.read_string()?,
        date: r.read_string()?,
        description: r.read_string()?,
    };
    let aspect_ratio = match r.read_u8()? {
        0 => AspectRatio::Ratio16x9,
        1 => AspectRatio::Ratio16x10,
        2 => AspectRatio::Ratio4x3,
        3 => AspectRatio::Custom {
            width: r.read_f32()?,
            height: r.read_f32()?,
        },
        _ => return Err(JournalError::CorruptRecord),
    };
    let theme_name = r.read_string()?;
    let palette = Palette {
        background: r.read_color()?,
        foreground: r.read_color()?,
        primary_accent: r.read_color()?,
        secondary_accent: r.read_color()?,
        muted: r.read_color()?,
        surface: r.read_color()?,
        border: r.read_color()?,
    };
    let title_font = intern_static_font(r.read_str_ref()?, "Geist Sans");
    let body_font = intern_static_font(r.read_str_ref()?, "Geist Sans");
    let code_font = intern_static_font(r.read_str_ref()?, "Geist Mono");
    let typography = Typography {
        title_font,
        body_font,
        code_font,
        title_size: r.read_f32()?,
        subtitle_size: r.read_f32()?,
        heading_size: r.read_f32()?,
        body_size: r.read_f32()?,
        code_size: r.read_f32()?,
        caption_size: r.read_f32()?,
    };
    let show_master_chrome = r.read_bool()?;
    if !r.is_eof() {
        return Err(JournalError::CorruptRecord);
    }
    Ok(DeckHeader {
        metadata,
        aspect_ratio,
        theme: Theme {
            name: theme_name,
            palette,
            typography,
            show_master_chrome,
        },
    })
}

fn intern_static_font(name: &str, fallback: &'static str) -> &'static str {
    match name {
        "Geist Sans" => "Geist Sans",
        "Geist Mono" => "Geist Mono",
        "Geist Serif" => "Geist Serif",
        "Inter" => "Inter",
        "JetBrains Mono" => "JetBrains Mono",
        _ => fallback,
    }
}

fn estimate_slide_encoded_len(slide: &Slide) -> usize {
    let mut len = 64
        + slide.title.len()
        + slide.speaker_notes.len()
        + slide.notes.len()
        + slide.builds.len() * 24
        + slide.element_meta.len() * 32
        + slide.build_delays.len() * 8;
    for elem in &slide.elements {
        len += match elem {
            SlideElement::TextBox(tb) => {
                let mut t = 32;
                for p in &tb.paragraphs {
                    t += 16;
                    for run in &p.runs {
                        t += 20 + run.text.len();
                    }
                }
                t
            }
            SlideElement::Shape(_) => 48,
            SlideElement::Image(img) => {
                36 + img.data.len()
                    + img
                        .decoded
                        .as_ref()
                        .map_or(0, |d| 12 + d.pixels.len().saturating_mul(4))
            }
            SlideElement::Table(t) => {
                let mut sz = 48;
                for row in &t.cells {
                    sz += 4;
                    for cell in row {
                        sz += 16 + cell.text.len();
                    }
                }
                sz
            }
            SlideElement::Code(c) => 48 + c.code.len(),
            SlideElement::Chart(c) => {
                64 + c.source.as_ref().map_or(0, |s| {
                    s.xml.len() + s.workbook.as_ref().map_or(0, |w| w.len())
                }) + c
                    .data
                    .series
                    .iter()
                    .map(|s| 16 + s.name.len() + (s.values.len() + s.x_values.len()) * 8)
                    .sum::<usize>()
            }
        };
    }
    len
}

fn write_slide_fields<S: BinSink>(w: &mut S, slide: &Slide) {
    w.write_u64(slide.id);
    w.write_str(&slide.title);
    w.write_u8(encode_layout(slide.layout));

    w.write_u32(slide.elements.len() as u32);
    for elem in &slide.elements {
        encode_element(w, elem);
    }

    w.write_str(&slide.speaker_notes);
    w.write_str(&slide.notes);
    w.write_u8(encode_transition(slide.transition));
    w.write_u32(slide.transition_duration_ms);
    w.write_bool(slide.hidden);

    match slide.background_override {
        None => w.write_u8(0),
        Some(Background::Solid(c)) => {
            w.write_u8(1);
            w.write_color(c);
        }
        Some(Background::Gradient(c0, c1)) => {
            w.write_u8(2);
            w.write_color(c0);
            w.write_color(c1);
        }
    }

    w.write_u32(slide.builds.len() as u32);
    for b in &slide.builds {
        w.write_u32(b.element_index as u32);
        match b.paragraph_index {
            None => w.write_u8(0),
            Some(p) => {
                w.write_u8(1);
                w.write_u32(p as u32);
            }
        }
        w.write_u8(encode_build_effect(b.effect));
        w.write_u32(b.duration_ms);
        match b.trigger {
            BuildTrigger::OnClick => w.write_u8(0),
            BuildTrigger::AfterPrevious { delay_ms } => {
                w.write_u8(1);
                w.write_u32(delay_ms);
            }
            BuildTrigger::WithPrevious => w.write_u8(2),
        }
        match b.rehearsed_delay_ms {
            None => w.write_u8(0),
            Some(d) => {
                w.write_u8(1);
                w.write_u32(d);
            }
        }
    }

    match slide.rehearsed_dwell_ms {
        None => w.write_u8(0),
        Some(d) => {
            w.write_u8(1);
            w.write_u32(d);
        }
    }

    w.write_u32(slide.element_meta.len() as u32);
    for (&idx, meta) in &slide.element_meta {
        w.write_u32(idx as u32);
        w.write_opt_str(meta.element_id.as_deref());
        w.write_opt_str(meta.morph_key.as_deref());
        w.write_f32(meta.rotation_deg);
        w.write_f32(meta.opacity);
    }

    w.write_u32(slide.build_delays.len() as u32);
    for (&idx, &delay) in &slide.build_delays {
        w.write_u32(idx as u32);
        w.write_u32(delay);
    }
}

/// Canonical deterministic binary encoder for a single [`Slide`].
pub fn encode_slide(slide: &Slide) -> Vec<u8> {
    let mut w = BinWriter::with_capacity(estimate_slide_encoded_len(slide));
    write_slide_fields(&mut w, slide);
    w.into_bytes()
}

/// Canonical binary decoder for a single [`Slide`].
pub fn decode_slide(bytes: &[u8]) -> Result<Slide, JournalError> {
    let mut r = BinReader::new(bytes);
    let id = r.read_u64()?;
    let title = r.read_string()?;
    let layout = decode_layout(r.read_u8()?)?;

    let elem_count = r.read_len()?;
    let mut elements = Vec::with_capacity(elem_count.min(256));
    for _ in 0..elem_count {
        elements.push(decode_element(&mut r)?);
    }

    let speaker_notes = r.read_string()?;
    let notes = r.read_string()?;
    let transition = decode_transition(r.read_u8()?)?;
    let transition_duration_ms = r.read_u32()?;
    let hidden = r.read_bool()?;

    let background_override = match r.read_u8()? {
        0 => None,
        1 => Some(Background::Solid(r.read_color()?)),
        2 => Some(Background::Gradient(r.read_color()?, r.read_color()?)),
        _ => return Err(JournalError::CorruptRecord),
    };

    let build_count = r.read_len()?;
    let mut builds = Vec::with_capacity(build_count.min(128));
    for _ in 0..build_count {
        let element_index = r.read_u32()? as usize;
        let paragraph_index = match r.read_u8()? {
            0 => None,
            1 => Some(r.read_u32()? as usize),
            _ => return Err(JournalError::CorruptRecord),
        };
        let effect = decode_build_effect(r.read_u8()?)?;
        let duration_ms = r.read_u32()?;
        let trigger = match r.read_u8()? {
            0 => BuildTrigger::OnClick,
            1 => BuildTrigger::AfterPrevious {
                delay_ms: r.read_u32()?,
            },
            2 => BuildTrigger::WithPrevious,
            _ => return Err(JournalError::CorruptRecord),
        };
        let rehearsed_delay_ms = match r.read_u8()? {
            0 => None,
            1 => Some(r.read_u32()?),
            _ => return Err(JournalError::CorruptRecord),
        };
        builds.push(BuildStep {
            element_index,
            paragraph_index,
            effect,
            duration_ms,
            trigger,
            rehearsed_delay_ms,
        });
    }

    let rehearsed_dwell_ms = match r.read_u8()? {
        0 => None,
        1 => Some(r.read_u32()?),
        _ => return Err(JournalError::CorruptRecord),
    };

    let meta_count = r.read_len()?;
    let mut element_meta = BTreeMap::new();
    for _ in 0..meta_count {
        let idx = r.read_u32()? as usize;
        let element_id = r.read_opt_string()?;
        let morph_key = r.read_opt_string()?;
        let rotation_deg = r.read_f32()?;
        let opacity = r.read_f32()?;
        element_meta.insert(
            idx,
            ElementMeta {
                element_id,
                morph_key,
                rotation_deg,
                opacity,
            },
        );
    }

    let delay_count = r.read_len()?;
    let mut build_delays = BTreeMap::new();
    for _ in 0..delay_count {
        let idx = r.read_u32()? as usize;
        let delay = r.read_u32()?;
        build_delays.insert(idx, delay);
    }

    if !r.is_eof() {
        return Err(JournalError::CorruptRecord);
    }

    Ok(Slide {
        id,
        title,
        layout,
        elements,
        speaker_notes,
        notes,
        transition,
        transition_duration_ms,
        hidden,
        background_override,
        builds,
        rehearsed_dwell_ms,
        element_meta,
        build_delays,
    })
}

fn encode_element<S: BinSink>(w: &mut S, elem: &SlideElement) {
    match elem {
        SlideElement::TextBox(tb) => {
            w.write_u8(0);
            w.write_rect(tb.bounds);
            w.write_u32(tb.paragraphs.len() as u32);
            for p in &tb.paragraphs {
                w.write_u32(p.runs.len() as u32);
                for run in &p.runs {
                    w.write_str(&run.text);
                    w.write_f32(run.font_size);
                    w.write_opt_color(run.color);
                    w.write_bool(run.bold);
                    w.write_bool(run.italic);
                    w.write_bool(run.mono);
                }
                w.write_u8(p.bullet_level);
                w.write_u8(encode_text_align(p.alignment));
                w.write_f32(p.line_spacing);
            }
            w.write_opt_color(tb.background);
            w.write_f32(tb.padding);
            w.write_opt_str(tb.magic_key.as_deref());
        }
        SlideElement::Shape(s) => {
            w.write_u8(1);
            match s.kind {
                ShapeKind::Rect => w.write_u8(0),
                ShapeKind::RoundedRect { radius } => {
                    w.write_u8(1);
                    w.write_f32(radius);
                }
                ShapeKind::Ellipse => w.write_u8(2),
                ShapeKind::Line => w.write_u8(3),
                ShapeKind::Arrow => w.write_u8(4),
            }
            w.write_rect(s.bounds);
            w.write_opt_color(s.fill);
            match s.stroke {
                None => w.write_u8(0),
                Some(st) => {
                    w.write_u8(1);
                    w.write_color(st.color);
                    w.write_f32(st.width);
                }
            }
            w.write_opt_str(s.magic_key.as_deref());
        }
        SlideElement::Image(img) => {
            w.write_u8(2);
            w.write_rect(img.bounds);
            w.write_bytes(&img.data);
            w.write_u8(match img.fit {
                FitMode::Contain => 0,
                FitMode::Cover => 1,
                FitMode::Stretch => 2,
            });
            match &img.decoded {
                None => w.write_u8(0),
                Some(dec) => {
                    w.write_u8(1);
                    w.write_u32(dec.width as u32);
                    w.write_u32(dec.height as u32);
                    w.write_u32(dec.pixels.len() as u32);
                    w.write_u32_slice(&dec.pixels);
                }
            }
            w.write_opt_str(img.magic_key.as_deref());
        }
        SlideElement::Table(t) => {
            w.write_u8(3);
            w.write_rect(t.bounds);
            w.write_u32(t.rows as u32);
            w.write_u32(t.cols as u32);
            w.write_u32(t.cells.len() as u32);
            for row in &t.cells {
                w.write_u32(row.len() as u32);
                for cell in row {
                    w.write_str(&cell.text);
                    w.write_bool(cell.bold);
                    w.write_u8(encode_text_align(cell.alignment));
                    w.write_opt_color(cell.text_color);
                    w.write_opt_color(cell.background_color);
                }
            }
            w.write_bool(t.has_header_row);
            w.write_opt_color(t.header_background);
            w.write_color(t.border_color);
            w.write_f32(t.border_width);
            w.write_opt_str(t.magic_key.as_deref());
        }
        SlideElement::Code(c) => {
            w.write_u8(4);
            w.write_rect(c.bounds);
            w.write_str(&c.code);
            w.write_opt_str(c.language.as_deref());
            w.write_f32(c.font_size);
            w.write_color(c.background);
            w.write_color(c.text_color);
            w.write_bool(c.show_line_numbers);
            w.write_opt_str(c.magic_key.as_deref());
        }
        SlideElement::Chart(c) => {
            w.write_u8(5);
            w.write_rect(c.bounds);
            encode_chart_data(w, &c.data);
            w.write_opt_str(c.magic_key.as_deref());
            match &c.source {
                None => w.write_u8(0),
                Some(src) => {
                    w.write_u8(1);
                    w.write_str(&src.xml);
                    w.write_opt_bytes(src.workbook.as_deref());
                    encode_chart_data(w, &src.data);
                }
            }
        }
    }
}

fn encode_chart_data<S: BinSink>(w: &mut S, d: &crate::chart::ChartData) {
    use crate::chart::{ChartGrouping, ChartKind};
    w.write_u8(match d.kind {
        ChartKind::Bar => 0,
        ChartKind::Column => 1,
        ChartKind::Line => 2,
        ChartKind::Area => 3,
        ChartKind::Pie => 4,
        ChartKind::Doughnut => 5,
        ChartKind::Scatter => 6,
    });
    w.write_u8(match d.grouping {
        ChartGrouping::Clustered => 0,
        ChartGrouping::Stacked => 1,
        ChartGrouping::PercentStacked => 2,
    });
    w.write_opt_str(d.title.as_deref());
    w.write_bool(d.legend);
    w.write_u32(d.categories.len() as u32);
    for c in &d.categories {
        w.write_str(c);
    }
    w.write_u32(d.series.len() as u32);
    for s in &d.series {
        w.write_str(&s.name);
        w.write_opt_color(s.color);
        for vals in [&s.values, &s.x_values] {
            w.write_u32(vals.len() as u32);
            for v in vals.iter() {
                w.write_u64(v.to_bits());
            }
        }
    }
}

fn decode_chart_data(r: &mut BinReader<'_>) -> Result<crate::chart::ChartData, JournalError> {
    use crate::chart::{ChartData, ChartGrouping, ChartKind, ChartSeries};
    let kind = match r.read_u8()? {
        0 => ChartKind::Bar,
        1 => ChartKind::Column,
        2 => ChartKind::Line,
        3 => ChartKind::Area,
        4 => ChartKind::Pie,
        5 => ChartKind::Doughnut,
        6 => ChartKind::Scatter,
        _ => return Err(JournalError::CorruptRecord),
    };
    let grouping = match r.read_u8()? {
        0 => ChartGrouping::Clustered,
        1 => ChartGrouping::Stacked,
        2 => ChartGrouping::PercentStacked,
        _ => return Err(JournalError::CorruptRecord),
    };
    let title = r.read_opt_string()?;
    let legend = r.read_bool()?;
    let n = r.read_len()?;
    let mut categories = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        categories.push(r.read_string()?);
    }
    let n = r.read_len()?;
    let mut series = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let name = r.read_string()?;
        let color = r.read_opt_color()?;
        let mut lists = [Vec::new(), Vec::new()];
        for list in lists.iter_mut() {
            let k = r.read_len()?;
            let byte_len = k.checked_mul(8).ok_or(JournalError::CorruptRecord)?;
            let raw = r.take(byte_len)?;
            list.reserve(k);
            for chunk in raw.chunks_exact(8) {
                list.push(f64::from_bits(u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                    chunk[7],
                ])));
            }
        }
        let [values, x_values] = lists;
        series.push(ChartSeries {
            name,
            values,
            x_values,
            color,
        });
    }
    Ok(ChartData {
        kind,
        grouping,
        title,
        categories,
        series,
        legend,
    })
}

fn decode_element(r: &mut BinReader<'_>) -> Result<SlideElement, JournalError> {
    match r.read_u8()? {
        0 => {
            let bounds = r.read_rect()?;
            let para_count = r.read_len()?;
            let mut paragraphs = Vec::with_capacity(para_count.min(64));
            for _ in 0..para_count {
                let run_count = r.read_len()?;
                let mut runs = Vec::with_capacity(run_count.min(64));
                for _ in 0..run_count {
                    runs.push(TextRun {
                        text: r.read_string()?,
                        font_size: r.read_f32()?,
                        color: r.read_opt_color()?,
                        bold: r.read_bool()?,
                        italic: r.read_bool()?,
                        mono: r.read_bool()?,
                    });
                }
                let bullet_level = r.read_u8()?;
                let alignment = decode_text_align(r.read_u8()?)?;
                let line_spacing = r.read_f32()?;
                paragraphs.push(Paragraph {
                    runs,
                    bullet_level,
                    alignment,
                    line_spacing,
                });
            }
            let background = r.read_opt_color()?;
            let padding = r.read_f32()?;
            let magic_key = r.read_opt_string()?;
            Ok(SlideElement::TextBox(TextBox {
                bounds,
                paragraphs,
                background,
                padding,
                magic_key,
            }))
        }
        1 => {
            let kind = match r.read_u8()? {
                0 => ShapeKind::Rect,
                1 => ShapeKind::RoundedRect {
                    radius: r.read_f32()?,
                },
                2 => ShapeKind::Ellipse,
                3 => ShapeKind::Line,
                4 => ShapeKind::Arrow,
                _ => return Err(JournalError::CorruptRecord),
            };
            let bounds = r.read_rect()?;
            let fill = r.read_opt_color()?;
            let stroke = match r.read_u8()? {
                0 => None,
                1 => Some(StrokeStyle {
                    color: r.read_color()?,
                    width: r.read_f32()?,
                }),
                _ => return Err(JournalError::CorruptRecord),
            };
            let magic_key = r.read_opt_string()?;
            Ok(SlideElement::Shape(Shape {
                kind,
                bounds,
                fill,
                stroke,
                magic_key,
            }))
        }
        2 => {
            let bounds = r.read_rect()?;
            let data = r.read_bytes()?;
            let fit = match r.read_u8()? {
                0 => FitMode::Contain,
                1 => FitMode::Cover,
                2 => FitMode::Stretch,
                _ => return Err(JournalError::CorruptRecord),
            };
            let decoded = match r.read_u8()? {
                0 => None,
                1 => {
                    let width = r.read_u32()? as usize;
                    let height = r.read_u32()? as usize;
                    let px_len = r.read_u32()? as usize;
                    let byte_len = px_len.checked_mul(4).ok_or(JournalError::CorruptRecord)?;
                    if px_len > MAX_IMAGE_PIXELS || byte_len > r.remaining() {
                        return Err(JournalError::CorruptRecord);
                    }
                    let raw = r.take(byte_len)?;
                    let mut pixels = Vec::with_capacity(px_len);
                    for chunk in raw.chunks_exact(4) {
                        pixels.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                    Some(Image {
                        width,
                        height,
                        pixels,
                    })
                }
                _ => return Err(JournalError::CorruptRecord),
            };
            let magic_key = r.read_opt_string()?;
            Ok(SlideElement::Image(ImageElement {
                bounds,
                data,
                fit,
                decoded,
                magic_key,
            }))
        }
        3 => {
            let bounds = r.read_rect()?;
            let rows = r.read_u32()? as usize;
            let cols = r.read_u32()? as usize;
            let row_count = r.read_len()?;
            let mut cells = Vec::with_capacity(row_count.min(100));
            for _ in 0..row_count {
                let col_count = r.read_len()?;
                let mut row = Vec::with_capacity(col_count.min(100));
                for _ in 0..col_count {
                    row.push(TableCell {
                        text: r.read_string()?,
                        bold: r.read_bool()?,
                        alignment: decode_text_align(r.read_u8()?)?,
                        text_color: r.read_opt_color()?,
                        background_color: r.read_opt_color()?,
                    });
                }
                cells.push(row);
            }
            let has_header_row = r.read_bool()?;
            let header_background = r.read_opt_color()?;
            let border_color = r.read_color()?;
            let border_width = r.read_f32()?;
            let magic_key = r.read_opt_string()?;
            Ok(SlideElement::Table(TableElement {
                bounds,
                rows,
                cols,
                cells,
                has_header_row,
                header_background,
                border_color,
                border_width,
                magic_key,
            }))
        }
        4 => {
            let bounds = r.read_rect()?;
            let code = r.read_string()?;
            let language = r.read_opt_string()?;
            let font_size = r.read_f32()?;
            let background = r.read_color()?;
            let text_color = r.read_color()?;
            let show_line_numbers = r.read_bool()?;
            let magic_key = r.read_opt_string()?;
            Ok(SlideElement::Code(CodeBlock {
                bounds,
                code,
                language,
                font_size,
                background,
                text_color,
                show_line_numbers,
                magic_key,
            }))
        }
        5 => {
            let bounds = r.read_rect()?;
            let data = decode_chart_data(r)?;
            let magic_key = r.read_opt_string()?;
            let source = match r.read_u8()? {
                0 => None,
                1 => {
                    let xml = r.read_string()?;
                    let workbook = r.read_opt_bytes()?;
                    let data = decode_chart_data(r)?;
                    Some(crate::chart::ChartSource {
                        xml,
                        workbook,
                        data,
                    })
                }
                _ => return Err(JournalError::CorruptRecord),
            };
            Ok(SlideElement::Chart(crate::chart::ChartElement {
                bounds,
                data,
                magic_key,
                source,
            }))
        }
        _ => Err(JournalError::CorruptRecord),
    }
}

const fn encode_layout(l: SlideLayout) -> u8 {
    match l {
        SlideLayout::TitleSlide => 0,
        SlideLayout::TitleAndBody => 1,
        SlideLayout::SectionHeader => 2,
        SlideLayout::TwoColumn => 3,
        SlideLayout::TitleAndImage => 4,
        SlideLayout::Blank => 5,
    }
}

fn decode_layout(v: u8) -> Result<SlideLayout, JournalError> {
    match v {
        0 => Ok(SlideLayout::TitleSlide),
        1 => Ok(SlideLayout::TitleAndBody),
        2 => Ok(SlideLayout::SectionHeader),
        3 => Ok(SlideLayout::TwoColumn),
        4 => Ok(SlideLayout::TitleAndImage),
        5 => Ok(SlideLayout::Blank),
        _ => Err(JournalError::CorruptRecord),
    }
}

const fn encode_text_align(a: TextAlign) -> u8 {
    match a {
        TextAlign::Left => 0,
        TextAlign::Center => 1,
        TextAlign::Right => 2,
        TextAlign::Justify => 3,
    }
}

fn decode_text_align(v: u8) -> Result<TextAlign, JournalError> {
    match v {
        0 => Ok(TextAlign::Left),
        1 => Ok(TextAlign::Center),
        2 => Ok(TextAlign::Right),
        3 => Ok(TextAlign::Justify),
        _ => Err(JournalError::CorruptRecord),
    }
}

const fn encode_transition(t: Transition) -> u8 {
    match t {
        Transition::None => 0,
        Transition::Dissolve => 1,
        Transition::PushLeft => 2,
        Transition::PushRight => 3,
        Transition::WipeRight => 4,
        Transition::SlideUp => 5,
        Transition::ZoomIn => 6,
        Transition::Fade => 7,
        Transition::SlideLeft => 8,
        Transition::MagicMove => 9,
        Transition::Morph => 10,
    }
}

fn decode_transition(v: u8) -> Result<Transition, JournalError> {
    match v {
        0 => Ok(Transition::None),
        1 => Ok(Transition::Dissolve),
        2 => Ok(Transition::PushLeft),
        3 => Ok(Transition::PushRight),
        4 => Ok(Transition::WipeRight),
        5 => Ok(Transition::SlideUp),
        6 => Ok(Transition::ZoomIn),
        7 => Ok(Transition::Fade),
        8 => Ok(Transition::SlideLeft),
        9 => Ok(Transition::MagicMove),
        10 => Ok(Transition::Morph),
        _ => Err(JournalError::CorruptRecord),
    }
}

const fn encode_build_effect(e: BuildEffect) -> u8 {
    match e {
        BuildEffect::Appear => 0,
        BuildEffect::Fade => 1,
        BuildEffect::FlyIn => 2,
        BuildEffect::Scale => 3,
        BuildEffect::Wipe => 4,
        BuildEffect::Disappear => 5,
        BuildEffect::DissolveIn => 6,
        BuildEffect::FlyInLeft => 7,
        BuildEffect::FlyInBottom => 8,
        BuildEffect::PopScale => 9,
        BuildEffect::WipeRight => 10,
        BuildEffect::FadeOut => 11,
    }
}

fn decode_build_effect(v: u8) -> Result<BuildEffect, JournalError> {
    match v {
        0 => Ok(BuildEffect::Appear),
        1 => Ok(BuildEffect::Fade),
        2 => Ok(BuildEffect::FlyIn),
        3 => Ok(BuildEffect::Scale),
        4 => Ok(BuildEffect::Wipe),
        5 => Ok(BuildEffect::Disappear),
        6 => Ok(BuildEffect::DissolveIn),
        7 => Ok(BuildEffect::FlyInLeft),
        8 => Ok(BuildEffect::FlyInBottom),
        9 => Ok(BuildEffect::PopScale),
        10 => Ok(BuildEffect::WipeRight),
        11 => Ok(BuildEffect::FadeOut),
        _ => Err(JournalError::CorruptRecord),
    }
}

trait BinSink {
    fn write_u8(&mut self, v: u8);
    fn write_raw(&mut self, b: &[u8]);

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(if v { 1 } else { 0 });
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_raw(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_raw(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let canon = if v == 0.0 { 0.0f32 } else { v };
        self.write_raw(&canon.to_le_bytes());
    }

    #[inline]
    fn write_color(&mut self, c: Color) {
        self.write_u32(c.0);
    }

    #[inline]
    fn write_opt_color(&mut self, c: Option<Color>) {
        match c {
            None => self.write_u8(0),
            Some(col) => {
                self.write_u8(1);
                self.write_color(col);
            }
        }
    }

    #[inline]
    fn write_rect(&mut self, r: Rect) {
        self.write_f32(r.x);
        self.write_f32(r.y);
        self.write_f32(r.w);
        self.write_f32(r.h);
    }

    #[inline]
    fn write_bytes(&mut self, b: &[u8]) {
        self.write_u32(b.len() as u32);
        self.write_raw(b);
    }

    #[inline]
    fn write_opt_bytes(&mut self, b: Option<&[u8]>) {
        match b {
            None => self.write_u8(0),
            Some(bytes) => {
                self.write_u8(1);
                self.write_bytes(bytes);
            }
        }
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            None => self.write_u8(0),
            Some(st) => {
                self.write_u8(1);
                self.write_str(st);
            }
        }
    }

    #[inline]
    fn write_u32_slice(&mut self, words: &[u32]) {
        for &w in words {
            self.write_u32(w);
        }
    }
}

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    fn write_digest(&mut self, d: ContentDigest) {
        self.buf.extend_from_slice(&d.to_bytes());
    }
}

impl BinSink for BinWriter {
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn write_raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    #[inline]
    fn write_u32_slice(&mut self, words: &[u32]) {
        self.buf.reserve(words.len() * 4);
        for &w in words {
            self.buf.extend_from_slice(&w.to_le_bytes());
        }
    }
}

/// Zero-allocation streaming BLAKE3 + FNV-1a hasher with a 256-byte stack staging buffer
/// so small integer/float writes batch into 64-byte BLAKE3 blocks and 8-byte FNV chunks.
struct DigestWriter {
    b3: Blake3Hasher,
    fnv: Fnv1a64Hasher,
    buf: [u8; 256],
    len: usize,
}

impl DigestWriter {
    #[inline]
    fn new() -> Self {
        Self {
            b3: Blake3Hasher::new(),
            fnv: Fnv1a64Hasher::new(),
            buf: [0u8; 256],
            len: 0,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.len > 0 {
            let slice = &self.buf[..self.len];
            self.b3.update(slice);
            self.fnv.update(slice);
            self.len = 0;
        }
    }

    #[inline]
    fn finalize(mut self) -> ContentDigest {
        self.flush();
        ContentDigest {
            blake3: self.b3.finalize(),
            fnv64: self.fnv.finalize(),
        }
    }
}

impl BinSink for DigestWriter {
    #[inline]
    fn write_u8(&mut self, v: u8) {
        if self.len == self.buf.len() {
            self.flush();
        }
        self.buf[self.len] = v;
        self.len += 1;
    }

    #[inline]
    fn write_raw(&mut self, b: &[u8]) {
        if self.len + b.len() <= self.buf.len() {
            self.buf[self.len..self.len + b.len()].copy_from_slice(b);
            self.len += b.len();
        } else {
            self.flush();
            if b.len() >= self.buf.len() {
                self.b3.update(b);
                self.fnv.update(b);
            } else {
                self.buf[..b.len()].copy_from_slice(b);
                self.len = b.len();
            }
        }
    }

    #[inline]
    fn write_u32_slice(&mut self, words: &[u32]) {
        self.flush();
        self.b3.update_u32_slice(words);
        self.fnv.update_u32_slice(words);
    }
}

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn is_eof(&self) -> bool {
        self.pos == self.bytes.len()
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], JournalError> {
        let end = self.pos.checked_add(n).ok_or(JournalError::CorruptRecord)?;
        if end > self.bytes.len() {
            return Err(JournalError::CorruptRecord);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, JournalError> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, JournalError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(JournalError::CorruptRecord),
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, JournalError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, JournalError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, JournalError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_len(&mut self) -> Result<usize, JournalError> {
        let len = self.read_u32()? as usize;
        if len > MAX_DECODE_ITEMS || len > self.remaining() {
            return Err(JournalError::CorruptRecord);
        }
        Ok(len)
    }

    #[inline]
    fn read_color(&mut self) -> Result<Color, JournalError> {
        Ok(Color(self.read_u32()?))
    }

    #[inline]
    fn read_opt_color(&mut self) -> Result<Option<Color>, JournalError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_color()?)),
            _ => Err(JournalError::CorruptRecord),
        }
    }

    #[inline]
    fn read_rect(&mut self) -> Result<Rect, JournalError> {
        Ok(Rect::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, JournalError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(JournalError::CorruptRecord);
        }
        Ok(self.take(len)?.to_vec())
    }

    fn read_opt_bytes(&mut self) -> Result<Option<Vec<u8>>, JournalError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_bytes()?)),
            _ => Err(JournalError::CorruptRecord),
        }
    }

    fn read_str_ref(&mut self) -> Result<&'a str, JournalError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(JournalError::CorruptRecord);
        }
        core::str::from_utf8(self.take(len)?).map_err(|_| JournalError::CorruptRecord)
    }

    fn read_string(&mut self) -> Result<String, JournalError> {
        Ok(String::from(self.read_str_ref()?))
    }

    fn read_opt_string(&mut self) -> Result<Option<String>, JournalError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_string()?)),
            _ => Err(JournalError::CorruptRecord),
        }
    }

    fn read_digest(&mut self) -> Result<ContentDigest, JournalError> {
        let b = self.take(40)?;
        let mut arr = [0u8; 40];
        arr.copy_from_slice(b);
        Ok(ContentDigest::from_bytes(&arr))
    }
}
