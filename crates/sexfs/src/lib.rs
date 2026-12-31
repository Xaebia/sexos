// SPDX-License-Identifier: GPL-3.0-only
//! A copy-on-write filesystem: one checksummed B+tree holds inodes, directory entries,
//! block maps and (format 2) the free-space map and shared-block counts. Nothing
//! committed is ever overwritten. A commit writes new blocks, flushes, then points one of
//! two superblocks at the new root, so a power cut leaves the last commit whole.
//!
//! Format 2 (`SEXFS2`, docs/handoff/ledger/2026-12-05-sexfs-format-2.md):
//! - a file's blocks are extents of up to 32 side-by-side blocks, each with its blocks'
//!   checksums, instead of one record per 4 KiB block;
//! - the free-space map is saved in the tree with every commit, so mounting reads the
//!   map instead of walking every record (the walk stays for format 1 and as the fallback
//!   when a commit says its map can't be trusted);
//! - data blocks may be shared between files (a document's versions keep one copy of what
//!   did not change): blocks used more than once have a reference count record.
//! A format 1 volume mounts and stays format 1 until [`Fs::upgrade`] is called, so an
//! older system can still read it until then.
#![cfg_attr(not(test), no_std)]
#[cfg(feature = "repair")]
extern crate alloc;
#[cfg(feature = "repair")]
pub mod check;
#[cfg(all(test, feature = "repair"))]
mod powercut;

pub mod organizer;
pub mod object;
mod blake3;
mod space;
pub use space::Audit;
use space::ext_shape;

pub const BLOCK: usize = 4096;
pub const NAME_MAX: usize = 255;
pub const ROOT: u64 = 1;
const SB_SLOTS: u64 = 2;
const MAGIC_SB: u64 = 0x3142_5346_5845_53; // "SEXFSB1"
const MAGIC_NODE: u32 = 0x314E_5853; // "SXN1"
/// Format of a new volume. Format 1 (per-block maps, no saved free space) still mounts.
const VERSION: u32 = 2;
const VERSION_1: u32 = 1;
/// The newest on-disk format this sexfs mounts. An update whose image reads less than the
/// disk's format is refused (`sexfiles` updater), so no system ever starts on a disk it
/// cannot read.
pub const READS_UP_TO: u32 = VERSION;
/// Superblock flags (format 2), at byte 48.
const SB_FLAGS: usize = 48;
/// The commit saved a free-space map that matches its tree exactly.
const FLAG_MAP: u64 = 1;
/// Some records sat where lookups miss them; mount walks the tree to count them.
const FLAG_HEAL: u64 = 2;
const MAX_DEPTH: usize = 12;
/// Kept back from file data, so metadata can always finish a commit.
const RESERVED: u64 = 256;
const VALUE_MAX: usize = NAME_MAX + 16;

const K_INODE: u8 = 0;
const K_DIRENT: u8 = 1;
/// Format 1 block map: one record per 4 KiB block. Format 2 still reads and replaces them.
const K_BLOCK: u8 = 2;
/// Format 2 block map: up to EXT_MAX side-by-side blocks from file block `off`.
/// Value: first disk block (u64), then each block's checksum (u64).
const K_EXT: u8 = 3;
/// Free-space map (object SPACE): blocks `off * GROUP_BLOCKS..` as GROUP_BLOCKS bits,
/// set = used. An empty value means all used; a group with nothing used has no record.
const K_MAP: u8 = 4;
/// Shared data blocks (object SPACE): blocks `off..off + len` are each used by `count`
/// (two or more) block maps. Value: len (u64), count (u64). Blocks without one: once.
const K_REF: u8 = 5;
/// The object that holds the free-space map and the reference counts. Ids of files and
/// folders start at ROOT, so nothing else uses it.
const SPACE: u64 = 0;
pub const EXT_MAX: usize = 32;
const GROUP_BLOCKS: u64 = 2048;
const GROUP_WORDS: usize = (GROUP_BLOCKS / 64) as usize;
/// Groups whose map record the next commit rewrites; more than DIRTY_MAX rewrites them all.
const DIRTY: usize = 512;
const DIRTY_MAX: usize = 384;

const OFF_LEVEL: usize = 4;
const OFF_COUNT: usize = 6;
const OFF_GEN: usize = 8;
const OFF_OWNER: usize = 16;
const OFF_SUM: usize = 24;
const OFF_END: usize = 32;
const OFF_SLOTS: usize = 34;
const KEY_BYTES: usize = 17;
const REC_HEAD: usize = KEY_BYTES + 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Io, Corrupt, NoSpace, NotFound, Exists, NotDir, IsDir, NotEmpty, Name, TooBig, Poisoned, Unformatted, Stale,
    /// The disk holds a sound superblock of a newer format than this sexfs reads: leave
    /// it alone (never repair or format it); a newer system reads it.
    TooNew }
pub type Result<T> = core::result::Result<T, Error>;

pub trait Device {
    fn blocks(&self) -> u64;
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()>;
    /// File payload reads, distinguished from tree/metadata reads for device
    /// accounting. Defaults preserve existing device behavior and authority.
    fn read_data(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> {
        self.read(block, out)
    }
    fn read_data_run(&mut self, first: u64, out: &mut [u8]) -> core::result::Result<(), ()> {
        self.read_run(first, out)
    }
    /// Sequential readahead: fills `out` from `first` like `read_data_run`, and may also
    /// fetch the `ahead` blocks that follow on disk in the same command (the same file's
    /// next blocks, in order, with at most a few unused blocks between) and keep them for
    /// the next `read_data_run`. A device that keeps
    /// them must drop them on any write. The filesystem checks every block it is handed.
    fn read_data_ahead(&mut self, first: u64, out: &mut [u8], ahead: usize) -> core::result::Result<(), ()> {
        let _ = ahead;
        self.read_data_run(first, out)
    }
    /// Does the device still keep blocks `first..first + blocks` from an earlier
    /// `read_data_ahead`? Then a sequential read takes them with no walk for more.
    fn holds(&self, first: u64, blocks: usize) -> bool { let _ = (first, blocks); false }
    /// The drive's byte offset of `block`, when the drive may read file data straight to
    /// a program (the blocks are stored as they are, not sealed). None by default.
    fn direct_offset(&self, block: u64) -> Option<u64> { let _ = block; None }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()>;
    fn flush(&mut self) -> core::result::Result<(), ()>;
    /// Whether `write_fua` persists a single block durably without a trailing `flush()`
    /// (e.g. NVMe Write with Force Unit Access). False by default so existing devices
    /// keep their exact `write` + `flush` barrier sequence.
    fn supports_fua(&self) -> bool { false }
    /// Durable single-block write (Force Unit Access). Defaults to `write` + `flush`.
    fn write_fua(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()> {
        self.write(block, data)?;
        self.flush()
    }
    /// Most blocks one `read_run` or `write_run` should carry. A device whose commands
    /// cost the same for one block or many says how many, and file data travels in runs.
    fn run_blocks(&self) -> usize { 1 }
    /// File payload blocks `first + at[k]` (`at` rising), one per `BLOCK` of `out`: a
    /// file's blocks in order on disk with a few unused blocks between some of them
    /// (where an append rewrote a partial block). A device whose commands cost the same
    /// for a few blocks more reads the whole span in one command and drops the gaps;
    /// by default each side-by-side piece is one `read_data_run`.
    fn read_data_gather(&mut self, first: u64, at: &[u16], out: &mut [u8]) -> core::result::Result<(), ()> {
        if out.len() != at.len() * BLOCK { return Err(()); }
        let mut k = 0;
        while k < at.len() {
            let mut end = k + 1;
            while end < at.len() && at[end] == at[end - 1] + 1 { end += 1; }
            self.read_data_run(first + at[k] as u64, &mut out[k * BLOCK..end * BLOCK])?;
            k = end;
        }
        Ok(())
    }
    /// Whole blocks `first..`, as many as `out` holds.
    fn read_run(&mut self, first: u64, out: &mut [u8]) -> core::result::Result<(), ()> {
        for (i, chunk) in out.chunks_exact_mut(BLOCK).enumerate() {
            self.read(first + i as u64, chunk.try_into().map_err(|_| ())?)?;
        }
        Ok(())
    }
    fn write_run(&mut self, first: u64, data: &[u8]) -> core::result::Result<(), ()> {
        for (i, chunk) in data.chunks_exact(BLOCK).enumerate() {
            self.write(first + i as u64, chunk.try_into().map_err(|_| ())?)?;
        }
        Ok(())
    }
}

/// Longest run of file blocks a read hands over at once (their checksums sit on the stack).
const RUN_MAX: usize = 128;
/// Longest run of blocks written side by side, and longest a sequential read fetches
/// (what it asked for plus readahead): 4 MiB, a whole block buffer
/// (sex_pdx::BLOCK_MAX_RUN), so SexDrive gets its full batch of commands in flight.
/// Readahead blocks wait in the device's buffer, not here.
const LONG_RUN: usize = 1024;
/// How far past a file's last block `alloc_data` looks to continue it. A block
/// rewritten in a later commit (the partial last block an append fills) cannot go
/// back in place, so it lands one or two blocks on; readahead skips such gaps.
const NEAR: u64 = 8;
/// Whole free bitmap words (64 blocks each) a streaming file's next blocks start in.
const STRETCH_WORDS: usize = 4;
/// Most unused blocks one readahead reads across between a file's blocks.
const GAP_MAX: u64 = 2;
/// Unused blocks one gathered read crosses between two of a file's blocks.
const GATHER_GAP_MAX: u64 = 8;
/// Most unused blocks one mount tree-walk prefetch crosses between two wanted child nodes.
const WALK_GAP_MAX: u64 = 64;
/// Longest contiguous run (in 4 KiB blocks) one mount tree-walk prefetch issues at once (1 MiB).
const WALK_SPAN_MAX: usize = 256;
/// Upper bound on children in one internal B+tree node: `(BLOCK - OFF_SLOTS) / (REC_HEAD + 8 + 2) == 140`.
const WALK_CHILDREN_MAX: usize = 160;
/// Maximum contiguous dirty tree blocks coalesced into one `write_run` during `commit_inner` (128 KiB).
const COMMIT_RUN_MAX: usize = 32;
/// Maximum dirty slots collected per pass in `commit_inner` (stack-bounded for `no_std`).
const COMMIT_COLLECT_MAX: usize = 256;
/// Stack fallback staging capacity (16 KiB) when every cache slot is simultaneously dirty.
const COMMIT_STACK_STAGE: usize = 4;
/// Maximum simultaneously active in-RAM CoW `WorldEpoch` snapshots.
pub const MAX_EPOCHS: usize = 16;
/// Coalesced block-run log capacity for post-fork allocations and retained blocks.
/// Kept compact so `size_of::<Fs>()` stays well under 16 KiB for small `no_std` stacks.
const EPOCH_ALLOC_CAP: usize = 256;
const EPOCH_RETAIN_CAP: usize = 128;

/// Handle returned by [`Fs::fork_epoch`] identifying an active ephemeral CoW snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochHandle {
    pub name: u64,
    pub root: u64,
    pub generation: u64,
}

#[derive(Clone, Copy)]
struct EpochEntry {
    name: u64,
    root: u64,
    generation: u64,
    committed_gen: u64,
    next_id: u64,
    seq: u32,
    changed: bool,
    shared: bool,
    map_full: bool,
    suspect: bool,
}
impl EpochEntry {
    const EMPTY: Self = Self {
        name: 0,
        root: 0,
        generation: 0,
        committed_gen: 0,
        next_id: 0,
        seq: 0,
        changed: false,
        shared: false,
        map_full: false,
        suspect: false,
    };
}

#[derive(Clone, Copy)]
struct AllocRun {
    start: u64,
    len: u32,
    tag: u32,
}
impl AllocRun {
    const EMPTY: Self = Self { start: 0, len: 0, tag: 0 };
}

#[derive(Clone, Copy)]
struct RetainRun {
    start: u64,
    len: u32,
    freed_seq: u32,
    born_gen: u64,
}
impl RetainRun {
    const EMPTY: Self = Self { start: 0, len: 0, freed_seq: 0, born_gen: 0 };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { File, Dir }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat { pub id: u64, pub kind: Kind, pub size: u64, pub mtime: u64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsStat { pub total: u64, pub free: u64, pub generation: u64 }
/// One write span `(offset, data)` for [`Fs::write_vectored`].
pub struct IoSpan<'a> { pub offset: u64, pub data: &'a [u8] }
/// One read span `(offset, data)` for [`Fs::read_vectored`].
pub struct IoMutSpan<'a> { pub offset: u64, pub data: &'a mut [u8] }

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Key { id: u64, kind: u8, off: u64 }
impl Key {
    fn bytes(self) -> [u8; KEY_BYTES] {
        let mut b = [0; KEY_BYTES];
        b[..8].copy_from_slice(&self.id.to_be_bytes());
        b[8] = self.kind;
        b[9..].copy_from_slice(&self.off.to_be_bytes());
        b
    }
    fn parse(b: &[u8]) -> Self {
        Key { id: u64::from_be_bytes(b[..8].try_into().unwrap()), kind: b[8], off: u64::from_be_bytes(b[9..17].try_into().unwrap()) }
    }
}

fn get_u16(b: &[u8], at: usize) -> usize { u16::from_le_bytes([b[at], b[at + 1]]) as usize }
fn put_u16(b: &mut [u8], at: usize, v: usize) { b[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes()); }
fn get_u64(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) }
fn put_u64(b: &mut [u8], at: usize, v: u64) { b[at..at + 8].copy_from_slice(&v.to_le_bytes()); }

const HASH_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0000_0100_0000_01B3;

#[inline(always)]
fn sum_word(h: u64, bytes: &[u8]) -> u64 {
    (h ^ u64::from_le_bytes(bytes.try_into().unwrap())).wrapping_mul(HASH_PRIME).rotate_left(29)
}

/// Word at a time, so checksums stay cheap for whole blocks. `sex_pdx::fs::block_sum`
/// is the same function for programs that check direct reads; change both together.
pub fn checksum(data: &[u8]) -> u64 {
    let mut h = HASH_INIT ^ data.len() as u64;
    let mut quads = data.chunks_exact(32);
    for q in &mut quads {
        h = sum_word(h, &q[0..8]);
        h = sum_word(h, &q[8..16]);
        h = sum_word(h, &q[16..24]);
        h = sum_word(h, &q[24..32]);
    }
    let mut chunks = quads.remainder().chunks_exact(8);
    for c in &mut chunks {
        h = sum_word(h, c);
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(HASH_PRIME);
    }
    h ^ (h >> 31)
}

/// Computes checksums for four contiguous `BLOCK`-sized blocks concurrently by
/// interleaving the four independent FNV-rot chains across CPU execution ports.
/// Every returned checksum is bit-identical to `checksum(&block)`.
pub fn checksum_4(blocks: &[u8; 4 * BLOCK]) -> [u64; 4] {
    let mut h0 = HASH_INIT ^ BLOCK as u64;
    let mut h1 = h0;
    let mut h2 = h0;
    let mut h3 = h0;
    let mut off = 0usize;
    while off < BLOCK {
        h0 = sum_word(h0, &blocks[off..off + 8]);
        h1 = sum_word(h1, &blocks[BLOCK + off..BLOCK + off + 8]);
        h2 = sum_word(h2, &blocks[2 * BLOCK + off..2 * BLOCK + off + 8]);
        h3 = sum_word(h3, &blocks[3 * BLOCK + off..3 * BLOCK + off + 8]);
        off += 8;
    }
    [h0 ^ (h0 >> 31), h1 ^ (h1 >> 31), h2 ^ (h2 >> 31), h3 ^ (h3 >> 31)]
}

/// Computes `BLOCK` checksums for a contiguous run of `out.len()` blocks,
/// 4-way interleaved for every 4-block group.
pub fn checksum_blocks(data: &[u8], out: &mut [u64]) {
    debug_assert_eq!(data.len(), out.len() * BLOCK);
    let mut i = 0usize;
    while i + 4 <= out.len() {
        let group: &[u8; 4 * BLOCK] = data[i * BLOCK..(i + 4) * BLOCK].try_into().unwrap();
        let sums = checksum_4(group);
        out[i] = sums[0];
        out[i + 1] = sums[1];
        out[i + 2] = sums[2];
        out[i + 3] = sums[3];
        i += 4;
    }
    while i < out.len() {
        out[i] = checksum(&data[i * BLOCK..(i + 1) * BLOCK]);
        i += 1;
    }
}

/// Verifies `expected.len()` contiguous `BLOCK`-sized blocks against `expected`,
/// using 4-way interleaving (bit-identical to checking `checksum()` per block).
pub fn verify_blocks(data: &[u8], expected: &[u64]) -> bool {
    if data.len() != expected.len() * BLOCK { return false; }
    let mut i = 0usize;
    while i + 4 <= expected.len() {
        let group: &[u8; 4 * BLOCK] = data[i * BLOCK..(i + 4) * BLOCK].try_into().unwrap();
        let sums = checksum_4(group);
        if sums[0] != expected[i]
            || sums[1] != expected[i + 1]
            || sums[2] != expected[i + 2]
            || sums[3] != expected[i + 3]
        {
            return false;
        }
        i += 4;
    }
    while i < expected.len() {
        if checksum(&data[i * BLOCK..(i + 1) * BLOCK]) != expected[i] {
            return false;
        }
        i += 1;
    }
    true
}
fn name_hash(name: &[u8]) -> u64 { checksum(name) >> 1 }

#[inline]
fn node_sum(n: &[u8; BLOCK]) -> u64 {
    let mut h0 = HASH_INIT ^ OFF_SUM as u64;
    h0 = sum_word(h0, &n[0..8]);
    h0 = sum_word(h0, &n[8..16]);
    h0 = sum_word(h0, &n[16..24]);
    let mut h1 = HASH_INIT ^ (BLOCK - (OFF_SUM + 8)) as u64;
    let mut off = OFF_SUM + 8;
    while off < BLOCK {
        h1 = sum_word(h1, &n[off..off + 8]);
        h1 = sum_word(h1, &n[off + 8..off + 16]);
        h1 = sum_word(h1, &n[off + 16..off + 24]);
        h1 = sum_word(h1, &n[off + 24..off + 32]);
        off += 32;
    }
    (h0 ^ (h0 >> 31)) ^ (h1 ^ (h1 >> 31)).rotate_left(17)
}

#[inline]
fn node_sum_2(a: &[u8; BLOCK], b: &[u8; BLOCK]) -> [u64; 2] {
    let mut h0a = HASH_INIT ^ OFF_SUM as u64;
    let mut h0b = h0a;
    for off in [0usize, 8, 16] {
        h0a = sum_word(h0a, &a[off..off + 8]);
        h0b = sum_word(h0b, &b[off..off + 8]);
    }
    let mut h1a = HASH_INIT ^ (BLOCK - (OFF_SUM + 8)) as u64;
    let mut h1b = h1a;
    let mut off = OFF_SUM + 8;
    while off < BLOCK {
        h1a = sum_word(h1a, &a[off..off + 8]);
        h1b = sum_word(h1b, &b[off..off + 8]);
        off += 8;
    }
    [
        (h0a ^ (h0a >> 31)) ^ (h1a ^ (h1a >> 31)).rotate_left(17),
        (h0b ^ (h0b >> 31)) ^ (h1b ^ (h1b >> 31)).rotate_left(17),
    ]
}

#[inline]
fn node_sum_4(nodes: [&[u8; BLOCK]; 4]) -> [u64; 4] {
    let mut h0 = [HASH_INIT ^ OFF_SUM as u64; 4];
    for off in [0usize, 8, 16] {
        for lane in 0..4 {
            h0[lane] = sum_word(h0[lane], &nodes[lane][off..off + 8]);
        }
    }
    let mut h1 = [HASH_INIT ^ (BLOCK - (OFF_SUM + 8)) as u64; 4];
    let mut off = OFF_SUM + 8;
    while off < BLOCK {
        h1[0] = sum_word(h1[0], &nodes[0][off..off + 8]);
        h1[1] = sum_word(h1[1], &nodes[1][off..off + 8]);
        h1[2] = sum_word(h1[2], &nodes[2][off..off + 8]);
        h1[3] = sum_word(h1[3], &nodes[3][off..off + 8]);
        off += 8;
    }
    [
        (h0[0] ^ (h0[0] >> 31)) ^ (h1[0] ^ (h1[0] >> 31)).rotate_left(17),
        (h0[1] ^ (h0[1] >> 31)) ^ (h1[1] ^ (h1[1] >> 31)).rotate_left(17),
        (h0[2] ^ (h0[2] >> 31)) ^ (h1[2] ^ (h1[2] >> 31)).rotate_left(17),
        (h0[3] ^ (h0[3] >> 31)) ^ (h1[3] ^ (h1[3] >> 31)).rotate_left(17),
    ]
}
#[inline(always)]
fn count(n: &[u8]) -> usize { get_u16(n, OFF_COUNT) }
#[inline(always)]
fn level(n: &[u8]) -> u8 { n[OFF_LEVEL] }
#[inline(always)]
fn gen_of(n: &[u8]) -> u64 { get_u64(n, OFF_GEN) }
#[inline(always)]
fn rec_at(n: &[u8], i: usize) -> usize { get_u16(n, OFF_SLOTS + 2 * i) }
#[inline(always)]
fn key_at(n: &[u8], i: usize) -> Key { Key::parse(&n[rec_at(n, i)..]) }
#[inline(always)]
fn val_at(n: &[u8], i: usize) -> &[u8] {
    let at = rec_at(n, i);
    let len = get_u16(n, at + KEY_BYTES);
    &n[at + REC_HEAD..at + REC_HEAD + len]
}
fn node_init(n: &mut [u8; BLOCK], lvl: u8, gen: u64, owner: u64) {
    n.fill(0);
    n[..4].copy_from_slice(&MAGIC_NODE.to_le_bytes());
    n[OFF_LEVEL] = lvl;
    put_u64(n, OFF_GEN, gen);
    put_u64(n, OFF_OWNER, owner);
    put_u16(n, OFF_END, BLOCK);
}
#[inline(always)]
fn free_bytes(n: &[u8]) -> usize { get_u16(n, OFF_END).max(0) - (OFF_SLOTS + 2 * count(n)) }
fn live_bytes(n: &[u8]) -> usize {
    (0..count(n)).map(|i| REC_HEAD + get_u16(n, rec_at(n, i) + KEY_BYTES)).sum()
}
/// Index of the first record with key >= k.
#[inline]
fn lower_bound(n: &[u8], k: Key) -> usize {
    let (mut lo, mut hi) = (0, count(n));
    while lo < hi {
        let mid = (lo + hi) / 2;
        if key_at(n, mid) < k { lo = mid + 1 } else { hi = mid }
    }
    lo
}
fn compact(n: &mut [u8; BLOCK]) {
    let old = *n;
    let c = count(&old);
    let mut end = BLOCK;
    for i in 0..c {
        let at = rec_at(&old, i);
        let len = REC_HEAD + get_u16(&old, at + KEY_BYTES);
        end -= len;
        n[end..end + len].copy_from_slice(&old[at..at + len]);
        put_u16(n, OFF_SLOTS + 2 * i, end);
    }
    put_u16(n, OFF_END, end);
}
#[inline]
fn fits(n: &[u8], val: usize) -> bool {
    let need = REC_HEAD + val + 2;
    if free_bytes(n) >= need { return true; }
    need + live_bytes(n) + OFF_SLOTS + 2 * count(n) <= BLOCK
}
/// Caller has checked `fits`.
fn insert_at(n: &mut [u8; BLOCK], i: usize, k: Key, val: &[u8]) {
    let need = REC_HEAD + val.len();
    if free_bytes(n) < need + 2 { compact(n); }
    let c = count(n);
    let end = get_u16(n, OFF_END) - need;
    n[end..end + KEY_BYTES].copy_from_slice(&k.bytes());
    put_u16(n, end + KEY_BYTES, val.len());
    n[end + REC_HEAD..end + need].copy_from_slice(val);
    put_u16(n, OFF_END, end);
    n.copy_within(OFF_SLOTS + 2 * i..OFF_SLOTS + 2 * c, OFF_SLOTS + 2 * i + 2);
    put_u16(n, OFF_SLOTS + 2 * i, end);
    put_u16(n, OFF_COUNT, c + 1);
}
fn remove_at(n: &mut [u8; BLOCK], i: usize) {
    let c = count(n);
    n.copy_within(OFF_SLOTS + 2 * i + 2..OFF_SLOTS + 2 * c, OFF_SLOTS + 2 * i);
    put_u16(n, OFF_COUNT, c - 1);
}
fn child_index(n: &[u8], k: Key) -> usize {
    let i = lower_bound(n, k);
    if i < count(n) && key_at(n, i) == k { i } else { i.saturating_sub(1) }
}
fn child_at(n: &[u8], i: usize) -> u64 { get_u64(val_at(n, i), 0) }
fn set_child(n: &mut [u8; BLOCK], i: usize, block: u64) {
    let at = rec_at(n, i) + REC_HEAD;
    put_u64(n, at, block);
}
/// The keys child `i` of internal node `n` may hold, inside the node's own `range`:
/// from its separator up to the next one. The first separator is a floor too: it is
/// kept at or below everything its child holds (`insert_in`, `remove_in`).
pub(crate) fn child_range(n: &[u8], i: usize, range: (Option<Key>, Option<Key>)) -> (Option<Key>, Option<Key>) {
    let floor = Some(key_at(n, i)).max(range.0);
    let ceil = if i + 1 < count(n) { Some(key_at(n, i + 1)) } else { range.1 };
    let ceil = match (ceil, range.1) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
    (floor, ceil)
}
pub(crate) fn in_range(k: Key, range: (Option<Key>, Option<Key>)) -> bool {
    range.0.map_or(true, |f| k >= f) && range.1.map_or(true, |c| k < c)
}
/// Scratch for one committed block-map walk. A parent names the nearby leaves a
/// long read will need, including when the metadata allocator placed them in
/// descending disk order. Only demanded nodes enter the tree cache and undergo
/// its usual owner/checksum validation.
struct LeafWindow<'a> {
    bytes: &'a mut [u8],
    first: u64,
    count: usize,
}

impl<'a> LeafWindow<'a> {
    fn new(bytes: &'a mut [u8]) -> Self { Self { bytes, first: 0, count: 0 } }

    fn get(&self, block: u64) -> Option<&[u8; BLOCK]> {
        let index = block.checked_sub(self.first)?;
        if index >= self.count as u64 { return None; }
        let start = index as usize * BLOCK;
        self.bytes[start..start + BLOCK].try_into().ok()
    }

    fn prefetch<D: Device>(&mut self, dev: &mut D, total: u64, parent: &[u8], at: usize, until: Key) {
        let child = child_at(parent, at);
        if child < SB_SLOTS || child >= total { return; }
        let limit = (self.bytes.len() / BLOCK).min(dev.run_blocks()).min(32) as u64;
        let (mut first, mut last) = (child, child);
        for next in at + 1..count(parent) {
            if key_at(parent, next) >= until { break; }
            let block = child_at(parent, next);
            if block < SB_SLOTS || block >= total { break; }
            let (lo, hi) = (first.min(block), last.max(block));
            // Admit at most one extra physical block per wanted leaf.
            let span = hi - lo + 1;
            if span > limit || span > 2 * (next - at + 1) as u64 { break; }
            (first, last) = (lo, hi);
        }
        if first == last { return; }
        let span = (last - first + 1) as usize;
        self.count = 0;
        // Failure on a speculative neighbor does not fail the demanded leaf.
        if dev.read_run(first, &mut self.bytes[..span * BLOCK]).is_ok() {
            self.first = first;
            self.count = span;
        } else {
            self.bytes = &mut [];
        }
    }
}

fn split_into(left: &mut [u8; BLOCK], right: &mut [u8; BLOCK]) -> Key {
    let c = count(left);
    let total = live_bytes(left);
    let (mut moved, mut cut) = (0, c);
    for i in (1..c).rev() {
        moved += REC_HEAD + get_u16(left, rec_at(left, i) + KEY_BYTES);
        cut = i;
        if moved * 2 >= total { break; }
    }
    for i in cut..c {
        let k = key_at(left, i);
        let v_at = rec_at(left, i) + REC_HEAD;
        let v_len = get_u16(left, rec_at(left, i) + KEY_BYTES);
        let j = count(right);
        let value: [u8; VALUE_MAX] = { let mut b = [0; VALUE_MAX]; b[..v_len].copy_from_slice(&left[v_at..v_at + v_len]); b };
        insert_at(right, j, k, &value[..v_len]);
    }
    put_u16(left, OFF_COUNT, cut);
    compact(left);
    key_at(right, 0)
}

const LRU_NONE: u16 = u16::MAX;
const SLOT_FLAG_DATA: u8 = 1 << 0;
const SLOT_FLAG_LISTED: u8 = 1 << 1;
const SLOT_FLAG_INTERNAL: u8 = 1 << 2;
const SLOT_FLAG_IN_LRU: u8 = 1 << 3;
const SLOT_FLAG_IN_FREE: u8 = 1 << 4;

#[derive(Clone, Copy)]
pub struct Slot {
    block: u64,
    tx: u64,
    prev: u16,
    next: u16,
    pins: u16,
    dirty: bool,
    flags: u8,
}
impl Slot {
    pub const EMPTY: Slot = Slot {
        block: u64::MAX,
        tx: 0,
        prev: LRU_NONE,
        next: LRU_NONE,
        pins: 0,
        dirty: false,
        flags: 0,
    };
    #[inline(always)] fn is_data(&self) -> bool { self.flags & SLOT_FLAG_DATA != 0 }
    #[inline(always)] fn is_listed(&self) -> bool { self.flags & SLOT_FLAG_LISTED != 0 }
    #[inline(always)] fn is_internal(&self) -> bool { self.flags & SLOT_FLAG_INTERNAL != 0 }
    #[inline(always)] fn is_in_lru(&self) -> bool { self.flags & SLOT_FLAG_IN_LRU != 0 }
    #[inline(always)] fn is_in_free(&self) -> bool { self.flags & SLOT_FLAG_IN_FREE != 0 }
}

/// All memory comes from the caller, so a service can give it fixed static storage.
pub struct Memory<'a> {
    pub cache: &'a mut [[u8; BLOCK]],
    pub slots: &'a mut [Slot],
    pub used: &'a mut [u64],
    pub pending: &'a mut [u64],
    pub scratch: &'a mut [u8; BLOCK],
}

pub struct Fs<'a, D: Device> {
    dev: D,
    mem: Memory<'a>,
    total: u64,
    root: u64,
    next_id: u64,
    generation: u64,
    tx: u64,
    free: u64,
    pending_count: u64,
    /// Words of `pending` that may hold bits, so a commit never walks the whole map.
    pending_span: (usize, usize),
    cursor: u64,
    /// Tree blocks come from the top of the disk downwards, from here, so they never
    /// land between a file's data runs (see `alloc_meta`).
    meta_cursor: u64,
    /// Intrusive doubly-linked exact LRU & free-slot lists over `mem.slots` for O(1) touch & victim.
    lru_head: u16,
    lru_tail: u16,
    free_head: u16,
    use_lru: bool,
    next_fresh: usize,
    /// Total active pin references across `mem.slots` so `unpin_all` is O(1) on normal paths.
    pinned_count: usize,
    /// Count of buffered uncommitted file-data blocks currently sitting in `mem.cache`.
    dirty_data: usize,
    changed: bool,
    /// Counts tree edits, so a caller can tell an operation that failed before it
    /// changed anything from one that needs a rollback.
    edits: u64,
    poisoned: bool,
    value: [u8; VALUE_MAX],
    value_len: usize,
    /// (file id, next block index) after the last data run: a read starting there is sequential.
    sequential: (u64, u64),
    /// Records the last mount found outside their parents' key range ([`Fs::heal`]).
    misplaced: u64,
    /// Where the next [`Fs::heal_step`] resumes its scan.
    heal_from: Option<Key>,
    /// Open-addressed Fibonacci hash index mapping cached block numbers to `mem.slots`
    /// indices (`INDEX_EMPTY` = empty). Exact with backward-shift deletion whenever
    /// `mem.slots.len() <= CACHE_INDEX_MAX_EXACT` (covers `sexfiles`'s 1,024-slot cache at
    /// <=50% load factor, giving O(1) hits AND O(1) misses with zero tombstones).
    cache_index: [u16; CACHE_INDEX_CAP],
    index_exact: bool,
    /// Compact list of dirty slot indices for O(dirty) commits instead of O(cache) scans.
    dirty_slots: [u16; DIRTY_SLOTS_CAP],
    dirty_len: usize,
    dirty_overflow: bool,
    /// The partial file block (file, index, transaction) this transaction last wrote to
    /// a new place, and that place: not in the last commit, so it may be rewritten there.
    fresh_tail: Option<(u64, u64, u64)>,
    fresh_block: u64,
    /// The transaction in which `free_stretch` last found no stretch.
    no_stretch: u64,
    /// Format 2: extents, saved free-space map, shared blocks.
    v2: bool,
    /// Every map group must be written again at the next commit (new format, walked mount).
    map_full: bool,
    /// An edit failed part way: blocks it took may be held by nothing, so the next mount
    /// walks the tree instead of trusting the saved map.
    suspect: bool,
    /// Some data block may be shared (a K_REF record exists): releases consult the counts.
    shared: bool,
    /// Map groups changed since the last commit: an open-addressed set (u32::MAX empty).
    dirty: [u32; DIRTY],
    dirty_n: usize,
    last_touch: u32,
    /// `verify`'s note of where the last extent it passed ends.
    ext_end: core::cell::Cell<u64>,
    /// Where the next [`Fs::scrub_step`] goes on, and whether every tree node has been
    /// read since mount (a walked mount read them all).
    scrub_from: Option<Key>,
    scrubbed: bool,
    /// Active ephemeral in-RAM CoW `WorldEpoch` snapshots, kept sorted by ascending `seq`.
    epochs: [EpochEntry; MAX_EPOCHS],
    pub(crate) epoch_count: usize,
    epoch_seq: u32,
    /// Smallest generation among active epochs (`u64::MAX` when none are active).
    min_pinned_gen: u64,
    /// Coalesced blocks allocated after the oldest active epoch (freed on `rollback_epoch`).
    alloc_log: [AllocRun; EPOCH_ALLOC_CAP],
    alloc_len: usize,
    /// Coalesced pre-fork tree/data blocks retained while pinned by an active epoch.
    retain_log: [RetainRun; EPOCH_RETAIN_CAP],
    retain_len: usize,
}
const CACHE_INDEX_CAP: usize = 2048;
/// Max cache slot count for exact open-addressed indexing (<=75% load; 1024 slots = 50% load).
const CACHE_INDEX_MAX_EXACT: usize = 1536;
const INDEX_EMPTY: u16 = u16::MAX;
const DIRTY_SLOTS_CAP: usize = 64;
#[inline(always)]
fn hash_block(block: u64) -> usize {
    (block.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize & (CACHE_INDEX_CAP - 1)
}

fn bit(map: &[u64], i: u64) -> bool { map[(i / 64) as usize] >> (i % 64) & 1 == 1 }
fn set_bit(map: &mut [u64], i: u64, on: bool) {
    let w = &mut map[(i / 64) as usize];
    if on { *w |= 1 << (i % 64) } else { *w &= !(1 << (i % 64)) }
}

impl<'a, D: Device> Fs<'a, D> {
    /// Largest device this memory can track.
    pub fn capacity(mem: &Memory<'_>) -> u64 { (mem.used.len().min(mem.pending.len()) as u64) * 64 }

    /// A fresh filesystem, format 2. Destroys whatever the device held.
    pub fn format(dev: D, mem: Memory<'a>) -> Result<Self> { Self::format_version(dev, mem, VERSION) }
    /// A fresh filesystem of format `version` (1 or 2): format 1 for tests and tools that
    /// need a volume an older system wrote.
    pub fn format_version(mut dev: D, mem: Memory<'a>, version: u32) -> Result<Self> {
        if version != VERSION && version != VERSION_1 { return Err(Error::Corrupt); }
        let total = dev.blocks().min(Self::capacity(&mem));
        if total < RESERVED * 2 { return Err(Error::NoSpace); }
        mem.scratch.fill(0);
        for s in 0..SB_SLOTS { dev.write(s, mem.scratch).map_err(|_| Error::Io)?; }
        dev.flush().map_err(|_| Error::Io)?;
        let mut fs = Self::empty(dev, mem, total);
        fs.reset_maps();
        fs.v2 = version == VERSION;
        fs.map_full = fs.v2;
        fs.tx = 1;
        let (leaf, _) = fs.new_node(0)?;
        fs.unpin_all();
        fs.root = leaf;
        fs.next_id = ROOT + 1;
        fs.insert(Key { id: ROOT, kind: K_INODE, off: 0 }, &encode_inode(Kind::Dir, 0, 0))?;
        fs.commit()?;
        Ok(fs)
    }

    pub fn mount(mut dev: D, mem: Memory<'a>) -> Result<Self> {
        let total = dev.blocks().min(Self::capacity(&mem));
        let _ = &mut dev;
        let mut fs = Self::empty(dev, mem, total);
        fs.load()?;
        Ok(fs)
    }

    fn empty(dev: D, mem: Memory<'a>, total: u64) -> Self {
        let index_exact = mem.slots.len() <= CACHE_INDEX_MAX_EXACT;
        let use_lru = mem.slots.len() < LRU_NONE as usize;
        mem.slots.fill(Slot::EMPTY);
        Fs { dev, mem, total, root: 0, next_id: 0, generation: 0, tx: 0, free: 0, pending_count: 0, pending_span: (usize::MAX, 0), cursor: SB_SLOTS, meta_cursor: total.saturating_sub(1),
            lru_head: LRU_NONE, lru_tail: LRU_NONE, free_head: LRU_NONE, use_lru, next_fresh: 0,
            pinned_count: 0, dirty_data: 0,
            changed: false, edits: 0, poisoned: false, value: [0; VALUE_MAX], value_len: 0, sequential: (0, 0), misplaced: 0, heal_from: None,
            cache_index: [INDEX_EMPTY; CACHE_INDEX_CAP], index_exact,
            dirty_slots: [0; DIRTY_SLOTS_CAP], dirty_len: 0, dirty_overflow: false,
            fresh_tail: None, fresh_block: u64::MAX, no_stretch: u64::MAX,
            v2: true, map_full: false, suspect: false, shared: false, dirty: [u32::MAX; DIRTY], dirty_n: 0, last_touch: u32::MAX, ext_end: core::cell::Cell::new(0), scrub_from: None, scrubbed: false,
            epochs: [EpochEntry::EMPTY; MAX_EPOCHS], epoch_count: 0, epoch_seq: 0, min_pinned_gen: u64::MAX,
            alloc_log: [AllocRun::EMPTY; EPOCH_ALLOC_CAP], alloc_len: 0,
            retain_log: [RetainRun::EMPTY; EPOCH_RETAIN_CAP], retain_len: 0 }
    }

    fn reset_maps(&mut self) {
        self.mem.used.fill(0);
        self.mem.pending.fill(0);
        self.clear_dirty();
        self.pending_span = (usize::MAX, 0);
        for s in 0..SB_SLOTS { set_bit(self.mem.used, s, true); }
        self.free = self.total - SB_SLOTS;
        self.pending_count = 0;
        self.cursor = SB_SLOTS;
        self.meta_cursor = self.total - 1;
    }

    /// Read the newest valid superblock, then free space: from the saved map (format 2),
    /// or by walking the tree (format 1, or a commit whose map can't be trusted).
    fn load(&mut self) -> Result<()> {
        self.clear_all_slots();
        let mut best: Option<(u64, u64, u64, u64, u64)> = None;
        let mut saw_magic = false;
        let mut saw_newer = false;
        let sb_count = SB_SLOTS as usize;
        let sb_batched = self.dev.run_blocks() >= sb_count
            && self.mem.cache.len() >= sb_count
            && self.dev.read_run(0, self.mem.cache[..sb_count].as_flattened_mut()).is_ok();
        for s in 0..SB_SLOTS {
            let b: &[u8] = if sb_batched {
                &self.mem.cache[s as usize]
            } else {
                self.dev.read(s, self.mem.scratch).map_err(|_| Error::Io)?;
                &*self.mem.scratch
            };
            if get_u64(b, 0) != MAGIC_SB { continue; }
            saw_magic = true;
            let version = get_u64(b, 8);
            if checksum(&b[..56]) != get_u64(b, 56) { continue; }
            if version > VERSION as u64 { saw_newer = true; continue; }
            if version != VERSION as u64 && version != VERSION_1 as u64 { continue; }
            let (generation, root, next) = (get_u64(b, 16), get_u64(b, 24), get_u64(b, 32));
            let flags = if version == VERSION as u64 { get_u64(b, SB_FLAGS) } else { 0 };
            if best.map_or(true, |(g, ..)| generation > g) { best = Some((generation, root, next, version, flags)); }
        }
        let Some((generation, root, next, version, flags)) = best else {
            return Err(if saw_newer { Error::TooNew } else if saw_magic { Error::Corrupt } else { Error::Unformatted });
        };
        self.generation = generation;
        self.root = root;
        self.next_id = next;
        self.tx = generation + 1;
        self.changed = false;
        self.clear_epochs();
        self.reset_maps();
        self.misplaced = 0;
        self.heal_from = None;
        self.v2 = version == VERSION as u64;
        self.map_full = false;
        self.suspect = false;
        self.shared = self.v2 && self.any_shared()?;
        self.scrub_from = None;
        if self.v2 && flags & FLAG_MAP != 0 && flags & FLAG_HEAL == 0 {
            if self.load_map().is_ok() {
                // Nodes the map did not need are read later, between requests (`scrub_step`).
                self.scrubbed = false;
            } else {
                // Saved free-space map failed validation or read: reset free-space state
                // and fall back cleanly to walking the tree; rewrite the map on next commit.
                self.reset_maps();
                self.misplaced = 0;
                self.heal_from = None;
                self.walk_mark(root, 0, (None, None))?;
                self.map_full = true;
                self.scrubbed = true;
            }
        } else {
            self.walk_mark(root, 0, (None, None))?;
            // Written whole at the next commit, from what the walk found.
            self.map_full = self.v2;
            self.scrubbed = true;
        }
        self.poisoned = false;
        Ok(())
    }

    fn mark(&mut self, block: u64) -> Result<()> {
        if block < SB_SLOTS || block >= self.total || bit(self.mem.used, block) { return Err(Error::Corrupt); }
        set_bit(self.mem.used, block, true);
        self.free -= 1;
        Ok(())
    }
    /// A data block a block map names. On a volume with shared blocks a second map may
    /// name it too (the counts say how many; [`Fs::audit`] checks them).
    fn mark_data(&mut self, block: u64) -> Result<()> {
        if self.shared && block >= SB_SLOTS && block < self.total && bit(self.mem.used, block) { return Ok(()); }
        self.mark(block)
    }
    /// Marks the tree's blocks used, and counts records outside the range their parents
    /// give them ([`child_range`]): ones a lookup may miss, which [`Fs::heal`] puts back.
    fn walk_mark(&mut self, block: u64, depth: usize, range: (Option<Key>, Option<Key>)) -> Result<()> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        self.mark(block)?;
        let slot = self.fetch(block)?;
        let n = &self.mem.cache[slot];
        let (lvl, c) = (level(n), count(n));
        if lvl == 0 {
            // A leaf: nothing below fetches, so it is read in place (one cache lookup per
            // leaf, not per record: mount walks every record of the disk).
            for i in 0..c {
                let n = &self.mem.cache[slot];
                let k = key_at(n, i);
                if !in_range(k, range) { self.misplaced += 1; }
                if k.kind == K_BLOCK {
                    let data = get_u64(val_at(n, i), 0);
                    self.mark_data(data)?;
                } else if k.kind == K_EXT && k.id != SPACE {
                    let (start, len) = ext_shape(val_at(n, i))?;
                    for b in start..start + len { self.mark_data(b)?; }
                }
            }
            return Ok(());
        }
        self.pin(slot);
        self.prefetch_children(slot);
        self.unpin(slot);
        for i in 0..c {
            let slot = self.fetch(block)?;
            let n = &self.mem.cache[slot];
            let child = child_at(n, i);
            let inner = child_range(n, i, range);
            self.walk_mark(child, depth + 1, inner)?;
        }
        Ok(())
    }

    /// Finds the longest contiguous range `[start..end)` of unpinned, clean slots in
    /// `self.mem.slots` that satisfy `allow`.
    fn staging_range(&self, allow: impl Fn(usize, &Slot) -> bool) -> (usize, usize) {
        let mut best = (0usize, 0usize);
        let mut start = 0usize;
        for (i, s) in self.mem.slots.iter().enumerate() {
            if s.pins == 0 && !s.dirty && !s.is_data() && allow(i, s) {
                if i + 1 - start > best.1 - best.0 {
                    best = (start, i + 1);
                }
            } else {
                start = i + 1;
            }
        }
        best
    }

    /// Finds the first contiguous range of at least `want` unpinned clean slots satisfying
    /// `allow`, starting from `start_at` and stopping immediately once satisfied.
    fn staging_range_at_least(&self, want: usize, start_at: usize, allow: impl Fn(usize, &Slot) -> bool) -> (usize, usize) {
        let n = self.mem.slots.len();
        let mut best = (0usize, 0usize);
        let first_pass = start_at.min(n);
        for (lo, hi) in [(first_pass, n), (0, first_pass)] {
            let mut start = lo;
            for i in lo..hi {
                let s = &self.mem.slots[i];
                if s.pins == 0 && !s.dirty && !s.is_data() && allow(i, s) {
                    let len = i + 1 - start;
                    if len > best.1 - best.0 {
                        best = (start, i + 1);
                        if len >= want {
                            return best;
                        }
                    }
                } else {
                    start = i + 1;
                }
            }
        }
        best
    }

    /// Prefetches uncached children of an internal node in sorted, gap-bridged `read_run`
    /// batches using unpinned slots of `self.mem.cache` as staging memory.
    ///
    /// Only valid nodes (matching magic, owner, and checksum) are admitted into the cache;
    /// invalid or unreadable blocks are left uncached so `walk_mark` / `load_map`'s normal
    /// deterministic traversal reports the exact `Error::Corrupt` / `Error::Io`.
    fn prefetch_children(&mut self, parent_slot: usize) {
        let c = count(&self.mem.cache[parent_slot]);
        self.prefetch_children_range(parent_slot, 0, c);
    }

    pub(crate) fn prefetch_children_range(&mut self, parent_slot: usize, start: usize, end: usize) {
        let run_max = self.dev.run_blocks().min(WALK_SPAN_MAX);
        if run_max < 2 { return; }

        let mut children = [0u64; WALK_CHILDREN_MAX];
        let mut n = 0usize;
        let c = count(&self.mem.cache[parent_slot]);
        let end = end.min(c);
        for i in start..end {
            if n >= WALK_CHILDREN_MAX { break; }
            let b = child_at(&self.mem.cache[parent_slot], i);
            if b < SB_SLOTS || b >= self.total || self.find_slot(b).is_some() { continue; }
            children[n] = b;
            n += 1;
        }
        if n < 2 { return; }
        children[..n].sort_unstable();
        let mut uniq = 1usize;
        for i in 1..n {
            if children[i] != children[uniq - 1] {
                children[uniq] = children[i];
                uniq += 1;
            }
        }
        n = uniq;
        if n < 2 { return; }

        // Prefer empty or leaf (`level == 0`) slots so cached internal nodes stay warm.
        let (mut base, mut end) = self.staging_range(|i, s| {
            s.block == u64::MAX || level(&self.mem.cache[i]) == 0
        });
        if end - base < 2 {
            (base, end) = self.staging_range(|_, _| true);
        }
        if end - base < 2 { return; }

        let mut keep = base;
        let mut idx = 0usize;
        while idx < n {
            let room = end.saturating_sub(keep);
            let max_span = room.min(run_max);
            if max_span < 2 { break; }

            let first = children[idx];
            let mut last = first;
            let mut j = idx + 1;
            while j < n {
                let next = children[j];
                let gap = next - last - 1;
                let span = (next - first + 1) as usize;
                if gap > WALK_GAP_MAX || span > max_span { break; }
                last = next;
                j += 1;
            }

            if j - idx < 2 {
                idx = j;
                continue;
            }

            let span = (last - first + 1) as usize;
            for s in keep..keep + span {
                self.clear_slot(s);
            }
            let buf = self.mem.cache[keep..keep + span].as_flattened_mut();
            if self.dev.read_run(first, buf).is_ok() {
                let stage_base = keep;
                let group = &children[idx..j];
                let mut k = 0usize;
                while k < group.len() {
                    if k + 4 <= group.len() {
                        let b0 = group[k];
                        let b1 = group[k + 1];
                        let b2 = group[k + 2];
                        let b3 = group[k + 3];
                        let s0 = stage_base + (b0 - first) as usize;
                        let s1 = stage_base + (b1 - first) as usize;
                        let s2 = stage_base + (b2 - first) as usize;
                        let s3 = stage_base + (b3 - first) as usize;
                        let sums = node_sum_4([
                            &self.mem.cache[s0],
                            &self.mem.cache[s1],
                            &self.mem.cache[s2],
                            &self.mem.cache[s3],
                        ]);
                        for (lane, (b, src)) in [(b0, s0), (b1, s1), (b2, s2), (b3, s3)].into_iter().enumerate() {
                            let valid = {
                                let node = &self.mem.cache[src];
                                u32::from_le_bytes(node[..4].try_into().unwrap()) == MAGIC_NODE
                                    && get_u64(node, OFF_OWNER) == b
                                    && get_u64(node, OFF_SUM) == sums[lane]
                            };
                            if valid {
                                if src != keep {
                                    self.mem.cache.copy_within(src..src + 1, keep);
                                }
                                let flags = if level(&self.mem.cache[keep]) > 0 { SLOT_FLAG_INTERNAL } else { 0 };
                                self.install_slot(keep, Slot { block: b, tx: 0, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: false, flags });
                                keep += 1;
                            }
                        }
                        k += 4;
                        continue;
                    }
                    let b = group[k];
                    let src = stage_base + (b - first) as usize;
                    let valid = {
                        let node = &self.mem.cache[src];
                        u32::from_le_bytes(node[..4].try_into().unwrap()) == MAGIC_NODE
                            && get_u64(node, OFF_OWNER) == b
                            && get_u64(node, OFF_SUM) == node_sum(node)
                    };
                    if valid {
                        if src != keep {
                            self.mem.cache.copy_within(src..src + 1, keep);
                        }
                        let flags = if level(&self.mem.cache[keep]) > 0 { SLOT_FLAG_INTERNAL } else { 0 };
                        self.install_slot(keep, Slot { block: b, tx: 0, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: false, flags });
                        keep += 1;
                    }
                    k += 1;
                }
            }
            idx = j;
        }
    }

    // ---- block cache ----
    fn clear_all_slots(&mut self) {
        self.mem.slots.fill(Slot::EMPTY);
        self.cache_index.fill(INDEX_EMPTY);
        self.lru_head = LRU_NONE;
        self.lru_tail = LRU_NONE;
        self.free_head = LRU_NONE;
        self.next_fresh = 0;
        self.pinned_count = 0;
        self.dirty_data = 0;
        self.dirty_len = 0;
        self.dirty_overflow = false;
    }

    #[inline]
    fn free_remove(&mut self, i: usize) {
        if !self.use_lru || !self.mem.slots[i].is_in_free() { return; }
        let prev = self.mem.slots[i].prev;
        let next = self.mem.slots[i].next;
        if prev != LRU_NONE {
            self.mem.slots[prev as usize].next = next;
        } else {
            self.free_head = next;
        }
        if next != LRU_NONE {
            self.mem.slots[next as usize].prev = prev;
        }
        self.mem.slots[i].prev = LRU_NONE;
        self.mem.slots[i].next = LRU_NONE;
        self.mem.slots[i].flags &= !SLOT_FLAG_IN_FREE;
    }

    #[inline]
    fn free_push(&mut self, i: usize) {
        if !self.use_lru || self.mem.slots[i].is_in_free() || self.mem.slots[i].is_in_lru() { return; }
        let old_head = self.free_head;
        self.mem.slots[i].prev = LRU_NONE;
        self.mem.slots[i].next = old_head;
        self.mem.slots[i].flags |= SLOT_FLAG_IN_FREE;
        if old_head != LRU_NONE {
            self.mem.slots[old_head as usize].prev = i as u16;
        }
        self.free_head = i as u16;
    }

    #[inline]
    fn lru_remove(&mut self, i: usize) {
        if !self.use_lru || !self.mem.slots[i].is_in_lru() { return; }
        let prev = self.mem.slots[i].prev;
        let next = self.mem.slots[i].next;
        if prev != LRU_NONE {
            self.mem.slots[prev as usize].next = next;
        } else {
            self.lru_head = next;
        }
        if next != LRU_NONE {
            self.mem.slots[next as usize].prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.mem.slots[i].prev = LRU_NONE;
        self.mem.slots[i].next = LRU_NONE;
        self.mem.slots[i].flags &= !SLOT_FLAG_IN_LRU;
    }

    #[inline]
    fn lru_push_front(&mut self, i: usize) {
        if !self.use_lru { return; }
        let idx = i as u16;
        if self.mem.slots[i].is_in_lru() {
            if self.lru_head == idx { return; }
            self.lru_remove(i);
        }
        let old_head = self.lru_head;
        self.mem.slots[i].prev = LRU_NONE;
        self.mem.slots[i].next = old_head;
        self.mem.slots[i].flags |= SLOT_FLAG_IN_LRU;
        if old_head != LRU_NONE {
            self.mem.slots[old_head as usize].prev = idx;
        } else {
            self.lru_tail = idx;
        }
        self.lru_head = idx;
    }

    #[inline]
    fn index_insert(&mut self, block: u64, slot: usize) {
        let mask = CACHE_INDEX_CAP - 1;
        let mut pos = hash_block(block);
        if !self.index_exact {
            if slot < INDEX_EMPTY as usize {
                self.cache_index[pos] = slot as u16;
            }
            return;
        }
        loop {
            let entry = self.cache_index[pos];
            if entry == INDEX_EMPTY || entry as usize == slot {
                self.cache_index[pos] = slot as u16;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn index_remove(&mut self, block: u64, slot: usize) {
        if !self.index_exact || block == u64::MAX { return; }
        let mask = CACHE_INDEX_CAP - 1;
        let mut pos = hash_block(block);
        loop {
            let entry = self.cache_index[pos];
            if entry == INDEX_EMPTY { return; }
            if entry as usize == slot { break; }
            pos = (pos + 1) & mask;
        }
        // Knuth Algorithm R backward-shift deletion: zero tombstones, O(1) forever.
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let entry = self.cache_index[cur];
            if entry == INDEX_EMPTY {
                self.cache_index[hole] = INDEX_EMPTY;
                return;
            }
            let home = hash_block(self.mem.slots[entry as usize].block);
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.cache_index[hole] = entry;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    #[inline]
    fn clear_slot(&mut self, i: usize) {
        let old = self.mem.slots[i];
        if old.block != u64::MAX {
            self.index_remove(old.block, i);
            self.lru_remove(i);
            if old.dirty && old.is_data() {
                self.dirty_data -= 1;
            }
            if old.pins != 0 {
                self.pinned_count = self.pinned_count.saturating_sub(old.pins as usize);
            }
            self.mem.slots[i] = Slot::EMPTY;
            self.free_push(i);
        } else if !old.is_in_free() && i < self.next_fresh {
            self.mem.slots[i] = Slot::EMPTY;
            self.free_push(i);
        }
    }

    #[inline]
    fn install_slot(&mut self, i: usize, slot: Slot) {
        if self.mem.slots[i].block != u64::MAX {
            self.clear_slot(i);
        }
        self.free_remove(i);
        self.mem.slots[i] = slot;
        if slot.block != u64::MAX {
            self.index_insert(slot.block, i);
            self.lru_push_front(i);
        }
    }

    #[inline]
    fn rebind_slot(&mut self, i: usize, new_block: u64) {
        let old_block = self.mem.slots[i].block;
        if old_block != u64::MAX {
            self.index_remove(old_block, i);
        }
        self.mem.slots[i].block = new_block;
        self.index_insert(new_block, i);
        self.lru_push_front(i);
    }

    #[inline]
    fn track_dirty(&mut self, i: usize) {
        if self.mem.slots[i].is_listed() { return; }
        if i > u16::MAX as usize || self.dirty_len >= DIRTY_SLOTS_CAP {
            self.dirty_overflow = true;
            return;
        }
        self.mem.slots[i].flags |= SLOT_FLAG_LISTED;
        self.dirty_slots[self.dirty_len] = i as u16;
        self.dirty_len += 1;
    }

    #[inline]
    fn mark_slot_clean(&mut self, i: usize) {
        if self.mem.slots[i].dirty {
            self.mem.slots[i].dirty = false;
            if self.mem.slots[i].is_data() {
                self.dirty_data -= 1;
            }
        }
    }

    #[inline]
    fn find_slot(&self, block: u64) -> Option<usize> {
        let mask = CACHE_INDEX_CAP - 1;
        let mut pos = hash_block(block);
        if self.index_exact {
            loop {
                let entry = self.cache_index[pos];
                if entry == INDEX_EMPTY { return None; }
                let idx = entry as usize;
                if self.mem.slots[idx].block == block { return Some(idx); }
                pos = (pos + 1) & mask;
            }
        }
        let entry = self.cache_index[pos];
        if entry != INDEX_EMPTY {
            let idx = entry as usize;
            if self.mem.slots.get(idx).is_some_and(|s| s.block == block) { return Some(idx); }
        }
        self.mem.slots.iter().position(|s| s.block == block)
    }

    #[inline]
    fn find_data_slot(&self, block: u64) -> Option<usize> {
        self.find_slot(block).filter(|&i| self.mem.slots[i].is_data())
    }

    fn victim(&mut self) -> Result<usize> {
        let n = self.mem.slots.len();
        if n == 0 { return Err(Error::Corrupt); }
        if self.use_lru {
            // 1. O(1) free slot from recycled list (stays on free_head until install_slot).
            if self.free_head != LRU_NONE {
                return Ok(self.free_head as usize);
            }
            // 2. O(1) untouched fresh slot (pushed onto free_head so errors never orphan it).
            while self.next_fresh < n {
                let idx = self.next_fresh;
                self.next_fresh += 1;
                let s = self.mem.slots[idx];
                if s.block == u64::MAX && s.pins == 0 && !s.is_in_free() {
                    self.free_push(idx);
                    return Ok(idx);
                }
            }
            // 3. Cache full: O(1) exact LRU eviction from `lru_tail`, preferring clean slots
            //    so dirty writes stay coalesced for `write_dirty_run` at commit time.
            let mut dirty_cand: Option<usize> = None;
            let mut cur = self.lru_tail;
            while cur != LRU_NONE {
                let idx = cur as usize;
                let s = self.mem.slots[idx];
                cur = s.prev;
                if s.pins != 0 { continue; }
                if !s.dirty {
                    self.clear_slot(idx);
                    return Ok(idx);
                }
                if dirty_cand.is_none() {
                    dirty_cand = Some(idx);
                }
            }
            let idx = dirty_cand.ok_or(Error::Corrupt)?;
            if self.mem.slots[idx].dirty { self.write_slot(idx)?; }
            self.clear_slot(idx);
            return Ok(idx);
        }
        // Fallback for giant caches (>= 65,535 slots).
        let mut dirty_cand: Option<usize> = None;
        for (i, s) in self.mem.slots.iter().enumerate() {
            if s.pins != 0 { continue; }
            if s.block == u64::MAX { return Ok(i); }
            if !s.dirty { self.clear_slot(i); return Ok(i); }
            if dirty_cand.is_none() { dirty_cand = Some(i); }
        }
        let idx = dirty_cand.ok_or(Error::Corrupt)?;
        if self.mem.slots[idx].dirty { self.write_slot(idx)?; }
        self.clear_slot(idx);
        Ok(idx)
    }
    fn write_slot(&mut self, i: usize) -> Result<()> {
        let block = self.mem.slots[i].block;
        if !self.mem.slots[i].is_data() {
            let sum = node_sum(&self.mem.cache[i]);
            put_u64(&mut self.mem.cache[i], OFF_SUM, sum);
        }
        self.dev.write(block, &self.mem.cache[i]).map_err(|_| Error::Io)?;
        self.mark_slot_clean(i);
        Ok(())
    }
    #[inline]
    fn touch(&mut self, i: usize) { self.lru_push_front(i); }
    fn fetch(&mut self, block: u64) -> Result<usize> { self.fetch_from(block, None) }
    fn fetch_from(&mut self, block: u64, prefetched: Option<&[u8; BLOCK]>) -> Result<usize> {
        if let Some(i) = self.find_slot(block) {
            if self.mem.slots[i].is_data() { return Err(Error::Corrupt); }
            self.touch(i);
            return Ok(i);
        }
        if block < SB_SLOTS || block >= self.total { return Err(Error::Corrupt); }
        let i = self.victim()?;
        if let Some(bytes) = prefetched {
            self.mem.cache[i].copy_from_slice(bytes);
        } else {
            self.dev.read(block, &mut self.mem.cache[i]).map_err(|_| Error::Io)?;
        }
        let n = &self.mem.cache[i];
        if u32::from_le_bytes(n[..4].try_into().unwrap()) != MAGIC_NODE || get_u64(n, OFF_OWNER) != block
            || get_u64(n, OFF_SUM) != node_sum(n) { return Err(Error::Corrupt); }
        let flags = if level(n) > 0 { SLOT_FLAG_INTERNAL } else { 0 };
        self.install_slot(i, Slot { block, tx: 0, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: false, flags });
        Ok(i)
    }
    #[inline]
    fn pin(&mut self, i: usize) { self.mem.slots[i].pins += 1; self.pinned_count += 1; }
    #[inline]
    fn unpin(&mut self, i: usize) { self.mem.slots[i].pins -= 1; self.pinned_count -= 1; }
    #[inline]
    fn unpin_all(&mut self) {
        if self.pinned_count == 0 { return; }
        for s in self.mem.slots.iter_mut() { s.pins = 0; }
        self.pinned_count = 0;
    }

    fn mark_alloc(&mut self, block: u64) -> Result<()> {
        if self.epoch_count > 0 {
            self.record_epoch_alloc(block)?;
        }
        set_bit(self.mem.used, block, true);
        self.touched(block);
        self.free -= 1;
        Ok(())
    }
    fn alloc(&mut self) -> Result<u64> {
        if self.free == 0 { return Err(Error::NoSpace); }
        for _ in 0..2 {
            let mut at = self.cursor;
            while at < self.total {
                let w_idx = (at / 64) as usize;
                let bit_off = (at % 64) as u32;
                let shifted = self.mem.used[w_idx] >> bit_off;
                if shifted == (u64::MAX >> bit_off) {
                    at = (w_idx as u64 + 1) * 64;
                    continue;
                }
                let free_bit = at + shifted.trailing_ones() as u64;
                if free_bit < self.total {
                    self.mark_alloc(free_bit)?;
                    self.cursor = free_bit + 1;
                    return Ok(free_bit);
                }
                break;
            }
            self.cursor = SB_SLOTS;
        }
        Err(Error::NoSpace)
    }
    /// A block for the tree, searched from the top of the disk downwards. File data
    /// grows upwards from the bottom (`alloc`, `alloc_data`), so a file appended to
    /// over many commits stays side by side on disk instead of being cut into pieces
    /// by each commit's copied tree blocks. Only where blocks go changes: free space
    /// is still what the tree says, and nothing committed is reused before the commit
    /// that stops using it, so the on-disk format and crash guarantees are the same.
    fn alloc_meta(&mut self) -> Result<u64> {
        if self.free == 0 { return Err(Error::NoSpace); }
        for _ in 0..2 {
            let mut at = self.meta_cursor;
            while at >= SB_SLOTS {
                let w_idx = (at / 64) as usize;
                let bit_off = (at % 64) as u32;
                let high_mask = if bit_off == 63 { 0 } else { !((1u64 << (bit_off + 1)) - 1) };
                let w = self.mem.used[w_idx] | high_mask;
                if w == u64::MAX {
                    if w_idx == 0 { break; }
                    at = (w_idx as u64) * 64 - 1;
                    continue;
                }
                let free_bit = (w_idx as u64) * 64 + (63 - w.leading_ones() as u64);
                if free_bit >= SB_SLOTS {
                    self.mark_alloc(free_bit)?;
                    self.meta_cursor = free_bit.saturating_sub(1).max(SB_SLOTS);
                    return Ok(free_bit);
                }
                break;
            }
            self.meta_cursor = self.total - 1;
        }
        Err(Error::NoSpace)
    }
    /// A block for file data, at `hint` (just past the file's previous block) or the
    /// first free block shortly after it, so appends continue where the file ended.
    /// Elsewhere (`alloc`) when that stretch is taken.
    fn alloc_data(&mut self, hint: u64) -> Result<u64> {
        if hint >= SB_SLOTS && self.free > RESERVED {
            let end = hint.saturating_add(NEAR).min(self.total);
            for at in hint..end {
                if !bit(self.mem.used, at) {
                    self.mark_alloc(at)?;
                    self.cursor = at + 1;
                    return Ok(at);
                }
            }
        }
        // Nothing free just past the file's last block: start the next blocks where a
        // long free stretch begins, so the ones after can line up behind them. First
        // fit from the cursor would drop a streaming file into the one-block holes an
        // old scattered file left, a few blocks apart all the way along.
        if let Some(at) = self.free_stretch() {
            self.mark_alloc(at)?;
            self.cursor = at + 1;
            return Ok(at);
        }
        self.alloc()
    }
    /// The first block of STRETCH_WORDS whole free bitmap words (256 blocks, 1 MiB) from
    /// the cursor on, wrapping once. If `self.cursor` already sits at the start of a clean
    /// free tail followed by STRETCH_WORDS whole free words (1+ MiB contiguous ahead), keep
    /// allocating right at `self.cursor` so consecutive small files stay contiguous (coalescing
    /// into `write_run`) while large streams still get a full 1+ MiB runway. A search that
    /// finds none is not repeated until the next commit frees blocks.
    fn free_stretch(&mut self) -> Option<u64> {
        if self.free <= RESERVED || self.no_stretch == self.tx { return None; }
        let words = ((self.total / 64) as usize).min(self.mem.used.len());
        let first = (SB_SLOTS as usize).div_ceil(64);
        let cur_w = (self.cursor / 64) as usize;
        let cur_b = (self.cursor % 64) as u32;
        if self.cursor >= SB_SLOTS
            && cur_w + STRETCH_WORDS < words
            && (self.mem.used[cur_w] >> cur_b) == 0
            && self.mem.used[cur_w + 1..cur_w + 1 + STRETCH_WORDS].iter().all(|&w| w == 0)
        {
            return Some(self.cursor);
        }
        let start = cur_w.clamp(first, words.max(first));
        for (lo, hi) in [(start, words), (first, start)] {
            let mut run = 0usize;
            for w in lo..hi {
                if self.mem.used[w] == 0 { run += 1; } else { run = 0; continue; }
                if run == STRETCH_WORDS { return Some(((w + 1 - run) * 64) as u64); }
            }
        }
        self.no_stretch = self.tx;
        None
    }
    /// The disk block just past file block `index - 1`: where block `index` should go.
    fn data_hint(&mut self, id: u64, index: u64) -> Result<u64> {
        if index == 0 { return Ok(0); }
        Ok(self.block_at(id, index - 1)?.map_or(0, |(b, _)| b + 1))
    }
    /// Takes exactly `block` if it is free, to grow a run of file data.
    fn take(&mut self, block: u64) -> bool {
        if block >= self.total || self.free <= RESERVED || bit(self.mem.used, block) { return false; }
        if self.mark_alloc(block).is_err() { return false; }
        self.cursor = block + 1;
        true
    }
    /// Free once the commit that stops using it is on disk.
    fn release(&mut self, block: u64) {
        if self.dirty_data > 0 {
            if let Some(slot) = self.find_data_slot(block) {
                if self.epoch_count == 0 || self.mem.slots[slot].tx > self.max_pinned_gen() {
                    self.clear_slot(slot);
                }
            }
        }
        if self.fresh_block == block {
            self.fresh_tail = None;
            self.fresh_block = u64::MAX;
        }
        if !bit(self.mem.pending, block) {
            set_bit(self.mem.pending, block, true);
            self.touched(block);
            self.pending_count += 1;
            let w = (block / 64) as usize;
            self.pending_span = (self.pending_span.0.min(w), self.pending_span.1.max(w + 1));
        }
    }
    fn new_node(&mut self, lvl: u8) -> Result<(u64, usize)> {
        let block = self.alloc_meta()?;
        let i = self.victim()?;
        let tx = self.tx;
        node_init(&mut self.mem.cache[i], lvl, tx, block);
        let flags = if lvl > 0 { SLOT_FLAG_INTERNAL } else { 0 };
        self.install_slot(i, Slot { block, tx, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: true, flags });
        self.track_dirty(i);
        Ok((block, i))
    }
    /// The node as this transaction may change it: itself if already this
    /// transaction's, otherwise a copy at a new block.
    fn writable(&mut self, block: u64) -> Result<(u64, usize)> {
        let i = self.fetch(block)?;
        let node_gen = gen_of(&self.mem.cache[i]);
        self.track_dirty(i);
        if node_gen == self.tx { self.mem.slots[i].dirty = true; return Ok((block, i)); }
        let pinned_by_epoch = self.epoch_count > 0 && node_gen <= self.max_pinned_gen();
        self.pin(i);
        let copy = self.alloc_meta();
        if let Err(e) = copy { self.unpin(i); return Err(e); }
        let copy = copy.unwrap();
        if pinned_by_epoch {
            if let Err(e) = self.retain_blocks(block, 1, node_gen) {
                self.unpin(i);
                return Err(e);
            }
            if self.mem.slots[i].dirty {
                // Pre-fork dirty node is not yet on disk: keep slot `i` untouched and copy into a new slot.
                let j = match self.victim() {
                    Ok(j) => j,
                    Err(e) => { self.unpin(i); return Err(e); }
                };
                self.unpin(i);
                let (dst, src) = two_mut(self.mem.cache, j, i);
                dst.copy_from_slice(src);
                let tx = self.tx;
                put_u64(dst, OFF_GEN, tx);
                put_u64(dst, OFF_OWNER, copy);
                let flags = if level(dst) > 0 { SLOT_FLAG_INTERNAL } else { 0 };
                self.install_slot(j, Slot { block: copy, tx, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: true, flags });
                self.track_dirty(j);
                return Ok((copy, j));
            }
            self.unpin(i);
        } else {
            self.unpin(i);
            self.release(block);
        }
        let tx = self.tx;
        let n = &mut self.mem.cache[i];
        put_u64(n, OFF_GEN, tx);
        put_u64(n, OFF_OWNER, copy);
        self.rebind_slot(i, copy);
        self.mem.slots[i].dirty = true;
        self.track_dirty(i);
        Ok((copy, i))
    }
    fn drop_node(&mut self, block: u64, i: usize) -> Result<()> {
        let node_gen = gen_of(&self.mem.cache[i]);
        let mine = node_gen == self.tx;
        if mine {
            self.clear_slot(i);
            set_bit(self.mem.used, block, false);
            self.touched(block);
            self.free += 1;
            return Ok(());
        }
        if self.epoch_count > 0 && node_gen <= self.max_pinned_gen() {
            self.retain_blocks(block, 1, node_gen)?;
            if !self.mem.slots[i].dirty {
                self.clear_slot(i);
            }
            return Ok(());
        }
        self.clear_slot(i);
        self.release(block);
        Ok(())
    }

    // ---- tree ----
    fn insert(&mut self, k: Key, val: &[u8]) -> Result<()> {
        self.changed = true;
        self.edits += 1;
        let root = self.root;
        let result = self.insert_in(root, k, val, 0);
        self.unpin_all();
        let (new_root, split) = result?;
        self.root = new_root;
        if let Some((sk, right)) = split {
            let (block, i) = self.new_node(0)?;
            let child_level = { let c = self.fetch(new_root)?; level(&self.mem.cache[c]) };
            let i = self.find_slot(block).unwrap_or(i);
            let n = &mut self.mem.cache[i];
            n[OFF_LEVEL] = child_level + 1;
            self.mem.slots[i].flags |= SLOT_FLAG_INTERNAL;
            insert_at(n, 0, Key { id: 0, kind: 0, off: 0 }, &new_root.to_le_bytes());
            insert_at(n, 1, sk, &right.to_le_bytes());
            self.root = block;
        }
        Ok(())
    }
    fn insert_in(&mut self, block: u64, k: Key, val: &[u8], depth: usize) -> Result<(u64, Option<(Key, u64)>)> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let (new_block, i) = self.writable(block)?;
        self.pin(i);
        if level(&self.mem.cache[i]) == 0 {
            let n = &mut self.mem.cache[i];
            let at = lower_bound(n, k);
            if at < count(n) && key_at(n, at) == k { remove_at(n, at); }
            let split = self.place(i, k, val)?;
            self.unpin(i);
            return Ok((new_block, split));
        }
        let at = child_index(&self.mem.cache[i], k);
        // A key below the first separator goes to the first child; the separator comes
        // down to it, so it stays at or below everything that child holds and a split
        // of that child can only land after it.
        if at == 0 && k < key_at(&self.mem.cache[i], 0) {
            let n = &mut self.mem.cache[i];
            let rec = rec_at(n, 0);
            n[rec..rec + KEY_BYTES].copy_from_slice(&k.bytes());
            self.mem.slots[i].dirty = true;
        }
        let child = child_at(&self.mem.cache[i], at);
        let (new_child, child_split) = self.insert_in(child, k, val, depth + 1)?;
        set_child(&mut self.mem.cache[i], at, new_child);
        self.mem.slots[i].dirty = true;
        let split = match child_split {
            Some((sk, right)) => self.place(i, sk, &right.to_le_bytes())?,
            None => None,
        };
        self.unpin(i);
        Ok((new_block, split))
    }
    /// Put a record in a pinned node, splitting it if needed.
    fn place(&mut self, i: usize, k: Key, val: &[u8]) -> Result<Option<(Key, u64)>> {
        self.mem.slots[i].dirty = true;
        if fits(&self.mem.cache[i], val.len()) {
            let at = lower_bound(&self.mem.cache[i], k);
            insert_at(&mut self.mem.cache[i], at, k, val);
            return Ok(None);
        }
        let lvl = level(&self.mem.cache[i]);
        let (right_block, r) = self.new_node(lvl)?;
        self.pin(r);
        let (a, b) = two_mut(self.mem.cache, i, r);
        let sk = split_into(a, b);
        let target = if k < sk { i } else { r };
        let at = lower_bound(&self.mem.cache[target], k);
        insert_at(&mut self.mem.cache[target], at, k, val);
        self.unpin(r);
        Ok(Some((sk, right_block)))
    }
    fn remove(&mut self, k: Key) -> Result<()> {
        self.changed = true;
        self.edits += 1;
        let root = self.root;
        let result = self.remove_in(root, k, 0);
        self.unpin_all();
        let (mut new_root, empty) = result?;
        if empty {
            let (block, _) = self.new_node(0)?;
            new_root = block;
        }
        // Collapse a root with one child.
        loop {
            let i = self.fetch(new_root)?;
            let n = &self.mem.cache[i];
            if level(n) == 0 || count(n) != 1 { break; }
            let child = child_at(n, 0);
            self.drop_node(new_root, i)?;
            new_root = child;
        }
        self.root = new_root;
        Ok(())
    }
    fn remove_in(&mut self, block: u64, k: Key, depth: usize) -> Result<(u64, bool)> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let (new_block, i) = self.writable(block)?;
        self.pin(i);
        if level(&self.mem.cache[i]) == 0 {
            let n = &mut self.mem.cache[i];
            let at = lower_bound(n, k);
            if at >= count(n) || key_at(n, at) != k { return Err(Error::NotFound); }
            remove_at(n, at);
            self.unpin(i);
            if count(&self.mem.cache[i]) == 0 { self.drop_node(new_block, i)?; return Ok((new_block, true)); }
            return Ok((new_block, false));
        }
        let at = child_index(&self.mem.cache[i], k);
        let child = child_at(&self.mem.cache[i], at);
        let (new_child, empty) = self.remove_in(child, k, depth + 1)?;
        if empty {
            let n = &mut self.mem.cache[i];
            let floor = key_at(n, at);
            remove_at(n, at);
            // The first separator is this node's floor: every key routed here that is
            // below the next child's separator belongs to the new first child. Leaving
            // the next child's own (higher) key there let a later split of that child
            // put its right half in front of it, and lookups of everything in the left
            // half then missed (the x17's overwritten /bin files: names left, inodes gone).
            if at == 0 && count(n) > 0 /* keep floor */ {
                let rec = rec_at(n, 0);
                n[rec..rec + KEY_BYTES].copy_from_slice(&floor.bytes());
            }
        } else { set_child(&mut self.mem.cache[i], at, new_child); }
        self.unpin(i);
        if count(&self.mem.cache[i]) == 0 { self.drop_node(new_block, i)?; return Ok((new_block, true)); }
        Ok((new_block, false))
    }
    /// The first record at or after `k`, with its value in `self.value`.
    fn seek(&mut self, k: Key) -> Result<Option<Key>> { let root = self.root; self.seek_in(root, k, 0) }
    fn seek_in(&mut self, block: u64, k: Key, depth: usize) -> Result<Option<Key>> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let i = self.fetch(block)?;
        let n = &self.mem.cache[i];
        if level(n) == 0 {
            let at = lower_bound(n, k);
            if at >= count(n) { return Ok(None); }
            let found = key_at(n, at);
            let v = val_at(n, at);
            self.value_len = v.len();
            self.value[..v.len()].copy_from_slice(v);
            return Ok(Some(found));
        }
        let (start, c) = (child_index(n, k), count(n));
        for at in start..c {
            let i = self.fetch(block)?;
            let child = child_at(&self.mem.cache[i], at);
            if let Some(found) = self.seek_in(child, k, depth + 1)? { return Ok(Some(found)); }
        }
        Ok(None)
    }
    fn get(&mut self, k: Key) -> Result<bool> { Ok(self.seek(k)? == Some(k)) }
    /// The leaf slot and position of the first record at or after `k`, as `seek` finds it.
    fn seek_leaf(&mut self, block: u64, k: Key, until: Key, depth: usize, window: &mut LeafWindow<'_>) -> Result<Option<(usize, usize)>> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let i = self.fetch_from(block, window.get(block))?;
        let n = &self.mem.cache[i];
        if level(n) == 0 {
            let at = lower_bound(n, k);
            return Ok(if at < count(n) { Some((i, at)) } else { None });
        }
        let (start, c) = (child_index(n, k), count(n));
        for at in start..c {
            let i = self.fetch(block)?;
            let child = child_at(&self.mem.cache[i], at);
            if !window.bytes.is_empty() && level(&self.mem.cache[i]) == 1
                && window.get(child).is_none() && self.find_slot(child).is_none() {
                window.prefetch(&mut self.dev, self.total, &self.mem.cache[i], at, until);
            }
            if let Some(found) = self.seek_leaf(child, k, until, depth + 1, window)? { return Ok(Some(found)); }
        }
        Ok(None)
    }
    /// The block records of file `id` from block `index` on, in order, while they are all
    /// present and `each(k, disk block, checksum)` says go on; at most `max`. One tree
    /// descent per leaf instead of one per 4 KiB block. Returns how many it gave.
    fn walk_blocks(&mut self, id: u64, index: u64, max: usize, scratch: &mut [u8], mut each: impl FnMut(usize, u64, u64) -> bool) -> Result<usize> {
        // Direct device readers (`read_run`, `block_map*`, `share_unchanged`) read blocks
        // from `self.dev`, so flush any buffered uncommitted data blocks first.
        if self.dirty_data > 0 {
            self.flush_dirty_data()?;
        }
        // A dirty node can be written on eviction while walking. Only retain a
        // disk snapshot while this transaction's tree is fully committed.
        let mut window = LeafWindow::new(if self.changed { &mut [] } else { scratch });
        let mut n = 0usize;
        while n < max {
            let cur = index + n as u64;
            // Extents: the one holding `cur` starts at most EXT_MAX - 1 blocks before it,
            // and the next ones follow in the same leaf.
            let from = Key { id, kind: K_EXT, off: cur.saturating_sub(EXT_MAX as u64 - 1) };
            let until = Key { id, kind: K_EXT, off: index.saturating_add(max as u64) };
            let root = self.root;
            let before = n;
            if let Some((i, mut at)) = self.seek_leaf(root, from, until, 0, &mut window)? {
                let node = &self.mem.cache[i];
                let c = count(node);
                while at < c && n < max {
                    let k = key_at(node, at);
                    if k.id != id || k.kind != K_EXT { break; }
                    let v = val_at(node, at);
                    let (start, len) = ext_shape(v)?;
                    let want = index + n as u64;
                    if k.off + len <= want { at += 1; continue; }
                    if k.off > want { break; }
                    let mut j = want - k.off;
                    while j < len && n < max {
                        if !each(n, start + j, get_u64(v, 8 + 8 * j as usize)) { return Ok(n); }
                        n += 1;
                        j += 1;
                    }
                    at += 1;
                }
            }
            if n > before { continue; }
            // The leaf held only extents that end before `cur`: look it up directly.
            if let Some((off, len, start)) = self.find_ext(id, cur)? {
                let mut j = cur - off;
                while j < len && n < max {
                    if !each(n, start + j, get_u64(&self.value, 8 + 8 * j as usize)) { return Ok(n); }
                    n += 1;
                    j += 1;
                }
                continue;
            }
            // Format 1 records, one per block.
            let (got, stopped) = self.walk_legacy(id, cur, max - n, &mut window, |k, b, sum| each(n + k, b, sum))?;
            n += got;
            if stopped || got == 0 { return Ok(n); }
        }
        Ok(n)
    }
    /// Format 1 block records of file `id` from `index`, in order while all present: how
    /// many it gave, and whether `each` stopped it.
    fn walk_legacy(&mut self, id: u64, index: u64, max: usize, window: &mut LeafWindow<'_>, mut each: impl FnMut(usize, u64, u64) -> bool) -> Result<(usize, bool)> {
        let until = Key { id, kind: K_BLOCK, off: index.saturating_add(max as u64) };
        let mut n = 0usize;
        while n < max {
            let want = Key { id, kind: K_BLOCK, off: index + n as u64 };
            let root = self.root;
            let Some((i, mut at)) = self.seek_leaf(root, want, until, 0, window)? else { return Ok((n, false)) };
            let node = &self.mem.cache[i];
            let c = count(node);
            let before = n;
            while at < c && n < max {
                if key_at(node, at) != (Key { id, kind: K_BLOCK, off: index + n as u64 }) { return Ok((n, false)); }
                let v = val_at(node, at);
                if v.len() < 16 { return Err(Error::Corrupt); }
                if !each(n, get_u64(v, 0), get_u64(v, 8)) { return Ok((n, true)); }
                n += 1;
                at += 1;
            }
            if n == before { return Ok((n, false)); }
        }
        Ok((n, false))
    }

    // ---- files ----
    fn check(&self) -> Result<()> { if self.poisoned { Err(Error::Poisoned) } else { Ok(()) } }
    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.check()?;
        let edits = self.edits;
        let result = f(self);
        if matches!(result, Err(Error::Io | Error::Corrupt)) { self.poisoned = true; }
        // An edit that stopped part way may hold blocks nothing names; if this is
        // committed rather than rolled back, the next mount walks the tree.
        if result.is_err() && self.edits != edits { self.suspect = true; }
        result
    }
    /// A directory entry names `id` but no inode is stored for it.
    fn dangling(&mut self, id: u64) -> Result<bool> { Ok(!self.get(Key { id, kind: K_INODE, off: 0 })?) }
    fn inode(&mut self, id: u64) -> Result<(Kind, u64, u64)> {
        if !self.get(Key { id, kind: K_INODE, off: 0 })? { return Err(Error::NotFound); }
        decode_inode(&self.value[..self.value_len])
    }
    fn lookup_in(&mut self, dir: u64, name: &[u8]) -> Result<Option<(u64, u64)>> {
        let mut off = name_hash(name);
        loop {
            let k = Key { id: dir, kind: K_DIRENT, off };
            if !self.get(k)? { return Ok(None); }
            if &self.value[9..self.value_len] == name { return Ok(Some((get_u64(&self.value, 0), off))); }
            off = off.wrapping_add(1);
        }
    }
    fn valid_name(name: &[u8]) -> Result<()> {
        if name.is_empty() || name.len() > NAME_MAX || name == b"." || name == b".." || name.iter().any(|b| *b == b'/' || *b == 0) { return Err(Error::Name); }
        Ok(())
    }
    /// The directory holding the last part of `path`, and that part.
    fn parent<'p>(&mut self, path: &'p [u8]) -> Result<(u64, &'p [u8])> { self.parent_from(ROOT, path) }
    /// As `parent`, for a path that starts at the directory `base` instead of the root.
    fn parent_from<'p>(&mut self, base: u64, path: &'p [u8]) -> Result<(u64, &'p [u8])> {
        let trimmed = trim(path);
        if trimmed.is_empty() { return Err(Error::Name); }
        let (head, name) = match trimmed.iter().rposition(|b| *b == b'/') {
            Some(i) => (&trimmed[..i], &trimmed[i + 1..]),
            None => (&trimmed[..0], trimmed),
        };
        Self::valid_name(name)?;
        let dir = self.walk_from(base, head)?;
        if self.inode(dir)?.0 != Kind::Dir { return Err(Error::NotDir); }
        Ok((dir, name))
    }
    /// The object `path` names from the object `base`. Every part is a plain name
    /// (`valid_name` refuses `.` and `..`), and there are no links, so the walk only
    /// goes down: what it finds is `base` or inside it.
    fn walk_from(&mut self, base: u64, path: &[u8]) -> Result<u64> {
        let mut at = base;
        for part in trim(path).split(|b| *b == b'/').filter(|p| !p.is_empty()) {
            Self::valid_name(part)?;
            if self.inode(at)?.0 != Kind::Dir { return Err(Error::NotDir); }
            at = self.lookup_in(at, part)?.ok_or(Error::NotFound)?.0;
        }
        Ok(at)
    }
    fn add_entry(&mut self, dir: u64, name: &[u8], child: u64, kind: Kind) -> Result<()> {
        let mut off = name_hash(name);
        while self.get(Key { id: dir, kind: K_DIRENT, off })? { off = off.wrapping_add(1); }
        let mut v = [0u8; VALUE_MAX];
        put_u64(&mut v, 0, child);
        v[8] = (kind == Kind::Dir) as u8;
        v[9..9 + name.len()].copy_from_slice(name);
        self.insert(Key { id: dir, kind: K_DIRENT, off }, &v[..9 + name.len()])
    }
    /// Removing a hash-probed entry must not break the chain behind it: later entries
    /// move up, so a lookup stops only at a true gap.
    fn drop_entry(&mut self, dir: u64, mut off: u64) -> Result<()> {
        self.remove(Key { id: dir, kind: K_DIRENT, off })?;
        loop {
            let next = off.wrapping_add(1);
            if !self.get(Key { id: dir, kind: K_DIRENT, off: next })? { return Ok(()); }
            let len = self.value_len;
            let mut v = [0u8; VALUE_MAX];
            v[..len].copy_from_slice(&self.value[..len]);
            let home = name_hash(&v[9..len]);
            if home > off { return Ok(()); }
            self.remove(Key { id: dir, kind: K_DIRENT, off: next })?;
            self.insert(Key { id: dir, kind: K_DIRENT, off }, &v[..len])?;
            off = next;
        }
    }
    fn create_at(&mut self, path: &[u8], kind: Kind, now: u64) -> Result<u64> { self.create_from(ROOT, path, kind, now) }
    fn create_from(&mut self, base: u64, path: &[u8], kind: Kind, now: u64) -> Result<u64> {
        let (dir, name) = self.parent_from(base, path)?;
        if let Some((old, off)) = self.lookup_in(dir, name)? {
            // An entry whose object is gone (a cut-short write left it) is not in the way.
            if !self.dangling(old)? { return Err(Error::Exists); }
            self.drop_entry(dir, off)?;
        }
        if self.free <= RESERVED { return Err(Error::NoSpace); }
        let id = self.next_id;
        self.next_id += 1;
        self.insert(Key { id, kind: K_INODE, off: 0 }, &encode_inode(kind, 0, now))?;
        self.add_entry(dir, name, id, kind)?;
        Ok(id)
    }
    pub fn create(&mut self, path: &[u8], now: u64) -> Result<u64> { self.guarded(|f| f.create_at(path, Kind::File, now)) }
    pub fn mkdir(&mut self, path: &[u8], now: u64) -> Result<u64> { self.guarded(|f| f.create_at(path, Kind::Dir, now)) }
    pub fn open(&mut self, path: &[u8]) -> Result<Stat> { self.open_in(ROOT, path) }
    // ---- by object: the same calls from a directory the caller holds by id ----
    // An id names one object for the filesystem's whole life (`next_id` only grows), so
    // a path walked from an id cannot be redirected by a rename above it, and reaches
    // only that directory's contents.
    /// The object `path` names from `base` (`path` empty: `base` itself).
    pub fn open_in(&mut self, base: u64, path: &[u8]) -> Result<Stat> {
        self.guarded(|f| { let id = f.walk_from(base, path)?; let (kind, size, mtime) = f.inode(id)?; Ok(Stat { id, kind, size, mtime }) })
    }
    pub fn create_in(&mut self, base: u64, path: &[u8], now: u64) -> Result<u64> { self.guarded(|f| f.create_from(base, path, Kind::File, now)) }
    pub fn mkdir_in(&mut self, base: u64, path: &[u8], now: u64) -> Result<u64> { self.guarded(|f| f.create_from(base, path, Kind::Dir, now)) }
    /// The directory that would hold `path`'s last part, and that part: what a caller
    /// checks before it changes an entry.
    pub fn entry_in<'p>(&mut self, base: u64, path: &'p [u8]) -> Result<(u64, &'p [u8])> { self.guarded(|f| f.parent_from(base, path)) }
    pub fn stat(&mut self, id: u64) -> Result<Stat> {
        self.guarded(|f| { let (kind, size, mtime) = f.inode(id)?; Ok(Stat { id, kind, size, mtime }) })
    }
    pub fn write(&mut self, id: u64, offset: u64, data: &[u8], now: u64) -> Result<usize> {
        self.guarded(|f| f.write_inner(id, offset, data, now))
    }
    fn write_inner(&mut self, id: u64, offset: u64, data: &[u8], now: u64) -> Result<usize> {
        let (kind, size, _) = self.inode(id)?;
        if kind != Kind::File { return Err(Error::IsDir); }
        offset.checked_add(data.len() as u64).ok_or(Error::TooBig)?;
        if data.is_empty() { return Ok(0); }
        let (mut done, mut at) = (0usize, offset);
        while done < data.len() {
            if self.free <= RESERVED { break; }
            match self.write_step(id, at, &data[done..]) {
                Ok(n) => { done += n; at += n as u64; }
                // After progress, a full disk or tree ends the write short; the prefix counts.
                Err(e) if done > 0 && !matches!(e, Error::Io | Error::Corrupt | Error::Poisoned) => { self.suspect = true; break }
                Err(e) => return Err(e),
            }
        }
        if done == 0 && !data.is_empty() { return Err(Error::NoSpace); }
        let new_size = size.max(offset + done as u64);
        self.insert(Key { id, kind: K_INODE, off: 0 }, &encode_inode(Kind::File, new_size, now))?;
        Ok(done)
    }
    /// Maximum buffered dirty file-data blocks kept in cache before flushing in a
    /// coalesced `write_run` burst. Leaves >= 75% of slots exclusively for B+tree metadata.
    #[inline]
    fn dirty_data_cap(&self) -> usize {
        let n = self.mem.slots.len();
        if n < 8 { 0 } else { n / 4 }
    }

    /// Allocates a cache slot for an uncommitted dirty file-data block `block`, flushing
    /// existing buffered data blocks as coalesced `write_run` bursts once the cap is hit.
    fn alloc_data_slot(&mut self, block: u64) -> Result<Option<usize>> {
        let cap = self.dirty_data_cap();
        if cap == 0 { return Ok(None); }
        if self.dirty_data >= cap {
            self.flush_dirty_data()?;
        }
        let slot = self.victim()?;
        let tx = self.tx;
        self.install_slot(slot, Slot { block, tx, prev: LRU_NONE, next: LRU_NONE, pins: 0, dirty: true, flags: SLOT_FLAG_DATA });
        self.dirty_data += 1;
        self.track_dirty(slot);
        Ok(Some(slot))
    }

    fn buffer_data_from_scratch(&mut self, block: u64) -> Result<bool> {
        let Some(slot) = self.alloc_data_slot(block)? else { return Ok(false) };
        self.mem.cache[slot].copy_from_slice(&self.mem.scratch[..]);
        Ok(true)
    }

    /// Writes the next block, or the next run of whole blocks, of `data` at file offset `at`.
    fn write_step(&mut self, id: u64, at: u64, data: &[u8]) -> Result<usize> {
        let index = at / BLOCK as u64;
        let inside = (at % BLOCK as u64) as usize;
        let whole = if inside == 0 { data.len() / BLOCK } else { 0 };
        let want = whole.min(self.dev.run_blocks()).min(LONG_RUN);
        let hint = self.data_hint(id, index)?;
        if want >= 2 {
            // New blocks side by side, so the device takes them in one command.
            let first = self.alloc_data(hint)?;
            let mut n = 1;
            while n < want && self.take(first + n as u64) { n += 1; }
            self.dev.write_run(first, &data[..n * BLOCK]).map_err(|_| Error::Io)?;
            let mut sums = [0u64; EXT_MAX];
            if self.v2 {
                for (c, chunk) in data[..n * BLOCK].chunks(EXT_MAX * BLOCK).enumerate() {
                    let m = chunk.len() / BLOCK;
                    checksum_blocks(chunk, &mut sums[..m]);
                    let at = (c * EXT_MAX) as u64;
                    self.map_run(id, index + at, first + at, &sums[..m])?;
                }
                return Ok(n * BLOCK);
            }
            for (c, chunk) in data[..n * BLOCK].chunks(EXT_MAX * BLOCK).enumerate() {
                let m = chunk.len() / BLOCK;
                checksum_blocks(chunk, &mut sums[..m]);
                let base = (c * EXT_MAX) as u64;
                for j in 0..m {
                    self.map_block(id, index + base + j as u64, first + base + j as u64, sums[j])?;
                }
            }
            return Ok(n * BLOCK);
        }
        let take = (BLOCK - inside).min(data.len());
        // A partial block this transaction already wrote somewhere new is no part of the
        // last commit: update it in place in cache (zero device read/write) or on disk.
        if self.fresh_tail == Some((id, index, self.tx)) {
            if let Some((block, _)) = self.block_at(id, index)? {
                if self.fresh_block == block {
                    if self.dirty_data > 0 {
                        if let Some(slot) = self.find_data_slot(block) {
                            self.mem.cache[slot][inside..inside + take].copy_from_slice(&data[..take]);
                            let sum = checksum(&self.mem.cache[slot]);
                            self.touch(slot);
                            self.set_sum(id, index, sum)?;
                            return Ok(take);
                        }
                    }
                    if take == BLOCK {
                        self.mem.scratch.copy_from_slice(&data[..BLOCK]);
                    } else if !self.read_block(id, index)? {
                        self.mem.scratch.fill(0);
                    }
                    self.mem.scratch[inside..inside + take].copy_from_slice(&data[..take]);
                    let sum = checksum(&self.mem.scratch[..]);
                    if !self.buffer_data_from_scratch(block)? {
                        self.dev.write(block, self.mem.scratch).map_err(|_| Error::Io)?;
                    }
                    self.set_sum(id, index, sum)?;
                    return Ok(take);
                }
            }
        }
        let block;
        let sum;
        if take == BLOCK {
            block = self.alloc_data(hint)?;
            if let Some(slot) = self.alloc_data_slot(block)? {
                self.mem.cache[slot].copy_from_slice(&data[..BLOCK]);
                sum = checksum(&self.mem.cache[slot]);
            } else {
                self.mem.scratch.copy_from_slice(&data[..BLOCK]);
                sum = checksum(&self.mem.scratch[..]);
                self.dev.write(block, self.mem.scratch).map_err(|_| Error::Io)?;
            }
        } else {
            if !self.read_block(id, index)? {
                self.mem.scratch.fill(0);
            }
            self.mem.scratch[inside..inside + take].copy_from_slice(&data[..take]);
            sum = checksum(&self.mem.scratch[..]);
            block = self.alloc_data(hint)?;
            if !self.buffer_data_from_scratch(block)? {
                self.dev.write(block, self.mem.scratch).map_err(|_| Error::Io)?;
            }
        }
        self.map_one(id, index, block, sum)?;
        if inside + take < BLOCK { (self.fresh_tail, self.fresh_block) = (Some((id, index, self.tx)), block); }
        Ok(take)
    }
    /// File block `index` is now disk block `block`; what it was before is released.
    fn map_one(&mut self, id: u64, index: u64, block: u64, sum: u64) -> Result<()> {
        if self.v2 { self.map_run(id, index, block, &[sum]) } else { self.map_block(id, index, block, sum) }
    }
    /// Format 1: one record per block.
    fn map_block(&mut self, id: u64, index: u64, block: u64, sum: u64) -> Result<()> {
        let k = Key { id, kind: K_BLOCK, off: index };
        if self.get(k)? { let old = get_u64(&self.value, 0); self.release_data(old, 1)?; }
        let mut v = [0u8; 16];
        put_u64(&mut v, 0, block);
        put_u64(&mut v, 8, sum);
        self.insert(k, &v)
    }
    /// Reads a file block into scratch. False if it is a hole.
    fn read_block(&mut self, id: u64, index: u64) -> Result<bool> {
        let Some((block, sum)) = self.block_at(id, index)? else { return Ok(false) };
        if self.dirty_data > 0 {
            if let Some(slot) = self.find_data_slot(block) {
                self.mem.scratch.copy_from_slice(&self.mem.cache[slot]);
                if checksum(&self.mem.scratch[..]) != sum { return Err(Error::Corrupt); }
                return Ok(true);
            }
        }
        self.dev.read_data(block, self.mem.scratch).map_err(|_| Error::Io)?;
        if checksum(&self.mem.scratch[..]) != sum { return Err(Error::Corrupt); }
        Ok(true)
    }
    /// Where the file's blocks from `index` lie on disk, with their checksums: one
    /// `(block, sum)` per entry of `out`, stopping at a hole or a block that is not
    /// file data. For a reader that moves the bytes itself (Files' direct reads, which
    /// the drive writes into the program's memory) and checks each block's sum after.
    /// File data reaches the disk before the tree names it, and a replaced block is not
    /// reused before the next commit, so the map stays good until the file changes.
    pub fn block_map(&mut self, id: u64, index: u64, out: &mut [(u64, u64)]) -> Result<usize> {
        self.block_map_with_scratch(id, index, out, &mut [])
    }
    /// As `block_map`, with private scratch for reading adjacent tree leaves in
    /// one device call. At most 128 KiB is used and an empty slice is valid.
    pub fn block_map_with_scratch(&mut self, id: u64, index: u64, out: &mut [(u64, u64)], scratch: &mut [u8]) -> Result<usize> {
        self.guarded(|f| {
            let (kind, _, _) = f.inode(id)?;
            if kind != Kind::File { return Err(Error::IsDir); }
            let total = f.total;
            f.walk_blocks(id, index, out.len(), scratch, |k, block, sum| {
                if block < SB_SLOTS || block >= total { return false; }
                out[k] = (block, sum);
                true
            })
        })
    }
    pub fn read(&mut self, id: u64, offset: u64, out: &mut [u8]) -> Result<usize> {
        self.guarded(|f| f.read_inner(id, offset, out))
    }
    fn read_inner(&mut self, id: u64, offset: u64, out: &mut [u8]) -> Result<usize> {
        let (kind, size, _) = self.inode(id)?;
        if kind != Kind::File { return Err(Error::IsDir); }
        if offset >= size { return Ok(0); }
        let want = (out.len() as u64).min(size - offset) as usize;
        let (mut done, mut at) = (0usize, offset);
        while done < want {
            let inside = (at % BLOCK as u64) as usize;
            if inside == 0 {
                let n = self.read_run(id, at / BLOCK as u64, &mut out[done..want])?;
                if n > 0 { done += n * BLOCK; at += (n * BLOCK) as u64; continue; }
            }
            let take = (BLOCK - inside).min(want - done);
            let index = at / BLOCK as u64;
            // A block read alone still keeps a sequential reader sequential.
            if self.sequential == (id, index) { self.sequential = (id, index + 1); }
            if self.read_block(id, index)? {
                out[done..done + take].copy_from_slice(&self.mem.scratch[inside..inside + take]);
            } else {
                out[done..done + take].fill(0);
            }
            done += take;
            at += take as u64;
        }
        Ok(done)
    }
    /// Vectored multi-span batch write in one guarded transaction and single `K_INODE` update.
    pub fn write_vectored(&mut self, id: u64, spans: &[IoSpan<'_>], now: u64) -> Result<usize> {
        self.guarded(|f| {
            let (kind, mut size, _) = f.inode(id)?;
            if kind != Kind::File { return Err(Error::IsDir); }
            let mut total_written = 0usize;
            for span in spans {
                span.offset.checked_add(span.data.len() as u64).ok_or(Error::TooBig)?;
                if span.data.is_empty() { continue; }
                let (mut done, mut at) = (0usize, span.offset);
                while done < span.data.len() {
                    if f.free <= RESERVED { break; }
                    match f.write_step(id, at, &span.data[done..]) {
                        Ok(n) => { done += n; at += n as u64; }
                        Err(e) if done > 0 && !matches!(e, Error::Io | Error::Corrupt | Error::Poisoned) => { f.suspect = true; break }
                        Err(e) => return Err(e),
                    }
                }
                if done == 0 && !span.data.is_empty() { return Err(Error::NoSpace); }
                size = size.max(span.offset + done as u64);
                total_written += done;
            }
            if total_written > 0 {
                f.insert(Key { id, kind: K_INODE, off: 0 }, &encode_inode(Kind::File, size, now))?;
            }
            Ok(total_written)
        })
    }
    /// Vectored multi-span batch read in one guarded transaction, verifying every block checksum.
    pub fn read_vectored(&mut self, id: u64, spans: &mut [IoMutSpan<'_>]) -> Result<usize> {
        self.guarded(|f| {
            let (kind, size, _) = f.inode(id)?;
            if kind != Kind::File { return Err(Error::IsDir); }
            let mut total_read = 0usize;
            for span in spans.iter_mut() {
                if span.offset >= size || span.data.is_empty() { continue; }
                let want = (span.data.len() as u64).min(size - span.offset) as usize;
                let (mut done, mut at) = (0usize, span.offset);
                while done < want {
                    let inside = (at % BLOCK as u64) as usize;
                    if inside == 0 {
                        let n = f.read_run(id, at / BLOCK as u64, &mut span.data[done..want])?;
                        if n > 0 { done += n * BLOCK; at += (n * BLOCK) as u64; continue; }
                    }
                    let take = (BLOCK - inside).min(want - done);
                    let index = at / BLOCK as u64;
                    if f.sequential == (id, index) { f.sequential = (id, index + 1); }
                    if f.read_block(id, index)? {
                        span.data[done..done + take].copy_from_slice(&f.mem.scratch[inside..inside + take]);
                    } else {
                        span.data[done..done + take].fill(0);
                    }
                    done += take;
                    at += take as u64;
                }
                total_read += done;
            }
            Ok(total_read)
        })
    }
    /// Batched whole-file copy between two files on the same filesystem using `scratch`
    /// (rounded down to whole 4 KiB blocks; minimum 1 block) with single final inode update.
    pub fn copy_file_batched(&mut self, src_id: u64, dst_id: u64, scratch: &mut [u8], now: u64) -> Result<u64> {
        let chunk = (scratch.len() / BLOCK) * BLOCK;
        if chunk == 0 { return Err(Error::Io); }
        self.guarded(|f| {
            let (skind, ssize, _) = f.inode(src_id)?;
            let (dkind, dsize, _) = f.inode(dst_id)?;
            if skind != Kind::File || dkind != Kind::File { return Err(Error::IsDir); }
            let mut at = 0u64;
            while at < ssize {
                let want = ((ssize - at) as usize).min(chunk);
                let got = f.read_inner(src_id, at, &mut scratch[..want])?;
                if got == 0 { break; }
                let mut wdone = 0usize;
                while wdone < got {
                    if f.free <= RESERVED { return Err(Error::NoSpace); }
                    let n = f.write_step(dst_id, at + wdone as u64, &scratch[wdone..got])?;
                    wdone += n;
                }
                at += got as u64;
            }
            let new_size = dsize.max(at);
            f.insert(Key { id: dst_id, kind: K_INODE, off: 0 }, &encode_inode(Kind::File, new_size, now))?;
            Ok(at)
        })
    }
    /// Whole file blocks from `index` that sit side by side on disk, read with one device
    /// run straight into `out`. Returns how many; 0 when fewer than two line up.
    fn read_run(&mut self, id: u64, index: u64, out: &mut [u8]) -> Result<usize> {
        let want = (out.len() / BLOCK).min(self.dev.run_blocks()).min(RUN_MAX);
        if want < 2 { return Ok(0); }
        let mut sums = [0u64; RUN_MAX];
        // Each block's place after `first`. Up to GAP_MAX unused blocks may sit between
        // two of them (an append rewrote a partial block one place on), as long as the
        // whole span fits one device command: one command, not one per piece.
        let mut at = [0u16; RUN_MAX];
        let span_max = self.dev.run_blocks().min(u16::MAX as usize) as u64;
        let (mut first, mut bad, mut gaps) = (0u64, false, false);
        let total = self.total;
        let n = self.walk_blocks(id, index, want, &mut [], |k, block, sum| {
            if block < SB_SLOTS || block >= total { bad = true; return false; }
            if k == 0 { first = block; } else {
                let prev = first + at[k - 1] as u64;
                // Unused blocks read across stay under one per block kept.
                if block <= prev || block > prev + 1 + GATHER_GAP_MAX || block - first >= span_max
                    || block - first >= 2 * (k as u64 + 1) + 2 { return false; }
                gaps |= block != prev + 1;
            }
            at[k] = (block - first) as u16;
            sums[k] = sum;
            true
        })?;
        if bad { return Err(Error::Corrupt); }
        if n < 2 { return Ok(0); }
        // A sequential reader whose gaps are the readahead's kind (at most GAP_MAX
        // blocks, where a commit fell inside an append) keeps the readahead path below,
        // which reads across them ahead of the request. Any other gapped read takes the
        // whole span now, in one command.
        let ahead_kind = self.sequential == (id, index)
            && at[..n].windows(2).all(|w| (w[1] - w[0]) as u64 <= 1 + GAP_MAX);
        let n = if gaps && ahead_kind {
            at[..n].iter().zip(0u16..).take_while(|(a, k)| **a == *k).count()
        } else { n };
        if n < 2 { return Ok(0); }
        if gaps && !ahead_kind {
            self.sequential = (id, index + n as u64);
            let run = &mut out[..n * BLOCK];
            self.dev.read_data_gather(first, &at[..n], run).map_err(|_| Error::Io)?;
            if !verify_blocks(run, &sums[..n]) { return Err(Error::Corrupt); }
            return Ok(n);
        }
        // A sequential reader gets the file's next blocks in the same command, as many as
        // follow in order on disk and fit one run. Up to GAP_MAX unused blocks between two
        // of them (where a later append rewrote a partial block) are read across: one
        // command with a few spare blocks beats one command per piece.
        let mut ahead = 0usize;
        if self.sequential == (id, index) && !self.dev.holds(first, n) {
            let room = self.dev.run_blocks().min(LONG_RUN).saturating_sub(n);
            let mut end = first + n as u64;
            self.walk_blocks(id, index + n as u64, room, &mut [], |_, block, _| {
                if block < end || block > end + GAP_MAX || block >= total { return false; }
                let span = (block + 1 - first) as usize - n;
                if span > room { return false; }
                (ahead, end) = (span, block + 1);
                true
            })?;
        }
        self.sequential = (id, index + n as u64);
        let run = &mut out[..n * BLOCK];
        if ahead > 0 { self.dev.read_data_ahead(first, run, ahead) } else { self.dev.read_data_run(first, run) }
            .map_err(|_| Error::Io)?;
        if !verify_blocks(run, &sums[..n]) { return Err(Error::Corrupt); }
        Ok(n)
    }
    pub fn truncate(&mut self, id: u64, size: u64, now: u64) -> Result<()> {
        self.guarded(|f| {
            let (kind, old, _) = f.inode(id)?;
            if kind != Kind::File { return Err(Error::IsDir); }
            if size < old {
                let keep = size.div_ceil(BLOCK as u64);
                f.drop_blocks(id, keep)?;
                if size % BLOCK as u64 != 0 && f.read_block(id, size / BLOCK as u64)? {
                    let inside = (size % BLOCK as u64) as usize;
                    let (mut tail, index) = ([0u8; 1], size / BLOCK as u64);
                    let _ = &mut tail;
                    f.mem.scratch[inside..].fill(0);
                    let sum = checksum(&f.mem.scratch[..]);
                    let block = f.alloc()?;
                    f.dev.write(block, f.mem.scratch).map_err(|_| Error::Io)?;
                    f.map_one(id, index, block, sum)?;
                }
            }
            f.insert(Key { id, kind: K_INODE, off: 0 }, &encode_inode(Kind::File, size, now))
        })
    }
    /// Sets the modified time of a file or folder (seconds since the Unix epoch).
    pub fn set_mtime(&mut self, id: u64, mtime: u64) -> Result<()> {
        self.guarded(|f| {
            let (kind, size, _) = f.inode(id)?;
            f.insert(Key { id, kind: K_INODE, off: 0 }, &encode_inode(kind, size, mtime))
        })
    }
    fn drop_blocks(&mut self, id: u64, from: u64) -> Result<()> { self.punch(id, from, u64::MAX) }
    fn dir_is_empty(&mut self, id: u64) -> Result<bool> {
        Ok(!matches!(self.seek(Key { id, kind: K_DIRENT, off: 0 })?, Some(k) if k.id == id && k.kind == K_DIRENT))
    }
    pub fn remove_path(&mut self, path: &[u8]) -> Result<()> { self.unlink_in(ROOT, path) }
    pub fn unlink_in(&mut self, base: u64, path: &[u8]) -> Result<()> {
        self.guarded(|f| {
            let (dir, name) = f.parent_from(base, path)?;
            let (id, off) = f.lookup_in(dir, name)?.ok_or(Error::NotFound)?;
            // A name whose object is gone can still be removed: the name was all that was left.
            if f.dangling(id)? { f.drop_blocks(id, 0)?; object::remove_records(f, id)?; return f.drop_entry(dir, off); }
            let (kind, _, _) = f.inode(id)?;
            if kind == Kind::Dir && !f.dir_is_empty(id)? { return Err(Error::NotEmpty); }
            f.drop_entry(dir, off)?;
            // The name is gone now. A file a cut-short write left with keys missing still
            // goes: what is missing was never there to free (the x17's 32 MiB
            // `/old-boot.img` stat-ed fine but every `rm` said "not found").
            match f.drop_blocks(id, 0) { Ok(()) | Err(Error::NotFound) => {} Err(e) => return Err(e) }
            object::remove_records(f, id)?;
            match f.remove(Key { id, kind: K_INODE, off: 0 }) { Ok(()) | Err(Error::NotFound) => Ok(()), Err(e) => Err(e) }
        })
    }
    /// Atomic at the next commit. A file already at `to` is replaced.
    pub fn rename(&mut self, from: &[u8], to: &[u8]) -> Result<()> { self.rename_in(ROOT, from, ROOT, to) }
    /// `rename`, each path from a directory held by id.
    pub fn rename_in(&mut self, from_base: u64, from: &[u8], to_base: u64, to: &[u8]) -> Result<()> {
        self.guarded(|f| {
            let (src_dir, src_name) = f.parent_from(from_base, from)?;
            let (id, src_off) = f.lookup_in(src_dir, src_name)?.ok_or(Error::NotFound)?;
            let (kind, _, _) = f.inode(id)?;
            let (dst_dir, dst_name) = f.parent_from(to_base, to)?;
            if kind == Kind::Dir {
                // A directory can't move inside itself.
                let mut at = dst_dir;
                loop {
                    if at == id { return Err(Error::Name); }
                    if at == ROOT { break; }
                    at = f.parent_of(at)?;
                }
            }
            if let Some((other, off)) = f.lookup_in(dst_dir, dst_name)? {
                if other == id { return Ok(()); }
                let (other_kind, _, _) = f.inode(other)?;
                if other_kind == Kind::Dir { return Err(Error::IsDir); }
                if kind == Kind::Dir { return Err(Error::NotDir); }
                f.drop_entry(dst_dir, off)?;
                f.drop_blocks(other, 0)?;
                object::remove_records(f, other)?;
                f.remove(Key { id: other, kind: K_INODE, off: 0 })?;
            }
            // The entry may have moved up if the drop above touched its chain.
            let (_, src_off2) = f.lookup_in(src_dir, src_name)?.ok_or(Error::Corrupt)?;
            let _ = src_off;
            f.drop_entry(src_dir, src_off2)?;
            f.add_entry(dst_dir, dst_name, id, kind)
        })
    }
    /// `rename`, except that a file already at `to` is not freed: it moves to `keep`,
    /// whole and with its id, in the same commit. This is how a save keeps the version it
    /// replaces without copying a byte. `keep`'s folder must exist and `keep` must be free;
    /// both are checked before anything changes. Returns whether a file was kept (false:
    /// nothing was at `to`, and this was a plain rename).
    pub fn rename_keeping(&mut self, from: &[u8], to: &[u8], keep: &[u8]) -> Result<bool> {
        self.guarded(|f| {
            let (src_dir, src_name) = f.parent(from)?;
            let (id, _) = f.lookup_in(src_dir, src_name)?.ok_or(Error::NotFound)?;
            if f.inode(id)?.0 != Kind::File { return Err(Error::IsDir); }
            let (dst_dir, dst_name) = f.parent(to)?;
            let other = match f.lookup_in(dst_dir, dst_name)? {
                None => None,
                Some((other, _)) if other == id => return Ok(false),
                Some((other, _)) => {
                    if f.inode(other)?.0 == Kind::Dir { return Err(Error::IsDir); }
                    Some(other)
                }
            };
            if let Some(other) = other {
                let (keep_dir, keep_name) = f.parent(keep)?;
                if f.inode(keep_dir)?.0 != Kind::Dir { return Err(Error::NotDir); }
                if f.lookup_in(keep_dir, keep_name)?.is_some() { return Err(Error::Exists); }
                // Each lookup comes after the edit before it: a COW edit may shift a
                // collision chain.
                let (_, off) = f.lookup_in(dst_dir, dst_name)?.ok_or(Error::Corrupt)?;
                f.drop_entry(dst_dir, off)?;
                f.add_entry(keep_dir, keep_name, other, Kind::File)?;
            }
            let (_, src_off) = f.lookup_in(src_dir, src_name)?.ok_or(Error::Corrupt)?;
            f.drop_entry(src_dir, src_off)?;
            f.add_entry(dst_dir, dst_name, id, Kind::File)?;
            Ok(other.is_some())
        })
    }
    /// Move one file only if `from` still names the object the caller inspected.
    /// Unlike `rename`, this never replaces a destination. The caller must commit
    /// on success or roll back on any error before issuing another operation.
    /// A mismatched source id is reported as `Stale`, so a stale plan cannot
    /// move a different file that appeared under the same name.
    pub fn move_file_if_id(&mut self, from: &[u8], to: &[u8], expected_id: u64) -> Result<u64> {
        self.guarded(|f| {
            let (src_dir, src_name) = f.parent(from)?;
            let (id, _) = f.lookup_in(src_dir, src_name)?.ok_or(Error::NotFound)?;
            if id != expected_id { return Err(Error::Stale); }
            if f.inode(id)?.0 != Kind::File { return Err(Error::IsDir); }
            let (dst_dir, dst_name) = f.parent(to)?;
            if let Some((other, _)) = f.lookup_in(dst_dir, dst_name)? {
                // Moving a file to its current path is an idempotent no-op.
                if other == id && src_dir == dst_dir && src_name == dst_name { return Ok(id); }
                return Err(Error::Exists);
            }
            // Lookup after all preflight checks: a COW edit may have shifted the
            // collision chain before the source entry is removed.
            let (_, src_off) = f.lookup_in(src_dir, src_name)?.ok_or(Error::Corrupt)?;
            f.drop_entry(src_dir, src_off)?;
            f.add_entry(dst_dir, dst_name, id, Kind::File)?;
            Ok(id)
        })
    }
    /// Directories hold no parent link, so this searches. Only a directory rename uses it.
    fn parent_of(&mut self, id: u64) -> Result<u64> {
        let mut dir = ROOT;
        let mut stack = [0u64; 64];
        let mut depth = 0;
        loop {
            let mut off = 0;
            while let Some(k) = self.seek(Key { id: dir, kind: K_DIRENT, off })? {
                if k.id != dir || k.kind != K_DIRENT { break; }
                let child = get_u64(&self.value, 0);
                if child == id { return Ok(dir); }
                if self.value[8] == 1 && depth < stack.len() { stack[depth] = child; depth += 1; }
                off = k.off + 1;
            }
            if depth == 0 { return Err(Error::Corrupt); }
            depth -= 1;
            dir = stack[depth];
        }
    }
    /// One directory entry at or after `cursor`. Returns the name length, kind, id and
    /// the next cursor.
    pub fn read_dir(&mut self, dir: u64, cursor: u64, name: &mut [u8; NAME_MAX]) -> Result<Option<(usize, Kind, u64, u64)>> {
        self.guarded(|f| {
            if f.inode(dir)?.0 != Kind::Dir { return Err(Error::NotDir); }
            let Some(k) = f.seek(Key { id: dir, kind: K_DIRENT, off: cursor })? else { return Ok(None) };
            if k.id != dir || k.kind != K_DIRENT { return Ok(None); }
            let len = f.value_len - 9;
            name[..len].copy_from_slice(&f.value[9..f.value_len]);
            let kind = if f.value[8] == 1 { Kind::Dir } else { Kind::File };
            Ok(Some((len, kind, get_u64(&f.value, 0), k.off + 1)))
        })
    }
    pub fn statfs(&self) -> FsStat { FsStat { total: self.total, free: self.free + self.pending_count, generation: self.generation } }
    /// Something for the next commit to write: an edit, or a whole map after an upgrade or
    /// a walked mount.
    pub fn has_changes(&self) -> bool { self.changed || (self.v2 && self.map_full) }

    /// Makes everything so far durable, all together. Returns once it is.
    pub fn commit(&mut self) -> Result<()> {
        self.check()?;
        if !self.changed && !(self.v2 && self.map_full) && self.generation != 0 { return Ok(()); }
        let result = self.commit_inner();
        if result.is_err() { self.poisoned = true; }
        result
    }
    /// Stamps `OFF_SUM` on every non-data (B+tree node) slot in a scattered run,
    /// using 4-way interleaved `node_sum_4` for every group of four tree nodes.
    fn seal_dirty_nodes(&mut self, run: &[(u64, u32)]) {
        let mut tree_slots = [0usize; COMMIT_RUN_MAX];
        let mut n_tree = 0usize;
        for &(_, s_u32) in run {
            let s = s_u32 as usize;
            if !self.mem.slots[s].is_data() {
                tree_slots[n_tree] = s;
                n_tree += 1;
            }
        }
        let mut k = 0usize;
        while k + 4 <= n_tree {
            let (s0, s1, s2, s3) = (tree_slots[k], tree_slots[k + 1], tree_slots[k + 2], tree_slots[k + 3]);
            let sums = node_sum_4([
                &self.mem.cache[s0],
                &self.mem.cache[s1],
                &self.mem.cache[s2],
                &self.mem.cache[s3],
            ]);
            put_u64(&mut self.mem.cache[s0], OFF_SUM, sums[0]);
            put_u64(&mut self.mem.cache[s1], OFF_SUM, sums[1]);
            put_u64(&mut self.mem.cache[s2], OFF_SUM, sums[2]);
            put_u64(&mut self.mem.cache[s3], OFF_SUM, sums[3]);
            k += 4;
        }
        while k + 2 <= n_tree {
            let (s0, s1) = (tree_slots[k], tree_slots[k + 1]);
            let sums = node_sum_2(&self.mem.cache[s0], &self.mem.cache[s1]);
            put_u64(&mut self.mem.cache[s0], OFF_SUM, sums[0]);
            put_u64(&mut self.mem.cache[s1], OFF_SUM, sums[1]);
            k += 2;
        }
        while k < n_tree {
            let s = tree_slots[k];
            let sum = node_sum(&self.mem.cache[s]);
            put_u64(&mut self.mem.cache[s], OFF_SUM, sum);
            k += 1;
        }
    }

    /// Flushes all buffered dirty file-data blocks (coalesced into contiguous `write_run`
    /// bursts) and clears their cache slots so clean data never pollutes the tree cache.
    fn flush_dirty_data(&mut self) -> Result<()> {
        if self.dirty_data == 0 { return Ok(()); }
        let dev_run_max = self.dev.run_blocks().min(COMMIT_RUN_MAX);
        if dev_run_max < 2 {
            if !self.dirty_overflow {
                let len = self.dirty_len;
                for k in 0..len {
                    let i = self.dirty_slots[k] as usize;
                    if self.mem.slots[i].dirty && self.mem.slots[i].is_data() {
                        self.write_slot(i)?;
                        self.clear_slot(i);
                    }
                }
            } else {
                for i in 0..self.mem.slots.len() {
                    if self.mem.slots[i].dirty && self.mem.slots[i].is_data() {
                        self.write_slot(i)?;
                        self.clear_slot(i);
                    }
                }
            }
            self.compact_dirty_slots();
            return Ok(());
        }
        let mut dirty = [(0u64, 0u32); COMMIT_COLLECT_MAX];
        while self.dirty_data > 0 {
            let mut n = 0usize;
            if !self.dirty_overflow {
                let len = self.dirty_len;
                for k in 0..len {
                    let i = self.dirty_slots[k] as usize;
                    let s = self.mem.slots[i];
                    if s.dirty && s.is_data() {
                        dirty[n] = (s.block, i as u32);
                        n += 1;
                    }
                }
            } else {
                for (i, s) in self.mem.slots.iter().enumerate() {
                    if s.dirty && s.is_data() {
                        dirty[n] = (s.block, i as u32);
                        n += 1;
                        if n == COMMIT_COLLECT_MAX { break; }
                    }
                }
            }
            if n == 0 { break; }
            n = sort_and_dedup_dirty(&mut dirty[..n]);
            self.flush_collected_dirty(&dirty[..n], dev_run_max)?;
        }
        self.compact_dirty_slots();
        Ok(())
    }

    fn compact_dirty_slots(&mut self) {
        if self.dirty_overflow { return; }
        let mut keep = 0usize;
        for k in 0..self.dirty_len {
            let idx = self.dirty_slots[k] as usize;
            if self.mem.slots[idx].dirty {
                self.dirty_slots[keep] = idx as u16;
                keep += 1;
            } else {
                self.mem.slots[idx].flags &= !SLOT_FLAG_LISTED;
            }
        }
        self.dirty_len = keep;
    }

    fn flush_collected_dirty(&mut self, dirty: &[(u64, u32)], dev_run_max: usize) -> Result<()> {
        let n = dirty.len();
        let mut idx = 0usize;
        while idx < n {
            let mut end = idx + 1;
            while end < n && dirty[end].0 == dirty[end - 1].0 + 1 {
                end += 1;
            }
            let mut cur = idx;
            while cur < end {
                let max_chunk = (end - cur).min(dev_run_max);
                if max_chunk == 1 {
                    let slot = dirty[cur].1 as usize;
                    let was_data = self.mem.slots[slot].is_data();
                    self.write_slot(slot)?;
                    if was_data { self.clear_slot(slot); }
                    cur += 1;
                    continue;
                }
                let chunk_len = self.write_dirty_run(dirty[cur].0, &dirty[cur..cur + max_chunk])?;
                for &(_, slot_u32) in &dirty[cur..cur + chunk_len] {
                    let slot = slot_u32 as usize;
                    let was_data = self.mem.slots[slot].is_data();
                    self.mark_slot_clean(slot);
                    if was_data { self.clear_slot(slot); }
                }
                cur += chunk_len;
            }
            idx = end;
        }
        Ok(())
    }

    /// Flushes all dirty cache slots by sorting by disk block number and coalescing
    /// contiguous runs (up to `COMMIT_RUN_MAX` / `dev.run_blocks()`) into `write_run`
    /// commands. Falls back to `write_slot` for single isolated blocks or devices with
    /// `run_blocks() < 2`. Slots are marked clean only after their write succeeds.
    fn flush_dirty_slots(&mut self) -> Result<()> {
        if self.dirty_len == 0 && !self.dirty_overflow {
            return Ok(());
        }
        let dev_run_max = self.dev.run_blocks().min(COMMIT_RUN_MAX);
        if dev_run_max < 2 {
            if !self.dirty_overflow {
                let len = self.dirty_len;
                for k in 0..len {
                    let i = self.dirty_slots[k] as usize;
                    if self.mem.slots[i].dirty {
                        let was_data = self.mem.slots[i].is_data();
                        self.write_slot(i)?;
                        if was_data { self.clear_slot(i); }
                    }
                    self.mem.slots[i].flags &= !SLOT_FLAG_LISTED;
                }
                self.dirty_len = 0;
                return Ok(());
            }
            for i in 0..self.mem.slots.len() {
                if self.mem.slots[i].dirty {
                    let was_data = self.mem.slots[i].is_data();
                    self.write_slot(i)?;
                    if was_data { self.clear_slot(i); }
                }
                self.mem.slots[i].flags &= !SLOT_FLAG_LISTED;
            }
            self.dirty_len = 0;
            self.dirty_overflow = false;
            return Ok(());
        }
        let mut dirty = [(0u64, 0u32); COMMIT_COLLECT_MAX];
        loop {
            let mut n = 0usize;
            if !self.dirty_overflow {
                let len = self.dirty_len;
                for k in 0..len {
                    let i = self.dirty_slots[k] as usize;
                    if self.mem.slots[i].dirty {
                        dirty[n] = (self.mem.slots[i].block, i as u32);
                        n += 1;
                    } else {
                        self.mem.slots[i].flags &= !SLOT_FLAG_LISTED;
                    }
                }
                if n == 0 {
                    self.dirty_len = 0;
                    return Ok(());
                }
            } else {
                for (i, s) in self.mem.slots.iter().enumerate() {
                    if s.dirty {
                        dirty[n] = (s.block, i as u32);
                        n += 1;
                        if n == COMMIT_COLLECT_MAX { break; }
                    }
                }
                if n == 0 {
                    for s in self.mem.slots.iter_mut() { s.flags &= !SLOT_FLAG_LISTED; }
                    self.dirty_len = 0;
                    self.dirty_overflow = false;
                    return Ok(());
                }
            }
            n = sort_and_dedup_dirty(&mut dirty[..n]);
            self.flush_collected_dirty(&dirty[..n], dev_run_max)?;
            if !self.dirty_overflow {
                for &(_, slot_u32) in &dirty[..n] {
                    self.mem.slots[slot_u32 as usize].flags &= !SLOT_FLAG_LISTED;
                }
                self.dirty_len = 0;
                return Ok(());
            }
            if n < COMMIT_COLLECT_MAX {
                for s in self.mem.slots.iter_mut() { s.flags &= !SLOT_FLAG_LISTED; }
                self.dirty_len = 0;
                self.dirty_overflow = false;
                return Ok(());
            }
        }
    }

    /// Writes a contiguous run (`run.len() >= 2`) of dirty blocks starting at
    /// `first` via a single `dev.write_run`, returning how many blocks were written.
    fn write_dirty_run(&mut self, first: u64, run: &[(u64, u32)]) -> Result<usize> {
        let s0 = run[0].1 as usize;
        if run.iter().enumerate().all(|(k, &(_, s))| s as usize == s0 + k) {
            self.seal_dirty_nodes(run);
            self.dev.write_run(first, self.mem.cache[s0..s0 + run.len()].as_flattened()).map_err(|_| Error::Io)?;
            return Ok(run.len());
        }
        // Small runs (<= 4 blocks = 16 KiB): stage on stack with zero cache scan and zero eviction.
        if run.len() <= COMMIT_STACK_STAGE {
            let take = run.len();
            self.seal_dirty_nodes(&run[..take]);
            let mut buf = [[0u8; BLOCK]; COMMIT_STACK_STAGE];
            for k in 0..take {
                buf[k].copy_from_slice(&self.mem.cache[run[k].1 as usize]);
            }
            self.dev.write_run(first, buf[..take].as_flattened()).map_err(|_| Error::Io)?;
            return Ok(take);
        }
        // Prefer empty cache slots for staging (zero warm-slot eviction); fall back to
        // clean leaf slots starting near `lru_tail` (protecting warm internal/root nodes),
        // then any clean unpinned cache slots.
        let tail_hint = if self.lru_tail != LRU_NONE { self.lru_tail as usize } else { 0 };
        let (eb, ee) = self.staging_range_at_least(run.len(), self.next_fresh, |_, s| s.block == u64::MAX);
        let (mut stage_base, mut stage_len) = (eb, ee - eb);
        if stage_len < run.len() {
            let (lb, le) = self.staging_range_at_least(run.len(), tail_hint, |_, s| !s.is_internal());
            if le - lb > stage_len { (stage_base, stage_len) = (lb, le - lb); }
        }
        if stage_len < run.len() {
            let (cb, ce) = self.staging_range_at_least(run.len(), tail_hint, |_, _| true);
            if ce - cb > stage_len { (stage_base, stage_len) = (cb, ce - cb); }
        }
        if stage_len >= 2 {
            let take = run.len().min(stage_len);
            self.seal_dirty_nodes(&run[..take]);
            for k in 0..take {
                let src = run[k].1 as usize;
                self.clear_slot(stage_base + k);
                let (dst_blk, src_blk) = two_mut(self.mem.cache, stage_base + k, src);
                dst_blk.copy_from_slice(src_blk);
            }
            self.dev.write_run(first, self.mem.cache[stage_base..stage_base + take].as_flattened()).map_err(|_| Error::Io)?;
            return Ok(take);
        }
        // Every cache slot is simultaneously dirty: use a small stack buffer (16 KiB).
        let take = run.len().min(COMMIT_STACK_STAGE);
        self.seal_dirty_nodes(&run[..take]);
        let mut buf = [[0u8; BLOCK]; COMMIT_STACK_STAGE];
        for k in 0..take {
            buf[k].copy_from_slice(&self.mem.cache[run[k].1 as usize]);
        }
        self.dev.write_run(first, buf[..take].as_flattened()).map_err(|_| Error::Io)?;
        Ok(take)
    }

    fn commit_inner(&mut self) -> Result<()> {
        // The map goes into the same tree, so it is exactly as whole as the commit.
        if self.v2 { self.save_map()?; }
        self.flush_dirty_slots()?;
        self.dev.flush().map_err(|_| Error::Io)?;
        let generation = self.generation + 1;
        let b = &mut *self.mem.scratch;
        b.fill(0);
        put_u64(b, 0, MAGIC_SB);
        put_u64(b, 8, if self.v2 { VERSION } else { VERSION_1 } as u64);
        put_u64(b, 16, generation);
        put_u64(b, 24, self.root);
        put_u64(b, 32, self.next_id);
        put_u64(b, 40, self.total);
        if self.v2 {
            let flags = if self.suspect || self.retain_len > 0 { 0 } else { FLAG_MAP } | if self.misplaced > 0 { FLAG_HEAL } else { 0 };
            put_u64(b, SB_FLAGS, flags);
        }
        let sum = checksum(&b[..56]);
        put_u64(b, 56, sum);
        if self.dev.supports_fua() {
            self.dev.write_fua(generation % SB_SLOTS, self.mem.scratch).map_err(|_| Error::Io)?;
        } else {
            self.dev.write(generation % SB_SLOTS, self.mem.scratch).map_err(|_| Error::Io)?;
            self.dev.flush().map_err(|_| Error::Io)?;
        }
        self.generation = generation;
        self.tx = self.tx.max(generation) + 1;
        self.changed = false;
        // Only now can what the old commit used be reused.
        let (lo, hi) = core::mem::replace(&mut self.pending_span, (usize::MAX, 0));
        for w in lo..hi {
            let bits = self.mem.pending[w];
            if bits != 0 {
                self.mem.used[w] &= !bits;
                self.mem.pending[w] = 0;
            }
        }
        self.free += self.pending_count;
        self.pending_count = 0;
        Ok(())
    }

    // ---- O(1) ephemeral root-pointer CoW WorldEpoch snapshots ----
    fn clear_epochs(&mut self) {
        self.epoch_count = 0;
        self.epoch_seq = 0;
        self.min_pinned_gen = u64::MAX;
        self.alloc_len = 0;
        self.retain_len = 0;
    }
    fn max_pinned_gen(&self) -> u64 {
        if self.epoch_count == 0 { 0 } else { self.epochs[self.epoch_count - 1].generation }
    }
    fn cur_epoch_seq(&self) -> u32 {
        if self.epoch_count == 0 { 0 } else { self.epochs[self.epoch_count - 1].seq }
    }
    fn recompute_min_pinned(&mut self) {
        self.min_pinned_gen = if self.epoch_count == 0 { u64::MAX } else { self.epochs[0].generation };
    }
    fn record_epoch_alloc(&mut self, block: u64) -> Result<()> {
        let tag = self.cur_epoch_seq();
        for r in self.alloc_log[..self.alloc_len].iter_mut().rev() {
            if r.tag == tag && r.len < u32::MAX {
                if r.start + r.len as u64 == block {
                    r.len += 1;
                    return Ok(());
                }
                if block + 1 == r.start {
                    r.start = block;
                    r.len += 1;
                    return Ok(());
                }
            }
        }
        if self.alloc_len >= EPOCH_ALLOC_CAP { return Err(Error::NoSpace); }
        self.alloc_log[self.alloc_len] = AllocRun { start: block, len: 1, tag };
        self.alloc_len += 1;
        Ok(())
    }
    pub(crate) fn retain_blocks(&mut self, mut start: u64, mut len: u64, born_gen: u64) -> Result<()> {
        let freed_seq = self.cur_epoch_seq();
        while len > 0 {
            let chunk = len.min(u32::MAX as u64) as u32;
            let mut merged = false;
            for r in self.retain_log[..self.retain_len].iter_mut().rev() {
                if r.freed_seq == freed_seq && r.born_gen == born_gen {
                    if let Some(new_len) = r.len.checked_add(chunk) {
                        if r.start + r.len as u64 == start {
                            r.len = new_len;
                            merged = true;
                            break;
                        }
                        if start + chunk as u64 == r.start {
                            r.start = start;
                            r.len = new_len;
                            merged = true;
                            break;
                        }
                    }
                }
            }
            if !merged {
                if self.retain_len >= EPOCH_RETAIN_CAP { return Err(Error::NoSpace); }
                self.retain_log[self.retain_len] = RetainRun { start, len: chunk, freed_seq, born_gen };
                self.retain_len += 1;
            }
            start += chunk as u64;
            len -= chunk as u64;
        }
        Ok(())
    }

    /// Number of currently active ephemeral `WorldEpoch` snapshots.
    pub fn active_epochs(&self) -> usize { self.epoch_count }

    /// Captures an O(1) ephemeral in-RAM CoW snapshot of the current tree root with zero
    /// disk writes. Subsequent mutations CoW-copy any tree node with `OFF_GEN < self.tx`
    /// and retain pre-fork blocks until the epoch is either rolled back or dropped.
    ///
    /// Rejects `name == 0` (`Error::Name`), duplicate active names (`Error::Exists`), or a
    /// full table (`MAX_EPOCHS`, `Error::NoSpace`).
    pub fn fork_epoch(&mut self, name: u64) -> Result<EpochHandle> {
        self.check()?;
        if name == 0 { return Err(Error::Name); }
        if self.epoch_count >= MAX_EPOCHS { return Err(Error::NoSpace); }
        for e in &self.epochs[..self.epoch_count] {
            if e.name == name { return Err(Error::Exists); }
        }
        let gen = self.tx;
        self.tx = self.tx.checked_add(1).ok_or(Error::TooBig)?;
        self.epoch_seq = self.epoch_seq.checked_add(1).ok_or(Error::TooBig)?;
        let entry = EpochEntry {
            name,
            root: self.root,
            generation: gen,
            committed_gen: self.generation,
            next_id: self.next_id,
            seq: self.epoch_seq,
            changed: self.changed,
            shared: self.shared,
            map_full: self.map_full,
            suspect: self.suspect,
        };
        self.epochs[self.epoch_count] = entry;
        self.epoch_count += 1;
        self.recompute_min_pinned();
        self.fresh_tail = None;
        self.fresh_block = u64::MAX;
        Ok(EpochHandle { name, root: entry.root, generation: entry.generation })
    }

    /// Rolls the live filesystem state back to the named `WorldEpoch` snapshot in RAM.
    ///
    /// Nested epochs stacked on top of `name` are unwound deterministically along with
    /// `name`: newly allocated post-fork blocks are freed, cache slots with
    /// `OFF_GEN > epoch.generation` are invalidated, deferred frees since the fork are
    /// discarded, and `(root, next_id)` are restored.
    pub fn rollback_epoch(&mut self, name: u64) -> Result<()> {
        self.check()?;
        if name == 0 { return Err(Error::Name); }
        let Some(idx) = self.epochs[..self.epoch_count].iter().position(|e| e.name == name) else {
            return Err(Error::NotFound);
        };
        let target = self.epochs[idx];
        let next_tx = self.tx.max(target.generation).checked_add(1).ok_or(Error::TooBig)?;
        // Unwind `target` and any newer nested epochs stacked on top of it.
        self.epoch_count = idx;
        if self.epoch_count == 0 { self.epoch_seq = 0; }
        self.recompute_min_pinned();

        // Discard deferred releases that happened after `target` was forked (they are live again).
        let mut r_keep = 0usize;
        for i in 0..self.retain_len {
            if self.retain_log[i].freed_seq < target.seq {
                self.retain_log[r_keep] = self.retain_log[i];
                r_keep += 1;
            }
        }
        self.retain_len = r_keep;

        // Free blocks allocated after `target` was forked.
        let committed_since = self.generation != target.committed_gen;
        let mut a_keep = 0usize;
        for i in 0..self.alloc_len {
            let run = self.alloc_log[i];
            if run.tag < target.seq {
                self.alloc_log[a_keep] = run;
                a_keep += 1;
                continue;
            }
            for k in 0..run.len as u64 {
                let b = run.start + k;
                if !bit(self.mem.used, b) { continue; }
                if committed_since {
                    self.release(b);
                } else {
                    if bit(self.mem.pending, b) {
                        set_bit(self.mem.pending, b, false);
                        self.pending_count -= 1;
                    }
                    set_bit(self.mem.used, b, false);
                    self.touched(b);
                    self.free += 1;
                }
            }
        }
        self.alloc_len = a_keep;

        // Invalidate cache slots created after `target.generation`.
        for i in 0..self.mem.slots.len() {
            let s = self.mem.slots[i];
            if s.block != u64::MAX {
                let born = if s.is_data() { s.tx } else { gen_of(&self.mem.cache[i]) };
                if born > target.generation {
                    self.clear_slot(i);
                }
            }
        }

        self.root = target.root;
        self.next_id = target.next_id;
        self.changed = target.changed || committed_since;
        self.shared = target.shared;
        self.map_full = target.map_full || committed_since;
        self.suspect = target.suspect;
        self.fresh_tail = None;
        self.fresh_block = u64::MAX;
        self.sequential = (0, 0);
        self.no_stretch = u64::MAX;
        self.tx = next_tx;
        Ok(())
    }

    /// Drops (commits forward) a named `WorldEpoch` snapshot, releasing all retained
    /// pre-fork blocks that are no longer pinned by any remaining active epoch.
    pub fn drop_epoch(&mut self, name: u64) -> Result<()> {
        self.check()?;
        if name == 0 { return Err(Error::Name); }
        let Some(idx) = self.epochs[..self.epoch_count].iter().position(|e| e.name == name) else {
            return Err(Error::NotFound);
        };
        for i in idx + 1..self.epoch_count {
            self.epochs[i - 1] = self.epochs[i];
        }
        self.epoch_count -= 1;
        self.recompute_min_pinned();

        // Release any retained blocks no longer pinned by any remaining active epoch.
        let mut r_keep = 0usize;
        for i in 0..self.retain_len {
            let run = self.retain_log[i];
            let still_pinned = self.epochs[..self.epoch_count]
                .iter()
                .any(|e| e.seq <= run.freed_seq && e.generation >= run.born_gen);
            if still_pinned {
                self.retain_log[r_keep] = run;
                r_keep += 1;
            } else {
                if run.len > 0 {
                    self.changed = true;
                }
                for k in 0..run.len as u64 {
                    let b = run.start + k;
                    if run.born_gen != 0 {
                        if let Some(slot) = self.find_slot(b) {
                            self.clear_slot(slot);
                        }
                    } else if self.dirty_data > 0 {
                        if let Some(slot) = self.find_data_slot(b) {
                            self.clear_slot(slot);
                        }
                    }
                    self.release(b);
                }
            }
        }
        self.retain_len = r_keep;

        // Prune allocation records older than the oldest remaining epoch.
        if self.epoch_count == 0 {
            self.alloc_len = 0;
            self.epoch_seq = 0;
        } else {
            let min_seq = self.epochs[0].seq;
            let mut a_keep = 0usize;
            for i in 0..self.alloc_len {
                if self.alloc_log[i].tag >= min_seq {
                    self.alloc_log[a_keep] = self.alloc_log[i];
                    a_keep += 1;
                }
            }
            self.alloc_len = a_keep;
        }
        Ok(())
    }
    /// Forget everything since the last commit, including after an error.
    /// Nothing to forget costs nothing: the reload walks every record on the disk
    /// (seconds on a full one), and a request refused before it changed anything
    /// (a name not found, a name taken) is the common case.
    pub fn rollback(&mut self) -> Result<()> {
        if !self.changed && !self.poisoned { return Ok(()); }
        self.load()
    }
    /// Tree edits so far. Unchanged across a failed call: that call changed nothing.
    pub fn edits(&self) -> u64 { self.edits }
    pub fn device(&mut self) -> &mut D { &mut self.dev }
    pub fn into_parts(self) -> (D, Memory<'a>) { (self.dev, self.mem) }

    /// Records the last mount (or [`Fs::heal`]) found where lookups may not reach them.
    /// An older sexfs could leave them after a large file was cut short and written again:
    /// its name stayed, its inode or blocks "were not found".
    pub fn misplaced(&self) -> u64 { self.misplaced }
    /// Puts every misplaced record back where lookups find it, in place and in this
    /// transaction (commit after). Tests and tools; Files heals in [`Fs::heal_step`]s
    /// between requests, so a big disk never holds up the first answer.
    pub fn heal(&mut self) -> Result<u64> {
        let mut moved = 0;
        loop {
            let (n, done) = self.heal_step(usize::MAX)?;
            moved += n;
            if done { return Ok(moved); }
        }
    }
    /// Heals up to `leaves` leaves, resuming where the last step stopped. Each leaf holding
    /// a misplaced record is taken out of the tree and its records inserted again; where a
    /// lookup already reaches a record of the same key, that one is newer and wins. Needs
    /// no memory beyond the cache. Returns (records moved, whole tree clean). The scan goes
    /// once through the tree in key order: what it passed stays clean (re-inserted records
    /// land inside their range, and taking a leaf out only widens a neighbour's range).
    pub fn heal_step(&mut self, leaves: usize) -> Result<(u64, bool)> {
        self.guarded(|f| {
            if f.misplaced == 0 { f.heal_from = None; return Ok((0, true)); }
            let mut moved = 0u64;
            for _ in 0..leaves {
                let mut path = [0usize; MAX_DEPTH + 1];
                let root = f.root;
                let mut floor = None;
                let from = f.heal_from;
                let Some(depth) = f.find_misplaced(root, 0, (None, None), from, &mut path, &mut floor)? else {
                    f.misplaced = 0;
                    f.heal_from = None;
                    return Ok((moved, true));
                };
                f.heal_from = floor;
                // The leaf's records, kept in scratch while it is taken out (nothing below
                // uses scratch: tree inserts and lookups work in the cache).
                { let mut at = f.root;
                    for d in 0..depth { let i = f.fetch(at)?; at = child_at(&f.mem.cache[i], path[d]); }
                    let i = f.fetch(at)?; f.mem.scratch.copy_from_slice(&f.mem.cache[i]); }
                f.changed = true;
                let root = f.root;
                let result = f.detach_in(root, &path[..depth], 0);
                f.unpin_all();
                let (mut new_root, empty) = result?;
                if empty { new_root = f.new_node(0)?.0; f.unpin_all(); }
                loop {
                    let i = f.fetch(new_root)?;
                    let n = &f.mem.cache[i];
                    if level(n) == 0 || count(n) != 1 { break; }
                    let child = child_at(n, 0);
                    f.drop_node(new_root, i)?;
                    new_root = child;
                }
                f.root = new_root;
                for r in 0..count(&f.mem.scratch[..]) {
                    let k = key_at(&f.mem.scratch[..], r);
                    let mut val = [0u8; VALUE_MAX];
                    let len = { let v = val_at(&f.mem.scratch[..], r); val[..v.len()].copy_from_slice(v); v.len() };
                    if f.get(k)? {
                        // A newer copy is reachable: this one's data block (if not shared) goes.
                        if k.kind == K_BLOCK && get_u64(&f.value, 0) != get_u64(&val, 0) { f.release_data(get_u64(&val, 0), 1)?; }
                        // A stale extent may overlap the newer one: its blocks are left
                        // for the walk the next mount does instead.
                        if k.kind == K_EXT { f.suspect = true; }
                        continue;
                    }
                    f.insert(k, &val[..len])?;
                    moved += 1;
                }
            }
            Ok((moved, false))
        })
    }
    /// The path (child index per level) to the first leaf, at or after key `from`, holding
    /// a record outside its range; `floor` gets that leaf's range start.
    fn find_misplaced(&mut self, block: u64, depth: usize, range: (Option<Key>, Option<Key>), from: Option<Key>,
                      path: &mut [usize; MAX_DEPTH + 1], floor: &mut Option<Key>) -> Result<Option<usize>> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let i = self.fetch(block)?;
        let (lvl, c) = (level(&self.mem.cache[i]), count(&self.mem.cache[i]));
        if lvl == 0 {
            // No fetch happens below, so the slot stays.
            let n = &self.mem.cache[i];
            if (0..c).any(|at| !in_range(key_at(n, at), range)) { *floor = range.0; return Ok(Some(depth)); }
            return Ok(None);
        }
        for at in 0..c {
            let i = self.fetch(block)?;
            let n = &self.mem.cache[i];
            let (child, inner) = (child_at(n, at), child_range(n, at, range));
            // Wholly before where the last step stopped: already clean.
            if let (Some(ceil), Some(from)) = (inner.1, from) { if ceil <= from { continue; } }
            path[depth] = at;
            if let Some(d) = self.find_misplaced(child, depth + 1, inner, from, path, floor)? { return Ok(Some(d)); }
        }
        Ok(None)
    }
    /// Takes the leaf at `path` out of the tree (copy on write down the path, as `remove_in`).
    fn detach_in(&mut self, block: u64, path: &[usize], depth: usize) -> Result<(u64, bool)> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        let Some((&at, rest)) = path.split_first() else {
            // The leaf itself: its records are kept by the caller; the block goes.
            let i = self.fetch(block)?;
            self.drop_node(block, i)?;
            return Ok((block, true));
        };
        let (new_block, i) = self.writable(block)?;
        self.pin(i);
        if level(&self.mem.cache[i]) == 0 || at >= count(&self.mem.cache[i]) { return Err(Error::Corrupt); }
        let child = child_at(&self.mem.cache[i], at);
        let (new_child, empty) = self.detach_in(child, rest, depth + 1)?;
        if empty {
            let n = &mut self.mem.cache[i];
            let floor = key_at(n, at);
            remove_at(n, at);
            if at == 0 && count(n) > 0 {
                let rec = rec_at(n, 0);
                n[rec..rec + KEY_BYTES].copy_from_slice(&floor.bytes());
            }
        } else { set_child(&mut self.mem.cache[i], at, new_child); }
        self.mem.slots[i].dirty = true;
        self.unpin(i);
        if count(&self.mem.cache[i]) == 0 { self.drop_node(new_block, i)?; return Ok((new_block, true)); }
        Ok((new_block, false))
    }
    /// Every invariant, for tests and for a repair command later. Returns (nodes, data blocks).
    pub fn verify(&mut self) -> Result<(u64, u64)> {
        let root = self.root;
        let (mut nodes, mut data) = (0, 0);
        let mut last = None;
        self.verify_in(root, 0, None, (None, None), &mut last, &mut nodes, &mut data)?;
        // The saved map is what the commit left in memory.
        if self.v2 && !self.changed && !self.map_full { self.verify_map()?; }
        Ok((nodes, data))
    }
    fn verify_in(&mut self, block: u64, depth: usize, expect: Option<u8>, range: (Option<Key>, Option<Key>), last: &mut Option<Key>, nodes: &mut u64, data: &mut u64) -> Result<()> {
        if depth > MAX_DEPTH { return Err(Error::Corrupt); }
        *nodes += 1;
        if !bit(self.mem.used, block) { return Err(Error::Corrupt); }
        let i = self.fetch(block)?;
        let n = &self.mem.cache[i];
        let (lvl, c) = (level(n), count(n));
        if expect.is_some_and(|e| e != lvl) { return Err(Error::Corrupt); }
        for at in 0..c {
            let i = self.fetch(block)?;
            let n = &self.mem.cache[i];
            let k = key_at(n, at);
            if lvl == 0 {
                if last.is_some_and(|l| l >= k) || !in_range(k, range) { return Err(Error::Corrupt); }
                // Extents of one file do not overlap: the one before ends at or before this.
                if k.kind == K_EXT && k.id != SPACE {
                    if let Some(l) = *last {
                        if l.id == k.id && l.kind == K_EXT { if self.ext_end.get() > k.off { return Err(Error::Corrupt); } }
                    }
                }
                *last = Some(k);
                if k.kind == K_BLOCK {
                    *data += 1;
                    if !bit(self.mem.used, get_u64(val_at(n, at), 0)) { return Err(Error::Corrupt); }
                } else if k.kind == K_EXT && k.id != SPACE {
                    let (start, len) = ext_shape(val_at(n, at))?;
                    if start < SB_SLOTS || start + len > self.total { return Err(Error::Corrupt); }
                    for b in start..start + len { if !bit(self.mem.used, b) { return Err(Error::Corrupt); } }
                    *data += len;
                    self.ext_end.set(k.off + len);
                } else if k.id == SPACE && k.kind == K_REF {
                    let v = val_at(n, at);
                    if v.len() != 16 || get_u64(v, 0) == 0 || get_u64(v, 8) < 2 { return Err(Error::Corrupt); }
                }
            } else {
                let child = child_at(n, at);
                let inner = child_range(n, at, range);
                self.verify_in(child, depth + 1, Some(lvl - 1), inner, last, nodes, data)?;
            }
        }
        Ok(())
    }
}

fn sort_and_dedup_dirty(dirty: &mut [(u64, u32)]) -> usize {
    if dirty.len() <= 1 { return dirty.len(); }
    dirty.sort_unstable();
    let mut uniq = 1usize;
    for i in 1..dirty.len() {
        if dirty[i] != dirty[uniq - 1] {
            dirty[uniq] = dirty[i];
            uniq += 1;
        }
    }
    uniq
}
fn two_mut(cache: &mut [[u8; BLOCK]], a: usize, b: usize) -> (&mut [u8; BLOCK], &mut [u8; BLOCK]) {
    if a < b { let (l, r) = cache.split_at_mut(b); (&mut l[a], &mut r[0]) }
    else { let (l, r) = cache.split_at_mut(a); (&mut r[0], &mut l[b]) }
}
fn trim(path: &[u8]) -> &[u8] {
    let start = path.iter().position(|b| *b != b'/').unwrap_or(path.len());
    let end = path.iter().rposition(|b| *b != b'/').map_or(start, |i| i + 1);
    &path[start..end.max(start)]
}
fn encode_inode(kind: Kind, size: u64, mtime: u64) -> [u8; 17] {
    let mut v = [0; 17];
    v[0] = (kind == Kind::Dir) as u8;
    v[1..9].copy_from_slice(&size.to_le_bytes());
    v[9..17].copy_from_slice(&mtime.to_le_bytes());
    v
}
fn decode_inode(v: &[u8]) -> Result<(Kind, u64, u64)> {
    if v.len() != 17 { return Err(Error::Corrupt); }
    Ok((if v[0] == 1 { Kind::Dir } else { Kind::File }, get_u64(v, 1), get_u64(v, 9)))
}

#[cfg(test)]
mod dangling_tests {
    use super::*;
    extern crate std; struct Disk(std::vec::Vec<[u8; BLOCK]>);
    impl Device for Disk {
        fn blocks(&self) -> u64 { self.0.len() as u64 }
        fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> { *out = self.0[block as usize]; Ok(()) }
        fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()> { self.0[block as usize] = *data; Ok(()) }
        fn flush(&mut self) -> core::result::Result<(), ()> { Ok(()) }
    }
    #[test]
    fn a_name_without_its_object_can_be_removed_or_created_again() {
        let (mut cache, mut slots, mut used, mut pending, mut scratch) = ([[0; BLOCK]; 16], [Slot::EMPTY; 16], [0; 16], [0; 16], [0; BLOCK]);
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        let mut fs = Fs::format(Disk(std::vec![[0; BLOCK]; 1024]), memory).unwrap();
        fs.mkdir(b"/data", 0).unwrap();
        let id = fs.create(b"/data/wifi.conf", 0).unwrap();
        fs.commit().unwrap();
        // What the x17 had: the entry survived, its inode did not.
        fs.guarded(|f| f.remove(Key { id, kind: K_INODE, off: 0 })).unwrap();
        fs.commit().unwrap();
        assert_eq!(fs.open(b"/data/wifi.conf").map(|s| s.id), Err(Error::NotFound));
        let again = fs.create(b"/data/wifi.conf", 0).unwrap();
        assert_ne!(again, id);
        assert_eq!(fs.write(again, 0, b"ssid=x", 0), Ok(6));
        assert_eq!(fs.open(b"/data/wifi.conf").unwrap().size, 6);
        fs.guarded(|f| f.remove(Key { id: again, kind: K_INODE, off: 0 })).unwrap();
        assert_eq!(fs.remove_path(b"/data/wifi.conf"), Ok(()));
        assert_eq!(fs.open(b"/data/wifi.conf").map(|s| s.id), Err(Error::NotFound));
    }
    #[test]
    fn a_modified_time_can_be_set_and_stays_until_the_next_write() {
        let (mut cache, mut slots, mut used, mut pending, mut scratch) = ([[0; BLOCK]; 16], [Slot::EMPTY; 16], [0; 16], [0; 16], [0; BLOCK]);
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        let mut fs = Fs::format(Disk(std::vec![[0; BLOCK]; 1024]), memory).unwrap();
        let dir = fs.mkdir(b"/out", 100).unwrap();
        let id = fs.create(b"/out/a.o", 100).unwrap();
        assert_eq!(fs.write(id, 0, b"object", 100), Ok(6));
        assert_eq!(fs.set_mtime(id, 1_700_000_000), Ok(()));
        assert_eq!(fs.set_mtime(dir, 7), Ok(()));
        fs.commit().unwrap();
        let st = fs.open(b"/out/a.o").unwrap();
        assert_eq!((st.kind, st.size, st.mtime), (Kind::File, 6, 1_700_000_000));
        let st = fs.open(b"/out").unwrap();
        assert_eq!((st.kind, st.mtime), (Kind::Dir, 7));
        assert_eq!(fs.write(id, 6, b"!", 200), Ok(1));
        assert_eq!(fs.open(b"/out/a.o").unwrap().mtime, 200);
        assert_eq!(fs.set_mtime(9999, 1), Err(Error::NotFound));
    }
}

#[cfg(test)]
mod overwrite_tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;
    struct Disk(Vec<[u8; BLOCK]>);
    impl Device for Disk {
        fn blocks(&self) -> u64 { self.0.len() as u64 }
        fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> { *out = self.0[block as usize]; Ok(()) }
        fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()> { self.0[block as usize] = *data; Ok(()) }
        fn flush(&mut self) -> core::result::Result<(), ()> { Ok(()) }
        fn run_blocks(&self) -> usize { 64 }
    }
    fn fill(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect()
    }
    /// What the x17's /bin refresh did: many programs of mixed sizes, then every one
    /// replaced the way Files' clients replace a file (truncate to 0, write in pieces,
    /// commit every 8 MiB). Each must keep its name, size and bytes.
    #[test]
    fn replacing_every_file_in_a_full_folder_keeps_them_all() {
        const FILES: usize = 40;
        let blocks = 48 * 1024; // 192 MiB
        let mut cache = std::vec![[0u8; BLOCK]; 1024];
        let mut slots = std::vec![Slot::EMPTY; 1024];
        let (mut used, mut pending) = (std::vec![0u64; blocks / 64], std::vec![0u64; blocks / 64]);
        let mut scratch = [0u8; BLOCK];
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        // Format 1, one record per block: the tree the x17 /bin refresh broke, big enough
        // for the separator rules to matter (extents need a far bigger folder for that).
        let mut fs = Fs::format_version(Disk(std::vec![[0; BLOCK]; blocks]), memory, 1).unwrap();
        fs.mkdir(b"/bin", 0).unwrap();
        let size = |i: usize, round: u64| -> usize { [300_000usize, 1_500_000, 2_700_000, 40_000, 900_000][(i + round as usize) % 5] + i * 1000 };
        let name = |i: usize| std::format!("/bin/prog{:02}", i).into_bytes();
        let put = |fs: &mut Fs<'_, Disk>, i: usize, round: u64| {
            let path = name(i);
            let data = fill(round * 1000 + i as u64, size(i, round));
            let id = match fs.open(&path) {
                Ok(st) => { fs.truncate(st.id, 0, 0).unwrap(); fs.commit().unwrap(); st.id }
                Err(Error::NotFound) => { let id = fs.create(&path, 0).unwrap(); fs.commit().unwrap(); id }
                Err(e) => panic!("open {:?}", e),
            };
            let (mut at, mut since) = (0usize, 0usize);
            while at < data.len() {
                let n = (data.len() - at).min(64 * 1024);
                assert_eq!(fs.write(id, at as u64, &data[at..at + n], 0), Ok(n));
                at += n; since += n;
                if since >= 8 << 20 { fs.commit().unwrap(); since = 0; }
            }
            fs.commit().unwrap();
        };
        let check = |fs: &mut Fs<'_, Disk>, round: u64| {
            if let Err(e) = fs.verify() { panic!("round {} tree invariants: {:?}", round, e); }
            for i in 0..FILES {
                let want = fill(round * 1000 + i as u64, size(i, round));
                let st = fs.open(&name(i)).unwrap_or_else(|e| panic!("round {} prog{:02}: {:?}", round, i, e));
                assert_eq!(st.size, want.len() as u64, "round {} prog{:02} size", round, i);
                let mut got = std::vec![0u8; want.len()];
                assert_eq!(fs.read(st.id, 0, &mut got), Ok(want.len()));
                assert!(got == want, "round {} prog{:02} bytes", round, i);
            }
        };
        for i in 0..FILES { put(&mut fs, i, 0); }
        check(&mut fs, 0);
        for round in 1..4 {
            for i in 0..FILES { put(&mut fs, i, round); }
            check(&mut fs, round);
        }
    }

    /// Gate only (scripts/sexfs_host_gate.sh): a build without the separator rules (the
    /// sexfs the x17 ran) writes the volume a /bin refresh leaves, and which files' last
    /// replacement fully went through.
    #[test]
    fn overwrite_damage_image_is_written_when_asked() {
        let Ok(out) = std::env::var("SEXFS_WRITE_OVERWRITE_IMAGE") else { return };
        let blocks = 48 * 1024;
        let mut cache = std::vec![[0u8; BLOCK]; 1024];
        let mut slots = std::vec![Slot::EMPTY; 1024];
        let (mut used, mut pending) = (std::vec![0u64; blocks / 64], std::vec![0u64; blocks / 64]);
        let mut scratch = [0u8; BLOCK];
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        // Format 1, one record per block: the tree the x17 /bin refresh broke, big enough
        // for the separator rules to matter (extents need a far bigger folder for that).
        let mut fs = Fs::format_version(Disk(std::vec![[0; BLOCK]; blocks]), memory, 1).unwrap();
        fs.mkdir(b"/bin", 0).unwrap();
        let mut last = std::vec![None::<u64>; 40];
        for round in 0..3u64 {
            for i in 0..40usize {
                let path = std::format!("/bin/prog{:02}", i).into_bytes();
                let data = fill(round * 1000 + i as u64, [300_000usize, 1_500_000, 2_700_000, 40_000, 900_000][(i + round as usize) % 5] + i * 1000);
                let ok = (|| -> Result<()> {
                    let id = match fs.open(&path) {
                        Ok(st) => { fs.truncate(st.id, 0, 0)?; st.id }
                        Err(Error::NotFound) => fs.create(&path, 0)?,
                        Err(e) => return Err(e),
                    };
                    fs.commit()?;
                    let mut at = 0;
                    while at < data.len() { let n = (data.len() - at).min(64 * 1024); if fs.write(id, at as u64, &data[at..at + n], 0)? != n { return Err(Error::NoSpace); } at += n; }
                    fs.commit()
                })();
                if ok.is_err() { let _ = fs.rollback(); }
                last[i] = if ok.is_ok() { Some(round) } else { None };
            }
        }
        let _ = fs.commit();
        let (disk, _) = fs.into_parts();
        let bytes: Vec<u8> = disk.0.iter().flat_map(|b| b.iter().copied()).collect();
        std::fs::write(&out, bytes).unwrap();
        let list: std::string::String = last.iter().enumerate().filter_map(|(i, r)| r.map(|r| std::format!("{} {}\n", i, r))).collect();
        std::fs::write(std::format!("{}.files", out), list).unwrap();
    }
    /// Gate only: today's sexfs mounts that volume, heals it in place, and every file
    /// whose replacement went through reads back whole.
    #[test]
    fn an_overwrite_damaged_volume_heals() {
        let Ok(path) = std::env::var("SEXFS_OVERWRITE_IMAGE") else { return };
        let raw = std::fs::read(&path).unwrap();
        let disk = Disk(raw.chunks(BLOCK).map(|c| c.try_into().unwrap()).collect());
        let blocks = disk.0.len();
        let mut cache = std::vec![[0u8; BLOCK]; 1024];
        let mut slots = std::vec![Slot::EMPTY; 1024];
        let (mut used, mut pending) = (std::vec![0u64; blocks / 64], std::vec![0u64; blocks / 64]);
        let mut scratch = [0u8; BLOCK];
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        let mut fs = Fs::mount(disk, memory).unwrap();
        let found = fs.misplaced();
        // As Files does between requests: one leaf a step (Files takes 4), each step committed, and
        // ordinary writes in between.
        let (mut moved, mut steps) = (0, 0u64);
        loop {
            let (n, done) = fs.heal_step(1).unwrap();
            fs.commit().unwrap();
            moved += n;
            steps += 1;
            if done { break; }
            assert!(steps < 10_000, "heal does not converge");
            if steps % 3 == 0 {
                let id = fs.create(std::format!("/bin/new{}", steps).as_bytes(), 0).unwrap();
                fs.write(id, 0, &fill(steps, 70_000), 0).unwrap();
                fs.commit().unwrap();
            }
        }
        assert_eq!(fs.misplaced(), 0);
        fs.verify().expect("healed tree invariants");
        let list = std::fs::read_to_string(std::format!("{}.files", path)).unwrap();
        let mut whole = 0;
        for line in list.lines() {
            let mut it = line.split(' ').map(|x| x.parse::<u64>().unwrap());
            let (i, round) = (it.next().unwrap() as usize, it.next().unwrap());
            let want = fill(round * 1000 + i as u64, [300_000usize, 1_500_000, 2_700_000, 40_000, 900_000][(i + round as usize) % 5] + i * 1000);
            let st = fs.open(std::format!("/bin/prog{:02}", i).as_bytes()).unwrap_or_else(|e| panic!("prog{:02}: {:?}", i, e));
            assert_eq!(st.size, want.len() as u64, "prog{:02} size", i);
            let mut got = std::vec![0u8; want.len()];
            assert_eq!(fs.read(st.id, 0, &mut got), Ok(want.len()));
            assert!(got == want, "prog{:02} bytes", i);
            whole += 1;
        }
        let mut s3 = 3;
        while s3 <= steps { if s3 % 3 == 0 { let st = fs.open(std::format!("/bin/new{}", s3).as_bytes()).unwrap(); let mut got = std::vec![0u8; 70_000]; assert_eq!(fs.read(st.id, 0, &mut got), Ok(70_000)); assert!(got == fill(s3, 70_000)); } s3 += 3; }
        std::println!("[sexfs.overwrite.heal] misplaced={} moved={} steps={} files_whole={}", found, moved, steps, whole);
        assert!(found > 0, "the old build's image had nothing to heal");
    }
}
