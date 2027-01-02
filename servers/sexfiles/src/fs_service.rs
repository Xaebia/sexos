//! Hosts the filesystem on the disk past the fixed DiskFS area. Paths come through
//! a region the client can still write, so they are copied before use.
use crate::backends::diskfs::DiskFs;
use sex_pdx::fs as w;
use sex_pdx::program_store as store;
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
use sex_pdx::SLOT_BUF_LEND;
use sexfs::{Device, Error, Fs, Kind, Memory, Slot, BLOCK};

#[path = "handles.rs"]
mod handles;

const SECTORS: u64 = (BLOCK / 512) as u64;
/// Blocks of tree cached in memory, once Files' memory has grown to hold them.
const CACHE: usize = 1024;
/// What Files has when its memory cannot grow: 64 blocks and a map for 16 GiB.
const SMALL_CACHE: usize = 64;
const SMALL_MAP_WORDS: usize = 65536;
static mut SMALL_BLOCKS: [[u8; BLOCK]; SMALL_CACHE] = [[0; BLOCK]; SMALL_CACHE];
static mut SMALL_SLOTS: [Slot; SMALL_CACHE] = [Slot::EMPTY; SMALL_CACHE];
static mut SMALL_USED: [u64; SMALL_MAP_WORDS] = [0; SMALL_MAP_WORDS];
static mut SMALL_PENDING: [u64; SMALL_MAP_WORDS] = [0; SMALL_MAP_WORDS];
/// Where the filesystem's memory lives: (cache, slots, words, used, pending).
static mut PLACE: (*mut [u8; BLOCK], *mut Slot, usize, usize, *mut u64, *mut u64) =
    (core::ptr::null_mut(), core::ptr::null_mut(), 0, 0, core::ptr::null_mut(), core::ptr::null_mut());
static mut SCRATCH: [u8; BLOCK] = [0; BLOCK];
/// Files' own copy of one request's data.
static mut OWN: [u8; w::DATA_MAX] = [0; w::DATA_MAX];
static mut STATE: State = State::Untried;
/// First sector of the active SexFS volume (`w::BASE_LBA` or `store::EXPANDED_FS_BASE_LBA`).
static mut FS_BASE_LBA: u64 = w::BASE_LBA;
const _: () = assert!(
    store::LEGACY_FS_BASE_LBA == w::BASE_LBA
        && store::MIN_FS_SECTORS == w::MIN_SECTORS - w::BASE_LBA
);
pub(crate) fn fs_base_lba() -> u64 { unsafe { FS_BASE_LBA } }
/// Upper exclusive LBA bound for disk program store reads so they never overlap a mounted volume.
pub(crate) fn store_limit_lba() -> u64 {
    match unsafe { &*core::ptr::addr_of!(STATE) } {
        State::Ready(_) => fs_base_lba(),
        _ => store::EXPANDED_FS_BASE_LBA,
    }
}
/// Writes and small changes (create, remove, rename, truncate, set time, new folder) are
/// not committed one request at a time (each commit costs two device flushes, and a save
/// is four or five requests). They are committed together on SYNC, before any larger
/// change, once this many bytes wait, when no request has come for `COMMIT_DELAY` ticks,
/// when a rename publishes a save, and never later than `COMMIT_AGE` ticks after the
/// first of them. A commit is all or
/// nothing, so a power cut leaves the files as they were before or after the whole
/// group; a program that needs its bytes on the disk before it goes on asks with SYNC.
const COMMIT_BYTES: u64 = 8 * 1024 * 1024;
const COMMIT_DELAY: u64 = 20;
const COMMIT_AGE: u64 = 250;
/// A small change waits for the group commit only while this many blocks are free and
/// the files it frees are no bigger than `GROUP_FILE_MAX`: then it cannot run out of
/// room half way, so it never needs a rollback that would also undo answered requests.
const GROUP_FREE_MIN: u64 = 16 * 1024;
const GROUP_FILE_MAX: u64 = 16 * 1024 * 1024;
static mut UNCOMMITTED: u64 = 0;
static mut LAST_WRITE: u64 = 0;
/// Tick of the oldest change still waiting (meaningful while `UNCOMMITTED` is not 0).
static mut FIRST_WRITE: u64 = 0;
/// The request being run leaves its commit to the group (see `settle`).
static mut GROUPED: bool = false;
/// Ends a change: its own commit now, or the group's later.
fn settle<D: sexfs::Device>(fs: &mut Fs<'static, D>) -> Result<(), Error> { if unsafe { GROUPED } { Ok(()) } else { fs.commit() } }
fn pend(bytes: u64) {
    unsafe {
        let now = sex_pdx::get_ticks();
        if UNCOMMITTED == 0 { FIRST_WRITE = now; }
        UNCOMMITTED += bytes.max(1);
        LAST_WRITE = now;
    }
}
/// May this change wait for the group commit? Returns `(grouped, pre_open)` where
/// `pre_open` carries the already-performed `fs.open` for `REMOVE`/`TRUNCATE` (the target)
/// or `RENAME` (the destination `b`) so later checks reuse it without extra B+tree walks.
/// `CREATE`, `MKDIR`, and `SET_TIME` never free blocks, so they skip `fs.open` entirely.
fn plan_group(
    fs: &mut Fs<'static, Disk>,
    kind: u8,
    path: &[u8],
    rename_halves: Option<(&[u8], &[u8])>,
) -> (bool, Option<Result<sexfs::Stat, Error>>) {
    if !matches!(kind, w::CREATE | w::MKDIR | w::REMOVE | w::RENAME | w::TRUNCATE | w::SET_TIME) {
        return (false, None);
    }
    if fs.statfs().free < GROUP_FREE_MIN { return (false, None); }
    let outside = |p: &[u8]| crate::volumes::owns(p) || crate::home::owns(p) || p == sex_pdx::home_lock::IMAGE;
    match kind {
        w::RENAME => {
            let Some((a, b)) = rename_halves else { return (false, None) };
            if outside(a) || outside(b) { return (false, None); }
            let dst = fs.open(b);
            let ok = dst.as_ref().map_or(true, |st| st.size <= GROUP_FILE_MAX);
            (ok, Some(dst))
        }
        w::CREATE | w::MKDIR | w::SET_TIME => (!outside(path), None),
        w::REMOVE | w::TRUNCATE => {
            if outside(path) { return (false, None); }
            let st = fs.open(path);
            let ok = st.as_ref().map_or(true, |st| st.size <= GROUP_FILE_MAX);
            (ok, Some(st))
        }
        _ => (false, None),
    }
}
/// Matches `sexfs::Fs::parent_from`'s final-component validation so `REMOVE`/`RENAME`
/// `NotFound` short-circuits preserve exact `Error::Name` precedence on `.` / `..` / `/`.
fn last_component_valid(path: &[u8]) -> bool {
    let start = path.iter().position(|b| *b != b'/').unwrap_or(path.len());
    let end = path.iter().rposition(|b| *b != b'/').map_or(start, |i| i + 1);
    let trimmed = &path[start..end.max(start)];
    if trimmed.is_empty() { return false; }
    let name = match trimmed.iter().rposition(|b| *b == b'/') {
        Some(i) => &trimmed[i + 1..],
        None => trimmed,
    };
    !name.is_empty()
        && name.len() <= sexfs::NAME_MAX
        && name != b"."
        && name != b".."
        && !name.iter().any(|b| *b == b'/' || *b == 0)
}
/// `groups` for a request through a handle (`handles`), which knows the objects by id:
/// `freed` is what the change may free (the file cut, removed or replaced).
pub(crate) fn groups_held(fs: &mut Fs<'static, Disk>, kind: u8, flags: u64, freed: Option<sexfs::Stat>) -> bool {
    let changes = matches!(kind, w::CREATE | w::MKDIR | w::REMOVE | w::RENAME | w::TRUNCATE | w::SET_TIME)
        || kind == w::OPEN && flags & (w::open::CREATE | w::open::TRUNC) != 0;
    changes && fs.statfs().free >= GROUP_FREE_MIN && freed.map_or(true, |st| st.size <= GROUP_FILE_MAX)
}
/// `run_from` with the group commit on (`grouped`), as a path request's `run` is.
pub(crate) fn run_held(fs: &mut Fs<'static, Disk>, grouped: bool, r: w::Request, base: u64, path: &[u8], to_base: u64, data: &mut [u8]) -> Result<u32, Error> {
    unsafe { GROUPED = grouped; }
    let result = run_from(fs, r, base, path, to_base, data);
    unsafe { GROUPED = false; }
    result
}
/// A grouped change through a handle succeeded: it waits with the writes, and a rename
/// (how a save is published) takes the group to the disk before its reply. False if
/// that commit failed.
pub(crate) fn grouped_done(fs: &mut Fs<'static, Disk>, kind: u8) -> bool {
    pend(1);
    let publish = kind == w::RENAME;
    if publish || unsafe { UNCOMMITTED >= COMMIT_BYTES || LAST_WRITE.saturating_sub(FIRST_WRITE) >= COMMIT_AGE } { commit_writes(fs); }
    !(publish && fs.has_changes())
}
/// A grouped change through a handle failed after it changed something: back to the
/// last commit, and the group waiting with it is lost (said, as for a path request).
pub(crate) fn grouped_failed(fs: &mut Fs<'static, Disk>, kind: u8, e: Error) {
    let lost = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(UNCOMMITTED), 0) };
    if lost != 0 { sex_pdx::serial_record!("[files.fs.group.lost] kind={} waiting={} error={:?}", kind, lost, e); }
    let _ = fs.rollback();
    crate::versions::reset_cache();
    forget_stats(None);
}
/// Uncommitted writes are waiting: the server polls rather than blocks until they commit.
pub fn writes_pending() -> bool { unsafe { UNCOMMITTED != 0 } }
/// Bytes written outside a WRITE request (a mounted volume's image): committed like one.
pub fn wrote(bytes: u64) { pend(bytes) }
/// Called when no request is waiting. Commits once writes have rested `COMMIT_DELAY` ticks.
pub fn commit_when_idle() {
    let now = sex_pdx::get_ticks();
    if !writes_pending() || (now.saturating_sub(unsafe { LAST_WRITE }) < COMMIT_DELAY && now.saturating_sub(unsafe { FIRST_WRITE }) < COMMIT_AGE) { return; }
    if let State::Ready(fs) = unsafe { &mut *core::ptr::addr_of_mut!(STATE) } { commit_writes(fs); }
}
pub(crate) fn commit_now(fs: &mut Fs<'static, Disk>) { commit_writes(fs) }
fn commit_writes(fs: &mut Fs<'static, Disk>) {
    let bytes = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(UNCOMMITTED), 0) };
    // Home's own commit first: its blocks then go out with the system's.
    crate::home::sync(fs);
    if let Err(e) = fs.commit() { forget_stats(None); sex_pdx::serial_record!("[files.fs.commit.failed] bytes={} error={:?}", bytes, e); }
    crate::organize::committed(fs);
}
static mut HEAL: (u64, u64, bool) = (0, 0, false); // (steps, records moved, gave up)
/// Misplaced records wait to be healed: the server polls rather than blocks.
fn misplaced_pending() -> bool {
    match unsafe { &*core::ptr::addr_of!(STATE) } { State::Ready(fs) => fs.misplaced() > 0 && !unsafe { HEAL.2 }, _ => false }
}
/// Healing, or reading through the tree after a mount that read only the saved
/// free-space map (format 2): the server polls rather than blocks.
pub fn heal_pending() -> bool {
    misplaced_pending() || matches!(unsafe { &*core::ptr::addr_of!(STATE) }, State::Ready(fs) if !fs.scrubbed())
}
static mut SCRUB_PACE: crate::scrub_pace::Pace = crate::scrub_pace::Pace::new();
/// A request was taken: the check of the tree stands back while they keep coming.
pub fn request_taken() {
    if heal_pending() { unsafe { (*core::ptr::addr_of_mut!(SCRUB_PACE)).request(sex_pdx::get_ticks()) } }
}
/// Once requests rest (`scrub_pace`), after any heal: the next few leaves of the tree read and checked
/// (what mounting a format 1 disk did all at once). Damage found here is logged and
/// committed as "walk me": the next start walks the tree, meets it and repairs.
fn scrub_idle(fs: &mut Fs<'static, Disk>) {
    let pace = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PACE) };
    let now = sex_pdx::get_ticks();
    if !pace.due(now) { return; }
    let (steps, ticks) = (pace.steps(), now.saturating_sub(pace.first));
    match fs.scrub_step(crate::scrub_pace::LEAVES) {
        Ok(false) => if steps >= 1024 && steps.is_power_of_two() { sex_pdx::serial_record!("[files.fs.scrub.progress] steps={} quiet={} shared={} ticks={}", steps, pace.quiet, pace.shared, ticks); },
        Ok(true) => sex_pdx::serial_record!("[files.fs.scrubbed] steps={} quiet={} shared={} ticks={}", steps, pace.quiet, pace.shared, ticks),
        Err(e) => {
            let saved = fs.commit();
            sex_pdx::serial_record!("[files.fs.scrub.damaged] steps={} error={:?} repair=next_start saved={}", steps, e, saved.is_ok() as u8);
        }
    }
}
/// Between requests: a few leaves of records an older sexfs misplaced (names whose
/// inode or blocks "were not found") put back where lookups find them, each step its own
/// commit, so requests are answered all the while.
pub fn heal_idle() {
    if writes_pending() || !heal_pending() { return; }
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return };
    if !misplaced_pending() { scrub_idle(fs); return; }
    let heal = unsafe { &mut *core::ptr::addr_of_mut!(HEAL) };
    let found = fs.misplaced();
    match fs.heal_step(4).and_then(|(moved, done)| fs.commit().map(|_| (moved, done))) {
        Ok((moved, done)) => {
            heal.0 += 1;
            heal.1 += moved;
            if moved != 0 { forget_stats(None); }
            if done {
                sex_pdx::serial_record!("[files.fs.healed] steps={} moved={}", heal.0, heal.1);
                if fs.version() == 1 && fs.misplaced() == 0 {
                    settle_format(fs);
                }
            }
            else if heal.0.is_power_of_two() { sex_pdx::serial_record!("[files.fs.heal.progress] steps={} moved={} misplaced_at_mount={}", heal.0, heal.1, found); }
        }
        Err(e) => {
            heal.2 = true;
            let _ = fs.rollback();
            forget_stats(None);
            sex_pdx::serial_record!("[files.fs.heal.failed] steps={} moved={} error={:?}", heal.0, heal.1, e);
        }
    }
}
/// Between requests: the Organizer's next event, once nothing waits to be committed.
/// The folder layout's move-once (`layout`) waits for its turn between requests.
pub fn layout_pending() -> bool {
    crate::layout::pending() && !misplaced_pending() && matches!(unsafe { &*core::ptr::addr_of!(STATE) }, State::Ready(_))
}
/// Between requests, once the store has healed: the folder layout's move-once.
pub fn layout_idle() {
    if writes_pending() || !layout_pending() { return; }
    let mut handle = [0u8; 32];
    let n = crate::account_store::first_handle(&mut handle);
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return };
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    crate::layout::step(fs, n.map(|n| &handle[..n]), now);
    forget_stats(None);
}
pub fn organize_idle() {
    if writes_pending() { return; }
    match unsafe { &mut *core::ptr::addr_of_mut!(STATE) } {
        // On Files' own stack: `home::deep` would take 256 KiB from a 128 KiB heap.
        State::Ready(fs) => if crate::organize::pending() { crate::organize::step(fs) },
        State::Absent => crate::organize::unmounted(),
        // Not mounted until the first request; nothing has arrived before it.
        State::Untried => {}
    }
}
pub(crate) fn forget_all_stats() { forget_stats(None) }
/// Clients' regions, found once: (address, 0 until looked up, u64::MAX if absent).
static mut REGIONS: [u64; 64] = [0; 64];
/// Bitmask of clients whose `stat_cache` may hold entries (bit `i` = client `i`).
/// Starts all-ones so a restarted Files sweeps any pre-restart client caches on mount.
static mut STAT_CACHE_NONEMPTY: u64 = u64::MAX;
#[inline]
fn stat_cache_mark(index: usize) {
    if index < 64 { unsafe { *core::ptr::addr_of_mut!(STAT_CACHE_NONEMPTY) |= 1u64 << index; } }
}
#[inline]
fn stat_cache_clear_bit(index: usize) {
    if index < 64 { unsafe { *core::ptr::addr_of_mut!(STAT_CACHE_NONEMPTY) &= !(1u64 << index); } }
}
#[inline]
fn stat_cache_any_nonempty() -> bool {
    unsafe { *core::ptr::addr_of!(STAT_CACHE_NONEMPTY) != 0 }
}
// Files serves requests serially. Device counters are sampled only around an
// authenticated client's READ, never exposed as other clients' global activity.
static mut DEVICE_READ_CALLS: u64 = 0;
static mut DEVICE_READ_BYTES: u64 = 0;
static mut READ_IO: [w::ReadIoStats; 64] = [w::ReadIoStats::ZERO; 64];
const _: () = assert!(w::PROGRAM_INDEX_BASE + PROGRAM_ROWS <= 64);
fn client_cache(index: usize) -> Option<&'static [u8]> {
    if let Some(k)=index.checked_sub(w::PROGRAM_INDEX_BASE) {
        if let Some(row)=sex_pdx::app_catalog::INCARNATIONS.iter().filter(|r|r.app==sex_pdx::app_catalog::App::Program).nth(k) {
            if crate::restricted_runtime::denied(row.target){return None;}
        }
    }

    let regions = unsafe { &mut *core::ptr::addr_of_mut!(REGIONS) };
    let slot = regions.get_mut(index)?;
    if *slot == 0 {
        *slot = sex_pdx::memory_region_view(w::provider_slot(index), 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE)
            .map(|v| v.virtual_address).unwrap_or(u64::MAX);
    }
    if *slot == u64::MAX { return None; }
    Some(unsafe { core::slice::from_raw_parts((*slot as usize + w::CACHE_AT) as *const u8, w::CACHE_BYTES) })
}
/// Clears what clients were told about `file` (a file id), or about
/// everything, before the change can be seen. Only Files' own answers are touched,
/// never a client's data.
fn forget_stats(file: Option<u64>) {
    forget_stats_ids(file.map(|id| (id, None)));
}
/// Clears entries for up to two file ids (`a`, optional `b`) across clients with non-empty
/// stat caches, without wiping unrelated cached entries.
fn forget_stats_pair(a: u64, b: Option<u64>) {
    forget_stats_ids(Some((a, b)));
}
fn forget_stats_ids(ids: Option<(u64, Option<u64>)>) {
    static mut CLEARED: u64 = 0;
    let limit = w::PROGRAM_INDEX_BASE + PROGRAM_ROWS;
    let mut mask = unsafe { *core::ptr::addr_of!(STAT_CACHE_NONEMPTY) };
    if mask == 0 { return; }
    if ids.is_none() {
        unsafe { *core::ptr::addr_of_mut!(STAT_CACHE_NONEMPTY) = 0; }
    }
    while mask != 0 {
        let index = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if index >= limit { break; }
        if let Some(cache) = client_cache(index) {
            let n = match ids {
                None => w::stat_cache::forget(cache, None) as u64,
                Some((a, None)) => w::stat_cache::forget(cache, Some(a)) as u64,
                Some((a, Some(b))) => {
                    w::stat_cache::forget(cache, Some(a)) as u64
                        + if b != a { w::stat_cache::forget(cache, Some(b)) as u64 } else { 0 }
                }
            };
            if n != 0 {
                unsafe {
                    CLEARED += n;
                    let total = CLEARED;
                    if total.is_power_of_two() {
                        sex_pdx::serial_record!("[files.stat_cache.forget] cleared={}", total);
                    }
                }
            }
        } else if ids.is_some() {
            stat_cache_clear_bit(index);
        }
    }
}
/// Before power goes: commits waiting writes and flushes the disk's own cache.
pub fn flush_for_power() -> bool {
    let committed = match unsafe { &mut *core::ptr::addr_of_mut!(STATE) } {
        State::Ready(fs) => {
            if writes_pending() { commit_writes(fs); }
            !fs.has_changes()
        }
        _ => true,
    };
    // Flushes and notifies the drive of the power loss (NVMe CC.SHN) in one call.
    committed && DiskFs::diskfs_block_shutdown() == 0
}
enum State { Untried, Absent, Ready(Fs<'static, Disk>) }

/// Device reads of file payload, for the asking client's READ_IO counters. Bytes are
/// charged to the request they are handed to: blocks read ahead are charged when a later
/// request takes them (`readahead_hit_bytes`), never when fetched, so readahead that is
/// evicted before use is never charged twice once it is fetched again.
fn record_read_io(outcome: crate::page_cache::ReadOutcome) {
    unsafe {
        if outcome.device_calls > 0 {
            DEVICE_READ_CALLS = DEVICE_READ_CALLS.saturating_add(outcome.device_calls);
        }
        let bytes = outcome.demand_device_bytes.saturating_add(outcome.readahead_hit_bytes) as u64;
        if bytes > 0 {
            DEVICE_READ_BYTES = DEVICE_READ_BYTES.saturating_add(bytes);
        }
    }
}
static mut HEAP_GROWN: bool = false;

/// Lazy, heap-sized file data page cache and multi-stream adaptive read-ahead (#307).
///
/// Allocates 0 heap bytes at boot/mount. On the first file data read, it inspects
/// `sex_rt::heap_usage()`, `HEAP_GROWN`, and `sex_pdx::program_memory::pressure()` via
/// [`crate::page_cache::PageCache::new_for_budget`] so it never starves Files' 128 KiB
/// fixed ELF heap or tight QEMU `program_frames`.
pub(crate) mod ahead {
    use crate::page_cache::{
        read_cached_run, CacheStats, HeapBudget, PageCache, ReadAheadTracker, ReadOutcome,
        BLOCK_SIZE,
    };
    use sex_pdx::fs as w;

    static mut PAGE_CACHE: Option<PageCache> = None;
    static mut TRACKER: ReadAheadTracker = ReadAheadTracker::new();
    static mut SERVED: u64 = 0;

    fn ensure_cache() -> &'static mut PageCache {
        unsafe {
            let slot = &mut *core::ptr::addr_of_mut!(PAGE_CACHE);
            if slot.is_none() {
                let usage = sex_rt::heap_usage();
                let arena_grown = super::HEAP_GROWN;
                let pressure = sex_pdx::program_memory::pressure();
                let budget = HeapBudget {
                    heap_total_bytes: usage.total,
                    heap_free_bytes: usage.free,
                    arena_grown,
                    pressure,
                };
                let cache = PageCache::new_for_budget(budget);
                let cap = cache.capacity();
                let es = cache.elastic_stats();
                sex_pdx::serial_record!(
                    "[files.page_cache.init] capacity_blocks={} ceiling_blocks={} bytes={} arena_grown={} heap_total={} heap_free={} pressure={}",
                    cap,
                    es.current_ceiling,
                    cap * BLOCK_SIZE,
                    arena_grown as u8,
                    usage.total,
                    usage.free,
                    pressure
                );
                *slot = Some(cache);
            }
            slot.as_mut().unwrap()
        }
    }

    /// Polls memory pressure on an already-initialized page cache (never triggers lazy alloc).
    pub fn poll_pressure() {
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PAGE_CACHE)).as_mut() {
                cache.poll_pressure();
            }
        }
    }

    /// Drops all cached data blocks and stream trackers (e.g. on remount).
    /// Never triggers lazy allocation if the cache has not been initialized yet.
    pub fn forget() {
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PAGE_CACHE)).as_mut() {
                cache.clear();
            }
            (*core::ptr::addr_of_mut!(TRACKER)).reset();
        }
        super::image_cache::clear();
    }

    /// Coherently invalidates cached data blocks overlapping `[offset, offset + size)`
    /// in raw device bytes. No-op (and never allocates) before the cache is initialized.
    pub fn invalidate_byte_range(offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let base_bytes = super::fs_base_lba().saturating_mul(512);
        let end_bytes = offset.saturating_add(size);
        if end_bytes <= base_bytes {
            return;
        }
        let rel_start = offset.saturating_sub(base_bytes);
        let rel_end = end_bytes.saturating_sub(base_bytes);
        let first_block = rel_start / BLOCK_SIZE as u64;
        let last_block = rel_end.div_ceil(BLOCK_SIZE as u64);
        let count = last_block.saturating_sub(first_block);
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PAGE_CACHE)).as_mut() {
                cache.invalidate_range(first_block, count);
            }
        }
    }

    /// Current page cache diagnostic counters.
    #[allow(dead_code)]
    pub fn stats() -> CacheStats {
        unsafe {
            match (*core::ptr::addr_of!(PAGE_CACHE)).as_ref() {
                Some(cache) => cache.stats(),
                None => CacheStats::default(),
            }
        }
    }

    /// Reads `out` starting at block `first` through the lazy page cache, fetching only
    /// contiguous missing ranges (plus adaptive read-ahead when enabled) via `read_device`.
    pub fn read_blocks<F>(
        disk_blocks: u64,
        first: u64,
        out: &mut [u8],
        staging: &mut [u8],
        enable_readahead: bool,
        hint_ahead: usize,
        read_device: F,
    ) -> Result<ReadOutcome, ()>
    where
        F: FnMut(u64, usize, &mut [u8]) -> Result<(), ()>,
    {
        let cache = ensure_cache();
        let tracker = unsafe { &mut *core::ptr::addr_of_mut!(TRACKER) };
        let outcome = read_cached_run(
            cache,
            tracker,
            disk_blocks,
            first,
            out,
            staging,
            enable_readahead,
            hint_ahead,
            read_device,
        )?;
        if outcome.readahead_hit_bytes > 0 {
            unsafe {
                SERVED = SERVED.saturating_add(1);
                let served = SERVED;
                if served.is_power_of_two() {
                    let s = cache.stats();
                    sex_pdx::serial_record!(
                        "[files.readahead] served={} hits={} misses={} ra_hits={} evictions={}",
                        served,
                        s.hits,
                        s.misses,
                        s.readahead_hits,
                        s.evictions
                    );
                }
            }
        }
        Ok(outcome)
    }
}

/// Bounded in-RAM LRU cache of recently launched ELF program images (`/bin/*` and
/// disk program store). Sized from `sexfiles`'s grown service arena so it never
/// allocates on the 128 KiB fixed ELF heap or under memory pressure.
pub(crate) mod image_cache {
    use crate::program_cache::{budget_for_heap_elastic, ProgramCache, FIXED_HEAP_BYTES};

    static mut PROGRAM_CACHE: Option<ProgramCache> = None;
    static mut PREWARMED: bool = false;

    fn ensure_cache() -> &'static mut ProgramCache {
        unsafe {
            let slot = &mut *core::ptr::addr_of_mut!(PROGRAM_CACHE);
            if slot.is_none() {
                let usage = sex_rt::heap_usage();
                let arena_grown = super::HEAP_GROWN;
                let pressure = sex_pdx::program_memory::pressure();
                let (max_slots, max_bytes) =
                    budget_for_heap_elastic(usage.total, usage.free, arena_grown, pressure);
                let cache = if arena_grown && usage.total > FIXED_HEAP_BYTES {
                    ProgramCache::new_elastic(max_slots, max_bytes)
                } else {
                    ProgramCache::new(max_bytes)
                };
                let es = cache.elastic_stats();
                sex_pdx::serial_record!(
                    "[files.program_cache.init] max_slots={} max_bytes={} ceiling_bytes={} arena_grown={} heap_total={} heap_free={} pressure={}",
                    max_slots,
                    max_bytes,
                    es.current_ceiling,
                    arena_grown as u8,
                    usage.total,
                    usage.free,
                    pressure
                );
                *slot = Some(cache);
            }
            slot.as_mut().unwrap()
        }
    }

    pub fn poll_pressure() {
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PROGRAM_CACHE)).as_mut() {
                cache.poll_pressure();
            }
        }
    }

    pub fn get_path(path: &[u8], out: &mut [u8]) -> Option<Result<usize, ()>> {
        ensure_cache().get_path(path, out)
    }

    pub fn warm_meta_path(path: &[u8]) -> Option<crate::program_cache::ElfWarmMeta> {
        ensure_cache().warm_meta_path(path)
    }

    /// Pre-warms core frequently-launched `/bin/` binaries into `ProgramCache` once the
    /// grown service arena has headroom, keeping total pre-warmed bytes <= `max_bytes / 2`.
    pub fn prewarm_defaults<D: sexfs::Device>(fs: &mut sexfs::Fs<'static, D>, scratch: &mut [u8]) {
        if unsafe { PREWARMED } || sex_pdx::program_memory::pressure() > 0 {
            return;
        }
        unsafe { PREWARMED = true; }
        let cache = ensure_cache();
        let cap = cache.max_bytes() / 2;
        if cap == 0 || scratch.is_empty() {
            return;
        }
        let mut warmed = 0usize;
        let mut total_bytes = 0usize;
        for path in [&b"/bin/jot"[..], &b"/bin/spindle"[..], &b"/bin/climax"[..]] {
            if cache.warm_meta_path(path).is_some() {
                continue;
            }
            let Ok(st) = fs.open(path) else { continue };
            if st.kind != sexfs::Kind::File || st.size == 0 || st.size as usize > scratch.len() {
                continue;
            }
            let sz = st.size as usize;
            if total_bytes + sz > cap {
                continue;
            }
            let mut done = 0usize;
            let mut ok = true;
            while done < sz {
                match fs.read(st.id, done as u64, &mut scratch[done..sz]) {
                    Ok(0) | Err(_) => {
                        ok = false;
                        break;
                    }
                    Ok(n) => done += n,
                }
            }
            if ok && cache.put_path(path, &scratch[..sz]) {
                warmed += 1;
                total_bytes += sz;
            }
        }
        if warmed > 0 {
            sex_pdx::serial_record!("[files.program_cache.prewarm] entries={} bytes={}", warmed, total_bytes);
        }
    }

    pub fn put_path(path: &[u8], data: &[u8]) {
        let p = sex_pdx::program_memory::pressure();
        if p >= sex_pdx::program_memory::PRESSURE_CRITICAL {
            clear();
            return;
        }
        let cache = ensure_cache();
        if p > 0 {
            cache.poll_pressure();
        }
        let _ = cache.put_path(path, data);
    }

    pub fn get_store(
        name: [u64; 2],
        expected_len: u32,
        expected_hash: u64,
        out: &mut [u8],
    ) -> Option<Result<usize, ()>> {
        ensure_cache().get_store(name, expected_len, expected_hash, out)
    }

    pub fn put_store(name: [u64; 2], hash: u64, data: &[u8]) {
        let p = sex_pdx::program_memory::pressure();
        if p >= sex_pdx::program_memory::PRESSURE_CRITICAL {
            clear();
            return;
        }
        let cache = ensure_cache();
        if p > 0 {
            cache.poll_pressure();
        }
        let _ = cache.put_store(name, hash, data);
    }

    /// Invalidates any cached VFS program image at `path` (or nested under `path/`).
    /// Never triggers lazy initialization.
    pub fn invalidate_path(path: &[u8]) {
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PROGRAM_CACHE)).as_mut() {
                let _ = cache.invalidate_path(path);
            }
        }
    }

    /// Drops all cached program images (e.g. on OTA, remount, or memory pressure).
    /// Never triggers lazy initialization.
    pub fn clear() {
        unsafe {
            if let Some(cache) = (*core::ptr::addr_of_mut!(PROGRAM_CACHE)).as_mut() {
                cache.clear();
            }
        }
    }
}

/// Polls memory pressure on already-initialized page/program caches (never allocates lazily).
pub fn poll_cache_pressure() {
    ahead::poll_pressure();
    image_cache::poll_pressure();
}
/// File data a sequential reader keeps in the block buffer: one long device read (up to
/// the whole 4 MiB buffer, SexDrive's full batch of commands in flight) serves the
/// reader's next requests with no device call. The buffer is SexDrive's DMA target, so
/// nothing is copied to keep it. Every other use of the buffer either overwrites its
/// start (`clobbered`: a read or write of that many bytes, which the reader has already
/// passed) or drops it; a write over the kept sectors drops it too. sexfs checks every
/// block's checksum after it is handed over, so a stale block is never served as good.
pub(crate) mod held {
    use crate::held_window::HeldWindow;
    static mut WINDOW: HeldWindow = HeldWindow::new();
    #[inline]
    fn window() -> &'static mut HeldWindow {
        unsafe { &mut *core::ptr::addr_of_mut!(WINDOW) }
    }
    pub fn keep(offset: u64, bytes: u64) { window().keep(offset, bytes); }
    /// May a long read be kept now? Two sequential readers taking turns would each
    /// replace the other's 4 MiB after one request, so a read that would replace data
    /// not half used yet goes through the page cache, as do the next 64 long reads.
    pub fn may_keep() -> bool { window().may_keep() }
    pub fn drop_all() { window().drop_all(); }
    pub fn clobbered(bytes: u64) { window().clobbered(bytes); }
    pub fn reserve_scratch(buf_len: u64, scratch_bytes: u64) {
        window().reserve_scratch(buf_len, scratch_bytes);
    }
    pub fn written(offset: u64, bytes: u64) { window().written(offset, bytes); }
    /// Where in the buffer `bytes` from device byte `offset` sit, when they are all kept.
    pub fn find(offset: u64, bytes: u64) -> Option<usize> { window().find(offset, bytes) }
    /// A reader took `bytes` at buffer offset `at`.
    pub fn taken(at: usize, bytes: usize) { window().taken(at, bytes); }
}
/// Direct reads (`w::READ_DIRECT`): the drive writes a file's blocks straight into the
/// asking program's own memory. Files lends the program's buffer to SexDrive's IOMMU
/// domain while the program waits for this answer (syscall 90 `OP_LEND_CLIENT`), sends
/// one BLOCK_READ_DEVICE per run of side-by-side blocks (up to the whole 32 MiB, with 32
/// NVMe commands kept in flight throughout), takes the loan back, and hands the program the blocks' checksums to check.
/// No copy in Files, none through the shared region, and one call per 32 MiB.
pub(crate) mod direct {
    use super::{DiskFs, Fs, BLOCK};
    use sexfs::Device;
    use sex_pdx::SLOT_BLOCK_BUFFER;
    use alloc::vec::Vec;
    use sex_pdx::fs as w;
    /// Maximum blocks/runs in a single `DIRECT_MAX` (32 MiB) direct read (8,192 × 16 B = 128 KiB each).
    /// Stored in static BSS rather than the stack to avoid bloating `sexfiles`'s stack frame,
    /// matching the single-threaded ownership of `super::OWN`.
    const MAX_DIRECT_BLOCKS: usize = (w::DIRECT_MAX / BLOCK as u64) as usize;
    static mut DIRECT_MAP: [(u64, u64); MAX_DIRECT_BLOCKS] = [(0, 0); MAX_DIRECT_BLOCKS];
    static mut DIRECT_RUNS: [(u64, u64); MAX_DIRECT_BLOCKS] = [(0, 0); MAX_DIRECT_BLOCKS];
    static mut ASKED: Option<u32> = None;
    /// Read failures since start; after a few, direct reads stop until Files restarts.
    static mut FAILED: u32 = 0;
    static mut DONE: u64 = 0;
    static mut REFUSED: u32 = 0;
    static mut SPENT: [u64; 4] = [0; 4];
    pub fn ask(client: Option<u32>) { unsafe { ASKED = client; } }
    pub fn take() -> Option<u32> { unsafe { (*core::ptr::addr_of_mut!(ASKED)).take() } }
    /// The block count when the bytes went straight to the client; None: answer as READ.
    pub fn read<D: Device>(fs: &mut Fs<'static, D>, id: u64, size: u64, client: u32, offset: u64, length: u64, data: &mut [u8]) -> Option<u32> {
        if unsafe { FAILED } >= 4 || data.len() < 16 { return None; }
        // FAILED counts reads the drive failed; u32::MAX: this machine has no IOMMU.
        let va = u64::from_le_bytes(data[..8].try_into().ok()?);
        let block = BLOCK as u64;
        if va == 0 || va % block != 0 || offset % block != 0 || offset >= size { return None; }
        // Whole blocks only: the file's partial last block goes as an ordinary READ.
        let room = ((data.len() - 16) / 8) as u64;
        let want = (length.min(w::DIRECT_MAX).min(size - offset) / block)
            .min(room)
            .min(MAX_DIRECT_BLOCKS as u64) as usize;
        if want == 0 { return None; }
        let tsc = || unsafe { core::arch::x86_64::_rdtsc() };
        let t0 = tsc();
        assert!(want <= MAX_DIRECT_BLOCKS);
        // SAFETY: `sexfiles` serves requests single-threaded (matching `super::OWN`),
        // `want <= MAX_DIRECT_BLOCKS` is enforced above, and `DIRECT_MAP` is a statically
        // initialized `[(u64, u64); MAX_DIRECT_BLOCKS]` buffer with no other live alias.
        let map = unsafe {
            core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(DIRECT_MAP).cast::<(u64, u64)>(),
                want,
            )
        };
        // The ordinary-read staging buffer is private to this one Files
        // request. Direct DMA leaves it free for SexFS tree read-ahead.
        let scratch = unsafe { &mut *core::ptr::addr_of_mut!(super::OWN) };
        let n = fs.block_map_with_scratch(id, offset / block, map, scratch).ok()?;
        if n == 0 || n > map.len() || fs.device().direct_offset(0).is_none() { return None; }
        let t1 = tsc();
        let device_address = lend(client, va, n as u64 * block)?;
        let t2 = tsc();
        // The file's blocks as runs of side-by-side blocks on the disk.
        // SAFETY: single-threaded request ownership; `DIRECT_RUNS` holds `MAX_DIRECT_BLOCKS`
        // initialized `(u64, u64)` entries and is disjoint from `DIRECT_MAP` and `super::OWN`.
        let runs_buf = unsafe {
            core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(DIRECT_RUNS).cast::<(u64, u64)>(),
                MAX_DIRECT_BLOCKS,
            )
        };
        let runs = runs_into(&map[..n], runs_buf, |b| fs.device().direct_offset(b));
        let mut status = runs.map_or(u64::MAX, |r| read_runs(r, n as u64 * block, device_address));
        if status == u64::MAX {
            // One call per run: a SexDrive without run lists, or a list too long to send.
            let run_max = (sex_pdx::fs::DEVICE_RUN / block) as usize;
            let mut k = 0usize;
            status = 0;
            while k < n && status == 0 {
                let mut end = k + 1;
                while end < n && end - k < run_max && map[end].0 == map[end - 1].0 + 1 { end += 1; }
                let at = fs.device().direct_offset(map[k].0).unwrap_or(u64::MAX);
                status = DiskFs::diskfs_block_call(sex_pdx::BLOCK_READ_DEVICE, at,
                    (end - k) as u64 * block, device_address + k as u64 * block);
                k = end;
            }
        }
        let t3 = tsc();
        give_back(device_address);
        let t4 = tsc();
        unsafe {
            let s = &mut *core::ptr::addr_of_mut!(SPENT);
            for (i, d) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3].into_iter().enumerate() { s[i] = s[i].wrapping_add(d); }
        }
        if status != 0 { note_failure("read", status); return None; }
        data[..8].copy_from_slice(&w::DIRECT_DONE.to_le_bytes());
        data[8..16].copy_from_slice(&(n as u64 * block).to_le_bytes());
        for (j, (_, sum)) in map[..n].iter().enumerate() { data[16 + j * 8..24 + j * 8].copy_from_slice(&sum.to_le_bytes()); }
        unsafe {
            DONE += 1;
            if DONE.is_power_of_two() {
                // Megacycles so far: block map, lend, drive, give back.
                let s = SPENT;
                sex_pdx::serial_record!("[files.direct] reads={} bytes={} client={} map={} lend={} drive={} back={} runs={} listed={}",
                    DONE, n as u64 * block, client, s[0] >> 20, s[1] >> 20, s[2] >> 20, s[3] >> 20, RUNS, LISTED);
            }
        }
        Some(n as u32)
    }
    /// Lends a waiting program's buffer to SexDrive's devices; its device address.
    fn lend(client: u32, va: u64, bytes: u64) -> Option<u64> {
        match sex_pdx::dma_lend::lend_client(SLOT_BLOCK_BUFFER, client, va, bytes) {
            Ok(loan) => Some(loan.device_address),
            // No IOMMU: never possible here. A refusal is about this buffer (not heap
            // pages, a system service's memory): read it through the region.
            Err(sex_pdx::dma_lend::NO_IOMMU) => { unsafe { FAILED = u32::MAX; } None }
            Err(e) => {
                unsafe {
                    REFUSED = REFUSED.saturating_add(1);
                    if REFUSED.is_power_of_two() { sex_pdx::serial_record!("[files.direct.refused] status={:#x} client={} times={}", e, client, REFUSED); }
                }
                None
            }
        }
    }
    fn give_back(device_address: u64) {
        if let Err(e) = sex_pdx::dma_lend::give_back_client(SLOT_BLOCK_BUFFER, device_address) {
            sex_pdx::serial_record!("[files.direct.return.err] status={:#x} device_address={:#x}", e, device_address);
        }
    }
    /// The direct read asked for also takes bytes without block sums (`w::DIRECT_PLAIN`).
    static mut PLAIN: bool = false;
    /// Takes that word out of the request: the region outlives the program that wrote it.
    pub fn note_plain(data: &mut [u8]) {
        let asked = unsafe { (*core::ptr::addr_of!(ASKED)).is_some() };
        let Some(word) = data.get_mut(8..16).filter(|_| asked) else { return };
        unsafe { PLAIN = word == w::DIRECT_PLAIN.to_le_bytes(); }
        word.fill(0);
    }
    /// A direct read from a volume on the second drive: `extents(bytes)` says where at most
    /// that many bytes lie on it. As `read`, but the volume has no block sums to hand over.
    pub fn read_volume(client: u32, offset: u64, length: u64, data: &mut [u8], extents: impl FnOnce(u64) -> Option<Vec<(u64, u64)>>) -> Option<u32> {
        if unsafe { !PLAIN || FAILED == u32::MAX || VOLUME_FAILED >= 4 } { return None; }
        let va = u64::from_le_bytes(data[..8].try_into().ok()?);
        let block = BLOCK as u64;
        let want = length.min(w::DIRECT_MAX) / block * block;
        if va == 0 || va % block != 0 || offset % block != 0 || want == 0 { return None; }
        let mut runs = extents(want)?;
        let bytes = whole_blocks(&mut runs);
        if bytes == 0 { return None; }
        let device_address = lend(client, va, bytes)?;
        let status = send_runs(w::BLOCK_SECOND_READ_RUNS, &runs, bytes, device_address);
        give_back(device_address);
        // The ordinary read tries again and says so if the drive really fails.
        if status != 0 {
            unsafe { VOLUME_FAILED += 1; }
            sex_pdx::serial_record!("[files.direct.volume.fallback] status={:#x} failures={}", status, unsafe { VOLUME_FAILED });
            return None;
        }
        data[..8].copy_from_slice(&w::DIRECT_PLAIN.to_le_bytes());
        data[8..16].copy_from_slice(&bytes.to_le_bytes());
        unsafe {
            VOLUME_READS += 1;
            if VOLUME_READS.is_power_of_two() { sex_pdx::serial_record!("[files.direct.volume] reads={} bytes={} runs={} client={}", VOLUME_READS, bytes, runs.len(), client); }
        }
        Some((bytes / block) as u32)
    }
    static mut VOLUME_READS: u64 = 0;
    /// Failures of the second drive, apart from the first one's.
    static mut VOLUME_FAILED: u32 = 0;
    /// Cuts `runs` to as many whole blocks as they hold in one run list, every run whole
    /// sectors; the bytes left.
    pub fn whole_blocks(runs: &mut Vec<(u64, u64)>) -> u64 {
        let mut good = 0;
        for r in runs.iter().take(w::DEVICE_RUNS_MAX as usize) {
            if r.0 % 512 != 0 { break; }
            good += 1;
            if r.1 % 512 != 0 { break; }
        }
        runs.truncate(good);
        let mut over = runs.iter().map(|r| r.1).sum::<u64>() % BLOCK as u64;
        while over != 0 {
            let Some(last) = runs.last_mut() else { break };
            let cut = over.min(last.1);
            (last.1, over) = (last.1 - cut, over - cut);
            if last.1 == 0 { runs.pop(); }
        }
        runs.iter().map(|r| r.1).sum()
    }
    /// Runs (device byte offset, bytes) seen in direct reads, and reads sent as one list.
    static mut RUNS: u64 = 0;
    static mut LISTED: u64 = 0;
    /// SexDrive answered a run list as an unknown command: one call per run from now on.
    static mut NO_LISTS: bool = false;
    /// Fills `out` with `map`'s blocks as `(device byte offset, bytes)` runs of side-by-side
    /// blocks; returns `None` if a block has no device offset or `out` is too small.
    pub fn runs_into<'a>(
        map: &[(u64, u64)],
        out: &'a mut [(u64, u64)],
        mut device: impl FnMut(u64) -> Option<u64>,
    ) -> Option<&'a [(u64, u64)]> {
        let block = BLOCK as u64;
        let mut len = 0usize;
        for (i, (b, _)) in map.iter().enumerate() {
            if i > 0 && *b == map[i - 1].0 + 1 && len > 0 {
                out[len - 1].1 += block;
                continue;
            }
            if len >= out.len() { return None; }
            out[len] = (device(*b)?, block);
            len += 1;
        }
        unsafe { RUNS += len as u64; }
        Some(&out[..len])
    }
    /// The runs as one SexDrive batch (`BLOCK_READ_DEVICE_RUNS`), the list at the start
    /// of the block buffer. u64::MAX: not sent, read run by run instead.
    fn read_runs(runs: &[(u64, u64)], bytes: u64, device_address: u64) -> u64 {
        if runs.len() < 2 || unsafe { NO_LISTS } || runs.len() as u64 > w::DEVICE_RUNS_MAX { return u64::MAX; }
        let status = send_runs(w::BLOCK_READ_DEVICE_RUNS, runs, bytes, device_address);
        if status == sex_pdx::BLOCK_ERR_BAD_CMD { unsafe { NO_LISTS = true; } return u64::MAX; }
        if status != u64::MAX { unsafe { LISTED += 1; } }
        status
    }
    fn send_runs(op: u64, runs: &[(u64, u64)], bytes: u64, device_address: u64) -> u64 {
        let Ok(buf) = super::Disk::buffer() else { return u64::MAX };
        let list_bytes = (runs.len() as u64).saturating_mul(16);
        let Some(list) = buf.get_mut(..runs.len().saturating_mul(16)) else { return u64::MAX };
        super::held::clobbered(list_bytes);
        for (slot, (at, len)) in list.chunks_exact_mut(16).zip(runs) {
            slot[..8].copy_from_slice(&at.to_le_bytes());
            slot[8..].copy_from_slice(&len.to_le_bytes());
        }
        DiskFs::diskfs_block_call(op, runs.len() as u64, bytes, device_address)
    }
    fn note_failure(what: &str, status: u64) {
        unsafe {
            FAILED = FAILED.saturating_add(1);
            sex_pdx::serial_record!("[files.direct.fallback] step={} status={:#x} failures={}", what, status, FAILED);
        }
    }
}
/// Shortest read (asked for plus read ahead, in blocks) that is kept in the block buffer
/// instead of the page cache.
const HELD_MIN_BLOCKS: usize = 64;
static mut HELD_SERVED: u64 = 0;
pub struct Disk { blocks: u64 }
impl Disk {
    /// The shared block buffer, as long as one command may move.
    fn buffer() -> Result<&'static mut [u8], ()> {
        let va = crate::vfs::diskfs_bridge_buf_peek();
        let len = crate::vfs::diskfs_bridge_buf_len() as usize;
        if va == 0 || va == u64::MAX || len < BLOCK { return Err(()); }
        Ok(unsafe { core::slice::from_raw_parts_mut(va as *mut u8, len) })
    }
    fn offset(block: u64) -> u64 { (fs_base_lba() + block * SECTORS) * 512 }
    /// `out` from the blocks a sequential reader keeps in the buffer, when all are there.
    fn from_held(buf: &[u8], first: u64, out: &mut [u8]) -> bool {
        let Some(at) = held::find(Self::offset(first), out.len() as u64) else { return false };
        let Some(src) = buf.get(at..at + out.len()) else { return false };
        out.copy_from_slice(src);
        held::taken(at, out.len());
        record_read_io(crate::page_cache::ReadOutcome { readahead_hit_bytes: out.len(), ..Default::default() });
        unsafe {
            HELD_SERVED = HELD_SERVED.saturating_add(1);
            if HELD_SERVED.is_power_of_two() {
                sex_pdx::serial_record!("[files.held] served={} bytes={}", HELD_SERVED, out.len());
            }
        }
        true
    }
}
impl Device for Disk {
    fn blocks(&self) -> u64 { self.blocks }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> { self.read_run(block, out) }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> { self.write_run(block, data) }
    fn run_blocks(&self) -> usize { crate::vfs::diskfs_bridge_buf_len() as usize / BLOCK }
    // One command per run: metadata blocks already live in sexfs's own tree cache (`PLACE`),
    // so read_run bypasses the file-data PageCache and avoids allocating it during mount.
    fn read_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        let buf = Self::buffer()?;
        if out.is_empty() || out.len() % BLOCK != 0 || out.len() > buf.len() { return Err(()); }
        if DiskFs::diskfs_block_read(Self::offset(first), out.len() as u64, SLOT_BUF_LEND) != 0 { return Err(()); }
        out.copy_from_slice(&buf[..out.len()]);
        Ok(())
    }
    fn read_data(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.read_data_run(block, out)
    }
    fn read_data_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        let buf = Self::buffer()?;
        if out.is_empty() || out.len() % BLOCK != 0 || out.len() > buf.len() { return Err(()); }
        if Self::from_held(buf, first, out) { return Ok(()); }
        let outcome = ahead::read_blocks(self.blocks, first, out, buf, true, 0, |blk, n, _staging| {
            if DiskFs::diskfs_block_read(Self::offset(blk), (n * BLOCK) as u64, SLOT_BUF_LEND) != 0 {
                Err(())
            } else {
                Ok(())
            }
        })?;
        record_read_io(outcome);
        Ok(())
    }
    /// One command for the whole span, gaps and all, straight from the disk: the page
    /// cache only ever holds clean copies, and file data reaches the disk when written.
    fn read_data_gather(&mut self, first: u64, at: &[u16], out: &mut [u8]) -> Result<(), ()> {
        let buf = Self::buffer()?;
        let span = at.last().map_or(0, |a| *a as usize + 1);
        if at.is_empty() || out.len() != at.len() * BLOCK || span * BLOCK > buf.len() { return Err(()); }
        if DiskFs::diskfs_block_read(Self::offset(first), (span * BLOCK) as u64, SLOT_BUF_LEND) != 0 { return Err(()); }
        for (k, a) in at.iter().enumerate() {
            let from = *a as usize * BLOCK;
            out[k * BLOCK..(k + 1) * BLOCK].copy_from_slice(&buf[from..from + BLOCK]);
        }
        record_read_io(crate::page_cache::ReadOutcome { device_calls: 1, demand_device_bytes: out.len(), ..Default::default() });
        Ok(())
    }
    /// One command for missing demand blocks plus adaptive/hinted read-ahead; trailing
    /// blocks are populated directly into the lazy page cache for subsequent sequential reads.
    fn direct_offset(&self, block: u64) -> Option<u64> { Some(Self::offset(block)) }
    fn holds(&self, first: u64, blocks: usize) -> bool {
        held::find(Self::offset(first), (blocks * BLOCK) as u64).is_some()
    }
    fn read_data_ahead(&mut self, first: u64, out: &mut [u8], ahead_hint: usize) -> Result<(), ()> {
        let buf = Self::buffer()?;
        if out.is_empty() || out.len() % BLOCK != 0 || out.len() > buf.len() { return Err(()); }
        if Self::from_held(buf, first, out) { return Ok(()); }
        let total = (out.len() / BLOCK).saturating_add(ahead_hint).min(buf.len() / BLOCK);
        if total >= HELD_MIN_BLOCKS && held::may_keep() {
            let bytes = (total * BLOCK) as u64;
            if DiskFs::diskfs_block_read(Self::offset(first), bytes, SLOT_BUF_LEND) != 0 { return Err(()); }
            held::keep(Self::offset(first), bytes);
            // Drop-behind: a reader this far into a sequential stream does not come back
            // for the blocks just behind it, so the page cache keeps room for small reads
            // instead of the stream's short first requests (and a reread hits the drive).
            ahead::invalidate_byte_range(Self::offset(first).saturating_sub(bytes), bytes);
            out.copy_from_slice(&buf[..out.len()]);
            held::taken(0, out.len());
            record_read_io(crate::page_cache::ReadOutcome { device_calls: 1, demand_device_bytes: out.len(), ..Default::default() });
            return Ok(());
        }
        let outcome = ahead::read_blocks(
            self.blocks,
            first,
            out,
            buf,
            true,
            ahead_hint,
            |blk, n, _staging| {
                if DiskFs::diskfs_block_read(Self::offset(blk), (n * BLOCK) as u64, SLOT_BUF_LEND) != 0 {
                    Err(())
                } else {
                    Ok(())
                }
            },
        )?;
        record_read_io(outcome);
        Ok(())
    }
    fn write_run(&mut self, first: u64, data: &[u8]) -> Result<(), ()> {
        let buf = Self::buffer()?;
        // The bytes go in at the buffer's start before the command says so.
        held::clobbered(data.len() as u64);
        if data.is_empty() || data.len() % BLOCK != 0 || data.len() > buf.len() { return Err(()); }
        buf[..data.len()].copy_from_slice(data);
        // diskfs_block_write coherently invalidates overlapping cached blocks before writing.
        if DiskFs::diskfs_block_write(Self::offset(first), data.len() as u64, SLOT_BUF_LEND) != 0 { return Err(()); }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        if DiskFs::diskfs_block_sync() == 0 { Ok(()) } else { Err(()) }
    }
}
/// Memory sized to the disk: a free-space bit per block, so any disk fits whole.
/// Falls back to the fixed 16 GiB maps if Files' memory cannot grow that far.
fn place(blocks: u64) {
    use alloc::vec::Vec;
    let words = (blocks as usize).div_ceil(64) + 1;
    fn grab<T: Clone>(n: usize, v: T) -> Option<Vec<T>> {
        let mut x: Vec<T> = Vec::new();
        x.try_reserve_exact(n).ok()?;
        x.resize(n, v);
        Some(x)
    }
    // Kept owned until all four exist, so a failure frees what was already taken.
    let big = (|| Some((grab(CACHE, [0u8; BLOCK])?, grab(CACHE, Slot::EMPTY)?, grab(words, 0u64)?, grab(words, 0u64)?)))()
        .map(|(c, s, u, p)| (c.leak().as_mut_ptr(), s.leak().as_mut_ptr(), u.leak().as_mut_ptr(), p.leak().as_mut_ptr()));
    unsafe {
        HEAP_GROWN = big.is_some();
        PLACE = match big {
            Some((cache, slots, used, pending)) => (cache, slots, CACHE, words, used, pending),
            None => (core::ptr::addr_of_mut!(SMALL_BLOCKS).cast(), core::ptr::addr_of_mut!(SMALL_SLOTS).cast(), SMALL_CACHE,
                SMALL_MAP_WORDS, core::ptr::addr_of_mut!(SMALL_USED).cast(), core::ptr::addr_of_mut!(SMALL_PENDING).cast()),
        };
    }
    let (_, _, cache, words, _, _) = unsafe { PLACE };
    sex_pdx::serial_record!("[files.fs.memory] blocks={} cache_blocks={} map_words={} grown={}", blocks, cache, words, big.is_some() as u8);
}
fn memory() -> Memory<'static> {
    unsafe {
        let (cache, slots, n, words, used, pending) = PLACE;
        // Every slot is reset by mount/format; only one Fs holds these at a time.
        for i in 0..n { *slots.add(i) = Slot::EMPTY; }
        Memory {
            cache: core::slice::from_raw_parts_mut(cache, n),
            slots: core::slice::from_raw_parts_mut(slots, n),
            used: core::slice::from_raw_parts_mut(used, words),
            pending: core::slice::from_raw_parts_mut(pending, words),
            scratch: &mut *core::ptr::addr_of_mut!(SCRATCH),
        }
    }
}
/// Whether the encrypted home is set up and locked (the lock screen's phone sign-in
/// cannot open it yet: its key needs the password).
pub fn home_locked() -> bool {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return false };
    crate::home::control(fs, sex_pdx::home_lock::STATE, 0, &[]) == Ok(sex_pdx::home_lock::STATE_LOCKED)
}
/// The lock screen's password, tried on the encrypted home if it is locked: OK, or
/// why not. None when there is no filesystem or no locked home.
pub fn home_unlock_from_lock_screen(password: &[u8]) -> Option<u8> {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return None };
    if crate::home::control(fs, sex_pdx::home_lock::STATE, 0, &[]) != Ok(sex_pdx::home_lock::STATE_LOCKED) { return None; }
    if writes_pending() { commit_writes(fs); }
    forget_stats(None);
    let r = crate::home::control(fs, sex_pdx::home_lock::UNLOCK, 0, password);
    crate::versions::reset_cache();
    Some(match r { Ok(_) => w::OK, Err(st) => st })
}
fn bring_up() -> State {
    let sectors = DiskFs::diskfs_block_call(sex_pdx::BLOCK_CAPACITY, 0, 0, 0);
    // Another system's disk (Windows on the laptop's SSD): never mounted or formatted
    // as SexOS's; sexdrive serves it for reading only.
    let foreign = DiskFs::diskfs_block_call(sex_pdx::BLOCK_LAYOUT, 0, 0, 0) & 0xFF == sex_pdx::BLOCK_LAYOUT_FOREIGN;
    let state = if foreign {
        sex_pdx::serial_record!("[files.fs.foreign] sectors={} read_only=1", sectors);
        State::Absent
    } else { bring_up_on(sectors) };
    // No SexOS filesystem here (a Windows RAID volume, say): its own volumes, read only.
    if matches!(state, State::Absent) && sectors >= DEVICE_MIN_SECTORS { crate::volumes::attach_device(sectors, sex_pdx::BLOCK_READ); }
    crate::volumes::want_second_drive();
    if matches!(state, State::Ready(_)) { crate::organize::mounted(); } else { crate::organize::unmounted(); }
    crate::updater::disk_readable(matches!(state, State::Ready(_)));
    state
}
/// Smallest disk worth scanning for other systems' volumes: 1 MiB.
const DEVICE_MIN_SECTORS: u64 = 2048;
fn bring_up_on(sectors: u64) -> State {
    ahead::forget();
    crate::versions::reset_cache();
    if sectors < w::MIN_SECTORS {
        unsafe { FS_BASE_LBA = w::BASE_LBA; }
        sex_pdx::serial_record!("[files.fs.absent] sectors={}", sectors);
        return State::Absent;
    }
    let store_end = match crate::program_store::store_end_lba() {
        Ok(end) => end,
        Err(store::CORRUPT) => {
            sex_pdx::serial_record!("[files.fs.store.overflow] end_lba=corrupt max={}", store::EXPANDED_FS_BASE_LBA);
            return State::Absent;
        }
        Err(_) => {
            sex_pdx::serial_record!("[files.fs.store.probe_failed]");
            return State::Absent;
        }
    };
    let Some(base) = store::fs_base_for_store(sectors, store_end) else {
        sex_pdx::serial_record!("[files.fs.store.overflow] end_lba={} max={} sectors={}",
            store_end, store::EXPANDED_FS_BASE_LBA, sectors);
        return State::Absent;
    };
    unsafe { FS_BASE_LBA = base; }
    let blocks = (sectors - base) / SECTORS;
    place(blocks);
    let (base, blocks, mount_res) = match Fs::mount(Disk { blocks }, memory()) {
        Err(Error::Unformatted)
            if base == w::BASE_LBA && sectors >= store::EXPANDED_MIN_SECTORS =>
        {
            let expanded = store::EXPANDED_FS_BASE_LBA;
            let expanded_blocks = (sectors - expanded) / SECTORS;
            unsafe { FS_BASE_LBA = expanded; }
            (expanded, expanded_blocks, Fs::mount(Disk { blocks: expanded_blocks }, memory()))
        }
        res => (base, blocks, res),
    };
    sex_pdx::serial_record!("[files.fs.base] lba={} blocks={} store_end={}", base, blocks, store_end);
    match mount_res {
        Ok(mut fs) => {
            let s = fs.statfs();
            sex_pdx::serial_record!("[files.fs.mounted] total={} free={} generation={} misplaced={} format={}", s.total, s.free, s.generation, fs.misplaced(), fs.version());
            settle_format(&mut fs);
            // Records an older sexfs left where lookups miss them are put back between
            // requests (`heal_idle`), never here: on a big disk that takes a while.
            if bin_needs_seed(&mut fs) {
                unsafe { NEEDS_MEDIA_SEED = true; }
                if seed_bin_from_media(&mut fs) > 0 {
                    unsafe { NEEDS_MEDIA_SEED = false; }
                }
            }
            State::Ready(fs)
        }
        Err(Error::Unformatted) => match Fs::format(Disk { blocks }, memory()) {
            Ok(fs) => {
                sex_pdx::serial_record!("[files.fs.formatted] total={}", fs.statfs().total);
                let mut fs = fs;
                if fs.mkdir(b"/bin", 0).and_then(|_| fs.commit()).is_err() { sex_pdx::serial_record!("[files.fs.bin.failed]"); }
                unsafe { NEEDS_MEDIA_SEED = true; }
                if seed_bin_from_media(&mut fs) > 0 {
                    unsafe { NEEDS_MEDIA_SEED = false; }
                }
                State::Ready(fs)
            }
            Err(e) => { sex_pdx::serial_record!("[files.fs.format.failed] error={:?}", e); State::Absent }
        },
        // Damaged: salvage what can be read into a new tree beside the old one (a
        // power cut during repair leaves the disk as it was), then use that.
        Err(Error::Corrupt) => {
            sex_pdx::serial_record!("[files.fs.repair.start] blocks={}", blocks);
            match sexfs::check::repair(Disk { blocks }, memory(), false) {
                Ok((fs, r)) => {
                    sex_pdx::serial_record!("[files.fs.repaired] generation={} bad_nodes={} misplaced={} from_older={} orphans={} dangling={} stray_blocks={} shared_blocks={} files={} dirs={}",
                        r.generation, r.bad_nodes, r.misplaced, r.from_older, r.orphans, r.dangling_entries, r.stray_blocks, r.shared_blocks, r.files, r.dirs);
                    State::Ready(fs)
                }
                Err(e) => { sex_pdx::serial_record!("[files.fs.mount.failed] error={:?}", e); State::Absent }
            }
        }
        // Written by a newer system: never repaired or formatted here. Nothing on it is
        // reachable from this system, so a trial of it fails (`updater::on_healthy`).
        Err(Error::TooNew) => { sex_pdx::serial_record!("[files.fs.too_new] reads_up_to={} left_untouched=1", sexfs::READS_UP_TO); State::Absent }
        Err(e) => { sex_pdx::serial_record!("[files.fs.mount.failed] error={:?}", e); State::Absent }
    }
}

static mut NEEDS_MEDIA_SEED: bool = false;

/// Asks Files to turn this disk's format 1 filesystem into format 2 at its next start
/// (extents, saved free space, shared blocks). A system older than format 2 cannot mount
/// the disk after that, so the file is made only once both boot slots carry format 2.
const UPGRADE_MARK: &[u8] = b"/system/sexfs.upgrade";

/// Right after mounting: a clean format 1 disk is upgraded automatically in place to
/// format 2 (`FLAG_MAP`) so subsequent mounts load the persisted free-space map in a few
/// batched `read_run` commands instead of walking the entire B+tree. A format 2 disk
/// whose last commit could not vouch for its free-space map (so the mount walked the
/// tree) saves the map it found now, so the next start reads it instead.
fn settle_format(fs: &mut Fs<'static, Disk>) {
    if fs.version() == 1 {
        if fs.misplaced() != 0 {
            sex_pdx::serial_record!("[files.fs.upgrade.deferred] misplaced={}", fs.misplaced());
            return;
        }
        let had_mark = fs.open(UPGRADE_MARK).is_ok();
        let done = fs
            .upgrade()
            .and_then(|_| if had_mark { fs.remove_path(UPGRADE_MARK) } else { Ok(()) })
            .and_then(|_| fs.commit());
        match done {
            Ok(()) => sex_pdx::serial_record!(
                "[files.fs.upgraded] format={} generation={} free={}",
                fs.version(),
                fs.statfs().generation,
                fs.statfs().free
            ),
            Err(e) => {
                let _ = fs.rollback();
                sex_pdx::serial_record!("[files.fs.upgrade.failed] error={:?}", e);
            }
        }
        return;
    }
    if fs.has_changes() {
        match fs.commit() {
            Ok(()) => sex_pdx::serial_record!("[files.fs.map.saved] generation={}", fs.statfs().generation),
            Err(e) => sex_pdx::serial_record!("[files.fs.map.failed] error={:?}", e),
        }
    }
}

fn bin_needs_seed(fs: &mut Fs<'static, Disk>) -> bool {
    match fs.open(b"/bin") {
        Ok(st) if st.kind == Kind::Dir => {
            let mut name = [0u8; sexfs::NAME_MAX];
            fs.read_dir(st.id, 0, &mut name).ok().flatten().is_none()
        }
        Ok(_) => false,
        Err(Error::NotFound) => true,
        Err(_) => false,
    }
}

/// Copies any `/media/<vol>/programs/<name>` binaries missing from `/bin/` onto the mounted
/// SexOS filesystem. No-op if no `/media/` USB programs are present.
fn seed_bin_from_media(fs: &mut Fs<'static, Disk>) -> usize {
    let progs = crate::volumes::usb_programs();
    if progs.is_empty() {
        return 0;
    }
    if writes_pending() {
        commit_writes(fs);
    }
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    match fs.open(b"/bin") {
        Ok(st) if st.kind == Kind::Dir => {}
        Ok(_) => return 0,
        Err(Error::NotFound) => {
            if fs.mkdir(b"/bin", now).and_then(|_| fs.commit()).is_err() {
                let _ = fs.rollback();
                return 0;
            }
        }
        Err(_) => return 0,
    }
    let mut chunk = alloc::vec::Vec::new();
    if chunk.try_reserve_exact(64 * 1024).is_err() {
        return 0;
    }
    chunk.resize(64 * 1024, 0u8);

    let reserve_blocks = (fs.statfs().total / 8).clamp(4096, 16384);
    let mut seeded = 0usize;
    let mut seeded_bytes = 0u64;
    for p in progs {
        let mut path = [0u8; 32];
        let prefix = sex_pdx::program_store::BIN;
        path[..prefix.len()].copy_from_slice(prefix);
        path[prefix.len()..prefix.len() + p.name.len()].copy_from_slice(p.name.as_bytes());
        let full_path = &path[..prefix.len() + p.name.len()];
        if fs.open(full_path).is_ok() {
            continue;
        }
        let need_blocks = p.size.div_ceil(BLOCK as u64) + 16;
        if fs.statfs().free <= reserve_blocks + need_blocks {
            continue;
        }
        let Ok(id) = fs.create(full_path, now) else {
            let _ = fs.rollback();
            continue;
        };
        let wrote = crate::volumes::stream_usb_program(p.mount_idx, p.name.as_bytes(), &mut chunk, |off, bytes| {
            let mut put = 0usize;
            while put < bytes.len() {
                match fs.write(id, off + put as u64, &bytes[put..], now) {
                    Ok(0) | Err(_) => return Err(()),
                    Ok(n) => put += n,
                }
            }
            Ok(())
        });
        match wrote {
            Ok(bytes) if fs.commit().is_ok() => {
                image_cache::invalidate_path(full_path);
                seeded += 1;
                seeded_bytes += bytes;
            }
            _ => {
                let _ = fs.rollback();
            }
        }
    }
    if seeded > 0 {
        forget_stats(None);
        sex_pdx::serial_record!("[files.fs.seed] programs={} bytes={}", seeded, seeded_bytes);
    }
    seeded
}

/// Called after USB media mounts so an initially empty `/bin/` gets seeded once USB arrives.
pub fn maybe_seed_on_usb_mount() {
    if !unsafe { NEEDS_MEDIA_SEED } {
        return;
    }
    if let State::Ready(fs) = unsafe { &mut *core::ptr::addr_of_mut!(STATE) } {
        if seed_bin_from_media(fs) > 0 {
            unsafe { NEEDS_MEDIA_SEED = false; }
        }
    }
}
pub fn status(e: Error) -> u8 {
    match e {
        Error::Io | Error::Poisoned => w::IO, Error::Corrupt => w::CORRUPT, Error::NoSpace => w::NO_SPACE, Error::NotFound => w::NOT_FOUND,
        Error::Exists => w::EXISTS, Error::NotDir => w::NOT_DIR, Error::IsDir => w::IS_DIR, Error::NotEmpty => w::NOT_EMPTY,
        Error::Name | Error::TooBig => w::NAME, Error::Unformatted | Error::TooNew => w::UNAVAILABLE, Error::Stale => w::STALE,
    }
}
/// A client's reply slot may hold another service's answer, so ours waits its turn.
/// Each client has one request in flight, so one entry per caller is all it takes.
static mut REPLIES: crate::reply_queue::Replies = crate::reply_queue::Replies::new();
/// Queues a reply, behind any other owed to the same caller.
pub fn reply_later(caller: u32, word: u64) {
    if !unsafe { (*core::ptr::addr_of_mut!(REPLIES)).push(caller, word) } {
        sex_pdx::serial_record!("[files.fs.reply.lost] caller={}", caller);
    }
}
/// `caller`'s run ended: the row's next run must not be handed what this one was owed.
/// Called before Files acknowledges the exit, which is before the row can run again.
pub fn forget_replies(caller: u32) {
    let gone = unsafe { (*core::ptr::addr_of_mut!(REPLIES)).forget(caller) };
    if gone != 0 { sex_pdx::serial_record!("[files.fs.reply.forgotten] target={} replies={}", caller, gone); }
}
pub fn replies_pending() -> bool { (unsafe { !(*core::ptr::addr_of!(REPLIES)).is_empty() }) || crate::recording_runtime::pending() }
/// Said when the server has polled for half a minute with no request arriving, and then
/// every minute: what it still owes, so a wait that never ends names its cause.
pub fn spin_note(heard: bool) {
    static mut SINCE: u64 = 0;
    static mut SAID: u64 = 0;
    let now = sex_pdx::get_ticks();
    unsafe {
        if heard || SINCE == 0 { SINCE = now; return; }
        if now.saturating_sub(SINCE) < 30_000 || now.saturating_sub(SAID) < 60_000 { return; }
        let (owed, first, second) = (*core::ptr::addr_of!(REPLIES)).owed();
        if owed == 0 && UNCOMMITTED == 0 { return; }
        SAID = now;
        sex_pdx::serial_record!("[files.spin] for_ms={} replies_owed={} first_to={} second_to={} writes={} deferred_empty={}",
            now - SINCE, owed, first, second, UNCOMMITTED, crate::pdx::defer_empty());
    }
}
pub fn poll_replies() {
    unsafe { &mut *core::ptr::addr_of_mut!(REPLIES) }.poll(|to, word| {
        if sex_pdx::desktop_recording::ENABLED && to == sex_pdx::desktop_recording::TARGET {
            sex_pdx::serial_record!("[record.reply.unscoped.drop] target={}", to);
            return true;
        }
        sex_pdx::pdx_reply(to, word) == 0
    });
    crate::recording_runtime::poll();
}
/// Each program row's current run and the folder it may use. A run Shell never bound,
/// such as the boot image's own program, has no files at all.
const PROGRAM_ROWS: usize = sex_pdx::app_catalog::count(sex_pdx::app_catalog::App::Program);
const ROOT_MAX: usize = 64;
#[derive(Clone, Copy)]
struct Binding { task: u32, root: [u8; ROOT_MAX], len: usize, system: bool, args: [u8; w::ARGS_MAX], args_len: usize, picked: [u8; PICKED_MAX], picked_len: usize }
/// Paths the person chose for a run in the picker, space separated, as `@/path` tokens.
const PICKED_MAX: usize = 1024;
/// Constructor only, never admission: the provider installs this after an exact
/// task/epoch check and actual typed bind-ACK delivery. No generic loader state.
fn recording_binding(task:u32)->Option<Binding>{
    if task==0 { return None; }
    const _:()=assert!(sex_pdx::desktop_recording::ROOT.len()<=ROOT_MAX);
    let mut root=[0;ROOT_MAX];let length=sex_pdx::desktop_recording::ROOT.len();
    root[..length].copy_from_slice(sex_pdx::desktop_recording::ROOT);
    Some(Binding{task,root,len:length,system:false,args:[0;w::ARGS_MAX],args_len:0,picked:[0;PICKED_MAX],picked_len:0})
}

pub(super) fn prepare_recording_root()->sex_pdx::desktop_recording::BindStatus {
    use sex_pdx::desktop_recording::{BindStatus as Status,ROOT};
    let state=unsafe{&mut *core::ptr::addr_of_mut!(STATE)};
    if matches!(state,State::Untried){*state=bring_up();}
    let State::Ready(fs)=state else{return Status::Unavailable;};
    if writes_pending(){commit_writes(fs);}
    if fs.has_changes(){return Status::Io;}
    match fs.open(ROOT){
        Ok(stat)=>if stat.kind==Kind::Dir{Status::Ok}else{Status::Denied},
        Err(Error::NotFound)=>{
            if fs.mkdir(ROOT,0).and_then(|_|fs.commit()).is_ok(){forget_stats(None);Status::Ok}
            else{let _=fs.rollback();Status::Io}
        },
        Err(_)=>Status::Io,
    }
}
pub(super) fn install_recording_binding(task:Option<u32>){
    let Some(index)=program_index(sex_pdx::desktop_recording::TARGET)else{return;};
    let binding=task.and_then(recording_binding);
    handles::forget(w::PROGRAM_INDEX_BASE+index);
    if let Some(cache)=client_cache(w::PROGRAM_INDEX_BASE+index){w::stat_cache::forget(cache,None);}
    stat_cache_clear_bit(w::PROGRAM_INDEX_BASE+index);
    unsafe{
        (*core::ptr::addr_of_mut!(BINDINGS))[index]=binding;
        (*core::ptr::addr_of_mut!(PICKS))[index]=None;
        READ_IO[w::PROGRAM_INDEX_BASE+index]=w::ReadIoStats::ZERO;
    }
}
/// One question to the person per program row: (ticket, mode, suggestion, answer).
#[derive(Clone, Copy)]
/// `shown_to`: the picker run that listed the question first (its row + 1, `SPINDLE_PICKER`
/// for Spindle, 0 for none yet). Only that run sees it afterwards, so two Loom windows
/// never both open a Save As box for one question.
struct Pick { ticket: u32, mode: u8, hint: [u8; w::PICK_HINT_MAX], hint_len: usize, answer: Answer, shown_to: u16 }
const SPINDLE_PICKER: u16 = u16::MAX;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Answer { Waiting, Cancelled, Chosen }
static mut PICKS: [Option<Pick>; PROGRAM_ROWS] = [None; PROGRAM_ROWS];
static mut PICK_TICKET: u32 = 0;
static mut BINDINGS: [Option<Binding>; PROGRAM_ROWS] = [None; PROGRAM_ROWS];
#[path = "binding_journal.rs"]
mod binding_journal;
static mut BINDING_PAGES: [binding_journal::Page; PROGRAM_ROWS] =
    [const { binding_journal::Page::new() }; PROGRAM_ROWS];

fn binding_page(index: usize) -> *mut binding_journal::Page {
    unsafe { core::ptr::addr_of_mut!(BINDING_PAGES).cast::<binding_journal::Page>().add(index) }
}

fn remember_binding(index: usize, b: &Binding) {
    let page = unsafe { &mut *binding_page(index) };
    let target = program_target(index);
    if sex_pdx::desktop_recording::ENABLED && target == sex_pdx::desktop_recording::TARGET { return; }
    page.write(binding_journal::Record { target, task: b.task, system: b.system,
        root: &b.root[..b.len], args: &b.args[..b.args_len], picked: &b.picked[..b.picked_len] });
}

fn restored_binding(r: binding_journal::Record<'_>) -> Option<Binding> {
    if !r.root.starts_with(sex_pdx::program_store::DATA)
        || r.root.len() > ROOT_MAX || r.args.len() > w::ARGS_MAX || r.picked.len() > PICKED_MAX {
        return None;
    }
    let mut b = Binding { task: r.task, system: r.system, root: [0; ROOT_MAX], len: r.root.len(),
        args: [0; w::ARGS_MAX], args_len: r.args.len(), picked: [0; PICKED_MAX], picked_len: r.picked.len() };
    b.root[..b.len].copy_from_slice(r.root);
    b.args[..b.args_len].copy_from_slice(r.args);
    b.picked[..b.picked_len].copy_from_slice(r.picked);
    // Losing Files also locks home and forgets its media mounts. A later mount at
    // the same path may be another volume, including another person's home.
    for prefix in [b"/home".as_slice(), b"/media".as_slice()] {
        remove_grants(&mut b.args, &mut b.args_len, prefix);
        remove_grants(&mut b.picked, &mut b.picked_len, prefix);
    }
    Some(b)
}

// Only the Files main loop touches this mask. A fresh bind or a quarantine
// supersedes any restart record still waiting for lifecycle attestation.
static mut PENDING_BINDINGS: u64 = 0;

/// Register in catalog order, after the existing restricted and recorder KEEP pages.
/// An older image with no binding records leaves its already-running clients unbound.
pub fn recover_bindings() {
    for i in 0..PROGRAM_ROWS {
        if sex_pdx::crash_log::keep(binding_page(i) as u64, 1) {
            unsafe { PENDING_BINDINGS |= 1 << i; }
        }
    }
    poll_binding_recovery();
}

fn recover_binding(page: &mut binding_journal::Page, target: u32,
    live: impl FnOnce(u32, u32) -> Result<bool, u64>) -> Result<Option<Binding>, u64> {
    if let Some(r) = page.read(target) {
        match live(target, r.task) {
            Ok(true) => if let Some(b) = restored_binding(r) { return Ok(Some(b)); },
            Err(sex_pdx::app_lifecycle::RETRY) => return Err(sex_pdx::app_lifecycle::RETRY),
            _ => {}
        }
    }
    page.clear();
    Ok(None)
}

/// Recheck pending rows without holding up unrelated IPC. True requests another turn.
pub fn poll_binding_recovery() -> bool {
    let mut pending = unsafe { PENDING_BINDINGS };
    while pending != 0 {
        let i = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let target = program_target(i);
        let page = unsafe { &mut *binding_page(i) };
        if crate::restricted_runtime::denied(target)
            || (sex_pdx::desktop_recording::ENABLED && target == sex_pdx::desktop_recording::TARGET) {
            page.clear();
        } else {
            let Ok(binding) = recover_binding(page, target, program_status) else { continue; };
            if let Some(b) = binding {
                unsafe { (*core::ptr::addr_of_mut!(BINDINGS))[i] = Some(b); }
                sex_pdx::serial_record!("[files.program.recovered] target={} task={}", target, b.task);
            }
        }
        unsafe { PENDING_BINDINGS &= !(1 << i); }
    }
    unsafe { PENDING_BINDINGS != 0 }
}
/// The last program file read, by its base name, waiting for Shell to say where it runs.
static mut LOADED: ([u8; 32], usize) = ([0; 32], 0);
/// The program last read came from the system: the disk program store or `/bin/NAME`,
/// never a file elsewhere that merely has the same base name.
static mut LOADED_SYSTEM: bool = false;
/// Pending Sexport title ID prepared by SilkShell (`OP_LAUNCH_PREP`) for the
/// next bound `/data/sexport` run.
static mut PENDING_SEXPORT_TITLE: ([u8; 24], usize) = ([0; 24], 0);
/// Sets the pending Sexport title ID for the next `/data/sexport` launch.
pub fn set_pending_sexport_title(id: &[u8]) -> bool {
    let Ok(s) = core::str::from_utf8(id) else { return false };
    if id.is_empty() || id.len() > 24 || !sex_pdx::sexport_titles::valid_game_id(s) {
        return false;
    }
    let pending = unsafe { &mut *core::ptr::addr_of_mut!(PENDING_SEXPORT_TITLE) };
    pending.0.fill(0);
    pending.0[..id.len()].copy_from_slice(id);
    pending.1 = id.len();
    true
}
/// Lists subdirectory names inside Files' own directory `dir` without creating
/// anything. Returns `0` cleanly when `dir` is absent (Rule 1 safe).
pub fn list_own_dirs(dir: &[u8], out: &mut [[u8; 64]], lens: &mut [usize]) -> usize {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return 0 };
    let Ok(st) = fs.open(dir) else { return 0 };
    if st.kind != Kind::Dir { return 0; }
    let (mut cursor, mut count, mut name) = (0u64, 0usize, [0u8; sexfs::NAME_MAX]);
    while count < out.len() && count < lens.len() {
        let Ok(Some((len, kind, _, after))) = fs.read_dir(st.id, cursor, &mut name) else { break };
        cursor = after;
        if kind == Kind::Dir && len > 0 && len <= 64 {
            out[count][..len].copy_from_slice(&name[..len]);
            lens[count] = len;
            count += 1;
        }
    }
    count
}
/// The arguments typed with the program last read.
static mut LOADED_ARGS: ([u8; w::ARGS_MAX], usize) = ([0; w::ARGS_MAX], 0);
/// The target of program row `k`.
fn program_target(k: usize) -> u32 {
    sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == sex_pdx::app_catalog::App::Program).nth(k).map_or(0, |i| i.target)
}
fn program_index(target: u32) -> Option<usize> {
    sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == sex_pdx::app_catalog::App::Program).position(|i| i.target == target)
}
/// The program just read is the system terminal Shell opened for the person: its run
/// holds `+launch` (console relay authority), as Spindle's `spindle` command gives it.
pub fn grant_terminal_launch() {
    let args = unsafe { &mut *core::ptr::addr_of_mut!(LOADED_ARGS) };
    let token = sex_pdx::console_relay::GRANT_TOKEN;
    args.0[..token.len()].copy_from_slice(token);
    args.1 = token.len();
}
pub fn loaded(path: &[u8]) {
    let system = path.strip_prefix(sex_pdx::program_store::BIN).is_some_and(|n| !n.is_empty() && !n.contains(&b'/'));
    loaded_from(path, system);
}
/// The disk program store's own load: always a system program.
pub fn loaded_from_store(name: &[u8]) { loaded_from(name, true); }
fn loaded_from(path: &[u8], system: bool) {
    unsafe { *core::ptr::addr_of_mut!(LOADED_SYSTEM) = system; }
    let name = path.rsplit(|b| *b == b'/').next().unwrap_or(path);
    let loaded = unsafe { &mut *core::ptr::addr_of_mut!(LOADED) };
    let n = name.len().min(loaded.0.len());
    loaded.0[..n].copy_from_slice(&name[..n]);
    loaded.1 = n;
}
/// Shell's word that the file just read runs as `target`'s `task`. Its folder is made
/// here, so the program finds it waiting.
pub fn bind(target: u32, task: u32) {
    if crate::restricted_runtime::denied(target){return;}
    if sex_pdx::desktop_recording::ENABLED&&target==sex_pdx::desktop_recording::TARGET{return;}
    let Some(index) = program_index(target) else { return };
    handles::forget(w::PROGRAM_INDEX_BASE + index);
    unsafe { READ_IO[w::PROGRAM_INDEX_BASE + index] = w::ReadIoStats::ZERO; }
    unsafe { (*core::ptr::addr_of_mut!(LOCKS)).drop_client((w::PROGRAM_INDEX_BASE + index) as u8); }
    let loaded = unsafe { &mut *core::ptr::addr_of_mut!(LOADED) };
    let bindings = unsafe { &mut *core::ptr::addr_of_mut!(BINDINGS) };
    unsafe { PENDING_BINDINGS &= !(1 << index); (*binding_page(index)).clear(); }
    if loaded.1 == 0 { bindings[index] = None; return; }
    let data = sex_pdx::program_store::DATA;
    let mut root = [0u8; ROOT_MAX];
    root[..data.len()].copy_from_slice(data);
    root[data.len()..data.len() + loaded.1].copy_from_slice(&loaded.0[..loaded.1]);
    let len = data.len() + loaded.1;
    loaded.1 = 0;
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    if let State::Ready(fs) = state {
        // The rollback below must only undo this mkdir: commit waiting writes first,
        // and make no folder if they cannot be committed.
        if writes_pending() { commit_writes(fs); }
        for end in [data.len() - 1, len] {
            if fs.has_changes() { break; }
            if fs.open(&root[..end]).is_err() && fs.mkdir(&root[..end], 0).and_then(|_| fs.commit()).is_err() { let _ = fs.rollback(); }
        }
    }
    let args = unsafe { &mut *core::ptr::addr_of_mut!(LOADED_ARGS) };
    if let Some(cache) = client_cache(w::PROGRAM_INDEX_BASE + index) { w::stat_cache::forget(cache, None); }
    stat_cache_clear_bit(w::PROGRAM_INDEX_BASE + index);
    unsafe { (*core::ptr::addr_of_mut!(OFFERS))[index] = None; }
    let system = unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(LOADED_SYSTEM)) };
    bindings[index] = Some(Binding { task, root, len, system, args: args.0, args_len: core::mem::take(&mut args.1), picked: [0; PICKED_MAX], picked_len: 0 });
    // Loom started by Shell (the launcher, the bar, a program's Save or Open) is the
    // person's file manager and Save/Open dialog: it looks after everything, as Spindle's
    // `files` gives it. Started with a folder, it keeps just that folder.
    if system && &root[..len] == b"/data/loom" {
        if let Some(b) = bindings[index].as_mut().filter(|b| b.args_len == 0) {
            b.args[..2].copy_from_slice(b"@/");
            b.args_len = 2;
            sex_pdx::serial_record!("[files.loom.whole] row={}", index);
        }
    }
    if system && &root[..len] == b"/data/tailor" {
        if let Some(b) = bindings[index].as_mut() {
            let _ = grant_picked(b, b"/");
        }
    }
    if system && &root[..len] == b"/data/sexport" {
        if let Some(b) = bindings[index].as_mut() {
            let _ = grant_picked(b, b"/games");
            let _ = grant_picked(b, b"/store/games");
            let pending = unsafe { &mut *core::ptr::addr_of_mut!(PENDING_SEXPORT_TITLE) };
            if pending.1 > 0 && b.args_len == 0 {
                let prefix = b"run ";
                let total = prefix.len() + pending.1;
                if total <= b.args.len() {
                    b.args[..prefix.len()].copy_from_slice(prefix);
                    b.args[prefix.len()..total].copy_from_slice(&pending.0[..pending.1]);
                    b.args_len = total;
                }
                pending.1 = 0;
            }
        }
    }
    let launcher = unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(LOADED_LAUNCHER)) };
    // A pipe run's working folder: its starter held it (SET_CWD checked), and it is the
    // run's own from now on, as a path the person picked for it would be.
    // A pipe run that shares its starter's folder (`console_relay::SHARE_FOLDER`): the
    // starter's `/` is its `/`, and it holds the paths the starter holds. It is nobody's
    // system program there: what Files grants a program by its name (Tether, Settings)
    // stays with the run that has the name.
    let shared = launcher.and_then(crate::console_relay::shares_folder_of).filter(|k| *k != index).and_then(|k| bindings[k].map(|b| (k, b)));
    if let (Some((k, starter)), Some(b)) = (shared, bindings[index].as_mut()) {
        (b.root, b.len, b.system) = (starter.root, starter.len, false);
        let held = starter.args[..starter.args_len].split(|c| *c == b' ').chain(starter.picked[..starter.picked_len].split(|c| *c == b' '));
        for token in held.filter(|t| t.len() > 1 && t[0] == b'@') {
            if !grant_picked(b, &token[1..]) { sex_pdx::serial_record!("[files.pipe.share.denied] row={} why=full", index); break; }
        }
        sex_pdx::serial_record!("[files.pipe.shared] row={} starter_row={} root={}", index, k, core::str::from_utf8(&starter.root[..starter.len]).unwrap_or("?"));
    }
    if let (Some(id), Some(b)) = (launcher, bindings[index].as_mut()) {
        let inside = shared.is_some() && crate::console_relay::cwd_in_shared(id, &b.root[..b.len]);
        if let Some(cwd) = crate::console_relay::cwd_grant(id).filter(|_| !inside) {
            if !grant_picked(b, &cwd[1..]) { sex_pdx::serial_record!("[files.pipe.cwd.denied] row={} why=full", index); }
        }
    }
    if let Some(b) = &bindings[index] { remember_binding(index, b); }
    crate::console_relay::bound(launcher, index, target, task);
    unsafe { (*core::ptr::addr_of_mut!(PICKS))[index] = None; }
    sex_pdx::serial_record!("[files.program.bound] target={} task={} root={}", target, task, core::str::from_utf8(&root[..len]).unwrap_or("?"));
}
fn remove_grants(buf: &mut [u8], len: &mut usize, prefix: &[u8]) -> usize {
    fn under(token: &[u8], prefix: &[u8]) -> bool {
        token.strip_prefix(b"@").is_some_and(|p|
            p.starts_with(prefix) && (p.len() == prefix.len() || p[prefix.len()] == b'/'))
    }
    if !buf[..*len].split(|b| *b == b' ').any(|t| under(t, prefix)) { return 0; }
    let mut out = [0u8; PICKED_MAX];
    let (mut n, mut gone) = (0usize, 0usize);
    for token in buf[..*len].split(|b| *b == b' ').filter(|t| !t.is_empty()) {
        if under(token, prefix) { gone += 1; continue; }
        if n > 0 { out[n] = b' '; n += 1; }
        out[n..n + token.len()].copy_from_slice(token);
        n += token.len();
    }
    buf[..n].copy_from_slice(&out[..n]);
    *len = n;
    gone
}
/// A volume under `/media` went away (ejected or pulled out): every run loses the grants
/// it held to `prefix` or anything inside it, so a stick that later mounts under the same
/// name is not reachable through them. Returns how many grants were taken back.
pub fn revoke_under(prefix: &[u8]) -> usize {
    let bindings = unsafe { &mut *core::ptr::addr_of_mut!(BINDINGS) };
    let mut total = 0;
    for (index, binding) in bindings.iter_mut().enumerate() {
        let Some(b) = binding else { continue; };
        let gone = remove_grants(&mut b.args, &mut b.args_len, prefix)
            + remove_grants(&mut b.picked, &mut b.picked_len, prefix);
        if gone != 0 { remember_binding(index, b); }
        total += gone;
    }
    // What any run was told about paths on that volume is stale now, and what it held
    // open there is closed.
    forget_stats(None);
    let closed = handles::revoke_under(prefix);
    if closed != 0 { sex_pdx::serial_record!("[files.handles.revoked] prefix={} handles={}", core::str::from_utf8(prefix).unwrap_or("?"), closed); }
    sex_pdx::serial_record!("[files.media.revoked] prefix={} grants={}", core::str::from_utf8(prefix).unwrap_or("?"), total);
    total
}
/// A program's path inside its folder. `..` never climbs out: it is refused.
fn confine(binding: &Binding, path: &[u8], out: &mut [u8; w::PATH_BYTES]) -> Option<usize> {
    // `@/path` names a file or folder the person gave this run when starting it: that
    // file, or anything inside that folder (`@/` is the whole filesystem), and nothing else.
    // A program's own folder under /data, spelled whole, is its own too: it may hand a
    // file there to a program it starts (Loom's thumbnail helpers write into its cache
    // that way). Other roots (the recorder's /recordings) stay reachable only by name.
    // `/data/` is `program_store::DATA`, spelled out for the host test that lifts this.
    if path.first() == Some(&b'@') {
        let root = &binding.root[..binding.len];
        let own = root.starts_with(b"/data/") && path[1..].starts_with(root) && path.get(1 + root.len()).is_some_and(|b| *b == b'/');
        // System-installed Tether enforces its own 6-digit PIN mutual auth, capability tier
        // (Observe/Dev/FullControl), and F12 kill switch, and needs full `@/` access to
        // deploy `/bin/*` binaries and configs unattended when launched from Spotlight.
        let tether_sys = binding.system && root == b"/data/tether";
        // The system's Settings (`/data/tatami`) grafts and prunes Language packs: it may
        // change anything under `/Machine/LanguagePacks` (`LANGUAGE_PACKS`). Every other
        // program only reads there (`language_pack_read`).
        // `/Machine` itself too, so it can make that folder on a disk that has none yet.
        let packs = binding.system && root == b"/data/tatami" && (&path[1..] == b"/Machine" || path[1..].starts_with(b"/Machine/LanguagePacks")
            && path.get(1 + b"/Machine/LanguagePacks".len()).is_none_or(|b| *b == b'/'));
        // System-installed Settings (tatami) manages `/system/app-permissions.cfg`
        // for live per-app Spotlight network overrides.
        let settings_perms = binding.system
            && root == b"/data/tatami"
            && (path == b"@/system/app-permissions.cfg"
                || w::saving::is_saving_of(path, b"@/system/app-permissions.cfg"));
        let granted = own || tether_sys || packs || settings_perms || binding.args[..binding.args_len].split(|b| *b == b' ').chain(binding.picked[..binding.picked_len].split(|b| *b == b' ')).filter(|t| t.len() > 1 && t[0] == b'@').any(|token| {
            token == path || path.starts_with(token) && (token.ends_with(b"/") || path[token.len()] == b'/')
                // A run given one file may replace it whole (`w::saving`): the bytes go
                // beside it under its saving name first.
                || w::saving::is_saving_of(path, token)
        });
        let abs = &path[1..];
        if !granted || abs.first() != Some(&b'/') || abs.split(|b| *b == b'/').any(|p| p == b".." || p == b"." || p == b".versions") || abs.len() > out.len() { return None; }
        out[..abs.len()].copy_from_slice(abs);
        return Some(abs.len());
    }
    let mut n = binding.len;
    out[..n].copy_from_slice(&binding.root[..n]);
    for part in path.split(|b| *b == b'/').filter(|p| !p.is_empty() && *p != b".") {
        // `.versions` is Files' revision history (`versions`): reached only through its calls.
        if part == b".." || part == b".versions" || part.contains(&0) { return None; }
        if n + 1 + part.len() > out.len() { return None; }
        out[n] = b'/';
        out[n + 1..n + 1 + part.len()].copy_from_slice(part);
        n += 1 + part.len();
    }
    Some(n)
}
/// Where grafted Language packs live (`sex_langpacks::DIR`); `confine` spells it out.
const LANGUAGE_PACKS: &[u8] = b"/Machine/LanguagePacks";
const _: () = assert!(same(LANGUAGE_PACKS, sex_langpacks::DIR.as_bytes()));
const fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() { return false; }
    let mut i = 0;
    while i < a.len() { if a[i] != b[i] { return false; } i += 1; }
    true
}
/// A read of the grafted Language packs, which every program may make: `@/Machine/LanguagePacks`
/// or anything under it, by STAT, LIST or READ, never through `.` or `..`.
fn language_pack_read(path: &[u8], kind: u8) -> bool {
    if !matches!(kind, w::STAT | w::LIST | w::READ | w::READ_DIRECT) { return false; }
    let Some(abs) = path.strip_prefix(b"@") else { return false };
    let Some(rest) = abs.strip_prefix(LANGUAGE_PACKS) else { return false };
    (rest.is_empty() || rest[0] == b'/') && abs.len() < w::PATH_BYTES && !abs.split(|b| *b == b'/').any(|p| p == b".." || p == b".")
}
/// A pipe run's working folder (`console_relay::SET_CWD`): a folder `binding` holds, as
/// its absolute path. Refused when it is not a folder that exists, or when it holds a
/// space or a NUL: grants are kept as space-separated words, so `x @/ y` would otherwise
/// hand the child the whole filesystem.
fn held_folder(binding: &Binding, path: &[u8], out: &mut [u8; w::PATH_BYTES]) -> Option<usize> {
    let n = confine(binding, path, out)?;
    if out[..n].iter().any(|b| *b == b' ' || *b == 0) { return None; }
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return None };
    match fs.open(&out[..n]) { Ok(st) if st.kind == Kind::Dir => Some(n), _ => None }
}
/// The picker portal: questions from programs, answers from the run showing the picker.
fn picker(program: Option<usize>, r: w::Request, path: &[u8], data: &mut [u8]) -> (u8, u32) {
    let picks = unsafe { &mut *core::ptr::addr_of_mut!(PICKS) };
    let bindings = unsafe { &mut *core::ptr::addr_of_mut!(BINDINGS) };
    match r.kind {
        w::PICK => {
            let Some(k) = program else { return (w::DENIED, 0) };
            let mode = data[0];
            if mode > w::PICK_FOLDER { return (w::INVALID, 0); }
            let n = (r.length as usize).min(w::PICK_HINT_MAX);
            let mut hint = [0u8; w::PICK_HINT_MAX];
            // Only a name: a suggestion can't point anywhere.
            for (i, b) in data[1..1 + n].iter().enumerate() { hint[i] = if *b == b'/' || *b < 0x20 { b'_' } else { *b }; }
            let ticket = unsafe { PICK_TICKET = PICK_TICKET % 0xFF_FFFE + 1; PICK_TICKET };
            picks[k] = Some(Pick { ticket, mode, hint, hint_len: n, answer: Answer::Waiting, shown_to: 0 });
            sex_pdx::serial_record!("[files.pick.asked] row={} mode={} ticket={}", k, mode, ticket);
            (w::OK, ticket)
        }
        w::PICKED => {
            let Some(k) = program else { return (w::DENIED, 0) };
            let Some(pick) = picks[k].filter(|p| p.ticket as u64 == r.offset) else { return (w::NOT_FOUND, 0) };
            match pick.answer {
                Answer::Waiting => (w::PENDING, 0),
                Answer::Cancelled => { picks[k] = None; (w::DENIED, 0) }
                Answer::Chosen => {
                    picks[k] = None;
                    // The newest grant is the last token.
                    let Some(b) = bindings[k].as_ref() else { return (w::DENIED, 0) };
                    let token = b.picked[..b.picked_len].rsplit(|c| *c == b' ').next().unwrap_or(b"");
                    data[..token.len()].copy_from_slice(token);
                    (w::OK, token.len() as u32)
                }
            }
        }
        // Only the person's own picker: Spindle, or a run they gave the whole filesystem.
        w::PICKS | w::ANSWER => {
            let whole = match program {
                None => true,
                Some(k) => bindings[k].is_some_and(|b| b.args[..b.args_len].split(|c| *c == b' ').any(|t| t == b"@/")),
            };
            if !whole { return (w::DENIED, 0); }
            if r.kind == w::PICKS {
                let me = program.map_or(SPINDLE_PICKER, |k| k as u16 + 1);
                let mut used = 0;
                for (row, pick) in picks.iter_mut().enumerate() {
                    let Some(p) = pick.as_mut().filter(|p| p.answer == Answer::Waiting) else { continue };
                    // A picker that has gone (its row unbound) gives the question back.
                    let holder_gone = p.shown_to != 0 && p.shown_to != SPINDLE_PICKER && bindings[p.shown_to as usize - 1].is_none();
                    if p.shown_to != 0 && p.shown_to != me && !holder_gone { continue; }
                    if p.shown_to != me { sex_pdx::serial_record!("[files.pick.shown] row={} ticket={} to={}", row, p.ticket, me); }
                    p.shown_to = me;
                    let p = *p;
                    let Some(b) = bindings[row].as_ref() else { continue };
                    let data_dir = sex_pdx::program_store::DATA;
                    let name = &b.root[data_dir.len().min(b.len)..b.len];
                    if used + 8 + name.len() + p.hint_len > 4000 { break; }
                    data[used] = row as u8; data[used + 1] = p.mode;
                    data[used + 2..used + 6].copy_from_slice(&p.ticket.to_le_bytes());
                    data[used + 6] = name.len() as u8;
                    data[used + 7..used + 7 + name.len()].copy_from_slice(name);
                    used += 7 + name.len();
                    data[used] = p.hint_len as u8;
                    data[used + 1..used + 1 + p.hint_len].copy_from_slice(&p.hint[..p.hint_len]);
                    used += 1 + p.hint_len;
                }
                return (w::OK, used as u32);
            }
            let row = r.offset as usize;
            let Some(pick) = picks.get_mut(row).and_then(|p| p.as_mut()).filter(|p| p.ticket as u64 == r.length && p.answer == Answer::Waiting) else { return (w::NOT_FOUND, 0) };
            if path.is_empty() { pick.answer = Answer::Cancelled; sex_pdx::serial_record!("[files.pick.cancelled] row={}", row); return (w::OK, 0); }
            // The chosen path: absolute, non-root, plain, and one the answering run itself holds.
            let abs = if path.first() == Some(&b'@') { &path[1..] } else { path };
            if abs.len() <= 1 || abs.first() != Some(&b'/') || abs.split(|c| *c == b'/').any(|p| p == b".." || p == b".") || abs.contains(&b' ') || abs.contains(&0) || abs.contains(&b'@') { return (w::NAME, 0); }
            // Enforce mode (OpenFile = existing file, PickFolder = existing dir, SaveFile = non-dir).
            if let State::Ready(fs) = unsafe { &mut *core::ptr::addr_of_mut!(STATE) } {
                match (pick.mode, fs.open(abs)) {
                    (w::PICK_OPEN, Ok(st)) if st.kind == Kind::Dir => return (w::IS_DIR, 0),
                    (w::PICK_OPEN, Err(_)) => return (w::NOT_FOUND, 0),
                    (w::PICK_FOLDER, Ok(st)) if st.kind != Kind::Dir => return (w::NOT_DIR, 0),
                    (w::PICK_FOLDER, Err(_)) => return (w::NOT_FOUND, 0),
                    (w::PICK_SAVE, Ok(st)) if st.kind == Kind::Dir => return (w::IS_DIR, 0),
                    _ => {}
                }
            }
            if let Some(k) = program {
                let b = bindings[k].unwrap();
                let mut out = [0u8; w::PATH_BYTES];
                let mut token = [0u8; w::PATH_BYTES + 1];
                token[0] = b'@'; token[1..1 + abs.len()].copy_from_slice(abs);
                if confine(&b, &token[..1 + abs.len()], &mut out).is_none() { return (w::DENIED, 0); }
            }
            let Some(target) = bindings[row].as_mut() else { return (w::NOT_FOUND, 0) };
            if !grant_picked(target, abs) { return (w::NO_SPACE, 0); }
            remember_binding(row, target);
            pick.answer = Answer::Chosen;
            sex_pdx::serial_record!("[files.pick.granted] row={} path={}", row, core::str::from_utf8(abs).unwrap_or("?"));
            (w::OK, 0)
        }
        _ => (w::INVALID, 0),
    }
}
/// Adds `@abs` to the paths the person gave this run after it started.
fn grant_picked(target: &mut Binding, abs: &[u8]) -> bool {
    let sep = (target.picked_len > 0) as usize;
    if target.picked_len + sep + 1 + abs.len() > PICKED_MAX { return false; }
    if sep == 1 { target.picked[target.picked_len] = b' '; }
    let at = target.picked_len + sep;
    target.picked[at] = b'@';
    target.picked[at + 1..at + 1 + abs.len()].copy_from_slice(abs);
    target.picked_len = at + 1 + abs.len();
    true
}
/// What each program row offered for a drag (`fs::OFFER`): ticket and absolute path.
static mut OFFERS: [Option<(u32, [u8; sex_pdx::dnd::MAX_BYTES], usize)>; PROGRAM_ROWS] = [None; PROGRAM_ROWS];
fn offer(k: usize, binding: &Binding, path: &[u8], data: &mut [u8]) -> (u8, u32) {
    let mut out = [0u8; w::PATH_BYTES];
    let Some(n) = confine(binding, path, &mut out) else { return (w::DENIED, 0) };
    let abs = &out[..n];
    if n > sex_pdx::dnd::MAX_BYTES || abs.first() != Some(&b'/') || abs.iter().any(|c| *c == b' ' || *c < 0x20) { return (w::NAME, 0); }
    let ticket = unsafe { PICK_TICKET = PICK_TICKET % 0xFF_FFFE + 1; PICK_TICKET };
    let mut kept = [0u8; sex_pdx::dnd::MAX_BYTES];
    kept[..n].copy_from_slice(abs);
    unsafe { (*core::ptr::addr_of_mut!(OFFERS))[k] = Some((ticket, kept, n)); }
    data[..2].copy_from_slice(&(n as u16).to_le_bytes());
    data[2..2 + n].copy_from_slice(abs);
    sex_pdx::serial_record!("[files.dnd.offered] row={} ticket={} path={}", k, ticket, core::str::from_utf8(abs).unwrap_or("?"));
    (w::OK, ticket)
}
/// Shell's `dnd::OP_GIVE`: the person dropped `source`'s offered path on `target`'s
/// window, so `target` may use it from now on, as if picked for it.
pub fn give(ticket: u64, rows: u64, hash: u64) {
    let (source, target) = ((rows >> 32) as u32, rows as u32);
    let refuse = |why: &str| sex_pdx::serial_record!("[files.dnd.refused] from={} to={} why={}", source, target, why);
    let (Some(s), Some(t)) = (program_index(source), program_index(target)) else { return refuse("rows") };
    let offers = unsafe { &mut *core::ptr::addr_of_mut!(OFFERS) };
    let Some((_, path, n)) = offers[s].filter(|o| o.0 as u64 == ticket) else { return refuse("ticket") };
    if sex_pdx::dnd::hash(&path[..n]) != hash { return refuse("path"); }
    offers[s] = None;
    let bindings = unsafe { &mut *core::ptr::addr_of_mut!(BINDINGS) };
    if bindings[s].is_none() { return refuse("source"); }
    let Some(b) = bindings[t].as_mut() else { return refuse("target") };
    if !grant_picked(b, &path[..n]) { return refuse("full"); }
    remember_binding(t, b);
    sex_pdx::serial_record!("[files.dnd.given] from={} to={} path={}", source, target, core::str::from_utf8(&path[..n]).unwrap_or("?"));
}

static mut PORTAL_GRANT_ASM: sex_pdx::file_chooser::MultiPathAssembler =
    sex_pdx::file_chooser::MultiPathAssembler::EMPTY;

/// Buffers a `OP_FILE_CHOOSER_DATA` chunk forwarded by Shell (`caller == 3`).
pub fn portal_data_chunk(args: [u64; 3]) {
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(PORTAL_GRANT_ASM)).push(args);
    }
}

/// Registers a Shell-minted `@/canonical/path` Collar portal grant on `target_pd`'s
/// Files binding so subsequent `fs` reads/writes succeed ONLY for that chosen path.
pub fn grant_portal_path(target_pd: u32, meta: u64, seq: u64) -> u64 {
    use sex_pdx::file_chooser::{ChooserMode, MAX_REPLY_GRANTS};
    let mode_u8 = (meta & 0xFF) as u8;
    let grant_idx = ((meta >> 8) & 0xFF) as usize;
    let seq_u32 = seq as u32;
    let Some(mode) = ChooserMode::from_u8(mode_u8) else {
        return w::INVALID as u64;
    };
    if grant_idx >= MAX_REPLY_GRANTS || seq_u32 == 0 {
        return w::INVALID as u64;
    }
    let asm = unsafe { &*core::ptr::addr_of!(PORTAL_GRANT_ASM) };
    let Some(token) = asm.slot_bytes(seq_u32, grant_idx) else {
        return w::NOT_FOUND as u64;
    };
    let Some(abs) = token.strip_prefix(b"@") else {
        return w::NAME as u64;
    };
    if abs.len() <= 1
        || abs.first() != Some(&b'/')
        || abs.split(|c| *c == b'/').any(|p| p.is_empty() || p == b".." || p == b".")
        || abs.contains(&b' ')
        || abs.contains(&0)
        || abs.contains(&b'@')
    {
        return w::NAME as u64;
    }
    if let State::Ready(fs) = unsafe { &mut *core::ptr::addr_of_mut!(STATE) } {
        match (mode, fs.open(abs)) {
            (ChooserMode::OpenFile | ChooserMode::OpenMultiple, Ok(st)) if st.kind == Kind::Dir => {
                return w::IS_DIR as u64;
            }
            (ChooserMode::OpenFile | ChooserMode::OpenMultiple, Err(_)) => {
                return w::NOT_FOUND as u64;
            }
            (ChooserMode::PickFolder, Ok(st)) if st.kind != Kind::Dir => {
                return w::NOT_DIR as u64;
            }
            (ChooserMode::PickFolder, Err(_)) => return w::NOT_FOUND as u64,
            (ChooserMode::SaveFile, Ok(st)) if st.kind == Kind::Dir => return w::IS_DIR as u64,
            _ => {}
        }
    }
    let Some(row) = program_index(target_pd) else {
        return w::NOT_FOUND as u64;
    };
    let bindings = unsafe { &mut *core::ptr::addr_of_mut!(BINDINGS) };
    let Some(target) = bindings[row].as_mut() else {
        return w::NOT_FOUND as u64;
    };
    if !grant_picked(target, abs) {
        return w::NO_SPACE as u64;
    }
    remember_binding(row, target);
    sex_pdx::serial_record!(
        "[files.portal.granted] row={} target={} mode={:?} path={}",
        row,
        target_pd,
        mode,
        core::str::from_utf8(abs).unwrap_or("?")
    );
    w::OK as u64
}
/// The row is running, and running the very run Shell bound: the kernel names its task.
/// The run holds `+packages`: Spindle put it in the run's arguments for `run +pkg`, and
/// only Spindle prepares runs, so a program cannot give it to itself.
fn holds_launch(binding: &Binding) -> bool {
    binding.args[..binding.args_len].split(|b| *b == b' ').any(|t| t == sex_pdx::console_relay::GRANT_TOKEN)
}
#[allow(non_snake_case)]
fn PROGRAM_INDEX_BASE_PLUS(k: usize) -> u64 { w::provider_slot(w::PROGRAM_INDEX_BASE + k) }
/// The run is Settings': bound to `/data/tatami`, the folder Files gave the run of
/// `/bin/tatami` (which no package may install, see `packages::RESERVED`). The same
/// identity `program_is` gives settings and lock-password writes.
fn is_settings(binding: &Binding) -> bool {
    binding.system && binding.root[..binding.len].strip_prefix(sex_pdx::program_store::DATA) == Some(b"tatami")
}
/// The run is the system-installed Tether's: bound to `/data/tether` (see `program_is`).
fn is_system_tether(binding: &Binding) -> bool {
    binding.system && binding.root[..binding.len].strip_prefix(sex_pdx::program_store::DATA) == Some(b"tether")
}
/// The run is the system's sexshop: bound to `/data/sexshop`, the folder Files gave the
/// run of `/bin/sexshop` (which no package may install, see `packages::RESERVED`). It may
/// graft and remove as a `+pkg` run may, and add a repository: its window asks the person
/// to trust the publisher's key first, and only the person drives its window.
fn is_system_store(binding: &Binding) -> bool {
    binding.system && binding.root[..binding.len].strip_prefix(sex_pdx::program_store::DATA) == Some(b"sexshop")
}
fn holds_packages(binding: &Binding) -> bool {
    binding.args[..binding.args_len].split(|b| *b == b' ').any(|t| t == sex_pdx::package::GRANT_TOKEN)
}
/// The program file a program may PREPARE for a run of its own: `/bin/NAME`, or a path
/// its grant covers given as `@/path`; None if the arguments carry a grant it lacks.
fn program_prepare(binding: &Binding, path: &[u8], args: &[u8], out: &mut [u8; w::PATH_BYTES]) -> Option<usize> {
    let mut scratch = [0u8; w::PATH_BYTES];
    // Relay authority may be delegated only by a run that already holds it.
    if args.split(|b| *b == b' ').any(|t| t == sex_pdx::console_relay::GRANT_TOKEN) && !holds_launch(binding) { return None; }
    if !sex_pdx::launch::args_allowed(args, holds_packages(binding), |t| confine(binding, t, &mut scratch).is_some()) { return None; }
    if path.first() == Some(&b'@') { return confine(binding, path, out); }
    // `./path`: a program file in the starter's own folder (a build's own output: a build
    // script, a test, the program just built).
    if let Some(own) = path.strip_prefix(b"./") { return confine(binding, own, out); }
    let name = path.strip_prefix(sex_pdx::program_store::BIN)?;
    sex_pdx::launch::bin_path(name, out)
}
/// A package request from a program holding `+packages`: the argument Files acts on, or
/// None (refused, logged). Trusting a publisher and the person's answers to grants stay
/// Spindle's; no downgrades; package files only from the program's own folder.
fn program_package(binding: &Binding, r: w::Request, arg: &[u8], out: &mut [u8; w::PATH_BYTES]) -> Option<usize> {
    use sex_pdx::package as p;
    let program = core::str::from_utf8(&binding.root[sex_pdx::program_store::DATA.len()..binding.len]).unwrap_or("?");
    let refuse = |why: &str| { sex_pdx::serial_record!("[files.pkg.denied] program={} op={} why={}", program, r.offset, why); None };
    // Settings' Privacy page: the person reviews and changes grants there. Only these
    // three, and the argument is a program name, never a path.
    if is_settings(binding) && matches!(r.offset, p::GRANTS | p::LIST | p::CONSENT) {
        if arg.len() > out.len() { return refuse("length"); }
        out[..arg.len()].copy_from_slice(arg);
        sex_pdx::serial_record!("[files.pkg.settings] op={} arg={}", r.offset, core::str::from_utf8(arg).unwrap_or("?"));
        return Some(arg.len());
    }
    let store = is_system_store(binding);
    if !holds_packages(binding) && !store { return refuse("no_grant"); }
    match r.offset {
        p::INSTALL if r.length & p::ALLOW_DOWNGRADE != 0 => refuse("downgrade"),
        p::INSTALL | p::CHECK => match confine(binding, arg, out) { Some(n) => Some(n), None => refuse("path") },
        p::REMOVE | p::LIST | p::CATALOG | p::SEARCH | p::LOCATE | p::SOURCE | p::REPO_REMOVE | p::REPOS | p::DETAILS => {
            if arg.len() > out.len() { return refuse("length"); }
            out[..arg.len()].copy_from_slice(arg);
            Some(arg.len())
        }
        // The person answered sexshop's "Trust the publisher?" question. The argument is
        // `NAME URL KEY`, never a path.
        p::REPO_ADD if store => {
            if arg.len() > out.len() { return refuse("length"); }
            out[..arg.len()].copy_from_slice(arg);
            sex_pdx::serial_record!("[files.pkg.store] op={} program={}", r.offset, program);
            Some(arg.len())
        }
        // Whom to trust, what to allow and going back a version are the person's answers.
        p::TRUST | p::CONSENT | p::REPO_ADD | p::ROLLBACK => refuse("spindle_only"),
        _ => refuse("unknown"),
    }
}
/// Whether `target` still runs `task` (for `console_relay`).
pub fn live_run(target: u32, task: u32) -> bool { program_live(target, task) }
fn program_live(target: u32, task: u32) -> bool {
    program_status(target, task) == Ok(true)
}
fn program_status(target: u32, task: u32) -> Result<bool, u64> {
    use sex_pdx::app_lifecycle as life;
    let Some(row) = sex_pdx::app_catalog::by_target(target) else { return Ok(false) };
    match life::info(sex_pdx::program_rows::holder_slot(sex_pdx::program_pool::Holder::Files, row)) {
        Err(life::LIVE) => {}
        Ok(_) => return Ok(false),
        Err(status) => return Err(status),
    }
    // Reuse can change the task between these syscalls. Check the identity last.
    let catalog = life::catalog(sex_pdx::program_rows::holder_slot(sex_pdx::program_pool::Holder::Files, row))?;
    Ok(catalog.is_subject(target, row.surface, 3) && catalog.task_id == task)
}
/// The answer for one request. Never touches another client's region.
pub fn handle(caller: u32, caller_task: u32, a: u64, offset: u64, length: u64) -> u64 {
    let Some(mut r) = w::Request::decode(a, offset, length) else { return w::reply((a & 0xFF_FFFF) as u32, w::INVALID, 0) };
    // A direct read is a READ in every check; only the sexfs READ below may answer it
    // directly (`direct`), every other place answers it as a READ.
    // By path or by handle (`w::AT`): a handle's READ reaches the same sexfs READ.
    let direct_read = r.kind & !w::AT == w::READ_DIRECT;
    direct::ask(direct_read.then_some(caller));
    if direct_read { r.kind = w::READ | (r.kind & w::AT); }
    // Services with a region answer only their one narrow request.
    if let Some(k) = w::SERVICE_CLIENTS.iter().position(|pd| *pd == caller) {
        return crate::gpu_firmware::handle(w::SERVICE_INDEX_BASE + k, r);
    }
    let program = program_index(caller);
    if program.is_some() && (w::ORGANIZE_STATE..=w::ORGANIZE_LOG).contains(&r.kind) {
        return w::reply(r.seq, w::DENIED, 0);
    }
    let index = match (sex_pdx::app_catalog::SPINDLE_TARGETS.iter().position(|t| *t == caller), program) {
        (Some(index), _) => {
            if !crate::spindle_history::live(caller) { return w::reply(r.seq, w::DENIED, 0); }
            // The desktop's terminal is up and talking: a system on trial passes.
            crate::updater::on_healthy();
            // The console's desk: lines a terminal handed it to run (`console_relay::CONSOLE_ASK`).
            if r.kind == sex_pdx::console_relay::KIND {
                return crate::console_relay::console_desk(r, w::provider_slot(index));
            }
            index
        }
        (None, Some(k)) => {
            let bound = unsafe { (*core::ptr::addr_of!(BINDINGS))[k] };
            // A program may eject (UNMOUNT) a volume its grant covers whole, checked with
            // its other paths below; mounting stays Spindle's. Tatami Settings may also
            // invoke the safe partition installer (`w::INSTALL`) and signed self-updater
            // (`w::UPDATE`, with paths confined to `/data/tatami`).
            // The system-installed Tether may apply a signed update (Full Control on its
            // side): Files still checks the release signature, the version and the image.
            if r.kind == w::MOUNT
                || (r.kind == w::UPDATE && !bound.is_some_and(|b| is_system_tether(&b) || is_settings(&b)))
                || (r.kind == w::INSTALL && !bound.is_some_and(|b| is_settings(&b)))
            {
                return w::reply(r.seq, w::DENIED, 0);
            }
            if !bound.is_some_and(|b| bound_sender(caller, caller_task, b.task, r.kind == w::PREPARE)) {
                // A run just started can ask for its arguments before Shell's bind gets here:
                // it waits for the bind rather than starting with none.
                let bound_task = bound.map_or(0, |b| b.task);
                let starting = r.kind == w::ARGS && binding_due(caller, caller_task, bound_task);
                static mut DENIALS_LOGGED: u32 = 0;
                if unsafe { DENIALS_LOGGED < 64 } {
                    unsafe { DENIALS_LOGGED += 1; }
                    sex_pdx::serial_record!("[files.program.denied] target={} task={} bound={} kind={} starting={}", caller, caller_task, bound_task, r.kind, starting as u8);
                }
                return w::reply(r.seq, if starting { w::STARTING } else { w::DENIED }, 0);
            }
            // A terminal the person started with Spindle's `spindle` command may start programs
            // attached to it (`console_relay`). Any program may PREPARE a run of its own
            // (`sex_pdx::launch`); `program_prepare` lets it pass on only what it holds.
            if r.kind == sex_pdx::console_relay::KIND {
                let Some(b) = bound else { return w::reply(r.seq, w::DENIED, 0) };
                return crate::console_relay::handle(k, holds_launch(&b), is_system_tether(&b), r, PROGRAM_INDEX_BASE_PLUS(k), |path, out| held_folder(&b, path, out));
            }
            // Packages only for a run the person started with `run +pkg` (see `program_package`).
            if r.kind == sex_pdx::package::KIND && !bound.is_some_and(|b| holds_packages(&b) || is_settings(&b) || is_system_store(&b)) {
                sex_pdx::serial_record!("[files.pkg.denied] target={} op={} why=no_grant", caller, r.offset);
                return w::reply(r.seq, w::DENIED, 0);
            }
            w::PROGRAM_INDEX_BASE + k
        }
        _ => return w::reply(r.seq, w::DENIED, 0),
    };
    if r.kind == w::PING { return w::reply(r.seq, w::OK, 0); }
    let before = unsafe { (DEVICE_READ_CALLS, DEVICE_READ_BYTES) };
    let answer = handle_request(index, program, caller, r);
    if r.kind & !w::AT == w::READ {
        unsafe {
            let own = &mut *core::ptr::addr_of_mut!(READ_IO).cast::<w::ReadIoStats>().add(index);
            own.requests = own.requests.saturating_add(1);
            own.device_calls = own.device_calls.saturating_add(DEVICE_READ_CALLS.saturating_sub(before.0));
            own.device_bytes = own.device_bytes.saturating_add(DEVICE_READ_BYTES.saturating_sub(before.1));
        }
    }
    answer
}
/// Mesh's view of every bound run (`w::RUNS`): its device reads and the grants it
/// holds. Paths only for Spindle or a run the person gave the whole filesystem.
fn runs_view(program: Option<usize>, out: &mut [u8]) -> usize {
    let bindings = unsafe { &*core::ptr::addr_of!(BINDINGS) };
    let paths = program.map_or(true, |k| bindings[k].as_ref().is_some_and(|b| b.args[..b.args_len].split(|c| *c == b' ').any(|t| t == b"@/")));
    let rows = sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == sex_pdx::app_catalog::App::Program);
    let mut used = 0;
    for (k, row) in rows.enumerate() {
        let Some(b) = bindings.get(k).and_then(|b| b.as_ref()) else { continue };
        let mut text = [0u8; w::ARGS_MAX + PICKED_MAX + 2];
        let (mut n, mut grants) = (0usize, 0u8);
        let tokens = b.args[..b.args_len].split(|c| *c == b' ').chain(b.picked[..b.picked_len].split(|c| *c == b' '));
        for t in tokens.filter(|t| w::runs::is_grant(t)) {
            grants = grants.saturating_add(1);
            if !paths || n + 1 + t.len() > text.len() { continue; }
            if n > 0 { text[n] = b' '; n += 1; }
            text[n..n + t.len()].copy_from_slice(t);
            n += t.len();
        }
        let io = unsafe { (*core::ptr::addr_of!(READ_IO)).get(w::PROGRAM_INDEX_BASE + k).copied().unwrap_or(w::ReadIoStats::ZERO) };
        let run = w::runs::Run { target: row.target, task: b.task, read_calls: io.device_calls, read_bytes: io.device_bytes, grants, text: &text[..n] };
        match w::runs::put(&mut out[used..], &run) { Some(m) => used += m, None => break }
    }
    used
}
fn handle_request(index: usize, program: Option<usize>, caller: u32, r: w::Request) -> u64 {
    let mut r = r;
    let Ok(view) = sex_pdx::memory_region_view(w::provider_slot(index), 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE) else { return w::reply(r.seq, w::IO, 0) };
    let region = unsafe { core::slice::from_raw_parts_mut(view.virtual_address as *mut u8, w::REGION_BYTES) };
    if r.kind == w::READ_IO_STATS {
        if r.path_len != 0 || r.offset != 0 || r.length != 0 { return w::reply(r.seq, w::INVALID, 0); }
        unsafe { READ_IO[index] }.encode(&mut region[w::PATH_BYTES..w::data_end(index)]).unwrap();
        return w::reply(r.seq, w::OK, w::ReadIoStats::BYTES as u32);
    }
    if r.kind == w::RUNS {
        if r.path_len != 0 || r.offset != 0 || r.length != 0 { return w::reply(r.seq, w::INVALID, 0); }
        let n = runs_view(program, &mut region[w::PATH_BYTES..w::data_end(index)]);
        return w::reply(r.seq, w::OK, n as u32);
    }
    // A client found now may have been absent when Files last looked: keep it, so its
    // cache is cleared with the others.
    if let Some(slot) = unsafe { (*core::ptr::addr_of_mut!(REGIONS)).get_mut(index) } {
        if *slot != view.virtual_address {
            *slot = view.virtual_address;
            stat_cache_mark(index);
        }
    }
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) {
        *state = bring_up();
        // A restarted Files may have lost writes its clients' caches still describe.
        if matches!(state, State::Ready(_)) { forget_stats(None); }
    }
    // Tatami's Updates, Storage and About pages: read only, the system's `tatami` alone,
    // and the desktop's terminal (Spindle, which may already `update`) for `update status`
    // (Updates and About only).
    if r.kind == sex_pdx::facts::KIND {
        let terminal = program.is_none() && sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller)
            && matches!(r.offset, sex_pdx::facts::UPDATES | sex_pdx::facts::ABOUT);
        if !terminal && (program.is_none() || !program_is(caller, sex_pdx::facts::PROGRAM)) { return w::reply(r.seq, w::DENIED, 0); }
        let fs = match state { State::Ready(fs) => Some(fs), _ => None };
        let (st, n) = crate::facts::answer(fs, r.offset, &mut region[w::PATH_BYTES..w::data_end(index)]);
        return w::reply(r.seq, st, n);
    }
    if r.kind == w::INSTALL {
        // Works without a filesystem: a live system on another OS's disk has none.
        let path_len = (r.path_len as usize).min(w::PATH_BYTES);
        let mut path = [0u8; w::PATH_BYTES];
        path[..path_len].copy_from_slice(&region[..path_len]);
        let flags = r.length;
        let go = (flags & w::INSTALL_GO != 0) && (flags & w::INSTALL_LIST == 0);
        if go && writes_pending() { if let State::Ready(fs) = state { commit_writes(fs); } }
        let fs = match state { State::Ready(fs) => Some(fs), _ => None };
        let result = crate::installer::run(fs, &path[..path_len], r.offset, flags, &mut region[w::PATH_BYTES..w::data_end(index)]);
        // Once the installer has written raw, the driver stops this system's writes and the
        // layout under the mounted filesystem may have changed: drop it until restart.
        if go && DiskFs::diskfs_block_call(sex_pdx::BLOCK_LAYOUT, 0, 0, 0) & 0xFF == sex_pdx::BLOCK_LAYOUT_LOCKED { *state = State::Absent; crate::organize::unmounted(); }
        return match result { Ok(n) => w::reply(r.seq, w::OK, n), Err(e) => w::reply(r.seq, status(e), 0) };
    }
    if r.kind == w::UPDATE {
        let path_len = (r.path_len as usize).min(w::PATH_BYTES);
        let mut path = [0u8; w::PATH_BYTES];
        path[..path_len].copy_from_slice(&region[..path_len]);
        let binding = program.and_then(|k| unsafe { (*core::ptr::addr_of!(BINDINGS))[k] });
        let mut confined = [0u8; w::PATH_BYTES];
        let mut confined_len = 0usize;
        let run_paths: &[u8] = if let Some(b) = binding.filter(|b| is_settings(b)) {
            let raw = &path[..path_len];
            if raw == crate::updater::ROLLBACK
                || raw.starts_with(b"rollback\0")
                || raw.starts_with(crate::updater::ONCE)
                || raw.starts_with(crate::updater::ESP_FIRMWARE)
                || raw == b"confirm"
                || raw.starts_with(crate::updater::CONFIRM)
                || raw == b"decline"
                || raw.starts_with(crate::updater::DECLINE)
            {
                return w::reply(r.seq, w::DENIED, 0);
            }
            for (idx, part) in raw.split(|c| *c == 0).enumerate() {
                if idx > 0 {
                    if confined_len >= confined.len() { return w::reply(r.seq, w::DENIED, 0); }
                    confined[confined_len] = 0;
                    confined_len += 1;
                }
                if part.is_empty() { continue; }
                let mut abs = [0u8; w::PATH_BYTES];
                let Some(n) = confine(&b, part, &mut abs) else {
                    return w::reply(r.seq, w::DENIED, 0);
                };
                if confined_len + n > confined.len() { return w::reply(r.seq, w::DENIED, 0); }
                confined[confined_len..confined_len + n].copy_from_slice(&abs[..n]);
                confined_len += n;
            }
            &confined[..confined_len]
        } else {
            &path[..path_len]
        };
        let is_rollback = run_paths == crate::updater::ROLLBACK || run_paths.starts_with(b"rollback\0");
        let is_once = run_paths.starts_with(crate::updater::ONCE);
        let fs = match state {
            State::Ready(fs) => {
                if writes_pending() { commit_writes(fs); }
                Some(fs)
            }
            _ if is_rollback || is_once => None,
            _ => return w::reply(r.seq, w::UNAVAILABLE, 0),
        };
        let result = crate::updater::run(fs, run_paths, &mut region[w::PATH_BYTES..w::data_end(index)]);
        return match result { Ok((st, n)) => w::reply(r.seq, st, n), Err(e) => w::reply(r.seq, status(e), 0) };
    }
    if r.kind == sex_pdx::package::KIND {
        let State::Ready(fs) = state else { return w::reply(r.seq, w::UNAVAILABLE, 0) };
        let path_len = (r.path_len as usize).min(w::PATH_BYTES);
        let mut path = [0u8; w::PATH_BYTES];
        path[..path_len].copy_from_slice(&region[..path_len]);
        forget_stats(None);
        // Others' writes are saved first, so undoing a refused package undoes only it.
        if writes_pending() { commit_writes(fs); }
        // A program's request acts inside its own folder: Files is told which.
        let mut own = [0u8; w::PATH_BYTES];
        let binding = program.and_then(|k| unsafe { (*core::ptr::addr_of!(BINDINGS))[k] });
        let arg = match &binding {
            None => &path[..path_len],
            Some(b) => match program_package(b, r, &path[..path_len], &mut own) { Some(n) => &own[..n], None => return w::reply(r.seq, w::DENIED, 0) },
        };
        let folder = binding.as_ref().map(|b| &b.root[..b.len]);
        let (st, n) = crate::packages::handle(fs, r.offset, arg, r.length, &mut region[w::PATH_BYTES..w::data_end(index)], folder);
        return w::reply(r.seq, st, n);
    }
    let fs = match state { State::Ready(fs) => Some(fs), _ => None };
    if r.kind & w::AT != 0 || matches!(r.kind, w::OPEN | w::CLOSE) {
        // A program's handles are its run's (`handle` let only a bound run this far).
        let binding = program.and_then(|k| unsafe { (*core::ptr::addr_of!(BINDINGS))[k].as_ref() });
        if program.is_some() && binding.is_none() { return w::reply(r.seq, w::DENIED, 0); }
        return handles::request(index, binding, r, region, fs);
    }
    let mut path = [0u8; w::PATH_BYTES];
    let mut path_len = r.path_len as usize;
    path[..path_len].copy_from_slice(&region[..path_len]);
    if r.kind == w::OFFER {
        let Some(k) = program else { return w::reply(r.seq, w::DENIED, 0) };
        let binding = unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.unwrap();
        let (status, value) = offer(k, &binding, &path[..path_len], &mut region[w::PATH_BYTES..w::data_end(index)]);
        return w::reply(r.seq, status, value);
    }
    if matches!(r.kind, w::PICK | w::PICKED | w::PICKS | w::ANSWER) {
        let (status, value) = picker(program, r, &path[..path_len], &mut region[w::PATH_BYTES..w::data_end(index)]);
        return w::reply(r.seq, status, value);
    }
    if (sex_pdx::disks::DISKS..=sex_pdx::disks::DISK_ANSWER).contains(&r.kind) {
        // Raw removable disks (`fs_disks`): the run, and whether it may answer questions.
        let bindings = unsafe { &*core::ptr::addr_of!(BINDINGS) };
        let run = program.and_then(|k| bindings[k].map(|b| (k, program_target(k), b.task)));
        let whole = program.is_none_or(|k| bindings[k].is_some_and(|b| b.args[..b.args_len].split(|c| *c == b' ').any(|t| t == b"@/")));
        let name = |k: usize| bindings.get(k).copied().flatten().map_or(alloc::vec::Vec::new(), |b| b.root[sex_pdx::program_store::DATA.len().min(b.len)..b.len].to_vec());
        let (status, value) = crate::fs_disks::handle(fs, run, whole, &name, r, &mut region[w::PATH_BYTES..w::data_end(index)]);
        return w::reply(r.seq, status, value);
    }
    if matches!(r.kind, sex_pdx::home_lock::SETUP | sex_pdx::home_lock::UNLOCK | sex_pdx::home_lock::LOCK | sex_pdx::home_lock::STATE | sex_pdx::home_lock::CHANGE) {
        // Only Spindle, Shell or a run holding the whole filesystem.
        if let Some(k) = program {
            let b = unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.unwrap();
            if !b.args[..b.args_len].split(|c| *c == b' ').any(|t| t == b"@/") {
                sex_pdx::serial_record!("[files.program.denied] target={} task={} bound={} kind={} why=home_needs_whole args={}", caller, b.task, b.task, r.kind, core::str::from_utf8(&b.args[..b.args_len]).unwrap_or("?"));
                return w::reply(r.seq, w::DENIED, 0);
            }
        }
        let Some(fs) = fs else { return w::reply(r.seq, w::UNAVAILABLE, 0) };
        if writes_pending() { commit_writes(fs); }
        let n = (r.length as usize).min(512);
        let mut secret = [0u8; 512];
        secret[..n].copy_from_slice(&region[w::PATH_BYTES..w::PATH_BYTES + n]);
        // The password doesn't stay in the client's region either.
        region[w::PATH_BYTES..w::PATH_BYTES + n].fill(0);
        forget_stats(None);
        let result = crate::home::control(fs, r.kind, r.offset, &secret[..n]);
        crate::versions::reset_cache();
        secret.fill(0);
        return match result { Ok(v) => w::reply(r.seq, w::OK, v), Err(st) => w::reply(r.seq, st, 0) };
    }
    if let (Some(k), true) = (program, r.kind == w::ARGS) {
        let binding = unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.unwrap();
        region[w::PATH_BYTES..w::PATH_BYTES + binding.args_len].copy_from_slice(&binding.args[..binding.args_len]);
        return w::reply(r.seq, w::OK, binding.args_len as u32);
    }
    // A program's PREPARE is a terminal's (console_relay) unless it says it is a launch,
    // or a launch whose streams it holds (a pipe run).
    let relay = !matches!(r.offset & 0xFF, w::PREPARE_LAUNCH | w::PREPARE_PIPED);
    // Who asks, and for which relay: set afresh by every PREPARE, so one that was refused
    // leaves nothing behind for the next.
    if r.kind == w::PREPARE { unsafe { PREPARING_ROW = program; PREPARING_FOR = None; } }
    if let (Some(k), w::PREPARE, true) = (program, r.kind, relay) {
        if !unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.is_some_and(|b| holds_launch(&b)) { return w::reply(r.seq, w::DENIED, 0); }
        // A terminal's run: only `/bin/NAME`, with its own words and nothing granted.
        let name = path[..path_len].strip_prefix(sex_pdx::program_store::BIN);
        if !name.is_some_and(|n| !n.is_empty() && !n.contains(&b'/')) { return w::reply(r.seq, w::DENIED, 0); }
        // The terminal's slot (tab or pane) rides in `offset`, as on its relay requests.
        let Some((0, slot)) = sex_pdx::console_relay::split(r.offset) else { return w::reply(r.seq, w::INVALID, 0) };
        let relay = crate::console_relay::relay_id(k, slot);
        if let Err(status) = crate::console_relay::may_prepare(relay) { return w::reply(r.seq, status, 0); }
        let given = (r.length as usize).min(w::ARGS_MAX);
        let mut words = [0u8; w::ARGS_MAX];
        words[..given].copy_from_slice(&region[w::PATH_BYTES..w::PATH_BYTES + given]);
        let n = sex_pdx::console_relay::plain_args(&words[..given], &mut region[w::PATH_BYTES..w::PATH_BYTES + w::ARGS_MAX]);
        r.length = n as u64;
        unsafe { PREPARING_FOR = Some(relay); }
    } else if let Some(k) = program {
        // Every path, both halves of a rename too, lands inside the program's folder.
        let binding = unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.unwrap();
        let mut own = [0u8; w::PATH_BYTES];
        let raw = path;
        let n = if r.kind == w::PREPARE {
            // A program starting a program (`sex_pdx::launch`): a /bin name or a program
            // file it holds, with only grants it holds itself in the argument line.
            let args = &region[w::PATH_BYTES..w::PATH_BYTES + (r.length as usize).min(w::ARGS_MAX)];
            let Some(n) = program_prepare(&binding, &raw[..path_len], args, &mut own) else {
                sex_pdx::serial_record!("[files.launch.denied] row={}", k);
                return w::reply(r.seq, w::DENIED, 0);
            };
            if r.offset != w::PREPARE_LAUNCH {
                // A pipe run: its starter's slot holds its streams (console_relay).
                let Some((slot, word)) = sex_pdx::console_relay::split_pipe_prepare(r.offset) else { return w::reply(r.seq, w::INVALID, 0) };
                let id = crate::console_relay::relay_id(k, slot);
                if let Err(status) = crate::console_relay::may_prepare(id) { return w::reply(r.seq, status, 0); }
                unsafe { PREPARING_FOR = Some(relay_pipe(id, word)); }
            }
            n
        } else if matches!(r.kind, w::RENAME | w::MOVE_IF_ID | w::ORGANIZE_MOVE | w::SAVE_VERSION) {
            let Some(split) = raw[..path_len].iter().position(|b| *b == 0) else { return w::reply(r.seq, w::NAME, 0) };
            let mut second = [0u8; w::PATH_BYTES];
            let (Some(a), Some(b)) = (confine(&binding, &raw[..split], &mut own), confine(&binding, &raw[split + 1..path_len], &mut second)) else { return w::reply(r.seq, w::NAME, 0) };
            if a + 1 + b > own.len() { return w::reply(r.seq, w::NAME, 0); }
            own[a] = 0; own[a + 1..a + 1 + b].copy_from_slice(&second[..b]);
            a + 1 + b
        } else if language_pack_read(&raw[..path_len], r.kind) {
            // Every program may read the grafted Language packs (spelling dictionaries).
            own[..path_len - 1].copy_from_slice(&raw[1..path_len]);
            path_len - 1
        } else if &raw[..path_len] == w::TETHER_HOST_SPELLED && matches!(r.kind, w::STAT | w::READ) {
            // Every program may read where the tether's computer is (and nothing else there).
            own[..w::TETHER_HOST.len()].copy_from_slice(w::TETHER_HOST);
            w::TETHER_HOST.len()
        } else {
            let Some(n) = confine(&binding, &raw[..path_len], &mut own) else { return w::reply(r.seq, w::NAME, 0) };
            n
        };
        path = own; path_len = n;
    }
    // The person's folders moved into `/Home/<handle>` (`layout`): an old name is an
    // alias for its new place, for every caller, both halves of a rename too.
    if crate::layout::home().is_some() && r.kind != w::PREPARE {
        let mut moved = [0u8; w::PATH_BYTES];
        let split = if matches!(r.kind, w::RENAME | w::MOVE_IF_ID | w::ORGANIZE_MOVE | w::SAVE_VERSION) { path[..path_len].iter().position(|b| *b == 0) } else { None };
        let (a, b) = match split { Some(i) => (&path[..i], Some(&path[i + 1..path_len])), None => (&path[..path_len], None) };
        let n = match crate::layout::alias(a, &mut moved) { Some(n) => n, None if a.len() <= moved.len() => { moved[..a.len()].copy_from_slice(a); a.len() } None => return w::reply(r.seq, w::NAME, 0) };
        let n = match b {
            None => n,
            Some(b) => {
                if n + 1 > moved.len() { return w::reply(r.seq, w::NAME, 0); }
                moved[n] = 0;
                let tail = &mut moved[n + 1..];
                match crate::layout::alias(b, tail) { Some(m) => n + 1 + m, None if b.len() <= tail.len() => { tail[..b.len()].copy_from_slice(b); n + 1 + b.len() } None => return w::reply(r.seq, w::NAME, 0) }
            }
        };
        path = moved; path_len = n;
    }
    // The client's spelling, for its cache; `path` is what it resolves to.
    let mut spelled = [0u8; w::PATH_BYTES];
    let spelled_len = (r.path_len as usize).min(w::PATH_BYTES);
    spelled[..spelled_len].copy_from_slice(&region[..spelled_len]);
    let (head, cache) = region.split_at_mut(w::CACHE_AT);
    let data = &mut head[w::PATH_BYTES..w::data_end(index)];
    direct::note_plain(data);
    let Some(fs) = fs else {
        // No SexOS filesystem on this disk: only its own volumes under /media, read only,
        // plus read-only PREPARE for `/bin/<name>` served from `/media/<vol>/programs/<name>`.
        let path = &path[..path_len];
        if r.kind == w::PREPARE {
            if let Some(name) = path
                .strip_prefix(sex_pdx::program_store::BIN)
                .filter(|n| !n.is_empty() && !n.contains(&b'/'))
            {
                if crate::volumes::has_program(None, name) {
                    let owner = if program.is_some() {
                        let Some(owner) = current_ticket_owner(caller) else { return w::reply(r.seq, w::DENIED, 0); };
                        Some(owner)
                    } else { None };
                    if let Ok(ticket) = prepare(core::ptr::null_mut(), r, path, data, owner) {
                        return w::reply(r.seq, w::OK, ticket);
                    }
                }
            }
            return w::reply(r.seq, w::UNAVAILABLE, 0);
        }
        if !crate::volumes::owns(path) { return w::reply(r.seq, w::UNAVAILABLE, 0); }
        if matches!(r.kind, w::RENAME | w::MOVE_IF_ID | w::ORGANIZE_MOVE | w::MOUNT | w::UNMOUNT) { return w::reply(r.seq, w::READ_ONLY, 0); }
        return match crate::volumes::run(None, r, path, data) { Ok(value) => w::reply(r.seq, w::OK, value), Err(status) => w::reply(r.seq, status, 0) };
    };
    // Reads change nothing; a write fails before it changes anything (sexfs checks
    // first, and a device error poisons the filesystem). Every other change commits
    // waiting writes first, so its own rollback can only undo itself.
    let read_only = matches!(r.kind, w::STAT | w::LIST | w::READ | w::STATFS | w::LOCK | w::VERSIONS | w::VERSION_READ);
    let path = &path[..path_len];
    let rename_halves = matches!(r.kind, w::RENAME | w::MOVE_IF_ID | w::ORGANIZE_MOVE | w::SAVE_VERSION)
        .then(|| path.iter().position(|b| *b == 0))
        .flatten()
        .map(|i| (&path[..i], &path[i + 1..]));
    let (grouped, pre_open) = plan_group(fs, r.kind, path, rename_halves);
    let batched = r.kind == w::WRITE || grouped;
    if !read_only && !batched && writes_pending() {
        commit_writes(fs);
        if fs.has_changes() { return w::reply(r.seq, w::IO, 0); }
    }
    if r.kind == w::LOCK { return w::reply(r.seq, lock(fs, index, program, r.offset, path), 0); }
    // Checked (organizer) moves stay inside the SexOS filesystem: never into, out of or
    // within another volume or the encrypted home, whose files have other identities.
    if matches!(r.kind, w::MOVE_IF_ID | w::ORGANIZE_MOVE) {
        let Some((a, b)) = rename_halves else { return w::reply(r.seq, w::NAME, 0) };
        if crate::volumes::owns(a) || crate::volumes::owns(b) || crate::home::owns(a) || crate::home::owns(b) { return w::reply(r.seq, w::OTHER_DISK, 0); }
    }
    // The Organizer (Spindle only, checked in `handle`): Files' own policy module.
    if (w::ORGANIZE_STATE..=w::ORGANIZE_LOG).contains(&r.kind) {
        if crate::volumes::owns(path) || crate::home::owns(path) { return w::reply(r.seq, w::OTHER_DISK, 0); }
        return match crate::organize::request(fs, r, path, data) { Ok(v) => w::reply(r.seq, w::OK, v), Err(st) => w::reply(r.seq, st, 0) };
    }
    // Other systems' volumes, under /media.
    let media = match (r.kind, rename_halves) {
        (w::MOUNT, _) => Some(crate::volumes::mount(fs, path, data)),
        (w::UNMOUNT, _) => Some(crate::volumes::unmount(fs, path)),
        (w::RENAME, Some((a, b))) if crate::volumes::owns(a) || crate::volumes::owns(b) => Some(crate::volumes::rename(Some(&mut *fs), a, b)),
        (w::RENAME, _) => None,
        // Other systems' volumes keep no versions: the caller renames as before.
        (w::SAVE_VERSION | w::VERSIONS | w::VERSION_READ | w::VERSION_SET, Some((a, b))) if crate::volumes::owns(a) || crate::volumes::owns(b) => Some(Err(w::UNSUPPORTED)),
        (w::SAVE_VERSION, _) => None,
        (w::VERSIONS | w::VERSION_READ | w::VERSION_SET, _) if crate::volumes::owns(path) => Some(Err(w::UNSUPPORTED)),
        _ if crate::volumes::owns(path) => Some(crate::volumes::run(Some(&mut *fs), r, path, data)),
        _ => None,
    };
    if let Some(result) = media {
        if matches!(r.kind, w::MOUNT | w::UNMOUNT) { forget_stats(None); }
        if let (w::RENAME, Some((a, b)), Ok(_)) = (r.kind, rename_halves, &result) { locks_follow(a, b); }
        return match result { Ok(value) => w::reply(r.seq, w::OK, value), Err(status) => w::reply(r.seq, status, 0) };
    }
    // The encrypted home: its own filesystem, reached only once unlocked.
    let home = match (r.kind, rename_halves) {
        (w::RENAME | w::SAVE_VERSION, Some((a, b))) if crate::home::crosses(a, b) => Some(Err(w::OTHER_DISK)),
        (w::RENAME | w::SAVE_VERSION, Some((a, _))) if crate::home::owns(a) => Some(crate::home::run(&mut *fs, r, path, data)),
        (w::RENAME | w::SAVE_VERSION, _) => None,
        (w::PREPARE | w::MOUNT | w::UNMOUNT, _) if crate::home::owns(path) => Some(Err(w::UNSUPPORTED)),
        _ if crate::home::owns(path) => Some(crate::home::run(&mut *fs, r, path, data)),
        _ => None,
    };
    if let Some(result) = home {
        if let (w::RENAME, Some((a, b)), Ok(_)) = (r.kind, rename_halves, &result) { locks_follow(a, b); }
        if !read_only { forget_stats(None); }
        return match result { Ok(value) => w::reply(r.seq, w::OK, value), Err(status) => w::reply(r.seq, status, 0) };
    }
    // Its sealed file changes only through it.
    if !read_only && (path == sex_pdx::home_lock::IMAGE || rename_halves.is_some_and(|(_, b)| b == sex_pdx::home_lock::IMAGE)) { return w::reply(r.seq, w::DENIED, 0); }
    // System-disk preflight: reuse `pre_open`, avoid stat-cache wipes or `.versions` walks
    // on missing `REMOVE`/`RENAME`, enforce mounted-image protection, and clear only affected
    // stat-cache ids before the mutation runs.
    let mut run_hint = RunHint::None;
    match r.kind {
        w::STAT | w::LIST | w::READ | w::STATFS | w::SYNC | w::PREPARE | w::VERSIONS | w::VERSION_READ => {}
        // CREATE/MKDIR fail with Exists if already present and do not alter parent dir stats.
        w::CREATE | w::MKDIR => {}
        w::REMOVE => {
            let target = match pre_open { Some(res) => res, None => fs.open(path) };
            match target {
                Err(Error::NotFound) => {
                    // Do not wipe stat_cache or walk `.versions`; fall through to `unlink_in`
                    // so normal misses return NotFound with zero side effects while dangling
                    // dirents (entry present, inode missing) remain removable.
                    run_hint = RunHint::RemoveMissing;
                }
                Err(Error::NotDir) if last_component_valid(path) => return w::reply(r.seq, w::NOT_DIR, 0),
                Ok(st) => {
                    if crate::volumes::busy(st.id) { return w::reply(r.seq, w::DENIED, 0); }
                    if st.kind == Kind::File { forget_stats(Some(st.id)); } else { forget_stats(None); }
                    run_hint = RunHint::Opened(st);
                }
                Err(_) => {}
            }
        }
        w::RENAME => {
            if let Some((a, b)) = rename_halves {
                if stat_cache_any_nonempty() {
                    match fs.open(a) {
                        Err(Error::NotFound) if last_component_valid(a) => return w::reply(r.seq, w::NOT_FOUND, 0),
                        Ok(src) => {
                            let dst = match pre_open { Some(res) => res, None => fs.open(b) };
                            if src.kind == Kind::File {
                                if !dst.as_ref().is_ok_and(|d| d.kind == Kind::Dir) {
                                    forget_stats_pair(src.id, dst.ok().filter(|d| d.id != src.id).map(|d| d.id));
                                }
                            } else {
                                forget_stats(None);
                            }
                            run_hint = RunHint::Opened(src);
                        }
                        Err(_) => {}
                    }
                }
            }
        }
        w::WRITE => {
            let total = r.length as usize;
            if total <= data.len() && total <= w::DATA_MAX {
                match fs.open(path) {
                    Ok(st) => {
                        if crate::volumes::busy(st.id) { return w::reply(r.seq, w::DENIED, 0); }
                        forget_stats(Some(st.id));
                        run_hint = RunHint::Opened(st);
                    }
                    Err(e) => return w::reply(r.seq, status(e), 0),
                }
            }
        }
        w::TRUNCATE => {
            let target = match pre_open { Some(res) => res, None => fs.open(path) };
            match target {
                Ok(st) => {
                    if crate::volumes::busy(st.id) { return w::reply(r.seq, w::DENIED, 0); }
                    forget_stats(Some(st.id));
                    run_hint = RunHint::Opened(st);
                }
                Err(e) => return w::reply(r.seq, status(e), 0),
            }
        }
        w::SET_TIME => {
            match fs.open(path) {
                Ok(st) => {
                    forget_stats(Some(st.id));
                    run_hint = RunHint::Opened(st);
                }
                Err(e) => return w::reply(r.seq, status(e), 0),
            }
        }
        _ => forget_stats(None),
    }
    if r.kind == w::SYNC { crate::volumes::sync_all(fs); crate::home::sync(fs); }
    let edits = fs.edits();
    unsafe { GROUPED = grouped; }
    let owner = if r.kind == w::PREPARE && program.is_some() {
        let Some(owner) = current_ticket_owner(caller) else { return w::reply(r.seq, w::DENIED, 0); };
        Some(owner)
    } else { None };
    let result = run(fs, r, path, data, owner, run_hint);
    unsafe { GROUPED = false; }
    if r.kind == w::STAT && result.is_ok() {
        let word = |i: usize| u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
        w::stat_cache::fill(cache, &spelled[..spelled_len], word(3), word(0) != 0, word(1), word(2), word(3));
        stat_cache_mark(index);
    }
    match result {
        Ok(value) => {
            // Dangling dirent removed after `fs.open` saw `NotFound`: invalidate caches defensively.
            if matches!(run_hint, RunHint::RemoveMissing) {
                image_cache::invalidate_path(path);
                forget_stats(None);
            }
            if grouped || (batched && value != 0) {
                pend(if grouped { 1 } else { value as u64 });
                // A rename is how a save is published (write the saving name, rename it
                // over the file): the program says "saved" on this reply, so the group
                // (the create and the writes before it, and this) is on the disk first.
                let publish = grouped && r.kind == w::RENAME;
                if publish || unsafe { UNCOMMITTED >= COMMIT_BYTES || LAST_WRITE.saturating_sub(FIRST_WRITE) >= COMMIT_AGE } { commit_writes(fs); }
                if publish && fs.has_changes() { return w::reply(r.seq, w::IO, 0); }
            }
            if r.kind == w::SYNC { unsafe { UNCOMMITTED = 0; } }
            if !read_only { crate::organize::after(fs, r.kind, path); }
            w::reply(r.seq, w::OK, value)
        }
        Err(e) => {
            // Nothing half done becomes durable: back to the last commit. A request
            // refused before it changed anything (the usual case: a name not found or
            // already there) has nothing to undo, and the rollback's walk of the whole
            // disk took seconds on a full one.
            if !read_only && r.kind != w::WRITE && fs.edits() != edits && !matches!(e, Error::Io | Error::Corrupt | Error::Poisoned) {
                let lost = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(UNCOMMITTED), 0) };
                if lost != 0 { sex_pdx::serial_record!("[files.fs.group.lost] kind={} waiting={} error={:?}", r.kind, lost, e); }
                let _ = fs.rollback();
                crate::versions::reset_cache();
                forget_stats(None);
            }
            w::reply(r.seq, status(e), 0)
        }
    }
}
/// A WRITE through a handle took `bytes`: they wait for the next commit, which comes
/// at once when enough wait (as for a WRITE by path).
pub(crate) fn wrote_some(fs: &mut Fs<'static, Disk>, bytes: u64) {
    pend(bytes);
    if unsafe { UNCOMMITTED >= COMMIT_BYTES || LAST_WRITE.saturating_sub(FIRST_WRITE) >= COMMIT_AGE } { commit_writes(fs); }
}
/// Advisory locks programs hold on files (`w::LOCK`).
static mut LOCKS: crate::file_locks::Table = crate::file_locks::Table::new();
/// The lock name of a file known by its path (another volume, the encrypted home).
pub(crate) fn path_lock(path: &[u8]) -> u64 {
    1 << 63 | path.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3)) >> 1
}
/// A file known by its path was renamed: its locks go with it, and nothing held on
/// the name it replaced stands. (A renamed folder's files are not followed.)
fn locks_follow(from: &[u8], to: &[u8]) {
    unsafe { (*core::ptr::addr_of_mut!(LOCKS)).moved(path_lock(from), path_lock(to)); }
}
/// One `w::LOCK` request. A file on the system disk is named by its id, so every
/// spelling of its path and a rename meet the same lock; a file on another volume or in
/// the encrypted home (whose ids are their own) by its path.
fn lock(fs: &mut Fs<'static, Disk>, index: usize, program: Option<usize>, word: u64, path: &[u8]) -> u8 {
    let file = if crate::volumes::owns(path) || crate::home::owns(path) {
        path_lock(path)
    } else {
        match fs.open(path) { Ok(st) if st.kind == Kind::File => st.id & !(1 << 63), Ok(_) => return w::IS_DIR, Err(e) => return status(e) }
    };
    let task = program.and_then(|k| unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }).map_or(0, |b| b.task);
    lock_file(index, task, word, file)
}
/// One `w::LOCK` on the file named `file` (an id, or [`path_lock`]'s name), for the
/// client at `index` whose run is `task` (also through a handle, `handles`).
pub(crate) fn lock_file(index: usize, task: u32, word: u64, file: u64) -> u8 {
    use crate::file_locks::Holder;
    let by = Holder { client: index as u8, task, token: word >> 8 };
    // A program's lock stands while its run does; Spindle's while Spindle asks.
    let live = |h: Holder| match (h.client as usize).checked_sub(w::PROGRAM_INDEX_BASE) {
        Some(k) => unsafe { (*core::ptr::addr_of!(BINDINGS))[k] }.is_some_and(|b| b.task == h.task) && program_live(program_target(k), h.task),
        None => true,
    };
    unsafe { (*core::ptr::addr_of_mut!(LOCKS)).request(file, by, word & 0xFF, live) }
}
/// One path waiting for Shell to ask for it, and the ticket that names it.
static mut PREPARED: ([u8; w::PATH_BYTES], usize, u32) = ([0; w::PATH_BYTES], 0, 0);
static mut PREPARED_ARGS: ([u8; w::ARGS_MAX], usize) = ([0; w::ARGS_MAX], 0);
/// When the waiting ticket was prepared, and how long another program's PREPARE waits for it.
static mut PREPARED_AT: u64 = 0;
const TICKET_HOLD_MS: u64 = 10_000;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TicketOwner { target: u32, task: u32 }
/// All program tickets have an exact owner. None is reserved for trusted Spindle.
/// Console relay attachment is separate: generic app launches do not attach one.
static mut PREPARED_OWNER: Option<TicketOwner> = None;
/// The relay (`console_relay::relay_id`: program row and slot) a PREPARE in progress is
/// for, a pipe run's stdio word above [`PIPE_AT`] (`relay_pipe`); None for a run with no relay.
static mut PREPARING_FOR: Option<usize> = None;
/// The program row a PREPARE in progress comes from; None for Spindle.
static mut PREPARING_ROW: Option<usize> = None;
/// Who prepared the waiting ticket: the relay its run is attached to (row and slot), if
/// any, and the program row that prepared it (None for Spindle). Only that row may start it.
static mut PREPARED_LAUNCHER: (Option<usize>, Option<usize>) = (None, None);
/// `PREPARING_FOR`'s packing of a pipe run: the relay, and its stdio word plus one above it.
const PIPE_AT: u32 = 16;
fn relay_pipe(id: usize, word: u8) -> usize { id | (word as usize + 1) << PIPE_AT }
/// The terminal relay the program just read was prepared by, until Shell binds it.
static mut LOADED_LAUNCHER: Option<usize> = None;
static mut NEXT_TICKET: u32 = 0;
fn bound_sender(target: u32, sender_task: u32, bound_task: u32, preparing: bool) -> bool {
    // Worker file I/O remains valid; launch delegation belongs to the main run.
    bound_task != 0 && program_live(target, bound_task) && (!preparing || (sender_task != 0 && sender_task == bound_task))
}
/// `task` runs live in row `target`, is not the task bound there, and a program read
/// still waits for Shell's bind: that bind is on its way.
fn binding_due(target: u32, task: u32, bound_task: u32) -> bool {
    task != 0 && task != bound_task && unsafe { (*core::ptr::addr_of!(LOADED)).1 != 0 } && program_live(target, task)
}
fn current_ticket_owner(target: u32) -> Option<TicketOwner> {
    let index = program_index(target)?;
    let binding = unsafe { (*core::ptr::addr_of!(BINDINGS))[index] }?;
    (binding.task != 0 && program_live(target, binding.task)).then_some(TicketOwner { target, task: binding.task })
}
pub enum Program { Absent, Failed(u32), Loaded(u32) }
/// Copies a file into `image`. A disk with no filesystem has no such file.
fn read_program(path: &[u8], image: &mut [u8], remember: bool) -> Program {
    use sex_pdx::program_store as store;
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return Program::Absent };
    image_cache::prewarm_defaults(fs, image);
    match image_cache::get_path(path, image) {
        Some(Ok(size)) => {
            let meta = image_cache::warm_meta_path(path).unwrap_or_default();
            if remember { loaded(path); }
            sex_pdx::serial_record!(
                "[files.program.file] bytes={} cached=1 pie={} phnum={} lube={:#x}",
                size,
                meta.is_pie as u8,
                meta.phnum,
                meta.lube_hash
            );
            return Program::Loaded(size as u32);
        }
        Some(Err(())) => return Program::Failed(store::TOO_LARGE),
        None => {}
    }
    let st = match fs.open(path) {
        Ok(st) => st,
        Err(Error::NotFound | Error::NotDir) => return Program::Absent,
        Err(_) => return Program::Failed(store::IO),
    };
    if st.kind == Kind::Dir { return Program::Failed(store::NOT_A_PROGRAM); }
    if st.size == 0 { return Program::Failed(store::NOT_A_PROGRAM); }
    if st.size > image.len() as u64 { return Program::Failed(store::TOO_LARGE); }
    let (mut done, size) = (0usize, st.size as usize);
    while done < size {
        match fs.read(st.id, done as u64, &mut image[done..size]) {
            Ok(0) => return Program::Failed(store::CORRUPT),
            Ok(n) => done += n,
            Err(Error::Corrupt) => return Program::Failed(store::CORRUPT),
            Err(_) => return Program::Failed(store::IO),
        }
    }
    image_cache::put_path(path, &image[..size]);
    if remember { loaded(path); }
    sex_pdx::serial_record!("[files.program.file] bytes={}", size);
    Program::Loaded(size as u32)
}
/// Live USB / removable media fallback: loads `/media/<vol>/programs/<name>` read-only into `image`.
pub fn read_media_program(name: &[u8], image: &mut [u8], remember: bool) -> Program {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let fs = match state { State::Ready(fs) => Some(fs), _ => None };
    match crate::volumes::read_program(fs, name, image) {
        Ok(Some((size, vol))) => {
            if remember { loaded_from_store(name); }
            sex_pdx::serial_record!(
                "[files.program.media] name={} vol={} bytes={}",
                core::str::from_utf8(name).unwrap_or("?"),
                vol,
                size
            );
            Program::Loaded(size as u32)
        }
        Ok(None) => Program::Absent,
        Err(code) => Program::Failed(code),
    }
}
/// Forget the last loaded program's name, arguments and launcher (a bare-name start).
pub fn forget_loaded() {
    unsafe { (*core::ptr::addr_of_mut!(LOADED)).1 = 0; (*core::ptr::addr_of_mut!(LOADED_ARGS)).1 = 0; *core::ptr::addr_of_mut!(LOADED_LAUNCHER) = None; }
}

/// Hand-pushed test override path (`/bin/override/<name>`), checked before the boot slot
/// and cleared automatically when `[files.update.healthy]` commits a new OTA version.
const BIN_OVERRIDE: &[u8] = b"/bin/override/";

/// Reads `/bin/override/<name>` if present, logging `[files.program.override] name=` when used.
pub fn read_override(name: &[u8], image: &mut [u8], remember: bool) -> Program {
    use sex_pdx::program_store as store;
    if name.is_empty() || name.len() > store::NAME_BYTES || name.iter().any(|b| matches!(*b, b'/' | 0)) {
        return Program::Absent;
    }
    // Keep LOADED_ARGS and LOADED_LAUNCHER: a ticket (`run NAME ARGS` from Spindle)
    // set them before falling back to the bare name, and an override runs with them.
    let mut path = [0u8; 48];
    let at = BIN_OVERRIDE.len();
    path[..at].copy_from_slice(BIN_OVERRIDE);
    path[at..at + name.len()].copy_from_slice(name);
    let res = read_program(&path[..at + name.len()], image, remember);
    if let Program::Loaded(len) = res {
        sex_pdx::serial_record!("[files.program.override] name={} bytes={}", core::str::from_utf8(name).unwrap_or("?"), len);
    }
    res
}

/// Clears every file inside `/bin/override/` after a new OTA version is marked healthy,
/// so hand-pushed test binaries never shadow a freshly installed boot slot.
pub fn clear_bin_overrides() -> usize {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return 0 };
    if writes_pending() { commit_writes(fs); }
    let dir_path = BIN_OVERRIDE.strip_suffix(b"/").unwrap_or(b"/bin/override");
    let Ok(dir) = fs.open(dir_path) else { return 0 };
    if dir.kind != sexfs::Kind::Dir { return 0; }
    let mut names: [[u8; 64]; 32] = [[0; 64]; 32];
    let mut lens = [0usize; 32];
    let mut count = 0usize;
    let mut cursor = 0u64;
    let mut entry = [0u8; 255];
    while count < names.len() {
        let Ok(Some((len, _, _, next))) = fs.read_dir(dir.id, cursor, &mut entry) else { break };
        if len > 0 && len <= 64 {
            names[count][..len].copy_from_slice(&entry[..len]);
            lens[count] = len;
            count += 1;
        }
        cursor = next;
    }
    if count == 0 { return 0; }
    let mut removed = 0usize;
    for i in 0..count {
        let mut full = [0u8; 96];
        let at = BIN_OVERRIDE.len();
        let nlen = lens[i].min(full.len() - at);
        full[..at].copy_from_slice(BIN_OVERRIDE);
        full[at..at + nlen].copy_from_slice(&names[i][..nlen]);
        if fs.remove_path(&full[..at + nlen]).is_ok() { removed += 1; }
    }
    if removed > 0 {
        if fs.commit().is_err() { let _ = fs.rollback(); removed = 0; }
        forget_stats(None);
        sex_pdx::serial_record!("[files.program.override.cleared] removed={}", removed);
    }
    removed
}

/// True when `/bin/NAME` or a mounted volume's `programs/NAME` is a file: what a start by
/// bare name would find outside the program store. Reads no program.
pub fn has_program(name: &[u8]) -> bool {
    use sex_pdx::program_store as store;
    if name.is_empty() || name.len() > store::NAME_BYTES { return false; }
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let mut fs = match state { State::Ready(fs) => Some(fs), _ => None };
    let mut path = [0u8; 32];
    let at = store::BIN.len();
    path[..at].copy_from_slice(store::BIN);
    path[at..at + name.len()].copy_from_slice(name);
    if let Some(fs) = fs.as_deref_mut() {
        if fs.open(&path[..at + name.len()]).is_ok_and(|st| st.kind != Kind::Dir && st.size != 0) { return true; }
    }
    crate::volumes::has_program(fs, name)
}
/// A bare name looks in the program directory.
pub fn read_named(name: &[u8], image: &mut [u8]) -> Program {
    unsafe { (*core::ptr::addr_of_mut!(LOADED)).1 = 0; (*core::ptr::addr_of_mut!(LOADED_ARGS)).1 = 0; *core::ptr::addr_of_mut!(LOADED_LAUNCHER) = None; }
    use sex_pdx::program_store as store;
    let mut path = [0u8; 32];
    let at = store::BIN.len();
    path[..at].copy_from_slice(store::BIN);
    path[at..at + name.len()].copy_from_slice(name);
    read_program(&path[..at + name.len()], image, true)
}
/// Read a bare image without consuming prepared tickets, arguments or the generic
/// loaded-name latch. Source identity is independently enforced by the kernel.
pub fn read_named_unbound(name:&[u8], image:&mut [u8])->Program {
    use sex_pdx::program_store as store;
    if name.is_empty() || name.len()>store::NAME_BYTES || name.iter().any(|byte|matches!(*byte,b'/'|0)) {
        return Program::Failed(store::NOT_A_PROGRAM);
    }
    let mut path=[0u8;32];let at=store::BIN.len();
    path[..at].copy_from_slice(store::BIN);path[at..at+name.len()].copy_from_slice(name);
    read_program(&path[..at+name.len()],image,false)
}
/// The prepared path, once. A stale ticket finds nothing. When the path is
/// `/bin/NAME` and no such file exists, the packed NAME comes back too, so the disk
/// program store can serve it with the same arguments.
/// The program just asked for could not be loaded: a terminal waiting for it hears so.
pub fn load_failed() {
    if let Some(k) = unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(LOADED_LAUNCHER)) } { crate::console_relay::not_started(k); }
}
/// `requester` is the program Shell starts it for (0 for Spindle): a ticket runs only
/// for whoever prepared it.
pub fn read_ticket(ticket: u64, requester: u32, image: &mut [u8]) -> (Program, Option<[u64; 2]>) {
    unsafe { (*core::ptr::addr_of_mut!(LOADED)).1 = 0; *core::ptr::addr_of_mut!(LOADED_LAUNCHER) = None; }
    let prepared = unsafe { &mut *core::ptr::addr_of_mut!(PREPARED) };
    if prepared.1 == 0 || prepared.2 as u64 != ticket { return (Program::Absent, None); }
    let owner = if requester == 0 { None } else {
        let Some(owner) = current_ticket_owner(requester) else { return (Program::Absent, None); };
        Some(owner)
    };
    let (by, row) = unsafe { PREPARED_LAUNCHER };
    let asker = if requester == 0 { None } else { match program_index(requester) { Some(k) => Some(k), None => return (Program::Absent, None) } };
    if unsafe { PREPARED_OWNER } != owner || row != asker { sex_pdx::serial_record!("[files.ticket.denied] requester={}", requester); return (Program::Absent, None); }
    unsafe { LOADED_LAUNCHER = by; }
    let len = core::mem::take(&mut prepared.1);
    unsafe { PREPARED_OWNER = None; }
    unsafe { *core::ptr::addr_of_mut!(LOADED_ARGS) = *core::ptr::addr_of!(PREPARED_ARGS); }
    let path = &prepared.0[..len];
    let found = read_program(path, image, true);
    let store_name = path.strip_prefix(sex_pdx::program_store::BIN)
        .filter(|name| !name.contains(&b'/'))
        .and_then(sex_pdx::program_store::pack_name);
    match found { Program::Absent => (Program::Absent, store_name), other => (other, None) }
}
/// Preflight state passed from `handle` into `run`/`run_from_hint` to avoid duplicate
/// `fs.open` walks while preserving exact semantics for dangling dirents on `REMOVE`.
#[derive(Clone, Copy)]
enum RunHint {
    None,
    Opened(sexfs::Stat),
    /// `REMOVE` saw `fs.open(path) == Err(Error::NotFound)`: skip `versions::follow_remove`
    /// and `image_cache::invalidate_path`, but still invoke `fs.unlink_in` so any dangling
    /// dirent (missing inode) left by a cut-short write can still be removed.
    RemoveMissing,
}
fn run(fs: &mut Fs<'static, Disk>, r: w::Request, path: &[u8], data: &mut [u8], owner: Option<TicketOwner>, pre: RunHint) -> Result<u32, Error> {
    // Test builds only: a path that makes Files fall over, to show it comes back.
    if option_env!("SEXOS_FILES_CRASH_PROBE").is_some() && path == b"/crash.probe" {
        sex_pdx::serial_record!("[files.crash.probe]");
        unsafe { core::ptr::write_volatile(8 as *mut u8, 1) };
    }
    if r.kind == w::PREPARE { return prepare(fs, r, path, data, owner); }
    run_from_hint(fs, r, sexfs::ROOT, path, sexfs::ROOT, data, pre)
}
/// The requests every SexOS filesystem answers alike: the system disk's, and home's.
pub fn run_on<D: sexfs::Device>(fs: &mut Fs<'static, D>, r: w::Request, path: &[u8], data: &mut [u8]) -> Result<u32, Error> {
    run_from_hint(fs, r, sexfs::ROOT, path, sexfs::ROOT, data, RunHint::None)
}
/// The same requests with `path` walked from the object `base`, which the caller holds
/// by id (`handles`); a RENAME's second half is walked from `to_base`. `r.kind` is the
/// plain kind (no `w::AT`), or `w::OPEN`.
pub fn run_from<D: sexfs::Device>(fs: &mut Fs<'static, D>, r: w::Request, base: u64, path: &[u8], to_base: u64, data: &mut [u8]) -> Result<u32, Error> {
    run_from_hint(fs, r, base, path, to_base, data, RunHint::None)
}
fn run_from_hint<D: sexfs::Device>(fs: &mut Fs<'static, D>, r: w::Request, base: u64, path: &[u8], to_base: u64, data: &mut [u8], pre: RunHint) -> Result<u32, Error> {
    let stat_out = |st: sexfs::Stat, data: &mut [u8]| {
        data[..8].copy_from_slice(&((st.kind == Kind::Dir) as u64).to_le_bytes());
        data[8..16].copy_from_slice(&st.size.to_le_bytes());
        data[16..24].copy_from_slice(&st.mtime.to_le_bytes());
        data[24..32].copy_from_slice(&st.id.to_le_bytes());
    };
    // Modification times: Unix seconds from the civil clock (0 if it is unknown).
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    match r.kind {
        w::STAT => { stat_out(fs.open_in(base, path)?, data); Ok(32) }
        // Finds the object, or makes it, in this one request: nothing can take the name
        // between a look and a create. The caller turns the answer into a handle.
        w::OPEN => {
            let flags = r.offset;
            let dir = flags & w::open::DIR != 0;
            let st = match fs.open_in(base, path) {
                Ok(_) if flags & (w::open::CREATE | w::open::EXCL) == w::open::CREATE | w::open::EXCL => return Err(Error::Exists),
                Ok(st) if dir && st.kind != Kind::Dir => return Err(Error::NotDir),
                Ok(st) if st.kind == Kind::Dir && flags & (w::open::FILE | w::open::TRUNC) != 0 => return Err(Error::IsDir),
                Ok(st) if flags & w::open::TRUNC != 0 && st.size != 0 => { fs.truncate(st.id, 0, now)?; settle(fs)?; fs.stat(st.id)? }
                Ok(st) => st,
                Err(Error::NotFound) if flags & w::open::CREATE != 0 => {
                    let id = if dir { fs.mkdir_in(base, path, now)? } else { fs.create_in(base, path, now)? };
                    settle(fs)?;
                    fs.stat(id)?
                }
                Err(e) => return Err(e),
            };
            stat_out(st, data);
            Ok(32)
        }
        w::LIST => {
            let id = fs.open_in(base, path)?.id;
            let (mut cursor, mut used, mut name) = (r.offset, w::LIST_HEAD, [0u8; sexfs::NAME_MAX]);
            let mut next = 0;
            while let Some((len, kind, child, after)) = fs.read_dir(id, cursor, &mut name)? {
                // Revision history is Files' own (`versions`).
                if &name[..len] == crate::versions::FOLDER { cursor = after; continue; }
                if used + w::ENTRY_HEAD + len > 4000 { next = cursor; break; }
                let size = if kind == Kind::File { fs.stat(child).map(|st| st.size).unwrap_or(0) } else { 0 };
                data[used] = (kind == Kind::Dir) as u8;
                data[used + 1] = len as u8;
                data[used + 2..used + 10].copy_from_slice(&size.to_le_bytes());
                data[used + w::ENTRY_HEAD..used + w::ENTRY_HEAD + len].copy_from_slice(&name[..len]);
                used += w::ENTRY_HEAD + len;
                cursor = after;
            }
            data[..8].copy_from_slice(&next.to_le_bytes());
            Ok(used as u32)
        }
        w::MKDIR => { fs.mkdir_in(base, path, now)?; settle(fs)?; Ok(0) }
        w::CREATE => { if base == sexfs::ROOT { image_cache::invalidate_path(path); } fs.create_in(base, path, now)?; settle(fs)?; Ok(0) }
        // A document's history (`.versions`) is kept by path: it follows removes and
        // renames by path; one through a handle leaves it where it was.
        w::REMOVE => {
            if base == sexfs::ROOT {
                match pre {
                    RunHint::RemoveMissing => {}
                    RunHint::Opened(st) => {
                        image_cache::invalidate_path(path);
                        crate::versions::follow_remove_known(fs, path, st.id, st.kind == Kind::Dir)?;
                    }
                    RunHint::None => {
                        image_cache::invalidate_path(path);
                        crate::versions::follow_remove(fs, path)?;
                    }
                }
            }
            fs.unlink_in(base, path)?;
            settle(fs)?;
            Ok(0)
        }
        w::RENAME => {
            let split = path.iter().position(|b| *b == 0).ok_or(Error::Name)?;
            if base == sexfs::ROOT { image_cache::invalidate_path(&path[..split]); }
            if to_base == sexfs::ROOT { image_cache::invalidate_path(&path[split + 1..]); }
            fs.rename_in(base, &path[..split], to_base, &path[split + 1..])?;
            if base == sexfs::ROOT && to_base == sexfs::ROOT {
                match pre {
                    RunHint::Opened(st) => crate::versions::follow_rename_known(fs, &path[..split], &path[split + 1..], st.kind == Kind::Dir, now)?,
                    RunHint::None | RunHint::RemoveMissing => crate::versions::follow_rename(fs, &path[..split], &path[split + 1..], now)?,
                }
            }
            settle(fs)?;
            Ok(0)
        }
        w::SAVE_VERSION => {
            let split = path.iter().position(|b| *b == 0).ok_or(Error::Name)?;
            let kind = u8::try_from(r.offset).map_err(|_| Error::Name)?;
            let kept = crate::versions::save(fs, &path[..split], &path[split + 1..], kind, now)?;
            sex_pdx::serial_record!("[files.version.saved] kind={} kept={} shared={} path={}", kind as char, kept, if kept != 0 { crate::versions::last_shared() } else { 0 }, core::str::from_utf8(&path[split + 1..]).unwrap_or("?"));
            Ok(kept)
        }
        w::VERSIONS => crate::versions::list(fs, path, r.offset, data),
        w::VERSION_READ | w::VERSION_SET => {
            let len = (r.length as usize).min(w::versions::NAME_MAX).min(data.len());
            let mut name = [0u8; w::versions::NAME_MAX];
            name[..len].copy_from_slice(&data[..len]);
            if r.kind == w::VERSION_READ {
                let want = data.len().min(w::DATA_MAX);
                crate::versions::read(fs, path, &name[..len], r.offset, &mut data[..want])
            } else {
                image_cache::invalidate_path(path);
                let done = crate::versions::set(fs, path, &name[..len], r.offset, now)?;
                sex_pdx::serial_record!("[files.version.set] op={} path={} version={}", r.offset, core::str::from_utf8(path).unwrap_or("?"), core::str::from_utf8(&name[..len]).unwrap_or("?"));
                Ok(done)
            }
        }
        w::MOVE_IF_ID => {
            if r.length != 0 || base != sexfs::ROOT { return Err(Error::Name); }
            let split = path.iter().position(|b| *b == 0).ok_or(Error::Name)?;
            image_cache::invalidate_path(&path[..split]);
            image_cache::invalidate_path(&path[split + 1..]);
            fs.move_file_if_id(&path[..split], &path[split + 1..], r.offset)?;
            fs.commit()?;
            Ok(0)
        }
        // Both go through private memory: the client can change its region at any time, and
        // checksums must be over the bytes we keep, not bytes it might still be changing.
        w::READ => {
            let st = fs.open_in(base, path)?;
            if let Some(client) = direct::take() {
                if let Some(blocks) = direct::read(fs, st.id, st.size, client, r.offset, r.length, data) { return Ok(blocks); }
            }
            let own = unsafe { &mut *core::ptr::addr_of_mut!(OWN) };
            let want = (r.length as usize).min(data.len()).min(own.len());
            let mut spans = [sexfs::IoMutSpan { offset: r.offset, data: &mut own[..want] }];
            let n = fs.read_vectored(st.id, &mut spans)?;
            data[..n].copy_from_slice(&own[..n]);
            Ok(n as u32)
        }
        w::WRITE => {
            let total = r.length as usize;
            let own = unsafe { &mut *core::ptr::addr_of_mut!(OWN) };
            if total > data.len() || total > own.len() { return Err(Error::TooBig); }
            let st = match pre { RunHint::Opened(st) => st, _ => fs.open_in(base, path)? };
            if base == sexfs::ROOT { image_cache::invalidate_path(path); }
            own[..total].copy_from_slice(&data[..total]);
            // sexfs ends the write short after progress, as Linux does, so the counted
            // prefix commits with the rest.
            let spans = [sexfs::IoSpan { offset: r.offset, data: &own[..total] }];
            Ok(fs.write_vectored(st.id, &spans, now)? as u32)
        }
        w::TRUNCATE => { if base == sexfs::ROOT { image_cache::invalidate_path(path); } let st = match pre { RunHint::Opened(st) => st, _ => fs.open_in(base, path)? }; fs.truncate(st.id, r.offset, now)?; settle(fs)?; Ok(0) }
        w::SET_TIME => { let st = match pre { RunHint::Opened(st) => st, _ => fs.open_in(base, path)? }; fs.set_mtime(st.id, r.offset)?; settle(fs)?; Ok(0) }
        w::SYNC => { fs.commit()?; Ok(0) }
        w::STATFS => {
            let s = fs.statfs();
            data[..8].copy_from_slice(&s.total.to_le_bytes());
            data[8..16].copy_from_slice(&s.free.to_le_bytes());
            data[16..24].copy_from_slice(&s.generation.to_le_bytes());
            Ok(24)
        }
        _ => Err(Error::Name),
    }
}
fn prepare(fs: *mut Fs<'static, Disk>, r: w::Request, path: &[u8], data: &mut [u8], owner: Option<TicketOwner>) -> Result<u32, Error> {
    // `/bin/NAME` with no such file may still be the disk program store's NAME or `/media/<vol>/programs/NAME`:
    // the load looks there, and refuses then if none has it.
    let store_name = path.strip_prefix(sex_pdx::program_store::BIN)
        .is_some_and(|name| !name.contains(&b'/') && sex_pdx::program_store::pack_name(name).is_some());
    let note = if let Some(fs) = unsafe { fs.as_mut() } {
        match fs.open(path) {
            Ok(st) if st.kind == Kind::Dir => return Err(Error::IsDir),
            Ok(_) => {}
            Err(Error::NotFound) if store_name => {}
            Err(e) => return Err(e),
        }
        // A program a package installed: what it asks for and what the person said.
        // Unasked grants take the person's default answer; a run holding an allowed
        // grant is its last use.
        let name = path.strip_prefix(sex_pdx::program_store::BIN);
        let note = name.and_then(|name| crate::packages::note(fs, name)).map(crate::packages::with_defaults);
        if let (Some(name), Some(n)) = (name, note) {
            if n.allowed != 0 { crate::packages::mark_used(name, sex_pdx::civil_time_ms().map_or(0, |ms| ms / 1000)); }
        }
        note
    } else {
        None
    };
    let prepared = unsafe { &mut *core::ptr::addr_of_mut!(PREPARED) };
    // One ticket waits at a time. A newer PREPARE used to replace it, so of two programs
    // starting children at once (a parallel build) the first was told "No program by that
    // name". Another program's PREPARE now hears UNAVAILABLE and asks again (sex-std does)
    // until Shell has read the waiting ticket, or its preparer has left it for TICKET_HOLD_MS.
    // The preparer itself may replace its own ticket; Spindle (no owner) always may.
    let now = sex_pdx::get_ticks();
    let (waiting_owner, waiting_row) = unsafe { (PREPARED_OWNER, PREPARED_LAUNCHER.1) };
    let row = unsafe { *core::ptr::addr_of!(PREPARING_ROW) };
    if prepared.1 != 0 && owner.is_some() && (waiting_owner != owner || waiting_row != row)
        && now.saturating_sub(unsafe { PREPARED_AT }) < TICKET_HOLD_MS {
        unsafe { *core::ptr::addr_of_mut!(PREPARING_FOR) = None; *core::ptr::addr_of_mut!(PREPARING_ROW) = None; }
        // The wire status for this error is w::UNAVAILABLE.
        return Err(Error::Unformatted);
    }
    unsafe { PREPARED_AT = now; }
    prepared.0[..path.len()].copy_from_slice(path);
    prepared.1 = path.len();
    // Arguments travel with the path, after it in the data area.
    let args = unsafe { &mut *core::ptr::addr_of_mut!(PREPARED_ARGS) };
    let n = (r.length as usize).min(w::ARGS_MAX).min(data.len());
    args.0[..n].copy_from_slice(&data[..n]);
    args.1 = n;
    // Never zero, and within the reply's 24 bits.
    let ticket = unsafe { NEXT_TICKET = NEXT_TICKET % 0xFF_FFFE + 1; NEXT_TICKET };
    prepared.2 = ticket;
    let by = unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(PREPARING_FOR)) };
    let row = unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(PREPARING_ROW)) };
    let relay = by.map(|v| v & ((1 << PIPE_AT) - 1));
    unsafe { PREPARED_OWNER = owner; PREPARED_LAUNCHER = (relay, row); }
    if let (Some(id), Some(v)) = (relay, by) {
        let pipe = (v >> PIPE_AT).checked_sub(1).map(|w| w as u8);
        crate::console_relay::prepared(id, pipe);
    }
    match note { Some(n) => n.encode(data), None => data[..sex_pdx::package::NOTE_BYTES].fill(0) }
    Ok(ticket)
}
/// True when `caller` is a live program run from `/data/NAME`: the folder Files
/// bound it to, never a name the program claims; and the program came from the system
/// (the disk program store or `/bin/NAME`), not another file with the same base name.
pub fn program_is(caller: u32, name: &[u8]) -> bool { program_name(caller, |n| n == name) == Some(true) }
/// `f` of the NAME a live system program run in row `caller` was bound to (`program_is`).
pub fn program_name<R>(caller: u32, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    let b = unsafe { (*core::ptr::addr_of!(BINDINGS))[program_index(caller)?] }?;
    (program_live(caller, b.task) && b.system).then_some(())?;
    b.root[..b.len].strip_prefix(sex_pdx::program_store::DATA).map(f)
}
/// Files' own small files (settings): read whole, at most `out.len()` bytes.
pub fn read_own(path: &[u8], out: &mut [u8]) -> Option<usize> {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return None };
    let st = fs.open(path).ok()?;
    let mut n = 0;
    while n < out.len() {
        match fs.read(st.id, n as u64, &mut out[n..]) { Ok(0) => break, Ok(got) => n += got, Err(_) => return None }
    }
    Some(n)
}
/// Replaces Files' own file `path` (its folder is made if missing) and commits at once.
pub fn replace_own(path: &[u8], data: &[u8]) -> bool {
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if matches!(state, State::Untried) { *state = bring_up(); }
    let State::Ready(fs) = state else { return false };
    // Writes waiting for other clients commit first, so a failure here undoes only ours.
    if writes_pending() { commit_writes(fs); }
    let folder = &path[..path.iter().rposition(|b| *b == b'/').unwrap_or(0)];
    let done = (|| -> Result<(), Error> {
        if !folder.is_empty() && fs.open(folder).is_err() { fs.mkdir(folder, 0)?; }
        let id = match fs.open(path) { Ok(st) => st.id, Err(_) => fs.create(path, 0)? };
        image_cache::invalidate_path(path);
        fs.truncate(id, 0, 0)?;
        let mut at = 0;
        while at < data.len() { at += fs.write(id, at as u64, &data[at..], 0)?; }
        fs.commit()
    })();
    if let Err(e) = done { let _ = fs.rollback(); forget_stats(None); sex_pdx::serial_record!("[files.own.write.failed] error={:?}", e); }
    done.is_ok()
}

/// The size of Files' own file `path` (keychain sealing works in pieces).
pub fn own_size(path: &[u8]) -> Option<u64> {
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return None };
    fs.open(path).ok().filter(|st| st.kind == Kind::File).map(|st| st.size)
}
/// Reads up to `out.len()` bytes of Files' own file `path` from `at`.
pub fn read_own_at(path: &[u8], at: u64, out: &mut [u8]) -> Option<usize> {
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return None };
    let st = fs.open(path).ok()?;
    let mut n = 0;
    while n < out.len() {
        match fs.read(st.id, at + n as u64, &mut out[n..]) { Ok(0) => break, Ok(got) => n += got, Err(_) => return None }
    }
    Some(n)
}
/// Writes `data` into Files' own file `path` at `at` and commits; at 0 the file is made
/// (with its folder) or emptied first.
pub fn write_own_at(path: &[u8], at: u64, data: &[u8]) -> bool {
    if at == 0 { return replace_own(path, data); }
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return false };
    if writes_pending() { commit_writes(fs); }
    let done = (|| -> Result<(), Error> {
        let st = fs.open(path)?;
        if st.size != at { return Err(Error::Stale); }
        image_cache::invalidate_path(path);
        let mut k = 0;
        while k < data.len() { k += fs.write(st.id, at + k as u64, &data[k..], 0)?; }
        fs.commit()
    })();
    if done.is_err() { let _ = fs.rollback(); forget_stats(None); }
    done.is_ok()
}
/// Removes Files' own file `path`, if there.
pub fn remove_own(path: &[u8]) {
    let State::Ready(fs) = (unsafe { &mut *core::ptr::addr_of_mut!(STATE) }) else { return };
    if writes_pending() { commit_writes(fs); }
    image_cache::invalidate_path(path);
    if fs.remove_path(path).and_then(|_| fs.commit()).is_err() { let _ = fs.rollback(); }
    forget_stats(None);
}

/// Descriptive identity from Files' exact current run binding, never request text.
/// Called only for authenticated Shell requests on its held Files route.
pub fn autofill_identity(subject:sex_pdx::autofill::Subject,part:usize)->u64{
    let mut bytes=[0u8;3];
    if part<6 {if let Some(index)=program_index(subject.pd){let bindings=unsafe{&*core::ptr::addr_of!(BINDINGS)};if let Some(b)=bindings[index].filter(|b|b.task==subject.task){
        let prefix=sex_pdx::program_store::DATA.len();let name=&b.root[prefix..b.len];
        if name.len()<=16 {for (i,out) in bytes.iter_mut().enumerate(){if let Some(v)=name.get(part*3+i){*out=*v;}}}
    }}}
    sex_pdx::autofill::identity_reply(subject.task,part,bytes)
}

/// Stop ambient authority and retained old-run acknowledgments before the row's
/// whole shared region is erased. Called by the sole policy dispatcher turn.
pub fn quarantine_program(target:u32)->bool {
    let Some(index)=program_index(target) else{return false};
    unsafe {
        PENDING_BINDINGS &= !(1 << index);
        (*binding_page(index)).wipe();
        let bindings=&mut *core::ptr::addr_of_mut!(BINDINGS);
        if let Some(binding)=bindings[index].as_mut(){wipe_restricted_bytes(&mut binding.root);wipe_restricted_bytes(&mut binding.args);wipe_restricted_bytes(&mut binding.picked);binding.task=0;binding.len=0;binding.args_len=0;binding.picked_len=0;}
        bindings[index]=None;
        let picks=&mut *core::ptr::addr_of_mut!(PICKS);
        if let Some(pick)=picks[index].as_mut(){wipe_restricted_bytes(&mut pick.hint);pick.hint_len=0;pick.ticket=0;pick.answer=Answer::Cancelled;}
        picks[index]=None;
        let offers=&mut *core::ptr::addr_of_mut!(OFFERS);
        if let Some((_,data,n))=offers[index].as_mut(){wipe_restricted_bytes(data);*n=0;}
        offers[index]=None;
        (*core::ptr::addr_of_mut!(REPLIES)).forget(target);
        if PREPARED_OWNER.is_some_and(|owner|owner.target==target)||PREPARED_LAUNCHER.1==Some(index){
            let prepared=&mut *core::ptr::addr_of_mut!(PREPARED);
            wipe_restricted_bytes(&mut prepared.0);prepared.1=0;
            let args=&mut *core::ptr::addr_of_mut!(PREPARED_ARGS);
            wipe_restricted_bytes(&mut args.0);args.1=0;PREPARED_LAUNCHER=(None,None);PREPARED_OWNER=None;
        }
        READ_IO[w::PROGRAM_INDEX_BASE+index]=w::ReadIoStats::ZERO;
    }
    crate::keychain_store::retire(target);
    crate::vfs::retire_app_subject(target);
    true
}

fn wipe_restricted_bytes(bytes:&mut [u8]) {
    for byte in bytes{unsafe{core::ptr::write_volatile(byte,0)}}
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Restricted snapshots receive only paths the exact active parent main task
/// holds. Keep this separate from legacy PREPARE and relay/ticket ownership.
pub fn restricted_path(parent:sex_pdx::restricted_helper::Subject,token:&[u8],out:&mut [u8;w::PATH_BYTES])->Option<usize>{
    let index=program_index(parent.pd)?;
    let bindings=unsafe{&*core::ptr::addr_of!(BINDINGS)};
    let binding=bindings[index].as_ref()?;
    if binding.task!=parent.task||!program_live(parent.pd,parent.task){return None}
    if !token.starts_with(b"@/")||!crate::restricted_storage::canonical(&token[1..]){return None}
    let n=confine(binding,token,out)?;
    if crate::volumes::owns(&out[..n])||crate::home::owns(&out[..n]){return None}
    Some(n)
}
pub fn restricted_storage<T>(action:impl FnOnce(&mut Fs<'static,Disk>)->Result<T,crate::restricted_job::Error>)->Result<T,crate::restricted_job::Error>{
    let state=unsafe{&mut *core::ptr::addr_of_mut!(STATE)};
    let State::Ready(fs)=state else{return Err(crate::restricted_job::Error::Io)};
    // Commit prior clients before creating a private publication transaction.
    fs.commit().map_err(|_|crate::restricted_job::Error::Io)?;
    unsafe{UNCOMMITTED=0;}
    action(fs)
}
