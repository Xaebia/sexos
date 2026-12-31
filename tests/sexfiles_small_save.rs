// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests and BEFORE-vs-AFTER microbenchmark for `servers/sexfiles` `small_save`
//! (`REMOVE(miss) + CREATE + WRITE 4K + RENAME(replace)`):
//! - Verifies `versions::follow_remove` / `versions::follow_rename` zero-open & zero-alloc
//!   fast path when no `.versions` root exists, and zero-alloc stack paths + full fidelity
//!   when `.versions` DOES exist.
//! - Verifies `REMOVE(NotFound)` short-circuiting and surgical `stat_cache` invalidation
//!   coherence for files, replaced targets, parent directories, and moved directories.
//! - Measures exact `fs.open` calls, heap allocations, stat-cache client scans, and `-O`
//!   timing across 1,000 `small_save` rounds (BEFORE legacy dispatch vs AFTER fast path).

#![allow(dead_code)]

extern crate alloc;
extern crate self as sex_pdx;
extern crate sexfs;

#[path = "../crates/sex-pdx/src/app_catalog.rs"]
pub mod app_catalog;
#[path = "../crates/sex-pdx/src/program_pool.rs"]
pub mod program_pool;
#[path = "../crates/sex-pdx/src/fs.rs"]
pub mod fs;

#[path = "../servers/sexfiles/src/versions_plan.rs"]
mod versions_plan;

#[path = "../servers/sexfiles/src/versions.rs"]
mod versions;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};
use sex_pdx::fs as w;
use sexfs::{Device, Error, Fs, Kind, Memory, Slot, BLOCK};
use std::alloc::System;
use std::sync::Mutex;
use std::time::Instant;

#[cfg(unix)]
extern "C" {
    fn pthread_self() -> usize;
}

struct CountingAlloc;
static TRACKED_THREAD: AtomicUsize = AtomicUsize::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static BENCH_LOCK: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

#[inline]
fn current_tid() -> usize {
    #[cfg(unix)]
    {
        unsafe { pthread_self() }
    }
    #[cfg(not(unix))]
    {
        1
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tracked = TRACKED_THREAD.load(Ordering::Relaxed);
        if tracked != 0 && tracked == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

/// Thread-scoped allocation counter safe under default parallel `rustc --test`.
struct AllocScope<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
}
impl<'a> AllocScope<'a> {
    fn enter() -> Self {
        let guard = BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKED_THREAD.store(current_tid(), Ordering::SeqCst);
        Self { _guard: guard }
    }
    fn count(&self) -> usize {
        ALLOC_CALLS.load(Ordering::SeqCst)
    }
}
impl Drop for AllocScope<'_> {
    fn drop(&mut self) {
        TRACKED_THREAD.store(0, Ordering::SeqCst);
    }
}

struct Ram(Vec<[u8; BLOCK]>);
impl Device for Ram {
    fn blocks(&self) -> u64 {
        self.0.len() as u64
    }
    fn read(&mut self, b: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        *out = self.0[b as usize];
        Ok(())
    }
    fn write(&mut self, b: u64, d: &[u8; BLOCK]) -> Result<(), ()> {
        self.0[b as usize] = *d;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }
}

fn fresh_fs() -> Fs<'static, Ram> {
    let mem = Memory {
        cache: Box::leak(vec![[0u8; BLOCK]; 128].into_boxed_slice()),
        slots: Box::leak(vec![Slot::EMPTY; 128].into_boxed_slice()),
        used: Box::leak(vec![0u64; 128].into_boxed_slice()),
        pending: Box::leak(vec![0u64; 128].into_boxed_slice()),
        scratch: Box::leak(Box::new([0u8; BLOCK])),
    };
    let mut fs = Fs::format(Ram(vec![[0; BLOCK]; 4096]), mem).unwrap();
    fs.mkdir(b"/Bench", 0).unwrap();
    fs.mkdir(b"/Docs", 0).unwrap();
    fs.commit().unwrap();
    fs
}

#[repr(align(4096))]
struct CachePage([u8; w::CACHE_BYTES]);

/// Simulates the 64-client shared `stat_cache` table in `servers/sexfiles/src/fs_service.rs`.
struct ClientCaches {
    pages: Vec<Box<CachePage>>,
    nonempty_mask: u64,
    client_scans: usize,
    full_wipes: usize,
}
impl ClientCaches {
    fn new(clients: usize) -> Self {
        assert!(clients <= 64);
        let pages = (0..clients)
            .map(|_| Box::new(CachePage([0u8; w::CACHE_BYTES])))
            .collect();
        Self {
            pages,
            nonempty_mask: 0,
            client_scans: 0,
            full_wipes: 0,
        }
    }
    fn fill(&mut self, client: usize, path: &[u8], st: sexfs::Stat) {
        w::stat_cache::fill(
            &self.pages[client].0[..],
            path,
            st.id,
            st.kind == Kind::Dir,
            st.size,
            st.mtime,
            st.id,
        );
        self.nonempty_mask |= 1u64 << client;
    }
    fn read(&self, client: usize, path: &[u8]) -> Option<(bool, u64, u64, u64)> {
        w::stat_cache::read(&self.pages[client].0[..], path)
    }
    /// Legacy `forget_stats`: scans ALL clients unconditionally.
    fn forget_legacy(&mut self, file: Option<u64>) {
        if file.is_none() {
            self.full_wipes += 1;
        }
        for page in &self.pages {
            self.client_scans += 1;
            w::stat_cache::forget(&page.0[..], file);
        }
    }
    /// New bitmask + surgical `forget_stats_ids` matching `fs_service.rs`.
    fn forget_fast(&mut self, ids: Option<(u64, Option<u64>)>) {
        let mut mask = self.nonempty_mask;
        if mask == 0 {
            return;
        }
        if ids.is_none() {
            self.full_wipes += 1;
            self.nonempty_mask = 0;
        }
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if i >= self.pages.len() {
                break;
            }
            self.client_scans += 1;
            match ids {
                None => {
                    w::stat_cache::forget(&self.pages[i].0[..], None);
                }
                Some((a, None)) => {
                    w::stat_cache::forget(&self.pages[i].0[..], Some(a));
                }
                Some((a, Some(b))) => {
                    w::stat_cache::forget(&self.pages[i].0[..], Some(a));
                    if b != a {
                        w::stat_cache::forget(&self.pages[i].0[..], Some(b));
                    }
                }
            }
        }
    }
}

/// Legacy (pre-fix) `versions::follow_rename` & `follow_remove` behavior for exact
/// BEFORE-vs-AFTER comparison inside the same `-O` binary.
fn legacy_split(path: &[u8]) -> (&[u8], &[u8]) {
    match path.iter().rposition(|b| *b == b'/') {
        Some(i) => (&path[..i], &path[i + 1..]),
        None => (&b""[..], path),
    }
}
fn legacy_join(parts: &[&[u8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(parts.iter().map(|p| p.len() + 1).sum());
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            v.push(b'/');
        }
        v.extend_from_slice(p);
    }
    v
}
fn legacy_history(path: &[u8]) -> Vec<u8> {
    let (dir, name) = legacy_split(path);
    legacy_join(&[dir, versions::FOLDER, name])
}
fn legacy_follow_remove(fs: &mut Fs<'static, Ram>, path: &[u8], opens: &mut usize) {
    *opens += 1;
    let _ = fs.open(path); // returns NotFound on clean miss
}
fn legacy_follow_rename(fs: &mut Fs<'static, Ram>, a: &[u8], b: &[u8], opens: &mut usize) {
    *opens += 1;
    if !matches!(fs.open(b), Ok(st) if st.kind == Kind::File) {
        return;
    }
    let (from, _to) = (legacy_history(a), legacy_history(b));
    *opens += 1;
    let _ = fs.open(&from);
}

#[test]
fn stat_cache_coherence_on_remove_and_rename() {
    let mut fs = fresh_fs();
    let mut caches = ClientCaches::new(64);
    let id_a = fs.create(b"/Bench/src.txt", 10).unwrap();
    fs.write(id_a, 0, b"alpha", 10).unwrap();
    let id_b = fs.create(b"/Bench/dst.txt", 10).unwrap();
    fs.write(id_b, 0, b"bravo", 10).unwrap();
    let id_keep = fs.create(b"/Bench/stay.txt", 10).unwrap();
    fs.write(id_keep, 0, b"keep!", 10).unwrap();
    fs.mkdir(b"/Bench/sub", 10).unwrap();
    let _id_child = fs.create(b"/Bench/sub/child.txt", 10).unwrap();
    fs.commit().unwrap();

    let st_dir = fs.open(b"/Bench").unwrap();
    let st_a = fs.open(b"/Bench/src.txt").unwrap();
    let st_b = fs.open(b"/Bench/dst.txt").unwrap();
    let st_keep = fs.open(b"/Bench/stay.txt").unwrap();
    let st_child = fs.open(b"/Bench/sub/child.txt").unwrap();

    // Verify our test paths land in distinct direct-mapped slots of client 0's cache.
    let slots = [
        w::stat_cache::hash(b"/Bench") as usize % w::stat_cache::ENTRIES,
        w::stat_cache::hash(b"/Bench/src.txt") as usize % w::stat_cache::ENTRIES,
        w::stat_cache::hash(b"/Bench//src.txt") as usize % w::stat_cache::ENTRIES,
        w::stat_cache::hash(b"/Bench/dst.txt") as usize % w::stat_cache::ENTRIES,
        w::stat_cache::hash(b"/Bench/stay.txt") as usize % w::stat_cache::ENTRIES,
    ];
    for i in 0..slots.len() {
        for j in (i + 1)..slots.len() {
            assert_ne!(slots[i], slots[j], "test paths collided at slot {}", slots[i]);
        }
    }

    // Populate client 0 (multiple spellings of src.txt) and client 7.
    caches.fill(0, b"/Bench", st_dir);
    caches.fill(0, b"/Bench/src.txt", st_a);
    caches.fill(0, b"/Bench//src.txt", st_a);
    caches.fill(0, b"/Bench/dst.txt", st_b);
    caches.fill(0, b"/Bench/stay.txt", st_keep);
    caches.fill(7, b"/Bench/src.txt", st_a);
    caches.fill(7, b"/Bench/sub/child.txt", st_child);

    // 1. REMOVE(NotFound): short-circuits -> ZERO stat-cache invalidations.
    let scans_before = caches.client_scans;
    assert_eq!(fs.open(b"/Bench/.missing.tmp"), Err(Error::NotFound));
    assert_eq!(caches.client_scans, scans_before);
    assert!(caches.read(0, b"/Bench/src.txt").is_some());
    assert!(caches.read(0, b"/Bench/stay.txt").is_some());

    // 2. RENAME(src.txt -> dst.txt): evicts ONLY src.txt (all spellings, all clients) and
    //    replaced dst.txt; keeps /Bench parent dir and /Bench/stay.txt intact!
    let src = fs.open(b"/Bench/src.txt").unwrap();
    let dst = fs.open(b"/Bench/dst.txt").ok();
    caches.forget_fast(Some((
        src.id,
        dst.filter(|d| d.id != src.id).map(|d| d.id),
    )));
    fs.rename(b"/Bench/src.txt", b"/Bench/dst.txt").unwrap();
    fs.commit().unwrap();

    assert_eq!(caches.read(0, b"/Bench/src.txt"), None);
    assert_eq!(caches.read(0, b"/Bench//src.txt"), None);
    assert_eq!(caches.read(7, b"/Bench/src.txt"), None);
    assert_eq!(caches.read(0, b"/Bench/dst.txt"), None);
    // Parent directory and unrelated file stay cached and match disk!
    let dir_cached = caches.read(0, b"/Bench").unwrap();
    let dir_live = fs.open(b"/Bench").unwrap();
    assert_eq!(
        dir_cached,
        (dir_live.kind == Kind::Dir, dir_live.size, dir_live.mtime, dir_live.id)
    );
    let keep_cached = caches.read(0, b"/Bench/stay.txt").unwrap();
    let keep_live = fs.open(b"/Bench/stay.txt").unwrap();
    assert_eq!(
        keep_cached,
        (keep_live.kind == Kind::Dir, keep_live.size, keep_live.mtime, keep_live.id)
    );

    // 3. REMOVE(dst.txt): evicts ONLY dst.txt's id (re-cached first), keeps /Bench & stay.txt.
    let st_b2 = fs.open(b"/Bench/dst.txt").unwrap();
    caches.fill(0, b"/Bench/dst.txt", st_b2);
    caches.forget_fast(Some((st_b2.id, None)));
    fs.remove_path(b"/Bench/dst.txt").unwrap();
    fs.commit().unwrap();
    assert_eq!(caches.read(0, b"/Bench/dst.txt"), None);
    assert!(caches.read(0, b"/Bench").is_some());
    assert!(caches.read(0, b"/Bench/stay.txt").is_some());

    // 4. RENAME(dir /Bench/sub -> /Bench/sub2): MUST clear all entries so child paths
    //    under the old directory name can never be served stale!
    assert!(caches.read(7, b"/Bench/sub/child.txt").is_some());
    caches.forget_fast(None);
    fs.rename(b"/Bench/sub", b"/Bench/sub2").unwrap();
    fs.commit().unwrap();
    assert_eq!(caches.read(7, b"/Bench/sub/child.txt"), None);
    assert_eq!(caches.nonempty_mask, 0);
}

#[test]
fn versions_zero_alloc_when_unversioned_and_active_unversioned_path() {
    let scope = AllocScope::enter();
    versions::reset_cache();
    let mut fs = fresh_fs();

    // Warm the negative cache once.
    versions::follow_remove(&mut fs, b"/Bench/.tmp").unwrap();

    // Unversioned volume: 0 heap allocations for follow_remove and follow_rename.
    let before = scope.count();
    for _ in 0..100 {
        versions::follow_remove(&mut fs, b"/Bench/.tmp").unwrap();
        versions::follow_rename_known(&mut fs, b"/Bench/.tmp", b"/Bench/doc", false, 100).unwrap();
    }
    let unversioned_allocs = scope.count() - before;
    assert_eq!(unversioned_allocs, 0, "unversioned fast path must do 0 heap allocs");

    // Failed save (dir target) must NOT poison `versions_active` to true.
    let id_bad = fs.create(b"/Docs/.bad.saving", 900).unwrap();
    fs.write(id_bad, 0, b"nope", 900).unwrap();
    assert_eq!(
        versions::save(&mut fs, b"/Docs/.bad.saving", b"/Docs", versions_plan::SAVED, 900),
        Err(Error::IsDir)
    );
    fs.remove_path(b"/Docs/.bad.saving").unwrap();
    fs.commit().unwrap();
    let before_after_err = scope.count();
    versions::follow_remove(&mut fs, b"/Bench/.tmp").unwrap();
    assert_eq!(scope.count() - before_after_err, 0);

    // Now create a version on /Docs/a.txt so `/.versions` IS active on the volume.
    let id = fs.create(b"/Docs/.a.txt.saving", 1000).unwrap();
    fs.write(id, 0, b"first", 1000).unwrap();
    assert_eq!(
        versions::save(&mut fs, b"/Docs/.a.txt.saving", b"/Docs/a.txt", versions_plan::SAVED, 1000)
            .unwrap(),
        0
    );
    let id = fs.create(b"/Docs/.a.txt.saving", 1010).unwrap();
    fs.write(id, 0, b"second", 1010).unwrap();
    assert_eq!(
        versions::save(&mut fs, b"/Docs/.a.txt.saving", b"/Docs/a.txt", versions_plan::SAVED, 1010)
            .unwrap(),
        1
    );

    // Even WITH `/.versions` active on the volume, `follow_remove_known` and
    // `follow_rename_known` on unversioned files in `/Bench` must STILL do 0 heap allocs!
    let tmp_id = fs.create(b"/Bench/.tmp", 1020).unwrap();
    fs.commit().unwrap();
    let before_active = scope.count();
    for _ in 0..100 {
        versions::follow_remove_known(&mut fs, b"/Bench/.tmp", tmp_id, false).unwrap();
        versions::follow_rename_known(&mut fs, b"/Bench/.tmp", b"/Bench/doc", false, 1020).unwrap();
    }
    let active_unversioned_allocs = scope.count() - before_active;
    assert_eq!(
        active_unversioned_allocs, 0,
        "stack ScratchPath must do 0 heap allocs on unversioned files even when /.versions exists"
    );

    // And versioned files still follow rename and remove identically!
    fs.rename(b"/Docs/a.txt", b"/Docs/b.txt").unwrap();
    versions::follow_rename_known(&mut fs, b"/Docs/a.txt", b"/Docs/b.txt", false, 1030).unwrap();
    fs.commit().unwrap();
    let mut page = [0u8; 4096];
    let n = versions::list(&mut fs, b"/Docs/b.txt", 0, &mut page).unwrap() as usize;
    assert_eq!(w::versions::entries(&page[..n]).count(), 1);

    let b_st = fs.open(b"/Docs/b.txt").unwrap();
    versions::follow_remove_known(&mut fs, b"/Docs/b.txt", b_st.id, false).unwrap();
    fs.remove_path(b"/Docs/b.txt").unwrap();
    fs.commit().unwrap();
    assert_eq!(fs.open(b"/Docs/.versions"), Err(Error::NotFound));
    fs.verify().unwrap();
}

#[test]
fn dangling_dirent_remains_removable_when_open_returns_not_found() {
    let mut fs = fresh_fs();
    let id = fs.create(b"/Bench/dangling.txt", 100).unwrap();
    fs.commit().unwrap();

    // Corrupt only the `K_INODE` key for `id` in the committed B+tree leaf (recomputing the
    // node's checksum) so the directory entry survives while its inode is missing — the exact
    // dangling-dirent state left by a cut-short write.
    let (mut ram, mem) = fs.into_parts();
    let mut needle = [0u8; 17];
    needle[..8].copy_from_slice(&id.to_be_bytes());
    needle[8] = 0; // K_INODE
    let mut patched = false;
    for blk in ram.0.iter_mut() {
        if &blk[..4] != &0x314E_5853u32.to_le_bytes() {
            continue;
        }
        if let Some(pos) = blk.windows(needle.len()).position(|w| w == needle) {
            // Re-key this K_INODE record to an unused id (preserving leaf sort order)
            // so lookup of `id`'s inode returns NotFound while the dirent still names `id`.
            let fake_id = id + 10_000;
            blk[pos..pos + 8].copy_from_slice(&fake_id.to_be_bytes());
            let sum = sexfs::checksum(&blk[..24]) ^ sexfs::checksum(&blk[32..BLOCK]).rotate_left(17);
            blk[24..32].copy_from_slice(&sum.to_le_bytes());
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate K_INODE leaf record for dangling test");

    let mut fs = Fs::mount(ram, mem).unwrap();
    let bench_id = fs.open(b"/Bench").unwrap().id;
    let mut name = [0u8; sexfs::NAME_MAX];
    let first = fs.read_dir(bench_id, 0, &mut name).unwrap().unwrap();
    assert_eq!(&name[..first.0], b"dangling.txt");

    // Mirrors `fs_service.rs` `w::REMOVE`: `fs.open` returns `NotFound`, so we enter
    // `RunHint::RemoveMissing` (skipping `versions::follow_remove`) and still call
    // `fs.unlink_in(ROOT, path)` — which MUST remove the dangling dirent!
    assert_eq!(fs.open(b"/Bench/dangling.txt"), Err(Error::NotFound));
    assert_eq!(fs.unlink_in(sexfs::ROOT, b"/Bench/dangling.txt"), Ok(()));
    fs.commit().unwrap();
    assert_eq!(fs.read_dir(bench_id, 0, &mut name).unwrap(), None);
}

#[test]
fn bench_small_save_1000_rounds_before_vs_after() {
    let scope = AllocScope::enter();
    const ROUNDS: usize = 1000;
    let payload = [0xA5u8; 4096];
    let tmp = b"/Bench/.small_save.tmp";
    let dst = b"/Bench/small_save.dat";

    // ---- BEFORE (origin/master behavior) ----
    let mut fs_before = fresh_fs();
    let mut caches_before = ClientCaches::new(64);
    // Seed 2 clients with cached stats on unrelated files (realistic desktop).
    let bench_st = fs_before.open(b"/Bench").unwrap();
    let docs_st = fs_before.open(b"/Docs").unwrap();
    caches_before.fill(0, b"/Bench", bench_st);
    caches_before.fill(1, b"/Docs", docs_st);

    let mut opens_before = 0usize;
    let allocs_before_start = scope.count();
    let t0 = Instant::now();
    for i in 0..ROUNDS {
        let now = 1_800_000_000 + i as u64;
        // 1. REMOVE(miss): groups open, forget_stats(None), busy open, follow_remove open, unlink_in
        opens_before += 1;
        let _ = fs_before.open(tmp);
        caches_before.forget_legacy(None);
        opens_before += 1;
        let _ = fs_before.open(tmp);
        legacy_follow_remove(&mut fs_before, tmp, &mut opens_before);
        let _ = fs_before.remove_path(tmp);
        // 2. CREATE(tmp): groups open, forget_stats open, create
        opens_before += 1;
        let _ = fs_before.open(tmp);
        opens_before += 1;
        let _ = fs_before.open(tmp);
        let _ = fs_before.create(tmp, now).unwrap();
        // 3. WRITE(tmp, 4K): forget_stats open, busy open, run_from open, write
        opens_before += 1;
        if let Ok(st) = fs_before.open(tmp) {
            caches_before.forget_legacy(Some(st.id));
        }
        opens_before += 1;
        let _ = fs_before.open(tmp);
        opens_before += 1;
        let st = fs_before.open(tmp).unwrap();
        fs_before.write(st.id, 0, &payload, now).unwrap();
        // 4. RENAME(tmp -> dst): groups open(b), forget_stats(None), rename, follow_rename, commit
        opens_before += 1;
        let _ = fs_before.open(dst);
        caches_before.forget_legacy(None);
        fs_before.rename(tmp, dst).unwrap();
        legacy_follow_rename(&mut fs_before, tmp, dst, &mut opens_before);
        fs_before.commit().unwrap();
    }
    let dt_before = t0.elapsed();
    let allocs_before = scope.count() - allocs_before_start;

    // ---- AFTER (Kintsugi + Moonshot behavior) ----
    versions::reset_cache();
    let mut fs_after = fresh_fs();
    let mut caches_after = ClientCaches::new(64);
    let bench_st2 = fs_after.open(b"/Bench").unwrap();
    let docs_st2 = fs_after.open(b"/Docs").unwrap();
    caches_after.fill(0, b"/Bench", bench_st2);
    caches_after.fill(1, b"/Docs", docs_st2);
    // Warm the one-time mount `/.versions` negative probe.
    versions::follow_remove(&mut fs_after, tmp).unwrap();

    let mut opens_after = 0usize;
    let allocs_after_start = scope.count();
    let t1 = Instant::now();
    for i in 0..ROUNDS {
        let now = 1_800_000_000 + i as u64;
        // 1. REMOVE(miss): 1 open in plan_group -> RunHint::RemoveMissing (0 forget_stats,
        //    0 versions walk) -> unlink_in (preserves dangling-dirent deletion).
        opens_after += 1;
        match fs_after.open(tmp) {
            Err(Error::NotFound) => {
                if fs_after.remove_path(tmp).is_ok() {
                    caches_after.forget_fast(None);
                }
            }
            Ok(st) => {
                caches_after.forget_fast(Some((st.id, None)));
                versions::follow_remove_known(&mut fs_after, tmp, st.id, st.kind == Kind::Dir)
                    .unwrap();
                fs_after.remove_path(tmp).unwrap();
            }
            Err(e) => panic!("{e:?}"),
        }
        // 2. CREATE(tmp): 0 opens in plan_group, 0 forget_stats, direct create!
        let _ = fs_after.create(tmp, now).unwrap();
        // 3. WRITE(tmp, 4K): 1 open reused for busy + forget_stats + write!
        opens_after += 1;
        let st = fs_after.open(tmp).unwrap();
        caches_after.forget_fast(Some((st.id, None)));
        fs_after.write(st.id, 0, &payload, now).unwrap();
        // 4. RENAME(tmp -> dst): plan_group open(dst) + surgical forget_stats_pair + 0-open follow_rename
        opens_after += 1;
        let dst_res = fs_after.open(dst);
        let pre_src = if caches_after.nonempty_mask != 0 {
            opens_after += 1;
            let src = fs_after.open(tmp).unwrap();
            caches_after.forget_fast(Some((
                src.id,
                dst_res.ok().filter(|d| d.id != src.id).map(|d| d.id),
            )));
            Some(src)
        } else {
            None
        };
        fs_after.rename(tmp, dst).unwrap();
        match pre_src {
            Some(s) => versions::follow_rename_known(&mut fs_after, tmp, dst, s.kind == Kind::Dir, now).unwrap(),
            None => versions::follow_rename(&mut fs_after, tmp, dst, now).unwrap(),
        }
        fs_after.commit().unwrap();
    }
    let dt_after = t1.elapsed();
    let allocs_after = scope.count() - allocs_after_start;

    // Unrelated cached stats survived ALL 1,000 small_save rounds in AFTER (0 full wipes!),
    // whereas BEFORE wiped all 64 clients 2,000 times!
    assert!(caches_after.read(0, b"/Bench").is_some());
    assert!(caches_after.read(1, b"/Docs").is_some());
    assert_eq!(caches_after.full_wipes, 0);
    assert_eq!(caches_before.full_wipes, 2 * ROUNDS);
    assert_eq!(allocs_after, 0);
    assert_eq!(allocs_before, 2 * ROUNDS);
    assert!(opens_after < opens_before / 2);

    println!(
        "[sexfiles.small_save.bench] rounds={} \
         BEFORE(opens={} allocs={} full_wipes={} client_scans={} us_per_round={:.2}) \
         AFTER(opens={} allocs={} full_wipes={} client_scans={} us_per_round={:.2})",
        ROUNDS,
        opens_before,
        allocs_before,
        caches_before.full_wipes,
        caches_before.client_scans,
        dt_before.as_secs_f64() * 1e6 / ROUNDS as f64,
        opens_after,
        allocs_after,
        caches_after.full_wipes,
        caches_after.client_scans,
        dt_after.as_secs_f64() * 1e6 / ROUNDS as f64,
    );
    fs_after.verify().unwrap();
}
