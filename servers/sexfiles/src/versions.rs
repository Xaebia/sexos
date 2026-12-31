// SPDX-License-Identifier: GPL-3.0-only
//! Revision history: the versions Files keeps of each document, beside it in
//! `DIR/.versions/NAME/<stamp>-<kind>` (names and rules in `versions_plan`).
//!
//! A version is the very file a save replaced: `sex_app::files::save_document` writes
//! `.NAME.saving` and asks for SAVE_VERSION, which renames it over `NAME` with
//! `sexfs::Fs::rename_keeping`, so the old file moves into the history in the same
//! commit. Nothing is copied. Only document saves ask for this; every other write
//! (settings, caches, resume points) replaces its file as before and keeps nothing.
//!
//! `.versions` is Files' own: listings leave it out and programs cannot name it (see
//! `confine`). A program reaches a document's versions only through VERSIONS,
//! VERSION_READ and VERSION_SET on the document's own path, so a grant on the
//! document is a grant on its history. A history follows its document through a
//! rename or move and goes when the document is removed; a folder takes its histories
//! along when it moves. Volumes under /media keep none.
use crate::versions_plan as plan;
use alloc::vec::Vec;
use sex_pdx::fs as w;
use sexfs::{Device, Error, Fs, Kind};

pub const FOLDER: &[u8] = b".versions";
const ROOT_SHELF: &[u8] = b"/.versions";
const STACK_PATH: usize = w::PATH_BYTES + FOLDER.len() + sexfs::NAME_MAX + 4;
const ROOT_CACHE_SLOTS: usize = 4;
type R<T> = Result<T, Error>;

#[derive(Clone, Copy)]
struct RootCacheSlot {
    fs_ptr: usize,
    total_blocks: u64,
    last_gen: u64,
    present: bool,
    used: bool,
}
impl RootCacheSlot {
    const EMPTY: Self = Self { fs_ptr: 0, total_blocks: 0, last_gen: 0, present: false, used: false };
}

#[cfg(not(test))]
static mut ROOT_CACHE: [RootCacheSlot; ROOT_CACHE_SLOTS] = [RootCacheSlot::EMPTY; ROOT_CACHE_SLOTS];
#[cfg(not(test))]
fn with_root_cache<T>(f: impl FnOnce(&mut [RootCacheSlot; ROOT_CACHE_SLOTS]) -> T) -> T {
    f(unsafe { &mut *core::ptr::addr_of_mut!(ROOT_CACHE) })
}
#[cfg(test)]
std::thread_local! {
    static ROOT_CACHE: core::cell::RefCell<[RootCacheSlot; ROOT_CACHE_SLOTS]> =
        const { core::cell::RefCell::new([RootCacheSlot::EMPTY; ROOT_CACHE_SLOTS]) };
}
#[cfg(test)]
fn with_root_cache<T>(f: impl FnOnce(&mut [RootCacheSlot; ROOT_CACHE_SLOTS]) -> T) -> T {
    ROOT_CACHE.with(|c| f(&mut c.borrow_mut()))
}

/// Drops cached per-volume `/.versions` existence state (call on mount/remount/rollback).
pub fn reset_cache() {
    with_root_cache(|slots| *slots = [RootCacheSlot::EMPTY; ROOT_CACHE_SLOTS]);
}

#[inline]
fn fs_key<D: Device>(fs: &Fs<'static, D>) -> (usize, u64, u64) {
    let st = fs.statfs();
    (fs as *const _ as usize, st.total, st.generation)
}

fn store_root_cache(ptr: usize, total: u64, gen: u64, present: bool) {
    with_root_cache(|slots| {
        if let Some(s) = slots.iter_mut().find(|s| s.used && s.fs_ptr == ptr) {
            *s = RootCacheSlot { fs_ptr: ptr, total_blocks: total, last_gen: gen, present, used: true };
            return;
        }
        if let Some(s) = slots.iter_mut().find(|s| !s.used) {
            *s = RootCacheSlot { fs_ptr: ptr, total_blocks: total, last_gen: gen, present, used: true };
            return;
        }
        slots.rotate_left(1);
        slots[ROOT_CACHE_SLOTS - 1] = RootCacheSlot { fs_ptr: ptr, total_blocks: total, last_gen: gen, present, used: true };
    });
}

fn mark_active<D: Device>(fs: &Fs<'static, D>) {
    let (ptr, total, gen) = fs_key(fs);
    store_root_cache(ptr, total, gen, true);
}

/// Fast authoritative check: true if `/.versions` exists on this volume (created on the
/// first kept version alongside `/.versions/.index`), false if no versions have ever been
/// saved on it. Zero `fs.open` calls and zero heap allocations on steady-state misses.
fn versions_active<D: Device>(fs: &mut Fs<'static, D>) -> R<bool> {
    let (ptr, total, gen) = fs_key(fs);
    let cached = with_root_cache(|slots| {
        for s in slots.iter_mut() {
            if s.used && s.fs_ptr == ptr && s.total_blocks == total {
                if gen >= s.last_gen {
                    s.last_gen = gen;
                    return Some(s.present);
                }
                s.used = false;
                return None;
            }
        }
        None
    });
    if let Some(present) = cached {
        return Ok(present);
    }
    let present = is_dir(fs, ROOT_SHELF)? == Some(true);
    store_root_cache(ptr, total, gen, present);
    Ok(present)
}

fn split(path: &[u8]) -> (&[u8], &[u8]) {
    match path.iter().rposition(|b| *b == b'/') { Some(i) => (&path[..i], &path[i + 1..]), None => (&b""[..], path) }
}
fn join(parts: &[&[u8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(parts.iter().map(|p| p.len() + 1).sum());
    for (i, p) in parts.iter().enumerate() { if i > 0 { v.push(b'/'); } v.extend_from_slice(p); }
    v
}
/// Stack-backed path builder for hot `.versions` lookups: zero heap allocations for all
/// standard SexOS paths (up to `STACK_PATH` bytes), with automatic `Vec` fallback.
enum ScratchPath {
    Stack([u8; STACK_PATH], usize),
    Heap(Vec<u8>),
}
impl ScratchPath {
    fn join(parts: &[&[u8]]) -> Self {
        let len = parts.iter().map(|p| p.len()).sum::<usize>() + parts.len().saturating_sub(1);
        if len <= STACK_PATH {
            let mut buf = [0u8; STACK_PATH];
            let mut at = 0;
            for (i, p) in parts.iter().enumerate() {
                if i > 0 { buf[at] = b'/'; at += 1; }
                buf[at..at + p.len()].copy_from_slice(p);
                at += p.len();
            }
            Self::Stack(buf, len)
        } else {
            Self::Heap(join(parts))
        }
    }
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self { Self::Stack(buf, len) => &buf[..*len], Self::Heap(v) => v.as_slice() }
    }
}
/// `DIR/.versions` on the stack.
fn shelf_scratch(path: &[u8]) -> ScratchPath { ScratchPath::join(&[split(path).0, FOLDER]) }
/// `DIR/.versions/NAME` on the stack.
fn history_scratch(path: &[u8]) -> ScratchPath { let (dir, name) = split(path); ScratchPath::join(&[dir, FOLDER, name]) }
/// `DIR/.versions/NAME`
#[allow(dead_code)]
pub fn history(path: &[u8]) -> Vec<u8> { let (dir, name) = split(path); join(&[dir, FOLDER, name]) }
/// Whether a path names anything inside a history (only Files may).
pub fn inside(path: &[u8]) -> bool { path.split(|b| *b == b'/').any(|p| p == FOLDER) }

fn is_dir<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<Option<bool>> {
    match fs.open(path) { Ok(st) => Ok(Some(st.kind == Kind::Dir)), Err(Error::NotFound) => Ok(None), Err(e) => Err(e) }
}
fn dir_is_empty<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<Option<bool>> {
    let st = match fs.open(path) {
        Ok(st) if st.kind == Kind::Dir => st,
        Ok(_) | Err(Error::NotFound) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut name = [0u8; sexfs::NAME_MAX];
    Ok(Some(fs.read_dir(st.id, 0, &mut name)?.is_none()))
}
fn ensure_dir<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], now: u64) -> R<()> {
    match is_dir(fs, path)? { Some(true) => Ok(()), Some(false) => Err(Error::NotDir), None => fs.mkdir(path, now).map(|_| ()) }
}
/// Every entry of a folder: (name, is folder, size).
fn entries<D: Device>(fs: &mut Fs<'static, D>, dir: &[u8]) -> R<Vec<(Vec<u8>, bool, u64)>> {
    let id = fs.open(dir)?.id;
    let (mut cursor, mut name, mut out) = (0, [0u8; sexfs::NAME_MAX], Vec::new());
    while let Some((len, kind, child, after)) = fs.read_dir(id, cursor, &mut name)? {
        let size = if kind == Kind::File { fs.stat(child).map(|s| s.size).unwrap_or(0) } else { 0 };
        out.push((name[..len].to_vec(), kind == Kind::Dir, size));
        cursor = after;
    }
    Ok(out)
}
/// A history's versions, oldest first: (stamp, kind, name, size).
fn versions<D: Device>(fs: &mut Fs<'static, D>, hist: &[u8]) -> R<Vec<(u64, u8, Vec<u8>, u64)>> {
    if is_dir(fs, hist)? != Some(true) { return Ok(Vec::new()); }
    let mut v: Vec<_> = entries(fs, hist)?.into_iter()
        .filter(|(_, dir, _)| !dir)
        .filter_map(|(name, _, size)| plan::parse(&name).map(|(stamp, kind)| (stamp, kind, name, size)))
        .collect();
    v.sort_by(|a, b| (a.0, &a.2).cmp(&(b.0, &b.2)));
    Ok(v)
}
/// A folder and everything in it (a history, or `.versions` with its histories).
fn remove_tree<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<()> {
    if is_dir(fs, path)? != Some(true) { return Ok(()); }
    for (name, dir, _) in entries(fs, path)? {
        let child = join(&[path, &name]);
        if dir { remove_tree(fs, &child)?; } else { fs.remove_path(&child)?; }
    }
    fs.remove_path(path)
}
/// A shelf with nothing left in it goes.
fn tidy_shelf<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<()> {
    let shelf = shelf_scratch(path);
    if dir_is_empty(fs, shelf.as_bytes())? == Some(true) { fs.remove_path(shelf.as_bytes())?; }
    Ok(())
}
/// A history or shelf with nothing left in it goes.
fn tidy<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<()> {
    let hist = history_scratch(path);
    if dir_is_empty(fs, hist.as_bytes())? == Some(true) { fs.remove_path(hist.as_bytes())?; }
    tidy_shelf(fs, path)
}
fn prune<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], now: u64) -> R<()> {
    let hist = history_scratch(path);
    let v = versions(fs, hist.as_bytes())?;
    let big = fs.open(path).map(|st| st.size > plan::BIG).unwrap_or(false);
    let marks: Vec<_> = v.iter().map(|(s, k, _, _)| (*s, *k)).collect();
    let mut drop = alloc::vec![false; marks.len()];
    plan::prune(now, &marks, big, &mut drop);
    for ((_, _, name, _), d) in v.iter().zip(drop) {
        if d { fs.remove_path(ScratchPath::join(&[hist.as_bytes(), name]).as_bytes())?; }
    }
    Ok(())
}

/// SAVE_VERSION: `from` (the saving name) over `to`, keeping what it replaces as a
/// version of `kind` when the rules say so. Commits. Returns 1 when a version was kept.
pub fn save<D: Device>(fs: &mut Fs<'static, D>, from: &[u8], to: &[u8], kind: u8, now: u64) -> R<u32> {
    if !plan::is_kind(kind) || inside(from) || inside(to) { return Err(Error::Name); }
    let old = match fs.open(to) { Ok(st) => Some(st), Err(Error::NotFound) => None, Err(e) => return Err(e) };
    let keep = match old {
        Some(st) if st.kind == Kind::Dir => return Err(Error::IsDir),
        Some(st) => {
            let newest = if versions_active(fs)? {
                versions(fs, history_scratch(to).as_bytes())?.last().map(|v| v.0)
            } else {
                None
            };
            plan::keeps(now, kind, newest, st.size)
        }
        None => false,
    };
    if !keep {
        fs.rename(from, to)?;
        fs.commit()?;
        return Ok(0);
    }
    let dst_shelf = shelf_scratch(to);
    ensure_dir(fs, dst_shelf.as_bytes(), now)?;
    let hist = history_scratch(to);
    ensure_dir(fs, hist.as_bytes(), now)?;
    let mut name = [0u8; plan::NAME_MAX];
    let mut n = 0u8;
    let keep_at = loop {
        let len = plan::name(now, kind, n, &mut name);
        let at = ScratchPath::join(&[hist.as_bytes(), &name[..len]]);
        match fs.open(at.as_bytes()) { Err(Error::NotFound) => break at, Ok(_) if n < 99 => n += 1, Ok(_) => return Err(Error::Exists), Err(e) => return Err(e) }
    };
    let kept = fs.rename_keeping(from, to, keep_at.as_bytes())?;
    if kept { share(fs, to, keep_at.as_bytes())?; }
    prune(fs, to, now)?;
    if kept {
        index_add(fs, hist.as_bytes(), now)?;
        if cap_due(fs) { cap(fs, now)?; }
    }
    fs.commit()?;
    Ok(kept as u32)
}

/// The new file and the version it replaced share every block that did not change, so
/// a kept version costs only what the save changed (sexfs format 2; format 1 shares
/// nothing and every version keeps its own blocks).
fn share<D: Device>(fs: &mut Fs<'static, D>, doc: &[u8], kept: &[u8]) -> R<()> {
    let (new, old) = (fs.open(doc)?.id, fs.open(kept)?.id);
    let mut buf = alloc::vec![0u8; 2 * sexfs::BLOCK];
    let shared = fs.share_unchanged(new, old, &mut buf)?;
    set_shared(shared);
    Ok(())
}
#[cfg(not(test))]
static mut SHARED: u64 = 0;
#[cfg(not(test))]
fn set_shared(blocks: u64) { unsafe { SHARED = blocks } }
/// Blocks the last kept version shares with the file that replaced it (for the log).
#[cfg(not(test))]
pub fn last_shared() -> u64 { unsafe { SHARED } }
// Tests run side by side, so each thread has its own count there.
#[cfg(test)]
std::thread_local! { static SHARED: core::cell::Cell<u64> = const { core::cell::Cell::new(0) }; }
#[cfg(test)]
fn set_shared(blocks: u64) { SHARED.set(blocks) }
#[cfg(test)]
pub fn last_shared() -> u64 { SHARED.get() }

/// VERSIONS: a page of `path`'s versions, newest first, from index `cursor`. The reply
/// holds the next cursor (0: no more) then entries of `w::versions::ENTRY_HEAD` bytes
/// (stamp, size, kind, name length) and the name.
pub fn list<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], cursor: u64, data: &mut [u8]) -> R<u32> {
    if is_dir(fs, path)?.ok_or(Error::NotFound)? { return Err(Error::IsDir); }
    if !versions_active(fs)? {
        data[..8].copy_from_slice(&0u64.to_le_bytes());
        return Ok(w::versions::LIST_HEAD as u32);
    }
    let hist = history_scratch(path);
    let v = versions(fs, hist.as_bytes())?;
    let (mut used, mut next) = (w::versions::LIST_HEAD, 0u64);
    for (i, (stamp, kind, name, size)) in v.iter().rev().enumerate().skip(cursor as usize) {
        let room = w::versions::ENTRY_HEAD + name.len();
        if used + room > data.len().min(w::versions::LIST_MAX) { next = i as u64; break; }
        w::versions::put(&mut data[used..used + room], *stamp, *size, *kind, name);
        used += room;
    }
    data[..8].copy_from_slice(&next.to_le_bytes());
    Ok(used as u32)
}

/// The version `name` of `path`, checked to be one.
fn version_path(path: &[u8], name: &[u8]) -> R<ScratchPath> {
    if plan::parse(name).is_none() { return Err(Error::Name); }
    let hist = history_scratch(path);
    Ok(ScratchPath::join(&[hist.as_bytes(), name]))
}

/// VERSION_READ: bytes of version `name` of `path` from `offset`.
pub fn read<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], name: &[u8], offset: u64, out: &mut [u8]) -> R<u32> {
    let at = version_path(path, name)?;
    let st = fs.open(at.as_bytes())?;
    Ok(fs.read(st.id, offset, out)? as u32)
}

/// VERSION_SET RESTORE: version `name` becomes `path` again; what `path` held is kept as
/// a version of its own (`r`) first, so a restore can be undone. DROP: the version goes.
pub fn set<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], name: &[u8], op: u64, now: u64) -> R<u32> {
    let at = version_path(path, name)?;
    match op {
        w::versions::DROP => {
            fs.open(at.as_bytes())?;
            fs.remove_path(at.as_bytes())?;
            tidy(fs, path)?;
            fs.commit()?;
            Ok(0)
        }
        w::versions::RESTORE => {
            let src = fs.open(at.as_bytes())?;
            let mut temp = [0u8; w::PATH_BYTES];
            let n = w::saving::name(path, &mut temp).ok_or(Error::Name)?;
            let temp = &temp[..n];
            match fs.remove_path(temp) { Ok(()) | Err(Error::NotFound) => {} Err(e) => return Err(e) }
            let id = fs.create(temp, now)?;
            let mut buf = alloc::vec![0u8; 256 * 1024];
            let copied = fs.copy_file_batched(src.id, id, &mut buf, now)?;
            if copied < src.size {
                return Err(Error::Corrupt);
            }
            save(fs, temp, path, plan::RESTORED, now)
        }
        _ => Err(Error::Name),
    }
}

/// After a document is renamed or moved from `a` to `b`: its history goes with it,
/// replacing any history `b` had. Nothing for folders (theirs move with them) or names
/// without a history. In the caller's commit.
pub fn follow_rename<D: Device>(fs: &mut Fs<'static, D>, a: &[u8], b: &[u8], now: u64) -> R<()> {
    follow_rename_inner(fs, a, b, None, now)
}

/// [`follow_rename`] when the caller already knows whether the moved entry is a directory.
pub fn follow_rename_known<D: Device>(fs: &mut Fs<'static, D>, a: &[u8], b: &[u8], moved_is_dir: bool, now: u64) -> R<()> {
    follow_rename_inner(fs, a, b, Some(moved_is_dir), now)
}

fn follow_rename_inner<D: Device>(fs: &mut Fs<'static, D>, a: &[u8], b: &[u8], moved_is_dir: Option<bool>, now: u64) -> R<()> {
    if moved_is_dir == Some(true) || inside(a) || inside(b) || !versions_active(fs)? {
        return Ok(());
    }
    let from = history_scratch(a);
    if is_dir(fs, from.as_bytes())? != Some(true) {
        return Ok(());
    }
    if moved_is_dir.is_none() && is_dir(fs, b)? != Some(false) {
        return Ok(());
    }
    let to = history_scratch(b);
    remove_tree(fs, to.as_bytes())?;
    let dst_shelf = shelf_scratch(b);
    ensure_dir(fs, dst_shelf.as_bytes(), now)?;
    fs.rename(from.as_bytes(), to.as_bytes())?;
    tidy_shelf(fs, a)
}

/// Before `path` is removed: a document's history goes with it, and a folder whose only
/// entry is `.versions` is empty to the person, so that goes first. In the caller's commit.
pub fn follow_remove<D: Device>(fs: &mut Fs<'static, D>, path: &[u8]) -> R<()> {
    follow_remove_inner(fs, path, None)
}

/// [`follow_remove`] when the caller already opened `path` (`(id, is_dir)`), skipping a
/// redundant `fs.open(path)` lookup.
pub fn follow_remove_known<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], id: u64, dir: bool) -> R<()> {
    follow_remove_inner(fs, path, Some((id, dir)))
}

fn follow_remove_inner<D: Device>(fs: &mut Fs<'static, D>, path: &[u8], known: Option<(u64, bool)>) -> R<()> {
    if inside(path) || !versions_active(fs)? {
        return Ok(());
    }
    let (id, dir) = match known {
        Some(v) => v,
        None => match fs.open(path) {
            Ok(st) => (st.id, st.kind == Kind::Dir),
            Err(Error::NotFound) => return Ok(()),
            Err(e) => return Err(e),
        },
    };
    if !dir {
        let hist = history_scratch(path);
        if is_dir(fs, hist.as_bytes())? != Some(true) {
            return Ok(());
        }
        remove_tree(fs, hist.as_bytes())?;
        return tidy_shelf(fs, path);
    }
    // A folder whose sole entry is `.versions` appears empty to the person: check with at
    // most two `read_dir` calls and zero heap allocation instead of reading every child.
    let mut name = [0u8; sexfs::NAME_MAX];
    let Some((len, _, _, after)) = fs.read_dir(id, 0, &mut name)? else { return Ok(()); };
    if &name[..len] != FOLDER {
        return Ok(());
    }
    if fs.read_dir(id, after, &mut name)?.is_some() {
        return Ok(());
    }
    let child = ScratchPath::join(&[path, FOLDER]);
    remove_tree(fs, child.as_bytes())
}


// ---- The whole disk's budget ----

/// Every history folder on this filesystem, one path per line, so the disk-wide cap
/// finds them without walking the tree. Inside the root shelf, so hidden like the rest.
/// A line whose folder has gone (its document removed, its folder moved) is dropped
/// the next time the cap runs; a moved document's history is listed again by its next
/// kept save.
pub const INDEX: &[u8] = b"/.versions/.index";
/// All histories together keep at most this share of the disk...
pub const DISK_SHARE: u64 = 10;
/// ...and give up their oldest versions while less than this share is free.
pub const FREE_SHARE: u64 = 15;
/// The cap runs on every this-many kept versions (and whenever space is short).
const CAP_EVERY: u32 = 16;
static mut KEPT: u32 = 0;

fn index_read<D: Device>(fs: &mut Fs<'static, D>) -> R<Vec<Vec<u8>>> {
    let st = match fs.open(INDEX) { Ok(st) => st, Err(Error::NotFound) => return Ok(Vec::new()), Err(e) => return Err(e) };
    let mut buf = alloc::vec![0u8; st.size as usize];
    let n = fs.read(st.id, 0, &mut buf)?;
    Ok(buf[..n].split(|b| *b == b'\n').filter(|l| !l.is_empty()).map(|l| l.to_vec()).collect())
}
fn index_write<D: Device>(fs: &mut Fs<'static, D>, lines: &[Vec<u8>], now: u64) -> R<()> {
    ensure_dir(fs, ROOT_SHELF, now)?;
    mark_active(fs);
    let id = match fs.open(INDEX) { Ok(st) => { fs.truncate(st.id, 0, now)?; st.id } Err(Error::NotFound) => fs.create(INDEX, now)?, Err(e) => return Err(e) };
    let mut out = Vec::new();
    for l in lines { out.extend_from_slice(l); out.push(b'\n'); }
    fs.write(id, 0, &out, now)?;
    Ok(())
}
fn index_add<D: Device>(fs: &mut Fs<'static, D>, hist: &[u8], now: u64) -> R<()> {
    let mut lines = index_read(fs)?;
    if lines.iter().any(|l| l == hist) { return Ok(()); }
    lines.push(hist.to_vec());
    index_write(fs, &lines, now)
}

/// Keeps all histories within `DISK_SHARE` of the disk, and while less than
/// `FREE_SHARE` is free gives back versions until it is: oldest first, never a
/// document's newest version. Returns the versions removed. In the caller's commit.
pub fn cap<D: Device>(fs: &mut Fs<'static, D>, now: u64) -> R<u32> {
    let st = fs.statfs();
    let block = sexfs::BLOCK as u64;
    let budget = st.total * block / 100 * DISK_SHARE;
    let want_free = st.total * block / 100 * FREE_SHARE;
    let mut free = st.free * block;
    let mut lines = index_read(fs)?;
    let before = lines.len();
    let mut all = Vec::new(); // (stamp, history, name, size)
    let mut total = 0u64;
    lines.retain(|h| matches!(is_dir(fs, h), Ok(Some(true))));
    for h in &lines {
        let v = versions(fs, h)?;
        let newest = v.len().saturating_sub(1);
        for (i, (stamp, _, name, size)) in v.into_iter().enumerate() {
            total += size;
            if i != newest { all.push((stamp, h.clone(), name, size)); }
        }
    }
    if lines.len() != before { index_write(fs, &lines, now)?; }
    all.sort_by(|a, b| a.0.cmp(&b.0));
    let mut removed = 0;
    for (_, h, name, size) in all {
        if total <= budget && free >= want_free { break; }
        fs.remove_path(&join(&[&h, &name]))?;
        total -= size;
        free += size.div_ceil(block) * block;
        removed += 1;
    }
    Ok(removed)
}
fn cap_due<D: Device>(fs: &mut Fs<'static, D>) -> bool {
    let st = fs.statfs();
    let kept = unsafe { KEPT = KEPT.wrapping_add(1); KEPT };
    kept % CAP_EVERY == 1 || st.free * 100 < st.total * FREE_SHARE
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{boxed::Box, format, vec};
    use sexfs::{Memory, Slot, BLOCK};

    struct Ram(Vec<[u8; BLOCK]>);
    impl Device for Ram {
        fn blocks(&self) -> u64 { self.0.len() as u64 }
        fn read(&mut self, b: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> { *out = self.0[b as usize]; Ok(()) }
        fn write(&mut self, b: u64, d: &[u8; BLOCK]) -> Result<(), ()> { self.0[b as usize] = *d; Ok(()) }
        fn flush(&mut self) -> Result<(), ()> { Ok(()) }
    }
    fn fresh() -> Fs<'static, Ram> {
        let mem = Memory {
            cache: Box::leak(vec![[0u8; BLOCK]; 64].into_boxed_slice()),
            slots: Box::leak(vec![Slot::EMPTY; 64].into_boxed_slice()),
            used: Box::leak(vec![0u64; 128].into_boxed_slice()),
            pending: Box::leak(vec![0u64; 128].into_boxed_slice()),
            scratch: Box::leak(Box::new([0u8; BLOCK])),
        };
        let mut fs = Fs::format(Ram(vec![[0; BLOCK]; 8192]), mem).unwrap();
        fs.mkdir(b"/Docs", 0).unwrap();
        fs.commit().unwrap();
        fs
    }
    fn put(fs: &mut Fs<'static, Ram>, path: &[u8], data: &[u8]) {
        let id = match fs.open(path) { Ok(st) => { fs.truncate(st.id, 0, 0).unwrap(); st.id } Err(_) => fs.create(path, 0).unwrap() };
        fs.write(id, 0, data, 0).unwrap();
    }
    fn get(fs: &mut Fs<'static, Ram>, path: &[u8]) -> Vec<u8> {
        let st = fs.open(path).unwrap();
        let mut v = vec![0; st.size as usize];
        fs.read(st.id, 0, &mut v).unwrap();
        v
    }
    fn save_as(fs: &mut Fs<'static, Ram>, data: &[u8], kind: u8, now: u64) -> u32 {
        put(fs, b"/Docs/.a.txt.saving", data);
        save(fs, b"/Docs/.a.txt.saving", b"/Docs/a.txt", kind, now).unwrap()
    }
    fn page(fs: &mut Fs<'static, Ram>, path: &[u8]) -> Vec<(u64, u64, u8, Vec<u8>)> {
        let mut data = vec![0u8; 4096];
        let n = list(fs, path, 0, &mut data).unwrap() as usize;
        w::versions::entries(&data[..n]).map(|e| (e.stamp, e.size, e.kind, e.name.to_vec())).collect()
    }
    const T: u64 = 1_800_000_000;

    #[test]
    fn saves_keep_versions_newest_first_and_autosaves_are_thinned() {
        let mut fs = fresh();
        assert_eq!(save_as(&mut fs, b"one", plan::SAVED, T), 0);
        assert_eq!(save_as(&mut fs, b"two!", plan::SAVED, T + 5), 1);
        // An autosave right after a version: replaced, not kept.
        assert_eq!(save_as(&mut fs, b"three", plan::AUTO, T + 30), 0);
        assert_eq!(save_as(&mut fs, b"four", plan::AUTO, T + 30 + plan::AUTO_EVERY), 1);
        assert_eq!(save_as(&mut fs, b"five", plan::SAVED, T + 30 + plan::AUTO_EVERY), 1);
        assert_eq!(get(&mut fs, b"/Docs/a.txt"), b"five");
        let v = page(&mut fs, b"/Docs/a.txt");
        let bodies: Vec<_> = v.iter().map(|(_, _, _, n)| { let mut out = vec![0u8; 16]; let k = read(&mut fs, b"/Docs/a.txt", n, 0, &mut out).unwrap() as usize; out.truncate(k); out }).collect();
        assert_eq!(bodies, [b"four".to_vec(), b"three".to_vec(), b"one".to_vec()]);
        assert_eq!(v[0].3, b"001800000630-s");
        assert_eq!(v[1].3, b"001800000630-a");
        assert_eq!((v[2].0, v[2].1, v[2].2), (T + 5, 3, plan::SAVED));
        // The folder looks as it did: no saving name left, and LIST-style reads see .versions only by its name.
        assert!(fs.open(b"/Docs/.a.txt.saving").is_err());
        assert!(inside(b"/Docs/.versions/a.txt/x") && !inside(b"/Docs/a.txt"));
        // Two of one kind in one second get distinct names.
        assert_eq!(save_as(&mut fs, b"six", plan::SAVED, T + 30 + plan::AUTO_EVERY), 1);
        assert_eq!(page(&mut fs, b"/Docs/a.txt")[0].3, b"001800000630-s.1");
    }

    #[test]
    fn restore_keeps_what_was_there_and_drop_tidies_up() {
        let mut fs = fresh();
        save_as(&mut fs, b"first", plan::SAVED, T);
        save_as(&mut fs, b"second", plan::SAVED, T + 10);
        let old = page(&mut fs, b"/Docs/a.txt")[0].3.clone();
        assert_eq!(set(&mut fs, b"/Docs/a.txt", &old, w::versions::RESTORE, T + 20), Ok(1));
        assert_eq!(get(&mut fs, b"/Docs/a.txt"), b"first");
        let v = page(&mut fs, b"/Docs/a.txt");
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].2, plan::RESTORED);
        let mut out = [0u8; 16];
        let n = read(&mut fs, b"/Docs/a.txt", &v[0].3, 0, &mut out).unwrap() as usize;
        assert_eq!(&out[..n], b"second");
        assert_eq!(set(&mut fs, b"/Docs/a.txt", b"../../a.txt", w::versions::DROP, T), Err(Error::Name));
        for (_, _, _, name) in v { set(&mut fs, b"/Docs/a.txt", &name, w::versions::DROP, T).unwrap(); }
        assert_eq!(fs.open(b"/Docs/.versions"), Err(Error::NotFound));
        assert!(page(&mut fs, b"/Docs/a.txt").is_empty());
    }

    #[test]
    fn history_follows_renames_and_goes_with_the_document() {
        let mut fs = fresh();
        fs.mkdir(b"/Other", 0).unwrap();
        save_as(&mut fs, b"v1", plan::SAVED, T);
        save_as(&mut fs, b"v2", plan::SAVED, T + 1);
        fs.rename(b"/Docs/a.txt", b"/Other/b.txt").unwrap();
        follow_rename(&mut fs, b"/Docs/a.txt", b"/Other/b.txt", T).unwrap();
        fs.commit().unwrap();
        assert_eq!(fs.open(b"/Docs/.versions"), Err(Error::NotFound));
        assert_eq!(page(&mut fs, b"/Other/b.txt").len(), 1);
        // A folder that holds only histories is empty to the person and can go.
        follow_remove(&mut fs, b"/Other/b.txt").unwrap();
        fs.remove_path(b"/Other/b.txt").unwrap();
        assert_eq!(fs.open(b"/Other/.versions"), Err(Error::NotFound));
        save_as(&mut fs, b"v3", plan::SAVED, T + 2);
        save_as(&mut fs, b"v4", plan::SAVED, T + 3);
        fs.rename(b"/Docs/a.txt", b"/Other/a.txt").unwrap();
        fs.mkdir(b"/Other/.versions", 0).ok();
        fs.remove_path(b"/Other/.versions").unwrap();
        // Put the document back and remove the whole folder it lived in.
        fs.rename(b"/Other/a.txt", b"/Docs/a.txt").unwrap();
        fs.remove_path(b"/Docs/a.txt").unwrap();
        follow_remove(&mut fs, b"/Docs").unwrap();
        assert_eq!(fs.remove_path(b"/Docs"), Ok(()));
        fs.commit().unwrap();
        fs.verify().unwrap();
    }

    #[test]
    fn folders_and_saves_onto_folders_are_refused() {
        let mut fs = fresh();
        fs.mkdir(b"/Docs/dir", 0).unwrap();
        put(&mut fs, b"/Docs/.x.saving", b"x");
        assert_eq!(save(&mut fs, b"/Docs/.x.saving", b"/Docs/dir", plan::SAVED, T), Err(Error::IsDir));
        assert_eq!(save(&mut fs, b"/Docs/.x.saving", b"/Docs/.versions/a", plan::SAVED, T), Err(Error::Name));
        assert_eq!(save(&mut fs, b"/Docs/.x.saving", b"/Docs/y", b'z', T), Err(Error::Name));
        assert_eq!(list(&mut fs, b"/Docs/dir", 0, &mut [0u8; 64]), Err(Error::IsDir));
    }

    #[test]
    fn the_disk_cap_keeps_histories_under_a_tenth_and_each_newest_version() {
        let mut fs = fresh();
        // 8192 blocks of 4 KiB: the budget is about 3.2 MiB. Four documents, ten 160 KiB
        // versions each (6.4 MiB) is well over it.
        let big = vec![7u8; 160 * 1024];
        for d in 0..4u64 {
            for n in 0..11u64 {
                let doc = format!("/Docs/d{d}.bin");
                let temp = format!("/Docs/.d{d}.bin.saving");
                put(&mut fs, temp.as_bytes(), &big);
                save(&mut fs, temp.as_bytes(), doc.as_bytes(), plan::SAVED, T + d * 100 + n).unwrap();
            }
        }
        assert_eq!(index_read(&mut fs).unwrap().len(), 4);
        cap(&mut fs, T + 1000).unwrap();
        fs.commit().unwrap();
        let mut total = 0;
        for d in 0..4 {
            let v = page(&mut fs, format!("/Docs/d{d}.bin").as_bytes());
            assert!(!v.is_empty(), "every document keeps its newest version");
            total += v.iter().map(|e| e.1).sum::<u64>();
        }
        let st = fs.statfs();
        assert!(total <= st.total * sexfs::BLOCK as u64 / 10, "{total}");
        // A removed document's line goes at the next cap.
        follow_remove(&mut fs, b"/Docs/d0.bin").unwrap();
        fs.remove_path(b"/Docs/d0.bin").unwrap();
        cap(&mut fs, T + 2000).unwrap();
        assert_eq!(index_read(&mut fs).unwrap().len(), 3);
        // The index is never a version or a listed history.
        assert!(inside(INDEX));
        fs.verify().unwrap();
    }

    #[test]
    fn a_kept_version_shares_the_blocks_the_save_left_alone() {
        let mut fs = fresh();
        let mut doc = vec![7u8; 64 * BLOCK];
        save_as(&mut fs, &doc, b's', 1_000);
        fs.commit().unwrap();
        let before = fs.statfs().free;
        doc[5 * BLOCK] = 9;
        assert_eq!(save_as(&mut fs, &doc, b's', 2_000), 1);
        assert_eq!(last_shared(), 63);
        let used = before - fs.statfs().free;
        assert!(used < 16, "version cost {used} blocks");
        assert_eq!(get(&mut fs, b"/Docs/a.txt"), doc);
        let v = page(&mut fs, b"/Docs/a.txt");
        let mut old = vec![0u8; v[0].1 as usize];
        assert_eq!(read(&mut fs, b"/Docs/a.txt", &v[0].3, 0, &mut old).unwrap() as usize, old.len());
        assert!(old.iter().all(|b| *b == 7));
    }

    #[test]
    fn fast_path_skips_walks_when_unversioned_and_preserves_exact_semantics_when_versioned() {
        reset_cache();
        let mut fs = fresh();
        fs.mkdir(b"/Bench", 0).unwrap();
        fs.commit().unwrap();

        // Warm the negative `/.versions` root cache once on an unversioned volume.
        follow_remove(&mut fs, b"/Bench/.save.tmp").unwrap();
        assert!(!versions_active(&mut fs).unwrap());

        // 200 small_save cycles on an unversioned volume must keep `versions_active == false`
        // and never create `/.versions` or `/Bench/.versions`.
        for i in 0..200u64 {
            let tmp = b"/Bench/.save.tmp";
            let dst = b"/Bench/doc.bin";
            follow_remove(&mut fs, tmp).unwrap();
            let id = fs.create(tmp, T + i).unwrap();
            let payload = [i as u8; 4096];
            fs.write(id, 0, &payload, T + i).unwrap();
            fs.rename(tmp, dst).unwrap();
            follow_rename_known(&mut fs, tmp, dst, false, T + i).unwrap();
            fs.commit().unwrap();
        }
        assert!(!versions_active(&mut fs).unwrap());
        assert_eq!(fs.open(b"/.versions"), Err(Error::NotFound));
        assert_eq!(fs.open(b"/Bench/.versions"), Err(Error::NotFound));

        // Saving a version immediately flips the volume to active, and `follow_rename_known`
        // + `follow_remove_known` preserve full history semantics.
        assert_eq!(save_as(&mut fs, b"v1", plan::SAVED, T + 1000), 0);
        assert_eq!(save_as(&mut fs, b"v2", plan::SAVED, T + 1005), 1);
        assert!(versions_active(&mut fs).unwrap());

        let st = fs.open(b"/Docs/a.txt").unwrap();
        fs.rename(b"/Docs/a.txt", b"/Docs/moved.txt").unwrap();
        follow_rename_known(&mut fs, b"/Docs/a.txt", b"/Docs/moved.txt", st.kind == Kind::Dir, T + 1010).unwrap();
        fs.commit().unwrap();
        assert_eq!(page(&mut fs, b"/Docs/moved.txt").len(), 1);

        // Removing a file via `follow_remove_known` removes its history and tidies `.versions`.
        let moved = fs.open(b"/Docs/moved.txt").unwrap();
        follow_remove_known(&mut fs, b"/Docs/moved.txt", moved.id, moved.kind == Kind::Dir).unwrap();
        fs.remove_path(b"/Docs/moved.txt").unwrap();
        fs.commit().unwrap();
        assert_eq!(fs.open(b"/Docs/.versions"), Err(Error::NotFound));

        // `reset_cache()` re-probes `/.versions` cleanly (still true because `/.versions/.index` exists).
        reset_cache();
        assert!(versions_active(&mut fs).unwrap());

        // Directory with only `.versions` is still cleaned by `follow_remove_known`.
        save_as(&mut fs, b"d1", plan::SAVED, T + 2000);
        save_as(&mut fs, b"d2", plan::SAVED, T + 2005);
        fs.remove_path(b"/Docs/a.txt").unwrap();
        let dir_st = fs.open(b"/Docs").unwrap();
        follow_remove_known(&mut fs, b"/Docs", dir_st.id, true).unwrap();
        assert_eq!(fs.remove_path(b"/Docs"), Ok(()));
        fs.commit().unwrap();
        fs.verify().unwrap();
    }
}
