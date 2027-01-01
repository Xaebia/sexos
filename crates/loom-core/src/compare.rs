// SPDX-License-Identifier: GPL-3.0-only
//! Two folder trees side by side, a plan to bring them in step, and `.sha256` sum files.
//!
//! [`compare`] lines up both listings by relative path and gives each a [`Status`], by size
//! and modification time or by contents ([`Contents`]). Folders take the worst status of
//! what is in them. [`plan`] turns the rows into copies, deletions and new folders for one
//! of three modes; in two-way mode with a [`Baseline`] (the state after the last sync) a
//! file changed on both sides since is a conflict, listed and left alone.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use crate::hash::{from_hex, hash_file, to_hex, Digest};
use crate::text::{escape, lines, parse_u64, push_u64, unescape};
use crate::{is_within, ReadAt};

/// One file or folder of a tree, by its path relative to the tree's top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry { pub path: Vec<u8>, pub dir: bool, pub size: u64, pub mtime: u64 }

impl Entry {
    pub fn file(path: &[u8], size: u64, mtime: u64) -> Entry { Entry { path: path.to_vec(), dir: false, size, mtime } }
    pub fn dir(path: &[u8]) -> Entry { Entry { path: path.to_vec(), dir: true, size: 0, mtime: 0 } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Side { Left, Right }

/// Content hashes for the content comparison; [`Readers`] hashes through two [`ReadAt`]s.
pub trait Contents {
    fn hash(&mut self, side: Side, path: &[u8]) -> Option<Digest>;
}

/// Hashes files read through one reader per side.
pub struct Readers<'a> { pub left: &'a mut dyn ReadAt, pub right: &'a mut dyn ReadAt }
impl Contents for Readers<'_> {
    fn hash(&mut self, side: Side, path: &[u8]) -> Option<Digest> {
        match side { Side::Left => hash_file(self.left, path), Side::Right => hash_file(self.right, path) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Same size and times within `tolerance` seconds (2 suits FAT) is the same.
    SizeTime { tolerance: u64 },
    /// Same size and same SHA-256; times only say which side is newer.
    Content,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Status {
    Same,
    NewerLeft,
    NewerRight,
    /// Different, and the times don't say which is newer.
    Differs,
    LeftOnly,
    RightOnly,
    /// A file on one side, a folder on the other.
    Kinds,
    /// A file that couldn't be read for the content comparison.
    Unreadable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row { pub path: Vec<u8>, pub status: Status, pub left: Option<Entry>, pub right: Option<Entry> }

/// Compares two paths with `'/'` ordered before every other byte (including `0x00`, `'-'`, `'.'`),
/// so every descendant of a path `dir` immediately follows `dir` as a contiguous slice.
fn cmp_slash_first(a: &[u8], b: &[u8]) -> core::cmp::Ordering {
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y {
            if x == b'/' { return core::cmp::Ordering::Less; }
            if y == b'/' { return core::cmp::Ordering::Greater; }
            return x.cmp(&y);
        }
    }
    a.len().cmp(&b.len())
}

/// Tracks paths whose subtrees are already covered without cloning paths or scanning all entries.
struct CoveredSet<'a> {
    paths: BTreeSet<&'a [u8]>,
    has_empty: bool,
    has_trailing_slash: bool,
}

impl<'a> CoveredSet<'a> {
    fn new() -> Self {
        Self { paths: BTreeSet::new(), has_empty: false, has_trailing_slash: false }
    }

    fn insert(&mut self, path: &'a [u8]) {
        if path.is_empty() {
            self.has_empty = true;
        } else if path.ends_with(b"/") {
            self.has_trailing_slash = true;
        }
        self.paths.insert(path);
    }

    /// True when `path` lies strictly beneath a path already inserted (matches
    /// `covered.iter().any(|c| is_within(path, c) && c.len() < path.len())`).
    fn covers_strict(&self, path: &[u8]) -> bool {
        if self.paths.is_empty() || path.is_empty() {
            return false;
        }
        if self.has_empty {
            return true;
        }
        for (i, &b) in path.iter().enumerate() {
            if b == b'/' {
                if i > 0 && self.paths.contains(&path[..i]) {
                    return true;
                }
                if self.has_trailing_slash && i + 1 < path.len() && self.paths.contains(&path[..=i]) {
                    return true;
                }
            }
        }
        false
    }
}

/// Removes any delete strictly shadowed by a parent directory delete on the same side,
/// returning the remaining deletes deepest-first (descending byte path order).
fn filter_shadowed_deletes(deletes: &mut Vec<(Side, Vec<u8>)>) {
    if deletes.len() <= 1 {
        return;
    }
    let mut idx: Vec<usize> = (0..deletes.len()).collect();
    idx.sort_unstable_by(|&a, &b| {
        deletes[a]
            .0
            .cmp(&deletes[b].0)
            .then_with(|| cmp_slash_first(&deletes[a].1, &deletes[b].1))
    });
    let mut keep = alloc::vec![false; deletes.len()];
    let mut last_side: Option<Side> = None;
    let mut last_kept: Option<&[u8]> = None;
    for i in idx {
        let (side, path) = &deletes[i];
        if last_side != Some(*side) {
            last_side = Some(*side);
            last_kept = None;
        }
        if last_kept.is_some_and(|q| q.len() < path.len() && is_within(path, q)) {
            continue;
        }
        keep[i] = true;
        last_kept = Some(path.as_slice());
    }
    let mut k = 0;
    deletes.retain(|_| {
        let v = keep[k];
        k += 1;
        v
    });
    deletes.sort_by(|a, b| b.1.cmp(&a.1));
}

/// Builds indices sorted by `(path, original_index)` when `entries` is not already strictly ascending.
fn sorted_indices(entries: &[Entry]) -> Option<Vec<usize>> {
    if entries.windows(2).all(|w| w[0].path < w[1].path) {
        return None;
    }
    let mut idx: Vec<usize> = (0..entries.len()).collect();
    idx.sort_unstable_by(|&a, &b| entries[a].path.cmp(&entries[b].path).then_with(|| a.cmp(&b)));
    Some(idx)
}

#[inline]
fn next_unique_last<'a>(entries: &'a [Entry], idx: Option<&[usize]>, pos: &mut usize) -> Option<&'a Entry> {
    let len = idx.map_or(entries.len(), |v| v.len());
    if *pos >= len {
        return None;
    }
    let mut cur = idx.map_or(*pos, |v| v[*pos]);
    let mut next = *pos + 1;
    if idx.is_some() {
        while next < len {
            let cand = idx.unwrap()[next];
            if entries[cand].path != entries[cur].path { break; }
            cur = cand;
            next += 1;
        }
    }
    *pos = next;
    Some(&entries[cur])
}

/// Compares two listings (paths relative to their tops, in any order). Rows come sorted by path.
pub fn compare(left: &[Entry], right: &[Entry], method: Method, contents: Option<&mut dyn Contents>) -> Vec<Row> {
    let l_idx = sorted_indices(left);
    let r_idx = sorted_indices(right);
    let mut lp = 0usize;
    let mut rp = 0usize;
    let mut cur_l = next_unique_last(left, l_idx.as_deref(), &mut lp);
    let mut cur_r = next_unique_last(right, r_idx.as_deref(), &mut rp);
    let mut contents = contents;
    let tol = match method { Method::SizeTime { tolerance } => tolerance, Method::Content => 0 };
    let newer = |l: &Entry, r: &Entry, otherwise: Status| {
        if l.mtime > r.mtime.saturating_add(tol) { Status::NewerLeft } else if r.mtime > l.mtime.saturating_add(tol) { Status::NewerRight } else { otherwise }
    };
    let mut has_dir_both = false;
    let mut has_diff = false;
    let mut rows: Vec<Row> = Vec::with_capacity(left.len().max(right.len()));
    loop {
        let (l, r) = match (cur_l, cur_r) {
            (None, None) => break,
            (Some(a), None) => {
                cur_l = next_unique_last(left, l_idx.as_deref(), &mut lp);
                (Some(a), None)
            }
            (None, Some(b)) => {
                cur_r = next_unique_last(right, r_idx.as_deref(), &mut rp);
                (None, Some(b))
            }
            (Some(a), Some(b)) => match a.path.cmp(&b.path) {
                core::cmp::Ordering::Less => {
                    cur_l = next_unique_last(left, l_idx.as_deref(), &mut lp);
                    (Some(a), None)
                }
                core::cmp::Ordering::Greater => {
                    cur_r = next_unique_last(right, r_idx.as_deref(), &mut rp);
                    (None, Some(b))
                }
                core::cmp::Ordering::Equal => {
                    cur_l = next_unique_last(left, l_idx.as_deref(), &mut lp);
                    cur_r = next_unique_last(right, r_idx.as_deref(), &mut rp);
                    (Some(a), Some(b))
                }
            },
        };
        let path_ref = match (l, r) {
            (Some(a), _) => a.path.as_slice(),
            (None, Some(b)) => b.path.as_slice(),
            (None, None) => unreachable!(),
        };
        let status = match (l, r) {
            (Some(_), None) => Status::LeftOnly,
            (None, Some(_)) => Status::RightOnly,
            (Some(a), Some(b)) if a.dir != b.dir => Status::Kinds,
            (Some(a), Some(_)) if a.dir => { has_dir_both = true; Status::Same }, // settled from its contents below
            (Some(a), Some(b)) => match method {
                Method::SizeTime { .. } => if a.size == b.size { newer(a, b, Status::Same) } else { newer(a, b, Status::Differs) },
                Method::Content => {
                    if a.size != b.size { newer(a, b, Status::Differs) }
                    else if let Some(c) = contents.as_deref_mut() {
                        match (c.hash(Side::Left, path_ref), c.hash(Side::Right, path_ref)) {
                            (Some(x), Some(y)) if x == y => Status::Same,
                            (Some(_), Some(_)) => newer(a, b, Status::Differs),
                            _ => Status::Unreadable,
                        }
                    } else { Status::Unreadable }
                }
            },
            (None, None) => Status::Same,
        };
        if status != Status::Same { has_diff = true; }
        rows.push(Row { path: path_ref.to_vec(), status, left: l.cloned(), right: r.cloned() });
    }
    // A folder on both sides is the same only if everything in it is.
    // Sweep in slash-first order so siblings like "a-b" never break the scan before "a/c".
    if has_dir_both && has_diff {
        let mut idx: Vec<usize> = (0..rows.len()).collect();
        idx.sort_by(|&a, &b| cmp_slash_first(&rows[a].path, &rows[b].path));
        let mut open_dirs: Vec<usize> = Vec::new();
        for i in idx {
            while let Some(&top) = open_dirs.last() {
                if is_within(&rows[i].path, &rows[top].path) { break; }
                open_dirs.pop();
            }
            if rows[i].status != Status::Same {
                for d in open_dirs.drain(..) {
                    rows[d].status = Status::Differs;
                }
            }
            let is_dir_both = rows[i].left.as_ref().is_some_and(|e| e.dir)
                && rows[i].right.as_ref().is_some_and(|e| e.dir);
            if is_dir_both && rows[i].status == Status::Same {
                open_dirs.push(i);
            }
        }
    }
    rows
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { MirrorLeftToRight, MirrorRightToLeft, TwoWay }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    /// Make a folder on that side.
    MakeDir(Side, Vec<u8>),
    /// Copy a file from the other side onto this side.
    CopyTo(Side, Vec<u8>),
    /// Delete a file or a whole folder on that side.
    Delete(Side, Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict { pub path: Vec<u8>, pub status: Status, /// The newer side, when the times tell.
    pub newer: Option<Side> }

/// What to do: deletions first (deepest first), then folders and copies top down.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Plan { pub actions: Vec<Action>, pub conflicts: Vec<Conflict>, /// Bytes to copy.
    pub bytes: u64 }

/// The state of both trees after a sync: what each path was, so the next two-way sync can
/// tell which side changed it.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Baseline { entries: Vec<(Vec<u8>, (bool, u64, u64))> }

const HEADER: &[u8] = b"loom-sync 1";

fn canonicalize_baseline(entries: &mut Vec<(Vec<u8>, (bool, u64, u64))>) {
    if entries.windows(2).all(|w| w[0].0 < w[1].0) {
        return;
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let len = entries.len();
    let mut keep = 0usize;
    for i in 0..len {
        if i + 1 == len || entries[i].0 != entries[i + 1].0 {
            if keep != i {
                entries.swap(keep, i);
            }
            keep += 1;
        }
    }
    entries.truncate(keep);
}

fn split4_unescaped(s: &[u8], sep: u8) -> Option<[&[u8]; 4]> {
    let mut parts = [&[][..]; 4];
    let (mut count, mut start, mut i) = (0usize, 0usize, 0usize);
    while i < s.len() {
        let b = s[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if b == sep {
            if count == 3 { return None; }
            parts[count] = &s[start..i];
            count += 1;
            start = i + 1;
        }
        i += 1;
    }
    if count != 3 { return None; }
    parts[3] = &s[start.min(s.len())..];
    Some(parts)
}

#[inline]
fn escape_fast(s: &[u8], out: &mut Vec<u8>) {
    let mut clean = true;
    for c in s.chunks_exact(16) {
        let mut hit = false;
        for &b in c {
            hit |= b == b'\\' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',';
        }
        if hit { clean = false; break; }
    }
    if clean {
        let rem = &s[s.len() - (s.len() % 16)..];
        for &b in rem {
            if b == b'\\' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',' {
                clean = false;
                break;
            }
        }
    }
    if clean {
        out.extend_from_slice(s);
    } else {
        escape(s, out);
    }
}

#[inline]
fn unescape_fast(s: &[u8]) -> Vec<u8> {
    let mut has_bs = false;
    for c in s.chunks_exact(16) {
        let mut hit = false;
        for &b in c { hit |= b == b'\\'; }
        if hit { has_bs = true; break; }
    }
    if !has_bs {
        for &b in &s[s.len() - (s.len() % 16)..] {
            if b == b'\\' { has_bs = true; break; }
        }
    }
    if has_bs { unescape(s) } else { s.to_vec() }
}

impl Baseline {
    /// Records the rows that are the same on both sides (after the sync ran, compare again).
    pub fn from_rows(rows: &[Row]) -> Baseline {
        let mut entries: Vec<(Vec<u8>, (bool, u64, u64))> = Vec::with_capacity(rows.len());
        for r in rows {
            if r.status == Status::Same {
                if let Some(e) = r.left.as_ref() {
                    entries.push((r.path.clone(), (e.dir, e.size, e.mtime)));
                }
            }
        }
        canonicalize_baseline(&mut entries);
        Baseline { entries }
    }
    fn changed(&self, path: &[u8], now: Option<&Entry>, tol: u64) -> bool {
        let prev = self.entries.binary_search_by(|(p, _)| p.as_slice().cmp(path)).ok().map(|i| &self.entries[i].1);
        match (prev, now) {
            (None, None) => false,
            (Some(&(dir, size, mtime)), Some(e)) => dir != e.dir || (!dir && (size != e.size || mtime.abs_diff(e.mtime) > tol)),
            _ => true,
        }
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut cap = HEADER.len() + 1;
        for (p, _) in &self.entries {
            cap = cap.saturating_add(p.len()).saturating_add(24);
        }
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(HEADER);
        out.push(b'\n');
        for (p, (dir, size, mtime)) in &self.entries {
            escape_fast(p, &mut out);
            out.extend_from_slice(if *dir { b"\td\t" } else { b"\tf\t" });
            push_u64(&mut out, *size);
            out.push(b'\t');
            push_u64(&mut out, *mtime);
            out.push(b'\n');
        }
        out
    }
    pub fn from_bytes(raw: &[u8]) -> Option<Baseline> {
        let mut it = lines(raw);
        if it.next()? != HEADER { return None; }
        let mut entries = Vec::with_capacity(raw.len() / 32);
        for l in it {
            let Some(f) = split4_unescaped(l, b'\t') else { continue };
            let (Some(size), Some(mtime)) = (parse_u64(f[2]), parse_u64(f[3])) else { continue };
            entries.push((unescape_fast(f[0]), (f[1] == b"d", size, mtime)));
        }
        canonicalize_baseline(&mut entries);
        Some(Baseline { entries })
    }
}

fn other(s: Side) -> Side { match s { Side::Left => Side::Right, Side::Right => Side::Left } }

/// Plans a sync. `tolerance` is the same seconds of slack as the comparison used.
pub fn plan(rows: &[Row], mode: Mode, baseline: Option<&Baseline>, tolerance: u64) -> Plan {
    let mut deletes: Vec<(Side, Vec<u8>)> = Vec::new();
    let mut creates: Vec<Action> = Vec::new();
    let mut conflicts = Vec::new();
    let mut bytes = 0u64;
    // Paths whose whole folder is already being deleted or copied over need nothing more.
    let mut covered_left = CoveredSet::new();
    let mut covered_right = CoveredSet::new();

    // Make `from`'s entry exist on `to`: a folder (with everything in it, row by row) or a file.
    let push = |to: Side, row: &Row, creates: &mut Vec<Action>, bytes: &mut u64| {
        let src = if to == Side::Right { row.left.as_ref() } else { row.right.as_ref() };
        if let Some(e) = src {
            if e.dir { creates.push(Action::MakeDir(to, row.path.clone())); } else { creates.push(Action::CopyTo(to, row.path.clone())); *bytes = bytes.saturating_add(e.size); }
        }
    };

    for row in rows {
        let (l, r) = (row.left.as_ref(), row.right.as_ref());
        // Which side wins this row, and whether to delete the loser's copy first.
        let decide = |winner: Side| -> (Side, bool) {
            let loser_has = if winner == Side::Left { r.is_some() } else { l.is_some() };
            let winner_has = if winner == Side::Left { l.is_some() } else { r.is_some() };
            (winner, loser_has && (!winner_has || row.status == Status::Kinds))
        };
        let choice: Option<(Side, bool)> = match mode {
            Mode::MirrorLeftToRight | Mode::MirrorRightToLeft => {
                let from = if mode == Mode::MirrorLeftToRight { Side::Left } else { Side::Right };
                if row.status == Status::Same || row.status == Status::Unreadable { None } else { Some(decide(from)) }
            }
            Mode::TwoWay => {
                if row.status == Status::Same || row.status == Status::Unreadable { None }
                else if let Some(b) = baseline {
                    let lc = b.changed(&row.path, l, tolerance);
                    let rc = b.changed(&row.path, r, tolerance);
                    match (lc, rc) {
                        (true, false) => Some(decide(Side::Left)),
                        (false, true) => Some(decide(Side::Right)),
                        _ => {
                            // Folders that both hold changes are settled by their contents.
                            if l.is_some_and(|e| e.dir) && r.is_some_and(|e| e.dir) { None }
                            else {
                                let newer = match row.status { Status::NewerLeft => Some(Side::Left), Status::NewerRight => Some(Side::Right), _ => None };
                                conflicts.push(Conflict { path: row.path.clone(), status: row.status, newer });
                                None
                            }
                        }
                    }
                } else {
                    // No baseline: nothing is deleted; the newer side wins.
                    match row.status {
                        Status::LeftOnly | Status::NewerLeft => Some((Side::Left, false)),
                        Status::RightOnly | Status::NewerRight => Some((Side::Right, false)),
                        Status::Differs if l.is_some_and(|e| e.dir) => None,
                        _ => {
                            conflicts.push(Conflict { path: row.path.clone(), status: row.status, newer: None });
                            None
                        }
                    }
                }
            }
        };
        let Some((winner, delete_first)) = choice else { continue };
        let to = other(winner);
        let covered = match to { Side::Left => &mut covered_left, Side::Right => &mut covered_right };
        if covered.covers_strict(&row.path) { continue; }
        let winner_entry = if winner == Side::Left { l } else { r };
        if delete_first {
            deletes.push((to, row.path.clone()));
            // What was under it is gone, unless a folder takes its place and fills again.
            if !winner_entry.is_some_and(|e| e.dir) { covered.insert(&row.path); }
        }
        // Folders on both sides only need their contents synced.
        let both_dirs = l.is_some_and(|e| e.dir) && r.is_some_and(|e| e.dir);
        if winner_entry.is_some() && !both_dirs { push(to, row, &mut creates, &mut bytes); }
    }
    // Deepest first, so a folder's contents go before it; but a deleted folder covers its contents.
    filter_shadowed_deletes(&mut deletes);
    let mut actions: Vec<Action> = Vec::with_capacity(deletes.len() + creates.len());
    actions.extend(deletes.into_iter().map(|(s, p)| Action::Delete(s, p)));
    actions.extend(creates);
    Plan { actions, conflicts, bytes }
}

/// One line of a sum file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sum { pub digest: Digest, pub path: Vec<u8> }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumError { pub line: usize }

/// Reads a `sha256sum`-style file: `<64 hex>  <path>` (or ` *<path>` for binary mode), or the
/// BSD form `SHA256 (<path>) = <64 hex>`. Blank lines and `#` comments are skipped.
pub fn parse_sums(raw: &[u8]) -> Result<Vec<Sum>, SumError> {
    let mut out = Vec::new();
    for (n, l) in raw.split(|b| *b == b'\n').enumerate() {
        let l = l.strip_suffix(b"\r").unwrap_or(l);
        if l.trim_ascii().is_empty() || l.starts_with(b"#") { continue; }
        let err = SumError { line: n + 1 };
        if let Some(rest) = l.strip_prefix(b"SHA256 (") {
            let close = (0..rest.len().saturating_sub(3))
                .rev()
                .find(|&i| rest[i] == b')' && rest[i + 1] == b' ' && rest[i + 2] == b'=' && rest[i + 3] == b' ')
                .ok_or(err)?;
            out.push(Sum { digest: from_hex(&rest[close + 4..]).ok_or(err)?, path: rest[..close].to_vec() });
            continue;
        }
        if l.len() < 67 || l[64] != b' ' || (l[65] != b' ' && l[65] != b'*') { return Err(err); }
        out.push(Sum { digest: from_hex(&l[..64]).ok_or(err)?, path: l[66..].to_vec() });
    }
    Ok(out)
}

/// Writes a `sha256sum`-compatible file.
pub fn write_sums(sums: &[Sum]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in sums {
        out.extend_from_slice(&to_hex(&s.digest));
        out.extend_from_slice(b"  ");
        out.extend_from_slice(&s.path);
        out.push(b'\n');
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check { Ok, Mismatch, Missing }

/// Checks each listed file; paths are relative to the sum file's folder, `read` resolves them.
pub fn verify(sums: &[Sum], read: &mut dyn ReadAt) -> Vec<Check> {
    sums.iter().map(|s| match hash_file(read, &s.path) {
        Some(d) if d == s.digest => Check::Ok,
        Some(_) => Check::Mismatch,
        None => Check::Missing,
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::mem::MemFs;
    use crate::hash::sha256;
    use alloc::collections::BTreeMap;
    use alloc::vec;

    fn tree(n: usize) -> Vec<Entry> {
        let mut v = vec![Entry::dir(b"docs"), Entry::dir(b"docs/old"), Entry::dir(b"src")];
        for i in 0..n {
            let dir = ["docs", "docs/old", "src"][i % 3];
            v.push(Entry::file(alloc::format!("{dir}/f{i:03}.txt").as_bytes(), 100 + i as u64, 1_000_000 + i as u64));
        }
        v
    }

    fn statuses(rows: &[Row]) -> BTreeMap<Status, usize> {
        let mut m = BTreeMap::new();
        for r in rows { *m.entry(r.status).or_default() += 1; }
        m
    }

    #[test]
    fn one_changed_among_many() {
        let left = tree(300);
        let mut right = left.clone();
        let i = right.iter().position(|e| e.path == b"docs/old/f151.txt").unwrap();
        right[i].mtime += 3600;
        right[i].size += 1;
        let rows = compare(&left, &right, Method::SizeTime { tolerance: 2 }, None);
        assert_eq!(rows.len(), 303);
        let changed: Vec<&Row> = rows.iter().filter(|r| r.status != Status::Same).collect();
        let paths: Vec<&[u8]> = changed.iter().map(|r| &r.path[..]).collect();
        assert_eq!(paths, [&b"docs"[..], b"docs/old", b"docs/old/f151.txt"]);
        assert_eq!(changed[2].status, Status::NewerRight);
        assert_eq!(changed[0].status, Status::Differs, "folders show what's in them");
        // Mirroring copies exactly that file.
        let p = plan(&rows, Mode::MirrorRightToLeft, None, 2);
        assert_eq!(p.actions, [Action::CopyTo(Side::Left, b"docs/old/f151.txt".to_vec())]);
        assert_eq!(p.bytes, 252);
        let p = plan(&rows, Mode::MirrorLeftToRight, None, 2);
        assert_eq!(p.actions, [Action::CopyTo(Side::Right, b"docs/old/f151.txt".to_vec())]);
        let p = plan(&rows, Mode::TwoWay, None, 2);
        assert_eq!(p.actions, [Action::CopyTo(Side::Left, b"docs/old/f151.txt".to_vec())]);
        // Within the tolerance a time difference alone is the same (FAT keeps 2 s).
        let mut r2 = left.clone();
        r2[5].mtime += 2;
        assert!(compare(&left, &r2, Method::SizeTime { tolerance: 2 }, None).iter().all(|r| r.status == Status::Same));
    }

    #[test]
    fn content_comparison() {
        let mut lfs = MemFs::default();
        let mut rfs = MemFs::default();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for i in 0..50u32 {
            let p = alloc::format!("f{i}");
            let d: Vec<u8> = (0..1000u32).map(|k| (k * i) as u8).collect();
            lfs.add(p.as_bytes(), &d);
            let mut rd = d.clone();
            if i == 17 { rd[500] ^= 0xff; } // same size and time, different bytes
            rfs.add(p.as_bytes(), &rd);
            // Times differ for i == 3 but the contents don't.
            left.push(Entry::file(p.as_bytes(), 1000, 5000));
            right.push(Entry::file(p.as_bytes(), 1000, if i == 3 { 9000 } else { 5000 }));
        }
        left.push(Entry::file(b"gone", 1, 1));
        right.push(Entry::file(b"gone", 1, 1));
        let mut rd = Readers { left: &mut lfs, right: &mut rfs };
        let rows = compare(&left, &right, Method::Content, Some(&mut rd));
        let s = statuses(&rows);
        assert_eq!(s[&Status::Same], 49);
        assert_eq!(s[&Status::Differs], 1);
        assert_eq!(s[&Status::Unreadable], 1);
        assert_eq!(rows.iter().find(|r| r.status == Status::Differs).unwrap().path, b"f17");
        // By size and time the opposite file looks changed.
        let rows2 = compare(&left, &right, Method::SizeTime { tolerance: 0 }, None);
        assert_eq!(rows2.iter().filter(|r| r.status != Status::Same).map(|r| &r.path[..]).collect::<Vec<_>>(), [&b"f3"[..]]);
    }

    #[test]
    fn mirror_plans() {
        let left = vec![
            Entry::dir(b"a"), Entry::file(b"a/1", 10, 5), Entry::dir(b"a/new"), Entry::file(b"a/new/x", 3, 5),
            Entry::file(b"b", 7, 9), Entry::file(b"kind", 1, 1),
        ];
        let right = vec![
            Entry::dir(b"a"), Entry::file(b"a/1", 10, 5), Entry::file(b"b", 7, 2),
            Entry::dir(b"junk"), Entry::file(b"junk/y", 1, 1), Entry::dir(b"junk/z"), Entry::file(b"junk/z/w", 1, 1),
            Entry::dir(b"kind"), Entry::file(b"kind/k", 1, 1),
        ];
        let rows = compare(&left, &right, Method::SizeTime { tolerance: 0 }, None);
        let p = plan(&rows, Mode::MirrorLeftToRight, None, 0);
        assert_eq!(p.actions, vec![
            Action::Delete(Side::Right, b"kind".to_vec()),
            Action::Delete(Side::Right, b"junk".to_vec()),
            Action::MakeDir(Side::Right, b"a/new".to_vec()),
            Action::CopyTo(Side::Right, b"a/new/x".to_vec()),
            Action::CopyTo(Side::Right, b"b".to_vec()),
            Action::CopyTo(Side::Right, b"kind".to_vec()),
        ]);
        assert_eq!(p.bytes, 3 + 7 + 1);
        let p = plan(&rows, Mode::MirrorRightToLeft, None, 0);
        assert_eq!(p.actions, vec![
            Action::Delete(Side::Left, b"kind".to_vec()),
            Action::Delete(Side::Left, b"a/new".to_vec()),
            Action::CopyTo(Side::Left, b"b".to_vec()),
            Action::MakeDir(Side::Left, b"junk".to_vec()),
            Action::CopyTo(Side::Left, b"junk/y".to_vec()),
            Action::MakeDir(Side::Left, b"junk/z".to_vec()),
            Action::CopyTo(Side::Left, b"junk/z/w".to_vec()),
            Action::MakeDir(Side::Left, b"kind".to_vec()),
            Action::CopyTo(Side::Left, b"kind/k".to_vec()),
        ]);
        // Two-way without a baseline never deletes.
        let p = plan(&rows, Mode::TwoWay, None, 0);
        assert!(p.actions.iter().all(|a| !matches!(a, Action::Delete(..))));
        assert_eq!(p.conflicts.len(), 1);
        assert_eq!(p.conflicts[0].path, b"kind");
    }

    #[test]
    fn two_way_with_baseline() {
        let base_tree = vec![
            Entry::dir(b"d"), Entry::file(b"d/a", 1, 100), Entry::file(b"d/b", 2, 100), Entry::file(b"c", 3, 100),
            Entry::file(b"del-left", 4, 100), Entry::file(b"del-right", 5, 100), Entry::file(b"both", 6, 100),
        ];
        let rows0 = compare(&base_tree, &base_tree, Method::SizeTime { tolerance: 0 }, None);
        let base = Baseline::from_rows(&rows0);
        assert_eq!(base.len(), 7);
        let base = Baseline::from_bytes(&base.to_bytes()).unwrap();
        // Since then: left edited d/a and deleted del-left, right edited c and deleted del-right,
        // both edited "both", and right added "new".
        let mut left = base_tree.clone();
        left[1].mtime = 200;
        left.retain(|e| e.path != b"del-left");
        let i = left.iter().position(|e| e.path == b"both").unwrap();
        left[i].mtime = 300;
        let mut right = base_tree.clone();
        right[3].mtime = 250;
        right[3].size = 30;
        right.retain(|e| e.path != b"del-right");
        let i = right.iter().position(|e| e.path == b"both").unwrap();
        right[i].mtime = 400;
        right.push(Entry::file(b"new", 9, 500));
        let rows = compare(&left, &right, Method::SizeTime { tolerance: 0 }, None);
        let p = plan(&rows, Mode::TwoWay, Some(&base), 0);
        assert_eq!(p.actions, vec![
            Action::Delete(Side::Left, b"del-right".to_vec()),
            Action::Delete(Side::Right, b"del-left".to_vec()),
            Action::CopyTo(Side::Left, b"c".to_vec()),
            Action::CopyTo(Side::Right, b"d/a".to_vec()),
            Action::CopyTo(Side::Left, b"new".to_vec()),
        ]);
        assert_eq!(p.conflicts, [Conflict { path: b"both".to_vec(), status: Status::NewerRight, newer: Some(Side::Right) }]);
        // Without the baseline the deletions would come back as copies instead.
        let p = plan(&rows, Mode::TwoWay, None, 0);
        assert!(p.actions.contains(&Action::CopyTo(Side::Left, b"del-left".to_vec())));
        assert!(p.conflicts.is_empty());
    }

    #[test]
    fn sum_files() {
        let mut fs = MemFs::default();
        fs.add(b"a.txt", b"hello\n");
        fs.add(b"dir/b b.bin", b"\x00\x01");
        let sums = vec![
            Sum { digest: sha256(b"hello\n"), path: b"a.txt".to_vec() },
            Sum { digest: sha256(b"\x00\x01"), path: b"dir/b b.bin".to_vec() },
            Sum { digest: sha256(b"x"), path: b"missing".to_vec() },
        ];
        let text = write_sums(&sums);
        assert!(text.starts_with(b"5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03  a.txt\n"));
        assert_eq!(parse_sums(&text).unwrap(), sums);
        assert_eq!(verify(&sums, &mut fs), [Check::Ok, Check::Ok, Check::Missing]);
        fs.add(b"a.txt", b"hellO\n");
        assert_eq!(verify(&sums, &mut fs)[0], Check::Mismatch);
        let bsd = b"# made elsewhere\r\nSHA256 (we(ird) = name) = 5891B5B522D5DF086D0FF0B110FBD9D21BB4FC7163AF34D08286A2E846F6BE03\r\n\n5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03 *bin\n";
        let p = parse_sums(bsd).unwrap();
        assert_eq!(p[0].path, b"we(ird) = name");
        assert_eq!(p[1].path, b"bin");
        assert_eq!(parse_sums(b"abc  file\n"), Err(SumError { line: 1 }));
        assert_eq!(parse_sums(b"\nzz5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be  x\n"), Err(SumError { line: 2 }));
    }

    fn oracle_filter_shadowed_deletes(deletes: &[(Side, Vec<u8>)]) -> Vec<(Side, Vec<u8>)> {
        let mut sorted = deletes.to_vec();
        sorted.sort_by(|a, b| b.1.cmp(&a.1));
        let mut out = Vec::new();
        for (i, (s, p)) in sorted.iter().enumerate() {
            if sorted
                .iter()
                .enumerate()
                .any(|(j, (s2, q))| j != i && s2 == s && q.len() < p.len() && is_within(p, q))
            {
                continue;
            }
            out.push((*s, p.clone()));
        }
        out
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn gen_random_deletes(n: usize, seed: u64) -> Vec<(Side, Vec<u8>)> {
        const SEGS: [&str; 12] = [
            "a", "a-b", "a.txt", "ab", "foo", "foobar", "dir", "sub-1", "sub.2", "café", "日本語", "x_y",
        ];
        let mut rng = seed;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let side = if (xorshift64(&mut rng) & 1) == 0 { Side::Left } else { Side::Right };
            let depth = 1 + (xorshift64(&mut rng) as usize % 5);
            let mut path = alloc::string::String::new();
            if (xorshift64(&mut rng) & 31) == 0 {
                path.push('/');
            }
            for d in 0..depth {
                if d > 0 {
                    path.push('/');
                }
                let seg = SEGS[xorshift64(&mut rng) as usize % SEGS.len()];
                path.push_str(seg);
                if d + 1 == depth && (xorshift64(&mut rng) & 3) == 0 {
                    path.push_str(alloc::format!("{i}").as_str());
                }
            }
            if (xorshift64(&mut rng) & 15) == 0 {
                path.push('/');
            }
            out.push((side, path.into_bytes()));
        }
        out
    }

    #[test]
    fn shadowed_deletes_matches_quadratic_oracle() {
        let edge_paths: &[&[u8]] = &[
            b"",
            b"/",
            b"//",
            b"a",
            b"a/",
            b"a//",
            b"a-b",
            b"a.txt",
            b"a\x00x",
            b"a/c",
            b"a/c/d",
            b"a/c-d",
            b"a/c/d/e",
            b"ab",
            b"ab/c",
            b"foo",
            b"foobar",
            b"foobar/x",
            b"foo/bar",
            b"foo/bar/",
            b"foo/bar/baz",
            "café".as_bytes(),
            "café-noir".as_bytes(),
            "café.md".as_bytes(),
            "café/latte".as_bytes(),
            "日本語".as_bytes(),
            "日本語-2".as_bytes(),
            "日本語/ファイル".as_bytes(),
        ];

        // Edge cases without empty root (so non-empty edge cases actually exercise shadowing).
        let mut edge_no_root: Vec<(Side, Vec<u8>)> = Vec::new();
        for &p in edge_paths {
            if p.is_empty() { continue; }
            edge_no_root.push((Side::Left, p.to_vec()));
            edge_no_root.push((Side::Right, p.to_vec()));
        }
        // Include duplicate on same side to verify equal-length retention parity.
        edge_no_root.push((Side::Left, b"a".to_vec()));
        let expected = oracle_filter_shadowed_deletes(&edge_no_root);
        let mut actual = edge_no_root.clone();
        filter_shadowed_deletes(&mut actual);
        assert_eq!(actual, expected, "edge-case deletes without empty root must match oracle");

        // Edge cases with empty root on Left only (Right must be unaffected).
        let mut edge_with_root = edge_no_root.clone();
        edge_with_root.push((Side::Left, Vec::new()));
        let expected_root = oracle_filter_shadowed_deletes(&edge_with_root);
        let mut actual_root = edge_with_root.clone();
        filter_shadowed_deletes(&mut actual_root);
        assert_eq!(actual_root, expected_root, "empty-root delete on Left must shadow only Left");

        // Targeted ASCII ordering trap: "a" < "a-b" < "a.txt" < "a/c".
        let trap = vec![
            (Side::Right, b"a".to_vec()),
            (Side::Right, b"a-b".to_vec()),
            (Side::Right, b"a.txt".to_vec()),
            (Side::Right, b"a/c".to_vec()),
            (Side::Right, b"a/c/d".to_vec()),
            (Side::Right, b"ab/c".to_vec()),
            (Side::Right, b"foo".to_vec()),
            (Side::Right, b"foobar".to_vec()),
        ];
        let expected_trap = oracle_filter_shadowed_deletes(&trap);
        let mut actual_trap = trap.clone();
        filter_shadowed_deletes(&mut actual_trap);
        assert_eq!(actual_trap, expected_trap);
        assert_eq!(
            actual_trap,
            vec![
                (Side::Right, b"foobar".to_vec()),
                (Side::Right, b"foo".to_vec()),
                (Side::Right, b"ab/c".to_vec()),
                (Side::Right, b"a.txt".to_vec()),
                (Side::Right, b"a-b".to_vec()),
                (Side::Right, b"a".to_vec()),
            ]
        );

        // Trailing slash without bare parent.
        let slash_case = vec![
            (Side::Left, b"a/".to_vec()),
            (Side::Left, b"a-b".to_vec()),
            (Side::Left, b"a/c".to_vec()),
            (Side::Left, b"a//d".to_vec()),
            (Side::Left, b"ab/c".to_vec()),
        ];
        let expected_slash = oracle_filter_shadowed_deletes(&slash_case);
        let mut actual_slash = slash_case.clone();
        filter_shadowed_deletes(&mut actual_slash);
        assert_eq!(actual_slash, expected_slash);

        // 5,000+ randomized nested deletes verified against exact O(N^2) oracle.
        let random_cases = gen_random_deletes(5_200, 0xC5_1004_C02E_5EED);
        let expected_rand = oracle_filter_shadowed_deletes(&random_cases);
        let mut actual_rand = random_cases;
        filter_shadowed_deletes(&mut actual_rand);
        assert_eq!(actual_rand, expected_rand, "5,200 randomized nested deletes must match oracle identically");
    }

    #[test]
    fn dup_paths_and_unsorted_baseline_last_wins() {
        let left = vec![
            Entry::file(b"z", 1, 10),
            Entry::file(b"a", 1, 10),
            Entry::file(b"a", 99, 20),
        ];
        let right = vec![
            Entry::file(b"a", 99, 20),
            Entry::file(b"z", 2, 10),
            Entry::file(b"z", 1, 10),
        ];
        let rows = compare(&left, &right, Method::SizeTime { tolerance: 0 }, None);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].path, b"a");
        assert_eq!(rows[0].left.as_ref().unwrap().size, 99);
        assert_eq!(rows[0].status, Status::Same);
        assert_eq!(rows[1].path, b"z");
        assert_eq!(rows[1].right.as_ref().unwrap().size, 1);
        assert_eq!(rows[1].status, Status::Same);

        let raw = b"loom-sync 1\nz\\tfile\tf\t1\t10\na\\\\b\tf\t2\t20\na\\\\b\tf\t7\t30\n";
        let b = Baseline::from_bytes(raw).unwrap();
        assert_eq!(b.len(), 2);
        assert!(!b.changed(b"a\\b", Some(&Entry::file(b"a\\b", 7, 30)), 0));
        assert!(b.changed(b"a\\b", Some(&Entry::file(b"a\\b", 2, 20)), 0));
        assert!(!b.changed(b"z\tfile", Some(&Entry::file(b"z\tfile", 1, 10)), 0));
        let rt = Baseline::from_bytes(&b.to_bytes()).unwrap();
        assert_eq!(rt, b);

        assert_eq!(parse_sums(b"SHA256 () = 5891B5B522D5DF086D0FF0B110FBD9D21BB4FC7163AF34D08286A2E846F6BE03\n").unwrap()[0].path, b"");
        assert_eq!(parse_sums(b"SHA256 (x) = bad\n"), Err(SumError { line: 1 }));
    }

    #[test]
    fn covered_set_matches_quadratic_oracle() {
        let candidates: &[&[u8]] = &[
            b"", b"/", b"//", b"a", b"a/", b"a//", b"a-b", b"a.txt", b"a/c", b"a/c/d",
            b"ab", b"ab/c", b"foo", b"foobar", b"foobar/z", b"foo/bar", b"foo/bar/",
            "café".as_bytes(), "café-noir".as_bytes(), "café/latte".as_bytes(),
        ];
        let mut set = CoveredSet::new();
        let mut oracle: BTreeSet<&[u8]> = BTreeSet::new();
        for &ins in candidates {
            for &q in candidates {
                let expected = oracle.iter().any(|c| is_within(q, c) && c.len() < q.len());
                assert_eq!(set.covers_strict(q), expected, "mismatch querying {:?} after {:?}", q, ins);
            }
            if ins.is_empty() { continue; }
            set.insert(ins);
            oracle.insert(ins);
        }
        // Check empty root last.
        set.insert(b"");
        oracle.insert(b"");
        for &q in candidates {
            let expected = oracle.iter().any(|c| is_within(q, c) && c.len() < q.len());
            assert_eq!(set.covers_strict(q), expected, "mismatch querying {:?} with empty root", q);
        }
        // Randomized sequence of 2,000 inserts/queries.
        let ops = gen_random_deletes(2_000, 0xC0DE_CAFE_1234_5678);
        let mut rset = CoveredSet::new();
        let mut roracle: Vec<Vec<u8>> = Vec::new();
        for (i, (_, p)) in ops.iter().enumerate() {
            let expected = roracle.iter().any(|c| is_within(p, c) && c.len() < p.len());
            assert_eq!(rset.covers_strict(p), expected, "random mismatch at {i} for {:?}", p);
            if i % 3 == 0 {
                rset.insert(p);
                roracle.push(p.clone());
            }
        }
    }

    #[test]
    fn compare_propagates_differs_past_ascii_dash_and_dot_siblings() {
        let left = vec![
            Entry::dir(b"a"),
            Entry::file(b"a-b", 10, 100),
            Entry::file(b"a.txt", 10, 100),
            Entry::dir(b"a/c"),
            Entry::file(b"a/c/d", 5, 200),
            Entry::dir(b"ab"),
            Entry::file(b"ab/c", 1, 100),
            Entry::dir(b"foo"),
            Entry::dir(b"foobar"),
            Entry::file(b"foobar/x", 1, 100),
            Entry::dir("café".as_bytes()),
            Entry::file("café-noir".as_bytes(), 1, 100),
            Entry::file("café/latte".as_bytes(), 2, 100),
        ];
        let mut right = left.clone();
        // Change a/c/d and café/latte; leave a-b, a.txt, ab/c, foobar/x, café-noir identical.
        right.iter_mut().find(|e| e.path == b"a/c/d").unwrap().size = 99;
        right.iter_mut().find(|e| e.path == "café/latte".as_bytes()).unwrap().size = 99;
        // Also change foobar/x to prove "foo" is NOT falsely marked Differs.
        right.iter_mut().find(|e| e.path == b"foobar/x").unwrap().size = 99;

        let rows = compare(&left, &right, Method::SizeTime { tolerance: 0 }, None);
        let status_of = |p: &[u8]| rows.iter().find(|r| r.path == p).unwrap().status;

        assert_eq!(status_of(b"a"), Status::Differs, "a-b and a.txt must not hide a/c/d");
        assert_eq!(status_of(b"a/c"), Status::Differs);
        assert_eq!(status_of(b"a-b"), Status::Same);
        assert_eq!(status_of(b"a.txt"), Status::Same);
        assert_eq!(status_of(b"ab"), Status::Same);
        assert_eq!(status_of(b"foo"), Status::Same, "foobar/x must not dirty foo");
        assert_eq!(status_of(b"foobar"), Status::Differs);
        assert_eq!(status_of("café".as_bytes()), Status::Differs);

        // Verify against full O(N^2) propagation oracle.
        for r in &rows {
            let is_dir_both = r.left.as_ref().is_some_and(|e| e.dir) && r.right.as_ref().is_some_and(|e| e.dir);
            if is_dir_both {
                let expected_differs = rows
                    .iter()
                    .any(|o| o.path != r.path && is_within(&o.path, &r.path) && o.status != Status::Same);
                assert_eq!(r.status == Status::Differs, expected_differs, "dir {:?}", r.path);
            }
        }
    }

    #[test]
    fn bench_shadowed_deletes_and_plan_print_only() {
        let n = 5_000usize;
        let mut deletes = Vec::with_capacity(n);
        for i in 0..n {
            // Mostly distinct top-level entries interleaved with dash/dot siblings (worst case for O(N^2)).
            let p = alloc::format!("item-{i:05}/file-{i:05}.bin");
            deletes.push((Side::Right, p.into_bytes()));
        }
        let t0 = std::time::Instant::now();
        let before = oracle_filter_shadowed_deletes(core::hint::black_box(&deletes));
        let dt_before = t0.elapsed();

        let t1 = std::time::Instant::now();
        let mut after = deletes.clone();
        filter_shadowed_deletes(core::hint::black_box(&mut after));
        let dt_after = t1.elapsed();

        assert_eq!(after, before);

        // End-to-end compare + plan benchmark with 5,000 extra right-side files under dirs.
        let mut left = Vec::with_capacity(1);
        left.push(Entry::dir(b"root"));
        let mut right = Vec::with_capacity(n + 1);
        right.push(Entry::dir(b"root"));
        for i in 0..n {
            let p = alloc::format!("root/d{i:05}/f.bin");
            right.push(Entry::dir(alloc::format!("root/d{i:05}").as_bytes()));
            right.push(Entry::file(p.as_bytes(), 1024, 100));
        }
        let t2 = std::time::Instant::now();
        let rows = compare(core::hint::black_box(&left), core::hint::black_box(&right), Method::SizeTime { tolerance: 0 }, None);
        let dt_compare = t2.elapsed();

        let t3 = std::time::Instant::now();
        let p = plan(core::hint::black_box(&rows), Mode::MirrorLeftToRight, None, 0);
        let dt_plan = t3.elapsed();
        assert_eq!(p.actions.len(), n);

        let speedup = dt_before.as_secs_f64() / dt_after.as_secs_f64().max(1e-9);
        std::println!(
            "BENCH loom-core compare (N={n}): shadowed_deletes BEFORE={dt_before:?} AFTER={dt_after:?} ({speedup:.1}x) | compare={dt_compare:?} | plan={dt_plan:?}"
        );
    }
}
