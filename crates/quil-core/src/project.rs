// SPDX-License-Identifier: GPL-3.0-only
//! The project folder: walking it, the file tree beside the editor, and search and
//! replace across every file in it. The folder is reached through [`Fs`], so the same
//! code runs over Files on SexOS and over memory in the host tests.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry { pub name: Vec<u8>, pub dir: bool, pub size: u64 }

pub trait Fs {
    fn list(&mut self, path: &[u8]) -> Option<Vec<Entry>>;
    fn read(&mut self, path: &[u8]) -> Option<Vec<u8>>;
    fn write(&mut self, path: &[u8], data: &[u8]) -> bool;
    /// Optional unique directory identifier `(dev, ino)` used to break symlink cycles.
    fn dir_id(&mut self, _path: &[u8]) -> Option<(u64, u64)> { None }
}

/// Folders a walk never enters (build output and version-control stores).
pub const SKIP: &[&[u8]] = &[b".git", b"target", b"node_modules", b".hg", b".svn", b"__pycache__", b".cache"];
/// Files bigger than this are left out of project search.
pub const SEARCH_MAX: u64 = 8 << 20;
/// Maximum directory nesting depth visited by `walk` and `Tree::add` (breaks symlink cycles).
pub const MAX_WALK_DEPTH: usize = 64;
/// Maximum `.gitignore` file size read during `walk`.
pub const MAX_GITIGNORE_BYTES: usize = 64 << 10;
/// Maximum `.gitignore` patterns kept per walk.
pub const MAX_GITIGNORE_RULES: usize = 512;

pub fn join(dir: &[u8], name: &[u8]) -> Vec<u8> {
    if name.is_empty() { return dir.to_vec(); }
    if dir.is_empty() { return name.to_vec(); }
    let mut p = dir.to_vec();
    if !p.is_empty() && !p.ends_with(b"/") { p.push(b'/'); }
    p.extend_from_slice(name);
    p
}

/// Every file under `root`, as paths relative to it, sorted; at most `limit`.
/// Honors top-level `.gitignore` rules (plus [`SKIP`]), bounds nesting depth to
/// [`MAX_WALK_DEPTH`], and tracks visited `(dev, ino)` / relative paths to break cycles.
pub fn walk(fs: &mut dyn Fs, root: &[u8], limit: usize) -> Vec<(Vec<u8>, u64)> {
    let ignore_rules = fs
        .read(&join(root, b".gitignore"))
        .map(|b| parse_gitignore(&b[..b.len().min(MAX_GITIGNORE_BYTES)]))
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut visited_dirs: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut visited_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut stack: Vec<(Vec<u8>, usize)> = alloc::vec![(Vec::new(), 0)];
    while let Some((rel, depth)) = stack.pop() {
        if depth > MAX_WALK_DEPTH || !visited_paths.insert(rel.clone()) {
            continue;
        }
        let full_dir = join(root, &rel);
        if let Some(id) = fs.dir_id(&full_dir) {
            if !visited_dirs.insert(id) {
                continue;
            }
        }
        let Some(mut entries) = fs.list(&full_dir) else { continue };
        entries.sort_by(|a, b| b.name.cmp(&a.name));
        for e in entries {
            if e.name.is_empty() || e.name == b"." || e.name == b".." { continue; }
            if e.name.first() == Some(&b'.') && e.name != b".github" && e.dir { continue; }
            let p = if rel.is_empty() { e.name.clone() } else { join(&rel, &e.name) };
            if e.dir {
                if depth < MAX_WALK_DEPTH && !SKIP.contains(&&e.name[..]) && !is_ignored(&p, true, &ignore_rules) {
                    stack.push((p, depth + 1));
                }
            } else if !is_ignored(&p, false, &ignore_rules) {
                out.push((p, e.size));
                if out.len() >= limit { out.sort(); return out; }
            }
        }
    }
    out.sort();
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoreRule {
    pub negated: bool,
    pub dir_only: bool,
    pub anchored: bool,
    pub pattern: Vec<u8>,
}

/// Parses `.gitignore`-style patterns (comments, blank lines, `!` negation, trailing `/`,
/// leading `/`, and `*` wildcards), bounded to [`MAX_GITIGNORE_BYTES`] and [`MAX_GITIGNORE_RULES`].
pub fn parse_gitignore(content: &[u8]) -> Vec<IgnoreRule> {
    let bounded = &content[..content.len().min(MAX_GITIGNORE_BYTES)];
    let mut rules = Vec::new();
    for raw in bounded.split(|&b| b == b'\n') {
        if rules.len() >= MAX_GITIGNORE_RULES {
            break;
        }
        let mut line = raw.strip_suffix(b"\r").unwrap_or(raw);
        while let Some(rest) = line.strip_suffix(b" ") {
            line = rest;
        }
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let (negated, line) = match line.strip_prefix(b"!") {
            Some(r) => (true, r),
            None => (false, line),
        };
        if line.is_empty() {
            continue;
        }
        let (dir_only, line) = match line.strip_suffix(b"/") {
            Some(r) => (true, r),
            None => (false, line),
        };
        let (anchored, line) = match line.strip_prefix(b"/") {
            Some(r) => (true, r),
            None => (line.contains(&b'/'), line),
        };
        if !line.is_empty() {
            rules.push(IgnoreRule { negated, dir_only, anchored, pattern: line.to_vec() });
        }
    }
    rules
}

/// Matches a simple glob pattern supporting `*` and `?` without allocating.
pub fn glob_match(pattern: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_t = 0usize;
    while ti < text.len() {
        if pi < pattern.len() && (pattern[pi] == b'?' || pattern[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pattern.len() && pattern[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == b'*' {
        pi += 1;
    }
    pi == pattern.len()
}

pub fn is_ignored(rel_path: &[u8], is_dir: bool, rules: &[IgnoreRule]) -> bool {
    let base = rel_path.rsplit(|&b| b == b'/').next().unwrap_or(rel_path);
    let mut ignored = false;
    for r in rules {
        if r.dir_only && !is_dir {
            continue;
        }
        let hit = if r.anchored {
            glob_match(&r.pattern, rel_path)
        } else {
            glob_match(&r.pattern, base)
                || rel_path.split(|&b| b == b'/').any(|seg| glob_match(&r.pattern, seg))
        };
        if hit {
            ignored = !r.negated;
        }
    }
    ignored
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Query { pub needle: Vec<u8>, pub fold_case: bool, pub whole_word: bool }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit { pub path: Vec<u8>, pub offset: usize, pub line: usize, pub col: usize, pub preview: Vec<u8> }

fn word_byte(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80 }

/// Offsets of every match of `q` in `text`.
/// Case-insensitive search uses zero-alloc SIMD `memchr2` scanning rather than
/// cloning and lowercasing the entire file.
pub fn matches(text: &[u8], q: &Query) -> Vec<usize> {
    let mut out = Vec::new();
    let nlen = q.needle.len();
    if nlen == 0 || text.len() < nlen { return out; }
    if q.fold_case {
        let lo = q.needle[0].to_ascii_lowercase();
        let hi = q.needle[0].to_ascii_uppercase();
        let mut from = 0usize;
        while from + nlen <= text.len() {
            let rel = if lo == hi {
                memchr::memchr(lo, &text[from..])
            } else {
                memchr::memchr2(lo, hi, &text[from..])
            };
            let Some(delta) = rel else { break };
            let at = from + delta;
            if at + nlen > text.len() { break; }
            if text[at..at + nlen].eq_ignore_ascii_case(&q.needle) {
                if q.whole_word {
                    let before = at > 0 && word_byte(text[at - 1]);
                    let after = text.get(at + nlen).is_some_and(|b| word_byte(*b));
                    if before || after {
                        from = at + 1;
                        continue;
                    }
                }
                out.push(at);
                from = at + nlen;
            } else {
                from = at + 1;
            }
        }
        return out;
    }
    for at in memchr::memmem::find_iter(text, &q.needle) {
        if q.whole_word {
            let before = at > 0 && word_byte(text[at - 1]);
            let after = text.get(at + nlen).is_some_and(|b| word_byte(*b));
            if before || after { continue; }
        }
        if out.last().is_some_and(|l: &usize| at < l + nlen) { continue; }
        out.push(at);
    }
    out
}

/// Searches every file under `root`; files that aren't text (a NUL byte in the first
/// 8 KiB) are skipped. Returns the hits (at most `limit`) and how many files were read.
pub fn search(fs: &mut dyn Fs, root: &[u8], q: &Query, limit: usize) -> (Vec<Hit>, usize) {
    search_filtered(fs, root, q, None, limit)
}

/// Like [`search`], optionally filtering paths by a glob pattern (e.g. `b"*.rs"`).
pub fn search_filtered(
    fs: &mut dyn Fs,
    root: &[u8],
    q: &Query,
    path_glob: Option<&[u8]>,
    limit: usize,
) -> (Vec<Hit>, usize) {
    let files = walk(fs, root, 200_000);
    let mut hits = Vec::new();
    let mut read = 0;
    for (path, size) in files {
        if size > SEARCH_MAX { continue; }
        if let Some(g) = path_glob {
            let base = path.rsplit(|&b| b == b'/').next().unwrap_or(&path);
            if !glob_match(g, &path) && !glob_match(g, base) {
                continue;
            }
        }
        let Some(text) = fs.read(&join(root, &path)) else { continue };
        read += 1;
        if memchr::memchr(0, &text[..text.len().min(8192)]).is_some() { continue; }
        let found = matches(&text, q);
        if found.is_empty() { continue; }
        let (mut line, mut counted) = (0usize, 0usize);
        for at in found {
            line += memchr::memchr_iter(b'\n', &text[counted..at]).count();
            counted = at;
            let ls = memchr::memrchr(b'\n', &text[..at]).map_or(0, |i| i + 1);
            let le = memchr::memchr(b'\n', &text[at..]).map_or(text.len(), |i| at + i);
            let col = text[ls..at].iter().filter(|c| **c & 0xC0 != 0x80).count();
            let start = ls.max(at.saturating_sub(60));
            hits.push(Hit { path: path.clone(), offset: at, line, col, preview: text[start..le.min(at + 120)].to_vec() });
            if hits.len() >= limit { return (hits, read); }
        }
    }
    (hits, read)
}

/// Replaces every match in every file that has one; returns (files changed, replacements).
pub fn replace_all(fs: &mut dyn Fs, root: &[u8], q: &Query, with: &[u8]) -> (usize, usize) {
    let mut files = 0;
    let mut total = 0;
    for (path, size) in walk(fs, root, 200_000) {
        if size > SEARCH_MAX { continue; }
        let full = join(root, &path);
        let Some(text) = fs.read(&full) else { continue };
        if memchr::memchr(0, &text[..text.len().min(8192)]).is_some() { continue; }
        let found = matches(&text, q);
        if found.is_empty() { continue; }
        let mut out = Vec::with_capacity(text.len());
        let mut last = 0;
        for at in &found { out.extend_from_slice(&text[last..*at]); out.extend_from_slice(with); last = at + q.needle.len(); }
        out.extend_from_slice(&text[last..]);
        if fs.write(&full, &out) { files += 1; total += found.len(); }
    }
    (files, total)
}

/// The file tree: which folders are open, and the rows that makes.
#[derive(Default)]
pub struct Tree {
    pub root: Vec<u8>,
    open: BTreeSet<Vec<u8>>,
    pub rows: Vec<Row>,
    pub selected: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row { pub path: Vec<u8>, pub name: Vec<u8>, pub dir: bool, pub depth: usize, pub open: bool }

impl Tree {
    pub fn new(root: &[u8]) -> Tree { Tree { root: root.to_vec(), ..Tree::default() } }
    pub fn refresh(&mut self, fs: &mut dyn Fs) {
        self.rows.clear();
        let root = self.root.clone();
        self.add(fs, &root, b"", 0);
        self.selected = self.selected.min(self.rows.len().saturating_sub(1));
    }
    fn add(&mut self, fs: &mut dyn Fs, root: &[u8], rel: &[u8], depth: usize) {
        if depth > MAX_WALK_DEPTH { return; }
        let Some(mut entries) = fs.list(&join(root, rel)) else { return };
        // Folders first, then names, case-insensitively.
        entries.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase())));
        for e in entries {
            if e.name == b".git" { continue; }
            let p = if rel.is_empty() { e.name.clone() } else { join(rel, &e.name) };
            let open = e.dir && self.open.contains(&p);
            self.rows.push(Row { path: p.clone(), name: e.name, dir: e.dir, depth, open });
            if open { self.add(fs, root, &p, depth + 1); }
        }
    }
    /// Opens or closes the folder at the selected row; returns the file's path when the
    /// row is a file.
    pub fn activate(&mut self, fs: &mut dyn Fs) -> Option<Vec<u8>> {
        let row = self.rows.get(self.selected)?.clone();
        if !row.dir { return Some(row.path); }
        if !self.open.remove(&row.path) { self.open.insert(row.path); }
        self.refresh(fs);
        None
    }
    pub fn up(&mut self) { self.selected = self.selected.saturating_sub(1); }
    pub fn down(&mut self) { if self.selected + 1 < self.rows.len() { self.selected += 1; } }
    /// Opens every folder on the way to `path` and selects it.
    pub fn reveal(&mut self, fs: &mut dyn Fs, path: &[u8]) {
        let mut at = 0;
        while let Some(i) = path[at..].iter().position(|b| *b == b'/') { self.open.insert(path[..at + i].to_vec()); at += i + 1; }
        self.refresh(fs);
        if let Some(i) = self.rows.iter().position(|r| r.path == path) { self.selected = i; }
    }
}
