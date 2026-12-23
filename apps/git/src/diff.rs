// SPDX-License-Identifier: GPL-3.0-only
//! Unified diff and `--stat` over `gix` (HEAD vs index for `--staged`, index vs worktree otherwise).
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gix::bstr::ByteSlice;

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const MAX_LCS_CELLS: usize = 262_144;
const CONTEXT_LINES: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileDiff {
    pub path: String,
    pub old_mode: Option<&'static str>,
    pub new_mode: Option<&'static str>,
    pub binary: bool,
    pub insertions: usize,
    pub deletions: usize,
    pub patch: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op<'a> {
    Equal(&'a str),
    Delete(&'a str),
    Insert(&'a str),
}

fn is_binary(data: &[u8]) -> bool {
    data[..data.len().min(8192)].contains(&0)
}

fn split_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let stripped = text.strip_suffix('\n').unwrap_or(text);
    stripped.split('\n').collect()
}

/// Validates a repository-relative path (rejects absolute paths, `..`, `.`, `.git`,
/// backslashes, and NUL bytes).
pub(crate) fn validate_rel_path(raw: &str) -> Res<std::path::PathBuf> {
    if raw.is_empty() || raw.starts_with('/') || raw.contains('\\') || raw.contains('\0') {
        return Err(format!("refusing unsafe repository path '{raw}'").into());
    }
    let mut out = std::path::PathBuf::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg == ".git" {
            return Err(format!("refusing unsafe repository path '{raw}'").into());
        }
        out.push(seg);
    }
    Ok(out)
}

fn edit_script<'a>(before: &[&'a str], after: &[&'a str]) -> Vec<Op<'a>> {
    let mut prefix = 0;
    while prefix < before.len() && prefix < after.len() && before[prefix] == after[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < before.len() - prefix
        && suffix < after.len() - prefix
        && before[before.len() - 1 - suffix] == after[after.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mid_a = &before[prefix..before.len() - suffix];
    let mid_b = &after[prefix..after.len() - suffix];

    let mut ops = Vec::with_capacity(before.len() + after.len());
    for &line in &before[..prefix] {
        ops.push(Op::Equal(line));
    }

    if !mid_a.is_empty() || !mid_b.is_empty() {
        let cells = (mid_a.len() + 1).saturating_mul(mid_b.len() + 1);
        if cells <= MAX_LCS_CELLS {
            let width = mid_b.len() + 1;
            let mut lcs = vec![0u32; cells];
            for i in (0..mid_a.len()).rev() {
                for j in (0..mid_b.len()).rev() {
                    lcs[i * width + j] = if mid_a[i] == mid_b[j] {
                        lcs[(i + 1) * width + j + 1] + 1
                    } else {
                        lcs[(i + 1) * width + j].max(lcs[i * width + j + 1])
                    };
                }
            }
            let (mut i, mut j) = (0, 0);
            while i < mid_a.len() || j < mid_b.len() {
                if i < mid_a.len() && j < mid_b.len() && mid_a[i] == mid_b[j] {
                    ops.push(Op::Equal(mid_a[i]));
                    i += 1;
                    j += 1;
                } else if i < mid_a.len()
                    && (j == mid_b.len() || lcs[(i + 1) * width + j] >= lcs[i * width + j + 1])
                {
                    ops.push(Op::Delete(mid_a[i]));
                    i += 1;
                } else {
                    ops.push(Op::Insert(mid_b[j]));
                    j += 1;
                }
            }
        } else {
            for &line in mid_a {
                ops.push(Op::Delete(line));
            }
            for &line in mid_b {
                ops.push(Op::Insert(line));
            }
        }
    }

    for &line in &before[before.len() - suffix..] {
        ops.push(Op::Equal(line));
    }
    ops
}

fn hunk_header(old_start_0: usize, old_len: usize, new_start_0: usize, new_len: usize) -> String {
    let old_s = if old_len == 0 { old_start_0 } else { old_start_0 + 1 };
    let new_s = if new_len == 0 { new_start_0 } else { new_start_0 + 1 };
    format!("@@ -{old_s},{old_len} +{new_s},{new_len} @@\n")
}

/// Computes a unified diff for one file pair (`None` represents absence).
pub fn unified_diff(
    path: &str,
    before: Option<(&[u8], &'static str)>,
    after: Option<(&[u8], &'static str)>,
    context: usize,
) -> Option<FileDiff> {
    let (old_bytes, old_mode) = match before {
        Some((b, m)) => (b, Some(m)),
        None => (&[][..], None),
    };
    let (new_bytes, new_mode) = match after {
        Some((b, m)) => (b, Some(m)),
        None => (&[][..], None),
    };
    if old_mode == new_mode && old_bytes == new_bytes {
        return None;
    }

    let mut patch = format!("diff --git a/{path} b/{path}\n");
    if old_mode.is_none() {
        if let Some(m) = new_mode {
            patch.push_str(&format!("new file mode {m}\n"));
        }
    } else if new_mode.is_none() {
        if let Some(m) = old_mode {
            patch.push_str(&format!("deleted file mode {m}\n"));
        }
    } else if old_mode != new_mode {
        patch.push_str(&format!(
            "old mode {}\nnew mode {}\n",
            old_mode.unwrap_or("100644"),
            new_mode.unwrap_or("100644")
        ));
    }

    if is_binary(old_bytes) || is_binary(new_bytes) {
        let a = if old_mode.is_none() { "/dev/null".to_string() } else { format!("a/{path}") };
        let b = if new_mode.is_none() { "/dev/null".to_string() } else { format!("b/{path}") };
        patch.push_str(&format!("Binary files {a} and {b} differ\n"));
        return Some(FileDiff { path: path.to_string(), old_mode, new_mode, binary: true, insertions: 0, deletions: 0, patch });
    }

    let old_text = String::from_utf8_lossy(old_bytes);
    let new_text = String::from_utf8_lossy(new_bytes);
    let old_lines = split_lines(&old_text);
    let new_lines = split_lines(&new_text);
    let ops = edit_script(&old_lines, &new_lines);

    let insertions = ops.iter().filter(|op| matches!(op, Op::Insert(_))).count();
    let deletions = ops.iter().filter(|op| matches!(op, Op::Delete(_))).count();

    let old_header = if old_mode.is_none() { "/dev/null".to_string() } else { format!("a/{path}") };
    let new_header = if new_mode.is_none() { "/dev/null".to_string() } else { format!("b/{path}") };
    if insertions == 0 && deletions == 0 {
        return Some(FileDiff { path: path.to_string(), old_mode, new_mode, binary: false, insertions: 0, deletions: 0, patch });
    }
    patch.push_str(&format!("--- {old_header}\n+++ {new_header}\n"));

    // Precompute (old_idx, new_idx) at each op index.
    let mut coords = Vec::with_capacity(ops.len() + 1);
    let (mut oi, mut ni) = (0usize, 0usize);
    coords.push((0, 0));
    for op in &ops {
        match op {
            Op::Equal(_) => {
                oi += 1;
                ni += 1;
            }
            Op::Delete(_) => oi += 1,
            Op::Insert(_) => ni += 1,
        }
        coords.push((oi, ni));
    }

    let changed: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, op)| (!matches!(op, Op::Equal(_))).then_some(idx))
        .collect();

    let mut groups: Vec<(usize, usize)> = Vec::new();
    for idx in changed {
        let start = idx.saturating_sub(context);
        let end = (idx + context + 1).min(ops.len());
        if let Some(last) = groups.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        groups.push((start, end));
    }

    let old_missing_nl = !old_bytes.is_empty() && !old_bytes.ends_with(b"\n");
    let new_missing_nl = !new_bytes.is_empty() && !new_bytes.ends_with(b"\n");

    for (start, end) in groups {
        let (os, ns) = coords[start];
        let (oe, ne) = coords[end];
        patch.push_str(&hunk_header(os, oe - os, ns, ne - ns));
        for (idx, op) in ops[start..end].iter().enumerate() {
            let abs = start + idx;
            let (cur_o, cur_n) = coords[abs];
            match op {
                Op::Equal(line) => {
                    patch.push(' ');
                    patch.push_str(line);
                    patch.push('\n');
                    if (old_missing_nl && cur_o + 1 == old_lines.len())
                        || (new_missing_nl && cur_n + 1 == new_lines.len())
                    {
                        if old_missing_nl && new_missing_nl {
                            patch.push_str("\\ No newline at end of file\n");
                        }
                    }
                }
                Op::Delete(line) => {
                    patch.push('-');
                    patch.push_str(line);
                    patch.push('\n');
                    if old_missing_nl && cur_o + 1 == old_lines.len() {
                        patch.push_str("\\ No newline at end of file\n");
                    }
                }
                Op::Insert(line) => {
                    patch.push('+');
                    patch.push_str(line);
                    patch.push('\n');
                    if new_missing_nl && cur_n + 1 == new_lines.len() {
                        patch.push_str("\\ No newline at end of file\n");
                    }
                }
            }
        }
    }

    Some(FileDiff { path: path.to_string(), old_mode, new_mode, binary: false, insertions, deletions, patch })
}

pub fn format_stat(diffs: &[FileDiff]) -> String {
    if diffs.is_empty() {
        return String::new();
    }
    let max_path = diffs.iter().map(|d| d.path.len()).max().unwrap_or(0);
    let max_changes = diffs
        .iter()
        .map(|d| d.insertions + d.deletions)
        .max()
        .unwrap_or(0);
    let bar_max = 40usize;
    let mut out = String::new();
    let mut total_ins = 0usize;
    let mut total_del = 0usize;
    for d in diffs {
        total_ins += d.insertions;
        total_del += d.deletions;
        if d.binary {
            out.push_str(&format!(" {:<width$} | Bin\n", d.path, width = max_path));
            continue;
        }
        let n = d.insertions + d.deletions;
        let (plus_n, minus_n) = if max_changes > bar_max && n > 0 {
            let scaled = (n * bar_max + max_changes - 1) / max_changes;
            let p = (d.insertions * scaled + n / 2) / n;
            let p = if d.insertions > 0 && p == 0 { 1 } else { p };
            let m = scaled.saturating_sub(p);
            let m = if d.deletions > 0 && m == 0 { 1 } else { m };
            (p, m)
        } else {
            (d.insertions, d.deletions)
        };
        out.push_str(&format!(
            " {:<width$} | {:>4} {}{}\n",
            d.path,
            n,
            "+".repeat(plus_n),
            "-".repeat(minus_n),
            width = max_path
        ));
    }
    let files = diffs.len();
    let fword = if files == 1 { "file" } else { "files" };
    out.push_str(&format!(
        " {files} {fword} changed, {total_ins} insertions(+), {total_del} deletions(-)\n"
    ));
    out
}

fn mode_str(kind: gix::object::tree::EntryKind) -> &'static str {
    match kind {
        gix::object::tree::EntryKind::BlobExecutable => "100755",
        gix::object::tree::EntryKind::Link => "120000",
        _ => "100644",
    }
}

fn index_mode_str(mode: gix::index::entry::Mode) -> &'static str {
    if mode == gix::index::entry::Mode::FILE_EXECUTABLE {
        "100755"
    } else if mode == gix::index::entry::Mode::SYMLINK {
        "120000"
    } else {
        "100644"
    }
}

#[cfg(unix)]
fn worktree_mode_str(full: &Path) -> &'static str {
    use std::os::unix::fs::PermissionsExt;
    match std::fs::symlink_metadata(full) {
        Ok(md) if md.file_type().is_symlink() => "120000",
        Ok(md) if md.permissions().mode() & 0o111 != 0 => "100755",
        _ => "100644",
    }
}

#[cfg(not(unix))]
fn worktree_mode_str(_full: &Path) -> &'static str {
    "100644"
}

fn collect_tree_blobs(
    repo: &gix::Repository,
    tree_id: gix::ObjectId,
    prefix: &str,
    out: &mut BTreeMap<String, (gix::ObjectId, &'static str)>,
) -> Res<()> {
    let tree = repo.find_tree(tree_id)?;
    for entry in tree.iter() {
        let entry = entry?;
        let name = entry.filename().to_str_lossy();
        let path = if prefix.is_empty() { name.into_owned() } else { format!("{prefix}/{name}") };
        if entry.mode().is_tree() {
            collect_tree_blobs(repo, entry.oid().to_owned(), &path, out)?;
        } else if !entry.mode().is_commit() {
            out.insert(path, (entry.oid().to_owned(), mode_str(entry.mode().kind())));
        }
    }
    Ok(())
}

fn matches_pathspec(path: &str, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    filters.iter().any(|raw| {
        let f = raw.trim_start_matches("./").trim_end_matches('/');
        f.is_empty() || f == "." || path == f || path.starts_with(&format!("{f}/"))
    })
}

pub fn run(repo: &gix::Repository, args: &[String]) -> Res<u8> {
    let mut staged = false;
    let mut stat = false;
    let mut filters = Vec::new();
    let mut after_sep = false;
    for a in args {
        if after_sep {
            filters.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--" => after_sep = true,
            "--staged" | "--cached" => staged = true,
            "--stat" => stat = true,
            s if s.starts_with('-') => return Err(format!("unknown option '{s}' for git diff").into()),
            _ => filters.push(a.clone()),
        }
    }

    let index = repo.index_or_empty()?;
    let mut diffs = Vec::new();

    if staged {
        let mut head_map = BTreeMap::new();
        if let Ok(head) = repo.head_commit() {
            collect_tree_blobs(repo, head.tree_id()?.detach(), "", &mut head_map)?;
        }
        let mut idx_map = BTreeMap::new();
        for e in index.entries() {
            let p = e.path(&index).to_str_lossy().into_owned();
            idx_map.insert(p, (e.id, index_mode_str(e.mode)));
        }
        let paths: BTreeSet<String> = head_map.keys().chain(idx_map.keys()).cloned().collect();
        for p in paths {
            if !matches_pathspec(&p, &filters) {
                continue;
            }
            let h = head_map.get(&p).copied();
            let ix = idx_map.get(&p).copied();
            if h == ix {
                continue;
            }
            let before_buf = match h {
                Some((id, _)) => Some(repo.find_blob(id)?.data.to_vec()),
                None => None,
            };
            let after_buf = match ix {
                Some((id, _)) => Some(repo.find_blob(id)?.data.to_vec()),
                None => None,
            };
            let before = before_buf.as_deref().zip(h.map(|(_, m)| m));
            let after = after_buf.as_deref().zip(ix.map(|(_, m)| m));
            if let Some(d) = unified_diff(&p, before, after, CONTEXT_LINES) {
                diffs.push(d);
            }
        }
    } else {
        let root = repo.workdir().ok_or("this operation must be run in a work tree")?;
        for e in index.entries() {
            let p = e.path(&index).to_str_lossy().into_owned();
            if !matches_pathspec(&p, &filters) {
                continue;
            }
            let rel = validate_rel_path(&p)?;
            let full = root.join(&rel);
            let old_mode = index_mode_str(e.mode);
            let before_buf = repo.find_blob(e.id)?.data.to_vec();
            let after_info = match std::fs::symlink_metadata(&full) {
                Ok(md) if md.file_type().is_symlink() => {
                    let target = std::fs::read_link(&full)?;
                    let bytes = target.to_string_lossy().into_owned().into_bytes();
                    Some((bytes, "120000"))
                }
                Ok(md) if md.is_dir() => None,
                Ok(_) => {
                    let bytes = std::fs::read(&full)?;
                    Some((bytes, worktree_mode_str(&full)))
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => return Err(err.into()),
            };
            let after = after_info.as_ref().map(|(b, m)| (b.as_slice(), *m));
            if let Some(d) = unified_diff(&p, Some((&before_buf, old_mode)), after, CONTEXT_LINES) {
                diffs.push(d);
            }
        }
    }

    if stat {
        print!("{}", format_stat(&diffs));
    } else {
        for d in &diffs {
            print!("{}", d.patch);
        }
    }
    Ok(0)
}
