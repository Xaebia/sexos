// SPDX-License-Identifier: GPL-3.0-only
//! Workspace-wide symbol index and multi-file diagnostics store for Quil.
//! Bounded and `#![no_std]` + `alloc` so host tests and SexOS share one implementation.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::fuzzy;
use crate::lsp::{self, Diagnostic, Severity};
use crate::project::{self, Fs};

/// Maximum file size indexed for workspace symbols.
pub const MAX_INDEX_FILE: u64 = 512 << 10;
/// Maximum symbols retained across a workspace index.
pub const MAX_INDEX_SYMBOLS: usize = 20_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceSymbol {
    pub path: Vec<u8>,
    pub name: String,
    pub kind: u32,
    pub line: u32,
    pub character: u32,
    pub is_pub: bool,
    pub detail: String,
}

impl WorkspaceSymbol {
    pub fn kind_prefix(&self) -> &'static str {
        match self.kind {
            12 => "fn ",
            23 => "struct ",
            10 => "enum ",
            11 => "trait ",
            13 => "const ",
            14 => "static ",
            26 => "type ",
            2 => "mod ",
            5 => "class ",
            _ => "",
        }
    }
}

/// Maps a file path to Quil's bundled language name for indexing/diagnostics.
pub fn language_for_path(path: &[u8]) -> &'static str {
    let lower: Vec<u8> = path.iter().map(|b| b.to_ascii_lowercase()).collect();
    if lower.ends_with(b".rs") {
        "rust"
    } else if lower.ends_with(b".py") {
        "python"
    } else if lower.ends_with(b".js")
        || lower.ends_with(b".mjs")
        || lower.ends_with(b".cjs")
        || lower.ends_with(b".ts")
        || lower.ends_with(b".tsx")
    {
        "javascript"
    } else {
        ""
    }
}

fn crate_prefix(path: &[u8]) -> &[u8] {
    let mut parts = path.split(|&b| b == b'/');
    match (parts.next(), parts.next()) {
        (Some(a), Some(b)) if matches!(a, b"crates" | b"apps" | b"servers" | b"tools") => {
            let len = a.len() + 1 + b.len();
            &path[..len.min(path.len())]
        }
        _ => match path.iter().rposition(|&b| b == b'/') {
            Some(pos) => &path[..pos],
            None => b"",
        },
    }
}

/// Incremental workspace symbol index backed by per-file symbol vectors.
#[derive(Default, Clone, Debug)]
pub struct WorkspaceIndex {
    by_file: BTreeMap<Vec<u8>, Vec<WorkspaceSymbol>>,
    total: usize,
}

impl WorkspaceIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.by_file.clear();
        self.total = 0;
    }

    pub fn file_count(&self) -> usize {
        self.by_file.len()
    }

    pub fn symbol_count(&self) -> usize {
        self.total
    }

    /// Walks `root`, indexing all supported source files. Returns number of files indexed.
    pub fn index_workspace(&mut self, fs: &mut dyn Fs, root: &[u8], max_files: usize) -> usize {
        self.clear();
        let files = project::walk(fs, root, max_files);
        let mut indexed = 0usize;
        for (rel, size) in files {
            if self.total >= MAX_INDEX_SYMBOLS {
                break;
            }
            if size > MAX_INDEX_FILE {
                continue;
            }
            let lang = language_for_path(&rel);
            if lang.is_empty() {
                continue;
            }
            let full = project::join(root, &rel);
            let Some(bytes) = fs.read(&full) else { continue };
            if bytes[..bytes.len().min(4096)].contains(&0) {
                continue;
            }
            let Ok(text) = core::str::from_utf8(&bytes) else { continue };
            self.update_file(&rel, text);
            indexed += 1;
        }
        indexed
    }

    /// Replaces indexed symbols for one relative path (incremental update on edit/save).
    pub fn update_file(&mut self, rel_path: &[u8], text: &str) {
        self.remove_file(rel_path);
        let lang = language_for_path(rel_path);
        if lang.is_empty() {
            return;
        }
        let budget = MAX_INDEX_SYMBOLS.saturating_sub(self.total);
        if budget == 0 {
            return;
        }
        let extracted = lsp::symbols_with_meta(text, lang, budget.min(512));
        if extracted.is_empty() {
            return;
        }
        let mut list = Vec::with_capacity(extracted.len());
        for (sym, is_pub, sig) in extracted {
            list.push(WorkspaceSymbol {
                path: rel_path.to_vec(),
                name: sym.name,
                kind: sym.kind,
                line: sym.line,
                character: sym.character,
                is_pub,
                detail: sig,
            });
        }
        self.total += list.len();
        self.by_file.insert(rel_path.to_vec(), list);
    }

    pub fn remove_file(&mut self, rel_path: &[u8]) {
        if let Some(old) = self.by_file.remove(rel_path) {
            self.total = self.total.saturating_sub(old.len());
        }
    }

    pub fn symbols_for_file(&self, rel_path: &[u8]) -> &[WorkspaceSymbol] {
        self.by_file.get(rel_path).map_or(&[], Vec::as_slice)
    }

    /// Fuzzy/prefix search across all indexed symbols, best matches first.
    pub fn query(&self, needle: &str, limit: usize) -> Vec<WorkspaceSymbol> {
        if limit == 0 {
            return Vec::new();
        }
        let mut all: Vec<&WorkspaceSymbol> = Vec::with_capacity(self.total.min(4096));
        for syms in self.by_file.values() {
            all.extend(syms.iter());
        }
        if needle.is_empty() {
            return all.into_iter().take(limit).cloned().collect();
        }
        let q_lower = needle.to_ascii_lowercase();
        let names: Vec<&str> = all.iter().map(|s| s.name.as_str()).collect();
        let mut ranked = fuzzy::rank(needle, &names, limit.saturating_mul(4).max(64));
        ranked.sort_by(|(ia, sa), (ib, sb)| {
            let a = all[*ia];
            let b = all[*ib];
            let a_exact = a.name.eq_ignore_ascii_case(needle);
            let b_exact = b.name.eq_ignore_ascii_case(needle);
            let a_pref = a.name.to_ascii_lowercase().starts_with(&q_lower);
            let b_pref = b.name.to_ascii_lowercase().starts_with(&q_lower);
            b_exact
                .cmp(&a_exact)
                .then_with(|| b_pref.cmp(&a_pref))
                .then_with(|| b.is_pub.cmp(&a.is_pub))
                .then_with(|| sb.cmp(sa))
                .then_with(|| a.name.cmp(&b.name))
        });
        ranked.truncate(limit);
        ranked.into_iter().map(|(i, _)| all[i].clone()).collect()
    }

    /// Resolves `name` across the workspace, ranking same-file > same-crate > `pub` > others.
    pub fn resolve_definition(&self, name: &str, current_rel_path: &[u8]) -> Vec<WorkspaceSymbol> {
        if name.is_empty() {
            return Vec::new();
        }
        let cur_crate = crate_prefix(current_rel_path);
        let mut hits: Vec<WorkspaceSymbol> = Vec::new();
        for syms in self.by_file.values() {
            for s in syms {
                if s.name == name {
                    hits.push(s.clone());
                }
            }
        }
        hits.sort_by(|a, b| {
            let rank = |s: &WorkspaceSymbol| -> (u8, u8, u8) {
                let same_file = if s.path.as_slice() == current_rel_path { 0 } else { 1 };
                let same_crate = if !cur_crate.is_empty() && crate_prefix(&s.path) == cur_crate { 0 } else { 1 };
                let vis = if s.is_pub { 0 } else { 1 };
                (same_file, same_crate, vis)
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.line.cmp(&b.line))
        });
        hits
    }
}

/// Non-blocking store holding diagnostics per relative file path from syntax checks,
/// LSP `publishDiagnostics`, and `sexbuild`/`rustc` compiler output.
#[derive(Default, Clone, Debug)]
pub struct DiagnosticsStore {
    by_file: BTreeMap<Vec<u8>, Vec<Diagnostic>>,
}

impl DiagnosticsStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_for_file(&mut self, path: &[u8], diags: Vec<Diagnostic>) {
        if diags.is_empty() {
            self.by_file.remove(path);
        } else {
            self.by_file.insert(path.to_vec(), diags);
        }
    }

    /// Replaces diagnostics only from a matching `source` (e.g. `"quil-syntax"` vs `"rustc"`),
    /// preserving diagnostics reported by other sources on the same file.
    pub fn replace_source(&mut self, path: &[u8], source: &str, mut fresh: Vec<Diagnostic>) {
        let entry = self.by_file.entry(path.to_vec()).or_default();
        entry.retain(|d| d.source != source);
        entry.append(&mut fresh);
        entry.sort_by_key(|d| (d.severity, d.line, d.character));
        if entry.is_empty() {
            self.by_file.remove(path);
        }
    }

    pub fn for_file(&self, path: &[u8]) -> &[Diagnostic] {
        self.by_file.get(path).map_or(&[], Vec::as_slice)
    }

    pub fn clear_source(&mut self, source: &str) {
        self.by_file.retain(|_, list| {
            list.retain(|d| d.source != source);
            !list.is_empty()
        });
    }

    pub fn counts(&self) -> (usize, usize) {
        let (mut errors, mut warnings) = (0usize, 0usize);
        for list in self.by_file.values() {
            for d in list {
                match d.severity {
                    Severity::Error => errors += 1,
                    Severity::Warning => warnings += 1,
                    Severity::Info => {}
                }
            }
        }
        (errors, warnings)
    }

    pub fn all(&self) -> Vec<(Vec<u8>, Diagnostic)> {
        let mut out = Vec::new();
        for (path, list) in &self.by_file {
            for d in list {
                out.push((path.clone(), d.clone()));
            }
        }
        out.sort_by(|(pa, da), (pb, db)| {
            da.severity
                .cmp(&db.severity)
                .then_with(|| pa.cmp(pb))
                .then_with(|| da.line.cmp(&db.line))
                .then_with(|| da.character.cmp(&db.character))
        });
        out
    }

    /// Finds the next (`forward=true`) or previous (`forward=false`) diagnostic across files,
    /// advancing by `(path, line, character)` so multiple diagnostics on the same line are visited.
    pub fn step(&self, cur_path: &[u8], cur_line: u32, cur_char: u32, forward: bool) -> Option<(Vec<u8>, Diagnostic)> {
        let mut ordered = Vec::new();
        for (path, list) in &self.by_file {
            for d in list {
                ordered.push((path.clone(), d.clone()));
            }
        }
        if ordered.is_empty() {
            return None;
        }
        ordered.sort_by(|(pa, da), (pb, db)| {
            pa.cmp(pb)
                .then_with(|| da.line.cmp(&db.line))
                .then_with(|| da.character.cmp(&db.character))
        });
        if forward {
            ordered
                .iter()
                .find(|(p, d)| (p.as_slice(), d.line, d.character) > (cur_path, cur_line, cur_char))
                .or_else(|| ordered.first())
                .cloned()
        } else {
            ordered
                .iter()
                .rev()
                .find(|(p, d)| (p.as_slice(), d.line, d.character) < (cur_path, cur_line, cur_char))
                .or_else(|| ordered.last())
                .cloned()
        }
    }

    /// Summarizes diagnostics for one file line (highest severity + first message).
    pub fn line_summary(&self, path: &[u8], line: u32) -> Option<(Severity, String)> {
        let list = self.by_file.get(path)?;
        let mut best: Option<&Diagnostic> = None;
        for d in list {
            if d.line == line && best.is_none_or(|b| d.severity < b.severity) {
                best = Some(d);
            }
        }
        best.map(|d| (d.severity, format!("{}", d.message.to_string())))
    }
}
