// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Bidirectional clean-room IP-firewall scanner (`check-ip-firewall`).

#![forbid(unsafe_code)]

use crate::json;
use std::fs;
use std::path::Path;

const SKIP_DIRS: &[&str] = &["target", ".git", "docs", ".worktrees"];

const URSULA_FORBIDDEN: &[&str] = &[
    "pms-education",
    "pms_education",
    "pms::",
    "pms_crate",
    "Moan",
    "symp-chimera",
    "symp_chimera",
    "singer.wasm",
];

const PMS_FORBIDDEN: &[&str] = &["ursula"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanSide {
    Ursula,
    Pms,
}

impl ScanSide {
    pub fn as_str(self) -> &'static str {
        match self {
            ScanSide::Ursula => "ursula",
            ScanSide::Pms => "pms",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScanScope {
    Runtime,
    #[default]
    All,
}

impl ScanScope {
    pub fn as_str(self) -> &'static str {
        match self {
            ScanScope::Runtime => "runtime",
            ScanScope::All => "all",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "runtime" => Ok(ScanScope::Runtime),
            "all" => Ok(ScanScope::All),
            other => Err(format!(
                "invalid --scope `{other}` (expected `runtime` or `all`)"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub side: String,
    pub path: String,
    pub line: usize,
    pub token: String,
    pub snippet: String,
}

#[derive(Clone, Debug)]
pub struct FirewallReport {
    pub passed: bool,
    pub scope: ScanScope,
    pub scanned_files: usize,
    pub skipped_symlinks: usize,
    pub leaks: Vec<Finding>,
    pub info_mentions: Vec<Finding>,
}

pub fn check_firewall(ursula_dir: &Path, pms_dir: &Path) -> Result<FirewallReport, String> {
    check_firewall_with_scope(ursula_dir, pms_dir, ScanScope::All)
}

pub fn check_firewall_with_scope(
    ursula_dir: &Path,
    pms_dir: &Path,
    scope: ScanScope,
) -> Result<FirewallReport, String> {
    if !ursula_dir.is_dir() {
        return Err(format!(
            "ursula directory does not exist or is not a directory: {}",
            ursula_dir.display()
        ));
    }
    if !pms_dir.is_dir() {
        return Err(format!(
            "pms directory does not exist or is not a directory: {}",
            pms_dir.display()
        ));
    }

    let mut report = FirewallReport {
        passed: true,
        scope,
        scanned_files: 0,
        skipped_symlinks: 0,
        leaks: Vec::new(),
        info_mentions: Vec::new(),
    };

    walk_dir(ursula_dir, ScanSide::Ursula, scope, &mut report)?;
    walk_dir(pms_dir, ScanSide::Pms, scope, &mut report)?;
    report.passed = report.leaks.is_empty();
    Ok(report)
}

fn should_scan_file(name: &str, ext: &str, scope: ScanScope) -> bool {
    if name == "Cargo.toml" {
        return true;
    }
    let runtime = matches!(ext, "rs" | "c" | "h" | "wgsl" | "toml");
    let tooling = matches!(ext, "py" | "sh" | "yaml" | "yml" | "json");
    match scope {
        ScanScope::Runtime => runtime,
        ScanScope::All => runtime || tooling,
    }
}

fn walk_dir(
    dir: &Path,
    side: ScanSide,
    scope: ScanScope,
    report: &mut FirewallReport,
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    let mut paths: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        // Never follow symlinks (prevents cycles and out-of-tree traversal).
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => {
                report.skipped_symlinks += 1;
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            report.skipped_symlinks += 1;
            continue;
        }
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if meta.is_dir() {
            if SKIP_DIRS.contains(&name) {
                continue;
            }
            walk_dir(&path, side, scope, report)?;
            continue;
        }
        if !meta.is_file() {
            continue;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let is_doc_md = ext == "md";
        let is_code_or_manifest = should_scan_file(name, &ext, scope);

        if !is_code_or_manifest && !is_doc_md {
            continue;
        }

        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue, // skip non-UTF-8 files cleanly
        };
        let path_str = path.display().to_string();

        if is_doc_md {
            // Markdown files are skipped from leak enforcement; record mentions as INFO only.
            for (idx, line) in content.lines().enumerate() {
                for tok in find_tokens(line, side) {
                    report.info_mentions.push(Finding {
                        side: side.as_str().into(),
                        path: path_str.clone(),
                        line: idx + 1,
                        token: tok.into(),
                        snippet: clip_line(line),
                    });
                }
            }
            continue;
        }

        report.scanned_files += 1;
        let (file_leaks, file_infos) = scan_source_text(&path_str, &content, side);
        report.leaks.extend(file_leaks);
        report.info_mentions.extend(file_infos);
    }

    Ok(())
}

/// Split each line into code vs comment segments and classify forbidden token matches.
pub fn scan_source_text(path: &str, content: &str, side: ScanSide) -> (Vec<Finding>, Vec<Finding>) {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let kind = match ext.as_str() {
        "rs" => Lang::Rust,
        "c" | "h" => Lang::C,
        "wgsl" => Lang::Wgsl,
        "sh" | "yaml" | "yml" => Lang::HashBoundary,
        "json" => Lang::Json,
        "py" | "toml" => Lang::Hash,
        _ => Lang::Hash,
    };

    let mut leaks = Vec::new();
    let mut infos = Vec::new();
    let mut block_comment_depth = 0usize;
    let mut in_string = StrState::None;

    for (idx, line) in content.lines().enumerate() {
        let (code_part, comment_part) =
            split_code_and_comment(line, kind, &mut block_comment_depth, &mut in_string);
        if matches!(kind, Lang::Hash | Lang::HashBoundary | Lang::C)
            && matches!(in_string, StrState::Single(_))
            && !line.trim_end().ends_with('\\')
        {
            // Single-line quotes in Python/TOML/shell/YAML/C cannot run away across lines.
            in_string = StrState::None;
        }
        for tok in find_tokens(&code_part, side) {
            leaks.push(Finding {
                side: side.as_str().into(),
                path: path.into(),
                line: idx + 1,
                token: tok.into(),
                snippet: clip_line(line),
            });
        }
        for tok in find_tokens(&comment_part, side) {
            infos.push(Finding {
                side: side.as_str().into(),
                path: path.into(),
                line: idx + 1,
                token: tok.into(),
                snippet: clip_line(line),
            });
        }
    }

    (leaks, infos)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    C,
    Wgsl,
    Hash,
    HashBoundary,
    Json,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrState {
    None,
    Single(u8),
    Triple(u8),
    RawRust(usize),
}

fn match_rust_raw_prefix(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }
    let prefix_len = if bytes[i] == b'r' {
        1
    } else if i + 1 < bytes.len()
        && ((bytes[i] == b'b' && bytes[i + 1] == b'r')
            || (bytes[i] == b'r' && bytes[i + 1] == b'b')
            || (bytes[i] == b'c' && bytes[i + 1] == b'r'))
    {
        2
    } else {
        return None;
    };
    let mut j = i + prefix_len;
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((j - i + 1, hashes))
    } else {
        None
    }
}

fn match_rust_char_literal(line: &str, bytes: &[u8], i: usize) -> Option<usize> {
    if bytes[i] != b'\'' || i + 1 >= bytes.len() {
        return None;
    }
    if bytes[i + 1] == b'\\' {
        // Escaped char literal: '\'', '\\', '\"', '\n', '\x22', '\u{0022}'
        let mut j = i + 2;
        if j >= bytes.len() {
            return None;
        }
        if bytes[j] == b'x' && j + 3 < bytes.len() && bytes[j + 3] == b'\'' {
            return Some(j + 4 - i);
        }
        if bytes[j] == b'u' && j + 1 < bytes.len() && bytes[j + 1] == b'{' {
            j += 2;
            while j < bytes.len() && bytes[j] != b'}' {
                j += 1;
            }
            if j + 1 < bytes.len() && bytes[j] == b'}' && bytes[j + 1] == b'\'' {
                return Some(j + 2 - i);
            }
            return None;
        }
        if j + 1 < bytes.len() && bytes[j + 1] == b'\'' {
            return Some(j + 2 - i);
        }
        return None;
    }
    if bytes[i + 1] != b'\'' {
        if let Some(ch) = line[i + 1..].chars().next() {
            let close = i + 1 + ch.len_utf8();
            if close < bytes.len() && bytes[close] == b'\'' {
                return Some(close + 1 - i);
            }
        }
    }
    None
}

fn split_code_and_comment(
    line: &str,
    lang: Lang,
    block_comment_depth: &mut usize,
    in_string: &mut StrState,
) -> (String, String) {
    if lang == Lang::Json {
        return (line.to_string(), String::new());
    }

    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut code = String::with_capacity(line.len());
    let mut comment = String::new();
    let nests_block = matches!(lang, Lang::Rust | Lang::Wgsl);

    while i < bytes.len() {
        if *block_comment_depth > 0 {
            if nests_block && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                *block_comment_depth += 1;
                i += 2;
                comment.push(' ');
                continue;
            }
            if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                *block_comment_depth -= 1;
                i += 2;
                comment.push(' ');
            } else if let Some(ch) = line[i..].chars().next() {
                comment.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }
        match *in_string {
            StrState::RawRust(hashes) => {
                if bytes[i] == b'"'
                    && i + 1 + hashes <= bytes.len()
                    && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                {
                    code.push_str(&line[i..i + 1 + hashes]);
                    *in_string = StrState::None;
                    i += 1 + hashes;
                    continue;
                }
                if let Some(ch) = line[i..].chars().next() {
                    code.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
                continue;
            }
            StrState::Triple(q) => {
                if bytes[i] == b'\\' && i + 1 < bytes.len() && q != b'\'' {
                    code.push('\\');
                    i += 1;
                    if let Some(ch) = line[i..].chars().next() {
                        code.push(ch);
                        i += ch.len_utf8();
                    }
                    continue;
                }
                if i + 2 < bytes.len() && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    let qc = q as char;
                    code.push(qc);
                    code.push(qc);
                    code.push(qc);
                    *in_string = StrState::None;
                    i += 3;
                    continue;
                }
                if let Some(ch) = line[i..].chars().next() {
                    code.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
                continue;
            }
            StrState::Single(q) => {
                let b = bytes[i];
                if b == b'\\' && i + 1 < bytes.len() && q != b'\'' {
                    code.push('\\');
                    i += 1;
                    if let Some(ch) = line[i..].chars().next() {
                        code.push(ch);
                        i += ch.len_utf8();
                    }
                    continue;
                }
                if let Some(ch) = line[i..].chars().next() {
                    code.push(ch);
                    i += ch.len_utf8();
                    if b == q {
                        *in_string = StrState::None;
                    }
                } else {
                    break;
                }
                continue;
            }
            StrState::None => {}
        }

        match lang {
            Lang::Rust => {
                if bytes[i] == b'/' && i + 1 < bytes.len() {
                    if bytes[i + 1] == b'/' {
                        comment.push_str(&line[i + 2..]);
                        break;
                    }
                    if bytes[i + 1] == b'*' {
                        *block_comment_depth = 1;
                        i += 2;
                        comment.push(' ');
                        continue;
                    }
                }
                if let Some((plen, hashes)) = match_rust_raw_prefix(bytes, i) {
                    code.push_str(&line[i..i + plen]);
                    *in_string = StrState::RawRust(hashes);
                    i += plen;
                    continue;
                }
                // Byte string `b"..."` / C string `c"..."` and byte-char literal `b'"'`.
                if (bytes[i] == b'b' || bytes[i] == b'c')
                    && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                    && i + 1 < bytes.len()
                {
                    if bytes[i + 1] == b'"' {
                        code.push(bytes[i] as char);
                        code.push('"');
                        *in_string = StrState::Single(b'"');
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'b' {
                        if let Some(clen) = match_rust_char_literal(line, bytes, i + 1) {
                            code.push_str(&line[i..i + 1 + clen]);
                            i += 1 + clen;
                            continue;
                        }
                    }
                }
                if bytes[i] == b'"' {
                    *in_string = StrState::Single(b'"');
                    code.push('"');
                    i += 1;
                    continue;
                }
                if let Some(clen) = match_rust_char_literal(line, bytes, i) {
                    code.push_str(&line[i..i + clen]);
                    i += clen;
                    continue;
                }
            }
            Lang::C => {
                if bytes[i] == b'/' && i + 1 < bytes.len() {
                    if bytes[i + 1] == b'/' {
                        comment.push_str(&line[i + 2..]);
                        break;
                    }
                    if bytes[i + 1] == b'*' {
                        *block_comment_depth = 1;
                        i += 2;
                        comment.push(' ');
                        continue;
                    }
                }
                if bytes[i] == b'"' {
                    *in_string = StrState::Single(b'"');
                    code.push('"');
                    i += 1;
                    continue;
                }
                if let Some(clen) = match_rust_char_literal(line, bytes, i) {
                    code.push_str(&line[i..i + clen]);
                    i += clen;
                    continue;
                }
            }
            Lang::Wgsl => {
                if bytes[i] == b'/' && i + 1 < bytes.len() {
                    if bytes[i + 1] == b'/' {
                        comment.push_str(&line[i + 2..]);
                        break;
                    }
                    if bytes[i + 1] == b'*' {
                        *block_comment_depth = 1;
                        i += 2;
                        comment.push(' ');
                        continue;
                    }
                }
            }
            Lang::Hash | Lang::HashBoundary => {
                let comment_ok = lang == Lang::Hash
                    || i == 0
                    || matches!(bytes[i - 1], b' ' | b'\t' | b';' | b'|' | b'&' | b'(');
                if bytes[i] == b'#' && comment_ok {
                    comment.push_str(&line[i + 1..]);
                    break;
                }
                if (bytes[i] == b'"' || bytes[i] == b'\'')
                    && i + 2 < bytes.len()
                    && bytes[i + 1] == bytes[i]
                    && bytes[i + 2] == bytes[i]
                {
                    let q = bytes[i];
                    let qc = q as char;
                    *in_string = StrState::Triple(q);
                    code.push(qc);
                    code.push(qc);
                    code.push(qc);
                    i += 3;
                    continue;
                }
                if bytes[i] == b'"' || bytes[i] == b'\'' {
                    *in_string = StrState::Single(bytes[i]);
                    code.push(bytes[i] as char);
                    i += 1;
                    continue;
                }
            }
            Lang::Json => unreachable!(),
        }

        // Preserve UTF-8 characters safely.
        let rest = &line[i..];
        if let Some(ch) = rest.chars().next() {
            code.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    (code, comment)
}

fn find_tokens(haystack: &str, side: ScanSide) -> Vec<&'static str> {
    let patterns = match side {
        ScanSide::Ursula => URSULA_FORBIDDEN,
        ScanSide::Pms => PMS_FORBIDDEN,
    };
    let mut hits = Vec::new();
    for &pat in patterns {
        let matched = if pat == "Moan" {
            contains_word_ci(haystack, "moan")
        } else if pat == "ursula" {
            contains_word_ci(haystack, "ursula")
        } else if pat == "pms::" {
            contains_left_word_ci(haystack, "pms::")
        } else {
            contains_ci(haystack, pat)
        };
        if matched {
            hits.push(pat);
        }
    }
    hits
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    h.contains(&n)
}

fn contains_left_word_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.to_ascii_lowercase();
    let hb = h.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = h[start..].find(needle_lower) {
        let idx = start + rel;
        let left_ok = idx == 0 || !(hb[idx - 1].is_ascii_alphanumeric() || hb[idx - 1] == b'_');
        if left_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn contains_word_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.to_ascii_lowercase();
    let hb = h.as_bytes();
    let nb = needle_lower.as_bytes();
    if nb.is_empty() || hb.len() < nb.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = h[start..].find(needle_lower) {
        let idx = start + rel;
        let end = idx + nb.len();
        let left_ok = idx == 0 || !is_word_byte(hb[idx - 1]);
        let right_ok = end == hb.len() || !is_word_byte(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn clip_line(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.chars().count() <= 120 {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(117).collect();
        s.push_str("...");
        s
    }
}

pub fn format_text(r: &FirewallReport) -> String {
    let mut out = String::new();
    let status = if r.passed { "PASS" } else { "FAIL" };
    out.push_str(&format!(
        "IP-FIREWALL {status}: scope={} scanned_files={} leaks={} info_mentions={} skipped_symlinks={}\n",
        r.scope.as_str(),
        r.scanned_files,
        r.leaks.len(),
        r.info_mentions.len(),
        r.skipped_symlinks
    ));
    for f in &r.leaks {
        out.push_str(&format!(
            "LEAK [{}] {}:{} matched `{}` | {}\n",
            f.side, f.path, f.line, f.token, f.snippet
        ));
    }
    for f in &r.info_mentions {
        out.push_str(&format!(
            "INFO [{}] {}:{} mentions `{}` | {}\n",
            f.side, f.path, f.line, f.token, f.snippet
        ));
    }
    out
}

pub fn format_json(r: &FirewallReport) -> String {
    let fmt_list = |items: &[Finding]| -> String {
        items
            .iter()
            .map(|f| {
                format!(
                    "{{\"side\":{},\"path\":{},\"line\":{},\"token\":{},\"snippet\":{}}}",
                    json::quote(&f.side),
                    json::quote(&f.path),
                    f.line,
                    json::quote(&f.token),
                    json::quote(&f.snippet)
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "{{\"passed\":{},\"scope\":{},\"scanned_files\":{},\"skipped_symlinks\":{},\"leaks\":[{}],\"info_mentions\":[{}]}}",
        r.passed,
        json::quote(r.scope.as_str()),
        r.scanned_files,
        r.skipped_symlinks,
        fmt_list(&r.leaks),
        fmt_list(&r.info_mentions),
    )
}
