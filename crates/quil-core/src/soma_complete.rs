// SPDX-License-Identifier: GPL-3.0-only
//! Local `.craft`-aware SOMA code-completion provider for Quil (`#![no_std]` + `alloc`).
//!
//! Provides:
//! - `.craft` adapter selection & routing for the active buffer's [`Lang`], file path, and prefix.
//! - UTF-8-safe prefix/suffix context window construction directly from [`Buffer`] or [`Editor`].
//! - Fill-In-the-Middle (FIM) prompt framing (`StarCoder`, `QwenCoder`, `CodeLlama`, `SomaNative`).
//! - Latency-budget cancellation via [`CancellationToken`] and [`CompletionBudget`].
//! - Deterministic offline fallback completions (delimiter closing, structural snippets, and
//!   in-buffer / `.craft` identifier completion) when `servers/soma` is offline or times out.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::buffer::Buffer;
use crate::editor::Editor;
use crate::highlight::Lang;

/// Default maximum bytes retained before the cursor in the context window.
pub const DEFAULT_MAX_PREFIX_BYTES: usize = 4096;
/// Default maximum bytes retained after the cursor in the context window.
pub const DEFAULT_MAX_SUFFIX_BYTES: usize = 2048;
/// Default inline completion latency budget in milliseconds.
pub const DEFAULT_LATENCY_BUDGET_MS: u64 = 120;
/// Maximum number of `.craft` adapters mounted per completion request.
pub const DEFAULT_MAX_CRAFTS: usize = 3;

/// Metadata describing an available local SOMA `.craft` LoRA adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraftProfile {
    pub id: String,
    pub name: String,
    pub language_tags: Vec<String>,
    pub keywords: Vec<String>,
    /// Routing priority (higher = preferred on ties).
    pub priority: u16,
    /// Fixed-point adapter scale in basis points (`1000` == `1.0x`).
    pub scale_bps: u16,
    /// Only verified crafts with a valid `soma.receipt/0.1` may be mounted.
    pub verified: bool,
}

/// Selected `.craft` adapter mount sent with a completion request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraftMount {
    pub id: String,
    pub name: String,
    pub scale_bps: u16,
    pub score: u32,
}

/// Byte/header limits for building a completion context window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextBudget {
    pub max_prefix_bytes: usize,
    pub max_suffix_bytes: usize,
    pub max_import_lines: usize,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            max_prefix_bytes: DEFAULT_MAX_PREFIX_BYTES,
            max_suffix_bytes: DEFAULT_MAX_SUFFIX_BYTES,
            max_import_lines: 12,
        }
    }
}

/// Extracted local buffer slice + `.craft` mounts ready for FIM prompt framing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeContextWindow {
    pub file_path: String,
    pub lang: Lang,
    pub cursor_byte: usize,
    pub cursor_line: usize,
    pub cursor_col: usize,
    pub indent_unit: String,
    pub imports_header: String,
    pub prefix: String,
    pub suffix: String,
    pub active_crafts: Vec<CraftMount>,
}

/// Supported Fill-In-the-Middle prompt dialects for local SOMA models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FimDialect {
    QwenCoder,
    StarCoder,
    CodeLlama,
    SomaNative,
}

/// Framed FIM prompt ready for dispatch to `servers/soma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimPrompt {
    pub dialect: FimDialect,
    pub prompt_text: String,
    pub stop_tokens: Vec<String>,
    pub mounted_crafts: Vec<CraftMount>,
    pub estimated_tokens: usize,
}

/// Thread-safe cooperative cancellation token for in-flight completions.
#[derive(Debug, Default)]
pub struct CancellationToken {
    cancelled: AtomicBool,
}

impl CancellationToken {
    pub const fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }
}

/// Latency and size bounds enforced by [`SomaCompletionProvider`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionBudget {
    pub latency_budget_ms: u64,
    pub max_completion_chars: usize,
    pub max_completion_lines: usize,
    pub fallback_on_timeout: bool,
}

impl Default for CompletionBudget {
    fn default() -> Self {
        Self {
            latency_budget_ms: DEFAULT_LATENCY_BUDGET_MS,
            max_completion_chars: 256,
            max_completion_lines: 6,
            fallback_on_timeout: true,
        }
    }
}

/// Origin of a returned code completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionSource {
    /// Produced by local `servers/soma` within the latency budget.
    SomaDaemon,
    /// Produced deterministically offline when the daemon was unavailable or timed out.
    OfflineFallback,
    /// Aborted because the caller cancelled or budget expired with fallback disabled.
    Cancelled,
}

/// Error reported by a [`CompletionBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    Unavailable,
    TimedOut,
    Cancelled,
    ProtocolError,
}

/// Pluggable local inference backend (e.g., `SXP9` IPC client to `servers/soma`).
pub trait CompletionBackend {
    fn complete_fim(
        &mut self,
        prompt: &FimPrompt,
        now_ms: u64,
        deadline_ms: u64,
        cancel: &CancellationToken,
    ) -> Result<(String, u64), BackendError>;
}

/// Final completion result delivered to Quil's ghost-text renderer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionResult {
    pub text: String,
    pub source: CompletionSource,
    pub mounted_crafts: Vec<CraftMount>,
    pub elapsed_ms: u64,
}

fn lang_tag(lang: Lang) -> &'static str {
    match lang {
        Lang::Rust => "rust",
        Lang::C => "c",
        Lang::Js => "javascript",
        Lang::Python => "python",
        Lang::Shell => "shell",
        Lang::Toml => "toml",
        Lang::Markdown => "markdown",
        Lang::Go => "go",
        Lang::Zig => "zig",
        Lang::Plain => "text",
    }
}

/// Ranks verified `.craft` adapters relevant to `lang`, `file_path`, and `prefix`.
pub fn select_crafts_for_context(
    crafts: &[CraftProfile],
    lang: Lang,
    file_path: &str,
    prefix: &str,
    max_crafts: usize,
) -> Vec<CraftMount> {
    if max_crafts == 0 {
        return Vec::new();
    }
    let target_tag = lang_tag(lang);
    let path_lower = file_path.to_ascii_lowercase();
    let prefix_lower = prefix.to_ascii_lowercase();

    let mut scored: Vec<CraftMount> = crafts
        .iter()
        .filter(|c| c.verified && c.scale_bps > 0)
        .filter_map(|c| {
            let mut score: u32 = 0;
            if c.language_tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case(target_tag) || t == "*")
            {
                score += 100;
            }
            if !c.name.is_empty() && path_lower.contains(&c.name.to_ascii_lowercase()) {
                score += 40;
            }
            for kw in &c.keywords {
                let k = kw.to_ascii_lowercase();
                if !k.is_empty() && (prefix_lower.contains(&k) || path_lower.contains(&k)) {
                    score += 25;
                }
            }
            if score == 0 {
                return None;
            }
            score = score.saturating_add(c.priority as u32);
            Some(CraftMount {
                id: c.id.clone(),
                name: c.name.clone(),
                scale_bps: c.scale_bps,
                score,
            })
        })
        .collect();

    scored.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    scored.truncate(max_crafts);
    scored
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn is_import_line(lang: Lang, line: &str) -> bool {
    let t = line.trim_start();
    match lang {
        Lang::Rust => t.starts_with("use ") || t.starts_with("pub use ") || t.starts_with("#![") || t.starts_with("extern crate "),
        Lang::C => t.starts_with("#include "),
        Lang::Js => t.starts_with("import ") || (t.starts_with("const ") && t.contains("require(")),
        Lang::Python => t.starts_with("import ") || t.starts_with("from "),
        Lang::Go => t.starts_with("package ") || t.starts_with("import "),
        Lang::Zig => t.starts_with("const ") && t.contains("@import("),
        _ => false,
    }
}

fn extract_imports_header(full_prefix: &str, lang: Lang, max_lines: usize) -> String {
    if max_lines == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut count = 0usize;
    for line in full_prefix.lines().take(64) {
        if is_import_line(lang, line) {
            out.push_str(line);
            out.push('\n');
            count += 1;
            if count >= max_lines {
                break;
            }
        }
    }
    out
}

fn trim_prefix_window(full_prefix: &str, max_bytes: usize) -> (String, bool) {
    if full_prefix.len() <= max_bytes {
        return (full_prefix.to_string(), false);
    }
    let start_raw = full_prefix.len() - max_bytes;
    let start_char = ceil_char_boundary(full_prefix, start_raw);
    // Prefer starting on a clean line boundary if one exists near the cut.
    let slice = &full_prefix[start_char..];
    if let Some(nl) = slice.find('\n') {
        if nl < slice.len() / 2 {
            return (slice[nl + 1..].to_string(), true);
        }
    }
    (slice.to_string(), true)
}

fn trim_suffix_window(full_suffix: &str, max_bytes: usize) -> String {
    if full_suffix.len() <= max_bytes {
        return full_suffix.to_string();
    }
    let end_char = floor_char_boundary(full_suffix, max_bytes);
    let slice = &full_suffix[..end_char];
    if let Some(nl) = slice.rfind('\n') {
        if nl > slice.len() / 2 {
            return slice[..nl].to_string();
        }
    }
    slice.to_string()
}

/// Builds a [`CodeContextWindow`] from raw UTF-8 source text and cursor byte offset.
pub fn build_context_window(
    text: &str,
    cursor_byte: usize,
    file_path: &str,
    indent_unit: &str,
    crafts: &[CraftProfile],
    budget: ContextBudget,
) -> CodeContextWindow {
    let cursor = floor_char_boundary(text, cursor_byte.min(text.len()));
    let full_prefix = &text[..cursor];
    let full_suffix = &text[cursor..];
    let lang = Lang::from_path(file_path.as_bytes());

    let cursor_line = full_prefix.bytes().filter(|&b| b == b'\n').count();
    let line_start = full_prefix.rfind('\n').map(|p| p + 1).unwrap_or(0);
    let cursor_col = full_prefix[line_start..].chars().count();

    let (prefix, clipped) = trim_prefix_window(full_prefix, budget.max_prefix_bytes);
    let suffix = trim_suffix_window(full_suffix, budget.max_suffix_bytes);
    let imports_header = if clipped {
        extract_imports_header(full_prefix, lang, budget.max_import_lines)
    } else {
        String::new()
    };

    let active_crafts =
        select_crafts_for_context(crafts, lang, file_path, &prefix, DEFAULT_MAX_CRAFTS);

    CodeContextWindow {
        file_path: file_path.to_string(),
        lang,
        cursor_byte: cursor,
        cursor_line,
        cursor_col,
        indent_unit: indent_unit.to_string(),
        imports_header,
        prefix,
        suffix,
        active_crafts,
    }
}

/// Builds a [`CodeContextWindow`] directly from a Quil [`Buffer`].
pub fn build_context_window_from_buffer(
    buf: &Buffer,
    cursor_byte: usize,
    file_path: &str,
    indent_unit: &str,
    crafts: &[CraftProfile],
    budget: ContextBudget,
) -> CodeContextWindow {
    let raw = buf.to_vec();
    let text = String::from_utf8_lossy(&raw);
    build_context_window(&text, cursor_byte, file_path, indent_unit, crafts, budget)
}

/// Builds a [`CodeContextWindow`] directly from a Quil [`Editor`] at its primary cursor.
pub fn build_context_window_from_editor(
    editor: &Editor,
    file_path: &str,
    crafts: &[CraftProfile],
    budget: ContextBudget,
) -> CodeContextWindow {
    let raw = editor.text();
    let text = String::from_utf8_lossy(&raw);
    let indent = core::str::from_utf8(&editor.indent).unwrap_or("    ");
    build_context_window(
        &text,
        editor.cursor(),
        file_path,
        indent,
        crafts,
        budget,
    )
}

/// Frames a [`CodeContextWindow`] into a Fill-In-the-Middle prompt for local SOMA inference.
pub fn build_fim_prompt(window: &CodeContextWindow, dialect: FimDialect) -> FimPrompt {
    let mut effective_prefix = String::new();
    if !window.imports_header.is_empty() {
        effective_prefix.push_str(&window.imports_header);
        if !effective_prefix.ends_with('\n') {
            effective_prefix.push('\n');
        }
    }
    effective_prefix.push_str(&window.prefix);

    let (prompt_text, stop_tokens) = match dialect {
        FimDialect::QwenCoder => (
            format!(
                "<|fim_prefix|>{}<|fim_suffix|>{}<|fim_middle|>",
                effective_prefix, window.suffix
            ),
            vec![
                String::from("<|endoftext|>"),
                String::from("<|fim_pad|>"),
                String::from("<|file_sep|>"),
            ],
        ),
        FimDialect::StarCoder => (
            format!(
                "<fim_prefix>{}<fim_suffix>{}<fim_middle>",
                effective_prefix, window.suffix
            ),
            vec![
                String::from("<|endoftext|>"),
                String::from("<file_sep>"),
            ],
        ),
        FimDialect::CodeLlama => (
            format!(
                "<PRE> {} <SUF>{} <MID>",
                effective_prefix, window.suffix
            ),
            vec![String::from("<EOT>"), String::from("</s>")],
        ),
        FimDialect::SomaNative => {
            let craft_header = if window.active_crafts.is_empty() {
                String::from("none")
            } else {
                window
                    .active_crafts
                    .iter()
                    .map(|c| format!("{}@{}", c.name, c.scale_bps))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            (
                format!(
                    "<|soma_lang:{}|><|soma_path:{}|><|soma_crafts:{}|><|fim_prefix|>{}<|fim_suffix|>{}<|fim_middle|>",
                    lang_tag(window.lang),
                    window.file_path,
                    craft_header,
                    effective_prefix,
                    window.suffix
                ),
                vec![
                    String::from("<|endoftext|>"),
                    String::from("<|soma_end|>"),
                ],
            )
        }
    };

    let estimated_tokens = prompt_text.len().div_ceil(4);
    FimPrompt {
        dialect,
        prompt_text,
        stop_tokens,
        mounted_crafts: window.active_crafts.clone(),
        estimated_tokens,
    }
}

fn sanitize_completion(
    raw: &str,
    stop_tokens: &[String],
    suffix: &str,
    budget: CompletionBudget,
) -> String {
    let mut text = raw;
    for stop in stop_tokens {
        if let Some(pos) = text.find(stop.as_str()) {
            text = &text[..pos];
        }
    }

    // Trim overlap where the model repeated the start of `suffix`.
    let suffix_first_line = suffix.lines().next().unwrap_or("");
    if !suffix_first_line.is_empty() && text.ends_with(suffix_first_line) {
        text = &text[..text.len() - suffix_first_line.len()];
    }

    let mut out = String::new();
    for (idx, line) in text.split_inclusive('\n').enumerate() {
        if idx >= budget.max_completion_lines {
            break;
        }
        if out.len() + line.len() > budget.max_completion_chars {
            let rem = budget.max_completion_chars.saturating_sub(out.len());
            let cut = floor_char_boundary(line, rem);
            out.push_str(&line[..cut]);
            break;
        }
        out.push_str(line);
    }
    if out.is_empty() && !text.is_empty() {
        let cut = floor_char_boundary(text, budget.max_completion_chars);
        out.push_str(&text[..cut]);
    }
    out
}

/// Deterministic offline code completion used when `servers/soma` is unavailable or exceeds latency budget.
pub fn deterministic_offline_fallback(window: &CodeContextWindow) -> String {
    let current_line = window.prefix.rsplit('\n').next().unwrap_or("");
    let trimmed = current_line.trim();
    let indent_of_line: String = current_line
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .collect();
    let next_indent = format!("{}{}", indent_of_line, window.indent_unit);

    // 1. Structural block completion for common line starters.
    match window.lang {
        Lang::Rust | Lang::Go | Lang::Zig | Lang::C | Lang::Js => {
            if (trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("func ")
                || trimmed.starts_with("function "))
                && trimmed.ends_with(')')
                && !window.suffix.trim_start().starts_with('{')
            {
                return format!(" {{\n{next_indent}\n{indent_of_line}}}");
            }
            if (trimmed.starts_with("if ")
                || trimmed.starts_with("for ")
                || trimmed.starts_with("while ")
                || trimmed.starts_with("match "))
                && !trimmed.ends_with('{')
                && !trimmed.ends_with(';')
                && !window.suffix.trim_start().starts_with('{')
                && current_line.ends_with(' ')
            {
                return format!("{{\n{next_indent}\n{indent_of_line}}}");
            }
        }
        Lang::Python => {
            if (trimmed.starts_with("def ") || trimmed.starts_with("class "))
                && trimmed.ends_with(':')
                && window.suffix.trim_start().is_empty()
            {
                return format!("\n{next_indent}pass");
            }
        }
        _ => {}
    }

    // 2. Unclosed delimiter auto-closing on the current line.
    if !window.suffix.starts_with(')') && !window.suffix.starts_with(']') && !window.suffix.starts_with('}') {
        let mut parens = 0isize;
        let mut brackets = 0isize;
        let mut braces = 0isize;
        let mut in_double = false;
        let mut prev_escape = false;
        for ch in current_line.chars() {
            if prev_escape {
                prev_escape = false;
                continue;
            }
            if ch == '\\' && in_double {
                prev_escape = true;
                continue;
            }
            if ch == '"' {
                in_double = !in_double;
                continue;
            }
            if in_double {
                continue;
            }
            match ch {
                '(' => parens += 1,
                ')' => parens -= 1,
                '[' => brackets += 1,
                ']' => brackets -= 1,
                '{' => braces += 1,
                '}' => braces -= 1,
                _ => {}
            }
        }
        if in_double {
            return String::from("\"");
        }
        if parens > 0 && current_line.ends_with('(') {
            return String::from(")");
        }
        if brackets > 0 && current_line.ends_with('[') {
            return String::from("]");
        }
        if braces > 0 && current_line.ends_with('{') {
            return String::from("}");
        }
    }

    // 3. Deterministic identifier completion from buffer + mounted `.craft` hints.
    let ident_prefix: String = current_line
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    if ident_prefix.len() >= 2 {
        let mut candidates = BTreeSet::new();
        for text in [window.prefix.as_str(), window.suffix.as_str()] {
            for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if word.len() > ident_prefix.len() && word.starts_with(&ident_prefix) {
                    candidates.insert(word.to_string());
                }
            }
        }
        for craft in &window.active_crafts {
            if craft.name.starts_with(&ident_prefix) && craft.name.len() > ident_prefix.len() {
                candidates.insert(craft.name.clone());
            }
        }
        if let Some(best) = candidates.into_iter().next() {
            return best[ident_prefix.len()..].to_string();
        }
    }

    String::new()
}

/// Orchestrates `.craft` context building, FIM framing, latency-budgeted SOMA dispatch,
/// and deterministic offline fallback for Quil.
#[derive(Clone, Debug)]
pub struct SomaCompletionProvider {
    pub dialect: FimDialect,
    pub context_budget: ContextBudget,
    pub completion_budget: CompletionBudget,
    pub crafts: Vec<CraftProfile>,
}

impl Default for SomaCompletionProvider {
    fn default() -> Self {
        Self {
            dialect: FimDialect::SomaNative,
            context_budget: ContextBudget::default(),
            completion_budget: CompletionBudget::default(),
            crafts: Vec::new(),
        }
    }
}

impl SomaCompletionProvider {
    pub fn new(dialect: FimDialect, crafts: Vec<CraftProfile>) -> Self {
        Self {
            dialect,
            context_budget: ContextBudget::default(),
            completion_budget: CompletionBudget::default(),
            crafts,
        }
    }

    /// Requests a completion for `window` respecting `cancel` and `latency_budget_ms`.
    pub fn complete<B: CompletionBackend>(
        &self,
        window: &CodeContextWindow,
        backend: &mut B,
        started_ms: u64,
        cancel: &CancellationToken,
    ) -> CompletionResult {
        if cancel.is_cancelled() {
            return CompletionResult {
                text: String::new(),
                source: CompletionSource::Cancelled,
                mounted_crafts: window.active_crafts.clone(),
                elapsed_ms: 0,
            };
        }

        let fim = build_fim_prompt(window, self.dialect);
        let deadline_ms = started_ms.saturating_add(self.completion_budget.latency_budget_ms);

        match backend.complete_fim(&fim, started_ms, deadline_ms, cancel) {
            Ok((raw, finished_ms)) => {
                let elapsed_ms = finished_ms.saturating_sub(started_ms);
                if cancel.is_cancelled() {
                    return CompletionResult {
                        text: String::new(),
                        source: CompletionSource::Cancelled,
                        mounted_crafts: fim.mounted_crafts,
                        elapsed_ms,
                    };
                }
                if elapsed_ms > self.completion_budget.latency_budget_ms {
                    return self.timeout_or_fallback(window, fim.mounted_crafts, elapsed_ms);
                }
                let cleaned =
                    sanitize_completion(&raw, &fim.stop_tokens, &window.suffix, self.completion_budget);
                CompletionResult {
                    text: cleaned,
                    source: CompletionSource::SomaDaemon,
                    mounted_crafts: fim.mounted_crafts,
                    elapsed_ms,
                }
            }
            Err(BackendError::Cancelled) => CompletionResult {
                text: String::new(),
                source: CompletionSource::Cancelled,
                mounted_crafts: fim.mounted_crafts,
                elapsed_ms: 0,
            },
            Err(BackendError::TimedOut) => self.timeout_or_fallback(
                window,
                fim.mounted_crafts,
                self.completion_budget.latency_budget_ms,
            ),
            Err(BackendError::Unavailable | BackendError::ProtocolError) => CompletionResult {
                text: deterministic_offline_fallback(window),
                source: CompletionSource::OfflineFallback,
                mounted_crafts: fim.mounted_crafts,
                elapsed_ms: 0,
            },
        }
    }

    fn timeout_or_fallback(
        &self,
        window: &CodeContextWindow,
        mounted_crafts: Vec<CraftMount>,
        elapsed_ms: u64,
    ) -> CompletionResult {
        if self.completion_budget.fallback_on_timeout {
            CompletionResult {
                text: deterministic_offline_fallback(window),
                source: CompletionSource::OfflineFallback,
                mounted_crafts,
                elapsed_ms,
            }
        } else {
            CompletionResult {
                text: String::new(),
                source: CompletionSource::Cancelled,
                mounted_crafts,
                elapsed_ms,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_crafts() -> Vec<CraftProfile> {
        vec![
            CraftProfile {
                id: String::from("blake3:rust-nostd"),
                name: String::from("rust-nostd"),
                language_tags: vec![String::from("rust")],
                keywords: vec![String::from("no_std"), String::from("alloc")],
                priority: 50,
                scale_bps: 900,
                verified: true,
            },
            CraftProfile {
                id: String::from("blake3:unverified"),
                name: String::from("rogue-craft"),
                language_tags: vec![String::from("rust")],
                keywords: vec![String::from("no_std")],
                priority: 999,
                scale_bps: 1000,
                verified: false,
            },
            CraftProfile {
                id: String::from("blake3:py-helper"),
                name: String::from("python-scripts"),
                language_tags: vec![String::from("python")],
                keywords: vec![String::from("pytest")],
                priority: 30,
                scale_bps: 800,
                verified: true,
            },
        ]
    }

    struct MockBackend {
        response: Result<(String, u64), BackendError>,
        cancel_midflight: bool,
    }

    impl CompletionBackend for MockBackend {
        fn complete_fim(
            &mut self,
            _prompt: &FimPrompt,
            _now_ms: u64,
            _deadline_ms: u64,
            cancel: &CancellationToken,
        ) -> Result<(String, u64), BackendError> {
            if self.cancel_midflight {
                cancel.cancel();
            }
            self.response.clone()
        }
    }

    #[test]
    fn builds_utf8_safe_context_window_from_editor_and_selects_verified_crafts() {
        let src = "#![no_std]\nuse alloc::vec::Vec;\n// padding UTF-8: café 🚀\nfn compute_delta(x: i32) -> i32 {\n    let local_offset = x + 1;\n    local_\n}\n";
        let cursor = src.find("local_\n").unwrap() + "local_".len();
        let mut editor = Editor::from_bytes(src.as_bytes());
        editor.set_cursor(cursor);

        let crafts = sample_crafts();
        let budget = ContextBudget {
            max_prefix_bytes: 64,
            max_suffix_bytes: 32,
            max_import_lines: 4,
        };
        let win = build_context_window_from_editor(&editor, "crates/quil-core/src/demo.rs", &crafts, budget);

        assert_eq!(win.lang, Lang::Rust);
        assert!(win.imports_header.contains("#![no_std]"));
        assert!(win.imports_header.contains("use alloc::vec::Vec;"));
        assert!(win.prefix.ends_with("local_"));
        assert!(win.suffix.starts_with('\n'));
        // Unverified craft must never be mounted even with high priority.
        assert_eq!(win.active_crafts.len(), 1);
        assert_eq!(win.active_crafts[0].name, "rust-nostd");
    }

    #[test]
    fn frames_fim_prompt_for_all_dialects() {
        let win = build_context_window(
            "fn hello() {\n    \n}",
            17,
            "src/lib.rs",
            "    ",
            &sample_crafts(),
            ContextBudget::default(),
        );

        let qwen = build_fim_prompt(&win, FimDialect::QwenCoder);
        assert!(qwen.prompt_text.starts_with("<|fim_prefix|>"));
        assert!(qwen.prompt_text.contains("<|fim_suffix|>"));
        assert!(qwen.prompt_text.ends_with("<|fim_middle|>"));

        let soma = build_fim_prompt(&win, FimDialect::SomaNative);
        assert!(soma.prompt_text.contains("<|soma_lang:rust|>"));
        assert!(soma.prompt_text.contains("rust-nostd@900"));
    }

    #[test]
    fn enforces_latency_budget_cancellation_and_offline_fallback() {
        let crafts = sample_crafts();
        let provider = SomaCompletionProvider::new(FimDialect::SomaNative, crafts.clone());
        let src = "fn build_frame() {\n    let frame_count = 1;\n    frame_\n";
        let win = build_context_window(src, src.len() - 1, "src/main.rs", "    ", &crafts, ContextBudget::default());

        // 1. Fast backend response succeeds & strips stop tokens.
        let mut fast = MockBackend {
            response: Ok((String::from("count + 1<|soma_end|>ignored"), 1045)),
            cancel_midflight: false,
        };
        let cancel = CancellationToken::new();
        let ok = provider.complete(&win, &mut fast, 1000, &cancel);
        assert_eq!(ok.source, CompletionSource::SomaDaemon);
        assert_eq!(ok.text, "count + 1");
        assert_eq!(ok.elapsed_ms, 45);

        // 2. Exceeding latency budget triggers deterministic offline identifier fallback.
        let mut slow = MockBackend {
            response: Ok((String::from("slow_answer"), 1500)),
            cancel_midflight: false,
        };
        let timed = provider.complete(&win, &mut slow, 1000, &cancel);
        assert_eq!(timed.source, CompletionSource::OfflineFallback);
        assert_eq!(timed.text, "count");

        // 3. Unavailable daemon falls back cleanly (including structural snippets).
        let fn_win = build_context_window(
            "pub fn render_tile()",
            20,
            "src/ui.rs",
            "    ",
            &crafts,
            ContextBudget::default(),
        );
        let mut offline = MockBackend {
            response: Err(BackendError::Unavailable),
            cancel_midflight: false,
        };
        let fb = provider.complete(&fn_win, &mut offline, 1000, &cancel);
        assert_eq!(fb.source, CompletionSource::OfflineFallback);
        assert_eq!(fb.text, " {\n    \n}");

        // 4. Cooperative cancellation aborts without emitting stale text.
        let mut mid_cancel = MockBackend {
            response: Ok((String::from("stale"), 1010)),
            cancel_midflight: true,
        };
        let cancelled = provider.complete(&win, &mut mid_cancel, 1000, &cancel);
        assert_eq!(cancelled.source, CompletionSource::Cancelled);
        assert!(cancelled.text.is_empty());
    }
}
