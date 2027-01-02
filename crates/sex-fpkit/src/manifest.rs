// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay (`fpkit`) project, plugin, island, and Sexshop manifest parsing plus
//! strictly confined bundle asset mounting.
//!
//! Mirrors:
//! * `crates/foreplay-kit/src/lib.rs` (`Status`, `Plugin`)
//! * `crates/foreplay-showcase/src/launch.rs` (`ProjectLaunch`, `ProjectFile`, `LEVELS`)
//! * `templates/fernbank-island/island_config.json`
//! * SexOS `crates/sex-pkg` manifest and catalog item grammar (`valid_name`, `valid_rel`).

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::{HOSTED_LEVELS, MAX_MANIFEST_BYTES};

/// Maximum JSON nesting depth accepted by the manifest parser.
const MAX_JSON_DEPTH: usize = 32;

/// Maximum number of assets permitted inside a single in-memory bundle mount.
pub const MAX_BUNDLE_ASSETS: usize = 4096;

/// Maximum size of a single asset read through a bundle mount (64 MiB).
pub const MAX_ASSET_BYTES: usize = 64 * 1024 * 1024;

/// Maximum length of a Sexshop package or program name (`sex_pkg::NAME_MAX`).
pub const SEXPKG_NAME_MAX: usize = 16;

/// Maximum relative entry path length (`sex_pkg::ENTRY_NAME_MAX`).
pub const SEXPKG_REL_MAX: usize = 200;

/// `sex-pkg` grant bit for network access.
pub const GRANT_NETWORK: u32 = 1;

/// `sex-pkg` grant bit for microphone access.
pub const GRANT_MICROPHONE: u32 = 2;

/// Errors raised while parsing manifests or mounting/reading Foreplay bundles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BundleError {
    TooLarge,
    InvalidJson(&'static str),
    InvalidProject(&'static str),
    InvalidPlugin(&'static str),
    InvalidIslandConfig(&'static str),
    InvalidSexshopManifest(&'static str),
    UnsupportedLevel(String),
    PathRejected(&'static str),
    NotFound(String),
    Io(String),
}

impl core::fmt::Display for BundleError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BundleError::TooLarge => write!(f, "manifest or asset exceeds size limit"),
            BundleError::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            BundleError::InvalidProject(msg) => write!(f, "invalid Game.fpproject: {msg}"),
            BundleError::InvalidPlugin(msg) => write!(f, "invalid .fplugin manifest: {msg}"),
            BundleError::InvalidIslandConfig(msg) => write!(f, "invalid island_config.json: {msg}"),
            BundleError::InvalidSexshopManifest(msg) => write!(f, "invalid sexshop manifest: {msg}"),
            BundleError::UnsupportedLevel(lvl) => write!(f, "unsupported level \"{lvl}\""),
            BundleError::PathRejected(msg) => write!(f, "path rejected: {msg}"),
            BundleError::NotFound(path) => write!(f, "bundle file not found: {path}"),
            BundleError::Io(msg) => write!(f, "bundle I/O error: {msg}"),
        }
    }
}

/// Plugin availability status matching `foreplay_kit::Status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PluginStatus {
    #[default]
    Shipping,
    Experimental,
    MacOnly,
    External,
}

impl PluginStatus {
    pub fn parse(word: &str) -> Result<Self, BundleError> {
        match word {
            "shipping" => Ok(Self::Shipping),
            "experimental" => Ok(Self::Experimental),
            "mac-only" => Ok(Self::MacOnly),
            "external" => Ok(Self::External),
            _ => Err(BundleError::InvalidPlugin("unknown plugin status")),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Shipping => "shipping",
            Self::Experimental => "experimental",
            Self::MacOnly => "mac-only",
            Self::External => "external",
        }
    }
}

/// Minimal strict zero-copy `no_std` JSON AST for Foreplay manifests.
#[derive(Clone, Debug, PartialEq)]
enum JsonVal<'a> {
    Null,
    Bool(bool),
    Num { val: f64, exact_u64: Option<u64> },
    Str(Cow<'a, str>),
    Arr(Vec<JsonVal<'a>>),
    Obj(Vec<(Cow<'a, str>, JsonVal<'a>)>),
}

#[inline]
fn obj_get<'a, 'b>(entries: &'b [(Cow<'a, str>, JsonVal<'a>)], key: &str) -> Option<&'b JsonVal<'a>> {
    // Search from the back so duplicate keys match BTreeMap's last-write-wins semantics.
    entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k.as_ref() == key).then_some(v))
}

impl<'a> JsonVal<'a> {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_ref()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num { val, .. } if val.is_finite() => Some(*val),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        let u = self.as_u64()?;
        u32::try_from(u).ok()
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num { exact_u64: Some(u), .. } => Some(*u),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&[(Cow<'a, str>, JsonVal<'a>)]> {
        match self {
            Self::Obj(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal<'a>]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_vec3(&self) -> Option<[f32; 3]> {
        let arr = self.as_arr()?;
        if arr.len() != 3 {
            return None;
        }
        Some([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
        ])
    }

    fn as_string_list(&self) -> Option<Vec<String>> {
        let arr = self.as_arr()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_str()?.to_string());
        }
        Some(out)
    }
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut i = self.pos;
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        self.pos = i;
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn expect(&mut self, expected: u8) -> Result<(), BundleError> {
        if self.next() == Some(expected) {
            Ok(())
        } else {
            Err(BundleError::InvalidJson("unexpected character"))
        }
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal<'a>, BundleError> {
        if depth > MAX_JSON_DEPTH {
            return Err(BundleError::InvalidJson("nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(depth + 1),
            Some(b'[') => self.parse_arr(depth + 1),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => {
                self.eat_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.eat_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.eat_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            _ => Err(BundleError::InvalidJson("expected value")),
        }
    }

    fn eat_lit(&mut self, lit: &[u8]) -> Result<(), BundleError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(BundleError::InvalidJson("invalid literal"))
        }
    }

    fn parse_str(&mut self) -> Result<Cow<'a, str>, BundleError> {
        self.expect(b'"')?;
        let bytes = self.bytes;
        let len = bytes.len();
        let mut seg_start = self.pos;
        let mut i = self.pos;
        // Zero-copy fast path: borrow directly from input when string has no escapes.
        while i < len {
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(Cow::Borrowed(&self.input[seg_start..i]));
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err(BundleError::InvalidJson("unescaped control character"));
            }
            i += 1;
        }
        if i >= len {
            return Err(BundleError::InvalidJson("unterminated string"));
        }

        let mut out = String::with_capacity((i - seg_start) + 16);
        self.pos = i;
        loop {
            if self.pos > seg_start {
                out.push_str(&self.input[seg_start..self.pos]);
            }
            match self.next() {
                Some(b'"') => return Ok(Cow::Owned(out)),
                Some(b'\\') => {
                    match self.next() {
                        Some(b'"') => out.push('"'),
                        Some(b'\\') => out.push('\\'),
                        Some(b'/') => out.push('/'),
                        Some(b'b') => out.push('\u{0008}'),
                        Some(b'f') => out.push('\u{000C}'),
                        Some(b'n') => out.push('\n'),
                        Some(b'r') => out.push('\r'),
                        Some(b't') => out.push('\t'),
                        Some(b'u') => {
                            let cp = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&cp) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(BundleError::InvalidJson("unpaired UTF-16 surrogate"));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(BundleError::InvalidJson("invalid UTF-16 low surrogate"));
                                }
                                let combined = 0x10000
                                    + (((cp as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(combined)
                                    .ok_or(BundleError::InvalidJson("invalid Unicode scalar"))?
                            } else {
                                char::from_u32(cp as u32)
                                    .ok_or(BundleError::InvalidJson("invalid Unicode scalar"))?
                            };
                            out.push(ch);
                        }
                        _ => return Err(BundleError::InvalidJson("invalid string escape")),
                    }
                    seg_start = self.pos;
                    let mut j = self.pos;
                    while j < len {
                        let b = bytes[j];
                        if b == b'"' || b == b'\\' {
                            break;
                        }
                        if b < 0x20 {
                            return Err(BundleError::InvalidJson("unescaped control character"));
                        }
                        j += 1;
                    }
                    self.pos = j;
                }
                _ => return Err(BundleError::InvalidJson("unterminated string")),
            }
        }
    }

    #[inline]
    fn parse_hex4(&mut self) -> Result<u16, BundleError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(BundleError::InvalidJson("truncated \\u escape"))?;
        let d0 = hex_nibble(slice[0]).ok_or(BundleError::InvalidJson("invalid hex"))?;
        let d1 = hex_nibble(slice[1]).ok_or(BundleError::InvalidJson("invalid hex"))?;
        let d2 = hex_nibble(slice[2]).ok_or(BundleError::InvalidJson("invalid hex"))?;
        let d3 = hex_nibble(slice[3]).ok_or(BundleError::InvalidJson("invalid hex"))?;
        self.pos += 4;
        Ok((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
    }

    fn parse_num(&mut self) -> Result<JsonVal<'a>, BundleError> {
        let start = self.pos;
        let bytes = self.bytes;
        let len = bytes.len();
        let mut is_negative = false;
        let mut has_frac_or_exp = false;
        let mut int_acc: Option<u64> = Some(0);
        if self.pos < len && bytes[self.pos] == b'-' {
            is_negative = true;
            int_acc = None;
            self.pos += 1;
        }
        match self.next() {
            Some(b'0') => {}
            Some(b @ b'1'..=b'9') => {
                if let Some(acc) = int_acc.as_mut() {
                    *acc = (b - b'0') as u64;
                }
                while self.pos < len && bytes[self.pos].is_ascii_digit() {
                    let d = (bytes[self.pos] - b'0') as u64;
                    if let Some(acc) = int_acc {
                        int_acc = acc.checked_mul(10).and_then(|v| v.checked_add(d));
                    }
                    self.pos += 1;
                }
            }
            _ => return Err(BundleError::InvalidJson("invalid number")),
        }
        if self.pos < len && bytes[self.pos] == b'.' {
            has_frac_or_exp = true;
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < len && bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(BundleError::InvalidJson("empty fraction"));
            }
        }
        if self.pos < len && matches!(bytes[self.pos], b'e' | b'E') {
            has_frac_or_exp = true;
            self.pos += 1;
            if self.pos < len && matches!(bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < len && bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(BundleError::InvalidJson("empty exponent"));
            }
        }
        if !is_negative && !has_frac_or_exp {
            if let Some(u) = int_acc {
                return Ok(JsonVal::Num {
                    val: u as f64,
                    exact_u64: Some(u),
                });
            }
        }
        let s = &self.input[start..self.pos];
        let val = s
            .parse::<f64>()
            .map_err(|_| BundleError::InvalidJson("number out of range"))?;
        if !val.is_finite() {
            return Err(BundleError::InvalidJson("non-finite number"));
        }
        Ok(JsonVal::Num {
            val,
            exact_u64: None,
        })
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JsonVal<'a>, BundleError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonVal::Arr(items)),
                _ => return Err(BundleError::InvalidJson("expected ',' or ']'")),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JsonVal<'a>, BundleError> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_val(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonVal::Obj(entries)),
                _ => return Err(BundleError::InvalidJson("expected ',' or '}'")),
            }
        }
    }
}

fn parse_json_root<'a>(input: &'a str) -> Result<JsonVal<'a>, BundleError> {
    if input.len() > MAX_MANIFEST_BYTES {
        return Err(BundleError::TooLarge);
    }
    let mut parser = JsonParser::new(input);
    let val = parser.parse_val(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(BundleError::InvalidJson("trailing content"));
    }
    Ok(val)
}

/// Validates a `sex-pkg` lowercase identifier (`1..=16`, `[a-z0-9_-]`, leading alphanumeric).
pub fn is_valid_sexpkg_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= SEXPKG_NAME_MAX
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

/// Validates a bundle/folder identifier (`1..=64`, `[A-Za-z0-9_-]`).
pub fn validate_bundle_id(id: &str) -> Result<(), BundleError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(BundleError::PathRejected("invalid bundle id"));
    }
    Ok(())
}

/// Validates a bundle-relative asset path (no leading `/`, no `..`, no backslashes, no NUL/spaces).
pub fn validate_confined_path(rel: &str) -> Result<&str, BundleError> {
    if rel.is_empty() || rel.len() > SEXPKG_REL_MAX {
        return Err(BundleError::PathRejected("empty or overlong relative path"));
    }
    if rel.starts_with('/') || rel.ends_with('/') {
        return Err(BundleError::PathRejected("absolute or trailing-slash path"));
    }
    if rel.bytes().any(|b| b == 0 || b == b'\\' || !b.is_ascii_graphic()) {
        return Err(BundleError::PathRejected("forbidden byte in path"));
    }
    for part in rel.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err(BundleError::PathRejected("path traversal segment rejected"));
        }
    }
    Ok(rel)
}

/// Keeps only confined bundle-relative asset roots, dropping host-absolute or traversal paths.
pub fn sanitize_asset_roots(roots: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for root in roots {
        let trimmed = root.trim();
        if validate_confined_path(trimmed).is_ok() && !out.iter().any(|r| r == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// `launch` block of a `Game.fpproject` manifest (mirrors `foreplay_showcase::launch::ProjectLaunch`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProjectLaunch {
    pub level: Option<String>,
    pub spawn: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub render_scale: Option<f32>,
    pub frame_budget_ms: Option<f32>,
    pub fixed_resolution: Option<bool>,
}

/// Parsed `Game.fpproject` file (mirrors `foreplay_showcase::launch::ProjectFile`).
#[derive(Clone, Debug, PartialEq)]
pub struct FpProject {
    pub name: String,
    pub launch: ProjectLaunch,
    pub plugins: Vec<String>,
}

impl FpProject {
    /// Parse and validate a `Game.fpproject` JSON string.
    pub fn parse(text: &str) -> Result<Self, BundleError> {
        let root = parse_json_root(text)?;
        let obj = root
            .as_obj()
            .ok_or(BundleError::InvalidProject("root must be a JSON object"))?;
        let name = match obj_get(obj, "name") {
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or(BundleError::InvalidProject("name must be a string"))?
                    .trim();
                if s.len() > 128 || s.chars().any(char::is_control) {
                    return Err(BundleError::InvalidProject("invalid characters in project name"));
                }
                s.to_string()
            }
            None => String::new(),
        };
        let mut launch = ProjectLaunch::default();
        if let Some(lv) = obj_get(obj, "launch") {
            let lobj = lv
                .as_obj()
                .ok_or(BundleError::InvalidProject("launch must be a JSON object"))?;
            if let Some(v) = obj_get(lobj, "level") {
                launch.level = Some(
                    v.as_str()
                        .ok_or(BundleError::InvalidProject("launch.level must be a string"))?
                        .to_string(),
                );
            }
            if let Some(v) = obj_get(lobj, "spawn") {
                let s = v
                    .as_str()
                    .ok_or(BundleError::InvalidProject("launch.spawn must be a string"))?;
                if s.is_empty() || s.len() > 64 || s.bytes().any(|b| !b.is_ascii_graphic()) {
                    return Err(BundleError::InvalidProject("invalid launch.spawn"));
                }
                launch.spawn = Some(s.to_string());
            }
            if let Some(v) = obj_get(lobj, "width") {
                let w = v
                    .as_u32()
                    .ok_or(BundleError::InvalidProject("launch.width must be an integer"))?;
                if w == 0 || w > 7680 {
                    return Err(BundleError::InvalidProject("launch.width out of range"));
                }
                launch.width = Some(w);
            }
            if let Some(v) = obj_get(lobj, "height") {
                let h = v
                    .as_u32()
                    .ok_or(BundleError::InvalidProject("launch.height must be an integer"))?;
                if h == 0 || h > 4320 {
                    return Err(BundleError::InvalidProject("launch.height out of range"));
                }
                launch.height = Some(h);
            }
            if let Some(v) = obj_get(lobj, "render_scale") {
                let s = v
                    .as_f64()
                    .ok_or(BundleError::InvalidProject("launch.render_scale must be a number"))?
                    as f32;
                if !s.is_finite() || !(0.25..=2.0).contains(&s) {
                    return Err(BundleError::InvalidProject("launch.render_scale out of range"));
                }
                launch.render_scale = Some(s);
            }
            if let Some(v) = obj_get(lobj, "frame_budget_ms") {
                let b = v
                    .as_f64()
                    .ok_or(BundleError::InvalidProject("launch.frame_budget_ms must be a number"))?
                    as f32;
                if !b.is_finite() || !(1.0..=250.0).contains(&b) {
                    return Err(BundleError::InvalidProject("launch.frame_budget_ms out of range"));
                }
                launch.frame_budget_ms = Some(b);
            }
            if let Some(v) = obj_get(lobj, "fixed_resolution") {
                launch.fixed_resolution = Some(
                    v.as_bool()
                        .ok_or(BundleError::InvalidProject("launch.fixed_resolution must be bool"))?,
                );
            }
        }
        let plugins = match obj_get(obj, "plugins") {
            Some(v) => {
                let list = v
                    .as_string_list()
                    .ok_or(BundleError::InvalidProject("plugins must be an array of strings"))?;
                for p in &list {
                    validate_bundle_id(p)?;
                }
                list
            }
            None => Vec::new(),
        };
        let project = Self {
            name,
            launch,
            plugins,
        };
        project.validate()?;
        Ok(project)
    }

    /// Validate that the project targets a supported level.
    pub fn validate(&self) -> Result<(), BundleError> {
        if let Some(level) = &self.launch.level {
            if !HOSTED_LEVELS.contains(&level.as_str()) {
                return Err(BundleError::UnsupportedLevel(level.clone()));
            }
        }
        Ok(())
    }

    /// Effective level id (defaults to `"fernbank-island"`).
    pub fn level(&self) -> &str {
        self.launch.level.as_deref().unwrap_or(HOSTED_LEVELS[0])
    }

    /// Effective spawn name (defaults to `"plaza"`).
    pub fn spawn(&self) -> &str {
        self.launch.spawn.as_deref().unwrap_or("plaza")
    }
}

/// Parsed `plugins/<id>.fplugin` manifest (mirrors `foreplay_kit::Plugin`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    pub category: String,
    pub summary: String,
    pub status: PluginStatus,
    pub krate: String,
    pub paths: Vec<String>,
    pub entry: Vec<String>,
    pub controls: BTreeMap<String, String>,
    pub depends: Vec<String>,
    pub tags: Vec<String>,
    pub license: String,
}

impl PluginManifest {
    pub fn parse(text: &str) -> Result<Self, BundleError> {
        let root = parse_json_root(text)?;
        let obj = root
            .as_obj()
            .ok_or(BundleError::InvalidPlugin("root must be a JSON object"))?;
        let id = obj_get(obj, "id")
            .and_then(JsonVal::as_str)
            .ok_or(BundleError::InvalidPlugin("missing id"))?
            .to_string();
        validate_bundle_id(&id)?;
        let status = match obj_get(obj, "status").and_then(JsonVal::as_str) {
            Some(s) => PluginStatus::parse(s)?,
            None => PluginStatus::Shipping,
        };
        let paths = match obj_get(obj, "paths") {
            Some(v) => {
                let list = v
                    .as_string_list()
                    .ok_or(BundleError::InvalidPlugin("paths must be string array"))?;
                for p in &list {
                    let _ = validate_confined_path(p)?;
                }
                list
            }
            None => Vec::new(),
        };
        let mut controls = BTreeMap::new();
        if let Some(cv) = obj_get(obj, "controls") {
            let cobj = cv
                .as_obj()
                .ok_or(BundleError::InvalidPlugin("controls must be object"))?;
            for (k, v) in cobj {
                let act = v
                    .as_str()
                    .ok_or(BundleError::InvalidPlugin("control action must be string"))?;
                controls.insert(k.as_ref().to_string(), act.to_string());
            }
        }
        let str_field = |k: &str| {
            obj_get(obj, k)
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string()
        };
        let list_field = |k: &str| -> Result<Vec<String>, BundleError> {
            match obj_get(obj, k) {
                Some(v) => v
                    .as_string_list()
                    .ok_or(BundleError::InvalidPlugin("expected string array")),
                None => Ok(Vec::new()),
            }
        };
        Ok(Self {
            id,
            name: str_field("name"),
            category: str_field("category"),
            summary: str_field("summary"),
            status,
            krate: str_field("crate"),
            paths,
            entry: list_field("entry")?,
            controls,
            depends: list_field("depends")?,
            tags: list_field("tags")?,
            license: str_field("license"),
        })
    }
}

/// Fernbank Island configuration parsed from `templates/fernbank-island/island_config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct IslandConfig {
    pub schema_version: String,
    pub id: String,
    pub name: String,
    pub seed: u64,
    pub island_radius_m: f32,
    pub world_radius_m: f32,
    pub sea_level_m: f32,
    pub plateau_elevation_m: f32,
    pub tunnel_ring_radius_m: f32,
    pub tunnel_ring_depth_m: f32,
    pub waterfall_cliff_z_m: f32,
    pub alpine_lake_center: [f32; 3],
    pub plunge_pool_center: [f32; 3],
    pub surf_break_center: [f32; 3],
    pub harbor_village_center: [f32; 3],
    pub old_town_center: [f32; 3],
    pub lookout_spire_center: [f32; 3],
    pub bunker_door_center: [f32; 3],
    pub dark_ops_core_center: [f32; 3],
    pub sdf_cave_center: [f32; 3],
    /// Sanitized bundle-relative asset roots (host absolute paths are stripped on parse).
    pub asset_roots: Vec<String>,
    /// Count of host-absolute or unsafe roots rejected during parse.
    pub dropped_unsafe_roots: usize,
}

impl IslandConfig {
    pub fn parse(text: &str) -> Result<Self, BundleError> {
        let root = parse_json_root(text)?;
        let obj = root
            .as_obj()
            .ok_or(BundleError::InvalidIslandConfig("root must be a JSON object"))?;
        let req_str = |k: &str| {
            obj_get(obj, k)
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .ok_or(BundleError::InvalidIslandConfig("missing string field"))
        };
        let req_f32 = |k: &str| {
            obj_get(obj, k)
                .and_then(JsonVal::as_f64)
                .map(|n| n as f32)
                .filter(|n| n.is_finite())
                .ok_or(BundleError::InvalidIslandConfig("missing numeric field"))
        };
        let req_vec3 = |k: &str| {
            obj_get(obj, k)
                .and_then(JsonVal::as_vec3)
                .ok_or(BundleError::InvalidIslandConfig("missing vec3 field"))
        };
        let id = req_str("id")?;
        validate_bundle_id(&id)?;
        let raw_roots = match obj_get(obj, "recycled_asset_roots") {
            Some(v) => v
                .as_string_list()
                .ok_or(BundleError::InvalidIslandConfig("recycled_asset_roots must be array"))?,
            None => Vec::new(),
        };
        let asset_roots = sanitize_asset_roots(&raw_roots);
        let dropped_unsafe_roots = raw_roots.len().saturating_sub(asset_roots.len());
        let island_radius_m = req_f32("island_radius_m")?;
        let world_radius_m = req_f32("world_radius_m")?;
        if island_radius_m <= 0.0 || world_radius_m < island_radius_m {
            return Err(BundleError::InvalidIslandConfig("invalid island/world radius"));
        }
        Ok(Self {
            schema_version: req_str("schema_version")?,
            id,
            name: req_str("name")?,
            seed: obj_get(obj, "seed")
                .and_then(JsonVal::as_u64)
                .ok_or(BundleError::InvalidIslandConfig("missing seed"))?,
            island_radius_m,
            world_radius_m,
            sea_level_m: req_f32("sea_level_m")?,
            plateau_elevation_m: req_f32("plateau_elevation_m")?,
            tunnel_ring_radius_m: req_f32("tunnel_ring_radius_m")?,
            tunnel_ring_depth_m: req_f32("tunnel_ring_depth_m")?,
            waterfall_cliff_z_m: req_f32("waterfall_cliff_z_m")?,
            alpine_lake_center: req_vec3("alpine_lake_center")?,
            plunge_pool_center: req_vec3("plunge_pool_center")?,
            surf_break_center: req_vec3("surf_break_center")?,
            harbor_village_center: req_vec3("harbor_village_center")?,
            old_town_center: req_vec3("old_town_center")?,
            lookout_spire_center: req_vec3("lookout_spire_center")?,
            bunker_door_center: req_vec3("bunker_door_center")?,
            dark_ops_core_center: req_vec3("dark_ops_core_center")?,
            sdf_cave_center: req_vec3("sdf_cave_center")?,
            asset_roots,
            dropped_unsafe_roots,
        })
    }
}

/// Foreplay extension metadata embedded inside a `sex-pkg` (Sexshop) package manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SexshopManifest {
    pub name: String,
    pub version: String,
    pub program: String,
    pub summary: String,
    pub license: String,
    pub grants: u32,
    pub engine: String,
    pub level: String,
    pub project_file: String,
    pub plugins: Vec<String>,
    pub fullscreen_default: bool,
    pub gamepad_supported: bool,
    pub category: String,
}

impl SexshopManifest {
    /// Parse a `sex-pkg` key=value manifest carrying Foreplay (`fpkit_*`) metadata.
    pub fn parse(text: &str) -> Result<Self, BundleError> {
        if text.len() > MAX_MANIFEST_BYTES {
            return Err(BundleError::TooLarge);
        }
        let mut name = None;
        let mut version = None;
        let mut program = None;
        let mut summary = String::new();
        let mut license = String::new();
        let mut grants = 0u32;
        let mut engine = String::new();
        let mut level = HOSTED_LEVELS[0].to_string();
        let mut project_file = "Game.fpproject".to_string();
        let mut plugins = Vec::new();
        let mut fullscreen_default = true;
        let mut gamepad_supported = true;
        let mut category = "games".to_string();

        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (k, v) = line
                .split_once('=')
                .ok_or(BundleError::InvalidSexshopManifest("line missing '='"))?;
            let v = v.trim();
            match k.trim() {
                "name" => {
                    if !is_valid_sexpkg_name(v) {
                        return Err(BundleError::InvalidSexshopManifest("invalid package name"));
                    }
                    name = Some(v.to_string());
                }
                "version" => {
                    if !is_valid_version(v) {
                        return Err(BundleError::InvalidSexshopManifest("invalid version"));
                    }
                    version = Some(v.to_string());
                }
                "program" => {
                    if !is_valid_sexpkg_name(v) {
                        return Err(BundleError::InvalidSexshopManifest("invalid program name"));
                    }
                    program = Some(v.to_string());
                }
                "summary" => summary = v.chars().filter(|c| !c.is_control()).take(120).collect(),
                "license" => license = v.chars().filter(|c| !c.is_control()).take(60).collect(),
                "grant" => match v {
                    "network" => grants |= GRANT_NETWORK,
                    "microphone" => grants |= GRANT_MICROPHONE,
                    _ => return Err(BundleError::InvalidSexshopManifest("unknown grant")),
                },
                "engine" => {
                    if v.len() > 64 || v.bytes().any(|b| b < 0x20 || b >= 0x7F) {
                        return Err(BundleError::InvalidSexshopManifest("invalid engine name"));
                    }
                    engine = v.to_string();
                }
                "fpkit_level" => {
                    if !HOSTED_LEVELS.contains(&v) {
                        return Err(BundleError::UnsupportedLevel(v.to_string()));
                    }
                    level = v.to_string();
                }
                "fpkit_project" => {
                    let _ = validate_confined_path(v)?;
                    project_file = v.to_string();
                }
                "fpkit_plugins" => {
                    plugins.clear();
                    for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        validate_bundle_id(item)?;
                        plugins.push(item.to_string());
                    }
                }
                "fpkit_fullscreen" => {
                    fullscreen_default = parse_strict_bool(v)
                        .ok_or(BundleError::InvalidSexshopManifest("invalid fpkit_fullscreen bool"))?;
                }
                "fpkit_gamepad" => {
                    gamepad_supported = parse_strict_bool(v)
                        .ok_or(BundleError::InvalidSexshopManifest("invalid fpkit_gamepad bool"))?;
                }
                "category" => {
                    if !is_valid_sexpkg_name(v) {
                        return Err(BundleError::InvalidSexshopManifest("invalid category"));
                    }
                    category = v.to_string();
                }
                // Unknown keys are ignored without granting any authority (matches sex-pkg).
                _ => {}
            }
        }
        let name = name.ok_or(BundleError::InvalidSexshopManifest("missing name"))?;
        let version = version.ok_or(BundleError::InvalidSexshopManifest("missing version"))?;
        let program = program.unwrap_or_else(|| name.clone());
        Ok(Self {
            name,
            version,
            program,
            summary,
            license,
            grants,
            engine,
            level,
            project_file,
            plugins,
            fullscreen_default,
            gamepad_supported,
            category,
        })
    }

    /// Render a `sex-pkg` manifest text block accepted by `crates/sex-pkg`.
    pub fn to_manifest_text(&self) -> String {
        let mut s = String::with_capacity(512);
        let _ = writeln!(s, "name={}", self.name);
        let _ = writeln!(s, "version={}", self.version);
        let _ = writeln!(s, "program={}", self.program);
        if !self.summary.is_empty() {
            let _ = writeln!(s, "summary={}", self.summary);
        }
        if !self.license.is_empty() {
            let _ = writeln!(s, "license={}", self.license);
        }
        if self.grants & GRANT_NETWORK != 0 {
            let _ = writeln!(s, "grant=network");
        }
        if self.grants & GRANT_MICROPHONE != 0 {
            let _ = writeln!(s, "grant=microphone");
        }
        if !self.engine.is_empty() {
            let _ = writeln!(s, "engine={}", self.engine);
        }
        let _ = writeln!(s, "fpkit_level={}", self.level);
        let _ = writeln!(s, "fpkit_project={}", self.project_file);
        if !self.plugins.is_empty() {
            s.push_str("fpkit_plugins=");
            for (i, plugin) in self.plugins.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(plugin);
            }
            s.push('\n');
        }
        let _ = writeln!(s, "fpkit_fullscreen={}", self.fullscreen_default as u8);
        let _ = writeln!(s, "fpkit_gamepad={}", self.gamepad_supported as u8);
        let _ = writeln!(s, "category={}", self.category);
        s
    }

    /// Emit one `sexos-store.txt` catalog line accepted by `sex_pkg::index::parse`.
    pub fn to_catalog_line(
        &self,
        archive_file: &str,
        bytes: u64,
        sha256_hex: &str,
        featured: bool,
    ) -> Result<String, BundleError> {
        let _ = validate_confined_path(archive_file)?;
        if !archive_file.ends_with(".sexpkg") {
            return Err(BundleError::InvalidSexshopManifest("catalog file must end in .sexpkg"));
        }
        if sha256_hex.len() != 64 || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(BundleError::InvalidSexshopManifest("sha256 must be 64 hex chars"));
        }
        let grants = match (self.grants & GRANT_NETWORK != 0, self.grants & GRANT_MICROPHONE != 0) {
            (false, false) => "none",
            (true, false) => "network",
            (false, true) => "microphone",
            (true, true) => "network,microphone",
        };
        let mut line = format!(
            "name={} version={} file={} bytes={} sha256={} grants={} category={}",
            self.name, self.version, archive_file, bytes, sha256_hex, grants, self.category
        );
        if featured {
            line.push_str(" featured=1");
        }
        if !self.summary.is_empty() {
            let _ = write!(line, " summary={}", self.summary);
        }
        Ok(line)
    }

    /// Build a default Sexshop manifest from a parsed [`FpProject`].
    pub fn from_project(name: &str, version: &str, project: &FpProject) -> Result<Self, BundleError> {
        if !is_valid_sexpkg_name(name) {
            return Err(BundleError::InvalidSexshopManifest("invalid package name"));
        }
        if !is_valid_version(version) {
            return Err(BundleError::InvalidSexshopManifest("invalid version"));
        }
        Ok(Self {
            name: name.to_string(),
            version: version.to_string(),
            program: name.to_string(),
            summary: if project.name.is_empty() {
                "Foreplay game bundle".to_string()
            } else {
                format!("{} (Foreplay {})", project.name, project.level())
            },
            license: "GPL-3.0-only".to_string(),
            grants: 0,
            engine: "foreplay".to_string(),
            level: project.level().to_string(),
            project_file: "Game.fpproject".to_string(),
            plugins: project.plugins.clone(),
            fullscreen_default: true,
            gamepad_supported: true,
            category: "games".to_string(),
        })
    }
}

fn parse_strict_bool(v: &str) -> Option<bool> {
    match v {
        "1" | "true" => Some(true),
        "0" | "false" => Some(false),
        _ => None,
    }
}

fn is_valid_version(s: &str) -> bool {
    let mut parts = 0usize;
    for part in s.split('.') {
        if parts == 4
            || part.is_empty()
            || part.len() > 9
            || !part.bytes().all(|b| b.is_ascii_digit())
        {
            return false;
        }
        parts += 1;
    }
    parts > 0
}

/// Loaded metadata describing a mounted Foreplay game bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleDescriptor {
    pub id: String,
    pub root: String,
    pub project: FpProject,
    pub island: Option<IslandConfig>,
    pub sexshop: Option<SexshopManifest>,
    pub asset_count: usize,
}

/// Confined read-only asset mount interface for a Foreplay game bundle.
pub trait BundleMount {
    /// Bundle root path (e.g. `/data/sexport/games/fernbank`).
    fn root(&self) -> &str;

    /// Read a confined bundle-relative asset completely into memory.
    fn read_asset(&mut self, rel_path: &str) -> Result<Vec<u8>, BundleError>;

    /// List confined bundle-relative asset paths available inside this mount.
    fn list_assets(&mut self) -> Result<Vec<String>, BundleError>;

    /// Returns `true` if a confined bundle-relative asset exists.
    fn exists(&mut self, rel_path: &str) -> bool {
        validate_confined_path(rel_path).is_ok() && self.read_asset(rel_path).is_ok()
    }

    /// Parse and validate `Game.fpproject`, optional `island_config.json`, and
    /// optional `sexshop.manifest` from this mount.
    fn load_descriptor(&mut self, bundle_id: &str) -> Result<BundleDescriptor, BundleError> {
        validate_bundle_id(bundle_id)?;
        let sexshop = match self.read_asset("sexshop.manifest") {
            Ok(bytes) => {
                if bytes.len() > MAX_MANIFEST_BYTES {
                    return Err(BundleError::TooLarge);
                }
                let text = core::str::from_utf8(&bytes)
                    .map_err(|_| BundleError::InvalidSexshopManifest("not valid UTF-8"))?;
                Some(SexshopManifest::parse(text)?)
            }
            Err(BundleError::NotFound(_)) => None,
            Err(e) => return Err(e),
        };

        let project_rel = sexshop
            .as_ref()
            .map(|m| m.project_file.as_str())
            .unwrap_or("Game.fpproject");
        let project_rel = validate_confined_path(project_rel)?;
        let project_bytes = self.read_asset(project_rel)?;
        if project_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(BundleError::TooLarge);
        }
        let project_text = core::str::from_utf8(&project_bytes)
            .map_err(|_| BundleError::InvalidProject("not valid UTF-8"))?;
        let project = FpProject::parse(project_text)?;
        if let Some(m) = &sexshop {
            if let Some(lvl) = &project.launch.level {
                if lvl != &m.level {
                    return Err(BundleError::InvalidSexshopManifest("fpkit_level mismatches project level"));
                }
            }
        }

        let island = match self.read_asset("island_config.json") {
            Ok(bytes) => {
                if bytes.len() > MAX_MANIFEST_BYTES {
                    return Err(BundleError::TooLarge);
                }
                let text = core::str::from_utf8(&bytes)
                    .map_err(|_| BundleError::InvalidIslandConfig("not valid UTF-8"))?;
                Some(IslandConfig::parse(text)?)
            }
            Err(BundleError::NotFound(_)) => None,
            Err(e) => return Err(e),
        };

        let asset_count = self.list_assets()?.len();
        Ok(BundleDescriptor {
            id: bundle_id.to_string(),
            root: self.root().to_string(),
            project,
            island,
            sexshop,
            asset_count,
        })
    }
}

/// Deterministic in-memory confined bundle mount used in tests and embedded bundles.
#[derive(Clone, Debug)]
pub struct MemoryBundleMount {
    root: String,
    assets: BTreeMap<String, Vec<u8>>,
}

impl MemoryBundleMount {
    pub fn new(root: &str) -> Self {
        Self {
            root: root.to_string(),
            assets: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, rel_path: &str, bytes: Vec<u8>) -> Result<(), BundleError> {
        let rel = validate_confined_path(rel_path)?;
        if self.assets.len() >= MAX_BUNDLE_ASSETS && !self.assets.contains_key(rel) {
            return Err(BundleError::TooLarge);
        }
        if bytes.len() > MAX_ASSET_BYTES {
            return Err(BundleError::TooLarge);
        }
        self.assets.insert(rel.to_string(), bytes);
        Ok(())
    }
}

impl BundleMount for MemoryBundleMount {
    fn root(&self) -> &str {
        &self.root
    }

    fn read_asset(&mut self, rel_path: &str) -> Result<Vec<u8>, BundleError> {
        let rel = validate_confined_path(rel_path)?;
        self.assets
            .get(rel)
            .cloned()
            .ok_or_else(|| BundleError::NotFound(rel.to_string()))
    }

    fn list_assets(&mut self) -> Result<Vec<String>, BundleError> {
        Ok(self.assets.keys().cloned().collect())
    }
}
