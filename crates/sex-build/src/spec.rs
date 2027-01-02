// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust parser for `sexos_build_spec.toml` stages/profiles/targets plus
//! `SXSX` v1 hotswap deploy descriptors for single-crate `<1s` Cranelift +
//! `wild` dev rebuilds.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::cache::{sha256, Digest, SHA256_LEN_BYTES};
use crate::dag::{BuildGraph, CrateNode};

/// Magic prefix matching `crates/sex-hotswap` (`SXSX` v1 protocol).
pub const SXSX_DEPLOY_MAGIC: [u8; 4] = *b"SXSX";
/// Wire format version 1.
pub const SXSX_DEPLOY_VERSION_V1: u16 = 1;
/// Descriptor kind tag distinguishing a build hotswap trigger from a state capsule.
pub const SXSX_DEPLOY_KIND_TRIGGER: u16 = 0x0002;
/// Default quiesce drain timeout (2 ms = 2,000 us, matching `sex-hotswap`).
pub const DEFAULT_HOTSWAP_DRAIN_US: u64 = 2_000;
/// Target single-crate Cranelift + `wild` dev rebuild latency budget (<1s).
pub const DEFAULT_DEV_REBUILD_BUDGET_MS: u64 = 1_000;

/// SexOS compilation targets referenced in `sexos_build_spec.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BuildTarget {
    /// Bare-metal kernel & microkernel servers (`x86_64-sex.json`).
    X86_64Sex,
    /// SexOS native GUI / Weft / sandboxed programs (`x86_64-sex-app.json`).
    X86_64SexApp,
    /// SexOS `std`-enabled programs (`x86_64-sex-std.json`).
    X86_64SexStd,
    /// Any other custom target triple or JSON spec.
    Custom(String),
}

impl BuildTarget {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "x86_64-sex" | "x86_64-sex.json" => Self::X86_64Sex,
            "x86_64-sex-app" | "x86_64-sex-app.json" => Self::X86_64SexApp,
            "x86_64-sex-std" | "x86_64-sex-std.json" => Self::X86_64SexStd,
            other => Self::Custom(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::X86_64Sex => "x86_64-sex",
            Self::X86_64SexApp => "x86_64-sex-app",
            Self::X86_64SexStd => "x86_64-sex-std",
            Self::Custom(s) => s.as_str(),
        }
    }

    pub fn spec_json(&self) -> &str {
        match self {
            Self::X86_64Sex => "x86_64-sex.json",
            Self::X86_64SexApp => "x86_64-sex-app.json",
            Self::X86_64SexStd => "x86_64-sex-std.json",
            Self::Custom(s) => s.as_str(),
        }
    }

    fn wire_id(&self) -> u8 {
        match self {
            Self::X86_64Sex => 1,
            Self::X86_64SexApp => 2,
            Self::X86_64SexStd => 3,
            Self::Custom(_) => 0,
        }
    }

    fn from_wire_id(id: u8, custom: String) -> Option<Self> {
        match id {
            0 => Some(Self::Custom(custom)),
            1 => Some(Self::X86_64Sex),
            2 => Some(Self::X86_64SexApp),
            3 => Some(Self::X86_64SexStd),
            _ => None,
        }
    }
}

impl fmt::Display for BuildTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// SexOS Cargo profiles defined in root `Cargo.toml` and `sexos_build_spec.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BuildProfile {
    /// Standard optimized release profile (`release`).
    Release,
    /// Size-tuned + stripped profile for large document apps (`lean`, `opt-level = "s"`).
    Lean,
    /// Speed-tuned + stripped profile for 3D/video/browser apps (`lean-fast`, `opt-level = 3`).
    LeanFast,
    /// Fast `<1s` Cranelift + `wild` hotswap dev profile.
    DevCranelift,
    /// Any other custom profile.
    Custom(String),
}

impl BuildProfile {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "" | "release" => Self::Release,
            "lean" => Self::Lean,
            "lean-fast" => Self::LeanFast,
            "dev-cranelift" => Self::DevCranelift,
            other => Self::Custom(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Release => "release",
            Self::Lean => "lean",
            Self::LeanFast => "lean-fast",
            Self::DevCranelift => "dev-cranelift",
            Self::Custom(s) => s.as_str(),
        }
    }
}

impl fmt::Display for BuildProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Stage action types used in `sexos_build_spec.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageAction {
    PrepIsoRoot,
    CopyLimine,
    CargoPkg,
    CargoManifest,
    SysrootProgram,
    CopyFile,
    WifiFirmware,
    NvidiaFirmware,
    SplicyStudio,
    SofFirmware,
    FontPack,
    BootImage,
    PackageIso,
    LimineBiosInstall,
    Custom(String),
}

impl StageAction {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "prep_iso_root" => Self::PrepIsoRoot,
            "copy_limine" => Self::CopyLimine,
            "cargo_pkg" => Self::CargoPkg,
            "cargo_manifest" => Self::CargoManifest,
            "sysroot_program" => Self::SysrootProgram,
            "copy_file" => Self::CopyFile,
            "wifi_firmware" => Self::WifiFirmware,
            "nvidia_firmware" => Self::NvidiaFirmware,
            "splicy_studio" => Self::SplicyStudio,
            "sof_firmware" => Self::SofFirmware,
            "font_pack" => Self::FontPack,
            "boot_image" => Self::BootImage,
            "package_iso" => Self::PackageIso,
            "limine_bios_install" => Self::LimineBiosInstall,
            other => Self::Custom(other.to_string()),
        }
    }

    pub fn is_compile_stage(&self) -> bool {
        matches!(
            self,
            Self::CargoPkg | Self::CargoManifest | Self::SysrootProgram | Self::SplicyStudio
        )
    }
}

/// A parsed `[[stage]]` entry from `sexos_build_spec.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildStage {
    pub id: String,
    pub action: StageAction,
    pub target: BuildTarget,
    pub profile: BuildProfile,
    pub package: Option<String>,
    pub manifest: Option<String>,
    pub project: Option<String>,
    pub program: Option<String>,
    pub build_std: Option<String>,
    pub rustflags: String,
    pub source_artifact: Option<String>,
    pub dest_artifact: Option<String>,
    pub src: Option<String>,
    pub dst: Option<String>,
    pub consumed_inputs: Vec<String>,
    pub artifacts: Vec<String>,
}

/// Complete parsed representation of `sexos_build_spec.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildSpec {
    pub version: String,
    pub abi_version_hash: String,
    pub contract_sha256: String,
    pub default_target: BuildTarget,
    pub forbidden_env_vars: Vec<String>,
    pub forbidden_env_prefixes: Vec<String>,
    pub allowed_crates: Vec<String>,
    pub stages: Vec<BuildStage>,
}

/// Errors returned while parsing `sexos_build_spec.toml` or `SXSX` deploy descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecError {
    ParseError { line: usize, message: String },
    MissingField(&'static str),
    InvalidMagic,
    UnsupportedVersion(u16),
    TruncatedDescriptor,
    IntegrityMismatch,
    TrailingBytes(usize),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParseError { line, message } => {
                write!(f, "spec parse error at line {line}: {message}")
            }
            Self::MissingField(field) => write!(f, "missing required spec field: {field}"),
            Self::InvalidMagic => write!(f, "invalid SXSX deploy magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SXSX deploy version: {v}"),
            Self::TruncatedDescriptor => write!(f, "truncated SXSX deploy descriptor"),
            Self::IntegrityMismatch => write!(f, "SXSX deploy descriptor SHA-256 mismatch"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in SXSX descriptor"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TomlSection {
    Root,
    Spec,
    ForbiddenEnv,
    Allowed,
    Stage,
}

/// Returns `true` if `s` contains any forbidden raw C0 control character
/// (excluding `\t`, `\n`, `\r`), DEL (`0x7F`), or C1 control (`U+0080..=U+009F`).
#[inline]
fn contains_forbidden_control(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 {
            if b != b'\t' && b != b'\n' && b != b'\r' {
                return true;
            }
        } else if b == 0x7F {
            return true;
        } else if b == 0xC2 {
            if let Some(&next) = bytes.get(i + 1) {
                if (0x80..=0x9F).contains(&next) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// Fast SIMD-friendly whole-document pre-check: returns `true` iff every byte
/// in `input` is printable ASCII (`0x20..=0x7E`) or `\t`, `\n`, `\r`.
/// When `false`, the caller performs an exact line-by-line C0/DEL/C1 check.
#[inline]
fn is_fast_clean_ascii(input: &str) -> bool {
    let bytes = input.as_bytes();
    let mut chunks = bytes.chunks_exact(16);
    for chunk in &mut chunks {
        let mut bad = [0u8; 16];
        for i in 0..16 {
            let b = chunk[i];
            let ok = (b >= 0x20 && b < 0x7F) || b == b'\n' || b == b'\r' || b == b'\t';
            bad[i] = u8::from(!ok);
        }
        if u128::from_ne_bytes(bad) != 0 {
            return false;
        }
    }
    for &b in chunks.remainder() {
        let ok = (b >= 0x20 && b < 0x7F) || b == b'\n' || b == b'\r' || b == b'\t';
        if !ok {
            return false;
        }
    }
    true
}

/// Strips `# ...` comments outside double-quoted strings with a fast `contains` bypass.
#[inline]
fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    if !bytes.contains(&b'#') {
        return line;
    }
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' && in_quotes {
            escaped = true;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b'#' && !in_quotes {
            return &line[..i];
        }
    }
    line
}

/// Parses `sexos_build_spec.toml` in pure `no_std` Rust.
pub fn parse_build_spec(input: &str) -> Result<BuildSpec, SpecError> {
    if !is_fast_clean_ascii(input) {
        for (idx, raw_line) in input.lines().enumerate() {
            if contains_forbidden_control(raw_line) {
                return Err(SpecError::ParseError {
                    line: idx + 1,
                    message: "forbidden control character (C0/DEL/C1) in TOML input".to_string(),
                });
            }
        }
    }

    let mut section = TomlSection::Root;
    let mut version = String::new();
    let mut abi_version_hash = String::new();
    let mut contract_sha256 = String::new();
    let mut default_target = BuildTarget::X86_64Sex;
    let mut forbidden_env_vars = Vec::new();
    let mut forbidden_env_prefixes = Vec::new();
    let mut allowed_crates = Vec::new();
    let mut stages: Vec<BuildStage> = Vec::with_capacity((input.len() / 256).min(512));

    // Pending multi-line array state: (section, key, start_line, accumulator).
    let mut pending_array: Option<(TomlSection, &str, usize, Vec<String>)> = None;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        // Continue an open multi-line array.
        if let Some((arr_sec, arr_key, arr_start_line, mut items)) = pending_array.take() {
            let (parsed_items, closed) = parse_array_fragment(line, line_no)?;
            items.extend(parsed_items);
            if closed {
                apply_array(
                    arr_sec,
                    arr_key,
                    items,
                    &mut forbidden_env_vars,
                    &mut forbidden_env_prefixes,
                    &mut allowed_crates,
                    stages.last_mut(),
                );
            } else {
                pending_array = Some((arr_sec, arr_key, arr_start_line, items));
            }
            continue;
        }

        if line.as_bytes()[0] == b'[' {
            if line == "[spec]" {
                section = TomlSection::Spec;
                continue;
            }
            if line == "[forbidden_env]" {
                section = TomlSection::ForbiddenEnv;
                continue;
            }
            if line == "[allowed]" {
                section = TomlSection::Allowed;
                continue;
            }
            if line == "[[stage]]" {
                section = TomlSection::Stage;
                stages.push(BuildStage {
                    id: String::new(),
                    action: StageAction::Custom(String::new()),
                    target: default_target.clone(),
                    profile: BuildProfile::Release,
                    package: None,
                    manifest: None,
                    project: None,
                    program: None,
                    build_std: None,
                    rustflags: String::new(),
                    source_artifact: None,
                    dest_artifact: None,
                    src: None,
                    dst: None,
                    consumed_inputs: Vec::new(),
                    artifacts: Vec::new(),
                });
                continue;
            }
            if line.ends_with(']') {
                section = TomlSection::Root;
                continue;
            }
        }

        let Some((k, v)) = line.split_once('=') else {
            return Err(SpecError::ParseError {
                line: line_no,
                message: format!("expected key = value, got '{line}'"),
            });
        };
        let key = k.trim();
        let val = v.trim();

        if let Some(rest) = val.strip_prefix('[') {
            let (items, closed) = parse_array_fragment(rest, line_no)?;
            if closed {
                apply_array(
                    section,
                    key,
                    items,
                    &mut forbidden_env_vars,
                    &mut forbidden_env_prefixes,
                    &mut allowed_crates,
                    stages.last_mut(),
                );
            } else {
                pending_array = Some((section, key, line_no, items));
            }
            continue;
        }

        let s = parse_toml_string(val, line_no)?;
        match section {
            TomlSection::Spec => match key {
                "version" => version = s,
                "abi_version_hash" => abi_version_hash = s,
                "contract_sha256" => contract_sha256 = s,
                "target" => default_target = BuildTarget::parse(&s),
                _ => {}
            },
            TomlSection::Stage => {
                if let Some(st) = stages.last_mut() {
                    match key {
                        "id" => st.id = s,
                        "action" => st.action = StageAction::parse(&s),
                        "target" => st.target = BuildTarget::parse(&s),
                        "profile" => st.profile = BuildProfile::parse(&s),
                        "package" => st.package = Some(s),
                        "manifest" => st.manifest = Some(s),
                        "project" => st.project = Some(s),
                        "program" => st.program = Some(s),
                        "build_std" => st.build_std = Some(s),
                        "rustflags" => st.rustflags = s,
                        "source_artifact" => st.source_artifact = Some(s),
                        "dest_artifact" => st.dest_artifact = Some(s),
                        "src" => st.src = Some(s),
                        "dst" => st.dst = Some(s),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    if let Some((_, _, start_line, _)) = pending_array {
        return Err(SpecError::ParseError {
            line: start_line,
            message: "unterminated TOML array at EOF".to_string(),
        });
    }

    if version.is_empty() {
        return Err(SpecError::MissingField("spec.version"));
    }

    Ok(BuildSpec {
        version,
        abi_version_hash,
        contract_sha256,
        default_target,
        forbidden_env_vars,
        forbidden_env_prefixes,
        allowed_crates,
        stages,
    })
}

fn apply_array(
    section: TomlSection,
    key: &str,
    items: Vec<String>,
    forbidden_env_vars: &mut Vec<String>,
    forbidden_env_prefixes: &mut Vec<String>,
    allowed_crates: &mut Vec<String>,
    current_stage: Option<&mut BuildStage>,
) {
    match (section, key) {
        (TomlSection::ForbiddenEnv, "vars") => *forbidden_env_vars = items,
        (TomlSection::ForbiddenEnv, "prefixes") => *forbidden_env_prefixes = items,
        (TomlSection::Allowed, "crates") => *allowed_crates = items,
        (TomlSection::Stage, "consumed_inputs") => {
            if let Some(st) = current_stage {
                st.consumed_inputs = items;
            }
        }
        (TomlSection::Stage, "artifacts") => {
            if let Some(st) = current_stage {
                st.artifacts = items;
            }
        }
        _ => {}
    }
}

fn parse_toml_string(raw: &str, line_no: usize) -> Result<String, SpecError> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"' {
        let inner = &s[1..s.len() - 1];
        if !inner.as_bytes().contains(&b'\\') {
            return Ok(inner.to_string());
        }
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    } else if bytes.len() >= 2 && bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'' {
        Ok(s[1..s.len() - 1].to_string())
    } else {
        Err(SpecError::ParseError {
            line: line_no,
            message: format!("expected quoted string, got '{s}'"),
        })
    }
}

fn parse_array_fragment(fragment: &str, line_no: usize) -> Result<(Vec<String>, bool), SpecError> {
    let bytes = fragment.as_bytes();
    let mut items = Vec::new();
    let mut closed = false;
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                let start = i;
                let mut has_escape = false;
                let mut found_end = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        has_escape = true;
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        found_end = true;
                        break;
                    }
                    i += 1;
                }
                if !found_end {
                    return Err(SpecError::ParseError {
                        line: line_no,
                        message: "unterminated string inside TOML array".to_string(),
                    });
                }
                let inner = &fragment[start..i];
                i += 1;
                if !has_escape {
                    items.push(inner.to_string());
                } else {
                    let mut cur = String::with_capacity(inner.len());
                    let mut chars = inner.chars();
                    while let Some(c) = chars.next() {
                        if c == '\\' {
                            match chars.next() {
                                Some('n') => cur.push('\n'),
                                Some('t') => cur.push('\t'),
                                Some('r') => cur.push('\r'),
                                Some('"') => cur.push('"'),
                                Some('\\') => cur.push('\\'),
                                Some(other) => cur.push(other),
                                None => {
                                    return Err(SpecError::ParseError {
                                        line: line_no,
                                        message: "unterminated string inside TOML array".to_string(),
                                    });
                                }
                            }
                        } else {
                            cur.push(c);
                        }
                    }
                    items.push(cur);
                }
            }
            b']' => {
                closed = true;
                break;
            }
            b',' | b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            _ => {
                let other = fragment[i..].chars().next().unwrap_or('?');
                return Err(SpecError::ParseError {
                    line: line_no,
                    message: format!("unexpected char '{other}' inside TOML string array"),
                });
            }
        }
    }

    Ok((items, closed))
}

impl BuildSpec {
    /// Counts stages by target (`x86_64-sex`, `x86_64-sex-app`, `x86_64-sex-std`).
    pub fn stage_counts_by_target(&self) -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        for st in &self.stages {
            if st.action.is_compile_stage() {
                *map.entry(st.target.as_str().to_string()).or_insert(0) += 1;
            }
        }
        map
    }

    /// Counts stages by profile (`release`, `lean`, `lean-fast`).
    pub fn stage_counts_by_profile(&self) -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        for st in &self.stages {
            if st.action.is_compile_stage() {
                *map.entry(st.profile.as_str().to_string()).or_insert(0) += 1;
            }
        }
        map
    }

    /// Converts the parsed `sexos_build_spec.toml` into a weighted [`BuildGraph`]
    /// ready for critical-path + `.rmeta` pipelined scheduling.
    ///
    /// Dependency edges are inferred directly from `prep_iso_root`, `consumed_inputs`
    /// matching earlier stages' `dest_artifact`/`artifacts`, and the final image
    /// packaging chain (`boot_image` -> `package_iso` -> `limine_bios_install`).
    pub fn to_build_graph(&self) -> BuildGraph {
        let mut g = BuildGraph::new();
        // Map artifact path -> producing stage index in `self.stages`.
        let mut artifact_producer: BTreeMap<&str, usize> = BTreeMap::new();
        let mut prep_stage_idx: Option<usize> = None;
        let mut all_content_stages: Vec<usize> = Vec::with_capacity(self.stages.len());
        let mut boot_image_idx: Option<usize> = None;
        let mut package_iso_idx: Option<usize> = None;

        // O(1) per-stage dependency deduplication via generation stamps.
        let mut seen_dep = vec![0u32; self.stages.len()];
        let mut stamp = 0u32;

        for (stage_idx, st) in self.stages.iter().enumerate() {
            if st.id.is_empty() {
                continue;
            }
            if st.action == StageAction::PrepIsoRoot {
                prep_stage_idx = Some(stage_idx);
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen_dep.fill(0);
                stamp = 1;
            }
            seen_dep[stage_idx] = stamp;

            let mut deps: Vec<String> = Vec::new();
            let mut push_dep = |dep_idx: usize, seen: &mut [u32]| {
                if seen[dep_idx] != stamp {
                    seen[dep_idx] = stamp;
                    deps.push(self.stages[dep_idx].id.clone());
                }
            };

            // Every stage after prep_iso_root depends on prep_iso_root.
            if st.action != StageAction::PrepIsoRoot {
                if let Some(prep) = prep_stage_idx {
                    push_dep(prep, &mut seen_dep);
                }
            }

            // Wire explicit `consumed_inputs` -> producer stage.
            for input in &st.consumed_inputs {
                if let Some(&prod_idx) = artifact_producer.get(input.as_str()) {
                    if self.stages[prod_idx].id != st.id {
                        push_dep(prod_idx, &mut seen_dep);
                    }
                }
            }

            // Wire final image packaging funnel.
            match st.action {
                StageAction::BootImage => {
                    for &s_idx in &all_content_stages {
                        push_dep(s_idx, &mut seen_dep);
                    }
                    boot_image_idx = Some(stage_idx);
                }
                StageAction::PackageIso => {
                    if let Some(b_idx) = boot_image_idx {
                        push_dep(b_idx, &mut seen_dep);
                    } else {
                        for &s_idx in &all_content_stages {
                            push_dep(s_idx, &mut seen_dep);
                        }
                    }
                    package_iso_idx = Some(stage_idx);
                }
                StageAction::LimineBiosInstall => {
                    if let Some(p_idx) = package_iso_idx {
                        push_dep(p_idx, &mut seen_dep);
                    }
                }
                StageAction::PrepIsoRoot => {}
                _ => {
                    all_content_stages.push(stage_idx);
                }
            }

            let (meta_ms, cg_ms, link_ms, pack_ms, is_bin) = estimate_stage_durations(st);
            let node = CrateNode {
                name: st.id.clone(),
                target: st.target.as_str().to_string(),
                profile: st.profile.as_str().to_string(),
                deps,
                metadata_ms: meta_ms,
                codegen_ms: cg_ms,
                link_ms,
                pack_ms,
                is_binary: is_bin,
                rustflags: st.rustflags.clone(),
            };

            if g.add_crate(node).is_ok() {
                if let Some(ref dst) = st.dest_artifact {
                    artifact_producer.insert(dst.as_str(), stage_idx);
                }
                for art in &st.artifacts {
                    artifact_producer.insert(art.as_str(), stage_idx);
                }
            }
        }

        g
    }
}

/// Estimates historical stage durations (ms) based on crate identity, profile, and action.
fn estimate_stage_durations(st: &BuildStage) -> (u64, u64, u64, u64, bool) {
    match st.action {
        StageAction::PrepIsoRoot => (0, 0, 0, 50, false),
        StageAction::CopyLimine | StageAction::CopyFile => (0, 0, 0, 80, false),
        StageAction::WifiFirmware
        | StageAction::NvidiaFirmware
        | StageAction::SofFirmware
        | StageAction::FontPack => (0, 0, 0, 450, false),
        StageAction::BootImage => (0, 0, 0, 900, false),
        StageAction::PackageIso => (0, 0, 0, 1400, false),
        StageAction::LimineBiosInstall => (0, 0, 0, 150, false),
        StageAction::SplicyStudio => (2800, 10600, 2800, 600, true),
        StageAction::CargoPkg | StageAction::CargoManifest | StageAction::SysrootProgram => {
            let id = st.id.as_str();
            if id.contains("polyamour") || id.contains("gestalt") {
                (2500, 9500, 2500, 520, true)
            } else if id.contains("assuit") || id.contains("spreadeagle") || id.contains("web") {
                (2150, 8100, 2100, 460, true)
            } else if id.contains("kernel") {
                (1800, 6200, 1400, 350, true)
            } else if id.contains("splicy") || id.contains("moan") || id.contains("cabaret") {
                (1600, 5300, 1450, 340, true)
            } else if st.profile == BuildProfile::LeanFast || st.profile == BuildProfile::Lean {
                (1500, 4800, 1300, 310, true)
            } else if st.target == BuildTarget::X86_64SexStd {
                (620, 1750, 520, 160, true)
            } else {
                (850, 2450, 680, 200, true)
            }
        }
        StageAction::Custom(_) => (0, 0, 0, 100, false),
    }
}

// ============================================================================
// SXSX v1 Live-Hotswap Deploy Descriptor (Cranelift + wild <1s Dev Loop)
// ============================================================================

/// Codegen backend for single-crate dev hotswap rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodegenBackend {
    /// Pure-Rust Cranelift backend (`-Z codegen-backend=cranelift`) for `<1s` dev builds.
    Cranelift,
    /// LLVM backend for release / `lean` / `lean-fast` builds.
    Llvm,
}

impl CodegenBackend {
    fn wire_id(self) -> u8 {
        match self {
            Self::Cranelift => 1,
            Self::Llvm => 2,
        }
    }

    fn from_wire_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Cranelift),
            2 => Some(Self::Llvm),
            _ => None,
        }
    }
}

/// Linker backend for SexOS builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkerBackend {
    /// Pure-Rust `wild` linker (Path B5) for sub-100ms incremental linking.
    Wild,
    /// `rust-lld` linker.
    RustLld,
}

impl LinkerBackend {
    fn wire_id(self) -> u8 {
        match self {
            Self::Wild => 1,
            Self::RustLld => 2,
        }
    }

    fn from_wire_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Wild),
            2 => Some(Self::RustLld),
            _ => None,
        }
    }
}

/// `SXSX` v1 live-hotswap deploy trigger descriptor for single-crate `<1s`
/// Cranelift + `wild` dev rebuilds, compatible with `crates/sex-hotswap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotswapDeployDescriptor {
    pub crate_name: String,
    pub service_id: u32,
    pub pd_id: u32,
    pub generation_epoch: u64,
    pub target: BuildTarget,
    pub codegen_backend: CodegenBackend,
    pub linker: LinkerBackend,
    pub elf_sha256: Digest,
    pub capability_mask_hash: Digest,
    pub max_drain_us: u64,
    pub target_rebuild_budget_ms: u64,
}

impl HotswapDeployDescriptor {
    /// Creates a fast `<1s` Cranelift + `wild` hotswap deploy descriptor.
    pub fn fast_dev_hotswap(
        crate_name: impl Into<String>,
        service_id: u32,
        pd_id: u32,
        generation_epoch: u64,
        target: BuildTarget,
        elf_sha256: Digest,
        capability_mask_hash: Digest,
    ) -> Self {
        Self {
            crate_name: crate_name.into(),
            service_id,
            pd_id,
            generation_epoch,
            target,
            codegen_backend: CodegenBackend::Cranelift,
            linker: LinkerBackend::Wild,
            elf_sha256,
            capability_mask_hash,
            max_drain_us: DEFAULT_HOTSWAP_DRAIN_US,
            target_rebuild_budget_ms: DEFAULT_DEV_REBUILD_BUDGET_MS,
        }
    }

    /// Returns the exact `rustc` flags for this hotswap deploy configuration.
    pub fn rustc_flags(&self) -> Vec<String> {
        let mut flags = Vec::new();
        if self.codegen_backend == CodegenBackend::Cranelift {
            flags.push("-Z".to_string());
            flags.push("codegen-backend=cranelift".to_string());
        }
        match self.linker {
            LinkerBackend::Wild => {
                flags.push("-C".to_string());
                flags.push("linker=wild".to_string());
            }
            LinkerBackend::RustLld => {
                flags.push("-C".to_string());
                flags.push("linker=rust-lld".to_string());
            }
        }
        flags.push("--target".to_string());
        flags.push(self.target.spec_json().to_string());
        flags
    }

    /// Serializes the descriptor into `SXSX` v1 binary wire format with a
    /// trailing FIPS 180-4 SHA-256 integrity digest.
    pub fn encode(&self) -> Vec<u8> {
        let raw_name = self.crate_name.as_bytes();
        let name_bytes = &raw_name[..raw_name.len().min(u16::MAX as usize)];
        let raw_target = self.target.as_str().as_bytes();
        let target_bytes = &raw_target[..raw_target.len().min(u16::MAX as usize)];
        let mut buf = Vec::with_capacity(128 + name_bytes.len() + target_bytes.len());

        buf.extend_from_slice(&SXSX_DEPLOY_MAGIC);
        buf.extend_from_slice(&SXSX_DEPLOY_VERSION_V1.to_le_bytes());
        buf.extend_from_slice(&SXSX_DEPLOY_KIND_TRIGGER.to_le_bytes());
        buf.extend_from_slice(&self.service_id.to_le_bytes());
        buf.extend_from_slice(&self.pd_id.to_le_bytes());
        buf.extend_from_slice(&self.generation_epoch.to_le_bytes());
        buf.push(self.target.wire_id());
        buf.push(self.codegen_backend.wire_id());
        buf.push(self.linker.wire_id());
        buf.push(0); // reserved
        buf.extend_from_slice(&self.max_drain_us.to_le_bytes());
        buf.extend_from_slice(&self.target_rebuild_budget_ms.to_le_bytes());
        buf.extend_from_slice(self.elf_sha256.as_bytes());
        buf.extend_from_slice(self.capability_mask_hash.as_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(&(target_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(target_bytes);

        let trailer = sha256(&buf);
        buf.extend_from_slice(trailer.as_bytes());
        buf
    }

    /// Decodes and verifies a `SXSX` v1 binary deploy descriptor.
    pub fn decode(bytes: &[u8]) -> Result<Self, SpecError> {
        // Fixed header (108 bytes) + 2 length fields (4 bytes) + 32-byte SHA-256 trailer.
        const FIXED_HEADER: usize = 4 + 2 + 2 + 4 + 4 + 8 + 4 + 8 + 8 + 32 + 32;
        if bytes.len() < FIXED_HEADER + 4 + SHA256_LEN_BYTES {
            return Err(SpecError::TruncatedDescriptor);
        }

        let body_len = bytes.len() - SHA256_LEN_BYTES;
        let body = &bytes[..body_len];
        let expected_digest = sha256(body);
        if &bytes[body_len..] != expected_digest.as_bytes() {
            return Err(SpecError::IntegrityMismatch);
        }

        if &body[0..4] != &SXSX_DEPLOY_MAGIC {
            return Err(SpecError::InvalidMagic);
        }
        let version = u16::from_le_bytes([body[4], body[5]]);
        if version != SXSX_DEPLOY_VERSION_V1 {
            return Err(SpecError::UnsupportedVersion(version));
        }
        let kind = u16::from_le_bytes([body[6], body[7]]);
        if kind != SXSX_DEPLOY_KIND_TRIGGER {
            return Err(SpecError::InvalidMagic);
        }

        let service_id = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
        let pd_id = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
        let generation_epoch = u64::from_le_bytes(body[16..24].try_into().unwrap());
        let target_id = body[24];
        let codegen_backend =
            CodegenBackend::from_wire_id(body[25]).ok_or(SpecError::TruncatedDescriptor)?;
        let linker = LinkerBackend::from_wire_id(body[26]).ok_or(SpecError::TruncatedDescriptor)?;
        if body[27] != 0 {
            return Err(SpecError::TruncatedDescriptor);
        }
        let max_drain_us = u64::from_le_bytes(body[28..36].try_into().unwrap());
        let target_rebuild_budget_ms = u64::from_le_bytes(body[36..44].try_into().unwrap());

        let mut elf_sha = [0u8; 32];
        elf_sha.copy_from_slice(&body[44..76]);
        let mut cap_sha = [0u8; 32];
        cap_sha.copy_from_slice(&body[76..108]);

        let mut off = 108usize;
        if off + 2 > body.len() {
            return Err(SpecError::TruncatedDescriptor);
        }
        let name_len = u16::from_le_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        if off + name_len + 2 > body.len() {
            return Err(SpecError::TruncatedDescriptor);
        }
        let crate_name_str = core::str::from_utf8(&body[off..off + name_len])
            .map_err(|_| SpecError::TruncatedDescriptor)?;
        if contains_forbidden_control(crate_name_str) {
            return Err(SpecError::ParseError {
                line: 0,
                message: "forbidden control character in SXSX crate_name".to_string(),
            });
        }
        let crate_name = crate_name_str.to_string();
        off += name_len;

        let target_len = u16::from_le_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        if off + target_len > body.len() {
            return Err(SpecError::TruncatedDescriptor);
        }
        let target_str = core::str::from_utf8(&body[off..off + target_len])
            .map_err(|_| SpecError::TruncatedDescriptor)?;
        if contains_forbidden_control(target_str) {
            return Err(SpecError::ParseError {
                line: 0,
                message: "forbidden control character in SXSX target".to_string(),
            });
        }
        let target = BuildTarget::from_wire_id(target_id, target_str.to_string())
            .ok_or(SpecError::TruncatedDescriptor)?;
        off += target_len;

        if off != body.len() {
            return Err(SpecError::TrailingBytes(body.len() - off));
        }

        Ok(Self {
            crate_name,
            service_id,
            pd_id,
            generation_epoch,
            target,
            codegen_backend,
            linker,
            elf_sha256: Digest(elf_sha),
            capability_mask_hash: Digest(cap_sha),
            max_drain_us,
            target_rebuild_budget_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::SchedulerConfig;

    const SAMPLE_SPEC: &str = r#"
[spec]
version = "1.0.0"
abi_version_hash = "53e0407055be8d29469e7fdd384235f09e1ece5556351fb2c6f02a26eff7e437"
contract_sha256 = "093f260760273d6f40a0bab6330ea7f9d95f744a4d8a7464fb92241e10740df4"
target = "x86_64-sex.json"

[forbidden_env]
vars = [
  "SEXOS_BUILD_MODE",
  "RUSTC_BOOTSTRAP"
]
prefixes = ["CARGO_FEATURE_"]

[allowed]
crates = [
  "sex-kernel",
  "apps/polyamour/Cargo.toml"
]

[[stage]]
id = "prep_iso_root"
action = "prep_iso_root"
artifacts = ["iso_root"]

[[stage]]
id = "build_moanplug"
action = "cargo_manifest"
target = "x86_64-sex-app.json"
manifest = "apps/moanplug/Cargo.toml"
source_artifact = "target/x86_64-sex-app/release/moanplug"
dest_artifact = "iso_root/programs/moanplug"

[[stage]]
id = "build_sexfiles"
action = "cargo_manifest"
consumed_inputs = ["iso_root/programs/moanplug"]
manifest = "servers/sexfiles/Cargo.toml"
rustflags = "--cfg aes_force_soft"
source_artifact = "target/x86_64-sex/release/sexfiles"
dest_artifact = "iso_root/servers/sexfiles"

[[stage]]
id = "build_polyamour"
action = "cargo_manifest"
target = "x86_64-sex-app.json"
profile = "lean-fast"
manifest = "apps/polyamour/Cargo.toml"
source_artifact = "target/x86_64-sex-app/lean-fast/polyamour"
dest_artifact = "iso_root/programs/polyamour"

[[stage]]
id = "package_iso"
action = "package_iso"
artifacts = ["sexos-v1.0.0.iso"]
"#;

    #[test]
    fn parses_spec_and_wires_consumed_inputs_dag() {
        let spec = parse_build_spec(SAMPLE_SPEC).unwrap();
        assert_eq!(spec.version, "1.0.0");
        assert_eq!(spec.default_target, BuildTarget::X86_64Sex);
        assert_eq!(spec.forbidden_env_vars.len(), 2);
        assert_eq!(spec.allowed_crates.len(), 2);
        assert_eq!(spec.stages.len(), 5);

        let poly = spec
            .stages
            .iter()
            .find(|s| s.id == "build_polyamour")
            .unwrap();
        assert_eq!(poly.target, BuildTarget::X86_64SexApp);
        assert_eq!(poly.profile, BuildProfile::LeanFast);

        let graph = spec.to_build_graph();
        graph.validate().unwrap();
        let sexfiles = graph.get("build_sexfiles").unwrap();
        assert!(sexfiles.deps.contains(&"build_moanplug".to_string()));
        assert!(sexfiles.deps.contains(&"prep_iso_root".to_string()));

        let plan = graph.schedule(&SchedulerConfig::default()).unwrap();
        assert!(plan.makespan_ms > 0);
    }

    #[test]
    fn sxsx_hotswap_deploy_descriptor_roundtrips_and_detects_tampering() {
        let desc = HotswapDeployDescriptor::fast_dev_hotswap(
            "sexfiles",
            7,
            42,
            3,
            BuildTarget::X86_64Sex,
            sha256(b"new-sexfiles-elf"),
            sha256(b"cap-mask-v1"),
        );
        let flags = desc.rustc_flags();
        assert!(flags.contains(&"codegen-backend=cranelift".to_string()));
        assert!(flags.contains(&"linker=wild".to_string()));

        let wire = desc.encode();
        let decoded = HotswapDeployDescriptor::decode(&wire).unwrap();
        assert_eq!(decoded, desc);

        // Flip one bit in the payload -> SHA-256 trailer must reject.
        let mut tampered = wire.clone();
        tampered[10] ^= 0x01;
        assert_eq!(
            HotswapDeployDescriptor::decode(&tampered),
            Err(SpecError::IntegrityMismatch)
        );
    }
}
