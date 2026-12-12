// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust parser for `sexos_build_spec.toml` stages/profiles/targets plus
//! `SXSX` v1 hotswap deploy descriptors for single-crate `<1s` Cranelift +
//! `wild` dev rebuilds.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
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

    fn from_wire_id(id: u8, custom: String) -> Self {
        match id {
            1 => Self::X86_64Sex,
            2 => Self::X86_64SexApp,
            3 => Self::X86_64SexStd,
            _ => Self::Custom(custom),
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

/// Parses `sexos_build_spec.toml` in pure `no_std` Rust.
pub fn parse_build_spec(input: &str) -> Result<BuildSpec, SpecError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Root,
        Spec,
        ForbiddenEnv,
        Allowed,
        Stage,
    }

    let mut section = Section::Root;
    let mut version = String::new();
    let mut abi_version_hash = String::new();
    let mut contract_sha256 = String::new();
    let mut default_target = BuildTarget::X86_64Sex;
    let mut forbidden_env_vars = Vec::new();
    let mut forbidden_env_prefixes = Vec::new();
    let mut allowed_crates = Vec::new();
    let mut stages: Vec<BuildStage> = Vec::new();

    // Pending multi-line array state: (section, key, accumulator).
    let mut pending_array: Option<(Section, String, Vec<String>)> = None;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        // Continue an open multi-line array.
        if let Some((arr_sec, arr_key, mut items)) = pending_array.take() {
            let (parsed_items, closed) = parse_array_fragment(line, line_no)?;
            items.extend(parsed_items);
            if closed {
                apply_array(
                    arr_sec,
                    &arr_key,
                    items,
                    &mut forbidden_env_vars,
                    &mut forbidden_env_prefixes,
                    &mut allowed_crates,
                    stages.last_mut(),
                );
            } else {
                pending_array = Some((arr_sec, arr_key, items));
            }
            continue;
        }

        if line == "[spec]" {
            section = Section::Spec;
            continue;
        }
        if line == "[forbidden_env]" {
            section = Section::ForbiddenEnv;
            continue;
        }
        if line == "[allowed]" {
            section = Section::Allowed;
            continue;
        }
        if line == "[[stage]]" {
            section = Section::Stage;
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
        if line.starts_with('[') && line.ends_with(']') {
            section = Section::Root;
            continue;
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
                pending_array = Some((section, key.to_string(), items));
            }
            continue;
        }

        let s = parse_toml_string(val, line_no)?;
        match section {
            Section::Spec => match key {
                "version" => version = s,
                "abi_version_hash" => abi_version_hash = s,
                "contract_sha256" => contract_sha256 = s,
                "target" => default_target = BuildTarget::parse(&s),
                _ => {}
            },
            Section::Stage => {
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
    section: impl Copy,
    key: &str,
    items: Vec<String>,
    forbidden_env_vars: &mut Vec<String>,
    forbidden_env_prefixes: &mut Vec<String>,
    allowed_crates: &mut Vec<String>,
    current_stage: Option<&mut BuildStage>,
) {
    let _ = section;
    match key {
        "vars" => *forbidden_env_vars = items,
        "prefixes" => *forbidden_env_prefixes = items,
        "crates" => *allowed_crates = items,
        "consumed_inputs" => {
            if let Some(st) = current_stage {
                st.consumed_inputs = items;
            }
        }
        "artifacts" => {
            if let Some(st) = current_stage {
                st.artifacts = items;
            }
        }
        _ => {}
    }
}

/// Strips `# ...` comments outside of double-quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..i];
        }
    }
    line
}

fn parse_toml_string(raw: &str, line_no: usize) -> Result<String, SpecError> {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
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
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        Ok(s[1..s.len() - 1].to_string())
    } else {
        Err(SpecError::ParseError {
            line: line_no,
            message: format!("expected quoted string, got '{s}'"),
        })
    }
}

fn parse_array_fragment(fragment: &str, line_no: usize) -> Result<(Vec<String>, bool), SpecError> {
    let mut items = Vec::new();
    let mut closed = false;
    let mut in_quotes = false;
    let mut escaped = false;
    let mut cur = String::new();
    let mut has_token = false;

    for ch in fragment.chars() {
        if in_quotes {
            if escaped {
                match ch {
                    'n' => cur.push('\n'),
                    't' => cur.push('\t'),
                    '"' => cur.push('"'),
                    '\\' => cur.push('\\'),
                    other => cur.push(other),
                }
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
                items.push(core::mem::take(&mut cur));
                has_token = false;
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' => {
                    in_quotes = true;
                    has_token = true;
                }
                ']' => {
                    closed = true;
                    break;
                }
                ',' | ' ' | '\t' | '\r' => {}
                other => {
                    return Err(SpecError::ParseError {
                        line: line_no,
                        message: format!("unexpected char '{other}' inside TOML string array"),
                    });
                }
            }
        }
    }

    if in_quotes || has_token {
        return Err(SpecError::ParseError {
            line: line_no,
            message: "unterminated string inside TOML array".to_string(),
        });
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
        let mut artifact_producer: BTreeMap<String, String> = BTreeMap::new();
        let mut prep_stage_id: Option<String> = None;
        let mut all_content_stages: Vec<String> = Vec::new();
        let mut boot_image_id: Option<String> = None;
        let mut package_iso_id: Option<String> = None;

        for st in &self.stages {
            if st.id.is_empty() {
                continue;
            }
            if st.action == StageAction::PrepIsoRoot {
                prep_stage_id = Some(st.id.clone());
            }

            let mut deps: Vec<String> = Vec::new();

            // Every stage after prep_iso_root depends on prep_iso_root.
            if st.action != StageAction::PrepIsoRoot {
                if let Some(ref prep) = prep_stage_id {
                    deps.push(prep.clone());
                }
            }

            // Wire explicit `consumed_inputs` -> producer stage.
            for input in &st.consumed_inputs {
                if let Some(prod) = artifact_producer.get(input) {
                    if prod != &st.id && !deps.contains(prod) {
                        deps.push(prod.clone());
                    }
                }
            }

            // Wire final image packaging funnel.
            match st.action {
                StageAction::BootImage => {
                    for s in &all_content_stages {
                        if !deps.contains(s) {
                            deps.push(s.clone());
                        }
                    }
                    boot_image_id = Some(st.id.clone());
                }
                StageAction::PackageIso => {
                    if let Some(ref b) = boot_image_id {
                        if !deps.contains(b) {
                            deps.push(b.clone());
                        }
                    } else {
                        for s in &all_content_stages {
                            if !deps.contains(s) {
                                deps.push(s.clone());
                            }
                        }
                    }
                    package_iso_id = Some(st.id.clone());
                }
                StageAction::LimineBiosInstall => {
                    if let Some(ref p) = package_iso_id {
                        if !deps.contains(p) {
                            deps.push(p.clone());
                        }
                    }
                }
                StageAction::PrepIsoRoot => {}
                _ => {
                    all_content_stages.push(st.id.clone());
                }
            }

            let (meta_ms, cg_ms, link_ms, pack_ms, is_bin) = estimate_stage_durations(st);
            let mut node = if is_bin {
                CrateNode::binary(
                    st.id.clone(),
                    st.target.as_str(),
                    st.profile.as_str(),
                    meta_ms,
                    cg_ms,
                    link_ms,
                    pack_ms,
                    &[],
                )
            } else {
                CrateNode {
                    name: st.id.clone(),
                    target: st.target.as_str().to_string(),
                    profile: st.profile.as_str().to_string(),
                    deps: Vec::new(),
                    metadata_ms: meta_ms,
                    codegen_ms: cg_ms,
                    link_ms,
                    pack_ms,
                    is_binary: false,
                    rustflags: st.rustflags.clone(),
                }
            };
            node.deps = deps;
            node.rustflags = st.rustflags.clone();

            if g.add_crate(node).is_ok() {
                if let Some(ref dst) = st.dest_artifact {
                    artifact_producer.insert(dst.clone(), st.id.clone());
                }
                for art in &st.artifacts {
                    artifact_producer.insert(art.clone(), st.id.clone());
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
        let name_bytes = self.crate_name.as_bytes();
        let target_bytes = self.target.as_str().as_bytes();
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
        let crate_name = core::str::from_utf8(&body[off..off + name_len])
            .map_err(|_| SpecError::TruncatedDescriptor)?
            .to_string();
        off += name_len;

        let target_len = u16::from_le_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        if off + target_len > body.len() {
            return Err(SpecError::TruncatedDescriptor);
        }
        let target_str = core::str::from_utf8(&body[off..off + target_len])
            .map_err(|_| SpecError::TruncatedDescriptor)?
            .to_string();
        off += target_len;

        if off != body.len() {
            return Err(SpecError::TrailingBytes(body.len() - off));
        }

        Ok(Self {
            crate_name,
            service_id,
            pd_id,
            generation_epoch,
            target: BuildTarget::from_wire_id(target_id, target_str),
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
