// SPDX-License-Identifier: GPL-3.0-only
//! SOMA model discovery, bounded header parsing (GGUF / Safetensors / Zebra weight
//! manifests), quantization classification, and RTX VRAM budget estimation.
//!
//! Pure Rust with zero `llama.cpp` dependency:
//! - Scans `SEXOS_SOMA_DIR`, `~/.soma/models`, `/models`, `@/models`, and local `models`.
//! - Fail-closed path validation rejects `..` traversal, NUL bytes, and oversized headers.
//! - Reads only container metadata headers (`<= 16 MiB`), never loading tensor weight blobs.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use vegavis_core::json::{self, Value};

/// Maximum GGUF or safetensors header bytes read into memory (16 MiB).
pub const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum metadata KV pairs accepted from an untrusted GGUF file.
pub const MAX_KV_COUNT: u64 = 8192;
/// Maximum tensor descriptors accepted from an untrusted GGUF file.
pub const MAX_TENSOR_COUNT: u64 = 32_768;
/// Maximum single string length in GGUF metadata.
pub const MAX_STRING_BYTES: u64 = 65_536;
/// Maximum directory depth when scanning SOMA model roots.
const MAX_SCAN_DEPTH: usize = 3;
/// Maximum files inspected per scan root.
const MAX_SCAN_ENTRIES: usize = 512;

/// Default RTX 3070 VRAM budget (8 GiB) when no override is configured.
pub const DEFAULT_RTX_VRAM_BYTES: u64 = 8 * (1u64 << 30);
/// Default context window assumed for VRAM estimation when metadata omits one.
pub const DEFAULT_EST_CONTEXT: u32 = 4096;
/// Scratch / QMD / staging buffer overhead reserved on the RTX (64 MiB).
const RUNTIME_VRAM_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;

/// Container format discovered in `~/.soma/models` or model roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    ZebraManifest,
}

impl ModelFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gguf => "GGUF",
            Self::Safetensors => "Safetensors",
            Self::ZebraManifest => "Zebra",
        }
    }
}

/// Normalized weight quantization family.
#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantKind {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q4_K_M,
    Q4_K_S,
    Q5_K,
    Q6_K,
    Q8_K,
    Iq4Xs,
    Affine4,
    F16,
    Bf16,
    F32,
    Other(String),
}

impl QuantKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q4_K_M => "Q4_K_M",
            Self::Q4_K_S => "Q4_K_S",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::Iq4Xs => "IQ4_XS",
            Self::Affine4 => "Affine4",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::Other(s) => s.as_str(),
        }
    }

    /// Higher rank = higher fidelity when breaking ties among models that fit VRAM.
    pub fn quality_rank(&self) -> u8 {
        match self {
            Self::F32 => 100,
            Self::Bf16 | Self::F16 => 90,
            Self::Q8_K | Self::Q8_0 => 80,
            Self::Q6_K => 70,
            Self::Q5_K | Self::Q5_1 | Self::Q5_0 => 60,
            Self::Q4_K_M | Self::Q4_K => 52,
            Self::Q4_K_S | Self::Affine4 => 48,
            Self::Iq4Xs => 45,
            Self::Q4_1 | Self::Q4_0 => 40,
            Self::Q3_K => 30,
            Self::Q2_K => 20,
            Self::Other(_) => 10,
        }
    }

    pub fn from_tag(tag: &str) -> Self {
        let up = tag.trim().to_ascii_uppercase();
        if up.contains("Q4_K_M") { return Self::Q4_K_M; }
        if up.contains("Q4_K_S") { return Self::Q4_K_S; }
        if up.contains("Q4_K") { return Self::Q4_K; }
        if up.contains("Q6_K") { return Self::Q6_K; }
        if up.contains("Q5_K") { return Self::Q5_K; }
        if up.contains("Q3_K") { return Self::Q3_K; }
        if up.contains("Q2_K") { return Self::Q2_K; }
        if up.contains("Q8_K") { return Self::Q8_K; }
        if up.contains("IQ4_XS") { return Self::Iq4Xs; }
        if up.contains("AFFINE") || up.contains("MLX4") || up.contains("A4_64") { return Self::Affine4; }
        if up.contains("Q4_0") { return Self::Q4_0; }
        if up.contains("Q4_1") { return Self::Q4_1; }
        if up.contains("Q5_0") { return Self::Q5_0; }
        if up.contains("Q5_1") { return Self::Q5_1; }
        if up.contains("Q8_0") { return Self::Q8_0; }
        if up.contains("BF16") { return Self::Bf16; }
        if up.contains("F16") || up.contains("FP16") { return Self::F16; }
        if up.contains("F32") || up.contains("FP32") { return Self::F32; }
        if up.is_empty() { Self::Other("unknown".into()) } else { Self::Other(up) }
    }
}

/// Whether the model fits in the target GPU's VRAM budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramFit {
    FitsVram,
    PartialOffload,
    ExceedsVram,
}

impl VramFit {
    pub fn label(self) -> &'static str {
        match self {
            Self::FitsVram => "Fits RTX VRAM",
            Self::PartialOffload => "Tight fit",
            Self::ExceedsVram => "Exceeds RTX VRAM",
        }
    }
}

/// Metadata parsed from a discovered SOMA model artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaModel {
    pub id: String,
    pub display_name: String,
    pub path: PathBuf,
    pub format: ModelFormat,
    pub architecture: String,
    pub context_length: u32,
    pub layer_count: u32,
    pub quant: QuantKind,
    pub file_bytes: u64,
    pub vram_est_bytes: u64,
    pub kv_cache_est_bytes: u64,
    pub tensor_count: u64,
}

impl SomaModel {
    pub fn fit_for(&self, vram_bytes: u64) -> VramFit {
        if vram_bytes == 0 {
            return VramFit::ExceedsVram;
        }
        if self.vram_est_bytes <= vram_bytes.saturating_mul(92) / 100 {
            VramFit::FitsVram
        } else if self.file_bytes <= vram_bytes {
            VramFit::PartialOffload
        } else {
            VramFit::ExceedsVram
        }
    }

    pub fn summary_line(&self) -> String {
        let vram_gib = self.vram_est_bytes as f64 / (1u64 << 30) as f64;
        format!(
            "{} · {} · {} · {} · {}L · ctx {} · ~{:.2} GiB VRAM",
            self.display_name,
            self.format.label(),
            self.quant.as_str(),
            self.architecture,
            self.layer_count,
            self.context_length,
            vram_gib
        )
    }
}

/// Fail-closed validation errors for SOMA model discovery and header parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelParseError {
    InvalidPath(String),
    Io(String),
    InvalidMagic(String),
    UnsupportedVersion(u32),
    HeaderTooLarge(u64),
    MalformedMetadata(String),
}

impl fmt::Display for ModelParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(p) => write!(f, "unsafe or invalid model path: {p}"),
            Self::Io(e) => write!(f, "model I/O error: {e}"),
            Self::InvalidMagic(m) => write!(f, "invalid model container magic: {m}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            Self::HeaderTooLarge(n) => write!(f, "model header exceeds safety cap ({n} bytes)"),
            Self::MalformedMetadata(m) => write!(f, "malformed model metadata: {m}"),
        }
    }
}

impl std::error::Error for ModelParseError {}

/// Rejects `..` components, NUL bytes, and empty paths (fail-closed).
pub fn validate_safe_path(path: &Path) -> Result<(), ModelParseError> {
    let raw = path.to_string_lossy();
    if raw.is_empty() || raw.contains('\0') {
        return Err(ModelParseError::InvalidPath(raw.into_owned()));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(ModelParseError::InvalidPath(format!(
                "parent traversal ('..') is forbidden: {raw}"
            )));
        }
    }
    Ok(())
}

/// Returns candidate SOMA model directories in priority order:
/// 1. Explicit override paths (from `--soma-dir` or settings)
/// 2. `SEXOS_SOMA_DIR` / `SEXOS_SOMA_DIR/models`
/// 3. `~/.soma/models` and `~/.soma`
/// 4. SexOS system paths (`/models`, `@/models`, `@/system/soma/models`, `models`)
pub fn resolve_soma_model_dirs(explicit_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if validate_safe_path(&p).is_ok() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    for r in explicit_roots {
        push_unique(r.join("models"));
        push_unique(r.clone());
    }
    if let Ok(env_dir) = std::env::var("SEXOS_SOMA_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if !p.as_os_str().is_empty() {
            push_unique(p.join("models"));
            push_unique(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home.trim()).join(".soma");
        push_unique(p.join("models"));
        push_unique(p);
    }
    for sys in ["/models", "@/models", "@/system/soma/models", "models"] {
        push_unique(PathBuf::from(sys));
    }
    dirs
}

/// Scans SOMA model directories and parses metadata headers safely without loading tensor blobs.
pub fn discover_soma_models(explicit_roots: &[PathBuf]) -> Vec<SomaModel> {
    let mut models = Vec::new();
    let mut seen_paths: Vec<PathBuf> = Vec::new();
    for root in resolve_soma_model_dirs(explicit_roots) {
        if !root.is_dir() {
            continue;
        }
        scan_dir(&root, &root, 0, &mut 0usize, &mut seen_paths, &mut models);
    }
    models.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
            .then_with(|| b.quant.quality_rank().cmp(&a.quant.quality_rank()))
    });
    models
}

fn scan_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    budget: &mut usize,
    seen: &mut Vec<PathBuf>,
    out: &mut Vec<SomaModel>,
) {
    if depth > MAX_SCAN_DEPTH || *budget >= MAX_SCAN_ENTRIES {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        if *budget >= MAX_SCAN_ENTRIES {
            break;
        }
        *budget += 1;
        let path = entry.path();
        if validate_safe_path(&path).is_err() {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        if meta.file_type().is_symlink() {
            // Fail closed on symlinks escaping the scan root.
            let Ok(canon_root) = fs::canonicalize(root) else { continue };
            let Ok(canon_path) = fs::canonicalize(&path) else { continue };
            if !canon_path.starts_with(&canon_root) {
                continue;
            }
        }
        if meta.is_dir() {
            scan_dir(root, &path, depth + 1, budget, seen, out);
            continue;
        }
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen.contains(&canonical) {
            continue;
        }
        if let Ok(model) = inspect_model_file(&path) {
            seen.push(canonical);
            out.push(model);
        }
    }
}

/// Inspects an explicit model file (`.gguf`, `.safetensors`, `.zebra.json`, `.zebra.toml`, `zebra-manifest.json`).
pub fn inspect_model_file(path: &Path) -> Result<SomaModel, ModelParseError> {
    validate_safe_path(path)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| ModelParseError::InvalidPath(path.to_string_lossy().into_owned()))?;
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        parse_gguf_header(path)
    } else if lower.ends_with(".safetensors") {
        parse_safetensors_header(path)
    } else if lower.ends_with(".zebra.json")
        || lower == "zebra-manifest.json"
        || lower.ends_with(".zebra.toml")
        || lower == "zebra.toml"
    {
        parse_zebra_manifest(path)
    } else {
        Err(ModelParseError::InvalidPath(format!(
            "unsupported model extension: {name}"
        )))
    }
}

/// Chooses the best model/quantization matching an optional preferred quant tag and VRAM budget.
pub fn pick_best_model(
    models: &[SomaModel],
    vram_bytes: u64,
    preferred_quant: Option<&str>,
) -> Option<usize> {
    if models.is_empty() {
        return None;
    }
    if let Some(pref) = preferred_quant.map(str::trim).filter(|s| !s.is_empty()) {
        let pref_q = QuantKind::from_tag(pref);
        if let Some((idx, _)) = models
            .iter()
            .enumerate()
            .filter(|(_, m)| m.quant == pref_q || m.quant.as_str().eq_ignore_ascii_case(pref))
            .max_by_key(|(_, m)| (m.fit_for(vram_bytes) == VramFit::FitsVram, m.file_bytes))
        {
            return Some(idx);
        }
    }
    models
        .iter()
        .enumerate()
        .max_by_key(|(_, m)| {
            let fit_score = match m.fit_for(vram_bytes) {
                VramFit::FitsVram => 2u8,
                VramFit::PartialOffload => 1,
                VramFit::ExceedsVram => 0,
            };
            (fit_score, m.quant.quality_rank())
        })
        .map(|(i, _)| i)
}

#[derive(Clone, Debug)]
enum GgufVal {
    U32(u32),
    I32(i32),
    U64(u64),
    Str(String),
    Other,
}

impl GgufVal {
    fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Bounded streaming GGUF v2/v3 header parser. Reads only KV + tensor table metadata.
pub fn parse_gguf_header(path: &Path) -> Result<SomaModel, ModelParseError> {
    validate_safe_path(path)?;
    let file = File::open(path).map_err(|e| ModelParseError::Io(e.to_string()))?;
    let file_bytes = file.metadata().map_err(|e| ModelParseError::Io(e.to_string()))?.len();
    if file_bytes < 24 {
        return Err(ModelParseError::MalformedMetadata("GGUF file shorter than 24B header".into()));
    }
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| ModelParseError::Io(e.to_string()))?;
    if magic != *b"GGUF" {
        return Err(ModelParseError::InvalidMagic(format!("{magic:02x?}")));
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(ModelParseError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if kv_count > MAX_KV_COUNT {
        return Err(ModelParseError::HeaderTooLarge(kv_count));
    }
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(ModelParseError::HeaderTooLarge(tensor_count));
    }

    let mut kv = BTreeMap::<String, GgufVal>::new();
    for _ in 0..kv_count {
        ensure_header_pos(&mut r)?;
        let key = read_gguf_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        let val = read_gguf_value(&mut r, ty, 0)?;
        kv.insert(key, val);
    }

    let mut type_counts = BTreeMap::<u32, u64>::new();
    for _ in 0..tensor_count {
        ensure_header_pos(&mut r)?;
        let _name = read_gguf_string(&mut r)?;
        let n_dims = read_u32(&mut r)?;
        if n_dims == 0 || n_dims > 8 {
            return Err(ModelParseError::MalformedMetadata(format!(
                "invalid tensor rank {n_dims}"
            )));
        }
        let mut elems = 1u64;
        for _ in 0..n_dims {
            let dim = read_u64(&mut r)?;
            elems = elems.saturating_mul(dim);
        }
        let ggml_ty = read_u32(&mut r)?;
        let _offset = read_u64(&mut r)?;
        *type_counts.entry(ggml_ty).or_default() += elems.max(1);
    }

    let header_end = r.stream_position().map_err(|e| ModelParseError::Io(e.to_string()))?;
    let arch = kv
        .get("general.architecture")
        .and_then(GgufVal::as_str)
        .unwrap_or("llama")
        .to_string();
    let display_name = kv
        .get("general.name")
        .and_then(GgufVal::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(String::from)
        .unwrap_or_else(|| stem_name(path));
    let context_length = lookup_arch_u32(&kv, &arch, "context_length").unwrap_or(DEFAULT_EST_CONTEXT);
    let layer_count = lookup_arch_u32(&kv, &arch, "block_count").unwrap_or(0);
    let embd = lookup_arch_u32(&kv, &arch, "embedding_length").unwrap_or(2048);
    let heads = lookup_arch_u32(&kv, &arch, "attention.head_count").unwrap_or(16).max(1);
    let kv_heads = lookup_arch_u32(&kv, &arch, "attention.head_count_kv").unwrap_or(heads);
    let head_dim = lookup_arch_u32(&kv, &arch, "attention.key_length").unwrap_or(embd / heads);

    let file_type = kv.get("general.file_type").and_then(GgufVal::as_u32);
    let quant = infer_gguf_quant(&type_counts, file_type, path);

    let weights_bytes = file_bytes.saturating_sub(header_end);
    let kv_cache_est_bytes = estimate_kv_cache_bytes(
        layer_count,
        kv_heads,
        head_dim,
        context_length.min(8192),
    );
    let vram_est_bytes = weights_bytes
        .saturating_add(kv_cache_est_bytes)
        .saturating_add(RUNTIME_VRAM_OVERHEAD_BYTES);

    Ok(SomaModel {
        id: path.to_string_lossy().into_owned(),
        display_name,
        path: path.to_path_buf(),
        format: ModelFormat::Gguf,
        architecture: arch,
        context_length,
        layer_count,
        quant,
        file_bytes,
        vram_est_bytes,
        kv_cache_est_bytes,
        tensor_count,
    })
}

fn ensure_header_pos(r: &mut BufReader<File>) -> Result<(), ModelParseError> {
    let pos = r.stream_position().map_err(|e| ModelParseError::Io(e.to_string()))?;
    if pos > MAX_HEADER_BYTES {
        return Err(ModelParseError::HeaderTooLarge(pos));
    }
    Ok(())
}

fn read_u8(r: &mut impl Read) -> Result<u8, ModelParseError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| ModelParseError::Io(e.to_string()))?;
    Ok(b[0])
}

fn read_u32(r: &mut impl Read) -> Result<u32, ModelParseError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| ModelParseError::Io(e.to_string()))?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32(r: &mut impl Read) -> Result<i32, ModelParseError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| ModelParseError::Io(e.to_string()))?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, ModelParseError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| ModelParseError::Io(e.to_string()))?;
    Ok(u64::from_le_bytes(b))
}

fn skip_bytes(r: &mut (impl Read + Seek), n: u64) -> Result<(), ModelParseError> {
    r.seek(SeekFrom::Current(
        i64::try_from(n).map_err(|_| ModelParseError::HeaderTooLarge(n))?,
    ))
    .map_err(|e| ModelParseError::Io(e.to_string()))?;
    Ok(())
}

fn read_gguf_string(r: &mut impl Read) -> Result<String, ModelParseError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(ModelParseError::HeaderTooLarge(len));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).map_err(|e| ModelParseError::Io(e.to_string()))?;
    String::from_utf8(buf).map_err(|_| ModelParseError::MalformedMetadata("non-UTF-8 string".into()))
}

fn read_gguf_value(
    r: &mut (impl Read + Seek),
    ty: u32,
    depth: usize,
) -> Result<GgufVal, ModelParseError> {
    if depth > 8 {
        return Err(ModelParseError::MalformedMetadata("GGUF array nesting > 8".into()));
    }
    match ty {
        0 | 1 | 7 => {
            let _ = read_u8(r)?;
            Ok(GgufVal::Other)
        }
        2 | 3 => {
            skip_bytes(r, 2)?;
            Ok(GgufVal::Other)
        }
        4 => Ok(GgufVal::U32(read_u32(r)?)),
        5 => Ok(GgufVal::I32(read_i32(r)?)),
        6 => {
            skip_bytes(r, 4)?;
            Ok(GgufVal::Other)
        }
        8 => Ok(GgufVal::Str(read_gguf_string(r)?)),
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            if count > 1_000_000 {
                return Err(ModelParseError::HeaderTooLarge(count));
            }
            if let Some(fixed) = fixed_gguf_type_bytes(elem_ty) {
                skip_bytes(r, count.saturating_mul(fixed))?;
            } else {
                for _ in 0..count {
                    let _ = read_gguf_value(r, elem_ty, depth + 1)?;
                }
            }
            Ok(GgufVal::Other)
        }
        10 => Ok(GgufVal::U64(read_u64(r)?)),
        11 | 12 => {
            skip_bytes(r, 8)?;
            Ok(GgufVal::Other)
        }
        other => Err(ModelParseError::MalformedMetadata(format!(
            "unknown GGUF value type {other}"
        ))),
    }
}

fn fixed_gguf_type_bytes(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn lookup_arch_u32(kv: &BTreeMap<String, GgufVal>, arch: &str, suffix: &str) -> Option<u32> {
    let key = format!("{arch}.{suffix}");
    if let Some(v) = kv.get(&key).and_then(GgufVal::as_u32) {
        return Some(v);
    }
    for prefix in ["llama", "qwen2", "qwen3", "gemma", "gemma2", "mistral", "phi3"] {
        let alt = format!("{prefix}.{suffix}");
        if let Some(v) = kv.get(&alt).and_then(GgufVal::as_u32) {
            return Some(v);
        }
    }
    None
}

fn ggml_type_to_quant(ty: u32) -> Option<QuantKind> {
    match ty {
        0 => Some(QuantKind::F32),
        1 => Some(QuantKind::F16),
        2 => Some(QuantKind::Q4_0),
        3 => Some(QuantKind::Q4_1),
        6 => Some(QuantKind::Q5_0),
        7 => Some(QuantKind::Q5_1),
        8 => Some(QuantKind::Q8_0),
        10 => Some(QuantKind::Q2_K),
        11 => Some(QuantKind::Q3_K),
        12 => Some(QuantKind::Q4_K),
        13 => Some(QuantKind::Q5_K),
        14 => Some(QuantKind::Q6_K),
        15 => Some(QuantKind::Q8_K),
        22 => Some(QuantKind::Iq4Xs),
        30 => Some(QuantKind::Bf16),
        _ => None,
    }
}

fn infer_gguf_quant(
    type_counts: &BTreeMap<u32, u64>,
    file_type: Option<u32>,
    path: &Path,
) -> QuantKind {
    // Check filename first if it carries an explicit K-quant variant like Q4_K_M / Q4_K_S.
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let from_name = QuantKind::from_tag(fname);
    if !matches!(from_name, QuantKind::Other(_)) {
        return from_name;
    }
    // Otherwise examine dominant quantized tensor type (ignoring small F32 norms).
    let mut best_quant: Option<(u64, QuantKind)> = None;
    for (&ty, &elems) in type_counts {
        if ty == 0 && type_counts.len() > 1 {
            continue;
        }
        if let Some(q) = ggml_type_to_quant(ty) {
            if best_quant.as_ref().is_none_or(|(b, _)| elems > *b) {
                best_quant = Some((elems, q));
            }
        }
    }
    if let Some((_, q)) = best_quant {
        return q;
    }
    // Fallback to GGUF general.file_type mapping.
    match file_type {
        Some(0) => QuantKind::F32,
        Some(1) => QuantKind::F16,
        Some(2) => QuantKind::Q4_0,
        Some(3) => QuantKind::Q4_1,
        Some(7) => QuantKind::Q8_0,
        Some(14) => QuantKind::Q4_K_S,
        Some(15) => QuantKind::Q4_K_M,
        Some(18) => QuantKind::Q6_K,
        _ => QuantKind::Other("GGUF".into()),
    }
}

/// Bounded Safetensors header parser (8-byte LE header length + JSON metadata).
pub fn parse_safetensors_header(path: &Path) -> Result<SomaModel, ModelParseError> {
    validate_safe_path(path)?;
    let file = File::open(path).map_err(|e| ModelParseError::Io(e.to_string()))?;
    let file_bytes = file.metadata().map_err(|e| ModelParseError::Io(e.to_string()))?.len();
    if file_bytes < 10 {
        return Err(ModelParseError::MalformedMetadata("safetensors file too short".into()));
    }
    let mut r = BufReader::new(file);
    let header_len = read_u64(&mut r)?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(ModelParseError::HeaderTooLarge(header_len));
    }
    if 8u64.saturating_add(header_len) > file_bytes {
        return Err(ModelParseError::MalformedMetadata(
            "safetensors header length exceeds file size".into(),
        ));
    }
    let mut buf = vec![0u8; header_len as usize];
    r.read_exact(&mut buf).map_err(|e| ModelParseError::Io(e.to_string()))?;
    let text = std::str::from_utf8(&buf)
        .map_err(|_| ModelParseError::MalformedMetadata("safetensors header is not UTF-8".into()))?;
    let root = json::parse(text)
        .map_err(|e| ModelParseError::MalformedMetadata(format!("safetensors JSON: {e:?}")))?;
    let Value::Object(entries) = &root else {
        return Err(ModelParseError::MalformedMetadata("safetensors root not object".into()));
    };

    let mut max_layer = 0u32;
    let mut tensor_count = 0u64;
    let mut dtype_counts = BTreeMap::<String, u64>::new();
    let mut arch = String::from("transformer");
    let mut context_length = DEFAULT_EST_CONTEXT;
    let mut quant_hint = String::new();

    for (k, v) in entries {
        if k == "__metadata__" {
            let a = v.str_of("architecture");
            if !a.is_empty() { arch = a.into(); }
            let q = v.str_of("quantization");
            if !q.is_empty() { quant_hint = q.into(); }
            if let Some(c) = v.get("context_length").and_then(Value::as_u64) {
                context_length = c.min(u32::MAX as u64) as u32;
            }
            continue;
        }
        tensor_count += 1;
        let dtype = v.str_of("dtype");
        if !dtype.is_empty() {
            *dtype_counts.entry(dtype.to_string()).or_default() += 1;
        }
        if let Some(layer_idx) = extract_layer_index(k) {
            max_layer = max_layer.max(layer_idx + 1);
        }
    }

    // Optional sibling config.json enrichment (never leaving parent directory).
    if let Some(parent) = path.parent() {
        let cfg_path = parent.join("config.json");
        if validate_safe_path(&cfg_path).is_ok() {
            if let Ok(cfg_text) = fs::read_to_string(&cfg_path) {
                if let Ok(cfg) = json::parse(&cfg_text) {
                    if let Some(a) = cfg.get("model_type").and_then(Value::as_str) {
                        if !a.is_empty() { arch = a.into(); }
                    }
                    if let Some(l) = cfg.get("num_hidden_layers").and_then(Value::as_u64) {
                        max_layer = l.min(u32::MAX as u64) as u32;
                    }
                    if let Some(c) = cfg.get("max_position_embeddings").and_then(Value::as_u64) {
                        context_length = c.min(u32::MAX as u64) as u32;
                    }
                }
            }
        }
    }

    let dominant_dtype = dtype_counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(d, _)| d)
        .unwrap_or_default();
    let quant = if !quant_hint.is_empty() {
        QuantKind::from_tag(&quant_hint)
    } else if dominant_dtype.eq_ignore_ascii_case("U4") || dominant_dtype.eq_ignore_ascii_case("U32") {
        QuantKind::Affine4
    } else if !dominant_dtype.is_empty() {
        QuantKind::from_tag(&dominant_dtype)
    } else {
        QuantKind::from_tag(&stem_name(path))
    };

    let kv_cache_est_bytes = estimate_kv_cache_bytes(max_layer, 8, 128, context_length.min(8192));
    let vram_est_bytes = file_bytes
        .saturating_sub(8 + header_len)
        .saturating_add(kv_cache_est_bytes)
        .saturating_add(RUNTIME_VRAM_OVERHEAD_BYTES);

    Ok(SomaModel {
        id: path.to_string_lossy().into_owned(),
        display_name: stem_name(path),
        path: path.to_path_buf(),
        format: ModelFormat::Safetensors,
        architecture: arch,
        context_length,
        layer_count: max_layer,
        quant,
        file_bytes,
        vram_est_bytes,
        kv_cache_est_bytes,
        tensor_count,
    })
}

/// Parses a Zebra weight manifest (`.zebra.json` / `.zebra.toml` / `zebra-manifest.json`).
pub fn parse_zebra_manifest(path: &Path) -> Result<SomaModel, ModelParseError> {
    validate_safe_path(path)?;
    let file_len = fs::metadata(path).map_err(|e| ModelParseError::Io(e.to_string()))?.len();
    if file_len > MAX_HEADER_BYTES {
        return Err(ModelParseError::HeaderTooLarge(file_len));
    }
    let text = fs::read_to_string(path).map_err(|e| ModelParseError::Io(e.to_string()))?;
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        let v = json::parse(trimmed)
            .map_err(|e| ModelParseError::MalformedMetadata(format!("manifest JSON: {e:?}")))?;
        let name = v.str_of("name");
        let arch = v.str_of("architecture");
        let quant = v.str_of("quant");
        let weight_rel = v.str_of("weights");
        let resolved_path = resolve_manifest_weights(path, weight_rel)?;
        let weight_bytes = fs::metadata(&resolved_path).map(|m| m.len()).unwrap_or(
            v.get("bytes")
                .and_then(Value::as_u64)
                .unwrap_or(file_len),
        );
        let ctx = v.get("context_length").and_then(Value::as_u64).unwrap_or(DEFAULT_EST_CONTEXT as u64) as u32;
        let layers = v.get("layers").and_then(Value::as_u64).unwrap_or(0) as u32;
        let kv_cache_est_bytes = estimate_kv_cache_bytes(layers, 8, 128, ctx.min(8192));
        let vram_est_bytes = v
            .get("vram_bytes")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| weight_bytes.saturating_add(kv_cache_est_bytes).saturating_add(RUNTIME_VRAM_OVERHEAD_BYTES));
        return Ok(SomaModel {
            id: resolved_path.to_string_lossy().into_owned(),
            display_name: if name.is_empty() { stem_name(path) } else { name.into() },
            path: resolved_path,
            format: ModelFormat::ZebraManifest,
            architecture: if arch.is_empty() { "llama".into() } else { arch.into() },
            context_length: ctx,
            layer_count: layers,
            quant: QuantKind::from_tag(quant),
            file_bytes: weight_bytes,
            vram_est_bytes,
            kv_cache_est_bytes,
            tensor_count: v.get("tensors").and_then(Value::as_u64).unwrap_or(0),
        });
    }

    // Minimal TOML key-value manifest (`key = value` lines).
    let mut name = String::new();
    let mut arch = String::from("llama");
    let mut quant = String::new();
    let mut weights = String::new();
    let mut ctx = DEFAULT_EST_CONTEXT;
    let mut layers = 0u32;
    let mut bytes = 0u64;
    for raw_line in trimmed.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with('[') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let k = k.trim();
        let v = v.trim().trim_matches('"').trim_matches('\'');
        match k {
            "name" => name = v.into(),
            "architecture" | "arch" => arch = v.into(),
            "quant" | "quantization" => quant = v.into(),
            "weights" | "path" => weights = v.into(),
            "context_length" | "ctx" => { ctx = v.parse().unwrap_or(ctx); }
            "layers" | "block_count" => { layers = v.parse().unwrap_or(layers); }
            "bytes" | "size_bytes" => { bytes = v.parse().unwrap_or(bytes); }
            _ => {}
        }
    }
    let resolved_path = resolve_manifest_weights(path, &weights)?;
    let weight_bytes = fs::metadata(&resolved_path).map(|m| m.len()).unwrap_or(bytes.max(file_len));
    let kv_cache_est_bytes = estimate_kv_cache_bytes(layers, 8, 128, ctx.min(8192));
    Ok(SomaModel {
        id: resolved_path.to_string_lossy().into_owned(),
        display_name: if name.is_empty() { stem_name(path) } else { name },
        path: resolved_path,
        format: ModelFormat::ZebraManifest,
        architecture: arch,
        context_length: ctx,
        layer_count: layers,
        quant: QuantKind::from_tag(&quant),
        file_bytes: weight_bytes,
        vram_est_bytes: weight_bytes
            .saturating_add(kv_cache_est_bytes)
            .saturating_add(RUNTIME_VRAM_OVERHEAD_BYTES),
        kv_cache_est_bytes,
        tensor_count: 0,
    })
}

fn resolve_manifest_weights(manifest_path: &Path, rel: &str) -> Result<PathBuf, ModelParseError> {
    if rel.trim().is_empty() {
        return Ok(manifest_path.to_path_buf());
    }
    let p = Path::new(rel.trim());
    validate_safe_path(p)?;
    if p.is_absolute() {
        return Err(ModelParseError::InvalidPath(format!(
            "manifest weights path must be relative: {rel}"
        )));
    }
    let base = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(base.join(p))
}

fn extract_layer_index(tensor_name: &str) -> Option<u32> {
    for prefix in ["model.layers.", "layers.", "blk."] {
        if let Some(rest) = tensor_name.strip_prefix(prefix) {
            if let Some((num, _)) = rest.split_once('.') {
                return num.parse::<u32>().ok();
            }
        }
    }
    None
}

fn estimate_kv_cache_bytes(layers: u32, kv_heads: u32, head_dim: u32, ctx: u32) -> u64 {
    // 2 (K + V) * f16 (2 bytes) * layers * kv_heads * head_dim * ctx
    2u64.saturating_mul(2)
        .saturating_mul(u64::from(layers))
        .saturating_mul(u64::from(kv_heads.max(1)))
        .saturating_mul(u64::from(head_dim.max(64)))
        .saturating_mul(u64::from(ctx))
}

fn stem_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vegavis-soma-models-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_v3(arch: &str, name: &str, ctx: u32, layers: u32, ggml_ty: u32, payload_pad: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count
        // 1: general.architecture (type 8 = str)
        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, arch);
        // 2: general.name (type 8 = str)
        push_gguf_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, name);
        // 3: <arch>.context_length (type 4 = u32)
        push_gguf_str(&mut buf, &format!("{arch}.context_length"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&ctx.to_le_bytes());
        // 4: <arch>.block_count (type 4 = u32)
        push_gguf_str(&mut buf, &format!("{arch}.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&layers.to_le_bytes());
        // 1 tensor descriptor
        push_gguf_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&ggml_ty.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        buf.resize(buf.len() + payload_pad, 0xAB);
        buf
    }

    #[test]
    fn parses_gguf_v3_q4_k_and_q6_k_and_estimates_vram() {
        let dir = make_temp_dir("gguf");
        let q4_path = dir.join("qwen3-1.7b.gguf");
        let q6_path = dir.join("llama32-3b-Q6_K.gguf");
        fs::write(&q4_path, build_gguf_v3("qwen3", "Qwen3-1.7B", 32_768, 28, 12, 4096)).unwrap();
        fs::write(&q6_path, build_gguf_v3("llama", "Llama-3.2-3B", 8192, 28, 14, 8192)).unwrap();

        let q4 = parse_gguf_header(&q4_path).unwrap();
        assert_eq!(q4.format, ModelFormat::Gguf);
        assert_eq!(q4.architecture, "qwen3");
        assert_eq!(q4.display_name, "Qwen3-1.7B");
        assert_eq!(q4.context_length, 32_768);
        assert_eq!(q4.layer_count, 28);
        assert_eq!(q4.quant, QuantKind::Q4_K);
        assert_eq!(q4.tensor_count, 1);
        assert!(q4.vram_est_bytes > q4.kv_cache_est_bytes);
        assert_eq!(q4.fit_for(DEFAULT_RTX_VRAM_BYTES), VramFit::FitsVram);

        let q6 = parse_gguf_header(&q6_path).unwrap();
        assert_eq!(q6.quant, QuantKind::Q6_K);
        assert_eq!(q6.architecture, "llama");

        let found = discover_soma_models(std::slice::from_ref(&dir));
        assert_eq!(found.len(), 2);
        let picked = pick_best_model(&found, DEFAULT_RTX_VRAM_BYTES, Some("Q6_K")).unwrap();
        assert_eq!(found[picked].quant, QuantKind::Q6_K);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_safetensors_and_zebra_manifest_and_rejects_traversal() {
        let dir = make_temp_dir("st-manifest");
        // Safetensors + sibling config.json
        let st_path = dir.join("model.safetensors");
        let st_header = br#"{"__metadata__":{"quantization":"Q4_K_M"},"model.layers.0.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"model.layers.27.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[32,64]}}"#;
        let mut f = File::create(&st_path).unwrap();
        f.write_all(&(st_header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(st_header).unwrap();
        f.write_all(&[0u8; 64]).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen3","num_hidden_layers":28,"max_position_embeddings":16384}"#).unwrap();

        let st = parse_safetensors_header(&st_path).unwrap();
        assert_eq!(st.format, ModelFormat::Safetensors);
        assert_eq!(st.architecture, "qwen3");
        assert_eq!(st.layer_count, 28);
        assert_eq!(st.context_length, 16384);
        assert_eq!(st.quant, QuantKind::Q4_K_M);

        // Zebra manifest
        let man_path = dir.join("qwen3.zebra.json");
        fs::write(&man_path, r#"{"name":"Qwen3-Zebra","architecture":"qwen3","quant":"Q4_0","weights":"model.safetensors","context_length":8192,"layers":28}"#).unwrap();
        let man = parse_zebra_manifest(&man_path).unwrap();
        assert_eq!(man.format, ModelFormat::ZebraManifest);
        assert_eq!(man.quant, QuantKind::Q4_0);
        assert_eq!(man.display_name, "Qwen3-Zebra");

        // Fail-closed traversal rejection
        assert!(matches!(
            validate_safe_path(Path::new("../secret.gguf")),
            Err(ModelParseError::InvalidPath(_))
        ));
        let bad_man = dir.join("bad.zebra.json");
        fs::write(&bad_man, r#"{"weights":"../../etc/passwd","quant":"Q4_K"}"#).unwrap();
        assert!(matches!(
            parse_zebra_manifest(&bad_man),
            Err(ModelParseError::InvalidPath(_))
        ));

        // Oversized safetensors header fails closed
        let bad_st = dir.join("huge.safetensors");
        let mut bf = File::create(&bad_st).unwrap();
        bf.write_all(&(MAX_HEADER_BYTES + 1).to_le_bytes()).unwrap();
        bf.write_all(&[0u8; 16]).unwrap();
        assert!(matches!(
            parse_safetensors_header(&bad_st),
            Err(ModelParseError::HeaderTooLarge(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fail_closed_on_malformed_and_traversal_inputs_and_q4_0() {
        let dir = make_temp_dir("gguf-fail-closed");

        // Q4_0 discovery + VRAM fit check
        let q4_0_path = dir.join("tiny-q4_0.gguf");
        fs::write(&q4_0_path, build_gguf_v3("qwen3", "Tiny-Q4_0", 4096, 12, 2, 2048)).unwrap();
        let q4_0 = parse_gguf_header(&q4_0_path).unwrap();
        assert_eq!(q4_0.quant, QuantKind::Q4_0);
        assert_eq!(q4_0.fit_for(DEFAULT_RTX_VRAM_BYTES), VramFit::FitsVram);
        assert_eq!(q4_0.fit_for(0), VramFit::ExceedsVram);

        // NUL byte & parent traversal rejected before opening
        assert!(matches!(
            validate_safe_path(Path::new("models/evil\0.gguf")),
            Err(ModelParseError::InvalidPath(_))
        ));
        assert!(matches!(
            parse_gguf_header(Path::new("/models/../../etc/shadow.gguf")),
            Err(ModelParseError::InvalidPath(_))
        ));

        // Truncated file (< 24 bytes) fails closed
        let trunc = dir.join("trunc.gguf");
        fs::write(&trunc, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(matches!(
            parse_gguf_header(&trunc),
            Err(ModelParseError::MalformedMetadata(_))
        ));

        // Bad magic fails closed
        let bad_magic = dir.join("bad_magic.gguf");
        fs::write(&bad_magic, [b'X'; 32]).unwrap();
        assert!(matches!(
            parse_gguf_header(&bad_magic),
            Err(ModelParseError::InvalidMagic(_))
        ));

        // Unsupported version (v1 and v99) fails closed
        let bad_ver = dir.join("bad_ver.gguf");
        let mut ver_buf = Vec::new();
        ver_buf.extend_from_slice(b"GGUF");
        ver_buf.extend_from_slice(&99u32.to_le_bytes());
        ver_buf.extend_from_slice(&0u64.to_le_bytes());
        ver_buf.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&bad_ver, &ver_buf).unwrap();
        assert!(matches!(
            parse_gguf_header(&bad_ver),
            Err(ModelParseError::UnsupportedVersion(99))
        ));

        // Oversized KV count fails closed without allocating
        let huge_kv = dir.join("huge_kv.gguf");
        let mut kv_buf = Vec::new();
        kv_buf.extend_from_slice(b"GGUF");
        kv_buf.extend_from_slice(&3u32.to_le_bytes());
        kv_buf.extend_from_slice(&0u64.to_le_bytes());
        kv_buf.extend_from_slice(&(MAX_KV_COUNT + 1).to_le_bytes());
        fs::write(&huge_kv, &kv_buf).unwrap();
        assert!(matches!(
            parse_gguf_header(&huge_kv),
            Err(ModelParseError::HeaderTooLarge(_))
        ));

        // Oversized tensor count fails closed
        let huge_t = dir.join("huge_tensors.gguf");
        let mut t_buf = Vec::new();
        t_buf.extend_from_slice(b"GGUF");
        t_buf.extend_from_slice(&3u32.to_le_bytes());
        t_buf.extend_from_slice(&(MAX_TENSOR_COUNT + 1).to_le_bytes());
        t_buf.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&huge_t, &t_buf).unwrap();
        assert!(matches!(
            parse_gguf_header(&huge_t),
            Err(ModelParseError::HeaderTooLarge(_))
        ));

        // Directory discovery skips all malformed files and returns only valid Q4_0
        let discovered = discover_soma_models(std::slice::from_ref(&dir));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].display_name, "Tiny-Q4_0");

        let _ = fs::remove_dir_all(&dir);
    }
}
