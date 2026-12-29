// SPDX-License-Identifier: Apache-2.0 OR MIT
//! ABI parity checker (`check-abi-parity`) verifying `JepaDomain`, `VERIFY_*` bitmasks,
//! struct sizes (`16`, `64`, `64`), `AdvisoryPolicySlot`/`AdvisorySlot` 64B alignment and
//! field offsets, plus `BurstClass` (0..=4) and `DvfsPhase` (0..=3) across Rust ABI, C11 header,
//! and `sex-kernel-rules`.

#![forbid(unsafe_code)]

use crate::json;
use std::collections::BTreeMap;
use std::path::Path;

const EXPECTED_DOMAINS: &[(&str, u32)] = &[
    ("UNKNOWN", 0),
    ("OS_KERNEL", 1),
    ("CODE_AST", 2),
    ("AUDIO_PMS", 3),
    ("VOICE_URSULA", 4),
    ("FACE_GENNY", 5),
    ("RAY_HOUSE", 6),
    ("THERMAL_DVFS", 7),
];

const EXPECTED_VERIFY: &[(&str, u32)] = &[
    ("VERIFY_NONE", 0),
    ("VERIFY_COMPILER_OR_KANI", 1 << 0),
    ("VERIFY_AUDIO_ECHOGRAM", 1 << 1),
    ("VERIFY_AUDIO_PHASE_PLV", 1 << 2),
    ("VERIFY_RAY_ENERGY_CONSERVED", 1 << 3),
    ("VERIFY_SCHED_DEADLINE", 1 << 4),
    ("VERIFY_PKU_BOUNDS", 1 << 5),
];

const EXPECTED_SIZES: &[(&str, u32)] = &[
    ("TelepathyPacket", 16),
    ("SurpriseEvent", 64),
    ("AdvisoryPolicySlot", 64),
];

const EXPECTED_BURST_CLASS: &[(&str, u32)] = &[
    ("UNKNOWN", 0),
    ("INTERACTIVE", 1),
    ("STEADY_STREAM", 2),
    ("BATCH_COMPUTE", 3),
    ("REAL_TIME_MEDIA", 4),
];

const EXPECTED_DVFS_PHASE: &[(&str, u32)] = &[
    ("IDLE", 0),
    ("DECODE", 1),
    ("PREFILL", 2),
    ("BURST", 3),
];

const EXPECTED_SURPRISE_OFFSETS: &[(&str, u32)] = &[
    ("epoch", 0),
    ("domain", 8),
    ("tile_or_id", 10),
    ("surprise_q16", 12),
    ("energy_budget", 16),
    ("confidence_q16", 20),
    ("verifier_flags", 22),
    ("hyp_fp16", 24),
    ("pad", 26),
    ("reserved", 28),
    ("latent_hash", 32),
    ("telepathy", 40),
    ("tail_reserved", 56),
];

const EXPECTED_ADVISORY_OFFSETS: &[(&str, u32)] = &[
    ("epoch", 0),
    ("prefetch_lba", 8),
    ("core_hint", 16),
    ("max_staleness", 18),
    ("prefetch_pages", 20),
    ("ray_spp_budget", 22),
    ("burst_class", 24),
    ("dvfs_phase", 25),
    ("confidence_q16", 26),
    ("flags", 28),
    ("checksum", 32),
    ("reserved", 36),
];

const EXPECTED_ADVISORY_ALIGN: &[(&str, u32)] = &[("AdvisoryPolicySlot", 64)];

const MAX_EXPR_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SomaAbiReexport {
    #[default]
    None,
    /// Single-item or named-group re-export such as `pub use sex_soma_abi::Foo;`.
    Partial,
    /// Crate-root glob re-export `pub use sex_soma_abi::*;` (or `::sex_soma_abi::*;`).
    Glob,
}

#[derive(Clone, Debug)]
pub struct ParsedAbi {
    pub label: String,
    pub domains: BTreeMap<String, u32>,
    pub verify_flags: BTreeMap<String, u32>,
    pub struct_sizes: BTreeMap<String, u32>,
    pub struct_aligns: BTreeMap<String, u32>,
    pub burst_classes: BTreeMap<String, u32>,
    pub dvfs_phases: BTreeMap<String, u32>,
    pub surprise_offsets: BTreeMap<String, u32>,
    pub surprise_layout_offsets: BTreeMap<String, u32>,
    pub advisory_offsets: BTreeMap<String, u32>,
    pub advisory_layout_offsets: BTreeMap<String, u32>,
    pub has_full_abi_items: bool,
    pub has_surprise_struct: bool,
    pub has_advisory_struct: bool,
    pub uses_kernel_advisory_alias: bool,
    pub has_domain_enum: bool,
    pub has_burst_enum: bool,
    pub has_dvfs_enum: bool,
    pub has_telepathy_struct: bool,
    pub reexport_kind: SomaAbiReexport,
}

#[derive(Clone, Debug)]
pub struct ParityReport {
    pub passed: bool,
    pub checked_sources: Vec<String>,
    pub skipped_sources: Vec<String>,
    pub mismatches: Vec<String>,
}

pub fn check_abi_parity(
    rust_abi_path: &Path,
    c_header_path: &Path,
    kernel_advisory_path: Option<&Path>,
) -> Result<ParityReport, String> {
    check_abi_parity_with_options(rust_abi_path, c_header_path, kernel_advisory_path, &[], false)
}

pub fn check_abi_parity_with_mirrors(
    rust_abi_path: &Path,
    c_header_path: &Path,
    kernel_advisory_path: Option<&Path>,
    extra_mirrors: &[&Path],
) -> Result<ParityReport, String> {
    check_abi_parity_with_options(
        rust_abi_path,
        c_header_path,
        kernel_advisory_path,
        extra_mirrors,
        false,
    )
}

pub fn check_abi_parity_with_options(
    rust_abi_path: &Path,
    c_header_path: &Path,
    kernel_advisory_path: Option<&Path>,
    extra_mirrors: &[&Path],
    skip_missing_mirrors: bool,
) -> Result<ParityReport, String> {
    let rust_src = load_rust_abi_with_sibling_policy(rust_abi_path)?;
    let c_src = crate::read_file_bounded(c_header_path, crate::MAX_INPUT_BYTES)
        .map_err(|e| format!("failed to read C header: {e}"))?;

    let rust_parsed = parse_rust_abi("rust-abi", &rust_src);
    let c_parsed = parse_c_header("c-header", &c_src);

    let mut mismatches = Vec::new();
    let mut checked_sources = vec![rust_parsed.label.clone(), c_parsed.label.clone()];
    let mut skipped_sources = Vec::new();

    // Rust ABI and C11 header are ALWAYS strictly checked for full ABI parity,
    // including TelepathyPacket/SurpriseEvent sizes, alignment, and field offsets.
    for src in [&rust_parsed, &c_parsed] {
        compare_map(&src.label, "JepaDomain", EXPECTED_DOMAINS, &src.domains, &mut mismatches);
        compare_map(&src.label, "VERIFY_*", EXPECTED_VERIFY, &src.verify_flags, &mut mismatches);
        compare_map(&src.label, "struct size", EXPECTED_SIZES, &src.struct_sizes, &mut mismatches);
        check_expected_key(
            &src.label,
            "struct align",
            "SurpriseEvent",
            64,
            &src.struct_aligns,
            &mut mismatches,
        );
        compare_map(
            &src.label,
            "SurpriseEvent layout offset",
            EXPECTED_SURPRISE_OFFSETS,
            &src.surprise_layout_offsets,
            &mut mismatches,
        );
        if !src.surprise_offsets.is_empty() {
            compare_map(
                &src.label,
                "SurpriseEvent offset_of!",
                EXPECTED_SURPRISE_OFFSETS,
                &src.surprise_offsets,
                &mut mismatches,
            );
        }
    }

    // Validate AdvisoryPolicySlot alignment & field offsets on Rust ABI and C11 header
    // whenever the struct definition is present (always true for sex-soma-abi + sex_soma_abi.h).
    if rust_parsed.has_advisory_struct
        || rust_parsed.struct_aligns.contains_key("AdvisoryPolicySlot")
        || !rust_parsed.advisory_layout_offsets.is_empty()
    {
        check_expected_key(
            &rust_parsed.label,
            "struct align",
            "AdvisoryPolicySlot",
            64,
            &rust_parsed.struct_aligns,
            &mut mismatches,
        );
        compare_map(
            &rust_parsed.label,
            "AdvisoryPolicySlot layout offset",
            EXPECTED_ADVISORY_OFFSETS,
            &rust_parsed.advisory_layout_offsets,
            &mut mismatches,
        );
    }
    if rust_parsed.has_advisory_struct
        || !rust_parsed.burst_classes.is_empty()
        || !rust_parsed.dvfs_phases.is_empty()
    {
        compare_map(
            &rust_parsed.label,
            "BurstClass",
            EXPECTED_BURST_CLASS,
            &rust_parsed.burst_classes,
            &mut mismatches,
        );
        compare_map(
            &rust_parsed.label,
            "DvfsPhase",
            EXPECTED_DVFS_PHASE,
            &rust_parsed.dvfs_phases,
            &mut mismatches,
        );
    }

    if c_parsed.has_advisory_struct
        || c_parsed.struct_aligns.contains_key("AdvisoryPolicySlot")
        || !c_parsed.advisory_layout_offsets.is_empty()
    {
        check_expected_key(
            &c_parsed.label,
            "struct align",
            "AdvisoryPolicySlot",
            64,
            &c_parsed.struct_aligns,
            &mut mismatches,
        );
        compare_map(
            &c_parsed.label,
            "AdvisoryPolicySlot layout offset",
            EXPECTED_ADVISORY_OFFSETS,
            &c_parsed.advisory_layout_offsets,
            &mut mismatches,
        );
        if !c_parsed.advisory_offsets.is_empty() {
            compare_map(
                &c_parsed.label,
                "AdvisoryPolicySlot offsetof",
                EXPECTED_ADVISORY_OFFSETS,
                &c_parsed.advisory_offsets,
                &mut mismatches,
            );
        }
    }

    if let Some(kpath) = kernel_advisory_path {
        let ksrc_opt = if skip_missing_mirrors && !kpath.exists() {
            skipped_sources.push(format!("kernel-advisory ({})", kpath.display()));
            None
        } else {
            Some(crate::read_file_bounded(kpath, crate::MAX_INPUT_BYTES).map_err(|e| {
                format!(
                    "missing or unreadable kernel-advisory: {e} (pass --skip-kernel-advisory or --skip-missing-mirrors if not yet created)"
                )
            })?)
        };
        if let Some(ksrc) = ksrc_opt {
        let k_parsed = parse_rust_abi("kernel-advisory", &ksrc);
        checked_sources.push(k_parsed.label.clone());

        if k_parsed.uses_kernel_advisory_alias && !k_parsed.has_full_abi_items {
            // Layout-mirror mode (`crates/sex-kernel-rules/src/advisory.rs`):
            // validate AdvisorySlot 64B size/alignment/offsets (both `offset_of!` asserts and
            // computed struct layout) + BurstClass (0..=4) + DvfsPhase (0..=3).
            // JepaDomain / VERIFY_* / TelepathyPacket / SurpriseEvent remain strictly enforced
            // between rust-abi and c-header above.
            compare_map(
                &k_parsed.label,
                "struct size",
                &[("AdvisoryPolicySlot", 64)],
                &k_parsed.struct_sizes,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "struct align",
                EXPECTED_ADVISORY_ALIGN,
                &k_parsed.struct_aligns,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "AdvisorySlot offset_of!",
                EXPECTED_ADVISORY_OFFSETS,
                &k_parsed.advisory_offsets,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "AdvisorySlot layout offset",
                EXPECTED_ADVISORY_OFFSETS,
                &k_parsed.advisory_layout_offsets,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "BurstClass",
                EXPECTED_BURST_CLASS,
                &k_parsed.burst_classes,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "DvfsPhase",
                EXPECTED_DVFS_PHASE,
                &k_parsed.dvfs_phases,
                &mut mismatches,
            );
        } else {
            // Full-mirror mode (or empty/malformed advisory file — never silently skipped).
            compare_map(
                &k_parsed.label,
                "JepaDomain",
                EXPECTED_DOMAINS,
                &k_parsed.domains,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "VERIFY_*",
                EXPECTED_VERIFY,
                &k_parsed.verify_flags,
                &mut mismatches,
            );
            compare_map(
                &k_parsed.label,
                "struct size",
                EXPECTED_SIZES,
                &k_parsed.struct_sizes,
                &mut mismatches,
            );
            if k_parsed.uses_kernel_advisory_alias
                || k_parsed.has_advisory_struct
                || !k_parsed.struct_aligns.is_empty()
                || !k_parsed.advisory_offsets.is_empty()
                || !k_parsed.advisory_layout_offsets.is_empty()
                || !k_parsed.burst_classes.is_empty()
                || !k_parsed.dvfs_phases.is_empty()
            {
                if k_parsed.uses_kernel_advisory_alias || !k_parsed.struct_aligns.is_empty() {
                    compare_map(
                        &k_parsed.label,
                        "struct align",
                        EXPECTED_ADVISORY_ALIGN,
                        &k_parsed.struct_aligns,
                        &mut mismatches,
                    );
                }
                if k_parsed.uses_kernel_advisory_alias || !k_parsed.advisory_offsets.is_empty() {
                    compare_map(
                        &k_parsed.label,
                        "AdvisorySlot offset_of!",
                        EXPECTED_ADVISORY_OFFSETS,
                        &k_parsed.advisory_offsets,
                        &mut mismatches,
                    );
                }
                if k_parsed.has_advisory_struct || !k_parsed.advisory_layout_offsets.is_empty() {
                    compare_map(
                        &k_parsed.label,
                        "AdvisorySlot layout offset",
                        EXPECTED_ADVISORY_OFFSETS,
                        &k_parsed.advisory_layout_offsets,
                        &mut mismatches,
                    );
                }
                if k_parsed.uses_kernel_advisory_alias || !k_parsed.burst_classes.is_empty() {
                    compare_map(
                        &k_parsed.label,
                        "BurstClass",
                        EXPECTED_BURST_CLASS,
                        &k_parsed.burst_classes,
                        &mut mismatches,
                    );
                }
                if k_parsed.uses_kernel_advisory_alias || !k_parsed.dvfs_phases.is_empty() {
                    compare_map(
                        &k_parsed.label,
                        "DvfsPhase",
                        EXPECTED_DVFS_PHASE,
                        &k_parsed.dvfs_phases,
                        &mut mismatches,
                    );
                }
            }
        }
        }
    }

    // Extra mirror files (`soma_router.rs`, `soma_dvfs.rs`, `jepa.rs`, ...):
    // full `enum` blocks must match completely; single-constant mirrors are checked
    // as strict subsets; empty/unrecognized files fail closed.
    for &mpath in extra_mirrors {
        if skip_missing_mirrors && !mpath.exists() {
            skipped_sources.push(format!(
                "extra-mirror:{} ({})",
                mpath
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown"),
                mpath.display()
            ));
            continue;
        }
        let msrc = crate::read_file_bounded(mpath, crate::MAX_INPUT_BYTES)
            .map_err(|e| format!("missing or unreadable extra-mirror: {e}"))?;
        let base_label = format!(
            "extra-mirror:{}",
            mpath
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
        );
        let label = unique_source_label(&checked_sources, base_label);
        let m_parsed = parse_rust_abi(&label, &msrc);
        checked_sources.push(label.clone());

        let mut matched_any = false;
        let mismatch_start = mismatches.len();
        if m_parsed.has_domain_enum {
            matched_any = true;
            compare_map(
                &label,
                "JepaDomain",
                EXPECTED_DOMAINS,
                &m_parsed.domains,
                &mut mismatches,
            );
        } else if !m_parsed.domains.is_empty() {
            matched_any = true;
            compare_subset(
                &label,
                "JepaDomain",
                EXPECTED_DOMAINS,
                &m_parsed.domains,
                &mut mismatches,
            );
        }

        if !m_parsed.verify_flags.is_empty() {
            matched_any = true;
            if m_parsed.verify_flags.contains_key("VERIFY_NONE")
                || m_parsed.verify_flags.len() >= 2
            {
                compare_map(
                    &label,
                    "VERIFY_*",
                    EXPECTED_VERIFY,
                    &m_parsed.verify_flags,
                    &mut mismatches,
                );
            } else {
                compare_subset(
                    &label,
                    "VERIFY_*",
                    EXPECTED_VERIFY,
                    &m_parsed.verify_flags,
                    &mut mismatches,
                );
            }
        }

        if m_parsed.has_burst_enum || !m_parsed.burst_classes.is_empty() {
            matched_any = true;
            compare_map(
                &label,
                "BurstClass",
                EXPECTED_BURST_CLASS,
                &m_parsed.burst_classes,
                &mut mismatches,
            );
        }

        if m_parsed.has_dvfs_enum || !m_parsed.dvfs_phases.is_empty() {
            matched_any = true;
            compare_map(
                &label,
                "DvfsPhase",
                EXPECTED_DVFS_PHASE,
                &m_parsed.dvfs_phases,
                &mut mismatches,
            );
        }

        if m_parsed.has_telepathy_struct || m_parsed.struct_sizes.contains_key("TelepathyPacket") {
            matched_any = true;
            check_expected_key(
                &label,
                "struct size",
                "TelepathyPacket",
                16,
                &m_parsed.struct_sizes,
                &mut mismatches,
            );
        }

        if m_parsed.has_surprise_struct
            || m_parsed.struct_sizes.contains_key("SurpriseEvent")
            || m_parsed.struct_aligns.contains_key("SurpriseEvent")
            || !m_parsed.surprise_offsets.is_empty()
            || !m_parsed.surprise_layout_offsets.is_empty()
        {
            matched_any = true;
            check_expected_key(
                &label,
                "struct size",
                "SurpriseEvent",
                64,
                &m_parsed.struct_sizes,
                &mut mismatches,
            );
            check_expected_key(
                &label,
                "struct align",
                "SurpriseEvent",
                64,
                &m_parsed.struct_aligns,
                &mut mismatches,
            );
            if m_parsed.has_surprise_struct || !m_parsed.surprise_layout_offsets.is_empty() {
                compare_map(
                    &label,
                    "SurpriseEvent layout offset",
                    EXPECTED_SURPRISE_OFFSETS,
                    &m_parsed.surprise_layout_offsets,
                    &mut mismatches,
                );
            }
            if !m_parsed.surprise_offsets.is_empty() {
                compare_map(
                    &label,
                    "SurpriseEvent offset_of!",
                    EXPECTED_SURPRISE_OFFSETS,
                    &m_parsed.surprise_offsets,
                    &mut mismatches,
                );
            }
        }

        if m_parsed.has_advisory_struct
            || m_parsed.struct_sizes.contains_key("AdvisoryPolicySlot")
            || m_parsed.struct_aligns.contains_key("AdvisoryPolicySlot")
            || !m_parsed.advisory_offsets.is_empty()
            || !m_parsed.advisory_layout_offsets.is_empty()
        {
            matched_any = true;
            check_expected_key(
                &label,
                "struct size",
                "AdvisoryPolicySlot",
                64,
                &m_parsed.struct_sizes,
                &mut mismatches,
            );
            if m_parsed.has_advisory_struct
                || m_parsed.struct_aligns.contains_key("AdvisoryPolicySlot")
            {
                check_expected_key(
                    &label,
                    "struct align",
                    "AdvisoryPolicySlot",
                    64,
                    &m_parsed.struct_aligns,
                    &mut mismatches,
                );
            }
            if m_parsed.has_advisory_struct || !m_parsed.advisory_layout_offsets.is_empty() {
                compare_map(
                    &label,
                    "AdvisoryPolicySlot layout offset",
                    EXPECTED_ADVISORY_OFFSETS,
                    &m_parsed.advisory_layout_offsets,
                    &mut mismatches,
                );
            }
            if !m_parsed.advisory_offsets.is_empty() {
                compare_map(
                    &label,
                    "AdvisoryPolicySlot offset_of!",
                    EXPECTED_ADVISORY_OFFSETS,
                    &m_parsed.advisory_offsets,
                    &mut mismatches,
                );
            }
        }

        let has_duplicate_defs = m_parsed.has_domain_enum
            || m_parsed.has_burst_enum
            || m_parsed.has_dvfs_enum
            || m_parsed.has_surprise_struct
            || m_parsed.has_advisory_struct
            || m_parsed.has_telepathy_struct
            || !m_parsed.verify_flags.is_empty()
            || !m_parsed.struct_sizes.is_empty();
        if !matched_any {
            match m_parsed.reexport_kind {
                SomaAbiReexport::Glob => {
                    if let Some(last) = checked_sources.last_mut() {
                        *last = format!("{label} (re-exported from sex_soma_abi)");
                    }
                }
                SomaAbiReexport::Partial => {
                    mismatches.push(format!(
                        "[{label}] only partial sex_soma_abi re-export found and no recognized ABI constants (JepaDomain, VERIFY_*, BurstClass, DvfsPhase, TelepathyPacket, SurpriseEvent, AdvisoryPolicySlot)"
                    ));
                }
                SomaAbiReexport::None => {
                    mismatches.push(format!(
                        "[{label}] no recognized ABI constants (JepaDomain, VERIFY_*, BurstClass, DvfsPhase, TelepathyPacket, SurpriseEvent, AdvisoryPolicySlot) found"
                    ));
                }
            }
        } else if !has_duplicate_defs && mismatches.len() == mismatch_start {
            match m_parsed.reexport_kind {
                SomaAbiReexport::Glob => {
                    if let Some(last) = checked_sources.last_mut() {
                        *last = format!("{label} (re-exported from sex_soma_abi)");
                    }
                }
                SomaAbiReexport::Partial => {
                    if let Some(last) = checked_sources.last_mut() {
                        *last = format!("{label} (partial re-export from sex_soma_abi)");
                    }
                }
                SomaAbiReexport::None => {}
            }
        }
    }

    Ok(ParityReport {
        passed: mismatches.is_empty(),
        checked_sources,
        skipped_sources,
        mismatches,
    })
}

fn unique_source_label(existing: &[String], base: String) -> String {
    let matches_label = |candidate: &str| {
        existing
            .iter()
            .any(|s| s == candidate || s.starts_with(&format!("{candidate} (")))
    };
    if !matches_label(&base) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}#{n}");
        if !matches_label(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn load_rust_abi_with_sibling_policy(rust_abi_path: &Path) -> Result<String, String> {
    let mut text = crate::read_file_bounded(rust_abi_path, crate::MAX_INPUT_BYTES)
        .map_err(|e| format!("failed to read rust-abi: {e}"))?;
    if !text.contains("size_of::<AdvisoryPolicySlot>") {
        if let Some(parent) = rust_abi_path.parent() {
            let policy_path = parent.join("policy.rs");
            if policy_path.is_file() {
                let policy_text = crate::read_file_bounded(&policy_path, crate::MAX_INPUT_BYTES)
                    .map_err(|e| format!("failed to read sibling policy.rs: {e}"))?;
                text.push('\n');
                text.push_str(&policy_text);
            }
        }
    }
    Ok(text)
}

fn check_expected_key(
    label: &str,
    kind: &str,
    key: &str,
    want: u32,
    actual: &BTreeMap<String, u32>,
    mismatches: &mut Vec<String>,
) {
    match actual.get(key) {
        Some(&got) if got == want => {}
        Some(&got) => mismatches.push(format!(
            "[{label}] {kind} `{key}` value mismatch: expected {want}, found {got}"
        )),
        None => mismatches.push(format!("[{label}] missing {kind} `{key}` (expected {want})")),
    }
}

fn compare_map(
    label: &str,
    kind: &str,
    expected: &[(&str, u32)],
    actual: &BTreeMap<String, u32>,
    mismatches: &mut Vec<String>,
) {
    for &(name, want) in expected {
        match actual.get(name) {
            Some(&got) if got == want => {}
            Some(&got) => mismatches.push(format!(
                "[{label}] {kind} `{name}` value mismatch: expected {want}, found {got}"
            )),
            None => mismatches.push(format!("[{label}] missing {kind} `{name}` (expected {want})")),
        }
    }
    for (name, &got) in actual {
        if !expected.iter().any(|&(k, _)| k == name) {
            mismatches.push(format!(
                "[{label}] unexpected extra {kind} `{name} = {got}`"
            ));
        }
    }
}

fn compare_subset(
    label: &str,
    kind: &str,
    expected: &[(&str, u32)],
    actual: &BTreeMap<String, u32>,
    mismatches: &mut Vec<String>,
) {
    for (name, &got) in actual {
        match expected.iter().find(|&&(k, _)| k == name) {
            Some(&(_, want)) if got == want => {}
            Some(&(_, want)) => mismatches.push(format!(
                "[{label}] {kind} `{name}` value mismatch: expected {want}, found {got}"
            )),
            None => mismatches.push(format!(
                "[{label}] unexpected extra {kind} `{name} = {got}`"
            )),
        }
    }
}

pub fn parse_rust_abi(label: &str, src: &str) -> ParsedAbi {
    let cleaned = strip_c_style_comments(src, true);
    let mut domains = BTreeMap::new();
    let mut verify_flags = BTreeMap::new();
    let mut struct_sizes = BTreeMap::new();
    let mut struct_aligns = BTreeMap::new();
    let mut burst_classes = BTreeMap::new();
    let mut dvfs_phases = BTreeMap::new();
    let mut surprise_offsets = BTreeMap::new();
    let mut surprise_layout_offsets = BTreeMap::new();
    let mut advisory_offsets = BTreeMap::new();
    let mut advisory_layout_offsets = BTreeMap::new();

    // Parse `enum JepaDomain { ... }`.
    let mut has_domain_enum = false;
    if let Some(body) = extract_brace_block(&cleaned, "enum JepaDomain") {
        has_domain_enum = true;
        parse_rust_enum_variants(body, &mut domains);
    } else {
        // Fallback: allow constant mirrors `pub const DOMAIN_OS_KERNEL: u16 = 1;`
        // or `pub const JEPA_DOMAIN_RAY_HOUSE: u16 = 6;` across newlines.
        for (name, expr) in iter_rust_const_decls(&cleaned) {
            if let Some(rest) = name
                .strip_prefix("JEPA_DOMAIN_")
                .or_else(|| name.strip_prefix("DOMAIN_"))
            {
                if let Some(val) =
                    eval_u32_expr(expr).or_else(|| eval_soma_abi_domain_alias(expr))
                {
                    domains.insert(rest.to_ascii_uppercase(), val);
                }
            }
        }
    }

    let mut has_burst_enum = false;
    if let Some(body) = extract_brace_block(&cleaned, "enum BurstClass") {
        has_burst_enum = true;
        parse_rust_enum_variants(body, &mut burst_classes);
    }
    let mut has_dvfs_enum = false;
    if let Some(body) = extract_brace_block(&cleaned, "enum DvfsPhase") {
        has_dvfs_enum = true;
        parse_rust_enum_variants(body, &mut dvfs_phases);
    }

    // Parse `const VERIFY_*: ... = <expr>;` across newlines.
    let mut consts = BTreeMap::new();
    for (name, expr) in iter_rust_const_decls(&cleaned) {
        if let Some(val) = eval_u32_expr(expr) {
            if name.starts_with("VERIFY_") {
                verify_flags.insert(name.to_string(), val);
            }
            consts.insert(name.to_string(), val);
        }
    }

    let compact: String = cleaned.chars().filter(|c| !c.is_whitespace()).collect();
    let uses_kernel_advisory_alias = cleaned.contains("struct AdvisorySlot")
        || compact.contains("size_of::<AdvisorySlot>")
        || compact.contains("align_of::<AdvisorySlot>")
        || compact.contains("offset_of!(AdvisorySlot,");

    // Parse `size_of::<StructName>() == N` and `assert_eq!(size_of::<StructName>(), N)`.
    parse_rust_metric_asserts(&compact, "size_of::<", &consts, &mut struct_sizes, true, true);
    // Parse `align_of::<StructName>() == N` and `assert_eq!(align_of::<StructName>(), N)`.
    parse_rust_metric_asserts(&compact, "align_of::<", &consts, &mut struct_aligns, false, true);
    // Parse `offset_of!(AdvisorySlot|AdvisoryPolicySlot|SurpriseEvent, field) == N`.
    parse_rust_offset_of_asserts(&compact, &consts, &mut advisory_offsets, &mut surprise_offsets);

    // Compute layout offsets from `struct SurpriseEvent`.
    let surprise_body = extract_brace_block(&cleaned, "struct SurpriseEvent");
    let has_surprise_struct = surprise_body.is_some();
    if let Some(body) = surprise_body {
        compute_rust_struct_offsets(body, &mut surprise_layout_offsets);
    }

    // Compute layout offsets from `struct AdvisorySlot` / `struct AdvisoryPolicySlot`.
    let advisory_body = extract_brace_block(&cleaned, "struct AdvisorySlot")
        .or_else(|| extract_brace_block(&cleaned, "struct AdvisoryPolicySlot"));
    let has_advisory_struct = advisory_body.is_some();
    if let Some(body) = advisory_body {
        compute_rust_struct_offsets(body, &mut advisory_layout_offsets);
    }

    let has_telepathy_struct = has_rust_struct_decl(&cleaned, "TelepathyPacket");
    let reexport_kind = classify_soma_abi_reexport(&cleaned);

    let has_full_abi_items = !domains.is_empty()
        || !verify_flags.is_empty()
        || struct_sizes.contains_key("TelepathyPacket")
        || struct_sizes.contains_key("SurpriseEvent")
        || cleaned.contains("enum JepaDomain")
        || cleaned.contains("const VERIFY_")
        || compact.contains("size_of::<TelepathyPacket>")
        || compact.contains("size_of::<SurpriseEvent>");

    ParsedAbi {
        label: label.into(),
        domains,
        verify_flags,
        struct_sizes,
        struct_aligns,
        burst_classes,
        dvfs_phases,
        surprise_offsets,
        surprise_layout_offsets,
        advisory_offsets,
        advisory_layout_offsets,
        has_full_abi_items,
        has_surprise_struct,
        has_advisory_struct,
        uses_kernel_advisory_alias,
        has_domain_enum,
        has_burst_enum,
        has_dvfs_enum,
        has_telepathy_struct,
        reexport_kind,
    }
}

fn utf8_char_len_at_start(bytes: &[u8]) -> Option<usize> {
    let first = *bytes.first()?;
    let width = match first {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    let slice = bytes.get(..width)?;
    core::str::from_utf8(slice).ok().map(|_| width)
}

/// Skip a Rust raw string, double-quoted string, or char literal starting at `bytes[i]`,
/// returning the next byte index if a literal started here.
///
/// Skipping char literals ensures `'"'`, `'\"'`, and `b'"'` cannot open a fake string literal
/// that swallows subsequent `pub use`, `struct`, or `const` declarations, without swallowing
/// Rust lifetimes such as `'a` or `'static`.
fn skip_rust_string_literal(bytes: &[u8], i: usize) -> Option<usize> {
    if let Some((plen, hashes)) = match_rust_raw_string_prefix(bytes, i) {
        let mut k = i + plen;
        while k < bytes.len() {
            if bytes[k] == b'"'
                && k + 1 + hashes <= bytes.len()
                && bytes[k + 1..k + 1 + hashes].iter().all(|&b| b == b'#')
            {
                return Some(k + 1 + hashes);
            }
            k += 1;
        }
        return Some(bytes.len());
    }
    if bytes[i] == b'"' {
        let mut k = i + 1;
        while k < bytes.len() {
            if bytes[k] == b'\\' && k + 1 < bytes.len() {
                k += 2;
                continue;
            }
            if bytes[k] == b'"' {
                return Some(k + 1);
            }
            k += 1;
        }
        return Some(bytes.len());
    }
    if bytes[i] == b'\'' && i + 1 < bytes.len() {
        // Escaped char literal such as `'\''`, `'\\'`, `'\"'`, `'\n'`.
        if bytes[i + 1] == b'\\' && i + 3 < bytes.len() && bytes[i + 3] == b'\'' {
            return Some(i + 4);
        }
        // Single Unicode scalar char literal such as `'"'`, `'a'`, `'é'`.
        if bytes[i + 1] != b'\'' && i + 2 < bytes.len() {
            if let Some(ch_len) = utf8_char_len_at_start(&bytes[i + 1..]) {
                let close = i + 1 + ch_len;
                if close < bytes.len() && bytes[close] == b'\'' {
                    return Some(close + 1);
                }
            }
        }
    }
    None
}

/// Classify direct crate-root re-exports of `sex_soma_abi` in comment-stripped Rust source
/// outside string literals, char literals, and nested `{}` blocks.
///
/// Distinguishes crate-root glob re-exports (`pub use sex_soma_abi::*;`) from single-item
/// or named-group re-exports (`pub use sex_soma_abi::Foo;`, `pub use sex_soma_abi::{A, B};`).
/// Scans the full file so a `Partial` re-export earlier does not mask a later `Glob`, while
/// ignoring nested `mod inner { pub use ...; }` or function-local `pub use` items.
fn classify_soma_abi_reexport(cleaned: &str) -> SomaAbiReexport {
    let bytes = cleaned.as_bytes();
    let mut found = SomaAbiReexport::None;
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_rust_string_literal(bytes, i) {
            i = next;
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0 && cleaned[i..].starts_with("pub") {
            let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let mut j = i + 3;
            if left_ok && j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if cleaned[j..].starts_with("use") {
                    j += 3;
                    if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if cleaned[j..].starts_with("::") {
                            j += 2;
                            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                                j += 1;
                            }
                        }
                        if cleaned[j..].starts_with("sex_soma_abi") {
                            j += "sex_soma_abi".len();
                            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                                j += 1;
                            }
                            if cleaned[j..].starts_with("::") {
                                j += 2;
                                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                                    j += 1;
                                }
                                if bytes.get(j) == Some(&b'*') {
                                    let mut k = j + 1;
                                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                                        k += 1;
                                    }
                                    if bytes.get(k) == Some(&b';') {
                                        return SomaAbiReexport::Glob;
                                    }
                                }
                                found = SomaAbiReexport::Partial;
                                i = j;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        if let Some(ch) = cleaned[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    found
}

/// Return true when comment-stripped Rust source declares `struct <name>` outside string literals.
fn has_rust_struct_decl(cleaned: &str, name: &str) -> bool {
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_rust_string_literal(bytes, i) {
            i = next;
            continue;
        }
        if cleaned[i..].starts_with("struct") {
            let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let mut j = i + 6;
            if left_ok && j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if cleaned[j..].starts_with(name) {
                    let end = j + name.len();
                    let right_ok = end == bytes.len()
                        || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
                    if right_ok {
                        return true;
                    }
                }
            }
        }
        if let Some(ch) = cleaned[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    false
}

/// Resolve canonical domain alias expressions such as `sex_soma_abi::JepaDomain::RayHouse as u16`.
fn eval_soma_abi_domain_alias(expr: &str) -> Option<u32> {
    let tokens: Vec<&str> = expr.split_whitespace().collect();
    let (path, cast_ty) = match tokens.as_slice() {
        [p, "as", ty] => (*p, *ty),
        _ => return None,
    };
    if !matches!(cast_ty, "u16" | "u32" | "usize" | "u64" | "i32" | "i64") {
        return None;
    }
    let trimmed = path.strip_prefix("::").unwrap_or(path);
    let variant = trimmed.strip_prefix("sex_soma_abi::JepaDomain::")?;
    if variant.is_empty() || !variant.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let key = camel_to_screaming_snake(variant);
    EXPECTED_DOMAINS
        .iter()
        .find(|&&(k, _)| k == key)
        .map(|&(_, v)| v)
}

/// Yield `(NAME, expr_str)` for Rust `const NAME: T = expr;` items spanning arbitrary lines,
/// ignoring string literals.
fn iter_rust_const_decls(cleaned: &str) -> Vec<(&str, &str)> {
    let bytes = cleaned.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_rust_string_literal(bytes, i) {
            i = next;
            continue;
        }
        // Match `const` keyword on word boundary followed by whitespace.
        if cleaned[i..].starts_with("const") {
            let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let after_kw = i + 5;
            if left_ok && after_kw < bytes.len() && bytes[after_kw].is_ascii_whitespace() {
                let mut j = after_kw;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let name_start = j;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                let name = &cleaned[name_start..j];
                if !name.is_empty() && name != "_" {
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    // Allow optional `: Type` before `=`.
                    if bytes.get(j) == Some(&b':') {
                        j += 1;
                        while j < bytes.len() && bytes[j] != b'=' && bytes[j] != b';' {
                            j += 1;
                        }
                    }
                    if bytes.get(j) == Some(&b'=') {
                        let expr_start = j + 1;
                        let mut k = expr_start;
                        while k < bytes.len() && bytes[k] != b';' {
                            k += 1;
                        }
                        if k < bytes.len() && bytes[k] == b';' {
                            let expr = cleaned[expr_start..k].trim();
                            out.push((name, expr));
                            i = k + 1;
                            continue;
                        }
                    }
                }
            }
        }
        if let Some(ch) = cleaned[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn parse_rust_enum_variants(body: &str, out: &mut BTreeMap<String, u32>) {
    let cleaned = strip_rust_attributes(body);
    for raw_entry in cleaned.split(',') {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        if let Some((name, expr)) = entry.split_once('=') {
            if let Some(val) = eval_u32_expr(expr) {
                out.insert(camel_to_screaming_snake(name.trim()), val);
            }
        }
    }
}

fn canonical_rust_struct(
    type_name: &str,
    include_telepathy: bool,
    include_surprise: bool,
) -> Option<&'static str> {
    match type_name {
        "AdvisoryPolicySlot" | "AdvisorySlot" => Some("AdvisoryPolicySlot"),
        "TelepathyPacket" if include_telepathy => Some("TelepathyPacket"),
        "SurpriseEvent" if include_surprise => Some("SurpriseEvent"),
        _ => None,
    }
}

fn parse_rust_metric_asserts(
    compact: &str,
    needle: &str,
    consts: &BTreeMap<String, u32>,
    out: &mut BTreeMap<String, u32>,
    include_telepathy: bool,
    include_surprise: bool,
) {
    let mut start = 0usize;
    while let Some(rel) = compact[start..].find(needle) {
        let s = start + rel + needle.len();
        let next_eq = compact[s..].find(">()==").map(|p| (p, ">()==".len()));
        let next_comma = compact[s..].find(">(),").map(|p| (p, ">(),".len()));
        let found = match (next_eq, next_comma) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some((end_pos, sep_len)) = found {
            let type_name = &compact[s..s + end_pos];
            let num_start = s + end_pos + sep_len;
            let expr_end = compact[num_start..]
                .find(|c: char| matches!(c, ')' | ',' | ';'))
                .map(|p| num_start + p)
                .unwrap_or(compact.len());
            let rhs = &compact[num_start..expr_end];
            if let Some(sz) = eval_u32_expr(rhs).or_else(|| consts.get(rhs).copied()) {
                if let Some(canon) =
                    canonical_rust_struct(type_name, include_telepathy, include_surprise)
                {
                    out.insert(canon.to_string(), sz);
                }
            }
            start = expr_end;
        } else {
            break;
        }
    }
}

fn parse_rust_offset_of_asserts(
    compact: &str,
    consts: &BTreeMap<String, u32>,
    advisory_out: &mut BTreeMap<String, u32>,
    surprise_out: &mut BTreeMap<String, u32>,
) {
    let needle = "offset_of!(";
    let mut start = 0usize;
    while let Some(rel) = compact[start..].find(needle) {
        let s = start + rel + needle.len();
        let next_eq = compact[s..].find(")==").map(|p| (p, ")==".len()));
        let next_comma = compact[s..].find("),").map(|p| (p, "),".len()));
        let found = match (next_eq, next_comma) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some((end_pos, sep_len)) = found {
            let inside = &compact[s..s + end_pos];
            let val_start = s + end_pos + sep_len;
            let expr_end = compact[val_start..]
                .find(|c: char| matches!(c, ')' | ',' | ';'))
                .map(|p| val_start + p)
                .unwrap_or(compact.len());
            let rhs = &compact[val_start..expr_end];
            if let Some((ty, field)) = inside.split_once(',') {
                if let Some(val) = eval_u32_expr(rhs).or_else(|| consts.get(rhs).copied()) {
                    match ty {
                        "AdvisorySlot" | "AdvisoryPolicySlot" => {
                            advisory_out.insert(field.to_string(), val);
                        }
                        "SurpriseEvent" => {
                            surprise_out.insert(field.to_string(), val);
                        }
                        _ => {}
                    }
                }
            }
            start = expr_end;
        } else {
            break;
        }
    }
}

fn strip_rust_attributes(body: &str) -> String {
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            let mut depth = 0usize;
            i += 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if let Some(ch) = body[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn align_up(offset: u32, align: u32) -> u32 {
    if align <= 1 {
        return offset;
    }
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

fn rust_type_size_align(ty: &str) -> Option<(u32, u32)> {
    let t: String = ty.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let (elem_ty, len_s) = inner.split_once(';')?;
        let (sz, al) = rust_type_size_align(elem_ty)?;
        let len = eval_u32_expr(len_s)?;
        return Some((sz.checked_mul(len)?, al));
    }
    match t.as_str() {
        "u8" | "i8" | "bool" => Some((1, 1)),
        "u16" | "i16" => Some((2, 2)),
        "u32" | "i32" | "f32" => Some((4, 4)),
        "u64" | "i64" | "f64" => Some((8, 8)),
        "u128" | "i128" => Some((16, 16)),
        _ => None,
    }
}

fn compute_rust_struct_offsets(body: &str, out: &mut BTreeMap<String, u32>) {
    let cleaned = strip_rust_attributes(body);
    let mut offset = 0u32;
    for raw_field in cleaned.split(',') {
        let field = raw_field.trim();
        if field.is_empty() {
            continue;
        }
        let Some((lhs, rhs)) = field.split_once(':') else {
            continue;
        };
        let name = lhs.split_whitespace().last().unwrap_or("").trim();
        if name.is_empty() {
            continue;
        }
        let Some((size, align)) = rust_type_size_align(rhs) else {
            return;
        };
        offset = align_up(offset, align);
        out.insert(name.to_string(), offset);
        offset = match offset.checked_add(size) {
            Some(v) => v,
            None => return,
        };
    }
}

pub fn parse_c_header(label: &str, src: &str) -> ParsedAbi {
    let cleaned = strip_c_style_comments(src, false);
    let mut domains = BTreeMap::new();
    let mut verify_flags = BTreeMap::new();
    let mut struct_sizes = BTreeMap::new();
    let mut struct_aligns = BTreeMap::new();
    let mut surprise_offsets = BTreeMap::new();
    let mut surprise_layout_offsets = BTreeMap::new();
    let mut advisory_offsets = BTreeMap::new();
    let mut advisory_layout_offsets = BTreeMap::new();
    let mut align_macros = BTreeMap::new();

    if let Some(body) = extract_brace_block(&cleaned, "enum sex_soma_domain") {
        for raw_entry in body.split(',') {
            let entry = raw_entry.trim();
            if entry.is_empty() {
                continue;
            }
            if let Some((name, expr)) = entry.split_once('=') {
                let norm = name
                    .trim()
                    .strip_prefix("SOMA_DOMAIN_")
                    .unwrap_or(name.trim())
                    .to_ascii_uppercase();
                if let Some(val) = eval_u32_expr(expr) {
                    domains.insert(norm, val);
                }
            }
        }
    }

    for line in cleaned.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("#define SOMA_VERIFY_") {
            let mut parts = rest.splitn(2, |c: char| c.is_whitespace());
            if let (Some(name), Some(expr)) = (parts.next(), parts.next()) {
                if let Some(val) = eval_u32_expr(expr) {
                    verify_flags.insert(format!("VERIFY_{name}"), val);
                }
            }
        } else if let Some(rest) = t.strip_prefix("#define ") {
            let mut parts = rest.splitn(2, |c: char| c.is_whitespace());
            if let (Some(name), Some(val_s)) = (parts.next(), parts.next()) {
                let val_c: String = val_s.chars().filter(|c| !c.is_whitespace()).collect();
                if let Some(inner) = val_c.strip_prefix("_Alignas(").and_then(|s| s.strip_suffix(')')) {
                    if let Some(n) = eval_u32_expr(inner) {
                        align_macros.insert(name.to_string(), n);
                    }
                }
            }
        }
    }

    let surprise_body = extract_brace_block(&cleaned, "struct sex_soma_surprise_event");
    let has_surprise_struct = surprise_body.is_some();
    if let Some(body) = surprise_body {
        parse_c_struct_layout(
            body,
            &align_macros,
            "SurpriseEvent",
            &mut struct_aligns,
            &mut surprise_layout_offsets,
        );
    }

    let advisory_body = extract_brace_block(&cleaned, "struct sex_soma_advisory_policy_slot");
    let has_advisory_struct = advisory_body.is_some();
    if let Some(body) = advisory_body {
        parse_c_struct_layout(
            body,
            &align_macros,
            "AdvisoryPolicySlot",
            &mut struct_aligns,
            &mut advisory_layout_offsets,
        );
    }

    let compact: String = cleaned.chars().filter(|c| !c.is_whitespace()).collect();
    for needle in ["sizeof("] {
        let mut start = 0usize;
        while let Some(rel) = compact[start..].find(needle) {
            let s = start + rel + needle.len();
            if let Some(end_eq) = compact[s..].find(")==") {
                let c_name = &compact[s..s + end_eq];
                let num_start = s + end_eq + ")==".len();
                let digits: String = compact[num_start..]
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(sz) = digits.parse::<u32>() {
                    let canonical = match c_name {
                        "sex_soma_telepathy_packet_t" | "structsex_soma_telepathy_packet" => {
                            Some("TelepathyPacket")
                        }
                        "sex_soma_surprise_event_t" | "structsex_soma_surprise_event" => {
                            Some("SurpriseEvent")
                        }
                        "sex_soma_advisory_policy_slot_t"
                        | "structsex_soma_advisory_policy_slot" => Some("AdvisoryPolicySlot"),
                        _ => None,
                    };
                    if let Some(canon) = canonical {
                        struct_sizes.insert(canon.to_string(), sz);
                    }
                }
                start = num_start;
            } else {
                break;
            }
        }
    }

    // Also accept explicit C11 `_Static_assert(_Alignof(...) == N)` overrides.
    let align_needle = "_Alignof(";
    let mut start = 0usize;
    while let Some(rel) = compact[start..].find(align_needle) {
        let s = start + rel + align_needle.len();
        if let Some(end_eq) = compact[s..].find(")==") {
            let c_name = &compact[s..s + end_eq];
            let num_start = s + end_eq + ")==".len();
            let digits: String = compact[num_start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(al) = digits.parse::<u32>() {
                let canonical = match c_name {
                    "sex_soma_surprise_event_t" | "structsex_soma_surprise_event" => {
                        Some("SurpriseEvent")
                    }
                    "sex_soma_advisory_policy_slot_t" | "structsex_soma_advisory_policy_slot" => {
                        Some("AdvisoryPolicySlot")
                    }
                    _ => None,
                };
                if let Some(canon) = canonical {
                    struct_aligns.insert(canon.to_string(), al);
                }
            }
            start = num_start;
        } else {
            break;
        }
    }

    // Parse C11 `offsetof(type, field) == N` static assertions.
    let off_needle = "offsetof(";
    let mut start = 0usize;
    while let Some(rel) = compact[start..].find(off_needle) {
        let s = start + rel + off_needle.len();
        if let Some(end_eq) = compact[s..].find(")==") {
            let inside = &compact[s..s + end_eq];
            let num_start = s + end_eq + ")==".len();
            let digits: String = compact[num_start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let (Some((ty, field)), Ok(off)) = (inside.split_once(','), digits.parse::<u32>()) {
                match ty {
                    "sex_soma_surprise_event_t" | "structsex_soma_surprise_event" => {
                        surprise_offsets.insert(field.to_string(), off);
                    }
                    "sex_soma_advisory_policy_slot_t" | "structsex_soma_advisory_policy_slot" => {
                        advisory_offsets.insert(field.to_string(), off);
                    }
                    _ => {}
                }
            }
            start = num_start;
        } else {
            break;
        }
    }

    let has_full_abi_items = !domains.is_empty() || !verify_flags.is_empty() || !struct_sizes.is_empty();

    ParsedAbi {
        label: label.into(),
        domains,
        verify_flags,
        struct_sizes,
        struct_aligns,
        burst_classes: BTreeMap::new(),
        dvfs_phases: BTreeMap::new(),
        surprise_offsets,
        surprise_layout_offsets,
        advisory_offsets,
        advisory_layout_offsets,
        has_full_abi_items,
        has_surprise_struct,
        has_advisory_struct,
        uses_kernel_advisory_alias: false,
        has_domain_enum: false,
        has_burst_enum: false,
        has_dvfs_enum: false,
        has_telepathy_struct: false,
        reexport_kind: SomaAbiReexport::None,
    }
}

fn c_type_size_align(ty: &str) -> Option<(u32, u32)> {
    match ty {
        "uint8_t" | "int8_t" | "char" | "unsignedchar" => Some((1, 1)),
        "uint16_t" | "int16_t" => Some((2, 2)),
        "uint32_t" | "int32_t" | "float" => Some((4, 4)),
        "uint64_t" | "int64_t" | "double" => Some((8, 8)),
        _ => None,
    }
}

fn parse_c_struct_layout(
    body: &str,
    align_macros: &BTreeMap<String, u32>,
    struct_key: &str,
    struct_aligns: &mut BTreeMap<String, u32>,
    offsets: &mut BTreeMap<String, u32>,
) {
    let mut offset = 0u32;
    for raw_stmt in body.split(';') {
        let stmt = raw_stmt.trim();
        if stmt.is_empty() {
            continue;
        }
        let mut tokens: Vec<&str> = stmt.split_whitespace().collect();
        let mut explicit_align: Option<u32> = None;
        while let Some(&first) = tokens.first() {
            if let Some(&al) = align_macros.get(first) {
                explicit_align = Some(explicit_align.map_or(al, |prev| prev.max(al)));
                tokens.remove(0);
            } else if let Some(inner) = first
                .strip_prefix("_Alignas(")
                .and_then(|s| s.strip_suffix(')'))
            {
                if let Some(al) = eval_u32_expr(inner) {
                    explicit_align = Some(explicit_align.map_or(al, |prev| prev.max(al)));
                }
                tokens.remove(0);
            } else {
                break;
            }
        }
        if let Some(al) = explicit_align {
            let cur = struct_aligns.get(struct_key).copied().unwrap_or(1);
            struct_aligns.insert(struct_key.to_string(), cur.max(al));
        }
        if tokens.len() < 2 {
            continue;
        }
        let declarator = tokens.pop().unwrap();
        let ty = tokens.join("");
        let Some((elem_sz, elem_al)) = c_type_size_align(&ty) else {
            return;
        };
        let (field_name, count) = if let Some((name, rest)) = declarator.split_once('[') {
            let len_s = rest.trim_end_matches(']');
            let Some(n) = eval_u32_expr(len_s) else {
                return;
            };
            (name.trim(), n)
        } else {
            (declarator.trim(), 1u32)
        };
        let field_align = explicit_align.map_or(elem_al, |a| a.max(elem_al));
        offset = align_up(offset, field_align);
        offsets.insert(field_name.to_string(), offset);
        let Some(sz) = elem_sz.checked_mul(count) else {
            return;
        };
        offset = match offset.checked_add(sz) {
            Some(v) => v,
            None => return,
        };
    }
}

fn match_rust_raw_string_prefix(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    // Reject identifier suffixes like `foo_r"..."`.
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

fn strip_c_style_comments(src: &str, nested: bool) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // Line comment `// ...`
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */` (nested in Rust, flat in C11).
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if nested && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal (`r#*"..."#*`, `br#*"..."#*`, `cr#*"..."#*`) preserved verbatim.
        if let Some((plen, hashes)) = match_rust_raw_string_prefix(bytes, i) {
            out.push_str(&src[i..i + plen]);
            i += plen;
            while i < bytes.len() {
                if bytes[i] == b'"'
                    && i + 1 + hashes <= bytes.len()
                    && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                {
                    out.push_str(&src[i..i + 1 + hashes]);
                    i += 1 + hashes;
                    break;
                }
                if let Some(ch) = src[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            continue;
        }
        // Double-quoted string literal `"..."` preserved verbatim (handles `\"` and `\\`).
        if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    out.push('\\');
                    i += 1;
                    if let Some(ch) = src[i..].chars().next() {
                        out.push(ch);
                        i += ch.len_utf8();
                    }
                    continue;
                }
                let b = bytes[i];
                if let Some(ch) = src[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                    if b == b'"' {
                        break;
                    }
                } else {
                    break;
                }
            }
            continue;
        }
        // Char literal `'/'`, `'\''`, `'\\'` (does not swallow Rust lifetimes like `'a`).
        if bytes[i] == b'\'' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'\\' && i + 3 < bytes.len() && bytes[i + 3] == b'\'' {
                out.push_str(&src[i..i + 4]);
                i += 4;
                continue;
            }
            if bytes[i + 1] != b'\'' && i + 2 < bytes.len() {
                if let Some(ch) = src[i + 1..].chars().next() {
                    let close = i + 1 + ch.len_utf8();
                    if close < bytes.len() && bytes[close] == b'\'' {
                        out.push_str(&src[i..close + 1]);
                        i = close + 1;
                        continue;
                    }
                }
            }
        }
        if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn extract_brace_block<'a>(src: &'a str, marker: &str) -> Option<&'a str> {
    let bytes = src.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = src[search..].find(marker) {
        let idx = search + rel;
        let end = idx + marker.len();
        let left_ok = idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        let right_ok =
            end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if left_ok && right_ok {
            let open = src[end..].find('{')? + end;
            let mut depth = 0usize;
            for (off, ch) in src[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(&src[open + 1..open + off]);
                        }
                    }
                    _ => {}
                }
            }
            return None;
        }
        search = idx + 1;
    }
    None
}

fn camel_to_screaming_snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let chars: Vec<char> = name.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            out.push('_');
            continue;
        }
        if ch.is_ascii_uppercase() && i > 0 {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).map(|c| c.is_ascii_lowercase()).unwrap_or(false);
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_lower)
            {
                out.push('_');
            }
        }
        out.push(ch.to_ascii_uppercase());
    }
    out
}

/// Evaluate constant unsigned integer expressions supporting literals (`0`, `0u`, `0x10`,
/// `0b101`), parentheses (up to [`MAX_EXPR_DEPTH`]), `+`, `<<`, and `|` with C/Rust operator
/// precedence.
pub fn eval_u32_expr(expr: &str) -> Option<u32> {
    let mut p = ExprParser {
        bytes: expr.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_bitor()?;
    p.skip_ws();
    if p.pos == p.bytes.len() {
        Some(val)
    } else {
        None
    }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> ExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_bitor(&mut self) -> Option<u32> {
        let mut lhs = self.parse_shift()?;
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'|')
                && self.bytes.get(self.pos + 1) != Some(&b'|')
            {
                self.pos += 1;
                let rhs = self.parse_shift()?;
                lhs |= rhs;
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_shift(&mut self) -> Option<u32> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'<')
                && self.bytes.get(self.pos + 1) == Some(&b'<')
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                if rhs >= 32 {
                    return None;
                }
                lhs = lhs.checked_shl(rhs)?;
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_add(&mut self) -> Option<u32> {
        let mut lhs = self.parse_atom()?;
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'+') {
                self.pos += 1;
                let rhs = self.parse_atom()?;
                lhs = lhs.checked_add(rhs)?;
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_atom(&mut self) -> Option<u32> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'(') {
            if self.depth >= MAX_EXPR_DEPTH {
                return None;
            }
            self.depth += 1;
            self.pos += 1;
            let val = self.parse_bitor()?;
            self.depth -= 1;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b')') {
                return None;
            }
            self.pos += 1;
            return Some(val);
        }
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let tok = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        parse_int_lit(tok)
    }
}

fn parse_int_lit(s: &str) -> Option<u32> {
    let clean = s
        .trim()
        .trim_end_matches("u32")
        .trim_end_matches("U32")
        .trim_end_matches("u16")
        .trim_end_matches("U16")
        .trim_end_matches("u8")
        .trim_end_matches("U8")
        .trim_end_matches('u')
        .trim_end_matches('U')
        .replace('_', "");
    if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
        u32::from_str_radix(bin, 2).ok()
    } else {
        clean.parse::<u32>().ok()
    }
}

pub fn format_text(r: &ParityReport) -> String {
    let status = if r.passed {
        if r.skipped_sources.is_empty() {
            "PASS".to_string()
        } else {
            format!("PASS (PARTIAL: {} skipped)", r.skipped_sources.len())
        }
    } else {
        "FAIL".to_string()
    };
    let mut out = format!(
        "ABI-PARITY {status}: checked=[{}] skipped={} mismatches={}\n",
        r.checked_sources.join(", "),
        r.skipped_sources.len(),
        r.mismatches.len()
    );
    for s in &r.skipped_sources {
        out.push_str(&format!("SKIP: {s} (missing/unmerged)\n"));
    }
    for m in &r.mismatches {
        out.push_str(&format!("MISMATCH: {m}\n"));
    }
    out
}

pub fn format_json(r: &ParityReport) -> String {
    let sources: Vec<String> = r.checked_sources.iter().map(|s| json::quote(s)).collect();
    let skipped: Vec<String> = r.skipped_sources.iter().map(|s| json::quote(s)).collect();
    let mismatches: Vec<String> = r.mismatches.iter().map(|s| json::quote(s)).collect();
    format!(
        "{{\"passed\":{},\"checked_sources\":[{}],\"skipped_sources\":[{}],\"mismatches\":[{}]}}",
        r.passed,
        sources.join(","),
        skipped.join(","),
        mismatches.join(",")
    )
}
