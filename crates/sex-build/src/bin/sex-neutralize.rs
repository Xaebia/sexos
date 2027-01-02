// SPDX-License-Identifier: GPL-3.0-only
//! Zero-dependency CLI frontend for `sex_build::neutralize` and `sex_build::scan`.
//!
//! Exit codes:
//! - `0`: Clean (or neutralized and verified clean).
//! - `1`: Forbidden triple(s) detected or fail-closed rejection / shift required.
//! - `2`: I/O, ELF parse, or CLI usage error.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{self, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

use sex_build::neutralize::{
    neutralize_elf_text, neutralize_plan, HitClassification, LinkerShiftPlan, NeutralizeConfig,
    NeutralizeError, PaddingKind, PaddingRange, ShiftDirection, TripleHit, DEFAULT_MAX_SHIFT,
};
use sex_build::scan::{scan_elf_or_raw, scan_raw_bytes};

const EXIT_CLEAN: u8 = 0;
const EXIT_FORBIDDEN: u8 = 1;
const EXIT_ERROR: u8 = 2;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    ExitCode::from(run(args))
}

fn run(args: Vec<String>) -> u8 {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return if args.is_empty() {
            EXIT_ERROR
        } else {
            EXIT_CLEAN
        };
    }

    let json = args.iter().any(|a| a == "--json");
    let sub = args[0].as_str();
    let rest = &args[1..];

    match sub {
        "check" => cmd_check(rest, json),
        "apply" => cmd_apply(rest, json),
        other => {
            emit_error(
                json,
                &format!("unknown subcommand `{other}` (expected `check` or `apply`)"),
            );
            EXIT_ERROR
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         \x20 sex-neutralize check <elf> [--padding <start..end[:kind]>]... [--anchor <seg:off>]... [--max-shift <n>] [--json]\n\
         \x20 sex-neutralize apply <in-elf> [<out-elf>] [--in-place] [--emit-ld <script>] [--padding <start..end[:kind]>]... [--anchor <seg:off>]... [--max-shift <n>] [--json]\n\
         \n\
         Padding kinds: nop (default), multinop, int3, zero\n\
         Exit codes: 0 = clean, 1 = forbidden triples / shift required, 2 = I/O, parse, or usage error"
    );
}

struct CommonOpts {
    config: NeutralizeConfig,
    json: bool,
}

fn parse_u64_auto(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex integer `{s}`: {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer `{s}`: {e}"))
    }
}

fn parse_usize_auto(s: &str) -> Result<usize, String> {
    let val = parse_u64_auto(s)?;
    usize::try_from(val).map_err(|_| format!("integer `{s}` overflows usize"))
}

fn parse_padding_spec(spec: &str) -> Result<PaddingRange, String> {
    let (range_part, kind) = match spec.split_once(':') {
        Some((r, k)) => {
            let kind = match k {
                "nop" | "nop_sled" => PaddingKind::NopSled,
                "multinop" | "multi_byte_nop" => PaddingKind::MultiByteNop,
                "int3" | "int3_sled" => PaddingKind::Int3Sled,
                "zero" | "zero_pad" => PaddingKind::ZeroPad,
                _ => {
                    return Err(format!(
                        "unknown padding kind `{k}` (expected nop, multinop, int3, zero)"
                    ))
                }
            };
            (r, kind)
        }
        None => (spec, PaddingKind::NopSled),
    };

    let (start_s, end_s) = range_part
        .split_once("..")
        .ok_or_else(|| format!("invalid padding range `{spec}` (expected <start>..<end>[:kind])"))?;
    let start = parse_u64_auto(start_s)?;
    let end = parse_u64_auto(end_s)?;
    if end <= start {
        return Err(format!(
            "invalid padding range `{spec}`: end ({end:#x}) must be > start ({start:#x})"
        ));
    }
    Ok(PaddingRange::new(start, end, kind))
}

fn parse_anchor_spec(spec: &str) -> Result<(usize, usize), String> {
    let (seg_s, off_s) = spec
        .split_once(':')
        .ok_or_else(|| format!("invalid anchor `{spec}` (expected <seg_idx>:<offset>)"))?;
    Ok((parse_usize_auto(seg_s)?, parse_usize_auto(off_s)?))
}

fn cmd_check(args: &[String], json: bool) -> u8 {
    let mut positional: Vec<String> = Vec::new();
    let mut config = NeutralizeConfig::strict();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {}
            "--padding" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--padding requires <start..end[:kind]>");
                    return EXIT_ERROR;
                };
                match parse_padding_spec(val) {
                    Ok(r) => config.padding_ranges.push(r),
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            "--anchor" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--anchor requires <seg:off>");
                    return EXIT_ERROR;
                };
                match parse_anchor_spec(val) {
                    Ok(a) => config.code_anchors.push(a),
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            "--max-shift" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--max-shift requires <n>");
                    return EXIT_ERROR;
                };
                match parse_usize_auto(val) {
                    Ok(n) if n > 0 => config.max_shift = n,
                    Ok(_) => {
                        emit_error(json, "--max-shift must be > 0");
                        return EXIT_ERROR;
                    }
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            flag if flag.starts_with('-') => {
                emit_error(json, &format!("unknown flag `{flag}`"));
                return EXIT_ERROR;
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if positional.len() != 1 {
        emit_error(json, "usage: sex-neutralize check <elf> [--json]");
        return EXIT_ERROR;
    }

    let path = Path::new(&positional[0]);
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            emit_error(json, &format!("failed to read `{}`: {e}", path.display()));
            return EXIT_ERROR;
        }
    };

    let opts = CommonOpts { config, json };
    match neutralize_plan(&data, &opts.config) {
        Ok(plan) => {
            if opts.json {
                println!(
                    "{}",
                    format_check_json(
                        if plan.is_clean() { "clean" } else { "forbidden" },
                        plan.bytes_scanned,
                        plan.regions_scanned,
                        &plan.hits,
                        plan.shift_plan.as_ref(),
                        None,
                    )
                );
            } else if plan.is_clean() {
                println!(
                    "CLEAN: {} bytes across {} executable region(s), 0 forbidden triples",
                    plan.bytes_scanned, plan.regions_scanned
                );
            } else {
                println!(
                    "FORBIDDEN: {} hit(s) in {} bytes across {} executable region(s)",
                    plan.hits.len(),
                    plan.bytes_scanned,
                    plan.regions_scanned
                );
                for hit in &plan.hits {
                    println!("  {}", format_hit_line(hit));
                }
                if let Some(shift) = &plan.shift_plan {
                    println!(
                        "  shift recommendation: SECTION_ALIGN_SHIFT={} direction={:?} min_va={:#x}",
                        shift.section_align_shift, shift.direction, shift.insert_before_vaddr
                    );
                }
            }
            if plan.is_clean() {
                EXIT_CLEAN
            } else {
                EXIT_FORBIDDEN
            }
        }
        Err(err) => handle_check_error(&err, opts.json),
    }
}

fn handle_check_error(err: &NeutralizeError, json: bool) -> u8 {
    match err {
        NeutralizeError::GenuineForbiddenInstruction(hit) => {
            if json {
                println!(
                    "{}",
                    format_check_json("forbidden", 0, 0, core::slice::from_ref(hit), None, Some(&err.to_string()))
                );
            } else {
                println!("FORBIDDEN: 1 genuine/ambiguous hit");
                println!("  {}", format_hit_line(hit));
            }
            EXIT_FORBIDDEN
        }
        NeutralizeError::Unneutralizable { hit, reason } => {
            if json {
                println!(
                    "{}",
                    format_check_json("forbidden", 0, 0, core::slice::from_ref(hit), None, Some(reason))
                );
            } else {
                println!("FORBIDDEN: unneutralizable hit ({reason})");
                println!("  {}", format_hit_line(hit));
            }
            EXIT_FORBIDDEN
        }
        NeutralizeError::ShiftPlanExhausted { attempts } => {
            if json {
                println!(
                    "{}",
                    format_check_json(
                        "forbidden",
                        0,
                        0,
                        &[],
                        None,
                        Some(&format!("shift plan exhausted after {attempts} attempts"))
                    )
                );
            } else {
                println!("FORBIDDEN: {err}");
            }
            EXIT_FORBIDDEN
        }
        other => {
            emit_error(json, &other.to_string());
            EXIT_ERROR
        }
    }
}

fn cmd_apply(args: &[String], json: bool) -> u8 {
    let mut positional: Vec<String> = Vec::new();
    let mut in_place = false;
    let mut emit_ld: Option<PathBuf> = None;
    let mut config = NeutralizeConfig {
        max_shift: DEFAULT_MAX_SHIFT,
        ..NeutralizeConfig::strict()
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {}
            "--in-place" => in_place = true,
            "--emit-ld" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--emit-ld requires <script>");
                    return EXIT_ERROR;
                };
                emit_ld = Some(PathBuf::from(val));
            }
            "--padding" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--padding requires <start..end[:kind]>");
                    return EXIT_ERROR;
                };
                match parse_padding_spec(val) {
                    Ok(r) => config.padding_ranges.push(r),
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            "--anchor" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--anchor requires <seg:off>");
                    return EXIT_ERROR;
                };
                match parse_anchor_spec(val) {
                    Ok(a) => config.code_anchors.push(a),
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            "--max-shift" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    emit_error(json, "--max-shift requires <n>");
                    return EXIT_ERROR;
                };
                match parse_usize_auto(val) {
                    Ok(n) if n > 0 => config.max_shift = n,
                    Ok(_) => {
                        emit_error(json, "--max-shift must be > 0");
                        return EXIT_ERROR;
                    }
                    Err(e) => {
                        emit_error(json, &e);
                        return EXIT_ERROR;
                    }
                }
            }
            flag if flag.starts_with('-') => {
                emit_error(json, &format!("unknown flag `{flag}`"));
                return EXIT_ERROR;
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    let (in_path, out_path): (PathBuf, PathBuf) = if in_place {
        match positional.len() {
            1 => (PathBuf::from(&positional[0]), PathBuf::from(&positional[0])),
            2 if positional[0] == positional[1] => {
                (PathBuf::from(&positional[0]), PathBuf::from(&positional[1]))
            }
            _ => {
                emit_error(
                    json,
                    "usage with --in-place: sex-neutralize apply <in-elf> --in-place [--emit-ld <script>] [--json]",
                );
                return EXIT_ERROR;
            }
        }
    } else if positional.len() == 2 {
        (PathBuf::from(&positional[0]), PathBuf::from(&positional[1]))
    } else {
        emit_error(
            json,
            "usage: sex-neutralize apply <in-elf> <out-elf> [--emit-ld <script>] [--json]",
        );
        return EXIT_ERROR;
    };

    let input = match fs::read(&in_path) {
        Ok(b) => b,
        Err(e) => {
            emit_error(
                json,
                &format!("failed to read `{}`: {e}", in_path.display()),
            );
            return EXIT_ERROR;
        }
    };

    match neutralize_elf_text(&input, &config) {
        Ok(out) => {
            // Mandatory explicit re-verification via sex_build::scan before touching output.
            let verified = if out.bytes.starts_with(b"\x7fELF") {
                match scan_elf_or_raw(&out.bytes) {
                    Ok(v) => v.is_clean(),
                    Err(e) => {
                        emit_error(json, &format!("post-verify scan failed: {e}"));
                        return EXIT_ERROR;
                    }
                }
            } else {
                scan_raw_bytes(&out.bytes).is_clean()
            };

            if !verified {
                emit_error(json, "post-verify scan failed: forbidden triples remain");
                return EXIT_FORBIDDEN;
            }

            if let Err(e) = write_atomic(&out_path, &out.bytes, Some(&in_path)) {
                emit_error(
                    json,
                    &format!("failed to write `{}`: {e}", out_path.display()),
                );
                return EXIT_ERROR;
            }

            if json {
                println!(
                    "{}",
                    format_apply_json(
                        "clean",
                        &in_path,
                        Some(&out_path),
                        out.rewrites_applied,
                        out.plan.bytes_scanned,
                        out.plan.regions_scanned,
                        true,
                        None,
                        None,
                        None,
                    )
                );
            } else {
                println!(
                    "APPLIED: {} rewrite(s) to `{}` ({} bytes, {} region(s), verified clean)",
                    out.rewrites_applied,
                    out_path.display(),
                    out.plan.bytes_scanned,
                    out.plan.regions_scanned
                );
            }
            EXIT_CLEAN
        }
        Err(NeutralizeError::RequiresLinkerShift(shift)) => {
            let mut emitted_path: Option<&Path> = None;
            if let Some(ref ld_path) = emit_ld {
                if let Err(e) = write_atomic(ld_path, shift.linker_script_fragment.as_bytes(), None)
                {
                    emit_error(
                        json,
                        &format!("failed to write linker script `{}`: {e}", ld_path.display()),
                    );
                    return EXIT_ERROR;
                }
                emitted_path = Some(ld_path.as_path());
            }

            if json {
                println!(
                    "{}",
                    format_apply_json(
                        "requires_linker_shift",
                        &in_path,
                        None,
                        0,
                        0,
                        0,
                        false,
                        emitted_path,
                        Some(&shift),
                        Some("deterministic linker shift required before relink"),
                    )
                );
            } else {
                println!(
                    "SHIFT_REQUIRED: SECTION_ALIGN_SHIFT={} direction={:?} min_va={:#x}",
                    shift.section_align_shift, shift.direction, shift.insert_before_vaddr
                );
                if let Some(p) = emitted_path {
                    println!("  emitted linker script: `{}`", p.display());
                }
            }
            EXIT_FORBIDDEN
        }
        Err(
            err @ (NeutralizeError::GenuineForbiddenInstruction(_)
            | NeutralizeError::Unneutralizable { .. }
            | NeutralizeError::ShiftPlanExhausted { .. }),
        ) => {
            if json {
                println!(
                    "{}",
                    format_apply_json(
                        "forbidden",
                        &in_path,
                        None,
                        0,
                        0,
                        0,
                        false,
                        None,
                        None,
                        Some(&err.to_string()),
                    )
                );
            } else {
                eprintln!("REFUSED (fail-closed, output untouched): {err}");
            }
            EXIT_FORBIDDEN
        }
        Err(err) => {
            emit_error(json, &err.to_string());
            EXIT_ERROR
        }
    }
}

fn write_atomic(
    dest: &Path,
    bytes: &[u8],
    preserve_perms_from: Option<&Path>,
) -> std::io::Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = process::id();
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let tmp_path = parent.join(format!(".{file_name}.sex-neutralize.{pid}.{seq}.tmp"));

    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;

    let res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        if let Some(src) = preserve_perms_from {
            let perms = fs::metadata(src)?.permissions();
            file.set_permissions(perms)?;
        }
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, dest)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

fn format_hit_line(hit: &TripleHit) -> String {
    let class_str = match hit.classification {
        HitClassification::InertPadding {
            padding_kind,
            span_start,
            span_end,
        } => format!("inert_padding({padding_kind:?} {span_start:#x}..{span_end:#x})"),
        HitClassification::OperandPayload {
            operand_kind,
            operand_offset,
            operand_len,
            ..
        } => format!(
            "operand_payload({operand_kind:?} off=+{operand_offset} len={operand_len})"
        ),
        HitClassification::GenuineOrAmbiguous { reason } => {
            format!("genuine_or_ambiguous({reason})")
        }
    };
    format!(
        "{} [{}] file+{:#x} va={:#x} bytes={:02x} {:02x} {:02x} page_off={} cross_page={} -> {}",
        hit.triple_kind,
        hit.region,
        hit.file_offset,
        hit.vaddr,
        hit.bytes[0],
        hit.bytes[1],
        hit.bytes[2],
        hit.page_offset,
        hit.crosses_page_boundary,
        class_str
    )
}

fn emit_error(json: bool, msg: &str) {
    if json {
        println!(
            "{{\"status\":\"error\",\"error\":\"{}\"}}",
            json_escape(msg)
        );
    } else {
        eprintln!("error: {msg}");
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' || ((c as u32) >= 0x80 && (c as u32) <= 0x9F) => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn format_shift_json(shift: &LinkerShiftPlan) -> String {
    let dir = match shift.direction {
        ShiftDirection::Add => "Add",
        ShiftDirection::Sub => "Sub",
    };
    format!(
        "{{\"section_align_shift\":{},\"direction\":\"{}\",\"attempts_needed\":{},\"seed\":{},\"insert_before_vaddr\":{},\"linker_script_fragment\":\"{}\"}}",
        shift.section_align_shift,
        dir,
        shift.attempts_needed,
        shift.seed,
        shift.insert_before_vaddr,
        json_escape(&shift.linker_script_fragment)
    )
}

fn format_hit_json(hit: &TripleHit) -> String {
    let (class_tag, detail) = match hit.classification {
        HitClassification::InertPadding {
            padding_kind,
            span_start,
            span_end,
        } => (
            "inert_padding",
            format!("{padding_kind:?} {span_start:#x}..{span_end:#x}"),
        ),
        HitClassification::OperandPayload {
            operand_kind,
            operand_offset,
            operand_len,
            ..
        } => (
            "operand_payload",
            format!("{operand_kind:?} off=+{operand_offset} len={operand_len}"),
        ),
        HitClassification::GenuineOrAmbiguous { reason } => {
            ("genuine_or_ambiguous", reason.to_string())
        }
    };
    format!(
        "{{\"segment_idx\":{},\"region\":\"{}\",\"file_offset\":{},\"vaddr\":{},\"triple_kind\":\"{}\",\"bytes\":[{},{},{}],\"page_offset\":{},\"crosses_page_boundary\":{},\"classification\":\"{}\",\"detail\":\"{}\"}}",
        hit.segment_idx,
        json_escape(&hit.region),
        hit.file_offset,
        hit.vaddr,
        hit.triple_kind.mnemonic(),
        hit.bytes[0],
        hit.bytes[1],
        hit.bytes[2],
        hit.page_offset,
        hit.crosses_page_boundary,
        class_tag,
        json_escape(&detail)
    )
}

fn format_check_json(
    status: &str,
    bytes_scanned: u64,
    regions_scanned: usize,
    hits: &[TripleHit],
    shift_plan: Option<&LinkerShiftPlan>,
    error: Option<&str>,
) -> String {
    let findings: Vec<String> = hits.iter().map(format_hit_json).collect();
    let shift_json = match shift_plan {
        Some(s) => format_shift_json(s),
        None => "null".to_string(),
    };
    let err_json = match error {
        Some(e) => format!("\"{}\"", json_escape(e)),
        None => "null".to_string(),
    };
    format!(
        "{{\"status\":\"{}\",\"bytes_scanned\":{},\"regions_scanned\":{},\"findings\":[{}],\"shift_plan\":{},\"error\":{}}}",
        status,
        bytes_scanned,
        regions_scanned,
        findings.join(","),
        shift_json,
        err_json
    )
}

#[allow(clippy::too_many_arguments)]
fn format_apply_json(
    status: &str,
    input: &Path,
    output: Option<&Path>,
    rewrites_applied: usize,
    bytes_scanned: u64,
    regions_scanned: usize,
    verified_clean: bool,
    linker_script_emitted: Option<&Path>,
    shift_plan: Option<&LinkerShiftPlan>,
    error: Option<&str>,
) -> String {
    let out_json = match output {
        Some(p) => format!("\"{}\"", json_escape(&p.display().to_string())),
        None => "null".to_string(),
    };
    let ld_json = match linker_script_emitted {
        Some(p) => format!("\"{}\"", json_escape(&p.display().to_string())),
        None => "null".to_string(),
    };
    let shift_json = match shift_plan {
        Some(s) => format_shift_json(s),
        None => "null".to_string(),
    };
    let err_json = match error {
        Some(e) => format!("\"{}\"", json_escape(e)),
        None => "null".to_string(),
    };
    format!(
        "{{\"status\":\"{}\",\"input\":\"{}\",\"output\":{},\"rewrites_applied\":{},\"bytes_scanned\":{},\"regions_scanned\":{},\"verified_clean\":{},\"linker_script_emitted\":{},\"shift_plan\":{},\"error\":{}}}",
        status,
        json_escape(&input.display().to_string()),
        out_json,
        rewrites_applied,
        bytes_scanned,
        regions_scanned,
        verified_clean,
        ld_json,
        shift_json,
        err_json
    )
}
