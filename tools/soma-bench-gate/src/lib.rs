// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `soma-bench-gate`: Zero-dependency pure-Rust gate verifying:
//! 1. Anti-benchmark-theater rules & numeric kill criteria (`check-report`)
//! 2. Bidirectional Ursula <-> PMS clean-room IP firewall (`check-ip-firewall`)
//! 3. `JepaDomain`, `VERIFY_*`, and struct-size ABI parity (`check-abi-parity`)

#![forbid(unsafe_code)]

pub mod abi_parity;
pub mod firewall;
pub mod json;
pub mod report;

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

/// Maximum input file size accepted by `soma-bench-gate` (16 MiB).
pub const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Read up to `max_bytes` from a regular file, rejecting non-regular files and oversized inputs
/// before allocating or reading the entire file into memory.
pub fn read_bytes_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("refusing to read non-regular file {}", path.display()));
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "file {} ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let file = File::open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let opened_meta = file
        .metadata()
        .map_err(|e| format!("failed to inspect opened file {}: {e}", path.display()))?;
    if !opened_meta.is_file() {
        return Err(format!("refusing to read non-regular file {}", path.display()));
    }
    if opened_meta.len() > max_bytes {
        return Err(format!(
            "file {} ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
            path.display(),
            opened_meta.len()
        ));
    }
    let cap = opened_meta.len().min(max_bytes).min(1024 * 1024) as usize;
    let mut buf = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        return Err(format!(
            "file {} exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        ));
    }
    Ok(buf)
}

/// Read a UTF-8 regular file with a strict byte ceiling (`max_bytes`).
pub fn read_file_bounded(path: &Path, max_bytes: u64) -> Result<String, String> {
    let bytes = read_bytes_bounded(path, max_bytes)?;
    String::from_utf8(bytes)
        .map_err(|e| format!("file {} is not valid UTF-8: {e}", path.display()))
}

/// Run built-in invariant self-tests across all modules.
pub fn run_self_tests() -> Result<usize, String> {
    let mut checks = 0usize;

    // 1. JSON parser valid + adversarial cases.
    let v = json::parse(
        r#"{"host_arch":"aarch64","opt_level":"3","p50":42.5,"black_box":true,"msg":"a\nb\"c\uD83D\uDE00"}"#,
    )?;
    if v.get("host_arch").and_then(|x| x.as_str()) != Some("aarch64") {
        return Err("self-test: json string field mismatch".into());
    }
    if v.get("msg").and_then(|x| x.as_str()) != Some("a\nb\"c\u{1F600}") {
        return Err("self-test: json escape/surrogate decode mismatch".into());
    }
    checks += 1;

    for bad in ["", "{", r#"{"a":1,"a":2}"#, r#"{"a":01}"#, r#"{"a":1e500}"#, r#"{"a":"\uD800"}"#] {
        if json::parse(bad).is_ok() {
            return Err(format!("self-test: bad json unexpectedly parsed: {bad}"));
        }
    }
    checks += 1;

    // 2. Anti-theater gate.
    let r = report::check_report_json(
        r#"{"host_arch":"aarch64","target_arch":"x86_64","opt_level":"3","p50_ns":120,"p99_ns":240,"black_box":true}"#,
        &report::ReportCriteria {
            require_target: None,
            max_p99_ns: Some(500.0),
            min_psnr_db: None,
            max_energy_mj: None,
            min_surprise_per_mj: None,
        },
    )?;
    if !r.passed || !r.warnings.iter().any(|w| w.contains("HOST_PROTOTYPE_ONLY")) {
        return Err("self-test: expected HOST_PROTOTYPE_ONLY pass on host/target mismatch".into());
    }
    checks += 1;

    let r_bad = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10,"black_box":false}"#,
        &report::ReportCriteria::default(),
    )?;
    if r_bad.passed {
        return Err("self-test: black_box=false must fail".into());
    }
    checks += 1;

    // 3. Firewall comment-vs-code classification.
    let (leaks, infos) = firewall::scan_source_text(
        "lib.rs",
        "// Strictly isolated from pms-education\nlet u = \"https://x.test\"; use pms_education::x;\n",
        firewall::ScanSide::Ursula,
    );
    if leaks.len() != 1 || leaks[0].line != 2 || infos.len() != 1 || infos[0].line != 1 {
        return Err(format!(
            "self-test: firewall classification wrong (leaks={}, infos={})",
            leaks.len(),
            infos.len()
        ));
    }
    checks += 1;

    // 4. ABI constant expression evaluation.
    if abi_parity::eval_u32_expr("(1u << 5)") != Some(32)
        || abi_parity::eval_u32_expr("0x10") != Some(16)
        || abi_parity::eval_u32_expr("0u") != Some(0)
        || abi_parity::eval_u32_expr("(1u << 0) | (1u << 2) + 1") != Some(5)
        || abi_parity::eval_u32_expr("1 << 1 + 1") != Some(4)
    {
        return Err("self-test: abi_parity constant expression eval mismatch".into());
    }
    checks += 1;

    Ok(checks)
}
