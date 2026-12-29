// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Anti-benchmark-theater verification & numeric kill criteria gate (`check-report`).

#![forbid(unsafe_code)]

use crate::json::{self, Value};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct ReportCriteria {
    pub require_target: Option<String>,
    pub max_p99_ns: Option<f64>,
    pub min_psnr_db: Option<f64>,
    pub max_energy_mj: Option<f64>,
    pub min_surprise_per_mj: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct ReportCheck {
    pub name: String,
    pub passed: bool,
    pub host_arch: Option<String>,
    pub target_arch: Option<String>,
    pub host_prototype_only: bool,
    pub target_verified: bool,
    pub opt_level: Option<String>,
    pub black_box: Option<bool>,
    pub p50_display: Option<String>,
    pub p99_ns: Option<f64>,
    pub ms_per_frame: Option<f64>,
    pub psnr_db: Option<f64>,
    pub energy_mj: Option<f64>,
    pub energy_uj: Option<f64>,
    pub j_per_token: Option<f64>,
    pub mj_per_token: Option<f64>,
    pub surprise_per_mj: Option<f64>,
    pub warnings: Vec<String>,
    pub failures: Vec<String>,
}

pub fn check_report_file(path: &Path, criteria: &ReportCriteria) -> Result<ReportCheck, String> {
    let text = crate::read_file_bounded(path, crate::MAX_INPUT_BYTES)
        .map_err(|e| format!("failed to read report: {e}"))?;
    check_report_json(&text, criteria)
}

pub fn check_report_json(input: &str, criteria: &ReportCriteria) -> Result<ReportCheck, String> {
    let root = json::parse(input)?;
    if root.as_object().is_none() {
        return Err("benchmark report root must be a JSON object".into());
    }

    let mut warnings = Vec::new();
    let mut failures = Vec::new();

    let name = find_string(&root, &["name", "benchmark", "bench"])
        .or_else(|| find_nested_string(&root, "meta", &["name", "benchmark"]))
        .unwrap_or_else(|| "unnamed".into());

    // 1. host_arch (required)
    let host_arch = find_string(&root, &["host_arch"])
        .or_else(|| find_nested_string(&root, "env", &["host_arch"]))
        .or_else(|| find_nested_string(&root, "environment", &["host_arch"]));
    match &host_arch {
        Some(h) if !h.trim().is_empty() => {}
        _ => failures.push("missing required non-empty field `host_arch`".into()),
    }

    // 2. target_arch + independent require_target validation + host_prototype_only flag
    let report_target = find_string(&root, &["target_arch"])
        .or_else(|| find_nested_string(&root, "env", &["target_arch"]))
        .or_else(|| find_nested_string(&root, "environment", &["target_arch"]));

    let host_proto_val = root
        .get("host_prototype_only")
        .or_else(|| root.get("env").and_then(|e| e.get("host_prototype_only")))
        .or_else(|| root.get("environment").and_then(|e| e.get("host_prototype_only")))
        .or_else(|| root.get("meta").and_then(|m| m.get("host_prototype_only")));
    let host_proto_flag = host_proto_val.and_then(|v| v.as_bool());
    if host_proto_val.is_some() && host_proto_flag.is_none() {
        failures.push("anti-theater violation: `host_prototype_only` must be a boolean".into());
    }

    let host_vs_report_mismatch = match (&host_arch, &report_target) {
        (Some(h), Some(t)) => normalize_arch(h) != normalize_arch(t),
        _ => false,
    };
    let mut req_mismatch = false;
    if let Some(req) = &criteria.require_target {
        match &report_target {
            Some(t) if normalize_arch(t) != normalize_arch(req) => {
                req_mismatch = true;
                failures.push(format!(
                    "anti-theater violation: report target_arch={t} != --require-target={req}"
                ));
            }
            None => {
                req_mismatch = true;
                failures.push(format!(
                    "anti-theater violation: --require-target={req} requested but report lacks `target_arch`"
                ));
            }
            Some(_) => {}
        }
        if let Some(h) = &host_arch {
            if normalize_arch(h) != normalize_arch(req) {
                req_mismatch = true;
                failures.push(format!(
                    "anti-theater violation: host_arch={h} != --require-target={req}"
                ));
            }
        }
    }
    let host_prototype_only = host_proto_flag == Some(true) || host_vs_report_mismatch || req_mismatch;

    if host_proto_flag == Some(true) {
        warnings.push(format!(
            "HOST_PROTOTYPE_ONLY: host_prototype_only=true (host_arch={}, target_arch={})",
            host_arch.as_deref().unwrap_or("<missing>"),
            report_target.as_deref().unwrap_or("<omitted>")
        ));
    } else if host_vs_report_mismatch {
        warnings.push(format!(
            "HOST_PROTOTYPE_ONLY: host_arch={} != target_arch={}",
            host_arch.as_deref().unwrap_or("<missing>"),
            report_target.as_deref().unwrap_or("<unspecified>")
        ));
    }

    // 3. opt_level (required, strict allowlist: 1|2|3|s|z|release)
    let opt_level = find_opt_level(&root);
    match &opt_level {
        Some(lvl) => {
            let trimmed = lvl.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                failures.push("missing required non-empty field `opt_level`".into());
            } else if !matches!(trimmed.as_str(), "1" | "2" | "3" | "s" | "z" | "release") {
                failures.push(format!(
                    "anti-theater violation: `opt_level={lvl}` is not in allowlist [1, 2, 3, s, z, release]"
                ));
            }
        }
        None => failures.push("missing required field `opt_level`".into()),
    }

    // 4. black_box (must be boolean true)
    let black_box_val = root
        .get("black_box")
        .or_else(|| root.get("harness").and_then(|h| h.get("black_box")))
        .or_else(|| root.get("meta").and_then(|m| m.get("black_box")));
    let black_box = black_box_val.and_then(|v| v.as_bool());
    match black_box {
        Some(true) => {}
        Some(false) => failures.push("anti-theater violation: `black_box` is false".into()),
        None => {
            if black_box_val.is_some() {
                failures.push("anti-theater violation: `black_box` must be boolean `true`".into());
            } else {
                failures.push("missing required field `black_box: true`".into());
            }
        }
    }

    // 5. p50 (or ms_per_frame) required, finite, non-negative.
    let p50_ns = find_number(&root, &["p50_ns"])
        .or_else(|| find_nested_number(&root, "latency", &["p50_ns"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p50_ns"]));
    let p50_us = find_number(&root, &["p50_us"])
        .or_else(|| find_nested_number(&root, "latency", &["p50_us"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p50_us"]));
    let p50_ms = find_number(&root, &["p50_ms"])
        .or_else(|| find_nested_number(&root, "latency", &["p50_ms"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p50_ms"]));
    let p50_raw = find_number(&root, &["p50"])
        .or_else(|| find_nested_number(&root, "latency", &["p50"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p50"]));
    let ms_per_frame = find_number(&root, &["ms_per_frame"])
        .or_else(|| find_nested_number(&root, "frame", &["ms_per_frame"]))
        .or_else(|| find_nested_number(&root, "metrics", &["ms_per_frame"]));

    let p50_display = if let Some(v) = p50_ns {
        if v < 0.0 {
            failures.push("`p50_ns` must be non-negative".into());
        }
        Some(format!("{v:.2} ns"))
    } else if let Some(v) = p50_us {
        if v < 0.0 {
            failures.push("`p50_us` must be non-negative".into());
        }
        Some(format!("{v:.2} us"))
    } else if let Some(v) = p50_ms {
        if v < 0.0 {
            failures.push("`p50_ms` must be non-negative".into());
        }
        Some(format!("{v:.3} ms"))
    } else if let Some(v) = p50_raw {
        if v < 0.0 {
            failures.push("`p50` must be non-negative".into());
        }
        Some(format!("{v:.2}"))
    } else if let Some(v) = ms_per_frame {
        if v < 0.0 {
            failures.push("`ms_per_frame` must be non-negative".into());
        }
        Some(format!("{v:.3} ms/frame"))
    } else {
        failures.push("missing required metric `p50` (or `ms_per_frame`)".into());
        None
    };

    // 6. Optional numeric metrics & kill criteria (strictly unit-suffixed p99!).
    let p99_ns = find_number(&root, &["p99_ns"])
        .or_else(|| find_nested_number(&root, "latency", &["p99_ns"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p99_ns"]))
        .or_else(|| {
            find_number(&root, &["p99_us"])
                .or_else(|| find_nested_number(&root, "latency", &["p99_us"]))
                .or_else(|| find_nested_number(&root, "metrics", &["p99_us"]))
                .map(|v| v * 1_000.0)
        })
        .or_else(|| {
            find_number(&root, &["p99_ms"])
                .or_else(|| find_nested_number(&root, "latency", &["p99_ms"]))
                .or_else(|| find_nested_number(&root, "metrics", &["p99_ms"]))
                .map(|v| v * 1_000_000.0)
        });
    let has_bare_p99 = find_number(&root, &["p99"])
        .or_else(|| find_nested_number(&root, "latency", &["p99"]))
        .or_else(|| find_nested_number(&root, "metrics", &["p99"]))
        .is_some();
    if p99_ns.is_none() && has_bare_p99 && criteria.max_p99_ns.is_none() {
        warnings.push(
            "AMBIGUOUS_UNIT: bare `p99` ignored; use unit-suffixed `p99_ns`, `p99_us`, or `p99_ms`"
                .into(),
        );
    }

    let psnr_db = find_number(&root, &["psnr_db", "psnr"])
        .or_else(|| find_nested_number(&root, "quality", &["psnr_db", "psnr"]))
        .or_else(|| find_nested_number(&root, "metrics", &["psnr_db", "psnr"]));

    let energy_mj_raw = find_number(&root, &["energy_mj"])
        .or_else(|| find_nested_number(&root, "energy", &["energy_mj", "mj"]))
        .or_else(|| find_nested_number(&root, "metrics", &["energy_mj"]));
    let energy_uj = find_number(&root, &["energy_uj"])
        .or_else(|| find_nested_number(&root, "energy", &["energy_uj", "uj"]))
        .or_else(|| find_nested_number(&root, "metrics", &["energy_uj"]));
    let energy_mj = energy_mj_raw.or_else(|| energy_uj.map(|u| u / 1_000.0));

    let j_per_token = find_number(&root, &["j_per_token"])
        .or_else(|| find_nested_number(&root, "energy", &["j_per_token"]))
        .or_else(|| find_nested_number(&root, "metrics", &["j_per_token"]));
    let mj_per_token = find_number(&root, &["mj_per_token"])
        .or_else(|| find_nested_number(&root, "energy", &["mj_per_token"]))
        .or_else(|| find_nested_number(&root, "metrics", &["mj_per_token"]))
        .or_else(|| j_per_token.map(|j| j * 1_000.0));

    if let Some(v) = p99_ns {
        if v < 0.0 {
            failures.push("`p99_ns` must be non-negative".into());
        }
    }
    if let Some(v) = energy_mj_raw {
        if v < 0.0 {
            failures.push("`energy_mj` must be non-negative".into());
        }
    }
    if let Some(v) = energy_uj {
        if v < 0.0 {
            failures.push("`energy_uj` must be non-negative".into());
        }
    }
    if let Some(v) = j_per_token {
        if v < 0.0 {
            failures.push("`j_per_token` must be non-negative".into());
        }
    }
    if let Some(v) = mj_per_token {
        if v < 0.0 {
            failures.push("`mj_per_token` must be non-negative".into());
        }
    }

    // 150% Gold: direct `surprise_per_mj`, or derived from `surprise` / positive `energy_mj`.
    let surprise_raw = find_number(&root, &["surprise", "surprise_delta", "surprise_reduction"])
        .or_else(|| {
            find_nested_number(
                &root,
                "metrics",
                &["surprise", "surprise_delta", "surprise_reduction"],
            )
        })
        .or_else(|| {
            find_nested_number(
                &root,
                "soma",
                &["surprise", "surprise_delta", "surprise_reduction"],
            )
        })
        .or_else(|| {
            find_number(&root, &["surprise_q16"])
                .or_else(|| find_nested_number(&root, "metrics", &["surprise_q16"]))
                .or_else(|| find_nested_number(&root, "soma", &["surprise_q16"]))
                .map(|q| q / 65_536.0)
        });
    if let Some(s) = surprise_raw {
        if s < 0.0 {
            failures.push("`surprise` must be non-negative".into());
        }
    }

    let direct_surprise_per_mj = find_number(&root, &["surprise_per_mj"])
        .or_else(|| find_nested_number(&root, "metrics", &["surprise_per_mj"]))
        .or_else(|| find_nested_number(&root, "efficiency", &["surprise_per_mj"]))
        .or_else(|| find_nested_number(&root, "soma", &["surprise_per_mj"]))
        .or_else(|| find_nested_number(&root, "jepa", &["surprise_per_mj"]));
    let surprise_per_mj = direct_surprise_per_mj.or_else(|| match (surprise_raw, energy_mj) {
        (Some(s), Some(e)) if s >= 0.0 && e > 0.0 => {
            let ratio = s / e;
            ratio.is_finite().then_some(ratio)
        }
        _ => None,
    });
    if let Some(v) = direct_surprise_per_mj {
        if v < 0.0 {
            failures.push("`surprise_per_mj` must be non-negative".into());
        }
    }

    if let Some(limit) = criteria.max_p99_ns {
        match p99_ns {
            Some(v) if v < 0.0 => {}
            Some(v) if v > limit => failures.push(format!(
                "kill criterion FAIL: p99_ns={v:.2} > max_p99_ns={limit:.2}"
            )),
            Some(_) => {}
            None if has_bare_p99 => failures.push(
                "kill criterion FAIL: ambiguous unitless `p99` rejected for --max-p99-ns; use unit-suffixed `p99_ns`, `p99_us`, or `p99_ms`"
                    .into(),
            ),
            None => failures.push(format!(
                "kill criterion FAIL: --max-p99-ns={limit:.2} requested but report lacks unit-suffixed `p99_ns`/`p99_us`/`p99_ms`"
            )),
        }
    }

    if let Some(min_psnr) = criteria.min_psnr_db {
        match psnr_db {
            Some(v) if v < min_psnr => failures.push(format!(
                "kill criterion FAIL: psnr_db={v:.2} < min_psnr_db={min_psnr:.2}"
            )),
            Some(_) => {}
            None => failures.push(format!(
                "kill criterion FAIL: --min-psnr-db={min_psnr:.2} requested but report lacks `psnr_db`"
            )),
        }
    }

    if let Some(max_e) = criteria.max_energy_mj {
        match energy_mj {
            Some(v) if v < 0.0 => {}
            Some(v) if v > max_e => failures.push(format!(
                "kill criterion FAIL: energy_mj={v:.3} > max_energy_mj={max_e:.3}"
            )),
            Some(_) => {}
            None => failures.push(format!(
                "kill criterion FAIL: --max-energy-mj={max_e:.3} requested but report lacks `energy_mj`/`energy_uj`"
            )),
        }
    }

    if let Some(min_spm) = criteria.min_surprise_per_mj {
        match surprise_per_mj {
            Some(v) if v < 0.0 => failures.push("`surprise_per_mj` must be non-negative".into()),
            Some(v) if v < min_spm => failures.push(format!(
                "kill criterion FAIL: surprise_per_mj={v:.4} < min_surprise_per_mj={min_spm:.4}"
            )),
            Some(_) => {}
            None => failures.push(format!(
                "kill criterion FAIL: --min-surprise-per-mj={min_spm:.4} requested but report lacks `surprise_per_mj` (or `surprise` + positive `energy_mj`/`energy_uj`)"
            )),
        }
    }

    let passed = failures.is_empty();
    let target_verified = passed && !host_prototype_only && report_target.is_some();

    Ok(ReportCheck {
        name,
        passed,
        host_arch,
        target_arch: report_target,
        host_prototype_only,
        target_verified,
        opt_level,
        black_box,
        p50_display,
        p99_ns,
        ms_per_frame,
        psnr_db,
        energy_mj,
        energy_uj,
        j_per_token,
        mj_per_token,
        surprise_per_mj,
        warnings,
        failures,
    })
}

pub fn format_text(r: &ReportCheck) -> String {
    let status = if r.passed {
        if r.warnings.is_empty() {
            "PASS"
        } else {
            "PASS (WARN)"
        }
    } else {
        "FAIL"
    };
    let mut out = String::new();
    out.push_str("+------------------+------------------------------------+\n");
    out.push_str(&format!("| {:<16} | {:<34} |\n", "BENCHMARK", trunc(&r.name, 34)));
    out.push_str("+------------------+------------------------------------+\n");
    out.push_str(&format!("| {:<16} | {:<34} |\n", "status", status));
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "host_arch",
        r.host_arch.as_deref().unwrap_or("<missing>")
    ));
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "target_arch",
        r.target_arch.as_deref().unwrap_or("<unspecified>")
    ));
    if r.host_prototype_only {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "host_proto_only", "true"));
    }
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "target_verified",
        if r.target_verified { "true" } else { "false" }
    ));
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "opt_level",
        r.opt_level.as_deref().unwrap_or("<missing>")
    ));
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "black_box",
        match r.black_box {
            Some(true) => "true",
            Some(false) => "false",
            None => "<missing>",
        }
    ));
    out.push_str(&format!(
        "| {:<16} | {:<34} |\n",
        "p50 / frame",
        r.p50_display.as_deref().unwrap_or("<missing>")
    ));
    if let Some(v) = r.p99_ns {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "p99_ns", format!("{v:.2}")));
    }
    if let Some(v) = r.psnr_db {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "psnr_db", format!("{v:.2}")));
    }
    if let Some(v) = r.energy_mj {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "energy_mj", format!("{v:.3}")));
    }
    if let Some(v) = r.energy_uj {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "energy_uj", format!("{v:.2}")));
    }
    if let Some(v) = r.j_per_token {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "j_per_token", format!("{v:.6}")));
    }
    if let Some(v) = r.mj_per_token {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "mj_per_token", format!("{v:.4}")));
    }
    if let Some(v) = r.surprise_per_mj {
        out.push_str(&format!("| {:<16} | {:<34} |\n", "surprise_per_mj", format!("{v:.4}")));
    }
    out.push_str("+------------------+------------------------------------+\n");
    for w in &r.warnings {
        out.push_str(&format!("WARN: {w}\n"));
    }
    for f in &r.failures {
        out.push_str(&format!("FAIL: {f}\n"));
    }
    out
}

pub fn format_json(r: &ReportCheck) -> String {
    let warnings: Vec<String> = r.warnings.iter().map(|s| json::quote(s)).collect();
    let failures: Vec<String> = r.failures.iter().map(|s| json::quote(s)).collect();
    let opt_str = |o: &Option<String>| match o {
        Some(s) => json::quote(s),
        None => "null".into(),
    };
    let opt_num = |o: Option<f64>| match o {
        Some(v) => format!("{v}"),
        None => "null".into(),
    };
    let opt_bool = |o: Option<bool>| match o {
        Some(b) => b.to_string(),
        None => "null".into(),
    };
    format!(
        "{{\"name\":{},\"passed\":{},\"host_arch\":{},\"target_arch\":{},\"host_prototype_only\":{},\"target_verified\":{},\"opt_level\":{},\"black_box\":{},\"p50\":{},\"p99_ns\":{},\"ms_per_frame\":{},\"psnr_db\":{},\"energy_mj\":{},\"energy_uj\":{},\"j_per_token\":{},\"mj_per_token\":{},\"surprise_per_mj\":{},\"warnings\":[{}],\"failures\":[{}]}}",
        json::quote(&r.name),
        r.passed,
        opt_str(&r.host_arch),
        opt_str(&r.target_arch),
        r.host_prototype_only,
        r.target_verified,
        opt_str(&r.opt_level),
        opt_bool(r.black_box),
        opt_str(&r.p50_display),
        opt_num(r.p99_ns),
        opt_num(r.ms_per_frame),
        opt_num(r.psnr_db),
        opt_num(r.energy_mj),
        opt_num(r.energy_uj),
        opt_num(r.j_per_token),
        opt_num(r.mj_per_token),
        opt_num(r.surprise_per_mj),
        warnings.join(","),
        failures.join(","),
    )
}

fn normalize_arch(s: &str) -> String {
    match s.trim().to_ascii_lowercase().as_str() {
        "arm64" | "aarch64" => "aarch64".into(),
        "amd64" | "x64" | "x86_64" => "x86_64".into(),
        other => other.into(),
    }
}

fn find_string(root: &Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(s) = root.get(k).and_then(|v| v.as_str()) {
            return Some(s.to_string());
        }
    }
    None
}

fn find_nested_string(root: &Value, container: &str, keys: &[&str]) -> Option<String> {
    let sub = root.get(container)?;
    find_string(sub, keys)
}

fn find_number(root: &Value, keys: &[&str]) -> Option<f64> {
    for k in keys {
        if let Some(n) = root.get(k).and_then(|v| v.as_f64()) {
            return Some(n);
        }
    }
    None
}

fn find_nested_number(root: &Value, container: &str, keys: &[&str]) -> Option<f64> {
    let sub = root.get(container)?;
    find_number(sub, keys)
}

fn find_opt_level(root: &Value) -> Option<String> {
    let candidates = [
        root.get("opt_level"),
        root.get("env").and_then(|v| v.get("opt_level")),
        root.get("environment").and_then(|v| v.get("opt_level")),
        root.get("build").and_then(|v| v.get("opt_level")),
    ];
    for val in candidates.into_iter().flatten() {
        match val {
            Value::String(s) => return Some(s.clone()),
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    return Some(u.to_string());
                }
                return Some(n.raw().to_string());
            }
            _ => {}
        }
    }
    None
}

fn trunc(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}
