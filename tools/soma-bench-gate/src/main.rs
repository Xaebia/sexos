// SPDX-License-Identifier: Apache-2.0 OR MIT
//! CLI entry point for `soma-bench-gate`.

#![forbid(unsafe_code)]

use soma_bench_gate::{abi_parity, firewall, report, run_self_tests};
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "check-report" => cmd_check_report(&args[1..]),
        "check-ip-firewall" => cmd_check_ip_firewall(&args[1..]),
        "check-abi-parity" => cmd_check_abi_parity(&args[1..]),
        "self-test" => {
            let n = run_self_tests()?;
            println!("SELF-TEST PASS: {n} checks passed");
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!("unknown subcommand `{other}` (run with --help)")),
    }
}

fn cmd_check_report(args: &[String]) -> Result<ExitCode, String> {
    let mut path: Option<PathBuf> = None;
    let mut criteria = report::ReportCriteria::default();
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--require-target" => {
                i += 1;
                criteria.require_target = Some(need_val(args, i, "--require-target")?.to_string());
            }
            "--max-p99-ns" => {
                i += 1;
                criteria.max_p99_ns = Some(parse_finite(need_val(args, i, "--max-p99-ns")?, "--max-p99-ns")?);
            }
            "--min-psnr-db" => {
                i += 1;
                criteria.min_psnr_db = Some(parse_finite(need_val(args, i, "--min-psnr-db")?, "--min-psnr-db")?);
            }
            "--max-energy-mj" => {
                i += 1;
                criteria.max_energy_mj = Some(parse_finite(need_val(args, i, "--max-energy-mj")?, "--max-energy-mj")?);
            }
            "--min-surprise-per-mj" => {
                i += 1;
                criteria.min_surprise_per_mj = Some(parse_finite(
                    need_val(args, i, "--min-surprise-per-mj")?,
                    "--min-surprise-per-mj",
                )?);
            }
            "--json" => json_out = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag `{flag}`")),
            val => {
                if path.is_some() {
                    return Err(format!("unexpected extra positional argument `{val}`"));
                }
                path = Some(PathBuf::from(val));
            }
        }
        i += 1;
    }

    let report_path = path.ok_or_else(|| "missing <path.json> argument for check-report".to_string())?;
    let res = report::check_report_file(&report_path, &criteria)?;
    if json_out {
        println!("{}", report::format_json(&res));
    } else {
        print!("{}", report::format_text(&res));
    }
    Ok(if res.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn cmd_check_ip_firewall(args: &[String]) -> Result<ExitCode, String> {
    let mut ursula: Option<PathBuf> = None;
    let mut pms: Option<PathBuf> = None;
    let mut scope = firewall::ScanScope::All;
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ursula" => {
                i += 1;
                ursula = Some(PathBuf::from(need_val(args, i, "--ursula")?));
            }
            "--pms" => {
                i += 1;
                pms = Some(PathBuf::from(need_val(args, i, "--pms")?));
            }
            "--scope" => {
                i += 1;
                scope = firewall::ScanScope::parse(need_val(args, i, "--scope")?)?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let u = ursula.ok_or_else(|| "missing --ursula <dir>".to_string())?;
    let p = pms.ok_or_else(|| "missing --pms <dir>".to_string())?;
    let res = firewall::check_firewall_with_scope(&u, &p, scope)?;
    if json_out {
        println!("{}", firewall::format_json(&res));
    } else {
        print!("{}", firewall::format_text(&res));
    }
    Ok(if res.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn cmd_check_abi_parity(args: &[String]) -> Result<ExitCode, String> {
    let mut abi_crate: Option<PathBuf> = None;
    let mut rust_abi: Option<PathBuf> = None;
    let mut c_header: Option<PathBuf> = None;
    let mut kernel_advisory: Option<PathBuf> = None;
    let mut extra_mirrors: Vec<PathBuf> = Vec::new();
    let mut skip_kernel = false;
    let mut skip_missing_mirrors = false;
    let mut strict_mirrors = false;
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--abi-crate" => {
                i += 1;
                abi_crate = Some(PathBuf::from(need_val(args, i, "--abi-crate")?));
            }
            "--rust-abi" => {
                i += 1;
                rust_abi = Some(PathBuf::from(need_val(args, i, "--rust-abi")?));
            }
            "--c-header" => {
                i += 1;
                c_header = Some(PathBuf::from(need_val(args, i, "--c-header")?));
            }
            "--kernel-advisory" => {
                i += 1;
                kernel_advisory = Some(PathBuf::from(need_val(args, i, "--kernel-advisory")?));
            }
            "--extra-mirror" => {
                i += 1;
                extra_mirrors.push(PathBuf::from(need_val(args, i, "--extra-mirror")?));
            }
            "--skip-kernel-advisory" => skip_kernel = true,
            "--skip-missing-mirrors" => skip_missing_mirrors = true,
            "--strict-mirrors" => strict_mirrors = true,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    if let Some(dir) = abi_crate {
        if rust_abi.is_none() {
            rust_abi = Some(dir.join("src/lib.rs"));
        }
        if c_header.is_none() {
            c_header = Some(dir.join("include/sex_soma_abi.h"));
        }
    }

    let r = rust_abi
        .ok_or_else(|| "missing --rust-abi <path> (or --abi-crate <dir>)".to_string())?;
    let c = c_header
        .ok_or_else(|| "missing --c-header <path> (or --abi-crate <dir>)".to_string())?;
    let k = if skip_kernel {
        None
    } else if let Some(path) = kernel_advisory {
        Some(path)
    } else if skip_missing_mirrors {
        None
    } else {
        return Err(
            "missing --kernel-advisory <path> (or pass --skip-kernel-advisory)".to_string(),
        );
    };
    let mirror_refs: Vec<&std::path::Path> = extra_mirrors.iter().map(|p| p.as_path()).collect();

    let mut res = abi_parity::check_abi_parity_with_options(
        &r,
        &c,
        k.as_deref(),
        &mirror_refs,
        skip_missing_mirrors,
    )?;
    if strict_mirrors && !res.skipped_sources.is_empty() {
        res.passed = false;
        res.mismatches.push(format!(
            "--strict-mirrors: {} mirror source(s) skipped",
            res.skipped_sources.len()
        ));
    }
    if json_out {
        println!("{}", abi_parity::format_json(&res));
    } else {
        print!("{}", abi_parity::format_text(&res));
    }
    Ok(if res.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn need_val<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str, String> {
    args.get(idx)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_finite(s: &str, flag: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("invalid float `{s}` for {flag}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite value `{s}` for {flag}"));
    }
    Ok(v)
}

fn print_usage() {
    println!(
        "\
soma-bench-gate — zero-dependency SexOS/Soma anti-theater, IP-firewall & ABI-parity gate

USAGE:
  soma-bench-gate check-report <path.json> [--require-target <arch>] [--max-p99-ns <N>] [--min-psnr-db <F>] [--max-energy-mj <F>] [--min-surprise-per-mj <F>] [--json]
  soma-bench-gate check-ip-firewall --ursula <dir> --pms <dir> [--scope runtime|all] [--json]
  soma-bench-gate check-abi-parity [--abi-crate <dir>] [--rust-abi <path> --c-header <path>] [--kernel-advisory <path> | --skip-kernel-advisory] [--skip-missing-mirrors] [--strict-mirrors] [--extra-mirror <path>]... [--json]
  soma-bench-gate self-test

NOTES:
  --skip-missing-mirrors returns exit 0 (PARTIAL pass) when skipped > 0.
  --strict-mirrors fails (exit 1) whenever any mirror source is skipped (skipped > 0).

EXIT CODES:
  0  PASS (or PARTIAL pass with --skip-missing-mirrors when --strict-mirrors is not set)
  1  Gate FAIL (anti-theater, kill criterion, IP leak, read error, or ABI mismatch)
  2  CLI, I/O, or malformed input error"
    );
}
