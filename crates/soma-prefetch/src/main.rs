//! CLI for Bet O1: `soma-prefetch`.
//!
//! Subcommands:
//! - `soma-prefetch bench` — runs deterministic synthetic trace falsification across 3 regimes
//!   (explicitly labeled `host_trace_replay_only: true`, NOT live NVMe hardware).
//! - `soma-prefetch train --trace <file> --out <oracle.bin>` — trains a 4 KiB oracle from an
//!   extent ID trace (one decimal or `0x`-hex `u32` per line).
//! - `soma-prefetch eval --oracle <oracle.bin> --trace <file>` — evaluates a persisted 4 KiB
//!   oracle against a trace file.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use soma_prefetch::synthetic::{
    boot_launch_trace, interleaved_multi_app_trace, parse_trace_text, uniform_random_trace,
};
use soma_prefetch::{
    replay_trace, PrefetchOracle4K, ORACLE_SIZE_BYTES, SIM_DEMAND_FAULT_US, SIM_PREFETCH_HIT_US,
};

fn print_usage() {
    eprintln!(
        "Usage:
  soma-prefetch bench
  soma-prefetch train --trace <file> --out <oracle.bin>
  soma-prefetch eval  --oracle <oracle.bin> --trace <file>"
    );
}

fn flag_value(args: &[String], flag: &str) -> Result<String, String> {
    let pos = args
        .iter()
        .position(|a| a == flag)
        .ok_or_else(|| format!("missing required flag {flag}"))?;
    args.get(pos + 1)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

const MAX_TRACE_FILE_BYTES: u64 = 64 * 1024 * 1024;

fn load_trace(path: &str) -> Result<Vec<u32>, String> {
    use std::io::{BufRead, BufReader};
    let meta = fs::symlink_metadata(path).map_err(|e| format!("failed to stat {path}: {e}"))?;
    if !meta.file_type().is_file() {
        return Err(format!("trace path {path} must be a regular non-symlink file"));
    }
    if meta.len() > MAX_TRACE_FILE_BYTES {
        return Err(format!(
            "trace file {path} is {} bytes (exceeds cap of {MAX_TRACE_FILE_BYTES})",
            meta.len()
        ));
    }
    let file = fs::File::open(path).map_err(|e| format!("failed to open {path}: {e}"))?;
    let mut reader = BufReader::new(file);
    let mut buf = String::new();
    let mut out = Vec::new();
    loop {
        buf.clear();
        let n = reader
            .read_line(&mut buf)
            .map_err(|e| format!("failed reading {path}: {e}"))?;
        if n == 0 {
            break;
        }
        out.extend(parse_trace_text(&buf)?);
    }
    Ok(out)
}

fn load_oracle(path: &str) -> Result<PrefetchOracle4K, String> {
    let meta = fs::symlink_metadata(path).map_err(|e| format!("failed to stat {path}: {e}"))?;
    if !meta.file_type().is_file() {
        return Err(format!("oracle path {path} must be a regular non-symlink file"));
    }
    if meta.len() != ORACLE_SIZE_BYTES as u64 {
        return Err(format!(
            "oracle file {path} has size {} bytes (expected exactly {ORACLE_SIZE_BYTES})",
            meta.len()
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let arr: &[u8; ORACLE_SIZE_BYTES] = bytes.as_slice().try_into().map_err(|_| {
        format!(
            "oracle file {path} has size {} bytes (expected exactly {ORACLE_SIZE_BYTES})",
            bytes.len()
        )
    })?;
    PrefetchOracle4K::from_bytes(arr).map_err(|e| format!("invalid oracle {path}: {e:?}"))
}

fn print_regime(name: &str, m: &soma_prefetch::ReplayMetrics, stats: &soma_prefetch::OracleStats) {
    println!(
        "  {:<28} reads={:<6} issued={:<6} used={:<6} wasted={:<6} hit={:>5.1}% waste={:>5.1}% speedup={:>4.2}x backoff_steps={:<5} min_conf={} lvl={}",
        name,
        m.demand_reads,
        m.prefetch_issued,
        m.prefetch_used,
        m.prefetch_wasted,
        m.hit_pct(),
        m.waste_pct(),
        m.speedup(),
        m.backed_off_steps,
        stats.min_conf,
        stats.backoff_level,
    );
}

fn cmd_bench() -> Result<(), String> {
    println!("soma-prefetch O1 synthetic trace replay (host_trace_replay_only: true)");
    println!(
        "model: {} B oracle | demand_fault={} us | prefetch_hit={} us | NOT live NVMe hardware",
        ORACLE_SIZE_BYTES, SIM_DEMAND_FAULT_US, SIM_PREFETCH_HIT_US
    );

    // Regime 1: Repeatable boot / app-launch extent trace (warmup 3 runs, eval 5 runs).
    let mut o1 = PrefetchOracle4K::new();
    let boot_train = boot_launch_trace(3);
    let boot_eval = boot_launch_trace(5);
    let _ = replay_trace(&mut o1, &boot_train, true);
    let m1 = replay_trace(&mut o1, &boot_eval, true);
    print_regime("1. boot_launch_replay", &m1, &o1.stats());

    // Regime 2: Interleaved multi-app launch trace (warmup 3 rounds, eval 5 rounds).
    let mut o2 = PrefetchOracle4K::new();
    let multi_train = interleaved_multi_app_trace(3);
    let multi_eval = interleaved_multi_app_trace(5);
    let _ = replay_trace(&mut o2, &multi_train, true);
    let m2 = replay_trace(&mut o2, &multi_eval, true);
    print_regime("2. interleaved_multi_app", &m2, &o2.stats());

    // Regime 3: Uniform-random negative control (no predictable structure).
    let mut o3 = PrefetchOracle4K::new();
    let rand_trace = uniform_random_trace(4096, 64);
    let m3 = replay_trace(&mut o3, &rand_trace, true);
    print_regime("3. uniform_random_control", &m3, &o3.stats());

    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let trace_path = flag_value(args, "--trace")?;
    let out_path = flag_value(args, "--out")?;
    let trace = load_trace(&trace_path)?;
    if trace.len() < 2 {
        return Err("trace must contain at least 2 extent IDs".to_string());
    }

    let mut oracle = PrefetchOracle4K::new();
    let metrics = replay_trace(&mut oracle, &trace, true);
    let raw = oracle.to_bytes();
    fs::write(&out_path, raw).map_err(|e| format!("failed to write {out_path}: {e}"))?;

    let stats = oracle.stats();
    println!(
        "trained {out_path} ({} B, occupied={}/{}, reads={}, hit={:.1}%, waste={:.1}%, speedup={:.2}x, min_conf={}, backoff_lvl={})",
        raw.len(),
        stats.occupied_buckets,
        soma_prefetch::NUM_BUCKETS,
        metrics.demand_reads,
        metrics.hit_pct(),
        metrics.waste_pct(),
        metrics.speedup(),
        stats.min_conf,
        stats.backoff_level,
    );
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let oracle_path = flag_value(args, "--oracle")?;
    let trace_path = flag_value(args, "--trace")?;
    let mut oracle = load_oracle(&oracle_path)?;
    let trace = load_trace(&trace_path)?;
    if trace.len() < 2 {
        return Err("trace must contain at least 2 extent IDs".to_string());
    }

    let metrics = replay_trace(&mut oracle, &trace, false);
    let stats = oracle.stats();
    println!(
        "eval {oracle_path} on {trace_path} (host_trace_replay_only: true): reads={} issued={} used={} wasted={} hit={:.1}% waste={:.1}% speedup={:.2}x backoff_steps={} min_conf={} lvl={}",
        metrics.demand_reads,
        metrics.prefetch_issued,
        metrics.prefetch_used,
        metrics.prefetch_wasted,
        metrics.hit_pct(),
        metrics.waste_pct(),
        metrics.speedup(),
        metrics.backed_off_steps,
        stats.min_conf,
        stats.backoff_level,
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => cmd_bench(),
        Some("train") => cmd_train(&args[1..]),
        Some("eval") => cmd_eval(&args[1..]),
        _ => {
            print_usage();
            Err("expected subcommand: bench | train | eval".to_string())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
