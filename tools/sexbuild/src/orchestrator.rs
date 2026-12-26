// SPDX-License-Identifier: GPL-3.0-only
//! Host CLI commands backed by `crates/sex-build`:
//! - `sexbuild plan <spec>`
//! - `sexbuild hash <dir>`
//! - `sexbuild scan <elf-or-bin>...`
//! - `sexbuild cache-stats [--cache-dir DIR]`
//! - `sexbuild bench-dag [--p-cores N] [--e-cores N]`

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;

use sex_build::cache::{
    compute_merkle_root, BuildCache, CachePolicy, CacheTelemetry, Digest, MerkleEntry, Sha256,
};
use sex_build::dag::{sexos_80_crate_graph, SchedulePlan, SchedulePolicy, SchedulerConfig};
use sex_build::scan::{scan_elf_or_raw, ScanVerdict};
use sex_build::spec::parse_build_spec;

/// Result of parallel Merkle directory hashing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirHashReport {
    pub root: Digest,
    pub file_count: usize,
    pub total_bytes: u64,
    pub worker_threads: usize,
}

/// Result of benchmarking the 80-crate SexOS DAG under multiple schedulers.
#[derive(Clone, Debug)]
pub struct BenchDagReport {
    pub crate_count: usize,
    pub p_cores: usize,
    pub e_cores: usize,
    pub sequential_ms: u64,
    pub fifo_nopipe: SchedulePlan,
    pub fifo_pipelined: SchedulePlan,
    pub critical_path_pipelined: SchedulePlan,
}

impl BenchDagReport {
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "SexOS {}-Crate DAG Benchmark ({} P-cores + {} E-cores = {} cores)",
            self.crate_count,
            self.p_cores,
            self.e_cores,
            self.p_cores + self.e_cores
        );
        let _ = writeln!(out, "================================================================================");
        let _ = writeln!(
            out,
            "{:<34} {:>10} {:>10} {:>10} {:>10}",
            "Scheduler Mode", "Makespan", "vs Seq", "vs FIFO", "P/E Util"
        );
        let _ = writeln!(out, "--------------------------------------------------------------------------------");

        let seq = self.sequential_ms as f64;
        let fifo_base = self.fifo_nopipe.makespan_ms as f64;

        let _ = writeln!(
            out,
            "{:<34} {:>8}ms {:>9.2}x {:>9.2}x {:>10}",
            "1. Sequential (1 core)",
            self.sequential_ms,
            1.0,
            fifo_base / seq.max(1.0),
            "100% / --"
        );

        let rows: [(&str, &SchedulePlan); 3] = [
            ("2. Greedy FIFO (no .rmeta pipe)", &self.fifo_nopipe),
            ("3. Greedy FIFO (+ .rmeta pipe)", &self.fifo_pipelined),
            (
                "4. Critical-Path (+ .rmeta + Pin)",
                &self.critical_path_pipelined,
            ),
        ];

        for (label, plan) in rows {
            let vs_seq = seq / (plan.makespan_ms.max(1) as f64);
            let vs_fifo = plan.speedup_vs(&self.fifo_nopipe);
            let util = format!(
                "{:>2.0}% / {:>2.0}%",
                plan.p_core_utilization_pct(),
                plan.e_core_utilization_pct()
            );
            let _ = writeln!(
                out,
                "{:<34} {:>8}ms {:>9.2}x {:>9.2}x {:>10}",
                label, plan.makespan_ms, vs_seq, vs_fifo, util
            );
        }

        let _ = writeln!(out, "================================================================================");
        let _ = writeln!(
            out,
            "Theoretical critical-path floor: {}ms | Total CPU work: {}ms | Parallelism: {:.2}x",
            self.critical_path_pipelined.critical_path_ms,
            self.critical_path_pipelined.total_cpu_ms,
            self.critical_path_pipelined.parallelism()
        );
        let chain_preview: Vec<&str> = self
            .critical_path_pipelined
            .critical_path_chain
            .iter()
            .take(8)
            .map(|s| s.as_str())
            .collect();
        let _ = writeln!(out, "Critical path: {}", chain_preview.join(" -> "));
        out
    }
}

/// Runs `sexbuild plan <spec>` and returns a formatted critical-path wave report.
pub fn run_plan(
    spec_path: &Path,
    p_cores: usize,
    e_cores: usize,
    rmeta_pipelining: bool,
) -> Result<String, String> {
    let raw = fs::read_to_string(spec_path)
        .map_err(|e| format!("failed to read spec {}: {e}", spec_path.display()))?;
    let spec = parse_build_spec(&raw).map_err(|e| e.to_string())?;
    let graph = spec.to_build_graph();
    graph.validate().map_err(|e| e.to_string())?;

    let cp_cfg = SchedulerConfig {
        p_cores,
        e_cores,
        rmeta_pipelining,
        policy: SchedulePolicy::CriticalPath,
        ..Default::default()
    };
    let fifo_cfg = SchedulerConfig {
        p_cores,
        e_cores,
        rmeta_pipelining: false,
        policy: SchedulePolicy::Fifo,
        ..Default::default()
    };

    let cp_plan = graph.schedule(&cp_cfg).map_err(|e| e.to_string())?;
    let fifo_plan = graph.schedule(&fifo_cfg).map_err(|e| e.to_string())?;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "SexOS Build Plan: {} (spec v{}, {} stages, {} allowed crates)",
        spec_path.display(),
        spec.version,
        spec.stages.len(),
        spec.allowed_crates.len()
    );

    let by_target = spec.stage_counts_by_target();
    let target_summary: Vec<String> = by_target
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let by_profile = spec.stage_counts_by_profile();
    let profile_summary: Vec<String> = by_profile
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let _ = writeln!(out, "  Targets : {}", target_summary.join(", "));
    let _ = writeln!(out, "  Profiles: {}", profile_summary.join(", "));
    let _ = writeln!(
        out,
        "  Cores   : {} P-cores + {} E-cores | .rmeta pipelining: {}",
        p_cores, e_cores, rmeta_pipelining
    );
    let _ = writeln!(
        out,
        "  Makespan: {}ms (Critical-Path) vs {}ms (FIFO non-pipelined) -> {:.2}x speedup",
        cp_plan.makespan_ms,
        fifo_plan.makespan_ms,
        cp_plan.speedup_vs(&fifo_plan)
    );
    let _ = writeln!(
        out,
        "  CPU Work: {}ms | Effective parallelism: {:.2}x | P-core util: {:.1}% | E-core util: {:.1}%",
        cp_plan.total_cpu_ms,
        cp_plan.parallelism(),
        cp_plan.p_core_utilization_pct(),
        cp_plan.e_core_utilization_pct()
    );
    let _ = writeln!(out, "\nDAG Waves ({} total):", cp_plan.waves.len());
    for w in &cp_plan.waves {
        let _ = writeln!(
            out,
            "  Wave {:>2}: {:>3} tasks | {:>6}ms..{:>6}ms | cpu={:>7}ms | top: {}",
            w.wave_index,
            w.task_count,
            w.start_ms,
            w.end_ms,
            w.total_cpu_ms,
            w.top_crates.join(", ")
        );
    }
    let _ = writeln!(
        out,
        "\nCritical Path ({}ms): {}",
        cp_plan.critical_path_ms,
        cp_plan.critical_path_chain.join(" -> ")
    );
    Ok(out)
}

/// Recursively collects regular files under `dir`, skipping `.git` and `target`.
fn collect_files(root: &Path, cur: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let entries = fs::read_dir(cur)
        .map_err(|e| format!("failed to read directory {}: {e}", cur.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error in {}: {e}", cur.display()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if file_name == ".git" || file_name == "target" {
            continue;
        }
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat failed for {}: {e}", path.display()))?;
        if meta.is_dir() {
            collect_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("strip_prefix failed: {e}"))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_str, path));
        }
    }
    Ok(())
}

/// Hashes all files under `dir` in parallel using `std::thread::scope` and
/// computes the canonical SHA-256 Merkle tree root via `sex_build::cache`.
pub fn hash_directory_parallel(dir: &Path) -> Result<DirHashReport, String> {
    let mut files = Vec::new();
    collect_files(dir, dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let worker_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(files.len().max(1));

    let results: Mutex<Vec<Result<(MerkleEntry, u64), String>>> =
        Mutex::new(Vec::with_capacity(files.len()));

    let chunk_size = files.len().div_ceil(worker_threads).max(1);
    thread::scope(|s| {
        for chunk in files.chunks(chunk_size) {
            let results_ref = &results;
            s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (rel, path) in chunk {
                    match fs::read(path) {
                        Ok(bytes) => {
                            let len = bytes.len() as u64;
                            let mut h = Sha256::new();
                            h.update(&bytes);
                            local.push(Ok((
                                MerkleEntry {
                                    path: rel.clone(),
                                    content_hash: h.finalize(),
                                },
                                len,
                            )));
                        }
                        Err(e) => {
                            local.push(Err(format!("failed to read {}: {e}", path.display())));
                        }
                    }
                }
                results_ref.lock().unwrap().extend(local);
            });
        }
    });

    let locked = results.into_inner().unwrap();
    let mut entries = Vec::with_capacity(locked.len());
    let mut total_bytes = 0u64;
    for item in locked {
        let (entry, len) = item?;
        entries.push(entry);
        total_bytes = total_bytes.saturating_add(len);
    }

    let root = compute_merkle_root(&entries);
    Ok(DirHashReport {
        root,
        file_count: entries.len(),
        total_bytes,
        worker_threads,
    })
}

/// Runs the pure-Rust SWAR 64-bit `WRPKRU`/`XRSTOR`/`XRSTORS` safety scanner on
/// one or more ELF64 or raw binary files. Returns `(formatted_report, all_clean)`.
pub fn run_scan(paths: &[PathBuf]) -> Result<(String, bool), String> {
    if paths.is_empty() {
        return Err("usage: sexbuild scan <elf-or-bin>...".to_string());
    }

    let mut out = String::new();
    let mut all_clean = true;

    for path in paths {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let verdict = scan_elf_or_raw(&data)
            .map_err(|e| format!("scan failed for {}: {e}", path.display()))?;

        match verdict {
            ScanVerdict::Clean {
                bytes_scanned,
                regions_scanned,
            } => {
                let _ = writeln!(
                    out,
                    "[CLEAN] {} ({} bytes across {} executable region(s))",
                    path.display(),
                    bytes_scanned,
                    regions_scanned
                );
            }
            ScanVerdict::Forbidden {
                bytes_scanned,
                regions_scanned,
                findings,
            } => {
                all_clean = false;
                let _ = writeln!(
                    out,
                    "[FORBIDDEN] {} ({} hit(s) in {} bytes across {} executable region(s))",
                    path.display(),
                    findings.len(),
                    bytes_scanned,
                    regions_scanned
                );
                for f in findings {
                    let _ = writeln!(
                        out,
                        "  {} region={} file_off={:#x} vaddr={:#x} bytes={:02x} {:02x} {:02x}",
                        f.instruction,
                        f.region,
                        f.file_offset,
                        f.virtual_address,
                        f.bytes[0],
                        f.bytes[1],
                        f.bytes[2]
                    );
                }
            }
        }
    }

    Ok((out, all_clean))
}

/// Loads and formats cache telemetry from `<cache_dir>/telemetry.txt`, or falls
/// back to an empty default `BuildCache` snapshot if no cache exists yet.
pub fn run_cache_stats(cache_dir: &Path) -> Result<String, String> {
    let manifest_path = cache_dir.join("telemetry.txt");
    let (tel, persisted) = if manifest_path.is_file() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
        let parsed = CacheTelemetry::from_manifest_string(&raw).ok_or_else(|| {
            format!(
                "invalid cache telemetry manifest at {}",
                manifest_path.display()
            )
        })?;
        (parsed, true)
    } else {
        (BuildCache::new(CachePolicy::default()).telemetry(), false)
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "SexOS Merkle CoW Build Cache ({})",
        if persisted {
            manifest_path.display().to_string()
        } else {
            format!("{} [uninitialized]", cache_dir.display())
        }
    );
    let _ = writeln!(out, "  Restore mode : {}", tel.restore_mode);
    let _ = writeln!(
        out,
        "  Lookups      : {} (hits={}, misses={}, hit_rate={:.2}%)",
        tel.lookups,
        tel.hits,
        tel.misses,
        tel.hit_rate_pct()
    );
    let _ = writeln!(
        out,
        "  Capacity     : {} entries | {} / {} bytes | evictions={}",
        tel.entries, tel.used_bytes, tel.max_bytes, tel.evictions
    );
    let _ = writeln!(
        out,
        "  Savings      : {}ms CPU saved | {} bytes restored zero-copy",
        tel.saved_cpu_ms, tel.restored_bytes
    );
    Ok(out)
}

/// Result of benchmarking the host compile pipeline (`sexbuild bench-compile`).
#[derive(Clone, Debug)]
pub struct CompileBenchReport {
    pub parallel_jobs: usize,
    pub merkle_files: usize,
    pub merkle_ms: u64,
    pub dag_seq_ms: u64,
    pub dag_parallel_ms: u64,
    pub cached_restore_ms: u64,
    pub compile_ms: u64,
}

impl CompileBenchReport {
    pub fn format_line(&self) -> String {
        let speedup_x100 = (self.dag_seq_ms * 100) / self.dag_parallel_ms.max(1);
        format!(
            "[sexbuild.compile] compile_ms={} merkle_ms={} merkle_files={} dag_seq_ms={} dag_parallel_ms={} cached_restore_ms={} speedup_x100={} parallel_jobs={}\n",
            self.compile_ms,
            self.merkle_ms,
            self.merkle_files,
            self.dag_seq_ms,
            self.dag_parallel_ms,
            self.cached_restore_ms,
            speedup_x100,
            self.parallel_jobs
        )
    }
}

/// Benchmarks the host compile pipeline: parallel SHA-256 Merkle source hashing,
/// critical-path + `.rmeta` pipelined DAG makespan, and `BuildCache` zero-copy lookup.
pub fn run_bench_compile(root: &Path, p_cores: usize, e_cores: usize) -> Result<CompileBenchReport, String> {
    use sex_build::cache::{sha256, ArtifactKey, CachePolicy, RestoreMode};
    use sex_build::dag::CompileStage;

    let t_total = std::time::Instant::now();
    let t_hash = std::time::Instant::now();
    let hash_target = if root.join("crates/sex-init").is_dir() {
        root.join("crates/sex-init")
    } else {
        root.to_path_buf()
    };
    let hashed = hash_directory_parallel(&hash_target)?;
    let merkle_ms = t_hash.elapsed().as_millis() as u64;

    let dag = run_bench_dag(p_cores, e_cores)?;

    let t_cache = std::time::Instant::now();
    let mut cache = BuildCache::new(CachePolicy {
        max_bytes: 64 * 1024 * 1024,
        max_entries: 128,
        restore_mode: RestoreMode::CoWReflink,
        allow_hardlink_fallback: true,
    });
    let key = ArtifactKey(hashed.root);
    cache.insert(key, "sex-init", CompileStage::Link, sha256(b"rlib"), 64 * 1024, 150);
    for _ in 0..64 {
        let _ = cache.lookup(&key);
    }
    let cached_restore_ms = t_cache.elapsed().as_millis() as u64;
    let compile_ms = (t_total.elapsed().as_millis() as u64).max(1);

    Ok(CompileBenchReport {
        parallel_jobs: p_cores + e_cores,
        merkle_files: hashed.file_count,
        merkle_ms,
        dag_seq_ms: dag.sequential_ms,
        dag_parallel_ms: dag.critical_path_pipelined.makespan_ms,
        cached_restore_ms,
        compile_ms,
    })
}

/// Runs the 80-crate SexOS DAG benchmark comparing Critical-Path + `.rmeta`
/// pipelining + core-pinning against greedy FIFO and sequential execution.
pub fn run_bench_dag(p_cores: usize, e_cores: usize) -> Result<BenchDagReport, String> {
    let g = sexos_80_crate_graph();
    let crate_count = g.len();

    let seq_cfg = SchedulerConfig {
        p_cores: 1,
        e_cores: 0,
        rmeta_pipelining: false,
        policy: SchedulePolicy::Fifo,
        ..Default::default()
    };
    let fifo_nopipe_cfg = SchedulerConfig {
        p_cores,
        e_cores,
        rmeta_pipelining: false,
        policy: SchedulePolicy::Fifo,
        ..Default::default()
    };
    let fifo_pipe_cfg = SchedulerConfig {
        p_cores,
        e_cores,
        rmeta_pipelining: true,
        policy: SchedulePolicy::Fifo,
        ..Default::default()
    };
    let cp_pipe_cfg = SchedulerConfig {
        p_cores,
        e_cores,
        rmeta_pipelining: true,
        policy: SchedulePolicy::CriticalPath,
        ..Default::default()
    };

    let seq = g.schedule(&seq_cfg).map_err(|e| e.to_string())?;
    let fifo_nopipe = g.schedule(&fifo_nopipe_cfg).map_err(|e| e.to_string())?;
    let fifo_pipelined = g.schedule(&fifo_pipe_cfg).map_err(|e| e.to_string())?;
    let critical_path_pipelined = g.schedule(&cp_pipe_cfg).map_err(|e| e.to_string())?;

    Ok(BenchDagReport {
        crate_count,
        p_cores,
        e_cores,
        sequential_ms: seq.makespan_ms,
        fifo_nopipe,
        fifo_pipelined,
        critical_path_pipelined,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_build::cache::{sha256, ArtifactKey, RestoreMode};
    use sex_build::dag::CompileStage;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn plan_parses_and_schedules_real_sexos_build_spec() {
        let spec_path = repo_root().join("sexos_build_spec.toml");
        let report = run_plan(&spec_path, 6, 4, true).unwrap();
        assert!(report.contains("SexOS Build Plan"));
        assert!(report.contains("x86_64-sex"));
        assert!(report.contains("x86_64-sex-app"));
        assert!(report.contains("x86_64-sex-std"));
        assert!(report.contains("lean-fast"));
        assert!(report.contains("speedup"));
    }

    #[test]
    fn hash_directory_parallel_is_deterministic() {
        let tmp = std::env::temp_dir().join(format!(
            "sexbuild-hash-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("Cargo.toml"), b"[package]\nname = \"demo\"\n").unwrap();
        fs::write(tmp.join("src/lib.rs"), b"pub fn hi() -> u32 { 42 }\n").unwrap();

        let r1 = hash_directory_parallel(&tmp).unwrap();
        let r2 = hash_directory_parallel(&tmp).unwrap();
        assert_eq!(r1.root, r2.root);
        assert_eq!(r1.file_count, 2);

        fs::write(tmp.join("src/lib.rs"), b"pub fn hi() -> u32 { 43 }\n").unwrap();
        let r3 = hash_directory_parallel(&tmp).unwrap();
        assert_ne!(r1.root, r3.root);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scan_cli_distinguishes_clean_and_forbidden_binaries() {
        let tmp = std::env::temp_dir().join(format!(
            "sexbuild-scan-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let clean_path = tmp.join("clean.bin");
        let bad_path = tmp.join("bad.bin");
        fs::write(&clean_path, &[0x90; 64]).unwrap();
        let mut bad = vec![0x90u8; 64];
        bad[15..18].copy_from_slice(&[0x0F, 0x01, 0xEF]); // WRPKRU across word boundary
        fs::write(&bad_path, &bad).unwrap();

        let (report_ok, ok) = run_scan(&[clean_path]).unwrap();
        assert!(ok);
        assert!(report_ok.contains("[CLEAN]"));

        let (report_bad, ok_bad) = run_scan(&[bad_path]).unwrap();
        assert!(!ok_bad);
        assert!(report_bad.contains("[FORBIDDEN]"));
        assert!(report_bad.contains("WRPKRU"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cache_stats_reads_persisted_telemetry_manifest() {
        let tmp = std::env::temp_dir().join(format!(
            "sexbuild-cache-stats-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut cache = BuildCache::new(CachePolicy {
            max_bytes: 1024 * 1024,
            max_entries: 64,
            restore_mode: RestoreMode::CoWReflink,
            allow_hardlink_fallback: true,
        });
        let k = ArtifactKey(sha256(b"sex-3d-key"));
        cache.insert(k, "sex-3d", CompileStage::Codegen, sha256(b"obj"), 4096, 9800);
        assert!(cache.lookup(&k).is_some());

        fs::write(tmp.join("telemetry.txt"), cache.telemetry().to_manifest_string()).unwrap();
        let report = run_cache_stats(&tmp).unwrap();
        assert!(report.contains("cow-reflink"));
        assert!(report.contains("9800ms CPU saved"));
        assert!(report.contains("100.00%"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bench_dag_reports_measurable_speedup_on_80_crates() {
        let report = run_bench_dag(6, 4).unwrap();
        assert_eq!(report.crate_count, 80);
        assert!(
            report.critical_path_pipelined.makespan_ms < report.fifo_nopipe.makespan_ms,
            "critical-path + pipelining ({}ms) must beat FIFO non-pipelined ({}ms)",
            report.critical_path_pipelined.makespan_ms,
            report.fifo_nopipe.makespan_ms
        );
        let table = report.format_table();
        assert!(table.contains("80-Crate DAG Benchmark"));
        assert!(table.contains("Critical-Path"));
    }

    #[test]
    fn bench_compile_emits_x17_scoreboard_compile_ms_marker() {
        let report = run_bench_compile(&repo_root(), 6, 4).unwrap();
        assert!(report.merkle_files > 0);
        assert!(report.dag_parallel_ms < report.dag_seq_ms);
        let line = report.format_line();
        assert!(line.contains("[sexbuild.compile] compile_ms="));
        assert!(line.contains("parallel_jobs=10"));
    }
}
