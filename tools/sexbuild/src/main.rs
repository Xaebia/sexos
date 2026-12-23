// SPDX-License-Identifier: GPL-3.0-only
//! CLI entrypoint for `sexbuild`.
//!
//! Invoking `sexbuild` with no arguments runs the complete sealed image build
//! (replacing `scripts/entrypoint_build.sh`, `scripts/sexos_pipeline.sh`,
//! `scripts/sexos_build_trace.sh`, all Python checks/packers, `mtools`,
//! `xorriso`, and C `limine bios-install`).

#[cfg(target_os = "hermit")]
use sex_std as _;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use sexbuild::checks::{check_architectural_truth, check_nonunix_target, check_tls_platform};
use sexbuild::driver::{run_entrypoint, run_fast_build, run_trace, FastCompilePolicy};
use sexbuild::elf_keys::{run_key_bytes_cli, strip_recording_boot};
use sexbuild::fat::make_boot_image;
use sexbuild::firmware::{make_nvidia_firmware_pack, make_wifi_firmware_pack};
use sexbuild::iso9660::build_iso;
use sexbuild::limine_bios::{bios_install, patch_limine_paths, BiosInstallOptions};
use sexbuild::orchestrator::{
    hash_directory_parallel, run_bench_compile, run_bench_dag, run_cache_stats, run_plan,
    run_scan,
};
use sexbuild::parity::verify_parity;
use sexbuild::pipeline_guard::run_pipeline_guard;
use sexbuild::receipts;
use sexbuild::std_overlay::prepare_sex_std_source;
use sexbuild::toml::parse_str as parse_toml;

fn print_usage() {
    eprintln!(
        "\
usage: sexbuild [command] [options]

  (no args) | build [--root DIR]
      Run the complete sealed SexOS image build (replaces scripts/entrypoint_build.sh).

  stages [--root DIR] [--backend cranelift] [--sysroot DIR] [stage-id...]
      Compile every Rust stage of the image spec (or those named), one cargo run each,
      going on after a failure; prints each stage's time and a count. On SexOS it
      builds offline against the staged sysroot.

  trace <spec.toml> [--root DIR]
      Run the sealed linear stage trace (requires SEXOS_TRACE_ACTIVE=1).

  verify-parity <shell_dir> <sexbuild_dir>
      Verify iso_root byte-for-byte, boot.img FAT tree+contents, and ISO9660+ElTorito+GPT.

  check-truth [--root DIR] [--run-host --evidence-dir DIR [--shard I/N]]
      Validate spec/*.sexspec obligations and optional host gates.

  check-nonunix-target [--root DIR]
      Validate x86_64-sex.json and compiler default cfg.

  check-tls-platform [--root DIR]
      Validate crates/sex-tls manifest pins, vendor hashes, and bare-metal Cargo graph.

  pipeline-guard [--root DIR]
      Run the pure-Rust ABI/PKRU/FSM source guard.

  key-bytes <elf-or-obj>...
      Scan ELF64 executable segments/sections for refused PKRU/XRSTOR bytes.

  receipt <begin|finish|collect> <spec.toml> [--out FILE] [--root DIR]
      Record, verify, or collect stage consumed_inputs receipts.

  std-source [out_dir] [--root DIR]
      Prepare the patched rust-src overlay for x86_64-sex-std.json.

  unpack <archive.tar> [DIR]
      Unpack a tar archive (plain files and folders only) into DIR, default the current folder.

  run [NAME=VALUE]... <program> [args...]
      Start a program with those variables set and exit with its status. On SexOS the
      program and everything it starts share sexbuild's folder, so `sexbuild run cargo
      build` sees the tree that `sexbuild unpack` wrote.

  wifi-pack --out FILE [--firmware DIR] [--bt-firmware DIR]
  nvidia-pack --out FILE [--firmware DIR]
  boot-image --out FILE [--root ISO_ROOT]
  package-iso --root ISO_ROOT --out FILE
  limine-bios-install <device> [gpt_part_idx] [--quiet] [--force-mbr] [--uninstall] [--uninstall-data-file=FILE]
  patch-limine [paths...]
  strip-recording --root ISO_ROOT --receipt FILE

  plan <spec.toml> [--p-cores N] [--e-cores N] [--no-pipelining]
      Print critical-path DAG waves, core pinning, and speedup vs. FIFO.

  hash <dir>
      Compute a parallel SHA-256 Merkle tree root over <dir>.

  scan <elf-or-bin>...
      Run the pure-Rust SWAR 64-bit WRPKRU/XRSTOR/XRSTORS safety gate.

  cache-stats [--cache-dir DIR]
      Display Merkle CoW build cache hit-rate, eviction, and saved-CPU telemetry.

  bench-dag [--p-cores N] [--e-cores N]
      Benchmark Critical-Path + .rmeta pipelining vs. FIFO on an 80-crate SexOS graph.

  bench-compile [--root DIR] [--p-cores N] [--e-cores N]
      Benchmark parallel Merkle hashing, cached build lookup, and DAG makespan.

  fast-build [<spec.toml>] [--root DIR]
      Run parallel cargo_manifest stages with BuildCache reuse, codegen-units, and ld.wild."
    );
}

fn cwd_or_err() -> Result<PathBuf, String> {
    env::current_dir().map_err(|e| format!("cannot determine current directory: {e}"))
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() {
        let root = cwd_or_err()?;
        run_entrypoint(&root)?;
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(ExitCode::SUCCESS)
        }
        "build" => {
            let mut root = cwd_or_err()?;
            let mut i = 1usize;
            while i < args.len() {
                if args[i] == "--root" {
                    i += 1;
                    root = PathBuf::from(
                        args.get(i)
                            .ok_or_else(|| "--root requires a directory".to_string())?,
                    );
                } else {
                    return Err(format!(
                        "[FAIL] build takes no mode flags (unexpected: {})",
                        args[i]
                    ));
                }
                i += 1;
            }
            run_entrypoint(&root)?;
            Ok(ExitCode::SUCCESS)
        }
        "trace" => {
            let mut root = cwd_or_err()?;
            let mut spec: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                if args[i] == "--root" {
                    i += 1;
                    root = PathBuf::from(
                        args.get(i)
                            .ok_or_else(|| "--root requires a directory".to_string())?,
                    );
                } else if spec.is_none() {
                    spec = Some(PathBuf::from(&args[i]));
                } else {
                    return Err(format!("unexpected trace argument: {}", args[i]));
                }
                i += 1;
            }
            let spec_path = spec.ok_or_else(|| "usage: sexbuild trace <spec.toml>".to_string())?;
            let resolved = if spec_path.is_absolute() {
                spec_path
            } else {
                root.join(spec_path)
            };
            run_trace(&root, &resolved)?;
            Ok(ExitCode::SUCCESS)
        }
        "verify-parity" => {
            if args.len() != 3 {
                return Err("usage: sexbuild verify-parity <shell_dir> <sexbuild_dir>".to_string());
            }
            verify_parity(Path::new(&args[1]), Path::new(&args[2]))?;
            Ok(ExitCode::SUCCESS)
        }
        "check-truth" => {
            let mut root = cwd_or_err()?;
            let mut run_host = false;
            let mut evidence_dir: Option<PathBuf> = None;
            let mut shard = (0usize, 1usize);
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        root = PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "--root requires path".to_string())?,
                        );
                    }
                    "--run-host" => run_host = true,
                    "--evidence-dir" => {
                        i += 1;
                        evidence_dir = Some(PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "--evidence-dir requires path".to_string())?,
                        ));
                    }
                    "--shard" => {
                        i += 1;
                        let raw = args
                            .get(i)
                            .ok_or_else(|| "--shard requires I/N".to_string())?;
                        let (a, b) = raw
                            .split_once('/')
                            .ok_or_else(|| "--shard must be I/N".to_string())?;
                        shard = (
                            a.parse().map_err(|_| "invalid shard index".to_string())?,
                            b.parse().map_err(|_| "invalid shard count".to_string())?,
                        );
                    }
                    other => return Err(format!("unknown check-truth option: {other}")),
                }
                i += 1;
            }
            check_architectural_truth(&root, run_host, evidence_dir.as_deref(), shard)?;
            Ok(ExitCode::SUCCESS)
        }
        "check-nonunix-target" => {
            let root = parse_single_root_opt(&args[1..])?;
            check_nonunix_target(&root)?;
            Ok(ExitCode::SUCCESS)
        }
        "check-tls-platform" => {
            let root = parse_single_root_opt(&args[1..])?;
            check_tls_platform(&root)?;
            Ok(ExitCode::SUCCESS)
        }
        "pipeline-guard" => {
            let root = parse_single_root_opt(&args[1..])?;
            run_pipeline_guard(&root, true)?;
            Ok(ExitCode::SUCCESS)
        }
        "key-bytes" => {
            if args.len() < 2 {
                return Err("usage: sexbuild key-bytes <file>...".to_string());
            }
            let clean = run_key_bytes_cli(&args[1..])?;
            Ok(if clean {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        "receipt" => {
            if args.len() < 3 {
                return Err(
                    "usage: sexbuild receipt <begin|finish|collect> <spec.toml> [--out FILE]"
                        .to_string(),
                );
            }
            let mode = args[1].as_str();
            let spec_path = PathBuf::from(&args[2]);
            let mut root = cwd_or_err()?;
            let mut out: Option<PathBuf> = None;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" => {
                        i += 1;
                        out = Some(PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "--out requires path".to_string())?,
                        ));
                    }
                    "--root" => {
                        i += 1;
                        root = PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "--root requires path".to_string())?,
                        );
                    }
                    other => return Err(format!("unknown receipt option: {other}")),
                }
                i += 1;
            }
            let spec = parse_toml(
                &fs::read_to_string(&spec_path)
                    .map_err(|e| format!("read {}: {e}", spec_path.display()))?,
            )?;
            match mode {
                "collect" => {
                    let res = receipts::collect(&root, &spec)?;
                    if let Some(out_path) = out {
                        fs::write(&out_path, res.to_pretty_string() + "\n")
                            .map_err(|e| e.to_string())?;
                    }
                }
                "begin" | "finish" => {
                    let stages = spec
                        .get("stage")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| "one stage required".to_string())?;
                    if stages.len() != 1 {
                        return Err("one stage required".to_string());
                    }
                    let tbl = stages[0]
                        .as_table()
                        .ok_or_else(|| "invalid stage table".to_string())?;
                    if mode == "begin" {
                        receipts::begin(&root, tbl)?;
                    } else {
                        receipts::finish(&root, tbl)?;
                    }
                }
                _ => return Err(format!("invalid receipt mode: {mode}")),
            }
            Ok(ExitCode::SUCCESS)
        }
        "std-source" => {
            let mut root = cwd_or_err()?;
            let mut custom_out: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                if args[i] == "--root" {
                    i += 1;
                    root = PathBuf::from(
                        args.get(i)
                            .ok_or_else(|| "--root requires path".to_string())?,
                    );
                } else if custom_out.is_none() {
                    custom_out = Some(PathBuf::from(&args[i]));
                } else {
                    return Err(format!("unexpected std-source arg: {}", args[i]));
                }
                i += 1;
            }
            let lib = prepare_sex_std_source(&root, custom_out.as_deref())?;
            println!("{}", lib.display());
            Ok(ExitCode::SUCCESS)
        }
        "stages" => {
            let mut root = cwd_or_err()?;
            let mut backend: Option<String> = None;
            let mut only: Vec<String> = Vec::new();
            let mut sysroot: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        root = PathBuf::from(args.get(i).ok_or("--root requires a directory")?);
                    }
                    "--sysroot" => {
                        i += 1;
                        sysroot = Some(PathBuf::from(args.get(i).ok_or("--sysroot requires a directory")?));
                    }
                    "--backend" => {
                        i += 1;
                        backend = Some(args.get(i).ok_or("--backend requires a name")?.clone());
                    }
                    id => only.push(id.to_string()),
                }
                i += 1;
            }
            let report = sexbuild::stages::run(&root, &only, backend.as_deref(), sysroot.as_deref())?;
            Ok(if report.failed.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
        }
        "unpack" => {
            let archive = args.get(1).ok_or("unpack requires an archive")?;
            if args.len() > 3 {
                return Err(format!("unexpected unpack arg: {}", args[3]));
            }
            let dir = match args.get(2) {
                Some(dir) => PathBuf::from(dir),
                None => cwd_or_err()?,
            };
            let file = fs::File::open(archive).map_err(|e| format!("cannot open {archive}: {e}"))?;
            let done = sexbuild::tar::unpack(std::io::BufReader::with_capacity(1 << 20, file), &dir)
                .map_err(|e| format!("cannot unpack {archive}: {e}"))?;
            println!(
                "unpacked {} files and {} folders, {} bytes, into {}",
                done.files,
                done.folders,
                done.bytes,
                dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        "run" => {
            let mut i = 1usize;
            let mut vars: Vec<(&str, &str)> = Vec::new();
            while let Some((name, value)) = args.get(i).and_then(|word| word.split_once('=')) {
                if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    break;
                }
                vars.push((name, value));
                i += 1;
            }
            let program = args.get(i).ok_or("run requires a program")?;
            let mut command = std::process::Command::new(program);
            command.args(&args[i + 1..]).envs(vars.iter().copied());
            // Children share this program's folder, grants and current folder
            // (crates/sex-std process glue); other systems ignore the variable.
            command.env("SEXOS_SHARE_FOLDER", "1");
            // Each tool says on the serial line what its threads wait for when all of
            // them have slept for minutes (crates/sex-std `watch`): a build that
            // stops without a word is otherwise impossible to read.
            command.env("SEXOS_STD_WATCH", "1");
            let status = command.status().map_err(|e| format!("cannot start {program}: {e}"))?;
            Ok(ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8))
        }
        "wifi-pack" => {
            let root = cwd_or_err()?;
            let mut wifi = root.join("target/wifi-firmware");
            let mut bt = root.join("target/bt-firmware");
            let mut out: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--firmware" => {
                        i += 1;
                        wifi = PathBuf::from(args.get(i).ok_or("missing --firmware")?);
                    }
                    "--bt-firmware" => {
                        i += 1;
                        bt = PathBuf::from(args.get(i).ok_or("missing --bt-firmware")?);
                    }
                    "--out" => {
                        i += 1;
                        out = Some(PathBuf::from(args.get(i).ok_or("missing --out")?));
                    }
                    other => return Err(format!("unknown wifi-pack option: {other}")),
                }
                i += 1;
            }
            make_wifi_firmware_pack(&wifi, &bt, &out.ok_or("wifi-pack requires --out")?)?;
            Ok(ExitCode::SUCCESS)
        }
        "nvidia-pack" => {
            let root = cwd_or_err()?;
            let mut nv = root.join("target/nvidia-firmware");
            let mut out: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--firmware" => {
                        i += 1;
                        nv = PathBuf::from(args.get(i).ok_or("missing --firmware")?);
                    }
                    "--out" => {
                        i += 1;
                        out = Some(PathBuf::from(args.get(i).ok_or("missing --out")?));
                    }
                    other => return Err(format!("unknown nvidia-pack option: {other}")),
                }
                i += 1;
            }
            make_nvidia_firmware_pack(&nv, &out.ok_or("nvidia-pack requires --out")?)?;
            Ok(ExitCode::SUCCESS)
        }
        "boot-image" => {
            let cwd = cwd_or_err()?;
            let mut iso_root = cwd.join("iso_root");
            let mut out: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        iso_root = PathBuf::from(args.get(i).ok_or("missing --root")?);
                    }
                    "--out" => {
                        i += 1;
                        out = Some(PathBuf::from(args.get(i).ok_or("missing --out")?));
                    }
                    other => return Err(format!("unknown boot-image option: {other}")),
                }
                i += 1;
            }
            make_boot_image(&iso_root, &out.ok_or("boot-image requires --out")?)?;
            Ok(ExitCode::SUCCESS)
        }
        "package-iso" => {
            let cwd = cwd_or_err()?;
            let mut iso_root = cwd.join("iso_root");
            let mut out: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        iso_root = PathBuf::from(args.get(i).ok_or("missing --root")?);
                    }
                    "--out" => {
                        i += 1;
                        out = Some(PathBuf::from(args.get(i).ok_or("missing --out")?));
                    }
                    other => return Err(format!("unknown package-iso option: {other}")),
                }
                i += 1;
            }
            build_iso(&iso_root, &out.ok_or("package-iso requires --out")?)?;
            Ok(ExitCode::SUCCESS)
        }
        "limine-bios-install" => {
            let mut opts = BiosInstallOptions::default();
            let mut device: Option<PathBuf> = None;
            for arg in &args[1..] {
                if arg == "--quiet" {
                    opts.quiet = true;
                } else if arg == "--force-mbr" {
                    opts.force_mbr = true;
                } else if arg == "--uninstall" {
                    opts.uninstall = true;
                } else if let Some(f) = arg.strip_prefix("--uninstall-data-file=") {
                    if f.is_empty() {
                        return Err("Uninstall data file has a zero-length name!".to_string());
                    }
                    opts.uninstall_data_file = Some(PathBuf::from(f));
                } else if device.is_none() {
                    device = Some(PathBuf::from(arg));
                } else if opts.gpt_partition_index.is_none() {
                    opts.gpt_partition_index = Some(
                        arg.parse::<u32>()
                            .map_err(|_| format!("invalid GPT partition index: {arg}"))?,
                    );
                } else {
                    return Err(format!("unexpected limine-bios-install argument: {arg}"));
                }
            }
            let dev = device.ok_or("error: No device specified")?;
            bios_install(&dev, &opts)?;
            Ok(ExitCode::SUCCESS)
        }
        "patch-limine" => {
            let paths: Vec<PathBuf> = if args.len() > 1 {
                args[1..].iter().map(PathBuf::from).collect()
            } else {
                vec![PathBuf::from("limine")]
            };
            patch_limine_paths(&paths)?;
            Ok(ExitCode::SUCCESS)
        }
        "strip-recording" => {
            let mut iso_root: Option<PathBuf> = None;
            let mut receipt: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        iso_root = Some(PathBuf::from(args.get(i).ok_or("missing --root")?));
                    }
                    "--receipt" => {
                        i += 1;
                        receipt = Some(PathBuf::from(args.get(i).ok_or("missing --receipt")?));
                    }
                    other => return Err(format!("unknown strip-recording option: {other}")),
                }
                i += 1;
            }
            strip_recording_boot(
                &iso_root.ok_or("strip-recording requires --root")?,
                &receipt.ok_or("strip-recording requires --receipt")?,
            )?;
            Ok(ExitCode::SUCCESS)
        }
        "plan" => {
            let mut spec: Option<PathBuf> = None;
            let mut p_cores = 6usize;
            let mut e_cores = 4usize;
            let mut rmeta_pipelining = true;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--p-cores" => {
                        i += 1;
                        p_cores = args
                            .get(i)
                            .ok_or("--p-cores requires a number")?
                            .parse()
                            .map_err(|_| "invalid --p-cores value".to_string())?;
                    }
                    "--e-cores" => {
                        i += 1;
                        e_cores = args
                            .get(i)
                            .ok_or("--e-cores requires a number")?
                            .parse()
                            .map_err(|_| "invalid --e-cores value".to_string())?;
                    }
                    "--no-pipelining" => rmeta_pipelining = false,
                    other if spec.is_none() => spec = Some(PathBuf::from(other)),
                    other => return Err(format!("unexpected plan argument: {other}")),
                }
                i += 1;
            }
            let spec_path = spec.ok_or_else(|| "usage: sexbuild plan <spec.toml>".to_string())?;
            let report = run_plan(&spec_path, p_cores, e_cores, rmeta_pipelining)?;
            print!("{report}");
            Ok(ExitCode::SUCCESS)
        }
        "hash" => {
            if args.len() != 2 {
                return Err("usage: sexbuild hash <dir>".to_string());
            }
            let report = hash_directory_parallel(Path::new(&args[1]))?;
            println!(
                "{}  {} ({} files, {} bytes, {} threads)",
                report.root, args[1], report.file_count, report.total_bytes, report.worker_threads
            );
            Ok(ExitCode::SUCCESS)
        }
        "scan" => {
            let paths: Vec<PathBuf> = args[1..].iter().map(PathBuf::from).collect();
            let (report, all_clean) = run_scan(&paths)?;
            print!("{report}");
            if all_clean {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::FAILURE)
            }
        }
        "cache-stats" => {
            let mut cache_dir = env::var_os("SEXBUILD_CACHE_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(".sexbuild-cache"));
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--cache-dir" => {
                        i += 1;
                        cache_dir = PathBuf::from(args.get(i).ok_or("--cache-dir requires a path")?);
                    }
                    other => return Err(format!("unexpected cache-stats argument: {other}")),
                }
                i += 1;
            }
            let report = run_cache_stats(&cache_dir)?;
            print!("{report}");
            Ok(ExitCode::SUCCESS)
        }
        "bench-dag" => {
            let mut p_cores = 6usize;
            let mut e_cores = 4usize;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--p-cores" => {
                        i += 1;
                        p_cores = args
                            .get(i)
                            .ok_or("--p-cores requires a number")?
                            .parse()
                            .map_err(|_| "invalid --p-cores value".to_string())?;
                    }
                    "--e-cores" => {
                        i += 1;
                        e_cores = args
                            .get(i)
                            .ok_or("--e-cores requires a number")?
                            .parse()
                            .map_err(|_| "invalid --e-cores value".to_string())?;
                    }
                    other => return Err(format!("unexpected bench-dag argument: {other}")),
                }
                i += 1;
            }
            let report = run_bench_dag(p_cores, e_cores)?;
            print!("{}", report.format_table());
            Ok(ExitCode::SUCCESS)
        }
        "bench-compile" => {
            let mut root = cwd_or_err()?;
            let mut p_cores = 6usize;
            let mut e_cores = 4usize;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        root = PathBuf::from(args.get(i).ok_or("--root requires path")?);
                    }
                    "--p-cores" => {
                        i += 1;
                        p_cores = args.get(i).ok_or("--p-cores requires N")?.parse().map_err(|_| "invalid --p-cores")?;
                    }
                    "--e-cores" => {
                        i += 1;
                        e_cores = args.get(i).ok_or("--e-cores requires N")?.parse().map_err(|_| "invalid --e-cores")?;
                    }
                    other => return Err(format!("unexpected bench-compile arg: {other}")),
                }
                i += 1;
            }
            let report = run_bench_compile(&root, p_cores, e_cores)?;
            print!("{}", report.format_line());
            Ok(ExitCode::SUCCESS)
        }
        "fast-build" => {
            let mut root = cwd_or_err()?;
            let mut spec: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--root" => {
                        i += 1;
                        root = PathBuf::from(args.get(i).ok_or("--root requires path")?);
                    }
                    other if spec.is_none() => spec = Some(PathBuf::from(other)),
                    other => return Err(format!("unexpected fast-build arg: {other}")),
                }
                i += 1;
            }
            let spec_path = spec.unwrap_or_else(|| root.join("sexos_build_spec.toml"));
            let policy = FastCompilePolicy::host_default(&root);
            let rep = run_fast_build(&root, &spec_path, &policy)?;
            println!(
                "[sexbuild.fast] stages={} cache_hits={} compiled={} waves={} ms={}",
                rep.stages_total, rep.cache_hits, rep.compiled, rep.parallel_waves, rep.elapsed_ms
            );
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!(
            "[FAIL] entrypoint takes no mode flags (unknown command/flag: {other})"
        )),
    }
}

fn parse_single_root_opt(args: &[String]) -> Result<PathBuf, String> {
    let mut root = cwd_or_err()?;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--root" {
            i += 1;
            root = PathBuf::from(
                args.get(i)
                    .ok_or_else(|| "--root requires a directory".to_string())?,
            );
        } else {
            return Err(format!("unexpected argument: {}", args[i]));
        }
        i += 1;
    }
    Ok(root)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
