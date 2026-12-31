// SPDX-License-Identifier: GPL-3.0-only
//! Stage 1 Driver: Pure-Rust ports of `scripts/entrypoint_build.sh` and
//! `scripts/sexos_build_trace.sh`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::checks::{check_architectural_truth, check_nonunix_target, check_tls_platform};
use crate::elf_keys::{scan_file, strip_recording_boot};
use crate::fat::make_boot_image;
use crate::firmware::{run_nvidia_stage, run_wifi_stage};
use crate::iso9660::build_iso;
use crate::limine_bios::{bios_install_default, patch_limine_paths};
use crate::os;
use crate::pipeline_guard::run_pipeline_guard;
use crate::receipts;
use crate::sha256::sha256_file_hex;
use crate::std_overlay::prepare_sex_std_source;
use crate::toml::{parse_str as parse_toml, Table, Value};

/// Exact 96 ABI input files in the exact declaration order of `scripts/entrypoint_build.sh`.
pub const ABI_INPUTS: &[&str] = &[
    "kernel/src/syscalls/mod.rs",
    "kernel/src/interrupts.rs",
    "kernel/src/capability_slot.rs",
    "kernel/src/capability.rs",
    "kernel/src/capability_table.rs",
    "kernel/src/boot_network_state.rs",
    "kernel/src/boot_network.rs",
    "kernel/src/pci_command.rs",
    "crates/sex-pdx/src/virtio.rs",
    "crates/sex-pdx/src/dma_lend.rs",
    "crates/sex-pdx/src/device.rs",
    "crates/sex-pdx/src/usb_disk.rs",
    "crates/sex-pdx/src/usb_net.rs",
    "kernel/src/entropy_source.rs",
    "kernel/src/clock_source.rs",
    "kernel/src/crash_log.rs",
    "kernel/src/service_restart.rs",
    "kernel/src/trust_source.rs",
    "crates/sex-kernel-rules/src/ipc_ring.rs",
    "crates/sex-net-config/src/lib.rs",
    "crates/sex-pdx/src/network_config.rs",
    "crates/sex-pdx/src/network_job.rs",
    "crates/sex-pdx/src/entropy_source.rs",
    "crates/sex-pdx/src/clock_source.rs",
    "crates/silkbar-model/src/lib.rs",
    "crates/silkbar-model/src/civil_clock.rs",
    "crates/sex-pdx/src/trust_source.rs",
    "crates/sex-pdx/src/trust_policy.rs",
    "crates/sex-trust-config/src/lib.rs",
    "crates/sex-pdx/src/certificate_time.rs",
    "crates/sex-pdx/src/entropy_seed.rs",
    "kernel/src/boot_display_state.rs",
    "crates/sex-pdx/src/display_boot.rs",
    "crates/sex-pdx/src/display_frames.rs",
    "kernel/src/history_recovery.rs",
    "crates/sex-pdx/src/lib.rs",
    "crates/sex-pdx/src/input_diagnostics.rs",
    "crates/sex-pdx/src/autofill.rs",
    "crates/sex-pdx/src/restricted_job.rs",
    "crates/sex-pdx/src/restricted_helper.rs",
    "crates/sex-pdx/src/restricted_helper_journal.rs",
    "crates/sex-pdx/src/restricted_helper_provider.rs",
    "crates/sex-pdx/src/uiir.rs",
    "crates/sex-pdx/src/app_catalog.rs",
    "crates/sex-pdx/src/browser_sources.rs",
    "crates/sex-pdx/src/pagefault.rs",
    "crates/sex-pdx/src/display_ready.rs",
    "crates/sex-pdx/src/shell_ready.rs",
    "crates/sex-pdx/src/memory_region.rs",
    "crates/sex-pdx/src/screen_capture.rs",
    "crates/sex-pdx/src/desktop_recording.rs",
    "crates/sex-pdx/src/desktop_recording_capture.rs",
    "crates/sex-pdx/src/recording_frame_bank.rs",
    "crates/sex-pdx/src/paging.rs",
    "crates/sex-pdx/src/app_lifecycle.rs",
    "crates/sex-pdx/src/spindle_view.rs",
    "crates/sex-pdx/src/spindle_status.rs",
    "crates/sex-pdx/src/spindle_history.rs",
    "crates/sex-pdx/src/desktop_style.rs",
    "crates/sex-pdx/src/text_batch.rs",
    "crates/sex-pdx/src/text_region.rs",
    "crates/sex-pdx/src/organs.rs",
    "crates/sex-pdx/src/program_store.rs",
    "crates/sex-pdx/src/crash_log.rs",
    "crates/sex-pdx/src/program_memory.rs",
    "crates/sex-pdx/src/denim.rs",
    "crates/sex-pdx/src/fs.rs",
    "crates/sex-pdx/src/web.rs",
    "crates/sex-pdx/src/text_selection.rs",
    "crates/sex-pdx/src/text_encoding.rs",
    "crates/sex-pdx/src/clipboard.rs",
    "crates/sex-pdx/src/clipboard_client.rs",
    "crates/sex-pdx/src/app_key.rs",
    "crates/sex-pdx/src/app_scroll.rs",
    "crates/sex-pdx/src/bitmap_batch.rs",
    "crates/sex-pdx/src/document_view.rs",
    "crates/sex-pdx/src/document.rs",
    "crates/sex-pdx/src/document_buffer.rs",
    "crates/sex-pdx/src/document_snapshot.rs",
    "kernel/src/boot_memory.rs",
    "crates/sex-pdx/src/spindle_probe.rs",
    "crates/sex-pdx/src/history_recovery.rs",
    "crates/sex-kernel-rules/src/paging_state.rs",
    "crates/sex-program-rules/src/app_resource_state.rs",
    "kernel/src/app_resources.rs",
    "crates/sex-program-rules/src/app_catalog_state.rs",
    "crates/sex-kernel-rules/src/fault_transaction.rs",
    "kernel/src/ipc.rs",
    "kernel/src/ipc/sender.rs",
    "kernel/src/ipc/mailbox.rs",
    "crates/sex-kernel-rules/src/ipc_v2/inbox.rs",
    "kernel/src/vmx.rs",
    "kernel/src/svm.rs",
    "crates/sex-pdx/src/vm.rs",
    "crates/sex-pdx/src/world_snapshot.rs",
    "kernel/src/world_snapshot.rs",
];

fn validate_contract(root: &Path) -> Result<(), String> {
    let contract_path = root.join("sexos_contract.toml");
    if !contract_path.is_file() {
        return Err("[FAIL] missing contract: sexos_contract.toml".to_string());
    }
    let raw = fs::read_to_string(&contract_path)
        .map_err(|e| format!("[FAIL] read sexos_contract.toml: {e}"))?;
    let parsed =
        parse_toml(&raw).map_err(|e| format!("[FAIL] invalid sexos_contract.toml: {e}"))?;

    if !parsed.contains_key("contract") {
        return Err("[FAIL] contract section missing".to_string());
    }
    let ipc = parsed
        .get("ipc")
        .and_then(Value::as_table)
        .ok_or_else(|| "[FAIL] ipc section missing".to_string())?;
    if ipc.get("transport").and_then(Value::as_str) != Some("register-only") {
        return Err("[FAIL] ipc transport must be register-only".to_string());
    }
    if ipc.get("legacy_struct_return").and_then(Value::as_bool) != Some(false) {
        return Err("[FAIL] legacy_struct_return must be false".to_string());
    }
    if ipc.get("legacy_r9_path").and_then(Value::as_bool) != Some(false) {
        return Err("[FAIL] legacy_r9_path must be false".to_string());
    }
    let pdx_call = ipc
        .get("pdx_call")
        .and_then(Value::as_table)
        .ok_or_else(|| "[FAIL] ipc.pdx_call section missing".to_string())?;
    if pdx_call.get("status_reg").and_then(Value::as_str) != Some("rax") {
        return Err("[FAIL] pdx_call status_reg must be rax".to_string());
    }
    if pdx_call.get("value_reg").and_then(Value::as_str) != Some("rsi") {
        return Err("[FAIL] pdx_call value_reg must be rsi".to_string());
    }
    Ok(())
}

fn validate_silk_de_gates(root: &Path) -> Result<(), String> {
    let checks = [
        (
            "crates/silkbar-model/src/lib.rs",
            "pub fn validate_deterministic_vectors(",
            "silkbar-model missing validate_deterministic_vectors",
        ),
        (
            "servers/silkbar/src/main.rs",
            "validate_silkbar_contract()",
            "silkbar startup must enforce deterministic vectors gate",
        ),
        (
            "servers/sexdisplay/src/main.rs",
            "validate_silkbar_contract()",
            "sexdisplay startup must enforce deterministic vectors gate",
        ),
    ];
    for (rel, needle, msg) in checks {
        let content = fs::read_to_string(root.join(rel)).map_err(|_| format!("[FAIL] {msg}"))?;
        if !content.contains(needle) {
            return Err(format!("[FAIL] {msg}"));
        }
    }
    Ok(())
}

const ABI_SHARDS_DIR: &str = "spec/abi_inputs.d";

fn abi_shard_filename(rel_path: &str) -> String {
    format!("{}.sha256", rel_path.replace('/', "__"))
}

fn load_abi_pin_shards(root: &Path) -> Result<Vec<(String, String)>, String> {
    let abi_dir = root.join(ABI_SHARDS_DIR);
    if !abi_dir.is_dir() {
        return Err(format!("[FAIL] missing {ABI_SHARDS_DIR}"));
    }
    let entries =
        fs::read_dir(&abi_dir).map_err(|e| format!("[FAIL] read {ABI_SHARDS_DIR}: {e}"))?;
    let mut shard_paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("[FAIL] read {ABI_SHARDS_DIR} entry: {e}"))?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            return Err(format!(
                "[FAIL] non-UTF-8 entry in {ABI_SHARDS_DIR}: {name_os:?}"
            ));
        };
        if !name.ends_with(".sha256") {
            continue;
        }
        let path = entry.path();
        if !path.is_file() {
            return Err(format!("[FAIL] non-file shard {ABI_SHARDS_DIR}/{name}"));
        }
        shard_paths.push((name.to_string(), path));
    }
    if shard_paths.is_empty() {
        return Err(format!("[FAIL] no *.sha256 shards in {ABI_SHARDS_DIR}"));
    }
    shard_paths.sort_by(|a, b| a.0.cmp(&b.0));

    let mut expected_rows = Vec::with_capacity(shard_paths.len());
    for (name, path) in shard_paths {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("[FAIL] read {ABI_SHARDS_DIR}/{name}: {e}"))?;
        if raw.contains('\r') {
            return Err(format!(
                "[FAIL] CR byte in shard {ABI_SHARDS_DIR}/{name}"
            ));
        }
        if !raw.is_empty() && !raw.ends_with('\n') {
            return Err(format!(
                "[FAIL] missing trailing newline in shard {ABI_SHARDS_DIR}/{name}"
            ));
        }
        let mut lines = raw.lines();
        let Some(line) = lines.next() else {
            return Err(format!("[FAIL] empty shard {ABI_SHARDS_DIR}/{name}"));
        };
        if lines.next().is_some() {
            return Err(format!(
                "[FAIL] expected exactly 1 line in {ABI_SHARDS_DIR}/{name}"
            ));
        }
        let Some((hash, rel)) = line.split_once("  ") else {
            return Err(format!(
                "[FAIL] malformed line in {ABI_SHARDS_DIR}/{name}: {line}"
            ));
        };
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || rel.is_empty()
            || rel.bytes().any(|b| b.is_ascii_whitespace())
        {
            return Err(format!(
                "[FAIL] malformed line in {ABI_SHARDS_DIR}/{name}: {line}"
            ));
        }
        let expected_name = abi_shard_filename(rel);
        if name != expected_name {
            return Err(format!(
                "[FAIL] shard name mismatch {ABI_SHARDS_DIR}/{name} (expected {expected_name} for {rel})"
            ));
        }
        expected_rows.push((rel.to_string(), format!("{hash}  {rel}")));
    }
    expected_rows.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(expected_rows)
}

fn verify_abi_inputs_and_freeze(
    root: &Path,
    spec: &Table,
    build_root_str: &str,
) -> Result<(String, String), String> {
    let expected_contract_hash = spec
        .get("spec")
        .and_then(|s| s.get("contract_sha256"))
        .or_else(|| spec.get("contract_sha256"))
        .and_then(Value::as_str)
        .ok_or_else(|| "[FAIL] missing contract_sha256 in spec".to_string())?;
    let contract_path = root.join("sexos_contract.toml");
    let actual_contract_hash = sha256_file_hex(&contract_path)
        .map_err(|e| format!("[FAIL] sha256 sexos_contract.toml: {e}"))?;
    if expected_contract_hash != actual_contract_hash {
        return Err("[FAIL] contract hash mismatch vs spec".to_string());
    }

    let expected_rows = load_abi_pin_shards(root)?;

    let mut ordered_abi_lines = Vec::with_capacity(ABI_INPUTS.len());
    let mut actual_rows: Vec<(String, String)> = Vec::with_capacity(ABI_INPUTS.len());
    for &rel in ABI_INPUTS {
        let digest = sha256_file_hex(&root.join(rel))
            .map_err(|e| format!("[FAIL] missing or unreadable ABI input {rel}: {e}"))?;
        let formatted = format!("{digest}  {rel}");
        ordered_abi_lines.push(formatted.clone());
        actual_rows.push((rel.to_string(), formatted));
    }
    actual_rows.sort_by(|a, b| a.0.cmp(&b.0));

    let exp_joined: Vec<&str> = expected_rows.iter().map(|r| r.1.as_str()).collect();
    let act_joined: Vec<&str> = actual_rows.iter().map(|r| r.1.as_str()).collect();
    if exp_joined != act_joined {
        for i in 0..exp_joined.len().max(act_joined.len()) {
            let e = exp_joined.get(i).copied().unwrap_or("<none>");
            let a = act_joined.get(i).copied().unwrap_or("<none>");
            if e != a {
                eprintln!("- {e}\n+ {a}");
            }
        }
        return Err("[FAIL] ABI inputs differ from spec/abi_inputs.d (run scripts/update_abi_hashes.sh if the ABI change is deliberate)".to_string());
    }

    // Freeze `.sexos_snapshot/{contract.snapshot.toml, abi.snapshot.lock}`
    let snap_dir = root.join(".sexos_snapshot");
    fs::create_dir_all(&snap_dir).map_err(|e| e.to_string())?;
    let contract_snap = snap_dir.join("contract.snapshot.toml");
    let abi_snap = snap_dir.join("abi.snapshot.lock");
    let _ = os::remove_file_force(&contract_snap);
    let _ = os::remove_file_force(&abi_snap);

    fs::copy(&contract_path, &contract_snap).map_err(|e| e.to_string())?;
    os::set_readonly(&contract_snap).map_err(|e| e.to_string())?;

    let mut lock_body = String::new();
    lock_body.push_str(&format!("build_root={build_root_str}\n"));
    for line in &ordered_abi_lines {
        lock_body.push_str(line);
        lock_body.push('\n');
    }
    lock_body.push_str(&format!("{actual_contract_hash}  sexos_contract.toml\n"));
    fs::write(&abi_snap, lock_body).map_err(|e| e.to_string())?;
    os::set_readonly(&abi_snap).map_err(|e| e.to_string())?;

    Ok((
        contract_snap.display().to_string(),
        abi_snap.display().to_string(),
    ))
}

/// Host compile-speed policy for parallel `cargo_manifest` builds and `BuildCache` reuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastCompilePolicy {
    pub parallel_jobs: usize,
    pub codegen_units: usize,
    pub thin_lto: bool,
    pub use_wild_if_present: bool,
    pub cache_dir: std::path::PathBuf,
}

impl FastCompilePolicy {
    pub fn host_default(root: &Path) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 32);
        Self {
            parallel_jobs: cpus,
            codegen_units: cpus.min(16),
            thin_lto: os::env_var("SEXOS_THIN_LTO").as_deref() == Some("1"),
            use_wild_if_present: true,
            cache_dir: root.join("target/sexbuild-cache"),
        }
    }

    pub fn rustflags_for(&self, root: &Path, group: &str, base: &str) -> String {
        let mut flags = String::from(base);
        flags.push_str(&format!(" -C codegen-units={}", self.codegen_units));
        if self.thin_lto && group != "std" {
            flags.push_str(" -C lto=thin");
        }
        if self.use_wild_if_present {
            let wild = root.join("target/wild/bin/ld.wild");
            if wild.is_file() {
                flags = format!("-C linker={} {flags}", wild.display());
            }
        }
        flags
    }
}

/// Summary returned by [`run_fast_build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastBuildReport {
    pub stages_total: usize,
    pub cache_hits: usize,
    pub compiled: usize,
    pub parallel_waves: usize,
    pub elapsed_ms: u64,
}

/// Recursively digests all Rust/build inputs under `dir` in deterministic path order.
fn hash_tree_inputs(dir: &Path, base: &Path, key_material: &mut Vec<u8>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if matches!(name, "target" | ".git" | "iso_root") {
            continue;
        }
        if path.is_dir() {
            hash_tree_inputs(&path, base, key_material);
        } else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "rs" | "toml" | "s" | "S" | "json" | "ld") {
                if let Ok(rel) = path.strip_prefix(base) {
                    key_material.extend_from_slice(rel.to_string_lossy().as_bytes());
                }
                if let Ok(bytes) = fs::read(&path) {
                    key_material.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                    key_material.extend_from_slice(&sex_build::cache::sha256(&bytes).0);
                }
            }
        }
    }
}

/// Computes a workspace-wide digest of shared crates, root `Cargo.toml`, and `Cargo.lock`.
fn workspace_inputs_digest(root: &Path) -> [u8; 32] {
    let mut buf = Vec::new();
    for rel in ["Cargo.lock", "Cargo.toml", "sexos_build_spec.toml"] {
        let p = root.join(rel);
        if let Ok(bytes) = fs::read(&p) {
            buf.extend_from_slice(rel.as_bytes());
            buf.extend_from_slice(&sex_build::cache::sha256(&bytes).0);
        }
    }
    let crates_dir = root.join("crates");
    if crates_dir.is_dir() {
        hash_tree_inputs(&crates_dir, root, &mut buf);
    }
    sex_build::cache::sha256(&buf).0
}

/// Executes independent `cargo_manifest` stages in parallel worker waves with a persistent
/// content-addressed [`sex_build::cache::BuildCache`] (restoring cached artifacts via
/// hardlink/copy without re-invoking `cargo` or `scan_file` when inputs match).
pub fn run_fast_build(root: &Path, spec_path: &Path, policy: &FastCompilePolicy) -> Result<FastBuildReport, String> {
    use sex_build::cache::{sha256, ArtifactKey, BuildCache, CachePolicy, RestoreMode};
    let t0 = std::time::Instant::now();
    let spec_text = fs::read_to_string(spec_path)
        .map_err(|e| format!("[FAIL] read {}: {e}", spec_path.display()))?;
    let spec = parse_toml(&spec_text)?;
    let default_target = spec
        .get("spec")
        .and_then(|s| s.get("target"))
        .or_else(|| spec.get("target"))
        .and_then(Value::as_str)
        .unwrap_or("x86_64-sex.json");
    let stages = spec
        .get("stage")
        .and_then(Value::as_array)
        .ok_or_else(|| "[FAIL] no stages declared in spec".to_string())?;

    let blobs_dir = policy.cache_dir.join("blobs");
    fs::create_dir_all(&blobs_dir).map_err(|e| e.to_string())?;
    let mut cache = BuildCache::new(CachePolicy {
        max_bytes: 512 * 1024 * 1024,
        max_entries: 256,
        restore_mode: RestoreMode::CoWReflink,
        allow_hardlink_fallback: true,
    });

    let mut manifest_stages: Vec<&Table> = Vec::new();
    for s in stages {
        if let Some(t) = s.as_table() {
            if t.get("action").and_then(Value::as_str) == Some("cargo_manifest") {
                manifest_stages.push(t);
            }
        }
    }

    let workspace_digest = workspace_inputs_digest(root);
    let mut cache_hits = 0usize;
    let mut compiled = 0usize;
    let mut parallel_waves = 0usize;
    let jobs_str = policy.parallel_jobs.to_string();

    for wave in manifest_stages.chunks(policy.parallel_jobs.max(1)) {
        parallel_waves += 1;
        let mut to_build: Vec<(&Table, ArtifactKey, std::path::PathBuf, String, String, String, String, String)> = Vec::new();
        for stage in wave {
            let manifest = stage.get("manifest").and_then(Value::as_str).ok_or("[FAIL] missing manifest")?;
            let src = stage.get("source_artifact").and_then(Value::as_str).ok_or("[FAIL] missing source_artifact")?;
            let dst = stage.get("dest_artifact").and_then(Value::as_str).ok_or("[FAIL] missing dest_artifact")?;
            let target = stage.get("target").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(default_target);
            let profile = stage.get("profile").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("release");
            let std_arg = stage.get("build_std").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("core,compiler_builtins,alloc");
            let extra_rf = extract_stage_rustflags(stage)?;
            let group = match target {
                "x86_64-sex-app.json" => "programs",
                "x86_64-sex-std.json" => "std",
                _ => "servers",
            };
            let rf = policy.rustflags_for(root, group, &format!("-C relocation-model=pic -C link-arg=-pie {extra_rf}"));
            let manifest_path = root.join(manifest);
            let mut key_material = Vec::new();
            key_material.extend_from_slice(&workspace_digest);
            key_material.extend_from_slice(manifest.as_bytes());
            key_material.extend_from_slice(target.as_bytes());
            key_material.extend_from_slice(profile.as_bytes());
            key_material.extend_from_slice(std_arg.as_bytes());
            key_material.extend_from_slice(rf.as_bytes());
            if let Some(pkg_dir) = manifest_path.parent() {
                hash_tree_inputs(pkg_dir, root, &mut key_material);
            }
            let key = ArtifactKey(sha256(&key_material));
            let blob = blobs_dir.join(format!("{}.bin", key.0.to_hex()));

            if blob.is_file() {
                if let Some(parent) = root.join(dst).parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::remove_file(root.join(dst));
                if fs::hard_link(&blob, root.join(dst)).is_err() {
                    fs::copy(&blob, root.join(dst)).map_err(|e| e.to_string())?;
                }
                let _ = cache.lookup(&key);
                cache_hits += 1;
            } else {
                to_build.push((stage, key, blob, manifest.to_string(), src.to_string(), dst.to_string(), format!("{target}|{profile}|{std_arg}"), rf));
            }
        }

        if !to_build.is_empty() {
            let results: std::sync::Mutex<Vec<Result<(ArtifactKey, std::path::PathBuf, String, u64), String>>> =
                std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for item in &to_build {
                    let results_ref = &results;
                    let jobs_ref = jobs_str.as_str();
                    s.spawn(move || {
                        let (_, key, blob, manifest, src, dst, meta, rf) = item;
                        let mut parts = meta.split('|');
                        let target = parts.next().unwrap_or("x86_64-sex.json");
                        let profile = parts.next().unwrap_or("release");
                        let std_arg = parts.next().unwrap_or("core,compiler_builtins,alloc");
                        let build_std = format!("build-std={std_arg}");
                        let args = [
                            "build", "--locked", "-Z", build_std.as_str(),
                            "-Z", "build-std-features=compiler-builtins-mem",
                            "--manifest-path", manifest.as_str(),
                            "--target", target,
                            "--profile", profile,
                        ];
                        let envs = [("RUSTFLAGS", rf.as_str()), ("CARGO_BUILD_JOBS", jobs_ref)];
                        let res = os::run_tool_streaming("cargo", &args, root, &envs, &["__CARGO_TESTS_ONLY_SRC_ROOT"])
                            .map_err(|e| format!("[FAIL] cargo build {manifest}: {e}"))
                            .and_then(|rc| {
                                if rc != 0 {
                                    Err(format!("[FAIL] cargo build {manifest} exited {rc}"))
                                } else {
                                    copy_artifact(root, src, dst)?;
                                    let bytes = fs::read(root.join(dst)).unwrap_or_default();
                                    let _ = fs::write(blob, &bytes);
                                    Ok((*key, blob.clone(), manifest.clone(), bytes.len() as u64))
                                }
                            });
                        results_ref.lock().unwrap().push(res);
                    });
                }
            });
            for res in results.into_inner().unwrap() {
                let (key, _blob, name, len) = res?;
                cache.insert(key, &name, sex_build::dag::CompileStage::Link, key.0, len, 100);
                compiled += 1;
            }
        }
    }

    let _ = fs::write(
        policy.cache_dir.join("telemetry.txt"),
        cache.telemetry().to_manifest_string(),
    );
    Ok(FastBuildReport {
        stages_total: manifest_stages.len(),
        cache_hits,
        compiled,
        parallel_waves,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Complete pure-Rust equivalent of `./scripts/entrypoint_build.sh`.
pub fn run_entrypoint(root: &Path) -> Result<(), String> {
    let canon_root = fs::canonicalize(root).map_err(|e| {
        format!(
            "[FAIL] cannot resolve repository root {}: {e}",
            root.display()
        )
    })?;
    let build_root = canon_root.join("tools/sexbuild").display().to_string();
    let spec_path = canon_root.join("sexos_build_spec.toml");

    println!("[SEXOS ENTRYPOINT] BUILD_ROOT={build_root}");
    if !spec_path.is_file() {
        return Err(format!(
            "[FAIL] missing build spec: {}",
            spec_path.display()
        ));
    }

    // 1) Pre-compile architectural, target, and TLS gates
    check_architectural_truth(&canon_root, false, None, (0, 1))?;
    check_nonunix_target(&canon_root)?;
    check_tls_platform(&canon_root)?;

    // 2) ABI/PKRU/FSM source guard (`sexos_pipeline.sh`)
    run_pipeline_guard(&canon_root, true)?;

    // 3) Contract & deterministic SilkBar gates + snapshot freeze
    validate_contract(&canon_root)?;
    validate_silk_de_gates(&canon_root)?;

    let spec_raw = fs::read_to_string(&spec_path)
        .map_err(|e| format!("[FAIL] read {}: {e}", spec_path.display()))?;
    let spec = parse_toml(&spec_raw)?;
    let (contract_snap, abi_snap) = verify_abi_inputs_and_freeze(&canon_root, &spec, &build_root)?;

    // 4) Execute sealed linear build trace
    let sealed_env = [
        ("SEXOS_ENTRYPOINT_ACTIVE", "1"),
        ("SEXOS_TRACE_ACTIVE", "1"),
        ("SEXOS_BUILD_ROOT", build_root.as_str()),
        ("SEXOS_CONTRACT_SNAPSHOT", contract_snap.as_str()),
        ("SEXOS_ABI_SNAPSHOT", abi_snap.as_str()),
        (
            "SEXOS_BUILD_SPEC",
            spec_path.to_str().unwrap_or("sexos_build_spec.toml"),
        ),
    ];
    run_trace_inner(&canon_root, &spec_path, true, &sealed_env)?;

    // 5) Build-time verification: staged `linen` must carry `linen.sexfiles100.audit.begin`
    let linen_path = canon_root.join("iso_root/servers/linen");
    let linen_bytes = fs::read(&linen_path)
        .map_err(|_| "[FAIL] [SEXOS ENTRYPOINT] ERROR: staged linen missing".to_string())?;
    let marker = b"linen.sexfiles100.audit.begin";
    if !linen_bytes.windows(marker.len()).any(|w| w == marker) {
        return Err(
            "[FAIL] [SEXOS ENTRYPOINT] ERROR: staged linen missing sexfiles100 markers".to_string(),
        );
    }
    println!("[SEXOS ENTRYPOINT] verification: staged linen markers present");
    println!("[SEXOS ENTRYPOINT] success");
    Ok(())
}

/// Complete pure-Rust equivalent of `./scripts/sexos_build_trace.sh <spec.toml>`.
pub fn run_trace(root: &Path, spec_path: &Path) -> Result<(), String> {
    if os::env_var("SEXOS_TRACE_ACTIVE").as_deref() != Some("1") {
        return Err(
            "[FAIL] sexbuild trace is sealed. invoke via `sexbuild` (or set SEXOS_TRACE_ACTIVE=1 in harness)"
                .to_string(),
        );
    }
    run_trace_inner(root, spec_path, true, &[])
}

fn extract_stage_rustflags(stage: &Table) -> Result<String, String> {
    match stage.get("rustflags") {
        None => Ok(String::new()),
        Some(Value::String(s)) => {
            if s.contains('\n') || s.contains('\r') {
                Err("invalid stage rustflags".to_string())
            } else {
                Ok(s.clone())
            }
        }
        Some(_) => Err("invalid stage rustflags".to_string()),
    }
}

/// The files a `cargo_manifest` stage checks for refused instruction bytes: its
/// `source_artifact`, then each path in `also_scan` (space-separated), which names the
/// other programs the same manifest links.
fn scan_targets(src: &str, stage: &Table) -> Vec<String> {
    let also = stage.get("also_scan").and_then(Value::as_str).unwrap_or("");
    std::iter::once(src).chain(also.split_whitespace()).map(str::to_string).collect()
}

/// Layouts in a row at which the same bytes must be refused before the search stops.
const FIXED_LAYOUTS: u32 = 8;

/// Tells a hit that no layout can move from a chance displacement. A displacement holds
/// other bytes at every layout; a refused triple made by the code itself (the end of one
/// instruction and the start of the next, or a constant) has the same bytes around it
/// each time. Searching 512 layouts for one of those costs a quarter of an hour and
/// cannot succeed.
#[derive(Default)]
struct FixedHits {
    kept: Option<std::collections::BTreeSet<String>>,
    layouts: u32,
}

impl FixedHits {
    /// Takes the hits of one layout (`KeyHit::near`). Answers the bytes of a hit seen
    /// at `FIXED_LAYOUTS` layouts in a row.
    fn seen<'a>(&mut self, near: impl Iterator<Item = &'a str>) -> Option<String> {
        let now: std::collections::BTreeSet<String> = near.map(str::to_string).collect();
        let kept = match self.kept.take() {
            Some(kept) => kept.intersection(&now).cloned().collect(),
            None => now.clone(),
        };
        if kept.is_empty() {
            (self.kept, self.layouts) = (Some(now), 1);
            return None;
        }
        self.layouts += 1;
        let first = kept.iter().next().cloned();
        self.kept = Some(kept);
        first.filter(|_| self.layouts >= FIXED_LAYOUTS)
    }
}

/// Match the shell driver's opt-in Wild policy. The default keeps RUSTFLAGS byte-for-byte
/// identical; Wild is selected only for groups named by SEXOS_WILD_GROUPS (or when
/// `SEXOS_LINKER=auto` and `ld.wild` is installed).
fn apply_linker_hook(root: &Path, group: &str, rustflags: String) -> Result<String, String> {
    let mode = os::env_var("SEXOS_LINKER").unwrap_or_else(|| "rust-lld".to_string());
    if mode == "rust-lld" {
        return Ok(rustflags);
    }
    if mode == "auto" {
        let binary = os::env_var("SEXOS_WILD_BIN")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("target/wild/bin/ld.wild"));
        let binary = if binary.is_absolute() { binary } else { root.join(binary) };
        if binary.is_file() {
            return Ok(format!("-C linker={} {rustflags}", binary.display()));
        }
        return Ok(rustflags);
    }
    if mode != "wild" {
        return Err(format!("[FAIL] unsupported SEXOS_LINKER: {mode}"));
    }
    let groups = os::env_var("SEXOS_WILD_GROUPS").unwrap_or_else(|| "programs".to_string());
    let mut enabled = false;
    for item in groups.split(',').filter(|item| !item.is_empty()) {
        match item {
            "programs" | "std" | "servers" | "kernel" => enabled |= item == group,
            "all" => enabled = true,
            other => {
                return Err(format!(
                    "[FAIL] unsupported SEXOS_WILD_GROUPS entry: {other}"
                ))
            }
        }
    }
    if !enabled {
        return Ok(rustflags);
    }
    let binary = os::env_var("SEXOS_WILD_BIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("target/wild/bin/ld.wild"));
    let binary = if binary.is_absolute() {
        binary
    } else {
        root.join(binary)
    };
    if !binary.is_file() {
        return Err(format!(
            "[FAIL] SEXOS_LINKER=wild requested, missing executable {} (run scripts/install_wild.sh)",
            binary.display()
        ));
    }
    Ok(format!("-C linker={} {rustflags}", binary.display()))
}

fn run_trace_inner(
    root: &Path,
    spec_path: &Path,
    _trace_sealed: bool,
    extra_base_env: &[(&str, &str)],
) -> Result<(), String> {
    if !spec_path.is_file() {
        return Err(format!(
            "[FAIL] missing build spec: {}",
            spec_path.display()
        ));
    }
    let spec_text = fs::read_to_string(spec_path)
        .map_err(|e| format!("[FAIL] read {}: {e}", spec_path.display()))?;
    let spec = parse_toml(&spec_text)?;

    let default_target = spec
        .get("spec")
        .and_then(|s| s.get("target"))
        .or_else(|| spec.get("target"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "[FAIL] missing target in spec".to_string())?;

    // Enforce `[forbidden_env]` vars and prefixes
    let current_env = os::env_vars();
    if let Some(fenv) = spec.get("forbidden_env").and_then(Value::as_table) {
        if let Some(vars) = fenv.get("vars").and_then(Value::as_array) {
            for v in vars.iter().filter_map(Value::as_str) {
                if current_env.iter().any(|(k, _)| k == v) {
                    return Err(format!("[FAIL] forbidden branching env detected: {v}"));
                }
            }
        }
        if let Some(prefixes) = fenv.get("prefixes").and_then(Value::as_array) {
            for pfx in prefixes.iter().filter_map(Value::as_str) {
                if current_env.iter().any(|(k, _)| k.starts_with(pfx)) {
                    return Err(format!(
                        "[FAIL] forbidden conditional compilation surface: {pfx}*"
                    ));
                }
            }
        }
    }

    let allowed_crates: BTreeSet<String> = spec
        .get("allowed")
        .and_then(|a| a.get("crates"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let stages = spec
        .get("stage")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "[FAIL] no stages declared in spec".to_string())?;

    // Cache `std_overlay` preparation across `x86_64-sex-std.json` stages in the same run
    let mut cached_std_src: Option<String> = None;

    println!("[SEXOS TRACE] deterministic sequence start");
    for stage_val in stages {
        let stage = stage_val
            .as_table()
            .ok_or_else(|| "[FAIL] malformed stage table".to_string())?;
        let sid = stage.get("id").and_then(Value::as_str).unwrap_or("");
        println!("[TRACE] stage={sid}");
        let action = stage
            .get("action")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "[FAIL] stage missing action".to_string())?;

        match action {
            "prep_iso_root" => {
                let _ = fs::remove_dir_all(root.join("iso_root"));
                let _ = fs::remove_dir_all(root.join("target/build-consumed-inputs"));
                for sub in ["servers", "apps", "programs", "boot/limine"] {
                    fs::create_dir_all(root.join("iso_root").join(sub))
                        .map_err(|e| format!("[FAIL] mkdir iso_root/{sub}: {e}"))?;
                }
            }
            "copy_limine" => {
                let dst_dir = root.join("iso_root/boot/limine");
                fs::create_dir_all(&dst_dir).map_err(|e| e.to_string())?;
                for name in [
                    "limine-bios-cd.bin",
                    "limine-uefi-cd.bin",
                    "limine-bios.sys",
                ] {
                    let s = root.join("limine").join(name);
                    let d = dst_dir.join(name);
                    fs::copy(&s, &d).map_err(|e| format!("[FAIL] copy {}: {e}", s.display()))?;
                }
                patch_limine_paths(&[
                    dst_dir.join("limine-bios-cd.bin"),
                    dst_dir.join("limine-bios.sys"),
                ])?;
            }
            "cargo_pkg" => {
                let pkg = stage
                    .get("package")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_pkg missing package".to_string())?;
                let src = stage
                    .get("source_artifact")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_pkg missing source_artifact".to_string())?;
                let dst = stage
                    .get("dest_artifact")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_pkg missing dest_artifact".to_string())?;
                let extra_rf = extract_stage_rustflags(stage)?;
                if !allowed_crates.contains(pkg) {
                    return Err(format!("[FAIL] package not in whitelist: {pkg}"));
                }

                // Exact RUSTFLAGS formatting matching `sexos_build_trace.sh` line 86
                let rf = apply_linker_hook(
                    root,
                    "kernel",
                    format!("-C link-arg=-Tkernel/linker.ld {extra_rf}"),
                )?;
                let mut envs: Vec<(&str, &str)> = extra_base_env.to_vec();
                envs.push(("RUSTFLAGS", rf.as_str()));

                let rc = os::run_tool_streaming(
                    "cargo",
                    &[
                        "build",
                        "--locked",
                        "-Z",
                        "build-std=core,compiler_builtins,alloc",
                        "-Z",
                        "build-std-features=compiler-builtins-mem",
                        "--package",
                        pkg,
                        "--target",
                        default_target,
                        "--release",
                    ],
                    root,
                    &envs,
                    &["__CARGO_TESTS_ONLY_SRC_ROOT"],
                )
                .map_err(|e| format!("[FAIL] cargo build {pkg}: {e}"))?;
                if rc != 0 {
                    return Err(format!("[FAIL] cargo build --package {pkg} exited {rc}"));
                }
                copy_artifact(root, src, dst)?;
            }
            "cargo_manifest" => {
                let manifest = stage
                    .get("manifest")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_manifest missing manifest".to_string())?;
                let src = stage
                    .get("source_artifact")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_manifest missing source_artifact".to_string())?;
                let dst = stage
                    .get("dest_artifact")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] cargo_manifest missing dest_artifact".to_string())?;
                let extra_rf = extract_stage_rustflags(stage)?;
                let stage_target = stage
                    .get("target")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_target);
                let stage_std = stage
                    .get("build_std")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("core,compiler_builtins,alloc");
                let stage_profile = stage
                    .get("profile")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("release");

                if !allowed_crates.contains(manifest) {
                    return Err(format!("[FAIL] manifest not in whitelist: {manifest}"));
                }

                receipts::begin(root, stage)?;

                let std_src_val: Option<String> = if stage_target == "x86_64-sex-std.json" {
                    if cached_std_src.is_none() {
                        let lib = prepare_sex_std_source(root, None)?;
                        cached_std_src = Some(lib.display().to_string());
                    }
                    cached_std_src.clone()
                } else {
                    None
                };

                let build_std_arg = format!("build-std={stage_std}");
                let cargo_args = [
                    "build",
                    "--locked",
                    "-Z",
                    build_std_arg.as_str(),
                    "-Z",
                    "build-std-features=compiler-builtins-mem",
                    "--manifest-path",
                    manifest,
                    "--target",
                    stage_target,
                    "--profile",
                    stage_profile,
                ];

                let group = match stage_target {
                    "x86_64-sex-app.json" => "programs",
                    "x86_64-sex-std.json" => "std",
                    _ => "servers",
                };
                let rf0 = apply_linker_hook(
                    root,
                    group,
                    format!("-C relocation-model=pic -C link-arg=-pie {extra_rf}"),
                )?;
                let mut envs0: Vec<(&str, &str)> = extra_base_env.to_vec();
                envs0.push(("RUSTFLAGS", rf0.as_str()));
                let mut unsets0: Vec<&str> = Vec::new();
                if let Some(ref sroot) = std_src_val {
                    envs0.push(("__CARGO_TESTS_ONLY_SRC_ROOT", sroot.as_str()));
                } else {
                    unsets0.push("__CARGO_TESTS_ONLY_SRC_ROOT");
                }

                // One cargo build at a layout (None = the default layout). Programs read
                // SEX_LAYOUT_SEED in build.rs; services get the same shuffle as link args.
                let build_at = |seed: Option<u32>| -> Result<(), String> {
                    let Some(seed) = seed else {
                        let rc =
                            os::run_tool_streaming("cargo", &cargo_args, root, &envs0, &unsets0)
                                .map_err(|e| format!("[FAIL] cargo build {manifest}: {e}"))?;
                        return if rc == 0 {
                            Ok(())
                        } else {
                            Err(format!("[FAIL] cargo build {manifest} exited {rc}"))
                        };
                    };
                    let shuffle = if stage_target != "x86_64-sex-app.json"
                        && stage_target != "x86_64-sex-std.json"
                    {
                        format!(
                            "-C link-arg=--shuffle-sections=.rodata*={seed} -C link-arg=--shuffle-sections=.text*={seed}"
                        )
                    } else {
                        String::new()
                    };
                    let rf_retry = apply_linker_hook(
                        root,
                        group,
                        format!("-C relocation-model=pic -C link-arg=-pie {extra_rf} {shuffle}"),
                    )?;
                    let seed_str = seed.to_string();
                    let mut envs_retry: Vec<(&str, &str)> = extra_base_env.to_vec();
                    envs_retry.push(("SEX_LAYOUT_SEED", seed_str.as_str()));
                    envs_retry.push(("RUSTFLAGS", rf_retry.as_str()));
                    if let Some(ref sroot) = std_src_val {
                        envs_retry.push(("__CARGO_TESTS_ONLY_SRC_ROOT", sroot.as_str()));
                    }
                    let rc_retry =
                        os::run_tool_streaming("cargo", &cargo_args, root, &envs_retry, &unsets0)
                            .map_err(|e| format!("[FAIL] cargo retry {manifest}: {e}"))?;
                    if rc_retry != 0 {
                        return Err(format!(
                            "[FAIL] cargo build {manifest} (seed={seed}) exited {rc_retry}"
                        ));
                    }
                    Ok(())
                };

                // Key-bytes check + layout seed retry, as scripts/sexos_build_trace.sh: the
                // last clean seed (`<binary>.layout-seed`) is sticky and tried first; only
                // when it holds a refused byte does the search start from the default layout.
                let src_path = root.join(src);
                // Every program this manifest links, not only the one the stage copies:
                // the others are staged by copy_file and would go unscanned.
                let scanned = scan_targets(src, stage);
                let scan_all = || -> Result<Vec<(String, crate::elf_keys::KeyHit)>, String> {
                    let mut hits = Vec::new();
                    for path in &scanned {
                        for hit in scan_file(&root.join(path), false)? {
                            hits.push((path.clone(), hit));
                        }
                    }
                    Ok(hits)
                };
                let seed_file = root.join(format!("{src}.layout-seed"));
                let saved = std::fs::read_to_string(&seed_file)
                    .ok()
                    .and_then(|t| t.trim().parse::<u32>().ok())
                    .filter(|s| *s > 0);
                let mut done = false;
                if let Some(saved) = saved {
                    build_at(Some(saved))?;
                    if scan_all()?.is_empty() {
                        println!("[layout] {src}: clean at saved SEX_LAYOUT_SEED={saved}");
                        done = true;
                    } else {
                        println!("[layout] {src}: saved SEX_LAYOUT_SEED={saved} no longer clean, searching again");
                    }
                }
                if !done {
                    build_at(None)?;
                    let mut seed = 0u32;
                    let mut fixed = FixedHits::default();
                    loop {
                        let hits = scan_all()?;
                        if hits.is_empty() {
                            break;
                        }
                        for (path, h) in &hits {
                            println!("{path}: {} {:#x}  {}", h.region, h.address_or_offset, h.near);
                        }
                        if let Some(bytes) = fixed.seen(hits.iter().map(|(_, h)| h.near.as_str())) {
                            return Err(format!(
                                "[FAIL] {src} holds the same refused bytes at {FIXED_LAYOUTS} layouts in a row ({bytes}): this is fixed code, not a displacement, and no layout moves it"
                            ));
                        }
                        seed += 1;
                        if seed > 512 {
                            return Err(format!(
                                "[FAIL] {src} holds a refused instruction at every layout tried"
                            ));
                        }
                        println!("[layout] {src}: linking again with SEX_LAYOUT_SEED={seed}");
                        build_at(Some(seed))?;
                    }
                    let _ = std::fs::write(&seed_file, format!("{seed}\n"));
                }

                copy_artifact(root, src, dst)?;
                receipts::finish(root, stage)?;
            }
            "sysroot_program" => {
                // C/C++ programs: an ordinary CMake project linked by the SexOS sysroot
                // (scripts/build_sysroot_program.sh, shared with the shell builder).
                let field = |k: &str| {
                    stage
                        .get(k)
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("[FAIL] sysroot_program missing {k}"))
                };
                let (project, program, dst) = (
                    field("project")?,
                    field("program")?,
                    field("dest_artifact")?,
                );
                let rc = os::run_tool_streaming(
                    "bash",
                    &["scripts/build_sysroot_program.sh", project, program, dst],
                    root,
                    extra_base_env,
                    &[],
                )
                .map_err(|e| format!("[FAIL] sysroot_program {program}: {e}"))?;
                if rc != 0 {
                    return Err(format!("[FAIL] sysroot_program {program} exited {rc}"));
                }
            }
            "copy_file" => {
                let src = stage
                    .get("src")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] copy_file missing src".to_string())?;
                let dst = stage
                    .get("dst")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "[FAIL] copy_file missing dst".to_string())?;
                copy_artifact(root, src, dst)?;
            }
            "wifi_firmware" => {
                run_wifi_stage(root)?;
            }
            "nvidia_firmware" => {
                run_nvidia_stage(root)?;
            }
            // The three stages below follow scripts/sexos_build_trace.sh step for step,
            // so both builders produce the same image (Rust image builder parity).
            "splicy_studio" => {
                // SEXOS_SPLICY_STUDIO names a prebuilt binary; otherwise build it when the
                // submodule is checked out. Without it the launcher tile falls back to splicy.
                let target_dir =
                    os::env_var("SEXOS_SPLICY_STUDIO_TARGET_DIR").unwrap_or_else(|| {
                        root.join("target/splicy-studio")
                            .to_string_lossy()
                            .into_owned()
                    });
                let mut studio = os::env_var("SEXOS_SPLICY_STUDIO").unwrap_or_default();
                if studio.is_empty() && root.join("apps/splicy-studio/Cargo.toml").is_file() {
                    let mut envs: Vec<(&str, &str)> = extra_base_env.to_vec();
                    envs.push(("CARGO_TARGET_DIR", target_dir.as_str()));
                    let rc = os::run_tool_streaming(
                        "bash",
                        &["scripts/build_splicy_studio.sh"],
                        root,
                        &envs,
                        &[],
                    )
                    .map_err(|e| format!("[FAIL] splicy_studio: {e}"))?;
                    if rc != 0 {
                        return Err(format!("[FAIL] splicy_studio exited {rc}"));
                    }
                    studio = format!("{target_dir}/x86_64-sex-std/release/splicy-studio");
                }
                let dst = root.join("iso_root/programs/splicy-studio");
                if !studio.is_empty() && Path::new(&studio).is_file() {
                    if let Some(dir) = dst.parent() {
                        std::fs::create_dir_all(dir)
                            .map_err(|e| format!("[FAIL] splicy_studio: {e}"))?;
                    }
                    std::fs::copy(&studio, &dst)
                        .map_err(|e| format!("[FAIL] splicy_studio copy: {e}"))?;
                    let size = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
                    println!("[splicy.studio] staged {size} bytes");
                } else {
                    let _ = std::fs::remove_file(&dst);
                    println!("[splicy.studio] note: apps/splicy-studio not checked out; /bin/splicy-studio left out");
                }
            }
            "sof_firmware" => {
                // Pinned, SHA-256 checked sof-bin as one pack; an offline build packs nothing.
                let rc = os::run_tool_streaming(
                    "bash",
                    &["scripts/fetch_sof_firmware.sh", "target/sof-firmware"],
                    root,
                    extra_base_env,
                    &[],
                )
                .map_err(|e| format!("[FAIL] sof_firmware fetch: {e}"))?;
                if rc != 0 {
                    println!("[sof.firmware] note: fetch incomplete; the pack is empty");
                }
                let rc = os::run_tool_streaming(
                    "python3",
                    &[
                        "scripts/make_sof_firmware_pack.py",
                        "--firmware",
                        "target/sof-firmware",
                        "--out",
                        "iso_root/firmware/sof.pack",
                    ],
                    root,
                    extra_base_env,
                    &[],
                )
                .map_err(|e| format!("[FAIL] sof_firmware pack: {e}"))?;
                if rc != 0 {
                    return Err(format!("[FAIL] sof_firmware pack exited {rc}"));
                }
            }
            "font_pack" => {
                std::fs::create_dir_all(root.join("iso_root/firmware"))
                    .map_err(|e| format!("[FAIL] font_pack: {e}"))?;
                let rc = os::run_tool_streaming(
                    "cargo",
                    &[
                        "run",
                        "-q",
                        "--release",
                        "-p",
                        "sex-font",
                        "--example",
                        "make_font_pack",
                        "--",
                        "iso_root/firmware/fonts.pack",
                    ],
                    root,
                    extra_base_env,
                    &[],
                )
                .map_err(|e| format!("[FAIL] font_pack: {e}"))?;
                if rc != 0 {
                    return Err(format!("[FAIL] font_pack exited {rc}"));
                }
            }
            "boot_image" => {
                if os::env_var("SEXOS_RECORDER").as_deref() == Some("1") {
                    run_recorder_prep(root, extra_base_env)?;
                }
                make_boot_image(&root.join("iso_root"), &root.join("iso_root/boot.img"))?;
            }
            "package_iso" => {
                build_iso(&root.join("iso_root"), &root.join("sexos-v1.0.0.iso"))?;
            }
            "limine_bios_install" => {
                bios_install_default(&root.join("sexos-v1.0.0.iso"), root)?;
            }
            other => {
                return Err(format!(
                    "[FAIL] undeclared/unsupported action in spec: {other}"
                ));
            }
        }
    }

    println!("[SEXOS TRACE] deterministic sequence complete");
    Ok(())
}

fn copy_artifact(root: &Path, src: &str, dst: &str) -> Result<(), String> {
    let s = root.join(src);
    let d = root.join(dst);
    if let Some(parent) = d.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::copy(&s, &d).map_err(|e| format!("[FAIL] cp {} -> {}: {e}", s.display(), d.display()))?;
    Ok(())
}

fn run_recorder_prep(root: &Path, extra_base_env: &[(&str, &str)]) -> Result<(), String> {
    let ffmpeg_prefix = os::env_var("SEXOS_FFMPEG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("target/ffmpeg"));
    let marker = ffmpeg_prefix.join("sexos-recording-v1");
    let marker_val = fs::read_to_string(&marker).unwrap_or_default();
    if marker_val.trim() != "1" {
        return Err("[FAIL] recorder requires explicit encoder profile".to_string());
    }
    // Build `apps/record/Cargo.toml` directly via Cargo (replaces `scripts/build_record.sh`)
    let target_dir =
        os::env_var("SEXOS_RECORD_TARGET_DIR").unwrap_or_else(|| "target/record".to_string());
    let rf = apply_linker_hook(
        root,
        "programs",
        "-C relocation-model=pic -C link-arg=-pie".to_string(),
    )?;
    let mut envs: Vec<(&str, &str)> = extra_base_env.to_vec();
    envs.push(("SEXOS_RECORDER", "1"));
    envs.push(("CARGO_TARGET_DIR", target_dir.as_str()));
    envs.push(("RUSTFLAGS", rf.as_str()));
    let rc = os::run_tool_streaming(
        "cargo",
        &[
            "build",
            "--locked",
            "-Z",
            "build-std=core,compiler_builtins,alloc",
            "-Z",
            "build-std-features=compiler-builtins-mem",
            "--manifest-path",
            "apps/record/Cargo.toml",
            "--target",
            "x86_64-sex-app.json",
            "--release",
        ],
        root,
        &envs,
        &[],
    )
    .map_err(|e| e.to_string())?;
    if rc != 0 {
        return Err(format!("[FAIL] recorder cargo build exited {rc}"));
    }
    copy_artifact(
        root,
        &format!("{target_dir}/x86_64-sex-app/release/record"),
        "iso_root/programs/record",
    )?;
    let cfg_path = root.join("iso_root/limine.cfg");
    let cfg_text = fs::read_to_string(&cfg_path).map_err(|e| e.to_string())?;
    let anchor = "    MODULE_PATH=boot:///apps/hello";
    if !cfg_text.contains(anchor) || cfg_text.contains("/programs/record") {
        return Err("[FAIL] unexpected limine.cfg state for recorder injection".to_string());
    }
    let updated = cfg_text.replace(
        anchor,
        &format!("{anchor}\n    MODULE_PATH=boot:///programs/record"),
    );
    fs::write(&cfg_path, updated).map_err(|e| e.to_string())?;
    strip_recording_boot(
        &root.join("iso_root"),
        &root.join("iso_root/recording-stripping.json"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_str_unique;

    /// The shell build (`scripts/entrypoint_build.sh`) and this builder pin the same
    /// ABI inputs, and each one is a file: a kernel file renamed in one list only once
    /// passed every change-scoped run and failed the nightly image build.
    /// Maze shipped with WRPKRU bytes inside a `lea` displacement (merge group runs
    /// 51612273617 and 51612283467): only `web` was scanned, the manifest's other
    /// programs were not. Every program copied out of a build directory must be scanned
    /// by the stage that links it.
    #[test]
    fn a_hit_no_layout_moves_stops_the_search_and_a_moving_one_does_not() {
        // A displacement: other bytes around the triple at every layout.
        let mut moving = FixedHits::default();
        for seed in 0..64 {
            let near = format!("48 8d 05 [0f 01 ef] {seed:02x}");
            assert_eq!(moving.seen([near.as_str()].into_iter()), None);
        }
        // Fixed code next to a hit that moves: found at the eighth layout in a row.
        let mut fixed = FixedHits::default();
        let rol_add = "c1 c3 [0f 01 ef] 89 d8";
        for seed in 1..FIXED_LAYOUTS {
            let other = format!("e8 [0f 01 ef] {seed:02x}");
            assert_eq!(fixed.seen([rol_add, other.as_str()].into_iter()), None);
        }
        assert_eq!(fixed.seen([rol_add].into_iter()), Some(rol_add.to_string()));
        // A clean stretch of other hits in between starts the count again.
        let mut broken = FixedHits::default();
        for _ in 1..FIXED_LAYOUTS {
            assert_eq!(broken.seen([rol_add].into_iter()), None);
        }
        assert_eq!(broken.seen(["90 [0f 01 ef] 90"].into_iter()), None);
        assert_eq!(broken.seen([rol_add].into_iter()), None);
    }

    #[test]
    fn a_stage_scans_every_program_its_manifest_links() {
        let stage = parse_toml(
            "[[stage]]\nid = \"b\"\nsource_artifact = \"t/web\"\nalso_scan = \"t/maze  t/chess\"\n",
        )
        .unwrap();
        let stage = stage.get("stage").and_then(Value::as_array).unwrap()[0].as_table().unwrap();
        assert_eq!(scan_targets("t/web", stage), ["t/web", "t/maze", "t/chess"]);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec = parse_toml(&fs::read_to_string(root.join("sexos_build_spec.toml")).unwrap()).unwrap();
        let stages = spec.get("stage").and_then(Value::as_array).unwrap();
        let text = |stage: &Table, key: &str| stage.get(key).and_then(Value::as_str).map(str::to_string);
        let mut scanned = BTreeSet::new();
        for stage in stages.iter().filter_map(Value::as_table) {
            if let Some(src) = text(stage, "source_artifact") {
                scanned.extend(scan_targets(&src, stage));
            }
        }
        for stage in stages.iter().filter_map(Value::as_table) {
            let Some(src) = text(stage, "src") else { continue };
            let program = text(stage, "dst").is_some_and(|d| d.starts_with("iso_root/programs/") || d.starts_with("iso_root/servers/"));
            if program && src.starts_with("target/") {
                assert!(scanned.contains(&src), "{src} is staged but no build stage scans it (also_scan)");
            }
        }
    }

    #[test]
    fn abi_inputs_are_the_shell_builds_and_exist() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let shell = fs::read_to_string(root.join("scripts/entrypoint_build.sh")).unwrap();
        let list = shell
            .split("\nABI_INPUTS=(\n")
            .nth(1)
            .expect("ABI_INPUTS=( in the shell build");
        let list = list.split("\n)").next().unwrap();
        let mut shell: Vec<&str> = list.split_whitespace().collect();
        let mut ours: Vec<&str> = ABI_INPUTS.to_vec();
        shell.sort_unstable();
        ours.sort_unstable();
        assert_eq!(ours, shell);
        let mut unique_names = BTreeSet::new();
        for rel in ABI_INPUTS {
            assert!(root.join(rel).is_file(), "ABI input {rel} is not a file");
            assert!(
                unique_names.insert(abi_shard_filename(rel)),
                "ABI shard filename collision for {rel}"
            );
        }
        let shards = load_abi_pin_shards(&root).expect("load spec/abi_inputs.d");
        let mut expected_paths: Vec<&str> = ABI_INPUTS.to_vec();
        expected_paths.sort_unstable();
        let actual_paths: Vec<&str> = shards.iter().map(|(rel, _)| rel.as_str()).collect();
        assert_eq!(actual_paths, expected_paths);
        for (rel, line) in &shards {
            let digest = sha256_file_hex(&root.join(rel)).unwrap();
            assert_eq!(line, &format!("{digest}  {rel}"));
        }
    }

    #[test]
    fn abi_pin_shard_loader_rejects_malformed_inputs() {
        let dir = std::env::temp_dir().join(format!("sexbuild-abi-shard-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(load_abi_pin_shards(&dir).is_err());

        let shard_dir = dir.join(ABI_SHARDS_DIR);
        fs::create_dir_all(&shard_dir).unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        let h = "0".repeat(64);
        fs::write(shard_dir.join("README.md"), "ignored\n").unwrap();
        fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/b.rs\n")).unwrap();
        assert_eq!(
            load_abi_pin_shards(&dir).unwrap(),
            vec![("a/b.rs".to_string(), format!("{h}  a/b.rs"))]
        );

        fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/c.rs\n")).unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/b.rs\n\n")).unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        fs::write(shard_dir.join("a__b.rs.sha256"), "not-a-hash  a/b.rs\n").unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/b.rs\r\n")).unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/b.rs")).unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        fs::write(shard_dir.join("a__b.rs.sha256"), "").unwrap();
        assert!(load_abi_pin_shards(&dir).is_err());

        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;
            let bad_name = OsStr::from_bytes(b"bad-\xff.sha256");
            fs::write(shard_dir.join("a__b.rs.sha256"), format!("{h}  a/b.rs\n")).unwrap();
            // APFS rejects invalid UTF-8 filenames at creation time; ext4/tmpfs allows them.
            if fs::write(shard_dir.join(bad_name), format!("{h}  bad.rs\n")).is_ok() {
                assert!(load_abi_pin_shards(&dir).is_err());
                let _ = fs::remove_file(shard_dir.join(bad_name));
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trace_preserves_literal_escaped_empty_and_missing_flags_and_linker_hook() {
        let dir = std::env::temp_dir().join(format!("sexbuild-driver-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        fs::write(dir.join("artifact"), b"fixture").unwrap();

        // Mock `cargo` script recording exact `RUSTFLAGS` per invocation (just like `test_build_stage_flags.py`!)
        let mock_cargo = dir.join("bin/cargo");
        fs::write(
            &mock_cargo,
            "#!/bin/sh\nprintf '%s\\n' \"$RUSTFLAGS\" >> cargo_flags.txt\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&mock_cargo, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let spec = r#"
target = "x86_64-sex.json"
[allowed]
crates = ["fake/Cargo.toml", "kernel"]

[[stage]]
id = "s0"
action = "cargo_pkg"
package = "kernel"
source_artifact = "artifact"
dest_artifact = "out/s0"
rustflags = '--cfg getrandom_backend="custom" --cfg aes_force_soft'

[[stage]]
id = "s1"
action = "cargo_manifest"
manifest = "fake/Cargo.toml"
source_artifact = "artifact"
dest_artifact = "out/s1"
rustflags = "--cfg getrandom_backend=\"custom\""

[[stage]]
id = "s2"
action = "cargo_manifest"
manifest = "fake/Cargo.toml"
source_artifact = "artifact"
dest_artifact = "out/s2"
rustflags = ""

[[stage]]
id = "s3"
action = "cargo_manifest"
manifest = "fake/Cargo.toml"
source_artifact = "artifact"
dest_artifact = "out/s3"
"#;
        let spec_path = dir.join("spec.toml");
        fs::write(&spec_path, spec).unwrap();

        let orig_path = os::env_var("PATH").unwrap_or_default();
        let new_path = format!("{}:{orig_path}", dir.join("bin").display());

        // Run trace with mock cargo on PATH
        run_trace_inner(&dir, &spec_path, true, &[("PATH", new_path.as_str())]).unwrap();

        let recorded: Vec<String> = fs::read_to_string(dir.join("cargo_flags.txt"))
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(
            recorded,
            vec![
                "-C link-arg=-Tkernel/linker.ld --cfg getrandom_backend=\"custom\" --cfg aes_force_soft",
                "-C relocation-model=pic -C link-arg=-pie --cfg getrandom_backend=\"custom\"",
                "-C relocation-model=pic -C link-arg=-pie ",
                "-C relocation-model=pic -C link-arg=-pie ",
            ]
        );
        for i in 0..4 {
            assert!(dir.join(format!("out/s{i}")).is_file());
        }

        // Also test that consumed-input substitution during cargo is rejected!
        fs::create_dir_all(dir.join("iso_root/programs")).unwrap();
        fs::write(dir.join("iso_root/programs/moanplug"), b"orig-helper").unwrap();
        fs::write(
            &mock_cargo,
            "#!/bin/sh\nprintf 'tampered' > iso_root/programs/moanplug\n",
        )
        .unwrap();
        let tamper_spec = dir.join("tamper.toml");
        fs::write(
            &tamper_spec,
            r#"
target = "x86_64-sex.json"
[allowed]
crates = ["servers/sexfiles/Cargo.toml"]
[[stage]]
id = "build_sexfiles"
action = "cargo_manifest"
manifest = "servers/sexfiles/Cargo.toml"
source_artifact = "artifact"
dest_artifact = "out/sexfiles"
consumed_inputs = ["iso_root/programs/moanplug"]
"#,
        )
        .unwrap();
        let err =
            run_trace_inner(&dir, &tamper_spec, true, &[("PATH", new_path.as_str())]).unwrap_err();
        assert!(err.contains("consumed input changed during build stage"));
        let rec = parse_str_unique(
            &fs::read_to_string(dir.join("target/build-consumed-inputs/build_sexfiles.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(rec.get("complete").and_then(|v| v.as_bool()), Some(false));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_build_caches_parallel_cargo_manifest_stages_and_skips_rebuilds() {
        let dir = std::env::temp_dir().join(format!("sexbuild-fast-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::create_dir_all(dir.join("apps/a/src")).unwrap();
        fs::create_dir_all(dir.join("apps/b/src")).unwrap();
        fs::write(dir.join("apps/a/Cargo.toml"), b"[package]\nname=\"a\"\n").unwrap();
        fs::write(dir.join("apps/b/Cargo.toml"), b"[package]\nname=\"b\"\n").unwrap();
        fs::write(dir.join("art_a"), b"elf-a").unwrap();
        fs::write(dir.join("art_b"), b"elf-b").unwrap();

        let calls_log = dir.join("cargo_calls.txt");
        let mock_cargo = dir.join("bin/cargo");
        fs::write(
            &mock_cargo,
            format!("#!/bin/sh\nprintf '%s\\n' \"$CARGO_BUILD_JOBS\" >> {}\n", calls_log.display()),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&mock_cargo, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let spec = r#"
target = "x86_64-sex.json"
[[stage]]
id = "a"
action = "cargo_manifest"
manifest = "apps/a/Cargo.toml"
source_artifact = "art_a"
dest_artifact = "out/a"
[[stage]]
id = "b"
action = "cargo_manifest"
manifest = "apps/b/Cargo.toml"
source_artifact = "art_b"
dest_artifact = "out/b"
"#;
        let spec_path = dir.join("spec.toml");
        fs::write(&spec_path, spec).unwrap();

        let policy = FastCompilePolicy {
            parallel_jobs: 4,
            codegen_units: 8,
            thin_lto: true,
            use_wild_if_present: false,
            cache_dir: dir.join("cache"),
        };
        let rf = policy.rustflags_for(&dir, "servers", "-C relocation-model=pic");
        assert!(rf.contains("-C codegen-units=8"));
        assert!(rf.contains("-C lto=thin"));

        let orig_path = os::env_var("PATH").unwrap_or_default();
        std::env::set_var("PATH", format!("{}:{orig_path}", dir.join("bin").display()));
        let r1 = run_fast_build(&dir, &spec_path, &policy).unwrap();
        let r2 = run_fast_build(&dir, &spec_path, &policy).unwrap();
        std::env::set_var("PATH", orig_path.clone());

        assert_eq!(r1.stages_total, 2);
        assert_eq!(r1.compiled, 2);
        assert_eq!(r1.cache_hits, 0);
        assert_eq!(r1.parallel_waves, 1);

        assert_eq!(r2.stages_total, 2);
        assert_eq!(r2.compiled, 0);
        assert_eq!(r2.cache_hits, 2);
        assert_eq!(fs::read(dir.join("out/a")).unwrap(), b"elf-a");
        assert_eq!(fs::read(dir.join("out/b")).unwrap(), b"elf-b");
        assert_eq!(fs::read_to_string(&calls_log).unwrap().lines().count(), 2);

        // Editing a `.rs` file inside `apps/a/src` MUST invalidate ONLY `a`'s ArtifactKey.
        fs::write(dir.join("apps/a/src/lib.rs"), b"pub fn v() -> u32 { 1 }\n").unwrap();
        std::env::set_var("PATH", format!("{}:{orig_path}", dir.join("bin").display()));
        let r3 = run_fast_build(&dir, &spec_path, &policy).unwrap();
        std::env::set_var("PATH", orig_path.clone());
        assert_eq!(r3.compiled, 1, "modifying a/src/lib.rs must rebuild `a` cleanly");
        assert_eq!(r3.cache_hits, 1, "unmodified `b` remains a cache hit");

        // Editing `Cargo.lock` must invalidate all packages.
        fs::write(dir.join("Cargo.lock"), b"# lock v2\n").unwrap();
        std::env::set_var("PATH", format!("{}:{orig_path}", dir.join("bin").display()));
        let r4 = run_fast_build(&dir, &spec_path, &policy).unwrap();
        std::env::set_var("PATH", orig_path);
        assert_eq!(r4.compiled, 2, "modifying Cargo.lock must invalidate both stages");

        let _ = fs::remove_dir_all(&dir);
    }
}
