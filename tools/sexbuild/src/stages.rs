// SPDX-License-Identifier: GPL-3.0-only
//! `sexbuild stages`: every Rust stage of the image spec, one cargo run each, timed.
//!
//! The image build (`driver`) stops at the first failure and also packs, copies and
//! checks. This command only compiles, goes on after a failure and ends with a count,
//! so it answers "how much of the system builds here, and how long does it take".
//!
//! On a build machine each stage gets the image build's own cargo line (`-Z build-std`,
//! the target's .json file). `--backend cranelift` adds the one backend the compiler
//! on SexOS has, with the target copies that backend needs.
//!
//! On SexOS itself cargo is a stable-channel cargo: there is no `-Z` flag and no
//! network. The staged sysroot carries the libraries `-Z build-std` would make, so the
//! line is `cargo build --offline --target <name>`.
//!
//! `--sysroot DIR` rehearses that on a build machine: the SexOS line, with the staged
//! sysroot named (`scripts/selfbuild/stage_program_tree.py` makes one). With a tree
//! from `stage_whole_tree.py` as the root, it shows before any boot whether the stage
//! holds everything the build reads.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::os;
use crate::std_overlay::prepare_sex_std_source;
use crate::toml::{parse_str as parse_toml, Table, Value};

/// One cargo run.
#[derive(Debug, PartialEq, Eq)]
pub struct Line {
    pub id: String,
    pub args: Vec<String>,
    pub rustflags: String,
    /// The stage builds a std program (the std source overlay applies on a build machine).
    pub std: bool,
    /// Where the stage's program lands and where the image keeps it. A later stage
    /// may read the image's copy (Files pins the Moan plug-in it was built with).
    pub artifact: Option<(String, String)>,
}

fn text<'a>(stage: &'a Table, key: &str) -> Option<&'a str> {
    stage.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// The cargo line of a stage, or None for a stage that runs no cargo.
/// `native`: on SexOS. `target_folder`: where the target .json files are (build machine).
pub fn line(
    stage: &Table,
    default_target: &str,
    native: bool,
    backend: Option<&str>,
    target_folder: &Path,
) -> Option<Line> {
    let id = text(stage, "id")?.to_string();
    let extra = text(stage, "rustflags").unwrap_or("");
    let (what, target, build_std, profile, base) = match text(stage, "action")? {
        "cargo_manifest" => (
            vec!["--manifest-path".to_string(), text(stage, "manifest")?.to_string()],
            text(stage, "target").unwrap_or(default_target),
            text(stage, "build_std").unwrap_or("core,compiler_builtins,alloc"),
            text(stage, "profile").unwrap_or("release"),
            "-C relocation-model=pic -C link-arg=-pie",
        ),
        "cargo_pkg" => (
            vec!["--package".to_string(), text(stage, "package")?.to_string()],
            default_target,
            "core,compiler_builtins,alloc",
            "release",
            "-C link-arg=-Tkernel/linker.ld",
        ),
        _ => return None,
    };
    let mut args = vec!["build".to_string()];
    let mut rustflags = String::new();
    if native {
        // A target the compiler finds by name in its sysroot needs this flag.
        rustflags.push_str("-Zunstable-options ");
        args.push("--offline".to_string());
        args.extend(what);
        args.extend(["--target".to_string(), target.trim_end_matches(".json").to_string()]);
    } else {
        args.extend(["--locked", "-Z"].map(String::from));
        args.push(format!("build-std={build_std}"));
        args.extend(["-Z", "build-std-features=compiler-builtins-mem"].map(String::from));
        args.extend(what);
        args.extend(["--target".to_string(), target_folder.join(target).display().to_string()]);
    }
    args.extend(["--profile".to_string(), profile.to_string()]);
    rustflags.push_str(base);
    if let Some(backend) = backend {
        rustflags.push_str(&format!(" -Zcodegen-backend={backend}"));
    }
    if !extra.is_empty() {
        rustflags.push_str(&format!(" {extra}"));
    }
    let artifact = text(stage, "source_artifact")
        .zip(text(stage, "dest_artifact"))
        .map(|(from, to)| (from.to_string(), to.to_string()));
    Some(Line { id, args, rustflags, std: target == "x86_64-sex-std.json", artifact })
}

/// A bare target description as the Cranelift backend takes it: an object format in
/// the target name and a processor it knows.
pub fn cranelift_target(spec: &str) -> String {
    let mut out = spec.replace(
        "\"llvm-target\": \"x86_64-unknown-none\"",
        "\"llvm-target\": \"x86_64-unknown-none-elf\"",
    );
    if !out.contains("\"cpu\"") {
        out = out.replacen('{', "{\n  \"cpu\": \"x86-64\",", 1);
    }
    out
}

pub struct Report {
    pub built: Vec<(String, f64)>,
    pub failed: Vec<(String, f64)>,
    pub seconds: f64,
}

/// Runs the stages (all of them, or those named in `only`) and prints one line each.
pub fn run(root: &Path, only: &[String], backend: Option<&str>, sysroot: Option<&Path>) -> Result<Report, String> {
    let spec_path = root.join("sexos_build_spec.toml");
    let spec = parse_toml(
        &fs::read_to_string(&spec_path).map_err(|e| format!("[FAIL] read {}: {e}", spec_path.display()))?,
    )?;
    let default_target = spec
        .get("spec")
        .and_then(|s| s.get("target"))
        .or_else(|| spec.get("target"))
        .and_then(Value::as_str)
        .ok_or("[FAIL] missing target in spec")?;
    let stages = spec.get("stage").and_then(Value::as_array).ok_or("[FAIL] no stages declared in spec")?;
    let on_sexos = cfg!(target_os = "hermit");
    let native = on_sexos || sysroot.is_some();

    let mut target_folder: PathBuf = root.to_path_buf();
    if let Some(sysroot) = sysroot {
        // The backend's assembler step runs the compiler again without the sysroot
        // flag, so the staged target descriptions are also offered by folder.
        target_folder = root.join("target/stages-targets");
        fs::create_dir_all(&target_folder).map_err(|e| format!("[FAIL] {}: {e}", target_folder.display()))?;
        for name in ["x86_64-sex", "x86_64-sex-app", "x86_64-sex-std"] {
            let from = sysroot.join("lib/rustlib").join(name).join("target.json");
            fs::copy(&from, target_folder.join(format!("{name}.json")))
                .map_err(|e| format!("[FAIL] copy {}: {e}", from.display()))?;
        }
    } else if !native && backend == Some("cranelift") {
        target_folder = root.join("target/stages-targets");
        fs::create_dir_all(&target_folder).map_err(|e| format!("[FAIL] {}: {e}", target_folder.display()))?;
        for name in ["x86_64-sex.json", "x86_64-sex-app.json", "x86_64-sex-std.json"] {
            let spec = fs::read_to_string(root.join(name)).map_err(|e| format!("[FAIL] read {name}: {e}"))?;
            fs::write(target_folder.join(name), cranelift_target(&spec))
                .map_err(|e| format!("[FAIL] write {name}: {e}"))?;
        }
    }

    let lines: Vec<Line> = stages
        .iter()
        .filter_map(Value::as_table)
        .filter_map(|stage| line(stage, default_target, native, backend, &target_folder))
        .filter(|line| only.is_empty() || only.contains(&line.id))
        .collect();
    if let Some(missing) = only.iter().find(|id| !lines.iter().any(|line| &line.id == *id)) {
        return Err(format!("[FAIL] no Rust stage named {missing}"));
    }

    let mut std_source: Option<String> = None;
    let mut report = Report { built: Vec::new(), failed: Vec::new(), seconds: 0.0 };
    let began = Instant::now();
    for line in &lines {
        let rustflags = match sysroot {
            Some(sysroot) => format!("--sysroot {} {}", sysroot.display(), line.rustflags),
            None => line.rustflags.clone(),
        };
        // As `sexbuild run` does: the tools share this program's folder on SexOS and
        // say what they wait for; other systems ignore both.
        let mut envs: Vec<(&str, &str)> =
            vec![("RUSTFLAGS", rustflags.as_str()), ("SEXOS_SHARE_FOLDER", "1"), ("SEXOS_STD_WATCH", "1")];
        let target_path = target_folder.display().to_string();
        if sysroot.is_some() {
            envs.push(("RUST_TARGET_PATH", target_path.as_str()));
        }
        if backend == Some("cranelift") {
            // crates/sex-libc/build.rs: what it does by itself when the compiler runs on SexOS.
            envs.push(("SEX_LIBC_PLAIN_VA", "1"));
        }
        let mut unsets: Vec<&str> = Vec::new();
        if line.std && !native {
            if std_source.is_none() {
                std_source = Some(prepare_sex_std_source(root, None)?.display().to_string());
            }
            envs.push(("__CARGO_TESTS_ONLY_SRC_ROOT", std_source.as_deref().unwrap()));
        } else {
            unsets.push("__CARGO_TESTS_ONLY_SRC_ROOT");
        }
        let args: Vec<&str> = line.args.iter().map(String::as_str).collect();
        let stage_began = Instant::now();
        let code = os::run_tool_streaming("cargo", &args, root, &envs, &unsets)
            .map_err(|e| format!("[FAIL] cargo for {}: {e}", line.id))?;
        let seconds = stage_began.elapsed().as_secs_f64();
        if let (0, Some((from, to))) = (code, &line.artifact) {
            let to = root.join(to);
            if let Some(folder) = to.parent() {
                fs::create_dir_all(folder).map_err(|e| format!("[FAIL] {}: {e}", folder.display()))?;
            }
            fs::copy(root.join(from), &to).map_err(|e| format!("[FAIL] copy {from} for {}: {e}", line.id))?;
        }
        println!("[stages] {} {} {seconds:.1} s", line.id, if code == 0 { "built" } else { "FAILED" });
        if code == 0 { &mut report.built } else { &mut report.failed }.push((line.id.clone(), seconds));
    }
    report.seconds = began.elapsed().as_secs_f64();
    println!(
        "[stages] built {} of {} in {:.1} s{}",
        report.built.len(),
        lines.len(),
        report.seconds,
        if report.failed.is_empty() {
            String::new()
        } else {
            format!("; failed: {}", report.failed.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>().join(" "))
        }
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(text: &str) -> Table {
        let spec = parse_toml(text).unwrap();
        spec.get("stage").and_then(Value::as_array).unwrap()[0].as_table().unwrap().clone()
    }

    const FILES: &str = "[[stage]]\nid = \"build_sexfiles\"\naction = \"cargo_manifest\"\n\
        manifest = \"servers/sexfiles/Cargo.toml\"\nrustflags = \"--cfg aes_force_soft\"\n";
    #[test]
    fn a_stage_names_where_the_image_keeps_its_program() {
        let text = "[[stage]]\nid = \"build_moanplug\"\naction = \"cargo_manifest\"\nmanifest = \"apps/moanplug/Cargo.toml\"\n\
            source_artifact = \"target/x86_64-sex-app/release/moanplug\"\ndest_artifact = \"iso_root/programs/moanplug\"\n";
        let line = line(&stage(text), "x86_64-sex.json", true, None, Path::new("/")).unwrap();
        assert_eq!(
            line.artifact,
            Some(("target/x86_64-sex-app/release/moanplug".to_string(), "iso_root/programs/moanplug".to_string()))
        );
        assert!(super::line(&stage(FILES), "x86_64-sex.json", true, None, Path::new("/")).unwrap().artifact.is_none());
    }

    const HELLO: &str = "[[stage]]\nid = \"build_stdhello\"\naction = \"cargo_manifest\"\n\
        target = \"x86_64-sex-std.json\"\nbuild_std = \"std,panic_abort\"\nmanifest = \"apps/stdhello/Cargo.toml\"\n";

    #[test]
    fn build_machine_line_is_the_image_builds() {
        let line = line(&stage(FILES), "x86_64-sex.json", false, None, Path::new("/r")).unwrap();
        assert_eq!(
            line.args.join(" "),
            "build --locked -Z build-std=core,compiler_builtins,alloc -Z build-std-features=compiler-builtins-mem \
             --manifest-path servers/sexfiles/Cargo.toml --target /r/x86_64-sex.json --profile release"
        );
        assert_eq!(line.rustflags, "-C relocation-model=pic -C link-arg=-pie --cfg aes_force_soft");
        assert!(!line.std);
    }

    #[test]
    fn on_sexos_no_unstable_cargo_flag_and_the_target_by_name() {
        let line = line(&stage(HELLO), "x86_64-sex.json", true, None, Path::new("/")).unwrap();
        assert_eq!(
            line.args.join(" "),
            "build --offline --manifest-path apps/stdhello/Cargo.toml --target x86_64-sex-std --profile release"
        );
        assert_eq!(line.rustflags, "-Zunstable-options -C relocation-model=pic -C link-arg=-pie");
        assert!(line.std);
        assert!(!line.args.iter().any(|arg| arg == "-Z"));
    }

    #[test]
    fn kernel_stage_and_backend() {
        let kernel = "[[stage]]\nid = \"build_kernel\"\naction = \"cargo_pkg\"\npackage = \"sex-kernel\"\n";
        let line = line(&stage(kernel), "x86_64-sex.json", false, Some("cranelift"), Path::new("/t")).unwrap();
        assert!(line.args.join(" ").contains("--package sex-kernel --target /t/x86_64-sex.json"));
        assert_eq!(line.rustflags, "-C link-arg=-Tkernel/linker.ld -Zcodegen-backend=cranelift");
        let copy = "[[stage]]\nid = \"copy\"\naction = \"copy_file\"\n";
        assert!(super::line(&stage(copy), "x86_64-sex.json", false, None, Path::new("/")).is_none());
    }

    #[test]
    fn cranelift_target_copy() {
        let out = cranelift_target("{\n  \"llvm-target\": \"x86_64-unknown-none\",\n  \"arch\": \"x86_64\"\n}");
        assert!(out.contains("\"llvm-target\": \"x86_64-unknown-none-elf\"") && out.contains("\"cpu\": \"x86-64\""));
        let std = "{\n  \"llvm-target\": \"x86_64-unknown-hermit\",\n  \"cpu\": \"x86-64\"\n}";
        assert_eq!(cranelift_target(std), std);
    }
}
