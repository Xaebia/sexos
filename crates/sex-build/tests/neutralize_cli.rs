// SPDX-License-Identifier: GPL-3.0-only
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use sex_build::scan::scan_elf_or_raw;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_sex-neutralize")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("sex_neutralize_cli_{label}_{pid}_{seq}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_exec_elf(vaddr: u64, code: &[u8]) -> Vec<u8> {
    let off = 0x100usize;
    let mut elf = vec![0u8; off + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf[ph + 8..ph + 16].copy_from_slice(&(off as u64).to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[off..off + code.len()].copy_from_slice(code);
    elf
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn sex-neutralize")
}

#[test]
fn clean_elf_check_exits_0_and_apply_is_identical() {
    let dir = TempDir::new("clean");
    let in_elf = dir.file("clean.elf");
    let out_elf = dir.file("clean.out.elf");
    // push rbp; mov rbp, rsp; lfence (0F AE E8 - allowed); pop rbp; ret
    let elf = make_exec_elf(0x401000, &[0x55, 0x48, 0x89, 0xE5, 0x0F, 0xAE, 0xE8, 0x5D, 0xC3]);
    fs::write(&in_elf, &elf).unwrap();

    let check = run_cli(&["check", in_elf.to_str().unwrap()]);
    assert_eq!(check.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&check.stderr));
    let stdout = String::from_utf8_lossy(&check.stdout);
    assert!(stdout.contains("CLEAN:"), "stdout: {stdout}");

    let apply = run_cli(&["apply", in_elf.to_str().unwrap(), out_elf.to_str().unwrap()]);
    assert_eq!(apply.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&apply.stderr));
    let out_bytes = fs::read(&out_elf).unwrap();
    assert_eq!(out_bytes, elf);
    assert!(scan_elf_or_raw(&out_bytes).unwrap().is_clean());
}

#[test]
fn inert_padding_wrpkru_is_detected_neutralized_and_rechecked_clean() {
    let dir = TempDir::new("padding");
    let in_elf = dir.file("pad.elf");
    let out_elf = dir.file("pad.clean.elf");

    let mut code = vec![0x90u8; 32];
    code[0..4].copy_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
    code[4..6].copy_from_slice(&[0x5D, 0xC3]); // RET terminates CFG
    // Unreachable alignment gap at file offsets 0x108..0x120
    code[10..13].copy_from_slice(&[0x0F, 0x01, 0xEF]); // WRPKRU

    let elf = make_exec_elf(0x401000, &code);
    fs::write(&in_elf, &elf).unwrap();

    let check1 = run_cli(&[
        "check",
        in_elf.to_str().unwrap(),
        "--padding",
        "0x108..0x120:nop",
    ]);
    assert_eq!(check1.status.code(), Some(1));
    let s1 = String::from_utf8_lossy(&check1.stdout);
    assert!(s1.contains("WRPKRU"), "stdout: {s1}");
    assert!(s1.contains("inert_padding"), "stdout: {s1}");

    let apply = run_cli(&[
        "apply",
        in_elf.to_str().unwrap(),
        out_elf.to_str().unwrap(),
        "--padding",
        "0x108..0x120:nop",
    ]);
    assert_eq!(apply.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&apply.stderr));

    let out_bytes = fs::read(&out_elf).unwrap();
    assert_eq!(&out_bytes[0x10A..0x10D], &[0x90, 0x90, 0x90]);
    assert!(scan_elf_or_raw(&out_bytes).unwrap().is_clean());

    let check2 = run_cli(&["check", out_elf.to_str().unwrap()]);
    assert_eq!(check2.status.code(), Some(0));
}

#[test]
fn live_executable_wrpkru_fails_closed_without_clobbering_output() {
    let dir = TempDir::new("live");
    let in_elf = dir.file("live.elf");
    let out_elf = dir.file("existing_out.elf");

    // Reachable WRPKRU at offset 0
    let elf = make_exec_elf(0x401000, &[0x0F, 0x01, 0xEF, 0xC3]);
    fs::write(&in_elf, &elf).unwrap();
    let sentinel = b"DO_NOT_CLOBBER_ME";
    fs::write(&out_elf, sentinel).unwrap();

    let check = run_cli(&["check", in_elf.to_str().unwrap()]);
    assert_eq!(check.status.code(), Some(1));
    let check_out = String::from_utf8_lossy(&check.stdout);
    assert!(check_out.contains("WRPKRU"), "stdout: {check_out}");

    let apply = run_cli(&["apply", in_elf.to_str().unwrap(), out_elf.to_str().unwrap()]);
    assert_eq!(apply.status.code(), Some(1));
    assert_eq!(fs::read(&out_elf).unwrap(), sentinel);
    assert_eq!(fs::read(&in_elf).unwrap(), elf);
}

#[test]
fn operand_hit_emits_valid_shift_linker_script_cleanly() {
    let dir = TempDir::new("operand");
    let in_elf = dir.file("call_hit.elf");
    let out_elf = dir.file("call_hit.out.elf");
    let ld_script = dir.file("shift.ld");

    // `call +0x00EF010F` (E8 0F 01 EF 00) + `ret` (C3)
    let elf = make_exec_elf(0x401000, &[0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3]);
    fs::write(&in_elf, &elf).unwrap();

    let check = run_cli(&["check", in_elf.to_str().unwrap()]);
    assert_eq!(check.status.code(), Some(1));
    let check_out = String::from_utf8_lossy(&check.stdout);
    assert!(check_out.contains("operand_payload"), "stdout: {check_out}");
    assert!(check_out.contains("SECTION_ALIGN_SHIFT="), "stdout: {check_out}");

    let apply = run_cli(&[
        "apply",
        in_elf.to_str().unwrap(),
        out_elf.to_str().unwrap(),
        "--emit-ld",
        ld_script.to_str().unwrap(),
    ]);
    assert_eq!(apply.status.code(), Some(1));
    assert!(!out_elf.exists(), "must not write dirty output ELF");

    let script = fs::read_to_string(&ld_script).unwrap();
    assert!(script.contains("SEX_SECTION_ALIGN_SHIFT"), "script: {script}");
    assert!(script.contains("SUBALIGN(1)"), "script: {script}");
    assert!(script.contains(".text"), "script: {script}");
}

#[test]
fn json_schema_errors_and_in_place_atomic_preservation() {
    let dir = TempDir::new("json_inplace");
    let missing = dir.file("does_not_exist.elf");
    let bad_elf = dir.file("truncated.elf");
    let live_elf = dir.file("live_inplace.elf");
    let pad_elf = dir.file("pad_inplace.elf");

    // 1. Missing file -> exit 2 + JSON error
    let r_missing = run_cli(&["check", missing.to_str().unwrap(), "--json"]);
    assert_eq!(r_missing.status.code(), Some(2));
    let s_missing = String::from_utf8_lossy(&r_missing.stdout);
    assert!(s_missing.contains("\"status\":\"error\""), "stdout: {s_missing}");

    // 2. Malformed/truncated ELF -> exit 2 + JSON error
    fs::write(&bad_elf, b"\x7fELF\x02\x01").unwrap();
    let r_bad = run_cli(&["check", bad_elf.to_str().unwrap(), "--json"]);
    assert_eq!(r_bad.status.code(), Some(2));
    let s_bad = String::from_utf8_lossy(&r_bad.stdout);
    assert!(s_bad.contains("\"status\":\"error\""), "stdout: {s_bad}");

    // 3. --in-place on live WRPKRU -> exit 1, input preserved byte-for-byte
    let live_bytes = make_exec_elf(0x401000, &[0x0F, 0x01, 0xEF, 0xC3]);
    fs::write(&live_elf, &live_bytes).unwrap();
    let r_live = run_cli(&["apply", live_elf.to_str().unwrap(), "--in-place", "--json"]);
    assert_eq!(r_live.status.code(), Some(1));
    let s_live = String::from_utf8_lossy(&r_live.stdout);
    assert!(s_live.contains("\"status\":\"forbidden\""), "stdout: {s_live}");
    assert_eq!(fs::read(&live_elf).unwrap(), live_bytes);

    // 4. --in-place on inert padding -> exit 0, JSON schema verified, file updated cleanly
    let mut code = vec![0x90u8; 24];
    code[0] = 0xC3;
    code[8..11].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    let pad_bytes = make_exec_elf(0x401000, &code);
    fs::write(&pad_elf, &pad_bytes).unwrap();

    let r_pad = run_cli(&[
        "apply",
        pad_elf.to_str().unwrap(),
        "--in-place",
        "--padding",
        "0x104..0x118:nop",
        "--json",
    ]);
    assert_eq!(r_pad.status.code(), Some(0), "stdout: {}", String::from_utf8_lossy(&r_pad.stdout));
    let s_pad = String::from_utf8_lossy(&r_pad.stdout);
    assert!(s_pad.contains("\"status\":\"clean\""), "stdout: {s_pad}");
    assert!(s_pad.contains("\"rewrites_applied\":1"), "stdout: {s_pad}");
    assert!(s_pad.contains("\"verified_clean\":true"), "stdout: {s_pad}");
    assert!(scan_elf_or_raw(&fs::read(&pad_elf).unwrap()).unwrap().is_clean());

    // 5. check --json on operand hit includes shift_plan
    let op_elf = dir.file("op.elf");
    fs::write(&op_elf, make_exec_elf(0x401000, &[0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3])).unwrap();
    let r_op = run_cli(&["check", op_elf.to_str().unwrap(), "--json"]);
    assert_eq!(r_op.status.code(), Some(1));
    let s_op = String::from_utf8_lossy(&r_op.stdout);
    assert!(s_op.contains("\"status\":\"forbidden\""), "stdout: {s_op}");
    assert!(s_op.contains("\"classification\":\"operand_payload\""), "stdout: {s_op}");
    assert!(s_op.contains("\"section_align_shift\":"), "stdout: {s_op}");
}

#[cfg(unix)]
#[test]
fn in_place_preserves_executable_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("perms");
    let elf_path = dir.file("exec_pad.elf");

    let mut code = vec![0x90u8; 24];
    code[0] = 0xC3;
    code[8..11].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    fs::write(&elf_path, make_exec_elf(0x401000, &code)).unwrap();

    let mut perms = fs::metadata(&elf_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&elf_path, perms).unwrap();

    let apply = run_cli(&[
        "apply",
        elf_path.to_str().unwrap(),
        "--in-place",
        "--padding",
        "0x104..0x118:nop",
    ]);
    assert_eq!(
        apply.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&apply.stderr)
    );

    let mode = fs::metadata(&elf_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o755, "expected 0o755, got {mode:#o}");
}
