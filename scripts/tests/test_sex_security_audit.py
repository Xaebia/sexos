#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit and live-benchmark tests for scripts/ci/sex_security_audit.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "scripts" / "ci" / "sex_security_audit.py"
sys.path.insert(0, str(SCRIPT.parent))
import sex_security_audit as audit  # noqa: E402


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _run_cli(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )


class TruePositiveTests(unittest.TestCase):
    def test_r1_unbounded_zlib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "demo" / "src" / "lib.rs",
                "pub fn decode(data: &[u8]) {\n"
                "    let _a = miniz_oxide::inflate::decompress_to_vec_zlib(data);\n"
                "    let _b = decompress_to_vec(data);\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC001"])
            self.assertEqual(rc, 1)
            self.assertEqual(report["counts"]["P0"], 2)
            self.assertEqual([(f["line"], f["rule_id"]) for f in report["findings"]], [
                (2, "SEXSEC001"),
                (3, "SEXSEC001"),
            ])

    def test_r2_dev_secret_literal_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "auth" / "src" / "lib.rs",
                'const FALLBACK_JWT_KEY: &str = "super-insecure-dev-jwt";\n'
                "pub struct Cfg { api_key: String, turn_secret: String, note: String }\n"
                "impl Default for Cfg {\n"
                "    fn default() -> Self {\n"
                "        Self {\n"
                '            api_key: String::from("sexos-local-debrid-key"),\n'
                '            turn_secret: "rotate-me-now".to_string(),\n'
                '            note: "change-me-later".to_string(),\n'
                "        }\n"
                "    }\n"
                "}\n"
                "pub fn load_secret() -> String {\n"
                '    std::env::var("S3_SECRET_KEY").unwrap_or_else(|_| "my-dev-secret-fallback".to_string())\n'
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC002"])
            self.assertEqual(rc, 1)
            lines = [f["line"] for f in report["findings"]]
            self.assertEqual(lines, [1, 6, 7, 8, 13])

    def test_r3_unbounded_accept_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "servers" / "srv" / "src" / "main.rs",
                "use std::net::TcpListener;\n"
                "pub fn serve(l: TcpListener) {\n"
                "    for stream in l.incoming().flatten() {\n"
                "        std::thread::spawn(move || drop(stream));\n"
                "    }\n"
                "    loop {\n"
                "        if let Ok((s, _)) = l.accept() {\n"
                "            thread::spawn(move || drop(s));\n"
                "        }\n"
                "    }\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC003"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [4, 8])

    def test_r4_utf8_tail_split_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "cal" / "src" / "lib.rs",
                "pub fn tail(d: &str) -> (&str, &str) {\n"
                "    d.split_at(d.len() - 2)\n"
                "}\n"
                "pub fn sat(d: &str) -> (&str, &str) {\n"
                "    d.split_at(d.len().saturating_sub(3))\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC004"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [2, 5])

    def test_r5_unbounded_with_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "wire" / "src" / "lib.rs",
                "pub fn parse(count: u32, num_items: u16, n: u32, payload_len: u64, entry_size: u32) {\n"
                "    let _a: Vec<u8> = Vec::with_capacity(count as usize);\n"
                "    let _b: Vec<u8> = Vec::with_capacity(num_items as usize);\n"
                "    let _c: Vec<u8> = Vec::with_capacity(n as usize);\n"
                "    let _d: Vec<u8> = Vec::with_capacity(payload_len as usize);\n"
                "    let _e: Vec<u8> = Vec::with_capacity(entry_size as usize);\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC005"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [2, 3, 4, 5, 6])

    def test_r6_noop_dealloc_and_uninit_locked_heap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "servers" / "a" / "Cargo.toml",
                '[package]\nname = "a"\nversion = "0.1.0"\n',
            )
            _write(
                root / "servers" / "a" / "src" / "main.rs",
                "struct Bump;\n"
                "unsafe impl GlobalAlloc for Bump {\n"
                "    unsafe fn alloc(&self, _: Layout) -> *mut u8 { core::ptr::null_mut() }\n"
                "    unsafe fn dealloc(&self, _p: *mut u8, _l: Layout) {\n"
                "        // intentionally empty leak\n"
                "        /* nested /* comment */ noop */\n"
                "    }\n"
                "}\n"
                "static ALLOCATOR: linked_list_allocator::LockedHeap = linked_list_allocator::LockedHeap::empty();\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC006"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [4, 9])

    def test_r7_wildcard_cors_in_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "servers" / "api" / "src" / "main.rs",
                'const HDR: &str = "HTTP/1.1 200 OK\\r\\nAccess-Control-Allow-Origin: *\\r\\n";\n'
                "pub fn hdrs() {\n"
                '    let _pair = ("Access-Control-Allow-Origin", "*");\n'
                '    let _call = resp.with_header("Access-Control-Allow-Origin", "*");\n'
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC007"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [1, 3, 4])

    def test_r8_unbounded_read_line_http_in_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "servers" / "httpd" / "src" / "main.rs",
                "fn parse_http_request(reader: &mut BufReader<TcpStream>) -> Option<String> {\n"
                "    let mut line = String::new();\n"
                "    reader.read_line(&mut line).ok()?;\n"
                "    Some(line)\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC008"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [3])


class ExclusionAndSuppressionTests(unittest.TestCase):
    def test_comments_strings_and_tests_excluded_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "clean" / "src" / "lib.rs",
                "// decompress_to_vec_zlib(data) \"dev-secret\"\n"
                "/* /* nested */ Vec::with_capacity(count as usize) d.split_at(d.len() - 2) */\n"
                "pub fn safe(data: &[u8], s: &str, count: u32, w: u32, h: u32) {\n"
                '    let _msg = "decompress_to_vec(data) d.split_at(d.len() - 2)";\n'
                '    let _raw = r#"Vec::with_capacity(count as usize)"#;\n'
                "    let _ok_z = decompress_to_vec_zlib_with_limit(data, 65536);\n"
                "    let _ok_v = Vec::with_capacity((count as usize).min(256));\n"
                "    let _ok_px = Vec::with_capacity((w * h) as usize);\n"
                "    let _ok_const = Vec::with_capacity(BLOCK_SIZE as usize);\n"
                "    if s.is_char_boundary(s.len().saturating_sub(2)) {\n"
                "        let _ = s.split_at(s.len() - 2);\n"
                "    }\n"
                "}\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    fn bad_in_test(d: &[u8]) {\n"
                "        let _ = decompress_to_vec_zlib(d);\n"
                '        let _k = "rotate-me";\n'
                "    }\n"
                "}\n",
            )
            _write(
                root / "crates" / "clean" / "tests" / "it.rs",
                "fn test_only(d: &[u8]) {\n"
                "    let _ = decompress_to_vec(d);\n"
                "}\n",
            )
            # Non-test cfg(not(test)) MUST still be scanned!
            _write(
                root / "crates" / "clean" / "src" / "prod_cfg.rs",
                "#[cfg(not(test))]\n"
                "pub fn prod(d: &[u8]) { let _ = decompress_to_vec_zlib(d); }\n",
            )

            report_default, rc_default = audit.run_scan(repo_root=root)
            self.assertEqual(rc_default, 1)
            self.assertEqual(
                [(f["file"], f["line"], f["rule_id"]) for f in report_default["findings"]],
                [("crates/clean/src/prod_cfg.rs", 2, "SEXSEC001")],
            )

            report_with_tests, rc_tests = audit.run_scan(repo_root=root, include_tests=True)
            self.assertEqual(rc_tests, 1)
            found = {(f["file"], f["rule_id"]) for f in report_with_tests["findings"]}
            self.assertIn(("crates/clean/src/lib.rs", "SEXSEC001"), found)
            self.assertIn(("crates/clean/src/lib.rs", "SEXSEC002"), found)
            self.assertIn(("crates/clean/tests/it.rs", "SEXSEC001"), found)

    def test_scope_and_safe_guards_for_r3_r6_r7_r8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Crate outside servers/ with CORS wildcard and read_line must not trigger SEXSEC007/008
            _write(
                root / "crates" / "web" / "src" / "lib.rs",
                'pub fn cors() { let _ = ("Access-Control-Allow-Origin", "*"); }\n'
                "pub fn parse_http_request(r: &mut BufReader<TcpStream>) {\n"
                "    let mut s = String::new(); let _ = r.read_line(&mut s);\n"
                "}\n",
            )
            # Server with Semaphore, bounded read_line via .take(), and crate-sibling LockedHeap::init
            _write(
                root / "servers" / "ok" / "Cargo.toml",
                '[package]\nname = "ok"\nversion = "0.1.0"\n',
            )
            _write(
                root / "servers" / "ok" / "src" / "alloc.rs",
                "#[global_allocator]\n"
                "pub static ALLOCATOR: LockedHeap = LockedHeap::empty();\n",
            )
            _write(
                root / "servers" / "ok" / "src" / "main.rs",
                "mod alloc;\n"
                "pub fn init_heap() { unsafe { alloc::ALLOCATOR.lock().init(ptr, 4096); } }\n"
                "pub fn serve(l: TcpListener, sem: Arc<Semaphore>) {\n"
                "    for stream in l.incoming().flatten() {\n"
                "        let permit = sem.clone().acquire_owned();\n"
                "        std::thread::spawn(move || { let _p = permit; drop(stream); });\n"
                "    }\n"
                "}\n"
                "fn parse_http_request(stream: TcpStream) {\n"
                "    let mut r = BufReader::new(stream.take(4096));\n"
                "    let mut s = String::new(); let _ = r.read_line(&mut s);\n"
                "}\n"
                "fn read_local_config(r: &mut BufReader<File>) {\n"
                "    let mut line = String::new(); let _ = r.read_line(&mut line);\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root)
            self.assertEqual(rc, 0, msg=f"unexpected findings: {report['findings']}")
            self.assertEqual(report["findings"], [])

    def test_inline_suppression_requires_non_empty_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "sup" / "src" / "lib.rs",
                "pub fn f(d: &[u8]) {\n"
                "    // sex-audit: allow(SEXSEC001): payload length capped by frame header\n"
                "    let _ok1 = decompress_to_vec_zlib(d);\n"
                "    let _ok2 = decompress_to_vec_zlib(d); // sex-audit: allow(SEXSEC001): same-line reason\n"
                "    // sex-audit: allow(SEXSEC001)\n"
                "    let _bad1 = decompress_to_vec_zlib(d);\n"
                "    // sex-audit: allow(SEXSEC001):   \n"
                "    let _bad2 = decompress_to_vec_zlib(d);\n"
                "    /* sex-audit: allow(SEXSEC001):   */\n"
                "    let _bad3 = decompress_to_vec_zlib(d);\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC001"])
            self.assertEqual(rc, 1)
            self.assertEqual(report["counts"]["suppressed"], 2)
            self.assertEqual([f["line"] for f in report["findings"]], [6, 8, 10])

    def test_p1_1_raw_string_ending_in_backslash_does_not_swallow_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "raw" / "src" / "lib.rs",
                "pub fn f(d: &[u8]) {\n"
                '    let _a = r"http://x\\";\n'
                '    let _b = r#"// fake\\"#;\n'
                '    let _c = r#"a /* b\\"#;\n'
                "    let _z = decompress_to_vec_zlib::<u8>(d);\n"
                '    let _s = "my-dev-secret";\n'
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root)
            self.assertEqual(rc, 1)
            self.assertEqual(
                [(f["line"], f["rule_id"]) for f in report["findings"]],
                [(5, "SEXSEC001"), (6, "SEXSEC002")],
            )

    def test_p1_3_mixed_case_dev_secret_literals_not_dropped_by_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "case" / "src" / "lib.rs",
                "pub fn secrets() {\n"
                '    let _a = "Dev-Secret-Token";\n'
                '    let _b = "Rotate-Me-Now";\n'
                '    let _c = "Change-Me-Please";\n'
                '    let _d = "Local-Debrid-Key-Val";\n'
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC002"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [2, 3, 4, 5])

    def test_p1_4_multiline_and_nested_not_cfg_test_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "cfg" / "src" / "lib.rs",
                "#[cfg(all(\n"
                "    test,\n"
                "    unix\n"
                "))]\n"
                "mod multiline_tests {\n"
                "    fn skip_me(d: &[u8]) { let _ = decompress_to_vec_zlib(d); }\n"
                "}\n"
                '#[cfg(not(any(all(feature = "a"), test)))]\n'
                "pub fn keep_me(d: &[u8]) {\n"
                "    let _ = decompress_to_vec_zlib(d);\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC001"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [10])

    def test_p1_5_unrelated_atomic_counter_does_not_bypass_r3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "servers" / "r3" / "src" / "main.rs",
                "static REQ_ID: AtomicUsize = AtomicUsize::new(0);\n"
                "pub fn bad_serve(l: TcpListener) {\n"
                "    for stream in l.incoming().flatten() {\n"
                "        let _id = REQ_ID.fetch_add(1, Ordering::Relaxed);\n"
                "        std::thread::spawn(move || drop(stream));\n"
                "    }\n"
                "}\n"
                "static ACTIVE_CONNS: AtomicUsize = AtomicUsize::new(0);\n"
                "const MAX_CONNS: usize = 64;\n"
                "pub fn good_serve(l: TcpListener) {\n"
                "    for stream in l.incoming().flatten() {\n"
                "        if ACTIVE_CONNS.load(Ordering::Relaxed) >= MAX_CONNS { continue; }\n"
                "        ACTIVE_CONNS.fetch_add(1, Ordering::Relaxed);\n"
                "        std::thread::spawn(move || {\n"
                "            drop(stream);\n"
                "            ACTIVE_CONNS.fetch_sub(1, Ordering::Relaxed);\n"
                "        });\n"
                "    }\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root, rules=["SEXSEC003"])
            self.assertEqual(rc, 1)
            self.assertEqual([f["line"] for f in report["findings"]], [5])

    def test_p2_multi_allow_and_let_underscore_dealloc_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "p2" / "src" / "lib.rs",
                "pub fn f(d: &[u8], s: &str) {\n"
                "    // sex-audit: allow(SEXSEC001): frame capped; sex-audit: allow(SEXSEC004): ascii checked\n"
                "    let _ = decompress_to_vec_zlib(d); let _ = s.split_at(s.len() - 2);\n"
                "    // sex-audit: allow(SEXSEC001): ; sex-audit: allow(SEXSEC004): ok\n"
                "    let _ = decompress_to_vec(d);\n"
                "}\n"
                "struct LeakAlloc;\n"
                "unsafe impl GlobalAlloc for LeakAlloc {\n"
                "    unsafe fn alloc(&self, _: Layout) -> *mut u8 { core::ptr::null_mut() }\n"
                "    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { let _ = (ptr, layout); }\n"
                "}\n"
                "struct RealAlloc;\n"
                "unsafe impl GlobalAlloc for RealAlloc {\n"
                "    unsafe fn alloc(&self, _: Layout) -> *mut u8 { core::ptr::null_mut() }\n"
                "    unsafe fn dealloc(&self, ptr: *mut u8, _l: Layout) { let _ = real_free(ptr); }\n"
                "}\n",
            )
            report, rc = audit.run_scan(repo_root=root)
            self.assertEqual(rc, 1)
            self.assertEqual(report["counts"]["suppressed"], 2)
            self.assertEqual(
                [(f["line"], f["rule_id"]) for f in report["findings"]],
                [(5, "SEXSEC001"), (10, "SEXSEC006")],
            )


class CliJsonGitAndPerfTests(unittest.TestCase):
    def test_rules_json_and_human(self) -> None:
        proc_json = _run_cli(["rules", "--json"])
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        data = json.loads(proc_json.stdout)
        self.assertEqual(data["version"], 1)
        self.assertEqual(len(data["rules"]), 8)
        for r in data["rules"]:
            self.assertTrue({"id", "name", "severity", "rationale", "fix"} <= set(r.keys()))

        proc_human = _run_cli(["rules"])
        self.assertEqual(proc_human.returncode, 0)
        self.assertIn("SEXSEC001", proc_human.stdout)
        self.assertIn("SEXSEC008", proc_human.stdout)

    def test_json_schema_severity_fail_on_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "crates" / "mix" / "src" / "lib.rs",
                "pub fn f(d: &[u8], s: &str) {\n"
                "    let _ = decompress_to_vec_zlib(d);\n"
                "    let _ = s.split_at(s.len() - 1);\n"
                "}\n",
            )
            # Default fail-on P1 fails on P0/P1
            p_default = _run_cli(["scan", "--repo-root", str(root), "--json"])
            self.assertEqual(p_default.returncode, 1)
            payload = json.loads(p_default.stdout)
            self.assertEqual(set(payload.keys()), {"version", "scanned_files", "duration_ms", "counts", "findings"})
            self.assertEqual(payload["version"], 1)
            self.assertEqual(payload["scanned_files"], 1)
            self.assertEqual(payload["counts"]["total"], 2)
            self.assertEqual(payload["counts"]["P0"], 1)
            self.assertEqual(payload["counts"]["P1"], 1)

            # --severity P1 --fail-on P0 -> only P1 reported, fail-on P0 passes (exit 0)
            p_p1 = _run_cli(["scan", "--repo-root", str(root), "--severity", "P1", "--fail-on", "P0", "--json"])
            self.assertEqual(p_p1.returncode, 0)
            p1_data = json.loads(p_p1.stdout)
            self.assertEqual(p1_data["counts"]["total"], 1)
            self.assertEqual(p1_data["findings"][0]["rule_id"], "SEXSEC004")

            # --fail-on NONE -> exits 0 even with P0
            p_none = _run_cli(["scan", "--repo-root", str(root), "--fail-on", "NONE", "--json"])
            self.assertEqual(p_none.returncode, 0)

            # Usage / invalid rule / missing path -> exit 2
            p_bad_rule = _run_cli(["scan", "--repo-root", str(root), "--rules", "NOPE999"])
            self.assertEqual(p_bad_rule.returncode, 2)
            p_bad_path = _run_cli(["scan", "--repo-root", str(root), "--paths", "does_not_exist.rs"])
            self.assertEqual(p_bad_path.returncode, 2)

    def test_changed_against_git_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "master")
            _git(repo, "config", "user.name", "Audit Test")
            _git(repo, "config", "user.email", "audit@example.invalid")
            _write(
                repo / "crates" / "old" / "src" / "lib.rs",
                "pub fn legacy(d: &[u8]) { let _ = decompress_to_vec_zlib(d); }\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            # Unchanged legacy defect is ignored when scanning --changed-against master
            proc_clean = _run_cli(["scan", "--repo-root", str(repo), "--changed-against", "master", "--json"])
            self.assertEqual(proc_clean.returncode, 0, proc_clean.stderr)
            self.assertEqual(json.loads(proc_clean.stdout)["scanned_files"], 0)

            # Add an untracked changed file and a committed branch edit
            _git(repo, "checkout", "-b", "feat")
            _write(
                repo / "crates" / "new" / "src" / "lib.rs",
                'pub fn bad() { let _ = "dev-secret-123"; }\n',
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "feat")
            _write(
                repo / "crates" / "untracked" / "src" / "lib.rs",
                "pub fn u(s: &str) { let _ = s.split_at(s.len() - 1); }\n",
            )

            proc_changed = _run_cli(["scan", "--repo-root", str(repo), "--changed-against", "master", "--json"])
            self.assertEqual(proc_changed.returncode, 1)
            data = json.loads(proc_changed.stdout)
            self.assertEqual(data["scanned_files"], 2)
            self.assertEqual(
                [(f["file"], f["rule_id"]) for f in data["findings"]],
                [
                    ("crates/new/src/lib.rs", "SEXSEC002"),
                    ("crates/untracked/src/lib.rs", "SEXSEC004"),
                ],
            )

            # Invalid git ref -> exit 2
            proc_bad_ref = _run_cli(["scan", "--repo-root", str(repo), "--changed-against", "no-such-ref"])
            self.assertEqual(proc_bad_ref.returncode, 2)

    def test_p1_2_changed_against_skips_symlink_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside"
            outside.mkdir()
            secret_target = _write(
                outside / "leak.rs",
                'pub fn outside() { let _ = "dev-secret-outside"; }\n',
            )
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "master")
            _git(repo, "config", "user.name", "Audit Test")
            _git(repo, "config", "user.email", "audit@example.invalid")
            _write(repo / "crates" / "ok" / "src" / "lib.rs", "pub fn ok() {}\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            # Add untracked direct symlink AND committed directory symlink escaping repo root
            escape_file = repo / "crates" / "ok" / "src" / "sym.rs"
            escape_file.symlink_to(secret_target)
            escape_dir = repo / "crates" / "symdir"
            escape_dir.symlink_to(outside)
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "add symlinks")

            proc = _run_cli(["scan", "--repo-root", str(repo), "--changed-against", "master", "--json"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["scanned_files"], 0)
            self.assertEqual(data["findings"], [])

    def test_dynamic_importlib_dataclass_compat(self) -> None:
        spec = importlib.util.spec_from_file_location("dynamic_sex_sec_audit", SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(len(mod.RULES), 8)

    def test_live_repo_scan_under_two_seconds(self) -> None:
        if not ((REPO_ROOT / "crates").is_dir() and (REPO_ROOT / "servers").is_dir()):
            self.skipTest("crates/ and servers/ not present")
        t0 = time.perf_counter()
        proc = _run_cli(
            ["scan", "--repo-root", str(REPO_ROOT), "--paths", "crates", "servers", "--fail-on", "NONE", "--json"],
        )
        wall_s = time.perf_counter() - t0
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertGreater(data["scanned_files"], 2000)
        self.assertLess(wall_s, 2.0, f"live scan took {wall_s:.2f}s (expected < 2.0s)")
        # Verify deterministic sort order
        keys = [(f["file"], f["line"], f["rule_id"]) for f in data["findings"]]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()
