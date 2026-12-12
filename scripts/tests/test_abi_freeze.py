#!/usr/bin/env python3
"""Unit tests for scripts/check_abi_freeze.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_abi_freeze.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_abi_freeze as abi  # noqa: E402


BASE_SYSCALLS_RS = """
pub fn dispatch(regs: &mut SyscallRegs) -> u64 {
    let rax = regs.rax;
    let result = match rax {
        0 => { // SYSCALL_PDX_CALL
            0
        },
        28 => { // SYSCALL_PDX_LISTEN
            0
        },
        29 => if crate::ipc::reply(rdi as u32, rsi) { 0 } else { 1 }, // SYSCALL_PDX_REPLY
        30 | 31 => u64::MAX,
        85 => crate::crash_log::syscall(regs),
        110 => crate::vmx::syscall(regs), // SYS_VM
        _ => u64::MAX,
    };
    regs.rax = result;
    result
}
"""

BASE_PDX_LIB_RS = """
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PdxMessage {
    pub type_id: u64,
    pub arg0: u64,
    pub caller_pd: u32,
    pub caller_task: u32,
}

#[repr(C, align(64))]
pub struct AlignedHeader {
    pub magic: u64,
    pub version: u64,
}

pub const OP_WINDOW_CREATE: u64 = 0xE4;
pub const OP_BELL_NOTIFY: u64 = 0xC0;
"""


def _write_fixture(root: Path, syscalls_rs: str = BASE_SYSCALLS_RS, pdx_rs: str = BASE_PDX_LIB_RS) -> Path:
    (root / "kernel" / "src" / "syscalls").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "sex-pdx" / "src").mkdir(parents=True, exist_ok=True)
    (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(syscalls_rs, encoding="utf-8")
    (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(pdx_rs, encoding="utf-8")
    return root / "docs" / "abi" / "SYSCALL_ABI_V1_SNAPSHOT.json"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestAbiFreezeGuard(unittest.TestCase):
    def test_live_repo_clean_match(self) -> None:
        proc = _run_cli("--json")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["additions"], [])
        self.assertGreaterEqual(report["summary"]["syscalls"], 50)
        self.assertGreaterEqual(report["summary"]["pdx_opcodes"], 20)
        self.assertGreaterEqual(report["summary"]["repr_c_structs"], 15)

    def test_live_snapshot_contains_core_symbols(self) -> None:
        live, s_dups, o_dups = abi.collect_live_snapshot(REPO_ROOT)
        self.assertEqual(s_dups, [])
        self.assertEqual(o_dups, [])
        for num in ("0", "28", "29", "85", "105", "106", "110", "111"):
            self.assertIn(num, live["syscalls"])
        self.assertIn("OP_WINDOW_CREATE", live["pdx_opcodes"])
        self.assertIn("OP_BELL_NOTIFY", live["pdx_opcodes"])
        self.assertIn("PdxMessage", live["repr_c_structs"])
        self.assertIn("uiir::Header", live["repr_c_structs"])
        self.assertIn("vm::Regs", live["repr_c_structs"])

    def test_additive_new_syscall_allowed_and_updatable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            updated_rs = BASE_SYSCALLS_RS.replace(
                "_ => u64::MAX,",
                "120 => crate::graft::syscall(regs), // SYS_GRAFT\n        _ => u64::MAX,",
            )
            (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(updated_rs, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["additions"]), 1)
            self.assertEqual(report["additions"][0]["kind"], "added_syscall")
            self.assertEqual(report["additions"][0]["number"], 120)

            # --strict rejects unrecorded additive change until --update is run
            strict_proc = _run_cli("--repo-root", str(root), "--strict")
            self.assertEqual(strict_proc.returncode, 1)

            # --update records the additive syscall cleanly
            upd_proc = _run_cli("--repo-root", str(root), "--update")
            self.assertEqual(upd_proc.returncode, 0, msg=upd_proc.stdout + upd_proc.stderr)
            saved = json.loads(snap.read_text(encoding="utf-8"))
            self.assertEqual(saved["syscalls"]["120"], "SYS_GRAFT")
            self.assertEqual(_run_cli("--repo-root", str(root), "--strict").returncode, 0)

    def test_renumbered_syscall_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            broken_rs = BASE_SYSCALLS_RS.replace(
                "85 => crate::crash_log::syscall(regs),",
                "185 => crate::crash_log::syscall(regs),",
            )
            (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(broken_rs, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertFalse(report["ok"])
            self.assertEqual(report["violations"][0]["kind"], "renumbered_syscall")
            self.assertEqual(report["violations"][0]["old_number"], 85)
            self.assertEqual(report["violations"][0]["new_number"], 185)

            # --update refuses to overwrite on ABI breakage
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 1)

    def test_swapped_syscall_numbers_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            swapped_rs = BASE_SYSCALLS_RS.replace(
                "85 => crate::crash_log::syscall(regs),",
                "85 => crate::vmx::syscall(regs), // SYS_VM",
            ).replace(
                "110 => crate::vmx::syscall(regs), // SYS_VM",
                "110 => crate::crash_log::syscall(regs),",
            )
            (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(swapped_rs, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            kinds = [v["kind"] for v in report["violations"]]
            self.assertEqual(kinds, ["renumbered_syscall", "renumbered_syscall"])

    def test_removed_syscall_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            removed_rs = BASE_SYSCALLS_RS.replace(
                "85 => crate::crash_log::syscall(regs),\n", ""
            )
            (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(removed_rs, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertEqual(report["violations"][0]["kind"], "removed_syscall")
            self.assertEqual(report["violations"][0]["number"], 85)

    def test_duplicate_syscall_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            dup_rs = BASE_SYSCALLS_RS.replace(
                "_ => u64::MAX,",
                "85 => crate::other::syscall(regs),\n        _ => u64::MAX,",
            )
            (root / "kernel" / "src" / "syscalls" / "mod.rs").write_text(dup_rs, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertEqual(report["violations"][0]["kind"], "duplicate_syscall")
            self.assertEqual(report["violations"][0]["number"], 85)

    def test_repr_c_struct_field_reorder_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            reordered_pdx = BASE_PDX_LIB_RS.replace(
                "    pub caller_pd: u32,\n    pub caller_task: u32,",
                "    pub caller_task: u32,\n    pub caller_pd: u32,",
            )
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(reordered_pdx, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertEqual(report["violations"][0]["kind"], "changed_repr_c_struct")
            self.assertEqual(report["violations"][0]["struct"], "PdxMessage")

    def test_repr_c_struct_alignment_or_type_change_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            changed_align = BASE_PDX_LIB_RS.replace("#[repr(C, align(64))]", "#[repr(C, align(128))]")
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(changed_align, encoding="utf-8")

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertEqual(report["violations"][0]["kind"], "changed_repr_c_struct")
            self.assertEqual(report["violations"][0]["struct"], "AlignedHeader")

    def test_repr_c_struct_removal_rejected_and_addition_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            # Additive struct -> PASS
            added_pdx = BASE_PDX_LIB_RS + "\n#[repr(C)]\npub struct NewWireV2 { pub id: u64 }\n"
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(added_pdx, encoding="utf-8")
            proc_add = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc_add.returncode, 0)
            rep_add = json.loads(proc_add.stdout)
            self.assertEqual(rep_add["additions"][0]["kind"], "added_repr_c_struct")
            self.assertEqual(rep_add["additions"][0]["struct"], "NewWireV2")

            # Removed struct -> FAIL
            removed_pdx = BASE_PDX_LIB_RS.split("#[repr(C, align(64))]")[0] + (
                "\npub const OP_WINDOW_CREATE: u64 = 0xE4;\npub const OP_BELL_NOTIFY: u64 = 0xC0;\n"
            )
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(removed_pdx, encoding="utf-8")
            proc_rem = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc_rem.returncode, 1)
            rep_rem = json.loads(proc_rem.stdout)
            self.assertEqual(rep_rem["violations"][0]["kind"], "removed_repr_c_struct")
            self.assertEqual(rep_rem["violations"][0]["struct"], "AlignedHeader")

    def test_pdx_opcode_additive_allowed_and_renumber_or_duplicate_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            self.assertEqual(_run_cli("--repo-root", str(root), "--update").returncode, 0)

            # Additive opcode -> PASS
            add_op = BASE_PDX_LIB_RS + "\npub const OP_GRAFT_INSTALL: u64 = 0xE9;\n"
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(add_op, encoding="utf-8")
            proc_add = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc_add.returncode, 0)
            self.assertEqual(json.loads(proc_add.stdout)["additions"][0]["kind"], "added_pdx_opcode")

            # Renumbered opcode -> FAIL
            renum_op = BASE_PDX_LIB_RS.replace("0xE4", "0xE9")
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(renum_op, encoding="utf-8")
            proc_renum = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc_renum.returncode, 1)
            self.assertEqual(json.loads(proc_renum.stdout)["violations"][0]["kind"], "renumbered_pdx_opcode")

            # Duplicate opcode value -> FAIL
            dup_op = BASE_PDX_LIB_RS + "\npub const OP_COLLISION: u64 = 0xE4;\n"
            (root / "crates" / "sex-pdx" / "src" / "lib.rs").write_text(dup_op, encoding="utf-8")
            proc_dup = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc_dup.returncode, 1)
            kinds = {v["kind"] for v in json.loads(proc_dup.stdout)["violations"]}
            self.assertIn("duplicate_pdx_opcode", kinds)

    def test_missing_snapshot_returns_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            proc = _run_cli("--repo-root", str(root))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Baseline snapshot not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
