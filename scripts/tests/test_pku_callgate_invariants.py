# SPDX-License-Identifier: GPL-3.0-only
"""Tier 0 CET/PKU call-gate kernel verification and guardrail tests.

Cross-checks:
1. `crates/sex-kernel-rules/src/pku_callgate_model.rs` `#![no_std]` + `#![forbid(unsafe_code)]`
   formal state-machine proof (compiled both as `#![no_std]` rlib and as `--test` with overflow
   checks enabled).
2. `scripts/key_bytes.py` parity on `ENDBR64`, `WRPKRU`, `XRSTOR`, `XRSTORS`, and `LFENCE`.
3. `crates/sex-gate/src/template.rs` ERIM-checked `WRPKRU` layout (exact 4 sites, zero stray
   key-register bytes, every site checked with `mov eax, imm; ...; wrpkru; cmp eax, imm; jne ud2`).
4. `kernel/src/gate.rs` Ring-0 page-attribute, matrix-revocation, domain-trust, and fault-unwind
   invariants.
5. Privileged kernel-mode code ceiling (`scripts/tests/test_kernel_design_guardrails.py`).
"""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "crates" / "sex-kernel-rules" / "src" / "pku_callgate_model.rs"
RULES_LIB = ROOT / "crates" / "sex-kernel-rules" / "src" / "lib.rs"
GATE_TEMPLATE = ROOT / "crates" / "sex-gate" / "src" / "template.rs"
KERNEL_GATE = ROOT / "kernel" / "src" / "gate.rs"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KEY_BYTES = load_module("key_bytes", ROOT / "scripts" / "key_bytes.py")


class PkuCallgateInvariants(unittest.TestCase):
    def test_model_is_exported_forbids_unsafe_and_contains_no_unsafe_blocks(self):
        lib_src = RULES_LIB.read_text()
        model_src = MODEL.read_text()
        self.assertIn("pub mod pku_callgate_model;", lib_src)
        self.assertIn("#![forbid(unsafe_code)]", model_src)
        stripped = re.sub(r"//.*", "", model_src)
        self.assertIsNone(
            re.search(r"\bunsafe\b", stripped),
            "pku_callgate_model.rs must remain 100% safe Rust",
        )

    def test_model_compiles_no_std_and_passes_standalone_proof_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Standalone `#![no_std]` rlib compilation (proves zero `std`/`alloc` deps).
            wrapper = tmp_path / "nostd_root.rs"
            wrapper.write_text(
                f'#![no_std]\n#![forbid(unsafe_code)]\n#[path = "{MODEL.as_posix()}"]\n'
                "pub mod pku_callgate_model;\n"
            )
            rlib = tmp_path / "libpku_callgate_nostd.rlib"
            res = subprocess.run(
                [
                    "rustc",
                    "--edition=2021",
                    "--crate-type=rlib",
                    "-D",
                    "warnings",
                    str(wrapper),
                    "-o",
                    str(rlib),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            # 2. Full unit-test proof suite compiled with overflow checks on.
            test_wrapper = tmp_path / "test_root.rs"
            test_wrapper.write_text(
                f'#[path = "{MODEL.as_posix()}"]\npub mod pku_callgate_model;\n'
            )
            test_bin = tmp_path / "pku_callgate_tests"
            build = subprocess.run(
                [
                    "rustc",
                    "--edition=2021",
                    "--test",
                    "-C",
                    "overflow-checks=on",
                    str(test_wrapper),
                    "-o",
                    str(test_bin),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(test_bin), "-q"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_key_bytes_scanner_matches_cet_pku_opcode_rules(self):
        # ENDBR64 (F3 0F 1E FA) and LFENCE (0F AE E8, reg form) must be allowed.
        self.assertEqual(KEY_BYTES.hits(bytes([0xF3, 0x0F, 0x1E, 0xFA, 0x0F, 0xAE, 0xE8, 0xC3])), [])
        # WRPKRU (0F 01 EF) detected at exact offset (including unaligned inside immediates).
        self.assertEqual(KEY_BYTES.hits(bytes([0x90, 0x0F, 0x01, 0xEF, 0x90])), [1])
        self.assertEqual(KEY_BYTES.hits(bytes([0xB8, 0x00, 0x0F, 0x01, 0xEF])), [2])
        # XRSTOR memory forms (0F AE /5, mod != 3) and XRSTORS memory forms (0F C7 /3, mod != 3).
        for modrm in (0x28, 0x6C, 0xA8):
            self.assertEqual(KEY_BYTES.hits(bytes([0x0F, 0xAE, modrm])), [0])
        for modrm in (0x18, 0x5C, 0x98):
            self.assertEqual(KEY_BYTES.hits(bytes([0x0F, 0xC7, modrm])), [0])

    def test_gate_stub_template_has_only_declared_erim_checked_wrpkru_sites(self):
        src = GATE_TEMPLATE.read_text()
        arr_match = re.search(r"pub const TEMPLATE:\s*\[u8;\s*LEN\]\s*=\s*\[(.*?)\];", src, re.S)
        self.assertIsNotNone(arr_match, "TEMPLATE byte array missing from crates/sex-gate/src/template.rs")
        template = bytes(int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]{2}", arr_match.group(1)))

        wr_match = re.search(r"pub const WRPKRU:\s*\[usize;\s*4\]\s*=\s*\[(.*?)\];", src)
        self.assertIsNotNone(wr_match, "WRPKRU offset array missing from template.rs")
        declared = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", wr_match.group(1))]

        # Zero stray WRPKRU/XRSTOR/XRSTORS anywhere outside the 4 declared WRPKRU sites.
        self.assertEqual(KEY_BYTES.hits(template), declared)

        # Every declared WRPKRU is ERIM-checked: mov eax, imm; xor ecx,ecx; xor edx,edx; wrpkru; cmp eax, imm; jne ud2.
        for w in declared:
            self.assertEqual(template[w - 9], 0xB8, f"missing mov eax, imm32 before WRPKRU at {w:#x}")
            self.assertEqual(template[w - 4 : w + 4], bytes([0x31, 0xC9, 0x31, 0xD2, 0x0F, 0x01, 0xEF, 0x3D]))
            self.assertEqual(template[w - 8 : w - 4], template[w + 4 : w + 8], f"imm mismatch at {w:#x}")
            if template[w + 8] == 0x75:
                rel = int.from_bytes(template[w + 9 : w + 10], "little", signed=True)
                target = w + 10 + rel
            else:
                self.assertEqual(template[w + 8 : w + 10], bytes([0x0F, 0x85]), f"missing jne at {w:#x}")
                rel = int.from_bytes(template[w + 10 : w + 14], "little", signed=True)
                target = w + 14 + rel
            self.assertEqual(template[target : target + 2], bytes([0x0F, 0x0B]), f"jne at {w:#x} must hit ud2")

    def test_kernel_gate_source_preserves_ro_trampolines_revocation_and_fault_unwind(self):
        src = KERNEL_GATE.read_text()
        # Stub pages mapped under key 0, non-writable (F::empty()), int3-filled.
        self.assertIn("page(va, 0, F::empty(), 0xCC)", src)
        # Matrix page mapped under key 0, non-writable, non-executable.
        self.assertIn("page(MATRIX, 0, F::NO_EXECUTE, MATRIX_UNSET)", src)
        # Revocation writes 3-state MATRIX_REVOKED (2) via atomic SeqCst store (and lock-free revoke_pd);
        # activation uses CAS(MATRIX_UNSET -> MATRIX_ACTIVE) so revoked slots never flash active.
        self.assertIn("const MATRIX_UNSET: u8 = 0;", src)
        self.assertIn("const MATRIX_ACTIVE: u8 = 1;", src)
        self.assertIn("const MATRIX_REVOKED: u8 = 2;", src)
        self.assertIn("AtomicU8::from_ptr", src)
        self.assertIn("store(state, Ordering::SeqCst)", src)
        self.assertIn(
            "compare_exchange(MATRIX_UNSET, MATRIX_ACTIVE, Ordering::SeqCst, Ordering::SeqCst)",
            src,
        )
        self.assertIn("pub fn revoke_pd(pd: u32)", src)
        self.assertIn("set_matrix(matrix, i as u32 + 1, MATRIX_REVOKED)", src)
        self.assertIn("set_matrix(st.matrix, i as u32 + 1, MATRIX_REVOKED)", src)
        # Immutable dead-stub slot reuse requires matching (caller, callee, entry).
        self.assertIn(
            "!live(b.object, b.generation) && b.caller == caller.id && b.callee == callee.id && b.entry == entry",
            src,
        )
        # Trusted-domain predicate forbids key 0, FRAME_KEY, RECORD_KEY, and UNTRUSTED.
        self.assertIn("k != 0 && k != FRAME_KEY && k != RECORD_KEY", src)
        self.assertIn("crate::pku::UNTRUSTED", src)
        # Callee fault unwind restores caller PKRU and scrubs FPU/vector state.
        self.assertIn("crate::fpu::restore(&CLEAN_FPU)", src)
        self.assertIn('in("eax") caller.base_pkru_mask', src)

    def test_privileged_code_budget_holds(self):
        sys.path.insert(0, str(ROOT / "scripts" / "tests"))
        import test_kernel_design_guardrails as g  # noqa: E402

        crates = g.privileged_crate_files()
        linked = g.formatted_kernel_code_lines([f for files in crates.values() for f in files])
        total = g.formatted_kernel_code_lines() + linked
        self.assertLessEqual(
            total,
            g.PRIVILEGED_CODE_BUDGET,
            f"kernel-mode code {total} exceeds ceiling {g.PRIVILEGED_CODE_BUDGET}",
        )


if __name__ == "__main__":
    unittest.main()
