#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/check_wrpkru_safety.py."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

SPEC = importlib.util.spec_from_file_location(
    "check_wrpkru_safety",
    Path(__file__).resolve().parents[1] / "check_wrpkru_safety.py",
)
SCANNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = SCANNER
SPEC.loader.exec_module(SCANNER)

PF_X = 0x1
PF_W = 0x2
PF_R = 0x4
PT_LOAD = 1
PT_NOTE = 4


def build_minimal_elf64(
    segments: list[tuple[int, int, int, bytes]],
    *,
    ei_data: int = 1,
) -> bytes:
    """Build a valid minimal ELF64 binary with the given segments.

    Each segment tuple is (p_type, p_flags, p_vaddr, payload_bytes).
    """
    endian = "<" if ei_data == 1 else ">"
    ehdr_size = 64
    phdr_size = 56
    e_phnum = len(segments)
    e_phoff = ehdr_size if e_phnum else 0

    e_ident = struct.pack(
        "4sBBBBB7s",
        b"\x7fELF",
        2,  # ELFCLASS64
        ei_data,
        1,  # EV_CURRENT
        0,  # ELFOSABI_NONE
        0,  # ABI version
        b"\x00" * 7,
    )
    ehdr = e_ident + struct.pack(
        endian + "HHIQQQIHHHHHH",
        3,  # ET_DYN
        62,  # EM_X86_64
        1,  # EV_CURRENT
        segments[0][2] if segments else 0,  # e_entry
        e_phoff,
        0,  # e_shoff
        0,  # e_flags
        ehdr_size,
        phdr_size,
        e_phnum,
        0,  # e_shentsize
        0,  # e_shnum
        0,  # e_shstrndx
    )

    data_offset = ehdr_size + phdr_size * e_phnum
    phdrs = bytearray()
    payload_blob = bytearray()

    for p_type, p_flags, p_vaddr, payload in segments:
        seg_offset = data_offset + len(payload_blob)
        filesz = len(payload)
        phdrs.extend(
            struct.pack(
                endian + "IIQQQQQQ",
                p_type,
                p_flags,
                seg_offset,
                p_vaddr,
                p_vaddr,
                filesz,
                filesz,
                0x1000,
            )
        )
        payload_blob.extend(payload)

    return bytes(ehdr + phdrs + payload_blob)


class WrpkruSafetyScannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_elf(self, rel_name: str, data: bytes) -> Path:
        path = self.tmp_path / rel_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_clean_elf64_passes(self) -> None:
        code = b"\x55\x48\x89\xe5\x90\x90\x5d\xc3"
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0x401000, code)])
        path = self._write_elf("clean_app", elf)

        result = SCANNER.scan_elf_file(path)
        self.assertEqual(result.status, "clean")
        self.assertEqual(result.executable_segments, 1)
        self.assertEqual(result.bytes_scanned, len(code))
        self.assertEqual(result.findings, [])

    def test_wrpkru_in_pf_x_fails_with_exact_vaddr(self) -> None:
        # 5 NOPs followed by WRPKRU (0F 01 EF) followed by RET
        code = b"\x90" * 5 + b"\x0f\x01\xef" + b"\xc3"
        base_vaddr = 0x401000
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, base_vaddr, code)])
        path = self._write_elf("bad_app", elf)

        result = SCANNER.scan_elf_file(path)
        self.assertEqual(result.status, "violation")
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.instruction, "WRPKRU")
        self.assertEqual(finding.vaddr, base_vaddr + 5)
        self.assertEqual(finding.vaddr_hex, hex(base_vaddr + 5))
        self.assertEqual(finding.bytes, "0f 01 ef")
        self.assertIn("[0f 01 ef]", finding.context)

    def test_wrpkru_in_non_executable_data_segment_no_false_positive(self) -> None:
        clean_code = b"\x90" * 16 + b"\xc3"
        rodata_with_wrpkru = b"\x00\x0f\x01\xef\x00\x0f\xae\x28\x0f\xc7\x18"
        rwdata_with_wrpkru = b"\x0f\x01\xef" * 4
        elf = build_minimal_elf64(
            [
                (PT_LOAD, PF_R | PF_X, 0x401000, clean_code),
                (PT_LOAD, PF_R, 0x402000, rodata_with_wrpkru),
                (PT_LOAD, PF_R | PF_W, 0x403000, rwdata_with_wrpkru),
                (PT_NOTE, PF_R | PF_X, 0x404000, b"\x0f\x01\xef"),
            ]
        )
        path = self._write_elf("data_only_app", elf)

        result = SCANNER.scan_elf_file(path, forbid_rdpkru=True, check_xrstor=True)
        self.assertEqual(result.status, "clean")
        self.assertEqual(result.executable_segments, 1)
        self.assertEqual(result.findings, [])

    def test_wrpkru_spanning_chunk_boundary_caught(self) -> None:
        # Place 0F 01 EF at offset 15 so with chunk_size=16:
        # chunk 0 ends with 0x0F (offset 15), chunk 1 starts with 0x01 0xEF (offsets 16, 17).
        # Also place a second WRPKRU at offset 30 (0F 01 at end of chunk 1, EF at start of chunk 2).
        code = bytearray(b"\x90" * 48)
        code[15:18] = b"\x0f\x01\xef"
        code[30:33] = b"\x0f\x01\xef"
        base_vaddr = 0x500000
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, base_vaddr, bytes(code))])
        path = self._write_elf("chunk_boundary_app", elf)

        result = SCANNER.scan_elf_file(path, chunk_size=16)
        self.assertEqual(result.status, "violation")
        self.assertEqual([f.vaddr for f in result.findings], [base_vaddr + 15, base_vaddr + 30])

    def test_wrpkru_at_segment_end_caught(self) -> None:
        code = b"\x90" * 13 + b"\x0f\x01\xef"
        base_vaddr = 0x600000
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, base_vaddr, code)])
        path = self._write_elf("seg_end_app", elf)

        result = SCANNER.scan_elf_file(path, chunk_size=8)
        self.assertEqual(result.status, "violation")
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].vaddr, base_vaddr + 13)

    def test_allowlisted_kernel_binary_passes_with_audit_note(self) -> None:
        code = b"\x90\x0f\x01\xef\xc3"
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0xFFFFFFFF80000000, code)])
        path = self._write_elf("boot/sexos-kernel", elf)

        report = SCANNER.scan_paths([path], allowlist=["sexos-kernel"])
        self.assertTrue(report["summary"]["passed"])
        self.assertEqual(report["summary"]["files_allowlisted"], 1)
        self.assertEqual(report["summary"]["files_violating"], 0)
        entry = report["results"][0]
        self.assertEqual(entry["status"], "allowlisted")
        self.assertTrue(entry["allowlisted"])
        self.assertIsNotNone(entry["audit_note"])
        self.assertIn("sexos-kernel", entry["audit_note"])
        self.assertEqual(len(entry["findings"]), 1)

    def test_rdpkru_optional_flag(self) -> None:
        code = b"\x90\x0f\x01\xee\xc3"
        base_vaddr = 0x401000
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, base_vaddr, code)])
        path = self._write_elf("rdpkru_app", elf)

        default_res = SCANNER.scan_elf_file(path, forbid_rdpkru=False)
        self.assertEqual(default_res.status, "clean")

        strict_res = SCANNER.scan_elf_file(path, forbid_rdpkru=True)
        self.assertEqual(strict_res.status, "violation")
        self.assertEqual(len(strict_res.findings), 1)
        self.assertEqual(strict_res.findings[0].instruction, "RDPKRU")
        self.assertEqual(strict_res.findings[0].vaddr, base_vaddr + 1)

    def test_xrstor_and_xrstors_detection_and_modrm_filtering(self) -> None:
        # Layout:
        #  0..2:  0F AE 20  -> XSAVE [rax]    (reg=4, mod=0) -> MUST NOT MATCH
        #  3..5:  0F AE E8  -> LFENCE         (reg=5, mod=3) -> MUST NOT MATCH
        #  6..8:  0F AE 28  -> XRSTOR [rax]   (reg=5, mod=0) -> MATCH XRSTOR
        #  9..11: 0F AE 6D  -> XRSTOR [rbp+d] (reg=5, mod=1) -> MATCH XRSTOR
        # 12..14: 0F C7 08  -> CMPXCHG8B [rax](reg=1, mod=0) -> MUST NOT MATCH
        # 15..17: 0F C7 D8  -> mod=3, reg=3   (register form)-> MUST NOT MATCH
        # 18..20: 0F C7 18  -> XRSTORS [rax]  (reg=3, mod=0) -> MATCH XRSTORS
        # 21..23: 0F C7 9F  -> XRSTORS [rdi+d](reg=3, mod=2) -> MATCH XRSTORS
        code = (
            b"\x0f\xae\x20"
            b"\x0f\xae\xe8"
            b"\x0f\xae\x28"
            b"\x0f\xae\x6d"
            b"\x0f\xc7\x08"
            b"\x0f\xc7\xd8"
            b"\x0f\xc7\x18"
            b"\x0f\xc7\x9f"
        )
        base_vaddr = 0x700000
        elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, base_vaddr, code)])
        path = self._write_elf("xrstor_app", elf)

        # Disabled by default
        res_off = SCANNER.scan_elf_file(path, check_xrstor=False)
        self.assertEqual(res_off.status, "clean")

        # Enabled
        res_on = SCANNER.scan_elf_file(path, check_xrstor=True)
        self.assertEqual(res_on.status, "violation")
        got = [(f.instruction, f.vaddr) for f in res_on.findings]
        self.assertEqual(
            got,
            [
                ("XRSTOR", base_vaddr + 6),
                ("XRSTOR", base_vaddr + 9),
                ("XRSTORS", base_vaddr + 18),
                ("XRSTORS", base_vaddr + 21),
            ],
        )

    def test_directory_scan_skips_non_elf_files(self) -> None:
        scan_dir = self.tmp_path / "rootfs"
        scan_dir.mkdir()
        (scan_dir / "README.txt").write_text("0f 01 ef is not an elf", encoding="utf-8")
        (scan_dir / "empty.bin").write_bytes(b"")
        (scan_dir / "tiny.bin").write_bytes(b"\x01\x02")
        clean_elf = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0x401000, b"\x90\xc3")])
        (scan_dir / "bin").mkdir()
        (scan_dir / "bin" / "hello").write_bytes(clean_elf)

        report = SCANNER.scan_paths([scan_dir])
        self.assertTrue(report["summary"]["passed"])
        self.assertEqual(report["summary"]["files_scanned"], 1)
        self.assertEqual(report["summary"]["files_clean"], 1)
        self.assertEqual(report["summary"]["files_skipped_non_elf"], 3)
        self.assertEqual(report["summary"]["files_errored"], 0)

    def test_truncated_elf_header_fails_closed(self) -> None:
        path = self._write_elf("truncated_elf", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16)
        report = SCANNER.scan_paths([path])
        self.assertFalse(report["summary"]["passed"])
        self.assertEqual(report["summary"]["files_errored"], 1)
        self.assertEqual(report["results"][0]["status"], "error")
        self.assertIn("truncated ELF64 header", report["results"][0]["error"])

    def test_corrupt_elf_out_of_bounds_segment_fails_closed(self) -> None:
        elf = bytearray(
            build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0x401000, b"\x90" * 32)])
        )
        # Truncate the segment payload so p_offset + p_filesz > file_size
        corrupt = bytes(elf[:-10])
        path = self._write_elf("corrupt_seg_elf", corrupt)

        report = SCANNER.scan_paths([path])
        self.assertFalse(report["summary"]["passed"])
        self.assertEqual(report["summary"]["files_errored"], 1)
        self.assertIn("out of bounds", report["results"][0]["error"])

    def test_multiple_exec_segments_and_hex_context(self) -> None:
        seg0 = b"\x90" * 16
        seg1 = b"\x48\x89\xe5\x0f\x01\xef\x5d\xc3"
        elf = build_minimal_elf64(
            [
                (PT_LOAD, PF_R | PF_X, 0x401000, seg0),
                (PT_LOAD, PF_R | PF_X, 0x402000, seg1),
            ]
        )
        path = self._write_elf("multi_seg_app", elf)

        res = SCANNER.scan_elf_file(path)
        self.assertEqual(res.status, "violation")
        self.assertEqual(res.executable_segments, 2)
        self.assertEqual(len(res.findings), 1)
        f = res.findings[0]
        self.assertEqual(f.segment_index, 1)
        self.assertEqual(f.vaddr, 0x402003)
        self.assertEqual(f.context, "48 89 e5 [0f 01 ef] 5d c3")

    def test_cli_json_out_and_exit_codes(self) -> None:
        scan_dir = self.tmp_path / "sysroot"
        scan_dir.mkdir()
        clean = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0x401000, b"\x90\xc3")])
        kernel = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0xFFFFFFFF80000000, b"\x0f\x01\xef\xc3")])
        bad = build_minimal_elf64([(PT_LOAD, PF_R | PF_X, 0x401000, b"\x90\x0f\x01\xef")])
        (scan_dir / "clean").write_bytes(clean)
        (scan_dir / "sexos-kernel").write_bytes(kernel)
        (scan_dir / "bad_user").write_bytes(bad)

        json_path = self.tmp_path / "out" / "report.json"
        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            rc = SCANNER.main(
                [
                    str(scan_dir),
                    "--allowlist",
                    "sexos-kernel",
                    "--json-out",
                    str(json_path),
                ]
            )

        self.assertEqual(rc, 1)
        self.assertIn("VIOLATION", stderr_buf.getvalue())
        self.assertIn("AUDIT", stdout_buf.getvalue())
        self.assertTrue(json_path.exists())

        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertFalse(data["summary"]["passed"])
        self.assertEqual(data["summary"]["files_clean"], 1)
        self.assertEqual(data["summary"]["files_allowlisted"], 1)
        self.assertEqual(data["summary"]["files_violating"], 1)

        # Now remove bad_user and verify CLI returns 0
        (scan_dir / "bad_user").unlink()
        stdout_buf2, stderr_buf2 = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout_buf2), redirect_stderr(stderr_buf2):
            rc2 = SCANNER.main([str(scan_dir), "--allowlist", "sexos-kernel"])
        self.assertEqual(rc2, 0)
        self.assertEqual(stderr_buf2.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
