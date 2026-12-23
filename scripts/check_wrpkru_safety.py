#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pure-Python ELF64 binary safety scanner for PKU-bypass opcodes.

Scans executable (PF_X) PT_LOAD segments of ELF64 binaries for byte sequences
that can alter PKRU in user space:
  - 0F 01 EF            WRPKRU   (always forbidden in non-allowlisted binaries)
  - 0F 01 EE            RDPKRU   (optional via --forbid-rdpkru)
  - 0F AE /5 (mod!=3)   XRSTOR   (optional via --check-xrstor)
  - 0F C7 /3 (mod!=3)   XRSTORS  (optional via --check-xrstor)

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import fnmatch
import json
import os
from pathlib import Path
import struct
import sys
from typing import Iterable, List, Optional, Sequence, Tuple

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
ELF64_EHDR_SIZE = 64
ELF64_PHDR_MIN_SIZE = 56
PT_LOAD = 1
PF_X = 0x1

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB
CONTEXT_RADIUS = 8


class ElfFormatError(ValueError):
    """Raised when a file with ELF magic is truncated or structurally invalid."""


@dataclass(frozen=True)
class ProgramHeader:
    index: int
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int

    @property
    def is_executable_load(self) -> bool:
        return self.p_type == PT_LOAD and (self.p_flags & PF_X) != 0


@dataclass(frozen=True)
class Finding:
    instruction: str
    vaddr: int
    vaddr_hex: str
    file_offset: int
    file_offset_hex: str
    segment_index: int
    bytes: str
    context: str


@dataclass
class FileScanResult:
    path: str
    status: str  # clean | violation | allowlisted | error | skipped_non_elf
    allowlisted: bool = False
    audit_note: Optional[str] = None
    executable_segments: int = 0
    bytes_scanned: int = 0
    error: Optional[str] = None
    findings: List[Finding] = field(default_factory=list)


def is_elf_file(path: Path) -> bool:
    """Return True if the file begins with the 4-byte ELF magic."""
    with path.open("rb") as fh:
        return fh.read(4) == ELF_MAGIC


def parse_elf64_exec_segments(fh, file_size: int) -> List[ProgramHeader]:
    """Parse ELF64 header and return all PT_LOAD segments with PF_X set.

    Raises ElfFormatError on any truncation or out-of-bounds header/segment.
    """
    fh.seek(0)
    ehdr = fh.read(ELF64_EHDR_SIZE)
    if len(ehdr) < ELF64_EHDR_SIZE:
        raise ElfFormatError(
            f"truncated ELF64 header: expected {ELF64_EHDR_SIZE} bytes, got {len(ehdr)}"
        )

    if ehdr[:4] != ELF_MAGIC:
        raise ElfFormatError("missing ELF magic")

    ei_class = ehdr[4]
    if ei_class != ELFCLASS64:
        raise ElfFormatError(f"unsupported ELF class {ei_class} (expected ELF64={ELFCLASS64})")

    ei_data = ehdr[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        raise ElfFormatError(f"invalid ELF data encoding {ei_data}")

    # ELF64_Ehdr layout after 16-byte e_ident:
    # e_type(H), e_machine(H), e_version(I), e_entry(Q), e_phoff(Q),
    # e_shoff(Q), e_flags(I), e_ehsize(H), e_phentsize(H), e_phnum(H),
    # e_shentsize(H), e_shnum(H), e_shstrndx(H)
    (
        _e_type,
        _e_machine,
        _e_version,
        _e_entry,
        e_phoff,
        _e_shoff,
        _e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        _e_shentsize,
        _e_shnum,
        _e_shstrndx,
    ) = struct.unpack(endian + "HHIQQQIHHHHHH", ehdr[16:64])

    if e_ehsize < ELF64_EHDR_SIZE:
        raise ElfFormatError(f"invalid e_ehsize {e_ehsize} (< {ELF64_EHDR_SIZE})")

    if e_phnum == 0:
        return []

    if e_phentsize < ELF64_PHDR_MIN_SIZE:
        raise ElfFormatError(
            f"invalid e_phentsize {e_phentsize} (< {ELF64_PHDR_MIN_SIZE})"
        )

    ph_table_size = e_phentsize * e_phnum
    if e_phoff + ph_table_size > file_size:
        raise ElfFormatError(
            f"program header table out of bounds: phoff={e_phoff:#x}, "
            f"size={ph_table_size}, file_size={file_size}"
        )

    exec_segments: List[ProgramHeader] = []
    phdr_fmt = endian + "IIQQQQQQ"

    for idx in range(e_phnum):
        fh.seek(e_phoff + idx * e_phentsize)
        raw = fh.read(ELF64_PHDR_MIN_SIZE)
        if len(raw) < ELF64_PHDR_MIN_SIZE:
            raise ElfFormatError(f"truncated program header at index {idx}")

        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = (
            struct.unpack(phdr_fmt, raw)
        )
        phdr = ProgramHeader(
            index=idx,
            p_type=p_type,
            p_flags=p_flags,
            p_offset=p_offset,
            p_vaddr=p_vaddr,
            p_paddr=p_paddr,
            p_filesz=p_filesz,
            p_memsz=p_memsz,
            p_align=p_align,
        )
        if phdr.is_executable_load:
            if p_offset + p_filesz > file_size:
                raise ElfFormatError(
                    f"PT_LOAD PF_X segment {idx} out of bounds: "
                    f"p_offset={p_offset:#x}, p_filesz={p_filesz:#x}, file_size={file_size:#x}"
                )
            exec_segments.append(phdr)

    return exec_segments


def classify_opcode(
    b1: int,
    b2: int,
    *,
    forbid_rdpkru: bool = False,
    check_xrstor: bool = False,
) -> Optional[str]:
    """Classify the 2 bytes following 0x0F. Returns mnemonic name or None."""
    if b1 == 0x01:
        if b2 == 0xEF:
            return "WRPKRU"
        if forbid_rdpkru and b2 == 0xEE:
            return "RDPKRU"
        return None

    if check_xrstor:
        mod = (b2 >> 6) & 0x3
        reg = (b2 >> 3) & 0x7
        # Memory form only (mod != 3): avoids false-positive on LFENCE (0F AE E8..EF).
        if mod != 3:
            if b1 == 0xAE and reg == 5:
                return "XRSTOR"
            if b1 == 0xC7 and reg == 3:
                return "XRSTORS"

    return None


def _format_context(
    fh,
    seg: ProgramHeader,
    seg_off: int,
    match_len: int = 3,
    radius: int = CONTEXT_RADIUS,
) -> Tuple[str, str]:
    """Read matched bytes and surrounding context within the segment."""
    saved_pos = fh.tell()
    try:
        ctx_start = max(0, seg_off - radius)
        ctx_end = min(seg.p_filesz, seg_off + match_len + radius)
        fh.seek(seg.p_offset + ctx_start)
        raw = fh.read(ctx_end - ctx_start)
    finally:
        fh.seek(saved_pos)

    rel_start = seg_off - ctx_start
    rel_end = rel_start + match_len
    before = raw[:rel_start]
    matched = raw[rel_start:rel_end]
    after = raw[rel_end:]

    parts: List[str] = []
    if before:
        parts.append(" ".join(f"{b:02x}" for b in before))
    matched_hex = " ".join(f"{b:02x}" for b in matched)
    parts.append(f"[{matched_hex}]")
    if after:
        parts.append(" ".join(f"{b:02x}" for b in after))

    return matched_hex, " ".join(parts)


def scan_segment(
    fh,
    seg: ProgramHeader,
    *,
    forbid_rdpkru: bool = False,
    check_xrstor: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> List[Finding]:
    """Scan a single executable PT_LOAD segment chunk-by-chunk with 2-byte overlap."""
    if seg.p_filesz < 3:
        return []

    effective_chunk = max(3, chunk_size)
    findings: List[Finding] = []
    pos = 0
    tail = b""

    fh.seek(seg.p_offset)
    while pos < seg.p_filesz:
        to_read = min(effective_chunk, seg.p_filesz - pos)
        chunk = fh.read(to_read)
        if not chunk:
            raise ElfFormatError(
                f"unexpected EOF while reading segment {seg.index} at offset {pos:#x}"
            )

        buf = tail + chunk
        buf_base = pos - len(tail)
        limit = len(buf) - 2

        idx = buf.find(0x0F, 0)
        while idx != -1 and idx < limit:
            insn = classify_opcode(
                buf[idx + 1],
                buf[idx + 2],
                forbid_rdpkru=forbid_rdpkru,
                check_xrstor=check_xrstor,
            )
            if insn is not None:
                seg_off = buf_base + idx
                vaddr = seg.p_vaddr + seg_off
                file_off = seg.p_offset + seg_off
                matched_hex, ctx = _format_context(fh, seg, seg_off)
                findings.append(
                    Finding(
                        instruction=insn,
                        vaddr=vaddr,
                        vaddr_hex=f"{vaddr:#x}",
                        file_offset=file_off,
                        file_offset_hex=f"{file_off:#x}",
                        segment_index=seg.index,
                        bytes=matched_hex,
                        context=ctx,
                    )
                )
            idx = buf.find(0x0F, idx + 1)

        pos += len(chunk)
        tail = buf[-2:] if len(buf) >= 2 else buf

    return findings


def is_allowlisted(path: Path, patterns: Sequence[str]) -> Optional[str]:
    """Return matching allowlist pattern if path matches by basename or full path."""
    if not patterns:
        return None
    name = path.name
    posix_path = path.as_posix()
    for pat in patterns:
        if not pat:
            continue
        if (
            name == pat
            or fnmatch.fnmatch(name, pat)
            or fnmatch.fnmatch(posix_path, pat)
            or posix_path.endswith("/" + pat)
        ):
            return pat
    return None


def scan_elf_file(
    path: Path,
    *,
    forbid_rdpkru: bool = False,
    check_xrstor: bool = False,
    allowlist: Sequence[str] = (),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    skip_non_elf: bool = True,
) -> FileScanResult:
    """Scan a single file. Non-ELF files are skipped when skip_non_elf=True.

    Files starting with ELF magic that are truncated or corrupt fail closed
    with status='error'.
    """
    path_str = str(path)
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        return FileScanResult(path=path_str, status="error", error=str(exc))

    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
            if magic != ELF_MAGIC:
                if skip_non_elf:
                    return FileScanResult(path=path_str, status="skipped_non_elf")
                return FileScanResult(
                    path=path_str,
                    status="error",
                    error="not an ELF file (missing \\x7fELF magic)",
                )

            exec_segments = parse_elf64_exec_segments(fh, file_size)
            all_findings: List[Finding] = []
            bytes_scanned = 0
            for seg in exec_segments:
                bytes_scanned += seg.p_filesz
                all_findings.extend(
                    scan_segment(
                        fh,
                        seg,
                        forbid_rdpkru=forbid_rdpkru,
                        check_xrstor=check_xrstor,
                        chunk_size=chunk_size,
                    )
                )
    except (ElfFormatError, OSError) as exc:
        return FileScanResult(path=path_str, status="error", error=str(exc))

    matched_pat = is_allowlisted(path, allowlist)
    if matched_pat is not None:
        note = (
            f"allowlisted by pattern '{matched_pat}' "
            f"({len(all_findings)} opcode hit(s) observed in {len(exec_segments)} PF_X segment(s))"
        )
        return FileScanResult(
            path=path_str,
            status="allowlisted",
            allowlisted=True,
            audit_note=note,
            executable_segments=len(exec_segments),
            bytes_scanned=bytes_scanned,
            findings=all_findings,
        )

    status = "violation" if all_findings else "clean"
    return FileScanResult(
        path=path_str,
        status=status,
        allowlisted=False,
        executable_segments=len(exec_segments),
        bytes_scanned=bytes_scanned,
        findings=all_findings,
    )


def collect_target_files(targets: Iterable[Path]) -> Tuple[List[Path], List[FileScanResult]]:
    """Expand files and directories recursively in deterministic sorted order."""
    files: List[Path] = []
    errors: List[FileScanResult] = []
    for target in targets:
        if not target.exists():
            errors.append(
                FileScanResult(
                    path=str(target),
                    status="error",
                    error=f"path does not exist: {target}",
                )
            )
            continue
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for root, dirs, filenames in os.walk(target):
                dirs.sort()
                for filename in sorted(filenames):
                    candidate = Path(root) / filename
                    if candidate.is_file() and not candidate.is_symlink():
                        files.append(candidate)
        else:
            errors.append(
                FileScanResult(
                    path=str(target),
                    status="error",
                    error=f"unsupported file type: {target}",
                )
            )
    return files, errors


def scan_paths(
    targets: Sequence[Path],
    *,
    forbid_rdpkru: bool = False,
    check_xrstor: bool = False,
    allowlist: Sequence[str] = (),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict:
    """Scan all target files/directories and return a structured report dict."""
    files, results = collect_target_files(targets)
    for file_path in files:
        results.append(
            scan_elf_file(
                file_path,
                forbid_rdpkru=forbid_rdpkru,
                check_xrstor=check_xrstor,
                allowlist=allowlist,
                chunk_size=chunk_size,
                skip_non_elf=True,
            )
        )

    files_clean = sum(1 for r in results if r.status == "clean")
    files_allowlisted = sum(1 for r in results if r.status == "allowlisted")
    files_violating = sum(1 for r in results if r.status == "violation")
    files_errored = sum(1 for r in results if r.status == "error")
    files_skipped = sum(1 for r in results if r.status == "skipped_non_elf")
    files_scanned = files_clean + files_allowlisted + files_violating
    total_violations = sum(len(r.findings) for r in results if r.status == "violation")
    passed = files_violating == 0 and files_errored == 0

    return {
        "schema_version": 1,
        "options": {
            "forbid_rdpkru": forbid_rdpkru,
            "check_xrstor": check_xrstor,
            "allowlist": list(allowlist),
        },
        "summary": {
            "files_scanned": files_scanned,
            "files_clean": files_clean,
            "files_allowlisted": files_allowlisted,
            "files_violating": files_violating,
            "files_errored": files_errored,
            "files_skipped_non_elf": files_skipped,
            "total_violations": total_violations,
            "passed": passed,
        },
        "results": [asdict(r) for r in results],
    }


def _parse_allowlist(raw_values: Optional[Sequence[str]]) -> List[str]:
    patterns: List[str] = []
    if not raw_values:
        return patterns
    for item in raw_values:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                patterns.append(stripped)
    return patterns


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan ELF64 executable (PF_X) PT_LOAD segments for forbidden "
            "WRPKRU (0F 01 EF) and optional RDPKRU/XRSTOR/XRSTORS opcodes."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="ELF64 files or directories to scan recursively.",
    )
    parser.add_argument(
        "--forbid-rdpkru",
        action="store_true",
        help="Also flag RDPKRU (0F 01 EE) in PF_X segments.",
    )
    parser.add_argument(
        "--check-xrstor",
        action="store_true",
        help="Also flag XRSTOR (0F AE /5, memory) and XRSTORS (0F C7 /3, memory) in PF_X segments.",
    )
    parser.add_argument(
        "--allowlist",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Basename or glob pattern to allowlist (repeatable or comma-separated, e.g. sexos-kernel,trampoline).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON scan report to this path.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress clean-file lines; still print violations, errors, and allowlist audit notes.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    allowlist = _parse_allowlist(args.allowlist)

    report = scan_paths(
        args.paths,
        forbid_rdpkru=args.forbid_rdpkru,
        check_xrstor=args.check_xrstor,
        allowlist=allowlist,
    )

    for entry in report["results"]:
        status = entry["status"]
        path = entry["path"]
        if status == "violation":
            for finding in entry["findings"]:
                print(
                    f"VIOLATION {path}: {finding['instruction']} at vaddr={finding['vaddr_hex']} "
                    f"(file_off={finding['file_offset_hex']}, seg={finding['segment_index']}) "
                    f"ctx=[{finding['context']}]",
                    file=sys.stderr,
                )
        elif status == "error":
            print(f"ERROR {path}: {entry['error']}", file=sys.stderr)
        elif status == "allowlisted":
            print(f"AUDIT {path}: {entry['audit_note']}")
        elif status == "clean" and not args.quiet:
            print(
                f"OK {path}: {entry['executable_segments']} PF_X segment(s), "
                f"{entry['bytes_scanned']} bytes scanned"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
