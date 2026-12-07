#!/usr/bin/env python3
"""SexOS v1.0 Frozen Syscall & sex-pdx ABI Compatibility CI Guard.

Enforces strict additive-only ABI evolution against a checked-in baseline
snapshot (`docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json`):
  - Syscall numbers parsed from `kernel/src/syscalls/` dispatch table:
      * Brand-new unused syscall number -> ALLOWED (additive; `--update` records it)
      * Renumbered / reassigned syscall -> FAIL (ABI breakage)
      * Removed frozen syscall          -> FAIL (ABI breakage)
      * Duplicate syscall number        -> FAIL (ABI breakage)
  - Public `OP_*` opcodes parsed from `crates/sex-pdx/src/lib.rs`:
      * Brand-new unused opcode         -> ALLOWED (additive)
      * Renumbered / removed / duplicate -> FAIL (ABI breakage)
  - Public `#[repr(C...)]` structs across `crates/sex-pdx/src/*.rs`:
      * Brand-new `#[repr(C)]` struct   -> ALLOWED (additive)
      * Field reorder / type / name / repr change -> FAIL (layout hash mismatch)
      * Removed frozen `#[repr(C)]` struct        -> FAIL (ABI breakage)

Pure Python stdlib only (no third-party dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_SNAPSHOT_REL = Path("docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json")


def strip_rust_comments(text: str) -> str:
    """Remove Rust line/block comments while preserving string/char literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False
    in_char = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        # Only treat `'` as a char literal if it looks like `'x'` or `'\x'`, not a lifetime `'a`.
        if ch == "'" and i + 2 < n and (
            (text[i + 1] == "\\" and i + 3 < n) or text[i + 2] == "'"
        ):
            in_char = True
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    """Return index of the closing `}` matching `text[open_idx] == '{'`, skipping strings/comments."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "{":
        raise ValueError(f"Expected '{{' at index {open_idx}")
    depth = 0
    i = open_idx
    n = len(text)
    block_depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("Unclosed '{' in Rust source")


def _parse_rust_int(token: str) -> int | None:
    tok = token.strip().replace("_", "")
    # Strip optional integer type suffix (e.g., u64, usize)
    tok = re.sub(r"(u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize)$", "", tok)
    if not tok:
        return None
    try:
        return int(tok, 0)
    except ValueError:
        return None


def _derive_syscall_name(num: int, arm_count: int, raw_body: str, raw_header: str) -> str:
    """Derive a stable semantic identifier for a syscall dispatch arm."""
    # 1. Explicit symbolic tag in header/first-line comment (SYS_*, SYSCALL_*, PDX_*)
    first_lines = "\n".join((raw_header + " " + raw_body).splitlines()[:2])
    tag_match = re.search(r"//[^\n]*\b((?:SYSCALL|SYS|PDX)_[A-Z0-9_]+)\b", first_lines)
    if tag_match and arm_count == 1:
        return tag_match.group(1)

    clean_body = strip_rust_comments(raw_body).strip()

    # 2. If arm is a tombstone returning u64::MAX or 0 directly
    if clean_body in ("u64::MAX", "0", "1"):
        return f"RESERVED_SYSCALL_{num}"

    # 3. For multi-number arms (e.g. `54 | 55 => ...`, `57 | 59 => ...`), try per-number branch or qualify with handler
    handlers = re.findall(r"crate::[a-zA-Z0-9_]+(?:::[a-zA-Z0-9_]+)+", clean_body)
    # Filter out infrastructure helpers that appear inside many arms
    infra_prefixes = (
        "crate::core_local::",
        "crate::capability::",
        "crate::capability_slot::",
        "crate::service_restart::",
        "crate::program_frames::",
        "crate::smap::",
        "crate::serial::",
        "crate::console::",
    )
    primary_handlers = [
        h for h in handlers if not any(h.startswith(p) for p in infra_prefixes)
    ]

    if arm_count == 1:
        if primary_handlers:
            return primary_handlers[0]
        pdx_handlers = re.findall(r"sex_pdx::[a-zA-Z0-9_]+(?:::[a-zA-Z0-9_]+)+", clean_body)
        if pdx_handlers:
            return pdx_handlers[0]
        # Direct local helper call like `region_query(...)` (exclude `::method(` and `.method(`)
        local_call = re.search(r"(?<![:.])\b([a-z_][a-z0-9_]*)\s*\(", clean_body)
        if local_call:
            return f"fn::{local_call.group(1)}"
        return f"SYSCALL_{num}"

    # Multi-number arm: check for `if rax == <num> { <handler> }` pattern
    if_branch = re.search(
        rf"if\s+rax\s*==\s*{num}\s*\{{([^}}]+)\}}", clean_body
    )
    if if_branch:
        branch_handlers = [
            h
            for h in re.findall(
                r"crate::[a-zA-Z0-9_]+(?:::[a-zA-Z0-9_]+)+", if_branch.group(1)
            )
            if not any(h.startswith(p) for p in infra_prefixes)
        ]
        if branch_handlers:
            return branch_handlers[0]
    else_branch = re.search(r"else\s*\{([^}]+)\}", clean_body)
    if else_branch and re.search(r"if\s+rax\s*==\s*\d+", clean_body):
        branch_handlers = [
            h
            for h in re.findall(
                r"crate::[a-zA-Z0-9_]+(?:::[a-zA-Z0-9_]+)+", else_branch.group(1)
            )
            if not any(h.startswith(p) for p in infra_prefixes)
        ]
        if branch_handlers:
            return branch_handlers[0]

    if primary_handlers:
        return f"{primary_handlers[0]}#{num}"
    local_call = re.search(r"(?<![:.])\b([a-z_][a-z0-9_]*)\s*\(", clean_body)
    if local_call:
        return f"fn::{local_call.group(1)}#{num}"
    return f"SYSCALL_{num}"


def parse_kernel_syscalls(syscalls_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Parse live syscall numbers from `kernel/src/syscalls/mod.rs`.

    Returns:
      - `syscalls`: mapping of `str(number) -> canonical_name` (sorted by numeric value)
      - `duplicates`: list of duplicate-number violation records
    """
    mod_rs = syscalls_dir / "mod.rs"
    if not mod_rs.is_file():
        raise FileNotFoundError(f"Syscall dispatch file not found: {mod_rs}")

    src = mod_rs.read_text(encoding="utf-8")

    # Locate `pub fn dispatch` and its main `match rax { ... }` block.
    dispatch_match = re.search(r"\bpub\s+fn\s+dispatch\b", src)
    if not dispatch_match:
        raise ValueError(f"Could not locate `pub fn dispatch` in {mod_rs}")
    dispatch_brace = src.find("{", dispatch_match.end())
    dispatch_end = find_matching_brace(src, dispatch_brace)
    dispatch_src = src[dispatch_brace : dispatch_end + 1]

    # Prefer `let result = match rax {`, fall back to the largest `match rax {` in `dispatch`.
    match_hdr = re.search(r"\blet\s+result\s*=\s*match\s+rax\s*\{", dispatch_src)
    if match_hdr:
        match_open = match_hdr.end() - 1
        match_close = find_matching_brace(dispatch_src, match_open)
    else:
        candidates = list(re.finditer(r"\bmatch\s+rax\s*\{", dispatch_src))
        if not candidates:
            raise ValueError(f"Could not locate `match rax {{ ... }}` in {mod_rs}")
        best = None
        for cand in candidates:
            o = cand.end() - 1
            c = find_matching_brace(dispatch_src, o)
            if best is None or (c - o) > (best[1] - best[0]):
                best = (o, c)
        assert best is not None
        match_open, match_close = best

    body = dispatch_src[match_open + 1 : match_close]

    # Walk top-level match arms at depth 0.
    syscalls_raw: list[tuple[int, str]] = []
    duplicates: list[dict[str, Any]] = []
    seen_numbers: dict[int, str] = {}

    i = 0
    n = len(body)
    while i < n:
        # Skip whitespace and comments before pattern
        while i < n:
            if body[i].isspace():
                i += 1
            elif body[i : i + 2] == "//":
                nl = body.find("\n", i)
                i = n if nl == -1 else nl + 1
            elif body[i : i + 2] == "/*":
                end_c = body.find("*/", i + 2)
                i = n if end_c == -1 else end_c + 2
            else:
                break
        if i >= n:
            break

        # Find `=>` at top level
        pat_start = i
        arrow_idx = body.find("=>", i)
        if arrow_idx == -1:
            break
        raw_pattern = body[pat_start:arrow_idx]
        clean_pattern = strip_rust_comments(raw_pattern).strip()

        # Advance past `=>` and whitespace
        j = arrow_idx + 2
        while j < n and body[j].isspace():
            j += 1
        if j >= n:
            break

        # Parse arm body: either `{ ... }` or expression until top-level `,`
        arm_body_start = j
        if body[j] == "{":
            arm_body_end = find_matching_brace(body, j) + 1
            raw_arm_body = body[arm_body_start:arm_body_end]
            j = arm_body_end
            # Optional trailing comma
            while j < n and body[j].isspace():
                j += 1
            if j < n and body[j] == ",":
                j += 1
        else:
            depth_brace = 0
            depth_paren = 0
            depth_bracket = 0
            in_str = False
            while j < n:
                ch = body[j]
                nxt = body[j + 1] if j + 1 < n else ""
                if in_str:
                    if ch == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if ch == '"':
                        in_str = False
                    j += 1
                    continue
                if ch == "/" and nxt == "/":
                    nl = body.find("\n", j)
                    j = n if nl == -1 else nl + 1
                    continue
                if ch == "/" and nxt == "*":
                    end_c = body.find("*/", j + 2)
                    j = n if end_c == -1 else end_c + 2
                    continue
                if ch == '"':
                    in_str = True
                    j += 1
                    continue
                if ch == "{":
                    depth_brace += 1
                elif ch == "}":
                    if depth_brace == 0:
                        break
                    depth_brace -= 1
                elif ch == "(":
                    depth_paren += 1
                elif ch == ")":
                    depth_paren = max(0, depth_paren - 1)
                elif ch == "[":
                    depth_bracket += 1
                elif ch == "]":
                    depth_bracket = max(0, depth_bracket - 1)
                elif ch == "," and depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
                    break
                j += 1
            # Capture trailing inline comment on same line after comma if present
            arm_body_end = j
            if j < n and body[j] == ",":
                j += 1
            line_end = body.find("\n", arm_body_end)
            trailing_comment = ""
            if line_end != -1:
                rest_of_line = body[arm_body_end:line_end]
                c_pos = rest_of_line.find("//")
                if c_pos != -1:
                    trailing_comment = rest_of_line[c_pos:]
            raw_arm_body = body[arm_body_start:arm_body_end] + " " + trailing_comment

        i = j

        # Skip wildcard `_`
        if clean_pattern == "_" or clean_pattern.startswith("_ "):
            continue

        # Split OR-patterns (`30 | 31 | 50 | 51`)
        parts = [p.strip() for p in clean_pattern.split("|") if p.strip()]
        nums: list[int] = []
        for p in parts:
            val = _parse_rust_int(p)
            if val is not None:
                nums.append(val)

        for num in nums:
            name = _derive_syscall_name(num, len(nums), raw_arm_body, raw_pattern)
            if num in seen_numbers:
                duplicates.append(
                    {
                        "number": num,
                        "first_name": seen_numbers[num],
                        "duplicate_name": name,
                    }
                )
            else:
                seen_numbers[num] = name
                syscalls_raw.append((num, name))

    syscalls_raw.sort(key=lambda item: item[0])
    syscalls = {str(num): name for num, name in syscalls_raw}
    return syscalls, duplicates


def parse_pdx_opcodes(pdx_src_dir: Path) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Parse public `OP_*` u64 constants from `crates/sex-pdx/src/lib.rs`."""
    lib_rs = pdx_src_dir / "lib.rs"
    if not lib_rs.is_file():
        return {}, []

    clean = strip_rust_comments(lib_rs.read_text(encoding="utf-8"))
    opcodes: dict[str, int] = {}
    value_to_name: dict[int, str] = {}
    duplicates: list[dict[str, Any]] = []

    pattern = re.compile(
        r"\bpub\s+const\s+(OP_[A-Z0-9_]+)\s*:\s*u64\s*=\s*([^;]+);"
    )
    for m in pattern.finditer(clean):
        name = m.group(1)
        val = _parse_rust_int(m.group(2))
        if val is None:
            continue
        if name in opcodes:
            duplicates.append({"kind": "opcode_name", "name": name, "value": val})
            continue
        if val in value_to_name:
            duplicates.append(
                {
                    "kind": "opcode_value",
                    "value": val,
                    "first_name": value_to_name[val],
                    "duplicate_name": name,
                }
            )
        else:
            value_to_name[val] = name
        opcodes[name] = val

    return dict(sorted(opcodes.items(), key=lambda kv: (kv[1], kv[0]))), duplicates


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` by commas at bracket/paren/angle depth 0."""
    parts: list[str] = []
    cur: list[str] = []
    depth_angle = 0
    depth_bracket = 0
    depth_paren = 0
    depth_brace = 0
    for ch in text:
        if ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle = max(0, depth_angle - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif (
            ch == ","
            and depth_angle == 0
            and depth_bracket == 0
            and depth_paren == 0
            and depth_brace == 0
        ):
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _normalize_type(ty: str) -> str:
    s = _normalize_whitespace(ty)
    s = re.sub(r"\s*;\s*", "; ", s)
    s = re.sub(r"\[\s+", "[", s)
    s = re.sub(r"\s+\]", "]", s)
    return s


def _compute_struct_signature_hash(repr_attr: str, fields: list[list[str]]) -> str:
    canonical = json.dumps(
        {"repr": repr_attr, "fields": fields},
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_repr_c_structs(pdx_src_dir: Path, repo_root: Path) -> dict[str, dict[str, Any]]:
    """Parse all public `#[repr(C...)]` structs across `crates/sex-pdx/src/*.rs`."""
    if not pdx_src_dir.is_dir():
        return {}

    structs: dict[str, dict[str, Any]] = {}
    attr_block_re = re.compile(
        r"((?:#\[[^\]]*\]\s*)+)pub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\{"
    )
    repr_c_re = re.compile(
        r"#\[\s*(repr\s*\(\s*C(?:\s*,(?:[^()]*|\([^)]*\))*)?\))\s*\]"
    )

    for rs_file in sorted(pdx_src_dir.rglob("*.rs")):
        clean = strip_rust_comments(rs_file.read_text(encoding="utf-8"))
        rel_path = rs_file.relative_to(repo_root).as_posix()
        mod_stem = rs_file.relative_to(pdx_src_dir).with_suffix("").as_posix().replace("/", "::")

        for m in attr_block_re.finditer(clean):
            attrs = m.group(1)
            repr_m = repr_c_re.search(attrs)
            if not repr_m:
                continue
            repr_attr = _normalize_whitespace(repr_m.group(1))
            struct_name = m.group(2)
            open_brace = m.end() - 1
            try:
                close_brace = find_matching_brace(clean, open_brace)
            except ValueError:
                continue
            fields_src = clean[open_brace + 1 : close_brace]

            fields: list[list[str]] = []
            for raw_field in _split_top_level_commas(fields_src):
                # Strip per-field attributes like #[cfg(...)]
                f_clean = re.sub(r"#\[[^\]]*\]", "", raw_field).strip()
                if not f_clean:
                    continue
                # Match optional visibility + field_name : field_type
                fm = re.match(
                    r"^(?:pub(?:\s*\([^)]*\))?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$",
                    f_clean,
                    re.DOTALL,
                )
                if not fm:
                    continue
                fname = fm.group(1)
                ftype = _normalize_type(fm.group(2))
                fields.append([fname, ftype])

            key = struct_name if mod_stem == "lib" else f"{mod_stem}::{struct_name}"
            structs[key] = {
                "file": rel_path,
                "repr": repr_attr,
                "fields": fields,
                "signature_hash": _compute_struct_signature_hash(repr_attr, fields),
            }

    return dict(sorted(structs.items()))


def collect_live_snapshot(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan live repository sources and build an ABI v1 snapshot dict."""
    syscalls_dir = repo_root / "kernel" / "src" / "syscalls"
    pdx_src_dir = repo_root / "crates" / "sex-pdx" / "src"

    syscalls, syscall_dups = parse_kernel_syscalls(syscalls_dir)
    pdx_opcodes, opcode_dups = parse_pdx_opcodes(pdx_src_dir)
    repr_c_structs = parse_repr_c_structs(pdx_src_dir, repo_root)

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "abi_version": "1.0",
        "policy": "additive-only",
        "syscalls": syscalls,
        "pdx_opcodes": pdx_opcodes,
        "repr_c_structs": repr_c_structs,
    }
    return snapshot, syscall_dups, opcode_dups


def compare_snapshots(
    baseline: dict[str, Any],
    live: dict[str, Any],
    syscall_dups: list[dict[str, Any]],
    opcode_dups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare live ABI against frozen baseline snapshot.

    Returns a structured report dict with:
      - `ok`: bool (True if zero breaking violations)
      - `violations`: list of breaking ABI violation dicts
      - `additions`: list of allowed additive change dicts
    """
    violations: list[dict[str, Any]] = []
    additions: list[dict[str, Any]] = []

    # 1. Duplicate syscall numbers in live code
    for dup in syscall_dups:
        violations.append(
            {
                "kind": "duplicate_syscall",
                "number": dup["number"],
                "message": (
                    f"Duplicate syscall number {dup['number']} "
                    f"({dup['first_name']} vs {dup['duplicate_name']})"
                ),
            }
        )

    # 2. Syscall comparison (strict additive-only)
    base_syscalls: dict[str, str] = baseline.get("syscalls", {})
    live_syscalls: dict[str, str] = live.get("syscalls", {})

    # Map name -> list of numbers in live to detect renumbering explicitly
    live_name_to_nums: dict[str, list[str]] = {}
    for num_str, name in live_syscalls.items():
        live_name_to_nums.setdefault(name, []).append(num_str)

    renumbered_live_nums: set[str] = set()

    for base_num, base_name in sorted(base_syscalls.items(), key=lambda kv: int(kv[0])):
        if base_num not in live_syscalls:
            moved_to = [
                n for n in live_name_to_nums.get(base_name, []) if n not in base_syscalls
            ]
            if moved_to:
                renumbered_live_nums.update(moved_to)
                violations.append(
                    {
                        "kind": "renumbered_syscall",
                        "name": base_name,
                        "old_number": int(base_num),
                        "new_number": int(moved_to[0]),
                        "message": (
                            f"Syscall `{base_name}` renumbered from {base_num} to {moved_to[0]}"
                        ),
                    }
                )
            else:
                violations.append(
                    {
                        "kind": "removed_syscall",
                        "name": base_name,
                        "number": int(base_num),
                        "message": f"Frozen syscall {base_num} (`{base_name}`) was removed",
                    }
                )
        else:
            live_name = live_syscalls[base_num]
            if live_name != base_name:
                # Could be a swap/renumbering or reassignment of a frozen number
                violations.append(
                    {
                        "kind": "renumbered_syscall",
                        "name": base_name,
                        "old_number": int(base_num),
                        "new_name": live_name,
                        "message": (
                            f"Frozen syscall {base_num} changed handler from "
                            f"`{base_name}` to `{live_name}`"
                        ),
                    }
                )

    for live_num, live_name in sorted(live_syscalls.items(), key=lambda kv: int(kv[0])):
        if live_num not in base_syscalls and live_num not in renumbered_live_nums:
            additions.append(
                {
                    "kind": "added_syscall",
                    "number": int(live_num),
                    "name": live_name,
                    "message": f"Additive syscall {live_num} (`{live_name}`) added",
                }
            )

    # 3. Duplicate PDX opcodes in live code
    for dup in opcode_dups:
        violations.append(
            {
                "kind": "duplicate_pdx_opcode",
                "detail": dup,
                "message": f"Duplicate PDX opcode: {dup}",
            }
        )

    # 4. PDX opcodes comparison (strict additive-only)
    base_opcodes: dict[str, int] = baseline.get("pdx_opcodes", {})
    live_opcodes: dict[str, int] = live.get("pdx_opcodes", {})
    base_opcode_vals = {v: k for k, v in base_opcodes.items()}

    for name, base_val in sorted(base_opcodes.items(), key=lambda kv: (kv[1], kv[0])):
        if name not in live_opcodes:
            violations.append(
                {
                    "kind": "removed_pdx_opcode",
                    "name": name,
                    "value": base_val,
                    "message": f"Frozen PDX opcode `{name}` ({hex(base_val)}) was removed",
                }
            )
        elif live_opcodes[name] != base_val:
            violations.append(
                {
                    "kind": "renumbered_pdx_opcode",
                    "name": name,
                    "old_value": base_val,
                    "new_value": live_opcodes[name],
                    "message": (
                        f"Frozen PDX opcode `{name}` renumbered from "
                        f"{hex(base_val)} to {hex(live_opcodes[name])}"
                    ),
                }
            )

    for name, live_val in sorted(live_opcodes.items(), key=lambda kv: (kv[1], kv[0])):
        if name not in base_opcodes:
            if live_val in base_opcode_vals:
                violations.append(
                    {
                        "kind": "duplicate_pdx_opcode",
                        "name": name,
                        "value": live_val,
                        "message": (
                            f"New PDX opcode `{name}` ({hex(live_val)}) collides with "
                            f"frozen opcode `{base_opcode_vals[live_val]}`"
                        ),
                    }
                )
            else:
                additions.append(
                    {
                        "kind": "added_pdx_opcode",
                        "name": name,
                        "value": live_val,
                        "message": f"Additive PDX opcode `{name}` ({hex(live_val)}) added",
                    }
                )

    # 5. #[repr(C)] structs comparison
    base_structs: dict[str, dict[str, Any]] = baseline.get("repr_c_structs", {})
    live_structs: dict[str, dict[str, Any]] = live.get("repr_c_structs", {})

    for struct_key, base_info in sorted(base_structs.items()):
        if struct_key not in live_structs:
            violations.append(
                {
                    "kind": "removed_repr_c_struct",
                    "struct": struct_key,
                    "message": f"Frozen #[repr(C)] struct `{struct_key}` was removed",
                }
            )
            continue
        live_info = live_structs[struct_key]
        if live_info["signature_hash"] != base_info["signature_hash"]:
            violations.append(
                {
                    "kind": "changed_repr_c_struct",
                    "struct": struct_key,
                    "old_hash": base_info["signature_hash"],
                    "new_hash": live_info["signature_hash"],
                    "old_fields": base_info.get("fields", []),
                    "new_fields": live_info.get("fields", []),
                    "message": (
                        f"Frozen #[repr(C)] struct `{struct_key}` layout changed "
                        f"(hash {base_info['signature_hash'][:12]} -> "
                        f"{live_info['signature_hash'][:12]})"
                    ),
                }
            )

    for struct_key in sorted(live_structs.keys()):
        if struct_key not in base_structs:
            additions.append(
                {
                    "kind": "added_repr_c_struct",
                    "struct": struct_key,
                    "message": f"Additive #[repr(C)] struct `{struct_key}` added",
                }
            )

    return {
        "ok": len(violations) == 0,
        "summary": {
            "syscalls": len(live_syscalls),
            "pdx_opcodes": len(live_opcodes),
            "repr_c_structs": len(live_structs),
            "violations": len(violations),
            "additions": len(additions),
        },
        "violations": violations,
        "additions": additions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SexOS v1.0 Frozen Syscall & sex-pdx ABI Compatibility CI Guard"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Path to baseline snapshot JSON (default: <repo-root>/docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Write/update the baseline snapshot JSON after verifying additive-only compatibility",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if unrecorded additive changes exist (requires running --update)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON report to stdout",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    snapshot_path = (
        args.snapshot.resolve()
        if args.snapshot is not None
        else (repo_root / DEFAULT_SNAPSHOT_REL)
    )

    try:
        live, syscall_dups, opcode_dups = collect_live_snapshot(repo_root)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.update:
        if snapshot_path.is_file():
            baseline = json.loads(snapshot_path.read_text(encoding="utf-8"))
            report = compare_snapshots(baseline, live, syscall_dups, opcode_dups)
            if not report["ok"]:
                if args.json_output:
                    print(json.dumps(report, indent=2))
                else:
                    print("FAIL: Refusing to update snapshot due to ABI breakage:")
                    for v in report["violations"]:
                        print(f"  - [{v['kind']}] {v['message']}")
                return 1
        elif syscall_dups or opcode_dups:
            print("FAIL: Refusing to create snapshot with duplicate syscalls/opcodes:", file=sys.stderr)
            for d in syscall_dups + opcode_dups:
                print(f"  - {d}", file=sys.stderr)
            return 1

        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(
            json.dumps(live, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
        if args.json_output:
            print(json.dumps({"updated": str(snapshot_path), "summary": {
                "syscalls": len(live["syscalls"]),
                "pdx_opcodes": len(live["pdx_opcodes"]),
                "repr_c_structs": len(live["repr_c_structs"]),
            }}, indent=2))
        else:
            print(
                f"UPDATED {snapshot_path}: "
                f"{len(live['syscalls'])} syscalls, "
                f"{len(live['pdx_opcodes'])} pdx opcodes, "
                f"{len(live['repr_c_structs'])} #[repr(C)] structs"
            )
        return 0

    if not snapshot_path.is_file():
        print(
            f"ERROR: Baseline snapshot not found: {snapshot_path} "
            "(run with --update to generate)",
            file=sys.stderr,
        )
        return 2

    baseline = json.loads(snapshot_path.read_text(encoding="utf-8"))
    report = compare_snapshots(baseline, live, syscall_dups, opcode_dups)

    if args.strict and report["additions"]:
        report["ok"] = False

    if args.json_output:
        print(json.dumps(report, indent=2))
    else:
        s = report["summary"]
        if report["ok"]:
            status = "PASS (additive changes detected)" if report["additions"] else "PASS"
            print(
                f"{status}: ABI v1.0 freeze guard OK "
                f"({s['syscalls']} syscalls, {s['pdx_opcodes']} pdx opcodes, "
                f"{s['repr_c_structs']} #[repr(C)] structs)"
            )
            for add in report["additions"]:
                print(f"  + [{add['kind']}] {add['message']} (run --update to record)")
        else:
            print("FAIL: ABI v1.0 freeze guard detected incompatible changes:")
            for v in report["violations"]:
                print(f"  - [{v['kind']}] {v['message']}")
            if args.strict and report["additions"]:
                for add in report["additions"]:
                    print(f"  - [unrecorded_{add['kind']}] {add['message']} (--strict)")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
