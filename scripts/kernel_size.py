#!/usr/bin/env python3
"""Prints the two kernel size numbers: kernel/src, and all kernel-mode code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import test_kernel_design_guardrails as g  # noqa: E402

tree = g.formatted_kernel_code_lines()
crates = g.privileged_crate_files()
print(f"kernel/src            {tree:>7}  budget {g.KERNEL_CODE_BUDGET}")
total = tree
for name, files in sorted(crates.items()):
    if files:
        lines = g.formatted_kernel_code_lines(files)
        total += lines
        print(f"  {name:<20}{lines:>7}")
print(f"kernel-mode code      {total:>7}  ceiling {g.PRIVILEGED_CODE_BUDGET}")
print(f"sex-pdx modules named {len(g.sex_pdx_modules_named()):>7}")
