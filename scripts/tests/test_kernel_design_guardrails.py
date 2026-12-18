# SPDX-License-Identifier: GPL-3.0-only
"""Mechanical checks for docs/DESIGN_GUARDRAILS.md.

The kernel keeps mechanism only, never grows a Linux-shaped API, never links a
compatibility layer, and every Linux-code bridge has a row in docs/BRIDGE_LEDGER.md.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "kernel"

# Code lines of Rust under kernel/src, counted after rustfmt lays the code out its
# standard way. Comments and blank lines are free, and so is readable layout: joining
# statements on one line or deleting comments does not lower the count. Raising it is
# allowed: say why in a new file under spec/kernel_budget/ in the same PR.
# The goal is 17,000 (half of the 2026-12-04 kernel); each shrink stage lowers it.
# The budget is the base file plus one `change` file per PR, so parallel PRs that
# move it never edit the same line (spec/kernel_budget/README.md).
BUDGET_DIR = ROOT / "spec" / "kernel_budget"


def budget_entries(folder=None):
    entries = []
    for path in sorted((folder or BUDGET_DIR).glob("*.toml")):
        data = tomllib.loads(path.read_text())
        entries.append((path.name, data))
    return entries


def kernel_code_budget(folder=None):
    total = 0
    for name, data in budget_entries(folder):
        total += data.get("budget", 0) + data.get("change", 0)
    return total


# The second number: all code that runs in kernel mode. kernel/src alone can be made
# smaller by moving a file into a crate the kernel links, which leaves the privileged
# code the same size. So the crates the kernel links are counted too
# (spec/privileged/crates.toml says how much of each), and the sum has its own ceiling
# in spec/privileged_budget/ (same base + change files as the kernel budget).
# sex-pdx is the shared interface crate: its modules are not counted by line, but every
# module the kernel names must be listed in spec/privileged/sex_pdx_modules.txt, so
# logic cannot move there unseen.
PRIVILEGED = ROOT / "spec" / "privileged"
PRIVILEGED_BUDGET_DIR = ROOT / "spec" / "privileged_budget"
PRIVILEGED_CODE_BUDGET = kernel_code_budget(PRIVILEGED_BUDGET_DIR)


def kernel_path_crates():
    """{crate name: folder} for every path dependency in kernel/Cargo.toml."""
    manifest = tomllib.loads((KERNEL / "Cargo.toml").read_text())
    tables = [manifest.get("dependencies", {})]
    tables += [t.get("dependencies", {}) for t in manifest.get("target", {}).values()]
    return {name: (KERNEL / spec["path"]).resolve() for table in tables for name, spec in table.items()
            if isinstance(spec, dict) and "path" in spec}


def privileged_crate_files():
    """{crate name: [files counted]} from spec/privileged/crates.toml."""
    listed = tomllib.loads((PRIVILEGED / "crates.toml").read_text())
    out = {}
    for name, folder in kernel_path_crates().items():
        count = listed.get(name, {}).get("count")
        src = folder / "src"
        if count == "all":
            out[name] = sorted(src.rglob("*.rs"))
        elif count == "interface":
            out[name] = []
        elif isinstance(count, list):
            files = []
            for module in count:
                one = src / (module + ".rs")
                files += [one] if one.is_file() else sorted((src / module).rglob("*.rs"))
            out[name] = files
    return out


def sex_pdx_modules_named():
    """Modules of sex-pdx that kernel-mode code names (`sex_pdx::name`)."""
    folders = [KERNEL / "src"] + [f / "src" for n, f in kernel_path_crates().items() if n != "sex-pdx"]
    pdx = kernel_path_crates()["sex-pdx"] / "src"
    names = set()
    for folder in folders:
        for path in folder.rglob("*.rs"):
            names.update(re.findall(r"\bsex_pdx::(\w+)", path.read_text(errors="replace")))
    return sorted(n for n in names if (pdx / (n + ".rs")).is_file() or (pdx / n).is_dir())


KERNEL_CODE_BUDGET = kernel_code_budget()

# Compatibility layers and userspace stacks: libraries a program links, never the kernel.
COMPAT_CRATES = {
    "sex-libc", "sex-std", "sex-app", "sex-net", "sex-tls", "sex-fetch",
    "relibc", "sexc", "tuxedo", "libsys",
}

# Kernel source files whose name says "Unix process model / Linux driver layer".
LINUX_SHAPED = re.compile(
    r"^(fork|pipe|exec|execve|signal|signals|socket|sockets|ioctl|errno|posix|"
    r"linux|dde|tuxedo|translator|vfs|tty)\.rs$"
)


def kernel_sources():
    return sorted(p for p in (KERNEL / "src").rglob("*") if p.is_file())


def code_lines(text):
    """Lines that hold code: not blank, not only a comment."""
    count, in_block = 0, False
    for line in text.splitlines():
        s = line.strip()
        if in_block:
            in_block = "*/" not in s
        elif s.startswith("/*"):
            in_block = "*/" not in s
        elif s and not s.startswith("//"):
            count += 1
    return count


def formatted_kernel_code_lines(sources=None):
    """kernel/src (or `sources`) copied aside, laid out by rustfmt, then counted."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "src"
        if sources is None:
            shutil.copytree(KERNEL / "src", copy)
        else:
            for index, source in enumerate(sources):
                (copy / str(index)).mkdir(parents=True)
                shutil.copyfile(source, copy / str(index) / source.name)
        files = sorted(str(p) for p in copy.rglob("*.rs"))
        if not files:
            return 0
        try:
            done = subprocess.run(
                ["rustfmt", "--edition", "2021", "--config", "skip_children=true,max_width=100", *files],
                cwd=ROOT, capture_output=True, text=True)
        except FileNotFoundError:
            done = None
        if done is None or done.returncode != 0:
            raise AssertionError(
                "the kernel code budget needs rustfmt: run `rustup component add rustfmt` "
                "in the repository folder\n" + (done.stderr[-2000:] if done else ""))
        return sum(code_lines(Path(f).read_text(errors="replace")) for f in files)


class KernelGuardrails(unittest.TestCase):
    def test_kernel_does_not_depend_on_compat_layers(self):
        manifest = tomllib.loads((KERNEL / "Cargo.toml").read_text())
        names = set()
        def collect(table):
            for key in ("dependencies", "build-dependencies", "dev-dependencies"):
                names.update(table.get(key, {}).keys())
        collect(manifest)
        for target in manifest.get("target", {}).values():
            collect(target)
        self.assertEqual(sorted(names & COMPAT_CRATES), [],
                         "the kernel must not link a compatibility layer (DESIGN_GUARDRAILS 2)")

    def test_no_linux_shaped_kernel_modules(self):
        bad = [str(p.relative_to(ROOT)) for p in kernel_sources() if LINUX_SHAPED.match(p.name)]
        self.assertEqual(bad, [], "fork/pipe/socket/... belong in a library or server (DESIGN_GUARDRAILS 2)")

    def test_no_stray_files_in_kernel_source(self):
        bad = [str(p.relative_to(ROOT)) for p in kernel_sources()
               if ".bak" in p.name or p.suffix == ".patch" or ":" in p.name]
        self.assertEqual(bad, [], "backups and editor leftovers do not live in kernel/src")

    def test_kernel_code_budget(self):
        lines = formatted_kernel_code_lines()
        self.assertLessEqual(lines, KERNEL_CODE_BUDGET,
                             f"kernel/src has {lines} formatted code lines; over budget. Move the feature "
                             "to a server, or raise the budget: add spec/kernel_budget/<date>-<topic>.toml "
                             f"with change = {lines - KERNEL_CODE_BUDGET} (or more) and a reason. "
                             "Comments do not count, so keep them.")

    def test_privileged_code_budget(self):
        crates = privileged_crate_files()
        self.assertEqual(sorted(crates), sorted(kernel_path_crates()),
                         "every crate the kernel links needs a row in spec/privileged/crates.toml "
                         '(count = "all", a list of modules, or "interface")')
        linked = formatted_kernel_code_lines([f for files in crates.values() for f in files])
        lines = formatted_kernel_code_lines() + linked
        self.assertLessEqual(lines, PRIVILEGED_CODE_BUDGET,
                             f"kernel-mode code (kernel/src plus linked crates) has {lines} formatted code "
                             "lines; over its ceiling. Code moved from kernel/src into a linked crate still "
                             "runs in the kernel. Move the feature to a server, or add "
                             "spec/privileged_budget/<date>-<topic>.toml with "
                             f"change = {lines - PRIVILEGED_CODE_BUDGET} (or more) and a reason.")

    def test_kernel_names_only_listed_interface_modules(self):
        listed = set((PRIVILEGED / "sex_pdx_modules.txt").read_text().split())
        new = [name for name in sex_pdx_modules_named() if name not in listed]
        self.assertEqual(new, [], "kernel-mode code names sex-pdx modules that are not listed in "
                                  "spec/privileged/sex_pdx_modules.txt: add one line each after checking the "
                                  "module holds interface definitions, or count it as kernel-mode code")

    def test_rustfmt_skip_only_on_assembly(self):
        # The code budget counts lines after rustfmt, so an item rustfmt skips is
        # counted as written. That is allowed for hand-laid assembly only (and the one
        # table of BOOT names in init.rs).
        for path in sorted((ROOT / "kernel/src").rglob("*.rs")):
            lines = path.read_text().splitlines()
            for number, line in enumerate(lines):
                if "#[rustfmt::skip]" not in line:
                    continue
                following = "\n".join(lines[number + 1:number + 8])
                named = path.name == "init.rs" and "const BOOT: [&str; 16]" in following
                self.assertTrue(
                    named or "naked_asm!(" in following or "asm!(" in following,
                    f"{path.relative_to(ROOT)}:{number + 1}: rustfmt::skip on something that is not assembly",
                )

    def test_kernel_budget_files(self):
        for folder in (BUDGET_DIR, PRIVILEGED_BUDGET_DIR):
            self.check_budget_files(budget_entries(folder), folder.name)

    def check_budget_files(self, entries, folder):
        bases = [name for name, data in entries if "budget" in data]
        self.assertEqual(len(bases), 1, f"exactly one base file with `budget =` in spec/{folder}, got {bases}")
        for name, data in entries:
            self.assertRegex(name, r"^\d{4}-\d{2}-\d{2}-[a-z0-9-]+\.toml$", name)
            self.assertEqual(set(data) - {"budget", "change", "reason"}, set(), name)
            self.assertIsInstance(data.get("budget", data.get("change")), int, name)
            self.assertTrue(str(data.get("reason", "")).strip(), f"{name} needs a reason")
            if "change" in data:
                self.assertNotIn("budget", data, name)
        self.assertGreater(KERNEL_CODE_BUDGET, 0)

    def test_code_lines_skip_comments(self):
        self.assertEqual(code_lines("// a\n\nlet x = 1; // b\n/* c\n d */\n/// e\nfn f() {}\n"), 2)


    def test_kernel_never_runs_firmware_aml(self):
        # AML is untrusted firmware code: it runs in the ring-3 sexacpi server, under PKU.
        # The kernel parses static tables only (DESIGN_GUARDRAILS 1, audit item A).
        bad = [str(p.relative_to(ROOT)) for p in kernel_sources() if p.suffix == ".rs"
               and re.search(r"\bInterpreter\s*::\s*new\b|aml::Interpreter|\.evaluate(_if_present)?\s*\(",
                             p.read_text(errors="replace"))]
        self.assertEqual(bad, [], "firmware AML belongs in servers/sexacpi, not the kernel")

    def test_no_retired_libc_trampoline_exists(self):
        # sexc/ and servers/sexc/ were retired (archived at archive/orphans-2026-12-07).
        # Keep "sexc" in COMPAT_CRATES above and ensure no libc trampoline stub returns.
        found = [rel for rel in ("sexc", "servers/sexc") if (ROOT / rel).exists()]
        self.assertEqual(found, [], "retired libc trampoline stubs must not exist in the tree")


class BridgeLedger(unittest.TestCase):
    def test_every_bridge_has_a_ledger_row(self):
        ledger = (ROOT / "docs" / "BRIDGE_LEDGER.md").read_text()
        bridges_table = ledger.split("## 1.", 1)[1].split("## 2.", 1)[0]
        missing = []
        for manifest_path in sorted(ROOT.glob("*/*/Cargo.toml")):
            top = manifest_path.parts[len(ROOT.parts)]
            if top not in ("crates", "servers", "apps"):
                continue
            component = manifest_path.parent
            rel = str(component.relative_to(ROOT))
            if rel == "servers/tuxedo":
                continue  # the adapter itself, not a bridge
            try:
                manifest = tomllib.loads(manifest_path.read_text())
            except tomllib.TOMLDecodeError:
                continue
            licence = manifest.get("package", {}).get("license", "")
            deps = set(manifest.get("dependencies", {}).keys())
            gpl2_only = "GPL-2.0-only" in licence or any(
                "SPDX-License-Identifier: GPL-2.0-only" in p.read_text(errors="replace")[:400]
                for p in component.rglob("*") if p.suffix in (".rs", ".c", ".h") and p.is_file())
            if gpl2_only or "tuxedo" in deps:
                if rel not in bridges_table:
                    missing.append(rel)
        self.assertEqual(missing, [],
                         "Linux-code bridges need a row with their REA replacement in docs/BRIDGE_LEDGER.md")


class NoBackupFiles(unittest.TestCase):
    """Editor/script backups (`main.rs.bak.foo_v1`) belong in git history, not the tree."""

    SOURCE_DIRS = ("kernel/", "servers/", "apps/", "crates/", "scripts/")

    def test_no_bak_files_in_source_dirs(self):
        try:
            tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        except (OSError, subprocess.CalledProcessError):
            tracked = [str(p.relative_to(ROOT)) for d in self.SOURCE_DIRS for p in (ROOT / d).rglob("*.bak*")]
        bak = [p for p in tracked if p.startswith(self.SOURCE_DIRS) and re.search(r"\.bak(\.|$|_)|\.bak\d", Path(p).name)]
        self.assertEqual(bak, [], "delete backup files; git keeps the history")


if __name__ == "__main__":
    unittest.main()
