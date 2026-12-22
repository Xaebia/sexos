#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
"""just-enough: a host-side closure calculator for SexOS boot sets.

This is a *host-side model*.  It never boots or builds anything, and it does
not replace a live probe.  What it does is read the same source the kernel and
the image build use -- the app catalog, the BOOT route tables, the kernel BOOT
plan, limine.cfg, sexos_build_spec.toml -- and answer three questions for a
named workload:

  * what PDs / programs / capability edges does the workload actually need?
  * what does the boot path itself force us to keep even if the workload does
    not use it?
  * how big is that set against the full boot set, and what is left out?

The workload declaration (``nvk_rayquery`` below) is hand-written because the
tree has no machine-readable "workload manifest".  Every line of it carries an
``Evidence`` anchor: an exact substring that must still be in the cited file.
:func:`check_evidence` / the test suite fail when the source drifts away from
a claim, so the model cannot silently rot.

Run ``closure.py facts`` for the parsed numbers and
``closure.py closure --workload nvk_rayquery`` for the comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2]

APP_CATALOG = "crates/sex-pdx/src/app_catalog.rs"
BOOT_ROUTES = "crates/sex-pdx/src/boot_routes.rs"
KERNEL_INIT = "kernel/src/init.rs"
APP_LIFECYCLE = "crates/sex-pdx/src/app_lifecycle.rs"
LIMINE = "limine.cfg"
BUILD_SPEC = "sexos_build_spec.toml"
MEASUREMENTS = "tools/moonshot-just-enough/measurements-2026-12-20.json"

# ---------------------------------------------------------------------------
# Small source parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Incarnation:
    """One row of ``crates/sex-pdx/src/app_catalog.rs``."""

    app: str
    ordinal: int
    target: int
    surface: int
    shell_surface: int | None
    lifecycle_slot: int
    close_slot: int
    activation_slot: int | None
    route_slot: int
    children: tuple[int, ...]

    @property
    def name(self) -> str:
        return f"{self.app.lower()}#{self.ordinal}"


@dataclass(frozen=True)
class Pd:
    """One protection domain in the order ``kernel/src/init.rs`` creates it."""

    name: str
    target: int
    kind: str  # base | successor | optional
    order: int
    app: str | None = None
    ordinal: int | None = None
    image: str | None = None  # basename under iso_root (as installed)


@dataclass(frozen=True)
class Route:
    """One row of a ``boot_routes.rs`` table."""

    table: str
    index: int
    holder: str  # Svc name (the "to" of the table row)
    slot: str  # raw Rust expression, e.g. SLOT_SHELL or SHELL_ROUTE_SLOT
    name: str  # the log name (may be "")
    target: str  # Svc name, or "InputRing"
    flags: str  # raw flag expression, e.g. "OPT | ALT"
    needs: tuple[str, ...]

    @property
    def quiet(self) -> bool:
        return "QUIET" in self.flags

    @property
    def alt(self) -> bool:
        return "ALT" in self.flags

    @property
    def optional(self) -> bool:
        return "OPT" in self.flags


def _strip_line_comments(text: str) -> str:
    """Drop // line comments (none of the tables use // inside a string)."""
    return "\n".join(line.split("//")[0] for line in text.splitlines())


def _split_top(a: str, sep: str = ",") -> list[str]:
    """Split on ``sep`` at bracket depth zero."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(a):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            out.append(a[start:i].strip())
            start = i + 1
    tail = a[start:].strip()
    if tail:
        out.append(tail)
    return out


def _paren_tail(body: str, start: int) -> int:
    """Index of the ``)`` matching the ``(`` at *start*."""
    depth = 0
    for i in range(start, len(body)):
        if body[i] == "(":
            depth += 1
        elif body[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced parentheses")


def parse_app_catalog(text: str) -> list[Incarnation]:
    m = re.search(r"pub const INCARNATIONS: \[Incarnation; (\d+)\] = \[(.*?)\n\];", text, re.S)
    if not m:
        raise ValueError("INCARNATIONS table not found in app_catalog.rs")
    declared, body = int(m.group(1)), m.group(2)
    rows: list[Incarnation] = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("quil("):
            mm = re.match(
                r"quil\((\d+), (\d+), (\d+), (None|Some\((\d+)\)), (\d+), (\d+), (None|Some\((\d+)\)), (\d+)\),?$",
                line,
            )
            if not mm:
                raise ValueError(f"unparsed quil() row: {line}")
            rows.append(
                Incarnation(
                    app="Quil",
                    ordinal=int(mm.group(1)),
                    target=int(mm.group(2)),
                    surface=int(mm.group(3)),
                    shell_surface=int(mm.group(5)) if mm.group(5) else None,
                    lifecycle_slot=int(mm.group(6)),
                    close_slot=int(mm.group(7)),
                    activation_slot=int(mm.group(9)) if mm.group(9) else None,
                    route_slot=int(mm.group(10)),
                    children=(),
                )
            )
        elif line.startswith("Incarnation"):
            mm = re.search(
                r"app: App::(\w+), ordinal: (\d+), target: (\d+), surface: (\d+), "
                r"shell_surface: (None|Some\((\d+)\)), lifecycle_slot: (\d+), close_slot: (\d+), "
                r"activation_slot: (None|Some\((\d+)\)), route_slot: (\d+), children: &\[([0-9,\s]*)\]",
                line,
            )
            if not mm:
                raise ValueError(f"unparsed Incarnation row: {line}")
            rows.append(
                Incarnation(
                    app=mm.group(1),
                    ordinal=int(mm.group(2)),
                    target=int(mm.group(3)),
                    surface=int(mm.group(4)),
                    shell_surface=int(mm.group(6)) if mm.group(6) else None,
                    lifecycle_slot=int(mm.group(7)),
                    close_slot=int(mm.group(8)),
                    activation_slot=int(mm.group(10)) if mm.group(10) else None,
                    route_slot=int(mm.group(11)),
                    children=tuple(int(x) for x in mm.group(12).split(",") if x.strip()),
                )
            )
        else:
            raise ValueError(f"unexpected row in INCARNATIONS: {line}")
    if len(rows) != declared:
        raise ValueError(f"INCARNATIONS: declared {declared}, parsed {len(rows)}")
    return rows


def _spawn_opt_calls(init_rs: str) -> list[tuple[str, str]]:
    """(module suffix-or-expr, log name) for every spawn_opt(...) call, in order."""
    out = []
    for m in re.finditer(r"spawn_opt\(", init_rs):
        start = m.end() - 1
        end = _paren_tail(init_rs, start)
        args = _split_top(init_rs[start + 1 : end])
        # spawn_opt(suffix, id, key, name, organ)
        out.append((args[0].strip(), args[3].strip().strip('"')))
    return out


def parse_init_plan(init_rs: str):
    m = re.search(r"let module_paths = \[([^\]]*)\];", init_rs)
    if not m:
        raise ValueError("module_paths not found in kernel/src/init.rs")
    base = re.findall(r'"([^"]+)"', m.group(1))

    m = re.search(r"const BOOT: \[&str; 16\] = \[(.*?)\];", init_rs, re.S)
    boot_names = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    m = re.search(r"const DRIVERS: \[&str; 6\] = \[(.*?)\];", init_rs, re.S)
    drivers = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    if len(drivers) != 6:
        raise ValueError("DRIVERS array not parsed")

    # sexacpi is created by its own `if let Some(module) ... create_boot_domain(..., ACPI_SERVICE_PD, ...)`
    # block *before* the spawn_opt() calls; the other five options go through spawn_opt.
    calls = _spawn_opt_calls(init_rs)
    # (When sexacpi also goes through spawn_opt, it is listed from there.)
    optional: list[tuple[str, int]] = [] if any(n == "sexacpi" for _, n in calls) else [("sexacpi", 50 + drivers.index("sexacpi"))]
    for _suffix, name in calls:
        if name not in drivers:
            raise ValueError(f"spawn_opt name {name!r} not in DRIVERS")
        optional.append((name, 50 + drivers.index(name)))

    return base, optional, boot_names, drivers


def parse_close_slots(lifecycle_rs: str) -> list[int]:
    m = re.search(r"pub const CLOSE_SLOTS: \[usize;3\] = \[([0-9,\s]+)\];", lifecycle_rs)
    if not m:
        raise ValueError("CLOSE_SLOTS not found in app_lifecycle.rs")
    return [int(x) for x in m.group(1).split(",") if x.strip()]


def parse_boot_routes(routes_rs: str, close_slots: list[int]) -> tuple[list[Route], dict[str, int]]:
    """Parse the Svc enum and every ``pub static NAME: [Route; N]`` table."""
    clean = _strip_line_comments(routes_rs)
    svc_m = re.search(r"pub enum Svc \{(.*?)\}", clean, re.S)
    if not svc_m:
        raise ValueError("Svc enum not found")
    svc: dict[str, int] = {}
    for mm in re.finditer(r"(\w+)\s*=\s*(\d+)", svc_m.group(1)):
        svc[mm.group(1)] = int(mm.group(2))

    routes: list[Route] = []
    for m in re.finditer(r"pub static (\w+): \[Route; (\d+)\] = \[(.*?)\];", clean, re.S):
        table, declared, body = m.group(1), int(m.group(2)), m.group(3)
        count = 0
        i = 0
        while True:
            hit = re.search(r"\b(route|close)\(", body[i:])
            if not hit:
                break
            kind = hit.group(1)
            start = i + hit.end() - 1
            end = _paren_tail(body, start)
            args = _split_top(body[start + 1 : end])
            nxt = re.search(r"\b(route|close)\(", body[end + 1 :])
            tail = body[end + 1 : end + 1 + nxt.start()] if nxt else body[end + 1 :]

            if kind == "route":
                to, slot, name, target, flags = (a.strip() for a in args[:5])
                nm = re.search(r"\.needs\(&\[([^\]]*)\]\)", tail)
                needs = tuple(x.strip() for x in nm.group(1).split(",") if x.strip()) if nm else ()
                ring = ".ring()" in tail
                routes.append(
                    Route(
                        table=table,
                        index=count,
                        holder=to,
                        slot=slot,
                        name=name.strip('"'),
                        target="InputRing" if ring else target,
                        flags=flags,
                        needs=needs,
                    )
                )
            else:  # close(index, App)
                idx = int(args[0])
                routes.append(
                    Route(
                        table=table,
                        index=count,
                        holder="Shell",
                        slot=str(close_slots[idx]),
                        name="",
                        target=args[1],
                        flags="QUIET | FRESH",
                        needs=(),
                    )
                )
            count += 1
            i = end + 1
        if count != declared:
            raise ValueError(f"route table {table}: declared {declared}, parsed {count}")
    return routes, svc


def parse_limine_cfg(text: str) -> dict[str, dict]:
    """{entry title: {"modules": [boot:///... paths], "cmdline": str|None}}."""
    entries: dict[str, dict] = {}
    cur = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(":") and not stripped.startswith("::"):
            cur = stripped[1:].strip()
            entries[cur] = {"modules": [], "cmdline": None}
            continue
        if cur is None:
            continue
        if stripped.startswith("MODULE_PATH="):
            entries[cur]["modules"].append(stripped[len("MODULE_PATH="):].strip())
        elif stripped.startswith("CMDLINE="):
            entries[cur]["cmdline"] = stripped[len("CMDLINE="):].strip()
    return entries


def parse_build_spec(text: str):
    spec = tomllib.loads(text)
    stages = spec.get("stage", [])
    by_basename: dict[str, list[str]] = {}
    dests: list[str] = []
    for st in stages:
        for key in ("dest_artifact",):
            if key in st:
                dests.append(st[key])
                by_basename.setdefault(st[key].split("/")[-1], []).append(st[key])
        if st.get("action") == "copy_file" and st.get("dst", "").startswith("iso_root/programs/"):
            by_basename.setdefault(st["dst"].split("/")[-1], []).append(st["dst"])
    program_dests = [d for d in dests if d.startswith("iso_root/programs/")]
    return {"stages": len(stages), "dests": dests, "by_basename": by_basename, "program_dests": program_dests}


# ---------------------------------------------------------------------------
# The parsed model
# ---------------------------------------------------------------------------


class Model:
    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.incarnations = parse_app_catalog((self.root / APP_CATALOG).read_text())
        init_rs = (self.root / KERNEL_INIT).read_text()
        self._init_rs = init_rs
        self.base_modules, self.optional, self.boot_names, self.drivers = parse_init_plan(init_rs)
        close_slots = parse_close_slots((self.root / APP_LIFECYCLE).read_text())
        self.routes, self.svc = parse_boot_routes((self.root / BOOT_ROUTES).read_text(), close_slots)
        self.limine = parse_limine_cfg((self.root / LIMINE).read_text())
        self.build = parse_build_spec((self.root / BUILD_SPEC).read_text())
        self.measurements = None
        mp = self.root / MEASUREMENTS
        if mp.is_file():
            self.measurements = json.loads(mp.read_text())

        # app -> module image name, from the successor loop's match in init.rs
        self.successor_module = {"Quil": "quil", "Spindle": "spindle", "Browser": "kaleidoscope", "Program": "hello"}

        self.pds: list[Pd] = []
        order = 0
        for i, name in enumerate(self.base_modules):
            self.pds.append(Pd(name=name, target=i + 1, kind="base", order=order, image=name))
            order += 1
        for inc in self.incarnations:
            if inc.ordinal != 0 or inc.app == "Program":
                self.pds.append(
                    Pd(
                        name=inc.name,
                        target=inc.target,
                        kind="successor",
                        order=order,
                        app=inc.app,
                        ordinal=inc.ordinal,
                        image=self.successor_module[inc.app],
                    )
                )
                order += 1
        for name, target in self.optional:
            self.pds.append(Pd(name=name, target=target, kind="optional", order=order, image=name))
            order += 1

    # -- derived helpers ---------------------------------------------------

    @property
    def by_name(self) -> dict[str, Pd]:
        return {p.name: p for p in self.pds}

    @property
    def by_target(self) -> dict[int, Pd]:
        return {p.target: p for p in self.pds}

    def count(self, kind: str) -> int:
        return sum(1 for p in self.pds if p.kind == kind)

    def images(self, pds: set[str]) -> list[str]:
        """Unique installed images the given PDs map (dedupe successor shares)."""
        return sorted({self.by_name[n].image for n in pds if self.by_name[n].image})

    def route_ends(self, route: Route, present: set[str]) -> bool:
        if route.holder not in present:
            return False
        if not all(n in present for n in route.needs):
            return False
        return route.target == "InputRing" or route.target in present

    def route_grant_lines(self, present: set[str]) -> int:
        """How many ``[bootgraph.cap.grant`` lines the route tables emit.

        Mirrors ``Route::ends`` + ``Route::granted`` in boot_routes.rs: a
        non-QUIET made route logs one line; ALT logs a second one.
        """
        n = 0
        for r in self.routes:
            if not self.route_ends(r, present):
                continue
            if not r.quiet:
                n += 1
            if r.alt:
                n += 1
        return n

    # -- the full "SexOS with NVIDIA GPU" boot set -------------------------

    def full_boot_set(self, entry: str = "SexOS with NVIDIA GPU") -> set[str]:
        """Every PD created by kernel init with all optional modules present."""
        assert entry in self.limine, entry
        return {p.name for p in self.pds}

    def image_path(self, image: str) -> str:
        """iso_root-relative path for an installed image basename."""
        for dest in self.build["by_basename"].get(image, []):
            return dest
        return f"iso_root/???/{image}"

    def boot_set_from_modules(self, modules) -> set[str]:
        """PDs whose installed image is named by a Limine entry's MODULE_PATH list.

        One image can back many PDs (quil -> 16 Quil rows, hello -> 33 Program rows),
        so this is the count of *PDs the configured entry actually spawns* -- 79 for
        the unmodified NVIDIA entry, 75 after the four optional modelines are gone.
        """
        paths = set(modules)
        return {
            p.name for p in self.pds
            if "boot:///" + self.image_path(p.image).removeprefix("iso_root/") in paths
        }

    def configured_boot_set(self, entry: str = "SexOS with NVIDIA GPU") -> set[str]:
        return self.boot_set_from_modules(self.limine[entry]["modules"])


# ---------------------------------------------------------------------------
# Workload declaration (hand-curated, anchored to source)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    rel: str
    needle: str

    def ok(self, root: Path) -> bool:
        p = root / self.rel
        return p.is_file() and self.needle in p.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class Seed:
    pd: str
    because: str
    evidence: Evidence


@dataclass(frozen=True)
class Need:
    holder: str
    slot: str
    target: str
    because: str
    evidence: Evidence


@dataclass(frozen=True)
class Workload:
    name: str
    binary: str
    launch: str
    seeds: tuple[Seed, ...]
    needs: tuple[Need, ...]
    evidence: tuple[Evidence, ...] = ()
    notes: tuple[str, ...] = ()


def nvk_rayquery_workload() -> Workload:
    """The nvk_rayquery workload: Mesa's NVK ray-query driver check on x17."""
    return Workload(
        name="nvk_rayquery",
        binary="/bin/nvk_sexos_rayquery_check",
        launch="spindle: run /bin/nvk_sexos_rayquery_check  (-> Files PREPARE -> Shell OP_LAUNCH -> a Program row)",
        seeds=(
            Seed("program#0", "one BOOT-reserved Program row runs the check (any of the 33 rows; program#0 is used as the placeholder name)", Evidence("crates/sex-pdx/src/app_catalog.rs", "Incarnation { app: App::Program, ordinal: 0, target: 41")),
            Seed("spindle", "types the run command; holds SLOT_SHELL/SLOT_STORAGE and asks Files PREPARE", Evidence("apps/spindle/src/main.rs", 'b"run" if !args.is_empty() => {')),
            Seed("sexfiles", "PREPARE + program image load, and the GPU service's NVGSP.PAK read", Evidence("servers/sexfiles/src/main.rs", "program_store")),
            Seed("silk-shell", "OP_LAUNCH and the program row's lifecycle; its SHELL_ROUTE_SLOT reaches Files", Evidence("crates/sex-pdx/src/launch.rs", "pub const OP_LAUNCH: u64 = 0x56;")),
            Seed("sexdisplay", "Shell's BOOT sibling (uiir assert); the Program row's SLOT_DISPLAY target", Evidence(KERNEL_INIT, "BOOT_UIIR_DOMAINS")),
            Seed("sexinput", "keyboard input for the interactive `run` command (and the Shell-input ready handshake)", Evidence("crates/sex-pdx/src/shell_ready.rs", "Boot-only shell readiness, authenticated by the kernel-supplied caller ID.")),
            Seed("sexnet", "Tether remote typing (the x17 driver used in v524 logs); kernel BOOT asserts it nonzero", Evidence(KERNEL_INIT, 'assert!(sexnet_id!=0,"BOOT_SPINDLE_NETWORK_SERVICE");')),
            Seed("sexusb", "USB HID path for the x17 keyboard/mouse (dynamic, not statically provable)", Evidence("kernel/src/devmgr.rs", "sexusb_pd_id")),
            Seed("sexstore", "Shell settings/key-value calls at startup (dynamic, not statically provable)", Evidence("kernel/src/init.rs", "sexstore_id")),
            Seed("sexdrive", "devmgr::init is only called when drive+display are nonzero; that is where the GPU PCI lease is made", Evidence(KERNEL_INIT, "if sexdrive_id != 0 && sexdisp_id != 0 {")),
            Seed("sexgpu-nv", "the NVK GPU service; the check's SWEEP_SLOT route points at it", Evidence("kernel/src/init.rs", "let sexgpu_id = spawn_opt(sex_pdx::nvidia_gpu::SERVICE_MODULE")),
            Seed("sexacpi", "power broker: WAKE_OP reaches the GPU service from caller 50 (v524 log). Without it the service stays dormant on x17", Evidence("servers/sexacpi/src/main.rs", "pdx_call_recv(nv::ACPI_SLOT, op, a0, a1, 0)")),
        ),
        needs=(
            Need("program#0", "nvidia_gpu::SWEEP_SLOT (265)", "sexgpu-nv", "NVK's platform call does pdx_call_recv(SWEEP_SLOT, ...)", Evidence("kernel/src/init.rs", "grant_fresh(pd,sex_pdx::nvidia_gpu::SWEEP_SLOT,crate::capability::CapabilityData::Domain(sexgpu_id)")),
            Need("program#0", "SLOT_SHELL (6)", "silk-shell", "program rows get the 3 common successor routes: DISPLAY, STORAGE, SHELL", Evidence("kernel/src/init.rs", "(sex_pdx::SLOT_SHELL,silkshell_id)")),
            Need("program#0", "SLOT_STORAGE (1)", "sexfiles", "same successor route loop", Evidence("kernel/src/init.rs", "(sex_pdx::SLOT_STORAGE,sexfiles_id)")),
            Need("program#0", "SLOT_DISPLAY (5)", "sexdisplay", "same successor route loop", Evidence("kernel/src/init.rs", "(sex_pdx::SLOT_DISPLAY,sexdisp_id)")),
            Need("program#0", "SLOT_NET (18)", "sexnet", "every Program row gets Net; not needed by this compute-only check", Evidence("kernel/src/init.rs", "BOOT_PROGRAM_NETWORK_COLLISION")),
            Need("program#0", "vm::SLOT (261)", "program#0", "every Program row gets its own VM grant; not needed by this check", Evidence("kernel/src/init.rs", "BOOT_PROGRAM_VM_COLLISION")),
            Need("program#0", "SLOT_BELL (12)", "sexbell", "every Program row gets Bell; not needed by this check", Evidence("kernel/src/init.rs", "BOOT_PROGRAM_BELL_COLLISION")),
            Need("program#0", "app_lifecycle::SELF_CATALOG_SLOT (48)", "program#0", "every catalog target gets its self-lifecycle record; sex-app uses it at startup", Evidence("kernel/src/init.rs", "BOOT_SELF_CATALOG_COLLISION")),
            Need("sexgpu-nv", "SLOT_STORAGE (1)", "sexfiles", "the GPU service reads its firmware pack (purpose=firmware) through Files", Evidence("crates/sex-pdx/src/boot_routes.rs", "route(Gpu, SLOT_STORAGE, \"SLOT_STORAGE\", Files, OPT)")),
            Need("sexacpi", "ACPI_SLOT (63)", "sexgpu-nv", "the power broker holds the WAKE route to the GPU service (holder is sexacpi)", Evidence("kernel/src/init.rs", "(sexgpu_id, sex_pdx::nvidia_gpu::ACPI_SLOT, \"gpu.wake\"")),
            Need("sexfiles", "SLOT_BLOCK (15)", "sexdrive", "Files' block/DMA reads of /programs and the firmware pack", Evidence("crates/sex-pdx/src/boot_routes.rs", "route(Files, SLOT_BLOCK, \"SLOT_BLOCK\", Drive, OPT)")),
            Need("silk-shell", "program_store::SHELL_ROUTE_SLOT (256)", "sexfiles", "Shell's program route to Files", Evidence("crates/sex-pdx/src/boot_routes.rs", "route(Shell, crate::program_store::SHELL_ROUTE_SLOT, \"\", Files, QUIET | FRESH)")),
            Need("spindle", "SLOT_SHELL (6)", "silk-shell", "Spindle's Shell route (program launch events)", Evidence("crates/sex-pdx/src/boot_routes.rs", "route(Spindle, SLOT_SHELL, \"SLOT_SHELL\", Shell, OPT)")),
            Need("spindle", "SLOT_STORAGE (1)", "sexfiles", "Spindle's Files route: the PREPARE call", Evidence("crates/sex-pdx/src/boot_routes.rs", "route(Spindle, SLOT_STORAGE, \"SLOT_STORAGE\", Files, OPT)")),
            Need("spindle", "nvidia_gpu::SWEEP_SLOT (265)", "sexgpu-nv", "Spindle is also given the GPU route (not consumed by the check)", Evidence("kernel/src/init.rs", "matches!(row.app,App::Program|App::Spindle)")),
        ),
        evidence=(
            Evidence("ports/mesa/winsys/sexos_nvk_rayquery_check.c", "Ray-query check for Mesa NVK on SexOS"),
            Evidence("ports/mesa/winsys/sexos_nvk_rayquery_check.c", "[nvk.rayquery]"),
            Evidence("ports/mesa/service/nvk_platform.rs", "pdx_call_recv(SWEEP_SLOT, opcode, a0, a1, a2)"),
            Evidence("apps/spindle/src/fs_commands.rs", "self.start(Cmd::Program(count, flags), w::PREPARE, n, 0, m as u64);"),
            Evidence("apps/spindle/src/fs_commands.rs", "sex_pdx::pdx_call_checked(sex_pdx::SLOT_STORAGE, w::OP, a[0], a[1], a[2])"),
            Evidence("servers/sexgpu-nv/src/nvk_v3_fixture.rs", "life::lend(caller, ring_page(page) as u64, true)"),
            Evidence("kernel/src/boot_memory.rs", "if kind==crate::device_lease::Kind::NvidiaGpu {"),
            Evidence("kernel/src/devmgr.rs", "Lease::NvidiaGpu => class_lease(&dev, crate::device_lease::Kind::NvidiaGpu, pd, slot, first)"),
            Evidence("limine.cfg", "MODULE_PATH=boot:///servers/sexgpu-nv"),
            Evidence("limine.cfg", "MODULE_PATH=boot:///firmware/NVGSP.PAK"),
            Evidence("docs/handoff/ledger/2026-12-17-mesa-nvk-check-programs-for-x17.md", "nvk_sexos_*_check"),
        ),
        notes=(
            "nvk_rayquery is NOT a build-spec program: sexos_build_spec.toml has no nvk_sexos_rayquery_check stage and the 2026-12-20 ISO has no such file (only programs/nvkpin). It arrives from Mesa CI's bin/ folder (ledger 2026-12-17) and is added to iso_root/programs/ by hand.",
            "The check is a public-Vulkan compute check (no window): vkCreateDevice + VK_KHR_acceleration_structure/ray_query; no WSI. The VK loader, libnvk and its NAK shader compiler are linked into the checked program itself (ports/mesa/build_nvk.sh), not separate PDs.",
            "The Mesa/NVK binary itself is external to this tree: its size, symbols and any libc imports are unknown here and were not measured.",
            "sexusb/sexstore/sexinput/sexacpi are dynamic requirements (interactive desktop / hybrid-GPU wake). They are seeds because the observed x17 flow used them; the static BOOT asserts only prove some of them.",
        ),
    )


# ---------------------------------------------------------------------------
# The boot-side mandatory set (kernel init.rs, today's code)
# ---------------------------------------------------------------------------

# (pd name, evidence, why).  These are the presence the kernel's own BOOT
# function demands *before* it seals the capability graph.  Removing the PD is
# not an image edit: it needs a kernel/catalog change.
BOOT_MANDATORY: tuple[tuple[str, Evidence, str], ...] = (
    ("quil", Evidence(KERNEL_INIT, '"BOOT_CATALOG_SPAWN_ORDER"'), "assert_eq!((quil_id,spindle_id,kaleido_id), boot_incarnation targets)"),
    ("spindle", Evidence(KERNEL_INIT, '"BOOT_CATALOG_SPAWN_ORDER"'), "same assert"),
    ("kaleidoscope", Evidence(KERNEL_INIT, '"BOOT_CATALOG_SPAWN_ORDER"'), "same assert (Browser target 15)"),
    ("sext", Evidence(KERNEL_INIT, '"BOOT_PAGING_DOMAINS_MISSING"'), "assert sext_id != 0 && ..."),
    ("sexbell", Evidence(KERNEL_INIT, '"BOOT_PAGING_DOMAINS_MISSING"'), "same assert"),
    ("silk-shell", Evidence(KERNEL_INIT, "let shell=crate::ipc::DOMAIN_REGISTRY.get(silkshell_id).unwrap();"), "unwrap() on the registry"),
    ("sexdisplay", Evidence(KERNEL_INIT, '"BOOT_UIIR_DOMAINS"'), "assert_eq!((silkshell_id, sexdisp_id), (SHELL_PD, DISPLAY_PD))"),
    ("sexnet", Evidence(KERNEL_INIT, '"BOOT_SEED_HOLDER"'), "get(sexnet_id).expect(); also the BOOT_SPINDLE_NETWORK_SERVICE assert"),
    ("silkbar", Evidence(KERNEL_INIT, '"BOOT_BAR_CLOCK_HOLDER"'), "get(silkbar_id).expect()"),
    ("linen", Evidence(KERNEL_INIT, '"BOOT_LINEN_MISSING"'), "get(linen_id).expect()"),
    ("sexfiles", Evidence(KERNEL_INIT, '"BOOT_HISTORY_FILES"'), "get(sexfiles_id).expect()"),
)


# ---------------------------------------------------------------------------
# Closure
# ---------------------------------------------------------------------------


@dataclass
class ClosureResult:
    workload: str
    functional: set[str]
    boot_safe: set[str]
    full: set[str]
    removed: set[str]
    evidence_failures: list[Evidence] = field(default_factory=list)

    @property
    def boot_removed(self) -> set[str]:
        return self.full - self.boot_safe


def _evidence_failures(root: Path, items) -> list[Evidence]:
    out = []
    for it in items:
        ev = it.evidence if hasattr(it, "evidence") else it
        if isinstance(ev, Evidence) and not ev.ok(root):
            out.append(ev)
    return out


def compute_closure(model: Model, workload: Workload) -> ClosureResult:
    root = model.root
    by_name = model.by_name

    missing = [s.pd for s in workload.seeds if s.pd not in by_name]
    missing += [n.holder for n in workload.needs if n.holder not in by_name and n.holder != "program#0"]
    missing += [n.target for n in workload.needs if n.target not in by_name and n.target != "program#0"]
    if missing:
        raise ValueError(f"workload names PDs not in the boot plan: {sorted(set(missing))}")

    functional = {s.pd for s in workload.seeds}
    functional |= {n.holder for n in workload.needs}
    functional |= {n.target for n in workload.needs}

    # The boot path, as kernel init.rs is written today, also forces:
    #   - the 11 BOOT-mandatory base services (asserts / unwraps), and
    #   - the 58 successor PDs the INCARNATIONS loop creates unconditionally.
    boot_safe = set(functional)
    boot_safe |= {name for name, _ev, _why in BOOT_MANDATORY}
    boot_safe |= {p.name for p in model.pds if p.kind == "successor"}

    full = model.full_boot_set()
    fails = _evidence_failures(root, list(workload.seeds) + list(workload.needs) + list(workload.evidence))
    fails += _evidence_failures(root, [e for _n, e, _w in BOOT_MANDATORY])
    return ClosureResult(
        workload=workload.name,
        functional=functional,
        boot_safe=boot_safe,
        full=full,
        removed=full - boot_safe,
        evidence_failures=fails,
    )


def expected_handoffs(model: Model, configured: set[str], handoff_ids=None) -> list[int]:
    """v524's first-boot task handoff, filtered to the PDs a variant still spawns.

    The handoff list is measured data (v524 log: 19 tasks, quiet desktop), not a
    source-level rule: it is only a prediction for the variant, to compare on x17.
    """
    if handoff_ids is None:
        handoff_ids = model.measurements["v524_boot_log"]["handoff_ids"]
    targets = {model.by_name[n].target for n in configured}
    return [i for i in handoff_ids if i in targets]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _fmt(n: int) -> str:
    return f"{n:,}"


def _bytes(model: Model, images: list[str]) -> int:
    if not model.measurements:
        return 0
    files = model.measurements["files"]
    return sum(files.get(model.image_path(i).removeprefix("iso_root/"), 0) for i in images)


def facts_report(model: Model) -> str:
    out = []
    w = out.append
    w("Parsed boot facts (kernel/src/init.rs, app_catalog.rs, boot_routes.rs, limine.cfg)")
    w(f"  base module_paths PDs          : {model.count('base'):3d}  (ids 1..15 in module_paths order)")
    w(f"  successor PDs from INCARNATIONS: {model.count('successor'):3d}  (every row except the 3 boot incarnations)")
    w(f"  optional spawn_opt PDs         : {model.count('optional'):3d}  ({', '.join(n for n,_ in model.optional)})")
    w(f"  full boot PDs (all present)    : {len(model.pds):3d}")
    w(f"  catalog rows                   : {len(model.incarnations):3d}")
    byapp = {}
    for i in model.incarnations:
        byapp.setdefault(i.app, 0)
        byapp[i.app] += 1
    w(f"    by app                       : {byapp}")
    w(f"  boot route rows                : {len(model.routes):3d}  "
      f"({', '.join(sorted({r.table for r in model.routes}))})")
    w(f"  route log lines, all present   : {model.route_grant_lines(set(model.svc))}  (v524-nvidia.log: 42)")
    nv = model.limine.get("SexOS with NVIDIA GPU", {"modules": []})["modules"]
    w(f"  limine 'SexOS with NVIDIA GPU' : {len(nv)} MODULE_PATH entries; the 2026-12-20 v524 boot log says 'Found 27 Limine modules'")
    configured = model.boot_set_from_modules(nv)
    w(f"  PDs the configured NVIDIA entry spawns: {len(configured)} (full {len(model.pds)})")
    used = {model.image_path(p.image) for p in model.pds}
    loaded = {"iso_root/" + m.removeprefix("boot:///") for m in nv}
    w(f"  limine modules with no PD (firmware + unused app images): {sorted(loaded - used - {'iso_root/boot.img'})}")
    if model.measurements:
        m = model.measurements
        w("")
        w(f"Measured 2026-12-20 official asset ISO ({m['iso_asset']}, sha256 {m['iso_sha256'][:16]}…):")
        w(f"  ISO bytes                      : {_fmt(m['iso_bytes'])}")
        w(f"  regular files                  : {len(m['files'])}  ({_fmt(m['listed_bytes'])} bytes of file payload)")
        prog = {k: v for k, v in m["files"].items() if k.startswith("programs/")}
        w(f"  programs/                      : {len(prog)} files, {_fmt(sum(prog.values()))} bytes "
          f"({100 * sum(prog.values()) / m['listed_bytes']:.1f}% of payload)")
        w(f"  everything except programs/    : {_fmt(m['listed_bytes'] - sum(prog.values()))} bytes")
        images = model.images(model.full_boot_set())
        w(f"  boot ELF images ({len(images)})         : {_fmt(_bytes(model, images))} bytes")
        w("")
        w("  boot ELF images (image path, bytes):")
        for im in images:
            w(f"    {model.image_path(im).removeprefix('iso_root/'):32s} {_fmt(m['files'].get(model.image_path(im).removeprefix('iso_root/'), 0)):>10s}")
    return "\n".join(out)


def closure_report(model: Model, workload: Workload) -> str:
    r = compute_closure(model, workload)
    out = []
    w = out.append
    w(f"workload {workload.name}")
    w(f"  binary : {workload.binary}   (not in sexos_build_spec.toml; not in the 2026-12-20 ISO)")
    w(f"  launch : {workload.launch}")
    w("")
    w(f"functional closure (declared requirements only): {len(r.functional)} PDs")
    w("  " + ", ".join(sorted(r.functional)))
    w("  capability edges the declaration uses:")
    for n in workload.needs:
        w(f"    {n.holder:12s} --{n.slot:36s}--> {n.target:12s}  [{n.because}]")
    w("")
    w(f"boot-safe closure (functional + kernel init.rs forced presence + 58 unconditional successor PDs): {len(r.boot_safe)} PDs")
    w(f"full boot set ('SexOS with NVIDIA GPU', all modules): {len(r.full)} PDs")
    w(f"removed from the boot set without changing code: {len(r.removed)} PDs -> {', '.join(sorted(r.removed)) or '(none)'}")
    w("")
    removed_images = model.images(r.removed)
    kept_images = model.images(r.boot_safe)
    w(f"images: {len(model.images(r.full))} in the full boot set -> {len(kept_images)} in the boot-safe closure "
      f"({len(removed_images)} removed image(s): {', '.join(removed_images) or '(none)'})")
    w(f"  boot ELF bytes: {_fmt(_bytes(model, model.images(r.full)))} -> {_fmt(_bytes(model, kept_images))} "
      f"(-{_fmt(_bytes(model, model.images(r.full)) - _bytes(model, kept_images))})")
    if model.measurements:
        m = model.measurements
        payload = m["listed_bytes"]
        prog = sum(v for k, v in m["files"].items() if k.startswith("programs/"))
        w(f"  file payload: {_fmt(payload)} bytes total; programs/ alone is {_fmt(prog)} bytes")
        w(f"  dropping programs/ but keeping the whole boot set would leave {_fmt(payload - prog)} bytes")
    w("")
    w("removed (boot-safe closure vs full boot) detail:")
    for name in sorted(r.removed):
        p = model.by_name[name]
        w(f"  {name:12s}  id={p.target:3d}  kind={p.kind}  image={p.image}  "
          f"bytes={model.measurements['files'].get(model.image_path(p.image).removeprefix('iso_root/'), 0) if model.measurements else '?'}")
    w("")
    w("forced by kernel init.rs today (cannot be dropped by editing limine.cfg / the image list):")
    for name, ev, why in BOOT_MANDATORY:
        w(f"  {name:12s}  {ev.rel}: {why}")
    w("  successor PDs: all 58 rows of the INCARNATIONS loop are created unconditionally")
    w("                 (kernel/src/init.rs `for incarnation in apps::INCARNATIONS.iter().filter(...)`)")
    w("")
    w("implicit / dynamic requirements (cannot be proven statically; see RESULT.md):")
    for n in workload.notes:
        w(f"  - {n}")
    if r.evidence_failures:
        w("")
        w("!! EVIDENCE ANCHORS THAT NO LONGER MATCH: source drifted from this model")
        for ev in r.evidence_failures:
            w(f"   {ev.rel}: {ev.needle!r}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="SexOS checkout root")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("facts", help="parsed boot-plan/catalog/route/ISO facts")
    c = sub.add_parser("closure", help="closure of a workload against the full boot set")
    c.add_argument("--workload", default="nvk_rayquery", choices=["nvk_rayquery"])
    sub.add_parser("check-evidence", help="fail when a source anchor does not match")
    args = ap.parse_args(argv)

    model = Model(args.root)
    if args.cmd == "facts":
        if args.json:
            print(json.dumps({
                "base": model.count("base"), "successor": model.count("successor"),
                "optional": model.count("optional"), "full_boot_pds": len(model.pds),
                "catalog_rows": len(model.incarnations),
                "routes": len(model.routes),
                "route_log_lines_all_present": model.route_grant_lines(set(model.svc)),
            }, indent=2))
        else:
            print(facts_report(model))
        return 0
    if args.cmd == "closure":
        wl = nvk_rayquery_workload()
        r = compute_closure(model, wl)
        if args.json:
            print(json.dumps({
                "workload": wl.name,
                "functional": sorted(r.functional),
                "boot_safe": sorted(r.boot_safe),
                "full": sorted(r.full),
                "removed": sorted(r.removed),
                "evidence_failures": [f"{e.rel}: {e.needle}" for e in r.evidence_failures],
            }, indent=2))
        else:
            print(closure_report(model, wl))
        return 1 if r.evidence_failures else 0
    if args.cmd == "check-evidence":
        wl = nvk_rayquery_workload()
        r = compute_closure(model, wl)
        for ev in r.evidence_failures:
            print(f"MISMATCH {ev.rel}: {ev.needle!r}")
        if r.evidence_failures:
            return 1
        n = len(wl.seeds) + len(wl.needs) + len(wl.evidence) + len(BOOT_MANDATORY)
        print(f"all {n} evidence anchors match the source")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
