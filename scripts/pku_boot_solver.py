#!/usr/bin/env python3
"""Exact combinatorial PKU boot & D2 permission-view solver for SexOS.

Inspired by ETH Zurich's arXiv:2609.37693 meta-principle (replacing hand-tuned
hardware resource tables with an exact combinatorial optimization program),
this tool models SexOS's x86_64 16-key PKU hardware constraint (`0..=15`),
reserved keys (`0` kernel, `8` SHARED_PROGRAM_KEY, `10` RECORD_KEY), mutual-
exclusion trust boundaries, IPC / SYS_GATE `WRPKRU` transitions, shared-key
organ blast-radius risk, and D2 PCID-tagged permission-view TLB savings.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import time
from typing import Iterable, Mapping, Sequence


TOTAL_HW_KEYS = 16
GATE_FRAME_KEY = 5
DEFAULT_RESERVED_KEYS: dict[int, str] = {
    0: "kernel",
    8: "SHARED_PROGRAM_KEY",
    10: "RECORD_KEY",
}
CI_PINNED_DOMAIN_DEFAULTS: dict[int, int] = {
    50: 4,   # sexacpi: power::ACPI_SERVICE_KEY (check_self_wait.py)
    51: 14,  # denim: denim::DENIM_KEY (check_self_wait.py)
    52: 4,   # cufflinks: bt_hci::CUFFLINKS_KEY (cufflinks_idle_gate.py)
    53: 1,   # sexgpu-nv: nvidia_gpu::GPU_KEY
    54: 4,   # saddle: pci_command::SADDLE_KEY
    55: 4,   # sexuvc: usb_uvc::SEXUVC_KEY
}


class InfeasibleKeyAllocationError(ValueError):
    """Raised when trust conflicts or key limits admit no valid PKU assignment."""


@dataclass(frozen=True)
class DomainSpec:
    """A protection domain (BOOT service or program row) in the PKU model."""

    domain_id: int
    name: str
    organ: str
    role: str
    current_key: int | None = None
    exposure: int = 1
    is_program_row: bool = False
    allowed_keys: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TransitionEdge:
    """Undirected IPC / SYS_GATE / shared-ring communication edge."""

    src: int
    dst: int
    frequency: int
    kind: str = "pdx_call"
    requires_isolation: bool = False


@dataclass(frozen=True)
class CostWeights:
    """Objective weights in cycle-equivalent integer cost units.

    Defaults are grounded in SexOS measurements:
    - `wrpkru_cycle_cost = 40`: two `WRPKRU` writes per round-trip transition
      (`crates/sex-pku-compartment/src/lib.rs`: `WRPKRU_ESTIMATED_CYCLES = 20`).
    - `risk_penalty_weight = 60`: shared-key blast-radius risk per unit of
      pairwise exposure `exposure(u) * exposure(v)` inside an organ.
    - `tlb_flush_cycle_cost = 2000`: local TLB flush + PDE-bit toggle penalty
      per rotating program-row pair when D2 protection views are disabled.
    - `d2_pcid_switch_cycles = 40`: CR3 NOFLUSH PCID view switch overhead per
      active program row when D2 PCID views are enabled (0 full TLB flushes).
    """

    wrpkru_cycle_cost: int = 40
    risk_penalty_weight: int = 60
    tlb_flush_cycle_cost: int = 2000
    d2_pcid_switch_cycles: int = 40

    def __post_init__(self) -> None:
        for field_name in (
            "wrpkru_cycle_cost",
            "risk_penalty_weight",
            "tlb_flush_cycle_cost",
            "d2_pcid_switch_cycles",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class PkuProblem:
    """Complete combinatorial PKU allocation problem instance."""

    domains: tuple[DomainSpec, ...]
    conflict_edges: frozenset[tuple[int, int]]
    transitions: tuple[TransitionEdge, ...]
    num_hw_keys: int = TOTAL_HW_KEYS
    reserved_keys: Mapping[int, str] = field(
        default_factory=lambda: dict(DEFAULT_RESERVED_KEYS)
    )
    max_distinct_keys: int | None = None
    d2_views: bool = False
    weights: CostWeights = field(default_factory=CostWeights)
    shared_program_key: int = 8
    program_rotation_freq: int = 1
    organs_rs_service_key_map: Mapping[int, int] = field(default_factory=dict)
    pinned_keys: Mapping[int, int] = field(default_factory=dict)
    respect_ci_pins: bool = False

    def __post_init__(self) -> None:
        if self.num_hw_keys <= 0 or self.num_hw_keys > TOTAL_HW_KEYS:
            raise ValueError(
                f"num_hw_keys must be in 1..={TOTAL_HW_KEYS}, got {self.num_hw_keys}"
            )
        ids = [d.domain_id for d in self.domains]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate domain_id in PkuProblem.domains")
        if self.max_distinct_keys is not None and self.max_distinct_keys < 0:
            raise ValueError("max_distinct_keys must be non-negative")

    @property
    def domain_by_id(self) -> dict[int, DomainSpec]:
        return {d.domain_id: d for d in self.domains}

    @property
    def assignable_boot_keys(self) -> tuple[int, ...]:
        return tuple(
            k for k in range(self.num_hw_keys) if k not in self.reserved_keys
        )

    def allowed_keys_for(self, domain: DomainSpec) -> tuple[int, ...]:
        if domain.allowed_keys is not None:
            keys = tuple(
                sorted(k for k in domain.allowed_keys if 0 <= k < self.num_hw_keys)
            )
            return keys
        if domain.is_program_row:
            if self.d2_views:
                if 0 <= self.shared_program_key < self.num_hw_keys:
                    return (self.shared_program_key,)
                return ()
            keys = set(self.assignable_boot_keys)
            if 0 <= self.shared_program_key < self.num_hw_keys:
                keys.add(self.shared_program_key)
            return tuple(sorted(keys))
        return self.assignable_boot_keys

    def canonical_conflict_edges(self) -> set[tuple[int, int]]:
        edges: set[tuple[int, int]] = set()
        for u, v in self.conflict_edges:
            if u == v:
                continue
            edges.add((u, v) if u < v else (v, u))
        for edge in self.transitions:
            if edge.requires_isolation and edge.src != edge.dst:
                u, v = edge.src, edge.dst
                edges.add((u, v) if u < v else (v, u))
        return edges


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed objective evaluation and constraint audit for an assignment."""

    total_cost: int
    wrpkru_cost: int
    wrpkru_transitions: int
    organ_risk_cost: int
    shared_service_pairs: int
    tlb_flush_cost: int
    tlb_flush_events: int
    d2_view_switch_cost: int
    distinct_domain_keys: int
    total_hw_keys_used: int
    unused_assignable_keys: tuple[int, ...]
    conflict_violations: tuple[tuple[int, int], ...]
    reserved_key_violations: tuple[tuple[int, int], ...]
    key_groups: Mapping[int, tuple[int, ...]]

    @property
    def is_feasible(self) -> bool:
        return not self.conflict_violations and not self.reserved_key_violations


@dataclass(frozen=True)
class SolverStats:
    """Exact branch-and-bound proof statistics."""

    nodes_explored: int
    nodes_pruned: int
    leaf_evaluations: int
    root_lower_bound: int
    proven_lower_bound: int
    best_cost: int
    optimality_gap: int
    solve_time_ms: float
    clique_lower_bound: int


@dataclass(frozen=True)
class SolverResult:
    """Provably optimal assignment, breakdown, and proof statistics."""

    assignment: dict[int, int]
    breakdown: CostBreakdown
    stats: SolverStats
    algorithm: str = "exact_branch_and_bound"


@dataclass(frozen=True)
class D2ViewsComparison:
    """Comparison quantifying WRPKRU and TLB flush savings under D2 PCID views."""

    program_rows: int
    legacy_pre_d2_cost: CostBreakdown
    current_d2_cost: CostBreakdown
    pre_d2_optimal: SolverResult
    post_d2_optimal: SolverResult
    tlb_flushes_saved_vs_legacy: int
    tlb_cycles_saved_vs_legacy: int
    wrpkru_transitions_saved_vs_current: int
    wrpkru_cycles_saved_vs_current: int
    risk_cycles_saved_vs_current: int
    total_cycles_saved_vs_legacy: int
    total_cycles_saved_vs_current: int
    reclaimed_keys_for_services: tuple[int, ...]
    sys_gate_frame_key_free: bool


@dataclass(frozen=True)
class OrgansVerificationResult:
    """Result of verifying `crates/sex-pdx/src/organs.rs` against CI-pinned optimum."""

    passed: bool
    reasons: tuple[str, ...]
    current_breakdown: CostBreakdown
    optimal_result: SolverResult
    zero_cost_isolation_moves: tuple[tuple[int, int, int, int], ...]


# ---------------------------------------------------------------------------
# Repository Parsers & Canonical SexOS Domain Graph
# ---------------------------------------------------------------------------

# Canonical trust classes for SexOS BOOT domains.
# Two BOOT domains may share a key iff they belong to the same multi-member trust
# organ AND no explicit isolation edge separates them.
_CANONICAL_TRUST_CLASS: dict[int, tuple[str, int]] = {
    # (trust_organ_class, exposure_score)
    1: ("Core", 4),         # sexdisplay: compositor & scanout
    2: ("BlockDriver", 6),  # sexdrive: NVMe/AHCI DMA + SYS_GATE callee
    3: ("Orchestrator", 5), # silk-shell: RecordPool & capability lifecycle
    4: ("Senses", 3),       # sexinput: HID input events
    5: ("Senses", 5),       # sexusb: xHCI USB DMA host
    6: ("Core", 2),         # silkbar: desktop panel
    7: ("Surface:Linen", 4),    # linen: file manager UI
    8: ("Storage", 4),      # sexstore: key/value storage
    9: ("Surface:Quil", 4),     # quil: document editor UI
    10: ("Senses", 5),      # sexbell: audio mixer, notifications, paging client
    11: ("Storage", 5),     # sexfiles: filesystem, encrypted home AES
    12: ("Surface:Spindle", 5), # spindle: terminal UI
    13: ("Network", 7),     # sexnet: internet parser + NIC DMA
    14: ("Memory", 4),      # sext: ring-3 pager
    15: ("Browser", 10),    # kaleidoscope: untrusted web/JS browser
    50: ("Senses", 8),      # sexacpi: AML firmware bytecode interpreter
    51: ("Memory", 4),      # denim: compressed cold pages
    52: ("Senses", 7),      # cufflinks: Bluetooth HCI radio stack
    53: ("Core", 6),        # sexgpu-nv: NVIDIA BAR0 + 64 MiB DMA + GSP-RM
    54: ("Senses", 6),      # saddle: Harness PCI driver host
    55: ("Senses", 6),      # sexuvc: USB UVC webcam driver
}

# Real BOOT communication / IPC / SYS_GATE edges from:
# - crates/sex-pdx/src/boot_routes.rs
# - kernel/src/boot_memory.rs
# - kernel/src/init.rs
# - servers/sexfiles/src/gate_ping.rs
_CANONICAL_TRANSITIONS: tuple[TransitionEdge, ...] = (
    # Core display & compositor pipeline
    TransitionEdge(1, 6, 80, "pdx_call"),            # sexdisplay <-> silkbar
    TransitionEdge(1, 53, 100, "swapchain_scanout"), # sexdisplay <-> sexgpu-nv
    TransitionEdge(1, 3, 90, "uiir_ipc"),            # sexdisplay <-> silk-shell
    TransitionEdge(3, 6, 40, "pdx_call"),            # silk-shell <-> silkbar
    # Senses organ & HID/audio/BT/ACPI paths
    TransitionEdge(4, 5, 95, "hid_slot9"),           # sexinput <-> sexusb
    TransitionEdge(3, 4, 85, "input_events"),        # silk-shell <-> sexinput
    TransitionEdge(5, 10, 65, "usb_audio_ring"),     # sexusb <-> sexbell
    TransitionEdge(5, 52, 35, "bt_hci_ring"),        # sexusb <-> cufflinks
    TransitionEdge(4, 10, 5, "headset_hotkey"),      # sexinput <-> sexbell
    TransitionEdge(10, 52, 15, "bt_audio"),          # sexbell <-> cufflinks
    TransitionEdge(3, 10, 20, "notifications"),      # silk-shell <-> sexbell
    TransitionEdge(6, 10, 10, "tray_summary"),       # silkbar <-> sexbell
    TransitionEdge(3, 50, 3, "acpi_events"),         # silk-shell <-> sexacpi
    TransitionEdge(3, 52, 5, "bt_ui"),               # silk-shell <-> cufflinks
    TransitionEdge(11, 52, 3, "bt_bonds"),           # sexfiles <-> cufflinks
    TransitionEdge(5, 55, 45, "usb_uvc_ring"),       # sexusb <-> sexuvc
    TransitionEdge(3, 54, 5, "dgpu_handover"),       # silk-shell <-> saddle
    # Storage & block driver
    TransitionEdge(2, 11, 110, "sys_gate_block", requires_isolation=True),
    TransitionEdge(8, 11, 75, "kv_backing"),         # sexstore <-> sexfiles
    TransitionEdge(3, 8, 25, "store_state"),         # silk-shell <-> sexstore
    TransitionEdge(3, 11, 35, "program_store"),      # silk-shell <-> sexfiles
    TransitionEdge(5, 11, 30, "usb_disk_ring"),      # sexusb <-> sexfiles
    # Memory & paging
    TransitionEdge(14, 51, 70, "compressed_pages"),  # sext <-> denim
    TransitionEdge(10, 14, 5, "pagefault"),          # sexbell <-> sext
    TransitionEdge(14, 15, 50, "pagefault"),         # sext <-> kaleidoscope
    # Apps & network
    TransitionEdge(1, 7, 25, "surface_display"),     # sexdisplay <-> linen
    TransitionEdge(3, 7, 15, "app_lifecycle"),       # silk-shell <-> linen
    TransitionEdge(7, 11, 30, "fs_region"),          # linen <-> sexfiles
    TransitionEdge(1, 9, 30, "surface_display"),     # sexdisplay <-> quil
    TransitionEdge(3, 9, 15, "app_lifecycle"),       # silk-shell <-> quil
    TransitionEdge(9, 11, 35, "document_buffer"),    # quil <-> sexfiles
    TransitionEdge(1, 12, 35, "surface_display"),    # sexdisplay <-> spindle
    TransitionEdge(3, 12, 25, "app_lifecycle"),      # silk-shell <-> spindle
    TransitionEdge(7, 12, 5, "spindle_linen"),       # linen <-> spindle
    TransitionEdge(10, 12, 5, "spindle_bell"),       # sexbell <-> spindle
    TransitionEdge(11, 12, 35, "fs_region"),         # sexfiles <-> spindle
    TransitionEdge(12, 13, 30, "web_region"),        # spindle <-> sexnet
    TransitionEdge(3, 13, 15, "wifi_status"),        # silk-shell <-> sexnet
    TransitionEdge(5, 13, 25, "usb_net_ring"),       # sexusb <-> sexnet
    TransitionEdge(1, 15, 45, "surface_display"),    # sexdisplay <-> kaleidoscope
    TransitionEdge(3, 15, 20, "app_lifecycle"),      # silk-shell <-> kaleidoscope
    TransitionEdge(10, 15, 5, "browser_bell"),       # sexbell <-> kaleidoscope
    TransitionEdge(11, 15, 15, "browser_storage"),   # sexfiles <-> kaleidoscope
    TransitionEdge(13, 15, 65, "web_region"),        # sexnet <-> kaleidoscope
)

# Fallback domain descriptions if parsing outside a full repository tree.
_FALLBACK_DOMAINS: tuple[tuple[int, str, int, str], ...] = (
    (1, "sexdisplay", 1, "Core: compositor and scanout"),
    (2, "sexdrive", 2, "Storage devices (NVMe, AHCI)"),
    (3, "silk-shell", 3, "Desktop orchestration"),
    (4, "sexinput", 4, "Senses: input"),
    (5, "sexusb", 4, "Senses: USB host"),
    (6, "silkbar", 1, "Core: panel, shares Display's key"),
    (7, "linen", 7, "Linen file manager surface"),
    (8, "sexstore", 11, "Storage: key/value store, shares Files' key"),
    (9, "quil", 9, "Quil editor surface"),
    (10, "sexbell", 4, "Senses: sound and attention"),
    (11, "sexfiles", 11, "Storage: files and the program store"),
    (12, "spindle", 12, "Spindle terminal"),
    (13, "sexnet", 13, "Network"),
    (14, "sext", 14, "Memory: pager"),
    (15, "kaleidoscope", 15, "Browser"),
    (50, "sexacpi", 4, "Senses: ACPI AML in ring 3"),
    (51, "denim", 14, "Memory: compressed pages"),
    (52, "cufflinks", 4, "Senses: Bluetooth"),
    (53, "sexgpu-nv", 1, "Core: NVIDIA GPU service (GSP-RM)"),
    (54, "saddle", 4, "Senses: Harness PCI driver host"),
    (55, "sexuvc", 4, "Senses: USB UVC webcam"),
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_organs_rs(organs_path: Path) -> tuple[dict[int, int], int, int]:
    """Parse `service_key`, `RECORD_KEY`, and `SHARED_PROGRAM_KEY` from organs.rs."""
    text = organs_path.read_text(encoding="utf-8")

    rec_match = re.search(r"pub\s+const\s+RECORD_KEY\s*:\s*u8\s*=\s*(\d+)\s*;", text)
    shared_match = re.search(
        r"pub\s+const\s+SHARED_PROGRAM_KEY\s*:\s*u8\s*=\s*(\d+)\s*;", text
    )
    record_key = int(rec_match.group(1)) if rec_match else 10
    shared_program_key = int(shared_match.group(1)) if shared_match else 8

    fn_match = re.search(
        r"pub\s+const\s+fn\s+service_key\s*\([^)]*\)\s*->\s*u8\s*\{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    explicit_arms: dict[int, int] = {}
    if fn_match:
        body = fn_match.group(1)
        for arm in re.finditer(r"(\d+)\s*=>\s*(\d+)\s*,", body):
            explicit_arms[int(arm.group(1))] = int(arm.group(2))

    return explicit_arms, record_key, shared_program_key


def parse_architecture_domains(arch_path: Path) -> dict[int, tuple[str, int, str]]:
    """Parse Section 2 BOOT domain table from ARCHITECTURE.md."""
    text = arch_path.read_text(encoding="utf-8")
    sec_match = re.search(
        r"##\s+2\.\s+Domains,\s+organs\s+and\s+keys(.*?)(?:\n##\s+3\.|\Z)",
        text,
        re.DOTALL,
    )
    if not sec_match:
        return {}
    section = sec_match.group(1)
    parsed: dict[int, tuple[str, int, str]] = {}
    for line in section.splitlines():
        m = re.match(
            r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|$",
            line.strip(),
        )
        if not m:
            continue
        dom_id = int(m.group(1))
        name = m.group(2).strip().lower()
        key = int(m.group(3))
        role = m.group(4).strip()
        parsed[dom_id] = (name, key, role)
    return parsed


def _parse_rust_pd_key(path: Path, pd_const: str, key_const: str) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    pd_m = re.search(rf"pub\s+const\s+{pd_const}\s*:\s*u32\s*=\s*(\d+)\s*;", text)
    key_m = re.search(rf"pub\s+const\s+{key_const}\s*:\s*u8\s*=\s*(\d+)\s*;", text)
    if pd_m and key_m:
        return int(pd_m.group(1)), int(key_m.group(1))
    return None


def _parse_gate_frame_key(gate_path: Path) -> int:
    """Parse `FRAME_KEY` from kernel/src/gate.rs, falling back to `GATE_FRAME_KEY`."""
    if gate_path.is_file():
        text = gate_path.read_text(encoding="utf-8")
        m = re.search(r"pub\s+const\s+FRAME_KEY\s*:\s*u8\s*=\s*(\d+)\s*;", text)
        if m:
            return int(m.group(1))
    return GATE_FRAME_KEY


def build_sexos_problem(
    repo_root: Path | None = None,
    *,
    program_rows: int = 4,
    d2_views: bool = False,
    reserved_keys: Mapping[int, str] | None = None,
    max_distinct_keys: int | None = None,
    weights: CostWeights | None = None,
    pinned_keys: Mapping[int, int] | None = None,
    respect_ci_pins: bool = False,
) -> PkuProblem:
    """Build the canonical SexOS PKU problem parsed from repo sources."""
    root = repo_root if repo_root is not None else default_repo_root()
    weights = weights if weights is not None else CostWeights()

    organs_path = root / "crates" / "sex-pdx" / "src" / "organs.rs"
    arch_path = root / "ARCHITECTURE.md"
    gate_path = root / "kernel" / "src" / "gate.rs"

    explicit_arms: dict[int, int] = {}
    record_key = 10
    shared_program_key = 8
    if organs_path.is_file():
        explicit_arms, record_key, shared_program_key = parse_organs_rs(organs_path)

    arch_domains = parse_architecture_domains(arch_path) if arch_path.is_file() else {}

    # Optional services spawned in kernel/src/init.rs (50..=55)
    optional_specs = {
        50: ("sexacpi", _parse_rust_pd_key(root / "crates/sex-pdx/src/power.rs", "ACPI_SERVICE_PD", "ACPI_SERVICE_KEY"), "Senses: ACPI AML in ring 3"),
        51: ("denim", _parse_rust_pd_key(root / "crates/sex-pdx/src/denim.rs", "DENIM_PD", "DENIM_KEY"), "Memory: compressed pages"),
        52: ("cufflinks", _parse_rust_pd_key(root / "crates/sex-pdx/src/bt_hci.rs", "CUFFLINKS_PD", "CUFFLINKS_KEY"), "Senses: Bluetooth"),
        53: ("sexgpu-nv", _parse_rust_pd_key(root / "crates/sex-pdx/src/nvidia_gpu.rs", "GPU_PD", "GPU_KEY"), "Core: NVIDIA GPU service (GSP-RM)"),
        54: ("saddle", _parse_rust_pd_key(root / "crates/sex-pdx/src/pci_command.rs", "SADDLE_PD", "SADDLE_KEY"), "Senses: Harness PCI driver host"),
        55: ("sexuvc", _parse_rust_pd_key(root / "crates/sex-pdx/src/usb_uvc.rs", "SEXUVC_PD", "SEXUVC_KEY"), "Senses: USB UVC webcam"),
    }

    frame_key = _parse_gate_frame_key(gate_path)
    if reserved_keys is None:
        res_map: dict[int, str] = {
            0: "kernel",
            shared_program_key: "SHARED_PROGRAM_KEY",
            record_key: "RECORD_KEY",
        }
        # When CI pins keep program rows on SHARED_PROGRAM_KEY (KEY_FREE == true in
        # kernel/src/gate.rs), kernel/src/capability.rs opens FRAME_KEY read-only to
        # every domain and gate::trusted() rejects any service holding FRAME_KEY.
        if respect_ci_pins and frame_key != shared_program_key and frame_key not in res_map:
            res_map[frame_key] = "FRAME_KEY"
    else:
        res_map = dict(reserved_keys)

    # Assemble canonical 21 BOOT domains (1..15, 50..55)
    domain_records: dict[int, tuple[str, int, str]] = {
        d_id: (name, key, role) for d_id, name, key, role in _FALLBACK_DOMAINS
    }
    for d_id, (name, arch_key, role) in arch_domains.items():
        if d_id <= 15 and organs_path.is_file():
            effective_key = explicit_arms.get(d_id, d_id)
        else:
            effective_key = explicit_arms.get(d_id, arch_key)
        domain_records[d_id] = (name, effective_key, role)

    ci_optional_keys: dict[int, int] = dict(CI_PINNED_DOMAIN_DEFAULTS)
    for d_id, (opt_name, parsed_pair, opt_role) in optional_specs.items():
        if parsed_pair is not None:
            parsed_pd, parsed_key = parsed_pair
            if parsed_pd == d_id:
                ci_optional_keys[d_id] = parsed_key
                existing_role = domain_records.get(d_id, (opt_name, parsed_key, opt_role))[2]
                domain_records[d_id] = (opt_name, explicit_arms.get(d_id, parsed_key), existing_role)

    # Build effective per-domain pins: CI pins (if enabled) + explicit caller pins.
    effective_pins: dict[int, int] = {}
    if respect_ci_pins:
        effective_pins.update(ci_optional_keys)

    catalog_targets = [41, 42, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63]
    prog_pd_ids = [
        catalog_targets[row_idx] if row_idx < len(catalog_targets) else 100 + row_idx
        for row_idx in range(program_rows)
    ]
    if respect_ci_pins:
        for pd_id in prog_pd_ids:
            effective_pins[pd_id] = shared_program_key

    if pinned_keys:
        known_ids = set(domain_records) | set(prog_pd_ids)
        for d_id, key in pinned_keys.items():
            if d_id not in known_ids:
                raise ValueError(f"Unknown domain_id in --pin: {d_id}")
            if not (0 <= key < TOTAL_HW_KEYS):
                raise ValueError(
                    f"Pinned key for domain {d_id} must be in 0..{TOTAL_HW_KEYS - 1}, got {key}"
                )
            effective_pins[d_id] = key

    domains: list[DomainSpec] = []
    for d_id in sorted(domain_records):
        name, cur_key, role = domain_records[d_id]
        organ, exposure = _CANONICAL_TRUST_CLASS[d_id]
        pin_key = effective_pins.get(d_id)
        if pin_key is not None and pin_key in res_map:
            raise InfeasibleKeyAllocationError(
                f"Cannot pin BOOT domain {d_id} ({name}) to reserved PKU key "
                f"{pin_key} ({res_map[pin_key]})"
            )
        domains.append(
            DomainSpec(
                domain_id=d_id,
                name=name,
                organ=organ,
                role=role,
                current_key=cur_key,
                exposure=exposure,
                is_program_row=False,
                allowed_keys=(pin_key,) if pin_key is not None else None,
            )
        )

    # Add configurable program rows (targets 41..49, 56..63 in app_catalog.rs)
    extra_transitions: list[TransitionEdge] = []
    for row_idx, pd_id in enumerate(prog_pd_ids):
        pin_key = effective_pins.get(pd_id)
        if pin_key is not None and pin_key in res_map and pin_key != shared_program_key:
            raise InfeasibleKeyAllocationError(
                f"Cannot pin program row {pd_id} (program-row-{row_idx}) to reserved PKU key "
                f"{pin_key} ({res_map[pin_key]})"
            )
        domains.append(
            DomainSpec(
                domain_id=pd_id,
                name=f"program-row-{row_idx}",
                organ="ProgramRow",
                role=f"Program window row {row_idx}",
                current_key=shared_program_key,
                exposure=6,
                is_program_row=True,
                allowed_keys=(pin_key,) if pin_key is not None else None,
            )
        )
        # Active program rows communicate with Display (pixels), Files (fs_region),
        # Shell (lifecycle), Bell (sound_ring), and SexUVC (uvc_frame_bank).
        extra_transitions.extend(
            [
                TransitionEdge(1, pd_id, 15, "pixel_region"),
                TransitionEdge(3, pd_id, 8, "app_lifecycle"),
                TransitionEdge(11, pd_id, 10, "fs_region"),
                TransitionEdge(10, pd_id, 5, "sound_ring"),
                TransitionEdge(55, pd_id, 10, "uvc_frame_bank"),
            ]
        )

    # Trust conflict edges:
    # 1) Any two BOOT domains in DIFFERENT trust classes must NEVER share a key.
    # 2) Any program row must NEVER share a key with any BOOT domain.
    # 3) Explicit kernel invariants:
    #    - boot_memory.rs:1091: paging clients (kaleidoscope 15, sexbell 10) != sext (14) and != each other
    #    - gate.rs:222: sexfiles (11) <-> sexdrive (2) SYS_GATE requires distinct keys
    #    (Already satisfied by distinct trust classes; also preserved explicitly.)
    conflicts: set[tuple[int, int]] = set()
    for i, d_u in enumerate(domains):
        for d_v in domains[i + 1 :]:
            u, v = d_u.domain_id, d_v.domain_id
            pair = (u, v) if u < v else (v, u)
            if d_u.is_program_row != d_v.is_program_row:
                conflicts.add(pair)
            elif not d_u.is_program_row and d_u.organ != d_v.organ:
                conflicts.add(pair)

    return PkuProblem(
        domains=tuple(domains),
        conflict_edges=frozenset(conflicts),
        transitions=_CANONICAL_TRANSITIONS + tuple(extra_transitions),
        num_hw_keys=TOTAL_HW_KEYS,
        reserved_keys=res_map,
        max_distinct_keys=max_distinct_keys,
        d2_views=d2_views,
        weights=weights,
        shared_program_key=shared_program_key,
        program_rotation_freq=1,
        organs_rs_service_key_map=explicit_arms,
        pinned_keys=effective_pins,
        respect_ci_pins=respect_ci_pins,
    )


# ---------------------------------------------------------------------------
# Cost Model & Validation
# ---------------------------------------------------------------------------


def _pair_weight_matrices(
    problem: PkuProblem,
) -> tuple[list[DomainSpec], dict[int, int], list[list[int]], list[list[int]], list[list[bool]]]:
    """Precompute dense N x N matrices for diff-key cost, same-key cost, and conflicts."""
    domains = list(problem.domains)
    n = len(domains)
    idx_of = {d.domain_id: i for i, d in enumerate(domains)}
    w_diff = [[0] * n for _ in range(n)]
    w_same = [[0] * n for _ in range(n)]
    conflict = [[False] * n for _ in range(n)]

    for u_id, v_id in problem.canonical_conflict_edges():
        if u_id in idx_of and v_id in idx_of:
            iu, iv = idx_of[u_id], idx_of[v_id]
            conflict[iu][iv] = True
            conflict[iv][iu] = True

    w = problem.weights
    for edge in problem.transitions:
        if edge.src not in idx_of or edge.dst not in idx_of or edge.src == edge.dst:
            continue
        iu, iv = idx_of[edge.src], idx_of[edge.dst]
        cost = w.wrpkru_cycle_cost * edge.frequency
        w_diff[iu][iv] += cost
        w_diff[iv][iu] += cost

    for i in range(n):
        du = domains[i]
        for j in range(i + 1, n):
            dv = domains[j]
            if conflict[i][j]:
                continue
            if du.is_program_row and dv.is_program_row:
                # Without D2 views, rotating two program rows on a shared key
                # incurs local TLB flush + PDE toggle penalty.
                c_tlb = (
                    0
                    if problem.d2_views
                    else w.tlb_flush_cycle_cost * problem.program_rotation_freq
                )
                w_same[i][j] = c_tlb
                w_same[j][i] = c_tlb
            elif not du.is_program_row and not dv.is_program_row:
                # Distinct BOOT services sharing a PKU key lose memory isolation
                # between each other -> shared-key organ risk penalty.
                c_risk = w.risk_penalty_weight * du.exposure * dv.exposure
                w_same[i][j] = c_risk
                w_same[j][i] = c_risk

    return domains, idx_of, w_diff, w_same, conflict


def _unary_cost(problem: PkuProblem, domain: DomainSpec, key: int) -> int:
    if problem.d2_views and domain.is_program_row and key == problem.shared_program_key:
        return problem.weights.d2_pcid_switch_cycles * problem.program_rotation_freq
    return 0


def evaluate_assignment(
    problem: PkuProblem,
    assignment: Mapping[int, int],
) -> CostBreakdown:
    """Evaluate exact objective cost and audit all constraints for an assignment."""
    domains = problem.domains
    idx_of = {d.domain_id: i for i, d in enumerate(domains)}

    missing = [d.domain_id for d in domains if d.domain_id not in assignment]
    if missing:
        raise ValueError(f"Assignment missing domains: {missing}")

    reserved_violations: list[tuple[int, int]] = []
    for d in domains:
        key = assignment[d.domain_id]
        allowed = problem.allowed_keys_for(d)
        if key not in allowed:
            reserved_violations.append((d.domain_id, key))

    conflicts = problem.canonical_conflict_edges()
    conflict_violations: list[tuple[int, int]] = []
    for u, v in sorted(conflicts):
        if u in assignment and v in assignment and assignment[u] == assignment[v]:
            conflict_violations.append((u, v))

    w = problem.weights
    wrpkru_transitions = 0
    wrpkru_cost = 0
    for edge in problem.transitions:
        if edge.src not in idx_of or edge.dst not in idx_of or edge.src == edge.dst:
            continue
        if assignment[edge.src] != assignment[edge.dst]:
            wrpkru_transitions += edge.frequency
            wrpkru_cost += w.wrpkru_cycle_cost * edge.frequency

    organ_risk_cost = 0
    shared_service_pairs = 0
    tlb_flush_cost = 0
    tlb_flush_events = 0
    for i, du in enumerate(domains):
        for dv in domains[i + 1 :]:
            if assignment[du.domain_id] != assignment[dv.domain_id]:
                continue
            pair = (
                (du.domain_id, dv.domain_id)
                if du.domain_id < dv.domain_id
                else (dv.domain_id, du.domain_id)
            )
            if pair in conflicts:
                continue
            if du.is_program_row and dv.is_program_row:
                if not problem.d2_views:
                    tlb_flush_events += problem.program_rotation_freq
                    tlb_flush_cost += w.tlb_flush_cycle_cost * problem.program_rotation_freq
            elif not du.is_program_row and not dv.is_program_row:
                shared_service_pairs += 1
                organ_risk_cost += w.risk_penalty_weight * du.exposure * dv.exposure

    d2_view_switch_cost = sum(
        _unary_cost(problem, d, assignment[d.domain_id]) for d in domains
    )
    total_cost = wrpkru_cost + organ_risk_cost + tlb_flush_cost + d2_view_switch_cost

    groups: dict[int, list[int]] = {}
    for d in domains:
        groups.setdefault(assignment[d.domain_id], []).append(d.domain_id)
    sorted_groups = {k: tuple(sorted(v)) for k, v in sorted(groups.items())}

    used_keys = set(assignment.values())
    unused_assignable = tuple(
        k for k in problem.assignable_boot_keys if k not in used_keys
    )
    total_hw_keys_used = len(used_keys | set(problem.reserved_keys))

    return CostBreakdown(
        total_cost=total_cost,
        wrpkru_cost=wrpkru_cost,
        wrpkru_transitions=wrpkru_transitions,
        organ_risk_cost=organ_risk_cost,
        shared_service_pairs=shared_service_pairs,
        tlb_flush_cost=tlb_flush_cost,
        tlb_flush_events=tlb_flush_events,
        d2_view_switch_cost=d2_view_switch_cost,
        distinct_domain_keys=len(used_keys),
        total_hw_keys_used=total_hw_keys_used,
        unused_assignable_keys=unused_assignable,
        conflict_violations=tuple(conflict_violations),
        reserved_key_violations=tuple(reserved_violations),
        key_groups=sorted_groups,
    )


def current_assignment(problem: PkuProblem) -> dict[int, int]:
    """Return the current hand-authored key assignment encoded on DomainSpecs."""
    out: dict[int, int] = {}
    for d in problem.domains:
        if d.current_key is None:
            raise ValueError(f"Domain {d.domain_id} ({d.name}) has no current_key")
        out[d.domain_id] = d.current_key
    return out


# ---------------------------------------------------------------------------
# Exact Solvers: Brute-Force Reference & Exact Branch-and-Bound
# ---------------------------------------------------------------------------


def _find_greedy_clique(n: int, conflict: list[list[bool]], allowed: list[list[int]]) -> list[int]:
    """Find a maximal conflict clique, prioritizing large degree & tight domains."""
    degrees = [sum(1 for j in range(n) if conflict[i][j]) for i in range(n)]
    order = sorted(range(n), key=lambda i: (-degrees[i], len(allowed[i]), i))
    best_clique: list[int] = []
    for seed in order[: min(n, 24)]:
        clique = [seed]
        candidates = [j for j in order if j != seed and conflict[seed][j]]
        for cand in candidates:
            if all(conflict[cand][member] for member in clique):
                clique.append(cand)
        if len(clique) > len(best_clique):
            best_clique = clique
    return best_clique


def _check_root_feasibility(
    domains: list[DomainSpec],
    allowed: list[list[int]],
    conflict: list[list[bool]],
    max_distinct_keys: int | None,
) -> int:
    """Detect immediate infeasibility from empty domains or oversized cliques."""
    n = len(domains)
    for i, keys in enumerate(allowed):
        if not keys:
            raise InfeasibleKeyAllocationError(
                f"Domain {domains[i].domain_id} ({domains[i].name}) has no allowed hardware PKU keys"
            )

    clique = _find_greedy_clique(n, conflict, allowed)
    union_keys: set[int] = set()
    for i in clique:
        union_keys.update(allowed[i])

    if len(clique) > len(union_keys):
        names = ", ".join(f"{domains[i].name}({domains[i].domain_id})" for i in clique)
        raise InfeasibleKeyAllocationError(
            f"Trust conflict clique K_{len(clique)} [{names}] exceeds "
            f"{len(union_keys)} available hardware PKU key(s) {sorted(union_keys)}"
        )

    if max_distinct_keys is not None and len(clique) > max_distinct_keys:
        names = ", ".join(f"{domains[i].name}({domains[i].domain_id})" for i in clique)
        raise InfeasibleKeyAllocationError(
            f"Trust conflict clique K_{len(clique)} [{names}] exceeds "
            f"max_distinct_keys={max_distinct_keys}"
        )

    return len(clique)


def solve_bruteforce(problem: PkuProblem) -> SolverResult:
    """Exact exhaustive enumeration over all valid assignments (reference oracle)."""
    t0 = time.perf_counter()
    domains, _, w_diff, w_same, conflict = _pair_weight_matrices(problem)
    n = len(domains)
    allowed = [list(problem.allowed_keys_for(d)) for d in domains]
    clique_lb = _check_root_feasibility(domains, allowed, conflict, problem.max_distinct_keys)

    if n == 0:
        bd = evaluate_assignment(problem, {})
        return SolverResult(
            assignment={},
            breakdown=bd,
            stats=SolverStats(0, 0, 1, 0, 0, 0, 0, 0.0, 0),
            algorithm="brute_force",
        )

    key_limit = problem.max_distinct_keys
    best_cost: int | None = None
    best_assign: list[int] | None = None
    leaves = 0
    nodes = 0
    assign = [-1] * n

    def dfs(pos: int, cur_cost: int) -> None:
        nonlocal best_cost, best_assign, leaves, nodes
        nodes += 1
        if pos == n:
            if key_limit is not None and len(set(assign)) > key_limit:
                return
            leaves += 1
            if best_cost is None or cur_cost < best_cost:
                best_cost = cur_cost
                best_assign = assign.copy()
            return

        du = domains[pos]
        for k in allowed[pos]:
            if any(conflict[pos][prev] and assign[prev] == k for prev in range(pos)):
                continue
            if key_limit is not None:
                used = set(assign[:pos])
                if k not in used and len(used) + 1 > key_limit:
                    continue
            delta = _unary_cost(problem, du, k)
            for prev in range(pos):
                delta += w_same[pos][prev] if assign[prev] == k else w_diff[pos][prev]
            assign[pos] = k
            dfs(pos + 1, cur_cost + delta)
        assign[pos] = -1

    dfs(0, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_assign is None or best_cost is None:
        raise InfeasibleKeyAllocationError(
            "No feasible PKU assignment satisfies trust conflicts and key budget"
        )

    mapping = {domains[i].domain_id: best_assign[i] for i in range(n)}
    breakdown = evaluate_assignment(problem, mapping)
    assert breakdown.total_cost == best_cost
    return SolverResult(
        assignment=mapping,
        breakdown=breakdown,
        stats=SolverStats(
            nodes_explored=nodes,
            nodes_pruned=0,
            leaf_evaluations=leaves,
            root_lower_bound=best_cost,
            proven_lower_bound=best_cost,
            best_cost=best_cost,
            optimality_gap=0,
            solve_time_ms=round(elapsed_ms, 3),
            clique_lower_bound=clique_lb,
        ),
        algorithm="brute_force",
    )


def _turan_min_same_pairs(count: int, buckets: int) -> int:
    """Minimum number of intra-bucket pairs when placing `count` items in <= `buckets`."""
    if buckets <= 0 or count <= buckets:
        return 0
    q, rem = divmod(count, buckets)
    return rem * (q + 1) * q // 2 + (buckets - rem) * q * (q - 1) // 2


def _relabel_for_current_alignment(
    problem: PkuProblem,
    assignment: dict[int, int],
    eq_classes: dict[int, tuple[int, ...]],
) -> dict[int, int]:
    """Losslessly relabel keys within each equivalence class to minimize churn vs current."""
    aligned = dict(assignment)
    domain_map = problem.domain_by_id
    for cls_keys in set(eq_classes.values()):
        if len(cls_keys) <= 1:
            continue
        cls_set = set(cls_keys)
        # Group domains assigned to keys in this equivalence class
        key_to_domains: dict[int, list[int]] = {}
        for d_id, k in assignment.items():
            if k in cls_set:
                key_to_domains.setdefault(k, []).append(d_id)
        if not key_to_domains:
            continue

        # Score each (cluster, target_key) by number of domains whose current_key == target_key
        clusters = sorted(key_to_domains.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        taken: set[int] = set()
        relabel: dict[int, int] = {}

        # First pass: exact best preference matching greedily by highest current-key overlap
        pairs: list[tuple[int, int, int]] = []
        for orig_k, d_ids in clusters:
            for target_k in cls_keys:
                hits = sum(
                    1 for d_id in d_ids if domain_map[d_id].current_key == target_k
                )
                if hits > 0:
                    pairs.append((-hits, target_k, orig_k))
        pairs.sort()
        for _, target_k, orig_k in pairs:
            if orig_k not in relabel and target_k not in taken:
                relabel[orig_k] = target_k
                taken.add(target_k)

        # Second pass: assign remaining clusters deterministically to smallest free keys
        remaining_keys = [k for k in sorted(cls_keys) if k not in taken]
        for orig_k, _ in clusters:
            if orig_k not in relabel:
                relabel[orig_k] = remaining_keys.pop(0)

        for d_id, k in assignment.items():
            if k in relabel:
                aligned[d_id] = relabel[k]

    return aligned


def solve_exact_bnb(problem: PkuProblem) -> SolverResult:
    """Solve to proven global optimality with symmetry-broken branch-and-bound.

    Exactness guarantees:
    1. Symmetry breaking is restricted strictly to key equivalence classes (keys
       with identical domain eligibility and identical unary costs across all
       domains) and adjacent domain twin groups (domains with identical
       conflict neighborhoods, allowed keys, and transition/risk weights).
    2. Lower bound at every node decomposes cleanly into three disjoint sets:
       - Realized cost over S x S + unary(S)
       - Exact best incremental choice over U: sum_{v in U} min_{k in D_v} g(v, k)
       - Base U x U pair floor + disjoint non-conflict-component Turán regret.
    """
    t0 = time.perf_counter()
    raw_domains, _, raw_w_diff, raw_w_same, raw_conflict = _pair_weight_matrices(problem)
    n = len(raw_domains)
    raw_allowed = [list(problem.allowed_keys_for(d)) for d in raw_domains]
    clique_lb = _check_root_feasibility(
        raw_domains, raw_allowed, raw_conflict, problem.max_distinct_keys
    )

    if n == 0:
        bd = evaluate_assignment(problem, {})
        return SolverResult(
            assignment={},
            breakdown=bd,
            stats=SolverStats(0, 0, 1, 0, 0, 0, 0, 0.0, 0),
        )

    # Identify variable order:
    # 1) Maximum conflict clique first (1 branch each under symmetry breaking!)
    # 2) Remaining variables grouped by twin signature, ordered by conflict degree & weight.
    clique = _find_greedy_clique(n, raw_conflict, raw_allowed)
    clique_set = set(clique)

    def twin_sig(i: int) -> tuple:
        d = raw_domains[i]
        return (
            tuple(raw_allowed[i]),
            tuple(_unary_cost(problem, d, k) for k in raw_allowed[i]),
            tuple(j for j in range(n) if j != i and raw_conflict[i][j]),
            tuple((j, raw_w_diff[i][j], raw_w_same[i][j]) for j in range(n) if j != i),
        )

    # Wait: only treat variables as twins if ALL cross-pairs within the twin group
    # have identical mutual w_diff/w_same/conflict (checked explicitly below).
    rem_indices = [i for i in range(n) if i not in clique_set]
    rem_indices.sort(
        key=lambda i: (
            -sum(1 for j in range(n) if raw_conflict[i][j]),
            -sum(raw_w_diff[i][j] + raw_w_same[i][j] for j in range(n)),
            len(raw_allowed[i]),
            i,
        )
    )
    # Group exact identical twins adjacently in rem_indices (e.g. program rows)
    ordered_rem: list[int] = []
    used_rem: set[int] = set()
    for i in rem_indices:
        if i in used_rem:
            continue
        ordered_rem.append(i)
        used_rem.add(i)
        for j in rem_indices:
            if j in used_rem:
                continue
            if (
                raw_allowed[i] == raw_allowed[j]
                and not raw_conflict[i][j]
                and all(
                    _unary_cost(problem, raw_domains[i], k)
                    == _unary_cost(problem, raw_domains[j], k)
                    for k in raw_allowed[i]
                )
                and all(
                    raw_conflict[i][w] == raw_conflict[j][w]
                    and raw_w_diff[i][w] == raw_w_diff[j][w]
                    and raw_w_same[i][w] == raw_w_same[j][w]
                    for w in range(n)
                    if w != i and w != j
                )
            ):
                ordered_rem.append(j)
                used_rem.add(j)

    perm = clique + ordered_rem
    domains = [raw_domains[p] for p in perm]
    allowed = [raw_allowed[p] for p in perm]
    w_diff = [[raw_w_diff[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    w_same = [[raw_w_same[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    conflict = [[raw_conflict[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    unary = [{k: _unary_cost(problem, domains[i], k) for k in allowed[i]} for i in range(n)]

    # Twin predecessor index: twin_prev[i] = i - 1 if i and i - 1 are exact twins.
    twin_prev = [-1] * n
    for i in range(1, n):
        if (
            allowed[i] == allowed[i - 1]
            and not conflict[i][i - 1]
            and unary[i] == unary[i - 1]
            and all(
                conflict[i][w] == conflict[i - 1][w]
                and w_diff[i][w] == w_diff[i - 1][w]
                and w_same[i][w] == w_same[i - 1][w]
                for w in range(n)
                if w != i and w != i - 1
            )
        ):
            twin_prev[i] = i - 1

    # Key equivalence classes: keys with identical eligibility & unary cost across ALL domains.
    all_keys = sorted({k for keys in allowed for k in keys})
    key_sigs: dict[int, tuple] = {}
    for k in all_keys:
        key_sigs[k] = tuple(
            (k in allowed[i], unary[i].get(k, None)) for i in range(n)
        )
    sig_to_keys: dict[tuple, list[int]] = {}
    for k in all_keys:
        sig_to_keys.setdefault(key_sigs[k], []).append(k)
    eq_classes: dict[int, tuple[int, ...]] = {
        k: tuple(sorted(sig_to_keys[key_sigs[k]])) for k in all_keys
    }

    # Precompute U-U base floor and pair regret deltas for admissible Turán bounds.
    pair_min = [[0] * n for _ in range(n)]
    pair_regret = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if conflict[i][j]:
                pair_min[i][j] = w_diff[i][j]
            else:
                m = w_diff[i][j] if w_diff[i][j] < w_same[i][j] else w_same[i][j]
                pair_min[i][j] = m
                reg = w_same[i][j] - m
                pair_regret[i][j] = reg if reg > 0 else 0

    # Disjoint compatibility groups for Turán forced-merge lower bound:
    # Connected components of the non-conflict graph on domains.
    comp_id = [-1] * n
    components: list[list[int]] = []
    for i in range(n):
        if comp_id[i] != -1:
            continue
        cid = len(components)
        stack = [i]
        comp_id[i] = cid
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in range(n):
                if comp_id[nxt] == -1 and not conflict[cur][nxt]:
                    comp_id[nxt] = cid
                    stack.append(nxt)
        components.append(sorted(comp))

    conflict_nbrs = [tuple(j for j in range(n) if conflict[i][j]) for i in range(n)]
    key_limit = problem.max_distinct_keys

    # Fast feasible primal warm-start: evaluate current mapping if feasible, plus greedy.
    best_cost: int | None = None
    best_assign: list[int] | None = None
    incumbent_evals = 0

    try:
        cur_map = current_assignment(problem)
        cur_bd = evaluate_assignment(problem, cur_map)
        if cur_bd.is_feasible and (
            key_limit is None or cur_bd.distinct_domain_keys <= key_limit
        ):
            best_cost = cur_bd.total_cost
            best_assign = [cur_map[d.domain_id] for d in domains]
            incumbent_evals += 1
    except ValueError:
        pass

    # Also run a quick greedy pass in our ordered space to sharpen warm-start upper bound.
    def try_greedy() -> None:
        nonlocal best_cost, best_assign, incumbent_evals
        g_assign = [-1] * n
        g_used: set[int] = set()
        g_cost = 0
        for i in range(n):
            best_k = None
            best_delta = None
            for k in allowed[i]:
                if any(g_assign[nb] == k for nb in conflict_nbrs[i] if nb < i):
                    continue
                if key_limit is not None and k not in g_used and len(g_used) + 1 > key_limit:
                    continue
                delta = unary[i][k]
                for prev in range(i):
                    delta += w_same[i][prev] if g_assign[prev] == k else w_diff[i][prev]
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best_k = k
            if best_k is None or best_delta is None:
                return
            g_assign[i] = best_k
            g_used.add(best_k)
            g_cost += best_delta
        if best_cost is None or g_cost < best_cost:
            best_cost = g_cost
            best_assign = g_assign
            incumbent_evals += 1

    try_greedy()

    assign = [-1] * n
    used_key_counts: dict[int, int] = {}
    nodes_explored = 0
    nodes_pruned = 0
    leaf_evaluations = incumbent_evals
    root_lb = 0

    def compute_lower_bound(pos: int, realized_cost: int) -> int | None:
        """Compute admissible lower bound at depth `pos`, or None if infeasible."""
        if pos == n:
            return realized_cost

        used_keys = {k for k, cnt in used_key_counts.items() if cnt > 0}
        rem_new_keys = (
            (key_limit - len(used_keys)) if key_limit is not None else len(all_keys)
        )
        if rem_new_keys < 0:
            return None

        # 1) Feasible domains D_v for all v >= pos and exact S-U + unary(U) minimum.
        feasible_domains: dict[int, list[int]] = {}
        su_and_unary_lb = 0
        for v in range(pos, n):
            blocked = {assign[nb] for nb in conflict_nbrs[v] if nb < pos}
            dv = [
                k
                for k in allowed[v]
                if k not in blocked and (k in used_keys or rem_new_keys > 0)
            ]
            if not dv:
                return None
            # Enforce twin ordering constraint into feasible domain if twin_prev is assigned
            if twin_prev[v] != -1 and twin_prev[v] < pos:
                min_k = assign[twin_prev[v]]
                dv = [k for k in dv if k >= min_k]
                if not dv:
                    return None
            feasible_domains[v] = dv

            best_g = None
            for k in dv:
                g = unary[v][k]
                for u in range(pos):
                    g += w_same[u][v] if assign[u] == k else w_diff[u][v]
                if best_g is None or g < best_g:
                    best_g = g
            su_and_unary_lb += best_g  # type: ignore[operator]

        # 2) U x U base lower bound
        uu_base_lb = 0
        for i in range(pos, n):
            di_set = set(feasible_domains[i])
            for j in range(i + 1, n):
                if conflict[i][j] or di_set.isdisjoint(feasible_domains[j]):
                    uu_base_lb += w_diff[i][j]
                else:
                    uu_base_lb += pair_min[i][j]

        # 3) Disjoint-component Turán forced-merge regret bound + global Turán bound
        comp_turan_lb = 0
        for comp in components:
            u_comp = [v for v in comp if v >= pos]
            if len(u_comp) <= 1:
                continue
            union_d: set[int] = set()
            for v in u_comp:
                union_d.update(feasible_domains[v])
            max_bins = min(len(union_d), len(union_d & used_keys) + rem_new_keys)
            if max_bins == 0:
                return None
            p_min = _turan_min_same_pairs(len(u_comp), max_bins)
            if p_min == 0:
                continue
            deltas: list[int] = []
            for idx_a, a in enumerate(u_comp):
                da_set = set(feasible_domains[a])
                for b in u_comp[idx_a + 1 :]:
                    if not conflict[a][b] and not da_set.isdisjoint(feasible_domains[b]):
                        deltas.append(pair_regret[a][b])
            if len(deltas) < p_min:
                return None
            deltas.sort()
            comp_turan_lb += sum(deltas[:p_min])

        # Global U Turán bound (handles limited global key budget across components)
        global_turan_lb = 0
        u_count = n - pos
        if u_count > 1:
            global_union: set[int] = set()
            for v in range(pos, n):
                global_union.update(feasible_domains[v])
            max_global_bins = min(
                len(global_union), len(global_union & used_keys) + rem_new_keys
            )
            if max_global_bins == 0:
                return None
            p_min_g = _turan_min_same_pairs(u_count, max_global_bins)
            if p_min_g > 0:
                g_deltas: list[int] = []
                for a in range(pos, n):
                    da_set = set(feasible_domains[a])
                    for b in range(a + 1, n):
                        if not conflict[a][b] and not da_set.isdisjoint(
                            feasible_domains[b]
                        ):
                            g_deltas.append(pair_regret[a][b])
                if len(g_deltas) < p_min_g:
                    return None
                g_deltas.sort()
                global_turan_lb = sum(g_deltas[:p_min_g])

        turan_lb = comp_turan_lb if comp_turan_lb > global_turan_lb else global_turan_lb
        return realized_cost + su_and_unary_lb + uu_base_lb + turan_lb

    root_res = compute_lower_bound(0, 0)
    if root_res is None:
        raise InfeasibleKeyAllocationError(
            "No feasible PKU assignment satisfies trust conflicts and key budget"
        )
    root_lb = root_res

    def dfs(pos: int, realized_cost: int) -> None:
        nonlocal nodes_explored, nodes_pruned, leaf_evaluations, best_cost, best_assign
        nodes_explored += 1

        if pos == n:
            leaf_evaluations += 1
            if best_cost is None or realized_cost < best_cost:
                best_cost = realized_cost
                best_assign = assign.copy()
            return

        lb = compute_lower_bound(pos, realized_cost)
        if lb is None or (best_cost is not None and lb >= best_cost):
            nodes_pruned += 1
            return

        blocked = {assign[nb] for nb in conflict_nbrs[pos] if nb < pos}
        used_keys = {k for k, cnt in used_key_counts.items() if cnt > 0}
        rem_new_keys = (
            (key_limit - len(used_keys)) if key_limit is not None else len(all_keys)
        )

        # Symmetry breaking within each key equivalence class:
        # allow already-used keys + at most the smallest unused key per class.
        first_unused_in_class: dict[tuple[int, ...], int | None] = {}
        candidates: list[tuple[int, int]] = []
        min_twin_key = assign[twin_prev[pos]] if twin_prev[pos] != -1 else -1

        for k in allowed[pos]:
            if k in blocked or k < min_twin_key:
                continue
            if k not in used_keys:
                if rem_new_keys <= 0:
                    continue
                cls = eq_classes[k]
                if cls not in first_unused_in_class:
                    first_unused = next((ck for ck in cls if ck not in used_keys), None)
                    first_unused_in_class[cls] = first_unused
                if k != first_unused_in_class[cls]:
                    continue

            delta = unary[pos][k]
            for prev in range(pos):
                delta += w_same[pos][prev] if assign[prev] == k else w_diff[pos][prev]
            candidates.append((delta, k))

        # Value ordering: lowest incremental cost first
        candidates.sort()

        for delta, k in candidates:
            if best_cost is not None and realized_cost + delta >= best_cost:
                # Note: incremental realized cost could still be lower than LB if future
                # terms are non-negative (all weights >= 0, so realized_cost + delta <= full cost)
                nodes_pruned += 1
                continue
            assign[pos] = k
            used_key_counts[k] = used_key_counts.get(k, 0) + 1
            dfs(pos + 1, realized_cost + delta)
            used_key_counts[k] -= 1
        assign[pos] = -1

    dfs(0, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if best_assign is None or best_cost is None:
        raise InfeasibleKeyAllocationError(
            "No feasible PKU assignment satisfies trust conflicts and key budget"
        )

    raw_mapping = {domains[i].domain_id: best_assign[i] for i in range(n)}
    # Relabel keys inside equivalence classes to stay maximally close to current_key
    final_mapping = _relabel_for_current_alignment(problem, raw_mapping, eq_classes)
    breakdown = evaluate_assignment(problem, final_mapping)
    assert breakdown.total_cost == best_cost, (
        f"Relabeled cost {breakdown.total_cost} != B&B optimum {best_cost}"
    )

    return SolverResult(
        assignment=final_mapping,
        breakdown=breakdown,
        stats=SolverStats(
            nodes_explored=nodes_explored,
            nodes_pruned=nodes_pruned,
            leaf_evaluations=leaf_evaluations,
            root_lower_bound=root_lb,
            proven_lower_bound=best_cost,
            best_cost=best_cost,
            optimality_gap=0,
            solve_time_ms=round(elapsed_ms, 3),
            clique_lower_bound=clique_lb,
        ),
        algorithm="exact_branch_and_bound",
    )


# ---------------------------------------------------------------------------
# D2 PCID Permission Views Savings Analysis
# ---------------------------------------------------------------------------


def _find_zero_cost_isolation_moves(
    problem: PkuProblem,
    cur_map: Mapping[int, int],
    cur_bd: CostBreakdown,
) -> tuple[tuple[int, int, int, int], ...]:
    """Detect non-increasing-cost isolation moves onto unused assignable keys.

    Checks whether any subset of unpinned BOOT domains currently sharing a key
    could move onto an unused assignable key with `delta_total <= 0` and strictly
    fewer shared service pairs.
    """
    free_keys = cur_bd.unused_assignable_keys
    if not free_keys:
        return ()

    target_key = free_keys[0]
    movable_by_key: dict[int, list[DomainSpec]] = {}
    for d in problem.domains:
        if d.is_program_row or d.domain_id >= 50:
            continue
        if d.allowed_keys is not None and len(d.allowed_keys) <= 1:
            continue
        if target_key not in problem.allowed_keys_for(d):
            continue
        k = cur_map[d.domain_id]
        if len([m for m in cur_bd.key_groups.get(k, ()) if m < 41 or m >= 50]) >= 2:
            movable_by_key.setdefault(k, []).append(d)

    moves: list[tuple[int, int, int, int]] = []
    for src_key, group in sorted(movable_by_key.items()):
        # Group sizes inside one organ are tiny (<= 5); inspect all non-empty subsets.
        m = len(group)
        for mask in range(1, 1 << m):
            subset = [group[i] for i in range(m) if mask & (1 << i)]
            # Don't move the entire group together onto target_key (no isolation gained).
            total_on_src = sum(
                1
                for dom_id in cur_bd.key_groups.get(src_key, ())
                if not problem.domain_by_id[dom_id].is_program_row
            )
            if len(subset) >= total_on_src:
                continue
            cand = dict(cur_map)
            for d in subset:
                cand[d.domain_id] = target_key
            cand_bd = evaluate_assignment(problem, cand)
            if (
                cand_bd.is_feasible
                and cand_bd.total_cost <= cur_bd.total_cost
                and cand_bd.shared_service_pairs < cur_bd.shared_service_pairs
            ):
                risk_saved = cur_bd.organ_risk_cost - cand_bd.organ_risk_cost
                moves.append((subset[0].domain_id, src_key, target_key, risk_saved))
                break
    return tuple(moves)


def verify_organs_rs(
    repo_root: Path | None = None,
    *,
    program_rows: int = 4,
    d2_views: bool = False,
    reserved_keys: Mapping[int, str] | None = None,
    max_distinct_keys: int | None = None,
    weights: CostWeights | None = None,
    pinned_keys: Mapping[int, int] | None = None,
    respect_ci_pins: bool = True,
    problem: PkuProblem | None = None,
    solve_res: SolverResult | None = None,
) -> OrgansVerificationResult:
    """Audit `crates/sex-pdx/src/organs.rs` against the CI-pinned exact optimum."""
    root = repo_root if repo_root is not None else default_repo_root()
    organs_path = root / "crates" / "sex-pdx" / "src" / "organs.rs"
    if not organs_path.is_file():
        raise FileNotFoundError(f"Missing organs.rs at {organs_path}")

    prob = (
        problem
        if problem is not None
        else build_sexos_problem(
            root,
            program_rows=program_rows,
            d2_views=d2_views,
            reserved_keys=reserved_keys,
            max_distinct_keys=max_distinct_keys,
            weights=weights,
            pinned_keys=pinned_keys,
            respect_ci_pins=respect_ci_pins,
        )
    )
    cur_map = current_assignment(prob)
    cur_bd = evaluate_assignment(prob, cur_map)
    opt = solve_res if solve_res is not None else solve_exact_bnb(prob)
    zero_cost_moves = _find_zero_cost_isolation_moves(prob, cur_map, cur_bd)

    reasons: list[str] = []
    if cur_bd.conflict_violations:
        reasons.append(f"trust-conflict violations: {list(cur_bd.conflict_violations)}")
    if cur_bd.reserved_key_violations:
        reasons.append(f"reserved-key violations: {list(cur_bd.reserved_key_violations)}")

    _, record_key, shared_program_key = parse_organs_rs(organs_path)
    if record_key != 10:
        reasons.append(f"RECORD_KEY must remain 10, found {record_key}")
    if shared_program_key != 8:
        reasons.append(f"SHARED_PROGRAM_KEY must remain 8, found {shared_program_key}")

    if cur_bd.total_cost > opt.breakdown.total_cost:
        diffs = [
            f"PD {d.domain_id}({d.name}): {cur_map[d.domain_id]}->{opt.assignment[d.domain_id]}"
            for d in prob.domains
            if cur_map[d.domain_id] != opt.assignment[d.domain_id]
        ]
        reasons.append(
            f"suboptimal vs CI-pinned exact optimum: current cost {cur_bd.total_cost} > "
            f"optimal {opt.breakdown.total_cost} (delta={cur_bd.total_cost - opt.breakdown.total_cost} "
            f"cycles-eq; recommended updates: {', '.join(diffs)})"
        )
    elif cur_bd.is_feasible and zero_cost_moves:
        move_desc = ", ".join(
            f"PD {d_id}: {src}->{dst} (risk_saved={rs})"
            for d_id, src, dst, rs in zero_cost_moves
        )
        reasons.append(
            f"unused zero-cost isolation improvement available: {move_desc}"
        )

    return OrgansVerificationResult(
        passed=not reasons,
        reasons=tuple(reasons),
        current_breakdown=cur_bd,
        optimal_result=opt,
        zero_cost_isolation_moves=zero_cost_moves,
    )


def analyze_d2_views(
    repo_root: Path | None = None,
    *,
    program_rows: int = 4,
    reserved_keys: Mapping[int, str] | None = None,
    max_distinct_keys: int | None = None,
    weights: CostWeights | None = None,
    pinned_keys: Mapping[int, int] | None = None,
    respect_ci_pins: bool = False,
) -> D2ViewsComparison:
    """Predict exact WRPKRU and TLB flush savings once D2 PCID views are enabled."""
    legacy_problem = build_sexos_problem(
        repo_root,
        program_rows=program_rows,
        d2_views=False,
        reserved_keys=None,
        max_distinct_keys=max_distinct_keys,
        weights=weights,
        pinned_keys=None,
        respect_ci_pins=False,
    )
    pre_problem = build_sexos_problem(
        repo_root,
        program_rows=program_rows,
        d2_views=False,
        reserved_keys=reserved_keys,
        max_distinct_keys=max_distinct_keys,
        weights=weights,
        pinned_keys=pinned_keys,
        respect_ci_pins=respect_ci_pins,
    )
    post_problem = build_sexos_problem(
        repo_root,
        program_rows=program_rows,
        d2_views=True,
        reserved_keys=reserved_keys,
        max_distinct_keys=max_distinct_keys,
        weights=weights,
        pinned_keys=pinned_keys,
        respect_ci_pins=respect_ci_pins,
    )

    # Legacy pre-D2 layout (ARCHITECTURE.md §2 prose):
    # program rows 0..1 on key 5, row 2 on key 6, rows 3+ on key 8;
    # BOOT services per organs.rs.
    legacy_map = current_assignment(legacy_problem)
    prog_domains = [d for d in legacy_problem.domains if d.is_program_row]
    for idx, pd in enumerate(prog_domains):
        if idx in (0, 1) and 5 in legacy_problem.assignable_boot_keys:
            legacy_map[pd.domain_id] = 5
        elif idx == 2 and 6 in legacy_problem.assignable_boot_keys:
            legacy_map[pd.domain_id] = 6
        else:
            legacy_map[pd.domain_id] = legacy_problem.shared_program_key

    legacy_bd = evaluate_assignment(legacy_problem, legacy_map)
    current_d2_bd = evaluate_assignment(post_problem, current_assignment(post_problem))

    pre_opt = solve_exact_bnb(pre_problem)
    post_opt = solve_exact_bnb(post_problem)

    pre_boot_keys = {
        pre_opt.assignment[d.domain_id]
        for d in pre_problem.domains
        if not d.is_program_row
    }
    post_boot_keys = {
        post_opt.assignment[d.domain_id]
        for d in post_problem.domains
        if not d.is_program_row
    }
    reclaimed = tuple(sorted(post_boot_keys - pre_boot_keys))

    return D2ViewsComparison(
        program_rows=program_rows,
        legacy_pre_d2_cost=legacy_bd,
        current_d2_cost=current_d2_bd,
        pre_d2_optimal=pre_opt,
        post_d2_optimal=post_opt,
        tlb_flushes_saved_vs_legacy=(
            legacy_bd.tlb_flush_events - post_opt.breakdown.tlb_flush_events
        ),
        tlb_cycles_saved_vs_legacy=(
            legacy_bd.tlb_flush_cost - post_opt.breakdown.tlb_flush_cost
        ),
        wrpkru_transitions_saved_vs_current=(
            current_d2_bd.wrpkru_transitions - post_opt.breakdown.wrpkru_transitions
        ),
        wrpkru_cycles_saved_vs_current=(
            current_d2_bd.wrpkru_cost - post_opt.breakdown.wrpkru_cost
        ),
        risk_cycles_saved_vs_current=(
            current_d2_bd.organ_risk_cost - post_opt.breakdown.organ_risk_cost
        ),
        total_cycles_saved_vs_legacy=(
            legacy_bd.total_cost - post_opt.breakdown.total_cost
        ),
        total_cycles_saved_vs_current=(
            current_d2_bd.total_cost - post_opt.breakdown.total_cost
        ),
        reclaimed_keys_for_services=reclaimed,
        sys_gate_frame_key_free=(5 not in {
            post_opt.assignment[d.domain_id]
            for d in post_problem.domains
            if d.is_program_row
        }),
    )


# ---------------------------------------------------------------------------
# Emitters (Text Audit, Proof Report, JSON, Rust)
# ---------------------------------------------------------------------------


def emit_rust_snippet(problem: PkuProblem, result: SolverResult) -> str:
    """Emit a Rust `const fn service_key(domain: u8) -> u8` snippet for organs.rs."""
    boot_domains = [d for d in problem.domains if not d.is_program_row]
    lines: list[str] = [
        "// Generated by scripts/pku_boot_solver.py (exact branch-and-bound PKU solver)",
        f"// Proven optimum: cost={result.breakdown.total_cost} "
        f"(wrpkru={result.breakdown.wrpkru_cost}, risk={result.breakdown.organ_risk_cost}, "
        f"tlb={result.breakdown.tlb_flush_cost}, d2_views={problem.d2_views})",
        f"// Proof stats: nodes_explored={result.stats.nodes_explored}, "
        f"pruned={result.stats.nodes_pruned}, "
        f"lower_bound={result.stats.proven_lower_bound} == best_cost={result.stats.best_cost}",
        "",
        "/// Key for a BOOT service, by its fixed domain ID.",
        "pub const fn service_key(domain: u8) -> u8 {",
        "    match domain {",
    ]
    for d in boot_domains:
        key = result.assignment[d.domain_id]
        if key != d.domain_id or d.domain_id >= 50:
            lines.append(
                f"        {d.domain_id} => {key}, // {d.organ}: {d.name} ({d.role})"
            )
    lines.extend(
        [
            "        other => other,",
            "    }",
            "}",
            "",
        ]
    )
    record_key = next(
        (k for k, name in problem.reserved_keys.items() if "RECORD" in name.upper()),
        10,
    )
    lines.append(f"pub const RECORD_KEY: u8 = {record_key};")
    lines.append(f"pub const SHARED_PROGRAM_KEY: u8 = {problem.shared_program_key};")

    prog_domains = [d for d in problem.domains if d.is_program_row]
    if prog_domains and any(
        result.assignment[d.domain_id] != problem.shared_program_key for d in prog_domains
    ):
        lines.append("pub const fn program_key(ordinal: u8) -> u8 {")
        lines.append("    match ordinal {")
        for idx, d in enumerate(prog_domains):
            k = result.assignment[d.domain_id]
            if k != problem.shared_program_key:
                lines.append(f"        {idx} => {k}, // {d.name}")
        lines.append("        _ => SHARED_PROGRAM_KEY,")
        lines.append("    }")
        lines.append("}")
    else:
        lines.append(
            "pub const fn program_key(_ordinal: u8) -> u8 { SHARED_PROGRAM_KEY }"
        )
    return "\n".join(lines)


def _breakdown_to_dict(bd: CostBreakdown) -> dict:
    return {
        "total_cost": bd.total_cost,
        "wrpkru_cost": bd.wrpkru_cost,
        "wrpkru_transitions": bd.wrpkru_transitions,
        "organ_risk_cost": bd.organ_risk_cost,
        "shared_service_pairs": bd.shared_service_pairs,
        "tlb_flush_cost": bd.tlb_flush_cost,
        "tlb_flush_events": bd.tlb_flush_events,
        "d2_view_switch_cost": bd.d2_view_switch_cost,
        "distinct_domain_keys": bd.distinct_domain_keys,
        "total_hw_keys_used": bd.total_hw_keys_used,
        "unused_assignable_keys": list(bd.unused_assignable_keys),
        "is_feasible": bd.is_feasible,
        "conflict_violations": [list(p) for p in bd.conflict_violations],
        "reserved_key_violations": [list(p) for p in bd.reserved_key_violations],
        "key_groups": {str(k): list(v) for k, v in bd.key_groups.items()},
    }


def emit_json_report(
    problem: PkuProblem,
    *,
    audit_bd: CostBreakdown | None = None,
    solve_res: SolverResult | None = None,
    d2_cmp: D2ViewsComparison | None = None,
    verify_res: OrgansVerificationResult | None = None,
) -> str:
    payload: dict = {
        "model": {
            "num_hw_keys": problem.num_hw_keys,
            "reserved_keys": {str(k): v for k, v in sorted(problem.reserved_keys.items())},
            "assignable_boot_keys": list(problem.assignable_boot_keys),
            "domain_count": len(problem.domains),
            "boot_domain_count": sum(1 for d in problem.domains if not d.is_program_row),
            "program_row_count": sum(1 for d in problem.domains if d.is_program_row),
            "conflict_edge_count": len(problem.canonical_conflict_edges()),
            "d2_views": problem.d2_views,
            "respect_ci_pins": problem.respect_ci_pins,
            "pinned_keys": {str(k): v for k, v in sorted(problem.pinned_keys.items())},
            "weights": {
                "wrpkru_cycle_cost": problem.weights.wrpkru_cycle_cost,
                "risk_penalty_weight": problem.weights.risk_penalty_weight,
                "tlb_flush_cycle_cost": problem.weights.tlb_flush_cycle_cost,
                "d2_pcid_switch_cycles": problem.weights.d2_pcid_switch_cycles,
            },
        }
    }
    if audit_bd is not None:
        cur = current_assignment(problem)
        payload["current_audit"] = {
            "assignment": {str(k): v for k, v in sorted(cur.items())},
            "breakdown": _breakdown_to_dict(audit_bd),
        }
    if solve_res is not None:
        payload["optimal_solution"] = {
            "algorithm": solve_res.algorithm,
            "assignment": {str(k): v for k, v in sorted(solve_res.assignment.items())},
            "domains": [
                {
                    "domain_id": d.domain_id,
                    "name": d.name,
                    "organ": d.organ,
                    "current_key": d.current_key,
                    "optimal_key": solve_res.assignment[d.domain_id],
                }
                for d in problem.domains
            ],
            "breakdown": _breakdown_to_dict(solve_res.breakdown),
            "proof_stats": {
                "nodes_explored": solve_res.stats.nodes_explored,
                "nodes_pruned": solve_res.stats.nodes_pruned,
                "leaf_evaluations": solve_res.stats.leaf_evaluations,
                "clique_lower_bound": solve_res.stats.clique_lower_bound,
                "root_lower_bound": solve_res.stats.root_lower_bound,
                "proven_lower_bound": solve_res.stats.proven_lower_bound,
                "best_cost": solve_res.stats.best_cost,
                "optimality_gap": solve_res.stats.optimality_gap,
                "solve_time_ms": solve_res.stats.solve_time_ms,
            },
        }
        base_bd = audit_bd
        if base_bd is None:
            try:
                base_bd = evaluate_assignment(problem, current_assignment(problem))
            except ValueError:
                base_bd = None
        if base_bd is not None:
            payload["delta_vs_current"] = {
                "total_cost_delta": solve_res.breakdown.total_cost - base_bd.total_cost,
                "wrpkru_cost_delta": solve_res.breakdown.wrpkru_cost - base_bd.wrpkru_cost,
                "organ_risk_delta": (
                    solve_res.breakdown.organ_risk_cost - base_bd.organ_risk_cost
                ),
                "tlb_flush_delta": (
                    solve_res.breakdown.tlb_flush_cost - base_bd.tlb_flush_cost
                ),
            }
    if d2_cmp is not None:
        payload["d2_views_savings"] = {
            "program_rows": d2_cmp.program_rows,
            "legacy_pre_d2_cost": _breakdown_to_dict(d2_cmp.legacy_pre_d2_cost),
            "current_d2_cost": _breakdown_to_dict(d2_cmp.current_d2_cost),
            "pre_d2_optimal_cost": _breakdown_to_dict(d2_cmp.pre_d2_optimal.breakdown),
            "post_d2_optimal_cost": _breakdown_to_dict(d2_cmp.post_d2_optimal.breakdown),
            "tlb_flushes_saved_vs_legacy": d2_cmp.tlb_flushes_saved_vs_legacy,
            "tlb_cycles_saved_vs_legacy": d2_cmp.tlb_cycles_saved_vs_legacy,
            "wrpkru_transitions_saved_vs_current": d2_cmp.wrpkru_transitions_saved_vs_current,
            "wrpkru_cycles_saved_vs_current": d2_cmp.wrpkru_cycles_saved_vs_current,
            "risk_cycles_saved_vs_current": d2_cmp.risk_cycles_saved_vs_current,
            "total_cycles_saved_vs_legacy": d2_cmp.total_cycles_saved_vs_legacy,
            "total_cycles_saved_vs_current": d2_cmp.total_cycles_saved_vs_current,
            "reclaimed_keys_for_services": list(d2_cmp.reclaimed_keys_for_services),
            "sys_gate_frame_key_free": d2_cmp.sys_gate_frame_key_free,
        }
    if verify_res is not None:
        payload["verify_organs"] = {
            "passed": verify_res.passed,
            "reasons": list(verify_res.reasons),
            "current_total_cost": verify_res.current_breakdown.total_cost,
            "optimal_total_cost": verify_res.optimal_result.breakdown.total_cost,
            "zero_cost_isolation_moves": [
                {"domain_id": d_id, "from_key": src, "to_key": dst, "risk_saved": rs}
                for d_id, src, dst, rs in verify_res.zero_cost_isolation_moves
            ],
        }
    return json.dumps(payload, indent=2)


def _format_assignment_table(
    problem: PkuProblem,
    assignment: Mapping[int, int],
    compare_to: Mapping[int, int] | None = None,
) -> list[str]:
    lines = [
        f"  {'PD':>4}  {'Domain':<16}  {'Organ':<16}  {'Key':>4}  {'Delta'}"
        if compare_to is not None
        else f"  {'PD':>4}  {'Domain':<16}  {'Organ':<16}  {'Key':>4}",
        "  " + "-" * (56 if compare_to is not None else 47),
    ]
    for d in problem.domains:
        k = assignment[d.domain_id]
        if compare_to is not None:
            prev = compare_to[d.domain_id]
            delta = f"{prev} -> {k}" if prev != k else "unchanged"
            lines.append(
                f"  {d.domain_id:>4}  {d.name:<16}  {d.organ:<16}  {k:>4}  {delta}"
            )
        else:
            lines.append(f"  {d.domain_id:>4}  {d.name:<16}  {d.organ:<16}  {k:>4}")
    return lines


def format_text_report(
    problem: PkuProblem,
    *,
    audit_bd: CostBreakdown | None = None,
    solve_res: SolverResult | None = None,
    d2_cmp: D2ViewsComparison | None = None,
    verify_res: OrgansVerificationResult | None = None,
) -> str:
    lines: list[str] = []
    boot_cnt = sum(1 for d in problem.domains if not d.is_program_row)
    prog_cnt = sum(1 for d in problem.domains if d.is_program_row)
    res_str = ", ".join(f"{k}:{v}" for k, v in sorted(problem.reserved_keys.items()))
    lines.append(
        f"=== SexOS PKU Boot Combinatorial Solver ({boot_cnt} BOOT domains + "
        f"{prog_cnt} program rows, {problem.num_hw_keys} HW keys) ==="
    )
    lines.append(
        f"Reserved keys: [{res_str}] | Assignable BOOT keys: {list(problem.assignable_boot_keys)} | "
        f"D2 views: {'ON' if problem.d2_views else 'OFF'}"
    )
    if problem.pinned_keys:
        pin_str = ", ".join(
            f"{d_id}={k}" for d_id, k in sorted(problem.pinned_keys.items())
        )
        mode = "CI-pins + explicit" if problem.respect_ci_pins else "explicit"
        lines.append(f"Pinned domains ({mode}): [{pin_str}]")
    if problem.organs_rs_service_key_map:
        missing_opt = [
            d.domain_id
            for d in problem.domains
            if not d.is_program_row and d.domain_id >= 50 and d.domain_id not in problem.organs_rs_service_key_map
        ]
        if missing_opt:
            lines.append(
                f"Note: organs.rs service_key() omits PDs {missing_opt} "
                "(spawned via separate *_KEY constants in init.rs)."
            )

    if audit_bd is not None:
        cur = current_assignment(problem)
        lines.append("")
        lines.append("[Current Hand-Authored Assignment Audit (organs.rs + init.rs)]")
        lines.append(
            f"  Feasible: {audit_bd.is_feasible} | "
            f"Distinct domain keys: {audit_bd.distinct_domain_keys}/{problem.num_hw_keys} | "
            f"Unused assignable keys: {list(audit_bd.unused_assignable_keys)}"
        )
        lines.append(
            f"  Total cost: {audit_bd.total_cost} cycles-eq "
            f"[WRPKRU={audit_bd.wrpkru_cost} ({audit_bd.wrpkru_transitions} transitions), "
            f"OrganRisk={audit_bd.organ_risk_cost} ({audit_bd.shared_service_pairs} shared pairs), "
            f"TLBFlush={audit_bd.tlb_flush_cost} ({audit_bd.tlb_flush_events} flushes), "
            f"D2ViewSwitch={audit_bd.d2_view_switch_cost}]"
        )
        if audit_bd.conflict_violations or audit_bd.reserved_key_violations:
            lines.append(
                f"  Violations: conflicts={list(audit_bd.conflict_violations)} "
                f"reserved={list(audit_bd.reserved_key_violations)}"
            )
        lines.extend(_format_assignment_table(problem, cur))

    if solve_res is not None:
        bd = solve_res.breakdown
        st = solve_res.stats
        try:
            cur_map: Mapping[int, int] | None = current_assignment(problem)
            cur_bd: CostBreakdown | None = (
                audit_bd
                if audit_bd is not None
                else evaluate_assignment(problem, cur_map)
            )
        except ValueError:
            cur_map = None
            cur_bd = None

        lines.append("")
        lines.append(f"[Exact Optimal Solution ({solve_res.algorithm})]")
        lines.append(
            f"  Optimality proof: nodes_explored={st.nodes_explored}, "
            f"nodes_pruned={st.nodes_pruned}, leaf_evals={st.leaf_evaluations}, "
            f"clique_lb=K_{st.clique_lower_bound}, root_lb={st.root_lower_bound}, "
            f"proven_lb={st.proven_lower_bound} == best_cost={st.best_cost} "
            f"(gap={st.optimality_gap}, time={st.solve_time_ms:.2f} ms)"
        )
        lines.append(
            f"  Total cost: {bd.total_cost} cycles-eq "
            f"[WRPKRU={bd.wrpkru_cost} ({bd.wrpkru_transitions} transitions), "
            f"OrganRisk={bd.organ_risk_cost} ({bd.shared_service_pairs} shared pairs), "
            f"TLBFlush={bd.tlb_flush_cost} ({bd.tlb_flush_events} flushes), "
            f"D2ViewSwitch={bd.d2_view_switch_cost}]"
        )
        lines.append(
            f"  Distinct domain keys: {bd.distinct_domain_keys}/{problem.num_hw_keys} | "
            f"Unused assignable keys: {list(bd.unused_assignable_keys)}"
        )
        if cur_bd is not None:
            saved = cur_bd.total_cost - bd.total_cost
            pct = (100.0 * saved / cur_bd.total_cost) if cur_bd.total_cost else 0.0
            lines.append(
                f"  Delta vs. current hand-assigned: {saved:+d} cost saved ({pct:.1f}% reduction) "
                f"[WRPKRU_saved={cur_bd.wrpkru_cost - bd.wrpkru_cost:+d}, "
                f"Risk_saved={cur_bd.organ_risk_cost - bd.organ_risk_cost:+d}, "
                f"TLB_saved={cur_bd.tlb_flush_cost - bd.tlb_flush_cost:+d}]"
            )
        lines.extend(_format_assignment_table(problem, solve_res.assignment, compare_to=cur_map))

    if d2_cmp is not None:
        lines.append("")
        lines.append(
            f"[D2 PCID Permission Views Prediction ({d2_cmp.program_rows} active program rows)]"
        )
        lines.append(
            f"  1. Legacy Pre-D2 (rows 0..1->key 5, row 2->key 6, rows 3+->key 8): "
            f"total={d2_cmp.legacy_pre_d2_cost.total_cost} "
            f"(WRPKRU={d2_cmp.legacy_pre_d2_cost.wrpkru_cost}, "
            f"Risk={d2_cmp.legacy_pre_d2_cost.organ_risk_cost}, "
            f"TLB={d2_cmp.legacy_pre_d2_cost.tlb_flush_cost} [{d2_cmp.legacy_pre_d2_cost.tlb_flush_events} flushes])"
        )
        lines.append(
            f"  2. Pre-D2 Optimal (no PCID views): "
            f"total={d2_cmp.pre_d2_optimal.breakdown.total_cost} "
            f"(WRPKRU={d2_cmp.pre_d2_optimal.breakdown.wrpkru_cost}, "
            f"Risk={d2_cmp.pre_d2_optimal.breakdown.organ_risk_cost}, "
            f"TLB={d2_cmp.pre_d2_optimal.breakdown.tlb_flush_cost})"
        )
        lines.append(
            f"  3. Current organs.rs + D2 Views (all rows->key 8, keys 5/6 idle): "
            f"total={d2_cmp.current_d2_cost.total_cost} "
            f"(WRPKRU={d2_cmp.current_d2_cost.wrpkru_cost}, "
            f"Risk={d2_cmp.current_d2_cost.organ_risk_cost}, "
            f"TLB={d2_cmp.current_d2_cost.tlb_flush_cost}, "
            f"D2Switch={d2_cmp.current_d2_cost.d2_view_switch_cost})"
        )
        lines.append(
            f"  4. Solver Optimal + D2 PCID Views: "
            f"total={d2_cmp.post_d2_optimal.breakdown.total_cost} "
            f"(WRPKRU={d2_cmp.post_d2_optimal.breakdown.wrpkru_cost}, "
            f"Risk={d2_cmp.post_d2_optimal.breakdown.organ_risk_cost}, "
            f"TLB={d2_cmp.post_d2_optimal.breakdown.tlb_flush_cost}, "
            f"D2Switch={d2_cmp.post_d2_optimal.breakdown.d2_view_switch_cost})"
        )
        lines.append(
            f"  Predicted Savings (Optimal + D2 Views vs Legacy Pre-D2): "
            f"{d2_cmp.tlb_flushes_saved_vs_legacy} TLB flushes eliminated "
            f"({d2_cmp.tlb_cycles_saved_vs_legacy} TLB cycles saved), "
            f"total net savings={d2_cmp.total_cycles_saved_vs_legacy} cycles-eq"
        )
        lines.append(
            f"  Predicted Savings (Optimal + D2 Views vs Current organs.rs + D2): "
            f"WRPKRU delta={d2_cmp.wrpkru_cycles_saved_vs_current:+d} cycles "
            f"({d2_cmp.wrpkru_transitions_saved_vs_current:+d} transitions), "
            f"Risk saved={d2_cmp.risk_cycles_saved_vs_current:+d}, "
            f"total net savings={d2_cmp.total_cycles_saved_vs_current} cycles-eq"
        )
        lines.append(
            f"  Hardware keys reclaimed for BOOT services: {list(d2_cmp.reclaimed_keys_for_services)} | "
            f"SYS_GATE FRAME_KEY(5) free from rows: {d2_cmp.sys_gate_frame_key_free}"
        )

    if verify_res is not None:
        lines.append("")
        status = "PASS" if verify_res.passed else "FAIL"
        lines.append(
            f"[organs.rs CI-Pinned Verification: {status}] "
            f"(current={verify_res.current_breakdown.total_cost}, "
            f"optimal={verify_res.optimal_result.breakdown.total_cost})"
        )
        for reason in verify_res.reasons:
            lines.append(f"  - {reason}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_reserved_key(spec: str) -> tuple[int, str]:
    if ":" in spec:
        k_str, name = spec.split(":", 1)
        return int(k_str), name.strip() or f"RESERVED_{k_str}"
    k = int(spec)
    return k, DEFAULT_RESERVED_KEYS.get(k, f"RESERVED_{k}")


def _parse_pin_spec(spec: str) -> tuple[int, int]:
    if "=" not in spec:
        raise ValueError(f"Expected DOMAIN=KEY for --pin, got {spec!r}")
    dom_str, key_str = spec.split("=", 1)
    dom_id = int(dom_str.strip())
    key = int(key_str.strip())
    if not (0 <= key < TOTAL_HW_KEYS):
        raise ValueError(f"PKU key must be in 0..{TOTAL_HW_KEYS - 1}, got {key}")
    return dom_id, key


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact combinatorial PKU boot & D2 permission-view solver for SexOS"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Path to SexOS repository root (default: auto-detected)",
    )
    parser.add_argument(
        "--audit-current",
        action="store_true",
        help="Audit current sex_pdx::organs::service_key mapping against the cost model",
    )
    parser.add_argument(
        "--solve",
        action="store_true",
        help="Run exact branch-and-bound solver and print optimal key assignment",
    )
    parser.add_argument(
        "--d2-views",
        action="store_true",
        help="Enable D2 PCID permission views and predict WRPKRU + TLB flush savings",
    )
    parser.add_argument(
        "--respect-ci-pins",
        action="store_true",
        help=(
            "Respect CI/kernel pins (50:4, 51:14, 52:4, 53:1, program rows on "
            "SHARED_PROGRAM_KEY=8, and kernel/src/gate.rs FRAME_KEY=5)"
        ),
    )
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="DOMAIN=KEY",
        help="Pin a domain ID to a specific hardware PKU key (repeatable)",
    )
    parser.add_argument(
        "--verify-organs",
        action="store_true",
        help=(
            "Audit crates/sex-pdx/src/organs.rs against the CI-pinned exact optimum "
            "and exit non-zero on trust conflicts or unused isolation improvements"
        ),
    )
    parser.add_argument(
        "--emit-json",
        action="store_true",
        help="Emit clean JSON report to stdout",
    )
    parser.add_argument(
        "--emit-rust",
        action="store_true",
        help="Emit Rust `const fn service_key(domain: u8) -> u8` snippet to stdout",
    )
    parser.add_argument(
        "--program-rows",
        type=int,
        default=4,
        help="Number of concurrent program rows to model (default: 4)",
    )
    parser.add_argument(
        "--reserve-key",
        action="append",
        default=[],
        metavar="KEY[:NAME]",
        help="Add a reserved hardware PKU key (e.g. 5:FRAME_KEY)",
    )
    parser.add_argument(
        "--no-default-reserved",
        action="store_true",
        help="Do not pre-populate default reserved keys (0, 8, 10)",
    )
    parser.add_argument(
        "--max-keys",
        type=int,
        default=None,
        help="Maximum distinct hardware PKU keys allowed for domains (<= 16)",
    )
    parser.add_argument(
        "--wrpkru-weight",
        type=int,
        default=CostWeights.wrpkru_cycle_cost,
        help="Cycles per cross-key WRPKRU transition (default: 40)",
    )
    parser.add_argument(
        "--risk-weight",
        type=int,
        default=CostWeights.risk_penalty_weight,
        help="Shared-key organ risk weight per exposure product (default: 60)",
    )
    parser.add_argument(
        "--tlb-weight",
        type=int,
        default=CostWeights.tlb_flush_cycle_cost,
        help="TLB flush cycles per rotating program-row pair without D2 (default: 2000)",
    )

    args = parser.parse_args(argv)
    if args.program_rows < 0:
        parser.error("--program-rows must be >= 0")

    if not (
        args.audit_current
        or args.solve
        or args.d2_views
        or args.verify_organs
        or args.emit_json
        or args.emit_rust
    ):
        args.audit_current = True
        args.solve = True

    respect_ci_pins = args.respect_ci_pins or args.verify_organs

    pinned_keys: dict[int, int] = {}
    for item in args.pin:
        try:
            dom_id, key = _parse_pin_spec(item)
        except ValueError as exc:
            parser.error(str(exc))
        if dom_id in pinned_keys and pinned_keys[dom_id] != key:
            parser.error(
                f"Conflicting --pin values for domain {dom_id}: "
                f"{pinned_keys[dom_id]} vs {key}"
            )
        pinned_keys[dom_id] = key

    if args.no_default_reserved:
        reserved = dict(_parse_reserved_key(item) for item in args.reserve_key)
    elif args.reserve_key:
        reserved = dict(DEFAULT_RESERVED_KEYS)
        if respect_ci_pins:
            frame_key = _parse_gate_frame_key(args.repo_root / "kernel" / "src" / "gate.rs")
            reserved.setdefault(frame_key, "FRAME_KEY")
        for item in args.reserve_key:
            k, name = _parse_reserved_key(item)
            reserved[k] = name
    else:
        reserved = None
    weights = CostWeights(
        wrpkru_cycle_cost=args.wrpkru_weight,
        risk_penalty_weight=args.risk_weight,
        tlb_flush_cycle_cost=args.tlb_weight,
    )

    verify_res: OrgansVerificationResult | None = None
    try:
        problem = build_sexos_problem(
            args.repo_root,
            program_rows=args.program_rows,
            d2_views=args.d2_views,
            reserved_keys=reserved,
            max_distinct_keys=args.max_keys,
            weights=weights,
            pinned_keys=pinned_keys or None,
            respect_ci_pins=respect_ci_pins,
        )
        audit_bd = (
            evaluate_assignment(problem, current_assignment(problem))
            if args.audit_current
            else None
        )
        solve_res = (
            solve_exact_bnb(problem)
            if (
                args.solve
                or args.verify_organs
                or args.emit_rust
                or (args.emit_json and not args.audit_current and not args.d2_views)
            )
            else None
        )
        d2_cmp = (
            analyze_d2_views(
                args.repo_root,
                program_rows=args.program_rows,
                reserved_keys=reserved,
                max_distinct_keys=args.max_keys,
                weights=weights,
                pinned_keys=pinned_keys or None,
                respect_ci_pins=respect_ci_pins,
            )
            if args.d2_views
            else None
        )
        if args.d2_views and solve_res is None:
            solve_res = d2_cmp.post_d2_optimal
        if args.verify_organs:
            verify_res = verify_organs_rs(
                args.repo_root,
                program_rows=args.program_rows,
                d2_views=args.d2_views,
                reserved_keys=reserved,
                max_distinct_keys=args.max_keys,
                weights=weights,
                pinned_keys=pinned_keys or None,
                respect_ci_pins=respect_ci_pins,
                problem=problem,
                solve_res=solve_res,
            )
    except (InfeasibleKeyAllocationError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: infeasible PKU constraints: {exc}", file=sys.stderr)
        return 2

    if args.emit_rust:
        assert solve_res is not None
        print(emit_rust_snippet(problem, solve_res))
        return 0

    if args.emit_json:
        print(
            emit_json_report(
                problem,
                audit_bd=audit_bd,
                solve_res=solve_res,
                d2_cmp=d2_cmp,
                verify_res=verify_res,
            )
        )
    else:
        print(
            format_text_report(
                problem,
                audit_bd=audit_bd,
                solve_res=solve_res,
                d2_cmp=d2_cmp,
                verify_res=verify_res,
            )
        )

    if verify_res is not None and not verify_res.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
