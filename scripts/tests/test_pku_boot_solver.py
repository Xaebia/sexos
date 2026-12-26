"""Unit tests for the SexOS exact combinatorial PKU boot & D2 views solver."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SOLVER_PATH = REPO_ROOT / "scripts" / "pku_boot_solver.py"

_SPEC = importlib.util.spec_from_file_location("pku_boot_solver", SOLVER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
solver = importlib.util.module_from_spec(_SPEC)
sys.modules["pku_boot_solver"] = solver
_SPEC.loader.exec_module(solver)


def _make_random_problem(
    seed: int,
    num_domains: int,
    *,
    num_hw_keys: int = 8,
    reserved: dict[int, str] | None = None,
    conflict_prob: float = 0.45,
    max_distinct_keys: int | None = None,
    with_program_rows: int = 0,
    d2_views: bool = False,
) -> solver.PkuProblem:
    rng = random.Random(seed)
    res = dict(reserved) if reserved is not None else {0: "kernel", 4: "RECORD_KEY"}
    domains: list[solver.DomainSpec] = []
    for i in range(1, num_domains + 1):
        is_prog = i > num_domains - with_program_rows
        domains.append(
            solver.DomainSpec(
                domain_id=i,
                name=f"prog-{i}" if is_prog else f"svc-{i}",
                organ="ProgramRow" if is_prog else f"Organ-{i}",
                role="test",
                exposure=rng.randint(1, 7),
                is_program_row=is_prog,
            )
        )

    conflicts: set[tuple[int, int]] = set()
    for i in range(num_domains):
        for j in range(i + 1, num_domains):
            du, dv = domains[i], domains[j]
            if du.is_program_row != dv.is_program_row:
                conflicts.add((du.domain_id, dv.domain_id))
            elif not du.is_program_row and rng.random() < conflict_prob:
                conflicts.add((du.domain_id, dv.domain_id))

    transitions: list[solver.TransitionEdge] = []
    for i in range(num_domains):
        for j in range(i + 1, num_domains):
            if rng.random() < 0.7:
                transitions.append(
                    solver.TransitionEdge(
                        src=domains[i].domain_id,
                        dst=domains[j].domain_id,
                        frequency=rng.randint(1, 60),
                    )
                )

    return solver.PkuProblem(
        domains=tuple(domains),
        conflict_edges=frozenset(conflicts),
        transitions=tuple(transitions),
        num_hw_keys=num_hw_keys,
        reserved_keys=res,
        max_distinct_keys=max_distinct_keys,
        d2_views=d2_views,
        shared_program_key=5,
        weights=solver.CostWeights(
            wrpkru_cycle_cost=40,
            risk_penalty_weight=60,
            tlb_flush_cycle_cost=500,
            d2_pcid_switch_cycles=40,
        ),
    )


class ExactnessAgainstBruteForceTests(unittest.TestCase):
    def test_small_graphs_match_bruteforce_global_optimum(self) -> None:
        # Stress test 16 deterministic 5..7 domain graphs with varying key budgets,
        # conflict densities, program rows, and D2 view modes.
        configs = [
            (101, 5, 6, None, 0, False),
            (102, 5, 7, 3, 0, False),
            (103, 6, 7, None, 0, False),
            (104, 6, 7, 4, 0, False),
            (105, 6, 8, None, 2, False),
            (106, 6, 8, None, 2, True),
            (107, 7, 8, None, 0, False),
            (108, 7, 8, 5, 0, False),
            (109, 7, 8, None, 3, False),
            (110, 7, 8, None, 3, True),
            (111, 6, 8, None, 0, False),
            (112, 7, 9, 4, 2, False),
        ]
        for seed, n_dom, hw_keys, max_k, prog_rows, d2 in configs:
            with self.subTest(
                seed=seed, n_dom=n_dom, hw_keys=hw_keys, max_k=max_k, prog_rows=prog_rows, d2=d2
            ):
                prob = _make_random_problem(
                    seed,
                    n_dom,
                    num_hw_keys=hw_keys,
                    reserved={0: "kernel", 5: "SHARED_PROGRAM_KEY"},
                    max_distinct_keys=max_k,
                    with_program_rows=prog_rows,
                    d2_views=d2,
                )
                try:
                    bf = solver.solve_bruteforce(prob)
                    bf_feasible = True
                except solver.InfeasibleKeyAllocationError:
                    bf_feasible = False

                if not bf_feasible:
                    with self.assertRaises(solver.InfeasibleKeyAllocationError):
                        solver.solve_exact_bnb(prob)
                    continue

                bnb = solver.solve_exact_bnb(prob)
                self.assertTrue(bnb.breakdown.is_feasible)
                self.assertEqual(bnb.stats.best_cost, bf.stats.best_cost)
                self.assertEqual(bnb.breakdown.total_cost, bf.breakdown.total_cost)
                self.assertEqual(bnb.stats.proven_lower_bound, bnb.stats.best_cost)
                self.assertEqual(bnb.stats.optimality_gap, 0)

    def test_mixed_equivalence_classes_and_twins_match_bruteforce(self) -> None:
        # Deliberately create twin domains and non-uniform allowed_keys to verify
        # canonical key-class symmetry breaking + twin symmetry breaking are lossless.
        domains = (
            solver.DomainSpec(1, "d1", "A", "pinned-ish", exposure=3, allowed_keys=(2, 3, 6)),
            solver.DomainSpec(2, "d2", "B", "twin-1", exposure=4, allowed_keys=(1, 2, 3, 4)),
            solver.DomainSpec(3, "d3", "B", "twin-2", exposure=4, allowed_keys=(1, 2, 3, 4)),
            solver.DomainSpec(4, "d4", "B", "twin-3", exposure=4, allowed_keys=(1, 2, 3, 4)),
            solver.DomainSpec(5, "d5", "C", "other", exposure=5, allowed_keys=(1, 3, 4, 6)),
            solver.DomainSpec(6, "d6", "D", "prog-0", exposure=6, is_program_row=True, allowed_keys=(2, 5, 6)),
        )
        prob = solver.PkuProblem(
            domains=domains,
            conflict_edges=frozenset({(1, 2), (1, 3), (1, 4), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6)}),
            transitions=(
                solver.TransitionEdge(1, 5, 45),
                solver.TransitionEdge(2, 5, 30),
                solver.TransitionEdge(3, 5, 30),
                solver.TransitionEdge(4, 5, 30),
                solver.TransitionEdge(2, 3, 25),
                solver.TransitionEdge(3, 4, 25),
                solver.TransitionEdge(2, 4, 25),
            ),
            num_hw_keys=7,
            reserved_keys={0: "kernel"},
            shared_program_key=5,
        )
        bf = solver.solve_bruteforce(prob)
        bnb = solver.solve_exact_bnb(prob)
        self.assertEqual(bnb.stats.best_cost, bf.stats.best_cost)
        self.assertEqual(bnb.breakdown.total_cost, bf.breakdown.total_cost)
        self.assertTrue(bnb.breakdown.is_feasible)


class SexOsDomainGraphTests(unittest.TestCase):
    def test_canonical_boot_domains_include_sexgpu_nv_and_reserved_keys(self) -> None:
        prob = solver.build_sexos_problem(REPO_ROOT, program_rows=0)
        by_id = prob.domain_by_id
        self.assertEqual(len(prob.domains), 21)
        self.assertEqual(set(by_id.keys()), set(range(1, 16)) | {50, 51, 52, 53, 54, 55})
        self.assertEqual(by_id[53].name, "sexgpu-nv")
        self.assertEqual(by_id[53].current_key, 1)
        self.assertEqual(by_id[50].name, "sexacpi")
        self.assertEqual(by_id[51].name, "denim")
        self.assertEqual(by_id[52].name, "cufflinks")
        self.assertEqual(by_id[54].name, "saddle")
        self.assertEqual(by_id[54].current_key, 4)
        self.assertEqual(by_id[55].name, "sexuvc")
        self.assertEqual(by_id[55].current_key, 4)
        self.assertEqual(dict(prob.reserved_keys), {0: "kernel", 8: "SHARED_PROGRAM_KEY", 10: "RECORD_KEY"})

    def test_sexos_full_graph_optimal_and_strict_improvement(self) -> None:
        for prog_rows, d2 in [(0, False), (4, False), (4, True), (17, True)]:
            with self.subTest(program_rows=prog_rows, d2_views=d2):
                prob = solver.build_sexos_problem(
                    REPO_ROOT, program_rows=prog_rows, d2_views=d2
                )
                cur_map = solver.current_assignment(prob)
                cur_bd = solver.evaluate_assignment(prob, cur_map)
                self.assertTrue(cur_bd.is_feasible)

                opt = solver.solve_exact_bnb(prob)
                bd = opt.breakdown
                self.assertTrue(bd.is_feasible)
                self.assertEqual(bd.conflict_violations, ())
                self.assertEqual(bd.reserved_key_violations, ())
                self.assertEqual(opt.stats.proven_lower_bound, opt.stats.best_cost)
                self.assertEqual(opt.stats.optimality_gap, 0)

                # All BOOT domains in 1..=15 excluding reserved keys {0, 8, 10}
                for d in prob.domains:
                    k = opt.assignment[d.domain_id]
                    if not d.is_program_row:
                        self.assertGreaterEqual(k, 1)
                        self.assertLessEqual(k, 15)
                        self.assertNotIn(k, {0, 8, 10})

                # Critical SexOS trust boundary checks
                kaleido_k = opt.assignment[15]
                for other_id in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 50, 51, 52, 53, 54, 55]:
                    self.assertNotEqual(kaleido_k, opt.assignment[other_id])
                # SYS_GATE sexfiles <-> sexdrive must remain on distinct keys (gate.rs:222)
                self.assertNotEqual(opt.assignment[11], opt.assignment[2])
                # Paging clients != sext and != each other (boot_memory.rs:1091)
                self.assertNotEqual(opt.assignment[14], opt.assignment[10])
                self.assertNotEqual(opt.assignment[14], opt.assignment[15])
                self.assertNotEqual(opt.assignment[10], opt.assignment[15])

                # Strict improvement over hand-assigned organs.rs baseline
                self.assertLess(bd.total_cost, cur_bd.total_cost)

    def test_d2_views_eliminates_tlb_flushes_and_frees_frame_key(self) -> None:
        cmp = solver.analyze_d2_views(REPO_ROOT, program_rows=6)
        self.assertEqual(cmp.post_d2_optimal.breakdown.tlb_flush_events, 0)
        self.assertEqual(cmp.post_d2_optimal.breakdown.tlb_flush_cost, 0)
        self.assertGreater(cmp.tlb_flushes_saved_vs_legacy, 0)
        self.assertGreater(cmp.tlb_cycles_saved_vs_legacy, 0)
        self.assertGreater(cmp.total_cycles_saved_vs_legacy, 0)
        self.assertGreater(cmp.total_cycles_saved_vs_current, 0)
        self.assertTrue(cmp.sys_gate_frame_key_free)

    def _copy_temp_repo(self, tmp_root: Path, organs_text: str | None = None) -> Path:
        (tmp_root / "crates" / "sex-pdx" / "src").mkdir(parents=True, exist_ok=True)
        (tmp_root / "kernel" / "src").mkdir(parents=True, exist_ok=True)
        for rel in (
            "ARCHITECTURE.md",
            "crates/sex-pdx/src/organs.rs",
            "crates/sex-pdx/src/nvidia_gpu.rs",
            "crates/sex-pdx/src/power.rs",
            "crates/sex-pdx/src/denim.rs",
            "crates/sex-pdx/src/bt_hci.rs",
            "crates/sex-pdx/src/pci_command.rs",
            "crates/sex-pdx/src/usb_uvc.rs",
            "kernel/src/gate.rs",
        ):
            shutil.copyfile(REPO_ROOT / rel, tmp_root / rel)
        organs_file = tmp_root / "crates/sex-pdx/src/organs.rs"
        if organs_text is not None:
            organs_file.write_text(organs_text, encoding="utf-8")
        return organs_file

    def test_parser_detects_injected_organs_rs_conflict_in_temp_repo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sexos-pku-parse-") as tmp:
            tmp_root = Path(tmp)
            organs_file = self._copy_temp_repo(tmp_root)

            # Inject a broken mapping putting untrusted kaleidoscope (15) on sexfiles' key (11)
            text = organs_file.read_text(encoding="utf-8")
            broken = text.replace(
                "other => other,",
                "15 => 11,\n        other => other,",
            )
            self.assertNotEqual(text, broken)
            organs_file.write_text(broken, encoding="utf-8")

            prob = solver.build_sexos_problem(tmp_root, program_rows=0)
            bd = solver.evaluate_assignment(prob, solver.current_assignment(prob))
            self.assertFalse(bd.is_feasible)
            self.assertIn((11, 15), bd.conflict_violations)

    def test_respect_ci_pins_and_explicit_pin_api(self) -> None:
        prob = solver.build_sexos_problem(REPO_ROOT, program_rows=4, respect_ci_pins=True)
        self.assertTrue(prob.respect_ci_pins)
        self.assertEqual(prob.reserved_keys[5], "FRAME_KEY")
        for d_id, key in [(50, 4), (51, 14), (52, 4), (53, 1), (54, 4), (55, 4), (41, 8), (42, 8), (43, 8), (44, 8)]:
            self.assertEqual(prob.domain_by_id[d_id].allowed_keys, (key,))

        opt = solver.solve_exact_bnb(prob)
        self.assertTrue(opt.breakdown.is_feasible)
        self.assertEqual(opt.stats.optimality_gap, 0)
        for d_id, key in [(50, 4), (51, 14), (52, 4), (53, 1), (54, 4), (55, 4), (41, 8), (42, 8), (43, 8), (44, 8)]:
            self.assertEqual(opt.assignment[d_id], key)
        self.assertEqual(opt.assignment[4], 6)
        self.assertEqual(opt.assignment[5], 6)
        self.assertEqual(opt.assignment[10], 6)

        # Explicit pin overrides CI pin (e.g. pinning 50 to 6) and enforces pinned key
        custom = solver.build_sexos_problem(
            REPO_ROOT, program_rows=0, respect_ci_pins=True, pinned_keys={50: 6, 52: 6}
        )
        custom_opt = solver.solve_exact_bnb(custom)
        self.assertEqual(custom_opt.assignment[50], 6)
        self.assertEqual(custom_opt.assignment[52], 6)

    def test_verify_organs_passes_on_repo_and_rejects_bad_variants(self) -> None:
        res = solver.verify_organs_rs(REPO_ROOT, program_rows=4)
        self.assertTrue(res.passed, msg=res.reasons)
        self.assertEqual(res.reasons, ())
        self.assertEqual(res.current_breakdown.total_cost, res.optimal_result.breakdown.total_cost)

        # 1) Suboptimal legacy mapping leaving key 6 idle fails verification
        legacy_organs = """\
pub const fn service_key(domain: u8) -> u8 {
    match domain {
        5 => 4,
        6 => 1,
        8 => 11,
        10 => 4,
        other => other,
    }
}
pub const RECORD_KEY: u8 = 10;
pub const SHARED_PROGRAM_KEY: u8 = 8;
pub const fn program_key(_ordinal: u8) -> u8 { SHARED_PROGRAM_KEY }
"""
        with tempfile.TemporaryDirectory(prefix="sexos-pku-legacy-") as tmp:
            tmp_root = Path(tmp)
            self._copy_temp_repo(tmp_root, legacy_organs)
            bad_subopt = solver.verify_organs_rs(tmp_root, program_rows=4)
            self.assertFalse(bad_subopt.passed)
            self.assertTrue(any("suboptimal" in r for r in bad_subopt.reasons))

        # 2) Assigning services to kernel/gate FRAME_KEY=5 violates reserved key invariant
        frame_key_organs = legacy_organs.replace("5 => 4,", "4 => 5,\n        5 => 5,").replace("10 => 4,", "10 => 5,")
        with tempfile.TemporaryDirectory(prefix="sexos-pku-framekey-") as tmp:
            tmp_root = Path(tmp)
            self._copy_temp_repo(tmp_root, frame_key_organs)
            bad_res = solver.verify_organs_rs(tmp_root, program_rows=4)
            self.assertFalse(bad_res.passed)
            self.assertTrue(any("reserved-key violations" in r for r in bad_res.reasons))

        # 3) Trust-conflict violation fails verification
        conflict_organs = (REPO_ROOT / "crates/sex-pdx/src/organs.rs").read_text(encoding="utf-8").replace(
            "other => other,", "15 => 11,\n        other => other,"
        )
        with tempfile.TemporaryDirectory(prefix="sexos-pku-conflict-") as tmp:
            tmp_root = Path(tmp)
            self._copy_temp_repo(tmp_root, conflict_organs)
            bad_conf = solver.verify_organs_rs(tmp_root, program_rows=4)
            self.assertFalse(bad_conf.passed)
            self.assertTrue(any("trust-conflict violations" in r for r in bad_conf.reasons))

        # 4) Zero-cost isolation improvement unused when an assignable key is free
        # Simulate risk_weight=0 with an extra unreserved key (12 unused if 12/other shared or unreserved 5)
        with tempfile.TemporaryDirectory(prefix="sexos-pku-zerocost-") as tmp:
            tmp_root = Path(tmp)
            # Put sexbell (10) on key 4 with sexacpi (50) while key 6 is free & WRPKRU/risk=0
            zero_organs = """\
pub const fn service_key(domain: u8) -> u8 {
    match domain {
        4 => 6,
        5 => 6,
        6 => 1,
        8 => 11,
        10 => 4,
        other => other,
    }
}
pub const RECORD_KEY: u8 = 10;
pub const SHARED_PROGRAM_KEY: u8 = 8;
pub const fn program_key(_ordinal: u8) -> u8 { SHARED_PROGRAM_KEY }
"""
            self._copy_temp_repo(tmp_root, zero_organs)
            prob_z = solver.build_sexos_problem(
                tmp_root,
                program_rows=0,
                reserved_keys={0: "kernel", 8: "SHARED_PROGRAM_KEY", 10: "RECORD_KEY"},
                weights=solver.CostWeights(wrpkru_cycle_cost=0, risk_penalty_weight=0, tlb_flush_cycle_cost=0),
                respect_ci_pins=True,
            )
            bad_zero = solver.verify_organs_rs(tmp_root, problem=prob_z)
            self.assertFalse(bad_zero.passed)
            self.assertTrue(bad_zero.zero_cost_isolation_moves)
            self.assertTrue(any("zero-cost isolation" in r for r in bad_zero.reasons))


class InfeasibilityDetectionTests(unittest.TestCase):
    def test_clique_larger_than_available_keys_raises(self) -> None:
        # K_6 conflict clique with only 5 assignable keys (0..5 with key 0 reserved)
        domains = tuple(
            solver.DomainSpec(i, f"d{i}", f"Org{i}", "clique", exposure=2)
            for i in range(1, 7)
        )
        conflicts = frozenset(
            (i, j) for i in range(1, 7) for j in range(i + 1, 7)
        )
        prob = solver.PkuProblem(
            domains=domains,
            conflict_edges=conflicts,
            transitions=(),
            num_hw_keys=6,
            reserved_keys={0: "kernel"},
        )
        with self.assertRaisesRegex(solver.InfeasibleKeyAllocationError, r"K_6"):
            solver.solve_exact_bnb(prob)
        with self.assertRaises(solver.InfeasibleKeyAllocationError):
            solver.solve_bruteforce(prob)

    def test_sexos_max_keys_below_clique_raises(self) -> None:
        # SexOS BOOT domains have an 11-class mutual exclusion clique (K_11)
        prob = solver.build_sexos_problem(
            REPO_ROOT, program_rows=0, max_distinct_keys=10
        )
        with self.assertRaisesRegex(solver.InfeasibleKeyAllocationError, r"K_11"):
            solver.solve_exact_bnb(prob)

    def test_empty_allowed_keys_raises(self) -> None:
        prob = solver.PkuProblem(
            domains=(
                solver.DomainSpec(1, "blocked", "A", "test", allowed_keys=(0,)),
            ),
            conflict_edges=frozenset(),
            transitions=(),
            num_hw_keys=4,
            reserved_keys={0: "kernel"},
        )
        # allowed_keys=(0,) explicitly overrides to 0, so test empty allowed_keys=()
        prob_empty = solver.PkuProblem(
            domains=(
                solver.DomainSpec(1, "blocked", "A", "test", allowed_keys=()),
            ),
            conflict_edges=frozenset(),
            transitions=(),
            num_hw_keys=4,
            reserved_keys={0: "kernel"},
        )
        with self.assertRaises(solver.InfeasibleKeyAllocationError):
            solver.solve_exact_bnb(prob_empty)
        self.assertTrue(solver.solve_exact_bnb(prob).breakdown.is_feasible)


class CliAndOutputTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SOLVER_PATH), *args],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_cli_audit_current_and_solve(self) -> None:
        proc = self._run_cli("--audit-current", "--solve")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Current Hand-Authored Assignment Audit", proc.stdout)
        self.assertIn("Exact Optimal Solution", proc.stdout)
        self.assertIn("sexgpu-nv", proc.stdout)
        self.assertIn("proven_lb=", proc.stdout)
        self.assertIn("Delta vs. current hand-assigned", proc.stdout)

    def test_cli_emit_json_is_valid_and_complete(self) -> None:
        proc = self._run_cli("--audit-current", "--solve", "--d2-views", "--emit-json")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["model"]["boot_domain_count"], 21)
        self.assertTrue(data["current_audit"]["breakdown"]["is_feasible"])
        self.assertTrue(data["optimal_solution"]["breakdown"]["is_feasible"])
        self.assertEqual(data["optimal_solution"]["proof_stats"]["optimality_gap"], 0)
        self.assertGreater(data["d2_views_savings"]["tlb_flushes_saved_vs_legacy"], 0)

    def test_cli_emit_rust_syntax_and_optional_compile(self) -> None:
        proc = self._run_cli("--program-rows", "0", "--solve", "--emit-rust")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rust_src = proc.stdout
        self.assertIn("pub const fn service_key(domain: u8) -> u8", rust_src)
        self.assertIn("pub const RECORD_KEY: u8 = 10;", rust_src)
        self.assertIn("pub const SHARED_PROGRAM_KEY: u8 = 8;", rust_src)
        self.assertIn("53 =>", rust_src)

        rustc = shutil.which("rustc")
        if rustc is not None:
            with tempfile.TemporaryDirectory(prefix="sexos-pku-rust-") as tmp:
                rs_path = Path(tmp) / "organs_gen.rs"
                rlib_path = Path(tmp) / "liborgans_gen.rlib"
                rs_path.write_text(rust_src, encoding="utf-8")
                comp = subprocess.run(
                    [
                        rustc,
                        "--edition",
                        "2021",
                        "--crate-type",
                        "lib",
                        str(rs_path),
                        "-o",
                        str(rlib_path),
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(comp.returncode, 0, msg=comp.stderr)

    def test_cli_infeasible_returns_clean_error_exit(self) -> None:
        proc = self._run_cli("--program-rows", "0", "--max-keys", "10", "--solve")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR: infeasible PKU constraints", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_cli_respect_ci_pins_and_verify_organs(self) -> None:
        proc = self._run_cli("--respect-ci-pins", "--audit-current", "--solve", "--verify-organs")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("Reserved keys: [0:kernel, 5:FRAME_KEY, 8:SHARED_PROGRAM_KEY, 10:RECORD_KEY]", proc.stdout)
        self.assertIn("[organs.rs CI-Pinned Verification: PASS]", proc.stdout)

        json_proc = self._run_cli("--respect-ci-pins", "--d2-views", "--verify-organs", "--emit-json")
        self.assertEqual(json_proc.returncode, 0, msg=json_proc.stderr)
        data = json.loads(json_proc.stdout)
        self.assertTrue(data["model"]["respect_ci_pins"])
        self.assertEqual(data["model"]["pinned_keys"]["50"], 4)
        self.assertEqual(data["model"]["pinned_keys"]["51"], 14)
        self.assertEqual(data["model"]["pinned_keys"]["52"], 4)
        self.assertEqual(data["model"]["pinned_keys"]["53"], 1)
        self.assertEqual(data["model"]["pinned_keys"]["54"], 4)
        self.assertEqual(data["model"]["pinned_keys"]["55"], 4)
        self.assertTrue(data["verify_organs"]["passed"])

    def test_cli_pin_flag_repeatable_and_rejects_invalid_or_conflicting_pins(self) -> None:
        proc = self._run_cli(
            "--program-rows", "0", "--pin", "50=6", "--pin", "52=6", "--solve", "--emit-json"
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["optimal_solution"]["assignment"]["50"], 6)
        self.assertEqual(data["optimal_solution"]["assignment"]["52"], 6)

        # Pinning two conflicting domains to the same key -> clean infeasibility exit 2
        bad_conflict = self._run_cli("--program-rows", "0", "--pin", "11=11", "--pin", "15=11", "--solve")
        self.assertEqual(bad_conflict.returncode, 2)
        self.assertIn("ERROR: infeasible PKU constraints", bad_conflict.stderr)
        self.assertNotIn("Traceback", bad_conflict.stderr)

        # Pinning a BOOT domain to a reserved key -> clean infeasibility exit 2
        bad_reserved = self._run_cli("--program-rows", "0", "--pin", "50=10", "--solve")
        self.assertEqual(bad_reserved.returncode, 2)
        self.assertIn("ERROR: infeasible PKU constraints", bad_reserved.stderr)

        # Conflicting duplicate --pin on the same domain -> parser error (exit 2)
        bad_dup = self._run_cli("--pin", "50=4", "--pin", "50=6", "--solve")
        self.assertEqual(bad_dup.returncode, 2)
        self.assertIn("Conflicting --pin values", bad_dup.stderr)

    def test_cli_verify_organs_exits_nonzero_on_temp_repo_violation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sexos-pku-cli-verify-") as tmp:
            tmp_root = Path(tmp)
            SexOsDomainGraphTests()._copy_temp_repo(
                tmp_root,
                """\
pub const fn service_key(domain: u8) -> u8 {
    match domain {
        5 => 4,
        6 => 1,
        8 => 11,
        10 => 4,
        other => other,
    }
}
pub const RECORD_KEY: u8 = 10;
pub const SHARED_PROGRAM_KEY: u8 = 8;
pub const fn program_key(_ordinal: u8) -> u8 { SHARED_PROGRAM_KEY }
""",
            )
            proc = self._run_cli("--repo-root", str(tmp_root), "--respect-ci-pins", "--verify-organs")
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("[organs.rs CI-Pinned Verification: FAIL]", proc.stdout)


if __name__ == "__main__":
    unittest.main()
