#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/ci/x17_soak_manifest.py."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "ci" / "x17_soak_manifest.py"


def load_module():
    spec = importlib.util.spec_from_file_location("x17_soak_manifest", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def make_pr(
    number: int,
    files: list[str],
    *,
    title: str | None = None,
    head_ref: str | None = None,
    ci_pass: int = 5,
    ci_fail: int = 0,
    ci_pend: int = 0,
    mergeable: str = "MERGEABLE",
) -> dict:
    return {
        "number": number,
        "title": title if title is not None else f"PR {number}",
        "head_ref": head_ref if head_ref is not None else f"feat/pr-{number}",
        "files": files,
        "ci_pass": ci_pass,
        "ci_fail": ci_fail,
        "ci_pend": ci_pend,
        "mergeable": mergeable,
    }


def assert_zero_overlap(tc: unittest.TestCase, manifest: dict) -> None:
    seen: list[int] = []
    for wave in manifest["waves"]:
        owners: dict[str, int] = {}
        for pr in wave["prs"]:
            seen.append(pr["number"])
            for f in pr["files"]:
                tc.assertNotIn(
                    f,
                    owners,
                    msg=f"wave {wave['wave']} overlap on {f} between #{owners.get(f)} and #{pr['number']}",
                )
                owners[f] = pr["number"]
    tc.assertEqual(len(seen), len(set(seen)))
    tc.assertEqual(len(seen), manifest["summary"]["eligible_prs"])


class X17SoakManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = self.mod.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _write_json(self, tmpdir: str, name: str, payload: object) -> Path:
        p = Path(tmpdir) / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_01_empty_pr_list(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            inp = self._write_json(d, "empty.json", [])
            rc, out, err = self._run_cli(["--input", str(inp), "--format", "json"])
            self.assertEqual(rc, 0, err)
            manifest = json.loads(out)
            self.assertEqual(manifest["summary"]["total_prs"], 0)
            self.assertEqual(manifest["summary"]["eligible_prs"], 0)
            self.assertEqual(manifest["summary"]["excluded_prs"], 0)
            self.assertEqual(manifest["summary"]["wave_count"], 0)
            self.assertEqual(manifest["waves"], [])

            rc_md, out_md, err_md = self._run_cli(["--input", str(inp), "--format", "markdown"])
            self.assertEqual(rc_md, 0, err_md)
            self.assertIn("No eligible PRs to schedule", out_md)

    def test_02_singleton_and_empty_files_pr(self) -> None:
        prs = [make_pr(42, [])]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(manifest["summary"]["wave_count"], 1)
        self.assertEqual([p["number"] for p in manifest["waves"][0]["prs"]], [42])
        self.assertEqual(manifest["waves"][0]["prs"][0]["lane"], "ci-tooling")
        self.assertEqual(manifest["waves"][0]["prs"][0]["degree"], 0)

    def test_03_disjoint_prs_share_single_wave(self) -> None:
        prs = [
            make_pr(10, ["kernel/src/sched.rs"]),
            make_pr(20, ["servers/sexnet/src/main.rs"]),
            make_pr(30, ["servers/sexdrive/src/main.rs"]),
            make_pr(40, ["scripts/ci/foo.py"]),
        ]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(manifest["summary"]["wave_count"], 1)
        self.assertEqual([p["number"] for p in manifest["waves"][0]["prs"]], [10, 20, 30, 40])
        self.assertEqual(manifest["summary"]["conflict_edges"], 0)

    def test_04_dense_clique_requires_n_waves(self) -> None:
        prs = [make_pr(n, ["kernel/src/main.rs"]) for n in (50, 10, 40, 20, 30)]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(manifest["summary"]["wave_count"], 5)
        self.assertEqual(manifest["summary"]["conflict_edges"], 10)
        # All degrees equal (4), so tie-breaking puts lowest PR number first in wave 1.
        self.assertEqual(
            [[p["number"] for p in w["prs"]] for w in manifest["waves"]],
            [[10], [20], [30], [40], [50]],
        )

    def test_05_welsh_powell_largest_degree_first_and_tie_break(self) -> None:
        # Star graph centered at PR 100 (degree 3) with leaves 1, 2, 3 (degree 1).
        # Even though PR 100 has the highest number, largest-degree-first places 100 in wave 1,
        # and leaves 1, 2, 3 share wave 2.
        prs = [
            make_pr(1, ["a.rs"]),
            make_pr(2, ["b.rs"]),
            make_pr(3, ["c.rs"]),
            make_pr(100, ["a.rs", "b.rs", "c.rs"]),
        ]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(
            [[p["number"] for p in w["prs"]] for w in manifest["waves"]],
            [[100], [1, 2, 3]],
        )
        # Determinism under input permutation.
        manifest_rev = self.mod.build_manifest(self.mod.validate_pr_records(list(reversed(prs))))
        self.assertEqual(manifest, manifest_rev)

    def test_06_path_normalization_detects_equivalent_overlaps(self) -> None:
        prs = [
            make_pr(1, ["./servers//sexgpu-nv/src/main.rs"]),
            make_pr(2, ["servers/sexgpu-nv/src/sub/../main.rs"]),
        ]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(manifest["summary"]["wave_count"], 2)
        self.assertEqual(manifest["conflicts"][0]["files"], ["servers/sexgpu-nv/src/main.rs"])

    def test_07_eligibility_filtering_and_require_all_green(self) -> None:
        prs = [
            make_pr(1, ["a.rs"], ci_pass=5, ci_fail=0, ci_pend=0, mergeable="MERGEABLE"),
            make_pr(2, ["b.rs"], ci_pass=4, ci_fail=0, ci_pend=2, mergeable="MERGEABLE"),
            make_pr(3, ["c.rs"], ci_pass=4, ci_fail=1, ci_pend=0, mergeable="MERGEABLE"),
            make_pr(4, ["d.rs"], ci_pass=5, ci_fail=0, ci_pend=0, mergeable="CONFLICTING"),
            make_pr(5, ["e.rs"], ci_pass=3, ci_fail=1, ci_pend=1, mergeable="conflicting"),
        ]
        records = self.mod.validate_pr_records(prs)

        default_m = self.mod.build_manifest(records, require_all_green=False)
        self.assertEqual([p["number"] for p in default_m["waves"][0]["prs"]], [1, 2])
        self.assertEqual([p["number"] for p in default_m["excluded"]], [3, 4, 5])
        self.assertIn("ci_fail=1", default_m["excluded"][0]["reasons"])
        self.assertIn("mergeable=CONFLICTING", default_m["excluded"][1]["reasons"])

        green_m = self.mod.build_manifest(records, require_all_green=True)
        self.assertEqual([p["number"] for p in green_m["waves"][0]["prs"]], [1])
        self.assertEqual([p["number"] for p in green_m["excluded"]], [2, 3, 4, 5])
        self.assertIn("ci_pend=2", green_m["excluded"][0]["reasons"])

    def test_08_lane_classification_all_seven_lanes(self) -> None:
        cases = [
            (["kernel/src/main.rs"], "kernel"),
            (["servers/sexgpu-nv/src/main.rs"], "gpu"),
            (["crates/sex-wifi-rtw/src/lib.rs"], "net"),
            (["servers/sexdrive/src/main.rs"], "storage"),
            (["servers/sexacpi/src/main.rs"], "acpi-a14"),
            (["docs/a14/suspend.md"], "acpi-a14"),
            (["crates/sex-soma/src/lib.rs"], "ai-soma"),
            (["scripts/soma_host_gate.sh"], "ai-soma"),
            (["scripts/ci/x17_soak_manifest.py"], "ci-tooling"),
            (["docs/README.md"], "ci-tooling"),
        ]
        for files, expected_lane in cases:
            with self.subTest(files=files):
                primary, matched = self.mod.classify_pr_lanes(files)
                self.assertEqual(primary, expected_lane)
                self.assertIn(expected_lane, matched)
                cmds = self.mod.commands_for_lanes(matched)
                self.assertTrue(len(cmds) >= 1, f"no soak commands for {expected_lane}")

        # Multi-lane PR prioritizes kernel over ci-tooling and attaches commands for both.
        primary, matched = self.mod.classify_pr_lanes(["scripts/ci/foo.py", "kernel/src/ipc.rs"])
        self.assertEqual(primary, "kernel")
        self.assertEqual(matched, ["kernel", "ci-tooling"])

    def test_09_markdown_escaping_and_output_file(self) -> None:
        tricky_title = "Fix | pipe [link](x) *bold* `code` \\slash\nnewline"
        prs = [make_pr(7, ["servers/sexgpu-nv/src/main.rs"], title=tricky_title)]
        with tempfile.TemporaryDirectory() as d:
            inp = self._write_json(d, "prs.json", prs)
            out_file = Path(d) / "nested" / "manifest.md"
            rc, stdout, stderr = self._run_cli(
                ["--input", str(inp), "--format", "markdown", "--output", str(out_file)]
            )
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stdout, "")
            content = out_file.read_text(encoding="utf-8")
            self.assertIn(r"Fix \| pipe \[link\](x) \*bold\* \`code\` \\slash newline", content)
            # Table row must remain a single line without raw newline injection.
            pr_rows = [line for line in content.splitlines() if line.startswith("| #7 |")]
            self.assertEqual(len(pr_rows), 1)
            self.assertIn("scripts/x17/checks/p1.toml", content)

    def test_10_malformed_json_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            rc, _, err = self._run_cli(["--input", str(bad)])
            self.assertNotEqual(rc, 0)
            self.assertIn("malformed JSON", err)

    def test_11_non_utf8_input_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "latin1.json"
            bad.write_bytes(b'[{"title": "\xff\xfe"}]')
            rc, _, err = self._run_cli(["--input", str(bad)])
            self.assertNotEqual(rc, 0)
            self.assertIn("UTF-8", err)

    def test_12_missing_and_invalid_fields_exit_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            # Missing head_ref and ci_pend
            missing = self._write_json(
                d,
                "missing.json",
                [{"number": 1, "title": "x", "files": [], "ci_pass": 0, "ci_fail": 0, "mergeable": "MERGEABLE"}],
            )
            rc, _, err = self._run_cli(["--input", str(missing)])
            self.assertNotEqual(rc, 0)
            self.assertIn("head_ref", err)
            self.assertIn("ci_pend", err)

            # Boolean where integer expected
            bad_bool = self._write_json(d, "bool.json", [make_pr(1, [], ci_fail=False)])  # type: ignore[arg-type]
            rc2, _, err2 = self._run_cli(["--input", str(bad_bool)])
            self.assertNotEqual(rc2, 0)
            self.assertIn("ci_fail", err2)

            # Duplicate PR number
            dup = self._write_json(d, "dup.json", [make_pr(9, ["a.rs"]), make_pr(9, ["b.rs"])])
            rc3, _, err3 = self._run_cli(["--input", str(dup)])
            self.assertNotEqual(rc3, 0)
            self.assertIn("Duplicate PR number #9", err3)

    def test_13_live_gh_normalization_and_cli_errors(self) -> None:
        gh_payload = [
            {
                "number": 501,
                "title": "GPU pass",
                "headRefName": "feat/gpu",
                "files": [{"path": "servers/sexgpu-nv/src/main.rs"}],
                "statusCheckRollup": [
                    {"__typename": "CheckRun", "status": "COMPLETED", "conclusion": "SUCCESS"},
                    {"__typename": "StatusContext", "state": "PENDING"},
                ],
                "mergeable": "MERGEABLE",
            },
            {
                "number": 502,
                "title": "Net fail",
                "headRefName": "fix/net",
                "files": [{"path": "servers/sexnet/src/main.rs"}],
                "statusCheckRollup": [
                    {"__typename": "CheckRun", "status": "COMPLETED", "conclusion": "FAILURE"},
                ],
                "mergeable": None,
            },
        ]
        ok_proc = subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=json.dumps(gh_payload).encode("utf-8"), stderr=b""
        )
        with mock.patch.object(subprocess, "run", return_value=ok_proc):
            rc, out, err = self._run_cli(["--live-gh", "--repo", "Xaebia/sexos"])
        self.assertEqual(rc, 0, err)
        manifest = json.loads(out)
        self.assertEqual(manifest["source"], "live-gh:Xaebia/sexos")
        self.assertEqual(manifest["summary"]["eligible_prs"], 1)
        self.assertEqual(manifest["waves"][0]["prs"][0]["ci_pass"], 1)
        self.assertEqual(manifest["waves"][0]["prs"][0]["ci_pend"], 1)
        self.assertEqual(manifest["excluded"][0]["number"], 502)
        self.assertEqual(manifest["excluded"][0]["mergeable"], "UNKNOWN")

        # Non-zero exit from gh
        fail_proc = subprocess.CompletedProcess(
            args=["gh"], returncode=1, stdout=b"", stderr=b"HTTP 401: Bad credentials"
        )
        with mock.patch.object(subprocess, "run", return_value=fail_proc):
            rc_fail, _, err_fail = self._run_cli(["--live-gh"])
        self.assertNotEqual(rc_fail, 0)
        self.assertIn("gh CLI exited with code 1", err_fail)
        self.assertIn("Bad credentials", err_fail)

        # Missing gh binary
        with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("gh")):
            rc_nf, _, err_nf = self._run_cli(["--live-gh"])
        self.assertNotEqual(rc_nf, 0)
        self.assertIn("not found", err_nf)

    def test_14_path_traversal_and_non_list_root_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            obj_root = self._write_json(d, "obj.json", {"prs": []})
            rc, _, err = self._run_cli(["--input", str(obj_root)])
            self.assertNotEqual(rc, 0)
            self.assertIn("list", err)

            trav = self._write_json(d, "trav.json", [make_pr(1, ["../etc/passwd"])])
            rc2, _, err2 = self._run_cli(["--input", str(trav)])
            self.assertNotEqual(rc2, 0)
            self.assertIn("invalid relative path", err2)

    def test_15_path_graph_coloring_and_virtio_blk_lane(self) -> None:
        # Path 10 -- 20 -- 30 -- 40: degrees are 20:2, 30:2, 10:1, 40:1.
        # Welsh-Powell order [20, 30, 10, 40] -> wave 1: [20, 40], wave 2: [10, 30].
        prs = [
            make_pr(10, ["f1.rs"]),
            make_pr(20, ["f1.rs", "f2.rs"]),
            make_pr(30, ["f2.rs", "f3.rs"]),
            make_pr(40, ["f3.rs", "crates/virtio-blk/src/lib.rs"]),
        ]
        manifest = self.mod.build_manifest(self.mod.validate_pr_records(prs))
        assert_zero_overlap(self, manifest)
        self.assertEqual(
            [[p["number"] for p in w["prs"]] for w in manifest["waves"]],
            [[20, 40], [10, 30]],
        )
        pr40 = next(p for p in manifest["waves"][0]["prs"] if p["number"] == 40)
        self.assertEqual(pr40["lane"], "storage")

    def test_16_gh_timeout_and_non_standard_json_constant(self) -> None:
        with mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd=["gh"], timeout=60)
        ):
            rc, _, err = self._run_cli(["--live-gh"])
        self.assertNotEqual(rc, 0)
        self.assertIn("timed out", err)

        with tempfile.TemporaryDirectory() as d:
            nan_file = Path(d) / "nan.json"
            nan_file.write_text('[{"number": 1, "ci_pass": NaN}]', encoding="utf-8")
            rc2, _, err2 = self._run_cli(["--input", str(nan_file)])
            self.assertNotEqual(rc2, 0)
            self.assertIn("malformed JSON", err2)

    def test_17_subprocess_cli_smoke(self) -> None:
        import sys

        prs = [
            make_pr(101, ["kernel/src/main.rs"], title="Kernel | boot *check*"),
            make_pr(102, ["servers/sexnet/src/main.rs"], title="Net [fix] `ready`"),
        ]
        with tempfile.TemporaryDirectory() as d:
            inp = self._write_json(d, "prs.json", prs)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--input", str(inp), "--format", "json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            assert_zero_overlap(self, data)
            self.assertEqual(data["summary"]["wave_count"], 1)

    def test_18_mergeable_validation_and_markdown_safety(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for bad_val in ("DIRTY", "foo|bar", "MERGEABLE\nEXTRA", "   "):
                with self.subTest(mergeable=bad_val):
                    inp = self._write_json(d, "bad_m.json", [make_pr(1, [], mergeable=bad_val)])
                    rc, _, err = self._run_cli(["--input", str(inp)])
                    self.assertNotEqual(rc, 0)
                    self.assertIn("mergeable", err)

        # Direct render_markdown call with hostile mergeable value must still escape table chars.
        manifest = self.mod.build_manifest(self.mod.validate_pr_records([]), source="a`b\\c|d\ne")
        manifest["excluded"] = [
            {
                "number": 8,
                "title": "t",
                "mergeable": "CONFLICTING|bad`x",
                "ci_pass": 0,
                "ci_fail": 1,
                "ci_pend": 0,
                "reasons": ["ci_fail=1"],
            }
        ]
        md = self.mod.render_markdown(manifest)
        # Source uses CommonMark multi-backtick code span without backslash escaping.
        self.assertIn("- **Source:** ``a`b\\c|d e``", md)
        self.assertIn(r"| #8 | t | CONFLICTING\|bad\`x | 0/1/0 | ci_fail=1 |", md)

    def test_19_virtio_blk_underscore_and_hyphen_lanes(self) -> None:
        for path in ("crates/virtio_blk/src/lib.rs", "crates/virtio-blk/src/lib.rs", "misc/virtio_blk.rs"):
            with self.subTest(path=path):
                primary, matched = self.mod.classify_pr_lanes([path])
                self.assertEqual(primary, "storage")
                self.assertIn("storage", matched)

    def test_20_live_gh_empty_mergeable_and_malformed_json(self) -> None:
        gh_payload = [
            {
                "number": 601,
                "title": "Empty mergeable",
                "headRefName": "feat/empty-m",
                "files": [{"path": "docs/README.md"}],
                "statusCheckRollup": [],
                "mergeable": "",
            },
            {
                "number": 602,
                "title": "Whitespace mergeable",
                "headRefName": "feat/ws-m",
                "files": [{"path": "docs/OTHER.md"}],
                "statusCheckRollup": [],
                "mergeable": "   ",
            },
        ]
        ok_proc = subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=json.dumps(gh_payload).encode("utf-8"), stderr=b""
        )
        with mock.patch.object(subprocess, "run", return_value=ok_proc):
            rc, out, err = self._run_cli(["--live-gh"])
        self.assertEqual(rc, 0, err)
        manifest = json.loads(out)
        self.assertEqual([p["mergeable"] for p in manifest["waves"][0]["prs"]], ["UNKNOWN", "UNKNOWN"])

        bad_json_proc = subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=b"{bad", stderr=b""
        )
        with mock.patch.object(subprocess, "run", return_value=bad_json_proc):
            rc_bad, _, err_bad = self._run_cli(["--live-gh"])
        self.assertNotEqual(rc_bad, 0)
        self.assertIn("malformed JSON", err_bad)

        bad_utf8_proc = subprocess.CompletedProcess(
            args=["gh"], returncode=0, stdout=b"\xff\xfe", stderr=b""
        )
        with mock.patch.object(subprocess, "run", return_value=bad_utf8_proc):
            rc_u, _, err_u = self._run_cli(["--live-gh"])
        self.assertNotEqual(rc_u, 0)
        self.assertIn("UTF-8", err_u)

    def test_21_output_empty_directory_and_file_parent_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            inp = self._write_json(d, "empty.json", [])

            # Empty string and whitespace-only --output must fail cleanly, not print to stdout.
            for bad_out in ("", "   "):
                with self.subTest(output=bad_out):
                    rc, out, err = self._run_cli(["--input", str(inp), "--output", bad_out])
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(out, "")
                    self.assertIn("--output", err)

            # Existing directory as --output
            out_dir = Path(d) / "adir"
            out_dir.mkdir()
            rc_dir, _, err_dir = self._run_cli(["--input", str(inp), "--output", str(out_dir)])
            self.assertNotEqual(rc_dir, 0)
            self.assertIn("failed to write output", err_dir)

            # Existing regular file as parent directory of --output
            blocker = Path(d) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            rc_p, _, err_p = self._run_cli(
                ["--input", str(inp), "--output", str(blocker / "manifest.json")]
            )
            self.assertNotEqual(rc_p, 0)
            self.assertIn("failed to write output", err_p)

    def test_22_numeric_validation_and_normalize_path_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bad_records = [
                ("number=0", make_pr(0, [])),
                ("number=-5", make_pr(-5, [])),
                ("number=True", make_pr(True, [])),  # type: ignore[arg-type]
                ("ci_pass=-1", make_pr(1, [], ci_pass=-1)),
                ("ci_fail=-2", make_pr(1, [], ci_fail=-2)),
                ("ci_pend=-3", make_pr(1, [], ci_pend=-3)),
            ]
            for label, rec in bad_records:
                with self.subTest(case=label):
                    inp = self._write_json(d, "bad.json", [rec])
                    rc, _, err = self._run_cli(["--input", str(inp)])
                    self.assertNotEqual(rc, 0)
                    self.assertTrue(err.startswith("error:"), err)

        # normalize_path trims whitespace, converts backslashes, strips leading slash.
        self.assertEqual(
            self.mod.normalize_path(r"  /kernel\src\\main.rs  ", "test"),
            "kernel/src/main.rs",
        )
        self.assertEqual(
            self.mod.normalize_path(r"  \./servers/sexnet\src/main.rs ", "test"),
            "servers/sexnet/src/main.rs",
        )
        for bad_path in ("", "   ", "/", ".", "./"):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(self.mod.ManifestError):
                    self.mod.normalize_path(bad_path, "test")


if __name__ == "__main__":
    unittest.main()
