#!/usr/bin/env python3
"""Unit tests for scripts/ci/research_corpus.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "research_corpus.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def valid_entry(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "test-entry-1",
        "title": "Test Open Research Paper",
        "pillar": "storage_vram_ai",
        "kind": "paper",
        "year": 2026,
        "license": "MIT",
        "url": "https://example.org/paper",
        "summary": "Minimal valid entry for unit testing.",
        "target_consumers": ["soma", "zebra"],
    }
    base.update(overrides)
    return base


class ResearchCorpusTests(unittest.TestCase):
    def test_validate_embedded_json_passes(self) -> None:
        proc = run_cli("--validate", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["valid"])
        self.assertEqual(data["errors"], [])
        self.assertEqual(data["count"], len(data["entries"]))
        self.assertGreaterEqual(data["count"], 18)

        ids = {entry["id"] for entry in data["entries"]}
        expected_ids = {
            "arxiv-2506.10876",
            "arxiv-2507.02135",
            "paper-sparsedvfs-2026",
            "paper-odp-disaggregated-quant-2026",
            "paper-janus-2026",
            "paper-lm-cxd-2026",
            "arxiv-2611.33148",
            "paper-kverus-2026",
            "paper-vericoding-benchmarks-2025",
            "paper-kapilot-harnessllm-2026",
            "paper-cuverflo-2026",
            "paper-erim-2019",
            "paper-hodor-2019",
            "paper-flexos-2022",
            "paper-cherios-2020",
            "paper-agentsos-aegis-2026",
        }
        self.assertTrue(expected_ids.issubset(ids), f"missing: {expected_ids - ids}")

    def test_filter_by_pillar(self) -> None:
        for pillar in (
            "thermodynamics_dvfs",
            "storage_vram_ai",
            "vericoding_formal_proofs",
            "sasos_transactional_os",
        ):
            proc = run_cli("--pillar", pillar, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertGreater(data["count"], 0, pillar)
            self.assertTrue(all(e["pillar"] == pillar for e in data["entries"]))

    def test_filter_by_kind(self) -> None:
        for kind in ("paper", "dataset", "repo"):
            proc = run_cli("--kind", kind, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertGreater(data["count"], 0, kind)
            self.assertTrue(all(e["kind"] == kind for e in data["entries"]))

    def test_filter_by_license_allowlist(self) -> None:
        proc = run_cli("--license-allowlist", "MIT,Apache-2.0", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertGreater(data["count"], 0)
        self.assertTrue(all(e["license"] in {"MIT", "Apache-2.0"} for e in data["entries"]))

    def test_markdown_output_stability(self) -> None:
        p1 = run_cli("--pillar", "vericoding_formal_proofs", "--markdown")
        p2 = run_cli("--pillar", "vericoding_formal_proofs", "--markdown")
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p1.stdout, p2.stdout)
        self.assertIn("# SexOS Research & Open Training Corpus Registry", p1.stdout)
        self.assertIn("| ID | Year | Pillar | Kind | License | Title | URL |", p1.stdout)
        self.assertIn("`paper-kverus-2026`", p1.stdout)

    def test_from_json_rejects_null_item(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump([None], tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate", "--json")
            self.assertEqual(proc.returncode, 1)
            data = json.loads(proc.stdout)
            self.assertFalse(data["valid"])
            self.assertIn("expected object, got NoneType", data["errors"][0])
        finally:
            path.unlink(missing_ok=True)

    def test_from_json_rejects_http_url(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump([valid_entry(url="http://example.org/insecure")], tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("https://", proc.stderr)
        finally:
            path.unlink(missing_ok=True)

    def test_from_json_rejects_unknown_license(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump([valid_entry(license="Proprietary-All-Rights-Reserved")], tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("allowlist", proc.stderr)
        finally:
            path.unlink(missing_ok=True)

    def test_from_json_rejects_duplicate_ids(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump([valid_entry(id="dup-1"), valid_entry(id="dup-1")], tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("duplicate id 'dup-1'", proc.stderr)
        finally:
            path.unlink(missing_ok=True)

    def test_from_json_rejects_non_array_root(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"entries": []}, tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("JSON array", proc.stderr)
        finally:
            path.unlink(missing_ok=True)

    def test_from_json_rejects_bool_year(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump([valid_entry(year=True)], tf)
            path = Path(tf.name)
        try:
            proc = run_cli("--from-json", str(path), "--validate")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("year", proc.stderr)
        finally:
            path.unlink(missing_ok=True)

    def test_argument_parser_exits_1_on_usage_error(self) -> None:
        proc = run_cli("--pillar", "nonexistent_pillar")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("error:", proc.stderr)

    def test_empty_license_allowlist_exits_1(self) -> None:
        proc = run_cli("--license-allowlist", " , ")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("at least one license", proc.stderr)


if __name__ == "__main__":
    unittest.main()
