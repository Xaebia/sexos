"""Unit tests for scripts/ci/dataset_flywheel.py."""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "dataset_flywheel.py"

SPEC = importlib.util.spec_from_file_location("dataset_flywheel", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
df = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(df)


def _make_record(
    episode_id: str = "ep-001",
    *,
    domain: str = "rust",
    task: str = "Fix borrow checker error in allocator freelist",
    reasoning_summary: str = (
        "Inspected the freelist pop path and found overlapping mutable borrows "
        "across the node pointer swap; split the borrow scope and verified tests pass."
    ),
    actions: list[object] | None = None,
    command: str = "cargo test -p sex-alloc",
    passed: bool = True,
    repaired: bool | None = None,
    license_name: str | None = "MIT",
) -> dict[str, object]:
    if actions is None:
        actions = [
            {
                "action": "cargo test -p sex-alloc",
                "observation": "error[E0499]: cannot borrow *self as mutable more than once",
                "repaired": False,
            },
            {
                "action": "edit freelist.rs and re-run cargo test -p sex-alloc",
                "observation": "test result: ok. 14 passed; 0 failed; 0 ignored",
                "repaired": True,
            },
        ]
    rec: dict[str, object] = {
        "episode_id": episode_id,
        "domain": domain,
        "task": task,
        "reasoning_summary": reasoning_summary,
        "actions": actions,
        "verifier": {"command": command, "passed": passed},
    }
    if repaired is not None:
        rec["repaired"] = repaired
    if license_name is not None:
        rec["license"] = license_name
    return rec


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in records) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _fake_pem(label: str, body: str = "MIIEowIBAAKCAQEAtestkeymaterial1234567890") -> str:
    return f"-----BEGIN {label}-----\n{body}\n-----END {label}-----"


def _fake_secrets() -> dict[str, str]:
    # Constructed dynamically to avoid tripping static secret scanners.
    return {
        "openai": "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWx",
        "anthropic": "sk-" + "ant-" + "ZyXwVuTsRqPoNmLkJiHgFeDc",
        "github": "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2",
        "gh_pat": "github_pat_" + "11AA22BB33CC44DD55EE66FF",
        "aws": "AKIA" + "IOSFODNN7EXAMPLE",
        "google": "AIza" + "SyDummyKeyMaterial0123456789abcdef",
        "slack": "xoxb-" + "1234567890-abcdef1234",
        "email": "alice.smith+dev" + "@" + "example-corp.org",
        "ipv4": "203.0.113.42",
        "mac_home": "/Users/" + "secretalice",
        "linux_home": "/home/" + "secretbob",
        "pem_generic": _fake_pem("PRIVATE KEY", "GENERICKEYMATERIAL987654"),
        "pem_rsa": _fake_pem("RSA PRIVATE KEY", "RSAKEYMATERIAL1234567890"),
        "pem_openssh": _fake_pem("OPENSSH PRIVATE KEY", "OPENSSHKEYMATERIAL112233"),
        "pem_ec": _fake_pem("EC PRIVATE KEY", "ECKEYMATERIAL4455667788"),
        "pem_encrypted": _fake_pem("ENCRYPTED PRIVATE KEY", "ENCKEYMATERIAL99001122"),
    }


class DatasetFlywheelTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_schema_validation_accepts_valid_and_rejects_missing_fields(self) -> None:
        valid = _make_record("ep-valid")
        invalid_cases = [
            {k: v for k, v in _make_record("e1").items() if k != "episode_id"},
            {k: v for k, v in _make_record("e2").items() if k != "task"},
            {k: v for k, v in _make_record("e3").items() if k != "reasoning_summary"},
            {**_make_record("e4"), "actions": []},
            {**_make_record("e5"), "actions": "not-a-list"},
            {**_make_record("e6"), "verifier": {"passed": True}},
            {**_make_record("e7"), "verifier": {"command": "pytest", "passed": 1}},
            {**_make_record("e8"), "verifier": {"command": "pytest", "passed": "true"}},
            {**_make_record("e9"), "verifier": "cargo test"},
            {**_make_record("e10"), "domain": 42},
        ]
        src = _write_jsonl(self.tmp / "in.jsonl", [valid, *invalid_cases])
        out = self.tmp / "out"
        manifest = df.run_flywheel([src], out)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["rejection_reasons"]["schema_invalid"], len(invalid_cases))

    def test_verifier_failed_rejected_by_default_and_kept_with_include_failed(self) -> None:
        ok_rec = _make_record("ep-ok", passed=True)
        fail_rec = _make_record("ep-fail", task="Attempted failing patch", passed=False)
        src = _write_jsonl(self.tmp / "in.jsonl", [ok_rec, fail_rec])

        m_default = df.run_flywheel([src], self.tmp / "out_default")
        self.assertEqual(m_default["counts"]["accepted"], 1)
        self.assertEqual(m_default["rejection_reasons"]["verifier_failed"], 1)

        m_dpo = df.run_flywheel([src], self.tmp / "out_dpo", include_failed=True)
        self.assertEqual(m_dpo["counts"]["accepted"], 2)
        self.assertEqual(m_dpo["rejection_reasons"]["verifier_failed"], 0)

    def test_license_filtering_allowlist_and_custom_licenses(self) -> None:
        recs = [
            _make_record("e1", task="t1", license_name="MIT"),
            _make_record("e2", task="t2", license_name="apache-2.0"),
            _make_record("e3", task="t3", license_name=None),
            _make_record("e4", task="t4", license_name="GPL-3.0"),
            _make_record("e5", task="t5", license_name="AGPL-3.0"),
            _make_record("e6", task="t6", license_name="proprietary"),
            _make_record("e7", task="t7", license_name="   "),
        ]
        src = _write_jsonl(self.tmp / "in.jsonl", recs)
        m_default = df.run_flywheel([src], self.tmp / "out1")
        self.assertEqual(m_default["counts"]["accepted"], 3)
        self.assertEqual(m_default["rejection_reasons"]["disallowed_license"], 4)

        m_custom = df.run_flywheel([src], self.tmp / "out2", allowed_licenses=("GPL-3.0",))
        self.assertEqual(m_custom["counts"]["accepted"], 2)  # GPL-3.0 + omitted None
        self.assertEqual(m_custom["rejection_reasons"]["disallowed_license"], 5)

    def test_scrub_private_keys_all_variants(self) -> None:
        secrets = _fake_secrets()
        pem_keys = ["pem_generic", "pem_rsa", "pem_openssh", "pem_ec", "pem_encrypted"]
        for name in pem_keys:
            counts: collections.Counter[str] = collections.Counter()
            scrubbed = df.scrub_text(f"prefix\n{secrets[name]}\nsuffix", counts)
            self.assertNotIn("KEYMATERIAL", scrubbed, name)
            self.assertIn("[REDACTED_PRIVATE_KEY]", scrubbed, name)
            self.assertEqual(counts["private_key"], 1, name)

        # Truncated/unclosed header must still redact trailing key material.
        unclosed = "-----BEGIN " + "OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAA"
        counts = collections.Counter()
        scrubbed = df.scrub_text(unclosed, counts)
        self.assertNotIn("b3BlbnNzaC", scrubbed)
        self.assertEqual(scrubbed, "[REDACTED_PRIVATE_KEY]")
        self.assertEqual(counts["private_key"], 1)

    def test_scrub_api_tokens_emails_ipv4_and_home_paths(self) -> None:
        s = _fake_secrets()
        blob = (
            f"tokens: {s['openai']} {s['anthropic']} {s['github']} {s['gh_pat']} "
            f"{s['aws']} {s['google']} {s['slack']} | "
            f"email={s['email']} ip={s['ipv4']} "
            f"mac={s['mac_home']}/repo file://{s['mac_home']}/src/lib.rs "
            f"linux={s['linux_home']}/.config"
        )
        counts: collections.Counter[str] = collections.Counter()
        out = df.scrub_text(blob, counts)
        for key in ("openai", "anthropic", "github", "gh_pat", "aws", "google", "slack", "email", "ipv4", "mac_home", "linux_home"):
            self.assertNotIn(s[key], out, f"leaked {key}")
        self.assertEqual(counts["api_token"], 7)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["ipv4"], 1)
        self.assertEqual(counts["home_path"], 3)

    def test_scrub_avoids_false_positives_and_is_idempotent(self) -> None:
        clean = "version 1.2.3 commit 9080d99ac bad-ip 999.999.999.999 long 1.2.3.4.5"
        counts: collections.Counter[str] = collections.Counter()
        once = df.scrub_text(clean, counts)
        self.assertEqual(once, clean)
        self.assertEqual(sum(counts.values()), 0)

        s = _fake_secrets()
        dirty = f"{s['openai']} {s['email']} {s['ipv4']} {s['mac_home']}/a {s['pem_rsa']}"
        first = df.scrub_text(dirty)
        second_counts: collections.Counter[str] = collections.Counter()
        second = df.scrub_text(first, second_counts)
        self.assertEqual(first, second)
        self.assertEqual(sum(second_counts.values()), 0)

    def test_pre_hash_scrubbing_deduplicates_secret_only_diffs(self) -> None:
        s = _fake_secrets()
        r1 = _make_record(
            "ep-a",
            reasoning_summary=f"Debugged token {s['openai']} at {s['mac_home']}/app from {s['ipv4']} and verified fix passes.",
        )
        r2 = _make_record(
            "ep-b",
            reasoning_summary=f"Debugged token {s['anthropic']} at {s['linux_home']}/app from 198.51.100.7 and verified fix passes.",
        )
        src = _write_jsonl(self.tmp / "in.jsonl", [r1, r2])
        manifest = df.run_flywheel([src], self.tmp / "out")
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["counts"]["duplicates_removed"], 1)
        self.assertGreaterEqual(manifest["pii_scrub_counts"]["api_token"], 2)
        self.assertGreaterEqual(manifest["pii_scrub_counts"]["home_path"], 2)
        self.assertGreaterEqual(manifest["pii_scrub_counts"]["ipv4"], 2)

    def test_exact_deduplication_across_multiple_inputs(self) -> None:
        r1 = _make_record("ep-1", task="Task Alpha")
        r2 = _make_record("ep-2", task="Task Alpha")
        r3 = _make_record("ep-3", task="Task Beta")
        f1 = _write_jsonl(self.tmp / "a.jsonl", [r1, r3])
        f2 = _write_jsonl(self.tmp / "b.jsonl", [r2])
        manifest = df.run_flywheel([f1, f2], self.tmp / "out")
        self.assertEqual(manifest["counts"]["total_lines_read"], 3)
        self.assertEqual(manifest["counts"]["accepted"], 2)
        self.assertEqual(manifest["counts"]["duplicates_removed"], 1)

    def test_quality_score_rewards_repaired_pass_concise_and_observations(self) -> None:
        best = _make_record("best")  # pass + repaired + concise + 2 real obs = 1.0
        no_repair = _make_record(
            "no_repair",
            actions=[
                {"action": "run check", "observation": "warning: unused variable x in module foo"},
                {"action": "run tests", "observation": "test result: ok. 5 passed; 0 failed"},
            ],
        )
        minimal = _make_record(
            "minimal",
            reasoning_summary="Done.",
            actions=["x"],
            passed=False,
        )
        self.assertEqual(df.compute_quality_score(best), 1.0)
        self.assertEqual(df.compute_quality_score(no_repair), 0.75)
        self.assertLess(df.compute_quality_score(minimal), 0.1)

        src = _write_jsonl(self.tmp / "in.jsonl", [best, no_repair, minimal])
        manifest = df.run_flywheel([src], self.tmp / "out", include_failed=True, min_quality=0.8)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["rejection_reasons"]["below_min_quality"], 2)

    def test_quality_score_penalizes_bloated_and_terse_reasoning(self) -> None:
        concise = _make_record("c", reasoning_summary=" ".join(["word"] * 40))
        verbose = _make_record("v", reasoning_summary=" ".join(["word"] * 700))
        terse = _make_record("t", reasoning_summary="ok fix")
        sc = df.compute_quality_score(concise)
        sv = df.compute_quality_score(verbose)
        st = df.compute_quality_score(terse)
        self.assertGreater(sc, sv)
        self.assertGreater(sc, st)

    def test_stratified_split_ratios_and_domain_balance(self) -> None:
        recs = [
            _make_record(f"{dom}-{i}", domain=dom, task=f"Task {dom} #{i}")
            for dom in ("kernel", "net", "ui")
            for i in range(10)
        ]
        src = _write_jsonl(self.tmp / "in.jsonl", recs)
        manifest = df.run_flywheel([src], self.tmp / "out", ratios=(0.8, 0.1, 0.1))
        self.assertEqual(manifest["counts"]["splits"], {"train": 24, "val": 3, "test": 3})
        for dom in ("kernel", "net", "ui"):
            self.assertEqual(manifest["domains"][dom], {"total": 10, "train": 8, "val": 1, "test": 1})

    def test_stratified_split_custom_ratios_and_zero_split(self) -> None:
        recs = [_make_record(f"ep-{i}", domain="rust", task=f"Task {i}") for i in range(10)]
        src = _write_jsonl(self.tmp / "in.jsonl", recs)

        m70 = df.run_flywheel([src], self.tmp / "out70", ratios=df.parse_ratios("70/20/10"))
        self.assertEqual(m70["counts"]["splits"], {"train": 7, "val": 2, "test": 1})

        m100 = df.run_flywheel([src], self.tmp / "out100", ratios=df.parse_ratios("100,0,0"))
        self.assertEqual(m100["counts"]["splits"], {"train": 10, "val": 0, "test": 0})

    def test_determinism_independent_of_input_order(self) -> None:
        recs = [
            _make_record(f"{dom}-{i}", domain=dom, task=f"Unique task {dom} {i}")
            for dom in ("alpha", "beta")
            for i in range(6)
        ]
        f1 = _write_jsonl(self.tmp / "fwd.jsonl", recs)
        f2 = _write_jsonl(self.tmp / "rev.jsonl", list(reversed(recs)))

        m1 = df.run_flywheel([f1], self.tmp / "out1")
        m2 = df.run_flywheel([f2], self.tmp / "out2")
        self.assertEqual(m1["files"], m2["files"])
        for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
            self.assertEqual(
                (self.tmp / "out1" / name).read_bytes(),
                (self.tmp / "out2" / name).read_bytes(),
            )

    def test_manifest_checksums_match_actual_files(self) -> None:
        recs = [_make_record(f"ep-{i}", task=f"Task {i}") for i in range(12)]
        src = _write_jsonl(self.tmp / "in.jsonl", recs)
        out = self.tmp / "out"
        manifest = df.run_flywheel([src], out)
        for name, meta in manifest["files"].items():
            raw = (out / name).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])
            self.assertEqual(len(raw), meta["bytes"])
            actual_lines = len([ln for ln in raw.splitlines() if ln.strip()])
            self.assertEqual(actual_lines, meta["records"])

    def test_malformed_utf8_and_json_do_not_crash(self) -> None:
        src = self.tmp / "dirty.jsonl"
        payload = b"".join(
            [
                b"\xff\xfe\x80invalid utf8 line\n",
                b"   \n",
                b"{not valid json\n",
                b"[1, 2, 3]\n",
                b'"just a string"\n',
                (json.dumps(_make_record("ok-1", task="Valid record")) + "\n").encode("utf-8"),
            ]
        )
        src.write_bytes(payload)
        manifest = df.run_flywheel([src], self.tmp / "out")
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["rejection_reasons"]["invalid_utf8"], 1)
        self.assertEqual(manifest["rejection_reasons"]["malformed_json"], 3)

    def test_empty_input_file_produces_valid_empty_outputs(self) -> None:
        src = self.tmp / "empty.jsonl"
        src.write_bytes(b"\n  \n")
        out = self.tmp / "out"
        manifest = df.run_flywheel([src], out)
        self.assertEqual(manifest["counts"]["total_lines_read"], 0)
        self.assertEqual(manifest["counts"]["accepted"], 0)
        self.assertEqual(manifest["quality"], {"min": 0.0, "max": 0.0, "mean": 0.0})
        empty_sha = hashlib.sha256(b"").hexdigest()
        for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
            self.assertEqual(manifest["files"][name]["sha256"], empty_sha)
            self.assertEqual((out / name).read_bytes(), b"")

    def test_soma_frontier_trajectory_schema_adaptation(self) -> None:
        s = _fake_secrets()
        soma_rec = {
            "schema": "soma.frontier_trajectory/0.1",
            "id": "2026-12-25_test_ep",
            "domain": "sexos-ci",
            "task": f"Fix CI gate failure for {s['email']}",
            "turns": [
                {
                    "role": "assistant",
                    "reasoning_summary": "Diagnosed stale lockfile and updated dependency checksums cleanly.",
                    "action": f"cargo test --manifest-path {s['mac_home']}/repo/Cargo.toml",
                    "observation": "test result: ok. 42 passed; 0 failed",
                    "repaired": True,
                }
            ],
            "verifier": {"gate": "cargo test --locked", "passed": True, "repaired": True},
        }
        src = _write_jsonl(self.tmp / "soma.jsonl", [soma_rec])
        out = self.tmp / "out"
        manifest = df.run_flywheel([src], out)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        combined = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(s["email"], combined)
        self.assertNotIn(s["mac_home"], combined)
        parsed = json.loads(combined.strip())
        self.assertEqual(parsed["episode_id"], "2026-12-25_test_ep")
        self.assertEqual(parsed["verifier"]["command"], "cargo test --locked")

    def test_cli_end_to_end_zero_secret_leak_self_probe(self) -> None:
        s = _fake_secrets()
        # Embed secrets inside keys, values, and even the input file path.
        leaky_dir = self.tmp / "Users" / "secretalice"
        leaky_dir.mkdir(parents=True)
        recs = []
        for i in range(5):
            rec = _make_record(
                f"leak-{i}",
                domain="security",
                task=f"Task {i} using {s['openai']} and {s['aws']}",
                reasoning_summary=(
                    f"Checked {s['mac_home']}/project and {s['linux_home']}/cfg "
                    f"contacting {s['email']} at {s['ipv4']} with {s['github']} "
                    f"and {s['pem_openssh']} then verified unit tests pass."
                ),
                actions=[
                    {
                        "action": f"export KEY={s['gh_pat']}",
                        "observation": f"connected to {s['ipv4']} using {s['google']} and {s['slack']}",
                        "repaired": False,
                    },
                    {
                        f"secret_key_{s['email']}": s["pem_encrypted"],
                        "action": "remove secret and run cargo test",
                        "observation": "test result: ok. 8 passed; 0 failed",
                        "repaired": True,
                    },
                ],
            )
            recs.append(rec)

        src = _write_jsonl(leaky_dir / "trajectories.jsonl", recs)
        out = self.tmp / "cli_out"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--input",
                str(src),
                "--output-dir",
                str(out),
                "--ratios",
                "60/20/20",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads(proc.stdout)
        self.assertEqual(manifest["counts"]["accepted"], 5)
        self.assertEqual(manifest["counts"]["splits"], {"train": 3, "val": 1, "test": 1})

        # Self-probe: zero raw secrets survive anywhere in outputs or manifest.
        output_blobs = [
            (out / name).read_text(encoding="utf-8")
            for name in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json")
        ]
        all_output = "\n".join(output_blobs)
        for label, secret in s.items():
            self.assertNotIn(secret, all_output, f"raw secret leaked: {label}")
        for marker in ("KEYMATERIAL", "secretalice", "secretbob"):
            self.assertNotIn(marker, all_output, f"raw secret marker leaked: {marker}")

    def test_cli_invalid_ratios_and_missing_input_exit_nonzero(self) -> None:
        bad_ratios = subprocess.run(
            [sys.executable, str(SCRIPT), "--input", "x.jsonl", "--output-dir", str(self.tmp / "o"), "--ratios", "50/50"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_ratios.returncode, 0)

        missing = subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(self.tmp / "nope.jsonl"), "--output-dir", str(self.tmp / "o")],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(missing.returncode, 0)

    def test_ipv4_before_trailing_dots_and_ignores_five_octets(self) -> None:
        counts: collections.Counter[str] = collections.Counter()
        text = "host 203.0.113.42. ellipsis 203.0.113.42... five 1.2.3.4.5 bad 999.999.999.999"
        out = df.scrub_text(text, counts)
        self.assertNotIn("203.0.113.42", out)
        self.assertIn("1.2.3.4.5", out)
        self.assertIn("999.999.999.999", out)
        self.assertEqual(out, "host [REDACTED_IP]. ellipsis [REDACTED_IP]... five 1.2.3.4.5 bad 999.999.999.999")
        self.assertEqual(counts["ipv4"], 2)

    def test_scrub_redos_linear_time(self) -> None:
        payloads = [
            "a." * 20000,
            "a@" + "a." * 20000 + "1",
            "a_" * 20000 + "@x.1",
            "1." * 20000,
            ("-----BEGIN " + "PRIVATE KEY-----") * 1000 + ("A" * 50000),
            ("-----BEGIN " + "PRIVATE KEY-----") * 1000 + ("A" * 50000) + ("-----END " + "PRIVATE KEY-----"),
        ]
        for idx, payload in enumerate(payloads):
            t0 = time.perf_counter()
            out = df.scrub_text(payload)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.1, f"ReDoS regression on payload #{idx}: {elapsed:.3f}s")
            if "-----BEGIN " in payload:
                self.assertNotIn("AAAA", out)

    def test_scrub_underscore_adjacent_trailing_hyphen_and_stripe_tokens(self) -> None:
        sk_proj = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWx"
        ghp = "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2"
        aws = "AKIA" + "IOSFODNN7EXAMPLE"
        sk_dash = "sk-" + "12345678901-"
        aiza_dash = "AIza" + "SyDummyKeyMaterial0123456789a-"
        glpat_dash = "glpat-" + "1234567890abcdef-"
        xoxb_dash = "xoxb-" + "1234567890-abcdef-"
        stripe_live = "sk_" + "live_" + "AbCdEfGhIjKlMnOp"
        stripe_test = "sk_" + "test_" + "1234567890abcdef"
        email = "alice" + "@" + "example.com"

        cases = [
            (f"key_{sk_proj}", sk_proj),
            (f"tok_{ghp}", ghp),
            (f"{ghp}_prod", ghp),
            (f"aws_{aws}", aws),
            (f"{aws}_prod", aws),
            (f"{sk_dash} end", sk_dash),
            (f"{aiza_dash} end", aiza_dash),
            (f"{glpat_dash} end", glpat_dash),
            (f"{xoxb_dash} end", xoxb_dash),
            (f"key_{email}_v2", email),
            (f"stripe={stripe_live}", stripe_live),
            (f"stripe={stripe_test}", stripe_test),
        ]
        for text, secret in cases:
            out = df.scrub_text(text)
            self.assertNotIn(secret, out, f"bypass for {text!r} -> {out!r}")

    def test_invalid_ratios_rejected_in_direct_api_calls(self) -> None:
        src = _write_jsonl(self.tmp / "one.jsonl", [_make_record("ep-1")])
        bad_ratios = [
            (0.5, 0.5),
            (0.5, 0.5, 0.0, 0.0),
            (-0.1, 0.6, 0.5),
            (0.0, 0.0, 0.0),
            (float("nan"), 0.5, 0.5),
            (float("inf"), 0.5, 0.5),
            (True, 0.5, 0.5),
        ]
        for bad in bad_ratios:
            with self.assertRaises(ValueError, msg=f"run_flywheel accepted {bad!r}"):
                df.run_flywheel([src], self.tmp / "out", ratios=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"stratified_split accepted {bad!r}"):
                df.stratified_split([], bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"_allocate_quotas accepted {bad!r}"):
                df._allocate_quotas(10, bad)  # type: ignore[arg-type]

    def test_repaired_in_content_hash_and_duplicate_winner_deterministic(self) -> None:
        # Same task/reasoning/actions/verifier, differing only in top-level `repaired`:
        # must NOT collapse into one duplicate.
        base_actions = [{"action": "cargo test", "observation": "test result: ok. 5 passed; 0 failed"}]
        unrepaired = _make_record("ep-u", actions=base_actions, repaired=False)
        repaired = _make_record("ep-r", actions=base_actions, repaired=True)
        src_rep = _write_jsonl(self.tmp / "rep.jsonl", [unrepaired, repaired])
        m_rep = df.run_flywheel([src_rep], self.tmp / "out_rep")
        self.assertEqual(m_rep["counts"]["accepted"], 2)
        self.assertEqual(m_rep["counts"]["duplicates_removed"], 0)

        # Duplicate records with identical content_hash but distinct episode_id must pick
        # the exact same winner regardless of input arrival order.
        dup_a = _make_record("ep-zzz", task="Same task")
        dup_b = _make_record("ep-aaa", task="Same task")
        f_fwd = _write_jsonl(self.tmp / "dup_fwd.jsonl", [dup_a, dup_b])
        f_rev = _write_jsonl(self.tmp / "dup_rev.jsonl", [dup_b, dup_a])
        m_fwd = df.run_flywheel([f_fwd], self.tmp / "out_fwd")
        m_rev = df.run_flywheel([f_rev], self.tmp / "out_rev")
        self.assertEqual(m_fwd["counts"]["accepted"], 1)
        self.assertEqual(m_fwd["counts"]["duplicates_removed"], 1)
        self.assertEqual(m_fwd["files"], m_rev["files"])
        rec_fwd = json.loads((self.tmp / "out_fwd" / "train.jsonl").read_text(encoding="utf-8").strip())
        rec_rev = json.loads((self.tmp / "out_rev" / "train.jsonl").read_text(encoding="utf-8").strip())
        self.assertEqual(rec_fwd["episode_id"], "ep-aaa")
        self.assertEqual(rec_rev["episode_id"], "ep-aaa")

    def test_soma_adaptation_exact_scrub_counts_and_no_duplicate_fields(self) -> None:
        email = "owner" + "@" + "example.org"
        home = "/Users/" + "devperson"
        soma_rec = {
            "schema": "soma.frontier_trajectory/0.1",
            "id": "soma-dedup-1",
            "domain": "sexos-ci",
            "task": "Fix lockfile mismatch",
            "turns": [
                {
                    "role": "assistant",
                    "reasoning_summary": f"Contacted {email} before updating the lockfile checksums cleanly.",
                    "action": f"cargo test --manifest-path {home}/repo/Cargo.toml",
                    "observation": "test result: ok. 12 passed; 0 failed",
                    "repaired": True,
                }
            ],
            "verifier": {"gate": f"cargo test --manifest-path {home}/repo/Cargo.toml", "passed": True, "repaired": True},
        }
        src = _write_jsonl(self.tmp / "soma_exact.jsonl", [soma_rec])
        out = self.tmp / "soma_out"
        manifest = df.run_flywheel([src], out)
        self.assertEqual(manifest["pii_scrub_counts"]["email"], 1)
        self.assertEqual(manifest["pii_scrub_counts"]["home_path"], 2)
        self.assertEqual(manifest["pii_scrub_counts"]["total"], 3)

        parsed = json.loads((out / "train.jsonl").read_text(encoding="utf-8").strip())
        self.assertNotIn("turns", parsed)
        self.assertNotIn("id", parsed)
        self.assertNotIn("gate", parsed["verifier"])
        self.assertEqual(parsed["episode_id"], "soma-dedup-1")
        self.assertIn("command", parsed["verifier"])

    def test_strict_rfc8259_rejects_nan_and_infinity(self) -> None:
        src = self.tmp / "non_rfc.jsonl"
        lines = [
            json.dumps({**_make_record("e-nan"), "score": 0}).replace('"score": 0', '"score": NaN'),
            json.dumps({**_make_record("e-inf"), "score": 0}).replace('"score": 0', '"score": Infinity'),
            json.dumps({**_make_record("e-ninf"), "score": 0}).replace('"score": 0', '"score": -Infinity'),
            json.dumps(_make_record("e-ok", task="Valid RFC-8259 record")),
        ]
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest = df.run_flywheel([src], self.tmp / "rfc_out")
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["rejection_reasons"]["malformed_json"], 3)


if __name__ == "__main__":
    unittest.main()
