#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for sharded CI host regressions (`scripts/ci/host_shard.py` & `ci.yml`)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import host_shard  # noqa: E402


def parse_yaml(source: str) -> dict:
    """Parse YAML via Ruby Psych (standard on SexOS host and CI images)."""
    parsed = subprocess.run(
        [
            "ruby",
            "-rjson",
            "-rpsych",
            "-e",
            "STDOUT.write(JSON.generate(Psych.safe_load(STDIN.read, aliases: true)))",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return json.loads(parsed.stdout)


def workspace_crates() -> dict[str, tuple[Path, dict]]:
    """Return mapping of workspace package name -> (crate_dir, parsed Cargo.toml)."""
    ws = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    out: dict[str, tuple[Path, dict]] = {}
    for pattern in ws.get("workspace", {}).get("members", []):
        for crate_dir in sorted(ROOT.glob(pattern)):
            manifest = crate_dir / "Cargo.toml"
            if not manifest.is_file():
                continue
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
            name = data.get("package", {}).get("name")
            if name:
                out[name] = (crate_dir, data)
    return out


def count_rust_tests(crate_dir: Path) -> int:
    total = 0
    for rs in crate_dir.rglob("*.rs"):
        if "target" in rs.parts:
            continue
        text = rs.read_text(encoding="utf-8", errors="replace")
        total += len(re.findall(r"#\[(?:core::prelude::v1::)?test\]", text))
    return total


# Complete set of 129 baseline runnable step IDs migrated from monolithic `host`.
EXPECTED_BASELINE_STEP_IDS: frozenset[str] = frozenset(
    {
        # Shard 0
        "root-allowlist",
        "sexbuild-host-tests",
        "rustfmt-component",
        "host-proof-regressions",
        "abi-freeze",
        "record-pool-gate",
        "program-pool-gate",
        "boot-fb-inventory-gate",
        "iommu-gate",
        "lanes-gate",
        "ipc-v2-gate",
        "ipc-fastpath-gate",
        "kms-gate",
        "amd-accel-gate",
        "nvidia-gsp-gate",
        "satin-gate",
        "hotplug-gate",
        "sexdrive-dma-gate",
        "raid-gate",
        "hwdb-gate",
        "sof-gate",
        "acp-gate",
        "world-leaf-gate",
        "laptop-parts-gate",
        "pdx-audio-dsp",
        "pdx-ruffle",
        "pdx-nvk-sender",
        "driver-sdk-gate",
        "usb-isoch-gate",
        "sex-gate-pku",
        "crash-log-gate",
        "climax-gate",
        "wifi-intel-gate",
        "wifi-rtw-gate",
        "bt-gate",
        "thunderbolt-gate",
        "power-acpi-gate",
        "drag-vm-gate",
        "sex-laptop",
        "sex-amd-pm",
        "sex-hid-touch",
        "sex-i2c-dw",
        "sex-pcipm",
        "sex-idle-suspend",
        # Shard 1
        "display-decor-gate",
        "display-modules-gate",
        "scheduler-deadline-gate",
        "silkbar-idle-wake",
        "velvet-weft",
        "input-modules-gate",
        "program-heap-limit-gate",
        "desktop-recording-gate",
        "recorder-custom-target-check",
        "desktop-capture-gate",
        "sex-html",
        "leather-samples",
        "autofill-gate",
        "chastity-gate",
        "settings-gate",
        "sex-egui",
        "vegavis",
        "weft-abacus-sexport-valentine",
        "sex-pkg",
        "spreadeagle-docroundtrip",
        "sex-keymap",
        "sex-font-icons-theme",
        "sex-shape",
        "shuttle-gate",
        "loom-core",
        "vellum-edit",
        "gaze-codecs",
        "pdf-vellum",
        "sex-codecs-gate",
        "aftercare-core",
        "aftercare-app",
        "sex-archive",
        "burlesque-gate",
        "sex-ime",
        "voyeur",
        "sex-mesh",
        "pdx-screen-share",
        "tatami-settings",
        "denim",
        "sex-rfb",
        "multipass-shibari-leeloo",
        "sex-mail",
        "batik-gate",
        # Shard 2
        "moan-weft",
        "moan-plugin-open",
        "moan-export-oracle",
        "rtc-host-gate",
        "sex-rtc-ffmpeg",
        "moan-host-gate",
        "sound-host-gate",
        "qupid-host-gate",
        "sex-kodi",
        "polyamour-3d",
        "cabaret-filigree-moan-voice",
        "whisper-voice-a11y",
        "sex-splice",
        "splicy-host-gate",
        "splicy-export-ffmpeg",
        "kaleidoscope-mediarecorder",
        "serenade-host-gate",
        "flash-host-gate",
        "sex-webaudio",
        # Shard 3
        "volumes-host-gate",
        "sex-shields",
        "sex-extensions",
        "sex-cobrowse",
        "sex-x9-offload",
        "sex-disk-lib",
        "sex-ntp",
        "sexfs-repair-versions",
        "sexfs-model-gate",
        "corset-host-gate",
        "corset-plans",
        "sex-net-lib",
        "sex-sdp-ice",
        "http2-alpn",
        "wireguard-ssh-sexgate",
        "loom-remote",
        "sex-diskimage",
        "sex-torrent",
        "swingers-host-gate",
        "needle-print",
        "sex-js-baseline-jit",
        "quickjs-parser-diff",
        "web-viewport-kaleidoscope",
    }
)


class TestHostShardWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ci_source = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        cls.workflow = parse_yaml(cls.ci_source)
        cls.jobs = cls.workflow["jobs"]

    def test_workflow_yaml_and_host_aggregator_contract(self) -> None:
        """Exact `Host regressions` check name, `host` job id, and 4-way `host-shard` matrix."""
        self.assertIn("host-shard", self.jobs)
        self.assertIn("host", self.jobs)

        shard_job = self.jobs["host-shard"]
        agg_job = self.jobs["host"]

        # Exact required check name and job id preserved.
        self.assertEqual(agg_job["name"], "Host regressions")
        self.assertEqual(agg_job["needs"], ["changes", "host-shard"])
        agg_if = agg_job["if"]
        self.assertIn("always()", agg_if)
        self.assertIn("needs.changes.outputs.scope == 'full'", agg_if)
        self.assertIn("needs.changes.outputs.scope == 'lite'", agg_if)

        # Aggregator command exits 0 only on `success`, non-zero on failure/cancelled/skipped.
        agg_run = agg_job["steps"][0]["run"]
        self.assertIn("needs.host-shard.result", agg_run)
        for result, expected_rc in (("success", 0), ("failure", 1), ("cancelled", 1), ("skipped", 1)):
            cmd = agg_run.replace("${{ needs.host-shard.result }}", result)
            proc = subprocess.run(["bash", "-eo", "pipefail", "-c", cmd], capture_output=True, text=True)
            self.assertEqual(proc.returncode, expected_rc, f"result={result!r}")

        # 4-way matrix and fail-fast: false.
        self.assertEqual(shard_job["needs"], "changes")
        self.assertEqual(shard_job["strategy"]["matrix"]["shard"], [0, 1, 2, 3])
        self.assertIs(shard_job["strategy"]["fail-fast"], False)
        self.assertEqual(shard_job["name"], "Host regressions (${{ matrix.shard }}/4)")

        # Checkout timeout+retry guard (#2048) preserved on every shard.
        steps = shard_job["steps"]
        checkouts = [s for s in steps if s.get("uses") == "actions/checkout@v4"]
        self.assertEqual(len(checkouts), 2)
        self.assertEqual(checkouts[0].get("timeout-minutes"), 5)
        self.assertIs(checkouts[0].get("continue-on-error"), True)
        self.assertEqual(checkouts[1].get("timeout-minutes"), 5)
        self.assertTrue(any(s.get("run") == "rm -rf .git" for s in steps))

        # Per-shard target cache with fallback to legacy `host` cache.
        setup = [s for s in steps if s.get("uses") == "./.github/actions/setup"]
        self.assertEqual(len(setup), 1)
        self.assertEqual(setup[0]["with"]["qemu"], "false")
        self.assertEqual(setup[0]["with"]["target-cache"], "host-${{ matrix.shard }}")
        self.assertEqual(setup[0]["with"]["target-cache-fallback"], "host")

        save = [s for s in steps if s.get("uses") == "./.github/actions/save-target"]
        self.assertEqual(len(save), 1)
        self.assertEqual(save[0]["with"]["target-cache"], "host-${{ matrix.shard }}")

        # Runner invocation uses scripts/ci/host_shard.py --shard ${{ matrix.shard }}/4.
        self.assertTrue(
            any(
                "python3 scripts/ci/host_shard.py --shard ${{ matrix.shard }}/4" in s.get("run", "")
                for s in steps
            )
        )

        # quickjs-parser-proof artifact upload gated to QUICKJS_ARTIFACT_SHARD.
        uploads = [s for s in steps if s.get("uses") == "actions/upload-artifact@v4"]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0]["with"]["name"], "quickjs-parser-proof")
        self.assertIn(f"matrix.shard == {host_shard.QUICKJS_ARTIFACT_SHARD}", uploads[0]["if"])

    def test_build_job_needs_and_scope_matrix_compatibility(self) -> None:
        """`build` job lists both `host-shard` and `host` and evaluates all 5 scopes accurately."""
        build_job = self.jobs["build"]
        needs = build_job["needs"]
        self.assertIn("host-shard", needs)
        self.assertIn("host", needs)
        self.assertEqual(set(needs), set(self.jobs) - {"build", "sexbuild-parity"})

        # Extract the inline Python gate from `build` and test it across scopes.
        run_script = build_job["steps"][0]["run"]
        m = re.search(r'python3 -c "(.*)"', run_script, re.S)
        self.assertIsNotNone(m, "could not locate build Python check")
        py_template = m.group(1)

        def eval_build(scope: str, results: dict[str, str], llvm: str = "false", skip: str = ",") -> int:
            payload = {k: {"result": v} for k, v in results.items()}
            code = (
                py_template.replace("${{ needs.changes.outputs.scope }}", scope)
                .replace("${{ needs.changes.outputs.llvm }}", llvm)
                .replace("${{ needs.changes.outputs.skip }}", skip)
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=10,
            )
            return proc.returncode

        all_skipped = {j: "skipped" for j in needs}
        all_skipped["changes"] = "success"

        # docs / mirror pass with host-shard and host skipped.
        self.assertEqual(eval_build("docs", dict(all_skipped)), 0)
        self.assertEqual(eval_build("mirror", dict(all_skipped)), 0)

        # smoke requires only image.
        smoke = dict(all_skipped, image="success")
        self.assertEqual(eval_build("smoke", smoke), 0)

        # lite requires host-shard, host, truth, image.
        lite_ok = dict(all_skipped, **{"host-shard": "success", "host": "success", "truth": "success", "image": "success"})
        self.assertEqual(eval_build("lite", lite_ok), 0)

        # lite fails if host-shard fails or is skipped.
        self.assertNotEqual(eval_build("lite", dict(lite_ok, **{"host-shard": "failure"})), 0)
        self.assertNotEqual(eval_build("lite", dict(lite_ok, **{"host-shard": "skipped"})), 0)
        self.assertNotEqual(eval_build("lite", dict(lite_ok, host="failure")), 0)

        # full requires every non-skipped job.
        full_ok = {j: "success" for j in needs}
        self.assertEqual(eval_build("full", full_ok, llvm="true"), 0)
        self.assertNotEqual(eval_build("full", dict(full_ok, **{"host-shard": "failure"}), llvm="true"), 0)
        self.assertNotEqual(eval_build("full", dict(full_ok, host="failure"), llvm="true"), 0)


class TestHostShardPartitionAndBaseline(unittest.TestCase):
    def test_disjoint_exhaustive_4_way_partition_and_zero_dropped_baseline_steps(self) -> None:
        ids = [s.step_id for s in host_shard.HOST_STEPS]
        self.assertEqual(len(ids), len(set(ids)), "duplicate step_id in HOST_STEPS")

        baseline_ids = {s.step_id for s in host_shard.HOST_STEPS if s.origin == "baseline"}
        self.assertEqual(
            baseline_ids,
            EXPECTED_BASELINE_STEP_IDS,
            f"baseline drift: missing={EXPECTED_BASELINE_STEP_IDS - baseline_ids}, "
            f"extra={baseline_ids - EXPECTED_BASELINE_STEP_IDS}",
        )
        self.assertEqual(len(baseline_ids), 129)

        seen_in_plans: list[str] = []
        for shard in range(host_shard.SHARD_COUNT):
            steps = host_shard.steps_for_shard(shard)
            self.assertGreater(len(steps), 0, f"shard {shard} is empty")
            plan = host_shard.build_execution_plan(shard)
            self.assertGreater(len(plan), 0, f"shard {shard} has no execution units")
            for unit in plan:
                seen_in_plans.extend(unit.step_ids)
                # Every generated command must be valid bash syntax.
                chk = subprocess.run(["bash", "-n"], input=unit.command, text=True, capture_output=True)
                self.assertEqual(chk.returncode, 0, f"bash -n failed for {unit.label}: {chk.stderr}")

        self.assertEqual(len(seen_in_plans), len(set(seen_in_plans)), "step executed in multiple shards/units")
        self.assertEqual(set(seen_in_plans), set(ids), "plan dropped or invented step IDs")

    def test_critical_env_vars_flags_scripts_and_ordering_preserved(self) -> None:
        all_cmds_by_shard = {
            sh: "\n".join(u.command for u in host_shard.build_execution_plan(sh))
            for sh in range(host_shard.SHARD_COUNT)
        }
        all_cmds = "\n".join(all_cmds_by_shard.values())

        required_tokens = [
            "SATIN_ORACLE=required bash scripts/satin_host_gate.sh",
            "MOAN_OPEN_PLUGINS_REQUIRED=1 cargo test --locked -p moan-plugin",
            "SEX_RTC_REQUIRE_FFMPEG=1 cargo test --locked -p sex-rtc",
            "SEXOS_RECORDER=1 RUSTFLAGS=",
            "-Z build-std=core,compiler_builtins,alloc",
            "SEXOS_MEDIA_HOST_FFMPEG=1 cargo test --locked -p sex-media --test live",
            "SEXOS_REQUIRE_H2=1 cargo test --locked -p sex-http --lib h2",
            "SEXOS_REQUIRE_H2=1 cargo test --locked -p sex-tls --features open-web --lib alpn",
            "SEXJS_NATIVE=0 cargo test --release -p sex-js --features baseline-jit",
            "SEXJS_NATIVE=1 cargo test --release -p sex-js --features baseline-jit",
            "quickjs_parser_continuations_gate.py",
            "cargo test --locked -p gaze-codecs --all-features",
            "cargo test --locked -p weft --features color-emoji",
            "cargo test --locked -p sex-shape --features shaping",
            "cargo test --locked -p sex-archive --features std",
            "cargo test --locked -p sex-gate -- --nocapture",
            "cargo test --locked --release -p sex-shields",
            "cargo test --locked --release -p sexfs --features repair --lib",
            "cargo test --locked --offline -p kaleidoscope --no-default-features --release",
        ]
        for token in required_tokens:
            self.assertIn(token, all_cmds, f"missing required token: {token}")

        # Every script referenced in HOST_STEPS must exist on disk.
        for script_rel in sorted(set(re.findall(r"scripts/[\w/.-]+\.(?:sh|py)", all_cmds))):
            self.assertTrue((ROOT / script_rel).is_file(), f"referenced script missing: {script_rel}")

        # Ordering invariants within shards:
        s0_ids = [s.step_id for s in host_shard.steps_for_shard(0)]
        self.assertLess(s0_ids.index("rustfmt-component"), s0_ids.index("host-proof-regressions"))

        s2_ids = [s.step_id for s in host_shard.steps_for_shard(2)]
        self.assertLess(s2_ids.index("moan-export-oracle"), s2_ids.index("rtc-host-gate"))
        self.assertLess(s2_ids.index("moan-export-oracle"), s2_ids.index("sex-rtc-ffmpeg"))

        s3_ids = [s.step_id for s in host_shard.steps_for_shard(host_shard.QUICKJS_ARTIFACT_SHARD)]
        self.assertIn("quickjs-parser-diff", s3_ids)

    def test_blind_crates_and_workspace_coverage_drift(self) -> None:
        ws = workspace_crates()
        all_cmds = "\n".join(
            u.command
            for sh in range(host_shard.SHARD_COUNT)
            for u in host_shard.build_execution_plan(sh)
        )

        # Every batched cargo package must be a real workspace member.
        for step in host_shard.HOST_STEPS:
            for pkg in step.packages:
                self.assertIn(pkg, ws, f"step {step.step_id} references non-workspace crate {pkg!r}")

        # Every newly added blind crate must exist in workspace, contain #[test]s,
        # avoid host-broken `sex-app` default `heap` feature, and appear in planned commands.
        self.assertEqual(len(host_shard.ADDED_BLIND_CRATES), 51)
        self.assertEqual(list(host_shard.ADDED_BLIND_CRATES), sorted(host_shard.ADDED_BLIND_CRATES))
        self.assertIn("zebra-satin", host_shard.ADDED_BLIND_CRATES)
        total_new_tests = 0
        for pkg in host_shard.ADDED_BLIND_CRATES:
            self.assertIn(pkg, ws, f"blind crate {pkg!r} missing from workspace")
            crate_dir, manifest = ws[pkg]
            n_tests = count_rust_tests(crate_dir)
            self.assertGreater(n_tests, 0, f"blind crate {pkg!r} has 0 #[test]s")
            total_new_tests += n_tests

            # Must not pull sex-app with default features (`heap` global allocator).
            sex_app_dep = (manifest.get("dependencies") or {}).get("sex-app")
            if isinstance(sex_app_dep, dict):
                self.assertIs(
                    sex_app_dep.get("default-features"),
                    False,
                    f"blind crate {pkg!r} pulls sex-app with default heap feature",
                )
            elif sex_app_dep is not None:
                self.fail(f"blind crate {pkg!r} pulls sex-app with default features")

            self.assertRegex(
                all_cmds,
                rf"(?:-p|--package)\s+{re.escape(pkg)}\b",
                f"blind crate {pkg!r} missing from planned cargo test commands",
            )
        self.assertGreaterEqual(total_new_tests, 1040)

        # zebra-satin was re-enabled after #2199 fixed sim_model.rs greedy batch stop
        # selection; verify it runs in release mode (batched) with zero --skip flags.
        zebra_dir, _ = ws["zebra-satin"]
        sim_model = (zebra_dir / "tests" / "sim_model.rs").read_text(encoding="utf-8")
        self.assertIn("fn greedy_batch_16_matches_sequential_on_simulated_gpu()", sim_model)
        self.assertIn("assert_eq!(res2.ran, stop_idx + 1);", sim_model)
        s0_release_cmds = "\n".join(
            u.command for u in host_shard.build_execution_plan(0) if "--release" in u.command
        )
        self.assertIn("-p zebra-satin", s0_release_cmds)
        self.assertNotIn("--skip", all_cmds)

        # Verify each excluded crate's documented exclusion condition still holds (drift guard).
        self.assertEqual(
            set(host_shard.EXCLUDED_BLIND_CRATES),
            {
                "sex-gamepad",
                "sex-sdl",
                "qupid-player",
                "sex-app",
                "sex-crossdress-vk",
                "sex-image",
                "sex-libc",
                "sex-std",
                "sexshop",
                "tether-bridge",
            },
        )
        self.assertTrue(set(host_shard.ADDED_BLIND_CRATES).isdisjoint(host_shard.EXCLUDED_BLIND_CRATES))

        self.assertNotIn("sex-gamepad", ws)
        self.assertTrue((ROOT / "scripts" / "tests" / "test_sex_gamepad.py").is_file())

        sdl_dir, sdl_toml = ws["sex-sdl"]
        self.assertNotIn("sex-fpkit", sdl_toml.get("dependencies") or {})
        self.assertIn("pub use sex_fpkit::sdl_bridge;", (sdl_dir / "src" / "lib.rs").read_text(encoding="utf-8"))

        _, qupid_toml = ws["qupid-player"]
        qupid_sex_app = (qupid_toml.get("dependencies") or {}).get("sex-app", {})
        self.assertIsNot(qupid_sex_app.get("default-features"), False)

        sex_app_dir, sex_app_toml = ws["sex-app"]
        self.assertIn("heap", (sex_app_toml.get("features") or {}).get("default", []))
        self.assertIn("core::arch::asm!", (sex_app_dir / "src" / "lib.rs").read_text(encoding="utf-8"))

        for x86_pal in ("sex-libc", "sex-std"):
            _, pal_toml = ws[x86_pal]
            self.assertIn("sex-app", pal_toml.get("dependencies") or {})

        vk_dir, _ = ws["sex-crossdress-vk"]
        self.assertIn(
            'target_os = "linux"',
            (vk_dir / "tests" / "cell.rs").read_text(encoding="utf-8"),
        )

        img_dir, _ = ws["sex-image"]
        img_simd = (img_dir / "src" / "simd.rs").read_text(encoding="utf-8")
        self.assertIn('std::is_x86_feature_detected!("avx2")', img_simd)
        self.assertIn('std::is_x86_feature_detected!("ssse3")', img_simd)

        self.assertIn("sexshop", ws)
        tb_dir, _ = ws["tether-bridge"]
        self.assertIn(
            "fn answers_find_for_app_only()",
            (tb_dir / "src" / "discovery.rs").read_text(encoding="utf-8"),
        )

        for excl in host_shard.EXCLUDED_BLIND_CRATES:
            self.assertNotRegex(
                all_cmds,
                rf"(?:-p|--package)\s+{re.escape(excl)}\b",
                f"excluded crate {excl!r} unexpectedly appears in planned commands",
            )

    def test_cli_list_dry_run_json_and_validation(self) -> None:
        script = str(ROOT / "scripts" / "ci" / "host_shard.py")
        # --verify
        v = subprocess.run([sys.executable, script, "--verify"], capture_output=True, text=True, check=True)
        self.assertIn("VERIFY OK:", v.stdout)

        # --json
        j = subprocess.run([sys.executable, script, "--json"], capture_output=True, text=True, check=True)
        data = json.loads(j.stdout)
        self.assertEqual(data["shard_count"], 4)
        self.assertEqual(data["total_baseline_steps"], 129)
        self.assertEqual(data["total_blind_crate_steps"], 51)
        self.assertEqual(set(data["shards"]), {"0", "1", "2", "3"})

        # --list
        lst = subprocess.run([sys.executable, script, "--list"], capture_output=True, text=True, check=True)
        for sh in range(4):
            self.assertIn(f"Shard {sh}/4 ({host_shard.SHARD_DOMAINS[sh]})", lst.stdout)

        # --dry-run across all 4 shards
        for sh in range(4):
            dr = subprocess.run(
                [sys.executable, script, "--shard", f"{sh}/4", "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("DRY-RUN", dr.stdout)

        # Invalid shard specs return exit code 2.
        for bad in ("4/4", "-1/4", "0/3", "0", "x/4"):
            res = subprocess.run([sys.executable, script, "--shard", bad, "--dry-run"], capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for --shard {bad!r}")


if __name__ == "__main__":
    unittest.main()
