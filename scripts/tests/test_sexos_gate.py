# SPDX-License-Identifier: GPL-3.0-only
"""Hermetic unit tests for scripts/lib/sexos_gate.py, scripts/nvk_sync.py,
and the three gate scripts that adopt sexos_gate."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import burlesque_gate
import climax_gate
import frame_time_gate
import nvk_sync
from lib.sexos_gate import (
    parse_tagged_lines,
    require_kv,
    scan_no_crash,
    strip_ansi,
    unwrap_wrapped_lines,
    wait_for_input_ack,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        self.now += dt


class StripAnsiTests(unittest.TestCase):
    def test_strips_csi_osc_and_crlf(self) -> None:
        raw = "\x1b[32m[ok]\x1b[0m \x1b]0;title\x07x=1\r\nline2\r\npart\ra=2"
        self.assertEqual(strip_ansi(raw), "[ok] x=1\nline2\npart a=2")


class ParseTaggedLinesTests(unittest.TestCase):
    def test_ignores_partial_trailing_line_without_newline(self) -> None:
        log = (
            "[batik.control] name=export x=120 y=192\n"
            "[batik.control] name=export x=120 y=1"
        )
        records = parse_tagged_lines(log, "batik.control")
        self.assertEqual(records, [{"name": "export", "x": "120", "y": "192"}])

    def test_single_unterminated_line_returns_empty(self) -> None:
        self.assertEqual(parse_tagged_lines("[foo] a=42", "foo"), [])

    def test_exact_tag_boundaries_and_prefixes(self) -> None:
        log = (
            "[other.tag] a=1\n"
            "[tag.extra] a=2\n"
            "[tag] a=3\n"
            "[123ms] [tag] a=4\n"
            "kernel: [tag] a=5\n"
            "prefix[tag] a=6\n"
        )
        self.assertEqual(
            parse_tagged_lines(log, "tag"),
            [{"a": "3"}, {"a": "4"}, {"a": "5"}],
        )

    def test_quoted_hex_signed_decimal_and_prose_tokens(self) -> None:
        log = (
            '[demo] ok=1 msg="hello \\"world\\"\\n" '
            "note='two words' off=-42 delta=+7 mask=0x1a2B ratio=3.5 bare\n"
        )
        self.assertEqual(
            parse_tagged_lines(log, "demo"),
            [
                {
                    "ok": "1",
                    "msg": 'hello "world"\n',
                    "note": "two words",
                    "off": "-42",
                    "delta": "+7",
                    "mask": "0x1a2B",
                    "ratio": "3.5",
                }
            ],
        )

    def test_unclosed_quote_does_not_swallow_next_line(self) -> None:
        log = '[demo] a=1 msg="unclosed\n[demo] a=2 ok=1\n'
        self.assertEqual(
            parse_tagged_lines(log, "demo"),
            [{"a": "1"}, {"a": "2", "ok": "1"}],
        )

    def test_apostrophe_unclosed_prose_quote_and_glued_closing_quote(self) -> None:
        log = (
            "[demo] don't it's a=1 ok=1\n"
            '[demo] "unclosed prose ok=2\n'
            '[demo] a="x"b=2 ok=3\n'
            "[demo] 'x'trailing=4 ok=4\n"
            '[demo] first\rsecond=5\n'
        )
        self.assertEqual(
            parse_tagged_lines(log, "demo"),
            [
                {"a": "1", "ok": "1"},
                {"ok": "2"},
                {"ok": "3"},
                {"ok": "4"},
                {"second": "5"},
            ],
        )

    def test_strips_ansi_and_handles_crlf(self) -> None:
        log = "\x1b[1;34m[demo]\x1b[0m x=\x1b[33m12\x1b[0m y=-8\r\n"
        self.assertEqual(parse_tagged_lines(log, "demo"), [{"x": "12", "y": "-8"}])

    def test_unwrap_joins_continuations_and_still_drops_unterminated(self) -> None:
        head1 = "[hw.stat] " + " ".join(f"k{i}=1000" for i in range(11))
        self.assertLessEqual(len(head1), 100)
        head2 = "[hw.stat] " + " ".join(f"m{i}=2000" for i in range(11))
        log = (
            f"{head1}\n"
            "  c=3 d=4\n"
            f"{head2}\n"
            "  b=20"
        )
        # Line 1 exceeds WRAP=100 when adding c=3 and ends with '\n'; line 2
        # lacks trailing '\n' so the whole joined logical line 2 must be dropped.
        expected = {f"k{i}": "1000" for i in range(11)}
        expected.update({"c": "3", "d": "4"})
        self.assertEqual(
            parse_tagged_lines(log, "hw.stat", unwrap=True),
            [expected],
        )
        # With wrap_width=None short lines also unwrap explicitly.
        short_log = "[hw.stat] a=1 b=2\n  c=3 d=4\n[hw.stat] a=10\n  b=20"
        self.assertEqual(
            parse_tagged_lines(short_log, "hw.stat", unwrap=True, wrap_width=None),
            [{"a": "1", "b": "2", "c": "3", "d": "4"}],
        )

    def test_invalid_tag_rejected(self) -> None:
        for bad in ("", "a[b]", "a]b", "a\nb"):
            with self.assertRaises(ValueError):
                parse_tagged_lines("x\n", bad)


class UnwrapWrappedLinesTests(unittest.TestCase):
    def test_joins_hw_command_wrap_continuations(self) -> None:
        # Realistic WRAP=100 multi-chunk line (chunk1 <=100, chunk2/3 <=98 + 2-space indent).
        chunk1 = "a" * 92 + " bbb=1"
        chunk2 = "  " + "c" * 90 + " ddd=2"
        chunk3 = "  sixth=6"
        self.assertLessEqual(len(chunk1), 100)
        self.assertLessEqual(len(chunk2), 100)
        raw = f"{chunk1}\n{chunk2}\n{chunk3}\nnext=7\n"
        self.assertEqual(
            unwrap_wrapped_lines(raw),
            f"{chunk1} {chunk2[2:]} sixth=6\nnext=7\n",
        )

    def test_preserves_short_headers_nested_indent_and_vertical_whitespace(self) -> None:
        # Short header + 2-space line must NOT join under default WRAP=100.
        short = "header:\n  item=1\n"
        self.assertEqual(unwrap_wrapped_lines(short), short)
        # 4-space nested indent must NOT join even after a long line or wrap_width=None.
        nested = "a" * 98 + "\n    deep=1\n"
        self.assertEqual(unwrap_wrapped_lines(nested), nested)
        self.assertEqual(unwrap_wrapped_lines(nested, wrap_width=None), nested)
        # Vertical tab / form feed / U+2028 must NOT split lines.
        tricky = "tok1\x0btok2\x0ctok3\u2028tok4\n"
        self.assertEqual(unwrap_wrapped_lines(tricky), tricky)
        # Standalone CR becomes space so tokens never glue.
        self.assertEqual(unwrap_wrapped_lines("a=1\rb=2\n"), "a=1 b=2\n")

    def test_preserves_missing_trailing_newline_and_blank_breaks(self) -> None:
        raw = "line1\n  cont1\n\n  indented_after_blank\n  cont2"
        expected = "line1 cont1\n\n  indented_after_blank cont2"
        self.assertEqual(unwrap_wrapped_lines(raw, wrap_width=None), expected)

    def test_rejects_empty_indent_or_bad_width(self) -> None:
        with self.assertRaises(ValueError):
            unwrap_wrapped_lines("abc\n", wrap_indent="")
        with self.assertRaises(ValueError):
            unwrap_wrapped_lines("abc\n", wrap_indent="  ", wrap_width=2)


class RequireKvTests(unittest.TestCase):
    def test_valid_constraints_return_raw_value(self) -> None:
        recs = [
            {"name": "old", "x": "1", "mask": "0x0f", "pct": "12.5"},
            {"name": "new", "x": "-10", "mask": "0x10", "pct": "99.5"},
        ]
        self.assertEqual(require_kv(recs, "name", equals="new"), "new")
        self.assertEqual(require_kv(recs, "x", equals=-10, min_val=-20, max_val=0), "-10")
        self.assertEqual(require_kv(recs, "mask", equals=16, min_val=0x08, max_val=0x20), "0x10")
        self.assertEqual(require_kv(recs, "pct", regex=r"^\d+\.\d$", min_val=50.0), "99.5")
        self.assertEqual(require_kv(recs[0], "name", equals="old"), "old")
        self.assertEqual(require_kv(recs, "x", equals=1, index=0), "1")
        # Falsy zero bounds must still be enforced, never skipped!
        zero_rec = [{"count": "0"}]
        self.assertEqual(
            require_kv(zero_rec, "count", equals=0, min_val=0, max_val=0), "0"
        )
        with self.assertRaisesRegex(AssertionError, r"expected 0 got 1"):
            require_kv([{"count": "1"}], "count", equals=0)
        with self.assertRaisesRegex(AssertionError, r"value=-1 < min_val=0"):
            require_kv([{"count": "-1"}], "count", min_val=0)
        with self.assertRaisesRegex(AssertionError, r"value=1 > max_val=0"):
            require_kv([{"count": "1"}], "count", max_val=0)

    def test_diagnostic_messages_show_offending_record(self) -> None:
        rec = [{"name": "export", "x": "120", "y": "1"}]
        with self.assertRaisesRegex(AssertionError, r"no matching records.*y"):
            require_kv([], "y", equals=192, label="batik")
        with self.assertRaisesRegex(AssertionError, r"out of range"):
            require_kv(rec, "y", index=3, label="batik")
        with self.assertRaisesRegex(AssertionError, r"\[batik\].*missing key='z'.*export"):
            require_kv(rec, "z", label="batik")
        with self.assertRaisesRegex(AssertionError, r"expected 192 got 1.*'y': '1'"):
            require_kv(rec, "y", equals=192, label="batik")
        with self.assertRaisesRegex(AssertionError, r"value=1 < min_val=100.*export"):
            require_kv(rec, "y", min_val=100, label="batik")
        with self.assertRaisesRegex(AssertionError, r"value=120 > max_val=50.*export"):
            require_kv(rec, "x", max_val=50, label="batik")
        with self.assertRaisesRegex(AssertionError, r"did not match /99/"):
            require_kv(rec, "y", regex="99", label="batik")
        with self.assertRaisesRegex(AssertionError, r"not numeric"):
            require_kv(rec, "name", min_val=1, label="batik")
        with self.assertRaisesRegex(AssertionError, r"not numeric"):
            require_kv(rec, "name", equals=1, label="batik")
        with self.assertRaisesRegex(AssertionError, r"expected 'save' got 'export'"):
            require_kv(rec, "name", equals="save", label="batik")


class WaitForInputAckTests(unittest.TestCase):
    def test_succeeds_immediately_without_sleep_or_retry(self) -> None:
        clock = FakeClock()
        sends = 0
        retypes: list[int] = []

        def send() -> None:
            nonlocal sends
            sends += 1

        result = wait_for_input_ack(
            send,
            lambda: "ack-ok",
            retries=2,
            ack_timeout=1.0,
            sleep_fn=clock.sleep,
            clock_fn=clock.monotonic,
            on_retry=retypes.append,
        )
        self.assertEqual(result, "ack-ok")
        self.assertEqual(sends, 1)
        self.assertEqual(retypes, [])
        self.assertEqual(clock.sleeps, [])

    def test_retries_until_ack_arrives(self) -> None:
        clock = FakeClock()
        sends = 0
        checks = 0
        retypes: list[int] = []

        def send() -> None:
            nonlocal sends
            sends += 1

        def check() -> str:
            nonlocal checks
            checks += 1
            return "url-ready" if sends == 3 else ""

        result = wait_for_input_ack(
            send,
            check,
            retries=2,
            ack_timeout=0.1,
            poll_interval=0.06,
            sleep_fn=clock.sleep,
            clock_fn=clock.monotonic,
            on_retry=retypes.append,
        )
        self.assertEqual(result, "url-ready")
        self.assertEqual(sends, 3)
        self.assertEqual(retypes, [1, 2])
        self.assertAlmostEqual(clock.now, 0.2, places=6)
        self.assertGreater(checks, 2)

    def test_raises_timeout_with_attempt_count(self) -> None:
        clock = FakeClock()
        with self.assertRaisesRegex(TimeoutError, r"after 2 attempt\(s\)"):
            wait_for_input_ack(
                lambda: None,
                lambda: False,
                retries=1,
                ack_timeout=0.1,
                poll_interval=0.05,
                sleep_fn=clock.sleep,
                clock_fn=clock.monotonic,
            )

    def test_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            wait_for_input_ack(lambda: None, lambda: True, retries=-1)
        with self.assertRaises(ValueError):
            wait_for_input_ack(lambda: None, lambda: True, ack_timeout=-0.1)
        with self.assertRaises(ValueError):
            wait_for_input_ack(lambda: None, lambda: True, poll_interval=0.0)


class ScanNoCrashTests(unittest.TestCase):
    def test_clean_and_earlier_start_history_ignored(self) -> None:
        log = (
            "Nothing has crashed. No records from this start or earlier ones.\n"
            "earlier start, 14 s in: kernel fault: old page fault\n"
            "[spindle.crashes.row] seq=4 kind=1 pd=0 earlier=1\n"
            "rustc compiled with -C panic=abort and no_panic helpers\n"
        )
        self.assertEqual(scan_no_crash(log), [])
        self.assertEqual(len(scan_no_crash(log, include_earlier=True)), 2)

    def test_detects_this_start_and_unterminated_fatal_faults(self) -> None:
        log = (
            "earlier start, 2 s in: panic: historical\n"
            "this start, 7 s in: kernel fault: real crash\n"
            "[spindle.crashes.row] seq=5 kind=2 pd=15 earlier=0\n"
            "\x1b[31mKERNEL PAGE FAULT\x1b[0m at 0xdead"
        )
        hits = scan_no_crash(log)
        self.assertEqual(
            hits,
            [
                "this start, 7 s in: kernel fault: real crash",
                "[spindle.crashes.row] seq=5 kind=2 pd=15 earlier=0",
                "KERNEL PAGE FAULT at 0xdead",
            ],
        )

    def test_detects_all_canonical_fault_markers(self) -> None:
        for marker in (
            "KERNEL PANIC: boom",
            "KERNEL PANIC: failed to clear earlier start",
            "DOUBLE FAULT",
            "double fault in ring0",
            "GP FAULT rip=0x10",
            "General Protection exception at 0x20",
            "general_protection fault",
            "thread 'main' panicked at foo.rs:9",
            "panic: unrecoverable",
            "[store.fatal] disk lost",
            "[gate.unwind] aborting",
            "fault IN_GATE during syscall",
            "this start, 3 s in",
        ):
            with self.subTest(marker=marker):
                self.assertEqual(scan_no_crash(marker), [marker])


class NvkSyncTests(unittest.TestCase):
    def _make_archive(self, path: Path, *, with_manifest: bool = True, corrupt: bool = False) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        a_bytes = b"!<arch>\nfake-nvk-archive"
        u_bytes = b"sys_write\nsexos_nvk_alloc\n"
        (path / "libvulkan_nouveau.a").write_bytes(a_bytes)
        (path / "libvulkan_nouveau.undefined.txt").write_bytes(u_bytes)
        if with_manifest:
            p_bytes = b"// nvk_platform stub\n"
            (path / "nvk_platform.rs").write_bytes(p_bytes)
            lines = []
            for name, data in (
                ("libvulkan_nouveau.a", a_bytes),
                ("libvulkan_nouveau.undefined.txt", u_bytes),
                ("nvk_platform.rs", p_bytes),
            ):
                digest = hashlib.sha256(data).hexdigest()
                if corrupt and name == "libvulkan_nouveau.a":
                    digest = "0" * 64
                lines.append(f"{digest}  {name}")
            (path / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_priority_order_env_then_nvk_then_vendor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sexos_dir = self._make_archive(root / "env_sexos")
            nvk_dir = self._make_archive(root / "env_nvk")
            self._make_archive(root / "vendor" / "nvk-lib-111111111")
            v2 = self._make_archive(root / "vendor" / "nvk-lib-222222222")

            r1 = nvk_sync.resolve_nvk(
                env={"SEXOS_NVK_LIB_DIR": str(sexos_dir), "NVK_LIB_DIR": str(nvk_dir)},
                root=root,
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["source"], "env:SEXOS_NVK_LIB_DIR")
            self.assertEqual(r1["path"], str(sexos_dir.resolve()))
            self.assertTrue(r1["sha256_verified"])

            r2 = nvk_sync.resolve_nvk(
                env={"SEXOS_NVK_LIB_DIR": "", "NVK_LIB_DIR": str(nvk_dir)}, root=root
            )
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["source"], "env:NVK_LIB_DIR")
            self.assertEqual(r2["path"], str(nvk_dir.resolve()))

            r3 = nvk_sync.resolve_nvk(env={}, root=root)
            self.assertTrue(r3["ok"])
            self.assertEqual(r3["source"], "vendor:nvk-lib-222222222")
            self.assertEqual(r3["path"], str(v2.resolve()))

    def test_broken_explicit_env_fails_closed_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = self._make_archive(root / "good")
            bad = root / "missing"
            res = nvk_sync.resolve_nvk(
                env={"SEXOS_NVK_LIB_DIR": str(bad), "NVK_LIB_DIR": str(good)},
                root=root,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["source"], "env:SEXOS_NVK_LIB_DIR")
            self.assertEqual(res["exports"], {})
            self.assertIn("hint", res)

    def test_incomplete_empty_strict_and_corrupt_checksums_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            empty_a = self._make_archive(root / "empty_a", with_manifest=False)
            (empty_a / "libvulkan_nouveau.a").write_bytes(b"")
            self.assertFalse(nvk_sync.validate_archive_dir(empty_a)["ok"])

            no_undef = self._make_archive(root / "no_undef", with_manifest=False)
            (no_undef / "libvulkan_nouveau.undefined.txt").unlink()
            res_undef = nvk_sync.validate_archive_dir(no_undef)
            self.assertFalse(res_undef["ok"])
            self.assertIn("libvulkan_nouveau.undefined.txt", res_undef["missing"])

            minimal = self._make_archive(root / "minimal", with_manifest=False)
            self.assertTrue(nvk_sync.validate_archive_dir(minimal, strict=False)["ok"])
            res_strict = nvk_sync.validate_archive_dir(minimal, strict=True)
            self.assertFalse(res_strict["ok"])
            self.assertEqual(sorted(res_strict["missing"]), ["SHA256SUMS", "nvk_platform.rs"])

            corrupt = self._make_archive(root / "corrupt", with_manifest=True, corrupt=True)
            res_corrupt = nvk_sync.validate_archive_dir(corrupt)
            self.assertFalse(res_corrupt["ok"])
            self.assertTrue(any("checksum mismatch" in e for e in res_corrupt["errors"]))

    def test_sha256sums_containment_coverage_and_digest_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "secret.txt"
            outside_data = b"top-secret"
            outside.write_bytes(outside_data)
            outside_sha = hashlib.sha256(outside_data).hexdigest()

            # 1) Path traversal (../), absolute path, and escaping symlink rejected
            #    before reading or leaking any digest.
            trav = self._make_archive(root / "trav", with_manifest=False)
            link = trav / "escape_link"
            link.symlink_to(outside)
            (trav / "SHA256SUMS").write_text(
                f"{'a' * 64}  ../secret.txt\n"
                f"{outside_sha}  {outside}\n"
                f"{outside_sha}  escape_link\n"
                f"not-a-hex-digest  libvulkan_nouveau.a\n",
                encoding="utf-8",
            )
            with mock.patch.object(nvk_sync, "_sha256_file") as mock_hash:
                res = nvk_sync.validate_archive_dir(trav)
                mock_hash.assert_not_called()
            self.assertFalse(res["ok"])
            self.assertFalse(res["sha256_verified"])
            self.assertTrue(any("unsafe path" in e for e in res["errors"]))
            self.assertTrue(any("escapes archive directory" in e for e in res["errors"]))
            self.assertTrue(any("invalid sha256 digest" in e for e in res["errors"]))
            self.assertFalse(any(outside_sha in e for e in res["errors"]))

            # 2) Partial SHA256SUMS omitting a required archive file fails closed.
            partial = self._make_archive(root / "partial", with_manifest=False)
            a_sha = hashlib.sha256((partial / "libvulkan_nouveau.a").read_bytes()).hexdigest()
            (partial / "SHA256SUMS").write_text(
                f"{a_sha}  libvulkan_nouveau.a\n", encoding="utf-8"
            )
            res_partial = nvk_sync.validate_archive_dir(partial)
            self.assertFalse(res_partial["ok"])
            self.assertFalse(res_partial["sha256_verified"])
            self.assertTrue(
                any("libvulkan_nouveau.undefined.txt" in e for e in res_partial["errors"])
            )

            # 3) --strict also requires nvk_platform.rs to be covered in SHA256SUMS.
            no_plat_cov = self._make_archive(root / "no_plat_cov", with_manifest=True)
            u_sha = hashlib.sha256(
                (no_plat_cov / "libvulkan_nouveau.undefined.txt").read_bytes()
            ).hexdigest()
            a_sha2 = hashlib.sha256(
                (no_plat_cov / "libvulkan_nouveau.a").read_bytes()
            ).hexdigest()
            (no_plat_cov / "SHA256SUMS").write_text(
                f"{a_sha2}  libvulkan_nouveau.a\n"
                f"{u_sha}  libvulkan_nouveau.undefined.txt\n",
                encoding="utf-8",
            )
            self.assertTrue(nvk_sync.validate_archive_dir(no_plat_cov, strict=False)["ok"])
            res_strict_cov = nvk_sync.validate_archive_dir(no_plat_cov, strict=True)
            self.assertFalse(res_strict_cov["ok"])
            self.assertTrue(any("nvk_platform.rs" in e for e in res_strict_cov["errors"]))

    def test_cli_json_env_check_and_missing_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self._make_archive(root / "nvk archive with spaces")

            with mock.patch.dict(os.environ, {"SEXOS_NVK_LIB_DIR": str(archive)}, clear=True):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = nvk_sync.main(["--json", "--strict"])
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue())
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["exports"]["NVK_LIB_DIR"], str(archive.resolve()))
                self.assertEqual(payload["exports"]["SEXOS_NVK_LIB_DIR"], str(archive.resolve()))

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = nvk_sync.main(["--env"])
                self.assertEqual(rc, 0)
                quoted = shlex.quote(str(archive.resolve()))
                self.assertEqual(
                    buf.getvalue().splitlines(),
                    [
                        f"export NVK_LIB_DIR={quoted}",
                        f"export SEXOS_NVK_LIB_DIR={quoted}",
                    ],
                )

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = nvk_sync.main(["--check"])
                self.assertEqual(rc, 0)
                self.assertIn("nvk_sync: OK", buf.getvalue())

            with mock.patch.dict(os.environ, {}, clear=True):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = nvk_sync.main(["--env", "--root", str(root)])
                self.assertEqual(rc, 1)
                self.assertEqual(out_buf.getvalue(), "")
                self.assertIn("SEXOS_NVK_LIB_DIR", err_buf.getvalue())
                self.assertIn("NVK_LIB_DIR", err_buf.getvalue())
                self.assertIn("vendor/nvk-lib-", err_buf.getvalue())

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "nvk_sync.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--env", proc.stdout)
        self.assertIn("--json", proc.stdout)
        self.assertIn("--check", proc.stdout)


class AdoptedGatesTests(unittest.TestCase):
    def test_burlesque_gate_rejects_partial_control_line(self) -> None:
        log = (
            "[burlesque.control] name=theme x=210 y=192\n"
            "[burlesque.control] name=theme x=210 y=1"
        )
        self.assertEqual(burlesque_gate.parse_control_xy(log, "theme"), (210, 192))
        with self.assertRaises(AssertionError):
            burlesque_gate.parse_control_xy("[burlesque.control] name=theme x=10 y=2", "theme")

    def test_climax_gate_rejects_partial_control_line(self) -> None:
        log = (
            "[climax.control] name=run_suite x=88 y=240\n"
            "[climax.control] name=run_suite x=88 y=2"
        )
        self.assertEqual(climax_gate.parse_control_xy(log, "run_suite"), (88, 240))
        with self.assertRaises(AssertionError):
            climax_gate.parse_control_xy("[climax.control] name=run_suite x=88 y=2", "run_suite")

    def test_frame_time_gate_rejects_partial_metrics_and_parses_complete(self) -> None:
        log_time = "[display.frame.time] ms=16\n[display.frame.time] ms=17\n[display.frame.time] ms=1"
        self.assertEqual(frame_time_gate.parse_frame_times(log_time), [16, 17])

        log_cost = (
            "[display.frame.cost] paced=1 render_ms=12 render_kcyc=1000 decor_kcyc=200 "
            "full=0 plan=fast strip=1 kpx=400 fast_kcyc=500 text_kcyc=100 pixel_kcyc=200 winners_kcyc=0\n"
            "[display.frame.cost] paced=0 render_ms=99 render_kcyc=99 decor_kcyc=9 "
            "full=1 plan=skip strip=0 kpx=10 fast_kcyc=0 text_kcyc=0 pixel_kcyc=0 winners_kcyc=0\n"
            "[display.frame.cost] paced=1 render_ms=9 render_kcyc=800 decor_kcyc=100 full=1 plan=full"
        )
        self.assertEqual(
            frame_time_gate.parse_frame_costs(log_cost),
            [(12, 1000, 200, 0, "fast", "1", "400", 500, 200)],
        )

    def test_frame_time_gate_uses_scan_no_crash(self) -> None:
        src = (SCRIPTS / "frame_time_gate.py").read_text(encoding="utf-8")
        self.assertIn("scan_no_crash(", src)
        self.assertNotIn("KERNEL PANIC|KERNEL PAGE FAULT", src)


if __name__ == "__main__":
    unittest.main()
