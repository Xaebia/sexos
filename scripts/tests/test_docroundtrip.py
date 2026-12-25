"""Unit tests for scripts/docroundtrip.sh download resilience, fallbacks, and checksum handling."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_SRC = REPO_ROOT / "scripts" / "docroundtrip.sh"

MOCK_CURL_SOURCE = """import json
import os
import signal
import sys
from pathlib import Path

args = sys.argv[1:]
config_text = ""
out_path = None
url = None
headers = []
connect_timeout = None
max_time = None

i = 0
while i < len(args):
    a = args[i]
    if a == "--config":
        cfg_src = args[i + 1]
        config_text = sys.stdin.read() if cfg_src == "-" else Path(cfg_src).read_text(encoding="utf-8")
        i += 2
    elif a == "-o":
        out_path = args[i + 1]
        i += 2
    elif a == "-H":
        headers.append(args[i + 1])
        i += 2
    elif a == "--connect-timeout":
        connect_timeout = args[i + 1]
        i += 2
    elif a == "--max-time":
        max_time = args[i + 1]
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        url = a
        i += 1

log_path = Path(os.environ["MOCK_CURL_LOG"])
calls = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
calls.append(
    {
        "argv": args,
        "url": url,
        "out_path": out_path,
        "headers": headers,
        "config": config_text,
        "connect_timeout": connect_timeout,
        "max_time": max_time,
    }
)
log_path.write_text(json.dumps(calls), encoding="utf-8")

rules = json.loads(Path(os.environ["MOCK_CURL_RULES"]).read_text(encoding="utf-8"))
call_idx = len(calls) - 1
rule = None
for key, val in rules.items():
    if url and key in url:
        rule = val[min(call_idx, len(val) - 1)] if isinstance(val, list) else val
        break
if rule is None:
    rule = {"status": 503}

status = rule.get("status", 200)
if status >= 400:
    sys.stderr.write(f"curl: (22) The requested URL returned error: {status}\\n")
    sys.exit(22)

if out_path and rule.get("write_file", True):
    Path(out_path).write_bytes(rule.get("body", "").encode("utf-8"))
if rule.get("sigterm_parent"):
    os.kill(os.getppid(), signal.SIGTERM)
    sys.exit(1)
sys.exit(0)
"""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DocroundtripTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        (self.root / "tools" / "docroundtrip").mkdir(parents=True)

        self.script = self.root / "scripts" / "docroundtrip.sh"
        shutil.copy2(SCRIPT_SRC, self.script)
        self.script.chmod(self.script.stat().st_mode | stat.S_IXUSR)

        self.cache = self.root / "cache"
        self.rev = "e34e5aa20f91862c692afa6f5da86c5f1f32083f"
        self.corpus_path = self.root / "tools" / "docroundtrip" / "corpus.txt"

        self.mock_curl = self.root / "mock_curl"
        self.mock_curl.write_text(f"#!{sys.executable}\n{MOCK_CURL_SOURCE}", encoding="utf-8")
        self.mock_curl.chmod(0o755)

        self.log_path = self.root / "curl_calls.json"
        self.rules_path = self.root / "curl_rules.json"

    def write_corpus(self, lines: list[str]) -> None:
        content = "\n".join([f"# poi_commit = {self.rev}", *lines]) + "\n"
        self.corpus_path.write_text(content, encoding="utf-8")

    def set_rules(self, rules: dict) -> None:
        self.rules_path.write_text(json.dumps(rules), encoding="utf-8")

    def read_calls(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return json.loads(self.log_path.read_text(encoding="utf-8"))

    def part_files(self) -> list[Path]:
        rev_dir = self.cache / self.rev
        if not rev_dir.exists():
            return []
        return sorted(rev_dir.glob("*.part*"))

    def run_script(
        self,
        *,
        max_attempts: int = 3,
        extra_env: dict[str, str] | None = None,
        clear_tokens: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if clear_tokens:
            env.pop("GITHUB_TOKEN", None)
            env.pop("GH_TOKEN", None)
        env.update(
            {
                "DOCROUNDTRIP_CACHE": str(self.cache),
                "DOCROUNDTRIP_CURL": str(self.mock_curl),
                "DOCROUNDTRIP_SLEEP_SCALE": "0",
                "DOCROUNDTRIP_MAX_ATTEMPTS": str(max_attempts),
                "DOCROUNDTRIP_FETCH_ONLY": "1",
                "MOCK_CURL_LOG": str(self.log_path),
                "MOCK_CURL_RULES": str(self.rules_path),
            }
        )
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(self.script)],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_bash_syntax_and_executable_mode(self) -> None:
        mode = SCRIPT_SRC.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "scripts/docroundtrip.sh must be executable")
        res = subprocess.run(["bash", "-n", str(SCRIPT_SRC)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        if Path("/bin/bash").exists():
            sys_bash = subprocess.run(["/bin/bash", "-n", str(SCRIPT_SRC)], capture_output=True, text=True)
            self.assertEqual(sys_bash.returncode, 0, sys_bash.stderr)

    def test_cache_hit_skips_network_completely(self) -> None:
        poi_bytes = b"valid-docx-payload"
        pdf_bytes = b"valid-pdf-payload"
        rev_dir = self.cache / self.rev
        rev_dir.mkdir(parents=True)
        (rev_dir / "IllustrativeCases.docx").write_bytes(poi_bytes)
        (rev_dir / "pdfjs-sample.pdf").write_bytes(pdf_bytes)

        self.write_corpus(
            [
                f"{sha256_hex(poi_bytes)}  test-data/document/IllustrativeCases.docx",
                f"{sha256_hex(pdf_bytes)}  mozilla/pdf.js@deadbeef:test/pdfs/sample.pdf  pdfjs-sample.pdf",
            ]
        )
        self.set_rules({})

        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.read_calls(), [])
        self.assertEqual(self.part_files(), [])

    def test_raw_503_falls_back_to_github_api_with_token_via_stdin(self) -> None:
        payload = b"poi-from-github-api"
        token = "ghp_super_secret_token_12345"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 503},
                "api.github.com": {"status": 200, "body": payload.decode("utf-8")},
            }
        )

        res = self.run_script(extra_env={"GITHUB_TOKEN": token})
        self.assertEqual(res.returncode, 0, res.stderr)
        cached = self.cache / self.rev / "IllustrativeCases.docx"
        self.assertEqual(cached.read_bytes(), payload)
        self.assertEqual(self.part_files(), [])

        calls = self.read_calls()
        self.assertEqual(len(calls), 2)
        self.assertIn("https://raw.githubusercontent.com/apache/poi/", calls[0]["url"])
        self.assertEqual(calls[0]["connect_timeout"], "15")
        self.assertEqual(calls[0]["max_time"], "60")

        api_call = calls[1]
        self.assertEqual(
            api_call["url"],
            f"https://api.github.com/repos/apache/poi/contents/test-data/document/IllustrativeCases.docx?ref={self.rev}",
        )
        self.assertIn("--config", api_call["argv"])
        for arg in api_call["argv"]:
            self.assertNotIn(token, arg, "token must never appear in curl argv")
        self.assertIn('header = "Accept: application/vnd.github.raw"', api_call["config"])
        self.assertIn(f'header = "Authorization: Bearer {token}"', api_call["config"])

    def test_gh_token_fallback_used_when_github_token_unset(self) -> None:
        payload = b"gh-token-fallback-payload"
        token = "ghs_fallback_token_999"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 503},
                "api.github.com": {"status": 200, "body": payload.decode("utf-8")},
            }
        )

        res = self.run_script(extra_env={"GH_TOKEN": token})
        self.assertEqual(res.returncode, 0, res.stderr)
        calls = self.read_calls()
        self.assertEqual(len(calls), 2)
        for arg in calls[1]["argv"]:
            self.assertNotIn(token, arg)
        self.assertIn(f'header = "Authorization: Bearer {token}"', calls[1]["config"])

    def test_corrupt_primary_falls_back_to_tertiary_mirror_and_succeeds(self) -> None:
        payload = b"good-pdf-bytes"
        self.write_corpus(
            [
                f"{sha256_hex(payload)}  mozilla/pdf.js@commit123:test/pdfs/form.pdf  pdfjs-form.pdf",
            ]
        )
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 200, "body": "<html>rate limited</html>"},
                "api.github.com": {"status": 503},
                "github.com/mozilla/pdf.js/raw/": {"status": 200, "body": payload.decode("utf-8")},
            }
        )

        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        cached = self.cache / self.rev / "pdfjs-form.pdf"
        self.assertEqual(cached.read_bytes(), payload)
        self.assertEqual(self.part_files(), [])

        calls = self.read_calls()
        self.assertEqual(
            [c["url"] for c in calls],
            [
                "https://raw.githubusercontent.com/mozilla/pdf.js/commit123/test/pdfs/form.pdf",
                "https://api.github.com/repos/mozilla/pdf.js/contents/test/pdfs/form.pdf?ref=commit123",
                "https://github.com/mozilla/pdf.js/raw/commit123/test/pdfs/form.pdf",
            ],
        )
        self.assertIn("Accept: application/vnd.github.raw", calls[1]["headers"])

    def test_persistent_503_reports_download_failure_not_sha256_and_cleans_tmp(self) -> None:
        payload = b"never-delivered"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 503},
                "api.github.com": {"status": 503},
                "github.com/apache/poi/raw/": {"status": 503},
            }
        )

        res = self.run_script(max_attempts=3)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(
            "docroundtrip: failed to download test-data/document/IllustrativeCases.docx after 3 attempts",
            res.stderr,
        )
        self.assertNotIn("does not match its SHA-256", res.stderr)
        self.assertFalse((self.cache / self.rev / "IllustrativeCases.docx").exists())
        self.assertEqual(self.part_files(), [])
        self.assertEqual(len(self.read_calls()), 9)

    def test_persistent_sha256_mismatch_reports_checksum_error_and_cleans_tmp(self) -> None:
        expected = b"expected-bytes"
        self.write_corpus([f"{sha256_hex(expected)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 200, "body": "corrupt-1"},
                "api.github.com": {"status": 200, "body": "corrupt-2"},
                "github.com/apache/poi/raw/": {"status": 200, "body": "corrupt-3"},
            }
        )

        res = self.run_script(max_attempts=2)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(
            "docroundtrip: test-data/document/IllustrativeCases.docx does not match its SHA-256",
            res.stderr,
        )
        self.assertNotIn("failed to download", res.stderr)
        self.assertFalse((self.cache / self.rev / "IllustrativeCases.docx").exists())
        self.assertEqual(self.part_files(), [])
        self.assertEqual(len(self.read_calls()), 6)

    def test_corrupt_cached_file_is_replaced_atomically(self) -> None:
        expected = b"fresh-valid-bytes"
        rev_dir = self.cache / self.rev
        rev_dir.mkdir(parents=True)
        cached = rev_dir / "IllustrativeCases.docx"
        cached.write_bytes(b"stale-corrupt-bytes")

        self.write_corpus([f"{sha256_hex(expected)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules({"raw.githubusercontent.com": {"status": 200, "body": expected.decode("utf-8")}})

        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(cached.read_bytes(), expected)
        self.assertEqual(self.part_files(), [])

    def test_shasum_fallback_without_sha256sum(self) -> None:
        if shutil.which("shasum") is None:
            self.skipTest("shasum not installed on this platform")

        bin_dir = self.root / "bin_no_sha256sum"
        bin_dir.mkdir()
        for tool in ("bash", "mkdir", "sed", "awk", "tr", "mktemp", "rm", "mv", "dirname", "basename", "sleep", "shasum"):
            found = shutil.which(tool)
            if found:
                (bin_dir / tool).symlink_to(found)

        payload = b"shasum-portable-payload"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules({"raw.githubusercontent.com": {"status": 200, "body": payload.decode("utf-8")}})

        res = self.run_script(extra_env={"PATH": str(bin_dir)})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.cache / self.rev / "IllustrativeCases.docx").read_bytes(), payload)

    def test_sigterm_abort_cleans_up_temp_files(self) -> None:
        payload = b"partial-bytes"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {
                    "status": 200,
                    "body": "partial",
                    "sigterm_parent": True,
                },
                "api.github.com": {"status": 200, "body": payload.decode("utf-8")},
                "github.com/apache/poi/raw/": {"status": 200, "body": payload.decode("utf-8")},
            }
        )

        res = self.run_script()
        self.assertIn(res.returncode, (-signal.SIGTERM, 128 + signal.SIGTERM))
        self.assertEqual(len(self.read_calls()), 1)
        self.assertFalse((self.cache / self.rev / "IllustrativeCases.docx").exists())
        self.assertEqual(self.part_files(), [])

    def test_invalid_sleep_scale_fails_fast_without_network(self) -> None:
        payload = b"unused"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules({"raw.githubusercontent.com": {"status": 200, "body": payload.decode("utf-8")}})

        for bad in ("-1", "abc", "1.2.3"):
            with self.subTest(sleep_scale=bad):
                res = self.run_script(extra_env={"DOCROUNDTRIP_SLEEP_SCALE": bad})
                self.assertEqual(res.returncode, 1)
                self.assertIn("DOCROUNDTRIP_SLEEP_SCALE", res.stderr)
                self.assertEqual(self.read_calls(), [])

    def test_leading_zero_sleep_scale_avoids_octal_error(self) -> None:
        payload = b"leading-zero-ok"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": [
                    {"status": 503},
                    {"status": 503},
                    {"status": 503},
                    {"status": 200, "body": payload.decode("utf-8")},
                ],
                "api.github.com": {"status": 503},
                "github.com/apache/poi/raw/": {"status": 503},
            }
        )

        res = self.run_script(max_attempts=2, extra_env={"DOCROUNDTRIP_SLEEP_SCALE": "00"})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.cache / self.rev / "IllustrativeCases.docx").read_bytes(), payload)

    def test_missing_hash_tool_fails_fast_without_network(self) -> None:
        bin_dir = self.root / "bin_no_hash"
        bin_dir.mkdir()
        for tool in ("bash", "mkdir", "sed", "awk", "tr", "mktemp", "rm", "mv", "dirname", "basename", "sleep"):
            found = shutil.which(tool)
            if found:
                (bin_dir / tool).symlink_to(found)

        payload = b"no-hash-tool"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules({"raw.githubusercontent.com": {"status": 200, "body": payload.decode("utf-8")}})

        res = self.run_script(extra_env={"PATH": str(bin_dir)})
        self.assertEqual(res.returncode, 1)
        self.assertIn("neither sha256sum nor shasum is installed", res.stderr)
        self.assertEqual(self.read_calls(), [])

    def test_system_bash32_runtime_execution(self) -> None:
        if not Path("/bin/bash").exists():
            self.skipTest("/bin/bash not present")
        payload = b"bash32-compat-payload"
        self.write_corpus([f"{sha256_hex(payload)}  test-data/document/IllustrativeCases.docx"])
        self.set_rules(
            {
                "raw.githubusercontent.com": {"status": 503},
                "api.github.com": {"status": 200, "body": payload.decode("utf-8")},
            }
        )
        env = dict(os.environ)
        env.pop("GITHUB_TOKEN", None)
        env.pop("GH_TOKEN", None)
        env.update(
            {
                "DOCROUNDTRIP_CACHE": str(self.cache),
                "DOCROUNDTRIP_CURL": str(self.mock_curl),
                "DOCROUNDTRIP_SLEEP_SCALE": "0",
                "DOCROUNDTRIP_MAX_ATTEMPTS": "2",
                "DOCROUNDTRIP_FETCH_ONLY": "1",
                "MOCK_CURL_LOG": str(self.log_path),
                "MOCK_CURL_RULES": str(self.rules_path),
                "GITHUB_TOKEN": "tok_bash32",
            }
        )
        res = subprocess.run(["/bin/bash", str(self.script)], cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.cache / self.rev / "IllustrativeCases.docx").read_bytes(), payload)
        self.assertEqual(self.part_files(), [])


if __name__ == "__main__":
    unittest.main()
