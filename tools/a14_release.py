#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ship one CI build to the AMD TUF A14 (Strix Halo) over the Spindle tether, unattended.

  tools/a14_release.py --run CI_RUN_ID --version N [--host 192.168.1.177] [--port 8794] [--amd] [--dry-run]

1. Downloads the run's `sexos-image` artifact and takes `iso_root/boot.img`, every program
   in `iso_root/programs/`, and (for --amd) the Radeon Strix Halo firmware pack
   `iso_root/firmware/AMDGPU.PAK` (GC 11.5.1 / RDNA 3.5 / gfx1151 ucode bundle).
2. Signs the boot image as release N with ~/sexos-release-key/release.key and serves it
   over HTTP (default port 8794 so x17 on 8792 and A14 HIL rigs can deploy concurrently).
3. Over the Spindle tether (`sexwork/tether`, `tether_host.py serve` must be running and
   the A14 connected): `update URL`, then `restart`; waits for the A14 to come back and
   for Files to report version N healthy.
4. Writes every program of the same build into the A14's `/bin`, replacing older copies
   (an OTA only replaces the boot slot; `/bin` copies override the program store). Uses the
   Tether app's bridge (`tether-bridge call fs_write`) when connected, else Spindle's
   `push-file` (16 MiB at most per file).
5. When `--amd` is passed, serves `AMDGPU.PAK`, fetches it onto the A14 (`/AMDGPU.PAK`),
   copies it to the EFI system partition (`firmware amd`), arms a one-shot Radeon GPU boot
   (`boot once amd`), restarts, waits for session rollover, and prints the Radeon bring-up
   receipt (`[amdgpu.*]`, `[radeon.*]`, `[sexgpu-amd.*]`, `[psp.*]`, `[smu.*]`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import functools
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
WORK = Path.home() / "Projects/Sex/sexwork"
TETHER = WORK / "tether"
BRIDGE = WORK / "bridge/tether-bridge"
KEY = Path.home() / "sexos-release-key/release.key"

DEFAULT_REPO = "Xaebia/sexos"
DEFAULT_ARTIFACT = "sexos-image"
DEFAULT_HOST = "192.168.1.177"
DEFAULT_PORT = 8794
AMD_PACK_NAME = "AMDGPU.PAK"
AMD_BOOT_ENTRY = "SexOS with AMD Radeon GPU"
PUSHFILE_MAX = 16 * 1024 * 1024

UPDATE_DONE_RE = re.compile(
    r"Version \d+ is in system slot \w|Not updated[^\n]*|update: [^\n]*|Up to date[^\n]*"
)
FETCH_DONE_RE = re.compile(r"Saved \d+ bytes|fetch[^\n]*(?:fail|refus|error)[^\n]*")
FIRMWARE_DONE_RE = re.compile(r"Firmware copied to[^\n]*|Not copied[^\n]*")
BOOT_ONCE_RE = re.compile(r"The next start runs[^\n]*|Not changed[^\n]*")
AMD_RECEIPT_DONE_RE = re.compile(
    r"\[(?:amdgpu|radeon)\.(?:ready|gfx\.ready|compute\.ready|failed|psp\.failed|smu\.failed)\][^\n]*"
    r"|\[sexgpu-amd\.(?:ready|idle|failed|panic)\][^\n]*"
)
AMD_RECEIPT_FAIL_RE = re.compile(r"\.(?:failed|panic)\]")
AMD_RECEIPT_MARKERS: tuple[str, ...] = (
    "[amdgpu",
    "[radeon",
    "[sexgpu-amd",
    "[psp",
    "[smu",
    "kind=AmdGpu",
    "gfx1151",
)


@dataclass(frozen=True)
class ReleaseConfig:
    run_id: str
    version: int
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    amd: bool = False
    amd_pack: str = AMD_PACK_NAME
    dry_run: bool = False
    skip_update: bool = False
    no_programs: bool = False
    repo: str = DEFAULT_REPO
    artifact: str = DEFAULT_ARTIFACT
    tether_dir: Path = TETHER
    logs_dir: Path | None = None
    key_path: Path = KEY
    bridge_path: Path = BRIDGE
    json_output: bool = False
    update_timeout: int = 1800
    healthy_timeout: int = 900
    amd_timeout: int = 900

    def resolved_logs_dir(self) -> Path:
        if self.logs_dir is not None:
            return self.logs_dir
        a14_logs = self.tether_dir / "logs-a14"
        if a14_logs.is_dir():
            return a14_logs
        return self.tether_dir / "logs"


@dataclass(frozen=True)
class ReleasePlan:
    target: str
    run_id: str
    version: int
    repo: str
    artifact: str
    ota_url: str
    amd: bool
    amd_pack_name: str | None
    amd_pack_member: str | None
    amd_pack_url: str | None
    artifact_members: tuple[str, ...]
    requires_http_server: bool
    skip_update: bool
    no_programs: bool
    tether_commands: tuple[str, ...]
    steps: tuple[str, ...]


@dataclass(frozen=True)
class AmdReceiptResult:
    ok: bool
    matched_line: str = ""
    receipt_lines: tuple[str, ...] = ()
    error: str = ""


@dataclass
class ReleaseOutcome:
    ok: bool
    dry_run: bool
    version: int
    run_id: str
    ota_updated: bool = False
    programs_written: list[str] = field(default_factory=list)
    programs_failed: list[str] = field(default_factory=list)
    transport: str = ""
    amd_receipt: AmdReceiptResult | None = None
    error: str = ""


class ReleaseError(RuntimeError):
    """Controlled failure raised during an unattended A14 release."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="a14_release.py",
        description=(
            "Unattended AMD TUF A14 (Strix Halo / Radeon 8060S) HIL deployment over Spindle tether."
        ),
    )
    p.add_argument(
        "--run",
        required=True,
        dest="run_id",
        help="GitHub Actions run id containing a sexos-image artifact.",
    )
    p.add_argument(
        "--version",
        required=True,
        type=int,
        help="Positive integer OTA release version N to sign and verify.",
    )
    p.add_argument(
        "--host",
        default=os.environ.get("A14_RELEASE_HOST", DEFAULT_HOST),
        help=f"This Mac's IP/host as the A14 sees it (default: {DEFAULT_HOST}).",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("A14_RELEASE_PORT", str(DEFAULT_PORT))),
        help=f"Local HTTP server port for OTA + firmware pack (default: {DEFAULT_PORT}).",
    )
    p.add_argument(
        "--amd",
        action="store_true",
        help=(
            f"Install the Radeon Strix Halo firmware pack ({AMD_PACK_NAME}) onto the ESP "
            "(`firmware amd`), boot once into the AMD Radeon GPU entry (`boot once amd`), "
            "and capture the bring-up receipt."
        ),
    )
    p.add_argument(
        "--amd-pack",
        default=AMD_PACK_NAME,
        help=f"Radeon firmware pack filename inside iso_root/firmware/ (default: {AMD_PACK_NAME}).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the deployment plan and exit without downloading, serving, or mutating the A14.",
    )
    p.add_argument(
        "--skip-update",
        action="store_true",
        help="Skip the OTA boot-slot update and only push /bin programs (and --amd receipt if set).",
    )
    p.add_argument(
        "--no-programs",
        action="store_true",
        help="Leave the A14's /bin alone (boot slot and optional --amd receipt only).",
    )
    p.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository for `gh run download` (default: {DEFAULT_REPO}).",
    )
    p.add_argument(
        "--artifact",
        default=DEFAULT_ARTIFACT,
        help=f"Artifact name to download from the CI run (default: {DEFAULT_ARTIFACT}).",
    )
    p.add_argument(
        "--tether-dir",
        type=Path,
        default=Path(os.environ.get("A14_TETHER_DIR", str(TETHER))),
        help=f"Directory containing tether_host.py (default: {TETHER}).",
    )
    p.add_argument(
        "--logs-dir",
        type=Path,
        default=Path(os.environ["A14_LOGS_DIR"]) if os.environ.get("A14_LOGS_DIR") else None,
        help="Override Spindle tether logs directory (defaults to <tether-dir>/logs-a14 if present, else <tether-dir>/logs).",
    )
    p.add_argument(
        "--key",
        dest="key_path",
        type=Path,
        default=Path(os.environ.get("SEXOS_RELEASE_KEY", str(KEY))),
        help=f"Release signing private key path (default: {KEY}).",
    )
    p.add_argument(
        "--bridge",
        dest="bridge_path",
        type=Path,
        default=Path(os.environ.get("A14_BRIDGE_BIN", str(BRIDGE))),
        help=f"Path to tether-bridge binary for fast /bin sync (default: {BRIDGE}).",
    )
    p.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit structured JSON summary (great with --dry-run for automated HIL pipelines).",
    )
    return p


def parse_args(argv: list[str] | None = None) -> ReleaseConfig:
    parser = build_parser()
    ns = parser.parse_args(argv)
    run_id = ns.run_id.strip()
    if not run_id:
        parser.error("--run must not be empty")
    if ns.version <= 0:
        parser.error("--version must be a positive integer")
    if not (1 <= ns.port <= 65535):
        parser.error("--port must be between 1 and 65535")
    amd_pack = ns.amd_pack.strip()
    if not amd_pack or "/" in amd_pack or "\\" in amd_pack:
        parser.error("--amd-pack must be a plain filename without path separators")
    return ReleaseConfig(
        run_id=run_id,
        version=ns.version,
        host=ns.host.strip(),
        port=ns.port,
        amd=bool(ns.amd),
        amd_pack=amd_pack,
        dry_run=bool(ns.dry_run),
        skip_update=bool(ns.skip_update),
        no_programs=bool(ns.no_programs),
        repo=ns.repo.strip(),
        artifact=ns.artifact.strip(),
        tether_dir=ns.tether_dir,
        logs_dir=ns.logs_dir,
        key_path=ns.key_path,
        bridge_path=ns.bridge_path,
        json_output=bool(ns.json_output),
    )


def build_release_plan(cfg: ReleaseConfig) -> ReleasePlan:
    """Compute the deterministic unattended A14 deployment plan from ReleaseConfig."""
    members: list[str] = ["iso_root/boot.img", "iso_root/programs"]
    amd_member: str | None = None
    amd_url: str | None = None
    if cfg.amd:
        amd_member = f"iso_root/firmware/{cfg.amd_pack}"
        members.append(amd_member)
        amd_url = f"http://{cfg.host}:{cfg.port}/{cfg.amd_pack}"

    ota_url = f"http://{cfg.host}:{cfg.port}/"
    requires_http = (not cfg.skip_update) or cfg.amd

    tether_cmds: list[str] = []
    steps: list[str] = [
        f"Download artifact `{cfg.artifact}` from run `{cfg.run_id}` ({cfg.repo})",
        f"Extract {', '.join(members)} from image.tar.zst",
        f"Sign iso_root/boot.img as release version {cfg.version} with {cfg.key_path}",
    ]
    if requires_http:
        steps.append(f"Serve signed OTA directory on 0.0.0.0:{cfg.port} ({ota_url})")
    if not cfg.skip_update:
        tether_cmds.extend([f"update {ota_url}", "restart"])
        steps.append(f"Send `{tether_cmds[0]}` over Spindle tether and wait for slot write")
        steps.append(f"Send `restart` and wait for `[files.update.healthy] ... version={cfg.version}`")
    if not cfg.no_programs:
        steps.append("Sync every program in iso_root/programs/ to A14 `/bin` (bridge fs_write or push-file)")
    else:
        steps.append("Skip `/bin` program sync (--no-programs)")
    if cfg.amd:
        amd_cmds = [
            f"fetch {amd_url} /{cfg.amd_pack}",
            f"firmware amd /{cfg.amd_pack}",
            "boot once amd",
            "restart",
        ]
        tether_cmds.extend(amd_cmds)
        steps.append(
            f"Install Radeon firmware pack `{cfg.amd_pack}` onto ESP, arm `{AMD_BOOT_ENTRY}` once, restart, and verify receipt"
        )

    return ReleasePlan(
        target="asus-tuf-a14-strix-halo",
        run_id=cfg.run_id,
        version=cfg.version,
        repo=cfg.repo,
        artifact=cfg.artifact,
        ota_url=ota_url,
        amd=cfg.amd,
        amd_pack_name=cfg.amd_pack if cfg.amd else None,
        amd_pack_member=amd_member,
        amd_pack_url=amd_url,
        artifact_members=tuple(members),
        requires_http_server=requires_http,
        skip_update=cfg.skip_update,
        no_programs=cfg.no_programs,
        tether_commands=tuple(tether_cmds),
        steps=tuple(steps),
    )


def format_dry_run_plan(cfg: ReleaseConfig, plan: ReleasePlan) -> str:
    """Format a human-readable dry-run plan for terminal logs."""
    lines = [
        f"[a14-release] DRY-RUN plan for {plan.target}",
        f"[a14-release]   run={plan.run_id} version={plan.version} repo={plan.repo}",
        f"[a14-release]   ota_url={plan.ota_url} http_server={plan.requires_http_server}",
        f"[a14-release]   amd_firmware={plan.amd} pack={plan.amd_pack_name or 'none'}",
        f"[a14-release]   logs_dir={cfg.resolved_logs_dir()}",
        f"[a14-release]   members={', '.join(plan.artifact_members)}",
        "[a14-release] Steps:",
    ]
    for idx, step in enumerate(plan.steps, start=1):
        lines.append(f"[a14-release]   {idx}. {step}")
    if plan.tether_commands:
        lines.append("[a14-release] Planned Spindle tether commands:")
        for cmd in plan.tether_commands:
            lines.append(f"[a14-release]   > {cmd}")
    return "\n".join(lines)


def match_healthy_version(text: str, version: int) -> re.Match[str] | None:
    return re.search(rf"\[files\.update\.healthy\] slot=\w trial=None version={version} ", text)


def match_amd_receipt_done(text: str) -> re.Match[str] | None:
    return AMD_RECEIPT_DONE_RE.search(text)


def is_amd_receipt_failure(matched_line: str) -> bool:
    return bool(AMD_RECEIPT_FAIL_RE.search(matched_line))


def extract_amd_receipt_lines(log_slice: str) -> list[str]:
    return [
        line
        for line in log_slice.splitlines()
        if any(marker in line for marker in AMD_RECEIPT_MARKERS)
    ]


class A14ReleaseRunner:
    """Orchestrates unattended AMD TUF A14 OTA + `/bin` sync + optional Radeon receipt."""

    def __init__(
        self,
        cfg: ReleaseConfig,
        *,
        sh_fn: Callable[..., str] | None = None,
        tether_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        bridge_fn: Callable[..., dict[str, Any]] | None = None,
        state_fn: Callable[[], dict[str, Any]] | None = None,
        log_text_fn: Callable[[], str] | None = None,
        session_name_fn: Callable[[], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.time,
        server_factory: Callable[[Path, int], Any] | None = None,
        mkdtemp_fn: Callable[[], Path] | None = None,
        out: Any = None,
    ) -> None:
        self.cfg = cfg
        self.logs_dir = cfg.resolved_logs_dir()
        self._sh = sh_fn or self._default_sh
        self._tether = tether_fn or self._default_tether
        self._bridge = bridge_fn or self._default_bridge
        self._state = state_fn or self._default_state
        self._log_text = log_text_fn or self._default_log_text
        self._session_name = session_name_fn or self._default_session_name
        self._sleep = sleep_fn
        self._time = time_fn
        self._server_factory = server_factory or self._default_start_server
        self._mkdtemp = mkdtemp_fn or (lambda: Path(tempfile.mkdtemp(prefix="a14-release-")))
        self._out = out if out is not None else sys.stdout

    def _emit(self, msg: str) -> None:
        if not self.cfg.json_output:
            print(msg, file=self._out, flush=True)

    @staticmethod
    def _default_sh(*cmd: str, **kw: Any) -> str:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout

    def _default_tether(self, *args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(self.cfg.tether_dir / "tether_host.py"),
                "--dir",
                str(self.logs_dir),
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _default_bridge(self, method: str, params: dict[str, Any], timeout: int = 900) -> dict[str, Any]:
        r = subprocess.run(
            [str(self.cfg.bridge_path), "call", method, json.dumps(params)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "error": r.stdout + r.stderr}

    def _default_state(self) -> dict[str, Any]:
        try:
            return json.loads((self.logs_dir / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _default_log_text(self) -> str:
        cur = self.logs_dir / "current.log"
        return cur.read_text(errors="replace") if cur.exists() else ""

    def _default_session_name(self) -> str:
        cur = self.logs_dir / "current.log"
        try:
            return os.readlink(cur)
        except OSError:
            txt = self.logs_dir / "current.txt"
            return txt.read_text(encoding="utf-8").strip() if txt.exists() else ""

    @staticmethod
    def _default_start_server(ota_dir: Path, port: int) -> http.server.ThreadingHTTPServer:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ota_dir))
        server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def wait_log(self, pattern: str | re.Pattern[str], since: int, timeout: float) -> re.Match[str] | None:
        regex = re.compile(pattern) if isinstance(pattern, str) else pattern
        end = self._time() + timeout
        while True:
            match = regex.search(self._log_text()[since:])
            if match:
                return match
            if self._time() >= end:
                return None
            self._sleep(2)

    def _run_ota_update(self, plan: ReleasePlan) -> None:
        if not self._state().get("connected"):
            raise ReleaseError(
                "the A14 is not on the Spindle tether (run `tether HOST` in Spindle on the A14)"
            )
        since = len(self._log_text())
        self._tether("send", f"update {plan.ota_url}")
        m = self.wait_log(UPDATE_DONE_RE, since, self.cfg.update_timeout)
        if not m or "is in system slot" not in m[0]:
            detail = m[0] if m else f"no answer in {self.cfg.update_timeout}s"
            raise ReleaseError(f"update failed: {detail}")
        self._emit(f"[a14-release] {m[0]}")

        self._tether("send", "restart")
        self._emit("[a14-release] restarting; waiting for the A14 to come back on the tether")
        end = self._time() + self.cfg.healthy_timeout
        while True:
            if match_healthy_version(self._log_text(), self.cfg.version):
                self._emit(f"[a14-release] version {self.cfg.version} is running and accepted")
                return
            if self._time() >= end:
                break
            self._sleep(5)
        raise ReleaseError(
            f"version {self.cfg.version} did not come up healthy within {self.cfg.healthy_timeout}s; "
            "the next start falls back by itself"
        )

    def _sync_programs(self, work: Path, outcome: ReleaseOutcome) -> None:
        programs_dir = work / "iso_root/programs"
        programs = sorted(programs_dir.iterdir()) if programs_dir.is_dir() else []
        use_bridge = bool(
            self.cfg.bridge_path.exists()
            and self._bridge("status", {}).get("result", {}).get("connected")
        )
        outcome.transport = "tether-bridge" if use_bridge else "spindle-push-file"
        self._emit(
            f"[a14-release] writing {len(programs)} programs to /bin via "
            f"{'the Tether bridge' if use_bridge else 'Spindle push-file'}"
        )
        for prog in programs:
            if not prog.is_file():
                continue
            if use_bridge:
                res: Any = self._bridge("fs_write", {"path": f"/bin/{prog.name}", "local_path": str(prog)})
                ok = res.get("ok") is True
            elif prog.stat().st_size <= PUSHFILE_MAX:
                proc = self._tether("push-file", str(prog), f"/bin/{prog.name}", "--wait", "300", timeout=330)
                ok = proc.returncode == 0
                res = proc.stderr or proc.stdout
            else:
                ok = False
                res = "too large for push-file (>16 MiB); open the Tether app and re-run with --skip-update"
            self._emit(f"[a14-release]   {prog.name}: {'ok' if ok else 'FAILED ' + str(res)[:200]}")
            if ok:
                outcome.programs_written.append(prog.name)
            else:
                outcome.programs_failed.append(prog.name)
        if outcome.programs_failed:
            raise ReleaseError(f"programs not written: {', '.join(outcome.programs_failed)}")

    def _run_amd_receipt(self, plan: ReleasePlan) -> AmdReceiptResult:
        pack_name = self.cfg.amd_pack
        since = len(self._log_text())
        self._tether("send", f"fetch {plan.amd_pack_url} /{pack_name}")
        m = self.wait_log(FETCH_DONE_RE, since, self.cfg.update_timeout)
        if not m or not m[0].startswith("Saved"):
            detail = m[0] if m else f"no answer in {self.cfg.update_timeout}s"
            raise ReleaseError(f"amd: pack download failed: {detail}")

        since = len(self._log_text())
        self._tether("send", f"firmware amd /{pack_name}")
        m = self.wait_log(FIRMWARE_DONE_RE, since, 300)
        if not m or "Firmware copied" not in m[0]:
            detail = m[0] if m else "no answer to `firmware amd`"
            raise ReleaseError(f"amd: {detail}")
        self._emit(f"[a14-release] {m[0]}")

        since = len(self._log_text())
        self._tether("send", "boot once amd")
        m = self.wait_log(BOOT_ONCE_RE, since, 120)
        if not m or "next start runs" not in m[0]:
            detail = m[0] if m else "no answer to `boot once amd`"
            raise ReleaseError(f"amd: {detail}")

        before = self._session_name()
        since = len(self._log_text())
        self._tether("send", "restart")
        self._emit(f'[a14-release] amd: restarting into "{AMD_BOOT_ENTRY}"')

        end = self._time() + self.cfg.amd_timeout
        while self._time() < end and self._session_name() == before:
            self._sleep(2)
        if self._session_name() != before:
            since = 0

        remaining = max(60.0, end - self._time())
        m = self.wait_log(AMD_RECEIPT_DONE_RE, since, remaining)
        lines = extract_amd_receipt_lines(self._log_text()[since:])
        for line in lines:
            self._emit(f"[a14-release] {line}")

        if not m:
            return AmdReceiptResult(
                ok=False,
                matched_line="",
                receipt_lines=tuple(lines),
                error=(
                    f"no Radeon receipt within {self.cfg.amd_timeout}s "
                    "(did the A14 boot the AMD entry and reconnect to tether?)"
                ),
            )
        if is_amd_receipt_failure(m[0]):
            return AmdReceiptResult(
                ok=False,
                matched_line=m[0],
                receipt_lines=tuple(lines),
                error=f"Radeon bring-up reported failure: {m[0]}",
            )
        self._emit(f"[a14-release] amd receipt done: {m[0]}")
        return AmdReceiptResult(
            ok=True,
            matched_line=m[0],
            receipt_lines=tuple(lines),
        )

    def run(self) -> ReleaseOutcome:
        plan = build_release_plan(self.cfg)
        outcome = ReleaseOutcome(
            ok=False,
            dry_run=self.cfg.dry_run,
            version=self.cfg.version,
            run_id=self.cfg.run_id,
        )

        if self.cfg.dry_run:
            outcome.ok = True
            self._emit(format_dry_run_plan(self.cfg, plan))
            return outcome

        work = self._mkdtemp()
        server = None
        try:
            self._emit(f"[a14-release] work dir {work}")
            self._sh(
                "gh", "run", "download", self.cfg.run_id,
                "-R", self.cfg.repo,
                "-n", self.cfg.artifact,
                "-D", str(work),
            )
            archive = work / "image.tar.zst"
            self._sh("tar", "--zstd", "-xf", str(archive), "-C", str(work), *plan.artifact_members)
            if archive.exists():
                archive.unlink()

            image = work / "iso_root/boot.img"
            ota = work / "ota"
            ota.mkdir(parents=True, exist_ok=True)
            self._sh(
                "cargo", "run", "-q", "--release",
                "--manifest-path", str(ROOT / "tools/sexos-release/Cargo.toml"),
                "--",
                "sign", str(self.cfg.key_path), str(self.cfg.version), str(image), str(ota),
            )
            shutil.copyfile(image, ota / "sexos-boot.img")
            if self.cfg.amd:
                pack_src = work / f"iso_root/firmware/{self.cfg.amd_pack}"
                if not pack_src.is_file():
                    raise ReleaseError(f"Radeon firmware pack missing from artifact: {pack_src}")
                shutil.copyfile(pack_src, ota / self.cfg.amd_pack)

            index_file = ota / "sexos-update.txt"
            if index_file.is_file():
                self._emit("[a14-release] " + index_file.read_text(encoding="utf-8").replace("\n", " "))

            if plan.requires_http_server:
                server = self._server_factory(ota, self.cfg.port)

            if not self.cfg.skip_update:
                self._run_ota_update(plan)
                outcome.ota_updated = True

            if self.cfg.no_programs:
                self._emit("[a14-release] done: boot slot only (--no-programs)")
            else:
                self._sync_programs(work, outcome)
                self._emit("[a14-release] done: system and every app are from one build")

            if self.cfg.amd:
                receipt = self._run_amd_receipt(plan)
                outcome.amd_receipt = receipt
                if not receipt.ok:
                    raise ReleaseError(f"amd: {receipt.error}")

            outcome.ok = True
            return outcome
        except ReleaseError as exc:
            outcome.ok = False
            outcome.error = str(exc)
            return outcome
        finally:
            if server is not None:
                server.shutdown()
            shutil.rmtree(work, ignore_errors=True)


def outcome_to_dict(cfg: ReleaseConfig, plan: ReleasePlan, outcome: ReleaseOutcome) -> dict[str, Any]:
    return {
        "ok": outcome.ok,
        "dry_run": outcome.dry_run,
        "target": plan.target,
        "run_id": outcome.run_id,
        "version": outcome.version,
        "ota_updated": outcome.ota_updated,
        "transport": outcome.transport,
        "programs_written": list(outcome.programs_written),
        "programs_failed": list(outcome.programs_failed),
        "amd_receipt": asdict(outcome.amd_receipt) if outcome.amd_receipt else None,
        "error": outcome.error,
        "plan": asdict(plan),
        "logs_dir": str(cfg.resolved_logs_dir()),
    }


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    plan = build_release_plan(cfg)
    runner = A14ReleaseRunner(cfg)
    outcome = runner.run()
    if cfg.json_output:
        print(json.dumps(outcome_to_dict(cfg, plan, outcome), indent=2, sort_keys=True))
    elif not outcome.ok:
        print(f"[a14-release] ERROR: {outcome.error}", file=sys.stderr)
    return 0 if outcome.ok else 1


if __name__ == "__main__":
    sys.exit(main())
