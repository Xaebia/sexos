# SPDX-License-Identifier: GPL-3.0-only
"""Pure-stdlib opaque-box test harness for SexOS Server & Cloud Suite E2E tests."""

from __future__ import annotations

import dataclasses
import hashlib
import html.parser
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any


SUITE_BINARIES: dict[str, str] = {
    "sex-migrate": "sex-migrate",
    "sex-edge": "sex-edge-server",
    "sex-ops": "sex-ops-app",
    "sex-vault": "sex-vault-server",
    "sex-media-srv": "sex-media-srv-server",
    "sex-acquire": "sex-acquire-server",
    "sex-comms": "sex-comms-server",
    "sex-agent": "sex-agent-server",
}

EXPECTED_SUITE_PORTS: dict[str, dict[str, int | str]] = {
    "sex-ops": {"bind": "127.0.0.1:8080", "http": 8080},
    "sex-edge": {"http": 8081, "admin": 8082, "dns": 5353},
    "sex-vault": {"http": 8084, "smb": 4450},
    "sex-acquire": {"http": 8085},
    "sex-media-srv": {"http": 8096},
    "sex-agent": {"http": 8097},
    "sex-comms": {"http": 8008},
}

def _resolve_repo_fallback() -> Path:
    here = Path(__file__).resolve()
    for idx in (2, 4):
        if len(here.parents) > idx and _is_valid_worktree(here.parents[idx]):
            return here.parents[idx]
    git = shutil.which("git")
    if git:
        proc = subprocess.run(
            [git, "-C", str(here.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    return Path.cwd().resolve()

_CTX_LOCK = threading.Lock()
_GLOBAL_CTX: WorktreeContext | None = None


class HarnessError(RuntimeError):
    """Base error for E2E harness failures."""


class BuildPreflightError(HarnessError):
    """Raised when worktree/cargo preflight or build fails."""


class DaemonExitedEarlyError(HarnessError):
    """Raised when a daemon exits before becoming ready."""


class DaemonTimeoutError(HarnessError):
    """Raised when a daemon fails to become ready within timeout."""


def _is_valid_worktree(path: Path) -> bool:
    return (path / "Cargo.toml").is_file() and (path / "spec" / "editions.toml").is_file()


def resolve_default_worktree(script_path: Path | None = None) -> Path:
    """Resolve target SexOS worktree without mutating dirty root checkout."""
    env_wt = os.environ.get("SEXOS_E2E_WORKTREE")
    if env_wt:
        return Path(env_wt).expanduser().resolve()

    if script_path is not None:
        resolved = script_path.resolve()
        # When running inside <worktree>/tests/e2e_server_suite/..., parents[2] is <worktree>.
        if len(resolved.parents) >= 3:
            candidate = resolved.parents[2]
            if _is_valid_worktree(candidate):
                return candidate

    cwd = Path.cwd().resolve()
    integration = cwd / ".worktrees" / "feat-server-suite-integration"
    if _is_valid_worktree(integration):
        return integration
    if _is_valid_worktree(cwd):
        return cwd

    fallback_root = _resolve_repo_fallback()
    repo_integration = fallback_root / ".worktrees" / "feat-server-suite-integration"
    if _is_valid_worktree(repo_integration):
        return repo_integration
    return fallback_root


@dataclasses.dataclass
class WorktreeContext:
    """Target worktree, Cargo target dir, and binary lookup context."""

    worktree: Path
    target_dir: Path
    git_head: str
    skip_build: bool = False
    keep_tmp: bool = False
    allow_missing_bins: bool = False

    @classmethod
    def create(
        cls,
        worktree: Path | str | None = None,
        target_dir: Path | str | None = None,
        skip_build: bool = False,
        keep_tmp: bool = False,
        allow_missing_bins: bool = False,
    ) -> "WorktreeContext":
        wt = Path(worktree).expanduser().resolve() if worktree else resolve_default_worktree(Path(__file__))
        if not wt.is_dir() or not (wt / "Cargo.toml").is_file():
            raise BuildPreflightError(f"Invalid SexOS worktree (missing Cargo.toml): {wt}")

        env_target = os.environ.get("SEXOS_E2E_TARGET_DIR") or os.environ.get("CARGO_TARGET_DIR")
        if target_dir:
            td = Path(target_dir).expanduser().resolve()
        elif env_target:
            td = Path(env_target).expanduser().resolve()
        else:
            td = (wt / "target").resolve()

        head_proc = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        git_head = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
        return cls(
            worktree=wt,
            target_dir=td,
            git_head=git_head,
            skip_build=skip_build or os.environ.get("SEXOS_E2E_SKIP_BUILD") == "1",
            keep_tmp=keep_tmp or os.environ.get("SEXOS_E2E_KEEP_TMP") == "1",
            allow_missing_bins=allow_missing_bins,
        )

    def bin_path(self, name: str) -> Path:
        return self.target_dir / "debug" / name

    def cargo_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(self.target_dir)
        if extra:
            env.update(extra)
        return env

    def run_cmd(
        self,
        cmd: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        merged_env = os.environ.copy()
        merged_env["CARGO_TARGET_DIR"] = str(self.target_dir)
        if env:
            merged_env.update(env)
        return subprocess.run(
            cmd,
            cwd=str(cwd or self.worktree),
            env=merged_env,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def ensure_binaries_built(self, names: list[str] | None = None) -> dict[str, Path]:
        selected = names or list(SUITE_BINARIES.keys())
        if not self.skip_build:
            cargo = shutil.which("cargo")
            if not cargo:
                raise BuildPreflightError("cargo executable not found in PATH")
            packages = [SUITE_BINARIES[n] for n in selected]
            cmd = [cargo, "build", "--manifest-path", str(self.worktree / "Cargo.toml")]
            for pkg in packages:
                cmd.extend(["-p", pkg])
            proc = self.run_cmd(cmd, timeout=900.0)
            if proc.returncode != 0:
                if not self.allow_missing_bins:
                    tail = (proc.stderr or proc.stdout)[-4000:]
                    raise BuildPreflightError(
                        f"cargo build failed (exit {proc.returncode}) for {packages}:\n{tail}"
                    )

        resolved: dict[str, Path] = {}
        missing: list[str] = []
        for n in selected:
            p = self.bin_path(n)
            if p.is_file() and os.access(p, os.X_OK):
                resolved[n] = p
            else:
                missing.append(f"{n} ({p})")
        if missing and not self.allow_missing_bins:
            raise BuildPreflightError(
                "Missing compiled suite binaries (run without --skip-build or check Cargo.toml): "
                + ", ".join(missing)
            )
        return resolved


def set_global_context(ctx: WorktreeContext) -> None:
    global _GLOBAL_CTX
    with _CTX_LOCK:
        _GLOBAL_CTX = ctx


def get_context() -> WorktreeContext:
    global _GLOBAL_CTX
    with _CTX_LOCK:
        if _GLOBAL_CTX is None:
            _GLOBAL_CTX = WorktreeContext.create()
        return _GLOBAL_CTX


class PortAllocator:
    """Thread-safe ephemeral loopback TCP/UDP port allocator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._allocated: set[int] = set()

    def alloc_tcp(self) -> int:
        return self.alloc_many_tcp(1)[0]

    def alloc_udp(self) -> int:
        return self.alloc_many_udp(1)[0]

    def alloc_many_tcp(self, count: int) -> list[int]:
        if count <= 0:
            return []
        sockets: list[socket.socket] = []
        ports: list[int] = []
        with self._lock:
            try:
                while len(ports) < count:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.bind(("127.0.0.1", 0))
                    port = int(s.getsockname()[1])
                    if port in self._allocated:
                        s.close()
                        continue
                    self._allocated.add(port)
                    sockets.append(s)
                    ports.append(port)
                return ports
            finally:
                for s in sockets:
                    try:
                        s.close()
                    except OSError:
                        pass

    def alloc_many_udp(self, count: int) -> list[int]:
        if count <= 0:
            return []
        sockets: list[socket.socket] = []
        ports: list[int] = []
        with self._lock:
            try:
                while len(ports) < count:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.bind(("127.0.0.1", 0))
                    port = int(s.getsockname()[1])
                    if port in self._allocated:
                        s.close()
                        continue
                    self._allocated.add(port)
                    sockets.append(s)
                    ports.append(port)
                return ports
            finally:
                for s in sockets:
                    try:
                        s.close()
                    except OSError:
                        pass


PORT_ALLOCATOR = PortAllocator()


class TempWorkspace:
    """Isolated temporary directory with guaranteed cleanup unless keep_tmp is enabled."""

    def __init__(self, prefix: str = "sexos_e2e_", keep_tmp: bool | None = None) -> None:
        self.prefix = prefix
        self.keep_tmp = get_context().keep_tmp if keep_tmp is None else keep_tmp
        self.root = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
        self.data = self.root / "data"
        self.trousseau = self.root / "trousseau"
        self.restore = self.root / "restore"
        self.fixtures = self.root / "fixtures"
        self.logs = self.root / "logs"
        for d in (self.data, self.trousseau, self.restore, self.fixtures, self.logs):
            d.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> "TempWorkspace":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.keep_tmp:
            return
        shutil.rmtree(self.root, ignore_errors=True)

    def cleanup(self) -> None:
        if not self.keep_tmp:
            shutil.rmtree(self.root, ignore_errors=True)


class DaemonProcess:
    """Subprocess lifecycle manager with process-group SIGTERM->SIGKILL teardown."""

    def __init__(
        self,
        bin_path: Path,
        args: list[str] | None = None,
        *,
        name: str | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.args = list(args or [])
        self.name = name or self.bin_path.name
        self.cwd = Path(cwd) if cwd else Path(tempfile.gettempdir())
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        self.env = merged_env
        self.log_dir = Path(log_dir) if log_dir else self.cwd
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.stdout_path = self.log_dir / f"{self.name}.stdout.log"
        self.stderr_path = self.log_dir / f"{self.name}.stderr.log"
        self._stdout_fh: Any = None
        self._stderr_fh: Any = None
        self.proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "DaemonProcess":
        self.start()
        return self

    def start(self) -> None:
        if not self.bin_path.is_file():
            raise HarnessError(f"Daemon binary does not exist: {self.bin_path}")
        self._stdout_fh = open(self.stdout_path, "wb")
        self._stderr_fh = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(
            [str(self.bin_path), *self.args],
            cwd=str(self.cwd),
            env=self.env,
            stdout=self._stdout_fh,
            stderr=self._stderr_fh,
            start_new_session=True,
        )

    def read_logs(self) -> tuple[str, str]:
        out = self.stdout_path.read_text(errors="replace") if self.stdout_path.is_file() else ""
        err = self.stderr_path.read_text(errors="replace") if self.stderr_path.is_file() else ""
        return out, err

    def _stderr_tail(self, max_chars: int = 1200) -> str:
        _, err = self.read_logs()
        out, _ = self.read_logs()
        combined = f"STDERR:\n{err[-max_chars:]}\nSTDOUT:\n{out[-max_chars:]}"
        return combined.strip()

    def wait_http_ready(
        self,
        url: str,
        timeout: float = 10.0,
        expected_statuses: tuple[int, ...] = (200, 401),
    ) -> tuple[int, dict[str, str], bytes]:
        if self.proc is None:
            raise HarnessError("DaemonProcess not started")
        deadline = time.monotonic() + timeout
        last_err: str = ""
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                raise DaemonExitedEarlyError(
                    f"{self.name} exited early with code {rc} while waiting for {url}\n{self._stderr_tail()}"
                )
            try:
                status, headers, body = http_request("GET", url, timeout=1.0)
                if status in expected_statuses:
                    return status, headers, body
                last_err = f"unexpected HTTP {status}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.05)
        raise DaemonTimeoutError(
            f"{self.name} did not become HTTP-ready at {url} within {timeout:.1f}s ({last_err})\n{self._stderr_tail()}"
        )

    def wait_tcp_ready(self, host: str, port: int, timeout: float = 10.0) -> None:
        if self.proc is None:
            raise HarnessError("DaemonProcess not started")
        deadline = time.monotonic() + timeout
        last_err = ""
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                raise DaemonExitedEarlyError(
                    f"{self.name} exited early with code {rc} waiting for {host}:{port}\n{self._stderr_tail()}"
                )
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    return
            except OSError as exc:
                last_err = str(exc)
            time.sleep(0.05)
        raise DaemonTimeoutError(
            f"{self.name} did not open TCP {host}:{port} within {timeout:.1f}s ({last_err})\n{self._stderr_tail()}"
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        for fh_attr in ("_stdout_fh", "_stderr_fh"):
            fh = getattr(self, fh_attr)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                setattr(self, fh_attr, None)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def http_request(
    method: str,
    url: str,
    body: bytes | str | dict[str, Any] | list[Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTP request returning (status, headers_lower, body) cleanly on 4xx/5xx."""
    req_headers = {"Connection": "close"}
    payload: bytes | None = None
    if isinstance(body, (dict, list)):
        payload = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    elif isinstance(body, str):
        payload = body.encode("utf-8")
    elif isinstance(body, (bytes, bytearray)):
        payload = bytes(body)

    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=payload, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as err:
        resp_headers = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        data = err.read() if err.fp is not None else b""
        return int(err.code), resp_headers, data


def http_json(
    method: str,
    url: str,
    body: bytes | str | dict[str, Any] | list[Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], Any]:
    status, resp_headers, raw = http_request(method, url, body=body, headers=headers, timeout=timeout)
    parsed = json.loads(raw.decode("utf-8")) if raw else None
    return status, resp_headers, parsed


def _encode_dns_name(qname: str) -> bytes:
    out = bytearray()
    for label in qname.strip(".").split("."):
        enc = label.encode("ascii")
        out.append(len(enc))
        out.extend(enc)
    out.append(0)
    return bytes(out)


def _skip_dns_name(packet: bytes, offset: int) -> int:
    while offset < len(packet):
        length = packet[offset]
        if length == 0:
            return offset + 1
        if (length & 0xC0) == 0xC0:
            return offset + 2
        offset += 1 + length
    return offset


def udp_dns_query_a(
    host: str,
    port: int,
    qname: str,
    timeout: float = 3.0,
    txid: int = 0x1337,
) -> tuple[int, list[str], bytes]:
    """Send an RFC 1035 UDP DNS A query and return (rcode, ipv4_answers, raw_packet)."""
    header = struct.pack("!HHHHHH", txid, 0x0100, 1, 0, 0, 0)
    question = _encode_dns_name(qname) + struct.pack("!HH", 1, 1)  # QTYPE=A, QCLASS=IN
    packet = header + question

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout)
    try:
        sock.sendto(packet, (host, port))
        resp, _ = sock.recvfrom(4096)
    finally:
        sock.close()

    if len(resp) < 12:
        raise HarnessError(f"Truncated DNS response ({len(resp)} bytes)")
    r_id, flags, qdcount, ancount, _nscount, _arcount = struct.unpack("!HHHHHH", resp[:12])
    if r_id != txid:
        raise HarnessError(f"DNS txid mismatch: expected {txid:#x}, got {r_id:#x}")
    rcode = flags & 0x0F

    offset = 12
    for _ in range(qdcount):
        offset = _skip_dns_name(resp, offset)
        offset += 4

    ips: list[str] = []
    for _ in range(ancount):
        offset = _skip_dns_name(resp, offset)
        if offset + 10 > len(resp):
            break
        rtype, rclass, _ttl, rdlength = struct.unpack("!HHIH", resp[offset : offset + 10])
        offset += 10
        rdata = resp[offset : offset + rdlength]
        offset += rdlength
        if rtype == 1 and (rclass & 0x7FFF) == 1 and len(rdata) == 4:
            ips.append(socket.inet_ntoa(rdata))
    return rcode, ips, resp


@dataclasses.dataclass
class PngInfo:
    width: int
    height: int
    bit_depth: int
    color_type: int
    byte_size: int
    sampled_unique_rows: int


class PngValidator:
    """Pure-stdlib PNG header, IDAT zlib decompression, and non-blank entropy validator."""

    PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

    @classmethod
    def validate(
        cls,
        path: Path,
        *,
        min_bytes: int = 4096,
        min_width: int = 64,
        min_height: int = 64,
        min_unique_rows: int = 4,
    ) -> PngInfo:
        if not path.is_file():
            raise AssertionError(f"PNG does not exist: {path}")
        data = path.read_bytes()
        if len(data) < min_bytes:
            raise AssertionError(f"PNG too small ({len(data)} < {min_bytes} bytes): {path}")
        if not data.startswith(cls.PNG_MAGIC):
            raise AssertionError(f"Invalid PNG magic signature: {path}")

        pos = 8
        ihdr: bytes | None = None
        idat_parts: list[bytes] = []
        seen_iend = False

        while pos + 8 <= len(data):
            length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
            pos += 8
            if pos + length + 4 > len(data):
                raise AssertionError(f"Truncated PNG chunk {ctype!r} in {path}")
            chunk_data = data[pos : pos + length]
            pos += length + 4  # skip CRC
            if ctype == b"IHDR":
                ihdr = chunk_data
            elif ctype == b"IDAT":
                idat_parts.append(chunk_data)
            elif ctype == b"IEND":
                seen_iend = True
                break

        if ihdr is None or len(ihdr) < 13:
            raise AssertionError(f"Missing/invalid IHDR chunk in {path}")
        if not idat_parts or not seen_iend:
            raise AssertionError(f"Missing IDAT or IEND chunk in {path}")

        width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", ihdr[:13])
        if width < min_width or height < min_height:
            raise AssertionError(
                f"PNG dimensions {width}x{height} below minimum {min_width}x{min_height}: {path}"
            )

        try:
            raw = zlib.decompress(b"".join(idat_parts))
        except zlib.error as exc:
            raise AssertionError(f"Corrupt PNG IDAT zlib stream in {path}: {exc}") from exc

        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 4)
        bpp = max(1, (bit_depth * channels + 7) // 8)
        row_stride = 1 + width * bpp

        unique_rows = 0
        if interlace == 0:
            if bit_depth >= 8 and height > 0 and len(raw) < height * row_stride:
                raise AssertionError(
                    f"Truncated non-interlaced PNG IDAT payload ({len(raw)} < {height * row_stride} bytes): {path}"
                )
            if len(raw) >= height * row_stride and height > 0:
                step = max(1, height // 16)
                samples = {raw[r * row_stride : (r + 1) * row_stride] for r in range(0, height, step)}
                unique_rows = len(samples)
            else:
                step = max(1, len(raw) // 16)
                samples = {raw[i : i + min(64, step)] for i in range(0, len(raw), step)}
                unique_rows = len(samples)
        else:
            # Interlaced PNG fallback: sample slices of raw decompressed stream.
            step = max(1, len(raw) // 16)
            samples = {raw[i : i + min(64, step)] for i in range(0, len(raw), step)}
            unique_rows = len(samples)

        if unique_rows < min_unique_rows:
            raise AssertionError(
                f"PNG appears blank or solid-color ({unique_rows} < {min_unique_rows} distinct scanlines): {path}"
            )

        return PngInfo(
            width=width,
            height=height,
            bit_depth=bit_depth,
            color_type=color_type,
            byte_size=len(data),
            sampled_unique_rows=unique_rows,
        )


@dataclasses.dataclass
class WebpInfo:
    byte_size: int
    chunks: list[tuple[bytes, int]]


class WebpValidator:
    """Pure-stdlib RIFF/WEBP container & VP8/VP8L/VP8X bitstream validator."""

    @classmethod
    def validate(cls, path: Path, *, min_bytes: int = 20) -> WebpInfo:
        if not path.is_file():
            raise AssertionError(f"WebP does not exist: {path}")
        data = path.read_bytes()
        if len(data) < min_bytes:
            raise AssertionError(f"WebP too small ({len(data)} < {min_bytes} bytes): {path}")
        if len(data) < 20 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise AssertionError(f"Invalid WebP RIFF/WEBP header: {path}")
        riff_size = struct.unpack("<I", data[4:8])[0]
        if riff_size < 12 or 8 + riff_size > len(data):
            raise AssertionError(f"Corrupt WebP RIFF length ({riff_size}) in {path}")
        pos = 12
        end = 8 + riff_size
        chunks: list[tuple[bytes, int]] = []
        while pos + 8 <= end:
            tag = data[pos : pos + 4]
            clen = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
            pos += 8
            if pos + clen > end:
                raise AssertionError(f"Truncated WebP chunk {tag!r} in {path}")
            chunks.append((tag, clen))
            padded = clen + (clen & 1)
            pos += min(padded, end - pos)
        if not any(t in (b"VP8 ", b"VP8L", b"VP8X") for t, _ in chunks):
            raise AssertionError(f"Missing VP8/VP8L/VP8X bitstream chunk in {path}")
        return WebpInfo(byte_size=len(data), chunks=chunks)


class SvgValidator:
    """Pure-stdlib SVG XML well-formedness & geometry primitive count validator."""

    DRAWABLE_TAGS = frozenset(
        {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text", "tspan"}
    )

    @classmethod
    def validate(cls, path: Path, *, min_bytes: int = 512, min_primitives: int = 3) -> int:
        if not path.is_file():
            raise AssertionError(f"SVG does not exist: {path}")
        raw = path.read_text(encoding="utf-8")
        if len(raw.encode("utf-8")) < min_bytes:
            raise AssertionError(f"SVG too small ({len(raw)} < {min_bytes} bytes): {path}")

        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise AssertionError(f"Malformed SVG XML in {path}: {exc}") from exc

        local_tag = root.tag.split("}", 1)[-1].lower()
        if local_tag != "svg":
            raise AssertionError(f"SVG root tag is <{local_tag}>, expected <svg>: {path}")

        has_viewbox = "viewBox" in root.attrib or "viewbox" in root.attrib
        has_wh = "width" in root.attrib and "height" in root.attrib
        if not (has_viewbox or has_wh):
            raise AssertionError(f"SVG missing viewBox or width/height attributes: {path}")

        primitives = 0
        for elem in root.iter():
            tag = elem.tag.split("}", 1)[-1].lower()
            if tag in cls.DRAWABLE_TAGS:
                primitives += 1
        if primitives < min_primitives:
            raise AssertionError(
                f"SVG has too few drawable primitives ({primitives} < {min_primitives}): {path}"
            )
        return primitives


class _HtmlLinkExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.img_srcs: list[str] = []
        self.a_hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "img" and attr_map.get("src"):
            self.img_srcs.append(attr_map["src"])
        elif t == "a" and attr_map.get("href"):
            self.a_hrefs.append(attr_map["href"])


class MarkdownValidator:
    """Opaque-box Markdown AST, link/anchor, anti-stub, and secret-redaction validator."""

    STUB_PATTERNS = [
        re.compile(r"\b(?:TODO|TBD|FIXME|XXX|COMING\s+SOON|WORK\s+IN\s+PROGRESS|WIP)\b", re.I),
        re.compile(r"lorem\s+ipsum", re.I),
        re.compile(r"\[insert\s+[^\]]+\]", re.I),
        re.compile(r"(?:screenshot|diagram)\s+goes\s+here", re.I),
        re.compile(r"\breplace[-_ ]me\b", re.I),
    ]

    DEV_SAFE_DEFAULTS = (
        "sexvault-secret",
        "sexvault",
        "sex-edge-dev-multipass-secret",
        "sex-edge-turn-dev-secret-rotate-me",
        "local-key",
        "mp_live_tok",
        "changeme",
        "example",
        "<REDACTED>",
        "[REDACTED]",
    )

    SECRET_PATTERNS = [
        ("PEM private key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
        (
            "WireGuard PrivateKey",
            re.compile(r"PrivateKey\s*=\s*(?!<REDACTED>|\[REDACTED\]|\*{3,}|<[^>]+>)[A-Za-z0-9+/]{40,}=*"),
        ),
        (
            "Credential literal",
            re.compile(
                r"(?:OPENVPN_PASSWORD|PG_PASSWORD|DB_PASSWORD|SECRET_ENCRYPTION_KEY|TURN_SECRET|API_KEY)\s*[:=]\s*[\"']?(?!<REDACTED>|\[REDACTED\]|example|changeme|<[^>]+>)[A-Za-z0-9+/=._!@#$%^&*-]{12,}"
            ),
        ),
        ("Unredacted *Arr ApiKey", re.compile(r"<ApiKey>(?!<REDACTED>|\[REDACTED\])[0-9a-fA-F]{16,}</ApiKey>")),
        (
            "Provider token",
            re.compile(
                r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|tskey-(?:auth|api)-[A-Za-z0-9-]{10,})\b"
            ),
        ),
    ]

    LOCAL_ABS_PATH_RE = re.compile(
        r"(?:file://(?:/(?:Users|home)/[A-Za-z0-9_.-]+)?|"
        r"(?:(?<=^)|(?<=[\s\"'`(=,;\[<:]))(?:"
        r"/home/(?![0-9]+(?:[\s\"'`),;\]]|$))[A-Za-z0-9_.-]+|"
        r"/Users/(?![0-9]+(?:/|[\s\"'`),;\]]|$))(?![A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*(?:[\s\"'`),;\]]|$))[A-Za-z0-9_.-]+"
        r")|"
        r"[A-Za-z]:[\\/]Users[\\/])"
    )

    @staticmethod
    def strip_code(text: str) -> str:
        """Remove fenced code blocks and inline code spans while preserving line breaks."""
        lines = text.splitlines()
        out: list[str] = []
        in_fence = False
        fence_marker = ""
        for line in lines:
            stripped = line.lstrip()
            if not in_fence:
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    in_fence = True
                    fence_marker = stripped[:3]
                    out.append("")
                    continue
                cleaned = re.sub(r"`[^`]+`", "", line)
                out.append(cleaned)
            else:
                if stripped.startswith(fence_marker):
                    in_fence = False
                    fence_marker = ""
                out.append("")
        return "\n".join(out)

    @staticmethod
    def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
        """Return list of (lang, body) for every fenced code block."""
        blocks: list[tuple[str, str]] = []
        in_fence = False
        fence_marker = ""
        lang = ""
        buf: list[str] = []
        for line in text.splitlines():
            stripped = line.lstrip()
            if not in_fence:
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    in_fence = True
                    fence_marker = stripped[:3]
                    lang = stripped[3:].strip().lower()
                    buf = []
            else:
                if stripped.startswith(fence_marker):
                    blocks.append((lang, "\n".join(buf)))
                    in_fence = False
                    fence_marker = ""
                    lang = ""
                    buf = []
                else:
                    buf.append(line)
        return blocks

    @staticmethod
    def slugify_gfm(heading: str) -> str:
        text = re.sub(r"<[^>]+>", "", heading)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = text.strip().lower()
        # Keep word chars (unicode alphanumeric + underscore), spaces, hyphens; drop emojis/punct.
        chars: list[str] = []
        for ch in text:
            if ch.isalnum() or ch in (" ", "-", "_"):
                chars.append(ch)
        slug = "".join(chars).strip().replace(" ", "-")
        return slug

    @classmethod
    def extract_headings(cls, text: str) -> list[tuple[int, str, str, int]]:
        """Return [(level, title, slug, line_index)] outside fenced code blocks."""
        headings: list[tuple[int, str, str, int]] = []
        in_fence = False
        fence_marker = ""
        for idx, line in enumerate(text.splitlines()):
            stripped = line.lstrip()
            if not in_fence:
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    in_fence = True
                    fence_marker = stripped[:3]
                    continue
                m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
                if m:
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    headings.append((level, title, cls.slugify_gfm(title), idx))
            else:
                if stripped.startswith(fence_marker):
                    in_fence = False
                    fence_marker = ""
        return headings

    @classmethod
    def extract_links_and_images(cls, text: str) -> tuple[list[str], list[str]]:
        """Return (links, images) outside fenced/inline code."""
        plain = cls.strip_code(text)
        images = [m.group(1).strip() for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", plain)]
        links = [m.group(1).strip() for m in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", plain)]
        parser = _HtmlLinkExtractor()
        try:
            parser.feed(plain)
        except Exception:
            pass
        images.extend(s.strip() for s in parser.img_srcs)
        links.extend(h.strip() for h in parser.a_hrefs)

        def clean_target(raw: str) -> str:
            t = raw.strip()
            if t.startswith("<") and ">" in t:
                t = t[1 : t.index(">")]
            elif " " in t:
                t = t.split(" ", 1)[0]
            return t

        return [clean_target(x) for x in links if clean_target(x)], [
            clean_target(x) for x in images if clean_target(x)
        ]

    @classmethod
    def find_stubs(cls, text: str) -> list[str]:
        plain = cls.strip_code(text)
        issues: list[str] = []
        for pat in cls.STUB_PATTERNS:
            m = pat.search(plain)
            if m:
                issues.append(f"stub marker '{m.group(0)}'")
        lines = text.splitlines()
        headings = cls.extract_headings(text)
        for i, (_lvl, title, _slug, line_idx) in enumerate(headings):
            next_idx = headings[i + 1][3] if i + 1 < len(headings) else len(lines)
            body = "\n".join(lines[line_idx + 1 : next_idx]).strip()
            non_ws = re.sub(r"\s+", "", body)
            if len(non_ws) < 20 and i + 1 < len(headings):
                # Allow parent heading immediately introducing a subheading (e.g. ## H2 then ### H3).
                if headings[i + 1][0] <= headings[i][0]:
                    issues.append(f"empty heading section '{title}'")
            elif len(non_ws) < 20 and i + 1 == len(headings):
                issues.append(f"empty trailing heading section '{title}'")
        return issues

    @classmethod
    def scan_secrets(cls, text: str, *, allow_dev_defaults: bool = True) -> list[str]:
        scrubbed = text
        if allow_dev_defaults:
            for safe in cls.DEV_SAFE_DEFAULTS:
                scrubbed = scrubbed.replace(safe, "<DEV_DEFAULT>")
        hits: list[str] = []
        for label, pat in cls.SECRET_PATTERNS:
            for m in pat.finditer(scrubbed):
                hits.append(f"{label}: {m.group(0)[:48]}")
        for m in cls.LOCAL_ABS_PATH_RE.finditer(scrubbed):
            hits.append(f"machine-local path: {m.group(0)}")
        return hits

    @classmethod
    def resolve_links(
        cls,
        md_path: Path,
        repo_root: Path,
        *,
        allow_external_non_badge_images: bool = False,
    ) -> list[str]:
        if not md_path.is_file():
            return [f"missing markdown file: {md_path}"]
        text = md_path.read_text(encoding="utf-8")
        links, images = cls.extract_links_and_images(text)
        errors: list[str] = []
        root_resolved = repo_root.resolve()
        anchor_cache: dict[Path, set[str]] = {}

        def anchors_for(p: Path) -> set[str]:
            if p not in anchor_cache:
                hs = cls.extract_headings(p.read_text(encoding="utf-8", errors="replace"))
                seen: dict[str, int] = {}
                slugs: set[str] = set()
                for _lvl, _title, slug, _ln in hs:
                    if slug in seen:
                        seen[slug] += 1
                        slugs.add(f"{slug}-{seen[slug]}")
                    else:
                        seen[slug] = 0
                        slugs.add(slug)
                anchor_cache[p] = slugs
            return anchor_cache[p]

        for img in images:
            if cls.LOCAL_ABS_PATH_RE.search(img):
                errors.append(f"machine-local image path: {img}")
                continue
            if img.startswith(("http://", "https://")):
                if not allow_external_non_badge_images and not img.startswith("https://img.shields.io/"):
                    errors.append(f"external non-badge image URL: {img}")
                continue
            target_file = (md_path.parent / img.split("#", 1)[0]).resolve()
            if not target_file.is_relative_to(root_resolved):
                errors.append(f"image path escapes repo root: {img}")
            elif not target_file.is_file():
                errors.append(f"missing local image: {img}")

        for link in links:
            if link.startswith(("http://", "https://", "mailto:")):
                continue
            if cls.LOCAL_ABS_PATH_RE.search(link):
                errors.append(f"machine-local link path: {link}")
                continue
            if link.startswith("#"):
                frag = link[1:]
                if frag and frag not in anchors_for(md_path):
                    errors.append(f"missing same-file anchor #{frag}")
                continue
            file_part, _, frag = link.partition("#")
            target_path = (md_path.parent / file_part).resolve()
            if not target_path.is_relative_to(root_resolved):
                errors.append(f"link escapes repo root: {link}")
                continue
            if not (target_path.is_file() or target_path.is_dir()):
                errors.append(f"broken relative link: {link}")
                continue
            if frag and target_path.is_file() and target_path.suffix.lower() == ".md":
                if frag not in anchors_for(target_path):
                    errors.append(f"missing anchor #{frag} in {file_part}")
        return errors

    @classmethod
    def extract_cli_flags_for_binary(cls, text: str, binary_name: str) -> set[str]:
        """Extract `--flag` tokens from code spans/blocks that invoke `binary_name`."""
        flags: set[str] = set()
        b_esc = re.escape(binary_name)
        direct_bin_pat = re.compile(rf"^(?:/?(?:[^\s/`'\"]+/)*)({b_esc})(?![A-Za-z0-9_-])")
        cargo_cmd_pat = re.compile(r"^cargo\s+(?:\+\S+\s+)?([a-z-]+)\b")
        env_assign_re = re.compile(r'^(?:[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|\'[^\']*\'|\S+)\s+)+')
        wrapper_env_re = re.compile(r'^env(?:\s+(?:-[iu0]|--unset=\S+))*(?:\s+(?:-u|--unset)\s+\S+)*\s+')
        wrapper_sudo_re = re.compile(r'^sudo(?:\s+(?:-[EHknS]|-[ugp]\s+\S+))*\s+')
        wrapper_timeout_re = re.compile(
            r'^timeout(?:\s+(?:--preserve-status|--foreground|-v|--verbose|(?:-[ks]|--signal|--kill-after)(?:=|\s+)\S+))*\s+\S+\s+'
        )
        cargo_bin_flag_pat = re.compile(rf"(?:^|\s)--bin(?:=|\s+){b_esc}(?![A-Za-z0-9_-])")
        cargo_any_bin_pat = re.compile(r"(?:^|\s)--bin(?:=|\s+)\S+")
        cargo_pkg_pat = re.compile(
            rf"(?:^|\s)(?:-p|--package)(?:=|\s+){b_esc}(?:-(?:server|app))?(?![A-Za-z0-9_-])"
        )

        raw_candidates: list[str] = []
        for _lang, body in cls.extract_fenced_blocks(text):
            # Join line continuations ending with `\` before scanning binary invocations.
            joined = re.sub(r"\\\s*\n", " ", body)
            for line in joined.splitlines():
                raw_candidates.append(line)
        # Strip fenced code blocks before scanning inline single-backtick spans so triple-backtick
        # blocks are scanned line-by-line above and never bleed across lines as one inline span.
        non_fenced_lines: list[str] = []
        in_fence = False
        fence_marker = ""
        for line in text.splitlines():
            stripped = line.lstrip()
            if not in_fence:
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    in_fence = True
                    fence_marker = stripped[:3]
                else:
                    non_fenced_lines.append(line)
            else:
                if stripped.startswith(fence_marker):
                    in_fence = False
                    fence_marker = ""
        non_fenced_text = "\n".join(non_fenced_lines)
        for m in re.finditer(r"(?<!`)`([^`\n]+)`(?!`)", non_fenced_text):
            raw_candidates.append(m.group(1))

        for raw in raw_candidates:
            for seg in re.split(r"(?:\s&&\s|\s\|\|\s|;\s|\s\|\s)", raw):
                cmd = seg.strip()
                if not cmd:
                    continue
                # Strip optional leading shell prompt (`$ ` or `# `).
                cmd = re.sub(r"^(?:\$|#)\s+", "", cmd)
                # Strip leading env assignments and wrappers (`env`, `sudo`, `timeout`) to reach command token.
                while True:
                    prev = cmd
                    cmd = env_assign_re.sub("", cmd, count=1)
                    cmd = wrapper_env_re.sub("", cmd, count=1)
                    cmd = wrapper_sudo_re.sub("", cmd, count=1)
                    cmd = wrapper_timeout_re.sub("", cmd, count=1)
                    if cmd == prev:
                        break
                tail = ""
                mc = cargo_cmd_pat.match(cmd)
                if mc:
                    if mc.group(1) != "run":
                        # Never extract flags from `cargo build`, `cargo test`, `cargo check`, etc.
                        continue
                    parts = re.split(r"\s--\s+", cmd, maxsplit=1)
                    if len(parts) != 2:
                        # `cargo run` without ` -- ` passes no binary args.
                        continue
                    before_dd, after_dd = parts
                    if cargo_any_bin_pat.search(before_dd):
                        if not cargo_bin_flag_pat.search(before_dd):
                            continue
                    elif not cargo_pkg_pat.search(before_dd):
                        continue
                    tail = after_dd
                else:
                    mb = direct_bin_pat.search(cmd)
                    if not mb:
                        continue
                    tail = cmd[mb.end(1) :]
                # Stop at shell output redirects.
                tail = re.split(r"\s>\s", tail, maxsplit=1)[0]
                for f in re.findall(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]*", tail):
                    flags.add(f)
        return flags


@dataclasses.dataclass
class Strous01Header:
    magic: bytes
    version: int
    flags: int
    key_id: bytes
    created_at: int
    host_id_hash: bytes
    nonce_prefix: bytes
    chunk_size: int
    chunk_count: int
    total_plaintext_len: int


class Strous01Parser:
    """Pure-stdlib parser/validator for 76-byte STROUS01 Server Trousseau headers."""

    MAGIC = b"STROUS01"
    HEADER_LEN = 76
    MIN_CHUNK_SIZE = 4096
    MAX_CHUNK_SIZE = 1_048_576
    MAX_BUNDLE_BYTES = 64 * 1024 * 1024

    @classmethod
    def parse_bytes(cls, data: bytes) -> Strous01Header:
        if len(data) < cls.HEADER_LEN:
            raise AssertionError(f"STROUS01 bundle truncated ({len(data)} < {cls.HEADER_LEN} bytes)")
        magic, version, flags, key_id, created_at, host_id_hash, nonce_prefix, chunk_size, chunk_count, total_len = (
            struct.unpack("<8sHH8sQ16s16sIIQ", data[: cls.HEADER_LEN])
        )
        if magic != cls.MAGIC:
            raise AssertionError(f"Invalid STROUS01 magic: {magic!r}")
        if version != 1:
            raise AssertionError(f"Unsupported STROUS01 version: {version}")
        if not (cls.MIN_CHUNK_SIZE <= chunk_size <= cls.MAX_CHUNK_SIZE):
            raise AssertionError(f"Invalid STROUS01 chunk_size: {chunk_size}")
        if chunk_count < 1:
            raise AssertionError(f"Invalid STROUS01 chunk_count: {chunk_count}")
        if total_len > cls.MAX_BUNDLE_BYTES:
            raise AssertionError(f"STROUS01 total_plaintext_len exceeds 64 MiB: {total_len}")

        # Verify chunk framing matches total file byte length.
        pos = cls.HEADER_LEN
        for idx in range(chunk_count):
            if pos + 4 > len(data):
                raise AssertionError(f"Truncated chunk {idx} length prefix at offset {pos}")
            ct_len = struct.unpack("<I", data[pos : pos + 4])[0]
            pos += 4
            if ct_len < 16 or pos + ct_len > len(data):
                raise AssertionError(f"Truncated/invalid chunk {idx} ciphertext ({ct_len} bytes) at {pos}")
            pos += ct_len
        if pos != len(data):
            raise AssertionError(f"Trailing/unconsumed bytes in STROUS01 bundle ({pos} != {len(data)})")

        return Strous01Header(
            magic=magic,
            version=version,
            flags=flags,
            key_id=key_id,
            created_at=created_at,
            host_id_hash=host_id_hash,
            nonce_prefix=nonce_prefix,
            chunk_size=chunk_size,
            chunk_count=chunk_count,
            total_plaintext_len=total_len,
        )

    @classmethod
    def parse_file(cls, path: Path) -> Strous01Header:
        return cls.parse_bytes(path.read_bytes())


def _write_text(base: Path, rel: str, content: str) -> Path:
    target = base / rel.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _systemd_container_unit(name: str, image: str, ports: list[str], volumes: list[str], extra_env: list[str] | None = None) -> str:
    port_flags = " ".join(f"-p {p}" for p in ports)
    vol_flags = " ".join(f"-v {v}" for v in volumes)
    env_flags = " ".join(f"-e {e}" for e in (extra_env or []))
    return (
        "[Unit]\n"
        f"Description=Podman container-{name}.service\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        f"ExecStart=/usr/bin/podman run --name {name} --network headscale-net {port_flags} {vol_flags} {env_flags} {image}\n"
        "Restart=always\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def _systemd_native_unit(name: str, exec_start: str, *, enabled: bool = True, extra: str = "") -> str:
    install = "WantedBy=multi-user.target" if enabled else "# disabled"
    return (
        "[Unit]\n"
        f"Description={name}\n\n"
        "[Service]\n"
        f"ExecStart={exec_start}\n"
        f"{extra}\n"
        "[Install]\n"
        f"{install}\n"
    )


def _build_homarr_sqlite(
    db_path: Path,
    *,
    board_id: str,
    board_name: str,
    bg_media_id: str,
    bg_filename: str,
    domain_suffix: str,
) -> None:
    """Create a realistic synthetic Homarr SQLite database at opt/homarr/db/db.sqlite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    webp_blob = make_valid_webp_bytes()
    png_blob = make_valid_png_bytes(128, 128)
    logo_media_id = "nv9u1eaer6cda5wpep4gwvpq"
    custom_css = (
        "/* Pure blurry sheer frosted-glass tiles over wallpaper */\n"
        ".mantine-Paper-root, .glass-tile {\n"
        "  backdrop-filter: blur(18px) saturate(140%);\n"
        "  -webkit-backdrop-filter: blur(18px) saturate(140%);\n"
        "  background: rgba(255, 255, 255, 0.07);\n"
        "  border: 1px solid rgba(255, 255, 255, 0.14);\n"
        "  border-radius: 16px;\n"
        "}\n"
    )

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE boards (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                is_public INTEGER NOT NULL DEFAULT 1,
                page_title TEXT,
                meta_title TEXT,
                logo_image_url TEXT,
                favicon_image_url TEXT,
                background_image_url TEXT,
                background_image_attachment TEXT,
                background_image_repeat TEXT,
                background_image_size TEXT,
                custom_css TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE medias (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                content BLOB NOT NULL,
                content_type TEXT NOT NULL,
                size INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                creator_id TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE apps (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                icon_url TEXT NOT NULL,
                href TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE items (
                id TEXT PRIMARY KEY,
                board_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                options TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            INSERT INTO boards (
                id, name, is_public, page_title, meta_title,
                logo_image_url, favicon_image_url, background_image_url,
                background_image_attachment, background_image_repeat, background_image_size,
                custom_css
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                board_id,
                board_name,
                1,
                f"{board_name} — Homarr",
                board_name,
                f"/api/user-medias/{logo_media_id}",
                f"/api/user-medias/{logo_media_id}",
                f"/api/user-medias/{bg_media_id}",
                "fixed",
                "no-repeat",
                "cover",
                custom_css,
            ),
        )
        cur.executemany(
            """
            INSERT INTO medias (id, name, content, content_type, size, created_at, creator_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    bg_media_id,
                    bg_filename,
                    sqlite3.Binary(webp_blob),
                    "image/webp",
                    len(webp_blob),
                    1733760000,
                    "admin",
                ),
                (
                    logo_media_id,
                    "xaebia-logo.png",
                    sqlite3.Binary(png_blob),
                    "image/png",
                    len(png_blob),
                    1733760000,
                    "admin",
                ),
            ],
        )
        cur.executemany(
            "INSERT INTO apps (id, name, description, icon_url, href) VALUES (?, ?, ?, ?, ?)",
            [
                ("app-jellyfin", "Jellyfin", "Media streaming", f"/api/user-medias/{logo_media_id}", f"https://watch.{domain_suffix}"),
                ("app-navidrome", "Navidrome", "Music library", f"/api/user-medias/{logo_media_id}", f"https://music.{domain_suffix}"),
                ("app-seerr", "Seerr", "Media requests", f"/api/user-medias/{logo_media_id}", f"https://requests.{domain_suffix}"),
                ("app-qbit", "qBittorrent", "Torrent client", f"/api/user-medias/{logo_media_id}", f"https://dl.{domain_suffix}"),
            ],
        )
        cur.executemany(
            "INSERT INTO items (id, board_id, kind, options) VALUES (?, ?, ?, ?)",
            [
                ("item-clock", board_id, "clock", json.dumps({"showDate": True, "is24Hour": True})),
                ("item-search", board_id, "search", json.dumps({"placeholder": "Search services..."})),
                ("item-app-jf", board_id, "app", json.dumps({"appId": "app-jellyfin"})),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def build_zima_snapshot(root: Path) -> dict[str, Any]:
    """Build sanitized synthetic zima filesystem snapshot covering 100% of zima_narwal_inventory.md."""
    root.mkdir(parents=True, exist_ok=True)

    # 1. Quadlet: adguard
    _write_text(
        root,
        "etc/containers/systemd/adguard.container",
        "[Unit]\nDescription=AdGuard Home DNS\n\n[Container]\nContainerName=adguard\n"
        "Image=docker.io/adguard/adguardhome:latest\nNetwork=headscale-net\n"
        "PublishPort=0.0.0.0:3000:80/tcp\nPublishPort=0.0.0.0:53:53/udp\n"
        "Volume=/opt/adguard/conf:/opt/adguardhome/conf\nVolume=/opt/adguard/work:/opt/adguardhome/work\n",
    )
    _write_text(
        root,
        "opt/adguard/conf/AdGuardHome.yaml",
        "http:\n  address: 0.0.0.0:3000\n  port: 3000\ndns:\n  port: 53\n  upstream_dns:\n"
        "    - https://dns.cloudflare.com/dns-query\n    - 1.1.1.1\n"
        "rewrites:\n  - domain: watch.z.narwallagram.com\n    answer: 100.64.0.6\n"
        "  - domain: home.z.narwallagram.com\n    answer: 100.64.0.6\n"
        "filters:\n  - enabled: true\n    url: https://adguardteam.github.io/HostlistsRegistry/assets/filter_1.txt\n",
    )

    # 2. 10 running container-*.service systemd units + 1 standalone exited coturn
    zima_unit_specs = [
        ("jellyfin", "docker.io/jellyfin/jellyfin:latest", ["0.0.0.0:8096:8096/tcp"], ["/var/lib/jellyfin/config:/config", "/var/lib/jellyfin/cache:/cache", "/srv/media:/media"]),
        ("jellyfin-proxy", "localhost/jellyfin-proxy:latest", ["0.0.0.0:8097:8097/tcp"], ["/opt/jellyfin-proxy/proxy.py:/proxy.py"]),
        ("navidrome", "docker.io/deluan/navidrome:latest", ["0.0.0.0:4533:4533/tcp"], ["/var/lib/navidrome/data:/data", "/srv/media/music:/music"], ["ND_MUSICFOLDER=/music", "ND_PORT=4533"]),
        ("navidrome-proxy", "localhost/navidrome-proxy:latest", ["0.0.0.0:4534:4534/tcp"], ["/opt/navidrome-proxy/proxy.py:/proxy.py"]),
        ("koito", "docker.io/gabehf/koito:latest", ["0.0.0.0:4110:4110/tcp"], ["/var/lib/koito:/etc/koito"]),
        ("kavita", "docker.io/jvmilazz0/kavita:latest", ["0.0.0.0:5000:5000/tcp"], ["/var/lib/kavita/config:/kavita/config", "/srv/media/books:/books"]),
        ("audiobookshelf", "ghcr.io/advplyr/audiobookshelf:latest", ["0.0.0.0:13378:80/tcp"], ["/var/lib/audiobookshelf/config:/config", "/srv/media/audiobooks:/audiobooks"]),
        ("dispatcharr", "ghcr.io/dispatcharr/dispatcharr:latest", ["0.0.0.0:9191:9191/tcp"], ["/opt/dispatcharr/data:/data", "/opt/TVPass.m3u:/data/playlists/TVPass.m3u"]),
        ("homarr", "ghcr.io/homarr-labs/homarr:latest", ["0.0.0.0:7575:7575/tcp"], ["/opt/homarr:/appdata"]),
        ("dashdot", "ghcr.io/mauricenino/dashdot:latest", ["0.0.0.0:3001:3001/tcp"], ["/:/mnt/host"]),
        ("coturn", "docker.io/coturn/coturn:4.8.0", ["0.0.0.0:3477:3477/tcp", "0.0.0.0:3477:3477/udp"], ["/etc/coturn/turnserver.conf:/etc/coturn/turnserver.conf"]),
    ]
    for name, image, ports, vols, *rest in zima_unit_specs:
        env_list = rest[0] if rest else []
        _write_text(
            root,
            f"etc/systemd/system/container-{name}.service",
            _systemd_container_unit(name, image, ports, vols, env_list),
        )

    # 3. pod_media compose (7 containers)
    _write_text(
        root,
        "opt/media/compose.yaml",
        "services:\n"
        "  gluetun:\n"
        "    image: qmcgaw/gluetun:latest\n"
        "    ports:\n      - \"6881:6881\"\n      - \"8000:8000\"\n      - \"8081:8081\"\n      - \"8191:8191\"\n      - \"9696:9696\"\n"
        "    volumes:\n      - /opt/media/gluetun:/gluetun\n"
        "    environment:\n      - VPN_SERVICE_PROVIDER=private internet access\n      - SERVER_REGIONS=Netherlands\n"
        "  qbittorrent:\n"
        "    image: linuxserver/qbittorrent:latest\n"
        "    network_mode: service:gluetun\n"
        "    volumes:\n      - /opt/media/qbittorrent:/config\n      - /srv/media:/data\n"
        "  sonarr:\n"
        "    image: linuxserver/sonarr:latest\n"
        "    ports:\n      - \"8989:8989\"\n"
        "    volumes:\n      - /opt/media/sonarr:/config\n      - /srv/media:/data\n"
        "  radarr:\n"
        "    image: linuxserver/radarr:latest\n"
        "    ports:\n      - \"7878:7878\"\n"
        "    volumes:\n      - /opt/media/radarr:/config\n      - /srv/media:/data\n"
        "  lidarr:\n"
        "    image: linuxserver/lidarr:latest\n"
        "    ports:\n      - \"8686:8686\"\n"
        "    volumes:\n      - /opt/media/lidarr:/config\n      - /srv/media:/data\n"
        "  bazarr:\n"
        "    image: linuxserver/bazarr:latest\n"
        "    ports:\n      - \"6767:6767\"\n"
        "    volumes:\n      - /opt/media/bazarr:/config\n      - /srv/media:/data\n"
        "  seerr:\n"
        "    image: seerr/seerr:latest\n"
        "    ports:\n      - \"5055:5055\"\n"
        "    volumes:\n      - /opt/media/seerr:/app/config\n",
    )

    # 4. pod_immich compose (4 containers)
    _write_text(
        root,
        "opt/immich/compose.yaml",
        "services:\n"
        "  immich_postgres:\n"
        "    image: ghcr.io/immich-app/postgres:14-vectorchord0.3.0-pgvectors0.2.0\n"
        "    volumes:\n      - /opt/immich/postgres:/var/lib/postgresql/data\n"
        "  immich_redis:\n"
        "    image: docker.io/valkey/valkey:9\n"
        "    volumes:\n      - /opt/immich/redis:/data\n"
        "  immich_server:\n"
        "    image: ghcr.io/immich-app/immich-server:release\n"
        "    ports:\n      - \"2283:2283\"\n"
        "    volumes:\n      - /srv/photos:/data\n      - /srv/photos/external:/external-media\n"
        "  immich_ml:\n"
        "    image: ghcr.io/immich-app/immich-machine-learning:release\n"
        "    volumes:\n      - /opt/immich/ml-cache:/cache\n",
    )

    # 5. pod_dograh compose (7 containers)
    _write_text(
        root,
        "root/dograh/podman-compose.yaml",
        "services:\n"
        "  dograh_postgres_1:\n"
        "    image: pgvector/pgvector:pg17\n"
        "    volumes:\n      - dograh_postgres_data:/var/lib/postgresql/data\n"
        "  dograh_redis_1:\n"
        "    image: redis:7\n"
        "    volumes:\n      - dograh_redis_data:/data\n"
        "  minio:\n"
        "    image: minio/minio:latest\n"
        "    ports:\n      - \"9000:9000\"\n      - \"9001:9001\"\n"
        "  dograh-voice:\n"
        "    image: python:3.12-slim\n"
        "    ports:\n      - \"127.0.0.1:5800:5800\"\n"
        "  dograh_api_1:\n"
        "    image: localhost/dograh-api:latest\n"
        "    ports:\n      - \"8000:8000\"\n"
        "  dograh_ui_1:\n"
        "    image: localhost/dograh-ui:latest\n"
        "    ports:\n      - \"3010:3010\"\n"
        "  eliza-gateway:\n"
        "    image: nginx:alpine\n"
        "    ports:\n      - \"0.0.0.0:3010:3010\"\n",
    )

    # 6. *Arr configs + qBittorrent + Gluetun + Jellyfin + Immich + IPTV + Radicle
    _write_text(
        root,
        "opt/media/qbittorrent/qBittorrent.conf",
        "[Preferences]\nWebUI\\Port=8081\nDownloads\\SavePath=/data/downloads\nConnection\\Interface=tun0\n",
    )
    _write_text(root, "opt/media/gluetun/piaportforward.json", '{"port": 51423}\n')
    for app, port in (("sonarr", 8989), ("radarr", 7878), ("lidarr", 8686)):
        _write_text(
            root,
            f"opt/media/{app}/config.xml",
            f"<Config><Port>{port}</Port><ApiKey><REDACTED></ApiKey><InstanceName>{app}</InstanceName><UrlBase>/{app}</UrlBase></Config>\n",
        )
    _write_text(
        root,
        "opt/media/bazarr/config/config.yaml",
        "general:\n  port: 6767\n  base_url: /bazarr\nauth:\n  apikey: <REDACTED>\n",
    )
    _write_text(root, "opt/media/seerr/settings.json", '{"main": {"port": 5055, "applicationTitle": "Seerr"}}\n')

    _write_text(
        root,
        "var/lib/jellyfin/config/system.xml",
        "<ServerConfiguration><ServerName>zima-jellyfin</ServerName></ServerConfiguration>\n",
    )
    _write_text(
        root,
        "var/lib/jellyfin/config/network.xml",
        "<NetworkConfiguration><PublishedServerUriBySubnet>all=http://watch.z.narwallagram.com</PublishedServerUriBySubnet></NetworkConfiguration>\n",
    )
    _write_text(root, "var/lib/jellyfin/watch_history.json", '[{"title":"Severance S02E01","played":true}]\n')

    _write_text(root, "opt/immich/.env", "UPLOAD_LOCATION=/srv/photos\nDB_DATABASE_NAME=immich\n")
    _write_text(root, "opt/immich/albums.json", '[{"id":"alb-1","albumName":"Zima Archive"}]\n')

    _write_text(root, "opt/TVPass.m3u", "#EXTM3U\n#EXTINF:-1 tvg-id=\"ch1\",Test Channel\nhttp://127.0.0.1:9191/stream/1\n")
    _write_text(root, "opt/dispatcharr/docker-compose.yml", "services:\n  dispatcharr:\n    image: ghcr.io/dispatcharr/dispatcharr:latest\n    ports:\n      - \"9191:9191\"\n")
    _write_text(root, "srv/media/radicle/.radicle/config.json", '{"node":{"alias":"zima-seed","listen":["0.0.0.0:8776"]}}\n')
    _write_text(root, "srv/media/radicle/.radicle/keys/radicle", "<REDACTED-SSH-ED25519-KEY>\n")

    # 7. Caddyfiles on zima (14 + 1 + 4 = 19 site blocks / 18 unique hosts)
    zima_caddy_routes = [
        ("http://home.z.narwallagram.com", "127.0.0.1:7575"),
        ("http://dash.z.narwallagram.com", "127.0.0.1:3001"),
        ("http://watch.z.narwallagram.com", "127.0.0.1:8097"),
        ("http://music.z.narwallagram.com", "127.0.0.1:4534"),
        ("http://books.z.narwallagram.com", "127.0.0.1:5000"),
        ("http://audiobooks.z.narwallagram.com", "127.0.0.1:13378"),
        ("http://listen.z.narwallagram.com", "127.0.0.1:4110"),
        ("http://shows.z.narwallagram.com", "127.0.0.1:8989"),
        ("http://movies.z.narwallagram.com", "127.0.0.1:7878"),
        ("http://tunes.z.narwallagram.com", "127.0.0.1:8686"),
        ("http://subs.z.narwallagram.com", "127.0.0.1:6767"),
        ("http://index.z.narwallagram.com", "127.0.0.1:9696"),
        ("http://requests.z.narwallagram.com", "127.0.0.1:5055"),
        ("http://dl.z.narwallagram.com", "127.0.0.1:8081"),
    ]
    caddy_zima_txt = "\n".join(f"{h} {{\n  reverse_proxy {up}\n}}\n" for h, up in zima_caddy_routes)
    _write_text(root, "etc/caddy/Caddyfile.zima", caddy_zima_txt)
    _write_text(root, "etc/caddy/Caddyfile", "http://tv.z.narwallagram.com {\n  reverse_proxy 127.0.0.1:9191\n}\n")
    opt_caddy = "\n".join(
        f"{h} {{\n  reverse_proxy {up}\n}}\n"
        for h, up in [
            ("http://sys.z.narwallagram.com", "127.0.0.1:3001"),
            ("http://qui.z.narwallagram.com", "127.0.0.1:7476"),
            ("http://im.z.narwallagram.com", "127.0.0.1:2283"),
            ("http://dns.z.narwallagram.com", "127.0.0.1:3000"),
        ]
    )
    _write_text(root, "opt/caddy-zima/Caddyfile", opt_caddy)

    # 8. Native active (6) + inactive/template units (5) + storage/cron/GPU
    _write_text(root, "opt/qui/config.toml", 'host = "0.0.0.0"\nport = 7476\ndb = "/opt/qui/qui.db"\n')
    _write_text(root, "etc/systemd/system/qui.service", _systemd_native_unit("qui.service", "/opt/qui/qui serve --config-dir /opt/qui"))
    _write_text(root, "etc/systemd/system/smbd.service", _systemd_native_unit("smbd.service", "/usr/sbin/smbd --foreground"))
    _write_text(root, "etc/systemd/system/nfs-server.service", _systemd_native_unit("nfs-server.service", "/usr/sbin/rpc.nfsd"))
    _write_text(root, "etc/systemd/system/tailscaled.service", _systemd_native_unit("tailscaled.service", "/usr/sbin/tailscaled"))
    _write_text(root, "etc/systemd/system/cockpit.socket", "[Unit]\nDescription=Cockpit Socket\n[Socket]\nListenStream=9090\n")
    _write_text(root, "etc/systemd/system/smartmontools.service", _systemd_native_unit("smartmontools.service", "/usr/sbin/smartd -n"))
    _write_text(root, "etc/systemd/system/caddy-zima.service", _systemd_native_unit("caddy-zima.service", "/usr/bin/caddy run --config /etc/caddy/Caddyfile.zima", enabled=False))
    _write_text(root, "etc/systemd/system/immich.service", _systemd_native_unit("immich.service", "/usr/bin/podman-compose -f /opt/immich/compose.yaml up", enabled=False))
    _write_text(root, "etc/systemd/system/radicle-node.service", _systemd_native_unit("radicle-node.service", "/root/.radicle/bin/radicle-node --listen 0.0.0.0:8776", enabled=False))
    _write_text(root, "etc/systemd/system/sexos-runner@.service", _systemd_native_unit("sexos-runner@.service", "/usr/local/bin/sexos-runner-slot %i", enabled=False))
    _write_text(root, "etc/systemd/system/srv-media-vps.automount", "[Unit]\nDescription=Automount narwal media\n[Automount]\nWhere=/srv/media/vps\n")
    _write_text(root, "etc/systemd/system/srv-media-vps.mount", "[Unit]\nDescription=SSHFS narwal media\n[Mount]\nWhat=root@100.64.0.3:/srv/media\nWhere=/srv/media/vps\nType=fuse.sshfs\n")

    _write_text(
        root,
        "etc/samba/smb.conf",
        "[global]\n  workgroup = WORKGROUP\n  server string = zima\n[media]\n  path = /srv/media\n  read only = no\n[photos]\n  path = /srv/photos\n  read only = yes\n",
    )
    _write_text(root, "etc/exports", "/srv/media 100.64.0.3(rw,sync,no_subtree_check,no_root_squash)\n")
    _write_text(
        root,
        "etc/fstab",
        "/dev/nvme0n1p2 / ext4 errors=remount-ro 0 1\n"
        "/dev/nvme0n1p1 /boot/efi vfat umask=0077 0 1\n"
        "/dev/sdb /srv/photos btrfs defaults,noatime 0 0\n"
        "/dev/sdc /srv/media btrfs defaults,noatime 0 0\n"
        "# /dev/sda 7.3T ST8000DM004 unmounted\n",
    )
    _write_text(root, "opt/enable-gpu.sh", "#!/bin/sh\necho 'RTX 2000E + Iris Xe /dev/dri'\n")
    _write_text(root, "var/spool/cron/crontabs/root", "*/2 * * * * /opt/media/pf-sync.sh\n")
    _build_homarr_sqlite(
        root / "opt" / "homarr" / "db" / "db.sqlite",
        board_id="board-xaebia",
        board_name="Xaebia",
        bg_media_id="be95ixfl21nvy90dubyxizsa",
        bg_filename="zima-homarr-bg.webp",
        domain_suffix="z.narwallagram.com",
    )

    return {
        "host": "zima",
        "expected_containers": [
            "adguard", "jellyfin", "jellyfin-proxy", "navidrome", "navidrome-proxy",
            "koito", "kavita", "audiobookshelf", "dispatcharr", "homarr", "dashdot",
            "gluetun", "qbittorrent", "sonarr", "radarr", "lidarr", "bazarr", "seerr",
            "immich_postgres", "immich_redis", "immich_server", "immich_ml",
            "dograh_postgres_1", "dograh_redis_1", "minio", "dograh-voice", "dograh_api_1", "dograh_ui_1", "eliza-gateway",
            "coturn",
        ],
        "expected_caddy_hosts": [
            "home.z.narwallagram.com", "dash.z.narwallagram.com", "watch.z.narwallagram.com",
            "music.z.narwallagram.com", "books.z.narwallagram.com", "audiobooks.z.narwallagram.com",
            "listen.z.narwallagram.com", "shows.z.narwallagram.com", "movies.z.narwallagram.com",
            "tunes.z.narwallagram.com", "subs.z.narwallagram.com", "index.z.narwallagram.com",
            "requests.z.narwallagram.com", "dl.z.narwallagram.com", "tv.z.narwallagram.com",
            "sys.z.narwallagram.com", "qui.z.narwallagram.com", "im.z.narwallagram.com",
            "dns.z.narwallagram.com",
        ],
        "expected_native_units": [
            "qui.service", "smbd.service", "nfs-server.service", "tailscaled.service",
            "cockpit.socket", "smartmontools.service", "caddy-zima.service", "immich.service",
            "radicle-node.service", "sexos-runner@.service", "srv-media-vps.automount",
        ],
        "expected_crons": ["/opt/media/pf-sync.sh"],
        "expected_homarr": {
            "db_path": "opt/homarr/db/db.sqlite",
            "board": "Xaebia",
            "wallpaper": "zima-homarr-bg.webp",
            "logo": "xaebia-logo.png",
        },
    }


def build_narwal_snapshot(root: Path) -> dict[str, Any]:
    """Build sanitized synthetic narwal filesystem snapshot covering 100% of zima_narwal_inventory.md."""
    root.mkdir(parents=True, exist_ok=True)

    # 1. Core + Nextcloud + Collabora + Media/Telemetry container-*.service (19 units)
    narwal_units = [
        ("caddy", "docker.io/caddy:latest", ["0.0.0.0:80:80/tcp", "0.0.0.0:443:443/tcp", "127.0.0.1:2019:2019/tcp"], ["/etc/caddy/Caddyfile:/etc/caddy/Caddyfile", "/var/lib/caddy:/data"]),
        ("adguard", "docker.io/adguard/adguardhome:latest", ["100.64.0.3:53:53/udp", "0.0.0.0:3002:3000/tcp"], ["/opt/adguard/conf:/opt/adguardhome/conf"]),
        ("headplane", "ghcr.io/tale/headplane:latest-shell", ["0.0.0.0:3000:3000/tcp"], ["/etc/headplane/config.yaml:/etc/headplane/config.yaml"]),
        ("nextcloud", "docker.io/nextcloud:31-apache", ["0.0.0.0:80:80/tcp"], ["nextcloud_html:/var/www/html", "/srv/media/videos:/mnt/videos"]),
        ("nextcloud-db", "docker.io/postgres:17-alpine", ["5432:5432"], ["nextcloud_db:/var/lib/postgresql/data"]),
        ("nextcloud-redis", "docker.io/redis:7-alpine", ["6379:6379"], ["nextcloud_redis:/data"]),
        ("collabora", "docker.io/collabora/code:latest", ["9980:9980"], []),
        ("jellyfin", "docker.io/jellyfin/jellyfin:latest", ["0.0.0.0:8096:8096/tcp"], ["/var/lib/jellyfin/config:/config", "/srv/media:/media"]),
        ("jellyfin-proxy", "localhost/jellyfin-proxy:latest", ["8097:8097"], ["/opt/jellyfin-proxy/proxy.py:/proxy.py"]),
        ("navidrome", "docker.io/deluan/navidrome:latest", ["0.0.0.0:4533:4533/tcp"], ["/var/lib/navidrome/data:/data", "/srv/media/music:/music"]),
        ("navidrome-proxy", "localhost/navidrome-proxy:latest", ["4534:4534"], ["/opt/navidrome-proxy/proxy.py:/proxy.py"]),
        ("koito", "docker.io/gabehf/koito:latest", ["0.0.0.0:4110:4110/tcp"], ["/var/lib/koito:/etc/koito"]),
        ("kavita", "docker.io/jvmilazz0/kavita:latest", ["0.0.0.0:5000:5000/tcp"], ["/var/lib/kavita/config:/kavita/config", "/srv/media/books:/books"]),
        ("audiobookshelf", "ghcr.io/advplyr/audiobookshelf:latest", ["0.0.0.0:13378:80/tcp"], ["/var/lib/audiobookshelf/config:/config", "/srv/media/audiobooks:/audiobooks"]),
        ("tracearr", "darkalchemy2137/distracearr:latest", ["0.0.0.0:3030:3000/tcp"], ["/opt/tracearr/data:/data"]),
        ("homarr", "ghcr.io/homarr-labs/homarr:latest", ["7575:7575"], ["/opt/homarr:/appdata"]),
        ("homarr-proxy", "localhost/homarr-proxy:latest", ["0.0.0.0:61210:61210/tcp"], []),
        ("dashdot", "ghcr.io/mauricenino/dashdot:latest", ["0.0.0.0:3001:3001/tcp"], ["/:/mnt/host"]),
        ("glances", "nicolargo/glances:latest", ["0.0.0.0:61208:61208/tcp"], []),
    ]
    for name, image, ports, vols in narwal_units:
        _write_text(root, f"etc/systemd/system/container-{name}.service", _systemd_container_unit(name, image, ports, vols))

    # 2. pod_media (11 containers: 10 running + 1 exited flaresolverr)
    _write_text(
        root,
        "opt/compose/media/compose.yaml",
        "services:\n"
        "  gluetun:\n    image: qmcgaw/gluetun:latest\n    ports:\n      - \"6881:6881\"\n      - \"8081:8081\"\n      - \"9117:9117\"\n      - \"9696:9696\"\n"
        "  qbittorrent:\n    image: linuxserver/qbittorrent:latest\n    network_mode: service:gluetun\n    volumes:\n      - /opt/compose/media/qbittorrent:/config\n      - /data/media:/data\n"
        "  prowlarr:\n    image: linuxserver/prowlarr:latest\n    network_mode: service:gluetun\n    ports:\n      - \"9696:9696\"\n"
        "  jackett:\n    image: linuxserver/jackett:latest\n    network_mode: service:gluetun\n    ports:\n      - \"9117:9117\"\n"
        "  sonarr:\n    image: linuxserver/sonarr:latest\n    ports:\n      - \"8989:8989\"\n"
        "  radarr:\n    image: linuxserver/radarr:latest\n    ports:\n      - \"7878:7878\"\n"
        "  lidarr:\n    image: linuxserver/lidarr:latest\n    ports:\n      - \"8686:8686\"\n"
        "  bazarr:\n    image: linuxserver/bazarr:latest\n    ports:\n      - \"6767:6767\"\n"
        "  seerr:\n    image: seerr/seerr:latest\n    ports:\n      - \"5055:5055\"\n"
        "  whisparr:\n    image: hotio/whisparr:latest\n    ports:\n      - \"6969:6969\"\n"
        "  flaresolverr:\n    image: ghcr.io/flaresolverr/flaresolverr:latest\n    network_mode: service:gluetun\n    ports:\n      - \"8191:8191\"\n",
    )

    # 3. pod_rustdesk (3 containers)
    _write_text(
        root,
        "opt/rustdesk/compose.yaml",
        "services:\n"
        "  rustdesk-hbbs:\n    image: rustdesk/rustdesk-server:latest\n    ports:\n      - \"21115:21115\"\n      - \"21116:21116\"\n      - \"21118:21118\"\n"
        "  rustdesk-hbbr:\n    image: rustdesk/rustdesk-server:latest\n    ports:\n      - \"21117:21117\"\n      - \"21119:21119\"\n"
        "  rustdesk-api:\n    image: lejianwen/rustdesk-api:latest\n    ports:\n      - \"21114:21114\"\n",
    )

    # 4. pod_narwal XMetaspace (7 containers)
    _write_text(
        root,
        "opt/xmeta/deploy/narwal/docker-compose.yml",
        "services:\n"
        "  xmeta-postgres:\n    image: postgres:17-alpine\n    ports:\n      - \"127.0.0.1:55433:5432\"\n"
        "  xmeta-synapse:\n    image: matrixdotorg/synapse:latest\n    ports:\n      - \"127.0.0.1:8008:8008\"\n      - \"8448:8448\"\n"
        "  xmeta-mas:\n    image: ghcr.io/element-hq/matrix-authentication-service:latest\n    ports:\n      - \"127.0.0.1:8083:8080\"\n"
        "  xmeta-passport:\n    image: node:22-alpine\n    ports:\n      - \"127.0.0.1:8091:8091\"\n"
        "  xmeta-realtime:\n    image: node:22-alpine\n    ports:\n      - \"127.0.0.1:8092:8092\"\n"
        "  xmeta-world:\n    image: node:22-alpine\n    ports:\n      - \"127.0.0.1:8093:8093\"\n"
        "  xmeta-private-passage:\n    image: node:22-alpine\n    ports:\n      - \"127.0.0.1:8094:8094\"\n",
    )

    # 5. dresby-staging (7 containers)
    _write_text(
        root,
        "opt/dresby/compose.yaml",
        "services:\n"
        "  3c9923eba33d-infra:\n    image: k8s.gcr.io/pause:3.5\n    ports:\n      - \"127.0.0.1:3010:3002\"\n"
        "  dresby-staging-postgres:\n    image: pgvector/pgvector:pg16\n"
        "  dresby-staging-redis:\n    image: redis:7-alpine\n"
        "  dresby-staging-worker:\n    image: localhost/dresby-api:latest\n"
        "  dresby-staging-scheduler:\n    image: mcuadros/ofelia:latest\n"
        "  dresby-staging-minio:\n    image: minio/minio:latest\n"
        "  dresby-staging-api:\n    image: localhost/dresby-api:latest\n",
    )

    # 6. legacy dograh + coturn on narwal (9 containers)
    _write_text(
        root,
        "opt/dograh-legacy/compose.yaml",
        "services:\n"
        "  dograh-postgres-1:\n    image: pgvector/pgvector:pg17\n"
        "  dograh-redis-1:\n    image: redis:7\n"
        "  dograh-voice:\n    image: python:3.12-slim\n"
        "  dograh-api-1:\n    image: localhost/dograh-api:latest\n"
        "  dograh-ui-1:\n    image: localhost/dograh-ui:latest\n"
        "  dograh_init:\n    image: localhost/dograh-init:latest\n"
        "  minio:\n    image: minio/minio:latest\n"
        "  nginx_https:\n    image: nginx:alpine\n    ports:\n      - \"8888:8888\"\n"
        "  coturn:\n    image: coturn/coturn:4.8.0\n    ports:\n      - \"3479:3479\"\n      - \"5350:5350\"\n",
    )

    # 7. Dual Headscale + Headplane
    _write_text(
        root,
        "etc/headscale/config.yaml",
        "server_url: https://vpn.narwallagram.com\n"
        "listen_addr: 0.0.0.0:8080\n"
        "grpc_listen_addr: 127.0.0.1:50443\n"
        "metrics_listen_addr: 127.0.0.1:9090\n"
        "prefixes:\n  v4: 100.64.0.0/10\n  v6: fd7a:115c:a1e0::/48\n"
        "derp:\n  server:\n    enabled: true\n    region_id: 999\n    stun_listen_addr: 0.0.0.0:3478\n"
        "dns:\n  base_domain: net.narwallagram.com\n  split:\n    narwallagram.com:\n      - 100.64.0.3\n",
    )
    _write_text(root, "etc/headscale/acl.hujson", '{"acls":[{"action":"accept","src":["*"],"dst":["*:*"]}]}\n')
    _write_text(root, "var/lib/headscale/noise_private.key", "<REDACTED-NOISE-KEY-PRIMARY>\n")
    _write_text(root, "var/lib/headscale/derp_server_private.key", "<REDACTED-DERP-KEY>\n")
    _write_text(root, "etc/headscale/preauth_keys.txt", "preauth-primary-redacted\n")

    _write_text(
        root,
        "etc/headscale-sexos/config.yaml",
        "server_url: https://sexos-vpn.narwallagram.com\n"
        "listen_addr: 10.89.0.1:8088\n"
        "grpc_listen_addr: 127.0.0.1:50444\n"
        "prefixes:\n  v4: 100.85.0.0/16\n"
        "dns:\n  base_domain: sexos-net.narwallagram.com\n",
    )
    _write_text(root, "etc/headscale-sexos/acl.hujson", '{"acls":[{"action":"accept","src":["tag:sexos"],"dst":["tag:sexos:*"]}]}\n')
    _write_text(root, "var/lib/headscale-sexos/noise_private.key", "<REDACTED-NOISE-KEY-SEXOS>\n")
    _write_text(root, "etc/headscale-sexos/preauth_keys.txt", "preauth-sexos-redacted\n")
    _write_text(root, "etc/headplane/config.yaml", "server:\n  port: 3000\nheadscale:\n  config_path: /etc/headscale/config.yaml\n")

    # 8. AdGuard, Nextcloud, *Arr, qBittorrent, Qui
    _write_text(
        root,
        "opt/adguard/conf/AdGuardHome.yaml",
        "http:\n  address: 0.0.0.0:3002\n  port: 3002\ndns:\n  port: 53\n  upstream_dns:\n    - 1.1.1.1\n"
        "rewrites:\n  - domain: cloud.narwallagram.com\n    answer: 100.64.0.3\n"
        "filters:\n  - enabled: true\n    url: https://adguardteam.github.io/HostlistsRegistry/assets/filter_1.txt\n",
    )
    _write_text(
        root,
        "var/lib/nextcloud/config/config.php",
        "<?php\n$CONFIG = array(\n  'trusted_domains' => array(0 => 'cloud.narwallagram.com', 1 => 'www.cloud.narwallagram.com'),\n"
        "  'datadirectory' => '/var/www/html/data',\n  'overwrite.cli.url' => 'https://cloud.narwallagram.com',\n);\n",
    )
    _write_text(root, "opt/compose/media/qbittorrent/qBittorrent.conf", "[Preferences]\nWebUI\\Port=8081\nDownloads\\SavePath=/data/media\nConnection\\Interface=tun0\n")
    for app, port in (("prowlarr", 9696), ("sonarr", 8989), ("radarr", 7878), ("lidarr", 8686), ("whisparr", 6969)):
        _write_text(
            root,
            f"opt/compose/media/{app}/config.xml",
            f"<Config><Port>{port}</Port><ApiKey><REDACTED></ApiKey><InstanceName>{app}</InstanceName></Config>\n",
        )
    _write_text(root, "opt/compose/media/bazarr/config/config.yaml", "general:\n  port: 6767\nauth:\n  apikey: <REDACTED>\n")
    _write_text(root, "opt/compose/media/jackett/ServerConfig.json", '{"Port": 9117, "APIKey": "<REDACTED>"}\n')
    _write_text(root, "opt/compose/media/seerr/settings.json", '{"main": {"port": 5055}}\n')
    _write_text(root, "opt/qui/config.toml", 'host = "0.0.0.0"\nport = 7476\n')

    # 9. 62 Caddy site blocks across Caddyfile (55) + xmeta.caddy (7)
    caddy_55 = [
        ("vpn.narwallagram.com", "10.89.0.1:8080"),
        ("sexos-vpn.narwallagram.com", "10.89.0.1:8088"),
        ("admin.narwallagram.com", "headplane:3000"),
        ("http://153.75.251.202", "headplane:3000"),
        ("cloud.narwallagram.com", "nextcloud:80"),
        ("www.cloud.narwallagram.com", "redir https://cloud.narwallagram.com"),
        ("docs.narwallagram.com", "collabora:9980"),
        ("office.narwallagram.com", "redir https://cloud.narwallagram.com"),
        ("watch.narwallagram.com", "jellyfin-proxy:8097"),
        ("x.narwallagram.com", "jellyfin-proxy:8097"),
        ("www.x.narwallagram.com", "jellyfin-proxy:8097"),
        ("music.narwallagram.com", "navidrome-proxy:4534"),
        ("books.narwallagram.com", "kavita:5000"),
        ("audiobooks.narwallagram.com", "audiobookshelf:80"),
        ("listen.narwallagram.com", "koito:4110"),
        ("sys.narwallagram.com", "10.89.0.1:61209"),
        ("home.narwallagram.com", "homarr-proxy:61210"),
        ("dash.narwallagram.com", "dashdot:3001"),
        ("tv.narwallagram.com", "10.89.0.1:9191"),
        ("kawai.narwallagram.com", "file_server /data/airi"),
        ("data.narwallagram.com", "file_server /data/narwallagram"),
        ("narhorn.narwallagram.com", "10.89.0.1:4000"),
        ("rd.narwallagram.com", "rustdesk-api:21114"),
        ("dns.narwallagram.com", "adguard:80"),
        ("track.narwallagram.com", "tracearr:3000"),
        ("region.narwallagram.com", "10.89.0.1:8880"),
        ("qui.narwallagram.com", "10.89.0.1:7476"),
        ("adults.narwallagram.com", "172.39.0.9:6969"),
        ("requests.narwallagram.com", "172.39.0.7:5055"),
        ("movies.narwallagram.com", "172.39.0.4:7878"),
        ("shows.narwallagram.com", "172.39.0.3:8989"),
        ("tunes.narwallagram.com", "172.39.0.5:8686"),
        ("subs.narwallagram.com", "172.39.0.6:6767"),
        ("index.narwallagram.com", "172.39.0.2:9696"),
        ("dl.narwallagram.com", "172.39.0.2:8081"),
        ("watch.z.narwallagram.com", "100.64.0.6:8097"),
        ("music.z.narwallagram.com", "100.64.0.6:4534"),
        ("home.z.narwallagram.com", "100.64.0.6:7575"),
        ("books.z.narwallagram.com", "100.64.0.6:5000"),
        ("audiobooks.z.narwallagram.com", "100.64.0.6:13378"),
        ("listen.z.narwallagram.com", "100.64.0.6:4110"),
        ("adults.z.narwallagram.com", "100.64.0.6:6969"),
        ("movies.z.narwallagram.com", "100.64.0.6:7878"),
        ("shows.z.narwallagram.com", "100.64.0.6:8989"),
        ("tunes.z.narwallagram.com", "100.64.0.6:8686"),
        ("subs.z.narwallagram.com", "100.64.0.6:6767"),
        ("index.z.narwallagram.com", "100.64.0.6:9696"),
        ("dl.z.narwallagram.com", "100.64.0.6:8081"),
        ("sys.z.narwallagram.com", "100.64.0.6:3001"),
        ("dash.z.narwallagram.com", "100.64.0.6:3001"),
        ("qui.z.narwallagram.com", "100.64.0.6:7476"),
        ("im.z.narwallagram.com", "100.64.0.6:2283"),
        ("dns.z.narwallagram.com", "100.64.0.6:3000"),
        ("requests.z.narwallagram.com", "172.39.0.7:5055"),
        ("play.latterwave.com", "file_server /data/play.latterwave.com"),
    ]
    caddy_blocks: list[str] = ["{\n  email admin@narwallagram.com\n}\nimport /etc/caddy/config/xmeta.caddy\n"]
    for host, target in caddy_55:
        if target.startswith("redir "):
            caddy_blocks.append(f"{host} {{\n  {target}{{uri}} permanent\n}}\n")
        elif target.startswith("file_server "):
            caddy_blocks.append(f"{host} {{\n  root * {target.split(' ', 1)[1]}\n  file_server\n}}\n")
        else:
            caddy_blocks.append(f"{host} {{\n  reverse_proxy {target}\n}}\n")
    _write_text(root, "etc/caddy/Caddyfile", "\n".join(caddy_blocks))

    xmeta_7 = [
        ("passport.xirtus.com", "xmeta-passport:8091"),
        ("metaspace.xirtus.com", "xmeta-world:8093"),
        ("realtime.xirtus.com", "xmeta-realtime:8092"),
        ("matrix.xirtus.com", "xmeta-synapse:8008"),
        ("matrix.xirtus.com:8448", "xmeta-synapse:8008"),
        ("auth.xirtus.com", "xmeta-mas:8080"),
        ("passage.xirtus.com", "xmeta-private-passage:8094"),
    ]
    _write_text(
        root,
        "etc/caddy/config/xmeta.caddy",
        "\n".join(f"{h} {{\n  reverse_proxy {up}\n}}\n" for h, up in xmeta_7),
    )

    # 10. Native units (10 active + 4 disabled), 6 timers, 7 crons, firewall, fstab
    native_units = [
        ("headscale.service", "/usr/bin/headscale serve -c /etc/headscale/config.yaml", True),
        ("headscale-sexos.service", "/usr/bin/headscale serve -c /etc/headscale-sexos/config.yaml", True),
        ("qui.service", "/opt/qui/qui serve --config-dir /opt/qui", True),
        ("glances-proxy.service", "/usr/bin/python3 /opt/sys-monitor/proxy.py", True),
        ("vpn-widget.service", "/usr/bin/python3 /opt/media/vpn-widget.py", True),
        ("narhorn-bridge.service", "/usr/bin/node /opt/narhorn/bridge/server.js", True),
        ("narwal-guard.service", "/usr/sbin/nft -f /etc/narwal/guard.nft", True),
        ("zima-mount.service", "/usr/local/bin/zima-mount.sh", True),
        ("tailscaled.service", "/usr/sbin/tailscaled", True),
        ("avahi-daemon.service", "/usr/sbin/avahi-daemon -s", True),
        ("qui-proxy.service", "/usr/bin/python3 /opt/qui/proxy.py", False),
        ("homarr-proxy.service", "/usr/bin/python3 /opt/homarr/proxy.py", False),
        ("navidrome-proxy.service", "/usr/bin/python3 /opt/navidrome/proxy.py", False),
        ("health-server.service", "/usr/bin/python3 /opt/health/server.py", False),
    ]
    for uname, exec_cmd, en in native_units:
        _write_text(root, f"etc/systemd/system/{uname}", _systemd_native_unit(uname, exec_cmd, enabled=en))

    timers = [
        "narwal-autoheal.timer",
        "navidrome-cleanup.timer",
        "xmeta-mas-watchdog.timer",
        "nfs-health-check.timer",
        "vps-cache-cleanup.timer",
        "collabora-idle-check.timer",
    ]
    for tname in timers:
        _write_text(root, f"etc/systemd/system/{tname}", f"[Unit]\nDescription={tname}\n[Timer]\nOnUnitActiveSec=5m\n[Install]\nWantedBy=timers.target\n")

    _write_text(
        root,
        "var/spool/cron/crontabs/root",
        "*/5 * * * * /opt/tweet-fetcher.py\n"
        "*/5 * * * * /opt/cf-proxy.py\n"
        "*/2 * * * * /opt/iss-proxy.py\n"
        "0 * * * * /usr/local/bin/narwal-sync.sh\n"
        "* * * * * /opt/dresby/shared/staging/monitoring/health-check.sh\n"
        "*/20 * * * * /opt/network-feed.py\n",
    )
    _write_text(root, "etc/cron.d/nextcloud", "*/5 * * * * www-data php -f /var/www/html/cron.php\n")
    _write_text(
        root,
        "etc/narwal/guard.nft",
        "table inet narwal_guard {\n  chain prerouting {\n    type filter hook prerouting priority -150; policy accept;\n"
        "    iifname \"eth0\" udp dport 6881 drop\n  }\n}\n",
    )
    _write_text(
        root,
        "etc/fstab",
        "/dev/sda4 / ext4 errors=remount-ro 0 1\n"
        "/dev/sda2 /boot ext4 defaults 0 2\n"
        "/dev/sda3 none swap sw 0 0\n"
        "/var/lib/containers/storage/volumes/nextcloud_html/_data/data/admin/files/Music /srv/media/music/Nextcloud none bind 0 0\n"
        "/data/media/downloads /srv/media/downloads none bind 0 0\n"
        "/srv/media/videos /data/media/videos none bind 0 0\n"
        "/data/media/tv /srv/media/tv none bind 0 0\n"
        "/data/media/movies /srv/media/movies none bind 0 0\n"
        "100.64.0.6:/srv/media /srv/media/zima nfs defaults,soft,nfsvers=3 0 0\n",
    )
    _build_homarr_sqlite(
        root / "opt" / "homarr" / "db" / "db.sqlite",
        board_id="board-narwallagram",
        board_name="Narwallagram",
        bg_media_id="l2fek56yvp7kvbu35np9rq0x",
        bg_filename="narwal-homarr-bg.webp",
        domain_suffix="narwallagram.com",
    )

    return {
        "host": "narwal",
        "expected_containers": [
            "caddy", "adguard", "headplane",
            "nextcloud", "nextcloud-db", "nextcloud-redis", "collabora",
            "jellyfin", "jellyfin-proxy", "navidrome", "navidrome-proxy", "koito", "kavita",
            "audiobookshelf", "tracearr", "homarr", "homarr-proxy", "dashdot", "glances",
            "gluetun", "qbittorrent", "prowlarr", "jackett", "sonarr", "radarr", "lidarr",
            "bazarr", "seerr", "whisparr", "flaresolverr",
            "rustdesk-hbbs", "rustdesk-hbbr", "rustdesk-api",
            "xmeta-postgres", "xmeta-synapse", "xmeta-mas", "xmeta-passport", "xmeta-realtime",
            "xmeta-world", "xmeta-private-passage",
            "3c9923eba33d-infra", "dresby-staging-postgres", "dresby-staging-redis",
            "dresby-staging-worker", "dresby-staging-scheduler", "dresby-staging-minio", "dresby-staging-api",
            "dograh-postgres-1", "dograh-redis-1", "dograh-voice", "dograh-api-1", "dograh-ui-1",
            "dograh_init", "minio", "nginx_https", "coturn",
        ],
        "expected_caddy_count": 62,
        "expected_caddy_hosts": [h for h, _ in caddy_55] + [h for h, _ in xmeta_7],
        "expected_headscale_urls": ["https://vpn.narwallagram.com", "https://sexos-vpn.narwallagram.com"],
        "expected_native_units": [u for u, _, _ in native_units],
        "expected_timers": timers,
        "expected_crons_count": 7,
        "expected_homarr": {
            "db_path": "opt/homarr/db/db.sqlite",
            "board": "Narwallagram",
            "wallpaper": "narwal-homarr-bg.webp",
            "logo": "xaebia-logo.png",
        },
    }


def make_valid_png_bytes(width: int = 640, height: int = 360) -> bytes:
    """Create a valid non-blank RGBA PNG in pure stdlib (for harness/negative tests)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        r = (y * 3) & 0xFF
        g = (y * 5 + 40) & 0xFF
        b = (y * 7 + 80) & 0xFF
        row = bytes([r, g, b, 255]) * width
        raw.extend(row)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I4s", len(payload), tag) + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return PngValidator.PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def run_sex_migrate(args: list[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    ctx = get_context()
    return ctx.run_cmd([str(ctx.bin_path("sex-migrate")), *args], timeout=timeout)


def make_valid_webp_bytes() -> bytes:
    """Create a minimal valid lossless 1x1 VP8L WebP image in pure stdlib."""
    vp8l_payload = bytes.fromhex("2f0000000007507d47800880fe00")
    vp8l_chunk = b"VP8L" + struct.pack("<I", len(vp8l_payload)) + vp8l_payload
    return b"RIFF" + struct.pack("<I", 4 + len(vp8l_chunk)) + b"WEBP" + vp8l_chunk


def _iter_css_rules(css_text: str) -> list[tuple[str, str]]:
    """Extract (selector, declaration_body) pairs from CSS, descending into @media/@supports."""
    cleaned = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    rules: list[tuple[str, str]] = []
    i = 0
    n = len(cleaned)
    while i < n:
        brace = cleaned.find("{", i)
        if brace == -1:
            break
        header = cleaned[i:brace].strip()
        depth = 1
        j = brace + 1
        while j < n and depth > 0:
            ch = cleaned[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        body = cleaned[brace + 1 : j - 1] if depth == 0 else cleaned[brace + 1 :]
        header_l = header.lower()
        if header_l.startswith(("@media", "@supports")):
            rules.extend(_iter_css_rules(body))
        elif not header_l.startswith("@keyframes") and not header_l.startswith("@-webkit-keyframes"):
            rules.append((header, body))
        i = j
    return rules


def _assert_sheer_non_dark_glass_css(test_case: Any, css_src: str) -> None:
    """Verify pure blurry frosted glass (blur>=16px/saturate, sheer alpha<=0.22) and reject dark opaque tiles."""
    css_clean = re.sub(r"/\*.*?\*/", "", css_src, flags=re.S)
    test_case.assertIn("backdrop-filter", css_clean, "WebUI missing frosted-glass backdrop-filter CSS")
    test_case.assertRegex(
        css_clean,
        re.compile(r"backdrop-filter\s*:\s*[^;{}]*blur\("),
        "WebUI missing blur() inside backdrop-filter",
    )
    px_16_token = r"(?:1[6-9]|[2-9]\d|\d{3,})px"
    blur_literal_16_re = re.compile(rf"backdrop-filter\s*:\s*[^;{{}}]*blur\(\s*{px_16_token}\s*\)", re.I)
    blur_var_re = re.compile(
        r"backdrop-filter\s*:\s*[^;{}]*blur\(\s*var\(\s*(--[a-z0-9-]+)(?:\s*,\s*([^)]+?))?\s*\)\s*\)",
        re.I,
    )
    test_case.assertRegex(
        css_clean,
        re.compile(r"backdrop-filter\s*:\s*[^;{}]*saturate\("),
        "WebUI missing saturate(...) inside backdrop-filter",
    )
    sheer_bg_re = re.compile(
        r"(?:background(?:-color)?|--(?:glass|panel|card|tile|widget|surface)[a-z0-9-]*)\s*:\s*[^;{}]*?"
        r"rgba\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*(?:0?\.(?:0\d*|1\d*|2[0-2]?))\s*\)"
    )
    test_case.assertRegex(
        css_clean,
        sheer_bg_re,
        "WebUI missing ultra-sheer rgba(..., <=0.22) glass surface token (e.g. 0.07 or 0.12)",
    )

    dark_hex_re = re.compile(r"(?:^|[\s,:])#(?:[0-3][0-9a-f]{5}|[0-3][0-9a-f]{2})(?![0-9a-f])")
    rgba_re = re.compile(r"rgba\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*([0-9]*\.?[0-9]+)\s*\)")
    rgb_re = re.compile(r"rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)")
    tile_sel_re = re.compile(
        r"(?:\.|#)(?:[a-z0-9_-]*-)?(?:tile|kpi|box|panel|card|glass|widget|launch-card|launch-btn|launcher|clock|search|floating|hud)\b"
    )
    excluded_sel_re = re.compile(r"term|toast|\.primary\b|kbd|code")

    rules = _iter_css_rules(css_clean)
    css_vars: dict[str, str] = {}
    for _sel, body in rules:
        for vm in re.finditer(r"(--[a-z0-9-]+)\s*:\s*([^;]+)", body, re.I):
            css_vars[vm.group(1).lower()] = vm.group(2).strip().lower()

    px_16_re = re.compile(rf"(?:^|\s){px_16_token}(?:\s|$)")
    has_tile_blur_16 = False

    for selector, body in rules:
        sel_l = selector.lower()
        for var_m in re.finditer(
            r"(--(?:panel|card|tile|widget|glass|surface)[a-z0-9-]*)\s*:\s*([^;]+)", body, re.I
        ):
            vname, vval = var_m.group(1), var_m.group(2).lower()
            is_non_bg_var = vname.lower().endswith(("-shadow", "-border", "-outline"))
            if not is_non_bg_var and dark_hex_re.search(vval):
                test_case.fail(f"CSS variable {vname} uses opaque dark hex '{vval.strip()}' instead of sheer glass")
            if not is_non_bg_var:
                for rm in rgba_re.finditer(vval):
                    r, g, b, a = int(rm.group(1)), int(rm.group(2)), int(rm.group(3)), float(rm.group(4))
                    if max(r, g, b) < 60 and a >= 0.25:
                        test_case.fail(
                            f"CSS variable {vname} uses heavy dark rgba({r},{g},{b},{a}) (alpha >= 0.25) instead of sheer glass"
                        )
            if not is_non_bg_var:
                for rm in rgb_re.finditer(vval):
                    r, g, b = int(rm.group(1)), int(rm.group(2)), int(rm.group(3))
                    if max(r, g, b) < 60:
                        test_case.fail(f"CSS variable {vname} uses opaque dark rgb({r},{g},{b}) instead of sheer glass")

        if tile_sel_re.search(sel_l) and not excluded_sel_re.search(sel_l):
            if blur_literal_16_re.search(body):
                has_tile_blur_16 = True
            else:
                for vm in blur_var_re.finditer(body):
                    var_name = vm.group(1).lower()
                    fallback = (vm.group(2) or "").strip().lower()
                    if var_name in css_vars:
                        if px_16_re.search(css_vars[var_name]):
                            has_tile_blur_16 = True
                            break
                    elif px_16_re.search(fallback):
                        has_tile_blur_16 = True
                        break
            for bg_m in re.finditer(r"background(?:-color)?\s*:\s*([^;]+)", body, re.I):
                bg_val = bg_m.group(1).lower()
                if dark_hex_re.search(bg_val):
                    test_case.fail(
                        f"Glass tile/widget selector '{selector}' uses opaque dark hex background '{bg_val.strip()}'"
                    )
                for rm in rgba_re.finditer(bg_val):
                    r, g, b, a = int(rm.group(1)), int(rm.group(2)), int(rm.group(3)), float(rm.group(4))
                    if max(r, g, b) < 60 and a >= 0.25:
                        test_case.fail(
                            f"Glass tile/widget selector '{selector}' uses heavy dark rgba({r},{g},{b},{a}) "
                            f"(alpha {a} >= 0.25); expected sheer glass"
                        )
                for rm in rgb_re.finditer(bg_val):
                    r, g, b = int(rm.group(1)), int(rm.group(2)), int(rm.group(3))
                    if max(r, g, b) < 60:
                        test_case.fail(
                            f"Glass tile/widget selector '{selector}' uses opaque dark rgb({r},{g},{b})"
                        )

    test_case.assertTrue(
        has_tile_blur_16,
        "WebUI missing pure blurry frosted-glass blur(>=16px) inside tile/glass/panel/card/widget/clock/search/launcher CSS rules",
    )


def assert_sex_ops_frosted_glass_theme(
    test_case: Any,
    html_text: str,
    preset: str,
    *,
    base_url: str | None = None,
) -> None:
    """Opaque-box verification of sex-ops pure blurry glass WebUI, symbolic launcher buttons, and Dreamroot Mayan calendar."""
    html_lower = html_text.lower()
    test_case.assertIn("SexOS Server Workspace", html_text)

    # 1. Pure blurry sheer glass (NOT heavy dark opaque tiles).
    styles = "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", html_lower, re.S))
    css_src = styles if styles.strip() else html_lower
    _assert_sheer_non_dark_glass_css(test_case, css_src)

    # 2. Floating search bar + minimal symbolic vector icon buttons with small labels underneath.
    test_case.assertIn("<input", html_lower, "WebUI missing floating search bar <input>")
    test_case.assertIn("search", html_lower, "WebUI missing floating search bar")
    svg_count = len(re.findall(r"<svg\b", html_lower))
    test_case.assertGreaterEqual(
        svg_count,
        4,
        f"WebUI missing symbolic inline <svg> vector icon glyphs (found {svg_count}, expected >= 4)",
    )
    test_case.assertRegex(
        html_lower,
        re.compile(r"<svg\b[^>]*>.*?(?:<path|<circle|<rect|<line|<polygon|<polyline|<ellipse)\b", re.S),
        "WebUI <svg> vector glyphs missing drawable SVG geometry primitives",
    )
    launcher_tags = [
        m
        for m in re.finditer(r"<(a|button)\b([^>]*)>(.*?)</\1>", html_lower, re.S)
        if re.search(r"(?:launch|app|dock|quick|shortcut)", m.group(2))
    ]
    has_launcher_svg = any(
        re.search(r"(?:<svg|\$\{[^}]*(?:svg|icon|glyph))", m.group(3), re.S)
        for m in launcher_tags
    )
    test_case.assertTrue(
        has_launcher_svg,
        "WebUI app launcher missing symbolic vector icon buttons (<a/<button> with <svg>)",
    )
    has_launcher_label = any(
        re.search(r"(?:<svg|\$\{[^}]*(?:svg|icon|glyph))", m.group(3), re.S)
        and re.search(r"<(?:span|small|label|p)\b", m.group(3), re.S)
        for m in launcher_tags
    )
    test_case.assertTrue(
        has_launcher_label,
        "WebUI app launcher icon buttons missing small label element underneath",
    )

    # 3. Floating clock/calendar widget implementing the SexOS Dreamroot Mayan Calendar.
    test_case.assertIn("clock", html_lower, "WebUI missing floating glassy clock widget")
    test_case.assertRegex(
        html_lower,
        re.compile(r"setinterval|requestanimationframe|tolocaletimestring|gethours"),
        "WebUI clock widget missing live time update logic",
    )
    test_case.assertTrue(
        "dreamroot" in html_lower or "mayan" in html_lower or "maya" in html_lower,
        "WebUI clock widget missing SexOS Dreamroot Mayan Calendar marker",
    )
    test_case.assertRegex(
        html_lower,
        re.compile(r"584_?283|13\.0\.\d+"),
        "WebUI Dreamroot Mayan Calendar missing GMT 584283 correlation or Long Count 13.0.x",
    )
    test_case.assertTrue(
        "long count" in html_lower
        or "longcount" in html_lower
        or "long_count" in html_lower
        or "baktun" in html_lower
        or "b'ak'tun" in html_lower
        or bool(re.search(r"13\.0\.\d+\.\d+\.\d+", html_lower)),
        "WebUI Dreamroot Mayan Calendar missing Long Count representation",
    )
    test_case.assertTrue(
        "tzolk" in html_lower or ("imix" in html_lower and "ajaw" in html_lower),
        "WebUI Dreamroot Mayan Calendar missing Tzolk'in cycle",
    )
    test_case.assertTrue(
        "haab" in html_lower or ("pop" in html_lower and "wayeb" in html_lower),
        "WebUI Dreamroot Mayan Calendar missing Haab' cycle",
    )

    # 4. Neon health rings + toggleable/customizable wallpaper preset.
    for color in ("#00e5ff", "#ff00ff", "#ff9100", "#00ff88"):
        test_case.assertIn(color, html_lower, f"WebUI missing neon health ring color {color}")
    test_case.assertRegex(
        html_lower,
        re.compile(
            r"(?:wallpaper|background).{0,160}(?:toggle|custom|preset|switch|upload|opacity|blur)"
            r"|(?:toggle|custom|preset|switch|upload|opacity|blur).{0,160}(?:wallpaper|background)",
            re.S,
        ),
        "WebUI missing customizable/toggleable background support",
    )
    preset_l = preset.lower()
    test_case.assertIn(preset_l, html_lower, f"WebUI missing active preset '{preset_l}' reference")
    test_case.assertRegex(
        html_lower,
        re.compile(r'''(?:wallpaper|homarr-bg|data:image/webp|/api/v1/wallpaper|/assets/[^\s"']*wallpaper)'''),
        "WebUI missing wallpaper image/endpoint reference",
    )
    if base_url:
        m = re.search(
            r'''(?:src|url)\s*[=:(]\s*['"]?(/[^\s'")]+(?:wallpaper|homarr-bg)[^\s'")]*)''',
            html_lower,
        )
        if m:
            ep = m.group(1)
            st, _, asset_body = http_request("GET", f"{base_url.rstrip('/')}{ep}")
            test_case.assertEqual(st, 200, f"Wallpaper endpoint {ep} returned HTTP {st}")
            test_case.assertGreater(len(asset_body), 20, f"Wallpaper endpoint {ep} returned empty body")


def assert_homarr_scanned(
    test_case: Any,
    raw_json: str,
    inv: dict[str, Any],
    *,
    board_name: str,
    bg_filename: str,
    logo_filename: str = "xaebia-logo.png",
) -> None:
    """Verify sex-migrate scan inspected /opt/homarr/db/db.sqlite and captured theme/media."""
    test_case.assertIn("db.sqlite", raw_json, "scan JSON missing /opt/homarr/db/db.sqlite source reference")
    homarr_keys = [k for k in inv if "homarr" in k.lower() and inv[k]]
    test_case.assertTrue(
        homarr_keys,
        f"scan JSON missing populated Homarr inventory field (keys: {sorted(inv.keys())})",
    )
    test_case.assertIn(board_name, raw_json, f"scan JSON missing Homarr board '{board_name}'")
    test_case.assertIn(bg_filename, raw_json, f"scan JSON missing Homarr wallpaper '{bg_filename}'")
    test_case.assertIn(logo_filename, raw_json, f"scan JSON missing Homarr logo '{logo_filename}'")
    test_case.assertIn("backdrop-filter", raw_json, "scan JSON missing Homarr custom glass CSS")
    test_case.assertIn("blur(18px)", raw_json, "scan JSON missing Homarr blur(18px) CSS")


def assert_homarr_restored(
    test_case: Any,
    restore_root: Path,
    *,
    bg_filename: str,
    logo_filename: str = "xaebia-logo.png",
) -> None:
    """Verify Homarr wallpaper/media + frosted-glass CSS were packed and restored under /system/server/."""
    server_dir = restore_root / "system" / "server"
    test_case.assertTrue(server_dir.is_dir(), f"Restored server dir missing: {server_dir}")
    files = [p for p in server_dir.rglob("*") if p.is_file()]
    rel_names = [str(p.relative_to(server_dir)) for p in files]
    combined = b"\n".join(p.read_bytes() for p in files)

    test_case.assertTrue(
        any(bg_filename in rn for rn in rel_names) or bg_filename.encode("utf-8") in combined,
        f"Restored STROUS01 bundle missing Homarr wallpaper {bg_filename} (files: {rel_names})",
    )
    test_case.assertTrue(
        any(logo_filename in rn for rn in rel_names) or logo_filename.encode("utf-8") in combined,
        f"Restored STROUS01 bundle missing Homarr logo {logo_filename} (files: {rel_names})",
    )
    test_case.assertIn(b"backdrop-filter", combined, "Restored STROUS01 bundle missing Homarr frosted-glass CSS")
    test_case.assertIn(b"blur(18px)", combined, "Restored STROUS01 bundle missing Homarr blur(18px) CSS")

    for p in files:
        if p.suffix.lower() == ".webp":
            WebpValidator.validate(p, min_bytes=20)
        elif p.suffix.lower() == ".png":
            PngValidator.validate(p, min_bytes=200, min_width=16, min_height=16)
