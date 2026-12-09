#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Standalone parity verifier for SexOS Server & Cloud Suite docs, visuals, ports, and CLIs.

Pure Python 3.11+ stdlib (zero external pip dependencies).
Checks all 17 suite, component, crate, and inventory Markdown files:
  1. Existence & minimum byte sizes
  2. Required sections (H1, >=80-char value prop, quickstart, use-cases, mermaid, showcase visual)
  3. Link-graph BFS reachability from README.md & relative link / GFM #anchor resolution
  4. PNG, SVG, WebP asset binary/XML validation (dimensions, zlib IDAT, scanline entropy, primitives)
  5. Stub/placeholder, secret-redaction, and machine-local path hygiene
  6. Port table consistency derived from daemon src/main.rs defaults
  7. CLI flag, subcommand, and SEX_* env var parity against Rust src/main.rs (+ --check-live-cli)
"""

from __future__ import annotations

import argparse
import dataclasses
import html.parser
import json
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path


COMPONENT_READMES: dict[str, str] = {
    "sex-migrate": "tools/sex-migrate/README.md",
    "sex-edge": "servers/sex-edge/README.md",
    "sex-ops": "apps/sex-ops/README.md",
    "sex-vault": "servers/sex-vault/README.md",
    "sex-media-srv": "servers/sex-media-srv/README.md",
    "sex-acquire": "servers/sex-acquire/README.md",
    "sex-comms": "servers/sex-comms/README.md",
    "sex-agent": "servers/sex-agent/README.md",
    "sexinit": "servers/sexinit/README.md",
}

CRATE_READMES: dict[str, str] = {
    "sex-init": "crates/sex-init/README.md",
    "sex-ops-lib": "crates/sex-ops/README.md",
    "sex-edge-lib": "crates/sex-edge/README.md",
    "sex-multipass": "crates/sex-multipass/README.md",
}

TOP_DOCS: dict[str, str] = {
    "root": "README.md",
    "suite": "docs/SERVER_CLOUD_SUITE.md",
    "servers_index": "servers/README.md",
    "inventory": "docs/migration/ZIMA_NARWAL_INVENTORY.md",
}

WEBUI_COMPONENTS = frozenset(
    {"sex-ops", "sex-vault", "sex-media-srv", "sex-acquire", "sex-comms", "sex-agent"}
)

NO_HELP_DAEMONS = frozenset(
    {"sex-vault", "sex-media-srv", "sex-acquire", "sex-comms", "sex-agent", "sexinit"}
)

COMPONENT_SOURCE_DIRS: dict[str, str] = {
    "sex-migrate": "tools/sex-migrate",
    "sex-edge": "servers/sex-edge",
    "sex-ops": "apps/sex-ops",
    "sex-vault": "servers/sex-vault",
    "sex-media-srv": "servers/sex-media-srv",
    "sex-acquire": "servers/sex-acquire",
    "sex-comms": "servers/sex-comms",
    "sex-agent": "servers/sex-agent",
    "sexinit": "servers/sexinit",
}

EXPECTED_SUITE_PORTS: dict[str, tuple[int, ...]] = {
    "sex-ops": (8080,),
    "sex-edge": (8081, 8082, 5353),
    "sex-vault": (8084, 4450),
    "sex-acquire": (8085,),
    "sex-media-srv": (8096,),
    "sex-agent": (8097,),
    "sex-comms": (8008,),
}

BFS_REQUIRED_TARGETS: tuple[str, ...] = (
    "docs/SERVER_CLOUD_SUITE.md",
    "servers/README.md",
    "docs/migration/ZIMA_NARWAL_INVENTORY.md",
    "docs/INIT_RUNIT_ARCHITECTURE.md",
    *COMPONENT_READMES.values(),
    *CRATE_READMES.values(),
)


@dataclasses.dataclass
class PngInfo:
    width: int
    height: int
    bit_depth: int
    color_type: int
    byte_size: int
    sampled_unique_rows: int


def validate_png(
    path: Path,
    *,
    min_bytes: int = 10_000,
    min_width: int = 600,
    min_height: int = 300,
    min_unique_rows: int = 4,
) -> PngInfo:
    if not path.is_file():
        raise ValueError(f"PNG does not exist: {path}")
    data = path.read_bytes()
    if len(data) < min_bytes:
        raise ValueError(f"PNG too small ({len(data)} < {min_bytes} bytes): {path}")
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Invalid PNG magic signature: {path}")

    pos = 8
    ihdr: bytes | None = None
    idat_parts: list[bytes] = []
    seen_iend = False
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {ctype!r} in {path}")
        chunk_data = data[pos : pos + length]
        pos += length + 4
        if ctype == b"IHDR":
            ihdr = chunk_data
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            seen_iend = True
            break

    if ihdr is None or len(ihdr) < 13:
        raise ValueError(f"Missing/invalid IHDR chunk in {path}")
    if not idat_parts or not seen_iend:
        raise ValueError(f"Missing IDAT or IEND chunk in {path}")

    width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(">IIBBBBB", ihdr[:13])
    if width < min_width or height < min_height:
        raise ValueError(f"PNG dimensions {width}x{height} below {min_width}x{min_height}: {path}")

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise ValueError(f"Corrupt PNG IDAT zlib stream in {path}: {exc}") from exc

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 4)
    bpp = max(1, (bit_depth * channels + 7) // 8)
    row_stride = 1 + width * bpp

    if interlace == 0:
        if bit_depth >= 8 and height > 0 and len(raw) < height * row_stride:
            raise ValueError(f"Truncated non-interlaced PNG IDAT payload in {path}")
        if len(raw) >= height * row_stride and height > 0:
            step = max(1, height // 16)
            unique_rows = len({raw[r * row_stride : (r + 1) * row_stride] for r in range(0, height, step)})
        else:
            step = max(1, len(raw) // 16)
            unique_rows = len({raw[i : i + min(64, step)] for i in range(0, len(raw), step)})
    else:
        step = max(1, len(raw) // 16)
        unique_rows = len({raw[i : i + min(64, step)] for i in range(0, len(raw), step)})

    if unique_rows < min_unique_rows:
        raise ValueError(f"PNG appears blank/solid ({unique_rows} < {min_unique_rows} rows): {path}")

    return PngInfo(width, height, bit_depth, color_type, len(data), unique_rows)


def validate_webp(path: Path, *, min_bytes: int = 10_000) -> int:
    if not path.is_file():
        raise ValueError(f"WebP does not exist: {path}")
    data = path.read_bytes()
    if len(data) < min_bytes:
        raise ValueError(f"WebP too small ({len(data)} < {min_bytes} bytes): {path}")
    if len(data) < 20 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError(f"Invalid WebP RIFF/WEBP header: {path}")
    riff_size = struct.unpack("<I", data[4:8])[0]
    if riff_size < 12 or 8 + riff_size > len(data):
        raise ValueError(f"Corrupt WebP RIFF length in {path}")
    pos = 12
    end = 8 + riff_size
    chunks: list[bytes] = []
    while pos + 8 <= end:
        tag = data[pos : pos + 4]
        clen = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        pos += 8
        if pos + clen > end:
            raise ValueError(f"Truncated WebP chunk {tag!r} in {path}")
        chunks.append(tag)
        pos += min(clen + (clen & 1), end - pos)
    if not any(t in (b"VP8 ", b"VP8L", b"VP8X") for t in chunks):
        raise ValueError(f"Missing VP8/VP8L/VP8X chunk in {path}")
    return len(data)


def validate_svg(path: Path, *, min_bytes: int = 512, min_primitives: int = 3) -> int:
    DRAWABLE = frozenset({"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text", "tspan"})
    if not path.is_file():
        raise ValueError(f"SVG does not exist: {path}")
    raw = path.read_text(encoding="utf-8")
    if len(raw.encode("utf-8")) < min_bytes:
        raise ValueError(f"SVG too small ({len(raw)} < {min_bytes} bytes): {path}")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed SVG XML in {path}: {exc}") from exc
    if root.tag.split("}", 1)[-1].lower() != "svg":
        raise ValueError(f"SVG root is not <svg>: {path}")
    if not (("viewBox" in root.attrib or "viewbox" in root.attrib) or ("width" in root.attrib and "height" in root.attrib)):
        raise ValueError(f"SVG missing viewBox or width/height: {path}")
    primitives = sum(1 for el in root.iter() if el.tag.split("}", 1)[-1].lower() in DRAWABLE)
    if primitives < min_primitives:
        raise ValueError(f"SVG has too few drawable primitives ({primitives} < {min_primitives}): {path}")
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


class MdParser:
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
        "sex-comms-guest-pass-secret-rotate-me",
        "local-key",
        "mp_live_demo_token",
        "mp_live_tok",
        "example-multipass-token",
        "changeme",
        "example",
        "<REDACTED_IN_MULTIPASS>",
        "<REDACTED>",
        "[REDACTED]",
    )

    DEV_SAFE_DEFAULTS_LOWER = frozenset(s.lower() for s in DEV_SAFE_DEFAULTS)

    _NEG_SECRET = r"(?!<REDACTED>|\[REDACTED\]|\*{3,}|<[^>]+>|\$\{?[A-Za-z0-9_]+\}?|\$\(|\{[A-Za-z0-9_]+\})"
    _QUOTED_OR_TOKEN = (
        r'(?:"""'
        + _NEG_SECRET
        + r'[\s\S]{6,}?"""'
        + r"|'''"
        + _NEG_SECRET
        + r"[\s\S]{6,}?'''"
        + r'|\\?"'
        + _NEG_SECRET
        + r'[^\"\r\n]{6,}?\\?"'
        + r"|\\?'"
        + _NEG_SECRET
        + r"[^'\r\n]{6,}?\\?'"
        + r"|[|>][+-]?[ \t]*\r?\n[ \t]+"
        + _NEG_SECRET
        + r"[^\r\n]{6,}"
        + r"|"
        + _NEG_SECRET
        + r"[A-Za-z0-9+/=._!@#$%^&*-]{6,})"
    )
    _QUOTED_OR_BACKTICK_OR_TOKEN = (
        r'(?:"""'
        + _NEG_SECRET
        + r'[\s\S]{6,}?"""'
        + r"|'''"
        + _NEG_SECRET
        + r"[\s\S]{6,}?'''"
        + r'|\\?"'
        + _NEG_SECRET
        + r'[^\"\r\n]{6,}?\\?"'
        + r"|\\?'"
        + _NEG_SECRET
        + r"[^'\r\n]{6,}?\\?'"
        + r"|`"
        + _NEG_SECRET
        + r"[^`\r\n]{6,}?`"
        + r"|[|>][+-]?[ \t]*\r?\n[ \t]+"
        + _NEG_SECRET
        + r"[^\r\n]{6,}"
        + r"|"
        + _NEG_SECRET
        + r"[A-Za-z0-9+/=._!@#$%^&*-]{6,})"
    )
    _MULTILINE_QUOTED = (
        r'(?:"""'
        + _NEG_SECRET
        + r'[\s\S]{6,}?"""'
        + r"|'''"
        + _NEG_SECRET
        + r"[\s\S]{6,}?'''"
        + r'|\\?"'
        + _NEG_SECRET
        + r'[^\"\r\n]{6,}?\\?"'
        + r"|\\?'"
        + _NEG_SECRET
        + r"[^'\r\n]{6,}?\\?')"
    )
    _CREDENTIAL_KEYS = r"(?:OPENVPN_PASSWORD|PG_PASSWORD|DB_PASSWORD|SECRET_ENCRYPTION_KEY|TURN_SECRET|API_KEY)"
    _SECRET_KEY_CORE = r"(?:api[-_]?key|secret(?:_?key)?|password|passwd|passphrase|token|private_?key|preshared_?key|auth_?key|session_?secret|preauth_?key|noise_?key|jwt_?secret|signing_?key|client_?secret|access_?token|refresh_?token|id_?token)"

    SECRET_PATTERNS = [
        ("PEM private key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
        (
            "WireGuard PrivateKey",
            re.compile(
                r"(?i)(?:([\"'])(?:PrivateKey|private_key|PresharedKey|preshared_key)\1|(?:PrivateKey|private_key|PresharedKey|preshared_key))[ \t]*[:=][ \t]*[\"']?"
                + _NEG_SECRET
                + r"[A-Za-z0-9+/]{40,}=*[\"']?"
            ),
        ),
        (
            "Bearer JWT",
            re.compile(r"Bearer[ \t]+eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        ),
        (
            "Bearer token",
            re.compile(
                r"\bBearer[ \t]+(?!<REDACTED>|\[REDACTED\]|\*{3,}|<[^>]+>|\$\{?[A-Za-z0-9_]+\}?|\{[A-Za-z0-9_]+\}|(?:[Tt]oken|authentication|authorization|credentials|header|scheme)\b)[A-Za-z0-9._~+/=-]{12,}"
            ),
        ),
        (
            "Raw JWT",
            re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        ),
        (
            "URL / DSN credentials",
            re.compile(
                r"(?:https?|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|ftp|ftps|s3|smtp|imap|ldap|ldaps)://"
                + _NEG_SECRET
                + r"[^:@/\s\"'`<>\\]+:"
                + _NEG_SECRET
                + r"[^@/\s\"'`<>\\]{4,}@[^/\s\"'`<>\\]+"
            ),
        ),
        (
            "Credential literal",
            re.compile(
                r"(?:(\\?[\"'])" + _CREDENTIAL_KEYS + r"\1|" + _CREDENTIAL_KEYS + r")[ \t]*[:=](?:[ \t]*"
                + _QUOTED_OR_TOKEN
                + r"|[ \t]*\r?\n[ \t]*"
                + _MULTILINE_QUOTED
                + r")"
            ),
        ),
        (
            "Secret assignment",
            re.compile(
                r"(?i)(?:(\\?[\"'])\b[A-Za-z0-9_]*" + _SECRET_KEY_CORE + r"\1|\b[A-Za-z0-9_]*" + _SECRET_KEY_CORE + r")[ \t]*[:=](?:[ \t]*"
                + _QUOTED_OR_TOKEN
                + r"|[ \t]*\r?\n[ \t]*"
                + _MULTILINE_QUOTED
                + r")"
            ),
        ),
        (
            "Backtick secret assignment",
            re.compile(
                r"(?i)(?:(\\?[\"'])\b[A-Za-z0-9_]*" + _SECRET_KEY_CORE + r"\1|\b[A-Za-z0-9_]*" + _SECRET_KEY_CORE + r")[ \t]*[:=][ \t]*`"
                + _NEG_SECRET
                + r"[^`\r\n]{6,}?`"
            ),
        ),
        (
            "Unquoted passphrase",
            re.compile(
                r"(?i)(?:([\"'])passphrase\1|passphrase)[ \t]*=[ \t]*"
                + _NEG_SECRET
                + r"[A-Za-z0-9+/=._!@#$%^&*-]+(?:[ \t]+[A-Za-z0-9+/=._!@#$%^&*-]+)+"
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

    _RUST_PY_CODE_RHS_RE = re.compile(
        r"^(?:0x[0-9a-fA-F]+|&.*|\*.*|!.*|String|Option|Secret|SecretMaterial|Scalar|Zeroizing|Vec|InstanceToken|"
        r"[A-Z][A-Za-z0-9_]*Token|None|True|False|true|false|null|undefined|self|cls|mut|pub|const|static|default|empty|missing|unknown|invalid|unused|"
        r"self\.[A-Za-z0-9_.]+|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)$"
    )
    _CODE_IDENT_VAR_SUFFIX_RE = re.compile(
        r"^(?:[a-z][a-z_]*_(?:token|secret|key|password|passwd|passphrase|refresh|field|str)|secret|token|password|passwd|passphrase|key|everything|preserve|generate|property)$"
    )

    # Narrow exact synthetic test-fixture allowlist (path -> exact matched secret literals).
    # Matched strictly against each regex match (never skips full lines or whole files/dirs).
    SYNTHETIC_TEST_SECRET_ALLOWLIST: dict[str, tuple[str, ...]] = {
        "tools/sex-migrate/src/lib.rs": (
            "API_KEY=" "cronEnvKey_9911",
            "cookie_secret: " "hp-secret",
            "secret=" "turnSecret_9911",
            "Bearer " "cronBearer_9911",
            "password=" "collabAdminPw_9911",
            "password=" "cronQuotedJavaPw_9911",
            "password=" "cronUnquotedJavaPw_9911",
            "pre_authkey: " '\\"rawPreAuthNoHskey_9911\\"',
        ),
        "tools/sex-migrate/src/scanner.rs": (
            "ND_LISTENBRAINZ_TOKEN=" "lb-secret-tok",
        ),
        "tools/sex-migrate/tests/integration.rs": (
            "-----BEGIN " "OPENSSH PRIVATE KEY-----",
            "OPENVPN_PASSWORD=" "pia-secret-pw",
            "OPENVPN_PASSWORD=" "pia-narwal-pw",
            "API_KEY=" "cronEnvKey_9911",
            '"secret_key":' '"SECRETZIMAS3"',
            '"password":' '"dav-secret-pw"',
            "RAD_PASSPHRASE=" "rad-pass-secret",
            "apikey: " "bazarr-secret-key",
            '"apiKey":' '"seerr-secret-key"',
            '"APIKey":' '"jackett-secret"',
            "cookie_secret: " "hp-secret",
            "api_key: " "hskey-deadbeef1234",
            "Bearer " "cronBearer_9911",
            "postgres://dograh:" "dbsecret@postgres:5432",
            "https://iptvuser:" "iptvpass@tvpass.org",
            "PrivateKey = " "CH_ZURICH_PRIV_KEY",
            "PrivateKey = " "NL_AMS_PRIV_KEY",
            "PrivateKey = " "NARWAL_CH_KEY",
            "PrivateKey = " "NARWAL_NL_KEY",
            "ND_LISTENBRAINZ_TOKEN=" "nd_tok_secret",
            '"token":' '"pf-tok"',
            "sessionSecret = " '\\"qui-secret\\"',
            "secret=" "turnsecretpw",
            "token=" "iptvtoksecret",
            "password=" "collaborasecret",
            "password=" "collabAdminPw_9911",
            "password=" "cronQuotedJavaPw_9911",
            "password=" "cronUnquotedJavaPw_9911",
            "PrivateKey = " "WG_PRIV_1",
            "access_token=" "CRON_AT_7&client_secret" "=CRON_CS_8",
            "password=" "FSTAB_PW_10",
            "password = " "SMB_PW_11",
            "UNIT_SECRET=" "unit_secret_val",
            "pre_authkey: " '\\"rawPreAuthNoHskey_9911\\"',
            "PresharedKey = " "WG_PSK_2",
        ),
        "crates/sex-multipass/tests/link_fixtures.rs": (
            '"client_secret":' '"csecret"',
            '"access_token":' '"SECRET-MASTODON-TOKEN"',
            '"access_token":' '"MXTOKEN"',
            '"access_token":' '"BSKYTOKEN"',
            "Bearer " "SECRET-MASTODON-TOKEN",
        ),
        "crates/sex-multipass/src/net.rs": (
            "https://name:" "secret@public.example",
        ),
        "crates/sex-multipass/src/server_trousseau.rs": (
            "PrivateKey=" "secret_ch",
            "PrivateKey=" "secret_nl",
            '\\"api_key\\":' '\\"arr-999\\"',
        ),
        "crates/sex-comms/tests/comms_integration.rs": (
            '"password": ' '"correct-horse-battery-staple"',
        ),
        "crates/tailor-core/src/provider.rs": (
            '"access_token":' '"sk-ant-oat01-flat"',
            '"refresh_token":' '"sk-ant-ort01-ref"',
            '"access_token":' '"eyJ-flat"',
            '"refresh_token":' '"rt-flat"',
            '"access_token":' '"eyJ-nested"',
            '"refresh_token":' '"rt-nested"',
            '"access_token":' '"ya29.abc"',
            '"refresh_token":' '"1//ref+1"',
            "refresh_token=" "1%2F%2Fref%2B1",
            "client_secret=" "csec%2F2",
            "Bearer " "sk-ant-oat01-example-token",
            "Bearer " "proxy-secret",
            '"accessToken":' '"sk-ant-oat01-nested"',
            '"refreshToken":' '"sk-ant-ort01-nref"',
            '\\"refresh_token\\":' '\\"sk-ant-ort01-test\\"',
            '\\"refresh_token\\":' '\\"rt-openai-test\\"',
            "api-key: " "sk-ant-api03-example-key",
            "api-key: " "proxy-secret",
            "api-key: " "sk-ant-api03-existing",
        ),
        "crates/sex-ssh/src/keys.rs": (
            "-----BEGIN " "OPENSSH PRIVATE KEY-----",
        ),
        "crates/loom-remote/tests/sigv4.rs": (
            "password: " '"hunter2"',
            "AKIA" "IOSFODNN7EXAMPLE",
        ),
        "crates/loom-remote/tests/webdav.rs": (
            "password: " '"s3cret pass"',
        ),
        "crates/leeloo-keychain/src/tests.rs": (
            "apikey: " "KEY123",
        ),
        "crates/sex-web/tests/property_origin_isolation.rs": (
            "password: " '"S3cur3!ProofPassword"',
        ),
        "crates/sex-web/src/oauth_auth_flow.rs": (
            "password: " '"s3cr3t-password"',
            "password: " '"alpha-secret-password"',
            "password: " '"UltraSecretPassword!99"',
        ),
        "crates/leeloo-accounts/src/totp.rs": (
            "secret=" "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=SexOS&algorithm=SHA1&digits=6&period=30",
        ),
        "crates/sex-vault/src/s3.rs": (
            "AKIA" "IOSFODNN7EXAMPLE",
        ),
        "crates/sex-torrent/src/torznab.rs": (
            "apikey=" "k3y&q=Show%20%26%20Name&season=1&ep=2&imdbid=0944947&tvdbid=121361&cat=5000%2C5040&limit=50&offset=100&extended=1",
        ),
        "crates/sex-http/tests/wpt_http_security.rs": (
            "Bearer " "top-secret-token",
        ),
        "crates/sex-ops/src/lib.rs": (
            "Bearer " "mp_secret_123",
        ),
        "crates/sex-web/src/devtools_profiler.rs": (
            "Bearer " "super-secret-jwt-token",
        ),
        "crates/sex-web/src/downloads.rs": (
            "token=" "secret#frag",
        ),
        "crates/sex-web/src/oopif_isolation.rs": (
            "oauth_token=" "secret123",
        ),
        "crates/moan-gen/tests/muse.rs": (
            "Bearer " "shibari_vault_token_never_serialized_to_disk",
            "token = " '"shibari_vault_token_never_serialized_to_disk"',
        ),
        "crates/sex-mail/tests/send_then_receive.rs": (
            "password: " '"alice-app-password"',
            "token: " '"bob-oauth-token"',
        ),
        "crates/sex-media-srv/tests/protocol_tests.rs": (
            "Token=" '"tok-xyz"',
        ),
        "crates/sex-edge/src/tests.rs": (
            "Bearer " "top-secret-bearer",
            "token: " '"TOKEN_ABC_123"',
        ),
        "docs/handoff_html/legacymd/LINEN_OBJECT_CREATE_TAG_SEARCH_V1.md": (
            "token=" '"zzznope"',
        ),
        "servers/linen/src/main.rs": (
            "token=" "zzznope",
        ),
        "crates/chastity-core/src/totp.rs": (
            "secret=" "GEZD&counter=1",
            "secret=" "GEZDGNBV&algorithm=MD5",
        ),
        "crates/chastity-core/src/vault.rs": (
            "secret=" "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ",
        ),
        "crates/cabaret-proto/tests/proto_tests.rs": (
            "password = " '"supersecretpassword"',
        ),
        "crates/sex-vcard/tests/vcard.rs": (
            "sync_token: " '"http://x/s/3"',
        ),
        "tests/e2e_server_suite/test_tier1_features.py": (
            '"password": ' '"pw-alice-e2e"',
        ),
        "tests/e2e_server_suite/test_tier2_boundaries.py": (
            "-----BEGIN " "RSA PRIVATE KEY-----",
            "PrivateKey = " "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            "OPENVPN_PASSWORD=" "SuperSecretPassword99!",
            "TURN_SECRET=" "another_long_turn_secret_value",
            '"password": ' '"pw-host-e2e"',
            "<ApiKey>" "0123456789abcdef0123456789abcdef</ApiKey>",
            "ghp_" "1234567890abcdefghij1234567890",
        ),
        "tests/e2e_server_suite/test_tier3_combinations.py": (
            '"password": ' '"pw-carol-e2e"',
        ),
        "tests/e2e_server_suite/test_tier4_scenarios.py": (
            '"password": ' '"pw-ops-e2e"',
        ),
        "apps/kaleidoscope/src/browser_session.rs": (
            "password: " '"super-secret-password"',
        ),
        "apps/settings/src/os_migrator.rs": (
            "-----BEGIN " "OPENSSH PRIVATE KEY-----",
        ),
        "apps/pdf/src/vellum_forms_ui.rs": (
            "confirmation_token: " '"FORGED-TOKEN"',
            "confirmation_token: " '"WRONG-TOKEN"',
        ),
        "scripts/aftercare_gate.py": (
            "PASSWORD=" "'correct horse 7'",
        ),
        "scripts/chastity_autofill_gate.py": (
            "SECRET=" "'autofilltestsecret'",
        ),
        "scripts/dav_fixture.py": (
            "password=" "'wonderland'",
        ),
        "scripts/files_home_gate.py": (
            "PASSWORD=" "'correct horse 42'",
        ),
        "scripts/program_crush_carddav_gate.py": (
            "password=" "wonderland",
        ),
        "scripts/program_date_caldav_gate.py": (
            "password=" "wonderland",
        ),
        "scripts/program_voice_gate.py": (
            "TOKEN = " "'gate0voice0token'",
        ),
        "scripts/tests/test_http_reader_pixels.py": (
            "token=" "'[browser.reader.position]'",
        ),
        "scripts/tests/test_https_asset_gate.py": (
            "traffic_secret=" "forbidden",
        ),
        "sexos_contract.toml": (
            'fault_token = ' '"nonzero-global-monotonic-u64-never-wraps-binds-exact-task-target-pager-page-error-and-saved-frame"',
        ),
        "servers/sex-comms/src/main.rs": (
            "Bearer " "comms-admin-tok",
        ),
        "servers/sex-acquire/src/main.rs": (
            "Bearer " "acq-secret-123",
        ),
        "servers/sex-edge/src/main.rs": (
            "Bearer " "edge-admin-secret",
        ),
    }

    LOCAL_ABS_PATH_RE = re.compile(
        r"(?:file://(?:/(?:Users|home)/[A-Za-z0-9_.-]+)?|"
        r"(?:(?<=^)|(?<=[\s\"'`(=,;\[<:]))(?:"
        r"/home/(?![0-9]+(?:[\s\"'`),;\]]|$))[A-Za-z0-9_.-]+|"
        r"/Users/(?![0-9]+(?:/|[\s\"'`),;\]]|$))(?![A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*(?:[\s\"'`),;\]]|$))[A-Za-z0-9_.-]+"
        r")|"
        r"[A-Za-z]:[\\/]Users[\\/])"
    )

    @staticmethod
    def strip_code(text: str, *, preserve_link_labels: bool = False) -> str:
        out: list[str] = []
        in_fence = False
        marker = ""
        for line in text.splitlines():
            s = line.lstrip()
            if not in_fence:
                if s.startswith("```") or s.startswith("~~~"):
                    in_fence = True
                    marker = s[:3]
                    out.append("")
                elif preserve_link_labels:
                    out.append(
                        re.sub(
                            r"`[^`\n]+`|(!?\[[^\]\n]+\]\([^)\n]+\))",
                            lambda m: re.sub(r"`([^`\n]+)`", r"\1", m.group(1)) if m.group(1) else "",
                            line,
                        )
                    )
                else:
                    out.append(re.sub(r"`[^`]+`", "", line))
            else:
                if s.startswith(marker):
                    in_fence = False
                    marker = ""
                out.append("")
        return "\n".join(out)

    @staticmethod
    def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
        blocks: list[tuple[str, str]] = []
        in_fence = False
        marker = ""
        lang = ""
        buf: list[str] = []
        for line in text.splitlines():
            s = line.lstrip()
            if not in_fence:
                if s.startswith("```") or s.startswith("~~~"):
                    in_fence = True
                    marker = s[:3]
                    lang = s[3:].strip().lower()
                    buf = []
            else:
                if s.startswith(marker):
                    blocks.append((lang, "\n".join(buf)))
                    in_fence = False
                    marker = ""
                    lang = ""
                    buf = []
                else:
                    buf.append(line)
        return blocks

    @staticmethod
    def slugify_gfm(heading: str) -> str:
        t = re.sub(r"<[^>]+>", "", heading)
        t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
        t = t.strip().lower()
        chars = [ch for ch in t if ch.isalnum() or ch in (" ", "-", "_")]
        return "".join(chars).strip().replace(" ", "-")

    @classmethod
    def extract_headings(cls, text: str) -> list[tuple[int, str, str, int]]:
        headings: list[tuple[int, str, str, int]] = []
        in_fence = False
        marker = ""
        for idx, line in enumerate(text.splitlines()):
            s = line.lstrip()
            if not in_fence:
                if s.startswith("```") or s.startswith("~~~"):
                    in_fence = True
                    marker = s[:3]
                    continue
                m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
                if m:
                    title = m.group(2).strip()
                    headings.append((len(m.group(1)), title, cls.slugify_gfm(title), idx))
            else:
                if s.startswith(marker):
                    in_fence = False
                    marker = ""
        return headings

    @classmethod
    def extract_links_and_images(cls, text: str) -> tuple[list[str], list[str]]:
        plain = cls.strip_code(text, preserve_link_labels=True)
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
        issues = [f"stub marker '{m.group(0)}'" for pat in cls.STUB_PATTERNS if (m := pat.search(plain))]
        lines = text.splitlines()
        headings = cls.extract_headings(text)
        for i, (lvl, title, _slug, line_idx) in enumerate(headings):
            next_idx = headings[i + 1][3] if i + 1 < len(headings) else len(lines)
            body = "\n".join(lines[line_idx + 1 : next_idx]).strip()
            non_ws = re.sub(r"\s+", "", body)
            if len(non_ws) < 20 and i + 1 < len(headings):
                if headings[i + 1][0] <= lvl:
                    issues.append(f"empty heading section '{title}'")
            elif len(non_ws) < 20 and i + 1 == len(headings):
                issues.append(f"empty trailing heading section '{title}'")
        return issues

    @classmethod
    def scan_secrets(
        cls,
        text: str,
        *,
        include_local_paths: bool = True,
        is_code: bool = False,
        rel_path: str | None = None,
    ) -> list[str]:
        allowed_fragments = cls.SYNTHETIC_TEST_SECRET_ALLOWLIST.get(rel_path, ()) if rel_path else ()
        hits: list[str] = []
        for label, pat in cls.SECRET_PATTERNS:
            if label == "Backtick secret assignment" and not is_code:
                continue
            for m in pat.finditer(text):
                matched = m.group(0)
                if label == "Bearer token":
                    tok_part = matched.split(None, 1)[1].strip() if " " in matched or "\t" in matched else ""
                    if tok_part.lower() in cls.DEV_SAFE_DEFAULTS_LOWER:
                        continue
                if label == "URL / DSN credentials":
                    if "://user:pass@" in matched.lower():
                        continue
                if label in ("WireGuard PrivateKey", "Secret assignment", "Backtick secret assignment", "Credential literal", "Unquoted passphrase"):
                    ls = text.rfind("\n", 0, m.start()) + 1
                    pos = m.start()
                    if (
                        pos > ls
                        and pos < m.end()
                        and text[pos - 1] == "\\"
                        and (pos - 2 < ls or text[pos - 2] != "\\")
                        and text[pos] in ("n", "t", "r")
                    ):
                        pos += 1
                    if label in ("Secret assignment", "Backtick secret assignment", "Unquoted passphrase"):
                        while pos > ls and (text[pos - 1].isalnum() or text[pos - 1] == "_"):
                            if (
                                text[pos - 1] in ("n", "t", "r")
                                and pos - 2 >= ls
                                and text[pos - 2] == "\\"
                            ):
                                break
                            pos -= 1
                    matched = text[pos : m.end()]
                    sep_candidates = [idx for idx in (matched.find("="), matched.find(":")) if idx >= 0]
                    sep_idx = min(sep_candidates) if sep_candidates else -1
                    key_part = matched[:sep_idx].strip() if sep_idx >= 0 else ""
                    val = matched[sep_idx + 1 :].strip() if sep_idx >= 0 else ""
                    val_stripped = val
                    if val_stripped.startswith(('"""', "'''")) and val_stripped.endswith(('"""', "'''")) and len(val_stripped) >= 6:
                        val_stripped = val_stripped[3:-3].strip()
                    elif val_stripped.startswith(('\\"', "\\'")) and val_stripped.endswith(('\\"', "\\'")) and len(val_stripped) >= 4:
                        val_stripped = val_stripped[2:-2]
                    elif len(val_stripped) >= 2 and val_stripped[0] == val_stripped[-1] and val_stripped[0] in ('"', "'", "`"):
                        val_stripped = val_stripped[1:-1]
                    if val_stripped.lower() in cls.DEV_SAFE_DEFAULTS_LOWER:
                        continue
                    if label != "WireGuard PrivateKey":
                        # Skip UI prompt strings / JS concat closing quote after ':' or '=' inside a literal.
                        if (
                            is_code
                            and val.startswith(('"', "'"))
                            and not matched.startswith(('"', "'"))
                            and sep_idx >= 0
                        ):
                            qch = val[0]
                            prefix_before_sep = text[ls : pos + sep_idx]
                            if re.match(rf'^{re.escape(qch)}[ \t]*\+', val):
                                unescaped_q = len(re.findall(rf'(?<!\\){re.escape(qch)}', prefix_before_sep))
                                if unescaped_q % 2 == 1:
                                    continue
                            if (
                                sep_idx + 1 < len(matched)
                                and matched[sep_idx + 1] == qch
                                and not re.search(r'\br#*"', prefix_before_sep)
                            ):
                                unescaped_q = len(re.findall(rf'(?<!\\){re.escape(qch)}', prefix_before_sep))
                                if unescaped_q % 2 == 1 and re.match(rf'^{re.escape(qch)}(?:[ \t]*[,);\]}}+]|$)', matched[sep_idx + 1 :]):
                                    continue
                        if not (val.startswith(('"', "'", "`", '\\"', "\\'", "|", ">"))):
                            if val.startswith("0x") and re.fullmatch(r"0x[0-9a-fA-F]+", val):
                                continue
                            if is_code and re.search(r'[A-Za-z0-9_]\+[A-Za-z0-9_-]', val):
                                continue
                            if not is_code and re.fullmatch(r'\d+=[A-Za-z0-9_]+', val):
                                continue
                            if "=" in val and sep_idx >= 0 and matched[sep_idx] == "=" and not matched[sep_idx + 1].isspace():
                                pass
                            elif "=" in val and sep_idx >= 0 and matched[sep_idx] == "=":
                                # empty key= followed by space and next KV
                                continue
                            after = text[m.end() : m.end() + 2]
                            is_shell = bool(rel_path and rel_path.endswith(".sh"))
                            if is_code and not is_shell and (
                                after.startswith(("(", "::", "<", "["))
                                or cls._RUST_PY_CODE_RHS_RE.fullmatch(val)
                                or (
                                    not key_part.isupper()
                                    and (
                                        cls._CODE_IDENT_VAR_SUFFIX_RE.fullmatch(val)
                                        or val == key_part.strip('"\'')
                                    )
                                )
                                or re.match(r"^[ \t]*let\b", text[ls:pos])
                            ):
                                continue
                if allowed_fragments and matched in allowed_fragments:
                    continue
                hits.append(f"{label}: {matched[:48]}")
        if include_local_paths:
            for m in cls.LOCAL_ABS_PATH_RE.finditer(text):
                hits.append(f"machine-local path: {m.group(0)}")
        return hits

    @classmethod
    def resolve_links(cls, md_path: Path, repo_root: Path) -> list[str]:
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
                if not img.startswith("https://img.shields.io/"):
                    errors.append(f"external non-badge image URL: {img}")
                continue
            target = (md_path.parent / img.split("#", 1)[0]).resolve()
            if not target.is_relative_to(root_resolved):
                errors.append(f"image escapes repo root: {img}")
            elif not target.is_file():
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
            target = (md_path.parent / file_part).resolve()
            if not target.is_relative_to(root_resolved):
                errors.append(f"link escapes repo root: {link}")
                continue
            if not (target.is_file() or target.is_dir()):
                errors.append(f"broken relative link: {link}")
                continue
            if frag and target.is_file() and target.suffix.lower() == ".md":
                if frag not in anchors_for(target):
                    errors.append(f"missing anchor #{frag} in {file_part}")
        return errors

    REQUIRED_SUBCOMMANDS: dict[str, frozenset[str]] = {
        "sex-edge": frozenset({"serve", "help", "--help", "-h"}),
        "sex-ops": frozenset({"serve", "tui", "sv", "check", "help", "--help", "-h"}),
        "sex-migrate": frozenset({"scan", "pack", "restore", "report", "help", "--help", "-h"}),
    }

    @classmethod
    def extract_cli_invocations_for_binary(cls, text: str, binary_name: str) -> list[tuple[str, set[str]]]:
        invocations: list[tuple[str, set[str]]] = []
        b_esc = re.escape(binary_name)
        direct_bin_pat = re.compile(rf"^(?:/?(?:[^\s/`'\"]+/)*)({b_esc})(?=$|\s)")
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
            joined = re.sub(r"\\\s*\n", " ", body)
            raw_candidates.extend(joined.splitlines())

        non_fenced: list[str] = []
        in_fence = False
        marker = ""
        for line in text.splitlines():
            s = line.lstrip()
            if not in_fence:
                if s.startswith("```") or s.startswith("~~~"):
                    in_fence = True
                    marker = s[:3]
                else:
                    non_fenced.append(line)
            else:
                if s.startswith(marker):
                    in_fence = False
                    marker = ""
        for m in re.finditer(r"(?<!`)`([^`\n]+)`(?!`)", "\n".join(non_fenced)):
            raw_candidates.append(m.group(1))

        for raw in raw_candidates:
            for seg in re.split(r"(?:\s&&\s|\s\|\|\s|;\s|\s\|\s)", raw):
                cmd = re.sub(r"^(?:\$|#)\s+", "", seg.strip())
                if not cmd:
                    continue
                while True:
                    prev = cmd
                    cmd = env_assign_re.sub("", cmd, count=1)
                    cmd = wrapper_env_re.sub("", cmd, count=1)
                    cmd = wrapper_sudo_re.sub("", cmd, count=1)
                    cmd = wrapper_timeout_re.sub("", cmd, count=1)
                    if cmd == prev:
                        break
                mc = cargo_cmd_pat.match(cmd)
                if mc:
                    if mc.group(1) != "run":
                        continue
                    parts = re.split(r"\s--\s+", cmd, maxsplit=1)
                    if len(parts) != 2:
                        continue
                    before_dd, tail = parts
                    if cargo_any_bin_pat.search(before_dd):
                        if not cargo_bin_flag_pat.search(before_dd):
                            continue
                    elif not cargo_pkg_pat.search(before_dd):
                        continue
                else:
                    mb = direct_bin_pat.search(cmd)
                    if not mb:
                        continue
                    tail = cmd[mb.end(1) :]
                tail = re.split(r"\s>\s", tail, maxsplit=1)[0]
                tail_stripped = re.sub(r"(?:\s+&\s*$|&$)", "", tail).strip()
                first_tok = tail_stripped.split()[0] if tail_stripped else ""
                cmd_flags = set(re.findall(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]*", tail))
                invocations.append((first_tok, cmd_flags))
        return invocations

    @classmethod
    def extract_cli_flags_for_binary(cls, text: str, binary_name: str) -> set[str]:
        flags: set[str] = set()
        for _first_tok, cmd_flags in cls.extract_cli_invocations_for_binary(text, binary_name):
            flags.update(cmd_flags)
        return flags


def parse_rust_source_surface(comp_dir: Path) -> tuple[set[str], set[str], set[int]]:
    """Extract CLI --flags, SEX_* env vars, and default bind ports from component Rust sources."""
    flags: set[str] = set()
    envs: set[str] = set()
    ports: set[int] = set()

    main_rs = comp_dir / "src" / "main.rs"
    if main_rs.is_file():
        txt = main_rs.read_text(encoding="utf-8", errors="replace")
        flags.update(re.findall(r'"(--[a-z][a-z0-9-]*)"', txt))
        envs.update(re.findall(r'"(SEX_[A-Z0-9_]+)"', txt))
        ports.update(int(p) for p in re.findall(r'(?:127\.0\.0\.1|0\.0\.0\.0):(\d{4,5})', txt))

    build_rs = comp_dir / "build.rs"
    if build_rs.is_file():
        envs.update(re.findall(r'"(SEX_[A-Z0-9_]+)"', build_rs.read_text(encoding="utf-8", errors="replace")))

    return flags, envs, ports


def validate_port_table(txt: str, expected_ports: dict[str, tuple[int, ...]]) -> list[str]:
    """Parse Markdown component port tables and validate per-row accuracy and zero conflicts."""
    issues: list[str] = []
    lines = txt.splitlines()
    in_fence = False
    fence_marker = ""
    i = 0
    matched_tables = 0
    found_services: set[str] = set()
    port_owners: dict[int, list[str]] = {}

    def split_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in re.split(r"(?<!\\)\|", s)]

    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            i += 1
            continue
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines):
            hdr_cells = split_row(stripped)
            sep_stripped = lines[i + 1].lstrip()
            sep_cells = split_row(sep_stripped) if sep_stripped.startswith("|") else []
            is_sep = bool(sep_cells) and all(re.match(r"^:?-{2,}:?$", c) for c in sep_cells if c)
            port_cols = [idx for idx, c in enumerate(hdr_cells) if re.search(r"\bport\b", c, re.I)]
            comp_col = 0 if hdr_cells and re.search(r"\bcomponent\b", hdr_cells[0], re.I) else -1
            if is_sep and comp_col == 0 and port_cols:
                port_col = port_cols[0]
                matched_tables += 1
                i += 2
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    row_cells = split_row(lines[i])
                    if len(row_cells) > max(comp_col, port_col):
                        svc = re.sub(r"[`*]", "", row_cells[comp_col]).strip()
                        if svc in expected_ports:
                            if svc in found_services:
                                issues.append(f"duplicate row for {svc}")
                            found_services.add(svc)
                            port_cell = row_cells[port_col]
                            found_ports = sorted(
                                {
                                    int(m.group(1))
                                    for m in re.finditer(r"(?<![0-9A-Za-z_])(\d{4,5})(?![0-9A-Za-z_])", port_cell)
                                }
                            )
                            exp_set = set(expected_ports[svc])
                            missing = [pt for pt in expected_ports[svc] if pt not in found_ports]
                            unexpected = [pt for pt in found_ports if pt not in exp_set]
                            if missing:
                                issues.append(f"{svc} missing port(s) {missing} in table row")
                            if unexpected:
                                issues.append(f"{svc} unexpected/wrong port(s) {unexpected} in table row")
                            for pt in found_ports:
                                port_owners.setdefault(pt, []).append(svc)
                    i += 1
                continue
        i += 1

    if matched_tables == 0:
        issues.append("no component port table found")
        return issues

    missing_svcs = [svc for svc in expected_ports if svc not in found_services]
    if missing_svcs:
        issues.append(f"missing table row(s) for {missing_svcs}")
    for pt, owners in sorted(port_owners.items()):
        if len(owners) > 1:
            issues.append(f"port conflict {pt} claimed by {owners}")
    return issues


def resolve_binary(root: Path, target_dir: Path, name: str) -> Path | None:
    for profile in ("debug", "release"):
        cand = target_dir / profile / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def verify_all(
    root: Path,
    target_dir: Path,
    check_live_cli: bool,
) -> tuple[dict[str, object], int]:
    checks: list[dict[str, object]] = []
    errors: list[str] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            errors.append(f"{name}: {detail}")

    all_docs: dict[str, Path] = {
        **{k: root / v for k, v in TOP_DOCS.items()},
        **{k: root / v for k, v in COMPONENT_READMES.items()},
        **{k: root / v for k, v in CRATE_READMES.items()},
    }
    doc_readmes: dict[str, Path] = {
        "suite": root / TOP_DOCS["suite"],
        "servers_index": root / TOP_DOCS["servers_index"],
        **{k: root / v for k, v in COMPONENT_READMES.items()},
        **{k: root / v for k, v in CRATE_READMES.items()},
    }

    # 1. Existence & sizes
    for key, p in all_docs.items():
        if not p.is_file():
            record(f"exists:{key}", False, f"Missing {p.relative_to(root)}")
            continue
        min_sz = 1000 if key == "inventory" else 400
        sz = p.stat().st_size
        record(f"exists:{key}", sz > min_sz, f"{p.relative_to(root)} ({sz} B)")

    # 2. Required sections, diagrams, and showcase visuals (15 suite/component/crate READMEs)
    qs_re = re.compile(r"(download|install|quick[\s-]*start|getting[\s-]*started|build|run)", re.I)
    uc_re = re.compile(r"(use[\s-]*case|example|workflow|scenario|walkthrough|recipe)", re.I)
    checked_assets: set[Path] = set()

    for key, p in doc_readmes.items():
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        headings = MdParser.extract_headings(txt)
        has_h1 = any(lvl == 1 for lvl, _, _, _ in headings)
        record(f"h1:{key}", has_h1, "" if has_h1 else f"Missing H1 in {p.relative_to(root)}")
        if headings:
            end_ln = headings[1][3] if len(headings) >= 2 else len(txt.splitlines())
            intro = re.sub(r"\s+", "", "\n".join(txt.splitlines()[headings[0][3] + 1 : end_ln]))
            record(
                f"intro:{key}",
                len(intro) >= 80,
                f"{len(intro)} non-ws chars (min 80)" if len(intro) < 80 else f"{len(intro)} chars",
            )
        has_qs = any(qs_re.search(t) for _, t, _, _ in headings)
        has_uc = any(uc_re.search(t) for _, t, _, _ in headings)
        record(f"sections:{key}", has_qs and has_uc, f"quickstart={has_qs}, use_case={has_uc}")

        mermaids = [b for lang, b in MdParser.extract_fenced_blocks(txt) if lang == "mermaid"]
        mermaid_ok = False
        if mermaids:
            first_ln = next((ln.strip() for ln in mermaids[0].splitlines() if ln.strip()), "")
            mermaid_ok = bool(
                re.match(
                    r"^(flowchart|graph|sequenceDiagram|stateDiagram|stateDiagram-v2|erDiagram|architecture|block-beta)\b",
                    first_ln,
                )
            )
        record(f"mermaid:{key}", mermaid_ok, "" if mermaid_ok else "Missing or invalid ```mermaid block")

        _, imgs = MdParser.extract_links_and_images(txt)
        local_visuals = [
            im
            for im in imgs
            if not im.startswith("https://img.shields.io/")
            and "sexos-lips.svg" not in im
            and "sexos-wallpaper.svg" not in im
        ]
        record(f"visuals:{key}", len(local_visuals) >= 1, f"{len(local_visuals)} local visual(s)")

        if key in WEBUI_COMPONENTS:
            pngs = [im for im in local_visuals if im.lower().endswith(".png")]
            record(f"webui_png:{key}", len(pngs) >= 1, f"{len(pngs)} PNG(s)")

    # Special checks for sexinit / sex-init & SERVER_CLOUD_SUITE.md
    for k in ("sexinit", "sex-init"):
        p = doc_readmes[k]
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            missing = [tok for tok in ("/system/sv.cfg", "/system/server.toml", "status", "enable", "disable", "boot-plan", "doctor", "fix") if tok not in txt]
            record(f"init_distinction:{k}", not missing, f"missing={missing}" if missing else "ok")

    suite_p = doc_readmes["suite"]
    if suite_p.is_file():
        stxt = suite_p.read_text(encoding="utf-8")
        record("compose_edition_mention", "compose_edition.py" in stxt, "compose_edition.py present" if "compose_edition.py" in stxt else "missing compose_edition.py")

    # 3. Link resolution, root link, suite cross-links & BFS reachability
    root_p = all_docs["root"]
    if root_p.is_file():
        rtxt = root_p.read_text(encoding="utf-8")
        has_suite_link = "docs/SERVER_CLOUD_SUITE.md" in rtxt or "servers/README.md" in rtxt
        record("root_suite_link", has_suite_link, "ok" if has_suite_link else "missing suite link in README.md")

    for idx_key in ("suite", "servers_index"):
        p = doc_readmes[idx_key]
        if p.is_file():
            links, _ = MdParser.extract_links_and_images(p.read_text(encoding="utf-8"))
            resolved = {(p.parent / lk.split("#", 1)[0]).resolve() for lk in links if not lk.startswith(("http", "#"))}
            req = [*COMPONENT_READMES.values(), TOP_DOCS["inventory"]]
            missing = [r for r in req if (root / r).resolve() not in resolved]
            record(f"index_links:{idx_key}", not missing, f"missing={missing}" if missing else f"all {len(req)} linked")

    for key, p in all_docs.items():
        if not p.is_file():
            continue
        link_errs = MdParser.resolve_links(p, root)
        record(f"links:{key}", not link_errs, "; ".join(link_errs) if link_errs else "all links & anchors resolved")

    # BFS from README.md
    if root_p.is_file():
        visited: set[Path] = set()
        queue = [root_p.resolve()]
        root_res = root.resolve()
        while queue:
            cur = queue.pop(0)
            if cur in visited or not cur.is_file() or cur.suffix.lower() != ".md":
                continue
            visited.add(cur)
            links, _ = MdParser.extract_links_and_images(cur.read_text(encoding="utf-8", errors="replace"))
            for lk in links:
                if lk.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                tgt = (cur.parent / lk.split("#", 1)[0]).resolve()
                if tgt.is_relative_to(root_res) and tgt.is_file() and tgt.suffix.lower() == ".md" and tgt not in visited:
                    queue.append(tgt)
        unreach = [t for t in BFS_REQUIRED_TARGETS if (root / t).resolve() not in visited]
        record("bfs_reachability", not unreach, f"unreachable={unreach}" if unreach else f"all {len(BFS_REQUIRED_TARGETS)} targets reachable")

    # 4. Visual Asset Validation (referenced images + wallpapers)
    for key, p in all_docs.items():
        if not p.is_file():
            continue
        _, imgs = MdParser.extract_links_and_images(p.read_text(encoding="utf-8"))
        for im in imgs:
            if im.startswith(("http://", "https://")) or "sexos-lips.svg" in im or "sexos-wallpaper.svg" in im:
                continue
            checked_assets.add((p.parent / im.split("#", 1)[0]).resolve())

    wp_dir = root / "assets" / "server-wallpapers"
    if wp_dir.is_dir():
        for wp in wp_dir.iterdir():
            if wp.is_file() and wp.suffix.lower() in (".png", ".webp", ".svg"):
                checked_assets.add(wp.resolve())

    for asset in sorted(checked_assets):
        rel = str(asset.relative_to(root)) if asset.is_relative_to(root.resolve()) else str(asset)
        try:
            suf = asset.suffix.lower()
            if suf == ".png":
                is_logo = asset.name == "xaebia-logo.png"
                info = validate_png(
                    asset,
                    min_bytes=10_000,
                    min_width=64 if is_logo else 600,
                    min_height=64 if is_logo else 300,
                )
                record(f"asset:{rel}", True, f"PNG {info.width}x{info.height}, {info.byte_size} B, rows={info.sampled_unique_rows}")
            elif suf == ".svg":
                prims = validate_svg(asset, min_bytes=512, min_primitives=3)
                record(f"asset:{rel}", True, f"SVG {prims} primitives")
            elif suf == ".webp":
                sz = validate_webp(asset, min_bytes=10_000)
                record(f"asset:{rel}", True, f"WebP {sz} B")
            else:
                ok = asset.is_file() and asset.stat().st_size > 1000
                record(f"asset:{rel}", ok, f"{asset.stat().st_size if asset.is_file() else 0} B")
        except ValueError as exc:
            record(f"asset:{rel}", False, str(exc))

    # 5. Stub, Secret & Local-Path Hygiene across all 17 docs, SVGs, and repo artifacts
    for key, p in all_docs.items():
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        stubs = MdParser.find_stubs(txt)
        record(f"stubs:{key}", not stubs, "; ".join(stubs) if stubs else "clean")
        secrets = MdParser.scan_secrets(txt)
        record(f"secrets:{key}", not secrets, "; ".join(secrets) if secrets else "clean")

    svg_root = root / "docs" / "assets" / "server"
    if svg_root.is_dir():
        for svg_p in sorted(svg_root.rglob("*.svg")):
            rel_svg = str(svg_p.relative_to(root))
            svg_txt = svg_p.read_text(encoding="utf-8", errors="replace")
            svg_secrets = MdParser.scan_secrets(svg_txt)
            record(f"secrets_svg:{rel_svg}", not svg_secrets, "; ".join(svg_secrets) if svg_secrets else "clean")

    artifact_hits: list[str] = []
    text_secret_hits: list[str] = []
    forbidden_suffixes = (".trousseau", ".sqlite", ".sqlite3", ".db")
    skip_dirs = {"target", ".git", "__pycache__"}
    code_suffixes = {".rs", ".py", ".sh", ".js", ".ts"}
    assets_text_suffixes = {".json", ".svg", ".css", ".txt", ".yaml", ".yml", ".toml", ".env", ".md", ".xml", ".js"}
    for scan_rel in (
        "docs",
        "servers",
        "tools",
        "crates",
        "apps",
        "tests",
        "scripts",
        "assets",
    ):
        base_dir = root / scan_rel
        if not base_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base_dir):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                rel_fp = str(fp.relative_to(root))
                if rel_fp.startswith("tests/fixtures/"):
                    continue
                if rel_fp.startswith("crates/sex-l10n/catalogs/") and fp.suffix.lower() == ".ftl":
                    continue
                if fp.suffix.lower() in forbidden_suffixes:
                    artifact_hits.append(f"forbidden artifact extension: {rel_fp}")
                    continue
                try:
                    with fp.open("rb") as fh:
                        head = fh.read(16)
                    if head.startswith(b"STROUS01") or head.startswith(b"SQLite format 3\x00"):
                        artifact_hits.append(f"forbidden binary magic ({head[:8]!r}): {rel_fp}")
                        continue
                except OSError:
                    continue
                if scan_rel == "assets" and fp.suffix.lower() not in assets_text_suffixes:
                    continue
                try:
                    raw_bytes = fp.read_bytes()
                    if b"\x00" in raw_bytes[:4096]:
                        continue
                    text_body = raw_bytes.decode("utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                file_hits = MdParser.scan_secrets(
                    text_body,
                    include_local_paths=False,
                    is_code=(fp.suffix.lower() in code_suffixes),
                    rel_path=rel_fp,
                )
                for h in file_hits:
                    text_secret_hits.append(f"{rel_fp}: {h}")
    # Also scan repo-root .env* and config/script files (and forbidden artifacts at root)
    root_config_suffixes = {".env", ".toml", ".yaml", ".yml", ".json", ".sh", ".conf", ".ini", ".pem", ".key"}
    for fp in sorted(root.iterdir()):
        if not fp.is_file():
            continue
        fn = fp.name
        if fp.suffix.lower() in forbidden_suffixes:
            artifact_hits.append(f"forbidden artifact extension: {fn}")
            continue
        if not (fn.startswith(".env") or fp.suffix.lower() in root_config_suffixes):
            continue
        try:
            raw_bytes = fp.read_bytes()
            if b"\x00" in raw_bytes[:4096]:
                continue
            text_body = raw_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        file_hits = MdParser.scan_secrets(
            text_body,
            include_local_paths=False,
            is_code=(fp.suffix.lower() in code_suffixes),
            rel_path=fn,
        )
        for h in file_hits:
            text_secret_hits.append(f"{fn}: {h}")
    record("artifact_hygiene:docs_servers_migrate", not artifact_hits, "; ".join(artifact_hits) if artifact_hits else "clean")
    record("text_secrets:repo_tree", not text_secret_hits, "; ".join(text_secret_hits[:10]) if text_secret_hits else "clean")

    inv_p = all_docs["inventory"]
    if inv_p.is_file():
        has_redacted = "<REDACTED>" in inv_p.read_text(encoding="utf-8")
        record("inventory_redacted", has_redacted, "contains <REDACTED>" if has_redacted else "missing <REDACTED>")

    # 6. Port table consistency (source-verified + suite/servers/daemon READMEs)
    src_surfaces: dict[str, tuple[set[str], set[str], set[int]]] = {
        comp: parse_rust_source_surface(root / rel) for comp, rel in COMPONENT_SOURCE_DIRS.items()
    }
    for svc, ports in EXPECTED_SUITE_PORTS.items():
        src_ports = src_surfaces[svc][2]
        # Note: sex-ops listens on 8080, sex-edge on 8081/8082/5353, etc.
        missing_src = [pt for pt in ports if pt not in src_ports]
        if svc == "sex-ops" and 8080 in missing_src:
            # apps/sex-ops default bind may live in crates/sex-ops or main.rs; check both
            ops_main = root / "apps/sex-ops/src/main.rs"
            alt = (
                re.findall(r'(?:127\.0\.0\.1|0\.0\.0\.0):(\d{4,5})', ops_main.read_text())
                if ops_main.is_file()
                else []
            )
            if "8080" in alt:
                missing_src = []
        record(f"src_ports:{svc}", not missing_src, f"ports={ports}" if not missing_src else f"missing in src: {missing_src}")

    for idx_key in ("suite", "servers_index"):
        p = doc_readmes[idx_key]
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            port_issues = validate_port_table(txt, EXPECTED_SUITE_PORTS)
            record(f"port_table:{idx_key}", not port_issues, "; ".join(port_issues) if port_issues else "all 10 suite ports matched with zero conflicts")

    for svc, ports in EXPECTED_SUITE_PORTS.items():
        p = doc_readmes[svc]
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            missing = [pt for pt in ports if not re.search(rf"\b{pt}\b", txt)]
            record(f"daemon_port:{svc}", not missing, f"missing={missing}" if missing else f"ports {ports} documented")

    # 7. CLI Flag, Required Subcommand & SEX_* Env Parity against Rust source (+ optional --check-live-cli)
    global_allowed_envs: set[str] = {
        "SEX_LAYOUT_SEED",
        "SEX_OPS_BACKEND",
        "SEXOS_E2E_WORKTREE",
        "SEXOS_TRACE_ACTIVE",
        "SEXOS_ENTRYPOINT_ACTIVE",
    }
    for _comp, (_fl, envs, _pts) in src_surfaces.items():
        global_allowed_envs.update(envs)

    def check_subcommands(txt: str, bin_name: str) -> list[str]:
        allowed_subs = MdParser.REQUIRED_SUBCOMMANDS.get(bin_name)
        if not allowed_subs:
            return []
        bad_subs: list[str] = []
        for first_tok, _flags in MdParser.extract_cli_invocations_for_binary(txt, bin_name):
            if first_tok and first_tok not in allowed_subs:
                bad_subs.append(first_tok)
        return sorted(set(bad_subs))

    for comp, rel in COMPONENT_READMES.items():
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        src_flags, src_envs, _ = src_surfaces[comp]

        doc_flags = MdParser.extract_cli_flags_for_binary(txt, comp)
        unknown_flags = sorted(doc_flags - src_flags)
        record(f"cli_flags:{comp}", not unknown_flags, f"unknown={unknown_flags}" if unknown_flags else f"verified {len(doc_flags)} flag(s) against {COMPONENT_SOURCE_DIRS[comp]}/src/main.rs")

        if comp in MdParser.REQUIRED_SUBCOMMANDS:
            bad_subs = check_subcommands(txt, comp)
            record(f"cli_subcommands:{comp}", not bad_subs, f"invalid_subcommands={bad_subs}" if bad_subs else "clean")

        if comp in NO_HELP_DAEMONS:
            claims_help = bool(re.search(rf"\b{re.escape(comp)}\s+--help\b", txt))
            record(f"no_false_help:{comp}", not claims_help, "claims --help on no-help daemon" if claims_help else "clean")

        doc_envs = set(re.findall(r"\bSEX_[A-Z0-9_]+\b", txt))
        allowed_comp_envs = set(src_envs) | {"SEX_LAYOUT_SEED"}
        if comp == "sex-ops":
            allowed_comp_envs.add("SEX_OPS_BACKEND")
        unknown_envs = sorted(doc_envs - allowed_comp_envs)
        record(f"env_vars:{comp}", not unknown_envs, f"unknown={unknown_envs}" if unknown_envs else f"verified {len(doc_envs)} env(s)")

    for key in ("suite", "servers_index"):
        p = doc_readmes[key]
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        bad_flag_details: list[str] = []
        bad_sub_details: list[str] = []
        false_help_bins: list[str] = []
        total_flags = 0
        for comp in COMPONENT_SOURCE_DIRS:
            src_flags, _src_envs, _ = src_surfaces[comp]
            doc_flags = MdParser.extract_cli_flags_for_binary(txt, comp)
            total_flags += len(doc_flags)
            unknown_flags = sorted(doc_flags - src_flags)
            if unknown_flags:
                bad_flag_details.append(f"{comp}:{unknown_flags}")
            bad_subs = check_subcommands(txt, comp)
            if bad_subs:
                bad_sub_details.append(f"{comp}:{bad_subs}")
            if comp in NO_HELP_DAEMONS and re.search(rf"\b{re.escape(comp)}\s+--help\b", txt):
                false_help_bins.append(comp)
        record(f"cli_flags:{key}", not bad_flag_details, "; ".join(bad_flag_details) if bad_flag_details else f"verified {total_flags} flag(s) across suite binaries")
        record(f"cli_subcommands:{key}", not bad_sub_details, "; ".join(bad_sub_details) if bad_sub_details else "clean")
        record(f"no_false_help:{key}", not false_help_bins, f"claims --help on {false_help_bins}" if false_help_bins else "clean")

    for key in ("suite", "servers_index", *CRATE_READMES.keys()):
        p = doc_readmes[key]
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        doc_envs = set(re.findall(r"\bSEX_[A-Z0-9_]+\b", txt))
        unknown_envs = sorted(doc_envs - global_allowed_envs)
        record(f"env_vars:{key}", not unknown_envs, f"unknown={unknown_envs}" if unknown_envs else f"verified {len(doc_envs)} env(s)")

    # 8. Optional Live CLI Execution (--check-live-cli)
    if check_live_cli:
        needed_bins = ("sex-migrate", "sex-edge", "sex-ops")
        resolved_bins: dict[str, Path] = {}
        for b in needed_bins:
            bp = resolve_binary(root, target_dir, b)
            if bp is None:
                return {"root": str(root), "error": f"Missing compiled binary '{b}' under {target_dir}/{{debug,release}}"}, 2
            resolved_bins[b] = bp

        live_cases: list[tuple[str, list[str], tuple[str, ...]]] = [
            ("live:sex-migrate --help", [str(resolved_bins["sex-migrate"]), "--help"], ("scan", "pack", "restore", "report")),
            ("live:sex-migrate report zima", [str(resolved_bins["sex-migrate"]), "report", "--host", "zima"], ("Saved 5791 MiB",)),
            ("live:sex-edge --help", [str(resolved_bins["sex-edge"]), "--help"], ("serve", "--http", "--dns", "--admin")),
            ("live:sex-ops --help", [str(resolved_bins["sex-ops"]), "--help"], ("serve", "tui", "sv", "check")),
            ("live:sex-ops sv help", [str(resolved_bins["sex-ops"]), "sv", "help", "--no-color"], ("status", "boot-plan", "doctor")),
            ("live:compose_edition --help", ["python3", str(root / "scripts/compose_edition.py"), "--help"], ("--out", "--root", "--report", "--boot-img", "--iso")),
        ]
        for label, cmd, tokens in live_cases:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=15)
            missing_toks = [t for t in tokens if t not in proc.stdout]
            ok = proc.returncode == 0 and not missing_toks
            detail = f"rc={proc.returncode}" + (f", missing={missing_toks}" if missing_toks else ", ok")
            record(label, ok, detail)

    report = {
        "root": str(root),
        "total_checks": len(checks),
        "passed": sum(1 for c in checks if c["ok"]),
        "failed": len(errors),
        "errors": errors,
        "checks": checks,
    }
    return report, (0 if not errors else 1)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify SexOS Server & Cloud Suite documentation, visuals, links, ports, and CLI parity."
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repo/worktree root directory",
    )
    ap.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Cargo target directory (default: CARGO_TARGET_DIR or <root>/target)",
    )
    ap.add_argument(
        "--check-live-cli",
        action="store_true",
        help="Execute compiled binaries (--help, report, compose_edition.py) and verify live output",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-check results")
    args = ap.parse_args()

    root = args.root.resolve()
    if not (root / "Cargo.toml").is_file() or not (root / "spec" / "editions.toml").is_file():
        print(f"error: invalid --root '{root}' (expected Cargo.toml and spec/editions.toml)", file=sys.stderr)
        return 2

    env_td = os.environ.get("CARGO_TARGET_DIR")
    target_dir = (args.target_dir or (Path(env_td) if env_td else root / "target")).resolve()

    report, rc = verify_all(root, target_dir, args.check_live_cli)
    if rc == 2:
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"error: {report.get('error')}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if args.verbose:
            for c in report["checks"]:
                status = "PASS" if c["ok"] else "FAIL"
                detail = f" ({c['detail']})" if c["detail"] else ""
                print(f"[{status}] {c['check']}{detail}")
        print(
            f"Summary: total={report['total_checks']} passed={report['passed']} failed={report['failed']}"
        )
        if report["errors"]:
            print("Failures:", file=sys.stderr)
            for err in report["errors"]:
                print(f"  - {err}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
