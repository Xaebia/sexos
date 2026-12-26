# SPDX-License-Identifier: GPL-3.0-only
"""Shared pure-stdlib helpers for SexOS serial log parsing and gate checks.

Eliminates recurring flake classes documented in docs/ci/FLAKES.md:
- Partial/truncated trailing serial lines (``parse_tagged_lines`` ignores any
  line not terminated by ``\\n``).
- Wrapped Spindle scrollback lines from ``apps/spindle/src/hw_command.rs``
  (``WRAP = 100`` continuation lines indented by two spaces).
- Fixed-sleep PS/2 input drops (``wait_for_input_ack`` polls for an actual
  acknowledgement before retrying).
- Cross-boot false positives in crash detection (``scan_no_crash`` separates
  ``earlier start`` / ``earlier=1`` history from ``this start`` faults).
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Mapping, Sequence, TypeVar

_T = TypeVar("_T")

# CSI, OSC, and 2-byte ESC sequences.
_ANSI_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
)

_KV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_HEX_RE = re.compile(r"^[+-]?0[xX][0-9a-fA-F]+$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_SCI_INT_RE = re.compile(r"^[+-]?[0-9]+[eE][+-]?[0-9]+$")

# Current-boot crash signatures (never use re.DOTALL).
# Anchored to real kernel/Spindle messages in apps/spindle/src/main.rs and
# scripts/x17/checks/train.toml.
_CRASH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bKERNEL PANIC\b"),
    re.compile(r"\bKERNEL PAGE FAULT\b"),
    re.compile(r"\bdouble fault\b", re.IGNORECASE),
    re.compile(r"\bGP FAULT\b"),
    re.compile(r"\bgeneral[_ ]protection\b", re.IGNORECASE),
    re.compile(r"\bpanicked at\b"),
    re.compile(r"\bpanic:", re.IGNORECASE),
    re.compile(r"\[store\.fatal\]"),
    re.compile(r"\[gate\.unwind\]"),
    re.compile(r"\bIN_GATE\b"),
    re.compile(r"\bthis start,\s*\d+\s*s in\b"),
    re.compile(r"\[spindle\.crashes\.row\][^\n]*\bearlier=0\b"),
)

_EARLIER_START_RE = re.compile(
    r"^\s*earlier start,\s*\d+\s*s in:|\[spindle\.crashes\.row\][^\n]*\bearlier=1\b"
)
_EARLIER_CRASH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*earlier start,\s*\d+\s*s in:"),
    re.compile(r"\[spindle\.crashes\.row\][^\n]*\bearlier=1\b"),
)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences and normalize CR/CRLF line endings."""
    cleaned = _ANSI_RE.sub("", text)
    return cleaned.replace("\r\n", "\n").replace("\r", " ")


def unwrap_wrapped_lines(
    text: str,
    wrap_indent: str = "  ",
    *,
    wrap_width: int | None = 100,
) -> str:
    """Join continuation lines produced by ``hw_command.rs`` (``WRAP = 100``).

    A line is treated as a continuation only when:
    - the previous line is non-empty,
    - it begins with the exact ``wrap_indent`` followed by a non-whitespace
      character (so deeper nested indents are preserved), and
    - when ``wrap_width`` is set, the first word of the continuation would not
      have fit on the previous physical line within ``wrap_width`` columns.

    Splits strictly on ``\\n`` (after normalizing ``\\r\\n`` -> ``\\n`` and
    standalone ``\\r`` -> ``" "``) and preserves whether ``text`` ends with a
    trailing newline so downstream parsers still reject truncated final lines.
    """
    if not text:
        return ""
    if not wrap_indent:
        raise ValueError("wrap_indent must be non-empty")
    if wrap_width is not None and wrap_width <= len(wrap_indent):
        raise ValueError(
            f"wrap_width ({wrap_width}) must exceed len(wrap_indent) ({len(wrap_indent)})"
        )

    normalized = text.replace("\r\n", "\n").replace("\r", " ")
    ends_with_newline = normalized.endswith("\n")
    raw_lines = (
        normalized[:-1].split("\n") if ends_with_newline else normalized.split("\n")
    )
    out: list[str] = []
    prev_physical_len = 0
    indent_len = len(wrap_indent)

    for line in raw_lines:
        is_cont = False
        if out and out[-1] != "" and line.startswith(wrap_indent):
            tail = line[indent_len:]
            if tail and not tail[0].isspace():
                if wrap_width is None:
                    is_cont = True
                else:
                    first_word_end = 0
                    while first_word_end < len(tail) and not tail[first_word_end].isspace():
                        first_word_end += 1
                    if prev_physical_len + 1 + first_word_end > wrap_width:
                        is_cont = True
        if is_cont:
            tail = line[indent_len:]
            out[-1] = out[-1].rstrip() + " " + tail
            prev_physical_len = len(line)
        else:
            out.append(line)
            prev_physical_len = len(line)

    joined = "\n".join(out)
    return joined + "\n" if ends_with_newline else joined


def _scan_kv_pairs(rest: str) -> dict[str, str]:
    """Parse whitespace-separated ``key=value`` tokens from a single line tail."""
    record: dict[str, str] = {}
    i = 0
    n = len(rest)

    while i < n:
        while i < n and rest[i].isspace():
            i += 1
        if i >= n:
            break

        token_start = i
        m = _KV_KEY_RE.match(rest, i)
        if not m or m.end() >= n or rest[m.end()] != "=":
            # Skip non-kv token; only treat quotes at token start as quoted.
            if rest[token_start] in ('"', "'"):
                quote = rest[token_start]
                j = token_start + 1
                closed = False
                while j < n:
                    if rest[j] == "\\" and quote == '"' and j + 1 < n:
                        j += 2
                        continue
                    if rest[j] == quote:
                        closed = True
                        j += 1
                        break
                    j += 1
                if closed:
                    i = j
                    while i < n and not rest[i].isspace():
                        i += 1
                else:
                    i = token_start + 1
                    while i < n and not rest[i].isspace():
                        i += 1
            else:
                while i < n and not rest[i].isspace():
                    i += 1
            continue

        key = m.group(0)
        i = m.end() + 1

        if i < n and rest[i] in ('"', "'"):
            quote = rest[i]
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                ch = rest[i]
                if ch == "\\" and quote == '"' and i + 1 < n:
                    nxt = rest[i + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r"}.get(nxt, nxt))
                    i += 2
                    continue
                if ch == quote:
                    closed = True
                    i += 1
                    break
                buf.append(ch)
                i += 1
            if not closed:
                # Ignore malformed unclosed quote on this line rather than
                # silently inventing a truncated value.
                break
            if i < n and not rest[i].isspace():
                # Trailing junk glued onto a closing quote (e.g. a="x"b=2):
                # skip the whole malformed token without recording key or tail.
                while i < n and not rest[i].isspace():
                    i += 1
                continue
            value = "".join(buf)
        else:
            start = i
            while i < n and not rest[i].isspace():
                i += 1
            value = rest[start:i]

        record[key] = value

    return record


def parse_tagged_lines(
    text: str,
    tag: str,
    *,
    strip_ansi_codes: bool = True,
    unwrap: bool = False,
    wrap_indent: str = "  ",
    wrap_width: int | None = 100,
) -> list[dict[str, str]]:
    """Parse newline-terminated ``[tag] k=v ...`` lines into dicts.

    Any trailing partial line without a terminating ``\\n`` is ignored so a
    serial log snapshot caught mid-write (e.g. ``y=1`` of ``y=192``) can never
    produce a bogus match.
    """
    if not tag or any(ch in tag for ch in "[]\r\n"):
        raise ValueError(f"invalid tag: {tag!r}")

    data = (
        strip_ansi(text)
        if strip_ansi_codes
        else text.replace("\r\n", "\n").replace("\r", " ")
    )
    if unwrap:
        data = unwrap_wrapped_lines(
            data, wrap_indent=wrap_indent, wrap_width=wrap_width
        )

    # Strictly keep only newline-terminated lines.
    last_nl = data.rfind("\n")
    if last_nl == -1:
        return []
    framed = data[:last_nl]

    tag_re = re.compile(rf"(?:^|(?<=\s))\[{re.escape(tag)}\](?=\s|$)")
    records: list[dict[str, str]] = []
    for line in framed.split("\n"):
        m = tag_re.search(line)
        if not m:
            continue
        records.append(_scan_kv_pairs(line[m.end() :]))
    return records


def _parse_number(raw: str) -> int | float:
    s = raw.strip()
    if _HEX_RE.match(s):
        return int(s, 16)
    if _INT_RE.match(s):
        return int(s, 10)
    if _FLOAT_RE.match(s) or _SCI_INT_RE.match(s):
        return float(s)
    raise ValueError(f"not a number: {raw!r}")


def require_kv(
    records: Sequence[Mapping[str, str]] | Mapping[str, str],
    key: str,
    *,
    equals: Any = None,
    min_val: int | float | None = None,
    max_val: int | float | None = None,
    regex: str | re.Pattern[str] | None = None,
    index: int = -1,
    label: str | None = None,
) -> str:
    """Assert constraints on ``key`` in a record or sequence of records.

    Raises ``AssertionError`` with a diagnostic message naming the label, key,
    actual value, constraint, and full offending record. Returns the raw string
    value when all checks pass.
    """
    prefix = f"[{label}] " if label else ""

    if isinstance(records, Mapping):
        rec = records
    else:
        if not records:
            raise AssertionError(
                f"{prefix}no matching records when requiring key={key!r}"
            )
        try:
            rec = records[index]
        except IndexError as exc:
            raise AssertionError(
                f"{prefix}record index {index} out of range for {len(records)} "
                f"record(s) when requiring key={key!r}"
            ) from exc

    if key not in rec:
        raise AssertionError(
            f"{prefix}missing key={key!r} in record={dict(rec)!r}"
        )

    raw = rec[key]

    if equals is not None:
        if isinstance(equals, (int, float)) and not isinstance(equals, bool):
            try:
                num = _parse_number(raw)
            except ValueError as exc:
                raise AssertionError(
                    f"{prefix}key={key!r} value={raw!r} is not numeric "
                    f"(expected {equals!r}) in record={dict(rec)!r}"
                ) from exc
            if num != equals:
                raise AssertionError(
                    f"{prefix}key={key!r} expected {equals!r} got {num!r} "
                    f"(raw={raw!r}) in record={dict(rec)!r}"
                )
        else:
            expected_str = str(equals)
            if raw != expected_str:
                raise AssertionError(
                    f"{prefix}key={key!r} expected {expected_str!r} got {raw!r} "
                    f"in record={dict(rec)!r}"
                )

    if min_val is not None or max_val is not None:
        try:
            num = _parse_number(raw)
        except ValueError as exc:
            raise AssertionError(
                f"{prefix}key={key!r} value={raw!r} is not numeric for range "
                f"[{min_val!r}, {max_val!r}] in record={dict(rec)!r}"
            ) from exc
        if min_val is not None and num < min_val:
            raise AssertionError(
                f"{prefix}key={key!r} value={num!r} < min_val={min_val!r} "
                f"(raw={raw!r}) in record={dict(rec)!r}"
            )
        if max_val is not None and num > max_val:
            raise AssertionError(
                f"{prefix}key={key!r} value={num!r} > max_val={max_val!r} "
                f"(raw={raw!r}) in record={dict(rec)!r}"
            )

    if regex is not None:
        compiled = re.compile(regex) if isinstance(regex, str) else regex
        if not compiled.search(raw):
            raise AssertionError(
                f"{prefix}key={key!r} value={raw!r} did not match "
                f"/{compiled.pattern}/ in record={dict(rec)!r}"
            )

    return raw


def wait_for_input_ack(
    send_fn: Callable[[], Any],
    check_fn: Callable[[], _T],
    *,
    retries: int = 2,
    ack_timeout: float = 5.0,
    poll_interval: float = 0.05,
    sleep_fn: Callable[[float], Any] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    on_retry: Callable[[int], Any] | None = None,
) -> _T:
    """Send input and poll for an actual acknowledgement, retrying on drop.

    Executes up to ``1 + retries`` total attempts. Each retry invokes
    ``on_retry(attempt)`` (1-indexed) so gates can log ``[gate.<name>.retype]``
    per ``docs/ci/FLAKES.md``. All timing hooks are injectable for hermetic
    testing.
    """
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if ack_timeout < 0:
        raise ValueError(f"ack_timeout must be >= 0, got {ack_timeout}")
    if poll_interval <= 0:
        raise ValueError(f"poll_interval must be > 0, got {poll_interval}")

    attempts = 1 + retries
    start = clock_fn()

    for attempt in range(attempts):
        if attempt > 0 and on_retry is not None:
            on_retry(attempt)
        send_fn()
        deadline = clock_fn() + ack_timeout
        while True:
            ack = check_fn()
            if ack:
                return ack
            remaining = deadline - clock_fn()
            if remaining <= 0:
                break
            sleep_fn(min(poll_interval, remaining))

    elapsed = clock_fn() - start
    raise TimeoutError(
        f"input acknowledgement not observed after {attempts} attempt(s) "
        f"({elapsed:.3f}s elapsed)"
    )


def scan_no_crash(text: str, *, include_earlier: bool = False) -> list[str]:
    """Return offending crash/panic/fault lines for the current boot only.

    Lines belonging to historical crash records from previous boots
    (``earlier start`` or ``[spindle.crashes.row] ... earlier=1``) are ignored
    unless ``include_earlier=True``. Unlike ``parse_tagged_lines``, an
    unterminated final line IS scanned because a fatal fault may halt before
    printing a trailing newline.
    """
    cleaned = strip_ansi(text)
    patterns = (
        _CRASH_PATTERNS + _EARLIER_CRASH_PATTERNS
        if include_earlier
        else _CRASH_PATTERNS
    )
    hits: list[str] = []
    for line in cleaned.split("\n"):
        if not line:
            continue
        if not include_earlier and _EARLIER_START_RE.search(line):
            continue
        if any(pat.search(line) for pat in patterns):
            hits.append(line)
    return hits
