#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
"""Generate crates/sex-hda-realtek/src/tables.rs from Linux's ALC269-family driver.

The tables are facts (which laptop needs which pin configs, coefficient verbs and
fixup chain); the Rust that uses them is our own. Linux pin: LINUX_COMMIT below.

    python3 scripts/gen_realtek_hda_tables.py --linux /path/to/linux      # write
    python3 scripts/gen_realtek_hda_tables.py --linux /path/to/linux --check

Without --linux the script fetches the four files it reads at LINUX_COMMIT from
GitHub into a temporary folder. Exit 3 = no network (the --check is skipped).
"""
import argparse
import os
import re
import sys
import tempfile
import urllib.request

LINUX_COMMIT = "d14d00a5fea1ee2540be6a2238314b7ba1e41f86"
FILES = [
    "sound/hda/codecs/realtek/alc269.c",
    "include/sound/hda_verbs.h",
    "sound/hda/common/hda_local.h",
]
OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "sex-hda-realtek", "src", "tables.rs")


def fetch(dest):
    for f in FILES:
        url = f"https://raw.githubusercontent.com/torvalds/linux/{LINUX_COMMIT}/{f}"
        path = os.path.join(dest, f)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as w:
                w.write(r.read())
        except OSError as e:
            print(f"fetch failed: {url}: {e}", file=sys.stderr)
            sys.exit(3)


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.sub(r"//[^\n]*", " ", s)


def drop_if0(s):
    """Remove `#if 0 ... #endif` blocks (the driver keeps disabled quirks that way)."""
    out, depth, skip = [], 0, 0
    for line in s.split("\n"):
        t = line.strip()
        if skip:
            if t.startswith("#if"):
                skip += 1
            elif t.startswith("#endif"):
                skip -= 1
            continue
        if t == "#if 0":
            skip = 1
            continue
        out.append(line)
    return "\n".join(out)


def defines(text):
    d = {}
    text = re.sub(r"\\\n", " ", text)
    for m in re.finditer(r"^#define\s+([A-Z_][A-Z0-9_]*)\s+(.+)$", text, re.M):
        d[m.group(1)] = m.group(2).strip()
    return d


class Evaluator:
    def __init__(self, defs):
        self.defs = defs

    def __call__(self, expr, depth=0):
        expr = expr.strip()
        if depth > 8:
            raise ValueError(expr)
        expr = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expr)

        def sub(m):
            name = m.group(0)
            if name in self.defs:
                return "(" + str(self(self.defs[name], depth + 1)) + ")"
            raise KeyError(name)
        py = re.sub(r"\b[A-Z_][A-Z0-9_]*\b", sub, expr)
        if not re.fullmatch(r"[0-9a-fA-Fx()|&<>~+\- ]*", py):
            raise ValueError(expr)
        return eval(py, {"__builtins__": {}}) & 0xffffffff


def block(text, header):
    i = text.index(header)
    j = text.index("{", i + len(header) - 1)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    raise ValueError(header)


def split_top(body):
    """Split a C initializer list body at top-level commas."""
    parts, depth, cur = [], 0, []
    for ch in body:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def pairs(body, ev, width):
    out = []
    for m in re.finditer(r"\{([^{}]*)\}", body):
        items = [x.strip() for x in m.group(1).split(",") if x.strip()]
        if not items:
            continue
        if len(items) != width:
            raise ValueError(m.group(0))
        out.append(tuple(ev(x) for x in items))
    return out


def parse(linux):
    src = open(os.path.join(linux, FILES[0])).read()
    defs = {}
    for f in FILES[1:]:
        defs.update(defines(strip_comments(open(os.path.join(linux, f)).read())))
    raw = drop_if0(strip_comments(src))
    defs.update(defines(raw))
    ev = Evaluator(defs)

    # Fixup ids: the enum that starts with ALC269_FIXUP_GPIO2.
    enum_at = raw.index("ALC269_FIXUP_GPIO2,")
    enum_open = raw.rindex("enum {", 0, enum_at)
    enum_body = raw[enum_open + 6:raw.index("};", enum_at)]
    ids = [x.strip() for x in enum_body.split(",") if x.strip()]
    for x in ids:
        if not re.fullmatch(r"[A-Za-z0-9_]+", x):
            raise ValueError(f"enum entry {x!r}")
    index = {n: i for i, n in enumerate(ids)}

    fixups = {}
    body = block(raw, "static const struct hda_fixup alc269_fixups[] = {")
    for m in re.finditer(r"\[\s*([A-Za-z0-9_]+)\s*\]\s*=\s*\{", body):
        name = m.group(1)
        start = m.end() - 1
        depth = 0
        for k in range(start, len(body)):
            if body[k] == "{":
                depth += 1
            elif body[k] == "}":
                depth -= 1
                if depth == 0:
                    inner = body[start + 1:k]
                    break
        f = {"type": None, "data": [], "func": None, "chain": None, "before": False}
        t = re.search(r"\.type\s*=\s*(HDA_FIXUP_[A-Z]+)", inner)
        f["type"] = t.group(1) if t else None
        if re.search(r"\.chained\s*=\s*true", inner):
            f["chain"] = re.search(r"\.chain_id\s*=\s*([A-Za-z0-9_]+)", inner).group(1)
        if re.search(r"\.chained_before\s*=\s*true", inner):
            f["before"] = True
            f["chain"] = re.search(r"\.chain_id\s*=\s*([A-Za-z0-9_]+)", inner).group(1)
        fn = re.search(r"\.v\.func\s*=\s*([a-z0-9_]+)", inner)
        if fn:
            f["func"] = fn.group(1)
        if f["type"] in ("HDA_FIXUP_PINS", "HDA_FIXUP_PINCTLS"):
            pm = re.search(r"\.v\.pins\s*=\s*\(const struct hda_pintbl\[\]\)\s*\{(.*)\}", inner, re.S)
            f["data"] = pairs(pm.group(1), ev, 2) if pm else []
        elif f["type"] == "HDA_FIXUP_VERBS":
            vm = re.search(r"\.v\.verbs\s*=\s*\(const struct hda_verb\[\]\)\s*\{(.*)\}", inner, re.S)
            f["data"] = pairs(vm.group(1), ev, 3) if vm else []
        fixups[name] = f

    def quirks(header):
        out = []
        for part in split_top(block(raw, header)):
            m = re.fullmatch(r"([A-Z_]+)\((.*)\)", part, re.S)
            if not m:
                if part.strip() in ("", "{}"):
                    continue
                raise ValueError(part)
            kind, args = m.group(1), split_top(m.group(2))
            if kind == "SND_PCI_QUIRK":
                v, d, n, fx = args
                out.append((ev(v), ev(d), 0xffff, False, n, fx))
            elif kind == "HDA_CODEC_QUIRK":
                v, d, n, fx = args
                out.append((ev(v), ev(d), 0xffff, True, n, fx))
            elif kind == "SND_PCI_QUIRK_VENDOR":
                v, n, fx = args
                out.append((ev(v), 0, 0, False, n, fx))
            elif kind == "SND_PCI_QUIRK_MASK":
                v, mask, d, n, fx = args
                out.append((ev(v), ev(d), ev(mask), False, n, fx))
            else:
                raise ValueError(kind)
        return out

    def pin_quirks(header):
        out = []
        text = block(raw, header)
        # Expand the *_STANDARD_PINS macros first.
        for name, val in defs.items():
            if name.endswith("_STANDARD_PINS"):
                text = re.sub(r"\b" + name + r"\b", val.replace("\\", " "), text)
        for part in split_top(text):
            m = re.fullmatch(r"SND_HDA_PIN_QUIRK\((.*)\)", part, re.S)
            if not m:
                if part.strip() in ("", "{}"):
                    continue
                raise ValueError(part)
            args = split_top(m.group(1))
            codec, sub, n, fx = args[:4]
            pins = [tuple(ev(x) for x in re.fullmatch(r"\{(.*)\}", p.strip(), re.S).group(1).split(",")) for p in args[4:]]
            out.append((ev(codec), ev(sub), n, fx, pins))
        return out

    tbl = quirks("static const struct hda_quirk alc269_fixup_tbl[] = {")
    vendor = quirks("static const struct hda_quirk alc269_fixup_vendor_tbl[] = {")
    pin = pin_quirks("static const struct snd_hda_pin_quirk alc269_pin_fixup_tbl[] = {")
    fallback = pin_quirks("static const struct snd_hda_pin_quirk alc269_fallback_pin_fixup_tbl[] = {")
    return ids, index, fixups, tbl, vendor, pin, fallback


def rust_str(s):
    s = s.strip()
    if s.startswith('"'):
        s = s[1:-1]
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(ids, index, fixups, tbl, vendor, pin, fallback):
    funcs = sorted({f["func"] for f in fixups.values() if f["func"]})
    w = []
    w.append("// SPDX-License-Identifier: GPL-2.0-or-later OR MIT")
    w.append("// @generated by scripts/gen_realtek_hda_tables.py; do not edit by hand.")
    w.append(f"// Source: Linux {LINUX_COMMIT} sound/hda/codecs/realtek/alc269.c")
    w.append("// (alc269_fixups, alc269_fixup_tbl, alc269_fixup_vendor_tbl, alc269_pin_fixup_tbl,")
    w.append("// alc269_fallback_pin_fixup_tbl). The values are hardware facts; no Linux code is copied.")
    w.append("#![allow(clippy::all)]")
    w.append("use crate::fixup::{Fixup, Kind, PinQuirk, Quirk};")
    w.append("")
    w.append(f"pub const LINUX_COMMIT: &str = \"{LINUX_COMMIT}\";")
    w.append("")
    w.append("/// Linux's fixup functions by name. `crate::func` says which ones we carry out.")
    w.append("#[derive(Clone, Copy, Debug, PartialEq, Eq)]")
    w.append("#[allow(non_camel_case_types)]")
    w.append("pub enum Func {")
    for f in funcs:
        w.append(f"    {f},")
    w.append("}")
    w.append("")
    w.append("impl Func {")
    w.append("    pub const fn name(self) -> &'static str {")
    w.append("        match self {")
    for f in funcs:
        w.append(f"            Func::{f} => \"{f}\",")
    w.append("        }")
    w.append("    }")
    w.append("}")
    w.append("")
    w.append(f"/// Every fixup, in Linux's enum order ({len(ids)} entries); index = fixup id.")
    w.append(f"pub static FIXUPS: [Fixup; {len(ids)}] = [")
    for name in ids:
        f = fixups.get(name)
        if f is None:
            kind = "Kind::None"
            chain = "None"
            before = "false"
        else:
            t = f["type"]
            if t == "HDA_FIXUP_PINS":
                kind = "Kind::Pins(&[" + ", ".join(f"({a:#04x}, {b:#010x})" for a, b in f["data"]) + "])"
            elif t == "HDA_FIXUP_PINCTLS":
                kind = "Kind::PinCtls(&[" + ", ".join(f"({a:#04x}, {b:#04x})" for a, b in f["data"]) + "])"
            elif t == "HDA_FIXUP_VERBS":
                kind = "Kind::Verbs(&[" + ", ".join(f"({a:#04x}, {b:#05x}, {c:#06x})" for a, b, c in f["data"]) + "])"
            elif t == "HDA_FIXUP_FUNC":
                kind = f"Kind::Func(Func::{f['func']})" if f["func"] else "Kind::None"
            elif t is None:
                kind = "Kind::None"
            else:
                raise ValueError(t)
            chain = f"Some({index[f['chain']]})" if f["chain"] else "None"
            before = "true" if f["before"] else "false"
        w.append(f"    Fixup {{ name: \"{name}\", kind: {kind}, chain: {chain}, before: {before} }},")
    w.append("];")
    w.append("")

    def quirk_rows(name, rows, doc):
        w.append(f"/// {doc} ({len(rows)} rows, Linux order: first match wins).")
        w.append(f"pub static {name}: [Quirk; {len(rows)}] = [")
        for v, d, mask, codec, n, fx in rows:
            w.append(f"    Quirk {{ subvendor: {v:#06x}, subdevice: {d:#06x}, mask: {mask:#06x}, codec_ssid: {str(codec).lower()}, fixup: {index[fx]}, name: {rust_str(n)} }},")
        w.append("];")
        w.append("")

    quirk_rows("QUIRKS", tbl, "alc269_fixup_tbl: PCI SSID (or codec SSID) to fixup")
    quirk_rows("VENDOR_QUIRKS", vendor, "alc269_fixup_vendor_tbl: last resort by subsystem vendor")

    def pin_rows(name, rows, doc):
        w.append(f"/// {doc} ({len(rows)} rows).")
        w.append(f"pub static {name}: [PinQuirk; {len(rows)}] = [")
        for codec, sub, n, fx, pins in rows:
            ps = ", ".join(f"({a:#04x}, {b:#010x})" for a, b in pins)
            w.append(f"    PinQuirk {{ codec: {codec:#010x}, subvendor: {sub:#06x}, fixup: {index[fx]}, name: {rust_str(n)}, pins: &[{ps}] }},")
        w.append("];")
        w.append("")

    pin_rows("PIN_QUIRKS", pin, "alc269_pin_fixup_tbl: codec + subvendor + every pin config must match")
    pin_rows("FALLBACK_PIN_QUIRKS", fallback, "alc269_fallback_pin_fixup_tbl: listed pins must match")
    return "\n".join(w) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--linux")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    linux = a.linux
    tmp = None
    if not linux:
        tmp = tempfile.mkdtemp(prefix="linux-alc269-")
        fetch(tmp)
        linux = tmp
    text = render(*parse(linux))
    if a.check:
        have = open(OUT).read()
        if have != text:
            print("tables.rs differs from the generator output; re-run without --check", file=sys.stderr)
            sys.exit(1)
        print("tables.rs matches Linux", LINUX_COMMIT[:12])
        return
    open(OUT, "w").write(text)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
