#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build and verify the static GitHub Pages bundle for SexOS (Issue #1349).

Stages website/, docs/handoff_html/, and curated daily-driver Markdown guides
(rendered to standalone HTML alongside raw .md files) into --out, then with
--check verifies required files, favicon, CSS balance, stale repo links, zero
NUL bytes, zero github.com/.../blob/ <img> tags, #fragment anchors, and every
local href/src reference (including handoff_html/).
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]

TOP_DOCS = [
    "USER.md",
    "USING_SEXOS.md",
    "BUILD_FROM_SOURCE.md",
    "TROUBLESHOOTING.md",
    "HARDWARE.md",
    "RELEASE_CHECKLIST_1_0_BETA.md",
    "EDITIONS.md",
]

EXTRA_HANDOFF_DOCS = [
    "handoff/X17_R1_DEVICE_CHECKLIST_2026_11_19.md",
    "handoff/X17_BARE_METAL_RUNBOOK_2026_11_18.md",
]

STALE_REPOS = (
    "https://github.com/xirtus/Sex",
    "http://github.com/xirtus/Sex",
)

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title} — SexOS Docs</title>
  <link rel="icon" type="image/svg+xml" href="{root_prefix}sexos-lips.svg">
  <style>
    :root {{
      --bg: #05050F; --panel: #0D0D20; --border: rgba(255,255,255,0.10);
      --text: #EEEEF8; --muted: #9898B8; --cyan: #00F5E4; --pink: #FF3385;
      --ff: system-ui, -apple-system, 'Segoe UI', sans-serif;
      --ffm: ui-monospace, 'SFMono-Regular', Menlo, monospace;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--text); font-family: var(--ff); line-height: 1.65; }}
    nav {{
      position: sticky; top: 0; display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
      padding: 12px 24px; background: rgba(5,5,15,0.94); border-bottom: 1px solid var(--border);
      font-size: 14px;
    }}
    nav a {{ color: var(--muted); text-decoration: none; }}
    nav a:hover, nav a.brand {{ color: var(--cyan); }}
    nav a.brand {{ font-weight: 700; display: inline-flex; align-items: center; gap: 8px; margin-right: auto; }}
    main {{ max-width: 920px; margin: 0 auto; padding: 36px 24px 72px; }}
    h1, h2, h3, h4 {{ line-height: 1.25; margin-top: 1.6em; margin-bottom: 0.5em; }}
    h1 {{ margin-top: 0; color: #fff; font-size: clamp(28px, 4vw, 40px); }}
    h2 {{ color: var(--cyan); border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    a {{ color: var(--cyan); }}
    code {{ font-family: var(--ffm); font-size: 0.92em; background: rgba(255,255,255,0.07); padding: 2px 5px; border-radius: 4px; }}
    pre {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; overflow-x: auto; }}
    pre code {{ background: none; padding: 0; }}
    blockquote {{ margin: 1em 0; padding: 10px 16px; border-left: 3px solid var(--pink); background: rgba(255,51,133,0.08); border-radius: 0 6px 6px 0; color: #E4E4F2; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1.2em 0; font-size: 14px; display: block; overflow-x: auto; }}
    th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: rgba(255,255,255,0.05); color: #fff; }}
    img {{ max-width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); }}
    hr {{ border: 0; border-top: 1px solid var(--border); margin: 2em 0; }}
    ul, ol {{ padding-left: 1.4em; }}
    footer {{ max-width: 920px; margin: 0 auto; padding: 20px 24px 40px; border-top: 1px solid var(--border); color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 16px; justify-content: space-between; }}
  </style>
</head>
<body>
  <nav>
    <a class="brand" href="{root_prefix}index.html"><img src="{root_prefix}sexos-lips.svg" alt="" width="28" height="16">SexOS</a>
    <a href="{root_prefix}docs/USER.html">User Guide</a>
    <a href="{root_prefix}docs/USING_SEXOS.html">Using SexOS</a>
    <a href="{root_prefix}docs/BUILD_FROM_SOURCE.html">Build</a>
    <a href="{root_prefix}docs/TROUBLESHOOTING.html">Troubleshooting</a>
    <a href="{root_prefix}docs/HARDWARE.html">Hardware</a>
    <a href="{root_prefix}docs/RELEASE_CHECKLIST_1_0_BETA.html">1.0 Beta</a>
    <a href="https://github.com/Xaebia/sexos/releases">Downloads</a>
    <a href="https://github.com/Xaebia/sexos">GitHub</a>
  </nav>
  <main>
{body}
  </main>
  <footer>
    <span>Rendered from <code>docs/{source_rel}</code></span>
    <span><a href="{raw_href}">Raw Markdown</a> · <a href="{root_prefix}index.html">Home</a></span>
  </footer>
</body>
</html>
"""

LINK_RE = re.compile(r'(!?)\[([^\]]*)\]\(([^)]+)\)')
# CommonMark-style matching backtick spans so `` ` `` renders as <code>`</code>.
CODE_SPAN_RE = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)')
BOLD_RE = re.compile(r'\*\*([^*]+)\*\*')
ITALIC_RE = re.compile(r'(?<!\*)\*([^*]+)\*(?!\*)')
AUTOLINK_RE = re.compile(r'<(https?://[^>]+)>')


def slugify(text: str, seen: dict[str, int] | None = None) -> str:
    """GFM-compatible heading slugifier (preserves double hyphens around '&', deduplicates)."""
    clean = re.sub(r'[`*_]', '', text).strip().lower()
    clean = re.sub(r'[^a-z0-9\s-]', '', clean)
    slug = re.sub(r'\s', '-', clean)
    if seen is None:
        return slug
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


def _is_bundled_doc(doc_rel: str) -> bool:
    return (
        doc_rel in TOP_DOCS
        or doc_rel in EXTRA_HANDOFF_DOCS
        or doc_rel.startswith("user/")
    )


def rewrite_link_target(target: str, source_rel: Path | None = None, docs_root: Path | None = None) -> str:
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc:
        return target
    path = parsed.path
    frag = f"#{parsed.fragment}" if parsed.fragment else ""
    query = f"?{parsed.query}" if parsed.query else ""
    if not path or path.startswith("/"):
        return f"{path}{query}{frag}"

    if source_rel is not None and docs_root is not None:
        repo_root = docs_root.parent.resolve()
        joined = (docs_root / source_rel.parent / path).resolve()
        try:
            rel_to_repo = joined.relative_to(repo_root).as_posix()
        except ValueError:
            rel_to_repo = None

        if rel_to_repo and rel_to_repo.startswith("docs/"):
            doc_rel = rel_to_repo[len("docs/"):]
            # Check bundled assets and docs FIRST (handles ../assets/*.png and ../foo.md inside docs/user/apps/).
            if doc_rel.startswith("handoff_html/"):
                root_prefix = "../" * len(source_rel.parts)
                return f"{root_prefix}{doc_rel}{query}{frag}"
            if doc_rel.startswith("user/assets/"):
                return f"{path}{query}{frag}"
            if path.endswith(".md"):
                if _is_bundled_doc(doc_rel):
                    return f"{path[:-3]}.html{query}{frag}"
                return f"https://github.com/Xaebia/sexos/blob/master/{rel_to_repo}{frag}"
            if doc_rel in TOP_DOCS or doc_rel.startswith("user/"):
                return f"{path}{query}{frag}"
            return f"https://github.com/Xaebia/sexos/blob/master/{rel_to_repo}{frag}"

        if rel_to_repo:
            return f"https://github.com/Xaebia/sexos/blob/master/{rel_to_repo}{frag}"

    if path.endswith(".md") and not path.startswith("..") and "crates/" not in path and "apps/" not in path:
        path = path[:-3] + ".html"
    return f"{path}{query}{frag}"


def render_inline(text: str, source_rel: Path | None = None, docs_root: Path | None = None) -> str:
    tokens: list[str] = []

    def stash(fragment: str) -> str:
        tokens.append(fragment)
        return f"\x00T{len(tokens) - 1}\x00"

    def code_sub(m: re.Match[str]) -> str:
        body = m.group(2)
        if len(body) >= 2 and body.startswith(" ") and body.endswith(" ") and body.strip(" "):
            body = body[1:-1]
        return stash(f"<code>{html.escape(body)}</code>")

    def autolink_sub(m: re.Match[str]) -> str:
        url = html.escape(m.group(1), quote=True)
        return stash(f'<a href="{url}">{html.escape(m.group(1))}</a>')

    def link_sub(m: re.Match[str]) -> str:
        bang, label, raw_target = m.group(1), m.group(2), m.group(3).strip()
        target = rewrite_link_target(raw_target, source_rel, docs_root)
        esc_target = html.escape(target, quote=True)
        if bang:
            return stash(f'<img src="{esc_target}" alt="{html.escape(label, quote=True)}">')
        return stash(f'<a href="{esc_target}">{render_inline(label, source_rel, docs_root)}</a>')

    work = CODE_SPAN_RE.sub(code_sub, text)
    work = AUTOLINK_RE.sub(autolink_sub, work)
    work = LINK_RE.sub(link_sub, work)
    work = html.escape(work)
    work = BOLD_RE.sub(r"<strong>\1</strong>", work)
    work = ITALIC_RE.sub(r"<em>\1</em>", work)
    # Restore in reverse order so nested tokens (e.g. code span inside link text) expand cleanly.
    for idx in range(len(tokens) - 1, -1, -1):
        work = work.replace(f"\x00T{idx}\x00", tokens[idx])
    return work


def split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def markdown_to_html(md_text: str, source_rel: Path | None = None, docs_root: Path | None = None) -> tuple[str, str]:
    lines = md_text.splitlines()
    out: list[str] = []
    title = "SexOS Documentation"
    got_title = False
    seen_slugs: dict[str, int] = {}
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            i += 1
            continue
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            i += 1
            cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{cls}>" + "\n".join(code_lines) + "</code></pre>")
            continue
        if re.match(r"^-{3,}$", stripped):
            out.append("<hr>")
            i += 1
            continue
        hm = re.match(r"^(#{1,6})\s+(.+)$", line)
        if hm:
            lvl = len(hm.group(1))
            raw_h = hm.group(2).strip()
            if lvl == 1 and not got_title:
                title = re.sub(r"[`*_]", "", raw_h)
                got_title = True
            out.append(f'<h{lvl} id="{slugify(raw_h, seen_slugs)}">{render_inline(raw_h, source_rel, docs_root)}</h{lvl}>')
            i += 1
            continue
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append("<blockquote>" + "<br>".join(render_inline(q, source_rel, docs_root) for q in quote_lines if q) + "</blockquote>")
            continue
        if "|" in line and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]+\|?\s*$", lines[i + 1]):
            headers = split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(split_table_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{render_inline(h, source_rel, docs_root)}</th>" for h in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{render_inline(c, source_rel, docs_root)}</td>" for c in r) + "</tr>"
                for r in rows
            )
            out.append(f"<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>")
            continue
        if re.match(r"^\s*[-*]\s+", line):
            items: list[str] = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                item = re.sub(r"^\[ \]\s+", "☐ ", item)
                item = re.sub(r"^\[[xX]\]\s+", "☑ ", item)
                items.append(f"<li>{render_inline(item, source_rel, docs_root)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item, source_rel, docs_root)}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue
        para: list[str] = []
        while i < len(lines) and lines[i].strip():
            if re.match(r"^(#{1,6}\s|```|>|[-*]\s|\d+\.\s|-{3,}$)", lines[i].strip()):
                break
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{render_inline(' '.join(para), source_rel, docs_root)}</p>")
    return title, "\n".join(out)


def render_doc(src_md: Path, docs_root: Path, out_root: Path) -> Path:
    rel = src_md.relative_to(docs_root)
    raw_dst = out_root / "docs" / rel
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_md, raw_dst)

    html_dst = raw_dst.with_suffix(".html")
    depth = len(rel.parts)
    root_prefix = "../" * depth
    title, body = markdown_to_html(src_md.read_text(encoding="utf-8"), rel, docs_root)
    page = PAGE_TEMPLATE.format(
        title=html.escape(title),
        root_prefix=root_prefix,
        body=body,
        source_rel=html.escape(rel.as_posix()),
        raw_href=html.escape(raw_dst.name, quote=True),
    )
    html_dst.write_text(page, encoding="utf-8")
    return html_dst


def build_site(repo_root: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    website = repo_root / "website"
    shutil.copytree(website, out_dir, dirs_exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    handoff_html = repo_root / "docs" / "handoff_html"
    if handoff_html.is_dir():
        shutil.copytree(handoff_html, out_dir / "handoff_html", dirs_exist_ok=True)

    docs_root = repo_root / "docs"
    for name in TOP_DOCS:
        p = docs_root / name
        if p.is_file():
            render_doc(p, docs_root, out_dir)
    for rel in EXTRA_HANDOFF_DOCS:
        p = docs_root / rel
        if p.is_file():
            render_doc(p, docs_root, out_dir)

    user_dir = docs_root / "user"
    if user_dir.is_dir():
        assets = user_dir / "assets"
        if assets.is_dir():
            shutil.copytree(assets, out_dir / "docs" / "user" / "assets", dirs_exist_ok=True)
        for md in sorted(user_dir.rglob("*.md")):
            render_doc(md, docs_root, out_dir)


class AssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []
        self.favicons: list[str] = []
        self.ids: set[str] = set()
        self.style_depth = 0
        self.css_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = dict(attrs)
        if ad.get("id"):
            self.ids.add(ad["id"] or "")
        if tag == "a" and ad.get("name"):
            self.ids.add(ad["name"] or "")
        if tag == "style":
            self.style_depth += 1
        if tag == "link":
            rel = (ad.get("rel") or "").lower()
            href = ad.get("href") or ""
            if "icon" in rel.split():
                self.favicons.append(href)
            if href:
                self.refs.append(("link.href", href))
        if tag in ("a", "area") and ad.get("href"):
            self.refs.append((f"{tag}.href", ad["href"] or ""))
        if tag in ("img", "script", "iframe") and ad.get("src"):
            self.refs.append((f"{tag}.src", ad["src"] or ""))

    def handle_endtag(self, tag: str) -> None:
        if tag == "style" and self.style_depth > 0:
            self.style_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.style_depth > 0:
            self.css_text.append(data)


def _resolve_local(page: Path, parsed_path: str, out_dir: Path) -> Path:
    if parsed_path.startswith("/sexos/"):
        return (out_dir / unquote(parsed_path[len("/sexos/"):])).resolve()
    if parsed_path.startswith("/"):
        return (out_dir / unquote(parsed_path.lstrip("/"))).resolve()
    return (page.parent / unquote(parsed_path)).resolve()


def check_site(out_dir: Path, repo_root: Path) -> list[str]:
    errors: list[str] = []
    required = [
        "index.html",
        "404.html",
        "sexos-lips.svg",
        ".nojekyll",
        "docs/USER.html",
        "docs/USING_SEXOS.html",
        "docs/BUILD_FROM_SOURCE.html",
        "docs/TROUBLESHOOTING.html",
        "docs/HARDWARE.html",
        "docs/RELEASE_CHECKLIST_1_0_BETA.html",
        "handoff_html/index.html",
    ]
    for rel in required:
        if not (out_dir / rel).is_file():
            errors.append(f"missing required output file: {rel}")

    for path in (repo_root / "website").glob("*.html"):
        text = path.read_text(encoding="utf-8")
        for stale in STALE_REPOS:
            if stale in text:
                errors.append(f"stale repo link {stale} in {path.relative_to(repo_root)}")

    strict_pages = [out_dir / "index.html", out_dir / "404.html"]
    if (out_dir / "docs").is_dir():
        strict_pages.extend(sorted((out_dir / "docs").rglob("*.html")))
    handoff_pages: list[Path] = []
    if (out_dir / "handoff_html").is_dir():
        handoff_pages.extend(sorted((out_dir / "handoff_html").rglob("*.html")))

    resolved_root = out_dir.resolve()
    parsed_cache: dict[Path, AssetParser] = {}

    def get_parsed(p: Path) -> AssetParser:
        rp = p.resolve()
        if rp not in parsed_cache:
            parser = AssetParser()
            parser.feed(rp.read_text(encoding="utf-8", errors="replace"))
            parsed_cache[rp] = parser
        return parsed_cache[rp]

    for page in strict_pages:
        if not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        rel_page = page.relative_to(out_dir).as_posix()
        if "\x00" in text:
            errors.append(f"NUL byte / unexpanded token in {rel_page}")
        for stale in STALE_REPOS:
            if stale in text:
                errors.append(f"stale repo link {stale} in {rel_page}")
        parser = get_parsed(page)
        if not parser.favicons:
            errors.append(f"missing favicon link in {rel_page}")
        if parser.style_depth != 0:
            errors.append(f"unclosed <style> tag in {rel_page}")
        css = "\n".join(parser.css_text)
        if css.count("{") != css.count("}"):
            errors.append(f"unbalanced CSS braces in {rel_page}")
        for kind, raw_ref in parser.refs:
            ref = raw_ref.strip()
            if not ref or ref.startswith(("mailto:", "data:", "javascript:")):
                continue
            parsed = urlsplit(ref)
            if kind == "img.src" and "github.com/" in ref and "/blob/" in ref:
                errors.append(f"broken GitHub blob img src in {rel_page}: {raw_ref}")
                continue
            if parsed.scheme or parsed.netloc:
                continue
            if not parsed.path:
                if parsed.fragment and parsed.fragment not in parser.ids:
                    errors.append(f"broken fragment anchor in {rel_page}: {kind}={raw_ref}")
                continue
            target_resolved = _resolve_local(page, parsed.path, out_dir)
            if not target_resolved.is_relative_to(resolved_root):
                errors.append(f"path escapes site root in {rel_page}: {kind}={raw_ref}")
            elif not target_resolved.exists():
                errors.append(f"broken local ref in {rel_page}: {kind}={raw_ref}")
            elif parsed.fragment and target_resolved.is_file() and target_resolved.suffix.lower() == ".html":
                target_ids = get_parsed(target_resolved).ids
                if parsed.fragment not in target_ids:
                    errors.append(f"broken cross-page anchor in {rel_page}: {kind}={raw_ref}")

    # Validate handoff_html/ too (NUL bytes, escaping paths, and broken local refs).
    for page in handoff_pages:
        text = page.read_text(encoding="utf-8", errors="replace")
        rel_page = page.relative_to(out_dir).as_posix()
        if "\x00" in text:
            errors.append(f"NUL byte in {rel_page}")
        parser = get_parsed(page)
        for kind, raw_ref in parser.refs:
            ref = raw_ref.strip()
            if not ref or ref.startswith(("#", "mailto:", "data:", "javascript:")):
                continue
            parsed = urlsplit(ref)
            if kind == "img.src" and "github.com/" in ref and "/blob/" in ref:
                errors.append(f"broken GitHub blob img src in {rel_page}: {raw_ref}")
                continue
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            target_resolved = _resolve_local(page, parsed.path, out_dir)
            if not target_resolved.is_relative_to(resolved_root):
                errors.append(f"path escapes site root in {rel_page}: {kind}={raw_ref}")
            elif not target_resolved.exists():
                errors.append(f"broken local ref in {rel_page}: {kind}={raw_ref}")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Output directory for static Pages site")
    ap.add_argument("--root", default=str(ROOT), help="Repository root")
    ap.add_argument("--check", action="store_true", help="Validate built output, links, anchors, favicon, and CSS")
    args = ap.parse_args(argv)

    repo_root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    build_site(repo_root, out_dir)
    print(f"[pages.build] out={out_dir}")
    if args.check:
        errors = check_site(out_dir, repo_root)
        if errors:
            for e in errors:
                print(f"[pages.check.error] {e}", file=sys.stderr)
            return 1
        print("[pages.check] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
