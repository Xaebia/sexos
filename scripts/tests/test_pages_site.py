# SPDX-License-Identifier: GPL-3.0-only
"""Verify scripts/build_pages_site.py produces a valid GitHub Pages bundle."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pages_site  # noqa: E402


class PagesSiteTest(unittest.TestCase):
    def test_build_and_check_real_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "_site"
            build_pages_site.build_site(ROOT, out)
            errors = build_pages_site.check_site(out, ROOT)
            self.assertEqual(errors, [], "\n".join(errors))
            self.assertTrue((out / "sexos-lips.svg").is_file())
            self.assertTrue((out / "404.html").is_file())
            self.assertTrue((out / ".nojekyll").is_file())
            index_html = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn("https://github.com/Xaebia/sexos", index_html)
            self.assertIn('content="https://xaebia.github.io/sexos/"', index_html)
            self.assertIn("sexos-1.0.0-bedrock-x86_64.iso", index_html)
            self.assertIn("docs/USER.html", index_html)
            self.assertNotIn("https://github.com/xirtus/Sex", index_html)
            user_html = (out / "docs/USER.html").read_text(encoding="utf-8")
            self.assertIn("privacy.telemetry_opt_in", user_html)
            self.assertIn('id="privacy--crash-telemetry-strictly-off-by-default"', user_html)
            self.assertIn('href="TROUBLESHOOTING.html"', user_html)
            self.assertIn("<code>`</code>", user_html)
            spindle_html = (out / "docs/user/apps/spindle.html").read_text(encoding="utf-8")
            self.assertIn('../assets/spindle-terminal.png', spindle_html)
            self.assertNotIn("github.com/Xaebia/sexos/blob/master/docs/user/assets", spindle_html)

    def test_markdown_inline_nested_tokens_and_double_backticks(self):
        self.assertEqual(
            build_pages_site.slugify("Privacy & Crash Telemetry (Strictly OFF by Default)"),
            "privacy--crash-telemetry-strictly-off-by-default",
        )
        _, body = build_pages_site.markdown_to_html(
            "See [`foo`](USER.md) and press `` ` `` now.\n",
            Path("USING_SEXOS.md"),
            ROOT / "docs",
        )
        self.assertNotIn("\x00", body)
        self.assertIn('<a href="USER.html"><code>foo</code></a>', body)
        self.assertIn("<code>`</code>", body)

    def test_relative_assets_inside_nested_user_docs_stay_local(self):
        target = build_pages_site.rewrite_link_target(
            "../assets/spindle-terminal.png",
            Path("user/apps/spindle.md"),
            ROOT / "docs",
        )
        self.assertEqual(target, "../assets/spindle-terminal.png")
        sibling = build_pages_site.rewrite_link_target(
            "../desktop-and-navigation.md",
            Path("user/apps/spindle.md"),
            ROOT / "docs",
        )
        self.assertEqual(sibling, "../desktop-and-navigation.html")

    def test_check_catches_nul_anchors_blob_img_favicon_handoff_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            out = base / "_site"
            sibling = base / "_site2"
            sibling.mkdir()
            (sibling / "secret.html").write_text("nope", encoding="utf-8")
            (repo / "website").mkdir(parents=True)
            (repo / "docs" / "handoff_html").mkdir(parents=True)
            (repo / "website" / "sexos-lips.svg").write_text("<svg/>", encoding="utf-8")
            (repo / "website" / "404.html").write_text(
                '<html><head><link rel="icon" href="sexos-lips.svg"></head>'
                '<body><a href="#missing-id">x</a>'
                '<img src="https://github.com/Xaebia/sexos/blob/master/x.png">'
                '<a href="../_site2/secret.html">esc</a>\x00</body></html>',
                encoding="utf-8",
            )
            (repo / "website" / "index.html").write_text(
                '<html><head></head><body><a href="missing.html">broken</a></body></html>',
                encoding="utf-8",
            )
            (repo / "docs" / "handoff_html" / "index.html").write_text(
                '<html><body><a href="bad-handoff.html">bad</a></body></html>',
                encoding="utf-8",
            )
            build_pages_site.build_site(repo, out)
            errors = build_pages_site.check_site(out, repo)
            joined = "\n".join(errors)
            self.assertIn("missing favicon link", joined)
            self.assertIn("missing.html", joined)
            self.assertIn("NUL byte", joined)
            self.assertIn("broken fragment anchor", joined)
            self.assertIn("broken GitHub blob img src", joined)
            self.assertIn("path escapes site root", joined)
            self.assertIn("bad-handoff.html", joined)


if __name__ == "__main__":
    unittest.main()
