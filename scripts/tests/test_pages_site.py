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
            self.assertIn("sexos-1.0.0-bedrock-x86_64.iso", index_html)
            self.assertIn("docs/USER.html", index_html)
            self.assertNotIn("https://github.com/xirtus/Sex", index_html)
            user_html = (out / "docs/USER.html").read_text(encoding="utf-8")
            self.assertIn("privacy.telemetry_opt_in", user_html)
            self.assertIn('href="TROUBLESHOOTING.html"', user_html)

    def test_check_catches_broken_local_link_and_missing_favicon(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            out = Path(tmp) / "_site"
            (repo / "website").mkdir(parents=True)
            (repo / "docs" / "handoff_html").mkdir(parents=True)
            (repo / "website" / "sexos-lips.svg").write_text("<svg/>", encoding="utf-8")
            (repo / "website" / "404.html").write_text(
                '<html><head><link rel="icon" href="sexos-lips.svg"></head><body></body></html>',
                encoding="utf-8",
            )
            (repo / "website" / "index.html").write_text(
                '<html><head></head><body><a href="missing.html">broken</a></body></html>',
                encoding="utf-8",
            )
            (repo / "docs" / "handoff_html" / "index.html").write_text("<html/>", encoding="utf-8")
            build_pages_site.build_site(repo, out)
            errors = build_pages_site.check_site(out, repo)
            joined = "\n".join(errors)
            self.assertIn("missing favicon link", joined)
            self.assertIn("missing.html", joined)


if __name__ == "__main__":
    unittest.main()
