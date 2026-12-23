# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
from pathlib import Path
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("stage_whole_tree", ROOT / "scripts/selfbuild/stage_whole_tree.py")
stage_whole_tree = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage_whole_tree)


class StageWholeTree(unittest.TestCase):
    def test_tracked_leaves_writing_behind_but_keeps_the_compiled_page(self):
        names = stage_whole_tree.tracked()
        self.assertIn("Cargo.lock", names)
        self.assertIn("sexos_build_spec.toml", names)
        self.assertIn("docs/CLIMAX_VS_LINUX_2026_11_14.md", names)
        self.assertFalse([name for name in names if name.startswith("docs/handoff/")])
        self.assertFalse([name for name in names if name.startswith(".github/")])

    def test_every_page_a_program_compiles_in_is_kept(self):
        # A new include of a file under docs/ must be named in KEPT, or the build on
        # SexOS misses it.
        import re
        import subprocess
        found = subprocess.run(["git", "-C", str(ROOT), "grep", "-hoE", r'include_(str|bytes)!\("[^"]*docs/[^"]*"\)', "--", "*.rs"],
                               capture_output=True, text=True).stdout
        for path in re.findall(r'"([^"]*)"', found):
            self.assertIn("docs/" + path.split("docs/", 1)[1], stage_whole_tree.KEPT)

    def test_settings_keep_the_tree_s_own_and_name_the_unpacked_place(self):
        tree = Path("/build/stage/tree")
        text = stage_whole_tree.settings(tree, f'[source.vendored-sources]\ndirectory = "{tree}/packed/registry"\n', "/tree")
        self.assertIn("[net]\noffline = true\n", text)
        self.assertIn("git-fetch-with-cli = true", text)
        self.assertIn('directory = "/tree/packed/registry"', text)
        self.assertNotIn("/build/stage", text)

    def test_parts_are_bounded_and_each_unpacks_alone(self):
        with tempfile.TemporaryDirectory() as scratch:
            stage = Path(scratch) / "stage"
            for name, size in (("tree/a/one", 600), ("tree/a/two", 600), ("tree/b/c/three", 600), ("home/four", 10)):
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                (stage / name).write_bytes(b"x" * size)
            parts = stage_whole_tree.pack(stage, Path(scratch) / "out", 1000)
            self.assertEqual(sum(part["files"] for part in parts), 4)
            self.assertGreater(len(parts), 2)
            seen = []
            for part in parts:
                self.assertLessEqual(part["bytes"], 1000)
                with tarfile.open(Path(scratch) / "out" / part["name"]) as archive:
                    members = archive.getmembers()
                    folders = {member.name for member in members if member.isdir()}
                    for member in members:
                        if member.isfile():
                            seen.append(member.name)
                            self.assertIn(str(Path(member.name).parent), folders)
                        self.assertEqual((member.uid, member.mtime), (0, 0))
            self.assertEqual(sorted(seen), ["home/four", "tree/a/one", "tree/a/two", "tree/b/c/three"])


if __name__ == "__main__":
    unittest.main()
