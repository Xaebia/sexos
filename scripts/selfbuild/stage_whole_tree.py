#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pack the whole SexOS source tree, with every outside package, for a build on SexOS.

`stage_program_tree.py` packs a small workspace for the gate. This packs what
`sexbuild stages --root /tree` needs to build every Rust stage of the image with no
network, as tar files of a bounded size (`sexbuild unpack` each of them to `/`):

  tree/                  every tracked file of the repository that a build can read
                         (LEFT_OUT below names what is left behind, and why)
  tree/packed/           every crates.io and git package of Cargo.lock, from
                         `vendor_tree.py` (the tree's own `vendor/` holds patched
                         crates, so the packed folder has another name)
  tree/.cargo/config.toml  the repository's own settings, then: no network, every
                         outside source replaced by its folder under packed/
  home/.cargo/config.toml  the same sources once more, since cargo on SexOS also
                         reads its home's settings wherever it runs

The compiler's libraries (the sysroot) are in the small stage; unpack that one first.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vendor_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Tracked folders no build reads: writing (1.1 GB, mostly pictures), CI and editor
# settings. One file of docs/ is compiled into a program and is kept.
LEFT_OUT = ("docs/", ".github/", ".vscode/", ".claude/")
KEPT = ("docs/CLIMAX_VS_LINUX_2026_11_14.md",)


def tracked() -> list[str]:
    names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True,
                           text=True).stdout.split("\0")
    return [name for name in names if name and (name in KEPT or not name.startswith(LEFT_OUT))]


def copy_tree(tree: Path) -> int:
    count = 0
    for name in tracked():
        source = ROOT / name
        if not source.is_file():
            continue  # a submodule entry, or a link to a folder or to nothing
        if source.is_symlink() and not source.resolve().is_relative_to(ROOT):
            continue
        # A link to a file of the tree is staged as that file's content: the archive
        # holds only files and folders.
        target = tree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        count += 1
    return count


def settings(tree: Path, sources: str, there: str) -> str:
    """The tree's cargo settings on SexOS, with the tree unpacked at `there`."""
    own = (ROOT / ".cargo/config.toml").read_text()
    if "[net]\n" not in own:
        raise SystemExit(".cargo/config.toml has no [net] table to switch the network off in")
    own = own.replace("[net]\n", "[net]\noffline = true\n", 1)
    return (own.rstrip("\n") + "\n\n# Added by scripts/selfbuild/stage_whole_tree.py: every outside package from packed/.\n"
            + sources.replace(str(tree), there))


def pack(stage: Path, out: Path, part_bytes: int) -> list[dict]:
    """Tar files of at most about `part_bytes` of content each, folders before their files."""

    def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    out.mkdir(parents=True, exist_ok=False)
    parts: list[dict] = []
    archive = None
    made: set[Path] = set()
    for path in sorted(stage.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise SystemExit(f"{path}: only files and folders can be staged")
        if path.is_dir():
            continue
        size = path.stat().st_size
        if archive is None or parts[-1]["bytes"] + size > part_bytes:
            if archive is not None:
                archive.close()
            parts.append({"name": f"tree-{len(parts):02}.tar", "files": 0, "folders": 0, "bytes": 0})
            archive = tarfile.open(out / parts[-1]["name"], "w", format=tarfile.GNU_FORMAT)
            made = set()
        # Each part names the folders of its own files, so any part unpacks alone.
        for folder in reversed(path.relative_to(stage).parents[:-1]):
            if folder not in made:
                made.add(folder)
                archive.add(stage / folder, arcname=str(folder), recursive=False, filter=plain)
                parts[-1]["folders"] += 1
        archive.add(path, arcname=str(path.relative_to(stage)), recursive=False, filter=plain)
        parts[-1]["files"] += 1
        parts[-1]["bytes"] += size
    if archive is not None:
        archive.close()
    for part in parts:
        part["archive_bytes"] = (out / part["name"]).stat().st_size
    return parts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, type=Path, help="scratch folder (must not exist)")
    parser.add_argument("--out", type=Path, help="folder for the tar files (must not exist); none are written without it")
    parser.add_argument("--part-mb", type=int, default=384, help="content of one tar file, at most")
    parser.add_argument("--at", default="/tree", help="where the tree will be unpacked (a build machine rehearsal names its own folder)")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    stage = work / "stage"
    tree = stage / "tree"
    files = copy_tree(tree)
    sources, counts = vendor_tree.vendor(ROOT / "Cargo.toml", tree / "packed", work / "vendor-work", dict(os.environ))
    text = settings(tree, sources, args.at)
    (tree / ".cargo").mkdir(exist_ok=True)
    (tree / ".cargo/config.toml").write_text(text)
    (stage / "home/.cargo").mkdir(parents=True)
    (stage / "home/.cargo/config.toml").write_text(
        "# Written by scripts/selfbuild/stage_whole_tree.py.\n[net]\noffline = true\n\n" + sources.replace(str(tree), args.at))
    report = {"tracked_files": files, **counts}
    if args.out:
        report["parts"] = pack(stage, args.out.resolve(), args.part_mb << 20)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
