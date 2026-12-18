#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Copy every package a workspace's Cargo.lock names into folders cargo can build from
with no network: one folder for crates.io and one for each git source.

`cargo vendor` puts all sources into one folder and gives up when two git sources hold
a package of the same name and version. This tree has that (github.com/storytold/craft-libs
is named at many revisions, each with its own `craft-cfb 0.1.0`), so the whole tree
cannot be vendored with it. Here each source gets its own folder and its own
replacement in the cargo settings, so equal names never meet.

- A crates.io package is copied as cargo unpacked it, with the checksum file a
  directory source wants (the package's checksum from Cargo.lock, and every file's).
- A git package may take its version or its dependencies from its repository's
  workspace, which is not copied. `cargo vendor` knows how to write such a manifest
  out in full, so it is run once for each git source on a throwaway package that names
  that source's packages, and only that source's packages are kept from the result.

  vendor_tree.py --manifest-path Cargo.toml --out /somewhere/vendor --work /scratch

prints the cargo settings (the `[source]` tables) for the folders it wrote.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from urllib.parse import parse_qs, urlsplit

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
INCLUDED = re.compile(r'include(?:_bytes|_str)?!\(\s*"([^"]+)"')
# `include_str!(concat!("../../schemas/", $file))`: a folder whose files are named elsewhere.
INCLUDED_FROM = re.compile(r'include(?:_bytes|_str)?!\(\s*concat!\(\s*"([^"]+/)"')
# What cargo leaves beside an unpacked package and never vendors.
LEFT_OUT = {".cargo-ok", ".cargo_vcs_info.json", ".gitattributes", ".gitignore", ".git"}


def metadata(manifest: Path, env: dict) -> dict:
    return json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(manifest)],
        env=env, check=True, capture_output=True, text=True).stdout)


def checksum_file(folder: Path, package: str | None) -> None:
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / ".cargo-checksum.json").write_text(json.dumps({"files": files, "package": package}))


def git_parts(source: str) -> tuple[str, dict]:
    """`git+URL?rev=R#COMMIT` as the URL and the one key cargo's settings want."""
    parts = urlsplit(source.removeprefix("git+").split("#")[0])
    query = {key: value[0] for key, value in parse_qs(parts.query).items()}
    return parts._replace(query="").geturl(), query


def vendor(manifest: Path, out: Path, work: Path, env: dict) -> tuple[str, dict]:
    """Returns the cargo settings (folders by full path) and counts."""
    # Every package of the lock, also the optional ones no feature turns on: cargo
    # wants to see them all before it builds anything.
    subprocess.run(["cargo", "fetch", "--locked", "--manifest-path", str(manifest)], env=env, check=True,
                   capture_output=True)
    listing = metadata(manifest, env)
    unpacked = {(package["name"], package["version"], (package["source"] or "").split("#")[0]):
                Path(package["manifest_path"]).parent for package in listing["packages"]}
    registry_home = next(folder.parent for (_, _, source), folder in unpacked.items() if source == REGISTRY)
    lock = tomllib.loads((manifest.parent / "Cargo.lock").read_text())
    by_source: dict[str, list[dict]] = {}
    for entry in lock["package"]:
        if "source" in entry:
            source = entry["source"].split("#")[0]
            folder = unpacked.get((entry["name"], entry["version"], source))
            if folder is None and source == REGISTRY:
                folder = registry_home / f"{entry['name']}-{entry['version']}"
            by_source.setdefault(source, []).append({**entry, "folder": folder})
    out.mkdir(parents=True)
    # The workspace's own replacements decide which package answers a name; the
    # throwaway packages below must resolve the same way.
    patches = ""
    for patched, table in tomllib.loads(manifest.read_text()).get("patch", {}).items():
        patches += f'\n[patch.{json.dumps(patched)}]\n'
        for name, entry in table.items():
            entry = dict(entry)
            if "path" in entry:
                entry["path"] = str((manifest.parent / entry["path"]).resolve())
            fields = ", ".join(f"{field} = {json.dumps(value)}" for field, value in entry.items())
            patches += f"{json.dumps(name)} = {{ {fields} }}\n"
    settings = ['[source.crates-io]\nreplace-with = "vendored-sources"\n',
                f'[source.vendored-sources]\ndirectory = "{out / "registry"}"\n']
    counts = {"registry": 0, "git": 0, "git_sources": 0}

    for package in by_source.pop(REGISTRY, []):
        name = f"{package['name']}-{package['version']}"
        folder = out / "registry" / name
        shutil.copytree(package["folder"], folder,
                        ignore=lambda _folder, names: [entry for entry in names if entry in LEFT_OUT])
        checksum_file(folder, package["checksum"])
        counts["registry"] += 1

    for index, (source, packages) in enumerate(sorted(by_source.items())):
        if not source.startswith("git+"):
            raise SystemExit(f"{source}: neither crates.io nor git")
        url, query = git_parts(source)
        if len(query) != 1 or next(iter(query)) not in ("rev", "tag", "branch"):
            raise SystemExit(f"{source}: no revision, tag or branch")
        key, value = next(iter(query.items()))
        # A throwaway package that names this source's packages, for `cargo vendor` to
        # write their manifests out in full. The checkout's lock keeps the versions.
        dummy = work / f"git-{index:02}"
        (dummy / "src").mkdir(parents=True)
        (dummy / "src/lib.rs").write_text("")
        wanted = {f"{package['name']}-{package['version']}": package for package in packages}
        if len(wanted) != len(packages):
            raise SystemExit(f"{source}: holds one name and version twice")
        dependencies = "".join(
            f'd{number} = {{ package = "{package["name"]}", version = "={package["version"]}", '
            f'git = "{url}", {key} = "{value}" }}\n'
            for number, package in enumerate(packages))
        (dummy / "Cargo.toml").write_text(
            '[package]\nname = "vendor-one-source"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n\n'
            f"[dependencies]\n{dependencies}{patches}")
        shutil.copyfile(manifest.parent / "Cargo.lock", dummy / "Cargo.lock")
        done = subprocess.run(
            ["cargo", "vendor", "--offline", "--versioned-dirs", "--manifest-path", str(dummy / "Cargo.toml"),
             str(dummy / "vendor")], env=env, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"{source}: cargo vendor failed:\n{done.stderr[-3000:]}")
        name = f"{index:02}-{Path(urlsplit(url).path).name.removesuffix('.git')}-{value[:10]}"
        target = out / "git" / name
        target.mkdir(parents=True)
        for entry, package in wanted.items():
            vendored = dummy / "vendor" / entry
            if not vendored.is_dir():
                raise SystemExit(f"{source}: cargo vendor left no {entry}")
            shutil.move(vendored, target / entry)
            # A git package that includes a file from elsewhere in its repository gets
            # that file from cargo's checkout (`cargo vendor` copies the package's folder only).
            checkout = package["folder"]
            extra = False
            for code in sorted((target / entry).rglob("*.rs")) if checkout else []:
                inner = code.relative_to(target / entry).parent
                text = code.read_text(errors="replace")
                for folder in INCLUDED_FROM.findall(text):
                    there = Path(os.path.normpath(checkout / inner / folder))
                    here = Path(os.path.normpath(target / entry / inner / folder))
                    if there.is_dir() and not there.is_relative_to(checkout) and here.is_relative_to(out):
                        shutil.copytree(there, here, dirs_exist_ok=True)
                for included in INCLUDED.findall(text):
                    there = Path(os.path.normpath(checkout / inner / included))
                    here = Path(os.path.normpath(target / entry / inner / included))
                    if there.is_file() and not there.is_relative_to(checkout) and here.is_relative_to(out):
                        here.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(there, here)
                        extra = extra or here.is_relative_to(target / entry)
            if extra:
                checksum_file(target / entry, None)
            counts["git"] += 1
        shutil.rmtree(dummy)
        settings.append(f'[source."{source}"]\ngit = "{url}"\n{key} = "{value}"\nreplace-with = "vendored-git-{index:02}"\n')
        settings.append(f'[source.vendored-git-{index:02}]\ndirectory = "{target}"\n')
        counts["git_sources"] += 1
    return "\n".join(settings), counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="the folder to write (must not exist)")
    parser.add_argument("--work", required=True, type=Path, help="scratch folder")
    args = parser.parse_args()
    settings, counts = vendor(args.manifest_path.resolve(), args.out.resolve(), args.work.resolve(), dict(os.environ))
    print(settings)
    print(json.dumps(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
