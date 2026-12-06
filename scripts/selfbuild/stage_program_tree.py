#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pack what native cargo needs to build a std program on SexOS into one tar file.

The archive unpacks (with `sexbuild unpack`) to:

  sexos/      a small workspace: apps/selfhello, a pruned Cargo.lock, vendor/ (every
              crates.io package of the lock, from `cargo vendor`) and
              .cargo/config.toml that replaces crates.io with vendor/, offline
  sysroot/    lib/rustlib/x86_64-sex-std: target.json, std built here from the pinned
              source with the same overlay as every std program, and sexrt.o
  tmp/ home/  the tools' scratch folder and cargo's home (home/.cargo/config.toml
              names the same sources by full path)

The target description on SexOS differs from x86_64-sex-std.json in four fields:

- the linker is `wild` (the native one);
- `dynamic-linking` with thread-locals in the global-dynamic model, which a
  procedural macro needs (rustc refuses to build one otherwise, and sex_std::dl
  refuses a shared object with static-model thread-locals). std here is built for
  that description, so one std serves programs and macros; for a program the linker
  relaxes those thread-local accesses;
- `pre-link-objects`: every executable links sexrt.o from the sysroot. That object is
  crates/sex-std and all it depends on (the program entry and the `sys_*` calls std
  makes), linked into one relocatable file. On other systems a program names sex-std
  as a dependency; a build script or a ported program does not, and on SexOS it must
  still start. Shared objects (procedural macros) do not get it: they take `sys_*`
  from the compiler that loads them.
"""

import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
TARGET = "x86_64-sex-std"
APP = "apps/selfhello"
RUNTIME = "sexrt.o"
INCLUDED = re.compile(r'include(?:_bytes|_str)?!\(\s*"([^"]+)"')


def native_target() -> dict:
    spec = json.loads((ROOT / f"{TARGET}.json").read_text())
    spec.update({"linker": "wild", "dynamic-linking": True, "tls-model": "global-dynamic"})
    spec["pre-link-objects"] = {kind: [RUNTIME] for kind in
                                ("dynamic-nopic-exe", "dynamic-pic-exe", "static-nopic-exe", "static-pic-exe")}
    return spec


def run(command: list[str], **kwargs) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def toolchain_env() -> dict:
    env = dict(os.environ)
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    env["RUSTUP_TOOLCHAIN"] = channel
    return env


def make_workspace(tree: Path) -> None:
    shutil.copytree(ROOT / "scripts/selfbuild/selfhello", tree / APP)
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
    licence = workspace["workspace"]["package"]["license"]
    (tree / "Cargo.toml").write_text(
        "# Written by scripts/selfbuild/stage_program_tree.py.\n"
        f'[workspace]\nresolver = "2"\nmembers = ["{APP}"]\n\n'
        f'[workspace.package]\nlicense = "{licence}"\n\n'
        '[profile.release]\npanic = "abort"\n'
    )
    # The checkout's lock, cut down to this workspace: the same versions as the image.
    shutil.copyfile(ROOT / "Cargo.lock", tree / "Cargo.lock")
    env = toolchain_env()
    run(["cargo", "metadata", "--format-version", "1", "--manifest-path", str(tree / "Cargo.toml")],
        env=env, stdout=subprocess.DEVNULL)
    command = ["cargo", "vendor", "--locked", "--versioned-dirs", "--manifest-path", str(tree / "Cargo.toml"),
               str(tree / "vendor")]
    print("+", " ".join(command), flush=True)
    # cargo prints the source replacements (crates.io and each git source) for the config.
    sources = subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout
    if "[source.vendored-sources]" not in sources or str(tree / "vendor") not in sources:
        raise SystemExit(f"cargo vendor printed no source replacement:\n{sources}")
    # `cargo vendor` copies a package's own folder. A git package that includes a file
    # from elsewhere in its repository gets that file from cargo's checkout.
    listing = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(tree / "Cargo.toml")],
        env=env, check=True, capture_output=True, text=True).stdout)
    for package in listing["packages"]:
        if not (package.get("source") or "").startswith("git+"):
            continue
        checkout = Path(package["manifest_path"]).parent
        vendored = tree / "vendor" / f"{package['name']}-{package['version']}"
        for source in sorted(vendored.rglob("*.rs")):
            inner = source.relative_to(vendored).parent
            for name in INCLUDED.findall(source.read_text(errors="replace")):
                wanted = Path(os.path.normpath(checkout / inner / name))
                target = Path(os.path.normpath(vendored / inner / name))
                if wanted.is_file() and not wanted.is_relative_to(checkout) and target.is_relative_to(tree):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(wanted, target)
    (tree / ".cargo").mkdir()
    (tree / ".cargo/config.toml").write_text(
        "# Written by scripts/selfbuild/stage_program_tree.py: no network, every package from vendor/.\n"
        + sources.replace(str(tree / "vendor"), "vendor")
        + "\n[net]\noffline = true\n"
    )


def make_sysroot(sysroot: Path, work: Path) -> None:
    """std for the native target description, from the pinned source and overlay."""
    specs = work / "target-spec"
    specs.mkdir()
    (specs / f"{TARGET}.json").write_text(json.dumps(native_target(), indent=2) + "\n")
    crate = work / "std-build"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "std-build"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n\n'
        '[profile.release]\npanic = "abort"\n'
    )
    (crate / "src/lib.rs").write_text("")
    env = toolchain_env()
    env["RUST_TARGET_PATH"] = str(specs)
    env["__CARGO_TESTS_ONLY_SRC_ROOT"] = subprocess.run(
        [sys.executable, str(ROOT / "scripts/sex_std_source.py")], check=True, capture_output=True, text=True
    ).stdout.strip()
    # A target found by name through RUST_TARGET_PATH needs this (the flag is not
    # part of any crate's hash).
    env["RUSTFLAGS"] = "-Zunstable-options"
    command = ["cargo", "build", "--release", "--target", TARGET,
               "-Z", "build-std=std,panic_abort,proc_macro", "-Z", "build-std-features=compiler-builtins-mem",
               "--target-dir", str(work / "std-target")]
    run(command + ["--manifest-path", str(crate / "Cargo.toml")], env=env)
    built = work / "std-target" / TARGET / "release/deps"
    std_libs = sorted(path for path in built.glob("*.rlib") if not path.name.startswith("libstd_build-"))
    libs = sysroot / "lib/rustlib" / TARGET / "lib"
    libs.mkdir(parents=True)
    # The .rmeta files beside them only serve cargo's pipelining; a library holds its own.
    for path in std_libs:
        shutil.copyfile(path, libs / path.name)
    if len(std_libs) < 15 or not list(libs.glob("libproc_macro-*.rlib")) or not list(libs.glob("libstd-*.rlib")):
        raise SystemExit(f"std build left {len(std_libs)} libraries; std or proc_macro is missing")
    (libs.parent / "target.json").write_text(json.dumps(native_target(), indent=2) + "\n")

    # The runtime: sex-std and all it reaches, built against that same std (same target
    # folder, so the std libraries are the very files above), as one relocatable object.
    runtime = work / "runtime-build"
    (runtime / "src").mkdir(parents=True)
    (runtime / "Cargo.toml").write_text(
        '[package]\nname = "runtime-build"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n\n'
        f'[dependencies]\nsex-std = {{ path = "{ROOT / "crates/sex-std"}" }}\n\n'
        '[profile.release]\npanic = "abort"\n'
    )
    (runtime / "src/lib.rs").write_text("pub use sex_std as _;\n")
    shutil.copyfile(ROOT / "Cargo.lock", runtime / "Cargo.lock")
    run(command + ["--manifest-path", str(runtime / "Cargo.toml")], env=env)
    after = sorted(path for path in built.glob("*.rlib") if not path.name.startswith("libstd_build-"))
    if not set(std_libs) <= set(after) or any(
        path.read_bytes() != (libs / path.name).read_bytes() for path in std_libs
    ):
        raise SystemExit("the runtime build rebuilt std: its libraries no longer match the sysroot's")
    parts = [path for path in after if path not in std_libs and not path.name.startswith("libruntime_build-")]
    if not any(path.name.startswith("libsex_std-") for path in parts):
        raise SystemExit("the runtime build left no sex-std library")
    objects = []
    for index, path in enumerate(parts):
        folder = work / "runtime-objects" / f"{index:03}-{path.stem}"
        folder.mkdir(parents=True)
        subprocess.run(["llvm-ar", "x", str(path)], cwd=folder, check=True)
        # Each library also holds its metadata (lib.rmeta), which is not code.
        objects += sorted(str(member) for member in folder.iterdir() if member.suffix == ".o")
    host = subprocess.run(["rustc", "-vV"], env=env, check=True, capture_output=True, text=True).stdout
    triple = re.search(r"^host: (\S+)$", host, re.M)[1]
    sysroot_host = subprocess.run(["rustc", "--print", "sysroot"], env=env, check=True, capture_output=True,
                                  text=True).stdout.strip()
    lld = Path(sysroot_host) / "lib/rustlib" / triple / "bin/rust-lld"
    response = work / "runtime-objects.rsp"
    response.write_text("\n".join(objects) + "\n")
    run([str(lld), "-flavor", "gnu", "-r", "-o", str(libs / RUNTIME), f"@{response}"])
    symbols = subprocess.run(["llvm-nm", "--defined-only", str(libs / RUNTIME)], check=True, capture_output=True,
                             text=True).stdout
    if not re.search(r"\bT _start$", symbols, re.M) or not re.search(r"\bT sys_write$", symbols, re.M):
        raise SystemExit(f"{RUNTIME} lacks the program entry or the std calls")
    print(f"{RUNTIME}: {len(parts)} libraries, {len(objects)} objects, {(libs / RUNTIME).stat().st_size} bytes")


def pack(stage: Path, out: Path) -> dict:
    files = folders = size = 0

    def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    with tarfile.open(out, "w", format=tarfile.GNU_FORMAT) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise SystemExit(f"{path}: only files and folders can be staged")
            archive.add(path, arcname=str(path.relative_to(stage)), recursive=False, filter=plain)
            if path.is_dir():
                folders += 1
            else:
                files += 1
                size += path.stat().st_size
    return {"files": files, "folders": folders, "bytes": size, "archive_bytes": out.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, type=Path, help="scratch folder (must not exist)")
    parser.add_argument("--out", required=True, type=Path, help="the tar file to write")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    stage = args.work / "stage"
    (stage / "sexos").mkdir(parents=True)
    (stage / "tmp").mkdir()
    (stage / "home").mkdir()
    make_workspace(stage / "sexos")
    make_sysroot(stage / "sysroot", args.work)
    # cargo looks for .cargo/config.toml from the folder it runs in, which on SexOS is
    # `/`, not the workspace: its home (/home/.cargo) gets the same sources by full path.
    project = (stage / "sexos/.cargo/config.toml").read_text()
    (stage / "home/.cargo").mkdir()
    (stage / "home/.cargo/config.toml").write_text(project.replace('directory = "vendor"', 'directory = "/sexos/vendor"'))
    print(json.dumps(pack(stage, args.out)))


if __name__ == "__main__":
    main()
