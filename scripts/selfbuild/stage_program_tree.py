#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pack what native cargo needs to build a std program on SexOS into one tar file.

The archive unpacks (with `sexbuild unpack`) to:

  sexos/      a small workspace: apps/selfhello, apps/selfasm, apps/selfstd and the path crates the
              latter names (crates/sex-std and all it reaches), a pruned Cargo.lock, vendor/ (every
              crates.io package of the lock, from `cargo vendor`) and
              .cargo/config.toml that replaces crates.io with vendor/, offline
  sysroot/    lib/rustlib/x86_64-sex-std: target.json, std built here from the pinned
              source with the same overlay as every std program, and libsexrt.a
              lib/rustlib/x86_64-sex and x86_64-sex-app: target.json, core, alloc and
              compiler_builtins for the system's own parts and no-std programs (servers/sexinput is in the workspace): cargo
              on SexOS is a stable-channel cargo, so the image build's `-Z build-std`
              is done here, once, with the same flags
  tmp/ home/  the tools' scratch folder and cargo's home (home/.cargo/config.toml
              names the same sources by full path)

The target description on SexOS differs from x86_64-sex-std.json in four fields:

- the linker is `wild` (the native one);
- `dynamic-linking` with thread-locals in the global-dynamic model, which a
  procedural macro needs (rustc refuses to build one otherwise, and sex_std::dl
  refuses a shared object with static-model thread-locals). std here is built for
  that description, so one std serves programs and macros; for a program the linker
  relaxes those thread-local accesses;
- `post-link-objects`: every executable is offered libsexrt.a from the sysroot, last
  on the linker's line. Its one member is crates/sex-std and all it depends on (the
  program entry and the `sys_*` calls std makes), linked into one relocatable file.
  A build script or a ported program names no sex-std, so the linker takes that
  member to answer `_start` and `sys_*`, and the program starts. A program that does
  name sex-std (most of this tree's own) has already answered them with the crate it
  compiled, so the linker leaves the archive alone and there is one runtime, not two.
  Shared objects (procedural macros) do not get it: they take `sys_*` from the
  compiler that loads them.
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
APPS = {"apps/selfhello": "scripts/selfbuild/selfhello", "apps/selfstd": "scripts/selfbuild/selfstd",
        "apps/selfasm": "scripts/selfbuild/selfasm"}
# Services are built for the bare target, with no std: the staged sysroot carries core
# and alloc for it, since cargo on SexOS is a stable-channel cargo with no `-Z build-std`.
BARE = "x86_64-sex"
# The no-std program target gets the same treatment, so `sexbuild stages` finds all
# three targets of the image spec in the sysroot.
BARE_TARGETS = [BARE, "x86_64-sex-app"]
SERVICES = ["servers/sexinput"]
# What the image build passes for every service (tools/sexbuild, group "servers").
SERVICE_FLAGS = ["-C", "relocation-model=pic", "-C", "link-arg=-pie"]
RUNTIME_CRATE = "crates/sex-std"
RUNTIME = "libsexrt.a"
# Names a few packages keep in code nothing calls (scripts/selfbuild/sexrt-answers):
# one archive member per group of names, each taken only while its names are unanswered.
ANSWERS = "libsexrt_answers.a"
ANSWER_CRATES = {"alloc": ("malloc", "free"), "math": ("nearbyint", "nearbyintf")}
INCLUDED = re.compile(r'include(?:_bytes|_str)?!\(\s*"([^"]+)"')


def native_target() -> dict:
    spec = json.loads((ROOT / f"{TARGET}.json").read_text())
    spec.update({"linker": "wild", "dynamic-linking": True, "tls-model": "global-dynamic"})
    spec["post-link-objects"] = {kind: [RUNTIME, ANSWERS] for kind in
                                ("dynamic-nopic-exe", "dynamic-pic-exe", "static-nopic-exe", "static-pic-exe")}
    return spec


def bare_target(name: str = BARE) -> dict:
    """The service target as the compiler on SexOS needs it: Cranelift wants an object
    format in the target name and a processor it knows."""
    spec = json.loads((ROOT / f"{name}.json").read_text())
    spec.update({"llvm-target": "x86_64-unknown-none-elf", "cpu": "x86-64", "linker": "wild"})
    return spec


def path_closure(start: Path) -> list[Path]:
    """`start` and every crate it reaches by `path =`, as checkout-relative folders."""
    seen: dict[Path, None] = {}

    def walk(folder: Path) -> None:
        folder = folder.resolve()
        if folder in seen:
            return
        seen[folder] = None
        manifest = tomllib.loads((folder / "Cargo.toml").read_text())
        tables = [manifest]
        tables += list(manifest.get("target", {}).values())
        for table in tables:
            for kind in ("dependencies", "build-dependencies", "dev-dependencies"):
                for value in table.get(kind, {}).values():
                    if isinstance(value, dict) and "path" in value:
                        walk(folder / value["path"])

    walk(start)
    return [folder.relative_to(ROOT) for folder in seen]


def tracked(folder: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", str(folder)], cwd=ROOT, check=True, capture_output=True
    ).stdout
    return [Path(name) for name in out.decode().split("\0") if name]


def run(command: list[str], **kwargs) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def toolchain_env() -> dict:
    env = dict(os.environ)
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    env["RUSTUP_TOOLCHAIN"] = channel
    return env


def make_workspace(tree: Path) -> None:
    # The crates selfstd names by path: sex-std and all it reaches in this checkout.
    crates = dict.fromkeys(path_closure(ROOT / RUNTIME_CRATE))
    for service in SERVICES:
        crates.update(dict.fromkeys(path_closure(ROOT / service)))
    for crate in crates:
        for name in tracked(crate):
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    # Files a crate includes from outside its own folder (fonts, tables).
    for source in sorted(tree.rglob("*.rs")):
        folder = (ROOT / source.relative_to(tree)).parent
        for name in INCLUDED.findall(source.read_text(errors="replace")):
            wanted = Path(os.path.normpath(folder / name))
            if wanted.is_file() and wanted.is_relative_to(ROOT):
                target = tree / wanted.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(wanted, target)
    for place, source in APPS.items():
        shutil.copytree(ROOT / source, tree / place)
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
    licence = workspace["workspace"]["package"]["license"]
    (tree / "Cargo.toml").write_text(
        "# Written by scripts/selfbuild/stage_program_tree.py.\n"
        f'[workspace]\nresolver = "2"\nmembers = [{", ".join(json.dumps(place) for place in [*APPS, *SERVICES])}]\n\n'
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
        # The compiler takes a target it finds by name in its sysroot only with this flag.
        + "".join(f"\n[target.{name}]\nrustflags = {json.dumps(['-Zunstable-options', *SERVICE_FLAGS])}\n"
                  for name in BARE_TARGETS)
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
        f'[dependencies]\nsex-std = {{ path = "{ROOT / RUNTIME_CRATE}" }}\n\n'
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
    whole = work / "sexrt.o"
    run([str(lld), "-flavor", "gnu", "-r", "-o", str(whole), f"@{response}"])
    # One member, so the linker takes the whole runtime or none of it.
    run(["llvm-ar", "rcs", str(libs / RUNTIME), str(whole)])
    symbols = subprocess.run(["llvm-nm", "--defined-only", str(whole)], check=True, capture_output=True,
                             text=True).stdout
    if not re.search(r"\bT _start$", symbols, re.M) or not re.search(r"\bT sys_write$", symbols, re.M):
        raise SystemExit(f"{RUNTIME} lacks the program entry or the std calls")
    print(f"{RUNTIME}: {len(parts)} libraries, {len(objects)} objects, {(libs / RUNTIME).stat().st_size} bytes")

    members = []
    for name, wanted in ANSWER_CRATES.items():
        run(command + ["--manifest-path", str(ROOT / "scripts/selfbuild/sexrt-answers" / name / "Cargo.toml")], env=env)
        library = sorted(built.glob(f"libsexrt_answers_{name}-*.rlib"))
        if len(library) != 1:
            raise SystemExit(f"the {name} answers left {len(library)} libraries")
        folder = work / "answers-objects" / name
        folder.mkdir(parents=True)
        subprocess.run(["llvm-ar", "x", str(library[0])], cwd=folder, check=True)
        member = work / f"sexrt_answers_{name}.o"
        run([str(lld), "-flavor", "gnu", "-r", "-o", str(member)]
            + sorted(str(found) for found in folder.iterdir() if found.suffix == ".o"))
        defined = subprocess.run(["llvm-nm", "--defined-only", "--extern-only", str(member)], check=True,
                                 capture_output=True, text=True).stdout
        if sorted(re.findall(r"\bT (\w+)$", defined, re.M)) != sorted(wanted):
            raise SystemExit(f"the {name} answers define {defined!r}, not exactly {wanted}")
        members.append(str(member))
    run(["llvm-ar", "rcs", str(libs / ANSWERS)] + members)
    print(f"{ANSWERS}: {len(members)} members, {(libs / ANSWERS).stat().st_size} bytes")


def make_bare_sysroot(sysroot: Path, work: Path) -> None:
    """core, alloc and compiler_builtins for the bare targets, built the way the image
    build builds them (same source, same flags)."""
    specs = work / "bare-spec"
    specs.mkdir()
    crate = work / "core-build"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "core-build"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n\n'
        '[profile.release]\npanic = "abort"\n'
    )
    (crate / "src/lib.rs").write_text("#![no_std]\n")
    env = toolchain_env()
    env["RUST_TARGET_PATH"] = str(specs)
    env["RUSTFLAGS"] = " ".join(["-Zunstable-options", *SERVICE_FLAGS])
    for name in BARE_TARGETS:
        (specs / f"{name}.json").write_text(json.dumps(bare_target(name), indent=2) + "\n")
        run(["cargo", "build", "--release", "--target", name,
             "-Z", "build-std=core,compiler_builtins,alloc", "-Z", "build-std-features=compiler-builtins-mem",
             "--target-dir", str(work / "core-target"), "--manifest-path", str(crate / "Cargo.toml")], env=env)
        built = sorted(path for path in (work / "core-target" / name / "release/deps").glob("*.rlib")
                       if not path.name.startswith("libcore_build-"))
        libs = sysroot / "lib/rustlib" / name / "lib"
        libs.mkdir(parents=True)
        for path in built:
            shutil.copyfile(path, libs / path.name)
        for wanted in ("core", "alloc", "compiler_builtins"):
            if not list(libs.glob(f"lib{wanted}-*.rlib")):
                raise SystemExit(f"the {name} sysroot has no {wanted}")
        (libs.parent / "target.json").write_text(json.dumps(bare_target(name), indent=2) + "\n")
        print(f"{name}: {len(built)} libraries")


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
    make_bare_sysroot(stage / "sysroot", args.work)
    # cargo looks for .cargo/config.toml from the folder it runs in, which on SexOS is
    # `/`, not the workspace: its home (/home/.cargo) gets the same sources by full path.
    project = (stage / "sexos/.cargo/config.toml").read_text()
    (stage / "home/.cargo").mkdir()
    (stage / "home/.cargo/config.toml").write_text(project.replace('directory = "vendor"', 'directory = "/sexos/vendor"'))
    print(json.dumps(pack(stage, args.out)))


if __name__ == "__main__":
    main()
