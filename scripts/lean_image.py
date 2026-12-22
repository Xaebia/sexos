#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a bootable nvk_rayquery *test* image from a finished SexOS build.

The first-class user lean edition is ``scripts/compose_edition.py lean``
(spec/editions.toml).  This overlay adds Mesa CI's nvk_sexos_rayquery_check, which the
normal build does not make and the shipped edition does not include.  It deliberately
leaves the normal build's ``iso_root`` untouched: it composes a new tree, rebuilds the
boot image from the *composed* limine.cfg, and optionally packs its own ISO.

Examples (after the normal ``scripts/entrypoint_build.sh``):

    python3 scripts/lean_image.py e1 --check /path/to/nvk_sexos_rayquery_check
    python3 scripts/lean_image.py e2e3 --check /path/to/nvk_sexos_rayquery_check

Outputs land under ``lean-image/<variant>/`` unless ``--out`` is given:
``iso_root/``, ``sexos-<variant>.iso`` and ``lean-image.json`` (the compose
manifest plus exact artifact hashes).  ``--build`` runs the sealed normal build
first; otherwise the existing build output is reused.

The one input that the tree does not build is Mesa CI's
``nvk_sexos_rayquery_check`` binary.  It is a local input so the normal build
does not acquire a dependency on a particular Mesa artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL_DIR = ROOT / "tools" / "moonshot-just-enough"
sys.path.insert(0, str(TOOL_DIR))
import compose_variant as V  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path: Path, root: Path) -> dict:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_normal(root: Path) -> None:
    """Run the sealed deterministic normal build (unmodified, no flags)."""
    subprocess.run(["bash", str(ROOT / "scripts/entrypoint_build.sh")], cwd=ROOT, check=True)


def rebuild_boot_image(out: Path) -> Path:
    """Rebuild OUT/iso_root/boot.img from the *composed* limine.cfg."""
    boot_out = out / "iso_root" / "boot.img"
    boot_out.unlink(missing_ok=True)  # never write through a hard link into the build
    subprocess.run([
        sys.executable, str(ROOT / "scripts" / "make_boot_image.py"),
        "--root", str(out / "iso_root"), "--out", str(boot_out),
    ], check=True)
    return boot_out


def pack_lean_iso(out: Path, variant: str, limine: Path) -> Path:
    iso = out / f"sexos-{variant}.iso"
    V.pack_iso(out / "iso_root", iso, limine)
    return iso


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("variant", choices=sorted(V.VARIANTS),
                    help="e1 control; e2 75-PD entry; e3 store diet; e2e3 both")
    ap.add_argument("--root", type=Path, default=ROOT / "iso_root",
                    help="a finished normal build's iso_root (default: ./iso_root)")
    ap.add_argument("--check", required=True, type=Path,
                    help="nvk_sexos_rayquery_check from Mesa CI's bin/")
    ap.add_argument("--out", type=Path,
                    help="fresh output directory (default: lean-image/<variant>)")
    ap.add_argument("--limine", type=Path, default=ROOT / "limine" / "limine",
                    help="limine executable for bios-install (default: ./limine/limine)")
    ap.add_argument("--build", action="store_true",
                    help="run scripts/entrypoint_build.sh first (takes the normal ~25 min build)")
    ap.add_argument("--no-iso", action="store_true",
                    help="compose and rebuild boot.img, but do not pack the ISO")
    ap.add_argument("--keep-program", action="append", default=[], metavar="NAME",
                    help="with e3/e2e3, also copy root/programs/NAME (e.g. tether: "
                         "without it the x17's default startup cannot reconnect after reboot)")
    a = ap.parse_args(argv)

    if a.build:
        build_normal(a.root)
    root = a.root.resolve()
    if not (root / "sexos-kernel").is_file() or not (root / "limine.cfg").is_file():
        print(f"lean-image: no finished build at {root}; run scripts/entrypoint_build.sh"
              " (or pass --build)", file=sys.stderr)
        return 2
    check = a.check.resolve()
    if not check.is_file():
        print(f"lean-image: check binary not found: {check}", file=sys.stderr)
        return 2
    out = (a.out or ROOT / "lean-image" / a.variant).resolve()
    if out.exists():
        print(f"lean-image: output already exists: {out}; choose a fresh --out", file=sys.stderr)
        return 2
    if not a.no_iso:
        limine = a.limine.resolve()
        if not limine.is_file():
            print(f"lean-image: limine binary not found: {limine}; run bootstrap_limine.sh"
                  " or pass --limine", file=sys.stderr)
            return 2
    else:
        limine = None

    # compose() writes into a fresh directory and never follows hard links back
    # into the build.  boot.img is rebuilt from the composed limine.cfg below.
    manifest = V.compose(ROOT, root, out, a.variant, check)
    if a.keep_program:
        if not manifest["e3_program_store_diet"]:
            print("lean-image: --keep-program only applies to e3/e2e3", file=sys.stderr)
            return 2
        extras = []
        for name in a.keep_program:
            if "/" in name or name in (".", ".."):
                print(f"lean-image: bad program name: {name!r}", file=sys.stderr)
                return 2
            src = root / "programs" / name
            if not src.is_file():
                print(f"lean-image: build has no programs/{name}", file=sys.stderr)
                return 2
            dst = out / "iso_root" / "programs" / name
            if not dst.exists():
                shutil.copy2(src, dst)
                extras.append(name)
        manifest["extra_programs"] = sorted(set(extras))
        prog_files = [p for p in (out / "iso_root" / "programs").iterdir() if p.is_file()]
        manifest["programs"] = len(prog_files)
        manifest["files"] = sum(1 for p in (out / "iso_root").rglob("*") if p.is_file())
        manifest["payload_bytes"] = sum(p.stat().st_size for p in (out / "iso_root").rglob("*")
                                       if p.is_file())
        (out / "variant.json").write_text(json.dumps(manifest, indent=2) + "\n")
    boot_out = rebuild_boot_image(out)
    artifacts = {"boot_img": artifact(boot_out, out)}
    if limine is not None:
        iso = pack_lean_iso(out, a.variant, limine)
        artifacts["iso"] = artifact(iso, out)

    summary = dict(manifest)
    summary["artifacts"] = artifacts
    summary["built_via_entrypoint"] = bool(a.build)
    summary["normal_build_root"] = str(root)
    (out / "lean-image.json").write_text(json.dumps(summary, indent=2) + "\n")

    n = manifest["nvidia_entry"]
    print(f"[lean-image] {a.variant}: {n['pds_spawned']}/{n['pds_full']} PDs, "
          f"{n['module_paths']} MODULE_PATHs, {n['handoff_count']} handoffs, "
          f"{manifest['files']} files, {manifest['payload_bytes']:,} payload bytes")
    print(f"[lean-image] boot image: {boot_out} ({artifacts['boot_img']['bytes']:,} B, "
          f"{artifacts['boot_img']['sha256']})")
    if "iso" in artifacts:
        print(f"[lean-image] ISO: {out / ('sexos-' + a.variant + '.iso')} "
              f"({artifacts['iso']['bytes']:,} B, {artifacts['iso']['sha256']})")
    print(f"[lean-image] manifest: {out / 'lean-image.json'}")
    print(f"[lean-image] x17: boot 'SexOS with NVIDIA GPU'; wait for [nvidia.gsp.ready] + "
          f"[nvidia.lease] wake=1 caller=50; then: run {V.CHECK_PATH}")
    print("[lean-image] pass: [nvk.rayquery] pass=1..3 wrong=0, then [nvk.rayquery] complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
