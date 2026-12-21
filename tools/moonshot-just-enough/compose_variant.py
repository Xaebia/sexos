#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
"""Cut a `nvk_rayquery` image variant out of a finished build's iso_root.

The build is untouched: this copies one iso_root (hard links where possible) into
OUT/iso_root and changes exactly what the variant names.

    e1     control: the whole image + the ray-query check in programs/  (79 PDs)
    e2     e1 and the :SexOS with NVIDIA GPU entry alone loses the four optional
           driver MODULE_PATH lines denim, cufflinks, sexuvc, saddle   (75 PDs)
    e3     e1 and programs/ holds just the check (the ~134 MB image)   (79 PDs)
    e2e3   e2 + e3                                                     (75 PDs)

The repo's own limine.cfg is NOT edited; e2's change exists only in this variant.
Host-side checks before exiting: the configured NVIDIA entry must spawn exactly the
model's full set (e1/e3: 79 PDs) or its boot-safe closure (e2/e2e3: 75 PDs), and the
predicted first-boot handoff must drop from 19 tasks to 15.

    python3 tools/moonshot-just-enough/compose_variant.py e2e3 \\
        --root iso_root --check /path/to/nvk_sexos_rayquery_check \\
        --out /tmp/just-enough-e2e3 [--copy] [--iso] [--limine limine/limine]

The check binary is the one thing not built here: it comes from Mesa CI's
`bin/nvk_sexos_rayquery_check` on vendor/mesa-25.0.3-gen (ledger 2026-12-17).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import closure as C  # noqa: E402

NVIDIA_ENTRY = "SexOS with NVIDIA GPU"
CHECK_NAME = "nvk_sexos_rayquery_check"
CHECK_PATH = f"/programs/{CHECK_NAME}"
DROPPED_MODULES = ("denim", "cufflinks", "sexuvc", "saddle")
VARIANTS = {
    "e1": {"e2": False, "e3": False, "what": "control: full boot set + the check"},
    "e2": {"e2": True, "e3": False, "what": "75-PD boot set: NVIDIA entry minus four optional drivers"},
    "e3": {"e2": False, "e3": True, "what": "79-PD boot set, programs/ = the check only"},
    "e2e3": {"e2": True, "e3": True, "what": "75-PD boot set, programs/ = the check only"},
}


def drop_nvidia_optional(cfg: str) -> tuple[str, list[str]]:
    """Remove the four optional driver MODULE_PATH lines from the NVIDIA entry only.

    Raises ValueError when the entry or one of the four lines is not there, so a
    doubled edit or a changed limine.cfg cannot pass silently.
    """
    lines = cfg.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines)
         if line.startswith(":") and line[1:].strip() == NVIDIA_ENTRY),
        None,
    )
    if start is None:
        raise ValueError(f":{NVIDIA_ENTRY} entry not found")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(":")), len(lines))
    want = {f"MODULE_PATH=boot:///servers/{n}" for n in DROPPED_MODULES}
    hit: dict[int, str] = {}
    for i in range(start + 1, end):
        s = lines[i].strip()
        if s in want:
            hit[i] = s.rsplit("/", 1)[-1]
    missing = sorted(set(DROPPED_MODULES) - set(hit.values()))
    if missing:
        raise ValueError(f"the NVIDIA entry has no MODULE_PATH line for: {missing}")
    kept = [line for i, line in enumerate(lines) if i not in hit]
    return "".join(kept), [hit[i] for i in sorted(hit)]


def _iter_files(root: Path):
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            yield Path(dirpath) / name


def _place(src: Path, dst: Path, copy: bool) -> None:
    """Hard link if we can (cheap, no extra space), else copy."""
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_iso(iso_root: Path, image: Path, limine: Path) -> None:
    """The build's own package_iso + limine_bios_install commands (sexos_build_trace.sh)."""
    subprocess.run(
        [
            "xorriso", "-as", "mkisofs", "-R", "-r", "-J",
            "-b", "boot/limine/limine-bios-cd.bin", "-no-emul-boot", "-boot-load-size", "4",
            "-boot-info-table", "--efi-boot", "boot/limine/limine-uefi-cd.bin",
            "-efi-boot-part", "--efi-boot-image", "--protective-msdos-label",
            str(iso_root), "-o", str(image),
        ],
        check=True,
    )
    subprocess.run([str(limine), "bios-install", str(image)], check=True)


def compose(
    repo: Path, root: Path, out: Path, variant: str, check: Path,
    copy: bool = False,
) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    e2, e3 = VARIANTS[variant]["e2"], VARIANTS[variant]["e3"]
    root, out, check, repo = Path(root), Path(out), Path(check), Path(repo)

    for must in ("limine.cfg", "sexos-kernel"):
        if not (root / must).is_file():
            raise ValueError(f"{root} is not a built iso_root (no {must})")
    if not (root / "servers").is_dir() or not (root / "programs").is_dir():
        raise ValueError(f"{root} has no servers/ or programs/")
    if not check.is_file():
        raise ValueError(f"check binary not found: {check}")
    if out.exists():
        raise ValueError(f"output {out} already exists; pick a fresh directory")
    model = C.Model(repo)
    if not model.pds:
        raise ValueError(f"{repo} is not a SexOS checkout")

    out.mkdir(parents=True)
    iso = out / "iso_root"
    iso.mkdir()

    # Copy every file (hard links unless --copy), skipping the two things we rewrite.
    for src in _iter_files(root):
        rel = src.relative_to(root)
        if e3 and rel.parts[0] == "programs":
            continue
        if rel == Path("limine.cfg"):
            continue  # always written fresh below (never write through a hard link)
        dst = iso / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _place(src, dst, copy)
    (iso / "programs").mkdir(exist_ok=True)

    # limine.cfg: the original text except, for e2, the four module lines in one entry.
    old_cfg = (root / "limine.cfg").read_text()
    if e2:
        new_cfg, removed = drop_nvidia_optional(old_cfg)
    else:
        new_cfg, removed = old_cfg, []
    (iso / "limine.cfg").write_text(new_cfg)

    # E1: the one added file.  Never copy2 onto a hard-linked file: unlink first.
    dst = iso / "programs" / CHECK_NAME
    if dst.exists():
        dst.unlink()
    shutil.copy2(check, dst)

    # --- host validation from the parsed source model -------------------------
    entries = C.parse_limine_cfg(new_cfg)
    if NVIDIA_ENTRY not in entries:
        raise ValueError(f"composed limine.cfg lost :{NVIDIA_ENTRY}")
    modules = entries[NVIDIA_ENTRY]["modules"]
    configured = model.boot_set_from_modules(modules)
    workload = C.nvk_rayquery_workload()
    result = C.compute_closure(model, workload)
    expected = result.boot_safe if e2 else result.full
    if configured != expected:
        raise ValueError(
            "configured PD set does not match the closure model: "
            f"{len(configured)} != {len(expected)}; diff "
            f"missing={sorted(expected - configured)} extra={sorted(configured - expected)}"
        )
    handoffs = C.expected_handoffs(model, configured)
    expected_handoffs = 15 if e2 else 19
    if len(handoffs) != expected_handoffs:
        raise ValueError(f"predicted handoff count {len(handoffs)} != {expected_handoffs}")

    files = list(_iter_files(iso))
    payload = sum(f.stat().st_size for f in files)
    program_files = sorted(p.name for p in (iso / "programs").iterdir() if p.is_file())
    image_names = model.images(configured)
    manifest = {
        "variant": variant,
        "what": VARIANTS[variant]["what"],
        "e2_drop_nvidia_optional_modules": e2,
        "e3_program_store_diet": e3,
        "base_commit": _git(repo, "rev-parse", "HEAD"),
        "source_root": str(root.resolve()),
        "iso_root": str(iso.resolve()),
        "check_binary": {"path": str(check.resolve()), "bytes": check.stat().st_size,
                         "sha256": _sha256(check)},
        "launch": f"spindle: run {CHECK_PATH}  (bare run {CHECK_NAME} is refused: 24 > NAME_BYTES=16)",
        "expected_markers": [
            "init: Ready for Scheduler.",
            "[nvidia.gsp.ready]",
            "[nvidia.lease] wake=1 caller=50",
            "[nvk.rayquery] complete",
        ],
        "nvidia_entry": {
            "module_paths": len(modules),
            "removed": removed,
            "pds_spawned": len(configured),
            "pds_full": len(result.full),
            "handoff_ids": handoffs,
            "handoff_count": len(handoffs),
            "images": len(image_names),
        },
        "files": len(files),
        "programs": len(program_files),
        "payload_bytes": payload,
    }
    (out / "variant.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("variant", choices=sorted(VARIANTS))
    ap.add_argument("--root", required=True, type=Path, help="a finished build's iso_root")
    ap.add_argument("--check", required=True, type=Path,
                    help="nvk_sexos_rayquery_check from Mesa CI's bin/")
    ap.add_argument("--out", required=True, type=Path, help="fresh output directory")
    ap.add_argument("--repo", type=Path, default=C.DEFAULT_ROOT)
    ap.add_argument("--copy", action="store_true", help="copy files instead of hard linking")
    ap.add_argument("--iso", action="store_true", help="pack OUT/sexos-<variant>.iso")
    ap.add_argument("--limine", type=Path, default=None,
                    help="the limine executable for bios-install (default <repo>/limine/limine)")
    ap.add_argument("--boot-img", action="store_true",
                    help="rebuild OUT/iso_root/boot.img with scripts/make_boot_image.py (needs mcopy)")
    ap.add_argument("--check-sha256", default=None)
    a = ap.parse_args(argv)

    if a.check_sha256 and _sha256(a.check) != a.check_sha256.lower():
        print(f"check binary sha256 mismatch: {a.check}", file=sys.stderr)
        return 2

    m = compose(a.repo, a.root, a.out, a.variant, a.check, copy=a.copy)
    if a.boot_img:
        # never write through the hard link back into the build's boot.img
        (a.out / "iso_root/boot.img").unlink(missing_ok=True)
        subprocess.run([sys.executable, str(a.repo / "scripts/make_boot_image.py"),
                        "--root", str(a.out / "iso_root"), "--out",
                        str(a.out / "iso_root/boot.img")], check=True)
    if a.iso:
        limine = a.limine or (a.repo / "limine/limine")
        pack_iso(a.out / "iso_root", a.out / f"sexos-{a.variant}.iso", limine)

    n = m["nvidia_entry"]
    print(f"variant {a.variant}: {m['what']}")
    print(f"  iso_root: {m['iso_root']}   ({m['files']} files, {m['payload_bytes']:,} bytes)")
    print(f"  NVIDIA entry: {n['module_paths']} MODULE_PATHs, removed={n['removed'] or '-'}")
    print(f"  PDs spawned: {n['pds_spawned']}/{n['pds_full']}   "
          f"handoff predictions: {n['handoff_count']} -> {n['handoff_ids']}")
    print(f"  boot images: {n['images']}; programs/: {m['programs']} file(s)")
    print(f"  x17: boot 'SexOS with NVIDIA GPU'; wait for [nvidia.gsp.ready] + "
          f"[nvidia.lease] wake=1 caller=50; then: run {CHECK_PATH}")
    print("  pass: [nvk.rayquery] pass=1..3 wrong=0, then [nvk.rayquery] complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
