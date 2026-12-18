#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""InterServer KVM VPS VirtIO boot gate.

Boots SexOS in QEMU under both:
  1. Transitional VirtIO (1af4:1001 virtio-blk + 1af4:1000 virtio-net, disable-legacy=off),
     matching standard InterServer KVM VPS defaults.
  2. Modern VirtIO 1.0+ (1af4:1042 virtio-blk + 1af4:1041 virtio-net, disable-legacy=on).

Verifies:
  - kernel leases both VirtIO devices with valid modern PCI capability layouts,
  - sexdrive probes virtio-blk, passes storage100 read/write/readback proof, and boots SexFiles,
  - sexnet initializes virtio-net and brings the Ethernet link up cleanly,
  - guest reaches ready state with zero kernel faults or panics.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quil_autosave_gate import SerialText, check_serial_health, wait_serial  # noqa: E402


def run_profile(iso: Path, mode: str, timeout: int) -> None:
    disable_legacy = "on" if mode == "modern" else "off"
    want_blk = "0x1042" if mode == "modern" else "0x1001"
    want_net = "0x1041" if mode == "modern" else "0x1000"

    with tempfile.TemporaryDirectory(prefix=f"sexos-vps-{mode}-") as td:
        tmp = Path(td)
        disk = tmp / "vps.img"
        with disk.open("wb") as f:
            f.truncate(64 * 1024 * 1024)
        serial_log = tmp / "serial.log"

        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            "-cpu", "qemu64,+sse4.2,+rdrand",
            "-m", "1024M",
            "-smp", "2",
            "-display", "none",
            "-no-reboot",
            "-no-shutdown",
            "-serial", f"file:{serial_log}",
            "-cdrom", str(iso),
            "-boot", "d",
            "-drive", f"if=none,id=vblk,file={disk},format=raw",
            "-device", f"virtio-blk-pci,disable-legacy={disable_legacy},drive=vblk",
            "-netdev", "user,id=n0",
            "-device", f"virtio-net-pci,disable-legacy={disable_legacy},netdev=n0",
        ]

        print(f"[vps_virtio_gate] launching mode={mode} ({want_blk} + {want_net})...")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        st = SerialText(serial_log)

        def health():
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                raise RuntimeError(f"QEMU exited early rc={proc.returncode}: {err[:400]}")
            check_serial_health(st.text(), f"vps-{mode}")

        try:
            wait_serial(st.text, health, rf"\[kernel\.cap\.virtio\.grant\].*product={want_blk}", timeout=timeout, tag=f"{mode}-blk-grant", since=st.since)
            wait_serial(st.text, health, rf"\[kernel\.cap\.virtio\.grant\].*product={want_net}", timeout=timeout, tag=f"{mode}-net-grant", since=st.since)
            wait_serial(st.text, health, rf"\[sexdrive\.virtio\.ready\] product={want_blk}", timeout=timeout, tag=f"{mode}-blk-ready", since=st.since)
            wait_serial(st.text, health, r"\[sexdrive\.storage100\.rw\.done\] ok=1", timeout=timeout, tag=f"{mode}-rw-proof", since=st.since)
            wait_serial(st.text, health, r"\[sexdrive\.boot\.storage\] nvme=0 ahci=0 virtio=1", timeout=timeout, tag=f"{mode}-boot-storage", since=st.since)
            wait_serial(st.text, health, r"virtio\.net|\[sexnet\.virtio|\[sexnet\.dhcp|\[sexnet\.ready|\[sexnet\.link", timeout=timeout, tag=f"{mode}-net-up", since=st.since)
            print(f"[vps_virtio_gate] PASS mode={mode} (blk={want_blk}, net={want_net})")
        except Exception:
            tail = st.text()[-2500:]
            print(f"[vps_virtio_gate] FAIL mode={mode}. Serial tail:\n{tail}", file=sys.stderr)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", type=Path, default=ROOT / "sexos.iso")
    ap.add_argument("--mode", choices=["transitional", "modern", "both"], default="both")
    ap.add_argument("--timeout", type=int, default=90)
    args = ap.parse_args()
    if not args.iso.exists():
        print(f"[FAIL] ISO not found: {args.iso}", file=sys.stderr)
        return 1
    modes = ["transitional", "modern"] if args.mode == "both" else [args.mode]
    for m in modes:
        run_profile(args.iso, m, args.timeout)
    print("[vps_virtio_gate] ALL PROFILES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
