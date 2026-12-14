# Unattended x17 Linux baseline (Void live from Ventoy)

Runs `linux/x17_linux_bench.sh` on the x17 in a Void live system with no one at the
keyboard, saves the log to the Ventoy stick and reboots back to SexOS. Driven by the OTA
session over the tether. Nothing on the NVMe is written; the stick gets a `x17bench/`
folder and, for the one run, a changed `ventoy/ventoy.json` that the run puts back.

## How it works
- `ventoy.json` (temporary): boots the Void ISO by itself after 3 s, with no second menu,
  allows mounting the stick inside Linux (`VTOY_LINUX_REMOUNT`), and injects
  `x17bench-inject.tar.gz` into that ISO's initramfs.
- The injected dracut pre-pivot hook adds one runit service to the live system. The
  service mounts the stick (label `Ventoy`) and runs `x17bench/autorun.sh` as root.
- `autorun.sh` waits for the desktop (Void live logs in `anon` by itself), idles 2 min,
  runs the bench (cold read = first 2,019,377,376 bytes of `/dev/nvme0n1`, read-only),
  writes `x17bench/linux-x17.log` and `linux-x17.runlog`, restores `ventoy.json`, reboots.
  It reboots after 15 minutes whatever happens; with no stick found, after 10.
- Wi-Fi is skipped (no password on the stick), so that row stays SexOS-only unless
  `x17bench/bench.env` sets `BENCH_URL` and the live system is already online by cable.

## Steps for the OTA session (from SexOS, over the tether)
1. `ls /media/Ventoy` and pick the Void live ISO (e.g. `void-live-x86_64-...-xfce.iso`).
   If only Artix is there, stop: Artix live may not use dracut (ask this thread).
2. Copy onto the stick: this folder's `autorun.sh` and `x17bench-inject.tar.gz` to
   `/media/Ventoy/x17bench/`, and the whole `tools-x17/linux/` folder (with the static
   `micro`) to `/media/Ventoy/x17bench/linux/`.
3. Back up the stick's `ventoy/ventoy.json` to `ventoy/ventoy.json.x17-backup` (if there is
   none, create an empty `ventoy/ventoy.json.x17-none` instead), then write
   `ventoy.json.x17` from here as `ventoy/ventoy.json` with both `/ISO_NAME` replaced by
   the ISO's path on the stick (e.g. `/void-live-x86_64-20250202-xfce.iso`).
4. One-shot boot into the Ventoy stick (the boot menu entry you use for Ventoy) and Reboot.
5. Wait about 8 minutes; the x17 comes back to SexOS by itself. Then copy
   `/media/Ventoy/x17bench/linux-x17.log` and `linux-x17.runlog` to project files
   (`bench-x17/`). Check that `ventoy/ventoy.json` is back as it was.

If the x17 has not come back after 20 minutes, it needs a power-button press (it is
sitting in the Void live system or in Ventoy's menu).

## Guesses, named
- Ventoy's injection reaches a dracut initramfs and dracut runs hooks from
  `/lib/dracut/hooks/pre-pivot` there; the archive carries the hook under both `lib/` and
  `usr/lib/`. Void live images use dracut and runit.
- Void live's Xfce logs in `anon` without a password; if a login screen waits instead,
  the run sees no desktop, still runs the non-desktop parts after 3 minutes, and reboots.
