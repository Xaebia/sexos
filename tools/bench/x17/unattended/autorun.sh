#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Unattended x17 Linux baseline (on the Ventoy stick as /x17bench/autorun.sh). Started as
# root by the injected runit service: waits for the live desktop, lets it idle, runs
# x17_linux_bench.sh, writes /x17bench/linux-x17.log (+ .runlog) on the stick, puts the
# stick's ventoy.json back as it was, and reboots (the x17 then starts SexOS as usual).
# A hard limit reboots after 15 minutes whatever happens.
STICK="${1:-/mnt/x17stick}"; B="$STICK/x17bench"
exec >"$B/linux-x17.runlog" 2>&1
set -x
( sleep 900; echo "[x17bench] 15-minute limit"; sync; reboot -f ) &
restore() {
  if [ -f "$STICK/ventoy/ventoy.json.x17-backup" ]; then mv -f "$STICK/ventoy/ventoy.json.x17-backup" "$STICK/ventoy/ventoy.json"
  elif [ -f "$STICK/ventoy/ventoy.json.x17-none" ]; then rm -f "$STICK/ventoy/ventoy.json" "$STICK/ventoy/ventoy.json.x17-none"; fi
  sync
}
trap 'restore; sync; reboot -f' EXIT
# The desktop: a session process and its user (Void live logs in "anon" by itself).
for i in $(seq 1 90); do
  for name in xfce4-session plasmashell startplasma-wayland kwin_wayland mate-session lxqt-session cinnamon-session openbox; do
    pid=$(pgrep -o -x "$name") && break 2
  done
  sleep 2
done
user=$(ps -o user= -p "${pid:-1}" | xargs); [ -n "$user" ] && [ "$user" != root ] || user=anon
uid=$(id -u "$user"); env_of() { tr '\0' '\n' < "/proc/$pid/environ" | grep -m1 "^$1=" | cut -d= -f2-; }
export DISPLAY="$(env_of DISPLAY)" WAYLAND_DISPLAY="$(env_of WAYLAND_DISPLAY)" XAUTHORITY="$(env_of XAUTHORITY)"
export XDG_RUNTIME_DIR="$(env_of XDG_RUNTIME_DIR)"; [ -n "$XDG_RUNTIME_DIR" ] || XDG_RUNTIME_DIR=/run/user/$uid
[ -n "$DISPLAY" ] || DISPLAY=:0
[ -n "$WAYLAND_DISPLAY" ] || unset WAYLAND_DISPLAY
export SUDO_USER="$user"
sleep "${IDLE_S:-120}"   # as a person would: two idle minutes at the desktop first
cfg="$B/bench.env"; [ -f "$cfg" ] && . "$cfg"   # BENCH_FILE, BENCH_URL, POWER_S (optional)
export BENCH_FILE="${BENCH_FILE:-/dev/nvme0n1}" SAVE_DIR=/tmp OUT="$B/linux-x17.log" POWER_S="${POWER_S:-60}"
[ -n "${BENCH_URL:-}" ] && export BENCH_URL
cp -r "$B/linux" /tmp/x17bench-linux && chmod +x /tmp/x17bench-linux/*   # exFAT keeps no exec bit
/bin/bash /tmp/x17bench-linux/x17_linux_bench.sh
echo "[x17bench] finished"
