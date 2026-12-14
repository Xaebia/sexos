#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# The Linux half of the x17 scoreboard (docs/perf/X17_BENCH.md). Run on the x17 itself,
# booted into a live Linux from Ventoy (Void or Artix; any glibc or musl distro works),
# logged in to its desktop, after two idle minutes. Needs only bash, coreutils and
# curl or wget; no Python, no systemd, no compiler (the static `micro` sits beside it).
# It only reads disks and writes into SAVE_DIR and its log; nothing else changes.
#
#   sudo -E BENCH_FILE=/mnt/x/big.bin BENCH_URL=http://MAC:8177/bench-256m.bin ./x17_linux_bench.sh
#
# BENCH_FILE  a file on the x17's NVMe the size of SexOS's model2.gguf (2,019,377,376 bytes), read cold
# BENCH_URL   the file the SexOS run fetches (run_sexos.py, or python3 -m http.server 8177 on the Mac)
# SAVE_DIR    where the small-save and download tests write (default /tmp)
# APP         the editor timed to its first window (default: the first of mousepad, kate,
#             kwrite, gnome-text-editor, gedit, xed, featherpad, leafpad that exists)
# POWER_S     seconds of battery readings for idle power (default 60; needs AC unplugged)
# OUT         the log to keep (default ./linux-x17.log); turn it into JSON on any machine with
#             python3 tools/bench/x17/scores.py linux linux-x17.log > linux-baseline.json
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$PWD/linux-x17.log}"
SAVE_DIR="${SAVE_DIR:-/tmp}"
POWER_S="${POWER_S:-60}"
: > "$OUT"
say() { echo "$*" | tee -a "$OUT"; }
user="${SUDO_USER:-$(id -un)}"
as_user() { if [[ $(id -u) == 0 && -n "${SUDO_USER:-}" ]]; then sudo -E -u "$SUDO_USER" "$@"; else "$@"; fi; }

say "[facts] kernel=$(uname -r) distro=$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-${NAME:-linux}}" | tr ' ' _)"
say "[facts] cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs | tr ' ' _)"
say "[facts] mem_total_kib=$(awk '/MemTotal/{print $2}' /proc/meminfo)"
say "[facts] when=$(date -u +%Y-%m-%d)"

micro="$here/micro"
[[ -x "$micro" ]] || { say "[note] $micro missing or not executable (chmod +x it)"; exit 1; }

# Boot, the way `score boot` does it on SexOS: the TSC counts from reset, /proc/uptime
# from the kernel's start, and the desktop session's start time is in /proc/PID/stat.
hz=$(getconf CLK_TCK)
session=""
for name in xfce4-session plasmashell startplasma-wayland kwin_wayland gnome-shell mate-session lxqt-session cinnamon-session openbox labwc sway Xorg Xwayland; do
  pid=$(pgrep -o -x "$name" 2>/dev/null) && { session="$name"; break; }
done
read -r tsc_ms up_ms < <("$micro" --only-clock | awk '/since_reset/{split($3,a,"=");split($4,b,"=");print a[2],b[2]}')
if [[ -n "$session" && -n "${tsc_ms:-}" ]]; then
  start_ticks=$(awk '{print $22}' "/proc/$pid/stat")
  session_ms=$(( start_ticks * 1000 / hz ))
  fw=$(( tsc_ms - up_ms ))
  say "[boot] firmware_ms=$fw"
  say "[boot] desktop_session=$session session_ms=$session_ms"
  say "[boot] total_ms=$(( fw + session_ms ))"
else
  say "[note] boot not measured (session=${session:-none})"
fi

# Micro numbers, measured exactly as Spindle's sweep does.
sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || say "[note] not root: the disk read may be warm"
args=(--save "$SAVE_DIR"); [[ -n "${BENCH_FILE:-}" ]] && args+=(--read "$BENCH_FILE")
# A raw device (BENCH_FILE=/dev/nvme0n1, opened read-only): read as many bytes as model2.gguf.
[[ -b "${BENCH_FILE:-}" ]] && args+=(--read-bytes "${BENCH_BYTES:-2019377376}") && say "[note] cold read from the raw device ${BENCH_FILE}, read-only"
"$micro" "${args[@]}" | tee -a "$OUT"

# Wi-Fi: the same file the SexOS run downloads, written to disk the same way.
if [[ -n "${BENCH_URL:-}" ]]; then
  dest="$SAVE_DIR/bench-download.bin"; t0=$(date +%s%N)
  if command -v curl >/dev/null; then curl -sf -o "$dest" "$BENCH_URL"; else wget -q -O "$dest" "$BENCH_URL"; fi
  sync; t1=$(date +%s%N)
  say "[wifi] bytes=$(stat -c %s "$dest" 2>/dev/null || echo 0) ms=$(( (t1-t0)/1000000 ))"
  rm -f "$dest"
  (iw dev 2>/dev/null | awk '/ssid|channel/') | sed 's/^/[wifi.link] /' | tee -a "$OUT"
fi

# App launch: the desktop's text editor to its first window (SexOS: Jot).
if [[ -z "${APP:-}" ]]; then
  for e in mousepad kate kwrite gnome-text-editor gedit xed featherpad leafpad; do command -v "$e" >/dev/null && { APP="$e"; break; }; done
fi
if [[ -n "${APP:-}" ]]; then
  [[ "$APP" == gnome-text-editor ]] && APP="gnome-text-editor --standalone"
  as_user env DISPLAY="${DISPLAY:-:0}" ${WAYLAND_DISPLAY:+WAYLAND_DISPLAY=$WAYLAND_DISPLAY} XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u "$user")}" \
    bash "$here/first_frame.sh" 5 $APP | tee -a "$OUT"
else
  say "[note] no text editor found for the launch test"
fi

# Idle: memory in use and how idle the cores are, after the launches settle.
sleep 20
say "[mem] used_mib=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1024)}' /proc/meminfo)"
read -r _ u1 n1 s1 i1 w1 q1 sq1 st1 _ < /proc/stat; sleep 2
read -r _ u2 n2 s2 i2 w2 q2 sq2 st2 _ < /proc/stat
busy=$(( (u2-u1)+(n2-n1)+(s2-s1)+(q2-q1)+(sq2-sq1)+(st2-st1) )); idle=$(( (i2-i1)+(w2-w1) ))
say "[idle] pct_x10=$(( idle*1000/(busy+idle) ))"
intr1=$(awk '/^intr/{print $2}' /proc/stat); sleep 2; intr2=$(awk '/^intr/{print $2}' /proc/stat)
say "[idle] wakeups_per_s=$(( (intr2-intr1)/2 ))"

# Idle power: the battery's own draw, the same reading SexOS's `score power` uses.
bat="$(ls -d /sys/class/power_supply/BAT* 2>/dev/null | head -1)"
if [[ -n "$bat" && "$(cat "$bat/status" 2>/dev/null)" == "Discharging" ]]; then
  sum=0; n=0
  for _ in $(seq 1 $((POWER_S/5))); do
    if [[ -r "$bat/power_now" ]]; then uw=$(cat "$bat/power_now")
    else uw=$(( $(cat "$bat/current_now") * $(cat "$bat/voltage_now") / 1000000 )); fi
    sum=$((sum+uw)); n=$((n+1)); sleep 5
  done
  say "[power] mw=$(( sum/n/1000 )) samples=$n brightness=$(cat /sys/class/backlight/*/brightness 2>/dev/null | head -1)"
else
  say "[power] skipped (on AC: unplug for the idle power reading)"
fi
say "[done] log in $OUT"
