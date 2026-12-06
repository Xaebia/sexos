#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# The Linux half of the x17 scoreboard (docs/perf/X17_BENCH.md). Run on the x17 itself,
# booted into a live Linux (Ventoy), logged in to the desktop, after it has sat idle for
# two minutes. It only reads disks and writes into SAVE_DIR and OUT; nothing else changes.
#
#   sudo BENCH_FILE=/media/.../big.bin BENCH_URL=http://MAC:8177/bench-256m.bin \
#        SAVE_DIR=/tmp OUT=./linux-x17.json ./x17_linux_bench.sh
#
# BENCH_FILE  a file on the x17's NVMe the size of SexOS's model2.gguf (2,019,377,376 bytes), read cold
# BENCH_URL   the same file the SexOS run fetches (run_sexos.py serves it from the Mac)
# SAVE_DIR    where the small-save test writes (default /tmp; a folder on the NVMe is fairer)
# APP         the editor timed to its first frame (default gnome-text-editor --standalone)
# POWER_S     seconds of battery readings for idle power (default 60; needs AC unplugged)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$here/linux-x17.json}"
SAVE_DIR="${SAVE_DIR:-/tmp}"
POWER_S="${POWER_S:-60}"
APP="${APP:-gnome-text-editor --standalone}"
log="$(mktemp)"; trap 'rm -f "$log"' EXIT
say() { echo "$*" | tee -a "$log"; }

say "[facts] kernel=$(uname -r) distro=$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME// /_}")"
say "[facts] cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs | tr ' ' _)"
say "[facts] mem_total_kib=$(awk '/MemTotal/{print $2}' /proc/meminfo)"

# Boot: power-on to the graphical target, as systemd counts it (firmware + loader +
# kernel + initrd + userspace). SexOS: power-on to the first desktop frame, by the TSC.
if command -v systemd-analyze >/dev/null; then
  line="$(systemd-analyze time 2>/dev/null | head -1)"
  say "[boot.raw] $line"
  to_ms() { # "1min 2.345s" / "812ms" / "3.2s" -> ms
    python3 -c 'import re,sys
t=sys.argv[1];ms=0
for v,u in re.findall(r"([\d.]+)(min|ms|s)",t): ms+=float(v)*{"min":60000,"s":1000,"ms":1}[u]
print(round(ms))' "$1"; }
  for part in firmware loader kernel initrd userspace; do
    v="$(echo "$line" | grep -oE "[0-9.]+(min [0-9.]+)?m?s \($part\)" | sed "s/ ($part)//")"
    [[ -n "$v" ]] && say "[boot] ${part}_ms=$(to_ms "$v")"
  done
  g="$(systemd-analyze time 2>/dev/null | grep -oE 'graphical.target reached after .*in userspace' | sed 's/graphical.target reached after //; s/ in userspace//')"
  [[ -n "$g" ]] && say "[boot] graphical_after_kernel_ms=$(to_ms "$g")"
  total="$(echo "$line" | grep -oE '= .*' | sed 's/= //')"
  [[ -n "$total" ]] && say "[boot] total_ms=$(to_ms "$total")"
fi

# Micro numbers, measured exactly as Spindle's sweep does.
micro="$here/micro"   # prebuilt static binary beside this script (live images rarely carry gcc)
if command -v gcc >/dev/null && gcc -O2 -static -pthread -o /tmp/x17-micro "$here/micro.c" 2>/dev/null; then micro=/tmp/x17-micro; fi
sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || say "[note] not root: disk read may be warm"
args=(--save "$SAVE_DIR"); [[ -n "${BENCH_FILE:-}" ]] && args+=(--read "$BENCH_FILE")
if [[ -x "$micro" ]]; then "$micro" "${args[@]}" | tee -a "$log"; else say "[note] no micro binary and no gcc"; fi

# Wi-Fi: the same file the SexOS run downloads, written to disk the same way.
if [[ -n "${BENCH_URL:-}" ]]; then
  dest="$SAVE_DIR/bench-download.bin"
  r="$(curl -s -o "$dest" -w '%{size_download} %{time_total}' "$BENCH_URL")" && sync
  set -- $r; say "[wifi] bytes=$1 ms=$(python3 -c "print(round(float('$2')*1000))")"
  rm -f "$dest"
  iw dev 2>/dev/null | awk '/channel|ssid/' | sed 's/^/[wifi.link] /' | tee -a "$log"
fi

# App launch: the desktop's text editor to its first frame (SexOS: Jot).
if [[ -n "${SUDO_USER:-}" ]]; then
  uid="$(id -u "$SUDO_USER")"
  sudo -u "$SUDO_USER" XDG_RUNTIME_DIR="/run/user/$uid" WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}" \
    python3 "$here/first_frame.py" --name editor -- $APP | tee -a "$log"
else
  python3 "$here/first_frame.py" --name editor -- $APP | tee -a "$log"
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

python3 "$here/../scores.py" linux "$log" --when "$(date -u +%Y-%m-%d)" > "$OUT" && echo "wrote $OUT"
