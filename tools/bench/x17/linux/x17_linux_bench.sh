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
# POWER_S       seconds of battery/RAPL readings for idle power (default 60; battery needs AC unplugged)
# VIDEO_POWER_S seconds of battery/RAPL readings for video playback power (default $POWER_S)
# VIDEO_FILE    video file for playback power (default: deterministic 1280x720@30fps synthetic stream)
# OUT           the log to keep (default ./linux-x17.log); turn it into JSON on any machine with
#               python3 tools/bench/x17/scores.py linux linux-x17.log > linux-baseline.json
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$PWD/linux-x17.log}"
SAVE_DIR="${SAVE_DIR:-/tmp}"
POWER_S="${POWER_S:-60}"
VIDEO_POWER_S="${VIDEO_POWER_S:-$POWER_S}"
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

# Idle & video playback power: battery draw + Intel RAPL pkg energy over matched windows.
rapl_uj() {
  local f="/sys/class/powercap/intel-rapl:0/energy_uj"
  [[ -r "$f" ]] && cat "$f" 2>/dev/null || true
}
rapl_mw_delta() {
  local u0="$1" u1="$2" ms="$3" maxf="/sys/class/powercap/intel-rapl:0/max_energy_range_uj"
  [[ -n "$u0" && -n "$u1" && "$ms" -gt 0 ]] || return 1
  local diff=$(( u1 - u0 ))
  if [[ "$diff" -lt 0 && -r "$maxf" ]]; then
    diff=$(( $(cat "$maxf" 2>/dev/null || echo 0) - u0 + u1 ))
  fi
  [[ "$diff" -ge 0 ]] || return 1
  echo $(( diff / ms ))
}
sample_battery_window() {
  local secs="$1" bat="$2" sum=0 n=0 uw=0
  local rounds=$(( secs / 5 ))
  (( rounds < 1 )) && rounds=1
  for _ in $(seq 1 "$rounds"); do
    if [[ -n "$bat" && "$(cat "$bat/status" 2>/dev/null)" == "Discharging" ]]; then
      if [[ -r "$bat/power_now" ]]; then uw=$(cat "$bat/power_now")
      else uw=$(( $(cat "$bat/current_now") * $(cat "$bat/voltage_now") / 1000000 )); fi
      sum=$((sum+uw)); n=$((n+1))
    fi
    sleep 5
  done
  if (( n > 0 )); then echo "$(( sum/n/1000 )) $n"; else echo "0 0"; fi
}

bat="$(ls -d /sys/class/power_supply/BAT* 2>/dev/null | head -1)"
bright="$(cat /sys/class/backlight/*/brightness 2>/dev/null | head -1 || true)"
u0=$(rapl_uj); t0=$(date +%s%3N 2>/dev/null || echo $(( $(date +%s) * 1000 )))
read -r bat_mw bat_n < <(sample_battery_window "$POWER_S" "$bat")
u1=$(rapl_uj); t1=$(date +%s%3N 2>/dev/null || echo $(( $(date +%s) * 1000 )))
rapl_idle_mw=$(rapl_mw_delta "${u0:-}" "${u1:-}" "$(( t1 - t0 ))" || echo "na")
if (( bat_n > 0 )); then
  say "[power] mw=$bat_mw samples=$bat_n brightness=${bright:-na} rapl_mw=$rapl_idle_mw"
else
  say "[power] skipped (on AC: unplug for the idle power reading) brightness=${bright:-na} rapl_mw=$rapl_idle_mw"
fi

# Video playback power: mpv (--hwdec=no) or ffplay playing deterministic video for VIDEO_POWER_S.
player=""
if command -v mpv >/dev/null; then player="mpv"
elif command -v ffplay >/dev/null; then player="ffplay"; fi
if [[ -n "$player" ]]; then
  vid="${VIDEO_FILE:-}"
  gen_vid=""
  if [[ -z "$vid" && -x "$(command -v ffmpeg 2>/dev/null || true)" ]]; then
    gen_vid="$SAVE_DIR/bench-video-soak.mp4"
    ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=1280x720:rate=30 -t 10 -c:v libx264 -pix_fmt yuv420p "$gen_vid" 2>/dev/null || gen_vid=""
    [[ -n "$gen_vid" ]] && vid="$gen_vid"
  fi
  vpid=""
  if [[ "$player" == "mpv" ]]; then
    vsrc="${vid:-av://lavfi:testsrc2=size=1280x720:rate=30}"
    as_user env DISPLAY="${DISPLAY:-:0}" ${WAYLAND_DISPLAY:+WAYLAND_DISPLAY=$WAYLAND_DISPLAY} XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u "$user")}" \
      mpv --hwdec=no --no-terminal --loop=inf --mute=yes "$vsrc" >/dev/null 2>&1 &
    vpid=$!
  else
    if [[ -n "$vid" ]]; then
      as_user env DISPLAY="${DISPLAY:-:0}" ${WAYLAND_DISPLAY:+WAYLAND_DISPLAY=$WAYLAND_DISPLAY} XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u "$user")}" \
        ffplay -nostats -loglevel quiet -an -loop 0 "$vid" >/dev/null 2>&1 &
    else
      as_user env DISPLAY="${DISPLAY:-:0}" ${WAYLAND_DISPLAY:+WAYLAND_DISPLAY=$WAYLAND_DISPLAY} XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u "$user")}" \
        ffplay -nostats -loglevel quiet -an -f lavfi -i testsrc2=size=1280x720:rate=30 >/dev/null 2>&1 &
    fi
    vpid=$!
  fi
  sleep 2
  vu0=$(rapl_uj); vt0=$(date +%s%3N 2>/dev/null || echo $(( $(date +%s) * 1000 )))
  read -r vbat_mw vbat_n < <(sample_battery_window "$VIDEO_POWER_S" "$bat")
  vu1=$(rapl_uj); vt1=$(date +%s%3N 2>/dev/null || echo $(( $(date +%s) * 1000 )))
  if [[ -n "$vpid" ]]; then kill "$vpid" 2>/dev/null || true; wait "$vpid" 2>/dev/null || true; fi
  [[ -n "$gen_vid" ]] && rm -f "$gen_vid"
  rapl_video_mw=$(rapl_mw_delta "${vu0:-}" "${vu1:-}" "$(( vt1 - vt0 ))" || echo "na")
  if (( vbat_n > 0 )); then
    say "[video_power] mw=$vbat_mw samples=$vbat_n brightness=${bright:-na} rapl_mw=$rapl_video_mw player=$player"
  else
    say "[video_power] skipped (on AC) brightness=${bright:-na} rapl_mw=$rapl_video_mw player=$player"
  fi
else
  say "[video_power] skipped (neither mpv nor ffplay installed)"
fi
say "[done] log in $OUT"
