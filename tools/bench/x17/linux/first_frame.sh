#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# App launch on Linux the way `score launch jot [jot.ready]` measures it on SexOS: from
# starting the program to its first window. No Python needed (live images often lack it).
#   Wayland: the first wl_surface.commit after a buffer attach (WAYLAND_DEBUG=1).
#   X11:     the first change of the active window (`xprop -spy -root _NET_ACTIVE_WINDOW`).
#   first_frame.sh RUNS APP [ARGS...]  ->  [launch] name=editor ms_x10=N per run, median_ms_x10=N
set -u
runs="$1"; shift
ns() { date +%s%N; }
once_wayland() {
  local t0 line attached="" ms=""
  t0=$(ns)
  coproc APP { WAYLAND_DEBUG=1 exec "$@" 2>&1 >/dev/null; }
  local pid=$APP_PID
  while IFS= read -r -t 20 line <&"${APP[0]}"; do
    [[ "$line" == *" -> "* ]] || continue
    if [[ "$line" =~ wl_surface@([0-9]+)\.attach\(wl_buffer@ ]]; then attached+=" ${BASH_REMATCH[1]} "
    elif [[ "$line" =~ wl_surface@([0-9]+)\.commit\(\) && "$attached" == *" ${BASH_REMATCH[1]} "* ]]; then ms=$(( ($(ns)-t0)/100000 )); break; fi
  done
  kill "$pid" 2>/dev/null; sleep 0.5; kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "${ms:-timeout}"
}
once_x11() {
  local t0 line first=1 ms="" spy
  coproc SPY { exec xprop -spy -root _NET_ACTIVE_WINDOW; }
  spy=$SPY_PID
  IFS= read -r -t 5 line <&"${SPY[0]}"   # the current value, printed at once
  t0=$(ns)
  "$@" >/dev/null 2>&1 & local pid=$!
  if IFS= read -r -t 20 line <&"${SPY[0]}"; then ms=$(( ($(ns)-t0)/100000 )); fi
  kill "$spy" "$pid" 2>/dev/null; sleep 0.5; kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "${ms:-timeout}"
}
mode=x11; [[ -n "${WAYLAND_DISPLAY:-}" ]] && mode=wayland
[[ "$mode" == x11 ]] && ! command -v xprop >/dev/null && { echo "[launch] skipped: no xprop on this X11 desktop"; exit 0; }
got=()
for _ in $(seq 1 "$runs"); do
  v=$(once_$mode "$@")
  echo "[launch] name=editor app=$(basename "$1") mode=$mode ms_x10=$v"
  [[ "$v" =~ ^[0-9]+$ ]] && got+=("$v")
  sleep 1
done
if (( ${#got[@]} )); then
  median=$(printf '%s\n' "${got[@]}" | sort -n | awk '{a[NR]=$1}END{print (NR%2)?a[(NR+1)/2]:int((a[NR/2]+a[NR/2+1])/2)}')
  echo "[launch] name=editor median_ms_x10=$median runs=${#got[@]}"
fi
