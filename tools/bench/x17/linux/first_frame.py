#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""App launch on Linux the way `score launch jot [jot.ready]` measures it on SexOS: from
asking for the program to its first window frame handed to the compositor. Runs the app
with WAYLAND_DEBUG=1 and stamps, as each line arrives, the first `wl_surface.commit` that
follows a buffer `attach`. Each run is killed after its first frame.

  first_frame.py [--runs 5] -- gnome-text-editor --standalone
Prints `[launch] name=... ms_x10=...` per run and `[launch] name=... median_ms_x10=...`."""
import argparse, os, re, signal, statistics, subprocess, sys, time

ATTACH = re.compile(r'wl_surface@(\d+)\.attach\(wl_buffer@')
COMMIT = re.compile(r'wl_surface@(\d+)\.commit\(\)')


def once(cmd, timeout):
    env = dict(os.environ, WAYLAND_DEBUG='1')
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                         errors='replace', start_new_session=True)
    attached, ms = set(), None
    try:
        for line in p.stderr:
            if ' -> ' not in line:
                continue  # requests the client sends are marked ' -> '
            if m := ATTACH.search(line):
                attached.add(m[1])
            elif (m := COMMIT.search(line)) and m[1] in attached:
                ms = (time.monotonic() - t0) * 1000
                break
            if time.monotonic() - t0 > timeout:
                break
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    return ms


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--runs', type=int, default=5)
    a.add_argument('--timeout', type=float, default=20)
    a.add_argument('--name', default=None)
    a.add_argument('cmd', nargs=argparse.REMAINDER)
    o = a.parse_args()
    cmd = [c for c in o.cmd if c != '--']
    if not cmd:
        sys.exit('give the app: first_frame.py -- gnome-text-editor --standalone')
    name = o.name or os.path.basename(cmd[0])
    got = []
    for _ in range(o.runs):
        ms = once(cmd, o.timeout)
        print(f'[launch] name={name} ms_x10={round(ms * 10) if ms else "timeout"}', flush=True)
        if ms:
            got.append(ms)
        time.sleep(1)
    if got:
        print(f'[launch] name={name} median_ms_x10={round(statistics.median(got) * 10)} runs={len(got)}')


if __name__ == '__main__':
    main()
