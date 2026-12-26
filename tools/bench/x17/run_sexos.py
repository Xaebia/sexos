#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The SexOS half of the x17 scoreboard, run on the Mac over the tether (scripts/tether_host.py
serve running, Spindle on the x17 tethered). Sends Spindle's `score`, `sweep` and `fetch`
commands, keeps every reply in OUT/sexos-replies.log, and writes OUT/sexos.json
(tools/bench/x17/scores.py sexos). Then:

  scores.py board --sexos OUT/sexos.json --record --alerts OUT/alerts.md

  run_sexos.py --image test/x17-N [--out DIR] [--read-file /data/zebra/model2.gguf]
               [--save-dir /data] [--no-wifi] [--launches 5] [--dry-run]

Wi-Fi: serves a 256 MiB file of random bytes from this Mac on port 8177 and has Spindle
fetch it into SAVE_DIR (deleted afterwards); x17_linux_bench.sh fetches the same URL.
The run takes about four minutes. Nothing on the x17 is changed except that one file.
"""
import argparse, datetime, functools, http.server, os, re, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'scripts/x17'))
sys.path.insert(0, str(ROOT / 'scripts'))
from run_checks import Tether, default_host, default_dir  # noqa: E402

PORT = 8177
BENCH_NAME = 'bench-256m.bin'


def serve(folder):
    """A plain HTTP server for the Wi-Fi file, on a thread; returns it."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(('0.0.0.0', PORT), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def bench_file(folder):
    f = folder / BENCH_NAME
    if not f.exists() or f.stat().st_size != 256 << 20:
        with f.open('wb') as out:
            for _ in range(256):
                out.write(os.urandom(1 << 20))
    return f


def mac_address(tether_dir):
    """This Mac's address on the route to the x17 (the tether's peer), so the x17 can reach
    the file server; a list of all addresses can pick a VPN or bridge the x17 cannot reach."""
    import json, socket
    try:
        peer = json.loads((Path(tether_dir) / 'state.json').read_text()).get('peer')
    except (OSError, ValueError):
        peer = None
    if peer and ':' not in peer:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((peer, 9))  # no packet is sent; this picks the outward address
            return sock.getsockname()[0]
    import tether_host
    found = [a for a in tether_host.addresses() if ':' not in a]
    return found[0] if found else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--image', required=True, help='the image the x17 runs (test/x17-N)')
    p.add_argument('--out', type=Path)
    p.add_argument('--read-file', default='/data/zebra/model2.gguf',
                   help='model Zebra loads for the program cold read (2,019,377,376 bytes; /bin/zebra must match the image)')
    p.add_argument('--disk-file', default='/data/zebra/model2.gguf', help='file for `sweep disk` (old shared-region path)')
    p.add_argument('--save-dir', default='/data')
    p.add_argument('--no-wifi', action='store_true')
    p.add_argument('--mac-ip', help='address the x17 reaches this Mac on (default: the route to the tether peer)')
    p.add_argument('--launches', type=int, default=5)
    p.add_argument('--power-seconds', type=int, default=30,
                   help='synchronized window in seconds for idle and video power sampling (default 30)')
    p.add_argument('--video-file', default=None,
                   help='optional video path on SexOS for Qupid --benchmark-loop (default: deterministic synthetic loop)')
    p.add_argument('--host', type=Path, default=None)
    p.add_argument('--dir', type=Path, default=None)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    when = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    out = a.out or Path('x17-bench') / a.image.replace('/', '-')
    out.mkdir(parents=True, exist_ok=True)
    t = Tether(a.host or default_host(), a.dir or default_dir(), dry=a.dry_run)
    if not t.connected():
        print('tether is down: start tether_host.py serve and `tether MAC` in Spindle on the x17')
        return 2
    log = (out / 'sexos-replies.log').open('w')

    def send(cmd, wait=6):
        code, reply = t.run('send', cmd, '--wait', wait, timeout=wait + 60)
        log.write(f'remote> {cmd}\n{reply}\n'); log.flush()
        print(f'{cmd}: {len(reply.splitlines())} lines')
        return reply

    send('score boot')
    send('score mem')
    send('score idle', 10)
    send('sweep sched', 15)
    send('sweep ipc', 15)
    # A program's cold read (std::fs::read -> direct reads), then the old shared-region path.
    send(f'run zebra info @{a.read_file}', 40)
    send(f'sweep disk {a.disk_file}', 120)
    send(f'sweep save {a.save_dir}', 40)
    srv = None
    if not a.no_wifi and not a.dry_run:
        mac = a.mac_ip or mac_address(a.dir or default_dir())
        if mac:
            srv = serve(bench_file(out))
            dest = f'{a.save_dir.rstrip("/")}/bench-download.bin'
            reply = send(f'fetch http://{mac}:{PORT}/{BENCH_NAME} {dest}', 10)
            end = time.time() + 300
            # Spindle prints Saved/fetch: when the download ends; keep reading the session.
            while time.time() < end and not re.search(r'Saved \d+ bytes in|fetch: (?!.*resuming)', reply):
                reply = send('echo fetch-wait', 10)
            send(f'rm {dest}')
            srv.shutdown()
        else:
            log.write('[note] no LAN address for the Wi-Fi file\n')
    for _ in range(a.launches):
        send('score launch jot [jot.ready]', 20)
        wins = send('silk windows', 6)
        frame = next((m[1] for line in wins.splitlines() if 'jot' in line.lower()
                      for m in [re.search(r'frame=(\d+)', line)] if m), None)
        if frame:
            send(f'silk close {frame}', 6)
        time.sleep(2)
    send('hw display.frame.meter', 8)
    send('score idle', 10)
    send('score mem')
    send(f'score power {a.power_seconds}', a.power_seconds + 15)
    qupid_cmd = f'run qupid --benchmark-loop {a.power_seconds + 10}'
    if a.video_file:
        qupid_cmd += f' @{a.video_file.lstrip("@")}'
    send(qupid_cmd, 6)
    if not a.dry_run:
        time.sleep(2)
    send(f'score power video {a.power_seconds}', a.power_seconds + 15)
    log.close()
    j = subprocess.run([sys.executable, str(HERE / 'scores.py'), 'sexos', str(out / 'sexos-replies.log'),
                        '--when', when, '--image', a.image], capture_output=True, text=True, check=True).stdout
    (out / 'sexos.json').write_text(j)
    print(f'wrote {out / "sexos.json"}\nnext: python3 {HERE / "scores.py"} board --sexos {out / "sexos.json"} '
          f'--record --alerts {out / "alerts.md"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
