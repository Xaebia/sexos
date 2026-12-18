#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Megawave 6 P14 proof on the x17: N signed updates in a row, then one rollback.

  tools/x17/update_soak.py --run CI_RUN_ID --first-version V [--count 10] [--no-rollback]

One CI build's boot image, signed as releases V, V+1, ... V+count-1 (each a real signed
release: its own index and signature), each installed over the tether the way
tools/x17_release.py installs one: `update URL`, `restart`, wait for Files to report that
version healthy. Then `update rollback` (#1543) and `restart`: the x17 must come back on
the slot it ran before the last update, healthy. Programs in /bin are left alone (they do
not change between these releases).

Every step and its time goes to sexwork/x17-auto/soak-V.json and is printed; the run stops
at the first step that fails (the x17 falls back by itself if a trial fails).

Runs on the Mac next to x17_release.py (same tether, key and work folder). The x17 helper
can run it from a request: {"soak": true, "run": R, "version": V, "count": 10}.
"""
import argparse, atexit, functools, http.server, json, re, shutil, sys, tempfile, threading, time
from pathlib import Path

# tools/x17_release.py in a checkout; the helper keeps master's copy next to this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x17_release as rel  # noqa: E402

HEALTHY = r'\[files\.update\.healthy\] slot=(\w) trial=None version={v} '


def wait_healthy(version, since_session, timeout=900):
    """The healthy line for `version` in the session after a restart; returns its slot."""
    end = time.time() + timeout
    while time.time() < end:
        if rel.session_name() != since_session:
            m = re.search(HEALTHY.format(v=version), rel.log_text())
            if m:
                return m.group(1)
        time.sleep(5)
    return None


def current_slot():
    m = None
    for m in re.finditer(r'\[files\.update\.healthy\] slot=(\w) trial=\w+ version=(\d+) ', rel.log_text()):
        pass
    return (m.group(1), int(m.group(2))) if m else (None, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--first-version', required=True, type=int)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--no-rollback', action='store_true')
    p.add_argument('--host', default='192.168.1.177')
    p.add_argument('--port', type=int, default=8793)
    a = p.parse_args()

    report = {'run': a.run, 'first_version': a.first_version, 'count': a.count, 'steps': []}
    out = rel.WORK / 'x17-auto' / f'soak-{a.first_version}.json'
    out.parent.mkdir(parents=True, exist_ok=True)

    def step(name, ok, **kw):
        report['steps'].append({'step': name, 'ok': ok, 'at': time.strftime('%Y-%m-%dT%H:%M:%S'), **kw})
        out.write_text(json.dumps(report, indent=1))
        print(f'[soak] {name}: {"ok" if ok else "FAILED"} {kw}', flush=True)
        if not ok:
            report['result'] = 'fail'
            out.write_text(json.dumps(report, indent=1))
            sys.exit(f'[soak] stopped at {name}')

    if not rel.state().get('connected'):
        sys.exit('[soak] the x17 is not on the Spindle tether')
    rel.sweep_old_work_dirs()
    work = Path(tempfile.mkdtemp(prefix='x17-soak-'))
    atexit.register(shutil.rmtree, work, True)
    rel.sh('gh', 'run', 'download', a.run, '-R', 'Xaebia/sexos', '-n', 'sexos-image', '-D', str(work))
    rel.sh('tar', '--zstd', '-xf', str(work / 'image.tar.zst'), '-C', str(work), 'iso_root/boot.img')
    (work / 'image.tar.zst').unlink()
    image = work / 'iso_root/boot.img'

    slot_before_last = None
    for i in range(a.count):
        v = a.first_version + i
        ota = work / f'ota-{v}'
        ota.mkdir()
        rel.sh('cargo', 'run', '-q', '--release', '--manifest-path', str(rel.ROOT / 'tools/sexos-release/Cargo.toml'), '--',
               'sign', str(rel.KEY), str(v), str(image), str(ota))
        shutil.copyfile(image, ota / 'sexos-boot.img')
        server = http.server.ThreadingHTTPServer(('0.0.0.0', a.port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ota)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            slot_before_last, _ = current_slot()
            t0 = time.time()
            since = len(rel.log_text())
            rel.tether('send', f'update http://{a.host}:{a.port}/')
            m = rel.wait_log(r'Version \d+ is in system slot \w|Not updated[^\n]*|update: [^\n]*|Up to date[^\n]*', since, 1800)
            step(f'update {v}', bool(m and 'is in system slot' in m[0]), answer=m[0] if m else None, seconds=round(time.time() - t0))
            session = rel.session_name()
            rel.tether('send', 'restart')
            slot = wait_healthy(v, session)
            step(f'restart {v}', slot is not None, slot=slot, seconds=round(time.time() - t0))
        finally:
            server.shutdown()
            shutil.rmtree(ota, ignore_errors=True)

    if not a.no_rollback:
        last = a.first_version + a.count - 1
        t0 = time.time()
        since = len(rel.log_text())
        rel.tether('send', 'update rollback')
        m = rel.wait_log(r'Rolled back default boot to system slot \w+[^\n]*|Not rolled back[^\n]*|Usage: update[^\n]*', since, 120)
        step('rollback', bool(m and m[0].startswith('Rolled back')), answer=m[0] if m else None,
             note=None if m and not m[0].startswith('Usage') else 'this image has no `update rollback` (#1543)')
        session = rel.session_name()
        rel.tether('send', 'restart')
        end = time.time() + 900
        back = None
        while time.time() < end and back is None:
            if rel.session_name() != session:
                s, v = current_slot()
                if s and v is not None and s == slot_before_last:
                    back = (s, v)
            time.sleep(5)
        step('restart after rollback', back is not None, slot=back and back[0], version=back and back[1],
             expected_slot=slot_before_last, last_version=last, seconds=round(time.time() - t0))

    report['result'] = 'pass'
    out.write_text(json.dumps(report, indent=1))
    print(f'[soak] PASS: {a.count} updates{"" if a.no_rollback else " and a rollback"}; report {out}', flush=True)


if __name__ == '__main__':
    main()
