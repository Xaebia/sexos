#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unattended x17 installer for the Mac (runs under launchd, see install.sh).

Every 20 s:
  1. keeps `tether_host.py serve` running with logs in sexwork/tether/logs (threads read
     current.log there and queue x17 commands by appending to inbox.txt);
  2. installs each request in sexwork/x17-auto/requests/*.json, oldest first:
       {"run": 50141777770, "version": 460, "nvidia": true, "no_programs": false, "skip_update": false}
     with tools/x17_release.py (signing key stays in ~/sexos-release-key), then moves the
     request to done/ and writes done/NAME.log with the full output.
Only numbers and booleans are read from a request; nothing in it is run as a command.

Updates: the helper runs from ~/Projects/Sex/sexwork/x17-auto/x17_auto.py. Every 10 minutes it
fetches Xaebia/sexos master and, when tools/x17/x17_auto.py there differs, copies that file over
itself and restarts. Only merged master is taken (reviewed, CI-gated, the same source as
tools/x17_release.py); files dropped next to the helper never change its code.
"""
import json, os, subprocess, sys, time
from pathlib import Path

SEX = Path.home() / 'Projects/Sex'
WORK = SEX / 'sexwork'
AUTO = WORK / 'x17-auto'
REQ, DONE = AUTO / 'requests', AUTO / 'done'
TETHER = WORK / 'tether'
BRIDGE = WORK / 'bridge/tether-bridge'
BRIDGE_PORT = '7278'  # the port in the x17's /data/tether/tether.cfg since 12-14 ([tether.boot] port=7278)
BRIDGE_PIN = '482910'  # the pairing PIN the x17's Tether app already knows (Andreas: run the bridge yourself)
STATUS = AUTO / 'status.json'


def log(msg):
    print(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg, flush=True)


def write_status(**kw):
    kw['at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    STATUS.write_text(json.dumps(kw, indent=1))


def tether_serving():
    return subprocess.run(['pgrep', '-f', 'tether_host.py.*serve'], capture_output=True).returncode == 0


def ensure_tether():
    if tether_serving():
        return
    log('starting tether serve')
    out = open(AUTO / 'tether-serve.log', 'a')
    subprocess.Popen([sys.executable, str(TETHER / 'tether_host.py'), '--dir', str(TETHER / 'logs'), 'serve', '--quiet'],
                     stdout=out, stderr=out, cwd=str(TETHER), start_new_session=True)


UPDATE_EVERY = 600
UPSTREAM = 'tools/x17/x17_auto.py'


def update_from_master():
    """Replace this file with merged master's copy and restart when they differ."""
    me = Path(__file__).resolve()
    if subprocess.run(['git', '-C', str(SEX), 'fetch', '-q', 'origin', 'master'], capture_output=True, timeout=120).returncode != 0:
        return
    new = subprocess.run(['git', '-C', str(SEX), 'show', f'origin/master:{UPSTREAM}'], capture_output=True, timeout=30)
    if new.returncode != 0 or not new.stdout or new.stdout == me.read_bytes():
        return
    compile(new.stdout, UPSTREAM, 'exec')  # never swap in a file that does not parse
    tmp = me.with_suffix('.new')
    tmp.write_bytes(new.stdout)
    tmp.replace(me)
    log('updated from master; restarting')
    os.execv(sys.executable, [sys.executable, str(me)])


_last_lsof = 0.0


def ensure_bridge():
    """Keep `tether-bridge serve` up: x17_release.py writes large programs to /bin through it."""
    if not BRIDGE.exists():
        return
    if subprocess.run(['pgrep', '-f', f'tether-bridge serve --port {BRIDGE_PORT}'], capture_output=True).returncode == 0:
        return
    # Who holds the bridge ports (logged at most every 10 minutes, for the threads reading agent.log).
    global _last_lsof
    if time.time() - _last_lsof > 600:
        _last_lsof = time.time()
        r = subprocess.run(['lsof', '-nP', f'-iTCP:{BRIDGE_PORT}', '-iTCP:7179', '-sTCP:LISTEN'], capture_output=True, text=True)
        log('bridge ports held by: ' + (' | '.join(r.stdout.strip().splitlines()) or 'nobody'))
    # An older bridge on another port (7178, unused by the x17 since 12-14) holds the control
    # port 127.0.0.1:7179 that x17_release.py talks to; ours cannot start beside it.
    stale = subprocess.run(['pgrep', '-f', 'tether-bridge serve'], capture_output=True, text=True).stdout.split()
    if stale:
        log(f'stopping stale tether-bridge serve (pid {" ".join(stale)}): it holds the control port')
        subprocess.run(['pkill', '-f', 'tether-bridge serve'])
        time.sleep(2)
    log('starting tether-bridge serve')
    out = open(WORK / 'bridge/serve.log', 'a')
    subprocess.Popen([str(BRIDGE), 'serve', '--port', BRIDGE_PORT, '--pin', BRIDGE_PIN],
                     stdout=out, stderr=out, cwd=str(BRIDGE.parent), start_new_session=True)


def bridge_connected():
    try:
        r = subprocess.run([str(BRIDGE), 'call', 'status', '{}'], capture_output=True, text=True, timeout=20)
    except Exception:
        return False
    return '"connected":true' in r.stdout.replace(' ', '')


def mac_ip():
    for ifc in ('en0', 'en1'):
        r = subprocess.run(['ipconfig', 'getifaddr', ifc], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return '192.168.1.177'


def handle(req: Path):
    name = req.stem
    try:
        d = json.loads(req.read_text())
        run, version = int(d['run']), int(d['version'])
        nvidia, no_programs = bool(d.get('nvidia', False)), bool(d.get('no_programs', False))
        skip_update = bool(d.get('skip_update', False))
    except Exception as e:  # malformed: park it with the reason
        (DONE / f'{name}.log').write_text(f'bad request: {e}\n')
        req.rename(DONE / req.name)
        return
    cmd = [sys.executable, str(SEX / 'tools/x17_release.py'), '--run', str(run), '--version', str(version),
           '--host', mac_ip()] + (['--nvidia'] if nvidia else []) + (['--no-programs'] if no_programs else []) + (['--skip-update'] if skip_update else [])
    write_status(state='installing', request=name, run=run, version=version)
    log(f'{name}: waiting for run {run}')
    with open(DONE / f'{name}.log', 'w') as out:
        w = subprocess.run(['gh', 'run', 'watch', str(run), '-R', 'Xaebia/sexos', '--exit-status', '-i', '30'],
                           stdout=subprocess.DEVNULL, stderr=out)
        if w.returncode != 0:
            out.write(f'[auto] CI run {run} did not succeed (gh run watch rc={w.returncode}); not installed\n')
            rc = w.returncode
        else:
            out.write(f'[auto] {" ".join(cmd)}\n'); out.flush()
            rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(SEX)).returncode
            if rc != 0 and 'programs not written' in (DONE / f'{name}.log').read_text(errors='replace'):
                # Large programs need the Tether app's bridge: wait for it (Tether autostarts
                # on the x17 since PR 1173), then write the programs again without an update.
                out.write('[auto] waiting up to 15 min for the x17 Tether app on the bridge\n'); out.flush()
                end = time.time() + 900
                while time.time() < end and not bridge_connected():
                    ensure_bridge(); time.sleep(10)
                again = [c for c in cmd if c not in ('--nvidia', '--skip-update')] + ['--skip-update'] + (['--nvidia'] if nvidia else [])
                out.write(f'[auto] {" ".join(again)}\n'); out.flush()
                rc = subprocess.run(again, stdout=out, stderr=subprocess.STDOUT, cwd=str(SEX)).returncode
        out.write(f'[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


def main():
    for p in (REQ, DONE):
        p.mkdir(parents=True, exist_ok=True)
    write_status(state='idle')
    last_update = 0.0
    while True:
        if time.time() - last_update > UPDATE_EVERY:
            last_update = time.time()
            try:
                update_from_master()
            except Exception as e:
                log(f'update check: {e}')
        try:
            ensure_tether()
            ensure_bridge()
            for req in sorted(REQ.glob('*.json'), key=lambda p: p.stat().st_mtime):
                handle(req)
                ensure_tether()
            write_status(state='idle', tether_serve=tether_serving())
        except Exception as e:
            log(f'error: {e}')
        time.sleep(20)


if __name__ == '__main__':
    main()
