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
     A kit request {"run": RUN, "kit": true} instead downloads that CI run's artifact
     "x17-selfbuild-kit" (rustc, cargo, clang, wild, sexbuild, stage.tar) and writes it to
     the x17 through the Tether app's bridge (`tether-bridge call fs_write`, as
     tools/x17_release.py does for large programs), to the fixed paths in KIT_FILES.
     A soak request {"run": RUN, "version": V, "soak": true, "count": 10} runs
     tools/x17/update_soak.py: that build signed as V..V+count-1, installed one after
     another, then `update rollback` (megawave 6 P14 proof); report in soak-V.json.
     An update loop {"ota_loop": 20, "run": RUN, "version": V} (megawave 6 round 0, PR 1593)
     waits for that run, then installs its image 20 times as versions V, V+1, ...: even
     cycles start it and wait for it to be accepted, odd cycles stage it, turn it down
     (`update decline`) and Reboot, and the x17 must come back by itself on the system
     before, data disk readable. It stops at the first cycle that does not come back (a
     stranded x17 needs Andreas at the machine). Table in done/NAME/results.md.
     A models request {"models": true} writes every *.gguf in ~/Projects/Sex/models to the
     x17's /models/ the same way (for Zebra's GPU checks).
     A stage request NAME.json = {"stage": true} writes every file under
     sexwork/x17-auto/stage/NAME/{bin,data,models}/ to the same path on the x17, also through
     the bridge. For test programs over tether push-file's 16 MiB limit. Links are skipped, so
     only files really placed in that folder leave the Mac.
     A power-cut request {"powercut": 100, "seed": 5} runs merged master's
     scripts/x17/powercut_loop.py for that many cycles (megawave 6 P5): the x17 is cut
     cold mid-write that many times and every committed file must read back. Its
     results.md and powercut.json go to done/NAME/ and the table to done/NAME.log.
Only numbers and booleans are read from a request; nothing in it is run as a command.

Updates: the helper runs from ~/Projects/Sex/sexwork/x17-auto/x17_auto.py. Every 10 minutes it
fetches Xaebia/sexos master and, when tools/x17/x17_auto.py there differs, copies that file over
itself and restarts. Only merged master is taken (reviewed, CI-gated, the same source as
tools/x17_release.py); files dropped next to the helper never change its code.
"""
import json, os, socket, subprocess, sys, tempfile, time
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
RELEASE = AUTO / 'x17_release.py'  # merged master's copy, see update_from_master
SOAK = AUTO / 'update_soak.py'  # the same, for soak requests
MODELS = SEX / 'models'  # GGUF files copied to the x17's /models/ by a models request
STAGE = AUTO / 'stage'  # files a stage request copies to the x17
STAGE_ROOTS = ('bin', 'data', 'models')  # top folders on the x17 a stage request may write
KIT_ARTIFACT = 'x17-selfbuild-kit'
# artifact file (inside its work folders) -> path on the x17 (Self-build thread, 12-18)
KIT_FILES = {
    'b3-kept/rustc': '/bin/rustc',
    'b3-rustc/cargo': '/bin/cargo',
    'b7-clang/clang': '/bin/clang',
    'b6-tools/wild': '/bin/wild',
    'b6-tools/sexbuild': '/bin/sexbuild',
    'b6-tools/stage.tar': '/data/sexbuild/stage.tar',
}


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
    # The release script runs from the helper's own copy of merged master's file, so fixes
    # to it reach the Mac without touching Andreas's checkout.
    rel = subprocess.run(['git', '-C', str(SEX), 'show', 'origin/master:tools/x17_release.py'], capture_output=True, timeout=30)
    if rel.returncode == 0 and rel.stdout and (not RELEASE.exists() or rel.stdout != RELEASE.read_bytes()):
        compile(rel.stdout, 'tools/x17_release.py', 'exec')
        RELEASE.with_suffix('.new').write_bytes(rel.stdout)
        RELEASE.with_suffix('.new').replace(RELEASE)
        log('x17_release.py updated from master')
    soak = subprocess.run(['git', '-C', str(SEX), 'show', 'origin/master:tools/x17/update_soak.py'], capture_output=True, timeout=30)
    if soak.returncode == 0 and soak.stdout and (not SOAK.exists() or soak.stdout != SOAK.read_bytes()):
        compile(soak.stdout, 'tools/x17/update_soak.py', 'exec')
        SOAK.with_suffix('.new').write_bytes(soak.stdout)
        SOAK.with_suffix('.new').replace(SOAK)
        log('update_soak.py updated from master')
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


CONTROL = ('127.0.0.1', 7179)  # tether-bridge's control port (one JSON line in, one out)
SLOW_BYTES_PER_S = 256 * 1024  # x17 Wi-Fi writes run ~0.7 MB/s; allow for a slow night


def bridge_write(local: Path, remote: str):
    """(ok, reply) for one file written through the bridge, judged as tools/x17_release.py does.

    The bridge gives fs_write 600 s unless the request names a longer timeout_ms, and the
    `tether-bridge call` command cannot. A model file (1-2 GB at ~0.7 MB/s) needs far
    longer, so ask the control port directly with a timeout sized to the file."""
    size = local.stat().st_size
    secs = max(600, size // SLOW_BYTES_PER_S + 120)
    req = json.dumps({'method': 'fs_write', 'caller': 'x17-auto', 'timeout_ms': secs * 1000,
                      'params': {'path': remote, 'local_path': str(local)}})
    try:
        with socket.create_connection(CONTROL, timeout=30) as s:
            s.settimeout(secs + 60)
            s.sendall(req.encode() + b'\n')
            buf = b''
            while not buf.endswith(b'\n'):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        reply = json.loads(buf.decode(errors='replace').strip().splitlines()[-1])
    except (OSError, ValueError, IndexError) as e:
        return False, f'control port: {e}'[:300]
    return reply.get('ok') is True, str(reply)[:300]


def handle_kit(req: Path, name: str, run: int):
    write_status(state='kit', request=name, run=run)
    log(f'{name}: kit from run {run}')
    rc = 0
    with open(DONE / f'{name}.log', 'w') as out, tempfile.TemporaryDirectory(dir=str(AUTO)) as tmp:
        w = subprocess.run(['gh', 'run', 'watch', str(run), '-R', 'Xaebia/sexos', '--exit-status', '-i', '30'],
                           stdout=subprocess.DEVNULL, stderr=out)
        rc = w.returncode
        if rc == 0:
            rc = subprocess.run(['gh', 'run', 'download', str(run), '-R', 'Xaebia/sexos', '-n', KIT_ARTIFACT, '-D', tmp],
                                stdout=out, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            end = time.time() + 900
            while time.time() < end and not bridge_connected():
                ensure_bridge(); time.sleep(10)
            for rel, remote in KIT_FILES.items():
                local = Path(tmp) / rel if (Path(tmp) / rel).is_file() else next(Path(tmp).rglob(Path(rel).name), None)
                if local is None:
                    out.write(f'[kit] {rel}: missing from the artifact\n'); rc = 1; continue
                ok, reply = bridge_write(local, remote)
                out.write(f'[kit] {remote} {local.stat().st_size} bytes: {"ok" if ok else reply}\n'); out.flush()
                rc = rc or (0 if ok else 1)
        out.write(f'[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


POWERCUT_FILES = ('scripts/x17/powercut_loop.py', 'scripts/x17/run_checks.py')


def handle_powercut(req: Path, name: str, cycles: int, seed: int):
    """Runs merged master's power-cut loop; keeps tether serve up while it runs (hours)."""
    write_status(state='powercut', request=name, cycles=cycles)
    log(f'{name}: power-cut loop, {cycles} cycles')
    tools, out_dir = AUTO / 'powercut-tools', DONE / name
    tools.mkdir(parents=True, exist_ok=True)
    rc = 0
    with open(DONE / f'{name}.log', 'w') as out:
        for rel in POWERCUT_FILES:
            got = subprocess.run(['git', '-C', str(SEX), 'show', f'origin/master:{rel}'], capture_output=True, timeout=30)
            if got.returncode != 0 or not got.stdout:
                out.write(f'[powercut] {rel} is not on merged master yet\n'); rc = 1
                break
            compile(got.stdout, rel, 'exec')
            (tools / Path(rel).name).write_bytes(got.stdout)
        if rc == 0:
            cmd = [sys.executable, str(tools / 'powercut_loop.py'), '--cycles', str(cycles), '--seed', str(seed),
                   '--out', str(out_dir), '--host', str(TETHER / 'tether_host.py'), '--dir', str(TETHER / 'logs')]
            out.write(f'[auto] {" ".join(cmd)}\n'); out.flush()
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(TETHER))
            while proc.poll() is None:
                ensure_tether()
                try:
                    done = json.loads((out_dir / 'powercut.json').read_text()).get('done')
                except (OSError, ValueError):
                    done = None
                write_status(state='powercut', request=name, cycles=cycles, done=done)
                time.sleep(20)
            rc = proc.returncode
        out.write(f'[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


def handle_ota_loop(req: Path, name: str, cycles: int, run: int, version: int):
    write_status(state='ota_loop', request=name, run=run, cycles=cycles)
    log(f'{name}: update loop, {cycles} cycles from run {run}, versions {version}..{version + cycles - 1}')
    out_dir = DONE / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ['| cycle | version | kind | result | seconds |', '|---|---|---|---|---|']
    release = str(RELEASE if RELEASE.exists() else SEX / 'tools/x17_release.py')
    env = {**os.environ, 'SEXOS_ROOT': str(SEX)}
    rc = 0
    with open(DONE / f'{name}.log', 'w') as out:
        w = subprocess.run(['gh', 'run', 'watch', str(run), '-R', 'Xaebia/sexos', '--exit-status', '-i', '30'],
                           stdout=subprocess.DEVNULL, stderr=out)
        if w.returncode != 0:
            out.write(f'[auto] CI run {run} did not succeed; no loop\n'); rc = w.returncode
        for i in range(cycles if rc == 0 else 0):
            v, decline = version + i, i % 2 == 1
            cmd = [sys.executable, release, '--run', str(run), '--version', str(v), '--host', mac_ip(), '--no-programs'] + (['--decline'] if decline else [])
            out.write(f'[auto] cycle {i + 1}/{cycles}: {" ".join(cmd)}\n'); out.flush()
            write_status(state='ota_loop', request=name, run=run, cycles=cycles, cycle=i + 1)
            t0 = time.time()
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(SEX), env=env)
            while proc.poll() is None:
                ensure_tether(); time.sleep(10)
            secs = int(time.time() - t0)
            rows.append(f'| {i + 1} | {v} | {"declined, back on previous" if decline else "started, accepted"} | {"pass" if proc.returncode == 0 else "FAIL"} | {secs} |')
            (out_dir / 'results.md').write_text('\n'.join(rows) + '\n')
            if proc.returncode != 0:
                out.write(f'[auto] cycle {i + 1} failed (rc={proc.returncode}); loop stopped\n'); rc = proc.returncode
                break
        passed = sum(1 for r in rows[2:] if '| pass |' in r)
        summary = f'{passed}/{cycles} cycles passed' + ('' if rc == 0 else ' (stopped at the first failure)')
        (out_dir / 'results.md').write_text(f'# x17 update loop {name}\n\nrun {run}, versions {version}..{version + cycles - 1}: {summary}\n\n' + '\n'.join(rows) + '\n')
        out.write(f'[auto] {summary}\n[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


def handle_models(req: Path, name: str):
    write_status(state='models', request=name)
    log(f'{name}: models')
    rc = 0
    with open(DONE / f'{name}.log', 'w') as out:
        end = time.time() + 900
        while time.time() < end and not bridge_connected():
            ensure_bridge(); time.sleep(10)
        for local in sorted(MODELS.glob('*.gguf')):
            ok, reply = bridge_write(local, f'/models/{local.name}')
            out.write(f'[models] /models/{local.name} {local.stat().st_size} bytes: {"ok" if ok else reply}\n'); out.flush()
            rc = rc or (0 if ok else 1)
        out.write(f'[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


def stage_files(root: Path):
    """(local, x17 path) for each plain file under root's allowed top folders; links skipped."""
    found = []
    if root.is_symlink():
        return found
    for top in STAGE_ROOTS:
        for folder, dirs, files in os.walk(root / top, followlinks=False):
            folder = Path(folder)
            if folder.is_symlink():
                dirs[:] = []
                continue
            dirs.sort()
            for f in sorted(files):
                local = folder / f
                if local.is_file() and not local.is_symlink() and not f.startswith('._') and f != '.DS_Store':
                    found.append((local, '/' + local.relative_to(root).as_posix()))
    return found


def handle_stage(req: Path, name: str):
    write_status(state='stage', request=name)
    log(f'{name}: stage')
    rc = 0
    with open(DONE / f'{name}.log', 'w') as out:
        files = stage_files(STAGE / name)
        if not files:
            out.write(f'[stage] nothing in {STAGE / name}\n')
            rc = 1
        end = time.time() + 900
        while files and time.time() < end and not bridge_connected():
            ensure_bridge(); time.sleep(10)
        for local, remote in files:
            ok, reply = bridge_write(local, remote)
            out.write(f'[stage] {remote} {local.stat().st_size} bytes: {"ok" if ok else reply}\n'); out.flush()
            rc = rc or (0 if ok else 1)
        out.write(f'[auto] exit {rc}\n')
    req.rename(DONE / req.name)
    write_status(state='idle', last=name, last_rc=rc)
    log(f'{name}: exit {rc}')


def handle(req: Path):
    name = req.stem
    try:
        d = json.loads(req.read_text())
        if 'powercut' in d:
            return handle_powercut(req, name, max(1, min(int(d['powercut']), 1000)), int(d.get('seed', 5)))
        if 'ota_loop' in d:
            return handle_ota_loop(req, name, max(1, min(int(d['ota_loop']), 100)), int(d['run']), int(d['version']))
        if d.get('kit') is True:
            return handle_kit(req, name, int(d['run']))
        if d.get('models') is True:
            return handle_models(req, name)
        if d.get('stage') is True:
            return handle_stage(req, name)
        run, version = int(d['run']), int(d['version'])
        soak = int(d['count']) if d.get('soak') is True else 0
        nvidia, no_programs = bool(d.get('nvidia', False)), bool(d.get('no_programs', False))
        skip_update = bool(d.get('skip_update', False))
    except Exception as e:  # malformed: park it with the reason
        (DONE / f'{name}.log').write_text(f'bad request: {e}\n')
        req.rename(DONE / req.name)
        return
    cmd = [sys.executable, str(RELEASE if RELEASE.exists() else SEX / 'tools/x17_release.py'), '--run', str(run), '--version', str(version),
           '--host', mac_ip()] + (['--nvidia'] if nvidia else []) + (['--no-programs'] if no_programs else []) + (['--skip-update'] if skip_update else [])
    if soak:
        # P14 proof: `count` signed updates of one build in a row, then a rollback.
        cmd = [sys.executable, str(SOAK if SOAK.exists() else SEX / 'tools/x17/update_soak.py'), '--run', str(run),
               '--first-version', str(version), '--count', str(soak), '--host', mac_ip()] + (['--no-rollback'] if d.get('no_rollback') else [])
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
            rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(SEX), env={**os.environ, 'SEXOS_ROOT': str(SEX)}).returncode
            if rc != 0 and not soak and 'programs not written' in (DONE / f'{name}.log').read_text(errors='replace'):
                # Large programs need the Tether app's bridge: wait for it (Tether autostarts
                # on the x17 since PR 1173), then write the programs again without an update.
                out.write('[auto] waiting up to 15 min for the x17 Tether app on the bridge\n'); out.flush()
                end = time.time() + 900
                while time.time() < end and not bridge_connected():
                    ensure_bridge(); time.sleep(10)
                again = [c for c in cmd if c not in ('--nvidia', '--skip-update')] + ['--skip-update'] + (['--nvidia'] if nvidia else [])
                out.write(f'[auto] {" ".join(again)}\n'); out.flush()
                rc = subprocess.run(again, stdout=out, stderr=subprocess.STDOUT, cwd=str(SEX), env={**os.environ, 'SEXOS_ROOT': str(SEX)}).returncode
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
