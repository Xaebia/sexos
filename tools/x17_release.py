#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Ship one CI build to the x17 over the tether, unattended: system and apps together.

  tools/x17_release.py --run CI_RUN_ID --version N [--host 192.168.1.177] [--port 8792]
  tools/x17_release.py --image-dir lean-image/e2e3 --version N [--nvidia] [--prune-bin]

1. Downloads the run's `sexos-image` artifact and takes `iso_root/boot.img`, every program
   in `iso_root/programs/`, and (for --nvidia) the NVIDIA GSP pack `iso_root/firmware/NVGSP.PAK`.
   With --image-dir, use a locally composed directory instead (its `iso_root/` is the
   output of `scripts/lean_image.py`; no GitHub run or download is touched).
2. Signs the boot image as release N with ~/sexos-release-key/release.key and serves it.
3. Over the Spindle tether (`sexwork/tether`, tether_host.py serve must be running and the
   x17 connected): `update URL`, then `restart`; waits for the x17 to come back and for
   Files to report version N healthy.
4. Writes every program of the same build into the x17's `/bin`, replacing older copies
   (an OTA only replaces the boot slot; `/bin` copies override the program store, so a
   release that skipped this would leave stale apps). Through the Tether app's bridge
   (`tether-bridge call fs_write`) when it is connected, else Spindle's push-file (16 MiB
   at most per file).

--prune-bin (for the E3 program-store diet): after writing, delete every extra file in
the x17's /bin that is not in this image's iso_root/programs.  Requires the Tether
bridge.  The normal full-image flow must not use it.

--decline (the x17 update loop's failing half, megawave 6 round 0): after the image is in
the standby slot, `update decline` turns it down before its first start; then `restart`,
and the x17 must come back by itself on the system it ran before, data disk readable
(`[files.update.healthy] ... trial=Failed ... unchanged=1`). Implies --no-programs.
"""
import argparse, atexit, functools, hashlib, http.server, json, os, re, shutil, subprocess, sys, tarfile, tempfile, threading, time
from pathlib import Path

# SEXOS_ROOT: the x17 helper runs a copy of this file kept outside the checkout.
ROOT = Path(os.environ.get('SEXOS_ROOT') or Path(__file__).resolve().parents[1])
WORK = Path.home() / 'Projects/Sex/sexwork'
TETHER = WORK / 'tether'
BRIDGE = WORK / 'bridge/tether-bridge'
KEY = Path.home() / 'sexos-release-key/release.key'
PUSHFILE_MAX = 16 * 1024 * 1024
# Delta install: sha256 and size of every program last written to the x17's /bin.
BIN_CACHE = WORK / 'x17-auto/bin-cache.json'


def sh(*cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def tether(*args, timeout=60):
    return subprocess.run([sys.executable, str(TETHER / 'tether_host.py'), '--dir', str(TETHER / 'logs'), *args],
                          capture_output=True, text=True, timeout=timeout)


def state():
    try:
        return json.loads((TETHER / 'logs/state.json').read_text())
    except (OSError, ValueError):
        return {}


def log_text():
    c = TETHER / 'logs/current.log'
    return c.read_text(errors='replace') if c.exists() else ''


def session_name():
    """The tether session file current.log names (a reconnect starts a new one)."""
    c = TETHER / 'logs/current.log'
    try:
        return os.readlink(c)
    except OSError:
        t = TETHER / 'logs/current.txt'
        return t.read_text().strip() if t.exists() else ''


def wait_log(pattern, since, timeout):
    end = time.time() + timeout
    while time.time() < end:
        m = re.search(pattern, log_text()[since:])
        if m:
            return m
        time.sleep(2)
    return None


def bridge(method, params, timeout=900):
    r = subprocess.run([str(BRIDGE), 'call', method, json.dumps(params)], capture_output=True, text=True, timeout=timeout)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {'ok': False, 'error': r.stdout + r.stderr}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_bin_cache():
    try:
        return json.loads(BIN_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def save_bin_cache(cache):
    try:
        tmp = BIN_CACHE.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache, indent=0, sort_keys=True))
        tmp.replace(BIN_CACHE)
    except OSError as e:
        print(f'[release] bin cache not saved: {e}', flush=True)


def x17_bin_sizes():
    """Sizes of the files in the x17's /bin (one fs_list over the bridge), or None."""
    r = bridge('fs_list', {'path': '/bin'}, timeout=120)
    res = r.get('result')
    if isinstance(res, dict):
        res = res.get('entries')
    if r.get('ok') is not True or not isinstance(res, list):
        return None
    return {e.get('name'): e.get('size') for e in res if isinstance(e, dict) and not e.get('dir')}


def sweep_old_work_dirs(max_age_s=2 * 3600):
    """Remove x17-release-* temp folders left by runs that were killed (atexit never ran)."""
    for old in Path(tempfile.gettempdir()).glob('x17-release-*'):
        try:
            if old.is_dir() and time.time() - old.stat().st_mtime > max_age_s:
                shutil.rmtree(old, ignore_errors=True)
                print(f'[release] removed old work dir {old}', flush=True)
        except OSError:
            pass


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', help='GitHub Actions run id with a sexos-image artifact')
    source.add_argument('--image-dir', type=Path,
                        help='locally composed lean-image directory (contains iso_root/); skips the GitHub download')
    p.add_argument('--version', required=True, type=int)
    p.add_argument('--host', default='192.168.1.177', help="this Mac's address as the x17 sees it")
    p.add_argument('--port', type=int, default=8792)
    p.add_argument('--skip-update', action='store_true', help='only push the programs')
    p.add_argument('--decline', action='store_true',
                   help='stage the update, turn it down, restart: the x17 must come back on the previous system')
    p.add_argument('--full-programs', action='store_true',
                   help='write every program even if the x17 already has the same bytes')
    p.add_argument('--no-programs', action='store_true',
                   help="test images: leave the x17's /bin alone (only the boot slot changes)")
    p.add_argument('--nvidia', action='store_true',
                   help='afterwards put the GSP pack on the ESP (firmware nvidia), start the "SexOS with NVIDIA GPU" entry once and print its receipt')
    p.add_argument('--prune-bin', action='store_true',
                   help='after writing programs, delete other /bin files (lean E3 store diet; needs the Tether bridge)')
    a = p.parse_args()
    if a.prune_bin and (a.no_programs or a.decline):
        sys.exit('[release] --prune-bin needs the program-writing step (not --no-programs/--decline)')

    sweep_old_work_dirs()
    work = Path(tempfile.mkdtemp(prefix='x17-release-'))
    # Every exit path (a failed download, tar, signing or install too) removes the
    # ~840 MB artifact and its unpacked copy: the Mac must keep its free space.
    atexit.register(shutil.rmtree, work, True)
    print(f'[release] work dir {work}', flush=True)
    if a.run:
        sh('gh', 'run', 'download', a.run, '-R', 'Xaebia/sexos', '-n', 'sexos-image', '-D', str(work))
        members = ['iso_root/boot.img', 'iso_root/programs'] + (['iso_root/firmware/NVGSP.PAK'] if a.nvidia else [])
        sh('tar', '--zstd', '-xf', str(work / 'image.tar.zst'), '-C', str(work), *members)
        (work / 'image.tar.zst').unlink()
    else:
        src = a.image_dir.resolve()
        iso = src if (src / 'boot.img').is_file() else src / 'iso_root'
        if not (iso / 'boot.img').is_file() or not (iso / 'programs').is_dir():
            sys.exit(f'[release] --image-dir has no iso_root/boot.img + iso_root/programs: {src}')
        if a.nvidia and not (iso / 'firmware/NVGSP.PAK').is_file():
            sys.exit(f'[release] --nvidia needs firmware/NVGSP.PAK in {iso}')
        os.symlink(iso, work / 'iso_root')
        print(f'[release] using local composed image {iso}', flush=True)
    image = work / 'iso_root/boot.img'
    ota = work / 'ota'
    ota.mkdir()
    sh('cargo', 'run', '-q', '--release', '--manifest-path', str(ROOT / 'tools/sexos-release/Cargo.toml'), '--',
       'sign', str(KEY), str(a.version), str(image), str(ota))
    shutil.copyfile(image, ota / 'sexos-boot.img')
    if a.nvidia:
        shutil.copyfile(work / 'iso_root/firmware/NVGSP.PAK', ota / 'NVGSP.PAK')
    print('[release] ' + (ota / 'sexos-update.txt').read_text().replace('\n', ' '), flush=True)

    server = None
    if not a.skip_update or a.nvidia:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ota))
        server = http.server.ThreadingHTTPServer(('0.0.0.0', a.port), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    if not a.skip_update:
        if not state().get('connected'):
            sys.exit('[release] the x17 is not on the Spindle tether (tether HOST in Spindle)')
        since = len(log_text())
        tether('send', f'update http://{a.host}:{a.port}/')
        m = wait_log(r'Version \d+ is in system slot \w|Not updated[^\n]*|update: [^\n]*|Up to date[^\n]*', since, 1800)
        if not m or 'is in system slot' not in m[0]:
            sys.exit(f'[release] update failed: {m[0] if m else "no answer in 30 minutes"}')
        print(f'[release] {m[0]}', flush=True)
        if a.decline:
            decline_and_come_back(a)
            finish(a, server, work)
            return
        since = len(log_text())
        tether('send', 'restart')
        print('[release] restarting; waiting for the x17 to come back on the tether', flush=True)
        end = time.time() + 900
        while time.time() < end and not re.search(rf'\[files\.update\.healthy\] slot=\w trial=None version={a.version} ', log_text()):
            time.sleep(5)
        if not re.search(rf'\[files\.update\.healthy\] slot=\w trial=None version={a.version} ', log_text()):
            sys.exit('[release] version did not come up healthy within 15 minutes; the next start falls back by itself')
        print(f'[release] version {a.version} is running and accepted', flush=True)

    if a.no_programs or a.decline:
        print('[release] done: boot slot only (--no-programs)', flush=True)
        finish(a, server, work)
        return
    programs = sorted((work / 'iso_root/programs').iterdir())
    use_bridge = BRIDGE.exists() and bridge('status', {}).get('result', {}).get('connected')
    # Skip a program whose bytes match what this Mac last wrote there AND whose size on the
    # x17 still matches (anything else, or no listing, writes it again). --full-programs
    # writes everything.
    cache = {} if a.full_programs else load_bin_cache()
    sizes = x17_bin_sizes() if use_bridge and cache else None
    print(f'[release] writing {len(programs)} programs to /bin via {"the Tether bridge" if use_bridge else "Spindle push-file"}'
          + (' (unchanged ones skipped)' if sizes is not None else ''), flush=True)
    failed, skipped = [], 0
    for prog in programs:
        if not prog.is_file():
            continue
        digest, size = sha256(prog), prog.stat().st_size
        known = cache.get(prog.name) or {}
        if sizes is not None and known.get('sha256') == digest and sizes.get(prog.name) == size == known.get('size'):
            skipped += 1
            continue
        if use_bridge:
            r = bridge('fs_write', {'path': f'/bin/{prog.name}', 'local_path': str(prog)})
            ok = r.get('ok') is True
        elif prog.stat().st_size <= PUSHFILE_MAX:
            r = tether('push-file', str(prog), f'/bin/{prog.name}', '--wait', '300', timeout=330)
            ok = r.returncode == 0
        else:
            ok, r = False, 'too large for push-file; open the Tether app and run again with --skip-update'
        print(f'[release]   {prog.name}: {"ok" if ok else "FAILED " + str(r)[:200]}', flush=True)
        if ok:
            cache[prog.name] = {'sha256': digest, 'size': size}
        else:
            cache.pop(prog.name, None)
            failed.append(prog.name)
    save_bin_cache(cache)
    if skipped:
        print(f'[release] {skipped} programs unchanged on the x17, not sent again', flush=True)
    if failed:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f'[release] programs not written: {", ".join(failed)}')
    if a.prune_bin:
        if not use_bridge:
            sys.exit('[release] --prune-bin requires the connected Tether bridge')
        names = {prog.name for prog in programs if prog.is_file()}
        current = x17_bin_sizes()
        if current is None:
            sys.exit('[release] --prune-bin: could not list /bin through the Tether bridge')
        extras = sorted(set(current) - names)
        for name in extras:
            r = bridge('fs_delete', {'path': f'/bin/{name}'})
            if r.get('ok') is not True:
                sys.exit(f'[release] --prune-bin: delete /bin/{name} failed: {r}')
            cache.pop(name, None)
            print(f'[release]   removed /bin/{name}', flush=True)
        after = x17_bin_sizes()
        if after is None or names - set(after):
            sys.exit(f'[release] --prune-bin: missing after prune: '
                     f'{sorted(names - set(after or {}))}')
        if set(after) != names:
            sys.exit(f'[release] --prune-bin: unexpected /bin entries remain: '
                     f'{sorted(set(after) - names)}')
        save_bin_cache(cache)
        print(f'[release] lean /bin: {len(after)} program(s), extras removed={len(extras)}', flush=True)
    print('[release] done: system and every app are from one build', flush=True)
    finish(a, server, work)


def decline_and_come_back(a):
    since = len(log_text())
    tether('send', 'update decline')
    # The command answers on Spindle's scrollback ("Declined version N: ...");
    # the serial record only appears in the tether stream when `hw` asks for it.
    m = wait_log(r'Declined version \d+:[^\n]*|\[files\.update\.declined\][^\n]*|Not declined[^\n]*', since, 120)
    if not m or ('Declined version' not in m[0] and 'ok=1' not in m[0]):
        sys.exit(f'[release] decline: {m[0] if m else "no answer to update decline"}')
    print(f'[release] {m[0]}', flush=True)
    if 'Declined version' in m[0]:
        hw_since = len(log_text())
        tether('send', 'hw files.update.declined')
        h = wait_log(r'\[files\.update\.declined\][^\n]*', hw_since, 30)
        if not h or 'ok=1' not in h[0]:
            sys.exit(f'[release] decline: {h[0] if h else "no files.update.declined record"}')
        print(f'[release] {h[0]}', flush=True)
    before = session_name()
    tether('send', 'restart')
    print('[release] declined; restarting, the x17 must come back on the previous system', flush=True)
    end = time.time() + 900
    while time.time() < end and session_name() == before:
        time.sleep(2)
    if session_name() == before:
        sys.exit('[release] decline: the x17 did not come back on the tether within 15 minutes')
    bad = rf'\[files\.update\.unreadable\][^\n]*|\[files\.update\.\w+\] slot=\w trial=\w+ version={a.version} [^\n]*'
    m = wait_log(rf'\[files\.update\.healthy\] slot=\w trial=Failed version=\d+ unchanged=1[^\n]*|{bad}', 0, max(60, end - time.time()))
    if not m or 'trial=Failed' not in m[0] or f'version={a.version} ' in m[0]:
        sys.exit(f'[release] decline: {m[0] if m else "no health line within 15 minutes"}')
    print(f'[release] back on the previous system, data disk readable: {m[0]}', flush=True)


def finish(a, server, work):
    """The NVIDIA run when asked (it still needs the server and the pack), then clean up."""
    try:
        if a.nvidia:
            nvidia_receipt(a)
    finally:
        if server:
            server.shutdown()
        shutil.rmtree(work, ignore_errors=True)


NVIDIA_DONE = r'\[nvidia\.(?:rm\.ready|rm\.failed|gsp\.failed)\][^\n]*|\[sexgpu-nv\.(?:idle|panic)\][^\n]*'


def nvidia_receipt(a):
    """The GSP pack onto the x17's EFI system partition (served by this script's HTTP server,
    still up), then one start of the NVIDIA GPU entry (Files puts the usual default back as
    it starts), then every [nvidia.*] / [sexgpu-nv.*] line of that start."""
    since = len(log_text())
    tether('send', f'fetch http://{a.host}:{a.port}/NVGSP.PAK /NVGSP.PAK')
    m = wait_log(r'Saved \d+ bytes|fetch[^\n]*(?:fail|refus|error)[^\n]*', since, 1800)
    if not m or not m[0].startswith('Saved'):
        sys.exit(f'[release] nvidia: pack download: {m[0] if m else "no answer in 30 minutes"}')
    since = len(log_text())
    tether('send', 'firmware nvidia')
    m = wait_log(r'Firmware copied to[^\n]*|Not copied[^\n]*', since, 300)
    if not m or 'Firmware copied' not in m[0]:
        sys.exit(f'[release] nvidia: {m[0] if m else "no answer to firmware nvidia"}')
    print(f'[release] {m[0]}', flush=True)
    since = len(log_text())
    tether('send', 'boot once nvidia')
    m = wait_log(r'The next start runs[^\n]*|Not changed[^\n]*', since, 120)
    if not m or 'next start runs' not in m[0]:
        sys.exit(f'[release] nvidia: {m[0] if m else "no answer to boot once"}')
    before = session_name()
    since = len(log_text())
    tether('send', 'restart')
    print('[release] nvidia: restarting into "SexOS with NVIDIA GPU"', flush=True)
    # The restart reconnects as a new tether session (tether_host.py points current.log at
    # a new file): read that one from its start, not from the old log's offset.
    end = time.time() + 900
    while time.time() < end and session_name() == before:
        time.sleep(2)
    if session_name() != before:
        since = 0
    m = wait_log(NVIDIA_DONE, since, max(60, end - time.time()))
    lines = [l for l in log_text()[since:].splitlines() if '[nvidia' in l or '[sexgpu-nv' in l or 'kind=NvidiaGpu' in l]
    for l in lines:
        print(f'[release] {l}', flush=True)
    if not m:
        sys.exit('[release] nvidia: no receipt within 15 minutes (did it start that entry? is the tether back?)')
    print(f'[release] nvidia receipt done: {m[0]}', flush=True)


if __name__ == '__main__':
    main()
