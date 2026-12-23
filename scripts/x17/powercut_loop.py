#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pull the x17's power 100 times while it writes, and prove sexfs loses no committed file.

  powercut_loop.py [--cycles 100] [--seed 5] [--out DIR] [--wait-tether 300]
  powercut_loop.py --self-test

Megawave 6 lane P5 (#1557). Run it on the Mac with the x17 tethered (tether_host.py
serve running, Spindle connected), as run_checks.py is. Each cycle:

  1. waits for the x17 to come back and the tether to reconnect by itself;
  2. reads back every file committed before every earlier cut (Spindle `cat`), and
     looks in the boot log for a panic or a home that would not mount;
  3. writes `pc/c<N>.txt` and commits it (`mkdir pc/done<N>`: a folder made after a
     write commits what came before it, as scripts/powercut_gate.py relies on);
  4. starts more writes and, a random moment among them, sends `powercut yes`: the
     kernel resets the platform cold at once (SYS_POWER CUT, CF9 full reset: the PCH
     drops its sleep rails for seconds, so the SSD loses power and its write cache).
     Nothing is flushed, as when the plug is pulled with the battery out.

A committed file that does not read back, a panic, or a home that does not mount fails
the run. DIR/powercut.json is rewritten after every cycle (resume with the same --out),
and DIR/results.md is the table to post on #1557.

The QEMU version of this loop (killed QEMU, sexfs-fsck --deep after every cut) is
scripts/powercut_gate.py; this one is the same proof on the real NVMe.
"""
import argparse, json, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_checks import Tether, default_dir, default_host  # noqa: E402

BAD_BOOT = [r'(?i)kernel panic', r'KERNEL PAGE FAULT', r'\[files\.home\.mount\.failed\]', r'panicked at']


def committed_text(n):
    return f'cycle {n} kept'


def check_reply(reply, n):
    """True when `cat pc/c<n>.txt` printed the text the cycle wrote."""
    return re.search(rf'\[spindle\.fs\.cat\] {re.escape(committed_text(n))}|(^|\n){re.escape(committed_text(n))}\s*($|\n)', reply) is not None


def bad_boot(log):
    return [p for p in BAD_BOOT if re.search(p, log)]


class Loop:
    def __init__(self, t, out, cycles, seed, wait_tether, sleep=time.sleep):
        self.t, self.out, self.cycles, self.wait_tether, self.sleep = t, Path(out), cycles, wait_tether, sleep
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / 'powercut.json'
        self.state = {'cycles': cycles, 'seed': seed, 'done': 0, 'committed': [], 'cuts': [], 'lost': [], 'failures': [], 'ok': None}
        if self.state_path.exists():
            self.state.update(json.loads(self.state_path.read_text()))
            self.state['cycles'] = cycles
        self.rng = random.Random(seed * 1_000_003 + self.state['done'])

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=1))
        s = self.state
        rows = [f"| {c['cycle']} | {c['delay_s']} | {c['writes_sent']} | {c['back_s']} | {c['read_back']} |" for c in s['cuts']]
        (self.out / 'results.md').write_text(
            f"# x17 power-cut loop\n\nCycles done {s['done']} of {s['cycles']}, committed files {len(s['committed'])}, "
            f"lost {len(s['lost'])}, failures {len(s['failures'])}, result **{'pass' if s['ok'] else 'fail' if s['ok'] is False else 'running'}**.\n\n"
            "| cycle | cut after (s) | writes sent | back after (s) | committed files read back |\n|---|---|---|---|---|\n"
            + '\n'.join(rows) + '\n' + (('\n## Failures\n' + '\n'.join(f'- {f}' for f in s['failures']) + '\n') if s['failures'] else ''))

    def send(self, line, wait=6):
        code, reply = self.t.run('send', line, '--wait', wait, timeout=wait + 60)
        return reply

    def wait_back(self):
        start = time.time()
        while time.time() - start < self.wait_tether:
            if self.t.connected():
                return round(time.time() - start, 1)
            self.sleep(2)
        return None

    def fail(self, why):
        self.state['failures'].append(why)
        self.state['ok'] = False
        self.save()
        return False

    def run(self):
        while True:
            n = self.state['done']
            log_at = self.t.log_size()
            back = self.wait_back()
            if back is None:
                return self.fail(f'cycle {n}: the x17 did not reconnect within {self.wait_tether} s after the cut')
            if self.state['cuts']:
                self.state['cuts'][-1]['back_s'] = back
            self.sleep(3)
            # Spindle can drop the first command while it opens: retried.
            for _ in range(3):
                if re.search(r'status=(0|3)|kind=3', self.send('mkdir pc')):
                    break
            lost = [k for k in self.state['committed'] if not check_reply(self.send(f'cat pc/c{k}.txt', 8), k)]
            if self.state['cuts']:
                self.state['cuts'][-1]['read_back'] = f"{len(self.state['committed']) - len(lost)}/{len(self.state['committed'])}"
            boot = self.t.log_since(log_at)
            if bad_boot(boot):
                return self.fail(f'cycle {n}: boot log after the cut has {bad_boot(boot)}')
            if lost:
                self.state['lost'] += [f'c{k}.txt (cut {n - 1})' for k in lost]
                return self.fail(f'cycle {n}: committed files lost after the cut: {lost}')
            if n >= self.cycles:
                self.state['ok'] = True
                self.save()
                return True
            # Write and commit this cycle's file.
            if not re.search(r'status=0|kind=8', self.send(f'write pc/c{n}.txt {committed_text(n)}', 8)):
                return self.fail(f'cycle {n}: write pc/c{n}.txt was refused')
            self.send(f'mkdir pc/done{n}', 8)
            if not check_reply(self.send(f'cat pc/c{n}.txt', 8), n):
                return self.fail(f'cycle {n}: pc/c{n}.txt does not read back before the cut')
            self.state['committed'].append(n)
            # More writes, cut at a random moment among them.
            delay = round(self.rng.uniform(0.05, 3.0), 2)
            writes = self.rng.randint(1, 6)
            for k in range(writes):
                self.t.run('send', f'write pc/w{n}-{k}.txt filler {k} for the cut', '--wait', 0, timeout=30)
            self.sleep(delay)
            self.t.run('send', 'powercut yes', '--wait', 1, timeout=30)
            self.state['cuts'].append({'cycle': n, 'delay_s': delay, 'writes_sent': writes, 'back_s': None, 'read_back': None})
            self.state['done'] = n + 1
            self.save()
            self.sleep(10)  # the reset takes the tether down; do not count the old link as back


class FakeTether:
    """A pretend x17 for --self-test: files committed stay, a cut drops the link."""
    def __init__(self, lose=None):
        self.files, self.pending, self.up, self.log, self.lose = {}, {}, True, '', lose
    def connected(self):
        self.up = True
        return True
    def log_size(self): return len(self.log)
    def log_since(self, at): return self.log[at:]
    def run(self, *args, timeout=0):
        cmd = args[1]
        if cmd.startswith('write '):
            _, path, text = cmd.split(' ', 2)
            self.pending[path] = text
            return 0, '[spindle.fs.result] kind=8 status=0\n'
        if cmd.startswith('mkdir'):
            self.files.update(self.pending); self.pending = {}
            return 0, '[spindle.fs.result] kind=3 status=0\n'
        if cmd.startswith('cat '):
            path = cmd.split(' ', 1)[1]
            text = self.files.get(path, self.pending.get(path))
            return 0, f'[spindle.fs.cat] {text}\n' if text else '[spindle.fs.result] kind=4 status=2\n'
        if cmd == 'powercut yes':
            self.pending = {}
            if self.lose and self.lose in self.files:
                del self.files[self.lose]
            self.up = False
            return 0, ''
        return 0, ''


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        assert Loop(FakeTether(), d, 5, 1, 10, sleep=lambda s: None).run()
        s = json.loads((Path(d) / 'powercut.json').read_text())
        assert s['done'] == 5 and s['committed'] == [0, 1, 2, 3, 4] and s['ok'] and not s['lost'], s
        assert 'result **pass**' in (Path(d) / 'results.md').read_text()
    with tempfile.TemporaryDirectory() as d:
        assert not Loop(FakeTether(lose='pc/c1.txt'), d, 5, 1, 10, sleep=lambda s: None).run()
        s = json.loads((Path(d) / 'powercut.json').read_text())
        assert s['lost'] == ['c1.txt (cut 1)'] and s['ok'] is False, s
    assert bad_boot('x [files.home.mount.failed] y') and not bad_boot('[files.media.mounted] fine')
    assert check_reply('[spindle.fs.cat] cycle 7 kept\n', 7) and not check_reply('[spindle.fs.cat] cycle 17 kept\n', 7)
    print('powercut_loop self-test: ok')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cycles', type=int, default=100)
    p.add_argument('--seed', type=int, default=5)
    p.add_argument('--out', type=Path, default=Path('x17-checks/powercut'))
    p.add_argument('--wait-tether', type=int, default=300)
    p.add_argument('--host', type=Path, default=None)
    p.add_argument('--dir', type=Path, default=None)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    t = Tether(a.host or default_host(), a.dir or default_dir())
    ok = Loop(t, a.out, a.cycles, a.seed, a.wait_tether).run()
    print((a.out / 'results.md').read_text())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
