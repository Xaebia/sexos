#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pull the x17's power 100 times while it writes, and prove sexfs loses no committed file.

  powercut_loop.py [--cycles 100] [--seed 5] [--out DIR] [--wait-tether 300]
  powercut_loop.py --self-test

Megawave 6 lane P5 (#1557). Run it on the Mac with the x17 tethered (tether_host.py
serve running, Spindle connected), as run_checks.py is. Each cycle:

  1. waits for the x17 to come back and the tether to reconnect by itself;
  2. reads back every file committed before every earlier cut (Spindle `cat`), and
     looks in the boot log for a panic, a home that would not mount, or damage that
     Files found while it checked its tree;
  3. writes `pc/r<RUN>/c<N>.txt`, makes a folder after it and reads the file back. Files
     commits changes together at most 250 ms after the first (`COMMIT_AGE`), and the
     replies take seconds, so by then the file is on the disk;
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

BAD_BOOT = [r'(?i)kernel panic', r'KERNEL PAGE FAULT', r'\[files\.home\.mount\.failed\]', r'panicked at',
            r'\[files\.fs\.scrub\.damaged\]']
# Parts of those lines to ask the boot log for. None matches BAD_BOOT itself, as the tether
# log also holds the commands.
ASK_BOOT = ['panic', 'PAGE FAULT', 'home.mount', 'fs.scrub']


def committed_text(run, n):
    """Names the run too: a file an earlier run left behind must not count as kept."""
    return f'run {run} cycle {n} kept'


def check_reply(reply, run, n):
    """True when a `cat` printed the text the cycle wrote, on a line of its own."""
    return re.search(rf'(?m)^(\[spindle\.fs\.cat\] )?{re.escape(committed_text(run, n))}\s*$', reply) is not None


def bad_boot(log):
    return [p for p in BAD_BOOT if re.search(p, log)]


class Loop:
    def __init__(self, t, out, cycles, seed, wait_tether, sleep=time.sleep):
        self.t, self.out, self.cycles, self.wait_tether, self.sleep = t, Path(out), cycles, wait_tether, sleep
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / 'powercut.json'
        self.state = {'cycles': cycles, 'seed': seed, 'done': 0, 'committed': [], 'cuts': [], 'lost': [], 'failures': [], 'ok': None,
                      'run': int(time.time())}
        if self.state_path.exists():
            self.state.update(json.loads(self.state_path.read_text()))
            self.state['cycles'] = cycles
        self.rng = random.Random(seed * 1_000_003 + self.state['done'])
        self.dir = f"pc/r{self.state['run']}"
        self.cut_link = None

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

    def ask(self, line, good, tries):
        """True when `line` got the answer `good` looks for. Spindle runs one disk command at a
        time and tells the next one "The disk is busy with the last command.", so every command
        waits for its answer, and is sent again if it got lost or came too early."""
        for _ in range(tries):
            at = self.t.log_size()
            self.t.run('send', line, '--wait', 0, timeout=30)
            for _ in range(50):
                self.sleep(0.1)
                reply = self.t.log_since(at)
                if good(reply):
                    return True
                if re.search('disk is busy|not found|no space', reply):
                    break
            self.sleep(0.5)
        return False

    def make_dir(self, path):
        return self.ask(f'mkdir {path}', lambda r: re.search(r'(?m)^(ok|already exists)\s*$|status=(0|3)', r), 10)

    def missing(self, wanted):
        """The cycles whose file does not read back."""
        return [k for k in wanted
                if not self.ask(f'cat {self.dir}/c{k}.txt', lambda r: check_reply(r, self.state['run'], k), 6)]

    def wait_back(self):
        """Seconds until the x17 has a new link. The old one still counts as connected for a
        while after a cut, since nobody closed it, and commands sent into it are lost."""
        start = time.time()
        while time.time() - start < self.wait_tether:
            if self.t.connected() and (self.cut_link is None or self.t.link() != self.cut_link):
                return round(time.time() - start, 1)
            self.sleep(1)
        return None

    def fail(self, why):
        self.state['failures'].append(why)
        self.state['ok'] = False
        self.save()
        return False

    def run(self):
        while True:
            n = self.state['done']
            back = self.wait_back()
            if back is None:
                return self.fail(f'cycle {n}: the x17 did not reconnect within {self.wait_tether} s after the cut')
            if self.state['cuts']:
                self.state['cuts'][-1]['back_s'] = back
            self.sleep(3)
            if not (self.make_dir('pc') and self.make_dir(self.dir)):
                return self.fail(f'cycle {n}: the folder {self.dir} cannot be made')
            lost = self.missing(self.state['committed'])
            if self.state['cuts']:
                self.state['cuts'][-1]['read_back'] = f"{len(self.state['committed']) - len(lost)}/{len(self.state['committed'])}"
            asked = [self.send(f'hw {text}', 2) for text in ASK_BOOT]
            boot = (self.t.log_since(0) if self.cut_link else '') + '\n'.join(asked)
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
            # A `write` that worked says nothing, so reading the file back is the test.
            answer = self.send(f"write {self.dir}/c{n}.txt {committed_text(self.state['run'], n)}", 2)
            if not self.make_dir(f'{self.dir}/done{n}'):
                return self.fail(f'cycle {n}: the folder {self.dir}/done{n} cannot be made')
            if self.missing([n]):
                return self.fail(f'cycle {n}: {self.dir}/c{n}.txt does not read back before the cut; write said {answer.strip()[-120:]!r}')
            self.state['committed'].append(n)
            # More writes, cut at a random moment among them.
            delay = round(self.rng.uniform(0.05, 3.0), 2)
            writes = self.rng.randint(1, 6)
            for k in range(writes):
                self.t.run('send', f'write {self.dir}/w{n}-{k}.txt filler {k} for the cut', '--wait', 0, timeout=30)
            self.sleep(delay)
            self.cut_link = self.t.link()
            self.t.run('send', 'powercut yes', '--wait', 1, timeout=30)
            self.state['cuts'].append({'cycle': n, 'delay_s': delay, 'writes_sent': writes, 'back_s': None, 'read_back': None})
            self.state['done'] = n + 1
            self.save()


class FakeTether:
    """A pretend x17 for --self-test: files committed stay, a cut drops the link. It answers
    as Spindle does over the tether: a `write` that worked says nothing."""
    def __init__(self, lose=None, deaf=0, hw=''):
        self.files, self.pending, self.dirs, self.log = {}, {}, set(), ''
        self.lose, self.deaf, self.hw, self.links, self.stale = lose, deaf, hw, 1, 0
    def connected(self): return True
    def link(self):
        # A cut link goes on looking connected for three looks.
        self.stale = max(self.stale - 1, 0)
        return self.links - (self.stale > 0)
    def log_size(self): return len(self.log)
    def log_since(self, at): return self.log[at:]
    def run(self, *args, timeout=0):
        reply = f'remote> {args[1]}\n' + self.answer(args[1])
        if self.stale:
            return 0, ''  # sent into the dead link
        if args[1] == 'powercut yes':
            self.links, self.stale, self.log = self.links + 1, 4, ''  # a new link starts a new log
        self.log += reply
        return 0, reply
    def answer(self, cmd):
        verb, _, rest = cmd.partition(' ')
        if verb == 'write':
            path, text = rest.split(' ', 1)
            if path.rsplit('/', 1)[0] not in self.dirs:
                return 'not found\n'
            self.pending[path] = text
        elif verb == 'mkdir':
            self.files.update(self.pending); self.pending = {}
            if rest in self.dirs:
                return 'already exists\n'
            self.dirs.add(rest)
            return 'ok\n'
        elif verb == 'cat':
            if self.deaf:
                self.deaf -= 1
                return ''
            text = self.files.get(rest, self.pending.get(rest))
            return f'{text}\n' if text else 'not found\n'
        elif verb == 'hw':
            return self.hw
        elif cmd == 'powercut yes':
            self.pending = {}
            for path in [f for f in self.files if self.lose and f.endswith(self.lose)]:
                del self.files[path]
        return ''


def self_test():
    import tempfile
    def loop(t, cycles=5):
        with tempfile.TemporaryDirectory() as d:
            ok = Loop(t, d, cycles, 1, 10, sleep=lambda s: None).run()
            return ok, json.loads((Path(d) / 'powercut.json').read_text()), (Path(d) / 'results.md').read_text()
    ok, s, table = loop(FakeTether())
    assert ok and s['done'] == 5 and s['committed'] == [0, 1, 2, 3, 4] and s['ok'] and not s['lost'], s
    assert 'result **pass**' in table
    ok, s, _ = loop(FakeTether(deaf=2))
    assert ok, s  # a command that got lost is sent again
    ok, s, _ = loop(FakeTether(lose='/c1.txt'))
    assert not ok and s['lost'] == ['c1.txt (cut 1)'] and s['ok'] is False, s
    ok, s, _ = loop(FakeTether(hw='[files.fs.scrub.damaged] steps=9 error=Corrupt\n'))
    assert not ok and 'scrub' in s['failures'][0], s
    t = FakeTether()
    t.dirs.add('pc'); t.make = t.answer
    t.answer = lambda cmd: 'no space\n' if cmd.startswith('write') else t.make(cmd)
    ok, s, _ = loop(t)
    assert not ok and 'no space' in s['failures'][0] and not s['cuts'], s
    assert bad_boot('x [files.home.mount.failed] y') and not bad_boot('[files.media.mounted] fine')
    assert not bad_boot('\n'.join(f'remote> hw {text}' for text in ASK_BOOT))
    assert check_reply('run 5 cycle 7 kept\r\n', 5, 7) and check_reply('[spindle.fs.cat] run 5 cycle 7 kept\n', 5, 7)
    assert not check_reply('run 5 cycle 17 kept\n', 5, 7) and not check_reply('run 4 cycle 7 kept\n', 5, 7)
    assert not check_reply('remote> write pc/r5/c7.txt run 5 cycle 7 kept\n', 5, 7)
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
