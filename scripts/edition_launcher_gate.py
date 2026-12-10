#!/usr/bin/env python3
"""The launcher shows only programs the machine has.

Boots an ISO with a disk whose program store holds a few programs, starts one of them
from the launcher, and requires the Shell to report exactly the other launcher programs
as absent (`[shell.launcher.present]`): Files notes what the machine has at the end of
a program start and answers `sex_pdx::config::PRESENT` from memory; the Shell and
Display leave those tiles out. Then a search for an absent program finds no tile for it.

    scripts/edition_launcher_gate.py --iso sexos.iso --programs iso_root/programs --out /tmp/launcher-present
"""
import argparse, pathlib, re, shutil, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import install_program
from quil_autosave_gate import boot

LINE = r'\[shell\.launcher\.present\] absent=0x([0-9a-f]+) hidden=(\d+)'
SEARCH = r'\[shell.spotlight.search\] query={} tiles=(\d+) top=(\S+) '

def catalog():
    """The launcher catalog's targets, in order: (kind, program name or '')."""
    text = (ROOT / 'crates/sex-pdx/src/spotlight.rs').read_text()
    block = text[text.index('pub const CATALOG:'):text.index('pub const CATALOG_LEN')]
    found = re.findall(r'target:\s*LaunchTarget::(\w+)(?:\("([^"]*)"\))?', block)
    size = int(re.search(r'pub const CATALOG: \[SpotlightApp; (\d+)\]', text)[1])
    assert len(found) == size, (len(found), size)
    return found

def expected(have):
    """The absent mask for a machine whose only programs are `have`."""
    return sum(1 << i for i, (kind, name) in enumerate(catalog()) if kind == 'Program' and name not in have)

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--iso', required=True, type=pathlib.Path)
    a.add_argument('--programs', required=True, type=pathlib.Path, help='folder of program files (iso_root/programs)')
    a.add_argument('--keep', default='abacus,jot,date', help='the programs the machine gets; the first is started')
    a.add_argument('--gone', default='flash', help='a launcher program the machine does not get')
    a.add_argument('--out', default='/tmp/sexos-launcher-present', type=pathlib.Path)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    keep = a.keep.split(',')
    want = expected(set(keep))
    assert want and a.gone not in keep
    disk = a.out / 'nvme.img'
    with disk.open('wb') as f: f.truncate(1 << 30)
    install_program.install(disk, [(n, (a.programs / n).read_bytes()) for n in keep])
    g = boot(a.iso, disk, a.out, 'present', '1280x800'); t = g['text']; q = g['q']
    def send(down, keys): q.cmd('input-send-event', {'events': [{'type': 'key', 'data': {'down': down, 'key': {'type': 'qcode', 'data': k}}} for k in keys]}); time.sleep(.08)
    def tap(k): send(True, [k]); send(False, [k])
    def launcher():
        s = len(t()); tap('meta_l'); g['wait'](r'\[shell.spotlight\] open=1', s, 30); time.sleep(1)
    def typed(word):
        s = len(t())
        for k in word: tap(k)
        m = g['wait'](SEARCH.format(re.escape(word)), s, 30)
        return int(m[1]), m[2].strip()
    try:
        time.sleep(8)
        assert not re.search(LINE, t()), 'tiles hidden before any program start'
        launcher()
        n, top = typed(keep[0]); assert top == keep[0], (n, top)
        s = len(t()); tap('ret')
        m = g['wait'](LINE, s, 90)
        got = int(m[1], 16)
        if got != want or int(m[2]) != bin(want).count('1'):
            names = catalog()
            wrong = [names[i][1] or names[i][0] for i in range(len(names)) if (got ^ want) >> i & 1]
            sys.exit(f'[launcher.present] FAIL absent={got:#x} want={want:#x} differs for {wrong}')
        time.sleep(3)
        launcher()
        n, top = typed(a.gone); assert top != a.gone, (n, top)
        assert 'KERNEL PANIC' not in t()
        print(f'[launcher.present] PASS started={keep[0]} hidden={m[2]} absent={got:#x} search_{a.gone}_top={top}')
    finally:
        g['stop']()

if __name__ == '__main__':
    main()
