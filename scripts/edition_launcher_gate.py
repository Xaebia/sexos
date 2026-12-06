#!/usr/bin/env python3
"""The launcher shows only programs the machine has.

Boots an ISO with a disk whose program store holds a few programs and requires the
Shell to report exactly the other launcher programs as absent (`[shell.launcher.present]`):
Files answers `sex_pdx::config::PRESENT` from the store's directory, and the Shell and
Display leave those tiles out. A machine with every program reports nothing.

    scripts/edition_launcher_gate.py --iso sexos.iso --programs iso_root/programs --out /tmp/launcher-present
"""
import argparse, pathlib, re, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import install_program, ram_sizes_gate

LINE = rb'\[shell\.launcher\.present\] absent=0x([0-9a-f]+) hidden=(\d+)'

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
    a.add_argument('--iso', required=True)
    a.add_argument('--programs', required=True, help='folder of program files (iso_root/programs)')
    a.add_argument('--keep', default='abacus,jot,date', help='the programs the machine gets')
    a.add_argument('--out', default='/tmp/sexos-launcher-present')
    a.add_argument('--seconds', type=int, default=240)
    a = a.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    keep = a.keep.split(',')
    want = expected(set(keep))
    assert want, 'every launcher program kept: nothing to hide'
    tag, serial, proc, deadline = ram_sizes_gate.boot(pathlib.Path(a.iso).resolve(), '2G', out, a.seconds,
        prepare=lambda disk: install_program.install(disk, [(n, (pathlib.Path(a.programs) / n).read_bytes()) for n in keep]))
    log = b''
    while True:
        log = serial.read_bytes()
        if re.search(LINE, log) or b'KERNEL PANIC' in log or proc.poll() is not None or time.time() > deadline: break
        time.sleep(1)
    proc.kill(); proc.wait()
    m = re.search(LINE, log)
    if not m:
        print(log[-2000:].decode(errors='replace'))
        sys.exit(f'[launcher.present] FAIL no [shell.launcher.present] line; log={serial}')
    got = int(m[1], 16)
    if got != want or int(m[2]) != bin(want).count('1'):
        names = catalog()
        wrong = [names[i][1] or names[i][0] for i in range(len(names)) if (got ^ want) >> i & 1]
        sys.exit(f'[launcher.present] FAIL absent={got:#x} want={want:#x} differs for {wrong}')
    print(f'[launcher.present] PASS kept={",".join(keep)} hidden={m[2].decode()} absent={got:#x}')

if __name__ == '__main__':
    main()
