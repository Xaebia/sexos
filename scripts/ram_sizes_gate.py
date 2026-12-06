#!/usr/bin/env python3
"""Boot the ISO with several RAM sizes and require each to reach the desktop.

A 2 GiB machine once stopped at BOOT_REGION_NO_FRAMES: the program record pool
asked for one 1 GiB block, which no machine with under ~3 GiB of RAM has whole.
The Alienware x17 has 32 GiB, so the large sizes matter as much as the small.
Guest RAM is mapped without reserving it (reserve=off), so 32G runs on a
runner with less memory: the kernel touches only what it uses.

The x17's own setup comes next: 32 GiB with its FHD panel (1920x1080). Limine
picks the native mode from the display's EDID, as on the laptop; the desktop must
lay itself out at that width. The UHD panel (`--panels 32G:3840x2160`) is opt-in:
under QEMU's VGA and OVMF it did not come up at 3840 wide (2026-11-19 CI), which
may be the firmware's mode list rather than SexOS; the x17 itself settles it.
"""
import argparse, pathlib, re, subprocess, sys, time

READY, PANIC = b'[silkbar.ready]', b'KERNEL PANIC'
MEMORY, MIB = b'[shell.desktop.memory]', 1 << 20

def mib(size):
    return int(size[:-1]) * {'G': 1024, 'M': 1}[size[-1]]

def boot(iso, size, out, seconds, mode='1280x800', prepare=None):
    tag = size if mode == '1280x800' else f'{size}-{mode}'
    disk, serial = out / f'disk-{tag}.img', out / f'serial-{tag}.log'
    w, h = mode.split('x')
    # A UHD framebuffer is 33 MB: more than the VGA device's default 16 MB.
    vga = f'VGA,xres={w},yres={h}' + (',vgamem_mb=64' if int(w) * int(h) * 4 > 16 << 20 else '')
    with disk.open('wb') as f: f.truncate(256 << 20)
    # A gate may put something on the disk first (edition_launcher_gate: programs).
    if prepare: prepare(disk)
    serial.write_bytes(b'')
    cmd = ['qemu-system-x86_64', '-M', 'q35,memory-backend=ram0',
           '-object', f'memory-backend-ram,id=ram0,size={size},reserve=off',
           '-cpu', 'max,+pku,+rdseed', '-m', size, '-vga', 'none', '-device', vga,
           '-cdrom', str(iso), '-drive', f'if=none,id=nvm,file={disk},format=raw',
           '-device', 'nvme,serial=sexos01,drive=nvm', '-serial', f'file:{serial}',
           '-display', 'none', '-no-reboot', '-nic', 'none']
    return tag, serial, subprocess.Popen(cmd, stdout=(out / f'qemu-{tag}.txt').open('w'), stderr=subprocess.STDOUT), time.time() + seconds

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--iso', default='sexos-v1.0.0.iso')
    a.add_argument('--out', default='/tmp/sexos-ram-sizes')
    a.add_argument('--sizes', default='1G,2G,4G,32G')
    a.add_argument('--seconds', type=int, default=180)
    a.add_argument('--panels', default='32G:1920x1080',  help='SIZE:MODE runs for the x17 panels; empty for none')
    a.add_argument('--memory', action='store_true', help='report memory in use once the desktop is up ([shell.desktop.memory])')
    a.add_argument('--memory-max-mib', type=int, default=0, help='with --memory: fail above this much in use (0: report only)')
    a = a.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    iso = pathlib.Path(a.iso).resolve()
    runs = [boot(iso, s, out, a.seconds) for s in a.sizes.split(',')]
    runs += [boot(iso, p.split(':')[0], out, a.seconds, p.split(':')[1])
             for p in a.panels.split(',') if p]
    failed = []
    for size, serial, proc, deadline in runs:
        while True:
            log = serial.read_bytes()
            if READY in log or PANIC in log or proc.poll() is not None or time.time() > deadline: break
            time.sleep(1)
        # The Shell reports free memory a moment after the bar is ready.
        while a.memory and READY in log and MEMORY not in log and PANIC not in log and proc.poll() is None and time.time() < deadline:
            time.sleep(1); log = serial.read_bytes()
        proc.kill(); proc.wait()
        records = next((l for l in log.splitlines() if l.startswith(b'[boot.records]')), b'(no records line)')
        ok = READY in log and PANIC not in log
        if ok and '-' in size:
            # The desktop laid itself out at the panel's width.
            want = size.split('-')[1].split('x')[0].encode()
            ok = re.search(rb'\[display\.chrome\.metrics\] [^\n]*width=' + want + rb'\b', log) is not None
            if not ok:
                got = re.findall(rb'\[display\.chrome\.metrics\] [^\n]*', log)[-1:] or [b'(no metrics line)']
                print(f'[ram.sizes] {size}: no [display.chrome.metrics] at width {want.decode()}; got {got[0].decode(errors="replace")}')
        if ok and a.memory:
            free = re.search(rb'\[shell\.desktop\.memory\] free_pages=(\d+)', log)
            if free is None or int(free[1]) == 0:
                ok = False; print(f'[ram.sizes] {size}: no [shell.desktop.memory] line')
            else:
                # Everything not free for programs: kernel, boot services, their pools, the framebuffer.
                in_use = (mib(size.split('-')[0]) * MIB - int(free[1]) * 4096) / MIB
                print(f'[ram.sizes] size={size} in_use_mib={in_use:.1f} free_mib={int(free[1]) * 4096 / MIB:.1f}')
                (out / f'memory-{size}.txt').write_text(f'in_use_mib={in_use:.1f}\n')
                if a.memory_max_mib and in_use > a.memory_max_mib:
                    ok = False; print(f'[ram.sizes] {size}: {in_use:.1f} MiB in use, more than {a.memory_max_mib}')
        print(f'[ram.sizes] size={size} ok={int(ok)} {records.decode(errors="replace")}')
        if not ok:
            failed.append(size)
            tail = log[log.find(PANIC):] if PANIC in log else log[-2000:]
            print(tail.decode(errors='replace')[:2000])
    if failed: sys.exit(f'[ram.sizes] FAIL sizes={",".join(failed)} logs={out}')
    print(f'[ram.sizes] PASS sizes={a.sizes} panels={a.panels}')

if __name__ == '__main__':
    main()
