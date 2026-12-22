# SexOS vs Linux Scoreboard

Automated head-to-head benchmark scoreboard from the GitHub Actions KVM CI lane (`-accel kvm -cpu host`, median of 3 runs).

- **Host CPU:** `GitHub Actions ubuntu-latest KVM runner (-cpu host)`
- **Acceleration:** `kvm (-cpu host)`
- **Linux baseline:** `Ubuntu runner kernel` (`tools/bench/linux/bench.c`, static `/init` in initramfs)
- **Aggregation:** Median of 3 independent runs (`scripts/bench_median.py`)

> Generated automatically by `scripts/bench_median.py --scoreboard-md docs/perf/SCOREBOARD.md --summary` in the `boot` job's KVM lane (`.github/workflows/ci.yml`). Numbers below await the first KVM CI run after this harness merges.

| Metric | Cores | SexOS (median of 3) | Linux Ubuntu (median of 3) | SexOS / Linux | Better | Notes |
|--------|-------|--------------------:|---------------------------:|--------------:|--------|-------|
| Syscall (`null_syscall`) | 1 (PKU) | — | — | — | ↓ lower | SexOS syscall 40 vs Linux `getppid` |
| IPC round trip (`ipc_roundtrip`) | 1 | — | — | — | ↓ lower | SexOS PDX `files::ping` vs Linux pipe |
| IPC round trip (`ipc_roundtrip`) | 4 | — | — | — | ↓ lower | 4-core KVM cross-core IPC vs Linux pipe |
| File create (`file_create`) | 1 | — | — | — | ↓ lower | SexOS Files vs Linux tmpfs/page cache |
| File create (`file_create`) | 4 | — | — | — | ↓ lower | 4-core KVM |
| File stat (`file_stat`) | 1 | — | — | — | ↓ lower | SexOS Files vs Linux tmpfs/page cache |
| File stat (`file_stat`) | 4 | — | — | — | ↓ lower | 4-core KVM |
| File read 4K (`file_read_4k`) | 1 | — | — | — | ↓ lower | SexOS Files vs Linux tmpfs/page cache |
| File read 4K (`file_read_4k`) | 4 | — | — | — | ↓ lower | 4-core KVM |
| App launch to first frame | 1 | — | — | — | ↓ lower | SexOS `jot` `[spindle.enter]`→`[jot.ready]` vs Linux headless `fork+exec` static ELF |
| Boot to desktop | 4 | — | — | — | ↓ lower | SexOS cold boot→painted desktop (`remote_ready`) vs Linux cold boot→`/init` (no DM) |
| Loopback TCP throughput | 1 | — | — | — | ↑ higher | `127.0.0.1` stream (SexOS 2 MiB vs Linux 16 MiB) |
| Idle wakeups per second | 1 | PENDING (kernel probe) | — | — | ↓ lower | Linux `/proc/stat` `intr/s` over 2 s; SexOS needs `OP_IDLE_WAKEUPS` |

## Methodology & Footnotes

1. **Syscall, IPC, File create/stat/read 4K:** Measured in TSC cycles per operation via `apps/bench` (`run bench`) on SexOS and `tools/bench/linux/bench.c` on Linux under identical QEMU `q35`, `-accel kvm -cpu host`, `512M` RAM, NVMe machine configs.
2. **App launch to first frame:** SexOS measures `jot` from `[spindle.enter]` to `[jot.ready]` (`scripts/program_start_gate.py`, 3 runs). The minimal Linux initramfs has no display server, so its baseline is headless `fork + execve("/init", ["--noop"]) + waitpid` (32 iterations per boot).
3. **Boot to desktop:** SexOS measures wall-clock ms from QEMU start to painted desktop (`[linen.fast_paint] ... remote_ready`, 4-core KVM, 3 cold boots via `scripts/boot_time_gate.py`). Linux measures wall-clock ms from QEMU start to `/init` first instruction (`boot_to_init`, 4-core KVM, 3 cold boots, no systemd/display manager).
4. **Loopback TCP throughput:** `127.0.0.1` TCP stream (SexOS `run +net bench tcp` 2 MiB via `sex_app::net`; Linux `bench.c` 16 MiB over `lo`).
5. **Idle wakeups per second:** Linux measures `/proc/stat` `intr` delta over a 2-second idle `nanosleep`. SexOS does not yet expose kernel `IDLE_USAGE` (HLT/MWAIT wakeup count) to ring-3; `run bench idle` reports ring-3 idle CPU % via `SYS_STATS OP_OVERVIEW`, and the required ~15-line kernel probe is specified in [`docs/handoff/2026-11-30-scoreboard-kernel-probes.md`](../handoff/2026-11-30-scoreboard-kernel-probes.md).

<!-- x17-scoreboard:begin -->

## Real hardware: Alienware x17 R1, SexOS vs Linux

Latest SexOS run: **2026-12-06 10:37 UTC** on image `test/x17-379`. Linux baseline: not run yet (?, kernel ?). Same laptop, same AC/battery state, same Wi-Fi AP. Method and how to run: [X17_BENCH.md](X17_BENCH.md).

| Metric | SexOS | Linux | SexOS vs Linux | Better | How |
|--------|------:|------:|---------------:|--------|-----|
| Power-on to desktop (ms) | 17,946 | — | — | ↓ lower | TSC at first desktop frame vs `systemd-analyze` total (graphical.target) |
| Boot, OS part (no firmware) (ms) | 5,207 | — | — | ↓ lower | kernel entry to first desktop frame vs kernel + initrd + userspace |
| Editor launch to first frame (ms) | 53.4 | — | — | ↓ lower | Jot `[jot.ready]` vs GNOME Text Editor first committed frame, median of 5 |
| Null syscall (ns) | 76 | — | — | ↓ lower | `sweep sched` null_sys p50 vs `getppid` p50 |
| Yield (ns) | 501 | — | — | ↓ lower | `sweep sched` sys_yield p50 vs `sched_yield` p50 |
| IPC round trip (other process) (ns) | 2,066 | — | — | ↓ lower | `sweep ipc` pdx102 (call + reply to Files) p50 vs pipe ping-pong p50 |
| Big file read by a program, cold (MiB/s) | — | — | — | ↑ higher | `run zebra info @/data/zebra/model2.gguf` (std::fs::read, direct reads) vs buffered read of a same-size file after drop_caches |
| Big file read, Files shared-region path (64 KiB pieces) (MiB/s) | 86.5 | — | — | ↑ higher | `sweep disk FILE` (old path, no direct reads); no Linux counterpart |
| File copy throughput (Loom / sexfs batch) (MiB/s) | — | — | — | ↑ higher | Loom / `sweep copy` 64 MiB batched copy vs `cp` + `fsync` |
| Small save (create, 4 KiB, rename, sync) (µs) | 1,112 | — | — | ↓ lower | `sweep save` median vs the same steps with fsync, median of 16 |
| Workspace compile time (sexbuild) (ms) | — | — | — | ↓ lower | `sexbuild bench-compile` vs Linux `cargo build` / `make` |
| Wi-Fi download (same file, same AP) (MiB/s) | — | — | — | ↑ higher | Spindle `fetch` vs `curl`, both from the Mac on the LAN, written to disk |
| Desktop frame time p50 (ms) | 7 | — | — | ↓ lower | Display `[display.frame.meter]` p50; Linux: no like-for-like counter yet |
| Cores idle at the desktop (%) | 86.5 | — | — | ↑ higher | `SYS_STATS` idle cycles over 2 s vs /proc/stat over 2 s |
| Idle power on battery (mW) | — | — | — | ↓ lower | ACPI `_BST` rate vs `power_now`, mean of the newest minute, same brightness |
| Video playback power on battery (mW) | — | — | — | ↓ lower | Qupid `--benchmark-loop` vs `mpv --hwdec=no` / `ffplay` on battery (`_BST` vs `power_now`) |
| RAPL pkg watts (idle) (W) | — | — | — | ↓ lower | Intel `MSR_PKG_ENERGY_STATUS` (`0x611`) vs `intel-rapl:0/energy_uj` over idle window |
| RAPL pkg watts (video) (W) | — | — | — | ↓ lower | Intel `MSR_PKG_ENERGY_STATUS` (`0x611`) vs `intel-rapl:0/energy_uj` over video playback |
| Memory in use at the desktop (MiB) | — | — | — | ↓ lower | installed RAM minus free frames vs MemTotal minus MemAvailable |

SexOS ahead on 0 of 0 metrics measured on both. A dash means not measured yet.

Trend of every SexOS run: [x17/history.jsonl](x17/history.jsonl).

<!-- x17-scoreboard:end -->
