# x17 scoreboard: SexOS vs Linux on the same laptop

The KVM table at the top of [SCOREBOARD.md](SCOREBOARD.md) compares SexOS and Linux in a
CI virtual machine. This one compares them on the Alienware x17 R1 itself: same CPU,
same NVMe, same Wi-Fi card, same panel. SexOS is measured weekly (and on any image train
that asks for it); Linux is a baseline, refreshed when its live image changes.

## What is measured, and how each side measures it

| Metric | SexOS (Spindle over the tether) | Linux (live boot, `x17_linux_bench.sh`) |
|--------|---------------------------------|-----------------------------------------|
| Power-on to desktop | `score boot`: TSC at Display's first desktop frame (`[boot.desktop.shown] tsc=`). The TSC counts from reset, so this includes firmware and Limine. | The same clock: TSC (from reset) minus `/proc/uptime` = firmware + loader, plus the desktop session's start time from `/proc/PID/stat` (xfce4-session, plasmashell, ...). |
| Boot, OS part | `[boot.kernel_entry] tsc=` to the first desktop frame. | Kernel start to the desktop session's start. |
| Editor launch | `score launch jot [jot.ready]`: TSC from asking the Shell to Jot's window being up, median of 5. | `first_frame.sh`: the live desktop's editor (Mousepad on Void Xfce, Kate/KWrite on Artix Plasma) to its first window: first `wl_surface.commit` after an attach on Wayland, first active-window change on X11; median of 5. |
| Null syscall, yield | `sweep sched`: p50 of per-call TSC deltas. | `micro`: same method, `getppid`, `sched_yield`. |
| IPC round trip | `sweep ipc` pdx102: call to Files and its reply, p50. | `micro`: one byte over a pipe to another process and back, p50 (Unix socket and futex also logged). |
| Big file read by a program, cold | `run zebra info @/data/zebra/model2.gguf`: Zebra's `std::fs::read` of the whole 1.9 GiB model (direct reads, 32 MiB requests; Files keeps no cache for them), from its `[zebra] read ...: N MiB in T s` line. `/bin/zebra` must match the image. | `micro --read FILE` after `drop_caches`: buffered 4 MiB reads of a file the same size (2,019,377,376 bytes). |
| Big file read, old path | `sweep disk FILE`: Files' shared region in 64 KiB pieces, no direct reads. Kept to watch that path. | none |
| File copy throughput | Loom / `sweep copy`: 64 MiB copy via `READ_DIRECT` + `sexfs` batched `write_run` (`[files.copy]` / `sweep copy`). | `[micro] name=file_copy`: 64 MiB `cp` + `fsync` on the same NVMe filesystem. |
| Small save | `sweep save /data`: drop stale name, create, write 4 KiB, rename, sync; median of 16. | `micro --save DIR`: the same steps with `fsync` of file and folder. |
| Workspace compile time | `sexbuild bench-compile`: parallel Merkle source hashing, `BuildCache`, and critical-path `.rmeta` DAG (`[sexbuild.compile] compile_ms=`). | `[compile] ms=`: Linux `cargo build` / `make` over the same crate subset. |
| Wi-Fi download | `fetch` of a 256 MiB file the Mac serves on port 8177, written to `/data`. | `curl` of the same URL, written to `SAVE_DIR`. |
| Frame time | `[display.frame.meter]` p50 (ms). | Not compared yet: GNOME composes on the GPU and has no like-for-like counter. |
| Cores idle | `score idle`: `SYS_STATS` idle cycles over 2 s. | `/proc/stat` over 2 s (wakeups per second also logged). |
| Idle power | `score power`: ACPI `_BST` rate, mean of the newest minute (`[sexacpi.battery.rate]`, every ~10 s on battery). | `power_now` (or current × voltage), mean over 60 s. |
| Memory in use | Linux's MemTotal minus SexOS's free frames (`score mem`). | MemTotal minus MemAvailable. |

Both sides: lid open, same panel brightness, same AP and band, after two idle minutes at
the desktop. Idle power needs AC unplugged on both; with AC in, that row stays empty.

## Running SexOS (weekly, no hands needed)

On the Mac, with `tether_host.py serve` running and the x17 tethered:

    python3 tools/bench/x17/run_sexos.py --image test/x17-N
    python3 tools/bench/x17/scores.py board --sexos x17-bench/test-x17-N/sexos.json \
        --record --alerts x17-bench/test-x17-N/alerts.md

Commit `docs/perf/SCOREBOARD.md` and `docs/perf/x17/history.jsonl`. A metric that is
more than its tolerance worse than the median of the last 4 runs is listed in
`alerts.md` with the thread that owns it; the coordinator passes it on.

## Running Linux (baseline, needs the person once)

Any live image on the x17's Ventoy works; Void (Xfce) or Artix are what we have. The script
needs only bash and curl or wget: no Python, systemd or compiler.

1. On the Mac: copy `/mnt/project-files/bench-x17/tools-x17/` (has the static `micro`) onto
   the Ventoy stick's data partition, and serve the Wi-Fi file:
   `python3 -m http.server 8177` in a folder holding `bench-256m.bin` (run_sexos.py makes one).
2. Boot the x17 from Ventoy into Void or Artix live, log in to the desktop
   (Void: anon / voidlinux; Artix: artix / artix), join the same Wi-Fi as for SexOS.
3. Open a terminal and run, with the Mac's address:

        cd /run/media/*/Ventoy/tools-x17/linux   # wherever the stick is mounted
        sudo -E BENCH_URL=http://MAC:8177/bench-256m.bin ./x17_linux_bench.sh

   Add `BENCH_FILE=/path/to/file` if a file of 2,019,377,376 bytes is on the NVMe
   (otherwise the cold-read row stays empty). Unplug AC for its last minute for idle power.
4. Copy `linux-x17.log` back (onto the stick, or `curl -T` to the Mac) and turn it into the
   baseline: `python3 tools/bench/x17/scores.py linux linux-x17.log > docs/perf/x17/linux-baseline.json`.

The script only reads disks and writes into `SAVE_DIR` (default /tmp) and its log. Unlike
`tools/bench/linux/bench.c` (which writes to `/dev/nvme0n1` and powers off, made for a
throwaway VM), nothing here is unsafe on the real laptop.
