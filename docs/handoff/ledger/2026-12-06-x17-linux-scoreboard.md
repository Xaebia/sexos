# x17 scoreboard: SexOS vs Linux on the real laptop

`docs/perf/SCOREBOARD.md` gains a second table, between `x17-scoreboard` markers, with
real numbers from the Alienware x17 against a live Linux on the same machine: boot,
editor launch, syscall, IPC, cold file read, small save, Wi-Fi download, frame time,
idle, idle power, memory. Method: `docs/perf/X17_BENCH.md`.

- Spindle `score [boot|mem|idle|power|launch NAME TAG]` prints `score ...` lines.
- Display logs `[boot.desktop.shown] tsc=` with the first desktop frame; sexacpi logs
  `[sexacpi.battery.rate] mw= mwh= state=` every tenth read while discharging.
- Spindle `fetch` now says `Saved N bytes in T ms (K KiB/s)`.
- Tools: `tools/bench/x17/run_sexos.py` (Mac, over the tether), `scores.py` (parse,
  table, history, regression alerts), `linux/x17_linux_bench.sh` + `micro.c` +
  `first_frame.py` (live Linux, read-only apart from its own scratch files).
- `bench_median.py` keeps the x17 section when it rewrites the KVM table.
- Test: `python3 scripts/tests/test_x17_scoreboard.py`.
