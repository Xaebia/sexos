# SexOS vs Linux Automated Benchmark Suite

This document covers the head-to-head microbenchmark suite comparing **SexOS** against **Linux** (and macOS developer hosts) on identical bare-metal hardware — specifically the reference **Alienware x17 R1 (Intel Core i9-11980HK, 32 GiB RAM, NVIDIA GeForce RTX 3070 Laptop GPU, NVMe SSD)**.

> **Scoreboard caveat (no side-by-side Linux claims yet):** Reproducible comparison tables and methodology live in [`docs/perf/SCOREBOARD.md`](perf/SCOREBOARD.md) and [`docs/perf/X17_BENCH.md`](perf/X17_BENCH.md) (raw x17 run history: [`docs/perf/x17/history.jsonl`](perf/x17/history.jsonl)).
>
> - **Measured on real Alienware x17 R1 (SexOS only):** The four standalone subsystem numbers in the table below come from bare-metal SexOS captures without paired Linux baselines here. Separately, [`docs/perf/SCOREBOARD.md`](perf/SCOREBOARD.md) holds one committed x17 R1 `tools/bench/x17` run (`test/x17-379`, `2026-12-06 10:37 UTC`) with **10/14** SexOS rows populated (power-on to desktop, OS boot, editor launch, null syscall, yield, IPC round trip, shared-region file read, small save, desktop frame p50, and cores idle; `free_mib` is captured in `history.jsonl` extras).
> - **Pending (not yet measured or committed):** The remaining **4/14** x17 R1 SexOS rows (cold big-file read, Wi-Fi download, idle power on battery, and memory in use at the desktop — which awaits Linux `mem_total_kib`), the **x17 R1 Linux baseline** (**0/12** comparable rows measured; `0` head-to-head comparisons recorded), and the **KVM CI table** in [`docs/perf/SCOREBOARD.md`](perf/SCOREBOARD.md) (**0/13** rows committed; 12 await committed runner output from `.github/workflows/ci.yml` and `Idle wakeups per second` awaits the kernel `OP_IDLE_WAKEUPS` probe).

## Architecture & Components

The suite complements existing specialized harnesses (`apps/bench` for cycle-level kernel primitives, `tools/bench/x17` for the x17 scoreboard, and `scripts/climax_vs_linux_bench.py` for QEMU compute kernels) with a unified, zero-dependency head-to-head workflow:

| Component | Path | Role |
| :--- | :--- | :--- |
| Native SexOS benchmark binary | [`apps/sexbench`](../apps/sexbench/src/main.rs) | Tiny, `#![no_std]`, zero-panic static-PIE (`e_type=3`) binary for `x86_64-sex.json` emitting structured `[sexbench.result] {...}` and `[sexbench.summary] {...}` JSON lines over serial. |
| Host runner & comparator | [`scripts/bench_vs_linux.py`](../scripts/bench_vs_linux.py) | Zero-dependency Python 3 runner that executes standardized microbenchmarks on Linux/macOS, ingests live SexOS results over tether or from JSON/log files, and renders side-by-side Markdown & JSON tables with exact speedup ratios. |

---

## Live-Proven Alienware x17 R1 Baseline (SexOS)

Real bare-metal measurements already captured on the Alienware x17 R1 (i9-11980HK + RTX 3070 Laptop GPU):

| Subsystem / Workload | Live-Proven SexOS Result | Notes |
| :--- | :---: | :--- |
| **Cold Boot to Desktop** | **4.41 s** | Full cold power-on to live compositor desktop frame on x17 R1 NVMe. |
| **RTX 3070 USERD Doorbell** | **4 µs** | Direct userspace-to-GPU doorbell submission latency (`sexgpu-nv`). |
| **RTX 3070 64-Dispatch Client RTT** | **11 µs** | 64-dispatch end-to-end GPU client round-trip on live RTX 3070 hardware. |
| **4K60 AV1 Video Decode** | **60.09 fps** (**3.26 ms** / frame) | Sustained 4K60 AV1 decode pipeline on x17 hardware with >13 ms frame headroom. |

---

## Building `apps/sexbench` (Static-PIE for `x86_64-sex.json`)

Build `apps/sexbench` as a position-independent static-PIE ELF (`e_type == 3`) and verify zero forbidden PKU/XRSTOR byte sequences via `scripts/key_bytes.py`:

```bash
RUSTFLAGS="-C target-cpu=generic -C relocation-model=pic -C link-arg=-pie" \
  CARGO_TARGET_DIR=target/sexbench \
  cargo build --release \
    -Z build-std=core,compiler_builtins,alloc \
    -Z build-std-features=compiler-builtins-mem \
    --target x86_64-sex.json \
    --manifest-path apps/sexbench/Cargo.toml

# Verify ELF e_type == 3 (ET_DYN / static-PIE)
python3 -c "import struct; d=open('target/sexbench/x86_64-sex/release/sexbench','rb').read(20); e_type,=struct.unpack_from('<H',d,16); assert e_type==3, e_type; print('OK e_type=3 (static-PIE)')"

# Verify 0 forbidden WRPKRU/XRSTOR bytes in executable segments
python3 scripts/key_bytes.py target/sexbench/x86_64-sex/release/sexbench
```

### Structured Output (`[sexbench.result]`)

When executed on SexOS (`run sexbench` or `run sexbench --once`), `apps/sexbench` calibrates the TSC against `sex_pdx::get_ticks()` (1 kHz) and emits one JSON line per metric:

- `syscall_ticks_ns`: raw kernel syscall round-trip latency (`sex_pdx::get_ticks()`)
- `mem_alloc_4k_ns`: 4 KiB page-aligned alloc / volatile touch / free latency
- `memcpy_1m_mb_s`: 1 MiB sequential memory bandwidth (64 MiB total)
- `alpha_blend_1080p_us`: 1920×1080 ARGB Porter-Duff src-over alpha-blend latency
- `sha256_mb_s`: pure-Rust `#![no_std]` SHA-256 throughput (verified against NIST `"abc"`)
- `fs_seq_read_mb_s`: 4 MiB sequential SexFS file read throughput
- `fs_stat_us`: SexFS `files::size` metadata stat latency

---

## Running the Head-to-Head Suite

### 1. Run Linux Baseline (on x17 Linux partition or any Linux host)

```bash
python3 scripts/bench_vs_linux.py --run-host --out-json linux-x17.json
```

This measures:
- `syscall_getpid_ns` (uncached kernel syscall round-trip via `os.getppid()`)
- `ipc_pipe_rt_ns` (cross-process bidirectional `os.pipe()` ping-pong)
- `mem_alloc_4k_ns` (4 KiB anonymous `mmap` + touch + `munmap`)
- `memcpy_1m_mb_s` (1 MiB sequential copy bandwidth)
- `seq_read_mb_s` (sequential file read throughput)
- `fs_stat_us` (`os.stat` metadata latency)
- `rand_4k_iops` (random 4 KiB `os.pread` IOPS)
- `sha256_mb_s` (`hashlib.sha256` throughput)
- `alpha_blend_1080p_us` (1920×1080 ARGB Porter-Duff alpha blend)
- `process_spawn_ms` (process spawn + exit latency)

### 2. Ingest Live SexOS Results Over Tether (Alienware x17 R1)

Start the tether receiver on your Mac/control host (`python3 scripts/tether_host.py --dir logs serve`) and connect from Spindle on the x17 (`tether <HOST_IP>`). Then run:

```bash
# Trigger `run sexbench --once` on the tethered x17 and compare against Linux:
python3 scripts/bench_vs_linux.py \
  --tether-dir logs \
  --trigger-sexbench \
  --linux linux-x17.json \
  --out-md sexos-vs-linux.md \
  --out-json sexos-vs-linux.json
```

Or parse an already-captured tether log / JSON report offline:

```bash
python3 scripts/bench_vs_linux.py \
  --sexos logs/current.log \
  --linux linux-x17.json \
  --out-md sexos-vs-linux.md \
  --out-json sexos-vs-linux.json
```

### 3. CI Smoke Verification (`--self-test`)

Runs all host microbenchmarks in fast mode (<3 s), validates `[sexbench.result]` and JSON ingestion, verifies exact speedup ratio math, and renders both Markdown and JSON outputs:

```bash
python3 scripts/bench_vs_linux.py --self-test
```
