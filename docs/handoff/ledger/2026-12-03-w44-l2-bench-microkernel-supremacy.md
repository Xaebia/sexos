# Wave 44 Lane 2 — Microkernel & Live Hotswap Host Release (`-O`) Benchmark Suite

- **Date:** 2026-12-03
- **Wave / Lane:** W44-L2 (`next-wave/w44-l2-bench-microkernel-supremacy`)
- **Scope:** Host-side compiled release (`-O`) microbenchmark suite (`tests/bench_microkernel_supremacy.rs`) and registration as the 8th suite (`microkernel-hotswap-bench`) in `scripts/run_wave29_benchmarks.py`.

## Summary of Changes

1. **Created `tests/bench_microkernel_supremacy.rs`** (`#![forbid(unsafe_code)]`):
   - Directly includes `crates/sex-ipc-fast/src/lib.rs` and `crates/sex-hotswap/src/lib.rs` via `#[path = ...]`.
   - Implements 9 host-side compiled release (`-O`) microbenchmarks emitting 11 structured `BENCH_METRIC` lines:
     1. `bench_direct_switch_sync_ipc` — `call_reply_direct` + `reply_recv_direct` (ns/op & ops/sec, 0 slow-path fallbacks)
     2. `bench_io_uring_batched_async_ipc` — 32-SQE `submit_batch` + `process_sq` + `poll_completions` (ns/op & ops/sec, 0 CQ overflows)
     3. `bench_pe_core_scheduler_edf_dispatch` — 8-core (4P + 4E) heterogeneous EDF `pick_next_task` + `complete_rt_period` (ns/op & ops/sec)
     4. `bench_per_core_slab_cap_alloc_free` — per-core lock-free slab `alloc` + `lookup` + `free` (ns/op & ops/sec, 100% local fast-path & cache hits)
     5. `bench_zc_pipe_page_flip_splice` — bidirectional 16-page `splice_pages` + `accept_splice` (ns/page & pages/sec, `bytes_copied == 0`)
     6. `bench_tlb_shootdown_coalesced_lazy_skip` — 16-core (8 Active + 8 `IdleLazy`) coalesced TLB shootdown (`ns/batch`, `ipis_saved`)
     7. `bench_sxsx_and_sxkc_capsule_sha256_roundtrip` — `SXSX` v1 server capsule & `SXKC` v1 kernel capsule encode + FIPS 180-4 SHA-256 verify + decode (µs/capsule & MB/s)
     8. `bench_time_travel_snapshot_and_instant_rewind` — Time-Travel snapshot capture (µs/capture) + `< 2 ms` instant rewind SLA verification (µs/rewind)
     9. `bench_capability_membrane_o1_revocation` — O(1) `revoke_membrane` + instant `validate_cap` denial check (ns/op & ops/sec)
2. **Registered `microkernel-hotswap-bench` as the 8th suite in `scripts/run_wave29_benchmarks.py`**:
   - Added `microkernel-hotswap-bench` (`tests/bench_microkernel_supremacy.rs`, `runner="rustc"`, clearly labeled as a host-side compiled release (`-O`) microbenchmark suite).
   - Extended `GENERIC_BENCH_RE` and `_extract_kv_bench_measurement` to parse `BENCH_METRIC` lines including `ns_per_<unit>`, `ops_per_sec`, `pages_per_sec`, `bytes_copied`, `ipis_saved`, `ipis_sent`, and `sla_budget_us`.
3. **Updated `scripts/tests/test_run_wave29_benchmarks.py`**:
   - Updated suite discovery, metric parser spot-checks (11 `BENCH_METRIC` lines), aggregation counts (8 suites), and CLI dry-run / parse-only assertions.

## Measured Host-Side Release (`-O`) Metrics

Measured via `python3 scripts/run_wave29_benchmarks.py --suite microkernel-hotswap-bench` (`rustc --edition=2021 -O --test -D warnings`, macOS host):

| Benchmark Metric | Measured Value | Unit | Notes |
| --- | ---: | --- | --- |
| `direct_switch_sync_ipc` | `44.62` | `ns/op` | `22,410,952 ops/s` (`slow_path_calls=0`) |
| `io_uring_batched_async_ipc` | `9.640` | `ns/op` | `103,757,143 ops/s` (32-SQE batches, `cq_overflows=0`) |
| `pe_core_scheduler_edf_dispatch` | `208.32` | `ns/op` | `4,800,375 ops/s` (4P + 4E, 4 RT tasks) |
| `per_core_slab_cap_alloc_free` | `22.42` | `ns/op` | `44,599,721 ops/s` (100% local fast-path & cache hits) |
| `zc_pipe_page_flip_splice` | `30.25` | `ns/page` | `33,053,016 pages/s` (`bytes_copied=0`) |
| `tlb_shootdown_coalesced_lazy_skip` | `366.60` | `ns/batch` | `ipis_saved=5,672,600` vs `ipis_sent=351,400` |
| `sxsx_capsule_sha256_roundtrip` | `25.51` | `µs/capsule` | `158.21 MB/s` (4,232 B wire, SHA-256 verified) |
| `sxkc_kernel_capsule_sha256_roundtrip` | `63.85` | `µs/capsule` | `111.07 MB/s` (16 PDs, 64 tasks, 128 caps, 7,436 B wire) |
| `time_travel_snapshot_capture` | `14.79` | `µs/capture` | `264.14 MB/s` (4 KiB state + SHA-256) |
| `time_travel_instant_rewind` | `10.54` | `µs/rewind` | `0.53%` of `2,000 µs` (`< 2 ms`) SLA budget |
| `capability_membrane_o1_revocation` | `7.890` | `ns/op` | `126,747,481 ops/s` (O(1) revoke + denial check) |

## Verification

- `rustc --edition=2021 -O --test -D warnings tests/bench_microkernel_supremacy.rs -o /tmp/w44_l2_bench && /tmp/w44_l2_bench --nocapture` — **PASS** (`289 passed; 0 failed; 0 warnings`).
- `python3 scripts/run_wave29_benchmarks.py --suite microkernel-hotswap-bench` — **PASS** (`289 passed, 0 failed, 11 metrics`).
- `python3 scripts/run_wave29_benchmarks.py --dry-run` — **PASS** (all 8 suites discovered).
- `python3 -m unittest scripts/tests/test_run_wave29_benchmarks.py` — **PASS** (`5 tests OK`).
- `python3 -m unittest scripts/tests/test_wave29_rc_gate.py` — **PASS** (`6 tests OK`).
