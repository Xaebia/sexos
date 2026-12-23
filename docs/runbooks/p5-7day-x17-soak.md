# Megawave 6 Lane P5: 7-Day Reliability Soak & Driver Restartability Runbook (`#1557`)

This runbook covers the remaining P5 verification workflows on Alienware x17 R1 (complementing merged `#1589`'s `scripts/x17/powercut_loop.py` and `#1544`'s `crashes since` / power scoreboard).

## 1. Pre-Soak Check on x17

Verify `score soak` telemetry, core service states, and clean crash ring via Tether:

```bash
python3 scripts/x17/run_checks.py --check scripts/x17/checks/soak-7day.toml
```

## 2. Full 7-Day (168h) Reliability Soak on x17

With `scripts/tether_host.py serve` connected to the x17:

```bash
python3 scripts/x17/soak_7day.py \
  --hours 168 \
  --interval-s 300 \
  --out x17-checks/p5-7day \
  --image test/x17-N \
  --resume
```

Each 5-minute round:
- Exercises bounded file writes & readback verification (`soak_c0..3.txt`).
- Checks `service-state shell|display|files|network` (`Live`) and `crashes` (`Nothing has crashed.`).
- Samples `score soak` (`free_frames`, `free_pages`, `heap_kib`, `heap_blocks`, `lent_pages`, `packed_pages`, `store_pages`, `domains`, `pd_mem_pages`, `handles`, `open_fds`, `restarts`).
- Enforces `ZeroGrowthLeakGate` fail-closed across **PD memory, kernel heap, capability/handle count, open FDs, and slab/pool blocks** (residual, OLS slope + R², and monotonic-run bounds).
- Writes resumable `x17-checks/p5-7day/soak_7day.json`, `results.md`, and `P5.json` (`sexos.x17_proof/1`).

## 3. Combined 100x Pulled-Power NVMe Proof (`#1589`)

Run alongside or before/after the 7-day soak on real NVMe hardware:

```bash
python3 scripts/x17/powercut_loop.py --cycles 100 --out x17-checks/p5-powercut
```

## 4. Every-Driver Restartability Audit Matrix (`crates/sex-init/src/restart_matrix.rs`)

| Service / Driver | PD | Kernel Captured | FLR / Device Reset | `OP_KEEP` | Epoch Fenced | Hot-Restartable | Notes |
|---|---|---|---|---|---|---|---|
| `sexdisplay` | 1 | yes | no (keeps scanout) | yes | yes | **yes** | Cascades on `silk-shell` restart; `restricted.rs` uses `OP_KEEP`, `self_epoch` fences capture |
| `sexdrive` | 2 | yes | yes (PCI/IOMMU/FLR) | no | yes | **yes** | Answers callers with `PEER_RESTARTED`; re-probes storage |
| `silk-shell` | 3 | yes | no | yes | yes | **yes** | Adopts running apps, re-registers WM, cascades `sexdisplay` |
| `sexinput` | 4 | yes | no | no | yes | **yes** | `restarts() > 0` skips one-shot startup inbox wait |
| `sexusb` | 5 | yes | yes (PCI/IOMMU/FLR) | no | yes | **yes** | Answers callers with `PEER_RESTARTED`; re-inits xHCI & routes |
| `silkbar` | 6 | **no** | no | no | no | **NO** | Omitted from `kernel/src/init.rs` `service_restart::capture` (`SERVICES=13`) and blocks unconditionally on one-shot `startup_inbox.wait_for_display()` |
| `sexbell` | 10 | yes | yes (PCI/IOMMU/FLR) | yes | yes | **yes** | Skips boot `paging_probe` when `restarts() > 0` |
| `sexfiles` | 11 | yes | no | yes | yes | **yes** | `epoch_seed(restarts, ticks)` shifts 14-bit FD generation space |
| `sexnet` | 13 | yes | yes (PCI/IOMMU/FLR) | yes | yes | **yes** | Re-initializes NIC/Wi-Fi and restricted provider |
| `sexacpi` | 50 | yes | no | no | yes | **yes** | Idempotent `FW_INVENTORY`/`FW_IDLE`/`FW_SENSORS` |
| `denim` | 51 | yes | no | no | yes | **yes** | Kernel reclaims old arena; `store.keep()` is LZ packing, not `SYS_CRASH_LOG OP_KEEP` |
| `cufflinks` | 52 | yes | no | no | yes | **yes** | Re-attaches `bt_hci`/`bt_audio`/`bt_ui`, reloads bonds; active BT links drop until reconnect |
| `sexgpu-nv` | 53 | yes | no (power-broker) | no | yes | **yes** | Dirty fault requires D3cold `WAKE` cycle before reclaim; diagnostic `fresh_vas` requires epoch 1 |
| `saddle` | 54 | yes | yes (PCI/IOMMU/FLR) | no | yes | **yes** | Re-claims parked Harness device leases at new generation |
