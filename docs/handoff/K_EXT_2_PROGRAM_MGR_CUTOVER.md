# Phase K-Ext 2: Ring-3 Program Manager Cutover Blueprint

**Crate:** `crates/sex-program-mgr` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external deps, pure integer math)
**Target Ring-0 Deletion:** **1,816 non-blank lines** (1,844 total lines) across four files in `kernel/src/`

| Kernel File | Total Lines | Non-Blank Lines | Cutover Disposition |
|---|---:|---:|---|
| `kernel/src/app_resources.rs` | 1,079 | 1,079 | Delete policy/accounting/fanout; keep ~90-line ring-0 PD/task exit watchdog + page-table primitive |
| `kernel/src/program_records.rs` | 319 | 312 | Delete record lifecycle & pool policy; ring-3 `ProgramRecordTable` owns slots & generations |
| `kernel/src/program_workers.rs` | 295 | 276 | Delete worker table, placement, & teardown policy; ring-0 retains thin thread-create/park/FS-base syscalls |
| `kernel/src/program_tenancy.rs` | 151 | 149 | Delete tenancy pool & span registry; ring-0 retains `views::open/close/enter` CR3 primitive |
| **Total** | **1,844** | **1,816** | **~1,816 non-blank lines removed from ring-0 TCB** |

---

## 1. Architecture Split: Ring-3 Program Manager vs Ring-0 Watchdog

- **Ring-3 Program Manager server** (powered by `crates/sex-program-mgr`):
  - Owns all policy, state machines, quotas, tenancy slot allocation, P-core/E-core worker placement, and `#1088` owner-exit watch fanout (`sexgpu-nv`, `sexdisplay`, `sexfiles`, `sexnet`, `sexbell`, `silk-shell`).
  - Runs as an unprivileged protection domain with capability grants to invoke primitive ring-0 map/unmap/thread-spawn/view-update syscalls.
- **Ring-0 Exit Watchdog** (tiny residual TCB, ~90 lines):
  - Detects when a PD's main task or any worker task faults/exits (`Task::state.exited` / `Phase::Dead`).
  - Emits a single kernel-authenticated `PD_EXITED(target_pd, task_id, fault_code)` notification to the ring-3 Program Manager.
  - Enforces hardware isolation primitives only: PTE leaf updates, TLB shootdowns, CR3 view switch (`views::enter`), and `WRPKRU`/`XRSTOR` code scan on executable seal.

---

## 2. Function-by-Function Cutover Mapping

### 2.1 `kernel/src/app_resources.rs` (1,079 lines)

| Kernel Function(s) | Ring-3 Replacement (`crates/sex-program-mgr`) | Ring-0 Residual Primitive |
|---|---|---|
| `plan_boot_apps`, `init`, `reserve_successor`, `reserve_successor_from`, `audit_boot_catalog` | `ProgramManager::launch_program`, `ProgramRecordTable::launch`, `ExitNoticeFanout::register_fixed_holders` | Boot-time PD/capability table creation only |
| `held_pages`, `is_program_slot`, `activation_permitted`, `accepts_ipc`, `status`, `live`, `live_run` | `ProgramRecordTable::get`, `ProgramRecordTable::find_by_pd`, `ResourceQuotaLedger::usage` | None (pure ring-3 query) |
| `activation`, `rebirth`, `load_program`, `checked_program_image` | `ProgramManager::launch_program` + `ProgramRecordTable` generation bump + `TenancyAndWorkerPlanner::allocate_tenancy` | Primitive ELF frame map + `program_code::scan_pages` |
| `grow`, `stack_fault`, `heap_frames`, `code` | `ResourceQuotaLedger::admit_frames` + `TenancyAndWorkerPlanner::note_span` | Primitive single-range PTE map/protect + TLB flush |
| `spawn_worker` | `ProgramManager::spawn_worker` -> `TenancyAndWorkerPlanner::spawn_worker` | Primitive kernel task activation on chosen `home_core` |
| `force_end`, `end_forced`, `denim_lost` | `ProgramManager::exit_program(id, ExitStatus { reason: ForcedClose / DenimLost, .. })` | Ring-0 unmap PD pages + fault-stop running tasks |
| `ack`, `retire`, `dead` | `ExitNoticeFanout::acknowledge`, `ProgramManager::reap_program`, `ResourceQuotaLedger::reclaim_on_exit` | Ring-0 confirms `Phase::Dead` + zeroes/returns frames |
| `watch`, `unwatch`, `tell_watchers`, `poll_exit_notifications`, `gap`, `gone` | `ExitNoticeFanout::{subscribe_watch, trigger_exit, poll_retries, acknowledge, mark_service_gone, backoff_ticks}` | None (entirely ring-3 IPC fanout; matches `#1088`) |
| `lend`, `take_back`, `lent`, `end_loans_of`, `end_loans` | `ResourceQuotaLedger::{admit_service_loan, release_service_loan, reclaim_on_exit}` | Primitive cross-PD frame map/unmap on command |
| `packed`, `denim_scan`, `denim_out`, `denim_in` | `ResourceQuotaLedger::{mark_denim_out, mark_denim_in}` | Primitive PTE accessed-bit read + marker swap |
| *(New unified policy)* `#1187` network switch & `#1172` H2 GPU preference | `ResourceQuotaLedger::{check_network, set_network_policy, gpu_preference, set_gpu_preference}` | None (enforced in ring-3 `sexnet` / `sexgpu-nv` / compositor) |

### 2.2 `kernel/src/program_records.rs` (312 non-blank lines)

| Kernel Function(s) | Ring-3 Replacement (`crates/sex-program-mgr`) | Ring-0 Residual Primitive |
|---|---|---|
| `init`, `sizing`, `count`, `is_record` | `ProgramRecordTable::new(capacity)`, `ProgramRecordTable::{capacity, live_count, find_by_pd}` | None |
| `start`, `start_one`, `call` (`RECORD_START`) | `ProgramManager::launch_program` + `ProgramRecordTable::launch` | Primitive map + task start |
| `stop`, `call` (`RECORD_STOP`, `RECORD_STOP_REQUESTED`) | `ProgramManager::exit_program` | Ring-0 watchdog kills non-cooperative task |
| `census`, `call` (`RECORD_CENSUS`) | `ProgramRecordTable::{live_count, total_launched, total_reaped}` + `ResourceQuotaLedger::global_used` | None |
| `poll`, `reap`, `armed` | `ProgramManager::reap_program` + `ProgramRecordTable::reap` | Timer tick wakeup only |
| `before_dispatch`, `set_present`, `evict`, `pool_take`, `pool_give`, `free_pages`, `note_kernel_stack` | `TenancyAndWorkerPlanner::{allocate_tenancy, release_tenancy}` + `ResourceQuotaLedger` | CR3 view switch (`views::enter`) + frame pool syscall |

### 2.3 `kernel/src/program_workers.rs` (276 non-blank lines) + `worker_placement.rs`

| Kernel Function(s) | Ring-3 Replacement (`crates/sex-program-mgr`) | Ring-0 Residual Primitive |
|---|---|---|
| `spawn`, `spawn_on`, `spawn_service`, `placement::choose` | `TenancyAndWorkerPlanner::spawn_worker` (P-core `Interactive` vs E-core `Background`, `MAX_WORKERS = 63`, 2× slot cap, 4-tick cooldown reuse) | Primitive thread create on chosen `home_core` |
| `is_worker`, `worker_row`, `find`, `cores` | `TenancyAndWorkerPlanner::{live_worker_count, worker_workload}`, `CoreTopology` | None |
| `end`, `all_dead` | `TenancyAndWorkerPlanner::{begin_worker_teardown, mark_worker_dead, all_workers_dead, teardown_all_workers_immediate}` | Ring-0 unpark + exit flag on worker task |
| `faulted` | Ring-0 watchdog reports `ExitReason::WorkerFault { worker_id, fault_code }` -> `ProgramManager::exit_program` | Watchdog fault hook |
| `call` (`WAIT`, `WAKE`, `TLS`, `EXIT`), `wake_at`, `poll` | Wait/wake stays as futex primitive or user-space sync; `EXIT` notifies `mark_worker_dead` | Minimal `futex_wait`/`futex_wake`/`set_fs_base` syscall |

### 2.4 `kernel/src/program_tenancy.rs` (149 non-blank lines)

| Kernel Function(s) | Ring-3 Replacement (`crates/sex-program-mgr`) | Ring-0 Residual Primitive |
|---|---|---|
| `shared`, `view_of`, `arena`, `boot_pages`, `claim_boot`, `claim_regions` | `TenancyAndWorkerPlanner::new` + `allocate_tenancy` (2 MiB aligned arena + view ID + slot generation) | Boot-time `views::init` |
| `note`, `adopt`, `grant` | `TenancyAndWorkerPlanner::note_span` (2 MiB span bounds check + flush-needed boolean) | `views::open(view, span)` + `views::flush_everywhere` |
| `release` | `TenancyAndWorkerPlanner::release_tenancy` (gated by `all_workers_dead`, clears spans, increments generation on reuse) | `views::close(view, span)` |
| `before_dispatch`, `read`, `restored` | N/A (hardware context switch) | 1-line `views::enter(view_id)` in scheduler dispatch |

---

## 3. Follow-Up Cutover PR Checklist

1. Wire `crates/sex-program-mgr` into a dedicated ring-3 server binary (`servers/sexprogmgr`) and add it to the workspace `Cargo.toml` and `BOOT_DAG`.
2. Add the ~90-line ring-0 exit watchdog emitting `PD_EXITED(target_pd, task_id, fault_code)` to `sexprogmgr`.
3. Route `silk-shell`, `sexgpu-nv`, `sexdisplay`, `sexfiles`, `sexnet`, and `sexbell` lifecycle/watch IPCs (`OP_APP_EXIT`, `OP_APP_REBORN`, `WATCH`, `UNWATCH`) to `sexprogmgr`.
4. Delete `kernel/src/app_resources.rs`, `kernel/src/program_records.rs`, `kernel/src/program_workers.rs`, and `kernel/src/program_tenancy.rs` (**1,816 non-blank lines removed** from ring 0).
5. Run full QEMU boot + desktop launch/close/rebirth + NVK owner-exit watch (`#1088`) + network policy (`#1187`) + hybrid GPU (`#1172`) gate suites.
