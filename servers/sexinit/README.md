<div align="center">

# `sexinit` (`sex-init`) — Ring-3 Runit-Style Init Supervisor & `sv` Control Plane

**Zero-bloat `#![no_std]` Ring-3 init daemon and self-healing `sv` supervisor governing SexOS Protection Domains via `/system/sv.cfg`.**

`Rust 2021` · `#![no_std]` + `#![no_main]` · `PDX 0x5000..0x5006` · `20 Hz Backoff Tick` · `GPL-3.0-only`

[Why `sexinit`](#why-sexinit) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [`sv` & PDX Reference](#sv-command--pdx-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sexinit`?

Instead of a monolithic PID 1 daemon or sprawling unit files, SexOS splits mechanism from policy: Ring-0 keeps Stage-0 MMU/IOMMU/PKU setup and static capability sealing (`runtime_mint=0`), while **`servers/sexinit`** runs in Ring 3 on top of `crates/sex-init` (`#![no_std]` + `alloc`) to validate the 4-wave boot DAG, supervise crash loops with exponential backoff, and self-heal broken configs via `sv doctor` / `sv fix`. See [the Init & Runit Architecture doc](../../docs/INIT_RUNIT_ARCHITECTURE.md#5-microkernel-vs-userspace-split-serverssexinit) for the full design rationale.

| Dimension | `sexinit` + `crates/sex-init` | `runit` | `systemd` |
| :--- | :--- | :--- | :--- |
| **Manifest** | Single flat `/system/sv.cfg` (`ServiceTable::parse` + `parse_lossy`) | Symlinked `run` scripts | Binary journal + scattered units |
| **Boot Ordering** | 4-wave Kahn DAG (`sv boot-plan`) + cycle detection | Polling / manual `sv check` | Unit socket graph |
| **Crash Loops** | Exponential backoff (`min(60_000ms, backoff_ms * 2^(fail-1))`) + `Quarantined` | Tight restart spin-loop | `Restart=` + `StartLimitBurst` |
| **Self-Healing** | Automated `sv doctor` / `sv fix` preserving valid user edits | Manual script edits | Manual `systemctl` / `journalctl` |

### OS-Level `sex-init` `sv` vs. Server-Suite `sex-ops sv`

SexOS intentionally exposes two distinct `sv` command surfaces — one for Ring-3 OS boot domains and one for the 8-engine Server & Cloud Suite:

| Plane | Manifest | Binary / Host | Scope |
| :--- | :--- | :--- | :--- |
| **OS-Level Init (`sex-init`)** | `/system/sv.cfg` | `servers/sexinit` + `spindle-shell` `sv` | Ring-3 OS Protection Domains & login apps (`sexdisplay`, `sexdrive`, `sexfiles`, `silk-shell`, `silkbar`, `spindle`, `tether`), 4-wave DAG, PDX `0x5000..0x5006`, `--force` critical guard. |
| **Server-Suite Fleet (`sex-ops sv`)** | `/system/server.toml` | [`apps/sex-ops`](../../apps/sex-ops/README.md) (`sex-ops sv`) | 8 Server Edition engines (`sex-edge`, `sex-ops`, `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-agent`, `sex-comms`, `drag-vmm`), 3-wave DAG, Denim compression, `collar` PKU/VPN, `SEXFS2` snapshots, `SXSX` hotswap. |

---

## Visual Showcase

### Real `sv boot-plan`, `sv status`, Critical Guard & `sv doctor` / `sv fix` Output

![sex-init sv CLI Preview](../../docs/assets/server/sex-init/cli-preview.png)

---

## Architecture

![sexinit Architecture](../../docs/assets/server/sex-init/architecture.svg)

```mermaid
flowchart LR
  Cfg["/system/sv.cfg (18 entries)"] --> Core["crates/sex-init (#![no_std] + alloc)"]
  Shell["spindle-shell sv Builtin"] --> Core
  Core -->|"Boot Doctor::fix + DAG"| Waves["4-Wave Kahn Plan (Waves 0..3)"]
  Core -->|"20 Hz 50ms Tick"| Daemon["servers/sexinit (Ring-3 PDX)"]
  Daemon -->|"0x5000..0x5006"| Kernel["Stage-0 Kernel & Ring-3 PDs"]
```

---

## Quickstart

### Build & Verify from Source

`servers/sexinit` is a bare-metal `#![no_std]` + `#![no_main]` Ring-3 SexOS binary built for the `x86_64-sex` target (output `iso_root/servers/sexinit` via `sexos_build_spec.toml` `build_sexinit`), while all supervisor, DAG, parser, CLI, and `sv doctor`/`sv fix` logic lives in `crates/sex-init` and runs natively on host:

```sh
# Run the full sex-init unit & integration test suite on host (8/8 tests)
cargo test -p sex-init

# Check the Ring-3 bare-metal daemon crate compiles cleanly
cargo check -p sexinit --target x86_64-unknown-none
```

### Daemon Runtime Surface (Zero CLI Flags & Zero Env Vars)

`servers/sexinit` boots directly via `pub extern "C" fn _start() -> !`:

- **CLI flags:** **None** — `sexinit` takes zero command-line arguments and exposes no `--help` flag; operator control uses the `sv` builtin inside `spindle-shell` and typed PDX IPC opcodes (`0x5000..0x5006`).
- **Environment variables:** **Zero** runtime `SEX_*` environment variables are read by either `servers/sexinit` or `crates/sex-init`.

---

## Runnable Use-Case Examples

### Use Case 1 — Inspecting the 4-Wave Parallel Boot Plan & Toggling Login Apps

In `spindle-shell` (or via `sex_init::parse_command` / `execute`), inspect the topological boot plan, check live Protection Domain status, and enable an optional app (`tether`) in `/system/sv.cfg`:

```sh
# 1. Compute and print the 4-wave Kahn boot DAG (Waves 0..3 + Disabled)
sv boot-plan

# 2. Show tabular runtime status (NAME, KIND, ENABLED, STATE, PD, UPTIME, RESTARTS, AFTER)
sv status
sv status silk-shell

# 3. Enable the optional tether app, verify it moves into the DAG, or dump canonical config
sv enable tether
sv boot-plan
sv config
```

See [Manifest Format (`/system/sv.cfg`)](../../docs/INIT_RUNIT_ARCHITECTURE.md#31-single-plain-text-manifest-systemsvcfg) for the exact single-line syntax:

```text
name kind=<service|app> enabled=<1|0> restart=<always|on-failure|never> after=<deps|-> max_restarts=<N> backoff_ms=<M>
```

### Use Case 2 — Critical Boot Service Guard (`--force` / `-f`) & Runtime Control

`CRITICAL_BOOT_SERVICES` (`sexdisplay`, `sexfiles`, `sexdrive`, `silk-shell`) cannot be disabled or stopped accidentally without passing `--force` (or `-f`):

```sh
# Refused with SvError::ProtectedCriticalService
sv disable sexdisplay
sv down silk-shell

# Start, restart (also clears Quarantine), or stop non-critical services/apps
sv up spindle
sv restart sexnet
sv down spindle

# Override critical guard only when intentionally servicing a core PD
sv disable sexdisplay --force
```

### Use Case 3 — Automated Self-Healing with `sv doctor` and `sv fix`

When `/system/sv.cfg` contains corrupt syntax, missing/disabled critical services, enabled legacy placeholders (`quil`, `linen`, `kaleidoscope`), dangling dependencies, dependency cycles, or `Quarantined` services, `sv doctor` audits non-destructively and `sv fix` repairs every fault while preserving valid user edits:

```sh
# Non-mutating audit of /system/sv.cfg and runtime Supervisor records
sv doctor

# Salvage valid edits, restore critical services, break cycles, unquarantine, and rewrite /system/sv.cfg
sv fix
```

### Use Case 4 — Ring-3 PDX IPC Supervision (`servers/sexinit`)

On boot, `servers/sexinit` runs `Doctor::fix`, logs each computed boot wave to serial, seeds Stage-0 running PDs (`sexdisplay` `1`, `sexdrive` `2`, `silk-shell` `3`, `sexinput` `4`, `sexusb` `5`, `silkbar` `6`, `sexbell` `10`, `sexfiles` `11`, `sexnet` `13`), sets `SVC_STATE_LISTENING` on `LISTEN_SLOT = 0`, and polls at `20 Hz` (`TICK_INTERVAL_MS = 50`). Callers communicate via PDX:

- `OP_PING` (`0x5000`) -> `(wave_count << 32) | entry_count`
- `OP_STATUS_SUMMARY` (`0x5001`) -> `(total << 48) | (enabled << 32) | (running << 16) | quarantined`
- `OP_DOCTOR` (`0x5002`) -> diagnostic count (`0` = healthy)
- `OP_FIX` (`0x5003`) -> repairs applied count
- `OP_REPORT_EXIT` (`0x5004`, `arg1=pd_id`, `arg2=exit_code`) -> updates exponential backoff (`1` if quarantined, `0` otherwise)
- `OP_RESTART` (`0x5005`, `arg1=pd_id`) -> schedules clean restart (`1` if scheduled, `0` if unknown PD)
- `OP_UNQUARANTINE` (`0x5006`, `arg1=pd_id`) -> clears quarantine (`1` if cleared, `0` otherwise)

---

## `sv` Command & PDX Reference

| Command (Aliases) | Flags | Action |
| :--- | :--- | :--- |
| `sv status` (`st`) `[name]` | — | Prints tabular `NAME`, `KIND`, `ENABLED`, `STATE`, `PD`, `UPTIME`, `RESTARTS`, `AFTER` (bare `sv` in `spindle-shell` defaults to `sv status`). |
| `sv enable <name>` | — | Sets `enabled=1` in `/system/sv.cfg` and syncs supervisor records. |
| `sv disable <name>` | `--force` / `-f` | Sets `enabled=0`; refuses `CRITICAL_BOOT_SERVICES` without `--force`. |
| `sv up` (`start`) `<name>` | — | Requests runtime start (`ServiceState::Starting`). |
| `sv down` (`stop`) `<name>` | `--force` / `-f` | Requests runtime stop (`ServiceState::Down`); refuses `CRITICAL_BOOT_SERVICES` without `--force`. |
| `sv restart <name>` | — | Clears failures/quarantine and schedules stop+start. |
| `sv boot-plan` (`plan`) | — | Validates DAG (`validate_table`) and prints Waves `0..3` + `Disabled`. |
| `sv doctor` (`check`) | — | Non-mutating diagnostic scan (`Doctor::diagnose`). |
| `sv fix` (`repair`) | — | Automated repair (`Doctor::fix` / `Doctor::recover_config`) and `/system/sv.cfg` rewrite. |
| `sv config` (`dump`) | — | Emits canonical `/system/sv.cfg` (`ServiceTable::to_cfg_string()`). |

For additional command notes, see [`sv` Command Quick Reference](../../docs/INIT_RUNIT_ARCHITECTURE.md#4-sv-command-quick-reference) and [`crates/sex-init/README.md`](../../crates/sex-init/README.md).

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-init
```

Verified passing **8/8** integration tests in `crates/sex-init/tests/init_supervisor.rs` covering strict/lossy `/system/sv.cfg` parsing, 4-wave Kahn DAG planning, cycle/critical validation, exponential backoff + healthy-uptime reset + quarantine, `Doctor::recover_config` / `Doctor::fix`, and `sv` CLI guards.

### Current Scope

- **Host vs. SexOS Target:** `crates/sex-init` runs and is tested directly on host targets; `servers/sexinit` targets `x86_64-sex` (`#![no_std]` + `#![no_main]`) using `sex-pdx` syscalls (`get_ticks`, `pdx_try_listen_raw`, `pdx_reply`, `sys_wait_self_ticks`).
- **Backoff & Recovery Constants:** `DEFAULT_BACKOFF_MS = 250`, `MAX_BACKOFF_MS = 60_000`, `HEALTHY_UPTIME_RESET_MS = 60_000`.
