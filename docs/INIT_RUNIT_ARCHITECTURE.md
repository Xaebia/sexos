# SexOS Runit-Style Init & `sv` Supervisor Architecture

SexOS rejects the monolithic black-box init model (`systemd`) in favor of a small, transparent, **runit-inspired** declarative supervisor (`crates/sex-init`) paired with an automated self-healing toolset (`sv doctor` / `sv fix`).

---

## 1. Comparison: SexOS Init vs. runit vs. OpenRC vs. systemd

| Dimension | **SexOS Init (`crates/sex-init` + `sv`)** | **runit** | **OpenRC** | **systemd** |
| :--- | :--- | :--- | :--- | :--- |
| **Core Philosophy** | Plain-text manifest (`/system/sv.cfg`) + `#![no_std]` supervisor + automated `sv doctor`/`sv fix` | Tiny PID 1 + symlinked service directories (`runsvdir` / `runsv`) | POSIX shell init scripts + dependency-ordered runlevels | Monolithic PID 1 + binary journal + D-Bus + udev + timers |
| **Transparency / Inspectability** | One flat human-readable file (`/system/sv.cfg`), zero hidden state | Very high — shell `run` scripts & symlinks | High — shell scripts in `/etc/init.d` | Low — sprawling unit overrides, generators, binary state |
| **Dependency Ordering & Parallel Boot** | Validated DAG with cycle detection & parallel **boot waves** (`sv boot-plan`) | Minimal (services poll or `sv check` deps in `run` scripts) | Built-in `need`/`use`/`after` dependency graph (`rc_parallel`) | Socket activation & unit graph |
| **Process Supervision** | Built-in crash-loop **exponential backoff** + **quarantine** + kernel PD restart | Native `runsv` restarts (no built-in backoff; can spin-loop if misconfigured) | Optional (`supervise-daemon`), not default for all scripts | Built-in `Restart=` + `StartLimitBurst` |
| **Fixing Broken Configs** | **Automated** (`sv doctor` & `sv fix` salvage valid user edits, restore critical services, break cycles, unquarantine) | Manual (broken symlinks or crashing `run` scripts must be fixed by hand) | Manual (`rc-update` / editing shell scripts) | Complex (`systemctl daemon-reload`, `journalctl`, `systemd-analyze`) |
| **Startup Apps (`spindle`, `quil`, `tether`)** | Unified in `/system/sv.cfg` (`kind=app`), toggled with `sv enable`/`sv disable` | Separate from desktop session | Separate from desktop session | Separate `systemd --user` instance |

**Why runit + automated tooling (and not OpenRC or systemd)?**
- **OpenRC** gives clean dependency ordering, but relies on POSIX shell scripts and runlevels, which do not fit SexOS's capability-sealed microkernel and Protection Domain (PD) model.
- **runit** matches SexOS's simplicity and deterministic supervision, *except* raw runit lacks built-in dependency wave validation, exponential crash-loop backoff, and automated config repair.
- **`crates/sex-init`** keeps runit's tiny, transparent surface area and adds the exact automation layer that makes day-to-day maintenance effortless (`sv enable/disable`, `sv boot-plan`, `sv doctor`, `sv fix`).

---

## 2. Exact Limitations Uncovered in Current SexOS Init

Auditing the current boot and supervision stack revealed five concrete limitations:

1. **Hardcoded Linear Boot Table & Dormant Legacy Placeholders (`kernel/src/init.rs`):**
   - `module_paths` hardcodes 15 services/apps to fixed Protection Domain IDs `1..15` (plus optional drivers `50..55`).
   - Legacy BOOT text apps (`linen` PD 7, `quil` PD 9, `kaleidoscope` PD 15) are still spawned with static capability grants (`crates/sex-pdx/src/boot_routes.rs`) and then suppressed via a special-case `if quiet && [kaleido_id, linen_id, quil_id].contains(&pd_id)` branch (`kernel/src/init.rs:619`), while `servers/silk-shell/src/boot_windows.rs` separately minimizes `SURFACE_ID_LINEN` and `SURFACE_ID_QUIL` and hardcodes `spindle` launch with a 20-second fallback to Whorl.
2. **Split Startup App Config & 31-App Bitmask Ceiling (`servers/silk-shell/src/startup.rs`, `crates/sex-config/src/lib.rs`):**
   - Login apps are stored as a 31-bit bitmask (`id::STARTUP` / `startup.programs` over the fixed 19-entry `PROGRAMS` slice), disconnected from kernel services and from Spindle's special-cased boot window logic.
   - Startup apps launch sequentially (`NEXT += 1`), with no `after=` dependency ordering (e.g., `tether` waiting on `sexnet`) and no per-app restart policy.
3. **No Unified Manifest or `sv` Control Plane:**
   - Changing whether `quil`, `spindle`, or `tether` starts at boot requires touching different layers (`kernel/src/init.rs`, `boot_windows.rs`, or `settings.toml` bitmasks). There is no `sv status`, `sv enable`, `sv disable`, `sv restart`, or `sv boot-plan`.
4. **No Exponential Backoff or Operator Recovery in `kernel/src/service_restart.rs`:**
   - `service_restart.rs` supervises a fixed array of `SERVICES = 13` domains with a flat `MAX_RESTARTS = 8` in `CRASH_LOOP_TICKS = 60_000`.
   - Restarts fire immediately (1 tick, or 100 ticks if PCIe FLR) with **zero exponential backoff**, so a fast-failing service burns through all 8 attempts in milliseconds and permanently enters `GAVE_UP` (requiring reboot or ELF hot-swap, or triggering `console::stop` for Display/Shell).
5. **No Dependency DAG Validation or Parallel Boot Waves:**
   - `kernel/src/init.rs` activates tasks linearly (`for pd_id in 1..BASE`) without validating missing/disabled dependencies, detecting cycles, or grouping independent services into parallel boot waves.

---

## 3. How `crates/sex-init` Solves These Limitations

`crates/sex-init` is a zero-dependency `#![no_std]` + `alloc` crate shared by the kernel, `silk-shell`, `spindle`, and host tests.

### 3.1 Single Plain-Text Manifest: `/system/sv.cfg`
Every system service and login app is one human-readable line:

```text
# SexOS /system/sv.cfg — declarative runit-style service & startup manifest
# Format: name kind=<service|app> enabled=<1|0> restart=<always|on-failure|never> after=<deps|-> max_restarts=<N> backoff_ms=<M>
sexdisplay kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexdrive kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexinput kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexusb kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=500
sexnet kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=500
sexfiles kind=service enabled=1 restart=always after=sexdrive max_restarts=8 backoff_ms=250
sexbell kind=service enabled=1 restart=always after=sexusb max_restarts=8 backoff_ms=500
silk-shell kind=service enabled=1 restart=always after=sexdisplay,sexfiles,sexinput max_restarts=8 backoff_ms=250
silkbar kind=service enabled=1 restart=always after=sexdisplay,silk-shell max_restarts=8 backoff_ms=500
spindle kind=app enabled=1 restart=on-failure after=silk-shell max_restarts=3 backoff_ms=500
quil kind=app enabled=0 restart=never after=silk-shell,sexfiles max_restarts=0 backoff_ms=0
tether kind=app enabled=0 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000
```

- **100% deterministic & round-trip safe** (`ServiceTable::parse` / `ServiceTable::to_cfg_string`).
- **Lossy recovery parser** (`ServiceTable::parse_lossy`) lets `sv fix` salvage valid user edits even if a file is partially corrupted.

### 3.2 DAG Validator & Parallel Boot-Wave Planner (`dag.rs`)
`validate_table` / `plan_boot_waves` checks for duplicate entries, missing or disabled dependencies, disabled critical boot services, and dependency cycles (reporting the exact cycle path). For a valid table, Kahn's algorithm produces parallel boot waves:

```text
SexOS Parallel Boot Plan
========================
Wave 0: denim, saddle, sexacpi, sexdisplay, sexdrive, sexinput, sexnet, sexusb
Wave 1: cufflinks, sexbell, sexfiles
Wave 2: silk-shell
Wave 3: silkbar, spindle
Disabled: kaleidoscope, linen, quil, tether
```

### 3.3 Exponential Backoff & Quarantine Supervisor (`supervisor.rs`)
- Replaces tight crash loops with capped exponential backoff: `min(60_000ms, backoff_ms * 2^(failures - 1))`.
- Resets consecutive failure counts after `60_000ms` of healthy uptime (`HEALTHY_UPTIME_RESET_MS`, matching `CRASH_LOOP_TICKS`).
- Transitions services that exceed `max_restarts` into an explicit `Quarantined` state with reason text instead of silently spinning or locking up the desktop.

### 3.4 Automated Self-Healing: `sv doctor` & `sv fix` (`doctor.rs`)
`Doctor::diagnose`, `Doctor::fix`, and `Doctor::recover_config` automatically detect and repair:
1. **Corrupt `/system/sv.cfg`** — discards unparseable lines while preserving valid user choices (e.g., `tether enabled=1`, `spindle enabled=0`) and restoring missing critical defaults.
2. **Accidentally disabled/missing critical boot services** (`sexdisplay`, `sexfiles`, `sexdrive`, `silk-shell`) — automatically restored and re-enabled so boot cannot be bricked.
3. **Unwanted legacy placeholder apps on quiet desktop** (`quil`, `linen`, `kaleidoscope`) — automatically disabled when `quiet_desktop` is active.
4. **Crash-looping / quarantined services & zero-backoff `restart=always`** — assigns safe exponential backoff (`>= 250ms`) and unquarantines cleanly.
5. **Duplicates, orphaned runtime records, dangling dependencies, and circular dependencies** — deduplicates, prunes orphans, strips missing edges, enables required dependencies, and breaks cycles so `sv boot-plan` always succeeds.

---

## 4. `sv` Command Quick Reference

| Command | Action |
| :--- | :--- |
| `sv status [name]` | Tabular view of `NAME`, `KIND`, `ENABLED`, `STATE`, `PD`, `UPTIME`, `RESTARTS`, `AFTER` |
| `sv enable <name>` | Enable a service or login app (e.g., `sv enable tether`) |
| `sv disable <name> [--force]` | Disable a service or app (refuses critical boot services without `--force`) |
| `sv up <name>` / `sv down <name>` | Start or stop a supervised service/app |
| `sv restart <name>` | Cleanly restart a service/app (also clears quarantine) |
| `sv boot-plan` | Print topological parallel boot waves |
| `sv doctor` | Audit `/system/sv.cfg` and supervisor state without mutating |
| `sv fix` | Automatically repair all detected config and runtime issues |
| `sv config` | Dump canonical `/system/sv.cfg` |

---

## 5. Microkernel vs. Userspace Split (`servers/sexinit`)

Following the seL4 / Fuchsia / QNX principle — and matching how `servers/denim` and `servers/sexacpi` already operate in SexOS — **mechanism stays in Ring 0, policy moves to Ring 3**:

- **Kernel Stage-0 (Ring 0 — Mechanism & Static Sealing):** MMU/IOMMU/PKU setup, hardware device leases, and static capability sealing (`runtime_mint=0` before `BootPhase::RegistryFrozen`).
- **`servers/sexinit` (Ring 3 — Policy & Supervision):** Tiny `#![no_std]` + `alloc` runit-style daemon backed by `crates/sex-init`. Self-heals on boot via `Doctor::fix`, computes parallel boot waves (`plan_boot_waves`), drives 20 Hz exponential backoff & quarantine (`Supervisor::tick`), and serves typed PDX control opcodes (`OP_PING`, `OP_STATUS_SUMMARY`, `OP_DOCTOR`, `OP_FIX`, `OP_REPORT_EXIT`, `OP_RESTART`, `OP_UNQUARANTINE`).
- **Spindle (`crates/spindle-shell`) & `servers/silk-shell`:** Expose `sv` directly in the terminal and plan login startup apps through `sex-init` instead of hardcoded lists or 31-bit bitmasks.
