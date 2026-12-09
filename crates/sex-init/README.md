<div align="center">

# `sex-init` (`crates/sex-init`) — Runit-Style Supervisor, Boot DAG & `sv` Core

**Zero-dependency `#![no_std]` + `alloc` crate powering `servers/sexinit`, `spindle-shell` `sv`, and `/system/sv.cfg` recovery.**

`Rust 2021` · `#![no_std]` + `alloc` · `Zero External Deps` · `8/8 Integration Tests` · `GPL-2.0-or-later OR MIT`

[Why `sex-init`](#why-sex-init) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [Module & `sv` Reference](#module--sv-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-init`?

SexOS avoids opaque PID-1 daemons by keeping one shared, zero-dependency `#![no_std]` + `alloc` library (`crates/sex-init`) that runs identically inside the Ring-3 init daemon (`servers/sexinit`), the desktop terminal (`spindle-shell` `sv` builtin), `silk-shell`, and host unit tests. It parses `/system/sv.cfg`, computes parallel Kahn boot waves, tracks crash-loop exponential backoff, and powers `sv doctor` / `sv fix`. See [`docs/INIT_RUNIT_ARCHITECTURE.md`](../../docs/INIT_RUNIT_ARCHITECTURE.md#31-single-plain-text-manifest-systemsvcfg) for the architecture deep dive.

### OS-Level `sex-init` `/system/sv.cfg` vs. Server-Suite `sex-ops` `/system/server.toml`

| Plane | Config File | Crates & Binaries | Responsibility |
| :--- | :--- | :--- | :--- |
| **OS-Level Init (`sex-init`)** | `/system/sv.cfg` | `crates/sex-init`, [`servers/sexinit`](../../servers/sexinit/README.md), `spindle-shell` | Ring-3 OS Protection Domains (`sexdisplay`, `sexdrive`, `sexfiles`, `silk-shell`, `silkbar`) and login apps (`spindle`, `tether`), 4-wave boot DAG, `--force` critical guard. |
| **Server Fleet (`sex-ops sv`)** | `/system/server.toml` | `crates/sex-ops`, [`apps/sex-ops`](../../apps/sex-ops/README.md) | 8 Server Edition engines (`sex-edge`, `sex-ops`, `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-agent`, `sex-comms`, `drag-vmm`), 3-wave DAG, Denim, `collar`, `SEXFS2`, `SXSX` hotswap. |

---

## Visual Showcase

### Real `sv boot-plan`, `sv status`, Critical Guard & `sv doctor` / `sv fix` Output

![sex-init sv CLI Preview](../../docs/assets/server/sex-init/cli-preview.png)

---

## Architecture

![sex-init Architecture](../../docs/assets/server/sex-init/architecture.svg)

```mermaid
flowchart LR
  Cfg["/system/sv.cfg"] --> Config["config.rs (parse / parse_lossy)"]
  Config --> Dag["dag.rs (validate_table / plan_boot_waves)"]
  Config --> Sup["supervisor.rs (20 Hz backoff + Quarantine)"]
  Config --> Doc["doctor.rs (Doctor::diagnose / Doctor::fix)"]
  Cli["cli.rs (parse_command / execute)"] --> Dag
  Cli --> Sup
  Cli --> Doc
  Cli --> Daemon["servers/sexinit & spindle-shell"]
```

---

## Quickstart

### Build & Run Tests

```sh
# Run all 8 host integration tests (parser, Kahn DAG, backoff, doctor/fix, sv CLI)
cargo test -p sex-init

# Verify the Spindle Shell sv builtin compiles against sex-init
cargo check -p spindle-shell
```

### Runtime Flags & Environment Variables

`crates/sex-init` is a `#![no_std]` + `alloc` library with **zero** runtime `SEX_*` environment variables, and [`servers/sexinit`](../../servers/sexinit/README.md) accepts **zero** CLI flags. Operator control passes through `sv` commands parsed by `sex_init::parse_command`:

`sv <status|enable|disable|up|down|restart|boot-plan|doctor|fix|config> [name] [--force]`

---

## Runnable Use-Case Examples

### Use Case 1 — Parse `/system/sv.cfg`, Compute Kahn Waves & Toggle Optional Apps

```rust
use sex_init::{default_sexos_table, execute, parse_command, plan_boot_waves, Supervisor};

let mut table = default_sexos_table();
let mut sup = Supervisor::from_table(&table);

// Inspect the 4-wave parallel boot schedule (Waves 0..3 + Disabled)
let plan = plan_boot_waves(&table).expect("default table is acyclic");
assert_eq!(plan.waves.len(), 4);

// Enable optional app `tether` and render canonical /system/sv.cfg
let _ = execute(&mut table, &mut sup, parse_command("sv enable tether").unwrap(), 1_000, true).unwrap();
let cfg_text = execute(&mut table, &mut sup, parse_command("sv config").unwrap(), 1_000, true).unwrap();
assert!(cfg_text.contains("tether kind=app enabled=1"));
```

### Use Case 2 — `sv` CLI Subcommands & Critical Service Guard (`--force` / `-f`)

`CRITICAL_BOOT_SERVICES` (`sexdisplay`, `sexfiles`, `sexdrive`, `silk-shell`) block accidental `sv disable` or `sv down` unless `--force` (or `-f`) is explicitly supplied:

```sh
sv status                        # Alias: sv st [name]
sv boot-plan                     # Alias: sv plan
sv enable tether                 # Sets enabled=1 in /system/sv.cfg
sv disable tether                # Sets enabled=0 in /system/sv.cfg
sv disable sexdisplay            # Fails: ProtectedCriticalService (requires --force / -f)
sv up spindle                    # Alias: sv start <name>
sv down spindle                  # Alias: sv stop <name> [--force]
sv restart silk-shell            # Clears failures/quarantine and schedules restart
sv doctor                        # Alias: sv check (non-mutating audit)
sv fix                           # Alias: sv repair (salvages user edits & rewrites /system/sv.cfg)
sv config                        # Alias: sv dump (prints canonical /system/sv.cfg)
```

### Use Case 3 — Lossy Recovery & Exponential Backoff Quarantine

When `/system/sv.cfg` suffers corrupt lines, disabled critical services, enabled `LEGACY_PLACEHOLDER_APPS` (`quil`, `linen`, `kaleidoscope`), cycles, or quarantined services, `Doctor::recover_config` / `Doctor::fix` repairs every issue while preserving valid user preferences (`tether enabled=1`, `spindle enabled=0`):

```rust
use sex_init::{plan_boot_waves, Doctor};

let broken = "\
!!! CORRUPT LINE !!!
sexdisplay kind=service enabled=0 restart=always after=- max_restarts=8 backoff_ms=0
tether kind=app enabled=1 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000
spindle kind=app enabled=0 restart=on-failure after=silk-shell max_restarts=3 backoff_ms=500
";

let (table, sup, report) = Doctor::recover_config(broken, true);
assert_eq!(report.parse_warnings.len(), 1);
assert!(table.get("sexdisplay").unwrap().enabled);
assert!(table.get("tether").unwrap().enabled);
assert!(!table.get("spindle").unwrap().enabled);
assert!(plan_boot_waves(&table).is_ok());
assert!(Doctor::diagnose(&table, &sup, true).is_healthy());
```

---

## Module & `sv` Reference

| Module | Key Exports | Responsibility |
| :--- | :--- | :--- |
| `lib.rs` | `SV_CONFIG_PATH`, `CRITICAL_BOOT_SERVICES`, `LEGACY_PLACEHOLDER_APPS` | Re-exports public types and enforces critical/legacy service predicates. |
| `config.rs` | `ServiceTable`, `ServiceEntry`, `ServiceKind`, `RestartPolicy`, `default_sexos_table` | Strict (`parse`) and lossy (`parse_lossy`) `/system/sv.cfg` parser, serializer (`to_cfg_string`), and 18-entry default table. |
| `dag.rs` | `validate_table`, `plan_boot_waves`, `BootPlan`, `BootWave`, `ValidationError` | Validates missing/disabled deps, critical services, duplicates, and DFS cycles; computes Kahn parallel waves. |
| `supervisor.rs` | `Supervisor`, `ServiceState`, `SupervisorAction`, `compute_backoff_ms` | Tracks `Running`/`Starting`/`Backoff`/`Quarantined`/`Down`; backoff `min(60_000, base * 2^(fail-1))`, resets after `60_000ms` uptime. |
| `doctor.rs` | `Doctor::diagnose`, `Doctor::fix`, `Doctor::recover_config`, `DoctorReport` | Audits and repairs corrupt lines, missing criticals, legacy placeholders, zero-backoff `always`, duplicates, orphans, cycles, and quarantine. |
| `cli.rs` | `parse_command`, `execute`, `format_status_table`, `SvCommand`, `SvError` | Parses and executes all 10 `sv` subcommands (plus aliases `st`, `start`, `stop`, `plan`, `check`, `repair`, `dump`) with `--force` / `-f`. |

Related documentation: [`servers/sexinit/README.md`](../../servers/sexinit/README.md) · [`docs/INIT_RUNIT_ARCHITECTURE.md`](../../docs/INIT_RUNIT_ARCHITECTURE.md#4-sv-command-quick-reference) · [`apps/sex-ops/README.md`](../../apps/sex-ops/README.md)

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-init
```

Verified passing **8/8** integration tests in `crates/sex-init/tests/init_supervisor.rs`.

### Current Scope

- **Zero OS Coupling:** `crates/sex-init` uses `#![no_std]` + `alloc` only; actual Protection Domain IPC (`0x5000..0x5006`) and 50 ms timer ticks live in [`servers/sexinit`](../../servers/sexinit/README.md), while `/system/sv.cfg` filesystem persistence is handled by `spindle-shell` (`crates/spindle-shell`).
