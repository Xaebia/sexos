<div align="center">

# `sex-ops` (Core `#![no_std]` Library)

**Zero-dependency `#![no_std]` + `#![forbid(unsafe_code)]` control-plane library powering `apps/sex-ops`.**

`Rust 2021` · `#![no_std]` + `alloc` · `0 External Crates` · `GPL-3.0-only`

[Module Map](#module-map) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Usage Examples](#usage-examples) · [Tests](#tests)

</div>

---

## Overview

`crates/sex-ops` implements the complete SexOS Server Edition control-plane logic—`/system/server.toml` parsing and validation, 3-wave Kahn topological boot planning, Denim compressed-memory telemetry, `collar` PKU/VPN audits, `SEXFS2` snapshot rollback, `SXSX` v1 hotswap capsules, multi-node `zima` ↔ `narwal` fleet/Headscale/`sexdns` state, headless `sv` shell commands, and the embedded pure-glass WebUI + REST/SSE router—without any `std` or external crate dependencies.

For CLI usage, live WebUI screenshots, HTTP/SSE endpoints, and deployment examples, see the primary binary documentation at **[`apps/sex-ops/README.md`](../../apps/sex-ops/README.md)**.

### Server-Suite `sex-ops` `/system/server.toml` vs. OS-Level `sex-init` `/system/sv.cfg`

| Plane | Config File | Crates & Binaries | Responsibility |
| :--- | :--- | :--- | :--- |
| **Server Fleet (`sex-ops`)** | `/system/server.toml` | `crates/sex-ops`, [`apps/sex-ops`](../../apps/sex-ops/README.md) | 8 Server Edition engines (`sex-edge`, `sex-ops`, `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-agent`, `sex-comms`, `drag-vmm`), 3-wave Kahn DAG, Denim, `collar`, `SEXFS2` snapshots, `SXSX` v1 hotswap, and WebUI/REST/SSE. |
| **OS-Level Init (`sex-init`)** | `/system/sv.cfg` | [`crates/sex-init`](../sex-init/README.md), [`servers/sexinit`](../../servers/sexinit/README.md), `spindle-shell` | Ring-3 OS Protection Domains (`sexdisplay`, `sexdrive`, `sexfiles`, `silk-shell`, `silkbar`) and desktop/login apps (`spindle`, `tether`), 4-wave boot DAG, `--force` critical guard. |

---

## Visual Showcase

### Pure-Glass WebUI Over `zima` Wallpaper

![sex-ops Pure-Glass WebUI zima preset](../../docs/assets/server/sex-ops/webui-zima.png)

---

## Architecture

![sex-ops Architecture](../../docs/assets/server/sex-ops/architecture.svg)

```mermaid
flowchart LR
  Manifest["manifest (/system/server.toml)"] --> Sup["supervisor (Kahn DAG, Backoff, SEXFS2, SXSX)"]
  Sup --> Tel["telemetry (Denim Slab, SMART, Collar)"]
  Sup --> Fleet["fleet (X9, SEXFS2 Sync, Patchwork OTA)"]
  Sup --> Net["network_admin (Headscale, Wink, sexdns)"]
  Sup --> Back["backend (OpsBackend: Simulated / PdxIpc)"]
  Tui["tui (sv CLI Parser & Executor)"] --> Sup
  Web["webui (Pure-Glass UI, AuthMiddleware, REST/SSE)"] --> Sup
  Web --> Tel
  Web --> Fleet
  Web --> Net
  Web --> Back
```

---

## Module Map

| Module | Responsibility |
| :--- | :--- |
| `manifest` | Zero-dep `/system/server.toml` TOML parser, serializer, PKU/route/dependency validator, and `preset_zima()` / `preset_narwal()`. |
| `supervisor` | `OpsWorkspace` state machine, Kahn topological boot-wave planner, backoff/quarantine, `doctor()`/`fix()`, `SEXFS2` snapshots, and `SXSX` v1 hotswap. |
| `telemetry` | Host CPU/RAM/swap/SMART accounting, `DenimPolicy` slab calculations, and `collar` capability/VPN kill-switch auditing. |
| `webui` | Pure-glass perimeter dashboard (`render_dashboard_html`), embedded Homarr WebP/PNG assets, `STRICT_CSP`, `AuthMiddleware`, REST `/api/v1/*`, and SSE formatter. |
| `maya_glyphs` | `#![no_std]` traced Maya day-sign SVG paths (`1..=20`, `SOURCE`, CC BY 2.5 CJLL Wright) & Dreamroot seal colours (`Red`, `White`, `Blue`, `Yellow`). |
| `tui` | Headless `sv` command parser/executor (`execute_command`) and ANSI-safe output helpers (`strip_ansi`). |
| `fleet` | Multi-node peer state (`zima` ↔ `narwal`), `X9` distributed mounts, `SEXFS2` replication jobs, and Ed25519 Patchwork OTA state. |
| `network_admin` | Headscale node/route/ACL management, 1-tap Wink preauth tokens, and `sexdns` AdBlock/rewrite state. |
| `backend` | `OpsBackend` trait with `SimulatedBackend` and `PdxIpcBackend` drivers. |

---

## Quickstart

```sh
# Run the full #![no_std] core test suite
cargo test --locked --offline -p sex-ops

# Check strict no_std compilation
cargo check --locked --offline -p sex-ops
```

---

## Usage Examples

### Use Case 1 — Parse `/system/server.toml`, Compute Kahn Boot Waves & Serve HTTP In-Memory

```rust
use sex_ops::{
    execute_command, handle_http, HttpMethod, HttpRequest, OpsWorkspace, ServerManifest,
};

let toml = ServerManifest::preset_zima().to_toml();
let manifest = ServerManifest::parse(&toml).expect("valid server.toml");
assert_eq!(manifest.validate(), Ok(()));

let mut ws = OpsWorkspace::new(manifest);
ws.boot_all(1_000).expect("boot waves");
let _waves = ws.boot_plan().expect("acyclic DAG");

let out = execute_command(&mut ws, "sv status", 1_100, false);
assert!(out.ok);

let resp = handle_http(&mut ws, &HttpRequest::new(HttpMethod::Get, "/", ""), 1_200);
assert_eq!(resp.status, 200);
```

### Use Case 2 — Denim Slab Compression, Self-Healing `doctor()`/`fix()` & Multipass Auth Gate

Switch an idle engine to `DenimPolicy::DeepFreeze`, detect and repair VPN kill-switch drift via `doctor()`/`fix()`, and enforce `AuthMiddleware::multipass` on `/api/v1/*` with `handle_http_with_auth`:

```rust
use sex_ops::{
    handle_http_with_auth, AuthMiddleware, DenimPolicy, HttpMethod, HttpRequest,
    KillSwitchMode, OpsWorkspace,
};

let mut ws = OpsWorkspace::preset_narwal(1_000);
let reclaimed = ws
    .set_denim_policy("sex-media-srv", DenimPolicy::DeepFreeze, true, 2_000)
    .expect("valid engine");
assert!(reclaimed > 0);

// Simulate VPN kill-switch drift and verify self-healing via doctor() + fix()
ws.update_vpn_policy("sex-acquire", Some(KillSwitchMode::Off), None, Some(false), 2_100)
    .expect("vpn policy update");
assert!(!ws.doctor().healthy);
let report = ws.fix(2_200);
assert_eq!(report.remaining_issues, 0);
assert!(ws.doctor().healthy);

// Enforce Multipass Bearer auth on /api/v1/* while keeping GET / accessible
let auth = AuthMiddleware::multipass(Some(String::from("example-multipass-token")));
let unauth = handle_http_with_auth(
    &mut ws,
    &HttpRequest::new(HttpMethod::Get, "/api/v1/status", ""),
    &auth,
    2_300,
);
assert_eq!(unauth.status, 401);

let mut authed = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
authed.headers.insert(
    String::from("authorization"),
    String::from("Bearer example-multipass-token"),
);
let ok = handle_http_with_auth(&mut ws, &authed, &auth, 2_300);
assert_eq!(ok.status, 200);
```

---

## Tests

Verified passing **19/19** unit tests via `cargo test --locked --offline -p sex-ops` (covering manifest round-trips, Kahn DAG/cycle detection, `doctor`/`fix`, `SXSX` v1 hotswap, Denim/collar audits, Headscale/`sexdns`, REST/SSE/Web Terminal, Multipass auth, pure-glass perimeter `zima`/`narwal` HTML rendering, authentic 20-seal Dreamroot Mayan SVG glyph paths, embedded WebP/PNG assets, and `404` handling). See [`apps/sex-ops/README.md`](../../apps/sex-ops/README.md#tests-and-current-scope) for end-to-end binary verification.
