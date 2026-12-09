<div align="center">

# `sex-ops` — Engine 2: Server Workspace & Fleet Control Plane

**One `#![no_std]` Rust binary replacing Cockpit, Portainer, Homarr, Glances, Dashdot, Watchtower, and systemd fleet glue.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-ops`) · `HTTP :8080` · `Pure-Glass WebUI + TUI + sv` · `GPL-3.0-only`

[Why `sex-ops`?](#why-sex-ops) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [Reference](#http-sse-and-sv-reference) · [Tests & Scope](#tests-and-current-scope)

</div>

---

## Why `sex-ops`?

Managing a self-hosted homelab and public VPS normally means stitching together a web dashboard (Homarr), a container UI (Portainer), a host cockpit (Cockpit), telemetry agents (Glances/Dashdot), update watchers (Watchtower), and fragile systemd/cron scripts. **`sex-ops`** unifies the entire server control plane into one zero-dependency `#![no_std]` Rust core and standalone CLI/daemon driven by a single declarative `/system/server.toml` manifest.

| Legacy Stack Replaced | `sex-ops` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Homarr + Dashdot** | `webui` + `maya_glyphs` | Perimeter-pinned pure blurry frosted-glass dashboard over `zima`/`narwal` Homarr wallpapers (center 50%+ unobstructed), slim top bar with pill search & Multipass badge, left 3-column symbolic launchpad, Dreamroot Mayan Calendar (`GMT 584283`) with traced SVG day-sign runes & bar-and-dot numerals, 4 neon health rings, and switchable management drawer. |
| **Cockpit + Portainer** | `supervisor` + `webui` | Live engine lifecycle (`start`/`stop`/`restart`/`toggle`), 3-wave Kahn DAG parallel boot planner, Web Terminal (`/api/v1/terminal/exec`), and live SSE journal (`/api/v1/events`). |
| **Glances + cAdvisor** | `telemetry` | Per-engine `Denim` compressed-slab memory accounting (`Pinned`, `Standard`, `AggressiveIdle`, `DeepFreeze`), host CPU/VPN/swap stats, SMART disk temps, and `collar` PKU/VPN kill-switch audits. |
| **Watchtower + Autoheal** | `supervisor` | Exponential backoff/quarantine, `sv doctor` / `sv fix` self-healing, `SXSX` v1 hotswap capsules, and atomic `SEXFS2` CoW pre-upgrade snapshots with instant TXG rollback. |
| **Ansible / Sync Scripts** | `fleet` + `network_admin` | Multi-node `zima` ↔ `narwal` `X9` mounts, `SEXFS2` send/receive replication, Ed25519 Patchwork OTA rollouts, Headscale tailnet ACLs/routes/Wink tokens, and `sexdns` AdBlock/rewrites. |
| **Systemd Units & Cron** | `manifest` | Single `/system/server.toml` schema validated offline via `sex-ops check`, plus built-in `zima` (NAS) and `narwal` (VPS) presets. |

---

## Visual Showcase

### Pure-Glass Perimeter WebUI Over `zima` Wallpaper (Unobstructed Center, Authentic Dreamroot Mayan Glyphs & Neon Rings)

![sex-ops Pure-Glass WebUI zima preset](../../docs/assets/server/sex-ops/webui-zima.png)

### Dynamic `narwal` Public VPS Preset & Frosted-Glass Wallpaper Switch

![sex-ops Pure-Glass WebUI narwal preset](../../docs/assets/server/sex-ops/webui-narwal.png)

### Switchable Symbolic Vector Quick-Launch Drawer

![sex-ops Symbolic Vector App Launcher](../../docs/assets/server/sex-ops/webui-launch.png)

### Live `sv` CLI & `/system/server.toml` Validator Output

![sex-ops CLI Preview](../../docs/assets/server/sex-ops/cli-preview.png)

---

## Architecture

![sex-ops Architecture](../../docs/assets/server/sex-ops/architecture.svg)

```mermaid
flowchart LR
  subgraph Clients["Clients & Operator Surfaces"]
    Browser["Pure-Glass WebUI (GET /)"]
    API["REST + SSE + Web Terminal (/api/v1/*)"]
    CLI["CLI & TUI (serve | tui | sv | check)"]
  end

  subgraph Core["sex-ops Core (#![no_std], crates/sex-ops)"]
    Manifest["manifest.rs (/system/server.toml)"]
    Sup["supervisor.rs (Kahn DAG, Backoff, SXSX v1)"]
    Tel["telemetry.rs (Denim Slab, SMART, Collar)"]
    Web["webui.rs (Pure-Glass UI, Assets, SSE)"]
    Fleet["fleet.rs (X9, SEXFS2 Sync, Patchwork OTA)"]
    Net["network_admin.rs (Headscale, Wink, sexdns)"]
  end

  subgraph Backends["Execution Backends & Engines"]
    Drv["OpsBackend (simulated | host | pdx)"]
    Eng["8 PKU Engines (PKEY_1..8)"]
    Snaps["SEXFS2 CoW Snapshots & Fleet Peers"]
  end

  Browser --> Web
  API --> Web
  CLI --> Sup
  Manifest --> Sup
  Sup --> Tel
  Sup --> Fleet
  Sup --> Net
  Sup --> Drv
  Drv --> Eng
  Fleet --> Snaps
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the workspace binary (package: sex-ops-app, binary: sex-ops)
cargo build --locked --offline -p sex-ops-app --release

# 1. Start the Pure-Glass WebUI + REST/SSE control plane on http://127.0.0.1:8080/
cargo run -p sex-ops-app -- serve --bind 127.0.0.1:8080 --preset zima

# 2. Launch the interactive headless TUI shell
cargo run -p sex-ops-app -- tui --preset zima --no-color

# 3. Execute one-shot sv subcommands
cargo run -p sex-ops-app -- sv status --preset zima --no-color
cargo run -p sex-ops-app -- sv boot-plan --preset zima --no-color

# 4. Validate a /system/server.toml manifest offline
cargo run -p sex-ops-app -- check ./server.toml
```

Open **`http://127.0.0.1:8080/`** in your browser for the pure-glass workspace. Click **Wallpaper** in the top bar to toggle the background on/off, adjust glass opacity and blur sliders, switch between `zima` and `narwal`, enter a custom wallpaper URL, or upload a local image file.

### CLI Modes, Flags & Environment Variables

| Mode | Usage | Purpose |
| :--- | :--- | :--- |
| `serve` | `sex-ops serve [--bind ...] [--preset ...] [--config ...] [--auth-mode ...] [--auth-token ...] [--backend ...]` | Starts the embedded HTTP/1.1 WebUI, REST, SSE, and Web Terminal server. |
| `tui` | `sex-ops tui [--preset ...] [--config ...] [--backend ...] [--no-color]` | Interactive `sv(<host>)>` terminal shell over stdin/stdout. |
| `sv` | `sex-ops sv <command...> [--preset ...] [--config ...] [--backend ...] [--no-color]` | Runs a single `sv` supervisor/fleet/network/denim command and exits. |
| `check` | `sex-ops check <path-to-server.toml>` | Parses, validates PKU/routes/collar/deps, and prints the Kahn parallel boot DAG. |
| `--help` / `-h` | `sex-ops --help` | Prints usage summary and exits `0`. |

| CLI Flag | Env Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--bind <addr>` | — | `127.0.0.1:8080` | TCP listener address for `sex-ops serve`. |
| `--preset <name>` | — | `zima` | Built-in server preset (`zima` Home NAS or `narwal` Public VPS). |
| `--config <path>` | — | *(none)* | Path to a `/system/server.toml` manifest (overrides `--preset`). |
| `--auth-mode <mode>` | — | `none` | Auth policy for `/api/v1/*`: `none` or `multipass` (also accepts `shibari`). |
| `--auth-token <tok>` | `SEX_OPS_AUTH_TOKEN` | *(none)* | Expected Bearer/Shibari token secret when `--auth-mode multipass` is set (`--auth-token` overrides env). |
| `--backend <kind>` | — | `simulated` | Execution backend: `simulated`, `host` (`host-os`), or `pdx` (`sexos-pdx`). |
| `--no-color` | — | *(disabled)* | Disables ANSI escape colors in `tui` and `sv` output. |

> **Compile-time note:** `SEX_LAYOUT_SEED` is optionally read by `apps/sex-ops/build.rs` at compile time for section layout randomization. `sex-ops` does **not** read a runtime bind environment variable — always pass `--bind` on the CLI.

> **Important Distinction — `sex-ops sv` vs. OS-Level `sex-init` `sv`:**
> - **`sex-ops sv`** (this tool) manages the **8 Server Edition engines** (`sex-edge`, `sex-ops`, `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-agent`, `sex-comms`, `drag-vmm`) defined in **`/system/server.toml`**, adding `denim`, `snapshot`, `hotswap`, `routes`, `collar`, `fleet`, `net`, and `preset`.
> - **OS-level `sex-init` `sv`** (`crates/sex-init`, `servers/sexinit`, `spindle-shell`) manages **Ring-3 OS Protection Domains & desktop/login apps** via plain-text **`/system/sv.cfg`** (`up`/`down`/`config` + `--force` critical-service guards). See [SexOS Init & Supervisor Architecture](../../docs/INIT_RUNIT_ARCHITECTURE.md#31-single-plain-text-manifest-systemsvcfg).

---

## Runnable Use-Case Examples

### Use Case 1 — Pure-Glass WebUI, Live Preset Switch & Wallpaper Assets

Start `sex-ops serve`, inspect the active `zima` wallpaper, switch dynamically to `narwal` via REST, and confirm the rendered HTML updates its active preset and wallpaper URL:

```sh
BASE="http://127.0.0.1:8080"

# 1. Start the dashboard with the zima preset
sex-ops serve --bind 127.0.0.1:8080 --preset zima &

# 2. Verify pure-glass WebUI HTML, active wallpaper (WebP), and logo (PNG)
curl -sf "$BASE/" | grep -o 'zima-homarr-bg\.webp'
curl -sf -o /tmp/active-bg.webp "$BASE/api/v1/wallpaper/active"
curl -sf -o /tmp/xaebia-logo.png "$BASE/assets/server-wallpapers/xaebia-logo.png"

# 3. Switch live to the narwal VPS preset and verify updated active wallpaper
curl -sf -X POST "$BASE/api/v1/preset/narwal" | head -c 240
curl -sf "$BASE/" | grep -o 'narwal-homarr-bg\.webp'
```

### Use Case 2 — Export, Edit & Validate `/system/server.toml`

Generate a complete manifest from a built-in preset, validate it offline with `sex-ops check`, and boot `sex-ops serve` directly from that file:

```sh
# 1. Export canonical server.toml from the narwal preset
sex-ops sv manifest --preset narwal --no-color > /tmp/narwal-server.toml

# 2. Validate PKU keys (1..15), duplicate routes, collar rules, and Kahn DAG
sex-ops check /tmp/narwal-server.toml

# 3. Boot the control plane from the validated manifest
sex-ops serve --bind 127.0.0.1:8080 --config /tmp/narwal-server.toml
```

### Use Case 3 — Denim RAM Compression, `SEXFS2` Snapshot/Rollback & `sv doctor`

Run memory sweeps, lock in a `SEXFS2` CoW snapshot, test `sv collar` security auditing, and execute self-healing over either CLI or HTTP:

```sh
BASE="http://127.0.0.1:8080"

# CLI inspection
sex-ops sv denim --preset zima --no-color
sex-ops sv collar --preset zima --no-color

# HTTP: tune Denim policy, create a SEXFS2 snapshot, run doctor/fix, and execute sv in Web Terminal
curl -sf -X POST "$BASE/api/v1/engines/sex-media-srv/denim" \
  -H 'Content-Type: application/json' -d '{"policy":"AggressiveIdle"}'

curl -sf -X POST "$BASE/api/v1/snapshots" \
  -H 'Content-Type: application/json' -d '{"reason":"pre-maintenance"}'

curl -sf "$BASE/api/v1/doctor"
curl -sf -X POST "$BASE/api/v1/doctor/fix"
curl -sf -X POST "$BASE/api/v1/terminal/exec" \
  -H 'Content-Type: application/json' -d '{"command":"sv fleet"}'
```

### Use Case 4 — Multipass / Shibari Auth Protection & Tailnet Administration

Lock down all `/api/v1/*` routes using `SEX_OPS_AUTH_TOKEN` while keeping the static UI shell (`/`) and `/assets/*` wallpapers accessible to browsers:

```sh
export SEX_OPS_AUTH_TOKEN="mp_live_demo_token"
sex-ops serve --bind 127.0.0.1:8080 --preset zima --auth-mode multipass --backend host &

BASE="http://127.0.0.1:8080"

# Unauthenticated /api/v1/status returns 401; static UI & assets return 200
curl -i "$BASE/api/v1/status"
curl -sf -o /dev/null -w "%{http_code}\n" "$BASE/assets/server-wallpapers/zima-homarr-bg.webp"

# Authenticated API + 1-tap Wink tailnet token generation
curl -sf -H "Authorization: Bearer $SEX_OPS_AUTH_TOKEN" "$BASE/api/v1/status"
curl -sf -X POST -H "Authorization: Bearer $SEX_OPS_AUTH_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"user":"family","tags":"tag:mobile"}' \
  "$BASE/api/v1/network/tokens"
```

---

## HTTP, SSE, and `sv` Reference

### HTTP & SSE Endpoints

| Method | Endpoint | Behavior |
| :--- | :--- | :--- |
| `GET` | `/`, `/index.html` | Serves the dynamic pure-glass 6-tab Dashboard Workspace HTML with `STRICT_CSP` and `X-Frame-Options: DENY`. |
| `GET` | `/assets/server-wallpapers/{zima-homarr-bg.webp,narwal-homarr-bg.webp,xaebia-logo.png}` | Serves embedded WebP wallpapers (`image/webp`) and Xaebia logo (`image/png`); unknown paths return `404`. |
| `GET` | `/api/v1/wallpaper/{zima,narwal,active,logo}` | Serves preset, active-workspace, or logo image payloads (`404` on unknown asset). |
| `GET` | `/api/v1/auth/status` | Reports active auth policy (`mode`, `required`). |
| `GET` | `/api/v1/status`, `/api/v1/backend`, `/api/v1/manifest` | Host telemetry + Denim summary + SMART disks JSON, active backend info, and canonical TOML manifest. |
| `GET` / `POST` | `/api/v1/engines`, `/api/v1/engines/{name}/{start,stop,restart,toggle,denim,hotswap,vpn}` | Engine inspection, lifecycle control, Denim policy tuning, `SXSX` v1 hotswap, and VPN kill-switch updates. |
| `GET` / `POST` | `/api/v1/boot-plan`, `/api/v1/doctor`, `/api/v1/doctor/fix`, `/api/v1/routes`, `/api/v1/collar` | 3-wave Kahn DAG plan, diagnostics/auto-repair, route bindings, and PKU/VPN collar audit. |
| `GET` / `POST` | `/api/v1/snapshots`, `/api/v1/snapshots/{id}/rollback` | List/create `SEXFS2` CoW snapshots and execute atomic TXG rollback. |
| `GET` / `POST` | `/api/v1/fleet`, `/api/v1/fleet/x9/{id}/{remount,unmount}`, `/api/v1/fleet/replication/{id}/{trigger,toggle}`, `/api/v1/fleet/ota/{channel,stage,rollout,rollback}` | Multi-node `zima` ↔ `narwal` `X9` mounts, `SEXFS2` replication, and signed Patchwork OTA rollout. |
| `GET` / `POST` | `/api/v1/network`, `/api/v1/network/nodes/{id}/{approve-route,revoke-route,exit-node}`, `/api/v1/network/{tokens,acls}`, `/api/v1/network/dns/*` | Headscale node/route/ACL management, 1-tap Wink tokens, and `sexdns` AdBlock/rewrites. |
| `GET` / `POST` | `/api/v1/logs`, `/api/v1/terminal/exec`, `/api/v1/events`, `/api/v1/preset/{zima,narwal}` | Filtered event journal, ANSI-stripped Web Terminal `sv` execution, live SSE stream, and preset switching. |

### `sv` & `tui` Commands

`status` · `boot-plan` (`plan`) · `enable <engine>` · `disable <engine>` · `start <engine>` · `stop <engine>` · `restart <engine>` · `denim [sweep [eng] | policy <eng> <Pinned|Standard|AggressiveIdle|DeepFreeze>]` · `doctor` · `fix` · `snapshot [list | create [reason] | rollback <id>]` · `hotswap <engine>` · `routes` · `collar` · `fleet` · `net` (`network`) · `logs` (`journal`) · `manifest` · `preset <zima|narwal>` · `help` · `quit` (`exit`)

---

## Tests and Current Scope

### Automated Verification

```sh
cargo test --locked --offline -p sex-ops -p sex-ops-app
```

Verified passing **28/28** tests:
- `crates/sex-ops` (`19` unit tests): TOML round-trip & validation, Kahn DAG & cycle detection, backoff/quarantine/`doctor`/`fix`, `SXSX` v1 hotswap + `SEXFS2` rollback, Denim & collar audit, REST/SSE API, Multipass/Shibari auth, pure-glass perimeter `zima`/`narwal` HTML, drawer isolation, authentic 20-seal Dreamroot Mayan SVG glyphs & bar-and-dot numerals, embedded WebP/PNG delivery, and `404` boundary checks.
- `apps/sex-ops` (`7` unit tests + `2` `tests/suite_smoke.rs` integration tests): live TCP WebUI/REST/SSE round-trip, Multipass auth + Web Terminal over TCP, binary wallpaper/logo TCP delivery + `404`, temp TOML loading, pairwise-distinct suite ports, and concurrent 7-daemon smoke run.

### What Works Today and Current Scope

- **Single-binary `#![no_std]` core:** `crates/sex-ops` has zero external crate dependencies and `#![forbid(unsafe_code)]`; WebUI HTML/CSS/JS and Homarr wallpaper/logo assets are embedded directly via `include_bytes!`.
- **Selectable backends:** `--backend simulated` provides deterministic fleet/SMART state for testing and previewing; `--backend host` (`HostOsBackend`) uses real POSIX process metadata and host root volume descriptors; `--backend pdx` (`PdxIpcBackend`) constructs SexOS kernel PDX bridge frames when running under SexOS/Hermit.
- **Live SSE streaming:** `apps/sex-ops` streams real-time status and workspace events on `GET /api/v1/events` with optional Multipass `?token=` support for browser `EventSource`.
