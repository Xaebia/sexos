<div align="center">

# `servers/` — SexOS Server & Cloud Suite & Ring-3 Protection Domains

**Directory index uniting the 8 `#![no_std]` Server & Cloud Suite engines, `sex-migrate` (`STROUS01`), and the Ring-3 `sex-pdx` OS service domains.**

`Rust 2021` · `#![no_std]` Daemons · `PKU PKEY 1..8` · `sex-pdx IPC` · `GPL-3.0-only`

[Server & Cloud Suite](#server-and-cloud-suite-engines) · [Visual Preview](#visual-preview) · [Architecture](#architecture) · [Ring-3 OS Domains](#ring-3-os-init-and-sex-pdx-domains) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples)

</div>

---

## Overview

The `servers/` tree hosts both the **SexOS Server & Cloud Suite** daemons (`sex-edge`, `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-comms`, `sex-agent` — paired with `apps/sex-ops` and `tools/sex-migrate`) and the **Ring-3 OS protection domains** supervised by [servers/sexinit](./sexinit/README.md) over `sex-pdx`. Every server builds out of one Cargo workspace and links into the `128 MiB` Server Edition image defined in [spec/editions.toml](../spec/editions.toml).

For the full suite narrative, edition composition guide, and WebUI gallery, see **[docs/SERVER_CLOUD_SUITE.md](../docs/SERVER_CLOUD_SUITE.md)**.

---

## Server and Cloud Suite Engines

| Component | Location & README | Default Port(s) | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **`sex-edge`** | [servers/sex-edge/README.md](./sex-edge/README.md) ([core](../crates/sex-edge/README.md)) | `8081` HTTP, `8082` Admin, `5353` DNS/mDNS | TLS/HTTP reverse proxy, Shibari/Multipass auth, split-horizon DNS, Headscale, DERP, RustDesk relay |
| **`sex-ops`** | [apps/sex-ops/README.md](../apps/sex-ops/README.md) ([core](../crates/sex-ops/README.md)) | `8080` HTTP/WebUI/SSE | Pure-glass dashboard over `zima`/`narwal` wallpapers, 3-wave Kahn DAG `/system/server.toml`, Denim, `SEXFS2` snapshots |
| **`sex-vault`** | [servers/sex-vault/README.md](./sex-vault/README.md) | `8084` HTTP, `4450` SMB3 | Quil Cloud CRDT docs, unified Files, S3 object store, WebDAV/CalDAV/CardDAV, Gaze photos, SMART health |
| **`sex-acquire`** | [servers/sex-acquire/README.md](./sex-acquire/README.md) | `8085` HTTP (`--vpn-up`) | Fail-closed VPN kill-switch, qBittorrent v2 API, `*Arr` automation, Torznab/RSS, Seerr, Bazarr |
| **`sex-media-srv`** | [servers/sex-media-srv/README.md](./sex-media-srv/README.md) | `8096` HTTP | Jellyfin-compatible video, OpenSubsonic/Koito music, OPDS/Kavita/ABS books, IPTV/DVR, Tracearr |
| **`sex-comms`** | [servers/sex-comms/README.md](./sex-comms/README.md) | `8008` HTTP | Matrix v1.11 homeserver, E2EE WebRTC SFU rooms, 1-click guest passes, `state.json` persistence |
| **`sex-agent`** | [servers/sex-agent/README.md](./sex-agent/README.md) | `8097` HTTP | Eliza/Tether/Soma gateway, Dograh voice, cron/pollers, Radicle Git HTTP, `drag-vmm` DeepFreeze |
| **`sex-migrate`** | [tools/sex-migrate/README.md](../tools/sex-migrate/README.md) ([sex-multipass](../crates/sex-multipass/README.md)) | CLI (`scan \| pack \| restore \| report`) | Read-only `zima`/`narwal` scanner, Homarr SQLite extractor, `STROUS01` XChaCha20-Poly1305 bundler |
| **`sexinit`** | [servers/sexinit/README.md](./sexinit/README.md) ([core](../crates/sex-init/README.md)) | PDX `0x5000..0x5006` | Bare-metal Ring-3 OS init supervisor over `/system/sv.cfg` (4-wave DAG, 20 Hz backoff, `sv doctor`/`fix`) |

- **Sanitized Migration Audit:** [docs/migration/ZIMA_NARWAL_INVENTORY.md](../docs/migration/ZIMA_NARWAL_INVENTORY.md)
- **Init & Supervisor Split:** [docs/INIT_RUNIT_ARCHITECTURE.md](../docs/INIT_RUNIT_ARCHITECTURE.md)

---

## Visual Preview

### Unified Suite 4-Band Architecture

![SexOS Server & Cloud Suite Architecture](../docs/assets/server/suite/architecture.svg)

### `sex-ops` Pure-Glass Workspaces (`zima` & `narwal`), `sex-migrate` Report & Engine Previews

![sex-ops Pure-Glass WebUI zima preset](../docs/assets/server/sex-ops/webui-zima.png)

![sex-ops Pure-Glass WebUI narwal preset](../docs/assets/server/sex-ops/webui-narwal.png)

![sex-vault Quil Cloud CRDT Workspace](../docs/assets/server/sex-vault/webui-quil.png)

![sex-media-srv Brootlite Home](../docs/assets/server/sex-media-srv/webui-home.png)

![sex-migrate zima Report](../docs/assets/server/sex-migrate/cli-report-zima.png)

---

## Architecture

```mermaid
flowchart LR
  Edge["servers/sex-edge (:8081/:8082/:5353)"] --> Ops["apps/sex-ops (:8080, /system/server.toml)"]
  Migrate["tools/sex-migrate (STROUS01)"] --> Ops
  Init["servers/sexinit (PDX /system/sv.cfg)"] --> Ops
  Ops --> Vault["servers/sex-vault (:8084/:4450)"]
  Ops --> Acquire["servers/sex-acquire (:8085)"]
  Ops --> Media["servers/sex-media-srv (:8096)"]
  Ops --> Comms["servers/sex-comms (:8008)"]
  Ops --> Agent["servers/sex-agent (:8097)"]
```

---

## Ring-3 OS Init and `sex-pdx` Domains

Alongside the Server & Cloud Suite, `servers/` contains the core SexOS Ring-3 protection domains started by `BOOT_DAG` and supervised by [servers/sexinit](./sexinit/README.md):

| Domain Group | Directories | Role |
| :--- | :--- | :--- |
| **Init & Policy** | `sexinit`, `collar`, `denim`, `cufflinks`, `patchwork`, `saddle`, `tuxedo` | Ring-3 service supervision, PKU/VPN capability collar, LZ4 slab compression, Ed25519 OTA, and kernel policy |
| **Shell, Display & UI** | `silk-shell`, `silkbar`, `sexdisplay`, `sexinput`, `sexbell`, `ui` | Compositor, status bar, HID input, notifications, and shell surface |
| **Storage, Net & Hardware** | `sexfiles`, `sexstore`, `sext`, `sexnet`, `sexusb`, `sexuvc`, `sexacpi`, `sexgpu-nv` | `SEXFS2` storage, demand paging, VirtIO/network, USB/UVC, ACPI, and optional GPU PD |
| **Productivity Apps** | `quil`, `linen`, `sexshop` | Document editor, browser/viewer, and system storefront domains |

---

## Quickstart

```sh
# Build the host Server & Cloud Suite binaries
cargo build --locked --offline \
  -p sex-ops-app -p sex-edge-server -p sex-vault-server \
  -p sex-media-srv-server -p sex-acquire-server -p sex-comms-server \
  -p sex-agent-server -p sex-migrate

# Verify bare-metal Ring-3 sexinit compilation and #![no_std] init unit tests
cargo check --locked --offline -p sexinit --target x86_64-unknown-none
cargo test --locked --offline -p sex-init
```

---

## Runnable Use-Case Examples

### Use Case 1 — Validate a Server Edition Preset and Boot Plan

```sh
# Inspect the 3-wave Kahn boot plan and check PKU/route invariants for zima
cargo run --locked --offline -p sex-ops-app -- sv boot-plan --preset zima --no-color
cargo run --locked --offline -p sex-ops-app -- sv manifest --preset zima --no-color > /tmp/zima-server.toml
cargo run --locked --offline -p sex-ops-app -- check /tmp/zima-server.toml
```

### Use Case 2 — Verify `sex-migrate` Parity & Suite Documentation Integrity

```sh
# Print live zima and narwal memory-savings reports
cargo run --locked --offline -p sex-migrate -- report --host zima
cargo run --locked --offline -p sex-migrate -- report --host narwal

# Audit all suite docs, visual assets, ports, and live CLIs
python3 scripts/verify_server_suite_docs.py --check-live-cli -v
```
