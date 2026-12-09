<div align="center">

# SexOS Server & Cloud Suite

**Eight `#![no_std]` Rust engines, Ring-3 `sexinit` supervision, and `STROUS01` encrypted migration replacing ~86 Linux containers, 14 native daemons, and 80+ Caddy blocks across `zima` and `narwal` on one SASOS kernel.**

`Rust 2021` · `#![no_std]` Engines · `128 MiB Server ISO` · `PKU PKEY 1..8` · `STROUS01 AEAD` · `GPL-3.0-only`

[Components and Ports](#suite-components-and-default-ports) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Download and Quickstart](#download-and-quickstart) · [Use Cases](#runnable-use-case-workflows) · [Verification](#automated-verification-and-further-reading)

</div>

---

## Why the SexOS Server & Cloud Suite?

Self-hosting a full private cloud and media lab on Linux normally spreads state across Podman/Docker Compose, systemd units, Caddy reverse-proxy fragments, dual Headscale coordinators, `*Arr` stacks, Nextcloud/Immich databases, Matrix homeservers, Samba/NFS exports, and Homarr dashboards — consuming **6.2 GiB** on `zima` and **6.8 GiB** on `narwal`. The **SexOS Server & Cloud Suite** collapses all of those workloads into **8 cohesive `#![no_std]` Rust engines**, **Ring-3 `sexinit` domain supervision**, and **`sex-migrate` (`STROUS01`)** compiled from one workspace into a single `128 MiB` Server Edition image (`scripts/compose_edition.py` + `spec/editions.toml`).

- **Zero-overlap default loopback/LAN ports:** Every daemon binds its own verified port (`8080`, `8081/8082/5353`, `8084/4450`, `8085`, `8096`, `8097`, `8008`), so all 7 host daemons launch side-by-side out of the box.
- **Pure-glass control plane over your own Homarr wallpapers:** `sex-ops` serves a frosted-glass dashboard (`backdrop-filter: blur(18px) saturate(140%)`) over `zima` and `narwal` Homarr wallpapers with symbolic vector launcher buttons, neon health rings (`#00e5ff`, `#ff00ff`, `#ff9100`, `#00ff88`), and the SexOS Dreamroot Mayan Calendar (`GMT 584283`).
- **One-command 1:1 migration:** `sex-migrate` scans `zima` and `narwal` read-only, extracts Homarr `db.sqlite` media and custom CSS, seals 32 typed `ServerSlotKind` slots into an XChaCha20-Poly1305 `STROUS01` bundle, and emits a validated `/system/server.toml`.

---

## Suite Components and Default Ports

| Component | Default Port(s) / Target | Legacy Stack Replaced | Component README | Core Crate |
| :--- | :--- | :--- | :--- | :--- |
| **`sex-ops`** | `127.0.0.1:8080` (HTTP/WebUI/SSE) | Homarr, Cockpit, Portainer, Glances, Watchtower, systemd fleet | [apps/sex-ops/README.md](../apps/sex-ops/README.md) | [crates/sex-ops](../crates/sex-ops/README.md) |
| **`sex-edge`** | `8081` HTTP proxy, `8082` Admin, `5353` UDP DNS/mDNS | Caddy (80+ blocks), AdGuardHome, Headscale, DERP, RustDesk | [servers/sex-edge/README.md](../servers/sex-edge/README.md) | [crates/sex-edge](../crates/sex-edge/README.md) |
| **`sex-vault`** | `8084` HTTP (Quil/Files/S3/DAV/Gaze), `4450` SMB3 | Nextcloud, Immich, MinIO/S3, WebDAV/CalDAV, Samba/NFS | [servers/sex-vault/README.md](../servers/sex-vault/README.md) | `crates/sex-vault` |
| **`sex-acquire`** | `8085` HTTP (qBit v2, `*Arr`, Seerr) | qBittorrent, Qui, Sonarr/Radarr/Prowlarr/Lidarr/Bazarr/Jackett/Seerr, Gluetun | [servers/sex-acquire/README.md](../servers/sex-acquire/README.md) | `crates/sex-acquire` |
| **`sex-media-srv`** | `8096` HTTP (Jellyfin, Subsonic, OPDS, IPTV) | Jellyfin, Navidrome, Koito, Kavita, Audiobookshelf, Dispatcharr, Tracearr | [servers/sex-media-srv/README.md](../servers/sex-media-srv/README.md) | `crates/sex-media-srv` |
| **`sex-agent`** | `8097` HTTP (AI, Radicle, `drag-vmm`) | Eliza, Tether, Soma, Dograh voice, Dresby, Narhorn, Radicle, VMs | [servers/sex-agent/README.md](../servers/sex-agent/README.md) | `crates/sex-agent` |
| **`sex-comms`** | `8008` HTTP (Matrix v1.11 + WebRTC SFU) | Synapse, MAS, Coturn, LiveKit/SFU rooms, guest links | [servers/sex-comms/README.md](../servers/sex-comms/README.md) | `crates/sex-comms` |
| **`sex-migrate`** | CLI (`scan \| pack \| restore \| report`) | Ad-hoc tarballs, manual Compose/Caddy/SQLite copy scripts | [tools/sex-migrate/README.md](../tools/sex-migrate/README.md) | [crates/sex-multipass](../crates/sex-multipass/README.md) |
| **`sexinit`** | Ring-3 PDX `0x5000..0x5006` (`/system/sv.cfg`) | `runit` / Linux PID 1 init & service watchdog | [servers/sexinit/README.md](../servers/sexinit/README.md) | [crates/sex-init](../crates/sex-init/README.md) |

See [Zima & Narwal Live Migration Inventory](./migration/ZIMA_NARWAL_INVENTORY.md) for the complete 1:1 `zima`/`narwal` audit and [Init & Runit Architecture](./INIT_RUNIT_ARCHITECTURE.md) for the Ring-3 PDX init split.

---

## Visual Showcase

### Hero Control Plane — `sex-ops` Pure-Glass Over `zima` & `narwal` Homarr Wallpapers

![sex-ops Pure-Glass WebUI over zima wallpaper](assets/server/sex-ops/webui-zima.png)

![sex-ops Pure-Glass WebUI over narwal wallpaper](assets/server/sex-ops/webui-narwal.png)

![sex-ops Symbolic Vector Quick-Launch Tab](assets/server/sex-ops/webui-launch.png)

### Vault, Media, Acquisition, Comms & Agent WebUIs

![sex-vault Quil Cloud CRDT Workspace](assets/server/sex-vault/webui-quil.png)

![sex-vault Gaze Photo Library](assets/server/sex-vault/webui-gaze.png)

![sex-vault Unified Files, S3 & DAV View](assets/server/sex-vault/webui-files.png)

![sex-media-srv Brootlite Home](assets/server/sex-media-srv/webui-home.png)

![sex-media-srv Qupid Music Library](assets/server/sex-media-srv/webui-music.png)

![sex-media-srv Live TV & DVR Guide](assets/server/sex-media-srv/webui-livetv.png)

![sex-acquire Swingers VPN-Gated Downloads](assets/server/sex-acquire/webui-downloads.png)

![sex-acquire Seerr Request Portal](assets/server/sex-acquire/webui-requests.png)

![sex-comms Matrix & Encrypted Spaces](assets/server/sex-comms/webui-main.png)

![sex-comms WebRTC 4K60 SFU Video Call](assets/server/sex-comms/webui-video-call.png)

![sex-comms 1-Click Guest Pass Join](assets/server/sex-comms/webui-guest-join.png)

![sex-agent Autonomous Pollers, Radicle & drag-vmm Dashboard](assets/server/sex-agent/webui-dashboard.png)

### Migration, Edge Ingress & OS Init CLI Previews

![sex-migrate CLI Usage Preview](assets/server/sex-migrate/cli-help.png)

![sex-migrate zima Parity & RAM Savings Report](assets/server/sex-migrate/cli-report-zima.png)

![sex-edge CLI and Admin JSON Preview](assets/server/sex-edge/cli-preview.png)

![sexinit sv CLI Preview](assets/server/sex-init/cli-preview.png)

---

## Architecture

![SexOS Server & Cloud Suite Architecture](assets/server/suite/architecture.svg)

```mermaid
flowchart TB
  Clients["Clients & Tailnet Peers (Browser, Infuse, Matrix, WireGuard)"] --> Edge["sex-edge (:8081 HTTP, :8082 Admin, :5353 DNS/mDNS)"]
  Migrate["sex-migrate + sex-multipass (STROUS01 -> /system/server.toml)"] --> Ops["sex-ops (:8080 Pure-Glass WebUI + 3-wave Kahn DAG)"]
  Edge --> Ops
  Ops --> Vault["sex-vault (:8084 HTTP, :4450 SMB3)"]
  Ops --> Acquire["sex-acquire (:8085 VPN Kill-Switch)"]
  Ops --> Media["sex-media-srv (:8096 Jellyfin/Subsonic/IPTV)"]
  Ops --> Comms["sex-comms (:8008 Matrix + WebRTC SFU)"]
  Ops --> Agent["sex-agent (:8097 AI, Radicle, drag-vmm)"]
  Acquire -->|"SEXFS2 CoW Reflinks"| Media
  Init["sexinit / crates/sex-init (Ring-3 PDX 0x5000..0x5006, /system/sv.cfg)"] --> Ops
```

---

## Download and Quickstart

### 1. Build All Suite Binaries from Source

```sh
cargo build --locked --offline \
  -p sex-ops-app \
  -p sex-edge-server \
  -p sex-vault-server \
  -p sex-media-srv-server \
  -p sex-acquire-server \
  -p sex-comms-server \
  -p sex-agent-server \
  -p sex-migrate
```

### 2. Compose the `128 MiB` Server Edition Image (`compose_edition.py`)

`scripts/compose_edition.py` reads `spec/editions.toml` (`[edition.server]`, `budget_mib = 128`, `boot_services = ["*", "-sexgpu-nv"]`, `firmware = []`, and all 8 suite binaries in `programs`) and cuts a Server Edition root/ISO from a built `iso_root`:

```sh
# Inspect all edition sizes against spec/editions.toml without writing files
python3 scripts/compose_edition.py --report --root iso_root --manifest spec/editions.toml

# Compose Server Edition directory + boot.img + ISO
python3 scripts/compose_edition.py server --root iso_root --out /tmp/sexos-server-ed --boot-img --iso
```

### 3. Launch All 7 Host Daemons Concurrently on Default Loopback Ports

Each daemon defaults to a non-overlapping port (`sex-comms` reads `SEX_COMMS_BIND`, `SEX_COMMS_DATA_DIR`, and `SEX_COMMS_SERVER_NAME` env vars with zero CLI flags; `sex-vault`, `sex-media-srv`, `sex-acquire`, `sex-comms`, and `sex-agent` boot directly without `--help`):

```sh
# 1. Edge proxy + admin API + local DNS/mDNS (:8081 / :8082 / :5353)
./target/debug/sex-edge serve --http 127.0.0.1:8081 --admin 127.0.0.1:8082 --dns 127.0.0.1:15353 &

# 2. Pure-glass fleet control plane (:8080)
./target/debug/sex-ops serve --bind 127.0.0.1:8080 --preset zima &

# 3. Vault, Media, Acquire (VPN up), Comms & Agent
./target/debug/sex-vault --bind 127.0.0.1:8084 --data-dir /tmp/sex-vault-data &
./target/debug/sex-media-srv --bind 127.0.0.1:8096 --media-dir /tmp/sex-media &
./target/debug/sex-acquire --bind 127.0.0.1:8085 --downloads-root /tmp/sex-dl --vpn-up &
SEX_COMMS_BIND=127.0.0.1:8008 SEX_COMMS_DATA_DIR=/tmp/sex-comms ./target/debug/sex-comms &
./target/debug/sex-agent --bind 127.0.0.1:8097 &
```

Open **`http://127.0.0.1:8080/`** for the `sex-ops` Pure-Glass WebUI.

---

## Runnable Use-Case Workflows

### Workflow 1 — Migrate `zima` / `narwal` into `STROUS01` & Boot `sex-ops`

Scan a staged host root into JSON, seal an encrypted `STROUS01` bundle + `/system/server.toml` (including Homarr wallpapers and glass CSS), verify secrets in RAM-only Shibari without touching disk, and validate the manifest in `sex-ops`:

```sh
sex-migrate scan --host zima --root /tmp/zima-snapshot --out /tmp/zima-inv.json
sex-migrate pack --inventory /tmp/zima-inv.json --out /tmp/zima.trousseau --key-out /tmp/zima.key --server-toml /tmp/server.toml
sex-migrate restore --bundle /tmp/zima.trousseau --target /tmp/zima-verify --key-file /tmp/zima.key --verify-only
sex-ops check /tmp/server.toml
sex-ops serve --bind 127.0.0.1:8080 --config /tmp/server.toml
```

> **Zero-Secrets & Private `sexosdotfiles` Policy:** Real extracted secrets (private keys, WireGuard keys, Headscale preauth/noise keys, ACME keys, S3/DAV/Nextcloud/Immich/Jellyfin/Subsonic/`*Arr`/Torznab API keys, passwords, JWT/session/OAuth tokens, raw Homarr `db.sqlite` secret dumps) and sealed `.trousseau` bundles MUST be written **only** to private `sexosdotfiles` and/or sealed into Leeloo Multipass Server Trousseau (`STROUS01`), **never** committed or tracked in the public `Xaebia/sexos` repository. Public inventory and documentation (`docs/migration/ZIMA_NARWAL_INVENTORY.md`, READMEs, CLI previews, and diagrams) contain strictly sanitized structural metadata (`<REDACTED>` / `<REDACTED_IN_MULTIPASS>` placeholders).

### Workflow 2 — Shibari-Protected Edge Proxy to VPN-Gated Acquisition, Media & Vault

Register a Shibari-gated `sex-edge` route on `:8082`, mint a Multipass session token, confirm `sex-acquire` enforces `KillSwitch::Strict` on `:8085`, ingest finished media into `sex-media-srv` on `:8096`, and inspect `sex-vault` health on `:8084`:

```sh
# Wire sex-edge route -> sex-vault (:8084) with Shibari policy
curl -sf -X POST http://127.0.0.1:8082/api/v1/routes \
  -d '{"id":"vault-lan","host":"vault.zima.lan","upstream":"tcp://127.0.0.1:8084","shibari_policy":"family"}'

# Check fail-closed VPN status on sex-acquire & catalog on sex-media-srv
curl -sf http://127.0.0.1:8085/api/acquire/status
curl -sf http://127.0.0.1:8096/System/Info/Public
curl -sf http://127.0.0.1:8084/api/health/storage
```

### Workflow 3 — Matrix/WebRTC Guest Pass, `drag-vmm` Control & OS `sexinit` Recovery

Check `sex-comms` homeserver readiness (`:8008`), inspect `sex-agent` + `drag-vmm` status (`:8097`), and run Ring-3 OS init checks (`crates/sex-init`) alongside `sex-ops sv doctor`:

```sh
curl -sf http://127.0.0.1:8008/healthz
curl -sf http://127.0.0.1:8097/api/status
sex-ops sv doctor --preset zima --no-color
cargo test --locked --offline -p sex-init
```

---

## Automated Verification and Further Reading

```sh
# Verify all 17 suite/component/crate docs, visuals, ports, and live CLIs
python3 scripts/verify_server_suite_docs.py --check-live-cli -v

# Check bare-metal Ring-3 sexinit target & #![no_std] sex-multipass crate
cargo check --locked --offline -p sex-multipass --no-default-features
cargo check --locked --offline -p sexinit --target x86_64-unknown-none

# Run full opaque-box Server & Cloud Suite E2E verification
python3 tests/e2e_server_suite/run_e2e.py --tier all -v
```

- **Directory Index:** [servers/README.md](../servers/README.md)
- **Live Host Inventory:** [docs/migration/ZIMA_NARWAL_INVENTORY.md](./migration/ZIMA_NARWAL_INVENTORY.md)
- **OS Init & Runit Split:** [docs/INIT_RUNIT_ARCHITECTURE.md](./INIT_RUNIT_ARCHITECTURE.md)
- **Edition Composition Spec:** [docs/EDITIONS.md](./EDITIONS.md)
