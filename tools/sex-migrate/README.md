<div align="center">

# `sex-migrate` — Server Migration CLI for `zima` & `narwal`

**Zero-disruption Linux-to-SexOS migration CLI scanning Podman, systemd, Caddy, Headscale, `*Arr`, mounts, and Homarr SQLite into encrypted `STROUS01` Server Trousseau bundles.**

`Rust 2021` · `4 Subcommands` · `32 ServerSlotKind Slots` · `XChaCha20-Poly1305` · `GPL-3.0-only`

[Why `sex-migrate`](#why-sex-migrate) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Download and Quickstart](#download-and-quickstart) · [CLI and Flag Reference](#cli-and-flag-reference) · [Use Cases](#runnable-use-case-examples) · [STROUS01 Mapping](#strous01-32-serverslotkind-mapping-summary) · [Tests](#tests-and-current-scope)

</div>

---

## Why `sex-migrate`?

Migrating production homelab and VPS hosts normally means hand-copying dozens of `docker-compose.yml` files, Quadlet/systemd units, Caddy reverse-proxy snippets, Headscale databases, `*Arr` XML/YAML configs, cron jobs, and `/etc/fstab` mounts while praying no plaintext API key or WireGuard `PrivateKey` leaks onto disk. **`sex-migrate`** automates the entire pipeline read-only from legacy Linux into a single authenticated **`STROUS01`** Server Trousseau powered by [crates/sex-multipass](../../crates/sex-multipass/README.md) and emits a validated `/system/server.toml` manifest for [apps/sex-ops](../../apps/sex-ops/README.md).

| Legacy Host Footprint | Replaced By SexOS Native Stack | Memory Footprint |
| :--- | :--- | :--- |
| **`zima`** (`primary_media_nas` — 30 containers, 6 native services, Caddy LAN, Btrfs/NFS/SMB, Homarr `Xaebia`) | `sex-media-srv` + `sex-vault` + `sex-acquire` + `sex-edge` + `sex-ops` + `sex-agent` + `drag-vmm` | `6215 MiB -> 424 MiB` (**Saved `5791 MiB` / `93.2%`**) |
| **`narwal`** (`edge_gateway` — 56 containers, 62 Caddy blocks, dual Headscale, Nextcloud, Matrix, 7 crons / 6 timers) | `sex-edge` + `sex-multipass` + `sex-vault` + `sex-media-srv` + `sex-acquire` + `sex-comms` + `sex-ops` + `sex-agent` | `6800 MiB -> 496 MiB` (**Saved `6304 MiB` / `92.7%`**) |

See the complete sanitized read-only host audit in [docs/migration/ZIMA_NARWAL_INVENTORY.md](../../docs/migration/ZIMA_NARWAL_INVENTORY.md) and the full suite overview in [docs/SERVER_CLOUD_SUITE.md](../../docs/SERVER_CLOUD_SUITE.md).

---

## Visual Showcase

### Real `sex-migrate --help` Usage Output

![sex-migrate CLI Help Preview](../../docs/assets/server/sex-migrate/cli-help.png)

### Dry-Run Pipeline (`scan` -> `pack` -> `restore --verify-only`)

![sex-migrate Dry-Run Scan, Pack, and Verify-Only Restore](../../docs/assets/server/sex-migrate/cli-scan.png)

### Live Migration Parity & Memory Savings Reports (`zima` & `narwal`)

![sex-migrate report for zima](../../docs/assets/server/sex-migrate/cli-report-zima.png)

![sex-migrate report for narwal](../../docs/assets/server/sex-migrate/cli-report-narwal.png)

---

## Architecture

![sex-migrate and sex-multipass Architecture](../../docs/assets/server/sex-migrate/architecture.svg)

```mermaid
flowchart LR
  Hosts["Legacy Hosts (zima / narwal / --root / --snapshot)"] --> Scan["scanner.rs + sqlite.rs (Homarr B-tree)"]
  Scan --> Inv["MigrationInventory v2 (optional secret redaction)"]
  Inv --> Pack["packer.rs (32 ServerSlotKind + server.toml)"]
  Pack --> Bundle["STROUS01 AEAD Bundle (XChaCha20-Poly1305)"]
  Bundle --> Restore["restore (--target | --verify-only -> shibari::Keeper)"]
  Inv --> Report["report.rs (Parity + Drift Diagnostics)"]
```

---

## Download and Quickstart

### Build from Source

```sh
# Build the standalone sex-migrate binary
cargo build --locked --offline -p sex-migrate --release

# Inspect CLI subcommands and usage
cargo run --locked --offline -p sex-migrate -- --help

# Print baseline migration & RAM savings reports
cargo run --locked --offline -p sex-migrate -- report --host zima
cargo run --locked --offline -p sex-migrate -- report --host narwal
```

### Fast Dry-Run Verification Against a Root Fixture

```sh
# 1. Scan a local root snapshot into a JSON inventory
sex-migrate scan --host zima --root /tmp/zima-root --out /tmp/zima-inv.json

# 2. Seal the inventory into an encrypted STROUS01 bundle + server.toml + 24-word key
sex-migrate pack --inventory /tmp/zima-inv.json --out /tmp/zima.trousseau --key-out /tmp/zima.key --server-toml /tmp/server.toml

# 3. Cryptographically verify all AEAD chunks and Shibari secrets without writing to disk
sex-migrate restore --bundle /tmp/zima.trousseau --target /tmp/zima-restore --key-file /tmp/zima.key --verify-only
```

---

## CLI and Flag Reference

`sex-migrate` exposes **4 subcommands** (`scan`, `pack`, `restore`, `report`), **19 CLI flags**, and **zero runtime `SEX_*` environment variables** (`tools/sex-migrate/build.rs` checks `SEX_LAYOUT_SEED` at compile time, and the unredacted output guard optionally honors `SEXOS_DOTFILES_DIR` to override the private `sexosdotfiles` destination directory). Exit code is `0` on success and `1` on error.

### Subcommands

| Subcommand | Purpose | Required Flags |
| :--- | :--- | :--- |
| `scan` | Read-only host/snapshot/filesystem inspection (`MigrationInventory` `schema_version = 2`). | `--host zima\|narwal` |
| `pack` | Maps inventory 1:1 into `ServerSlotKind` `1..=32`, seals `STROUS01` AEAD bundle, and writes `server.toml`. | `--inventory`, `--out` |
| `restore` | Opens/verifies `STROUS01` bundle, loads secrets into `shibari::Keeper`, and optionally restores files. | `--bundle`, `--target`, and `--phrase` or `--key-file` |
| `report` | Prints static baseline or dynamic `--inventory`-backed parity table and drift diagnostics. | `--host zima\|narwal` |

### Complete 19-Flag Reference

| Flag | Subcommand(s) | Default / Behavior |
| :--- | :--- | :--- |
| `--help` / `-h` | *(global)* | Prints usage summary to stdout and exits `0`. |
| `--host zima\|narwal` | `scan`, `report` | Required host profile (`zima` -> `primary_media_nas`, `narwal` -> `edge_gateway`). |
| `--root <dir>` | `scan` | Local filesystem root to scan; defaults to `/` if neither SSH nor snapshot mode is selected. |
| `--ssh [<target>]` | `scan` | Live read-only `ssh -o BatchMode=yes` collector (`python3 -`); bare flag defaults target to `host`. |
| `--ssh-jump <jump>` | `scan` | SSH jump host (`-J`); auto-defaults to `narwal` when `--host` is `zima` and target is `zima`. |
| `--snapshot <dir>` | `scan` | Offline replay of a previously saved snapshot (`snapshot.json` or `files/` tree). |
| `--save-snapshot <dir>` | `scan` | Saves raw remote `snapshot.json`, `files/...`, and `homarr_media/...` during SSH scan. |
| `--include-homarr-media` | `scan` | Explicitly includes Homarr `db.sqlite` wallpapers, logos, and custom glass CSS (default: enabled). |
| `--no-homarr-media` | `scan` | Disables Homarr media blob extraction from `db.sqlite` during `scan`. |
| `--redact` | `scan` | Scrubs sensitive keys/tokens/passwords to `<REDACTED>` while keeping non-secret config vars. |
| `--out <path>` | `scan`, `pack` | Writes JSON inventory (`scan`) or `STROUS01` bundle (`pack`); omits `--out` in `scan` to print JSON to stdout. |
| `--inventory <json>` | `pack`, `report` | Path to `MigrationInventory` JSON (`pack` requires it; `report` switches to dynamic parity + drift audit). |
| `--phrase <24 words>` | `pack`, `restore` | Space-separated 24-word BIP-39 recovery key (`pack` auto-generates from `/dev/urandom` if omitted). |
| `--key-file <path>` | `pack`, `restore` | Path containing either exact 32 raw key bytes or a UTF-8 24-word BIP-39 phrase. |
| `--key-out <path>` | `pack` | Writes the 24-word BIP-39 recovery phrase (with trailing newline) to `<path>`. |
| `--server-toml <path>` | `pack` | Destination path for generated `/system/server.toml`; defaults to `<out_dir>/server.toml`. |
| `--bundle <path>` | `restore` | Input `STROUS01` Server Trousseau file to decrypt/verify. |
| `--target <dir>` | `restore` | Target restoration root directory (required even alongside `--verify-only`). |
| `--verify-only` | `restore` | Verifies every AEAD chunk, 240B safe path, and Shibari knot in RAM without writing files to disk. |

> **Note on live SSH & Homarr extraction:** `scanner.rs` wraps remote commands in `sh -c '...'` so `narwal`'s `fish` shell works cleanly, and `sqlite.rs` reads `/opt/homarr/db/db.sqlite` using a pure-Rust SQLite3 B-tree/overflow-page parser with zero `sqlite3` binary dependency and zero writes to `integrationSecret`.

---

## Runnable Use-Case Examples

### Use Case 1 — End-to-End `zima` Migration Dry-Run & `sex-ops check` Validation

Scan a `zima` filesystem root, seal it into a `STROUS01` bundle alongside a generated `/system/server.toml`, validate that manifest with `sex-ops check`, and inspect the dynamic inventory report:

```sh
# 1. Scan the staged zima root tree into JSON
sex-migrate scan --host zima --root /tmp/zima-snapshot --out /tmp/zima-inventory.json

# 2. Pack STROUS01 bundle + generate server.toml + save 24-word BIP-39 recovery phrase
sex-migrate pack \
  --inventory /tmp/zima-inventory.json \
  --out /tmp/zima.trousseau \
  --key-out /tmp/zima.phrase \
  --server-toml /tmp/zima-server.toml

# 3. Validate generated manifest against sex-ops PKU, DAG, and collar invariants
sex-ops check /tmp/zima-server.toml

# 4. Print dynamic inventory parity & drift diagnostics
sex-migrate report --host zima --inventory /tmp/zima-inventory.json
```

### Use Case 2 — `narwal` Edge Gateway Pack with Explicit 24-Word BIP-39 Recovery

Seal a `narwal` inventory (covering 62 Caddy blocks, dual Headscale + Headplane, Nextcloud, `*Arr`, RustDesk, XMetaspace, crons, and timers) using an explicit BIP-39 phrase and verify every secret slot in RAM only:

```sh
# 1. Scan narwal root snapshot
sex-migrate scan --host narwal --root /tmp/narwal-snapshot --out /tmp/narwal-inventory.json

# 2. Pack with a supplied 24-word recovery phrase
PHRASE="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon art"
sex-migrate pack --inventory /tmp/narwal-inventory.json --out /tmp/narwal.trousseau --phrase "$PHRASE"

# 3. Zero-disk cryptographic verification into Shibari RAM-only Keeper
sex-migrate restore --bundle /tmp/narwal.trousseau --target /tmp/narwal-verify --phrase "$PHRASE" --verify-only
```

### Use Case 3 — Cold Recovery from Raw 32-Byte Key File to Staging Root

Restore an encrypted `STROUS01` Server Trousseau onto a clean target directory using a raw 32-byte key file (for automated KMS/provisioning pipelines), then inspect the restored `/system/server.toml` and engine slots:

```sh
# 1. Pack using a raw 32-byte binary key file
sex-migrate pack --inventory /tmp/zima-inventory.json --out /tmp/zima-kms.trousseau --key-file /tmp/raw-32bytes.key

# 2. Restore verified /system/server.toml and /system/server/* slots into staging directory
sex-migrate restore --bundle /tmp/zima-kms.trousseau --target /tmp/sexos-staging --key-file /tmp/raw-32bytes.key

# 3. Verify restored server.toml boots cleanly under sex-ops
sex-ops check /tmp/sexos-staging/system/server.toml
```

*(For live read-only SSH collection from `zima` or `narwal`, combine `--host zima` with `--ssh` [auto-jumping via `narwal`] or `--host narwal --ssh`, optionally adding `--save-snapshot` and `--redact` as documented in the flag table above.)*

---

## `STROUS01` 32 `ServerSlotKind` Mapping Summary

`packer.rs` maps every discovered service, route, mount, timer, secret, and Homarr theme 1:1 into the 32 typed `ServerSlotKind` variants (`#[repr(u16)]`, tags `1..=32`) defined in [crates/sex-multipass](../../crates/sex-multipass/README.md):

| Tag Range | `ServerSlotKind` Variants | Secret / Shibari Handling |
| :--- | :--- | :--- |
| **`1..=12`** | `ServerConfig`, `AcmeAccount`, `TlsCert`, `HeadscaleNodeKey`, `HeadscalePreauthKey`, `HeadscaleAcl`, `WireGuardEgress`, `S3Credentials`, `DavAccount`, `ArrIndexerKey`, `IptvCredentials`, `RadicleIdentity` | Tags `2, 4, 5, 7, 8, 9, 10, 11, 12` carry `SLOT_FLAG_SECRET \| SLOT_FLAG_SHIBARI_ONLY` and load strictly into RAM-only `shibari::Keeper` (tag `3` `TlsCert` carries `SLOT_FLAG_SECRET` only, `is_shibari_by_default() == false`). |
| **`13..=24`** | `WatchScrobbleIndex`, `ImmichAlbumIndex`, `EngineManifest`, `ContainerUnit`, `SystemdUnit`, `CronJob`, `StorageTopology`, `FirewallPolicy`, `HeadscaleInstance`, `GluetunVpn`, `RustDeskRelay`, `MatrixXMeta` | Tags `16, 21..=24` also carry `SLOT_FLAG_SECRET \| SLOT_FLAG_SHIBARI_ONLY`. Captures unit definitions, firewall rules, dual Headscale configs, VPN configs, RustDesk relay keys, and Matrix/MAS state. |
| **`25..=32`** | `CloudOffice`, `MediaReaderStack`, `TorrentControl`, `HomarrBoard`, `HomarrMedia`, `OpsTelemetry`, `AgentWorkload`, `StaticSite` | Tags `25, 26, 27, 31` also carry `SLOT_FLAG_SECRET \| SLOT_FLAG_SHIBARI_ONLY`. Captures Nextcloud/Collabora, Jellyfin/Navidrome/ABS/Kavita, qBit/Qui, Homarr frosted-glass CSS + media blobs, telemetry, and static Caddy sites. |

> **Zero-Secrets & Private `sexosdotfiles` Policy:** Real extracted secrets (private keys, WireGuard keys, Headscale preauth/noise keys, ACME keys, S3/DAV/Nextcloud/Immich/Jellyfin/Subsonic/`*Arr`/Torznab API keys, passwords, JWT/session/OAuth tokens, raw Homarr `db.sqlite` secret dumps) and sealed `.trousseau` bundles MUST be written **only** to private `sexosdotfiles` and/or sealed into Leeloo Multipass Server Trousseau (`STROUS01`), **never** committed or tracked in the public `Xaebia/sexos` repository. Public inventory and documentation (`docs/migration/ZIMA_NARWAL_INVENTORY.md`, READMEs, CLI previews, and diagrams) contain strictly sanitized structural metadata (`<REDACTED>` / `<REDACTED_IN_MULTIPASS>` placeholders).

---

## Tests and Current Scope

### Automated Verification

```sh
cargo test --locked --offline -p sex-multipass -p sex-migrate
```

Verified passing **66/66** tests (`20` unit + `8` `link_fixtures` (`28`) in `sex-multipass`; `18` lib unit + `5` bin unit + `15` `integration` (`38`) in `sex-migrate`), covering:
- Pure-Rust Homarr SQLite B-tree extraction (wallpapers, logo PNG, custom frosted-glass CSS, zero secret leakage).
- 100% 1:1 inventory coverage across `zima` (30 containers, native units, Caddy, AdGuard, Btrfs/SMB/NFS, IPTV, Radicle) and `narwal` (56 containers, 62 Caddy blocks, dual Headscale, Nextcloud, Matrix/XMetaspace, crons/timers).
- `STROUS01` 76-byte header, XChaCha20-Poly1305 chunk integrity, BIP-39 24-word & raw 32-byte key recovery, `<= 240`-byte safe path enforcement, and zero-disk `--verify-only` Shibari verification.
- Dynamic `report --inventory` parity & drift diagnostics plus generated `server.toml` compatibility with `sex-ops check`.

### Related Documentation

- **Core `#![no_std]` Crypto & Headscale Crate:** [crates/sex-multipass/README.md](../../crates/sex-multipass/README.md)
- **Live `zima` & `narwal` Inventory:** [docs/migration/ZIMA_NARWAL_INVENTORY.md](../../docs/migration/ZIMA_NARWAL_INVENTORY.md)
- **Server & Cloud Suite Overview:** [docs/SERVER_CLOUD_SUITE.md](../../docs/SERVER_CLOUD_SUITE.md)
- **Server Control Plane (`sex-ops`):** [apps/sex-ops/README.md](../../apps/sex-ops/README.md)
