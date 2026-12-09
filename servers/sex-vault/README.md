<div align="center">

# `sex-vault` — Engine 5: Unified Cloud, S3, Photos & NAS

**One `#![no_std]` Rust binary replacing Nextcloud, Collabora, MinIO, Immich, Radicale, and Samba.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-vault`) · `HTTP :8084` · `Opt-In SMB3 :4450` · `GPL-3.0-only`

[Why `sex-vault`](#why-sex-vault) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [API Reference](#http-s3-dav--smb3-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-vault`?

Self-hosting a personal cloud traditionally means maintaining half a dozen heavy runtime stacks, databases, and reverse proxies. **`sex-vault`** collapses the entire storage, collaboration, photo, and file-sharing plane into a single deterministic Rust engine backed by `SEXFS2` CoW revisions and `DiskObjectStorage`.

| Legacy Stack Replaced | `sex-vault` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Nextcloud + Collabora** | `quil_cloud` | RGA rich-text Markdown CRDT, Abacus cell-level LWW spreadsheets (`A1`), live peer presence, anchored comments, `SEXFS2` revision snapshots, and expiring Multipass guest shares (`mp_*`). |
| **MinIO / S3 Gateway** | `s3` + `DiskObjectStorage` | S3 XML v2 (`ListBuckets`, `ListObjectsV2` with `prefix`/`delimiter`/pagination), `PutObject`/`GetObject`/`Head`/`Delete`, byte-range `206 Partial Content`, multipart upload, and AWS SigV4 verification. |
| **Immich Photo Cloud** | `gaze_web` | SHA-256 deduplicated asset ingest, monthly/daily timeline buckets, WebP/AVIF thumbnail cache planning, smart text & embedding search, people clusters, and shared albums. |
| **WebDAV / CalDAV / CardDAV** | `dav` | Zero-config `/dav/files/`, `/caldav/personal/`, and `/carddav/contacts/` collections supporting `OPTIONS`, `PROPFIND`, `MKCOL`, `GET`, `PUT`, `DELETE`, and `REPORT` (`207 Multi-Status`). |
| **Samba (`smbd`)** | `smb3` *(opt-in)* | SMB 3.1.1 Direct-TCP server exposing `zima` default shares (`media`, `photos`, `cloud`) authenticated via Shibari HMAC tokens when `--smb-bind` or `SEX_VAULT_SMB_BIND` is set. |
| **SMART / Snapshot Cron** | `storage_health` | NVMe/SATA SMART fleet severity monitoring, `SEXFS2` snapshot retention scheduling, and `X9` remote mount policy enforcement. |

---

## Visual Showcase

### Quil Cloud CRDT Editor, Live Presence & `SEXFS2` Snapshots

![sex-vault Quil Cloud WebUI](../../docs/assets/server/sex-vault/webui-quil.png)

### Vault Files & S3 Object Bridge (`cloud`, `photos`, `media`)

![sex-vault Files and S3 WebUI](../../docs/assets/server/sex-vault/webui-files.png)

### Gaze Photo Cloud Timeline & Albums

![sex-vault Gaze Photos WebUI](../../docs/assets/server/sex-vault/webui-gaze.png)

### Storage Health & `SEXFS2` Telemetry

![sex-vault Storage Health WebUI](../../docs/assets/server/sex-vault/webui-health.png)

### Live HTTP / S3 API Preview

![sex-vault CLI and API Preview](../../docs/assets/server/sex-vault/cli-preview.png)

---

## Architecture

![sex-vault Architecture](../../docs/assets/server/sex-vault/architecture.svg)

```mermaid
flowchart LR
  subgraph Clients["Clients & Protocols"]
    Quil["Browser Quil Editor & Guests"]
    S3C["S3 SigV4 / Vault Files"]
    DAVC["WebDAV / CalDAV / CardDAV"]
    GazeC["Gaze / Immich Clients"]
    SMBC["LAN SMB 3.1.1 (--smb-bind)"]
  end

  subgraph Engine["sex-vault (:8084 HTTP, optional :4450 SMB3)"]
    QuilMod["quil_cloud (RGA + Abacus CRDT)"]
    S3Mod["s3 + DiskObjectStorage"]
    DavMod["dav Router (207 Multi-Status)"]
    GazeMod["gaze_web (Dedup + Timeline + CLIP)"]
    SmbMod["smb3 Server (Shibari HMAC)"]
    HealthMod["storage_health (SMART + SEXFS2)"]
  end

  subgraph Store["Persistence & Fleet"]
    Disk["<data-dir>/buckets & multipart"]
    Snaps["SEXFS2 CoW Revision Snapshots"]
    Ops["sex-ops (:8080) Telemetry"]
  end

  Quil --> QuilMod
  S3C --> S3Mod
  DAVC --> DavMod
  GazeC --> GazeMod
  SMBC --> SmbMod
  QuilMod --> Snaps
  S3Mod --> Disk
  GazeMod --> Disk
  HealthMod --> Ops
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-vault-server, binary: sex-vault)
cargo build -p sex-vault-server --release

# Start with default HTTP bind (127.0.0.1:8084) and persistent ./sex-vault-data
cargo run -p sex-vault-server -- \
  --bind 127.0.0.1:8084 \
  --data-dir ./sex-vault-data

# Optional: also enable the SMB 3.1.1 LAN listener on port 4450
cargo run -p sex-vault-server -- \
  --bind 127.0.0.1:8084 \
  --data-dir ./sex-vault-data \
  --smb-bind 0.0.0.0:4450
```

Open **`http://127.0.0.1:8084/`** in your browser for the zero-CDN 4-tab WebUI (`Quil Cloud`, `Files & S3`, `Gaze Photos`, `Storage Health`).

### CLI Flags & Environment Variables

> **Note:** `sex-vault` does not implement `--help` or `-h` (unrecognized flags are silently ignored and the daemon proceeds to bind its listener). Use the exact flags and environment variables below.

| CLI Flag | Environment Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--bind <addr>` | `SEX_VAULT_BIND` | `127.0.0.1:8084` | HTTP/S3/DAV/Gaze TCP listener address (CLI overrides env). |
| `--data-dir <path>` | `SEX_VAULT_DATA_DIR` | `./sex-vault-data` | Persistent `DiskObjectStorage` directory (`buckets/` and `multipart/`). |
| `--s3-access-key <key>` | `SEX_VAULT_S3_ACCESS_KEY` | `sexvault` | Default S3 SigV4 access key ID. |
| `--s3-secret-key <secret>` | `SEX_VAULT_S3_SECRET_KEY` | `sexvault-secret` | Default S3 SigV4 secret key. |
| `--auth-token <token>` | `SEX_VAULT_AUTH_TOKEN` | *(unset)* | Bearer / `X-Multipass-Session` token for `/s3/*`, `/api/files*`, `/api/quil/*`, `/api/assets*`, `/dav/*`, `/caldav/*`, `/carddav/*` (enforced whenever credentials/token are configured or `--bind` is non-loopback). |
| `--smb-bind <addr>` | `SEX_VAULT_SMB_BIND` | *(disabled)* | Enables the SMB 3.1.1 Direct-TCP listener (e.g., `0.0.0.0:4450`). |

At startup, `sex-vault` automatically creates the `cloud`, `photos`, and `media` buckets plus `/dav/files/`, `/caldav/personal/`, and `/carddav/contacts/` DAV collections.

---

## Runnable Use-Case Examples

### Use Case 1 — Collaborative Quil Runbook, Live Presence, `SEXFS2` Snapshot & Multipass Share

Create a Markdown runbook and an Abacus capacity sheet, publish live peer cursors, lock in an immutable `SEXFS2` revision snapshot, and mint a 24-hour Multipass guest share token:

```sh
BASE="http://127.0.0.1:8084"

# 1. Create a Quil Markdown document and an Abacus spreadsheet
curl -sf -X POST "$BASE/api/quil/docs" -H 'Content-Type: application/json' \
  -d '{"title":"Zima <-> Narwal Migration Runbook","owner":"andreas","kind":"document","content":"# Zima -> SexOS Migration\n\n- Pools: /srv/media (18.2T) + /srv/photos (18.2T)\n"}'

curl -sf -X POST "$BASE/api/quil/docs" -H 'Content-Type: application/json' \
  -d '{"title":"Narwal Fleet Capacity Sheet","owner":"andreas","kind":"spreadsheet"}'

# 2. Write a cell into the spreadsheet ("cell" before "op" ensures clean A1 parsing)
curl -sf -X POST "$BASE/api/quil/docs/sheet-2/ops" -H 'Content-Type: application/json' \
  -d '{"cell":"A1","sheet":"Fleet","op":"cell","value":"zimaebian 18.2TB","peer_id":"zima"}'

# 3. Publish live peer presence, create an immutable SEXFS2 snapshot, and mint a guest pass
curl -sf -X POST "$BASE/api/quil/docs/doc-1/presence" -H 'Content-Type: application/json' \
  -d '{"peer_id":"zima-ops","display_name":"zima-ops","color":"#38bdf8","cursor":42}'

curl -sf -X POST "$BASE/api/quil/docs/doc-1/snapshot" -H 'Content-Type: application/json' \
  -d '{"saved_by":"andreas"}'

curl -sf -X POST "$BASE/api/quil/shares" -H 'Content-Type: application/json' \
  -d '{"resource_id":"doc-1","permission":"edit","ttl_ms":86400000,"guest_label":"narwal-sync"}'
```

### Use Case 2 — S3-Compatible Bucket Storage & Byte-Range Streaming

Upload files via either the Vault Files bridge or the S3 gateway, list objects in S3 XML v2 format, and stream partial byte ranges:

```sh
BASE="http://127.0.0.1:8084"

# Upload via Vault Files bridge and S3 PUT
printf "# Zima Storage Map\n/srv/media -> zima/media\n" | \
  curl -sf -X PUT "$BASE/api/files/cloud/zima-storage-map.md" \
    -H 'Content-Type: text/markdown' --data-binary @-

curl -sf -X PUT "$BASE/s3/cloud/backups/zima-2026-12-09.trousseau" \
  --data-binary "STROUS01-demo-payload"

# List S3 buckets and objects (XML)
curl -sf "$BASE/s3"
curl -sf "$BASE/s3/cloud?list-type=2&prefix=backups/"

# Stream a 16-byte range (HTTP 206 Partial Content)
curl -i -H "Range: bytes=0-15" "$BASE/s3/cloud/zima-storage-map.md"
```

### Use Case 3 — Gaze Photo Cloud Deduplicated Ingest, Timeline Buckets & Smart Search

Ingest photo metadata (idempotent on `device_asset_id` / `checksum`), inspect thumbnail variants, query monthly timeline buckets, and run smart search:

```sh
BASE="http://127.0.0.1:8084"

curl -sf -X POST "$BASE/api/assets" -H 'Content-Type: application/json' \
  -d '{"owner_id":"andreas","filename":"Zima_Rack_NVMe_4K.jpg","width":3840,"height":2160,"bytes":4820110}'

curl -sf "$BASE/api/assets/1/thumbnail"
curl -sf "$BASE/api/timeline/buckets?size=MONTH"

curl -sf -X POST "$BASE/api/search/smart" -H 'Content-Type: application/json' \
  -d '{"query":"Zima","limit":10}'

curl -sf -X POST "$BASE/api/albums" -H 'Content-Type: application/json' \
  -d '{"owner":"andreas","name":"Zima Homelab Build 2026","description":"Btrfs 36TB NAS"}'
```

### Use Case 4 — Unified WebDAV / CalDAV / CardDAV Discovery + Opt-In SMB3 NAS

Inspect the pre-registered WebDAV, CalDAV, and CardDAV endpoints over HTTP:

```sh
BASE="http://127.0.0.1:8084"

curl -i -X OPTIONS "$BASE/dav/files/"
curl -i -X PROPFIND -H "Depth: 1" "$BASE/caldav/personal/"
curl -i -X PROPFIND -H "Depth: 1" "$BASE/carddav/contacts/"
```

---

## HTTP, S3, DAV & SMB3 Reference

| Subsystem | Method | Endpoint | Behavior |
| :--- | :--- | :--- | :--- |
| **WebUI** | `GET` | `/`, `/ui`, `/index.html` | Serves the 4-tab zero-CDN workspace. |
| **Quil Cloud** | `GET` / `POST` | `/api/quil/docs`, `/api/quil/docs/{id}` | Create/list/read Markdown docs & Abacus sheets. |
| **Quil CRDT** | `GET` / `POST` | `/api/quil/docs/{id}/ops`, `/presence`, `/comments`, `/snapshot` | Apply RGA text / LWW cell ops, update cursors, anchor comments, create `SEXFS2` snapshots. |
| **Multipass** | `GET` / `POST` / `DELETE` | `/api/quil/shares`, `/api/quil/shares/{token}` | Mint, verify (`?permission=`), and revoke expiring share links (`mp_*`). |
| **Files Bridge** | `GET` / `PUT` / `POST` / `DELETE` | `/api/files`, `/api/files/{bucket}/{key}` | List buckets/objects and read/write/delete raw payloads. |
| **S3 Gateway** | `GET` / `PUT` / `HEAD` / `DELETE` | `/s3`, `/s3/{bucket}`, `/s3/{bucket}/{key}` | S3 XML bucket/object listing (`ListObjectsV2`) and `Range` object serving. |
| **Gaze Photos** | `GET` / `POST` / `PUT` | `/api/assets`, `/api/assets/{id}/thumbnail`, `/api/timeline/buckets`, `/api/search/smart`, `/api/people`, `/api/albums` | Photo dedup upload, WebP/AVIF thumbnail plans, timeline buckets, smart search, and albums. |
| **DAV** | `OPTIONS` / `PROPFIND` / `MKCOL` / `GET` / `PUT` / `DELETE` / `REPORT` | `/dav/*`, `/caldav/*`, `/carddav/*` | WebDAV, CalDAV, and CardDAV (`207 Multi-Status` XML). |
| **Health** | `GET` | `/api/health/storage`, `/api/telemetry` | Fleet severity, alert count, `SEXFS2` snapshot count, S3 bucket count, and SMART drives. |
| **SMB 3.1.1** | Direct-TCP | `--smb-bind <addr>` | Optional SMB3 listener exposing `media`, `photos`, and `cloud` shares with Shibari HMAC auth. |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-vault -p sex-vault-server
```

Verified passing **26/26** tests (`15` unit tests in `crates/sex-vault`, `9` integration tests in `crates/sex-vault/tests/vault_integration.rs`, and `2` daemon/disk persistence tests in `servers/sex-vault`).

### What Works Today & Current Scope

- **Persistent S3 & Files:** `DiskObjectStorage` persists buckets, objects, byte ranges, and multipart uploads under `<data-dir>/buckets/` and `<data-dir>/multipart/`.
- **SMB3 is opt-in:** The SMB 3.1.1 listener only binds when `--smb-bind` or `SEX_VAULT_SMB_BIND` is provided.
- **SMART telemetry & Gaze HTTP surface:** `GET /api/health/storage` reports real-time snapshot, bucket, asset, doc, and SMB3 session counts, while `SmartMonitor` drive ingestion is exercised via the Rust API (`SmartMonitor::ingest_sample` in tests) rather than an HTTP `POST` route. Similarly, `/api/albums` creates albums over HTTP without a separate HTTP route to attach existing assets to an album (`assetCount` stays `0` via HTTP-only seeding).
