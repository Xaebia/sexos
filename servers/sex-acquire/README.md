<div align="center">

# `sex-acquire` (Swingers) — Fail-Closed Media Acquisition & VPN Gate

**One `#![no_std]` Rust binary replacing qBittorrent, Qui, Radarr, Sonarr, Lidarr, Prowlarr, Seerr, Bazarr, and Gluetun.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-acquire`) · `HTTP 127.0.0.1:8085` · `Kill-Switch: STRICT` · `GPL-3.0-only`

[Why `sex-acquire`](#why-sex-acquire) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [API Reference](#http-api-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-acquire`?

Traditional `*arr` acquisition stacks glue together 8–9 containers and hope the VPN container never drops before a tracker announce leaks your home IP. **`sex-acquire` (Swingers)** enforces a mandatory **fail-closed VPN kill-switch** (`VpnGuard::strict` + DNS leak guard) directly inside the `#![no_std]` engine that runs qBittorrent WebAPI v2, Torznab/Newznab/RSS indexers, release quality scoring, Multipass Seerr requests, and Bazarr/Whisper subtitles.

| Legacy Container Replaced | `sex-acquire` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Gluetun VPN Kill-Switch** | `vpn_guard` | `KillSwitch::Strict` + DNS leak guard + `AnonymousPolicy`. Tunnel starts **DOWN** unless `--vpn-up` is passed; all searches/transfers return `503` until `wg0` is live. |
| **qBittorrent + Qui** | `qb_api` + `sex-torrent` | Drop-in qBittorrent WebAPI v2 (`v4.6.7`, API `2.9.3`) supporting `/api/v2/torrents/{info,add,pause,resume,delete,categories}` + `DenimIdleTracker`. |
| **Radarr / Sonarr / Lidarr** | `arr` + `release_parser` | Release parser (`4K DV`, `Remux`, `FLAC-24bit`, `SxxExx`), quality cutoffs (`HD-1080p`, `UHD-2160p-DV`, `Lossless-FLAC`), custom format scoring, and blocklist. |
| **Prowlarr** | `indexers` | Torznab, Newznab, and RSS fan-out with per-indexer rate limits (`30 rpm`), `1500ms` cooldown, and exponential backoff. |
| **Overseerr / Jellyseerr** | `requests` | Multipass-role request portal (`mp-admin`, `mp-bob`, `mp-alice`), 4K gating, weekly quotas, approve/deny lifecycle, and real-time SSE (`/api/acquire/requests/events`). |
| **Bazarr** | `subtitles` | `English-Default` & `WebVTT-SDH` profiles (`OpenSubtitles`, `Subdl`) with Whisper `large-v3-turbo` fallback via `sex-agent`. |

---

## Visual Showcase

### Active Downloads, qBittorrent v2 Queue & VPN Kill-Switch Status

![sex-acquire Active Downloads WebUI](../../docs/assets/server/sex-acquire/webui-downloads.png)

### Torznab / Newznab Indexer Fan-Out & Rate-Limit Health

![sex-acquire Indexers WebUI](../../docs/assets/server/sex-acquire/webui-indexers.png)

### Seerr Multipass Role Requests & Approval Lifecycle

![sex-acquire Requests WebUI](../../docs/assets/server/sex-acquire/webui-requests.png)

### Quality Profiles & Custom Format Scoring

![sex-acquire Quality Profiles WebUI](../../docs/assets/server/sex-acquire/webui-profiles.png)

### Live Fail-Closed Kill-Switch Verification (`503` -> `wg0` Up)

![sex-acquire CLI Kill-Switch Preview](../../docs/assets/server/sex-acquire/cli-preview.png)

---

## Architecture

![sex-acquire Architecture](../../docs/assets/server/sex-acquire/architecture.svg)

```mermaid
flowchart LR
  subgraph Ingress["Ingress & Automation"]
    Seerr["Seerr Multipass Portal (SSE)"]
    QBA["qBittorrent WebAPI v2 (/api/v2/*)"]
    UI["Swingers 6-Tab WebUI (/)"]
  end

  subgraph Engine["AcquireEngine (127.0.0.1:8085)"]
    Arr["arr + release_parser + QualityProfiles"]
    Idx["indexers (Torznab/Newznab/RSS)"]
    Sub["subtitles (Bazarr + Whisper)"]
    VPN["vpn_guard (KillSwitch::Strict + wg0)"]
  end

  subgraph Egress["Egress & Handoff"]
    WG["WireGuard wg0 (nl-ams-01)"]
    Media["sex-media-srv (:8096) CoW Reflink"]
  end

  Seerr --> Arr
  QBA --> Engine
  UI --> Engine
  Arr --> VPN
  Idx --> VPN
  Sub --> VPN
  VPN -->|"Allowed when UP"| WG
  Arr -->|"Zero-copy SEXFS2"| Media
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-acquire-server, binary: sex-acquire)
cargo build -p sex-acquire-server --release

# Start fail-closed (tunnel starts DOWN until you toggle it up via API/WebUI)
cargo run -p sex-acquire-server -- \
  --bind 127.0.0.1:8085 \
  --vpn-interface wg0 \
  --vpn-region nl-ams-01 \
  --downloads-root /srv/media/downloads

# Or start with the VPN tunnel immediately marked UP
cargo run -p sex-acquire-server -- \
  --bind 127.0.0.1:8085 \
  --vpn-up
```

Open **`http://127.0.0.1:8085/`** in your browser for the 6-tab Swingers WebUI (`Active Downloads`, `Search & Indexers`, `Wanted & Library`, `Requests`, `Subtitles`, `Quality Profiles & Blocklist`).

### CLI Flags & Environment Variables

> **Note:** `servers/sex-acquire/src/main.rs` reads `SEX_ACQUIRE_AUTH_TOKEN` (`SEX_LAYOUT_SEED` is build-time only) and does **not** implement `--help` or `-h` (unrecognized flags are ignored). Control endpoints (`POST /api/acquire/vpn/tunnel`, `/api/acquire/requests/approve`, `/api/acquire/requests/deny`) require Bearer / `X-Multipass-Session` auth whenever `--auth-token` / `SEX_ACQUIRE_AUTH_TOKEN` is set or `--bind` is non-loopback.

| CLI Flag | Environment Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--bind <addr>` | *(CLI only)* | `127.0.0.1:8085` | HTTP/1.1 TCP listener address. |
| `--vpn-interface <iface>` | *(CLI only)* | `wg0` | WireGuard/VPN interface enforced by `VpnGuard`. |
| `--vpn-region <region>` | *(CLI only)* | `nl-ams-01` | Initial VPN exit region tag. |
| `--downloads-root <dir>` | *(CLI only)* | `/srv/media/downloads` | Base path seeding `tv`, `movies`, `music`, and `books` categories. |
| `--auth-token <token>` | `SEX_ACQUIRE_AUTH_TOKEN` | *(unset)* | Bearer / `X-Multipass-Session` token protecting control endpoints (CLI overrides env). |
| `--vpn-up` | *(CLI only)* | `false` (`Down`) | Marks the VPN tunnel `Up` at boot; omitting starts fail-closed `Down`. |

---

## Runnable Use-Case Examples

> **Important Parameter Convention:** All `POST /api/acquire/*` endpoints read **URL query parameters** (not JSON request bodies), while `/api/v2/*` qBittorrent endpoints accept query, form-urlencoded (`--data-urlencode`), or multipart parameters.

### Use Case 1 — Prove Fail-Closed Kill-Switch (`503`) & Bring `wg0` Up for Indexer Fan-Out

Start `sex-acquire` **without** `--vpn-up`, verify searches fail closed with HTTP `503`, bring `wg0` up, and re-run a Torznab/Newznab fan-out search:

```sh
A="http://127.0.0.1:8085"
# (Start daemon on 127.0.0.1:8085 without --vpn-up)

# 1. Fail-closed kill-switch blocks search when tunnel is DOWN (HTTP 503, blocked_total=1)
curl -sS -i -X POST "$A/api/acquire/indexers/search?mode=movie&q=Dune"

# 2. Bring tunnel UP and verify status
curl -sf -X POST "$A/api/acquire/vpn/tunnel?action=up"
curl -sf "$A/api/acquire/status"

# 3. Run Torznab/Newznab fan-out search (HTTP 200 planned queries)
curl -sf -X POST "$A/api/acquire/indexers/search?mode=tvsearch&q=Severance&tvdbid=371980"
```

### Use Case 2 — Drop-In qBittorrent WebAPI v2 (`v4.6.7` / `2.9.3`) Queue Automation

Add 4K movies, TV episodes, lossless FLACs, and EPUBs using standard qBittorrent WebAPI v2 endpoints, inspect categories, and pause/resume items:

```sh
A="http://127.0.0.1:8085"

curl -sf "$A/api/v2/app/version"
curl -sf "$A/api/v2/app/webapiVersion"
curl -sf "$A/api/v2/torrents/categories"

curl -sf --data-urlencode "urls=magnet:?xt=urn:btih:1111111111111111111111111111111111111111&dn=Dune.Part.Two.2024.2160p.UHD.BluRay.REMUX.DV.HDR10.TrueHD.Atmos.7.1.HEVC-FraMeSToR&xl=72477573120" \
  --data-urlencode "category=movies" --data-urlencode "tags=radarr,zima-4k" \
  "$A/api/v2/torrents/add"

curl -sf "$A/api/v2/torrents/info?category=movies"
curl -sf --data-urlencode "hashes=1111111111111111111111111111111111111111" "$A/api/v2/torrents/pause"
curl -sf --data-urlencode "hashes=1111111111111111111111111111111111111111" "$A/api/v2/torrents/resume"
```

### Use Case 3 — Seerr Multipass Role Quotas, 4K Gate & SSE Event Stream

Submit requests as `mp-bob` (`PowerUser`, auto-approved for 4K) and `mp-alice` (`Member`, 4K rejected with `403`, 1080p queued as `pending`), approve as `mp-admin`, and inspect the SSE stream:

```sh
A="http://127.0.0.1:8085"

# PowerUser 4K request -> auto-approved
curl -sf -X POST "$A/api/acquire/requests?user=mp-bob&kind=movie&title=Dune%3A%20Part%20Two&year=2024&is_4k=true"

# Member 4K request -> 403 Forbidden ("role not permitted to request 4K")
curl -sS -i -X POST "$A/api/acquire/requests?user=mp-alice&kind=movie&title=Blade%20Runner%202049&is_4k=true"

# Member 1080p request -> pending, then approved by mp-admin
REQ_ID=$(curl -sf -X POST "$A/api/acquire/requests?user=mp-alice&kind=movie&title=Blade%20Runner%202049&year=2017" \
  | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(d.id)')
curl -sf -X POST "$A/api/acquire/requests/approve?id=$REQ_ID&approver=mp-admin"

# Buffered SSE event stream (text/event-stream)
curl -sf "$A/api/acquire/requests/events"
```

### Use Case 4 — Inspect Pre-Seeded Bazarr Language Profiles & `*Arr` Quality Cutoffs

```sh
A="http://127.0.0.1:8085"
curl -sf "$A/api/acquire/subtitles"
curl -sf "$A/api/acquire/profiles"
curl -sf "$A/api/acquire/library"
```

---

## HTTP API Reference

| Group | Method | Endpoint | Parameters / Notes |
| :--- | :--- | :--- | :--- |
| **WebUI** | `GET` | `/`, `/ui`, `/index.html` | Serves 6-tab Swingers WebUI. |
| **VPN & Status** | `GET` | `/api/acquire/status` | Tunnel state, `kill_switch`, `blocked_total`, `active_torrents`. |
| | `POST` | `/api/acquire/vpn/tunnel` | Query: `action=up\|down\|heartbeat\|switch_region`, opt `region=`. |
| **Indexers** | `GET` | `/api/acquire/indexers` | Lists Prowlarr-compatible Torznab/Newznab indexers & backoff state. |
| | `POST` | `/api/acquire/indexers/search` | Query: `mode=search\|tv\|tvsearch\|movie\|music\|book`, `q=`, opt IDs (`503` if tunnel down; `1500ms` cooldown). |
| **Seerr Portal** | `GET` / `POST` | `/api/acquire/requests`, `/approve`, `/deny` | Query: `user=`, `kind=`, `title=`, `year=`, `is_4k=`, `id=`, `approver=`, `reason=`. |
| | `GET` | `/api/acquire/requests/events` | `text/event-stream` buffered request lifecycle events. |
| **Library & Subs** | `GET` | `/api/acquire/library`, `/subtitles`, `/profiles` | Read-only pre-seeded monitored library, wanted queue, Bazarr/Whisper profiles, and quality cutoffs. |
| **qBittorrent v2** | `POST` | `/api/v2/auth/login` | `username`, `password` (`Ok.` + `SID` cookie). |
| | `GET` | `/api/v2/app/{version,webapiVersion}`, `/api/v2/transfer/info` | Client version (`v4.6.7`, `2.9.3`) and transfer counters. |
| | `GET` / `POST` | `/api/v2/torrents/{info,add,pause,stop,resume,start,delete,categories,createCategory,setCategory}` | Standard qBittorrent v2 query/form/multipart torrent & category controls (`xl=` sets byte size). |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-acquire -p sex-acquire-server
```

Verified passing **22/22** tests (`16` unit tests in `crates/sex-acquire`, `2` integration tests in `crates/sex-acquire/tests/integration.rs`, and `4` daemon/security tests in `servers/sex-acquire`).

### What Works Today & Current Scope

- **Query-param `POST /api/acquire/*` handlers:** Unlike `/api/v2/torrents/add` (which accepts query, form, or multipart bodies), `/api/acquire/*` `POST` endpoints parse URL query parameters only.
- **Read-only HTTP inspection for library/subtitles/profiles:** `/api/acquire/library`, `/api/acquire/subtitles`, and `/api/acquire/profiles` expose pre-seeded defaults (`Severance S02E01`, `English-Default`, `WebVTT-SDH`, `HD-1080p`, `UHD-2160p-DV`, `Lossless-FLAC`); mutating `*arr` library/subtitle jobs directly is exercised through the Rust engine API (`arr::ArrEngine`).
- **Rate limit between indexer searches:** Indexers enforce `min_interval_ms = 1500` between queries.
