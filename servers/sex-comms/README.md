<div align="center">

# `sex-comms` — Matrix v1.11 Homeserver & E2EE WebRTC SFU

**One `#![no_std]` · `#![forbid(unsafe_code)]` Rust binary replacing Matrix Synapse, LiveKit, and Element Call.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-comms`) · `HTTP 127.0.0.1:8008` · `Olm/Megolm + SFrame 4K60` · `GPL-3.0-only`

[Why `sex-comms`](#why-sex-comms) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [API Reference](#http-matrix--webrtc-sfu-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-comms`?

Running federated encrypted chat and low-latency 4K60 video rooms usually requires Python Matrix Synapse + PostgreSQL + Redis + LiveKit SFU + Coturn + separate OIDC glue. **`sex-comms`** delivers a Matrix v1.11 homeserver, Olm/Megolm E2EE key server, Multipass Shibari single-use SSO, and an E2EE WebRTC SFU with **1-click zero-account guest passes** inside a single `#![forbid(unsafe_code)]` Rust binary.

| Legacy Stack Replaced | `sex-comms` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Matrix Synapse + Postgres** | `MatrixCore` + `FilePersistence` | Matrix Client-Server v1.11 (`/_matrix/client/v3/*`), room DAG, incremental `/sync`, idempotent `txnId` sends, typing/receipts, Olm/Megolm `/keys/{upload,query,claim}`, pushers, federation PDU ingest, and atomic `state.json` snapshots. |
| **OIDC / Keycloak Glue** | Multipass Shibari SSO | Single-use `mpx_sso_*` tickets (`/_sex/multipass/v1/sso-token`) with replay protection alongside standard Matrix password login & registration. |
| **LiveKit + Element Call** | `RtcSfu` (`sex-sdp`, `sex-ice`, `sex-rtc`) | JSEP SDP offer/answer negotiation, Opus 48k + VP9/AV1 4K60 simulcast layers (`q`, `h`, `f`, `uhd`), SFrame E2EE key epoch rotation on kick, stage moderation, and ephemeral HMAC-SHA1 TURN credentials. |
| **External Zoom / Meet Links** | 1-Click Guest Pass (`/join/<token>`) | Mint TTL- and use-capped HMAC guest passes (`mp_guest_*`) so external reviewers join an E2EE WebRTC call directly in a browser without creating an account. |

---

## Visual Showcase

### Embedded Matrix v1.11 + Multipass SSO Workspace (`/`)

![sex-comms Main Workspace WebUI](../../docs/assets/server/sex-comms/webui-main.png)

### Live E2EE WebRTC SFU 4K60 Simulcast Video Stage

![sex-comms E2EE Video Call Stage](../../docs/assets/server/sex-comms/webui-video-call.png)

### Zero-Account 1-Click Guest Pass (`/join/<token>`)

![sex-comms 1-Click Guest Join Page](../../docs/assets/server/sex-comms/webui-guest-join.png)

---

## Architecture

![sex-comms Architecture](../../docs/assets/server/sex-comms/architecture.svg)

```mermaid
flowchart LR
  subgraph Clients["Clients & Guests"]
    Web["Embedded WebUI (/)"]
    Guest["1-Click Guest (/join/<token>)"]
    Matrix["Matrix v1.11 / Federation"]
    SSO["Multipass Keeper SSO"]
  end

  subgraph Engine["CommsEngine (SEX_COMMS_BIND=127.0.0.1:8008)"]
    MCore["MatrixCore (v1.11 + Olm/Megolm + /sync)"]
    SFU["RtcSfu (SFrame + sex-sdp + 4K60 Simulcast)"]
  end

  subgraph Infra["Persistence & Edge"]
    Snap["<DATA_DIR>/state.json (Atomic)"]
    TURN["sex-edge STUN/TURN (:3478 / :5349)"]
  end

  Web --> MCore
  Web --> SFU
  Guest --> SFU
  Matrix --> MCore
  SSO --> MCore
  MCore --> Snap
  SFU --> TURN
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-comms-server, binary: sex-comms)
cargo build -p sex-comms-server --release

# Start with environment-variable configuration (default bind: 127.0.0.1:8008)
SEX_COMMS_BIND=127.0.0.1:8008 \
SEX_COMMS_SERVER_NAME=matrix.xirtus.com \
SEX_COMMS_PUBLIC_URL=http://127.0.0.1:8008 \
SEX_COMMS_DATA_DIR=./sex-comms-data \
SEX_COMMS_TURN_HOST=edge.narwallagram.com \
cargo run -p sex-comms-server
```

Open **`http://127.0.0.1:8008/`** in your browser, click **Multipass SSO**, enter a handle (e.g., `alice`), create or select an E2EE room, and click **Start Video Call** or **Copy Guest Link**.

### Environment Variables (Zero CLI Flags)

> **Note:** `servers/sex-comms/src/main.rs` parses **no CLI flags** (`std::env::args()` is not read) and does **not** implement `--help` or `-h` (passing `--help` is ignored and immediately starts the daemon). Configure `sex-comms` exclusively with these environment variables:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SEX_COMMS_BIND` | `127.0.0.1:8008` | HTTP/1.1 TCP listener address. |
| `SEX_COMMS_SERVER_NAME` | `comms.sexos.local` | Matrix homeserver domain (`@user:<server_name>`, `!room:<server_name>`). |
| `SEX_COMMS_PUBLIC_URL` | `http://<SEX_COMMS_BIND>` | Public base URL in `/.well-known/matrix/client`, `rtc_foci`, and `/join/<token>` links. |
| `SEX_COMMS_DATA_DIR` | `./sex-comms-data` | Directory holding atomic `state.json` snapshots (written on every mutating `< 400` HTTP call). |
| `SEX_COMMS_TURN_HOST` | `edge.sexos.local` | STUN/TURN hostname embedded in `/_sex/rtc/v1/ice-credentials` and SDP answers. |
| `SEX_COMMS_TURN_SECRET` | `sex-edge-turn-dev-secret-rotate-me` | HMAC-SHA1 shared secret for minting ephemeral TURN credentials. |
| `SEX_COMMS_MULTIPASS_SECRET` | *(unset)* | Shared secret gating `POST /_sex/multipass/v1/sso-token` (`Authorization: Bearer` or `X-Multipass-Secret`; auto-required on non-loopback binds). |

---

## Runnable Use-Case Examples

### Use Case 1 — Multipass Shibari SSO, E2EE Room Creation & Incremental `/sync`

Mint a single-use Shibari SSO ticket, exchange it for a Matrix access token, register a second peer, create an E2EE room, exchange messages, and sync:

```sh
CB="http://127.0.0.1:8008"

# 1. Mint a single-use Multipass SSO ticket and log in as Alice
TICKET=$(curl -sf -X POST "$CB/_sex/multipass/v1/sso-token" -H 'Content-Type: application/json' \
  -d '{"localpart":"alice","multipass_handle":"alice.xirtus.com","display_name":"Alice (zima)"}' \
  | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(d.login_token)')

ALICE_TOK=$(curl -sf -X POST "$CB/_matrix/client/v3/login" -H 'Content-Type: application/json' \
  -d "{\"type\":\"m.login.sso\",\"token\":\"$TICKET\",\"initial_device_display_name\":\"SexOS Workstation\"}" \
  | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(d.access_token)')

# 2. Create an E2EE Matrix room and send an idempotent message
ROOM_ID=$(curl -sf -X POST "$CB/_matrix/client/v3/createRoom" \
  -H "Authorization: Bearer $ALICE_TOK" -H 'Content-Type: application/json' \
  -d '{"name":"Narwal Ops Bridge","topic":"Headscale + Edge Telemetry","visibility":"private","enable_e2ee":true}' \
  | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(d.room_id)')

curl -sf -X PUT "$CB/_matrix/client/v3/rooms/$ROOM_ID/send/m.room.message/tx1" \
  -H "Authorization: Bearer $ALICE_TOK" -H 'Content-Type: application/json' \
  -d '{"msgtype":"m.text","body":"zima Btrfs pools synced — ready for 4K60 SFU."}'

# 3. Incremental Matrix /sync
curl -sf -H "Authorization: Bearer $ALICE_TOK" "$CB/_matrix/client/v3/sync"
```

### Use Case 2 — E2EE WebRTC SFU Room, Ephemeral TURN Credentials & 1-Click Guest Pass

Create an SFU room bound to a Matrix room, fetch HMAC-SHA1 `sex-edge` ICE/TURN credentials, mint a 1-hour guest pass, and redeem it without a Matrix account:

```sh
CB="http://127.0.0.1:8008"
# (Using $ALICE_TOK and $ROOM_ID from Use Case 1)

# 1. Inspect ephemeral STUN/TURN credentials
curl -sf -H "Authorization: Bearer $ALICE_TOK" "$CB/_sex/rtc/v1/ice-credentials"

# 2. Create E2EE WebRTC SFU room
curl -sf -X POST "$CB/_sex/rtc/v1/rooms" \
  -H "Authorization: Bearer $ALICE_TOK" -H 'Content-Type: application/json' \
  -d "{\"room_id\":\"$ROOM_ID\",\"title\":\"Narwal Ops 4K60 Bridge\",\"e2ee_enabled\":true,\"stage_mode\":false}"

# 3. Mint 1-Click Guest Pass (no auth required for guest redemption)
GP_TOKEN=$(curl -sf -X POST "$CB/_sex/rtc/v1/rooms/$ROOM_ID/guest-pass" \
  -H "Authorization: Bearer $ALICE_TOK" -H 'Content-Type: application/json' \
  -d '{"label":"Zima Review Pass","ttl_secs":3600,"max_uses":10}' \
  | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(d.token)')

echo "Share browser link: $CB/join/$GP_TOKEN"

# 4. Redeem guest pass via API (or open the /join/<token> URL in any browser)
curl -sf -X POST "$CB/_sex/rtc/v1/guest/redeem" -H 'Content-Type: application/json' \
  -d "{\"token\":\"$GP_TOKEN\",\"display_name\":\"Zima External Reviewer\"}"
```

### Use Case 3 — Matrix Discovery, Health & Olm/Megolm Key Upload

Verify homeserver discovery metadata (`MSC2965`, `MSC4143`), health status, and upload device keys:

```sh
CB="http://127.0.0.1:8008"

curl -sf "$CB/healthz"
curl -sf "$CB/.well-known/matrix/client"
curl -sf "$CB/_matrix/client/versions"

curl -sf -X POST "$CB/_matrix/client/v3/keys/upload" \
  -H "Authorization: Bearer $ALICE_TOK" -H 'Content-Type: application/json' \
  -d '{"one_time_keys":{"signed_curve25519:AAAAAQ":{"key":"demo-pubkey"}}}'
```

---

## HTTP, Matrix & WebRTC SFU Reference

| Surface | Endpoints | Purpose |
| :--- | :--- | :--- |
| **WebUI & Health** | `GET /`, `/index.html`, `GET /join/<token>`, `GET /healthz` | Main workspace, 1-click guest join page, and JSON health status. |
| **Discovery & SSO** | `GET /.well-known/matrix/{client,server}`, `GET /_matrix/client/versions`, `GET /_matrix/federation/v1/version`, `POST /_sex/multipass/v1/sso-token` | Homeserver capabilities (`r0.6.1`–`v1.11`, `MSC2965`, `MSC3401`, `MSC4143`) and single-use Shibari SSO tickets. |
| **Matrix Client v3** | `GET/POST /_matrix/client/v3/login`, `POST /register`, `GET /account/whoami`, `POST /logout`, `POST /createRoom`, `GET /sync`, `POST /rooms/{id}/{join,leave,invite}`, `PUT /rooms/{id}/send/{type}/{txnId}`, `GET /rooms/{id}/messages`, `PUT /typing/{uid}`, `POST /receipt/{type}/{ev}` | Full Matrix C-S room lifecycle, idempotent message timeline, typing indicators, and read receipts. |
| **E2EE & Federation** | `POST /_matrix/client/v3/keys/{upload,query,claim}`, `GET/POST /_matrix/client/v3/pushers`, `PUT /_matrix/federation/v1/send/{txnId}` | Olm/Megolm Curve25519 device keys, pushers, and cross-homeserver PDU ingest. |
| **WebRTC SFU** | `GET /_sex/rtc/v1/ice-credentials`, `GET/POST /_sex/rtc/v1/rooms`, `POST /rooms/{id}/{join,offer,candidate,tracks,layer,mute,kick,stage,guest-pass}`, `POST /_sex/rtc/v1/guest/redeem` | Ephemeral HMAC-SHA1 TURN creds, JSEP SDP offer/answer, 4K60 simulcast layers, SFrame epoch rotation on kick, and guest passes. |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-comms -p sex-comms-server
```

Verified passing **9/9** tests (`8` integration tests in `crates/sex-comms/tests/comms_integration.rs` and `1` daemon auth/framing unit test in `servers/sex-comms`: Multipass SSO replay protection, Matrix room DAG & `/sync`, password auth & ACLs, Olm/Megolm key claim & fallback, federation & pushers, WebRTC SFU 4K60 simulcast & guest passes, SDP validation & mute/expiry, WebUI + snapshot roundtrip, and strict HTTP framing).

### What Works Today & Current Scope

- **Zero-unsafe `#![no_std]` core:** Both `sex-comms` and `sex-comms-server` enforce `#![forbid(unsafe_code)]`.
- **Persistence split:** `FilePersistence` atomically saves Matrix users, tokens, rooms, aliases, E2EE keys, pushers, and federation state to `<SEX_COMMS_DATA_DIR>/state.json` on every mutating `< 400` request; active WebRTC SFU rooms and guest passes (`RtcSfu`) live in memory for the running daemon's lifetime.
- **Browser media capture:** Live WebRTC camera/mic/4K60 screen capture works over `localhost` or HTTPS behind `sex-edge`.
