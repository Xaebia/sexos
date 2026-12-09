<div align="center">

# `sex-edge` — Engine 1: Ingress Proxy, DNS/mDNS & Tailnet Coordinator

**One `#![no_std]` Rust engine replacing Caddy, custom CSS sidecar proxies, AdGuardHome, Headscale, Headplane, Coturn, and RustDesk relays.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-edge`) · `HTTP :8081` · `Admin :8082` · `DNS/mDNS :5353` · `GPL-3.0-only`

[Why `sex-edge`](#why-sex-edge) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [Admin API Reference](#admin-json-api-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-edge`?

Modern homelab ingress typically scatters TLS termination, HTML/CSS rewriting, split-horizon DNS, ad-blocking, WireGuard mesh coordination, and SSO across half a dozen separate containers and config syntaxes. **`sex-edge`** unifies routing, Multipass/Shibari session verification, split-horizon DNS + `*.zima.lan` mDNS, and Headscale tailnet control into a single deterministic Rust binary backed by `crates/sex-edge` (`#![no_std]`, `#![forbid(unsafe_code)]`).

| Legacy Stack Replaced | `sex-edge` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Caddy + 4 Custom Proxies** | `router` (`servers/sex-edge` `:8081`) | Host/SNI + longest-prefix routing, per-route token-bucket rate limiting, WebSocket/SSE policy, HSTS, and native `HtmlCssTransform` (`<style data-sex-edge="1">`) without spawning sidecar containers. |
| **Forward-Auth Sidecars** | `multipass_auth` | Stateless HMAC-SHA256 `mp_sess` sessions, SHA-256 hashed per-device `mp_app_*` tokens (`jellyfin`, `subsonic`, `immich`, `s3`, `dav`), and bounded `mp_guest_*` passes issued for `passport.xirtus.com`. |
| **AdGuardHome + Split DNS + Avahi** | `dns` + `mdns` (`servers/sex-edge` `:5353`) | UDP split-horizon DNS (`Tailnet`/`Lan`/`Public`/`All`), reversed-label blocklist trie + `sex-shields` ABP filtering + CNAME cloaking guard, LRU cache, and pre-seeded `*.zima.lan` DNS-SD responder. |
| **Headscale (x2) + Headplane** | `coord` (`servers/sex-edge` `:8082`) | Multi-tailnet coordinator (`100.64.0.x`), subnet route approval, ACL policies (`allow_all`/`deny_all`), preauth keys, and DERP region maps over the Admin JSON API. |
| **ACME / DERP / Coturn / RustDesk** | `acme`, `DerpRelay`, `TurnServer`, `RustDeskEngine` | Pure `#![no_std]` library state machines and codecs in `crates/sex-edge` (see [Tests & Current Scope](#tests--current-scope) for daemon socket wiring). |

---

## Visual Showcase

### Live CLI `--help` & Admin JSON API Preview

![sex-edge CLI and Admin JSON Preview](../../docs/assets/server/sex-edge/cli-preview.png)

---

## Architecture

![sex-edge Architecture](../../docs/assets/server/sex-edge/architecture.svg)

```mermaid
flowchart LR
  subgraph Ingress["Clients & Mesh"]
    HTTP["Browser / API Clients"]
    AdminC["Operators / sex-ops"]
    LanDNS["LAN DNS & *.zima.lan mDNS"]
  end

  subgraph Daemon["sex-edge Daemon (servers/sex-edge)"]
    Proxy["HTTP/1.1 Proxy (:8081)"]
    Admin["Admin JSON API (:8082)"]
    DNS["UDP DNS + mDNS (:5353)"]
  end

  subgraph Core["crates/sex-edge (#![no_std], #![forbid(unsafe_code)])"]
    Router["router + multipass_auth"]
    Zones["dns + mdns + sex-shields"]
    Coord["coord (Multi-Tailnet + DERP Map)"]
    LibOnly["Library* acme / DerpRelay / TurnServer / RustDesk"]
  end

  subgraph Targets["Upstreams"]
    TCP["Suite TCP (:8080, :8084, :8085, :8096)"]
    Ring["SASOS ring://engine/endpoint"]
  end

  HTTP --> Proxy --> Router --> TCP
  Router --> Ring
  AdminC --> Admin --> Coord
  Admin --> Router
  Admin --> Zones
  LanDNS --> DNS --> Zones
  Coord -. "Library codecs" .- LibOnly
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-edge-server, binary: sex-edge)
cargo build -p sex-edge-server --release

# Print exact CLI usage
cargo run -p sex-edge-server -- --help

# Start the 3 listeners on default ports (:8081 HTTP, :5353 UDP DNS/mDNS, 127.0.0.1:8082 Admin)
cargo run -p sex-edge-server -- serve \
  --http 0.0.0.0:8081 \
  --dns 0.0.0.0:5353 \
  --admin 127.0.0.1:8082 \
  --lan-ip 127.0.0.1
```

For isolated local testing without privileged ports, bind explicit localhost addresses:

```sh
./target/release/sex-edge serve \
  --http 127.0.0.1:18081 \
  --admin 127.0.0.1:18082 \
  --dns 127.0.0.1:15353 \
  --multipass-secret sex-edge-dev-multipass-secret \
  --lan-ip 127.0.0.1
```

### CLI Subcommands, Flags & Environment Variables

`sex-edge` accepts `serve` (the only runtime subcommand) and `--help` / `-h` / `help`. Bare `:port` values (such as `:8081`) are automatically normalized to `0.0.0.0:8081`.

> **Environment Variables & Admin Auth:** `servers/sex-edge` reads `SEX_EDGE_ADMIN_TOKEN` (optional). Admin API (`/api/v1/*`) authentication is enforced (`401`) whenever `--admin-token` / `--auth-token` / `SEX_EDGE_ADMIN_TOKEN` is set, `--multipass-secret` is explicitly passed, or `--admin` binds a non-loopback address (default `127.0.0.1:8082`; `/health` remains unauthenticated).

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--http <addr>` | `0.0.0.0:8081` | TCP HTTP/1.1 reverse-proxy listener with Multipass/Shibari auth, ACME HTTP-01, rate limits, and HTML/CSS transforms. |
| `--dns <addr>` | `0.0.0.0:5353` | UDP split-horizon DNS + `*.zima.lan` mDNS / DNS-SD responder. |
| `--admin <addr>` | `127.0.0.1:8082` | TCP Admin JSON API (`/health`, `/api/v1/routes`, `/api/v1/dns/*`, `/api/v1/auth/*`, `/api/v1/tailnet/*`). |
| `--multipass-secret <secret>` | `sex-edge-dev-multipass-secret` | HMAC-SHA256 signing secret for `MultipassShibariVerifier` (`passport.xirtus.com`); setting explicitly also enables `/api/v1/*` admin auth. |
| `--admin-token <token>` / `--auth-token <token>` | `SEX_EDGE_ADMIN_TOKEN` *(unset)* | Configures Bearer / `X-Multipass-Session` token required on `/api/v1/*` admin endpoints. |
| `--lan-ip <ipv4>` | `127.0.0.1` | Seeds initial `edge.zima.lan` & `zima.zima.lan` `A` records, mDNS defaults, and DERP region `901` (`zima-lan`). |
| `--help` | *(prints usage)* | Prints `Usage: sex-edge serve --http :8081 --dns :5353 --admin :8082 [--multipass-secret <secret>] [--lan-ip 127.0.0.1]` and exits `0`. |

---

## Runnable Use-Case Examples

Start `sex-edge serve` on local ports (`--http 127.0.0.1:18081 --admin 127.0.0.1:18082 --dns 127.0.0.1:15353 --lan-ip 127.0.0.1`) before running the examples below.

### Use Case 1 — Shibari-Protected Reverse Proxy Route & Multipass Session Gate

Register a route pointing `vault.zima.lan` to `sex-vault` (`tcp://127.0.0.1:8084`), verify unauthenticated requests return `401`, mint an HMAC `mp_sess` token, and proxy through `:18081`:

```sh
ADMIN="http://127.0.0.1:18082"
PROXY="http://127.0.0.1:18081"

# 1. Inspect health and register a Shibari-gated route
curl -sf "$ADMIN/health"
curl -sf -X POST "$ADMIN/api/v1/routes" -H 'Content-Type: application/json' \
  -d '{"id":"vault-lan","host":"vault.zima.lan","upstream":"tcp://127.0.0.1:8084","shibari_policy":"family-cloud"}'

# 2. Unauthenticated proxy request is rejected with HTTP 401
curl -sS -i -H "Host: vault.zima.lan" "$PROXY/"

# 3. Mint a 1-hour Multipass session token and inspect registered routes
TOKEN=$(curl -sf -X POST "$ADMIN/api/v1/auth/session" -H 'Content-Type: application/json' \
  -d '{"subject":"andreas","policy":"family-cloud","role":"admin"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')

curl -sf -H "Host: vault.zima.lan" -H "X-Multipass-Session: $TOKEN" "$PROXY/api/health/storage"
curl -sf "$ADMIN/api/v1/routes"
```

### Use Case 2 — Per-Device App Token Provisioning (`jellyfin`, `immich`, `s3`, `dav`)

Issue scoped, SHA-256-hashed `mp_app_*` device tokens for mobile or TV clients that cannot run a browser SSO flow:

```sh
ADMIN="http://127.0.0.1:18082"

curl -sf -X POST "$ADMIN/api/v1/auth/app-token" -H 'Content-Type: application/json' \
  -d '{"user":"andreas","device_id":"apple-tv-living-room","policy":"family-cloud","app":"jellyfin"}'

curl -sf -X POST "$ADMIN/api/v1/auth/app-token" -H 'Content-Type: application/json' \
  -d '{"user":"andreas","device_id":"iphone-gaze-sync","policy":"family-cloud","app":"immich"}'
```

### Use Case 3 — Split-Horizon LAN DNS Zone & `*.zima.lan` mDNS Discovery

Add custom `*.zima.lan` `A` records, query live DNS telemetry, and resolve pre-seeded mDNS services (`zima.zima.lan`, `edge.zima.lan`, `_http._tcp`, `_smb._tcp`, `_s3._tcp`, `_sexos-ops._tcp`) over UDP:

```sh
ADMIN="http://127.0.0.1:18082"

# Register a split-horizon LAN A record (TTL 120s)
curl -sf -X POST "$ADMIN/api/v1/dns/zones" -H 'Content-Type: application/json' \
  -d '{"name":"media.zima.lan","ipv4":"127.0.0.1"}'

# Query UDP DNS/mDNS listener on port 15353 (with dig if installed)
dig @127.0.0.1 -p 15353 +short edge.zima.lan A
dig @127.0.0.1 -p 15353 +short media.zima.lan A

# Inspect DNS query, blocklist, cache, and mDNS service counters
curl -sf "$ADMIN/api/v1/dns/stats"
```

### Use Case 4 — Multi-Tailnet Headscale Coordinator, Subnet Routes, ACLs & DERP Map

Enroll `zima` and `narwal` across isolated tailnets, approve a LAN subnet CIDR, create a reusable preauth key, update ACL mode, and inspect DERP regions:

```sh
ADMIN="http://127.0.0.1:18082"

# 1. Register nodes in the family.zima.lan tailnet
curl -sf -X POST "$ADMIN/api/v1/tailnet/nodes" -H 'Content-Type: application/json' \
  -d '{"name":"zima","tailnet":"family.zima.lan","user":"andreas@sexos","home_derp":901}'
curl -sf -X POST "$ADMIN/api/v1/tailnet/nodes" -H 'Content-Type: application/json' \
  -d '{"name":"narwal","tailnet":"family.zima.lan","user":"andreas@sexos","home_derp":901}'

# 2. Approve a subnet route on node 1, set ACL policy, and mint a preauth key
curl -sf -X POST "$ADMIN/api/v1/tailnet/routes" -H 'Content-Type: application/json' \
  -d '{"node_id":1,"cidr":"10.0.10.0/24"}'
curl -sf -X PUT "$ADMIN/api/v1/tailnet/acls" -H 'Content-Type: application/json' \
  -d '{"tailnet":"family.zima.lan","mode":"allow_all"}'
curl -sf -X POST "$ADMIN/api/v1/tailnet/preauth" -H 'Content-Type: application/json' \
  -d '{"tailnet":"family.zima.lan","user":"andreas@sexos","reusable":true,"ttl_secs":86400}'

# 3. Inspect tailnet nodes, routes, ACLs, and DERP regions
curl -sf "$ADMIN/api/v1/tailnet/nodes?tailnet=family.zima.lan"
curl -sf "$ADMIN/api/v1/tailnet/routes"
curl -sf "$ADMIN/api/v1/tailnet/derp"
```

---

## Admin JSON API Reference

| Subsystem | Method | Endpoint | Behavior |
| :--- | :--- | :--- | :--- |
| **Health** | `GET` | `/health` | Returns daemon status plus live `routes`, `tailnet_nodes`, `mdns_services`, `derp_clients`, and `rustdesk_peers` counts. |
| **Routes** | `GET` / `POST` / `DELETE` | `/api/v1/routes`, `/api/v1/routes/{id}` | Lists routes; creates a route (`{id, host, upstream, [shibari_policy], [required_scope]}`); deletes by `id`. |
| **DNS & mDNS** | `POST` | `/api/v1/dns/zones` | Adds a `ZoneScope::Lan` `A` record (`{name, ipv4}`, TTL `120`). |
| | `GET` | `/api/v1/dns/stats` | Returns `total_queries`, `blocked_queries`, `cached_queries`, and `mdns_services`. |
| **Multipass Auth** | `POST` | `/api/v1/auth/session` | Mints a 1-hour HMAC-SHA256 `mp_sess.*` token (`{subject, policy, role}`). |
| | `POST` | `/api/v1/auth/app-token` | Issues a SHA-256 hashed `mp_app_*` device token (`{user, device_id, policy, app}`). |
| **Tailnet Nodes** | `GET` / `POST` / `DELETE` | `/api/v1/tailnet/nodes`, `/api/v1/tailnet/nodes/{id}` | Lists (optional `?tailnet=`), registers, and deletes WireGuard tailnet peers (`100.64.0.x`). |
| **Tailnet Routes** | `GET` / `POST` | `/api/v1/tailnet/routes` | Inspects advertised/approved CIDRs and approves `{node_id, cidr}`. |
| **Tailnet ACLs** | `GET` / `PUT` / `POST` | `/api/v1/tailnet/acls` | Lists per-tailnet rule/group counts and sets `{tailnet, mode: allow_all|deny_all}`. |
| **Preauth Keys** | `GET` / `POST` / `DELETE` | `/api/v1/tailnet/preauth`, `/api/v1/tailnet/preauth/{id}` | Lists, creates (`reusable`, `ephemeral`, `ttl_secs`), and expires preauth keys. |
| **DERP Map** | `GET` / `POST` / `DELETE` | `/api/v1/tailnet/derp`, `/api/v1/tailnet/derp/{region_id}` | Lists, upserts, and deletes DERP relay region definitions. |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-edge -p sex-edge-server
```

Verified passing **29/29** tests (`25` unit tests in `crates/sex-edge` and `4` CLI + live daemon integration tests in `servers/sex-edge`).

### Active Daemon Listeners vs. `#![no_std]` Library Modules

- **Active Daemon Listeners (`servers/sex-edge/src/main.rs`):** Currently binds **3** host sockets — plain TCP HTTP/1.1 reverse proxy (`--http`, default `0.0.0.0:8081`), TCP Admin JSON API (`--admin`, default `127.0.0.1:8082`), and UDP DNS + mDNS responder (`--dns`, default `0.0.0.0:5353`). Routes added via `POST /api/v1/routes` default to `TlsMode::Plain`, and `ring://<engine>/<endpoint>` upstreams return `502` on POSIX hosts (native SASOS kernel required).
- **`#![no_std]` Library Modules (`crates/sex-edge`):** `CertStore` + `AcmeEngine` (TLS 1.3 SNI & HTTP-01/DNS-01 order state machine), `DerpRelay` (DERP v2 binary framing), `TurnServer` (STUN/TURN over `sex-ice`), `RustDeskEngine` (`hbbs`/`hbbr` `21115`–`21119`), and DoH/DoT wire codecs (`encode_doh_get_param`, `encode_dot_frame`) are implemented and verified in `crates/sex-edge` (`25/25` tests) and exposed through `EdgeEngine`, without separate standalone socket loops bound in `servers/sex-edge/src/main.rs`.
- **Related Crate Docs:** See [`crates/sex-edge/README.md`](../../crates/sex-edge/README.md) for the `#![no_std]` library API and module guide.
