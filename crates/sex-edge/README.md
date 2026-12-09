<div align="center">

# `sex-edge` (`crates/sex-edge`) — `#![no_std]` Edge, DNS, Tailnet & Relay Core

**Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) library powering SexOS Server Edition Engine 1 (`servers/sex-edge`).**

`Rust 2021` · `#![no_std]` + `alloc` · `#![forbid(unsafe_code)]` · `25/25 Unit Tests` · `GPL-3.0-only`

[Module Map](#module-map) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Usage Examples](#usage-examples) · [Daemon & Docs](#daemon-and-related-docs)

</div>

---

## Module Map

`crates/sex-edge` composes SexOS protocol crates (`sex-http`, `sex-ice`, `sex-shields`, `sex-wg`) with zero OS or I/O coupling so the exact same routing, auth, DNS, ACME, and relay state machines run on both host daemons and native Ring-3 SASOS targets.

| Module | Core Types | Responsibility |
| :--- | :--- | :--- |
| `lib.rs` | `EdgeEngine` | Top-level facade wiring `Router`, `DnsEngine`, `MdnsResponder`, `CertStore`, `AcmeEngine`, `TailnetCoordinator`, `DerpRelay`, `TurnServer`, and `RustDeskEngine` (including atomic `register_service_route`). |
| `router.rs` | `Router`, `RouteRule`, `TokenBucketLimiter`, `HtmlCssTransform` | Exact/wildcard host + longest path-prefix matching, per-route milli-token rate limits, WebSocket/SSE gating, HSTS, and HTML/CSS middleware. |
| `multipass_auth.rs` | `MultipassShibariVerifier`, `MultipassRole`, `AppClientKind` | HMAC-SHA256 `mp_sess` session tokens, SHA-256 `mp_app_*` device tokens, and TTL/use-bounded `mp_guest_*` passes for `passport.xirtus.com`. |
| `dns.rs` | `DnsEngine`, `DnsBlocker`, `DnsCache`, `ZoneScope` | Split-horizon DNS (`Tailnet`/`Lan`/`Public`/`All`), reversed-label blocklist trie + `sex-shields`, CNAME cloaking guard, LRU cache, and RFC 7858 DoT / RFC 8484 DoH codecs. |
| `mdns.rs` | `MdnsResponder`, `MdnsService` | `*.zima.lan` DNS-SD responder pre-populated with `_http._tcp`, `_smb._tcp`, `_s3._tcp`, and `_sexos-ops._tcp`. |
| `acme.rs` | `AcmeEngine`, `CertStore`, `ChallengeKind` | TLS 1.3 SNI certificate store and ACME v2 HTTP-01 / DNS-01 order lifecycle. |
| `coord.rs` | `TailnetCoordinator`, `DerpRelay`, `TurnServer` | Multi-tailnet peer map (`100.64.0.x`), subnet route approval, ACLs, preauth keys, DERP v2 framing, and STUN/TURN relay allocations. |
| `rustdesk.rs` | `RustDeskEngine`, `HbbsServer`, `HbbrRelay` | ID/rendezvous registration, symmetric NAT fallback, and `narwal_preset()` (`1024` peers, `256` relay sessions, `64 KiB` frame cap). |

---

## Architecture

![sex-edge Architecture](../../docs/assets/server/sex-edge/architecture.svg)

```mermaid
flowchart LR
  App["servers/sex-edge or SASOS PD"] --> Facade["EdgeEngine"]
  Facade --> R["router + multipass_auth"]
  Facade --> D["dns + mdns"]
  Facade --> A["acme + CertStore"]
  Facade --> C["coord + DerpRelay + TurnServer + RustDeskEngine"]
```

---

## Quickstart

Run the full `#![no_std]` library unit suite (`25/25` tests) from the workspace root:

```sh
cargo test -p sex-edge
```

To run the host TCP/UDP daemon binary (`sex-edge serve`), see [`servers/sex-edge/README.md`](../../servers/sex-edge/README.md).

---

## Usage Examples

### Use Case 1 — Atomic Route + Split-Horizon DNS + ACME Registration

`EdgeEngine::register_service_route` installs a `RouteRule`, publishes an optional `ZoneScope::Tailnet` `A` record, and opens an ACME HTTP-01/DNS-01 order if `TlsMode::Acme` is selected without an active certificate:

```rust
use core::net::{IpAddr, Ipv4Addr};
use sex_edge::router::{RouteRule, TlsMode, UpstreamTarget};
use sex_edge::EdgeEngine;

let mut engine = EdgeEngine::new(
    "https://acme-v02.api.letsencrypt.org/directory",
    "sex-edge-jwk-thumbprint",
    "zima.lan",
    "sex-edge-nonce",
    IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
    2048,
    1024,
);

let mut rule = RouteRule::new(
    "vault",
    "vault.zima.lan",
    UpstreamTarget::parse("tcp://127.0.0.1:8084").unwrap(),
);
rule.tls_mode = TlsMode::Acme;
let order_id = engine.register_service_route(rule, Some([100, 64, 0, 10]), 1_700_000_000).unwrap();
assert!(order_id.is_some());
```

### Use Case 2 — Leeloo Multipass Scoped App-Token Verification & Route Gating

`MultipassShibariVerifier` validates per-device `mp_app_*` tokens and `mp_sess.*` cookies/headers against route-level `AuthMode::Shibari` policies inside `EdgeEngine::route_request`:

```rust
use core::net::{IpAddr, Ipv4Addr};
use sex_edge::multipass_auth::{AppClientKind, MultipassShibariVerifier};
use sex_edge::router::{AuthMode, HttpRequest, RouteDecision, RouteRule, UpstreamTarget};
use sex_edge::EdgeEngine;

let mut engine = EdgeEngine::new(
    "https://acme-v02.api.letsencrypt.org/directory",
    "sex-edge-jwk-thumbprint",
    "zima.lan",
    "sex-edge-nonce",
    IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
    2048,
    1024,
);

let mut rule = RouteRule::new(
    "jellyfin",
    "media.zima.lan",
    UpstreamTarget::parse("ring://sex-media-srv/http").unwrap(),
);
rule.auth = AuthMode::Shibari {
    policy: "family".into(),
    required_scope: Some("media:read".into()),
};
engine.register_service_route(rule, None, 1_700_000_000).unwrap();

let mut verifier =
    MultipassShibariVerifier::for_passport_xirtus(b"sex-edge-dev-multipass-secret".to_vec());
let now_ms = 1_700_000_000_000;
verifier.set_now_ms(now_ms);
let (_tok_id, app_tok) = verifier.issue_app_token(
    "alice",
    "living-room-tv",
    AppClientKind::Jellyfin,
    "family",
    vec!["media:read".into()],
    None,
);

let denied = HttpRequest {
    method: "GET".into(),
    host: "media.zima.lan".into(),
    sni: None,
    path: "/Items".into(),
    headers: Vec::new(),
    client_ip: IpAddr::V4(Ipv4Addr::new(100, 64, 0, 25)),
};
assert!(matches!(
    engine.route_request(&denied, Some(&verifier), now_ms),
    RouteDecision::Rejected { status: 401, .. }
));

let mut allowed = denied;
allowed
    .headers
    .push(("Authorization".into(), format!("Bearer {app_tok}")));
assert!(matches!(
    engine.route_request(&allowed, Some(&verifier), now_ms),
    RouteDecision::Proxy(_)
));
```

---

## Daemon and Related Docs

- **Runnable Daemon (`sex-edge` CLI, flags, HTTP/Admin/DNS listeners, and curl examples):** [`servers/sex-edge/README.md`](../../servers/sex-edge/README.md)
- **Live CLI & Admin JSON Capture:** [`docs/assets/server/sex-edge/cli-preview.png`](../../docs/assets/server/sex-edge/cli-preview.png)
