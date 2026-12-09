<div align="center">

# `sex-multipass` (`crates/sex-multipass`) — `#![no_std]` Server Trousseau, Shibari Auth & Headscale Mesh

**Pure `#![no_std]` + `alloc` identity, encrypted `STROUS01` server bundle, and Headscale tailnet control library for SexOS Server Edition.**

`Rust 2021` · `#![no_std]` + `alloc` · `STROUS01 76B Header` · `XChaCha20-Poly1305` · `32 ServerSlotKind` · `GPL-3.0-only`

[Overview](#overview) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Module Map](#module-map) · [Quickstart](#quickstart) · [Usage Examples](#usage-examples) · [Tests](#tests)

</div>

---

## Overview

`crates/sex-multipass` provides the `#![no_std]` cryptographic identity, OAuth/DPoP/PKCE Passport stamp book, **`STROUS01`** Server Trousseau AEAD container format, and **`HeadscaleManager`** mesh/token/guest-pass coordinator shared across the SexOS Server & Cloud Suite and [tools/sex-migrate](../../tools/sex-migrate/README.md). Secret payloads never rest in plaintext on disk: opening a `STROUS01` bundle authenticates every chunk with XChaCha20-Poly1305 and ties secret slots straight into RAM-only `shibari::Keeper` knots, while zeroizing plaintext buffers on drop.

For the host migration CLI (`scan`, `pack`, `restore`, `report`), see **[tools/sex-migrate/README.md](../../tools/sex-migrate/README.md)**, and for the full 8-engine suite architecture, see **[docs/SERVER_CLOUD_SUITE.md](../../docs/SERVER_CLOUD_SUITE.md)**.

---

## Visual Showcase

### End-to-End `STROUS01` Migration & Shibari Pipeline

![sex-migrate and sex-multipass Architecture](../../docs/assets/server/sex-migrate/architecture.svg)

### Sample `zima` Migration Savings Verified by `sex-multipass` Schemas

![sex-migrate zima Report](../../docs/assets/server/sex-migrate/cli-report-zima.png)

---

## Architecture

```mermaid
flowchart LR
  Key["leeloo_trousseau::Key (24-word BIP-39 / 32B)"] --> HKDF["HKDF-SHA256 Domain Separation"]
  HKDF -->|"seal key"| AEAD["XChaCha20-Poly1305 Per-Chunk AEAD (64 KiB)"]
  HKDF -->|"identity key"| ID["ServerIdentity (key_id + HMAC fingerprint)"]
  AEAD --> Bundle["STROUS01 (76B Header, max 64 MiB, <=1024 slots)"]
  Bundle -->|"open_server_bundle"| Shibari["shibari::Keeper (RAM-only knots)"]
  Shibari --> Headscale["HeadscaleManager (100.64.0.0/10, mp_dev_*, mp_guest_*)"]
```

### `STROUS01` Binary Layout (`76`-Byte Header + Framed AEAD Chunks)

| Field | Size | Details |
| :--- | :--- | :--- |
| `magic` | `8 B` | `b"STROUS01"` |
| `version` + `flags` | `4 B` | `FORMAT_VERSION = 1` (`u16`), bundle flags (`u16`) |
| `key_id` + `created_at` | `16 B` | `8 B` key fingerprint prefix + `u64` UNIX timestamp |
| `host_id_hash` | `16 B` | Truncated SHA-256 host identity (`sha256_bytes`) |
| `nonce_prefix` | `16 B` | CSPRNG prefix (`nonce = nonce_prefix \|\| chunk_index_u64_le`) |
| `chunk_size` + `chunk_count` | `8 B` | `4 KiB..1 MiB` (default `64 KiB`), `>= 1` chunks |
| `total_plaintext_len` | `8 B` | Bounded by `MAX_SERVER_BUNDLE_BYTES = 64 MiB` (`<= 1024` slots, `<= 16 MiB`/slot) |

HKDF-SHA256 info labels separate `b"sexos server trousseau v1 seal"`, `b"sexos server trousseau v1 passport access"`, and `b"sexos server trousseau v1 identity"`.

> **Zero-Secrets & Private `sexosdotfiles` Policy:** Real extracted secrets (private keys, WireGuard keys, Headscale preauth/noise keys, ACME keys, S3/DAV/Nextcloud/Immich/Jellyfin/Subsonic/`*Arr`/Torznab API keys, passwords, JWT/session/OAuth tokens, raw Homarr `db.sqlite` secret dumps) and sealed `.trousseau` bundles MUST be written **only** to private `sexosdotfiles` and/or sealed into Leeloo Multipass Server Trousseau (`STROUS01`), **never** committed or tracked in the public `Xaebia/sexos` repository. Public inventory and documentation (`docs/migration/ZIMA_NARWAL_INVENTORY.md`, READMEs, CLI previews, and diagrams) contain strictly sanitized structural metadata (`<REDACTED>` / `<REDACTED_IN_MULTIPASS>` placeholders).

---

## Module Map

| Module | Core Types / Constants | Responsibility |
| :--- | :--- | :--- |
| `server_trousseau` | `ServerSlotKind` (`1..=32`), `ServerRole`, `ServerIdentity`, `seal_server_bundle`, `open_server_bundle` | 76B `STROUS01` header, per-chunk XChaCha20-Poly1305 AEAD, safe path check (`<= 240 B`), zeroize-on-drop secrets, and `load_secrets_into_shibari`. |
| `headscale` | `HeadscaleManager`, `TailnetNode`, `AclPolicy`, `DeviceAppToken`, `GuestPass` | CGNAT `100.64.0.0/10` IP allocator, preauth keys, ACL evaluator, scoped `mp_dev_*` app tokens, and TTL/use-bounded `mp_guest_*` passes backed by `shibari::Keeper`. |
| `service` | `Multipass`, `Multipass::act`, `ACT_HEADERS` | Core Leeloo Multipass service mediating authenticated requests via Shibari without exposing raw tokens. |
| `stamps` | `StampBook`, `Stamp`, `Event` | Solid verified vs. dashed saved Passport stamps for Bluesky, Mastodon, Matrix, and WebDAV/CalDAV. |
| `flows` | `Linker`, `Env`, `Keep`, `Challenge`, `Proof`, `Proven`, `Session` | OAuth2 / OIDC account linking, profile bio-proofs, and Passport session flow state machines. |
| `dpop` | `DpopKey`, `json_str` | RFC 9449 DPoP proof-of-possession token binding using `p256`. |
| `pkce` | `Pkce`, `pkce`, `state`, `profile_code` | S256 PKCE verifier/challenge and profile-proof code generation for `#![no_std]` callers. |
| `address` | `Provider`, `NetworkAccount`, `network_account`, `server_account` | Federated account handle parsing and resolution. |
| `http` | `Request`, `Response`, `Transport` | Transport-neutral HTTP request/response types and `Transport` trait for `Multipass::act`. |
| `net` | `PublicUrl`, `public_url`, `public_address`, `public_ip` | `#![no_std]` public HTTPS URL validation and private/reserved IP blocking. |
| `state` | `Expiring` | Single-use TTL-bounded RAM state store (`Expiring<T>`) for linking flows and proofs. |
| `b64` | `encode`, `decode` | `#![no_std]` unpadded Base64url encoding/decoding primitives. |

---

## Quickstart

```sh
# Verify strict #![no_std] + alloc compilation with no default std features
cargo check --locked --offline -p sex-multipass --no-default-features

# Run the sex-multipass unit test suite
cargo test --locked --offline -p sex-multipass
```

---

## Usage Examples

### Use Case 1 — Seal a Multi-Slot `STROUS01` Bundle, Recover via BIP-39 & Load Shibari Knots

```rust
use leeloo_trousseau::Key as TrousseauKey;
use sex_multipass::server_trousseau::{
    inspect_header, open_server_bundle, seal_server_bundle, ServerIdentity,
    ServerRole, ServerSlot, ServerSlotKind, DEFAULT_CHUNK_SIZE,
};
use shibari::{Keeper, Owner};

let key = TrousseauKey::from_bytes([0x42; 32]);
let identity = ServerIdentity::derive(
    &key,
    "zima",
    "zima.net.narwallagram.com",
    ServerRole::PrimaryMediaNas,
    1_800_000_000,
);

let slots = vec![
    ServerSlot::new(
        ServerSlotKind::ServerConfig,
        "server",
        b"[server]\nhostname = \"zima\"\n".to_vec(),
    ),
    ServerSlot::new(
        ServerSlotKind::WireGuardEgress,
        "ch-zurich",
        b"[Interface]\nPrivateKey=<REDACTED>\n".to_vec(),
    ),
    ServerSlot::new(
        ServerSlotKind::ArrIndexerKey,
        "prowlarr",
        b"{\"api_key\":\"example\"}".to_vec(),
    ),
];

let bundle = seal_server_bundle(
    &key,
    &identity,
    [0x07; 16],
    1_800_000_000,
    &slots,
    DEFAULT_CHUNK_SIZE,
)
.expect("seal STROUS01 bundle");

let hdr = inspect_header(&bundle).expect("valid 76B header");
assert_eq!(hdr.chunk_count, 1);

// Recover using the 24-word BIP-39 phrase on a clean SexOS node
let words = key.words();
let recovered = TrousseauKey::from_words(&words).expect("valid BIP-39 checksum");
let opened = open_server_bundle(&recovered, &bundle).expect("AEAD verified");

// Tie secret slots into RAM-only Shibari Keeper (non-secret ServerConfig stays out)
let mut keeper = Keeper::new(0x1337, 64);
let owner = Owner(10);
let knots = opened.load_secrets_into_shibari(owner, &mut keeper).expect("shibari");
assert!(knots.contains_key("wireguard_egress:ch-zurich"));
assert!(!knots.contains_key("server_config:server"));
```

### Use Case 2 — Headscale Mesh, Scoped Device App Tokens & Expiring Guest Passes

```rust
use sex_multipass::headscale::{
    AclAction, AclPolicy, AclRule, AppTokenScope, GuestPassTarget,
    HeadscaleManager, TokenPermission,
};
use shibari::{Keeper, Owner};

let now = 1_800_000_000;
let mut mgr = HeadscaleManager::new(
    "net.narwallagram.com",
    Owner(7),
    Keeper::new(0xC0FFEE, 128),
    [0x33; 32],
);

let user = mgr.create_user("ops", "mp:ops", now).unwrap();
let mut policy = AclPolicy::default();
policy.rules.push(AclRule {
    action: AclAction::Accept,
    src: vec!["ops".into()],
    dst: vec!["tag:media:8096".into()],
    note: "Allow Jellyfin access".into(),
});
mgr.set_acl_policy(policy, "mp:ops", now);

let (_preauth, raw_preauth) = mgr
    .mint_preauth_key(user.id, [1; 32], false, false, 3600, vec!["tag:media".into()], now)
    .unwrap();
let node = mgr.register_node(&raw_preauth, "zima", "nodekey:zima1", now + 5).unwrap();
assert!(mgr.evaluate_access(node.id, "tag:media", 8096));

// Scoped device app token (Infuse stream/read only)
let (_rec, infuse_tok) = mgr
    .mint_device_token(
        "mp:ops",
        "AppleTV",
        AppTokenScope::Infuse,
        vec![TokenPermission::Stream, TokenPermission::Read],
        vec![],
        [2; 32],
        Some(86_400),
        now,
    )
    .unwrap();
assert!(mgr
    .verify_device_token(&infuse_tok, &AppTokenScope::Infuse, TokenPermission::Stream, None, now + 60)
    .is_ok());

// One-time expiring guest pass for a Gaze photo album
let target = GuestPassTarget::GazePhotoAlbum { album_id: "iceland-2026".into() };
let (_pass, guest_tok) = mgr
    .mint_guest_pass("mp:ops", "alice", target.clone(), true, Some(1), 1800, [3; 32], now)
    .unwrap();
let claim = mgr.redeem_guest_pass(&guest_tok, &target, now + 120).unwrap();
assert_eq!(claim.remaining_uses, Some(0));
```

---

## Tests

```sh
cargo test --locked --offline -p sex-multipass
```

Verified passing **28/28** tests (`20` `#![no_std]` unit tests + `8` `link_fixtures` integration tests) covering `STROUS01` 76-byte header serialization, multi-chunk XChaCha20-Poly1305 AEAD tamper/wrong-key/truncation detection, 24-word BIP-39 phrase round-trip, `shibari::Keeper` secret loading, `HeadscaleManager` CGNAT allocation & ACL evaluation, scoped device tokens, and expiring guest passes.

- **Migration CLI:** [tools/sex-migrate/README.md](../../tools/sex-migrate/README.md)
- **Server & Cloud Suite:** [docs/SERVER_CLOUD_SUITE.md](../../docs/SERVER_CLOUD_SUITE.md)
