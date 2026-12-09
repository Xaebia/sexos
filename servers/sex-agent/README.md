<div align="center">

# `sex-agent` — Agent Gateway, Voice, Local GPU AI, Radicle & `drag-vmm`

**One `#![no_std]` · `#![forbid(unsafe_code)]` Rust binary replacing Eliza/Tether, Dograh Voice, Radicle Seed, and Firecracker VMM runners.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-agent`) · `Zero Crate Deps` · `HTTP 127.0.0.1:8097` · `GPL-3.0-only`

[Why `sex-agent`](#why-sex-agent) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [API Reference](#http--git-smart-http-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-agent`?

AI agent gateways, voice/STT pipelines, cron pollers, Git seed nodes, and microVM runners normally live in separate Node/Python/Go/C services that burn gigabytes of idle RAM. **`sex-agent`** consolidates all six subsystems into a **zero-dependency `#![no_std]` + `alloc` Rust crate** (`#![forbid(unsafe_code)]`) with Denim `AggressiveIdle` sleep hints and `drag-vmm` 4:1 LZ4 DeepFreeze hibernation (`~35 ms` wake on hit).

| Legacy Stack Replaced | `sex-agent` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Eliza / Tether / Soma** | `gateway` | Multi-agent session orchestration (`eliza`, `tether`, `vegavis-soma`), Shibari capability gates, per-session token budgets, and `narhorn-bridge` WebSocket multiplexing. |
| **Cron / Poller Workers** | `pollers` | Built-in `tweet-fetcher` (60s) & `iss-proxy` (30s) schedulers with FNV-1a deduplication, exponential backoff, and `DenimSleepHint` (`active`, `light-idle`, `aggressive-idle`). |
| **Local GPU Inference Router** | `local_ai` | VRAM-budgeted routing across `sexgpu-nv` (`16 GiB`) -> `sex-cuda` (`8 GiB`) -> `CpuFallback` (`AVX2/NEON`) for Whisper STT, CLIP embeddings (`sex-vault` Gaze), and local LLMs. |
| **Dograh Voice + Whisper** | `voice` | Real-time VAD turn detection (`Pcm16Le`, `Opus`, `Mulaw`) + priority batch Whisper subtitle queue exporting WebVTT/SRT (`sex-media-srv`) and meeting notes (`sex-comms`). |
| **Radicle Seed (`radicle-node`)** | `radicle` | `did:key:z6MkZima...` seed node serving `sexos` (`rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5`) over standard Git smart-HTTP (`git-upload-pack`, read-only). |
| **Firecracker / Cold VMs** | `vmm_escape` (`drag-vmm`) | MicroVM escape controller (`xmeta-edge`, `dresby-staging`) with ~35 ms wake from Denim DeepFreeze (`4:1` compressed RAM) and `300s` idle sweep. |

---

## Visual Showcase

### Unified 6-Card Control Panel WebUI (`127.0.0.1:8097`)

![sex-agent Control Panel WebUI](../../docs/assets/server/sex-agent/webui-dashboard.png)

### Live Daemon Health, `drag-vmm` Wake, Poller Tick & Radicle Git Smart-HTTP Preview

![sex-agent CLI and API Preview](../../docs/assets/server/sex-agent/cli-preview.png)

---

## Architecture

![sex-agent Architecture](../../docs/assets/server/sex-agent/architecture.svg)

```mermaid
flowchart TB
  Ingress["Ingress: WebUI (/) · REST (/api/*) · Git Smart-HTTP (/git/*)"]
  Router["AgentEngine Router (127.0.0.1:8097 · #![no_std] · #![forbid(unsafe_code)])"]

  subgraph Six["6 Core Subsystems"]
    GW["gateway (Eliza / Tether / narhorn-bridge WS)"]
    Poll["pollers (Dedup + Backoff + DenimSleepHint)"]
    AI["local_ai (sexgpu-nv -> sex-cuda -> CPU)"]
    Voice["voice (Dograh VAD + Whisper VTT/Notes)"]
    Rad["radicle (zima Seed + git-upload-pack)"]
    VMM["vmm_escape (drag-vmm ~35ms Wake + DeepFreeze)"]
  end

  Bus["Suite Bus: sex-media-srv (:8096) · sex-comms (:8008) · sex-vault (:8084) · sex-ops (:8080)"]

  Ingress --> Router
  Router --> GW & Poll & AI & Voice & Rad & VMM
  Voice --> Bus
  AI --> Bus
  VMM --> Bus
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-agent-server, binary: sex-agent)
cargo build -p sex-agent-server --bin sex-agent --release

# Start on the default bind (127.0.0.1:8097, moved from :8096 in M1 integration)
cargo run -p sex-agent-server --bin sex-agent

# Or specify a custom address via --bind / -b or SEX_AGENT_BIND
cargo run -p sex-agent-server --bin sex-agent -- --bind 127.0.0.1:18097
```

Open **`http://127.0.0.1:8097/`** in your browser for the zero-CDN 6-card Control Panel (`Agent Gateway`, `Cron Pollers`, `Local GPU AI`, `Dograh Voice & Whisper`, `Radicle Seed Node`, `drag-vmm DeepFreeze`).

### CLI Flags & Environment Variables

> **Note:** `servers/sex-agent/src/main.rs` does **not** implement `--help`, `-h`, or `--version` (unrecognized flags are ignored and the server immediately binds and runs).

| CLI Flag | Environment Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--bind <addr>` / `-b <addr>` | `SEX_AGENT_BIND` | `127.0.0.1:8097` | HTTP/1.1 TCP listener address (CLI overrides env; `--bind` without a value falls back to env/default). |

---

## Runnable Use-Case Examples

### Use Case 1 — Inspect Bootstrapped Telemetry Across All 6 Subsystems

`AgentEngine::bootstrap_default()` boots pre-populated with Eliza/Tether sessions, `tweet-fetcher`/`iss-proxy` pollers, `sexgpu-nv`/`sex-cuda` devices, a queued Whisper subtitle job, the `zima` Radicle seed, and two `drag-vmm` microVMs:

```sh
curl -sf http://127.0.0.1:8097/health
curl -sf http://127.0.0.1:8097/api/status | python3 -m json.tool
```

### Use Case 2 — `drag-vmm` On-Demand Wake (`~35 ms`) & Denim DeepFreeze Lifecycle

Wake `xmeta-edge` from Denim DeepFreeze, inspect live compressed-RAM telemetry, sweep idle VMs, or hibernate manually:

```sh
GB="http://127.0.0.1:8097"

# 1. List microVMs (both start deep-frozen: 131072 KiB & 262144 KiB compressed)
curl -sf "$GB/api/vmm/vms"

# 2. Wake vm-xmeta on incoming traffic (~35 ms estimated wake)
curl -sf -X POST "$GB/api/vmm/vm-xmeta/wake"

# 3. Sweep VMs idle >= 300000 ms, or manually freeze vm-xmeta
curl -sf -X POST "$GB/api/vmm/tick"
curl -sf -X POST "$GB/api/vmm/vm-xmeta/freeze"
```

### Use Case 3 — Cron Pollers & Denim `AggressiveIdle` Sleep Hints

Evaluate due pollers and retrieve the current `DenimSleepHint` (`active`, `light-idle`, or `aggressive-idle`):

```sh
GB="http://127.0.0.1:8097"

curl -sf "$GB/api/pollers"
curl -sf -X POST "$GB/api/pollers/tick"
```

### Use Case 4 — Radicle Seed Smart-HTTP Ref Advertisement (`git-upload-pack`)

Query Git smart-HTTP refs by repo name (`sexos`), `.git` suffix (`sexos.git`), or Radicle RID (`rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5`), and verify read-only `git-receive-pack` enforcement (`403`):

```sh
GB="http://127.0.0.1:8097"

curl -sf "$GB/api/radicle/repos"
curl -i "$GB/git/sexos/info/refs?service=git-upload-pack"
curl -i "$GB/git/rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5/info/refs?service=git-upload-pack"

# Read-only seed rejects push attempts with HTTP 403
curl -i "$GB/git/sexos/info/refs?service=git-receive-pack"
```

### Use Case 5 — Inspect Local GPU VRAM Dispatch, Gateway Sessions & Whisper Queue + Run Rust Subsystem Suite

```sh
GB="http://127.0.0.1:8097"

curl -sf "$GB/api/ai/status"
curl -sf "$GB/api/gateway/sessions"
curl -sf "$GB/api/voice/queue"

# Exercise narhorn-bridge WS mux, Dograh VAD/Whisper, and VRAM spillover end-to-end:
cargo test -p sex-agent -p sex-agent-server
```

---

## HTTP & Git Smart-HTTP Reference

| Method | Path | Content-Type / Notes |
| :--- | :--- | :--- |
| `GET` | `/`, `/index.html` | `text/html` — Zero-CDN 6-card Control Panel WebUI (`5000ms` `/api/status` refresh). |
| `GET` | `/health` | `application/json` — `{"status":"ok","service":"sex-agent","active_sessions":2,"running_vms":N}`. |
| `GET` | `/api/status` | `application/json` — Aggregated state across all 6 subsystems (`gateway`, `voice`, `pollers`, `local_ai`, `radicle`, `vmm`). |
| `GET` | `/api/gateway/sessions` | `application/json` — Eliza/Tether sessions, token budgets, `narhorn-bridge` channels, and capabilities. |
| `GET` | `/api/voice/queue` | `application/json` — Dograh voice sessions & Whisper subtitle/note queue. |
| `GET` / `POST` | `/api/pollers`, `/api/pollers/tick` | `application/json` — Poller status, dedup stats, and `DenimSleepHint` evaluation. |
| `GET` | `/api/ai/status` | `application/json` — `sexgpu-nv` / `sex-cuda` / `cpu-fallback` VRAM budgets & job queue. |
| `GET` | `/api/radicle/repos` | `application/json` — Seed node DID (`zima.sexos.local`) and hosted Radicle repositories. |
| `GET` / `POST` | `/api/vmm/vms`, `/api/vmm/tick`, `/api/vmm/{id}/wake`, `/api/vmm/{id}/freeze` | `application/json` — `drag-vmm` VM states (`running`, `deep-frozen`), wake, freeze, and idle sweep. |
| `GET` / `POST` | `/git/{repo}/info/refs?service=git-upload-pack`, `/git/{repo}/git-upload-pack` | Git smart-HTTP pkt-line ref advertisement and side-band-64k `PACK` v2 (`git-receive-pack` returns `403`). |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-agent -p sex-agent-server
```

Verified passing **9/9** tests (`8` integration tests in `crates/sex-agent/tests/agent_integration.rs` and `1` daemon framing unit test in `servers/sex-agent`: WebSocket frame decoding, `narhorn-bridge` capabilities & budgets, Dograh VAD & Whisper subtitles/notes, pollers dedup/backoff/`DenimSleepHint`, GPU-to-CPU VRAM spillover, Radicle smart-HTTP `git-upload-pack`, `drag-vmm` wake/DeepFreeze, HTTP router/WebUI, and `usize::MAX` Content-Length framing).

### What Works Today & Current Scope

- **Zero external crate dependencies:** `crates/sex-agent` is pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) with zero third-party dependencies.
- **HTTP mutation surface:** Over HTTP, `sex-agent` exposes `POST` actions for `drag-vmm` (`/api/vmm/{id}/{wake,freeze}`, `/api/vmm/tick`), pollers (`/api/pollers/tick`), and Git `git-upload-pack`; gateway WS muxing, Dograh audio frame VAD/Whisper synthesis, and VRAM spillover job dispatch are exposed as Rust library APIs in `crates/sex-agent`.
- **Request size limit:** `servers/sex-agent/src/main.rs` enforces `MAX_REQUEST_BYTES = 256 KiB` and sets `Cache-Control: no-store`.
