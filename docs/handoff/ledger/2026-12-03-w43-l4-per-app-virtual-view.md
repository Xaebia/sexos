# Wave 43 Lane 4 (W43-L4) Handoff Ledger — Per-App Virtualized Server Views

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 43 / Lane 4 (`W43-L4`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l4-storage-net-speed`
- **Branch:** `next-wave/w43-l4-per-app-virtual-view`
- **Base Commit:** `25711a7ed`

## Deliverables

1. **`crates/sex-hotswap/src/per_app_virtual_view.rs`** — Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency, pure-integer-math (`+soft-float` safe) Per-App Virtualized Server Views (zero-container, zero-root capability-routed overlays):
   - **Registry & Protection Domains (`VirtualViewRegistry`, `VirtualView`, `AppPdId`, `ViewTelemetry`, `ViewError`):** Manages per-app isolated views across VFS, Network, and Media subsystems with monotonic generation tags, pure-integer security telemetry (`views_created`, `child_views_derived`, `views_revoked`, `path_escapes_denied`, `net_packets_allowed`, `net_packets_denied`, `media_denials`, `escalations_denied`), and single/cascading view revocation (`revoke_view(app_id, cascade_children)`).
   - **Virtual Filesystem Overlay (`VfsOverlayView`, `MountEntry`, `MountAccess`, `BaseLayerStore`, `normalize_virtual_path`):** Maps canonical virtual prefixes (`/app`, `/tmp`, `/data`) to shared read-only base layers plus per-app copy-on-write upper layers with whiteout tombstones and per-mount byte quotas (`max_upper_bytes`). Enforces strict canonical path normalization refusing `..` traversal, embedded NUL bytes, relative paths, prefix-boundary tricks (`/app` vs `/apple`), and unmounted path escapes with `ViewError::PathEscapeDenied`.
   - **Virtual Network Namespace (`NetViewPolicy`, `NetMode`, `NetRule`, `Ipv4Cidr`, `NetDirection`, `NetProtocol`, `NetPacket`):** Enforces default-deny per-app egress/ingress IPv4 CIDR + port-range + protocol allowlists, per-app isolated loopback (`127.0.0.0/8` checked against `owner_pd`), and fail-closed `NetMode::OfflineAirgap` mode.
   - **Virtual Display & Audio Sandbox (`MediaViewBounds`, `ClipboardScope`):** Clamps requested window surface dimensions (`clamp_surface_dimensions`), enforces fail-closed defaults (`allow_screen_capture: false`, `allow_mic_capture: false`, `allow_audio_playback: false`, `ClipboardScope::Denied`), and validates surface counts and scoped clipboard access.
   - **Monotonic Child View Attenuation (`derive_child_view`):** Live view cloning/forking enforcing strict monotonic subset checks across all three subsystems (mount prefixes, base layer & subpath binding, read-only/CoW mode, CoW upper quota, shadowed nested mounts, airgap/loopback/CIDR/port/protocol rules, display bounds, capture flags, and clipboard scope) — refuses any privilege escalation with `ViewError::EscalationDenied`.
   - **Unit Tests (16 tests):** CoW read/write isolation between two apps, whiteout delete isolation, read-only mount write/delete refusal, `..` traversal escape refusal, NUL/empty/relative path escape refusal, unmounted & prefix-boundary escape refusal, CoW upper byte quota enforcement, `OfflineAirgap` full packet refusal, CIDR/port/protocol allowlist + per-app loopback isolation, fail-closed media defaults & surface clamping, explicit media/clipboard grants, valid monotonic child attenuation, VFS/Net/Media escalation refusal (3 dedicated suites), and cascading view revocation.

2. **`docs/handoff/ledger/2026-12-03-w43-l4-per-app-virtual-view.md`** (this ledger).

*(Note: Per W43-L4 guardrails, `crates/sex-hotswap/src/lib.rs`, `kernel/src/`, `servers/sexgpu-nv/`, and root `/Users/xmacbookm5/Projects/Sex` were not modified.)*

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l4-storage-net-speed`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-hotswap/src/per_app_virtual_view.rs -o /tmp/w43_l4_test && /tmp/w43_l4_test
```

Plus `#![no_std]` + `alloc` submodule compilation check via `rustc --edition=2021 --crate-type=lib -D warnings`.

Results:
- **`per_app_virtual_view.rs` (`--test -D warnings`):** `0 warnings`, `16 passed; 0 failed` (`PASS`)
- **`#![no_std]` submodule compile (`-D warnings`):** `0 warnings` (`PASS`)
