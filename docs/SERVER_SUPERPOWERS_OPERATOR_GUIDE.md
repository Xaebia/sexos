# SexOS Zero-Reboot Server Superpowers — Operator & Developer Guide

> **Scope:** Practical operator and developer handbook for SexOS's zero-reboot server, snapshot, filter, shadow-canary, virtual-view, cross-machine migration, and capability-membrane subsystems built across Waves 40–43.
>
> **Canonical UI Terminology:** SexOS operator surfaces use **`graft`** (attach/stage), **`prune`** (detach/remove), **`hotswap`** (live zero-reboot replacement), and **`Reboot`** (full machine restart). All UI controllers (`HotswapDashboardState`, `LiveInspectorState`, `LiveMigrationHud`) enforce this vocabulary via `audit_canonical_terminology`.

---

## 1. Engineering Status: Host-Tested vs. Bare-Metal x17 Integration

All modules documented in this handbook share strict kernel/userspace portability invariants: `#![no_std]` (`alloc`-only where noted; zero-`alloc` for `MembraneRegistry`), `#![forbid(unsafe_code)]`, zero external crate dependencies, and pure integer arithmetic (`+soft-float` safe for `x86_64-sex.json`).

| Layer | Implementation Path | Current Status |
| :--- | :--- | :--- |
| Server `SXSX` / Kernel `SXKC` Capsules, Quiesce Coordinator, Shadow Canary | `crates/sex-hotswap/src/{sxsx_capsule,sxkc_kernel_capsule,quiesce_coordinator,shadow_canary}.rs` | **Host-tested library** (unit, invariant, E2E, fuzz) |
| Time-Travel Snapshots, Live Filter Graft, Shadow A/B Runner, Virtual Views, X9 Migration | `crates/sex-hotswap/src/{time_travel_snapshot,live_filter_graft,shadow_ab_driver,per_app_virtual_view,x9_server_migrate}.rs` | **Host-tested library** (unit, invariant, fuzz) |
| O(1) Revocable Capability Membranes | `crates/sex-ipc-fast/src/capability_membrane.rs` | **Host-tested zero-`alloc` library** |
| Settings Hotswap Dashboard, Spindle Live Inspector, Silk-Shell Migration HUD | `apps/settings/src/hotswap_dashboard.rs`, `apps/spindle/src/live_inspector_ui.rs`, `servers/silk-shell/src/live_migration_hud.rs` | **Host-tested UI state controllers** |
| Bare-Metal x17 Runtime Wiring | Kernel syscall traps, live IOMMU DMAR handoff, X9 transport sockets, Silk-Shell compositor bindings | **Pending bare-metal x17 integration** (not yet active on live x17 hardware) |

---

## 2. Quick-Reference SLA & Capacity Table

| Superpower | Primary State / Engine | SLA / Hard Bound | Capacity / Defaults |
| :--- | :--- | :--- | :--- |
| Live Server `hotswap` & Rollback | `HotswapDashboardState`, `QuiesceGate` | `< 4_000 us` (`< 4 ms`) quiesce/rollback | 7 core `boot_dag` servers; `HISTORY_CAPACITY = 32`; `DEFAULT_MAX_DRAIN_US = 2_000 us`; `MAX_CAPSULE_BYTES = 16 MiB` |
| Live Kernel `SXKC` `hotswap` | `HotswapDashboardState`, `sxkc_kernel_capsule` | `< 50_000 us` (`< 50 ms`) handoff | Strict monotonic `kernel_epoch`; A/B `BootSlot` fallback |
| Live Time-Travel Snapshots | `TimeTravelRing`, `LiveInspectorState` | `< 2_000 us` (`< 2 ms`) rewind | Engine: `MAX_SNAPSHOTS = 32`, `16 MiB` cap; UI: `64` checkpoints, `32 MiB` cap |
| Hot-Pluggable Live Filters | `FilterPipeline`, `LiveInspectorState` | Engine `2_000 us` / UI `500 us` cumulative | `MAX_FILTERS = 16` per channel; `MAX_AUDIT_EVENTS = 64` |
| Side-by-Side Shadow A/B | `ShadowAbRunner`, `LiveInspectorState` | Default `p99 <= 1.15x` (`11_500 bps`), `0` mismatches | `LATENCY_RING_CAPACITY = 256`; `DEFAULT_MIN_REQUESTS = 64`; `VIRTUAL_SINK_CAPACITY = 256` |
| Per-App Virtual Views | `VirtualViewRegistry` | Fail-closed defaults, monotonic attenuation | `MAX_MOUNTS_PER_VIEW = 32`; `MAX_NET_RULES_PER_VIEW = 64`; `1920x1080`, `4` surfaces |
| Cross-Machine `X9`+`SXSX` Migration | `MigrationSession`, `LiveMigrationHud` | `DEFAULT_MAX_CUTOVER_US = 15_000 us` (`15 ms`) | `DEFAULT_CUTOVER_THRESHOLD_BYTES = 64 KiB`; `DEFAULT_MAX_PRECOPY_ROUNDS = 16`; `MAX_TOASTS = 16` |
| O(1) Capability Membranes | `MembraneRegistry` | `O(1)` revoke; `<= 8` hops validate | `MAX_MEMBRANES = 128` inline slots; `MAX_MEMBRANE_DEPTH = 8` |

---

## 3. Live Server `hotswap` & Instant `< 4 ms` Rollback (Settings Dashboard)

**Sources:** `apps/settings/src/hotswap_dashboard.rs`, `crates/sex-hotswap/src/{sxsx_capsule,quiesce_coordinator,shadow_canary,sxkc_kernel_capsule}.rs`

### Core Architecture
- **Topological `boot_dag` Servers (`CORE_SERVER_NAMES`):** `collar`, `sexdrive`, `sexfiles`, `sexnet`, `sexbell`, `sexdisplay`, `silk-shell`.
- **`SXSX` State Capsules & `QuiesceGate`:** Holds incoming IPC calls (`DEFAULT_MAX_HELD_CALLS = 4_096`) during drain (`DEFAULT_MAX_DRAIN_US = 2_000 us`), exports a FIPS 180-4 SHA-256-sealed `SxsxCapsule` bound to `hash_capability_set`, hydrates the candidate generation, and replays held calls with zero dropped client connections. Multi-server upgrades execute in topological order with a reverse-order `RollbackJournal`.
- **Dashboard Controller (`HotswapDashboardState`):** Tracks `uptime_secs_without_reboot`, `reboots_avoided`, `kernel_epoch`, `sxkc_ready`, A/B `BootSlot` (`SlotA` / `SlotB`), per-server `ServerHotswapRow` (`Healthy`, `Quiescing`, `CanarySoaking`, `RolledBack`), and a 32-entry `HotswapHistoryRing`.

### Operator Workflow (`DashboardAction`)
1. **Trigger server `hotswap`:** Dispatch `DashboardAction::TriggerServerHotswap { service_name, quiesce_us, canary_ok }`.
   - If `quiesce_us < SERVER_QUIESCE_BUDGET_US` (`4_000 us`) and `canary_ok == true`, the server advances generation, enters `ServerHotswapStatus::CanarySoaking`, increments `reboots_avoided`, and earns `QuiesceBadge::WithinBudget` (`PASS`).
   - If `quiesce_us >= 4_000` (`OVER_BUDGET`) or `!canary_ok`, the dashboard immediately triggers `ActionOutcome::ServerAutoRolledBack`, pruning the candidate and restoring the prior generation.
2. **Verify soak via canary probe:** Dispatch `DashboardAction::RunCanaryCheck { service_name, healthy, latency_us }`. A healthy probe within `< 4_000 us` promotes the row to `ServerHotswapStatus::Healthy`; any failure or SLA breach auto-rolls back to `previous_generation`.
3. **Manual instant rollback:** Dispatch `DashboardAction::InstantRollback { target: RollbackTarget::Server(name) }` (or `RollbackTarget::Kernel`) to `prune` the active generation/epoch and restore the prior one without a `Reboot`.
4. **Live kernel `SXKC` `hotswap` or A/B `Reboot` staging:**
   - Dispatch `DashboardAction::TriggerKernelHotswap { quiesce_us, sxkc_verified }` when `sxkc_ready == true` (enforces `KERNEL_SXKC_BUDGET_US = 50_000 us`).
   - Dispatch `DashboardAction::StageRebootSlot { slot }` only when a full `Reboot` into the alternate A/B slot is intentionally scheduled.
5. **Render & audit:** Call `render_summary_lines()` for integer-formatted dashboard rows and `audit_canonical_terminology(&lines)` to verify vocabulary compliance.

---

## 4. Live Time-Travel Snapshots & `< 2 ms` Rewind (Spindle Inspector)

**Sources:** `crates/sex-hotswap/src/time_travel_snapshot.rs`, `apps/spindle/src/live_inspector_ui.rs` (`InspectorTab::TimeTravel`)

### Engine Guarantees (`TimeTravelRing`)
- Retains up to `MAX_SNAPSHOTS = 32` immutable `SnapshotEntry` checkpoints per server within `DEFAULT_MAX_TOTAL_BYTES` (`16 MiB`), evicting oldest checkpoints deterministically when full.
- Every checkpoint is sealed with pure-Rust FIPS 180-4 SHA-256 (`sha256`) and bound to the server's capability digest (`capability_digest_from_mask`).
- `rewind_to` / `rewind_to_with_cap_mask` enforces three invariants before restoring state:
  1. **Cryptographic integrity:** Recomputes SHA-256 over `state_bytes` (`TimeTravelError::IntegrityMismatch` on tampering).
  2. **Zero capability inflation:** Refuses divergent capability digests (`CapabilityDigestMismatch`) or expanded rights (`CapabilityInflation`).
  3. **Sub-2 ms rewind SLA:** Evaluates `INSTANT_REWIND_BUDGET_US = 2_000 us`, records a `RewindReceipt` (bounded `MAX_RECEIPT_HISTORY = 64`), and updates `RewindTelemetry`.
- Superseded future checkpoints move to `redo_stack` for `step_forward` until the next `capture_snapshot` starts a new timeline branch and prunes the obsolete redo branch. Use `diff_snapshots` (`snapshot_delta_bytes`) to inspect byte-level state deltas.

### Spindle Operator Workflow (`LiveInspectorState`, `InspectorTab::TimeTravel`)
- Default topology (`LiveInspectorState::with_default_topology`) registers `sexnet`, `sexaudio`, and `sexfs` with `DEFAULT_CHECKPOINT_MEMORY_CAP_BYTES = 32 MiB` and `MAX_CHECKPOINTS_PER_SERVER = 64`.
- Dispatch via `LiveInspectorState::dispatch`:
  - `InspectorAction::SelectTab(InspectorTab::TimeTravel)`
  - `InspectorAction::CaptureCheckpoint { server, state_bytes, captured_at_us, label, state_digest }`
  - `InspectorAction::RewindToCheckpoint { server, checkpoint_id, rewind_duration_us }` -> updates `RewindSlaBadge` (`WithinSla` for `< 2_000 us`, `ExceededSla` for `>= 2_000 us`).
  - `InspectorAction::StepForward { server }` -> advances along the captured timeline if `can_step_forward()`.

---

## 5. Hot-Pluggable Live Server Filters (`graft_filter` / `prune_filter`)

**Sources:** `crates/sex-hotswap/src/live_filter_graft.rs`, `apps/spindle/src/live_inspector_ui.rs` (`InspectorTab::FilterPipeline`)

### Engine Guarantees (`FilterPipeline`)
- Splices up to `MAX_FILTERS = 16` ordered `LiveFilter` stages onto an active IPC channel between a client Protection Domain (PD) and a backend server with **zero restarts** and **zero dropped messages**.
- **Supported `FilterKind`s & Default `FailPolicy`:**
  - `PacketInspector`, `FsEncryption`, `FsCompression`, `Custom` -> `FailPolicy::FailClosedDeny` (denies message on fault and remains attached so security policy is never bypassed).
  - `AudioEqVst`, `AuditTap` -> `FailPolicy::FailOpenBypass` (bypasses with pre-filter payload, auto-`prune`s the faulted filter, and reconnects `upstream -> downstream` with zero dropped messages).
- **Strict Capability Non-Amplification:** Every `graft_filter` and `hotswap_filter` enforces `(filter.rights_mask & !effective_rights_mask) == 0` across `rights::{READ_PAYLOAD, WRITE_PAYLOAD, DENY_MESSAGE, EMIT_AUDIT, CRYPTO_KEYSLOT, DSP_SCRATCH}`.
- **Cumulative Latency Bound:** Rejects grafts/hotswaps whose total stage latency would exceed `max_cumulative_latency_us` (`DEFAULT_MAX_CUMULATIVE_LATENCY_US = 2_000 us` in engine; `DEFAULT_FILTER_LATENCY_BUDGET_US = 500 us` per channel in Spindle UI).

### Spindle Operator Workflow (`InspectorTab::FilterPipeline`)
- Default channels in `LiveInspectorState::with_default_topology`:
  - `net.ingress` (`RIGHT_READ | RIGHT_INSPECT | RIGHT_AUDIT`)
  - `audio.dsp` (`RIGHT_READ | RIGHT_WRITE | RIGHT_TRANSFORM | RIGHT_AUDIT`)
  - `fs.block` (`RIGHT_READ | RIGHT_WRITE | RIGHT_TRANSFORM | RIGHT_CRYPTO | RIGHT_AUDIT`)
- Dispatch `InspectorAction::GraftFilter`, `InspectorAction::HotswapFilter`, or `InspectorAction::PruneFilter`.
- Violations fail closed with `InspectorError::CapabilityAmplificationRefused`, `FilterLatencyBudgetExceeded`, or `FilterLimitReached`.

---

## 6. Live Side-by-Side Shadow-Canary A/B Driver Evaluation

**Sources:** `crates/sex-hotswap/src/shadow_ab_driver.rs`, `apps/spindle/src/live_inspector_ui.rs` (`InspectorTab::ShadowAb`)

### Engine Guarantees (`ShadowAbRunner`)
- Mirrors live IPC requests simultaneously to the active `primary` (v1) instance and a candidate `shadow` (v2) instance attached via `graft_shadow`.
- **Zero External Side Effects:** Shadow outputs are captured in `ShadowVirtualSink` (`VIRTUAL_SINK_CAPACITY = 256`) and never committed to MMIO, DMA, or disk. Under `ShadowPolicy::DenyExternalSideEffects`, any attempted external side effect immediately triggers `MirrorOutcome::PruneShadowSideEffectViolation` and transitions the runner to `ShadowAbState::PrunedSideEffectViolation`.
- **Parity & Exact Integer Latency Telemetry:** `mirror_request` compares `(status_code, response_sha256, latency_us)`, populates 256-sample `LatencyRing`s (`p50`/`p95`/`p99`), and computes exact basis-point ratios (`BPS_SCALE = 10_000` = `1.00x`).
- **Promotion via `hotswap` or `prune`:** `promote_shadow` succeeds only when:
  1. `total_mirrored >= min_requests` (`DEFAULT_MIN_REQUESTS = 64`),
  2. `mismatch_count == 0` and `side_effect_violations == 0`,
  3. `shadow_p99 <= primary_p99 * max_p99_ratio_bps / 10_000` (`DEFAULT_MAX_P99_RATIO_BPS = 11_500`, i.e., `<= 1.15x`).
  On promotion, `primary <- shadow` swaps atomically via `hotswap`, the old primary is `prune`d, and a `HotswapPromotionReceipt` is returned with zero `Reboot`.

### Spindle Operator Workflow (`InspectorTab::ShadowAb`)
1. `InspectorAction::StartShadowAb { service, primary_driver, shadow_driver, min_samples_for_promote, max_regression_bps_for_promote }`
2. `InspectorAction::RecordShadowTelemetry { service, samples_delta, mismatches_delta, primary_p99_us, shadow_p99_us }` -> inspect `parity_bps()` and `p99_speedup_bps()` (`+` speedup, `-` regression).
3. `InspectorAction::PromoteViaHotswap { service }` (enforces `ShadowParityMismatchRefused`, `ShadowInsufficientSamples`, `ShadowLatencyRegressionRefused`) or `InspectorAction::PruneShadow { service }` to discard the shadow cleanly.

---

## 7. Per-App Virtualized Server Views (`VirtualViewRegistry`)

**Sources:** `crates/sex-hotswap/src/per_app_virtual_view.rs`

Provides per-application (`AppPdId`) isolated server views via capability-routed overlays — **zero Linux namespaces, zero containers, zero root privileges**.

### Three Isolated Subsystems
1. **Virtual Filesystem Overlay (`VfsOverlayView`, `MAX_MOUNTS_PER_VIEW = 32`):**
   - Maps canonical prefixes (`/app`, `/tmp`, `/data`) to shared read-only base layers plus a per-app copy-on-write (CoW) upper layer with whiteout tombstones and per-mount byte quotas.
   - `vfs_read` / `vfs_write` / `vfs_delete` enforce strict canonical path normalization, refusing `..` traversal, NUL bytes, relative paths, prefix-boundary tricks, and unmounted escapes with `ViewError::PathEscapeDenied`.
2. **Virtual Network Namespace (`NetViewPolicy`, `MAX_NET_RULES_PER_VIEW = 64`):**
   - Default-deny IPv4 CIDR + port-range + protocol allowlist (`NetMode::Filtered`) or complete `NetMode::OfflineAirgap`.
   - Loopback (`127.0.0.0/8`) is isolated per `AppPdId` so sibling apps cannot reach each other's local sockets.
3. **Virtual Display & Audio Sandbox (`MediaViewBounds`):**
   - `MediaViewBounds::fail_closed(...)` defaults to `allow_screen_capture: false` and `allow_mic_capture: false`.
   - Clamps window dimensions (`DEFAULT_MAX_SURFACE_WIDTH = 1_920`, `DEFAULT_MAX_SURFACE_HEIGHT = 1_080`, `DEFAULT_MAX_SURFACES = 4`) via `clamp_display_surface` and scopes clipboard access via `ClipboardScope`.

### Lifecycle & Monotonic Attenuation
- `register_view` creates a root app view; `derive_child_view` forks a child view only if every mount, network rule, and media bound is a strict subset of the parent's (zero privilege escalation); `revoke_view` immediately invalidates the view (`ViewError::ViewRevoked`).

---

## 8. Cross-Machine `X9`+`SXSX` Live Server Migration & Silk-Shell HUD

**Sources:** `crates/sex-hotswap/src/x9_server_migrate.rs`, `servers/silk-shell/src/live_migration_hud.rs`

### `MigrationSession` State Machine (`SXMG` v1 Wire Protocol)
```text
Idle -> MutualAttestation -> PreCopyRounds -> QuiesceStopAndCopy -> TargetHydrate -> CutoverCommit
  |             |                  |                  |                   |
  +-------------+------------------+------------------+-------------------+--> AbortedSourceLive (zero data loss)
```
- **Mutual Collar Attestation:** Before any state byte leaves the source, `begin_attestation` + `verify_mutual_attestation` validate both source and target `AttestationProof`s using constant-time RFC 2104 `hmac_sha256` (`SXMG-COLLAR-ATTEST-V1`) and `ReplayTracker` (`MAX_TRACKED_NONCES = 4_096`).
- **Integrity-Protected Framing:** Every `MigrationFrame` uses a 48-byte `SXMG` v1 header (`MAX_FRAME_PAYLOAD_BYTES = 4 MiB`) + 32-byte FIPS 180-4 SHA-256 trailer verified with `ct_eq_32`.
- **Iterative Pre-Copy & Atomic Cutover:** `submit_precopy_round` streams dirty page deltas (`4 KiB` pages, up to `DEFAULT_MAX_PRECOPY_ROUNDS = 16`) until remaining dirty bytes `<= DEFAULT_CUTOVER_THRESHOLD_BYTES` (`64 KiB`). `begin_quiesce_stop_and_copy` -> `complete_stop_and_copy` -> `commit_cutover` completes within `DEFAULT_MAX_CUTOVER_US = 15_000 us` (`15 ms`), rebinding local IPC endpoints (`register_local_endpoint`) to remote `X9ProxyHandle`s and emitting a `CutoverReceipt`.
- **Fail-Safe Abort:** Any network drop (`on_network_drop`), target hydration failure (`on_target_hydrate_failure`), or cutover budget overrun (`abort`) transitions atomically to `MigrationState::AbortedSourceLive` (`SourceResumeReceipt`), leaving the source server running uninterrupted.

### Silk-Shell Non-Blocking HUD (`LiveMigrationHud`)
- **Non-Blocking Bounded Queue:** `MAX_TOASTS = 16` FIFO queue; `non_blocking = true` and `focus_stealing = false` invariant on every `HudToast`.
- **Severity Auto-Expiry (`tick(now_ms)`):** `HudSeverity::Info` expires after `3_000 ms`; `HudSeverity::Warning` and `HudSeverity::Rollback` expire after `6_000 ms`.
- **Supported `HudEventKind`s:** `ServerHotswapCompleted`, `KernelSxkcHotswapCompleted`, `InstantRollbackTriggered`, `TimeTravelRewind`, `FilterGrafted`, `FilterPruned`, `X9MigrationProgress` (pure-integer ASCII bar `format_progress_bar`, `0..=1_000` permille), `X9MigrationCommitted`, `X9MigrationAbortedSourceLive`.
- **Lock-Screen Privacy Redaction:** `suppress_sensitive_when_locked` defaults to `true` (fail-closed). Calling `render_visible_toasts(true)` strips service names, target node hostnames, filter names, and internal failure reasons while preserving generic status/progress banners (`RenderedToast::redacted == true`).

---

## 9. O(1) Revocable Capability Membranes (`MembraneRegistry`)

**Sources:** `crates/sex-ipc-fast/src/capability_membrane.rs`

Provides zero-`alloc`, constant-time revocable capability delegation across servers, apps, filters, and child views.

- **Fixed Inline Capacity:** `MAX_MEMBRANES = 128` slots, `MAX_MEMBRANE_DEPTH = 8` ancestor hops (`root -> app -> filter -> child`).
- **Rights Mask:** `RIGHT_READ`, `RIGHT_WRITE`, `RIGHT_EXEC`, `RIGHT_GRANT`, `RIGHT_SEND`, `RIGHT_RECV`, `RIGHT_MAP`, `RIGHT_REVOKE`.
- **Core Operations:**
  - `create_root_membrane(max_rights_mask)` -> allocates a root `MembraneId`.
  - `derive_sub_membrane(parent_id, max_rights_mask)` -> enforces strict monotonic attenuation `(child_rights & !parent_rights) == 0`, depth `<= 8`, and active parent chain.
  - `delegate_cap(membrane_id, rights_mask, target_object_id)` / `attenuate_cap` -> mints or narrows a `DelegatedCap { cap_id, membrane_id, membrane_gen, rights_mask, target_object_id }`.
  - `revoke_membrane(id)` -> **strict `O(1)`**: flips `active = false` and monotonically increments `generation` without walking delegated caps or child membranes.
  - `validate_cap(cap, required_rights)` / `check_cap` -> walks at most `8` ancestors, verifying `active && generation == recorded_gen` at every hop (revocation check strictly precedes rights check).
- **Slot-Recycling Safety & Verification:** Recycling a revoked slot increments `generation`, and each child binds to its parent's exact `parent_generation` — stale caps and descendants of recycled parents can never re-validate. Call `verify_invariants()` and `telemetry()` (`MembraneTelemetry`) for audit checks.

---

## 10. Host Verification Commands

Run inside the repository or active lane worktree to verify all controllers and engines directly with `rustc` (`-D warnings`, `#![forbid(unsafe_code)]`):

```sh
rustc --edition=2021 --test -D warnings apps/settings/src/hotswap_dashboard.rs -o /tmp/test_hotswap_dashboard && /tmp/test_hotswap_dashboard
rustc --edition=2021 --test -D warnings apps/spindle/src/live_inspector_ui.rs -o /tmp/test_live_inspector && /tmp/test_live_inspector
rustc --edition=2021 --test -D warnings servers/silk-shell/src/live_migration_hud.rs -o /tmp/test_migration_hud && /tmp/test_migration_hud
rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/capability_membrane.rs -o /tmp/test_cap_membrane && /tmp/test_cap_membrane
cargo test -p sex-hotswap
```
