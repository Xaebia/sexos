# Wave 43 Lane 2 (W43-L2) Handoff Ledger — Hot-Pluggable Live Server Filters (`graft_filter` / `prune_filter`)

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 43 / Lane 2 (`W43-L2`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l2-silk-shell-split`
- **Branch:** `next-wave/w43-l2-live-filter-graft`
- **Base Commit:** `25711a7ed` (`chore(wave-42): integrate Wave 42 sex-ipc-fast microkernel primitives, W41 E2E suite & 91 CI fuzz bins (420 lanes)`)

## Deliverables

1. **`crates/sex-hotswap/src/live_filter_graft.rs`** — **Hot-Pluggable Live Server Filters (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external deps, pure integer arithmetic)**:
   - **`FilterPipeline`**: ordered chain of up to `MAX_FILTERS = 16` live filters spliced between `ChainEndpoint::ClientPd(client_pd_id)` and `ChainEndpoint::BackendServer(backend_server_id)` with zero restarts, zero dropped messages, bounded audit log (`MAX_AUDIT_EVENTS = 64`), and doubly-linked `upstream` / `downstream` chain continuity verification (`verify_chain_continuity`, `topology_links`).
   - **`FilterKind`**: `PacketInspector | AudioEqVst | FsCompression | FsEncryption | AuditTap | Custom`, each with canonical `default_fail_policy()` (`FailClosedDeny` for security/framing filters, `FailOpenBypass` for non-critical DSP/telemetry filters).
   - **`LiveFilter`**: bounded `rights_mask: u64`, `latency_budget_us: u32`, `fail_policy: FailPolicy` (`FailClosedDeny | FailOpenBypass`), `generation: u64`, `behavior: FilterBehavior`, live `upstream`/`downstream` endpoints, and per-filter counters.
   - **`graft_filter(position, filter, channel_rights_mask)`**: dynamically splices a filter at head/middle/tail with zero restarts; enforces `MAX_FILTERS = 16`, valid `position`, unique `filter_id`, strict capability non-amplification (`(filter.rights_mask & !effective_rights) == 0` where `effective_rights = self.channel_rights_mask & channel_rights_mask`), and overflow-safe cumulative latency budget enforcement.
   - **`prune_filter(filter_id)`**: cleanly detaches a filter from the live pipeline and reconnects `upstream -> downstream` directly with zero dropped messages, returning `PruneReceipt` and reclaiming latency budget.
   - **`hotswap_filter(replacement, channel_rights_mask)`**: in-place generation upgrade (`replacement.generation > active.generation`) enforcing capability non-amplification and cumulative latency budget with zero restarts.
   - **`process_message(payload)` / `process_message_with(payload, eval)`**: executes active filters in head -> tail order supporting inspection, transformation, explicit policy deny, and deterministic fault handling:
     - `FailPolicy::FailClosedDeny`: returns `MessageVerdict::FaultDenied`, keeps the security filter attached, and short-circuits downstream stages.
     - `FailPolicy::FailOpenBypass`: bypasses the faulted stage with the pre-filter payload, automatically `prune`s the faulted filter, reconnects `upstream -> downstream` directly, and continues downstream delivery with zero dropped messages.
   - **14 Unit Tests**: covering head/middle/tail `graft_filter`, `prune_filter` reconnection, unknown filter ID refusal, capability amplification refusal (including baseline & per-graft attenuation), duplicate `filter_id` and invalid position rejection, `MAX_FILTERS = 16` enforcement, cumulative latency budget + `u32::MAX` overflow enforcement & reclamation, ordered multi-stage transforms, policy deny short-circuiting, `FailClosedDeny` vs `FailOpenBypass` + auto-`prune` (single & consecutive faults), in-place `hotswap_filter` generation & guards, and `process_message_with` + `FilterKind` default policies.

2. **`docs/handoff/ledger/2026-12-03-w43-l2-live-filter-graft.md`** (this ledger).

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l2-silk-shell-split`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-hotswap/src/live_filter_graft.rs -o /tmp/w43_l2_live_filter_graft && /tmp/w43_l2_live_filter_graft
```

```sh
# #![no_std] + alloc + #![forbid(unsafe_code)] submodule compile check
rustc --edition=2021 --crate-type=lib -D warnings /tmp/w43_l2_nostd_harness.rs -o /tmp/libw43_l2_nostd.rlib
```

Results:
- **Unit Test Build (`rustc --edition=2021 --test -D warnings`):** `PASS` — 0 warnings, 0 errors.
- **Unit Test Execution:** `PASS` — `14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s`.
- **`#![no_std]` + `alloc` Submodule Compile (`-D warnings`, `#![forbid(unsafe_code)]`):** `PASS` — 0 warnings, 0 errors (`NO_STD_SUBMODULE_OK`).
- **Scope Check:** Only `crates/sex-hotswap/src/live_filter_graft.rs` and `docs/handoff/ledger/2026-12-03-w43-l2-live-filter-graft.md` created inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l2-silk-shell-split` on branch `next-wave/w43-l2-live-filter-graft`. Untouched: `crates/sex-hotswap/src/lib.rs`, `kernel/src/`, `servers/sexgpu-nv/`, root `/Users/xmacbookm5/Projects/Sex`. Zero remote pushes.
