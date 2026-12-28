# `sex-soma-abi` x17 A/B Integration Guide

Single binary, zero rebuild/reboot: flip `ADVISORY_SWITCH` between `Off -> Shadow -> On -> Off`.
All checks below are fail-closed (`Off` on any invalid byte) and 1-line guarded.

## 1. Scheduler (`kernel/src/scheduler.rs` — `tick` / `tick_sliced`)

```rust
let mode = sex_soma_abi::ADVISORY_SWITCH.mode();
if mode == sex_soma_abi::AdvisoryMode::On { /* apply validated AdvisoryPolicySlot core_hint */ }
// When mode == AdvisoryMode::Shadow, record (stock_p99_ns, soma_p99_ns, violation) only.
```

## 2. Power / DVFS Governor (`servers/sexacpi/src/power_governor.rs` — `update`)

```rust
let mode = sex_soma_abi::ADVISORY_SWITCH.mode();
if mode == sex_soma_abi::AdvisoryMode::On { /* apply validated DvfsPhase hint */ }
// When mode == AdvisoryMode::Shadow, feed O3ShadowGate::record(stock_mw, soma_mw, ...).
```

## 3. Display Frame Pacer (`servers/sexdisplay/src/frame_pace.rs` — `record_frame`)

```rust
let mode = sex_soma_abi::ADVISORY_SWITCH.mode();
if mode == sex_soma_abi::AdvisoryMode::On { /* apply validated ray_spp_budget / pacing hint */ }
// When mode == AdvisoryMode::Shadow, feed o2.frame_p99_ns.record(stock_p99_ns, soma_p99_ns, violation).
```

## 4. Promotion & Auto-Kill Sequence (Hardware A/B Train)

1. Boot `x17` with `ADVISORY_SWITCH = Off` (default) and capture stock baseline.
2. Flip `ADVISORY_SWITCH.set_mode(AdvisoryMode::Shadow)`; collect counterfactual pairs across `O2`, `O3`, and `O4`.
3. Promote to `AdvisoryMode::On` **only** when `gate.promote_ready()` returns `true` (`pairs >= min_pairs`, `soma_violations == 0`, exact mean regret `< -required_margin`).
4. On every sample while `Shadow` or `On`, call `gate.enforce_switch(&ADVISORY_SWITCH)` so consecutive regressions hitting `max_consecutive_regressions` immediately revert to `AdvisoryMode::Off`.
