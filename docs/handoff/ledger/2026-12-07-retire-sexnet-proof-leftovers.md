# 2026-12-07 — Lean SexOS: Remove Orphaned `sexnet` Proof Scripts & `DAILY_DRIVER_PROOF_PROFILE_V1.md`

## Summary
Follow-up cleanup PR to `#1293` (which retired the dead `SEXNET_PROOF_PROFILE_ENABLED` block from `servers/sexnet/src/main.rs`, archived at tag `archive/sexnet-proof-profile-2026-12-07`).

Removed the six orphaned host-side `sexnet` proof probe scripts and retired the matching V1 proof-profile doc:
- `scripts/host_arp_reply_observe_probe.sh`
- `scripts/host_dns_observe_probe.sh`
- `scripts/host_icmp_ping_observe_probe.sh`
- `scripts/host_tap_probe.sh`
- `scripts/host_tcp_established_env_probe.sh`
- `scripts/host_udp_echo_observe_probe.sh`
- `docs/handoff_html/legacymd/DAILY_DRIVER_PROOF_PROFILE_V1.md`

## Verification
- Confirmed zero callers in `.github/`, `tools/`, or active `scripts/`.
- `cargo test --manifest-path tools/sexbuild/Cargo.toml checks::tests` & `pipeline_guard::tests`: **passed**.
- Does not touch any runtime/x17 code (`x17-train` not required).
