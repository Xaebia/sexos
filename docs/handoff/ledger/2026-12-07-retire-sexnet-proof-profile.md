# 2026-12-07 — Lean SexOS: Retire Historical `sexnet` Proof Profile (`-7,475` `rustfmt` lines)

## Summary
Retires the dead historical `SEXNET_PROOF_PROFILE_ENABLED` e1000/ARP/ICMP/UDP/TCP/DNS/HTTP proof block in `servers/sexnet/src/main.rs` (explicitly unset by both `scripts/entrypoint_build.sh` and `tools/sexbuild/src/driver.rs`, and never built in any image or CI job), preserving the complete history at tag `archive/sexnet-proof-profile-2026-12-07` (`71f20a827`).

### Changes
- **Archive tag:** `archive/sexnet-proof-profile-2026-12-07` pushed at `origin/master` (`71f20a827`).
- **`servers/sexnet/src/main.rs`:**
  - Removed `SEXNET_PROOF_PROFILE_ENABLED`, `PHASE_M_RELIABILITY_ENABLED`, `DNS_SOURCE3_UDP_TX_ENABLED`, and the entire `if SEXNET_PROOF_PROFILE_ENABLED { ... }` block (~4,300 raw lines of hand-rolled e1000/ARP/ICMP/UDP/TCP/DNS/HTTP proof code).
  - Removed proof-profile-only helpers, statics, constants, and imports (`reserve_dma`, `dma_pool`, `http_get_build`, `build_dns_query_frame_source3`, `find_crlf`, `build_hex_peek`, `build_ascii_peek`, `parse_http_status_line`, `dns_source3_try_parse_and_cache`, `TcpState`, `TCP_*`, `DNS_A_CACHE_*`, `HTTP_*_BUF`, `NIC_RX_OWNER`/`NIC_TX_OWNER`, `RX_PERM_*`/`TX_PERM_*`, `L2_*`, `ARP_CACHE_*`, `spin::Mutex`, `AtomicU8`/`Ordering`).
  - Preserved the entire live `sex_net::Engine` + `web::Service` + `wifi::Wifi` + `virtio_net` + `nic::Live` service path, `command_probe()`, `handle_call()`, and the normal-boot markers (`[boot.default.profile]`, `[sexnet.passive.ready.fast]`) checked by `scripts/check_nic_discovery.py` and `scripts/nic_admission_gate.py`.
- **`scripts/entrypoint_build.sh` & `tools/sexbuild/src/driver.rs`:** Removed now-obsolete `SEXOS_SEXNET_PROOF_PROFILE` unset plumbing.
- **`scripts/self_wait_pins.py`:** Refreshed `timed` pin for `servers/sexnet/src/main.rs` (`bc6b4554...`).
- **Superseded stacked slice PRs closed:** `#1288`, `#1290`, and `#1292` (all three only touched code inside `SEXNET_PROOF_PROFILE_ENABLED`).

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `servers/sexnet/src/main.rs`: `9,190` → `1,715` (**-7,475 `rustfmt` code lines**; `5,481` → `912` raw code lines, `-4,846` total raw lines).
- `tools/sexbuild/src/driver.rs`: `806` → `806` (`0`).
- **Total net delta:** **-7,475 `rustfmt` code lines**.

## Verification
- `cargo check -p sexnet --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors; warnings reduced 25 → 14).
- `cargo test --manifest-path tools/sexbuild/Cargo.toml`: **15 passed, 0 failed** (including `pipeline_guard_passes_on_real_repo` and `all_three_checks_pass_on_real_repository`).
- `python3 scripts/tests/test_nic_discovery.py`: **3 passed, 0 failed**.
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1293.toml` covering DHCP (`net`), DNS + HTTPS fetch (`fetch https://example.com/`), and tether staying up (`shot` + `crashes`).
