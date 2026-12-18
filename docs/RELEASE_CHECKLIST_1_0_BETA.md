# SexOS 1.0 Beta Release Checklist

Release tracking checklist for **SexOS 1.0 beta** on the **Alienware x17 R1** (Megawave 6, issue `#1557`, gate lane P20, docs/site lane P19).

Check off every item with a linked PR, CI run, or x17 log receipt before tagging `v1.0-beta`.

---

## 1. Round 0 Stability Gate

- [ ] Self-update (`#1527`) restricted to metadata sectors, legacy metadata treated as healthy, explicit boot confirmation wired, and **20× update/rollback loop** passes on x17.
- [ ] All open review notes from Megawave 3–5 PRs (`#1526`–`#1573`) resolved with commits or documented engineering decisions.
- [ ] Every x17-facing PR passed alone via its `scripts/x17/checks/pr-<N>.toml` check file before entering the combined image.
- [ ] Megawave 5 x17 receipts complete (sleep 100×, battery row, speed rows).
- [ ] Setup assistant (`#1526`) remains parked unless explicitly reopened.

## 2. Core Daily-Driver Proofs (P1–P18)

- [ ] `scripts/x17/run_checks.py` passes cleanly on the single candidate image (P20).
- [ ] 8 h desktop session on RTX/Hybrid without panic or hang (P1).
- [ ] x17 R1 device checklist complete (`docs/handoff/X17_R1_DEVICE_CHECKLIST_2026_11_19.md`) (P2).
- [ ] 2 h Bluetooth audio + built-in speakers/mic validated (P3).
- [ ] WPA3 Wi-Fi, Ethernet, and VPN validated (P4).
- [ ] 7-day soak log with no unrecovered fault or memory leak (P5).
- [ ] Real web browsing, calls, self-build, dev tools, documents, and Zebra verified (P6–P11).
- [ ] Scoreboard rows published honestly with hardware, config, and raw measurements (P18).

## 3. Privacy & Crash Telemetry Guardrails (P19)

- [ ] `privacy.telemetry_opt_in` (`spec/allocations/config/0087.toml`, `sex_config::id::TELEMETRY_OPT_IN`) defaults to `0` (strictly OFF).
- [ ] Legacy `/system/settings.toml` files without `telemetry_opt_in` remain OFF (`0`).
- [ ] `bash scripts/crash_log_host_gate.sh` passes (record round-trip, ring slots, service peer, consent fail-closed, PII/path/secret scrubbing, 4 KiB UTF-8 bound, no `boot` ID leak).
- [ ] `python3 scripts/tests/test_allocations.py` passes.
- [ ] `CARGO_TARGET_DIR=/tmp/sexos-release cargo test -p sex-config --lib` passes.

## 4. Public Website & Documentation (Issue `#1349`, P19)

- [ ] `https://xaebia.github.io/sexos/` returns **HTTP 200** (no 404).
- [ ] `.github/workflows/pages.yml` passes build + link/favicon/CSS validation (`python3 scripts/build_pages_site.py --out /tmp/sexos-pages --check`).
- [ ] Repository Settings → Pages → Source set to **GitHub Actions** (fallback `docs/index.html` + `docs/.nojekyll` also serve HTTP 200 in legacy mode).
- [ ] `python3 scripts/tests/test_pages_site.py` passes.
- [ ] `python3 scripts/hardware_list.py --check` passes (and any new real x17 `hw-reports/` file is regenerated into `docs/HARDWARE.md` and `docs/hardware.json`).
- [ ] `docs/USER.md`, `docs/USING_SEXOS.md`, `docs/BUILD_FROM_SOURCE.md`, `docs/TROUBLESHOOTING.md`, and release notes match the actual release binary and CLI commands.
- [ ] No stale `github.com/xirtus/Sex` URLs remain in `website/`.
- [ ] Comparative benchmark claims carry honest caveat note linking to reproducible scoreboard evidence.

## 5. Release Artifacts & Signing

- [ ] Build the candidate image strictly via `make full` (`scripts/entrypoint_build.sh`) with clean `spec/abi_inputs.sha256`.
- [ ] Publish assets to GitHub Release `v1.0-beta`:
  - [ ] `sexos-1.0-beta-x86_64.iso`
  - [ ] `sexos-1.0-beta-boot.img`
  - [ ] `sexos-1.0-beta-install-linux.sh`
  - [ ] `sexos-1.0-beta-install-macos.command`
  - [ ] `sexos-1.0-beta-install-windows.ps1`
  - [ ] `SHA256SUMS` (verified against every uploaded asset)
  - [ ] Signed `update.txt` + `update.sig`
- [ ] Update download links and SHA-256 digests in `website/index.html`, `docs/index.html`, and `docs/USER.md`.

## 6. Stranger End-to-End Smoke Test

- [ ] A stranger (not the build author) downloads the ISO from `https://xaebia.github.io/sexos/`, verifies `SHA256SUMS`, writes a USB stick using the guide, boots an Alienware x17 R1 (or matching UEFI PKU machine), joins Wi-Fi, opens Kaleidoscope, runs `hw` and `crashes`, and confirms telemetry is OFF by default.
- [ ] Andreas completes one full working week on the x17 R1 with no Linux fallback before promoting beta to final `v1.0.0`.
