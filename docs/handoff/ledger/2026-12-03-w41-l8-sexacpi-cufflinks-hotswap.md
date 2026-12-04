# Wave 41 Lane 8 (W41-L8) Handoff Ledger — `SexACPI` & `Cufflinks` Zero-Drop Live Hotswap State Capsules

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 41 / Lane 8 (`W41-L8`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l8-office-ai-suite`
- **Branch:** `next-wave/w41-l8-sexacpi-cufflinks-hotswap`
- **Base Commit:** `aa0a26192` (`chore(wave-40): integrate Wave 40 zero-drop SXSX hotswap across 7 servers (400 lanes, 87 CI fuzz bins)`)

## Pre-Flight Pin Check

- Audited `scripts/self_wait_pins.py`: neither `servers/sexacpi/src/main.rs` nor `servers/cufflinks/src/main.rs` is pinned, so mounting `pub mod hotswap_state;` in both servers is safe and does not disturb any self-wait pin.

## Deliverables

1. **`servers/sexacpi/src/hotswap_state.rs`** — **`SexACPI` Power/Thermal/Fan Zero-Drop Live Hotswap State Capsule**:
   - Zero-heap, pure `#![no_std]`-compatible, `#![forbid(unsafe_code)]`, pure-integer (`+soft-float` safe), zero external dependencies.
   - Public types & API: `AcpiHotswapState`, `PowerProfile` (`Performance` | `Balanced` | `PowerSaver`), `ThermalZoneState` (bounded up to `MAX_THERMAL_ZONES = 16`), `AcpiHotswapError`, `encode`, `decode`, `decode_or_failsafe`, `validate`, `add_thermal_zone`, `enforce_failsafe_fan_floors`, and `sha256`.
   - **Safety Invariants:**
     - `trip_critical_mc > trip_passive_mc` enforced on every active thermal zone, plus unique `zone_id`s and `thermal_zone_count <= 16`.
     - **Fail-Safe Fan Floor:** `fan_pwm_permille` is bounded to `0..=1000` and strictly refused if `fan_pwm_permille == 0` when `temp_millicelsius >= trip_passive_mc` (`FailsafeFanFloorViolated`). `enforce_failsafe_fan_floors` raises any under-floor zone at/above passive trip to `FAILSAFE_FAN_FLOOR_PERMILLE` (`250`).
     - `battery_soc_permille <= 1000`, canonical boolean bytes, and strict `PowerProfile` discriminant decoding.
   - **Wire Format & Integrity:** Magic `b"SXAC"`, version `1`, reserved zero field, explicit payload length, canonical little-endian fields, and trailing 32-byte FIPS 180-4 SHA-256 digest verified in constant time.
   - **10 Unit Tests** covering full roundtrip, `trip_critical_mc <= trip_passive_mc` rejection, zero-fan-at/above-passive-trip rejection, fail-safe floor enforcement, duplicate `zone_id` & 16-zone overflow rejection, out-of-range battery SoC & fan PWM rejection, SHA-256 tamper rejection, malformed header/truncation/trailing bytes/buffer-too-small rejection, forged valid-SHA-256 capsule safety rejection, and NIST FIPS 180-4 SHA-256 vectors.

2. **`servers/cufflinks/src/hotswap_state.rs`** — **`Cufflinks` Bluetooth 5.3 LE Audio / Multipoint Zero-Drop Live Hotswap State Capsule**:
   - Zero-heap, pure `#![no_std]`-compatible, `#![forbid(unsafe_code)]`, pure-integer (`+soft-float` safe), zero external dependencies.
   - Public types & API: `CufflinksHotswapState`, `BtDeviceLease` (bounded up to `MAX_PAIRED_DEVICES = 16`: `bd_addr: [u8; 6]`, `connected`, `le_audio_cis_handle`, `codec_id`, `battery_pct`, `rssi_dbm`, `multipoint_slot`), `CufflinksHotswapError`, `encode`, `decode`, `decode_or_fail_closed`, `validate`, `add_paired_device`, `set_adapter_powered`, `sanitize_fail_closed`, `effective_discoverable`, and `sha256`.
   - **Safety Invariants:**
     - `active_audio_device_idx` (when `Some`) must index an existing paired device (`idx < paired_device_count`) that is `connected == true`.
     - Duplicate `bd_addr` entries across paired devices are strictly rejected, as are counts `> 16` and `battery_pct > 100`.
     - **Fail-Closed Discoverability:** `discoverable` fails closed (`false`) whenever `adapter_powered == false`; `validate`/`encode`/`decode` reject `discoverable == true && !adapter_powered`, `set_adapter_powered(false)` / `sanitize_fail_closed()` clear `discoverable`, and `decode_or_fail_closed` returns a safe powered-off non-discoverable state on any decode error.
   - **Wire Format & Integrity:** Magic `b"SXBT"`, version `1`, reserved zero field, explicit payload length, canonical little-endian fields, and trailing 32-byte FIPS 180-4 SHA-256 digest verified in constant time.
   - **10 Unit Tests** covering full roundtrip, disconnected active audio device rejection, OOB active audio index rejection, duplicate `bd_addr` & 16-device overflow rejection, fail-closed discoverability when powered off, out-of-range `battery_pct` rejection, SHA-256 tamper rejection, malformed header/truncation/trailing bytes/buffer-too-small rejection, forged valid-SHA-256 capsule invariant rejection, and `decode_or_fail_closed` + NIST SHA-256 vectors.

3. **Server Mounts:**
   - `servers/sexacpi/src/main.rs`: mounted `#[allow(dead_code)] pub mod hotswap_state;`.
   - `servers/cufflinks/src/main.rs`: mounted `#[allow(dead_code)] pub mod hotswap_state;`.

4. **`docs/handoff/ledger/2026-12-03-w41-l8-sexacpi-cufflinks-hotswap.md`** (this ledger).

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l8-office-ai-suite`:

```sh
python3 scripts/tests/test_self_wait_source.py
rustc --edition=2021 --test -D warnings servers/sexacpi/src/hotswap_state.rs -o /tmp/w41_l8_acpi && /tmp/w41_l8_acpi
rustc --edition=2021 --test -D warnings servers/cufflinks/src/hotswap_state.rs -o /tmp/w41_l8_bt && /tmp/w41_l8_bt
rustc --edition=2021 --crate-type=lib -D warnings servers/sexacpi/src/hotswap_state.rs -o /tmp/libw41_l8_acpi.rlib
rustc --edition=2021 --crate-type=lib -D warnings servers/cufflinks/src/hotswap_state.rs -o /tmp/libw41_l8_bt.rlib
```

Results:
- **`python3 scripts/tests/test_self_wait_source.py`:** `PASS` — `Ran 16 tests ... OK` (neither `servers/sexacpi/src/main.rs` nor `servers/cufflinks/src/main.rs` pinned in `scripts/self_wait_pins.py`).
- **`servers/sexacpi/src/hotswap_state.rs` (`-D warnings`):** `PASS` — 0 warnings, `10 passed; 0 failed; 0 ignored`.
- **`servers/cufflinks/src/hotswap_state.rs` (`-D warnings`):** `PASS` — 0 warnings, `10 passed; 0 failed; 0 ignored`.
- **Pure `#![no_std]` library check (`--crate-type=lib -D warnings`):** `PASS` — 0 warnings, zero `std`/`alloc` dependencies.
- **Scope Check:** Only the 5 allowed files created/modified inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l8-office-ai-suite` on branch `next-wave/w41-l8-sexacpi-cufflinks-hotswap`; zero remote pushes.
