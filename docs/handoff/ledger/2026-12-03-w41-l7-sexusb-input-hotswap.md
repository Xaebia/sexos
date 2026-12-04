# Wave 41 Lane 7 (W41-L7) Handoff Ledger — `SexUSB` & `SexInput` Zero-Drop Live Hotswap State Capsules

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 41 / Lane 7 (`W41-L7`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l7-browser-creative`
- **Branch:** `next-wave/w41-l7-sexusb-input-hotswap`
- **Base Commit:** `aa0a26192` (`chore(wave-40): integrate Wave 40 zero-drop SXSX hotswap across 7 servers (400 lanes, 87 CI fuzz bins)`)

## Deliverables

1. **`servers/sexusb/src/hotswap_state.rs`** — **`SexUSB` Zero-Drop Live Hotswap State Capsule**:
   - Pure-Rust `#![no_std]` zero-heap (fixed-capacity arrays, no `alloc`), `#![forbid(unsafe_code)]`, pure-integer (`+soft-float` safe), zero external dependencies.
   - Public types & API: `UsbHotswapState`, `UsbDeviceLease`, `XhciRingSeq`, `SessionContinuityReport`, `UsbHotswapError`, `verify_session_continuity`, and `sha256`.
   - **Connected USB Device Lease & xHCI Ring Preservation:** Preserves up to `MAX_USB_DEVICES = 32` connected device leases (`slot_id`, `bus`, `address`, `vid`, `pid`, `device_class`, `hid_report_len`, `fido2_channel_id`, `active_endpoints_mask`, `suspended`) and up to `MAX_XHCI_CONTROLLERS = 4` xHCI command/event ring sequence counters and PCS/CCS cycle bits, with strict bounds and uniqueness validation.
   - **FIDO2 (`CTAPHID`) & HID Session Continuity:** `verify_session_continuity` enforces monotonic hotswap generation, non-regressing xHCI ring sequence numbers, and zero-drop preservation of all active FIDO2 channels and HID device leases across pre-swap and post-swap snapshots.
   - **Deterministic Binary Codec + FIPS 180-4 SHA-256:** Canonical little-endian framing (`SXUS` v1 header + payload + trailing 32-byte SHA-256 tag verified in constant time).
   - **10 Unit Tests** covering full roundtrip encode/decode, max-capacity 32-device encoding within `MAX_ENCODED_LEN`, single-bit tamper detection via SHA-256, header/magic/version/truncation/trailing-byte rejection, buffer-too-small rejection, slot/address/bus/FIDO2 channel invariant checks, duplicate detection, FIDO2 & HID session continuity pass/fail verification, and the NIST FIPS 180-4 `"abc"` SHA-256 vector.

2. **`servers/sexinput/src/hotswap_state.rs`** — **`SexInput` Zero-Drop Live Hotswap State Capsule**:
   - Pure-Rust `#![no_std]` zero-heap (fixed-capacity arrays, no `alloc`), `#![forbid(unsafe_code)]`, pure-integer Q16.16 fixed-point (`+soft-float` safe), zero external dependencies.
   - Public types & API: `InputHotswapState`, `ActiveGestureState`, `GestureKind`, `StuckKeyPolicy`, `InputHotswapError`, `modifiers`, and `sha256`.
   - **Keyboard, Pointer, Touchpad & Gesture State Preservation:** Preserves monotonic `generation`, modifier bitmask, bounded `pressed_scancodes` (`MAX_PRESSED_SCANCODES = 16`), active `keymap_layer_id` (`0..8`), key repeat timing (`repeat_delay_ms`, `repeat_rate_ms`), Q16.16 pointer sensitivity & acceleration, touchpad flags, and multi-touch gesture / chord state.
   - **Stuck-Key Prevention Policy:** `resolve_stuck_keys` supports both `StuckKeyPolicy::AutoReleaseOnHydrate` (emits synthetic key-up scancodes and clears modifiers on hydrate) and `StuckKeyPolicy::PreserveHeldKeys` (seamless hold preservation).
   - **Deterministic Binary Codec + FIPS 180-4 SHA-256:** Canonical little-endian framing (`SXIN` v1 header + payload + trailing 32-byte SHA-256 seal verified in constant time).
   - **10 Unit Tests** covering full roundtrip encode/decode, max-capacity 16 pressed scancodes & overflow rejection, zero/duplicate scancode rejection, stuck-key auto-release and preserve policies, layer/repeat/Q16.16 pointer bounds validation, gesture finger-count invariants, SHA-256 payload tamper detection, header/truncation/trailing-byte/buffer-size rejection, and the NIST FIPS 180-4 empty-string SHA-256 vector.

3. **Module Mounting (SHA-256-Pinned `main.rs` Untouched):**
   - `servers/sexusb/src/usb.rs` mounts `#[path = "hotswap_state.rs"] pub mod hotswap_state;`.
   - `servers/sexinput/src/keymap_layers.rs` mounts `#[path = "hotswap_state.rs"] pub mod hotswap_state;`.
   - Neither `servers/sexusb/src/main.rs` nor `servers/sexinput/src/main.rs` was modified.

4. **`docs/handoff/ledger/2026-12-03-w41-l7-sexusb-input-hotswap.md`** (this ledger).

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l7-browser-creative`:

```sh
rustc --edition=2021 --test -D warnings servers/sexusb/src/hotswap_state.rs -o /tmp/w41_l7_sexusb_hotswap && /tmp/w41_l7_sexusb_hotswap
rustc --edition=2021 --test -D warnings servers/sexinput/src/hotswap_state.rs -o /tmp/w41_l7_sexinput_hotswap && /tmp/w41_l7_sexinput_hotswap
python3 scripts/tests/test_self_wait_source.py
```

Results:
- **`servers/sexusb/src/hotswap_state.rs` (`-D warnings`):** `PASS` — 0 warnings, `10 passed; 0 failed; 0 ignored`.
- **`servers/sexinput/src/hotswap_state.rs` (`-D warnings`):** `PASS` — 0 warnings, `10 passed; 0 failed; 0 ignored`.
- **Zero-heap `#![no_std]` library check (`-D warnings`):** `PASS` — both modules compile cleanly under `#![no_std]` with no `alloc` and zero warnings.
- **`python3 scripts/tests/test_self_wait_source.py`:** `PASS` — `Ran 16 tests in 3.091s — OK` (all SHA-256 pins intact).
- **Scope Check:** Only the 5 allowed files created/modified inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l7-browser-creative` on branch `next-wave/w41-l7-sexusb-input-hotswap`; `servers/sexusb/src/main.rs`, `servers/sexinput/src/main.rs`, `kernel/src/`, `servers/sexgpu-nv/`, and root repo untouched; zero remote pushes.
