# 2026-12-15T03-59-08Z_sexos_x17_shell_input_local_proof

- **Timestamp:** `2026-12-15T03:59:08Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-desktop-idle-input`
- **Verifier:** `PASS` via `bash scripts/input_modules_host_gate.sh; bash scripts/usb_wheel_host_gate.sh; bash scripts/shell_app_cleanup_host_gate.sh; cargo test --locked --offline -p sex-hid-touch; SEXOS_RECORDER=1 rustc --test --edition=2021 tests/recording_shell_controller.rs; python3 /tmp/x17-shell-wake.ILQfUC/final_desktop.py; python3 /tmp/x17-shell-wake.ILQfUC/close_receipt.py` (repaired=False)

## Task
Prepare Shell and Input idle improvements toward the physical x17 target of under 1,600 syscalls/s while the separate v451 ACPI build is in CI.

## Context
Codex worktree x17-denim-quiet-scan/Sex on codex/x17-shell-input-idle. Trial head 959048047e6517bbb8ba4f58b129856f95287c08. x17 still on v450 at time of local tests. QEMU has no matching I2C touchpad.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Keep the task keyed to useful deadlines. The native pad reports a 50 ms quiet timer and the watchdog can wake at 32 ms before a read is due.
**Action:**
```
Inspect Input timer, kernel inbox and interrupt wakes, and native v450 touchpad receipts. Add Pace::wait_ticks and the specific deadline test. Move the discovery clock read under its boot-only state checks and keep one interrupt take per Input turn.
```
**Observation:**
```
On the awake polled route the host tests observed one 50 ms idle wait, an unchanged 8 ms active read deadline, and a quick retry when overdue. Routed and inactive paths retain the 32 ms watchdog. Kernel mailbox wakes remain available. 40 touchpad tests, 32 Input module tests, and the USB wheel host gate passed.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Shell scheduled its lifecycle, clipboard, focus, document and notification polling twice in a row. Scope was a single pass and removal of unnecessary clock reads around inactive features.
**Action:**
```
Commits 52ca31b4a and 959048047. Build silk-shell and sexinput freestanding with cargo --locked --offline, validate key bytes, and repackage only those two ELFs for paired QEMU.
```
**Observation:**
```
Paired QEMU control Shell [63,52,52], final Shell [63,51,51]. Input control [172,171,171], final [172,172,171]. Native touchpad pacing remains unmeasured. Host checks passed for 25 cleanup cases, 12 accessibility key cases and six tray cases.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Separate failures in shared fixtures from the changed desktop behavior and require an independent execution receipt.
**Action:**
```
Run scripts/desktop_close_gate.py against control and first candidate. Run scripts/desktop_recording_host_gate.sh on both source revisions, focused recording_shell_controller tests, and python3 close_receipt.py on the final paired image.
```
**Observation:**
```
Both close fixtures stopped at the same missing filename view intent before interactive close. Both aggregate recorder host builds had the same absent read_override fixture seam. Five focused recorder controller tests passed. The final QEMU image received F11, logged target 15 close and cleanup ACK, and returned its zeroed pool rows.
```

## Verifier Notes
Focused tests ran after final source edits. Aggregate baseline failures were reproduced independently and remain outside this source change. Runtime logs and built image digests are in /tmp/x17-shell-wake.ILQfUC.
