# Hardware replay: prove driver changes without the laptop

SexOS has one test laptop (the Alienware x17 R1), one OTA path and a two-hour image
train. Most driver changes do not need the laptop to answer again: they need what it
**already answered**. Hardware replay writes those answers down once and plays them
back to the driver in host tests on every PR.

## The pieces

| Piece | Where | What it does |
|---|---|---|
| Trace format | `crates/harness/src/trace.rs` | One event per access: register and config reads (with the answer) and writes, interrupt bits taken, clock readings, DMA replies, step marks, `@` facts. |
| Recorder | `harness::trace::{Recorder, Tap, LineBatcher}` (no_std) | Wraps a driver's registers (or is called from glue with its own register trait) and sends `[trace.NAME] s=N e="..."` record lines, batched, budgeted, no allocation. |
| Filing | `scripts/replay/extract.py` | Pulls those lines out of a Tether log or `hw save` report into `hw-reports/traces/<machine>/<name>-<date>[-<label>].trace`. A lost line is an error. |
| Player | `harness::replay` (`replay` feature, host only) | Plays a trace back: `ReplayRegs`, `ReplayIrq`, `ReplayClock`, `Player::dma`, then a `Report`. |
| Driver tests | `crates/<driver>/tests/hw_replay.rs`, or `fuzz/drivers/tests/hw_replay_<driver>.rs` for drivers that live in a service (built from the real sources like the fuzz targets) | Run the driver's code against every trace filed for it. First users: `sex-wifi` (bring-up to ALIVE), `sex-gpu-intel` (the boot display readout) and Bell's HDA bring-up (`fuzz/drivers/tests/hw_replay_hda.rs`; DMA the device fills, like the RIRB, comes from `Player::dma_due`). `crates/harness-template/tests/replay.rs` is the copyable example. |

## Strict and loose

- **Strict**: the driver makes the same accesses in the same order. The report's
  `first_divergence` names the first one that differs. Use it for refactors that
  must not change behaviour at all.
- **Loose**: each register answers its own recorded reads in order, then keeps its last
  answer. A changed driver (more polls, reordered steps) still runs on real answers.
  The report lists **unrecorded reads** (registers the hardware never answered; they
  read all ones, like a missing device) and **new writes** (values the hardware never
  saw at that register). Those are exactly the parts of a change a trace cannot vouch
  for.
- `Report::exact()` = strict match and nothing left over. `Report::faithful()` = no
  unrecorded reads and no new writes. Driver tests assert `faithful()` at least.
- Interrupts, clock readings and DMA replies come at the point of the run where they
  happened (counted in register reads). Past the end of a register's recording, time
  moves with sleeps and extra polls, so the driver's own timeouts still end its waits.

## Recording a session

1. The service's glue wraps its register access in a `Tap` and logs `@` facts the test
   needs to rebuild the driver (device ids, revisions, DMA bus address, pool size),
   a `t` per step call and an `m step NAME` per step change. Budget it (a few thousand
   events) so a stuck poll cannot flood the log.
2. A train image with that glue boots on the x17; the OTA thread saves the Tether log
   (or `hw save`). Today: Display records the Intel boot readout on every boot
   (`hw trace.intel_display`), Bell records the HDA bring-up on every boot
   (`hw trace.hda`, codec answers as `d` events at their RIRB offsets), and Spindle `wifi trace on` restarts the Wi-Fi chip and
   records one bring-up (the saved network is joined again afterwards).
3. `python3 scripts/replay/extract.py LOG --machine x17r1 --label boot1` files the
   traces; `--list` shows what a log holds first. Commit them with the PR that uses
   them, or on their own.
4. Re-record when the hardware or firmware changes, or when a driver change shows
   unrecorded reads or new writes that are meant (a new feature touches new registers).

## The rule for driver PRs

A driver PR whose `hw_replay` tests pass **faithfully** on every trace filed for that
driver, and that changes no boot image piece (kernel, BOOT, firmware, boot entries,
ABI), needs only its **P0 CI** to merge. It rides the next x17 train (P3) for the
final check like everything else, but takes **a train slot, not a dedicated build**,
and nobody waits on it.

A PR whose replay report shows unrecorded reads or new writes is new hardware ground:
it needs a fresh recording (or its usual P3/P4 proof) before it is called proven.
Say which in the PR body: `replay: faithful on wifi-2026-12-07-boot1` or
`replay: new writes at reg 0x58 (needs recording)`.

## Running

    cargo test -p harness --features mock,replay          # format and player
    cargo test -p harness-template                         # the example
    cargo test -p sex-gpu-intel --test hw_replay           # Intel display readout
    cargo test -p sex-gpu-amd --test hw_replay             # AMD DCN 3.5+ readout (A14/Radeon 8060S)
    cargo test -p sex-wifi-mt76 --test hw_replay           # MediaTek MT7921/MT7925 probe (A14)
    SEXOS_WIFI_FIRMWARE_DIR=target/wifi-firmware cargo test -p sex-wifi --test hw_replay

Planned capture files for ASUS TUF A14 hardware trace intake:
- `hw-reports/traces/a14/amd-display-<date>.trace` (consumed by `sex-gpu-amd --test hw_replay`)
- `hw-reports/traces/a14/wifi-mt76-<date>.trace` (consumed by `sex-wifi-mt76 --test hw_replay`)

`scripts/driver_sdk_host_gate.sh` (CI host job) runs the first three;
`scripts/wifi_host_gate.sh` runs the Wi-Fi one with the fetched firmware.
