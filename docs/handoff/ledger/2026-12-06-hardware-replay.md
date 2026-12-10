# Hardware replay: driver tests on what the x17 really answered

Date: 2026-12-06 (mega wave lane L13)

- `harness::trace` (no_std): trace events, `Recorder`/`RecIrq`/`RecClock` wrappers, `Tap`
  for driver glue with its own register trait, `LineBatcher` sending budgeted
  `[trace.NAME] s=N e="..."` record lines.
- `harness::replay` (`replay` feature): `Trace` (file and log parsing), `Player` with
  strict and loose play, `ReplayRegs`/`ReplayIrq`/`ReplayClock`/DMA replies, `Report`
  (`exact`, `faithful`, first divergence, unrecorded reads, new writes).
- `scripts/replay/extract.py` files traces from Tether logs into `hw-reports/traces/<machine>/`.
- First users: `crates/sex-wifi/tests/hw_replay.rs` (bring-up to ALIVE),
  `crates/sex-gpu-intel/tests/hw_replay.rs` (boot display readout); example in
  `crates/harness-template/tests/replay.rs`.
- Rule (docs/sdk/HARDWARE_REPLAY.md, docs/ci/X17_TRAIN.md): a driver PR that replays
  faithfully merges on P0 and takes a train slot, not a dedicated build.
- Not yet: the recording glue in the services (Wi-Fi, Intel display first, then HDA,
  NVMe, xHCI, touchpad) and the first x17 recordings; those need a train.
