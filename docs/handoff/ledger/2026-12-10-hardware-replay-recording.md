# Hardware replay: the first recorders on real hardware

Date: 2026-12-10 (mega wave lane L13, part 2; part 1 was PR 1177)

- Display (`servers/sexdisplay/src/hw_trace.rs`): every boot, the Intel readout from the
  first pipe to the panel's EDID goes out as `[trace.intel_display]` lines (budget 4000
  events, the refresh measurement's frame-counter spin left out), with `@ dev`, `@ lit`,
  `@ edp`. `crates/sex-gpu-intel/tests/hw_replay.rs` replays it.
- Network (`servers/sexnet/src/hw_trace.rs`): Spindle `wifi trace on`
  (`wifi_status::TUNE_TRACE = 3`, new value) restarts the chip and records one bring-up
  to ALIVE as `[trace.wifi]` lines (budget 12000): registers, DMA reads, a `t` per step
  call, `m step NAME` per step, `@ dev/sub/rev/rf/bus/pool/fw`. The saved network is joined
  again. `crates/sex-wifi/tests/hw_replay.rs` replays it.
- Proof: x17 train (`scripts/x17/checks/pr-N.toml`), then the OTA thread files the traces
  with `scripts/replay/extract.py`.
