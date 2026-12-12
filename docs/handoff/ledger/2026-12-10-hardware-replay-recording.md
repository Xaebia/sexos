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
- Bell (`servers/sexbell/src/hw_trace.rs`, added 2026-12-12): the boot's first `Hda::open` is
  recorded as `[trace.hda]` (budget 20000): controller registers, codec answers read from
  the RIRB (`d` at the ring offset), `@ bus/vendor/irq/result`.
  `fuzz/drivers/tests/hw_replay_hda.rs` replays it; `harness::replay::Player::dma_due`
  hands a ring's entries to the host pool after each register read.
- x17 v420 (2026-12-12): HDA and Wi-Fi recorded cleanly and are filed under
  `hw-reports/traces/x17r1/` (`hda-2026-12-12-v420`, `wifi-2026-12-12-v420`). Replay: Wi-Fi
  bring-up exact (96/96 reads, same steps to ALIVE); HDA faithful, reaches Ok. The Intel
  display trace ran out of budget in AUX polls (3845 reads of DDI_AUX_CTL_A): poll loops
  now go out as one `R OFF VAL N` event, the budget is 8000, and it records again next train.
- Readers: echoed and screen-wrapped log lines (Spindle `hw` output) are joined or skipped;
  interrupts, clock readings and DMA replies come due after the register read just before
  them on the machine, not after a global read count.
