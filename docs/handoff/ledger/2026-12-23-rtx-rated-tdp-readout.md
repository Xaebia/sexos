# RTX: read GSP's RATED_TDP state (why the clock sits at 1000-1121 MHz)

- x17 v625 speed-run4: SM clock 1000 MHz at 4 and 40 workgroups, 1121 MHz at full load,
  never the 1290-1620 MHz boost range. Telling GSP "AC" (PERF_SET_POWERSTATE) changed nothing.
- NVIDIA ctrl2080perf.h (535.113.01): RATED_TDP arbitration. "When clientActiveMask is zero
  (no power controller regulating TDP), the RM client requests FORCE_LIMIT", which holds the
  clocks at the RATED_TDP point (about base clock). That matches a fixed cap near base clock.
  NVIDIA's laptop driver starts the power controllers via the platform request handler
  (PMGR_PFM_REQ_HNDLR_STATE_LOAD_SYNC etc., platform_request_handler.c) from ACPI; we never do.
- Change (read only, nothing is set): `Session::rated_tdp_status` (0x2080206d, GUESS from the
  finn rule, the header names no command) and `Session::rated_tdp_control(client)`
  (NV2080_CTRL_CMD_PERF_RATED_TDP_GET_CONTROL 0x2080206e). sexgpu-nv logs
  `[nvidia.perf.rated_tdp] status=` and `client=0..4 input=` right after the first boost.
- Read: status Ok((0, _, 2, ..)) = no power controller active, RM forces the limit -> next is
  starting the power controllers (platform handshake), not overriding the limit.
  inputs: 0 default, 1 force exceed, 2 force limit, 3 force lock, 4 force floor.
- Host test: crates/sex-gpu-nv/tests/ga104_perf_rpc_large.rs session_reads_rated_tdp_without_changing_it.

## x17 v628 result
- `client=0..4 input=Ok(0)`: every RATED_TDP client asks DEFAULT, so nothing forces the
  rated-TDP limit. This lead is ruled out.
- `status=Err(Rm { what: 0x2080206d, status: 0x56 })`: GSP refuses the guessed status
  command (not supported). Kept as a harmless read; the per-client reads are the answer.
- Clock still 1121 MHz flat at full load. sexacpi shows the Alienware firmware profile is
  `balanced` (`[sexacpi.awcc.reading] ... profile=balanced`, CPU 98 C). Next test: Spindle
  `profile performance` / G-Mode, then the speed check again.
