# RTX: RATED_TDP was not holding the clock back

- x17 v628: `NV2080_CTRL_CMD_PERF_RATED_TDP_GET_CONTROL` (0x2080206e) answered 0 (default) for
  all five clients, so nothing forces the rated-TDP limit. GSP refused the guessed status command
  0x2080206d (status 0x56). The read-only log lines did their job and are removed again.
- The "1000-1121 MHz cap" this looked for never existed: see 2026-12-23-nvk-speed-check.md.
