# Restart: full reset first (x17 experiment)

On the x17 the FADT reset register is I/O 0xB2 (the SMI command port), so the firmware's
SMM code performs the restart. Two restarts on 12-26 (one with the RTX held, one with it
parked in D3cold) stopped at stage 0x41 and came back in Dell SupportAssist; the boot-once
entry was still pending, so our loader never ran.

`restart()` now writes 0xCF9 0x0E first (full reset, power-cycles the platform as `cut`
does), marked as stage 0x45, with the FADT/CF9 warm/KBC/triple-fault methods kept as
fallbacks. `FULL_RESET_FIRST` turns it off. Next boot: `hw power.last_end` shows
`stage=0x45 ... full_reset_written` after a restart that used it.
