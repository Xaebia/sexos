# Restart breadcrumb: the next start says how the last one ended

- Why: on 2026-12-22 the x17 hung twice on a warm restart after RTX use (v607, NVIDIA entry, GSP
  up, `gpu nvidia off` failing). The Tether log stops at "Restarting..." and nothing else
  survives the power button, so nobody could tell whether SexOS, the reset, the firmware or the
  next boot hung.
- The kernel writes a stage into the RTC alarm bytes (CMOS 0x01/0x03/0x05: battery-backed, not
  in the BIOS checksum, unused while the alarm interrupt is off; skipped if it is on): 0x10
  kernel started, 0x20 Files registered, 0x30/0x31 power begin/flushed, 0x40 restart entered,
  0x41/0x42/0x43 FADT/CF9/keyboard reset written, 0x44 triple fault, 0x50 off, 0x51 cut.
  Flags byte: 1 = a driver held a switched-power lease (the RTX) at the mark, 2 = unknown.
- The next start logs `[power.last_end] stage=0x.. gpu_held=.. what=...` from `acpi::init`.
  After a power-button recovery: 0x41-0x43 = SexOS wrote the reset, so the hang was firmware or
  loader; 0x30-0x40 = stuck inside SexOS's restart; 0x10 = the next boot hung in the kernel;
  0x20 = it ran and never restarted.
- sex-pcipm `Table::any_held` + `lease_handover::any_held_now` (try_lock, never waits).
- Stage 1 (this PR): writes are OFF (`MARK_WRITES = false`). Every start logs
  `[power.cmos_alarm] sec min hour reg_b` read only. Turn writes on only after several x17
  restarts show the firmware leaves these bytes alone (same values every start, alarm
  interrupt off). The bytes are standard RTC alarm registers, outside the BIOS checksum range
  (0x10-0x2D), but Dell's Auto On may use them, hence the read-only stage.
- Stage 2: writes ON. Evidence: 5 x17 boots (v620/v621, normal + NVIDIA entry, two after heavy
  RTX use) all read sec=0x51 min=0x47 hour=0x17 reg_b=0x02 across plain restarts. Not yet
  shown: a power-button start. The original bytes (0x51/0x47/0x17) are lost once written;
  they look like a stale alarm time and the alarm interrupt is off.
