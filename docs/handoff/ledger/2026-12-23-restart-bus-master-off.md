# Restart and off turn the RTX's bus mastering off first

- Linux on reboot or power off: NVIDIA's nv_pci_shutdown marks the device shut down, clears
  bus mastering and waits 1 us. Releases up to 590 send no firmware message. From 595 on, a
  full teardown runs only when no program uses the GPU. SexOS did nothing to the GPU, so a
  running RTX could still be doing DMA when the reset landed.
- kernel stop_everything() (restart and off): lease_handover::quiesce_for_reset clears
  Command bit 2 on every held switched-power lease, never waiting for the table, then waits
  1 us. Logs `[acpi.power.quiesce] bus_master_off_rows=`.
- Context: x17 warm-restart hangs on 2026-12-22 (thread "Fix x17 restart hangs after RTX use").
