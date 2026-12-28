# Restart and off release a running RTX first

- Like Linux's nv_pci_shutdown (full driver teardown, then clear bus mastering) before a reboot.
- The kernel's OP_PREPARE to the ACPI service now waits (bounded by power::FIRMWARE_TICKS,
  10 s) for its `READY`, alongside the Files flush (FLUSH_TICKS, 5 s).
- sexacpi on OP_PREPARE: every woken GPU gets RELEASE with RELEASE_FOR_RESTART / RELEASE_FOR_OFF
  (PR 1695: PD53 closes program sessions instead of refusing), bounded 9 s, then `ready`.
  Logs `[sexacpi.prepare.gpu] at= kind= released= ms=` and `[sexacpi.prepare] kind= ready=`;
  the kernel's flush line adds `firmware=ready|late`.
- Not covered: the plain NVIDIA entry (driver held from boot, not broker-woken) is not in
  sexacpi's parked list, so nothing is released there.
- Restart with the RTX on takes about 5.5 s longer (GSP unload).

2026-12-26: on the NVIDIA entry the driver holds the card from boot, so the broker
never parks or wakes it and `prepare_gpus` skipped it (x17 v669 hang: stage 0x41,
gpu_held=1). With no parked GPU, sexacpi now asks PD53 to release with generation 0;
PD53 accepts generation 0 only for OFF/RESTART and only from the ACPI service (pd 50).
