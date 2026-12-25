# RTX: start the firmware with NVIDIA's values, and log what it says about clocks

- SexOS and nouveau both left `GspSystemInfo.hypervisorType` 0, which names Xen. NVIDIA's
  driver sends 4 (none known) on the x17. We now send 4.
- Registry: we now send `RMSecBusResetEnable`, `RMForcePcieConfigSave`,
  `OpenRmEnableUnsupportedGpus` and `RmLogonRC`, all 1, as NVIDIA's driver does, and no
  longer nouveau's `RMDevidCheckIgnore`, which it does not send.
- x17 v638: GSP starts fine, bobbinsuite 53/53. Math rate 11.7 TFLOPS, the same as v636 without
  these values, so they fix wrong inputs and are NOT a speed-up.
- Still unsent: host bridge ids, chipset flags, VF info, ACPI data.
- `[nvidia.clock]`: P-state mask, graphics and memory clock, temperature, at most every 2 s
  while Vulkan programs call, logged on change; `[nvidia.clock.limits]` raw limit counters.
  Reads only. The commands are not in public headers; they come from tracing nvidia-smi.
- x17 v638 readings: 1830 MHz (P3, memory 6000 MHz) under a 10 s full load, 1560 MHz in Doom,
  peak 1965 MHz, 64-66 C. Linux with NVIDIA's driver under full load: P0, 1965 MHz, memory
  7000 MHz, 61-69 C. So the clock is not what holds SexOS back; math per clock is
  (2026-12-23-nvk-speed-check.md).
- Tests: `rpc_payloads`, `session_reads_clocks_as_nvidia_smi_does`.
