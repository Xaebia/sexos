# RTX: start the firmware with NVIDIA's values, and log what it says about clocks

- x17 Linux runs (mega-run-1): NVIDIA's open driver 535.113.01, on the firmware SexOS uses,
  runs at 1965 MHz / 109 W. SexOS: 1121 MHz. nouveau + the same firmware: 1061 MHz.
  Refusing the driver's platform, boost, perf and ACPI messages one group at a time, and all
  together, still gave 1950 MHz, so none of those is the cause.
- Left: what the start-up messages say, or NVIDIA's Vulkan driver against NVK (both slow runs
  used NVK). NOT proven yet; the x17 run decides.
- SexOS and nouveau both leave `GspSystemInfo.hypervisorType` 0, which names Xen. NVIDIA's
  driver sends 4 (none known) on the x17. We now send 4.
- Registry: we now send `RMSecBusResetEnable`, `RMForcePcieConfigSave`,
  `OpenRmEnableUnsupportedGpus` and `RmLogonRC`, all 1, as NVIDIA's driver does, and no
  longer nouveau's `RMDevidCheckIgnore`, which it does not send.
- Still unsent: host bridge ids, chipset flags, VF info, ACPI data (off in the fast c6 run).
- `[nvidia.clock]`: P-state mask, graphics and memory clock, temperature, at most every 2 s
  while Vulkan programs call, logged on change; `[nvidia.clock.limits]` raw limit counters.
  Reads only. The commands are not in public headers; they come from tracing nvidia-smi.
- Reference under full load on Linux: pstate_mask=0x1, 1965/1965/1932 MHz, 7000 MHz, 61-69 C.
- Tests: `rpc_payloads`, `session_reads_clocks_as_nvidia_smi_does`.
