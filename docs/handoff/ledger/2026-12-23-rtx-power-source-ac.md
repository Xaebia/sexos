# RTX: tell GSP-RM the laptop is on AC power

- (The MHz figures below came from a faulty clock reading; see 2026-12-23-nvk-speed-check.md.)
- x17 v621 speed-run2 (nvk_sexos_speed_check with VK_KHR_shader_clock): SM clock 1121 MHz flat
  under full FP32 load, 1060 MHz in an 18 s soak; RTX 3070 Laptop boost is 1290-1620 MHz. VRAM
  407 GB/s (fine). Exactly flat clocks look like a policy cap, not heat.
- NVIDIA's driver on laptops sends `NV2080_CTRL_CMD_PERF_SET_POWERSTATE` (0x2080205b, 4 B
  powerState, AC=0 / BATTERY=1) at init and on every AC change (open-gpu-kernel-modules
  535.113.01 osinit.c `RmPowerSourceChangeEvent`). SexOS never sent it.
- Change: `Session::set_power_source` (sex-gpu-nv rm.rs) + the NVK v3 service sends AC right
  before the first client's perf boost, log `phase=power_source ac=1 result=`.
- Real source, not always AC: sexacpi reads `_PSR` each second and sends PD53
  `nvidia_gpu::POWER_SOURCE_OP` (0x4e565053, arg1 AC=1 / battery=0) over ACPI_SLOT on every
  change and again every minute (PD53 may start or wake later). PD53 keeps it
  (`POWER_SOURCE`), tells GSP-RM at once in the serve loop (`[nvidia.power_source] told_gsp`),
  and again before the first client's boost (`phase=power_source ac=`). Not told yet: GSP's
  own default is left alone. Guess to prove on the x17: GSP was on its battery policy.
- If clocks stay at ~1121: next is the laptop platform handshake (GPS _DSM / PFM request
  handler: TGP mode, EDPp), which CPU-RM runs from ACPI and we don't.
