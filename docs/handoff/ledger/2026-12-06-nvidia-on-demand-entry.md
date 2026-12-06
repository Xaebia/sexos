# NVIDIA GPU on demand boot entry (x17)

- New last boot entry "SexOS with NVIDIA GPU on demand": the NVIDIA entry plus
  `CMDLINE=gpu=dormant`. The RTX starts parked and powered off; `gpu nvidia on` wakes the
  driver (WAKE + generation), `gpu nvidia off` asks for a clean release, then cuts power.
- Last entry, so existing entry numbers (DEFAULT_ENTRY, update state) do not move.
- Proof: x17 v363 (wake) and v372 dgpu-release-run2 (two on/off cycles, clean GSP unload,
  pristine restart, no VT-d faults) ran this exact command line on the NVIDIA entry.
- Needs sexgpu-nv built with gpu-clean-release (else off answers busy and power stays on).
- Not yet the main entry: that needs the GSP pack loaded on wake instead of as a boot
  module (machines without /EFI/SEXOS/NVGSP.PAK must still boot the main entry).

## GPE 0x0f handler probe

x17 v372 probe (RTX parked): GPE0 block SystemIo 0x1860 len 32; gpe 0x0f set three times
during four HDMI plug/unplug actions, nothing else new (0x61 fired before the test).
sexacpi now runs `\_GPE._L0F` (else `_E0F`) when 0x0f sets, then clears it, and logs
`[sexacpi.gpe.run]`; the handler's Notify shows as `[sexacpi.notify]`, naming the device
the firmware reports the hot-plug to. Only 0x0f runs; GPEs stay disabled in the kernel.

## HDMI plug-in wakes the RTX (Auto)

v374 on-demand-run1: GPE 0x0f -> `\_GPE._L0F` -> `Notify(\_SB.PC00.PEG1.PEGP, 0x81)`; at
the next wake the driver saw HPD asserted. Now a 0x81 notify on a parked GPU's node calls
`Policy::hotplug`: in Auto the GPU is wanted for `PLUG_MS` (15 s), long enough for the
GSP boot and the driver to look; a lit display (`Displays` use) keeps it on after that,
otherwise the usual idle window parks it. On and Off ignore it.
Broker wiring: a WAKE answered "started" marks the policy Active (driver claimed), and
`Release` runs the clean release + cut (`kept` when the driver is still busy, asked again
after another idle window). Before this the policy never left Powered, and a reported use
would have parked the GPU after the 15 s claim timeout.
