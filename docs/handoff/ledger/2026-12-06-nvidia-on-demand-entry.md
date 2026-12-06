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
