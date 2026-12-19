# Boot: device setup named part by part, and PCI power stalls that take the time they say

Megawave 6 lane P18 (issue 1557). Follows `2026-12-18-boot-quiet-shootdowns.md`.

## What changed

- `[boot.kernel.cost]` gains `dgpu`, `devmgr` and `network`; `devices` is now only the
  display hand-over. Every `[devmgr.lease]` line ends with `tsc=`.
- `hal::acpi::stall_us` waits by the TSC where CPUID gives its rate (Intel leaf 0x15).
  Without the rate it keeps the old loop of POST-port writes.

## Why

x17 image v540 (normal entry): dgpu 89 ms, devmgr 115 ms, network 0, display hand-over
3 ms. The lease marks put 68 ms of devmgr in the one Serial IO lease, whose only slow
step is a 10 ms D3hot to D0 stall. `dgpu::init` has one such stall too (D0 to D3hot):
89 ms less the 20 ms first PCI walk is the same 68 ms. The loop assumed a POST-port
write takes a microsecond; on this machine it takes several.

## Proof owed

x17 boot with this tree: `dgpu` and `devmgr` each about 58 ms lower, the Serial IO
controller and touchpad still work, the RTX still powers off (normal entry) and on
(NVIDIA entry), ACPI battery and lid still answer (AML Stall and Sleep use the same wait).
