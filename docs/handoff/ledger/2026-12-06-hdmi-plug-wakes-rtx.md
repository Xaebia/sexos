# HDMI plug-in wakes the RTX (hybrid graphics, Auto)

- sexacpi reads the FADT GPE0 block (`[sexacpi.gpe.block]`) and polls its status bits
  each pass (`[sexacpi.gpe]`, W1C clear); GPEs stay disabled in the kernel.
- GPE 0x0f runs the firmware's `\_GPE._L0F` (else `_E0F`), the order Linux uses
  (`[sexacpi.gpe.run]`). On the x17 it does `Notify(\_SB.PC00.PEG1.PEGP, 0x81)`.
- A 0x81 notify on a parked GPU's node calls `dgpu_policy::Policy::hotplug`: in Auto the
  GPU is wanted for `PLUG_MS` (15 s), then the idle window; a `Displays` use keeps it on.
- Broker: a WAKE answered "started" marks the policy Active (`claimed`); `Release` runs the
  clean release and power cut (`kept` when the driver is busy). Before, the policy stayed
  Powered and a reported use would have parked the GPU after the 15 s claim timeout.
- x17 proof: v374 on-demand-run1 (GPE 0x0f -> _L0F -> PEGP 0x81) and v376 on-demand-run2
  (plug-in alone woke the parked RTX in Auto, GSP ready 2096 ms, clean release, off ok=1,
  no IOMMU fault). Only plug-in fires GPE 0x0f on the x17, not unplug.
