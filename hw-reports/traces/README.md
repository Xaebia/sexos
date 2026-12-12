# Hardware traces

What real machines answered, for replay in host tests
(`docs/sdk/HARDWARE_REPLAY.md`). One folder per machine (`x17r1`, `a14`, `qemu`),
one file per recorded session: `<driver>-<date>[-<label>].trace`, written by
`scripts/replay/extract.py`. Driver tests find their files by the driver prefix
(`wifi-`, `intel-display-`, `hda-`, `nvme-`, `xhci-`, `touchpad-`).

Traces hold register values, device ids and firmware replies. They never hold
user data: recording covers bring-up and readout, not traffic.
