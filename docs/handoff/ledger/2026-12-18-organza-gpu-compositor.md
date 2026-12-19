# Organza: desktop composition on the RTX 2D engine (step 1)

New crate `crates/organza` (GPL-3.0-only, no_std, host-tested): builds
command streams for the NVIDIA 2D engine (class 0x902D, methods from
open-gpu-doc `cl902d.h`) from a list of desktop items back to front:
fills and layers (wallpaper, windows, SilkBar, cursor) with copy or
premultiplied-over blending and a whole-layer opacity (fades), clipped to
the frame and a damage rectangle. `organza::cpu` composes the same list on
the CPU with the same rules: the reference GPU frames are checked against,
and the fallback without a GPU.

New program `organza_check` (`run organza_check`, RTX entry): an NVK v3
client like `nvkpin` that composes a 1080p desktop scene in VRAM (GPU-filled
wallpaper, two windows in VRAM, two read straight from pinned system
memory, one fading, one redrawn by the CPU each frame, SilkBar, cursor),
reads frames 0/299/599 back and compares every pixel with the reference,
and measures frames per second waited one by one and pipelined 8 deep.
Receipts: `[organza]`, `[organza.check]`, `[organza.bench]`.

Also in this change (library only, host-tested, not yet used by a service):
`organza::wire` (the Display -> GPU service scene page: sources, items,
checked decode) and `organza::defer` (Display's deferred window-content runs,
take-back and joining into rectangles). The GPU service and Display wiring
follow after their x17 proof.
