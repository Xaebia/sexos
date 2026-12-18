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

## Display side (stage 2, first cut)

- `crates/organza/src/defer.rs`: `Deferred<N>` records window-content row runs
  in row order, hands parts back (`take`) when Display must blend over them on
  the CPU, and joins the rest into rectangles (`pieces`) for one GPU submission.
  Host tests: one window = one rect, refusals, split/take, full buffer, cut
  window coverage exact.
- `servers/sexdisplay/src/organza_out.rs` (feature `organza-desktop`, off by
  default): text_run's program-pixel copy is deferred while a body pass runs;
  decor takes back marked pixels before it blends; `raster_batch` finishes the
  copies after the body/strip pass, before glass, overlays and the cursor. The
  GPU link (`link::submit`) stays off until the kernel's three pieces land
  (frame spans lent to PD53, app pages offered, scene page); then the CPU
  copies every run, so the feature alone only moves the copies later.
  `[display.organza] gpu= cpu= runs= refused= taken= link=` every 600 frames.
- `frame_output::Target::span()` names the held span (0/1) for the GPU service.
- Host fixtures `tests/display_decor.rs`, `tests/display_frame_pipeline.rs`,
  `tests/display_surface_groups.rs` carry no-op `organza_out` stubs.
