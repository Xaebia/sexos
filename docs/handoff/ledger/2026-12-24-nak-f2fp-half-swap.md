# 2026-12-24: NAK packed the two halves of pack2x16float the wrong way round when one was a constant

**Symptom.** On the x17 RTX (v640), Rays House's denoiser returned blue = 1.0 in every pixel. Three
Rays House gates failed: the full renderer vs the reference path tracer, the denoiser A/B, and the
FPRD moonshot. Every other gate passed, and lavapipe was right. The denoiser ends with
`pack2x16float(vec2<f32>(hdr.z, 1.0))`.

**Cause.** In Mesa 25.0.3, `OpF2FP::legalize` (src/nouveau/compiler/nak/sm70.rs) calls
`swap_srcs_if_not_reg`, but F2FP is not commutative. From from_nir.rs, `srcs[0]` becomes the
high half and `srcs[1]` the low half. With a constant high half, the swap put the constant into
the low half: (x, 1.0) came out as (1.0, x). This hits sm86+ (the RTX 3070 is sm86) whenever one
half is an immediate.

**Fix.** Drop the swap and copy `srcs[0]` to a register when it is not one. This is what upstream
Mesa main does in `sm70_encode.rs` today (checked 2026-12-24; I did not pin down the upstream
commit that changed it). The change is in `ports/mesa/patches/sexos-nvk-full.patch`, regenerated
from the tree (pilot patches + full patch + edit). The other hunks only moved offsets and index
lines.

**Proof.** The x17 probe run (rays-house-gates-probe, v640) passed the barrier, shared-memory and
unpack checks but showed blue = 1.0 in all 8 denoiser frames. The rebuilt archive goes back to
the x17 in rays-house-gates. Any Rust or C program linking an older `vendor/nvk-lib-*` keeps the
bug.

**x17 result (v640, RTX entry, 12-24 20:08Z).** These ran against the fixed archive (fork `vendor/nvk-lib-888fd0992`):
- rays-house-gates: all gates PASS. The `pack2x16float` constant probe is exact, and the denoiser's blue came back (frame 0 RMSE 0.039, was 0.245).
- crossdress-vk (`vendor/nvk-programs-888fd0992`): DevilutionX ran at 401-420 fps, the same as the installed build (403-412). Doom ran at 256-281 fps, the same as the installed build on this image (253-285). The gap to the earlier ~320 is in how the driver waits for the GPU, which belongs to the RTX thread, not to this change.
- No vk.abort or lane faults.
