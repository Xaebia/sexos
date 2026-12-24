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
