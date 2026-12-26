# Organza: free upscaling of game images (2026-12-23)

A Vulkan game image smaller (or larger) than its window is stretched to the window
by the same 2D-engine copy that puts it on the desktop, so a game can render at
1440p and show at 4K for no extra pass.

- crates/organza: `scene::Scaled` item (whole image stretched to shown_w x shown_h,
  piece `dst` at stretched position ox/oy), `TwoD::blit_scaled_fixed` (32.32 origin
  and steps, bilinear), CPU reference = nearest sample under the pixel centre.
- Wire VERSION 2: item bytes 20..24 = sw/sh (0 = 1:1); one-sided or fill stretch refused.
- Display: `shown_image` accepts any image size up to 16x the window; pieces of a
  differently sized image carry the window size as sw/sh. PD53 maps them to `Scaled`.

Unproven on the x17: whether centre-mode sampling wants a half-texel origin offset,
filter quality at 1.5x/2x, cost of a scaled vs 1:1 blit.
