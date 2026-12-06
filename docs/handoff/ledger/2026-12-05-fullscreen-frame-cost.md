# 2026-12-05 Full-screen frame cost, stage 1

x17 v343 measured Display at 19-64 ms per full-screen frame ([display.frame.cost],
/mnt/project-files/hdmi-pace-run3c-lines.txt). On the video frames (plan=text,
kpx=2019) 80-85% of render_kcyc was decor_split pixels: shadows and corner arcs
of windows lying under the full-screen window, computed pixel by pixel only to
land on covered pixels.

Changes (Display only, no ABI change, no DSF2 change):
- decor: gather notes the first opaque, unfaded window filling the work area
  (`cut`); rows at or below it skip every window under it. Output is identical:
  under a fully covering window with square corners only windows above it
  (the focused one) can shade or show through.
- publish_frame: an unchanged row is skipped with one slice compare; normal
  output (no night light, no dim) is one block copy per row instead of a
  volatile store per pixel.
- text_run: a program page row is a block copy plus a vectorised alpha mask
  instead of a volatile load per pixel.
- [display.frame.cost] gains `parts=prepare/strip/passes/back/publish` (kcyc):
  output store prepare, SilkBar strip rows, overlay passes after the body,
  output buffer wait + catch-up copy, whole publication (back included).

Next (stage 2): direct scanout of one full-screen program page (no compose,
no copy), aimed at the 360 Hz panel (2.78 ms a frame).

## Stage 1b (2026-12-06): SilkBar strip reuse

x17 v369 `parts=` showed the SilkBar strip at 35M of a 50M-cycle full frame
(15 of 21 ms): `top_strip_pixel` lays the bar out again for each pixel.
`strip_cache` keeps the last painted strip (1920 x 32 max, 240 KB taken from
the glyph cache so Display stays under service_restart's 2048 pages) with a
hash of everything the strip reads (SilkBar, clock text, tokens, metrics,
focus + title, notice, battery, tray status, bar animation, background-apps
state, theme). A full frame copies it when the hash matches. Every 16th reuse
paints fresh and compares; a difference logs `[display.strip.cache] miss=`
and three misses turn reuse off until reboot.

## Stage 1c: fade-in fast path (2026-12-06)

Image 378 (x17) showed the 23-73M-cycle decor frames are the opening fade of
the full-screen window: a fading window marks every pixel of its rows, and each
went through coverage + shadow walk + stack walk. decorate_row now takes a
short path when the top window is focused and fading, the pixel is inside its
fully covered span and lies over a settled, unfocused window's fully covered
span with no other focused window above it: out = blend(cur, under, fade),
which is what the general path computes there (cover = fade, no shadow).
Host bench (1920x1080, fading full window over 3 windows): 47.4 -> 30.1 ms per
frame, framebuffer FNV identical (a57bddaa00456dd4).

## Stage 1d: fade over wallpaper, runs, exact packed blend (2026-12-06)

x17 image 380 showed 0004 did not lower fade frames: there the opening
window fades over the wallpaper, which 0004 left on the general path. Now the
fast path also takes wallpaper (with or without other windows' shadow bands),
works out where its answer changes (window edges, insets, shadow bands) and
paints whole runs in one loop. window_shape::blend divides red and blue in
16-bit lanes with (v + 1 + (v >> 8)) >> 8, exact for every v <= 255*255
(new test compares it with the per-channel division). decorate_row marks
whole words. Host callgrind, instructions per 1920x1080 fade frame
(before 0004 / now): over windows 689M / 248M, over wallpaper 383M / 102M,
mid-zoom 468M / 190M; framebuffers identical. [display.strip.cache] now also
reports every 256 reuses and counts changed= (inputs moved, e.g. clock tick).
