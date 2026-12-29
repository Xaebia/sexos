# Drawing into several colors at once (2026-12-23)

- Bobbin: a fragment shader may write locations 0 to 7, floats or integers, and a depth.
  The results move into place all at once (`place_results`), so no copy overwrites another's
  source.
- Satin: `Pass::colors` takes up to eight targets of any formats it can draw into, each with
  its own clear, blending and channel mask (`State::blend`, `State::keep`). Indices may be
  8, 16 or 32 bits wide.
- `draw_check` draws a fourth picture: four formats at once with a gap in the locations,
  one blended, one masked, a depth from the shader, 16-bit indices. It is part of
  bobbinsuite's `satin_triangles` (`targets=0`).
- Still missing: stencil (its memory needs a page kind of its own), multisampling, clip
  distances.
