# Bobbin and Satin: image atomics, 3D and cube gradients, run-time offsets, compressed formats

Follows 2026-12-23-bobbin-textures.md.

- Image atomics (`imageAtomicAdd`, Min, Max, And, Or, Xor, Exchange, CompSwap) on 32-bit
  texels of every shape: SUATOM with a bound handle. ptxas only has the form without a
  result, so the bits are Mesa NAK's (MIT) and nvdisasm reads them back as meant.
- Buffer and shared atomics: And, Or, Xor, and increment and decrement; every atomic also
  works through a buffer address (GL_EXT_buffer_reference).
- `textureGrad` of 3D and cube images, and with an offset: the hardware has no such
  instruction (or none a public compiler shows), so the shader works out the level, as
  Mesa does. These take one isotropic sample; an anisotropic filter would not apply.
- Texel offsets chosen at run time, and `textureGatherOffsets` (four gathers).
- Satin formats: 10:10:10:2, 11:11:10 float, shared-exponent float, and BC1 to BC7, sRGB
  forms included. Compressed images are tiled only. `texels.rs` decodes them on the CPU as
  the tests' reference; it agrees with Pillow's decoder on random blocks to its rounding
  to 8 bits.
- Tests: `texture_atomics`, `texture_gradients`, `texture_formats` (in satin_textures) and
  `lang_buffer_atomics`; bobbinsuite expects 46/46. The simulated texture unit uses the
  same `texels.rs`, so only the RTX checks that decoder against real hardware.
- Not yet: bias and implicit derivatives, multisampled images, 64-bit and float atomics,
  gradients with anisotropic filtering for 3D, cube and offset forms, BC6H and BC7 modes
  other than one each in the reference decoder.
- x17 (v621, RTX 3070), first try: "Illegal Instruction Encoding". The SUATOM form that
  names its image in a constant buffer (0x593) is printed by nvdisasm but refused by the
  RTX. Now the handle goes in a register (0x394, compare and swap 0x396), the form NAK uses.
