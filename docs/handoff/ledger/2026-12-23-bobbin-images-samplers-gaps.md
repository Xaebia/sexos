# Bobbin: images and samplers, find-bit, run-time vector indices, buffer vectors

The language gaps left after 64-bit integers and buffer addresses (#1676).

- Images: `texture2D`, `sampler`, `sampler2D` and `image2D`: textureLod, texelFetch
  (constant offsets too), textureGather, textureSize, imageLoad, imageStore, imageSize.
  Memory fences (`memoryBarrier*`, and a barrier() with device scope) are MEMBAR, plus
  ERRBAR and CCTL.IVALL past the workgroup, as ptxas writes them. Encodings match ptxas
  13.5 bit for bit.
- ABI addition: an image takes its binding's root-table slot, the same numbering as
  buffers; the slot's low word is header index | sampler index << 20. A texture and a
  sampler joined in the shader get a slot of their own after the bindings
  (`Kernel::images`, `Kernel::pairs`).
- Satin: `image.rs` writes texture headers and samplers (checked against NVIDIA's class
  headers), `Device::create_image` / `create_sampler`, `Commands::dispatch_bound`; caches
  are invalidated before each dispatch that uses images.
- findLSB/findMSB, run-time indices into local vectors, vectors and structs through
  bindings, buffer addresses and push constants, arrayLength, OpPtrAccessChain, and
  every compute built-in as a vector.
- Fixed: a buffer address computed in one arm of an `if` could be reused, stale, after it.
- Fixed: FADD, FMUL, FFMA and FMNMX results were read after 4 cycles by every
  instruction; Ampere needs 5 for anything but another FADD, FMUL or FFMA, and 7 for
  HMMA/IMMA sources. The first x17 run (42/43) caught it: FMUL then SEL read the old
  value in lang_vector_index. Waits now follow the Ampere table Mesa publishes, and the
  schedule checker refuses shorter ones. The schedules of 19 older kernels
  changed, ten of Zebra's among them; none had shown a wrong result.
- Simulator: a texture unit (pitch-linear 2D, bilinear and nearest, four address modes);
  it refuses a dispatch whose texture caches were not invalidated.
- Tests: three image shaders with exact expected values, Satin storing and sampling
  across dispatches, 4,000-seed differential fuzz, nvdisasm on every kernel.
- Not yet: 1D, 3D, cube, array and mipmapped images (they need block-linear memory),
  implicit derivatives, bias, and image atomics.
- x17: bobbinsuite 43/43, three runs in a row, on image v620 (first run 42/43, before the wait fix).
