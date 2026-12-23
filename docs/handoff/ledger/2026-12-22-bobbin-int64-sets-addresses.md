# Bobbin: 64-bit integers, descriptor sets above 0, buffer device addresses

Three gaps left after the shader-language chain (#1574), as llama.cpp's and Zebra's
Vulkan shaders use them.

- 64-bit integers are register pairs. add/sub (IADD3 carry-out + IMAD.X), mul
  (IMAD.WIDE.U32 + cross products), logic, shifts (SHF .U64/.S64 pairs, constant
  shifts of 32 or more move words), compares (ISETP + ISETP.EX), converts, bitcasts,
  LDG/STG.E.64, phis and selects. Every new encoding matches ptxas 13.5 bit for bit.
- Descriptor sets: set 0 keeps slot = binding (the old ABI); other sets take the
  root-table slots after set 0's highest binding in (set, binding) order. ABI addition:
  `Kernel::sets` / `Kernel::slot`; Satin `Commands::dispatch_sets`.
- Buffer device addresses (PhysicalStorageBuffer): pointers from push constants or
  memory, OpConvertUToPtr/PtrToU, access chains with constant offsets folded into the
  LDG/STG displacement. `lang::Case::addresses` passes slot addresses as push constants.
- Simulator: IADD3 carry, IMAD.X, ISETP.EX, 64-bit SHF (clamped amounts), 64-bit LDG/STG.
- Tests: lang_int64, lang_descriptor_sets, lang_buffer_addresses on the simulator and
  through nvdisasm; the compute API binds sets; 4,000-seed differential fuzz clean.
- x17: bobbinsuite expects 36/36.
