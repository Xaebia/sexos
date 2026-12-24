# sexos_nvk_ttu_probe — raw TTU probe on x17 (RTX 3070, SM86)

## What it does
1. **noroot**: same as NAK `hw_tests::test_op_ttu_simple`: open a TTU
   session, write control/ray slots, no root node, read slot 0x30.
   On real hardware, every lane must read `0xffffffff` x4. This proves
   the TTU instructions run on SM86 through our NVK.
2. **blas / tlas / aabb**: puts the Blackwell (SM120) BVH word tables
   from Mesa MR 43624 in a buffer and writes the root pointer to slot
   0x20. It then traces a 4x8 grid of +Z rays and prints, per lane, the
   event class (slot 0x30 word1 & 0xfe000000) and the outputs. SM86
   probably uses a different node format. A clean `0xe0000000`
   (done/error) result with no fault is still useful: it means the
   root pointer path works.

## Mechanism (why this design)
The shader is plain GLSL compute with no Vulkan RT extension. All TTU
I/O goes through `shared uvec4 nvk_ttu[64]`, indexed by slot, with all
stores before all loads. The NVK pass `nvk_nir_lower_ttu_probe`
(Turing+, compute only) rewrites that variable into one contiguous
session: `ttuopen`, then the `ttust`s, `ttugo`, and the `ttuld`s, with
the last ld closing. NAK's backported `add_ttu_macrofuse_instrs` adds
the MACROFUSE.

Alternatives we rejected:
- A hand-assembled shader binary: NVK has no raw-binary path, and it
  would bypass RA and dependency tracking.
- A fake SPIR-V opcode: needs spirv_to_nir changes.
- The ray-query lowering: needs the BVH format we are trying to
  discover.

The shared variable name is the opt-in. A normal shader never uses it.

## Build / exit codes
- Host (any loader): `cc -DSEXOS_NVK_TTU_HOST sexos_nvk_ttu_check.c -lvulkan`.
  On lavapipe there is no probe pass, so outputs are zero and the
  program exits **0** (plumbing check only).
- SexOS: add `nvk_sexos_ttu_check` to build_nvk.sh next to the other
  check programs. Apply nak-ttu-backport.patch and
  nvk-ttu-probe-pass.patch first.
- Exit codes: 0 ok, 10 no GPU, 12 noroot did not return all ones,
  other values name the failing Vulkan step. Each submit prints
  `[nvk.ttu] submit case=X` first, with a 5 s fence timeout.

## Regenerate data
`python3 gen_ttu_check_data.py` (needs glslangValidator) rewrites
`sexos_nvk_ttu_check_data.h`.

## Probe v2 sweeps (R2b, 2026-12-23)
After the four base cases pass, the program runs about 60 variants of the
AABB and triangle scenes. Each changes one field (node header bytes, child
box bytes, primitive words, TLAS node, instance transforms) and sweeps 32
rays along x, y or z in 0.125 steps from -1. Each prints one line:
`v=NAME ax=A mask=HEX errs=N first=LANE s30=... s31=... s38=...`. A mask bit
set means that lane hit (lane i sits at -1 + 0.125 i). Variants that may make
the TTU reject or fault run last. Findings from v621:
`/mnt/project-files/gpu/ray-query/r2/x17-v621-ttu-findings.md`.
