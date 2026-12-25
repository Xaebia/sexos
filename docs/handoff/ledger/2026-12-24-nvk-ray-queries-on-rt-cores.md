# NVK: ray queries on the RTX's ray tracing cores, behind NVK_RT_CORES (2026-12-24)

With `NVK_RT_CORES=1` on Ampere (GA10x), NVK writes a second tree in the 3070's own format
next to the software tree, and `rayQueryProceed` walks it on the ray tracing cores (TTU)
instead of in the shader. Without the switch nothing changes: sizes, tree and code are as
before (host check: blas 232 / tlas 552 bytes off, 896 / 1536 on).

Tree (format proven on the x17 by Bobbin's run v644; see `bobbin-ray-cores` notes):

- New pass `bvh/ttu_encode.comp` after the binary encode: one 128-byte node per internal
  node, children quantized to 8 bits per side with a power-of-two step, triangles as
  128-byte blocks (9 floats, id, format word), instances as 64-byte leaves with the BLAS root
  and the world-to-object matrix, AABB leaves as `[index, 0]`.
- The header's spare word holds `ttu_offset`. The RT UUID changes with the switch.
- Mesa 26's shared builder no longer waits before encoding, so the new pass has its own
  compute-to-compute barrier.

Shader:

- Every triangle and box is handed back to the shader (mode 0x02), which decides with the
  software tree's leaves as `nvk_build_ray_traversal` does: opacity, facing, cull flags,
  instance mask, tmin/tmax. The cores ignored cull bits on the x17, so the shader decides.
- One TTU session is one NIR intrinsic, `ttu_op_bundle_nv`, after upstream Mesa MR 43624
  (SM120). NAK expands it only after scheduling and register allocation
  (`lower_ttu_op_bundle.rs`): TTUOPEN.DUAL, TTUMACROFUSE, 8 predicated TTUSTs, TTUGO, 6
  TTULDs. Register allocation keeps its outputs off its inputs; `calc_instr_deps` puts every
  wait on the TTUOPEN and gives the stores one read scoreboard and the loads one write
  scoreboard, so no wait falls inside a session (host print checked).

x17 v651 (1,048,576 rays, timed by turns): 5,110 and 5,174 million rays a second with the cores,
809 and 804 without; 830,136 hits and wrong=0 in all four. In Fernbank Island the switch gave no
gain (v648). RT pipelines still walk in software.

Copies (follow-up commit): the header's spare word now holds `ttu_leaf_offset`. `copy.comp`
moves box-list addresses with the structure (a serialized structure holds them relative to
its start) and, when deserializing, rebuilds each instance leaf's BLAS root from the handle
list and that BLAS's `ttu_offset`. Compaction is a copy of the same size, so it is covered.

Speed (follow-up, 12-25): Bobbin's race on the x17 (v647) put this driver at about 2.5 to 3
times Bobbin's time, with the cores and in software alike. Two changes:

- The TTU tree is 12 wide. `ttu_encode.comp` now runs as one workgroup per build, breadth
  first: each node opens its IR descendants with the largest surface until it holds 12
  entries or only leaves, and hands out its child nodes' and leaves' slots in list order.
- Plain mode: the TTU pass records in the header (`ttu_flags`, header now 96 bytes) whether
  the tree has no boxes and every reachable triangle is opaque. A ray with no culling, skip
  or no-opaque flag then asks the cores for the closest hit themselves (how 0x20, ends 0x80
  for first hit), in one session, instead of handing every triangle to the shader.
