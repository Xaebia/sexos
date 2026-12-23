## 2026-12-23 NVK RT cores, step R2a: NAK TTU instructions + TTU probe

- Upstream Mesa (27.0-devel, MR 45929, Mary Guillemard) taught NAK the
  Tree Traversal Unit (the RT cores' coprocessor) instructions. Its commit
  message: "We know how to drive the TTU coprocessor but not the actual BVH
  format yet". No public driver writes an Ampere (SM86) BVH. Open MR 43624
  has a Blackwell-only (SM120) layout; work items 12265/12266 are open.
- Backported into `ports/mesa/patches/sexos-nvk-full.patch` on Mesa 25.0.3,
  as separate hunks, from these upstream commits:
  - ef5fe8c047f0728b0a1b7e06ad23fb65e8bcbb64 nak: Add TTU instructions
  - 81676b07e136d733124c0d43cc2b3b06852c81fd nak: Add a pass to handle
    TTUMACROFUSE insertion (`nak/add_ttu_macrofuse_instrs.rs`)
  - bc46dc1ce1264095c9f543f50c279c13f2041fe6 nir: Add NVIDIA-specific ray
    traversal intrinsics (`ttuopen_nv`, `ttust_nv`, `ttugo_nv`, `ttuld_nv`)
  - 22c08cc53bd024a1a9f971c005a6fd862648eca6 nak/hw_tests: Add a basic test
    for TTU instructions (compiles here; needs a GPU to run)
- Ours, not upstream: NVK pass `nvk_nir_lower_ttu_probe.c` (Turing+,
  compute only). A shader that declares `shared uvec4 nvk_ttu[64]` gets that
  array rewritten into one TTU session (open, stores, go, loads). No other
  shader is touched: the variable name is the opt-in.
- New check `nvk_sexos_ttu_check` (`ports/mesa/winsys/sexos_nvk_ttu_check.c`,
  `TTU_CHECK.md`): case noroot (the upstream hw test: every lane must read
  0xffffffff, proves the TTU runs on SM86 through our NVK), then blas/tlas/
  aabb with the Blackwell tables from MR 43624 at the root slot, 4x8 rays.
  Lines `[nvk.ttu]`; exit 0 ok, 10 no GPU, 12 noroot wrong.
  `make -C ports/mesa check-ttu-host` checks the plumbing on lavapipe only.
- `ports/mesa/winsys/bvh_dump/`: a Linux Vulkan tool that writes the
  acceleration structures a driver builds for 12 BLAS and 5 TLAS tiny scenes
  (raw buffer, serialized copy, manifest). Run against NVIDIA's own driver
  on the x17 it shows the Ampere node format. Its dumps are proprietary
  output: never commit them (`.gitignore`), keep them private, study only.
- Next (R2b): read the format from the probe answers and private dumps,
  write an NVK BVH encoder for it, then lower ray queries to TTU sessions
  and compare every ray with the R1 software path.
