# Bobbin and Satin chain lands: shader language, tensor cores, Zebra on the RTX

The night of 2026-12-18 built Bobbin (SPIR-V to sm_86) and Satin (compute driver core)
on x17 images v480..v513, each branch a superset of the last. This lands it on master.

- Bobbin: V4 shader language (select, phi, logic, signed math, conversions,
  GLSL.std.450, nested control flow, vectors, atomics), half floats, 8/16-bit ints,
  subgroup ops (SHFL/VOTE/POPC/BREV/FLO), function-local arrays and register spills in
  local memory, OpSwitch, int8/f16 tensor cores (IMMA, IDP4A, HMMA). Every encoding
  matches nvdisasm 13.5.
- Register count = highest register + 3 as ptxas counts it on sm_70+; one register
  short hung the RTX (v497). f16 NaN widens to 0x7fffffff, as the RTX does (v510).
- Satin: compute API (device, buffers, pipelines, command buffers), local-memory QMD
  sizing. sexgpu-nv: one NVK v3 lane per Vulkan program, boxed lane services.
- Apps: bobbinsuite (33 kernels), ozakirun (Ozaki FP64 GEMM via int8 slices), zebra GPU
  back end (crates/zebra-satin).
- x17 proof: v513 bobbinsuite 33/33, ozakirun identical=1024/1024, no GPU fault.
