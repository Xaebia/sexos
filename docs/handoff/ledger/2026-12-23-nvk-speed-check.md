# NVK speed check: is the RTX 3070 at full clocks?

- New Mesa check program `nvk_sexos_speed_check` (ports/mesa/winsys/sexos_nvk_speed_check.c,
  shaders `sexos_nvk_speed_check_{alu,mem}.comp`, SPIR-V in `sexos_nvk_speed_check_spv.h`).
- Why: GSP-RM 535.113.01 has no public RM control that reads clocks, power or temperature
  (open-gpu-kernel-modules 535.113.01 ctrl2080perf/clk/thermal headers list none), and the
  GPU service already asks `INTERNAL_PERF_BOOST_SET_2X` (boost to max, infinite) at the first
  CtxCreate, which is what NVIDIA's own `kperfBoostSet_3x` sends on Ampere. So the check
  measures from outside: FP32 FMA rate -> SM clock estimate (40 SMs x 128 lanes, lower
  bound), a 16-byte copy between two 64 MiB device-local buffers -> VRAM GB/s, each timed with
  GPU timestamps, round after round (default 60) to show the ramp after idle and any
  thermal or power drop.
- Wiring: 'speed' added to the check list in `ports/mesa/patches/sexos-nvk-full.patch`
  (one word, hunk line counts unchanged), `build_nvk.sh` link list, `make check-speed-host`
  (lavapipe: proves the program runs; numbers are CPU numbers there).
- x17: `run nvk_sexos_speed_check [rounds] [alu_iters]`, receipts `[nvk.speed]`.
  Reference: RTX 3070 Laptop boost 1290-1620 MHz by laptop power, 448 GB/s VRAM peak.
- x17 v620 (speed-run1): VRAM 407 GB/s (91% of peak, memory clock fine); FP32 7.1 TFLOPS =
  ~700 MHz at 128 lanes/SM or ~1390 MHz at 64. Added a real clock: with VK_KHR_shader_clock,
  thread 0 of each alu workgroup reads the SM cycle counter and the GPU ns timer around its
  loop (`sexos_nvk_speed_check_aluclk.comp`), so each round prints `sm_mhz` (real) and
  `fma_per_sm_clk` (FP32 issue rate; 128 = both halves busy).
