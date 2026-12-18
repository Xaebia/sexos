# Kernel: RDRAND and CLFLUSH/MFENCE written as assembly

2026-12-18, self-build lane; agreed with the kernel thread.

`kernel/src/crash_log.rs` (boot id) used the `_rdrand64_step` intrinsic and
`kernel/src/iommu.rs` (`flush`, the VT-d table flush) used `_mm_clflush` and
`_mm_mfence`. The compiler that runs on SexOS (Cranelift) has none of the three and
compiles each to a trap with only a warning, so a kernel built on SexOS would have
stopped there. They are now `asm!`: `rdrand` behind the same CPUID guard, and `clflush` then
`mfence` in the same order.

RDRAND's carry flag is no longer read: when the CPU has no value it clears carry
and leaves zero in the register, and mixing zero into the boot id changes nothing,
which is what the old code did by skipping the mix.

The LLVM build emits `rdrand %rax; xor %rax,%r8` and `clflush (%reg); mfence`.
kernel/src is unchanged in size (28,287 of 28,287).
