# Every interrupt enters through the kernel's own stub

2026-12-18, self-build lane (megawave 6, P8), agreed with the kernel thread on
2026-12-18 07:08Z. Kernel-mode change: needs that thread's review and an x17 boot.

Why: the compiler on SexOS (Cranelift) has no `extern "x86-interrupt"` calling
convention and no `sym` operands in assembly, so it could not build the kernel. Now
it does (compiles and links; with the RDRAND/CLFLUSH change of PR 1519 no instruction
is replaced by a trap, and the result holds no SSE instruction).

What changed:

- `interrupts.rs`: the nine handlers the compiler wrote entry code for (wake, TLB
  shootdown, NMI, breakpoint, double fault, keyboard, SCI, generic IRQ, revoke key)
  are plain `extern "C"` bodies, entered through `switching_stub!`, the stub the
  timer and preempt vectors already use. The stub takes the handler's name as text
  and the error-code push (`"push 0"`, or `"nop"` for the double fault, where the
  CPU pushes one). NMI and double fault keep their own stacks (IST).
- `device_irq.rs`: the 64 device vectors each get that stub and a body exported as
  `sex_device_irq_<n>`; `HANDLERS` is a table of stub addresses.
- No `sym` operand is left in `interrupts.rs` or `scheduler.rs`. What the assembly
  names is exported under a `sex_k_` link name (`sex_k_pku_enabled`,
  `sex_k_gates_on`, `sex_k_finish_switch`, `sex_k_idle_core`, `sex_k_irq_wake` and
  the other eight); the Rust names stay. `scripts/check_timer_pkru.py` and
  `check_scheduler_switch.py` look for the new link names.
- The IDT is filled through one small closure for every stub-entered vector.
- Hand-laid assembly is marked `#[rustfmt::skip]`: without `sym` operands the
  formatter would put every `"push r15"` on its own line. A new guardrail test
  allows that mark in kernel/src on assembly only.
- `lib.rs` no longer asks for `abi_x86_interrupt`.

What is different at run time, for review:

- These nine and the device vectors now do what the timer entry does: all general
  registers saved (the compiler's entries saved only what the handler used), `cld`,
  `swapgs` when the interrupt came from a program, `lfence`, and PKRU opened for the
  handler and put back after it. Before, their handlers ran on the interrupted
  program's GS base and PKRU.
- NMI: `swapgs` is decided by the saved CS, as for every other entry. An NMI inside
  the few instructions of SYSCALL entry before `swapgs` sees kernel CS with the
  program's GS base and does not swap; its handler reads no per-core data (it only
  halts when the machine is stopping), as before.
- Cost per interrupt: about 30 more instructions (15 pushes and pops, PKRU).
- Size: kernel/src +17 lines (budget file 2026-12-18-interrupt-entries-shared-stub.toml);
  64 device stubs of 156 bytes each replace 64 compiler entries.

Checked on a build machine: the kernel builds with LLVM and with Cranelift; the
disassembled stub is the timer stub with another call target; self-wait pin for
`interrupts.rs` renewed (entry code only); ABI input hashes renewed; kernel size
within budget and ceiling. Not yet booted: wanted on the x17 before merge, from
both of its boot entries, with keyboard, a device interrupt (NVMe, Wi-Fi), a TLB
shootdown across cores, sleep and wake, the power button (SCI), a program that runs
`int3` and one that faults, one forced stop (the NMI halt on the other cores), and
the scoreboard rows that depend on device interrupts before and after (cold file
read, Wi-Fi download, frame time): each device interrupt costs about 30 more
instructions and two PKRU writes, and the rows must not get worse beyond noise.

Reviewed by the kernel thread 2026-12-18 23:24Z (design approved; link names, the
guardrail, the IDT loop and the longer x17 list are its changes).
