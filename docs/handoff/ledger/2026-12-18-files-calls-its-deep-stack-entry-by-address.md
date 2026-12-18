# Files calls its deep-stack entry by address

2026-12-18, self-build lane.

`servers/sexfiles/src/home.rs` and `password_store.rs` switch to a deep stack with
`asm!` and named the function to call as a `sym` operand. The compiler that runs on
SexOS (Cranelift) does not support `sym` operands, so Files could not be built
there. The function's address now arrives in a register (`call {enter}` with
`enter = in(reg)`); the LLVM build makes the same `call *%rcx` between the two
stack switches. No change in behaviour.

Checked: Files builds with LLVM (its stage flags) and with the Cranelift backend
on Linux.
