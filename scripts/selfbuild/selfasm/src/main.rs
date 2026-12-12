// SPDX-License-Identifier: GPL-3.0-only
//! Built on SexOS by native cargo, rustc and wild, then run there
//! (scripts/selfbuild/cargo_program_gate.py reads the line it prints).
//! Its two pieces of assembly go through the compiler's assembler on SexOS.

use core::arch::{asm, global_asm};

global_asm!(
    ".section .text.selfasm_seven,\"ax\",@progbits",
    ".globl selfasm_seven",
    ".type selfasm_seven,@function",
    "selfasm_seven:",
    "mov eax, 7",
    "ret",
    ".size selfasm_seven, .-selfasm_seven",
    ".text",
);

extern "C" {
    fn selfasm_seven() -> u32;
}

fn main() {
    let mut inline: u64 = 40;
    // SAFETY: the instruction only changes the one register it is given.
    unsafe { asm!("add {0}, 2", inout(reg) inline, options(nomem, nostack)) };
    // SAFETY: the routine above takes nothing, returns in eax and touches no memory.
    let global = unsafe { selfasm_seven() };
    println!("selfasm: inline={inline} global={global} args={}", std::env::args().count());
}
