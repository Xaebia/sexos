// SPDX-License-Identifier: GPL-3.0-only
//! Built on SexOS by native cargo, rustc and wild, then run there
//! (scripts/selfbuild/cargo_program_gate.py reads the line it prints).
//! Its pieces of assembly go through the compiler's assembler on SexOS.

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

// Six modules, each with its own routine in assembly: the compiler makes a unit of
// code per module and assembles them side by side, so it starts several assembler
// runs at once (in the whole-workspace build two of six such runs once never ended).
macro_rules! part {
    ($module:ident, $name:literal, $value:literal) => {
        mod $module {
            core::arch::global_asm!(
                concat!(".section .text.", $name, ",\"ax\",@progbits"),
                concat!(".globl ", $name),
                concat!(".type ", $name, ",@function"),
                concat!($name, ":"),
                concat!("mov eax, ", $value),
                "ret",
                concat!(".size ", $name, ", .-", $name),
                ".text",
            );
            extern "C" {
                #[link_name = $name]
                fn routine() -> u32;
            }
            #[inline(never)]
            pub fn value() -> u32 {
                let mut one: u64 = 0;
                // SAFETY: the instruction only changes the one register it is given.
                unsafe { core::arch::asm!("add {0}, 1", inout(reg) one, options(nomem, nostack)) };
                // SAFETY: the routine takes nothing, returns in eax and touches no memory.
                let routine = unsafe { routine() };
                routine * one as u32
            }
        }
    };
}
part!(part_one, "selfasm_part_one", "1");
part!(part_two, "selfasm_part_two", "2");
part!(part_three, "selfasm_part_three", "3");
part!(part_four, "selfasm_part_four", "4");
part!(part_five, "selfasm_part_five", "5");
part!(part_six, "selfasm_part_six", "6");

fn main() {
    let parts = part_one::value() + part_two::value() + part_three::value() + part_four::value() + part_five::value() + part_six::value();
    let mut inline: u64 = 40;
    // SAFETY: the instruction only changes the one register it is given.
    unsafe { asm!("add {0}, 2", inout(reg) inline, options(nomem, nostack)) };
    // SAFETY: the routine above takes nothing, returns in eax and touches no memory.
    let global = unsafe { selfasm_seven() };
    println!("selfasm: inline={inline} global={global} parts={parts} args={}", std::env::args().count());
}
