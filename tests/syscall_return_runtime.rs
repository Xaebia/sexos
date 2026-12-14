// SPDX-License-Identifier: GPL-3.0-only
//! Source-bound model of the shared syscall frame and its SYSRET register order.
//! This models the saved GPRs, handler writeback, and return RIP check.
//! PKRU transitions, scheduling, and native IPC delivery require execution tests.

use std::collections::BTreeMap;

include!(env!("SYSCALL_RETURN_SOURCE"));

const OUTPUTS: [&str; 5] = ["rdi", "rsi", "rdx", "r10", "r8"];
const HANDLER_FIELDS: [&str; 9] = ["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9", "rcx", "r11"];

fn position(asm: &[&str], instruction: &str) -> usize {
    asm.iter().position(|&line| line == instruction).unwrap()
}

fn saved_names(asm: &[&str]) -> Vec<&'static str> {
    let entry = position(asm, "10:");
    let pkru_saved = position(asm, "90:");
    let base = position(asm, "mov rbp, rsp");
    assert_eq!(
        &asm[entry + 1..entry + 3],
        ["mov gs:[24], rsp", "mov rsp, gs:[16]"],
    );
    assert_eq!(
        &asm[entry + 10..entry + 13],
        ["mov r12, rax", "mov r13, rcx", "mov r14, rdx"],
    );

    let user_stack = &asm[entry + 3..entry + 10];
    let registers = &asm[pkru_saved + 1..base];
    let mut names: Vec<_> = user_stack
        .iter()
        .map(|push| match *push {
            "push qword ptr gs:[24]" => "user_rsp",
            "push rbp" => "rbp",
            "push rbx" => "rbx",
            "push r12" => "r12",
            "push r13" => "r13",
            "push r14" => "r14",
            "push r15" => "r15",
            _ => panic!("unexpected saved nonvolatile register: {push}"),
        })
        .collect();
    assert_eq!(registers[0], "push rbx");
    names.push("pkru");
    names.extend(registers[1..].iter().map(|push| match *push {
        "push r12" => "rax",
        "push r13" => "rcx",
        "push r14" => "rdx",
        "push rdi" => "rdi",
        "push rsi" => "rsi",
        "push r10" => "r10",
        "push r8" => "r8",
        "push r9" => "r9",
        "push r11" => "r11",
        _ => panic!("unexpected saved handler register: {push}"),
    }));
    names.reverse();
    names
}

fn field(name: &str) -> usize {
    let offset = match name {
        "rax" => core::mem::offset_of!(SyscallRegs, rax),
        "rdi" => core::mem::offset_of!(SyscallRegs, rdi),
        "rsi" => core::mem::offset_of!(SyscallRegs, rsi),
        "rdx" => core::mem::offset_of!(SyscallRegs, rdx),
        "r10" => core::mem::offset_of!(SyscallRegs, r10),
        "r8" => core::mem::offset_of!(SyscallRegs, r8),
        "r9" => core::mem::offset_of!(SyscallRegs, r9),
        "rcx" => core::mem::offset_of!(SyscallRegs, rcx),
        "r11" => core::mem::offset_of!(SyscallRegs, r11),
        _ => panic!("unknown SyscallRegs field {name}"),
    };
    assert_eq!(offset % 8, 0);
    offset / 8
}

fn inputs(selector: u64, number: u64) -> BTreeMap<&'static str, u64> {
    let mut regs: BTreeMap<_, _> = HANDLER_FIELDS
        .into_iter()
        .chain(["rbp", "rbx", "r12", "r13", "r14", "r15", "pkru", "user_rsp"])
        .enumerate()
        .map(|(index, name)| (name, 0x1234_0000 + index as u64))
        .collect();
    regs.insert("rdi", selector);
    regs.insert("rax", number);
    regs
}

fn model<'a>(
    asm: &[&'a str],
    initial: &BTreeMap<&'a str, u64>,
    handler: impl FnOnce(&mut SyscallRegs) -> u64,
) -> BTreeMap<&'a str, u64> {
    let names = saved_names(asm);
    let mut frame: Vec<_> = names.iter().map(|name| initial[name]).collect();
    let base = position(asm, "mov rbp, rsp");
    let restored = position(asm, "mov rsp, rbp");
    assert_eq!(
        &asm[base + 1..restored],
        [
            "and rsp, -16",
            "mov rdi, rbp",
            "bt rbx, 32",
            "jc 70f",
            "call syscall_handler",
            "cli",
            "jmp 71f",
            "70:",
            "call syscall_fast_ipc",
            "71:",
        ],
    );
    assert_eq!(
        &asm[restored + 1..position(asm, "93:")],
        [
            "mov r12, rax",
            "mov rax, [rsp + 72]",
            "bt rax, 32",
            "jc 93f",
            "cmp byte ptr [rip + {pku_enabled}], 0",
            "je 93f",
            "xor ecx, ecx",
            "xor edx, edx",
            "wrpkru",
        ],
    );

    let mut args = SyscallRegs {
        rax: frame[field("rax")],
        rdi: frame[field("rdi")],
        rsi: frame[field("rsi")],
        rdx: frame[field("rdx")],
        r10: frame[field("r10")],
        r8: frame[field("r8")],
        r9: frame[field("r9")],
        rcx: frame[field("rcx")],
        r11: frame[field("r11")],
    };
    let returned = handler(&mut args);
    for (name, value) in HANDLER_FIELDS.into_iter().zip([
        args.rax, args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9, args.rcx, args.r11,
    ]) {
        frame[field(name)] = value;
    }

    let mut registers = initial.clone();
    registers.insert("r12", returned);
    let mut sp = 0;
    let tail = &asm[position(asm, "93:") + 1..=position(asm, "sysretq")];
    let mut pc = 0;
    while pc < tail.len() {
        let instruction = tail[pc];
        pc += 1;
        match instruction {
            "mov rcx, [rsp + 56]" => {
                registers.insert("rcx", frame[sp + 7]);
            }
            "mov rdi, rcx" => {
                registers.insert("rdi", registers["rcx"]);
            }
            "shr rdi, 47" => {
                registers.insert("rdi", registers["rdi"] >> 47);
            }
            "jz 94f" if registers["rdi"] == 0 => {
                pc = position(tail, "94:") + 1;
            }
            "xor ecx, ecx" => {
                registers.insert("rcx", 0);
            }
            "add rsp, 8" => sp += 1,
            "mov rax, r12" => {
                registers.insert("rax", registers["r12"]);
            }
            "jz 94f" | "94:" | "swapgs" | "sysretq" => {}
            _ => {
                let name = instruction.strip_prefix("pop ").unwrap_or_else(|| {
                    panic!("unmodeled syscall return instruction {instruction}")
                });
                registers.insert(name, frame[sp]);
                sp += 1;
            }
        }
    }
    assert_eq!(sp, names.len());
    registers
}

fn receive_outputs(regs: &mut SyscallRegs) -> u64 {
    regs.rdi = 901;
    regs.rsi = 3;
    regs.rdx = 0x100_0000_0001;
    regs.r10 = u64::MAX;
    regs.r8 = 0xfeed_abb0;
    0x201
}

#[test]
fn actual_repr_c_matches_in_place_saved_frame() {
    assert_eq!(core::mem::size_of::<SyscallRegs>(), 72);
    assert_eq!(core::mem::align_of::<SyscallRegs>(), 8);
    let names = saved_names(ENTRY_ASM);
    for (index, name) in HANDLER_FIELDS.into_iter().enumerate() {
        assert_eq!(field(name), index);
        assert_eq!(names[index], name);
    }
    assert_eq!(
        names[9..],
        ["pkru", "r15", "r14", "r13", "r12", "rbx", "rbp", "user_rsp"],
    );
}

#[test]
fn positive_receive_returns_actual_sender_task_and_all_four_payload_outputs() {
    for selector in [0, 1, 17] {
        let returned = model(ENTRY_ASM, &inputs(selector, 28), receive_outputs);
        for (name, value) in
            OUTPUTS
                .into_iter()
                .zip([901, 3, 0x100_0000_0001, u64::MAX, 0xfeed_abb0])
        {
            assert_eq!(
                returned[name], value,
                "output {name} retained old selector/input"
            );
        }
        assert_eq!(returned["rax"], 0x201);
    }
}

#[test]
fn actual_invalid_listen_branch_clears_sender_task_and_payload() {
    let returned = model(ENTRY_ASM, &inputs(u64::MAX, 28), actual_invalid_listen);
    for name in OUTPUTS {
        assert_eq!(returned[name], 0, "invalid listen retained {name}");
    }
    assert_eq!(returned["rax"], 0);
}

#[test]
fn unrelated_dispatch_preserves_original_rdi_selector_when_handler_leaves_it_unchanged() {
    for syscall in [0, 1, 29, 63, 64, 65, 68, 69, 71] {
        let returned = model(ENTRY_ASM, &inputs(0x1234, syscall), |regs| {
            regs.rsi = 0x7788;
            0x66
        });
        assert_eq!(returned["rdi"], 0x1234);
        assert_eq!(returned["rsi"], 0x7788);
        assert_eq!(returned["rax"], 0x66);
    }
}

#[test]
fn receive_keeps_nonoutput_state_and_handler_return_uses_rax() {
    let initial = inputs(0, 28);
    let returned = model(ENTRY_ASM, &initial, |regs| {
        regs.rax = u64::MAX;
        receive_outputs(regs)
    });
    for name in ["r9", "rcx", "r11", "rbp", "rbx", "r12", "r13", "r14", "r15"] {
        assert_eq!(returned[name], initial[name], "saved {name}");
    }
    assert_eq!(returned["rsp"], initial["user_rsp"]);
    assert_eq!(returned["rax"], 0x201);
}

#[test]
fn skipping_rdi_restore_loses_sender_while_other_outputs_survive() {
    let mut altered = ENTRY_ASM.to_vec();
    altered[position(ENTRY_ASM, "pop rdi")] = "add rsp, 8";
    let returned = model(&altered, &inputs(0, 28), receive_outputs);
    assert_eq!(returned["rdi"], 0);
    for (name, value) in OUTPUTS[1..]
        .iter()
        .zip([3, 0x100_0000_0001, u64::MAX, 0xfeed_abb0])
    {
        assert_eq!(returned[name], value);
    }
}

#[test]
fn non_user_return_rip_is_sent_to_zero_and_user_rip_is_kept() {
    for (rip, expected) in [
        (0x7fff_ffff_f000u64, 0x7fff_ffff_f000u64),
        (0x8000_0000_0000, 0),
        (0xffff_8000_0000_1000, 0),
    ] {
        let mut initial = inputs(0, 28);
        initial.insert("rcx", rip);
        let returned = model(ENTRY_ASM, &initial, |_| 0);
        assert_eq!(returned["rcx"], expected, "rip {rip:#x}");
        assert_eq!(returned["rdi"], 0);
    }
}
